// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Leg B of the launch cases: the oracle's launch interpreter against the Slang emitter on every Vulkan device.**
//! Each case of the shared `unpopped::launch_cases` corpus is lowered by `Slang::lower_kernel`, compiled by `slangc` to
//! SPIR-V and dispatched through Vulkane's public API: the buffers at the interface's binding slots, the strides, bases
//! and scalars packed into the interface's parameter block, `launch.grid` workgroups. Written buffers are compared with
//! the oracle's (`case.expected`): exact for integers, `case.ulps` ULPs for `F32`. Test-only, unpublished; this crate
//! exports no launch API. Needs `slangc`, a Vulkan driver and `shaderInt64`.

use std::path::PathBuf;

use fishstringer_slang_emit::Slang;
use unpopped::backend::Backend;
use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    AtomicOp, Block, BufferRole, CacheHint, KernelFn, LocalDecl, Param, ParamKind, Place, Stmt,
};
use unpopped::launch_cases::{launch_cases, LaunchCase};
use unpopped::mma::MmaAtom;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped::oracle::TypedBuffer;
use unpopped_harness::vulkan::{slang_to_spirv, vulkan_devices};
use unpopped_vocab::ElementKind;
use vulkane::safe::{
    AccessFlags, ApiVersion, Buffer, BufferCreateInfo, BufferUsage, CommandPool, ComputePipeline,
    ComputePipelineOptions, DescriptorPool, DescriptorPoolSize, DescriptorSetLayout,
    DescriptorSetLayoutBinding, DescriptorType, DeviceCreateInfo, DeviceExtensions, DeviceFeatures,
    DeviceMemory, Fence, Instance, InstanceCreateInfo, MemoryPropertyFlags, PipelineLayout,
    PipelineStage, QueueCreateInfo, QueueFlags, ShaderModule, ShaderStageFlags,
};

#[path = "launch_support/cc.rs"]
mod cc;
#[allow(dead_code, reason = "shared support included whole by #[path]")]
#[path = "launch_support/kernel_run.rs"]
mod kernel_run;

/// A launch case, from the shared corpus or built here (`LaunchCase` is non-exhaustive, so it cannot be built here).
struct Case {
    name: String,
    kernel: KernelFn,
    args: Vec<KernelArg>,
    expected: Vec<(usize, TypedBuffer)>,
    ulps: u64,
}

impl From<LaunchCase> for Case {
    fn from(c: LaunchCase) -> Self {
        Case {
            name: c.name,
            kernel: c.kernel,
            args: c.args,
            expected: c.expected,
            ulps: c.ulps,
        }
    }
}

fn work() -> PathBuf {
    std::env::temp_dir().join("unpopped-harness-launch-vulkan")
}

fn ve<E: std::fmt::Display>(what: &'static str) -> impl FnOnce(E) -> String {
    move |e| format!("{what}: {e}")
}

/// The raw `VkPhysicalDeviceSubgroupSizeControlFeatures` with `subgroupSizeControl` and `computeFullSubgroups` on.
fn size_control_features() -> vulkane::raw::bindings::VkPhysicalDeviceSubgroupSizeControlFeatures {
    vulkane::raw::bindings::VkPhysicalDeviceSubgroupSizeControlFeatures {
        subgroupSizeControl: 1,
        computeFullSubgroups: 1,
        ..Default::default()
    }
}

const CAP_INT16: u32 = 22;
const CAP_FLOAT16: u32 = 9;
const CAP_STORAGE_BUFFER_16: u32 = 4433;
const CAP_UNIFORM_AND_STORAGE_16: u32 = 4434;

/// The capabilities a SPIR-V module declares (`OpCapability`, opcode 17).
fn spirv_capabilities(spirv: &[u8]) -> Vec<u32> {
    let words: Vec<u32> = spirv
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect();
    let (mut caps, mut at) = (Vec::new(), 5);
    while at < words.len() {
        let (len, op) = ((words[at] >> 16) as usize, words[at] & 0xffff);
        if op == 17 && len == 2 {
            caps.extend(words.get(at + 1));
        }
        at += len.max(1);
    }
    caps
}

/// Run `case` on compute device `dev` and return the bytes of every buffer parameter, by parameter index. `pin` is a
/// required subgroup size for the compute stage (`VK_EXT_subgroup_size_control`); a device that does not list that size
/// returns `Err("SKIPSIZE ...")` before anything is built, so the caller skips by name.
fn run_pinned(dev: usize, case: &Case, pin: Option<u32>) -> Result<Vec<(usize, Vec<u8>)>, String> {
    let g = Slang
        .lower_kernel(&case.kernel)
        .map_err(|e| format!("DECLINED {e:?}"))?;
    let iface = g.interface().ok_or("no interface")?;
    let launch = iface.launch.as_ref().ok_or("no launch shape")?;
    let grid = launch.grid;
    let args: Vec<&str> = iface.compiler_args.iter().map(String::as_str).collect();
    let spirv = slang_to_spirv(&work(), &case.name, &g.source, &g.name, &args)?;

    let inst = Instance::new(InstanceCreateInfo {
        application_name: Some("unpopped-harness-launch"),
        // 1.3: `slangc` writes SPIR-V 1.5, and the 16-bit features and `subgroup_properties` are core by then
        api_version: ApiVersion::V1_3,
        ..Default::default()
    })
    .map_err(ve("instance"))?;
    let physical = inst
        .enumerate_physical_devices()
        .map_err(ve("enumerate"))?
        .into_iter()
        .filter(|pd| pd.find_queue_family(QueueFlags::COMPUTE).is_some())
        .nth(dev)
        .ok_or("no such device")?;
    let qf = physical
        .find_queue_family(QueueFlags::COMPUTE)
        .ok_or("no compute queue")?;
    if let Some(size) = pin {
        let ok = physical
            .subgroup_properties()
            .and_then(|sp| sp.size_control)
            .is_some_and(|sc| sc.permits_in_compute(size));
        if !ok {
            return Err(format!("SKIPSIZE {size}: {}", subgroup_line(&physical)));
        }
    }
    let mma = case.name.starts_with("mma");
    let mut feats = if mma {
        DeviceFeatures::new()
            .with_shader_int64()
            .with_cooperative_matrix()
            .with_shader_float16()
            .with_storage_buffer16_bit_access()
            .with_vulkan_memory_model()
    } else {
        DeviceFeatures::new().with_shader_int64()
    };
    // the 16-bit features the shader declares (an `f16` or `bf16` case), whatever its name
    let caps = spirv_capabilities(&spirv);
    if caps.contains(&CAP_FLOAT16) {
        feats = feats.with_shader_float16();
    }
    if caps.contains(&CAP_INT16) {
        feats = feats.with_shader_int16();
    }
    if caps.contains(&CAP_STORAGE_BUFFER_16) || caps.contains(&CAP_UNIFORM_AND_STORAGE_16) {
        feats = feats.with_storage_buffer16_bit_access();
    }
    if caps.contains(&CAP_UNIFORM_AND_STORAGE_16) {
        feats = feats.with_uniform_and_storage_buffer16_bit_access();
    }
    let mut exts = DeviceExtensions::new();
    if mma {
        exts = exts.khr_cooperative_matrix();
    }
    if pin.is_some() {
        feats = feats.chain_extension_feature(size_control_features());
        exts = exts.enable_raw("VK_EXT_subgroup_size_control");
    }
    let device = physical
        .create_device(DeviceCreateInfo {
            queue_create_infos: &[QueueCreateInfo::single(qf)],
            enabled_features: Some(&feats),
            enabled_extensions: if mma || pin.is_some() {
                Some(&exts)
            } else {
                None
            },
            ..Default::default()
        })
        .map_err(ve("create_device"))?;
    let queue = device.get_queue(qf, 0);
    let host = MemoryPropertyFlags::HOST_VISIBLE | MemoryPropertyFlags::HOST_COHERENT;
    let make = |bytes: &[u8], usage: BufferUsage| -> Result<(Buffer, DeviceMemory), String> {
        let buf = Buffer::new(
            &device,
            BufferCreateInfo {
                size: bytes.len().max(16) as u64,
                usage,
            },
        )
        .map_err(ve("buffer"))?;
        let req = buf.memory_requirements();
        let ty = physical
            .find_memory_type(req.memory_type_bits, host)
            .ok_or("no host memory type")?;
        let mut mem = DeviceMemory::allocate(&device, req.size, ty).map_err(ve("allocate"))?;
        buf.bind_memory(&mem, 0).map_err(ve("bind"))?;
        {
            let mut m = mem.map().map_err(ve("map"))?;
            m.as_slice_mut()[..bytes.len()].copy_from_slice(bytes);
        }
        Ok((buf, mem))
    };

    // The parameter block, by field name.
    let pb = iface.params_block.as_ref().ok_or("no params block")?;
    let mut block = vec![0u8; pb.size as usize];
    let mut put = |name: &str, bytes: &[u8]| -> Result<(), String> {
        let f = pb
            .fields
            .iter()
            .find(|f| f.name == name)
            .ok_or_else(|| format!("no params field {name}"))?;
        block[f.offset as usize..f.offset as usize + bytes.len()].copy_from_slice(bytes);
        Ok(())
    };
    for (i, (p, a)) in case.kernel.params.iter().zip(&case.args).enumerate() {
        match (&p.kind, a) {
            (ParamKind::Buffer { .. }, KernelArg::Buffer(b)) => {
                for (d, s) in b.strides.iter().enumerate() {
                    put(&format!("b{i}_stride{d}"), &s.to_le_bytes())?;
                }
                put(&format!("b{i}_base"), &b.base_offset.to_le_bytes())?;
            }
            (ParamKind::Scalar { .. }, KernelArg::Int(v)) => {
                put(&format!("p{i}"), &(*v as i32).to_le_bytes())?;
            }
            (ParamKind::Scalar { .. }, KernelArg::Float(v)) => {
                put(&format!("p{i}"), &(*v as f32).to_le_bytes())?;
            }
            other => return Err(format!("unsupported argument {other:?}")),
        }
    }

    let mut bufs = Vec::new(); // (param index, slot, buffer, memory)
    for b in &iface.bindings {
        let KernelArg::Buffer(tb) = &case.args[b.param] else {
            return Err("binding for a non-buffer".into());
        };
        let (buf, mem) = make(&tb.bytes, BufferUsage::STORAGE_BUFFER)?;
        bufs.push((b.param, b.slot, buf, mem));
    }
    let pslot = bufs.iter().map(|b| b.1 + 1).max().unwrap_or(0);
    let (pbuf, _pmem) = make(&block, BufferUsage::UNIFORM_BUFFER)?;

    let shader = ShaderModule::from_spirv_bytes(&device, &spirv).map_err(ve("shader"))?;
    let mut lb: Vec<DescriptorSetLayoutBinding> = bufs
        .iter()
        .map(|b| DescriptorSetLayoutBinding {
            binding: b.1,
            descriptor_type: DescriptorType::STORAGE_BUFFER,
            descriptor_count: 1,
            stage_flags: ShaderStageFlags::COMPUTE,
        })
        .collect();
    lb.push(DescriptorSetLayoutBinding {
        binding: pslot,
        descriptor_type: DescriptorType::UNIFORM_BUFFER,
        descriptor_count: 1,
        stage_flags: ShaderStageFlags::COMPUTE,
    });
    let set_layout = DescriptorSetLayout::new(&device, &lb).map_err(ve("set layout"))?;
    let pool = DescriptorPool::new(
        &device,
        1,
        &[
            DescriptorPoolSize {
                descriptor_type: DescriptorType::STORAGE_BUFFER,
                descriptor_count: bufs.len() as u32,
            },
            DescriptorPoolSize {
                descriptor_type: DescriptorType::UNIFORM_BUFFER,
                descriptor_count: 1,
            },
        ],
    )
    .map_err(ve("pool"))?;
    let set = pool.allocate(&set_layout).map_err(ve("set"))?;
    for (i, slot, buf, _) in &bufs {
        let n = match &case.args[*i] {
            KernelArg::Buffer(b) => b.bytes.len().max(16) as u64,
            _ => unreachable!(),
        };
        set.write_buffer(*slot, DescriptorType::STORAGE_BUFFER, buf, 0, n);
    }
    set.write_buffer(
        pslot,
        DescriptorType::UNIFORM_BUFFER,
        &pbuf,
        0,
        block.len().max(16) as u64,
    );
    let layout = PipelineLayout::new(&device, &[&set_layout]).map_err(ve("layout"))?;
    let pipeline = ComputePipeline::with_options(
        &device,
        &layout,
        &shader,
        "main",
        ComputePipelineOptions {
            required_subgroup_size: pin,
            ..Default::default()
        },
    )
    .map_err(ve("pipeline"))?;
    let cmd_pool = CommandPool::new(&device, qf).map_err(ve("cmd pool"))?;
    let mut cmd = cmd_pool.allocate_primary().map_err(ve("cmd"))?;
    {
        let mut rec = cmd.begin().map_err(ve("begin"))?;
        rec.bind_compute_pipeline(&pipeline);
        rec.bind_compute_descriptor_sets(&layout, 0, &[&set]);
        rec.dispatch(grid[0], grid[1], grid[2]);
        rec.memory_barrier(
            PipelineStage::COMPUTE_SHADER,
            PipelineStage::HOST,
            AccessFlags::SHADER_WRITE,
            AccessFlags::HOST_READ,
        );
        rec.end().map_err(ve("end"))?;
    }
    let fence = Fence::new(&device).map_err(ve("fence"))?;
    queue.submit(&[&cmd], Some(&fence)).map_err(ve("submit"))?;
    fence.wait(u64::MAX).map_err(ve("wait"))?;

    let mut out = Vec::new();
    for (i, _, _, mem) in &mut bufs {
        let KernelArg::Buffer(tb) = &case.args[*i] else {
            unreachable!()
        };
        let m = mem.map().map_err(ve("map out"))?;
        out.push((*i, m.as_slice()[..tb.bytes.len()].to_vec()));
    }
    Ok(out)
}

/// A case's written buffers on a device, judged against the oracle's; `Err` names what differs.
fn judge(dev: usize, case: &Case) -> Result<(), String> {
    judge_pinned(dev, case, None)
}

/// [`judge`] with the compute stage pinned to subgroup size `pin`.
fn judge_pinned(dev: usize, case: &Case, pin: Option<u32>) -> Result<(), String> {
    let got = run_pinned(dev, case, pin)?;
    for (idx, want) in &case.expected {
        let bytes = &got
            .iter()
            .find(|(i, _)| i == idx)
            .ok_or("buffer not read back")?
            .1;
        let role_written = matches!(
            &case.kernel.params[*idx].kind,
            ParamKind::Buffer { role, .. } if *role != BufferRole::Read
        );
        assert!(role_written, "expected lists a read-only buffer");
        let r = std::panic::catch_unwind(|| {
            kernel_run::same_bytes(
                &case.name,
                std::slice::from_ref(bytes),
                std::slice::from_ref(&want.bytes),
                &[want.dtype],
                case.ulps,
            );
        });
        if r.is_err() && case.name == "div_f32_many" {
            let f =
                |b: &[u8], i: usize| f32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap());
            let (KernelArg::Buffer(ta), KernelArg::Buffer(tb)) = (&case.args[0], &case.args[1])
            else {
                unreachable!()
            };
            let (mut inr, mut outr) = (0, 0);
            for i in 0..bytes.len() / 4 {
                let (g, w) = (f(bytes, i), f(&want.bytes, i));
                if g.to_bits() != w.to_bits() && !(g.is_nan() && w.is_nan()) {
                    let (x, y) = (f(&ta.bytes, i), f(&tb.bytes, i));
                    let lim = |v: f32| v.abs() >= 7.888609e-31 && v.abs() <= 1.2676506e30;
                    let inside = lim(x) && lim(y) && lim(x / y);
                    if inside {
                        inr += 1
                    } else {
                        outr += 1
                    }
                    if inside || inr + outr < 6 {
                        println!("DIFF i={i} a={x:e} b={y:e} got={g:e} want={w:e} inside={inside}");
                    }
                }
            }
            println!("DIFF inside-range {inr}, outside-range {outr}");
        }
        if r.is_err() {
            return Err(format!("{}: written buffer {idx} differs", case.name));
        }
    }
    Ok(())
}

/// The Vulkan compute devices to run on, as `(index, label)`. The label carries the device name and the driver as the
/// driver reports them, so a number printed beside it is a measurement of that driver. `UNPOPPED_VK_DEVICE` (a
/// case-sensitive substring of the device name) selects devices by name instead of running on all of them; naming a
/// device that is not there is a failure, not a skip.
fn selected_devices() -> Vec<(usize, String)> {
    let names = vulkan_devices().unwrap();
    assert!(!names.is_empty(), "no Vulkan compute device");
    let inst = Instance::new(InstanceCreateInfo {
        application_name: Some("unpopped-harness-launch"),
        api_version: ApiVersion::V1_0,
        ..Default::default()
    })
    .expect("instance");
    let physical: Vec<_> = inst
        .enumerate_physical_devices()
        .expect("enumerate")
        .into_iter()
        .filter(|pd| pd.find_queue_family(QueueFlags::COMPUTE).is_some())
        .collect();
    let want = std::env::var("UNPOPPED_VK_DEVICE").ok();
    let out: Vec<(usize, String)> = names
        .iter()
        .enumerate()
        .filter(|(_, n)| want.as_ref().is_none_or(|w| n.contains(w.as_str())))
        .map(|(i, n)| {
            let p = physical[i].properties();
            let raw = p.driver_version();
            // NVIDIA packs its driver as major(10 bits).minor(8 bits).…; other vendors are left raw.
            let shown = if p.vendor_id() == 0x10de {
                format!("{}.{}", raw >> 22, (raw >> 14) & 0xff)
            } else {
                format!("{raw:#x}")
            };
            (
                i,
                format!("{n} [vendor={:#x} driver={shown}]", p.vendor_id()),
            )
        })
        .collect();
    assert!(
        !out.is_empty(),
        "UNPOPPED_VK_DEVICE={want:?} names none of {names:?}"
    );
    out
}

#[test]
fn every_shared_launch_case_agrees_on_every_vulkan_device() {
    let devs = selected_devices();
    let (mut failed, mut declined) = (Vec::new(), Vec::new());
    for (d, name) in &devs {
        let d = *d;
        for case in launch_cases().into_iter().map(Case::from) {
            match judge(d, &case) {
                Ok(()) => println!("{name}: {} ok", case.name),
                // A case the emitter declines by name is a gap report, not a disagreement: counted and printed.
                Err(e) if e.starts_with("DECLINED") => {
                    println!("{name}: {} {e}", case.name);
                    declined.push(case.name.clone());
                }
                Err(e) => failed.push(format!("{name}: {} -> {e}", case.name)),
            }
        }
    }
    // Every device and case is run before any is judged.
    assert!(failed.is_empty(), "{failed:#?}");
    let total = devs.len() * launch_cases().len();
    println!("declined {} of {total} runs: {declined:?}", declined.len());
    assert!(
        declined.len() < total,
        "every run was declined: nothing was compared"
    );
}

// ---- Synchronisation and id cases: Shared memory, barriers, atomics and 3-D ids ----

const I32: ElementKind = ElementKind::I32;
const U32: ElementKind = ElementKind::U32;

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn ci(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), I32)
}

fn ibuf(vals: &[i32]) -> TypedBuffer {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    TypedBuffer::new(I32, vec![vals.len() as i64], vec![1], bytes)
}

fn shared_cell(index: ScalarExpr) -> Place {
    Place::Alloc { alloc: 0, index }
}

fn out_at(index: ScalarExpr) -> Place {
    Place::Logical {
        buffer: 0,
        coords: vec![index],
    }
}

/// `kernel` and `args` as a case whose expected bytes are the oracle's `run_launch` result.
fn oracle_case(name: &str, kernel: KernelFn, args: Vec<KernelArg>) -> Case {
    let mut done = args.clone();
    run_launch(&kernel, &mut done).expect("the oracle finishes this launch");
    let expected = kernel
        .params
        .iter()
        .zip(&done)
        .enumerate()
        .filter_map(|(i, (p, a))| match (&p.kind, a) {
            (ParamKind::Buffer { role, .. }, KernelArg::Buffer(b)) if *role != BufferRole::Read => {
                Some((i, b.clone()))
            }
            _ => None,
        })
        .collect();
    Case {
        name: name.to_string(),
        kernel,
        args,
        expected,
        ulps: 0,
    }
}

/// Each thread counts itself into bin `min(tid, 3)` of a Shared histogram; thread `t < 4` then adds the bin to
/// `out[t]`. Two barriers: after the zeroing, and before the read. Shared cells and atomics on Shared and global.
fn histogram_case(threads: u32, blocks: u32) -> Case {
    let zero = Stmt::If {
        cond: ScalarExpr::Binary(BinaryOp::CmpLt, Box::new(tid()), Box::new(u(1))),
        then: Block(
            (0..4)
                .map(|b| Stmt::Store {
                    place: shared_cell(u(b)),
                    value: ci(0),
                })
                .collect(),
        ),
        els: Block(vec![]),
    };
    // `min(tid, 3)` as an `If`: the Slang emitter lowers only the comparison `BinaryOp`s, not `Min`.
    let count = Stmt::If {
        cond: ScalarExpr::Binary(BinaryOp::CmpLt, Box::new(tid()), Box::new(u(3))),
        then: Block(vec![Stmt::atomic_rmw(
            AtomicOp::Add,
            shared_cell(tid()),
            ci(1),
        )]),
        els: Block(vec![Stmt::atomic_rmw(
            AtomicOp::Add,
            shared_cell(u(3)),
            ci(1),
        )]),
    };
    let publish = Stmt::If {
        cond: ScalarExpr::Binary(BinaryOp::CmpLt, Box::new(tid()), Box::new(u(4))),
        then: Block(vec![
            Stmt::Load {
                local: 0,
                place: shared_cell(tid()),
            },
            Stmt::atomic_rmw(AtomicOp::Add, out_at(tid()), ScalarExpr::Local(0)),
        ]),
        els: Block(vec![]),
    };
    let body = vec![
        zero,
        Stmt::barrier(Scope::Block),
        count,
        Stmt::barrier(Scope::Block),
        publish,
    ];
    let mut k = KernelFn::new(
        "h",
        I32,
        vec![Param::buffer("out", I32, BufferRole::ReadWrite, Some(1))],
        vec![LocalDecl::scalar(I32)],
        Block(body),
    )
    .with_allocs(vec![AllocDecl::new(
        "bins",
        MemorySpace::Shared,
        I32,
        Extent::Static(4),
    )]);
    k.launch = Some(LaunchShape::new([threads, 1, 1], [blocks, 1, 1]));
    oracle_case(
        &format!("hist_{threads}x{blocks}"),
        k,
        vec![KernelArg::Buffer(ibuf(&[100, 200, 300, 400]))],
    )
}

/// Every thread writes `1 + tx + 10 ty + 100 tz + 1000 bx + 10000 by` at its linear id, so a swapped axis changes bytes.
fn ids_3d_case() -> Case {
    let id = |e: ExecId| ScalarExpr::Exec(e);
    let add = |a, b| ScalarExpr::Add(Box::new(a), Box::new(b));
    let mul = |a, b| ScalarExpr::Mul(Box::new(a), Box::new(b));
    let block_lin = add(
        id(ExecId::ThreadIdx(0)),
        mul(
            id(ExecId::BlockDim(0)),
            add(
                id(ExecId::ThreadIdx(1)),
                mul(id(ExecId::BlockDim(1)), id(ExecId::ThreadIdx(2))),
            ),
        ),
    );
    let grid_lin = add(
        id(ExecId::BlockIdx(0)),
        mul(id(ExecId::GridDim(0)), id(ExecId::BlockIdx(1))),
    );
    let nt = mul(
        id(ExecId::BlockDim(0)),
        mul(id(ExecId::BlockDim(1)), id(ExecId::BlockDim(2))),
    );
    let at = add(mul(grid_lin, nt), block_lin);
    let code = [
        (ExecId::ThreadIdx(0), 1),
        (ExecId::ThreadIdx(1), 10),
        (ExecId::ThreadIdx(2), 100),
        (ExecId::BlockIdx(0), 1000),
        (ExecId::BlockIdx(1), 10000),
    ]
    .into_iter()
    .fold(u(1), |acc, (e, w)| add(acc, mul(id(e), u(w))));
    let mut k = KernelFn::new(
        "ids",
        U32,
        vec![Param::buffer("o", U32, BufferRole::Write, Some(1))],
        vec![],
        Block(vec![Stmt::Store {
            place: out_at(at),
            value: code,
        }]),
    );
    k.launch = Some(LaunchShape::new([4, 3, 2], [2, 3, 1]));
    let n = 4 * 3 * 2 * 2 * 3;
    let out = TypedBuffer::new(U32, vec![n], vec![1], vec![0; 4 * n as usize]);
    oracle_case("ids_3d", k, vec![KernelArg::Buffer(out)])
}

/// A buffer with a record range: `a` holds `n = 5` records, 8 threads each read `a[tid]` only where `tid < n` (the
/// masked load does not touch memory where the mask is false, so the 3 threads past the end read nothing) and take
/// `-7` otherwise; `o[tid] = v + 1` is stored only where `tid < n`, so `o[5..8]` keeps its sentinel `99`.
fn buffer_range_case() -> Case {
    let lt_n = ScalarExpr::Binary(
        BinaryOp::CmpLt,
        Box::new(tid()),
        Box::new(ScalarExpr::Local(0)),
    );
    let at = |b| Place::Logical {
        buffer: b,
        coords: vec![tid()],
    };
    let mut k = KernelFn::new(
        "buffer_range",
        I32,
        vec![
            Param::buffer("a", I32, BufferRole::Read, Some(1)),
            Param::buffer("o", I32, BufferRole::Write, Some(1)),
            Param::scalar("n", U32, 0),
        ],
        vec![LocalDecl::scalar(U32), LocalDecl::scalar(I32)],
        Block(vec![
            Stmt::MaskedLoad {
                local: 1,
                place: at(0),
                mask: lt_n.clone(),
                fill: ci(-7),
            },
            Stmt::MaskedStore {
                place: at(1),
                value: ScalarExpr::Add(Box::new(ScalarExpr::Local(1)), Box::new(ci(1))),
                mask: lt_n,
            },
        ]),
    );
    k.launch = Some(LaunchShape::new([8, 1, 1], [1, 1, 1]));
    let a = ibuf(&[10, 20, 30, 40, 50]);
    let o = ibuf(&[99; 8]);
    oracle_case(
        "buffer_range_i32",
        k,
        vec![
            KernelArg::Buffer(a),
            KernelArg::Buffer(o),
            KernelArg::Int(5),
        ],
    )
}

/// `o[i] = a[i] / b[i]` over 32768 operand pairs: random normals over a wide exponent range, exact and near-exact
/// quotients, powers of two, zeros, infinities and NaN. The oracle divides in IEEE round-to-nearest-even, so any 1-ULP
/// device divide shows as a difference (`ulps` 0, NaN against the canonical NaN is the buffer comparison's rule).
fn div_f32_many_case() -> Case {
    const N: usize = 32768;
    let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let f = |bits: u64| f32::from_bits(bits as u32);
    // Keep a pair when the divide is specified to be correctly rounded: an operand that is zero, infinite or NaN (the
    // plain `/` is exact there), or both operands and the quotient finite and within 2^-100 ..= 2^100 in magnitude.
    let lim = |v: f32| v.abs() >= 7.888609e-31 && v.abs() <= 1.2676506e30;
    let keep = |p: f32, q: f32| {
        !(p.is_finite() && q.is_finite() && p != 0.0 && q != 0.0)
            || (lim(p) && lim(q) && lim(p / q))
    };
    let mut a = Vec::with_capacity(N);
    let mut b = Vec::with_capacity(N);
    let specials = [
        0.0f32,
        -0.0,
        1.0,
        -1.0,
        2.0,
        3.0,
        0.1,
        7.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::MAX,
        f32::MIN_POSITIVE,
        1e-45,
        1e30,
        1e-30,
    ];
    for &p in &specials {
        for &q in &specials {
            if keep(p, q) {
                a.push(p);
                b.push(q);
            }
        }
    }
    while a.len() < N {
        let r = next();
        let (pa, pb) = match r % 4 {
            // wide exponent, random mantissa
            0 => (f(next() & 0x7FFF_FFFF | 0x0080_0000 & next()), f(next())),
            // exponents inside the range the sequence is proven for
            1 => (
                f32::from_bits((((next() % 200) + 27) as u32) << 23 | (next() as u32 & 0x7F_FFFF)),
                f32::from_bits((((next() % 200) + 27) as u32) << 23 | (next() as u32 & 0x7F_FFFF)),
            ),
            // a product divided by one factor: an exact or one-ulp-away quotient
            2 => {
                let m = f32::from_bits(
                    ((((next() % 40) + 100) as u32) << 23) | (next() as u32 & 0x7F_FFFF),
                );
                let n = f32::from_bits(
                    ((((next() % 40) + 100) as u32) << 23) | (next() as u32 & 0x7F_FFFF),
                );
                (m * n, n)
            }
            _ => (
                f32::from_bits(
                    ((((next() % 10) + 123) as u32) << 23) | (next() as u32 & 0x7F_FFFF),
                ),
                f32::from_bits(
                    ((((next() % 10) + 123) as u32) << 23) | (next() as u32 & 0x7F_FFFF),
                ),
            ),
        };
        if keep(pa, pb) {
            a.push(if r & 0x100 != 0 { -pa } else { pa });
            b.push(if r & 0x200 != 0 { -pb } else { pb });
        }
    }
    let fbuf = |v: &[f32]| {
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        TypedBuffer::new(ElementKind::F32, vec![v.len() as i64], vec![1], bytes)
    };
    let id = ScalarExpr::Add(
        Box::new(ScalarExpr::Mul(
            Box::new(ScalarExpr::Exec(ExecId::BlockIdx(0))),
            Box::new(ScalarExpr::Exec(ExecId::BlockDim(0))),
        )),
        Box::new(tid()),
    );
    let at = |buffer| Place::Logical {
        buffer,
        coords: vec![id.clone()],
    };
    let mut k = KernelFn::new(
        "div_many",
        ElementKind::F32,
        vec![
            Param::buffer("a", ElementKind::F32, BufferRole::Read, Some(1)),
            Param::buffer("b", ElementKind::F32, BufferRole::Read, Some(1)),
            Param::buffer("o", ElementKind::F32, BufferRole::Write, Some(1)),
        ],
        vec![
            LocalDecl::scalar(ElementKind::F32),
            LocalDecl::scalar(ElementKind::F32),
        ],
        Block(vec![
            Stmt::Load {
                local: 0,
                place: at(0),
            },
            Stmt::Load {
                local: 1,
                place: at(1),
            },
            Stmt::Store {
                place: at(2),
                value: ScalarExpr::Div(
                    Box::new(ScalarExpr::Local(0)),
                    Box::new(ScalarExpr::Local(1)),
                ),
            },
        ]),
    );
    k.launch = Some(LaunchShape::new([(N / 256) as u32, 1, 1], [256, 1, 1]));
    let o = fbuf(&vec![0.0; N]);
    oracle_case(
        "div_f32_many",
        k,
        vec![
            KernelArg::Buffer(fbuf(&a)),
            KernelArg::Buffer(fbuf(&b)),
            KernelArg::Buffer(o),
        ],
    )
}

/// `AtomicCasWeak` as a plain `InterlockedCompareExchange`: one thread, `c = [5, 0, 0, 0, 0]`. The first weak CAS
/// (expect 5, desire 9) matches, so it stores: `old` 5, `stored` true, `c[0]` 9. The second (expect 5, desire 11) finds 9:
/// `old` 9, `stored` false, `c[0]` unchanged. Written to `c[1..5]`. Expected bytes are written by hand, not taken from the
/// oracle, whose weak CAS fails the first store on purpose.
fn cas_weak_case() -> Case {
    use unpopped::kernel::MemoryOrder;
    let cell = |i: i64| Place::Logical {
        buffer: 0,
        coords: vec![u(i)],
    };
    let weak = |expected: i64, desired: i64, old: u32, stored: u32| Stmt::AtomicCasWeak {
        place: cell(0),
        expected: u(expected),
        desired: u(desired),
        old: Some(old),
        stored,
        order: MemoryOrder::Relaxed,
        failure: MemoryOrder::Relaxed,
        scope: Scope::Device,
    };
    let flag = |at: i64, stored: u32| Stmt::If {
        cond: ScalarExpr::Local(stored),
        then: Block(vec![Stmt::Store {
            place: cell(at),
            value: u(1),
        }]),
        els: Block(vec![Stmt::Store {
            place: cell(at),
            value: u(0),
        }]),
    };
    let mut k = KernelFn::new(
        "cas_weak",
        U32,
        vec![Param::buffer("c", U32, BufferRole::ReadWrite, Some(1))],
        vec![
            LocalDecl::scalar(U32),
            LocalDecl::scalar(ElementKind::Bool),
            LocalDecl::scalar(U32),
            LocalDecl::scalar(ElementKind::Bool),
        ],
        Block(vec![
            weak(5, 9, 0, 1),
            Stmt::Store {
                place: cell(1),
                value: ScalarExpr::Local(0),
            },
            flag(2, 1),
            weak(5, 11, 2, 3),
            Stmt::Store {
                place: cell(3),
                value: ScalarExpr::Local(2),
            },
            flag(4, 3),
        ]),
    );
    k.launch = Some(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    let ubuf = |v: &[u32]| {
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        TypedBuffer::new(U32, vec![v.len() as i64], vec![1], bytes)
    };
    Case {
        name: "cas_weak_u32".to_string(),
        kernel: k,
        args: vec![KernelArg::Buffer(ubuf(&[5, 0, 0, 0, 0]))],
        expected: vec![(0, ubuf(&[9, 5, 1, 9, 0]))],
        ulps: 0,
    }
}

fn fbuf(vals: &[f32]) -> TypedBuffer {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    TypedBuffer::new(ElementKind::F32, vec![vals.len() as i64], vec![1], bytes)
}

/// E14: each of 64 threads copies 4 elements of `a` into its slice of a Shared tile with `CopyAsync` (commit, wait, block
/// barrier), then writes the second element of the slice of the thread opposite it. The Slang emitter lowers the copy as a
/// plain per-thread loop; the barrier publishes the tile.
fn copy_async_case() -> Case {
    let c = |v: i128| ScalarExpr::ConstInt(v, ElementKind::U32);
    let times4 = |e: ScalarExpr| ScalarExpr::Mul(Box::new(e), Box::new(c(4)));
    let body = vec![
        Stmt::CopyAsync {
            dst: Place::Alloc {
                alloc: 0,
                index: times4(tid()),
            },
            src: Place::Logical {
                buffer: 0,
                coords: vec![times4(tid())],
            },
            elems: 4,
            valid: None,
            cache: CacheHint::Auto,
            l2_prefetch: None,
        },
        Stmt::AsyncCommit,
        Stmt::AsyncWait { pending: 0 },
        Stmt::barrier(Scope::Block),
        Stmt::Load {
            local: 0,
            place: Place::Alloc {
                alloc: 0,
                index: ScalarExpr::Add(
                    Box::new(times4(ScalarExpr::Sub(Box::new(c(63)), Box::new(tid())))),
                    Box::new(c(1)),
                ),
            },
        },
        Stmt::Store {
            place: Place::Logical {
                buffer: 1,
                coords: vec![tid()],
            },
            value: ScalarExpr::Local(0),
        },
    ];
    let mut k = KernelFn::new(
        "copy_async",
        ElementKind::F32,
        vec![
            Param::buffer("a", ElementKind::F32, BufferRole::Read, Some(1)),
            Param::buffer("out", ElementKind::F32, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(ElementKind::F32)],
        Block(body),
    )
    .with_allocs(vec![AllocDecl::new(
        "tile",
        MemorySpace::Shared,
        ElementKind::F32,
        Extent::Static(256),
    )]);
    k.launch = Some(LaunchShape::new([64, 1, 1], [1, 1, 1]));
    let a: Vec<f32> = (0..256).map(|i| i as f32 * 0.5 + 1.0).collect();
    oracle_case(
        "copy_async_f32",
        k,
        vec![
            KernelArg::Buffer(fbuf(&a)),
            KernelArg::Buffer(fbuf(&[0.0; 64])),
        ],
    )
}

/// B4: a strided `LoadLanes` under a mask (lanes 0 and 2 on, 1 and 3 off, fill 9.0) and a strided `StoreLanes` under the
/// same mask, 32 threads each at element `tid * 8`. A masked-off store lane must leave `out` at its initial 99.
fn lane_access_case(masked: bool) -> Case {
    let u = |v: i128| ScalarExpr::ConstInt(v, ElementKind::U32);
    let at = |b: u32| Place::Logical {
        buffer: b,
        coords: vec![ScalarExpr::Mul(Box::new(tid()), Box::new(u(8)))],
    };
    let (mask, fill) = if masked {
        (Some(1), Some(2))
    } else {
        (None, None)
    };
    let body = vec![
        Stmt::Let {
            local: 1,
            init: ScalarExpr::Pack(vec![u(1), u(0), u(1), u(0)]),
        },
        Stmt::Let {
            local: 2,
            init: ScalarExpr::Pack(vec![ScalarExpr::Const(9.0); 4]),
        },
        Stmt::LoadLanes {
            local: 0,
            place: at(0),
            stride: u(2),
            mask,
            fill,
        },
        Stmt::StoreLanes {
            place: at(1),
            value: 0,
            stride: u(1),
            mask,
        },
    ];
    let mut k = KernelFn::new(
        "lanes",
        ElementKind::F32,
        vec![
            Param::buffer("a", ElementKind::F32, BufferRole::Read, Some(1)),
            Param::buffer("out", ElementKind::F32, BufferRole::Write, Some(1)),
        ],
        vec![
            LocalDecl::packed(ElementKind::F32, 4),
            LocalDecl::packed(ElementKind::U32, 4),
            LocalDecl::packed(ElementKind::F32, 4),
        ],
        Block(body),
    );
    k.launch = Some(LaunchShape::new([32, 1, 1], [1, 1, 1]));
    let a: Vec<f32> = (0..256).map(|i| i as f32 + 100.0).collect();
    oracle_case(
        if masked {
            "lane_access_masked_f32"
        } else {
            "lane_access_f32"
        },
        k,
        vec![
            KernelArg::Buffer(fbuf(&a)),
            KernelArg::Buffer(fbuf(&[99.0; 256])),
        ],
    )
}

fn f16bits(v: f32) -> u16 {
    // exact for the values used here: a normal f16 (|v| in 2^-14..65504) or zero
    if v == 0.0 {
        return 0;
    }
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    assert!((1..31).contains(&exp), "not a normal f16: {v}");
    assert_eq!(b & 0x1fff, 0, "not exactly an f16: {v}");
    sign | ((exp as u16) << 10) | ((b >> 13) & 0x3ff) as u16
}

fn hbuf(vals: &[f32]) -> TypedBuffer {
    let bytes: Vec<u8> = vals
        .iter()
        .flat_map(|v| f16bits(*v).to_le_bytes())
        .collect();
    TypedBuffer::new(ElementKind::F16, vec![vals.len() as i64], vec![1], bytes)
}

/// E15: one warp runs the dense f16-in, f32-accumulate `m16n8k16` atom (each lane loads its A, B and C fragment values from
/// buffers and stores its D values). The Slang emitter lowers it through a 16x16x16 cooperative matrix, B zero-padded.
fn mma_case(name: &str, a: &[f32], b: &[f32], c: &[f32]) -> Case {
    let atom = MmaAtom::nvidia_m16n8k16_f16_f32();
    let u = |v: i128| ScalarExpr::ConstInt(v, ElementKind::U32);
    let at = |buf: u32, per_lane: i128, v: i128| Place::Logical {
        buffer: buf,
        coords: vec![ScalarExpr::Add(
            Box::new(ScalarExpr::Mul(Box::new(tid()), Box::new(u(per_lane)))),
            Box::new(u(v)),
        )],
    };
    let frag = |alloc: u32, v: i128| Place::Alloc { alloc, index: u(v) };
    let mut body = Vec::new();
    let mut locals = Vec::new();
    fn mv(
        body: &mut Vec<Stmt>,
        locals: &mut Vec<LocalDecl>,
        load: Place,
        store: Place,
        ty: ElementKind,
    ) {
        let l = locals.len() as u32;
        locals.push(LocalDecl::scalar(ty));
        body.push(Stmt::Load {
            local: l,
            place: load,
        });
        body.push(Stmt::Store {
            place: store,
            value: ScalarExpr::Local(l),
        });
    }
    for v in 0..8 {
        mv(
            &mut body,
            &mut locals,
            at(0, 8, v),
            frag(0, v),
            ElementKind::F16,
        );
    }
    for v in 0..4 {
        mv(
            &mut body,
            &mut locals,
            at(1, 4, v),
            frag(1, v),
            ElementKind::F16,
        );
        mv(
            &mut body,
            &mut locals,
            at(2, 4, v),
            frag(2, v),
            ElementKind::F32,
        );
    }
    body.push(Stmt::Mma {
        atom: atom.clone(),
        a: 0,
        b: 1,
        c: 2,
        d: 3,
        extra: vec![],
    });
    for v in 0..4 {
        mv(
            &mut body,
            &mut locals,
            frag(3, v),
            at(3, 4, v),
            ElementKind::F32,
        );
    }
    let private = |n: &str, e, len| AllocDecl::new(n, MemorySpace::Private, e, Extent::Static(len));
    let mut k = KernelFn::new(
        "mma",
        ElementKind::F32,
        vec![
            Param::buffer("a", ElementKind::F16, BufferRole::Read, Some(1)),
            Param::buffer("b", ElementKind::F16, BufferRole::Read, Some(1)),
            Param::buffer("c", ElementKind::F32, BufferRole::Read, Some(1)),
            Param::buffer("d", ElementKind::F32, BufferRole::Write, Some(1)),
        ],
        locals,
        Block(body),
    )
    .with_allocs(vec![
        private("fa", ElementKind::F16, 8),
        private("fb", ElementKind::F16, 4),
        private("fc", ElementKind::F32, 4),
        private("fd", ElementKind::F32, 4),
    ]);
    k.launch = Some(LaunchShape::new([32, 1, 1], [1, 1, 1]).with_subgroup(32, 32));
    let mut case = oracle_case(
        name,
        k,
        vec![
            KernelArg::Buffer(hbuf(a)),
            KernelArg::Buffer(hbuf(b)),
            KernelArg::Buffer(fbuf(c)),
            KernelArg::Buffer(fbuf(&[0.0; 128])),
        ],
    );
    case.ulps = 8;
    case
}

/// The three dense f16 `Mma` cases: small values, a zero accumulator, and the largest finite f16 inputs.
fn mma_cases() -> Vec<Case> {
    // positive values only, so a different summation order stays within a few ulps
    let small = |n: usize, seed: u32| -> Vec<f32> {
        let mut x = seed;
        (0..n)
            .map(|_| {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                ((x >> 24) % 32) as f32 / 16.0
            })
            .collect()
    };
    vec![
        mma_case(
            "mma_f16_small",
            &small(256, 1),
            &small(128, 2),
            &small(128, 3),
        ),
        mma_case(
            "mma_f16_zero_acc",
            &small(256, 4),
            &small(128, 5),
            &[0.0; 128],
        ),
        // largest finite f16 everywhere: each product is 4.29e9, each sum 6.9e10, on top of a large accumulator
        mma_case(
            "mma_f16_max",
            &[65504.0; 256],
            &[65504.0; 128],
            &[1.0e30; 128],
        ),
    ]
}

#[test]
fn a_dense_f16_mma_agrees_with_the_oracle_on_every_vulkan_device() {
    let devs = selected_devices();
    let cases = mma_cases();
    let mut failed = Vec::new();
    for (d, name) in &devs {
        for case in &cases {
            match judge(*d, case) {
                Ok(()) => println!("{name}: {} ok", case.name),
                Err(e) => failed.push(format!("{name}: {} -> {e}", case.name)),
            }
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

#[test]
fn shared_barrier_atomic_and_3d_id_cases_agree_on_every_vulkan_device() {
    let devs = selected_devices();
    let cases = vec![
        histogram_case(8, 1),
        histogram_case(12, 3),
        histogram_case(4, 2),
        ids_3d_case(),
        buffer_range_case(),
        div_f32_many_case(),
        cas_weak_case(),
        copy_async_case(),
        lane_access_case(true),
        lane_access_case(false),
    ];
    let (mut failed, mut declined) = (Vec::new(), Vec::new());
    for (d, name) in &devs {
        let d = *d;
        for case in &cases {
            match judge(d, case) {
                Ok(()) => println!("{name}: {} ok", case.name),
                Err(e) if e.starts_with("DECLINED") => {
                    println!("{name}: {} {e}", case.name);
                    declined.push(format!("{name}: {}", case.name));
                }
                Err(e) => failed.push(format!("{name}: {} -> {e}", case.name)),
            }
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
    let total = devs.len() * cases.len();
    println!("declined {} of {total} runs: {declined:?}", declined.len());
    assert!(
        declined.len() < total,
        "every run was declined: nothing was compared"
    );
}

/// What the device reports about its subgroup size, as read back through Vulkan: the default width a shader sees and the
/// range a pipeline may pin. This is the API's statement, not a count taken inside a running shader.
fn subgroup_line(physical: &vulkane::safe::PhysicalDevice) -> String {
    match physical.subgroup_properties() {
        None => "subgroup properties unavailable (API below 1.1)".into(),
        Some(sp) => match sp.size_control {
            Some(sc) => format!(
                "default subgroup size {}, pinnable {}..={} (compute {})",
                sp.subgroup_size,
                sc.min_subgroup_size,
                sc.max_subgroup_size,
                sc.required_subgroup_size_stages
                    .contains(ShaderStageFlags::COMPUTE)
            ),
            None => format!(
                "default subgroup size {}, size not pinnable",
                sp.subgroup_size
            ),
        },
    }
}

/// The subgroup report of compute device `dev`, from an API-1.1 instance.
fn device_subgroup_line(dev: usize) -> String {
    let inst = Instance::new(InstanceCreateInfo {
        application_name: Some("unpopped-harness-launch"),
        api_version: ApiVersion::V1_1,
        ..Default::default()
    })
    .expect("instance");
    let physical = inst
        .enumerate_physical_devices()
        .expect("enumerate")
        .into_iter()
        .filter(|pd| pd.find_queue_family(QueueFlags::COMPUTE).is_some())
        .nth(dev)
        .expect("device");
    subgroup_line(&physical)
}

/// Every local case at the default subgroup size and pinned to each of 32 and 64; a size the device does not list is
/// skipped by name, and the device's own report of its subgroup size is printed beside each device.
#[test]
fn local_cases_agree_at_the_default_and_at_each_pinned_subgroup_size() {
    let devs = selected_devices();
    let mut cases = vec![
        histogram_case(8, 1),
        ids_3d_case(),
        buffer_range_case(),
        cas_weak_case(),
        copy_async_case(),
        lane_access_case(true),
        lane_access_case(false),
    ];
    cases.extend(mma_cases());
    let (mut failed, mut compared) = (Vec::new(), 0usize);
    for (d, name) in &devs {
        println!("{name}: {}", device_subgroup_line(*d));
        for case in &cases {
            for pin in [None, Some(32), Some(64)] {
                match judge_pinned(*d, case, pin) {
                    Ok(()) => {
                        compared += 1;
                        println!("{name}: {} pin {pin:?} ok", case.name);
                    }
                    Err(e) if e.starts_with("SKIPSIZE") => {
                        println!("{name}: {} pin {pin:?} skipped: {e}", case.name);
                    }
                    Err(e) if e.starts_with("DECLINED") => {
                        println!("{name}: {} pin {pin:?} {e}", case.name);
                    }
                    Err(e) => failed.push(format!("{name}: {} pin {pin:?} -> {e}", case.name)),
                }
            }
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
    assert!(compared > 0, "nothing was compared");
}
