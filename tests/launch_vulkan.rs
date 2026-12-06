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
use unpopped::kernel::{BufferRole, ParamKind};
use unpopped::launch_cases::{launch_cases, LaunchCase};
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped_harness::vulkan::{slang_to_spirv, vulkan_devices};
use vulkane::safe::{
    AccessFlags, ApiVersion, Buffer, BufferCreateInfo, BufferUsage, CommandPool, ComputePipeline,
    DescriptorPool, DescriptorPoolSize, DescriptorSetLayout, DescriptorSetLayoutBinding,
    DescriptorType, DeviceCreateInfo, DeviceFeatures, DeviceMemory, Fence, Instance,
    InstanceCreateInfo, MemoryPropertyFlags, PipelineLayout, PipelineStage, QueueCreateInfo,
    QueueFlags, ShaderModule, ShaderStageFlags,
};

#[path = "launch_support/cc.rs"]
mod cc;
#[allow(dead_code, reason = "shared support included whole by #[path]")]
#[path = "launch_support/kernel_run.rs"]
mod kernel_run;

fn work() -> PathBuf {
    std::env::temp_dir().join("unpopped-harness-launch-vulkan")
}

fn ve<E: std::fmt::Display>(what: &'static str) -> impl FnOnce(E) -> String {
    move |e| format!("{what}: {e}")
}

/// Run `case` on compute device `dev` and return the bytes of every buffer parameter, by parameter index.
fn run_on_device(dev: usize, case: &LaunchCase) -> Result<Vec<(usize, Vec<u8>)>, String> {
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
        api_version: ApiVersion::V1_0,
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
    let feats = DeviceFeatures::new().with_shader_int64();
    let device = physical
        .create_device(DeviceCreateInfo {
            queue_create_infos: &[QueueCreateInfo::single(qf)],
            enabled_features: Some(&feats),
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
    let pipeline =
        ComputePipeline::new(&device, &layout, &shader, "main").map_err(ve("pipeline"))?;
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
fn judge(dev: usize, case: &LaunchCase) -> Result<(), String> {
    let got = run_on_device(dev, case)?;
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
        if r.is_err() {
            return Err(format!("{}: written buffer {idx} differs", case.name));
        }
    }
    Ok(())
}

#[test]
fn every_shared_launch_case_agrees_on_every_vulkan_device() {
    let devs = vulkan_devices().unwrap();
    assert!(!devs.is_empty(), "no Vulkan compute device");
    let (mut failed, mut declined) = (Vec::new(), Vec::new());
    for (d, name) in devs.iter().enumerate() {
        for case in launch_cases() {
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
