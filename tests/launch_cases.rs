// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Leg A of the launch cases: the oracle's launch interpreter against the reference emitter.** Every case of the shared
//! `unpopped::launch_cases` corpus (strided, pitched, flipped and broadcast `Place::Logical` views; odd blocks; grids) plus
//! three local launch shapes (a Shared histogram with barriers, 3-D thread and block ids) is run by
//! `oracle::kernel_launch::run_launch` and by `CpuC::lower_kernel` compiled with a host C compiler: exact for integers,
//! `case.ulps` ULPs for `F32`. Test-only: this crate exports no launch API.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{AtomicOp, Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt};
use unpopped::launch_cases::launch_cases;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped_vocab::ElementKind;

#[path = "launch_support/cc.rs"]
mod cc;
#[allow(dead_code, reason = "shared support included whole by #[path]")]
#[path = "launch_support/kernel_run.rs"]
mod kernel_run;
#[allow(dead_code, reason = "shared support included whole by #[path]")]
#[path = "launch_support/launch_run.rs"]
mod launch_run;
use launch_run::{agree_launch, agree_launch_within};

const I32: ElementKind = ElementKind::I32;
const U32: ElementKind = ElementKind::U32;

#[test]
fn every_shared_launch_case_agrees() {
    let cases = launch_cases();
    assert!(!cases.is_empty());
    for case in cases {
        agree_launch_within(&case.name, &case.kernel, case.args.clone(), case.ulps);
    }
}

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
    let n = vals.len() as i64;
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    TypedBuffer::new(I32, vec![n], vec![1], bytes)
}

/// `if tid < 1 { then }`.
fn thread_zero(then: Vec<Stmt>) -> Stmt {
    Stmt::If {
        cond: ScalarExpr::Binary(BinaryOp::CmpLt, Box::new(tid()), Box::new(u(1))),
        then: Block(then),
        els: Block(vec![]),
    }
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

/// A block of `threads` threads and `blocks` blocks, one `ReadWrite` `I32` buffer, a `Shared`
/// allocation of `bins` `I32` cells, one `I32` local.
fn histogram_kernel(threads: u32, blocks: u32, bins: usize, body: Vec<Stmt>) -> KernelFn {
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
        Extent::Static(bins as u32),
    )]);
    k.launch = Some(LaunchShape::new([threads, 1, 1], [blocks, 1, 1]));
    k
}

/// Each thread counts itself into bin `min(tid, 3)` of a Shared histogram; thread `t < 4` then adds the
/// bin to `out[t]`. Two barriers: after the zeroing, and before the read.
#[test]
fn a_shared_histogram_with_two_barriers_agrees() {
    let zero = thread_zero(
        (0..4)
            .map(|b| Stmt::Store {
                place: shared_cell(u(b)),
                value: ci(0),
            })
            .collect(),
    );
    let bin = ScalarExpr::Binary(BinaryOp::Min, Box::new(tid()), Box::new(u(3)));
    let count = Stmt::atomic_rmw(AtomicOp::Add, shared_cell(bin), ci(1));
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
    for (threads, blocks) in [(8, 1), (12, 3), (4, 2)] {
        let k = histogram_kernel(threads, blocks, 4, body.clone());
        agree_launch(
            &format!("hist_{threads}x{blocks}"),
            &k,
            vec![KernelArg::Buffer(ibuf(&[100, 200, 300, 400]))],
        );
    }
}


#[test]
fn three_dimensional_ids_agree() {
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
    // 1 + tx + 10 ty + 100 tz + 1000 bx + 10000 by, so a swapped axis changes the bytes.
    let code = [
        (ExecId::ThreadIdx(0), 1),
        (ExecId::ThreadIdx(1), 10),
        (ExecId::ThreadIdx(2), 100),
        (ExecId::BlockIdx(0), 1000),
        (ExecId::BlockIdx(1), 10000),
    ]
    .into_iter()
    .fold(u(1), |acc, (e, w)| add(acc, mul(id(e), u(w))));
    let place = Place::Logical {
        buffer: 0,
        coords: vec![at],
    };
    let mut k = KernelFn::new(
        "ids",
        U32,
        vec![Param::buffer("o", U32, BufferRole::Write, Some(1))],
        vec![],
        Block(vec![Stmt::Store { place, value: code }]),
    );
    k.launch = Some(LaunchShape::new([4, 3, 2], [2, 3, 1]));
    let n = 4 * 3 * 2 * 2 * 3;
    let out = TypedBuffer::new(U32, vec![n], vec![1], vec![0; 4 * n as usize]);
    agree_launch("ids_3d", &k, vec![KernelArg::Buffer(out)]);
}

