# Changelog

## `0.3.1` — 2026-12-28 (allocated by pm-assist; tests only)

Tests only. `tests/launch_vulkan.rs` requests Vulkan 1.3 and enables `shaderFloat16`, `shaderInt16` and the 16-bit storage features from the capabilities each shader declares, so the `f16` and `bf16` cases run with them on (before, only the `mma` cases had any of them).

## `0.3.0` — `unpopped` 0.166.9, `baracuda-cuda-emit` 0.166.9, `slang-emit` 0.36.0 (Breaking: pre-1.0 major bumps); one `unpopped` in the tree

Tests only; no exported API. `unpopped`, `unpopped-cpu-c`, `unpopped-vocab` 0.157.1 to 0.166.9; `baracuda-cuda-emit` 0.157.1 to 0.166.9; `fishstringer-slang-emit` 0.35.0 to 0.36.0. `baracuda-cuda-emit` now publishes on 0.166.x, so the graph holds a single `unpopped` (0.166.9; `cargo tree -i unpopped` lists the four direct dependents only) and the 0.1.0 blocker is gone. Measured 2026-12-26 under `Global\gpu-run` (vulkane 0.53.0): `cargo check --all-targets` passes and `launch_vulkan` passes (4 tests). On NVIDIA GeForce RTX 4070 Laptop GPU (driver 621.47) and AMD Radeon 610M (driver 0x800161) alike, `f16_fma`, `bf16_fma`, `u4_copy` and `i4_copy` now lower in slang and agree with the oracle (they were declined by name on 0.157.1); `f16_add` and `bf16_add` still agree. `every_shared_launch_case_agrees_on_every_vulkan_device` ran 36 case-runs (2 devices) and declined 2, both `params_block_i32` (a struct parameter), one per device. No case fails. The CUDA leg and the C comparison did not run: this box has no `nvrtc` library and no host C compiler. Version to be allocated by pm-assist.

## `0.2.0` — `unpopped` 0.157.1, `baracuda-cuda-emit` 0.157.1, `slang-emit` 0.35.0 (Breaking: pre-1.0 major bumps); the six new corpus cases on Vulkan

Tests only; no exported API. `unpopped`, `unpopped-cpu-c`, `unpopped-vocab` 0.152.1 to 0.157.1; `baracuda-cuda-emit` 0.152.1 to 0.157.1; `fishstringer-slang-emit` 0.34.0 to 0.35.0; the baracuda driver and nvrtc crates alpha.309 to alpha.310. Every direct dependency is now at its latest on crates.io. Measured 2026-12-24 under `Global\gpu-run` (unpopped 0.157.1, slang-emit 0.35.0, vulkane 0.53.0), `launch_vulkan` and `launch_cases` pass. The six corpus cases added in unpopped 0.156.1: on NVIDIA GeForce RTX 4070 Laptop GPU (driver 621.47) and AMD Radeon 610M (driver 0x800161) alike, `f16_add` and `bf16_add` agree with the oracle; `f16_fma` and `bf16_fma` are declined by name (slang: the unary op `Abs` is not lowered yet); `u4_copy` and `i4_copy` are declined by name (slang: element type `U4`/`I4` is not lowered yet). No case fails. `params_block_i32` stays declined by name (a struct parameter). The CUDA leg and the C comparison of the new cases did not run: this box has no `nvrtc` library and no host C compiler. Version to be allocated by pm-assist.

## `0.1.0` — every direct dependency repinned to the latest that resolves together (Breaking: pre-1.0 major bumps); minimum Rust 1.88

Tests only; no exported API. Breaking by the pre-1.0 rule (the second number): `unpopped`, `unpopped-cpu-c`, `unpopped-vocab` 0.143.12 to 0.152.1; `baracuda-cuda-emit` 0.143.7 to 0.152.1; `fishstringer-slang-emit` 0.33.5 to 0.34.0; `vulkane` 0.50.2 to 0.53.0; the baracuda driver and nvrtc crates alpha.296 to alpha.309; `sha2` 0.11.0 to 0.11.3. `rust-version` is 1.85 to 1.88 (`vulkane` 0.53 and `baracuda-cuda-emit` 0.152 need it). Not at latest, with the blocker named: `unpopped` 0.157.1 and `slang-emit` 0.35.0 exist, but `baracuda-cuda-emit` 0.152.1 (its latest) requires `unpopped` `~0.152.1` while `slang-emit` 0.35.0 requires `^0.157.1`, so the two emitters cannot share one `unpopped` until `baracuda-cuda-emit` publishes on 0.157.x. Measured 2026-12-24 under `Global\gpu-run` (unpopped 0.152.1, slang-emit 0.34.0, vulkane 0.53.0): `launch_vulkan` and `launch_cases` all pass. NVIDIA GeForce RTX 4070 Laptop GPU (driver 621.47) and AMD Radeon 610M (driver 0x800161) agree with the oracle on every case that lowers, at the default subgroup size and pinned (the 4070 skips the 64 pin by name); `params_block_i32` is declined by name on both (slang: a struct parameter is not lowered yet). The `f16_add`, `bf16_add`, `f16_fma`, `bf16_fma`, `u4_copy` and `i4_copy` corpus cases (unpopped 0.156.1) are not in this run: they need `unpopped` at or above 0.156.1. Version to be allocated by pm-assist.

## `0.0.28` — the `Mma` case joins the subgroup-pin test

Tests only; no exported API. `a_dense_f16_mma` cases move into `mma_cases()`, and `local_cases_agree_at_the_default_and_at_each_pinned_subgroup_size` now runs them at the default and pinned to 32 and 64. Measured 2026-12-20 under `Global\gpu-run` (unpopped 0.143.12, slang-emit 0.33.5, vulkane 0.50.2): NVIDIA GeForce RTX 4070 Laptop GPU (driver 621.47, default 32, pinnable 32 to 32) agrees with the oracle on all three cases at the default and pinned to 32, and the 64 pin is skipped by name; AMD Radeon 610M (driver 0x800161, default 64, pinnable 32 to 64) agrees on all three at the default, 32 and 64. The Vulkan subgroup report is the API's statement, not a width counted in the shader. Not repinned to unpopped 0.152.1: the published emitters (`slang-emit` 0.33.7 and `baracuda-cuda-emit` 0.143.7) require `unpopped` 0.143.x, so a mixed graph does not compile. Version to be allocated by pm-assist.

## `0.0.27` — `slang-emit` 0.33.5 repinned; a dense f16 `Mma` launch case on Vulkan

Tests only; no exported API. `fishstringer-slang-emit` is repinned to 0.33.5, and `tests/launch_vulkan.rs` gains `a_dense_f16_mma_agrees_with_the_oracle_on_every_vulkan_device` (three cases: small values, a zero accumulator, and largest-finite f16 inputs on a 1e30 accumulator; 8 ulps). The case runs a 32-thread block at the device's default subgroup size, none pinned, and the effective size was not checked. Measured 2026-12-17 under `Global\gpu-run` (unpopped 0.143.12, slang-emit 0.33.5, vulkane 0.50.2): NVIDIA GeForce RTX 4070 Laptop GPU (driver 621.47) and AMD Radeon 610M (driver 0x800161) agree with the oracle on all three. Flipping one expected byte made every run fail. Version to be allocated by pm-assist.

## `0.0.26` — CI: the deny job's cargo-deny action is repinned to the composite action's fixed defaults

- CI: the `deny` job's cargo-deny action is repinned to the composite action's fixed defaults (`--all-features`, the Docker action's argument order).

## `0.0.25` — launch cases on Vulkan can pin the compute stage's subgroup size (`VK_EXT_subgroup_size_control`)

Tests only; no exported API, no emitter change. `tests/launch_vulkan.rs` gains `run_pinned` (a required subgroup size on the compute pipeline, with the extension and the `subgroupSizeControl` feature enabled only when pinning) and `local_cases_agree_at_the_default_and_at_each_pinned_subgroup_size`, which runs the locally built cases at the driver's default and pinned to 32 and 64. A size the device does not list is skipped by name (`SKIPSIZE`), and each device prints what Vulkan reports about its subgroup size: the default width and the pinnable range. That is the API's statement, not a width counted inside a running shader. Measured 2026-12-17 under `Global\gpu-run` (unpopped 0.143.12, slang-emit 0.32.0, vulkane 0.50.2): NVIDIA GeForce RTX 4070 Laptop GPU (driver 621.47) default 32, pinnable 32 to 32, so the 64 pin is skipped and the default and 32 runs agree with the oracle on every case; AMD Radeon 610M (driver 0x800161) default 64, pinnable 32 to 64, and the default, 32 and 64 runs agree on every case. The `Mma` case is not in this entry: it needs `fishstringer-slang-emit` 0.33, which is not on crates.io yet, so its default and pinned runs wait for that repin. Version to be allocated by pm-assist.

## `0.0.24` — every dependency repinned: `unpopped` 0.143.12, `baracuda-cuda-emit` 0.143.7, `vulkane` 0.50.2, `slang-emit` 0.32.0; `CopyAsync` and lane-access launch cases

Tests only; no exported API. Repinned: `unpopped`, `unpopped-cpu-c`, `unpopped-vocab` 0.143.12; `baracuda-cuda-emit` 0.143.7; the driver and nvrtc crates alpha.296; `vulkane` 0.50.2; `slang-emit` 0.32.0. `tests/launch_vulkan.rs` gains `copy_async_f32`, `lane_access_f32` and `lane_access_masked_f32`. Measured 2026-12-16 under `Global\gpu-run` (`cargo test --release --test launch_vulkan`, both tests pass): NVIDIA GeForce RTX 4070 Laptop GPU (driver 621.47) and AMD Radeon 610M (driver 0x800161) agree with the oracle on every case that lowers; `params_block_i32` is declined by name on both. Version to be allocated by pm-assist.

## `0.0.23` — every dependency repinned to the latest published: `unpopped` 0.139.0, `vulkane` 0.49.1, `slang-emit` 0.31.0

Tests only; no exported API. Repinned: `unpopped`, `unpopped-cpu-c`, `unpopped-vocab`, `baracuda-cuda-emit` 0.139.0; the driver and nvrtc crates alpha.281; `vulkane` 0.49.1; `slang-emit` 0.31.0. `tests/launch_vulkan.rs` gains the `buffer_range`, `div_many` and `cas_weak` cases (the ones the pinned emitter does not lower are declined by name). Version allocated by pm-assist.

## `0.0.22` — launch cases on Vulkan: the driver beside every result, and devices selectable by name

Tests only; no exported API. `tests/launch_vulkan.rs` prints each device with its vendor id and driver version as the driver reports them, and `UNPOPPED_VK_DEVICE` (a substring of the device name) runs on the named device only; a name that matches no device fails. Measured 2026-12-16 on the self-hosted box under `Global\gpu-run`, Windows 11, `slangc` 1.4.350.0 SDK: NVIDIA GeForce RTX 4070 Laptop GPU (driver 621.47, raw 0x9b4bc000) and AMD Radeon 610M, 28 of 30 device runs agree with the oracle; the other 2 are `div_f32`, which the Slang emitter declines to lower on both devices. None disagree.

## `0.0.21` — every dependency repinned: `vulkane` 0.42.0, `unpopped` 0.75.9; the emitter-version table matches the lockfile

Tests: `new_shapes` replaces the "top-1 is refused" assertion (a full row sort given a width-1 output, which the published CUDA emitter now generates) with a GPU row sort with indices checked against the oracle at widths 1, 2 and 8; `profile` plants its declined row instead of relying on Slang declining `erf`, which it no longer does.

No API change. Repinned: `unpopped`, `unpopped-cpu-c`, `unpopped-vocab` 0.75.9; `vulkane` 0.42.0 (breaking upstream; the harness needed no source change); `fishstringer-slang-emit` 0.21.2; `baracuda-driver` and `baracuda-nvrtc` 0.1.0-alpha.256; `serde_json` 1.0.157 (RUSTSEC-2026-0649, RUSTSEC-2026-0650). `EMITTER_VERSIONS` in `src/ledger.rs` was stale against the lockfile (0.45.12 / 0.1.0 / 0.45.0), so `emitter_versions_match_the_lockfile` failed; it now names 0.75.9 / 0.21.2 / 0.75.1.

## `0.0.20` — launch cases, leg B: a Shared histogram with barriers and atomics, and 3-D ids, on every Vulkan device; `unpopped` repinned to 0.75.8

Tests only; no exported API. `tests/launch_vulkan.rs` gains the Shared-memory histogram (barriers and atomics) and 3-D thread and block ids, each compared against the oracle on every Vulkan device through Vulkane's public API. Repinned: `unpopped`, `unpopped-cpu-c`, `unpopped-vocab` 0.75.8.

## `0.0.19` — launch cases: the oracle's `run_launch` against the C emitter and the Slang emitter on Vulkan; every dependency repinned

Tests only; no exported API. `tests/launch_cases.rs` runs the shared launch-case corpus (strided, pitched, flipped and broadcast views, odd blocks, grids), a Shared-memory histogram with barriers and 3-D thread and block ids through the oracle and through the reference C emitter compiled by a host C compiler, and requires byte agreement. `tests/launch_vulkan.rs` does the same against the Slang emitter on every Vulkan device through Vulkane's public API (needs `slangc` and a Vulkan driver; a case Slang declines to lower is counted, not failed).
Repinned: `unpopped`, `unpopped-cpu-c`, `unpopped-vocab` 0.75.6; `baracuda-cuda-emit` 0.75.1, `baracuda-driver` and `baracuda-nvrtc` 0.1.0-alpha.255; `vulkane` 0.40.0; `fishstringer-slang-emit` 0.21.1.
Measured 2026-12-06: the C-emitter tests all pass; on Vulkan 20 of 22 device runs agree, and the other two are the one case (`div_f32`) that Slang declines to lower, on two devices. Not measured: subgroup and lane-id cases (the C emitter refuses them) and CUDA.

## `0.0.18` — CI only: repin the CodeRipper portfolio workflow

The advisory `portfolio` job moves from coderipper `ee9c3950` (0.9.24) to `af3d6876` (tag `v0.48.14`, which installs CodeRipper 0.48.12): the pin was far behind the newest published tool. The job stays advisory and non-blocking; no rule is silenced. No code change.

## `0.0.17` — first publishable release: every dependency repinned to the newest crates.io versions

Repinned: `unpopped`, `unpopped-cpu-c`, `unpopped-vocab` 0.45.12; `baracuda-cuda-emit` 0.45.0 (`nvrtc`), `baracuda-driver` and `baracuda-nvrtc` 0.1.0-alpha.139; `vulkane` 0.21.1; `unpopped-slang` 0.22.0 is replaced by `fishstringer-slang-emit` 0.1.0 (`unpopped-slang` is deprecated and ends at 0.35.4; the `Slang` backend type moved with it). `publish = false` is removed. One copy of `unpopped` is in the graph (`baracuda-cuda-emit` 0.45.0 and `fishstringer-slang-emit` 0.1.0 both require `unpopped` ^0.45.12). `EMITTER_VERSIONS` and the lockfile test follow the new pins. README gains a patent note (what the harness does, no claim reading done, board 431 and board 434 C of 2026-11-13 quoted, with the reading that the harness compares outputs and does not itself lower or perform the operations).
Not re-measured: the GPU and Vulkan tests need a self-hosted runner, so no device result is claimed for the new pins; the 0.0.16 measurements were taken on the old ones.

## `0.0.16` — C14: do Vulkan devices preserve NaN, infinity and the sign of zero?

`tests/vulkan_nan.rs` (needs `slangc` and a Vulkan driver; `UNPOPPED_PROBE=<name>` runs one probe): three Slang probes compared Exact against cpu-c over all 2^32 f32 inputs on every Vulkan device, plus a control (a NaN-blind candidate must be rejected; it is). Probes: `isnan` (`x != x`), `isinf` (`|x| > f32::MAX`), `zero_sign` (class of `1/x`: +inf, -inf or finite). Denormal inputs are waived and counted, because every device tried flushes them (a separate, recorded property).
Measured 2026-10-24 (slangc 1.4.350.0, no `SignedZeroInfNanPreserve` declared by the Slang emitter): **AMD Radeon 610M and NVIDIA RTX 4070 Laptop both: 0 mismatches on all three probes** (waived denormals 0, 0, 12,582,910). So neither device is measured NOT preserving NaN, infinities or the sign of zero through a Slang kernel; the N2 ruling (Unpopped ROADMAP C2) keeps its "no spec text until a device is measured not preserving NaN" precondition unmet.
Not measured: the device's *claim* (`shaderSignedZeroInfNanPreserveFloat32`; `vulkane` 0.16 does not expose it), other Vulkan devices, other ops, and f16/f64. A first draft of the zero probe compared `1/x` itself and reported 486M (AMD) and 592M (4070) mismatches: those were 1-ULP reciprocal differences, not zero handling, so the probe now classifies the reciprocal. Also found on the way: `unpopped-slang` spelled infinity as the C macro `INFINITY` (fixed in Unpopped 0.22.14), so the `isinf` probe uses `|x| > f32::MAX` until the harness depends on a published 0.22.14.

## `0.0.15` — Harness B and C over binary and ternary corpora

`profile::profile_binary` (add, sub, mul, div, mul_add and the ten float `BinaryOp`s in `BINARY_OPS`: 15 ops) and `profile::profile_ternary` (select, mul_add3, sum3), through the same fingerprint, round-trip and per-emitter emit timing as `profile_unary`; the example prints all three. Binary and ternary use alignment 4 (the scalar schedule the comparison harnesses use), unary keeps 256.
Measured 2026-10-24 (200 reps, release): no op reaches 3x its emitter's median in either corpus (emit is 8-14 us everywhere). Slang declines `copysign` and `nextafter`; cpu-c and cuda emit all 15 binary and all 3 ternary ops. Comparison predicates (mask outputs) are not in the corpus.
Tests: `tests/profile.rs` gains per-corpus row/fingerprint checks (distinct IR hashes, declines consistent, determinism, and a control that something emitted).

## `0.0.14` — Harness B and C: stage profile and emitter hotspot map

`profile` (`profile_unary`, `hotspots`; `cargo run --release --example profile`): for every unary op, SHA-256 fingerprints of the IR text and of each emitter's source (cpu-c, cuda, slang), the IR text round trip and `try_generate` timed (minimum of N), and a hotspot map that divides each emit time by that emitter's own median. A decline is recorded as data (`EmitterRow::declined`) and excluded from the median. No device needed. CI: the CodeRipper portfolio pin moves to `ee9c3950` (0.9.24).
Measured 2026-10-24 (39 unary ops, 200 reps, release): no op reaches 3x its emitter's median (emit is 5-11 us everywhere), so there is no emit-time hotspot to dig into. Slang declines 8 ops: erf, gelu, erfc, asinh, acosh, atanh, cbrt, lgamma ("need polyfills"); cpu-c and cuda emit all 39.
Tests: `tests/profile.rs` (planted 10x outlier found and only it, uniform control finds none; fingerprints deterministic; declines recorded and excluded).

## `0.0.13` — CI only: repin the CodeRipper portfolio workflow

The `portfolio` job moves from coderipper `c665210a` to `d14a22b6` (installs 0.9.14, the old SHA installed 0.9.6). No code change.

## `0.0.12` — CI only: advisory CodeRipper portfolio check

Adds a non-blocking `portfolio` job (reusable workflow `ciresnave/coderipper`, pinned by SHA). No code change.

## 0.0.11

Build tooling only: `run_local.bat` pins the installed Windows SDK (10.0.28000.0; it pinned 10.0.26100.0, which is gone, so local builds failed with `LNK1181: kernel32.lib`). No code change.

## 0.0.10

Adopts the Unpopped 0.21 record (now on unpopped 0.22.0 and baracuda-cuda-emit 0.22.0). BREAKING for
this crate's API: the ledger schema is no longer the harness's. `ledger::{Ledger, LedgerEntry, Provenance,
Coverage, CoverageKind, LineError, SCHEMA, Applied}` and `Ledger::current_for` are gone; the file is
`unpopped::exactness::ExactnessLedger` (`parse_jsonl` / `to_jsonl`), whose record now carries the
compiler version (in `DeviceStamp`), the kernel hash, the emitter version and the coverage, and whose
lookup takes the kernel hash, so a stale `Exact` is withheld by Unpopped rather than filtered here.
Kept here: `ledger::{EMITTER_VERSIONS, emitter_version, kernel_hash}` (the lockfile drift test stays),
plus `coverage_of(&Report, seed)`, `write` and `read`. `exactness::unary_f32_record` and
`sampled_record` take the kernel hash and emitter version (and the sampler seed); `vulkan::device_stamp`
now fills in `slangc -v` itself. `tests/ledger.rs` no longer restates the schema (Unpopped tests it).
Verified: fmt, clippy `-D warnings` over all targets, doc, `--lib --test ledger`.

## 0.0.9

`ledger`: the exactness ledger on disk (step 1 of `docs/design-per-device-decline.md` in Unpopped).
JSON Lines, `schema` first (`unpopped-exactness-ledger/1`); each line is a record plus what it was
measured against: `compiler_version` (`vulkan::slangc_version`, since the stamp has the compiler's
arguments but not its version), `kernel_hash` (SHA-256 of the SPIR-V or source that ran),
`emitter_version` (pinned in `ledger::EMITTER_VERSIONS`, which a test checks against `Cargo.lock`)
and `coverage` (exhaustive or sampled, tuples, seed). Unknown fields survive a round trip. An unknown
schema or a malformed line is a typed `LineError` returned with its line number, never a panic and
never silently dropped. Unpopped 0.20.x has no fields for the provenance, so
`Ledger::current_for(compiler_version, kernel_hash)` applies it: an entry measured against another
compiler or kernel is set aside and counted, so a stale `Exact` is not believed. The Vulkan
precision test now writes the ledger, reads it back and takes its answers from the file, with a
stale-hash control. New dependencies: `sha2` 0.11, `serde_json` 1.

## 0.0.8

`double::compare_{unary,binary,ternary}_f64_sampled` and `Kernel::from_{unary,binary,ternary}_f64`:
f64 bodies get the screens f32 has. 2^64 is unwalkable, so every run is a sample and never accepts:
the verdict is `Flushes` or nothing. An operand's class is sign x 11-bit exponent (4096 classes).
Unary visits every class; binary every ordered class pair (4096^2 cells); ternary every class pair of
every operand pair; each adds a 16^arity edge grid. Class coverage is read back from the operand
bits and the driver refuses a run that falls short. `exactness::sampled_record` builds the record
for any element kind. Tests plant defects confined to one class, one class pair (and the outer pair
of a ternary), one edge tuple and subnormals, and pin that `Ulp` measures a 64-bit distance.

## 0.0.7

`ternary::compare_ternary_f32_sampled` and `Kernel::from_ternary_f32`: ternary f32 bodies (Select,
Clamp, Fma) get a screen. 512^3 operand-class cells are too many, so every *pair* of operands is
covered (three operand pairs x 512 x 512 class pairs x `per_cell` triples, the third operand's class
random) plus a 16 x 16 x 16 edge grid. A defect needing all three classes at once is reached only by
chance. A sample never accepts: the verdict is `Flushes` or nothing. The result records cells, edge
triples, seed and sample size.

## 0.0.6

`binary::compare_binary_f32_sampled` and `Kernel::from_binary_f32`: binary f32 bodies get a stratified
screen. Every ordered pair of operand classes (sign x biased exponent, 512 x 512 cells) gets
`per_cell` seeded pairs with corner mantissas, plus a 16 x 16 grid of edge values. The result
records the cells, edge pairs, seed and sample size. A sample never accepts: the verdict is
`Flushes` or nothing (`exactness::verdict_of`). Tests plant defects confined to one operand-class
pair, one edge pair and subnormal pairs; the stratification finds each, and identical kernels
conclude nothing.

## 0.0.5

`exactness::{verdict_of, unary_f32_record}` and `vulkan::device_stamp`: the harness now emits the
`unpopped::exactness` record (Unpopped 0.20.19) for a run. `Exact` only from an accepted
exhaustive run with nothing waived; `Flushes` from any difference, waived or not, or an unwritten
output; a clean sample concludes nothing. The stamp carries the device, API version, vendor and
driver version, and the `slangc` arguments. A test runs the Slang relu on every Vulkan device with
and without `DENORM_PRESERVE` and feeds the records to `precision_of_measured`: the declared
precision follows the measurement on each device. Dependencies move to Unpopped 0.20.19.

## 0.0.4

Docs only: the "cpu-c `Max` vs IR docs" open fact is resolved (Unpopped 0.20.15 corrected the IR comment).

## 0.0.3

`Options::slangc_args` and `vulkan::DENORM_PRESERVE` (`-denorm-mode-fp32 preserve`). With it the
Slang relu is exact against cpu-c over all 2^32 f32 on both AMD Radeon 610M and RTX 4070 Laptop,
`waived == 0` (the 0.0.2 finding was the device flushing negative subnormals by default).
`declares_denorm_preserve` reads the SPIR-V capability word, and a test uses it so a flag that
`slangc` ignored cannot pass for one that took effect. NVIDIA reports
`shaderDenormPreserveFloat32 = false` yet honours the mode, so the property is not a usable gate;
this measurement is.

## 0.0.2

Third target: Vulkan. `vulkan::compare_unary_f32_vulkan` runs an `unpopped-slang` candidate
(`slangc` -> SPIR-V -> `vulkane` 0.16.0) on any Vulkan compute device against the cpu-c
reference, over all 2^32 f32, through the same loop as CUDA (`gpu::compare_with_runner`, factored
out of the CUDA path with no behaviour change). `Report::waived` counts mismatches the caller
declared known (`Options::waive`), kept out of `mismatches` so a test can pin the exact size.

Finding, pinned by `tests/vulkan_target.rs`: on both AMD Radeon 610M and RTX 4070 Laptop the
Slang relu differs from cpu-c/CUDA on exactly the 8,388,607 negative subnormals (the device
flushes them in `x < 0.0`, then returns `x` unchanged). Waived and counted; a second test shows
the waiver does not hide a real bug (`abs` is still rejected).

## 0.0.1

Fix: the first CI run on `windows-latest` failed (`'cl' is not recognized`) because the VS 18
`vcvars64.bat` path was hard-coded and the `UNPOPPED_VCVARS` override named a VS 2022 path that
is not what the runner has. `vcvars()` now asks `vswhere` for the newest install with the C++
tools (override and VS 18 default kept), and `ci.yml` no longer sets the variable.

## 0.0.0

Initial import of the Unpopped test harness from the scratch crate `unpopped-evolve-scratch`:
exhaustive 2^32 f32 kernel comparison (tiers Exact / Ulp(n), never-wrote sentinels), cpu-c and
CUDA targets, per-op and chain timings, planted-bug tests. CI, cargo-deny and an SPDX gate from
day one.
