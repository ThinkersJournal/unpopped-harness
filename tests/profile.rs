// SPDX-License-Identifier: MIT OR Apache-2.0
//! Harness B and C: device-free, so they run on any runner.

use unpopped_harness::bench::UNARY_OPS;
use unpopped_harness::profile::{
    hotspots, profile_binary, profile_ternary, profile_unary, EmitterRow, OpProfile, EMITTERS,
};

#[test]
fn every_op_has_a_row_per_emitter_with_distinct_fingerprints() {
    let p = profile_unary(2);
    assert_eq!(p.len(), UNARY_OPS.len());
    for row in &p {
        assert_eq!(row.emitters.len(), EMITTERS.len(), "{}", row.op);
        assert!(row.ir_hash.starts_with("sha256:") && row.ir_bytes > 0);
        for e in &row.emitters {
            assert!(e.emit_ns > 0, "{} {}", row.op, e.emitter);
            // Exactly one of: emitted (hash, bytes) or declined (text).
            assert_eq!(e.source_hash.is_some(), e.declined.is_none());
            assert_eq!(
                e.source_bytes > 0,
                e.declined.is_none(),
                "{} {}",
                row.op,
                e.emitter
            );
        }
        // Emitters that emitted spell different languages: equal hashes would mean one was not run.
        let mut h: Vec<_> = row
            .emitters
            .iter()
            .filter_map(|e| e.source_hash.as_ref())
            .collect();
        let n = h.len();
        h.sort();
        h.dedup();
        assert_eq!(h.len(), n, "{}", row.op);
    }
    // Distinct ops must fingerprint differently.
    let mut ir: Vec<_> = p.iter().map(|r| &r.ir_hash).collect();
    ir.sort();
    ir.dedup();
    assert_eq!(ir.len(), p.len());
}

#[test]
fn fingerprints_are_deterministic() {
    let a = profile_unary(1);
    let b = profile_unary(1);
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(x.ir_hash, y.ir_hash);
        for (ex, ey) in x.emitters.iter().zip(&y.emitters) {
            assert_eq!(ex.source_hash, ey.source_hash, "{} {}", x.op, ex.emitter);
            assert_eq!(ex.declined, ey.declined, "{} {}", x.op, ex.emitter);
        }
    }
}

fn synthetic(op: &str, ns: [u64; 3]) -> OpProfile {
    OpProfile {
        op: op.into(),
        ir_hash: String::new(),
        ir_bytes: 0,
        text_roundtrip_ns: 0,
        emitters: EMITTERS
            .iter()
            .zip(ns)
            .map(|(e, emit_ns)| EmitterRow {
                emitter: e,
                source_hash: Some(String::new()),
                source_bytes: 1,
                declined: None,
                emit_ns,
            })
            .collect(),
    }
}

/// Planted outlier: one op 10x slower on one emitter only must be found, and only there.
#[test]
fn hotspot_finds_the_planted_outlier_and_only_it() {
    let mut ps: Vec<_> = (0..9)
        .map(|i| synthetic(&format!("op{i}"), [100, 200, 300]))
        .collect();
    ps.push(synthetic("slow", [100, 2000, 300]));
    let h = hotspots(&ps, 3.0);
    assert_eq!(h.len(), 1, "{h:?}");
    assert_eq!((h[0].op.as_str(), h[0].emitter), ("slow", "cuda"));
    assert!((h[0].ratio - 10.0).abs() < 1e-9);
    // Control: a uniform corpus has none.
    let flat: Vec<_> = (0..5)
        .map(|i| synthetic(&format!("f{i}"), [5, 5, 5]))
        .collect();
    assert!(hotspots(&flat, 3.0).is_empty());
}

/// A declined row is excluded from the hotspots. The decline is planted, because which ops the
/// published emitters decline changes between releases (Slang's `erf` stopped declining).
#[test]
fn declined_rows_are_excluded_from_hotspots() {
    let mut ps: Vec<_> = (0..9)
        .map(|i| synthetic(&format!("op{i}"), [100, 200, 300]))
        .collect();
    ps.push(synthetic("slow", [100, 2000, 300]));
    // Control: while it has source, the slow row is a hotspot.
    assert_eq!(hotspots(&ps, 3.0).len(), 1);
    let row = &mut ps.last_mut().unwrap().emitters[1];
    row.declined = Some("planted decline".into());
    row.source_hash = None;
    row.source_bytes = 0;
    assert!(hotspots(&ps, 3.0).is_empty());
}

/// Every real row records exactly one of a source hash or a decline text.
#[test]
fn every_row_has_source_or_a_decline() {
    for p in profile_unary(1) {
        for e in &p.emitters {
            assert_ne!(e.source_hash.is_some(), e.declined.is_some(), "{e:?}");
        }
    }
}

fn corpora() -> [(&'static str, Vec<OpProfile>); 2] {
    [
        ("binary", profile_binary(1)),
        ("ternary", profile_ternary(1)),
    ]
}

#[test]
fn binary_and_ternary_corpora_profile_every_op_on_every_emitter() {
    for (kind, p) in corpora() {
        assert!(p.len() >= 3, "{kind}: corpus too small to mean anything");
        for row in &p {
            assert_eq!(row.emitters.len(), EMITTERS.len(), "{kind} {}", row.op);
            assert!(row.ir_hash.starts_with("sha256:") && row.text_roundtrip_ns > 0);
            for e in &row.emitters {
                assert_eq!(e.source_hash.is_some(), e.declined.is_none());
                assert_eq!(e.source_bytes > 0, e.declined.is_none());
            }
        }
        let mut ir: Vec<_> = p.iter().map(|r| &r.ir_hash).collect();
        ir.sort();
        ir.dedup();
        assert_eq!(ir.len(), p.len(), "{kind}: two ops share an IR fingerprint");
        // Control: cpu-c emits the arithmetic bodies, so a corpus where every cell declined would be
        // a wiring bug, not a finding.
        assert!(
            p.iter()
                .any(|r| r.emitters.iter().any(|e| e.declined.is_none())),
            "{kind}: nothing emitted anywhere"
        );
    }
}

#[test]
fn binary_and_ternary_fingerprints_are_deterministic() {
    for ((kind, a), (_, b)) in corpora().into_iter().zip(corpora()) {
        for (x, y) in a.iter().zip(&b) {
            assert_eq!(x.ir_hash, y.ir_hash, "{kind} {}", x.op);
            for (ex, ey) in x.emitters.iter().zip(&y.emitters) {
                assert_eq!(
                    ex.source_hash, ey.source_hash,
                    "{kind} {} {}",
                    x.op, ex.emitter
                );
                assert_eq!(ex.declined, ey.declined, "{kind} {} {}", x.op, ex.emitter);
            }
        }
    }
}
