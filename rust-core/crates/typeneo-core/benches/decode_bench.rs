use criterion::{black_box, criterion_group, criterion_main, BatchSize, Criterion};
use std::path::PathBuf;
use std::sync::Arc;
use typeneo_core::neural_rerank::{CharLmOnnxBackend, CharVocab};
use typeneo_core::{
    CandidateItem, InputTarget, KeyInput, KeyRange, LayoutId, OnnxRerankBackend, RangeConfidence,
    RerankBackend, SessionConfig, SlotRange, TypeNeoCore, Utf16Range, WordSeg, WriteResult,
    FLOW_ALL, SOURCE_CORE, SOURCE_EXT, SOURCE_USER,
};

fn manifest_path() -> String {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../test-fixtures/golden_sample/prebuilt_wave1/asset_manifest.json")
        .to_string_lossy()
        .into_owned()
}

fn onnx_fixture_bytes() -> Vec<u8> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_rerank_mlp.onnx");
    std::fs::read(p).expect("missing tiny_rerank_mlp.onnx fixture")
}

fn soft_key_for_char(ch: char, ts: u64) -> KeyInput {
    let (key_id, norm_x) = match ch {
        'q' => ("QW", 0.25),
        'w' => ("QW", 0.75),
        'e' => ("ER", 0.25),
        'r' => ("ER", 0.75),
        't' => ("T", 0.50),
        'y' => ("Y", 0.50),
        'u' => ("UI", 0.25),
        'i' => ("UI", 0.75),
        'o' => ("OP", 0.25),
        'p' => ("OP", 0.75),
        'a' => ("AS", 0.25),
        's' => ("AS", 0.75),
        'd' => ("DF", 0.25),
        'f' => ("DF", 0.75),
        'g' => ("GH", 0.25),
        'h' => ("GH", 0.75),
        'j' => ("JK", 0.25),
        'k' => ("JK", 0.75),
        'l' => ("L", 0.50),
        'z' => ("ZX", 0.25),
        'x' => ("ZX", 0.75),
        'c' => ("CV", 0.25),
        'v' => ("CV", 0.75),
        'b' => ("BN", 0.25),
        'n' => ("BN", 0.75),
        'm' => ("M", 0.50),
        _ => panic!("unexpected char {ch}"),
    };
    KeyInput::SoftKeyTouch {
        key_id: key_id.to_string(),
        norm_x,
        norm_y: 0.5,
        monotonic_ts_ms: ts,
    }
}

fn default_cfg() -> SessionConfig {
    SessionConfig {
        layout_id: LayoutId::Standard14,
        hand_mode: typeneo_core::HandMode::Standard,
        keyboard_width_px: 1080,
        readable_source_mask: SOURCE_CORE | SOURCE_EXT | SOURCE_USER,
        allow_learn: true,
        allow_personal_rank: true,
        allow_touch_calib: true,
        allow_neural_rerank: false,
        allow_en_whitelist: true,
    }
}

fn bench_single_key_and_syllable_decode(c: &mut Criterion) {
    let core = TypeNeoCore::new("".into(), manifest_path(), None).unwrap();
    let s1 = core
        .open_session(InputTarget::HostEditor, 1, default_cfg())
        .unwrap();
    s1.push_key(soft_key_for_char('n', 1), None, None).unwrap();

    let s2 = core
        .open_session(InputTarget::HostEditor, 2, default_cfg())
        .unwrap();
    s2.push_key(soft_key_for_char('n', 1), None, None).unwrap();
    s2.push_key(soft_key_for_char('i', 2), None, None).unwrap();

    c.bench_function("single_key_and_syllable_decode", |b| {
        b.iter(|| {
            let b1 = s1.redecode(None, None).unwrap();
            let b2 = s2.redecode(None, None).unwrap();
            black_box((b1.batch_id, b2.batch_id))
        })
    });
}

fn bench_long_sentence_12char_24key_decode(c: &mut Criterion) {
    let core = TypeNeoCore::new("".into(), manifest_path(), None).unwrap();
    let s = core
        .open_session(InputTarget::HostEditor, 1, default_cfg())
        .unwrap();
    for (i, ch) in "wojbtmxxwuqujmifmkxrtcly".chars().enumerate() {
        s.push_key(soft_key_for_char(ch, i as u64 * 10), None, None)
            .unwrap();
    }

    c.bench_function("long_sentence_12char_24key_decode", |b| {
        b.iter(|| {
            let batch = s.redecode(None, None).unwrap();
            black_box(batch.default_candidate_id)
        })
    });
}

fn bench_long_sentence_24key_with_personal_and_touch_ema(c: &mut Criterion) {
    let core = TypeNeoCore::new("".into(), manifest_path(), None).unwrap();
    for i in 0..500u32 {
        core.add_manual_user_word(format!("个人词{i}"), Some(format!("a{}", (b'a' + (i % 26) as u8) as char)));
    }
    for i in 0..100u32 {
        core.add_manual_user_bigram(format!("前词{i}"), format!("后词{i}"), 3);
    }

    let s = core
        .open_session(InputTarget::HostEditor, 1, default_cfg())
        .unwrap();
    // Seed calibrated touch EMA via matured commit
    for (i, ch) in "nizd".chars().enumerate() {
        s.push_key(soft_key_for_char(ch, i as u64 * 10), None, None)
            .unwrap();
    }
    let init_b = s.redecode(None, None).unwrap();
    if let Some(def_id) = init_b.default_candidate_id {
        let p = s
            .prepare_commit(init_b.input_rev, init_b.batch_id, def_id)
            .unwrap();
        s.finish_commit(
            p.commit_id,
            WriteResult::Committed,
            Some(Utf16Range { start: 0, end: 2 }),
            RangeConfidence::Verified,
            1_000,
        )
        .unwrap();
        s.flush_matured_learning(4_500);
    }

    s.clear_composing_with_snapshot();
    for (i, ch) in "wojbtmxxwuqujmifmkxrtcly".chars().enumerate() {
        s.push_key(soft_key_for_char(ch, 5_000 + i as u64 * 10), None, None)
            .unwrap();
    }

    c.bench_function("long_sentence_24key_with_personal_and_touch_ema", |b| {
        b.iter(|| {
            let batch = s.redecode(None, None).unwrap();
            black_box(batch.default_candidate_id)
        })
    });
}

fn bench_neural_rerank_onnx_load_and_infer(c: &mut Criterion) {
    let bytes = onnx_fixture_bytes();
    let pool: Vec<CandidateItem> = (0..8u64)
        .map(|i| CandidateItem {
            candidate_id: i + 1,
            text: format!("候选词{i}"),
            syllable_path: vec!["ni".into(), "hc".into()],
            alt_paths: vec![],
            consumed_keys: KeyRange { start: 0, end: 4 },
            word_segments: vec![WordSeg {
                seg_idx: 0,
                slot_range: SlotRange { start: 0, end: 2 },
                cand_utf16_range: Utf16Range { start: 0, end: 4 },
                host_utf16_range: None,
                text: format!("候选词{i}"),
                code: "nihc".into(),
                source_flags: SOURCE_CORE,
                allowed_flows: FLOW_ALL,
            }],
            is_full_coverage: true,
            is_en_whitelist: false,
            source_flags: SOURCE_CORE,
            allowed_flows: FLOW_ALL,
            score: -(i as f32) * 0.25,
        })
        .collect();
    let backend = OnnxRerankBackend::from_onnx_bytes(&bytes, 5).unwrap();

    c.bench_function("neural_rerank_onnx_load", |b| {
        b.iter(|| {
            let m = OnnxRerankBackend::from_onnx_bytes(black_box(&bytes), 5).unwrap();
            black_box(m.input_dim())
        })
    });

    c.bench_function("neural_rerank_onnx_top8_infer_cached", |b| {
        b.iter(|| {
            let scores = backend.score_candidates(black_box(&pool), Some("去见"));
            black_box(scores.len())
        })
    });

    c.bench_function("neural_rerank_onnx_top8_infer_uncached", |b| {
        b.iter_batched(
            || backend.release_cache(),
            |()| {
                let scores = backend.score_candidates(black_box(&pool), Some("去见"));
                black_box(scores.len())
            },
            BatchSize::PerIteration,
        )
    });
}

fn bench_char_lm_onnx_rerank(c: &mut Criterion) {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../assets-prebuilt/rerank_v1");
    let vocab_path = base.join("char_vocab.json");
    if !vocab_path.is_file() {
        return;
    }
    let Ok(vocab) = CharVocab::from_file(&vocab_path, None, Some(64)) else {
        return;
    };
    let vocab = Arc::new(vocab);
    let words = [
        "电报", "电脑", "点爆", "点保", "点报", "点包", "点宝", "点抱",
    ];
    let pool: Vec<CandidateItem> = words
        .iter()
        .enumerate()
        .map(|(i, w)| CandidateItem {
            candidate_id: (i + 1) as u64,
            text: (*w).to_string(),
            syllable_path: vec!["dm".into(), "nc".into()],
            alt_paths: vec![],
            consumed_keys: KeyRange { start: 0, end: 4 },
            word_segments: vec![WordSeg {
                seg_idx: 0,
                slot_range: SlotRange { start: 0, end: 2 },
                cand_utf16_range: Utf16Range { start: 0, end: 2 },
                host_utf16_range: None,
                text: (*w).to_string(),
                code: "dmnc".into(),
                source_flags: SOURCE_CORE,
                allowed_flows: FLOW_ALL,
            }],
            is_full_coverage: true,
            is_en_whitelist: false,
            source_flags: SOURCE_CORE,
            allowed_flows: FLOW_ALL,
            score: -(i as f32) * 0.25,
        })
        .collect();

    for (label, fname) in [
        ("fp32", "rerank_fp32.onnx"),
        ("fp16", "rerank_fp16.onnx"),
        ("int8", "rerank_int8.onnx"),
    ] {
        let model_path = base.join(fname);
        if !model_path.is_file() {
            continue;
        }
        let Ok(bytes) = std::fs::read(&model_path) else {
            continue;
        };
        let Ok(backend) = CharLmOnnxBackend::from_onnx_bytes(&bytes, vocab.clone()) else {
            continue;
        };
        let bench_name = format!("char_lm_onnx_{label}_top8_uncached");
        c.bench_function(&bench_name, |b| {
            b.iter_batched(
                || backend.release_cache(),
                |()| {
                    let scores = backend.score_candidates(black_box(&pool), None);
                    black_box(scores.len())
                },
                BatchSize::PerIteration,
            )
        });
    }
}

criterion_group!(
    benches,
    bench_single_key_and_syllable_decode,
    bench_long_sentence_12char_24key_decode,
    bench_long_sentence_24key_with_personal_and_touch_ema,
    bench_neural_rerank_onnx_load_and_infer,
    bench_char_lm_onnx_rerank
);
criterion_main!(benches);
