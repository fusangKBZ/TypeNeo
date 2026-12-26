use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use typeneo_core::neural_rerank::{
    CharLmOnnxBackend, CharVocab, DEFAULT_MAX_CONTEXT_TOKENS,
};
use typeneo_core::{
    CandidateBatch, CandidateItem, ImeCoreError, InputTarget, KeyRange, RerankBackend,
    RerankModelManifest, RerankRequest, RerankScheduler, SlotRange, Utf16Range, WordSeg,
    FLOW_ALL, SOURCE_CORE,
};

fn rerank_v1_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../assets-prebuilt/rerank_v1")
}

fn tiny_mlp_fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_rerank_mlp.onnx")
}

fn unique_temp_dir(label: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "typeneo_charlm_{label}_{}_{nanos}",
        std::process::id()
    ))
}

fn make_cand(id: u64, text: &str, score: f32, full: bool, en: bool) -> CandidateItem {
    CandidateItem {
        candidate_id: id,
        text: text.to_string(),
        syllable_path: vec!["ni".into()],
        alt_paths: vec![],
        consumed_keys: KeyRange { start: 0, end: 2 },
        word_segments: vec![WordSeg {
            seg_idx: 0,
            slot_range: SlotRange { start: 0, end: 1 },
            cand_utf16_range: Utf16Range {
                start: 0,
                end: text.encode_utf16().count() as u32,
            },
            host_utf16_range: None,
            text: text.to_string(),
            code: "ni".into(),
            source_flags: SOURCE_CORE,
            allowed_flows: FLOW_ALL,
        }],
        is_full_coverage: full,
        is_en_whitelist: en,
        source_flags: SOURCE_CORE,
        allowed_flows: FLOW_ALL,
        score,
    }
}

#[derive(Debug, Deserialize)]
struct FloatRefFile {
    cases: Vec<FloatRefCase>,
}

#[derive(Debug, Deserialize)]
struct FloatRefCase {
    #[allow(dead_code)]
    sample_id: String,
    #[serde(default)]
    context_prev: String,
    candidates: Vec<FloatRefCand>,
}

#[derive(Debug, Deserialize)]
struct FloatRefCand {
    text: String,
    #[allow(dead_code)]
    is_full_coverage: bool,
    in_rerank_pool: bool,
    neural_ln: Option<f64>,
}

#[test]
fn manifest_backwards_compat_and_scheduler_dispatch() {
    // 1. Legacy manifest (no tokenizer, no max_context_tokens)
    let legacy_json = r#"{
        "schema_version": 1,
        "model_id": "legacy_mlp",
        "onnx_model_file": "model.onnx",
        "input_dim": 5,
        "gamma_neural": 0.5
    }"#;
    let legacy: RerankModelManifest = serde_json::from_str(legacy_json).unwrap();
    assert!(legacy.tokenizer.is_none());
    assert_eq!(legacy.max_context_tokens, Some(DEFAULT_MAX_CONTEXT_TOKENS));
    assert_eq!(legacy.input_dim, 5);
    assert_eq!(legacy.onnx_model_file.as_deref(), Some("model.onnx"));

    // 2. Manifest-only dispatch (ManifestRerankBackend)
    let dir = unique_temp_dir("dispatch");
    std::fs::create_dir_all(&dir).unwrap();
    let bias_manifest = dir.join("bias.json");
    std::fs::write(
        &bias_manifest,
        serde_json::json!({
            "schema_version": 1,
            "model_id": "bias_only_v1",
            "gamma_neural": 1.0,
            "candidate_biases": { "电脑": 2.5 }
        })
        .to_string(),
    )
    .unwrap();
    let mut sched = RerankScheduler::new();
    assert_eq!(sched.load_from_manifest_path(&bias_manifest), Ok(()));
    assert!(sched.is_loaded());
    let batch = CandidateBatch {
        target: InputTarget::HostEditor,
        session_id: 1,
        input_rev: 1,
        batch_id: 1,
        is_reranked: false,
        default_candidate_id: Some(1),
        items: vec![
            make_cand(1, "电报", -1.0, true, false),
            make_cand(2, "电脑", -2.0, true, false),
        ],
        active_display_path: vec!["dm".into(), "nc".into()],
        has_odd_tail_key: false,
        odd_tail_display: None,
    };
    sched.submit(RerankRequest {
        target: InputTarget::HostEditor,
        session_id: 1,
        input_rev: 1,
        prev_word: None,
        first_pass_batch: batch.clone(),
    });
    let reranked = sched.execute_next(InputTarget::HostEditor, 2, None).unwrap();
    assert!(reranked.is_reranked);
    assert_eq!(reranked.items[0].text, "电脑");

    // 3. Legacy tiny_rerank_mlp.onnx dispatch (OnnxRerankBackend)
    let mlp_path = tiny_mlp_fixture();
    if mlp_path.is_file() {
        let mlp_manifest = dir.join("mlp.json");
        std::fs::write(
            &mlp_manifest,
            serde_json::json!({
                "schema_version": 1,
                "model_id": "tiny_mlp_compat",
                "onnx_model_file": mlp_path.to_string_lossy(),
                "input_dim": 5,
                "gamma_neural": 1.0
            })
            .to_string(),
        )
        .unwrap();
        assert_eq!(sched.load_from_manifest_path(&mlp_manifest), Ok(()));
        assert!(sched.is_loaded());
    }

    // 4. Char-level dispatch errors cleanly on missing file / vocab mismatch
    let vocab_file = dir.join("mini_vocab.json");
    std::fs::write(
        &vocab_file,
        serde_json::json!({
            "schema_version": 1,
            "pad_id": 0,
            "unk_id": 1,
            "bos_id": 2,
            "eos_id": 3,
            "max_context_tokens": 64,
            "vocab_size": 6,
            "tokens": ["<pad>", "<unk>", "<bos>", "<eos>", "电", "脑"]
        })
        .to_string(),
    )
    .unwrap();
    let bad_char_manifest = dir.join("char_missing.json");
    std::fs::write(
        &bad_char_manifest,
        serde_json::json!({
            "schema_version": 1,
            "model_id": "char_missing_v1",
            "file": "does_not_exist.onnx",
            "max_context_tokens": 64,
            "tokenizer": {
                "type": "char_level",
                "file": "mini_vocab.json",
                "vocab_size": 6,
                "pad_id": 0,
                "unk_id": 1,
                "bos_id": 2,
                "eos_id": 3
            }
        })
        .to_string(),
    )
    .unwrap();
    assert_eq!(
        sched.load_from_manifest_path(&bad_char_manifest),
        Err(ImeCoreError::ShardLoadFailed)
    );

    // 5. Real rerank_v1 manifest parses cleanly even if .onnx isn't present
    let real_manifest_path = rerank_v1_dir().join("rerank_manifest.json");
    if real_manifest_path.is_file() {
        let raw = std::fs::read_to_string(&real_manifest_path).unwrap();
        let m: RerankModelManifest = serde_json::from_str(&raw).unwrap();
        let tok = m.tokenizer.expect("expected tokenizer spec");
        assert_eq!(tok.tokenizer_type, "char_level");
        assert_eq!(tok.file, "char_vocab.json");
        assert_eq!(tok.vocab_size, 4402);
        assert_eq!(tok.pad_id, 0);
        assert_eq!(tok.unk_id, 1);
        assert_eq!(tok.bos_id, 2);
        assert_eq!(tok.eos_id, 3);
        assert_eq!(m.max_context_tokens, Some(64));
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn char_vocab_encode_and_pad_match_python_exact() {
    let vocab_json = serde_json::json!({
        "schema_version": 1,
        "pad_id": 0,
        "unk_id": 1,
        "bos_id": 2,
        "eos_id": 3,
        "max_context_tokens": 12,
        "vocab_size": 10,
        "tokens": ["<pad>", "<unk>", "<bos>", "<eos>", "甲", "乙", "丙", "丁", "电", "脑"]
    })
    .to_string();
    let vocab = CharVocab::from_json_str(&vocab_json, None).unwrap();
    assert_eq!(vocab.vocab_size(), 10);

    // Empty text & no prev_word -> [bos, eos]
    assert_eq!(vocab.encode_candidate("", None), (vec![2, 3], vec![1, 1]));

    // Normal word with unknown char -> unk_id (1)
    assert_eq!(
        vocab.encode_candidate("电X脑", None),
        (vec![2, 8, 1, 9, 3], vec![1, 1, 1, 1, 1])
    );

    // max_context_tokens=12 -> max_body=10, ctx_limit=min(8, 10/3)=3
    // prev="甲乙丙丁" -> last 3 chars "乙丙丁"; cand="电脑"
    assert_eq!(
        vocab.encode_candidate("电脑", Some("甲乙丙丁")),
        (vec![2, 5, 6, 7, 8, 9, 3], vec![1, 1, 1, 1, 1, 1, 1])
    );

    // Body truncation keeps LAST max_body (10) chars
    // prev="乙丙丁" (3 chars) + text="甲甲甲甲甲甲甲甲电脑" (10 chars) -> drops "乙丙丁"
    assert_eq!(
        vocab.encode_candidate("甲甲甲甲甲甲甲甲电脑", Some("乙丙丁")),
        (
            vec![2, 4, 4, 4, 4, 4, 4, 4, 4, 8, 9, 3],
            vec![1; 12]
        )
    );

    // pad_batch right-pads with pad_id (0) and mask 0
    let e1 = vocab.encode_candidate("电", None);
    let e2 = vocab.encode_candidate("电脑", None);
    let (ids, mask, bsz, seq) = vocab.pad_batch(&[e1, e2]);
    assert_eq!((bsz, seq), (2, 4));
    assert_eq!(ids, vec![2, 8, 3, 0, 2, 8, 9, 3]);
    assert_eq!(mask, vec![1, 1, 1, 0, 1, 1, 1, 1]);
}

#[test]
fn char_lm_variants_compatibility_parity_and_top8_latency() {
    let base = rerank_v1_dir();
    let vocab_path = base.join("char_vocab.json");
    let ref_path = base.join("float_reference.json");
    let manifest_path = base.join("rerank_manifest.json");
    if !vocab_path.is_file() || !ref_path.is_file() || !manifest_path.is_file() {
        eprintln!("SKIP: rerank_v1 metadata files absent at {}", base.display());
        return;
    }

    let variants = [
        ("fp32", "rerank_fp32.onnx"),
        ("fp16", "rerank_fp16.onnx"),
        ("int8", "rerank_int8.onnx"),
    ];
    if !variants.iter().any(|(_, f)| base.join(f).is_file()) {
        eprintln!("SKIP: no .onnx files present in {}", base.display());
        return;
    }

    let vocab = Arc::new(CharVocab::from_file(&vocab_path, None, Some(64)).unwrap());
    let ref_data: FloatRefFile =
        serde_json::from_str(&std::fs::read_to_string(&ref_path).unwrap()).unwrap();

    // Verify manifest-path auto-dispatch on rerank_manifest.json doesn't panic
    let mut sched = RerankScheduler::new();
    let manifest_res = sched.load_from_manifest_path(&manifest_path);
    println!(
        "MANIFEST_DISPATCH rerank_manifest.json => {:?}",
        manifest_res.as_ref().map(|_| "Ok").map_err(|e| format!("{e:?}"))
    );

    // Prepare a representative Top-8 pool from the first ref case that has 8 pool entries
    let sample_case = ref_data
        .cases
        .iter()
        .find(|c| c.candidates.iter().filter(|x| x.in_rerank_pool).count() == 8)
        .expect("need a ref case with 8 pool candidates");
    let top8_pool: Vec<CandidateItem> = sample_case
        .candidates
        .iter()
        .filter(|x| x.in_rerank_pool)
        .enumerate()
        .map(|(i, c)| make_cand((i + 1) as u64, &c.text, -(i as f32), true, false))
        .collect();
    let top8_pairs: Vec<(&str, Option<&str>)> = top8_pool
        .iter()
        .map(|c| {
            (
                c.text.as_str(),
                if sample_case.context_prev.is_empty() {
                    None
                } else {
                    Some(sample_case.context_prev.as_str())
                },
            )
        })
        .collect();
    let prev_opt = if sample_case.context_prev.is_empty() {
        None
    } else {
        Some(sample_case.context_prev.as_str())
    };

    // Collect parity across ALL dev cases in float_reference.json
    let parity_cases: Vec<&FloatRefCase> = ref_data.cases.iter().collect();

    for (label, fname) in variants {
        let model_path = base.join(fname);
        if !model_path.is_file() {
            println!("VARIANT {label}: SKIP (file missing: {fname})");
            continue;
        }
        let bytes = std::fs::read(&model_path).unwrap();
        let t_load = Instant::now();
        let load_res = CharLmOnnxBackend::from_onnx_bytes_with_detail(&bytes, vocab.clone());
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

        match load_res {
            Err(err_msg) => {
                // Ensure public loader gracefully returns ShardLoadFailed
                assert_eq!(
                    CharLmOnnxBackend::from_files(&model_path, None, &vocab_path, None, Some(64))
                        .err(),
                    Some(ImeCoreError::ShardLoadFailed)
                );
                println!("VARIANT {label}: UNSUPPORTED (load_attempt_ms={load_ms:.2}) err={err_msg}");
            }
            Ok(backend) => {
                println!(
                    "VARIANT {label}: LOADED (size_bytes={}, load_ms={load_ms:.2})",
                    bytes.len()
                );

                // Warmup
                let _ = backend.score_texts_batched_uncached(&top8_pairs).unwrap();
                let _ = backend.score_texts_sequential_uncached(&top8_pairs).unwrap();

                // Parity vs float_reference.json (ORT FP32 reference)
                let mut max_abs_err = 0.0f64;
                let mut sum_abs_err = 0.0f64;
                let mut total_items = 0usize;
                let mut agree_top1 = 0usize;
                let mut total_cases = 0usize;
                for case in &parity_cases {
                    let p_opt = if case.context_prev.is_empty() {
                        None
                    } else {
                        Some(case.context_prev.as_str())
                    };
                    let pool_cands: Vec<&FloatRefCand> =
                        case.candidates.iter().filter(|c| c.in_rerank_pool).collect();
                    if pool_cands.is_empty() {
                        continue;
                    }
                    let req: Vec<(&str, Option<&str>)> =
                        pool_cands.iter().map(|c| (c.text.as_str(), p_opt)).collect();
                    let preds = backend.score_texts_batched_uncached(&req).unwrap();
                    let mut ref_best = (0usize, f64::NEG_INFINITY);
                    let mut pred_best = (0usize, f64::NEG_INFINITY);
                    for (idx, (fc, &pred)) in pool_cands.iter().zip(preds.iter()).enumerate() {
                        let ref_val = fc.neural_ln.expect("pool candidate must have neural_ln");
                        let err = (pred - ref_val).abs();
                        if err > max_abs_err {
                            max_abs_err = err;
                        }
                        sum_abs_err += err;
                        total_items += 1;
                        if ref_val > ref_best.1 {
                            ref_best = (idx, ref_val);
                        }
                        if pred > pred_best.1 {
                            pred_best = (idx, pred);
                        }
                    }
                    if ref_best.0 == pred_best.0 {
                        agree_top1 += 1;
                    }
                    total_cases += 1;
                }
                let mean_abs_err = sum_abs_err / (total_items.max(1) as f64);
                let top1_agree = (agree_top1 as f64) / (total_cases.max(1) as f64);

                // Latency benchmark: 10 iterations Top-8 uncached batched, 5 iterations sequential, cached
                let mut bat_times = Vec::new();
                for _ in 0..10 {
                    let t = Instant::now();
                    let s = backend.score_texts_batched_uncached(&top8_pairs).unwrap();
                    assert_eq!(s.len(), 8);
                    bat_times.push(t.elapsed().as_secs_f64() * 1000.0);
                }
                let mut seq_times = Vec::new();
                for _ in 0..5 {
                    let t = Instant::now();
                    let s = backend.score_texts_sequential_uncached(&top8_pairs).unwrap();
                    assert_eq!(s.len(), 8);
                    seq_times.push(t.elapsed().as_secs_f64() * 1000.0);
                }
                backend.release_cache();
                assert_eq!(backend.cache_len(), 0);
                let t_miss = Instant::now();
                let sc1 = backend.score_candidates(&top8_pool, prev_opt);
                let miss_ms = t_miss.elapsed().as_secs_f64() * 1000.0;
                assert_eq!(sc1.len(), 8);
                assert_eq!(backend.cache_len(), 8);
                let t_hit = Instant::now();
                let sc2 = backend.score_candidates(&top8_pool, prev_opt);
                let hit_ms = t_hit.elapsed().as_secs_f64() * 1000.0;
                assert_eq!(sc2.len(), 8);
                backend.release_cache();
                assert_eq!(backend.cache_len(), 0);

                // Pool isolation check (10 full + 1 prefix + 1 en_whitelist -> only first 8 full scored)
                let mut mixed_pool = Vec::new();
                mixed_pool.push(make_cand(100, "电", -0.5, false, false)); // prefix
                mixed_pool.push(make_cand(101, "ok", -0.6, true, true)); // en_whitelist
                for i in 0..10u64 {
                    mixed_pool.push(make_cand(200 + i, "电脑", -(i as f32) - 1.0, true, false));
                }
                let mut pool_sched = RerankScheduler::new();
                pool_sched.load_backend(Arc::new(backend), 0.6, 5000.0);
                pool_sched.submit(RerankRequest {
                    target: InputTarget::HostEditor,
                    session_id: 1,
                    input_rev: 1,
                    prev_word: prev_opt.map(str::to_string),
                    first_pass_batch: CandidateBatch {
                        target: InputTarget::HostEditor,
                        session_id: 1,
                        input_rev: 1,
                        batch_id: 1,
                        is_reranked: false,
                        default_candidate_id: Some(200),
                        items: mixed_pool.clone(),
                        active_display_path: vec!["dm".into(), "nc".into()],
                        has_odd_tail_key: false,
                        odd_tail_display: None,
                    },
                });
                let rr = pool_sched.execute_next(InputTarget::HostEditor, 2, None);
                if let Some(batch) = rr {
                    assert_eq!(batch.items[0].candidate_id, 100);
                    assert_eq!(batch.items[1].candidate_id, 101);
                    assert_eq!(batch.items[10].candidate_id, 208);
                    assert_eq!(batch.items[11].candidate_id, 209);
                }

                // Avg & min latency
                let bat_avg = bat_times.iter().sum::<f64>() / (bat_times.len() as f64);
                let bat_min = bat_times.iter().copied().fold(f64::INFINITY, f64::min);
                let seq_avg = seq_times.iter().sum::<f64>() / (seq_times.len() as f64);
                let seq_min = seq_times.iter().copied().fold(f64::INFINITY, f64::min);

                // Assert FP32 matches ORT FP32 tightly (< 1e-4 ln)
                if label == "fp32" {
                    assert!(
                        max_abs_err < 1e-4,
                        "fp32 tract-onnx vs ORT FP32 max_abs_err_ln too large: {max_abs_err}"
                    );
                }

                // Latency guard (>50ms) circuit breaker check with wrapped backend
                {
                    struct SlowWrap(Arc<CharLmOnnxBackend>);
                    impl RerankBackend for SlowWrap {
                        fn score_candidates(
                            &self,
                            pool: &[CandidateItem],
                            prev_word: Option<&str>,
                        ) -> std::collections::HashMap<u64, f64> {
                            let res = self.0.score_candidates(pool, prev_word);
                            std::thread::sleep(std::time::Duration::from_millis(55));
                            res
                        }
                        fn release_cache(&self) {
                            self.0.release_cache();
                        }
                    }
                    let inner = Arc::new(
                        CharLmOnnxBackend::from_onnx_bytes(&bytes, vocab.clone()).unwrap(),
                    );
                    let mut g_sched = RerankScheduler::new();
                    g_sched.load_backend(Arc::new(SlowWrap(inner.clone())), 0.6, 50.0);
                    g_sched.submit(RerankRequest {
                        target: InputTarget::HostEditor,
                        session_id: 1,
                        input_rev: 1,
                        prev_word: prev_opt.map(str::to_string),
                        first_pass_batch: CandidateBatch {
                            target: InputTarget::HostEditor,
                            session_id: 1,
                            input_rev: 1,
                            batch_id: 1,
                            is_reranked: false,
                            default_candidate_id: Some(1),
                            items: top8_pool.clone(),
                            active_display_path: vec!["dm".into(), "nc".into()],
                            has_odd_tail_key: false,
                            odd_tail_display: None,
                        },
                    });
                    assert!(g_sched.execute_next(InputTarget::HostEditor, 2, None).is_none());
                    assert!(g_sched.is_paused_for_latency());
                    assert_eq!(inner.cache_len(), 0);
                }

                println!(
                    "VARIANT {label}: parity_cases={total_cases} parity_items={total_items} max_abs_err_ln={max_abs_err:.6e} mean_abs_err_ln={mean_abs_err:.6e} top1_agree={top1_agree:.4} ({agree_top1}/{total_cases}) top8_batch_uncached_avg_ms={bat_avg:.2} top8_batch_uncached_min_ms={bat_min:.2} top8_seq_uncached_avg_ms={seq_avg:.2} top8_seq_uncached_min_ms={seq_min:.2} score_cands_miss_ms={miss_ms:.2} score_cands_hit_ms={hit_ms:.4}"
                );
                let _ = Path::new(&model_path);
            }
        }
    }
}
