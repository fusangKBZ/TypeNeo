use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use typeneo_core::neural_rerank::{
    extract_unified_pmi_features, CharLmOnnxBackend, CharVocab, P35FusionHead,
    DEFAULT_MAX_CONTEXT_TOKENS,
};
use typeneo_core::{
    apply_fusion_rerank_scores, CandidateBatch, CandidateItem, ImeCoreError, InputTarget, KeyRange,
    RerankBackend, RerankModelManifest, RerankRequest, RerankScheduler, ScoreBreakdown, SlotRange,
    Utf16Range, WordSeg, FLOW_ALL, SOURCE_CORE,
};

fn rerank_v1_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../assets-prebuilt/rerank_v1")
}

fn rerank_v2_fusion_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../assets-prebuilt/rerank_v2_fusion")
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
        first_pass_breakdowns: Default::default(),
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
                    first_pass_breakdowns: Default::default(),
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
                        first_pass_breakdowns: Default::default(),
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

#[test]
fn char_vocab_encode_candidate_masked_ctx_exact_mask() {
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

    // Empty cand, no ctx -> [bos, eos], mask [1, 1]
    assert_eq!(
        vocab.encode_candidate_masked_ctx("", None),
        (vec![2, 3], vec![1, 1])
    );

    // No ctx -> all mask 1
    assert_eq!(
        vocab.encode_candidate_masked_ctx("电脑", None),
        (vec![2, 8, 9, 3], vec![1, 1, 1, 1])
    );
    assert_eq!(
        vocab.encode_candidate_masked_ctx("电脑", Some("")),
        (vec![2, 8, 9, 3], vec![1, 1, 1, 1])
    );

    // max_context_tokens=12 -> max_body=10, max_ctx=min(8, 10/3, 10-2)=3
    // prev="甲乙丙丁" -> last 3 chars "乙丙丁" (5,6,7) masked 0; cand "电脑" (8,9) + eos (3) masked 1
    assert_eq!(
        vocab.encode_candidate_masked_ctx("电脑", Some("甲乙丙丁")),
        (vec![2, 5, 6, 7, 8, 9, 3], vec![1, 0, 0, 0, 1, 1, 1])
    );

    // Remaining space smaller than max_body/3: cand len=9 -> max_ctx = min(8, 3, 1) = 1
    assert_eq!(
        vocab.encode_candidate_masked_ctx("甲甲甲甲甲甲甲电脑", Some("乙丙丁")),
        (
            vec![2, 7, 4, 4, 4, 4, 4, 4, 4, 8, 9, 3],
            vec![1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
        )
    );

    // cand len >= max_body (10) -> drops context completely, mask all 1
    assert_eq!(
        vocab.encode_candidate_masked_ctx("甲甲甲甲甲甲甲甲电脑", Some("乙丙丁")),
        (
            vec![2, 4, 4, 4, 4, 4, 4, 4, 4, 8, 9, 3],
            vec![1; 12]
        )
    );
}

#[test]
fn p35_unified_fusion_load_parity_gate_and_latency() {
    let fusion_dir = rerank_v2_fusion_dir();
    let manifest_path = fusion_dir.join("rerank_manifest.json");
    if !manifest_path.is_file() {
        eprintln!("SKIP: rerank_v2_fusion manifest missing at {}", manifest_path.display());
        return;
    }

    let raw = std::fs::read_to_string(&manifest_path).unwrap();
    let manifest: RerankModelManifest = serde_json::from_str(&raw).unwrap();
    let p35 = manifest
        .p35_unified_fusion
        .as_ref()
        .expect("p35_unified_fusion section must exist");
    assert_eq!(p35.feature_count, 15);
    assert_eq!(
        p35.selected_winner_dev_only.as_deref(),
        Some("p35_unified_pmi_mlp")
    );

    let model_file = manifest.onnx_model_file.as_deref().unwrap();
    let model_path = fusion_dir.join(model_file);
    if !model_path.is_file() {
        eprintln!("SKIP: backbone ONNX missing at {}", model_path.display());
        return;
    }
    let tok = manifest.tokenizer.as_ref().unwrap();
    let vocab_path = fusion_dir.join(&tok.file);

    let mlp_spec = p35.fusion_head_unified_pmi_mlp.as_ref().unwrap();
    let lin_spec = p35.fusion_head_unified_pmi_linear.as_ref().unwrap();
    let mlp_path = fusion_dir.join(&mlp_spec.file);
    let lin_path = fusion_dir.join(&lin_spec.file);

    // 1. Load MLP & Linear heads directly (with SHA-256 verification)
    let t_mlp_load = Instant::now();
    let mlp_head = P35FusionHead::from_mlp_file(
        &mlp_path,
        mlp_spec.sha256.as_deref(),
        mlp_spec.tau_iso_short,
        mlp_spec.tau_ctx_short,
    )
    .expect("fusion_head_unified_pmi_mlp.onnx must compile in tract-onnx");
    let mlp_load_ms = t_mlp_load.elapsed().as_secs_f64() * 1000.0;
    let lin_head = P35FusionHead::from_linear_file(
        &lin_path,
        lin_spec.sha256.as_deref(),
        lin_spec.tau_iso_short,
        lin_spec.tau_ctx_short,
    )
    .expect("fusion_head_unified_pmi_linear.json must load cleanly");
    assert_eq!(mlp_head.tau_iso_short(), 2.0);
    assert_eq!(mlp_head.tau_ctx_short(), 0.0);
    assert_eq!(lin_head.tau_iso_short(), 0.5);
    assert_eq!(lin_head.tau_ctx_short(), 0.0);
    println!("P35_MLP_HEAD_LOAD_MS={mlp_load_ms:.2}");

    // 2. End-to-end RerankScheduler::load_from_manifest_path
    let mut sched = RerankScheduler::new();
    let t_sched_load = Instant::now();
    sched
        .load_from_manifest_path(&manifest_path)
        .expect("RerankScheduler::load_from_manifest_path(v2_fusion) must succeed");
    println!(
        "P35_SCHEDULER_LOAD_MS={:.2}",
        t_sched_load.elapsed().as_secs_f64() * 1000.0
    );
    assert!(sched.is_loaded());

    // In unoptimized debug builds, tract-onnx exceeds the 50 ms release guard; verify the
    // real 50 ms manifest loads above, then relax only the test scheduler timeout under debug.
    let _tmp_debug_dir = if cfg!(debug_assertions) {
        let dir = unique_temp_dir("p35_dbg_guard");
        std::fs::create_dir_all(&dir).unwrap();
        let mut val: serde_json::Value = serde_json::from_str(&raw).unwrap();
        val["latency_guard_ms"] = serde_json::json!(60000.0);
        val["file"] = serde_json::json!(model_path.to_string_lossy());
        val["tokenizer"]["file"] = serde_json::json!(vocab_path.to_string_lossy());
        if let Some(m) = val["p35_unified_fusion"]["fusion_head_unified_pmi_mlp"].as_object_mut() {
            m.insert("file".into(), serde_json::json!(mlp_path.to_string_lossy()));
        }
        if let Some(l) = val["p35_unified_fusion"]["fusion_head_unified_pmi_linear"].as_object_mut() {
            l.insert("file".into(), serde_json::json!(lin_path.to_string_lossy()));
        }
        let dbg_manifest = dir.join("rerank_manifest_dbg.json");
        std::fs::write(&dbg_manifest, val.to_string()).unwrap();
        sched.load_from_manifest_path(&dbg_manifest).unwrap();
        Some(dir)
    } else {
        None
    };

    // 3. Build sample isolated + contextual pools with breakdowns and Slot-2 EN whitelist
    let mk_bd = |touch_ln: f64, ngram_ln: f64, user_bonus_ln: f64| ScoreBreakdown {
        touch_ln,
        ngram_ln,
        neural_ln: 0.0,
        user_unigram_ln: user_bonus_ln,
        user_long_word_ln: 0.0,
        user_bigram_ln: 0.0,
        penalty_ln: 0.0,
        user_bonus_ln,
        ext_bonus_ln: 0.0,
        total_score: touch_ln + ngram_ln + user_bonus_ln,
    };

    let sample_words = [
        ("电脑", -0.1, -2.0, 0.0),
        ("电报", -0.15, -2.2, 0.0),
        ("电池", -0.2, -2.4, 0.0),
        ("电影", -0.25, -2.5, 0.0),
        ("电话", -0.3, -2.6, 0.0),
        ("电视", -0.35, -2.7, 0.0),
        ("电力", -0.4, -2.8, 0.0),
        ("电器", -0.45, -2.9, 0.0),
    ];
    let mut pool_items: Vec<CandidateItem> = Vec::new();
    let mut breakdowns: std::collections::HashMap<u64, ScoreBreakdown> =
        std::collections::HashMap::new();
    for (i, &(txt, t, g, u)) in sample_words.iter().enumerate() {
        let id = (i + 1) as u64;
        let bd = mk_bd(t, g, u);
        pool_items.push(make_cand(id, txt, bd.total_score as f32, true, false));
        breakdowns.insert(id, bd);
    }
    // Insert Slot-2 EN whitelist at index 1 to verify preservation after P3.5 rerank
    let mut batch_items = pool_items.clone();
    batch_items.insert(1, make_cand(999, "pdf", -0.8, true, true));

    let make_batch_for = |rev: u64| CandidateBatch {
        target: InputTarget::HostEditor,
        session_id: 1,
        input_rev: rev,
        batch_id: rev,
        is_reranked: false,
        default_candidate_id: Some(1),
        items: batch_items.clone(),
        active_display_path: vec!["dm".into(), "nc".into()],
        has_odd_tail_key: false,
        odd_tail_display: None,
    };

    // Execute isolated (1-pass) and contextual (2-pass) through scheduler
    sched.submit(RerankRequest {
        target: InputTarget::HostEditor,
        session_id: 1,
        input_rev: 1,
        prev_word: None,
        first_pass_batch: make_batch_for(1),
        first_pass_breakdowns: breakdowns.clone(),
    });
    let rr_iso = sched
        .execute_next(InputTarget::HostEditor, 10, None)
        .expect("P3.5 isolated rerank must succeed");
    assert!(rr_iso.is_reranked);
    assert_eq!(rr_iso.items[1].text, "pdf", "Slot-2 EN whitelist must stay at index 1");
    assert!(rr_iso.items[1].is_en_whitelist);
    assert!(!rr_iso.items[0].is_en_whitelist);
    println!("P35_SCHED_ISO_LATENCY_MS={:.2}", sched.last_latency_ms());

    sched.submit(RerankRequest {
        target: InputTarget::HostEditor,
        session_id: 1,
        input_rev: 2,
        prev_word: Some("我想买".into()),
        first_pass_batch: make_batch_for(2),
        first_pass_breakdowns: breakdowns.clone(),
    });
    let rr_ctx = sched
        .execute_next(InputTarget::HostEditor, 11, None)
        .expect("P3.5 contextual rerank must succeed");
    assert!(rr_ctx.is_reranked);
    assert_eq!(rr_ctx.items[1].text, "pdf", "Slot-2 EN whitelist must stay at index 1");
    assert!(rr_ctx.items[1].is_en_whitelist);
    assert!(!rr_ctx.items[0].is_en_whitelist);
    println!("P35_SCHED_CTX_LATENCY_MS={:.2}", sched.last_latency_ms());

    // 4. Direct backbone cache-key isolation + exact latency measurements
    let lm = CharLmOnnxBackend::from_files(
        &model_path,
        manifest.sha256.as_deref(),
        &vocab_path,
        tok.sha256.as_deref(),
        manifest.max_context_tokens,
    )
    .unwrap();
    let pool_texts: Vec<&str> = sample_words.iter().map(|w| w.0).collect();

    // Cache key collision test: masked ctx vs uncond must store separately; uncond reused across contexts
    lm.release_cache();
    let _ = lm.score_candidates_masked(&["电脑"], None).unwrap();
    assert_eq!(lm.cache_len(), 1);
    let _ = lm.score_candidates_masked(&["电脑"], Some("买")).unwrap();
    assert_eq!(lm.cache_len(), 2);
    let _ = lm.score_candidates_masked(&["电脑"], Some("修")).unwrap();
    assert_eq!(lm.cache_len(), 3);
    let _ = lm.score_candidates_masked(&["电脑"], None).unwrap();
    assert_eq!(lm.cache_len(), 3);

    // Warmup
    let _ = lm.score_candidates_masked(&pool_texts, None).unwrap();
    let _ = lm.score_candidates_masked(&pool_texts, Some("我想买")).unwrap();

    let bench_iters = if cfg!(debug_assertions) { 1 } else { 5 };
    let head_iters = if cfg!(debug_assertions) { 5 } else { 25 };

    // 1-pass (8 cands, cold)
    let mut one_pass_ms = Vec::new();
    for _ in 0..bench_iters {
        lm.release_cache();
        let t = Instant::now();
        let cond = lm.score_candidates_masked(&pool_texts, None).unwrap();
        let feats = extract_unified_pmi_features(&pool_items, &breakdowns, &cond, &cond, false);
        let _ = mlp_head.score_features(&feats).unwrap();
        one_pass_ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }

    // 2-pass (16 cands, cold cache)
    let mut two_pass_cold_ms = Vec::new();
    for _ in 0..bench_iters {
        lm.release_cache();
        let t = Instant::now();
        let cond = lm.score_candidates_masked(&pool_texts, Some("我想买")).unwrap();
        let uncond = lm.score_candidates_masked(&pool_texts, None).unwrap();
        let feats = extract_unified_pmi_features(&pool_items, &breakdowns, &cond, &uncond, true);
        let _ = mlp_head.score_features(&feats).unwrap();
        two_pass_cold_ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }

    // 2-pass (warm uncond_ln cache, new context)
    let mut two_pass_warm_ms = Vec::new();
    let contexts = ["我去修", "她要看", "大家用", "公司买", "朋友送"];
    for ctx in contexts.iter().take(bench_iters) {
        lm.release_cache();
        let _ = lm.score_candidates_masked(&pool_texts, None).unwrap(); // pre-warm uncond_ln
        let t = Instant::now();
        let cond = lm.score_candidates_masked(&pool_texts, Some(ctx)).unwrap();
        let uncond = lm.score_candidates_masked(&pool_texts, None).unwrap();
        let feats = extract_unified_pmi_features(&pool_items, &breakdowns, &cond, &uncond, true);
        let _ = mlp_head.score_features(&feats).unwrap();
        two_pass_warm_ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }

    // Head-only latency (MLP & Linear)
    let cond_sample = lm.score_candidates_masked(&pool_texts, Some("我想买")).unwrap();
    let uncond_sample = lm.score_candidates_masked(&pool_texts, None).unwrap();
    let feats_ctx = extract_unified_pmi_features(&pool_items, &breakdowns, &cond_sample, &uncond_sample, true);
    let feats_iso = extract_unified_pmi_features(&pool_items, &breakdowns, &uncond_sample, &uncond_sample, false);
    let mut mlp_head_ms = Vec::new();
    let mut lin_head_ms = Vec::new();
    for _ in 0..head_iters {
        let t = Instant::now();
        let _ = mlp_head.score_features(&feats_ctx).unwrap();
        mlp_head_ms.push(t.elapsed().as_secs_f64() * 1000.0);
        let t2 = Instant::now();
        let _ = lin_head.score_features(&feats_ctx).unwrap();
        lin_head_ms.push(t2.elapsed().as_secs_f64() * 1000.0);
    }

    let avg = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let min = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min);
    println!(
        "P35_TRACT_LATENCY: one_pass_8_avg_ms={:.2} one_pass_8_min_ms={:.2} two_pass_16_cold_avg_ms={:.2} two_pass_16_cold_min_ms={:.2} two_pass_warm_uncond_avg_ms={:.2} two_pass_warm_uncond_min_ms={:.2} mlp_head_avg_ms={:.4} lin_head_avg_ms={:.4}",
        avg(&one_pass_ms), min(&one_pass_ms),
        avg(&two_pass_cold_ms), min(&two_pass_cold_ms),
        avg(&two_pass_warm_ms), min(&two_pass_warm_ms),
        avg(&mlp_head_ms), avg(&lin_head_ms),
    );

    // 5. Python parity check:
    //    (a) Exact (< 1e-4) parity for 15-feature extractor + MLP ONNX + Linear JSON using shared inputs
    //    (b) Exact (< 1e-4) backbone parity for rerank_fp32.onnx (if present) vs ORT FP32
    //    (c) Measured fp16 end-to-end drift (tract-onnx fp16 vs ORT fp16)
    let rust_mlp_iso = mlp_head.score_features(&feats_iso).unwrap();
    let rust_mlp_ctx = mlp_head.score_features(&feats_ctx).unwrap();
    let rust_lin_iso = lin_head.score_features(&feats_iso).unwrap();
    let rust_lin_ctx = lin_head.score_features(&feats_ctx).unwrap();

    // Runtime gate check with exact Python ordering
    let gated_iso = apply_fusion_rerank_scores(&batch_items, &rust_mlp_iso, false, 2.0, 0.0, 8);
    assert_eq!(gated_iso[1].text, "pdf");

    let fp32_path = fusion_dir.join("../rerank_v2_500k/rerank_fp32.onnx");
    let has_fp32 = fp32_path.is_file();

    let payload = serde_json::json!({
        "model_path": model_path.to_string_lossy(),
        "fp32_path": if has_fp32 { fp32_path.to_string_lossy().into_owned() } else { String::new() },
        "vocab_path": vocab_path.to_string_lossy(),
        "mlp_path": mlp_path.to_string_lossy(),
        "lin_path": lin_path.to_string_lossy(),
        "words": sample_words.iter().map(|&(txt, t, g, u)| serde_json::json!({
            "text": txt, "touch_ln": t, "ngram_ln": g, "user_bonus_ln": u, "total_score": t + g + u
        })).collect::<Vec<_>>(),
        "prev_word": "我想买",
    });
    let py_script = r#"
import json, sys, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(".").resolve() / "colab-pipeline"))
import p3_contextual_pmi_fusion as p3
import p35_unified_pmi_fusion as p35
from importlib import import_module
m03 = import_module("03_rerank_train")

cfg = json.loads(sys.stdin.read())
vocab = m03.CharVocab.from_dict(json.loads(pathlib.Path(cfg["vocab_path"]).read_text(encoding="utf-8")))
sess = p3._make_ort_session(pathlib.Path(cfg["model_path"]))
mlp_sess = p3._make_ort_session(pathlib.Path(cfg["mlp_path"]))
lin = json.loads(pathlib.Path(cfg["lin_path"]).read_text(encoding="utf-8"))
w = np.asarray(lin["weights_f32"], dtype=np.float32)
b = float(lin.get("intercept_f32", 0.0))

texts = [x["text"] for x in cfg["words"]]
uncond = p3._run_masked_ort(sess, vocab, [(t, "") for t in texts])
cond = p3._run_masked_ort(sess, vocab, [(t, cfg["prev_word"]) for t in texts])

pool_iso = {"zh_cands": cfg["words"], "pool_len": len(texts), "item": {"prev_word": ""}}
pool_ctx = {"zh_cands": cfg["words"], "pool_len": len(texts), "item": {"prev_word": cfg["prev_word"]}}
f_iso = p35.extract_unified_pmi_features(pool_iso, uncond, uncond)
f_ctx = p35.extract_unified_pmi_features(pool_ctx, cond, uncond)

mlp_iso = mlp_sess.run(["fused_score"], {"features": f_iso})[0].tolist()
mlp_ctx = mlp_sess.run(["fused_score"], {"features": f_ctx})[0].tolist()
lin_iso = (f_iso @ w + b).tolist()
lin_ctx = (f_ctx @ w + b).tolist()

out = {
    "uncond": uncond, "cond": cond,
    "f_iso": f_iso.tolist(), "f_ctx": f_ctx.tolist(),
    "mlp_iso": mlp_iso, "mlp_ctx": mlp_ctx,
    "lin_iso": lin_iso, "lin_ctx": lin_ctx,
}
if cfg.get("fp32_path"):
    s32 = p3._make_ort_session(pathlib.Path(cfg["fp32_path"]))
    out["uncond_fp32"] = p3._run_masked_ort(s32, vocab, [(t, "") for t in texts])
    out["cond_fp32"] = p3._run_masked_ort(s32, vocab, [(t, cfg["prev_word"]) for t in texts])
print(json.dumps(out))
"#;
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let py_out = std::process::Command::new("python")
        .arg("-c")
        .arg(py_script)
        .current_dir(&repo_root)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .and_then(|mut child| {
            use std::io::Write;
            if let Some(ref mut sin) = child.stdin {
                sin.write_all(payload.to_string().as_bytes())?;
            }
            child.wait_with_output()
        })
        .expect("failed to execute python parity check");
    assert!(
        py_out.status.success(),
        "python parity failed: {}",
        String::from_utf8_lossy(&py_out.stderr)
    );
    let py_val: serde_json::Value = serde_json::from_slice(&py_out.stdout).unwrap();

    let max_diff = |a: &[f64], b: &serde_json::Value| -> f64 {
        let arr = b.as_array().unwrap();
        assert_eq!(a.len(), arr.len());
        a.iter()
            .zip(arr.iter())
            .map(|(x, y)| (x - y.as_f64().unwrap()).abs())
            .fold(0.0_f64, f64::max)
    };
    let max_feat_diff = |a: &[[f32; 15]], b: &serde_json::Value| -> f64 {
        let rows = b.as_array().unwrap();
        let mut mx = 0.0_f64;
        for (ri, r) in a.iter().enumerate() {
            let py_r = rows[ri].as_array().unwrap();
            for j in 0..15 {
                let d = (r[j] as f64 - py_r[j].as_f64().unwrap()).abs();
                if d > mx {
                    mx = d;
                }
            }
        }
        mx
    };
    let parse_f64_vec = |v: &serde_json::Value| -> Vec<f64> {
        v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
    };

    // (a) Exact parity for features + MLP + Linear given shared backbone log-probs
    let py_uncond = parse_f64_vec(&py_val["uncond"]);
    let py_cond = parse_f64_vec(&py_val["cond"]);
    let shared_f_iso = extract_unified_pmi_features(&pool_items, &breakdowns, &py_uncond, &py_uncond, false);
    let shared_f_ctx = extract_unified_pmi_features(&pool_items, &breakdowns, &py_cond, &py_uncond, true);
    let shared_mlp_iso = mlp_head.score_features(&shared_f_iso).unwrap();
    let shared_mlp_ctx = mlp_head.score_features(&shared_f_ctx).unwrap();
    let shared_lin_iso = lin_head.score_features(&shared_f_iso).unwrap();
    let shared_lin_ctx = lin_head.score_features(&shared_f_ctx).unwrap();

    let d_shared_fiso = max_feat_diff(&shared_f_iso, &py_val["f_iso"]);
    let d_shared_fctx = max_feat_diff(&shared_f_ctx, &py_val["f_ctx"]);
    let d_shared_mlp_iso = max_diff(&shared_mlp_iso, &py_val["mlp_iso"]);
    let d_shared_mlp_ctx = max_diff(&shared_mlp_ctx, &py_val["mlp_ctx"]);
    let d_shared_lin_iso = max_diff(&shared_lin_iso, &py_val["lin_iso"]);
    let d_shared_lin_ctx = max_diff(&shared_lin_ctx, &py_val["lin_ctx"]);
    println!(
        "P35_SHARED_HEAD_PARITY_MAX_ABS_DIFF: f_iso={d_shared_fiso:.6e} f_ctx={d_shared_fctx:.6e} mlp_iso={d_shared_mlp_iso:.6e} mlp_ctx={d_shared_mlp_ctx:.6e} lin_iso={d_shared_lin_iso:.6e} lin_ctx={d_shared_lin_ctx:.6e}"
    );
    assert!(d_shared_fiso < 1e-4, "shared f_iso diff {d_shared_fiso}");
    assert!(d_shared_fctx < 1e-4, "shared f_ctx diff {d_shared_fctx}");
    assert!(d_shared_mlp_iso < 1e-4, "shared mlp_iso diff {d_shared_mlp_iso}");
    assert!(d_shared_mlp_ctx < 1e-4, "shared mlp_ctx diff {d_shared_mlp_ctx}");
    assert!(d_shared_lin_iso < 1e-4, "shared lin_iso diff {d_shared_lin_iso}");
    assert!(d_shared_lin_ctx < 1e-4, "shared lin_ctx diff {d_shared_lin_ctx}");

    // (b) Exact FP32 backbone parity vs ORT FP32
    if has_fp32 {
        let lm32 = CharLmOnnxBackend::from_files(
            &fp32_path,
            None,
            &vocab_path,
            tok.sha256.as_deref(),
            manifest.max_context_tokens,
        )
        .unwrap();
        let r32_uncond = lm32.score_candidates_masked(&pool_texts, None).unwrap();
        let r32_cond = lm32.score_candidates_masked(&pool_texts, Some("我想买")).unwrap();
        let d32_uncond = max_diff(&r32_uncond, &py_val["uncond_fp32"]);
        let d32_cond = max_diff(&r32_cond, &py_val["cond_fp32"]);
        println!("P35_FP32_BACKBONE_PARITY_MAX_ABS_DIFF: uncond={d32_uncond:.6e} cond={d32_cond:.6e}");
        assert!(d32_uncond < 1e-4, "fp32 uncond backbone diff {d32_uncond}");
        assert!(d32_cond < 1e-4, "fp32 cond backbone diff {d32_cond}");
    }

    // (c) End-to-end FP16 drift (tract-onnx fp16 vs ORT fp16)
    let d_uncond = max_diff(&uncond_sample, &py_val["uncond"]);
    let d_cond = max_diff(&cond_sample, &py_val["cond"]);
    let d_fiso = max_feat_diff(&feats_iso, &py_val["f_iso"]);
    let d_fctx = max_feat_diff(&feats_ctx, &py_val["f_ctx"]);
    let d_mlp_iso = max_diff(&rust_mlp_iso, &py_val["mlp_iso"]);
    let d_mlp_ctx = max_diff(&rust_mlp_ctx, &py_val["mlp_ctx"]);
    let d_lin_iso = max_diff(&rust_lin_iso, &py_val["lin_iso"]);
    let d_lin_ctx = max_diff(&rust_lin_ctx, &py_val["lin_ctx"]);
    println!(
        "P35_FP16_E2E_DRIFT_MAX_ABS_DIFF: uncond={d_uncond:.6e} cond={d_cond:.6e} f_iso={d_fiso:.6e} f_ctx={d_fctx:.6e} mlp_iso={d_mlp_iso:.6e} mlp_ctx={d_mlp_ctx:.6e} lin_iso={d_lin_iso:.6e} lin_ctx={d_lin_ctx:.6e}"
    );
    assert!(d_uncond < 1e-2, "fp16 uncond drift {d_uncond}");
    assert!(d_cond < 1e-2, "fp16 cond drift {d_cond}");
    assert!(d_mlp_iso < 1e-3, "fp16 mlp_iso drift {d_mlp_iso}");
    assert!(d_mlp_ctx < 1e-3, "fp16 mlp_ctx drift {d_mlp_ctx}");
    assert!(d_lin_iso < 1e-3, "fp16 lin_iso drift {d_lin_iso}");
    assert!(d_lin_ctx < 1e-3, "fp16 lin_ctx drift {d_lin_ctx}");
    if let Some(dir) = _tmp_debug_dir {
        let _ = std::fs::remove_dir_all(dir);
    }
}

#[test]
fn p35_edge_cases_linear_head_mixed_parity_and_sha_rejection() {
    let fusion_dir = rerank_v2_fusion_dir();
    let manifest_path = fusion_dir.join("rerank_manifest.json");
    if !manifest_path.is_file() {
        eprintln!("SKIP: rerank_v2_fusion manifest missing at {}", manifest_path.display());
        return;
    }
    let raw = std::fs::read_to_string(&manifest_path).unwrap();
    let manifest: RerankModelManifest = serde_json::from_str(&raw).unwrap();
    let p35 = manifest.p35_unified_fusion.as_ref().unwrap();
    let model_path = fusion_dir.join(manifest.onnx_model_file.as_deref().unwrap());
    if !model_path.is_file() {
        eprintln!("SKIP: backbone ONNX missing at {}", model_path.display());
        return;
    }
    let tok = manifest.tokenizer.as_ref().unwrap();
    let vocab_path = fusion_dir.join(&tok.file);
    let mlp_spec = p35.fusion_head_unified_pmi_mlp.as_ref().unwrap();
    let lin_spec = p35.fusion_head_unified_pmi_linear.as_ref().unwrap();
    let mlp_path = fusion_dir.join(&mlp_spec.file);
    let lin_path = fusion_dir.join(&lin_spec.file);

    // 1. SHA-256 mismatch rejection for MLP & Linear heads, wrong weights len, wrong feature_count
    let bad_sha = "0000000000000000000000000000000000000000000000000000000000000000";
    assert!(P35FusionHead::from_mlp_file(&mlp_path, Some(bad_sha), 2.0, 0.0).is_err());
    assert!(P35FusionHead::from_linear_file(&lin_path, Some(bad_sha), 0.5, 0.0).is_err());
    assert!(P35FusionHead::from_linear_json_str(r#"{"weights_f32":[1.0,2.0]}"#, 0.5, 0.0).is_err());
    assert!(P35FusionHead::from_linear_json_str(
        r#"{"weights_f32":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,null]}"#,
        0.5,
        0.0
    )
    .is_err());

    let tmp_dir = unique_temp_dir("p35_edge");
    std::fs::create_dir_all(&tmp_dir).unwrap();

    // Wrong feature_count rejected
    {
        let mut val: serde_json::Value = serde_json::from_str(&raw).unwrap();
        val["file"] = serde_json::json!(model_path.to_string_lossy());
        val["tokenizer"]["file"] = serde_json::json!(vocab_path.to_string_lossy());
        val["p35_unified_fusion"]["feature_count"] = serde_json::json!(14);
        if let Some(m) = val["p35_unified_fusion"]["fusion_head_unified_pmi_mlp"].as_object_mut() {
            m.insert("file".into(), serde_json::json!(mlp_path.to_string_lossy()));
        }
        let bad_fc_path = tmp_dir.join("bad_fc.json");
        std::fs::write(&bad_fc_path, val.to_string()).unwrap();
        let mut sched = RerankScheduler::new();
        assert!(sched.load_from_manifest_path(&bad_fc_path).is_err());
    }

    // 2. Dynamic batch sizes n = 1, 2, 3, 8 on MLP ONNX head
    let mlp_head = P35FusionHead::from_mlp_file(&mlp_path, mlp_spec.sha256.as_deref(), 2.0, 0.0).unwrap();
    let lin_head = P35FusionHead::from_linear_file(&lin_path, lin_spec.sha256.as_deref(), 0.5, 0.0).unwrap();
    for n in [1usize, 2, 3, 8] {
        let rows: Vec<[f32; 15]> = (0..n)
            .map(|i| {
                let mut r = [0.0f32; 15];
                r[3] = -(i as f32) * 0.4;
                r[4] = (i as f32) * 0.3 - 0.5;
                r[7] = (i as f32) * 0.1;
                r[9] = i as f32 / 7.0;
                r
            })
            .collect();
        let m_out = mlp_head.score_features(&rows).unwrap();
        let l_out = lin_head.score_features(&rows).unwrap();
        assert_eq!(m_out.len(), n, "MLP output len must match batch size {n}");
        assert_eq!(l_out.len(), n, "Linear output len must match batch size {n}");
    }

    // 3. Linear head winner selection via RerankScheduler::load_from_manifest_path + end-to-end execute
    {
        let mut val: serde_json::Value = serde_json::from_str(&raw).unwrap();
        val["latency_guard_ms"] = serde_json::json!(60000.0);
        val["file"] = serde_json::json!(model_path.to_string_lossy());
        val["tokenizer"]["file"] = serde_json::json!(vocab_path.to_string_lossy());
        val["p35_unified_fusion"]["selected_winner_dev_only"] =
            serde_json::json!("p35_unified_pmi_linear");
        if let Some(m) = val["p35_unified_fusion"]["fusion_head_unified_pmi_mlp"].as_object_mut() {
            m.insert("file".into(), serde_json::json!(mlp_path.to_string_lossy()));
        }
        if let Some(l) = val["p35_unified_fusion"]["fusion_head_unified_pmi_linear"].as_object_mut() {
            l.insert("file".into(), serde_json::json!(lin_path.to_string_lossy()));
        }
        let lin_manifest = tmp_dir.join("rerank_manifest_lin.json");
        std::fs::write(&lin_manifest, val.to_string()).unwrap();

        let mut sched = RerankScheduler::new();
        sched.load_from_manifest_path(&lin_manifest).unwrap();
        let items = vec![
            make_cand(1, "计算机", -2.1, true, false),
            make_cand(999, "pdf", -0.5, true, true),
            make_cand(2, "计算", -2.3, true, false),
            make_cand(3, "电", -2.8, true, false),
        ];
        sched.submit(RerankRequest {
            target: InputTarget::HostEditor,
            session_id: 1,
            input_rev: 1,
            prev_word: Some("一二三四五六七八九十".into()), // > 8 chars truncation check
            first_pass_batch: CandidateBatch {
                target: InputTarget::HostEditor,
                session_id: 1,
                input_rev: 1,
                batch_id: 1,
                is_reranked: false,
                default_candidate_id: Some(1),
                items: items.clone(),
                active_display_path: vec!["ji".into(), "sr".into(), "ji".into()],
                has_odd_tail_key: false,
                odd_tail_display: None,
            },
            // Intentionally empty breakdowns to exercise missing-breakdown fallback path
            first_pass_breakdowns: Default::default(),
        });
        let rr = sched.execute_next(InputTarget::HostEditor, 2, None).unwrap();
        assert!(rr.is_reranked);
        assert_eq!(rr.items[1].text, "pdf");
        assert!(rr.items[1].is_en_whitelist);

        // Switching to a non-P3.5 manifest clears p35_runtime cleanly
        let non_p35 = tmp_dir.join("bias_only.json");
        std::fs::write(
            &non_p35,
            serde_json::json!({
                "schema_version": 1,
                "model_id": "bias_fallback",
                "input_dim": 5,
                "gamma_neural": 1.0,
                "max_pool_size": 8,
                "latency_guard_ms": 50.0,
                "candidate_biases": { "计算": 5.0 }
            })
            .to_string(),
        )
        .unwrap();
        sched.load_from_manifest_path(&non_p35).unwrap();
        sched.submit(RerankRequest {
            target: InputTarget::HostEditor,
            session_id: 1,
            input_rev: 2,
            prev_word: None,
            first_pass_batch: CandidateBatch {
                target: InputTarget::HostEditor,
                session_id: 1,
                input_rev: 2,
                batch_id: 2,
                is_reranked: false,
                default_candidate_id: Some(1),
                items,
                active_display_path: vec!["ji".into(), "sr".into(), "ji".into()],
                has_odd_tail_key: false,
                odd_tail_display: None,
            },
            first_pass_breakdowns: Default::default(),
        });
        let rr2 = sched.execute_next(InputTarget::HostEditor, 3, None).unwrap();
        assert_eq!(rr2.items[0].text, "计算");
        assert_eq!(rr2.items[1].text, "pdf");
    }

    // 4. Diverse mixed-length (1/2/3/4 chars) + non-zero user_bonus_ln + penalty/ext_bonus + >8-char ctx Python parity
    let diverse_words = [
        ("电", -0.2, -3.1, 0.4, -0.3),          // 1 char (short), user_bonus > 0, total != t+g+u
        ("电脑", -0.1, -1.8, 0.0, 0.2),         // 2 chars (short)
        ("计算机", -0.15, -2.0, 0.8, 0.0),      // 3 chars (long)
        ("人工智能", -0.3, -2.4, 1.2, -0.5),    // 4 chars (long)
    ];
    let long_ctx = "一二三四五六七八九十"; // 10 chars -> truncated to last 8 ("三四五六七八九十")
    let mut d_items = Vec::new();
    let mut d_bds = std::collections::HashMap::new();
    for (i, &(txt, t, g, u, extra)) in diverse_words.iter().enumerate() {
        let id = (i + 1) as u64;
        let total = t + g + u + extra;
        d_items.push(make_cand(id, txt, total as f32, true, false));
        // Omit breakdown for index 3 to verify fallback matches Python when supplied equivalent fields
        if i < 3 {
            d_bds.insert(
                id,
                ScoreBreakdown {
                    touch_ln: t,
                    ngram_ln: g,
                    neural_ln: 0.0,
                    user_unigram_ln: u,
                    user_long_word_ln: 0.0,
                    user_bigram_ln: 0.0,
                    penalty_ln: extra,
                    user_bonus_ln: u,
                    ext_bonus_ln: 0.0,
                    total_score: total,
                },
            );
        }
    }
    let cond_fixed = [-5.2_f64, -7.1, -9.8, -11.4];
    let uncond_fixed = [-5.5_f64, -7.9, -10.2, -13.1];
    let rust_f_iso = extract_unified_pmi_features(&d_items, &d_bds, &uncond_fixed, &uncond_fixed, false);
    let rust_f_ctx = extract_unified_pmi_features(&d_items, &d_bds, &cond_fixed, &uncond_fixed, true);
    let rust_mlp_ctx = mlp_head.score_features(&rust_f_ctx).unwrap();
    let rust_lin_ctx = lin_head.score_features(&rust_f_ctx).unwrap();

    // Check fallback row (index 3) used (0, 0, 0, cand.score as f64)
    assert!((rust_f_ctx[3][0] - (0.0 - diverse_words[0].1) as f32).abs() < 1e-6);
    assert!((rust_f_ctx[3][1] - (0.0 - diverse_words[0].2) as f32).abs() < 1e-6);
    assert!((rust_f_ctx[3][2] - (0.0 - diverse_words[0].3) as f32).abs() < 1e-6);
    // Check is_long / is_short / is_iso_short / is_ctx_short interaction columns
    assert_eq!(rust_f_iso[2][11], (uncond_fixed[2] - uncond_fixed[0]) as f32); // cond_d * is_long
    assert_eq!(rust_f_iso[2][12], 0.0); // long word -> is_iso_short = 0
    assert_eq!(rust_f_iso[1][12], (uncond_fixed[1] - uncond_fixed[0]) as f32); // short word iso
    assert_eq!(rust_f_ctx[2][13], 0.0); // long word ctx -> is_ctx_short = 0
    assert_eq!(rust_f_ctx[1][13], ((cond_fixed[1] - uncond_fixed[1]) - (cond_fixed[0] - uncond_fixed[0])) as f32);

    // Also verify exact masked-context token encoding parity with Python for >8-char ctx
    let vocab = CharVocab::from_file(&vocab_path, tok.sha256.as_deref(), manifest.max_context_tokens).unwrap();
    let (r_ids, r_mask) = vocab.encode_candidate_masked_ctx("人工智能", Some(long_ctx));
    let payload = serde_json::json!({
        "vocab_path": vocab_path.to_string_lossy(),
        "mlp_path": mlp_path.to_string_lossy(),
        "lin_path": lin_path.to_string_lossy(),
        "long_ctx": long_ctx,
        "words": [
            {"text": "电", "touch_ln": -0.2, "ngram_ln": -3.1, "user_bonus_ln": 0.4, "total_score": -0.2-3.1+0.4-0.3},
            {"text": "电脑", "touch_ln": -0.1, "ngram_ln": -1.8, "user_bonus_ln": 0.0, "total_score": -0.1-1.8+0.2},
            {"text": "计算机", "touch_ln": -0.15, "ngram_ln": -2.0, "user_bonus_ln": 0.8, "total_score": -0.15-2.0+0.8},
            {"text": "人工智能", "touch_ln": 0.0, "ngram_ln": 0.0, "user_bonus_ln": 0.0, "total_score": d_items[3].score as f64},
        ],
        "cond": cond_fixed,
        "uncond": uncond_fixed,
    });
    let py_script = r#"
import json, sys, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(".").resolve() / "colab-pipeline"))
import p3_contextual_pmi_fusion as p3
import p35_unified_pmi_fusion as p35
from importlib import import_module
m03 = import_module("03_rerank_train")
cfg = json.loads(sys.stdin.read())
vocab = m03.CharVocab.from_dict(json.loads(pathlib.Path(cfg["vocab_path"]).read_text(encoding="utf-8")))
ids, mask = p3.encode_candidate_masked_ctx(vocab, "人工智能", cfg["long_ctx"])
pool_iso = {"zh_cands": cfg["words"], "pool_len": 4, "item": {"prev_word": ""}}
pool_ctx = {"zh_cands": cfg["words"], "pool_len": 4, "item": {"prev_word": cfg["long_ctx"]}}
f_iso = p35.extract_unified_pmi_features(pool_iso, cfg["uncond"], cfg["uncond"])
f_ctx = p35.extract_unified_pmi_features(pool_ctx, cfg["cond"], cfg["uncond"])
mlp_sess = p3._make_ort_session(pathlib.Path(cfg["mlp_path"]))
mlp_ctx = mlp_sess.run(["fused_score"], {"features": f_ctx})[0].tolist()
lin = json.loads(pathlib.Path(cfg["lin_path"]).read_text(encoding="utf-8"))
lin_ctx = (f_ctx @ np.asarray(lin["weights_f32"], dtype=np.float32) + float(lin.get("intercept_f32", 0.0))).tolist()
print(json.dumps({"ids": ids, "mask": mask, "f_iso": f_iso.tolist(), "f_ctx": f_ctx.tolist(), "mlp_ctx": mlp_ctx, "lin_ctx": lin_ctx}))
"#;
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let py_out = std::process::Command::new("python")
        .arg("-c")
        .arg(py_script)
        .current_dir(&repo_root)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .and_then(|mut child| {
            use std::io::Write;
            if let Some(ref mut sin) = child.stdin {
                sin.write_all(payload.to_string().as_bytes())?;
            }
            child.wait_with_output()
        })
        .expect("python diverse parity failed");
    assert!(py_out.status.success(), "{}", String::from_utf8_lossy(&py_out.stderr));
    let pv: serde_json::Value = serde_json::from_slice(&py_out.stdout).unwrap();
    let py_ids: Vec<i64> = pv["ids"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
    let py_mask: Vec<i64> = pv["mask"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
    assert_eq!(r_ids, py_ids);
    assert_eq!(r_mask, py_mask);

    for (name, r_mat, key) in [("iso", &rust_f_iso, "f_iso"), ("ctx", &rust_f_ctx, "f_ctx")] {
        let mut mx = 0.0f64;
        for ri in 0..4 {
            for j in 0..15 {
                let d = (r_mat[ri][j] as f64 - pv[key][ri][j].as_f64().unwrap()).abs();
                if d > mx { mx = d; }
            }
        }
        assert!(mx < 1e-6, "diverse {name} feature diff {mx}");
    }
    let mlp_mx = rust_mlp_ctx.iter().zip(pv["mlp_ctx"].as_array().unwrap()).map(|(a, b)| (a - b.as_f64().unwrap()).abs()).fold(0.0f64, f64::max);
    let lin_mx = rust_lin_ctx.iter().zip(pv["lin_ctx"].as_array().unwrap()).map(|(a, b)| (a - b.as_f64().unwrap()).abs()).fold(0.0f64, f64::max);
    assert!(mlp_mx < 1e-5, "diverse mlp_ctx diff {mlp_mx}");
    assert!(lin_mx < 1e-5, "diverse lin_ctx diff {lin_mx}");
    println!("P35_DIVERSE_PARITY_OK: mlp_ctx={mlp_mx:.6e} lin_ctx={lin_mx:.6e}");

    let _ = std::fs::remove_dir_all(tmp_dir);
}

#[test]
fn p4_v3_b2_load_parity_and_skip_iso_short() {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../assets-prebuilt/rerank_v3_b2");
    let manifest_path = base.join("rerank_manifest.json");
    let int8_path = base.join("rerank_int8.onnx");
    let fp32_path = base.join("rerank_fp32.onnx");
    let vocab_path = base.join("char_vocab.json");
    let ref_path = base.join("float_reference.json");
    if !manifest_path.is_file() || !int8_path.is_file() || !vocab_path.is_file() {
        eprintln!("SKIP: rerank_v3_b2 assets absent at {}", base.display());
        return;
    }

    // 1. Load untouched Window-2 manifest (primary file is SHA-verified rerank_int8.onnx)
    let mut sched = RerankScheduler::new();
    let t_load = Instant::now();
    sched
        .load_from_manifest_path(&manifest_path)
        .expect("rerank_v3_b2 manifest must load rerank_int8.onnx cleanly");
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    assert!(sched.is_loaded());
    println!("V3_B2_MANIFEST_LOAD_OK (int8): {load_ms:.2}ms");

    // 2. Numeric parity against float_reference.json for BOTH int8 (bundled) and fp32 (exact ref)
    if ref_path.is_file() {
        let ref_data: FloatRefFile =
            serde_json::from_str(&std::fs::read_to_string(&ref_path).unwrap()).unwrap();
        let int8_backend = CharLmOnnxBackend::from_files(&int8_path, None, &vocab_path, None, Some(64))
            .expect("direct int8 load");
        let mut int8_max_err = 0.0f64;
        let mut checked = 0usize;
        for case in ref_data.cases.iter().take(12) {
            let prev = if case.context_prev.is_empty() {
                None
            } else {
                Some(case.context_prev.as_str())
            };
            for c in case.candidates.iter().filter(|x| x.in_rerank_pool) {
                let Some(expected) = c.neural_ln else { continue };
                let err = (int8_backend.score_text(&c.text, prev).unwrap() - expected).abs();
                if err > int8_max_err { int8_max_err = err; }
                checked += 1;
            }
        }
        assert!(checked > 0);
        assert!(
            int8_max_err < 0.15,
            "v3_b2 int8 tract-onnx vs float_reference max_err={int8_max_err}"
        );
        println!("V3_B2_INT8_PARITY_OK: checked={checked} max_err={int8_max_err:.6}");

        if fp32_path.is_file() {
            let fp32_backend = CharLmOnnxBackend::from_files(&fp32_path, None, &vocab_path, None, Some(64))
                .expect("direct fp32 load");
            let mut fp32_max_err = 0.0f64;
            for case in ref_data.cases.iter().take(6) {
                let prev = if case.context_prev.is_empty() {
                    None
                } else {
                    Some(case.context_prev.as_str())
                };
                for c in case.candidates.iter().filter(|x| x.in_rerank_pool) {
                    let Some(expected) = c.neural_ln else { continue };
                    let err = (fp32_backend.score_text(&c.text, prev).unwrap() - expected).abs();
                    if err > fp32_max_err { fp32_max_err = err; }
                }
            }
            assert!(
                fp32_max_err < 1e-4,
                "v3_b2 fp32 tract-onnx vs float_reference max_err={fp32_max_err}"
            );
            println!("V3_B2_FP32_PARITY_OK: max_err={fp32_max_err:.6}");
        }
    }

    // 3. Verify skip_iso_short gate enabled by score_mode == "mean_calibrated"
    // Use generous latency_guard_ms in a temp manifest copy so unoptimized debug test never trips 50ms guard.
    let tmp_dir = unique_temp_dir("v3b2_gate");
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let mut mj: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&manifest_path).unwrap()).unwrap();
    mj["file"] = serde_json::json!(int8_path.to_string_lossy().to_string());
    mj["tokenizer"]["file"] = serde_json::json!(vocab_path.to_string_lossy().to_string());
    mj["latency_guard_ms"] = serde_json::json!(5000.0);
    let gate_manifest = tmp_dir.join("rerank_manifest.json");
    std::fs::write(&gate_manifest, mj.to_string()).unwrap();

    let mut gate_sched = RerankScheduler::new();
    gate_sched
        .load_from_manifest_path(&gate_manifest)
        .expect("gate manifest load");

    let mk_batch = |rev: u64, top1: &str, top2: &str| CandidateBatch {
        target: InputTarget::HostEditor,
        session_id: 1,
        input_rev: rev,
        batch_id: rev,
        is_reranked: false,
        default_candidate_id: Some(1),
        items: vec![make_cand(1, top1, -1.0, true, false), make_cand(2, top2, -1.2, true, false)],
        active_display_path: vec!["ce".into(), "ui".into()],
        has_odd_tail_key: false,
        odd_tail_display: None,
    };

    // (a) No prev_word + short Top-1 (2 chars) => skipped (None)
    gate_sched.submit(RerankRequest {
        target: InputTarget::HostEditor,
        session_id: 1,
        input_rev: 1,
        prev_word: None,
        first_pass_batch: mk_batch(1, "测试", "册是"),
        first_pass_breakdowns: Default::default(),
    });
    assert!(
        gate_sched.execute_next(InputTarget::HostEditor, 2, None).is_none(),
        "isolated short word must be skipped by skip_iso_short"
    );

    // (b) With prev_word + short Top-1 (2 chars) => reranked!
    gate_sched.submit(RerankRequest {
        target: InputTarget::HostEditor,
        session_id: 1,
        input_rev: 2,
        prev_word: Some("今天".into()),
        first_pass_batch: mk_batch(2, "测试", "册是"),
        first_pass_breakdowns: Default::default(),
    });
    let r_ctx = gate_sched
        .execute_next(InputTarget::HostEditor, 3, None)
        .expect("contextual short word must run rerank");
    assert!(r_ctx.is_reranked);

    // (c) No prev_word + long Top-1 (3 chars) => reranked!
    gate_sched.submit(RerankRequest {
        target: InputTarget::HostEditor,
        session_id: 1,
        input_rev: 3,
        prev_word: None,
        first_pass_batch: mk_batch(3, "计算机", "计算及"),
        first_pass_breakdowns: Default::default(),
    });
    let r_long = gate_sched
        .execute_next(InputTarget::HostEditor, 4, None)
        .expect("isolated 3-char word must run rerank");
    assert!(r_long.is_reranked);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
