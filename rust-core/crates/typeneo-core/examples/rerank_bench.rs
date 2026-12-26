use std::collections::HashMap;
use std::env;
use std::path::{Path, PathBuf};
use std::time::Instant;

use typeneo_core::decoder::ScoreBreakdown;
use typeneo_core::engine::{
    CandidateBatch, CandidateItem, InputTarget, KeyRange, FLOW_LOCAL_DECODE, SOURCE_CORE,
};
use typeneo_core::neural_rerank::{
    extract_unified_pmi_features, CharLmOnnxBackend, P35FusionHead, RerankBackend,
    RerankModelManifest, RerankRequest, RerankScheduler,
};

fn resolve_rel(base_file: &Path, rel: &str) -> PathBuf {
    let p = Path::new(rel);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base_file
            .parent()
            .filter(|d| !d.as_os_str().is_empty())
            .map(|d| d.join(p))
            .unwrap_or_else(|| p.to_path_buf())
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn print_stats(label: &str, samples: &[f64]) {
    let mut s = samples.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let mean = s.iter().sum::<f64>() / s.len().max(1) as f64;
    println!(
        "{label:<24} min={:>7.2}ms  p50={:>7.2}ms  p95={:>7.2}ms  p99={:>7.2}ms  mean={:>7.2}ms  (n={})",
        s.first().copied().unwrap_or(0.0),
        percentile(&s, 0.50),
        percentile(&s, 0.95),
        percentile(&s, 0.99),
        mean,
        s.len(),
    );
}

fn make_pool() -> (Vec<CandidateItem>, HashMap<u64, ScoreBreakdown>, Vec<&'static str>) {
    let words: [(&str, f64, f64); 8] = [
        ("电脑", -1.2, -3.1),
        ("电报", -1.3, -3.5),
        ("电话", -1.4, -3.3),
        ("电机", -1.6, -4.0),
        ("电子书", -1.5, -3.6),
        ("电影院", -1.7, -3.9),
        ("电视剧", -1.8, -4.1),
        ("电饭煲", -1.9, -4.2),
    ];
    let mut items = Vec::with_capacity(words.len());
    let mut breakdowns = HashMap::with_capacity(words.len());
    let mut texts = Vec::with_capacity(words.len());
    for (idx, &(text, touch_ln, ngram_ln)) in words.iter().enumerate() {
        let cid = (idx + 1) as u64;
        let total = touch_ln + ngram_ln;
        items.push(CandidateItem {
            candidate_id: cid,
            text: text.to_string(),
            syllable_path: vec!["dn".into(), "nc".into()],
            alt_paths: vec![],
            consumed_keys: KeyRange { start: 0, end: 4 },
            word_segments: vec![],
            is_full_coverage: true,
            is_en_whitelist: false,
            source_flags: SOURCE_CORE,
            allowed_flows: FLOW_LOCAL_DECODE,
            score: total as f32,
        });
        breakdowns.insert(
            cid,
            ScoreBreakdown {
                touch_ln,
                ngram_ln,
                neural_ln: 0.0,
                user_unigram_ln: 0.0,
                user_long_word_ln: 0.0,
                user_bigram_ln: 0.0,
                penalty_ln: 0.0,
                user_bonus_ln: 0.0,
                ext_bonus_ln: 0.0,
                total_score: total,
            },
        );
        texts.push(text);
    }
    (items, breakdowns, texts)
}

fn make_batch(items: &[CandidateItem], rev: u64) -> CandidateBatch {
    CandidateBatch {
        target: InputTarget::HostEditor,
        session_id: 1,
        input_rev: rev,
        batch_id: rev,
        is_reranked: false,
        default_candidate_id: items.first().map(|c| c.candidate_id),
        active_display_path: vec!["dian".into(), "nao".into()],
        has_odd_tail_key: false,
        odd_tail_display: None,
        items: items.to_vec(),
    }
}

fn bench_backbone(
    name: &str,
    model_path: &Path,
    model_sha: Option<&str>,
    vocab_path: &Path,
    vocab_sha: Option<&str>,
    max_ctx: Option<usize>,
    mlp_head: &P35FusionHead,
    pool_items: &[CandidateItem],
    breakdowns: &HashMap<u64, ScoreBreakdown>,
    pool_texts: &[&str],
    iters: usize,
    warmup: usize,
) {
    println!("\n=== Backbone: {name} ({}) ===", model_path.display());
    let t_load = Instant::now();
    let lm = CharLmOnnxBackend::from_files(model_path, model_sha, vocab_path, vocab_sha, max_ctx)
        .expect("failed to load CharLmOnnxBackend");
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    println!("{:<24} {:.2}ms", "load_ms", load_ms);

    // Warmup
    for _ in 0..warmup {
        lm.release_cache();
        let _ = lm.score_candidates_masked(pool_texts, None).unwrap();
        let _ = lm
            .score_candidates_masked(pool_texts, Some("我想买"))
            .unwrap();
    }

    let mut one_pass_8 = Vec::with_capacity(iters);
    for _ in 0..iters {
        lm.release_cache();
        let t = Instant::now();
        let cond = lm.score_candidates_masked(pool_texts, None).unwrap();
        let feats = extract_unified_pmi_features(pool_items, breakdowns, &cond, &cond, false);
        let _ = mlp_head.score_features(&feats).unwrap();
        one_pass_8.push(t.elapsed().as_secs_f64() * 1000.0);
    }

    let mut two_pass_cold = Vec::with_capacity(iters);
    for _ in 0..iters {
        lm.release_cache();
        let t = Instant::now();
        let cond = lm
            .score_candidates_masked(pool_texts, Some("我想买"))
            .unwrap();
        let uncond = lm.score_candidates_masked(pool_texts, None).unwrap();
        let feats = extract_unified_pmi_features(pool_items, breakdowns, &cond, &uncond, true);
        let _ = mlp_head.score_features(&feats).unwrap();
        two_pass_cold.push(t.elapsed().as_secs_f64() * 1000.0);
    }

    let contexts = [
        "我去修", "她要看", "大家用", "公司买", "朋友送", "准备换", "刚下单", "想对比",
    ];
    let mut two_pass_warm = Vec::with_capacity(iters);
    for i in 0..iters {
        lm.release_cache();
        let _ = lm.score_candidates_masked(pool_texts, None).unwrap();
        let ctx = contexts[i % contexts.len()];
        let t = Instant::now();
        let cond = lm.score_candidates_masked(pool_texts, Some(ctx)).unwrap();
        let uncond = lm.score_candidates_masked(pool_texts, None).unwrap();
        let feats = extract_unified_pmi_features(pool_items, breakdowns, &cond, &uncond, true);
        let _ = mlp_head.score_features(&feats).unwrap();
        two_pass_warm.push(t.elapsed().as_secs_f64() * 1000.0);
    }

    let cond_sample = lm
        .score_candidates_masked(pool_texts, Some("我想买"))
        .unwrap();
    let uncond_sample = lm.score_candidates_masked(pool_texts, None).unwrap();
    let feats_ctx =
        extract_unified_pmi_features(pool_items, breakdowns, &cond_sample, &uncond_sample, true);
    let mut head_ms = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t = Instant::now();
        let _ = mlp_head.score_features(&feats_ctx).unwrap();
        head_ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }

    print_stats("one_pass_8", &one_pass_8);
    print_stats("two_pass_warm_uncond", &two_pass_warm);
    print_stats("two_pass_16_cold", &two_pass_cold);
    print_stats("mlp_head_only", &head_ms);
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!(
            "Usage: {} <rerank_manifest.json> [--iters N] [--warmup W] [--compare-fp32 <path>]",
            args[0]
        );
        std::process::exit(2);
    }
    let manifest_path = PathBuf::from(&args[1]);
    let mut iters: usize = 25;
    let mut warmup: usize = 3;
    let mut compare_fp32: Option<PathBuf> = None;

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--iters" if i + 1 < args.len() => {
                iters = args[i + 1].parse().expect("invalid --iters");
                i += 2;
            }
            "--warmup" if i + 1 < args.len() => {
                warmup = args[i + 1].parse().expect("invalid --warmup");
                i += 2;
            }
            "--compare-fp32" if i + 1 < args.len() => {
                compare_fp32 = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            other => {
                eprintln!("Unknown arg: {other}");
                std::process::exit(2);
            }
        }
    }

    let raw = std::fs::read_to_string(&manifest_path).expect("read manifest");
    let manifest: RerankModelManifest = serde_json::from_str(&raw).expect("parse manifest");
    let tok = manifest.tokenizer.as_ref().expect("tokenizer block required");
    let p35 = manifest
        .p35_unified_fusion
        .as_ref()
        .expect("p35_unified_fusion block required");
    let mlp_spec = p35
        .fusion_head_unified_pmi_mlp
        .as_ref()
        .expect("fusion_head_unified_pmi_mlp required");

    let model_path = resolve_rel(
        &manifest_path,
        manifest.onnx_model_file.as_deref().expect("model file"),
    );
    let vocab_path = resolve_rel(&manifest_path, &tok.file);
    let mlp_path = resolve_rel(&manifest_path, &mlp_spec.file);
    let mlp_head = P35FusionHead::from_mlp_file(
        &mlp_path,
        mlp_spec.sha256.as_deref(),
        mlp_spec.tau_iso_short,
        mlp_spec.tau_ctx_short,
    )
    .expect("load MLP fusion head");

    let (pool_items, breakdowns, pool_texts) = make_pool();

    println!(
        "TypeNeo P3.5 ARM64 Benchmark | model_id={} | dtype_manifest={} | iters={} | warmup={}",
        manifest.model_id,
        model_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("?"),
        iters,
        warmup
    );

    bench_backbone(
        "fp16_manifest",
        &model_path,
        manifest.sha256.as_deref(),
        &vocab_path,
        tok.sha256.as_deref(),
        manifest.max_context_tokens,
        &mlp_head,
        &pool_items,
        &breakdowns,
        &pool_texts,
        iters,
        warmup,
    );

    // End-to-end RerankScheduler test under default 50ms latency guard
    println!("\n=== RerankScheduler E2E (50ms guard) ===");
    let t_sched = Instant::now();
    let mut sched = RerankScheduler::new();
    sched
        .load_from_manifest_path(&manifest_path)
        .expect("scheduler load_from_manifest_path");
    println!(
        "{:<24} {:.2}ms",
        "scheduler_load_ms",
        t_sched.elapsed().as_secs_f64() * 1000.0
    );

    // Isolated (1-pass)
    sched.submit(RerankRequest {
        target: InputTarget::HostEditor,
        session_id: 1,
        input_rev: 1,
        prev_word: None,
        first_pass_batch: make_batch(&pool_items, 1),
        first_pass_breakdowns: breakdowns.clone(),
    });
    let r_iso = sched.execute_next(InputTarget::HostEditor, 10, None);
    println!(
        "{:<24} {:.2}ms  ok={}  paused={}",
        "scheduler_iso_first",
        sched.last_latency_ms(),
        r_iso.is_some(),
        sched.is_paused_for_latency()
    );

    // Contextual (uncond warm after iso)
    sched.submit(RerankRequest {
        target: InputTarget::HostEditor,
        session_id: 1,
        input_rev: 2,
        prev_word: Some("我想买".into()),
        first_pass_batch: make_batch(&pool_items, 2),
        first_pass_breakdowns: breakdowns.clone(),
    });
    let r_ctx_warm = sched.execute_next(InputTarget::HostEditor, 11, None);
    println!(
        "{:<24} {:.2}ms  ok={}  paused={}",
        "scheduler_ctx_warm",
        sched.last_latency_ms(),
        r_ctx_warm.is_some(),
        sched.is_paused_for_latency()
    );

    // Fresh scheduler contextual cold (tests 55% pass-2 skip guard + 50ms mute)
    let mut sched_cold = RerankScheduler::new();
    sched_cold
        .load_from_manifest_path(&manifest_path)
        .expect("scheduler_cold load");
    sched_cold.submit(RerankRequest {
        target: InputTarget::HostEditor,
        session_id: 1,
        input_rev: 1,
        prev_word: Some("我想买".into()),
        first_pass_batch: make_batch(&pool_items, 1),
        first_pass_breakdowns: breakdowns.clone(),
    });
    let r_ctx_cold = sched_cold.execute_next(InputTarget::HostEditor, 10, None);
    println!(
        "{:<24} {:.2}ms  ok={}  paused={}",
        "scheduler_ctx_cold",
        sched_cold.last_latency_ms(),
        r_ctx_cold.is_some(),
        sched_cold.is_paused_for_latency()
    );

    if let Some(fp32_path) = compare_fp32 {
        bench_backbone(
            "fp32_compare",
            &fp32_path,
            None,
            &vocab_path,
            tok.sha256.as_deref(),
            manifest.max_context_tokens,
            &mlp_head,
            &pool_items,
            &breakdowns,
            &pool_texts,
            iters,
            warmup,
        );
    }
}
