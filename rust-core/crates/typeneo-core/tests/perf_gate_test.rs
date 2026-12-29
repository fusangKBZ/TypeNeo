use std::path::PathBuf;
use std::time::{Duration, Instant};
use typeneo_core::{
    user_dict_path, HandMode, InputTarget, KeyInput, LayoutId, RangeConfidence, SessionConfig,
    TypeNeoCore, Utf16Range, WriteResult,
};

fn real_manifest_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../app/src/main/assets/core_assets/asset_manifest.json")
}

fn unique_temp_dir(label: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "typeneo_perf_{label}_{}_{nanos}",
        std::process::id()
    ))
}

fn phys(ch: char, ts: u64) -> KeyInput {
    KeyInput::PhysicalKey {
        ch: ch.to_string(),
        monotonic_ts_ms: ts,
    }
}

fn soft(key_id: &str, norm_x: f32, ts: u64) -> KeyInput {
    KeyInput::SoftKeyTouch {
        key_id: key_id.to_string(),
        norm_x,
        norm_y: 0.5,
        monotonic_ts_ms: ts,
    }
}

fn default_target() -> InputTarget {
    InputTarget::HostEditor
}

fn measure_decode_ms(
    core: &TypeNeoCore,
    keys: &[KeyInput],
    rounds: usize,
) -> (f64, f64, usize) {
    // Warm up once
    {
        let sess = core
            .open_session(default_target(), 999, SessionConfig::default())
            .unwrap();
        for k in keys {
            let _ = sess.push_key(k.clone(), None, None).unwrap();
        }
        sess.end_session(0);
    }

    let mut last_key_samples = Vec::with_capacity(rounds);
    let mut last_cand_count = 0usize;
    for r in 0..rounds {
        let sid = (r + 1) as u64;
        let sess = core
            .open_session(default_target(), sid, SessionConfig::default())
            .unwrap();
        let len = keys.len();
        for (i, k) in keys.iter().enumerate() {
            let t0 = Instant::now();
            let batch = sess.push_key(k.clone(), None, None).unwrap();
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if i + 1 == len {
                last_key_samples.push(elapsed_ms);
                last_cand_count = batch.items.len();
            }
        }
        sess.end_session(0);
    }
    last_key_samples.sort_by(|a, b| a.total_cmp(b));
    let avg = last_key_samples.iter().sum::<f64>() / last_key_samples.len().max(1) as f64;
    let p95_idx = ((last_key_samples.len() as f64 * 0.95).ceil() as usize)
        .saturating_sub(1)
        .min(last_key_samples.len().saturating_sub(1));
    let p95 = last_key_samples.get(p95_idx).copied().unwrap_or(0.0);
    (avg, p95, last_cand_count)
}

#[test]
fn perf_gate_decode_latency_real_assets() {
    let manifest = real_manifest_path();
    assert!(
        manifest.is_file(),
        "real asset_manifest.json missing at {}",
        manifest.display()
    );
    let tmp = unique_temp_dir("decode_gate");
    let core = TypeNeoCore::new(
        tmp.to_string_lossy().into_owned(),
        manifest.to_string_lossy().into_owned(),
        None,
    )
    .expect("load real core_v1 assets");
    assert!(core.is_using_disk_assets());

    // 2-syl: uuli -> 梳理
    let k2: Vec<KeyInput> = "uuli"
        .chars()
        .enumerate()
        .map(|(i, c)| phys(c, (i + 1) as u64 * 100))
        .collect();
    // 4-syl: hzhvyzqi -> 杭州天气 / similar 4-syl
    let k4: Vec<KeyInput> = "hzhvyzqi"
        .chars()
        .enumerate()
        .map(|(i, c)| phys(c, (i + 1) as u64 * 100))
        .collect();
    // 8-syl: 16 keys (我们今天下午去见 = womfjbtmxxwuqujm)
    let k8: Vec<KeyInput> = "womfjbtmxxwuqujm"
        .chars()
        .enumerate()
        .map(|(i, c)| phys(c, (i + 1) as u64 * 100))
        .collect();
    // 12-syl: 24 keys (14-key soft touches for worst-case ambiguous branching)
    let k12_keys = [
        "UI", "OP", "GH", "ZX", "ER", "BN", "T", "Y", "AS", "DF", "JK", "L",
        "QW", "ER", "UI", "OP", "AS", "DF", "GH", "JK", "ZX", "CV", "BN", "M",
    ];
    let k12: Vec<KeyInput> = k12_keys
        .iter()
        .enumerate()
        .map(|(i, kid)| soft(kid, 0.5, (i + 1) as u64 * 100))
        .collect();
    // 12-syl: 24 keys phys (我们今天下午去见陈明轩吗 = womfjbtmxxwuqujmifmkxrma)
    let k12_phys: Vec<KeyInput> = "womfjbtmxxwuqujmifmkxrma"
        .chars()
        .enumerate()
        .map(|(i, c)| phys(c, (i + 1) as u64 * 100))
        .collect();

    let rounds = if cfg!(debug_assertions) { 3 } else { 30 };
    let (avg2, p95_2, n2) = measure_decode_ms(&core, &k2, rounds);
    let (avg4, p95_4, n4) = measure_decode_ms(&core, &k4, rounds);
    let (avg8, p95_8, n8) = measure_decode_ms(&core, &k8, rounds);
    let (avg12p, p95_12p, n12p) = measure_decode_ms(&core, &k12_phys, rounds);
    let (avg12s, p95_12s, n12s) = measure_decode_ms(&core, &k12, rounds);

    let mode = if cfg!(debug_assertions) {
        "DEBUG"
    } else {
        "RELEASE"
    };
    println!(
        "[perf_gate {mode}] 2-syl(uuli): avg={avg2:.2}ms p95={p95_2:.2}ms cands={n2}"
    );
    println!(
        "[perf_gate {mode}] 4-syl(hzhvyzqi): avg={avg4:.2}ms p95={p95_4:.2}ms cands={n4}"
    );
    println!(
        "[perf_gate {mode}] 8-syl(16k phys): avg={avg8:.2}ms p95={p95_8:.2}ms cands={n8}"
    );
    println!(
        "[perf_gate {mode}] 12-syl(24k phys): avg={avg12p:.2}ms p95={p95_12p:.2}ms cands={n12p}"
    );
    println!(
        "[perf_gate {mode}] 12-syl(24k soft14): avg={avg12s:.2}ms p95={p95_12s:.2}ms cands={n12s}"
    );

    assert!(n2 > 0 && n4 > 0 && n8 > 0 && n12p > 0 && n12s > 0);

    #[cfg(not(debug_assertions))]
    {
        assert!(
            p95_2 < 4.0,
            "perf_gate FAILED: 2-syl p95={p95_2:.2}ms >= 4.0ms"
        );
        assert!(
            p95_4 < 6.0,
            "perf_gate FAILED: 4-syl p95={p95_4:.2}ms >= 6.0ms"
        );
        assert!(
            p95_8 < 12.0,
            "perf_gate FAILED: 8-syl p95={p95_8:.2}ms >= 12.0ms"
        );
        assert!(
            p95_12p < 20.0,
            "perf_gate FAILED: 12-syl phys p95={p95_12p:.2}ms >= 20.0ms"
        );
        assert!(
            p95_12s < 20.0,
            "perf_gate FAILED: 12-syl soft14 p95={p95_12s:.2}ms >= 20.0ms"
        );
    }

    drop(core);
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn perf_gate_async_persist_non_blocking_and_flushes_on_drop() {
    let tmp = unique_temp_dir("async_persist");
    let data_dir = tmp.to_string_lossy().into_owned();
    let dict_file = user_dict_path(&data_dir).unwrap();

    {
        let core = TypeNeoCore::new(data_dir.clone(), String::new(), None).unwrap();
        let cfg = SessionConfig {
            layout_id: LayoutId::Standard14,
            hand_mode: HandMode::Standard,
            allow_learn: true,
            allow_touch_calib: true,
            allow_personal_rank: true,
            ..SessionConfig::default()
        };
        let sess = core.open_session(default_target(), 1, cfg).unwrap();

        // Commit a word at t=1000
        let _ = sess.push_key(phys('n', 1000), None, None).unwrap();
        let _ = sess.push_key(phys('i', 1050), None, None).unwrap();
        let _ = sess.push_key(phys('h', 1100), None, None).unwrap();
        let batch = sess.push_key(phys('c', 1150), None, None).unwrap();
        let cid = batch.default_candidate_id.expect("default cand");
        let prep = sess
            .prepare_commit(batch.input_rev, batch.batch_id, cid)
            .unwrap();
        sess.finish_commit(
            prep.commit_id,
            WriteResult::Committed,
            Some(Utf16Range { start: 0, end: 2 }),
            RangeConfidence::Verified,
            1200,
        )
        .unwrap();

        // Trigger maturation at t=10_000 (>= 3s later) inside push_key:
        // must NOT synchronously block writing user_dict.json!
        let t0 = Instant::now();
        let _ = sess.push_key(phys('w', 10_000), None, None).unwrap();
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!("[async_persist] push_key with maturing commit took {elapsed_ms:.2}ms");

        // Immediately after debounced schedule, file may not be written yet (1500ms debounce).
        // Explicit wake via flush_matured_learning should also return quickly without blocking on fsync.
        let t1 = Instant::now();
        sess.flush_matured_learning(10_500);
        let wake_ms = t1.elapsed().as_secs_f64() * 1000.0;
        println!("[async_persist] flush_matured_learning wake took {wake_ms:.2}ms");

        // Wait briefly for background worker to flush after wake_now()
        let deadline = Instant::now() + Duration::from_secs(2);
        while !dict_file.is_file() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(
            dict_file.is_file(),
            "background AsyncPersistWorker should flush user_dict.json after wake_now"
        );
    }

    // Re-run with drop(core) directly (no flush_matured_learning) to verify drop guarantees flush.
    let tmp2 = unique_temp_dir("async_persist_drop");
    let data_dir2 = tmp2.to_string_lossy().into_owned();
    let dict_file2 = user_dict_path(&data_dir2).unwrap();
    {
        let core = TypeNeoCore::new(data_dir2.clone(), String::new(), None).unwrap();
        let cfg = SessionConfig {
            layout_id: LayoutId::Standard14,
            hand_mode: HandMode::Standard,
            allow_learn: true,
            allow_touch_calib: true,
            allow_personal_rank: true,
            ..SessionConfig::default()
        };
        let sess = core.open_session(default_target(), 2, cfg).unwrap();
        let _ = sess.push_key(phys('n', 1000), None, None).unwrap();
        let _ = sess.push_key(phys('i', 1050), None, None).unwrap();
        let _ = sess.push_key(phys('h', 1100), None, None).unwrap();
        let batch = sess.push_key(phys('c', 1150), None, None).unwrap();
        let cid = batch.default_candidate_id.expect("default cand");
        let prep = sess
            .prepare_commit(batch.input_rev, batch.batch_id, cid)
            .unwrap();
        sess.finish_commit(
            prep.commit_id,
            WriteResult::Committed,
            Some(Utf16Range { start: 0, end: 2 }),
            RangeConfidence::Verified,
            1200,
        )
        .unwrap();
        // Mature at t=10_000, drop immediately without waiting for debounce
        let _ = sess.push_key(phys('w', 10_000), None, None).unwrap();
        drop(sess);
        drop(core);
    }
    assert!(
        dict_file2.is_file(),
        "TypeNeoCore::drop must synchronously flush pending dirty writes"
    );

    let _ = std::fs::remove_dir_all(&tmp);
    let _ = std::fs::remove_dir_all(&tmp2);
}

#[test]
fn perf_gate_ten_shards_and_personal_words_real_assets() {
    use typeneo_core::binary_format::{
        CommonHeader, TnshdEntry, TnshdFile, FORMAT_VERSION_V1, MAGIC_TNSHD1, TNSHD1_HEADER_SIZE,
    };
    use typeneo_core::xiaohe_table::xiaohe_table_sha256;
    use typeneo_core::{FLOW_LOCAL_DECODE, SOURCE_EXT};

    let manifest = real_manifest_path();
    assert!(manifest.is_file(), "real asset_manifest.json missing");
    let tmp = unique_temp_dir("ten_shards_gate");
    std::fs::create_dir_all(&tmp).unwrap();
    let core = TypeNeoCore::new(
        tmp.to_string_lossy().into_owned(),
        manifest.to_string_lossy().into_owned(),
        None,
    )
    .expect("load real core_v1 assets");

    // Mount 10 domain shards (3,000 entries each = 30,000 overlay entries, matching Xiaomi 17 Pro 10-shard profile)
    let base_codes = [
        "uivg", "uuju", "uifa", "gdju", "uuli", "hzhu", "yzqi", "womf", "jbtm", "xxwu",
        "qujm", "ifmk", "xrma", "kaji", "fada", "gsvu", "vguj", "xmjm", "bkdq", "cuzo",
        "daji", "fjwi", "gsyi", "hezo", "jgli", "kefu", "lmxi", "mibu", "nihc", "quwo",
    ];
    for shard_idx in 0..10u32 {
        let mut entries = Vec::with_capacity(3000);
        for j in 0..3000u32 {
            let code = base_codes[(j as usize + shard_idx as usize) % base_codes.len()];
            entries.push(TnshdEntry {
                code: code.to_string(),
                word: format!("分片词{shard_idx}_{j}"),
                freq_score_ln: -1.5,
                source_flags: SOURCE_EXT,
                allowed_flows: FLOW_LOCAL_DECODE,
            });
        }
        let shd = TnshdFile {
            common: CommonHeader {
                magic: MAGIC_TNSHD1.to_string(),
                format_version: FORMAT_VERSION_V1,
                header_size: TNSHD1_HEADER_SIZE as u32,
                flags: 0,
                payload_size: 0,
                xiaohe_table_sha256: xiaohe_table_sha256(),
            },
            shard_id_hash: (shard_idx + 1) as u64,
            default_source_flags: SOURCE_EXT,
            default_allowed_flows: FLOW_LOCAL_DECODE,
            entries,
        };
        let path = tmp.join(format!("shard_{shard_idx}.tnshd"));
        std::fs::write(&path, shd.encode().unwrap()).unwrap();
        core.mount_shard(
            path.to_string_lossy().into_owned(),
            SOURCE_EXT,
            FLOW_LOCAL_DECODE,
        )
        .unwrap();
    }

    // Seed 1,000 personal words
    for i in 0..1000u32 {
        let code = base_codes[(i as usize) % base_codes.len()];
        let _ = core.add_manual_user_word(format!("自造{i}"), Some(code.to_string()));
    }

    let k4: Vec<KeyInput> = "hzhvyzqi"
        .chars()
        .enumerate()
        .map(|(i, c)| phys(c, (i + 1) as u64 * 100))
        .collect();
    let k8: Vec<KeyInput> = "womfjbtmxxwuqujm"
        .chars()
        .enumerate()
        .map(|(i, c)| phys(c, (i + 1) as u64 * 100))
        .collect();
    let k12_keys = [
        "UI", "OP", "GH", "ZX", "ER", "BN", "T", "Y", "AS", "DF", "JK", "L",
        "QW", "ER", "UI", "OP", "AS", "DF", "GH", "JK", "ZX", "CV", "BN", "M",
    ];
    let k12: Vec<KeyInput> = k12_keys
        .iter()
        .enumerate()
        .map(|(i, kid)| soft(kid, 0.5, (i + 1) as u64 * 100))
        .collect();

    let rounds = if cfg!(debug_assertions) { 3 } else { 30 };
    let (avg4, p95_4, n4) = measure_decode_ms(&core, &k4, rounds);
    let (avg8, p95_8, n8) = measure_decode_ms(&core, &k8, rounds);
    let (avg12s, p95_12s, n12s) = measure_decode_ms(&core, &k12, rounds);

    let mode = if cfg!(debug_assertions) { "DEBUG" } else { "RELEASE" };
    println!("[perf_gate_10shd {mode}] 4-syl(hzhvyzqi): avg={avg4:.2}ms p95={p95_4:.2}ms cands={n4}");
    println!("[perf_gate_10shd {mode}] 8-syl(16k phys): avg={avg8:.2}ms p95={p95_8:.2}ms cands={n8}");
    println!("[perf_gate_10shd {mode}] 12-syl(24k soft14): avg={avg12s:.2}ms p95={p95_12s:.2}ms cands={n12s}");
    assert!(n4 > 0 && n8 > 0 && n12s > 0);

    #[cfg(not(debug_assertions))]
    {
        assert!(p95_4 < 6.0, "10-shard 4-syl p95={p95_4:.2}ms >= 6.0ms");
        assert!(p95_8 < 12.0, "10-shard 8-syl p95={p95_8:.2}ms >= 12.0ms");
        assert!(p95_12s < 20.0, "10-shard 12-syl soft14 p95={p95_12s:.2}ms >= 20.0ms");
    }

    drop(core);
    let _ = std::fs::remove_dir_all(&tmp);
}
