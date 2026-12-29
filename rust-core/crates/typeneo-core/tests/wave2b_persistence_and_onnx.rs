use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Weak};
use std::time::Duration;
use typeneo_core::{
    extract_rerank_features, user_dict_path, touch_calib_path, shards_registry_path,
    CandidateItem, HandMode, ImeCoreError, InputTarget, KdfParams, KeyInput, KeyRange, LayoutId,
    OnnxRerankBackend, PersonalLookup, RangeConfidence, RerankBackend, RerankScheduler,
    RestoreMode, SessionConfig, SlotRange, TouchSceneKey, TypeNeoCore, UserDict, Utf16Range,
    WordSeg, WriteResult, FLOW_ALL, FLOW_LOCAL_DECODE, MAX_RERANK_CACHE_ENTRIES, SOURCE_CORE,
    SOURCE_EXT, SOURCE_USER,
};
use sha2::{Digest, Sha256};

fn unique_temp_dir(label: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "typeneo_w2b_{label}_{}_{nanos}",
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

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn ref_tiny_mlp(x: &[f32]) -> f64 {
    const W1: [[f64; 4]; 5] = [
        [0.40, -0.25, 0.15, 0.30],
        [0.20, 0.50, -0.35, 0.10],
        [-0.45, 0.30, 0.60, -0.20],
        [0.35, -0.15, 0.25, 0.40],
        [0.55, 0.20, -0.10, 0.45],
    ];
    const B1: [f64; 4] = [0.10, -0.05, 0.20, 0.05];
    const W2: [f64; 4] = [0.60, -0.40, 0.50, 0.35];
    const B2: f64 = -0.12;
    let mut out = B2;
    for j in 0..4 {
        let mut s = B1[j];
        for i in 0..5 {
            s += (x[i] as f64) * W1[i][j];
        }
        out += s.max(0.0) * W2[j];
    }
    out
}

fn make_dummy_cand(id: u64, text: &str, score: f32, full: bool, en: bool) -> CandidateItem {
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

fn make_tnshd_bytes(code: &str, word: &str, source_flags: u32, allowed_flows: u32) -> Vec<u8> {
    let shd = typeneo_core::binary_format::TnshdFile {
        common: typeneo_core::binary_format::CommonHeader {
            magic: typeneo_core::binary_format::MAGIC_TNSHD1.to_string(),
            format_version: typeneo_core::binary_format::FORMAT_VERSION_V1,
            header_size: typeneo_core::binary_format::TNSHD1_HEADER_SIZE as u32,
            flags: 0,
            payload_size: 0,
            xiaohe_table_sha256: typeneo_core::xiaohe_table_sha256(),
        },
        shard_id_hash: 0x1234_5678,
        default_source_flags: source_flags,
        default_allowed_flows: allowed_flows,
        entries: vec![typeneo_core::binary_format::TnshdEntry {
            code: code.to_string(),
            word: word.to_string(),
            freq_score_ln: 0.5,
            source_flags,
            allowed_flows,
        }],
    };
    shd.encode().unwrap()
}

#[test]
fn persistence_roundtrip_unigrams_staging_bigrams_ema_and_shards_across_restart() {
    let dir = unique_temp_dir("roundtrip");
    std::fs::create_dir_all(&dir).unwrap();
    let data_dir = dir.to_string_lossy().into_owned();
    let scene = TouchSceneKey {
        layout_id: LayoutId::Standard14,
        hand_mode: HandMode::Standard,
        keyboard_width_px: 1080,
    };

    // Cold-start on empty data_dir MUST NOT create personal/ dir or files.
    {
        let core = TypeNeoCore::new(data_dir.clone(), "".into(), None).unwrap();
        assert!(!dir.join("personal").exists());
        drop(core);
        assert!(!dir.join("personal").exists());
    }

    // Write shards for persistence test
    let shard_on_path = dir.join("custom_on.tnshd1");
    let shard_off_path = dir.join("custom_off.tnshd1");
    let shard_purge_path = dir.join("custom_purge.tnshd1");
    std::fs::write(&shard_on_path, make_tnshd_bytes("vhww", "张伟", SOURCE_EXT, FLOW_ALL)).unwrap();
    std::fs::write(&shard_off_path, make_tnshd_bytes("liuu", "李四", SOURCE_EXT, FLOW_ALL)).unwrap();
    std::fs::write(&shard_purge_path, make_tnshd_bytes("wuwu", "王五", SOURCE_EXT, FLOW_ALL)).unwrap();

    // Populate state in core #1
    {
        let core = TypeNeoCore::new(data_dir.clone(), "".into(), None).unwrap();
        assert!(core.add_manual_user_word("星河".into(), Some("xkhe".into())));
        // Re-add same word with a new code to verify old code unindexing
        assert!(core.add_manual_user_word("星河".into(), Some("xkhr".into())));
        core.add_manual_user_bigram("去见".into(), "陈明轩".into(), 3);

        // Commit a known word (RK-01 soft keys -> matures into unigram + 9 touch EMA samples)
        let s = core
            .open_session(InputTarget::HostEditor, 1, SessionConfig::default())
            .unwrap();
        let seq = [
            ("BN", 0.82), ("UI", 0.82), ("ZX", 0.18), ("DF", 0.18), ("DF", 0.32),
            ("AS", 0.18), ("UI", 0.18), ("DF", 0.82), ("M", 0.50), ("ER", 0.18),
        ];
        let mut last = None;
        for (i, (k, x)) in seq.iter().enumerate() {
            last = Some(s.push_key(soft(k, *x, i as u64 * 10), None, None).unwrap());
        }
        let b = last.unwrap();
        let p = s
            .prepare_commit(b.input_rev, b.batch_id, b.items[0].candidate_id)
            .unwrap();
        s.finish_commit(
            p.commit_id,
            WriteResult::Committed,
            Some(Utf16Range { start: 0, end: 5 }),
            RangeConfidence::Verified,
            1_000,
        )
        .unwrap();
        s.flush_matured_learning(4_500);
        assert_eq!(core.calibrated_touch_sample_count(scene), 9);

        // Also seed a staging word via direct persistence test check on UserDict index
        let mut d = UserDict::new();
        d.record_unigram("甲乙", "jbyi", SOURCE_USER, FLOW_LOCAL_DECODE);
        assert!(d.has_user_prefix("jb"));
        d.delete_unigram("甲乙");
        assert!(!d.has_user_prefix("jb"));

        // Mount shards, disable one, unmount+purge another
        let on_id = shard_on_path.to_string_lossy().into_owned();
        let off_id = shard_off_path.to_string_lossy().into_owned();
        let purge_id = shard_purge_path.to_string_lossy().into_owned();
        core.mount_shard(on_id, SOURCE_EXT, FLOW_ALL).unwrap();
        core.mount_shard(off_id.clone(), SOURCE_EXT, FLOW_ALL).unwrap();
        core.set_shard_enabled(off_id, false).unwrap();
        core.mount_shard(purge_id.clone(), SOURCE_EXT, FLOW_ALL).unwrap();
        core.unmount_shard(purge_id, true).unwrap();
        assert!(!shard_purge_path.exists(), "purge_files=true must delete shard file");

        // Verify files exist and registry excludes core_zh_v1
        assert!(user_dict_path(&data_dir).unwrap().is_file());
        assert!(touch_calib_path(&data_dir).unwrap().is_file());
        let reg_path = shards_registry_path(&data_dir).unwrap();
        assert!(reg_path.is_file());
        let reg_raw = std::fs::read_to_string(&reg_path).unwrap();
        assert!(!reg_raw.contains("core_zh_v1"));
    }

    // Also inject a staging record into user_dict.json to verify staging roundtrip
    {
        let p = user_dict_path(&data_dir).unwrap();
        let mut v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
        v["staging"] = serde_json::json!([{
            "key": "新词甲",
            "code": "xbci",
            "commit_ids": [42],
            "source_flags": SOURCE_USER,
            "allowed_flows": FLOW_LOCAL_DECODE,
            "last_ts_ms": 9999
        }]);
        std::fs::write(&p, serde_json::to_vec(&v).unwrap()).unwrap();
    }

    // Restart core #2 and verify all state recovered cleanly
    {
        let core = TypeNeoCore::new(data_dir.clone(), "".into(), None).unwrap();
        let unis = core.list_user_unigrams(0, 50);
        assert!(unis.items.iter().any(|u| u.key == "星河" && u.code == "xkhr"));
        assert!(unis.items.iter().any(|u| u.key == "你在打什么"));
        let bis = core.list_user_bigrams(0, 50);
        assert!(bis.items.iter().any(|b| b.key == "去见→陈明轩" && b.freq == 3));
        let stgs = core.list_staging_words(0, 50);
        assert_eq!(stgs.total_count, 1);
        assert_eq!(stgs.items[0].key, "新词甲");
        assert_eq!(core.calibrated_touch_sample_count(scene), 9);

        let shards = core.list_shards();
        let on_info = shards
            .iter()
            .find(|s| s.shard_id == shard_on_path.to_string_lossy().as_ref())
            .expect("enabled shard should persist");
        assert!(on_info.enabled);
        let off_info = shards
            .iter()
            .find(|s| s.shard_id == shard_off_path.to_string_lossy().as_ref())
            .expect("disabled shard should persist");
        assert!(!off_info.enabled);

        // Enabled shard decodes; disabled shard does NOT decode
        let s = core
            .open_session(InputTarget::HostEditor, 2, SessionConfig::default())
            .unwrap();
        for (i, ch) in "vhww".chars().enumerate() {
            s.push_key(phys(ch, i as u64), None, None).unwrap();
        }
        let b_on = s.redecode(None, None).unwrap();
        assert_eq!(b_on.items[0].text, "张伟");

        s.clear_composing_with_snapshot();
        for (i, ch) in "liuu".chars().enumerate() {
            s.push_key(phys(ch, 10 + i as u64), None, None).unwrap();
        }
        let b_off = s.redecode(None, None).unwrap();
        assert_eq!(b_off.default_candidate_id, None);

        // Corrupt shards_registry / touch_calib gracefully ignored on cold start
        std::fs::write(dir.join("personal/user_dict.json"), b"{not valid json").unwrap();
        let core_corrupt = TypeNeoCore::new(data_dir.clone(), "".into(), None).unwrap();
        assert_eq!(core_corrupt.list_user_unigrams(0, 10).total_count, 0);
        // Reset persists cleanly
        core_corrupt.reset_all_learning();
        assert_eq!(core_corrupt.calibrated_touch_sample_count(scene), 0);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn incognito_mode_zero_disk_writes_on_flush_backspace_end_session_and_drop() {
    let dir = unique_temp_dir("incognito");
    std::fs::create_dir_all(&dir).unwrap();
    let data_dir = dir.to_string_lossy().into_owned();

    let incognito_cfg = SessionConfig {
        allow_learn: false,
        allow_touch_calib: false,
        ..SessionConfig::default()
    };

    // Part A: completely fresh data_dir -> ZERO files/dirs created
    {
        let core = TypeNeoCore::new(data_dir.clone(), "".into(), None).unwrap();
        let s = core
            .open_session(InputTarget::HostEditor, 1, incognito_cfg.clone())
            .unwrap();
        for (i, ch) in "xnhe".chars().enumerate() {
            s.push_key(phys(ch, i as u64), None, None).unwrap();
        }
        let b1 = s.redecode(None, None).unwrap();
        let p1 = s
            .prepare_commit(b1.input_rev, b1.batch_id, b1.items[0].candidate_id)
            .unwrap();
        s.finish_commit(
            p1.commit_id,
            WriteResult::Committed,
            Some(Utf16Range { start: 0, end: 2 }),
            RangeConfidence::Verified,
            100,
        )
        .unwrap();

        // Backspace inside rollback window: MUST restore prev_word but NOT penalize or mark dirty
        let out = s.on_backspace_progress(Utf16Range { start: 0, end: 2 }, true, 200);
        assert_eq!(out.rolled_back_words, 1);
        assert!(!out.penalized_any);
        assert_eq!(s.current_prev_word(), None);

        // Second commit + flush + end_session + drop
        for (i, ch) in "tmqi".chars().enumerate() {
            s.push_key(phys(ch, 300 + i as u64), None, None).unwrap();
        }
        let b2 = s.redecode(None, None).unwrap();
        let p2 = s
            .prepare_commit(b2.input_rev, b2.batch_id, b2.items[0].candidate_id)
            .unwrap();
        s.finish_commit(
            p2.commit_id,
            WriteResult::Committed,
            Some(Utf16Range { start: 0, end: 2 }),
            RangeConfidence::Verified,
            400,
        )
        .unwrap();
        s.flush_matured_learning(5_000);
        s.end_session(6_000);
        drop(s);
        drop(core);

        assert!(
            !dir.join("personal").exists(),
            "incognito mode must not create personal/ directory or files"
        );
    }

    // Part B: pre-existing persisted file bytes remain untouched
    let ud_path = user_dict_path(&data_dir).unwrap();
    let baseline_bytes = {
        let core = TypeNeoCore::new(data_dir.clone(), "".into(), None).unwrap();
        assert!(core.add_manual_user_word("基线".into(), Some("jixm".into())));
        drop(core);
        std::fs::read(&ud_path).unwrap()
    };
    {
        let core = TypeNeoCore::new(data_dir.clone(), "".into(), None).unwrap();
        let s = core
            .open_session(InputTarget::HostEditor, 2, incognito_cfg)
            .unwrap();
        for (i, ch) in "nihc".chars().enumerate() {
            s.push_key(phys(ch, i as u64), None, None).unwrap();
        }
        let b = s.redecode(None, None).unwrap();
        let p = s
            .prepare_commit(b.input_rev, b.batch_id, b.items[0].candidate_id)
            .unwrap();
        s.finish_commit(
            p.commit_id,
            WriteResult::Committed,
            Some(Utf16Range { start: 0, end: 2 }),
            RangeConfidence::Verified,
            100,
        )
        .unwrap();
        let out = s.on_backspace_progress(Utf16Range { start: 0, end: 2 }, true, 200);
        assert!(!out.penalized_any);
        s.flush_matured_learning(5_000);
        s.end_session(6_000);
        drop(s);
        drop(core);
    }
    assert_eq!(std::fs::read(&ud_path).unwrap(), baseline_bytes);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn active_restore_pointer_cold_start_crash_recovery_and_idempotency() {
    let dir = unique_temp_dir("restore_crash");
    std::fs::create_dir_all(&dir).unwrap();
    let data_dir = dir.to_string_lossy().into_owned();
    let backup_path = dir.join("backup.tnbak");
    let ptr_path = dir.join("active_restore.json");
    let fast_kdf = KdfParams {
        m_kib: 8,
        t_cost: 1,
        p_cost: 1,
    };
    let scene = TouchSceneKey {
        layout_id: LayoutId::Standard14,
        hand_mode: HandMode::Standard,
        keyboard_width_px: 1080,
    };

    // Create a backup containing word "备份词" + touch calibration
    {
        let core = TypeNeoCore::new(data_dir.clone(), "".into(), None).unwrap();
        core.set_backup_kdf_params(fast_kdf).unwrap();
        core.add_manual_user_word("备份词".into(), Some("bwff".into()));
        let s = core
            .open_session(InputTarget::HostEditor, 1, SessionConfig::default())
            .unwrap();
        let seq = [
            ("BN", 0.82), ("UI", 0.82), ("ZX", 0.18), ("DF", 0.18), ("DF", 0.32),
            ("AS", 0.18), ("UI", 0.18), ("DF", 0.82), ("M", 0.50), ("ER", 0.18),
        ];
        let mut last = None;
        for (i, (k, x)) in seq.iter().enumerate() {
            last = Some(s.push_key(soft(k, *x, i as u64 * 10), None, None).unwrap());
        }
        let b = last.unwrap();
        let p = s
            .prepare_commit(b.input_rev, b.batch_id, b.items[0].candidate_id)
            .unwrap();
        s.finish_commit(
            p.commit_id,
            WriteResult::Committed,
            Some(Utf16Range { start: 0, end: 5 }),
            RangeConfidence::Verified,
            1_000,
        )
        .unwrap();
        s.flush_matured_learning(4_500);
        core.export_tnbak(
            "secret-pass".into(),
            "[]".into(),
            backup_path.to_string_lossy().into_owned(),
        )
        .unwrap();
        core.reset_all_learning();
        core.add_manual_user_word("旧词".into(), Some("jqci".into()));
        assert_eq!(core.calibrated_touch_sample_count(scene), 0);
    }

    // 1. PREPARING crash: orphan staging removed, old gen preserved
    let prep_gen;
    {
        let core = TypeNeoCore::new(data_dir.clone(), "".into(), None).unwrap();
        core.set_backup_kdf_params(fast_kdf).unwrap();
        let stg = core
            .prepare_restore_tnbak(
                "r_prep".into(),
                backup_path.to_string_lossy().into_owned(),
                "secret-pass".into(),
                RestoreMode::Overwrite,
                true,
            )
            .unwrap();
        prep_gen = stg.rust_gen;
        std::fs::write(
            &ptr_path,
            serde_json::json!({
                "restore_id": "r_prep",
                "rust_gen": prep_gen,
                "state": "PREPARING"
            })
            .to_string(),
        )
        .unwrap();
        assert!(dir.join("restore_staging/r_prep.json").is_file());
    }
    {
        let core = TypeNeoCore::new(
            data_dir.clone(),
            "".into(),
            Some(ptr_path.to_string_lossy().into_owned()),
        )
        .unwrap();
        assert!(!dir.join("restore_staging/r_prep.json").exists());
        let unis = core.list_user_unigrams(0, 20);
        assert!(unis.items.iter().any(|u| u.key == "旧词"));
        assert!(!unis.items.iter().any(|u| u.key == "备份词"));
    }

    // 2. COMMITTED crash: staging replayed & persisted, stage deleted, idempotent activate
    let comm_gen;
    {
        let core = TypeNeoCore::new(data_dir.clone(), "".into(), None).unwrap();
        core.set_backup_kdf_params(fast_kdf).unwrap();
        let stg = core
            .prepare_restore_tnbak(
                "r_comm".into(),
                backup_path.to_string_lossy().into_owned(),
                "secret-pass".into(),
                RestoreMode::Overwrite,
                true,
            )
            .unwrap();
        comm_gen = stg.rust_gen;
        std::fs::write(
            &ptr_path,
            serde_json::json!({
                "restore_id": "r_comm",
                "rust_gen": comm_gen,
                "state": "COMMITTED"
            })
            .to_string(),
        )
        .unwrap();
        assert!(dir.join("restore_staging/r_comm.json").is_file());
    }
    {
        let core = TypeNeoCore::new(
            data_dir.clone(),
            "".into(),
            Some(ptr_path.to_string_lossy().into_owned()),
        )
        .unwrap();
        assert!(!dir.join("restore_staging/r_comm.json").exists());
        let unis = core.list_user_unigrams(0, 20);
        assert!(unis.items.iter().any(|u| u.key == "备份词"));
        assert!(!unis.items.iter().any(|u| u.key == "旧词"));
        assert_eq!(core.calibrated_touch_sample_count(scene), 9);

        // Idempotent repeat activation
        assert_eq!(
            core.activate_restore_generation("r_comm".into(), comm_gen),
            Ok(())
        );
        // Wrong gen rejected
        assert_eq!(
            core.activate_restore_generation("r_comm".into(), comm_gen + 99),
            Err(ImeCoreError::RestoreStageFailed)
        );
    }

    // 3. Case B: cold-start disk staging activation & discard_restore_staging cleanup
    let disk_gen;
    {
        let core = TypeNeoCore::new(data_dir.clone(), "".into(), None).unwrap();
        core.set_backup_kdf_params(fast_kdf).unwrap();
        let stg = core
            .prepare_restore_tnbak(
                "r_disk".into(),
                backup_path.to_string_lossy().into_owned(),
                "secret-pass".into(),
                RestoreMode::Merge,
                false,
            )
            .unwrap();
        disk_gen = stg.rust_gen;
        let _ = core
            .prepare_restore_tnbak(
                "r_discard".into(),
                backup_path.to_string_lossy().into_owned(),
                "secret-pass".into(),
                RestoreMode::Merge,
                false,
            )
            .unwrap();
    }
    {
        let core = TypeNeoCore::new(data_dir.clone(), "".into(), None).unwrap();
        assert_eq!(
            core.activate_restore_generation("r_disk".into(), disk_gen),
            Ok(())
        );
        assert!(!dir.join("restore_staging/r_disk.json").exists());
        assert!(dir.join("restore_staging/r_discard.json").is_file());
        core.discard_restore_staging("r_discard".into());
        assert!(!dir.join("restore_staging/r_discard.json").exists());
    }

    let _ = std::fs::remove_dir_all(&dir);
}

struct SlowOnnxWrapper {
    inner: Arc<OnnxRerankBackend>,
    sleep_ms: u64,
}

impl RerankBackend for SlowOnnxWrapper {
    fn score_candidates(
        &self,
        pool: &[CandidateItem],
        prev_word: Option<&str>,
    ) -> HashMap<u64, f64> {
        let out = self.inner.score_candidates(pool, prev_word);
        std::thread::sleep(Duration::from_millis(self.sleep_ms));
        out
    }

    fn release_cache(&self) {
        self.inner.release_cache();
    }
}

#[test]
fn onnx_rerank_backend_parity_under_1e5_fallback_timeout_and_zero_leak() {
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/tiny_rerank_mlp.onnx");
    assert!(fixture.is_file(), "missing {}", fixture.display());
    let onnx_bytes = std::fs::read(&fixture).unwrap();
    let expected_sha = sha256_hex(&onnx_bytes);

    let backend = Arc::new(OnnxRerankBackend::from_onnx_bytes(&onnx_bytes, 5).unwrap());

    // 1. Float parity < 1e-5 against pure-Rust reference MLP
    let samples = vec![
        vec![0.0_f32, 0.0, 0.0, 0.0, 0.0],
        vec![-0.5, 0.25, 1.0 / 6.0, 1.0, 1.0],
        vec![1.0, -0.5, 0.3, 0.0, 0.5],
        vec![-1.2, 0.75, 0.5, 1.0, 0.0],
    ];
    for s in &samples {
        let got = backend.score_feature_vector(s).unwrap();
        let expected = ref_tiny_mlp(s);
        let err = (got - expected).abs();
        assert!(err < 1e-5, "MLP parity err={err} got={got} expected={expected}");
    }
    let batch_scores = backend.score_feature_matrix(&samples).unwrap();
    for (s, got) in samples.iter().zip(batch_scores.iter()) {
        assert!((*got - ref_tiny_mlp(s)).abs() < 1e-5);
    }

    // 2. Bounded cache (1000 distinct vectors -> <= MAX_RERANK_CACHE_ENTRIES) & release_cache shrink
    for i in 0..1_000usize {
        let v = [
            (i as f32) * 0.001,
            -((i % 17) as f32) * 0.05,
            0.25,
            (i % 2) as f32,
            0.5,
        ];
        let _ = backend.score_feature_vector(&v).unwrap();
        assert!(backend.cache_len() <= MAX_RERANK_CACHE_ENTRIES);
    }
    assert!(backend.cache_len() > 0);

    // 3. Top-8 full-coverage-only isolation via RerankScheduler
    let mut sched = RerankScheduler::new();
    sched.load_backend(backend.clone(), 1.0, 50.0);
    let mut items = Vec::new();
    for i in 0..10u64 {
        items.push(make_dummy_cand(i + 1, &format!("词{i}"), -(i as f32) * 0.1, true, false));
    }
    items.push(make_dummy_cand(100, "pdf", -0.01, false, true)); // EN whitelist
    let rank9_score_before = items[8].score;
    let en_score_before = items[10].score;
    let first_batch = typeneo_core::CandidateBatch {
        target: InputTarget::HostEditor,
        session_id: 1,
        input_rev: 1,
        batch_id: 1,
        is_reranked: false,
        default_candidate_id: Some(1),
        items: items.clone(),
        active_display_path: vec!["ni".into()],
        has_odd_tail_key: false,
        odd_tail_display: None,
    };
    sched.submit(typeneo_core::RerankRequest {
        target: InputTarget::HostEditor,
        session_id: 1,
        input_rev: 1,
        prev_word: Some("去见".into()),
        first_pass_batch: first_batch.clone(),
        first_pass_breakdowns: Default::default(),
    });
    let reranked = sched.execute_next(InputTarget::HostEditor, 2, None).unwrap();
    assert!(reranked.is_reranked);
    // Verify rank 9 and EN whitelist untouched
    let r9 = reranked.items.iter().find(|c| c.candidate_id == 9).unwrap();
    assert_eq!(r9.score, rank9_score_before);
    let en = reranked.items.iter().find(|c| c.candidate_id == 100).unwrap();
    assert_eq!(en.score, en_score_before);
    // Verify Top-1 score matches ref_tiny_mlp on extracted features
    let f0 = extract_rerank_features(&items[0], Some("去见"), 0, 8, 5);
    let expected_c1 = items[0].score + (ref_tiny_mlp(&f0) as f32);
    let c1 = reranked.items.iter().find(|c| c.candidate_id == 1).unwrap();
    assert!((c1.score - expected_c1).abs() < 1e-4);

    // 4. Memory pressure level 1 shrinks cache & scratch
    sched.on_memory_pressure(1);
    assert_eq!(backend.cache_len(), 0);
    assert_eq!(backend.scratch_capacity(), 0);

    // 5. Fallback tests: missing file / bad sha256 / corrupt bytes preserve existing scheduler backend
    let dir = unique_temp_dir("onnx_fallback");
    std::fs::create_dir_all(&dir).unwrap();
    let bad_manifest = dir.join("bad_missing.json");
    std::fs::write(
        &bad_manifest,
        serde_json::json!({
            "schema_version": 1,
            "model_id": "missing_onnx",
            "onnx_model_file": "does_not_exist.onnx",
            "input_dim": 5
        })
        .to_string(),
    )
    .unwrap();
    assert_eq!(
        sched.load_from_manifest_path(&bad_manifest),
        Err(ImeCoreError::ShardLoadFailed)
    );
    assert!(sched.is_loaded(), "existing backend must stay intact on error");

    let local_onnx = dir.join("model.onnx");
    std::fs::write(&local_onnx, &onnx_bytes).unwrap();
    let bad_sha_manifest = dir.join("bad_sha.json");
    std::fs::write(
        &bad_sha_manifest,
        serde_json::json!({
            "schema_version": 1,
            "model_id": "bad_sha",
            "onnx_model_file": "model.onnx",
            "sha256": "0000000000000000000000000000000000000000000000000000000000000000",
            "input_dim": 5
        })
        .to_string(),
    )
    .unwrap();
    assert_eq!(
        sched.load_from_manifest_path(&bad_sha_manifest),
        Err(ImeCoreError::ShardLoadFailed)
    );
    assert!(sched.is_loaded());

    let corrupt_onnx = dir.join("corrupt.onnx");
    std::fs::write(&corrupt_onnx, b"definitely not an onnx protobuf").unwrap();
    let corrupt_manifest = dir.join("corrupt.json");
    std::fs::write(
        &corrupt_manifest,
        serde_json::json!({
            "schema_version": 1,
            "model_id": "corrupt",
            "onnx_model_file": "corrupt.onnx",
            "input_dim": 5
        })
        .to_string(),
    )
    .unwrap();
    assert_eq!(
        sched.load_from_manifest_path(&corrupt_manifest),
        Err(ImeCoreError::ShardLoadFailed)
    );
    assert!(sched.is_loaded());

    // Valid manifest loads cleanly
    let ok_manifest = dir.join("ok.json");
    std::fs::write(
        &ok_manifest,
        serde_json::json!({
            "schema_version": 1,
            "model_id": "tiny_mlp_v1",
            "runtime": "tract-onnx",
            "onnx_model_file": "model.onnx",
            "sha256": expected_sha,
            "input_dim": 5,
            "gamma_neural": 1.0,
            "latency_guard_ms": 50.0
        })
        .to_string(),
    )
    .unwrap();
    assert_eq!(sched.load_from_manifest_path(&ok_manifest), Ok(()));
    assert!(sched.is_loaded());

    // 6. >50ms latency guard circuit breaker wrapping real OnnxRerankBackend
    let slow = Arc::new(SlowOnnxWrapper {
        inner: backend.clone(),
        sleep_ms: 60,
    });
    sched.load_backend(slow, 1.0, 50.0);
    sched.submit(typeneo_core::RerankRequest {
        target: InputTarget::HostEditor,
        session_id: 1,
        input_rev: 2,
        prev_word: None,
        first_pass_batch: first_batch,
        first_pass_breakdowns: Default::default(),
    });
    assert!(sched.execute_next(InputTarget::HostEditor, 3, None).is_none());
    assert!(sched.is_paused_for_latency());
    assert_eq!(backend.cache_len(), 0);

    // 7. Zero leak: Weak::strong_count() == 0 after on_memory_pressure(2) and unload
    let weak_a: Weak<OnnxRerankBackend>;
    {
        let mut sched2 = RerankScheduler::new();
        let b = Arc::new(OnnxRerankBackend::from_onnx_bytes(&onnx_bytes, 5).unwrap());
        weak_a = Arc::downgrade(&b);
        sched2.load_backend(b, 1.0, 50.0);
        sched2.on_memory_pressure(2);
        assert!(!sched2.is_loaded());
        assert_eq!(weak_a.strong_count(), 0);
    }

    let weak_b: Weak<OnnxRerankBackend>;
    {
        let core = TypeNeoCore::new("".into(), "".into(), None).unwrap();
        let b = Arc::new(OnnxRerankBackend::from_onnx_bytes(&onnx_bytes, 5).unwrap());
        weak_b = Arc::downgrade(&b);
        core.set_rerank_backend(b, 1.0, 50.0);
        core.unload_rerank_model();
        assert!(!core.is_rerank_loaded());
        assert_eq!(weak_b.strong_count(), 0);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn multi_session_incognito_does_not_drop_normal_touch_samples_or_flush_dirty_state() {
    let dir = unique_temp_dir("incognito_interleave");
    std::fs::create_dir_all(&dir).unwrap();
    let data_dir = dir.to_string_lossy().into_owned();
    let scene = TouchSceneKey {
        layout_id: LayoutId::Standard14,
        hand_mode: HandMode::Standard,
        keyboard_width_px: 1080,
    };

    {
        let core = TypeNeoCore::new(data_dir.clone(), "".into(), None).unwrap();
        let s_norm = core
            .open_session(InputTarget::HostEditor, 1, SessionConfig::default())
            .unwrap();
        let seq = [
            ("BN", 0.82), ("UI", 0.82), ("ZX", 0.18), ("DF", 0.18), ("DF", 0.32),
            ("AS", 0.18), ("UI", 0.18), ("DF", 0.82), ("M", 0.50), ("ER", 0.18),
        ];
        let mut last = None;
        for (i, (k, x)) in seq.iter().enumerate() {
            last = Some(s_norm.push_key(soft(k, *x, i as u64 * 10), None, None).unwrap());
        }
        let b = last.unwrap();
        let p = s_norm
            .prepare_commit(b.input_rev, b.batch_id, b.items[0].candidate_id)
            .unwrap();
        s_norm
            .finish_commit(
                p.commit_id,
                WriteResult::Committed,
                Some(Utf16Range { start: 0, end: 5 }),
                RangeConfidence::Verified,
                1_000,
            )
            .unwrap();

        // Also open an incognito session and flush/end/drop it AFTER the 3s window.
        let incog_cfg = SessionConfig {
            allow_learn: false,
            allow_touch_calib: false,
            ..SessionConfig::default()
        };
        let s_incog = core
            .open_session(InputTarget::HostEditor, 2, incog_cfg)
            .unwrap();
        s_incog.flush_matured_learning(4_500);
        s_incog.end_session(4_600);
        drop(s_incog);

        // Incognito must NOT have written personal/ files or discarded s_norm's touch samples.
        assert!(!dir.join("personal").exists());
        assert_eq!(core.calibrated_touch_sample_count(scene), 0);

        // Now a normal session with allow_touch_calib=false must also NOT discard s_norm's samples.
        let no_touch_cfg = SessionConfig {
            allow_learn: true,
            allow_touch_calib: false,
            ..SessionConfig::default()
        };
        let s_notouch = core
            .open_session(InputTarget::HostEditor, 3, no_touch_cfg)
            .unwrap();
        s_notouch.flush_matured_learning(4_700);
        s_notouch.end_session(4_800);
        drop(s_notouch);
        assert_eq!(core.calibrated_touch_sample_count(scene), 0);

        // When normal session flushes, ALL 9 touch samples fold in memory and persist on flush.
        s_norm.flush_matured_learning(5_000);
        assert_eq!(core.calibrated_touch_sample_count(scene), 9);
        core.flush_persistence().unwrap();
        assert!(touch_calib_path(&data_dir).unwrap().is_file());
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn committed_replay_touch_write_failure_retains_staging_and_recovers_on_retry() {
    let dir = unique_temp_dir("restore_partial_fail");
    std::fs::create_dir_all(&dir).unwrap();
    let data_dir = dir.to_string_lossy().into_owned();
    let backup_path = dir.join("backup.tnbak");
    let ptr_path = dir.join("active_restore.json");
    let fast_kdf = KdfParams {
        m_kib: 8,
        t_cost: 1,
        p_cost: 1,
    };
    let scene = TouchSceneKey {
        layout_id: LayoutId::Standard14,
        hand_mode: HandMode::Standard,
        keyboard_width_px: 1080,
    };

    // Export backup with word "新恢复词" + touch calibration
    {
        let core = TypeNeoCore::new(data_dir.clone(), "".into(), None).unwrap();
        core.set_backup_kdf_params(fast_kdf).unwrap();
        core.add_manual_user_word("新恢复词".into(), Some("xbhf".into()));
        let s = core
            .open_session(InputTarget::HostEditor, 1, SessionConfig::default())
            .unwrap();
        let seq = [
            ("BN", 0.82), ("UI", 0.82), ("ZX", 0.18), ("DF", 0.18), ("DF", 0.32),
            ("AS", 0.18), ("UI", 0.18), ("DF", 0.82), ("M", 0.50), ("ER", 0.18),
        ];
        let mut last = None;
        for (i, (k, x)) in seq.iter().enumerate() {
            last = Some(s.push_key(soft(k, *x, i as u64 * 10), None, None).unwrap());
        }
        let b = last.unwrap();
        let p = s
            .prepare_commit(b.input_rev, b.batch_id, b.items[0].candidate_id)
            .unwrap();
        s.finish_commit(
            p.commit_id,
            WriteResult::Committed,
            Some(Utf16Range { start: 0, end: 5 }),
            RangeConfidence::Verified,
            1_000,
        )
        .unwrap();
        s.flush_matured_learning(4_500);
        core.export_tnbak(
            "secret-pass".into(),
            "[]".into(),
            backup_path.to_string_lossy().into_owned(),
        )
        .unwrap();
        core.reset_all_learning();
        core.add_manual_user_word("原词".into(), Some("yrci".into()));
    }

    // Corrupt active_restore.json is safely ignored
    std::fs::write(&ptr_path, b"{not json").unwrap();
    {
        let core = TypeNeoCore::new(
            data_dir.clone(),
            "".into(),
            Some(ptr_path.to_string_lossy().into_owned()),
        )
        .unwrap();
        assert!(core.list_user_unigrams(0, 10).items.iter().any(|u| u.key == "原词"));
    }

    // Prepare restore r_partial and point active_restore.json with state omitted (None -> replay)
    let comm_gen;
    {
        let core = TypeNeoCore::new(data_dir.clone(), "".into(), None).unwrap();
        core.set_backup_kdf_params(fast_kdf).unwrap();
        let stg = core
            .prepare_restore_tnbak(
                "r_partial".into(),
                backup_path.to_string_lossy().into_owned(),
                "secret-pass".into(),
                RestoreMode::Overwrite,
                true,
            )
            .unwrap();
        comm_gen = stg.rust_gen;
    }
    std::fs::write(
        &ptr_path,
        serde_json::json!({
            "restore_id": "r_partial",
            "rust_gen": comm_gen
        })
        .to_string(),
    )
    .unwrap();

    // Force save_touch_calib to fail by placing a directory at personal/touch_calib.json
    let tc_path = touch_calib_path(&data_dir).unwrap();
    let _ = std::fs::remove_file(&tc_path);
    std::fs::create_dir_all(&tc_path).unwrap();

    {
        let core = TypeNeoCore::new(
            data_dir.clone(),
            "".into(),
            Some(ptr_path.to_string_lossy().into_owned()),
        )
        .unwrap();
        // Stage file MUST be retained, old dict MUST be preserved (user_dict.rust_gen NOT bumped).
        assert!(dir.join("restore_staging/r_partial.json").is_file());
        let unis = core.list_user_unigrams(0, 10);
        assert!(unis.items.iter().any(|u| u.key == "原词"));
        assert!(!unis.items.iter().any(|u| u.key == "新恢复词"));
    }
    // Also verify disk user_dict.json still has old gen (< comm_gen)
    let disk_dict = UserDict::from_snapshot_json(
        &std::fs::read_to_string(user_dict_path(&data_dir).unwrap()).unwrap(),
    )
    .unwrap();
    assert!(disk_dict.rust_gen < comm_gen);

    // Clear the fault and restart -> full replay succeeds cleanly and deletes staging file!
    std::fs::remove_dir(&tc_path).unwrap();
    {
        let core = TypeNeoCore::new(
            data_dir.clone(),
            "".into(),
            Some(ptr_path.to_string_lossy().into_owned()),
        )
        .unwrap();
        assert!(!dir.join("restore_staging/r_partial.json").exists());
        let unis = core.list_user_unigrams(0, 10);
        assert!(unis.items.iter().any(|u| u.key == "新恢复词"));
        assert!(!unis.items.iter().any(|u| u.key == "原词"));
        assert_eq!(core.calibrated_touch_sample_count(scene), 9);
    }

    // Leftover staging file after already committed rust_gen is cleaned up on cold start
    let stale_stage = dir.join("restore_staging/r_partial.json");
    std::fs::write(&stale_stage, b"{}").unwrap();
    {
        let _core = TypeNeoCore::new(
            data_dir.clone(),
            "".into(),
            Some(ptr_path.to_string_lossy().into_owned()),
        )
        .unwrap();
        assert!(!stale_stage.exists());
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn user_dict_from_snapshot_duplicate_key_unindexes_stale_code() {
    let snap_json = serde_json::json!({
        "schema_version": 1,
        "rust_gen": 3,
        "active_restore_id": "r1",
        "last_decay_ts_ms": 0,
        "unigrams": [
            { "key": "星河", "code": "ab", "freq": 1, "source_flags": SOURCE_USER, "allowed_flows": FLOW_LOCAL_DECODE },
            { "key": "星河", "code": "cd", "freq": 2, "source_flags": SOURCE_USER, "allowed_flows": FLOW_LOCAL_DECODE }
        ],
        "bigrams": [],
        "staging": [],
        "penalties": {}
    })
    .to_string();

    let dict = UserDict::from_snapshot_json(&snap_json).unwrap();
    assert!(!dict.has_user_prefix("ab"), "stale code must be unindexed");
    assert!(dict.has_user_prefix("cd"));
    assert_eq!(dict.user_words_for_code("ab").len(), 0);
    assert_eq!(dict.user_words_for_code("cd").len(), 1);
    assert_eq!(dict.active_restore_id.as_deref(), Some("r1"));
}
