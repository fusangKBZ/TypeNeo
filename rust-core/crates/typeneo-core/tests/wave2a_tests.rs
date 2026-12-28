use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use typeneo_core::binary_format::{TnbakPrefix, TnshdFile};
use typeneo_core::{
    import_dict_to_tnshd, open_tnbak, seal_tnbak, CandidateBatch, CandidateItem,
    DictImportFormat, HandMode, ImeCoreError, ImportCancellationToken, ImportLimits,
    ImportProgressCallback, InputTarget, KdfParams, KeyInput, KeyRange, LayoutId,
    RangeConfidence, RerankBackend, RerankCallback, RerankRequest, RerankScheduler,
    RestoreMode, RollbackQueue, SessionConfig, SlotRange, TouchModel, TouchSceneKey,
    TypeNeoCore, UserDict, Utf16Range, WordSeg, WriteResult, AEAD_ID_AES_256_GCM,
    DEFAULT_ARGON2_M_KIB, DEFAULT_ARGON2_P_COST, DEFAULT_ARGON2_T_COST,
    DEFAULT_DECAY_HALF_LIFE_MS, DEFAULT_LATENCY_GUARD_MS, FLOW_ALL, FLOW_LOCAL_DECODE,
    FLOW_OFFLINE_ASR_HOTWORD, KDF_ID_ARGON2ID, SOURCE_CONTACTS, SOURCE_CORE, SOURCE_EXT,
    SOURCE_USER,
};

fn unique_temp_dir(label: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "typeneo_w2a_{label}_{}_{nanos}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn build_scel_bytes(entries: &[(&[&str], &str, u16)]) -> Vec<u8> {
    const PINYIN_OFF: usize = 0x1540;
    const WORD_OFF: usize = 0x2628;
    let mut buf = vec![0u8; WORD_OFF];
    buf[..8].copy_from_slice(&[0x40, 0x15, 0x00, 0x00, 0x44, 0x43, 0x53, 0x01]);
    buf[PINYIN_OFF..PINYIN_OFF + 4].copy_from_slice(&[0x9D, 0x01, 0x00, 0x00]);

    let mut py_to_idx: BTreeMap<String, u16> = BTreeMap::new();
    let mut py_list: Vec<(u16, String)> = Vec::new();
    for (pys, _, _) in entries {
        for &py in *pys {
            if !py_to_idx.contains_key(py) {
                let idx = py_list.len() as u16;
                py_to_idx.insert(py.to_string(), idx);
                py_list.push((idx, py.to_string()));
            }
        }
    }
    let mut p = PINYIN_OFF + 4;
    for (idx, py) in py_list {
        let utf16: Vec<u8> = py.encode_utf16().flat_map(|u| u.to_le_bytes()).collect();
        buf[p..p + 2].copy_from_slice(&idx.to_le_bytes());
        buf[p + 2..p + 4].copy_from_slice(&(utf16.len() as u16).to_le_bytes());
        buf[p + 4..p + 4 + utf16.len()].copy_from_slice(&utf16);
        p += 4 + utf16.len();
    }

    let mut grouped: BTreeMap<Vec<u16>, Vec<(&str, u16)>> = BTreeMap::new();
    for (pys, word, freq) in entries {
        let idxs: Vec<u16> = pys.iter().map(|&py| py_to_idx[py]).collect();
        grouped.entry(idxs).or_default().push((*word, *freq));
    }

    for (idxs, words) in grouped {
        buf.extend_from_slice(&(words.len() as u16).to_le_bytes());
        buf.extend_from_slice(&((idxs.len() * 2) as u16).to_le_bytes());
        for idx in idxs {
            buf.extend_from_slice(&idx.to_le_bytes());
        }
        for (word, freq) in words {
            let utf16: Vec<u8> = word.encode_utf16().flat_map(|u| u.to_le_bytes()).collect();
            buf.extend_from_slice(&(utf16.len() as u16).to_le_bytes());
            buf.extend_from_slice(&utf16);
            buf.extend_from_slice(&10u16.to_le_bytes());
            buf.extend_from_slice(&freq.to_le_bytes());
            buf.extend_from_slice(&[0u8; 8]);
        }
    }
    buf
}

fn has_tmp_files(dir: &Path) -> bool {
    std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .any(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
}

struct RecordingProgress {
    calls: Arc<AtomicU32>,
    last_parsed: Arc<AtomicU32>,
    cancel_on_call: Option<ImportCancellationToken>,
}

impl ImportProgressCallback for RecordingProgress {
    fn on_progress(&self, parsed_words: u32, _total_hint: u32) {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.last_parsed.store(parsed_words, Ordering::SeqCst);
        if let Some(tok) = &self.cancel_on_call {
            tok.cancel();
        }
    }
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

// ==================== 1. A2-03 Dictionary Importer ====================

#[test]
fn importer_parses_scel_yaml_txt_csv_and_mounts_tnshd1() {
    let dir = unique_temp_dir("importer_formats");
    let core = TypeNeoCore::new(dir.to_string_lossy().into_owned(), "".into(), None).unwrap();

    // 1. Sogou .scel binary
    let scel_src = dir.join("sogou.scel");
    let scel_dst = dir.join("sogou.tnshd1");
    let scel_bytes = build_scel_bytes(&[
        (&["zhang", "wei"], "张伟", 500),
        (&["ni", "hao"], "你好", 300),
    ]);
    std::fs::write(&scel_src, scel_bytes).unwrap();
    let calls = Arc::new(AtomicU32::new(0));
    let last_parsed = Arc::new(AtomicU32::new(0));
    let info_scel = core
        .import_dict(
            "scel-1".into(),
            scel_src.to_string_lossy().into_owned(),
            DictImportFormat::SogouScel,
            scel_dst.to_string_lossy().into_owned(),
            SOURCE_CONTACTS,
            FLOW_ALL, // MUST clamp to FLOW_LOCAL_DECODE
            Some(Box::new(RecordingProgress {
                calls: calls.clone(),
                last_parsed: last_parsed.clone(),
                cancel_on_call: None,
            })),
        )
        .unwrap();
    assert_eq!(info_scel.word_count, 2);
    assert_eq!(info_scel.allowed_flows, FLOW_LOCAL_DECODE);
    assert!(calls.load(Ordering::SeqCst) >= 1);
    assert_eq!(last_parsed.load(Ordering::SeqCst), 2);
    assert!(!has_tmp_files(&dir));

    // Verify decoded TNSHD1 directly and via EngineSession!
    let shd = TnshdFile::decode(&std::fs::read(&scel_dst).unwrap()).unwrap();
    assert!(shd.entries.iter().any(|e| e.word == "张伟" && e.code == "vhww"));
    let s = core
        .open_session(InputTarget::HostEditor, 1, SessionConfig::default())
        .unwrap();
    let mut b = None;
    for (i, ch) in "vhww".chars().enumerate() {
        b = Some(s.push_key(phys(ch, i as u64), None, None).unwrap());
    }
    assert_eq!(b.unwrap().items[0].text, "张伟");

    // 2. Rime .dict.yaml
    let yaml_src = dir.join("rime.dict.yaml");
    let yaml_dst = dir.join("rime.tnshd1");
    std::fs::write(
        &yaml_src,
        "---\nname: test\nversion: \"1\"\nsort: by_weight\n...\n# comment\n量子计算\tliang zi ji suan\t120\n",
    )
    .unwrap();
    let info_yaml = core
        .import_dict(
            "yaml-1".into(),
            yaml_src.to_string_lossy().into_owned(),
            DictImportFormat::RimeYaml,
            yaml_dst.to_string_lossy().into_owned(),
            SOURCE_EXT,
            FLOW_ALL,
            None,
        )
        .unwrap();
    assert_eq!(info_yaml.word_count, 1);
    let yaml_shd = TnshdFile::decode(&std::fs::read(&yaml_dst).unwrap()).unwrap();
    assert_eq!(yaml_shd.entries[0].word, "量子计算");
    assert_eq!(yaml_shd.entries[0].code, "llzijisr");

    // 3. Plain .txt (UTF-16LE with BOM, mixed delimiters including Sogou 'pinyin style)
    let txt_src = dir.join("words.txt");
    let txt_dst = dir.join("words.tnshd1");
    let txt_content = "# header\n深度学习\tshen du xue xi\t200\n'tian'qi 天气 50\n机器学习 ji qi xue xi 100\n";
    let mut utf16_bytes = vec![0xFFu8, 0xFEu8];
    for u in txt_content.encode_utf16() {
        utf16_bytes.extend_from_slice(&u.to_le_bytes());
    }
    std::fs::write(&txt_src, utf16_bytes).unwrap();
    let info_txt = core
        .import_dict(
            "txt-1".into(),
            txt_src.to_string_lossy().into_owned(),
            DictImportFormat::PlainTxt,
            txt_dst.to_string_lossy().into_owned(),
            SOURCE_EXT,
            FLOW_ALL,
            None,
        )
        .unwrap();
    assert_eq!(info_txt.word_count, 3);

    // 4. .csv (reversed pinyin,word header + quoted field)
    let csv_src = dir.join("words.csv");
    let csv_dst = dir.join("csv.tnshd1");
    std::fs::write(
        &csv_src,
        "pinyin,word,freq\n\"zhong guo\",\"中国\",999\n\"bei jing\",\"北京\",888\n",
    )
    .unwrap();
    let info_csv = core
        .import_dict(
            "csv-1".into(),
            csv_src.to_string_lossy().into_owned(),
            DictImportFormat::Csv,
            csv_dst.to_string_lossy().into_owned(),
            SOURCE_EXT,
            FLOW_ALL,
            None,
        )
        .unwrap();
    assert_eq!(info_csv.word_count, 2);
    let csv_shd = TnshdFile::decode(&std::fs::read(&csv_dst).unwrap()).unwrap();
    assert!(csv_shd.entries.iter().any(|e| e.word == "中国" && e.code == "vsgo"));
    assert!(!has_tmp_files(&dir));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn importer_enforces_caps_encoding_safety_and_atomic_cancel() {
    let dir = unique_temp_dir("importer_guards");

    // 1. Invalid UTF-8 rejected safely
    let bad_utf8 = dir.join("bad.txt");
    let bad_dst = dir.join("bad.tnshd1");
    std::fs::write(&bad_utf8, [0xFFu8, 0x00, 0xFE, 0x80]).unwrap();
    let err = import_dict_to_tnshd(
        &bad_utf8,
        DictImportFormat::PlainTxt,
        &bad_dst,
        SOURCE_EXT,
        FLOW_ALL,
        ImportLimits::default(),
        None,
        None,
    );
    assert_eq!(err.unwrap_err(), ImeCoreError::ImportFailed);
    assert!(!bad_dst.exists());

    // 2. Corrupt/truncated .scel rejected safely
    let bad_scel = dir.join("bad.scel");
    std::fs::write(&bad_scel, b"NOT_A_SCEL_FILE").unwrap();
    assert_eq!(
        import_dict_to_tnshd(
            &bad_scel,
            DictImportFormat::SogouScel,
            &bad_dst,
            SOURCE_EXT,
            FLOW_ALL,
            ImportLimits::default(),
            None,
            None,
        )
        .unwrap_err(),
        ImeCoreError::ImportFailed
    );

    // 3. Max file size cap
    let big_src = dir.join("big.txt");
    let mut big = String::new();
    for i in 0..200 {
        big.push_str(&format!("词{i}\tni hao\t1\n"));
    }
    std::fs::write(&big_src, &big).unwrap();
    assert_eq!(
        import_dict_to_tnshd(
            &big_src,
            DictImportFormat::PlainTxt,
            &bad_dst,
            SOURCE_EXT,
            FLOW_ALL,
            ImportLimits {
                max_file_bytes: 128,
                ..ImportLimits::default()
            },
            None,
            None,
        )
        .unwrap_err(),
        ImeCoreError::ImportFailed
    );

    // 4. Max entry expansion cap
    assert_eq!(
        import_dict_to_tnshd(
            &big_src,
            DictImportFormat::PlainTxt,
            &bad_dst,
            SOURCE_EXT,
            FLOW_ALL,
            ImportLimits {
                max_entries: 10,
                ..ImportLimits::default()
            },
            None,
            None,
        )
        .unwrap_err(),
        ImeCoreError::ImportFailed
    );

    // 5. Mid-parse cancellation via AtomicBool leaves zero output / tmp files
    let cancel_dst = dir.join("cancelled.tnshd1");
    let tok = ImportCancellationToken::new();
    let cb = RecordingProgress {
        calls: Arc::new(AtomicU32::new(0)),
        last_parsed: Arc::new(AtomicU32::new(0)),
        cancel_on_call: Some(tok.clone()),
    };
    let cancel_res = import_dict_to_tnshd(
        &big_src,
        DictImportFormat::PlainTxt,
        &cancel_dst,
        SOURCE_EXT,
        FLOW_ALL,
        ImportLimits {
            progress_interval: 1,
            ..ImportLimits::default()
        },
        Some(&tok),
        Some(&cb),
    );
    assert_eq!(cancel_res.unwrap_err(), ImeCoreError::ImportCancelled);
    assert!(!cancel_dst.exists());
    assert!(!has_tmp_files(&dir));

    let _ = std::fs::remove_dir_all(&dir);
}

// ==================== 2. A2-04 Personal Stats, Staging Promotion & G-3 ====================

#[test]
fn user_dict_promotion_threshold_masks_decay_and_snapshot_roundtrip() {
    let mut dict = UserDict::new();

    // 1st commit observation enters staging ONLY
    assert!(!dict.observe_staging_word("新词甲", "xbcx", 101, SOURCE_EXT, FLOW_ALL, 1_000));
    assert_eq!(dict.list_unigrams(0, 10).total_count, 0);
    assert_eq!(dict.list_staging(0, 10).total_count, 1);

    // Duplicate commit_id MUST NOT double-count or promote!
    assert!(!dict.observe_staging_word("新词甲", "xbcx", 101, SOURCE_EXT, FLOW_ALL, 1_500));
    assert_eq!(dict.list_unigrams(0, 10).total_count, 0);
    assert_eq!(dict.list_staging(0, 10).items[0].freq, 1);

    // 2nd DISTINCT commit with SOURCE_CONTACTS MUST promote with OR(source_flags) & AND(allowed_flows)=LOCAL_ONLY
    assert!(dict.observe_staging_word(
        "新词甲",
        "xbcx",
        102,
        SOURCE_CONTACTS,
        FLOW_ALL,
        5_000
    ));
    assert_eq!(dict.list_staging(0, 10).total_count, 0);
    let u = dict.unigrams.get("新词甲").unwrap();
    assert_eq!(u.freq, 2);
    assert_eq!(u.source_flags, SOURCE_EXT | SOURCE_USER | SOURCE_CONTACTS);
    assert_eq!(u.allowed_flows, FLOW_LOCAL_DECODE);

    // Snapshot JSON round-trip preserves everything cleanly
    dict.record_bigram("去见", "新词甲", SOURCE_USER, FLOW_LOCAL_DECODE | FLOW_OFFLINE_ASR_HOTWORD);
    dict.record_penalty("错词");
    let json = dict.to_snapshot_json().unwrap();
    let restored = UserDict::from_snapshot_json(&json).unwrap();
    assert_eq!(restored.unigrams.get("新词甲").unwrap().allowed_flows, FLOW_LOCAL_DECODE);
    assert_eq!(restored.bigrams.get("去见→新词甲").unwrap().freq, 1);
    assert_eq!(restored.penalties.get("错词"), Some(&1));

    // Exponential decay: 1 half-life halves weight; 4 half-lives prunes < 0.25
    let mut decay_dict = UserDict::new();
    for _ in 0..8 {
        decay_dict.record_unigram("常用词", "ihys", SOURCE_CORE, FLOW_ALL);
    }
    decay_dict.apply_exponential_decay(1_000, DEFAULT_DECAY_HALF_LIFE_MS);
    assert!((decay_dict.unigram_weight("常用词") - 8.0).abs() < 1e-9);
    decay_dict.apply_exponential_decay(1_000 + DEFAULT_DECAY_HALF_LIFE_MS, DEFAULT_DECAY_HALF_LIFE_MS);
    assert!((decay_dict.unigram_weight("常用词") - 4.0).abs() < 1e-6);
    assert_eq!(decay_dict.unigrams.get("常用词").unwrap().freq, 4);
    decay_dict.apply_exponential_decay(
        1_000 + 7 * DEFAULT_DECAY_HALF_LIFE_MS,
        DEFAULT_DECAY_HALF_LIFE_MS,
    );
    assert!(decay_dict.unigrams.is_empty());
}

fn make_cand_with_seg(id: u64, text: &str, code: &str, source_flags: u32) -> CandidateItem {
    let utf16_len = text.encode_utf16().count() as u32;
    let slots = (code.len() / 2) as u32;
    CandidateItem {
        candidate_id: id,
        text: text.into(),
        syllable_path: vec![],
        alt_paths: vec![],
        consumed_keys: KeyRange {
            start: 0,
            end: code.len() as u32,
        },
        word_segments: vec![WordSeg {
            seg_idx: 0,
            slot_range: SlotRange { start: 0, end: slots },
            cand_utf16_range: Utf16Range {
                start: 0,
                end: utf16_len,
            },
            host_utf16_range: Some(Utf16Range {
                start: 0,
                end: utf16_len,
            }),
            text: text.into(),
            code: code.into(),
            source_flags,
            allowed_flows: FLOW_ALL,
        }],
        is_full_coverage: true,
        is_en_whitelist: false,
        source_flags,
        allowed_flows: FLOW_ALL,
        score: -1.0,
    }
}

#[test]
fn rollback_queue_handles_per_commit_timers_dedup_bigram_revoke_and_g3() {
    let mut q = RollbackQueue::new();
    let mut dict = UserDict::new();
    let mut touch = TouchModel::new();

    // Commit 1: "小河" [0, 2) at t=1000, prev="去见"
    let mut c1 = make_cand_with_seg(1, "小河", "xnhe", SOURCE_CORE);
    c1.word_segments[0].host_utf16_range = Some(Utf16Range { start: 0, end: 2 });
    q.insert_pending(1, 1, 1, c1, Some("去见".into()));
    let r1 = q.get_mut(1).unwrap();
    r1.final_result = Some(WriteResult::Committed);
    r1.range_confidence = RangeConfidence::Verified;
    r1.committed_ts_ms = 1_000;
    q.push_committed(1);

    // Commit 2: "天气" [2, 4) at t=2000
    let mut c2 = make_cand_with_seg(2, "天气", "tmqi", SOURCE_CORE);
    c2.word_segments[0].host_utf16_range = Some(Utf16Range { start: 2, end: 4 });
    q.insert_pending(2, 2, 2, c2, Some("小河".into()));
    let r2 = q.get_mut(2).unwrap();
    r2.final_result = Some(WriteResult::Committed);
    r2.range_confidence = RangeConfidence::Verified;
    r2.committed_ts_ms = 2_000;
    q.push_committed(2);

    // Pre-seed bigram "小河→天气" to verify revocation on rollback
    dict.seed_bigram("小河", "天气", 1);

    // At t=4000: commit 1 matures (4000-1000>=3000), commit 2 does NOT (4000-2000<3000)
    q.flush_matured(&mut dict, true, 4_000, false);
    assert_eq!(dict.unigrams.get("小河").unwrap().freq, 1);
    assert!(!dict.unigrams.contains_key("天气"));

    // Duplicate contiguous rollback on commit 2 MUST deduplicate penalty & bigram revoke
    let (out1, prev1) = q.on_backspace_progress(Utf16Range { start: 2, end: 4 }, true, 4_500, &mut dict, &mut touch);
    assert_eq!(out1.rolled_back_words, 1);
    assert!(out1.penalized_any);
    assert_eq!(prev1, Some(Some("小河".to_string())));
    assert_eq!(dict.penalties.get("天气"), Some(&1));
    assert!(!dict.bigrams.contains_key("小河→天气"));

    let (out2, _) = q.on_backspace_progress(Utf16Range { start: 2, end: 4 }, true, 4_600, &mut dict, &mut touch);
    assert_eq!(out2.rolled_back_words, 0);
    assert!(!out2.penalized_any);
    assert_eq!(dict.penalties.get("天气"), Some(&1)); // NOT double-penalized!

    // G-3: Non-tail backspace ("小河，") on a pure USER word aborts penalty AND cancels staging promotion + touch EMA
    let scene = TouchSceneKey {
        layout_id: LayoutId::Standard14,
        hand_mode: HandMode::Standard,
        keyboard_width_px: 1080,
    };
    let mut c3 = make_cand_with_seg(3, "新词", "xbci", SOURCE_USER);
    c3.word_segments[0].host_utf16_range = Some(Utf16Range { start: 4, end: 6 });
    q.insert_pending(3, 3, 3, c3, Some("小河".into()));
    let r3 = q.get_mut(3).unwrap();
    r3.final_result = Some(WriteResult::Committed);
    r3.range_confidence = RangeConfidence::Verified;
    r3.committed_ts_ms = 5_000;
    q.push_committed(3);
    touch.stage_commit_touches(
        3,
        scene,
        5_000,
        vec![typeneo_core::StagedTouchSample {
            seg_idx: 0,
            key_id: "DF".into(),
            ch: 'd',
            norm_x: 0.3,
            norm_y: 0.5,
            eligible: true,
        }],
    );

    // Non-contiguous suffix deletion overlaps "新词" [4,6)
    let (out_g3, _) = q.on_backspace_progress(Utf16Range { start: 5, end: 6 }, false, 5_500, &mut dict, &mut touch);
    assert!(!out_g3.penalized_any);
    assert_eq!(out_g3.rolled_back_words, 0);
    assert_eq!(out_g3.cancelled_positive_words, 1);

    // Even after 3s window matures: NOT in staging, NOT in unigrams, NOT in touch EMA!
    q.flush_matured(&mut dict, true, 9_000, false);
    touch.flush_matured(9_000, true);
    assert_eq!(dict.list_staging(0, 10).total_count, 0);
    assert!(!dict.unigrams.contains_key("新词"));
    assert_eq!(dict.penalties.get("新词"), None);
    assert_eq!(touch.calibrated_sample_count(scene), 0);
}

// ==================== 3. A2-05a Real TNBAK1 Crypto & Two-Phase Restore ====================

#[test]
fn tnbak_spec_default_argon2id_aes_gcm_roundtrip_and_tamper_rejection() {
    let db_json = r#"{"schema_version":1,"rust_gen":3,"unigrams":[],"bigrams":[],"staging":[],"penalties":{}}"#;
    let phrases = r#"[{"id":"p1","text":"您好"}]"#;
    let touch = r#"{"schema_version":1,"buckets":[]}"#;

    // 1. Verify exact spec-default Argon2id(65536 KiB, t=3, p=1) + AES-256-GCM
    let sealed = seal_tnbak(
        "strong-passphrase-123",
        db_json,
        phrases,
        Some(touch),
        1_700_000_000_000,
        KdfParams::default(),
    )
    .unwrap();
    let (prefix, aad_bytes, body) = TnbakPrefix::parse_and_verify_aad(&sealed).unwrap();
    assert_eq!(prefix.format_version, 1);
    assert_eq!(prefix.kdf_id, KDF_ID_ARGON2ID);
    assert_eq!(prefix.aead_id, AEAD_ID_AES_256_GCM);
    assert_eq!(prefix.argon2_m_kib, DEFAULT_ARGON2_M_KIB);
    assert_eq!(prefix.argon2_t_cost, DEFAULT_ARGON2_T_COST);
    assert_eq!(prefix.argon2_p_cost, DEFAULT_ARGON2_P_COST);
    assert_ne!(prefix.salt, [0u8; 16]);
    assert_ne!(prefix.nonce, [0u8; 12]);
    assert!(body.len() > 16);

    // Decrypt succeeds with correct passphrase
    let opened = open_tnbak(&sealed, "strong-passphrase-123").unwrap();
    assert_eq!(opened.rust_personal_db_json, db_json);
    assert_eq!(opened.phrases_json, phrases);
    assert!(opened.includes_touch_calib);
    assert_eq!(opened.touch_calib_json.as_deref(), Some(touch));

    // Wrong passphrase MUST fail with BackupCryptoFailed (100% rejection)
    assert_eq!(
        open_tnbak(&sealed, "wrong-passphrase").unwrap_err(),
        ImeCoreError::BackupCryptoFailed
    );

    // Tampering AAD JSON byte (valid JSON flip inside created_epoch_ms!) MUST fail AEAD
    let mut tampered_valid_json = sealed.clone();
    if let Some(pos) = aad_bytes.windows(10).position(|w| w == b"1700000000") {
        tampered_valid_json[pos + 9] = b'1';
    }
    assert_eq!(
        open_tnbak(&tampered_valid_json, "strong-passphrase-123").unwrap_err(),
        ImeCoreError::BackupCryptoFailed
    );

    // Tampering ciphertext / GCM tag MUST fail with BackupCryptoFailed
    let mut tampered_ct = sealed.clone();
    let last = tampered_ct.len() - 1;
    tampered_ct[last] ^= 0xFF;
    assert_eq!(
        open_tnbak(&tampered_ct, "strong-passphrase-123").unwrap_err(),
        ImeCoreError::BackupCryptoFailed
    );

    // Tampering salt/nonce with fast KDF for speed
    let fast_sealed = seal_tnbak(
        "pw",
        db_json,
        phrases,
        None,
        1_700_000_000_000,
        KdfParams {
            m_kib: 1024,
            t_cost: 1,
            p_cost: 1,
        },
    )
    .unwrap();
    let mut tampered_salt = fast_sealed.clone();
    tampered_salt[0x16] ^= 0x01;
    assert_eq!(
        open_tnbak(&tampered_salt, "pw").unwrap_err(),
        ImeCoreError::BackupCryptoFailed
    );
    let mut tampered_nonce = fast_sealed.clone();
    tampered_nonce[0x26] ^= 0x01;
    assert_eq!(
        open_tnbak(&tampered_nonce, "pw").unwrap_err(),
        ImeCoreError::BackupCryptoFailed
    );
}

#[test]
fn core_tnbak_export_restore_merge_overwrite_and_staging_cleanup() {
    let dir1 = unique_temp_dir("bak_src");
    let dir2 = unique_temp_dir("bak_dst");
    let bak_path = dir1.join("personal.tnbak");

    let fast_kdf = KdfParams {
        m_kib: 1024,
        t_cost: 1,
        p_cost: 1,
    };
    let core_src = TypeNeoCore::new(dir1.to_string_lossy().into_owned(), "".into(), None).unwrap();
    core_src.set_backup_kdf_params(fast_kdf).unwrap();
    core_src.add_manual_user_word("备份词".into(), Some("bwff".into()));
    core_src.add_manual_user_bigram("去见".into(), "备份词".into(), 3);

    // Generate calibrated touch sample so TLV 0x03 is included
    let cfg = SessionConfig::default();
    let scene = TouchSceneKey {
        layout_id: cfg.layout_id,
        hand_mode: cfg.hand_mode,
        keyboard_width_px: cfg.keyboard_width_px,
    };
    let s = core_src.open_session(InputTarget::HostEditor, 1, cfg).unwrap();
    let seq = [
        ("BN", 0.82), ("UI", 0.82), ("ZX", 0.18), ("DF", 0.18), ("DF", 0.32),
        ("AS", 0.18), ("UI", 0.18), ("DF", 0.82), ("M", 0.50), ("ER", 0.18),
    ];
    let mut last = None;
    for (i, (k, x)) in seq.iter().enumerate() {
        last = Some(s.push_key(soft(k, *x, i as u64), None, None).unwrap());
    }
    let b = last.unwrap();
    let p = s.prepare_commit(b.input_rev, b.batch_id, b.items[0].candidate_id).unwrap();
    s.finish_commit(p.commit_id, WriteResult::Committed, Some(Utf16Range { start: 0, end: 5 }), RangeConfidence::Verified, 1_000).unwrap();
    s.flush_matured_learning(4_500);
    assert!(core_src.calibrated_touch_sample_count(scene) > 0);

    // Export using snapshot handle; verify released snapshot rejected
    let snap = core_src.acquire_export_snapshot().unwrap();
    core_src
        .export_tnbak_from_snapshot(
            snap.clone(),
            "my-secret".into(),
            r#"[{"phrase":"hello"}]"#.into(),
            bak_path.to_string_lossy().into_owned(),
        )
        .unwrap();
    snap.release();
    assert_eq!(
        core_src
            .export_tnbak_from_snapshot(
                snap,
                "my-secret".into(),
                "[]".into(),
                bak_path.to_string_lossy().into_owned(),
            )
            .unwrap_err(),
        ImeCoreError::BackupCryptoFailed
    );

    // Restore into dst core: wrong passphrase rejected cleanly
    let core_dst = TypeNeoCore::new(dir2.to_string_lossy().into_owned(), "".into(), None).unwrap();
    core_dst.add_manual_user_word("本地词".into(), Some("bfdi".into()));
    assert_eq!(
        core_dst
            .prepare_restore_tnbak(
                "r-bad".into(),
                bak_path.to_string_lossy().into_owned(),
                "wrong".into(),
                RestoreMode::Merge,
                true,
            )
            .unwrap_err(),
        ImeCoreError::BackupCryptoFailed
    );

    // Stage & discard removes disk staging file without touching live dict
    let staged_discard = core_dst
        .prepare_restore_tnbak(
            "r-discard".into(),
            bak_path.to_string_lossy().into_owned(),
            "my-secret".into(),
            RestoreMode::Overwrite,
            true,
        )
        .unwrap();
    let discard_file = dir2.join("restore_staging").join("r-discard.json");
    assert!(discard_file.exists());
    core_dst.discard_restore_staging(staged_discard.restore_id);
    assert!(!discard_file.exists());
    assert_eq!(core_dst.list_user_unigrams(0, 10).total_count, 1);

    // Merge restore keeps 本地词 AND adds 备份词 + touch calib
    let staged_merge = core_dst
        .prepare_restore_tnbak(
            "r-merge".into(),
            bak_path.to_string_lossy().into_owned(),
            "my-secret".into(),
            RestoreMode::Merge,
            true,
        )
        .unwrap();
    assert_eq!(staged_merge.pending_phrases_json, r#"[{"phrase":"hello"}]"#);
    // Wrong rust_gen rejected
    assert_eq!(
        core_dst
            .activate_restore_generation("r-merge".into(), staged_merge.rust_gen + 99)
            .unwrap_err(),
        ImeCoreError::RestoreStageFailed
    );

    let staged_merge2 = core_dst
        .prepare_restore_tnbak(
            "r-merge-2".into(),
            bak_path.to_string_lossy().into_owned(),
            "my-secret".into(),
            RestoreMode::Merge,
            true,
        )
        .unwrap();
    core_dst
        .activate_restore_generation(staged_merge2.restore_id, staged_merge2.rust_gen)
        .unwrap();
    assert!(!dir2.join("restore_staging").join("r-merge-2.json").exists());
    let uni_keys: Vec<String> = core_dst
        .list_user_unigrams(0, 10)
        .items
        .into_iter()
        .map(|i| i.key)
        .collect();
    assert!(uni_keys.contains(&"本地词".to_string()));
    assert!(uni_keys.contains(&"备份词".to_string()));
    assert!(core_dst.calibrated_touch_sample_count(scene) > 0);

    // Overwrite restore (without touch calib) drops 本地词 & keeps existing touch calib untouched
    let staged_ow = core_dst
        .prepare_restore_tnbak(
            "r-ow".into(),
            bak_path.to_string_lossy().into_owned(),
            "my-secret".into(),
            RestoreMode::Overwrite,
            false,
        )
        .unwrap();
    core_dst
        .activate_restore_generation(staged_ow.restore_id, staged_ow.rust_gen)
        .unwrap();
    let uni_after: Vec<String> = core_dst
        .list_user_unigrams(0, 10)
        .items
        .into_iter()
        .map(|i| i.key)
        .collect();
    assert!(!uni_after.contains(&"本地词".to_string()));
    assert!(uni_after.contains(&"备份词".to_string()));

    let _ = std::fs::remove_dir_all(&dir1);
    let _ = std::fs::remove_dir_all(&dir2);
}

// ==================== 4. A2-05b Async Neural Reranker ====================

struct SlowBackend {
    sleep_ms: u64,
    cache_released: Arc<AtomicBool>,
}

impl RerankBackend for SlowBackend {
    fn score_candidates(&self, pool: &[CandidateItem], _prev_word: Option<&str>) -> HashMap<u64, f64> {
        std::thread::sleep(Duration::from_millis(self.sleep_ms));
        pool.iter().map(|c| (c.candidate_id, -0.5)).collect()
    }

    fn release_cache(&self) {
        self.cache_released.store(true, Ordering::SeqCst);
    }
}

struct CallbackRecorder {
    received: Arc<Mutex<Vec<CandidateBatch>>>,
}

impl RerankCallback for CallbackRecorder {
    fn on_rerank_batch(&self, batch: CandidateBatch) {
        self.received.lock().unwrap().push(batch);
    }
}

fn make_batch(target: InputTarget, rev: u64, count: usize) -> CandidateBatch {
    let items: Vec<CandidateItem> = (1..=count as u64)
        .map(|i| CandidateItem {
            candidate_id: i,
            text: format!("候选{i}"),
            syllable_path: vec!["aa".into()],
            alt_paths: vec![],
            consumed_keys: KeyRange { start: 0, end: 4 },
            word_segments: vec![],
            is_full_coverage: true,
            is_en_whitelist: false,
            source_flags: SOURCE_CORE,
            allowed_flows: FLOW_ALL,
            score: -(i as f32),
        })
        .collect();
    CandidateBatch {
        target,
        session_id: 1,
        input_rev: rev,
        batch_id: rev,
        is_reranked: false,
        default_candidate_id: Some(1),
        items,
        active_display_path: vec![],
        has_odd_tail_key: false,
        odd_tail_display: None,
    }
}

#[test]
fn rerank_scheduler_last_wins_top8_isolation_and_50ms_latency_guard() {
    let mut sched = RerankScheduler::new();

    // Disabled/unloaded fallback returns None cleanly
    sched.submit(RerankRequest {
        target: InputTarget::HostEditor,
        session_id: 1,
        input_rev: 1,
        prev_word: None,
        first_pass_batch: make_batch(InputTarget::HostEditor, 1, 10),
        first_pass_breakdowns: Default::default(),
    });
    assert!(sched.execute_next(InputTarget::HostEditor, 99, None).is_none());

    // Load manifest JSON
    let dir = unique_temp_dir("rerank_manifest");
    let manifest_path = dir.join("rerank_manifest.json");
    std::fs::write(
        &manifest_path,
        serde_json::json!({
            "schema_version": 1,
            "model_id": "test_rerank_v1",
            "gamma_neural": 1.0,
            "max_pool_size": 8,
            "latency_guard_ms": DEFAULT_LATENCY_GUARD_MS,
            "candidate_biases": {
                "候选8": 20.0,
                "候选9": 999.0
            }
        })
        .to_string(),
    )
    .unwrap();
    sched.load_from_manifest_path(&manifest_path).unwrap();

    // Single-target Last-Wins: rev 1 & 2 overwritten by rev 3; AskPanel stays independent!
    sched.submit(RerankRequest {
        target: InputTarget::HostEditor,
        session_id: 1,
        input_rev: 1,
        prev_word: None,
        first_pass_batch: make_batch(InputTarget::HostEditor, 1, 10),
        first_pass_breakdowns: Default::default(),
    });
    sched.submit(RerankRequest {
        target: InputTarget::HostEditor,
        session_id: 1,
        input_rev: 2,
        prev_word: None,
        first_pass_batch: make_batch(InputTarget::HostEditor, 2, 10),
        first_pass_breakdowns: Default::default(),
    });
    sched.submit(RerankRequest {
        target: InputTarget::HostEditor,
        session_id: 1,
        input_rev: 3,
        prev_word: None,
        first_pass_batch: make_batch(InputTarget::HostEditor, 3, 10),
        first_pass_breakdowns: Default::default(),
    });
    sched.submit(RerankRequest {
        target: InputTarget::AskPanel,
        session_id: 2,
        input_rev: 7,
        prev_word: None,
        first_pass_batch: make_batch(InputTarget::AskPanel, 7, 10),
        first_pass_breakdowns: Default::default(),
    });
    assert_eq!(sched.pending_input_rev(InputTarget::HostEditor), Some(3));
    assert_eq!(sched.pending_input_rev(InputTarget::AskPanel), Some(7));

    let received = Arc::new(Mutex::new(Vec::new()));
    let cb = CallbackRecorder {
        received: received.clone(),
    };
    let out = sched.execute_next(InputTarget::HostEditor, 100, Some(&cb)).unwrap();
    assert_eq!(out.input_rev, 3);
    assert!(out.is_reranked);
    assert_eq!(out.items[0].text, "候选8");
    // Rank 9 MUST stay untouched despite +999.0 bias in manifest!
    assert_eq!(out.items[8].text, "候选9");
    assert_eq!(out.items[8].score, -9.0);
    assert_eq!(received.lock().unwrap().len(), 1);
    assert_eq!(sched.pending_input_rev(InputTarget::HostEditor), None);
    assert_eq!(sched.pending_input_rev(InputTarget::AskPanel), Some(7));

    // > 50 ms latency guard auto-pauses rerank & releases cache
    let released = Arc::new(AtomicBool::new(false));
    sched.load_backend(
        Arc::new(SlowBackend {
            sleep_ms: 65,
            cache_released: released.clone(),
        }),
        1.0,
        50.0,
    );
    sched.submit(RerankRequest {
        target: InputTarget::HostEditor,
        session_id: 1,
        input_rev: 4,
        prev_word: None,
        first_pass_batch: make_batch(InputTarget::HostEditor, 4, 10),
        first_pass_breakdowns: Default::default(),
    });
    assert!(sched.execute_next(InputTarget::HostEditor, 101, None).is_none());
    assert!(sched.is_paused_for_latency());
    assert!(released.load(Ordering::SeqCst));

    // Subsequent submissions are skipped while paused
    sched.submit(RerankRequest {
        target: InputTarget::HostEditor,
        session_id: 1,
        input_rev: 5,
        prev_word: None,
        first_pass_batch: make_batch(InputTarget::HostEditor, 5, 10),
        first_pass_breakdowns: Default::default(),
    });
    assert_eq!(sched.pending_count(), 0);

    // Memory pressure level 2 unloads backend completely
    let released2 = Arc::new(AtomicBool::new(false));
    sched.load_backend(
        Arc::new(SlowBackend {
            sleep_ms: 1,
            cache_released: released2.clone(),
        }),
        1.0,
        50.0,
    );
    sched.on_memory_pressure(2);
    assert!(!sched.is_loaded());
    assert!(released2.load(Ordering::SeqCst));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn core_rerank_manifest_load_fallback_and_memory_pressure() {
    let dir = unique_temp_dir("core_rerank");
    let core = TypeNeoCore::new(dir.to_string_lossy().into_owned(), "".into(), None).unwrap();

    // Missing manifest fails cleanly without breaking first-pass decode
    assert_eq!(
        core.load_rerank_model(dir.join("missing.json").to_string_lossy().into_owned()),
        Err(ImeCoreError::ShardLoadFailed)
    );
    assert!(!core.is_rerank_loaded());

    // Valid manifest loads and runs via EngineSession
    let manifest_path = dir.join("rerank.json");
    std::fs::write(
        &manifest_path,
        serde_json::json!({
            "schema_version": 1,
            "model_id": "core_rerank_test",
            "gamma_neural": 1.0,
            "max_pool_size": 8,
            "latency_guard_ms": 50.0,
            "candidate_biases": {
                "小鹤": 5.0
            }
        })
        .to_string(),
    )
    .unwrap();
    core.load_rerank_model(manifest_path.to_string_lossy().into_owned())
        .unwrap();
    assert!(core.is_rerank_loaded());

    let cfg = SessionConfig {
        allow_neural_rerank: true,
        ..SessionConfig::default()
    };
    let s = core.open_session(InputTarget::HostEditor, 1, cfg).unwrap();
    for (i, ch) in "xnhe".chars().enumerate() {
        s.push_key(phys(ch, i as u64), None, None).unwrap();
    }
    let reranked = s.run_pending_rerank().unwrap();
    assert!(reranked.is_reranked);
    assert_eq!(reranked.items[0].text, "小鹤");

    // Memory pressure level 2 unloads and falls back to pure first-pass
    core.on_memory_pressure(2);
    assert!(!core.is_rerank_loaded());
    let first = s.redecode(None, None).unwrap();
    assert_eq!(first.items[0].text, "小河");
    assert!(s.run_pending_rerank().is_none());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn async_rerank_worker_delivers_callback_and_drops_stale_revs() {
    use std::sync::mpsc;
    use std::time::Duration;

    struct SlowBiasBackend {
        bias_word: &'static str,
        bias_ln: f64,
        delay_ms: u64,
    }
    impl RerankBackend for SlowBiasBackend {
        fn score_candidates(
            &self,
            pool: &[CandidateItem],
            _prev_word: Option<&str>,
        ) -> HashMap<u64, f64> {
            std::thread::sleep(Duration::from_millis(self.delay_ms));
            let mut out = HashMap::new();
            for c in pool {
                if c.text == self.bias_word {
                    out.insert(c.candidate_id, self.bias_ln);
                }
            }
            out
        }
    }

    struct ChannelCallback {
        tx: mpsc::Sender<CandidateBatch>,
    }
    impl RerankCallback for ChannelCallback {
        fn on_rerank_batch(&self, batch: CandidateBatch) {
            let _ = self.tx.send(batch);
        }
    }

    let dir = unique_temp_dir("async_rerank_worker");
    let core = TypeNeoCore::new(dir.to_string_lossy().into_owned(), String::new(), None).unwrap();
    core.set_rerank_backend(
        Arc::new(SlowBiasBackend {
            bias_word: "小鹤",
            bias_ln: 5.0,
            delay_ms: 15,
        }),
        1.0,
        500.0,
    );

    let (tx, rx) = mpsc::channel();
    let cfg = SessionConfig {
        allow_neural_rerank: true,
        ..SessionConfig::default()
    };
    let s = core.open_session(InputTarget::HostEditor, 42, cfg).unwrap();
    s.set_rerank_callback(Some(Box::new(ChannelCallback { tx })));

    let mut latest_rev = 0u64;
    for (i, ch) in "xnhe".chars().enumerate() {
        let b = s.push_key(phys(ch, i as u64), None, None).unwrap();
        latest_rev = b.input_rev;
    }

    // Receive reranked batches without calling run_pending_rerank()
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    let mut got_latest = None;
    while std::time::Instant::now() < deadline {
        if let Ok(b) = rx.recv_timeout(Duration::from_millis(200)) {
            assert!(b.is_reranked);
            assert_eq!(b.session_id, 42);
            if b.input_rev == latest_rev {
                got_latest = Some(b);
                break;
            }
        }
    }
    let final_batch = got_latest.expect("expected async rerank callback for latest input_rev");
    assert_eq!(final_batch.items[0].text, "小鹤");
    assert!(final_batch.is_reranked);

    // Ensure no older rev ever arrives after latest
    while let Ok(extra) = rx.recv_timeout(Duration::from_millis(40)) {
        assert!(extra.input_rev >= latest_rev, "stale rev delivered after latest");
    }

    let _ = std::fs::remove_dir_all(&dir);
}
