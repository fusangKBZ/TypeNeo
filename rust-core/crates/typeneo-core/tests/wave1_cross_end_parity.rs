use std::path::PathBuf;
use typeneo_core::{
    InputTarget, KeyInput, LayoutId, SessionConfig, TypeNeoCore, FLOW_LOCAL_DECODE,
    SOURCE_CORE, SOURCE_EXT, SOURCE_USER,
};

fn manifest_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../test-fixtures/golden_sample/prebuilt_wave1")
}

fn default_cfg() -> SessionConfig {
    SessionConfig {
        layout_id: LayoutId::Standard14,
        hand_mode: typeneo_core::HandMode::Standard,
        keyboard_width_px: 1080,
        readable_source_mask: SOURCE_CORE | SOURCE_EXT | SOURCE_USER,
        allow_learn: true,
        allow_personal_rank: true,
        allow_touch_calib: false,
        allow_neural_rerank: false,
        allow_en_whitelist: true,
    }
}

fn push_physical(session: &typeneo_core::EngineSession, s: &str, prev_word: Option<&str>) -> typeneo_core::CandidateBatch {
    let mut last = None;
    for (i, ch) in s.chars().enumerate() {
        last = Some(
            session
                .push_key(
                    KeyInput::PhysicalKey {
                        ch: ch.to_string(),
                        monotonic_ts_ms: (i as u64) * 50,
                    },
                    None,
                    prev_word.map(|w| w.to_string()),
                )
                .expect("push_key failed"),
        );
    }
    last.expect("non-empty input")
}

#[test]
fn loads_a1_colab_golden_bundle_and_matches_scores() {
    let bundle_dir = manifest_dir();
    let manifest_path = bundle_dir.join("asset_manifest.json");
    let expected_path = bundle_dir.join("golden_expected_scores.json");
    assert!(manifest_path.is_file(), "missing {}", manifest_path.display());

    let core = TypeNeoCore::new(
        "".into(),
        manifest_path.to_string_lossy().into_owned(),
        None,
    )
    .expect("TypeNeoCore failed to load a1-colab golden bundle");
    assert!(core.is_using_disk_assets(), "expected disk assets to be loaded");

    let expected_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&expected_path).unwrap()).unwrap();
    let cases = &expected_json["cases"];

    // 1. RK-01 soft key decode
    let s1 = core.open_session(InputTarget::HostEditor, 1, default_cfg()).unwrap();
    let rk01_keys = [
        ("BN", 0.82_f32), ("UI", 0.82), ("ZX", 0.18), ("DF", 0.18), ("DF", 0.32),
        ("AS", 0.18), ("UI", 0.18), ("DF", 0.82), ("M", 0.50), ("ER", 0.18),
    ];
    let mut b1 = None;
    for (i, (k, x)) in rk01_keys.iter().enumerate() {
        b1 = Some(
            s1.push_key(
                KeyInput::SoftKeyTouch {
                    key_id: k.to_string(),
                    norm_x: *x,
                    norm_y: 0.5,
                    monotonic_ts_ms: (i as u64) * 50,
                },
                None,
                None,
            )
            .unwrap(),
        );
    }
    let b1 = b1.unwrap();
    let top1 = &b1.items[0];
    assert_eq!(top1.text, "你在打什么");
    let bd1 = s1.candidate_score_breakdown(b1.batch_id, top1.candidate_id).unwrap();
    let py_rk01_ng = cases["RK-01_nizddaufme_standard"]["ngram_ln"].as_f64().unwrap();
    let py_rk01_touch = cases["RK-01_nizddaufme_standard"]["touch_ln"].as_f64().unwrap();
    let py_rk01_tot = cases["RK-01_nizddaufme_standard"]["total_score"].as_f64().unwrap();
    println!(
        "RK-01 | Rust ngram={:.6} touch={:.6} total_score={:.6} | Py ngram={:.6} touch={:.6} total_score={:.6} | d_ng={:.2e} d_touch={:.2e}",
        bd1.ngram_ln, bd1.touch_ln, bd1.total_score, py_rk01_ng, py_rk01_touch, py_rk01_tot,
        (bd1.ngram_ln as f64 - py_rk01_ng).abs(),
        (bd1.touch_ln as f64 - py_rk01_touch).abs()
    );
    assert!(
        (bd1.ngram_ln as f64 - py_rk01_ng).abs() < 1e-5,
        "RK-01 ngram mismatch: rust={} py={}",
        bd1.ngram_ln,
        py_rk01_ng
    );

    // 2. RK-02 exact physical key decode
    let s2 = core.open_session(InputTarget::HostEditor, 2, default_cfg()).unwrap();
    let b2 = push_physical(&s2, "rfgsving", None);
    assert_eq!(b2.items[0].text, "人工智能");
    let bd2 = s2.candidate_score_breakdown(b2.batch_id, b2.items[0].candidate_id).unwrap();
    let py_rk02_tot = cases["RK-02_errata_and_physical_exact"]["total_score"].as_f64().unwrap();
    println!(
        "RK-02 | Rust total_score={:.6} | Py total_score={:.6} | diff={:.2e}",
        bd2.total_score,
        py_rk02_tot,
        (bd2.total_score as f64 - py_rk02_tot).abs()
    );
    assert!((bd2.total_score as f64 - py_rk02_tot).abs() < 1e-5);

    // 3. RK-03 long sentence (with learned user word + bigram)
    // Note: add_manual_user_word inserts freq=1 (idempotent); verify exact formula match against Rust & Python weights.
    let _ = core.add_manual_user_word("陈明轩".into(), Some("ifmkxr".into()));
    core.add_manual_user_bigram("去见".into(), "陈明轩".into(), 4);
    let w = core.scoring_weights();
    let expected_ub_f1 = (3.0 * (w.user_unigram_scale_a * (2.0_f64).ln()).min(w.user_unigram_per_syl_cap_u_max))
        + w.user_long_word_bonus_ge3
        + (w.user_bigram_scale_b * (5.0_f64).ln()).min(w.user_bigram_sentence_cap_b_max);
    let s3 = core.open_session(InputTarget::HostEditor, 3, default_cfg()).unwrap();
    let b3 = push_physical(&s3, "wojbtmxxwuqujmifmkxrtcly", None);
    assert_eq!(b3.items[0].text, "我今天下午去见陈明轩讨论");
    let bd3 = s3.candidate_score_breakdown(b3.batch_id, b3.items[0].candidate_id).unwrap();
    let py_rk03_ng = cases["RK-03_no_long_sentence_dilution"]["ngram_ln"].as_f64().unwrap();
    println!(
        "RK-03 | Rust ng={:.6} ub={:.6} (exp_f1={:.6}) | Py ng={:.6} | d_ng={:.2e}",
        bd3.ngram_ln, bd3.user_bonus_ln, expected_ub_f1, py_rk03_ng, (bd3.ngram_ln - py_rk03_ng).abs()
    );
    assert!((bd3.ngram_ln - py_rk03_ng).abs() < 1e-5, "RK-03 ngram mismatch");
    assert!((bd3.user_bonus_ln - expected_ub_f1).abs() < 1e-5, "RK-03 user_bonus mismatch");

    // 4. RK-03b cross-commit prev_word
    let s3b = core.open_session(InputTarget::HostEditor, 4, default_cfg()).unwrap();
    let b3b = push_physical(&s3b, "ifmkxr", Some("去见"));
    assert_eq!(b3b.items[0].text, "陈明轩");
    let bd3b = s3b.candidate_score_breakdown(b3b.batch_id, b3b.items[0].candidate_id).unwrap();
    let py_rk03b_ng = cases["RK-03b_cross_commit_prev_word"]["ngram_ln"].as_f64().unwrap();
    println!(
        "RK-03b | Rust ng={:.6} ub={:.6} | Py ng={:.6} | d_ng={:.2e}",
        bd3b.ngram_ln, bd3b.user_bonus_ln, py_rk03b_ng, (bd3b.ngram_ln - py_rk03b_ng).abs()
    );
    assert!((bd3b.ngram_ln - py_rk03b_ng).abs() < 1e-5, "RK-03b ngram mismatch");
    assert!((bd3b.user_bonus_ln - expected_ub_f1).abs() < 1e-5, "RK-03b user_bonus mismatch");

    // 4b. IX-03 & IX-04 word ngram parity
    for (label, code, word, py_key_case, py_word_key) in [
        ("IX-03", "xn", "小", "IX-03_odd_tail_guard", "小"),
        ("IX-04a", "xnhe", "小河", "IX-04_G3_rollback_words", "小河"),
        ("IX-04b", "tmqi", "天气", "IX-04_G3_rollback_words", "天气"),
    ] {
        let sx = core.open_session(InputTarget::HostEditor, 10, default_cfg()).unwrap();
        let bx = push_physical(&sx, code, None);
        let item = bx.items.iter().find(|it| it.text == word).expect("word missing");
        let bdx = sx.candidate_score_breakdown(bx.batch_id, item.candidate_id).unwrap();
        let py_ng = cases[py_key_case]["words"][py_word_key]["ngram_ln_from_bos"].as_f64().unwrap();
        println!("{} ({}) | Rust ng={:.6} | Py ng={:.6} | d_ng={:.2e}", label, word, bdx.ngram_ln, py_ng, (bdx.ngram_ln - py_ng).abs());
        assert!((bdx.ngram_ln - py_ng).abs() < 1e-5, "{} ngram mismatch", label);
    }

    // 5. RK-04 English whitelist from real 4097-entry TNENW1
    let s4 = core.open_session(InputTarget::HostEditor, 5, default_cfg()).unwrap();
    let b4 = push_physical(&s4, "pdf", None);
    let pdf_item = b4.items.iter().find(|it| it.text == "pdf").expect("pdf missing from TNENW1");
    assert!(pdf_item.is_en_whitelist);
    assert_eq!((pdf_item.consumed_keys.start, pdf_item.consumed_keys.end), (0, 3));
    assert_eq!(b4.default_candidate_id, None, "odd 3-key zh has no full default");
    let _ = FLOW_LOCAL_DECODE;
}

#[test]
fn real_core_assets_soft_key_op_jk_pins_ok_at_slot2_and_locked_zero_match_keeps_display_path() {
    let manifest_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../app/src/main/assets/core_assets/asset_manifest.json");
    assert!(manifest_path.is_file(), "missing {}", manifest_path.display());

    let core = TypeNeoCore::new(
        "".into(),
        manifest_path.to_string_lossy().into_owned(),
        None,
    )
    .expect("TypeNeoCore failed to load real app core_assets manifest");
    assert!(core.is_using_disk_assets());

    // 1. Item 2: SoftKeyTouch OP + JK must pin "ok"/"OK" at Slot-2 (index 1) while ZH Top-1 stays default.
    let s1 = core.open_session(InputTarget::HostEditor, 1, default_cfg()).unwrap();
    s1.push_key(
        KeyInput::SoftKeyTouch {
            key_id: "OP".into(),
            norm_x: 0.5,
            norm_y: 0.5,
            monotonic_ts_ms: 1,
        },
        None,
        None,
    )
    .unwrap();
    let batch = s1
        .push_key(
            KeyInput::SoftKeyTouch {
                key_id: "JK".into(),
                norm_x: 0.5,
                norm_y: 0.5,
                monotonic_ts_ms: 2,
            },
            None,
            None,
        )
        .unwrap();

    assert!(batch.items.len() >= 2, "expected at least 2 candidates for OP+JK");
    assert!(!batch.items[0].is_en_whitelist, "index 0 must stay Chinese full-coverage");
    assert_eq!(batch.default_candidate_id, Some(batch.items[0].candidate_id));
    assert!(batch.items[1].is_en_whitelist, "index 1 must be pinned EN whitelist hit");
    assert!(
        batch.items[1].text.eq_ignore_ascii_case("ok"),
        "expected 'ok'/'OK' at Slot-2, got '{}'",
        batch.items[1].text
    );

    // 2. Item 3: Locking slot 0 to a valid syllable when slot 1 has zero valid syllables (or zero full-coverage matches)
    // MUST keep active_display_path non-empty with len == num_slots (tests both locked display and key-label fallback).
    // (Note: QW+CV now legitimately maps q+v -> qu via v=ü, so use ER+M where em/rm have zero canonical syllables.)
    let s2 = core.open_session(InputTarget::HostEditor, 2, default_cfg()).unwrap();
    for (i, key_id) in ["BN", "UI", "ER", "M"].iter().enumerate() {
        s2.push_key(
            KeyInput::SoftKeyTouch {
                key_id: (*key_id).to_string(),
                norm_x: 0.5,
                norm_y: 0.5,
                monotonic_ts_ms: (i as u64) * 20,
            },
            None,
            None,
        )
        .unwrap();
    }
    let locked_zero = s2.lock_syllable(0, "ni".into(), None, None).unwrap();
    assert_eq!(locked_zero.default_candidate_id, None, "no full-coverage match expected for ni + ERM");
    assert_eq!(
        locked_zero.active_display_path.len(),
        2,
        "active_display_path must preserve all 2 slots even with 0 full-coverage matches"
    );
    assert_eq!(locked_zero.active_display_path[0], "ni");
    assert_eq!(locked_zero.active_display_path[1], "ERM");

    // 3. Round-2 Item 6: v = ü alias (`xv` -> `xu`, `jv` -> `ju`, `qv` -> `qu`, `yv` -> `yu`)
    let s3 = core.open_session(InputTarget::HostEditor, 3, default_cfg()).unwrap();
    s3.push_key(KeyInput::PhysicalKey { ch: "x".into(), monotonic_ts_ms: 0 }, None, None).unwrap();
    let xv_batch = s3.push_key(KeyInput::PhysicalKey { ch: "v".into(), monotonic_ts_ms: 10 }, None, None).unwrap();
    assert!(xv_batch.default_candidate_id.is_some(), "xv must decode canonical xu candidates");
    assert!(
        xv_batch.items.iter().any(|c| c.text == "许" || c.text == "需" || c.text == "续" || c.text == "序"),
        "expected common 'xu' character for 'xv', got {:?}",
        xv_batch.items.iter().take(5).map(|c| &c.text).collect::<Vec<_>>()
    );

    // 4. Round-2 Item 4: Default fuzzy pinyin enables in (b) <-> ing (k)
    let s4 = core.open_session(InputTarget::HostEditor, 4, default_cfg()).unwrap();
    s4.push_key(KeyInput::PhysicalKey { ch: "l".into(), monotonic_ts_ms: 0 }, None, None).unwrap();
    let lb_batch = s4.push_key(KeyInput::PhysicalKey { ch: "b".into(), monotonic_ts_ms: 10 }, None, None).unwrap();
    assert!(
        lb_batch.items.iter().any(|c| c.syllable_path.first().map(String::as_str) == Some("lk")),
        "expected fuzzy 'lk' (ling) candidate when typing 'lb' (lin)"
    );
}
