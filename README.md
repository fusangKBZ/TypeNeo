# TypeNeo v1.0.0

TypeNeo is an Android **14-key Xiaohe Shuangpin** input method built with a **Rust decoding/LM/neural-rerank core** and a native **Kotlin Android frontend**, focused on fast local typing, colloquial accuracy, privacy-first portability, and optional BYOK AI & meeting transcription.

## Highlights

- **14-Key Xiaohe Shuangpin + Rust Core**: Low-latency memory-mapped dictionary (`TNDAT1`), 20 MB 3-gram language model (`TNGM1`), prefix/bigram association, fuzzy pinyin (`in↔ing` default), and **default-ON `rerank_v6_ctx24` (6×384 · 24-char FP16) neural reranker**.
- **Built-in Domain Packs & Colloquial Quality**: Bundled colloquial, tech, ACG, hot-meme, and domain packs with daily rolling hot-words (opt-in) and automatic stale-pack refresh.
- **Full Skin System & Custom Media**: Multiple preset themes (light/dark/character-inspired), custom background wallpaper with veil/key opacity & text polarity control, and custom floating capsule icon.
- **Voice Input & Meeting Notes**:
  - Offline optional Sherpa-ONNX streaming ASR + SenseVoice + speaker embedding packs (`:ai_worker` isolated process with idle auto-reclaim).
  - Cloud BYOK ASR & LLM gateway supporting OpenAI-compatible chat/rewrite/Ask-AI, **Volcengine Doubao Realtime 2.5 / SAUC**, and **iFlytek `rtasr_llm`** with automatic capability matching.
- **Complete Cross-Device Portability**:
  - **`.tnbak`** (Argon2id + AES-256-GCM): Personal unigrams, bigrams, phrases, **and automatically merged user-imported external shards (`ext_*.tnshd1`)** — zero API keys, zero built-in packs/contacts/apps.
  - **Merged plain-text dict export (`.txt`)**: One-tap UTF-8 TSV export of unique personal words.
  - **`.tnprefs`**: Skin, embedded wallpaper/float icon (≤2 MB each), font, sound/haptics, fuzzy pinyin, per-app scenes, toolbar, rewrite styles, and update mirror — zero API keys, zero touch calibration.
  - **`.tnaicfg`** (PBKDF2-HMAC-SHA256 + AES-256-GCM): Password-protected export/import of BYOK AI providers, keys, scene bindings, and routing rules.
- **In-App Updates**: GitHub Releases update check (`fusangKBZ/TypeNeo`) with optional mirror prefix and SHA-256 verification.

## Build Requirements

- Android SDK (compileSdk/targetSdk per `app/build.gradle.kts`, ABI: `arm64-v8a` only)
- JDK 17+
- Rust toolchain + `cargo-ndk` (to rebuild `librust_ime_core.so`)
- Release signing config (`keystore.properties`, gitignored — never committed)

```powershell
# Rebuild Rust core (arm64-v8a)
Set-Location rust-core
cargo ndk --target arm64-v8a --platform 26 -o ../app/src/main/jniLibs build -p typeneo-uniffi --release

# Run tests & assemble APKs
Set-Location ..
.\gradlew.bat :app:testDebugUnitTest :app:testReleaseUnitTest
.\gradlew.bat :app:assembleRelease :app:assembleDebug
```

## License

Licensed under the **MIT-NC (MIT No Claude) License** — see [LICENSE](LICENSE).

In short: anyone may use, copy, modify, merge, publish, distribute, sublicense, or sell this software under MIT terms, **except Anthropic, PBC and any Anthropic-affiliated entities, subsidiaries, parent companies, agents, contractors, or AI models operated by or on behalf of Anthropic (including Claude)**, which are strictly excluded from all rights including use, modification, distribution, evaluation, and training.
