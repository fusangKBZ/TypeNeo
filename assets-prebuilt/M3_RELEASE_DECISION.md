# TypeNeo M3（Day 35）三项独立发布决策与验收报告

> **生成日期**：2026-12-26（基线提交 `38c7315` + Stage 3 补齐）
> **目标机型实测**：Xiaomi 17 Pro（`25098PN5AC` / `SM8850` / `arm64-v8a` / Android 17）& `Phase5_API34` 模拟器（Android 14 `x86_64`）
> **工程性质**：全新独立工程 `com.typeneo.ime`（`debug` 并存包名 `com.typeneo.ime.dev`），零无障碍权限、零 `QUERY_ALL_PACKAGES`、零旧工程兼容负担。

---

## 决策 A · 核心 RC 是否发布：**自动化门禁全绿，待 2 项真机人工签核后即可发布**

| 维度 | 验收项 | 实测结果 | 状态 |
| :--- | :--- | :--- | :---: |
| **自动化单测** | Python 离线词库/评测/融合 (`pytest colab-pipeline/tests -q`) | `48 passed, 1 warning` | PASS |
| **自动化单测** | Rust 核心默认成员 (`cargo test --manifest-path rust-core/Cargo.toml`) | `53 passed, 0 failed`（含异步线程、Slot-2、P3.5、备份加密、3s 回滚） | PASS |
| **自动化单测** | Android JVM (`:app:testDebugUnitTest`) | `189+ passed, 0 failed`（含权限审计、1.3×/1.5× 零裁切、编码、胶囊、词库、双目标隔离、真实离线包状态） | PASS |
| **桌面首轮基准** | Criterion 首轮 3 项基准（`scripts/ci_bench_gate.py`，`≤ 5 ms` 目标 / `> 8 ms` 阻断） | `single_key_and_syllable_decode`: `0.0090 ms`<br>`long_sentence_12char_24key_decode`: `1.7998 ms`<br>`long_sentence_24key_with_personal_and_touch_ema`: `1.3300 ms` | PASS |
| **真机首轮性能** | Xiaomi 17 Pro 25 万词库 300 键（含完整 JNI/JNA） | **`P50 = 1.005 ms / P95 = 1.739 ms / P99 = 1.909 ms`**（远优于 `P95 ≤ 5 / P99 ≤ 8 ms`）<br>第 10 键 `P95 = 1.918 ms`；10 键累计 `P95 = 11.031 ms` | PASS |
| **英文白名单** | L1 Slot-2 固定槽位（`len >= 3` 命中 `TNENW1`） | `Hit@2: 25.0% → 96.7%~98.3%`，中文 Top-1 零污染（真机 `"pdf"` 已验） | PASS |
| **隐私与安全** | AndroidKeyStore AES-256-GCM、`SOURCE_CONTACTS` `LOCAL_ONLY`、密码框隔离、零静默下载 | 真机 Keystore 往返零明文通过；通讯录热词对离线/云端/系统 ASR 恒为空集；View 1 未配镜像绝不卡 10% | PASS |
| **Stage 1+2 闭环** | 单例 `rustCore` 生命周期、双目标 AskAI（G-2）、`NUM_123` 默认面板、API 34/35 内存压力、悬浮胶囊敏感框隐藏、真实 Rust 词库/SAF/本地生态分片 | 模拟器 E2E `5/5 PASS`；View 4 严格遵守冻结 UDL（`1.B` 隐藏手填二元搭配） | PASS |
| **CI 门禁** | `.github/workflows/ci.yml` + `scripts/ci_bench_gate.py` + `scripts/ci_size_report.py` | 已落地并本机跑通 | PASS |
| **待人工终签** | ① 1 条用户自备 Key 的真实 BYOK/ASR 三段验收（识别+后处理+系统回退）<br>② 5min 预热 + 30min 连续压测（使用 `scripts/device_stress_probe.ps1`） | 需用户真实凭据与连续手持观测 | **PENDING** |

---

## 决策 B · 神经精排是否默认启用：**`debug` 默认开启 / `release` 默认关闭（可开关），待中端机压测后转正**

- **模型配置**：`rerank_v2_500k/rerank_fp16.onnx`（`6×384` `fp16`）+ `fusion_head_unified_pmi_mlp.onnx`（15 维统一上下文 PMI + 运行期短词门控 `tau_iso_short = 2.0, tau_ctx_short = 0.0`），纯 Rust `tract-onnx` 无锁异步后台线程。
- **准确率（防泄漏冻结测试集）**：
  - `eval_v3_sentence`（含真实 `prev_word` 上下文）4 切分全正：**`+1.50% ~ +2.25%`**（`v3_Low14_test: 13 救 4 退, p = 0.0490`）。
  - `eval_v2_stratified`（孤立词）近中性：**`-0.28% ~ +0.31%`**，短词护栏稳定无显著回退。
- **真机延迟（Xiaomi 17 Pro / `SM8850`）**：
  - 独立 `tract-onnx fp16`：`one_pass_8 p95 = 5.12 ms`、`two_pass_warm_uncond p95 = 8.35 ms`、**`two_pass_16_cold p95 = 13.47 ms`**（满足 `P95 ≤ 15 ms` 目标，较桌面 x86 快 5.4×）。
  - 完整 JNI + 异步队列端到端回调（`"dmnc"`，`prev="我想买"`）：**`22.08 ms`**（远低于 `50 ms` 保护线），冷解压加载 `219.91 ms` / 热加载 `185.19 ms`。
- **判定理由**：旗舰 `SM8850` 已全面达标；但尚缺**中端 ARM64 机型发热降频实测**与 **30 分钟连续 PSS 稳定性证据**，且 `release` 包不含外置 `.onnx` 权重（保持 `neuralRerankOn = false`）。因此：`debug` 包默认开启供内测体验，`release` 包暂保持默认关闭/按需挂载。

---

## 决策 C · 资源体积仅趋势观察（永不阻断 A 或 B）

| 产物 | 路径 | 字节数 | MiB | 状态 |
| :--- | :--- | ---: | ---: | :---: |
| Core Lexicon (`TNDAT1`, 25 万词) | `app/src/main/assets/core_assets/core.tndat1` | 17,790,344 | 16.97 | OK |
| Language Model (`TNGM1`, 3-gram) | `app/src/main/assets/core_assets/lm.tngm1` | 4,191,544 | 4.00 | OK |
| EN Whitelist (`TNENW1`, 4,097 词) | `app/src/main/assets/core_assets/en_whitelist.tnenw1` | 343,656 | 0.33 | OK |
| Hanzi-Xiaohe Map (`TSV`, 7,866 字) | `app/src/main/assets/core_assets/hanzi_xiaohe_map.tsv` | 62,928 | 0.06 | OK |
| Rust FFI SO (`arm64-v8a`, stripped) | `app/src/main/jniLibs/arm64-v8a/librust_ime_core.so` | 21,193,064 | 20.21 | OK |
| Rust FFI SO (`x86_64`, stripped) | `app/src/main/jniLibs/x86_64/librust_ime_core.so` | 25,972,328 | 24.77 | OK |
| P3.5 Fusion Head MLP | `assets-prebuilt/rerank_v2_fusion/fusion_head_unified_pmi_mlp.onnx` | 3,567 | 0.00 | OK |
| P3.5 Backbone FP16 (gitignored) | `assets-prebuilt/rerank_v2_500k/rerank_fp16.onnx` | 28,191,112 | 26.89 | OK |
| Debug APK (`com.typeneo.ime.dev`, 含 FP16) | `app/build/outputs/apk/debug/app-debug.apk` | 103,297,953 | 98.51 | OK |

> 弹性延期项（不阻断决策 A）：`.bdict` 解析器、`:ai_worker` 真离线 SenseVoice / Qwen 0.8B 推理后端、远端离线包 CDN 托管。
