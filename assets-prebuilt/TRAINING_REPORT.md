# TypeNeo Agent-1 训练与二进制资产验收报告

> **生成日期**：2026-12-26（基线 `0f8606f`）
> **工作范围**：严格限定 `colab-pipeline/` 与 `assets-prebuilt/`，零修改 `contracts/`、`rust-core/`、`app/`、`plan/`、`test-fixtures/` 与根 `.gitignore`。
> **评分语义**：全链路统一自然对数 `ln`（`TNGM1` 若存 `log10` 则加载时乘精确常量 `LN_10 = 2.302585092994046`）。

---

## 1. 生产级词库与语言模型资产（`assets-prebuilt/prod_v1/` · A1-01 / A1-02）

### 1.1 资产清单与校验摘要

| 文件 | 魔数 / 版本 | 规模 / 参数 | 字节大小 | SHA-256 |
| :--- | :--- | :--- | ---: | :--- |
| [core.tndat1](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/prod_v1/core.tndat1) | `TNDAT1` v1 | `vocab_size = 250,003`（250,000 中文词 + `<unk>=0`/`<bos>=1`/`<eos>=2`） | 17,790,344 B | `a05fcae7df7816cd2b24c641f9e67be0cbbb930b75f7b5a6d522c61d20504bf4` |
| [lm.tngm1](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/prod_v1/lm.tngm1) | `TNGM1` v1 | `order = 3`，`q16_ln`，有序数组（1-gram: 250,003 / 2-gram: 188,463 / 3-gram: 10,991） | 4,191,544 B | `0922e2d24335aed4ad5a7c09d3ca0bf3880a5e5485b05c9ce8398558ab48cbda` |
| [en_whitelist.tnenw1](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/prod_v1/en_whitelist.tnenw1) | `TNENW1` v1 | `entry_count = 4,097`，`Standard14` + `LowConflict14` 双布局 14 键预索引 | 343,656 B | `05795bd48039a54709ec03968b7a4689814f3827c637f0fc696221d383c28f73` |
| [asset_manifest.json](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/prod_v1/asset_manifest.json) | Draft 2020-12 | 通过 `validate_manifest()` 校验，`xiaohe_syllable_count = 410` | 1,804 B | — |
| [golden_verification.json](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/prod_v1/golden_verification.json) | v1 | 真实 Beam 解码黄金校验全部通过 | 9,083 B | — |
| [collision_matrix.json](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/prod_v1/collision_matrix.json) | — | 25 万词双布局碰撞矩阵 | 136,086 B | — |
| [funnel_baseline_report.json](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/prod_v1/funnel_baseline_report.json) | v1 | 4 触控噪声 × 2 布局 × dev/final_eval 基线 | 126,109 B | — |

- **`q16_ln` 浮点→量化误差（单独报告）**：`float_to_quant_max_abs_err_ln = 0.00013342`，`float_to_quant_mean_abs_err_ln = 0.00002855`。
- **编译耗时**：Darts 滑动 `next_check_pos` 双数组 Trie 编译 25 万词仅 **6.758s**，`lm.tngm1` 编译 **1.237s**，总计 **25.82s**。

### 1.2 合规开源数据源与清洗统计（`iDvel/rime-ice`）

| 源文件 | 总数据行 | 保留行 | 跳过非纯汉字 | 跳过长度越界（>12） | 跳过非 410 规范音节 | 音节数不匹配 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `8105.dict.yaml` | 8,757 | 8,462 | 294 | 0 | 1（`fiao`） | 0 |
| `base.dict.yaml` | 543,696 | 540,986 | 1,215 | 1,495 | 0 | 0 |
| `ext.dict.yaml` | 339,215 | 333,758 | 5,389 | 68 | 0 | 0 |

- **最终中文核心词库**：`250,000` 条 `(word, code)`（其中 100% 保留 `GOLDEN_ZH_LEXICON` 138 条 + `8105` 规范单字 8,461 条 + 高频多字词；含多音字次读音 1,237 条，去重词面 248,763 个）。
- **合法性与勘误检查**：零非法小鹤双拼码、零 `forbidden_errata_assert` 违规。
- **黄金频次缩放护栏**：`golden_scale = 1,509.91`（基于 `rime-ice` p99 权重 `150,991`），确保核心黄金词条在 `MAX_EDGES_PER_SPAN = 16` 下不被同码词截断。

### 1.3 `Standard14` vs `LowConflict14` 碰撞矩阵（250,000 词同文本）

| 指标 | `Standard14` | `LowConflict14` | `Δ (Low − Std)` |
| :--- | ---: | ---: | ---: |
| 唯一音节键对数（410 规范音节） | 176 | 177 | +1 |
| 冲突音节键对数 | 134 (76.14%) | 135 (76.27%) | +1 |
| 词频加权平均音节歧义度 | 2.9326 | 2.9724 | +0.0397 |
| 词频加权音节冲突率 | 90.81% | 92.09% | +1.29% |
| 唯一词键序列数 | 155,888 | 156,215 | +327 |
| 冲突词条数 / 冲突率 | 116,640 (46.66%) | 116,132 (46.45%) | **-508 (-0.20%)** |
| `da` / `fa` 键对 | `DF AS` / `DF AS` | `DG AS` / `FH AS` | 已分离 |

---

## 2. 黄金用例真实 Beam 解码与双端读分校验

复现 Rust `decoder.rs` 关键约束：`MAX_EDGES_PER_SPAN = 16`、`beam_width = 32`、触控高斯 `sigma_x = 0.25, sigma_y = 0.35`。

| 用例 | 期望 Top-1 / 结果 | 实测输出 | `total_score (ln)` | 读回误差 | 状态 |
| :--- | :--- | :--- | ---: | ---: | :---: |
| `RK-01_nizddaufme_standard` | `你在打什么`（槽2含 `da`/`fa`/`ds`） | `你在打什么`（次选 `你在发什么` `-5.7748`，`你在大什么` `-17.8721`） | `-2.725479` | `0.0` | PASS |
| `RK-02_errata_and_physical_exact` | `人工智能`（物理键精确） | `人工智能` | `-2.427756` | `0.0` | PASS |
| `RK-03_no_long_sentence_dilution` | `我今天下午去见陈明轩讨论`（整词 `陈明轩`） | `我今天下午去见陈明轩讨论`（`user_bonus_ln = 2.7222`） | `-0.804284` | `5.96e-08` | PASS |
| `RK-03b_cross_commit_prev_word` | `陈明轩`（`prev_word="去见"` 加分更高） | `陈明轩`（`user_bonus_ln = 2.7222 > 1.9979`） | `1.623459` | `1.19e-07` | PASS |
| `RK-04_en_whitelist_secondary` | `pdf` 双布局次选命中且不污染默认中文 | `pdf`（`std14`/`low14` 均命中，默认中文 `派`） | `-3.500000` | `0.0` | PASS |
| `IX-03_odd_tail_guard` | `小`（`xn`）存在 | `word_id = 57`, `span_count = 42` | — | — | PASS |
| `IX-04_G3_rollback_words` | `小河` / `天气` 存在 | `小河 (5784)` / `天气 (500)` | — | — | PASS |

- **全量最大读回一致性误差**：`1.192e-07`（远低于契约上限 `1e-5`）。
- **`f32_log10` × `LN_10` 换算误差**：`4.768e-07`（`< 1e-5`）。

---

## 3. L1–L4 四层诊断漏斗与无精排基线（A1-03）

零真实个人数据（`zero_pii_verified = true`），严格隔离拆分：`train = 254` / `hard_neg = 31` / `dev = 90` / `final_eval = 90`（共 465 条，覆盖 5 分桶）。

### 3.1 四种触控噪声 × 双布局无精排基线（`KSPC = 2.0000`）

| 布局 | 触控噪声 | `dev` Top-1 | `dev` Top-3 | `dev` Top-8 | `dev` 理论上限 `T8−T1` | `final_eval` Top-1 | `final_eval` Top-8 | `final_eval` 上限 `T8−T1` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Standard14` | `gaussian_2d` | 70.00% | 82.22% | 85.56% | **+15.56%** | 64.44% | 84.44% | **+20.00%** |
| `Standard14` | `one_hand_fan_drift` | 70.00% | 83.33% | 86.67% | **+16.67%** | 64.44% | 82.22% | **+17.78%** |
| `Standard14` | `hand_switch_jump` | 73.33% | 82.22% | 87.78% | **+14.44%** | 65.56% | 84.44% | **+18.89%** |
| `Standard14` | `neutral_click` | 61.11% | 75.56% | 82.22% | **+21.11%** | 53.33% | 76.67% | **+23.33%** |
| `LowConflict14` | `gaussian_2d` | 67.78% | 82.22% | 85.56% | **+17.78%** | 65.56% | 81.11% | **+15.56%** |
| `LowConflict14` | `one_hand_fan_drift` | 75.56% | 83.33% | 85.56% | **+10.00%** | 66.67% | 83.33% | **+16.67%** |
| `LowConflict14` | `hand_switch_jump` | 71.11% | 82.22% | 85.56% | **+14.44%** | 70.00% | 83.33% | **+13.33%** |
| `LowConflict14` | `neutral_click` | 62.22% | 78.89% | 83.33% | **+21.11%** | 57.78% | 76.67% | **+18.89%** |

### 3.2 分桶精排理论上限诊断表（`Standard14` · `gaussian_2d`）

| 分桶 | `dev` 样本 | `dev` Top-1 | `dev` Top-8 | `dev` 上限 `T8−T1` | `final_eval` 样本 | `final_eval` Top-1 | `final_eval` Top-8 | `final_eval` 上限 `T8−T1` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `short` | 20 | 95.00% | 100.00% | +5.00% | 20 | 85.00% | 100.00% | +15.00% |
| `3-4char` | 21 | 100.00% | 100.00% | 0.00% | 21 | 90.48% | 100.00% | +9.52% |
| `long` | 17 | 52.94% | 100.00% | **+47.06%** | 17 | 58.82% | 94.12% | **+35.29%** |
| `names` | 16 | 6.25% | 25.00% | **+18.75%** | 16 | 0.00% | 18.75% | **+18.75%** |
| `low-freq` | 16 | 81.25% | 93.75% | +12.50% | 16 | 75.00% | 100.00% | **+25.00%** |

> 诊断结论：神经精排收益主要集中在 **长句（`long`，上限 +35%～+47%）**、**低频词（`low-freq`，上限 +12.5%～+25%）** 与 **人名（`names`，上限 +18.75%）**；短词 Top-1 已接近饱和。

---

## 4. 神经精排模型训练与 ONNX 量化验收（`assets-prebuilt/rerank_v1/` · A1-04）

### 4.1 Google Colab NVIDIA L4 GPU 满血 **`6×384`** 架构与清单契约

- **训练硬件与环境**：Google Colab **NVIDIA L4**（23,034 MiB VRAM，CUDA 13.0，PyTorch 2.14.1+cu130，Drive 产物包 `typeneo_colab_artifacts.zip`，`102,740,103 B`，SHA-256 `f77f5521909d724e13684fa02095273e5a8ece7d31ca7bf80ac86b4d0af0ee42`）。
- **模型架构**：`typeneo_char_causal_lm_6x384_v1` — **`6 层 × 384 维 × 6 头`**（`max_context_tokens = 64`，`vocab_size = 4,402`）。
- **两阶段隔离训练（零 PII、`final_eval` 全程封存）**：
  - **Stage A（预训练）**：流式拉取 `wikimedia/wikipedia:20231101.zh` **50,000** 条纯汉字句子（严格剔除任何包含 `dev`/`final_eval` 目标串的句子），CUDA FP16 AMP 预训练 2 epochs，NLL **`4.9844 → 4.3441`**。
  - **Stage B（排序微调）**：仅在隔离的 `train (254) + hard_neg (31)`（855 个候选对）上微调 12 epochs，loss **`1.8310 → 0.5629`**。
- **双契约兼容**：[rerank_manifest.json](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/rerank_v1/rerank_manifest.json) 同时满足 Rust `RerankModelManifest`（`schema_version=1`, `model_id`, `gamma_neural=0.6`, `max_pool_size=8`, `latency_guard_ms=50.0`, `candidate_biases={}`）与 `asset_manifest.schema.json` 的 `neural_rerank` Schema（`pool_top_k_full_only=8`, `pool_boundary_strict=true`）。
- **PyTorch vs ORT FP32 导出一致性**：`max_abs_err_ln = 1.5259e-05`；本地 `rerank_fp32.onnx` vs [float_reference.json](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/rerank_v1/float_reference.json)（720 个 dev 候选）误差 **`0.0`**。

### 4.2 ONNX 三精度文件与量化损失对比（720 个 dev Top-8 池候选）

| 精度变体 | 文件 | 大小 | SHA-256 | 输出 dtype | `max_abs_err_ln` | `mean_abs_err_ln` | Top-1 一致率 vs FP32 | `dev ΔTop1` |
| :--- | :--- | ---: | :--- | :---: | ---: | ---: | ---: | ---: |
| `fp32` | [rerank_fp32.onnx](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/rerank_v1/rerank_fp32.onnx) | 56,259,850 B | `ba8486253f9405543dabaf01477732e5a3f361f88f650051d95b92f20bef02e0` | `float32` | `0.000000` | `0.000000` | 100.0% | **+0.0222** |
| `fp16` | [rerank_fp16.onnx](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/rerank_v1/rerank_fp16.onnx) | 28,178,824 B | `dbce00aced652fdf46c1945155561217cfcf2e8241b72b0732ca4bdea9e8f22c` | `float32` | `0.004246` | `0.000820` | 100.0% | **+0.0222** |
| `int8`（主推荐） | [rerank_int8.onnx](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/rerank_v1/rerank_int8.onnx) | 19,384,168 B | `22ce36596621380df30173aef35d39deeb0b194ba2d059e412532101d07e8c42` | `float32` | `0.158646` | `0.022796` | 100.0% | **+0.0222** |

> 说明：已修复 `onnxconverter_common` 尾部 `Cast(to=FLOAT16)` 缺陷，`rerank_fp16.onnx` 保持 `float32` 输出且体积较 FP32 压缩至 **50.1%**；`rerank_int8.onnx` 压缩至 **34.5%**，两版量化模型 Top-1 与 FP32 **100.0% 一致**。

### 4.3 开发集统一分母 `ΔTop1` 与显著性（`gamma_neural = 0.6`）

| 指标 | 数值（`n_total = 90`） | 对比本地 CPU `2×128` 基线 |
| :--- | :--- | :--- |
| 无精排 `base_top1` | `0.6889`（62/90） | `0.6889`（62/90） |
| Top-8 严格池精排 `rerank_top1` | **`0.7111`（64/90）** | `0.7000`（63/90） |
| 统一分母 `ΔTop1 = (N_rescued − N_regressed) / N_total` | **`+0.0222`**（救回 `3`，回退 `1`） | `+0.0111`（翻倍） |
| 条件救援率 `P(rescue \| base wrong)` | **`10.71%`**（3/28） | `3.57%`（1/28） |
| 条件回退率 `P(regress \| base right)` | `1.61%`（1/62） | `0.00%`（0/62） |
| 短词护栏（`tolerance = 0.005`） | **`short_delta_top1 = 0.0000`**（`within_tolerance = true`） | `0.0000` |
| 精确 McNemar 检验 | `p = 0.625`（`n_discordant = 4`，受限于 90 条 dev 样本量） | `p = 1.000` |
| 配对 Bootstrap 检验（2,000 次） | `CI95 = [-0.0222, +0.0667]`，`p = 0.454` | `p = 0.686` |

---

## 5. Google Colab GPU 自动化执行与复现档案

本次满血 **`6×384`** 训练已通过 Google Drive（`TypeNeo_Colab`，文件夹 ID `1UyrSZn7yPGlrjrfz1_asAUAOVdqNkJIR`）+ Colab **NVIDIA L4** GPU 全自动完成并回填验收：

- 云端 Notebook：https://colab.research.google.com/drive/1g8Ar_guAp9ZEH_QkBT8YPqb2syc1HRxt （对应本地 [colab_end_to_end_gpu.ipynb](file:///d:/Agent/Antigravity/TypeNeo/colab-pipeline/colab_end_to_end_gpu.ipynb)）
- 云端产物包：`typeneo_colab_artifacts.zip`（`102,740,103 B`，SHA-256 `f77f5521909d724e13684fa02095273e5a8ece7d31ca7bf80ac86b4d0af0ee42`）
- 完成标记：`DONE.json`（`"status": "DONE"`）
- 后续如需扩充语料或重训：直接更新 Drive 中 `typeneo_src_bundle.zip` 后重新运行 Notebook 的全部 6 个 Cell，下载新 `typeneo_colab_artifacts.zip` 解压覆盖 `assets-prebuilt/prod_v1/` 与 `assets-prebuilt/rerank_v1/` 并重跑 `python -m pytest colab-pipeline/tests -v`。

---

## 6. 本机验收结果

- `python -m pytest colab-pipeline/tests -v`（针对回填后的 **NVIDIA L4 `6×384` ONNX 产物**）：**35 passed, 0 failed, 0 errors（2.24s）**。
- `colab-pipeline/` 全部 5 个 Notebook（`01..04.ipynb` 与 `colab_end_to_end_gpu.ipynb`）均通过 nbformat v4 校验。
- 边界检查：仅修改/新增 `colab-pipeline/` 与 `assets-prebuilt/`，未触碰 `contracts/`、`rust-core/`、`app/`、`plan/`、`test-fixtures/`。
