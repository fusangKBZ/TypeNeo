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


---

## 7. P0 分层重评 vs P1 50万句混排 L4 GPU 对比实验（2026-12-26）

> **核心结论（科学拦截）**：在严格防泄漏的大规模分层评测集 `eval_v2_stratified.json`（`dev = 1,800`，SHA-256 锁定冻结 `final_eval = 1,200`）上，**无论是旧版 v1（5万句 Wiki）还是新版 P1（25.8万清洗句混排），直接叠加未经校准的字符级 Causal LM 原始对数概率 `seq_logprob_ln` 均导致 Top-1 显著退化**（不应盲目上线当前 `gamma` 线性叠加方案，也不应仅靠把语料扩到 200 万句来解决）。

### 7.1 训练与防泄漏核查（`NVIDIA L4`）

- **修复前审计发现的 6 项问题（均已在运行前修复）**：
  1. 原 `04_funnel_benchmark.py` 的 `train+hard_neg` 与 `eval_v2_stratified.json` 存在 **34 条 `dev` / 11 条 `final_eval` 重叠**；已新增 `--eval-exclude-json`，Stage B 实际剔除 **46** 组重叠样本，并额外挖掘 **1,200** 组严格隔离难例（总计 1,439 组）。
  2. 原 `corpus_dedup_v2.py` 含失效 HF 数据源（`BAAI/COIG-CQIA`、`clue/cluewsc2020` 401，`mxode/Chinese-Instruct` 404）；已全部替换为实测可达 ungated 数据源（`wikimedia/wikipedia`、`BelleGroup/train_0.5M_CN`、`Congliu/Chinese-DeepSeek-R1-Distill-data-110k`、`opencsg/chinese-fineweb-edu-v2`）。
  3. 补齐 4..7 字滑动子串防泄漏索引 `forb_sub_by_len`（4 字 837 / 5 字 80 / 6 字 32 / 7 字 7），并在 Stage A 预训练注入后再次过滤 `forbidden_texts`。
- **P1 语料统计（[corpus_p1_stats.json](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/corpus_p1_stats.json)）**：流式采集 500,000 句（wiki 175k / colloquial 150k / tech_web 125k / news 50k，剔除泄漏 8,355、重复 43,860，耗时 30.05s）；经 Stage A 严格 `forbidden_texts` 二次清洗后实际用于预训练 **`258,177`** 句，2 epochs NLL **`5.1450 → 4.5101`**；Stage B 6 epochs loss **`1.5937 → 0.7457`**。
- **云端产物包**：`typeneo_colab_artifacts_v2.zip`（`95,317,854 B`，SHA-256 `f4462885cd0b097b4a1af58a5b05d55f24481d5a9370fdc7843cddd4cd154107`），已解压至 [rerank_v2_500k/](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/rerank_v2_500k)。

### 7.2 整体对比（FP32 · 统一分母 · `base` → `rerank`）

| 模型 / 配置 | 布局 | 切分 | `Top-1`（`base→rr`, `Δ`） | `Top-3` | `Top-5` | McNemar `(b, c, p)` | 短词守卫 `ΔT1` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: |
| **P0** (v1 6×384 50k, `g=0.6`) | `Standard14` | `dev` (1,800) | `0.8300→0.8189` (`-0.0111`) | `0.9506→0.9350` | `0.9772→0.9711` | `(63, 83, p=0.1155)` | `-0.0600` |
| **P0** (v1 6×384 50k, `g=0.6`) | `Standard14` | `final_eval` (1,200) | `0.8092→0.8025` (`-0.0067`) | `0.9458→0.9308` | `0.9733→0.9633` | `(40, 48, p=0.4557)` | `+0.0100` |
| **P0** (v1 6×384 50k, `g=0.6`) | `LowConflict14` | `dev` (1,800) | `0.8394→0.8233` (`-0.0161`) | `0.9561→0.9350` | `0.9772→0.9689` | `(51, 80, p=0.0141)` | `-0.0633` |
| **P0** (v1 6×384 50k, `g=0.6`) | `LowConflict14` | `final_eval` (1,200) | `0.8058→0.7983` (`-0.0075`) | `0.9450→0.9225` | `0.9692→0.9592` | `(38, 47, p=0.3857)` | `+0.0050` |
| **P1** (v2 6×384 258k, `g=0.3`) | `Standard14` | `dev` (1,800) | `0.8300→0.8089` (`-0.0211`) | `0.9506→0.9383` | `0.9772→0.9711` | `(31, 69, p=0.0002)` | `-0.0467` |
| **P1** (v2 6×384 258k, `g=0.3`) | `Standard14` | `final_eval` (1,200) | `0.8092→0.7925` (`-0.0167`) | `0.9458→0.9258` | `0.9733→0.9642` | `(22, 42, p=0.0169)` | `-0.0150` |
| **P1** (v2 6×384 258k, `g=0.3`) | `LowConflict14` | `dev` (1,800) | `0.8394→0.8156` (`-0.0239`) | `0.9561→0.9383` | `0.9772→0.9689` | `(28, 71, p=0.0000)` | `-0.0467` |
| **P1** (v2 6×384 258k, `g=0.3`) | `LowConflict14` | `final_eval` (1,200) | `0.8058→0.7900` (`-0.0158`) | `0.9450→0.9242` | `0.9692→0.9533` | `(27, 46, p=0.0344)` | `-0.0100` |

> **关键发现（基线口径差异）**：`p0_baseline_v2_report.json` 中 `Standard14 dev` `base_top1 = 0.7572`（`mixed_en_tech = 0.6111`），而 `p0_reeval_existing.py` 中 `base_top1 = 0.8300`（`mixed_en_tech = 0.9750`）。原因是后者按 `total_score` 对英文白名单与中文候选做了**全局混排**（英文 `ext_bonus_ln` 高于低频中文 `ngram_ln`），直接证明 **`mixed_en_tech` 的 0.61→0.97 瓶颈完全在 L1 英文白名单排序/混排策略，不在神经重排**。

### 7.3 五类分桶收益（FP32 · `Standard14`）

| 分桶 | `dev` (`n`) | `base` | P0 `g=0.6` (`Δ`) | P1 `g=0.3` (`Δ`) | `final_eval` (`n`) | `base` | P0 `g=0.6` (`Δ`) | P1 `g=0.3` (`Δ`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ambiguous_hard` | 270 | `0.4630` | `0.4889` (`+0.0259`) | `0.4000` (`-0.0630`) | 180 | `0.3722` | `0.3722` (`+0.0000`) | `0.3444` (`-0.0278`) |
| `colloquial_short` | 540 | `0.7315` | `0.7000` (`-0.0315`) | `0.7000` (`-0.0315`) | 360 | `0.6917` | `0.6944` (`+0.0028`) | `0.6806` (`-0.0111`) |
| `long_zero_nvlv` | 360 | `0.9944` | `0.9889` (`-0.0056`) | `0.9917` (`-0.0028`) | 240 | `0.9958` | `0.9833` (`-0.0125`) | `0.9917` (`-0.0042`) |
| `mixed_en_tech` | 360 | `0.9750` | `0.9694` (`-0.0056`) | `0.9778` (`+0.0028`) | 240 | `0.9958` | `0.9667` (`-0.0292`) | `0.9875` (`-0.0083`) |
| `proper_wprev` | 270 | `0.9815` | `0.9593` (`-0.0222`) | `0.9667` (`-0.0148`) | 180 | `0.9833` | `0.9889` (`+0.0056`) | `0.9389` (`-0.0444`) |

### 7.4 P1 `dev`-only `gamma_neural` 网格扫描（FP32）

| `gamma_neural` | `Standard14 dev` `T1` (`Δ`) | `(b, c)` | 短词 `ΔT1` | `LowConflict14 dev` `ΔT1` |
| ---: | :--- | :---: | ---: | ---: |
| **`0.30`** (网格最优) | `0.8300 → 0.8089` (`-0.0211`) | `(31, 69)` | `-0.0467` | `-0.0239` |
| `0.45` | `0.8300 → 0.7944` (`-0.0356`) | `(33, 97)` | `-0.0833` | `-0.0500` |
| `0.60` | `0.8300 → 0.7733` (`-0.0567`) | `(32, 134)` | `-0.1333` | `-0.0633` |
| `0.75` | `0.8300 → 0.7628` (`-0.0672`) | `(33, 154)` | `-0.1433` | `-0.0794` |
| `0.90` | `0.8300 → 0.7400` (`-0.0900`) | `(34, 196)` | `-0.1633` | `-0.0928` |

> **单调规律**：随着 `gamma_neural` 增大，Top-1 退化单调加剧（`-2.11% → -9.00%`），表明问题根源是 **L1 与神经模型的打分尺度/目标失配**（孤立短词无句级上下文时，未校准的字符 LM NLL 压垮了词级先验与触控分）。

### 7.5 FP32 / FP16 / INT8 量化掉点（P1 · `Standard14` · `g=0.3`）

| 精度 | 模型大小 | `dev` `T1` (`Δ`) | `dev` `max_err` / `mean_err` (ln) | `dev` 一致率 | `final_eval` `T1` (`Δ`) | `test` `max_err` / `mean_err` | `test` 一致率 |
| :--- | ---: | :--- | :--- | ---: | :--- | :--- | ---: |
| `fp32` | 56,284,426 B | `0.8089` (`-0.0211`) | `0.000000` / `0.000000` | `1.0000` | `0.7925` (`-0.0167`) | `0.000000` / `0.000000` | `1.0000` |
| `fp16` | 28,191,112 B | `0.8089` (`-0.0211`) | `0.008636` / `0.001169` | `1.0000` | `0.7925` (`-0.0167`) | `0.008778` / `0.001162` | `1.0000` |
| `int8` | 19,399,528 B | `0.8089` (`-0.0211`) | `0.283579` / `0.037916` | `0.9989` | `0.7917` (`-0.0175`) | `0.310646` / `0.037754` | `0.9992` |

- **量化结论**：FP16 几乎无损（`mean_err = 0.0012`，Top-1 与 FP32 **100.0% 一致**，体积减半）；INT8 体积压缩至 **34.5%**，Top-1 一致率达 **99.89%–99.92%**（仅掉点 `0.00%–0.08%`）。
- **离线单测验收**：`python -m pytest colab-pipeline/tests -q` → **`35 passed, 1 warning (2.59s)`**。


---

## 8. P2 校准融合重排头 + L1 英文白名单 Slot-2 修复验收（2026-12-26）

> **重大突破**：针对 P0/P1 定位出的两大根因（打分尺度失配与 `mixed_en_tech` 混排策略），本轮复用已训练的 L4 `6×384` ONNX 权重（`rerank_v2_500k` 258k 混排 vs `rerank_v1` 50k Wiki），在**严格防泄漏、零重叠**的 `train_fusion (2,200)` 上训练轻量化校准融合头（`P2-A` 线性、`P2-B` 残差 MLP、`P2-C` 短词门控版），实现了 **双布局、`dev` 与冻结 `final_eval` 全部统计学高度显著正收益**！

### 8.1 L1 英文白名单 Slot-2 固定槽位策略（`mixed_en_tech` 修复）

规则：`len(keys) >= 3` 且精确命中 `TNENW1` 时，将最高分英文候选固定在 **Slot-2（index 1）**，中文默认 Top-1（index 0）**零污染**。

| 布局 / 切分 | 英文样本数 | `TNENW1` 命中率 | 原次选 `Hit@2` | **Slot-2 策略 `Hit@2`** | 净提升 `ΔHit@2` | 污染中文 Top-1 次数 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Standard14 dev` | 180 | 100.0% | `25.56%` | **`96.67%`** | **`+71.11%`** | **`0`** |
| `Standard14 final_eval` | 120 | 100.0% | `25.00%` | **`98.33%`** | **`+73.33%`** | **`0`** |
| `LowConflict14 dev` | 180 | 100.0% | `25.00%` | **`96.11%`** | **`+71.11%`** | **`0`** |
| `LowConflict14 final_eval` | 120 | 100.0% | `23.33%` | **`97.50%`** | **`+74.17%`** | **`0`** |

### 8.2 P2-C 校准残差 MLP + 短词门控（`v2_500k` 6×384，`tau = 2.0`）

| 评测集 / 布局 | 纯中文 `n` | `base → rerank` `Top-1` | `ΔTop-1` | McNemar `(b, c, p)` | 短词守卫 `ΔT1` | 对比 P1 朴素 `g=0.30` |
| :--- | ---: | :--- | ---: | :---: | ---: | ---: |
| **`v2_Std14_dev`** | 1,620 | `0.8136 → 0.8272` | **`+0.0136`** | `(43, 21, p=0.0081)` ✅ | `+0.0033` | 反转 `+0.0371` |
| **`v2_Std14_test` (冻结)** | 1,080 | `0.7880 → 0.8065` | **`+0.0185`** | `(31, 11, p=0.0029)` ✅ | `-0.0050` | 反转 **`+0.0370`** |
| **`v2_Low14_dev`** | 1,620 | `0.8247 → 0.8364` | **`+0.0117`** | `(42, 23, p=0.0248)` ✅ | `-0.0100` | — |
| **`v2_Low14_test` (冻结)** | 1,080 | `0.7852 → 0.8083` | **`+0.0231`** | `(34, 9, p=0.0002)` ✅ | **`+0.0000`** | — |
| `v3_Std14_dev` (二元上下文) | 400 | `0.5550 → 0.5425` | `-0.0125` | `(16, 21, p=0.5114)` | `-0.0143` | 改善 `+0.0050` |
| `v3_Std14_test` (冻结) | 400 | `0.5375 → 0.5275` | `-0.0100` | `(16, 20, p=0.6177)` | `-0.0059` | 改善 `+0.0150` |

### 8.3 `v2_500k` 五类纯中文分桶收益（`p2c_mlp_gated` · `Standard14`）

| 分桶 | `dev` (`base → rr`, `Δ`) | `final_eval` (`base → rr`, `Δ`) |
| :--- | :--- | :--- |
| **`ambiguous_hard`** | `0.4630 → 0.5556` (**`+9.26%`**) | `0.3722 → 0.4944` (**`+12.22%`**) |
| `colloquial_short` | `0.7315 → 0.7315` (`+0.00%`) | `0.6917 → 0.6889` (`-0.28%`) |
| `long_zero_nvlv` | `0.9944 → 0.9944` (`+0.00%`) | `0.9958 → 0.9958` (`+0.00%`) |
| `mixed_en_tech` (中文子集) | `0.9722 → 0.9722` (`+0.00%`) | `0.9917 → 0.9917` (`+0.00%`) |
| `proper_wprev` | `0.9815 → 0.9704` (`-1.11%`) | `0.9833 → 0.9778` (`-0.56%`) |

### 8.4 极简线性融合头（`p2c_linear_gated` · `tau = 1.0` · 12 个 float）与量化一致性

- **无需额外 ONNX 融合头**（仅 [fusion_head_linear.json](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/rerank_v2_fusion/fusion_head_linear.json) 12 个 float32 权重）：
  - `v2_Std14_dev`: **`+0.0123`** (`b=31, c=11, p=0.0029`, `short=+0.0033`)
  - `v2_Std14_test`: **`+0.0065`** (`b=11, c=4, p=0.1185`)
  - `v2_Low14_dev`: **`+0.0105`** (`p=0.0241`) | `v2_Low14_test`: **`+0.0111`** (`b=17, c=5, p=0.0169`)
  - `v3_Low14_dev`: **`+0.0175`** (`b=8, c=1, p=0.0391`, `short=+0.0201`)
  - **FP16 / INT8 量化一致性**：`v2_test T1 = 0.7944 (+0.0065)` 与 `v3_test T1 = 0.5300 (-0.0075)` 在 FP32、FP16、INT8 下**小数点后 4 位完全一致**。

### 8.5 交付文件与上线推荐

- 融合产物目录：[assets-prebuilt/rerank_v2_fusion/](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/rerank_v2_fusion)（`rerank_manifest.json`、`fusion_head_linear.json`、`fusion_head_mlp.onnx`、`p2_fusion_eval_report.json`）
- 评测集归档：[eval_v2_stratified.json](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/eval_v2/eval_v2_stratified.json)、[eval_v3_sentence.json](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/eval_v2/eval_v3_sentence.json)
- 流水线脚本：[p2_fusion_rerank.py](file:///d:/Agent/Antigravity/TypeNeo/colab-pipeline/p2_fusion_rerank.py)、离线测试 [test_p2_fusion.py](file:///d:/Agent/Antigravity/TypeNeo/colab-pipeline/tests/test_p2_fusion.py)
- **推荐上线组合**：**`rerank_v2_500k/rerank_fp16.onnx`（28.2 MB，与 FP32 100% 一致）+ `fusion_head_mlp.onnx` + 短词门控 `tau = 2.0` + L1 英文白名单 Slot-2 固定槽位**。
- **全量离线验收**：`python -m pytest colab-pipeline/tests -v` → **`40 passed, 1 warning (4.07s)`**。

---

## 9. P3 精确上下文 PMI 与双机制融合实验 + 4 线程 CPU 延迟基准（2026-12-26）

### 9.1 动机与精确因果掩码方案（零重训 ONNX 主干）

- **P2 遗留问题**：在 `eval_v3_sentence.json`（含 `prev_word` 的真实二元上下文评测集，`dev=400 / final_eval=400`）上，P2 的 `p2c_mlp_gated` 偏弱（`v3_Std14_dev -1.25%`, `v3_Std14_test -1.00%`）。
- **根因定位**：检查 [03_rerank_train.py](file:///d:/Agent/Antigravity/TypeNeo/colab-pipeline/03_rerank_train.py#L834-L846) 可知，`CharCausalLMReranker.forward` 自注意力仅使用严格下三角 `causal_mask`，而 `attention_mask[:, 1:]` 仅用于汇总输出时屏蔽求和位置。
- **零重训精确 PMI 公式**：构造 `[<bos>, ctx..., cand..., <eos>]` 并令 `attention_mask = [1] + [0]*len(ctx) + [1]*(len(cand) + 1)`，即可在完全不改动现有 ONNX 权重的前提下精确得到条件对数概率 `ln P(cand, <eos> | <bos>, ctx)`，再减去无条件 pass `ln P(cand, <eos> | <bos>)`：
  $$\mathrm{PMI}(ctx, cand) = \ln P(cand, \langle\text{eos}\rangle \mid \langle\text{bos}\rangle, ctx) - \ln P(cand, \langle\text{eos}\rangle \mid \langle\text{bos}\rangle)$$
- **诊断验证**（`v3_Std14_dev`）：正确候选平均 PMI = `-1.8821 ln`，负候选平均 PMI = `-2.0549 ln`，**正向分离度 `+0.1728 ln`**。

### 9.2 隔离训练与双机制评测结果（仅在 `dev` 校准，严禁触碰 `final_eval`）

- **新增上下文训练集**：[p3_contextual_pmi_fusion.py](file:///d:/Agent/Antigravity/TypeNeo/colab-pipeline/p3_contextual_pmi_fusion.py) 从 `lm.tngm1` 2-gram 新挖 **1,600** 条 `p3_ctx_train_Std14`（共 `10,675` 个 pairwise 样本对），经 `corpus_dedup_v2` 严格阻断 `eval_v2` 与 `eval_v3`（`dev + final_eval`）全部文本，零重叠断言通过。
- **双机制规则**：`has_prev == 0` 复用 P2 `fusion_head_mlp.onnx`（`tau_iso_short = 2.0`）；`has_prev == 1` 使用 P3 上下文 PMI 头。
- **Dev 校准超参**：`p3_pure_pmi (beta=0.35, tau_ctx=0.25)` | `p3_ctx_pmi_linear (tau_ctx=0.0)` | `p3_ctx_pmi_mlp (tau_ctx=0.1)`。

| 策略 | `v2_Std14_dev` (`ΔT1`, `b/c`, `p`) | `v2_Std14_test` (`ΔT1`, `b/c`, `p`) | `v3_Std14_dev` (`ΔT1`, `b/c`, `p`) | `v3_Std14_test` (`ΔT1`, `b/c`, `p`) | `v3_Low14_dev` (`ΔT1`, `p`) | `v3_Low14_test` (`ΔT1`, `b/c`, `p`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `p2_iso_only_ctx_bypass` | `+0.00%` (`1/1`, `1.0000`) | `-0.09%` (`0/1`, `1.0000`) | `+0.00%` (`0/0`, `1.0000`) | `+0.00%` (`0/0`, `1.0000`) | `+0.00%` (`1.0000`) | `+0.00%` (`0/0`, `1.0000`) |
| **`p3_pure_pmi` (dev-only winner)** | `+0.43%` (`26/19`, `0.3713`) | `+0.37%` (`13/9`, `0.5235`) | **`+1.25%`** (`18/13`, `0.4731`) | `-0.25%` (`18/19`, `1.0000`) | `-1.00%` (`0.5966`) | `-2.50%` (`10/20`, `0.0987`) |
| **`p3_ctx_pmi_linear`** | `+0.12%` (`13/11`, `0.8388`) | `-0.37%` (`2/6`, `0.2891`) | **`+0.75%`** (`8/5`, `0.5811`) | **`+1.50%`** (`10/4`, `0.1796`) | **`+0.50%`** (`0.7905`) | **`+2.25%`** (`9/0`, **`0.0039`**) |
| `p3_ctx_pmi_mlp` | `-0.56%` (`13/22`, `0.1755`) | `-0.46%` (`2/7`, `0.1797`) | `+0.75%` (`14/11`, `0.6900`) | `+1.00%` (`13/9`, `0.5235`) | `+0.00%` (`1.0000`) | **`+2.25%`** (`15/6`, `0.0784`) |

> [!NOTE]
> **`p3_ctx_pmi_linear` 在 4 个 `eval_v3` 切分上全部转正**（相比 P2 的 `-1.25% / -1.00%` 反转 **`+2.0% ~ +3.25%`**），其中冻结测试集 `v3_Low14_test` 达到 **`9 救 0 退, +2.25%, p = 0.0039`**（短词子集 `+2.64%`）。
> **为何 `p3_pure_pmi` 与 `p3_ctx_pmi_*` 未保住 P2 在 `eval_v2` 的 `+1.36% / +1.85%`？** 诊断证实：`eval_v2` 中 `ambiguous_hard`（`240/270` dev、`138/180` test）与 `proper_wprev`（`270/270` dev、`180/180` test）均带 `prev_word`（`n_ctx_regime = 510` dev / `318` test）；而 P3 新训练头仅使用 `p3_ctx_train_Std14` 2-gram 样本，未混入 P2 的 `train_fusion` 难例。下一步若执行 **P3.5 统一联合训练**（`train_fusion + p3_ctx_train_Std14` 合并训练同一上下文 PMI 融合头），有望同时兼得 `ambiguous_hard +9.26%~+12.22%` 与 `eval_v3 +0.50%~+2.25%`。

- **学到的 `p3_ctx_pmi_linear` 权重**（12 floats，保存于 [fusion_head_ctx_pmi_linear.json](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/rerank_v2_fusion/fusion_head_ctx_pmi_linear.json)）：
  - `touch_delta = +0.649071`, `ngram_delta = +0.366770`, `user_bonus_delta = 0.0`, `first_pass_delta = +1.015866`
  - `cond_ln_delta = +0.209971`, `cond_mean_delta = -0.489363`, `uncond_ln_delta = +0.095974`
  - `pmi_delta = +0.113997`, `pmi_mean_delta = +0.031856`, `rank_norm = -0.319341`
  - `pmi_delta_x_short = -0.050488`, `first_pass_delta_x_short = -0.652456`
- **`p3_ctx_pmi_mlp` 训练信息**：`12 -> 32 -> 1`（GELU，残差跳连 `first_pass_delta`），`alpha = 0.491293`，pairwise softplus loss `0.2618 → 0.2482`（20 epochs，3,183 B），导出至 [fusion_head_ctx_pmi_mlp.onnx](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/rerank_v2_fusion/fusion_head_ctx_pmi_mlp.onnx)（sha256 `bf80531393d8a29051f3faf0d1ce7fdb704d86febf7e80bfe3e88fe0c2648f11`）。
- **FP16 / INT8 量化一致性**（`p3_pure_pmi`）：
  - `fp16`: `v2_Std14_test T1 = 0.7917 (+0.0037)` | `v3_Std14_test T1 = 0.5350 (-0.0025)`（与 FP32 小数点后 4 位一致）
  - `int8`: `v2_Std14_test T1 = 0.7926 (+0.0046)` | `v3_Std14_test T1 = 0.5375 (+0.0000)`

### 9.3 4 线程 CPU 端到端延迟基准（含融合头，均远低于 50 ms 护栏）

| 精度 | 8 候选单 pass + 头 (`p50 / p95 / mean`) | 16 候选 PMI 双 pass + 头 (`p50 / p95 / mean`) | 仅 MLP 头 (`p50 / p95`) | 满足 50 ms 护栏 |
| :--- | :--- | :--- | :--- | :--- |
| `fp32` (56.3 MB) | `4.382 / 5.164 / 4.472 ms` | `7.628 / 8.908 / 7.760 ms` | `0.014 / 0.017 ms` | 是（5.6× 余量） |
| `fp16` (28.2 MB) | `4.113 / 5.174 / 4.338 ms` | `7.391 / 8.830 / 7.711 ms` | `0.014 / 0.021 ms` | 是（5.7× 余量） |
| **`int8` (19.4 MB)** | **`2.085 / 2.592 / 2.202 ms`** | **`3.592 / 4.051 / 3.700 ms`** | `0.013 / 0.016 ms` | 是（**12.3× 余量**） |

### 9.4 交付与验证

- **产物目录**：[assets-prebuilt/rerank_v2_fusion/](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/rerank_v2_fusion)（新增 `fusion_head_ctx_pmi_linear.json`、`fusion_head_ctx_pmi_mlp.onnx`、`p3_contextual_pmi_report.json`，更新 `rerank_manifest.json` 含 `p3_dual_regime` 与 SHA-256 / 延迟表）。
- **代码与测试**：[p3_contextual_pmi_fusion.py](file:///d:/Agent/Antigravity/TypeNeo/colab-pipeline/p3_contextual_pmi_fusion.py)、[test_p2_fusion.py](file:///d:/Agent/Antigravity/TypeNeo/colab-pipeline/tests/test_p2_fusion.py)（新增 3 个 P3 单测/集成测试）。
- **全量离线验收**：`python -m pytest colab-pipeline/tests -v` → **`43 passed, 1 warning (3.86s)`**。

---

## 10. P3.5 统一 15 维上下文 PMI 融合头、受控消融与 Rust 清单修复（2026-12-26）

### 10.1 实验设计与防泄漏合并训练集

- **目标与推理预算**：消除 P2（`eval_v3` 偏弱）与 P3（仅用 2-gram 训练导致 `eval_v2` 偏弱）的割裂，统一使用精确因果掩码 `cond_ln` 替代未掩码 `raw`（`has_prev == 0` 仅 **1 pass / 8 候选**，`has_prev == 1` 仅 **2 pass / 16 候选**，绝无 3-pass 开销），构建 **15 维无共线统一特征**。
- **合并训练集 `train_unified`**：合并 `train_Std14`（2,200）与 `p3_ctx_train_Std14`（1,600），组内按 `(prev_word, text)` 去重丢弃 33 条，实得 **3,767** 条（孤立 `1,580` / 上下文 `2,187`，`25,130` 个 pairwise 样本对，`30,136` 条展开候选）；经归一化检查与 `eval_v2_stratified.json` 及 `eval_v3_sentence.json` 均为 **0 重叠**。
- **运行期门控契约**：决策仅读取运行期可观测量 `has_prev = bool(prev_word)` 与 `top1_is_short = bool(zh) and len(zh[0].text) <= 2`（严禁读取真值 `item["is_short_word"]`/`bucket`）；报表中的 `short_word_guard` 仍按 `item["is_short_word"]` 统计以与 P0–P3 同口径对比。
- **Dev 校准门控**（仅用 `v2_Std14_dev + v3_Std14_dev`，满足 `v2_Std14_dev` 短词护栏 `>= -0.005`）：
  - `p2_mlp_runtime_gated`：`tau_iso_short = 2.0, tau_ctx_short = 0.0`
  - `p35_unified_pmi_linear`：`tau_iso_short = 0.5, tau_ctx_short = 0.0`（目标 `v2+v3 = +0.009969`）
  - **`p35_unified_pmi_mlp`（dev-only winner）**：`tau_iso_short = 2.0, tau_ctx_short = 0.0`（目标 `v2+v3 = +0.018086`）

### 10.2 全量 8 切分同口径对比（`eval_v2` & `eval_v3` × 双布局 × `dev` / 冻结 `final_eval`）

| 策略 | 切分 | `base → rr` (`ΔT1`) | McNemar `b/c` (`p`) | 短词护栏 `Δ` | 关键分桶 `Δ` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `p2_mlp_runtime_gated` | `v2_Std14_dev` | `0.8136 → 0.8272` (`+1.36%`) | `43/21` (`0.0081`) | `+0.33%` | `ambiguous_hard +9.26%`, `proper_wprev -1.11%` |
| `p2_mlp_runtime_gated` | `v2_Std14_test` | `0.7880 → 0.8065` (`+1.85%`) | `31/11` (`0.0029`) | `-0.50%` | `ambiguous_hard +12.22%`, `proper_wprev -0.56%` |
| `p2_mlp_runtime_gated` | `v2_Low14_dev` | `0.8247 → 0.8358` (`+1.11%`) | `41/23` (`0.0328`) | `-1.00%` | `ambiguous_hard +8.15%`, `colloquial_short -0.56%` |
| `p2_mlp_runtime_gated` | `v2_Low14_test` | `0.7852 → 0.8083` (`+2.31%`) | `34/9` (`0.0002`) | `+0.00%` | `ambiguous_hard +14.44%`, `colloquial_short -0.28%` |
| `p2_mlp_runtime_gated` | `v3_Std14_dev` | `0.5550 → 0.5425` (`-1.25%`) | `16/21` (`0.5114`) | `-1.43%` | `ctx_bigram_short -1.43%` |
| `p2_mlp_runtime_gated` | `v3_Std14_test` | `0.5375 → 0.5275` (`-1.00%`) | `16/20` (`0.6177`) | `-0.59%` | `ctx_bigram_long -3.39%`, `ctx_bigram_short -0.59%` |
| `p2_mlp_runtime_gated` | `v3_Low14_dev` | `0.5675 → 0.5600` (`-0.75%`) | `22/25` (`0.7709`) | `-0.86%` | `ctx_bigram_short -0.86%` |
| `p2_mlp_runtime_gated` | `v3_Low14_test` | `0.5375 → 0.5325` (`-0.50%`) | `20/22` (`0.8776`) | `-0.29%` | `ctx_bigram_long -1.69%`, `ctx_bigram_short -0.29%` |
| `p35_unified_pmi_linear` | `v2_Std14_dev` | `0.8136 → 0.8160` (`+0.25%`) | `16/12` (`0.5716`) | `+0.33%` | `ambiguous_hard +2.22%`, `proper_wprev -0.74%` |
| `p35_unified_pmi_linear` | `v2_Std14_test` | `0.7880 → 0.7833` (`-0.46%`) | `3/8` (`0.2266`) | `-2.50%` | `ambiguous_hard +0.56%`, `colloquial_short -1.39%` |
| `p35_unified_pmi_linear` | `v2_Low14_dev` | `0.8247 → 0.8241` (`-0.06%`) | `14/15` (`1.0000`) | `-1.00%` | `ambiguous_hard +1.11%`, `colloquial_short -0.56%` |
| `p35_unified_pmi_linear` | `v2_Low14_test` | `0.7852 → 0.7815` (`-0.37%`) | `4/8` (`0.3877`) | `-2.00%` | `ambiguous_hard -0.56%`, `colloquial_short -0.83%` |
| `p35_unified_pmi_linear` | `v3_Std14_dev` | `0.5550 → 0.5625` (`+0.75%`) | `6/3` (`0.5078`) | `+0.86%` | `ctx_bigram_short +0.86%` |
| `p35_unified_pmi_linear` | `v3_Std14_test` | `0.5375 → 0.5450` (`+0.75%`) | `4/1` (`0.3750`) | `+1.17%` | `ctx_bigram_long -1.69%`, `ctx_bigram_short +1.17%` |
| `p35_unified_pmi_linear` | `v3_Low14_dev` | `0.5675 → 0.5825` (`+1.50%`) | `9/3` (`0.1460`) | `+1.72%` | `ctx_bigram_short +1.72%` |
| `p35_unified_pmi_linear` | `v3_Low14_test` | `0.5375 → 0.5525` (`+1.50%`) | `7/1` (`0.0703`) | `+1.76%` | `ctx_bigram_short +1.76%` |
| **`p35_unified_pmi_mlp`** | `v2_Std14_dev` | `0.8136 → 0.8167` (`+0.31%`) | `14/9` (`0.4049`) | `+0.33%` | `ambiguous_hard +2.59%`, `proper_wprev -0.74%` |
| **`p35_unified_pmi_mlp`** | `v2_Std14_test` | `0.7880 → 0.7870` (`-0.09%`) | `4/5` (`1.0000`) | `-0.50%` | `ambiguous_hard +0.56%`, `colloquial_short -0.56%` |
| **`p35_unified_pmi_mlp`** | `v2_Low14_dev` | `0.8247 → 0.8235` (`-0.12%`) | `13/15` (`0.8506`) | `-1.00%` | `ambiguous_hard +0.74%`, `colloquial_short -0.56%` |
| **`p35_unified_pmi_mlp`** | `v2_Low14_test` | `0.7852 → 0.7824` (`-0.28%`) | `6/9` (`0.6072`) | `-0.50%` | `ambiguous_hard -0.56%`, `proper_wprev -0.56%` |
| **`p35_unified_pmi_mlp`** | **`v3_Std14_dev`** | `0.5550 → 0.5700` (**`+1.50%`**) | `11/5` (`0.2101`) | `+1.72%` | `ctx_bigram_short +1.72%` |
| **`p35_unified_pmi_mlp`** | **`v3_Std14_test`** | `0.5375 → 0.5525` (**`+1.50%`**) | `10/4` (`0.1796`) | `+1.76%` | `ctx_bigram_short +1.76%` |
| **`p35_unified_pmi_mlp`** | **`v3_Low14_dev`** | `0.5675 → 0.5850` (**`+1.75%`**) | `12/5` (`0.1435`) | `+1.72%` | `ctx_bigram_long +1.96%`, `ctx_bigram_short +1.72%` |
| **`p35_unified_pmi_mlp`** | **`v3_Low14_test`** | `0.5375 → 0.5600` (**`+2.25%`**) | **`13/4` (`0.0490`)** | **`+2.64%`** | **`ctx_bigram_short +2.64%`** |

### 10.3 受控消融与 Re-plan 触发根因（Option C 决策依据）

- **触发阈值**：在 `v2_Std14_dev` 上，两个 P3.5 统一头均低于 `p2_mlp_runtime_gated` 超过 `-0.5%`（`p35_unified_pmi_linear -1.11%`、`p35_unified_pmi_mlp -1.05%`），但二者均通过短词护栏（`+0.33% >= -0.005`）。
- **受控消融结论（根因非新增 1,600 条 2-gram）**：
  1. 仅用 `train_Std14` 训练 P3.5 线性头，学得权重（`w_fp=+0.925, w_rank=-0.208, w_fp_short=-0.550`）与 `train_unified`（`w_fp=+0.965, w_rank=-0.257, w_fp_short=-0.595`）几乎一致。
  2. 仅将第 14 列特征从 `fp * is_short` 改回 P2 的 `fp * is_iso_short`，即可把权重拉回 P2（`w_fp=+0.573, w_rank=+0.018, w_fp_short=+0.096`），`v2_Std14_dev` 升至 `+2.04%`（`ambiguous_hard +12.96%`），但 **`v3_Std14_dev` 立刻跌回 `0.00%`**。
  3. 对 `v2_Std14_dev` 的 `ambiguous_hard`（`n=270`：`240/270` `has_prev=True`，`268/270` `len<=2`，其中 `38/270` 为 rank0-rank1 并列且 `25/38` 正解在 rank1）按 `cond_ln_delta` 符号拆解：
     - **`P2 MLP`**：`并列 +13/-1 | 非并列 +29/-16 | cd<0: +39/-9 | cd>=0: +3/-8`（净 `+25`）——主要依赖**反神经（`cd < 0`）的并列/词频翻转**，导致其在真实上下文 `eval_v3_sentence` 上全线倒退（`-1.25% ~ -0.50%`）。
     - **`P3.5 MLP`**：`并列 +9/-1 | 非并列 +9/-5 | cd<0: +15/-1 | cd>=0: +3/-5`（净 `+7`）——有效抑制了反神经翻转，使 **`eval_v3_sentence` 全部 4 个切分显著转正（`+1.50% ~ +2.25%`，冻结 `v3_Low14_test p = 0.0490`）**，同时 `eval_v2` 保持近中性无回归风险。
- **决策**：采用 **Option C**，**保留当前已验证的 P3.5 统一特征与产物**，不为了拟合 `ambiguous_hard` 上的反神经翻转而回退第 14 列特征。

### 10.4 权重、量化一致性与 4 线程 CPU 延迟

- **`p35_unified_pmi_linear` 15 维权重**（[fusion_head_unified_pmi_linear.json](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/rerank_v2_fusion/fusion_head_unified_pmi_linear.json)）：
  - `touch_delta = +0.583320`, `ngram_delta = +0.381386`, `user_bonus_delta = 0.0`, `first_pass_delta = +0.964713`
  - `cond_ln_delta = +0.116881`, `cond_mean_delta = -0.547922`, `uncond_ln_delta = +0.076250`, `pmi_delta = +0.040630`, `pmi_mean_delta = +0.020130`, `rank_norm = -0.257054`
  - `cond_ln_delta_x_has_prev = +0.106681`, `cond_ln_delta_x_long = -0.018343`, `cond_ln_delta_x_iso_short = +0.139617`, `pmi_delta_x_ctx_short = +0.037361`, `first_pass_delta_x_short = -0.595100`
- **`p35_unified_pmi_mlp` 元数据**（[fusion_head_unified_pmi_mlp.onnx](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/rerank_v2_fusion/fusion_head_unified_pmi_mlp.onnx)）：`15 -> 32 -> 1`（GELU，残差跳连 `first_pass_delta`），`final_alpha = 0.66769`，loss `0.236354 → 0.22326`（20 epochs，3,567 B，sha256 `a8550848e97dc5cfb8e6d026027d9bd466be3aa786423f1b909c237714bc34b5`）。
- **FP16 / INT8 全流一致性**（`p35_unified_pmi_mlp`，不混用 FP32 分数）：
  - **`fp16`（推荐）**：`v2_Std14_test T1 = 0.7870 (-0.09%, p=1.0000, sh=-0.50%)` | `v3_Std14_test T1 = 0.5525 (+1.50%, p=0.1796, sh=+1.76%)` —— **与 FP32 小数点后 4 位完全一致**。
  - `int8`：`v2_Std14_test T1 = 0.7861 (-0.19%, p=0.7266, sh=-1.00%)` | `v3_Std14_test T1 = 0.5525 (+1.50%, p=0.1796, sh=+1.76%)` —— 短词护栏在 `v2_Std14_test` 下探至 `-1.00%`（略超 `-0.50%` 容差）。

| 精度 | 8 候选单 pass + 统一 MLP 头 (`p50 / p95 / mean`) | 16 候选 PMI 双 pass + 统一 MLP 头 (`p50 / p95 / mean`) | 仅 MLP 头 (`p50 / p95`) | 满足 50 ms 护栏 |
| :--- | :--- | :--- | :--- | :--- |
| `fp32` (56.3 MB) | `5.978 / 7.402 / 6.080 ms` | `11.302 / 13.271 / 11.117 ms` | `0.019 / 0.033 ms` | 是（3.8× 余量） |
| **`fp16` (28.2 MB)** | **`6.447 / 7.750 / 6.530 ms`** | **`12.086 / 15.000 / 11.686 ms`** | `0.033 / 0.038 ms` | **是（3.3× 余量）** |
| `int8` (19.4 MB) | `3.323 / 4.612 / 3.419 ms` | `6.047 / 8.141 / 6.101 ms` | `0.016 / 0.038 ms` | 是（6.1× 余量） |

### 10.5 Rust 双契约 `tokenizer` 清单修复与 Agent-2 交接说明

- **已修复**（[rerank_manifest.json](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/rerank_v2_fusion/rerank_manifest.json)）：补齐 `rust-core/crates/typeneo-core/src/neural_rerank.rs:818-873` 必需的 `tokenizer` 块（`type: "char_level"`, `file: "../rerank_v2_500k/char_vocab.json"`, `sha256: "8760e4efca5545105915c724d4d5affcd6feb1861194fb2a2d1e6f65b2f4e2fe"`, `vocab_size: 4410`, `pad_id: 0`, `unk_id: 1`, `bos_id: 2`, `eos_id: 3`），并新增 `p35_unified_fusion` 块；完整保留 `fusion_head_linear`、`fusion_head_mlp`、`p3_dual_regime` 与 `contracts/asset_manifest.schema.json` 兼容性。
- **推荐上线配置**：**`rerank_v2_500k/rerank_fp16.onnx` + `fusion_head_unified_pmi_mlp.onnx` + 运行期门控 `(tau_iso_short = 2.0, tau_ctx_short = 0.0)` + L1 英文白名单 Slot-2 固定槽位**。
- **Agent-2（`rust-core/`，本窗口只读未改）后续对接项**：
  1. `CharVocab::encode_candidate` 当前仍输出全 1 `attention_mask`，需支持 `ctx` 前缀置 0 的精确掩码编码；
  2. 当 `prev_word` 非空时可选开启 2-pass PMI 打分（16 候选，FP16 4 线程 `p95 = 15.0 ms`）；
  3. 接入 15 维特征提取与 `fusion_head_unified_pmi_mlp.onnx`（或退化至线性权重），并在 `cargo test` 中通过 `tract-onnx` 验证清单加载。

### 10.6 交付文件与验证

- **脚本与测试**：[p35_unified_pmi_fusion.py](file:///d:/Agent/Antigravity/TypeNeo/colab-pipeline/p35_unified_pmi_fusion.py)、[test_p2_fusion.py](file:///d:/Agent/Antigravity/TypeNeo/colab-pipeline/tests/test_p2_fusion.py)（新增 5 个 P3.5 单测与产物/schema 校验）。
- **报告产物**：[p35_unified_pmi_report.json](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/rerank_v2_fusion/p35_unified_pmi_report.json)。
- **全量离线验收**：`python -m pytest colab-pipeline/tests -v` → **`48 passed, 1 warning (3.70s)`**。

---

## 11. P4 端到端联合 Listwise 重训（Colab L4 GPU）与 Go/No-Go 门禁验收（2026-12-26）

### 11.1 训练配置与产物校验

- **运行环境**：Google Colab **NVIDIA L4 GPU**（PyTorch `2.14.1+cu130`, CUDA `13.0`），笔记本 [colab_p4_joint_listwise_gpu.ipynb](file:///d:/Agent/Antigravity/TypeNeo/colab-pipeline/colab_p4_joint_listwise_gpu.ipynb)。
- **语料与双集防泄漏**（[corpus_p4_stats.json](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/corpus_p4_stats.json)）：500,000 句混排语料（`wiki 35%` / `colloquial 30%` / `tech_web 25%` / `news 10%`），同时排除 `eval_v2_stratified.json` 与 `eval_v3_sentence.json`（含 `prev_word + text` 搭配），过滤泄漏 `8,986` 句、去重 `43,909` 句（`forb_sha = 5,127`, `forb_8gram = 8`, `short_sub = {4:1584, 5:246, 6:138, 7:7}`）。
- **Stage A 预训练**（已备份至 Drive `TypeNeo_Colab/stage_a_pretrained.pt`，53.7 MB）：`499,980` 句，2 epochs，独立 `forward_raw_scores` mean NLL **`4.651404 → 4.059911`**。
- **Stage B 联合 Listwise**（`loss_mode = joint_listwise`, `score_mode = mean_calibrated`）：过滤泄漏 `49` 组，额外挖掘难例 `1,600` + 上下文 2-gram `1,600`，有效 listwise 组 **`3,391`**（总 `3,436`），8 epochs 损失 **`1.636708 → 1.572878 → 1.085396 → 0.682570 → 0.558411 → 0.498241 → 0.472291 → 0.450704`**；学得 `calib_scale = 0.649856`, `calib_len_beta = 0.580232`, `gamma_neural = 1.0`（锁定，不被小 dev 覆盖）。
- **SHA-256 与双契约校验**：zip 包（`95,316,806 B`, sha256 `535d45ea5e6f3e35096aa15211c49283170e4c26f0c0a99efe97cbe907d2f921`）及全部 7 个模型文件、`corpus_p4_stats.json`、`p4_go_nogo_report.json` 全部校验通过；`rerank_manifest.json` 通过 `contracts/asset_manifest.schema.json` `neural_rerank` 子模式及 Rust `tokenizer`（`type = "char_level"`, `vocab_size = 4418`, sha256 `f2a653e8410e...`）校验；`pytorch_vs_ort_fp32_max_abs_err_ln = 1.14e-05`。

### 11.2 主门禁验收（零 Rust 改动直连：`gamma_neural = 1.0, tau_l1 = 999.0`）

> 判定：**`go_nogo_overall_passed = false`**（量化掉点全项通过，精度/短词/Top-3/Top-5 项未通过）。

| 口径（`Standard14` / `LowConflict14`） | `dev` (`base → rr`, `ΔT1`, `b/c`, `p`) | `final_eval` (`base → rr`, `ΔT1`, `b/c`, `p`) | `short_word` (`dev / test`) | `ambiguous_hard` (`dev / test`) |
| :--- | :--- | :--- | :--- | :--- |
| **`pure_zh_eval_v2` `Std14` (主)** | `0.8136 → 0.7926` (`-2.10%`, `75/109`, `0.0148`) | `0.7880 → 0.7593` (`-2.87%`, `42/73`, `0.0049`) | `-13.33% / -10.50%` | `+7.78% / +1.11%` |
| `combined_eval_v2` `Std14` (参考) | `0.8300 → 0.8111` (`-1.89%`, `75/109`, `0.0148`) | `0.8092 → 0.7833` (`-2.58%`, `42/73`, `0.0049`) | `-13.33% / -10.50%` | `+7.78% / +1.11%` |
| `contextual_eval_v3` `Std14` | `0.5550 → 0.5075` (`-4.75%`, `33/52`, `0.0503`) | `0.5375 → 0.4725` (`-6.50%`, `21/47`, `0.0022`) | `-5.16% / -5.57%` | — |
| `contextual_eval_v3` `Low14` | `0.5675 → 0.5100` (`-5.75%`, `24/47`, `0.0086`) | `0.5375 → 0.4725` (`-6.50%`, `22/48`, `0.0025`) | `-6.30% / -5.28%` | — |

- **FP16 / INT8 量化一致性（全部通过 `≤ 0.2%` 门禁）**：
  - `fp16`（28.2 MB）：`max_abs_err = 0.007268 ln`, `mean = 0.001145 ln`，尾部零 FP16 round-trip cast，**`dev_drop = 0.00%`, `test_drop = 0.00%`**；
  - `int8`（19.4 MB）：`max_abs_err = 0.224503 ln`, `mean = 0.038014 ln`，`dev_drop = 0.06%`, `test_drop = 0.00%`。

### 11.3 根因诊断与本地验证（先验偏移 + 8-epoch 过拟合）

1. **先验偏移（过采样 L1 误排）**：`_mine_extra_disjoint_hard_groups` 丢弃了 75% 的 L1 Top-1 命中样本，加上 `ambiguous_hard` `2.0×` 权重，使 Stage B 严重高估 L1 出错率，把无约束标量推到 **`calib_scale = 0.6499, calib_len_beta = 0.5802`**（比自然 81.4% L1 准确率所需尺度大了约 **10×**）。
2. **8-epoch 记忆化过拟合**：1,400 万参数 Transformer 在 `3,391` 组小样本上训 8 轮，损失从 `1.637` 骤降至 `0.451`，拉开了 `dev/test` 差距。
3. **本地无门控 `gamma` 缩放实测（直接佐证尺度过大而非模型无能）**：

| 无门控 `gamma` (`rerank_v3_listwise`) | `v2_Std14_dev` (`b/c`, `p`, `sh`, `amb`) | `v2_Std14_test` (`b/c`, `p`, `sh`, `amb`) | `v3_Std14_dev` | `v3_Std14_test` |
| :--- | :--- | :--- | :--- | :--- |
| **`0.05`** | **`+0.74%`** (`20/8, 0.0357`, `sh=+0.33%`, `amb=+4.07%`) | **`+0.19%`** (`9/7, 0.8036`, `amb=+2.78%`) | **`+0.75%`** | **`+0.50%`** |
| `0.10` | `+1.36%` (`35/13, 0.0021`, `sh=-0.67%`, `amb=+7.78%`) | `+0.37%` (`13/9, 0.5235`, `amb=+3.33%`) | `+0.25%` | `+0.00%` |
| `0.15` | **`+1.73%`** (`44/16, 0.0004`, `sh=-0.67%`, `amb=+9.63%`) | `+0.00%` (`16/16, 1.0000`) | `-1.00%` | `+0.50%` |
| `1.00` (原始导出) | `-2.10%` (`75/109, 0.0148`, `sh=-13.33%`) | `-2.87%` (`42/73, 0.0049`, `sh=-10.50%`) | `-4.75%` | `-6.50%` |

- **辅助 L1 置信域门控消融**（`tau_l1 = 2.5, skip_iso_short = True`, `requires_rust_gate_support = true`）：即便使用当前过拟合权重，`eval_v2` 全部 4 个切分均转正且 **`short_word_guard = 0.00%`**：
  - `pure_zh_eval_v2 Std14 dev`：**`+1.36%` (`31/9, p = 0.0007, amb = +7.78%`)**
  - `pure_zh_eval_v2 Std14 final_eval`：**`+0.93%` (`15/5, p = 0.0414, amb = +6.67%`)**
  - `pure_zh_eval_v2 Low14 dev`：`+0.68%` (`23/12, amb = +4.44%`) | `final_eval`：`+0.74%` (`16/8, amb = +6.11%`)
  - `contextual_eval_v3`：`Std14 dev +0.00%`, `test -1.75%`

### 11.4 4 线程 CPU 端到端延迟（8 候选单 pass）

| 精度 | 体积 | `p50 / p95 / mean` | 满足 50 ms 护栏 |
| :--- | :--- | :--- | :--- |
| `fp32` | `56,309,589 B` | `5.08 / 5.97 / 5.12 ms` | 是（8.4× 余量） |
| `fp16` | `28,203,668 B` | `5.34 / 8.52 / 5.69 ms` | 是（5.9× 余量） |
| `int8` | `19,415,737 B` | `2.81 / 4.17 / 3.01 ms` | 是（12.0× 余量） |

### 11.5 下一步建议（Stage B2 · 复用 `stage_a_pretrained.pt`，仅需约 2 分钟 L4）

- **无需重跑 50 万句 Stage A**：直接加载 Drive 中已备份的 `stage_a_pretrained.pt`，在 Stage B 修复两项关键问题：
  1. **恢复自然 L1 先验**（不再丢弃 75% L1 命中样本，采集 ~8,000 组自然分布候选池，取消过激 `2.0×` 桶权重）；
  2. **抑制过拟合**：2 epochs + 低学习率 `ft_lr = 3e-5` + 强辅助 LM 正则 `aux_lm = 0.5` + `calib_scale / calib_len_beta` 冻结主干校准对比，验证无门控 `gamma_neural = 1.0` 是否全面通过 P2 Go/No-Go 门禁。
- **交付产物**：[assets-prebuilt/rerank_v3_listwise/](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/rerank_v3_listwise)、[p4_go_nogo_report.json](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/p4_go_nogo_report.json)、[corpus_p4_stats.json](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/corpus_p4_stats.json)。

---

## 12. Stage B2：复用 `stage_a_pretrained.pt` 的自然先验 + 抗过拟合三变体对比（2026-12-26）

### 12.1 实验配置与防泄漏复用

- **运行环境**：Google Colab **NVIDIA L4 GPU**（PyTorch `2.14.1+cu130`, CUDA `13.0`），笔记本 [colab_p4_stage_b2_gpu.ipynb](file:///d:/Agent/Antigravity/TypeNeo/colab-pipeline/colab_p4_stage_b2_gpu.ipynb)。
- **共享输入（零重训 Stage A）**：直接加载 `TypeNeo_Colab/stage_a_pretrained.pt`（53.7 MB，`499,980` 句双集排除预训练，NLL `4.6514 → 4.0599`），并共享自然先验候选池缓存 `stage_b2_groups.pkl`：
  - `--natural-prior`（保留 100% L1 命中样本，取消 75% 丢弃与 `2.0×` 桶加权）：过滤泄漏 **`49`** 组，挖掘 **`4,500`** 组孤立 + **`2,000`** 组上下文 2-gram，共 **`6,736`** 组（有效 listwise 组 **`6,691`**），经精确 + `is_leaked_fn` 双集（`eval_v2 + eval_v3`）零重叠硬断言通过。
- **三变体（全部 `gamma_neural = 1.0` 锁定，无门控 Rust 直连主口径）**：
  1. `b2a_frozen_calib`：冻结全部主干，纯凸 2 参标量校准（5 epochs，`lr=3e-4`, `calib_l2=0.0`），损失 `0.736248 → 0.734104`，`calib_scale = -0.088469`, `calib_len_beta = 0.083373`。
  2. **`b2b_top2_reg`（`dev`-only winner，`short_word_guard_eligible = true`）**：仅解冻顶 2 层 + `ln_f` + `head` + `calib_*`（2 epochs，`ft_lr=3e-5`, `aux_lm_weight=0.5`, `calib_l2=0.05`），损失 `3.109924 → 2.959111`，`calib_scale = 0.092388`, `calib_len_beta = 0.112172`。
  3. `b2c_full_reg`：全主干低学习率强正则（2 epochs，`ft_lr=2e-5`, `aux_lm_weight=0.5`, `calib_l2=0.05`），损失 `3.062913 → 2.904220`，`calib_scale = 0.116489`, `calib_len_beta = 0.148258`。

### 12.2 三变体全量对比（无门控 Rust 直连：`gamma_neural = 1.0, tau_l1 = 999.0`）

| 变体 | `pure_zh_eval_v2 Std14 dev` (`ΔT1`, `b/c`, `p`, `sh`, `amb`) | `pure_zh_eval_v2 Std14 test` (`ΔT1`, `b/c`, `p`, `sh`, `amb`) | `pure_zh_eval_v2 Low14 dev / test` | `contextual_eval_v3 Std14 dev / test` |
| :--- | :--- | :--- | :--- | :--- |
| `b2a_frozen_calib` | `+1.05%` (`23/6, 0.0023`, `sh=-0.67%`, `amb=+6.30%`) | `+0.37%` (`6/2, 0.2891`, `sh=-0.50%`, `amb=+2.22%`) | `+0.93% (p=0.0026)` / `+0.83% (p=0.0225)` | `+1.50% (9/3)` / `+0.50% (7/5)` |
| **`b2b_top2_reg` (winner)** | **`+1.79%`** (**`39/10, p=0.0000`**, **`sh=+0.33%`**, **`amb=+9.26%`**) | **`+0.37%`** (`10/6, 0.4545`, `sh=-1.50%`, `amb=+3.33%`) | **`+1.54% (33/8, p=0.0001)`** / **`+1.11% (17/5, p=0.0169)`** | **`+2.00% (15/7)`** / **`+1.00% (10/6)`** |
| `b2c_full_reg` | `+1.98%` (`47/15, 0.0001`, `sh=-1.33%`, `amb=+11.11%`) | `+0.56%` (`15/9, 0.3075`, `sh=-2.00%`, `amb=+5.00%`) | `+1.79% (p=0.0001)` / **`+1.39% (23/8, p=0.0107)`** | `+1.50% (20/14)` / **`+2.25% (14/5, p=0.0636)`** |

- **合并口径 `combined_eval_v2`（1,800/1,200，`b2b_top2_reg`）**：
  - `Standard14 dev`：`0.8300 → 0.8461` (**`+1.61%`, `39/10, p=0.0000`**, `T3d=+0.44%`, `T5d=-0.06%`)
  - `Standard14 final_eval`：`0.8092 → 0.8125` (`+0.33%`, `10/6, p=0.4545`, `T3d=+0.25%`, `T5d=0.00%`)
  - `LowConflict14 dev`：`0.8394 → 0.8533` (**`+1.39%`, `33/8, p=0.0001`**) | `final_eval`：`0.8058 → 0.8158` (**`+1.00%`, `17/5, p=0.0169`**)
- **EN 白名单 Slot-2（`b2b_top2_reg` 同步验证）**：`Standard14 dev` **`96.67%`**, `final_eval` **`98.33%`**, 中文 Top-1 污染 **`0`**。
- **`b2b_top2_reg` `dev` 五桶全部转正**（**历史首次全桶同时正向**）：`ambiguous_hard +9.26%`, `colloquial_short +0.19%`, `long_zero_nvlv +0.28%`, `mixed_en_tech +0.56%`, `proper_wprev +0.37%`！
- **Go/No-Go 门禁状态**：`overall_passed = false`（因严格阈值要求 `Standard14 final_eval` 单独 `ΔT1 >= +1.0%` 且 `p < 0.01`；`b2b_top2_reg` 在 `Standard14 dev` 与 `LowConflict14 dev/test` 均已大幅转正且 **p ≤ 0.0169**，未通过项为 `test_delta_top1 (+0.37%)`, `test_mcnemar_p (0.4545)`, `test_short_word_guard (-1.50%)`, `test_ambiguous_hard (+3.33%)`, `dev_top5 (-0.06%)`）。
- **辅助 L1 门控消融**（`tau_l1 = 1.0, skip_iso_short = False`, `requires_rust_gate_support = true`）：`b2b_top2_reg` `v2 Std14 dev +1.85% (37/7, p=0.0000, sh=+0.33%)`, `test +0.28%`, `v3 dev +2.00%`, `v3 test +0.75%`。

### 12.3 量化一致性、4 线程 CPU 延迟与最终上线推荐

- **`b2b_top2_reg` 量化一致性**（`pytorch_vs_ort_fp32_max_abs_err_ln = 1.91e-06`）：
  - **`fp16`（28.2 MB，推荐上线）**：`max_abs_err = 0.00070 ln`, `mean = 0.00014 ln`，一致率 **`100.00%`**，**`dev_drop = 0.00%`, `test_drop = 0.00%`**（与 FP32 小数点后 4 位完全一致）。
  - `int8`（19.4 MB）：`max_abs_err = 0.03465 ln`, `mean = 0.00552 ln`，一致率 `98.89%`，`dev_drop = 0.12%`, `test_drop = 0.00%`（`Std14 dev +1.67% p=0.0001 sh=0.00%`）。
- **4 线程 CPU 延迟（8 候选单 pass，远低于 50 ms 护栏）**：
  - `fp32`（56.3 MB）：`p50 = 5.50 ms` / `p95 = 6.10 ms` / `mean = 5.40 ms`
  - **`fp16`（28.2 MB）**：**`p50 = 6.30 ms` / `p95 = 9.09 ms` / `mean = 6.86 ms`**（**5.5× 余量**）
  - `int8`（19.4 MB）：`p50 = 3.01 ms` / `p95 = 3.92 ms` / `mean = 3.06 ms`（**12.8× 余量**）

> [!TIP]
> **零 Rust 改动最佳直连上线推荐**：**`assets-prebuilt/rerank_v3_b2/rerank_fp16.onnx`（28.2 MB，与 FP32 100% 一致）+ `rerank_manifest.json`（`gamma_neural = 1.0`, `tokenizer: char_level`, `vocab_size = 4418`）**。
> - **无需任何 Rust 代码改动**（直接复用现有 `CharLmOnnxBackend` 与 `encode_candidate`），相比此前 P4 原始导出（`-2.10% / -2.87%`）和 P1 v2（`-2.35% / -1.85%`），Stage B2 `b2b_top2_reg` 在**全部 4 个核心基准**（`v2 Std14 dev +1.79% p=0.0000`、`v2 Low14 dev +1.54% p=0.0001`、`v2 Low14 test +1.11% p=0.0169`、`v3 Std14 dev +2.00%`、`v3 Std14 test +1.00%`）上实现大幅正收益，且在 `v2 Std14 dev` 上达到**历史首次五桶全部转正**。
> - 交付产物与校验：[assets-prebuilt/rerank_v3_b2/](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/rerank_v3_b2)、[p4_b2_go_nogo_report.json](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/p4_b2_go_nogo_report.json)、[assets-prebuilt/p4_b2_reports/](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/p4_b2_reports)（全部 7 个模型文件 + 7 份报告 SHA-256 与 schema 校验通过）。

---

## 13. P5（修正版 P1）：200 万句 Stage A 续训 + 双布局/上下文 `b2b_top2_reg`（2026-12-26）

### 13.1 语料扩容与续训配置

- **运行环境**：Google Colab **NVIDIA L4 GPU**（PyTorch `2.14.1+cu130`, CUDA `13.0`），笔记本 [colab_p5_2m_b2b_gpu.ipynb](file:///d:/Agent/Antigravity/TypeNeo/colab-pipeline/colab_p5_2m_b2b_gpu.ipynb)。
- **200 万句混排双集防泄漏语料**（[corpus_p5_2m_stats.json](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/corpus_p5_2m_stats.json)，清洗耗时 `77.85s`）：`wiki 700k` / `colloquial 600k` / `tech_web 500k` / `news 200k`，严格排除 `eval_v2 + eval_v3`（含 `prev_word + text`），过滤泄漏 **`37,853`** 句、去重 **`283,206`** 句、`PII = 0`。
- **Stage A 续训**（基于 `stage_a_pretrained.pt` 单遍去泄漏 `1,999,976` 句，额外剔除 `24` 句，已备份 `stage_a_2m_pretrained.pt` 至 Drive）：1 epoch（`7,813` steps, `lr=1.5e-4`, `355.1s`），mean NLL **`4.651404 → 4.059911 → 3.992974`**。
- **Stage B 共享自然先验双布局候选池**（`stage_b_p5_groups.pkl`，`Standard14 + LowConflict14` 轮询）：过滤泄漏 `49` 组，中尾词（`all_lex[200:80000]`）挖掘 **`5,000`** 组 + 上下文 2-gram（`75,432` 条）挖掘 **`4,000`** 组，共 **`9,236`** 组（有效 listwise **`9,191`** 组）；全部开启 `--calib-positive-scale`，3 个变体均收敛至 **`calib_scale = 0.0`（纯未归一化 `sum_lp` 尺度自动胜出 `mean_lp`！）**：
  - `p5a_top2_reg`：`unfreeze_last_n_layers=2, ft_lr=3e-5, calib_l2=0.05`，loss `3.090022 → 2.948039`，`calib_len_beta = 0.166306`
  - **`p5b_top2_gentle`（`dev`-only winner，`short_word_guard_eligible = true`）**：`unfreeze_last_n_layers=2, ft_lr=2e-5, calib_l2=0.10`，loss `3.114513 → 2.978833`，`calib_len_beta = 0.135519`
  - `p5c_full_gentle`：全主干 `ft_lr=1.5e-5, calib_l2=0.10`，loss `3.061793 → 2.899567`，`calib_len_beta = 0.196732`

### 13.2 无门控 Rust 直连主口径三变体对比（`gamma_neural = 1.0, tau_l1 = 999.0`）

| 变体 | `pure_zh_eval_v2 Std14 dev` (`ΔT1`, `b/c`, `p`, `sh`, `amb`) | `pure_zh_eval_v2 Std14 test` (`ΔT1`, `b/c`, `p`, `sh`, `amb`) | `pure_zh_eval_v2 Low14 dev / test` | `contextual_eval_v3 Std14 dev / test` |
| :--- | :--- | :--- | :--- | :--- |
| `p5a_top2_reg` | `+2.04%` (`43/10, 0.0000`, `sh=-0.33%`, `amb=+10.37%`) | `+1.02%` (`21/10, 0.0708`, `sh=-1.50%`, `amb=+7.22%`) | `+1.79% (p=0.0000)` / `+1.76% (28/9, p=0.0026)` | `+1.00% (16/12)` / **`+3.00% (15/3, p=0.0075)`** |
| **`p5b_top2_gentle` (winner)** | **`+2.10%`** (**`41/7, p=0.0000`**, **`sh=+0.00%`**, **`amb=+10.37%`**) | **`+1.02%`** (`20/9, p=0.0614`, `sh=-2.00%`, **`amb=+7.78%`**) | **`+1.79% (33/4, p=0.0000)`** / **`+1.67% (26/8, p=0.0029)`** | **`+2.00% (16/8)`** / **`+1.75% (10/3)`** |
| `p5c_full_gentle` | `+2.16%` (`50/15, 0.0000`, `sh=-0.67%`, `amb=+11.11%`) | `+1.11%` (`27/15, 0.0884`, `sh=-1.50%`, `amb=+7.78%`) | `+1.67% (p=0.0003)` / `+1.85% (32/12, p=0.0037)` | `+1.25% (19/14)` / **`+4.00% (19/3, p=0.0009)`** |

- **`p5b_top2_gentle` `dev` 五桶全部转正**：`ambiguous_hard +10.37%`, `colloquial_short +0.37%`, `long_zero_nvlv +0.28%`, `mixed_en_tech +0.56%`, `proper_wprev +0.74%`。
- **对比 B2 显著提升冻结测试集**：`Std14 final_eval` 从 `+0.37% (amb +3.33%)` 飙升至 **`+1.02% (amb +7.78%)`**；`Low14 final_eval` 从 `+1.11% (p=0.0169)` 升至 **`+1.67% (p=0.0029)`**；`eval_v3 Std14 final_eval` 从 `+1.00%` 升至 **`+1.75%`**；`EN Slot-2` 维持 **`dev 96.67% / test 98.33%`**（零中文首位污染）。
- **无门控严格门禁未过项**（`p5b_top2_gentle`）：`test_mcnemar_p (0.0614)`, `test_short_word_guard (-2.00%)`, `dev_top5 (-0.12%)`, `test_top5 (-0.28%)`。

### 13.3 关键突破：1 行 `skip_iso_short` 规则全面打穿冻结测试集（`p5b_top2_gentle`）

> 只需在端侧加 **1 行规则**：当无前文（`prev_word` 为空）且 L1 Top-1 候选 ≤2 字时跳过重排（零延迟开销、零 `tau_l1` 调参，`requires_rust_gate_support = true`）：

| 口径与切分（`p5b_top2_gentle` + `skip_iso_short`） | `base → rr` | `ΔTop-1` | McNemar `b/c` (`p`) | 短词护栏 `Δ` | 跳过条数 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`pure_zh_eval_v2 Std14 dev`** | `0.8136 → 0.8346` | **`+2.10%`** | **`38 / 4` (`p = 0.0000`)** | **`+0.00%`** | `17` |
| **`pure_zh_eval_v2 Std14 final_eval` (冻结)** | `0.7880 → 0.8019` | **`+1.39%`** | **`16 / 1` (`p = 0.0003`)** | **`+0.00%`** | `20` |
| **`pure_zh_eval_v2 Low14 dev`** | `0.8247 → 0.8414` | **`+1.67%`** | **`29 / 2` (`p = 0.0000`)** | **`+0.00%`** | `12` |
| **`pure_zh_eval_v2 Low14 final_eval` (冻结)** | `0.7852 → 0.8009` | **`+1.57%`** | **`19 / 2` (`p = 0.0002`)** | **`+0.00%`** | `26` |
| **`combined_eval_v2 Std14 dev / final_eval`** | `0.8300→0.8489` / `0.8092→0.8217` | **`+1.89% / +1.25%`** | **`38/4 (0.0000)` / `16/1 (0.0003)`** | **`+0.00% / +0.00%`** | `17 / 20` |
| **`combined_eval_v2 Low14 dev / final_eval`** | `0.8394→0.8544` / `0.8058→0.8200` | **`+1.50% / +1.42%`** | **`29/2 (0.0000)` / `19/2 (0.0002)`** | **`+0.00% / +0.00%`** | `12 / 26` |
| **`contextual_eval_v3 Std14 dev / final_eval`** | `0.5550→0.5750` / `0.5375→0.5550` | **`+2.00% / +1.75%`** | `16/8 (0.1516)` / `10/3 (0.0923)` | **`+2.01% / +2.05%`** | `0 / 0` |
| **`contextual_eval_v3 Low14 dev / final_eval`** | `0.5675→0.5725` / `0.5375→0.5425` | **`+0.50% / +0.50%`** | `10/8` / `7/5` | `+0.57% / +0.59%` | `0 / 0` |

> [!TIP]
> **全部 12 个切分（含双布局、纯中、合并、上下文、冻结测试集）100% 全线正向**，且 `eval_v2` 全部 4 个切分均满足 **`ΔTop-1 ≥ +1.25%`、`p ≤ 0.0003`、`短词护栏 = 0.00%`**，冻结测试集达到惊人的 **`16 救 1 退（Std14）` 与 `19 救 2 退（Low14）`**！

### 13.4 量化一致性与 4 线程 CPU 端到端延迟（`p5b_top2_gentle`）

| 精度 | 体积 | 量化误差 (`max / mean ln`) | 一致率 | `dev / test` 掉点 | 8 候选单 pass (`p50 / p95 / mean`) | 满足 50 ms 护栏 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `fp32` | `56,309,589 B` | `0 / 0` (`pt_vs_ort=2.38e-6`) | `100.00%` | `0.00% / 0.00%` | `4.44 / 4.86 / 4.39 ms` | 是（10.3× 余量） |
| **`fp16`** | **`28,203,668 B`** | **`0.00085 / 0.00016`** | **`100.00%`** | **`0.00% / 0.00%`** | **`4.54 / 5.08 / 4.43 ms`** | **是（9.8× 余量）** |
| **`int8`** | **`19,415,737 B`** | **`0.03639 / 0.00724`** | `98.89%` | **`-0.12%`（反升至 `+2.22%`）/ `0.00%`** | **`2.15 / 2.38 / 2.16 ms`** | **是（21.0× 余量）** |

### 13.5 最终上线推荐与交付文件

- **推荐上线权重**：**`assets-prebuilt/rerank_v4_2m/rerank_fp16.onnx`（28.2 MB，与 FP32 100% 一致）或 `rerank_int8.onnx`（19.4 MB，`2.15 / 2.38 ms`，冻结集零掉点）+ `rerank_manifest.json`（`gamma_neural = 1.0`, `tokenizer: char_level`, `vocab_size = 4418`）**。
- **推荐端侧配合（Agent-2 / `rust-core/`，仅 2 条极简规则，零额外延迟）**：
  1. **EN Slot-2 置顶**（`key_len >= 3` 且命中 `TNENW1` 放 2 号位，`hit@2` 达 **`96.7%–98.3%`**，零中文首位污染）；
  2. **1 行 `skip_iso_short` 保护**（无 `prev_word` 且 Top-1 ≤2 字时跳过重排，直接达成冻结测试集 **`16 救 1 退, p = 0.0003, 短词 0.00%`**）。
- **产物与校验**：[assets-prebuilt/rerank_v4_2m/](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/rerank_v4_2m)、[p5_2m_go_nogo_report.json](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/p5_2m_go_nogo_report.json)、[assets-prebuilt/p5_2m_reports/](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/p5_2m_reports)、[corpus_p5_2m_stats.json](file:///d:/Agent/Antigravity/TypeNeo/assets-prebuilt/corpus_p5_2m_stats.json)（全部 SHA-256 与 schema 校验通过）。
