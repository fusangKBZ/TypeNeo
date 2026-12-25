# TypeNeo 多 Agent 并行开发架构与施工路线图（Wave 0 分项冻结定稿版）

> **最高设计原则**：**一切以极致打字手感、高准确率与零误操作为第一优先级**。本路线图全面取消 APK 与端侧模型体积硬上限，所有词库、语言模型与神经精排规模均作为**首批参考候选配置**而非发版门槛；已 100% 吸收《Wave 0 冻结前复审意见》的全部 5 项接口前决定、核心版准确率底线与 4 处施工交接，**无需重排 5 周计划，按分项冻结即刻启动 Wave 0**。

### 文档体系、裁决顺位与实际路径映射

若下游文档或原型演示与上游裁决存在出入，**一律以顺位靠前者为准**：

| 裁决顺位 | 逻辑文档名 | 仓库实际文件路径 | 角色定位 |
| :---: | :--- | :--- | :--- |
| **①** | `typeneo_core_engineering_tables.md` | `typeneo_wave_0_p0.md` | Wave 0 冻结 `C-1` 至 `C-6` 的唯一语义裁决底表 |
| **②** | `typeneo_14key_dev_plan.md` | `typeneo_14_wave_0.md` | 全系统开发方案（架构、算法、交互、隐私与验收标准） |
| **③** | `typeneo_multi_agent_execution_plan.md` | `typeneo_agent_wave_0.md` | **本路线图** · 多 Agent 编组、契约冻结清单与 WBS 任务卡 |
| **④** | `typeneo_iflytek_14key.html` | `typeneo_14_wave_0-v2.html` | UI 与交互视觉原型（模拟服务与演示数据量不计产品缺陷） |
| **⑤** | 冻结契约与真源规范 | `contracts/`（含 `rust_ime_core.udl`、`ime_ui_ports.kt`、`ai_ports.kt`、`IAiWorkerService.aidl`、`asset_manifest.schema.json`、`xiaohe_syllable_table.json`、`binary_format_spec.md`、`pref_ports.kt`） | `C-1` 至 `C-6` 冻结接口、410 音节表与二进制字节级规范 |
| **⑥** | 确定性黄金样本 | `test-fixtures/golden_sample/`（`ranking_fixtures.json`、`interaction_fixtures.json`） | 排序确定性 + 交互状态机双类黄金样本 |

---

## 一、高内聚低耦合架构与 6 份分项冻结契约清单（`C-1` 至 `C-6`）

采用**六角架构（Ports & Adapters）+ 严格目录所有权隔离**。Wave 0（Day 1–3）先冻结已无争议基线（全新独立工程 `com.typeneo.ime`、直启 `com.typeneo.ime.host.TypeNeoImeService`、首轮引擎独立可用、完整候选优先、双目标隔离、无模型体积门槛；`W1-00` 裁剪为 `N/A (全新独立工程，不保留旧工程兼容)`）并补齐全部 5 项接口前决定后冻结 **6 份只读契约（`C-1` 至 `C-6`）**、两类黄金小样本与全套 Mock Stubs；后续各线严格面向契约并行施工，禁止私自修改签名。

```text
                       +----------------------------------------------------+
                       |        Wave 0: 6 份冻结只读契约 (C-1 ~ C-6)         |
                       | (独立句柄+finish_commit UDL / 目标解耦+PendingIntent |
                       |  UI / 先选后滤AI+ASR / Pipe-EOF AIDL / 双类黄金样本  |
                       |  / 策略合成+restore_id协调器)                       |
                       +-------------------------+--------------------------+
                                                 | 全部 Agent 仅面向契约编程
      +--------------+--------------+------------+--+--------------+--------------+
      v              v              v               v              v              v
  [Agent-1]      [Agent-2]      [Agent-3]       [Agent-4]      [Agent-5]      [Agent-6]
 Colab 算法     Rust L1 内核   IME宿主/键盘/     子面板/三仓/    BYOK/ASR/      4视图设置页/
 (L1-L4漏斗)   (首轮+可关精排)  语音/联想/守卫    大爆炸/双目标   离线进程/生态   跨模块E2E QA
```

### 1.1 6 份冻结契约交接细则（100% 闭合 Wave 0 冻结前 5 项决定）

| 契约编号 | 契约文件 | 解耦双方 | 冻结必含接口与不可变语义约束 |
| :--- | :--- | :--- | :--- |
| **C-1** | `contracts/rust_ime_core.udl` | Agent-2 (Rust L1) $\leftrightarrow$ Agent-3 / 4 / 5 / 6 | **① 双目标独立引擎句柄与批次快照**：为 `HostEditor` 与 `AskPanel` 分配独立句柄；解码方法（`push_key`/`pop_key`/`redecode`/`restore_snapshot`/`lock_syllable`/`pin_char`/`clear_temp_filter`/`unlock_slot`/`unlock_all`）统一携带 **`prev_word: string?`**（光标跳转/外部编辑时覆盖内部 `w_prev`）；支持 `PhysicalKey(char)`、`SoftKeyTouch`、`readable_source_mask`、`allow_en_whitelist`；`CandidateItem.is_en_whitelist` 允许奇数尾键显式点选消费 `[0, N)` 且不污染 `default_candidate_id`；全部打分统一 `ln` 语义；保留同 `input_rev` 最近 2 批并支持 `on_rerank_batch` / `cancel_rerank`；<br/>**② 锁音/钉字与防碎词/池隔离打分**：`enumerate_valid_syllables(slot)`、`lock_syllable`、`pin_char`、`clear_temp_filter`、`unlock_slot`、`unlock_all`；采用去 `/m` 按音节加权 `UserBonus` + `w_prev` ($k_0=1$) + $\mathbb{I}[f_{\text{uni}}>0]\cdot\Delta_{\text{len}}(w_k)$，Top-8 完整池内外严格隔离；<br/>**③ 两阶段提交、乐观区间与累积校准**：`prepare_commit -> CommitPlan`；宿主写入后调 5 参 **`finish_commit(commit_id, WriteResult, written_range, range_confidence, monotonic_ts_ms)`**（`RangeConfidence: Optimistic / Verified / Unknown`，乐观起点取 `min(selStart, selEnd)`）；支持 **`reconcile_commit_range(commit_id, verified_range, upgrade_prior_optimistic, monotonic_ts_ms)`** 与 **`reconcile_commit_ranges_up_to`** 处理宿主合并 `onUpdateSelection()` 回调；<br/>**④ 多笔逐词 `WordSeg` 3s 回滚队列与触控统一 3s 结算**：按 `(commit_id, seg_idx)` 去重；局部受损或普通插入中止处罚并取消正向学习与触点；<br/>**⑤ 词库分片、按 `import_id` 取消、导出快照句柄与 `restore_id` 准备**：`import_dict(import_id, ...)` 与 `cancel_dict_import(import_id)`；`acquire_export_snapshot() -> ExportSnapshotHandle` + `export_tnbak_from_snapshot(...)`；`export_hotwords(engine_scope, limit)`；`prepare_restore_tnbak` 写入 staging。 |
| **C-2** | `contracts/ime_ui_ports.kt` | Agent-3 (IME宿主/键盘/顶栏/语音) $\leftrightarrow$ Agent-4 (子面板) / Agent-5 / Agent-6 | **① 面板与输入目标解耦 + IME 窗口焦点铁律**：`InputTarget (HostEditor / AskPanel)` 独立于子面板；IME 窗口保持 **`FLAG_NOT_FOCUSABLE`**（绝不抢占宿主焦点），`AskPanel` 通过 **`AskBufferPort`** 维护内存 `Editable`/缓冲与自绘光标；强类型左闭右开区间 `KeyRange / SlotRange / Utf16Range / GraphemeCount`；<br/>**② 统一 `PendingInputIntent`、`WriteOutcome` 与累积校准**：快速空格/标点/上滑/切英/切面板共用一次性意图；`WriteOutcome` 含 `RangeConfidence`（起点 `min(selStart, selEnd)`）与合并 `onUpdateSelection` 累积校准规范；<br/>**③ 读写抽象与防 ANR**：`MAX_DRAFT_READ_CHARS = 4_000` 硬上限保护 `getDraftWithScope`；`deleteGraphemesBefore`（禁读框直走宿主安全删除）；所有编辑入口必发 `onExternalOrManualEdit` 中止旧语音等待；<br/>**④ 能力交集、权限代理与独立存储端口**：`InputCapabilityPolicy` 含 `allowEnWhitelist` 与 `readableSourceMask`；`PermissionProxyPort` 声明 `SYSTEM_ALERT_WINDOW` 须走 `ACTION_MANAGE_OVERLAY_PERMISSION`（适配 Android 14+ BAL）；`PhraseStorePort` 增加 **`withReadSnapshotLock`**；`ClipboardStorePort`/`PhraseStorePort` 由 Agent-0 `storage/` 实现。 |
| **C-3** | `contracts/ai_ports.kt` | Agent-3 / 4 (语音/改写/问AI) $\leftrightarrow$ Agent-5 (AI/ASR 网关与脱敏) | **① 3 场景独立路由、音频归属权（`AudioCaptureMode`）与热词先选后滤**：显式 `Unconfigured` 解绑、纯离线不越界；`AsrRouterPort.startSession` 返回 **`AsrSessionHandle(route, captureMode, pcmSinkPipe, supportsPostReleaseBatchFallback)`**；`OFFLINE_SENSEVOICE`/`CLOUD_ASR` 使用 **`IME_PIPE_PCM`**（`:ime` 单方采音写 `pcmSinkPipe`），`SYSTEM_ASR` 使用 **`SYSTEM_OWNED_MIC`**（`pcmSinkPipe == null`，禁开 `AudioRecord` 防 Android `< 13` / OEM 争抢麦克风）；严禁会话中途从云端实时回退 `SystemNativeAsr`，松手后批量回退仅用已缓冲 PCM 提交离线或云端并重滤热词；新增 `reportDroppedFrames`；<br/>**② 可撤销凭据交接与改端点重授权**：删除清凭据、`migrateLegacyCredential`、`requiresEndpointReauth`、`probeProvider`；<br/>**③ 语音 5 终态控制与统一脱敏出口**：`PrivacySanitizerPort`（强制含 `bank` vs 可选规则）。 |
| **C-4** | `contracts/IAiWorkerService.aidl` | `:ime` 主进程 $\leftrightarrow$ `:ai_worker` 独立进程 | **单向 `ParcelFileDescriptor` 管道 + `EOF` 及三大强制跨进程不变量**：<br/>① **本地 `readPipeFd` 必关铁律**：`openAsrSession(...)` 返回后 `:ime` 必须立即 `close()` 自身本地 `readPipeFd` 副本（防 64 KB 缓冲满死锁而非收 `EPIPE`）；<br/>② **非阻塞 Binder 铁律**：`:ime` 严禁在主线程调用同步 Binder（`openAsrSession` / `runOfflinePolish` / `pushWorkerConfig` / `getWorkerState`），`:ai_worker` 严禁在 `openAsrSession` 的 Binder 线程阻塞等待模型加载；<br/>③ **`oneway` cancel 墓碑铁律**：`:ai_worker` 维护有界已取消 `(voiceTxnId, captureId)` 墓碑集合防乱序 FD 泄漏或 `active_count` 错乱；<br/>定义 `openAsrSession`、`reportDroppedFrames`、`finishAudioDeadline`、`cancelAsrSession`、`runOfflinePolish`、`pushWorkerConfig`、`getWorkerState`、`shutdownNow`。 |
| **C-5** | `contracts/asset_manifest.schema.json` + `xiaohe_syllable_table.json` + `binary_format_spec.md` + `test-fixtures/golden_sample/` | Agent-1 (Colab 产物) $\leftrightarrow$ Agent-2 (Rust 加载器) | 冻结小端字节序、64B 通用头、`TNDAT1`（2B ASCII 键）、`TNGM1`（`ln` / `log10` 乘 `LN_10`）、`TNSHD1`、`TNENW1`（双布局 14 键预索引）、`TNBAK1`（Argon2id+AES-256-GCM+TLV）字节级规范；冻结 410 规范音节表（含 410 展示拼音 + 411 反向映射含 `"lo"`）；<br/>**两类严格 RFC 8259 黄金样本**：① `ranking_fixtures.json`（含 `scoring_log_base: "ln"`、`RK-03` 12 字 24 键长句、`RK-03b` `w_prev`、`RK-04` 白名单次选与 `expected_score_terms` 骨架）；② `interaction_fixtures.json`（`IX-01`~`IX-06`，含奇数尾键英文白名单隔离与合并选区累积校准/反向选区 `min(selStart, selEnd)`）。 |
| **C-6** | `contracts/pref_ports.kt` | **Agent-0（持久化 + 恢复协调实现）** $\leftrightarrow$ Agent-2 / 3 / 4 / 5 / 6 | **单一写入入口 + 策略合成次序 + `pref_rev`**：新增 **`enWhitelistOn`（默认 `true`）**、**`hotwordToCloudAsrOn`（默认 `false`）**、**`autoFallbackOn`（默认 `false`）** 独立开关；<br/>**跨库单提交点恢复协调（`BackupCoordinator`）**：分配唯一 `restore_id`，导出时联合持有 Rust `ExportSnapshotHandle` 与 `PhraseStorePort.withReadSnapshotLock`；恢复时双边 staging 校验后原子落盘 **`active_restore.json`**。 |

---

## 二、多 Agent 编组与全仓库无死角 `CODEOWNERS`

| Agent 编号 | 角色定位 | 独占代码与构建目录（零空档、零重叠） | 独立测试与单测归属 |
| :--- | :--- | :--- | :--- |
| **Agent-0** | 架构总控、公共接线、独立存储层与恢复协调官 | `contracts/`, `test-fixtures/golden_sample/`, `app/.../di/`（含 `C-6` PrefStore + **`BackupCoordinator`**）, **`app/src/main/java/com/typeneo/storage/`**（独立数据层 `PhraseStore` / `ClipboardStore`，实现 `C-2` 存储端口）, `app/src/main/AndroidManifest.xml`, 根/模块 `build.gradle.kts`, `settings.gradle.kts`, `app/src/main/res/`, `Cargo.toml`, `scripts/`, `.github/workflows/`（旧工程 `com.typefree.ime` 薄代理与 `LegacyMigrator`：`N/A (全新独立工程，不保留旧工程兼容)`） | CI 门禁 + `C-6` 策略合成/恢复指针单测 + `storage/` 快照锁与 staging 单测 + **`W3-03` 总汇总人** |
| **Agent-1** | Colab 数据、大模型与 L1–L4 漏斗评测专家 | `colab-pipeline/`, `assets-prebuilt/` | Google Colab + `typeneo_core_py` L1–L4 漏斗汇总（与 Agent-2 汇总 Agent-3/6 提供的设备端时间线） |
| **Agent-2** | Rust L1 解码内核、词库与精排引擎专家 | `rust-core/`（Cargo Workspace：拆分纯 `crates/core`、Android `crates/uniffi` 与 Linux `crates/python-binding` 及全部 Rust 单测/`criterion`） | 桌面 `cargo test` + 排序/交互双类黄金样本读分 $< 10^{-5}$ + `criterion` 回归 |
| **Agent-3** | IME 代理委托、双模式键盘、联想与 5 气泡语音专家 | `app/.../ime/host/`（`TypeNeoImeServiceDelegate.kt`, `PermissionProxyActivity.kt`）, `ime/keyboard/`, `ime/topbar/`（含 `SuffixSuggester.kt`）, `ime/voice/`（含 `:ime` `AudioRecorder` + `AudioCaptureMode` + Pipe 推流 + `VoiceSessionTxn`）, `ime/guard/` 及配套 `src/test/` | Android 模拟器 + `MockImeEngine` / `MockAsrRouter` + 手势/状态机单测 + **与 Agent-6 采集设备端时间线** |
| **Agent-4** | 等高子面板、剪贴板/大爆炸 UI 与悬浮胶囊专家 | `app/.../ime/panels/`（消费 `C-2` `PhraseStorePort` / `ClipboardStorePort`；不含存储实现，含三仓剪贴板 UI、大爆炸、改写、双目标问 AI `AskBufferPort`）, `app/.../ime/capsule/` 及配套 `src/test/` | `PanelPreviewActivity` + `MockAiGateway` + 双目标不串写/排版保真单测 |
| **Agent-5** | L3 AI/ASR 网关、离线进程与本机生态专家 | `app/.../ai/`, `app/.../worker/`（Pipe `EOF` 消费 + 引用计数回收）, `app/.../dict/` 及配套 `src/test/` | JUnit + MockWebServer + AIDL 管道 `EOF`/背压/断连压测 |
| **Agent-6** | 4 视图防截断设置页与跨模块端到端 QA 专家 | `app/.../settings/`, `app/src/androidTest/` | $1.3\times$ 大字号截断检测 + 跨模块 E2E + **与 Agent-3 采集设备端时间线/首屏与三段延迟** |

---

## 三、核心优先的 5 周并行排期（拆清 D1–3 与 D4–8，严格对齐 D26 硬截止）

### 3.1 严格 5 列并行排期表（Week 1 – Week 5）

| 轨道 | Week 1 (D1–D7) · **D1–3 冻结 + D4–8 小样本骨架接线** | Week 2 (D8–D14) · **D9 双文件 + D13 两端 + D14 真首轮 Alpha** | Week 3 (D15–D21) | Week 4 (D22–D28) · **M2 D26 硬截止（D27–28 缓冲）** | Week 5 (D29–D35) · **M3 D35 三决策发布** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Agent-0<br/>总控/恢复** | **D1–3**：`W0-01` 全新工程 `com.typeneo.ime` 脚手架 + `W0-02` 冻结 `C-1`~`C-6`/双类黄金样本/Mock + `W0-03` CI；**D4–7**：牵头 **`W0-04`** 二进制解析骨架与小样本打通 Android–Rust–`finish_commit` | D8 收口 `W0-04` + ~~`W1-00`~~（`N/A (全新独立工程，不保留旧工程兼容)`）+ `storage/` 独立存储实现 + **M1 (D14) 真实首轮上真机** | `BackupCoordinator`（`restore_id` + `ExportSnapshotHandle`/`withReadSnapshotLock` + `active_restore.json`）+ 回归测试 | **M2 (D26)** 进阶闭环合拢（精排挂可关闭开关；D27–28 缓冲） | **`W3-03`（总汇总人）**真机三段延迟 + **M3 (D35)** 三决策发布 |
| **Agent-1<br/>Colab算法** | `A1-01` $20\text{--}30$ 万词建设目标 + 2k–5k 英文白名单原料 + 同文本重编码布局碰撞矩阵 | `A1-02` (**D9 硬截止**) 同步编译交付 **`TNDAT1` + `TNGM1` + `TNENW1`**（双布局 14 键预索引）+ 映射与预期读分 | `A1-03` 搭好 L1–L4 四层漏斗，**产出无精排基线 + 分桶 `Top8_full - Top1_full` 上限** | `A1-04` (D26) 隔离集训练候选权重（开发集统一 $\Delta\text{Top1}$ 选型）；`A1-05`（弹性）细胞/热词清单与纯合成验证 | `W3-04` 汇总设备时间线 + 独立终评集 $\Delta\text{Top1}$/快速空格主表/单项消融 |
| **Agent-2<br/>Rust L1** | D4–7 `A2-01` 音节表/`PhysicalKey`/热区 + 参与 **`W0-04`** 二进制解析与小样本接线 | `A2-02` (依 `A1-02`, **D13 硬截止**) 独立目标句柄 + `prev_word` + `TNENW1` 英文白名单次选 + `default_candidate_id` + 去 `/m` `UserBonus` + 精排池隔离 + `finish_commit`/`reconcile_commit_range` + 交付 `.so` 与 Wheel | `A2-04` 逐词 `WordSeg` 多笔 3s 回滚队列与触控统一 3s 结算 + `A2-05b` 固定小权重加载器 | `A2-05a` (D26) `restore_id` staging 备份 + `A2-03` 按 `import_id` 取消转换器（`.bdict` 弹性）+ `A2-05b` (D26) 接真权重 | `W3-02` ARM 推理调优 + **5min预热+30min观测**内存阻断压测 |
| **Agent-3<br/>宿主/键盘** | D4–7 `A3-01` Service 委托/`PermissionProxy`/14&26 键 + 参与 **`W0-04`** 小样本接线 | `A3-02` 顶栏/双侧快照/统一 `PendingInputIntent`/5 参 `finish_commit` + `reconcile_commit_range`/交集策略 + `A3-03` 防误报 `@`/`.` 与精准节流 | `A3-04` 5 气泡（最近中心/`AudioCaptureMode` + Pipe `EOF` + `readPipeFd.close()`/ASR 3s 截止+4s LLM/5终态/全入口 `Interrupted`/分屏降级） | (D26) 接入个人学习、精排开关与 **1 条完整真实 BYOK/ASR 路由**联调 | **`W3-03` 配合 + 采集设备端时间线（供 `A1-03`/`W3-04`）** + `W3-01` |
| **Agent-4<br/>子面板** | D4–7 `A4-01` 123/符号/表情/Grapheme 光标/三仓剪贴板 UI（消费 `C-2` `ClipboardStorePort`，**全程继承 `InputTarget`**） | `A4-02` 大爆炸（保排版/边缘驻留持续滚）+ `A4-03` $4\times 3$ 菜单（`SoundPool`；消费 `C-2` `PhraseStorePort`） | `A4-04` 改写（`MAX_DRAFT_READ_CHARS`/哈希校验）+ 双目标「问 AI」（`FLAG_NOT_FOCUSABLE` + `AskBufferPort`/邮箱网址默认空追问 + 恢复重算） | (D26) 真实 BYOK/脱敏与 `A2-05a`/`BackupCoordinator` 短语 UI 联调；悬浮胶囊弹性 | 展开收起与停靠键盘一致性收口 |
| **Agent-5<br/>AI/离线** | D4–7 `A5-01` 统一 `PrivacySanitizer`（强制含 `bank` vs 可选）+ `A5-02` 3 场景网关（先选后滤/可撤销 `credRef`/改端点重授权） | `A5-03` 通讯录（`SOURCE_LOCAL_ONLY`）/App 扫描 + `ContextProvider` | `A5-04`（仅依 `C-4` 先做 Pipe `EOF` 消费/取消/断连/引用计数回收） | (D26) 热词先选后滤联调（依 `A2-04`/`A5-03`）+ 外置下载 + **1 条完整真实 BYOK/ASR**联调 | `W3-03` 弱网/断网/超时/`:ai_worker` 强杀压测 |
| **Agent-6<br/>设置/QA** | D4–7 `A6-01` 防截断组件 + $1.3\times$ 大字号自动化审计 | `A6-02` View 1–3（已选 vs 实际生效、显式未配置、改端点重授权弹窗、分项测速） | `A6-03`（依 Mock 先完界面/异常/取消态）View 4 全量 UI | (D26) `A6-03` 与真实 `A2-03`/`A2-04`/`A2-05a`/`BackupCoordinator` 联调 + G-1~G-3 `androidTest` | **`W3-01` 全量 E2E + 与 Agent-3 采集设备端时间线** + 升级终审 |

---

## 四、细化任务拆分清单（WBS 派单卡与跨模块黄金验收）

### Wave 0：原服务薄代理、6 契约冻结与 D4–8 小样本骨架接线（Day 1 – Day 8）

| 任务 ID | 负责 Agent | 任务内容 | 验收标准（DoD） |
| :--- | :--- | :--- | :--- |
| **W0-01** | Agent-0 | **全新工程包名与清理范围拍板（D1–3）**：`applicationId` 与 `namespace` 直接使用 **`com.typeneo.ime`**，IME 服务直接使用 **`com.typeneo.ime.host.TypeNeoImeService`**（不保留旧工程 `com.typefree.ime` 薄代理）；清理无障碍、数组/皮肤导入与底栏占位 | Manifest 零无障碍与 `QUERY_ALL_PACKAGES`，声明 `RECORD_AUDIO` 与 `<queries>`，直启 `TypeNeoImeService` |
| **W0-02** | Agent-0 | **分项冻结 `C-1` ~ `C-6`、两类黄金小样本与 Mock（D1–3）**：冻结 6 份契约（含 1.1 全部决定），产出 `test-fixtures/golden_sample/`（排序确定性样本 + 交互状态机样本，含 `ni zd da/fa uf me` 分支 A/B 与 `dp`/`ff`/`fw`/`uh`/`rf gs vi ng`）与全套 Mock，实现 `C-6` `PrefStore` 持久化与同步桥 | 全部模块脱离真实后端可独立编译运行；Agent-1/2/3 签字确认双类黄金样本零歧义 |
| **W0-03** | Agent-0 | **体验优先 CI 门禁搭建（D1–3）**：配置 `cargo test` + `ktlint` + Android Assemble + 权限审计 + 黄金样本读分 $< 10^{-5}$ + Criterion 回归（目标 $\le 5\text{ ms}$、$5\text{--}8\text{ ms}$ 审查告警、$> 8\text{ ms}$ 阻断）+ **非阻断式体积趋势报表** | PR 自动运行门禁，文件大小永不阻断构建 |
| **W0-04** | **Agent-0 + Agent-2 + Agent-3** | **固定小样本与二进制解析器骨架接线（D4–8，从 `W0-02` 独立拆出）**：在 D9 正式资产就绪前，依据 `contracts/binary_format_spec.md` 与 `golden_sample/` 提前验证 `TNDAT1` / `TNGM1` / `TNENW1` 二进制解析器骨架（含 `rust-core/` Cargo Workspace 拆分），并打通 Android 软键 $\to$ `PendingInputIntent` $\to$ Rust UniFFI 解码 $\to$ 宿主写入 $\to$ 5 参 `finish_commit` + `reconcile_commit_range` 与双目标句柄切换 | D8 桌面通过 `TNDAT1`/`TNGM1`/`TNENW1` 最小二进制往返解析测试，真机/模拟器跑通小样本打字与 `finish_commit` 四态桩测试 |

---

### Wave 1：真实首轮引擎与核心打字闭环（Day 4 – Day 14，达成 M1 D14 Alpha）

| 任务 ID | 负责 Agent | 任务内容 | 开发启动依赖 / 验收联调依赖 | 验收标准（DoD） |
| :--- | :--- | :--- | :--- | :--- |
| **W1-00** | Agent-0 | `N/A (全新独立工程，不保留旧工程兼容)` — 已裁剪 `LegacyMigrator.kt` 与 `com.typefree.ime` 薄代理入口，无需旧版 Rime / 凭据 / 剪贴板迁移 | N/A | N/A (全新独立工程，不保留旧工程兼容) |
| **A1-01** | Agent-1 | `01_corpus_and_dict.ipynb`：推进 $20\text{--}30$ 万词语料建设目标，精选 **2k–5k 高频英文白名单（`TNENW1` 原料）**，引用 `contracts/xiaohe_syllable_table.json` 产出词典原料与同文本重编码碰撞矩阵 | 开发：C-5 | 无乱码/非法拼音，覆盖率、英文白名单与碰撞矩阵自洽 |
| **A1-02** | Agent-1 | `02_kenlm_to_tngm1.ipynb`（**D9 硬截止**）：依 `contracts/binary_format_spec.md` 同步编译交付 **`TNDAT1` + `TNGM1` + `TNENW1`**（双布局 14 键预索引），附同版词表、音节 ID 映射、资源版本并回填 `ranking_fixtures.json` 的 `expected_score_terms` 黄金预期读分（统一 `ln`） | 开发：A1-01, C-5 | `A2-02` 可直接加载，双端黄金样本读分误差 $< 10^{-5}$ |
| **A2-01** | Agent-2 | `crates/core`（`xiaohe_table.rs` + `touch_model.rs`）+ `crates/python-binding/`：引用 `xiaohe_syllable_table.json` 410 音节表、显式 `PhysicalKey(char)`、分场景热区与满 3s 统一结算的 EMA 暂存结构 | 开发：C-1 | 物理键单敲 `n` 绝不出 `b`；取消/无痕零入账 |
| **A2-02** | Agent-2 | `overlay_trie.rs` + `en_whitelist.rs` + `tngm_lm.rs` + `decoder.rs` + `crates/uniffi/`（**D13 硬截止**）：读三文件（`TNGM1` `*_log10` 加载乘 `LN_10` 转 `ln`）；实现独立目标句柄、`prev_word` 同步覆盖、`default_candidate_id` 与无解 `None`、**`TNENW1` 14 键预索引英文白名单次选分支（不污染完整中文默认）**、**去 `/m` 按音节加权 `UserBonus` + `w_prev` + 已学长词偏置**、**精排池内外隔离**、5 参 `finish_commit` + `reconcile_commit_range` / `reconcile_commit_ranges_up_to`；交付 `.so` 与 `typeneo_core_py` Wheel | 开发：A2-01, **A1-02**, C-5 | 排序+交互双类黄金样本（`RK-01~04` + `IX-01~06`）$100\%$ 通过；桌面 Criterion 目标 $\le 5\text{ ms}$ |
| **A3-01** | Agent-3 | `TypeNeoImeServiceDelegate.kt` + `PermissionProxyActivity.kt`（`SYSTEM_ALERT_WINDOW` 走 `ACTION_MANAGE_OVERLAY_PERMISSION` 适配 Android 14+ BAL）+ `KeyboardCanvasView.kt`：14/26 键自绘（预留常驻栏宽、外层气泡、Shift 连续双击/长按/解除重置/自动大写、普通框 Grapheme 删除与禁读框宿主安全删除、空格横滑按 Grapheme 移动） | 开发：C-2, C-6 | 键中心输入中途零横移；暴露 `PermissionProxyPort` |
| **A3-02** | Agent-3 | `TopBarStateMachine.kt` + `EditorGuard.kt`：统一 **`PendingInputIntent`** + 手势期快照托管 + **5 参 `finish_commit` 与合并 `onUpdateSelection` `reconcile_commit_range` 回传** + 交集策略（含 `allowEnWhitelist` 与 `readableSourceMask`）+ 临时读音浮层 | 开发：C-1, C-2, C-6 | 刚钉字立刻点逗号不丢标点不留尾键；合并选区校准与敏感框零越界 |
| **A3-03** | Agent-3 | `ime/topbar/SuffixSuggester.kt`：表二 2.3 收紧防误报规则（普通框对 `head` 判缩写并排除 `^v\d+$`、`URI` 框豁免 `x.com`/`g.cn`/`t.co`、移除普通框 $\ge 4$ 字母宽松放行消灭 `meeting.`/`ok.`/`Hello.`、撤回 `wait..`）+ 物理键悬浮条 | 开发：C-2, C-6 | **精准节流 DoD**：联想未展示且无触发符时后缀模块零新增 `getTextBeforeCursor` 调用 |
| **A4-01** | Agent-4 | 基础面板（`123` / `符` / 表情 / Grapheme 光标标文首文末 / 三仓剪贴板 UI 消费 `C-2` `ClipboardStorePort`），全部继承发起 `InputTarget` | 开发：C-2 | 切面板绝不重置 `InputTarget`；受限框光标逐按钮控权且复制禁入历史 |
| **A4-02** | Agent-4 | `BigBangPanel.kt`：阅读顺序连续区间、原文偏移保换行空格、**边缘驻留帧循环持续自动滚动（松手即停）** | 开发：C-2 | 多行含空格文本全选复制 $100\%$ 保原排版 |
| **A4-03** | Agent-4 | $4\times 3$ 快捷菜单（12 细线 SVG、`SoundPool` + `VibrationEffect`；短语管理 UI 消费 Agent-0 `storage/` 实现的 `C-2` `PhraseStorePort`） | 开发：C-2, C-6 | 12 项与 `C-6` 双向同步，不持有存储实现 |
| **A5-01** | Agent-5 | `ai/PrivacySanitizer.kt`：强制（含 `bank`）vs 可选规则，作为云端文本唯一出口，返回真实脱敏请求体 | 开发：C-3 | $50+$ 边界用例通过，无正则回溯卡死 |
| **A5-02** | Agent-5 | `ByokGateway.kt` + `AsrRouter.kt`：3 场景独立路由（显式 `Unconfigured`）、**热词先选引擎再过滤（回退重滤）**、可撤销 `credRef` 迁移、删供应商清凭据、**改 `baseUrl` 测速与正式请求均须重授权**、分项测速 | 开发：C-3, C-6 | MockWebServer 验证取消/超时/重授权/先选后滤与离线不越界 |
| **A5-03** | Agent-5 | `LocalEcoScanner.kt`（通讯录永久打标 `SOURCE_LOCAL_ONLY`）+ `ContextProvider.kt`（`FullText / PartialSnippet / Unreadable`） | 开发：C-1, C-2, C-3 | 通讯录热词对云端/系统 ASR 导出为空集 |
| **A6-01** | Agent-6 | 防截断设置组件库 + $1.3\times$ 大字号自动化截图审计脚本 | 开发：C-2 | 零文字纵向裁切 |
| **A6-02** | Agent-6 | View 1–3（已选 vs 实际生效、显式未配置、纯离线不可用提示、改端点重授权确认弹窗、自定义含 ASR、分项测速卡、零静默下载） | 开发：A6-01, C-3, C-6 | 全部读写走 `C-6` |

> **★ 里程碑 M1（Day 14 · 真实首轮真机 Alpha）**：真实 `TNDAT1` + `TNGM1` + `TNENW1` + 真实 Rust 首轮引擎真机盲打，验收黄金纠错分支 A/B、奇数尾码、英文原生行为、密码框硬隔离与防误报 `@`/`.` 联想。

---

### Wave 2：进阶闭环与可开关精排（Day 15 – Day 28，**M2 D26 硬截止**，D27–28 缓冲）

| 任务 ID | 负责 Agent | 任务内容 | 开发依赖 / 联调依赖 | 验收标准（DoD） |
| :--- | :--- | :--- | :--- | :--- |
| **A1-03** | Agent-1 | `04_funnel_benchmark.ipynb`：搭好 L1–L4 四层评测漏斗，产出**无精排基线**与分桶精排理论上限 **`Top8_full - Top1_full`**（含非高斯噪声；**L1 UI 首屏与真实时间线由 Agent-3 + Agent-6 提供，Agent-1 + Agent-2 汇总**） | 开发：A2-02, M1<br/>**时间线协同：Agent-3, Agent-6** | 输出完整无精排基线与 `Top8_full - Top1_full` 诊断表 |
| **A1-04** | Agent-1 | `03_rerank_train.ipynb`（**D26 交付候选权重或延后通知**）：隔离训练/难例/开发/终评集，训练参考 $6\times 384$ 与更大候选精排，导出清单自描述权重与浮点参考 | 开发：A1-03 | 在**开发集**上按统一分母 $\Delta\text{Top1}$ 选型（预先锁定短词退化容忍度与样本量） |
| **A1-05** | Agent-1 | **精选细胞/热词清单（弹性项，零真实个人数据）**：打包细胞与增量热词清单；个人偏置验证仅允许纯合成数据 | 开发：A1-02 | 符合 `C-5`，零真实用户数据出设备 |
| **A2-03** | Agent-2 | `dict_importer.rs`（**D26**）：核心解析 `.scel` / `.dict.yaml` / `.txt` / `.csv`（`.bdict` 弹性）；支持 **`import_id` 精准取消（`cancel_dict_import(import_id)`）**、限单文件与展开量、进度/编码与冲突处理、临时目录原子切换 | 开发：A2-02 | 万词 `.scel` $< 1.5\text{ s}$，中断不损原库 |
| **A2-04** | Agent-2 | `user_dict.rs` + `personal_stats.rs`（**D26**）：逐词 `WordSeg` 多笔 3s 回滚队列、**触控样本统一满 3s 且资格有效才合入 EMA**（支持跨笔连续删回）、独立次数晋升、局部修改取消正学习且不误罚、逐词 `source_flags`/`allowed_flows` 继承最严限制 | 开发：A2-02 | 内存 LRU $< 0.3\text{ ms}$；G-3 误罚率 $0\%$ 且不照常晋升；跨笔连续回删 $100\%$ 准确 |
| **A2-05a** | Agent-2 | `backup_crypto.rs`（**D26**）：`TNBAK1`（`Argon2id` + `AES-256-GCM` + TLV）；提供 **`ExportSnapshotHandle`** 与 **`export_tnbak_from_snapshot`**；配合 Agent-0 **`BackupCoordinator`** 与 `storage/PhraseStorePort.withReadSnapshotLock` 实现 `restore_id` 两阶段 staging 准备与按 `active_restore.json` 读取 | 开发：A2-04, C-5<br/>**联调：Agent-0 (`BackupCoordinator` & `storage/`), C-6** | 错口令拒绝率 $100\%$；提交指针前后模拟强杀重启，两库代次 $100\%$ 一致、重复恢复不重复合并 |
| **A2-05b** | Agent-2 | `neural_rerank.rs`（**D26**）：Week 3 用极小固定权重提前开发 `ONNX Runtime`/`MNN`/`llama.cpp` 加载器、单目标 Last-Wins 队列、**精排池内外隔离**、开关/取消/$>50\text{ ms}$ 暂停释放缓存与首轮回退 | 开发：A2-02, C-5<br/>**联调：A1-04（可缺席）** | 三段分开验收：① 固定样本双端 $< 10^{-5}$；② 真实量化 vs 浮点损失；③ 真机 $\Delta\text{Top1}$ 与延迟（缺席保留首轮） |
| **A3-04** | Agent-3 | `VoiceOverlayView.kt` + `VoiceSessionTxn.kt` + `onComputeInsets`（**D26**）：最近中心单选、全链路语言联动、遵循 `C-3` **`AudioCaptureMode`**（`IME_PIPE_PCM` 单方采音写 Pipe+`EOF` 且立即 `close()` 本地 `readPipeFd` vs `SYSTEM_OWNED_MIC` 禁开 `AudioRecord` 防 Android `< 13` 争抢）、非阻塞 Binder、**松手语义与 5 终态互斥**（不支持 Composing 仅最终写一次；ASR $3\text{ s}$ 截止不自动上屏中间片段；$4\text{ s}$ LLM 从 `asr_final_ready_ms` 计；**含首枚中文软键入栈在内的全编辑入口触发 `Interrupted`**）、分屏降级 | 开发：C-2, C-3, C-4, C-6<br/>**联调：A5-02（与 Agent-5 联调完整 1 条真实 ASR+后处理路由）** | 5 终态 $100\%$ 互斥；宿主零跳动；无 64 KB 管道死锁；迟到响应零覆盖 |
| **A4-04** | Agent-4 | 极简改写（`MAX_DRAFT_READ_CHARS = 4_000` 防 ANR、**空草稿与选区邻近上下文均校验哈希 + `editVersion` + `policy_rev`**、失效仅提供光标插入/复制、修复 `selectionStart == 0` 误落末尾）+ 双目标「问 AI」（**IME 保持 `FLAG_NOT_FOCUSABLE` + `AskBufferPort` 内存缓冲与自绘光标**、**邮箱/网址框默认空追问框**、普通收起恢复时重算批次与同步顶栏、新对话独立 `conversation_id` 作废旧回调）；悬浮胶囊弹性 | 开发：C-2, C-3, C-6<br/>**联调：A5-02, A3-02** | 原文变更零盲覆盖；不抢宿主焦点；追问恢复可用且全功能绝不串写宿主 |
| **A5-04** | Agent-5 | `:ai_worker` 独立进程（**消费 `ParcelFileDescriptor` 管道至 `EOF`、非阻塞 Binder 线程异步加载模型、维护有界 `oneway` cancel `(voiceTxnId, captureId)` 墓碑集合**、上报缺口、断连、引用计数回收）+ `ModelDownloader`（显式下载，零静默）+ `HotwordSyncWorker` + 离线+云端顺句提示 | **开发：仅依 C-4 先行启动**<br/>**热词联调：A2-04, A5-03** | 强杀 `:ai_worker` 时 `:ime` 零中断；`EOF` 尾帧零丢失；乱序取消零 FD 泄漏；`LOCAL_ONLY` 热词零泄漏 |
| **A6-03** | Agent-6 | View 4（分片清单与独立卸载、学习/排序双开关、分页词条/搭配/观察池、`.tnbak` 覆盖/合并与崩溃恢复提示、SAF 转存导入支持 `.scel`/`.yaml`/`.txt`/`.csv`，`.bdict` 标弹性） | **Week 3 开发：依 C-1/C-6 Mock 完 UI/异常/取消**<br/>**Week 4 (D26) 联调：A2-03, A2-04, A2-05a, BackupCoordinator** | 全量打通真实 Rust 与跨库恢复协调器，大字号零截断 |

> **★ 里程碑 M2（Day 26 硬截止，D27–28 缓冲）**：接入多笔逐词 3s 回滚、5 气泡 Composing 语音（Pipe `EOF` + 5 终态）、**1 条完整真实 BYOK/ASR 路由**（在同一设备端到端分别验收 ① ASR 识别成功、② 文本后处理成功、③ 系统回退可观测）、双目标问 AI 与 `restore_id` 跨库迁移；精排加载器挂可关闭开关进入终评。

---

### Wave 3：跨模块黄金验收、精确性能/内存压测与 M3 三决策发布（Day 29 – Day 35）

#### 必过 3 条跨模块用户可见黄金用例（合入 `W3-01`）
| 用例 | 期望用户可见结果 | 责任联调 |
| :--- | :--- | :--- |
| **G-1 · 高频前缀压过整句 + 钉字 + 立刻点逗号** | 哪怕高频前缀「你在」分高于整句，钉「发」后立刻点逗号 `,`（即使新版首轮尚未到达）$\to$ 经 `PendingInputIntent` 只输出一次**「你在发什么，」**，余键为 $0$，不复用旧局部批次 | A2-02, A3-01, A3-02 |
| **G-2 · 追问切展开/数字/符号 & 收起恢复不串写宿主** | 追问框中文编码切展开候选、`123` 或 `符` 点选返回、以及收起再重开追问 $\to$ 内容**仅进入追问框且候选可用**；仅点「上屏到宿主」才写外部草稿 | A3-02, A4-01, A4-04 |
| **G-3 · 「小河，」连删两次 & 3s 跨笔连续回删** | 提交「小河」后加逗号再连删两次 $\to$ 剩**「小」**，绝不处罚「小河」且取消其本次正向学习与触点；0.0s 提「小河」0.5s 提「天气」2s 内连续删完两词 $\to$ 两笔均撤销且触点不入账 | A2-04, A3-01 |

| 任务 ID | 负责 Agent | 任务内容 | 验收标准（DoD） |
| :--- | :--- | :--- | :--- |
| **W3-01** | Agent-6 + Agent-3 | **全量黄金与跨模块 E2E 回归**：G-1/G-2/G-3 + 奇数尾码（点/上滑/切英/切数）+ 密码/PIN 框零偷读零入历史 + 5 气泡 5 终态（含首枚软键入栈 `Interrupted`）+ `@`/`.` 防误报全集（含 `meeting.`）+ 大爆炸保排版与边缘驻留滚 + `restore_id` 跨库中断恢复 + 4 视图设置页 + **1 条完整真实 BYOK/ASR（识别成功 + 后处理成功 + 回退可观测）**（旧工程兼容：`N/A (全新独立工程，不保留旧工程兼容)`） | 全部核心与隐私场景通过率 **$100\%$**，每项附真机证据 |
| **W3-02** | Agent-2 + Agent-0 | **端侧推理与可判定内存压测**：统一 **5 分钟预热 + 30 分钟连续高强度观测窗口**，分别记录 `:ime`（含精排）与 `:ai_worker` 匿名页、`mmap`、总 PSS、峰值与任务后恢复稳态值 | **发版阻断条件**：30 分钟稳态期匿名 PSS 净增长超过基线容忍上限（如 $> 15\text{ MB}$ 或持续单调上涨）、触发 LMK 强杀、或导入/备份/`:ai_worker` 结束后 60 秒未回落至稳态区间 |
| **W3-03** | **Agent-0（汇总人）** + Agent-3 + Agent-5 | **真机三段延迟与刷新率压测**：中端 ARM64 真机连续打字 $30$ 分钟、反复切框与触发语音/AI/精排 | ① 视觉反馈：$60\text{ Hz}$/$120\text{ Hz}$ 分报渲染完成、首个可用帧与错过帧率，目标 **$P99 \le 16\text{ ms}$**；② 首轮数据就绪：桌面 Criterion 目标 $\le 5\text{ ms}$、$5\text{--}8\text{ ms}$ 审查、$> 8\text{ ms}$ 阻断；真机 **$P95 \le 5\text{ ms}$、$P99 \le 8\text{ ms}$**（实际首帧按刷新率另报）；③ 异步精排：真机 **$P95 \le 15\text{ ms}$、$P99 \le 25\text{ ms}$**（$> 50\text{ ms}$ 暂停跳过释缓存），另报实际替换率与未生效原因 |
| **W3-04** | **Agent-1 + Agent-2（汇总）** + **Agent-3 + Agent-6（采设备时间线）** | **核心版底线与独立终评集 L1–L4 消融终验**：在独立终评集上核算关闭精排时的同布局核心准确率底线；并对个人词频、个人 Bigram、触控热区、神经精排做单项对照与累加报告 | 精排按统一分母 $\Delta\text{Top1}$ + 预先锁定的配对显著性判据（McNemar / Bootstrap $p < 0.05$）；`PendingInputIntent` 快速空格按「该次空格最终实际提交是否正确」出主表（另报按下可见正确率与等待耗时，不剔除超时/未提交样本） |

### 4.1 M3（Day 35）三项独立发布决策表与故障归属（无文件大小门槛）

| 发布决策 | 必须达标的完整判定依据 | 未达标处置与故障归属 |
| :--- | :--- | :--- |
| **决策 A · 核心 RC 是否发布** | ① **核心准确率底线独立达标**：同布局基线、语料与触点轨迹下，关闭精排时整段 Top-1 / Top-3 / Top-8、高频短词退化上限与 KSPC 独立过线；<br/>② 核心功能与 G-1~G-3、多笔逐词 3s 回滚、双目标隔离、隐私矩阵、**完整 1 条真实 BYOK/ASR（分别验收识别成功、后处理成功、系统回退可观测）**、4 视图设置页、`restore_id` 跨库备份 $100\%$ 达标（旧工程兼容：`N/A (全新独立工程，不保留旧工程兼容)`）；<br/>③ 核心资源完好、关闭精排无崩溃/泄漏且视觉与首轮延迟达标。**彻底不含任何文件大小门槛**。 | 核心功能失败、核心准确率未过底线、核心必需资源损坏或关闭精排仍泄漏/崩溃，**阻断决策 A** 并列出阻塞任务 ID；弹性延期项（`.bdict`、额外预设、低冲突默认推荐、`A1-05`、Qwen 0.8B 离线净写、悬浮胶囊）不阻塞 A。 |
| **决策 B · 神经精排是否默认启用** | 同一首轮候选池 + 独立终评集按统一分母 $\Delta\text{Top1}$ 与预先锁定的配对显著性判据达标，快速空格主表与短词退化未超容忍度，真机精排延迟（$P95 \le 15\text{ ms}$ / $P99 \le 25\text{ ms}$）与内存均达标。 | 仅可选精排权重缺席、异常、收益不明或性能未达标（且能彻底禁用不影响首轮）时，**阻断决策 B** 并默认关闭精排以首轮独立发版；**缺席项标为「不适用」，绝不计作通过**。 |
| **决策 C · 资源体积仅趋势观察** | APK、词库、语言模型（首批参考 $20\text{--}40\text{ MB}$）与运行库体积仅输出趋势报表。 | **仅文件大小超出参考区间绝不阻断 A 或 B**。 |

---

## 五、多 Agent 并行协作防冲突 SOP

1. **Worktree + 分支隔离与每日集成**：6 条业务线分别在 `feat/a1-colab` 至 `feat/a6-settings-qa` 开发，Agent-0 每日定时合入 `integration` 跑构建与单测，接口偏差不超过 $24$ 小时。
2. **契约变更熔断（Contract RFC）**：禁止业务 Agent 直接修改 `contracts/`；缺字段提交简短 RFC 给 Agent-0 统一升级版本与 Mock 后全员 rebase。
3. **最小必要上下文派单（含 UI 原型片段）**：派单注入 ① 对应契约与 `typeneo_core_engineering_tables.md` 相关表项；② 独占目录代码树；③ 任务卡 DoD；④ **凡涉及 UI/交互的任务，附带 `typeneo_iflytek_14key.html` 对应片段与交互说明**。
4. **体验优先自动化 CI 门禁**：
   * **强阻断**：权限审计（禁无障碍与 `QUERY_ALL_PACKAGES`）、排序+交互双类黄金样本双端读分 $< 10^{-5}$、核心状态机与隐私熔断单测、桌面 Criterion 首轮回归（$> 8\text{ ms}$ 阻断、`5–8 ms` 告警审查）；
   * **非阻断趋势观测**：APK 与模型资源大小趋势报表；桌面耗时、模拟触点与 ARM 真机 `Macrobenchmark` 证据分类归档。

---

## 六、文档覆盖核对清单（仅代表文档收口，不代表开发/测试验收）

* [x] **5 项接口前决定全部落入契约**：`PendingInputIntent` + `finish_commit`、逐词 `WordSeg` 多笔队列与触控统一 3s 结算、独立目标句柄与先选后滤热词/可撤销凭据、`ParcelFileDescriptor` 管道 `EOF` 与语音 5 终态、`restore_id` + `active_restore.json` 跨库单提交点。
* [x] **评分、样本与底线闭合**：按音节加权防碎词 `UserBonus`、精排池内外隔离、排序+交互双类黄金样本与 `dp/ff/fw/uh` 勘误、核心版首轮准确率底线、快速空格主表计分与精确 $P95/P99$/预热+30min 内存阻断线。
* [x] **4 处交接细节全部落定**：实际路径映射表、`W0-04`（D4–8）小样本接线独立建卡、`W1-00` 开发与验收依赖拆清、设备时间线采集/汇总分工与完整 1 条真实 BYOK/ASR 三段验收口径明确（全文完）。