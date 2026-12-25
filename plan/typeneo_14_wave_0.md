# TypeNeo 14键小鹤双拼输入法开发方案（Wave 0 分项冻结定稿版）

> **最高设计原则**：**一切以极致打字手感、高准确率与零误操作为第一优先级**。本方案全面取消 APK 包体与端侧模型体积硬上限，所有词库、语言模型与神经精排规模均作为**首批参考候选配置**而非发版门槛；并已 100% 吸收《Wave 0 冻结前复审意见》的全部 5 项接口前决定、评分/准确率底线与交接细则。

### 文档体系、裁决顺位与实际路径映射

若下游文档或原型演示与上游裁决存在出入，**一律以顺位靠前者为准**：

| 裁决顺位 | 逻辑文档名 | 仓库实际文件路径 | 角色定位 |
| :---: | :--- | :--- | :--- |
| **①** | `typeneo_core_engineering_tables.md` | `typeneo_wave_0_p0.md` | Wave 0 冻结 `C-1` 至 `C-6` 的唯一语义裁决底表 |
| **②** | `typeneo_14key_dev_plan.md` | `typeneo_14_wave_0.md` | **本方案** · 系统架构、解码算法、交互状态机、隐私与验收标准 |
| **③** | `typeneo_multi_agent_execution_plan.md` | `typeneo_agent_wave_0.md` | 多 Agent 并行开发路线图、冻结清单与 WBS 任务卡 |
| **④** | `typeneo_iflytek_14key.html` | `typeneo_14_wave_0-v2.html` | UI 与交互视觉原型（模拟服务与演示数据量不计产品缺陷） |
| **⑤** | 冻结契约与真源规范 | `contracts/`（含 `rust_ime_core.udl`、`ime_ui_ports.kt`、`ai_ports.kt`、`IAiWorkerService.aidl`、`asset_manifest.schema.json`、`xiaohe_syllable_table.json`、`binary_format_spec.md`、`pref_ports.kt`） | `C-1` 至 `C-6` 冻结接口、410 音节表与二进制字节级规范 |
| **⑥** | 确定性黄金样本 | `test-fixtures/golden_sample/`（`ranking_fixtures.json`、`interaction_fixtures.json`） | 排序确定性 + 交互状态机双类黄金样本 |

---

## 一、产品边界、旧工程升级兼容与双进程总体架构

在追求极致打字准确率与高价值 AI 能力的同时，坚持权限极简、零后台静默联网、能力策略逐层取交集与主副进程内存隔离，确保日常打字零抖动、零误操作、零 OOM 崩溃。

### 1.1 明确裁剪与产品边界
* **彻底移除读屏军师与无障碍服务（`AccessibilityService`）**：消除高敏感权限申请与后台常驻耗电。
* **彻底移除 AI 配列/皮肤集市与剪贴板配置监听**：中文聚焦 14 键小鹤双拼单一方案（英文自动切换 26 键），不背负异形配列解析包袱。
* **移除键盘底部系统导航栏占位区**：由 Android 系统自行管理导航手势，输入法底部仅保留 $6\text{ dp}$ 轻量留白并适配系统安全区。
* **不采用单键左右滑锁定字母**：保留清晰可控的音节筛选栏与触控热区模型，避免快打误触发。
* **英文 26 键有意不内置英文词典单词联想与拼写纠错**：聚焦精准直出、原生大小写与防误报 `@`/`.` 后缀联想，避免误替换干扰。中文 14 键模式下则通过受控的 **`en_whitelist`（`TNENW1`，2k–5k 高频科技/日常英文词，`allow_en_whitelist` 开关）**提供次选英文词（不污染默认中文整句）。
* **绝不存储原始聊天全文流水**：个人自进化学习仅在设备本地沉淀结构化的有限长度词频、二元搭配与触控落点统计特征。
* **零后台静默网络红线**：基础安装包安装即完整可用，**无用户主动操作时零后台网络请求**；所有附加资源（可选大精排权重、离线语音包、细胞词库、互联网热词）仅按用户明确下载偏好获取，严禁“首启静默下载”。
* **演示控件与正式产品严格隔离**：原型中的输入框类型模拟条、`RECORD_AUDIO` 撤销按钮、加速超时开关、示例 Key 填充、模拟测速与演示备份（`.tnbak-demo`）仅用于交互验证，严禁照搬进正式产品设置页。

### 1.2 全新独立工程决策（`com.typeneo.ime`，无旧工程兼容）
本项目已拍板为**全新独立工程（Greenfield）**，不保留旧工程 `com.typefree.ime` 兼容性：
1. **服务身份与包名（`W0-01`）**：
   * `applicationId` 与 `namespace` 直接使用 **`com.typeneo.ime`**；
   * IME 服务入口直接使用 **`com.typeneo.ime.host.TypeNeoImeService`**，不创建 `com.typefree.ime` 薄代理入口。
2. **数据迁移裁剪（`W1-00`）**：
   * `W1-00`（`LegacyMigrator` / `com.typefree.ime` 薄代理）正式裁剪，标记为 **`N/A (全新独立工程，不保留旧工程兼容)`**。

### 1.3 按需权限与能力策略交集红线
* **零常驻高危权限**：默认运行仅需输入法基础服务权限与 `INTERNET`（仅在用户主动发起云端 AI/ASR 或主动下载资源时使用）。
* **运行时权限统一代理（`PermissionProxyActivity.kt`）**：由 Agent-3 维护透明代理 Activity 并经 `C-2` 向 `Agent-5`/`Agent-6` 暴露标准化请求与回调端口：
  * **`RECORD_AUDIO`**：仅用户首次长按空格触发语音且未授权时申请；授权弹窗打断手势后严禁沿用旧按压，授权返回后提示重新按住开始。
  * **`READ_CONTACTS`**：仅用户主动点击导入通讯录词库并确认本地隐私弹窗后申请；仅读取姓名字段构建本地小鹤分片，不读取号码。
* **系统已装应用名**：通过 `<queries>` 声明 `ACTION_MAIN` + `CATEGORY_LAUNCHER` 获取，零 `QUERY_ALL_PACKAGES` 权限。
* **全局悬浮胶囊（`SYSTEM_ALERT_WINDOW`）**：默认关闭，仅用户手动开启时申请；须跳转 **`Settings.ACTION_MANAGE_OVERLAY_PERMISSION`**（严禁调用 `requestPermissions()`），并安全适配 Android 14+ 后台启动 Activity 限制（BAL restrictions）。
* **统一能力策略交集（`InputCapabilityPolicy`）**：因单个输入框会同时命中多条规则（如邮箱 + 无痕、PIN + 不支持 Composing），系统按固定顺序逐层取交集：
  $$\text{EffectivePolicy} = \text{BaseTypePolicy}(\text{inputType}, \text{variation}) \;\cap\; \text{IncognitoOverride} \;\cap\; \text{UserPrefs} \;\cap\; \text{HostCapabilities}$$
  * 完整覆盖 `PASSWORD`、`WEB_PASSWORD`、`VISIBLE_PASSWORD`、`NUMBER_PASSWORD`；`UserPrefs` 只能收紧保护、绝不能放宽系统硬上限；
  * 解码会话显式传入 **`readable_source_mask`**，精确表达「仅基础库」对通讯录、应用名与个人库的读取隔离；同框内收紧偏好时立即作废旧候选、待学习队列、热词缓存与未发请求；
  * 在禁止读取上下文的敏感/密码框中，退格直走宿主安全删除动作（**绝不偷读前文算字素**）；光标面板复制/剪切**严禁写入内部剪贴板历史**，粘贴仅走系统主动单次粘贴。

### 1.4 双进程分层架构

| 运行进程 | 架构层级 | 核心模块 | 工程约束 |
| :--- | :--- | :--- | :--- |
| **主进程 `:ime`** | **L1 离线解码核心（Rust）** | 14 键小鹤定长两码剪枝、分场景二维高斯热区、显式 `PhysicalKey(char)` 精确路径、**4 层 Overlay `mmap` 词库引擎**（逐词 `source_flags: u32` + `allowed_flows: u32`）、`TNENW1` 高频英文白名单 14 键预索引、离线词库转换器、高覆盖 `TNGM1`（统一 `ln` 评分语义）、大参数端侧异步神经精排（`ONNX Runtime` / `MNN` / `llama.cpp` 实测择优，单目标 Last-Wins 队列，池内外隔离）、`CandidateBatch` / `default_candidate_id` / `finish_commit` + `reconcile_commit_range` 状态机、按槽相容 `SyllableLock` / `CharPin`、多笔逐词 `WordSeg` 3s 回滚队列与触控统一 3s 结算、`.tnbak` 与 `restore_id` 两阶段恢复 | 纯离线、零 GC 抖动；不设体积硬限制；每目标独立引擎句柄（或显式带 `target`）；精排关闭时首轮独立可用且永不阻塞按键帧率 |
| **主进程 `:ime`** | **L2 原生交互层与独立存储（Kotlin）** | `com.typeneo.ime.host.TypeNeoImeService`（`onComputeInsets` + 分屏降级）、`PermissionProxyActivity`、**独立数据层 `storage/`**（`PhraseStore` / `ClipboardStore`，归属 Agent-0）、**与面板彻底解耦的双输入目标（`HostEditor` / `AskPanel`；IME 保持 `FLAG_NOT_FOCUSABLE` + `AskBufferPort` 内存缓冲与自绘光标）**、Canvas 双模式键盘（中文 14 键 + 英文 26 键含 Shift/自动大写）、单顶栏与统一 `PendingInputIntent`（空格/标点/上滑/切面板）、收紧防误报 `SuffixSuggester`、统一 `EditorGuard`、等高子面板与大爆炸（保排版 + 边缘驻留持续滚）、5 气泡语音遮罩与 `VoiceSessionTxn`（`AudioCaptureMode`：`IME_PIPE_PCM` 单方采音 + `readPipeFd.close()` 防死锁 vs `SYSTEM_OWNED_MIC` 防 Android `< 13` 争抢麦克风 + 5 终态互斥）、4 视图防截断设置页 | 各常用面板严格等高无跳动；按 $60/120\text{ Hz}$ 刷新率考核首个可用帧与错过帧率；普通框按 Grapheme 删除/移动，禁读框走宿主安全删除 |
| **主进程 `:ime`** | **L3 云端 AI/ASR 胶水层（Kotlin）** | 统一 `PrivacySanitizer` 出口网关（强制 vs 可选规则，含 `bank`，明示仅覆盖已识别字段且无法保护已发出原始音频）、BYOK 3 场景独立路由（显式 `Unconfigured` 解绑、热词「先选引擎、再过滤导出」、删除清凭据、改 `baseUrl` 重授权覆盖测速与正式请求、明示已选 vs 实际生效）、共享 `ContextProvider`（`MAX_DRAFT_READ_CHARS = 4_000` 硬上限保护，区分全文/片段/不可读） | 无主动操作时零后台联网；请求取消、超时与错误类别统一受控 |
| **独立进程 `:ai_worker`** | **外置离线引擎（C++ / ONNX）** | 按需下载的离线语音包（SenseVoice INT8）与端侧净写小模型（Qwen 0.8B INT4） | 按活动请求引用计数回收；管道读至 `EOF` 确认尾帧消费完；非阻塞 Binder 线程 + 有界 `oneway` cancel 墓碑集合；强杀或 OOM 崩溃时 `:ime` 打字零中断，打字主路径永不等待 `:ai_worker` |

---

## 二、L1 离线解码内核（Rust）、事务状态机与四层漏斗评测

吃透「小鹤双拼严格定长两码」的结构红利，用防碎词评分数学、统一待提交意图、两阶段结果回传与逐词 3s 回滚消除快打误提交与改字回弹，并通过无体积束缚的词库/模型迭代持续推高日常打字首选率。

### 2.1 体验优先参考配置、防碎词联合打分与精排池隔离
1. **严格定长两码 + 静态声韵拼合剪枝**
   * 每个汉字严格由「第奇数键声母 + 第偶数键韵母」构成，查静态 $410$ 合法音节表零开销剪枝非法组合。
   * 内置**标准 QWERTY 14 键**（默认）与**小鹤低冲突微调实验布局**（分离 `G/H` 至 `D G` 与 `F H`）；低冲突布局作为独立实验项，收益严格以 `A1-01` 同文本重编码碰撞矩阵为准。
2. **显式物理键与分场景二维高斯触控热区**
   * 软键盘按落点偏移 $(dx, dy)$ 计算左右字母高斯对数概率，按「布局 $\times$ 握持模式 $\times$ 实际键区宽度」分别保存偏移校准；
   * **外接物理键盘使用显式 `PhysicalKey(char)` 枚举入栈**，单键、双码、混输与退格后恢复均严格沿用精确字符，绝不套用软键模糊权重。
   * **触控样本延迟至 3s 统一结算**：删除“进入下一合法提交即提前合入触控 EMA”的规则；每笔提交的触点样本随该笔在队列中保留，仅当该笔自 `Committed` 时刻满 $3\text{ s}$ 未被删回且学习资格仍有效时才合入 EMA，彻底消除跨笔回删冲突与自强化偏差。
3. **修正后的混合打分公式（与 P0 裁决表完全对齐：去掉 `/m` 长句稀释、统一自然对数 `ln`、跨提交 `w_prev` 与已学长词完整性）**
   解码器内部全部打分项**一律统一使用自然对数 `ln`**；若 `TNGM1` 以 `*_log10` 存储，加载器必须在读取/反量化时乘以精确常量 `LN_10 = 2.302585092994046` 转为 `ln`。令 $w_0 = w_{\text{prev}}$ 为光标前上一笔已提交词（若存在）：
   $$\text{Score}(W, S \mid T, C) = \alpha \sum_{j=1}^{2m} \ln P_{\text{touch}}(s_j \mid t_j) + \beta \ln P_{\text{ngram}}(W) + \gamma \ln P_{\text{neural}}(W \mid C) + \text{UserBonus}(W, S, w_{\text{prev}}) + \text{ExtBonus}(W)$$
   $$\text{UserBonus}(W, S, w_{\text{prev}}) = \sum_{k=1}^{K} \Big(\text{syl}(w_k) \cdot \min\!\big(u_{\max},\; a \ln(1 + f_{\text{uni}}^{\text{decayed}}(w_k))\big) + \mathbb{I}[f_{\text{uni}}^{\text{decayed}}(w_k) > 0] \cdot \Delta_{\text{len}}(w_k)\Big) + \min\!\Big(B_{\max},\; \sum_{k=k_0}^{K} b \ln(1 + f_{\text{bi}}^{\text{decayed}}(w_k \mid w_{k-1}))\Big) - c \cdot \min\!\big(P_{\max},\; \sum \text{Pen}\big)$$
   * **防长句稀释 & 防碎词双达标**：去掉旧版除以句长 $m$ 的归一化，确保长句中个人人名/专有名词与 N-gram 同阶累积不被稀释；同时按词覆盖音节数 $\text{syl}(w_k)$ 加权并设较小单音节上界 $u_{\max}$（如 $0.5\text{--}0.8$），同等熟悉度下不因切词更碎而抬分；
   * **跨提交前文与已学长词完整性**：当 $w_{\text{prev}}$ 存在时 $k_0 = 1$（计入 $w_{\text{prev}} \to w_1$ 跨提交 Bigram；`C-1` 解码方法同步提供 `prev_word` 覆盖参数），否则 $k_0 = 2$；仅对 $\text{syl}(w_k) \ge 3$ 的已学长词（$\mathbb{I}[f_{\text{uni}}^{\text{decayed}}(w_k) > 0] = 1$）给予小幅整词完整性偏置 $\Delta_{\text{len}}(w_k)$；缺词为 $0.0$，惩罚独立计算；
   * 扩展项 `ExtBonus`、整句上限与惩罚索引方式同步写入 `C-5`（`asset_manifest.schema.json` + `binary_format_spec.md`）参考读分规范；
   * **高频英文白名单次选分支（`TNENW1` / `allow_en_whitelist`）**：为 `Standard14` 与 `LowConflict14` 分别预建 14 键 ID 序列索引表（查表 $O(\text{key\_len})$，零 $2^L$ 展开），中文态命中时仅以 `is_en_whitelist = true` 次选候选挂载，绝不污染完整中文默认候选 `default_candidate_id`；奇数尾键下显式点选白名单允许消费全区间 `[0, N)`；
   * **多源去重与 `source_flags` / `allowed_flows` 双字段继承**：先按 `(visible_text, consumed_keys)` 去重（多音路径收进 `alt_paths`，按当前锁音与钉字选定唯一生效路径供展示、提交与学习共用）；多源合并时对 `source_flags: u32` 取并集、对 `allowed_flows: u32` 取交集，确保通讯录来源永久继承 `LOCAL_ONLY` 限制。
4. **首批候选参考配置、精排池内外边界与 Last-Wins 调度**
   * **语料建设目标**：$20\text{--}30$ 万现代汉语高频词（以覆盖率与分桶命中率验收，不卡文件大小）；
   * **一阶段高速召回**：叠加载 Layer 0 核心 `TNDAT1`、高覆盖 3/4-gram `TNGM1`（首批参考规模 $20\text{--}40\text{ MB}$）、Layer 1 扩展/热词分片、Layer 2 本机生态分片与 Layer 3 个人热点 LRU 缓存执行 Beam Search（束宽 $24\text{--}48$），并受 `readable_source_mask` 约束；
   * **二阶段大参数端侧异步精排（可关闭、池内外严格隔离）**：
     * **精排候选池隔离与内外边界**：Top-8 精排名额**严格只分配给去重后的完整覆盖候选**（前缀不得挤占名额）；**精排只在选定的 Top-8 完整池内调整相对顺序，池外第 9 名及之后严格维持首轮次序**，绝不因池外未叠加负的神经对数似然而反超池内首选；
     * **首批候选参考配置**：对照评估关闭精排、$6\text{ 层}\times 384$ 参考模型与 $20\text{M}\text{--}40\text{M}$ 更大候选模型，经 **`ONNX Runtime` / `MNN` / `llama.cpp`** 实测择优；`C-5` 冻结格式版本、清单头、词表与分数语义，具体层数/维度/数据类型/运行时由模型清单自描述；
     * **单目标 Last-Wins 调度与内存保护**：每个输入目标仅保留最新 `input_rev` 的待排任务，首轮解码绝对优先；单次 $> 50\text{ ms}$ 或系统内存压力下暂停精排并释放可回收缓存。
5. **离线词库转换器与原子分片切换（`dict_importer.rs`）**
   * 首版核心支持解析搜狗 `.scel`、Rime `.dict.yaml`、纯文本 `.txt` 与 `.csv`（百度 `.bdict` 列为弹性可延期项）；限定单文件体积与词条展开上限，妥善处理读音冲突、重复来源、编码异常与导入中断。
   * 下载与导入均在临时目录完成后原子切换分片指针，旧查询保留原 `mmap` 引用直至结束；通讯录与应用名分片支持独立卸载与一键清除。

### 2.2 统一提交意图、结果回传与纠错状态机（P0 闭环）
完整裁决见 `typeneo_core_engineering_tables.md` 表一与表三，核心工程约束如下：
1. **默认完整候选铁律 & 无解边界**：
   * 有完整键对时，候选首位、浮窗路径、空格与标点预提交**强制共用同一个覆盖全部完整键对的 `default_candidate_id`**；前缀词保留独立入口，绝不悄悄抢占默认位；
   * 输入 `ZX BN GH` 按空格提交「小」消费前 2 键并**保留 `GH`**；遇标点、上滑符号、切英文或切数字面板均停在尾码并提示补齐或清除；无合法整段或仅 1 枚软键时 `default_candidate_id = None`，严禁退化为前缀或伪拉丁词，严禁把无解当提交成功。
2. **统一 `PendingInputIntent`、双侧快照与 `finish_commit` 结果回传**：
   * 快速空格、标点键、上滑符号、切英文与切 `123`/`符` 面板全部走同一一次性意图 `PendingInputIntent(target, session_id, input_rev, edit_version, intent_kind, payload, visible_batch_ref)`；
   * UI 层在 `ACTION_DOWN` 至 `ACTION_UP/CANCEL` 期间持有可见 `CandidateBatch` 不可变快照，引擎侧同步保留同一 `input_rev` 最近 2 个批次（首轮 + 精排）供查表；若按下时本版首轮未返回（如刚钉完「发」立刻点逗号），仅等待本版首轮返回后执行一次（绝不等精排，切框/重锁/再编辑/超时即取消）；
   * **两阶段提交、乐观区间与异步校准**：`prepare_commit` 返回 `CommitPlan(commit_id, text, consumed_keys)`；宿主写入后由 `C-2` 调用 **`finish_commit(commit_id, WriteResult, written_range, range_confidence, monotonic_ts_ms)`** 回传实际结果：`Committed` 消费约定 `KeyRange`，并按 **`start = min(selStart, selEnd)`, `end = start + text.length`** 记为 `RangeConfidence.Optimistic`（兼容反向选区替换），收到匹配的 `onUpdateSelection()` 后经 **`reconcile_commit_range`** / **`reconcile_commit_ranges_up_to`** 升级为 `Verified`（宿主合并多次选区回调且偏移累积吻合时一并升级前序 `Optimistic` 提交），超时/返回 `-1`/跳变则降级为 `Unknown` 并跳过依赖坐标的跨笔回滚；`Failed` / `Cancelled` 保留编码并中止外层动作；`Uncertain` 停止自动重发（连下一次空格也不隐式重试），可核对先核对否则提示用户主动重试/清除；重复/迟到回调幂等，至多学习一次。
   * 区间类型强隔离：`KeyRange` / `SlotRange` / `Utf16Range` / `GraphemeCount` 互不隐式转换，统一左闭右开 `[start, end)`。
3. **按槽相容的锁音/钉字与三分动作**：
   * 点读音写 `SyllableLock(slot, code)` 并仅解除同槽不兼容 `CharPin`；若再点已锁读音而同槽仍有 `CharPin`，先按 `CharPin` 筛出相容读音再决定显示与学习路径；点单字写 `CharPin(slot, char)`（最高优先级硬约束）并立即清手势冻结态；
   * 显式区分「**全部**（清临时筛选）」「**解锁本段**（保留他段锁）」「**全部解锁**」；隐藏音节栏时点编码段以浮层/候选区方式弹出临时选音（不挤窄键区）。
4. **两类确定性黄金样本（`C-5`）**：
   * 拆分为**排序确定性样本**（固定 `layout_id`、逐键 `SoftKeyTouch`/`PhysicalKey`、上下文、版本与初始个人状态）与**交互状态机样本**；
   * 统一勘误：`爹/跌/叠 -> dp`（删 `dt -> die` 特判）、`分 -> ff`、`非 -> fw`、`上/商 -> uh`、`人工智能 -> rf gs vi ng`，清除所有非同音脏词；黄金用例第 4 步钉「发」后拆分为分支 A（高频前缀压过整句时直接点逗号得「你在发什么，」零尾键）与分支 B（左滑清空 $\to$ 撤销 $\to$ 点前缀「你在」留 6 键且约束左移至槽 0）。

### 2.3 个人词库自进化、逐词 `WordSeg` 多笔回滚与 `restore_id` 跨库恢复
1. **防污染采集与独立晋升**：
   * 通过逐词 **`WordSeg(seg_idx, slot_range, cand_utf16_range, host_utf16_range, source_flags, allowed_flows)`** 提取 $2\text{--}6$ 字词条；观察池晋升严格按**独立确认次数**（$\ge 2$ 次），非首选仅提高排序权重；常用短语独立建数据源（`PhraseStorePort`）。
2. **多笔逐词 3s 回滚队列与触控统一结算**：
   * 支持 3s 内连续提交多词的跨笔连续回删，每笔自各自 `Committed` 时刻独立计时 $3\text{ s}$，触点样本随该笔暂存至满 $3\text{ s}$ 且学习资格有效才合入 EMA；
   * 每次退格按实际删除区间与队列各 `WordSeg` 求交（完整删回 / 局部受损 / 未触及），以 `(commit_id, seg_idx)` 去重；删掉依赖词时撤销对应 Bigram 一次并还原正确 `prev_word`；
   * 仅可证明从原提交末端向前连续选中的后缀允许触发完整删回回滚与处罚；其余选区或普通插入（如「小河，」连删两次，G-3）**中止处罚资格，同时取消受损词条本次正向学习与触点入账**，不因链中断照常晋升。
3. **`.tnbak` 加密迁移与 `restore_id` 单提交点两阶段恢复**：
   * 采用 `Argon2id` + `AES-256-GCM`（`TNBAK1` 格式详见 `contracts/binary_format_spec.md`）；导出前通过 Rust `ExportSnapshotHandle` 与 `storage/PhraseStorePort.withReadSnapshotLock` 加短暂联合读快照锁，确保同一逻辑时间点；
   * 恢复时由协调层（Agent-0 `BackupCoordinator`）分配唯一 `restore_id`：① **Prepare**：Rust 与 `PhraseStore` 各自写入 staging 并校验；② **Commit Pointer**：双边均成功后原子写入持久化提交记录 **`active_restore.json`**（`restore_id / rust_gen / phrase_gen / state = COMMITTED`），两库读取均遵循该指针；提交前崩溃继续读旧代次，提交后崩溃按记录幂等补完，重复恢复不重复合并；支持选择「合并 / 覆盖」与跨设备触控校准开关（默认关）。

### 2.4 Google Colab 与统一分母的 L1–L4 诊断漏斗评测
* **坚持纯本地隐私**：彻底移除上传真实个人数据到 Colab 的路径；`A1-05` 仅负责精选细胞词库/热词清单与纯合成数据验证。
* **同源评测、理论上限与数据隔离**：通过 `PyO3` + `maturin` 编译 `typeneo_core_py`；训练/难例挖掘/调参/开发/独立终评集严格隔离；触控模拟同时包含高斯与非高斯噪声（单手扇形、换手突变、中性点击）。
* **四层漏斗评测与快速空格计分**：
  1. **L1 · 读音可达层**：分开汇报 ① 单槽合法读音召回；② 完整读音路径 Top-K；③ UI 实际首屏可见项（Agent-3/6 采设备时间线，Agent-1/2 汇总）；④ 完成纠错所需操作次数；
  2. **L2 · 首轮召回层（无精排）与精排理论上限**：按短词、3–4 字、长句、人名、低频词分桶汇报 Top-1 / Top-3 / Top-8（整段命中 vs 前缀命中），**直接输出精排理论上限 `Top8_full - Top1_full`**（未入池先改词库/剪枝/读音覆盖，已入池赶不上按键先改调度）；
  3. **L3 · 精排净收益层（统一全样本分母 + 快速空格主表）**：
     $$\Delta\text{Top1} = \frac{N_{\text{rescued}} - N_{\text{regressed}}}{N_{\text{total}}}$$
     * 条件救回率与条件误杀率仅作副指标单列；`A1-04` 用开发集选型，`W3-04` 用独立终评集判定启用（**提前锁定每桶样本量、短词退化容忍度、配对显著性判据如 McNemar / Bootstrap $p < 0.05$ 与设备条件**）；
     * **`PendingInputIntent` 快速空格计分**：按相同按键时间线以**「该次空格最终实际提交是否正确」**为主表，另报「按下时本版可见且正确」与等待耗时（不剔除未显示/超时样本，绝不把上一版屏显算给新版）；
  4. **L4 · 单变量消融与核心版准确率底线**：将触控热区、个人词频、个人 Bigram、神经精排逐一单项对照并另列累加结果；KSPC 严格计入每字双键 + 选音 + 选词 + 翻页 + 退格 + 滑动，对照现有 TypeNeo 同布局基线设定**核心版关闭精排时的独立准确率底线**。

---

## 三、L2 像素级 UI 与 Android 原生交互规范

完整保留讯飞 14 键清爽视觉骨架与等高交互体验，全面落定面板与目标解耦、常驻栏防推挤、首排上滑外层浮层、5 气泡 Composing 5 终态与 `ParcelFileDescriptor` 管道音频传输。

### 3.1 双模式主键盘、高度定义与手势一致化
* **统一高度与适配口径**：紧凑 $240\text{ dp}$ / 标准 $268\text{ dp}$ / 舒适 $296\text{ dp}$（含顶栏 $42\text{ dp}$、顶边线 $1\text{ dp}$ 与底部 $6\text{ dp}$ 留白，不含系统安全区插槽）；「问 AI」展开上限 $448\text{ dp}$（横屏/分屏/单手自适应约束），收起阅读区时同步收起停靠键盘。
* **常驻音节栏预留宽度 & 临时读音浮层**：常驻模式从空闲起预留固定槽位，键中心零位移；展开态/隐藏态点编码段弹出临时选音采用浮层或复用候选区并挂到当前目标，绝不中途挤窄键区。
* **第一排上滑预览防裁剪**：所有上滑气泡统一挂载至键盘最外层浮层（首排借用顶栏区并贴边限位），普通轻触保持无浮窗。
* **中文 14 键 & 英文 26 键**：
  * 中文 14 键：第 1 行 `Q W`(1)–`O P`(5)；第 2 行 `A S`(6)–`L`(0)（低冲突实验布局 `D G` / `F H`）；第 3 行 `、` · `Z X`(`—`) · `C V`(`!`) · `B N`(`@`) · `M`(`?`) · `⌫`；第 4 行 `符` · `123` · `，` · `[空格+话筒]` · `。` · `中/英` · `↵`/`重输`。
  * 英文 26 键：标准 QWERTY（`a` 上滑 `@`，`x` 上滑 `-`）；Shift 单击单次大写、**连续双击**（$< 380\text{ ms}$）或**长按**（$\ge 350\text{ ms}$）锁 Caps Lock，输入任何其他键、切框或解除 Caps Lock 立刻重置 `lastShiftTap = 0`；对接 `getCursorCapsMode()` 自动大写（受表二交集策略约束）。
  * 空格横滑与光标面板左右移动统一按 Grapheme Cluster 执行，严禁停在 Emoji 内部；回车键空闲态映射 `EditorInfo.imeOptions`，编码态执行「重输」。

### 3.2 单顶栏状态机、长句排版与防误报 `@`/`.` 联想
* **编码浮窗与无痕提示分区**：编码浮窗默认显示当前 `default_candidate_id` 对应小鹤双码并支持长句自动横向居中跟随，与右侧无痕/密码熔断胶囊严格分区；展开候选区单字短词 4 列、长词跨列、长句独占或两行预览，读音入口始终可达。
* **受控 `@` / `.` 智能后缀联想（`ime/topbar/SuffixSuggester.kt`）**：
  * **节流验收范围**：联想未展示且本次无触发符时，后缀模块不新增 `getTextBeforeCursor` 调用；展示中优先用增量缓存，仅前缀失效或退格越界才刷新前 $48$ 字；
  * 严格执行表二 2.3 收紧规则（普通框对 `head` 判缩写排除 `e.g.`/`i.e.` 并排除版本号 `^v\d+$`、撤回 `wait..`、**彻底移除普通框长度 $\ge 4$ 英文词宽松放行**以消灭 `meeting.`/`ok.`/`thanks.`/`Hello.` 误报；`URI` 框豁免单字母域名限制放行 `x.com`/`g.cn`/`t.co`，放行 `abc@163.`/`web3.`/`51job.` 与 `EMAIL`/`URI` 框）；
  * 外接物理键盘隐藏虚拟键盘主体，仅在中文编码中或触发联想时按需弹出极薄单行悬浮条（`Esc` 收起）。

### 3.3 微信式长按空格 5 气泡语音输入（松手语义、5 终态与管道 `EOF` 定案）
长按空格 $200\text{ ms}$（受 `InputCapabilityPolicy` 约束，邮箱/网址/密码/数字框按表二禁用）呼出全屏半透明遮罩，居中微信声波气泡，底部弧线排列 5 枚磨砂圆球（左 `EN` / 左上 `润` / **正中红球 `取消`** / 右上 `问AI` / 右 `日`）：
1. **最近中心单选与全链路语言联动**：多气泡热区接近时按距圆心最近单选并为居中「取消」保留优先容错边；高亮态与松手动作共用唯一判定函数；用户设置的直译语言全链路驱动标签、通俗短句提示与真实翻译输出。
2. **统一松手语义与 5 种互斥终态（`VoiceSessionTxn.kt`）**：
   * 严格区分 `session_id`、`voice_txn_id` 与单轮采音 `capture_id`；**松手 = 结束收音并锁定后处理动作**，不支持 Composing 的宿主仅在最终结果确定后一次性写入（绝不松手先写中间片段再二次覆盖）；
   * 完整执行表三 3.2 五终态：① 取消/打断/无语音还原自有临时区；② ASR 无最终结果/断连/$3\text{ s}$ 收尾超时不把中间片段当最终结果自动上屏（提供手动保留入口）；③ ASR 有最终结果但后处理失败/$4\text{ s}$ 超时只落一次最终 ASR 原文并明示未完成后处理；④ 转问 AI 等最终转写并还原原宿主临时区；⑤ 等待中任何编辑入口（**含首枚中文软键入栈、空格横滑、表情退格、光标操作、发送草稿**）立即触发 `Interrupted` 停掉旧等待且绝不盲写旧坐标。
3. **`C-3` / `C-4` 音频归属权（`AudioCaptureMode`）与防死锁定案**：`AsrRouter` 先解析 `actualScope`、再按作用域过滤热词并决定 `AudioCaptureMode`：`OFFLINE_SENSEVOICE` / `CLOUD_ASR` 返回 **`IME_PIPE_PCM`**（`:ime` 单方采集 `PCM 16kHz / 16-bit / mono` 经单向 `ParcelFileDescriptor` 管道 + $2\text{ s}$ 有界环形队列推流，满队丢最旧帧并上报 `dropped_frames`，写完尾帧显式 `close()` 产生 `EOF`）；`SYSTEM_ASR` 返回 **`SYSTEM_OWNED_MIC`**（`pcmSinkPipe == null`，`:ime` 严禁开 `AudioRecord`，杜绝 Android `< 13` / OEM `SpeechRecognizer` 麦克风争抢）。严禁会话中途从云端 ASR 实时回退至 `SystemNativeAsr`；松手后批量回退仅用已缓冲 PCM 提交离线 SenseVoice 或其他云端端点并重滤热词。`C-4` 强制要求：① `openAsrSession` 返回后 `:ime` 立即 `close()` 本地 `readPipeFd` 副本；② 严禁在 `:ime` 主线程调同步 Binder 或在 `:ai_worker` Binder 线程阻塞加载模型；③ `:ai_worker` 维护有界 `oneway` cancel `(voiceTxnId, captureId)` 墓碑集合。
4. **窗口防跳动与分屏降级（`onComputeInsets`）**：遮罩绘制在 IME 窗口内，`onComputeInsets` 固定 `contentTopInsets` / `visibleTopInsets` 为原键盘顶边并动态切换 `touchableRegion`；分屏/横屏高度不足自动降级为键盘内紧凑 5 键语音条。

### 3.4 剪贴板「大爆炸」、多字节编辑与双目标 AI 面板
* **剪贴板「大爆炸」（`BigBangPanel.kt`）**：保留既有三仓剪贴板语义并新增 `💥 炸` 入口；采用确定性阅读顺序连续区间语义，手指拖动至顶/底边缘驻留时由帧循环**持续自动滚动**（松手即停）；原文偏移映射完整保留换行与空格排版。
* **多字节编辑与光标**：普通框统一按 Grapheme Cluster 删除/移动，禁读框退格直走宿主安全删除；宿主无逐行定位时诚实标注「文首」「文末」；受限场景光标面板逐按钮按能力策略显隐并严禁复制入内部历史。
* **极简「帮写/改写」与双目标「问 AI」**：
  * **空草稿与上下文防盲覆盖**：`AiActionTxn` 联合校验 `(target, session_id, edit_version, policy_rev)` + 全文校验整份草稿哈希 / 片段校验选区及邻近上下文哈希；锚点失效时禁止自动追加或替换，仅提供「插入到当前光标」或「复制」；`C-2` 区分 `FullText` / `PartialSnippet` / `Unreadable`，`getDraftWithScope` 设硬上限 `MAX_DRAFT_READ_CHARS = 4_000` 防止超长备忘录触发 Binder ANR；
  * **双目标隔离、窗口焦点铁律与邮箱/网址框空追问**：IME 窗口必须始终保持 `FLAG_NOT_FOCUSABLE`（绝不抢占宿主焦点），`AskPanel` 通过 `C-2` **`AskBufferPort`** 维护内存级 `Editable`/缓冲与自绘光标，软键盘与 `InputMethodService.onKeyDown` 物理键事件统一经 `InputActionDispatcher` 路由；追问内复用完整中文 14 键 / 英文 26 键，切展开候选、符号、数字、表情及退格撤销全程继承 `InputTarget.AskPanel` 绝不串写宿主；普通收起恢复时重算批次并同步顶栏；邮箱/网址框打开「问 AI」默认空追问框（仅用户主动勾选附带才带入原文）；无痕 AI 严格单轮无历史；仅点回答卡片「上屏到宿主」重校验宿主会话写回外部应用。

---

## 四、L3 AI 基础设施、4 视图原生设置页与词库管理

### 4.1 4 视图全屏原生设置页与防文字截断规范
所有设置页严格遵守防截断红线（独立非弹性垂直滚动、`height = wrap_content`、列表行 `minHeight >= 54dp`、表单控件 `minHeight >= 44dp`、标题/副标题行高 $1.45\text{--}1.5$ 自由折行、底部安全留白 $\ge 36\text{ dp}$），通过 $1.3\times$ 大字号自动化截图门禁审计：
* **View 1 · 设置首页**：体验优先参考配置与分场景内存监控、BYOK/ASR 网关入口、14/26 键与符号联想/自动大写开关、词库与个人自进化入口、`:ai_worker` 外置包管理、外观与悬浮胶囊。
* **View 2 · BYOK 与在线 ASR 网关**：3 场景独立绑定，**同时展示「用户已选路由」与「本次实际生效引擎及原因」**；支持显式解绑进入 `Unconfigured`（未配置）态、独立配置自动回退策略与纯离线不可用明确提示（绝不静默越界）。
* **View 3 · 供应商配置与分项测速页**：自定义供应商同步提供 ASR 端点/模型入口；**修改已绑定供应商的 `baseUrl` 后，测速与正式请求均须先通过重新授权确认**；真实测速严格分项展示：**聊天连通 / 真实流式 TTFT / 吞吐 tok/s / ASR 能力**。
* **View 4 · 词库管理、个人自进化与 `.tnbak` 备份页**：总览卡、写入开关 vs 个性化排序开关独立分离、学习统计与观察池/Bigram 分页删改、分片清单与通讯录/应用名独立卸载、SAF 文件导入、`.tnbak` 合并/覆盖恢复（`restore_id` 事务保障，默认不导入跨设备触控校准）。

### 4.2 BYOK 配置候选预设（2026-12 基线，支持热更新且不改已授权端点）
以下 4 组作为开箱即用的**配置候选预设**（模型列表热更新绝不顺带改写用户已授权的 `baseUrl`，用户可自由输入任意 Model ID）：

| 预设供应商 | 推荐定位 | 默认 Base URL | 预设可选模型（支持任意自定义） |
| :--- | :--- | :--- | :--- |
| **DeepSeek** | 逻辑推理与帮写主力 | `https://api.deepseek.com` | `deepseek-flash`、`deepseek-v4-pro` |
| **豆包（火山方舟）** | 低延迟语音顺句与直译 | `https://ark.cn-beijing.volces.com/api/v3` | `doubao-seed-evolving`、`doubao-seed-2.1-turbo`、`doubao-seed-2.1-pro`（支持 `ep-...`） |
| **智谱 GLM** | 中文理解与 `GLM-ASR` 语音识别 | `https://open.bigmodel.cn/api/paas/v4` | `glm-4.7-flash`、`glm-5-turbo`、`glm-5.1`（同端点支持 `GLM-ASR`） |
| **MiniMax** | 长上下文与自然口语润色 | `https://api.minimaxi.com/v1`（国内）<br/>`https://api.minimax.io/v1`（国际） | `MiniMax-M3.1-Flash`、`MiniMax-M4-Highspeed`、`MiniMax-M4` |
| **自定义供应商** | 任意 OpenAI 兼容中转/本地服务 | 用户自定义 | 用户自定义聊天模型 & 可选 ASR 模型 |

### 4.3 统一脱敏出口与隐私透明
* 区分**强制脱敏规则**（手机号、身份证、银行卡 `bank`、API Key）与可选规则（邮箱）；所有云端文本请求（改写、多轮问 AI 历史、语音转写后顺句/翻译）强制经由同一套 `PrivacySanitizer` 出口网关。
* 脱敏预览展示真实待发脱敏请求体并提示「仅覆盖已识别字段，文本正则无法保护已发出的原始音频」；热词严格「先选定本次实际 ASR 引擎、再按 `allowed_flows` 过滤导出」（回退时重新过滤）；离线识别后走云端顺句时显式提示「离线识别 + 云端顺句（已脱敏）」。

---

## 五、统一工程目录与体验优先版精确性能/内存判定标准

### 5.1 统一工程目录树（与 `CODEOWNERS` $100\%$ 对齐）
```text
TypeNeo/
├── contracts/                      # Wave 0 冻结的只读契约与真源规范 (C-1 ~ C-6, Agent-0)
│   ├── rust_ime_core.udl           # C-1 独立目标句柄/prev_word/finish_commit+reconcile_commit_range/ExportSnapshotHandle/restore_id
│   ├── ime_ui_ports.kt             # C-2 目标独立于面板/AskBufferPort/MAX_DRAFT_READ_CHARS/allowEnWhitelist/PermissionProxy
│   ├── ai_ports.kt                 # C-3 3场景路由/AudioCaptureMode/AsrSessionHandle/热词先选后滤/改端点重授权/统一脱敏
│   ├── IAiWorkerService.aidl       # C-4 Pipe-EOF/本地readPipeFd必关/非阻塞Binder/oneway cancel墓碑集合
│   ├── asset_manifest.schema.json  # C-5a 格式版本/统一ln与LN_10/TNENW1/双精度口径
│   ├── xiaohe_syllable_table.json  # C-5b 410规范音节静态表 + 410展示拼音 + 411反向映射(含lo)
│   ├── binary_format_spec.md       # C-5c TNDAT1/TNGM1/TNSHD1/TNENW1/TNBAK1 字节级二进制格式规范
│   └── pref_ports.kt               # C-6 策略合成/enWhitelistOn/hotwordToCloudAsrOn/autoFallbackOn/BackupCoordinator
├── test-fixtures/golden_sample/    # 排序确定性样本(RK-01~04,含12字长句与w_prev) + 交互状态机样本(IX-01~06, Agent-0)
├── rust-core/                      # Cargo Workspace (core / uniffi / python-binding 三crate隔离, Agent-2)
│   ├── crates/core/                # 纯 Rust L1 离线解码内核（零平台/FFI 依赖）
│   │   ├── src/xiaohe_table.rs     # 引用 xiaohe_syllable_table.json 410 音节 + 双布局 + PhysicalKey(char)
│   │   ├── src/touch_model.rs      # 分场景 2D 高斯热区 + 满3s资格确立后入账 EMA
│   │   ├── src/overlay_trie.rs     # 4 层 mmap 原子热切换词库 + 逐词 source_flags & allowed_flows 双位掩码
│   │   ├── src/en_whitelist.rs     # TNENW1 双布局 14 键预索引次选英文白名单（O(key_len)）
│   │   ├── src/tngm_lm.rs          # TNGM1 高覆盖 N-gram 零拷贝加载器（log10 自动乘 LN_10 转 ln）
│   │   ├── src/dict_importer.rs    # .scel / .dict.yaml / .txt / .csv 按 import_id 可取消限流转换器(.bdict弹性)
│   │   ├── src/decoder.rs          # CandidateBatch + default_candidate_id + 去/m音节加权UserBonus + w_prev + 池内外隔离
│   │   ├── src/neural_rerank.rs    # ONNX Runtime / MNN / llama.cpp + 单目标 Last-Wins 异步队列
│   │   ├── src/user_dict.rs        # 独立次数晋升 / 最严 allowed_flows 继承 / 指数衰减
│   │   ├── src/personal_stats.rs   # 逐词 WordSeg 提取 / Bigram / 跨笔连续回删 3s 队列 (redb/SQLite)
│   │   └── src/backup_crypto.rs    # TNBAK1 .tnbak 加密导出(ExportSnapshotHandle) + restore_id staging
│   ├── crates/uniffi/              # Android UniFFI 绑定导出 crate (.so)
│   └── crates/python-binding/      # Linux PyO3 + maturin 导出 typeneo_core_py
├── app/src/main/java/
│   └── com/typeneo/
│       ├── di/                     # 公共装配、C-6 PrefStore 持久化、BackupCoordinator 与同步桥 (Agent-0)
│       ├── storage/                # 独立数据层：PhraseStore & ClipboardStore（实现 C-2 存储端口, Agent-0）
│       ├── legacy/                 # N/A (全新独立工程，不保留旧工程兼容；W1-00 LegacyMigrator 已裁剪)
│       ├── ime/                    # L2 (:ime 进程)
│       │   ├── host/               # TypeNeoImeService.kt & PermissionProxyActivity.kt (Agent-3)
│       │   ├── keyboard/           # KeyboardCanvasView.kt (14/26键 + 预留常驻栏 + 外层气泡, Agent-3)
│       │   ├── topbar/             # TopBarStateMachine.kt & SuffixSuggester.kt (PendingInputIntent + 精准节流, Agent-3)
│       │   ├── voice/              # VoiceOverlayView.kt & VoiceSessionTxn.kt (AudioCaptureMode + Pipe EOF + 5终态, Agent-3)
│       │   ├── guard/              # EditorGuard.kt (InputCapabilityPolicy 交集矩阵 + allowEnWhitelist + readable_source_mask, Agent-3)
│       │   ├── panels/             # 123/符号/表情/Grapheme光标/剪贴板UI/BigBang/4x3菜单/改写/双目标问AI(AskBufferPort), 消费 C-2 存储端口 (Agent-4)
│       │   └── capsule/            # 默认关闭的可选全局悬浮胶囊 (Agent-4)
│       ├── dict/                   # LocalEcoScanner.kt (SOURCE_LOCAL_ONLY) & HotwordSyncWorker.kt (Agent-5)
│       ├── ai/                     # PrivacySanitizer / ByokGateway / AsrRouter / ContextProvider (Agent-5)
│       ├── worker/                 # :ai_worker 独立进程 (Pipe EOF 消费 + 引用计数回收 + ModelDownloader, Agent-5)
│       └── settings/               # 4 视图防截断原生设置页 (Overview / ByokList / ProviderEditor / DictManager, Agent-6)
└── colab-pipeline/                 # Google Colab 训练与 L1-L4 同源漏斗评测 (Agent-1)
    ├── 01_corpus_and_dict.ipynb    # 20-30万词建设 + 同文本重编码布局碰撞矩阵
    ├── 02_kenlm_to_tngm1.ipynb     # 高覆盖 3/4-gram + TNDAT1/TNGM1/TNENW1 三产物编译与黄金读分核对
    ├── 03_rerank_train.ipynb       # 隔离开发集硬负样本挖掘 + 大参数精排训练导出
    └── 04_funnel_benchmark.ipynb   # 非高斯噪声 + Top8-Top1上限 + 统一分母 ΔTop1 + 快速空格主表 + L1~L4 漏斗
```

### 5.2 体验优先版精确性能、刷新率与内存判定标准（无文件大小阻断红线）
所有资源文件大小（APK、词库、语言模型、运行库）**仅记录趋势、绝不作为发版阻断条件**；统一以精确可判定的三段延迟分位数、刷新率帧表现、预热+观测窗口内存红线与准确率底线作为发布依据：

| 考核维度 | 具体指标与起止口径 | 精确目标值、硬上限与测量平台 |
| :--- | :--- | :--- |
| **延迟 1 · 按键视觉反馈** | `ACTION_DOWN` $\to$ 渲染完成与首个实际呈现帧（中端 ARM64 真机，输入长 $1\text{--}20$ 键，冷/暖启动分报） | 真机 `Macrobenchmark`：按 $60\text{ Hz}$（$16.67\text{ ms}$）与 $120\text{ Hz}$（$8.33\text{ ms}$）分别报告渲染完成、首个可用帧与错过帧率；目标 **$P99 \le 16\text{ ms}$** |
| **延迟 2 · 首轮候选数据就绪** | `ACTION_UP` $\to$ 一阶段首轮 `CandidateBatch` 数据就绪（屏幕实际首帧按刷新率另报） | 桌面 `Criterion`：目标 $\le 5\text{ ms}$、$5\text{--}8\text{ ms}$ 审查告警、$> 8\text{ ms}$ CI 阻断；真机端到端就绪 **$P95 \le 5\text{ ms}$、$P99 \le 8\text{ ms}$** |
| **延迟 3 · 异步精排就绪** | 一阶段完成 $\to$ Top-8 完整覆盖候选重排就绪（单目标 Last-Wins 队列，绝不阻塞首轮） | 真机 ARM NEON/FP16：**$P95 \le 15\text{ ms}$、$P99 \le 25\text{ ms}$**，单次 $> 50\text{ ms}$ 暂停跳过并释放缓存；另报实际替换率与未生效原因 |
| **分场景内存与阻断条件** | 5 分钟预热 + 30 分钟连续高强度观测窗口；分列匿名页、`mmap`、总 PSS、峰值与任务后恢复稳态值（`:ime` / 导入 / `.tnbak` / 精排加载 / `:ai_worker`） | 同设备基线对照；**阻断条件**：30 分钟稳态期匿名 PSS 净增长超过基线容忍上限（如 $> 15\text{ MB}$ 或持续单调上涨）、触发 LMK 强杀、或导入/备份/`:ai_worker` 结束后 60 秒内存未回落至稳态区间 |
| **安装包与资源交付** | 基础包内置核心词库与 `TNGM1`，安装开箱即用、无主动操作零后台网络；大精排与离线包按显式下载偏好获取（失败无缝降级纯首轮） | 不设文件大小门槛；仅核心资源损坏阻断 A，仅可选精排异常且可彻底禁用阻断 B |

---

## 六、实施周期与 M3 三项独立发布决策

> **执行口径**：实际施工严格以多 Agent 5 周并行路线图 **`typeneo_multi_agent_execution_plan.md`** 为准（无需重排 5 周计划）：
> * **D1–D3（Wave 0 分项冻结）**：确认全新独立工程包名 `com.typeneo.ime` 与服务 `com.typeneo.ime.host.TypeNeoImeService`（`W1-00` 裁剪为 `N/A`）、基于 `typeneo_core_engineering_tables.md` 冻结 `C-1` ~ `C-6` 与两类黄金样本、锁死全仓库维护人；
> * **D4–D8（`W0-04` 小样本与二进制解析器骨架接线）**：在 D9 正式资产就绪前，由 Agent-0/2/3 先用 `contracts/binary_format_spec.md` 与 `golden_sample/` 打通 `TNDAT1` / `TNGM1` / `TNENW1` 二进制解析器骨架及 Android–Rust–`finish_commit`（含 `reconcile_commit_range`）全链路，大幅降低 D13–14 集中联调风险；
> * **D9–D14（M1 真实首轮 Alpha）**：D9 交付可一起加载的 `TNDAT1` + `TNGM1` + `TNENW1` 三产物，D13 交付 `.so` 与 `typeneo_core_py` Wheel，D14 真机跑通真实首轮引擎与全部黄金纠错/隐私用例；
> * **D15–D26（M2 进阶闭环，D26 硬截止，D27–28 缓冲）**：接入多笔逐词 3s 回滚、5 气泡 Composing 语音（管道 `EOF` + 5 终态）、完整 1 条真实 BYOK/ASR 路由、双目标问 AI 与 `restore_id` 跨库迁移；精排加载器用固定小权重提前并行，真权重以可关闭开关合入；
> * **D29–D35（M3 三项独立发布决策）**：
>   1. **决策 A（核心 RC 是否发布）**：**首轮关闭精排时的同布局核心准确率底线独立达标** + 核心打字/G-1~G-3/多笔 3s 回滚/双目标隔离/隐私矩阵/完整 1 条真实 BYOK&ASR（分别验证识别成功、后处理成功与系统回退可观测）/4 视图设置页/旧版升级回退 100% 达标 + 核心资源无损无泄漏 + 视觉/首轮延迟达标即发布（**不含任何文件大小门槛**）；
>   2. **决策 B（神经精排是否默认启用）**：在同一首轮候选池、同一独立终评集上按统一分母 $\Delta\text{Top1}$ 与预先锁定的配对显著性判据达标，快速空格主表与短词退化、真机延迟（$P95 \le 15\text{ ms}$ / $P99 \le 25\text{ ms}$）与内存均达标才默认开启，否则默认关闭首轮发版（缺席项标「不适用」绝不计作通过）；
>   3. **决策 C（资源体积仅趋势观察）**：绝不因文件大小超出参考区间阻断决策 A 或 B。