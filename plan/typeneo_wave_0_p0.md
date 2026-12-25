# TypeNeo 核心工程裁决表（Wave 0 分项冻结定稿版 · P0 修订）

> **最高设计原则**：**一切以极致打字手感、高准确率与零误操作为第一优先级**。本版本全面取消模型体积与包体硬限制，100% 吸收《Wave 0 冻结前复审意见》及架构复审全部 P0 修正项，作为 Wave 0 编写并冻结 `C-1` 至 `C-6` 的**唯一语义裁决源**。

### 0. 文档体系、裁决顺位与实际路径映射

若下游文档或原型演示与上游裁决存在出入，**一律以顺位靠前者为准**：

| 裁决顺位 | 逻辑文档名 | 仓库实际文件路径 | 角色定位 |
| :---: | :--- | :--- | :--- |
| **①** | `typeneo_core_engineering_tables.md` | `typeneo_wave_0_p0.md` | **本文件** · Wave 0 冻结 `C-1` 至 `C-6` 的唯一语义底表 |
| **②** | `typeneo_14key_dev_plan.md` | `typeneo_14_wave_0.md` | 全系统开发方案（架构、算法、交互、隐私与验收标准） |
| **③** | `typeneo_multi_agent_execution_plan.md` | `typeneo_agent_wave_0.md` | 多 Agent 并行开发路线图、契约冻结清单与 WBS 任务卡 |
| **④** | `typeneo_iflytek_14key.html` | `typeneo_14_wave_0-v2.html` | UI 与交互视觉原型（模拟服务与演示数据量不计产品缺陷） |
| **⑤** | 冻结契约与真源规范 | `contracts/`（含 `rust_ime_core.udl`、`ime_ui_ports.kt`、`ai_ports.kt`、`IAiWorkerService.aidl`、`asset_manifest.schema.json`、`xiaohe_syllable_table.json`、`binary_format_spec.md`、`pref_ports.kt`） | `C-1` 至 `C-6` 冻结接口、410 音节表与二进制字节级规范 |
| **⑥** | 确定性黄金样本 | `test-fixtures/golden_sample/`（`ranking_fixtures.json`、`interaction_fixtures.json`） | 排序确定性 + 交互状态机双类黄金样本 |

---

## 表一：全输入状态转换、统一提交意图与纠错裁决表

### 1.1 硬架构原则：面板与输入目标彻底解耦
**核心铁律：面板只决定显示内容，输入目标（`InputTarget`）决定写入位置。**
* 系统仅有两个输入目标：`InputTarget.HostEditor`（外部宿主应用输入框）与 `InputTarget.AskPanel`（问 AI 追问框）。
* **IME 窗口焦点与内存缓冲铁律（`AskBufferPort`）**：IME 窗口必须始终保持 `WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE`，严禁抢占宿主窗口焦点；`AskPanel` 通过 `C-2` `AskBufferPort` 维护内存级 `Editable`/缓冲与自绘光标渲染器，软键盘与 `InputMethodService.onKeyDown` 转发的物理键盘事件统一经 `InputActionDispatcher` 写入该缓冲。
* 在任一目标内打开**展开候选网格、符号面板、`123` 数字键盘、表情面板、执行退格/撤销并返回键盘**，全部**继承发起时的 `InputTarget`**，严禁因 `switchPanel` 切换页面把目标重置回 `HostEditor`。
* `HostEditor` 与 `AskPanel` 各自持有完全独立的引擎会话句柄（或全部 `C-1` 调用显式携带 `(target, session_id)`）、编码缓冲、锁音/钉字约束、候选批次、撤销快照与 `edit_version`。
* 只有用户显式点击回答卡片的**「上屏到宿主」**按钮，才是受控的跨目标操作（执行前必须重新校验当前 `HostEditor` 的 `session_id` 与有效策略）。
* 面板普通收起仅暂停 `AskPanel` 自身并在同一 `HostEditor` 会话内保留追问历史，**恢复时必须立刻重算或重新绑定当前有效批次并刷新顶栏**；开启「新对话」换发独立 `conversation_id` 并清空追问未提交编码、撤销、历史与旧回调；宿主切框、进入敏感输入框或结束无痕模式时，一次性销毁其下全部目标及映射。

### 1.2 统一一次性待提交意图（`PendingInputIntent`）与并发手势规则
将**快速空格、标点键、上滑符号、切英文、切 `123`/`符` 面板**全部纳入同一种一次性待提交意图模型：
* `PendingInputIntent` 携带：`(target, session_id, input_rev, edit_version, intent_kind, payload, visible_batch_ref)`。
* **按下已有本版可见候选**：UI 层（`TopBarStateMachine`）在手势 `ACTION_DOWN` 至 `ACTION_UP/CANCEL` 期间持有当前可见 `CandidateBatch` 的不可变快照引用；引擎侧同步保留同一 `input_rev` 的最近 2 个批次（首轮 + 精排）供 `prepare_commit` 按 `(batch_id, candidate_id)` 精确查表，绝不因精排到达覆盖仍在按压中的可见项。
* **按下时本版首轮尚未返回**（例如刚钉完「发」瞬间立刻点逗号）：登记一次性 `PendingInputIntent`，**仅等待当前 `input_rev` 的首轮结果（绝不等异步精排）**，首轮到达后一次性执行整句 + 标点/切面板；期间发生切框、重锁、再编辑、手势取消或等待超时均立即作废旧意图。
* **手势优先判定**：同一按压先判定短按 / 横滑 / 长按手势，确认短按后才允许触发提交；等待期间再次按空格、长按或横滑，新交互取消未决意图并按最新手势处理。
* **整句成功、后续标点失败**：整句按键区间仅消费一次，仅提示标点未写入（若宿主支持合并单次写入，可原子合并提交并分别标记词段与标点范围）。
* **写入进行中敲入下一键**：将新键排入本次写入回调之后处理，或严格只消费原计划对应的前缀按键区间，迟到确认绝不清掉后续新键、绝不重复提交。

### 1.3 核心输入状态 $\times$ 操作裁决矩阵

| 当前状态 | 软键点击 / 物理键盘 | 选读音 / 钉汉字 / 点候选 | 空格键（短按 / 横滑 / 长按） | 退格键（短按 / 左滑 / 右滑） | 标点键 / 上滑符号 / 切面板 / 回车 | 切中英文 / 切框失焦 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`IDLE_ZH`**<br/>（中文 14 键空闲） | 软键：按二维高斯落点概率入栈进入 `COMPOSING_ZH`。<br/>物理键：使用显式 **`PhysicalKey(char)`** 枚举入栈（单键、双码、混输与退格后恢复均沿用精确字符）。 | 无候选条；顶栏展示空闲工具栏。 | **三选一互斥**：<br/>① 短按：输出空格；<br/>② 横滑：按 Grapheme 移动光标；<br/>③ 长按 $\ge 200\text{ ms}$：进语音（若策略允许）。 | 短按：普通框按 **Grapheme Cluster** 删除 1 个可见字符；**禁读上下文的敏感/密码框直走宿主安全删除（绝不偷读前文）**。<br/>左滑：无编码时**严禁批量删宿主草稿**。 | 标点直接上屏；切 `123`/`符` 直接切换等高面板；回车按 `EditorInfo.imeOptions` 执行（发送 / 搜索 / 下一项 / 完成 / 换行）。 | 同框点 `中/英` $\to$ `IDLE_EN`；宿主切框 $\to$ 销毁其下全部目标会话，再按表二能力交集切换键盘。 |
| **`COMPOSING_ZH`**<br/>（中文 14 键编码中，含完整键对、奇数尾键与白名单混输） | 继续入栈并递增 `input_rev`；常驻音节栏从空闲起预留固定宽度，**键中心零位移**。<br/>任何新按键立即作废旧 `input_rev` 的冻结批次、未决意图与旁路精排。 | **默认完整候选铁律**：只要存在完整键对，候选首位、浮窗路径、空格与标点预提交**强制共用同一个覆盖全部完整键对的 `default_candidate_id`**，前缀词不得抢占默认位。<br/>**高频英文白名单混输分支（`TNENW1` / `allow_en_whitelist`）**：中文态保留受白名单约束的轻量混输分支（仅匹配内置 $2{,}000\text{--}5{,}000$ 高频科技/日常英文词，如 `app`/`bug`/`pdf`/`wifi`/`ok`/`api` 等，按 `binary_format_spec.md` 为 `Standard14`/`LowConflict14` 预建 14 键索引），作为次选候选挂载且**不污染默认中文整句**（奇数尾键如 `OP DF DF` 下空格仍仅提交 2 键中文默认，显式点击 `pdf` 才消费全区间 `[0, 3)` 归零）；当无合法中文整段但命中白名单英文词时，允许用户显式点选上屏而不卡死。<br/>**点前缀词（如「你在」）**：仅消费前 $2k$ 键，余键与锁音/钉字左移，旧批次作废。<br/>**无合法整段且未命中白名单，或仅 1 枚软键**：`default_candidate_id = None`（**严禁自动退化为前缀或伪拉丁词，严禁把无解当作提交成功**），提供显式单字母选择或无解提示。<br/>**三分锁音动作**：「**全部**」（仅清临时筛选）、「**解锁本段**」（保留他段锁）、「**全部解锁**」；隐藏音节栏时点编码段仍可弹出浮层/候选区临时选音（不挤窄键区）。 | **有完整键对**：经统一 `PendingInputIntent` 提交同版本 `default_candidate_id`。<br/>**`ZX BN GH`（偶数对 + 奇数尾键）**：提交「小」消费前 2 键并**保留 `GH`**。<br/>**本版首轮未到**：登记一次性 `PendingInputIntent` 等待首轮后执行一次（绝不提交上一版）。 | 短按：弹出末尾 1 键，递增 `input_rev`，清理越界槽位锁音/钉字与焦点。<br/>**左滑**：仅清当前待定编码，保存**完整快照**（按键/物理字符 + 触点 + 锁音 + 钉字 + 焦点），弹「撤销」；**一次手势唯一终态**，右滑取消回撤后松手不触发单删。 | **全偶数键对**：标点、**上滑符号**与切 `123`/`符` 共用统一 `PendingInputIntent`（先提交 `default_candidate_id` 成功后再执行外层动作，失败则中止外层动作）。<br/>**含奇数尾键（如 `ZX BN GH`）**：点击标点、上滑符号、切英文或切数字面板均走同一守卫——**停在尾码并提示补齐或清除**，绝不静默丢键或把中文尾码带入英文。<br/>**回车键**：编码态执行「重输」。 | **同框手动切英文**：全偶数键对先提交 `default_candidate_id` 再切 `IDLE_EN`；含奇数尾键提示补齐或清除。<br/>**宿主切框 / 失焦**：作废未提交编码与快照，绝不写入新框。 |
| **`SPOT_EDIT_ZH`**<br/>（编码浮窗定点选音 / 钉字态） | 软键与物理字母共用同一套状态转换：先退出定点聚焦，在末尾追加并递增 `input_rev` 回 `COMPOSING_ZH`。 | **按槽维护相容的读音与汉字集合**：<br/>① 点读音 $\to$ 写入 **`SyllableLock(slot, code)`**，重算整句并仅解除同槽不兼容 `CharPin`；若再点已锁读音而同槽仍有 `CharPin`，**先按 `CharPin` 筛出相容读音再决定显示与学习路径**（消灭 `法(da)` 错配）；<br/>② 点具体字 $\to$ 写入 **`CharPin(slot, char)`**（最高优先级硬约束，禁止被词频或精排覆盖）并立刻清除手势冻结态回 `COMPOSING_ZH`。<br/>手动选音基于原始键对枚举全部 $410$ 合法音节。 | 软空格与物理空格共用同一规则：**确认当前局部纠错**并退出 `SPOT_EDIT_ZH`（不直接触发外层标点或整句上屏）；再次按空格才提交 `default_candidate_id`。 | 软/硬退格统一先退出 `SPOT_EDIT_ZH` 并弹出末尾 1 键；焦点越界则同步回退至前一个完整音节或置空。 | 统一先退出 `SPOT_EDIT_ZH` 并清除局部冻结态，再经 `PendingInputIntent` 按 `COMPOSING_ZH` 的 `default_candidate_id` 执行（刚钉完「发」瞬间点逗号也能等新版首轮到达后完整输出「你在发什么，」）。 | 同框切英文：先退出定点态并按 `COMPOSING_ZH` 规则处理。<br/>宿主切框：立即作废全部状态。 |
| **`IDLE_EN`**<br/>（英文 26 键，无内置英文词典纠错） | 软键：直出当前大小写字母（`shift` 输完 1 字母回 `lower`）；**任何非 Shift 字母/按键或切框立即重置 `lastShiftTap = 0`**。<br/>Shift：单击切 `shift`；**连续双击**（$< 380\text{ ms}$）或**长按**（$\ge 350\text{ ms}$）锁 `caps`；解除 `caps` 立刻重置 `lastShiftTap = 0`。 | 满足表二 2.3 规则时顶栏切入 `SUFFIX_SUGGEST`。 | 短按：插入空格并按能力策略重算 `getCursorCapsMode()`。<br/>横滑：按 Grapheme 移光标。<br/>长按 $\ge 200\text{ ms}$：策略允许时进入 5 气泡语音。 | 短按：普通框按 Grapheme 删除，禁读框走宿主安全删除；刷新自动大写与联想。<br/>左滑：禁止批量删草稿。 | 上滑气泡统一挂至外层浮层（首排借用顶栏区并贴边限位）；回车映射 `imeOptions`。 | 同框点 `中/英` $\to$ `IDLE_ZH`。<br/>宿主切框 $\to$ 销毁旧目标会话并重置 Shift。 |
| **`SUFFIX_SUGGEST`**<br/>（`@` / `.` 联想态） | 输入字母/数字实时过滤前缀；输入空格、逗号、回车、点 `×` 或删掉触发符则退场。 | 点胶囊：原地替换触发符后的前缀并设 `suppressSuffix`。 | 关闭联想条并插入空格。 | 删 1 字符并实时刷新；删掉触发符即退场。 | 外接物理键盘时按需弹出极薄单行悬浮条（`Esc` 收起）。 | 切框立即关闭清空。 |
| **`VOICE_RECORDING` / `VOICE_WAITING_LLM`** | 录音与等待期间任何编辑入口（**含首个中文软键入栈进入编码、空格横滑、表情退格、光标操作、发送草稿**）必须先触发 `Interrupted` 中止旧语音等待，再处理本次输入。 | 5 气泡重叠区按**距圆心最近单选**（居中取消留优先容错边），高亮与松手动作共用唯一判定函数。 | **松手 = 结束收音并锁定后处理动作**；`pointercancel`、离开操作区与权限弹窗打断一律按取消处理。 | 等待中退格或移动光标：立即触发 `Interrupted` 停掉旧等待，**绝不盲写或还原旧坐标**。 | 不支持 Composing 的宿主仅在最终结果确定后一次性 `commitText`（绝不松手先写中间片段再二次覆盖）；分屏降级键盘内紧凑 5 键条。 | 失焦 / 切框 / 切目标 / 光标外部跳转：立即终止并按表三 3.2 五终态收尾。 |

### 1.4 规范 410 音节冻结、确定性黄金样本分类与「你在打什么 / 你在发什么」分支验收（写入 `C-5`）
1. **规范 410 音节静态表冻结（Python/Rust 双端唯一真源）**：
   * `C-5` 必须随契约附带完整的规范 410 音节小鹤双拼静态映射表（`contracts/xiaohe_syllable_table.json`），含完整 410 条 `code_to_display_pinyin` 与 411 条 `full_pinyin_to_code`（含 `"lo": "lo"`），**显式冻结 12 个零声母两码规则**（`aa` $\to$ a、`ai` $\to$ ai、`an` $\to$ an、`ah` $\to$ ang、`ao` $\to$ ao、`ee` $\to$ e、`ei` $\to$ ei、`en` $\to$ en、`eg` $\to$ eng、`er` $\to$ er、`oo` $\to$ o、`ou` $\to$ ou）以及 **`ü` 映射规则**（`nv` $\to$ nü、`lv` $\to$ lü、`nt` $\to$ nüe、`lt` $\to$ lüe，与 `v` 作韵母 `ui`、声母 `zh` 严格区分）。
   * 二进制资产（`TNDAT1`、`TNGM1`、`TNSHD1`、`TNENW1`）与 `.tnbak`（`TNBAK1`）的字节级布局统一以 `contracts/binary_format_spec.md` 为唯一真源；严禁出现非法零声母错码（如 `as` 映射「啊/阿」），`A1-01` 制表与 `A2-01` 解码必须引用同一份静态表。
2. **拆分为两类黄金样本**：
   * **排序确定性样本（Ranking Fixtures）**：固定 `layout_id`（如 `standard_v1`）、逐键显式来源（`SoftKeyTouch(key_id, x, y)` 或 `PhysicalKey(char)`）、上下文、词库/模型版本与初始个人状态，用于断言首轮 Top-1 与参考读分误差 $< 10^{-5}$；切布局（如低冲突布局下 `da` 为 `DG AS`、`fa` 为 `FH AS`）须按新布局重编码。
   * **交互状态机样本（Interaction Fixtures）**：直接给定批次与期望状态转换，独立验证锁音、钉字、部分上屏、尾键保留与撤销快照。
3. **「你在打什么 / 你在发什么」黄金分支用例**（标准 14 键物理序列 `BN UI · ZX DF · DF AS · UI DF · M ER`，固定触点使第 5 键偏向 `d`）：
   * **目标句 A**：文本「你在打什么」，小鹤双码 `ni zd da uf me`，全拼 `ni zai da shen me`；
   * **目标句 B**：文本「你在发什么」，小鹤双码 `ni zd fa uf me`，全拼 `ni zai fa shen me`；
   * **步骤 1–4**：① 输 10 键首轮得「你在打什么」，浮窗跟随实际路径；② 点第 3 段浏览——标准布局下 `DF AS` 亦含合法音节 `ds (dong)`，**要求至少能浏览 `da` 和 `fa`，浏览不锁定不学习**；③ 点 `fa` 锁音重算得「你在发什么」，旧 `da` 精排作废；④ 点单字「发」写入 `CharPin(2, "发")`；
   * **从步骤 4 钉字快照分出两条独立分支**：
     * **分支 A（G-1 跨模块验收，给前缀「你在」高于整句的分值）**：在钉「发」后直接点逗号 `,`（即使新版首轮尚未返回），经 `PendingInputIntent` 输出**「你在发什么，」**，余键为 $0$，绝不留 6 枚尾键或复用局部批次；
     * **分支 B（撤销与部分上屏验收）**：从同一钉字快照左滑清空 $\to$ 撤销（100% 还原 10 键、触点、锁音、钉字与焦点）$\to$ 点前缀词「你在」$\to$ 仅消费前 4 键、余 6 键且槽 2 的锁音/钉字约束平移至剩余 6 键的槽 0。
4. **小鹤样本勘误铁律（零脏词、零特判）**：
   * `爹 / 跌 / 叠` $\to$ **`dp`**（彻底删除 `dt -> die` 特判）；`分` $\to$ **`ff`**；`非` $\to$ **`fw`**；`上 / 商` $\to$ **`uh`**；`啊 / 阿` $\to$ **`aa`**；`人工智能` $\to$ **`rf gs vi ng`**；
   * 剔除所有非同音脏样本（`yuyb` 不混「原因」、`ulpb` 不混「商品」、`vf hc` 不混「正好」、`ng` 不混「弄」、`vy` 不混「专/转」、`dy` 严格仅出单字）。

---

## 表二：输入框类型隐私、能力权限与数据流隔离矩阵

### 2.1 能力策略合成铁律：多规则严格取交集
系统采用统一能力策略对象 **`InputCapabilityPolicy`** 控制按钮显隐、手势入口、数据读写与网络出口，按固定次序逐层取交集：
$$\text{EffectivePolicy} = \text{BaseTypePolicy}(\text{inputType}, \text{variation}) \;\cap\; \text{IncognitoOverride} \;\cap\; \text{UserPrefs} \;\cap\; \text{HostCapabilities}$$
* `UserPrefs` **只能收紧、绝不能放宽**系统强制上限；解码会话显式传入 **`readable_source_mask`**，明确表达「仅基础库」对通讯录、应用名与个人库的读取隔离。
* 同框内收紧偏好时，立即使旧候选、待学习队列、热词导出缓存与未发送请求全部失效；宿主切框时先销毁旧会话下全部目标与流式计时器，再计算新策略与切键盘。

### 2.2 全类型 `EditorInfo` 能力上限矩阵

| 输入框类型（Android `EditorInfo`） | 自动切入键盘 | 自动大写 | `@`/`.` 后缀联想 | 读取宿主前文/选区 | 解码可读源 & 写/学/触控/回滚 | 帮写/改写 / 问 AI / 语音 | 剪贴板自动呈现 & 复制入历史 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **普通文本 (`TYPE_CLASS_TEXT`)** | 恢复上次中/英 | 英文态按 `getCursorCapsMode` | 收紧防误报规则（见 2.3） | 允许（按需节流） | 可读全源（遵偏好）；写/学/回滚遵偏好（敏感词与验证码硬拦截） | 允许（出口强制脱敏） | 均允许 |
| **邮箱框 (`EMAIL_ADDRESS` / `WEB_EMAIL_ADDRESS`)** | **英文 26 键** | 关闭 | **放宽开启**（`@` 邮箱 + `.` 域名） | 允许（节流前 48 字） | **`readable_source_mask = CORE_ONLY`**；**写/学/触控强制关闭**（手切中文仍关闭） | 语音与改写禁用；**问 AI 允许但默认打开空追问框**（严禁自动附带宿主文本，仅用户主动勾选附带才带入） | 允许 |
| **网址框 (`TYPE_TEXT_VARIATION_URI`)** | **英文 26 键** | 关闭 | **放宽开启**（`.` 域名） | 允许（节流） | **`readable_source_mask = CORE_ONLY`**；**写/学/触控强制关闭**（手切中文仍关闭） | 语音与改写禁用；**问 AI 默认打开空追问框**（同上） | 允许 |
| **数字 / 电话框 (`NUMBER` / `PHONE`)** | **`123` 数字键盘** | 关闭 | 关闭 | **强制禁止自动读取** | **可读核心以外全禁；写/学全禁** | **强制全禁** | 禁自动呈现与复制入历史；留主动单次粘贴 |
| **无痕模式 (`IME_FLAG_NO_PERSONALIZED_LEARNING`)** | 保持类型对应键盘 | 同基础类型 | 仅基础规则 | 仅内存会话内（退出即清） | **`readable_source_mask = CORE_ONLY`；写/学/触控/回滚强制全禁** | 可选允许问 AI（**严格单轮无历史**，切框/关闭即销毁，顶栏标「无痕」） | 禁自动呈现与复制入历史；留主动粘贴 |
| **密码 / 可见密码 / PIN 框 (`PASSWORD` / `WEB_PASSWORD` / `VISIBLE_PASSWORD` / `NUMBER_PASSWORD`)** | 密码/可见密码 $\to$ **英文 26 键**<br/>PIN $\to$ **`123` 数字键盘** | **强制关闭** | **强制关闭** | **强制禁止自动读取**（含退格直走宿主安全删除，不偷读前文） | **`readable_source_mask = CORE_ONLY`；写/学/触控/回滚强制全禁** | **强制全禁**（含追问麦克风与全部 AI 按钮） | **强制禁自动呈现，光标复制/剪切严禁写入内部历史**（仅留系统主动粘贴，不取内部列表首项） |
| **不兼容 Composing 宿主** | 按基础类型 | 按基础类型 | 按基础类型 | 回读校验失败时降级 | 受上述交集约束 | 语音仅气泡预览，**最终结果确定后一次性 `commitText`** | 按基础类型 |

### 2.3 `@` / `.` 智能后缀联想收紧裁决与节流范围
1. **精确节流范围**：**联想未展示且本次没有触发符（`@` / `.`）时，后缀模块绝不新增 `getTextBeforeCursor` 调用**；联想已展示时优先使用本地增量缓存，仅当前缀失效或退格越界时刷新前 $48$ 字（上下文解码与语音读取单独归因）。
2. **`@` 邮箱触发**：`EMAIL` 框直接触发；普通框要求 `@` 前为合法用户名 `[\w.+-]+$`（排除独立 `@` 与社交 `@某人`）。
3. **`.` 域名触发**：提取点号前连续非空白片段 `head` 与点号后前缀 `prefix`：
   * **硬排除**：`head` 末尾为 `.`（`wait..` 第 2 点撤回）；**在普通框下直接对 `head` 本身**排除单字母缩写 `/(?:^|\.)[a-zA-Z]$/`（修复 `e.g.` / `i.e.`）并排除版本号 `^v\d+$`（如 `v2.` / `v10.`）；**彻底移除对普通框长度 $\ge 4$ 英文词的宽松放行**（消灭 `meeting.`、`ok.`、`thanks.`、`Hello.` 等误报）；
   * **放行条件**：`EMAIL` / `URI` 框（`URI` 框豁免单字母域名限制，放行 `x.com` / `g.cn` / `t.co` 等短域名），或 `head` 含 `@`（`abc@163.`），或含 `www.` / `://`，或普通文本下 `head` 具备强域名信号（含数字混排如 `web3.` / `51job.` 且不命中 `^v\d+$`，或多段如 `docs.typeneo.`）。

### 2.4 隐私数据流、热词先选后滤与凭据可撤销迁移红线
| 维度 | 强制工程规则 |
| :--- | :--- |
| **逐词 `source_flags` + `allowed_flows` 双字段** | 每条词条与候选同时携带来源集合位掩码 **`source_flags: u32`**（`CORE / EXT / CONTACTS / APPS / USER`）与独立允许流向 **`allowed_flows: u32`**；合并、晋升、备份恢复时严格对 `source_flags` 取并集、对 `allowed_flows` 取交集（命中 `CONTACTS` 永久继承 `LOCAL_ONLY`）。 |
| **热词「先选引擎、再过滤导出」与音频归属权（`AudioCaptureMode`）** | `C-3` 先敲定本次实际生效的 ASR 引擎作用域，再按该作用域向 `C-1` 拉取经 `allowed_flows` 过滤的热词并决定 **`AudioCaptureMode`**：`OFFLINE_SENSEVOICE` / `CLOUD_ASR` 使用 **`IME_PIPE_PCM`**（`:ime` 单方采音写入 `pcmSinkPipe`）；`SYSTEM_ASR` 使用 **`SYSTEM_OWNED_MIC`**（`pcmSinkPipe == null`，`:ime` 严禁开 `AudioRecord` 防 Android `< 13` / OEM 争抢麦克风）。严禁会话中途从云端 ASR 实时回退至 `SystemNativeAsr`；松手后批量回退仅针对已缓冲 PCM 提交至离线 SenseVoice 或其他云端端点，且必须重新按回退作用域过滤热词。 |
| **纯离线不静默越界 & 零后台静默网络** | 显式选择「仅离线」且本机包不可用时，明确提示不可用，严禁静默切系统或云端。基础包安装即用，无主动操作零后台联网（彻底废除“首启静默下载”）。 |
| **统一脱敏分层与显式未配置解绑** | 区分强制规则（手机/身份证/银行卡 `bank`/API Key）与可选规则（邮箱）；取消勾选或删除供应商后该场景进入明确 **`Unconfigured`（未配置）态**（自动回退需独立开关，绝不悄悄回落 DeepSeek）。 |
| **旧凭据可撤销迁移 & 改端点重授权** | ~~`W1-00` 迁移旧网关凭据~~：**N/A (全新独立工程，不保留旧工程兼容)**（无 `com.typefree.ime` 旧目录或旧凭据迁移）；用户修改已绑定供应商的 `baseUrl` 后，**测速与正式请求均须先通过重新授权确认**（模型列表热更新绝不改端点）。 |

---

## 表三：候选快照、事务一致与异步回写失效协议

### 3.1 统一强类型区间与四大核心事务契约（`C-1` ~ `C-4`）
**区间类型强隔离铁律**：在 `C-1` / `C-2` 中将 **`KeyRange`**（按键索引）、**`SlotRange`**（音节槽索引）、**`Utf16Range`**（宿主 UTF-16 偏移）与 **`GraphemeCount`**（用户可见字符数）定义为互不隐式转换的强类型，全部区间统一采用**左闭右开 `[start, end)`**。

| 事务对象 | 必填标识与关键字段 | 不可变约束（Invariants） |
| :--- | :--- | :--- |
| **`CandidateBatch`** & **`finish_commit`**<br/>（解码批次与结果回传，`C-1` + `C-2`） | `target: InputTarget`, `session_id: u64`, `input_rev: u64`, `batch_id: u64`, `is_reranked: bool`, **`default_candidate_id: Option<u64>`**, `items: Vec<CandidateItem>`（含稳定 `candidate_id`, `text`, `syllable_path`, `consumed_keys: KeyRange`, **`word_segments: Vec<WordSeg>`**, `source_flags: u32`, `allowed_flows: u32`, `alt_paths`） | 1. 引擎按目标维护独立句柄（或全部方法显式带 `(target, session_id)`），补异步精排回传 `on_rerank_batch`、取消 `cancel_rerank` 与会话结束 `end_session`；<br/>2. **两阶段提交 + 乐观区间与异步校准**：`prepare_commit` 返回 `CommitPlan(commit_id, text, consumed_keys)`；宿主 `commitText()` 返回后，由 `C-2` 调用 **`finish_commit(commit_id, WriteResult, written_range: Option<Utf16Range>, range_confidence: RangeConfidence [Optimistic / Verified / Unknown], monotonic_ts_ms)`** 回传结果：<br/>   - `Committed`：消费约定 `KeyRange`；因 Android `commitText()` 不直接返回坐标，允许先以乐观推算的 `[min(selStart, selEnd), min(selStart, selEnd) + text.length)` 标记 `Optimistic` 推进（兼容反向选区替换），待收到匹配的 `onUpdateSelection()` 回调后经 **`reconcile_commit_range`**（或 **`reconcile_commit_ranges_up_to`**）升级为 `Verified`（宿主合并多次选区回调时，偏移累积吻合则一并升级前序 `Optimistic` 提交）；若超时未收到、返回 `-1` 或发生坐标跳变，则降级为 `Unknown` 并跳过依赖坐标的跨笔回滚，避免误删误罚；<br/>   - `Failed` / `Cancelled`：保留当前有效编码，中止外层动作；<br/>   - `Uncertain`：停止自动重发（连下一次空格也不得隐式重试），可核对先核对，否则提示用户主动重试或清除；重复/迟到回调幂等，至多学习一次。 |
| **`CommitRollbackTxn`**<br/>（多笔逐词回滚队列与触控统一结算，`C-1` + `C-2`） | 有界多笔提交队列，每笔含 `commit_id`, `session_id`, `committed_ts_ms`, `range_confidence`, `staged_touches`, `word_segments: Vec<WordSeg>`（每段含 `seg_idx`, `slot_range: SlotRange`, `cand_utf16_range: Utf16Range`, `host_utf16_range: Utf16Range`, `source_flags`, `allowed_flows`, `eligibility: Staged / CancelledPositive / RolledBack`, `penalty_applied: bool`） | 1. **彻底解决触控 EMA 时间窗冲突**：**删除“进入下一合法提交即提前合入触控 EMA”的规则**。每笔提交自各自 `Committed` 时刻独立计时 $3\text{ s}$，触点样本随该笔暂存至满 $3\text{ s}$ 且学习资格仍有效时才正式合入 EMA（支持跨笔连续回删）；<br/>2. **逐词求交与去重**：每次退格依据实际删除区间与队列各 `WordSeg` 求交，区分为「完整删回 / 局部受损 / 未触及」，以 `(commit_id, seg_idx)` 去重；删掉依赖词时撤销对应 Bigram 一次并还原正确 `prev_word`；<br/>3. **选区删字与处罚/正学习分离**：仅可证明从原提交末端向前连续选中的后缀允许触发回滚与惩罚；其余选区或普通插入（如「小河，」连删两次，G-3）**中止处罚资格，同时取消受损词条的本次正向学习（词频/晋升/搭配）与触点入账**，不因链中断而照常晋升。 |
| **`VoiceSessionTxn`** & **`C-4` 管道定案**<br/>（5 气泡语音事务，`C-2` ~ `C-4`） | 严格区分 `session_id`、`voice_txn_id` 与单轮采音 **`capture_id`**；含 `orig_selected_text`, `orig_range: Utf16Range`, `composing_range: Option<Utf16Range>`, `wrote_composing: bool`, `stage: Recording / AsrFinalizing / LlmWaiting / Committed / Cancelled / TimeoutFallback / Interrupted`, `asr_stop_deadline_ms`, `asr_final_ready_ms` | 1. **松手语义统一**：松手 = 结束收音并锁定后处理动作；不支持 Composing 的宿主仅在最终结果确定后写一次（见 3.2 五终态表）；<br/>2. **`C-4` 单一音频传输、防死锁与非阻塞 Binder 定案**：统一采用 **单向 `ParcelFileDescriptor` 管道（Pipe）+ `:ime` 生产端有界无锁环形队列**（$2\text{ s}$ PCM `16kHz / 16-bit / mono`）。`:ime` 采音回调只写环形队列，由**独立后台 IO 线程**向管道写端推流；满队由 `:ime` 丢最旧帧并随元数据上报 `dropped_frames` 缺口；结束收音时 `:ime` 写完尾帧后显式 **`close()` 管道写端产生 `EOF`**，`:ai_worker` 读至 `EOF` 才确认尾帧消费完毕并触发最终识别（控制面 `finishAudioDeadline` 仅作截止兜底）；**三大强契约**：① `openAsrSession` 返回后 `:ime` 必须立即 `close()` 本地 `readPipeFd` 副本（防 64 KB 缓冲满死锁）；② `:ime` 严禁在主线程调同步 Binder，`:ai_worker` 严禁在 `openAsrSession` 的 Binder 线程阻塞等待模型加载；③ `cancelAsrSession` 为 `oneway`，`:ai_worker` 必须维护有界 `(voiceTxnId, captureId)` 取消墓碑集合防乱序泄漏；<br/>3. **写端异常防护**：若 `:ai_worker` OOM 被杀、卡死导致写端抛出 `IOException / EPIPE` 或触发 `DeathRecipient`，后台 IO 线程立即关闭写端并按表三 3.2 终态②收敛，**绝不阻塞主线程或 `AudioRecord` 采音线程**。 |
| **`AiActionTxn`**<br/>（改写/帮写/问AI，`C-2` + `C-3`） | `ai_txn_id`, `target`, `session_id`, `edit_version`, `policy_rev`, `read_scope: FullText / PartialSnippet / Unreadable`, `anchor_range: Utf16Range`, `full_draft_hash: u64`, `context_window_hash: u64`, `sanitized_request`, `placeholder_map` | 1. **空草稿与上下文防盲覆盖**：全文操作比对整份草稿哈希，片段操作比对选区及前后邻近上下文哈希，并联合校验 `(target, session_id, edit_version, policy_rev)`；<br/>2. 锚点失效时**严禁自动追加或替换**（修复 `selectionStart == 0` 误判末尾 Bug），仅提供用户显式选择的「插入到当前光标」或「复制」；跨宿主会话旧结果直接作废。 |

### 3.2 语音松手后 5 种终态精确裁决表

| 语音结果场景 | 宿主最终动作（唯一终态互斥） |
| :--- | :--- |
| **① 明确取消、权限打断、`pointercancel`、离区或无有效语音** | 未写入则不动宿主；仅当 `wrote_composing == true` 且仍拥有原 `composing_range` 时恢复原文与选区。 |
| **② ASR 无最终结果、断连、`EPIPE` 或 $3\text{ s}$ 收尾截止超时** | **严禁把中间片段当成最终识别自动上屏**；按未完成处理，清理临时区并提供轻提示入口由用户主动决定是否保留该中间片段。 |
| **③ ASR 有最终结果，但顺句/翻译失败或 $4\text{ s}$ 超时** | 若原目标与会话仍有效，按约定回退规则**只落一次最终 ASR 原文**，并明示后处理未完成（迟到响应直接丢弃）。 |
| **④ 语音转「问 AI」** | 等待 ASR 最终转写作为提问内容；原宿主仅在仍拥有临时区间时还原；回答等待用户主动点「上屏到宿主」。 |
| **⑤ 等待期间任何手动编辑（含首枚中文软键入栈）、改选区、切目标或切框** | 立即触发 `Interrupted` 停掉旧等待，**严禁旧结果再写或盲还原旧范围**。 |

### 3.3 跨库恢复的可持久化单提交点协议（`restore_id` 两阶段提交与数据层解耦）
解决 Rust 个人库与 Kotlin 独立数据层（`storage/` 下的 `PhraseStore` / `ClipboardStore`，**严禁倒挂在 `ime/panels/` UI 包内**）在 `.tnbak` 恢复中途崩溃导致两库版本分裂的问题：
1. **分配事务号**：协调层（Agent-0 `BackupCoordinator`）为每次恢复分配唯一 `restore_id`。
2. **Prepare（双库暂存）**：Rust 将新个人库写入 staging 目录（保留旧代次），`storage/PhraseStore` 将新短语写入 staging 表（保留旧代次），双方各自校验完整性与格式版本。
3. **Commit Pointer（单提交点落盘）**：双边校验均成功后，协调层原子写入单个持久化提交记录 **`active_restore.json`**（含 `restore_id`, `rust_gen`, `phrase_gen`, `state = COMMITTED`）。两库所有启动读取严格遵循该提交记录指向的代次。
4. **崩溃恢复与导出快照**：
   * 提交记录落盘前进程退出 $\to$ 重启继续读取旧代次并清理 staging；
   * 提交记录落盘后进程退出 $\to$ 重启按 `active_restore.json` 幂等补完代次切换，重复恢复不重复合并；
   * 导出 `.tnbak` 时对个人库与短语库加短暂联合读快照锁，确保两库来自同一逻辑时间点。

---

## 表四：体验优先模型选型、准确率底线与发布决策表

### 4.1 体验优先参考配置与修正后的防碎词/防稀释打分公式
1. **首批参考候选配置（彻底移除体积门槛）**：
   * 语料建设目标：$20\text{--}30$ 万现代汉语高频词（以覆盖率与分桶命中率验收）；
   * 首批候选参考配置：$20\text{--}40\text{ MB}$ `TNGM1`、$6\text{ 层}\times 384$ 参考精排与 $20\text{M}\text{--}40\text{M}$ 更大候选精排（配合 `ONNX Runtime` / `MNN` / `llama.cpp` 实测择优），文件大小仅记录趋势，绝不阻断发版；`C-5` 冻结格式版本、清单头、词表与分数语义，层数/张量维度/数据类型/运行时由各模型清单自描述。
2. **修正后的混合打分公式（彻底修复反向扣分、碎分词偏差、长句稀释与跨提交漏配，全部项统一自然对数 `ln`）**：
   $$\text{Score}(W, S \mid T, C) = \alpha \sum_{j=1}^{2m} \ln P_{\text{touch}}(s_j \mid t_j) + \beta \ln P_{\text{ngram}}(W) + \gamma \ln P_{\text{neural}}(W \mid C) + \text{UserBonus}(W, S, w_{\text{prev}}) + \text{ExtBonus}(W)$$
   其中，令 $w_0 = w_{\text{prev}}$ 为光标前上一笔已提交词（若存在），`TNGM1` 若采用 `*_log10` 存储则在加载时统一乘以精确常量 `LN_10 = 2.302585092994046` 转为 `ln`：
   $$\text{UserBonus}(W, S, w_{\text{prev}}) = \sum_{k=1}^{K} \Big(\text{syl}(w_k) \cdot \min\!\big(u_{\max},\; a \ln(1 + f_{\text{uni}}^{\text{decayed}}(w_k))\big) + \mathbb{I}[f_{\text{uni}}^{\text{decayed}}(w_k) > 0] \cdot \Delta_{\text{len}}(w_k)\Big) + \min\!\Big(B_{\max},\; \sum_{k=k_0}^{K} b \ln(1 + f_{\text{bi}}^{\text{decayed}}(w_k \mid w_{k-1}))\Big) - c \cdot \min\!\big(P_{\max},\; \sum \text{Pen}\big)$$
   * **防长句稀释 & 防碎词双达标**：去掉旧版除以句长 $m$ 的归一化（确保长句中个人人名/专有名词与 N-gram 同阶累积不被稀释）；同时保留按词覆盖音节数 $\text{syl}(w_k)$ 加权并设较小单音节上界 $u_{\max}$（如 $0.5\text{--}0.8$），同长度路径总音节数相等，同等熟悉度不因切词更碎而抬分；
   * **跨提交前文与已学长词完整性**：当 $w_{\text{prev}}$ 存在时 $k_0 = 1$（计入 $w_{\text{prev}} \to w_1$ 跨提交搭配；`C-1` 解码方法同步提供 `prev_word` 覆盖参数），否则 $k_0 = 2$；仅对 $\text{syl}(w_k) \ge 3$ 的**已学长词**（$\mathbb{I}[f_{\text{uni}}^{\text{decayed}}(w_k) > 0] = 1$）给予小幅整词完整性偏置 $\Delta_{\text{len}}(w_k)$，抵消拆词 `[AB][CD]` 多出 1 个内部 Bigram 的偏差；缺词为 $0.0$，惩罚独立计算；
   * 扩展项 `ExtBonus`、整句上限与惩罚索引方式同步写入 `C-5` 参考读分规范。
3. **精排池内外边界与去重铁律**：
   * 先按 `(visible_text, consumed_keys)` 去重（多音路径收进 `alt_paths`，按当前锁音与钉字选定唯一生效路径供展示、提交与学习共用），再为覆盖全部完整键对的候选分配 Top-8 精排名额；
   * **精排只在选定的 Top-8 完整池内调整相对顺序，池外第 9 名及之后严格维持首轮次序**，绝不因池外未叠加负的神经对数似然而反超池内首选；
   * `A1-03` 按短词、长句、人名、低频词分桶直接汇报精排理论收益上限 **`Top8_full - Top1_full`**（正确答案未入池时优先改词库/剪枝/读音覆盖；已入池但赶不上按键时优先改调度）。

### 4.2 统一分母的 L1–L4 漏斗评测、快速空格计分与精确延迟/内存阈值
1. **L3 精排净收益与快速空格计分**：
   $$\Delta\text{Top1} = \frac{N_{\text{rescued}} - N_{\text{regressed}}}{N_{\text{total}}}$$
   * 开发集（`A1-04`）选型与独立终评集（`W3-04`）启用判定严格隔离；**提前锁定每桶样本量、短词退化容忍度、配对差异显著性判据（如 McNemar / Bootstrap $p < 0.05$）与测试设备条件**，严禁看完结果再划线；
   * **`PendingInputIntent`（快速空格）计分口径**：按相同真实按键时间线以**「该次空格最终实际提交是否正确」**为主表，另报「按下时本版已可见且正确」与等待耗时（不剔除未显示/超时/未提交样本，绝不把上一版屏显算给新版）。
2. **精确延迟与刷新率判定阈值（消除区间歧义）**：
   * **延迟 1 · 按键视觉反馈**：`ACTION_DOWN` $\to$ 渲染完成；真机按 $60\text{ Hz}$（$16.67\text{ ms}$）与 $120\text{ Hz}$（$8.33\text{ ms}$）分别汇报渲染完成、首个实际呈现帧与错过帧率，目标 **$P99 \le 16\text{ ms}$**；
   * **延迟 2 · 首轮候选数据就绪**：桌面 `Criterion` 目标 $\le 5\text{ ms}$、$5\text{--}8\text{ ms}$ 触发性能审查告警、$> 8\text{ ms}$ CI 阻断；真机端到端数据就绪 **$P95 \le 5\text{ ms}$、$P99 \le 8\text{ ms}$**（屏幕实际呈现按刷新率另报）；
   * **延迟 3 · 异步精排就绪与调度**：单目标 **Last-Wins 队列**，首轮绝对优先；真机 **$P95 \le 15\text{ ms}$、$P99 \le 25\text{ ms}$**，单次 $> 50\text{ ms}$ 暂停跳过并释放可回收缓存；另报实际替换率与未生效原因。
3. **可判定内存压测窗口（`W3-02`）**：
   * 统一 5 分钟预热 + 30 分钟连续高强度观测窗口，分列匿名页、`mmap`、总 PSS、峰值与任务后恢复稳态值；明确阻断线为：**30 分钟稳态期匿名 PSS 净增长超过基线容忍上限（如 $> 15\text{ MB}$ 或持续单调上涨）、触发 LMK 强杀、或导入/备份/`:ai_worker` 结束后 60 秒内存未回落至稳态区间**。

### 4.3 全新独立工程决策（无旧工程兼容）与 M3 三项独立发布决策
1. **全新独立工程（Greenfield `com.typeneo.ime`）**：`applicationId` 与 `namespace` 直接使用 `com.typeneo.ime`，IME 服务直接使用 `com.typeneo.ime.host.TypeNeoImeService`；不保留旧工程 `com.typefree.ime` 薄代理兼容，`W1-00`（`LegacyMigrator`）标记为 **N/A (全新独立工程，不保留旧工程兼容)**。
2. **M3（Day 35）三项独立发布决策与故障归属**：

| 决策项 | 必须达标的完整判定依据 | 未达标与故障归属处置 |
| :--- | :--- | :--- |
| **决策 A · 核心 RC 是否发布** | ① **核心准确率底线独立达标**：锁定同布局对照基线、语料与触点轨迹，关闭精排时整段 Top-1 / Top-3 / Top-8、高频短词退化上限与 KSPC 独立过线；<br/>② 核心功能与跨模块 G-1~G-3、多笔逐词 3s 回滚、双目标隔离、隐私矩阵、**完整 1 条真实 BYOK/ASR（分别验证 ASR 识别成功、文本后处理成功与系统回退可观测）**、4 视图设置页、`restore_id` 跨库备份 100% 达标（旧工程兼容：`N/A (全新独立工程，不保留旧工程兼容)`）；<br/>③ 核心资源完好、关闭精排时无崩溃/泄漏且三段延迟（视觉/首轮）达标。**彻底不含任何文件大小门槛**。 | 任一核心功能、首轮准确率底线、核心资源损坏或关闭精排仍泄漏/崩溃，**阻断决策 A** 并列出阻塞任务 ID；弹性项延期不阻塞 A。 |
| **决策 B · 神经精排是否默认启用** | 同一首轮候选池 + 独立终评集按统一分母 $\Delta\text{Top1}$ 与预先锁定的配对显著性判据达标，短词损失未超容忍度，真机精排延迟（$P95 \le 15\text{ ms}$ / $P99 \le 25\text{ ms}$）与内存均达标；`W3-04` 分别做个人词频与 Bigram 单项消融对照。 | 仅可选精排权重缺席、异常、收益不明或性能未达标（且能彻底禁用不影响首轮）时，**阻断决策 B** 并默认关闭精排以首轮发版；缺席项标为「不适用」，绝不计作通过。 |
| **决策 C · 资源体积仅趋势观察** | APK、词库、语言模型（首批参考 $20\text{--}40\text{ MB}$）与运行库体积仅输出趋势报表。 | **仅文件大小超出参考区间绝不阻断 A 或 B**。 |