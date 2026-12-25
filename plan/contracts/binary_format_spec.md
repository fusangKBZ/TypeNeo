# TypeNeo 二进制资源与备份容器格式规范（C-5c · Binary Format Spec v1）

> **契约编号**：C-5c（与 [asset_manifest.schema.json](file:///d:/Agent/Antigravity/TypeNeo/plan/contracts/asset_manifest.schema.json) 及 [xiaohe_syllable_table.json](file:///d:/Agent/Antigravity/TypeNeo/plan/contracts/xiaohe_syllable_table.json) 配套冻结）
> **字节序**：全部多字节整数与 IEEE 754 浮点数统一采用**小端序（Little-Endian）**。
> **对齐规则**：所有段（Section）起始文件偏移量必须按 **8 字节对齐**（不足部分以 `0x00` 填充）。
> **完整性校验**：加载前必须对照 `asset_manifest.json` 校验文件 `sha256`、`magic`、`format_version` 以及 `xiaohe_table_sha256`。

---

## 1. 通用 64 字节文件头约定（`TNDAT1` / `TNGM1` / `TNSHD1` / `TNENW1`）

除 `.tnbak`（`TNBAK1` 加密备份容器见第 6 节）外，所有只读二进制资产文件均以固定 **64 字节通用头**起始，后接各格式专属的固定扩展头（`header_size` 字段记录通用头 + 扩展头的总字节数，且按 8 字节对齐）。

| 偏移 | 长度 | 字段名 | 类型 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `0x00` | 6 | `magic` | `u8[6]` | ASCII 魔数，不足 6 字节右侧补 `0x00`（如 `"TNGM1\0"`；与 `asset_manifest.json` 比对时剥离末尾 `0x00`） |
| `0x06` | 2 | `format_version` | `u16` | 格式版本，当前固定为 `1` |
| `0x08` | 4 | `header_size` | `u32` | 完整文件头总长度（通用 64B + 扩展头，8B 对齐） |
| `0x0C` | 4 | `flags` | `u32` | 格式位标志（未使用位必须为 `0`，加载器遇未知强制位拒绝加载） |
| `0x10` | 8 | `payload_size` | `u64` | 紧随文件头之后的载荷字节数（`file_size == header_size + payload_size`） |
| `0x18` | 32 | `xiaohe_table_sha256` | `u8[32]` | 配套 `xiaohe_syllable_table.json` 的原始 SHA-256 摘要 |
| `0x38` | 8 | `reserved_common` | `u8[8]` | 保留填充字节，固定为全 `0x00` |

> **说明**：通用核心字段占 56 字节（`0x00..0x38`），末尾保留 8 字节填充至 64 字节（`0x40`），确保后续扩展头从 8 字节边界起始。

---

## 2. `TNDAT1` — 核心词库双数组 Trie（Core Dictionary Double-Array Trie）

用于 Layer 0 核心中文词库（20–30 万词）的零拷贝 `mmap` 存储。**Trie 键空间直接采用 2 字节 ASCII 小鹤双拼码字节**，实现 $O(1)$ 前缀状态转移与零音节 ID 间接寻址。

### 2.1 文件头布局（总计 `header_size = 144` 字节）

- `0x00..0x40`（64B）：通用头，`magic = "TNDAT1"`，`format_version = 1`。
- `0x40..0x90`（80B）：`TNDAT1` 扩展头：

| 偏移 | 长度 | 字段名 | 类型 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `0x40` | 4 | `vocab_size` | `u32` | 词条总数（含保留的 `<unk>=0`、`<bos>=1`、`<eos>=2`） |
| `0x44` | 4 | `unk_word_id` | `u32` | 未知词 ID，固定为 `0` |
| `0x48` | 4 | `syllable_count` | `u32` | 规范音节数，固定为 `410` |
| `0x4C` | 4 | `dat_node_count` | `u32` | Double-Array Trie 节点数组元素个数 |
| `0x50` | 4 | `posting_index_count` | `u32` | `posting_index` 终端记录条数 |
| `0x54` | 4 | `reserved0` | `u32` | 固定为 `0`（对齐 `0x58`） |
| `0x58` | 8 | `syllable_table_offset` | `u64` | 音节表段起始偏移（8B 对齐） |
| `0x60` | 8 | `dat_base_offset` | `u64` | `base: i32[]` 数组起始偏移（8B 对齐） |
| `0x68` | 8 | `dat_check_offset` | `u64` | `check: i32[]` 数组起始偏移（8B 对齐） |
| `0x70` | 8 | `posting_index_offset` | `u64` | 倒排索引段起始偏移（8B 对齐） |
| `0x78` | 8 | `posting_word_ids_offset` | `u64` | 间接词 ID 数组 `u32[]` 偏移（8B 对齐；`flags & 0x01 == 0` 时为 `0`） |
| `0x80` | 8 | `word_entries_offset` | `u64` | 词条记录段起始偏移（8B 对齐） |
| `0x88` | 8 | `string_pool_offset` | `u64` | UTF-8 字符串池起始偏移（8B 对齐） |

### 2.2 各数据段结构

1. **`syllable_table`**（410 条，每条 4 字节）：
   - `syllable_id: u16`（取值 `1..410`，`0` 保留给未知/哨兵）
   - `code_ascii: u8[2]`（2 字节小写 ASCII 小鹤音节码，与 `xiaohe_syllable_table.json` 严格一一对应）
2. **Double-Array Trie**（按 **2 字节 ASCII 小鹤码字节**转移）：
   - `base: i32[dat_node_count]`
   - `check: i32[dat_node_count]`
   - 字符转移规则：`next = base[curr] + byte_val`，若 `0 <= next < dat_node_count && check[next] == curr` 则转移有效；完整键匹配通过 `term_byte = 0x00` 或负值 `base` 编码 `posting_idx = (-base[node]) - 1`。
   - 每次中文汉字音节严格对应 2 个小写 ASCII 字节（`'a'..'z'`），前缀查询无需先将键映射为音节 ID。
3. **`posting_index`**（`posting_index_count` 条，每条 **16 字节**，8 字节自然对齐，零隐式填充）：
   - `0x00`（8B）`offset: u64`（`flags & 0x01 == 0` 时为 `word_entries` 起始元素下标；`flags & 0x01 == 1` 时为 `posting_word_ids` 起始元素下标）
   - `0x08`（4B）`count: u32`（该键对应的候选词数量）
   - `0x0C`（4B）`reserved: u32`（固定为 `0`，确保 `u64` 在 `mmap` 数组内严格 8B 对齐）
4. **`word_entries`**（`vocab_size` 条，每条 24 字节，4 字节自然对齐）：
   - `0x00`（4B）`word_id: u32`（`0` 保留为 `<unk>`，`1` 保留为 `<bos>`，`2` 保留为 `<eos>`，与 `TNGM1` 对齐；特殊词 `syllable_count = 0` 且不录入 Trie）
   - `0x04`（4B）`utf8_offset: u32`（相对 `string_pool_offset` 的字节偏移）
   - `0x08`（2B）`utf8_len: u16`（UTF-8 字节长度）
   - `0x0A`（1B）`syllable_count: u8`（词条覆盖的汉字/音节数）
   - `0x0B`（1B）`reserved: u8`（固定 `0`）
   - `0x0C`（4B）`base_log_prob_ln: f32`（自然对数 `ln` 基线词频先验）
   - `0x10`（4B）`source_flags: u32`（来源位掩码：`CORE = 1<<0`）
   - `0x14`（4B）`allowed_flows: u32`（流向位掩码：`LOCAL_DECODE = 1<<0`, `OFFLINE_ASR_HOTWORD = 1<<1`, `CLOUD_ASR_HOTWORD = 1<<2`, `SYSTEM_ASR_HOTWORD = 1<<3`）
5. **`string_pool`**：
   - 连续紧凑存储的 UTF-8 字节流（无强制 NUL 结尾，严格按 `utf8_offset` + `utf8_len` 切片）。

---

## 3. `TNGM1` — N-Gram 语言模型（Language Model）

### 3.1 文件头布局（总计 `header_size = 216` 字节）

- `0x00..0x40`（64B）：通用头，`magic = "TNGM1\0"`（比对清单 `"TNGM1"` 时剥离末尾 `0x00`），`format_version = 1`。
- `0x40..0xD8`（152B）：`TNGM1` 扩展头：

| 偏移 | 长度 | 字段名 | 类型 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `0x40` | 1 | `order` | `u8` | 模型阶数，合法范围 `2..5` |
| `0x41` | 1 | `quant_mode` | `u8` | `0=f32_ln`, `1=q16_ln`, `2=q8_ln`, `3=f32_log10`, `4=q16_log10`, `5=q8_log10` |
| `0x42` | 2 | `reserved0` | `u16` | 固定为 `0` |
| `0x44` | 4 | `vocab_size` | `u32` | 与 `TNDAT1` 一致的词表规模 |
| `0x48` | 4 | `unk_word_id` | `u32` | 未知词 ID，固定为 `0` |
| `0x4C` | 4 | `bos_word_id` | `u32` | 句首词 ID，固定为 `1` |
| `0x50` | 4 | `eos_word_id` | `u32` | 句尾词 ID，固定为 `2` |
| `0x54` | 4 | `reserved1` | `u32` | 固定为 `0` |
| `0x58` | 40 | `order_counts` | `u64[5]` | 1..5 阶各自有效记录数（超出 `order` 的槽位填 `0`） |
| `0x80` | 40 | `order_slot_counts` | `u64[5]` | 1..5 阶各自表槽位容量：有序数组模式等于 `order_counts[i]`；开放寻址哈希表模式为桶数组总长度（必大于 `order_counts[i]`） |
| `0xA8` | 40 | `order_offsets` | `u64[5]` | 1..5 阶各自数据段起始偏移（8B 对齐；未使用填 `0`） |
| `0xD0` | 8 | `quant_table_offset` | `u64` | 量化参数表偏移（`quant_mode` 为 `f32_*` 时可为 `0`） |

> **布局说明**：由于包含 `order_counts`、`order_slot_counts`、`order_offsets` 三个 `u64[5]` 数组，`TNGM1` 固定为 `64B 通用头 + 152B 扩展头 = 216B`（`0xD8`，8B 对齐）。

### 3.2 量化参数表与强制自然对数（`ln`）换算规则

1. **量化参数表（`quant_table_offset`）**：当 `quant_mode` 为 `q16_*` 或 `q8_*` 时，按阶 `1..order` 连续存放 `order` 组仿射量化参数（每组 16 字节）：
   - `prob_min: f32`
   - `prob_scale: f32`
   - `bow_min: f32`（最高阶可填 `0.0`）
   - `bow_scale: f32`（最高阶可填 `0.0`）
   - 解码公式：`val = min + (q as f64) * scale`（`q8`: `u8`, `q16`: `u16`）。
2. **强制对数底规则（唯一内部评分语义）**：
   - 解码器内部所有打分项（Touch / N-Gram / Neural / UserBonus / ExtBonus）**一律使用自然对数 `ln`**。
   - 若 `quant_mode` 为 `3/4/5`（即 `*_log10`），加载器必须在反量化/读取时将概率与回退权重乘以精确常量：
     $$\text{LN\_10} = 2.302585092994046_{\text{f64}} \quad (\text{乘法完成后再转为 } \text{f32})$$
   - 严禁在运行时混加 `log10` 与 `ln` 项。

### 3.3 各阶表结构与确定性字节布局

- **1 阶表（`unigram_table`，`order_offsets[0]`，长度 `vocab_size`）**：按下标 `word_id` $O(1)$ 直访，无键字段，紧密自然对齐：
  - `f32_*`（每项 **8B**）：`prob: f32 (0..4)`, `bow: f32 (4..8)`；
  - `q16_*`（每项 **4B**）：`prob_q: u16 (0..2)`, `bow_q: u16 (2..4)`；
  - `q8_*`（每项 **2B**）：`prob_q: u8 (0..1)`, `bow_q: u8 (1..2)`。
- **2 阶及以上（`order >= 2`，`order_offsets[n - 1]`，槽位数 `order_slot_counts[n - 1]`）**：
  - 全部模式统一采用 **16 字节定长对齐记录**（确保零拷贝 `mmap` 下 `key: u64` 严格 8B 对齐，消除 Rust `#[repr(C)]` 与 Python `struct` 填充偏差）：
    - `0x00`（8B）：`key: u64`（有序数组升序键或开放寻址哈希表探测键）
    - `f32_*` 非最高阶：`prob: f32 (0x08..0x0C)`, `bow: f32 (0x0C..0x10)`
    - `q16_*` 非最高阶：`prob_q: u16 (0x08..0x0A)`, `bow_q: u16 (0x0A..0x0C)`, `reserved: u32 (0x0C..0x10)`
    - `q8_*` 非最高阶：`prob_q: u8 (0x08..0x09)`, `bow_q: u8 (0x09..0x0A)`, `reserved: u8[6] (0x0A..0x10)`
    - 最高阶省略 `bow` 字段：`0x08` 处仅存放 `prob` / `prob_q`，其后至 `0x10` 全部填 `0x00`。
  - 两种查找布局（由文件头 `flags & 0x01` 决定）：
    - `0 = 有序数组`：`order_slot_counts[n-1] == order_counts[n-1]`，按 `key: u64` 升序排列，零拷贝二分查找；
    - `1 = 线性探测开放寻址哈希表`：槽位总数 `order_slot_counts[n-1]`，空槽位以哨兵 `0xFFFF_FFFF_FFFF_FFFF` 标识（若真实键/哈希恰好等于哨兵值，写入与查询统一映射为 `0xFFFF_FFFF_FFFF_FFFE`）。
  - **唯一确定性键编码约定（消除 Python/Rust 跨端哈希分歧）**：
    - `2-gram`：无损打包 `key = (w1 as u64) | ((w2 as u64) << 32)`；
    - `3..5-gram`：统一采用 **XXH3-64**（固定种子 `0x544E_474D_3030_3031_u64`），输入为按 `[w_{i-n+1}, ..., w_i]` 顺序排列的 `n * 4` 字节小端 `u32` 词 ID 原始字节序列。

---

## 4. `TNSHD1` — 扩展叠加词库分片（Overlay Shard）

用于 `EXT` / `CONTACTS` / `APPS` 以及通过转换器导入的外部词库分片（`.scel` / `.dict.yaml` / `.txt` / `.csv`）。支持零拷贝 `mmap` 二分查找与原子指针热切换。

### 4.1 文件头布局（总计 `header_size = 112` 字节）

- `0x00..0x40`（64B）：通用头，`magic = "TNSHD1"`，`format_version = 1`。
- `0x40..0x70`（48B）：`TNSHD1` 扩展头：

| 偏移 | 长度 | 字段名 | 类型 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `0x40` | 8 | `shard_id_hash` | `u64` | 分片唯一 ID 哈希 |
| `0x48` | 4 | `default_source_flags` | `u32` | 分片默认来源位掩码（如 `CONTACTS = 1<<2`） |
| `0x4C` | 4 | `default_allowed_flows` | `u32` | 分片默认允许流向位掩码（通讯录强制 `LOCAL_ONLY`） |
| `0x50` | 4 | `entry_count` | `u32` | 词条总数 |
| `0x54` | 4 | `reserved0` | `u32` | 固定为 `0` |
| `0x58` | 8 | `trie_or_sorted_index_offset` | `u64` | 有序键索引段起始偏移（8B 对齐） |
| `0x60` | 8 | `string_pool_offset` | `u64` | UTF-8 字符串池起始偏移（8B 对齐） |
| `0x68` | 8 | `reserved1` | `u64` | 固定为 `0` |

### 4.2 有序键索引记录（每条 32 字节，按小鹤 ASCII 键字节序升序排列）

| 偏移 | 长度 | 字段名 | 类型 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `0x00` | 4 | `code_offset` | `u32` | 相对 `string_pool_offset` 的 2 码小鹤键串偏移 |
| `0x04` | 2 | `code_len` | `u16` | 键串字节长度（必为偶数，2 × 音节数） |
| `0x06` | 2 | `reserved0` | `u16` | 固定为 `0` |
| `0x08` | 4 | `word_offset` | `u32` | 相对 `string_pool_offset` 的 UTF-8 词条偏移 |
| `0x0C` | 2 | `word_len` | `u16` | UTF-8 词条字节长度 |
| `0x0E` | 2 | `reserved1` | `u16` | 固定为 `0` |
| `0x10` | 4 | `freq_score_ln` | `f32` | 自然对数 `ln` 词频加权分 |
| `0x14` | 4 | `source_flags` | `u32` | 逐词来源位掩码 |
| `0x18` | 4 | `allowed_flows` | `u32` | 逐词允许流向位掩码 |
| `0x1C` | 4 | `reserved2` | `u32` | 填充至 32B 边界，固定为 `0` |

> **原子热切换约束**：新分片在临时路径完整写入并校验 SHA-256 后，通过原子指针替换挂载；旧查询持有的 `mmap` 句柄引用计数归零后才释放。

---

## 5. `TNENW1` — 中文态高频英文白名单索引（2k–5k 词）

用于中文 14 键模式下以次选候选提供高频科技/日常英文词（如 `app`/`bug`/`pdf`/`wifi`/`ok`/`api`），**不污染默认中文整句候选**。

### 5.1 文件头布局（总计 `header_size = 120` 字节）

- `0x00..0x40`（64B）：通用头，`magic = "TNENW1"`，`format_version = 1`。
- `0x40..0x78`（56B）：`TNENW1` 扩展头：

| 偏移 | 长度 | 字段名 | 类型 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `0x40` | 4 | `entry_count` | `u32` | 白名单英文词总数（建议 `2000..5000`） |
| `0x44` | 4 | `std14_index_count` | `u32` | `Standard14` 14 键索引记录条数 |
| `0x48` | 4 | `lowconflict14_index_count` | `u32` | `LowConflict14` 14 键索引记录条数 |
| `0x4C` | 4 | `reserved0` | `u32` | 固定为 `0`（对齐 `0x50`） |
| `0x50` | 8 | `std14_index_offset` | `u64` | `Standard14` 预建 14 键序列索引偏移（8B 对齐） |
| `0x58` | 8 | `lowconflict14_index_offset` | `u64` | `LowConflict14` 预建 14 键序列索引偏移（8B 对齐） |
| `0x60` | 8 | `entry_array_offset` | `u64` | 白名单词条记录数组起始偏移（8B 对齐，`entry_count` 条 × 20B） |
| `0x68` | 8 | `posting_ids_offset` | `u64` | 词条索引数组 `u32[]` 起始偏移（8B 对齐，解决双布局碰撞分组不同问题） |
| `0x70` | 8 | `string_pool_offset` | `u64` | UTF-8 字符串池偏移（8B 对齐） |

### 5.2 双布局 14 键预索引与词条结构

- 为 `Standard14` 与 `LowConflict14` **分别预建 14 键 ID 序列（字节值 `0..13`）有序索引表**，查表复杂度为 $O(\log K + \text{key\_len})$，**彻底消除 14 键折叠导致的 $2^L$ 指数级展开**；双布局碰撞分组各自通过 `posting_ids: u32[]` 指向共享的 `entry_array`。
- **14 键索引记录**（每条 **16 字节**，4 字节自然对齐，按 `key_seq_bytes` 字典序升序）：
  - `0x00`（4B）`key_seq_offset: u32`（相对 `string_pool_offset`，每字节取值 `0..=13`）
  - `0x04`（1B）`key_seq_len: u8`（取值 `2..=24`）
  - `0x05`（3B）`reserved0: u8[3]`（固定为 `0`）
  - `0x08`（4B）`posting_id_offset: u32`（指向 `posting_ids: u32[]` 的起始元素下标）
  - `0x0C`（2B）`posting_count: u16`（该 14 键序列对应的候选词数量）
  - `0x0E`（2B）`reserved1: u16`（固定为 `0`）
- **白名单条目记录**（每条 **20 字节**，4 字节自然对齐，零隐式填充）：
  - `0x00`（4B）`display_offset: u32`（保留推荐大小写的展示文本，如 `"PDF"` / `"WiFi"` / `"app"`）
  - `0x04`（4B）`lower_offset: u32`（全小写匹配键，相对 `string_pool_offset`）
  - `0x08`（4B）`freq_prior_ln: f32`（自然对数 `ln` 先验排序分）
  - `0x0C`（2B）`display_len: u16`
  - `0x0E`（2B）`lower_len: u16`
  - `0x10`（1B）`min_key_len: u8`（最小允许触发的按键长度，避免 1–2 键误污染中文候选）
  - `0x11`（3B）`reserved: u8[3]`（固定为 `0`，补齐至 20 字节）

---

## 6. `.tnbak`（`TNBAK1`）— 加密个人数据备份容器

用于个人词库、常用短语与可选跨设备触控校准的端到端加密导出与 `restore_id` 两阶段恢复。

### 6.1 未加密文件头 + AAD（全部纳入 AEAD 认证数据）

| 偏移 | 长度 | 字段名 | 类型 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `0x00` | 6 | `magic` | `u8[6]` | 固定 ASCII `"TNBAK1"` |
| `0x06` | 2 | `format_version` | `u16` | 当前固定为 `1` |
| `0x08` | 1 | `kdf_id` | `u8` | 密钥派生算法：`1 = Argon2id` |
| `0x09` | 1 | `aead_id` | `u8` | 认证加密算法：`1 = AES-256-GCM` |
| `0x0A` | 4 | `argon2_m_kib` | `u32` | Argon2id 内存参数，默认 `65536`（64 MiB） |
| `0x0E` | 4 | `argon2_t_cost` | `u32` | Argon2id 迭代次数，默认 `3` |
| `0x12` | 4 | `argon2_p_cost` | `u32` | Argon2id 并行度，默认 `1` |
| `0x16` | 16 | `salt` | `u8[16]` | CSPRNG 生成的随机盐 |
| `0x26` | 12 | `nonce` | `u8[12]` | CSPRNG 生成的 AES-256-GCM 随机 Nonce |
| `0x32` | 4 | `aad_json_len` | `u32` | 紧随其后的 `aad_json_utf8` 字节长度 |
| `0x36` | `aad_json_len` | `aad_json_utf8` | UTF-8 JSON | 必填字段：`schema_version`, `created_epoch_ms`, `includes_touch_calib` |

- **密文与认证标签**：紧随 `aad_json_utf8` 之后为 `ciphertext` 与末尾固定 **16 字节 GCM Authentication Tag**。
- **AAD 绑定规则**：将整个未加密头 `0x00..(0x36 + aad_json_len)` 作为 `AES-256-GCM` 的 `AAD` 输入，任何对魔数、KDF 参数、盐值或元数据 JSON 的篡改都会直接触发解密失败（`BackupCryptoFailed`）。

### 6.2 解密后明文 TLV 流

每条 TLV 记录格式为：`tag: u8` + `length: u32 (LE)` + `value: u8[length]`：

| Tag | 名称 | 内容格式 | 必选性 |
| :--- | :--- | :--- | :--- |
| `0x01` | `rust_personal_db_snapshot` | UTF-8 JSON 或 CBOR（含个人 unigram / bigram / staging / penalty 与逐词 `source_flags`、`allowed_flows`） | 必选 |
| `0x02` | `phrases_json` | UTF-8 JSON 字符串（`PhraseStore` 常用短语快照） | 必选 |
| `0x03` | `touch_calib_json` | UTF-8 JSON（按「布局 × 握持模式 × 键宽」分桶的高斯偏移校准） | 可选（仅 `includes_touch_calib == true` 时写入） |
| `0xFF` | `end_checksum` | 固定 `length = 32`，内容为明文字节偏移 `0` 起至该 `0xFF` Tag 字节之前（不含 `0xFF` 本身）的全部 TLV 字节流 SHA-256 摘要 | 必选（结尾哨兵） |
