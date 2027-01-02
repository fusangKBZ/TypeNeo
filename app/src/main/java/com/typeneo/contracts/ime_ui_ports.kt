// contracts/ime_ui_ports.kt
// Contract C-2 (Wave 0 Frozen — Aligned with typeneo_wave_0_p0.md)
// 归属：Agent-0 冻结维护，各业务 Agent 只读引用

package com.typeneo.contracts

import android.view.inputmethod.EditorInfo

// ==================== 1. 面板与输入目标解耦 + 强类型区间 ====================

enum class InputTarget {
    HOST_EDITOR,
    ASK_PANEL,
}

enum class SubPanelId {
    KEYBOARD,
    CANDIDATE_EXPANDED,
    NUMPAD_123,
    SYMBOLS,
    EMOJI,
    CURSOR_EDIT,
    CLIPBOARD,
    BIG_BANG,
    REWRITE,
    ASK_AI,
    QUICK_MENU,
    QUICK_SUB,
}

/** 全部区间严格左闭右开 [start, end)，互不隐式转换 */
@JvmInline value class GraphemeCount(val value: Int) {
    init { require(value >= 0) }
}

data class KeyRange(val start: Int, val end: Int) {
    init { require(start in 0..end) }
}

data class SlotRange(val start: Int, val end: Int) {
    init { require(start in 0..end) }
}

data class Utf16Range(val start: Int, val end: Int) {
    init { require(start in 0..end) }
}

// ==================== 2. 统一能力策略交集 ====================

/**
 * 唯一合成次序：
 * EffectivePolicy = BaseTypePolicy(inputType, variation) ∩ IncognitoOverride ∩ UserPrefs ∩ HostCapabilities
 * UserPrefs 只能收紧，绝不能放宽系统硬上限。
 */
data class InputCapabilityPolicy(
    val policyRev: Long,
    val isPasswordOrPin: Boolean,
    val isIncognito: Boolean,
    val defaultKeyboard: DefaultKeyboardKind,
    val allowAutoCaps: Boolean,
    val allowSuffixSuggest: Boolean,
    val allowContextRead: Boolean,
    val readableSourceMask: Int,     // CORE_ONLY = 1 shl 0
    val allowLearn: Boolean,
    val allowPersonalRank: Boolean,
    val allowTouchCalib: Boolean,
    val allowEnWhitelist: Boolean,   // 中文态高频英文白名单次选开关（受 BaseType ∩ UserPrefs 约束）
    val allowVoice: Boolean,
    val allowRewrite: Boolean,
    val allowAskAi: Boolean,
    val askDefaultEmptyPrompt: Boolean, // 邮箱/网址框为 true，绝不自动带入宿主文本
    val askSingleTurnOnly: Boolean,     // 无痕模式为 true
    val allowClipAutoPresent: Boolean,
    val allowClipHistoryWrite: Boolean, // 密码/无痕框为 false，光标复制严禁入内部历史
    val hostSupportsComposing: Boolean,
)

enum class DefaultKeyboardKind {
    RESTORE_LAST,
    EN_26,
    NUM_123,
}

// ==================== 3. 统一一次性待提交意图 & 结果回传 ====================

enum class PendingIntentKind {
    SPACE_COMMIT,
    PUNCTUATION_AFTER_COMMIT,
    SWIPE_UP_SYMBOL_AFTER_COMMIT,
    SWITCH_TO_EN,
    SWITCH_SUB_PANEL,
    ENTER_ACTION,
}

data class VisibleBatchRef(
    val target: InputTarget,
    val sessionId: Long,
    val inputRev: Long,
    val batchId: Long,
    val defaultCandidateId: Long?,
)

/**
 * 快速空格 / 标点 / 上滑符号 / 切英文 / 切 123·符 全部走同一一次性意图：
 * 按下时有本版可见批次则绑定快照；未到则仅等待当前 inputRev 首轮结果一次（绝不等精排）。
 */
data class PendingInputIntent(
    val target: InputTarget,
    val sessionId: Long,
    val inputRev: Long,
    val editVersion: Long,
    val intentKind: PendingIntentKind,
    val payload: String? = null,
    val targetPanel: SubPanelId? = null,
    val visibleBatchRef: VisibleBatchRef? = null,
    val createdMonotonicMs: Long,
)

enum class WriteResult {
    COMMITTED,
    FAILED,
    CANCELLED,
    UNCERTAIN, // 严禁自动重发或隐式重试
}

enum class RangeConfidence {
    OPTIMISTIC, // commitText() 同步返回后按 start = min(selStart, selEnd), end = start + text.length 推算
    VERIFIED,   // 收到匹配 onUpdateSelection() 后升级确认（支持合并回调的累积偏移升级）
    UNKNOWN,    // 返回 -1、超时未回调或坐标跳变，跳过依赖坐标的跨笔回滚
}

/**
 * 乐观区间与合并 onUpdateSelection() 校准契约：
 * 1. commitText() 同步返回 COMMITTED 后，若当前存在有效选区 [selStart, selEnd]（可能为反向选区 selStart > selEnd），
 *    统一取 start = minOf(selStart, selEnd)、end = start + text.length 计算 OPTIMISTIC 区间；
 * 2. 若宿主将连续多笔提交的 onUpdateSelection() 合并为一次回调，仅当该回调坐标与队列中连续 OPTIMISTIC 提交的
 *    累积偏移严格吻合时，按 C-1 reconcile_commit_ranges_up_to / upgrade_prior_optimistic=true 一并升级为 VERIFIED；
 * 3. 若返回 -1、超时未收到或偏移不匹配，将对应未决笔降级为 UNKNOWN，禁止误删误罚。
 */
data class WriteOutcome(
    val result: WriteResult,
    val writtenRange: Utf16Range?,
    val rangeConfidence: RangeConfidence,
    val monotonicTsMs: Long,
)

sealed interface ReadResult {
    data class Ok(val text: String) : ReadResult
    data object ForbiddenByPolicy : ReadResult
    data object Unavailable : ReadResult
}

sealed interface ScopedRead {
    data class FullText(val text: String, val fullDraftHash: Long) : ScopedRead
    data class PartialSnippet(
        val selectedText: String,
        val anchorRange: Utf16Range,
        val contextWindowHash: Long,
    ) : ScopedRead
    data class Unreadable(val reason: String) : ScopedRead
}

data class EditorSnapshot(
    val target: InputTarget,
    val sessionId: Long,
    val editVersion: Long,
    val policyRev: Long,
    val editorInfo: EditorInfo?,
    val selection: Utf16Range?,
    val fullDraftHash: Long?,
    val contextWindowHash: Long?,
)

// ==================== 4. 统一输入分发、Ask 内存缓冲与窗口焦点契约 ====================

/**
 * IME 窗口焦点铁律（AskPanel 必备）：
 * - IME 窗口必须始终保持 WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE，严禁抢占宿主窗口焦点；
 * - AskPanel 禁止直接依赖宿主 InputConnection 或弹出可获取焦点的系统 EditText，必须维护内存级 Editable/缓冲
 *   与自绘光标渲染器；软键盘与 InputMethodService.onKeyDown 转发的物理键盘事件统一经 InputActionDispatcher 路由至 AskBufferPort。
 */
interface AskBufferPort {
    fun currentText(): String
    fun currentSelection(): Utf16Range
    fun composingRange(): Utf16Range?
    fun setComposing(text: String)
    fun finishComposing()
    fun commitText(text: String)
    fun deleteGraphemesBefore(count: GraphemeCount = GraphemeCount(1)): Int
    fun moveCursorByGraphemes(delta: Int, extendSelection: Boolean): Utf16Range
    fun replaceAll(text: String, cursorOffset: Int = text.length)
    fun clear()
}

interface InputActionDispatcher {
    companion object {
        /** 避免超长备忘录等宿主在 Binder IPC 上触发 ANR 的草稿读取硬上限 */
        const val MAX_DRAFT_READ_CHARS: Int = 4_000
    }

    fun currentTarget(): InputTarget
    fun currentPolicy(): InputCapabilityPolicy
    fun snapshot(target: InputTarget = currentTarget()): EditorSnapshot

    /**
     * 全部编辑入口（含首枚中文软键入栈、空格横滑、表情退格、光标操作、发送草稿）
     * 必须先触发此通知，立即以 Interrupted 中止旧语音等待。
     */
    fun onExternalOrManualEdit(target: InputTarget, reason: String)

    fun commitText(target: InputTarget, text: String, newCursorPosition: Int = 1): WriteOutcome
    fun setComposingText(target: InputTarget, text: String): WriteOutcome
    fun finishComposingText(target: InputTarget): WriteOutcome

    /**
     * 普通框按 Grapheme Cluster 删除；
     * 禁读上下文的敏感/密码框直走宿主安全删除（绝不偷读前文）。
     */
    fun deleteGraphemesBefore(target: InputTarget, count: GraphemeCount = GraphemeCount(1)): WriteOutcome
    fun moveCursorByGraphemes(target: InputTarget, delta: Int, extendSelection: Boolean): Boolean

    fun getTextBeforeCursor(target: InputTarget, maxChars: Int): ReadResult
    fun getSelectedText(target: InputTarget): ReadResult

    /**
     * 读取全文或选区片段；单次跨进程读取受 MAX_DRAFT_READ_CHARS (4,000) 硬上限保护，
     * 超长文本仅返回受限窗口的 PartialSnippet 并避免 Binder 事务超限/ANR。
     */
    fun getDraftWithScope(target: InputTarget): ScopedRead
    fun getCursorCapsMode(target: InputTarget): Int
    fun performEditorAction(target: InputTarget, imeAction: Int): Boolean

    /** 仅允许回答卡片「上屏到宿主」显式调用，内部强制复核 HostEditor sessionId 与策略 */
    fun commitCrossTargetToHost(expectedHostSessionId: Long, text: String): WriteOutcome
}

// ==================== 5. 子面板托管、权限代理与独立存储端口 ====================

interface SubPanelHost {
    fun openPanel(panelId: SubPanelId, preserveTarget: Boolean = true)
    fun closeToActiveKeyboard()
    fun setAskPanelExpanded(expanded: Boolean)
    fun setAskKeyboardDocked(docked: Boolean)
    fun showToast(message: String)
}

enum class RuntimePermissionKind {
    RECORD_AUDIO,
    READ_CONTACTS,
    SYSTEM_ALERT_WINDOW,
}

/**
 * 由 Agent-3 PermissionProxyActivity 实现，供 Agent-5 / Agent-6 统一调用。
 * 特殊权限契约：
 * - SYSTEM_ALERT_WINDOW 必须跳转 Settings.ACTION_MANAGE_OVERLAY_PERMISSION（严禁调用 requestPermissions()），
 *   并兼容 Android 14+ 后台启动 Activity 限制（BAL restrictions），安全降级为提示或通知引导。
 */
interface PermissionProxyPort {
    fun isGranted(permission: RuntimePermissionKind): Boolean
    fun requestPermission(
        permission: RuntimePermissionKind,
        rationale: String,
        onResult: (granted: Boolean) -> Unit,
    )
}

data class ThemeTokens(
    val isDark: Boolean,
    val keyboardHeightDp: Int,       // 240 / 268 / 296 (含 42dp 顶栏 + 1dp 顶线 + 6dp 底留白)
    val askExpandedMaxHeightDp: Int, // 上限 448dp，横屏/分屏自动降级
    val opacity: Float,
    val keyFontScale: Float,
)

// ---------- 独立数据层端口（归属 Agent-0 app/.../storage/，解耦 Agent-4 UI） ----------

enum class ClipboardBucket {
    RECENT,
    PINNED,
    FREQUENT,
}

data class ClipboardRecord(
    val id: Long,
    val bucket: ClipboardBucket,
    val text: String,
    val isSensitive: Boolean,
    val createdAtMs: Long,
)

interface ClipboardStorePort {
    fun listByBucket(bucket: ClipboardBucket, limit: Int = 50): List<ClipboardRecord>
    fun recordCopy(text: String, isSensitive: Boolean, policy: InputCapabilityPolicy)
    fun moveBucket(id: Long, targetBucket: ClipboardBucket)
    fun delete(id: Long)
    fun clearBucket(bucket: ClipboardBucket)

    /**
     * Restores a previously deleted [ClipboardRecord] snapshot directly into its original bucket,
     * preserving timestamp and ordering without pruning unrelated buckets.
     */
    fun restoreRecord(record: ClipboardRecord, policy: InputCapabilityPolicy) {
        if (record.text.isEmpty()) return
        val allowPolicy = policy.copy(allowClipHistoryWrite = true)
        if (record.bucket == ClipboardBucket.RECENT) {
            recordCopy(record.text, record.isSensitive, allowPolicy)
            return
        }
        val beforeIds = listByBucket(ClipboardBucket.RECENT, 200).mapTo(HashSet()) { it.id }
        recordCopy(record.text, record.isSensitive, allowPolicy)
        val recentNow = listByBucket(ClipboardBucket.RECENT, 200)
        val inserted = recentNow.firstOrNull { it.id !in beforeIds && it.text == record.text }
            ?: recentNow.firstOrNull { it.text == record.text }
        if (inserted != null) {
            moveBucket(inserted.id, record.bucket)
        }
    }
}

interface PhraseStorePort {
    fun listPhrases(): List<String>
    fun addPhrase(text: String)
    fun deletePhrase(text: String)
    fun exportJsonSnapshot(): String

    /** 配合 Rust ExportSnapshotHandle 在导出 .tnbak 时持有短暂联合读快照锁，保证两库时间点一致 */
    fun <T> withReadSnapshotLock(block: (phrasesJson: String) -> T): T

    fun prepareRestoreStage(restoreId: String, phrasesJson: String, overwrite: Boolean): Long
    fun activateGeneration(restoreId: String, phraseGen: Long)
    fun discardStage(restoreId: String)
}
