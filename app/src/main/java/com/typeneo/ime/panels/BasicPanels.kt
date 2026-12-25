package com.typeneo.ime.panels

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.graphics.drawable.GradientDrawable
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.view.inputmethod.EditorInfo
import android.widget.Button
import android.widget.GridLayout
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import com.typeneo.contracts.ClipboardBucket
import com.typeneo.contracts.ClipboardRecord
import com.typeneo.contracts.ClipboardStorePort
import com.typeneo.contracts.GraphemeCount
import com.typeneo.contracts.InputActionDispatcher
import com.typeneo.contracts.InputCapabilityPolicy
import com.typeneo.contracts.InputTarget
import com.typeneo.contracts.ReadResult
import com.typeneo.contracts.SubPanelHost
import com.typeneo.contracts.ThemeTokens
import com.typeneo.contracts.WriteOutcome
import com.typeneo.contracts.WriteResult

/**
 * Abstraction over Android's system clipboard so panel controllers remain 100% JVM unit-testable.
 */
interface SystemClipboardPort {
    fun setText(text: String)
    fun getText(): String?
}

class AndroidSystemClipboard(context: Context) : SystemClipboardPort {
    private val manager: ClipboardManager? =
        context.getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager

    override fun setText(text: String) {
        manager?.setPrimaryClip(ClipData.newPlainText("TypeNeo", text))
    }

    override fun getText(): String? {
        val clip = manager?.primaryClip ?: return null
        if (clip.itemCount <= 0) return null
        return clip.getItemAt(0).text?.toString()
    }
}

/**
 * Equal-height `123` numpad controller bound immutably to its [originatingTarget].
 */
class Numpad123Controller(
    val originatingTarget: InputTarget,
    private val dispatcher: InputActionDispatcher,
    private val subPanelHost: SubPanelHost,
) {
    fun pressKey(text: String): WriteOutcome {
        dispatcher.onExternalOrManualEdit(originatingTarget, "numpad_key")
        return dispatcher.commitText(originatingTarget, text, 1)
    }

    fun pressBackspace(): WriteOutcome {
        dispatcher.onExternalOrManualEdit(originatingTarget, "numpad_backspace")
        return dispatcher.deleteGraphemesBefore(originatingTarget, GraphemeCount(1))
    }

    fun pressSpace(): WriteOutcome {
        dispatcher.onExternalOrManualEdit(originatingTarget, "numpad_space")
        return dispatcher.commitText(originatingTarget, " ", 1)
    }

    fun pressEnter(imeAction: Int = EditorInfo.IME_ACTION_UNSPECIFIED): Boolean {
        dispatcher.onExternalOrManualEdit(originatingTarget, "numpad_enter")
        if (originatingTarget == InputTarget.HOST_EDITOR &&
            imeAction != EditorInfo.IME_ACTION_NONE &&
            imeAction != EditorInfo.IME_ACTION_UNSPECIFIED
        ) {
            return dispatcher.performEditorAction(originatingTarget, imeAction)
        }
        return dispatcher.commitText(originatingTarget, "\n", 1).result == WriteResult.COMMITTED
    }

    fun returnToKeyboard() {
        subPanelHost.closeToActiveKeyboard()
    }

    companion object {
        val LEFT_OPS: List<String> = listOf("+", "-", "×", "÷")
        val DIGITS: List<String> = listOf("1", "2", "3", "4", "5", "6", "7", "8", "9", ",", "0", ".")
    }
}

/**
 * Categorized Symbols panel controller bound immutably to its [originatingTarget].
 */
class SymbolsPanelController(
    val originatingTarget: InputTarget,
    private val dispatcher: InputActionDispatcher,
    private val subPanelHost: SubPanelHost,
) {
    var activeCategory: String = CATEGORIES.keys.first()
        private set

    var continuousLock: Boolean = false
        private set

    fun categoryNames(): List<String> = CATEGORIES.keys.toList()

    fun symbolsInActiveCategory(): List<String> = CATEGORIES[activeCategory].orEmpty()

    fun selectCategory(category: String) {
        if (CATEGORIES.containsKey(category)) {
            activeCategory = category
        }
    }

    fun toggleContinuousLock(): Boolean {
        continuousLock = !continuousLock
        return continuousLock
    }

    fun pressSymbol(symbol: String): WriteOutcome {
        dispatcher.onExternalOrManualEdit(originatingTarget, "symbol_commit")
        val outcome = dispatcher.commitText(originatingTarget, symbol, 1)
        if (!continuousLock) {
            subPanelHost.closeToActiveKeyboard()
        }
        return outcome
    }

    companion object {
        val CATEGORIES: LinkedHashMap<String, List<String>> = linkedMapOf(
            "常用" to listOf("，", "。", "？", "！", "、", "：", "；", "“", "”", "（", "）", "—", "…", "·", "@", ".", "#", "￥"),
            "中文" to listOf("《", "》", "【", "】", "「", "」", "『", "』", "〈", "〉", "～", "￥", "、", "—", "…", "·", "‘", "’"),
            "英文" to listOf("@", ".", ",", "?", "!", ":", ";", "\"", "'", "(", ")", "[", "]", "{", "}", "-", "_", "/"),
            "数学" to listOf("+", "-", "×", "÷", "=", "≠", "≈", "<", ">", "≤", "≥", "±", "%", "‰", "∞", "√", "²", "³"),
            "序号" to listOf("①", "②", "③", "④", "⑤", "⑥", "⑦", "⑧", "⑨", "⑩", "⑴", "⑵", "⑶", "Ⅰ", "Ⅱ", "Ⅲ", "Ⅳ", "Ⅴ"),
        )
    }
}

/**
 * Emoji & kaomoji grid controller bound immutably to its [originatingTarget].
 */
class EmojiPanelController(
    val originatingTarget: InputTarget,
    private val dispatcher: InputActionDispatcher,
    private val subPanelHost: SubPanelHost,
) {
    var activeCategory: String = CATEGORIES.keys.first()
        private set

    fun categoryNames(): List<String> = CATEGORIES.keys.toList()

    fun itemsInActiveCategory(): List<String> = CATEGORIES[activeCategory].orEmpty()

    fun isKaomojiCategory(): Boolean = activeCategory == "颜文字"

    fun selectCategory(category: String) {
        if (CATEGORIES.containsKey(category)) {
            activeCategory = category
        }
    }

    fun pressEmoji(emoji: String): WriteOutcome {
        dispatcher.onExternalOrManualEdit(originatingTarget, "emoji_commit")
        return dispatcher.commitText(originatingTarget, emoji, 1)
    }

    fun pressBackspace(): WriteOutcome {
        dispatcher.onExternalOrManualEdit(originatingTarget, "emoji_backspace")
        return dispatcher.deleteGraphemesBefore(originatingTarget, GraphemeCount(1))
    }

    fun returnToKeyboard() {
        subPanelHost.closeToActiveKeyboard()
    }

    companion object {
        val CATEGORIES: LinkedHashMap<String, List<String>> = linkedMapOf(
            "最近" to listOf("😊", "👍", "🎉", "🔥", "🚀", "💡", "✨", "❤️", "😂", "🙏", "👌", "🤝", "🤔", "😎"),
            "表情" to listOf("😀", "😄", "😁", "😅", "🤣", "😉", "😌", "😍", "🥰", "😘", "😋", "😜", "🤪", "🤨", "🧐", "🤓", "🥳", "😭", "😤", "🤯", "😴"),
            "手势" to listOf("👍", "👎", "👏", "🙌", "👐", "🤲", "🤝", "🙏", "✌️", "🤞", "🤟", "🤘", "🤙", "👈", "👉", "👆", "👇", "☝️", "✋", "👌", "💪"),
            "颜文字" to listOf("(・ω・)", "(｡•̀ᴗ-)✧", "(╯°□°）╯", "ヽ(✿ﾟ▽ﾟ)ノ", "(ง •̀_•́)ง", "orz", "QAQ", "(T_T)", "(≧∇≦)ﾉ", "(¬‿¬)"),
        )
    }
}

enum class CursorEditAction {
    UP,
    DOWN,
    LEFT,
    RIGHT,
    SELECT_TOGGLE,
    SELECT_ALL,
    COPY,
    CUT,
    PASTE,
    HOME,
    END,
}

data class CursorButtonState(
    val action: CursorEditAction,
    val label: String,
    val visible: Boolean,
    val enabled: Boolean,
    val active: Boolean = false,
)

sealed interface CursorActionResult {
    data class Success(val message: String? = null) : CursorActionResult
    data class BlockedByPolicy(val reason: String) : CursorActionResult
    data object NoSelectionOrEmpty : CursorActionResult
}

/**
 * Policy-aware Grapheme cursor panel controller bound immutably to its [originatingTarget].
 *
 * Security invariants:
 * - Honest "文首" / "文末" labels (no fake vertical line navigation claim).
 * - Copy/Cut buttons are hidden & disabled when `!policy.allowContextRead`.
 * - Copy/Cut are STRICTLY FORBIDDEN from writing internal clipboard history when
 *   `!policy.allowClipHistoryWrite` (even if `allowContextRead` happens to be true).
 * - Paste never reads internal clipboard history when `!policy.allowClipAutoPresent || !policy.allowClipHistoryWrite`.
 */
class CursorPanelController(
    val originatingTarget: InputTarget,
    private val dispatcher: InputActionDispatcher,
    private val clipboardStore: ClipboardStorePort,
    private val systemClipboard: SystemClipboardPort,
    private val subPanelHost: SubPanelHost,
    private val selectAllHandler: (InputTarget) -> Boolean = { false },
    private val moveToBoundaryHandler: (target: InputTarget, toEnd: Boolean, extendSelection: Boolean) -> Boolean = { _, _, _ -> false },
    private val sensitiveDetector: (String) -> Boolean = { false },
) {
    var selectMode: Boolean = false
        private set

    fun buttonStates(policy: InputCapabilityPolicy = dispatcher.currentPolicy()): List<CursorButtonState> {
        val allowRead = policy.allowContextRead
        val allowHistory = policy.allowClipHistoryWrite && policy.allowClipAutoPresent
        return listOf(
            CursorButtonState(CursorEditAction.UP, "↑", visible = true, enabled = true),
            CursorButtonState(CursorEditAction.LEFT, "←", visible = true, enabled = true),
            CursorButtonState(CursorEditAction.SELECT_TOGGLE, "选择", visible = true, enabled = true, active = selectMode),
            CursorButtonState(CursorEditAction.RIGHT, "→", visible = true, enabled = true),
            CursorButtonState(CursorEditAction.DOWN, "↓", visible = true, enabled = true),
            CursorButtonState(CursorEditAction.SELECT_ALL, "全选", visible = allowRead, enabled = allowRead),
            CursorButtonState(CursorEditAction.COPY, "复制", visible = allowRead, enabled = allowRead),
            CursorButtonState(CursorEditAction.CUT, "剪切", visible = allowRead, enabled = allowRead),
            CursorButtonState(
                CursorEditAction.PASTE,
                label = if (allowHistory) "粘贴" else "系统粘贴",
                visible = true,
                enabled = true,
            ),
            CursorButtonState(CursorEditAction.HOME, "文首", visible = true, enabled = true),
            CursorButtonState(CursorEditAction.END, "文末", visible = true, enabled = true),
        )
    }

    fun perform(action: CursorEditAction): CursorActionResult {
        val policy = dispatcher.currentPolicy()

        if ((action == CursorEditAction.COPY || action == CursorEditAction.CUT || action == CursorEditAction.SELECT_ALL) &&
            !policy.allowContextRead
        ) {
            val msg = "当前敏感输入框禁止通过光标面板读取/复制内容"
            subPanelHost.showToast(msg)
            return CursorActionResult.BlockedByPolicy("FORBIDDEN_BY_POLICY")
        }

        dispatcher.onExternalOrManualEdit(originatingTarget, "cursor_${action.name.lowercase()}")

        return when (action) {
            CursorEditAction.SELECT_TOGGLE -> {
                selectMode = !selectMode
                CursorActionResult.Success()
            }

            CursorEditAction.LEFT -> {
                dispatcher.moveCursorByGraphemes(originatingTarget, -1, selectMode)
                CursorActionResult.Success()
            }

            CursorEditAction.RIGHT -> {
                dispatcher.moveCursorByGraphemes(originatingTarget, 1, selectMode)
                CursorActionResult.Success()
            }

            CursorEditAction.UP -> {
                moveBoundary(toEnd = false)
                val msg = "当前输入框无逐行定位，已移至文首"
                subPanelHost.showToast(msg)
                CursorActionResult.Success(msg)
            }

            CursorEditAction.HOME -> {
                moveBoundary(toEnd = false)
                CursorActionResult.Success("文首")
            }

            CursorEditAction.DOWN -> {
                moveBoundary(toEnd = true)
                val msg = "当前输入框无逐行定位，已移至文末"
                subPanelHost.showToast(msg)
                CursorActionResult.Success(msg)
            }

            CursorEditAction.END -> {
                moveBoundary(toEnd = true)
                CursorActionResult.Success("文末")
            }

            CursorEditAction.SELECT_ALL -> {
                val handled = selectAllHandler(originatingTarget)
                if (handled) {
                    subPanelHost.showToast("已全选")
                }
                CursorActionResult.Success()
            }

            CursorEditAction.COPY -> {
                val selected = readSelectedText(policy) ?: return CursorActionResult.NoSelectionOrEmpty
                if (selected.isEmpty()) return CursorActionResult.NoSelectionOrEmpty
                systemClipboard.setText(selected)
                if (policy.allowClipHistoryWrite) {
                    clipboardStore.recordCopy(selected, sensitiveDetector(selected), policy)
                    subPanelHost.showToast("已复制")
                    CursorActionResult.Success("已复制")
                } else {
                    val msg = "已复制到系统剪贴板（严禁写入内部历史）"
                    subPanelHost.showToast(msg)
                    CursorActionResult.Success(msg)
                }
            }

            CursorEditAction.CUT -> {
                val selected = readSelectedText(policy) ?: return CursorActionResult.NoSelectionOrEmpty
                if (selected.isEmpty()) return CursorActionResult.NoSelectionOrEmpty
                systemClipboard.setText(selected)
                dispatcher.commitText(originatingTarget, "", 1)
                if (policy.allowClipHistoryWrite) {
                    clipboardStore.recordCopy(selected, sensitiveDetector(selected), policy)
                    subPanelHost.showToast("已剪切")
                    CursorActionResult.Success("已剪切")
                } else {
                    val msg = "已剪切到系统剪贴板（严禁写入内部历史）"
                    subPanelHost.showToast(msg)
                    CursorActionResult.Success(msg)
                }
            }

            CursorEditAction.PASTE -> {
                val text = if (!policy.allowClipAutoPresent || !policy.allowClipHistoryWrite) {
                    systemClipboard.getText()
                } else {
                    clipboardStore.listByBucket(ClipboardBucket.RECENT, limit = 1)
                        .firstOrNull()?.text
                        ?: systemClipboard.getText()
                }
                if (text.isNullOrEmpty()) {
                    subPanelHost.showToast("剪贴板为空")
                    return CursorActionResult.NoSelectionOrEmpty
                }
                dispatcher.commitText(originatingTarget, text, 1)
                val msg = if (policy.allowClipAutoPresent && policy.allowClipHistoryWrite) {
                    "已粘贴最近一条"
                } else {
                    "已执行系统单次粘贴"
                }
                subPanelHost.showToast(msg)
                CursorActionResult.Success(msg)
            }
        }
    }

    private fun readSelectedText(policy: InputCapabilityPolicy): String? {
        if (!policy.allowContextRead) return null
        return when (val result = dispatcher.getSelectedText(originatingTarget)) {
            is ReadResult.Ok -> result.text
            ReadResult.ForbiddenByPolicy, ReadResult.Unavailable -> null
        }
    }

    private fun moveBoundary(toEnd: Boolean) {
        if (moveToBoundaryHandler(originatingTarget, toEnd, selectMode)) {
            return
        }
        val delta = if (toEnd) Int.MAX_VALUE / 2 else -(Int.MAX_VALUE / 2)
        // Only jump generously when snapshot length is unknown; otherwise use exact remaining chars.
        val sel = dispatcher.snapshot(originatingTarget).selection
        val safeDelta = if (sel != null && !toEnd) {
            -maxOf(sel.start, sel.end)
        } else {
            delta
        }
        if (safeDelta != 0) {
            dispatcher.moveCursorByGraphemes(originatingTarget, safeDelta, selectMode)
        }
    }
}

/**
 * 3-bucket Clipboard panel controller (`RECENT` / `PINNED` / `FREQUENT`) bound immutably to
 * its [originatingTarget] and consuming C-2 [ClipboardStorePort].
 */
class ClipboardPanelController(
    val originatingTarget: InputTarget,
    private val dispatcher: InputActionDispatcher,
    private val clipboardStore: ClipboardStorePort,
    private val subPanelHost: SubPanelHost,
    private val onLaunchBigBang: (text: String, target: InputTarget) -> Unit,
) {
    var activeBucket: ClipboardBucket = ClipboardBucket.RECENT
        private set

    fun canPresentInternalHistory(policy: InputCapabilityPolicy = dispatcher.currentPolicy()): Boolean =
        policy.allowClipAutoPresent

    fun selectBucket(bucket: ClipboardBucket) {
        activeBucket = bucket
    }

    fun listActiveRecords(limit: Int = 50): List<ClipboardRecord> {
        if (!canPresentInternalHistory()) {
            return emptyList()
        }
        return clipboardStore.listByBucket(activeBucket, limit)
    }

    fun commitRecord(record: ClipboardRecord): WriteOutcome {
        dispatcher.onExternalOrManualEdit(originatingTarget, "clip_commit")
        val outcome = dispatcher.commitText(originatingTarget, record.text, 1)
        subPanelHost.closeToActiveKeyboard()
        subPanelHost.showToast("已上屏")
        return outcome
    }

    fun togglePin(record: ClipboardRecord) {
        val next = if (record.bucket == ClipboardBucket.PINNED) {
            ClipboardBucket.RECENT
        } else {
            ClipboardBucket.PINNED
        }
        clipboardStore.moveBucket(record.id, next)
    }

    fun moveToBucket(recordId: Long, targetBucket: ClipboardBucket) {
        clipboardStore.moveBucket(recordId, targetBucket)
    }

    fun deleteRecord(recordId: Long) {
        clipboardStore.delete(recordId)
    }

    fun clearActiveBucket() {
        clipboardStore.clearBucket(activeBucket)
    }

    fun launchBigBang(record: ClipboardRecord) {
        onLaunchBigBang(record.text, originatingTarget)
    }
}

// ==================== Programmatic Android Views ====================

internal object PanelTheme {
    fun bg(tokens: ThemeTokens): Int = if (tokens.isDark) 0xFF161920.toInt() else 0xFFEBEEF2.toInt()
    fun surface(tokens: ThemeTokens): Int = if (tokens.isDark) 0xFF2B303C.toInt() else 0xFFFFFFFF.toInt()
    fun fnSurface(tokens: ThemeTokens): Int = if (tokens.isDark) 0xFF21252F.toInt() else 0xFFD4D8DF.toInt()
    fun text(tokens: ThemeTokens): Int = if (tokens.isDark) 0xFFF2F4F8.toInt() else 0xFF1A1D22.toInt()
    fun sub(tokens: ThemeTokens): Int = if (tokens.isDark) 0xFF7E8796.toInt() else 0xFF88909C.toInt()
    fun accent(tokens: ThemeTokens): Int = if (tokens.isDark) 0xFF4C94FF.toInt() else 0xFF2B7BF4.toInt()
    fun accentSoft(tokens: ThemeTokens): Int = if (tokens.isDark) 0x2E4C94FF else 0x1F2B7BF4

    fun roundedBg(color: Int, radiusDp: Float, density: Float): GradientDrawable =
        GradientDrawable().apply {
            setColor(color)
            cornerRadius = radiusDp * density
        }

    fun dp(value: Int, density: Float): Int = (value * density + 0.5f).toInt()
}

class Numpad123PanelView(
    context: Context,
    private val controller: Numpad123Controller,
    private val tokens: ThemeTokens,
) : LinearLayout(context) {

    init {
        val d = resources.displayMetrics.density
        orientation = HORIZONTAL
        setBackgroundColor(PanelTheme.bg(tokens))
        val pad = PanelTheme.dp(4, d)
        setPadding(pad, pad, pad, PanelTheme.dp(2, d))

        val leftCol = LinearLayout(context).apply {
            orientation = VERTICAL
            layoutParams = LayoutParams(PanelTheme.dp(46, d), LayoutParams.MATCH_PARENT).apply {
                marginEnd = PanelTheme.dp(5, d)
            }
        }
        Numpad123Controller.LEFT_OPS.forEach { op ->
            leftCol.addView(makeKey(op, isFn = true, d) { controller.pressKey(op) }.apply {
                layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, 0, 1f).apply {
                    bottomMargin = PanelTheme.dp(4, d)
                }
            })
        }
        addView(leftCol)

        val midGrid = GridLayout(context).apply {
            columnCount = 3
            rowCount = 4
            layoutParams = LayoutParams(0, LayoutParams.MATCH_PARENT, 1f).apply {
                marginEnd = PanelTheme.dp(5, d)
            }
        }
        Numpad123Controller.DIGITS.forEachIndexed { idx, digit ->
            val btn = makeKey(digit, isFn = false, d) { controller.pressKey(digit) }
            val lp = GridLayout.LayoutParams(
                GridLayout.spec(idx / 3, 1f),
                GridLayout.spec(idx % 3, 1f),
            ).apply {
                width = 0
                height = 0
                setMargins(PanelTheme.dp(2, d), PanelTheme.dp(2, d), PanelTheme.dp(2, d), PanelTheme.dp(2, d))
            }
            midGrid.addView(btn, lp)
        }
        addView(midGrid)

        val rightCol = LinearLayout(context).apply {
            orientation = VERTICAL
            layoutParams = LayoutParams(PanelTheme.dp(56, d), LayoutParams.MATCH_PARENT)
        }
        val rightButtons = listOf(
            "⌫" to { controller.pressBackspace(); Unit },
            "空格" to { controller.pressSpace(); Unit },
            "返回" to { controller.returnToKeyboard() },
            "↵" to { controller.pressEnter(); Unit },
        )
        rightButtons.forEach { (label, action) ->
            rightCol.addView(makeKey(label, isFn = true, d, action).apply {
                layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, 0, 1f).apply {
                    bottomMargin = PanelTheme.dp(4, d)
                }
            })
        }
        addView(rightCol)
    }

    private fun makeKey(label: String, isFn: Boolean, d: Float, onClick: () -> Unit): Button =
        Button(context).apply {
            text = label
            isAllCaps = false
            textSize = if (isFn) 13f else 17f * tokens.keyFontScale
            setTextColor(PanelTheme.text(tokens))
            background = PanelTheme.roundedBg(
                if (isFn) PanelTheme.fnSurface(tokens) else PanelTheme.surface(tokens),
                7f,
                d,
            )
            setPadding(0, 0, 0, 0)
            setOnClickListener { onClick() }
        }
}

class SymbolsPanelView(
    context: Context,
    private val controller: SymbolsPanelController,
    private val tokens: ThemeTokens,
) : LinearLayout(context) {

    private val tabsRow = LinearLayout(context).apply { orientation = HORIZONTAL }
    private val lockBtn = Button(context)
    private val grid = GridLayout(context).apply { columnCount = 6 }

    init {
        val d = resources.displayMetrics.density
        orientation = VERTICAL
        setBackgroundColor(PanelTheme.bg(tokens))
        val pad = PanelTheme.dp(6, d)
        setPadding(pad, pad, pad, PanelTheme.dp(4, d))

        val header = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val scrollTabs = HorizontalScrollView(context).apply {
            isHorizontalScrollBarEnabled = false
            layoutParams = LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f)
            addView(tabsRow)
        }
        lockBtn.apply {
            isAllCaps = false
            textSize = 11f
            setOnClickListener {
                controller.toggleContinuousLock()
                render()
            }
        }
        header.addView(scrollTabs)
        header.addView(lockBtn)
        addView(header)

        val gridScroll = ScrollView(context).apply {
            isVerticalScrollBarEnabled = false
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, 0, 1f).apply {
                topMargin = PanelTheme.dp(6, d)
            }
            addView(grid)
        }
        addView(gridScroll)
        render()
    }

    fun render() {
        val d = resources.displayMetrics.density
        tabsRow.removeAllViews()
        controller.categoryNames().forEach { cat ->
            val active = cat == controller.activeCategory
            tabsRow.addView(Button(context).apply {
                text = cat
                isAllCaps = false
                textSize = 12f
                minWidth = 0
                minimumWidth = 0
                minHeight = 0
                minimumHeight = 0
                setTextColor(if (active) 0xFFFFFFFF.toInt() else PanelTheme.sub(tokens))
                background = PanelTheme.roundedBg(
                    if (active) PanelTheme.accent(tokens) else PanelTheme.surface(tokens),
                    999f,
                    d,
                )
                setPadding(PanelTheme.dp(10, d), PanelTheme.dp(4, d), PanelTheme.dp(10, d), PanelTheme.dp(4, d))
                layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, PanelTheme.dp(28, d)).apply {
                    marginEnd = PanelTheme.dp(5, d)
                }
                setOnClickListener {
                    controller.selectCategory(cat)
                    render()
                }
            })
        }

        lockBtn.text = if (controller.continuousLock) "连输:开" else "连输:关"
        lockBtn.minWidth = 0
        lockBtn.minimumWidth = 0
        lockBtn.minHeight = 0
        lockBtn.minimumHeight = 0
        lockBtn.setPadding(PanelTheme.dp(8, d), PanelTheme.dp(4, d), PanelTheme.dp(8, d), PanelTheme.dp(4, d))
        lockBtn.setTextColor(if (controller.continuousLock) PanelTheme.accent(tokens) else PanelTheme.sub(tokens))
        lockBtn.background = PanelTheme.roundedBg(
            if (controller.continuousLock) PanelTheme.accentSoft(tokens) else PanelTheme.surface(tokens),
            6f,
            d,
        )

        grid.removeAllViews()
        val symbols = controller.symbolsInActiveCategory()
        symbols.forEachIndexed { idx, sym ->
            val cell = Button(context).apply {
                text = sym
                isAllCaps = false
                textSize = 15f
                minWidth = 0
                minimumWidth = 0
                minHeight = 0
                minimumHeight = 0
                setTextColor(PanelTheme.text(tokens))
                background = PanelTheme.roundedBg(PanelTheme.surface(tokens), 7f, d)
                setPadding(0, 0, 0, 0)
                setOnClickListener { controller.pressSymbol(sym) }
            }
            val lp = GridLayout.LayoutParams(
                GridLayout.spec(idx / 6),
                GridLayout.spec(idx % 6, 1f),
            ).apply {
                width = 0
                height = PanelTheme.dp(36, d)
                setMargins(PanelTheme.dp(2, d), PanelTheme.dp(2, d), PanelTheme.dp(2, d), PanelTheme.dp(2, d))
            }
            grid.addView(cell, lp)
        }
    }
}

class EmojiPanelView(
    context: Context,
    private val controller: EmojiPanelController,
    private val tokens: ThemeTokens,
) : LinearLayout(context) {

    private val grid = GridLayout(context)
    private val tabsRow = LinearLayout(context).apply { orientation = HORIZONTAL }

    init {
        val d = resources.displayMetrics.density
        orientation = VERTICAL
        setBackgroundColor(PanelTheme.bg(tokens))
        val pad = PanelTheme.dp(6, d)
        setPadding(pad, pad, pad, PanelTheme.dp(4, d))

        val gridScroll = ScrollView(context).apply {
            isVerticalScrollBarEnabled = false
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, 0, 1f)
            addView(grid)
        }
        addView(gridScroll)

        val footer = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                topMargin = PanelTheme.dp(4, d)
            }
        }
        val scrollTabs = HorizontalScrollView(context).apply {
            isHorizontalScrollBarEnabled = false
            layoutParams = LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f)
            addView(tabsRow)
        }
        val bsBtn = Button(context).apply {
            text = "⌫"
            isAllCaps = false
            textSize = 14f
            setTextColor(PanelTheme.text(tokens))
            background = PanelTheme.roundedBg(PanelTheme.fnSurface(tokens), 6f, d)
            setPadding(PanelTheme.dp(12, d), 0, PanelTheme.dp(12, d), 0)
            layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, PanelTheme.dp(30, d))
            setOnClickListener { controller.pressBackspace() }
        }
        footer.addView(scrollTabs)
        footer.addView(bsBtn)
        addView(footer)
        render()
    }

    fun render() {
        val d = resources.displayMetrics.density
        val isKaomoji = controller.isKaomojiCategory()
        val cols = if (isKaomoji) 3 else 7
        grid.removeAllViews()
        grid.columnCount = cols

        controller.itemsInActiveCategory().forEachIndexed { idx, item ->
            val cell = Button(context).apply {
                text = item
                isAllCaps = false
                textSize = if (isKaomoji) 12f else 20f
                minWidth = 0
                minimumWidth = 0
                minHeight = 0
                minimumHeight = 0
                setTextColor(PanelTheme.text(tokens))
                setBackgroundColor(0x00000000)
                setPadding(0, 0, 0, 0)
                setOnClickListener { controller.pressEmoji(item) }
            }
            val lp = GridLayout.LayoutParams(
                GridLayout.spec(idx / cols),
                GridLayout.spec(idx % cols, 1f),
            ).apply {
                width = 0
                height = PanelTheme.dp(36, d)
            }
            grid.addView(cell, lp)
        }

        tabsRow.removeAllViews()
        controller.categoryNames().forEach { cat ->
            val active = cat == controller.activeCategory
            tabsRow.addView(Button(context).apply {
                text = cat
                isAllCaps = false
                textSize = 12f
                minWidth = 0
                minimumWidth = 0
                minHeight = 0
                minimumHeight = 0
                setTextColor(if (active) 0xFFFFFFFF.toInt() else PanelTheme.sub(tokens))
                background = PanelTheme.roundedBg(
                    if (active) PanelTheme.accent(tokens) else PanelTheme.surface(tokens),
                    999f,
                    d,
                )
                setPadding(PanelTheme.dp(10, d), PanelTheme.dp(4, d), PanelTheme.dp(10, d), PanelTheme.dp(4, d))
                layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, PanelTheme.dp(28, d)).apply {
                    marginEnd = PanelTheme.dp(5, d)
                }
                setOnClickListener {
                    controller.selectCategory(cat)
                    render()
                }
            })
        }
    }
}

class CursorPanelView(
    context: Context,
    private val controller: CursorPanelController,
    private val tokens: ThemeTokens,
) : LinearLayout(context) {

    private val dpad = GridLayout(context).apply {
        columnCount = 3
        rowCount = 3
    }
    private val ops = GridLayout(context).apply {
        columnCount = 2
        rowCount = 3
    }

    init {
        val d = resources.displayMetrics.density
        orientation = HORIZONTAL
        setBackgroundColor(PanelTheme.bg(tokens))
        val pad = PanelTheme.dp(8, d)
        setPadding(pad, pad, pad, pad)

        dpad.layoutParams = LayoutParams(0, LayoutParams.MATCH_PARENT, 1.15f).apply {
            marginEnd = PanelTheme.dp(8, d)
        }
        ops.layoutParams = LayoutParams(0, LayoutParams.MATCH_PARENT, 1f)
        addView(dpad)
        addView(ops)
        render()
    }

    fun render() {
        val d = resources.displayMetrics.density
        val byAction = controller.buttonStates().associateBy { it.action }
        dpad.removeAllViews()
        val dpadSlots = listOf(
            0 to null, 1 to CursorEditAction.UP, 2 to null,
            3 to CursorEditAction.LEFT, 4 to CursorEditAction.SELECT_TOGGLE, 5 to CursorEditAction.RIGHT,
            6 to null, 7 to CursorEditAction.DOWN, 8 to null,
        )
        dpadSlots.forEach { (idx, act) ->
            val view: View = if (act == null) {
                View(context)
            } else {
                makeBtn(byAction.getValue(act), d)
            }
            val lp = GridLayout.LayoutParams(
                GridLayout.spec(idx / 3, 1f),
                GridLayout.spec(idx % 3, 1f),
            ).apply {
                width = 0
                height = 0
                setMargins(PanelTheme.dp(3, d), PanelTheme.dp(3, d), PanelTheme.dp(3, d), PanelTheme.dp(3, d))
            }
            dpad.addView(view, lp)
        }

        ops.removeAllViews()
        val opOrder = listOf(
            CursorEditAction.SELECT_ALL,
            CursorEditAction.COPY,
            CursorEditAction.CUT,
            CursorEditAction.PASTE,
            CursorEditAction.HOME,
            CursorEditAction.END,
        )
        opOrder.forEachIndexed { idx, act ->
            val state = byAction.getValue(act)
            val lp = GridLayout.LayoutParams(
                GridLayout.spec(idx / 2, 1f),
                GridLayout.spec(idx % 2, 1f),
            ).apply {
                width = 0
                height = 0
                setMargins(PanelTheme.dp(3, d), PanelTheme.dp(3, d), PanelTheme.dp(3, d), PanelTheme.dp(3, d))
            }
            ops.addView(makeBtn(state, d), lp)
        }
    }

    private fun makeBtn(state: CursorButtonState, d: Float): Button =
        Button(context).apply {
            text = state.label
            isAllCaps = false
            textSize = 13f
            visibility = if (state.visible) View.VISIBLE else View.INVISIBLE
            isEnabled = state.enabled
            alpha = if (state.enabled) 1f else 0.35f
            setTextColor(if (state.active) 0xFFFFFFFF.toInt() else PanelTheme.text(tokens))
            background = PanelTheme.roundedBg(
                if (state.active) PanelTheme.accent(tokens) else PanelTheme.surface(tokens),
                9f,
                d,
            )
            setPadding(0, 0, 0, 0)
            setOnClickListener {
                controller.perform(state.action)
                render()
            }
        }
}

class ClipboardPanelView(
    context: Context,
    private val controller: ClipboardPanelController,
    private val tokens: ThemeTokens,
) : LinearLayout(context) {

    private val tabsRow = LinearLayout(context).apply { orientation = HORIZONTAL }
    private val listContainer = LinearLayout(context).apply { orientation = VERTICAL }

    init {
        val d = resources.displayMetrics.density
        orientation = VERTICAL
        setBackgroundColor(PanelTheme.bg(tokens))
        val pad = PanelTheme.dp(6, d)
        setPadding(pad, pad, pad, PanelTheme.dp(4, d))

        val header = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = PanelTheme.dp(6, d)
            }
        }
        header.addView(tabsRow.apply {
            layoutParams = LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f)
        })
        header.addView(Button(context).apply {
            text = "清空"
            isAllCaps = false
            textSize = 11.5f
            setTextColor(PanelTheme.sub(tokens))
            background = PanelTheme.roundedBg(PanelTheme.surface(tokens), 6f, d)
            setPadding(PanelTheme.dp(10, d), 0, PanelTheme.dp(10, d), 0)
            layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, PanelTheme.dp(28, d))
            setOnClickListener {
                controller.clearActiveBucket()
                render()
            }
        })
        addView(header)

        val scroll = ScrollView(context).apply {
            isVerticalScrollBarEnabled = false
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, 0, 1f)
            addView(listContainer)
        }
        addView(scroll)
        render()
    }

    fun render() {
        val d = resources.displayMetrics.density
        tabsRow.removeAllViews()
        val bucketLabels = listOf(
            ClipboardBucket.RECENT to "最近",
            ClipboardBucket.PINNED to "置顶",
            ClipboardBucket.FREQUENT to "常用",
        )
        bucketLabels.forEach { (bucket, label) ->
            val active = bucket == controller.activeBucket
            tabsRow.addView(Button(context).apply {
                text = label
                isAllCaps = false
                textSize = 12f
                setTextColor(if (active) 0xFFFFFFFF.toInt() else PanelTheme.sub(tokens))
                background = PanelTheme.roundedBg(
                    if (active) PanelTheme.accent(tokens) else PanelTheme.surface(tokens),
                    999f,
                    d,
                )
                setPadding(PanelTheme.dp(10, d), PanelTheme.dp(4, d), PanelTheme.dp(10, d), PanelTheme.dp(4, d))
                layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, PanelTheme.dp(28, d)).apply {
                    marginEnd = PanelTheme.dp(5, d)
                }
                setOnClickListener {
                    controller.selectBucket(bucket)
                    render()
                }
            })
        }

        listContainer.removeAllViews()
        if (!controller.canPresentInternalHistory()) {
            listContainer.addView(TextView(context).apply {
                text = "当前隐私/敏感框已禁用内部剪贴板历史呈现"
                textSize = 12.5f
                gravity = Gravity.CENTER
                setTextColor(PanelTheme.sub(tokens))
                setPadding(0, PanelTheme.dp(24, d), 0, PanelTheme.dp(24, d))
            })
            return
        }

        val records = controller.listActiveRecords()
        if (records.isEmpty()) {
            listContainer.addView(TextView(context).apply {
                text = "剪贴板为空"
                textSize = 12.5f
                gravity = Gravity.CENTER
                setTextColor(PanelTheme.sub(tokens))
                setPadding(0, PanelTheme.dp(24, d), 0, PanelTheme.dp(24, d))
            })
            return
        }

        records.forEach { record ->
            val card = LinearLayout(context).apply {
                orientation = HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                background = PanelTheme.roundedBg(PanelTheme.surface(tokens), 10f, d)
                setPadding(PanelTheme.dp(10, d), PanelTheme.dp(8, d), PanelTheme.dp(10, d), PanelTheme.dp(8, d))
                layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = PanelTheme.dp(6, d)
                }
                setOnClickListener { controller.commitRecord(record) }
            }
            val textView = TextView(context).apply {
                text = if (record.isSensitive) "🛡 ${record.text}" else record.text
                textSize = 12.5f
                maxLines = 2
                setTextColor(PanelTheme.text(tokens))
                layoutParams = LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f).apply {
                    marginEnd = PanelTheme.dp(6, d)
                }
            }
            val actions = LinearLayout(context).apply { orientation = HORIZONTAL }
            actions.addView(makeMiniBtn("💥 炸", highlighted = true, d) { controller.launchBigBang(record) })
            actions.addView(makeMiniBtn(
                if (record.bucket == ClipboardBucket.PINNED) "已顶" else "置顶",
                highlighted = record.bucket == ClipboardBucket.PINNED,
                d,
            ) {
                controller.togglePin(record)
                render()
            })
            actions.addView(makeMiniBtn("删", highlighted = false, d) {
                controller.deleteRecord(record.id)
                render()
            })
            card.addView(textView)
            card.addView(actions)
            listContainer.addView(card)
        }
    }

    private fun makeMiniBtn(label: String, highlighted: Boolean, d: Float, onClick: () -> Unit): Button =
        Button(context).apply {
            text = label
            isAllCaps = false
            textSize = 11f
            setTextColor(if (highlighted) PanelTheme.accent(tokens) else PanelTheme.sub(tokens))
            background = PanelTheme.roundedBg(
                if (highlighted) PanelTheme.accentSoft(tokens) else PanelTheme.bg(tokens),
                6f,
                d,
            )
            setPadding(PanelTheme.dp(7, d), 0, PanelTheme.dp(7, d), 0)
            layoutParams = LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, PanelTheme.dp(26, d)).apply {
                marginStart = PanelTheme.dp(4, d)
            }
            setOnClickListener { onClick() }
        }
}
