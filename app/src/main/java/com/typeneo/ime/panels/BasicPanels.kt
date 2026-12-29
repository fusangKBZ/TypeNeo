package com.typeneo.ime.panels

import android.content.ClipData
import android.content.ClipDescription
import android.content.ClipboardManager
import android.content.Context
import android.graphics.drawable.Drawable
import android.graphics.drawable.GradientDrawable
import android.os.Build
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
import com.typeneo.contracts.PhraseStorePort
import com.typeneo.contracts.GraphemeCount
import com.typeneo.contracts.InputActionDispatcher
import com.typeneo.contracts.InputCapabilityPolicy
import com.typeneo.contracts.InputTarget
import com.typeneo.contracts.ReadResult
import com.typeneo.contracts.SubPanelHost
import com.typeneo.contracts.ThemeTokens
import com.typeneo.contracts.WriteOutcome
import com.typeneo.contracts.WriteResult
import com.typeneo.settings.KeyboardSkinCatalog
import com.typeneo.settings.KeyboardSkinSpec
import com.typeneo.settings.PanelSkinPalette

/**
 * Abstraction over Android's system clipboard so panel controllers remain 100% JVM unit-testable.
 */
interface SystemClipboardPort {
    fun setText(text: String)
    fun getText(): String?
    fun isCurrentClipSensitive(): Boolean = false
    fun getCurrentClipTimestampMs(): Long? = null
    fun addOnPrimaryClipChangedListener(listener: () -> Unit) {}
    fun removeOnPrimaryClipChangedListener(listener: () -> Unit) {}
}

class AndroidSystemClipboard(private val context: Context) : SystemClipboardPort {
    private val manager: ClipboardManager? =
        context.getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
    private val listeners = HashMap<() -> Unit, ClipboardManager.OnPrimaryClipChangedListener>()

    override fun setText(text: String) {
        runCatching {
            manager?.setPrimaryClip(ClipData.newPlainText("TypeNeo", text))
        }
    }

    override fun getText(): String? = runCatching {
        val clip = manager?.primaryClip ?: return@runCatching null
        if (clip.itemCount <= 0) return@runCatching null
        clip.getItemAt(0).coerceToText(context)?.toString()
    }.getOrNull()

    override fun isCurrentClipSensitive(): Boolean = runCatching {
        val extras = manager?.primaryClipDescription?.extras
            ?: manager?.primaryClip?.description?.extras
            ?: return@runCatching false
        val key = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            ClipDescription.EXTRA_IS_SENSITIVE
        } else {
            "android.content.extra.IS_SENSITIVE"
        }
        extras.getBoolean(key, false) || extras.getBoolean("android.content.extra.IS_SENSITIVE", false)
    }.getOrDefault(false)

    override fun getCurrentClipTimestampMs(): Long? = runCatching {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val ts = manager?.primaryClipDescription?.timestamp
                ?: manager?.primaryClip?.description?.timestamp
                ?: 0L
            if (ts > 0L) ts else null
        } else {
            null
        }
    }.getOrNull()

    override fun addOnPrimaryClipChangedListener(listener: () -> Unit) {
        val mgr = manager ?: return
        if (listeners.containsKey(listener)) return
        val cb = ClipboardManager.OnPrimaryClipChangedListener { listener() }
        listeners[listener] = cb
        runCatching { mgr.addPrimaryClipChangedListener(cb) }
    }

    override fun removeOnPrimaryClipChangedListener(listener: () -> Unit) {
        val mgr = manager ?: return
        val cb = listeners.remove(listener) ?: return
        runCatching { mgr.removePrimaryClipChangedListener(cb) }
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
    private val recentSymbolStore: com.typeneo.settings.RecentSymbolStore = com.typeneo.settings.RecentSymbolStore(),
) {
    var activeCategory: String =
        if (recentSymbolStore.orderedSymbols().isNotEmpty()) "最近" else "常用"
        private set

    var continuousLock: Boolean = false
        private set

    fun categoryNames(): List<String> = CATEGORIES.keys.toList()

    fun symbolsInActiveCategory(): List<String> =
        if (activeCategory == "最近") recentSymbolStore.orderedSymbols() else CATEGORIES[activeCategory].orEmpty()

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
        recentSymbolStore.recordUse(symbol)
        dispatcher.onExternalOrManualEdit(originatingTarget, "symbol_commit")
        val outcome = dispatcher.commitText(originatingTarget, symbol, 1)
        if (!continuousLock) {
            subPanelHost.closeToActiveKeyboard()
        }
        return outcome
    }

    companion object {
        val CATEGORIES: LinkedHashMap<String, List<String>> = linkedMapOf(
            "最近" to emptyList(),
            "常用" to listOf(
                "，", "。", "？", "！", "、", "：", "；", "“", "”", "‘", "’", "（",
                "）", "《", "》", "【", "】", "「", "」", "—", "…", "～", "·", "@",
                ".", ",", "?", "!", ":", ";", "#", "$", "￥", "%", "&", "*",
                "+", "-", "=", "/", "\\", "_", "~", "→", "←", "↑", "↓", "✓",
            ),
            "中文" to listOf(
                "，", "。", "、", "；", "：", "？", "！", "……", "—", "～", "·", "“",
                "”", "‘", "’", "（", "）", "［", "］", "｛", "｝", "〈", "〉", "《",
                "》", "「", "」", "『", "』", "【", "】", "〖", "〗", "〔", "〕", "〘",
                "〙", "〚", "〛", "‖", "¦", "｜", "／", "＼", "￥", "＃", "＆", "＊",
            ),
            "英文" to listOf(
                ",", ".", ";", ":", "?", "!", "'", "\"", "(", ")", "[", "]",
                "{", "}", "<", ">", "/", "\\", "|", "-", "_", "+", "=", "*",
                "&", "^", "%", "$", "#", "@", "~", "`", "©", "®", "™", "§",
                "¶", "•", "…", "–", "—", "‹", "›", "«", "»", "„", "‚", "´",
            ),
            "数学" to listOf(
                "+", "-", "×", "÷", "=", "≠", "≈", "≡", "<", ">", "≤", "≥",
                "±", "∓", "∞", "∑", "∏", "√", "∛", "∫", "∬", "∮", "∂", "∆",
                "∇", "∈", "∉", "⊂", "⊃", "⊆", "⊇", "∪", "∩", "∅", "⊥", "∥",
                "∠", "°", "′", "″", "‰", "‱", "%", "∝", "∴", "∵", "∀", "∃",
                "π", "α", "β", "γ", "δ", "θ", "λ", "μ", "σ", "ω", "²", "³",
            ),
            "序号" to listOf(
                "①", "②", "③", "④", "⑤", "⑥", "⑦", "⑧", "⑨", "⑩", "⑪", "⑫",
                "⑬", "⑭", "⑮", "⑯", "⑰", "⑱", "⑲", "⑳", "⑴", "⑵", "⑶", "⑷",
                "⑸", "⑹", "⑺", "⑻", "⑼", "⑽", "⒈", "⒉", "⒊", "⒋", "⒌", "⒍",
                "⒎", "⒏", "⒐", "⒑", "Ⅰ", "Ⅱ", "Ⅲ", "Ⅳ", "Ⅴ", "Ⅵ", "Ⅶ", "Ⅷ",
                "Ⅸ", "Ⅹ", "ⅰ", "ⅱ", "ⅲ", "ⅳ", "ⅴ", "㈠", "㈡", "㈢", "㈣", "㈤",
                "㈥", "㈦", "㈧", "㈨", "㈩", "Ⓐ", "Ⓑ", "Ⓒ", "①", "❷", "❸", "❹",
            ),
            "箭头" to listOf(
                "→", "←", "↑", "↓", "↔", "↕", "↗", "↘", "↙", "↖", "⇒", "⇐",
                "⇑", "⇓", "⇔", "⇕", "➔", "➜", "➤", "➥", "➦", "➧", "➨", "↩",
                "↪", "↺", "↻", "⇄", "⇅", "⇆", "⇌", "⟶", "⟵", "⟷", "⟹", "⟸",
                "⟺", "►", "◄", "▲", "▼", "▶", "◀", "▸", "◂", "▴", "▾", "⤵",
            ),
            "货币" to listOf(
                "¥", "￥", "$", "€", "£", "¢", "₩", "₹", "₽", "฿", "₫", "₺",
                "₴", "₿", "¤", "₣", "₤", "₧", "₪", "₮", "₦", "₱", "₲", "₵",
                "₸", "₼", "₾", "＄", "￠", "￡", "￥", "€", "₠", "₢", "₥", "₯",
            ),
            "单位" to listOf(
                "℃", "℉", "㎡", "㎥", "㎞", "㎝", "㎜", "㎏", "㎎", "㎖", "㎗", "㎐",
                "㎑", "㎒", "㎓", "㎾", "㎿", "㎸", "㏂", "㏘", "‰", "‱", "°", "′",
                "″", "μm", "nm", "mm", "cm", "dm", "km", "mg", "kg", "mL", "L", "Hz",
                "dB", "KB", "MB", "GB", "TB", "ms", "min", "hr", "kW", "MW", "kV", "Pa",
            ),
            "制表" to listOf(
                "─", "━", "│", "┃", "┌", "┐", "└", "┘", "├", "┤", "┬", "┴",
                "┼", "═", "║", "╔", "╗", "╚", "╝", "╠", "╣", "╦", "╩", "╬",
                "★", "☆", "●", "○", "◎", "◆", "◇", "■", "□", "▪", "▫", "▲",
                "△", "▼", "▽", "✓", "✔", "✕", "✖", "✗", "✘", "☑", "☐", "☒",
            ),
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

    private val recentItems: MutableList<String> = DEFAULT_RECENT.toMutableList()

    fun categoryNames(): List<String> = CATEGORIES.keys.toList()

    fun itemsInActiveCategory(): List<String> =
        if (activeCategory == "最近") recentItems.toList() else CATEGORIES[activeCategory].orEmpty()

    fun isKaomojiCategory(): Boolean = activeCategory == "颜文字"

    fun selectCategory(category: String) {
        if (CATEGORIES.containsKey(category)) {
            activeCategory = category
        }
    }

    fun pressEmoji(emoji: String): WriteOutcome {
        dispatcher.onExternalOrManualEdit(originatingTarget, "emoji_commit")
        recentItems.remove(emoji)
        recentItems.add(0, emoji)
        while (recentItems.size > MAX_RECENT_COUNT) {
            recentItems.removeAt(recentItems.lastIndex)
        }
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
        private const val MAX_RECENT_COUNT = 36
        private val DEFAULT_RECENT = listOf(
            "😂", "🥹", "🤣", "😊", "😍", "🥰", "😘", "🤔",
            "😅", "😭", "🙏", "👍", "🔥", "❤️", "✨", "🎉",
            "👌", "🤝", "😎", "🥳", "😴", "🥺", "🙄", "😤",
        )

        val CATEGORIES: LinkedHashMap<String, List<String>> = linkedMapOf(
            "最近" to DEFAULT_RECENT,
            "笑脸" to listOf(
                "😀", "😃", "😄", "😁", "😆", "😅", "🤣", "😂", "🙂", "🙃", "😉", "😊",
                "😇", "🥰", "😍", "🤩", "😘", "😗", "😚", "😋", "😛", "😜", "🤪", "😝",
                "🤑", "🤗", "🤭", "🤫", "🤔", "🤐", "🤨", "😐", "😑", "😶", "😏", "😒",
                "🙄", "😬", "🤥", "😌", "😔", "😪", "🤤", "😴", "😷", "🤒", "🤕", "🤢",
                "🤮", "🤧", "🥵", "🥶", "🥴", "😵", "🤯", "🤠", "🥳", "🥸", "😎", "🤓",
                "🧐", "😕", "😟", "🙁", "😮", "😯", "😲", "😳", "🥺", "🥹", "😦", "😧",
                "😨", "😰", "😥", "😢", "😭", "😱", "😖", "😣", "😞", "😓", "😩", "😫",
                "🥱", "😤", "😡", "😠", "🤬", "😈", "👿", "💀", "☠️", "💩", "🤡", "👻",
                "👽", "🤖", "🙈", "🙉", "🙊",
            ),
            "手势" to listOf(
                "👋", "🤚", "🖐️", "✋", "🖖", "👌", "🤌", "🤏", "✌️", "🤞", "🤟", "🤘",
                "🤙", "👈", "👉", "👆", "🖕", "👇", "☝️", "👍", "👎", "✊", "👊", "🤛",
                "🤜", "👏", "🙌", "👐", "🤲", "🤝", "🙏", "✍️", "💅", "💪", "🦾", "👀",
                "👁️", "🧠", "🫀", "🫶", "❤️‍🔥", "🙇", "🙋", "🤷", "🤦", "🎉", "🫡", "🫣",
            ),
            "爱心" to listOf(
                "❤️", "🧡", "💛", "💚", "💙", "💜", "🖤", "🤍", "🤎", "💔", "❣️", "💕",
                "💞", "💓", "💗", "💖", "💘", "💝", "💟", "✨", "🌟", "⭐", "💫", "🔥",
                "💥", "💯", "💢", "💤", "💦", "💨", "🎉", "🎊", "🎈", "🎁", "🏆", "🥇",
                "🥈", "🥉", "🏅", "👑", "💎", "🌹", "🥀", "💐",
            ),
            "动物" to listOf(
                "🐶", "🐱", "🐭", "🐹", "🐰", "🦊", "🐻", "🐼", "🐨", "🐯", "🦁", "🐮",
                "🐷", "🐸", "🐵", "🐒", "🐔", "🐧", "🐦", "🐤", "🦆", "🦅", "🦉", "🦇",
                "🐺", "🐗", "🐴", "🦄", "🐝", "🐛", "🦋", "🐌", "🐞", "🐜", "🦟", "🐢",
                "🐍", "🦎", "🐙", "🦑", "🦐", "🦀", "🐡", "🐠", "🐟", "🐬", "🐳", "🐋",
                "🦈", "🐊", "🐘", "🦒", "🦘", "🐪", "🌸", "🌺", "🌻", "🌹", "🌷", "🌼",
                "🌱", "🌲", "🌳", "🍀", "🍁", "🍂", "🍃", "🌈", "☀️", "🌤️", "⛅", "🌧️",
                "⛈️", "❄️", "🌙", "⭐",
            ),
            "美食" to listOf(
                "🍎", "🍐", "🍊", "🍋", "🍌", "🍉", "🍇", "🍓", "🫐", "🍈", "🍒", "🍑",
                "🥭", "🍍", "🥥", "🥝", "🍅", "🥑", "🥦", "🥬", "🥒", "🌶️", "🌽", "🥕",
                "🧄", "🧅", "🥔", "🥐", "🍞", "🥖", "🥨", "🧀", "🥚", "🍳", "🥞", "🧇",
                "🥓", "🥩", "🍗", "🍖", "🌭", "🍔", "🍟", "🍕", "🥪", "🌮", "🌯", "🥗",
                "🍜", "🍝", "🍛", "🍣", "🍱", "🥟", "🍤", "🍙", "🍚", "🍘", "🍥", "🍡",
                "🍧", "🍨", "🍦", "🥧", "🧁", "🍰", "🎂", "🍮", "🍭", "🍬", "🍫", "🍿",
                "🍩", "🍪", "☕", "🍵", "🧃", "🥤", "🧋", "🍺", "🍻", "🥂", "🍷", "🥃",
                "🍸", "🍹", "🍾",
            ),
            "活动" to listOf(
                "⚽", "🏀", "🏈", "⚾", "🥎", "🎾", "🏐", "🏉", "🥏", "🎱", "🏓", "🏸",
                "🏒", "🏑", "🏏", "🥅", "⛳", "🏹", "🎣", "🥊", "🥋", "🎽", "🛹", "🛼",
                "🛷", "⛸️", "🥌", "🎿", "⛷️", "🏂", "🏋️", "🚴", "🏃", "🚶", "🧘", "🎮",
                "🕹️", "🎲", "♟️", "🎯", "🎳", "🎬", "🎤", "🎧", "🎼", "🎹", "🥁", "🎸",
                "🎺", "🎻", "🚗", "🚕", "🚌", "🚓", "🚑", "🚒", "✈️", "🚀", "🛸", "⛵",
                "🏠", "🏢", "🏥", "🏫", "🏦", "🏨", "🏪",
            ),
            "办公" to listOf(
                "💻", "🖥️", "🖨️", "⌨️", "🖱️", "📱", "📲", "☎️", "📞", "📟", "📠", "📺",
                "📻", "🧭", "⏱️", "⏰", "⌚", "📡", "🔋", "🔌", "💡", "🔦", "🕯️", "💸",
                "💵", "💴", "💶", "💷", "💳", "💎", "⚖️", "🔧", "🔨", "🛠️", "⛏️", "🔩",
                "⚙️", "🔗", "📎", "🖇️", "📏", "📐", "✂️", "📌", "📍", "🗑️", "🔒", "🔓",
                "🔑", "🗝️", "📝", "✏️", "✒️", "🖋️", "📚", "📖", "📒", "📕", "📗", "📘",
                "📙", "📰", "📄", "📃", "📑", "📊", "📈", "📉", "📆", "📅", "🗓️", "📁",
                "📂", "🗂️", "✅", "❌", "⭕", "❓", "❗", "‼️", "⁉️", "⚠️", "🚫", "🔞",
            ),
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
 * - Copy/Cut buttons are hidden & disabled when `!policy.allowContextRead && !policy.allowClipHistoryWrite`.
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
    private val copyActionHandler: (InputTarget) -> Boolean = { false },
    private val cutActionHandler: (InputTarget) -> Boolean = { false },
    private val moveToBoundaryHandler: (target: InputTarget, toEnd: Boolean, extendSelection: Boolean) -> Boolean = { _, _, _ -> false },
    private val moveVerticalHandler: (target: InputTarget, down: Boolean, extendSelection: Boolean) -> Boolean = { _, _, _ -> false },
    private val sensitiveDetector: (String) -> Boolean = { false },
) {
    var selectMode: Boolean = false
        private set

    fun buttonStates(policy: InputCapabilityPolicy = dispatcher.currentPolicy()): List<CursorButtonState> {
        val allowCopyCutSelect = policy.allowContextRead || policy.allowClipHistoryWrite
        val allowHistory = policy.allowClipHistoryWrite && policy.allowClipAutoPresent
        return listOf(
            CursorButtonState(CursorEditAction.UP, "↑", visible = true, enabled = true),
            CursorButtonState(CursorEditAction.LEFT, "←", visible = true, enabled = true),
            CursorButtonState(CursorEditAction.SELECT_TOGGLE, "选择", visible = true, enabled = true, active = selectMode),
            CursorButtonState(CursorEditAction.RIGHT, "→", visible = true, enabled = true),
            CursorButtonState(CursorEditAction.DOWN, "↓", visible = true, enabled = true),
            CursorButtonState(CursorEditAction.SELECT_ALL, "全选", visible = allowCopyCutSelect, enabled = allowCopyCutSelect),
            CursorButtonState(CursorEditAction.COPY, "复制", visible = allowCopyCutSelect, enabled = allowCopyCutSelect),
            CursorButtonState(CursorEditAction.CUT, "剪切", visible = allowCopyCutSelect, enabled = allowCopyCutSelect),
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
            !(policy.allowContextRead || policy.allowClipHistoryWrite)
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
                if (moveVerticalHandler(originatingTarget, false, selectMode)) {
                    CursorActionResult.Success()
                } else {
                    moveBoundary(toEnd = false)
                    val msg = "当前输入框无逐行定位，已移至文首"
                    subPanelHost.showToast(msg)
                    CursorActionResult.Success(msg)
                }
            }

            CursorEditAction.HOME -> {
                moveBoundary(toEnd = false)
                CursorActionResult.Success("文首")
            }

            CursorEditAction.DOWN -> {
                if (moveVerticalHandler(originatingTarget, true, selectMode)) {
                    CursorActionResult.Success()
                } else {
                    moveBoundary(toEnd = true)
                    val msg = "当前输入框无逐行定位，已移至文末"
                    subPanelHost.showToast(msg)
                    CursorActionResult.Success(msg)
                }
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
                if (policy.allowContextRead) {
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
                } else {
                    if (copyActionHandler(originatingTarget)) {
                        val msg = "已复制到剪贴板（仅本地）"
                        subPanelHost.showToast(msg)
                        CursorActionResult.Success(msg)
                    } else {
                        CursorActionResult.NoSelectionOrEmpty
                    }
                }
            }

            CursorEditAction.CUT -> {
                if (policy.allowContextRead) {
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
                } else {
                    if (cutActionHandler(originatingTarget)) {
                        val msg = "已剪切到剪贴板（仅本地）"
                        subPanelHost.showToast(msg)
                        CursorActionResult.Success(msg)
                    } else {
                        CursorActionResult.NoSelectionOrEmpty
                    }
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
        val sel = dispatcher.snapshot(originatingTarget).selection
        val safeDelta = if (sel != null && !toEnd) {
            -maxOf(sel.start, sel.end).coerceAtMost(256)
        } else if (toEnd) {
            256
        } else {
            -256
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
    private val phraseStore: PhraseStorePort? = null,
) {
    var activeBucket: ClipboardBucket = ClipboardBucket.RECENT
        private set

    val usesUnifiedPhraseStore: Boolean
        get() = phraseStore != null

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

    fun listFrequentPhrases(): List<String> {
        if (!canPresentInternalHistory()) return emptyList()
        return phraseStore?.listPhrases().orEmpty()
    }

    fun addFrequentPhrase(text: String): Boolean {
        val cleaned = text.trim()
        if (cleaned.isEmpty()) return false
        val ps = phraseStore ?: return false
        ps.addPhrase(cleaned)
        subPanelHost.showToast("已添加到常用")
        return true
    }

    fun deleteFrequentPhrase(text: String) {
        phraseStore?.deletePhrase(text)
    }

    fun commitPhrase(text: String): WriteOutcome {
        dispatcher.onExternalOrManualEdit(originatingTarget, "phrase_commit")
        val outcome = dispatcher.commitText(originatingTarget, text, 1)
        subPanelHost.closeToActiveKeyboard()
        subPanelHost.showToast("常用已上屏")
        return outcome
    }

    fun addRecordToFrequent(record: ClipboardRecord) {
        val ps = phraseStore
        if (ps != null) {
            ps.addPhrase(record.text.trim())
            subPanelHost.showToast("已添加到常用")
        } else {
            clipboardStore.moveBucket(record.id, ClipboardBucket.FREQUENT)
            subPanelHost.showToast("已移入常用")
        }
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
        if (activeBucket == ClipboardBucket.FREQUENT && phraseStore != null) {
            phraseStore.listPhrases().forEach { phraseStore.deletePhrase(it) }
        } else {
            clipboardStore.clearBucket(activeBucket)
        }
    }

    fun launchBigBang(record: ClipboardRecord) {
        if (record.isSensitive) {
            subPanelHost.showToast("敏感内容禁止发送至大爆炸")
            return
        }
        onLaunchBigBang(record.text, originatingTarget)
    }
}

// ==================== Programmatic Android Views ====================

internal object PanelTheme {
    @Volatile
    private var activePalette: PanelSkinPalette? = null

    @Volatile
    private var activeCustomBg: Boolean = false

    fun syncSkin(
        skin: KeyboardSkinSpec,
        customBgEnabled: Boolean,
        effectiveIsDark: Boolean,
    ) {
        activeCustomBg = customBgEnabled
        activePalette = KeyboardSkinCatalog.resolvePanelPalette(
            skin = skin,
            customBgEnabled = customBgEnabled,
            effectiveIsDark = effectiveIsDark,
        )
    }

    fun resolve(tokens: ThemeTokens): PanelSkinPalette {
        val current = activePalette
        if (current != null && current.isDark == tokens.isDark) {
            return current
        }
        return if (tokens.isDark) {
            KeyboardSkinCatalog.OBSIDIAN_NIGHT.panel
        } else {
            KeyboardSkinCatalog.CLOUD_MIST.panel
        }
    }

    fun bg(tokens: ThemeTokens): Int = resolve(tokens).bgSolid
    fun railBg(tokens: ThemeTokens): Int = resolve(tokens).railBg
    fun surface(tokens: ThemeTokens): Int = resolve(tokens).surface
    fun fnSurface(tokens: ThemeTokens): Int = resolve(tokens).fnSurface
    fun border(tokens: ThemeTokens): Int = resolve(tokens).border
    fun text(tokens: ThemeTokens): Int = resolve(tokens).text
    fun sub(tokens: ThemeTokens): Int = resolve(tokens).sub
    fun accent(tokens: ThemeTokens): Int = resolve(tokens).accent
    fun accentSoft(tokens: ThemeTokens): Int = resolve(tokens).accentSoft
    fun onAccent(tokens: ThemeTokens): Int = resolve(tokens).onAccent

    fun panelBackground(tokens: ThemeTokens, opaqueFallback: Boolean = false): Drawable {
        val p = resolve(tokens)
        if (opaqueFallback && activeCustomBg) {
            return GradientDrawable().apply { setColor(p.bgSolid) }
        }
        return if (p.bgColors.size >= 2) {
            GradientDrawable(GradientDrawable.Orientation.TOP_BOTTOM, p.bgColors.copyOf())
        } else {
            GradientDrawable().apply { setColor(p.bgColors.firstOrNull() ?: p.bgSolid) }
        }
    }

    fun roundedBg(
        color: Int,
        radiusDp: Float,
        density: Float,
        strokeColor: Int? = null,
        strokeWidthDp: Float = 0f,
    ): GradientDrawable =
        GradientDrawable().apply {
            setColor(color)
            cornerRadius = radiusDp * density
            if (strokeColor != null && strokeWidthDp > 0f) {
                setStroke((strokeWidthDp * density).toInt().coerceAtLeast(1), strokeColor)
            }
        }

    fun applyFlatStyle(btn: Button) {
        btn.stateListAnimator = null
        btn.elevation = 0f
        btn.minWidth = 0
        btn.minimumWidth = 0
        btn.minHeight = 0
        btn.minimumHeight = 0
        btn.isAllCaps = false
        btn.includeFontPadding = false
    }

    fun flatButton(
        context: Context,
        label: String,
        textColor: Int,
        bgColor: Int,
        radiusDp: Float,
        density: Float,
        textSizeSp: Float = 12f,
        strokeColor: Int? = null,
        strokeWidthDp: Float = 0f,
        padHDp: Int = 0,
        padVDp: Int = 0,
        onClick: () -> Unit,
    ): Button = Button(context).apply {
        applyFlatStyle(this)
        text = label
        textSize = textSizeSp
        gravity = Gravity.CENTER
        setTextColor(textColor)
        background = roundedBg(bgColor, radiusDp, density, strokeColor, strokeWidthDp)
        setPadding(dp(padHDp, density), dp(padVDp, density), dp(padHDp, density), dp(padVDp, density))
        setOnClickListener { onClick() }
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
        background = PanelTheme.panelBackground(tokens)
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
            val isEnter = label == "↵"
            rightCol.addView(makeKey(label, isFn = true, d, isAccent = isEnter, onClick = action).apply {
                layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, 0, 1f).apply {
                    bottomMargin = PanelTheme.dp(4, d)
                }
            })
        }
        addView(rightCol)
    }

    private fun makeKey(
        label: String,
        isFn: Boolean,
        d: Float,
        isAccent: Boolean = false,
        onClick: () -> Unit,
    ): Button =
        PanelTheme.flatButton(
            context = context,
            label = label,
            textColor = if (isAccent) PanelTheme.onAccent(tokens) else PanelTheme.text(tokens),
            bgColor = when {
                isAccent -> PanelTheme.accent(tokens)
                isFn -> PanelTheme.fnSurface(tokens)
                else -> PanelTheme.surface(tokens)
            },
            radiusDp = 7f,
            density = d,
            textSizeSp = if (isFn) 13f else 17f * tokens.keyFontScale,
            strokeColor = if (isAccent) null else PanelTheme.border(tokens),
            strokeWidthDp = 0.75f,
            onClick = onClick,
        )
}

class SymbolsPanelView(
    context: Context,
    private val controller: SymbolsPanelController,
    private val tokens: ThemeTokens,
) : LinearLayout(context) {

    private val railList = LinearLayout(context).apply { orientation = VERTICAL }
    private val lockBtn = Button(context)
    private val grid = GridLayout(context).apply { columnCount = 6 }

    init {
        val d = resources.displayMetrics.density
        orientation = HORIZONTAL
        background = PanelTheme.panelBackground(tokens)

        // Left vertical category rail (56dp) matching CandidateExpandedPanelView
        val leftRail = LinearLayout(context).apply {
            orientation = VERTICAL
            setBackgroundColor(PanelTheme.railBg(tokens))
            val rp = PanelTheme.dp(4, d)
            setPadding(rp, PanelTheme.dp(6, d), rp, PanelTheme.dp(6, d))
            layoutParams = LayoutParams(PanelTheme.dp(56, d), LayoutParams.MATCH_PARENT)
        }
        val railScroll = ScrollView(context).apply {
            isVerticalScrollBarEnabled = false
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, 0, 1f)
            addView(railList)
        }
        lockBtn.apply {
            PanelTheme.applyFlatStyle(this)
            textSize = 11f
            setOnClickListener {
                controller.toggleContinuousLock()
                render()
            }
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, PanelTheme.dp(34, d)).apply {
                topMargin = PanelTheme.dp(4, d)
            }
        }
        leftRail.addView(railScroll)
        leftRail.addView(lockBtn)
        addView(leftRail)

        // Subtle 1dp vertical divider
        addView(View(context).apply {
            setBackgroundColor(PanelTheme.border(tokens))
            layoutParams = LayoutParams(PanelTheme.dp(1, d).coerceAtLeast(1), LayoutParams.MATCH_PARENT)
        })

        // Right 6-column symbol grid
        val gridScroll = ScrollView(context).apply {
            isVerticalScrollBarEnabled = false
            val pad = PanelTheme.dp(6, d)
            setPadding(pad, pad, pad, pad)
            layoutParams = LayoutParams(0, LayoutParams.MATCH_PARENT, 1f)
            addView(grid)
        }
        addView(gridScroll)
        render()
    }

    fun render() {
        val d = resources.displayMetrics.density
        railList.removeAllViews()
        controller.categoryNames().forEach { cat ->
            val active = cat == controller.activeCategory
            val activeBg = PanelTheme.surface(tokens)
            val activeText = PanelTheme.accent(tokens)
            railList.addView(PanelTheme.flatButton(
                context = context,
                label = cat,
                textColor = if (active) activeText else PanelTheme.sub(tokens),
                bgColor = if (active) activeBg else 0x00000000,
                radiusDp = 8f,
                density = d,
                textSizeSp = 12f,
                strokeColor = if (active) PanelTheme.border(tokens) else null,
                strokeWidthDp = 0.6f,
                padHDp = 4,
                padVDp = 2,
            ) {
                controller.selectCategory(cat)
                render()
            }.apply {
                if (active) setTypeface(typeface, android.graphics.Typeface.BOLD)
                layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, PanelTheme.dp(34, d)).apply {
                    bottomMargin = PanelTheme.dp(3, d)
                }
            })
        }

        lockBtn.text = if (controller.continuousLock) "🔒连续" else "连续"
        PanelTheme.applyFlatStyle(lockBtn)
        lockBtn.setPadding(PanelTheme.dp(2, d), PanelTheme.dp(2, d), PanelTheme.dp(2, d), PanelTheme.dp(2, d))
        lockBtn.setTextColor(if (controller.continuousLock) PanelTheme.accent(tokens) else PanelTheme.sub(tokens))
        lockBtn.background = PanelTheme.roundedBg(
            if (controller.continuousLock) PanelTheme.accentSoft(tokens) else PanelTheme.surface(tokens),
            8f,
            d,
            strokeColor = if (controller.continuousLock) null else PanelTheme.border(tokens),
            strokeWidthDp = 0.6f,
        )

        grid.removeAllViews()
        val symbols = controller.symbolsInActiveCategory()
        if (symbols.isEmpty()) {
            val emptyView = TextView(context).apply {
                text = "暂无最近使用的符号"
                textSize = 13f
                gravity = Gravity.CENTER
                setTextColor(PanelTheme.sub(tokens))
                setPadding(PanelTheme.dp(12, d), PanelTheme.dp(36, d), PanelTheme.dp(12, d), PanelTheme.dp(36, d))
            }
            val lp = GridLayout.LayoutParams(
                GridLayout.spec(0),
                GridLayout.spec(0, 6, 1f),
            ).apply {
                width = 0
            }
            grid.addView(emptyView, lp)
            return
        }
        symbols.forEachIndexed { idx, sym ->
            val cell = PanelTheme.flatButton(
                context = context,
                label = sym,
                textColor = PanelTheme.text(tokens),
                bgColor = PanelTheme.surface(tokens),
                radiusDp = 7f,
                density = d,
                textSizeSp = if (sym.length >= 2) 12.5f else 16f,
                strokeColor = PanelTheme.border(tokens),
                strokeWidthDp = 0.6f,
            ) {
                controller.pressSymbol(sym)
                if (controller.continuousLock && controller.activeCategory == "最近") {
                    render()
                }
            }
            val lp = GridLayout.LayoutParams(
                GridLayout.spec(idx / 6),
                GridLayout.spec(idx % 6, 1f),
            ).apply {
                width = 0
                height = PanelTheme.dp(44, d)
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
        background = PanelTheme.panelBackground(tokens)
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
        val bsBtn = PanelTheme.flatButton(
            context = context,
            label = "⌫",
            textColor = PanelTheme.text(tokens),
            bgColor = PanelTheme.fnSurface(tokens),
            radiusDp = 6f,
            density = d,
            textSizeSp = 14f,
            strokeColor = PanelTheme.border(tokens),
            strokeWidthDp = 0.6f,
            padHDp = 12,
        ) { controller.pressBackspace() }.apply {
            layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, PanelTheme.dp(30, d))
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
            val cell = PanelTheme.flatButton(
                context = context,
                label = item,
                textColor = PanelTheme.text(tokens),
                bgColor = 0x00000000,
                radiusDp = 6f,
                density = d,
                textSizeSp = if (isKaomoji) 12f else 20f,
            ) { controller.pressEmoji(item) }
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
            tabsRow.addView(PanelTheme.flatButton(
                context = context,
                label = cat,
                textColor = if (active) PanelTheme.onAccent(tokens) else PanelTheme.sub(tokens),
                bgColor = if (active) PanelTheme.accent(tokens) else PanelTheme.surface(tokens),
                radiusDp = 999f,
                density = d,
                textSizeSp = 12f,
                strokeColor = if (active) null else PanelTheme.border(tokens),
                strokeWidthDp = 0.6f,
                padHDp = 10,
                padVDp = 2,
            ) {
                controller.selectCategory(cat)
                render()
            }.apply {
                layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, PanelTheme.dp(28, d)).apply {
                    marginEnd = PanelTheme.dp(5, d)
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
        background = PanelTheme.panelBackground(tokens)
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
        PanelTheme.flatButton(
            context = context,
            label = state.label,
            textColor = if (state.active) PanelTheme.onAccent(tokens) else PanelTheme.text(tokens),
            bgColor = if (state.active) PanelTheme.accent(tokens) else PanelTheme.surface(tokens),
            radiusDp = 9f,
            density = d,
            textSizeSp = 13f,
            strokeColor = if (state.active) null else PanelTheme.border(tokens),
            strokeWidthDp = 0.75f,
        ) {
            controller.perform(state.action)
            render()
        }.apply {
            visibility = if (state.visible) View.VISIBLE else View.INVISIBLE
            isEnabled = state.enabled
            alpha = if (state.enabled) 1f else 0.35f
        }
}

class ClipboardPanelView(
    context: Context,
    private val controller: ClipboardPanelController,
    private var tokens: ThemeTokens,
    private val onSyncSystemClipboard: (() -> Unit)? = null,
    private val systemClipboardProvider: (() -> String?)? = null,
    private val currentInputTextProvider: (() -> String?)? = null,
    private val onOpenPhraseEditor: (() -> Unit)? = null,
) : LinearLayout(context) {

    private val tabsRow = LinearLayout(context).apply { orientation = HORIZONTAL }
    private val clearBtn = Button(context)
    private var syncBtn: Button? = null
    private val listContainer = LinearLayout(context).apply { orientation = VERTICAL }
    private var openSwipeCard: View? = null

    init {
        val d = resources.displayMetrics.density
        orientation = VERTICAL
        background = PanelTheme.panelBackground(tokens)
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
        if (onSyncSystemClipboard != null) {
            val btn = PanelTheme.flatButton(
                context = context,
                label = "同步系统",
                textColor = PanelTheme.accent(tokens),
                bgColor = PanelTheme.accentSoft(tokens),
                radiusDp = 6f,
                density = d,
                textSizeSp = 11.5f,
                padHDp = 9,
            ) {
                onSyncSystemClipboard.invoke()
                render()
            }.apply {
                layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, PanelTheme.dp(28, d)).apply {
                    marginEnd = PanelTheme.dp(5, d)
                }
            }
            syncBtn = btn
            header.addView(btn)
        }
        clearBtn.apply {
            PanelTheme.applyFlatStyle(this)
            text = "清空"
            textSize = 11.5f
            setTextColor(PanelTheme.sub(tokens))
            background = PanelTheme.roundedBg(
                PanelTheme.surface(tokens),
                6f,
                d,
                strokeColor = PanelTheme.border(tokens),
                strokeWidthDp = 0.75f,
            )
            setPadding(PanelTheme.dp(10, d), 0, PanelTheme.dp(10, d), 0)
            layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, PanelTheme.dp(28, d))
            setOnClickListener {
                controller.clearActiveBucket()
                render()
            }
        }
        header.addView(clearBtn)
        addView(header)

        val scroll = ScrollView(context).apply {
            isVerticalScrollBarEnabled = false
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, 0, 1f)
            addView(listContainer)
        }
        addView(scroll)
        render()
    }

    fun updateTokens(newTokens: ThemeTokens) {
        tokens = newTokens
        val d = resources.displayMetrics.density
        background = PanelTheme.panelBackground(tokens)
        syncBtn?.apply {
            setTextColor(PanelTheme.accent(tokens))
            background = PanelTheme.roundedBg(PanelTheme.accentSoft(tokens), 6f, d)
        }
        clearBtn.apply {
            setTextColor(PanelTheme.sub(tokens))
            background = PanelTheme.roundedBg(
                PanelTheme.surface(tokens),
                6f,
                d,
                strokeColor = PanelTheme.border(tokens),
                strokeWidthDp = 0.75f,
            )
        }
        render()
    }

    fun render() {
        val d = resources.displayMetrics.density
        openSwipeCard = null
        tabsRow.removeAllViews()
        val bucketLabels = listOf(
            ClipboardBucket.RECENT to "最近",
            ClipboardBucket.PINNED to "置顶",
            ClipboardBucket.FREQUENT to "常用",
        )
        bucketLabels.forEach { (bucket, label) ->
            val active = bucket == controller.activeBucket
            tabsRow.addView(PanelTheme.flatButton(
                context = context,
                label = label,
                textColor = if (active) PanelTheme.onAccent(tokens) else PanelTheme.sub(tokens),
                bgColor = if (active) PanelTheme.accent(tokens) else PanelTheme.surface(tokens),
                radiusDp = 999f,
                density = d,
                textSizeSp = 12f,
                strokeColor = if (active) null else PanelTheme.border(tokens),
                strokeWidthDp = 0.6f,
                padHDp = 10,
                padVDp = 2,
            ) {
                controller.selectBucket(bucket)
                render()
            }.apply {
                layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, PanelTheme.dp(28, d)).apply {
                    marginEnd = PanelTheme.dp(5, d)
                }
            })
        }

        val isUnifiedFrequent = controller.activeBucket == ClipboardBucket.FREQUENT && controller.usesUnifiedPhraseStore
        clearBtn.visibility = if (isUnifiedFrequent) View.GONE else View.VISIBLE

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

        if (isUnifiedFrequent) {
            renderFrequentPhrasesTab(d)
            return
        }

        val records = controller.listActiveRecords()
        if (records.isEmpty()) {
            listContainer.addView(TextView(context).apply {
                text = "剪贴板为空\n提示：条目左划删除 · 右划加入常用"
                textSize = 12f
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
                background = PanelTheme.roundedBg(
                    PanelTheme.surface(tokens),
                    10f,
                    d,
                    strokeColor = PanelTheme.border(tokens),
                    strokeWidthDp = 0.6f,
                )
                setPadding(PanelTheme.dp(10, d), PanelTheme.dp(8, d), PanelTheme.dp(10, d), PanelTheme.dp(8, d))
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
            if (!record.isSensitive) {
                actions.addView(makeMiniBtn("💥 炸", highlighted = true, d) { controller.launchBigBang(record) })
            }
            actions.addView(makeMiniBtn(
                if (record.bucket == ClipboardBucket.PINNED) "已顶" else "置顶",
                highlighted = record.bucket == ClipboardBucket.PINNED,
                d,
            ) {
                controller.togglePin(record)
                render()
            })
            card.addView(textView)
            card.addView(actions)

            val swipeRow = buildSwipeRow(
                foregroundCard = card,
                enableRightAddFrequent = record.bucket != ClipboardBucket.FREQUENT,
                d = d,
                onTap = { controller.commitRecord(record) },
                onRightSwipeAddFrequent = {
                    controller.addRecordToFrequent(record)
                    render()
                },
                onDeleteClick = {
                    controller.deleteRecord(record.id)
                    render()
                },
            )
            listContainer.addView(swipeRow)
        }
    }

    private fun renderFrequentPhrasesTab(d: Float) {
        val addRow = LinearLayout(context).apply {
            orientation = HORIZONTAL
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = PanelTheme.dp(6, d)
            }
        }
        addRow.addView(PanelTheme.flatButton(
            context = context,
            label = "+ 存剪贴板",
            textColor = PanelTheme.accent(tokens),
            bgColor = PanelTheme.accentSoft(tokens),
            radiusDp = 8f,
            density = d,
            textSizeSp = 11.5f,
            padHDp = 6,
        ) {
            val clip = systemClipboardProvider?.invoke()?.trim().orEmpty()
            if (clip.isEmpty()) {
                android.widget.Toast.makeText(context, "系统剪贴板为空", android.widget.Toast.LENGTH_SHORT).show()
            } else {
                controller.addFrequentPhrase(clip)
                render()
            }
        }.apply {
            layoutParams = LayoutParams(0, PanelTheme.dp(30, d), 1f).apply {
                marginEnd = PanelTheme.dp(4, d)
            }
        })
        addRow.addView(PanelTheme.flatButton(
            context = context,
            label = "+ 存当前输入",
            textColor = PanelTheme.text(tokens),
            bgColor = PanelTheme.surface(tokens),
            radiusDp = 8f,
            density = d,
            textSizeSp = 11.5f,
            strokeColor = PanelTheme.border(tokens),
            strokeWidthDp = 0.7f,
            padHDp = 6,
        ) {
            val draft = currentInputTextProvider?.invoke()?.trim().orEmpty()
            if (draft.isEmpty()) {
                android.widget.Toast.makeText(context, "当前输入框为空", android.widget.Toast.LENGTH_SHORT).show()
            } else {
                controller.addFrequentPhrase(draft)
                render()
            }
        }.apply {
            layoutParams = LayoutParams(0, PanelTheme.dp(30, d), 1f).apply {
                marginEnd = if (onOpenPhraseEditor != null) PanelTheme.dp(4, d) else 0
            }
        })
        if (onOpenPhraseEditor != null) {
            addRow.addView(PanelTheme.flatButton(
                context = context,
                label = "✎ 自定义",
                textColor = 0xFFFFFFFF.toInt(),
                bgColor = PanelTheme.accent(tokens),
                radiusDp = 8f,
                density = d,
                textSizeSp = 11.5f,
                padHDp = 8,
            ) {
                onOpenPhraseEditor.invoke()
            }.apply {
                layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, PanelTheme.dp(30, d))
            })
        }
        listContainer.addView(addRow)

        val phrases = controller.listFrequentPhrases()
        if (phrases.isEmpty()) {
            listContainer.addView(TextView(context).apply {
                text = "暂无常用短语\n可从「最近」右划添加，或点击上方按钮自定义"
                textSize = 12f
                gravity = Gravity.CENTER
                setTextColor(PanelTheme.sub(tokens))
                setPadding(0, PanelTheme.dp(20, d), 0, PanelTheme.dp(20, d))
            })
            return
        }

        phrases.forEach { phrase ->
            val card = LinearLayout(context).apply {
                orientation = HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                background = PanelTheme.roundedBg(
                    PanelTheme.surface(tokens),
                    10f,
                    d,
                    strokeColor = PanelTheme.border(tokens),
                    strokeWidthDp = 0.6f,
                )
                setPadding(PanelTheme.dp(11, d), PanelTheme.dp(9, d), PanelTheme.dp(11, d), PanelTheme.dp(9, d))
            }
            card.addView(TextView(context).apply {
                text = phrase
                textSize = 12.5f
                maxLines = 2
                setTextColor(PanelTheme.text(tokens))
                layoutParams = LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f)
            })
            val swipeRow = buildSwipeRow(
                foregroundCard = card,
                enableRightAddFrequent = false,
                d = d,
                onTap = { controller.commitPhrase(phrase) },
                onRightSwipeAddFrequent = {},
                onDeleteClick = {
                    controller.deleteFrequentPhrase(phrase)
                    render()
                },
            )
            listContainer.addView(swipeRow)
        }
    }

    private fun buildSwipeRow(
        foregroundCard: View,
        enableRightAddFrequent: Boolean,
        d: Float,
        onTap: () -> Unit,
        onRightSwipeAddFrequent: () -> Unit,
        onDeleteClick: () -> Unit,
    ): android.widget.FrameLayout {
        val deleteWidthPx = PanelTheme.dp(72, d).toFloat()
        val addTriggerPx = PanelTheme.dp(56, d).toFloat()
        val touchSlop = android.view.ViewConfiguration.get(context).scaledTouchSlop.toFloat()

        val row = android.widget.FrameLayout(context).apply {
            background = PanelTheme.roundedBg(PanelTheme.fnSurface(tokens), 10f, d)
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = PanelTheme.dp(6, d)
            }
            clipChildren = true
            clipToOutline = true
        }

        // Left revealed layer ("+ 常用") — hidden while idle so translucent frosted cards never bleed neon green
        val addLayer: TextView? = if (enableRightAddFrequent) {
            TextView(context).apply {
                text = "+ 常用"
                textSize = 12f
                typeface = android.graphics.Typeface.DEFAULT_BOLD
                setTextColor(0xFFFFFFFF.toInt())
                gravity = Gravity.CENTER_VERTICAL or Gravity.START
                setPadding(PanelTheme.dp(14, d), 0, 0, 0)
                setBackgroundColor(0xFF10B981.toInt())
                visibility = View.INVISIBLE
                layoutParams = android.widget.FrameLayout.LayoutParams(
                    LayoutParams.MATCH_PARENT,
                    LayoutParams.MATCH_PARENT,
                )
            }.also { row.addView(it) }
        } else {
            null
        }

        // Right revealed red "删除" button — hidden while idle so translucent frosted cards never bleed red/ghost text
        val delBtn = TextView(context).apply {
            text = "删除"
            textSize = 12.5f
            typeface = android.graphics.Typeface.DEFAULT_BOLD
            setTextColor(0xFFFFFFFF.toInt())
            gravity = Gravity.CENTER
            setBackgroundColor(0xFFEF4444.toInt())
            visibility = View.INVISIBLE
            layoutParams = android.widget.FrameLayout.LayoutParams(
                deleteWidthPx.toInt(),
                LayoutParams.MATCH_PARENT,
                Gravity.END,
            )
            setOnClickListener { onDeleteClick() }
        }
        row.addView(delBtn)

        fun syncRevealVisibility(tx: Float) {
            addLayer?.visibility = if (tx > 1f) View.VISIBLE else View.INVISIBLE
            delBtn.visibility = if (tx < -1f) View.VISIBLE else View.INVISIBLE
        }

        fun animateCardTo(v: View, targetTx: Float, durationMs: Long) {
            v.animate().cancel()
            if (targetTx != 0f) {
                syncRevealVisibility(targetTx)
            }
            v.animate()
                .translationX(targetTx)
                .setDuration(durationMs)
                .withEndAction { syncRevealVisibility(v.translationX) }
                .start()
        }

        var downX = 0f
        var downY = 0f
        var startTx = 0f
        var draggingH = false

        foregroundCard.setOnTouchListener { v, ev ->
            when (ev.actionMasked) {
                android.view.MotionEvent.ACTION_DOWN -> {
                    if (openSwipeCard != null && openSwipeCard !== v) {
                        val prev = openSwipeCard
                        openSwipeCard = null
                        prev?.animate()?.cancel()
                        prev?.animate()?.translationX(0f)?.setDuration(140)?.withEndAction {
                            if (prev.translationX == 0f) {
                                (prev.parent as? android.widget.FrameLayout)?.let { prevRow ->
                                    for (i in 0 until prevRow.childCount) {
                                        val child = prevRow.getChildAt(i)
                                        if (child !== prev) child.visibility = View.INVISIBLE
                                    }
                                }
                            }
                        }?.start()
                    }
                    v.animate().cancel()
                    downX = ev.rawX
                    downY = ev.rawY
                    startTx = v.translationX
                    draggingH = false
                    true
                }

                android.view.MotionEvent.ACTION_MOVE -> {
                    val dx = ev.rawX - downX
                    val dy = ev.rawY - downY
                    if (!draggingH && kotlin.math.abs(dx) > touchSlop && kotlin.math.abs(dx) > kotlin.math.abs(dy) * 1.15f) {
                        draggingH = true
                        v.parent?.requestDisallowInterceptTouchEvent(true)
                    }
                    if (draggingH) {
                        val maxRight = if (enableRightAddFrequent) addTriggerPx * 1.35f else 0f
                        val nextTx = (startTx + dx).coerceIn(-deleteWidthPx * 1.15f, maxRight)
                        v.translationX = nextTx
                        syncRevealVisibility(nextTx)
                        return@setOnTouchListener true
                    }
                    false
                }

                android.view.MotionEvent.ACTION_UP, android.view.MotionEvent.ACTION_CANCEL -> {
                    v.parent?.requestDisallowInterceptTouchEvent(false)
                    if (draggingH) {
                        val tx = v.translationX
                        when {
                            enableRightAddFrequent && tx >= addTriggerPx -> {
                                animateCardTo(v, 0f, 160)
                                openSwipeCard = null
                                onRightSwipeAddFrequent()
                            }
                            tx <= -deleteWidthPx * 0.45f -> {
                                animateCardTo(v, -deleteWidthPx, 150)
                                openSwipeCard = v
                            }
                            else -> {
                                animateCardTo(v, 0f, 150)
                                if (openSwipeCard === v) openSwipeCard = null
                            }
                        }
                        draggingH = false
                        return@setOnTouchListener true
                    }
                    if (ev.actionMasked == android.view.MotionEvent.ACTION_UP) {
                        if (kotlin.math.abs(v.translationX) > 4f) {
                            animateCardTo(v, 0f, 140)
                            if (openSwipeCard === v) openSwipeCard = null
                        } else {
                            onTap()
                        }
                    }
                    true
                }

                else -> false
            }
        }

        row.addView(
            foregroundCard,
            android.widget.FrameLayout.LayoutParams(
                LayoutParams.MATCH_PARENT,
                LayoutParams.WRAP_CONTENT,
            ),
        )
        return row
    }

    private fun makeMiniBtn(label: String, highlighted: Boolean, d: Float, onClick: () -> Unit): Button =
        PanelTheme.flatButton(
            context = context,
            label = label,
            textColor = if (highlighted) PanelTheme.accent(tokens) else PanelTheme.sub(tokens),
            bgColor = if (highlighted) PanelTheme.accentSoft(tokens) else PanelTheme.bg(tokens),
            radiusDp = 6f,
            density = d,
            textSizeSp = 11f,
            padHDp = 7,
            onClick = onClick,
        ).apply {
            layoutParams = LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, PanelTheme.dp(26, d)).apply {
                marginStart = PanelTheme.dp(4, d)
            }
        }
}
