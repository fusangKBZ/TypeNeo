package com.typeneo.ime.panels

import android.content.ClipData
import android.content.ClipDescription
import android.content.ClipboardManager
import android.content.Context
import android.content.res.ColorStateList
import android.graphics.Color
import android.graphics.drawable.Drawable
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.RippleDrawable
import android.os.Build
import android.text.TextUtils
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.VelocityTracker
import android.view.View
import android.view.ViewConfiguration
import android.view.ViewGroup
import android.view.animation.DecelerateInterpolator
import android.view.inputmethod.EditorInfo
import android.widget.Button
import android.widget.FrameLayout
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
import com.typeneo.settings.SpringSegmentedControl
import com.typeneo.settings.TactileSpring
import kotlin.math.abs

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

    fun activeCategoryIndex(): Int = categoryNames().indexOf(activeCategory).coerceAtLeast(0)

    fun stepCategory(delta: Int): String? {
        if (delta == 0) return null
        val names = categoryNames()
        val nextIdx = activeCategoryIndex() + delta
        if (nextIdx !in names.indices) return null
        val target = names[nextIdx]
        activeCategory = target
        return target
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
    private val recentEmojiStore: com.typeneo.settings.RecentSymbolStore = com.typeneo.settings.RecentSymbolStore(
        maxCount = MAX_RECENT_COUNT,
        prefKey = com.typeneo.settings.RecentSymbolStore.KEY_RECENT_EMOJIS,
    ),
) {
    var activeCategory: String = CATEGORIES.keys.first()
        private set

    fun categoryNames(): List<String> = CATEGORIES.keys.toList()

    fun itemsInActiveCategory(): List<String> {
        if (activeCategory != "最近") return CATEGORIES[activeCategory].orEmpty()
        val persisted = recentEmojiStore.orderedSymbols()
        if (persisted.isEmpty()) return DEFAULT_RECENT
        val merged = LinkedHashSet<String>(MAX_RECENT_COUNT)
        persisted.forEach { if (merged.size < MAX_RECENT_COUNT) merged.add(it) }
        DEFAULT_RECENT.forEach { if (merged.size < MAX_RECENT_COUNT) merged.add(it) }
        return merged.toList()
    }

    fun isKaomojiCategory(): Boolean = activeCategory == "颜文字"

    fun selectCategory(category: String) {
        if (CATEGORIES.containsKey(category)) {
            activeCategory = category
        }
    }

    fun activeCategoryIndex(): Int = categoryNames().indexOf(activeCategory).coerceAtLeast(0)

    fun stepCategory(delta: Int): String? {
        if (delta == 0) return null
        val names = categoryNames()
        val nextIdx = activeCategoryIndex() + delta
        if (nextIdx !in names.indices) return null
        val target = names[nextIdx]
        activeCategory = target
        return target
    }

    fun pressEmoji(emoji: String): WriteOutcome {
        dispatcher.onExternalOrManualEdit(originatingTarget, "emoji_commit")
        recentEmojiStore.recordUse(emoji)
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
            "👀", "👂", "🫶", "🫡", "🫠", "🫣", "💯", "🌹",
        )

        val CATEGORIES: LinkedHashMap<String, List<String>> = linkedMapOf(
            "最近" to DEFAULT_RECENT,
            "笑脸" to listOf(
                "😀", "😃", "😄", "😁", "😆", "😅", "🤣", "😂", "🙂", "🙃", "🫠", "😉", "😊", "😇",
                "🥰", "😍", "🤩", "😘", "😗", "☺️", "😚", "😙", "🥲", "😋", "😛", "😜", "🤪", "😝",
                "🤑", "🤗", "🤭", "🫢", "🫣", "🤫", "🤔", "🫡", "🤐", "🤨", "😐", "😑", "😶", "🫥",
                "😶‍🌫️", "😏", "😒", "🙄", "😬", "😮‍💨", "🤥", "🫨", "😌", "😔", "😪", "🤤", "😴", "😷",
                "🤒", "🤕", "🤢", "🤮", "🤧", "🥵", "🥶", "🥴", "😵", "😵‍💫", "🤯", "🤠", "🥳", "🥸",
                "😎", "🤓", "🧐", "😕", "🫤", "😟", "🙁", "☹️", "😮", "😯", "😲", "😳", "🥺", "🥹",
                "😦", "😧", "😨", "😰", "😥", "😢", "😭", "😱", "😖", "😣", "😞", "😓", "😩", "😫",
                "🥱", "😤", "😡", "😠", "🤬", "😈", "👿", "💀", "☠️", "💩", "🤡", "👹", "👺", "👻",
                "👽", "👾", "🤖", "😺", "😸", "😹", "😻", "😼", "😽", "🙀", "😿", "😾", "🙈", "🙉",
                "🙊",
            ),
            "手势身体" to listOf(
                // 五官与身体部位（含眼睛、耳朵、鼻子、嘴巴、舌头、牙齿、四肢、器官）
                "👀", "👁️", "👂", "🦻", "👃", "👄", "🫦", "👅", "🦷", "🦴", "🧠", "🫀", "🫁", "🩸",
                "💪", "🦾", "🦵", "🦿", "🦶", "👣", "🗣️", "👤", "👥", "🫂",
                // 手势
                "👋", "🤚", "🖐️", "✋", "🖖", "🫱", "🫲", "🫳", "🫴", "🫷", "🫸", "👌", "🤌", "🤏",
                "✌️", "🤞", "🫰", "🤟", "🤘", "🤙", "👈", "👉", "👆", "🖕", "👇", "☝️", "🫵", "👍",
                "👎", "✊", "👊", "🤛", "🤜", "👏", "🙌", "🫶", "👐", "🤲", "🤝", "🙏", "✍️", "💅",
                "🤳",
                // 人物、动作与角色
                "👶", "🧒", "👦", "👧", "🧑", "👨", "👩", "🧓", "👴", "👵", "🙍", "🙎", "🙅", "🙆",
                "💁", "🙋", "🧏", "🙇", "🤦", "🤷", "👮", "🕵️", "💂", "🥷", "👷", "🤴", "👸", "👳",
                "👲", "🧕", "🤵", "👰", "🤰", "👼", "🎅", "🤶", "🦸", "🦹", "🧙", "🧚", "🧛", "🧜",
                "🧝", "🧞", "🧟", "💆", "💇", "🚶", "🧍", "🧎", "🏃", "💃", "🕺", "👯", "🧖", "🧗",
                "🤸", "🧘", "🛌", "🧑‍💻", "🧑‍🎓", "🧑‍⚕️", "🧑‍🍳", "🧑‍🎨", "🧑‍🚀", "🧑‍🚒", "🧑‍🏫", "💑", "💏", "👨‍👩‍👧‍👦",
            ),
            "爱心庆典" to listOf(
                "❤️", "🩷", "🧡", "💛", "💚", "💙", "🩵", "💜", "🤎", "🖤", "🩶", "🤍", "💔", "❤️‍🔥",
                "❤️‍🩹", "❣️", "💕", "💞", "💓", "💗", "💖", "💘", "💝", "💟", "💌", "💋", "✨", "🌟",
                "⭐", "💫", "🔥", "💥", "💯", "💢", "💤", "💦", "💨", "🕳️", "💬", "💭", "🗯️", "🎉",
                "🎊", "🎈", "🎁", "🎀", "🎂", "🎆", "🎇", "🧨", "🧧", "🏮", "🎐", "🎄", "🎃", "🏆",
                "🥇", "🥈", "🥉", "🏅", "🎖️", "👑", "💎", "💍", "💐", "🌹", "🥀", "🌷", "🌸", "🌺",
                "🌻", "🌼", "🪷", "🪻",
            ),
            "动物自然" to listOf(
                "🐶", "🐕", "🦮", "🐩", "🐺", "🦊", "🦝", "🐱", "🐈", "🐈‍⬛", "🦁", "🐯", "🐆", "🐴",
                "🦄", "🦓", "🦌", "🦬", "🐮", "🐂", "🐃", "🐄", "🐷", "🐖", "🐗", "🐏", "🐑", "🐐",
                "🐪", "🐫", "🦙", "🦒", "🐘", "🦏", "🦛", "🐭", "🐁", "🐀", "🐹", "🐰", "🐇", "🐿️",
                "🦫", "🦔", "🦇", "🐻", "🐻‍❄️", "🐨", "🐼", "🦥", "🦦", "🦨", "🦘", "🦡", "🐾", "🦃",
                "🐔", "🐓", "🐣", "🐤", "🐥", "🐦", "🐧", "🕊️", "🦅", "🦆", "🦢", "🦉", "🦩", "🦚",
                "🦜", "🪿", "🐸", "🐊", "🐢", "🦎", "🐍", "🐲", "🐉", "🦕", "🦖", "🐳", "🐋", "🐬",
                "🦭", "🐟", "🐠", "🐡", "🦈", "🐙", "🦑", "🦐", "🦞", "🦀", "🐚", "🪸", "🪼", "🐌",
                "🦋", "🐛", "🐜", "🐝", "🪲", "🐞", "🦗", "🕷️", "🕸️", "🦂", "🦟", "🪰", "🪱", "🌱",
                "🪴", "🌲", "🌳", "🌴", "🌵", "🌾", "🌿", "☘️", "🍀", "🍁", "🍂", "🍃", "🍄", "🌰",
                "🪨", "🪵", "🌍", "🌎", "🌏", "🌕", "🌖", "🌗", "🌘", "🌑", "🌒", "🌓", "🌔", "🌙",
                "🌛", "🌜", "☀️", "🌞", "🪐", "🌠", "🌌", "☁️", "⛅", "⛈️", "🌤️", "🌥️", "🌦️", "🌧️",
                "🌨️", "🌩️", "🌪️", "🌫️", "🌬️", "🌀", "🌈", "☔", "⚡", "❄️", "☃️", "⛄", "☄️", "💧",
                "🌊",
            ),
            "美食饮品" to listOf(
                "🍇", "🍈", "🍉", "🍊", "🍋", "🍌", "🍍", "🥭", "🍎", "🍏", "🍐", "🍑", "🍒", "🍓",
                "🫐", "🥝", "🍅", "🫒", "🥥", "🥑", "🍆", "🥔", "🥕", "🌽", "🌶️", "🫑", "🥒", "🥬",
                "🥦", "🧄", "🧅", "🥜", "🫘", "🌰", "🫚", "🫛", "🍞", "🥐", "🥖", "🫓", "🥨", "🥯",
                "🥞", "🧇", "🧀", "🍖", "🍗", "🥩", "🥓", "🍔", "🍟", "🍕", "🌭", "🥪", "🌮", "🌯",
                "🫔", "🥙", "🧆", "🥚", "🍳", "🥘", "🍲", "🫕", "🥣", "🥗", "🍿", "🧈", "🧂", "🥫",
                "🍱", "🍘", "🍙", "🍚", "🍛", "🍜", "🍝", "🍠", "🍢", "🍣", "🍤", "🍥", "🥮", "🍡",
                "🥟", "🥠", "🥡", "🦪", "🍦", "🍧", "🍨", "🍩", "🍪", "🧁", "🥧", "🍰", "🍫", "🍬",
                "🍭", "🍮", "🍯", "🍼", "🥛", "☕", "🫖", "🍵", "🍶", "🍾", "🍷", "🍸", "🍹", "🍺",
                "🍻", "🥂", "🥃", "🥤", "🧋", "🧃", "🧉", "🧊", "🥢", "🍽️", "🍴", "🥄", "🔪", "🫙",
            ),
            "出行活动" to listOf(
                "🚗", "🚕", "🚙", "🚌", "🚎", "🏎️", "🚓", "🚑", "🚒", "🚐", "🛻", "🚚", "🚛", "🚜",
                "🏍️", "🛵", "🚲", "🛴", "🚂", "🚄", "🚅", "🚆", "🚇", "🚊", "✈️", "🛫", "🛬", "🚁",
                "🚀", "🛸", "🛰️", "⛵", "🚤", "🛳️", "⛴️", "🚢", "⚓", "⛽", "🚦", "🚥", "🚧", "🏠",
                "🏡", "🏢", "🏣", "🏥", "🏦", "🏨", "🏪", "🏫", "🏛️", "🏰", "🏯", "🗼", "🗽", "⛪",
                "⛩️", "⛲", "⛺", "🏕️", "🏖️", "🏜️", "🏝️", "🏞️", "🏟️", "🎡", "🎢", "🎠", "🎪", "🌅",
                "🌄", "🌆", "🌇", "🌃", "🌉", "⚽", "🏀", "🏈", "⚾", "🥎", "🎾", "🏐", "🏉", "🥏",
                "🎱", "🏓", "🏸", "🏒", "🏑", "🏏", "🥅", "⛳", "🏹", "🎣", "🥊", "🥋", "🛹", "🛼",
                "🛷", "⛸️", "🥌", "🎿", "⛷️", "🏂", "🏋️", "🚴", "🏊", "🏄", "🎮", "🕹️", "🎲", "♟️",
                "🎯", "🎳", "🧩", "🧸", "🎨", "🎭", "🎬", "🎤", "🎧", "🎼", "🎹", "🥁", "🎸", "🎺",
                "🎻", "🎰", "🃏", "🀄",
            ),
            "物品办公" to listOf(
                "👓", "🕶️", "🥽", "👔", "👕", "👖", "🧣", "🧤", "🧥", "🧦", "👗", "👘", "👙", "👚",
                "👛", "👜", "👝", "🛍️", "🎒", "👟", "👞", "🥾", "👠", "👡", "👢", "👒", "🎩", "🎓",
                "🧢", "⛑️", "💄", "💼", "🌂", "☂️", "💻", "🖥️", "🖨️", "⌨️", "🖱️", "📱", "📲", "☎️",
                "📞", "📟", "📠", "📺", "📻", "📷", "📸", "📹", "🎥", "📽️", "🎙️", "🧭", "⏱️", "⏰",
                "⌚", "⌛", "⏳", "📡", "🔋", "🔌", "💡", "🔦", "🕯️", "💸", "💵", "💴", "💶", "💷",
                "🪙", "💳", "💰", "⚖️", "🔧", "🔨", "🛠️", "⛏️", "🪛", "🔩", "⚙️", "🧲", "🔗", "📎",
                "🖇️", "📏", "📐", "✂️", "📌", "📍", "🗑️", "🔒", "🔓", "🔑", "🗝️", "📝", "✏️", "✒️",
                "🖋️", "📚", "📖", "📒", "📕", "📗", "📘", "📙", "📰", "📄", "📃", "📑", "📊", "📈",
                "📉", "📆", "📅", "🗓️", "📁", "📂", "🗂️", "✉️", "📧", "📨", "📩", "📤", "📥", "📦",
                "📫", "📮", "🛏️", "🛋️", "🪑", "🚪", "🪞", "🪟", "🚿", "🛁", "🧼", "🪥", "🧹", "🧺",
                "🧻", "🛒", "💊", "🩹", "🩺", "💉", "🧬", "🔬", "🔭", "🧪", "🧯",
            ),
            "符号旗帜" to listOf(
                "✅", "☑️", "✔️", "❌", "❎", "⭕", "❓", "❔", "❗", "❕", "‼️", "⁉️", "⚠️", "🚫",
                "⛔", "🔞", "🔕", "🔇", "🔈", "🔉", "🔊", "📢", "📣", "🔔", "🎵", "🎶", "⬆️", "↗️",
                "➡️", "↘️", "⬇️", "↙️", "⬅️", "↖️", "↕️", "↔️", "↩️", "↪️", "⤴️", "⤵️", "🔄", "🔁",
                "🔂", "▶️", "⏩", "⏭️", "⏯️", "◀️", "⏪", "⏮️", "⏸️", "⏹️", "⏺️", "➕", "➖", "✖️",
                "➗", "♾️", "💲", "™️", "©️", "®️", "🔴", "🟠", "🟡", "🟢", "🔵", "🟣", "🟤", "⚫",
                "⚪", "🟥", "🟧", "🟨", "🟩", "🟦", "🟪", "⬛", "⬜", "🔶", "🔷", "🔸", "🔹", "🔺",
                "🔻", "🔘", "🕐", "🕒", "🕕", "🕘", "🕛", "🚩", "🏁", "🏳️", "🏴", "🇨🇳", "🇭🇰", "🇲🇴",
                "🇺🇸", "🇯🇵", "🇰🇷", "🇬🇧", "🇫🇷", "🇩🇪", "🇪🇺",
            ),
            "颜文字" to listOf(
                "(⌒▽⌒)", "(￣▽￣)", "(´▽｀)", "(*^▽^*)", "(oﾟvﾟ)ノ", "(๑•̀ㅂ•́)و✧",
                "(ง •̀_•́)ง", "ヾ(≧▽≦*)o", "(≧∇≦)ﾉ", "(*^ω^*)", "(づ｡◕‿‿◕｡)づ", "(*/ω＼*)",
                "(✿◡‿◡)", "(｡･ω･｡)ﾉ♡", "(・∀・)", "(￣ω￣;)", "(・_・;)", "(°ー°〃)",
                "(⊙_⊙;)", "(ﾟДﾟ)ﾉ", "(╯°□°）╯︵ ┻━┻", "┬─┬ノ( º _ ºノ)", "(╥﹏╥)", "(T_T)",
                "(QAQ)", "(つд⊂)", "(ಥ_ಥ)", "(-_-;)", "(¬_¬)", "(눈_눈)",
                "(￣_,￣ )", "¯\\_(ツ)_/¯", "(´-ω-`)", "(～￣▽￣)～", "(=^･ω･^=)", "ʕ•ᴥ•ʔ",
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

data class ClipboardUndoEntry(
    val summary: String,
    val bucket: ClipboardBucket,
    val records: List<ClipboardRecord> = emptyList(),
    val phrases: List<String> = emptyList(),
    val createdAtMs: Long = 0L,
)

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
    private val clockMs: () -> Long = { System.currentTimeMillis() },
) {
    companion object {
        const val UNDO_WINDOW_MS: Long = 5_000L
    }

    var activeBucket: ClipboardBucket = ClipboardBucket.RECENT
        private set

    private var pendingUndo: ClipboardUndoEntry? = null

    val usesUnifiedPhraseStore: Boolean
        get() = phraseStore != null

    fun pendingUndoEntry(): ClipboardUndoEntry? {
        val current = pendingUndo ?: return null
        if (clockMs() - current.createdAtMs > UNDO_WINDOW_MS) {
            pendingUndo = null
            return null
        }
        return current
    }

    fun remainingUndoMs(): Long {
        val current = pendingUndoEntry() ?: return 0L
        return (UNDO_WINDOW_MS - (clockMs() - current.createdAtMs)).coerceAtLeast(0L)
    }

    fun hasPendingUndo(): Boolean = pendingUndoEntry() != null

    fun dismissPendingUndo() {
        pendingUndo = null
    }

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
        val ps = phraseStore ?: return
        val existed = ps.listPhrases().contains(text)
        ps.deletePhrase(text)
        if (existed) {
            pendingUndo = ClipboardUndoEntry(
                summary = "已删除 1 条常用短语",
                bucket = ClipboardBucket.FREQUENT,
                phrases = listOf(text),
                createdAtMs = clockMs(),
            )
        }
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
        val target = clipboardStore.listByBucket(activeBucket, 200).firstOrNull { it.id == recordId }
            ?: ClipboardBucket.entries.firstNotNullOfOrNull { bucket ->
                if (bucket == activeBucket) null else clipboardStore.listByBucket(bucket, 200).firstOrNull { it.id == recordId }
            }
        clipboardStore.delete(recordId)
        if (target != null) {
            pendingUndo = ClipboardUndoEntry(
                summary = "已删除 1 条记录",
                bucket = target.bucket,
                records = listOf(target),
                createdAtMs = clockMs(),
            )
        }
    }

    fun clearActiveBucket() {
        if (activeBucket == ClipboardBucket.FREQUENT && phraseStore != null) {
            val snapshot = phraseStore.listPhrases()
            snapshot.forEach { phraseStore.deletePhrase(it) }
            if (snapshot.isNotEmpty()) {
                pendingUndo = ClipboardUndoEntry(
                    summary = "已清空 ${snapshot.size} 条常用短语",
                    bucket = ClipboardBucket.FREQUENT,
                    phrases = snapshot,
                    createdAtMs = clockMs(),
                )
            }
        } else {
            val snapshot = clipboardStore.listByBucket(activeBucket, 200)
            clipboardStore.clearBucket(activeBucket)
            if (snapshot.isNotEmpty()) {
                pendingUndo = ClipboardUndoEntry(
                    summary = "已清空 ${snapshot.size} 条记录",
                    bucket = activeBucket,
                    records = snapshot,
                    createdAtMs = clockMs(),
                )
            }
        }
    }

    fun undoLastDelete(): Boolean {
        val entry = pendingUndoEntry() ?: return false
        pendingUndo = null
        if (entry.phrases.isNotEmpty() && phraseStore != null) {
            entry.phrases.asReversed().forEach { phraseStore.addPhrase(it) }
        }
        if (entry.records.isNotEmpty()) {
            val restorePolicy = dispatcher.currentPolicy().copy(allowClipHistoryWrite = true)
            for (rec in entry.records.sortedBy { it.createdAtMs }) {
                clipboardStore.restoreRecord(rec, restorePolicy)
            }
        }
        subPanelHost.showToast("已撤销删除")
        return true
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

    fun rippleColorForBg(bgColor: Int): Int {
        val alpha = (bgColor ushr 24) and 0xFF
        if (alpha < 64) return 0x268899AA
        val r = (bgColor ushr 16) and 0xFF
        val g = (bgColor ushr 8) and 0xFF
        val b = bgColor and 0xFF
        val luma = (299 * r + 587 * g + 114 * b) / 1000
        return if (luma < 140) 0x36FFFFFF else 0x20000000
    }

    fun pressableRoundedBg(
        color: Int,
        radiusDp: Float,
        density: Float,
        strokeColor: Int? = null,
        strokeWidthDp: Float = 0f,
        rippleColor: Int = rippleColorForBg(color),
    ): Drawable {
        val base = roundedBg(color, radiusDp, density, strokeColor, strokeWidthDp)
        val mask = roundedBg(Color.WHITE, radiusDp, density)
        return RippleDrawable(ColorStateList.valueOf(rippleColor), base, mask)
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
        background = pressableRoundedBg(bgColor, radiusDp, density, strokeColor, strokeWidthDp)
        setPadding(dp(padHDp, density), dp(padVDp, density), dp(padHDp, density), dp(padVDp, density))
        setOnClickListener { onClick() }
    }

    fun dp(value: Int, density: Float): Int = (value * density + 0.5f).toInt()
}

class Numpad123PanelView(
    context: Context,
    private val controller: Numpad123Controller,
    private var tokens: ThemeTokens,
) : LinearLayout(context) {

    private data class KeyEntry(val btn: Button, val isFn: Boolean, val isAccent: Boolean)
    private val keyEntries = ArrayList<KeyEntry>(20)

    init {
        val d = resources.displayMetrics.density
        orientation = HORIZONTAL
        background = PanelTheme.panelBackground(tokens)
        val pad = PanelTheme.dp(6, d)
        setPadding(pad, PanelTheme.dp(5, d), pad, PanelTheme.dp(4, d))

        val leftCol = LinearLayout(context).apply {
            orientation = VERTICAL
            layoutParams = LayoutParams(PanelTheme.dp(48, d), LayoutParams.MATCH_PARENT).apply {
                marginEnd = PanelTheme.dp(6, d)
            }
        }
        Numpad123Controller.LEFT_OPS.forEach { op ->
            leftCol.addView(makeKey(op, isFn = true, d) { controller.pressKey(op) }.apply {
                layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, 0, 1f).apply {
                    bottomMargin = PanelTheme.dp(5, d)
                }
            })
        }
        addView(leftCol)

        val midGrid = GridLayout(context).apply {
            columnCount = 3
            rowCount = 4
            layoutParams = LayoutParams(0, LayoutParams.MATCH_PARENT, 1f).apply {
                marginEnd = PanelTheme.dp(6, d)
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
                setMargins(PanelTheme.dp(2, d), PanelTheme.dp(2, d), PanelTheme.dp(2, d), PanelTheme.dp(3, d))
            }
            midGrid.addView(btn, lp)
        }
        addView(midGrid)

        val rightCol = LinearLayout(context).apply {
            orientation = VERTICAL
            layoutParams = LayoutParams(PanelTheme.dp(58, d), LayoutParams.MATCH_PARENT)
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
                    bottomMargin = PanelTheme.dp(5, d)
                }
            })
        }
        addView(rightCol)
    }

    fun updateTokens(newTokens: ThemeTokens) {
        tokens = newTokens
        val d = resources.displayMetrics.density
        background = PanelTheme.panelBackground(tokens)
        keyEntries.forEach { entry ->
            entry.btn.setTextColor(if (entry.isAccent) PanelTheme.onAccent(tokens) else PanelTheme.text(tokens))
            entry.btn.textSize = if (entry.isFn) 13.5f else 18f * tokens.keyFontScale
            entry.btn.background = PanelTheme.pressableRoundedBg(
                color = when {
                    entry.isAccent -> PanelTheme.accent(tokens)
                    entry.isFn -> PanelTheme.fnSurface(tokens)
                    else -> PanelTheme.surface(tokens)
                },
                radiusDp = 10f,
                density = d,
                strokeColor = if (entry.isAccent) null else PanelTheme.border(tokens),
                strokeWidthDp = 0.5f,
            )
        }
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
            radiusDp = 10f,
            density = d,
            textSizeSp = if (isFn) 13.5f else 18f * tokens.keyFontScale,
            strokeColor = if (isAccent) null else PanelTheme.border(tokens),
            strokeWidthDp = 0.5f,
            onClick = onClick,
        ).apply {
            fontFeatureSettings = "tnum"
            if (!isFn) {
                setTypeface(typeface, android.graphics.Typeface.BOLD)
            }
            keyEntries.add(KeyEntry(this, isFn = isFn, isAccent = isAccent))
        }
}

class SymbolsPanelView(
    context: Context,
    private val controller: SymbolsPanelController,
    private var tokens: ThemeTokens,
) : LinearLayout(context) {

    private val leftRail = LinearLayout(context)
    private val railList = LinearLayout(context).apply { orientation = VERTICAL }
    private val lockBtn = Button(context)
    private val grid = GridLayout(context).apply { columnCount = 6 }

    init {
        val d = resources.displayMetrics.density
        orientation = HORIZONTAL
        background = PanelTheme.panelBackground(tokens)
        val outerPad = PanelTheme.dp(6, d)
        setPadding(outerPad, PanelTheme.dp(5, d), outerPad, PanelTheme.dp(5, d))

        // Left floating concentric category rail (60dp, 12dp outer -> 8dp inner pills)
        leftRail.apply {
            orientation = VERTICAL
            background = PanelTheme.roundedBg(
                PanelTheme.railBg(tokens),
                12f,
                d,
                strokeColor = PanelTheme.border(tokens),
                strokeWidthDp = 0.5f,
            )
            val rp = PanelTheme.dp(4, d)
            setPadding(rp, rp, rp, rp)
            layoutParams = LayoutParams(PanelTheme.dp(60, d), LayoutParams.MATCH_PARENT).apply {
                marginEnd = PanelTheme.dp(6, d)
            }
        }
        val railScroll = ScrollView(context).apply {
            isVerticalScrollBarEnabled = false
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, 0, 1f)
            addView(railList)
        }
        lockBtn.apply {
            PanelTheme.applyFlatStyle(this)
            textSize = 11.5f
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

        // Right 6-column symbol grid
        val gridScroll = ScrollView(context).apply {
            isVerticalScrollBarEnabled = false
            layoutParams = LayoutParams(0, LayoutParams.MATCH_PARENT, 1f)
            addView(grid)
        }
        addView(gridScroll)
        render()
    }

    fun updateTokens(newTokens: ThemeTokens) {
        tokens = newTokens
        val d = resources.displayMetrics.density
        background = PanelTheme.panelBackground(tokens)
        leftRail.background = PanelTheme.roundedBg(
            PanelTheme.railBg(tokens),
            12f,
            d,
            strokeColor = PanelTheme.border(tokens),
            strokeWidthDp = 0.5f,
        )
        render()
    }

    fun render() {
        val d = resources.displayMetrics.density
        railList.removeAllViews()
        controller.categoryNames().forEach { cat ->
            val active = cat == controller.activeCategory
            railList.addView(PanelTheme.flatButton(
                context = context,
                label = cat,
                textColor = if (active) PanelTheme.accent(tokens) else PanelTheme.sub(tokens),
                bgColor = if (active) PanelTheme.surface(tokens) else 0x00000000,
                radiusDp = 8f,
                density = d,
                textSizeSp = 12f,
                strokeColor = if (active) PanelTheme.border(tokens) else null,
                strokeWidthDp = 0.5f,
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

        lockBtn.text = if (controller.continuousLock) "已锁定" else "连续"
        PanelTheme.applyFlatStyle(lockBtn)
        lockBtn.setPadding(PanelTheme.dp(2, d), PanelTheme.dp(2, d), PanelTheme.dp(2, d), PanelTheme.dp(2, d))
        lockBtn.setTypeface(
            null,
            if (controller.continuousLock) android.graphics.Typeface.BOLD else android.graphics.Typeface.NORMAL,
        )
        lockBtn.setTextColor(if (controller.continuousLock) PanelTheme.onAccent(tokens) else PanelTheme.sub(tokens))
        lockBtn.background = PanelTheme.pressableRoundedBg(
            if (controller.continuousLock) PanelTheme.accent(tokens) else PanelTheme.surface(tokens),
            8f,
            d,
            strokeColor = if (controller.continuousLock) null else PanelTheme.border(tokens),
            strokeWidthDp = 0.5f,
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
                radiusDp = 10f,
                density = d,
                textSizeSp = if (sym.length >= 2) 12.5f else 16f,
                strokeColor = PanelTheme.border(tokens),
                strokeWidthDp = 0.5f,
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
                setMargins(PanelTheme.dp(2, d), PanelTheme.dp(2, d), PanelTheme.dp(2, d), PanelTheme.dp(3, d))
            }
            grid.addView(cell, lp)
        }
    }
}

/**
 * Pure gesture math for horizontal emoji-category swiping (JVM unit-testable).
 */
internal object EmojiSwipeMath {
    private const val FOLLOW_GAIN = 0.85f
    private const val EDGE_RUBBER_GAIN = 0.22f
    private const val MIN_DISTANCE_DP = 36f
    private const val DISTANCE_RATIO = 0.16f
    private const val FLING_VELOCITY_DP_PER_SEC = 520f
    private const val FLING_MIN_DRAG_DP = 12f

    fun computeDragTranslation(dxPx: Float, canMoveInDirection: Boolean): Float =
        if (canMoveInDirection) dxPx * FOLLOW_GAIN else dxPx * EDGE_RUBBER_GAIN

    fun computeDragAlpha(dxPx: Float, deckWidthPx: Float, canMoveInDirection: Boolean): Float {
        if (!canMoveInDirection || deckWidthPx <= 0f) return 1f
        return (1f - (abs(dxPx) / deckWidthPx) * 0.35f).coerceIn(0.65f, 1f)
    }

    fun resolveSwipeStep(
        dxPx: Float,
        velocityXPxPerSec: Float,
        deckWidthPx: Float,
        density: Float,
    ): Int {
        val distThreshold = (deckWidthPx * DISTANCE_RATIO).coerceAtLeast(MIN_DISTANCE_DP * density)
        val flingThreshold = FLING_VELOCITY_DP_PER_SEC * density
        val minFlingDrag = FLING_MIN_DRAG_DP * density
        return when {
            dxPx <= -distThreshold || (dxPx <= -minFlingDrag && velocityXPxPerSec <= -flingThreshold) -> +1
            dxPx >= distThreshold || (dxPx >= minFlingDrag && velocityXPxPerSec >= flingThreshold) -> -1
            else -> 0
        }
    }
}

class EmojiPanelView(
    context: Context,
    private val controller: EmojiPanelController,
    private var tokens: ThemeTokens,
) : LinearLayout(context) {

    private val gridScroll = ScrollView(context)
    private val grid = GridLayout(context)
    private val scrollTabs = HorizontalScrollView(context)
    private val tabsRow = LinearLayout(context).apply { orientation = HORIZONTAL }
    private val tabButtons = LinkedHashMap<String, Button>()
    private val swipeDeck: SwipeableEmojiDeck
    private val bsBtn: Button

    init {
        val d = resources.displayMetrics.density
        orientation = VERTICAL
        background = PanelTheme.panelBackground(tokens)
        val pad = PanelTheme.dp(6, d)
        setPadding(pad, PanelTheme.dp(4, d), pad, PanelTheme.dp(5, d))

        gridScroll.apply {
            isVerticalScrollBarEnabled = false
            layoutParams = FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.MATCH_PARENT,
            )
            addView(grid)
        }
        swipeDeck = SwipeableEmojiDeck(context).apply {
            clipChildren = true
            clipToPadding = true
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, 0, 1f)
            addView(gridScroll)
        }
        addView(swipeDeck)

        val footer = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                topMargin = PanelTheme.dp(5, d)
            }
        }
        scrollTabs.apply {
            isHorizontalScrollBarEnabled = false
            layoutParams = LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f).apply {
                marginEnd = PanelTheme.dp(6, d)
            }
            addView(tabsRow)
        }
        bsBtn = PanelTheme.flatButton(
            context = context,
            label = "⌫",
            textColor = PanelTheme.text(tokens),
            bgColor = PanelTheme.fnSurface(tokens),
            radiusDp = 10f,
            density = d,
            textSizeSp = 15f,
            strokeColor = PanelTheme.border(tokens),
            strokeWidthDp = 0.5f,
            padHDp = 14,
        ) { controller.pressBackspace() }.apply {
            layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, PanelTheme.dp(34, d))
        }
        footer.addView(scrollTabs)
        footer.addView(bsBtn)
        addView(footer)

        buildPersistentTabs(d)
        renderGrid()
        syncTabsVisual(scrollToActive = false)
    }

    override fun onDetachedFromWindow() {
        gridScroll.animate().cancel()
        swipeDeck.cleanup()
        super.onDetachedFromWindow()
    }

    private fun buildPersistentTabs(d: Float) {
        tabsRow.removeAllViews()
        tabButtons.clear()
        controller.categoryNames().forEach { cat ->
            val btn = PanelTheme.flatButton(
                context = context,
                label = cat,
                textColor = PanelTheme.sub(tokens),
                bgColor = 0x00000000,
                radiusDp = 10f,
                density = d,
                textSizeSp = 12f,
                padHDp = 11,
                padVDp = 4,
            ) {
                val oldIdx = controller.activeCategoryIndex()
                val newIdx = controller.categoryNames().indexOf(cat)
                if (newIdx >= 0 && newIdx != oldIdx) {
                    val dir = if (newIdx > oldIdx) +1 else -1
                    switchToCategory(cat, direction = dir, withHaptic = false)
                }
            }.apply {
                layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, PanelTheme.dp(34, d)).apply {
                    marginEnd = PanelTheme.dp(4, d)
                }
            }
            tabButtons[cat] = btn
            tabsRow.addView(btn)
        }
    }

    private fun switchToCategory(targetCategory: String, direction: Int, withHaptic: Boolean) {
        controller.selectCategory(targetCategory)
        if (withHaptic) {
            runCatching { performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK) }
        }
        gridScroll.animate().cancel()
        gridScroll.scrollTo(0, 0)
        renderGrid()
        syncTabsVisual(scrollToActive = true)

        val deckW = swipeDeck.width.toFloat().takeIf { it > 0f } ?: (resources.displayMetrics.widthPixels * 0.9f)
        gridScroll.translationX = direction * (deckW * 0.24f)
        gridScroll.alpha = 0.25f
        gridScroll.animate()
            .translationX(0f)
            .alpha(1f)
            .setDuration(180L)
            .setInterpolator(TactileSpring.interpolator)
            .start()
    }

    private fun syncTabsVisual(scrollToActive: Boolean) {
        val d = resources.displayMetrics.density
        val activeCat = controller.activeCategory
        tabButtons.forEach { (cat, btn) ->
            val active = cat == activeCat
            btn.setTextColor(if (active) PanelTheme.accent(tokens) else PanelTheme.sub(tokens))
            btn.background = PanelTheme.pressableRoundedBg(
                color = if (active) PanelTheme.accentSoft(tokens) else 0x00000000,
                radiusDp = 10f,
                density = d,
            )
            btn.setTypeface(null, if (active) android.graphics.Typeface.BOLD else android.graphics.Typeface.NORMAL)
        }
        if (scrollToActive) {
            val activeBtn = tabButtons[activeCat] ?: return
            scrollTabs.post {
                val targetX = (activeBtn.left + activeBtn.width / 2 - scrollTabs.width / 2).coerceAtLeast(0)
                scrollTabs.smoothScrollTo(targetX, 0)
            }
        }
    }

    fun updateTokens(newTokens: ThemeTokens) {
        tokens = newTokens
        val d = resources.displayMetrics.density
        background = PanelTheme.panelBackground(tokens)
        bsBtn.setTextColor(PanelTheme.text(tokens))
        bsBtn.background = PanelTheme.pressableRoundedBg(
            color = PanelTheme.fnSurface(tokens),
            radiusDp = 10f,
            density = d,
            strokeColor = PanelTheme.border(tokens),
            strokeWidthDp = 0.5f,
        )
        renderGrid()
        syncTabsVisual(scrollToActive = false)
    }

    fun render() {
        renderGrid()
        syncTabsVisual(scrollToActive = false)
    }

    private fun renderGrid() {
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
                bgColor = if (isKaomoji) PanelTheme.surface(tokens) else 0x00000000,
                radiusDp = 10f,
                density = d,
                textSizeSp = if (isKaomoji) 12.5f else 21f,
                strokeColor = if (isKaomoji) PanelTheme.border(tokens) else null,
                strokeWidthDp = if (isKaomoji) 0.5f else 0f,
            ) { controller.pressEmoji(item) }
            val lp = GridLayout.LayoutParams(
                GridLayout.spec(idx / cols),
                GridLayout.spec(idx % cols, 1f),
            ).apply {
                width = 0
                height = PanelTheme.dp(if (isKaomoji) 40 else 42, d)
                if (isKaomoji) {
                    setMargins(PanelTheme.dp(2, d), PanelTheme.dp(2, d), PanelTheme.dp(2, d), PanelTheme.dp(3, d))
                }
            }
            grid.addView(cell, lp)
        }
    }

    private inner class SwipeableEmojiDeck(ctx: Context) : FrameLayout(ctx) {
        private val touchSlop = ViewConfiguration.get(ctx).scaledTouchSlop.toFloat()
        private var downX = 0f
        private var downY = 0f
        private var isDraggingHorizontally = false
        private var velocityTracker: VelocityTracker? = null

        fun cleanup() {
            velocityTracker?.recycle()
            velocityTracker = null
            isDraggingHorizontally = false
        }

        override fun onInterceptTouchEvent(ev: MotionEvent): Boolean {
            when (ev.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    gridScroll.animate().cancel()
                    downX = ev.x
                    downY = ev.y
                    isDraggingHorizontally = false
                    velocityTracker?.recycle()
                    velocityTracker = VelocityTracker.obtain().also { it.addMovement(ev) }
                }

                MotionEvent.ACTION_MOVE -> {
                    velocityTracker?.addMovement(ev)
                    val dx = ev.x - downX
                    val dy = ev.y - downY
                    if (abs(dx) > touchSlop && abs(dx) > abs(dy) * 1.15f) {
                        isDraggingHorizontally = true
                        parent?.requestDisallowInterceptTouchEvent(true)
                        return true
                    }
                }

                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    cleanup()
                }
            }
            return super.onInterceptTouchEvent(ev)
        }

        override fun onTouchEvent(ev: MotionEvent): Boolean {
            when (ev.actionMasked) {
                MotionEvent.ACTION_MOVE -> {
                    velocityTracker?.addMovement(ev)
                    val dx = ev.x - downX
                    val idx = controller.activeCategoryIndex()
                    val count = controller.categoryNames().size
                    val canMove = (dx < 0f && idx < count - 1) || (dx > 0f && idx > 0)
                    gridScroll.translationX = EmojiSwipeMath.computeDragTranslation(dx, canMove)
                    gridScroll.alpha = EmojiSwipeMath.computeDragAlpha(dx, width.toFloat(), canMove)
                    return true
                }

                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    val dx = ev.x - downX
                    val vx = velocityTracker?.let { vt ->
                        vt.addMovement(ev)
                        vt.computeCurrentVelocity(1000)
                        vt.xVelocity
                    } ?: 0f
                    cleanup()
                    parent?.requestDisallowInterceptTouchEvent(false)

                    val d = resources.displayMetrics.density
                    val step = if (ev.actionMasked == MotionEvent.ACTION_UP) {
                        EmojiSwipeMath.resolveSwipeStep(dx, vx, width.toFloat(), d)
                    } else {
                        0
                    }
                    val names = controller.categoryNames()
                    val targetIdx = controller.activeCategoryIndex() + step
                    if (step != 0 && targetIdx in names.indices) {
                        switchToCategory(names[targetIdx], direction = step, withHaptic = true)
                    } else {
                        gridScroll.animate()
                            .translationX(0f)
                            .alpha(1f)
                            .setDuration(160L)
                            .setInterpolator(TactileSpring.interpolator)
                            .start()
                    }
                    return true
                }
            }
            return isDraggingHorizontally || super.onTouchEvent(ev)
        }
    }
}

class CursorPanelView(
    context: Context,
    private val controller: CursorPanelController,
    private var tokens: ThemeTokens,
) : LinearLayout(context) {

    private val dpadFrame = FrameLayout(context)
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
        setPadding(pad, PanelTheme.dp(6, d), pad, PanelTheme.dp(6, d))

        dpadFrame.apply {
            background = PanelTheme.roundedBg(
                PanelTheme.railBg(tokens),
                16f,
                d,
                strokeColor = PanelTheme.border(tokens),
                strokeWidthDp = 0.5f,
            )
            val innerPad = PanelTheme.dp(5, d)
            setPadding(innerPad, innerPad, innerPad, innerPad)
            layoutParams = LayoutParams(0, LayoutParams.MATCH_PARENT, 1.18f).apply {
                marginEnd = PanelTheme.dp(8, d)
            }
            addView(dpad, FrameLayout.LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.MATCH_PARENT))
        }
        ops.layoutParams = LayoutParams(0, LayoutParams.MATCH_PARENT, 1f)
        addView(dpadFrame)
        addView(ops)
        render()
    }

    fun updateTokens(newTokens: ThemeTokens) {
        tokens = newTokens
        val d = resources.displayMetrics.density
        background = PanelTheme.panelBackground(tokens)
        dpadFrame.background = PanelTheme.roundedBg(
            PanelTheme.railBg(tokens),
            16f,
            d,
            strokeColor = PanelTheme.border(tokens),
            strokeWidthDp = 0.5f,
        )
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
                makeBtn(
                    state = byAction.getValue(act),
                    d = d,
                    radiusDp = 10f,
                    isCenterToggle = act == CursorEditAction.SELECT_TOGGLE,
                )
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
            ops.addView(makeBtn(state, d, radiusDp = 12f), lp)
        }
    }

    private fun makeBtn(
        state: CursorButtonState,
        d: Float,
        radiusDp: Float = 12f,
        isCenterToggle: Boolean = false,
    ): Button =
        PanelTheme.flatButton(
            context = context,
            label = state.label,
            textColor = when {
                state.active -> PanelTheme.onAccent(tokens)
                isCenterToggle -> PanelTheme.accent(tokens)
                else -> PanelTheme.text(tokens)
            },
            bgColor = when {
                state.active -> PanelTheme.accent(tokens)
                isCenterToggle -> PanelTheme.accentSoft(tokens)
                else -> PanelTheme.surface(tokens)
            },
            radiusDp = radiusDp,
            density = d,
            textSizeSp = 13f,
            strokeColor = if (state.active || isCenterToggle) null else PanelTheme.border(tokens),
            strokeWidthDp = 0.5f,
        ) {
            controller.perform(state.action)
            render()
        }.apply {
            if (state.active || isCenterToggle) {
                setTypeface(typeface, android.graphics.Typeface.BOLD)
            }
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
    private val embedHeaderInTopBar: Boolean = false,
) : LinearLayout(context) {

    private val headerRow = LinearLayout(context)
    private val tabsHost = FrameLayout(context)
    private var bucketSegmentControl: SpringSegmentedControl? = null
    private val clearBtn = Button(context)
    private var clearBtnWrapper: FrameLayout? = null
    private var syncBtn: Button? = null
    private val undoBar = LinearLayout(context).apply {
        orientation = HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        visibility = View.GONE
    }
    private val undoLabel = TextView(context)
    private lateinit var undoActionBtn: Button
    private val listContainer = LinearLayout(context).apply { orientation = VERTICAL }
    private var openSwipeCard: View? = null
    private var confirmClearPending: Boolean = false
    private val clearConfirmResetRunnable = Runnable {
        if (confirmClearPending) {
            confirmClearPending = false
            applyClearButtonStyle()
        }
    }
    private val undoAutoHideRunnable = Runnable {
        controller.dismissPendingUndo()
        updateUndoBar()
    }
    private val snapBackInterpolator = DecelerateInterpolator(2.2f)

    override fun onDetachedFromWindow() {
        removeCallbacks(clearConfirmResetRunnable)
        removeCallbacks(undoAutoHideRunnable)
        confirmClearPending = false
        super.onDetachedFromWindow()
    }

    private fun wrapTouchTarget(
        child: View,
        visualHeightDp: Int,
        minHitHeightDp: Int = 40,
        d: Float,
        marginEndDp: Int = 0,
    ): FrameLayout = FrameLayout(context).apply {
        layoutParams = LayoutParams(
            LayoutParams.WRAP_CONTENT,
            PanelTheme.dp(minHitHeightDp, d),
        ).apply {
            if (marginEndDp > 0) marginEnd = PanelTheme.dp(marginEndDp, d)
        }
        isClickable = true
        isFocusable = true
        setOnClickListener { child.performClick() }
        addView(
            child,
            FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.WRAP_CONTENT,
                PanelTheme.dp(visualHeightDp, d),
                Gravity.CENTER_VERTICAL,
            ),
        )
    }

    private fun buildBucketSegment(d: Float) {
        tabsHost.removeAllViews()
        val seg = SpringSegmentedControl(
            context = context,
            options = listOf(
                ClipboardBucket.RECENT.name to "最近",
                ClipboardBucket.PINNED.name to "置顶",
                ClipboardBucket.FREQUENT.name to "常用",
            ),
            initialSelectedKey = controller.activeBucket.name,
            trackBgColor = PanelTheme.railBg(tokens),
            thumbBgColor = PanelTheme.surface(tokens),
            activeTextColor = PanelTheme.accent(tokens),
            inactiveTextColor = PanelTheme.sub(tokens),
            thumbStrokeColor = PanelTheme.border(tokens),
            compact = true,
            onSelected = { key ->
                val nextBucket = runCatching { ClipboardBucket.valueOf(key) }.getOrNull() ?: return@SpringSegmentedControl
                resetClearConfirm()
                controller.selectBucket(nextBucket)
                renderListAndActions()
            },
        ).apply {
            layoutParams = FrameLayout.LayoutParams(
                PanelTheme.dp(if (embedHeaderInTopBar) 156 else 166, d),
                FrameLayout.LayoutParams.WRAP_CONTENT,
                Gravity.CENTER_VERTICAL or Gravity.START,
            )
        }
        bucketSegmentControl = seg
        tabsHost.addView(seg)
    }

    /**
     * Returns the live segmented-control + sync/clear action bar so the IME TopBar
     * (candidate strip slot) can host it directly, reclaiming ~48dp for clipboard cards.
     */
    fun buildTopBarHeaderStrip(): View {
        (headerRow.parent as? ViewGroup)?.removeView(headerRow)
        return headerRow
    }

    private fun hasClearableItems(): Boolean =
        if (controller.activeBucket == ClipboardBucket.FREQUENT && controller.usesUnifiedPhraseStore) {
            controller.listFrequentPhrases().isNotEmpty()
        } else {
            controller.listActiveRecords().isNotEmpty()
        }

    private fun applyClearButtonStyle() {
        val d = resources.displayMetrics.density
        val hasItems = hasClearableItems()
        clearBtn.isEnabled = hasItems || confirmClearPending
        clearBtn.alpha = if (hasItems || confirmClearPending) 1f else 0.38f
        if (confirmClearPending) {
            clearBtn.text = "确认清空?"
            clearBtn.setTextColor(0xFFFFFFFF.toInt())
            clearBtn.setTypeface(null, android.graphics.Typeface.BOLD)
            clearBtn.background = PanelTheme.pressableRoundedBg(
                color = 0xFFDC2626.toInt(),
                radiusDp = 10f,
                density = d,
            )
        } else {
            clearBtn.text = "清空"
            clearBtn.setTextColor(PanelTheme.sub(tokens))
            clearBtn.setTypeface(null, android.graphics.Typeface.NORMAL)
            clearBtn.background = PanelTheme.pressableRoundedBg(
                color = PanelTheme.surface(tokens),
                radiusDp = 10f,
                density = d,
                strokeColor = PanelTheme.border(tokens),
                strokeWidthDp = 0.5f,
            )
        }
    }

    private fun resetClearConfirm() {
        removeCallbacks(clearConfirmResetRunnable)
        if (confirmClearPending) {
            confirmClearPending = false
            applyClearButtonStyle()
        }
    }

    private fun updateUndoBar() {
        val d = resources.displayMetrics.density
        val entry = controller.pendingUndoEntry()
        removeCallbacks(undoAutoHideRunnable)
        if (entry == null) {
            undoBar.visibility = View.GONE
            return
        }
        undoBar.background = PanelTheme.roundedBg(
            color = PanelTheme.accentSoft(tokens),
            radiusDp = 12f,
            density = d,
            strokeColor = PanelTheme.accent(tokens),
            strokeWidthDp = 0.6f,
        )
        undoLabel.text = "${entry.summary} · 可撤销"
        undoLabel.setTextColor(PanelTheme.text(tokens))
        undoActionBtn.setTextColor(PanelTheme.onAccent(tokens))
        undoActionBtn.background = PanelTheme.pressableRoundedBg(
            color = PanelTheme.accent(tokens),
            radiusDp = 999f,
            density = d,
        )
        undoBar.visibility = View.VISIBLE
        val remainingMs = controller.remainingUndoMs()
        if (remainingMs <= 0L) {
            controller.dismissPendingUndo()
            undoBar.visibility = View.GONE
        } else {
            postDelayed(undoAutoHideRunnable, remainingMs)
        }
    }

    init {
        val d = resources.displayMetrics.density
        orientation = VERTICAL
        background = PanelTheme.panelBackground(tokens)
        val pad = PanelTheme.dp(8, d)
        setPadding(pad, PanelTheme.dp(if (embedHeaderInTopBar) 4 else 3, d), pad, PanelTheme.dp(5, d))

        val pillVisualH = if (embedHeaderInTopBar) 28 else 32
        val pillPadH = if (embedHeaderInTopBar) 9 else 11
        headerRow.apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            if (embedHeaderInTopBar) {
                setPadding(PanelTheme.dp(6, d), 0, 0, 0)
            } else {
                layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = PanelTheme.dp(4, d)
                }
            }
        }
        headerRow.addView(tabsHost.apply {
            layoutParams = LayoutParams(0, PanelTheme.dp(40, d), 1f)
        })
        if (onSyncSystemClipboard != null) {
            val btn = PanelTheme.flatButton(
                context = context,
                label = "同步",
                textColor = PanelTheme.accent(tokens),
                bgColor = PanelTheme.accentSoft(tokens),
                radiusDp = 10f,
                density = d,
                textSizeSp = 11.5f,
                padHDp = pillPadH,
            ) {
                resetClearConfirm()
                onSyncSystemClipboard.invoke()
                renderListAndActions()
            }.apply {
                setTypeface(typeface, android.graphics.Typeface.BOLD)
            }
            syncBtn = btn
            headerRow.addView(wrapTouchTarget(btn, visualHeightDp = pillVisualH, minHitHeightDp = 40, d = d, marginEndDp = 4))
        }
        clearBtn.apply {
            PanelTheme.applyFlatStyle(this)
            textSize = 11.5f
            setPadding(PanelTheme.dp(pillPadH, d), 0, PanelTheme.dp(pillPadH, d), 0)
            setOnClickListener {
                if (!hasClearableItems()) {
                    resetClearConfirm()
                    return@setOnClickListener
                }
                if (!confirmClearPending) {
                    confirmClearPending = true
                    applyClearButtonStyle()
                    removeCallbacks(clearConfirmResetRunnable)
                    postDelayed(clearConfirmResetRunnable, 3_000L)
                } else {
                    resetClearConfirm()
                    controller.clearActiveBucket()
                    renderListAndActions()
                }
            }
        }
        applyClearButtonStyle()
        val wrappedClear = wrapTouchTarget(clearBtn, visualHeightDp = pillVisualH, minHitHeightDp = 40, d = d, marginEndDp = if (embedHeaderInTopBar) 2 else 0)
        clearBtnWrapper = wrappedClear
        headerRow.addView(wrappedClear)
        if (!embedHeaderInTopBar) {
            addView(headerRow)
        }

        undoBar.apply {
            setPadding(PanelTheme.dp(12, d), PanelTheme.dp(6, d), PanelTheme.dp(8, d), PanelTheme.dp(6, d))
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = PanelTheme.dp(6, d)
            }
        }
        undoLabel.apply {
            textSize = 12f
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
            layoutParams = LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f).apply {
                marginEnd = PanelTheme.dp(8, d)
            }
        }
        undoActionBtn = PanelTheme.flatButton(
            context = context,
            label = "撤销",
            textColor = PanelTheme.onAccent(tokens),
            bgColor = PanelTheme.accent(tokens),
            radiusDp = 999f,
            density = d,
            textSizeSp = 11.5f,
            padHDp = 12,
        ) {
            if (controller.undoLastDelete()) {
                renderListAndActions()
            } else {
                updateUndoBar()
            }
        }.apply {
            setTypeface(typeface, android.graphics.Typeface.BOLD)
            layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, PanelTheme.dp(28, d))
        }
        undoBar.addView(undoLabel)
        undoBar.addView(undoActionBtn)
        addView(undoBar)

        val scroll = ScrollView(context).apply {
            isVerticalScrollBarEnabled = false
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, 0, 1f)
            addView(listContainer)
        }
        addView(scroll)
        buildBucketSegment(d)
        renderListAndActions()
    }

    fun updateTokens(newTokens: ThemeTokens) {
        tokens = newTokens
        val d = resources.displayMetrics.density
        background = PanelTheme.panelBackground(tokens)
        syncBtn?.apply {
            setTextColor(PanelTheme.accent(tokens))
            background = PanelTheme.pressableRoundedBg(PanelTheme.accentSoft(tokens), 10f, d)
        }
        buildBucketSegment(d)
        applyClearButtonStyle()
        renderListAndActions()
    }

    fun render() {
        bucketSegmentControl?.selectKey(controller.activeBucket.name, animate = false)
        renderListAndActions()
    }

    private fun renderListAndActions() {
        val d = resources.displayMetrics.density
        openSwipeCard = null

        val isUnifiedFrequent = controller.activeBucket == ClipboardBucket.FREQUENT && controller.usesUnifiedPhraseStore
        clearBtnWrapper?.visibility = if (isUnifiedFrequent) View.GONE else View.VISIBLE
        applyClearButtonStyle()
        updateUndoBar()

        listContainer.removeAllViews()
        if (!controller.canPresentInternalHistory()) {
            listContainer.addView(TextView(context).apply {
                text = "当前密码或隐私框已暂停展示剪贴板历史"
                textSize = 12.5f
                gravity = Gravity.CENTER
                setTextColor(PanelTheme.sub(tokens))
                setPadding(0, PanelTheme.dp(28, d), 0, PanelTheme.dp(28, d))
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
                text = if (controller.activeBucket == ClipboardBucket.PINNED) {
                    "暂无置顶记录\n点击条目右侧「置顶」即可常驻保留"
                } else {
                    "剪贴板暂无记录\n左划删除 · 右划加入常用短语"
                }
                textSize = 12.5f
                setLineSpacing(0f, 1.38f)
                gravity = Gravity.CENTER
                setTextColor(PanelTheme.sub(tokens))
                setPadding(PanelTheme.dp(12, d), PanelTheme.dp(32, d), PanelTheme.dp(12, d), PanelTheme.dp(32, d))
            })
            return
        }

        records.forEach { record ->
            val card = LinearLayout(context).apply {
                orientation = HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                background = PanelTheme.pressableRoundedBg(
                    PanelTheme.surface(tokens),
                    14f,
                    d,
                    strokeColor = PanelTheme.border(tokens),
                    strokeWidthDp = 0.5f,
                )
                setPadding(PanelTheme.dp(12, d), PanelTheme.dp(8, d), PanelTheme.dp(10, d), PanelTheme.dp(8, d))
            }
            val textCol = LinearLayout(context).apply {
                orientation = VERTICAL
                layoutParams = LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f).apply {
                    marginEnd = PanelTheme.dp(8, d)
                }
            }
            if (record.isSensitive) {
                textCol.addView(TextView(context).apply {
                    text = "隐私脱敏"
                    textSize = 10f
                    setTypeface(null, android.graphics.Typeface.BOLD)
                    setTextColor(PanelTheme.accent(tokens))
                    setPadding(PanelTheme.dp(6, d), PanelTheme.dp(1, d), PanelTheme.dp(6, d), PanelTheme.dp(1, d))
                    background = PanelTheme.roundedBg(PanelTheme.accentSoft(tokens), 999f, d)
                    layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.WRAP_CONTENT).apply {
                        bottomMargin = PanelTheme.dp(3, d)
                    }
                })
            }
            val textView = TextView(context).apply {
                text = record.text
                textSize = 13.5f
                maxLines = 2
                ellipsize = TextUtils.TruncateAt.END
                setLineSpacing(0f, 1.32f)
                setTextColor(PanelTheme.text(tokens))
            }
            textCol.addView(textView)

            val actions = LinearLayout(context).apply {
                orientation = HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
            }
            if (!record.isSensitive) {
                actions.addView(makeMiniBtn("炸词", highlighted = true, d) { controller.launchBigBang(record) })
            }
            actions.addView(makeMiniBtn(
                if (record.bucket == ClipboardBucket.PINNED) "已置顶" else "置顶",
                highlighted = record.bucket == ClipboardBucket.PINNED,
                d,
            ) {
                controller.togglePin(record)
                renderListAndActions()
            })
            card.addView(textCol)
            card.addView(actions)

            val swipeRow = buildSwipeRow(
                foregroundCard = card,
                enableRightAddFrequent = record.bucket != ClipboardBucket.FREQUENT,
                d = d,
                onTap = { controller.commitRecord(record) },
                onRightSwipeAddFrequent = {
                    controller.addRecordToFrequent(record)
                    renderListAndActions()
                },
                onDeleteClick = {
                    controller.deleteRecord(record.id)
                    renderListAndActions()
                },
            )
            listContainer.addView(swipeRow)
        }
    }

    private fun renderFrequentPhrasesTab(d: Float) {
        val addRow = LinearLayout(context).apply {
            orientation = HORIZONTAL
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = PanelTheme.dp(7, d)
            }
        }
        addRow.addView(PanelTheme.flatButton(
            context = context,
            label = "+ 存剪贴板",
            textColor = PanelTheme.text(tokens),
            bgColor = PanelTheme.surface(tokens),
            radiusDp = 10f,
            density = d,
            textSizeSp = 11.5f,
            strokeColor = PanelTheme.border(tokens),
            strokeWidthDp = 0.5f,
            padHDp = 6,
        ) {
            val clip = systemClipboardProvider?.invoke()?.trim().orEmpty()
            if (clip.isEmpty()) {
                android.widget.Toast.makeText(context, "系统剪贴板为空", android.widget.Toast.LENGTH_SHORT).show()
            } else {
                controller.addFrequentPhrase(clip)
                renderListAndActions()
            }
        }.apply {
            layoutParams = LayoutParams(0, PanelTheme.dp(34, d), 1f).apply {
                marginEnd = PanelTheme.dp(5, d)
            }
        })
        addRow.addView(PanelTheme.flatButton(
            context = context,
            label = "+ 存当前输入",
            textColor = PanelTheme.text(tokens),
            bgColor = PanelTheme.surface(tokens),
            radiusDp = 10f,
            density = d,
            textSizeSp = 11.5f,
            strokeColor = PanelTheme.border(tokens),
            strokeWidthDp = 0.5f,
            padHDp = 6,
        ) {
            val draft = currentInputTextProvider?.invoke()?.trim().orEmpty()
            if (draft.isEmpty()) {
                android.widget.Toast.makeText(context, "当前输入框为空", android.widget.Toast.LENGTH_SHORT).show()
            } else {
                controller.addFrequentPhrase(draft)
                renderListAndActions()
            }
        }.apply {
            layoutParams = LayoutParams(0, PanelTheme.dp(34, d), 1f).apply {
                marginEnd = if (onOpenPhraseEditor != null) PanelTheme.dp(5, d) else 0
            }
        })
        if (onOpenPhraseEditor != null) {
            addRow.addView(PanelTheme.flatButton(
                context = context,
                label = "自定义",
                textColor = PanelTheme.onAccent(tokens),
                bgColor = PanelTheme.accent(tokens),
                radiusDp = 10f,
                density = d,
                textSizeSp = 11.5f,
                padHDp = 12,
            ) {
                onOpenPhraseEditor.invoke()
            }.apply {
                setTypeface(typeface, android.graphics.Typeface.BOLD)
                layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, PanelTheme.dp(34, d))
            })
        }
        listContainer.addView(addRow)

        val phrases = controller.listFrequentPhrases()
        if (phrases.isEmpty()) {
            listContainer.addView(TextView(context).apply {
                text = "暂无常用短语\n可从「最近」右划添加，或点击上方按钮自定义"
                textSize = 12.5f
                setLineSpacing(0f, 1.38f)
                gravity = Gravity.CENTER
                setTextColor(PanelTheme.sub(tokens))
                setPadding(PanelTheme.dp(12, d), PanelTheme.dp(24, d), PanelTheme.dp(12, d), PanelTheme.dp(24, d))
            })
            return
        }

        phrases.forEach { phrase ->
            val card = LinearLayout(context).apply {
                orientation = HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                background = PanelTheme.pressableRoundedBg(
                    PanelTheme.surface(tokens),
                    14f,
                    d,
                    strokeColor = PanelTheme.border(tokens),
                    strokeWidthDp = 0.5f,
                )
                setPadding(PanelTheme.dp(12, d), PanelTheme.dp(11, d), PanelTheme.dp(12, d), PanelTheme.dp(11, d))
            }
            card.addView(TextView(context).apply {
                text = phrase
                textSize = 13.5f
                maxLines = 2
                ellipsize = TextUtils.TruncateAt.END
                setLineSpacing(0f, 1.32f)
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
                    renderListAndActions()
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
            background = PanelTheme.roundedBg(PanelTheme.fnSurface(tokens), 14f, d)
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = PanelTheme.dp(7, d)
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
                .setInterpolator(snapBackInterpolator)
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
                        prev?.animate()
                            ?.translationX(0f)
                            ?.setDuration(190)
                            ?.setInterpolator(snapBackInterpolator)
                            ?.withEndAction {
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
                    v.drawableHotspotChanged(ev.x, ev.y)
                    v.isPressed = true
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
                        v.isPressed = false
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
                    v.isPressed = false
                    v.parent?.requestDisallowInterceptTouchEvent(false)
                    if (draggingH) {
                        val tx = v.translationX
                        when {
                            enableRightAddFrequent && tx >= addTriggerPx -> {
                                animateCardTo(v, 0f, 190)
                                openSwipeCard = null
                                onRightSwipeAddFrequent()
                            }
                            tx <= -deleteWidthPx * 0.45f -> {
                                animateCardTo(v, -deleteWidthPx, 175)
                                openSwipeCard = v
                            }
                            else -> {
                                animateCardTo(v, 0f, 190)
                                if (openSwipeCard === v) openSwipeCard = null
                            }
                        }
                        draggingH = false
                        return@setOnTouchListener true
                    }
                    if (ev.actionMasked == android.view.MotionEvent.ACTION_UP) {
                        if (kotlin.math.abs(v.translationX) > 4f) {
                            animateCardTo(v, 0f, 180)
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
            radiusDp = 8f,
            density = d,
            textSizeSp = 11.5f,
            padHDp = 9,
            onClick = onClick,
        ).apply {
            if (highlighted) setTypeface(typeface, android.graphics.Typeface.BOLD)
            layoutParams = LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, PanelTheme.dp(28, d)).apply {
                marginStart = PanelTheme.dp(5, d)
            }
        }
}
