package com.typeneo.ime.voice

import android.content.Context
import android.graphics.Color
import android.graphics.Rect
import android.graphics.Region
import android.graphics.drawable.GradientDrawable
import android.inputmethodservice.InputMethodService
import android.util.AttributeSet
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import com.typeneo.contracts.TypeNeoPrefs
import com.typeneo.contracts.VoicePostAction
import kotlin.math.hypot
import kotlin.math.roundToInt

/**
 * Pure Kotlin axis-aligned rectangle `[left, top, right, bottom]` so geometry & insets
 * tests run directly on the JVM without Robolectric.
 */
data class VoiceRect(
    val left: Int,
    val top: Int,
    val right: Int,
    val bottom: Int,
) {
    fun contains(x: Float, y: Float): Boolean =
        x >= left && x <= right && y >= top && y <= bottom
}

/**
 * The 5 actions rendered in the voice overlay arc (or compact split-screen bar).
 */
enum class VoiceOrbAction {
    TRANSLATE_LEFT,
    POLISH,
    CANCEL,
    ASK_AI,
    TRANSLATE_RIGHT;

    /** Maps to C-3 [VoicePostAction]; `null` means explicit cancel. */
    fun toVoicePostActionOrNull(): VoicePostAction? = when (this) {
        TRANSLATE_LEFT -> VoicePostAction.TRANSLATE_LEFT
        POLISH -> VoicePostAction.POLISH
        CANCEL -> null
        ASK_AI -> VoicePostAction.ASK_AI
        TRANSLATE_RIGHT -> VoicePostAction.TRANSLATE_RIGHT
    }
}

/**
 * Dynamic language display metadata synced from [TypeNeoPrefs.voiceLeftLang] /
 * [TypeNeoPrefs.voiceRightLang].
 */
data class VoiceLanguageDisplay(
    val prefCode: String,
    val mainLabel: String,
    val subLabel: String,
    val plainName: String,
)

object VoiceLanguageMeta {
    fun resolve(code: String): VoiceLanguageDisplay {
        val normalized = code.trim().uppercase()
        return when (normalized) {
            "EN" -> VoiceLanguageDisplay("EN", "EN", "译英文", "英文")
            "JA", "JP", "日" -> VoiceLanguageDisplay("JA", "日", "译日语", "日语")
            "KO", "KR", "韩" -> VoiceLanguageDisplay("KR", "KR", "译韩语", "韩语")
            "FR", "法" -> VoiceLanguageDisplay("FR", "FR", "译法语", "法语")
            "DE", "德" -> VoiceLanguageDisplay("DE", "DE", "译德语", "德语")
            "ES", "西" -> VoiceLanguageDisplay("ES", "ES", "译西语", "西班牙语")
            "ZH", "CN", "中" -> VoiceLanguageDisplay("ZH", "中", "译中文", "中文")
            else -> {
                val safe = code.trim().ifBlank { "EN" }
                VoiceLanguageDisplay(safe, safe, "译$safe", safe)
            }
        }
    }

    fun hintFor(
        action: VoiceOrbAction?,
        leftZone: Boolean,
        partialCharCount: Int,
        leftLang: String,
        rightLang: String,
    ): String {
        if (leftZone) {
            return "已离开操作区 · 松手将取消本次语音并恢复原文"
        }
        val left = resolve(leftLang)
        val right = resolve(rightLang)
        return when (action) {
            VoiceOrbAction.TRANSLATE_LEFT -> "松手直译为${left.plainName}并替换（4s 超时回退原文）"
            VoiceOrbAction.POLISH -> "松手去除口癖、规范标点后上屏"
            VoiceOrbAction.CANCEL -> "松手取消语音，撤回本轮文字并恢复原选区"
            VoiceOrbAction.ASK_AI -> "松手携语音进入「问 AI」"
            VoiceOrbAction.TRANSLATE_RIGHT -> "松手直译为${right.plainName}并替换（4s 超时回退原文）"
            null -> "已识别 $partialCharCount 字 · 松手上屏，滑向居中「取消」撤回"
        }
    }
}

data class VoiceOrbSpec(
    val action: VoiceOrbAction,
    val isCancel: Boolean,
    val cx: Float,
    val cy: Float,
    val hitRadius: Float,
    val priorityBias: Float,
    val mainLabel: String,
    val subLabel: String,
)

data class VoiceHitResult(
    val action: VoiceOrbAction?,
    val leftZone: Boolean,
)

data class VoiceOrbLayout(
    val isCompactBar: Boolean,
    val orbs: List<VoiceOrbSpec>,
    val activeZone: VoiceRect,
)

/**
 * Pure Kotlin geometry & hit-testing helper shared by BOTH live highlight and release action.
 * Zero Android View dependency so JVM tests run cleanly without Robolectric.
 */
class VoiceOrbGeometry(
    val layout: VoiceOrbLayout,
) {
    /**
     * Single shared hit-test function returning action + whether pointer left the active zone.
     * Uses closest-center distance with priority tolerance radius & bias on center `CANCEL`.
     */
    fun hitTest(x: Float, y: Float): VoiceHitResult {
        if (!layout.activeZone.contains(x, y)) {
            return VoiceHitResult(action = VoiceOrbAction.CANCEL, leftZone = true)
        }
        var bestAction: VoiceOrbAction? = null
        var bestScore = Float.POSITIVE_INFINITY
        for (orb in layout.orbs) {
            val dist = hypot(x - orb.cx, y - orb.cy)
            if (dist <= orb.hitRadius) {
                val effective = dist - orb.priorityBias
                if (effective < bestScore) {
                    bestScore = effective
                    bestAction = orb.action
                }
            }
        }
        return VoiceHitResult(action = bestAction, leftZone = false)
    }

    /**
     * Single shared action判定 function used for BOTH highlight rendering AND release commit.
     */
    fun hitTestAction(x: Float, y: Float): VoiceOrbAction? = hitTest(x, y).action

    companion object {
        const val NORMAL_HIT_RADIUS_DP: Float = 36f
        const val CANCEL_HIT_RADIUS_DP: Float = 42f
        const val CANCEL_PRIORITY_BIAS_DP: Float = 6f
        const val MIN_ARC_OVERLAY_HEIGHT_DP: Float = 280f
        const val DEFAULT_ARC_HEIGHT_DP: Float = 126f
        const val DEFAULT_RELEASE_PAD_HEIGHT_DP: Float = 98f
        const val DEFAULT_COMPACT_BAR_CLEARANCE_DP: Float = 68f
        const val DEFAULT_ACTIVE_ZONE_TOP_GUARD_DP: Float = 80f

        fun bubbleBottomMarginDp(isCompact: Boolean): Float =
            if (isCompact) DEFAULT_COMPACT_BAR_CLEARANCE_DP else DEFAULT_ARC_HEIGHT_DP + DEFAULT_RELEASE_PAD_HEIGHT_DP

        fun shouldUseCompactBar(overlayHeightPx: Float, density: Float = 1f): Boolean =
            overlayHeightPx < MIN_ARC_OVERLAY_HEIGHT_DP * density

        /**
         * Computes either the full-screen 5-bubble arc layout (`EN` / `润` / red `取消` / `问AI` / `日`)
         * or the split-screen / short-height compact 5-button horizontal bar fallback.
         */
        fun buildLayout(
            widthPx: Float,
            heightPx: Float,
            density: Float = 1f,
            leftLang: String = "EN",
            rightLang: String = "JA",
            arcTopPx: Float? = null,
            arcHeightPx: Float? = null,
            activeZoneTopPx: Float? = null,
            forceCompact: Boolean = false,
        ): VoiceOrbGeometry {
            val compact = forceCompact || shouldUseCompactBar(heightPx, density)
            val leftMeta = VoiceLanguageMeta.resolve(leftLang)
            val rightMeta = VoiceLanguageMeta.resolve(rightLang)

            val normalRadius = NORMAL_HIT_RADIUS_DP * density
            val cancelRadius = CANCEL_HIT_RADIUS_DP * density
            val cancelBias = CANCEL_PRIORITY_BIAS_DP * density

            val orbs = if (compact) {
                val cy = heightPx * 0.5f
                val step = widthPx / 5f
                listOf(
                    VoiceOrbSpec(VoiceOrbAction.TRANSLATE_LEFT, false, step * 0.5f, cy, normalRadius, 0f, leftMeta.mainLabel, leftMeta.subLabel),
                    VoiceOrbSpec(VoiceOrbAction.POLISH, false, step * 1.5f, cy, normalRadius, 0f, "润", "口语规范"),
                    VoiceOrbSpec(VoiceOrbAction.CANCEL, true, step * 2.5f, cy, cancelRadius, cancelBias, "取消", "撤回文字"),
                    VoiceOrbSpec(VoiceOrbAction.ASK_AI, false, step * 3.5f, cy, normalRadius, 0f, "问AI", "语音提问"),
                    VoiceOrbSpec(VoiceOrbAction.TRANSLATE_RIGHT, false, step * 4.5f, cy, normalRadius, 0f, rightMeta.mainLabel, rightMeta.subLabel),
                )
            } else {
                val resolvedArcH = arcHeightPx ?: (DEFAULT_ARC_HEIGHT_DP * density)
                val resolvedArcTop = arcTopPx ?: (heightPx - resolvedArcH - 98f * density).coerceAtLeast(0f)
                // Coordinates match typeneo_14_wave_0-v2.html .v-orb positions.
                listOf(
                    VoiceOrbSpec(VoiceOrbAction.TRANSLATE_LEFT, false, widthPx * 0.11f, resolvedArcTop + resolvedArcH * 0.72f, normalRadius, 0f, leftMeta.mainLabel, leftMeta.subLabel),
                    VoiceOrbSpec(VoiceOrbAction.POLISH, false, widthPx * 0.29f, resolvedArcTop + resolvedArcH * 0.41f, normalRadius, 0f, "润", "口语规范"),
                    VoiceOrbSpec(VoiceOrbAction.CANCEL, true, widthPx * 0.50f, resolvedArcTop + resolvedArcH * 0.24f, cancelRadius, cancelBias, "取消", "撤回文字"),
                    VoiceOrbSpec(VoiceOrbAction.ASK_AI, false, widthPx * 0.71f, resolvedArcTop + resolvedArcH * 0.41f, normalRadius, 0f, "问AI", "语音提问"),
                    VoiceOrbSpec(VoiceOrbAction.TRANSLATE_RIGHT, false, widthPx * 0.89f, resolvedArcTop + resolvedArcH * 0.72f, normalRadius, 0f, rightMeta.mainLabel, rightMeta.subLabel),
                )
            }

            val zoneTop = activeZoneTopPx
                ?: if (compact) 0f else (DEFAULT_ACTIVE_ZONE_TOP_GUARD_DP * density).coerceAtMost(heightPx * 0.25f)
            val zone = VoiceRect(
                left = 0,
                top = zoneTop.roundToInt(),
                right = widthPx.roundToInt(),
                bottom = heightPx.roundToInt(),
            )
            return VoiceOrbGeometry(VoiceOrbLayout(isCompactBar = compact, orbs = orbs, activeZone = zone))
        }
    }
}

/**
 * Pure Kotlin insets computation result for [InputMethodService.onComputeInsets].
 */
data class VoiceInsetsState(
    val contentTopInsets: Int,
    val visibleTopInsets: Int,
    val touchableBounds: VoiceRect,
)

/**
 * Keeps `contentTopInsets` and `visibleTopInsets` fixed at the keyboard top (preventing host
 * app resize/jump jitter) while toggling `touchableRegion` between keyboard bounds (closed)
 * and full overlay bounds (open).
 */
object VoiceInsetsHelper {
    fun compute(
        windowWidth: Int,
        windowHeight: Int,
        keyboardHeight: Int,
        overlayOpen: Boolean,
    ): VoiceInsetsState {
        val safeW = windowWidth.coerceAtLeast(0)
        val safeH = windowHeight.coerceAtLeast(0)
        val safeKbdH = keyboardHeight.coerceIn(0, safeH)
        val keyboardTop = safeH - safeKbdH

        val touchable = if (overlayOpen) {
            VoiceRect(0, 0, safeW, safeH)
        } else {
            VoiceRect(0, keyboardTop, safeW, safeH)
        }
        return VoiceInsetsState(
            contentTopInsets = keyboardTop,
            visibleTopInsets = keyboardTop,
            touchableBounds = touchable,
        )
    }

    fun applyTo(insets: InputMethodService.Insets, state: VoiceInsetsState) {
        insets.contentTopInsets = state.contentTopInsets
        insets.visibleTopInsets = state.visibleTopInsets
        insets.touchableInsets = InputMethodService.Insets.TOUCHABLE_INSETS_REGION
        val rect = Rect(
            state.touchableBounds.left,
            state.touchableBounds.top,
            state.touchableBounds.right,
            state.touchableBounds.bottom,
        )
        insets.touchableRegion.set(Region(rect))
    }
}

/**
 * Full-screen 5-bubble arc voice overlay with automatic compact 5-button bar fallback
 * in split-screen / short-height windows.
 */
class VoiceOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0,
) : FrameLayout(context, attrs, defStyleAttr) {

    private val density: Float = resources.displayMetrics.density

    private var leftLang: String = "EN"
    private var rightLang: String = "JA"
    private var partialCharCount: Int = 0
    private var forceCompactMode: Boolean = false
    private var isCompactRendered: Boolean = false

    private var geometry: VoiceOrbGeometry = VoiceOrbGeometry.buildLayout(
        widthPx = resources.displayMetrics.widthPixels.toFloat(),
        heightPx = resources.displayMetrics.heightPixels.toFloat(),
        density = density,
        leftLang = leftLang,
        rightLang = rightLang,
    )

    var activeAction: VoiceOrbAction? = null
        private set

    var isOverlayOpen: Boolean = false
        private set

    var onOverlayStateChanged: ((isOpen: Boolean) -> Unit)? = null
    var onActionSelected: ((action: VoiceOrbAction?) -> Unit)? = null

    private val centerColumn: LinearLayout
    private val statusBubble: LinearLayout
    private val liveTextView: TextView
    private val hintView: TextView
    private val arcContainer: FrameLayout
    private val compactBar: LinearLayout
    private val orbViews = LinkedHashMap<VoiceOrbAction, Pair<TextView, TextView>>()
    private val orbContainers = LinkedHashMap<VoiceOrbAction, LinearLayout>()
    private val compactOrbViews = LinkedHashMap<VoiceOrbAction, Pair<TextView, TextView>>()
    private val compactOrbContainers = LinkedHashMap<VoiceOrbAction, LinearLayout>()

    init {
        setBackgroundColor(0xB8111622.toInt())
        visibility = View.GONE
        isClickable = true
        isFocusable = false

        // Live-transcript bubble + plain-language hint anchored cleanly above the 5-orb arc (or compact bar).
        centerColumn = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_HORIZONTAL
            setPadding(dp(16), dp(8), dp(16), dp(8))
        }

        statusBubble = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            setPadding(dp(16), dp(10), dp(16), dp(10))
            background = bubbleDrawable(isCancel = false)
            minimumWidth = dp(188)
        }
        liveTextView = TextView(context).apply {
            text = "正在聆听，实时转写中..."
            textSize = 13.5f
            gravity = Gravity.CENTER
            setTextColor(0xFF163010.toInt())
        }
        statusBubble.addView(liveTextView)
        centerColumn.addView(statusBubble)

        hintView = TextView(context).apply {
            text = VoiceLanguageMeta.hintFor(null, false, 0, leftLang, rightLang)
            textSize = 12f
            gravity = Gravity.CENTER
            setTextColor(0xEBFFFFFF.toInt())
            setPadding(dp(10), dp(6), dp(10), 0)
        }
        centerColumn.addView(hintView)

        addView(
            centerColumn,
            LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL,
            ).apply {
                bottomMargin = dp(VoiceOrbGeometry.bubbleBottomMarginDp(isCompact = geometry.layout.isCompactBar).roundToInt())
            },
        )

        // Full 5-bubble arc container
        arcContainer = FrameLayout(context)
        for (spec in geometry.layout.orbs) {
            val (container, mainTv, subTv) = createOrbView(spec)
            orbContainers[spec.action] = container
            orbViews[spec.action] = mainTv to subTv
            arcContainer.addView(container, LayoutParams(dp(56), dp(56)))
        }
        addView(
            arcContainer,
            LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(126), Gravity.BOTTOM).apply {
                bottomMargin = dp(98)
            },
        )

        // Bottom release pad for full-screen mode
        val releasePad = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            background = GradientDrawable().apply {
                setColor(0xF0DCE0E6.toInt())
                cornerRadii = floatArrayOf(
                    dp(34).toFloat(), dp(34).toFloat(),
                    dp(34).toFloat(), dp(34).toFloat(),
                    0f, 0f, 0f, 0f,
                )
            }
            val padLabel = TextView(context).apply {
                text = "松手保留文字上屏（离开操作区自动取消）"
                textSize = 12f
                gravity = Gravity.CENTER
                setTextColor(0xFF2B303A.toInt())
            }
            addView(padLabel)
        }
        addView(
            releasePad,
            LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(98), Gravity.BOTTOM),
        )

        // Split-screen / short-height compact 5-button bar fallback
        compactBar = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            visibility = View.GONE
            setPadding(dp(8), dp(6), dp(8), dp(6))
            setBackgroundColor(0xEB181D26.toInt())
        }
        for (spec in geometry.layout.orbs) {
            val (container, mainTv, subTv) = createOrbView(spec)
            compactOrbContainers[spec.action] = container
            compactOrbViews[spec.action] = mainTv to subTv
            compactBar.addView(
                container,
                LinearLayout.LayoutParams(0, dp(52), 1f).apply {
                    marginStart = dp(4)
                    marginEnd = dp(4)
                },
            )
        }
        addView(
            compactBar,
            LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.BOTTOM),
        )

        applyLanguageLabels()
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        rebuildGeometry(w.toFloat(), h.toFloat())
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        return when (event.actionMasked) {
            MotionEvent.ACTION_DOWN,
            MotionEvent.ACTION_MOVE,
            -> {
                handlePointerMove(event.x, event.y)
                true
            }
            MotionEvent.ACTION_UP -> {
                val selected = handlePointerUp(event.x, event.y)
                onActionSelected?.invoke(selected)
                true
            }
            MotionEvent.ACTION_CANCEL -> {
                val cancelled = handlePointerCancel()
                onActionSelected?.invoke(cancelled)
                true
            }
            else -> super.onTouchEvent(event)
        }
    }

    fun syncLanguages(prefs: TypeNeoPrefs) {
        syncLanguages(prefs.voiceLeftLang, prefs.voiceRightLang)
    }

    fun syncLanguages(leftLangCode: String, rightLangCode: String) {
        leftLang = leftLangCode
        rightLang = rightLangCode
        rebuildGeometry(width.toFloat(), height.toFloat())
        applyLanguageLabels()
        updateHint(leftZone = false)
    }

    fun setCompactMode(compact: Boolean) {
        forceCompactMode = compact
        rebuildGeometry(width.toFloat(), height.toFloat())
    }

    fun showOverlay(minHeightPx: Int = dp(320), hostKeyboardHeightPx: Int = 0) {
        isOverlayOpen = true
        activeAction = null
        val targetHeight = maxOf(hostKeyboardHeightPx + dp(120), dp(340), minHeightPx)
        minimumHeight = minHeightPx
        val lp = layoutParams
        if (lp != null && lp.height != targetHeight) {
            lp.height = targetHeight
            layoutParams = lp
        }
        visibility = View.VISIBLE
        applyHighlight(null, leftZone = false)
        requestLayout()
        onOverlayStateChanged?.invoke(true)
    }

    fun hideOverlay() {
        isOverlayOpen = false
        activeAction = null
        minimumHeight = 0
        val lp = layoutParams
        if (lp != null && lp.height != ViewGroup.LayoutParams.MATCH_PARENT) {
            lp.height = ViewGroup.LayoutParams.MATCH_PARENT
            layoutParams = lp
        }
        visibility = View.GONE
        onOverlayStateChanged?.invoke(false)
    }

    fun updateLiveText(text: String, charCount: Int = text.length) {
        partialCharCount = charCount
        liveTextView.text = text.ifBlank { "正在聆听，实时转写中..." }
        if (activeAction != VoiceOrbAction.CANCEL) {
            updateHint(leftZone = false)
        }
    }

    fun updateStatusMessage(message: String) {
        hintView.text = message
    }

    /** Updates highlight using the single shared [VoiceOrbGeometry.hitTest]. */
    fun handlePointerMove(x: Float, y: Float): VoiceOrbAction? {
        val hit = geometry.hitTest(x, y)
        activeAction = hit.action
        applyHighlight(hit.action, hit.leftZone)
        return hit.action
    }

    /** Computes release action using the exact same [VoiceOrbGeometry.hitTestAction]. */
    fun handlePointerUp(x: Float, y: Float): VoiceOrbAction? {
        val action = geometry.hitTestAction(x, y)
        activeAction = action
        return action
    }

    fun handlePointerCancel(): VoiceOrbAction {
        activeAction = VoiceOrbAction.CANCEL
        applyHighlight(VoiceOrbAction.CANCEL, leftZone = false)
        return VoiceOrbAction.CANCEL
    }

    fun setActiveAction(action: VoiceOrbAction?) {
        activeAction = action
        applyHighlight(action, leftZone = false)
    }

    private fun rebuildGeometry(w: Float, h: Float) {
        val safeW = if (w > 0f) w else resources.displayMetrics.widthPixels.toFloat()
        val safeH = if (h > 0f) h else resources.displayMetrics.heightPixels.toFloat()
        geometry = VoiceOrbGeometry.buildLayout(
            widthPx = safeW,
            heightPx = safeH,
            density = density,
            leftLang = leftLang,
            rightLang = rightLang,
            forceCompact = forceCompactMode,
        )
        isCompactRendered = geometry.layout.isCompactBar
        arcContainer.visibility = if (isCompactRendered) View.GONE else View.VISIBLE
        compactBar.visibility = if (isCompactRendered) View.VISIBLE else View.GONE
        val desiredBubbleBottom = dp(VoiceOrbGeometry.bubbleBottomMarginDp(isCompact = isCompactRendered).roundToInt())
        val bubbleLp = centerColumn.layoutParams as? LayoutParams
        if (bubbleLp != null && bubbleLp.bottomMargin != desiredBubbleBottom) {
            bubbleLp.bottomMargin = desiredBubbleBottom
            centerColumn.layoutParams = bubbleLp
        }

        if (!isCompactRendered) {
            val arcTop = (safeH - dp(126) - dp(98)).coerceAtLeast(0f)
            val orbHalf = dp(28)
            for (spec in geometry.layout.orbs) {
                val container = orbContainers[spec.action] ?: continue
                val lp = container.layoutParams as LayoutParams
                lp.leftMargin = (spec.cx - orbHalf).roundToInt()
                lp.topMargin = (spec.cy - arcTop - orbHalf).roundToInt()
                container.layoutParams = lp
            }
        }
    }

    private fun applyLanguageLabels() {
        val left = VoiceLanguageMeta.resolve(leftLang)
        val right = VoiceLanguageMeta.resolve(rightLang)
        orbViews[VoiceOrbAction.TRANSLATE_LEFT]?.let { (m, s) ->
            m.text = left.mainLabel
            s.text = left.subLabel
        }
        orbViews[VoiceOrbAction.TRANSLATE_RIGHT]?.let { (m, s) ->
            m.text = right.mainLabel
            s.text = right.subLabel
        }
        compactOrbViews[VoiceOrbAction.TRANSLATE_LEFT]?.let { (m, s) ->
            m.text = left.mainLabel
            s.text = left.subLabel
        }
        compactOrbViews[VoiceOrbAction.TRANSLATE_RIGHT]?.let { (m, s) ->
            m.text = right.mainLabel
            s.text = right.subLabel
        }
    }

    private fun applyHighlight(action: VoiceOrbAction?, leftZone: Boolean) {
        val cancelHot = action == VoiceOrbAction.CANCEL
        statusBubble.background = bubbleDrawable(isCancel = cancelHot)
        liveTextView.setTextColor(if (cancelHot) Color.WHITE else 0xFF163010.toInt())

        val map = if (isCompactRendered) compactOrbContainers else orbContainers
        val textMap = if (isCompactRendered) compactOrbViews else orbViews
        for ((orbAction, container) in map) {
            val isHot = orbAction == action
            val isCancel = orbAction == VoiceOrbAction.CANCEL
            container.background = orbDrawable(isCancel = isCancel, isHot = isHot)
            container.scaleX = if (isHot) 1.18f else 1.0f
            container.scaleY = if (isHot) 1.18f else 1.0f
            val (mainTv, subTv) = textMap[orbAction] ?: continue
            val textColor = when {
                isHot && isCancel -> Color.WHITE
                isHot -> 0xFF181B20.toInt()
                else -> Color.WHITE
            }
            mainTv.setTextColor(textColor)
            subTv.setTextColor(textColor)
        }
        updateHint(leftZone)
    }

    private fun updateHint(leftZone: Boolean) {
        hintView.text = VoiceLanguageMeta.hintFor(
            action = activeAction,
            leftZone = leftZone,
            partialCharCount = partialCharCount,
            leftLang = leftLang,
            rightLang = rightLang,
        )
    }

    private fun createOrbView(spec: VoiceOrbSpec): Triple<LinearLayout, TextView, TextView> {
        val container = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            background = orbDrawable(isCancel = spec.isCancel, isHot = false)
        }
        val mainTv = TextView(context).apply {
            text = spec.mainLabel
            textSize = 13f
            setTextColor(Color.WHITE)
            gravity = Gravity.CENTER
        }
        val subTv = TextView(context).apply {
            text = spec.subLabel
            textSize = 9f
            setTextColor(0xE0FFFFFF.toInt())
            gravity = Gravity.CENTER
        }
        container.addView(mainTv)
        container.addView(subTv)
        return Triple(container, mainTv, subTv)
    }

    private fun orbDrawable(isCancel: Boolean, isHot: Boolean): GradientDrawable = GradientDrawable().apply {
        shape = GradientDrawable.OVAL
        when {
            isCancel && isHot -> {
                setColor(0xFFE5484D.toInt())
                setStroke(dp(1), 0xFFFF9C9F.toInt())
            }
            isCancel -> {
                setColor(0x42E5484D.toInt())
                setStroke(dp(1), 0x73FF8286.toInt())
            }
            isHot -> {
                setColor(Color.WHITE)
                setStroke(dp(1), Color.WHITE)
            }
            else -> {
                setColor(0x29FFFFFF.toInt())
                setStroke(dp(1), 0x3DFFFFFF.toInt())
            }
        }
    }

    private fun bubbleDrawable(isCancel: Boolean): GradientDrawable = GradientDrawable().apply {
        cornerRadius = dp(16).toFloat()
        setColor(if (isCancel) 0xFFE5484D.toInt() else 0xFF95EC69.toInt())
    }

    private fun dp(value: Int): Int = (value * density).roundToInt()
}
