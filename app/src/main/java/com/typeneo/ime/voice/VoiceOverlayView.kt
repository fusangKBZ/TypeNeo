package com.typeneo.ime.voice

import android.content.Context
import android.graphics.Color
import android.graphics.Rect
import android.graphics.Region
import android.graphics.Typeface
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
import com.typeneo.settings.KeyboardSkinCatalog
import com.typeneo.settings.KeyboardSkinSpec
import com.typeneo.settings.VoiceOverlaySkinPalette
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
 * The 4 actions rendered in the voice overlay arc (or compact split-screen bar).
 */
enum class VoiceOrbAction {
    TRANSLATE_LEFT,
    POLISH,
    CANCEL,
    TRANSLATE_RIGHT;

    /** Maps to C-3 [VoicePostAction]; `null` means explicit cancel. */
    fun toVoicePostActionOrNull(): VoicePostAction? = when (this) {
        TRANSLATE_LEFT -> VoicePostAction.TRANSLATE_LEFT
        POLISH -> VoicePostAction.POLISH
        CANCEL -> null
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
            VoiceOrbAction.TRANSLATE_RIGHT -> "松手直译为${right.plainName}并替换（4s 超时回退原文）"
            null -> "已识别 $partialCharCount 字 · 松手上屏，滑向「取消」撤回"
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
        if (bestAction != null) {
            return VoiceHitResult(action = bestAction, leftZone = false)
        }
        if (!layout.activeZone.contains(x, y)) {
            return VoiceHitResult(action = VoiceOrbAction.CANCEL, leftZone = true)
        }
        return VoiceHitResult(action = null, leftZone = false)
    }

    /**
     * Single shared action判定 function used for BOTH highlight rendering AND release commit.
     */
    fun hitTestAction(x: Float, y: Float): VoiceOrbAction? = hitTest(x, y).action

    companion object {
        const val NORMAL_HIT_RADIUS_DP: Float = 58f
        const val CANCEL_HIT_RADIUS_DP: Float = 52f
        const val CANCEL_PRIORITY_BIAS_DP: Float = 6f
        const val MIN_ARC_OVERLAY_HEIGHT_DP: Float = 230f
        const val DEFAULT_ARC_HEIGHT_DP: Float = 140f
        const val ORB_DIAMETER_DP: Int = 72
        const val COMPACT_ORB_HEIGHT_DP: Int = 58
        const val DEFAULT_RELEASE_PAD_HEIGHT_DP: Float = 98f
        const val DEFAULT_COMPACT_BAR_CLEARANCE_DP: Float = 68f
        const val DEFAULT_ACTIVE_ZONE_TOP_GUARD_DP: Float = 24f

        fun bubbleBottomMarginDp(isCompact: Boolean): Float =
            if (isCompact) DEFAULT_COMPACT_BAR_CLEARANCE_DP else DEFAULT_ARC_HEIGHT_DP + DEFAULT_RELEASE_PAD_HEIGHT_DP

        fun shouldUseCompactBar(overlayHeightPx: Float, density: Float = 1f): Boolean =
            overlayHeightPx < MIN_ARC_OVERLAY_HEIGHT_DP * density

        /**
         * Computes either the full-screen 3-bubble wide arc layout (`EN` / `润` / `日`)
         * or the split-screen / short-height compact 3-button horizontal bar fallback.
         * Leaving the active zone cancels the voice session.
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

            val orbs = if (compact) {
                val cy = heightPx * 0.5f
                val step = widthPx / 3f
                listOf(
                    VoiceOrbSpec(VoiceOrbAction.TRANSLATE_LEFT, false, step * 0.5f, cy, normalRadius, 0f, leftMeta.mainLabel, leftMeta.subLabel),
                    VoiceOrbSpec(VoiceOrbAction.POLISH, false, step * 1.5f, cy, normalRadius, 0f, "润", "口语规范"),
                    VoiceOrbSpec(VoiceOrbAction.TRANSLATE_RIGHT, false, step * 2.5f, cy, normalRadius, 0f, rightMeta.mainLabel, rightMeta.subLabel),
                )
            } else {
                val resolvedArcH = arcHeightPx ?: (DEFAULT_ARC_HEIGHT_DP * density)
                val resolvedArcTop = arcTopPx ?: (heightPx - resolvedArcH - DEFAULT_RELEASE_PAD_HEIGHT_DP * density).coerceAtLeast(12f * density)
                // Wide balanced 3-orb triangle: outer pair lower, center polish elevated
                listOf(
                    VoiceOrbSpec(VoiceOrbAction.TRANSLATE_LEFT, false, widthPx * 0.18f, resolvedArcTop + resolvedArcH * 0.62f, normalRadius, 0f, leftMeta.mainLabel, leftMeta.subLabel),
                    VoiceOrbSpec(VoiceOrbAction.POLISH, false, widthPx * 0.50f, resolvedArcTop + resolvedArcH * 0.28f, normalRadius, 0f, "润", "口语规范"),
                    VoiceOrbSpec(VoiceOrbAction.TRANSLATE_RIGHT, false, widthPx * 0.82f, resolvedArcTop + resolvedArcH * 0.62f, normalRadius, 0f, rightMeta.mainLabel, rightMeta.subLabel),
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
 * Full-screen 4-bubble symmetric arc voice overlay with automatic compact 4-button bar fallback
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
    private var pinnedWidthPx: Int = 0
    private var pinnedHeightPx: Int = 0

    private var geometry: VoiceOrbGeometry = VoiceOrbGeometry.buildLayout(
        widthPx = resources.displayMetrics.widthPixels.toFloat(),
        heightPx = dp(320).toFloat(),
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

    private var currentPalette: VoiceOverlaySkinPalette = KeyboardSkinCatalog.CLOUD_MIST.voiceOverlay
    private var lastHighlightAction: VoiceOrbAction? = null
    private var lastHighlightLeftZone: Boolean = false
    private var highlightDirty: Boolean = true

    private val arcContainer: FrameLayout
    private val releasePad: LinearLayout
    private val releasePadLabel: TextView
    private val compactBar: LinearLayout
    private val orbViews = LinkedHashMap<VoiceOrbAction, Pair<TextView, TextView>>()
    private val orbContainers = LinkedHashMap<VoiceOrbAction, LinearLayout>()
    private val compactOrbViews = LinkedHashMap<VoiceOrbAction, Pair<TextView, TextView>>()
    private val compactOrbContainers = LinkedHashMap<VoiceOrbAction, LinearLayout>()

    init {
        visibility = View.GONE
        isClickable = true
        isFocusable = false
        clipChildren = false
        clipToPadding = false

        // Full 3-bubble wide arc container
        arcContainer = FrameLayout(context).apply {
            clipChildren = false
            clipToPadding = false
        }
        val orbSizePx = dp(VoiceOrbGeometry.ORB_DIAMETER_DP)
        val arcHeightDp = VoiceOrbGeometry.DEFAULT_ARC_HEIGHT_DP.roundToInt()
        for (spec in geometry.layout.orbs) {
            val (container, mainTv, subTv) = createOrbView(spec, isCompact = false)
            orbContainers[spec.action] = container
            orbViews[spec.action] = mainTv to subTv
            arcContainer.addView(container, LayoutParams(orbSizePx, orbSizePx))
        }
        addView(
            arcContainer,
            LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(arcHeightDp), Gravity.TOP).apply {
                topMargin = 0
            },
        )

        // Bottom release pad for full-screen mode
        releasePadLabel = TextView(context).apply {
            text = DEFAULT_PAD_HINT
            textSize = 12f
            gravity = Gravity.CENTER
            setTextColor(currentPalette.releasePadText)
        }
        releasePad = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            addView(releasePadLabel)
        }
        addView(
            releasePad,
            LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(98), Gravity.BOTTOM),
        )

        // Split-screen / short-height compact 3-button bar fallback
        compactBar = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            visibility = View.GONE
            clipChildren = false
            clipToPadding = false
            setPadding(dp(8), dp(6), dp(8), dp(6))
        }
        for (spec in geometry.layout.orbs) {
            val (container, mainTv, subTv) = createOrbView(spec, isCompact = true)
            compactOrbContainers[spec.action] = container
            compactOrbViews[spec.action] = mainTv to subTv
            compactBar.addView(
                container,
                LinearLayout.LayoutParams(0, dp(VoiceOrbGeometry.COMPACT_ORB_HEIGHT_DP), 1f).apply {
                    marginStart = dp(8)
                    marginEnd = dp(8)
                },
            )
        }
        addView(
            compactBar,
            LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.CENTER_VERTICAL),
        )

        applyLanguageLabels()
        applyPalette(currentPalette)
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        if (w > 0 && h > 0) {
            pinnedWidthPx = w
            pinnedHeightPx = h
            val layoutChanged = rebuildGeometry(w.toFloat(), h.toFloat())
            if (layoutChanged && isInLayout) {
                post { requestLayout() }
            }
        }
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

    fun applySkin(
        skin: KeyboardSkinSpec,
        customBgEnabled: Boolean = false,
        effectiveIsDark: Boolean = skin.isDark,
    ) {
        applyPalette(
            KeyboardSkinCatalog.resolveVoiceOverlayPalette(
                skin = skin,
                customBgEnabled = customBgEnabled,
                effectiveIsDark = effectiveIsDark,
            ),
        )
    }

    fun applyPalette(palette: VoiceOverlaySkinPalette) {
        currentPalette = palette
        highlightDirty = true
        background = if (palette.scrimColors.size >= 2) {
            GradientDrawable(
                GradientDrawable.Orientation.TOP_BOTTOM,
                palette.scrimColors.copyOf(),
            )
        } else {
            GradientDrawable().apply {
                setColor(palette.scrimColors.firstOrNull() ?: 0xD60C1018.toInt())
            }
        }
        compactBar.setBackgroundColor(palette.compactBarBg)
        updateReleasePadStyle(activeAction, leftZone = lastHighlightLeftZone)
        applyHighlight(activeAction, leftZone = lastHighlightLeftZone, force = true)
    }

    fun syncLanguages(prefs: TypeNeoPrefs) {
        syncLanguages(prefs.voiceLeftLang, prefs.voiceRightLang)
    }

    fun syncLanguages(leftLangCode: String, rightLangCode: String) {
        leftLang = leftLangCode
        rightLang = rightLangCode
        applyLanguageLabels()
        val w = width.takeIf { it > 0 } ?: pinnedWidthPx
        val h = height.takeIf { it > 0 } ?: pinnedHeightPx
        if (w > 0 && h > 0) {
            rebuildGeometry(w.toFloat(), h.toFloat())
        }
    }

    fun setCompactMode(compact: Boolean) {
        forceCompactMode = compact
        val w = width.takeIf { it > 0 } ?: pinnedWidthPx.takeIf { it > 0 } ?: resources.displayMetrics.widthPixels
        val h = height.takeIf { it > 0 } ?: pinnedHeightPx.takeIf { it > 0 } ?: dp(320)
        rebuildGeometry(w.toFloat(), h.toFloat())
    }

    fun showOverlay(minHeightPx: Int = 0, hostKeyboardHeightPx: Int = 0, hostWidthPx: Int = 0) {
        val targetW = hostWidthPx.takeIf { it > 0 }
            ?: width.takeIf { it > 0 }
            ?: pinnedWidthPx.takeIf { it > 0 }
            ?: resources.displayMetrics.widthPixels
        val targetH = hostKeyboardHeightPx.takeIf { it > 0 }
            ?: height.takeIf { it > 0 }
            ?: pinnedHeightPx.takeIf { it > 0 }
            ?: minHeightPx.takeIf { it > 0 }
            ?: dp(320)
        pinnedWidthPx = targetW
        pinnedHeightPx = targetH
        val lp = layoutParams
        if (lp != null) {
            lp.width = ViewGroup.LayoutParams.MATCH_PARENT
            lp.height = targetH
            if (lp is FrameLayout.LayoutParams) {
                lp.gravity = Gravity.BOTTOM
            }
            layoutParams = lp
        }
        rebuildGeometry(targetW.toFloat(), targetH.toFloat())
        isOverlayOpen = true
        activeAction = null
        minimumHeight = 0
        visibility = View.VISIBLE
        applyHighlight(null, leftZone = false, force = true)
        requestLayout()
        onOverlayStateChanged?.invoke(true)
    }

    fun hideOverlay() {
        isOverlayOpen = false
        activeAction = null
        minimumHeight = 0
        visibility = View.GONE
        val lp = layoutParams
        if (lp != null && lp.height != 0) {
            lp.height = 0
            layoutParams = lp
        }
        onOverlayStateChanged?.invoke(false)
    }

    fun updateLiveText(text: String, charCount: Int = text.length) {
        partialCharCount = charCount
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

    private fun rebuildGeometry(w: Float, h: Float): Boolean {
        if (w <= 0f || h <= 0f) return false
        geometry = VoiceOrbGeometry.buildLayout(
            widthPx = w,
            heightPx = h,
            density = density,
            leftLang = leftLang,
            rightLang = rightLang,
            forceCompact = forceCompactMode,
        )
        var changed = false
        isCompactRendered = geometry.layout.isCompactBar
        val arcVis = if (isCompactRendered) View.GONE else View.VISIBLE
        val compactVis = if (isCompactRendered) View.VISIBLE else View.GONE
        if (arcContainer.visibility != arcVis) {
            arcContainer.visibility = arcVis
            changed = true
        }
        if (releasePad.visibility != arcVis) {
            releasePad.visibility = arcVis
            changed = true
        }
        if (compactBar.visibility != compactVis) {
            compactBar.visibility = compactVis
            changed = true
        }

        if (!isCompactRendered) {
            val arcHeightDp = VoiceOrbGeometry.DEFAULT_ARC_HEIGHT_DP.roundToInt()
            val arcTop = (h - dp(arcHeightDp) - dp(98)).coerceAtLeast(dp(12).toFloat())
            val arcLp = arcContainer.layoutParams as LayoutParams
            val arcTopPx = arcTop.roundToInt()
            if (arcLp.topMargin != arcTopPx) {
                arcLp.topMargin = arcTopPx
                arcContainer.layoutParams = arcLp
                changed = true
            }
            val orbHalf = dp(VoiceOrbGeometry.ORB_DIAMETER_DP / 2)
            for (spec in geometry.layout.orbs) {
                val container = orbContainers[spec.action] ?: continue
                val lp = container.layoutParams as LayoutParams
                val targetLeft = (spec.cx - orbHalf).roundToInt()
                val targetTop = (spec.cy - arcTop - orbHalf).roundToInt()
                if (lp.leftMargin != targetLeft || lp.topMargin != targetTop) {
                    lp.leftMargin = targetLeft
                    lp.topMargin = targetTop
                    container.layoutParams = lp
                    changed = true
                }
            }
        }
        return changed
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

    private fun applyHighlight(action: VoiceOrbAction?, leftZone: Boolean, force: Boolean = false) {
        if (!force && !highlightDirty && action == lastHighlightAction && leftZone == lastHighlightLeftZone) {
            return
        }
        lastHighlightAction = action
        lastHighlightLeftZone = leftZone
        highlightDirty = false

        if (force) {
            applyOrbSetHighlight(orbContainers, orbViews, action, isCompact = false)
            applyOrbSetHighlight(compactOrbContainers, compactOrbViews, action, isCompact = true)
        } else if (isCompactRendered) {
            applyOrbSetHighlight(compactOrbContainers, compactOrbViews, action, isCompact = true)
        } else {
            applyOrbSetHighlight(orbContainers, orbViews, action, isCompact = false)
        }
        updateReleasePadStyle(action, leftZone)
    }

    private fun applyOrbSetHighlight(
        containers: Map<VoiceOrbAction, LinearLayout>,
        textMap: Map<VoiceOrbAction, Pair<TextView, TextView>>,
        action: VoiceOrbAction?,
        isCompact: Boolean,
    ) {
        val palette = currentPalette
        for ((orbAction, container) in containers) {
            val isHot = orbAction == action
            val isCancel = orbAction == VoiceOrbAction.CANCEL
            container.background = orbDrawable(isCancel = isCancel, isHot = isHot, isCompact = isCompact)
            container.scaleX = if (isHot) 1.18f else 1.0f
            container.scaleY = if (isHot) 1.18f else 1.0f
            container.elevation = if (isHot) dp(7).toFloat() else dp(3).toFloat()
            val (mainTv, subTv) = textMap[orbAction] ?: continue
            val mainColor = when {
                isHot && isCancel -> Color.WHITE
                isHot -> palette.orbActiveMainText
                else -> palette.orbMainText
            }
            val subColor = when {
                isHot && isCancel -> 0xEBFFFFFF.toInt()
                isHot -> palette.orbActiveSubText
                else -> palette.orbSubText
            }
            mainTv.setTextColor(mainColor)
            subTv.setTextColor(subColor)
        }
    }

    private fun updateReleasePadStyle(action: VoiceOrbAction?, leftZone: Boolean) {
        val palette = currentPalette
        val isCancelZone = leftZone || action == VoiceOrbAction.CANCEL
        val fillColor = if (isCancelZone) palette.cancelPadBg else palette.releasePadBg
        val borderColor = if (isCancelZone) palette.cancelPadBorder else palette.releasePadBorder
        releasePad.background = GradientDrawable().apply {
            setColor(fillColor)
            setStroke(dp(1), borderColor)
            cornerRadii = floatArrayOf(
                dp(34).toFloat(), dp(34).toFloat(),
                dp(34).toFloat(), dp(34).toFloat(),
                0f, 0f, 0f, 0f,
            )
        }
        val (hintText, hintColor) = when {
            isCancelZone -> "松手取消语音输入" to palette.cancelPadText
            action == VoiceOrbAction.POLISH -> "松手执行「智能润色」" to palette.accentText
            action == VoiceOrbAction.TRANSLATE_LEFT ->
                "松手执行「${VoiceLanguageMeta.resolve(leftLang).subLabel}」" to palette.accentText
            action == VoiceOrbAction.TRANSLATE_RIGHT ->
                "松手执行「${VoiceLanguageMeta.resolve(rightLang).subLabel}」" to palette.accentText
            else -> DEFAULT_PAD_HINT to palette.releasePadText
        }
        releasePadLabel.text = hintText
        releasePadLabel.setTextColor(hintColor)
    }

    private fun createOrbView(
        spec: VoiceOrbSpec,
        isCompact: Boolean = false,
    ): Triple<LinearLayout, TextView, TextView> {
        val palette = currentPalette
        val container = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            background = orbDrawable(isCancel = spec.isCancel, isHot = false, isCompact = isCompact)
            elevation = dp(3).toFloat()
        }
        val mainTv = TextView(context).apply {
            text = spec.mainLabel
            textSize = 16f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(palette.orbMainText)
            gravity = Gravity.CENTER
        }
        val subTv = TextView(context).apply {
            text = spec.subLabel
            textSize = 10.5f
            setTextColor(palette.orbSubText)
            gravity = Gravity.CENTER
        }
        container.addView(mainTv)
        container.addView(subTv)
        return Triple(container, mainTv, subTv)
    }

    private fun orbDrawable(
        isCancel: Boolean,
        isHot: Boolean,
        isCompact: Boolean = false,
    ): GradientDrawable {
        val palette = currentPalette
        val strokePx = (1.5f * density).roundToInt().coerceAtLeast(1)
        val drawable = if (!isCancel && isHot && palette.orbActiveBg != palette.orbActiveBgEnd) {
            GradientDrawable(
                GradientDrawable.Orientation.TL_BR,
                intArrayOf(palette.orbActiveBg, palette.orbActiveBgEnd),
            )
        } else {
            GradientDrawable().apply {
                setColor(
                    when {
                        isCancel && isHot -> palette.cancelActiveBg
                        isCancel -> palette.cancelBg
                        isHot -> palette.orbActiveBg
                        else -> palette.orbBg
                    },
                )
            }
        }
        if (isCompact) {
            drawable.shape = GradientDrawable.RECTANGLE
            drawable.cornerRadius = dp(22).toFloat()
        } else {
            drawable.shape = GradientDrawable.OVAL
        }
        drawable.setStroke(
            strokePx,
            when {
                isCancel && isHot -> palette.cancelActiveBorder
                isCancel -> palette.cancelBorder
                isHot -> palette.orbActiveBorder
                else -> palette.orbBorder
            },
        )
        return drawable
    }

    private fun dp(value: Int): Int = (value * density).roundToInt()

    private companion object {
        const val DEFAULT_PAD_HINT = "松手保留文字上屏（离开操作区自动取消）"
    }
}
