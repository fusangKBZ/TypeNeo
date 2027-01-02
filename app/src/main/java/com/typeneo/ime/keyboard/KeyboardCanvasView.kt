package com.typeneo.ime.keyboard

import android.content.Context
import android.graphics.Canvas
import android.graphics.LinearGradient
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Shader
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.AttributeSet
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.View
import com.typeneo.contracts.HandModePref
import com.typeneo.contracts.InputCapabilityPolicy
import com.typeneo.contracts.KeyboardHeightTier
import com.typeneo.contracts.LayoutPref
import com.typeneo.contracts.SubPanelId
import com.typeneo.contracts.SylRailPolicy
import com.typeneo.settings.KeyboardSkinCatalog
import com.typeneo.settings.KeyboardSkinSpec
import uniffi.rust_ime_core.SyllableOption
import kotlin.math.abs
import kotlin.math.roundToInt
import kotlin.math.truncate

enum class KeyboardMode {
    ZH_14,
    EN_26,
}

enum class EnShiftState {
    LOWER,
    SHIFT_ONCE,
    CAPS_LOCK,
}

/**
 * Pure-Kotlin English Shift state machine matching P0 Table 1.3:
 * - Single tap -> `SHIFT_ONCE`
 * - Consecutive double-tap (< 380 ms) OR long-press (>= 350 ms) -> `CAPS_LOCK`
 * - Any non-Shift key / box switch / Caps release resets `lastShiftTapMs = 0`
 * - `applyAutoCaps` strictly governed by `InputCapabilityPolicy.allowAutoCaps`
 */
class ShiftStateController(
    private val clockMs: () -> Long = { SystemClock.elapsedRealtime() },
) {
    var state: EnShiftState = EnShiftState.LOWER
        private set

    var lastShiftTapMs: Long = 0L
        private set

    private var longPressFired: Boolean = false

    fun onShiftDown() {
        longPressFired = false
    }

    fun onShiftLongPress(): EnShiftState {
        longPressFired = true
        state = EnShiftState.CAPS_LOCK
        lastShiftTapMs = 0L
        return state
    }

    fun onShiftUp(): EnShiftState {
        if (longPressFired) {
            longPressFired = false
            return state
        }
        val now = clockMs()
        state = when {
            state == EnShiftState.CAPS_LOCK -> {
                lastShiftTapMs = 0L
                EnShiftState.LOWER
            }
            lastShiftTapMs > 0L && (now - lastShiftTapMs) < DOUBLE_TAP_WINDOW_MS -> {
                lastShiftTapMs = 0L
                EnShiftState.CAPS_LOCK
            }
            state == EnShiftState.SHIFT_ONCE -> {
                lastShiftTapMs = now
                EnShiftState.LOWER
            }
            else -> {
                lastShiftTapMs = now
                EnShiftState.SHIFT_ONCE
            }
        }
        return state
    }

    fun onShiftCancel() {
        longPressFired = false
    }

    fun onNonShiftKeyPressed() {
        lastShiftTapMs = 0L
        if (state == EnShiftState.SHIFT_ONCE) {
            state = EnShiftState.LOWER
        }
    }

    fun onBoxSwitched() {
        state = EnShiftState.LOWER
        lastShiftTapMs = 0L
        longPressFired = false
    }

    fun applyAutoCaps(policy: InputCapabilityPolicy, cursorCapsMode: Int) {
        if (!policy.allowAutoCaps) {
            if (state == EnShiftState.SHIFT_ONCE) state = EnShiftState.LOWER
            return
        }
        if (cursorCapsMode != 0 && state == EnShiftState.LOWER) {
            state = EnShiftState.SHIFT_ONCE
        }
    }

    fun isUpper(): Boolean = state == EnShiftState.SHIFT_ONCE || state == EnShiftState.CAPS_LOCK

    companion object {
        const val DOUBLE_TAP_WINDOW_MS: Long = 380L
        const val LONG_PRESS_THRESHOLD_MS: Long = 350L
    }
}

/**
 * Pure-Kotlin mutually exclusive Spacebar gesture controller:
 * - Tap -> `onSpaceTap()`
 * - Horizontal drag (> swipeSlopPx) -> Grapheme cursor swipe (`onCursorSwipe(deltaSteps)`)
 * - Long-press (>= 200 ms) -> Voice overlay callbacks (`onVoiceStart` / `onVoiceMove` / `onVoiceEnd`)
 */
class SpaceGestureController(
    private val swipeSlopPx: Float,
    private val cursorStepPx: Float,
    private val allowVoiceProvider: () -> Boolean,
    private val isComposingProvider: () -> Boolean,
    private val onSpaceTap: () -> Unit,
    private val onCursorSwipe: (deltaSteps: Int) -> Unit,
    private val onVoiceStart: () -> Unit,
    private val onVoiceMove: (rawX: Float, rawY: Float) -> Unit,
    private val onVoiceEnd: (cancelled: Boolean) -> Unit,
) {
    private var startX = 0f
    private var swiping = false
    private var inVoice = false
    private var lastStep = 0
    private var active = false

    val isSwiping: Boolean get() = swiping
    val isInVoice: Boolean get() = inVoice

    fun onDown(x: Float) {
        active = true
        startX = x
        swiping = false
        inVoice = false
        lastStep = 0
    }

    fun onLongPressTimeout(): Boolean {
        if (!active || swiping || inVoice || isComposingProvider() || !allowVoiceProvider()) {
            return false
        }
        inVoice = true
        onVoiceStart()
        return true
    }

    fun onMove(x: Float, rawX: Float, rawY: Float): Boolean {
        if (!active) return false
        if (inVoice) {
            onVoiceMove(rawX, rawY)
            return true
        }
        val dx = x - startX
        if (isComposingProvider()) {
            // While composing, never swallow Space commit into cursor-swipe state.
            return false
        }
        if (!swiping && abs(dx) > swipeSlopPx) {
            swiping = true
        }
        if (swiping) {
            val step = truncate(dx / cursorStepPx).toInt()
            if (step != lastStep) {
                val delta = step - lastStep
                lastStep = step
                onCursorSwipe(delta)
            }
            return true
        }
        return false
    }

    fun onUp() {
        if (!active) return
        active = false
        when {
            inVoice -> {
                inVoice = false
                onVoiceEnd(false)
            }
            swiping -> Unit
            else -> onSpaceTap()
        }
    }

    fun onCancel() {
        if (!active) return
        active = false
        if (inVoice) {
            inVoice = false
            onVoiceEnd(true)
        }
    }
}

/**
 * Single-active-pointer multi-touch rollover tracker shared by [KeyboardCanvasView] and JVM tests.
 *
 * Guarantees:
 * - On `ACTION_POINTER_DOWN`, an interruptible prior key (letter/punct/idle Space) commits immediately
 *   using its OWN landing coordinates `(downX, downY)` before the new pointer takes ownership.
 * - On `ACTION_POINTER_UP` / `ACTION_UP`, ONLY the active pointer id may commit and clear state;
 *   lifting a non-active finger never steals coordinates or drops the currently held key.
 */
class MultiTouchPointerTracker<K : Any> {
    data class CommittedKey<K : Any>(val key: K, val downX: Float, val downY: Float)

    data class PointerDownOutcome<K : Any>(
        val committedPrior: CommittedKey<K>?,
        val secondAccepted: Boolean,
    )

    var activePointerId: Int = -1
        private set
    var activeKey: K? = null
        private set
    var downX: Float = 0f
        private set
    var downY: Float = 0f
        private set

    fun onDown(pointerId: Int, x: Float, y: Float, hitKey: K?) {
        activePointerId = pointerId
        activeKey = hitKey
        downX = x
        downY = y
    }

    fun onPointerDown(
        pointerId: Int,
        x: Float,
        y: Float,
        hitKey: K?,
        canInterruptActive: (K) -> Boolean,
    ): PointerDownOutcome<K> {
        val prev = activeKey
        if (prev != null) {
            if (!canInterruptActive(prev)) {
                return PointerDownOutcome(committedPrior = null, secondAccepted = false)
            }
            val committed = CommittedKey(prev, downX, downY)
            activePointerId = pointerId
            activeKey = hitKey
            downX = x
            downY = y
            return PointerDownOutcome(committedPrior = committed, secondAccepted = true)
        }
        activePointerId = pointerId
        activeKey = hitKey
        downX = x
        downY = y
        return PointerDownOutcome(committedPrior = null, secondAccepted = true)
    }

    fun onPointerUp(pointerId: Int): CommittedKey<K>? {
        if (pointerId != activePointerId) {
            return null
        }
        val key = activeKey
        val committed = key?.let { CommittedKey(it, downX, downY) }
        activePointerId = -1
        activeKey = null
        return committed
    }

    fun onCancel(): K? {
        val prev = activeKey
        activePointerId = -1
        activeKey = null
        return prev
    }
}

/**
 * Pure-Kotlin Backspace gesture controller with a SINGLE terminal gesture invariant:
 * - Left swipe (< -leftClearPx) while composing -> `CLEARED` (saves undo snapshot, clears composing only)
 * - Left swipe while idle -> `CANCELLED` (never bulk-deletes host draft!)
 * - Right swipe (> +rightCancelPx) after `CLEARED` -> `CANCELLED` (restores undo snapshot)
 * - Releasing after `CLEARED` or `CANCELLED` NEVER triggers a single backspace tap!
 */
class BackspaceGestureController(
    private val leftClearPx: Float,
    private val rightCancelPx: Float,
    private val upClearAllPx: Float = 96f,
    private val isComposingProvider: () -> Boolean,
    private val onBackspaceTap: () -> Unit,
    private val onClearComposing: () -> Unit,
    private val onUndoClear: () -> Unit,
    private val onIdleLeftSwipeBlocked: () -> Unit,
    private val onClearAllPreviewChanged: (armed: Boolean) -> Unit = {},
    private val onClearAllHostText: () -> Unit = {},
) {
    enum class Terminal {
        NONE,
        CLEARED,
        CANCELLED,
        SWIPE_UP_ARMED,
        REPEATING,
    }

    var terminal: Terminal = Terminal.NONE
        private set

    private var startX = 0f
    private var startY = 0f
    private var active = false
    private var previewArmed = false

    fun onDown(x: Float, y: Float = 0f) {
        active = true
        startX = x
        startY = y
        terminal = Terminal.NONE
        setPreviewArmed(false)
    }

    fun onMove(x: Float, y: Float = startY) {
        if (!active) return
        val dx = x - startX
        val dy = y - startY
        if (terminal == Terminal.REPEATING) {
            return
        }
        if (terminal == Terminal.NONE && kotlin.math.abs(dy) > kotlin.math.abs(dx) && dy < -upClearAllPx) {
            terminal = Terminal.SWIPE_UP_ARMED
            setPreviewArmed(true)
            return
        }
        if (terminal == Terminal.SWIPE_UP_ARMED) {
            if (dy > -upClearAllPx * 0.5f) {
                terminal = Terminal.NONE
                setPreviewArmed(false)
            }
            return
        }
        if (dx < -leftClearPx && terminal == Terminal.NONE && kotlin.math.abs(dx) >= kotlin.math.abs(dy)) {
            if (isComposingProvider()) {
                terminal = Terminal.CLEARED
                onClearComposing()
            } else {
                terminal = Terminal.CANCELLED
                onIdleLeftSwipeBlocked()
            }
        } else if (dx > rightCancelPx && terminal == Terminal.CLEARED) {
            terminal = Terminal.CANCELLED
            onUndoClear()
        }
    }

    fun onRepeatTick(): Boolean {
        if (!active || terminal == Terminal.CLEARED || terminal == Terminal.CANCELLED || terminal == Terminal.SWIPE_UP_ARMED) {
            return false
        }
        terminal = Terminal.REPEATING
        onBackspaceTap()
        return true
    }

    fun onUp() {
        if (!active) return
        active = false
        val t = terminal
        setPreviewArmed(false)
        when (t) {
            Terminal.NONE -> onBackspaceTap()
            Terminal.SWIPE_UP_ARMED -> onClearAllHostText()
            Terminal.CLEARED, Terminal.CANCELLED, Terminal.REPEATING -> Unit
        }
    }

    fun onCancel() {
        active = false
        terminal = Terminal.CANCELLED
        setPreviewArmed(false)
    }

    private fun setPreviewArmed(armed: Boolean) {
        if (previewArmed != armed) {
            previewArmed = armed
            onClearAllPreviewChanged(armed)
        }
    }
}

/**
 * Pure-Kotlin geometry for the floating swipe-up preview bubble so the user's upward-sliding
 * thumb never covers the previewed symbol (e.g. swiping up on `。` to reveal `.`).
 * - Swipe gestures lift the bubble 52dp above `minOf(anchorTopY, pointerY)` and follow the finger.
 * - Top-row keys that hit the top ceiling (`4dp`) deterministically dodge laterally away from the thumb.
 * - Regular `EN_26` tap previews stay anchored cleanly above the key with zero lateral jump.
 */
data class SwipeBubblePlacement(
    val x: Float,
    val y: Float,
    val dodgedLaterally: Boolean,
)

object SwipeBubbleGeometry {
    const val THUMB_CLEARANCE_DP: Float = 52f
    const val TAP_CLEARANCE_DP: Float = 6f
    const val MIN_TOP_MARGIN_DP: Float = 4f
    const val SIDE_MARGIN_DP: Float = 6f
    const val LATERAL_DODGE_DP: Float = 56f

    fun computePosition(
        kbdTopPx: Float,
        anchorCenterX: Float,
        anchorTopY: Float,
        pointerX: Float,
        pointerY: Float,
        bubbleWidthPx: Float,
        bubbleHeightPx: Float,
        containerWidthPx: Float,
        density: Float,
        isSwipeGesture: Boolean,
    ): SwipeBubblePlacement {
        val safeDensity = if (density.isFinite() && density > 0f) density else 1f
        val sideMargin = SIDE_MARGIN_DP * safeDensity
        val minTop = MIN_TOP_MARGIN_DP * safeDensity
        val maxLeft = (containerWidthPx - bubbleWidthPx - sideMargin).coerceAtLeast(sideMargin)
        val centeredX = (anchorCenterX - bubbleWidthPx * 0.5f).coerceIn(sideMargin, maxLeft)

        if (!isSwipeGesture) {
            val tapY = (kbdTopPx + anchorTopY - bubbleHeightPx - TAP_CLEARANCE_DP * safeDensity)
                .coerceAtLeast(minTop)
            return SwipeBubblePlacement(x = centeredX, y = tapY, dodgedLaterally = false)
        }

        val refY = minOf(anchorTopY, pointerY)
        val rawY = kbdTopPx + refY - bubbleHeightPx - THUMB_CLEARANCE_DP * safeDensity
        if (rawY < minTop) {
            val dodgePx = LATERAL_DODGE_DP * safeDensity
            val dodgedX = if (pointerX <= containerWidthPx * 0.5f) {
                pointerX + dodgePx
            } else {
                pointerX - bubbleWidthPx - dodgePx
            }.coerceIn(sideMargin, maxLeft)
            return SwipeBubblePlacement(x = dodgedX, y = minTop, dodgedLaterally = true)
        }
        return SwipeBubblePlacement(x = centeredX, y = rawY, dodgedLaterally = false)
    }
}

interface SwipeBubbleOverlay {
    fun showSwipeBubble(
        text: String,
        anchorCenterX: Float,
        anchorTopY: Float,
        pointerX: Float = anchorCenterX,
        pointerY: Float = anchorTopY,
        isSwipeGesture: Boolean = false,
    )
    fun hideSwipeBubble()
}

interface KeyboardEventListener {
    fun onSoftKeyDown()
    fun onSoftKeyUpOrCancel()
    fun onZh14LetterKey(keyId: String, normX: Float, normY: Float)
    fun onEn26LetterKey(ch: String)
    fun onPunctuationKey(text: String)
    fun onSwipeUpSymbol(symbol: String)
    fun onSpaceTap()
    fun onSpaceCursorSwipe(deltaSteps: Int)
    fun onVoiceStart()
    fun onVoiceMove(rawX: Float, rawY: Float)
    fun onVoiceEnd(cancelled: Boolean)
    fun onBackspaceTap()
    fun onBackspaceClearComposing()
    fun onBackspaceUndoClear()
    fun onIdleLeftSwipeBlocked()
    fun onBackspaceClearAllHostText() {}
    fun onToggleLanguage()
    fun onLangToggleSwipeUpClipboard() {}
    fun onOpenSubPanel(panelId: SubPanelId)
    fun onEnterOrResetKey()
    fun onEnterSwipeUpSend() {}
    fun onEnterSwipeLeftNewline() {}
    fun onSyllableRailSelected(code: String)
    fun onShiftStateChanged(state: EnShiftState)
}

/**
 * Custom Canvas-drawn dual-mode keyboard (`STANDARD_14` / `LOW_CONFLICT_14` + `EN_26`).
 * - Height tiers: 240 / 268 / 296 dp (total height incl. 42dp topbar + 1dp hairline + 6dp bottom padding).
 * - Always-reserved 52dp syllable rail width in `ALWAYS_RESERVED` mode guarantees zero key center shift.
 * - Outer floating layer callback (`SwipeBubbleOverlay`) prevents Row-1 swipe-up bubble clipping.
 */
class KeyboardCanvasView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0,
) : View(context, attrs, defStyleAttr) {

    sealed class KeyKind {
        data class Zh14Letter(val keyId: String, val left: String, val right: String, val swipeUp: String) : KeyKind() {
            val upperLeft: String = left.uppercase()
            val upperRight: String = right.uppercase()
            val pairLabel: String = if (right.isEmpty()) upperLeft else "$upperLeft $upperRight"
            val hintLeft: String = XIAOHE_LETTER_HINTS[left.lowercase()].orEmpty()
            val hintRight: String = if (right.isEmpty()) "" else XIAOHE_LETTER_HINTS[right.lowercase()].orEmpty()
        }
        data class En26Letter(val ch: String, val swipeUp: String) : KeyKind() {
            val upperCh: String = ch.uppercase()
            val lowerCh: String = ch.lowercase()
        }
        data class Punct(val label: String, val swipeUp: String? = null) : KeyKind()
        data object Shift : KeyKind()
        data object Backspace : KeyKind()
        data object Space : KeyKind()
        data object LangToggle : KeyKind()
        data class Panel(val label: String, val panelId: SubPanelId) : KeyKind()
        data object Enter : KeyKind()
    }

    data class DrawnKey(
        val rect: RectF,
        val kind: KeyKind,
        val row: Int,
        val isFn: Boolean = false,
        val weight: Float = 1f,
    )

    private data class SylHit(val rect: RectF, val option: SyllableOption)

    var listener: KeyboardEventListener? = null
    var swipeBubbleOverlay: SwipeBubbleOverlay? = null
    var onKeyTouchFeedback: ((com.typeneo.ime.panels.KeyFeedbackKind) -> Unit)? = null

    var showShuangpinHints: Boolean = false
        set(value) {
            if (field != value) {
                field = value
                invalidate()
            }
        }

    var mode: KeyboardMode = KeyboardMode.ZH_14
        set(value) {
            if (field != value) {
                field = value
                clearTransientTouchState()
                rebuildLayout()
                invalidate()
            }
        }

    var layoutPref: LayoutPref = LayoutPref.STANDARD_14
        set(value) {
            if (field != value) {
                field = value
                rebuildLayout()
                invalidate()
            }
        }

    var sylRailPolicy: SylRailPolicy = SylRailPolicy.ALWAYS_RESERVED
        set(value) {
            if (field != value) {
                field = value
                rebuildLayout()
                invalidate()
            }
        }

    var handMode: HandModePref = HandModePref.OFF
        set(value) {
            if (field != value) {
                field = value
                rebuildLayout()
                invalidate()
            }
        }

    var heightTier: KeyboardHeightTier = KeyboardHeightTier.STANDARD
        set(value) {
            if (field != value) {
                field = value
                requestLayout()
            }
        }

    var isLandscapeMode: Boolean = false
        set(value) {
            if (field != value) {
                field = value
                requestLayout()
                rebuildLayout()
                invalidate()
            }
        }

    var screenHeightDp: Int = 0
        set(value) {
            if (field != value) {
                field = value
                requestLayout()
                rebuildLayout()
                invalidate()
            }
        }

    var isDark: Boolean = false
        set(value) {
            if (field != value) {
                field = value
                invalidate()
            }
        }

    var skin: KeyboardSkinSpec = KeyboardSkinCatalog.CLOUD_MIST
        set(value) {
            if (field.id != value.id) {
                field = value
                cachedEnterGradSkinId = null
                invalidate()
            }
        }

    var useTransparentBackdrop: Boolean = false
        set(value) {
            if (field != value) {
                field = value
                invalidate()
            }
        }

    var keyOpacity: Float = 1.0f
        set(value) {
            val clamped = value.coerceIn(KeyboardSkinCatalog.MIN_KEY_OPACITY, KeyboardSkinCatalog.MAX_KEY_OPACITY)
            if (field != clamped) {
                field = clamped
                invalidate()
            }
        }

    var customBgActive: Boolean = false
        set(value) {
            if (field != value) {
                field = value
                invalidate()
            }
        }

    var effectiveIsDark: Boolean = false
        set(value) {
            if (field != value) {
                field = value
                invalidate()
            }
        }

    internal var invalidateCountForTest: Int = 0
    internal var syllableRebuildCountForTest: Int = 0

    var keyFontScale: Float = 1.0f
        set(value) {
            val coerced = value.coerceIn(0.8f, 1.35f)
            if (field == coerced) return
            field = coerced
            invalidateCountForTest++
            invalidate()
        }

    var isComposing: Boolean = false
        set(value) {
            if (field != value) {
                field = value
                invalidateCountForTest++
                invalidate()
            }
        }

    var enterLabel: String = "换行"
        set(value) {
            if (field == value) return
            field = value
            invalidateCountForTest++
            invalidate()
        }

    var allowVoice: Boolean = true

    var syllableOptions: List<SyllableOption> = emptyList()
        set(value) {
            if (field == value) return
            field = value
            syllableRebuildCountForTest++
            rebuildSyllableHits()
            invalidateCountForTest++
            invalidate()
        }

    val shiftController = ShiftStateController()

    private val density = resources.displayMetrics.density
    private val mainHandler = Handler(Looper.getMainLooper())

    private val keys = ArrayList<DrawnKey>(36)
    private val sylHits = ArrayList<SylHit>(16)
    private val railRect = RectF()
    private var showRail = false

    private val pointerTracker = MultiTouchPointerTracker<DrawnKey>()
    private var activeKey: DrawnKey? = null
    private var activePointerId: Int = -1
    private var downX = 0f
    private var downY = 0f
    private var lastMoveX = 0f
    private var lastMoveY = 0f
    private var swipedUpSymbol: String? = null
    private var shiftLongPressRunnable: Runnable? = null
    private var spaceLongPressRunnable: Runnable? = null
    private var enLetterLongPressRunnable: Runnable? = null
    private var enLetterLongPressArmed: Boolean = false
    private var backspaceRepeatRunnable: Runnable? = null
    private var backspaceDownTsMs: Long = 0L
    private var activeBackspaceKey: DrawnKey? = null

    private val spaceGesture by lazy {
        SpaceGestureController(
            swipeSlopPx = 16f * density,
            cursorStepPx = 12f * density,
            allowVoiceProvider = { allowVoice },
            isComposingProvider = { isComposing },
            onSpaceTap = { listener?.onSpaceTap() },
            onCursorSwipe = { delta ->
                runCatching { performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK) }
                listener?.onSpaceCursorSwipe(delta)
            },
            onVoiceStart = { listener?.onVoiceStart() },
            onVoiceMove = { rx, ry -> listener?.onVoiceMove(rx, ry) },
            onVoiceEnd = { cancelled -> listener?.onVoiceEnd(cancelled) },
        )
    }

    private val backspaceGesture by lazy {
        BackspaceGestureController(
            leftClearPx = 28f * density,
            rightCancelPx = 10f * density,
            upClearAllPx = 32f * density,
            isComposingProvider = { isComposing },
            onBackspaceTap = { listener?.onBackspaceTap() },
            onClearComposing = { listener?.onBackspaceClearComposing() },
            onUndoClear = { listener?.onBackspaceUndoClear() },
            onIdleLeftSwipeBlocked = { listener?.onIdleLeftSwipeBlocked() },
            onClearAllPreviewChanged = { armed ->
                val bk = activeBackspaceKey
                if (armed && bk != null) {
                    runCatching { performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK) }
                    swipeBubbleOverlay?.showSwipeBubble(
                        text = "清空全部",
                        anchorCenterX = bk.rect.centerX(),
                        anchorTopY = bk.rect.top,
                        pointerX = lastMoveX,
                        pointerY = lastMoveY,
                        isSwipeGesture = true,
                    )
                } else {
                    swipeBubbleOverlay?.hideSwipeBubble()
                }
            },
            onClearAllHostText = { listener?.onBackspaceClearAllHostText() },
        )
    }

    private fun drawFittedSubHint(canvas: Canvas, text: String, cx: Float, baselineY: Float, maxWidthPx: Float, baseSizePx: Float, color: Int) {
        if (text.isEmpty()) return
        subPaint.color = color
        subPaint.alpha = 210
        subPaint.textSize = baseSizePx
        val measured = subPaint.measureText(text)
        if (measured > maxWidthPx && measured > 0f) {
            subPaint.textSize = (baseSizePx * (maxWidthPx / measured)).coerceAtLeast(6f * density)
        }
        canvas.drawText(text, cx, baselineY, subPaint)
        subPaint.alpha = 255
    }

    private val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val keyPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val keyStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = (1.1f * density).coerceAtLeast(1f)
    }
    private val prismaticMatrix = Matrix()
    private val prismaticShader = LinearGradient(
        0f, 0f, 1f, 1f,
        KeyboardSkinCatalog.PRISMATIC_SPECTRUM_COLORS,
        null,
        Shader.TileMode.CLAMP,
    )
    private val prismaticStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = (1.35f * density).coerceAtLeast(1.2f)
        shader = prismaticShader
    }
    private val shadowPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { textAlign = Paint.Align.CENTER }
    private val subPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { textAlign = Paint.Align.CENTER }
    private val accentPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val enterGradPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val sparkleFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val sparkleLinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
    private var cachedEnterGradSkinId: String? = null
    private var cachedEnterGradLeft: Float = -1f
    private var cachedEnterGradTop: Float = -1f
    private var cachedEnterGradRight: Float = -1f
    private var cachedEnterGradBottom: Float = -1f
    private var cachedEnterGradShader: LinearGradient? = null
    private val iconStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }
    private val iconFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    init {
        isClickable = true
        isFocusable = false
        clipToOutline = false
    }

    fun getKeyAreaHeightPx(): Int = keyAreaHeightPx(heightTier, density, isLandscapeMode, screenHeightDp)

    fun getLetterKeyCenterX(keyId: String): Float {
        val k = keys.firstOrNull {
            (it.kind is KeyKind.Zh14Letter && it.kind.keyId == keyId) ||
                (it.kind is KeyKind.En26Letter && it.kind.ch.equals(keyId, ignoreCase = true))
        }
        return k?.rect?.centerX() ?: -1f
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val w = MeasureSpec.getSize(widthMeasureSpec)
        val desiredH = getKeyAreaHeightPx()
        val h = resolveSize(desiredH, heightMeasureSpec)
        setMeasuredDimension(w, h)
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        rebuildLayout()
    }

    private fun rebuildLayout() {
        keys.clear()
        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 0f || h <= 0f) return

        val estRowH = (h - 6f * density - 18f * density) / 4f
        val isCompact = estRowH < 36f * density
        val padH = 4f * density
        val padTop = (if (isCompact) 2f else 4f) * density
        val padBottom = 2f * density
        val gapX = (if (isCompact) 4f else 5f) * density
        val gapY = (if (isCompact) 3f else 6f) * density

        val innerWidth = when (handMode) {
            HandModePref.OFF -> w
            HandModePref.LEFT, HandModePref.RIGHT -> w * 0.84f
        }
        val innerLeft = when (handMode) {
            HandModePref.RIGHT -> w - innerWidth
            else -> 0f
        }

        // Main keyboard syllable rail ONLY renders in ALWAYS_RESERVED mode (never shifts mid-typing!).
        // In EXPAND_ONLY mode, the side syllable rail appears only when the user manually expands candidates.
        showRail = mode == KeyboardMode.ZH_14 && sylRailPolicy == SylRailPolicy.ALWAYS_RESERVED
        val railW = if (showRail) SYL_RAIL_WIDTH_DP * density else 0f
        val railGap = if (showRail) 5f * density else 0f

        if (showRail) {
            railRect.set(innerLeft + padH, padTop, innerLeft + padH + railW, h - padBottom)
            rebuildSyllableHits()
        } else {
            railRect.setEmpty()
            sylHits.clear()
        }

        val gridLeft = innerLeft + padH + railW + railGap
        val gridRight = innerLeft + innerWidth - padH
        val gridW = (gridRight - gridLeft).coerceAtLeast(1f)
        val gridH = (h - padTop - padBottom).coerceAtLeast(1f)
        val rowH = (gridH - gapY * 3f) / 4f

        if (mode == KeyboardMode.ZH_14) {
            buildZh14Keys(gridLeft, gridW, padTop, rowH, gapX, gapY)
        } else {
            buildEn26Keys(gridLeft, gridW, padTop, rowH, gapX, gapY)
        }
    }

    private fun buildZh14Keys(
        gridLeft: Float,
        gridW: Float,
        padTop: Float,
        rowH: Float,
        gapX: Float,
        gapY: Float,
    ) {
        val isLow = layoutPref == LayoutPref.LOW_CONFLICT_14
        val r1 = listOf(
            KeyKind.Zh14Letter("QW", "q", "w", "1"),
            KeyKind.Zh14Letter("ER", "e", "r", "2"),
            KeyKind.Zh14Letter("TY", "t", "y", "3"),
            KeyKind.Zh14Letter("UI", "u", "i", "4"),
            KeyKind.Zh14Letter("OP", "o", "p", "5"),
        )
        val r2 = if (isLow) {
            listOf(
                KeyKind.Zh14Letter("AS", "a", "s", "6"),
                KeyKind.Zh14Letter("DG", "d", "g", "7"),
                KeyKind.Zh14Letter("FH", "f", "h", "8"),
                KeyKind.Zh14Letter("JK", "j", "k", "9"),
                KeyKind.Zh14Letter("L", "l", "", "0"),
            )
        } else {
            listOf(
                KeyKind.Zh14Letter("AS", "a", "s", "6"),
                KeyKind.Zh14Letter("DF", "d", "f", "7"),
                KeyKind.Zh14Letter("GH", "g", "h", "8"),
                KeyKind.Zh14Letter("JK", "j", "k", "9"),
                KeyKind.Zh14Letter("L", "l", "", "0"),
            )
        }
        val r3 = listOf(
            Triple(KeyKind.Punct("、", swipeUp = "“”"), 0.86f, true),
            Triple(KeyKind.Zh14Letter("ZX", "z", "x", "—"), 1.0f, false),
            Triple(KeyKind.Zh14Letter("CV", "c", "v", "!"), 1.0f, false),
            Triple(KeyKind.Zh14Letter("BN", "b", "n", "@"), 1.0f, false),
            Triple(KeyKind.Zh14Letter("M", "m", "", "?"), 1.0f, false),
            Triple(KeyKind.Backspace, 0.95f, true),
        )
        val r4 = buildBottomRowSpecs()

        layoutRow(0, r1.map { Triple(it, 1f, false) }, gridLeft, gridW, padTop, rowH, gapX, gapY)
        layoutRow(1, r2.map { Triple(it, 1f, false) }, gridLeft, gridW, padTop, rowH, gapX, gapY)
        layoutRow(2, r3, gridLeft, gridW, padTop, rowH, gapX, gapY)
        layoutRow(3, r4, gridLeft, gridW, padTop, rowH, gapX, gapY)
    }

    private fun buildEn26Keys(
        gridLeft: Float,
        gridW: Float,
        padTop: Float,
        rowH: Float,
        gapX: Float,
        gapY: Float,
    ) {
        val enGapX = 4f * density
        val r1 = listOf(
            "q" to "1", "w" to "2", "e" to "3", "r" to "4", "t" to "5",
            "y" to "6", "u" to "7", "i" to "8", "o" to "9", "p" to "0",
        )
        val r2 = listOf(
            "a" to "@", "s" to "#", "d" to "$", "f" to "%", "g" to "&",
            "h" to "*", "j" to "+", "k" to "(", "l" to ")",
        )
        val r3 = listOf(
            "z" to "_", "x" to "-", "c" to "\"", "v" to "'", "b" to ":",
            "n" to ";", "m" to "!",
        )

        layoutRow(0, r1.map { Triple(KeyKind.En26Letter(it.first, it.second), 1f, false) }, gridLeft, gridW, padTop, rowH, enGapX, gapY)
        val midInset = gridW * 0.045f
        layoutRow(
            1,
            r2.map { Triple(KeyKind.En26Letter(it.first, it.second), 1f, false) },
            gridLeft + midInset,
            gridW - midInset * 2f,
            padTop,
            rowH,
            enGapX,
            gapY,
        )
        val r3Specs = ArrayList<Triple<KeyKind, Float, Boolean>>(9)
        r3Specs.add(Triple(KeyKind.Shift, 1.45f, true))
        r3.forEach { r3Specs.add(Triple(KeyKind.En26Letter(it.first, it.second), 1f, false)) }
        r3Specs.add(Triple(KeyKind.Backspace, 1.45f, true))
        layoutRow(2, r3Specs, gridLeft, gridW, padTop, rowH, enGapX, gapY)
        layoutRow(3, buildBottomRowSpecs(), gridLeft, gridW, padTop, rowH, enGapX, gapY)
    }

    private fun buildBottomRowSpecs(): List<Triple<KeyKind, Float, Boolean>> {
        val isEn = mode == KeyboardMode.EN_26
        return listOf(
            Triple(KeyKind.Panel("符", SubPanelId.SYMBOLS), 0.86f, true),
            Triple(KeyKind.Panel("123", SubPanelId.NUMPAD_123), 0.88f, true),
            Triple(KeyKind.Punct(if (isEn) "," else "，", swipeUp = if (isEn) null else "；"), 0.72f, false),
            Triple(KeyKind.Space, 1.98f, false),
            Triple(KeyKind.Punct(if (isEn) "." else "。", swipeUp = if (isEn) null else "."), 0.72f, false),
            Triple(KeyKind.LangToggle, 0.88f, true),
            Triple(KeyKind.Enter, 1.42f, true),
        )
    }

    private fun layoutRow(
        row: Int,
        specs: List<Triple<KeyKind, Float, Boolean>>,
        left: Float,
        width: Float,
        padTop: Float,
        rowH: Float,
        gapX: Float,
        gapY: Float,
    ) {
        val totalWeight = specs.sumOf { it.second.toDouble() }.toFloat()
        val usableW = (width - gapX * (specs.size - 1)).coerceAtLeast(1f)
        val top = padTop + row * (rowH + gapY)
        var x = left
        specs.forEach { (kind, weight, isFn) ->
            val kw = usableW * (weight / totalWeight)
            keys.add(DrawnKey(RectF(x, top, x + kw, top + rowH), kind, row, isFn, weight))
            x += kw + gapX
        }
    }

    private fun rebuildSyllableHits() {
        sylHits.clear()
        if (!showRail || railRect.isEmpty || syllableOptions.isEmpty()) return
        val pad = 3f * density
        val itemH = (if (railRect.height() < 140f * density) 20f else 26f) * density
        var y = railRect.top + pad
        for (opt in syllableOptions) {
            if (y + itemH > railRect.bottom - pad) break
            sylHits.add(SylHit(RectF(railRect.left + pad, y, railRect.right - pad, y + itemH), opt))
            y += itemH + 3f * density
        }
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val useCustom = customBgActive
        val darkTextMode = if (useCustom) !effectiveIsDark else !skin.isDark
        val bgColor = if (useCustom) {
            if (effectiveIsDark) 0xFF161920.toInt() else 0xFFEBEEF2.toInt()
        } else {
            skin.bgColors.firstOrNull() ?: 0xFFEEF1F5.toInt()
        }
        val baseRailColor = if (useCustom) {
            if (effectiveIsDark) 0xFF1D212A.toInt() else 0xFFF4F6F8.toInt()
        } else {
            skin.railBg
        }
        val baseKeyNormal = if (useCustom) {
            if (effectiveIsDark) 0xFF202633.toInt() else 0xFFFFFFFF.toInt()
        } else {
            skin.keyNormal
        }
        val baseKeyFn = if (useCustom) {
            if (effectiveIsDark) 0xFF171B24.toInt() else 0xFFE3E7EE.toInt()
        } else {
            skin.keyFn
        }
        val baseKeyPress = if (useCustom) {
            if (effectiveIsDark) 0xFF343C4D.toInt() else 0xFFE2E6EC.toInt()
        } else {
            skin.keyPress
        }
        val baseKeyFnPress = if (useCustom) {
            if (effectiveIsDark) 0xFF262D3B.toInt() else 0xFFC8CDD6.toInt()
        } else {
            skin.keyFnPress
        }
        val keyStrokeColor = if (useCustom) {
            if (effectiveIsDark) 0x33FFFFFF else 0x33000000
        } else {
            skin.keyStroke
        }
        val keyFnStrokeColor = if (useCustom) {
            if (effectiveIsDark) 0x26FFFFFF else 0x2E000000
        } else {
            skin.keyFnStroke
        }
        val textColor = if (useCustom) {
            if (effectiveIsDark) 0xFFF4F7FC.toInt() else 0xFF1A1D22.toInt()
        } else {
            skin.textColor
        }
        val subColor = if (useCustom) {
            if (effectiveIsDark) 0xFFB0BACB.toInt() else 0xFF5F6876.toInt()
        } else {
            skin.subColor
        }
        val hintColor = if (useCustom) {
            if (effectiveIsDark) 0xFF82B8FF.toInt() else 0xFF2B6FD6.toInt()
        } else {
            skin.hintColor
        }
        val accent = if (useCustom) {
            if (effectiveIsDark) 0xFF4C94FF.toInt() else 0xFF2B7BF4.toInt()
        } else {
            skin.accent
        }
        val accentEnd = if (useCustom) accent else skin.accentEnd
        val accentPressed = if (useCustom) {
            if (effectiveIsDark) 0xFF3A7FE6.toInt() else 0xFF1D64D8.toInt()
        } else {
            skin.accentPressed
        }
        val accentSoft = if (useCustom) {
            if (effectiveIsDark) 0x404C94FF else 0x2E2B7BF4
        } else {
            skin.accentSoft
        }
        val shadowColor = if (useCustom) {
            if (effectiveIsDark) 0x40000000 else 0x1F000000
        } else {
            skin.shadowColor
        }

        val railColor = KeyboardSkinCatalog.applyAlpha(baseRailColor, keyOpacity)
        val keyNormal = KeyboardSkinCatalog.applyAlpha(baseKeyNormal, keyOpacity)
        val keyFn = KeyboardSkinCatalog.applyAlpha(baseKeyFn, keyOpacity)
        val keyPress = KeyboardSkinCatalog.applyAlpha(baseKeyPress, keyOpacity.coerceAtLeast(0.75f))
        val keyFnPress = KeyboardSkinCatalog.applyAlpha(baseKeyFnPress, keyOpacity.coerceAtLeast(0.75f))
        val keyShadow = KeyboardSkinCatalog.applyAlpha(shadowColor, keyOpacity.coerceAtLeast(0.35f))

        if (!useTransparentBackdrop) {
            bgPaint.color = bgColor
            canvas.drawRect(0f, 0f, width.toFloat(), height.toFloat(), bgPaint)
        }

        val rowHeightSample = keys.firstOrNull()?.rect?.height() ?: (48f * density)
        val isCompactLayout = rowHeightSample < 36f * density
        val cornerRDp = if (isCompactLayout) 5f else 7f
        val cornerR = cornerRDp * density
        val sylInnerR = KeyboardSkinCatalog.computeConcentricRadiusDp(
            outerRadiusDp = cornerRDp,
            borderWidthDp = 0f,
            paddingDp = 3f,
            minRadiusDp = 3f,
        ) * density
        val isObsidianPrismatic = !useCustom && skin.id == KeyboardSkinCatalog.ID_OBSIDIAN_NIGHT
        val onAccentColor = if (isObsidianPrismatic) 0xFF090B10.toInt() else 0xFFFFFFFF.toInt()
        val needsTextHalo = useCustom || keyOpacity < 0.92f
        val textHaloColor = if (darkTextMode) 0xB8FFFFFF.toInt() else 0xC4000000.toInt()
        val haloRadius = 1.6f * density
        val haloDy = 0.4f * density
        applyTextHalo(needsTextHalo, haloRadius, haloDy, textHaloColor)
        if (showRail) {
            keyPaint.color = railColor
            canvas.drawRoundRect(railRect, cornerR, cornerR, keyPaint)
            if (sylHits.isEmpty()) {
                subPaint.color = subColor
                subPaint.alpha = 180
                subPaint.textSize = minOf(10f * density, (railRect.height() * 0.14f).coerceAtLeast(6f * density))
                canvas.drawText("拼音", railRect.centerX(), railRect.centerY() - 3f * density, subPaint)
                canvas.drawText("筛选", railRect.centerX(), railRect.centerY() + 10f * density, subPaint)
                subPaint.alpha = 255
            } else {
                for (hit in sylHits) {
                    keyPaint.color = if (hit.option.isLocked) accent else keyNormal
                    canvas.drawRoundRect(hit.rect, sylInnerR, sylInnerR, keyPaint)
                    applyTextHalo(needsTextHalo && !hit.option.isLocked, haloRadius, haloDy, textHaloColor)
                    textPaint.color = if (hit.option.isLocked) onAccentColor else textColor
                    textPaint.textSize = minOf(11.5f * density, hit.rect.height() * 0.56f)
                    canvas.drawText(
                        hit.option.displayPinyin,
                        hit.rect.centerX(),
                        hit.rect.centerY() + textPaint.textSize * 0.35f,
                        textPaint,
                    )
                }
                applyTextHalo(needsTextHalo, haloRadius, haloDy, textHaloColor)
            }
        }

        val isUpper = shiftController.isUpper()
        for (k in keys) {
            val pressed = k === activeKey
            val rect = k.rect

            shadowPaint.color = keyShadow
            canvas.drawRoundRect(
                rect.left, rect.top + density, rect.right, rect.bottom + density,
                cornerR, cornerR, shadowPaint,
            )

            val isAccentEnter = k.kind is KeyKind.Enter && !isComposing
            if (isAccentEnter && isObsidianPrismatic) {
                keyPaint.color = if (pressed) 0xFF252B3E.toInt() else 0xFF181C28.toInt()
                canvas.drawRoundRect(rect, cornerR, cornerR, keyPaint)
            } else if (isAccentEnter && !pressed && accentEnd != accent) {
                if (cachedEnterGradSkinId != skin.id ||
                    cachedEnterGradLeft != rect.left ||
                    cachedEnterGradTop != rect.top ||
                    cachedEnterGradRight != rect.right ||
                    cachedEnterGradBottom != rect.bottom ||
                    cachedEnterGradShader == null
                ) {
                    cachedEnterGradSkinId = skin.id
                    cachedEnterGradLeft = rect.left
                    cachedEnterGradTop = rect.top
                    cachedEnterGradRight = rect.right
                    cachedEnterGradBottom = rect.bottom
                    cachedEnterGradShader = LinearGradient(
                        rect.left, rect.top, rect.right, rect.bottom,
                        accent, accentEnd, Shader.TileMode.CLAMP,
                    )
                }
                enterGradPaint.shader = cachedEnterGradShader
                canvas.drawRoundRect(rect, cornerR, cornerR, enterGradPaint)
            } else {
                keyPaint.color = when {
                    isAccentEnter -> accentPressed
                    k.kind is KeyKind.Enter && isComposing -> if (pressed) keyFnPress else accentSoft
                    k.kind is KeyKind.Shift && shiftController.state == EnShiftState.CAPS_LOCK -> accent
                    k.kind is KeyKind.Shift && shiftController.state == EnShiftState.SHIFT_ONCE -> accentSoft
                    pressed && k.isFn -> keyFnPress
                    pressed -> keyPress
                    k.isFn -> keyFn
                    else -> keyNormal
                }
                canvas.drawRoundRect(rect, cornerR, cornerR, keyPaint)
            }

            val usePrismaticRim = isObsidianPrismatic && (isAccentEnter || pressed)
            if (usePrismaticRim) {
                prismaticMatrix.setScale(rect.width().coerceAtLeast(1f), rect.height().coerceAtLeast(1f))
                prismaticMatrix.postTranslate(rect.left, rect.top)
                prismaticShader.setLocalMatrix(prismaticMatrix)
                prismaticStrokePaint.strokeWidth = (if (isAccentEnter) 1.4f else 1.2f) * density
                canvas.drawRoundRect(rect, cornerR, cornerR, prismaticStrokePaint)
            } else {
                val strokeCol = when {
                    isAccentEnter -> if (accentEnd != accent) 0x55FFFFFF else 0
                    k.isFn -> keyFnStrokeColor
                    else -> keyStrokeColor
                }
                if (strokeCol != 0) {
                    keyStrokePaint.color = strokeCol
                    canvas.drawRoundRect(rect, cornerR, cornerR, keyStrokePaint)
                }
            }

            val cx = rect.centerX()
            val cy = rect.centerY()
            val rh = rect.height()
            val compactRow = rh < 36f * density
            when (val kind = k.kind) {
                is KeyKind.Zh14Letter -> {
                    if (showShuangpinHints) {
                        val compactHints = rh < 34f * density
                        if (compactHints) {
                            if (rh >= 28f * density) {
                                subPaint.color = subColor
                                subPaint.alpha = 150
                                subPaint.textSize = minOf(7f * density, rh * 0.22f)
                                subPaint.textAlign = Paint.Align.RIGHT
                                canvas.drawText(kind.swipeUp, rect.right - 3f * density, rect.top + rh * 0.24f, subPaint)
                                subPaint.textAlign = Paint.Align.CENTER
                                subPaint.alpha = 255
                            }
                        } else {
                            subPaint.color = subColor
                            subPaint.alpha = 155
                            subPaint.textSize = minOf(8f * density * keyFontScale, rh * 0.24f)
                            canvas.drawText(kind.swipeUp, cx, rect.top + 9.5f * density, subPaint)
                            subPaint.alpha = 255
                        }

                        val letterSize = minOf(14.5f * density * keyFontScale, rh * 0.44f)
                        val hintSize = minOf(8.2f * density * keyFontScale.coerceAtMost(1.08f), rh * 0.26f)
                        val letterBaseline = if (compactHints) rect.top + rh * 0.50f else cy + 2.5f * density
                        val hintBaseline = if (compactHints) rect.bottom - rh * 0.11f else rect.bottom - 4.5f * density

                        textPaint.color = textColor
                        textPaint.textSize = letterSize
                        if (kind.right.isEmpty()) {
                            canvas.drawText(kind.upperLeft, cx, letterBaseline, textPaint)
                            drawFittedSubHint(canvas, kind.hintLeft, cx, hintBaseline, rect.width() * 0.86f, hintSize, hintColor)
                        } else {
                            val lx = rect.left + rect.width() * 0.27f
                            val rx = rect.left + rect.width() * 0.73f
                            val maxColW = rect.width() * 0.45f
                            canvas.drawText(kind.upperLeft, lx, letterBaseline, textPaint)
                            canvas.drawText(kind.upperRight, rx, letterBaseline, textPaint)
                            drawFittedSubHint(canvas, kind.hintLeft, lx, hintBaseline, maxColW, hintSize, hintColor)
                            drawFittedSubHint(canvas, kind.hintRight, rx, hintBaseline, maxColW, hintSize, hintColor)
                        }
                    } else if (compactRow) {
                        subPaint.color = subColor
                        subPaint.textSize = minOf(8f * density, rh * 0.25f)
                        subPaint.textAlign = Paint.Align.RIGHT
                        canvas.drawText(kind.swipeUp, rect.right - 3f * density, rect.top + rh * 0.28f, subPaint)
                        subPaint.textAlign = Paint.Align.CENTER

                        textPaint.color = textColor
                        textPaint.textSize = minOf(16.5f * density * keyFontScale, rh * 0.52f)
                        canvas.drawText(kind.pairLabel, cx, cy + textPaint.textSize * 0.34f, textPaint)
                    } else {
                        subPaint.color = subColor
                        subPaint.textSize = 9.5f * density * keyFontScale
                        canvas.drawText(kind.swipeUp, cx, rect.top + 11f * density, subPaint)

                        textPaint.color = textColor
                        textPaint.textSize = 16.5f * density * keyFontScale
                        canvas.drawText(kind.pairLabel, cx, cy + 7.5f * density, textPaint)
                    }
                }

                is KeyKind.En26Letter -> {
                    subPaint.color = subColor
                    subPaint.alpha = 199
                    subPaint.textSize = minOf(8.5f * density * keyFontScale, rh * 0.26f)
                    subPaint.textAlign = Paint.Align.RIGHT
                    val subY = if (compactRow) rect.top + rh * 0.28f else rect.top + 10f * density
                    canvas.drawText(kind.swipeUp, rect.right - 3.5f * density, subY, subPaint)
                    subPaint.textAlign = Paint.Align.CENTER
                    subPaint.alpha = 255

                    val ch = if (isUpper) kind.upperCh else kind.lowerCh
                    textPaint.color = textColor
                    textPaint.textSize = minOf(18.5f * density * keyFontScale, rh * 0.48f)
                    val mainY = if (compactRow) cy + textPaint.textSize * 0.36f else cy + 8f * density
                    canvas.drawText(ch, cx, mainY, textPaint)
                }

                is KeyKind.Punct -> {
                    if (kind.swipeUp != null) {
                        subPaint.color = subColor
                        subPaint.alpha = 200
                        if (compactRow) {
                            subPaint.textSize = minOf(8f * density, rh * 0.25f)
                            subPaint.textAlign = Paint.Align.RIGHT
                            canvas.drawText(kind.swipeUp, rect.right - 3f * density, rect.top + rh * 0.28f, subPaint)
                            subPaint.textAlign = Paint.Align.CENTER
                        } else {
                            subPaint.textSize = 9.5f * density * keyFontScale
                            canvas.drawText(kind.swipeUp, cx, rect.top + 11f * density, subPaint)
                        }
                        subPaint.alpha = 255
                    }
                    textPaint.color = textColor
                    val isDunhao = kind.label == "、"
                    val basePunctSp = if (isDunhao) 19f else 16f
                    val prevBoldPunct = textPaint.isFakeBoldText
                    if (isDunhao) textPaint.isFakeBoldText = true
                    textPaint.textSize = minOf(basePunctSp * density * keyFontScale, rh * (if (isDunhao) 0.56f else 0.48f))
                    val punctY = if (compactRow) {
                        cy + textPaint.textSize * 0.34f
                    } else {
                        cy + (if (kind.swipeUp != null) 7.5f else 5.5f) * density
                    }
                    canvas.drawText(kind.label, cx, punctY, textPaint)
                    textPaint.isFakeBoldText = prevBoldPunct
                }

                is KeyKind.Shift -> {
                    val shiftColor = when (shiftController.state) {
                        EnShiftState.CAPS_LOCK -> onAccentColor
                        EnShiftState.SHIFT_ONCE -> accent
                        EnShiftState.LOWER -> textColor
                    }
                    val filled = shiftController.state == EnShiftState.CAPS_LOCK
                    val shiftOffsetY = if (filled) -minOf(2.5f * density, rh * 0.08f) else 0f
                    drawShiftIcon(canvas, cx, cy + shiftOffsetY, minOf(18f * density, rh * 0.56f), shiftColor, filled)
                    if (filled) {
                        accentPaint.color = onAccentColor
                        val barBottom = rect.bottom - minOf(5f * density, rh * 0.12f)
                        val barH = minOf(2.5f * density, rh * 0.08f)
                        canvas.drawRoundRect(
                            cx - 7f * density, barBottom - barH,
                            cx + 7f * density, barBottom,
                            density, density, accentPaint,
                        )
                    }
                }

                is KeyKind.Backspace -> {
                    drawBackspaceIcon(canvas, cx + 0.8f * density, cy, minOf(20f * density, rh * 0.56f), textColor)
                }

                is KeyKind.Space -> {
                    val spaceColor = if (darkTextMode) {
                        (textColor and 0x00FFFFFF) or (176 shl 24)
                    } else {
                        (textColor and 0x00FFFFFF) or (186 shl 24)
                    }
                    when {
                        mode == KeyboardMode.EN_26 -> {
                            textPaint.color = spaceColor
                            textPaint.textSize = minOf(10.5f * density * keyFontScale, rh * 0.42f)
                            canvas.drawText("English", cx, cy + if (compactRow) rh * 0.05f else 1f * density, textPaint)
                        }

                        allowVoice -> {
                            drawMicIcon(
                                canvas,
                                cx,
                                cy - if (compactRow) rh * 0.12f else 3.5f * density,
                                minOf(14f * density, rh * 0.50f),
                                spaceColor,
                            )
                        }

                        else -> {
                            textPaint.color = spaceColor
                            textPaint.textSize = minOf(10.5f * density * keyFontScale, rh * 0.42f)
                            canvas.drawText("空格", cx, cy + if (compactRow) rh * 0.05f else 1f * density, textPaint)
                        }
                    }
                    accentPaint.color = if (!useCustom && skin.spaceSparkleColor != 0) accent else spaceColor
                    val barTop = cy + if (compactRow) rh * 0.22f else 5.5f * density
                    val barBottom = cy + if (compactRow) rh * 0.29f else 7.5f * density
                    canvas.drawRoundRect(
                        cx - 12f * density, barTop,
                        cx + 12f * density, barBottom,
                        density, density, accentPaint,
                    )
                    if (!useCustom && skin.enterSparkleKind != 0 && skin.spaceSparkleColor != 0) {
                        val spX = cx + 20f * density
                        val spY = (barTop + barBottom) * 0.5f
                        if (skin.enterSparkleKind == 1) {
                            SkinSparkleDrawer.drawEightRayStarburst(
                                canvas, spX, spY, 3.8f * density, skin.spaceSparkleColor, sparkleFillPaint, sparkleLinePaint,
                            )
                        } else {
                            SkinSparkleDrawer.drawFourPointStar(
                                canvas, spX, spY, 4.8f * density, skin.spaceSparkleColor, sparkleFillPaint,
                            )
                        }
                    }
                }

                is KeyKind.LangToggle -> {
                    if (!compactRow) {
                        subPaint.color = subColor
                        subPaint.alpha = 190
                        subPaint.textSize = minOf(8f * density * keyFontScale, rh * 0.23f)
                        canvas.drawText("剪贴板", cx, rect.top + 10.5f * density, subPaint)
                        subPaint.alpha = 255
                    }
                    val primaryPart = if (mode == KeyboardMode.ZH_14) "中" else "中/"
                    val secondPart = if (mode == KeyboardMode.ZH_14) "/英" else "英"
                    val isZh = mode == KeyboardMode.ZH_14
                    textPaint.textSize = minOf(13f * density * keyFontScale, rh * 0.48f)
                    textPaint.textAlign = Paint.Align.LEFT
                    val w1 = textPaint.measureText(primaryPart)
                    val w2 = textPaint.measureText(secondPart)
                    val startX = cx - (w1 + w2) * 0.5f
                    val baseY = if (compactRow) cy + textPaint.textSize * 0.35f else cy + 7f * density

                    textPaint.color = if (isZh) textColor else (textColor and 0x00FFFFFF) or (115 shl 24)
                    canvas.drawText(primaryPart, startX, baseY, textPaint)
                    textPaint.color = if (isZh) (textColor and 0x00FFFFFF) or (115 shl 24) else textColor
                    canvas.drawText(secondPart, startX + w1, baseY, textPaint)
                    textPaint.textAlign = Paint.Align.CENTER
                }

                is KeyKind.Panel -> {
                    textPaint.color = textColor
                    textPaint.textSize = minOf(13f * density * keyFontScale, rh * 0.48f)
                    val baseY = if (compactRow) cy + textPaint.textSize * 0.35f else cy + 4.5f * density
                    canvas.drawText(kind.label, cx, baseY, textPaint)
                }

                is KeyKind.Enter -> {
                    val prevBold = textPaint.isFakeBoldText
                    textPaint.isFakeBoldText = true
                    if (!isComposing) applyTextHalo(false, haloRadius, haloDy, textHaloColor)
                    if (isComposing) {
                        textPaint.color = accent
                        textPaint.textSize = minOf(14f * density * keyFontScale, rh * 0.48f)
                        val baseY = if (compactRow) cy + textPaint.textSize * 0.35f else cy + 5f * density
                        canvas.drawText("重输", cx, baseY, textPaint)
                    } else if (enterLabel == "↵") {
                        drawReturnIcon(canvas, cx, cy, minOf(26f * density, rh * 0.56f), 0xFFFFFFFF.toInt())
                    } else {
                        textPaint.color = 0xFFFFFFFF.toInt()
                        textPaint.textSize = minOf(15f * density * keyFontScale, rh * 0.48f)
                        val baseY = if (compactRow) cy + textPaint.textSize * 0.35f else cy + 5.2f * density
                        canvas.drawText(enterLabel, cx, baseY, textPaint)
                    }
                    if (!compactRow && !isComposing && enterLabel != "发送") {
                        subPaint.color = 0xB8FFFFFF.toInt()
                        subPaint.textSize = 8.5f * density * keyFontScale
                        subPaint.textAlign = Paint.Align.RIGHT
                        canvas.drawText("发送", rect.right - 5f * density, rect.top + 11f * density, subPaint)
                        subPaint.textAlign = Paint.Align.CENTER
                        subPaint.alpha = 255
                    }
                    if (!useCustom && !isComposing && !compactRow && skin.enterSparkleKind != 0) {
                        val spX = rect.left + 9f * density
                        val spY = rect.top + 9f * density
                        if (skin.enterSparkleKind == 1) {
                            SkinSparkleDrawer.drawEightRayStarburst(
                                canvas, spX, spY, 4.2f * density, 0xE8FFFFFF.toInt(), sparkleFillPaint, sparkleLinePaint,
                            )
                        } else {
                            SkinSparkleDrawer.drawFourPointStar(
                                canvas, spX, spY, 5.2f * density, 0xF0FFFFFF.toInt(), sparkleFillPaint,
                            )
                        }
                    }
                    textPaint.isFakeBoldText = prevBold
                    applyTextHalo(needsTextHalo, haloRadius, haloDy, textHaloColor)
                }
            }
        }
        applyTextHalo(false, haloRadius, haloDy, textHaloColor)
    }

    private fun applyTextHalo(enable: Boolean, radius: Float, dy: Float, color: Int) {
        if (enable) {
            textPaint.setShadowLayer(radius, 0f, dy, color)
            subPaint.setShadowLayer(radius * 0.85f, 0f, dy, color)
        } else {
            textPaint.clearShadowLayer()
            subPaint.clearShadowLayer()
        }
    }

    private val iconPath = Path()
    private val iconRectF = RectF()
    private val iconArcRectF = RectF()

    private fun drawReturnIcon(canvas: Canvas, cx: Float, cy: Float, size: Float, color: Int) {
        val s = size / 24f
        val prevWidth = iconStrokePaint.strokeWidth
        val prevCap = iconStrokePaint.strokeCap
        val prevJoin = iconStrokePaint.strokeJoin
        iconStrokePaint.color = color
        iconStrokePaint.strokeWidth = 2.6f
        iconStrokePaint.strokeCap = Paint.Cap.ROUND
        iconStrokePaint.strokeJoin = Paint.Join.ROUND
        canvas.save()
        canvas.translate(cx - size * 0.5f, cy - size * 0.5f)
        canvas.scale(s, s)
        iconPath.reset()
        iconPath.moveTo(20f, 6f)
        iconPath.lineTo(20f, 13f)
        iconPath.quadTo(20f, 15f, 18f, 15f)
        iconPath.lineTo(5f, 15f)
        iconPath.moveTo(10f, 10f)
        iconPath.lineTo(4.5f, 15f)
        iconPath.lineTo(10f, 20f)
        canvas.drawPath(iconPath, iconStrokePaint)
        canvas.restore()
        iconStrokePaint.strokeWidth = prevWidth
        iconStrokePaint.strokeCap = prevCap
        iconStrokePaint.strokeJoin = prevJoin
    }

    private fun drawBackspaceIcon(canvas: Canvas, cx: Float, cy: Float, size: Float, color: Int) {
        val s = size / 24f
        iconStrokePaint.color = color
        iconStrokePaint.strokeWidth = 1.9f
        canvas.save()
        canvas.translate(cx - size * 0.5f, cy - size * 0.5f)
        canvas.scale(s, s)
        iconPath.reset()
        iconPath.moveTo(21f, 5f)
        iconPath.lineTo(9f, 5f)
        iconPath.lineTo(2f, 12f)
        iconPath.lineTo(9f, 19f)
        iconPath.lineTo(21f, 19f)
        iconPath.cubicTo(21.55f, 19f, 22f, 18.55f, 22f, 18f)
        iconPath.lineTo(22f, 6f)
        iconPath.cubicTo(22f, 5.45f, 21.55f, 5f, 21f, 5f)
        iconPath.close()
        canvas.drawPath(iconPath, iconStrokePaint)
        canvas.drawLine(17f, 9f, 11f, 15f, iconStrokePaint)
        canvas.drawLine(11f, 9f, 17f, 15f, iconStrokePaint)
        canvas.restore()
    }

    private fun drawShiftIcon(canvas: Canvas, cx: Float, cy: Float, size: Float, color: Int, filled: Boolean) {
        val s = size / 24f
        canvas.save()
        canvas.translate(cx - size * 0.5f, cy - size * 0.5f)
        canvas.scale(s, s)
        iconPath.reset()
        iconPath.moveTo(12f, 4f)
        iconPath.lineTo(4f, 13f)
        iconPath.lineTo(8.5f, 13f)
        iconPath.lineTo(8.5f, 19f)
        iconPath.lineTo(15.5f, 19f)
        iconPath.lineTo(15.5f, 13f)
        iconPath.lineTo(20f, 13f)
        iconPath.close()
        if (filled) {
            iconFillPaint.color = color
            canvas.drawPath(iconPath, iconFillPaint)
        }
        iconStrokePaint.color = color
        iconStrokePaint.strokeWidth = 2f
        canvas.drawPath(iconPath, iconStrokePaint)
        canvas.restore()
    }

    private fun drawMicIcon(canvas: Canvas, cx: Float, cy: Float, size: Float, color: Int) {
        val s = size / 24f
        iconStrokePaint.color = color
        iconStrokePaint.strokeWidth = 2f
        canvas.save()
        canvas.translate(cx - size * 0.5f, cy - size * 0.5f)
        canvas.scale(s, s)
        iconRectF.set(9f, 2f, 15f, 14f)
        canvas.drawRoundRect(iconRectF, 3f, 3f, iconStrokePaint)
        iconPath.reset()
        iconArcRectF.set(5f, 3f, 19f, 17f)
        iconPath.arcTo(iconArcRectF, 0f, 180f, true)
        canvas.drawPath(iconPath, iconStrokePaint)
        canvas.drawLine(12f, 17f, 12f, 22f, iconStrokePaint)
        canvas.restore()
    }

    private fun canInterruptHeldKey(key: DrawnKey): Boolean = when (key.kind) {
        is KeyKind.Space -> !spaceGesture.isInVoice && !spaceGesture.isSwiping
        is KeyKind.Backspace -> backspaceGesture.terminal == BackspaceGestureController.Terminal.NONE
        is KeyKind.Shift -> false
        else -> true
    }

    private fun beginKeyPress(key: DrawnKey, x: Float, y: Float) {
        val fbKind = when (key.kind) {
            is KeyKind.Zh14Letter,
            is KeyKind.En26Letter,
            is KeyKind.Punct,
            -> com.typeneo.ime.panels.KeyFeedbackKind.LETTER
            else -> com.typeneo.ime.panels.KeyFeedbackKind.MODIFIER
        }
        onKeyTouchFeedback?.invoke(fbKind)
        listener?.onSoftKeyDown()

        when (key.kind) {
            is KeyKind.En26Letter -> {
                enLetterLongPressArmed = false
                cancelEnLetterLongPressTimer()
                val ch = resolveEn26LetterOutput(
                    rawLetter = key.kind.ch,
                    shiftState = shiftController.state,
                    isLongPress = false,
                )
                swipeBubbleOverlay?.showSwipeBubble(
                    text = ch,
                    anchorCenterX = key.rect.centerX(),
                    anchorTopY = key.rect.top,
                    pointerX = x,
                    pointerY = y,
                    isSwipeGesture = false,
                )
                val targetKey = key
                val r = Runnable {
                    enLetterLongPressRunnable = null
                    if (activeKey === targetKey && swipedUpSymbol == null) {
                        enLetterLongPressArmed = true
                        runCatching { performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK) }
                        val inverted = resolveEn26LetterOutput(
                            rawLetter = targetKey.kind.ch,
                            shiftState = shiftController.state,
                            isLongPress = true,
                        )
                        swipeBubbleOverlay?.showSwipeBubble(
                            text = inverted,
                            anchorCenterX = targetKey.rect.centerX(),
                            anchorTopY = targetKey.rect.top,
                            pointerX = lastMoveX,
                            pointerY = lastMoveY,
                            isSwipeGesture = true,
                        )
                    }
                }
                enLetterLongPressRunnable = r
                mainHandler.postDelayed(r, EN_LETTER_LONG_PRESS_MS)
            }

            is KeyKind.Space -> {
                spaceGesture.onDown(x)
                val r = Runnable { spaceGesture.onLongPressTimeout() }
                spaceLongPressRunnable = r
                mainHandler.postDelayed(r, SpaceGestureController_LONG_PRESS_MS)
            }

            is KeyKind.Backspace -> {
                activeBackspaceKey = key
                backspaceDownTsMs = android.os.SystemClock.uptimeMillis()
                backspaceGesture.onDown(x, y)
                scheduleBackspaceRepeat(initialDelayMs = 380L)
            }

            is KeyKind.Shift -> {
                shiftController.onShiftDown()
                val r = Runnable {
                    val next = shiftController.onShiftLongPress()
                    listener?.onShiftStateChanged(next)
                    invalidate()
                }
                shiftLongPressRunnable = r
                mainHandler.postDelayed(r, ShiftStateController.LONG_PRESS_THRESHOLD_MS)
            }

            else -> Unit
        }
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        val action = event.actionMasked

        when (action) {
            MotionEvent.ACTION_DOWN -> {
                val idx = event.actionIndex
                val pid = event.getPointerId(idx)
                val x = event.getX(idx)
                val y = event.getY(idx)
                swipedUpSymbol = null
                enterSwipeDir = null

                // Check syllable rail first (zero dead-zone along Y)
                if (showRail && railRect.contains(x, y)) {
                    swipeBubbleOverlay?.hideSwipeBubble()
                    val hitIdx = resolveNearestSyllableHitIndex(y, sylHits.map { it.rect.top to it.rect.bottom })
                    if (hitIdx in sylHits.indices) {
                        listener?.onSyllableRailSelected(sylHits[hitIdx].option.code)
                    }
                    return true
                }

                val hitKey = findNearestKey(x, y)
                pointerTracker.onDown(pid, x, y, hitKey)
                activePointerId = pointerTracker.activePointerId
                activeKey = hitKey
                downX = x
                downY = y
                lastMoveX = x
                lastMoveY = y
                if (hitKey == null) {
                    swipeBubbleOverlay?.hideSwipeBubble()
                    return true
                }

                beginKeyPress(hitKey, x, y)
                invalidate()
                return true
            }

            MotionEvent.ACTION_POINTER_DOWN -> {
                val idx = event.actionIndex
                val pid = event.getPointerId(idx)
                val px = event.getX(idx)
                val py = event.getY(idx)

                val currentHeld = pointerTracker.activeKey
                if (currentHeld != null && !canInterruptHeldKey(currentHeld)) {
                    return true
                }
                if (showRail && railRect.contains(px, py)) {
                    val hitIdx = resolveNearestSyllableHitIndex(py, sylHits.map { it.rect.top to it.rect.bottom })
                    if (hitIdx in sylHits.indices) {
                        listener?.onSyllableRailSelected(sylHits[hitIdx].option.code)
                    }
                    return true
                }

                val hitKey = findNearestKey(px, py)
                val outcome = pointerTracker.onPointerDown(pid, px, py, hitKey, ::canInterruptHeldKey)
                if (!outcome.secondAccepted) {
                    return true
                }
                outcome.committedPrior?.let { prior ->
                    cancelTimers()
                    swipeBubbleOverlay?.hideSwipeBubble()
                    activeBackspaceKey = null
                    dispatchKeyUp(prior.key, prior.downX, prior.downY)
                    listener?.onSoftKeyUpOrCancel()
                }
                activePointerId = pointerTracker.activePointerId
                activeKey = hitKey
                downX = px
                downY = py
                lastMoveX = px
                lastMoveY = py
                swipedUpSymbol = null
                enterSwipeDir = null
                if (hitKey != null) {
                    beginKeyPress(hitKey, px, py)
                }
                invalidate()
                return true
            }

            MotionEvent.ACTION_MOVE -> {
                val pid = pointerTracker.activePointerId
                if (pid < 0) return true
                val idx = event.findPointerIndex(pid)
                if (idx < 0) return true
                val mx = event.getX(idx)
                val my = event.getY(idx)
                lastMoveX = mx
                lastMoveY = my
                val key = pointerTracker.activeKey ?: return true
                when (key.kind) {
                    is KeyKind.Space -> {
                        val moved = spaceGesture.onMove(mx, mx, my)
                        if (moved) cancelSpaceTimer()
                    }

                    is KeyKind.Backspace -> {
                        if (kotlin.math.hypot(mx - pointerTracker.downX, my - pointerTracker.downY) > 14f * density) {
                            cancelBackspaceTimer()
                        }
                        backspaceGesture.onMove(mx, my)
                        if (backspaceGesture.terminal == BackspaceGestureController.Terminal.SWIPE_UP_ARMED) {
                            swipeBubbleOverlay?.showSwipeBubble(
                                text = "清空全部",
                                anchorCenterX = key.rect.centerX(),
                                anchorTopY = key.rect.top,
                                pointerX = mx,
                                pointerY = my,
                                isSwipeGesture = true,
                            )
                        }
                        if (backspaceGesture.terminal != BackspaceGestureController.Terminal.NONE &&
                            backspaceGesture.terminal != BackspaceGestureController.Terminal.REPEATING
                        ) {
                            cancelBackspaceTimer()
                        }
                    }

                    is KeyKind.Zh14Letter -> handleSwipeUpPreview(key, mx, my, key.kind.swipeUp)
                    is KeyKind.En26Letter -> {
                        if (!enLetterLongPressArmed &&
                            kotlin.math.hypot(mx - pointerTracker.downX, my - pointerTracker.downY) > 16f * density
                        ) {
                            cancelEnLetterLongPressTimer()
                        }
                        handleSwipeUpPreview(key, mx, my, key.kind.swipeUp)
                    }
                    is KeyKind.Punct -> key.kind.swipeUp?.let { handleSwipeUpPreview(key, mx, my, it) }
                    is KeyKind.LangToggle -> handleSwipeUpPreview(key, mx, my, "剪贴板")
                    is KeyKind.Enter -> handleEnterSwipePreview(key, mx, my)
                    else -> Unit
                }
                return true
            }

            MotionEvent.ACTION_POINTER_UP -> {
                val idx = event.actionIndex
                val pid = event.getPointerId(idx)
                val committed = pointerTracker.onPointerUp(pid) ?: return true
                activeKey = null
                activeBackspaceKey = null
                activePointerId = -1
                cancelTimers()
                swipeBubbleOverlay?.hideSwipeBubble()
                dispatchKeyUp(committed.key, committed.downX, committed.downY)
                enterSwipeDir = null
                listener?.onSoftKeyUpOrCancel()
                invalidate()
                return true
            }

            MotionEvent.ACTION_UP -> {
                val idx = event.actionIndex
                val pid = event.getPointerId(idx)
                val committed = pointerTracker.onPointerUp(pid)
                activeKey = null
                activeBackspaceKey = null
                activePointerId = -1
                cancelTimers()
                swipeBubbleOverlay?.hideSwipeBubble()

                if (committed != null) {
                    dispatchKeyUp(committed.key, committed.downX, committed.downY)
                }
                enterSwipeDir = null
                listener?.onSoftKeyUpOrCancel()
                invalidate()
                return true
            }

            MotionEvent.ACTION_CANCEL -> {
                val key = pointerTracker.onCancel()
                activeKey = null
                activeBackspaceKey = null
                activePointerId = -1
                swipedUpSymbol = null
                enLetterLongPressArmed = false
                enterSwipeDir = null
                cancelTimers()
                swipeBubbleOverlay?.hideSwipeBubble()
                when (key?.kind) {
                    is KeyKind.Space -> {
                        runCatching { android.util.Log.i("TypeNeo", "KeyboardCanvasView ACTION_CANCEL on Space") }
                        spaceGesture.onCancel()
                    }
                    is KeyKind.Backspace -> backspaceGesture.onCancel()
                    is KeyKind.Shift -> shiftController.onShiftCancel()
                    else -> Unit
                }
                listener?.onSoftKeyUpOrCancel()
                invalidate()
                return true
            }
        }
        return super.onTouchEvent(event)
    }

    private enum class EnterSwipeDir { UP, LEFT }
    private var enterSwipeDir: EnterSwipeDir? = null

    private fun handleEnterSwipePreview(key: DrawnKey, x: Float, y: Float) {
        val dyUp = pointerTracker.downY - y
        val dxLeft = pointerTracker.downX - x
        val absDx = kotlin.math.abs(x - pointerTracker.downX)
        val absDy = kotlin.math.abs(y - pointerTracker.downY)
        val threshold = 26f * density
        val reset = 16f * density
        when {
            dyUp > threshold && dyUp > absDx * 1.25f -> {
                if (enterSwipeDir != EnterSwipeDir.UP) {
                    runCatching { performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK) }
                }
                enterSwipeDir = EnterSwipeDir.UP
                swipeBubbleOverlay?.showSwipeBubble(
                    text = "发送",
                    anchorCenterX = key.rect.centerX(),
                    anchorTopY = key.rect.top,
                    pointerX = x,
                    pointerY = y,
                    isSwipeGesture = true,
                )
            }
            dxLeft > threshold && dxLeft > absDy * 1.25f -> {
                if (enterSwipeDir != EnterSwipeDir.LEFT) {
                    runCatching { performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK) }
                }
                enterSwipeDir = EnterSwipeDir.LEFT
                swipeBubbleOverlay?.showSwipeBubble(
                    text = "换行",
                    anchorCenterX = key.rect.centerX(),
                    anchorTopY = key.rect.top,
                    pointerX = x,
                    pointerY = y,
                    isSwipeGesture = true,
                )
            }
            dyUp <= reset && dxLeft <= reset && enterSwipeDir != null -> {
                enterSwipeDir = null
                swipeBubbleOverlay?.hideSwipeBubble()
            }
            enterSwipeDir == EnterSwipeDir.UP -> {
                swipeBubbleOverlay?.showSwipeBubble(
                    text = "发送",
                    anchorCenterX = key.rect.centerX(),
                    anchorTopY = key.rect.top,
                    pointerX = x,
                    pointerY = y,
                    isSwipeGesture = true,
                )
            }
            enterSwipeDir == EnterSwipeDir.LEFT -> {
                swipeBubbleOverlay?.showSwipeBubble(
                    text = "换行",
                    anchorCenterX = key.rect.centerX(),
                    anchorTopY = key.rect.top,
                    pointerX = x,
                    pointerY = y,
                    isSwipeGesture = true,
                )
            }
        }
    }

    private fun handleSwipeUpPreview(key: DrawnKey, x: Float, y: Float, symbol: String) {
        val dy = pointerTracker.downY - y
        val absDx = kotlin.math.abs(x - pointerTracker.downX)
        val threshold = 26f * density
        val reset = 16f * density
        if (dy > threshold && dy > absDx * 1.25f) {
            if (swipedUpSymbol == null) {
                runCatching { performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK) }
            }
            cancelEnLetterLongPressTimer()
            enLetterLongPressArmed = false
            swipedUpSymbol = symbol
            // Outer floating layer lifts bubble 52dp above thumb and tracks finger continuously.
            swipeBubbleOverlay?.showSwipeBubble(
                text = symbol,
                anchorCenterX = key.rect.centerX(),
                anchorTopY = key.rect.top,
                pointerX = x,
                pointerY = y,
                isSwipeGesture = true,
            )
        } else if (dy <= reset && swipedUpSymbol != null) {
            swipedUpSymbol = null
            if (key.kind is KeyKind.En26Letter) {
                val ch = if (shiftController.isUpper()) key.kind.ch.uppercase() else key.kind.ch.lowercase()
                swipeBubbleOverlay?.showSwipeBubble(
                    text = ch,
                    anchorCenterX = key.rect.centerX(),
                    anchorTopY = key.rect.top,
                    pointerX = x,
                    pointerY = y,
                    isSwipeGesture = false,
                )
            } else {
                swipeBubbleOverlay?.hideSwipeBubble()
            }
        } else if (swipedUpSymbol != null) {
            swipeBubbleOverlay?.showSwipeBubble(
                text = swipedUpSymbol!!,
                anchorCenterX = key.rect.centerX(),
                anchorTopY = key.rect.top,
                pointerX = x,
                pointerY = y,
                isSwipeGesture = true,
            )
        }
    }

    private fun dispatchKeyUp(key: DrawnKey, landingX: Float, landingY: Float) {
        val upSym = swipedUpSymbol
        swipedUpSymbol = null

        when (val kind = key.kind) {
            is KeyKind.Zh14Letter -> {
                if (upSym != null) {
                    listener?.onSwipeUpSymbol(upSym)
                } else {
                    val normX = ((landingX - key.rect.left) / key.rect.width().coerceAtLeast(1f)).coerceIn(0f, 1f)
                    val normY = ((landingY - key.rect.top) / key.rect.height().coerceAtLeast(1f)).coerceIn(0f, 1f)
                    listener?.onZh14LetterKey(kind.keyId, normX, normY)
                }
            }

            is KeyKind.En26Letter -> {
                val shiftBefore = shiftController.state
                val wasLongPress = enLetterLongPressArmed
                enLetterLongPressArmed = false
                shiftController.onNonShiftKeyPressed()
                if (upSym != null) {
                    listener?.onSwipeUpSymbol(upSym)
                } else {
                    val ch = resolveEn26LetterOutput(
                        rawLetter = kind.ch,
                        shiftState = shiftBefore,
                        isLongPress = wasLongPress,
                    )
                    listener?.onEn26LetterKey(ch)
                }
                listener?.onShiftStateChanged(shiftController.state)
            }

            is KeyKind.Punct -> {
                shiftController.onNonShiftKeyPressed()
                if (upSym != null) {
                    listener?.onSwipeUpSymbol(upSym)
                } else {
                    listener?.onPunctuationKey(kind.label)
                }
            }

            is KeyKind.Shift -> {
                val next = shiftController.onShiftUp()
                listener?.onShiftStateChanged(next)
            }

            is KeyKind.Backspace -> {
                cancelBackspaceTimer()
                backspaceGesture.onUp()
                activeBackspaceKey = null
            }

            is KeyKind.Space -> spaceGesture.onUp()

            is KeyKind.LangToggle -> {
                if (upSym != null) {
                    listener?.onLangToggleSwipeUpClipboard()
                } else {
                    listener?.onToggleLanguage()
                }
            }

            is KeyKind.Panel -> listener?.onOpenSubPanel(kind.panelId)

            is KeyKind.Enter -> {
                val dir = enterSwipeDir
                enterSwipeDir = null
                when (dir) {
                    EnterSwipeDir.UP -> listener?.onEnterSwipeUpSend()
                    EnterSwipeDir.LEFT -> listener?.onEnterSwipeLeftNewline()
                    null -> listener?.onEnterOrResetKey()
                }
            }
        }
    }

    private fun findNearestKey(x: Float, y: Float): DrawnKey? {
        keys.firstOrNull { it.rect.contains(x, y) }?.let { return it }
        val maxSlop = 12f * density
        val maxDistSq = maxSlop * maxSlop
        var best: DrawnKey? = null
        var bestDist = Float.MAX_VALUE
        for (k in keys) {
            val cx = x.coerceIn(k.rect.left, k.rect.right)
            val cy = y.coerceIn(k.rect.top, k.rect.bottom)
            val dx = x - cx
            val dy = y - cy
            val d = dx * dx + dy * dy
            if (d < bestDist) {
                bestDist = d
                best = k
            }
        }
        return if (bestDist <= maxDistSq) best else null
    }

    private fun cancelSpaceTimer() {
        spaceLongPressRunnable?.let { mainHandler.removeCallbacks(it) }
        spaceLongPressRunnable = null
    }

    private fun cancelBackspaceTimer() {
        backspaceRepeatRunnable?.let { mainHandler.removeCallbacks(it) }
        backspaceRepeatRunnable = null
    }

    private fun scheduleBackspaceRepeat(initialDelayMs: Long) {
        cancelBackspaceTimer()
        val r = object : Runnable {
            override fun run() {
                if (activeKey?.kind !is KeyKind.Backspace) return
                if (!backspaceGesture.onRepeatTick()) return
                onKeyTouchFeedback?.invoke(com.typeneo.ime.panels.KeyFeedbackKind.LETTER)
                val elapsed = android.os.SystemClock.uptimeMillis() - backspaceDownTsMs
                val nextDelay = if (elapsed > 1500L) 45L else 65L
                mainHandler.postDelayed(this, nextDelay)
            }
        }
        backspaceRepeatRunnable = r
        mainHandler.postDelayed(r, initialDelayMs)
    }

    private fun cancelEnLetterLongPressTimer() {
        enLetterLongPressRunnable?.let { mainHandler.removeCallbacks(it) }
        enLetterLongPressRunnable = null
    }

    private fun cancelTimers() {
        cancelSpaceTimer()
        cancelBackspaceTimer()
        cancelEnLetterLongPressTimer()
        shiftLongPressRunnable?.let { mainHandler.removeCallbacks(it) }
        shiftLongPressRunnable = null
    }

    private fun clearTransientTouchState() {
        pointerTracker.onCancel()
        activeKey = null
        activeBackspaceKey = null
        activePointerId = -1
        swipedUpSymbol = null
        enLetterLongPressArmed = false
        enterSwipeDir = null
        cancelTimers()
        swipeBubbleOverlay?.hideSwipeBubble()
    }

    override fun onVisibilityChanged(changedView: View, visibility: Int) {
        super.onVisibilityChanged(changedView, visibility)
        if (visibility != View.VISIBLE) {
            clearTransientTouchState()
        }
    }

    override fun onDetachedFromWindow() {
        clearTransientTouchState()
        super.onDetachedFromWindow()
    }

    companion object {
        const val EN_LETTER_LONG_PRESS_MS: Long = 320L
        const val TOP_BAR_HEIGHT_DP: Int = 42

        /**
         * Resolves output letter case for `EN_26` keys:
         * - Short tap: uppercase when `SHIFT_ONCE` or `CAPS_LOCK`, lowercase when `LOWER`.
         * - Long press: uppercase when `LOWER` (or `SHIFT_ONCE`), lowercase when `CAPS_LOCK` is locked.
         */
        internal fun resolveEn26LetterOutput(
            rawLetter: String,
            shiftState: EnShiftState,
            isLongPress: Boolean,
        ): String {
            val upper = if (isLongPress) {
                shiftState != EnShiftState.CAPS_LOCK
            } else {
                shiftState == EnShiftState.SHIFT_ONCE || shiftState == EnShiftState.CAPS_LOCK
            }
            return if (upper) rawLetter.uppercase() else rawLetter.lowercase()
        }
        const val LANDSCAPE_TOP_BAR_HEIGHT_DP: Int = 32
        const val HAIRLINE_HEIGHT_DP: Int = 1
        const val BOTTOM_PADDING_DP: Int = 6
        const val LANDSCAPE_BOTTOM_PADDING_DP: Int = 2
        const val SYL_RAIL_WIDTH_DP: Float = 52f
        const val SpaceGestureController_LONG_PRESS_MS: Long = 200L

        fun effectiveTotalHeightDp(
            tier: KeyboardHeightTier,
            isLandscape: Boolean,
            screenHeightDp: Int,
        ): Int {
            if (!isLandscape || screenHeightDp <= 0) return tier.totalHeightDp
            return minOf(tier.totalHeightDp, (screenHeightDp * 0.40f).toInt()).coerceAtLeast(120)
        }

        fun keyAreaHeightDp(
            tier: KeyboardHeightTier,
            isLandscape: Boolean = false,
            screenHeightDp: Int = 0,
        ): Int {
            if (!isLandscape || screenHeightDp <= 0) {
                return (tier.totalHeightDp - TOP_BAR_HEIGHT_DP - HAIRLINE_HEIGHT_DP - BOTTOM_PADDING_DP).coerceAtLeast(160)
            }
            return (
                effectiveTotalHeightDp(tier, true, screenHeightDp) -
                    LANDSCAPE_TOP_BAR_HEIGHT_DP -
                    HAIRLINE_HEIGHT_DP -
                    LANDSCAPE_BOTTOM_PADDING_DP
                ).coerceAtLeast(88)
        }

        fun keyAreaHeightPx(
            tier: KeyboardHeightTier,
            density: Float,
            isLandscape: Boolean = false,
            screenHeightDp: Int = 0,
        ): Int = (keyAreaHeightDp(tier, isLandscape, screenHeightDp) * density).roundToInt()

        /**
         * Resolves a tap Y coordinate inside the syllable rail to the nearest syllable pill index,
         * eliminating the dead-zone gap between pills. Returns -1 if [itemYBounds] is empty.
         */
        fun resolveNearestSyllableHitIndex(
            y: Float,
            itemYBounds: List<Pair<Float, Float>>,
        ): Int {
            if (itemYBounds.isEmpty() || !y.isFinite()) return -1
            itemYBounds.forEachIndexed { idx, (top, bottom) ->
                if (y in top..bottom) return idx
            }
            var bestIdx = 0
            var bestDist = Float.POSITIVE_INFINITY
            itemYBounds.forEachIndexed { idx, (top, bottom) ->
                val dist = when {
                    y < top -> top - y
                    y > bottom -> y - bottom
                    else -> 0f
                }
                if (dist < bestDist) {
                    bestDist = dist
                    bestIdx = idx
                }
            }
            return bestIdx
        }

        /**
         * Canonical Xiaohe Shuangpin key hints derived verbatim from `contracts/xiaohe_syllable_table.json`.
         */
        val XIAOHE_LETTER_HINTS: Map<String, String> = mapOf(
            "q" to "iu",
            "w" to "ei",
            "e" to "e",
            "r" to "uan",
            "t" to "ue",
            "y" to "un",
            "u" to "sh·u",
            "i" to "ch·i",
            "o" to "uo",
            "p" to "ie",
            "a" to "a",
            "s" to "ong",
            "d" to "ai",
            "f" to "en",
            "g" to "eng",
            "h" to "ang",
            "j" to "an",
            "k" to "ing",
            "l" to "iang",
            "z" to "ou",
            "x" to "ia/ua",
            "c" to "ao",
            "v" to "zh·ü",
            "b" to "in",
            "n" to "iao",
            "m" to "ian",
        )
    }
}
