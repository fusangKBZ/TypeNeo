package com.typeneo.settings

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.View
import android.view.ViewConfiguration
import android.view.ViewGroup
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import android.view.animation.Interpolator
import android.widget.LinearLayout
import android.widget.Switch
import android.widget.TextView
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.roundToInt

/**
 * Pure-Kotlin critically damped spring evaluator & Android [Interpolator]
 * requiring zero external animation dependencies.
 */
object TactileSpring {
    const val DEFAULT_STIFFNESS_K: Float = 7.2f

    fun evalCriticallyDamped(t: Float, k: Float = DEFAULT_STIFFNESS_K): Float {
        if (!t.isFinite() || t <= 0f) return 0f
        if (t >= 1f) return 1f
        val raw = 1f - exp((-k * t).toDouble()).toFloat() * (1f + k * t)
        val endVal = 1f - exp((-k).toDouble()).toFloat() * (1f + k)
        if (abs(endVal) < 1e-4f) return t
        return (raw / endVal).coerceIn(0f, 1f)
    }

    val interpolator: Interpolator = Interpolator { input -> evalCriticallyDamped(input) }

    fun blendArgb(from: Int, to: Int, fraction: Float): Int {
        val f = fraction.coerceIn(0f, 1f)
        val a1 = (from ushr 24) and 0xFF
        val r1 = (from ushr 16) and 0xFF
        val g1 = (from ushr 8) and 0xFF
        val b1 = from and 0xFF
        val a2 = (to ushr 24) and 0xFF
        val r2 = (to ushr 16) and 0xFF
        val g2 = (to ushr 8) and 0xFF
        val b2 = to and 0xFF
        val a = (a1 + (a2 - a1) * f).roundToInt().coerceIn(0, 255)
        val r = (r1 + (r2 - r1) * f).roundToInt().coerceIn(0, 255)
        val g = (g1 + (g2 - g1) * f).roundToInt().coerceIn(0, 255)
        val b = (b1 + (b2 - b1) * f).roundToInt().coerceIn(0, 255)
        return (a shl 24) or (r shl 16) or (g shl 8) or b
    }

    fun clampSliderPercent(value: Int, minValue: Int, maxValue: Int): Int {
        val safeMax = maxValue.coerceAtLeast(minValue)
        return value.coerceIn(minValue, safeMax)
    }

    fun ratioToValue(ratio: Float, minValue: Int, maxValue: Int): Int {
        val safeMax = maxValue.coerceAtLeast(minValue)
        val r = if (ratio.isFinite()) ratio.coerceIn(0f, 1f) else 0f
        return (minValue + r * (safeMax - minValue)).roundToInt().coerceIn(minValue, safeMax)
    }

    fun valueToRatio(value: Int, minValue: Int, maxValue: Int): Float {
        val span = (maxValue - minValue).coerceAtLeast(1)
        return ((value - minValue).toFloat() / span.toFloat()).coerceIn(0f, 1f)
    }
}

/**
 * Tactile Apple/HyperOS-inspired jelly pill switch:
 * - Visual track: `50x30dp`, touch height `>= 48dp` (or `>= 36dp` in compact mode)
 * - Immediate press squash/stretch on thumb (`1.2x` horizontal stretch on touch)
 * - 1:1 horizontal finger drag (only claims gesture from ScrollView when `|dx| > slop && |dx| > |dy|`)
 * - Critically damped spring settle, silent programmatic `setChecked`, zero `onDraw` allocations
 */
class JellySwitchView(
    context: Context,
    initialChecked: Boolean = false,
    private var activeColor: Int = 0xFF2563EB.toInt(),
    private var inactiveColor: Int = 0xFFE2E7EE.toInt(),
    private var thumbColor: Int = Color.WHITE,
    private val compact: Boolean = false,
    private var onCheckedChanged: ((Boolean) -> Unit)? = null,
) : View(context) {

    private val density = resources.displayMetrics.density
    private val touchSlop = ViewConfiguration.get(context).scaledTouchSlop.toFloat()

    private val trackW = (if (compact) 44f else 50f) * density
    private val trackH = (if (compact) 26f else 30f) * density
    private val hitH = (if (compact) 36f else 48f) * density
    private val thumbInset = 3f * density

    private val trackPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val thumbPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = thumbColor
    }
    private val shadowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = 0x28000000
    }
    private val trackRect = RectF()
    private val thumbRect = RectF()

    private var thumbProgress: Float = if (initialChecked) 1f else 0f
    private var pressProgress: Float = 0f
    private var progressAnim: ValueAnimator? = null
    private var pressAnim: ValueAnimator? = null

    private var downX = 0f
    private var downY = 0f
    private var dragStartProgress = 0f
    private var isDragging = false

    private var _checkedBacking: Boolean = initialChecked

    var isChecked: Boolean
        get() = _checkedBacking
        set(value) {
            setChecked(value, animate = false, notifyListener = false)
        }

    init {
        isClickable = true
        isFocusable = true
    }

    fun applyColors(active: Int, inactive: Int, thumb: Int = Color.WHITE) {
        activeColor = active
        inactiveColor = inactive
        thumbColor = thumb
        thumbPaint.color = thumbColor
        invalidate()
    }

    fun setOnCheckedChangeListener(listener: ((Boolean) -> Unit)?) {
        onCheckedChanged = listener
    }

    fun setChecked(checked: Boolean, animate: Boolean = true, notifyListener: Boolean = true) {
        val changed = _checkedBacking != checked
        val target = if (checked) 1f else 0f
        if (!changed && abs(thumbProgress - target) < 0.001f) return
        _checkedBacking = checked
        if (animate && isAttachedToWindow && windowVisibility == VISIBLE) {
            animateThumbTo(target)
        } else {
            progressAnim?.cancel()
            thumbProgress = target
            invalidate()
        }
        if (changed) {
            sendAccessibilityEvent(AccessibilityEvent.TYPE_VIEW_CLICKED)
            if (notifyListener) {
                onCheckedChanged?.invoke(checked)
            }
        }
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val desiredW = (trackW + 4f * density).roundToInt()
        val desiredH = hitH.roundToInt()
        setMeasuredDimension(
            resolveSize(desiredW, widthMeasureSpec),
            resolveSize(desiredH, heightMeasureSpec),
        )
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val cx = width * 0.5f
        val cy = height * 0.5f
        val left = cx - trackW * 0.5f
        val top = cy - trackH * 0.5f
        val right = cx + trackW * 0.5f
        val bottom = cy + trackH * 0.5f
        val trackR = trackH * 0.5f

        trackRect.set(left, top, right, bottom)
        trackPaint.color = TactileSpring.blendArgb(inactiveColor, activeColor, thumbProgress)
        if (!isEnabled) {
            trackPaint.alpha = (trackPaint.alpha * 0.48f).roundToInt()
        }
        canvas.drawRoundRect(trackRect, trackR, trackR, trackPaint)

        val baseThumbD = trackH - thumbInset * 2f
        val extraW = baseThumbD * 0.22f * pressProgress
        val thumbW = baseThumbD + extraW
        val travel = (trackW - thumbInset * 2f - thumbW).coerceAtLeast(0f)
        val thumbLeft = left + thumbInset + travel * thumbProgress
        val thumbTop = top + thumbInset
        val thumbR = baseThumbD * 0.5f

        thumbRect.set(thumbLeft, thumbTop + 1.2f * density, thumbLeft + thumbW, thumbTop + baseThumbD + 1.2f * density)
        canvas.drawRoundRect(thumbRect, thumbR, thumbR, shadowPaint)

        thumbRect.set(thumbLeft, thumbTop, thumbLeft + thumbW, thumbTop + baseThumbD)
        thumbPaint.color = thumbColor
        thumbPaint.alpha = if (isEnabled) 255 else 185
        canvas.drawRoundRect(thumbRect, thumbR, thumbR, thumbPaint)
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (!isEnabled) return false
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                downX = event.x
                downY = event.y
                dragStartProgress = thumbProgress
                isDragging = false
                animatePressTo(1f)
                return true
            }

            MotionEvent.ACTION_MOVE -> {
                val dx = event.x - downX
                val dy = event.y - downY
                if (!isDragging && abs(dx) > touchSlop && abs(dx) > abs(dy)) {
                    isDragging = true
                    parent?.requestDisallowInterceptTouchEvent(true)
                }
                if (isDragging) {
                    progressAnim?.cancel()
                    val span = (trackW - trackH).coerceAtLeast(1f)
                    thumbProgress = (dragStartProgress + dx / span).coerceIn(0f, 1f)
                    invalidate()
                }
                return true
            }

            MotionEvent.ACTION_UP -> {
                animatePressTo(0f)
                val targetChecked = if (isDragging) {
                    thumbProgress >= 0.5f
                } else {
                    !_checkedBacking
                }
                isDragging = false
                parent?.requestDisallowInterceptTouchEvent(false)
                val changed = targetChecked != _checkedBacking
                if (changed) {
                    performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                }
                setChecked(targetChecked, animate = true, notifyListener = true)
                if (!changed) {
                    animateThumbTo(if (_checkedBacking) 1f else 0f)
                }
                performClick()
                return true
            }

            MotionEvent.ACTION_CANCEL -> {
                isDragging = false
                parent?.requestDisallowInterceptTouchEvent(false)
                animatePressTo(0f)
                animateThumbTo(if (_checkedBacking) 1f else 0f)
                return true
            }
        }
        return super.onTouchEvent(event)
    }

    override fun performClick(): Boolean {
        return super.performClick()
    }

    override fun onInitializeAccessibilityNodeInfo(info: AccessibilityNodeInfo) {
        super.onInitializeAccessibilityNodeInfo(info)
        info.className = Switch::class.java.name
        info.isCheckable = true
        info.isChecked = _checkedBacking
    }

    private fun animateThumbTo(target: Float) {
        progressAnim?.cancel()
        val start = thumbProgress
        if (abs(start - target) < 0.001f) {
            thumbProgress = target
            invalidate()
            return
        }
        progressAnim = ValueAnimator.ofFloat(start, target).apply {
            duration = 200L
            interpolator = TactileSpring.interpolator
            addUpdateListener {
                thumbProgress = it.animatedValue as Float
                invalidate()
            }
            start()
        }
    }

    private fun animatePressTo(target: Float) {
        pressAnim?.cancel()
        val start = pressProgress
        if (abs(start - target) < 0.001f) {
            pressProgress = target
            invalidate()
            return
        }
        pressAnim = ValueAnimator.ofFloat(start, target).apply {
            duration = 110L
            interpolator = TactileSpring.interpolator
            addUpdateListener {
                pressProgress = it.animatedValue as Float
                invalidate()
            }
            start()
        }
    }

    private fun cancelAnimations() {
        progressAnim?.cancel()
        progressAnim = null
        pressAnim?.cancel()
        pressAnim = null
        pressProgress = 0f
        thumbProgress = if (_checkedBacking) 1f else 0f
    }

    override fun onVisibilityChanged(changedView: View, visibility: Int) {
        super.onVisibilityChanged(changedView, visibility)
        if (visibility != VISIBLE) cancelAnimations()
    }

    override fun onDetachedFromWindow() {
        cancelAnimations()
        super.onDetachedFromWindow()
    }
}

/**
 * Tactile thick-track capsule slider:
 * - Resting track height `10dp` (`8dp` compact) expands smoothly to `14dp` (`11dp` compact) while dragging
 * - Full `>= 44dp` (`>= 32dp` compact) vertical hit area; only claims horizontal drag from ScrollView
 * - Edge & optional `defaultValue` detent light haptic feedback (`CLOCK_TICK`), zero `onDraw` allocations
 */
class CapsuleSliderView(
    context: Context,
    private var minValue: Int = 0,
    private var maxValue: Int = 100,
    initialValue: Int = 50,
    private var activeColor: Int = 0xFF2563EB.toInt(),
    private var trackColor: Int = 0xFFE2E7EE.toInt(),
    private var thumbDotColor: Int = Color.WHITE,
    private val defaultValue: Int? = null,
    private val compact: Boolean = false,
    private var onStartTracking: (() -> Unit)? = null,
    private var onValueChanged: ((Int) -> Unit)? = null,
    private var onStopTracking: ((Int) -> Unit)? = null,
) : View(context) {

    private val density = resources.displayMetrics.density
    private val touchSlop = ViewConfiguration.get(context).scaledTouchSlop.toFloat()

    private val restTrackH = (if (compact) 8f else 10f) * density
    private val activeTrackH = (if (compact) 11.5f else 14f) * density
    private val hitH = (if (compact) 32f else 44f) * density
    private val hPad = 2f * density

    private val trackPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val dotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val trackRect = RectF()
    private val fillRect = RectF()

    private var currentValue: Int = TactileSpring.clampSliderPercent(initialValue, minValue, maxValue)
    private var visualRatio: Float = TactileSpring.valueToRatio(currentValue, minValue, maxValue)
    private var expandProgress: Float = 0f
    private var expandAnim: ValueAnimator? = null

    private var downX = 0f
    private var downY = 0f
    private var isDragging = false
    private var lastDetentValue: Int? = null

    var value: Int
        get() = currentValue
        set(v) {
            val clamped = TactileSpring.clampSliderPercent(v, minValue, maxValue)
            currentValue = clamped
            visualRatio = TactileSpring.valueToRatio(clamped, minValue, maxValue)
            invalidate()
        }

    val isTrackingTouch: Boolean get() = isDragging

    fun applyColors(active: Int, track: Int, thumbDot: Int = Color.WHITE) {
        activeColor = active
        trackColor = track
        thumbDotColor = thumbDot
        invalidate()
    }

    fun setListeners(onChanged: ((Int) -> Unit)?, onStop: ((Int) -> Unit)?) {
        onValueChanged = onChanged
        onStopTracking = onStop
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val desiredW = (180f * density).roundToInt()
        val desiredH = hitH.roundToInt()
        setMeasuredDimension(
            resolveSize(desiredW, widthMeasureSpec),
            resolveSize(desiredH, heightMeasureSpec),
        )
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= hPad * 2f || h <= 0f) return

        val th = restTrackH + (activeTrackH - restTrackH) * expandProgress
        val r = th * 0.5f
        val left = hPad
        val right = w - hPad
        val top = (h - th) * 0.5f
        val bottom = top + th

        trackRect.set(left, top, right, bottom)
        trackPaint.color = trackColor
        canvas.drawRoundRect(trackRect, r, r, trackPaint)

        val usableW = (right - left).coerceAtLeast(1f)
        val fillW = (usableW * visualRatio).coerceAtLeast(if (visualRatio > 0.005f) th else 0f).coerceAtMost(usableW)
        if (fillW > 0f) {
            fillRect.set(left, top, left + fillW, bottom)
            fillPaint.color = activeColor
            canvas.drawRoundRect(fillRect, r, r, fillPaint)

            // Crisp internal cap highlight near progress tip
            if (fillW >= th) {
                val dotR = (th * 0.24f).coerceAtLeast(2f * density)
                dotPaint.color = thumbDotColor
                dotPaint.alpha = (190 + 65 * expandProgress).roundToInt().coerceIn(0, 255)
                canvas.drawCircle(left + fillW - th * 0.5f, h * 0.5f, dotR, dotPaint)
            }
        }
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (!isEnabled) return false
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                downX = event.x
                downY = event.y
                isDragging = false
                lastDetentValue = currentValue
                onStartTracking?.invoke()
                animateExpandTo(1f)
                return true
            }

            MotionEvent.ACTION_MOVE -> {
                val dx = event.x - downX
                val dy = event.y - downY
                if (!isDragging && abs(dx) > touchSlop && abs(dx) > abs(dy)) {
                    isDragging = true
                    parent?.requestDisallowInterceptTouchEvent(true)
                }
                if (isDragging) {
                    updateFromX(event.x)
                }
                return true
            }

            MotionEvent.ACTION_UP -> {
                if (!isDragging) {
                    updateFromX(event.x)
                }
                isDragging = false
                parent?.requestDisallowInterceptTouchEvent(false)
                animateExpandTo(0f)
                onStopTracking?.invoke(currentValue)
                performClick()
                return true
            }

            MotionEvent.ACTION_CANCEL -> {
                isDragging = false
                parent?.requestDisallowInterceptTouchEvent(false)
                animateExpandTo(0f)
                onStopTracking?.invoke(currentValue)
                return true
            }
        }
        return super.onTouchEvent(event)
    }

    override fun performClick(): Boolean = super.performClick()

    private fun updateFromX(x: Float) {
        val usableW = (width - hPad * 2f).coerceAtLeast(1f)
        val ratio = ((x - hPad) / usableW).coerceIn(0f, 1f)
        visualRatio = ratio
        val next = TactileSpring.ratioToValue(ratio, minValue, maxValue)
        if (next != currentValue) {
            currentValue = next
            val hitDetent = next == minValue || next == maxValue || (defaultValue != null && next == defaultValue)
            if (hitDetent && lastDetentValue != next) {
                lastDetentValue = next
                performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
            } else if (!hitDetent) {
                lastDetentValue = null
            }
            onValueChanged?.invoke(next)
        }
        invalidate()
    }

    private fun animateExpandTo(target: Float) {
        expandAnim?.cancel()
        val start = expandProgress
        if (abs(start - target) < 0.001f) {
            expandProgress = target
            invalidate()
            return
        }
        expandAnim = ValueAnimator.ofFloat(start, target).apply {
            duration = 140L
            interpolator = TactileSpring.interpolator
            addUpdateListener {
                expandProgress = it.animatedValue as Float
                invalidate()
            }
            start()
        }
    }

    private fun cancelAnimations() {
        expandAnim?.cancel()
        expandAnim = null
        expandProgress = 0f
    }

    override fun onVisibilityChanged(changedView: View, visibility: Int) {
        super.onVisibilityChanged(changedView, visibility)
        if (visibility != VISIBLE) cancelAnimations()
    }

    override fun onDetachedFromWindow() {
        cancelAnimations()
        super.onDetachedFromWindow()
    }
}

/**
 * Unified pill-track segmented control with a single elevated spring-sliding thumb.
 * - Concentric geometry: outer radius `12dp`, padding `3dp` -> inner thumb radius `9dp`
 * - Multi-line zero-clipping safe at 1.3x and 1.5x font scale: equal-width items share the
 *   tallest measured height (`>= 44dp`, or `>= 34dp` compact) with `maxLines = Int.MAX_VALUE`
 *   and no ellipsize clipping; thumb height adapts automatically to the measured track height.
 */
class SpringSegmentedControl(
    context: Context,
    private val options: List<Pair<String, String>>,
    initialSelectedKey: String,
    private var trackBgColor: Int,
    private var thumbBgColor: Int,
    private var activeTextColor: Int,
    private var inactiveTextColor: Int,
    private var thumbStrokeColor: Int = 0,
    private val compact: Boolean = false,
    private val onSelected: (String) -> Unit,
) : LinearLayout(context) {

    private val density = resources.displayMetrics.density
    private val trackPadPx = (3f * density).roundToInt()
    private val outerRadiusPx = (if (compact) 10f else 12f) * density
    private val innerRadiusPx = KeyboardSkinCatalog.computeConcentricRadiusDp(
        outerRadiusDp = if (compact) 10f else 12f,
        borderWidthDp = 0f,
        paddingDp = 3f,
        minRadiusDp = 6f,
    ) * density

    private val trackPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val thumbPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val thumbShadowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = 0x1A000000
    }
    private val thumbStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = (0.5f * density).coerceAtLeast(1f)
    }
    private val trackRect = RectF()
    private val thumbRect = RectF()

    private val itemViews = ArrayList<TextView>(options.size)
    private var selectedIndex: Int = options.indexOfFirst { it.first == initialSelectedKey }.coerceAtLeast(0)
    private var thumbIndexFloat: Float = selectedIndex.toFloat()
    private var slideAnim: ValueAnimator? = null

    val selectedKey: String
        get() = options.getOrNull(selectedIndex)?.first.orEmpty()

    init {
        orientation = HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        setWillNotDraw(false)
        setPadding(trackPadPx, trackPadPx, trackPadPx, trackPadPx)
        clipChildren = false
        clipToPadding = false
        minimumHeight = ((if (compact) 34f else 44f) * density).roundToInt()

        val textSp = if (compact) 12f else 13f
        val vPad = ((if (compact) 5f else 8f) * density).roundToInt()
        val hPad = ((if (compact) 4f else 6f) * density).roundToInt()
        val minItemH = ((if (compact) 28f else 38f) * density).roundToInt()

        options.forEachIndexed { idx, (key, label) ->
            val tv = TextView(context).apply {
                text = label
                gravity = Gravity.CENTER
                isSingleLine = false
                maxLines = Int.MAX_VALUE
                ellipsize = null
                textSize = textSp
                setLineSpacing(0f, if (compact) 1.25f else ZeroClipDefaults.TITLE_LINE_HEIGHT_MULT)
                minHeight = minItemH
                setPadding(hPad, vPad, hPad, vPad)
                isClickable = true
                isFocusable = true
                layoutParams = LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 1f)
                setOnClickListener {
                    if (idx != selectedIndex) {
                        selectIndex(idx, animate = true)
                        performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                        onSelected(key)
                    }
                }
            }
            itemViews.add(tv)
            addView(tv)
        }
        updateLabelStyles()
    }

    fun selectKey(key: String, animate: Boolean = true) {
        val idx = options.indexOfFirst { it.first == key }
        if (idx >= 0) selectIndex(idx, animate)
    }

    private fun selectIndex(index: Int, animate: Boolean) {
        selectedIndex = index.coerceIn(0, (options.size - 1).coerceAtLeast(0))
        updateLabelStyles()
        val target = selectedIndex.toFloat()
        if (animate && isAttachedToWindow && windowVisibility == VISIBLE) {
            slideAnim?.cancel()
            val start = thumbIndexFloat
            slideAnim = ValueAnimator.ofFloat(start, target).apply {
                duration = 190L
                interpolator = TactileSpring.interpolator
                addUpdateListener {
                    thumbIndexFloat = it.animatedValue as Float
                    invalidate()
                }
                start()
            }
        } else {
            slideAnim?.cancel()
            thumbIndexFloat = target
            invalidate()
        }
    }

    fun updateColors(
        trackBgColor: Int,
        thumbBgColor: Int,
        activeTextColor: Int,
        inactiveTextColor: Int,
        thumbStrokeColor: Int = 0,
    ) {
        this.trackBgColor = trackBgColor
        this.thumbBgColor = thumbBgColor
        this.activeTextColor = activeTextColor
        this.inactiveTextColor = inactiveTextColor
        this.thumbStrokeColor = thumbStrokeColor
        updateLabelStyles()
        invalidate()
    }

    private fun updateLabelStyles() {
        itemViews.forEachIndexed { idx, tv ->
            val active = idx == selectedIndex
            tv.setTextColor(if (active) activeTextColor else inactiveTextColor)
            tv.typeface = if (active) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
        }
    }

    override fun onDraw(canvas: Canvas) {
        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 0f || h <= 0f) return

        trackRect.set(0f, 0f, w, h)
        trackPaint.color = trackBgColor
        canvas.drawRoundRect(trackRect, outerRadiusPx, outerRadiusPx, trackPaint)

        val count = options.size.coerceAtLeast(1)
        val innerW = (w - trackPadPx * 2f).coerceAtLeast(1f)
        val slotW = innerW / count
        val thumbLeft = trackPadPx + slotW * thumbIndexFloat
        val thumbRight = thumbLeft + slotW
        val thumbTop = trackPadPx.toFloat()
        val thumbBottom = (h - trackPadPx).coerceAtLeast(thumbTop + 1f)

        // Subtle soft shadow under elevated thumb
        thumbRect.set(thumbLeft, thumbTop + 1.2f * density, thumbRight, thumbBottom + 1.2f * density)
        canvas.drawRoundRect(thumbRect, innerRadiusPx, innerRadiusPx, thumbShadowPaint)

        thumbRect.set(thumbLeft, thumbTop, thumbRight, thumbBottom)
        thumbPaint.color = thumbBgColor
        canvas.drawRoundRect(thumbRect, innerRadiusPx, innerRadiusPx, thumbPaint)

        if (thumbStrokeColor != 0) {
            thumbStrokePaint.color = thumbStrokeColor
            canvas.drawRoundRect(thumbRect, innerRadiusPx, innerRadiusPx, thumbStrokePaint)
        }
        super.onDraw(canvas)
    }

    private fun cancelAnimations() {
        slideAnim?.cancel()
        slideAnim = null
        thumbIndexFloat = selectedIndex.toFloat()
    }

    override fun onVisibilityChanged(changedView: View, visibility: Int) {
        super.onVisibilityChanged(changedView, visibility)
        if (visibility != VISIBLE) cancelAnimations()
    }

    override fun onDetachedFromWindow() {
        cancelAnimations()
        super.onDetachedFromWindow()
    }
}
