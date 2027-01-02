package com.typeneo.ime.voice

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ColorFilter
import android.graphics.LinearGradient
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PixelFormat
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.Region
import android.graphics.Shader
import android.graphics.SweepGradient
import android.graphics.Typeface
import android.graphics.drawable.Drawable
import android.graphics.drawable.GradientDrawable
import android.inputmethodservice.InputMethodService
import android.util.AttributeSet
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.view.animation.DecelerateInterpolator
import android.view.animation.LinearInterpolator
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import com.typeneo.contracts.AudioCaptureMode
import com.typeneo.contracts.TypeNeoPrefs
import com.typeneo.contracts.VoicePostAction
import com.typeneo.settings.KeyboardSkinCatalog
import com.typeneo.settings.KeyboardSkinSpec
import com.typeneo.settings.VoiceOverlaySkinPalette
import kotlin.math.PI
import kotlin.math.hypot
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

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
 * Pure-Kotlin perceptual curve for voice waveform metering so quiet speech moves bars cleanly
 * while loud speech saturates smoothly without clipping.
 */
object VoiceWaveformMath {
    private val BAR_WEIGHTS = floatArrayOf(0.45f, 0.72f, 0.92f, 1.0f, 0.92f, 0.72f, 0.45f)
    const val PRISMATIC_BAR_COUNT: Int = 15
    private val PRISMATIC_BAR_WEIGHTS = floatArrayOf(
        0.24f, 0.36f, 0.50f, 0.65f, 0.78f, 0.88f, 0.96f, 1.0f,
        0.96f, 0.88f, 0.78f, 0.65f, 0.50f, 0.36f, 0.24f,
    )

    fun perceptualLevel(rms: Float): Float {
        if (!rms.isFinite() || rms <= 0f) return 0f
        return sqrt((rms * 4.5f).toDouble()).toFloat().coerceIn(0f, 1f)
    }

    fun barTargetRatio(
        barIndex: Int,
        perceptualLevel: Float,
        phaseRad: Float,
        isSystemOwnedMic: Boolean,
    ): Float {
        val w = BAR_WEIGHTS[barIndex.coerceIn(0, BAR_WEIGHTS.lastIndex)]
        val wave = 0.5f + 0.5f * sin((phaseRad + barIndex * 0.72f).toDouble()).toFloat()
        return if (isSystemOwnedMic) {
            (0.22f + w * (0.34f + 0.36f * wave)).coerceIn(0.18f, 0.92f)
        } else {
            val active = perceptualLevel.coerceIn(0f, 1f)
            (0.18f + w * active * (0.65f + 0.35f * wave)).coerceIn(0.16f, 1.0f)
        }
    }

    fun prismaticBarTargetRatio(
        barIndex: Int,
        perceptualLevel: Float,
        phaseRad: Float,
        isSystemOwnedMic: Boolean,
    ): Float {
        val w = PRISMATIC_BAR_WEIGHTS[barIndex.coerceIn(0, PRISMATIC_BAR_WEIGHTS.lastIndex)]
        val wave = 0.5f + 0.5f * sin((phaseRad + barIndex * 0.58f).toDouble()).toFloat()
        return if (isSystemOwnedMic) {
            (0.18f + w * (0.32f + 0.42f * wave)).coerceIn(0.16f, 0.94f)
        } else {
            val active = perceptualLevel.coerceIn(0f, 1f)
            (0.16f + w * active * (0.62f + 0.38f * wave)).coerceIn(0.14f, 1.0f)
        }
    }
}

/**
 * Zero-allocation audio-reactive waveform rendered inside the Voice Overlay arch pad.
 * Renders 7 solid bars for standard skins, or a 15-bar horizontal prismatic spectrum inside a
 * carbon-glass capsule for Prismatic Obsidian dark mode.
 * Animator runs strictly while visible and attached in non-compact mode.
 */
internal class VoiceWaveformView(context: Context) : View(context) {
    private val density = resources.displayMetrics.density
    private val barPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val prismaticBarPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val capsuleBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val capsuleStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.2f * density
    }
    private val prismaticUnitShader = LinearGradient(
        0f, 0f, 1f, 0f,
        KeyboardSkinCatalog.PRISMATIC_SPECTRUM_COLORS,
        null,
        Shader.TileMode.CLAMP,
    )
    private val prismaticMatrix = Matrix()
    private val barRatios = FloatArray(7) { 0.2f }
    private val prismaticBarRatios = FloatArray(VoiceWaveformMath.PRISMATIC_BAR_COUNT) { 0.18f }
    private var phaseRad: Float = 0f
    private var animator: ValueAnimator? = null

    @Volatile
    var targetLevel: Float = 0f

    @Volatile
    var isSystemOwnedMic: Boolean = false

    var usePrismaticDark: Boolean = false
        set(value) {
            if (field != value) {
                field = value
                invalidate()
            }
        }

    var isCancelTint: Boolean = false
        set(value) {
            if (field != value) {
                field = value
                invalidate()
            }
        }

    var barColor: Int = 0xFF2B7BF4.toInt()
        set(value) {
            field = value
            barPaint.color = value
            invalidate()
        }

    fun start() {
        if (animator?.isRunning == true) return
        val anim = ValueAnimator.ofFloat(0f, 1f).apply {
            duration = 1000L
            repeatCount = ValueAnimator.INFINITE
            interpolator = LinearInterpolator()
            addUpdateListener {
                phaseRad = (phaseRad + 0.22f) % (2f * PI.toFloat())
                val level = targetLevel
                val sysMic = isSystemOwnedMic
                if (usePrismaticDark) {
                    for (i in prismaticBarRatios.indices) {
                        val target = VoiceWaveformMath.prismaticBarTargetRatio(i, level, phaseRad, sysMic)
                        val smooth = if (target > prismaticBarRatios[i]) 0.40f else 0.18f
                        prismaticBarRatios[i] += (target - prismaticBarRatios[i]) * smooth
                    }
                } else {
                    for (i in barRatios.indices) {
                        val target = VoiceWaveformMath.barTargetRatio(i, level, phaseRad, sysMic)
                        val smooth = if (target > barRatios[i]) 0.38f else 0.18f
                        barRatios[i] += (target - barRatios[i]) * smooth
                    }
                }
                invalidate()
            }
        }
        animator = anim
        anim.start()
    }

    fun stop() {
        animator?.cancel()
        animator = null
        targetLevel = 0f
        for (i in barRatios.indices) barRatios[i] = 0.2f
        for (i in prismaticBarRatios.indices) prismaticBarRatios[i] = 0.18f
        invalidate()
    }

    override fun onDetachedFromWindow() {
        stop()
        super.onDetachedFromWindow()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 0f || h <= 0f) return
        if (usePrismaticDark) {
            drawPrismaticCapsule(canvas, w, h)
            return
        }
        val barW = 3f * density
        val gap = 4.5f * density
        val count = barRatios.size
        val totalW = count * barW + (count - 1) * gap
        var x = (w - totalW) * 0.5f
        val cy = h * 0.5f
        val maxH = (h - 4f * density).coerceAtLeast(6f * density)
        val r = barW * 0.5f
        barPaint.color = barColor
        for (i in 0 until count) {
            val bh = (maxH * barRatios[i]).coerceAtLeast(4f * density)
            val top = cy - bh * 0.5f
            canvas.drawRoundRect(x, top, x + barW, top + bh, r, r, barPaint)
            x += barW + gap
        }
    }

    private fun drawPrismaticCapsule(canvas: Canvas, w: Float, h: Float) {
        val inset = capsuleStrokePaint.strokeWidth * 0.5f + 0.5f
        val radius = (h - inset * 2f) * 0.5f
        capsuleBgPaint.color = if (isCancelTint) 0xFF281218.toInt() else 0xFF0E111A.toInt()
        canvas.drawRoundRect(inset, inset, w - inset, h - inset, radius, radius, capsuleBgPaint)
        if (isCancelTint) {
            capsuleStrokePaint.shader = null
            capsuleStrokePaint.color = (barColor and 0x00FFFFFF) or (0xA8 shl 24)
        } else {
            prismaticMatrix.setScale((w - inset * 2f).coerceAtLeast(1f), 1f)
            prismaticMatrix.postTranslate(inset, 0f)
            prismaticUnitShader.setLocalMatrix(prismaticMatrix)
            capsuleStrokePaint.shader = prismaticUnitShader
        }
        canvas.drawRoundRect(inset, inset, w - inset, h - inset, radius, radius, capsuleStrokePaint)

        val count = prismaticBarRatios.size
        val barW = 2.6f * density
        val gap = 3.2f * density
        val totalW = count * barW + (count - 1) * gap
        val startX = (w - totalW) * 0.5f
        val cy = h * 0.5f
        val maxH = (h - 10f * density).coerceAtLeast(6f * density)
        val r = barW * 0.5f
        val activePaint = if (isCancelTint) {
            barPaint.color = barColor
            barPaint
        } else {
            prismaticMatrix.setScale(totalW.coerceAtLeast(1f), 1f)
            prismaticMatrix.postTranslate(startX, 0f)
            prismaticUnitShader.setLocalMatrix(prismaticMatrix)
            prismaticBarPaint.shader = prismaticUnitShader
            prismaticBarPaint
        }
        var x = startX
        for (i in 0 until count) {
            val bh = (maxH * prismaticBarRatios[i]).coerceAtLeast(3f * density)
            val top = cy - bh * 0.5f
            canvas.drawRoundRect(x, top, x + barW, top + bh, r, r, activePaint)
            x += barW + gap
        }
    }
}

/**
 * Top-arch-only prismatic rim drawable for the Prismatic Obsidian voice release pad so the
 * glowing hairline traces the top curve without drawing a colored bar along the screen bottom.
 */
private class PrismaticArchPadDrawable(
    private val fillColor: Int,
    private val cornerRadiusPx: Float,
    private val strokePx: Float,
) : Drawable() {
    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = fillColor
    }
    private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = strokePx
        strokeCap = Paint.Cap.ROUND
    }
    private val unitShader = LinearGradient(
        0f, 0f, 1f, 0f,
        KeyboardSkinCatalog.PRISMATIC_SPECTRUM_COLORS,
        null,
        Shader.TileMode.CLAMP,
    )
    private val shaderMatrix = Matrix()
    private val fillPath = Path()
    private val archPath = Path()
    private val rectF = RectF()
    private val arcRect = RectF()
    private val cornerRadii = floatArrayOf(
        cornerRadiusPx, cornerRadiusPx,
        cornerRadiusPx, cornerRadiusPx,
        0f, 0f, 0f, 0f,
    )

    override fun onBoundsChange(bounds: Rect) {
        super.onBoundsChange(bounds)
        val w = bounds.width().toFloat()
        val h = bounds.height().toFloat()
        if (w <= 0f || h <= 0f) return
        rectF.set(bounds.left.toFloat(), bounds.top.toFloat(), bounds.right.toFloat(), bounds.bottom.toFloat())
        fillPath.reset()
        fillPath.addRoundRect(rectF, cornerRadii, Path.Direction.CW)

        val inset = strokePx * 0.5f
        val r = cornerRadiusPx.coerceAtMost(minOf(w * 0.5f, h)).coerceAtLeast(1f)
        archPath.reset()
        archPath.moveTo(bounds.left + inset, bounds.top + r)
        arcRect.set(bounds.left + inset, bounds.top + inset, bounds.left + inset + r * 2f, bounds.top + inset + r * 2f)
        archPath.arcTo(arcRect, 180f, 90f, false)
        archPath.lineTo(bounds.right - inset - r, bounds.top + inset)
        arcRect.set(bounds.right - inset - r * 2f, bounds.top + inset, bounds.right - inset, bounds.top + inset + r * 2f)
        archPath.arcTo(arcRect, 270f, 90f, false)

        shaderMatrix.setScale(w.coerceAtLeast(1f), 1f)
        shaderMatrix.postTranslate(bounds.left.toFloat(), 0f)
        unitShader.setLocalMatrix(shaderMatrix)
        strokePaint.shader = unitShader
    }

    override fun draw(canvas: Canvas) {
        if (bounds.isEmpty) return
        canvas.drawPath(fillPath, fillPaint)
        canvas.drawPath(archPath, strokePaint)
    }

    override fun setAlpha(alpha: Int) {
        fillPaint.alpha = alpha
        strokePaint.alpha = alpha
    }

    override fun setColorFilter(colorFilter: ColorFilter?) {
        fillPaint.colorFilter = colorFilter
        strokePaint.colorFilter = colorFilter
    }

    @Deprecated("Deprecated in Java")
    override fun getOpacity(): Int = PixelFormat.TRANSLUCENT
}

/**
 * Dual concentric prismatic ring + crisp white high-contrast anchor for active voice orbs
 * (supports both circular full-arc orbs and compact split-screen rounded pills, zero onDraw allocs).
 */
private class PrismaticRingDrawable(
    private val coreColor: Int,
    private val isCompact: Boolean,
    private val cornerRadiusPx: Float,
    private val density: Float,
) : Drawable() {
    private val corePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = coreColor
    }
    private val outerRingPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2.0f * density
    }
    private val innerHaloPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.2f * density
        alpha = 150
    }
    private val linearUnitShader = LinearGradient(
        0f, 0f, 1f, 1f,
        KeyboardSkinCatalog.PRISMATIC_SPECTRUM_COLORS,
        null,
        Shader.TileMode.CLAMP,
    )
    private var sweepShader: SweepGradient? = null
    private val shaderMatrix = Matrix()
    private val rectF = RectF()
    private var cachedCx = -1f
    private var cachedCy = -1f

    override fun onBoundsChange(bounds: Rect) {
        super.onBoundsChange(bounds)
        val w = bounds.width().toFloat()
        val h = bounds.height().toFloat()
        if (w <= 0f || h <= 0f) return
        if (isCompact) {
            shaderMatrix.setScale(w, h)
            shaderMatrix.postTranslate(bounds.left.toFloat(), bounds.top.toFloat())
            linearUnitShader.setLocalMatrix(shaderMatrix)
            outerRingPaint.shader = linearUnitShader
            innerHaloPaint.shader = linearUnitShader
        } else {
            val cx = bounds.exactCenterX()
            val cy = bounds.exactCenterY()
            if (sweepShader == null || cx != cachedCx || cy != cachedCy) {
                cachedCx = cx
                cachedCy = cy
                sweepShader = SweepGradient(cx, cy, KeyboardSkinCatalog.PRISMATIC_SPECTRUM_CLOSED, null)
            }
            shaderMatrix.setRotate(-45f, cx, cy)
            sweepShader?.setLocalMatrix(shaderMatrix)
            outerRingPaint.shader = sweepShader
            innerHaloPaint.shader = sweepShader
        }
    }

    override fun draw(canvas: Canvas) {
        if (bounds.isEmpty) return
        if (isCompact) {
            val outerInset = outerRingPaint.strokeWidth * 0.5f + 0.5f
            val coreInset = 3.2f * density
            rectF.set(
                bounds.left + coreInset,
                bounds.top + coreInset,
                bounds.right - coreInset,
                bounds.bottom - coreInset,
            )
            val coreR = (cornerRadiusPx - coreInset).coerceAtLeast(4f * density)
            canvas.drawRoundRect(rectF, coreR, coreR, corePaint)

            rectF.set(
                bounds.left + outerInset,
                bounds.top + outerInset,
                bounds.right - outerInset,
                bounds.bottom - outerInset,
            )
            canvas.drawRoundRect(rectF, cornerRadiusPx, cornerRadiusPx, outerRingPaint)
        } else {
            val cx = bounds.exactCenterX()
            val cy = bounds.exactCenterY()
            val maxR = minOf(bounds.width(), bounds.height()) * 0.5f
            val outerR = (maxR - outerRingPaint.strokeWidth * 0.5f).coerceAtLeast(1f)
            val innerR = (outerR - 2.6f * density).coerceAtLeast(1f)
            val coreR = (outerR - 4.2f * density).coerceAtLeast(1f)
            canvas.drawCircle(cx, cy, coreR, corePaint)
            canvas.drawCircle(cx, cy, innerR, innerHaloPaint)
            canvas.drawCircle(cx, cy, outerR, outerRingPaint)
        }
    }

    override fun setAlpha(alpha: Int) {
        corePaint.alpha = alpha
        outerRingPaint.alpha = alpha
        innerHaloPaint.alpha = (alpha * 0.6f).roundToInt()
    }

    override fun setColorFilter(colorFilter: ColorFilter?) {
        corePaint.colorFilter = colorFilter
        outerRingPaint.colorFilter = colorFilter
        innerHaloPaint.colorFilter = colorFilter
    }

    @Deprecated("Deprecated in Java")
    override fun getOpacity(): Int = PixelFormat.TRANSLUCENT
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
    var onHoverHaptic: (() -> Unit)? = null

    private var currentPalette: VoiceOverlaySkinPalette = KeyboardSkinCatalog.CLOUD_MIST.voiceOverlay
    private var lastHighlightAction: VoiceOrbAction? = null
    private var lastHighlightLeftZone: Boolean = false
    private var highlightDirty: Boolean = true

    private val arcContainer: FrameLayout
    private val releasePad: LinearLayout
    private val waveformView: VoiceWaveformView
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

        // Bottom release pad for full-screen mode (<= 98dp preserving VoiceOrbGeometry arch clearance)
        waveformView = VoiceWaveformView(context).apply {
            barColor = currentPalette.accentText
            layoutParams = LinearLayout.LayoutParams(dp(96), dp(22)).apply {
                bottomMargin = dp(6)
            }
        }
        releasePadLabel = TextView(context).apply {
            text = DEFAULT_PAD_HINT
            textSize = 12f
            gravity = Gravity.CENTER
            setTextColor(currentPalette.releasePadText)
        }
        releasePad = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            setPadding(dp(16), dp(10), dp(16), dp(10))
            addView(waveformView)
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
        waveformView.usePrismaticDark = palette.usePrismaticDark
        val wfLp = waveformView.layoutParams as? LinearLayout.LayoutParams
        if (wfLp != null) {
            val targetW = dp(if (palette.usePrismaticDark) 132 else 96)
            val targetH = dp(if (palette.usePrismaticDark) 28 else 22)
            if (wfLp.width != targetW || wfLp.height != targetH) {
                wfLp.width = targetW
                wfLp.height = targetH
                waveformView.layoutParams = wfLp
            }
        }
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

    override fun onDetachedFromWindow() {
        waveformView.stop()
        super.onDetachedFromWindow()
    }

    fun setAudioCaptureMode(mode: AudioCaptureMode) {
        waveformView.isSystemOwnedMic = (mode == AudioCaptureMode.SYSTEM_OWNED_MIC)
    }

    fun setAudioLevel(rms: Float) {
        waveformView.targetLevel = VoiceWaveformMath.perceptualLevel(rms)
    }

    fun showOverlay(minHeightPx: Int = 0, hostKeyboardHeightPx: Int = 0, hostWidthPx: Int = 0) {
        val wasOpen = isOverlayOpen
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
        if (!wasOpen) {
            partialCharCount = 0
            waveformView.targetLevel = 0f
        }
        isOverlayOpen = true
        activeAction = null
        minimumHeight = 0
        visibility = View.VISIBLE
        if (isCompactRendered) {
            waveformView.stop()
        } else {
            waveformView.start()
        }
        applyHighlight(null, leftZone = false, force = true)
        requestLayout()
        onOverlayStateChanged?.invoke(true)
    }

    fun hideOverlay() {
        waveformView.stop()
        partialCharCount = 0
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
        if (isOverlayOpen && activeAction == null && !lastHighlightLeftZone) {
            updateReleasePadStyle(null, leftZone = false)
        }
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
        if (isCompactRendered) {
            waveformView.stop()
        } else if (isOverlayOpen) {
            waveformView.start()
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
        val prevAction = lastHighlightAction
        val prevLeftZone = lastHighlightLeftZone
        lastHighlightAction = action
        lastHighlightLeftZone = leftZone
        highlightDirty = false

        if (!force && isOverlayOpen && (action != prevAction || leftZone != prevLeftZone) &&
            (action != null || leftZone)
        ) {
            onHoverHaptic?.invoke()
        }

        if (force) {
            applyOrbSetHighlight(orbContainers, orbViews, action, isCompact = false, animate = false)
            applyOrbSetHighlight(compactOrbContainers, compactOrbViews, action, isCompact = true, animate = false)
        } else if (isCompactRendered) {
            applyOrbSetHighlight(compactOrbContainers, compactOrbViews, action, isCompact = true, animate = true)
        } else {
            applyOrbSetHighlight(orbContainers, orbViews, action, isCompact = false, animate = true)
        }
        updateReleasePadStyle(action, leftZone)
    }

    private fun applyOrbSetHighlight(
        containers: Map<VoiceOrbAction, LinearLayout>,
        textMap: Map<VoiceOrbAction, Pair<TextView, TextView>>,
        action: VoiceOrbAction?,
        isCompact: Boolean,
        animate: Boolean,
    ) {
        val palette = currentPalette
        val anyHot = action != null && containers.containsKey(action)
        for ((orbAction, container) in containers) {
            val isHot = orbAction == action
            val isCancel = orbAction == VoiceOrbAction.CANCEL
            container.background = orbDrawable(isCancel = isCancel, isHot = isHot, isCompact = isCompact)
            val targetScale = when {
                isHot -> if (isCompact) 1.06f else 1.20f
                anyHot -> if (isCompact) 0.96f else 0.90f
                else -> 1.0f
            }
            val targetAlpha = if (anyHot && !isHot) 0.65f else 1.0f
            container.animate().cancel()
            if (animate) {
                container.animate()
                    .scaleX(targetScale)
                    .scaleY(targetScale)
                    .alpha(targetAlpha)
                    .setDuration(150L)
                    .setInterpolator(DecelerateInterpolator(2f))
                    .start()
            } else {
                container.scaleX = targetScale
                container.scaleY = targetScale
                container.alpha = targetAlpha
            }
            container.elevation = when {
                isHot -> dp(9).toFloat()
                anyHot -> dp(2).toFloat()
                else -> dp(3).toFloat()
            }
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
        waveformView.isCancelTint = isCancelZone
        waveformView.barColor = if (isCancelZone) palette.cancelPadText else palette.accentText
        releasePad.background = if (palette.usePrismaticDark && !isCancelZone) {
            PrismaticArchPadDrawable(
                fillColor = fillColor,
                cornerRadiusPx = dp(34).toFloat(),
                strokePx = 1.25f * density,
            )
        } else {
            GradientDrawable().apply {
                setColor(fillColor)
                setStroke(dp(1), borderColor)
                cornerRadii = floatArrayOf(
                    dp(34).toFloat(), dp(34).toFloat(),
                    dp(34).toFloat(), dp(34).toFloat(),
                    0f, 0f, 0f, 0f,
                )
            }
        }
        val (hintText, hintColor) = when {
            isCancelZone -> "松手取消语音输入" to palette.cancelPadText
            action == VoiceOrbAction.POLISH -> "松手执行「智能润色」" to palette.accentText
            action == VoiceOrbAction.TRANSLATE_LEFT ->
                "松手执行「${VoiceLanguageMeta.resolve(leftLang).subLabel}」" to palette.accentText
            action == VoiceOrbAction.TRANSLATE_RIGHT ->
                "松手执行「${VoiceLanguageMeta.resolve(rightLang).subLabel}」" to palette.accentText
            partialCharCount > 0 ->
                "已识别 $partialCharCount 字 · 松手上屏（离开操作区取消）" to palette.releasePadText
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
    ): Drawable {
        val palette = currentPalette
        if (palette.usePrismaticDark && isHot && !isCancel) {
            return PrismaticRingDrawable(
                coreColor = palette.orbActiveBg,
                isCompact = isCompact,
                cornerRadiusPx = dp(22).toFloat(),
                density = density,
            )
        }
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
