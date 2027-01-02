package com.typeneo.settings

import android.content.Context
import android.graphics.Canvas
import android.graphics.ColorFilter
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PixelFormat
import android.graphics.RectF
import android.graphics.drawable.Drawable
import android.graphics.drawable.GradientDrawable
import android.view.Gravity
import android.view.ViewGroup
import android.widget.FrameLayout
import android.widget.ImageView
import kotlin.math.roundToInt

enum class SettingsIconKind {
    KEYBOARD,
    PALETTE,
    VOICE,
    AI_SPARKLE,
    DICT,
    SHIELD,
    UPDATE,
    CHEVRON_RIGHT,
    CHEVRON_LEFT,
    CHECK,
    PLUS,
    SLIDER_TUNE,
    APP_GRID,
    BACKUP,
    MINIMIZE,
    CLOSE,
}

/**
 * Zero-allocation programmatic Canvas vector icon drawable (1.8dp rounded stroke)
 * with optical centering offsets so asymmetric glyphs look visually balanced.
 */
class SettingsIconDrawable(
    private val kind: SettingsIconKind,
    color: Int,
    private val density: Float,
    strokeWidthDp: Float = 1.85f,
) : Drawable() {

    private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
        strokeWidth = strokeWidthDp * density
        this.color = color
    }

    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        this.color = color
    }

    private val path = Path()
    private val rectF = RectF()
    private var iconAlpha: Int = 255

    fun setTintColor(newColor: Int) {
        if (strokePaint.color != newColor) {
            strokePaint.color = newColor
            fillPaint.color = newColor
            invalidateSelf()
        }
    }

    override fun draw(canvas: Canvas) {
        val b = bounds
        val w = b.width().toFloat()
        val h = b.height().toFloat()
        if (w <= 0f || h <= 0f) return

        val s = minOf(w, h)
        val cx = b.left + w * 0.5f
        val cy = b.top + h * 0.5f
        val u = s / 24f

        strokePaint.alpha = (iconAlpha * (strokePaint.color ushr 24) / 255).coerceIn(0, 255)
        fillPaint.alpha = strokePaint.alpha

        fun x(v: Float): Float = cx + (v - 12f) * u
        fun y(v: Float): Float = cy + (v - 12f) * u

        when (kind) {
            SettingsIconKind.CHEVRON_LEFT -> {
                // Optical nudge left by 0.8u so the left-pointing chevron feels centered.
                val ox = -0.8f * u
                path.reset()
                path.moveTo(x(15f) + ox, y(5.5f))
                path.lineTo(x(8.5f) + ox, y(12f))
                path.lineTo(x(15f) + ox, y(18.5f))
                canvas.drawPath(path, strokePaint)
            }

            SettingsIconKind.CHEVRON_RIGHT -> {
                val ox = 0.6f * u
                path.reset()
                path.moveTo(x(9.5f) + ox, y(6.5f))
                path.lineTo(x(15f) + ox, y(12f))
                path.lineTo(x(9.5f) + ox, y(17.5f))
                canvas.drawPath(path, strokePaint)
            }

            SettingsIconKind.CHECK -> {
                path.reset()
                path.moveTo(x(5.5f), y(12.5f))
                path.lineTo(x(10.2f), y(17.2f))
                path.lineTo(x(18.8f), y(7.5f))
                canvas.drawPath(path, strokePaint)
            }

            SettingsIconKind.PLUS -> {
                canvas.drawLine(x(12f), y(5.5f), x(12f), y(18.5f), strokePaint)
                canvas.drawLine(x(5.5f), y(12f), x(18.5f), y(12f), strokePaint)
            }

            SettingsIconKind.MINIMIZE -> {
                canvas.drawLine(x(6.5f), y(12f), x(17.5f), y(12f), strokePaint)
            }

            SettingsIconKind.CLOSE -> {
                canvas.drawLine(x(7f), y(7f), x(17f), y(17f), strokePaint)
                canvas.drawLine(x(17f), y(7f), x(7f), y(17f), strokePaint)
            }

            SettingsIconKind.KEYBOARD -> {
                rectF.set(x(2.5f), y(5.5f), x(21.5f), y(18.5f))
                canvas.drawRoundRect(rectF, 3.2f * u, 3.2f * u, strokePaint)
                val r = 1.0f * u
                canvas.drawCircle(x(6.5f), y(9.5f), r, fillPaint)
                canvas.drawCircle(x(10.2f), y(9.5f), r, fillPaint)
                canvas.drawCircle(x(13.8f), y(9.5f), r, fillPaint)
                canvas.drawCircle(x(17.5f), y(9.5f), r, fillPaint)
                canvas.drawCircle(x(8.2f), y(12.8f), r, fillPaint)
                canvas.drawCircle(x(12f), y(12.8f), r, fillPaint)
                canvas.drawCircle(x(15.8f), y(12.8f), r, fillPaint)
                canvas.drawLine(x(8f), y(15.8f), x(16f), y(15.8f), strokePaint)
            }

            SettingsIconKind.PALETTE -> {
                rectF.set(x(3f), y(3f), x(21f), y(21f))
                canvas.drawArc(rectF, 90f, 270f, false, strokePaint)
                path.reset()
                path.moveTo(x(21f), y(12f))
                path.quadTo(x(21f), y(15.5f), x(17.5f), y(15.5f))
                path.lineTo(x(15.8f), y(15.5f))
                path.quadTo(x(14.2f), y(15.5f), x(14.8f), y(17.6f))
                path.quadTo(x(15.4f), y(20.6f), x(12f), y(21f))
                canvas.drawPath(path, strokePaint)
                val r = 1.25f * u
                canvas.drawCircle(x(7.8f), y(10.6f), r, fillPaint)
                canvas.drawCircle(x(11.4f), y(7.6f), r, fillPaint)
                canvas.drawCircle(x(15.6f), y(9.2f), r, fillPaint)
            }

            SettingsIconKind.VOICE -> {
                rectF.set(x(9f), y(3f), x(15f), y(13.2f))
                canvas.drawRoundRect(rectF, 3f * u, 3f * u, strokePaint)
                rectF.set(x(5.5f), y(6.8f), x(18.5f), y(16.8f))
                canvas.drawArc(rectF, 0f, 180f, false, strokePaint)
                canvas.drawLine(x(12f), y(16.8f), x(12f), y(20.5f), strokePaint)
                canvas.drawLine(x(8.5f), y(20.5f), x(15.5f), y(20.5f), strokePaint)
            }

            SettingsIconKind.AI_SPARKLE -> {
                path.reset()
                path.moveTo(x(11.2f), y(3.2f))
                path.quadTo(x(11.8f), y(9.8f), x(18.2f), y(10.4f))
                path.quadTo(x(11.8f), y(11.0f), x(11.2f), y(17.6f))
                path.quadTo(x(10.6f), y(11.0f), x(4.2f), y(10.4f))
                path.quadTo(x(10.6f), y(9.8f), x(11.2f), y(3.2f))
                path.close()
                canvas.drawPath(path, strokePaint)
                canvas.drawLine(x(18.2f), y(15.2f), x(18.2f), y(20.2f), strokePaint)
                canvas.drawLine(x(15.7f), y(17.7f), x(20.7f), y(17.7f), strokePaint)
            }

            SettingsIconKind.DICT -> {
                path.reset()
                path.moveTo(x(5f), y(18.5f))
                path.lineTo(x(5f), y(5.5f))
                path.quadTo(x(5f), y(3.5f), x(7.2f), y(3.5f))
                path.lineTo(x(19f), y(3.5f))
                path.lineTo(x(19f), y(20.5f))
                path.lineTo(x(7.2f), y(20.5f))
                path.quadTo(x(5f), y(20.5f), x(5f), y(18.5f))
                path.quadTo(x(5f), y(16.6f), x(7.2f), y(16.6f))
                path.lineTo(x(19f), y(16.6f))
                canvas.drawPath(path, strokePaint)
                canvas.drawLine(x(9.2f), y(8.2f), x(15.2f), y(8.2f), strokePaint)
                canvas.drawLine(x(9.2f), y(11.8f), x(13.8f), y(11.8f), strokePaint)
            }

            SettingsIconKind.SHIELD -> {
                path.reset()
                path.moveTo(x(12f), y(3.2f))
                path.lineTo(x(19.2f), y(6.2f))
                path.lineTo(x(19.2f), y(11.8f))
                path.quadTo(x(19.2f), y(17.5f), x(12f), y(20.8f))
                path.quadTo(x(4.8f), y(17.5f), x(4.8f), y(11.8f))
                path.lineTo(x(4.8f), y(6.2f))
                path.close()
                canvas.drawPath(path, strokePaint)
            }

            SettingsIconKind.UPDATE -> {
                rectF.set(x(4.5f), y(4.5f), x(19.5f), y(19.5f))
                canvas.drawArc(rectF, -45f, 305f, false, strokePaint)
                path.reset()
                path.moveTo(x(19.5f), y(4.5f))
                path.lineTo(x(19.5f), y(9.5f))
                path.lineTo(x(14.5f), y(9.5f))
                canvas.drawPath(path, strokePaint)
            }

            SettingsIconKind.SLIDER_TUNE -> {
                canvas.drawLine(x(4f), y(7.5f), x(20f), y(7.5f), strokePaint)
                canvas.drawLine(x(4f), y(12f), x(20f), y(12f), strokePaint)
                canvas.drawLine(x(4f), y(16.5f), x(20f), y(16.5f), strokePaint)
                val r = 2.1f * u
                canvas.drawCircle(x(9f), y(7.5f), r, fillPaint)
                canvas.drawCircle(x(15.5f), y(12f), r, fillPaint)
                canvas.drawCircle(x(10.5f), y(16.5f), r, fillPaint)
            }

            SettingsIconKind.APP_GRID -> {
                rectF.set(x(4.5f), y(4.5f), x(10.2f), y(10.2f))
                canvas.drawRoundRect(rectF, 1.8f * u, 1.8f * u, strokePaint)
                rectF.set(x(13.8f), y(4.5f), x(19.5f), y(10.2f))
                canvas.drawRoundRect(rectF, 1.8f * u, 1.8f * u, strokePaint)
                rectF.set(x(4.5f), y(13.8f), x(10.2f), y(19.5f))
                canvas.drawRoundRect(rectF, 1.8f * u, 1.8f * u, strokePaint)
                rectF.set(x(13.8f), y(13.8f), x(19.5f), y(19.5f))
                canvas.drawRoundRect(rectF, 1.8f * u, 1.8f * u, strokePaint)
            }

            SettingsIconKind.BACKUP -> {
                path.reset()
                path.moveTo(x(12f), y(4.5f))
                path.lineTo(x(12f), y(14.5f))
                path.moveTo(x(8f), y(10.5f))
                path.lineTo(x(12f), y(14.5f))
                path.lineTo(x(16f), y(10.5f))
                path.moveTo(x(5f), y(16.5f))
                path.lineTo(x(5f), y(19f))
                path.lineTo(x(19f), y(19f))
                path.lineTo(x(19f), y(16.5f))
                canvas.drawPath(path, strokePaint)
            }
        }
    }

    override fun setAlpha(alpha: Int) {
        iconAlpha = alpha.coerceIn(0, 255)
        invalidateSelf()
    }

    override fun setColorFilter(colorFilter: ColorFilter?) {
        strokePaint.colorFilter = colorFilter
        fillPaint.colorFilter = colorFilter
        invalidateSelf()
    }

    @Deprecated("Deprecated in Java")
    override fun getOpacity(): Int = PixelFormat.TRANSLUCENT

    companion object {
        fun createBadge(
            context: Context,
            kind: SettingsIconKind,
            iconColor: Int,
            bgColor: Int,
            badgeSizeDp: Int = 34,
            iconSizeDp: Int = 18,
            radiusDp: Float = 10f,
        ): FrameLayout {
            val d = context.resources.displayMetrics.density
            val badgePx = (badgeSizeDp * d).roundToInt()
            val iconPx = (iconSizeDp * d).roundToInt()
            return FrameLayout(context).apply {
                layoutParams = ViewGroup.LayoutParams(badgePx, badgePx)
                background = GradientDrawable().apply {
                    setColor(bgColor)
                    cornerRadius = radiusDp * d
                }
                addView(
                    ImageView(context).apply {
                        setImageDrawable(SettingsIconDrawable(kind, iconColor, d))
                        scaleType = ImageView.ScaleType.FIT_CENTER
                        layoutParams = FrameLayout.LayoutParams(iconPx, iconPx, Gravity.CENTER)
                    },
                )
            }
        }
    }
}
