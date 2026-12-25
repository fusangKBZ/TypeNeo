package com.typeneo.ime.topbar

import android.graphics.Canvas
import android.graphics.ColorFilter
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PixelFormat
import android.graphics.RectF
import android.graphics.Typeface
import android.graphics.drawable.Drawable

/**
 * Monochrome linear vector icons aligned to the 24x24 SVG paths in `typeneo_14_wave_0-v2.html`
 * (`TB_SVGS` + `candExpandBtn`).
 */
class TopBarIconDrawable(
    private val iconId: String,
    private val color: Int,
    private val density: Float,
) : Drawable() {

    private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
        color = this@TopBarIconDrawable.color
    }

    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = this@TopBarIconDrawable.color
    }

    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = this@TopBarIconDrawable.color
        textAlign = Paint.Align.CENTER
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
    }

    override fun draw(canvas: Canvas) {
        val b = bounds
        val w = b.width().toFloat()
        val h = b.height().toFloat()
        if (w <= 0f || h <= 0f) return

        val size = minOf(w, h)
        val scale = size / 24f
        val ox = b.left + (w - size) * 0.5f
        val oy = b.top + (h - size) * 0.5f

        val baseStroke = when (iconId) {
            "hide", "expand_right", "expand_down", "close_x" -> 1.95f
            else -> 1.8f
        }
        strokePaint.strokeWidth = baseStroke
        strokePaint.color = color
        fillPaint.color = color
        textPaint.color = color

        canvas.save()
        canvas.translate(ox, oy)
        canvas.scale(scale, scale)

        when (iconId) {
            "menu" -> {
                val rx = 1.8f
                canvas.drawRoundRect(RectF(3f, 3f, 10f, 10f), rx, rx, strokePaint)
                canvas.drawRoundRect(RectF(14f, 3f, 21f, 10f), rx, rx, strokePaint)
                canvas.drawRoundRect(RectF(3f, 14f, 10f, 21f), rx, rx, strokePaint)
                canvas.drawRoundRect(RectF(14f, 14f, 21f, 21f), rx, rx, strokePaint)
            }

            "emoji" -> {
                canvas.drawCircle(12f, 12f, 9f, strokePaint)
                val smile = Path().apply {
                    moveTo(8.5f, 14.5f)
                    cubicTo(9.5f, 16f, 10.7f, 16.5f, 12f, 16.5f)
                    cubicTo(13.3f, 16.5f, 14.5f, 16f, 15.5f, 14.5f)
                }
                canvas.drawPath(smile, strokePaint)
                canvas.drawCircle(9f, 10f, 0.95f, fillPaint)
                canvas.drawCircle(15f, 10f, 0.95f, fillPaint)
            }

            "cursor" -> {
                canvas.drawLine(12f, 5f, 12f, 19f, strokePaint)
                canvas.drawLine(9f, 5f, 15f, 5f, strokePaint)
                canvas.drawLine(9f, 19f, 15f, 19f, strokePaint)
                val left = Path().apply {
                    moveTo(5f, 9f)
                    lineTo(2f, 12f)
                    lineTo(5f, 15f)
                }
                val right = Path().apply {
                    moveTo(19f, 9f)
                    lineTo(22f, 12f)
                    lineTo(19f, 15f)
                }
                canvas.drawPath(left, strokePaint)
                canvas.drawPath(right, strokePaint)
            }

            "clip" -> {
                canvas.drawRoundRect(RectF(6f, 4f, 18f, 20f), 2f, 2f, strokePaint)
                canvas.drawLine(9f, 4.5f, 15f, 4.5f, strokePaint)
                canvas.drawLine(9f, 10f, 15f, 10f, strokePaint)
                canvas.drawLine(9f, 14f, 13f, 14f, strokePaint)
            }

            "rewrite" -> {
                val star = Path().apply {
                    moveTo(12f, 3f)
                    lineTo(13.7f, 7.3f)
                    lineTo(18f, 9f)
                    lineTo(13.7f, 10.7f)
                    lineTo(12f, 15f)
                    lineTo(10.3f, 10.7f)
                    lineTo(6f, 9f)
                    lineTo(10.3f, 7.3f)
                    close()
                }
                canvas.drawPath(star, strokePaint)
                canvas.drawLine(5f, 19f, 19f, 19f, strokePaint)
            }

            "ask" -> {
                val bubble = Path().apply {
                    arcTo(RectF(4f, 3f, 20f, 19f), 145f, 315f, true)
                    lineTo(4.8f, 20.5f)
                    close()
                }
                canvas.drawPath(bubble, strokePaint)
                val q = Path().apply {
                    moveTo(9.6f, 9.2f)
                    cubicTo(9.6f, 7.2f, 14.4f, 7.2f, 14.4f, 9.8f)
                    cubicTo(14.4f, 11.4f, 12f, 11.8f, 12f, 13.4f)
                }
                canvas.drawPath(q, strokePaint)
                canvas.drawCircle(12f, 16.0f, 0.8f, fillPaint)
            }

            "hide", "expand_down" -> {
                val chev = Path().apply {
                    moveTo(6f, 9f)
                    lineTo(12f, 15f)
                    lineTo(18f, 9f)
                }
                canvas.drawPath(chev, strokePaint)
            }

            "expand_right" -> {
                val chev = Path().apply {
                    moveTo(9f, 6f)
                    lineTo(15f, 12f)
                    lineTo(9f, 18f)
                }
                canvas.drawPath(chev, strokePaint)
            }

            "close_x" -> {
                canvas.drawLine(18f, 6f, 6f, 18f, strokePaint)
                canvas.drawLine(6f, 6f, 18f, 18f, strokePaint)
            }

            "num" -> {
                textPaint.textSize = 10.5f
                canvas.drawText("123", 12f, 15.8f, textPaint)
            }

            "sym" -> {
                textPaint.textSize = 12f
                canvas.drawText("符", 12f, 16.2f, textPaint)
            }

            else -> {
                canvas.drawCircle(12f, 12f, 4f, strokePaint)
            }
        }

        canvas.restore()
    }

    override fun setAlpha(alpha: Int) {
        strokePaint.alpha = alpha
        fillPaint.alpha = alpha
        textPaint.alpha = alpha
    }

    override fun setColorFilter(colorFilter: ColorFilter?) {
        strokePaint.colorFilter = colorFilter
        fillPaint.colorFilter = colorFilter
        textPaint.colorFilter = colorFilter
    }

    @Deprecated("Deprecated in Java")
    override fun getOpacity(): Int = PixelFormat.TRANSLUCENT

    override fun getIntrinsicWidth(): Int = (20f * density + 0.5f).toInt()
    override fun getIntrinsicHeight(): Int = (20f * density + 0.5f).toInt()
}
