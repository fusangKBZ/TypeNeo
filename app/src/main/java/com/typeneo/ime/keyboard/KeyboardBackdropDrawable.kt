package com.typeneo.ime.keyboard

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ColorFilter
import android.graphics.LinearGradient
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PixelFormat
import android.graphics.RadialGradient
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.drawable.Drawable
import com.typeneo.settings.KeyboardSkinCatalog
import com.typeneo.settings.KeyboardSkinSpec
import com.typeneo.settings.SkinDecorKind
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sin

/**
 * Shared vector sparkle/star helpers used across keyboard backdrop, keycaps,
 * floating icons, and settings preview with zero per-frame allocations.
 */
object SkinSparkleDrawer {
    private val sharedPath = Path()

    fun drawEightRayStarburst(
        canvas: Canvas,
        cx: Float,
        cy: Float,
        radius: Float,
        color: Int,
        paint: Paint,
        linePaint: Paint,
    ) {
        val prevColor = paint.color
        val prevStyle = paint.style
        paint.style = Paint.Style.FILL
        paint.color = color
        linePaint.style = Paint.Style.STROKE
        linePaint.strokeCap = Paint.Cap.ROUND
        linePaint.strokeWidth = max(1.2f, radius * 0.28f)
        linePaint.color = color
        for (i in 0 until 8) {
            val ang = Math.toRadians(-12.0 + i * 45.0)
            val ex = cx + (cos(ang) * radius).toFloat()
            val ey = cy + (sin(ang) * radius).toFloat()
            canvas.drawLine(cx, cy, ex, ey, linePaint)
        }
        canvas.drawCircle(cx, cy, max(1f, radius * 0.28f), paint)
        paint.color = prevColor
        paint.style = prevStyle
    }

    fun drawFourPointStar(
        canvas: Canvas,
        cx: Float,
        cy: Float,
        radius: Float,
        color: Int,
        paint: Paint,
        innerRatio: Float = 0.30f,
    ) {
        val prevColor = paint.color
        val prevStyle = paint.style
        paint.style = Paint.Style.FILL
        paint.color = color
        val path = sharedPath
        path.reset()
        for (i in 0 until 8) {
            val ang = Math.toRadians(-90.0 + i * 45.0)
            val r = if (i % 2 == 0) radius else radius * innerRatio
            val px = cx + (cos(ang) * r).toFloat()
            val py = cy + (sin(ang) * r).toFloat()
            if (i == 0) path.moveTo(px, py) else path.lineTo(px, py)
        }
        path.close()
        canvas.drawPath(path, paint)
        paint.color = prevColor
        paint.style = prevStyle
    }
}

/**
 * Allocation-free unified backdrop drawable rendering preset skin gradients,
 * subtle pleated/starlight decorations, centered-right character sprites, or
 * user-selected `CenterCrop` background photos with an adjustable readability veil.
 */
class KeyboardBackdropDrawable : Drawable() {
    var skin: KeyboardSkinSpec = KeyboardSkinCatalog.CLOUD_MIST
        set(value) {
            if (field.id != value.id) {
                field = value
                cachedGradSkinId = null
                invalidateSelf()
            }
        }

    var customBgBitmap: Bitmap? = null
        set(value) {
            if (field !== value) {
                field = value
                invalidateSelf()
            }
        }

    var characterBitmap: Bitmap? = null
        set(value) {
            if (field !== value) {
                field = value
                invalidateSelf()
            }
        }

    var bgVeilOpacity: Float = 0.24f
        set(value) {
            val clamped = value.coerceIn(KeyboardSkinCatalog.MIN_BG_VEIL_OPACITY, KeyboardSkinCatalog.MAX_BG_VEIL_OPACITY)
            if (field != clamped) {
                field = clamped
                invalidateSelf()
            }
        }

    var effectiveIsDark: Boolean = false
        set(value) {
            if (field != value) {
                field = value
                invalidateSelf()
            }
        }

    /** Floating transparent headroom above the IME hairline (never painted by backdrop). */
    var transparentTopPx: Int = 0
        set(value) {
            val safe = value.coerceAtLeast(0)
            if (field != safe) {
                field = safe
                invalidateSelf()
            }
        }

    /** Optional anchor top inside bounds (e.g. `topBarRow.top` so float slot stays uncluttered or docked AskAI doesn't stretch photo). */
    var contentTopPx: Int = 0
        set(value) {
            val safe = value.coerceAtLeast(0)
            if (field != safe) {
                field = safe
                cachedGradSkinId = null
                invalidateSelf()
            }
        }

    /** Optional keyboard key-area top inside bounds for ideal character sprite framing. */
    var keyAreaTopPx: Int = 0
        set(value) {
            val safe = value.coerceAtLeast(0)
            if (field != safe) {
                field = safe
                invalidateSelf()
            }
        }

    var dockSubPanelOpen: Boolean = false
        set(value) {
            if (field != value) {
                field = value
                invalidateSelf()
            }
        }

    private val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val bitmapPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
    private val veilPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val decorPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val decorLinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
    private val haloPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val srcRect = Rect()
    private val dstRectF = RectF()
    private val drawMatrix = Matrix()

    private var cachedGradSkinId: String? = null
    private var cachedGradW: Int = -1
    private var cachedGradH: Int = -1
    private var cachedGradTop: Int = -1
    private var cachedGradShader: LinearGradient? = null

    private var cachedHaloW: Int = -1
    private var cachedHaloH: Int = -1
    private var cachedHaloColor: Int = 0
    private var cachedHaloShader: RadialGradient? = null

    fun clearBitmaps() {
        customBgBitmap = null
        characterBitmap = null
        invalidateSelf()
    }

    override fun draw(canvas: Canvas) {
        val b = bounds
        val w = b.width()
        val h = b.height()
        if (w <= 0 || h <= 0) return

        val top = contentTopPx.coerceIn(0, h - 1)
        val clearTop = transparentTopPx.coerceIn(0, top)
        val drawH = (h - top).coerceAtLeast(1)

        val bgBmp = customBgBitmap
        if (bgBmp != null && !bgBmp.isRecycled) {
            // Leave [0, clearTop) 100% transparent for floating pinyin overlay; only fill non-floating gap (e.g. AskAI dock)
            if (top > clearTop) {
                bgPaint.shader = null
                bgPaint.color = if (effectiveIsDark) 0xFF161920.toInt() else 0xFFEBEEF2.toInt()
                canvas.drawRect(b.left.toFloat(), (b.top + clearTop).toFloat(), b.right.toFloat(), (b.top + top).toFloat(), bgPaint)
            }
            // CenterCrop matrix draw
            val bw = bgBmp.width.toFloat().coerceAtLeast(1f)
            val bh = bgBmp.height.toFloat().coerceAtLeast(1f)
            val scale = max(w / bw, drawH / bh)
            val dx = (w - bw * scale) * 0.5f
            val dy = (drawH - bh * scale) * 0.5f
            canvas.save()
            canvas.clipRect(b.left, b.top + top, b.right, b.bottom)
            drawMatrix.reset()
            drawMatrix.setScale(scale, scale)
            drawMatrix.postTranslate(b.left + dx, b.top + top + dy)
            bitmapPaint.alpha = 255
            canvas.drawBitmap(bgBmp, drawMatrix, bitmapPaint)
            // Readability veil scrim
            val effectiveVeil = if (dockSubPanelOpen) max(bgVeilOpacity, 0.45f) else bgVeilOpacity
            val veilAlpha = (effectiveVeil * 255f).roundToInt().coerceIn(0, 210)
            if (veilAlpha > 0) {
                veilPaint.color = if (effectiveIsDark) {
                    Color.argb(veilAlpha, 12, 16, 24)
                } else {
                    Color.argb(veilAlpha, 255, 255, 255)
                }
                canvas.drawRect(b.left.toFloat(), (b.top + top).toFloat(), b.right.toFloat(), b.bottom.toFloat(), veilPaint)
            }
            canvas.restore()
            return
        }

        // Preset skin solid or vertical gradient (leave [0, clearTop) 100% transparent)
        val colors = skin.bgColors
        if (top > clearTop) {
            bgPaint.shader = null
            bgPaint.color = colors.firstOrNull() ?: 0xFFEEF1F5.toInt()
            canvas.drawRect(b.left.toFloat(), (b.top + clearTop).toFloat(), b.right.toFloat(), (b.top + top).toFloat(), bgPaint)
        }
        if (colors.size <= 1) {
            bgPaint.shader = null
            bgPaint.color = colors.firstOrNull() ?: 0xFFEEF1F5.toInt()
        } else {
            if (cachedGradSkinId != skin.id || cachedGradW != w || cachedGradH != drawH || cachedGradTop != top || cachedGradShader == null) {
                cachedGradSkinId = skin.id
                cachedGradW = w
                cachedGradH = drawH
                cachedGradTop = top
                cachedGradShader = LinearGradient(
                    0f, (b.top + top).toFloat(),
                    0f, b.bottom.toFloat(),
                    colors,
                    null,
                    Shader.TileMode.CLAMP,
                )
            }
            bgPaint.shader = cachedGradShader
        }
        canvas.drawRect(b.left.toFloat(), (b.top + top).toFloat(), b.right.toFloat(), b.bottom.toFloat(), bgPaint)

        if (dockSubPanelOpen) return

        val charTop = if (keyAreaTopPx > top && keyAreaTopPx < h - 40) keyAreaTopPx else top
        val areaH = (h - charTop).coerceAtLeast(1)

        when (skin.decorKind) {
            SkinDecorKind.AURORA_GLOW -> drawAuroraGlow(canvas, b.left.toFloat(), (b.top + top).toFloat(), w.toFloat(), drawH.toFloat())
            SkinDecorKind.PLEATED_CREAM_LACE -> drawPleatedCreamLace(canvas, b.left.toFloat(), (b.top + charTop).toFloat(), w.toFloat(), areaH.toFloat())
            SkinDecorKind.NEBULA_STARS -> drawNebulaStars(canvas, b.left.toFloat(), (b.top + charTop).toFloat(), w.toFloat(), areaH.toFloat())
            SkinDecorKind.NONE -> Unit
        }

        val charBmp = characterBitmap
        if (charBmp != null && !charBmp.isRecycled) {
            val cw = charBmp.width.toFloat().coerceAtLeast(1f)
            val ch = charBmp.height.toFloat().coerceAtLeast(1f)
            val targetH = areaH * 0.96f
            val targetW = cw * (targetH / ch)
            val drawLeft = b.left + w * 0.56f - targetW * 0.5f
            val drawTop = b.top + charTop + (areaH - targetH) + areaH * 0.01f
            srcRect.set(0, 0, charBmp.width, charBmp.height)
            dstRectF.set(drawLeft, drawTop, drawLeft + targetW, drawTop + targetH)
            canvas.save()
            canvas.clipRect(b.left, b.top + charTop, b.right, b.bottom)
            bitmapPaint.alpha = 242
            canvas.drawBitmap(charBmp, srcRect, dstRectF, bitmapPaint)
            canvas.restore()
        }
    }

    private fun drawAuroraGlow(canvas: Canvas, left: Float, top: Float, w: Float, h: Float) {
        ensureHalo(w, h, 0x385478FF, left + w * 0.25f, top + h * 0.22f, max(w, h) * 0.55f)
        canvas.drawCircle(left + w * 0.25f, top + h * 0.22f, max(w, h) * 0.55f, haloPaint)
    }

    private fun drawPleatedCreamLace(canvas: Canvas, left: Float, top: Float, w: Float, h: Float) {
        // Delicate airy vertical pleated bands
        val pleats = 12
        val pw = w / pleats
        for (i in 0 until pleats) {
            val x0 = left + i * pw
            decorPaint.style = Paint.Style.FILL
            decorPaint.color = if (i % 2 == 0) 0x22FFFDF9 else 0x0ABA865C
            canvas.drawRect(x0, top, x0 + pw * 0.52f, top + h, decorPaint)
        }
        // Soft sunlit radial cream halo behind DeepSeek-chan
        val haloR = max(w, h) * 0.42f
        val haloCx = left + w * 0.56f
        val haloCy = top + h * 0.56f
        ensureHalo(w, h, 0xD8FFFDF9.toInt(), haloCx, haloCy, haloR)
        canvas.drawCircle(haloCx, haloCy, haloR, haloPaint)

        // Delicate bottom cream lace scallop trim
        val scallopR = h * 0.042f
        val step = scallopR * 1.75f
        decorPaint.color = 0x7AFFFDF9
        var sx = left
        while (sx < left + w + scallopR) {
            canvas.drawCircle(sx, top + h - scallopR * 0.15f, scallopR, decorPaint)
            sx += step
        }

        // Subtle warm sparkles in empty margins
        SkinSparkleDrawer.drawEightRayStarburst(
            canvas, left + w * 0.12f, top + h * 0.36f, h * 0.022f, 0x8AE2945A.toInt(), decorPaint, decorLinePaint,
        )
        SkinSparkleDrawer.drawEightRayStarburst(
            canvas, left + w * 0.88f, top + h * 0.32f, h * 0.024f, 0x90E2945A.toInt(), decorPaint, decorLinePaint,
        )
        SkinSparkleDrawer.drawEightRayStarburst(
            canvas, left + w * 0.24f, top + h * 0.12f, h * 0.015f, 0x6EC6946C, decorPaint, decorLinePaint,
        )
        SkinSparkleDrawer.drawEightRayStarburst(
            canvas, left + w * 0.78f, top + h * 0.14f, h * 0.015f, 0x6EC6946C, decorPaint, decorLinePaint,
        )
    }

    private fun drawNebulaStars(canvas: Canvas, left: Float, top: Float, w: Float, h: Float) {
        // Bright white-lilac radial halo behind Gemini-chan
        val haloR = max(w, h) * 0.44f
        val haloCx = left + w * 0.56f
        val haloCy = top + h * 0.56f
        ensureHalo(w, h, 0xDDFFFDFF.toInt(), haloCx, haloCy, haloR)
        canvas.drawCircle(haloCx, haloCy, haloR, haloPaint)

        // Delicate 4-point Gemini stars
        SkinSparkleDrawer.drawFourPointStar(canvas, left + w * 0.13f, top + h * 0.36f, h * 0.032f, 0x949A7CF6.toInt(), decorPaint)
        SkinSparkleDrawer.drawFourPointStar(canvas, left + w * 0.87f, top + h * 0.34f, h * 0.034f, 0x966FA4FA.toInt(), decorPaint)
        SkinSparkleDrawer.drawFourPointStar(canvas, left + w * 0.24f, top + h * 0.12f, h * 0.022f, 0xAAF2C14E.toInt(), decorPaint)
        SkinSparkleDrawer.drawFourPointStar(canvas, left + w * 0.79f, top + h * 0.14f, h * 0.022f, 0xAAF2C14E.toInt(), decorPaint)
        SkinSparkleDrawer.drawFourPointStar(canvas, left + w * 0.90f, top + h * 0.78f, h * 0.020f, 0x809A7CF6.toInt(), decorPaint)
        SkinSparkleDrawer.drawFourPointStar(canvas, left + w * 0.10f, top + h * 0.80f, h * 0.020f, 0x7A6FA4FA, decorPaint)
    }

    private fun ensureHalo(w: Float, h: Float, color: Int, cx: Float, cy: Float, radius: Float) {
        val wi = w.roundToInt()
        val hi = h.roundToInt()
        if (cachedHaloW != wi || cachedHaloH != hi || cachedHaloColor != color || cachedHaloShader == null) {
            cachedHaloW = wi
            cachedHaloH = hi
            cachedHaloColor = color
            cachedHaloShader = RadialGradient(
                cx, cy, radius.coerceAtLeast(1f),
                color, color and 0x00FFFFFF,
                Shader.TileMode.CLAMP,
            )
        }
        haloPaint.shader = cachedHaloShader
    }

    override fun setAlpha(alpha: Int) {
        // Backdrop stays crisp; key opacity is controlled independently on keycaps.
    }

    override fun setColorFilter(colorFilter: ColorFilter?) {
        bitmapPaint.colorFilter = colorFilter
    }

    @Deprecated("Deprecated in Java")
    override fun getOpacity(): Int = PixelFormat.TRANSLUCENT
}
