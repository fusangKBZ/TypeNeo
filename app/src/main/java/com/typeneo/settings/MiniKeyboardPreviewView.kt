package com.typeneo.settings

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.BitmapShader
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.Typeface
import android.view.View
import com.typeneo.ime.keyboard.KeyboardBackdropDrawable
import com.typeneo.ime.keyboard.SkinSparkleDrawer
import kotlin.math.min

/**
 * Live interactive miniature keyboard + floating icon preview widget used in
 * `SettingsViewRoute.KEYBOARD_SKINS` so dragging opacity/veil sliders updates
 * at 60 fps without rebuilding the SettingsActivity view hierarchy.
 */
class MiniKeyboardPreviewView(context: Context) : View(context) {
    private val density = resources.displayMetrics.density
    private val backdrop = KeyboardBackdropDrawable()

    var skin: KeyboardSkinSpec = KeyboardSkinCatalog.CLOUD_MIST
        set(value) {
            if (field.id != value.id) {
                field = value
                backdrop.skin = value
                cachedCharResId = 0
                cachedAvatarResId = 0
                cachedCharBmp = null
                cachedAvatarBmp = null
                loadPresetBitmaps()
                invalidate()
            }
        }

    var customBgBitmap: Bitmap? = null
        set(value) {
            field = value
            backdrop.customBgBitmap = if (customBgEnabled) value else null
            invalidate()
        }

    var customBgEnabled: Boolean = false
        set(value) {
            field = value
            backdrop.customBgBitmap = if (value) customBgBitmap else null
            if (value) {
                backdrop.characterBitmap = null
            } else {
                loadPresetBitmaps()
            }
            invalidate()
        }

    var customFloatIconBitmap: Bitmap? = null
        set(value) {
            field = value
            invalidate()
        }

    var keyOpacity: Float = 1.0f
        set(value) {
            field = value.coerceIn(KeyboardSkinCatalog.MIN_KEY_OPACITY, KeyboardSkinCatalog.MAX_KEY_OPACITY)
            invalidate()
        }

    var bgVeilOpacity: Float = 0.24f
        set(value) {
            field = value.coerceIn(KeyboardSkinCatalog.MIN_BG_VEIL_OPACITY, KeyboardSkinCatalog.MAX_BG_VEIL_OPACITY)
            backdrop.bgVeilOpacity = field
            invalidate()
        }

    var effectiveIsDark: Boolean = false
        set(value) {
            field = value
            backdrop.effectiveIsDark = value
            invalidate()
        }

    private var cachedCharResId: Int = 0
    private var cachedCharBmp: Bitmap? = null
    private var cachedAvatarResId: Int = 0
    private var cachedAvatarBmp: Bitmap? = null

    private val rect = RectF()
    private val clipPath = android.graphics.Path()
    private val keyPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        typeface = Typeface.DEFAULT_BOLD
    }
    private val barPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val avatarPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
    private val shadowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val sparkleFill = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val sparkleLine = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
    private val matrix = Matrix()
    private val prismaticShader = LinearGradient(
        0f, 0f, 1f, 1f,
        KeyboardSkinCatalog.PRISMATIC_SPECTRUM_COLORS,
        null,
        Shader.TileMode.CLAMP,
    )
    private val prismaticStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        shader = prismaticShader
    }

    init {
        loadPresetBitmaps()
    }

    private fun loadPresetBitmaps() {
        val previewW = (width.takeIf { it > 0 } ?: (180f * density).toInt()).coerceAtLeast(160)
        val previewH = (height.takeIf { it > 0 } ?: (178f * density).toInt()).coerceAtLeast(160)
        val charResId = KeyboardSkinCatalog.resolveDrawableResId(skin.kbdCharResName)
        if (charResId != cachedCharResId) {
            cachedCharResId = charResId
            cachedCharBmp = if (charResId != 0) {
                com.typeneo.ime.skin.SkinBitmapCache.decodeDrawable(
                    resources,
                    charResId,
                    reqWidthPx = previewW,
                    reqHeightPx = previewH,
                )
            } else {
                null
            }
        }
        backdrop.characterBitmap = if (customBgEnabled) null else cachedCharBmp

        val avResId = KeyboardSkinCatalog.resolveDrawableResId(skin.floatIcon.idleAvatarResName)
        if (avResId != cachedAvatarResId) {
            cachedAvatarResId = avResId
            val avPx = (48f * density).toInt().coerceAtLeast(96)
            cachedAvatarBmp = if (avResId != 0) {
                com.typeneo.ime.skin.SkinBitmapCache.decodeDrawable(
                    resources,
                    avResId,
                    reqWidthPx = avPx,
                    reqHeightPx = avPx,
                )
            } else {
                null
            }
        }
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val desiredH = (178f * density).toInt()
        val w = MeasureSpec.getSize(widthMeasureSpec)
        val h = resolveSize(desiredH, heightMeasureSpec)
        setMeasuredDimension(w, h)
    }

    var cornerRadiusDp: Float = KeyboardSkinCatalog.computeConcentricRadiusDp(
        outerRadiusDp = ZeroClipDefaults.MODERN_CARD_RADIUS_DP.toFloat(),
        borderWidthDp = 0.5f,
        paddingDp = 8f,
        minRadiusDp = 8f,
    )
        set(value) {
            if (field != value) {
                field = value.coerceAtLeast(4f)
                invalidate()
            }
        }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 0f || h <= 0f) return

        val cornerR = cornerRadiusDp * density
        val topBarH = 26f * density

        // Clip rounded miniature keyboard card
        canvas.save()
        rect.set(0f, 0f, w, h)
        clipPath.reset()
        clipPath.addRoundRect(rect, cornerR, cornerR, android.graphics.Path.Direction.CW)
        canvas.clipPath(clipPath)

        backdrop.skin = skin
        backdrop.bgVeilOpacity = bgVeilOpacity
        backdrop.effectiveIsDark = effectiveIsDark
        backdrop.contentTopPx = 0
        backdrop.keyAreaTopPx = topBarH.toInt()
        backdrop.setBounds(0, 0, width, height)
        backdrop.draw(canvas)

        // TopBar band
        val barColor = if (customBgEnabled) {
            if (effectiveIsDark) 0x80181C24.toInt() else 0xA8FFFFFF.toInt()
        } else {
            skin.topBarBg
        }
        keyPaint.shader = null
        keyPaint.color = barColor
        canvas.drawRect(0f, 0f, w, topBarH, keyPaint)
        strokePaint.color = if (customBgEnabled) {
            if (effectiveIsDark) 0x33FFFFFF else 0x33000000
        } else {
            skin.topBarBorder
        }
        strokePaint.strokeWidth = density.coerceAtLeast(1f)
        canvas.drawLine(0f, topBarH, w, topBarH, strokePaint)

        val textColor = if (customBgEnabled) {
            if (effectiveIsDark) 0xFFF4F7FC.toInt() else 0xFF1A1D22.toInt()
        } else {
            skin.textColor
        }
        val accentColor = if (customBgEnabled) {
            if (effectiveIsDark) 0xFF4C94FF.toInt() else 0xFF2B7BF4.toInt()
        } else {
            skin.accent
        }
        textPaint.textSize = 10.5f * density
        textPaint.color = accentColor
        canvas.drawText("TypeNeo", 38f * density, topBarH * 0.66f, textPaint)
        textPaint.color = textColor
        canvas.drawText("皮肤", 82f * density, topBarH * 0.66f, textPaint)
        canvas.drawText("预览", 112f * density, topBarH * 0.66f, textPaint)

        // Mini keys
        val baseKeyNormal = if (customBgEnabled) {
            if (effectiveIsDark) 0xFF202633.toInt() else 0xFFFFFFFF.toInt()
        } else {
            skin.keyNormal
        }
        val baseKeyFn = if (customBgEnabled) {
            if (effectiveIsDark) 0xFF171B24.toInt() else 0xFFE3E7EE.toInt()
        } else {
            skin.keyFn
        }
        val keyNormal = KeyboardSkinCatalog.applyAlpha(baseKeyNormal, keyOpacity)
        val keyFn = KeyboardSkinCatalog.applyAlpha(baseKeyFn, keyOpacity)
        val keyRim = if (customBgEnabled) {
            if (effectiveIsDark) 0x33FFFFFF else 0x33000000
        } else {
            skin.keyStroke
        }
        val keyR = 5.5f * density
        val padH = 8f * density
        val padTop = topBarH + 8f * density
        val padBot = 9f * density
        val gapX = 5f * density
        val gapY = 5.5f * density
        val rowH = ((h - padTop - padBot - gapY * 3f) / 4f).coerceAtLeast(14f * density)

        val rowLabels = listOf(
            listOf("QW" to false, "ER" to false, "TY" to false, "UI" to false, "OP" to false),
            listOf("AS" to false, "DF" to false, "GH" to false, "JK" to false, "L" to false),
            listOf("、" to true, "ZX" to false, "CV" to false, "BN" to false, "M" to false, "⌫" to true),
        )
        for ((rIdx, row) in rowLabels.withIndex()) {
            val y = padTop + rIdx * (rowH + gapY)
            val usableW = w - padH * 2f - gapX * (row.size - 1)
            val kw = usableW / row.size
            var x = padH
            for ((lbl, isFn) in row) {
                rect.set(x, y, x + kw, y + rowH)
                shadowPaint.color = KeyboardSkinCatalog.applyAlpha(skin.shadowColor, keyOpacity.coerceAtLeast(0.3f))
                canvas.drawRoundRect(rect.left, rect.top + 0.8f * density, rect.right, rect.bottom + 0.8f * density, keyR, keyR, shadowPaint)
                keyPaint.color = if (isFn) keyFn else keyNormal
                canvas.drawRoundRect(rect, keyR, keyR, keyPaint)
                if (keyRim != 0) {
                    strokePaint.color = keyRim
                    strokePaint.strokeWidth = 0.8f * density
                    canvas.drawRoundRect(rect, keyR, keyR, strokePaint)
                }
                textPaint.color = textColor
                textPaint.textSize = 10.5f * density
                canvas.drawText(lbl, rect.centerX(), rect.centerY() + 3.6f * density, textPaint)
                x += kw + gapX
            }
        }
        // Bottom row
        val by = padTop + 3f * (rowH + gapY)
        val bSpecs = listOf(
            Triple("123", 1.1f, true),
            Triple("，", 0.72f, false),
            Triple("空格", 2.3f, false),
            Triple("。", 0.72f, false),
            Triple("确认", 1.35f, false),
        )
        val totalW = bSpecs.sumOf { it.second.toDouble() }.toFloat()
        val usableBW = w - padH * 2f - gapX * (bSpecs.size - 1)
        var bx = padH
        for ((lbl, wt, isFn) in bSpecs) {
            val kw = usableBW * (wt / totalW)
            rect.set(bx, by, bx + kw, by + rowH)
            if (lbl == "确认") {
                val isObsidian = !customBgEnabled && skin.id == KeyboardSkinCatalog.ID_OBSIDIAN_NIGHT
                if (isObsidian) {
                    keyPaint.shader = null
                    keyPaint.color = 0xFF181C28.toInt()
                    canvas.drawRoundRect(rect, keyR, keyR, keyPaint)
                    matrix.setScale(rect.width().coerceAtLeast(1f), rect.height().coerceAtLeast(1f))
                    matrix.postTranslate(rect.left, rect.top)
                    prismaticShader.setLocalMatrix(matrix)
                    prismaticStrokePaint.strokeWidth = 1.15f * density
                    canvas.drawRoundRect(rect, keyR, keyR, prismaticStrokePaint)
                    textPaint.color = 0xFFF4F6FA.toInt()
                } else {
                    val endCol = if (customBgEnabled) accentColor else skin.accentEnd
                    if (endCol != accentColor) {
                        keyPaint.shader = LinearGradient(rect.left, rect.top, rect.right, rect.bottom, accentColor, endCol, Shader.TileMode.CLAMP)
                    } else {
                        keyPaint.shader = null
                        keyPaint.color = accentColor
                    }
                    canvas.drawRoundRect(rect, keyR, keyR, keyPaint)
                    keyPaint.shader = null
                    textPaint.color = Color.WHITE
                }
                textPaint.textSize = 10.5f * density
                canvas.drawText("确认", rect.centerX(), rect.centerY() + 3.6f * density, textPaint)
                if (!customBgEnabled && skin.enterSparkleKind != 0) {
                    val sx = rect.left + 7f * density
                    val sy = rect.top + 7f * density
                    if (skin.enterSparkleKind == 1) {
                        SkinSparkleDrawer.drawEightRayStarburst(canvas, sx, sy, 3.0f * density, 0xE6FFFFFF.toInt(), sparkleFill, sparkleLine)
                    } else {
                        SkinSparkleDrawer.drawFourPointStar(canvas, sx, sy, 3.8f * density, 0xEEFFFFFF.toInt(), sparkleFill)
                    }
                }
            } else {
                keyPaint.shader = null
                keyPaint.color = if (isFn) keyFn else keyNormal
                canvas.drawRoundRect(rect, keyR, keyR, keyPaint)
                if (keyRim != 0) {
                    strokePaint.color = keyRim
                    strokePaint.strokeWidth = 0.8f * density
                    canvas.drawRoundRect(rect, keyR, keyR, strokePaint)
                }
                textPaint.color = textColor
                textPaint.textSize = 10f * density
                canvas.drawText(lbl, rect.centerX(), rect.centerY() + 3.5f * density, textPaint)
            }
            bx += kw + gapX
        }

        // Miniature synced circular floating icon preview in top-right of TopBar
        val fR = 10f * density
        val fCx = w - 16f * density
        val fCy = topBarH * 0.5f
        val fp = skin.floatIcon
        val floatBmp = customFloatIconBitmap?.takeIf { !it.isRecycled }
            ?: cachedAvatarBmp?.takeIf { !it.isRecycled }
        keyPaint.color = fp.bgColor
        canvas.drawCircle(fCx, fCy, fR, keyPaint)
        if (floatBmp != null) {
            val shader = BitmapShader(floatBmp, Shader.TileMode.CLAMP, Shader.TileMode.CLAMP)
            val s = (fR * 2f) / min(floatBmp.width, floatBmp.height).coerceAtLeast(1).toFloat()
            matrix.reset()
            matrix.setScale(s, s)
            matrix.postTranslate(fCx - floatBmp.width * s * 0.5f, fCy - floatBmp.height * s * 0.5f)
            shader.setLocalMatrix(matrix)
            avatarPaint.shader = shader
            canvas.drawCircle(fCx, fCy, fR - density * 0.6f, avatarPaint)
            avatarPaint.shader = null
        } else {
            barPaint.color = fp.waveOrAccentColor
            canvas.drawRoundRect(fCx - 3.6f * density, fCy - 2.4f * density, fCx - 2.1f * density, fCy + 2.4f * density, density, density, barPaint)
            canvas.drawRoundRect(fCx - 0.8f * density, fCy - 4.5f * density, fCx + 0.8f * density, fCy + 4.5f * density, density, density, barPaint)
            canvas.drawRoundRect(fCx + 2.1f * density, fCy - 2.4f * density, fCx + 3.6f * density, fCy + 2.4f * density, density, density, barPaint)
        }
        strokePaint.color = fp.strokeColor
        strokePaint.strokeWidth = 1.2f * density
        canvas.drawCircle(fCx, fCy, fR, strokePaint)

        canvas.restore()

        // Outer border
        strokePaint.color = if (customBgEnabled) {
            if (effectiveIsDark) 0x44FFFFFF else 0x2A000000
        } else {
            skin.topBarBorder
        }
        strokePaint.strokeWidth = (1.2f * density).coerceAtLeast(1f)
        rect.set(0.6f * density, 0.6f * density, w - 0.6f * density, h - 0.6f * density)
        canvas.drawRoundRect(rect, cornerR, cornerR, strokePaint)
    }
}
