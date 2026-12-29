package com.typeneo.settings

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.media.ExifInterface
import android.net.Uri
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

data class ImportedBgResult(
    val file: File,
    val avgLuma: Int,
)

object CustomSkinMediaStore {
    private const val DIR_NAME = "skins"
    private const val FILE_BG = "custom_bg.jpg"
    private const val FILE_FLOAT_ICON = "custom_float_icon.png"
    private const val MAX_BG_EDGE_PX = 1280
    private const val FLOAT_ICON_DECODE_MAX_PX = 512
    private const val FLOAT_ICON_OUTPUT_PX = 192

    fun skinsDir(context: Context): File = File(context.filesDir, DIR_NAME)

    fun keyboardBackgroundFile(context: Context): File = File(skinsDir(context), FILE_BG)

    fun floatIconFile(context: Context): File = File(skinsDir(context), FILE_FLOAT_ICON)

    fun computeAverageLuminance(pixels: IntArray): Int {
        if (pixels.isEmpty()) return 200
        var sum = 0.0
        for (px in pixels) {
            val r = (px ushr 16) and 0xFF
            val g = (px ushr 8) and 0xFF
            val b = px and 0xFF
            sum += 0.299 * r + 0.587 * g + 0.114 * b
        }
        return (sum / pixels.size).roundToInt().coerceIn(0, 255)
    }

    suspend fun importKeyboardBackground(
        context: Context,
        uri: Uri,
    ): Result<ImportedBgResult> = withContext(Dispatchers.IO) {
        runCatching {
            val resolver = context.contentResolver
            val orientation = resolver.openInputStream(uri)?.use { stream ->
                runCatching {
                    ExifInterface(stream).getAttributeInt(
                        ExifInterface.TAG_ORIENTATION,
                        ExifInterface.ORIENTATION_NORMAL,
                    )
                }.getOrDefault(ExifInterface.ORIENTATION_NORMAL)
            } ?: ExifInterface.ORIENTATION_NORMAL

            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            resolver.openInputStream(uri)?.use { stream ->
                BitmapFactory.decodeStream(stream, null, bounds)
            } ?: error("无法读取所选图片")
            require(bounds.outWidth > 0 && bounds.outHeight > 0) { "图片格式无效" }

            val sample = computeSampleSize(bounds.outWidth, bounds.outHeight, MAX_BG_EDGE_PX)
            val decodeOpts = BitmapFactory.Options().apply {
                inSampleSize = sample
                inPreferredConfig = Bitmap.Config.RGB_565
            }
            val raw = resolver.openInputStream(uri)?.use { stream ->
                BitmapFactory.decodeStream(stream, null, decodeOpts)
            } ?: error("图片解码失败")

            val oriented = applyExifRotation(raw, orientation)
            val scaled = scaleDownIfNeeded(oriented, MAX_BG_EDGE_PX)
            val avgLuma = sampleBitmapLuminance(scaled)

            val outFile = keyboardBackgroundFile(context)
            outFile.parentFile?.mkdirs()
            val tmpFile = File(outFile.parentFile, "$FILE_BG.tmp")
            FileOutputStream(tmpFile).use { fos ->
                check(scaled.compress(Bitmap.CompressFormat.JPEG, 88, fos)) { "背景图片保存失败" }
                fos.flush()
            }
            if (outFile.exists()) outFile.delete()
            check(tmpFile.renameTo(outFile)) { "背景图片写入失败" }

            if (scaled !== oriented && !scaled.isRecycled) scaled.recycle()
            if (oriented !== raw && !oriented.isRecycled) oriented.recycle()
            if (!raw.isRecycled) raw.recycle()

            ImportedBgResult(file = outFile, avgLuma = avgLuma)
        }
    }

    fun loadKeyboardBackground(context: Context, targetW: Int, targetH: Int): Bitmap? {
        val file = keyboardBackgroundFile(context)
        if (!file.isFile || file.length() <= 0L) return null
        return runCatching {
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            BitmapFactory.decodeFile(file.absolutePath, bounds)
            if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return@runCatching null
            val maxEdge = max(targetW, targetH).coerceIn(320, MAX_BG_EDGE_PX)
            val opts = BitmapFactory.Options().apply {
                inSampleSize = computeSampleSize(bounds.outWidth, bounds.outHeight, maxEdge)
                inPreferredConfig = Bitmap.Config.RGB_565
            }
            BitmapFactory.decodeFile(file.absolutePath, opts)
        }.getOrNull()
    }

    suspend fun importFloatIcon(
        context: Context,
        uri: Uri,
    ): Result<File> = withContext(Dispatchers.IO) {
        runCatching {
            val resolver = context.contentResolver
            val orientation = resolver.openInputStream(uri)?.use { stream ->
                runCatching {
                    ExifInterface(stream).getAttributeInt(
                        ExifInterface.TAG_ORIENTATION,
                        ExifInterface.ORIENTATION_NORMAL,
                    )
                }.getOrDefault(ExifInterface.ORIENTATION_NORMAL)
            } ?: ExifInterface.ORIENTATION_NORMAL

            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            resolver.openInputStream(uri)?.use { stream ->
                BitmapFactory.decodeStream(stream, null, bounds)
            } ?: error("无法读取所选图标")
            require(bounds.outWidth > 0 && bounds.outHeight > 0) { "图标格式无效" }

            val decodeOpts = BitmapFactory.Options().apply {
                inSampleSize = computeSampleSize(bounds.outWidth, bounds.outHeight, FLOAT_ICON_DECODE_MAX_PX)
                inPreferredConfig = Bitmap.Config.ARGB_8888
            }
            val raw = resolver.openInputStream(uri)?.use { stream ->
                BitmapFactory.decodeStream(stream, null, decodeOpts)
            } ?: error("图标解码失败")

            val oriented = applyExifRotation(raw, orientation)
            val side = min(oriented.width, oriented.height).coerceAtLeast(1)
            val cropX = (oriented.width - side) / 2
            val cropY = (oriented.height - side) / 2
            val square = Bitmap.createBitmap(oriented, cropX, cropY, side, side)
            val finalBmp = if (square.width != FLOAT_ICON_OUTPUT_PX || square.height != FLOAT_ICON_OUTPUT_PX) {
                Bitmap.createScaledBitmap(square, FLOAT_ICON_OUTPUT_PX, FLOAT_ICON_OUTPUT_PX, true)
            } else {
                square
            }

            val outFile = floatIconFile(context)
            outFile.parentFile?.mkdirs()
            val tmpFile = File(outFile.parentFile, "$FILE_FLOAT_ICON.tmp")
            FileOutputStream(tmpFile).use { fos ->
                check(finalBmp.compress(Bitmap.CompressFormat.PNG, 100, fos)) { "图标保存失败" }
                fos.flush()
            }
            if (outFile.exists()) outFile.delete()
            check(tmpFile.renameTo(outFile)) { "图标写入失败" }

            if (finalBmp !== square && !finalBmp.isRecycled) finalBmp.recycle()
            if (square !== oriented && !square.isRecycled) square.recycle()
            if (oriented !== raw && !oriented.isRecycled) oriented.recycle()
            if (!raw.isRecycled) raw.recycle()

            outFile
        }
    }

    fun loadFloatIcon(context: Context): Bitmap? {
        val file = floatIconFile(context)
        if (!file.isFile || file.length() <= 0L) return null
        return runCatching {
            BitmapFactory.decodeFile(
                file.absolutePath,
                BitmapFactory.Options().apply { inPreferredConfig = Bitmap.Config.ARGB_8888 },
            )
        }.getOrNull()
    }

    fun clearKeyboardBackground(context: Context) {
        runCatching { keyboardBackgroundFile(context).delete() }
    }

    fun clearFloatIcon(context: Context) {
        runCatching { floatIconFile(context).delete() }
    }

    private fun computeSampleSize(width: Int, height: Int, maxEdge: Int): Int {
        var sample = 1
        var longest = max(width, height)
        while (longest / 2 >= maxEdge) {
            longest /= 2
            sample *= 2
        }
        return sample.coerceAtLeast(1)
    }

    private fun scaleDownIfNeeded(src: Bitmap, maxEdge: Int): Bitmap {
        val longest = max(src.width, src.height)
        if (longest <= maxEdge) return src
        val ratio = maxEdge.toFloat() / longest.toFloat()
        val w = (src.width * ratio).roundToInt().coerceAtLeast(1)
        val h = (src.height * ratio).roundToInt().coerceAtLeast(1)
        return Bitmap.createScaledBitmap(src, w, h, true)
    }

    private fun applyExifRotation(src: Bitmap, orientation: Int): Bitmap {
        val matrix = Matrix()
        when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.postScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.postScale(1f, -1f)
            ExifInterface.ORIENTATION_TRANSPOSE -> {
                matrix.postRotate(90f)
                matrix.postScale(-1f, 1f)
            }
            ExifInterface.ORIENTATION_TRANSVERSE -> {
                matrix.postRotate(270f)
                matrix.postScale(-1f, 1f)
            }
            else -> return src
        }
        return runCatching {
            Bitmap.createBitmap(src, 0, 0, src.width, src.height, matrix, true)
        }.getOrDefault(src)
    }

    private fun sampleBitmapLuminance(src: Bitmap): Int {
        val thumbW = min(32, src.width).coerceAtLeast(1)
        val thumbH = min(32, src.height).coerceAtLeast(1)
        val thumb = Bitmap.createScaledBitmap(src, thumbW, thumbH, true)
        return try {
            val pixels = IntArray(thumbW * thumbH)
            thumb.getPixels(pixels, 0, thumbW, 0, 0, thumbW, thumbH)
            computeAverageLuminance(pixels)
        } finally {
            if (thumb !== src && !thumb.isRecycled) thumb.recycle()
        }
    }
}
