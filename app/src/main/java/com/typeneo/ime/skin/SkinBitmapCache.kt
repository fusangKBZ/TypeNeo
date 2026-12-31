package com.typeneo.ime.skin

import android.content.res.Resources
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.LruCache

/**
 * Quality-preserving shared cache for bundled skin drawables.
 *
 * Invariants:
 * - Only downsamples when the source is at least 2x larger than the requested display box
 *   (NEVER downsamples below target pixel dimensions -> zero blur on high-DPI screens).
 * - [clear] calls [LruCache.evictAll] and NEVER calls [Bitmap.recycle] so views still drawing
 *   a previously returned bitmap never crash.
 */
object SkinBitmapCache {

    private const val MAX_CACHE_KB = 8 * 1024 // 8 MB

    private val cache = object : LruCache<String, Bitmap>(MAX_CACHE_KB) {
        override fun sizeOf(key: String, value: Bitmap): Int =
            (value.allocationByteCount / 1024).coerceAtLeast(1)
    }

    /**
     * Computes a power-of-two `inSampleSize` guaranteed not to shrink either dimension below
     * the requested target size. Returns `1` when target bounds are unset or already close.
     */
    internal fun computeInSampleSize(
        outWidth: Int,
        outHeight: Int,
        reqWidthPx: Int,
        reqHeightPx: Int,
    ): Int {
        if (outWidth <= 0 || outHeight <= 0 || reqWidthPx <= 0 || reqHeightPx <= 0) {
            return 1
        }
        var sample = 1
        while (outWidth / (sample * 2) >= reqWidthPx && outHeight / (sample * 2) >= reqHeightPx) {
            sample *= 2
        }
        return sample
    }

    fun decodeDrawable(
        res: Resources,
        resId: Int,
        reqWidthPx: Int = 0,
        reqHeightPx: Int = 0,
    ): Bitmap? {
        if (resId == 0) return null
        val key = "res:$resId:${reqWidthPx}x${reqHeightPx}"
        synchronized(cache) {
            val cached = cache.get(key)
            if (cached != null && !cached.isRecycled) {
                return cached
            }
        }
        val decoded = runCatching {
            val sample = if (reqWidthPx > 0 && reqHeightPx > 0) {
                val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
                BitmapFactory.decodeResource(res, resId, bounds)
                computeInSampleSize(bounds.outWidth, bounds.outHeight, reqWidthPx, reqHeightPx)
            } else {
                1
            }
            val opts = BitmapFactory.Options().apply { inSampleSize = sample }
            BitmapFactory.decodeResource(res, resId, opts)
        }.getOrNull() ?: return null

        synchronized(cache) {
            cache.put(key, decoded)
        }
        return decoded
    }

    fun clear() {
        synchronized(cache) {
            cache.evictAll()
        }
    }

    internal fun sizeKb(): Int = synchronized(cache) { cache.size() }
}
