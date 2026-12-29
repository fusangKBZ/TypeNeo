package com.typeneo.worker

import android.app.ActivityManager
import android.content.Context

/**
 * Memory pressure heuristic for releasing idle on-device ASR and speaker embedding models
 * when the keyboard closes and no voice/meeting recording is active.
 */
object AsrMemoryPressure {
    fun isTight(
        availBytes: Long,
        thresholdBytes: Long,
        totalBytes: Long,
        lowMemory: Boolean,
    ): Boolean {
        if (lowMemory) return true
        if (thresholdBytes > 0L && (availBytes < thresholdBytes || (availBytes - thresholdBytes) < thresholdBytes)) {
            return true
        }
        if (totalBytes > 0L && availBytes < totalBytes / 8L) return true
        return false
    }

    fun isSystemMemoryTight(context: Context): Boolean {
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager ?: return false
        val info = ActivityManager.MemoryInfo()
        return try {
            am.getMemoryInfo(info)
            isTight(
                availBytes = info.availMem,
                thresholdBytes = info.threshold,
                totalBytes = info.totalMem,
                lowMemory = info.lowMemory,
            )
        } catch (_: Throwable) {
            false
        }
    }
}
