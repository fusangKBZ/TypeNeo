package com.typeneo.worker

import android.app.Service
import android.content.Intent
import android.os.Bundle
import android.os.IBinder
import android.os.ParcelFileDescriptor
import com.typeneo.contracts.worker.IAiWorkerService
import com.typeneo.contracts.worker.IAsrWorkerCallback
import com.typeneo.contracts.worker.IOfflinePolishCallback
import java.util.Collections

/**
 * Wave 0 skeleton service running in `:ai_worker`.
 * Reports `UNAVAILABLE` until Wave 2 offline packs are provisioned.
 */
class AiWorkerService : Service() {

    private val cancelledAsrTombstones: MutableSet<String> = Collections.newSetFromMap(
        object : LinkedHashMap<String, Boolean>(64, 0.75f, true) {
            override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, Boolean>?): Boolean {
                return size > MAX_TOMBSTONES
            }
        },
    )

    private val binder = object : IAiWorkerService.Stub() {
        override fun openAsrSession(
            voiceTxnId: Long,
            captureId: Long,
            readPipeFd: ParcelFileDescriptor?,
            sampleRateHz: Int,
            channelCount: Int,
            pcmBitDepth: Int,
            localOnlyHotwords: MutableList<String>?,
            callback: IAsrWorkerCallback?,
        ) {
            val key = tombstoneKey(voiceTxnId, captureId)
            val alreadyCancelled = synchronized(cancelledAsrTombstones) {
                cancelledAsrTombstones.remove(key)
            }
            // Wave 0 has no offline model loaded; close FD immediately to avoid leaking pipes.
            try {
                readPipeFd?.close()
            } catch (_: Throwable) {
            }
            if (!alreadyCancelled) {
                callback?.onAsrError(voiceTxnId, captureId, -1, "UNAVAILABLE", "")
            }
        }

        override fun reportDroppedFrames(voiceTxnId: Long, captureId: Long, droppedFramesTotal: Long) = Unit

        override fun finishAudioDeadline(voiceTxnId: Long, captureId: Long, deadlineMs: Long) = Unit

        override fun cancelAsrSession(voiceTxnId: Long, captureId: Long) {
            synchronized(cancelledAsrTombstones) {
                cancelledAsrTombstones.add(tombstoneKey(voiceTxnId, captureId))
            }
        }

        override fun runOfflinePolish(reqId: Long, sanitizedText: String?, callback: IOfflinePolishCallback?) {
            callback?.onPolishError(reqId, -1, "UNAVAILABLE")
        }

        override fun cancelOfflinePolish(reqId: Long) = Unit

        override fun pushWorkerConfig(configBundle: Bundle?) = Unit

        override fun getWorkerState(): Bundle {
            return Bundle().apply {
                putString("state", "UNAVAILABLE")
                putInt("active_count", 0)
                putFloat("anon_pss_mb", 0f)
                putFloat("mmap_mb", 0f)
                putBoolean("asr_pack_ready", false)
                putBoolean("slm_pack_ready", false)
            }
        }

        override fun shutdownNow() {
            stopSelf()
        }
    }

    override fun onBind(intent: Intent?): IBinder = binder

    private fun tombstoneKey(voiceTxnId: Long, captureId: Long): String = "$voiceTxnId:$captureId"

    companion object {
        private const val MAX_TOMBSTONES = 128
    }
}
