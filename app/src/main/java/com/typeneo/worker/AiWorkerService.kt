package com.typeneo.worker

import android.app.Service
import android.content.Intent
import android.os.Bundle
import android.os.IBinder
import android.os.ParcelFileDescriptor
import com.typeneo.contracts.worker.IAiWorkerService
import com.typeneo.contracts.worker.IAsrWorkerCallback
import com.typeneo.contracts.worker.IOfflinePolishCallback
import java.io.ByteArrayOutputStream
import java.io.Closeable
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.util.Collections
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.Future
import java.util.concurrent.ScheduledExecutorService
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

/**
 * Callback bridge for [AiWorkerEngine] so the core pipe/EOF/tombstone logic is directly JVM-testable.
 */
interface WorkerAsrCallback {
    fun onPartialResult(voiceTxnId: Long, captureId: Long, partialText: String)
    fun onFinalResult(voiceTxnId: Long, captureId: Long, finalText: String, droppedFramesAck: Long)
    fun onAsrError(voiceTxnId: Long, captureId: Long, errorCode: Int, message: String, lastPartial: String)
}

interface WorkerPolishCallback {
    fun onPolishResult(reqId: Long, polishedText: String)
    fun onPolishError(reqId: Long, errorCode: Int, message: String)
}

interface WorkerAsrBackend {
    val isReady: Boolean
    fun onAudioChunk(voiceTxnId: Long, captureId: Long, chunk: ByteArray, length: Int, hotwords: List<String>): String? = null
    fun finalizeSession(
        voiceTxnId: Long,
        captureId: Long,
        pcmBytes: ByteArray,
        hotwords: List<String>,
        droppedFramesAck: Long,
    ): String
    fun cancelSession(voiceTxnId: Long, captureId: Long) = Unit
    fun release() = Unit
}

/**
 * Two-Pass worker ASR backend combining:
 * - Plan A: true ~100 ms word-by-word streaming via [streamingProvider] (Zipformer-14M INT8)
 * - Plan B: fallback to [senseVoiceBackend]'s 600 ms rolling preview when streaming pack is absent
 * - Finalization: runs [senseVoiceBackend] second-pass refinement guarded by [SecondPassGuard],
 *   or returns streaming output directly when only the streaming pack is installed.
 */
class TwoPassWorkerAsrBackend(
    private val streamingProvider: StreamingAsrProvider,
    private val senseVoiceBackend: WorkerAsrBackend,
) : WorkerAsrBackend {

    private class SessionState(
        val session: StreamingAsrSession?,
        @Volatile var lastPartial: String = "",
    )

    private val sessions = ConcurrentHashMap<String, SessionState>()

    override val isReady: Boolean
        get() = senseVoiceBackend.isReady || streamingProvider.isAvailable

    override fun onAudioChunk(
        voiceTxnId: Long,
        captureId: Long,
        chunk: ByteArray,
        length: Int,
        hotwords: List<String>,
    ): String? {
        if (length <= 0) return null
        val key = sessionKey(voiceTxnId, captureId)
        if (!streamingProvider.isAvailable) {
            closeAndRemoveSession(key)
            return if (senseVoiceBackend.isReady) {
                senseVoiceBackend.onAudioChunk(voiceTxnId, captureId, chunk, length, hotwords)
            } else {
                null
            }
        }

        val state = sessions[key] ?: run {
            val created = runCatching { streamingProvider.createSession() }.getOrNull()
            val candidate = SessionState(session = created)
            val existing = sessions.putIfAbsent(key, candidate)
            if (existing != null) {
                runCatching { created?.close() }
                existing
            } else {
                candidate
            }
        }

        val session = state.session ?: return if (senseVoiceBackend.isReady) {
            senseVoiceBackend.onAudioChunk(voiceTxnId, captureId, chunk, length, hotwords)
        } else {
            null
        }

        val partial = runCatching { session.acceptPcm16Le(chunk, 0, length) }.getOrNull()?.trim().orEmpty()
        if (partial.isEmpty()) return null
        val prev = state.lastPartial
        state.lastPartial = partial
        return if (partial != prev) partial else null
    }

    override fun finalizeSession(
        voiceTxnId: Long,
        captureId: Long,
        pcmBytes: ByteArray,
        hotwords: List<String>,
        droppedFramesAck: Long,
    ): String {
        val key = sessionKey(voiceTxnId, captureId)
        val state = sessions.remove(key)
        val session = state?.session
        val prevPartial = state?.lastPartial.orEmpty()
        val streamText = if (session != null) {
            try {
                runCatching { session.finish() }.getOrDefault("").trim().ifEmpty { prevPartial }
            } finally {
                runCatching { session.close() }
            }
        } else {
            prevPartial
        }

        return if (senseVoiceBackend.isReady) {
            val refined = senseVoiceBackend.finalizeSession(
                voiceTxnId = voiceTxnId,
                captureId = captureId,
                pcmBytes = pcmBytes,
                hotwords = hotwords,
                droppedFramesAck = droppedFramesAck,
            )
            SecondPassGuard.chooseFinal(streamText, refined)
        } else {
            streamText
        }
    }

    override fun cancelSession(voiceTxnId: Long, captureId: Long) {
        closeAndRemoveSession(sessionKey(voiceTxnId, captureId))
        senseVoiceBackend.cancelSession(voiceTxnId, captureId)
    }

    override fun release() {
        val keys = sessions.keys.toList()
        for (key in keys) {
            closeAndRemoveSession(key)
        }
        streamingProvider.release()
        senseVoiceBackend.release()
    }

    private fun closeAndRemoveSession(key: String) {
        val removed = sessions.remove(key) ?: return
        runCatching { removed.session?.close() }
    }

    private fun sessionKey(voiceTxnId: Long, captureId: Long): String = "$voiceTxnId:$captureId"
}

interface WorkerPolishBackend {
    val isReady: Boolean
    fun polish(reqId: Long, sanitizedText: String): String
    fun release() = Unit
}

object UnavailableAsrBackend : WorkerAsrBackend {
    override val isReady: Boolean = false
    override fun finalizeSession(
        voiceTxnId: Long,
        captureId: Long,
        pcmBytes: ByteArray,
        hotwords: List<String>,
        droppedFramesAck: Long,
    ): String = throw IllegalStateException("UNAVAILABLE")
}

object UnavailablePolishBackend : WorkerPolishBackend {
    override val isReady: Boolean = false
    override fun polish(reqId: Long, sanitizedText: String): String =
        throw IllegalStateException("UNAVAILABLE")
}

data class WorkerStateSnapshot(
    val state: String,
    val activeCount: Int,
    val anonPssMb: Float,
    val mmapMb: Float,
    val asrPackReady: Boolean,
    val slmPackReady: Boolean,
    val tombstoneCount: Int,
    val lastIdleReclaimMs: Long,
)

/**
 * JVM-testable engine backing `:ai_worker` [AiWorkerService].
 *
 * Key invariants:
 * - Never blocks Binder thread on model load or pipe reading.
 * - Reads `inputStream` on dedicated background IO thread until `EOF` (`read() == -1`)
 *   before emitting `onFinalResult` with exact `droppedFramesAck`.
 * - Bounded LRU tombstone set handles out-of-order `cancelAsrSession` arriving before
 *   `openAsrSession` without leaking FDs or inflating `activeCount`.
 * - Accurate `activeCount` refcount across ASR & offline polish tasks, supporting idle reclamation
 *   and `shutdownNow()`.
 */
class AiWorkerEngine(
    private val asrBackend: WorkerAsrBackend = UnavailableAsrBackend,
    private val polishBackend: WorkerPolishBackend = UnavailablePolishBackend,
    private val maxTombstones: Int = DEFAULT_MAX_TOMBSTONES,
    private val ioExecutor: ExecutorService = Executors.newCachedThreadPool { r ->
        Thread(r, "typeneo-ai-worker-io").apply { isDaemon = true }
    },
    private val scheduler: ScheduledExecutorService = Executors.newSingleThreadScheduledExecutor { r ->
        Thread(r, "typeneo-ai-worker-timer").apply { isDaemon = true }
    },
) {
    private data class ActiveAsrSession(
        val voiceTxnId: Long,
        val captureId: Long,
        val stream: InputStream,
        val closeable: Closeable,
        val callback: WorkerAsrCallback,
        val droppedFrames: AtomicLong = AtomicLong(0L),
        val finished: AtomicBoolean = AtomicBoolean(false),
        @Volatile var lastPartial: String = "",
        @Volatile var ioFuture: Future<*>? = null,
        @Volatile var deadlineFuture: ScheduledFuture<*>? = null,
    )

    private data class ActivePolishTask(
        val reqId: Long,
        val finished: AtomicBoolean = AtomicBoolean(false),
        @Volatile var ioFuture: Future<*>? = null,
    )

    private val cancelledAsrTombstones: MutableSet<String> = Collections.newSetFromMap(
        object : LinkedHashMap<String, Boolean>(64, 0.75f, true) {
            override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, Boolean>?): Boolean {
                return size > maxTombstones
            }
        },
    )

    private val cancelledPolishTombstones: MutableSet<Long> = Collections.newSetFromMap(
        object : LinkedHashMap<Long, Boolean>(32, 0.75f, true) {
            override fun removeEldestEntry(eldest: MutableMap.MutableEntry<Long, Boolean>?): Boolean {
                return size > maxTombstones
            }
        },
    )

    private val activeAsrSessions = ConcurrentHashMap<String, ActiveAsrSession>()
    private val activePolishTasks = ConcurrentHashMap<Long, ActivePolishTask>()
    private val activeCount = AtomicInteger(0)
    private val isShutdown = AtomicBoolean(false)
    private val lastIdleReclaimMs = AtomicLong(0L)
    @Volatile private var workerConfig: Map<String, Any?> = emptyMap()

    fun openAsrSession(
        voiceTxnId: Long,
        captureId: Long,
        inputStream: InputStream?,
        closeable: Closeable?,
        localOnlyHotwords: List<String>,
        callback: WorkerAsrCallback?,
    ) {
        val key = tombstoneKey(voiceTxnId, captureId)
        val alreadyCancelled = synchronized(cancelledAsrTombstones) {
            cancelledAsrTombstones.remove(key)
        }
        if (alreadyCancelled) {
            closeQuietly(closeable)
            closeQuietly(inputStream)
            return
        }
        if (isShutdown.get()) {
            closeQuietly(closeable)
            closeQuietly(inputStream)
            callback?.onAsrError(voiceTxnId, captureId, ERR_SHUTDOWN, "SHUTDOWN", "")
            return
        }
        if (!asrBackend.isReady || inputStream == null) {
            closeQuietly(closeable)
            closeQuietly(inputStream)
            callback?.onAsrError(voiceTxnId, captureId, ERR_UNAVAILABLE, "UNAVAILABLE", "")
            return
        }

        val session = ActiveAsrSession(
            voiceTxnId = voiceTxnId,
            captureId = captureId,
            stream = inputStream,
            closeable = closeable ?: inputStream,
            callback = callback ?: NoopWorkerAsrCallback,
        )
        activeAsrSessions[key] = session
        activeCount.incrementAndGet()

        val future = ioExecutor.submit {
            val pcmBuffer = ByteArrayOutputStream()
            val readBuf = ByteArray(READ_BUFFER_SIZE)
            try {
                while (!session.finished.get()) {
                    val bytesRead = session.stream.read(readBuf)
                    if (bytesRead == -1) {
                        // EOF reached cleanly!
                        break
                    }
                    if (bytesRead > 0) {
                        pcmBuffer.write(readBuf, 0, bytesRead)
                        val partial = asrBackend.onAudioChunk(
                            voiceTxnId = voiceTxnId,
                            captureId = captureId,
                            chunk = readBuf,
                            length = bytesRead,
                            hotwords = localOnlyHotwords,
                        )
                        if (!partial.isNullOrEmpty() && !session.finished.get()) {
                            session.lastPartial = partial
                            session.callback.onPartialResult(voiceTxnId, captureId, partial)
                        }
                    }
                }

                if (session.finished.compareAndSet(false, true)) {
                    session.deadlineFuture?.cancel(false)
                    val ackDropped = session.droppedFrames.get()
                    val finalText = asrBackend.finalizeSession(
                        voiceTxnId = voiceTxnId,
                        captureId = captureId,
                        pcmBytes = pcmBuffer.toByteArray(),
                        hotwords = localOnlyHotwords,
                        droppedFramesAck = ackDropped,
                    )
                    session.callback.onFinalResult(voiceTxnId, captureId, finalText, ackDropped)
                }
            } catch (e: IOException) {
                if (session.finished.compareAndSet(false, true)) {
                    session.deadlineFuture?.cancel(false)
                    runCatching { asrBackend.cancelSession(voiceTxnId, captureId) }
                    session.callback.onAsrError(
                        voiceTxnId,
                        captureId,
                        ERR_IO,
                        e.message ?: "PIPE_IO_ERROR",
                        session.lastPartial,
                    )
                }
            } catch (e: Throwable) {
                if (session.finished.compareAndSet(false, true)) {
                    session.deadlineFuture?.cancel(false)
                    runCatching { asrBackend.cancelSession(voiceTxnId, captureId) }
                    session.callback.onAsrError(
                        voiceTxnId,
                        captureId,
                        ERR_INTERNAL,
                        e.message ?: e::class.java.simpleName,
                        session.lastPartial,
                    )
                }
            } finally {
                session.deadlineFuture?.cancel(false)
                closeQuietly(session.closeable)
                closeQuietly(session.stream)
                activeAsrSessions.remove(key, session)
                activeCount.decrementAndGet()
            }
        }
        session.ioFuture = future
    }

    fun reportDroppedFrames(voiceTxnId: Long, captureId: Long, droppedFramesTotal: Long) {
        val session = activeAsrSessions[tombstoneKey(voiceTxnId, captureId)] ?: return
        session.droppedFrames.accumulateAndGet(droppedFramesTotal) { prev, next ->
            if (next > prev) next else prev
        }
    }

    fun finishAudioDeadline(voiceTxnId: Long, captureId: Long, deadlineMs: Long) {
        val key = tombstoneKey(voiceTxnId, captureId)
        val session = activeAsrSessions[key] ?: return
        if (session.finished.get()) return
        session.deadlineFuture?.cancel(false)
        val safeDeadline = deadlineMs.coerceAtLeast(1L)
        session.deadlineFuture = scheduler.schedule(
            {
                if (session.finished.compareAndSet(false, true)) {
                    runCatching { asrBackend.cancelSession(voiceTxnId, captureId) }
                    session.callback.onAsrError(
                        voiceTxnId,
                        captureId,
                        ERR_TIMEOUT,
                        "FINISH_AUDIO_TIMEOUT",
                        session.lastPartial,
                    )
                    closeQuietly(session.closeable)
                    closeQuietly(session.stream)
                    session.ioFuture?.cancel(true)
                }
            },
            safeDeadline,
            TimeUnit.MILLISECONDS,
        )
    }

    fun cancelAsrSession(voiceTxnId: Long, captureId: Long) {
        val key = tombstoneKey(voiceTxnId, captureId)
        val active = activeAsrSessions[key]
        if (active == null) {
            // Out-of-order cancel before openAsrSession: record bounded tombstone.
            synchronized(cancelledAsrTombstones) {
                cancelledAsrTombstones.add(key)
            }
            return
        }
        if (active.finished.compareAndSet(false, true)) {
            active.deadlineFuture?.cancel(false)
            runCatching { asrBackend.cancelSession(voiceTxnId, captureId) }
            closeQuietly(active.closeable)
            closeQuietly(active.stream)
            active.ioFuture?.cancel(true)
        }
    }

    fun runOfflinePolish(reqId: Long, sanitizedText: String, callback: WorkerPolishCallback?) {
        val alreadyCancelled = synchronized(cancelledPolishTombstones) {
            cancelledPolishTombstones.remove(reqId)
        }
        if (alreadyCancelled) return
        if (isShutdown.get()) {
            callback?.onPolishError(reqId, ERR_SHUTDOWN, "SHUTDOWN")
            return
        }
        if (!polishBackend.isReady) {
            callback?.onPolishError(reqId, ERR_UNAVAILABLE, "UNAVAILABLE")
            return
        }

        val task = ActivePolishTask(reqId = reqId)
        activePolishTasks[reqId] = task
        activeCount.incrementAndGet()

        val future = ioExecutor.submit {
            try {
                val polished = polishBackend.polish(reqId, sanitizedText)
                if (task.finished.compareAndSet(false, true)) {
                    callback?.onPolishResult(reqId, polished)
                }
            } catch (e: Throwable) {
                if (task.finished.compareAndSet(false, true)) {
                    callback?.onPolishError(reqId, ERR_INTERNAL, e.message ?: e::class.java.simpleName)
                }
            } finally {
                activePolishTasks.remove(reqId, task)
                activeCount.decrementAndGet()
            }
        }
        task.ioFuture = future
    }

    fun cancelOfflinePolish(reqId: Long) {
        val active = activePolishTasks[reqId]
        if (active == null) {
            synchronized(cancelledPolishTombstones) {
                cancelledPolishTombstones.add(reqId)
            }
            return
        }
        if (active.finished.compareAndSet(false, true)) {
            active.ioFuture?.cancel(true)
        }
    }

    fun updateConfig(config: Map<String, Any?>) {
        val shouldReleaseIdle = config[CONFIG_RELEASE_IDLE_ASR] == true
        val persistedConfig = if (config.containsKey(CONFIG_RELEASE_IDLE_ASR)) {
            config.filterKeys { it != CONFIG_RELEASE_IDLE_ASR }
        } else {
            config
        }
        if (persistedConfig.isNotEmpty() || !shouldReleaseIdle) {
            workerConfig = persistedConfig.toMap()
        }
        if (shouldReleaseIdle) {
            reclaimIfIdle()
        }
    }

    fun getConfig(): Map<String, Any?> = workerConfig

    fun reclaimIfIdle(): Boolean {
        if (activeCount.get() != 0) return false
        asrBackend.release()
        polishBackend.release()
        lastIdleReclaimMs.set(System.currentTimeMillis())
        return true
    }

    fun getWorkerStateSnapshot(): WorkerStateSnapshot {
        val active = activeCount.get().coerceAtLeast(0)
        val state = when {
            isShutdown.get() -> "SHUTDOWN"
            active > 0 -> "BUSY"
            !asrBackend.isReady && !polishBackend.isReady -> "UNAVAILABLE"
            else -> "READY"
        }
        val tombstoneCount = synchronized(cancelledAsrTombstones) { cancelledAsrTombstones.size }
        return WorkerStateSnapshot(
            state = state,
            activeCount = active,
            anonPssMb = 0f,
            mmapMb = 0f,
            asrPackReady = asrBackend.isReady,
            slmPackReady = polishBackend.isReady,
            tombstoneCount = tombstoneCount,
            lastIdleReclaimMs = lastIdleReclaimMs.get(),
        )
    }

    fun shutdownNow() {
        if (!isShutdown.compareAndSet(false, true)) return
        activeAsrSessions.values.toList().forEach { session ->
            if (session.finished.compareAndSet(false, true)) {
                session.deadlineFuture?.cancel(false)
                runCatching { asrBackend.cancelSession(session.voiceTxnId, session.captureId) }
                closeQuietly(session.closeable)
                closeQuietly(session.stream)
                session.ioFuture?.cancel(true)
            }
        }
        activePolishTasks.values.toList().forEach { task ->
            if (task.finished.compareAndSet(false, true)) {
                task.ioFuture?.cancel(true)
            }
        }
        asrBackend.release()
        polishBackend.release()
        scheduler.shutdownNow()
        ioExecutor.shutdownNow()
    }

    private fun tombstoneKey(voiceTxnId: Long, captureId: Long): String = "$voiceTxnId:$captureId"

    private fun closeQuietly(closeable: Closeable?) {
        try {
            closeable?.close()
        } catch (_: Throwable) {
        }
    }

    private object NoopWorkerAsrCallback : WorkerAsrCallback {
        override fun onPartialResult(voiceTxnId: Long, captureId: Long, partialText: String) = Unit
        override fun onFinalResult(voiceTxnId: Long, captureId: Long, finalText: String, droppedFramesAck: Long) = Unit
        override fun onAsrError(voiceTxnId: Long, captureId: Long, errorCode: Int, message: String, lastPartial: String) = Unit
    }

    companion object {
        const val DEFAULT_MAX_TOMBSTONES = 128
        const val READ_BUFFER_SIZE = 4096

        const val ERR_UNAVAILABLE = -1
        const val ERR_TIMEOUT = -2
        const val ERR_IO = -3
        const val ERR_SHUTDOWN = -4
        const val ERR_INTERNAL = -5
        const val CONFIG_RELEASE_IDLE_ASR = "release_idle_asr"
    }
}

/**
 * Isolated `:ai_worker` service implementing [IAiWorkerService.Stub].
 * Delegates all pipe reading, EOF handling, out-of-order cancel tombstones, and active refcounting
 * to [AiWorkerEngine].
 */
class AiWorkerService : Service() {

    private lateinit var engine: AiWorkerEngine

    override fun onCreate() {
        super.onCreate()
        val modelsDir = File(filesDir, "models")
        val registry = ModelPackRegistry(modelsDir)
        val spec = OfflineModelCatalog.senseVoiceAsrSpec()
        val senseVoiceBackend = ManifestCheckedAsrBackend(registry, spec) { modelFile ->
            SherpaSenseVoiceAsrBackend(
                modelsDir = modelsDir,
                modelFile = modelFile,
                tokensFile = File(modelsDir, OfflineModelCatalog.SENSEVOICE_TOKENS_FILE),
            )
        }
        val streamingEngine = SherpaStreamingAsrEngine(registry)
        val asrBackend = TwoPassWorkerAsrBackend(
            streamingProvider = streamingEngine,
            senseVoiceBackend = senseVoiceBackend,
        )
        engine = AiWorkerEngine(asrBackend = asrBackend)
    }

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
            val stream = readPipeFd?.let { ParcelFileDescriptor.AutoCloseInputStream(it) }
            val adaptedCallback = callback?.let { cb ->
                object : WorkerAsrCallback {
                    override fun onPartialResult(voiceTxnId: Long, captureId: Long, partialText: String) {
                        cb.onPartialResult(voiceTxnId, captureId, partialText)
                    }

                    override fun onFinalResult(
                        voiceTxnId: Long,
                        captureId: Long,
                        finalText: String,
                        droppedFramesAck: Long,
                    ) {
                        cb.onFinalResult(voiceTxnId, captureId, finalText, droppedFramesAck)
                    }

                    override fun onAsrError(
                        voiceTxnId: Long,
                        captureId: Long,
                        errorCode: Int,
                        message: String,
                        lastPartial: String,
                    ) {
                        cb.onAsrError(voiceTxnId, captureId, errorCode, message, lastPartial)
                    }
                }
            }
            engine.openAsrSession(
                voiceTxnId = voiceTxnId,
                captureId = captureId,
                inputStream = stream,
                closeable = readPipeFd,
                localOnlyHotwords = localOnlyHotwords?.toList().orEmpty(),
                callback = adaptedCallback,
            )
        }

        override fun reportDroppedFrames(voiceTxnId: Long, captureId: Long, droppedFramesTotal: Long) {
            engine.reportDroppedFrames(voiceTxnId, captureId, droppedFramesTotal)
        }

        override fun finishAudioDeadline(voiceTxnId: Long, captureId: Long, deadlineMs: Long) {
            engine.finishAudioDeadline(voiceTxnId, captureId, deadlineMs)
        }

        override fun cancelAsrSession(voiceTxnId: Long, captureId: Long) {
            engine.cancelAsrSession(voiceTxnId, captureId)
        }

        override fun runOfflinePolish(reqId: Long, sanitizedText: String?, callback: IOfflinePolishCallback?) {
            val adaptedCallback = callback?.let { cb ->
                object : WorkerPolishCallback {
                    override fun onPolishResult(reqId: Long, polishedText: String) {
                        cb.onPolishResult(reqId, polishedText)
                    }

                    override fun onPolishError(reqId: Long, errorCode: Int, message: String) {
                        cb.onPolishError(reqId, errorCode, message)
                    }
                }
            }
            engine.runOfflinePolish(reqId, sanitizedText.orEmpty(), adaptedCallback)
        }

        override fun cancelOfflinePolish(reqId: Long) {
            engine.cancelOfflinePolish(reqId)
        }

        override fun pushWorkerConfig(configBundle: Bundle?) {
            if (configBundle == null) return
            val map = LinkedHashMap<String, Any?>()
            for (key in configBundle.keySet()) {
                @Suppress("DEPRECATION")
                map[key] = configBundle.get(key)
            }
            engine.updateConfig(map)
        }

        override fun getWorkerState(): Bundle {
            val snap = engine.getWorkerStateSnapshot()
            return Bundle().apply {
                putString("state", snap.state)
                putInt("active_count", snap.activeCount)
                putFloat("anon_pss_mb", snap.anonPssMb)
                putFloat("mmap_mb", snap.mmapMb)
                putBoolean("asr_pack_ready", snap.asrPackReady)
                putBoolean("slm_pack_ready", snap.slmPackReady)
                putInt("tombstone_count", snap.tombstoneCount)
                putLong("last_idle_reclaim_ms", snap.lastIdleReclaimMs)
            }
        }

        override fun shutdownNow() {
            engine.shutdownNow()
            stopSelf()
        }
    }

    override fun onBind(intent: Intent?): IBinder = binder

    @Suppress("DEPRECATION")
    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        if (level >= android.content.ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN && ::engine.isInitialized) {
            engine.reclaimIfIdle()
        }
    }

    override fun onLowMemory() {
        super.onLowMemory()
        if (::engine.isInitialized) {
            engine.reclaimIfIdle()
        }
    }

    override fun onDestroy() {
        if (::engine.isInitialized) {
            engine.shutdownNow()
        }
        super.onDestroy()
    }
}
