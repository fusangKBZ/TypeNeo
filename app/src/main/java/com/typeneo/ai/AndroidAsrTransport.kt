package com.typeneo.ai

import android.content.Context
import android.content.Intent
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.ParcelFileDescriptor
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import com.typeneo.contracts.AsrScopeTag
import com.typeneo.contracts.AsrStreamListener
import com.typeneo.contracts.ProviderConfig
import com.typeneo.contracts.worker.IAiWorkerService
import com.typeneo.contracts.worker.IAsrWorkerCallback
import com.typeneo.ime.voice.PcmAudioPreProcessor
import com.typeneo.ime.voice.SpeechLift
import com.typeneo.worker.StreamingAsrProvider
import com.typeneo.worker.StreamingAsrSession
import okhttp3.Call
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Base64
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executor
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.Future
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

/**
 * Speaker-attributed utterance segment parsed from diarization-capable ASR APIs.
 */
data class DiarizedSegment(
    val speaker: String,
    val text: String,
    val startMs: Long = 0L,
    val endMs: Long = 0L,
)

/**
 * Result of a WAV cloud transcription call, optionally containing speaker diarization segments.
 */
data class AsrTranscribeResult(
    val text: String,
    val segments: List<DiarizedSegment> = emptyList(),
)

/**
 * Callback events emitted by [SystemSpeechRecognizerPort] (Android native `SpeechRecognizer`).
 */
interface SystemSpeechRecognizerCallback {
    fun onPartial(text: String)
    fun onFinal(text: String)
    fun onError(errorCode: Int, message: String)
}

/**
 * Injectable abstraction over Android `SpeechRecognizer` for clean JVM unit testing.
 * All methods MUST be invoked on the main Looper thread.
 */
interface SystemSpeechRecognizerPort {
    fun startListening(hotwords: List<String>, callback: SystemSpeechRecognizerCallback)
    fun stopListening()
    fun cancel()
    fun destroy()
}

/**
 * Real Android `SpeechRecognizer` adapter. NEVER opens `AudioRecord`; the system owns the mic.
 */
class AndroidSystemSpeechRecognizer(
    private val context: Context,
) : SystemSpeechRecognizerPort {

    private var recognizer: SpeechRecognizer? = null

    override fun startListening(hotwords: List<String>, callback: SystemSpeechRecognizerCallback) {
        destroy()
        if (!SpeechRecognizer.isRecognitionAvailable(context)) {
            callback.onError(SpeechRecognizer.ERROR_CLIENT, "RECOGNITION_UNAVAILABLE")
            return
        }
        val instance = SpeechRecognizer.createSpeechRecognizer(context)
        recognizer = instance
        instance.setRecognitionListener(object : RecognitionListener {
            override fun onReadyForSpeech(params: Bundle?) = Unit
            override fun onBeginningOfSpeech() = Unit
            override fun onRmsChanged(rmsdB: Float) = Unit
            override fun onBufferReceived(buffer: ByteArray?) = Unit
            override fun onEndOfSpeech() = Unit

            override fun onError(error: Int) {
                callback.onError(error, mapSpeechErrorCode(error))
            }

            override fun onResults(results: Bundle?) {
                val text = results
                    ?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                    ?.firstOrNull()
                    ?.trim()
                    .orEmpty()
                callback.onFinal(text)
            }

            override fun onPartialResults(partialResults: Bundle?) {
                val text = partialResults
                    ?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                    ?.firstOrNull()
                    ?.trim()
                    .orEmpty()
                if (text.isNotEmpty()) {
                    callback.onPartial(text)
                }
            }

            override fun onEvent(eventType: Int, params: Bundle?) = Unit
        })

        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
            putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 1)
        }
        instance.startListening(intent)
    }

    override fun stopListening() {
        try {
            recognizer?.stopListening()
        } catch (_: Throwable) {
        }
    }

    override fun cancel() {
        try {
            recognizer?.cancel()
        } catch (_: Throwable) {
        }
    }

    override fun destroy() {
        val current = recognizer ?: return
        recognizer = null
        try {
            current.destroy()
        } catch (_: Throwable) {
        }
    }

    companion object {
        fun mapSpeechErrorCode(code: Int): String = when (code) {
            SpeechRecognizer.ERROR_AUDIO -> "ERROR_AUDIO"
            SpeechRecognizer.ERROR_CLIENT -> "ERROR_CLIENT"
            SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> "ERROR_INSUFFICIENT_PERMISSIONS"
            SpeechRecognizer.ERROR_NETWORK -> "ERROR_NETWORK"
            SpeechRecognizer.ERROR_NETWORK_TIMEOUT -> "ERROR_NETWORK_TIMEOUT"
            SpeechRecognizer.ERROR_NO_MATCH -> "ERROR_NO_MATCH"
            SpeechRecognizer.ERROR_RECOGNIZER_BUSY -> "ERROR_RECOGNIZER_BUSY"
            SpeechRecognizer.ERROR_SERVER -> "ERROR_SERVER"
            SpeechRecognizer.ERROR_SPEECH_TIMEOUT -> "ERROR_SPEECH_TIMEOUT"
            else -> "ERROR_$code"
        }
    }
}

/**
 * Callback bridge for `:ai_worker` Binder callbacks so IPC tests run on JVM.
 */
interface WorkerBinderAsrCallback {
    fun onPartialResult(voiceTxnId: Long, captureId: Long, partialText: String)
    fun onFinalResult(voiceTxnId: Long, captureId: Long, finalText: String, droppedFramesAck: Long)
    fun onAsrError(voiceTxnId: Long, captureId: Long, errorCode: Int, message: String, lastPartial: String)
}

/**
 * Injectable port mirroring the ASR subset of `IAiWorkerService`.
 */
interface AiWorkerServicePort {
    fun openAsrSession(
        voiceTxnId: Long,
        captureId: Long,
        readPipeFd: ParcelFileDescriptor?,
        sampleRateHz: Int,
        channelCount: Int,
        pcmBitDepth: Int,
        localOnlyHotwords: List<String>,
        callback: WorkerBinderAsrCallback,
    )

    fun reportDroppedFrames(voiceTxnId: Long, captureId: Long, droppedFramesTotal: Long)
    fun finishAudioDeadline(voiceTxnId: Long, captureId: Long, deadlineMs: Long)
    fun cancelAsrSession(voiceTxnId: Long, captureId: Long)
}

/**
 * Production adapter wrapping the real AIDL [IAiWorkerService] binder proxy.
 */
class AidlAiWorkerServiceAdapter(
    private val service: IAiWorkerService,
) : AiWorkerServicePort {

    override fun openAsrSession(
        voiceTxnId: Long,
        captureId: Long,
        readPipeFd: ParcelFileDescriptor?,
        sampleRateHz: Int,
        channelCount: Int,
        pcmBitDepth: Int,
        localOnlyHotwords: List<String>,
        callback: WorkerBinderAsrCallback,
    ) {
        val stub = object : IAsrWorkerCallback.Stub() {
            override fun onPartialResult(voiceTxnId: Long, captureId: Long, partialText: String?) {
                callback.onPartialResult(voiceTxnId, captureId, partialText.orEmpty())
            }

            override fun onFinalResult(
                voiceTxnId: Long,
                captureId: Long,
                finalText: String?,
                droppedFramesAck: Long,
            ) {
                callback.onFinalResult(voiceTxnId, captureId, finalText.orEmpty(), droppedFramesAck)
            }

            override fun onAsrError(
                voiceTxnId: Long,
                captureId: Long,
                errorCode: Int,
                message: String?,
                lastPartial: String?,
            ) {
                callback.onAsrError(
                    voiceTxnId,
                    captureId,
                    errorCode,
                    message.orEmpty(),
                    lastPartial.orEmpty(),
                )
            }
        }
        service.openAsrSession(
            voiceTxnId,
            captureId,
            readPipeFd,
            sampleRateHz,
            channelCount,
            pcmBitDepth,
            localOnlyHotwords,
            stub,
        )
    }

    override fun reportDroppedFrames(voiceTxnId: Long, captureId: Long, droppedFramesTotal: Long) {
        service.reportDroppedFrames(voiceTxnId, captureId, droppedFramesTotal)
    }

    override fun finishAudioDeadline(voiceTxnId: Long, captureId: Long, deadlineMs: Long) {
        service.finishAudioDeadline(voiceTxnId, captureId, deadlineMs)
    }

    override fun cancelAsrSession(voiceTxnId: Long, captureId: Long) {
        service.cancelAsrSession(voiceTxnId, captureId)
    }
}

/**
 * Full Contract C-3 / C-4 [AsrSessionTransport] implementation covering:
 * - [AsrScopeTag.SYSTEM_ASR]: Android `SpeechRecognizer` on main Looper (`SYSTEM_OWNED_MIC`, NEVER opens `AudioRecord`).
 * - [AsrScopeTag.OFFLINE_SENSEVOICE]: Non-blocking AIDL dispatch to `:ai_worker` with mandatory immediate
 *   `:ime`-side `readPipeFd.close()` right after `openAsrSession(...)` returns (prevents 64 KB pipe deadlock).
 * - [AsrScopeTag.CLOUD_ASR]: Reads PCM stream to EOF on background executor, wraps 16kHz/16-bit/mono WAV header,
 *   enforces [ByokGateway.resolveAuthorizedCredential] (`ENDPOINT_REAUTH_REQUIRED` & missing key guards),
 *   uploads via OkHttp Multipart to `<baseUrl>/audio/transcriptions` with filtered `prompt` hotwords only.
 * - Post-release batch fallback for `OFFLINE_SENSEVOICE` and `CLOUD_ASR` (NEVER `SYSTEM_ASR`).
 */
class AndroidAsrSessionTransport(
    private val gateway: ByokGateway,
    private val workerProvider: () -> AiWorkerServicePort? = { null },
    private val systemRecognizerFactory: () -> SystemSpeechRecognizerPort? = { null },
    private val httpClient: OkHttpClient = defaultCloudAsrHttpClient(),
    private val mainLooperExecutor: Executor = defaultMainLooperExecutor(),
    private val workerIpcExecutor: ExecutorService = defaultSingleExecutor("typeneo-asr-worker-ipc"),
    private val cloudExecutor: ExecutorService = defaultCachedExecutor("typeneo-asr-cloud-io"),
    private val pipeStreamOpener: (ParcelFileDescriptor) -> InputStream = { fd ->
        ParcelFileDescriptor.AutoCloseInputStream(fd)
    },
    private val pipeCloser: (ParcelFileDescriptor) -> Unit = { fd ->
        try {
            fd.close()
        } catch (_: Throwable) {
        }
    },
    private val pipeFactory: () -> Pair<ParcelFileDescriptor, ParcelFileDescriptor>? = { createAndroidPipe() },
    private val monotonicClockMs: () -> Long = { System.nanoTime() / 1_000_000L },
    private val asrModelOverrideProvider: (providerId: String) -> String? = { null },
    private val fallbackAsrModelOverrideProvider: (providerId: String) -> String? = { null },
    private val whisperModeProvider: () -> Boolean = { false },
    private val audioCompressor: AudioUploadCompressor? = AndroidAacAudioCompressor,
    private val normalizeQuietPcm: Boolean = true,
    private val streamingPreviewProvider: StreamingAsrProvider? = null,
) : AsrSessionTransport {

    private data class SystemSession(
        val voiceTxnId: Long,
        val captureId: Long,
        val recognizer: SystemSpeechRecognizerPort,
        val listener: AsrStreamListener,
        val terminated: AtomicBoolean = AtomicBoolean(false),
        val destroyed: AtomicBoolean = AtomicBoolean(false),
        @Volatile var lastPartial: String? = null,
    )

    private data class OfflineSession(
        val voiceTxnId: Long,
        val captureId: Long,
        val worker: AiWorkerServicePort,
        val terminated: AtomicBoolean = AtomicBoolean(false),
    )

    private data class CloudSession(
        val voiceTxnId: Long,
        val captureId: Long,
        val terminated: AtomicBoolean = AtomicBoolean(false),
        @Volatile var inputStream: InputStream? = null,
        @Volatile var readPipeFd: ParcelFileDescriptor? = null,
        @Volatile var httpCall: Call? = null,
        @Volatile var saucSession: CloudStreamingAsrSession? = null,
        @Volatile var ioFuture: Future<*>? = null,
    )

    private val systemSessions = ConcurrentHashMap<String, SystemSession>()
    private val offlineSessions = ConcurrentHashMap<String, OfflineSession>()
    private val cloudSessions = ConcurrentHashMap<String, CloudSession>()
    private val bufferedPcmBySession = ConcurrentHashMap<String, ByteArray>()
    private val bufferedPcmOrder = ArrayDeque<String>()

    private fun putBufferedPcm(key: String, bytes: ByteArray) {
        synchronized(bufferedPcmOrder) {
            bufferedPcmOrder.remove(key)
            bufferedPcmOrder.addLast(key)
            bufferedPcmBySession[key] = bytes
            while (bufferedPcmOrder.size > MAX_BUFFERED_PCM_SESSIONS) {
                val oldest = bufferedPcmOrder.removeFirst()
                bufferedPcmBySession.remove(oldest)
            }
        }
    }

    fun clearBufferedPcm(voiceTxnId: Long, captureId: Long) {
        val key = sessionKey(voiceTxnId, captureId)
        synchronized(bufferedPcmOrder) {
            bufferedPcmOrder.remove(key)
            bufferedPcmBySession.remove(key)
        }
    }

    internal fun bufferedPcmCount(): Int = bufferedPcmBySession.size

    fun getBufferedPcm(voiceTxnId: Long, captureId: Long): ByteArray? =
        bufferedPcmBySession[sessionKey(voiceTxnId, captureId)]

    override fun openSystemSession(
        voiceTxnId: Long,
        captureId: Long,
        hotwords: List<String>,
        listener: AsrStreamListener,
    ) {
        val recognizer = systemRecognizerFactory()
        if (recognizer == null) {
            listener.onIncompleteOrFailed(voiceTxnId, captureId, null, "SYSTEM_RECOGNIZER_UNAVAILABLE")
            return
        }

        val key = sessionKey(voiceTxnId, captureId)
        val session = SystemSession(
            voiceTxnId = voiceTxnId,
            captureId = captureId,
            recognizer = recognizer,
            listener = listener,
        )
        systemSessions.put(key, session)?.let { previous ->
            terminateSystemSession(previous, cancelRecognizer = true)
        }

        mainLooperExecutor.execute {
            if (session.terminated.get()) {
                destroySystemRecognizerOnce(session)
                return@execute
            }
            try {
                recognizer.startListening(
                    hotwords = hotwords,
                    callback = object : SystemSpeechRecognizerCallback {
                        override fun onPartial(text: String) {
                            if (session.terminated.get()) return
                            session.lastPartial = text
                            listener.onPartial(voiceTxnId, captureId, text)
                        }

                        override fun onFinal(text: String) {
                            if (!session.terminated.compareAndSet(false, true)) return
                            systemSessions.remove(key, session)
                            destroySystemRecognizerOnce(session)
                            if (text.isBlank()) {
                                listener.onIncompleteOrFailed(
                                    voiceTxnId,
                                    captureId,
                                    session.lastPartial,
                                    "SYSTEM_ASR_EMPTY_RESULT",
                                )
                            } else {
                                listener.onFinal(voiceTxnId, captureId, text, monotonicClockMs())
                            }
                        }

                        override fun onError(errorCode: Int, message: String) {
                            if (!session.terminated.compareAndSet(false, true)) return
                            systemSessions.remove(key, session)
                            destroySystemRecognizerOnce(session)
                            listener.onIncompleteOrFailed(
                                voiceTxnId,
                                captureId,
                                session.lastPartial,
                                "SYSTEM_ASR_ERROR_$errorCode: $message",
                            )
                        }
                    },
                )
            } catch (e: Throwable) {
                if (session.terminated.compareAndSet(false, true)) {
                    systemSessions.remove(key, session)
                    destroySystemRecognizerOnce(session)
                    listener.onIncompleteOrFailed(
                        voiceTxnId,
                        captureId,
                        session.lastPartial,
                        "SYSTEM_ASR_START_FAILED: ${e.message ?: e::class.java.simpleName}",
                    )
                }
            }
        }
    }

    override fun openOfflineSession(
        voiceTxnId: Long,
        captureId: Long,
        readPipeFd: ParcelFileDescriptor?,
        hotwords: List<String>,
        listener: AsrStreamListener,
    ) {
        val worker = workerProvider()
        if (worker == null) {
            if (readPipeFd != null) pipeCloser(readPipeFd)
            listener.onIncompleteOrFailed(voiceTxnId, captureId, null, "WORKER_UNAVAILABLE")
            return
        }
        if (readPipeFd == null) {
            listener.onIncompleteOrFailed(voiceTxnId, captureId, null, "OFFLINE_PCM_PIPE_NULL")
            return
        }

        val key = sessionKey(voiceTxnId, captureId)
        val session = OfflineSession(
            voiceTxnId = voiceTxnId,
            captureId = captureId,
            worker = worker,
        )
        offlineSessions[key] = session

        val adaptedCallback = object : WorkerBinderAsrCallback {
            override fun onPartialResult(voiceTxnId: Long, captureId: Long, partialText: String) {
                if (session.terminated.get()) return
                listener.onPartial(voiceTxnId, captureId, partialText)
            }

            override fun onFinalResult(
                voiceTxnId: Long,
                captureId: Long,
                finalText: String,
                droppedFramesAck: Long,
            ) {
                if (!session.terminated.compareAndSet(false, true)) return
                offlineSessions.remove(key, session)
                listener.onFinal(voiceTxnId, captureId, finalText, monotonicClockMs())
            }

            override fun onAsrError(
                voiceTxnId: Long,
                captureId: Long,
                errorCode: Int,
                message: String,
                lastPartial: String,
            ) {
                if (!session.terminated.compareAndSet(false, true)) return
                offlineSessions.remove(key, session)
                listener.onIncompleteOrFailed(
                    voiceTxnId,
                    captureId,
                    lastPartial.takeIf { it.isNotEmpty() },
                    "WORKER_ASR_ERROR_$errorCode: $message",
                )
            }
        }

        // Non-blocking Binder dispatch: never run synchronous openAsrSession on the caller/main thread.
        workerIpcExecutor.execute {
            try {
                if (session.terminated.get()) {
                    worker.cancelAsrSession(voiceTxnId, captureId)
                    return@execute
                }
                worker.openAsrSession(
                    voiceTxnId = voiceTxnId,
                    captureId = captureId,
                    readPipeFd = readPipeFd,
                    sampleRateHz = SAMPLE_RATE_HZ,
                    channelCount = CHANNEL_COUNT,
                    pcmBitDepth = PCM_BIT_DEPTH,
                    localOnlyHotwords = hotwords,
                    callback = adaptedCallback,
                )
            } catch (e: Throwable) {
                if (session.terminated.compareAndSet(false, true)) {
                    offlineSessions.remove(key, session)
                    listener.onIncompleteOrFailed(
                        voiceTxnId,
                        captureId,
                        null,
                        "WORKER_IPC_FAILED: ${e.message ?: e::class.java.simpleName}",
                    )
                }
            } finally {
                // MANDATORY Contract C-4 Invariant #1:
                // Immediately close :ime's local copy of readPipeFd after openAsrSession(...) returns
                // (or throws) so :ime's writer thread receives EPIPE instead of deadlocking at 64 KB.
                pipeCloser(readPipeFd)
            }
        }
    }

    override fun openCloudSession(
        providerId: String,
        voiceTxnId: Long,
        captureId: Long,
        readPipeFd: ParcelFileDescriptor?,
        hotwords: List<String>,
        listener: AsrStreamListener,
    ) {
        if (readPipeFd == null) {
            listener.onIncompleteOrFailed(voiceTxnId, captureId, null, "CLOUD_PCM_PIPE_NULL")
            return
        }

        // Early authorization gate before opening the stream.
        val initialAuth = gateway.resolveAuthorizedCredential(providerId)
        if (initialAuth is CredentialAuthResult.Denied) {
            pipeCloser(readPipeFd)
            listener.onIncompleteOrFailed(
                voiceTxnId,
                captureId,
                null,
                "${initialAuth.errorKind}: ${initialAuth.detail}",
            )
            return
        }
        val initialProvider = (initialAuth as CredentialAuthResult.Authorized).provider
        val initialApiKey = initialAuth.apiKey
        val initialAsrModel = asrModelOverrideProvider(providerId)?.takeIf { it.isNotBlank() }
            ?: initialProvider.asrModelId
        if (initialAsrModel.isNullOrBlank()) {
            pipeCloser(readPipeFd)
            listener.onIncompleteOrFailed(
                voiceTxnId,
                captureId,
                null,
                "UNSUPPORTED_ASR: Provider '$providerId' has no asrModelId",
            )
            return
        }

        val capability = AsrCapabilityResolver.resolveCloudProfile(initialProvider, initialAsrModel)
        val key = sessionKey(voiceTxnId, captureId)
        val session = CloudSession(
            voiceTxnId = voiceTxnId,
            captureId = captureId,
            readPipeFd = readPipeFd,
        )
        cloudSessions[key] = session

        if (AsrCapabilityResolver.isCloudStreamingWs(capability.protocol)) {
            val future = cloudExecutor.submit {
                runCloudStreamingDictationSession(
                    session = session,
                    key = key,
                    protocol = capability.protocol,
                    provider = initialProvider,
                    apiKey = initialApiKey,
                    asrModel = initialAsrModel,
                    readPipeFd = readPipeFd,
                    hotwords = hotwords,
                    listener = listener,
                )
            }
            session.ioFuture = future
            return
        }

        val future = cloudExecutor.submit {
            val pcmBuffer = ByteArrayOutputStream()
            val chunk = ByteArray(PIPE_READ_BUFFER_SIZE)
            var stream: InputStream? = null
            var previewSession: StreamingAsrSession? = null
            var previewInitFailed = false
            var lastPreviewText = ""
            try {
                stream = pipeStreamOpener(readPipeFd)
                session.inputStream = stream
                while (!session.terminated.get()) {
                    val read = stream.read(chunk)
                    if (read == -1) break
                    if (read > 0) {
                        pcmBuffer.write(chunk, 0, read)
                        val provider = streamingPreviewProvider
                        if (!previewInitFailed && provider?.isAvailable == true && !session.terminated.get()) {
                            val activePreview = previewSession ?: runCatching {
                                provider.createSession()
                            }.getOrNull().also {
                                if (it == null) {
                                    previewInitFailed = true
                                } else {
                                    previewSession = it
                                }
                            }
                            if (activePreview != null) {
                                val partial = runCatching {
                                    activePreview.acceptPcm16Le(chunk, 0, read)
                                }.getOrNull()?.trim().orEmpty()
                                if (partial.isNotEmpty() &&
                                    partial != lastPreviewText &&
                                    !session.terminated.get()
                                ) {
                                    lastPreviewText = partial
                                    listener.onPartial(voiceTxnId, captureId, partial)
                                }
                            }
                        }
                    }
                }
                previewSession?.let {
                    previewSession = null
                    runCatching { it.close() }
                }
                if (session.terminated.get()) return@submit

                val pcmBytes = pcmBuffer.toByteArray()
                if (pcmBytes.isEmpty()) {
                    if (session.terminated.compareAndSet(false, true)) {
                        cloudSessions.remove(key, session)
                        bufferedPcmBySession.remove(key)
                        listener.onIncompleteOrFailed(voiceTxnId, captureId, null, "EMPTY_AUDIO")
                    }
                    return@submit
                }

                if (!whisperModeProvider() && pcmBytes.size >= MIN_SILENCE_GATE_PCM_BYTES) {
                    val rms = PcmAudioPreProcessor.computeNormalizedRms(pcmBytes)
                    val hasAudibleLift = rms >= MIN_AUDIBLE_RMS_THRESHOLD && SpeechLift.hasSpeechLift(pcmBytes)
                    if (rms < SILENCE_GATE_RMS_THRESHOLD && !hasAudibleLift) {
                        if (session.terminated.compareAndSet(false, true)) {
                            cloudSessions.remove(key, session)
                            bufferedPcmBySession.remove(key)
                            listener.onIncompleteOrFailed(voiceTxnId, captureId, null, "EMPTY_AUDIO")
                        }
                        return@submit
                    }
                }

                if (pcmBytes.size <= MAX_FALLBACK_PCM_BYTES) {
                    putBufferedPcm(key, pcmBytes)
                }

                executeCloudUpload(
                    session = session,
                    key = key,
                    providerId = providerId,
                    pcmBytes = pcmBytes,
                    hotwords = hotwords,
                    listener = listener,
                    isFallback = false,
                )
            } catch (e: IOException) {
                if (session.terminated.compareAndSet(false, true)) {
                    cloudSessions.remove(key, session)
                    listener.onIncompleteOrFailed(
                        voiceTxnId,
                        captureId,
                        null,
                        "CLOUD_PIPE_IO_ERROR: ${e.message ?: e::class.java.simpleName}",
                    )
                }
            } catch (e: Throwable) {
                if (session.terminated.compareAndSet(false, true)) {
                    cloudSessions.remove(key, session)
                    listener.onIncompleteOrFailed(
                        voiceTxnId,
                        captureId,
                        null,
                        "CLOUD_ASR_ERROR: ${e.message ?: e::class.java.simpleName}",
                    )
                }
            } finally {
                previewSession?.let {
                    previewSession = null
                    runCatching { it.close() }
                }
                try {
                    stream?.close()
                } catch (_: Throwable) {
                }
                session.inputStream = null
                session.readPipeFd = null
                pipeCloser(readPipeFd)
            }
        }
        session.ioFuture = future
    }

    override fun reportDroppedFrames(
        scope: AsrScopeTag,
        voiceTxnId: Long,
        captureId: Long,
        droppedFramesTotal: Long,
    ) {
        if (scope != AsrScopeTag.OFFLINE_SENSEVOICE) return
        val session = offlineSessions[sessionKey(voiceTxnId, captureId)] ?: return
        if (session.terminated.get()) return
        workerIpcExecutor.execute {
            try {
                session.worker.reportDroppedFrames(voiceTxnId, captureId, droppedFramesTotal)
            } catch (_: Throwable) {
            }
        }
    }

    override fun finishAudio(
        scope: AsrScopeTag,
        voiceTxnId: Long,
        captureId: Long,
        deadlineMs: Long,
    ) {
        val key = sessionKey(voiceTxnId, captureId)
        when (scope) {
            AsrScopeTag.SYSTEM_ASR -> {
                val session = systemSessions[key] ?: return
                if (session.terminated.get()) return
                mainLooperExecutor.execute {
                    if (!session.terminated.get()) {
                        session.recognizer.stopListening()
                    }
                }
            }
            AsrScopeTag.OFFLINE_SENSEVOICE -> {
                val session = offlineSessions[key] ?: return
                if (session.terminated.get()) return
                workerIpcExecutor.execute {
                    try {
                        session.worker.finishAudioDeadline(voiceTxnId, captureId, deadlineMs)
                    } catch (_: Throwable) {
                    }
                }
            }
            AsrScopeTag.CLOUD_ASR -> {
                // Pipe EOF is the primary end-of-audio signal; deadline is enforced by AsrRouter.
            }
        }
    }

    override fun cancelSession(
        scope: AsrScopeTag,
        voiceTxnId: Long,
        captureId: Long,
    ) {
        val key = sessionKey(voiceTxnId, captureId)
        when (scope) {
            AsrScopeTag.SYSTEM_ASR -> {
                val session = systemSessions.remove(key) ?: return
                terminateSystemSession(session, cancelRecognizer = true)
            }
            AsrScopeTag.OFFLINE_SENSEVOICE -> {
                val session = offlineSessions.remove(key)
                session?.terminated?.set(true)
                val worker = session?.worker ?: workerProvider() ?: return
                workerIpcExecutor.execute {
                    try {
                        worker.cancelAsrSession(voiceTxnId, captureId)
                    } catch (_: Throwable) {
                    }
                }
            }
            AsrScopeTag.CLOUD_ASR -> {
                bufferedPcmBySession.remove(key)
                val session = cloudSessions.remove(key) ?: return
                if (!session.terminated.compareAndSet(false, true)) return
                session.httpCall?.cancel()
                session.saucSession?.cancel()
                session.saucSession = null
                try {
                    session.inputStream?.close()
                } catch (_: Throwable) {
                }
                session.readPipeFd?.let { pipeCloser(it) }
                session.ioFuture?.cancel(true)
            }
        }
    }

    override fun submitPostReleaseBatchFallback(
        targetScope: AsrScopeTag,
        targetProviderId: String?,
        voiceTxnId: Long,
        captureId: Long,
        bufferedPcm: ByteArray,
        hotwords: List<String>,
        listener: AsrStreamListener,
    ): Boolean {
        if (bufferedPcm.isEmpty()) return false
        return when (targetScope) {
            // Strict Contract C-3 rule: NEVER submit batch fallback to SYSTEM_ASR.
            AsrScopeTag.SYSTEM_ASR -> false

            AsrScopeTag.CLOUD_ASR -> {
                val providerId = targetProviderId?.takeIf { it.isNotBlank() } ?: return false
                val auth = gateway.resolveAuthorizedCredential(providerId)
                if (auth !is CredentialAuthResult.Authorized) return false
                val fbModel = fallbackAsrModelOverrideProvider(providerId)?.takeIf { it.isNotBlank() }
                    ?: asrModelOverrideProvider(providerId)?.takeIf { it.isNotBlank() }
                    ?: auth.provider.asrModelId
                if (fbModel.isNullOrBlank()) return false
                if (AsrCapabilityResolver.isXfyunRtasrModel(fbModel, auth.provider.baseUrl, providerId) ||
                    AsrCapabilityResolver.isDoubaoRealtimeModel(fbModel, auth.provider.baseUrl) ||
                    AsrCapabilityResolver.isDoubaoSaucModel(fbModel, auth.provider.baseUrl)
                ) return false

                val key = sessionKey(voiceTxnId, captureId)
                val session = CloudSession(voiceTxnId = voiceTxnId, captureId = captureId)
                cloudSessions[key] = session
                session.ioFuture = cloudExecutor.submit {
                    executeCloudUpload(
                        session = session,
                        key = key,
                        providerId = providerId,
                        pcmBytes = bufferedPcm,
                        hotwords = hotwords,
                        listener = listener,
                        isFallback = true,
                    )
                }
                true
            }

            AsrScopeTag.OFFLINE_SENSEVOICE -> {
                val worker = workerProvider() ?: return false
                val pipePair = pipeFactory() ?: return false
                val (readFd, writeFd) = pipePair
                openOfflineSession(voiceTxnId, captureId, readFd, hotwords, listener)
                clearBufferedPcm(voiceTxnId, captureId)
                cloudExecutor.submit {
                    try {
                        ParcelFileDescriptor.AutoCloseOutputStream(writeFd).use { out ->
                            out.write(bufferedPcm)
                            out.flush()
                        }
                    } catch (_: Throwable) {
                        pipeCloser(writeFd)
                    }
                }
                true
            }
        }
    }

    fun shutdown() {
        systemSessions.keys.toList().forEach { key ->
            systemSessions.remove(key)?.let { terminateSystemSession(it, cancelRecognizer = true) }
        }
        offlineSessions.keys.toList().forEach { key ->
            offlineSessions.remove(key)?.let { session ->
                session.terminated.set(true)
                try {
                    session.worker.cancelAsrSession(session.voiceTxnId, session.captureId)
                } catch (_: Throwable) {
                }
            }
        }
        cloudSessions.keys.toList().forEach { key ->
            cloudSessions.remove(key)?.let { session ->
                if (session.terminated.compareAndSet(false, true)) {
                    session.httpCall?.cancel()
                    session.saucSession?.cancel()
                    session.saucSession = null
                    try {
                        session.inputStream?.close()
                    } catch (_: Throwable) {
                    }
                    session.readPipeFd?.let { pipeCloser(it) }
                    session.ioFuture?.cancel(true)
                }
            }
        }
        synchronized(bufferedPcmOrder) {
            bufferedPcmOrder.clear()
            bufferedPcmBySession.clear()
        }
        workerIpcExecutor.shutdownNow()
        cloudExecutor.shutdownNow()
    }

    /**
     * Opens a live Doubao Realtime 2.x or SAUC v3 WebSocket session with speaker diarization enabled
     * for [com.typeneo.ime.meeting.MeetingRecorderController], reusing this transport's
     * OkHttpClient, credential authorization, and endpoint resolution.
     */
    fun openCloudStreamingMeetingSession(
        providerId: String,
        modelIdOverride: String? = null,
        hotwords: List<String> = emptyList(),
        speakerContextId: String? = null,
        listener: DoubaoSaucWebSocketClient.SaucSessionListener,
    ): CloudStreamingAsrSession? {
        val auth = gateway.resolveAuthorizedCredential(providerId)
        if (auth !is CredentialAuthResult.Authorized) return null
        val effectiveModel = modelIdOverride?.takeIf { it.isNotBlank() }
            ?: asrModelOverrideProvider(providerId)?.takeIf { it.isNotBlank() }
            ?: auth.provider.asrModelId.orEmpty()
        return when {
            AsrCapabilityResolver.isXfyunRtasrModel(effectiveModel, auth.provider.baseUrl, providerId) -> {
                val config = XfyunRtasrWebSocketClient.RtasrSessionConfig(
                    wsUrl = XfyunRtasrWebSocketClient.resolveRtasrWsUrl(auth.provider.baseUrl),
                    apiKey = auth.apiKey,
                    modelId = effectiveModel.ifBlank { XfyunRtasrWebSocketClient.DEFAULT_MODEL_ID },
                    requestSpeakerInfo = true,
                )
                runCatching {
                    android.util.Log.i("TypeNeo", "MeetingXfyunRtasrASR open model=${config.modelId}")
                }
                XfyunRtasrWebSocketClient.openSession(httpClient, config, listener)
            }

            AsrCapabilityResolver.isDoubaoRealtimeModel(effectiveModel, auth.provider.baseUrl) -> {
                val config = DoubaoRealtimeWebSocketClient.RealtimeSessionConfig(
                    wsUrl = DoubaoRealtimeWebSocketClient.resolveRealtimeWsUrl(auth.provider.baseUrl),
                    apiKey = auth.apiKey,
                    modelId = effectiveModel.ifBlank { DoubaoRealtimeWebSocketClient.DEFAULT_REALTIME_MODEL_ID },
                    scenario = "meeting",
                    useServerVad = true,
                    silenceDurationMs = 800,
                    delay = "high",
                    noiseSuppression = 0,
                    requestSpeakerInfo = true,
                    enableSpeakerContext = speakerContextId.isNullOrBlank(),
                    speakerContextId = speakerContextId,
                    hotwords = hotwords,
                )
                runCatching {
                    android.util.Log.i(
                        "TypeNeo",
                        "MeetingRealtimeASR open model=${config.modelId} hasSpeakerCtx=${!speakerContextId.isNullOrBlank()}",
                    )
                }
                DoubaoRealtimeWebSocketClient.openSession(httpClient, config, listener)
            }

            AsrCapabilityResolver.isDoubaoSaucModel(effectiveModel, auth.provider.baseUrl) -> {
                val config = DoubaoSaucWebSocketClient.SaucSessionConfig(
                    wsUrl = DoubaoSaucWebSocketClient.resolveSaucWsUrl(auth.provider.baseUrl),
                    apiKey = auth.apiKey,
                    resourceId = effectiveModel.ifBlank { DoubaoSaucWebSocketClient.DEFAULT_SAUC_RESOURCE_ID },
                    requestSpeakerInfo = true,
                    hotwords = hotwords,
                )
                runCatching {
                    android.util.Log.i("TypeNeo", "MeetingSaucASR open model=${config.resourceId}")
                }
                DoubaoSaucWebSocketClient.openSession(httpClient, config, listener)
            }

            else -> null
        }
    }

    fun openCloudSaucMeetingSession(
        providerId: String,
        modelIdOverride: String? = null,
        hotwords: List<String> = emptyList(),
        listener: DoubaoSaucWebSocketClient.SaucSessionListener,
    ): CloudStreamingAsrSession? = openCloudStreamingMeetingSession(
        providerId = providerId,
        modelIdOverride = modelIdOverride,
        hotwords = hotwords,
        speakerContextId = null,
        listener = listener,
    )

    private fun runCloudStreamingDictationSession(
        session: CloudSession,
        key: String,
        protocol: AsrTransportProtocol,
        provider: ProviderConfig,
        apiKey: String,
        asrModel: String,
        readPipeFd: ParcelFileDescriptor,
        hotwords: List<String>,
        listener: AsrStreamListener,
    ) {
        val voiceTxnId = session.voiceTxnId
        val captureId = session.captureId
        val sessionOpenMs = monotonicClockMs()
        val errorPrefix = when (protocol) {
            AsrTransportProtocol.DOUBAO_REALTIME_WS -> "DOUBAO_REALTIME_ERROR"
            AsrTransportProtocol.XFYUN_RTASR_WS -> "XFYUN_RTASR_ERROR"
            else -> "DOUBAO_SAUC_ERROR"
        }
        val pcmBuffer = ByteArrayOutputStream()
        val chunk = ByteArray(PIPE_READ_BUFFER_SIZE)
        var totalBytesRead = 0L
        var stream: InputStream? = null

        val completionLatch = CountDownLatch(1)
        val latestText = AtomicReference("")
        val finalText = AtomicReference<String?>(null)
        val lastPartialEmitted = AtomicReference("")
        val errorRef = AtomicReference<Pair<Int, String>?>(null)

        val streamListener = object : DoubaoSaucWebSocketClient.SaucSessionListener {
            override fun onResponse(event: DoubaoSaucWebSocketClient.SaucServerEvent.Response) {
                if (session.terminated.get()) return
                val trimmed = event.text.trim()
                if (trimmed.isNotEmpty()) {
                    latestText.set(trimmed)
                    val prev = lastPartialEmitted.getAndSet(trimmed)
                    if (trimmed != prev) {
                        listener.onPartial(voiceTxnId, captureId, trimmed)
                    }
                }
                if (event.isFinalPacket) {
                    finalText.set(trimmed.ifEmpty { latestText.get() })
                    completionLatch.countDown()
                }
            }

            override fun onError(code: Int, message: String) {
                errorRef.compareAndSet(null, code to message)
                completionLatch.countDown()
            }

            override fun onClosed() {
                completionLatch.countDown()
            }
        }

        var streamingSession: CloudStreamingAsrSession? = null
        try {
            runCatching {
                android.util.Log.i(
                    "TypeNeo",
                    "CloudStreamingASR open protocol=$protocol model=$asrModel txn=$voiceTxnId",
                )
            }
            streamingSession = when (protocol) {
                AsrTransportProtocol.DOUBAO_REALTIME_WS -> {
                    val rtConfig = DoubaoRealtimeWebSocketClient.RealtimeSessionConfig(
                        wsUrl = DoubaoRealtimeWebSocketClient.resolveRealtimeWsUrl(provider.baseUrl),
                        apiKey = apiKey,
                        modelId = asrModel.ifBlank { DoubaoRealtimeWebSocketClient.DEFAULT_REALTIME_MODEL_ID },
                        scenario = "ime",
                        useServerVad = false,
                        delay = "medium",
                        noiseSuppression = 1,
                        requestSpeakerInfo = false,
                        hotwords = hotwords,
                    )
                    DoubaoRealtimeWebSocketClient.openSession(
                        baseClient = httpClient,
                        config = rtConfig,
                        listener = streamListener,
                    )
                }

                AsrTransportProtocol.XFYUN_RTASR_WS -> {
                    val xfyunConfig = XfyunRtasrWebSocketClient.RtasrSessionConfig(
                        wsUrl = XfyunRtasrWebSocketClient.resolveRtasrWsUrl(provider.baseUrl),
                        apiKey = apiKey,
                        modelId = asrModel.ifBlank { XfyunRtasrWebSocketClient.DEFAULT_MODEL_ID },
                        requestSpeakerInfo = false,
                    )
                    XfyunRtasrWebSocketClient.openSession(
                        baseClient = httpClient,
                        config = xfyunConfig,
                        listener = streamListener,
                    )
                }

                else -> {
                    val saucConfig = DoubaoSaucWebSocketClient.SaucSessionConfig(
                        wsUrl = DoubaoSaucWebSocketClient.resolveSaucWsUrl(provider.baseUrl),
                        apiKey = apiKey,
                        resourceId = asrModel.ifBlank { DoubaoSaucWebSocketClient.DEFAULT_SAUC_RESOURCE_ID },
                        requestSpeakerInfo = false,
                        hotwords = hotwords,
                    )
                    DoubaoSaucWebSocketClient.openSession(
                        baseClient = httpClient,
                        config = saucConfig,
                        listener = streamListener,
                    )
                }
            }
            session.saucSession = streamingSession
            if (session.terminated.get()) {
                streamingSession.cancel()
                return
            }

            stream = pipeStreamOpener(readPipeFd)
            session.inputStream = stream
            while (!session.terminated.get()) {
                val read = stream.read(chunk)
                if (read == -1) break
                if (read > 0) {
                    totalBytesRead += read
                    val room = MAX_FALLBACK_PCM_BYTES - pcmBuffer.size()
                    if (room > 0) {
                        pcmBuffer.write(chunk, 0, read.coerceAtMost(room))
                    }
                    if (errorRef.get() == null) {
                        streamingSession.sendPcm(chunk, 0, read)
                    }
                }
            }
            if (session.terminated.get()) return

            val pcmBytes = pcmBuffer.toByteArray()
            if (totalBytesRead == 0L || pcmBytes.isEmpty()) {
                if (session.terminated.compareAndSet(false, true)) {
                    cloudSessions.remove(key, session)
                    bufferedPcmBySession.remove(key)
                    listener.onIncompleteOrFailed(voiceTxnId, captureId, null, "EMPTY_AUDIO")
                }
                return
            }

            // Preserve bounded PCM buffer for post-release fallback until cloud final succeeds.
            if (pcmBytes.size <= MAX_FALLBACK_PCM_BYTES) {
                putBufferedPcm(key, pcmBytes)
            }

            // Silence gate ONLY if cloud hasn't already returned partial text.
            if (!whisperModeProvider() &&
                latestText.get().isBlank() &&
                pcmBytes.size >= MIN_SILENCE_GATE_PCM_BYTES
            ) {
                val rms = PcmAudioPreProcessor.computeNormalizedRms(pcmBytes)
                val hasAudibleLift = rms >= MIN_AUDIBLE_RMS_THRESHOLD && SpeechLift.hasSpeechLift(pcmBytes)
                if (rms < SILENCE_GATE_RMS_THRESHOLD && !hasAudibleLift) {
                    if (session.terminated.compareAndSet(false, true)) {
                        cloudSessions.remove(key, session)
                        bufferedPcmBySession.remove(key)
                        listener.onIncompleteOrFailed(voiceTxnId, captureId, null, "EMPTY_AUDIO")
                    }
                    return
                }
            }

            if (errorRef.get() == null) {
                streamingSession.finishAudio()
                completionLatch.await(12_000L, TimeUnit.MILLISECONDS)
            }
            if (session.terminated.get()) return

            val err = errorRef.get()
            val resolvedText = (finalText.get() ?: latestText.get()).trim()
            if (err != null && finalText.get().isNullOrBlank()) {
                runCatching {
                    android.util.Log.w(
                        "TypeNeo",
                        "CloudStreamingASR error protocol=$protocol model=$asrModel code=${err.first} msg=${err.second} latencyMs=${monotonicClockMs() - sessionOpenMs}",
                    )
                }
                if (session.terminated.compareAndSet(false, true)) {
                    cloudSessions.remove(key, session)
                    listener.onIncompleteOrFailed(
                        voiceTxnId,
                        captureId,
                        resolvedText.takeIf { it.isNotEmpty() },
                        "${errorPrefix}_${err.first}: ${err.second}",
                    )
                }
                return
            }
            if (resolvedText.isNotEmpty()) {
                val readyMs = monotonicClockMs()
                runCatching {
                    android.util.Log.i(
                        "TypeNeo",
                        "CloudStreamingASR final protocol=$protocol model=$asrModel latencyMs=${readyMs - sessionOpenMs} chars=${resolvedText.length}",
                    )
                }
                if (session.terminated.compareAndSet(false, true)) {
                    cloudSessions.remove(key, session)
                    bufferedPcmBySession.remove(key)
                    listener.onFinal(voiceTxnId, captureId, resolvedText, readyMs)
                }
            } else {
                if (session.terminated.compareAndSet(false, true)) {
                    cloudSessions.remove(key, session)
                    listener.onIncompleteOrFailed(
                        voiceTxnId,
                        captureId,
                        null,
                        if (err != null) "${errorPrefix}_${err.first}: ${err.second}" else "EMPTY_AUDIO",
                    )
                }
            }
        } catch (e: IOException) {
            if (session.terminated.compareAndSet(false, true)) {
                cloudSessions.remove(key, session)
                listener.onIncompleteOrFailed(
                    voiceTxnId,
                    captureId,
                    latestText.get().takeIf { it.isNotBlank() },
                    "CLOUD_PIPE_IO_ERROR: ${e.message ?: e::class.java.simpleName}",
                )
            }
        } catch (e: Throwable) {
            if (session.terminated.compareAndSet(false, true)) {
                cloudSessions.remove(key, session)
                listener.onIncompleteOrFailed(
                    voiceTxnId,
                    captureId,
                    latestText.get().takeIf { it.isNotBlank() },
                    "$errorPrefix: ${e.message ?: e::class.java.simpleName}",
                )
            }
        } finally {
            streamingSession?.cancel()
            session.saucSession = null
            try {
                stream?.close()
            } catch (_: Throwable) {
            }
            session.inputStream = null
            session.readPipeFd = null
            pipeCloser(readPipeFd)
        }
    }

    private fun executeCloudUpload(
        session: CloudSession,
        key: String,
        providerId: String,
        pcmBytes: ByteArray,
        hotwords: List<String>,
        listener: AsrStreamListener,
        isFallback: Boolean = false,
    ) {
        // Re-check authorization immediately before upload (catches mid-session key revoke or URL change).
        val auth = gateway.resolveAuthorizedCredential(providerId)
        if (auth is CredentialAuthResult.Denied) {
            if (isFallback) bufferedPcmBySession.remove(key)
            if (session.terminated.compareAndSet(false, true)) {
                cloudSessions.remove(key, session)
                listener.onIncompleteOrFailed(
                    session.voiceTxnId,
                    session.captureId,
                    null,
                    "${auth.errorKind}: ${auth.detail}",
                )
            }
            return
        }
        val (provider, apiKey) = auth as CredentialAuthResult.Authorized
        val asrModel = (if (isFallback) {
            fallbackAsrModelOverrideProvider(providerId)
        } else {
            asrModelOverrideProvider(providerId)
        })?.takeIf { it.isNotBlank() } ?: provider.asrModelId
        if (asrModel.isNullOrBlank()) {
            if (isFallback) bufferedPcmBySession.remove(key)
            if (session.terminated.compareAndSet(false, true)) {
                cloudSessions.remove(key, session)
                listener.onIncompleteOrFailed(
                    session.voiceTxnId,
                    session.captureId,
                    null,
                    "UNSUPPORTED_ASR: Provider '$providerId' has no asrModelId",
                )
            }
            return
        }

        val effectivePcm = if (normalizeQuietPcm) {
            PcmAudioPreProcessor.normalizePcm16Le(pcmBytes, SAMPLE_RATE_HZ, whisperModeProvider())
        } else {
            pcmBytes
        }
        val kind = resolveCloudAsrKind(provider, asrModel)
        val supportsM4a = supportsM4aUpload(kind)
        val m4aBytes = if (supportsM4a) {
            audioCompressor?.compressPcmToM4aOrNull(effectivePcm, SAMPLE_RATE_HZ)
        } else {
            null
        }
        val wavBytes = buildWavBytes(
            pcmBytes = effectivePcm,
            sampleRateHz = SAMPLE_RATE_HZ,
            channelCount = CHANNEL_COUNT,
            bitsPerSample = PCM_BIT_DEPTH,
        )
        val uploadAsM4a = m4aBytes != null

        val request = try {
            buildCloudAsrRequest(
                provider = provider,
                apiKey = apiKey,
                asrModel = asrModel,
                wavBytes = wavBytes,
                hotwords = hotwords,
                requestSpeakerInfo = false,
                m4aBytes = m4aBytes,
            )
        } catch (e: DeepSeekPayloadTooLargeException) {
            bufferedPcmBySession.remove(key)
            if (session.terminated.compareAndSet(false, true)) {
                cloudSessions.remove(key, session)
                listener.onIncompleteOrFailed(
                    session.voiceTxnId,
                    session.captureId,
                    null,
                    e.message ?: "CLOUD_ASR_HTTP_413: Payload too large",
                )
            }
            return
        } catch (e: Throwable) {
            if (isFallback) bufferedPcmBySession.remove(key)
            if (session.terminated.compareAndSet(false, true)) {
                cloudSessions.remove(key, session)
                listener.onIncompleteOrFailed(
                    session.voiceTxnId,
                    session.captureId,
                    null,
                    "CLOUD_ASR_BUILD_ERROR: ${e.message ?: e::class.java.simpleName}",
                )
            }
            return
        }

        val call = httpClient.newCall(request)
        session.httpCall = call
        if (session.terminated.get()) {
            call.cancel()
            return
        }

        try {
            var activeResponse = call.execute()
            try {
                if (session.terminated.get()) return
                if (!activeResponse.isSuccessful && uploadAsM4a && (activeResponse.code == 400 || activeResponse.code == 415)) {
                    activeResponse.close()
                    val wavRetryRequest = buildCloudAsrRequest(
                        provider = provider,
                        apiKey = apiKey,
                        asrModel = asrModel,
                        wavBytes = wavBytes,
                        hotwords = hotwords,
                        requestSpeakerInfo = false,
                        m4aBytes = null,
                    )
                    val retryCall = httpClient.newCall(wavRetryRequest)
                    session.httpCall = retryCall
                    if (session.terminated.get()) {
                        retryCall.cancel()
                        return
                    }
                    activeResponse = retryCall.execute()
                }
                val response = activeResponse
                if (session.terminated.get()) return
                if (!response.isSuccessful) {
                    val errorKind = ByokGateway.mapHttpStatusToErrorKind(response.code)
                    if (session.terminated.compareAndSet(false, true)) {
                        cloudSessions.remove(key, session)
                        listener.onIncompleteOrFailed(
                            session.voiceTxnId,
                            session.captureId,
                            null,
                            "CLOUD_ASR_HTTP_${response.code} ($errorKind): ${response.message}",
                        )
                    }
                    return
                }

                val doubaoStatus = if (kind == CloudAsrProviderKind.DOUBAO_FLASH) {
                    response.header("X-Api-Status-Code")?.takeIf { it.isNotBlank() && it != "20000000" }
                } else {
                    null
                }
                if (doubaoStatus != null) {
                    if (session.terminated.compareAndSet(false, true)) {
                        cloudSessions.remove(key, session)
                        listener.onIncompleteOrFailed(
                            session.voiceTxnId,
                            session.captureId,
                            null,
                            "DOUBAO_ASR_STATUS_$doubaoStatus: ${response.header("X-Api-Message").orEmpty()}",
                        )
                    }
                    return
                }

                val bodyText = response.body?.string().orEmpty()
                val parsed = parseCloudAsrResponse(provider, asrModel, bodyText)
                if (parsed == null) {
                    if (session.terminated.compareAndSet(false, true)) {
                        cloudSessions.remove(key, session)
                        listener.onIncompleteOrFailed(
                            session.voiceTxnId,
                            session.captureId,
                            null,
                            "CLOUD_ASR_INVALID_RESPONSE",
                        )
                    }
                    return
                }

                if (session.terminated.compareAndSet(false, true)) {
                    cloudSessions.remove(key, session)
                    bufferedPcmBySession.remove(key)
                    listener.onFinal(
                        session.voiceTxnId,
                        session.captureId,
                        parsed.text,
                        monotonicClockMs(),
                    )
                }
            } finally {
                runCatching { activeResponse.close() }
            }
        } catch (e: IOException) {
            if (isFallback) bufferedPcmBySession.remove(key)
            if (session.terminated.compareAndSet(false, true)) {
                cloudSessions.remove(key, session)
                listener.onIncompleteOrFailed(
                    session.voiceTxnId,
                    session.captureId,
                    null,
                    "CLOUD_ASR_NETWORK_ERROR: ${e.message ?: e::class.java.simpleName}",
                )
            }
        } finally {
            session.httpCall = null
            if (isFallback) bufferedPcmBySession.remove(key)
        }
    }

    /**
     * One-shot WAV transcription reusing the same multi-provider cloud ASR dispatch
     * (SiliconFlow SenseVoice, Alibaba DashScope Qwen3-ASR, Volcengine Doubao Flash ASR
     * with native speaker diarization, MiniMax speech_to_text, and OpenAI-compatible endpoints).
     */
    fun transcribeWavWithSpeakers(
        wavBytes: ByteArray,
        providerId: String,
        hotwords: List<String> = emptyList(),
        modelIdOverride: String? = null,
        requestSpeakerInfo: Boolean = true,
        callTimeoutMs: Long? = null,
        alreadyNormalized: Boolean = false,
    ): Result<AsrTranscribeResult> {
        if (wavBytes.isEmpty()) {
            return Result.failure(IllegalArgumentException("EMPTY_AUDIO"))
        }
        val auth = gateway.resolveAuthorizedCredential(providerId)
        if (auth is CredentialAuthResult.Denied) {
            return Result.failure(IllegalStateException("${auth.errorKind}: ${auth.detail}"))
        }
        val (provider, apiKey) = auth as CredentialAuthResult.Authorized
        val asrModel = modelIdOverride?.takeIf { it.isNotBlank() }
            ?: asrModelOverrideProvider(providerId)?.takeIf { it.isNotBlank() }
            ?: provider.asrModelId?.takeIf { it.isNotBlank() }
            ?: return Result.failure(IllegalStateException("UNSUPPORTED_ASR: Provider '$providerId' has no asrModelId"))

        val client = if (callTimeoutMs != null) {
            httpClient.newBuilder()
                .callTimeout(callTimeoutMs, TimeUnit.MILLISECONDS)
                .build()
        } else {
            httpClient
        }

        val kind = resolveCloudAsrKind(provider, asrModel)
        if (kind == CloudAsrProviderKind.DOUBAO_REALTIME_WS ||
            kind == CloudAsrProviderKind.DOUBAO_SAUC_WS ||
            kind == CloudAsrProviderKind.XFYUN_RTASR_WS
        ) {
            return Result.failure(
                IllegalStateException("$kind uses WebSocket streaming, not HTTP upload"),
            )
        }
        val extractedPcm = extractPcm16FromWavOrNull(wavBytes)
        val effectivePcm = if (extractedPcm != null) {
            if (!alreadyNormalized && normalizeQuietPcm) {
                PcmAudioPreProcessor.normalizePcm16Le(extractedPcm, SAMPLE_RATE_HZ, whisperModeProvider())
            } else {
                extractedPcm
            }
        } else {
            null
        }
        val effectiveWav = if (effectivePcm != null && extractedPcm != null && effectivePcm !== extractedPcm) {
            buildWavBytes(effectivePcm, SAMPLE_RATE_HZ, CHANNEL_COUNT, PCM_BIT_DEPTH)
        } else {
            wavBytes
        }
        val m4aBytes = if (effectivePcm != null && supportsM4aUpload(kind)) {
            audioCompressor?.compressPcmToM4aOrNull(effectivePcm, SAMPLE_RATE_HZ)
        } else {
            null
        }

        return try {
            val request = buildCloudAsrRequest(
                provider = provider,
                apiKey = apiKey,
                asrModel = asrModel,
                wavBytes = effectiveWav,
                hotwords = hotwords,
                requestSpeakerInfo = requestSpeakerInfo,
                m4aBytes = m4aBytes,
            )
            var activeResp = client.newCall(request).execute()
            try {
                // Retry once with WAV when an M4A upload is rejected with HTTP 400 or 415.
                if (!activeResp.isSuccessful && m4aBytes != null && (activeResp.code == 400 || activeResp.code == 415)) {
                    activeResp.close()
                    val wavRetryReq = buildCloudAsrRequest(
                        provider = provider,
                        apiKey = apiKey,
                        asrModel = asrModel,
                        wavBytes = effectiveWav,
                        hotwords = hotwords,
                        requestSpeakerInfo = requestSpeakerInfo,
                        m4aBytes = null,
                    )
                    activeResp = client.newCall(wavRetryReq).execute()
                }
                // MiniMax verbose_json graceful fallback to json if server rejects verbose_json
                if (!activeResp.isSuccessful &&
                    requestSpeakerInfo &&
                    kind == CloudAsrProviderKind.MINIMAX &&
                    activeResp.code == 400
                ) {
                    activeResp.close()
                    val retryReq = buildCloudAsrRequest(
                        provider = provider,
                        apiKey = apiKey,
                        asrModel = asrModel,
                        wavBytes = effectiveWav,
                        hotwords = hotwords,
                        requestSpeakerInfo = false,
                        m4aBytes = null,
                    )
                    activeResp = client.newCall(retryReq).execute()
                }

                val response = activeResp
                val bodyText = response.body?.string().orEmpty()
                if (!response.isSuccessful) {
                    val errorKind = ByokGateway.mapHttpStatusToErrorKind(response.code)
                    return Result.failure(IOException("CLOUD_ASR_HTTP_${response.code} ($errorKind): ${response.message}"))
                }
                val doubaoStatus = if (kind == CloudAsrProviderKind.DOUBAO_FLASH) {
                    response.header("X-Api-Status-Code")?.takeIf { it.isNotBlank() && it != "20000000" }
                } else {
                    null
                }
                if (doubaoStatus != null) {
                    return Result.failure(IOException("DOUBAO_ASR_STATUS_$doubaoStatus: ${response.header("X-Api-Message").orEmpty()}"))
                }
                val parsed = parseCloudAsrResponse(provider, asrModel, bodyText)
                    ?: return Result.failure(IOException("CLOUD_ASR_INVALID_RESPONSE"))
                Result.success(parsed)
            } finally {
                runCatching { activeResp.close() }
            }
        } catch (e: Throwable) {
            Result.failure(e)
        }
    }

    private fun terminateSystemSession(session: SystemSession, cancelRecognizer: Boolean) {
        if (!session.terminated.compareAndSet(false, true)) return
        mainLooperExecutor.execute {
            if (cancelRecognizer) {
                try {
                    session.recognizer.cancel()
                } catch (_: Throwable) {
                }
            }
            destroySystemRecognizerOnce(session)
        }
    }

    private fun destroySystemRecognizerOnce(session: SystemSession) {
        if (!session.destroyed.compareAndSet(false, true)) return
        try {
            session.recognizer.destroy()
        } catch (_: Throwable) {
        }
    }

    private fun sessionKey(voiceTxnId: Long, captureId: Long): String = "$voiceTxnId:$captureId"

    companion object {
        const val SAMPLE_RATE_HZ = 16_000
        const val CHANNEL_COUNT = 1
        const val PCM_BIT_DEPTH = 16
        const val WAV_HEADER_SIZE_BYTES = 44
        const val DEEPSEEK_MAX_AUDIO_BYTES = 8 * 1024 * 1024
        const val MAX_FALLBACK_PCM_BYTES = 16 * 1024 * 1024
        const val MAX_BUFFERED_PCM_SESSIONS = 2
        internal const val MIN_SILENCE_GATE_PCM_BYTES = SAMPLE_RATE_HZ * 2 * 3 / 10 // 0.3s
        internal const val SILENCE_GATE_RMS_THRESHOLD = 0.002f
        internal const val MIN_AUDIBLE_RMS_THRESHOLD = 0.0003f
        private const val PIPE_READ_BUFFER_SIZE = 4096
        private val WAV_MEDIA_TYPE = "audio/wav".toMediaType()
        private val MP4_MEDIA_TYPE = "audio/mp4".toMediaType()
        private val JSON_MEDIA_TYPE = "application/json; charset=utf-8".toMediaType()

        internal fun supportsM4aUpload(kind: CloudAsrProviderKind): Boolean = when (kind) {
            CloudAsrProviderKind.SILICONFLOW,
            CloudAsrProviderKind.MINIMAX,
            CloudAsrProviderKind.OPENAI_COMPAT,
            -> true
            CloudAsrProviderKind.DEEPSEEK_ASR,
            CloudAsrProviderKind.DOUBAO_FLASH,
            CloudAsrProviderKind.DOUBAO_REALTIME_WS,
            CloudAsrProviderKind.DOUBAO_SAUC_WS,
            CloudAsrProviderKind.XFYUN_RTASR_WS,
            CloudAsrProviderKind.DASHSCOPE_QWEN3,
            -> false
        }

        internal fun extractPcm16FromWavOrNull(wavBytes: ByteArray): ByteArray? {
            if (wavBytes.size <= WAV_HEADER_SIZE_BYTES) return null
            if (wavBytes[0] != 'R'.code.toByte() ||
                wavBytes[1] != 'I'.code.toByte() ||
                wavBytes[2] != 'F'.code.toByte() ||
                wavBytes[3] != 'F'.code.toByte() ||
                wavBytes[8] != 'W'.code.toByte() ||
                wavBytes[9] != 'A'.code.toByte() ||
                wavBytes[10] != 'V'.code.toByte() ||
                wavBytes[11] != 'E'.code.toByte()
            ) {
                return null
            }
            var offset = 12
            var fmtValid = false
            var dataStart = -1
            var dataEnd = -1
            val buf = ByteBuffer.wrap(wavBytes).order(ByteOrder.LITTLE_ENDIAN)
            while (offset + 8 <= wavBytes.size) {
                val chunkSize = buf.getInt(offset + 4).toLong() and 0xFFFF_FFFFL
                val payloadStart = offset + 8
                val isFmt = wavBytes[offset] == 'f'.code.toByte() &&
                    wavBytes[offset + 1] == 'm'.code.toByte() &&
                    wavBytes[offset + 2] == 't'.code.toByte() &&
                    wavBytes[offset + 3] == ' '.code.toByte()
                val isData = wavBytes[offset] == 'd'.code.toByte() &&
                    wavBytes[offset + 1] == 'a'.code.toByte() &&
                    wavBytes[offset + 2] == 't'.code.toByte() &&
                    wavBytes[offset + 3] == 'a'.code.toByte()

                if (isFmt) {
                    if (chunkSize < 16L || payloadStart.toLong() + 16L > wavBytes.size.toLong()) {
                        return null
                    }
                    val audioFormat = buf.getShort(payloadStart).toInt() and 0xFFFF
                    val numChannels = buf.getShort(payloadStart + 2).toInt() and 0xFFFF
                    val sampleRate = buf.getInt(payloadStart + 4)
                    val bitsPerSample = buf.getShort(payloadStart + 14).toInt() and 0xFFFF
                    if (audioFormat != 1 ||
                        numChannels != CHANNEL_COUNT ||
                        sampleRate != SAMPLE_RATE_HZ ||
                        bitsPerSample != PCM_BIT_DEPTH
                    ) {
                        return null
                    }
                    fmtValid = true
                } else if (isData) {
                    if (payloadStart >= wavBytes.size) return null
                    val end = minOf(wavBytes.size.toLong(), payloadStart.toLong() + chunkSize).toInt()
                    if (end <= payloadStart) return null
                    dataStart = payloadStart
                    dataEnd = end
                }

                if (fmtValid && dataStart >= 0) {
                    return wavBytes.copyOfRange(dataStart, dataEnd)
                }
                val next = payloadStart.toLong() + chunkSize + (chunkSize and 1L)
                if (next <= offset.toLong() || next > wavBytes.size.toLong()) break
                offset = next.toInt()
            }
            return if (fmtValid && dataStart >= 0 && dataEnd > dataStart) {
                wavBytes.copyOfRange(dataStart, dataEnd)
            } else {
                null
            }
        }

        class DeepSeekPayloadTooLargeException(message: String) : IOException(message)

        enum class CloudAsrProviderKind {
            SILICONFLOW,
            DASHSCOPE_QWEN3,
            DOUBAO_FLASH,
            DOUBAO_REALTIME_WS,
            DOUBAO_SAUC_WS,
            XFYUN_RTASR_WS,
            MINIMAX,
            DEEPSEEK_ASR,
            OPENAI_COMPAT,
        }

        internal fun resolveCloudAsrKind(
            provider: ProviderConfig,
            asrModel: String,
        ): CloudAsrProviderKind {
            val normalized = ByokGateway.normalizeBaseUrl(provider.baseUrl)
            val host = runCatching { java.net.URI(normalized).host.orEmpty() }.getOrDefault("")
            return when {
                AsrCapabilityResolver.isXfyunRtasrModel(asrModel, provider.baseUrl, provider.id) ->
                    CloudAsrProviderKind.XFYUN_RTASR_WS

                AsrCapabilityResolver.isDoubaoRealtimeModel(asrModel, provider.baseUrl) ->
                    CloudAsrProviderKind.DOUBAO_REALTIME_WS

                AsrCapabilityResolver.isDoubaoSaucModel(asrModel, provider.baseUrl) ->
                    CloudAsrProviderKind.DOUBAO_SAUC_WS

                provider.id.equals("doubao_asr", ignoreCase = true) ||
                    host.contains("openspeech.bytedance.com", ignoreCase = true) ||
                    asrModel.contains("bigasr", ignoreCase = true) -> CloudAsrProviderKind.DOUBAO_FLASH

                provider.id.equals("dashscope", ignoreCase = true) ||
                    host.contains("dashscope.aliyuncs.com", ignoreCase = true) ||
                    asrModel.contains("qwen3-asr", ignoreCase = true) ||
                    asrModel.contains("qwen-audio", ignoreCase = true) -> CloudAsrProviderKind.DASHSCOPE_QWEN3

                provider.id.equals("siliconflow", ignoreCase = true) ||
                    host.contains("siliconflow.cn", ignoreCase = true) -> CloudAsrProviderKind.SILICONFLOW

                provider.id.equals("minimax", ignoreCase = true) ||
                    host.contains("minimax", ignoreCase = true) ||
                    asrModel.startsWith("asr-", ignoreCase = true) -> CloudAsrProviderKind.MINIMAX

                provider.id.equals("deepseek", ignoreCase = true) ||
                    host.contains("deepseek.com", ignoreCase = true) ||
                    asrModel.equals("deepseek-asr", ignoreCase = true) -> CloudAsrProviderKind.DEEPSEEK_ASR

                else -> CloudAsrProviderKind.OPENAI_COMPAT
            }
        }

        internal fun buildCloudAsrRequest(
            provider: ProviderConfig,
            apiKey: String,
            asrModel: String,
            wavBytes: ByteArray,
            hotwords: List<String>,
            requestSpeakerInfo: Boolean,
            m4aBytes: ByteArray? = null,
        ): Request {
            val normalized = ByokGateway.normalizeBaseUrl(provider.baseUrl)
            val kind = resolveCloudAsrKind(provider, asrModel)
            return when (kind) {
                CloudAsrProviderKind.DASHSCOPE_QWEN3 -> {
                    val endpoint = if (normalized.endsWith("/chat/completions", ignoreCase = true)) {
                        normalized
                    } else {
                        "$normalized/chat/completions"
                    }
                    val b64 = Base64.getEncoder().encodeToString(wavBytes)
                    val contentArr = JSONArray().put(
                        JSONObject()
                            .put("type", "input_audio")
                            .put(
                                "input_audio",
                                JSONObject()
                                    .put("data", "data:audio/wav;base64,$b64")
                                    .put("format", "wav"),
                            ),
                    )
                    val body = JSONObject()
                        .put("model", asrModel.ifBlank { "qwen3-asr-flash" })
                        .put(
                            "messages",
                            JSONArray().put(
                                JSONObject()
                                    .put("role", "user")
                                    .put("content", contentArr),
                            ),
                        )
                        .put(
                            "asr_options",
                            JSONObject().put("enable_itn", true),
                        )
                    Request.Builder()
                        .url(endpoint)
                        .addHeader("Authorization", "Bearer $apiKey")
                        .post(body.toString().toRequestBody(JSON_MEDIA_TYPE))
                        .build()
                }

                CloudAsrProviderKind.DOUBAO_REALTIME_WS,
                CloudAsrProviderKind.DOUBAO_SAUC_WS,
                CloudAsrProviderKind.XFYUN_RTASR_WS -> {
                    throw IllegalStateException("$kind uses WebSocket streaming, not HTTP upload")
                }

                CloudAsrProviderKind.DOUBAO_FLASH -> {
                    val endpoint = if (normalized.endsWith("/recognize/flash", ignoreCase = true)) {
                        normalized
                    } else {
                        "$normalized/recognize/flash"
                    }
                    val b64 = Base64.getEncoder().encodeToString(wavBytes)
                    val body = JSONObject()
                        .put("user", JSONObject().put("uid", "typeneo"))
                        .put(
                            "audio",
                            JSONObject()
                                .put("format", "wav")
                                .put("codec", "raw")
                                .put("data", b64),
                        )
                        .put(
                            "request",
                            JSONObject()
                                .put("model_name", "bigmodel")
                                .put("enable_itn", true)
                                .put("enable_punc", true)
                                .put("show_utterances", true)
                                .put("enable_speaker_info", requestSpeakerInfo),
                        )
                    val builder = Request.Builder()
                        .url(endpoint)
                        .addHeader("X-Api-Resource-Id", asrModel.ifBlank { "volc.bigasr.auc_turbo" })
                        .addHeader("X-Api-Request-Id", UUID.randomUUID().toString())
                        .addHeader("X-Api-Sequence", "-1")
                        .post(body.toString().toRequestBody(JSON_MEDIA_TYPE))
                    val colonIdx = apiKey.indexOf(':')
                    if (colonIdx > 0 && colonIdx < apiKey.lastIndex) {
                        builder.addHeader("X-Api-App-Key", apiKey.substring(0, colonIdx).trim())
                        builder.addHeader("X-Api-Access-Key", apiKey.substring(colonIdx + 1).trim())
                    } else {
                        builder.addHeader("X-Api-Key", apiKey.trim())
                    }
                    builder.build()
                }

                CloudAsrProviderKind.DEEPSEEK_ASR -> {
                    if (wavBytes.size > DEEPSEEK_MAX_AUDIO_BYTES) {
                        throw DeepSeekPayloadTooLargeException(
                            "CLOUD_ASR_HTTP_413: Audio size ${wavBytes.size} exceeds DeepSeek 8 MiB limit",
                        )
                    }
                    val root = normalized
                        .removeSuffix("/v1/tools/asr")
                        .removeSuffix("/v1")
                        .removeSuffix("/V1")
                    val endpoint = "$root/v1/tools/asr"
                    // DeepSeek official ASR accepts ONLY `file` (must NOT send `model`).
                    val multipartBody = MultipartBody.Builder()
                        .setType(MultipartBody.FORM)
                        .addFormDataPart(
                            "file",
                            "audio.wav",
                            wavBytes.toRequestBody(WAV_MEDIA_TYPE),
                        )
                        .build()
                    Request.Builder()
                        .url(endpoint)
                        .addHeader("Authorization", "Bearer $apiKey")
                        .post(multipartBody)
                        .build()
                }

                CloudAsrProviderKind.MINIMAX,
                CloudAsrProviderKind.SILICONFLOW,
                CloudAsrProviderKind.OPENAI_COMPAT,
                -> {
                    val (endpoint, isMiniMax) = resolveCloudAsrEndpoint(provider, asrModel)
                    val modelToUse = when (kind) {
                        CloudAsrProviderKind.SILICONFLOW -> asrModel.ifBlank { "FunAudioLLM/SenseVoiceSmall" }
                        CloudAsrProviderKind.MINIMAX -> asrModel.ifBlank { "asr-1.0" }
                        else -> asrModel
                    }
                    val useM4a = m4aBytes != null && m4aBytes.isNotEmpty()
                    val fileName = if (useM4a) "audio.m4a" else "audio.wav"
                    val fileBytes = if (useM4a) m4aBytes!! else wavBytes
                    val fileMediaType = if (useM4a) MP4_MEDIA_TYPE else WAV_MEDIA_TYPE
                    val multipartBuilder = MultipartBody.Builder()
                        .setType(MultipartBody.FORM)
                        .addFormDataPart(
                            "file",
                            fileName,
                            fileBytes.toRequestBody(fileMediaType),
                        )
                        .addFormDataPart("model", modelToUse)
                    if (isMiniMax) {
                        multipartBuilder.addFormDataPart(
                            "response_format",
                            if (requestSpeakerInfo) "verbose_json" else "json",
                        )
                    }
                    val filteredPrompt = hotwords
                        .map { it.trim() }
                        .filter { it.isNotEmpty() }
                        .joinToString(", ")
                    if (filteredPrompt.isNotEmpty() && kind != CloudAsrProviderKind.SILICONFLOW) {
                        multipartBuilder.addFormDataPart("prompt", filteredPrompt)
                    }
                    Request.Builder()
                        .url(endpoint)
                        .addHeader("Authorization", "Bearer $apiKey")
                        .post(multipartBuilder.build())
                        .build()
                }
            }
        }

        internal fun parseCloudAsrResponse(
            provider: ProviderConfig,
            asrModel: String,
            bodyJson: String,
        ): AsrTranscribeResult? {
            return when (resolveCloudAsrKind(provider, asrModel)) {
                CloudAsrProviderKind.DASHSCOPE_QWEN3 -> parseDashScopeAsrResponse(bodyJson)
                CloudAsrProviderKind.DOUBAO_FLASH -> parseDoubaoFlashAsrResponse(bodyJson)
                else -> {
                    val text = extractTranscriptText(bodyJson) ?: return null
                    val segs = extractSpeakerSegments(bodyJson)
                    AsrTranscribeResult(text = text, segments = segs)
                }
            }
        }

        internal fun parseDashScopeAsrResponse(bodyJson: String): AsrTranscribeResult? {
            return try {
                val obj = JSONObject(bodyJson)
                val choices = obj.optJSONArray("choices")
                val msg = choices?.optJSONObject(0)?.optJSONObject("message")
                val content = msg?.opt("content")
                val text = when (content) {
                    is String -> content
                    is JSONArray -> buildString {
                        for (i in 0 until content.length()) {
                            val item = content.optJSONObject(i)
                            val t = item?.optString("text", "").orEmpty()
                            if (t.isNotEmpty()) append(t)
                        }
                    }
                    else -> extractTranscriptText(bodyJson)
                }
                if (text == null) null else AsrTranscribeResult(text = text.trim())
            } catch (_: Throwable) {
                null
            }
        }

        internal fun parseDoubaoFlashAsrResponse(bodyJson: String): AsrTranscribeResult? {
            return try {
                val obj = JSONObject(bodyJson)
                val resultObj = obj.optJSONObject("result") ?: obj
                val text = if (resultObj.has("text") && !resultObj.isNull("text")) {
                    resultObj.optString("text", "")
                } else {
                    ""
                }
                val segments = mutableListOf<DiarizedSegment>()
                val utterances = resultObj.optJSONArray("utterances")
                if (utterances != null) {
                    for (i in 0 until utterances.length()) {
                        val u = utterances.optJSONObject(i) ?: continue
                        val uText = u.optString("text", "").trim()
                        if (uText.isEmpty()) continue
                        val additions = u.optJSONObject("additions")
                        val rawSpk = additions?.optString("speaker", "")?.takeIf { it.isNotBlank() }
                            ?: u.optString("speaker", "").takeIf { it.isNotBlank() }
                        val spkLabel = normalizeSpeakerLabel(rawSpk)
                        segments.add(
                            DiarizedSegment(
                                speaker = spkLabel,
                                text = uText,
                                startMs = u.optLong("start_time", 0L),
                                endMs = u.optLong("end_time", 0L),
                            ),
                        )
                    }
                }
                val finalText = text.ifBlank { segments.joinToString("") { it.text } }.trim()
                if (finalText.isEmpty() && segments.isEmpty()) {
                    if (resultObj.has("text")) AsrTranscribeResult("") else null
                } else {
                    AsrTranscribeResult(text = finalText, segments = segments)
                }
            } catch (_: Throwable) {
                null
            }
        }

        internal fun extractSpeakerSegments(bodyJson: String): List<DiarizedSegment> {
            return try {
                val obj = JSONObject(bodyJson)
                val dataObj = obj.optJSONObject("data")
                val segmentsArr = obj.optJSONArray("segments") ?: dataObj?.optJSONArray("segments")
                    ?: return emptyList()
                val out = mutableListOf<DiarizedSegment>()
                for (i in 0 until segmentsArr.length()) {
                    val seg = segmentsArr.optJSONObject(i) ?: continue
                    val segText = seg.optString("text", "").trim()
                    if (segText.isEmpty()) continue
                    val rawSpk = seg.opt("speaker")?.toString()?.takeIf { it.isNotBlank() && it != "null" }
                        ?: seg.opt("speaker_id")?.toString()?.takeIf { it.isNotBlank() && it != "null" }
                    val startMs = ((seg.optDouble("start", 0.0)) * 1000.0).toLong()
                    val endMs = ((seg.optDouble("end", 0.0)) * 1000.0).toLong()
                    out.add(
                        DiarizedSegment(
                            speaker = normalizeSpeakerLabel(rawSpk),
                            text = segText,
                            startMs = startMs,
                            endMs = endMs,
                        ),
                    )
                }
                out
            } catch (_: Throwable) {
                emptyList()
            }
        }

        private fun normalizeSpeakerLabel(raw: String?): String {
            if (raw.isNullOrBlank()) return ""
            val trimmed = raw.trim()
            return if (trimmed.startsWith("发言人")) trimmed else "发言人 $trimmed"
        }

        /**
         * Wraps raw little-endian PCM bytes in a standard 44-byte RIFF/WAVE header.
         */
        fun buildWavBytes(
            pcmBytes: ByteArray,
            sampleRateHz: Int = SAMPLE_RATE_HZ,
            channelCount: Int = CHANNEL_COUNT,
            bitsPerSample: Int = PCM_BIT_DEPTH,
        ): ByteArray {
            val byteRate = sampleRateHz * channelCount * (bitsPerSample / 8)
            val blockAlign = channelCount * (bitsPerSample / 8)
            val dataSize = pcmBytes.size
            val chunkSize = 36 + dataSize

            val out = ByteArray(WAV_HEADER_SIZE_BYTES + dataSize)
            val buf = ByteBuffer.wrap(out).order(ByteOrder.LITTLE_ENDIAN)
            // RIFF header
            buf.put('R'.code.toByte())
            buf.put('I'.code.toByte())
            buf.put('F'.code.toByte())
            buf.put('F'.code.toByte())
            buf.putInt(chunkSize)
            buf.put('W'.code.toByte())
            buf.put('A'.code.toByte())
            buf.put('V'.code.toByte())
            buf.put('E'.code.toByte())
            // fmt subchunk
            buf.put('f'.code.toByte())
            buf.put('m'.code.toByte())
            buf.put('t'.code.toByte())
            buf.put(' '.code.toByte())
            buf.putInt(16) // PCM subchunk size
            buf.putShort(1.toShort()) // AudioFormat = 1 (PCM)
            buf.putShort(channelCount.toShort())
            buf.putInt(sampleRateHz)
            buf.putInt(byteRate)
            buf.putShort(blockAlign.toShort())
            buf.putShort(bitsPerSample.toShort())
            // data subchunk
            buf.put('d'.code.toByte())
            buf.put('a'.code.toByte())
            buf.put('t'.code.toByte())
            buf.put('a'.code.toByte())
            buf.putInt(dataSize)
            buf.put(pcmBytes)
            return out
        }

        internal fun resolveCloudAsrEndpoint(
            provider: ProviderConfig,
            asrModel: String,
        ): Pair<String, Boolean> {
            val normalized = ByokGateway.normalizeBaseUrl(provider.baseUrl)
            val host = runCatching { java.net.URI(normalized).host.orEmpty() }.getOrDefault("")
            val isMiniMax = provider.id.equals("minimax", ignoreCase = true) ||
                host.contains("minimax", ignoreCase = true) ||
                asrModel.startsWith("asr-", ignoreCase = true)
            val endpoint = if (isMiniMax) {
                if (normalized.endsWith("/speech_to_text", ignoreCase = true)) {
                    normalized
                } else {
                    "$normalized/speech_to_text"
                }
            } else {
                "$normalized/audio/transcriptions"
            }
            return endpoint to isMiniMax
        }

        internal fun extractTranscriptText(bodyJson: String): String? {
            return try {
                val obj = JSONObject(bodyJson)
                val topLevelText = if (obj.has("text") && !obj.isNull("text")) {
                    obj.getString("text")
                } else {
                    null
                }
                if (!topLevelText.isNullOrEmpty()) {
                    return topLevelText
                }
                val dataObj = obj.optJSONObject("data")
                if (dataObj != null && dataObj.has("text") && !dataObj.isNull("text")) {
                    val dataText = dataObj.getString("text")
                    if (dataText.isNotEmpty()) return dataText
                }
                val segments = obj.optJSONArray("segments") ?: dataObj?.optJSONArray("segments")
                if (segments != null) {
                    val joined = buildString {
                        for (i in 0 until segments.length()) {
                            val segText = segments.optJSONObject(i)?.optString("text", "").orEmpty()
                            if (segText.isNotEmpty()) append(segText)
                        }
                    }
                    if (joined.isNotEmpty()) return joined
                }
                topLevelText ?: dataObj?.takeIf { it.has("text") && !it.isNull("text") }?.getString("text")
            } catch (_: Throwable) {
                null
            }
        }

        fun defaultCloudAsrHttpClient(): OkHttpClient = OkHttpClient.Builder()
            .connectionPool(okhttp3.ConnectionPool(6, 5, TimeUnit.MINUTES))
            .connectTimeout(5, TimeUnit.SECONDS)
            .readTimeout(20, TimeUnit.SECONDS)
            .writeTimeout(20, TimeUnit.SECONDS)
            .build()

        private fun defaultMainLooperExecutor(): Executor = Executor { runnable ->
            val looper = Looper.getMainLooper()
            if (looper != null && Looper.myLooper() == looper) {
                runnable.run()
            } else if (looper != null) {
                Handler(looper).post(runnable)
            } else {
                runnable.run()
            }
        }

        private fun defaultSingleExecutor(name: String): ExecutorService =
            Executors.newSingleThreadExecutor { r ->
                Thread(r, name).apply { isDaemon = true }
            }

        private fun defaultCachedExecutor(name: String): ExecutorService =
            Executors.newCachedThreadPool { r ->
                Thread(r, name).apply { isDaemon = true }
            }

        private fun createAndroidPipe(): Pair<ParcelFileDescriptor, ParcelFileDescriptor>? {
            return try {
                val fds = ParcelFileDescriptor.createPipe()
                if (fds != null && fds.size == 2) fds[0] to fds[1] else null
            } catch (_: Throwable) {
                null
            }
        }
    }
}
