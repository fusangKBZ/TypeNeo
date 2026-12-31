package com.typeneo.ai

import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.net.URI
import java.util.Base64
import java.util.UUID
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong

/**
 * Volcengine Doubao Realtime Speech Recognition (2.0 / 2.5) JSON-event WebSocket client.
 *
 * Protocol reference:
 * https://docs.volcengine.com/docs/doubao-voice/real-time-speech-recognition?lang=zh
 */
object DoubaoRealtimeWebSocketClient {

    const val DEFAULT_REALTIME_WS_URL = "wss://openspeech.bytedance.com/api/v3/speech-to-text/realtime"
    const val DEFAULT_REALTIME_MODEL_ID = "seed-asr-realtime-2.5-261225"
    const val AUDIO_CHUNK_BYTES = 2560 // 80ms @ 16kHz mono PCM16 (recommended 20-100ms)
    const val MAX_PRE_READY_BUFFER_BYTES = 128 * 1024 // ~4s @ 16kHz mono PCM16

    data class RealtimeSessionConfig(
        val wsUrl: String = DEFAULT_REALTIME_WS_URL,
        val apiKey: String,
        val modelId: String = DEFAULT_REALTIME_MODEL_ID,
        val scenario: String = "ime",
        val useServerVad: Boolean = false,
        val silenceDurationMs: Int = 800,
        val delay: String = "medium",
        val noiseSuppression: Int = 1,
        val requestSpeakerInfo: Boolean = false,
        val enableSpeakerContext: Boolean = false,
        val speakerContextId: String? = null,
        val hotwords: List<String> = emptyList(),
    )

    data class RealtimeSegment(
        val startMs: Long,
        val endMs: Long,
        val text: String,
        val speaker: String,
    )

    sealed interface RealtimeServerEvent {
        data class SessionCreated(
            val sessionId: String,
            val speakerContextId: String? = null,
        ) : RealtimeServerEvent

        data class SpeechStarted(
            val itemId: String,
            val audioStartMs: Long,
        ) : RealtimeServerEvent

        data class SpeechStopped(
            val itemId: String,
            val audioEndMs: Long,
        ) : RealtimeServerEvent

        data class TranscriptionPartial(
            val itemId: String,
            val partialTranscript: String,
        ) : RealtimeServerEvent

        data class TranscriptionCompleted(
            val itemId: String,
            val transcript: String,
            val audioDurationMs: Long,
            val segments: List<RealtimeSegment>,
        ) : RealtimeServerEvent

        data class TranscriptEditCompleted(
            val text: String,
        ) : RealtimeServerEvent

        data class SessionClosed(
            val speakerContextId: String? = null,
            val speakerContextStatus: String? = null,
        ) : RealtimeServerEvent

        data class Error(
            val code: Int,
            val rawCode: String,
            val message: String,
            val errorType: String = "",
        ) : RealtimeServerEvent

        data class SessionFailed(
            val code: Int,
            val rawCode: String,
            val message: String,
        ) : RealtimeServerEvent
    }

    fun resolveRealtimeWsUrl(baseUrl: String): String {
        val trimmed = baseUrl.trim()
        if (trimmed.isEmpty()) return DEFAULT_REALTIME_WS_URL

        val lower = trimmed.lowercase()
        val hasRealtimePath = lower.contains("/speech-to-text/realtime")
        val isOpenspeechHost = runCatching {
            URI(trimmed).host.orEmpty().contains("openspeech.bytedance.com", ignoreCase = true)
        }.getOrDefault(lower.contains("openspeech.bytedance.com"))

        if (lower.startsWith("wss://") || lower.startsWith("ws://")) {
            return if (hasRealtimePath || !isOpenspeechHost) trimmed else DEFAULT_REALTIME_WS_URL
        }
        if (lower.startsWith("https://")) {
            return if (hasRealtimePath || !isOpenspeechHost) {
                "wss://${trimmed.substring("https://".length)}"
            } else {
                DEFAULT_REALTIME_WS_URL
            }
        }
        if (lower.startsWith("http://")) {
            return if (hasRealtimePath || !isOpenspeechHost) {
                "ws://${trimmed.substring("http://".length)}"
            } else {
                DEFAULT_REALTIME_WS_URL
            }
        }
        return DEFAULT_REALTIME_WS_URL
    }

    fun buildHandshakeRequest(config: RealtimeSessionConfig): Request =
        Request.Builder()
            .url(resolveRealtimeWsUrl(config.wsUrl))
            .addHeader("X-Api-Key", config.apiKey.trim())
            .build()

    fun buildSessionCreatePayload(
        config: RealtimeSessionConfig,
        eventId: String = nextEventId(),
    ): JSONObject {
        // enable_speaker_info only works when delay is "medium" or "high".
        val effectiveDelay = if (config.requestSpeakerInfo && config.delay.equals("low", ignoreCase = true)) {
            "high"
        } else {
            config.delay.ifBlank { "medium" }
        }

        val transcriptionObj = JSONObject()
            .put("model", config.modelId.ifBlank { DEFAULT_REALTIME_MODEL_ID })
            .put("delay", effectiveDelay)

        val filteredHotwords = config.hotwords
            .map { it.trim() }
            .filter { it.isNotEmpty() }
            .distinct()
        if (filteredHotwords.isNotEmpty()) {
            val keywordsArr = JSONArray()
            filteredHotwords.forEach { keywordsArr.put(it) }
            transcriptionObj.put("keywords", keywordsArr)
        }

        val inputAudioObj = JSONObject()
            .put(
                "format",
                JSONObject()
                    .put("type", "pcm")
                    .put("rate", 16000),
            )
            .put("transcription", transcriptionObj)

        // Omit turn_detection completely in manual dictation mode.
        if (config.useServerVad) {
            inputAudioObj.put(
                "turn_detection",
                JSONObject()
                    .put("type", "server_vad")
                    .put("silence_duration_ms", config.silenceDurationMs),
            )
        }

        // CRITICAL: NEVER include "mode" (seed-asr-realtime-2.0 rejects it; both 2.0 and 2.5 default to "transcribe").
        val sessionObj = JSONObject()
            .put("type", "transcription")
            .put("audio", JSONObject().put("input", inputAudioObj))

        val extRequestObj = JSONObject()
            .put("recognition_scenario", config.scenario.ifBlank { "ime" })
            .put("noise_suppression", config.noiseSuppression)
            .put("enable_itn", true)
            .put("enable_punc", true)
            .put("enable_ddc", true)
            .put("enable_speaker_info", config.requestSpeakerInfo)

        if (config.requestSpeakerInfo) {
            val existingCtxId = config.speakerContextId?.trim()
            if (!existingCtxId.isNullOrEmpty()) {
                extRequestObj.put("speaker_context_id", existingCtxId)
            } else if (config.enableSpeakerContext) {
                extRequestObj.put("enable_speaker_context", true)
            }
        }

        return JSONObject()
            .put("type", "session.create")
            .put("event_id", eventId)
            .put("session", sessionObj)
            .put("extension", JSONObject().put("request", extRequestObj))
    }

    fun buildAudioAppendEvent(
        pcmBytes: ByteArray,
        offset: Int = 0,
        length: Int = pcmBytes.size - offset,
        eventId: String = nextEventId(),
    ): JSONObject {
        val safeOffset = offset.coerceIn(0, pcmBytes.size)
        val safeLen = length.coerceIn(0, pcmBytes.size - safeOffset)
        val slice = if (safeOffset == 0 && safeLen == pcmBytes.size) {
            pcmBytes
        } else {
            pcmBytes.copyOfRange(safeOffset, safeOffset + safeLen)
        }
        val b64 = Base64.getEncoder().encodeToString(slice)
        return JSONObject()
            .put("type", "input_audio_buffer.append")
            .put("event_id", eventId)
            .put("audio", b64)
    }

    fun buildSessionCloseEvent(eventId: String = nextEventId()): JSONObject =
        JSONObject()
            .put("type", "session.close")
            .put("event_id", eventId)

    fun parseServerEvent(text: String): RealtimeServerEvent? {
        val root = runCatching { JSONObject(text) }.getOrNull() ?: return null
        return when (root.optString("type", "").trim()) {
            "session.created" -> {
                val sessionId = root.optJSONObject("session")?.optString("id", "").orEmpty()
                val ctxId = root.optJSONObject("speaker_context")
                    ?.optString("id", "")
                    ?.takeIf { it.isNotBlank() && it != "null" }
                RealtimeServerEvent.SessionCreated(
                    sessionId = sessionId,
                    speakerContextId = ctxId,
                )
            }

            "input_audio_buffer.speech_started" -> {
                RealtimeServerEvent.SpeechStarted(
                    itemId = root.optString("item_id", ""),
                    audioStartMs = root.optLong("audio_start_ms", 0L),
                )
            }

            "input_audio_buffer.speech_stopped" -> {
                RealtimeServerEvent.SpeechStopped(
                    itemId = root.optString("item_id", ""),
                    audioEndMs = root.optLong("audio_end_ms", 0L),
                )
            }

            "conversation.item.input_audio_transcription.partial" -> {
                RealtimeServerEvent.TranscriptionPartial(
                    itemId = root.optString("item_id", ""),
                    partialTranscript = root.optString("partial_transcript", ""),
                )
            }

            "conversation.item.input_audio_transcription.completed" -> {
                val itemId = root.optString("item_id", "")
                val transcript = root.optString("transcript", "")
                val audioDurationMs = root.optJSONObject("usage")?.optLong("audio_duration_ms", 0L) ?: 0L
                val segments = mutableListOf<RealtimeSegment>()
                val segArr = root.optJSONObject("extension")?.optJSONArray("segments")
                if (segArr != null) {
                    for (i in 0 until segArr.length()) {
                        val obj = segArr.optJSONObject(i) ?: continue
                        val segText = obj.optString("text", "")
                        val speaker = obj.opt("speaker")
                            ?.toString()
                            ?.trim()
                            ?.takeIf { it.isNotEmpty() && it != "null" }
                            .orEmpty()
                        segments.add(
                            RealtimeSegment(
                                startMs = obj.optLong("start_ms", 0L),
                                endMs = obj.optLong("end_ms", 0L),
                                text = segText,
                                speaker = speaker,
                            ),
                        )
                    }
                }
                RealtimeServerEvent.TranscriptionCompleted(
                    itemId = itemId,
                    transcript = transcript,
                    audioDurationMs = audioDurationMs,
                    segments = segments,
                )
            }

            "conversation.transcript_edit.completed" -> {
                RealtimeServerEvent.TranscriptEditCompleted(
                    text = root.optString("text", ""),
                )
            }

            "session.closed" -> {
                val ctxObj = root.optJSONObject("speaker_context")
                val ctxId = ctxObj?.optString("id", "")?.takeIf { it.isNotBlank() && it != "null" }
                val ctxStatus = ctxObj?.optString("status", "")?.takeIf { it.isNotBlank() && it != "null" }
                RealtimeServerEvent.SessionClosed(
                    speakerContextId = ctxId,
                    speakerContextStatus = ctxStatus,
                )
            }

            "error" -> {
                val errObj = root.optJSONObject("error")
                val (code, rawCode) = extractErrorCode(errObj)
                val message = errObj?.optString("message", "").orEmpty()
                    .ifBlank { root.optString("message", "") }
                    .ifBlank { rawCode.ifBlank { "REALTIME_ERROR" } }
                val errorType = errObj?.optString("type", "").orEmpty()
                RealtimeServerEvent.Error(
                    code = code,
                    rawCode = rawCode,
                    message = message,
                    errorType = errorType,
                )
            }

            "session.failed" -> {
                val errObj = root.optJSONObject("error")
                val (code, rawCode) = extractErrorCode(errObj)
                val message = errObj?.optString("message", "").orEmpty()
                    .ifBlank { root.optString("message", "") }
                    .ifBlank { rawCode.ifBlank { "REALTIME_SESSION_FAILED" } }
                RealtimeServerEvent.SessionFailed(
                    code = code,
                    rawCode = rawCode,
                    message = message,
                )
            }

            else -> null
        }
    }

    private fun extractErrorCode(errObj: JSONObject?): Pair<Int, String> {
        if (errObj == null) return -1 to ""
        val raw = errObj.opt("code")?.toString()?.trim()?.takeIf { it.isNotEmpty() && it != "null" }.orEmpty()
        val numeric = raw.toIntOrNull() ?: -1
        return numeric to raw
    }

    fun formatErrorDetail(rawCode: String, message: String): String =
        if (rawCode.isNotBlank() && !message.contains(rawCode)) {
            "[$rawCode] $message"
        } else {
            message
        }

    internal fun nextEventId(): String = "evt_${UUID.randomUUID().toString().replace("-", "").take(16)}"

    fun openSession(
        baseClient: OkHttpClient,
        config: RealtimeSessionConfig,
        listener: DoubaoSaucWebSocketClient.SaucSessionListener,
    ): DoubaoRealtimeSession {
        val wsClient = baseClient.newBuilder()
            .callTimeout(0, TimeUnit.MILLISECONDS)
            .readTimeout(0, TimeUnit.MILLISECONDS)
            .pingInterval(20, TimeUnit.SECONDS)
            .build()
        return DoubaoRealtimeSession(wsClient, config, listener).also { it.start() }
    }
}

/**
 * Stateful streaming WebSocket session for Volcengine Doubao Realtime 2.0 / 2.5 JSON events.
 * Buffers early PCM bytes (bounded to [DoubaoRealtimeWebSocketClient.MAX_PRE_READY_BUFFER_BYTES])
 * until `session.created` arrives, emits 80ms (2560B) Base64 `input_audio_buffer.append` frames,
 * and flushes remaining audio followed by `session.close` on [finishAudio].
 */
class DoubaoRealtimeSession(
    private val wsClient: OkHttpClient,
    private val config: DoubaoRealtimeWebSocketClient.RealtimeSessionConfig,
    listener: DoubaoSaucWebSocketClient.SaucSessionListener,
) : CloudStreamingAsrSession {

    private val lock = Any()
    private val sendLock = Any()
    private val preReadyBuffer = ByteArrayOutputStream()
    private val pendingSendBuffer = ByteArrayOutputStream()
    private val itemStartMs = HashMap<String, Long>()
    private val itemEndMs = HashMap<String, Long>()
    private val completedItems = LinkedHashMap<String, String>()
    private val usedEndMs = HashSet<Long>()
    private val eventSeq = AtomicLong(0L)

    private var webSocket: WebSocket? = null
    private var wsOpen = false
    private var sessionReady = false
    private var finishRequested = false
    private var closeSent = false
    private var closed = false
    private var cancelled = false
    private var terminalErrorDelivered = false
    private var closedDelivered = false
    private var activePartialItemId: String = ""
    private var activePartialText: String = ""
    private var nextFallbackEndMs: Long = 1L

    private val isMeetingMode: Boolean = config.useServerVad || config.requestSpeakerInfo

    @Volatile
    override var speakerContextId: String? = config.speakerContextId?.trim()?.takeIf { it.isNotEmpty() }

    @Volatile
    private var activeListener: DoubaoSaucWebSocketClient.SaucSessionListener? = listener

    private fun nextId(): String = "evt_${eventSeq.incrementAndGet()}"

    internal fun start() {
        val request = DoubaoRealtimeWebSocketClient.buildHandshakeRequest(config)
        val ws = wsClient.newWebSocket(
            request,
            object : WebSocketListener() {
                override fun onOpen(webSocket: WebSocket, response: Response) {
                    val createPayload: String?
                    synchronized(lock) {
                        if (cancelled || closed) return
                        this@DoubaoRealtimeSession.webSocket = webSocket
                        wsOpen = true
                        createPayload = DoubaoRealtimeWebSocketClient
                            .buildSessionCreatePayload(config, eventId = nextId())
                            .toString()
                    }
                    if (createPayload != null) {
                        synchronized(sendLock) {
                            webSocket.send(createPayload)
                        }
                    }
                }

                override fun onMessage(webSocket: WebSocket, text: String) {
                    handleServerText(webSocket, text)
                }

                override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                    webSocket.close(code, reason)
                }

                override fun onClosed(webSocket: WebSocket, code: Int, reason: String) {
                    deliverClosedOnce()
                }

                override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
                    val code = response?.code ?: -1
                    val msg = if (response != null) {
                        "HTTP ${response.code}: ${response.message}"
                    } else {
                        t.message?.takeIf { it.isNotBlank() } ?: "REALTIME_WS_FAILURE"
                    }
                    deliverFatalError(code, msg, wsToClose = webSocket)
                }
            },
        )
        synchronized(lock) {
            if (cancelled) {
                ws.close(1000, "cancelled")
            } else {
                webSocket = ws
            }
        }
    }

    private fun handleServerText(ws: WebSocket, text: String) {
        val event = DoubaoRealtimeWebSocketClient.parseServerEvent(text) ?: return
        when (event) {
            is DoubaoRealtimeWebSocketClient.RealtimeServerEvent.SessionCreated -> {
                val framesToSend = mutableListOf<String>()
                var targetWs: WebSocket? = null
                synchronized(lock) {
                    if (cancelled || closed) return
                    if (!event.speakerContextId.isNullOrBlank()) {
                        speakerContextId = event.speakerContextId
                    }
                    sessionReady = true
                    if (preReadyBuffer.size() > 0) {
                        val buffered = preReadyBuffer.toByteArray()
                        preReadyBuffer.reset()
                        pendingSendBuffer.write(buffered)
                    }
                    drainAudioChunksLocked(framesToSend, flushTail = finishRequested)
                    if (finishRequested && !closeSent) {
                        framesToSend.add(DoubaoRealtimeWebSocketClient.buildSessionCloseEvent(nextId()).toString())
                        closeSent = true
                    }
                    targetWs = webSocket ?: ws
                }
                if (framesToSend.isNotEmpty() && targetWs != null) {
                    synchronized(sendLock) {
                        framesToSend.forEach { targetWs.send(it) }
                    }
                }
            }

            is DoubaoRealtimeWebSocketClient.RealtimeServerEvent.SpeechStarted -> {
                if (event.itemId.isNotEmpty()) {
                    synchronized(lock) {
                        itemStartMs[event.itemId] = event.audioStartMs
                    }
                }
            }

            is DoubaoRealtimeWebSocketClient.RealtimeServerEvent.SpeechStopped -> {
                if (event.itemId.isNotEmpty()) {
                    synchronized(lock) {
                        itemEndMs[event.itemId] = event.audioEndMs
                    }
                }
            }

            is DoubaoRealtimeWebSocketClient.RealtimeServerEvent.TranscriptionPartial -> {
                val cb: DoubaoSaucWebSocketClient.SaucSessionListener?
                val responseEvent: DoubaoSaucWebSocketClient.SaucServerEvent.Response?
                synchronized(lock) {
                    if (cancelled || closed) return
                    cb = activeListener
                    activePartialItemId = event.itemId
                    activePartialText = event.partialTranscript
                    responseEvent = if (!isMeetingMode) {
                        val combined = buildDictationCombinedLocked(trailingPartial = event.partialTranscript)
                        if (combined.isNotEmpty()) {
                            DoubaoSaucWebSocketClient.SaucServerEvent.Response(
                                text = combined,
                                utterances = emptyList(),
                                isFinalPacket = false,
                            )
                        } else {
                            null
                        }
                    } else {
                        DoubaoSaucWebSocketClient.SaucServerEvent.Response(
                            text = event.partialTranscript,
                            utterances = if (event.partialTranscript.isNotBlank()) {
                                listOf(
                                    DoubaoSaucWebSocketClient.SaucUtterance(
                                        text = event.partialTranscript,
                                        definite = false,
                                    ),
                                )
                            } else {
                                emptyList()
                            },
                            isFinalPacket = false,
                        )
                    }
                }
                if (cb != null && responseEvent != null) {
                    cb.onResponse(responseEvent)
                }
            }

            is DoubaoRealtimeWebSocketClient.RealtimeServerEvent.TranscriptionCompleted -> {
                val cb: DoubaoSaucWebSocketClient.SaucSessionListener?
                val responseEvent: DoubaoSaucWebSocketClient.SaucServerEvent.Response
                synchronized(lock) {
                    if (cancelled || closed) return
                    cb = activeListener
                    val itemKey = event.itemId.ifBlank { "__item_${completedItems.size}_${nextFallbackEndMs}" }
                    if (event.itemId == activePartialItemId || activePartialItemId.isEmpty() || event.itemId.isEmpty()) {
                        activePartialItemId = ""
                        activePartialText = ""
                    }
                    val startMs = if (event.itemId.isNotEmpty()) itemStartMs.remove(event.itemId) ?: 0L else 0L
                    val stoppedEndMs = if (event.itemId.isNotEmpty()) itemEndMs.remove(event.itemId) ?: 0L else 0L

                    if (!isMeetingMode) {
                        completedItems[itemKey] = event.transcript
                    }

                    val utterances = if (event.segments.isNotEmpty()) {
                        event.segments.mapNotNull { seg ->
                            val segText = seg.text
                            if (segText.isBlank()) {
                                null
                            } else {
                                val resolvedEnd = resolveUniqueEndMsLocked(seg.endMs, seg.startMs)
                                DoubaoSaucWebSocketClient.SaucUtterance(
                                    text = segText,
                                    definite = true,
                                    startMs = seg.startMs.coerceAtLeast(0L),
                                    endMs = resolvedEnd,
                                    speaker = seg.speaker,
                                )
                            }
                        }
                    } else if (event.transcript.isNotBlank()) {
                        val rawEnd = when {
                            stoppedEndMs > 0L -> stoppedEndMs
                            event.audioDurationMs > 0L -> startMs + event.audioDurationMs
                            else -> 0L
                        }
                        val resolvedEnd = resolveUniqueEndMsLocked(rawEnd, startMs)
                        listOf(
                            DoubaoSaucWebSocketClient.SaucUtterance(
                                text = event.transcript,
                                definite = true,
                                startMs = startMs.coerceAtLeast(0L),
                                endMs = resolvedEnd,
                                speaker = "",
                            ),
                        )
                    } else {
                        emptyList()
                    }

                    val text = if (!isMeetingMode) {
                        buildDictationCombinedLocked(trailingPartial = activePartialText)
                    } else {
                        event.transcript
                    }
                    responseEvent = DoubaoSaucWebSocketClient.SaucServerEvent.Response(
                        text = text,
                        utterances = utterances,
                        isFinalPacket = false,
                    )
                }
                cb?.onResponse(responseEvent)
            }

            is DoubaoRealtimeWebSocketClient.RealtimeServerEvent.TranscriptEditCompleted -> {
                if (event.text.isBlank()) return
                val cb = synchronized(lock) {
                    if (cancelled || closed) null else activeListener
                } ?: return
                cb.onResponse(
                    DoubaoSaucWebSocketClient.SaucServerEvent.Response(
                        text = event.text,
                        utterances = emptyList(),
                        isFinalPacket = false,
                    ),
                )
            }

            is DoubaoRealtimeWebSocketClient.RealtimeServerEvent.SessionClosed -> {
                val cb: DoubaoSaucWebSocketClient.SaucSessionListener?
                val finalResponse: DoubaoSaucWebSocketClient.SaucServerEvent.Response
                val wsToClose: WebSocket?
                val shouldDeliverClosed: Boolean
                synchronized(lock) {
                    if (cancelled) return
                    if (!event.speakerContextId.isNullOrBlank()) {
                        speakerContextId = event.speakerContextId
                    }
                    val finalText = if (!isMeetingMode) {
                        buildDictationCombinedLocked(trailingPartial = activePartialText)
                    } else {
                        activePartialText
                    }
                    val finalUtterances = if (isMeetingMode && activePartialText.isNotBlank()) {
                        val startMs = if (activePartialItemId.isNotEmpty()) {
                            itemStartMs.remove(activePartialItemId) ?: 0L
                        } else {
                            0L
                        }
                        val stoppedEndMs = if (activePartialItemId.isNotEmpty()) {
                            itemEndMs.remove(activePartialItemId) ?: 0L
                        } else {
                            0L
                        }
                        listOf(
                            DoubaoSaucWebSocketClient.SaucUtterance(
                                text = activePartialText,
                                definite = true,
                                startMs = startMs.coerceAtLeast(0L),
                                endMs = resolveUniqueEndMsLocked(stoppedEndMs, startMs),
                                speaker = "",
                            ),
                        )
                    } else {
                        emptyList()
                    }
                    activePartialItemId = ""
                    activePartialText = ""
                    itemStartMs.clear()
                    itemEndMs.clear()
                    finalResponse = DoubaoSaucWebSocketClient.SaucServerEvent.Response(
                        text = finalText,
                        utterances = finalUtterances,
                        isFinalPacket = true,
                    )
                    cb = activeListener
                    closed = true
                    wsToClose = webSocket
                    shouldDeliverClosed = !closedDelivered
                    closedDelivered = true
                }
                cb?.onResponse(finalResponse)
                runCatching { wsToClose?.close(1000, "normal") }
                if (shouldDeliverClosed) {
                    cb?.onClosed()
                }
            }

            is DoubaoRealtimeWebSocketClient.RealtimeServerEvent.SessionFailed -> {
                val detail = DoubaoRealtimeWebSocketClient.formatErrorDetail(event.rawCode, event.message)
                deliverFatalError(event.code, detail, wsToClose = ws)
            }

            is DoubaoRealtimeWebSocketClient.RealtimeServerEvent.Error -> {
                val ready = synchronized(lock) { sessionReady }
                val detail = DoubaoRealtimeWebSocketClient.formatErrorDetail(event.rawCode, event.message)
                if (!ready) {
                    deliverFatalError(event.code, detail, wsToClose = ws)
                } else {
                    runCatching {
                        android.util.Log.w("TypeNeo", "DoubaoRealtime non-fatal error (${event.code}): $detail")
                    }
                }
            }
        }
    }

    override fun sendPcm(pcmBytes: ByteArray, offset: Int, length: Int) {
        if (length <= 0) return
        val framesToSend = mutableListOf<String>()
        val ws: WebSocket?
        synchronized(lock) {
            if (cancelled || closed || finishRequested) return
            val safeOffset = offset.coerceIn(0, pcmBytes.size)
            val safeLen = length.coerceIn(0, pcmBytes.size - safeOffset)
            if (safeLen <= 0) return
            if (!sessionReady) {
                val room = DoubaoRealtimeWebSocketClient.MAX_PRE_READY_BUFFER_BYTES - preReadyBuffer.size()
                if (room > 0) {
                    preReadyBuffer.write(pcmBytes, safeOffset, safeLen.coerceAtMost(room))
                }
                return
            }
            pendingSendBuffer.write(pcmBytes, safeOffset, safeLen)
            drainAudioChunksLocked(framesToSend, flushTail = false)
            ws = webSocket
        }
        if (framesToSend.isNotEmpty() && ws != null) {
            synchronized(sendLock) {
                framesToSend.forEach { ws.send(it) }
            }
        }
    }

    override fun finishAudio() {
        val framesToSend = mutableListOf<String>()
        val ws: WebSocket?
        synchronized(lock) {
            if (cancelled || closed || closeSent) return
            finishRequested = true
            if (!sessionReady) return
            drainAudioChunksLocked(framesToSend, flushTail = true)
            framesToSend.add(DoubaoRealtimeWebSocketClient.buildSessionCloseEvent(nextId()).toString())
            closeSent = true
            ws = webSocket
        }
        if (framesToSend.isNotEmpty() && ws != null) {
            synchronized(sendLock) {
                framesToSend.forEach { ws.send(it) }
            }
        }
    }

    override fun cancel() {
        val ws: WebSocket?
        synchronized(lock) {
            if (cancelled) return
            cancelled = true
            closed = true
            activeListener = null
            preReadyBuffer.reset()
            pendingSendBuffer.reset()
            itemStartMs.clear()
            itemEndMs.clear()
            ws = webSocket
            webSocket = null
        }
        runCatching { ws?.close(1000, "cancelled") }
    }

    private fun drainAudioChunksLocked(out: MutableList<String>, flushTail: Boolean) {
        val all = pendingSendBuffer.toByteArray()
        pendingSendBuffer.reset()
        val chunkSize = DoubaoRealtimeWebSocketClient.AUDIO_CHUNK_BYTES
        var pos = 0
        while (all.size - pos >= chunkSize) {
            out.add(
                DoubaoRealtimeWebSocketClient.buildAudioAppendEvent(
                    pcmBytes = all,
                    offset = pos,
                    length = chunkSize,
                    eventId = nextId(),
                ).toString(),
            )
            pos += chunkSize
        }
        val remaining = all.size - pos
        if (remaining > 0) {
            if (flushTail) {
                out.add(
                    DoubaoRealtimeWebSocketClient.buildAudioAppendEvent(
                        pcmBytes = all,
                        offset = pos,
                        length = remaining,
                        eventId = nextId(),
                    ).toString(),
                )
            } else {
                pendingSendBuffer.write(all, pos, remaining)
            }
        }
    }

    private fun buildDictationCombinedLocked(trailingPartial: String): String {
        val sb = StringBuilder()
        for (value in completedItems.values) {
            sb.append(value)
        }
        sb.append(trailingPartial)
        return sb.toString()
    }

    private fun resolveUniqueEndMsLocked(rawEndMs: Long, startMs: Long): Long {
        val candidate = when {
            rawEndMs > 0L -> rawEndMs
            startMs > 0L -> startMs + 1L
            else -> nextFallbackEndMs
        }
        val resolved = if (candidate in usedEndMs) {
            maxOf(nextFallbackEndMs, candidate + 1L)
        } else {
            candidate
        }
        if (resolved >= nextFallbackEndMs) {
            nextFallbackEndMs = resolved + 1L
        }
        usedEndMs.add(resolved)
        return resolved
    }

    private fun deliverFatalError(code: Int, message: String, wsToClose: WebSocket?) {
        val cb: DoubaoSaucWebSocketClient.SaucSessionListener?
        synchronized(lock) {
            if (cancelled || closed || terminalErrorDelivered) return
            terminalErrorDelivered = true
            closed = true
            cb = activeListener
        }
        cb?.onError(code, message)
        runCatching { wsToClose?.close(1000, "error") }
    }

    private fun deliverClosedOnce() {
        val cb: DoubaoSaucWebSocketClient.SaucSessionListener?
        synchronized(lock) {
            if (cancelled || closedDelivered) return
            closedDelivered = true
            closed = true
            cb = activeListener
        }
        cb?.onClosed()
    }
}
