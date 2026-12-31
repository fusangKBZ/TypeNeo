package com.typeneo.ai

import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okio.ByteString
import okio.ByteString.Companion.toByteString
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.UUID
import java.util.concurrent.TimeUnit
import java.util.zip.GZIPInputStream
import java.util.zip.GZIPOutputStream

/**
 * Shared interface for stateful cloud streaming ASR WebSocket sessions
 * (Doubao Realtime 2.x JSON events and legacy Doubao SAUC v3 binary frames).
 */
interface CloudStreamingAsrSession {
    fun sendPcm(pcmBytes: ByteArray, offset: Int = 0, length: Int = pcmBytes.size - offset)
    fun finishAudio()
    fun cancel()
    val speakerContextId: String?
        get() = null
}

/**
 * Volcengine Doubao Large-Model Streaming ASR (SAUC v3) WebSocket binary protocol client.
 */
object DoubaoSaucWebSocketClient {

    const val DEFAULT_SAUC_WS_URL = "wss://openspeech.bytedance.com/api/v3/sauc/bigmodel_async"
    const val DEFAULT_SAUC_RESOURCE_ID = "volc.seedasr.sauc.duration"
    const val AUDIO_FRAME_BYTES = 6400 // 200ms @ 16kHz mono PCM16
    const val MAX_PRE_OPEN_BUFFER_BYTES = 128 * 1024 // 128 KB (~4s @ 16kHz mono PCM16)

    private const val MSG_TYPE_FULL_SERVER_RESPONSE = 0x9
    private const val MSG_TYPE_SERVER_ERROR_RESPONSE = 0xF
    private const val SERIALIZATION_JSON = 0x1
    private const val COMPRESSION_GZIP = 0x1
    private const val FLAG_HAS_SEQUENCE = 0x1
    private const val FLAG_LAST_PACKET = 0x2

    data class SaucUtterance(
        val text: String,
        val definite: Boolean,
        val startMs: Long = 0L,
        val endMs: Long = 0L,
        val speaker: String = "",
    )

    sealed interface SaucServerEvent {
        data class Response(
            val text: String,
            val utterances: List<SaucUtterance>,
            val isFinalPacket: Boolean,
            val sequence: Int? = null,
        ) : SaucServerEvent

        data class Error(
            val code: Int,
            val message: String,
        ) : SaucServerEvent
    }

    data class SaucSessionConfig(
        val wsUrl: String,
        val apiKey: String,
        val resourceId: String,
        val requestSpeakerInfo: Boolean,
        val hotwords: List<String> = emptyList(),
        val uid: String = "typeneo",
    )

    interface SaucSessionListener {
        fun onResponse(event: SaucServerEvent.Response)
        fun onError(code: Int, message: String)
        fun onClosed()
    }

    fun resolveSaucWsUrl(baseUrl: String): String {
        val trimmed = baseUrl.trim()
        if (trimmed.isEmpty()) return DEFAULT_SAUC_WS_URL
        if (trimmed.startsWith("wss://", ignoreCase = true) ||
            trimmed.startsWith("ws://", ignoreCase = true)
        ) {
            return trimmed
        }
        if (trimmed.contains("/sauc/", ignoreCase = true)) {
            if (trimmed.startsWith("https://", ignoreCase = true)) {
                return "wss://${trimmed.substring("https://".length)}"
            }
            if (trimmed.startsWith("http://", ignoreCase = true)) {
                return "ws://${trimmed.substring("http://".length)}"
            }
        }
        return DEFAULT_SAUC_WS_URL
    }

    fun buildHandshakeRequest(
        config: SaucSessionConfig,
        requestId: String = UUID.randomUUID().toString(),
        connectId: String = UUID.randomUUID().toString(),
    ): Request {
        val builder = Request.Builder()
            .url(resolveSaucWsUrl(config.wsUrl))
            .addHeader("X-Api-Resource-Id", config.resourceId.ifBlank { DEFAULT_SAUC_RESOURCE_ID })
            .addHeader("X-Api-Request-Id", requestId)
            .addHeader("X-Api-Connect-Id", connectId)
        val colonIdx = config.apiKey.indexOf(':')
        if (colonIdx > 0 && colonIdx < config.apiKey.lastIndex) {
            val appKey = config.apiKey.substring(0, colonIdx).trim()
            val accessKey = config.apiKey.substring(colonIdx + 1).trim()
            if (appKey.isNotEmpty() && accessKey.isNotEmpty()) {
                builder.addHeader("X-Api-App-Key", appKey)
                builder.addHeader("X-Api-Access-Key", accessKey)
            } else {
                builder.addHeader("X-Api-Key", config.apiKey.trim())
            }
        } else {
            builder.addHeader("X-Api-Key", config.apiKey.trim())
        }
        return builder.build()
    }

    fun buildFullClientRequestPayload(config: SaucSessionConfig): JSONObject {
        val requestObj = JSONObject()
            .put("model_name", "bigmodel")
            .put("enable_itn", true)
            .put("enable_punc", true)
            .put("enable_ddc", true)
            .put("show_utterances", true)
            .put("enable_speaker_info", config.requestSpeakerInfo)
            .put("result_type", "full")

        // Per Volcengine SAUC v3 bigmodel_async spec, speaker diarization requires
        // enable_nonstream=true and ssd_version="200".
        if (config.requestSpeakerInfo) {
            requestObj.put("enable_nonstream", true)
            requestObj.put("ssd_version", "200")
        }

        val filteredHotwords = config.hotwords
            .map { it.trim() }
            .filter { it.isNotEmpty() }
            .distinct()
        if (filteredHotwords.isNotEmpty()) {
            val hotwordsArray = JSONArray()
            filteredHotwords.forEach { word ->
                hotwordsArray.put(JSONObject().put("word", word))
            }
            val contextJson = JSONObject().put("hotwords", hotwordsArray).toString()
            requestObj.put("corpus", JSONObject().put("context", contextJson))
        }

        return JSONObject()
            .put("user", JSONObject().put("uid", config.uid.ifBlank { "typeneo" }))
            .put(
                "audio",
                JSONObject()
                    .put("format", "pcm")
                    .put("codec", "raw")
                    .put("rate", 16000)
                    .put("bits", 16)
                    .put("channel", 1),
            )
            .put("request", requestObj)
    }

    fun buildFullClientRequestFrame(payload: JSONObject, sequence: Int = 1): ByteArray {
        val raw = payload.toString().toByteArray(Charsets.UTF_8)
        val compressed = gzipBytes(raw, 0, raw.size)
        val out = ByteBuffer.allocate(12 + compressed.size).order(ByteOrder.BIG_ENDIAN)
        out.put(0x11.toByte())
        out.put(0x11.toByte())
        out.put(0x11.toByte())
        out.put(0x00.toByte())
        out.putInt(sequence)
        out.putInt(compressed.size)
        out.put(compressed)
        return out.array()
    }

    fun buildAudioChunkFrame(
        pcmBytes: ByteArray,
        offset: Int,
        length: Int,
        sequence: Int,
        isLast: Boolean,
    ): ByteArray {
        val safeOffset = offset.coerceIn(0, pcmBytes.size)
        val safeLen = length.coerceIn(0, pcmBytes.size - safeOffset)
        val compressed = gzipBytes(pcmBytes, safeOffset, safeLen)
        val wireSeq = if (isLast) -kotlin.math.abs(sequence) else sequence
        val out = ByteBuffer.allocate(12 + compressed.size).order(ByteOrder.BIG_ENDIAN)
        out.put(0x11.toByte())
        out.put((if (isLast) 0x23 else 0x21).toByte())
        out.put(0x01.toByte())
        out.put(0x00.toByte())
        out.putInt(wireSeq)
        out.putInt(compressed.size)
        out.put(compressed)
        return out.array()
    }

    fun parseServerFrame(frameBytes: ByteArray): SaucServerEvent? {
        if (frameBytes.size < 4) return null
        val headerSizeBytes = (frameBytes[0].toInt() and 0x0F) * 4
        if (headerSizeBytes < 4 || frameBytes.size < headerSizeBytes) return null

        val msgType = (frameBytes[1].toInt() ushr 4) and 0x0F
        val flags = frameBytes[1].toInt() and 0x0F
        val serialization = (frameBytes[2].toInt() ushr 4) and 0x0F
        val compression = frameBytes[2].toInt() and 0x0F
        val buffer = ByteBuffer.wrap(frameBytes).order(ByteOrder.BIG_ENDIAN)
        var offset = headerSizeBytes

        return when (msgType) {
            MSG_TYPE_SERVER_ERROR_RESPONSE -> {
                if (frameBytes.size < offset + 8) return null
                val code = buffer.getInt(offset)
                val payloadSize = buffer.getInt(offset + 4)
                offset += 8
                val message = if (payloadSize > 0 && offset + payloadSize <= frameBytes.size) {
                    val raw = frameBytes.copyOfRange(offset, offset + payloadSize)
                    val decoded = if (compression == COMPRESSION_GZIP) {
                        runCatching { gunzipBytes(raw) }.getOrDefault(raw)
                    } else {
                        raw
                    }
                    extractErrorMessage(decoded)
                } else {
                    "SAUC_ERROR_$code"
                }
                SaucServerEvent.Error(code = code, message = message)
            }

            MSG_TYPE_FULL_SERVER_RESPONSE -> {
                var sequence: Int? = null
                var isFinal = (flags and FLAG_LAST_PACKET) != 0
                if ((flags and FLAG_HAS_SEQUENCE) != 0) {
                    if (frameBytes.size < offset + 4) return null
                    val seq = buffer.getInt(offset)
                    sequence = seq
                    if (seq < 0) isFinal = true
                    offset += 4
                }
                if (frameBytes.size < offset + 4) return null
                val payloadSize = buffer.getInt(offset)
                offset += 4
                if (payloadSize < 0 || offset + payloadSize > frameBytes.size) return null
                val rawPayload = frameBytes.copyOfRange(offset, offset + payloadSize)
                if (rawPayload.isEmpty()) {
                    return SaucServerEvent.Response(
                        text = "",
                        utterances = emptyList(),
                        isFinalPacket = isFinal,
                        sequence = sequence,
                    )
                }
                val decoded = if (compression == COMPRESSION_GZIP) {
                    runCatching { gunzipBytes(rawPayload) }.getOrNull() ?: return null
                } else {
                    rawPayload
                }
                if (serialization != SERIALIZATION_JSON) {
                    return SaucServerEvent.Response(
                        text = "",
                        utterances = emptyList(),
                        isFinalPacket = isFinal,
                        sequence = sequence,
                    )
                }
                val jsonText = decoded.toString(Charsets.UTF_8)
                val root = runCatching { JSONObject(jsonText) }.getOrNull() ?: return null
                val resultObj = root.optJSONObject("result")
                    ?: root.optJSONObject("payload_msg")?.optJSONObject("result")
                if (resultObj == null) {
                    return SaucServerEvent.Response(
                        text = "",
                        utterances = emptyList(),
                        isFinalPacket = isFinal,
                        sequence = sequence,
                    )
                }

                val utterances = mutableListOf<SaucUtterance>()
                val uttArr = resultObj.optJSONArray("utterances")
                if (uttArr != null) {
                    for (i in 0 until uttArr.length()) {
                        val item = uttArr.optJSONObject(i) ?: continue
                        val uText = item.optString("text", "")
                        val definite = item.optBoolean("definite", false)
                        val startMs = item.optLong("start_time", 0L)
                        val endMs = item.optLong("end_time", 0L)
                        val speaker = extractSpeakerLabel(item)
                        utterances.add(
                            SaucUtterance(
                                text = uText,
                                definite = definite,
                                startMs = startMs,
                                endMs = endMs,
                                speaker = speaker,
                            ),
                        )
                    }
                }
                val fullText = resultObj.optString("text", "")
                    .ifBlank { utterances.joinToString("") { it.text } }

                SaucServerEvent.Response(
                    text = fullText,
                    utterances = utterances,
                    isFinalPacket = isFinal,
                    sequence = sequence,
                )
            }

            else -> null
        }
    }

    private fun extractSpeakerLabel(item: JSONObject): String {
        val direct = item.opt("speaker")?.toString()?.trim().orEmpty()
        if (direct.isNotEmpty() && direct != "null") return direct
        val fromAdditions = item.optJSONObject("additions")?.opt("speaker")?.toString()?.trim().orEmpty()
        if (fromAdditions.isNotEmpty() && fromAdditions != "null") return fromAdditions
        val speakerId = item.opt("speaker_id")?.toString()?.trim().orEmpty()
        if (speakerId.isNotEmpty() && speakerId != "null") return speakerId
        return ""
    }

    private fun extractErrorMessage(bytes: ByteArray): String {
        val text = bytes.toString(Charsets.UTF_8).trim()
        if (text.isEmpty()) return "SAUC_SERVER_ERROR"
        val json = runCatching { JSONObject(text) }.getOrNull() ?: return text
        return json.optString("message")
            .ifBlank { json.optString("error") }
            .ifBlank { json.optString("payload_msg") }
            .ifBlank { text }
    }

    private fun gzipBytes(data: ByteArray, offset: Int, length: Int): ByteArray {
        val bos = ByteArrayOutputStream()
        GZIPOutputStream(bos).use { gzip ->
            if (length > 0) {
                gzip.write(data, offset, length)
            }
        }
        return bos.toByteArray()
    }

    private fun gunzipBytes(compressed: ByteArray): ByteArray {
        GZIPInputStream(ByteArrayInputStream(compressed)).use { gzip ->
            return gzip.readBytes()
        }
    }

    fun openSession(
        baseClient: OkHttpClient,
        config: SaucSessionConfig,
        listener: SaucSessionListener,
    ): DoubaoSaucSession {
        val wsClient = baseClient.newBuilder()
            .callTimeout(0, TimeUnit.MILLISECONDS)
            .readTimeout(0, TimeUnit.MILLISECONDS)
            .pingInterval(20, TimeUnit.SECONDS)
            .build()
        return DoubaoSaucSession(wsClient, config, listener).also { it.start() }
    }
}

/**
 * Stateful streaming WebSocket session for Volcengine Doubao SAUC v3.
 * Buffers early PCM bytes (bounded to [DoubaoSaucWebSocketClient.MAX_PRE_OPEN_BUFFER_BYTES])
 * until handshake completes, emits 200ms (6400B) audio chunks, and flushes remaining audio
 * with a negative-sequence final frame on [finishAudio].
 */
class DoubaoSaucSession(
    private val wsClient: OkHttpClient,
    private val config: DoubaoSaucWebSocketClient.SaucSessionConfig,
    listener: DoubaoSaucWebSocketClient.SaucSessionListener,
) : CloudStreamingAsrSession {
    private val lock = Any()
    private val sendLock = Any()
    private val pendingPcm = ByteArrayOutputStream()
    private var webSocket: WebSocket? = null
    private var nextSequence = 2
    private var wsOpened = false
    private var finishRequested = false
    private var lastFrameSent = false
    private var closed = false
    private var cancelled = false

    @Volatile
    private var activeListener: DoubaoSaucWebSocketClient.SaucSessionListener? = listener

    internal fun start() {
        val request = DoubaoSaucWebSocketClient.buildHandshakeRequest(config)
        val ws = wsClient.newWebSocket(
            request,
            object : WebSocketListener() {
                override fun onOpen(webSocket: WebSocket, response: Response) {
                    synchronized(sendLock) {
                        val framesToSend = mutableListOf<ByteArray>()
                        synchronized(lock) {
                            if (cancelled || closed) return
                            this@DoubaoSaucSession.webSocket = webSocket
                            wsOpened = true
                            val payload = DoubaoSaucWebSocketClient.buildFullClientRequestPayload(config)
                            framesToSend.add(DoubaoSaucWebSocketClient.buildFullClientRequestFrame(payload, sequence = 1))
                            drainFramesLocked(framesToSend, flushFinal = finishRequested)
                        }
                        framesToSend.forEach { webSocket.send(it.toByteString()) }
                    }
                }

                override fun onMessage(webSocket: WebSocket, bytes: ByteString) {
                    val cb = synchronized(lock) {
                        if (cancelled) null else activeListener
                    } ?: return
                    val event = DoubaoSaucWebSocketClient.parseServerFrame(bytes.toByteArray()) ?: return
                    when (event) {
                        is DoubaoSaucWebSocketClient.SaucServerEvent.Response -> cb.onResponse(event)
                        is DoubaoSaucWebSocketClient.SaucServerEvent.Error -> cb.onError(event.code, event.message)
                    }
                }

                override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                    webSocket.close(code, reason)
                }

                override fun onClosed(webSocket: WebSocket, code: Int, reason: String) {
                    val cb = synchronized(lock) {
                        if (cancelled) {
                            null
                        } else {
                            closed = true
                            activeListener
                        }
                    } ?: return
                    cb.onClosed()
                }

                override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
                    val cb = synchronized(lock) {
                        if (cancelled || closed) {
                            null
                        } else {
                            closed = true
                            activeListener
                        }
                    } ?: return
                    val code = response?.code ?: -1
                    val msg = t.message?.takeIf { it.isNotBlank() }
                        ?: response?.message?.takeIf { it.isNotBlank() }
                        ?: "SAUC_WS_FAILURE"
                    cb.onError(code, msg)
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

    override fun sendPcm(pcmBytes: ByteArray, offset: Int, length: Int) {
        if (length <= 0) return
        synchronized(sendLock) {
            val framesToSend = mutableListOf<ByteArray>()
            val ws: WebSocket?
            synchronized(lock) {
                if (cancelled || closed || finishRequested) return
                val safeOffset = offset.coerceIn(0, pcmBytes.size)
                val safeLen = length.coerceIn(0, pcmBytes.size - safeOffset)
                if (safeLen <= 0) return
                if (!wsOpened) {
                    val room = DoubaoSaucWebSocketClient.MAX_PRE_OPEN_BUFFER_BYTES - pendingPcm.size()
                    if (room > 0) {
                        pendingPcm.write(pcmBytes, safeOffset, safeLen.coerceAtMost(room))
                    }
                    return
                }
                pendingPcm.write(pcmBytes, safeOffset, safeLen)
                drainFramesLocked(framesToSend, flushFinal = false)
                ws = webSocket
            }
            if (ws != null) {
                framesToSend.forEach { ws.send(it.toByteString()) }
            }
        }
    }

    override fun finishAudio() {
        synchronized(sendLock) {
            val framesToSend = mutableListOf<ByteArray>()
            val ws: WebSocket?
            synchronized(lock) {
                if (cancelled || closed || lastFrameSent) return
                finishRequested = true
                if (!wsOpened) return
                drainFramesLocked(framesToSend, flushFinal = true)
                ws = webSocket
            }
            if (ws != null) {
                framesToSend.forEach { ws.send(it.toByteString()) }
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
            pendingPcm.reset()
            ws = webSocket
            webSocket = null
        }
        runCatching { ws?.close(1000, "cancelled") }
    }

    private fun drainFramesLocked(out: MutableList<ByteArray>, flushFinal: Boolean) {
        if (lastFrameSent) return
        val all = pendingPcm.toByteArray()
        pendingPcm.reset()
        val frameSize = DoubaoSaucWebSocketClient.AUDIO_FRAME_BYTES
        var pos = 0

        if (!flushFinal) {
            while (all.size - pos >= frameSize) {
                out.add(
                    DoubaoSaucWebSocketClient.buildAudioChunkFrame(
                        pcmBytes = all,
                        offset = pos,
                        length = frameSize,
                        sequence = nextSequence++,
                        isLast = false,
                    ),
                )
                pos += frameSize
            }
            if (pos < all.size) {
                pendingPcm.write(all, pos, all.size - pos)
            }
            return
        }

        // Send all complete non-final chunks first, leaving the tail (or empty chunk) for isLast=true.
        while (all.size - pos > frameSize) {
            out.add(
                DoubaoSaucWebSocketClient.buildAudioChunkFrame(
                    pcmBytes = all,
                    offset = pos,
                    length = frameSize,
                    sequence = nextSequence++,
                    isLast = false,
                ),
            )
            pos += frameSize
        }
        val remaining = all.size - pos
        out.add(
            DoubaoSaucWebSocketClient.buildAudioChunkFrame(
                pcmBytes = all,
                offset = pos,
                length = remaining,
                sequence = nextSequence++,
                isLast = true,
            ),
        )
        lastFrameSent = true
    }
}
