package com.typeneo.ai

import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okio.ByteString.Companion.toByteString
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.net.URI
import java.nio.charset.StandardCharsets
import java.time.Instant
import java.time.ZoneOffset
import java.time.format.DateTimeFormatter
import java.util.Base64
import java.util.Locale
import java.util.TreeMap
import java.util.UUID
import java.util.concurrent.TimeUnit
import javax.crypto.Mac
import javax.crypto.spec.SecretKeySpec

/**
 * Official iFlytek real-time speech transcription large-model (`rtasr_llm`) WebSocket client.
 *
 * Endpoint: `wss://office-api-ast-dx.iflyaisol.com/ast/communicate/v1`
 * Auth: 3-part credentials (`appId:accessKeyId:accessKeySecret`, also tolerating `|` or newline),
 * signed via query-string HMAC-SHA1 with RFC3986 percent encoding over ASCII-sorted parameters.
 */
object XfyunRtasrWebSocketClient {

    const val DEFAULT_RTASR_WS_URL = "wss://office-api-ast-dx.iflyaisol.com/ast/communicate/v1"
    const val DEFAULT_MODEL_ID = "rtasr-llm-autodialect"
    const val MODEL_AUTODIALECT = "rtasr-llm-autodialect"
    const val MODEL_AUTOMINOR = "rtasr-llm-autominor"
    const val AUDIO_CHUNK_BYTES = 1280 // 40ms @ 16kHz mono PCM16
    const val MAX_PRE_READY_BUFFER_BYTES = 128 * 1024 // 128 KB (~4s @ 16kHz mono PCM16)

    private val UTC_OFFSET_FORMATTER: DateTimeFormatter =
        DateTimeFormatter.ofPattern("yyyy-MM-dd'T'HH:mm:ssZ", Locale.ROOT)
            .withZone(ZoneOffset.ofHours(8))

    data class RtasrCredentials(
        val appId: String,
        val accessKeyId: String,
        val accessKeySecret: String,
    )

    data class RtasrSessionConfig(
        val wsUrl: String = DEFAULT_RTASR_WS_URL,
        val apiKey: String,
        val modelId: String = DEFAULT_MODEL_ID,
        val requestSpeakerInfo: Boolean = false,
        val sampleRate: Int = 16000,
    )

    sealed interface RtasrServerEvent {
        data class Started(
            val sessionId: String,
        ) : RtasrServerEvent

        data class AsrResult(
            val text: String,
            val isFinalUtterance: Boolean,
            val isFinalPacket: Boolean,
            val startMs: Long,
            val endMs: Long,
            val speaker: String,
            val updatedActiveSpeaker: String,
        ) : RtasrServerEvent

        data class Error(
            val code: Int,
            val rawCode: String,
            val message: String,
        ) : RtasrServerEvent
    }

    /**
     * Normalizes HTTP(S)/WS(S) endpoints for iFlytek `rtasr_llm`.
     */
    fun resolveRtasrWsUrl(baseUrl: String): String {
        val trimmed = baseUrl.trim()
        if (trimmed.isEmpty()) return DEFAULT_RTASR_WS_URL

        return when {
            trimmed.startsWith("wss://", ignoreCase = true) ||
                trimmed.startsWith("ws://", ignoreCase = true) -> trimmed
            trimmed.startsWith("https://", ignoreCase = true) ->
                "wss://${trimmed.substring("https://".length)}"
            trimmed.startsWith("http://", ignoreCase = true) ->
                "ws://${trimmed.substring("http://".length)}"
            else -> {
                val hasScheme = runCatching { URI(trimmed).scheme != null }.getOrDefault(false)
                if (hasScheme) trimmed else DEFAULT_RTASR_WS_URL
            }
        }
    }

    /**
     * Parses 3-part iFlytek credentials (`appId:accessKeyId:accessKeySecret`),
     * also tolerating `|` or newline separators.
     */
    fun parseCredentials(rawApiKey: String): RtasrCredentials? {
        val trimmed = rawApiKey.trim()
        if (trimmed.isEmpty()) return null

        val parts = when {
            trimmed.contains('\n') || trimmed.contains('\r') ->
                trimmed.split(Regex("\\r?\\n|\\r")).map { it.trim() }.filter { it.isNotEmpty() }
            trimmed.contains('|') ->
                trimmed.split('|').map { it.trim() }
            trimmed.contains(':') ->
                trimmed.split(':').map { it.trim() }
            else -> return null
        }

        if (parts.size != 3) return null
        val appId = parts[0]
        val accessKeyId = parts[1]
        val accessKeySecret = parts[2]
        if (appId.isEmpty() || accessKeyId.isEmpty() || accessKeySecret.isEmpty()) return null
        return RtasrCredentials(
            appId = appId,
            accessKeyId = accessKeyId,
            accessKeySecret = accessKeySecret,
        )
    }

    fun resolveLang(modelId: String): String =
        if (modelId.contains("autominor", ignoreCase = true)) {
            "autominor"
        } else {
            "autodialect"
        }

    fun formatUtcTimestamp(instant: Instant = Instant.now()): String =
        UTC_OFFSET_FORMATTER.format(instant)

    fun generateUuid32(): String =
        UUID.randomUUID().toString().replace("-", "")

    /**
     * Strict RFC3986 percent-encoding (uppercase hex; space -> `%20`, `+` -> `%2B`, `:` -> `%3A`).
     * Unreserved characters: `A-Z a-z 0-9 - . _ ~`.
     */
    fun rfc3986Encode(value: String): String {
        val bytes = value.toByteArray(StandardCharsets.UTF_8)
        val out = StringBuilder(bytes.size * 2)
        val hex = "0123456789ABCDEF"
        for (b in bytes) {
            val c = b.toInt() and 0xFF
            val isUnreserved = (c in 'A'.code..'Z'.code) ||
                (c in 'a'.code..'z'.code) ||
                (c in '0'.code..'9'.code) ||
                c == '-'.code ||
                c == '.'.code ||
                c == '_'.code ||
                c == '~'.code
            if (isUnreserved) {
                out.append(c.toChar())
            } else {
                out.append('%')
                out.append(hex[c ushr 4])
                out.append(hex[c and 0x0F])
            }
        }
        return out.toString()
    }

    fun buildQueryParams(
        config: RtasrSessionConfig,
        credentials: RtasrCredentials,
        utc: String = formatUtcTimestamp(),
        uuid: String = generateUuid32(),
    ): TreeMap<String, String> {
        val params = TreeMap<String, String>()
        params["appId"] = credentials.appId
        params["accessKeyId"] = credentials.accessKeyId
        params["utc"] = utc
        params["uuid"] = uuid
        params["audio_encode"] = "pcm_s16le"
        params["samplerate"] = config.sampleRate.toString()
        params["lang"] = resolveLang(config.modelId)
        params["role_type"] = if (config.requestSpeakerInfo) "2" else "0"
        return params
    }

    fun buildSignatureBaseString(params: Map<String, String>): String {
        val sorted = if (params is TreeMap<String, String>) params else TreeMap(params)
        return sorted.entries.joinToString("&") { (key, value) ->
            "${rfc3986Encode(key)}=${rfc3986Encode(value)}"
        }
    }

    fun computeHmacSha1Base64(baseString: String, accessKeySecret: String): String {
        val mac = Mac.getInstance("HmacSHA1")
        mac.init(SecretKeySpec(accessKeySecret.toByteArray(StandardCharsets.UTF_8), "HmacSHA1"))
        val digest = mac.doFinal(baseString.toByteArray(StandardCharsets.UTF_8))
        return Base64.getEncoder().encodeToString(digest)
    }

    fun buildSignedWsUrl(
        config: RtasrSessionConfig,
        credentials: RtasrCredentials,
        utc: String = formatUtcTimestamp(),
        uuid: String = generateUuid32(),
    ): String {
        val baseUrl = resolveRtasrWsUrl(config.wsUrl)
        val params = buildQueryParams(config, credentials, utc, uuid)
        val baseString = buildSignatureBaseString(params)
        val signature = computeHmacSha1Base64(baseString, credentials.accessKeySecret)
        val separator = if (baseUrl.contains('?')) "&" else "?"
        return "$baseUrl$separator$baseString&signature=${rfc3986Encode(signature)}"
    }

    fun buildHandshakeRequest(
        config: RtasrSessionConfig,
        credentials: RtasrCredentials,
        utc: String = formatUtcTimestamp(),
        uuid: String = generateUuid32(),
    ): Request =
        Request.Builder()
            .url(buildSignedWsUrl(config, credentials, utc, uuid))
            .build()

    fun buildEndFrame(sessionId: String?): String {
        val json = JSONObject().put("end", true)
        val trimmedId = sessionId?.trim().orEmpty()
        if (trimmedId.isNotEmpty()) {
            json.put("sessionId", trimmedId)
        }
        return json.toString()
    }

    /**
     * Parses a single JSON text frame from iFlytek `rtasr_llm`.
     *
     * @param activeSpeaker current session speaker role id carried forward for `rl == "0"` continuation.
     */
    fun parseServerMessage(text: String, activeSpeaker: String = ""): RtasrServerEvent? {
        val root = runCatching { JSONObject(text) }.getOrNull() ?: return null
        val msgType = root.optString("msg_type", "").trim()
        val resType = root.optString("res_type", "").trim()
        val dataObj = root.optJSONObject("data")

        val codeStr = extractRawCode(root) ?: dataObj?.let(::extractRawCode)
        val parsedCode = codeStr?.toIntOrNull()
        val numericCode = parsedCode ?: -1
        val hasNonZeroCode = !codeStr.isNullOrEmpty() && codeStr != "0" && parsedCode != 0
        val actionStr = dataObj?.optString("action", "")?.trim().orEmpty()
            .ifEmpty { root.optString("action", "").trim() }

        if (resType.equals("frc", ignoreCase = true) ||
            hasNonZeroCode ||
            actionStr.equals("error", ignoreCase = true)
        ) {
            val message = extractErrorMessage(root, dataObj, codeStr.orEmpty())
            return RtasrServerEvent.Error(
                code = if (hasNonZeroCode) numericCode else if (numericCode >= 0) numericCode else -1,
                rawCode = codeStr.orEmpty(),
                message = message,
            )
        }

        if (msgType.equals("action", ignoreCase = true) || root.has("action")) {
            val action = dataObj?.optString("action", "")?.trim().orEmpty()
                .ifEmpty { root.optString("action", "").trim() }
            if (action.equals("started", ignoreCase = true)) {
                val sessionId = dataObj?.optString("sessionId", "")?.trim().orEmpty()
                    .ifEmpty { root.optString("sessionId", "").trim() }
                return RtasrServerEvent.Started(sessionId = sessionId)
            }
            return null
        }

        if (msgType.equals("result", ignoreCase = true) && resType.equals("asr", ignoreCase = true)) {
            if (dataObj == null) return null
            val isFinalPacket = dataObj.optBoolean("ls", false)
            val stObj = dataObj.optJSONObject("cn")?.optJSONObject("st")
            if (stObj == null) {
                return RtasrServerEvent.AsrResult(
                    text = "",
                    isFinalUtterance = isFinalPacket,
                    isFinalPacket = isFinalPacket,
                    startMs = 0L,
                    endMs = 0L,
                    speaker = activeSpeaker,
                    updatedActiveSpeaker = activeSpeaker,
                )
            }

            val stType = stObj.optString("type", "").trim()
            val isFinalUtterance = stType == "0" || isFinalPacket
            val startMs = parseFlexibleLong(stObj, "bg")
            val endMs = parseFlexibleLong(stObj, "ed")

            var currentSpeaker = activeSpeaker
            val textBuilder = StringBuilder()
            val rtArr = stObj.optJSONArray("rt")
            if (rtArr != null) {
                for (i in 0 until rtArr.length()) {
                    val wsArr = rtArr.optJSONObject(i)?.optJSONArray("ws") ?: continue
                    for (j in 0 until wsArr.length()) {
                        val cwArr = wsArr.optJSONObject(j)?.optJSONArray("cw") ?: continue
                        for (k in 0 until cwArr.length()) {
                            val cw = cwArr.optJSONObject(k) ?: continue
                            val wp = cw.optString("wp", "").trim()
                            if (wp == "g") continue

                            val rl = cw.optString("rl", "").trim()
                            if (rl.isNotEmpty() && rl != "0" && rl != "null") {
                                currentSpeaker = rl
                            }

                            val w = cw.optString("w", "")
                            if (w.isNotEmpty()) {
                                textBuilder.append(w)
                            }
                        }
                    }
                }
            }

            return RtasrServerEvent.AsrResult(
                text = textBuilder.toString(),
                isFinalUtterance = isFinalUtterance,
                isFinalPacket = isFinalPacket,
                startMs = startMs.coerceAtLeast(0L),
                endMs = endMs.coerceAtLeast(0L),
                speaker = currentSpeaker,
                updatedActiveSpeaker = currentSpeaker,
            )
        }

        return null
    }

    private fun extractRawCode(obj: JSONObject): String? {
        if (!obj.has("code") || obj.isNull("code")) return null
        val raw = obj.opt("code")?.toString()?.trim().orEmpty()
        return raw.takeIf { it.isNotEmpty() && it != "null" }
    }

    private fun extractErrorMessage(root: JSONObject, dataObj: JSONObject?, rawCode: String): String {
        val fromRoot = root.optString("desc", "")
            .ifBlank { root.optString("message", "") }
            .ifBlank { root.optString("error", "") }
        if (fromRoot.isNotBlank()) return fromRoot

        val fromData = dataObj?.optString("desc", "").orEmpty()
            .ifBlank { dataObj?.optString("message", "").orEmpty() }
            .ifBlank { dataObj?.optString("error", "").orEmpty() }
        if (fromData.isNotBlank()) return fromData

        return if (rawCode.isNotBlank()) "XFYUN_RTASR_ERROR_$rawCode" else "XFYUN_RTASR_ERROR"
    }

    private fun parseFlexibleLong(obj: JSONObject, key: String): Long {
        if (!obj.has(key) || obj.isNull(key)) return 0L
        return when (val raw = obj.opt(key)) {
            is Number -> raw.toLong()
            is String -> raw.trim().toLongOrNull() ?: 0L
            else -> 0L
        }
    }

    fun openSession(
        baseClient: OkHttpClient,
        config: RtasrSessionConfig,
        listener: DoubaoSaucWebSocketClient.SaucSessionListener,
    ): XfyunRtasrSession {
        val wsClient = baseClient.newBuilder()
            .callTimeout(0, TimeUnit.MILLISECONDS)
            .readTimeout(0, TimeUnit.MILLISECONDS)
            .pingInterval(20, TimeUnit.SECONDS)
            .build()
        return XfyunRtasrSession(wsClient, config, listener).also { it.start() }
    }
}

/**
 * Stateful streaming WebSocket session for iFlytek `rtasr_llm`.
 * Buffers early PCM bytes (bounded to [XfyunRtasrWebSocketClient.MAX_PRE_READY_BUFFER_BYTES])
 * until `msg_type="action", data.action="started"` arrives, streams 1280-byte (40ms) binary frames,
 * and sends `{"end": true, "sessionId": "..."}` on [finishAudio].
 */
class XfyunRtasrSession(
    private val wsClient: OkHttpClient,
    private val config: XfyunRtasrWebSocketClient.RtasrSessionConfig,
    listener: DoubaoSaucWebSocketClient.SaucSessionListener,
) : CloudStreamingAsrSession {

    private val lock = Any()
    private val sendLock = Any()
    private val preReadyBuffer = ByteArrayOutputStream()
    private var webSocket: WebSocket? = null
    private var sessionId: String? = null
    private var started = false
    private var finishRequested = false
    private var endFrameSent = false
    private var closed = false
    private var cancelled = false
    private var closedDelivered = false

    // Dictation-mode transcript accumulation across multiple finalized sentences.
    private val isMeetingMode = config.requestSpeakerInfo
    private val finalizedSegments = mutableListOf<String>()
    private var activePartialText = ""
    private var lastPartialStartMs = 0L
    private var lastPartialEndMs = 0L
    private var lastPartialSpeaker = ""
    private var activeSpeaker = ""
    private val usedEndMs = HashSet<Long>()
    private var nextFallbackEndMs = 1L

    @Volatile
    private var activeListener: DoubaoSaucWebSocketClient.SaucSessionListener? = listener

    internal fun start() {
        val credentials = XfyunRtasrWebSocketClient.parseCredentials(config.apiKey)
        if (credentials == null) {
            val cb = synchronized(lock) {
                if (cancelled || closed) null else {
                    closed = true
                    activeListener
                }
            }
            cb?.onError(401, "INVALID_XFYUN_CREDENTIALS: 请按 APPID:APIKey:APISecret 三段式填写")
            return
        }

        val request = runCatching {
            XfyunRtasrWebSocketClient.buildHandshakeRequest(config, credentials)
        }.getOrElse { err ->
            val cb = synchronized(lock) {
                if (cancelled || closed) null else {
                    closed = true
                    activeListener
                }
            }
            cb?.onError(-1, "INVALID_XFYUN_URL: ${err.message ?: err::class.java.simpleName}")
            return
        }
        val ws = wsClient.newWebSocket(
            request,
            object : WebSocketListener() {
                override fun onMessage(webSocket: WebSocket, text: String) {
                    handleServerText(webSocket, text)
                }

                override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                    webSocket.close(code, reason)
                }

                override fun onClosed(webSocket: WebSocket, code: Int, reason: String) {
                    val cb = synchronized(lock) {
                        if (cancelled || closedDelivered) {
                            null
                        } else {
                            closed = true
                            closedDelivered = true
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
                        ?: "XFYUN_RTASR_WS_FAILURE"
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

    private fun handleServerText(ws: WebSocket, text: String) {
        val currentSpeaker = synchronized(lock) {
            if (cancelled) return
            activeSpeaker
        }
        val event = XfyunRtasrWebSocketClient.parseServerMessage(text, currentSpeaker) ?: return

        when (event) {
            is XfyunRtasrWebSocketClient.RtasrServerEvent.Started -> {
                synchronized(sendLock) {
                    val audioChunks = mutableListOf<ByteArray>()
                    var endFrame: String? = null
                    synchronized(lock) {
                        if (cancelled || closed) return
                        this@XfyunRtasrSession.webSocket = ws
                        sessionId = event.sessionId.takeIf { it.isNotBlank() }
                        started = true
                        drainAudioChunksLocked(audioChunks, flushFinal = finishRequested)
                        if (finishRequested && !endFrameSent) {
                            endFrame = XfyunRtasrWebSocketClient.buildEndFrame(sessionId)
                            endFrameSent = true
                        }
                    }
                    audioChunks.forEach { ws.send(it.toByteString()) }
                    if (endFrame != null) {
                        ws.send(endFrame!!)
                    }
                }
            }

            is XfyunRtasrWebSocketClient.RtasrServerEvent.AsrResult -> {
                val cb: DoubaoSaucWebSocketClient.SaucSessionListener?
                val responseEvent: DoubaoSaucWebSocketClient.SaucServerEvent.Response
                synchronized(lock) {
                    if (cancelled) return
                    activeSpeaker = event.updatedActiveSpeaker

                    val utterances: List<DoubaoSaucWebSocketClient.SaucUtterance>
                    val combinedText: String
                    if (isMeetingMode) {
                        when {
                            event.isFinalUtterance && event.text.isNotEmpty() -> {
                                val resolvedEnd = resolveUniqueEndMsLocked(event.endMs, event.startMs)
                                activePartialText = ""
                                lastPartialStartMs = 0L
                                lastPartialEndMs = 0L
                                lastPartialSpeaker = ""
                                utterances = listOf(
                                    DoubaoSaucWebSocketClient.SaucUtterance(
                                        text = event.text,
                                        definite = true,
                                        startMs = event.startMs,
                                        endMs = resolvedEnd,
                                        speaker = event.speaker,
                                    ),
                                )
                                combinedText = event.text
                            }

                            event.isFinalPacket && event.text.isEmpty() && activePartialText.isNotEmpty() -> {
                                val promoted = activePartialText
                                val startMs = lastPartialStartMs
                                val rawEnd = lastPartialEndMs
                                val speaker = lastPartialSpeaker.ifEmpty { activeSpeaker }
                                activePartialText = ""
                                lastPartialStartMs = 0L
                                lastPartialEndMs = 0L
                                lastPartialSpeaker = ""
                                val resolvedEnd = resolveUniqueEndMsLocked(rawEnd, startMs)
                                utterances = listOf(
                                    DoubaoSaucWebSocketClient.SaucUtterance(
                                        text = promoted,
                                        definite = true,
                                        startMs = startMs,
                                        endMs = resolvedEnd,
                                        speaker = speaker,
                                    ),
                                )
                                combinedText = promoted
                            }

                            event.isFinalUtterance -> {
                                activePartialText = ""
                                lastPartialStartMs = 0L
                                lastPartialEndMs = 0L
                                lastPartialSpeaker = ""
                                utterances = emptyList()
                                combinedText = ""
                            }

                            else -> {
                                activePartialText = event.text
                                lastPartialStartMs = event.startMs
                                lastPartialEndMs = event.endMs
                                lastPartialSpeaker = event.speaker
                                utterances = if (event.text.isNotEmpty()) {
                                    listOf(
                                        DoubaoSaucWebSocketClient.SaucUtterance(
                                            text = event.text,
                                            definite = false,
                                            startMs = event.startMs,
                                            endMs = event.endMs,
                                            speaker = event.speaker,
                                        ),
                                    )
                                } else {
                                    emptyList()
                                }
                                combinedText = event.text
                            }
                        }
                    } else {
                        if (event.isFinalUtterance) {
                            val toCommit = event.text.ifEmpty {
                                if (event.isFinalPacket) activePartialText else ""
                            }
                            if (toCommit.isNotEmpty()) {
                                finalizedSegments.add(toCommit)
                            }
                            activePartialText = ""
                        } else {
                            activePartialText = event.text
                        }
                        utterances = if (event.text.isNotEmpty()) {
                            listOf(
                                DoubaoSaucWebSocketClient.SaucUtterance(
                                    text = event.text,
                                    definite = event.isFinalUtterance,
                                    startMs = event.startMs,
                                    endMs = event.endMs,
                                    speaker = event.speaker,
                                ),
                            )
                        } else {
                            emptyList()
                        }
                        combinedText = buildDictationTextLocked()
                    }

                    responseEvent = DoubaoSaucWebSocketClient.SaucServerEvent.Response(
                        text = combinedText,
                        utterances = utterances,
                        isFinalPacket = event.isFinalPacket,
                    )
                    cb = activeListener
                }
                cb?.onResponse(responseEvent)
            }

            is XfyunRtasrWebSocketClient.RtasrServerEvent.Error -> {
                val cb = synchronized(lock) {
                    if (cancelled || closed) {
                        null
                    } else {
                        closed = true
                        activeListener
                    }
                } ?: return
                val detail = if (event.rawCode.isNotBlank() && !event.message.contains(event.rawCode)) {
                    "[${event.rawCode}] ${event.message}"
                } else {
                    event.message
                }
                runCatching { ws.close(1000, "error") }
                cb.onError(event.code, detail)
            }
        }
    }

    override fun sendPcm(pcmBytes: ByteArray, offset: Int, length: Int) {
        if (length <= 0) return
        synchronized(sendLock) {
            val chunksToSend = mutableListOf<ByteArray>()
            val ws: WebSocket?
            synchronized(lock) {
                if (cancelled || closed || finishRequested) return
                val safeOffset = offset.coerceIn(0, pcmBytes.size)
                val safeLen = length.coerceIn(0, pcmBytes.size - safeOffset)
                if (safeLen <= 0) return
                if (!started) {
                    val room = XfyunRtasrWebSocketClient.MAX_PRE_READY_BUFFER_BYTES - preReadyBuffer.size()
                    if (room > 0) {
                        preReadyBuffer.write(pcmBytes, safeOffset, safeLen.coerceAtMost(room))
                    }
                    return
                }
                preReadyBuffer.write(pcmBytes, safeOffset, safeLen)
                drainAudioChunksLocked(chunksToSend, flushFinal = false)
                ws = webSocket
            }
            if (ws != null) {
                chunksToSend.forEach { ws.send(it.toByteString()) }
            }
        }
    }

    override fun finishAudio() {
        synchronized(sendLock) {
            val chunksToSend = mutableListOf<ByteArray>()
            var endFrame: String? = null
            val ws: WebSocket?
            synchronized(lock) {
                if (cancelled || closed || endFrameSent) return
                finishRequested = true
                if (!started) return
                drainAudioChunksLocked(chunksToSend, flushFinal = true)
                endFrame = XfyunRtasrWebSocketClient.buildEndFrame(sessionId)
                endFrameSent = true
                ws = webSocket
            }
            if (ws != null) {
                chunksToSend.forEach { ws.send(it.toByteString()) }
                if (endFrame != null) {
                    ws.send(endFrame!!)
                }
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
            ws = webSocket
            webSocket = null
        }
        runCatching { ws?.close(1000, "cancelled") }
    }

    private fun drainAudioChunksLocked(out: MutableList<ByteArray>, flushFinal: Boolean) {
        val all = preReadyBuffer.toByteArray()
        preReadyBuffer.reset()
        val chunkSize = XfyunRtasrWebSocketClient.AUDIO_CHUNK_BYTES
        var pos = 0

        while (all.size - pos >= chunkSize) {
            out.add(all.copyOfRange(pos, pos + chunkSize))
            pos += chunkSize
        }

        if (pos < all.size) {
            if (flushFinal) {
                out.add(all.copyOfRange(pos, all.size))
            } else {
                preReadyBuffer.write(all, pos, all.size - pos)
            }
        }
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
        usedEndMs.add(resolved)
        if (resolved >= nextFallbackEndMs) {
            nextFallbackEndMs = resolved + 1L
        }
        return resolved
    }

    private fun buildDictationTextLocked(): String = buildString {
        finalizedSegments.forEach { append(it) }
        append(activePartialText)
    }
}
