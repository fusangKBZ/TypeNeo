package com.typeneo.ai

import com.typeneo.contracts.AiActionTxn
import com.typeneo.contracts.AiScene
import com.typeneo.contracts.AiTextClientPort
import com.typeneo.contracts.PrivacySanitizerPort
import com.typeneo.contracts.ProbeErrorKind
import com.typeneo.contracts.RedactionRuleKind
import com.typeneo.contracts.RouteBinding
import okhttp3.Call
import okhttp3.Callback
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import org.json.JSONArray
import org.json.JSONObject
import java.io.IOException
import java.net.SocketTimeoutException
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.TimeUnit

/**
 * Contract C-3 [AiTextClientPort] implementation over OkHttp SSE streaming.
 *
 * Security invariants:
 * - Resolves binding for the target [AiScene] and enforces [ByokGateway.resolveAuthorizedCredential]
 *   (modified `baseUrl` blocks live calls with [ProbeErrorKind.ENDPOINT_REAUTH_REQUIRED] before any HTTP call).
 * - Strict [RouteBinding.OfflineOnly] never silently crosses over to cloud providers.
 * - All outbound text (user prompt and history pairs) passes through [PrivacySanitizerPort] before leaving device.
 */
class AiTextClient(
    private val gateway: ByokGateway,
    private val sanitizer: PrivacySanitizerPort = PrivacySanitizer(),
    private val httpClient: OkHttpClient = defaultStreamHttpClient(),
    private val enabledOptionalRulesProvider: () -> Set<RedactionRuleKind> = { setOf(RedactionRuleKind.EMAIL) },
    private val offlineTextHandler: ((scene: AiScene, sanitizedPrompt: String, onSuccess: (String) -> Unit, onError: (String) -> Unit) -> Unit)? = null,
) : AiTextClientPort {

    private val activeCalls = ConcurrentHashMap<Long, Call>()
    private val cancelledIds = ConcurrentHashMap.newKeySet<Long>()

    override fun streamRewrite(
        txn: AiActionTxn,
        styleId: String,
        onDelta: (aiTxnId: Long, chunk: String) -> Unit,
        onComplete: (aiTxnId: Long, fullSanitized: String) -> Unit,
        onError: (aiTxnId: Long, errorKind: ProbeErrorKind, msg: String) -> Unit,
    ) {
        val systemPrompt = "你是输入法文本润色助手。请按风格「$styleId」改写用户文本，" +
            "保留所有脱敏占位符（如 [PHONE_1]、[ID_CARD_1]、[BANK_CARD_1]、[API_KEY_1]、[EMAIL_1]）原样不变，仅输出改写结果。"
        streamForScene(
            scene = AiScene.THINK_REWRITE_ASK,
            txnId = txn.aiTxnId,
            systemPrompt = systemPrompt,
            userText = txn.sanitizedRequest.sanitizedText,
            historyPairs = emptyList(),
            onDelta = onDelta,
            onComplete = onComplete,
            onError = onError,
        )
    }

    override fun streamAsk(
        txn: AiActionTxn,
        historyPairs: List<Pair<String, String>>,
        onDelta: (aiTxnId: Long, chunk: String) -> Unit,
        onComplete: (aiTxnId: Long, fullSanitized: String) -> Unit,
        onError: (aiTxnId: Long, errorKind: ProbeErrorKind, msg: String) -> Unit,
    ) {
        val systemPrompt = "你是简洁准确的输入法 AI 助手。请保留所有脱敏占位符（如 [PHONE_1]、[ID_CARD_1]、[BANK_CARD_1]、[API_KEY_1]、[EMAIL_1]）原样不变。"
        streamForScene(
            scene = AiScene.THINK_REWRITE_ASK,
            txnId = txn.aiTxnId,
            systemPrompt = systemPrompt,
            userText = txn.sanitizedRequest.sanitizedText,
            historyPairs = historyPairs,
            onDelta = onDelta,
            onComplete = onComplete,
            onError = onError,
        )
    }

    /**
     * General scene-aware streaming entry used by [AsrRouter.runVoicePostProcess] for [AiScene.VOICE_POST_PROCESS].
     */
    fun streamForScene(
        scene: AiScene,
        txnId: Long,
        systemPrompt: String,
        userText: String,
        historyPairs: List<Pair<String, String>>,
        onDelta: (aiTxnId: Long, chunk: String) -> Unit,
        onComplete: (aiTxnId: Long, fullSanitized: String) -> Unit,
        onError: (aiTxnId: Long, errorKind: ProbeErrorKind, msg: String) -> Unit,
    ) {
        cancelledIds.remove(txnId)
        val optionalRules = enabledOptionalRulesProvider()

        // Defense-in-depth: ALWAYS run sanitizer on outbound text & conversation history.
        val safeSystem = sanitizer.sanitize(systemPrompt, optionalRules).sanitizedText
        val safeUser = sanitizer.sanitize(userText, optionalRules).sanitizedText
        val safeHistory = historyPairs.map { (u, a) ->
            sanitizer.sanitize(u, optionalRules).sanitizedText to
                sanitizer.sanitize(a, optionalRules).sanitizedText
        }

        val binding = gateway.getBinding(scene)
        when (binding) {
            RouteBinding.Unconfigured -> {
                onError(txnId, ProbeErrorKind.MISSING_CREDENTIAL, "Scene $scene is unconfigured")
                return
            }

            RouteBinding.OfflineOnly -> {
                val handler = offlineTextHandler
                if (handler == null) {
                    onError(txnId, ProbeErrorKind.NETWORK_UNREACHABLE, "Offline model unavailable for $scene")
                } else {
                    handler(
                        scene,
                        safeUser,
                        { result ->
                            if (!cancelledIds.contains(txnId)) {
                                onDelta(txnId, result)
                                onComplete(txnId, result)
                            }
                        },
                        { err ->
                            if (!cancelledIds.contains(txnId)) {
                                onError(txnId, ProbeErrorKind.UNKNOWN, err)
                            }
                        },
                    )
                }
                return
            }

            RouteBinding.SystemNativeAsr -> {
                onError(txnId, ProbeErrorKind.UNKNOWN, "SystemNativeAsr is invalid for text scene $scene")
                return
            }

            is RouteBinding.Provider -> {
                val auth = gateway.resolveAuthorizedCredential(binding.providerId)
                if (auth is CredentialAuthResult.Denied) {
                    onError(txnId, auth.errorKind, auth.detail)
                    return
                }
                val (provider, apiKey) = auth as CredentialAuthResult.Authorized
                val messages = JSONArray().apply {
                    put(
                        JSONObject().apply {
                            put("role", "system")
                            put("content", safeSystem)
                        },
                    )
                    for ((u, a) in safeHistory) {
                        put(JSONObject().apply { put("role", "user"); put("content", u) })
                        put(JSONObject().apply { put("role", "assistant"); put("content", a) })
                    }
                    put(
                        JSONObject().apply {
                            put("role", "user")
                            put("content", safeUser)
                        },
                    )
                }
                val body = JSONObject().apply {
                    put("model", provider.chatModelId)
                    put("stream", true)
                    put("messages", messages)
                }
                val url = "${ByokGateway.normalizeBaseUrl(provider.baseUrl)}/chat/completions"
                val request = Request.Builder()
                    .url(url)
                    .addHeader("Authorization", "Bearer $apiKey")
                    .addHeader("Accept", "text/event-stream")
                    .post(body.toString().toRequestBody(JSON_MEDIA_TYPE))
                    .build()

                val call = httpClient.newCall(request)
                activeCalls[txnId] = call
                if (cancelledIds.contains(txnId)) {
                    activeCalls.remove(txnId, call)
                    call.cancel()
                    return
                }

                call.enqueue(object : Callback {
                    override fun onFailure(call: Call, e: IOException) {
                        activeCalls.remove(txnId, call)
                        if (call.isCanceled() || cancelledIds.remove(txnId)) return
                        val kind = if (e is SocketTimeoutException) {
                            ProbeErrorKind.TIMEOUT
                        } else {
                            ProbeErrorKind.NETWORK_UNREACHABLE
                        }
                        onError(txnId, kind, e.message ?: "Request failed")
                    }

                    override fun onResponse(call: Call, response: Response) {
                        activeCalls.remove(txnId, call)
                        response.use { res ->
                            if (call.isCanceled() || cancelledIds.remove(txnId)) return
                            if (!res.isSuccessful) {
                                onError(
                                    txnId,
                                    ByokGateway.mapHttpStatusToErrorKind(res.code),
                                    "HTTP ${res.code}: ${res.message}",
                                )
                                return
                            }
                            val resBody = res.body
                            if (resBody == null) {
                                onError(txnId, ProbeErrorKind.UNKNOWN, "Empty response body")
                                return
                            }
                            val accumulated = StringBuilder()
                            try {
                                val source = resBody.source()
                                val contentType = res.header("Content-Type").orEmpty()
                                if (contentType.contains("event-stream", ignoreCase = true)) {
                                    while (!source.exhausted()) {
                                        if (call.isCanceled() || cancelledIds.remove(txnId)) return
                                        val line = source.readUtf8Line() ?: break
                                        if (!line.startsWith("data:")) continue
                                        val payload = line.removePrefix("data:").trim()
                                        if (payload == "[DONE]") break
                                        if (payload.isEmpty()) continue
                                        val chunk = ByokGateway.extractSseDelta(payload)
                                        if (chunk.isNotEmpty()) {
                                            accumulated.append(chunk)
                                            onDelta(txnId, chunk)
                                        }
                                    }
                                } else {
                                    val text = ByokGateway.extractNonStreamContent(source.readUtf8())
                                    if (text.isNotEmpty()) {
                                        accumulated.append(text)
                                        onDelta(txnId, text)
                                    }
                                }
                                if (call.isCanceled() || cancelledIds.remove(txnId)) return
                                onComplete(txnId, accumulated.toString())
                            } catch (e: IOException) {
                                if (call.isCanceled() || cancelledIds.remove(txnId)) return
                                val kind = if (e is SocketTimeoutException) {
                                    ProbeErrorKind.TIMEOUT
                                } else {
                                    ProbeErrorKind.NETWORK_UNREACHABLE
                                }
                                onError(txnId, kind, e.message ?: "Stream interrupted")
                            }
                        }
                    }
                })
            }
        }
    }

    override fun cancelRequest(aiTxnId: Long) {
        cancelledIds.add(aiTxnId)
        activeCalls.remove(aiTxnId)?.cancel()
    }

    companion object {
        private val JSON_MEDIA_TYPE = "application/json; charset=utf-8".toMediaType()

        fun defaultStreamHttpClient(): OkHttpClient = OkHttpClient.Builder()
            .connectTimeout(5, TimeUnit.SECONDS)
            .readTimeout(30, TimeUnit.SECONDS)
            .writeTimeout(5, TimeUnit.SECONDS)
            .build()
    }
}
