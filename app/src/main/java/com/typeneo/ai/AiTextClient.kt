package com.typeneo.ai

import com.typeneo.ai.gateway.AiGatewayCatalog
import com.typeneo.ai.gateway.AiGatewayRoutingStore
import com.typeneo.contracts.AiActionTxn
import com.typeneo.contracts.AiScene
import com.typeneo.contracts.AiTextClientPort
import com.typeneo.contracts.PrivacySanitizerPort
import com.typeneo.contracts.ProbeErrorKind
import com.typeneo.contracts.ProviderConfig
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
    private val rewritePromptResolver: (styleId: String) -> String? = { null },
    private val routingStore: AiGatewayRoutingStore? = null,
) : AiTextClientPort {

    private data class ResolvedChatTarget(
        val provider: ProviderConfig,
        val apiKey: String,
        val modelId: String,
    )

    private val activeCalls = ConcurrentHashMap<Long, Call>()
    private val cancelledIds = ConcurrentHashMap.newKeySet<Long>()
    private val voicePostProcessHttpClient: OkHttpClient by lazy {
        httpClient.newBuilder()
            .followRedirects(false)
            .followSslRedirects(false)
            .retryOnConnectionFailure(false)
            .connectTimeout(2, TimeUnit.SECONDS)
            .readTimeout(5, TimeUnit.SECONDS)
            .callTimeout(5, TimeUnit.SECONDS)
            .build()
    }

    override fun streamRewrite(
        txn: AiActionTxn,
        styleId: String,
        onDelta: (aiTxnId: Long, chunk: String) -> Unit,
        onComplete: (aiTxnId: Long, fullSanitized: String) -> Unit,
        onError: (aiTxnId: Long, errorKind: ProbeErrorKind, msg: String) -> Unit,
    ) {
        val customInstruction = rewritePromptResolver(styleId)?.trim()?.takeIf { it.isNotEmpty() }
        val systemPrompt = if (customInstruction != null) {
            "你是输入法文本润色助手。请严格按以下要求改写用户文本：$customInstruction " +
                "保留所有脱敏占位符（如 [PHONE_1]、[ID_CARD_1]、[BANK_CARD_1]、[API_KEY_1]、[EMAIL_1]）原样不变，仅输出改写结果。"
        } else {
            "你是输入法文本润色助手。请按风格「$styleId」改写用户文本，" +
                "保留所有脱敏占位符（如 [PHONE_1]、[ID_CARD_1]、[BANK_CARD_1]、[API_KEY_1]、[EMAIL_1]）原样不变，仅输出改写结果。"
        }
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
                if (scene == AiScene.VOICE_POST_PROCESS) {
                    val askBinding = gateway.getBinding(AiScene.THINK_REWRITE_ASK)
                    if (askBinding is RouteBinding.Provider) {
                        streamWithTargets(
                            scene = scene,
                            txnId = txnId,
                            initialPrimaryBinding = null,
                            safeSystem = safeSystem,
                            safeUser = safeUser,
                            safeHistory = safeHistory,
                            onDelta = onDelta,
                            onComplete = onComplete,
                            onError = onError,
                        )
                        return
                    }
                }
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
                streamWithTargets(
                    scene = scene,
                    txnId = txnId,
                    initialPrimaryBinding = binding,
                    safeSystem = safeSystem,
                    safeUser = safeUser,
                    safeHistory = safeHistory,
                    onDelta = onDelta,
                    onComplete = onComplete,
                    onError = onError,
                )
            }
        }
    }

    private fun streamWithTargets(
        scene: AiScene,
        txnId: Long,
        initialPrimaryBinding: RouteBinding.Provider?,
        safeSystem: String,
        safeUser: String,
        safeHistory: List<Pair<String, String>>,
        onDelta: (aiTxnId: Long, chunk: String) -> Unit,
        onComplete: (aiTxnId: Long, fullSanitized: String) -> Unit,
        onError: (aiTxnId: Long, errorKind: ProbeErrorKind, msg: String) -> Unit,
    ) {
        val targets = mutableListOf<ResolvedChatTarget>()
        fun appendUnique(provider: ProviderConfig, apiKey: String, modelId: String) {
            if (modelId.isBlank()) return
            if (targets.none { it.provider.id == provider.id && it.modelId == modelId }) {
                targets.add(ResolvedChatTarget(provider, apiKey, modelId))
            }
        }

        var primaryDenied: CredentialAuthResult.Denied? = null
        if (initialPrimaryBinding != null) {
            val primaryAuth = gateway.resolveAuthorizedCredential(initialPrimaryBinding.providerId)
            when (primaryAuth) {
                is CredentialAuthResult.Authorized -> {
                    val modelId = routingStore?.resolvePrimaryModel(scene, primaryAuth.provider)
                        ?.takeIf { it.isNotBlank() }
                        ?: primaryAuth.provider.chatModelId
                    appendUnique(primaryAuth.provider, primaryAuth.apiKey, modelId)
                    if (primaryAuth.provider.chatModelId.isNotBlank() && primaryAuth.provider.chatModelId != modelId) {
                        appendUnique(primaryAuth.provider, primaryAuth.apiKey, primaryAuth.provider.chatModelId)
                    }
                }

                is CredentialAuthResult.Denied -> {
                    // Never bypass endpoint re-authorization by silently falling back!
                    if (primaryAuth.errorKind == ProbeErrorKind.ENDPOINT_REAUTH_REQUIRED) {
                        onError(txnId, primaryAuth.errorKind, primaryAuth.detail)
                        return
                    }
                    primaryDenied = primaryAuth
                }
            }
        }

        routingStore?.getFallback(scene)?.let { fb ->
            val fbAuth = gateway.resolveAuthorizedCredential(fb.providerId)
            if (fbAuth is CredentialAuthResult.Authorized) {
                val fbModel = fb.modelId.ifBlank { fbAuth.provider.chatModelId }
                appendUnique(fbAuth.provider, fbAuth.apiKey, fbModel)
                if (fbAuth.provider.chatModelId.isNotBlank() && fbAuth.provider.chatModelId != fbModel) {
                    appendUnique(fbAuth.provider, fbAuth.apiKey, fbAuth.provider.chatModelId)
                }
            }
        }

        if (scene == AiScene.VOICE_POST_PROCESS) {
            val askBinding = gateway.getBinding(AiScene.THINK_REWRITE_ASK)
            if (askBinding is RouteBinding.Provider) {
                val askAuth = gateway.resolveAuthorizedCredential(askBinding.providerId)
                when (askAuth) {
                    is CredentialAuthResult.Authorized -> {
                        val askModel = routingStore?.resolvePrimaryModel(AiScene.THINK_REWRITE_ASK, askAuth.provider)
                            ?.takeIf { it.isNotBlank() }
                            ?: askAuth.provider.chatModelId
                        appendUnique(askAuth.provider, askAuth.apiKey, askModel)
                        if (askAuth.provider.chatModelId.isNotBlank() && askAuth.provider.chatModelId != askModel) {
                            appendUnique(askAuth.provider, askAuth.apiKey, askAuth.provider.chatModelId)
                        }
                    }

                    is CredentialAuthResult.Denied -> {
                        // Never bypass endpoint re-authorization!
                        if (askAuth.errorKind == ProbeErrorKind.ENDPOINT_REAUTH_REQUIRED && targets.isEmpty()) {
                            onError(txnId, askAuth.errorKind, askAuth.detail)
                            return
                        }
                        if (primaryDenied == null) primaryDenied = askAuth
                    }
                }
            }
            routingStore?.getFallback(AiScene.THINK_REWRITE_ASK)?.let { askFb ->
                val askFbAuth = gateway.resolveAuthorizedCredential(askFb.providerId)
                if (askFbAuth is CredentialAuthResult.Authorized) {
                    val askFbModel = askFb.modelId.ifBlank { askFbAuth.provider.chatModelId }
                    appendUnique(askFbAuth.provider, askFbAuth.apiKey, askFbModel)
                    if (askFbAuth.provider.chatModelId.isNotBlank() && askFbAuth.provider.chatModelId != askFbModel) {
                        appendUnique(askFbAuth.provider, askFbAuth.apiKey, askFbAuth.provider.chatModelId)
                    }
                }
            }
        }

        if (targets.isEmpty()) {
            val denied = primaryDenied
            if (denied != null) {
                onError(txnId, denied.errorKind, denied.detail)
            } else {
                onError(txnId, ProbeErrorKind.MISSING_CREDENTIAL, "No authorized provider for $scene")
            }
            return
        }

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

        val preferDisableThinking = (scene == AiScene.VOICE_POST_PROCESS)
        val configuredEffort = if (preferDisableThinking) "low" else (routingStore?.askAiEffort() ?: "low")
        val configuredTemp = if (preferDisableThinking) 0.2 else null

        fun executeAttempt(attemptIndex: Int) {
            if (cancelledIds.contains(txnId)) return
            val target = targets[attemptIndex]
            val body = JSONObject().apply {
                put("model", target.modelId)
                put("stream", true)
                put("messages", messages)
                if (preferDisableThinking) {
                    put("max_tokens", 512)
                }
                AiGatewayCatalog.applyThinkingParameters(
                    body = this,
                    providerId = target.provider.id,
                    modelId = target.modelId,
                    preferDisableThinking = preferDisableThinking,
                    reasoningEffort = configuredEffort,
                    temperature = configuredTemp,
                )
            }
            val url = "${ByokGateway.normalizeBaseUrl(target.provider.baseUrl)}/chat/completions"
            val request = Request.Builder()
                .url(url)
                .addHeader("Authorization", "Bearer ${target.apiKey}")
                .addHeader("Accept", "text/event-stream")
                .post(body.toString().toRequestBody(JSON_MEDIA_TYPE))
                .build()

            val client = if (scene == AiScene.VOICE_POST_PROCESS) {
                voicePostProcessHttpClient
            } else {
                httpClient
            }
            val call = client.newCall(request)
            activeCalls[txnId] = call
            if (cancelledIds.contains(txnId)) {
                activeCalls.remove(txnId, call)
                call.cancel()
                return
            }

            val hasFallback = attemptIndex + 1 < targets.size

            call.enqueue(object : Callback {
                override fun onFailure(call: Call, e: IOException) {
                    activeCalls.remove(txnId, call)
                    if (call.isCanceled() || cancelledIds.contains(txnId)) return
                    if (hasFallback) {
                        executeAttempt(attemptIndex + 1)
                        return
                    }
                    cancelledIds.remove(txnId)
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
                        if (call.isCanceled() || cancelledIds.contains(txnId)) return
                        if (!res.isSuccessful) {
                            if (hasFallback) {
                                executeAttempt(attemptIndex + 1)
                                return
                            }
                            cancelledIds.remove(txnId)
                            onError(
                                txnId,
                                ByokGateway.mapHttpStatusToErrorKind(res.code),
                                "HTTP ${res.code}: ${res.message}",
                            )
                            return
                        }
                        val resBody = res.body
                        if (resBody == null) {
                            if (hasFallback) {
                                executeAttempt(attemptIndex + 1)
                                return
                            }
                            cancelledIds.remove(txnId)
                            onError(txnId, ProbeErrorKind.UNKNOWN, "Empty response body")
                            return
                        }
                        val accumulated = StringBuilder()
                        var emittedAny = false
                        val maxBytes = if (scene == AiScene.VOICE_POST_PROCESS) {
                            VOICE_POST_PROCESS_MAX_RESPONSE_BYTES
                        } else {
                            Long.MAX_VALUE
                        }
                        var bytesRead = 0L
                        try {
                            val source = resBody.source()
                            val contentType = res.header("Content-Type").orEmpty()
                            if (contentType.contains("event-stream", ignoreCase = true)) {
                                while (!source.exhausted()) {
                                    if (call.isCanceled() || cancelledIds.contains(txnId)) return
                                    val line = if (maxBytes < Long.MAX_VALUE) {
                                        val remaining = maxBytes - bytesRead
                                        if (remaining < 0L) {
                                            throw IOException("VOICE_POST_PROCESS response exceeded $maxBytes bytes")
                                        }
                                        val (readLine, consumed) = readUtf8LineBounded(source, remaining) ?: break
                                        bytesRead += consumed
                                        if (bytesRead > maxBytes) {
                                            throw IOException("VOICE_POST_PROCESS response exceeded $maxBytes bytes")
                                        }
                                        readLine
                                    } else {
                                        source.readUtf8Line() ?: break
                                    }
                                    if (!line.startsWith("data:")) continue
                                    val payload = line.removePrefix("data:").trim()
                                    if (payload == "[DONE]") break
                                    if (payload.isEmpty()) continue
                                    val chunk = ByokGateway.extractSseDelta(payload)
                                    if (chunk.isNotEmpty()) {
                                        accumulated.append(chunk)
                                        if (emittedAny) {
                                            onDelta(txnId, chunk)
                                        } else if (!hasFallback || accumulated.toString().isNotBlank()) {
                                            emittedAny = true
                                            onDelta(txnId, accumulated.toString())
                                        }
                                    }
                                }
                            } else {
                                val raw = if (maxBytes < Long.MAX_VALUE) {
                                    val peeked = source.request(maxBytes + 1L)
                                    if (peeked && source.buffer.size > maxBytes) {
                                        throw IOException("VOICE_POST_PROCESS response exceeded $maxBytes bytes")
                                    }
                                    source.readUtf8()
                                } else {
                                    source.readUtf8()
                                }
                                val text = ByokGateway.extractNonStreamContent(raw)
                                if (text.isNotEmpty()) {
                                    accumulated.append(text)
                                    if (!hasFallback || text.isNotBlank()) {
                                        emittedAny = true
                                        onDelta(txnId, text)
                                    }
                                }
                            }
                            if (call.isCanceled() || cancelledIds.contains(txnId)) return
                            if (accumulated.toString().isBlank() && hasFallback) {
                                executeAttempt(attemptIndex + 1)
                                return
                            }
                            if (cancelledIds.remove(txnId)) return
                            onComplete(txnId, accumulated.toString())
                        } catch (e: IOException) {
                            if (call.isCanceled() || cancelledIds.contains(txnId)) return
                            if (!emittedAny && hasFallback) {
                                executeAttempt(attemptIndex + 1)
                                return
                            }
                            cancelledIds.remove(txnId)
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

        executeAttempt(0)
    }

    override fun cancelRequest(aiTxnId: Long) {
        cancelledIds.add(aiTxnId)
        activeCalls.remove(aiTxnId)?.cancel()
    }

    companion object {
        private val JSON_MEDIA_TYPE = "application/json; charset=utf-8".toMediaType()
        const val VOICE_POST_PROCESS_MAX_RESPONSE_BYTES: Long = 32L * 1024L

        internal fun readUtf8LineBounded(
            source: okio.BufferedSource,
            maxBytes: Long,
        ): Pair<String, Long>? {
            if (maxBytes < 0L) {
                throw IOException("Response exceeded byte limit")
            }
            if (source.exhausted()) return null
            val limit = if (maxBytes == Long.MAX_VALUE) Long.MAX_VALUE else maxBytes + 1L
            val nl = source.indexOf('\n'.code.toByte(), 0L, limit)
            if (nl >= 0L) {
                val hasCr = nl > 0L && source.buffer[nl - 1L] == '\r'.code.toByte()
                val textLen = if (hasCr) nl - 1L else nl
                val line = source.readUtf8(textLen)
                if (hasCr) source.skip(2L) else source.skip(1L)
                val consumed = nl + 1L
                return line to consumed
            }
            // No newline within [0, limit). If more bytes remain beyond maxBytes, reject without buffering them.
            val hasMore = source.request(limit)
            if (hasMore && source.buffer.size >= limit) {
                throw IOException("Response line exceeded remaining $maxBytes bytes")
            }
            val avail = source.buffer.size
            if (avail == 0L) return null
            val hasCr = source.buffer[avail - 1L] == '\r'.code.toByte()
            val textLen = if (hasCr) avail - 1L else avail
            val line = source.readUtf8(textLen)
            if (hasCr) source.skip(1L)
            return line to avail
        }

        fun defaultStreamHttpClient(): OkHttpClient = OkHttpClient.Builder()
            .connectTimeout(5, TimeUnit.SECONDS)
            .readTimeout(30, TimeUnit.SECONDS)
            .writeTimeout(5, TimeUnit.SECONDS)
            .build()
    }
}
