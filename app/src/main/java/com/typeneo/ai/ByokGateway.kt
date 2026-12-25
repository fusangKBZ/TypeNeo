package com.typeneo.ai

import com.typeneo.contracts.AiScene
import com.typeneo.contracts.AsrScopeTag
import com.typeneo.contracts.ByokGatewayPort
import com.typeneo.contracts.EffectiveRouteInfo
import com.typeneo.contracts.ProbeErrorKind
import com.typeneo.contracts.ProbeReport
import com.typeneo.contracts.ProviderConfig
import com.typeneo.contracts.RouteBinding
import com.typeneo.contracts.TypeNeoPrefs
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.io.IOException
import java.net.ConnectException
import java.net.SocketTimeoutException
import java.net.UnknownHostException
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.TimeUnit

/**
 * Pluggable secret store for BYOK credentials.
 * Production binds this to Android Keystore / EncryptedSharedPreferences; JVM tests use [InMemoryCredentialVault].
 */
interface CredentialVault {
    fun putSecret(credRef: String, secret: String)
    fun getSecret(credRef: String): String?
    fun deleteSecret(credRef: String)
}

class InMemoryCredentialVault : CredentialVault {
    private val secrets = ConcurrentHashMap<String, String>()

    override fun putSecret(credRef: String, secret: String) {
        secrets[credRef] = secret
    }

    override fun getSecret(credRef: String): String? = secrets[credRef]

    override fun deleteSecret(credRef: String) {
        secrets.remove(credRef)
    }

    fun contains(credRef: String): Boolean = secrets.containsKey(credRef)
}

/**
 * Records revocation markers for migrated/deleted legacy credentials so old keys are never resurrected.
 */
interface LegacyRevocationStore {
    fun markMigrated(providerId: String, credRef: String)
    fun markRevoked(providerId: String)
    fun isRevoked(providerId: String): Boolean
}

class InMemoryLegacyRevocationStore : LegacyRevocationStore {
    private val migrated = ConcurrentHashMap<String, String>()
    private val revoked = ConcurrentHashMap.newKeySet<String>()

    override fun markMigrated(providerId: String, credRef: String) {
        migrated[providerId] = credRef
    }

    override fun markRevoked(providerId: String) {
        revoked.add(providerId)
        migrated.remove(providerId)
    }

    override fun isRevoked(providerId: String): Boolean = providerId in revoked
}

sealed interface CredentialAuthResult {
    data class Authorized(val provider: ProviderConfig, val apiKey: String) : CredentialAuthResult
    data class Denied(val errorKind: ProbeErrorKind, val detail: String) : CredentialAuthResult
}

/**
 * Contract C-3 [ByokGatewayPort] implementation with:
 * - 4 builtin presets (DeepSeek, Doubao/Volcengine, Zhipu GLM, MiniMax) + custom providers
 * - 3 independent scene bindings defaulting to [RouteBinding.Unconfigured]
 * - Strict [RouteBinding.OfflineOnly] boundary (never silently crosses over to cloud/system)
 * - Credential destruction on [deleteProvider] + explicit [RouteBinding.Unconfigured]
 * - Endpoint modification clearing [ProviderConfig.authorizedBaseUrl] so both [probeProvider]
 *   and live text requests fail with [ProbeErrorKind.ENDPOINT_REAUTH_REQUIRED] until [authorizeEndpointChange]
 * - Real OkHttp SSE streaming probe reporting TTFT & tok/s
 */
class ByokGateway(
    private val vault: CredentialVault = InMemoryCredentialVault(),
    private val httpClient: OkHttpClient = defaultProbeHttpClient(),
    private val prefsProvider: () -> TypeNeoPrefs = { TypeNeoPrefs() },
    private val offlinePackReadyProvider: (AiScene) -> Boolean = { false },
    private val legacyRevocationStore: LegacyRevocationStore = InMemoryLegacyRevocationStore(),
    seedBuiltinPresets: Boolean = true,
) : ByokGatewayPort {

    private val lock = Any()
    private val providers = linkedMapOf<String, ProviderConfig>()
    private val bindings = mutableMapOf<AiScene, RouteBinding>()

    init {
        if (seedBuiltinPresets) {
            BUILTIN_PRESETS.forEach { preset ->
                providers[preset.id] = preset
            }
        }
    }

    override fun listProviders(): List<ProviderConfig> = synchronized(lock) {
        providers.values.toList()
    }

    fun getProvider(providerId: String): ProviderConfig? = synchronized(lock) {
        providers[providerId]
    }

    override fun getBinding(scene: AiScene): RouteBinding = synchronized(lock) {
        bindings[scene] ?: RouteBinding.Unconfigured
    }

    override fun bindScene(scene: AiScene, binding: RouteBinding) {
        synchronized(lock) {
            bindings[scene] = binding
        }
    }

    override fun unbindScene(scene: AiScene) {
        synchronized(lock) {
            bindings[scene] = RouteBinding.Unconfigured
        }
    }

    override fun saveProvider(config: ProviderConfig, rawApiKeyUpdate: String?) {
        synchronized(lock) {
            val existing = providers[config.id]
            val normalizedNewBaseUrl = normalizeBaseUrl(config.baseUrl)
            val normalizedExistingBaseUrl = existing?.let { normalizeBaseUrl(it.baseUrl) }
            val endpointChanged = existing != null && normalizedExistingBaseUrl != normalizedNewBaseUrl

            val resolvedCredRef: String? = when {
                !rawApiKeyUpdate.isNullOrBlank() -> {
                    val ref = config.credRef?.takeIf { it.isNotBlank() }
                        ?: existing?.credRef?.takeIf { it.isNotBlank() }
                        ?: newCredRef(config.id)
                    vault.putSecret(ref, rawApiKeyUpdate)
                    ref
                }
                rawApiKeyUpdate != null && rawApiKeyUpdate.isBlank() -> {
                    // Explicit empty string clears stored credential
                    (config.credRef ?: existing?.credRef)?.takeIf { it.isNotBlank() }?.let {
                        vault.deleteSecret(it)
                    }
                    null
                }
                else -> config.credRef?.takeIf { it.isNotBlank() } ?: existing?.credRef
            }

            // Security invariant: changing baseUrl ALWAYS clears authorizedBaseUrl so both
            // probeProvider and live calls fail with ENDPOINT_REAUTH_REQUIRED until re-authorized.
            val resolvedAuthorizedBaseUrl: String? = when {
                endpointChanged -> null
                existing == null -> config.authorizedBaseUrl?.let(::normalizeBaseUrl)
                else -> {
                    val requested = config.authorizedBaseUrl?.let(::normalizeBaseUrl)
                    if (requested == null) null else existing.authorizedBaseUrl?.let(::normalizeBaseUrl)
                }
            }

            providers[config.id] = config.copy(
                baseUrl = normalizedNewBaseUrl,
                authorizedBaseUrl = resolvedAuthorizedBaseUrl,
                credRef = resolvedCredRef,
            )
        }
    }

    override fun authorizeEndpointChange(providerId: String, newBaseUrl: String) {
        synchronized(lock) {
            val existing = providers[providerId] ?: return
            val normalized = normalizeBaseUrl(newBaseUrl)
            providers[providerId] = existing.copy(
                baseUrl = normalized,
                authorizedBaseUrl = normalized,
            )
        }
    }

    override fun deleteProvider(providerId: String) {
        synchronized(lock) {
            val removed = providers.remove(providerId)
            removed?.credRef?.takeIf { it.isNotBlank() }?.let { ref ->
                vault.deleteSecret(ref)
            }
            legacyRevocationStore.markRevoked(providerId)

            val target = RouteBinding.Provider(providerId)
            for (scene in AiScene.entries) {
                if (bindings[scene] == target) {
                    bindings[scene] = RouteBinding.Unconfigured
                }
            }
        }
    }

    override fun migrateLegacyCredential(providerId: String, legacyPlainKey: String): String {
        require(legacyPlainKey.isNotBlank()) { "Legacy key must not be blank" }
        synchronized(lock) {
            val ref = newCredRef(providerId)
            vault.putSecret(ref, legacyPlainKey)
            legacyRevocationStore.markMigrated(providerId, ref)
            providers[providerId]?.let { existing ->
                providers[providerId] = existing.copy(credRef = ref)
            }
            return ref
        }
    }

    /**
     * Shared authorization gate used by both [probeProvider] and live [AiTextClient] requests.
     */
    fun resolveAuthorizedCredential(providerId: String): CredentialAuthResult {
        val provider = synchronized(lock) { providers[providerId] }
            ?: return CredentialAuthResult.Denied(
                errorKind = ProbeErrorKind.MISSING_CREDENTIAL,
                detail = "Provider '$providerId' not found",
            )
        val credRef = provider.credRef
        if (credRef.isNullOrBlank()) {
            return CredentialAuthResult.Denied(
                errorKind = ProbeErrorKind.MISSING_CREDENTIAL,
                detail = "Missing credential reference for '${provider.id}'",
            )
        }
        val secret = vault.getSecret(credRef)
        if (secret.isNullOrBlank()) {
            return CredentialAuthResult.Denied(
                errorKind = ProbeErrorKind.MISSING_CREDENTIAL,
                detail = "Credential secret missing or revoked for '${provider.id}'",
            )
        }
        if (provider.requiresEndpointReauth) {
            return CredentialAuthResult.Denied(
                errorKind = ProbeErrorKind.ENDPOINT_REAUTH_REQUIRED,
                detail = "Base URL changed; call authorizeEndpointChange('${provider.id}', '${provider.baseUrl}') first",
            )
        }
        return CredentialAuthResult.Authorized(provider, secret)
    }

    override fun resolveEffectiveRoute(scene: AiScene): EffectiveRouteInfo {
        val selected = getBinding(scene)
        val prefs = prefsProvider()
        val offlineReady = offlinePackReadyProvider(scene)

        return when (selected) {
            RouteBinding.Unconfigured -> EffectiveRouteInfo(
                scene = scene,
                selected = selected,
                actualLabel = "未配置",
                actualScope = null,
                reason = "当前场景未配置，不会静默回落",
                isAvailable = false,
            )

            RouteBinding.OfflineOnly -> {
                // Strict OfflineOnly: NEVER silently cross over to cloud or SystemNativeAsr even if autoFallbackOn == true.
                val scope = if (scene == AiScene.ONLINE_ASR) AsrScopeTag.OFFLINE_SENSEVOICE else null
                if (offlineReady) {
                    EffectiveRouteInfo(
                        scene = scene,
                        selected = selected,
                        actualLabel = if (scene == AiScene.ONLINE_ASR) "离线 SenseVoice" else "离线模型",
                        actualScope = scope,
                        reason = "纯离线模式就绪",
                        isAvailable = true,
                    )
                } else {
                    EffectiveRouteInfo(
                        scene = scene,
                        selected = selected,
                        actualLabel = if (scene == AiScene.ONLINE_ASR) "离线语音包未就绪" else "离线模型未就绪",
                        actualScope = scope,
                        reason = "纯离线模式：离线包不可用，严禁静默越界至云端或系统",
                        isAvailable = false,
                    )
                }
            }

            RouteBinding.SystemNativeAsr -> {
                if (scene == AiScene.ONLINE_ASR) {
                    EffectiveRouteInfo(
                        scene = scene,
                        selected = selected,
                        actualLabel = "系统语音",
                        actualScope = AsrScopeTag.SYSTEM_ASR,
                        reason = "零 Key 系统原生语音识别",
                        isAvailable = true,
                    )
                } else {
                    EffectiveRouteInfo(
                        scene = scene,
                        selected = selected,
                        actualLabel = "系统语音不可用于文本场景",
                        actualScope = null,
                        reason = "SystemNativeAsr 仅适用于 ONLINE_ASR",
                        isAvailable = false,
                    )
                }
            }

            is RouteBinding.Provider -> {
                val auth = resolveAuthorizedCredential(selected.providerId)
                when (auth) {
                    is CredentialAuthResult.Denied -> {
                        val fallbackLabel = if (scene == AiScene.ONLINE_ASR && prefs.autoFallbackOn && offlineReady) {
                            return EffectiveRouteInfo(
                                scene = scene,
                                selected = selected,
                                actualLabel = "离线 SenseVoice (回退)",
                                actualScope = AsrScopeTag.OFFLINE_SENSEVOICE,
                                reason = "云端不可用(${auth.errorKind})，已按 autoFallbackOn 回退至离线包",
                                isAvailable = true,
                            )
                        } else {
                            synchronized(lock) { providers[selected.providerId]?.name } ?: selected.providerId
                        }
                        EffectiveRouteInfo(
                            scene = scene,
                            selected = selected,
                            actualLabel = fallbackLabel,
                            actualScope = if (scene == AiScene.ONLINE_ASR) AsrScopeTag.CLOUD_ASR else null,
                            reason = "${auth.errorKind}: ${auth.detail}",
                            isAvailable = false,
                        )
                    }

                    is CredentialAuthResult.Authorized -> {
                        val p = auth.provider
                        if (scene == AiScene.ONLINE_ASR) {
                            if (p.asrModelId.isNullOrBlank()) {
                                if (prefs.autoFallbackOn && offlineReady) {
                                    EffectiveRouteInfo(
                                        scene = scene,
                                        selected = selected,
                                        actualLabel = "离线 SenseVoice (回退)",
                                        actualScope = AsrScopeTag.OFFLINE_SENSEVOICE,
                                        reason = "供应商未配置 ASR 模型，已按 autoFallbackOn 回退至离线包",
                                        isAvailable = true,
                                    )
                                } else {
                                    EffectiveRouteInfo(
                                        scene = scene,
                                        selected = selected,
                                        actualLabel = p.name,
                                        actualScope = AsrScopeTag.CLOUD_ASR,
                                        reason = "${ProbeErrorKind.UNSUPPORTED_ASR}: 供应商未配置 ASR 模型",
                                        isAvailable = false,
                                    )
                                }
                            } else {
                                EffectiveRouteInfo(
                                    scene = scene,
                                    selected = selected,
                                    actualLabel = p.name,
                                    actualScope = AsrScopeTag.CLOUD_ASR,
                                    reason = "云端 ASR 已授权就绪",
                                    isAvailable = true,
                                )
                            }
                        } else {
                            EffectiveRouteInfo(
                                scene = scene,
                                selected = selected,
                                actualLabel = p.name,
                                actualScope = null,
                                reason = "云端供应商已授权就绪",
                                isAvailable = true,
                            )
                        }
                    }
                }
            }
        }
    }

    override suspend fun probeProvider(providerId: String): ProbeReport = withContext(Dispatchers.IO) {
        val auth = resolveAuthorizedCredential(providerId)
        if (auth is CredentialAuthResult.Denied) {
            return@withContext ProbeReport(
                chatOk = false,
                streamTtftMs = null,
                tokPerSec = null,
                asrCapable = false,
                errorKind = auth.errorKind,
                detail = auth.detail,
            )
        }
        val (provider, apiKey) = auth as CredentialAuthResult.Authorized
        val asrCapable = !provider.asrModelId.isNullOrBlank()
        val endpoint = "${normalizeBaseUrl(provider.baseUrl)}/chat/completions"

        val bodyJson = JSONObject().apply {
            put("model", provider.chatModelId)
            put("stream", true)
            put("max_tokens", 16)
            put(
                "messages",
                JSONArray().put(
                    JSONObject().apply {
                        put("role", "user")
                        put("content", "ping")
                    },
                ),
            )
        }

        val request = Request.Builder()
            .url(endpoint)
            .addHeader("Authorization", "Bearer $apiKey")
            .addHeader("Accept", "text/event-stream")
            .post(bodyJson.toString().toRequestBody(JSON_MEDIA_TYPE))
            .build()

        val startNs = System.nanoTime()
        try {
            httpClient.newCall(request).execute().use { response ->
                if (!response.isSuccessful) {
                    val errorKind = mapHttpStatusToErrorKind(response.code)
                    return@withContext ProbeReport(
                        chatOk = false,
                        streamTtftMs = null,
                        tokPerSec = null,
                        asrCapable = asrCapable,
                        errorKind = errorKind,
                        detail = "HTTP ${response.code}: ${response.message}",
                    )
                }

                val body = response.body ?: return@withContext ProbeReport(
                    chatOk = false,
                    streamTtftMs = null,
                    tokPerSec = null,
                    asrCapable = asrCapable,
                    errorKind = ProbeErrorKind.UNKNOWN,
                    detail = "Empty response body",
                )

                val source = body.source()
                var firstTokenNs = -1L
                var deltaCount = 0
                var charCount = 0
                var sawDone = false

                val contentType = response.header("Content-Type").orEmpty()
                if (contentType.contains("event-stream", ignoreCase = true)) {
                    while (!source.exhausted()) {
                        val line = source.readUtf8Line() ?: break
                        if (!line.startsWith("data:")) continue
                        val payload = line.removePrefix("data:").trim()
                        if (payload == "[DONE]") {
                            sawDone = true
                            break
                        }
                        if (payload.isEmpty()) continue
                        val chunk = extractSseDelta(payload)
                        if (chunk.isNotEmpty()) {
                            if (firstTokenNs < 0L) {
                                firstTokenNs = System.nanoTime()
                            }
                            deltaCount++
                            charCount += chunk.length
                        }
                    }
                } else {
                    val raw = source.readUtf8()
                    val text = extractNonStreamContent(raw)
                    if (text.isNotEmpty()) {
                        firstTokenNs = System.nanoTime()
                        deltaCount = 1
                        charCount = text.length
                    }
                }

                val endNs = System.nanoTime()
                if (firstTokenNs < 0L && !sawDone) {
                    return@withContext ProbeReport(
                        chatOk = false,
                        streamTtftMs = null,
                        tokPerSec = null,
                        asrCapable = asrCapable,
                        errorKind = ProbeErrorKind.UNKNOWN,
                        detail = "Stream ended without content",
                    )
                }

                val ttftMs = if (firstTokenNs >= 0L) {
                    ((firstTokenNs - startNs) / 1_000_000L).coerceAtLeast(0L)
                } else {
                    ((endNs - startNs) / 1_000_000L).coerceAtLeast(0L)
                }
                val genDurationSec = if (firstTokenNs >= 0L) {
                    ((endNs - firstTokenNs).toDouble() / 1_000_000_000.0).coerceAtLeast(0.001)
                } else {
                    ((endNs - startNs).toDouble() / 1_000_000_000.0).coerceAtLeast(0.001)
                }
                val estimatedTokens = if (deltaCount > 0) deltaCount.toDouble() else (charCount / 4.0)
                val tokPerSec = if (estimatedTokens > 0.0) estimatedTokens / genDurationSec else 0.0

                return@withContext ProbeReport(
                    chatOk = true,
                    streamTtftMs = ttftMs,
                    tokPerSec = tokPerSec,
                    asrCapable = asrCapable,
                    errorKind = ProbeErrorKind.NONE,
                    detail = "OK (deltas=$deltaCount, chars=$charCount)",
                )
            }
        } catch (e: SocketTimeoutException) {
            ProbeReport(
                chatOk = false,
                streamTtftMs = null,
                tokPerSec = null,
                asrCapable = asrCapable,
                errorKind = ProbeErrorKind.TIMEOUT,
                detail = e.message ?: "Request timed out",
            )
        } catch (e: UnknownHostException) {
            ProbeReport(
                chatOk = false,
                streamTtftMs = null,
                tokPerSec = null,
                asrCapable = asrCapable,
                errorKind = ProbeErrorKind.NETWORK_UNREACHABLE,
                detail = e.message ?: "Unknown host",
            )
        } catch (e: ConnectException) {
            ProbeReport(
                chatOk = false,
                streamTtftMs = null,
                tokPerSec = null,
                asrCapable = asrCapable,
                errorKind = ProbeErrorKind.NETWORK_UNREACHABLE,
                detail = e.message ?: "Connection failed",
            )
        } catch (e: IOException) {
            ProbeReport(
                chatOk = false,
                streamTtftMs = null,
                tokPerSec = null,
                asrCapable = asrCapable,
                errorKind = ProbeErrorKind.NETWORK_UNREACHABLE,
                detail = e.message ?: "I/O error",
            )
        } catch (e: Throwable) {
            ProbeReport(
                chatOk = false,
                streamTtftMs = null,
                tokPerSec = null,
                asrCapable = asrCapable,
                errorKind = ProbeErrorKind.UNKNOWN,
                detail = e.message ?: e::class.java.simpleName,
            )
        }
    }

    private fun newCredRef(providerId: String): String = "cred:$providerId:${UUID.randomUUID()}"

    companion object {
        private val JSON_MEDIA_TYPE = "application/json; charset=utf-8".toMediaType()

        val BUILTIN_PRESETS: List<ProviderConfig> = listOf(
            ProviderConfig(
                id = "deepseek",
                name = "DeepSeek",
                isBuiltinPreset = true,
                baseUrl = "https://api.deepseek.com/v1",
                authorizedBaseUrl = "https://api.deepseek.com/v1",
                credRef = null,
                chatModelId = "deepseek-chat",
                asrModelId = null,
                presetModels = listOf("deepseek-chat", "deepseek-reasoner"),
            ),
            ProviderConfig(
                id = "doubao",
                name = "豆包 / 火山方舟",
                isBuiltinPreset = true,
                baseUrl = "https://ark.cn-beijing.volces.com/api/v3",
                authorizedBaseUrl = "https://ark.cn-beijing.volces.com/api/v3",
                credRef = null,
                chatModelId = "doubao-1-5-pro-32k-250115",
                asrModelId = null,
                presetModels = listOf("doubao-1-5-pro-32k-250115", "doubao-1-5-lite-32k-250115"),
            ),
            ProviderConfig(
                id = "zhipu",
                name = "智谱 GLM",
                isBuiltinPreset = true,
                baseUrl = "https://open.bigmodel.cn/api/paas/v4",
                authorizedBaseUrl = "https://open.bigmodel.cn/api/paas/v4",
                credRef = null,
                chatModelId = "glm-4-flash",
                asrModelId = "glm-asr",
                presetModels = listOf("glm-4-flash", "glm-4-plus", "glm-4-air"),
            ),
            ProviderConfig(
                id = "minimax",
                name = "MiniMax",
                isBuiltinPreset = true,
                baseUrl = "https://api.minimax.chat/v1",
                authorizedBaseUrl = "https://api.minimax.chat/v1",
                credRef = null,
                chatModelId = "MiniMax-Text-01",
                asrModelId = null,
                presetModels = listOf("MiniMax-Text-01", "abab6.5s-chat"),
            ),
        )

        fun normalizeBaseUrl(url: String): String = url.trim().trimEnd('/')

        fun mapHttpStatusToErrorKind(code: Int): ProbeErrorKind = when (code) {
            401, 403 -> ProbeErrorKind.AUTH_FAILED
            408, 504 -> ProbeErrorKind.TIMEOUT
            else -> ProbeErrorKind.UNKNOWN
        }

        internal fun extractSseDelta(jsonPayload: String): String {
            return try {
                val obj = JSONObject(jsonPayload)
                val choices = obj.optJSONArray("choices") ?: return ""
                if (choices.length() == 0) return ""
                val first = choices.optJSONObject(0) ?: return ""
                val delta = first.optJSONObject("delta")
                if (delta != null) {
                    val content = delta.optString("content", "")
                    if (content.isNotEmpty() && content != "null") return content
                }
                val message = first.optJSONObject("message")
                if (message != null) {
                    val content = message.optString("content", "")
                    if (content.isNotEmpty() && content != "null") return content
                }
                ""
            } catch (_: Throwable) {
                ""
            }
        }

        internal fun extractNonStreamContent(rawJson: String): String = extractSseDelta(rawJson)

        fun defaultProbeHttpClient(): OkHttpClient = OkHttpClient.Builder()
            .connectTimeout(5, TimeUnit.SECONDS)
            .readTimeout(15, TimeUnit.SECONDS)
            .writeTimeout(5, TimeUnit.SECONDS)
            .build()
    }
}
