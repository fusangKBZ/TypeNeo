package com.typeneo.ai

import com.typeneo.ai.gateway.AiGatewayRoutingStore
import com.typeneo.ai.gateway.SceneModelTarget
import com.typeneo.contracts.AiScene
import com.typeneo.contracts.ProviderConfig
import com.typeneo.contracts.RouteBinding
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.security.SecureRandom
import java.util.Arrays
import java.util.Base64
import javax.crypto.AEADBadTagException
import javax.crypto.Cipher
import javax.crypto.SecretKeyFactory
import javax.crypto.spec.GCMParameterSpec
import javax.crypto.spec.PBEKeySpec
import javax.crypto.spec.SecretKeySpec

enum class AiConfigImportMode {
    MERGE,
    OVERWRITE,
}

data class ExportedAiProvider(
    val id: String,
    val name: String,
    val isBuiltinPreset: Boolean,
    val baseUrl: String,
    val authorizedBaseUrl: String?,
    val chatModelId: String,
    val asrModelId: String?,
    val presetModels: List<String>,
    val apiKey: String?,
)

data class ExportedAiRouting(
    val primaryModelOverrides: Map<AiScene, String> = emptyMap(),
    val fallbacks: Map<AiScene, SceneModelTarget> = emptyMap(),
    val askAiEffort: String = "low",
)

data class AiConfigBundle(
    val schemaVersion: Int,
    val exportedAtEpochMs: Long,
    val appVersion: String,
    val providers: List<ExportedAiProvider>,
    val bindings: Map<AiScene, RouteBinding>,
    val routing: ExportedAiRouting,
)

/**
 * Non-secret import preview shown to users before applying a `.tnaicfg` file.
 * Raw API keys are NEVER exposed here.
 */
data class AiConfigImportPreview(
    val exportedAtEpochMs: Long,
    val appVersion: String,
    val providerNames: List<String>,
    val providerCount: Int,
    val credentialCount: Int,
    val customProviderCount: Int,
    val sceneBindingCount: Int,
    val routingOverrideCount: Int,
    val fallbackCount: Int,
    val askAiEffort: String,
)

data class DecryptedAiConfigBundle(
    val bundle: AiConfigBundle,
    val preview: AiConfigImportPreview,
)

data class AiConfigImportSummary(
    val providersImported: Int,
    val credentialsImported: Int,
    val scenesBound: Int,
    val overridesApplied: Int,
    val fallbacksApplied: Int,
)

/**
 * Password-protected encrypted LLM configuration portability (`.tnaicfg`).
 *
 * Strictly separate from `.tnbak` (which guarantees zero API keys).
 *
 * Wire format (UTF-8):
 * ```
 * TNAICFG1\n
 * <canonical single-line JSON header>\n
 * <base64 ciphertext+GCM-tag>
 * ```
 * Header fields: `{ schemaVersion: 1, kdf: "PBKDF2WithHmacSHA256", iterations: 210000, saltB64, ivB64 }`.
 * AAD: `("TNAICFG1\n" + headerJson).toByteArray(Charsets.UTF_8)`.
 * Any tampering with magic, header JSON, or ciphertext fails AES-256-GCM verification.
 */
object AiConfigCryptoPortability {

    const val MAGIC_HEADER = "TNAICFG1\n"
    const val SCHEMA_VERSION = 1
    const val KDF_ALGORITHM = "PBKDF2WithHmacSHA256"
    const val DEFAULT_ITERATIONS = 210_000
    const val MIN_PASSWORD_LENGTH = 6
    const val SALT_BYTES = 16
    const val IV_BYTES = 12
    const val GCM_TAG_BITS = 128
    const val KEY_BITS = 256
    const val EXPORTS_CACHE_SUBDIR = "exports"
    const val MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024
    private const val MIN_ITERATIONS = 10_000
    private const val MAX_ITERATIONS = 2_000_000
    private const val CIPHER_TRANSFORMATION = "AES/GCM/NoPadding"

    private val secureRandom = SecureRandom()

    fun exportBundle(
        byokGateway: ByokGateway,
        routingStore: AiGatewayRoutingStore,
        appVersion: String,
        exportedAtEpochMs: Long = System.currentTimeMillis(),
    ): AiConfigBundle {
        val builtinsById = ByokGateway.BUILTIN_PRESETS.associateBy { it.id }
        val providers = buildList {
            for (p in byokGateway.listProviders()) {
                val secret = byokGateway.exportSecretFor(p.id)
                val builtin = builtinsById[p.id]
                val modifiedFromBuiltin = builtin == null ||
                    p.name != builtin.name ||
                    ByokGateway.normalizeBaseUrl(p.baseUrl) != ByokGateway.normalizeBaseUrl(builtin.baseUrl) ||
                    p.authorizedBaseUrl?.let(ByokGateway::normalizeBaseUrl) != builtin.authorizedBaseUrl?.let(ByokGateway::normalizeBaseUrl) ||
                    p.chatModelId != builtin.chatModelId ||
                    p.asrModelId != builtin.asrModelId ||
                    p.presetModels != builtin.presetModels
                if (!secret.isNullOrBlank() || !p.isBuiltinPreset || modifiedFromBuiltin) {
                    add(
                        ExportedAiProvider(
                            id = p.id,
                            name = p.name,
                            isBuiltinPreset = p.isBuiltinPreset,
                            baseUrl = ByokGateway.normalizeBaseUrl(p.baseUrl),
                            authorizedBaseUrl = p.authorizedBaseUrl?.let(ByokGateway::normalizeBaseUrl),
                            chatModelId = p.chatModelId,
                            asrModelId = p.asrModelId,
                            presetModels = p.presetModels,
                            apiKey = secret,
                        ),
                    )
                }
            }
        }

        val bindings = AiScene.entries.associateWith { byokGateway.getBinding(it) }
        val routingState = routingStore.state.value
        val routing = ExportedAiRouting(
            primaryModelOverrides = routingState.primaryModelOverrides.toMap(),
            fallbacks = routingState.fallbacks.toMap(),
            askAiEffort = routingState.askAiEffort,
        )

        return AiConfigBundle(
            schemaVersion = SCHEMA_VERSION,
            exportedAtEpochMs = exportedAtEpochMs,
            appVersion = appVersion,
            providers = providers,
            bindings = bindings,
            routing = routing,
        )
    }

    fun encrypt(
        bundle: AiConfigBundle,
        password: CharArray,
        iterations: Int = DEFAULT_ITERATIONS,
    ): Result<ByteArray> = runCatching {
        require(password.size >= MIN_PASSWORD_LENGTH) {
            "密码长度至少需要 $MIN_PASSWORD_LENGTH 位"
        }
        require(iterations in MIN_ITERATIONS..MAX_ITERATIONS) {
            "KDF 迭代次数不合法"
        }

        val pwdCopy = password.copyOf()
        val salt = ByteArray(SALT_BYTES).also { secureRandom.nextBytes(it) }
        val iv = ByteArray(IV_BYTES).also { secureRandom.nextBytes(it) }
        var derivedKey: ByteArray? = null
        var plaintext: ByteArray? = null
        try {
            val encoder = Base64.getEncoder()
            val headerJson = JSONObject()
                .put("schemaVersion", SCHEMA_VERSION)
                .put("kdf", KDF_ALGORITHM)
                .put("iterations", iterations)
                .put("saltB64", encoder.encodeToString(salt))
                .put("ivB64", encoder.encodeToString(iv))
                .toString()

            val aadBytes = (MAGIC_HEADER + headerJson).toByteArray(Charsets.UTF_8)
            derivedKey = deriveKey(pwdCopy, salt, iterations)
            val keySpec = SecretKeySpec(derivedKey, "AES")

            plaintext = serializeBundle(bundle).toByteArray(Charsets.UTF_8)
            val cipher = Cipher.getInstance(CIPHER_TRANSFORMATION)
            cipher.init(Cipher.ENCRYPT_MODE, keySpec, GCMParameterSpec(GCM_TAG_BITS, iv))
            cipher.updateAAD(aadBytes)
            val ciphertext = cipher.doFinal(plaintext)

            val envelope = buildString {
                append(MAGIC_HEADER)
                append(headerJson)
                append('\n')
                append(encoder.encodeToString(ciphertext))
            }
            envelope.toByteArray(Charsets.UTF_8)
        } finally {
            Arrays.fill(pwdCopy, '\u0000')
            derivedKey?.let { Arrays.fill(it, 0.toByte()) }
            plaintext?.let { Arrays.fill(it, 0.toByte()) }
        }
    }

    fun encrypt(
        bundle: AiConfigBundle,
        password: String,
        iterations: Int = DEFAULT_ITERATIONS,
    ): Result<ByteArray> {
        val chars = password.toCharArray()
        return try {
            encrypt(bundle, chars, iterations)
        } finally {
            Arrays.fill(chars, '\u0000')
        }
    }

    fun decryptAndPreview(
        bytes: ByteArray,
        password: CharArray,
    ): Result<DecryptedAiConfigBundle> = runCatching {
        require(password.size >= MIN_PASSWORD_LENGTH) {
            "密码长度至少需要 $MIN_PASSWORD_LENGTH 位"
        }
        require(bytes.isNotEmpty() && bytes.size <= MAX_FILE_SIZE_BYTES) {
            "文件体积无效：请确保选择的是 .tnaicfg 配置文件（不超过 10MB）"
        }
        val text = String(bytes, Charsets.UTF_8)
        require(text.startsWith(MAGIC_HEADER)) {
            "文件格式无效：不是有效的 .tnaicfg 加密配置文件"
        }
        val afterMagic = text.substring(MAGIC_HEADER.length)
        val sepIdx = afterMagic.indexOf('\n')
        require(sepIdx > 0) {
            "文件格式损坏：缺少加密头分隔符"
        }
        val headerJsonStr = afterMagic.substring(0, sepIdx)
        val ciphertextB64 = afterMagic.substring(sepIdx + 1)
            .filterNot { it == '\n' || it == '\r' || it == ' ' || it == '\t' }
        require(ciphertextB64.isNotEmpty()) {
            "文件格式损坏：密文为空"
        }

        val header = JSONObject(headerJsonStr)
        val schemaVersion = header.optInt("schemaVersion", -1)
        require(schemaVersion == SCHEMA_VERSION) {
            "不支持的配置版本：v$schemaVersion"
        }
        val kdf = header.optString("kdf", "")
        require(kdf == KDF_ALGORITHM) {
            "不支持的密钥派生算法：$kdf"
        }
        val iterations = header.optInt("iterations", -1)
        require(iterations in MIN_ITERATIONS..MAX_ITERATIONS) {
            "加密参数异常（iterations=$iterations）"
        }

        val decoder = Base64.getDecoder()
        val salt = decoder.decode(header.getString("saltB64"))
        val iv = decoder.decode(header.getString("ivB64"))
        val ciphertext = decoder.decode(ciphertextB64)
        require(salt.size == SALT_BYTES) { "加密参数异常：盐长度不正确" }
        require(iv.size == IV_BYTES) { "加密参数异常：IV 长度不正确" }
        require(ciphertext.size > GCM_TAG_BITS / 8) { "密文长度不足" }

        val pwdCopy = password.copyOf()
        var derivedKey: ByteArray? = null
        var decrypted: ByteArray? = null
        try {
            val aadBytes = (MAGIC_HEADER + headerJsonStr).toByteArray(Charsets.UTF_8)
            derivedKey = deriveKey(pwdCopy, salt, iterations)
            val keySpec = SecretKeySpec(derivedKey, "AES")

            val cipher = Cipher.getInstance(CIPHER_TRANSFORMATION)
            cipher.init(Cipher.DECRYPT_MODE, keySpec, GCMParameterSpec(GCM_TAG_BITS, iv))
            cipher.updateAAD(aadBytes)
            decrypted = try {
                cipher.doFinal(ciphertext)
            } catch (e: AEADBadTagException) {
                throw IllegalArgumentException("密码错误或文件已被篡改，无法解密", e)
            }

            val bundle = deserializeBundle(String(decrypted, Charsets.UTF_8))
            val preview = buildPreview(bundle)
            DecryptedAiConfigBundle(bundle = bundle, preview = preview)
        } finally {
            Arrays.fill(pwdCopy, '\u0000')
            derivedKey?.let { Arrays.fill(it, 0.toByte()) }
            decrypted?.let { Arrays.fill(it, 0.toByte()) }
        }
    }

    fun decryptAndPreview(
        bytes: ByteArray,
        password: String,
    ): Result<DecryptedAiConfigBundle> {
        val chars = password.toCharArray()
        return try {
            decryptAndPreview(bytes, chars)
        } finally {
            Arrays.fill(chars, '\u0000')
        }
    }

    fun applyImport(
        bundle: AiConfigBundle,
        byokGateway: ByokGateway,
        routingStore: AiGatewayRoutingStore,
        mode: AiConfigImportMode = AiConfigImportMode.MERGE,
    ): AiConfigImportSummary {
        val importProviderIds = bundle.providers.map { it.id }.toSet()
        if (mode == AiConfigImportMode.OVERWRITE) {
            byokGateway.resetForOverwriteImport(keepProviderIds = importProviderIds)
        }

        var credentialsImported = 0
        for (ep in bundle.providers) {
            val cfg = ProviderConfig(
                id = ep.id,
                name = ep.name,
                isBuiltinPreset = ep.isBuiltinPreset,
                baseUrl = ByokGateway.normalizeBaseUrl(ep.baseUrl),
                authorizedBaseUrl = ep.authorizedBaseUrl?.let(ByokGateway::normalizeBaseUrl),
                credRef = null,
                chatModelId = ep.chatModelId,
                asrModelId = ep.asrModelId?.takeIf { it.isNotBlank() },
                presetModels = ep.presetModels,
            )
            byokGateway.restoreProviderForImport(
                config = cfg,
                rawApiKey = ep.apiKey?.takeIf { it.isNotBlank() },
                overwriteMissingKey = (mode == AiConfigImportMode.OVERWRITE),
            )
            if (!ep.apiKey.isNullOrBlank()) {
                credentialsImported += 1
            }
        }

        val existingProviderIds = byokGateway.listProviders().map { it.id }.toSet()
        var scenesBound = 0
        for (scene in AiScene.entries) {
            val rawIncoming = bundle.bindings[scene]
            val incoming = if (rawIncoming is RouteBinding.Provider && rawIncoming.providerId !in existingProviderIds) {
                RouteBinding.Unconfigured
            } else {
                rawIncoming
            }
            if (mode == AiConfigImportMode.OVERWRITE) {
                val target = incoming ?: RouteBinding.Unconfigured
                byokGateway.bindScene(scene, target)
                if (target != RouteBinding.Unconfigured) scenesBound += 1
            } else if (incoming != null && incoming != RouteBinding.Unconfigured) {
                byokGateway.bindScene(scene, incoming)
                scenesBound += 1
            }
        }

        val currentRouting = routingStore.state.value
        val nextOverrides = if (mode == AiConfigImportMode.OVERWRITE) {
            bundle.routing.primaryModelOverrides
        } else {
            currentRouting.primaryModelOverrides.toMutableMap().apply {
                putAll(bundle.routing.primaryModelOverrides)
            }
        }
        val nextFallbacks = if (mode == AiConfigImportMode.OVERWRITE) {
            bundle.routing.fallbacks
        } else {
            currentRouting.fallbacks.toMutableMap().apply {
                putAll(bundle.routing.fallbacks)
            }
        }
        val nextEffort = bundle.routing.askAiEffort.ifBlank { currentRouting.askAiEffort }
        routingStore.replaceRoutingConfig(
            primaryModelOverrides = nextOverrides,
            fallbacks = nextFallbacks,
            askAiEffort = nextEffort,
            retainCachedModelProviderIds = if (mode == AiConfigImportMode.OVERWRITE) existingProviderIds else null,
        )

        return AiConfigImportSummary(
            providersImported = bundle.providers.size,
            credentialsImported = credentialsImported,
            scenesBound = scenesBound,
            overridesApplied = bundle.routing.primaryModelOverrides.size,
            fallbacksApplied = bundle.routing.fallbacks.size,
        )
    }

    /**
     * Writes an encrypted `.tnaicfg` copy into `cacheDir/exports/` (exposed via FileProvider)
     * for one-click cross-device sharing, removing older temp export files first.
     */
    fun writeTempExportFile(cacheDir: File, bytes: ByteArray, fileName: String): File {
        val exportsDir = File(cacheDir, EXPORTS_CACHE_SUBDIR).apply { mkdirs() }
        exportsDir.listFiles()?.forEach { f ->
            if (f.isFile && f.name.endsWith(".tnaicfg", ignoreCase = true)) {
                runCatching { f.delete() }
            }
        }
        val safeName = fileName.replace(Regex("[^A-Za-z0-9._-]+"), "_")
            .let { if (it.endsWith(".tnaicfg", ignoreCase = true)) it else "$it.tnaicfg" }
        return File(exportsDir, safeName).also { it.writeBytes(bytes) }
    }

    private fun deriveKey(password: CharArray, salt: ByteArray, iterations: Int): ByteArray {
        val spec = PBEKeySpec(password, salt, iterations, KEY_BITS)
        return try {
            val factory = SecretKeyFactory.getInstance(KDF_ALGORITHM)
            factory.generateSecret(spec).encoded
        } finally {
            spec.clearPassword()
        }
    }

    private fun buildPreview(bundle: AiConfigBundle): AiConfigImportPreview {
        val credCount = bundle.providers.count { !it.apiKey.isNullOrBlank() }
        val customCount = bundle.providers.count { !it.isBuiltinPreset }
        val boundCount = bundle.bindings.values.count { it != RouteBinding.Unconfigured }
        return AiConfigImportPreview(
            exportedAtEpochMs = bundle.exportedAtEpochMs,
            appVersion = bundle.appVersion,
            providerNames = bundle.providers.map { it.name },
            providerCount = bundle.providers.size,
            credentialCount = credCount,
            customProviderCount = customCount,
            sceneBindingCount = boundCount,
            routingOverrideCount = bundle.routing.primaryModelOverrides.size,
            fallbackCount = bundle.routing.fallbacks.size,
            askAiEffort = bundle.routing.askAiEffort,
        )
    }

    private fun serializeBundle(bundle: AiConfigBundle): String {
        val provArr = JSONArray()
        for (p in bundle.providers) {
            provArr.put(
                JSONObject()
                    .put("id", p.id)
                    .put("name", p.name)
                    .put("isBuiltinPreset", p.isBuiltinPreset)
                    .put("baseUrl", p.baseUrl)
                    .put("authorizedBaseUrl", p.authorizedBaseUrl ?: "")
                    .put("chatModelId", p.chatModelId)
                    .put("asrModelId", p.asrModelId ?: "")
                    .put("presetModels", JSONArray(p.presetModels))
                    .put("apiKey", p.apiKey ?: ""),
            )
        }

        val bindObj = JSONObject()
        for ((scene, binding) in bundle.bindings) {
            val entry = when (binding) {
                RouteBinding.Unconfigured -> JSONObject().put("kind", "unconfigured")
                RouteBinding.OfflineOnly -> JSONObject().put("kind", "offline")
                RouteBinding.SystemNativeAsr -> JSONObject().put("kind", "system_asr")
                is RouteBinding.Provider -> JSONObject()
                    .put("kind", "provider")
                    .put("providerId", binding.providerId)
            }
            bindObj.put(scene.name, entry)
        }

        val overridesObj = JSONObject()
        bundle.routing.primaryModelOverrides.forEach { (scene, modelId) ->
            overridesObj.put(scene.name, modelId)
        }

        val fallbacksObj = JSONObject()
        bundle.routing.fallbacks.forEach { (scene, target) ->
            fallbacksObj.put(
                scene.name,
                JSONObject()
                    .put("providerId", target.providerId)
                    .put("modelId", target.modelId),
            )
        }

        val routingObj = JSONObject()
            .put("primaryModelOverrides", overridesObj)
            .put("fallbacks", fallbacksObj)
            .put("askAiEffort", bundle.routing.askAiEffort)

        return JSONObject()
            .put("schemaVersion", bundle.schemaVersion)
            .put("exportedAtEpochMs", bundle.exportedAtEpochMs)
            .put("appVersion", bundle.appVersion)
            .put("providers", provArr)
            .put("bindings", bindObj)
            .put("routing", routingObj)
            .toString()
    }

    private fun deserializeBundle(rawJson: String): AiConfigBundle {
        val root = JSONObject(rawJson)
        val schemaVersion = root.optInt("schemaVersion", SCHEMA_VERSION)
        val exportedAt = root.optLong("exportedAtEpochMs", 0L)
        val appVersion = root.optString("appVersion", "")

        val provArr = root.optJSONArray("providers") ?: JSONArray()
        val providers = buildList(provArr.length()) {
            for (i in 0 until provArr.length()) {
                val o = provArr.optJSONObject(i) ?: continue
                val id = o.optString("id", "").trim()
                if (id.isEmpty()) continue
                val presetsArr = o.optJSONArray("presetModels") ?: JSONArray()
                val presets = buildList(presetsArr.length()) {
                    for (j in 0 until presetsArr.length()) {
                        val m = presetsArr.optString(j, "").trim()
                        if (m.isNotEmpty()) add(m)
                    }
                }
                add(
                    ExportedAiProvider(
                        id = id,
                        name = o.optString("name", id),
                        isBuiltinPreset = o.optBoolean("isBuiltinPreset", false),
                        baseUrl = o.optString("baseUrl", ""),
                        authorizedBaseUrl = o.optString("authorizedBaseUrl", "").takeIf { it.isNotBlank() },
                        chatModelId = o.optString("chatModelId", ""),
                        asrModelId = o.optString("asrModelId", "").takeIf { it.isNotBlank() },
                        presetModels = presets,
                        apiKey = o.optString("apiKey", "").takeIf { it.isNotBlank() },
                    ),
                )
            }
        }

        val bindObj = root.optJSONObject("bindings") ?: JSONObject()
        val bindings = mutableMapOf<AiScene, RouteBinding>()
        for (scene in AiScene.entries) {
            val entry = bindObj.optJSONObject(scene.name) ?: continue
            val kind = entry.optString("kind", "")
            bindings[scene] = when (kind) {
                "offline" -> RouteBinding.OfflineOnly
                "system_asr" -> RouteBinding.SystemNativeAsr
                "provider" -> {
                    val pid = entry.optString("providerId", "").trim()
                    if (pid.isNotEmpty()) RouteBinding.Provider(pid) else RouteBinding.Unconfigured
                }
                else -> RouteBinding.Unconfigured
            }
        }

        val routingObj = root.optJSONObject("routing") ?: JSONObject()
        val overrides = mutableMapOf<AiScene, String>()
        routingObj.optJSONObject("primaryModelOverrides")?.let { obj ->
            for (scene in AiScene.entries) {
                val modelId = obj.optString(scene.name, "").trim()
                if (modelId.isNotEmpty()) overrides[scene] = modelId
            }
        }
        val fallbacks = mutableMapOf<AiScene, SceneModelTarget>()
        routingObj.optJSONObject("fallbacks")?.let { obj ->
            for (scene in AiScene.entries) {
                val fb = obj.optJSONObject(scene.name) ?: continue
                val pid = fb.optString("providerId", "").trim()
                val mid = fb.optString("modelId", "").trim()
                if (pid.isNotEmpty()) fallbacks[scene] = SceneModelTarget(pid, mid)
            }
        }
        val askAiEffort = routingObj.optString("askAiEffort", "low").ifBlank { "low" }

        return AiConfigBundle(
            schemaVersion = schemaVersion,
            exportedAtEpochMs = exportedAt,
            appVersion = appVersion,
            providers = providers,
            bindings = bindings,
            routing = ExportedAiRouting(
                primaryModelOverrides = overrides,
                fallbacks = fallbacks,
                askAiEffort = askAiEffort,
            ),
        )
    }
}
