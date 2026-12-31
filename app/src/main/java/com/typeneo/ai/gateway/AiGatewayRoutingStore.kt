package com.typeneo.ai.gateway

import com.typeneo.contracts.AiScene
import com.typeneo.contracts.ByokGatewayPort
import com.typeneo.contracts.ProviderConfig
import com.typeneo.contracts.RouteBinding
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

data class SceneModelTarget(
    val providerId: String,
    val modelId: String,
)

data class AiGatewayRoutingState(
    val primaryModelOverrides: Map<AiScene, String> = emptyMap(),
    val fallbacks: Map<AiScene, SceneModelTarget> = emptyMap(),
    val askAiEffort: String = "low",
    val cachedModels: Map<String, List<ModelOption>> = emptyMap(),
)

/**
 * Atomic JSON store for per-scene model overrides, fallback routing targets, Ask AI effort,
 * and cached `/models` catalogs.
 *
 * Security invariant: NEVER stores any API key or credential reference.
 */
class AiGatewayRoutingStore(
    private val file: File? = null,
) {
    private val lock = Any()
    private val _state = MutableStateFlow(loadFromDisk(file))
    val state: StateFlow<AiGatewayRoutingState> = _state.asStateFlow()

    fun setPrimaryModelOverride(scene: AiScene, modelId: String?) {
        synchronized(lock) {
            val cleaned = modelId?.trim()?.takeIf { it.isNotEmpty() }
            val nextMap = _state.value.primaryModelOverrides.toMutableMap()
            if (cleaned == null) {
                nextMap.remove(scene)
            } else {
                nextMap[scene] = cleaned
            }
            updateLocked(_state.value.copy(primaryModelOverrides = nextMap))
        }
    }

    fun getPrimaryModelOverride(scene: AiScene): String? =
        _state.value.primaryModelOverrides[scene]?.takeIf { it.isNotBlank() }

    fun resolvePrimaryModel(scene: AiScene, provider: ProviderConfig): String {
        val override = _state.value.primaryModelOverrides[scene]?.trim()?.takeIf { it.isNotEmpty() }
        if (override != null) return override
        return if (scene == AiScene.ONLINE_ASR) {
            provider.asrModelId.orEmpty()
        } else {
            provider.chatModelId
        }
    }

    fun setFallback(scene: AiScene, target: SceneModelTarget?) {
        synchronized(lock) {
            val nextMap = _state.value.fallbacks.toMutableMap()
            if (target == null || target.providerId.isBlank()) {
                nextMap.remove(scene)
            } else {
                nextMap[scene] = target.copy(
                    providerId = target.providerId.trim(),
                    modelId = target.modelId.trim(),
                )
            }
            updateLocked(_state.value.copy(fallbacks = nextMap))
        }
    }

    fun getFallback(scene: AiScene): SceneModelTarget? =
        _state.value.fallbacks[scene]?.takeIf { it.providerId.isNotBlank() }

    fun setAskAiEffort(effort: String) {
        synchronized(lock) {
            val valid = if (effort in AiGatewayCatalog.EFFORT_OPTIONS) effort else "low"
            updateLocked(_state.value.copy(askAiEffort = valid))
        }
    }

    fun askAiEffort(): String = _state.value.askAiEffort

    /**
     * Atomically replaces primary model overrides, fallback targets, and Ask AI reasoning effort
     * (used by `.tnaicfg` encrypted portability import).
     */
    fun replaceRoutingConfig(
        primaryModelOverrides: Map<AiScene, String>,
        fallbacks: Map<AiScene, SceneModelTarget>,
        askAiEffort: String,
        retainCachedModelProviderIds: Set<String>? = null,
    ) {
        synchronized(lock) {
            val cleanOverrides = primaryModelOverrides
                .mapNotNull { (scene, modelId) ->
                    val cleaned = modelId.trim()
                    if (cleaned.isNotEmpty()) scene to cleaned else null
                }
                .toMap()
            val cleanFallbacks = fallbacks
                .mapNotNull { (scene, target) ->
                    val pid = target.providerId.trim()
                    if (pid.isNotEmpty()) scene to SceneModelTarget(pid, target.modelId.trim()) else null
                }
                .toMap()
            val validEffort = if (askAiEffort in AiGatewayCatalog.EFFORT_OPTIONS) askAiEffort else "low"
            val nextCachedModels = if (retainCachedModelProviderIds != null) {
                _state.value.cachedModels.filterKeys { it in retainCachedModelProviderIds }
            } else {
                _state.value.cachedModels
            }
            updateLocked(
                _state.value.copy(
                    primaryModelOverrides = cleanOverrides,
                    fallbacks = cleanFallbacks,
                    askAiEffort = validEffort,
                    cachedModels = nextCachedModels,
                ),
            )
        }
    }

    fun cacheFetchedModels(providerId: String, models: List<ModelOption>) {
        synchronized(lock) {
            val deduped = linkedMapOf<String, ModelOption>()
            models.forEach { m ->
                val id = m.id.trim()
                if (id.isNotEmpty() && !deduped.containsKey(id)) {
                    deduped[id] = m.copy(id = id, providerId = providerId)
                }
            }
            val nextCache = _state.value.cachedModels.toMutableMap()
            nextCache[providerId] = deduped.values.toList()
            updateLocked(_state.value.copy(cachedModels = nextCache))
        }
    }

    fun getAvailableModels(providerId: String, capability: ModelCapability? = null): List<ModelOption> {
        val merged = linkedMapOf<String, ModelOption>()
        AiGatewayCatalog.presetModelsFor(providerId).forEach { opt ->
            merged[opt.id] = opt
        }
        _state.value.cachedModels[providerId].orEmpty().forEach { opt ->
            if (!merged.containsKey(opt.id)) {
                merged[opt.id] = opt
            }
        }
        val list = merged.values.toList()
        return if (capability == null) list else list.filter { it.capability == capability }
    }

    fun cachedModelCount(providerId: String): Int =
        _state.value.cachedModels[providerId]?.size ?: 0

    fun onProviderDeleted(providerId: String) {
        synchronized(lock) {
            val nextFallbacks = _state.value.fallbacks.filterValues { it.providerId != providerId }
            val nextCache = _state.value.cachedModels.toMutableMap().apply { remove(providerId) }
            updateLocked(
                _state.value.copy(
                    fallbacks = nextFallbacks,
                    cachedModels = nextCache,
                ),
            )
        }
    }

    /**
     * Applies the recommended 3-slot primary/fallback strategy without touching any stored API keys
     * or custom endpoints.
     */
    fun applyRecommendedRouting(gateway: ByokGatewayPort) {
        gateway.bindScene(AiScene.ONLINE_ASR, RouteBinding.Provider("siliconflow"))
        gateway.bindScene(AiScene.VOICE_POST_PROCESS, RouteBinding.Provider("antdigital"))
        gateway.bindScene(AiScene.THINK_REWRITE_ASK, RouteBinding.Provider("minimax"))
        synchronized(lock) {
            val nextOverrides = _state.value.primaryModelOverrides.toMutableMap().apply {
                put(AiScene.ONLINE_ASR, "FunAudioLLM/SenseVoiceSmall")
                put(AiScene.VOICE_POST_PROCESS, "DeepSeek-V4.1-Flash")
                put(AiScene.THINK_REWRITE_ASK, "MiniMax-M4-Highspeed")
            }
            val nextFallbacks = _state.value.fallbacks.toMutableMap().apply {
                put(AiScene.ONLINE_ASR, SceneModelTarget("minimax", "asr-1.0"))
                put(AiScene.VOICE_POST_PROCESS, SceneModelTarget("minimax", "DeepSeek-Flash"))
                put(AiScene.THINK_REWRITE_ASK, SceneModelTarget("antdigital", "DeepSeek-V4.1-Flash"))
            }
            updateLocked(
                _state.value.copy(
                    primaryModelOverrides = nextOverrides,
                    fallbacks = nextFallbacks,
                    askAiEffort = "low",
                ),
            )
        }
    }

    private fun updateLocked(next: AiGatewayRoutingState) {
        _state.value = next
        file?.let { persistAtomically(it, next) }
    }

    companion object {
        const val FILE_NAME = "ai_gateway_routing.json"
        const val OFFLINE_ASR_FALLBACK_PROVIDER_ID = "__offline_sensevoice__"
        const val OFFLINE_ASR_MODEL_LABEL = "SenseVoice-Small INT8"

        fun isOfflineAsrFallback(target: SceneModelTarget?): Boolean =
            target?.providerId == OFFLINE_ASR_FALLBACK_PROVIDER_ID

        private fun loadFromDisk(file: File?): AiGatewayRoutingState {
            if (file == null || !file.isFile) return AiGatewayRoutingState()
            return runCatching {
                val root = JSONObject(file.readText(Charsets.UTF_8))

                val overrides = mutableMapOf<AiScene, String>()
                root.optJSONObject("primary_model_overrides")?.let { obj ->
                    AiScene.entries.forEach { scene ->
                        val v = obj.optString(scene.name, "").trim()
                        if (v.isNotEmpty()) overrides[scene] = v
                    }
                }

                val fallbacks = mutableMapOf<AiScene, SceneModelTarget>()
                root.optJSONObject("fallbacks")?.let { obj ->
                    AiScene.entries.forEach { scene ->
                        val fbObj = obj.optJSONObject(scene.name) ?: return@forEach
                        val pid = fbObj.optString("provider_id", "").trim()
                        val mid = fbObj.optString("model_id", "").trim()
                        if (pid.isNotEmpty()) {
                            fallbacks[scene] = SceneModelTarget(pid, mid)
                        }
                    }
                }

                val rawEffort = root.optString("ask_ai_effort", "low")
                val effort = if (rawEffort in AiGatewayCatalog.EFFORT_OPTIONS) rawEffort else "low"

                val cached = mutableMapOf<String, List<ModelOption>>()
                root.optJSONObject("cached_models")?.let { obj ->
                    val keys = obj.keys()
                    while (keys.hasNext()) {
                        val pid = keys.next()
                        val arr = obj.optJSONArray(pid) ?: continue
                        val list = mutableListOf<ModelOption>()
                        for (i in 0 until arr.length()) {
                            val m = arr.optJSONObject(i) ?: continue
                            val id = m.optString("id", "").trim()
                            if (id.isEmpty()) continue
                            val cap = runCatching {
                                ModelCapability.valueOf(m.optString("capability", "CHAT"))
                            }.getOrDefault(ModelCapability.CHAT)
                            val policy = runCatching {
                                ThinkingPolicy.valueOf(m.optString("thinking_policy", "NONE"))
                            }.getOrDefault(ThinkingPolicy.NONE)
                            list.add(
                                ModelOption(
                                    id = id,
                                    displayName = m.optString("display_name", id).ifBlank { id },
                                    providerId = pid,
                                    capability = cap,
                                    thinkingPolicy = policy,
                                    defaultEffort = m.optString("default_effort", "").takeIf { it.isNotBlank() },
                                    tag = m.optString("tag", ""),
                                ),
                            )
                        }
                        if (list.isNotEmpty()) cached[pid] = list
                    }
                }

                AiGatewayRoutingState(
                    primaryModelOverrides = overrides,
                    fallbacks = fallbacks,
                    askAiEffort = effort,
                    cachedModels = cached,
                )
            }.getOrElse { AiGatewayRoutingState() }
        }

        private fun persistAtomically(file: File, state: AiGatewayRoutingState) {
            runCatching {
                file.parentFile?.mkdirs()
                val root = JSONObject().apply {
                    put(
                        "primary_model_overrides",
                        JSONObject().apply {
                            state.primaryModelOverrides.forEach { (scene, modelId) ->
                                put(scene.name, modelId)
                            }
                        },
                    )
                    put(
                        "fallbacks",
                        JSONObject().apply {
                            state.fallbacks.forEach { (scene, target) ->
                                put(
                                    scene.name,
                                    JSONObject()
                                        .put("provider_id", target.providerId)
                                        .put("model_id", target.modelId),
                                )
                            }
                        },
                    )
                    put("ask_ai_effort", state.askAiEffort)
                    put(
                        "cached_models",
                        JSONObject().apply {
                            state.cachedModels.forEach { (pid, list) ->
                                val arr = JSONArray()
                                list.forEach { m ->
                                    arr.put(
                                        JSONObject()
                                            .put("id", m.id)
                                            .put("display_name", m.displayName)
                                            .put("capability", m.capability.name)
                                            .put("thinking_policy", m.thinkingPolicy.name)
                                            .apply {
                                                m.defaultEffort?.let { put("default_effort", it) }
                                                if (m.tag.isNotEmpty()) put("tag", m.tag)
                                            },
                                    )
                                }
                                put(pid, arr)
                            }
                        },
                    )
                }
                val tmp = File(file.parentFile, "${file.name}.tmp")
                tmp.writeText(root.toString(2), Charsets.UTF_8)
                if (file.exists()) file.delete()
                tmp.renameTo(file)
            }
        }
    }
}
