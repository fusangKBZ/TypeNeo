package com.typeneo.ai.gateway

import org.json.JSONObject

enum class ModelCapability {
    ASR,
    CHAT,
}

/**
 * Per-model thinking parameter isolation policy:
 * - [CAN_DISABLE]: supports explicit `thinking: {"type": "disabled"}` (e.g. DeepSeek-Flash, MiniMax-M3)
 * - [ADAPTIVE_ONLY]: always-on adaptive thinking; NEVER pass `disabled` or `reasoning_effort="none"`
 *   (e.g. MiniMax-M4 / M4-Highspeed / M3.1-Flash)
 * - [NONE]: standard non-thinking model; do not inject thinking fields
 */
enum class ThinkingPolicy {
    CAN_DISABLE,
    ADAPTIVE_ONLY,
    NONE,
}

data class ModelOption(
    val id: String,
    val displayName: String,
    val providerId: String,
    val capability: ModelCapability,
    val thinkingPolicy: ThinkingPolicy = ThinkingPolicy.NONE,
    val defaultEffort: String? = null,
    val tag: String = "",
)

data class ProviderCatalogMeta(
    val providerId: String,
    val displayName: String,
    val defaultBaseUrl: String,
    val modelsPath: String?,
    val asrPath: String?,
    val asrSendsModelField: Boolean = true,
    val keyConsoleUrl: String = "",
    val priorityOrder: Int = 100,
    val presetModels: List<ModelOption>,
)

object AiGatewayCatalog {

    val EFFORT_OPTIONS: List<String> = listOf("low", "high", "max")

    val PROVIDERS: Map<String, ProviderCatalogMeta> = linkedMapOf(
        "siliconflow" to ProviderCatalogMeta(
            providerId = "siliconflow",
            displayName = "硅基流动 SenseVoice",
            defaultBaseUrl = "https://api.siliconflow.cn/v1",
            modelsPath = "/models",
            asrPath = "/audio/transcriptions",
            asrSendsModelField = true,
            keyConsoleUrl = "https://cloud.siliconflow.cn/account/ak",
            priorityOrder = 1,
            presetModels = listOf(
                ModelOption(
                    id = "FunAudioLLM/SenseVoiceSmall",
                    displayName = "SenseVoiceSmall（推荐 · 免费/极低价）",
                    providerId = "siliconflow",
                    capability = ModelCapability.ASR,
                    tag = "主力ASR",
                ),
                ModelOption(
                    id = "TeleAI/TeleSpeechASR",
                    displayName = "TeleSpeechASR（中文语音备选）",
                    providerId = "siliconflow",
                    capability = ModelCapability.ASR,
                    tag = "备选ASR",
                ),
                ModelOption(
                    id = "Qwen/Qwen3-8B",
                    displayName = "Qwen3-8B（免费轻量）",
                    providerId = "siliconflow",
                    capability = ModelCapability.CHAT,
                    thinkingPolicy = ThinkingPolicy.NONE,
                    tag = "免费",
                ),
                ModelOption(
                    id = "THUDM/glm-4-9b-chat",
                    displayName = "GLM-4-9B-Chat（轻量快响应）",
                    providerId = "siliconflow",
                    capability = ModelCapability.CHAT,
                    thinkingPolicy = ThinkingPolicy.NONE,
                    tag = "轻量",
                ),
                ModelOption(
                    id = "Qwen/Qwen3.8-27B",
                    displayName = "Qwen3.8-27B",
                    providerId = "siliconflow",
                    capability = ModelCapability.CHAT,
                    thinkingPolicy = ThinkingPolicy.NONE,
                ),
                ModelOption(
                    id = "deepseek-ai/DeepSeek-V3.1-Terminus",
                    displayName = "DeepSeek-V3.1-Terminus",
                    providerId = "siliconflow",
                    capability = ModelCapability.CHAT,
                    thinkingPolicy = ThinkingPolicy.NONE,
                ),
                ModelOption(
                    id = "Qwen/Qwen2.5-7B-Instruct",
                    displayName = "Qwen2.5-7B-Instruct",
                    providerId = "siliconflow",
                    capability = ModelCapability.CHAT,
                    thinkingPolicy = ThinkingPolicy.NONE,
                ),
                ModelOption(
                    id = "deepseek-ai/DeepSeek-V3",
                    displayName = "DeepSeek-V3",
                    providerId = "siliconflow",
                    capability = ModelCapability.CHAT,
                    thinkingPolicy = ThinkingPolicy.NONE,
                ),
            ),
        ),
        "antdigital" to ProviderCatalogMeta(
            providerId = "antdigital",
            displayName = "蚂蚁数科 DTMaaS",
            defaultBaseUrl = "https://maas-api.antdigital.com/v1",
            modelsPath = "/models",
            asrPath = null,
            asrSendsModelField = false,
            keyConsoleUrl = "https://maas.antdigital.com/console/apiKey",
            priorityOrder = 2,
            presetModels = listOf(
                ModelOption(
                    id = "DeepSeek-V4.1-Flash",
                    displayName = "DeepSeek-V4.1-Flash（快模型 · 消耗积分）",
                    providerId = "antdigital",
                    capability = ModelCapability.CHAT,
                    thinkingPolicy = ThinkingPolicy.CAN_DISABLE,
                    tag = "推荐润色",
                ),
                ModelOption(
                    id = "lingdt-3.0-flash",
                    displayName = "LingDT 3.0 Flash（蚂蚁百灵快模型）",
                    providerId = "antdigital",
                    capability = ModelCapability.CHAT,
                    thinkingPolicy = ThinkingPolicy.NONE,
                    tag = "轻量",
                ),
            ),
        ),
        "minimax" to ProviderCatalogMeta(
            providerId = "minimax",
            displayName = "MiniMax",
            defaultBaseUrl = "https://api.minimaxi.com/v1",
            modelsPath = null,
            asrPath = "/speech_to_text",
            asrSendsModelField = true,
            keyConsoleUrl = "https://platform.minimax.cn/user-center/basic-information/interface-key",
            priorityOrder = 3,
            presetModels = listOf(
                ModelOption(
                    id = "asr-1.0",
                    displayName = "MiniMax asr-1.0（多语种混合自动识别）",
                    providerId = "minimax",
                    capability = ModelCapability.ASR,
                    tag = "备选ASR",
                ),
                ModelOption(
                    id = "MiniMax-M4-Highspeed",
                    displayName = "MiniMax-M4-Highspeed（按量独享 2~3x 极速旗舰）",
                    providerId = "minimax",
                    capability = ModelCapability.CHAT,
                    thinkingPolicy = ThinkingPolicy.ADAPTIVE_ONLY,
                    defaultEffort = "low",
                    tag = "Ask AI 首选",
                ),
                ModelOption(
                    id = "DeepSeek-Flash",
                    displayName = "DeepSeek-Flash（三方 V4.1 Flash · 可关思考）",
                    providerId = "minimax",
                    capability = ModelCapability.CHAT,
                    thinkingPolicy = ThinkingPolicy.CAN_DISABLE,
                    tag = "低延迟润色",
                ),
                ModelOption(
                    id = "MiniMax-M4",
                    displayName = "MiniMax-M4（2.74T 旗舰）",
                    providerId = "minimax",
                    capability = ModelCapability.CHAT,
                    thinkingPolicy = ThinkingPolicy.ADAPTIVE_ONLY,
                    defaultEffort = "low",
                ),
                ModelOption(
                    id = "MiniMax-M3.1-Flash",
                    displayName = "MiniMax-M3.1-Flash（原生多模态）",
                    providerId = "minimax",
                    capability = ModelCapability.CHAT,
                    thinkingPolicy = ThinkingPolicy.ADAPTIVE_ONLY,
                    defaultEffort = "low",
                ),
                ModelOption(
                    id = "MiniMax-M3",
                    displayName = "MiniMax-M3（支持关闭思考）",
                    providerId = "minimax",
                    capability = ModelCapability.CHAT,
                    thinkingPolicy = ThinkingPolicy.CAN_DISABLE,
                ),
                ModelOption(
                    id = "MiniMax-M2.5",
                    displayName = "MiniMax-M2.5",
                    providerId = "minimax",
                    capability = ModelCapability.CHAT,
                    thinkingPolicy = ThinkingPolicy.NONE,
                ),
                ModelOption(
                    id = "MiniMax-M2.5-highspeed",
                    displayName = "MiniMax-M2.5-highspeed",
                    providerId = "minimax",
                    capability = ModelCapability.CHAT,
                    thinkingPolicy = ThinkingPolicy.NONE,
                ),
            ),
        ),
        "deepseek" to ProviderCatalogMeta(
            providerId = "deepseek",
            displayName = "DeepSeek",
            defaultBaseUrl = "https://api.deepseek.com/v1",
            modelsPath = "/models",
            asrPath = "/v1/tools/asr",
            asrSendsModelField = false,
            keyConsoleUrl = "https://platform.deepseek.com/api_keys",
            priorityOrder = 4,
            presetModels = listOf(
                ModelOption(
                    id = "deepseek-asr",
                    displayName = "DeepSeek 官方 ASR（21语种自动识别）",
                    providerId = "deepseek",
                    capability = ModelCapability.ASR,
                    tag = "21语种",
                ),
                ModelOption(
                    id = "deepseek-flash",
                    displayName = "deepseek-flash（V4.1 Flash · 可关思考）",
                    providerId = "deepseek",
                    capability = ModelCapability.CHAT,
                    thinkingPolicy = ThinkingPolicy.CAN_DISABLE,
                    tag = "快响应",
                ),
                ModelOption(
                    id = "deepseek-v4-pro",
                    displayName = "deepseek-v4-pro（强推理旗舰）",
                    providerId = "deepseek",
                    capability = ModelCapability.CHAT,
                    thinkingPolicy = ThinkingPolicy.CAN_DISABLE,
                    defaultEffort = "high",
                ),
                ModelOption(
                    id = "deepseek-chat",
                    displayName = "deepseek-chat",
                    providerId = "deepseek",
                    capability = ModelCapability.CHAT,
                    thinkingPolicy = ThinkingPolicy.NONE,
                ),
                ModelOption(
                    id = "deepseek-reasoner",
                    displayName = "deepseek-reasoner",
                    providerId = "deepseek",
                    capability = ModelCapability.CHAT,
                    thinkingPolicy = ThinkingPolicy.NONE,
                ),
            ),
        ),
        "dashscope" to ProviderCatalogMeta(
            providerId = "dashscope",
            displayName = "阿里云百炼 Qwen3-ASR",
            defaultBaseUrl = "https://dashscope.aliyuncs.com/compatible-mode/v1",
            modelsPath = "/models",
            asrPath = null,
            asrSendsModelField = false,
            priorityOrder = 5,
            presetModels = listOf(
                ModelOption(
                    id = "qwen3-asr-flash",
                    displayName = "qwen3-asr-flash",
                    providerId = "dashscope",
                    capability = ModelCapability.ASR,
                ),
                ModelOption(
                    id = "qwen-plus",
                    displayName = "qwen-plus",
                    providerId = "dashscope",
                    capability = ModelCapability.CHAT,
                ),
                ModelOption(
                    id = "qwen-turbo",
                    displayName = "qwen-turbo",
                    providerId = "dashscope",
                    capability = ModelCapability.CHAT,
                ),
                ModelOption(
                    id = "qwen-max",
                    displayName = "qwen-max",
                    providerId = "dashscope",
                    capability = ModelCapability.CHAT,
                ),
            ),
        ),
        "doubao" to ProviderCatalogMeta(
            providerId = "doubao",
            displayName = "豆包 / 火山方舟",
            defaultBaseUrl = "https://ark.cn-beijing.volces.com/api/v3",
            modelsPath = "/models",
            asrPath = null,
            asrSendsModelField = false,
            priorityOrder = 6,
            presetModels = listOf(
                ModelOption(
                    id = "doubao-1-5-pro-32k-250115",
                    displayName = "doubao-1-5-pro-32k-250115",
                    providerId = "doubao",
                    capability = ModelCapability.CHAT,
                ),
                ModelOption(
                    id = "doubao-1-5-lite-32k-250115",
                    displayName = "doubao-1-5-lite-32k-250115",
                    providerId = "doubao",
                    capability = ModelCapability.CHAT,
                ),
            ),
        ),
        "doubao_asr" to ProviderCatalogMeta(
            providerId = "doubao_asr",
            displayName = "火山豆包语音 ASR",
            defaultBaseUrl = "https://openspeech.bytedance.com/api/v3/auc/bigmodel",
            modelsPath = null,
            asrPath = "/recognize/flash",
            asrSendsModelField = false,
            priorityOrder = 7,
            presetModels = listOf(
                ModelOption(
                    id = "seed-asr-realtime-2.5-261225",
                    displayName = "豆包实时语音 2.5（默认推荐 · JSON 流式 + 声纹 + 主讲降噪）",
                    providerId = "doubao_asr",
                    capability = ModelCapability.ASR,
                    tag = "默认推荐",
                ),
                ModelOption(
                    id = "seed-asr-realtime-2.0",
                    displayName = "豆包实时语音 2.0（标准 JSON 流式 + 声纹）",
                    providerId = "doubao_asr",
                    capability = ModelCapability.ASR,
                ),
                ModelOption(
                    id = "volc.seedasr.sauc.duration",
                    displayName = "豆包流式 SAUC 2.0（按时长 · 二进制流式 + 声纹）",
                    providerId = "doubao_asr",
                    capability = ModelCapability.ASR,
                ),
                ModelOption(
                    id = "volc.seedasr.sauc.concurrent",
                    displayName = "豆包流式 SAUC 2.0（按并发 · 二进制流式 + 声纹）",
                    providerId = "doubao_asr",
                    capability = ModelCapability.ASR,
                ),
                ModelOption(
                    id = "volc.bigasr.sauc.duration",
                    displayName = "豆包流式 SAUC 1.0（按时长 · 兼容旧版）",
                    providerId = "doubao_asr",
                    capability = ModelCapability.ASR,
                ),
                ModelOption(
                    id = "volc.bigasr.auc_turbo",
                    displayName = "豆包极速版 Flash（HTTP 整段提交）",
                    providerId = "doubao_asr",
                    capability = ModelCapability.ASR,
                ),
            ),
        ),
        "xfyun_asr" to ProviderCatalogMeta(
            providerId = "xfyun_asr",
            displayName = "讯飞实时转写大模型",
            defaultBaseUrl = "https://office-api-ast-dx.iflyaisol.com/ast/communicate/v1",
            modelsPath = null,
            asrPath = null,
            asrSendsModelField = false,
            priorityOrder = 8,
            presetModels = listOf(
                ModelOption(
                    id = "rtasr-llm-autodialect",
                    displayName = "rtasr-llm-autodialect（默认推荐 · 中英 + 202 种方言免切 + 角色分离）",
                    providerId = "xfyun_asr",
                    capability = ModelCapability.ASR,
                    tag = "默认推荐",
                ),
                ModelOption(
                    id = "rtasr-llm-autominor",
                    displayName = "rtasr-llm-autominor（多语种免切 + 角色分离）",
                    providerId = "xfyun_asr",
                    capability = ModelCapability.ASR,
                ),
            ),
        ),
        "zhipu" to ProviderCatalogMeta(
            providerId = "zhipu",
            displayName = "智谱 GLM",
            defaultBaseUrl = "https://open.bigmodel.cn/api/paas/v4",
            modelsPath = "/models",
            asrPath = "/audio/transcriptions",
            asrSendsModelField = true,
            priorityOrder = 9,
            presetModels = listOf(
                ModelOption(
                    id = "glm-asr",
                    displayName = "glm-asr",
                    providerId = "zhipu",
                    capability = ModelCapability.ASR,
                ),
                ModelOption(
                    id = "glm-4-flash",
                    displayName = "glm-4-flash",
                    providerId = "zhipu",
                    capability = ModelCapability.CHAT,
                ),
                ModelOption(
                    id = "glm-4-plus",
                    displayName = "glm-4-plus",
                    providerId = "zhipu",
                    capability = ModelCapability.CHAT,
                ),
                ModelOption(
                    id = "glm-4-air",
                    displayName = "glm-4-air",
                    providerId = "zhipu",
                    capability = ModelCapability.CHAT,
                ),
            ),
        ),
    )

    fun inferThinkingPolicy(providerId: String, modelId: String): ThinkingPolicy {
        PROVIDERS[providerId]?.presetModels?.firstOrNull { it.id == modelId }?.let {
            return it.thinkingPolicy
        }
        val lower = modelId.lowercase()
        return when {
            providerId == "minimax" && (lower.startsWith("minimax-m4") || lower.contains("m3.1-flash")) ->
                ThinkingPolicy.ADAPTIVE_ONLY
            lower.contains("deepseek-flash") || lower.contains("deepseek-v4") || lower == "minimax-m3" ->
                ThinkingPolicy.CAN_DISABLE
            else -> ThinkingPolicy.NONE
        }
    }

    fun applyThinkingParameters(
        body: JSONObject,
        providerId: String,
        modelId: String,
        preferDisableThinking: Boolean,
        reasoningEffort: String? = null,
        temperature: Double? = null,
    ) {
        temperature?.let { body.put("temperature", it) }
        when (inferThinkingPolicy(providerId, modelId)) {
            ThinkingPolicy.CAN_DISABLE -> {
                if (preferDisableThinking) {
                    body.put("thinking", JSONObject().put("type", "disabled"))
                } else {
                    body.put("thinking", JSONObject().put("type", "enabled"))
                    if (!reasoningEffort.isNullOrBlank() && reasoningEffort != "none") {
                        body.put("reasoning_effort", reasoningEffort)
                    }
                }
            }

            ThinkingPolicy.ADAPTIVE_ONLY -> {
                // Strict guard: NEVER emit thinking.disabled or reasoning_effort="none".
                val safeEffort = reasoningEffort?.takeIf { it.isNotBlank() && it != "none" } ?: "low"
                body.put("reasoning_effort", safeEffort)
            }

            ThinkingPolicy.NONE -> Unit
        }
    }

    fun modelsPathFor(providerId: String): String? {
        val meta = PROVIDERS[providerId] ?: return "/models"
        return meta.modelsPath
    }

    fun presetModelsFor(providerId: String, capability: ModelCapability? = null): List<ModelOption> {
        val all = PROVIDERS[providerId]?.presetModels.orEmpty()
        return if (capability == null) all else all.filter { it.capability == capability }
    }

    fun chatPresetIdsFor(providerId: String): List<String> =
        presetModelsFor(providerId, ModelCapability.CHAT).map { it.id }

    fun asrPresetIdsFor(providerId: String): List<String> =
        presetModelsFor(providerId, ModelCapability.ASR).map { it.id }

    fun priorityOrderFor(providerId: String): Int =
        PROVIDERS[providerId]?.priorityOrder ?: 100
}
