package com.typeneo.ai

import com.typeneo.contracts.ProviderConfig
import com.typeneo.contracts.RouteBinding
import java.net.URI

/**
 * Transport and runtime capability protocol of the active ASR engine.
 */
enum class AsrTransportProtocol {
    DOUBAO_REALTIME_WS,
    DOUBAO_SAUC_WS,
    XFYUN_RTASR_WS,
    DOUBAO_FLASH_HTTP,
    DASHSCOPE_CHAT_HTTP,
    DEEPSEEK_HTTP,
    OPENAI_MULTIPART_HTTP,
    OFFLINE_SENSEVOICE,
    SYSTEM_NATIVE,
}

/**
 * Capability matrix driving automatic deduplication and orchestration across
 * voice dictation, meeting recording, model pack readiness checks, and Settings UI.
 */
data class AsrCapabilityProfile(
    val protocol: AsrTransportProtocol,
    val supportsNativeStreaming: Boolean,
    val supportsSessionDiarization: Boolean,
    val supportsHotwords: Boolean,
    val summaryBadge: String,
    val streamingOwnerLabel: String,
    val diarizationOwnerLabel: String,
    val orchestrationNote: String,
) {
    /** True when local Zipformer streaming preview should run alongside this engine. */
    val needsLocalStreamingPreview: Boolean
        get() = !supportsNativeStreaming

    /** True when local 3D-Speaker embedding clustering is needed for cross-chunk speaker IDs. */
    val needsLocalSpeakerDiarization: Boolean
        get() = !supportsSessionDiarization && protocol != AsrTransportProtocol.SYSTEM_NATIVE
}

/**
 * Resolves the effective [AsrCapabilityProfile] for a provider or route binding.
 */
object AsrCapabilityResolver {

    fun isDoubaoRealtimeModel(asrModel: String, baseUrl: String = ""): Boolean {
        val model = asrModel.trim()
        val url = baseUrl.trim()
        return model.startsWith("seed-asr-realtime", ignoreCase = true) ||
            (model.contains("realtime", ignoreCase = true) && model.contains("asr", ignoreCase = true)) ||
            url.contains("/speech-to-text/realtime", ignoreCase = true)
    }

    fun isXfyunRtasrModel(asrModel: String, baseUrl: String = "", providerId: String = ""): Boolean {
        val model = asrModel.trim()
        val url = baseUrl.trim()
        val pid = providerId.trim()
        return pid.equals("xfyun_asr", ignoreCase = true) ||
            model.contains("rtasr-llm", ignoreCase = true) ||
            model.contains("rtasr_llm", ignoreCase = true) ||
            url.contains("iflyaisol.com", ignoreCase = true) ||
            url.contains("/ast/communicate/v1", ignoreCase = true)
    }

    fun isDoubaoSaucModel(asrModel: String, baseUrl: String = ""): Boolean {
        val model = asrModel.trim()
        val url = baseUrl.trim()
        if (isXfyunRtasrModel(model, url)) return false
        return model.contains("sauc", ignoreCase = true) ||
            url.contains("/sauc/", ignoreCase = true) ||
            url.startsWith("wss://", ignoreCase = true) ||
            url.startsWith("ws://", ignoreCase = true)
    }

    fun isCloudStreamingWs(protocol: AsrTransportProtocol): Boolean =
        protocol == AsrTransportProtocol.DOUBAO_REALTIME_WS ||
            protocol == AsrTransportProtocol.DOUBAO_SAUC_WS ||
            protocol == AsrTransportProtocol.XFYUN_RTASR_WS

    fun resolveCloudProfile(
        provider: ProviderConfig,
        modelIdOverride: String? = null,
    ): AsrCapabilityProfile {
        val effectiveModel = modelIdOverride?.takeIf { it.isNotBlank() } ?: provider.asrModelId.orEmpty()
        val normalizedUrl = ByokGateway.normalizeBaseUrl(provider.baseUrl)
        val host = runCatching { URI(normalizedUrl).host.orEmpty() }.getOrDefault("")

        return when {
            isXfyunRtasrModel(effectiveModel, provider.baseUrl, provider.id) -> AsrCapabilityProfile(
                protocol = AsrTransportProtocol.XFYUN_RTASR_WS,
                supportsNativeStreaming = true,
                supportsSessionDiarization = true,
                supportsHotwords = false,
                summaryBadge = "讯飞实时大模型 + 声纹",
                streamingOwnerLabel = "讯飞实时大模型原生流式接管（已自动旁路本地 24MB 流式包）",
                diarizationOwnerLabel = "讯飞云端角色分离接管（已自动旁路本地 27MB 声纹包）",
                orchestrationNote = "当前使用讯飞实时转写大模型 WebSocket（rtasr_llm），原生支持逐字流式、方言/多语种免切与会议角色分离，已自动停用本地流式与声纹模型避免冗余。",
            )

            isDoubaoRealtimeModel(effectiveModel, provider.baseUrl) -> AsrCapabilityProfile(
                protocol = AsrTransportProtocol.DOUBAO_REALTIME_WS,
                supportsNativeStreaming = true,
                supportsSessionDiarization = true,
                supportsHotwords = true,
                summaryBadge = "云端实时 2.5 + 声纹",
                streamingOwnerLabel = "豆包 Realtime 原生流式接管（已自动旁路本地 24MB 流式包）",
                diarizationOwnerLabel = "豆包 Realtime 云端声纹接管（支持跨重连保持编号，已旁路本地 27MB 声纹包）",
                orchestrationNote = "当前使用豆包实时语音识别 WebSocket（JSON 事件协议），原生支持逐字流式、主讲人降噪与会议说话人分离，已自动停用本地流式与声纹模型避免冗余。",
            )

            isDoubaoSaucModel(effectiveModel, provider.baseUrl) -> AsrCapabilityProfile(
                protocol = AsrTransportProtocol.DOUBAO_SAUC_WS,
                supportsNativeStreaming = true,
                supportsSessionDiarization = true,
                supportsHotwords = true,
                summaryBadge = "云端流式+声纹",
                streamingOwnerLabel = "云端原生流式接管（已自动旁路本地 24MB 流式包）",
                diarizationOwnerLabel = "云端整场声纹接管（已自动旁路本地 27MB 声纹包）",
                orchestrationNote = "当前所选模型原生支持实时流式与整场说话人分离，已自动停用本地流式与本地声纹模型，避免能力重叠与内存冗余。",
            )

            provider.id.equals("doubao_asr", ignoreCase = true) ||
                host.contains("openspeech.bytedance.com", ignoreCase = true) ||
                effectiveModel.contains("bigasr", ignoreCase = true) -> AsrCapabilityProfile(
                protocol = AsrTransportProtocol.DOUBAO_FLASH_HTTP,
                supportsNativeStreaming = false,
                supportsSessionDiarization = false,
                supportsHotwords = false,
                summaryBadge = "云端极速+本地协同",
                streamingOwnerLabel = "本地 Zipformer 流式预览 + 云端极速精校",
                diarizationOwnerLabel = "本地 3D-Speaker 跨段声纹聚类（无状态 HTTP 不跨段）",
                orchestrationNote = "豆包极速版采用无状态 HTTP 整段提交，需本地流式模型提供逐字预览，并由本地声纹模型维持会议跨段说话人一致性。",
            )

            provider.id.equals("dashscope", ignoreCase = true) ||
                host.contains("dashscope.aliyuncs.com", ignoreCase = true) ||
                effectiveModel.contains("qwen3-asr", ignoreCase = true) ||
                effectiveModel.contains("qwen-audio", ignoreCase = true) -> AsrCapabilityProfile(
                protocol = AsrTransportProtocol.DASHSCOPE_CHAT_HTTP,
                supportsNativeStreaming = false,
                supportsSessionDiarization = false,
                supportsHotwords = true,
                summaryBadge = "云端识别+本地协同",
                streamingOwnerLabel = "本地 Zipformer 流式预览 + 通义千问精校",
                diarizationOwnerLabel = "本地 3D-Speaker 跨段声纹聚类",
                orchestrationNote = "当前 HTTP 多模态接口按整段音频提交，说话期间由本地流式模型实时预览，会议由本地声纹模型跨段聚类。",
            )

            provider.id.equals("deepseek", ignoreCase = true) ||
                host.contains("deepseek.com", ignoreCase = true) ||
                effectiveModel.contains("deepseek-asr", ignoreCase = true) -> AsrCapabilityProfile(
                protocol = AsrTransportProtocol.DEEPSEEK_HTTP,
                supportsNativeStreaming = false,
                supportsSessionDiarization = false,
                supportsHotwords = true,
                summaryBadge = "云端识别+本地协同",
                streamingOwnerLabel = "本地 Zipformer 流式预览 + DeepSeek 精校",
                diarizationOwnerLabel = "本地 3D-Speaker 跨段声纹聚类",
                orchestrationNote = "DeepSeek ASR 采用无状态 HTTP 接口，说话期间由本地流式模型实时预览，会议由本地声纹模型跨段聚类。",
            )

            else -> genericHttpCloudProfile()
        }
    }

    fun resolveForBinding(
        binding: RouteBinding,
        provider: ProviderConfig? = null,
        modelIdOverride: String? = null,
    ): AsrCapabilityProfile = when (binding) {
        RouteBinding.OfflineOnly -> AsrCapabilityProfile(
            protocol = AsrTransportProtocol.OFFLINE_SENSEVOICE,
            supportsNativeStreaming = false,
            supportsSessionDiarization = false,
            supportsHotwords = true,
            summaryBadge = "纯本地离线",
            streamingOwnerLabel = "本地 Zipformer 实时预览 + SenseVoice 端侧精校",
            diarizationOwnerLabel = "本地 3D-Speaker 跨段声纹聚类",
            orchestrationNote = "纯本地离线模式语音全程不离机，依赖本地流式、SenseVoice 与声纹模型包协同工作。",
        )

        RouteBinding.SystemNativeAsr,
        RouteBinding.Unconfigured,
        -> AsrCapabilityProfile(
            protocol = AsrTransportProtocol.SYSTEM_NATIVE,
            supportsNativeStreaming = true,
            supportsSessionDiarization = false,
            supportsHotwords = false,
            summaryBadge = "系统内置语音",
            streamingOwnerLabel = "Android 系统内置流式语音接管（无需本地流式包）",
            diarizationOwnerLabel = "不支持说话人分离（系统服务限制）",
            orchestrationNote = "直接使用系统内置语音识别服务，零下载、零配置；会议模式不支持跨说话人声纹分离。",
        )

        is RouteBinding.Provider -> if (provider != null) {
            resolveCloudProfile(provider, modelIdOverride)
        } else {
            genericHttpCloudProfile()
        }
    }

    fun requiredLocalPackIds(
        profile: AsrCapabilityProfile,
        forOfflineOnly: Boolean = false,
    ): List<String> {
        if (forOfflineOnly || profile.protocol == AsrTransportProtocol.OFFLINE_SENSEVOICE) {
            return listOf("streaming_asr", "asr", "speaker")
        }
        if (profile.protocol == AsrTransportProtocol.SYSTEM_NATIVE) {
            return emptyList()
        }
        return buildList {
            if (profile.needsLocalStreamingPreview) add("streaming_asr")
            if (profile.needsLocalSpeakerDiarization) add("speaker")
        }
    }

    private fun genericHttpCloudProfile(): AsrCapabilityProfile = AsrCapabilityProfile(
        protocol = AsrTransportProtocol.OPENAI_MULTIPART_HTTP,
        supportsNativeStreaming = false,
        supportsSessionDiarization = false,
        supportsHotwords = true,
        summaryBadge = "云端识别+本地协同",
        streamingOwnerLabel = "本地 Zipformer 流式预览 + 云端精校",
        diarizationOwnerLabel = "本地 3D-Speaker 跨段声纹聚类",
        orchestrationNote = "当前云端模型采用无状态 HTTP 分段上传，推荐搭配本地流式包与声纹包以获得逐字预览与跨段说话人分离。",
    )
}
