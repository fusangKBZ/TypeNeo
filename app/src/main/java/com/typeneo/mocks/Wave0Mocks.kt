package com.typeneo.mocks

import com.typeneo.contracts.AiScene
import com.typeneo.contracts.AsrRouterPort
import com.typeneo.contracts.AsrScopeTag
import com.typeneo.contracts.AsrSessionHandle
import com.typeneo.contracts.AsrStreamListener
import com.typeneo.contracts.AudioCaptureMode
import com.typeneo.contracts.ByokGatewayPort
import com.typeneo.contracts.EffectiveRouteInfo
import com.typeneo.contracts.PrivacySanitizerPort
import com.typeneo.contracts.ProbeErrorKind
import com.typeneo.contracts.ProbeReport
import com.typeneo.contracts.ProviderConfig
import com.typeneo.contracts.RedactionEntry
import com.typeneo.contracts.RedactionRuleKind
import com.typeneo.contracts.RouteBinding
import com.typeneo.contracts.SanitizedPayload
import com.typeneo.contracts.VoicePostAction

class MockByokGateway : ByokGatewayPort {
    private val providers = linkedMapOf<String, ProviderConfig>()
    private val bindings = mutableMapOf<AiScene, RouteBinding>()

    override fun listProviders(): List<ProviderConfig> = providers.values.toList()

    override fun getBinding(scene: AiScene): RouteBinding =
        bindings[scene] ?: RouteBinding.Unconfigured

    override fun bindScene(scene: AiScene, binding: RouteBinding) {
        bindings[scene] = binding
    }

    override fun unbindScene(scene: AiScene) {
        bindings[scene] = RouteBinding.Unconfigured
    }

    override fun saveProvider(config: ProviderConfig, rawApiKeyUpdate: String?) {
        providers[config.id] = config
    }

    override fun authorizeEndpointChange(providerId: String, newBaseUrl: String) {
        providers[providerId]?.let {
            providers[providerId] = it.copy(baseUrl = newBaseUrl, authorizedBaseUrl = newBaseUrl)
        }
    }

    override fun deleteProvider(providerId: String) {
        providers.remove(providerId)
        val bound = RouteBinding.Provider(providerId)
        bindings.entries.forEach { (scene, binding) ->
            if (binding == bound) bindings[scene] = RouteBinding.Unconfigured
        }
    }

    override fun migrateLegacyCredential(providerId: String, legacyPlainKey: String): String {
        throw UnsupportedOperationException("N/A (greenfield com.typeneo.ime, no legacy migration)")
    }

    override fun resolveEffectiveRoute(scene: AiScene): EffectiveRouteInfo {
        val selected = getBinding(scene)
        return when (selected) {
            RouteBinding.Unconfigured -> EffectiveRouteInfo(
                scene = scene,
                selected = selected,
                actualLabel = "未配置",
                actualScope = null,
                reason = "Mock: unconfigured",
                isAvailable = false,
            )
            RouteBinding.OfflineOnly -> EffectiveRouteInfo(
                scene = scene,
                selected = selected,
                actualLabel = "离线包",
                actualScope = if (scene == AiScene.ONLINE_ASR) AsrScopeTag.OFFLINE_SENSEVOICE else null,
                reason = "Mock: offline only",
                isAvailable = false,
            )
            RouteBinding.SystemNativeAsr -> EffectiveRouteInfo(
                scene = scene,
                selected = selected,
                actualLabel = "系统语音",
                actualScope = AsrScopeTag.SYSTEM_ASR,
                reason = "Mock: system native ASR",
                isAvailable = true,
            )
            is RouteBinding.Provider -> EffectiveRouteInfo(
                scene = scene,
                selected = selected,
                actualLabel = providers[selected.providerId]?.name ?: selected.providerId,
                actualScope = if (scene == AiScene.ONLINE_ASR) AsrScopeTag.CLOUD_ASR else null,
                reason = "Mock: provider bound",
                isAvailable = providers.containsKey(selected.providerId),
            )
        }
    }

    override suspend fun probeProvider(providerId: String): ProbeReport {
        val p = providers[providerId] ?: return ProbeReport(
            chatOk = false,
            streamTtftMs = null,
            tokPerSec = null,
            asrCapable = false,
            errorKind = ProbeErrorKind.MISSING_CREDENTIAL,
            detail = "Provider not found",
        )
        if (p.requiresEndpointReauth) {
            return ProbeReport(
                chatOk = false,
                streamTtftMs = null,
                tokPerSec = null,
                asrCapable = false,
                errorKind = ProbeErrorKind.ENDPOINT_REAUTH_REQUIRED,
                detail = "Endpoint change requires reauthorization",
            )
        }
        return ProbeReport(
            chatOk = true,
            streamTtftMs = 120L,
            tokPerSec = 42.0,
            asrCapable = p.asrModelId != null,
            errorKind = ProbeErrorKind.NONE,
            detail = "Mock probe ok",
        )
    }
}

class MockAsrRouter(
    private val scope: AsrScopeTag = AsrScopeTag.SYSTEM_ASR,
) : AsrRouterPort {

    var lastHotwordsRequestedFor: AsrScopeTag? = null
        private set
    var lastHotwords: List<String> = emptyList()
        private set

    override fun startSession(
        sessionId: Long,
        voiceTxnId: Long,
        captureId: Long,
        hotwordProvider: (scope: AsrScopeTag) -> List<String>,
        listener: AsrStreamListener,
    ): AsrSessionHandle {
        lastHotwordsRequestedFor = scope
        lastHotwords = hotwordProvider(scope)
        val captureMode = if (scope == AsrScopeTag.SYSTEM_ASR) {
            AudioCaptureMode.SYSTEM_OWNED_MIC
        } else {
            AudioCaptureMode.IME_PIPE_PCM
        }
        return AsrSessionHandle(
            route = EffectiveRouteInfo(
                scene = AiScene.ONLINE_ASR,
                selected = if (scope == AsrScopeTag.SYSTEM_ASR) {
                    RouteBinding.SystemNativeAsr
                } else {
                    RouteBinding.OfflineOnly
                },
                actualLabel = scope.name,
                actualScope = scope,
                reason = "MockAsrRouter",
                isAvailable = true,
            ),
            captureMode = captureMode,
            pcmSinkPipe = null,
            supportsPostReleaseBatchFallback = scope != AsrScopeTag.SYSTEM_ASR,
        )
    }

    override fun reportDroppedFrames(voiceTxnId: Long, captureId: Long, droppedFramesTotal: Long) = Unit
    override fun finishAudio(voiceTxnId: Long, captureId: Long, deadlineMs: Long) = Unit
    override fun cancelSession(voiceTxnId: Long, captureId: Long) = Unit

    override fun runVoicePostProcess(
        sessionId: Long,
        voiceTxnId: Long,
        action: VoicePostAction,
        targetLangCode: String?,
        finalAsrText: String,
        timeoutMs: Long,
        onSuccess: (voiceTxnId: Long, finalText: String, usedRouteLabel: String) -> Unit,
        onTimeoutOrFail: (voiceTxnId: Long, reason: String) -> Unit,
    ) {
        onSuccess(voiceTxnId, finalAsrText, "mock-post")
    }

    override fun cancelVoicePostProcess(voiceTxnId: Long) = Unit
}

class MockPrivacySanitizer : PrivacySanitizerPort {
    override fun sanitize(
        rawText: String,
        enabledOptionalRules: Set<RedactionRuleKind>,
    ): SanitizedPayload {
        var sanitized = rawText
        val entries = mutableListOf<RedactionEntry>()
        val phoneRegex = Regex("1[3-9]\\d{9}")
        phoneRegex.findAll(rawText).forEachIndexed { idx, m ->
            val ph = "[PHONE_$idx]"
            entries.add(RedactionEntry(ph, m.value, RedactionRuleKind.PHONE))
            sanitized = sanitized.replace(m.value, ph)
        }
        val bankRegex = Regex("\\b\\d{16,19}\\b")
        bankRegex.findAll(sanitized).forEachIndexed { idx, m ->
            val ph = "[BANK_$idx]"
            entries.add(RedactionEntry(ph, m.value, RedactionRuleKind.BANK_CARD))
            sanitized = sanitized.replace(m.value, ph)
        }
        if (RedactionRuleKind.EMAIL in enabledOptionalRules) {
            val emailRegex = Regex("[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}")
            emailRegex.findAll(sanitized).forEachIndexed { idx, m ->
                val ph = "[EMAIL_$idx]"
                entries.add(RedactionEntry(ph, m.value, RedactionRuleKind.EMAIL))
                sanitized = sanitized.replace(m.value, ph)
            }
        }
        return SanitizedPayload(
            sanitizedText = sanitized,
            redactions = entries,
            disclaimer = "仅覆盖已识别文本字段，无法保护已发出的原始音频",
        )
    }

    override fun restore(text: String, redactions: List<RedactionEntry>): String {
        var out = text
        redactions.forEach { out = out.replace(it.placeholder, it.original) }
        return out
    }
}
