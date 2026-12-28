package com.typeneo.mocks

import com.typeneo.contracts.AiScene
import com.typeneo.contracts.AsrRouterPort
import com.typeneo.contracts.AsrScopeTag
import com.typeneo.contracts.AsrSessionHandle
import com.typeneo.contracts.AsrStreamListener
import com.typeneo.contracts.AudioCaptureMode
import com.typeneo.contracts.EffectiveRouteInfo
import com.typeneo.contracts.RouteBinding
import com.typeneo.contracts.VoicePostAction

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
