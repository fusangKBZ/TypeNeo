package com.typeneo.ime.meeting

import com.typeneo.contracts.RouteBinding

/**
 * Selectable ASR engine entry displayed inside the expanded meeting overlay engine switcher.
 */
data class MeetingEngineOption(
    val id: String,
    val label: String,
    val subLabel: String,
    val binding: RouteBinding,
    val isAvailable: Boolean,
)

/**
 * A single speaker-attributed transcript paragraph captured during a live meeting session.
 */
data class MeetingSegment(
    val id: Long,
    val speakerId: String,
    val startOffsetMs: Long,
    val endOffsetMs: Long,
    val text: String,
)

enum class SpeakerGender(val displayTag: String) {
    MALE("男"),
    FEMALE("女"),
    UNKNOWN(""),
}

enum class MeetingSpeakerBadgeMode {
    CLOUD_DIARIZATION,
    LOCAL_CAMPPLUS,
    LOCAL_LIGHTWEIGHT,
    UNSUPPORTED,
}

/**
 * Immutable UI snapshot rendered by [MeetingOverlayPanel].
 */
data class MeetingState(
    val isRecording: Boolean = false,
    val isPaused: Boolean = false,
    val elapsedMs: Long = 0L,
    val audioLevel: Float = 0f,
    val statusText: String = "点击开始监听并实时转写会议",
    val startedAtMillis: Long = 0L,
    val speakerNames: Map<String, String> = emptyMap(),
    val speakerGenders: Map<String, SpeakerGender> = emptyMap(),
    val neuralSpeakerIdReady: Boolean = false,
    val cloudDiarizationActive: Boolean = false,
    val segments: List<MeetingSegment> = emptyList(),
    val livePartialText: String = "",
    val summaryMarkdown: String? = null,
    val isSummarizing: Boolean = false,
    val lastExportPath: String? = null,
    val errorMessage: String? = null,
    val activeEngineLabel: String = "",
    val activeEngineBinding: RouteBinding? = null,
    val availableEngines: List<MeetingEngineOption> = emptyList(),
    val whisperPickupOn: Boolean = false,
    val activeCapabilityBadge: String = "",
    val activeCapabilityNote: String = "",
) {
    fun resolveSpeakerBadgeMode(): MeetingSpeakerBadgeMode = when {
        cloudDiarizationActive -> MeetingSpeakerBadgeMode.CLOUD_DIARIZATION
        activeEngineBinding is RouteBinding.SystemNativeAsr ||
            activeEngineBinding is RouteBinding.Unconfigured -> MeetingSpeakerBadgeMode.UNSUPPORTED
        neuralSpeakerIdReady -> MeetingSpeakerBadgeMode.LOCAL_CAMPPLUS
        else -> MeetingSpeakerBadgeMode.LOCAL_LIGHTWEIGHT
    }
    fun rawNameFor(speakerId: String): String =
        speakerNames[speakerId]?.takeIf { it.isNotBlank() } ?: speakerId

    fun displayNameFor(speakerId: String): String {
        val base = rawNameFor(speakerId)
        val gender = speakerGenders[speakerId] ?: SpeakerGender.UNKNOWN
        return if (gender == SpeakerGender.UNKNOWN || base.contains('（') || base.contains('(')) {
            base
        } else {
            "$base（${gender.displayTag}）"
        }
    }
}
