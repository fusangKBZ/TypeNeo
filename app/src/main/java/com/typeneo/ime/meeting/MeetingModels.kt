package com.typeneo.ime.meeting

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
    val segments: List<MeetingSegment> = emptyList(),
    val livePartialText: String = "",
    val summaryMarkdown: String? = null,
    val isSummarizing: Boolean = false,
    val lastExportPath: String? = null,
    val errorMessage: String? = null,
) {
    fun displayNameFor(speakerId: String): String =
        speakerNames[speakerId]?.takeIf { it.isNotBlank() } ?: speakerId
}
