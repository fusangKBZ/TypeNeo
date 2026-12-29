package com.typeneo.ime.meeting

import android.content.ContentValues
import android.content.Context
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Formats live speaker-attributed meeting transcripts into clean Markdown and exports
 * `.md` files to `Documents/TypeNeo/` via `MediaStore` (API 29+) or app-external Documents.
 */
object MeetingMarkdownExporter {

    fun defaultFileName(startedAtMillis: Long = System.currentTimeMillis()): String {
        val ts = SimpleDateFormat("yyyyMMdd_HHmm", Locale.CHINA).format(Date(startedAtMillis))
        return "TypeNeo_会议纪要_$ts.md"
    }

    fun formatTimestamp(offsetMs: Long): String {
        val totalSec = (offsetMs / 1000L).coerceAtLeast(0L)
        val hours = totalSec / 3600L
        val mins = (totalSec % 3600L) / 60L
        val secs = totalSec % 60L
        return if (hours > 0) {
            String.format(Locale.US, "%02d:%02d:%02d", hours, mins, secs)
        } else {
            String.format(Locale.US, "%02d:%02d", mins, secs)
        }
    }

    fun formatMarkdown(
        title: String = "会议纪要",
        startedAtMillis: Long,
        durationMs: Long,
        speakerNames: Map<String, String>,
        segments: List<MeetingSegment>,
        summary: String? = null,
        speakerGenders: Map<String, SpeakerGender> = emptyMap(),
    ): String {
        fun formatDisplayName(speakerId: String): String {
            val base = speakerNames[speakerId]?.takeIf(String::isNotBlank) ?: speakerId
            val gender = speakerGenders[speakerId] ?: SpeakerGender.UNKNOWN
            return if (gender == SpeakerGender.UNKNOWN || base.contains('（') || base.contains('(')) {
                base
            } else {
                "$base（${gender.displayTag}）"
            }
        }
        val dateHeader = SimpleDateFormat("yyyy-MM-dd HH:mm", Locale.CHINA).format(Date(startedAtMillis))
        val uniqueSpeakers = segments.map { formatDisplayName(it.speakerId) }.distinct()
        return buildString {
            appendLine("# $title — $dateHeader")
            appendLine()
            appendLine("- **时长**：${formatTimestamp(durationMs)}")
            appendLine("- **发言人数**：${uniqueSpeakers.size}${if (uniqueSpeakers.isNotEmpty()) "（${uniqueSpeakers.joinToString("、")}）" else ""}")
            appendLine("- **段落数**：${segments.size}")
            appendLine()
            if (!summary.isNullOrBlank()) {
                appendLine("## AI 摘要")
                appendLine()
                appendLine(summary.trim())
                appendLine()
            }
            appendLine("## 逐字实录")
            appendLine()
            if (segments.isEmpty()) {
                appendLine("（暂无转写内容）")
            } else {
                // Keep every speaker role strictly in its own paragraph.
                segments.forEachIndexed { idx, seg ->
                    val displaySpeaker = formatDisplayName(seg.speakerId)
                    val ts = formatTimestamp(seg.startOffsetMs)
                    appendLine("**[$ts] $displaySpeaker：**")
                    appendLine(seg.text.trim())
                    if (idx < segments.lastIndex) {
                        appendLine()
                    }
                }
            }
            appendLine()
        }
    }

    fun exportToDocuments(
        context: Context,
        markdown: String,
        fileName: String = defaultFileName(),
    ): Result<String> = runCatching {
        val safeName = if (fileName.endsWith(".md", ignoreCase = true)) fileName else "$fileName.md"
        val bytes = markdown.toByteArray(Charsets.UTF_8)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val resolver = context.contentResolver
            val values = ContentValues().apply {
                put(MediaStore.MediaColumns.DISPLAY_NAME, safeName)
                put(MediaStore.MediaColumns.MIME_TYPE, "text/markdown")
                put(MediaStore.MediaColumns.RELATIVE_PATH, "${Environment.DIRECTORY_DOCUMENTS}/TypeNeo")
                put(MediaStore.MediaColumns.IS_PENDING, 1)
            }
            val uri = resolver.insert(MediaStore.Files.getContentUri("external"), values)
                ?: error("无法创建导出文件")
            try {
                resolver.openOutputStream(uri)?.use { out ->
                    out.write(bytes)
                    out.flush()
                } ?: error("无法打开导出输出流")
                values.clear()
                values.put(MediaStore.MediaColumns.IS_PENDING, 0)
                resolver.update(uri, values, null, null)
            } catch (t: Throwable) {
                runCatching { resolver.delete(uri, null, null) }
                throw t
            }
            "Documents/TypeNeo/$safeName"
        } else {
            val dir = File(
                context.getExternalFilesDir(Environment.DIRECTORY_DOCUMENTS) ?: context.filesDir,
                "TypeNeo",
            ).apply { mkdirs() }
            val file = File(dir, safeName)
            file.writeBytes(bytes)
            file.absolutePath
        }
    }
}
