package com.typeneo.ime.meeting

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.sin

class MeetingRecorderAndExporterTest {

    @Test
    fun markdownExporterFormatsDistinctSpeakerParagraphsRenamedTagsAndSummary() {
        val segments = listOf(
            MeetingSegment(id = 1L, speakerId = "发言人 A", startOffsetMs = 0L, endOffsetMs = 5_000L, text = "大家好，今天对齐一下输入法 v2 排期。"),
            MeetingSegment(id = 2L, speakerId = "发言人 B", startOffsetMs = 6_000L, endOffsetMs = 12_000L, text = "语音模型建议接入豆包极速 ASR。"),
            MeetingSegment(id = 3L, speakerId = "发言人 A", startOffsetMs = 65_000L, endOffsetMs = 70_000L, text = "没问题，导出功能也一并做好。"),
        )
        val md = MeetingMarkdownExporter.formatMarkdown(
            title = "会议纪要",
            startedAtMillis = 1_700_000_000_000L,
            durationMs = 70_000L,
            speakerNames = mapOf("发言人 A" to "张三", "发言人 B" to "李四"),
            segments = segments,
            summary = "- 核心议题：v2 排期\n- 结论：接入豆包 ASR",
        )
        assertTrue(md.contains("# 会议纪要 —"))
        assertTrue(md.contains("**时长**：01:10"))
        assertTrue(md.contains("**发言人数**：2（张三、李四）"))
        assertTrue(md.contains("## AI 摘要"))
        assertTrue(md.contains("**[00:00] 张三：**\n大家好，今天对齐一下输入法 v2 排期。"))
        assertTrue(md.contains("**[00:06] 李四：**\n语音模型建议接入豆包极速 ASR。"))
        assertTrue(md.contains("**[01:05] 张三：**\n没问题，导出功能也一并做好。"))
    }

    @Test
    fun speakerClustererSeparatesDistinctPitchVoicesAndKeepsMatchingPitchTogether() {
        val clusterer = MeetingSpeakerClusterer(sampleRateHz = 16_000)
        val lowVoice1 = synthSinePcm16(freqHz = 120.0, durationMs = 400)
        val lowVoice2 = synthSinePcm16(freqHz = 124.0, durationMs = 400)
        val highVoice = synthSinePcm16(freqHz = 250.0, durationMs = 400)

        val spk1 = clusterer.assignSpeaker(lowVoice1)
        val spk2 = clusterer.assignSpeaker(lowVoice2)
        val spk3 = clusterer.assignSpeaker(highVoice)

        assertEquals("发言人 A", spk1)
        assertEquals("Same speaker pitch should stay in cluster A", spk1, spk2)
        assertNotEquals("Distinct vocal pitch should map to a new speaker", spk1, spk3)
        assertEquals("发言人 B", spk3)
    }

    private fun synthSinePcm16(freqHz: Double, durationMs: Int, sampleRateHz: Int = 16_000): ByteArray {
        val samples = sampleRateHz * durationMs / 1000
        val buf = ByteBuffer.allocate(samples * 2).order(ByteOrder.LITTLE_ENDIAN)
        for (i in 0 until samples) {
            val s = (sin(2.0 * PI * freqHz * i / sampleRateHz) * 12_000.0).toInt().toShort()
            buf.putShort(s)
        }
        return buf.array()
    }
}
