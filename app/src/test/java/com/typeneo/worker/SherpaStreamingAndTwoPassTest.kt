package com.typeneo.worker

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.PipedInputStream
import java.io.PipedOutputStream
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executor
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

class SherpaStreamingAndTwoPassTest {

    // ==================== SecondPassGuard ====================

    @Test
    fun secondPassGuardPrefersRefinedPunctuatedTextNormally() {
        assertEquals(
            "你好，今天天气真不错。",
            SecondPassGuard.chooseFinal("你好今天天气真不错", "你好，今天天气真不错。"),
        )
        assertEquals("fallback", SecondPassGuard.chooseFinal("fallback", "   "))
        assertEquals("refined", SecondPassGuard.chooseFinal("   ", "refined"))
    }

    @Test
    fun secondPassGuardRejectsTruncatedSecondPassWhenBelow65Percent() {
        // 10 spoken units shown, only 4 returned (40% < 65%) -> keep streaming preview
        assertTrue(SecondPassGuard.secondPassLostText("我们今天下午三点开会", "我们今天"))
        assertEquals(
            "我们今天下午三点开会",
            SecondPassGuard.chooseFinal("我们今天下午三点开会", "我们今天"),
        )

        // Short phrases (< 6 units) are never rejected for truncation
        assertFalse(SecondPassGuard.secondPassLostText("你好世界啊", "你好"))
        assertEquals("你好", SecondPassGuard.chooseFinal("你好世界啊", "你好"))
    }

    @Test
    fun secondPassGuardHandlesChineseNumeralItnAndStutterDedupWithoutFalseRejection() {
        // "两千零二十六" (6 chars) -> "2026" (4 digits) must NOT be treated as lost text
        assertFalse(SecondPassGuard.secondPassLostText("两千零二十六", "2026"))
        assertEquals("2026", SecondPassGuard.chooseFinal("两千零二十六", "2026"))

        // "一万两千三百四十五" (9 chars) -> "12345" (5 digits)
        assertFalse(SecondPassGuard.secondPassLostText("一万两千三百四十五", "12345"))
        assertEquals("今年预算12345元", SecondPassGuard.chooseFinal("今年预算一万两千三百四十五元", "今年预算12345元"))

        // Stutter deduplication: "我我我我要去北京" -> "我要去北京"
        assertFalse(SecondPassGuard.secondPassLostText("我我我我要去北京", "我要去北京"))
        assertEquals("我要去北京。", SecondPassGuard.chooseFinal("我我我我要去北京", "我要去北京。"))
    }

    @Test
    fun secondPassGuardRejectsUnexpectedForeignScriptDrift() {
        assertTrue(SecondPassGuard.hasUnexpectedForeignScript("こんにちは"))
        assertTrue(SecondPassGuard.hasUnexpectedForeignScript("안녕하세요"))
        assertTrue(SecondPassGuard.hasUnexpectedForeignScript("привет"))
        assertTrue(SecondPassGuard.hasUnexpectedForeignScript("مرحبا"))
        assertFalse(SecondPassGuard.hasUnexpectedForeignScript("你好 Hello 123"))

        // CJK streaming preview drifted to Japanese Kana -> keep streaming preview
        assertEquals(
            "今天去公司开会",
            SecondPassGuard.chooseFinal("今天去公司开会", "今日は会社に行く"),
        )

        // Same foreign script allowed when already present in streaming preview or lock disabled
        assertEquals(
            "こんにちは世界",
            SecondPassGuard.chooseFinal("こんにちは", "こんにちは世界"),
        )
        assertEquals(
            "今日は会社に行く",
            SecondPassGuard.chooseFinal("今天去公司开会", "今日は会社に行く", lockChineseScript = false),
        )

        // Half-width Katakana hallucination must also be rejected
        assertTrue(SecondPassGuard.hasUnexpectedForeignScript("ﾊｶｲｷﾞ"))
        assertEquals(
            "今天去公司开会",
            SecondPassGuard.chooseFinal("今天去公司开会", "今日ﾊｶｲｷﾞ"),
        )
    }

    // ==================== TwoPassWorkerAsrBackend ====================

    private class FakeStreamingProvider(
        var available: Boolean = true,
        private val responses: List<String> = emptyList(),
        private val finishText: String = "",
    ) : StreamingAsrProvider {
        val createdCount = AtomicInteger(0)
        val closedCount = AtomicInteger(0)
        val finishCount = AtomicInteger(0)
        val releaseCount = AtomicInteger(0)
        override val isAvailable: Boolean get() = available

        override fun createSession(): StreamingAsrSession {
            createdCount.incrementAndGet()
            return object : StreamingAsrSession {
                private var idx = 0
                private val closed = AtomicBoolean(false)

                override fun acceptPcm16Le(pcmBytes: ByteArray, offset: Int, length: Int): String {
                    val out = responses.getOrElse(idx) { responses.lastOrNull().orEmpty() }
                    idx++
                    return out
                }

                override fun finish(): String {
                    finishCount.incrementAndGet()
                    return finishText.ifEmpty { responses.lastOrNull().orEmpty() }
                }

                override fun reset() {
                    idx = 0
                }

                override fun close() {
                    if (closed.compareAndSet(false, true)) {
                        closedCount.incrementAndGet()
                    }
                }
            }
        }

        override fun release() {
            releaseCount.incrementAndGet()
        }
    }

    @Test
    fun twoPassBackendPlanAStreamsIncrementallyRefinesAndGuardsAgainstTruncation() {
        val streaming = FakeStreamingProvider(
            available = true,
            responses = listOf("今天", "今天", "今天我们去", "今天我们去上海开会"),
            finishText = "今天我们去上海开会",
        )
        var senseVoiceFinal = "今天，我们去上海开会。"
        var senseVoiceReady = true
        val senseVoiceReleases = AtomicInteger(0)
        val senseVoiceCancels = AtomicInteger(0)
        val senseVoiceChunkCalls = AtomicInteger(0)
        val senseVoice = object : WorkerAsrBackend {
            override val isReady: Boolean get() = senseVoiceReady
            override fun onAudioChunk(voiceTxnId: Long, captureId: Long, chunk: ByteArray, length: Int, hotwords: List<String>): String {
                senseVoiceChunkCalls.incrementAndGet()
                return "sv-rolling"
            }

            override fun finalizeSession(
                voiceTxnId: Long,
                captureId: Long,
                pcmBytes: ByteArray,
                hotwords: List<String>,
                droppedFramesAck: Long,
            ): String = senseVoiceFinal

            override fun cancelSession(voiceTxnId: Long, captureId: Long) {
                senseVoiceCancels.incrementAndGet()
            }

            override fun release() {
                senseVoiceReleases.incrementAndGet()
            }
        }

        val twoPass = TwoPassWorkerAsrBackend(streaming, senseVoice)
        assertTrue(twoPass.isReady)

        // 1. Incremental Plan A streaming deduplicates unchanged partials and skips SenseVoice rolling preview
        val chunk = ByteArray(3200)
        assertEquals("今天", twoPass.onAudioChunk(1L, 1L, chunk, chunk.size, emptyList()))
        assertNull(twoPass.onAudioChunk(1L, 1L, chunk, chunk.size, emptyList()))
        assertEquals("今天我们去", twoPass.onAudioChunk(1L, 1L, chunk, chunk.size, emptyList()))
        assertEquals("今天我们去上海开会", twoPass.onAudioChunk(1L, 1L, chunk, chunk.size, emptyList()))
        assertEquals(0, senseVoiceChunkCalls.get())

        // Normal refinement preserves punctuated second pass
        assertEquals("今天，我们去上海开会。", twoPass.finalizeSession(1L, 1L, chunk, emptyList(), 0L))
        assertEquals(1, streaming.finishCount.get())
        assertEquals(1, streaming.closedCount.get())

        // 2. Truncated second pass triggers SecondPassGuard fallback to streaming preview
        senseVoiceFinal = "今天"
        assertEquals("今天", twoPass.onAudioChunk(2L, 1L, chunk, chunk.size, emptyList()))
        assertEquals("今天我们去上海开会", twoPass.finalizeSession(2L, 1L, chunk, emptyList(), 0L))
        assertEquals(2, streaming.closedCount.get())

        // 3. Streaming-only mode when SenseVoice is NOT ready
        senseVoiceReady = false
        assertTrue(twoPass.isReady)
        assertEquals("今天", twoPass.onAudioChunk(3L, 1L, chunk, chunk.size, emptyList()))
        assertEquals("今天我们去上海开会", twoPass.finalizeSession(3L, 1L, chunk, emptyList(), 0L))
        assertEquals(3, streaming.closedCount.get())

        // 4. cancelSession closes native streaming session and delegates to SenseVoice
        assertEquals("今天", twoPass.onAudioChunk(4L, 1L, chunk, chunk.size, emptyList()))
        twoPass.cancelSession(4L, 1L)
        assertEquals(4, streaming.closedCount.get())
        assertEquals(1, senseVoiceCancels.get())

        // 5. release releases both engines
        twoPass.release()
        assertEquals(1, streaming.releaseCount.get())
        assertEquals(1, senseVoiceReleases.get())
    }

    @Test
    fun twoPassBackendPlanBFallsBackToSenseVoiceWhenStreamingPackAbsent() {
        val streaming = FakeStreamingProvider(available = false)
        val chunkCalls = AtomicInteger(0)
        val senseVoice = object : WorkerAsrBackend {
            override val isReady: Boolean = true
            override fun onAudioChunk(voiceTxnId: Long, captureId: Long, chunk: ByteArray, length: Int, hotwords: List<String>): String {
                chunkCalls.incrementAndGet()
                return "rolling-preview"
            }

            override fun finalizeSession(
                voiceTxnId: Long,
                captureId: Long,
                pcmBytes: ByteArray,
                hotwords: List<String>,
                droppedFramesAck: Long,
            ): String = "sensevoice-final"
        }

        val twoPass = TwoPassWorkerAsrBackend(streaming, senseVoice)
        assertTrue(twoPass.isReady)
        assertEquals("rolling-preview", twoPass.onAudioChunk(1L, 1L, ByteArray(1600), 1600, emptyList()))
        assertEquals(1, chunkCalls.get())
        assertEquals(0, streaming.createdCount.get())
        assertEquals("sensevoice-final", twoPass.finalizeSession(1L, 1L, ByteArray(1600), emptyList(), 0L))
    }

    @Test
    fun aiWorkerEngineCallsCancelSessionOnBackendWhenCancelled() {
        val cancelled = CountDownLatch(1)
        val backend = object : WorkerAsrBackend {
            override val isReady: Boolean = true
            override fun finalizeSession(
                voiceTxnId: Long,
                captureId: Long,
                pcmBytes: ByteArray,
                hotwords: List<String>,
                droppedFramesAck: Long,
            ): String = "done"

            override fun cancelSession(voiceTxnId: Long, captureId: Long) {
                cancelled.countDown()
            }
        }
        val engine = AiWorkerEngine(asrBackend = backend)
        try {
            val pipedIn = PipedInputStream()
            val pipedOut = PipedOutputStream(pipedIn)
            engine.openAsrSession(99L, 7L, pipedIn, pipedIn, emptyList(), object : WorkerAsrCallback {
                override fun onPartialResult(voiceTxnId: Long, captureId: Long, partialText: String) = Unit
                override fun onFinalResult(voiceTxnId: Long, captureId: Long, finalText: String, droppedFramesAck: Long) = Unit
                override fun onAsrError(voiceTxnId: Long, captureId: Long, errorCode: Int, message: String, lastPartial: String) = Unit
            })
            Thread.sleep(60L)
            engine.cancelAsrSession(99L, 7L)
            assertTrue("Backend cancelSession must be invoked on active session cancel", cancelled.await(2, TimeUnit.SECONDS))
            pipedOut.close()
        } finally {
            engine.shutdownNow()
        }
    }

    // ==================== RollingPreviewCoordinator (Plan B 600 ms) ====================

    @Test
    fun rollingPreviewCoordinatorThrottlesAt600msStabilizesAndCleansUp() {
        val clock = AtomicLong(0L)
        val decodedCount = AtomicInteger(0)
        val decodedSizes = mutableListOf<Int>()
        val readings = listOf("你好", "你好世界", "你好世界欢迎")
        val coordinator = RollingPreviewCoordinator(
            decodeFn = { snapshot ->
                decodedSizes.add(snapshot.size)
                readings.getOrElse(decodedCount.getAndIncrement()) { readings.last() }
            },
            previewExecutor = Executor { it.run() },
            clockMs = { clock.get() },
            minSpeechMs = 450L,
            intervalMs = 600L,
            maxPreviewWindowBytes = 12 * 16_000 * 2,
        )

        // 100 ms chunk at 16 kHz PCM16 = 3200 bytes
        val frame100ms = ByteArray(3200)

        // First 400 ms (< 450 ms) must not trigger decode
        repeat(4) {
            assertNull(coordinator.onAudioChunk(1L, 1L, frame100ms, frame100ms.size))
            clock.addAndGet(100L)
        }
        assertEquals(0, decodedCount.get())

        // At 500 ms (>= 450 ms) first decode triggers
        assertEquals("你好", coordinator.onAudioChunk(1L, 1L, frame100ms, frame100ms.size))
        assertEquals(1, decodedCount.get())

        // 300 ms later (< 600 ms interval) must be throttled
        clock.addAndGet(300L)
        assertNull(coordinator.onAudioChunk(1L, 1L, frame100ms, frame100ms.size))
        assertEquals(1, decodedCount.get())

        // 650 ms after first trigger -> second decode triggers and StableText commits "你好"
        clock.addAndGet(350L)
        assertNull(coordinator.onAudioChunk(1L, 1L, frame100ms, frame100ms.size)) // stable stays "你好" == lastEmitted
        assertEquals(2, decodedCount.get())

        // Next trigger at +600 ms advances stable text to "你好世界"
        clock.addAndGet(600L)
        assertEquals("你好世界", coordinator.onAudioChunk(1L, 1L, frame100ms, frame100ms.size))
        assertEquals(3, decodedCount.get())

        // Snapshot capped to 12s even if >12s audio is fed
        val bigChunk = ByteArray(14 * 16_000 * 2)
        clock.addAndGet(700L)
        coordinator.onAudioChunk(1L, 1L, bigChunk, bigChunk.size)
        assertEquals(12 * 16_000 * 2, decodedSizes.last())

        // Cleanup removes session state cleanly
        assertEquals(1, coordinator.activeSessionCount())
        coordinator.clearSession(1L, 1L)
        assertEquals(0, coordinator.activeSessionCount())
        assertFalse(coordinator.isSessionActive(1L, 1L))
    }

    @Test
    fun sherpaStreamingPcm16LeToFloatArrayHandlesOffsetLengthAndBounds() {
        val pcm = byteArrayOf(
            0x00, 0x00, // 0
            0xFF.toByte(), 0x7F, // +32767
            0x00, 0x80.toByte(), // -32768
            0x55, // trailing odd byte
        )
        val sliced = SherpaStreamingAsrEngine.pcm16LeToFloatArray(pcm, offset = 2, length = 5)
        assertEquals(2, sliced.size)
        assertEquals(32767.0f / 32768.0f, sliced[0], 1e-6f)
        assertEquals(-1.0f, sliced[1], 1e-6f)
        assertEquals(0, SherpaStreamingAsrEngine.pcm16LeToFloatArray(pcm, offset = 10, length = 4).size)
        assertEquals(0, SherpaStreamingAsrEngine.pcm16LeToFloatArray(ByteArray(0)).size)
    }

    @Test
    fun pcm16LeByteAlignerPreservesAlignmentAcrossOddPipeReads() {
        val full = byteArrayOf(
            0x01, 0x02, // sample 0
            0xFF.toByte(), 0x7F, // sample 1
            0x00, 0x80.toByte(), // sample 2
            0x34, 0x12, // sample 3
        )
        val expected = SherpaStreamingAsrEngine.pcm16LeToFloatArray(full)
        val aligner = SherpaStreamingAsrEngine.Pcm16LeByteAligner()
        val combined = mutableListOf<Float>()
        // Split as odd/even boundaries: [1], [3], [2], [1], [1]
        for ((off, len) in listOf(0 to 1, 1 to 3, 4 to 2, 6 to 1, 7 to 1)) {
            val out = aligner.convert(full, off, len)
            for (v in out) combined.add(v)
        }
        assertEquals(expected.size, combined.size)
        for (i in expected.indices) {
            assertEquals("sample $i mismatch", expected[i], combined[i], 1e-6f)
        }

        // Trailing carry byte must be cleared on reset()
        aligner.convert(byteArrayOf(0x7F), 0, 1)
        aligner.reset()
        val afterReset = aligner.convert(byteArrayOf(0x00, 0x00), 0, 2)
        assertEquals(1, afterReset.size)
        assertEquals(0.0f, afterReset[0], 1e-6f)
    }

    @Test
    fun twoPassBackendDoesNotRetryNullCreateSessionAndDropsPartialOnConcurrentCancel() {
        val createCalls = AtomicInteger(0)
        val failingProvider = object : StreamingAsrProvider {
            override val isAvailable: Boolean = true
            override fun createSession(): StreamingAsrSession? {
                createCalls.incrementAndGet()
                return null
            }

            override fun release() = Unit
        }
        val fallbackCalls = AtomicInteger(0)
        val senseVoice = object : WorkerAsrBackend {
            override val isReady: Boolean = true
            override fun onAudioChunk(voiceTxnId: Long, captureId: Long, chunk: ByteArray, length: Int, hotwords: List<String>): String {
                fallbackCalls.incrementAndGet()
                return "sv-fallback"
            }

            override fun finalizeSession(
                voiceTxnId: Long,
                captureId: Long,
                pcmBytes: ByteArray,
                hotwords: List<String>,
                droppedFramesAck: Long,
            ): String = "sv-final"
        }

        val twoPass = TwoPassWorkerAsrBackend(failingProvider, senseVoice)
        val chunk = ByteArray(1600)
        assertEquals("sv-fallback", twoPass.onAudioChunk(10L, 1L, chunk, chunk.size, emptyList()))
        assertEquals("sv-fallback", twoPass.onAudioChunk(10L, 1L, chunk, chunk.size, emptyList()))
        assertEquals("sv-fallback", twoPass.onAudioChunk(10L, 1L, chunk, chunk.size, emptyList()))
        assertEquals("createSession must only be attempted once per session", 1, createCalls.get())
        assertEquals(3, fallbackCalls.get())
        assertEquals("sv-final", twoPass.finalizeSession(10L, 1L, chunk, emptyList(), 0L))

        // After finalizeSession cleans up the session, a new session may retry createSession once
        twoPass.onAudioChunk(11L, 1L, chunk, chunk.size, emptyList())
        assertEquals(2, createCalls.get())
        twoPass.cancelSession(11L, 1L)

        // Concurrent cancel during acceptPcm16Le must not leave stale partial for next finalizeSession
        val enteredAccept = CountDownLatch(1)
        val allowAcceptReturn = CountDownLatch(1)
        val raceProvider = object : StreamingAsrProvider {
            override val isAvailable: Boolean = true
            override fun createSession(): StreamingAsrSession = object : StreamingAsrSession {
                override fun acceptPcm16Le(pcmBytes: ByteArray, offset: Int, length: Int): String {
                    enteredAccept.countDown()
                    allowAcceptReturn.await(2, TimeUnit.SECONDS)
                    return "stale-cancelled-text"
                }

                override fun finish(): String = ""
                override fun reset() = Unit
                override fun close() = Unit
            }

            override fun release() = Unit
        }
        val raceTwoPass = TwoPassWorkerAsrBackend(raceProvider, UnavailableAsrBackend)
        val workerResult = AtomicReference<String?>()
        val worker = Thread {
            workerResult.set(raceTwoPass.onAudioChunk(42L, 7L, chunk, chunk.size, emptyList()))
        }
        worker.start()
        assertTrue(enteredAccept.await(2, TimeUnit.SECONDS))
        raceTwoPass.cancelSession(42L, 7L)
        allowAcceptReturn.countDown()
        worker.join(2_000)
        // A later finalizeSession with no new chunks must see empty string, never stale text
        assertEquals("", raceTwoPass.finalizeSession(42L, 7L, ByteArray(0), emptyList(), 0L))
    }

    @Test
    fun rollingPreviewCoordinatorHandlesNegativeClockAndLongUtteranceWindowCap() {
        val clock = AtomicLong(-50_000L)
        val decodedSizes = mutableListOf<Int>()
        val coordinator = RollingPreviewCoordinator(
            decodeFn = { snapshot ->
                decodedSizes.add(snapshot.size)
                "你好"
            },
            previewExecutor = Executor { it.run() },
            clockMs = { clock.get() },
            minSpeechMs = 450L,
            intervalMs = 600L,
            maxPreviewWindowBytes = 12 * 16_000 * 2,
        )

        val oneSec = ByteArray(16_000 * 2)
        // First trigger with negative monotonic clock must still fire immediately when speechMs >= 450
        assertEquals("你好", coordinator.onAudioChunk(7L, 1L, oneSec, oneSec.size))
        assertEquals(1, decodedSizes.size)

        // Feed 20 seconds total -> snapshot stays strictly capped to 12s even-byte aligned
        repeat(20) {
            clock.addAndGet(700L)
            coordinator.onAudioChunk(7L, 1L, oneSec, oneSec.size)
        }
        assertTrue(decodedSizes.all { it <= 12 * 16_000 * 2 && (it and 1) == 0 })
        coordinator.clearSession(7L, 1L)
    }
}
