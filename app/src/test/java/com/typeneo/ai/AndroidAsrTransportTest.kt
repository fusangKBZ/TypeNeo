package com.typeneo.ai

import android.os.ParcelFileDescriptor
import com.typeneo.contracts.AiScene
import com.typeneo.contracts.AsrScopeTag
import com.typeneo.contracts.AsrStreamListener
import com.typeneo.contracts.AudioCaptureMode
import com.typeneo.contracts.ProviderConfig
import com.typeneo.contracts.RouteBinding
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.PipedInputStream
import java.io.PipedOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executor
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

class AndroidAsrTransportTest {

    // ==================== SYSTEM_OWNED_MIC (SpeechRecognizer) ====================

    @Test
    fun systemAsrRunsOnMainExecutorMapsPartialFinalAndDestroysOnce() {
        val mainExecutorCalls = AtomicInteger(0)
        val mainExecutor = Executor { r ->
            mainExecutorCalls.incrementAndGet()
            r.run()
        }
        val started = AtomicBoolean(false)
        val stopped = AtomicBoolean(false)
        val destroyedCount = AtomicInteger(0)
        val callbackRef = AtomicReference<SystemSpeechRecognizerCallback>()

        val fakeRecognizer = object : SystemSpeechRecognizerPort {
            override fun startListening(hotwords: List<String>, callback: SystemSpeechRecognizerCallback) {
                started.set(true)
                callbackRef.set(callback)
            }
            override fun stopListening() {
                stopped.set(true)
            }
            override fun cancel() = Unit
            override fun destroy() {
                destroyedCount.incrementAndGet()
            }
        }

        val gateway = ByokGateway().apply {
            bindScene(AiScene.ONLINE_ASR, RouteBinding.SystemNativeAsr)
        }
        val transport = AndroidAsrSessionTransport(
            gateway = gateway,
            systemRecognizerFactory = { fakeRecognizer },
            mainLooperExecutor = mainExecutor,
        )
        val router = AsrRouter(gateway = gateway, aiTextClient = AiTextClient(gateway), transport = transport)

        val partials = mutableListOf<String>()
        val finalRef = AtomicReference<String>()
        val handle = router.startSession(
            sessionId = 1L,
            voiceTxnId = 11L,
            captureId = 101L,
            hotwordProvider = { emptyList() },
            listener = object : AsrStreamListener {
                override fun onPartial(voiceTxnId: Long, captureId: Long, text: String) {
                    partials.add(text)
                }
                override fun onFinal(voiceTxnId: Long, captureId: Long, finalText: String, readyMonotonicMs: Long) {
                    finalRef.set(finalText)
                }
                override fun onIncompleteOrFailed(voiceTxnId: Long, captureId: Long, lastPartial: String?, reason: String) = Unit
            },
        )

        assertEquals(AudioCaptureMode.SYSTEM_OWNED_MIC, handle.captureMode)
        assertNull(handle.pcmSinkPipe)
        assertTrue(started.get())
        assertTrue(mainExecutorCalls.get() >= 1)

        callbackRef.get()!!.onPartial("你好")
        router.finishAudio(11L, 101L)
        assertTrue(stopped.get())

        callbackRef.get()!!.onFinal("你好世界")
        assertEquals(listOf("你好"), partials)
        assertEquals("你好世界", finalRef.get())
        assertEquals(1, destroyedCount.get())

        // Subsequent cancel must not double-destroy.
        transport.cancelSession(AsrScopeTag.SYSTEM_ASR, 11L, 101L)
        assertEquals(1, destroyedCount.get())

        router.shutdown()
        transport.shutdown()
    }

    @Test
    fun systemAsrCancelAndErrorDestroyCleanlyAndPreserveLastPartial() {
        val cancelled = AtomicBoolean(false)
        val destroyedCount = AtomicInteger(0)
        val callbackRef = AtomicReference<SystemSpeechRecognizerCallback>()

        val fakeRecognizer = object : SystemSpeechRecognizerPort {
            override fun startListening(hotwords: List<String>, callback: SystemSpeechRecognizerCallback) {
                callbackRef.set(callback)
            }
            override fun stopListening() = Unit
            override fun cancel() {
                cancelled.set(true)
            }
            override fun destroy() {
                destroyedCount.incrementAndGet()
            }
        }

        val transport = AndroidAsrSessionTransport(
            gateway = ByokGateway(),
            systemRecognizerFactory = { fakeRecognizer },
            mainLooperExecutor = Executor { it.run() },
        )

        val failedPartial = AtomicReference<String>()
        val failedReason = AtomicReference<String>()
        transport.openSystemSession(
            voiceTxnId = 12L,
            captureId = 102L,
            hotwords = emptyList(),
            listener = object : AsrStreamListener {
                override fun onPartial(voiceTxnId: Long, captureId: Long, text: String) = Unit
                override fun onFinal(voiceTxnId: Long, captureId: Long, finalText: String, readyMonotonicMs: Long) = Unit
                override fun onIncompleteOrFailed(voiceTxnId: Long, captureId: Long, lastPartial: String?, reason: String) {
                    failedPartial.set(lastPartial)
                    failedReason.set(reason)
                }
            },
        )
        callbackRef.get()!!.onPartial("草稿")
        callbackRef.get()!!.onError(7, "ERROR_NO_MATCH")
        assertEquals("草稿", failedPartial.get())
        assertEquals("SYSTEM_ASR_ERROR_7: ERROR_NO_MATCH", failedReason.get())
        assertEquals(1, destroyedCount.get())

        // Cancel lifecycle
        destroyedCount.set(0)
        transport.openSystemSession(
            voiceTxnId = 13L,
            captureId = 103L,
            hotwords = emptyList(),
            listener = noopListener(),
        )
        transport.cancelSession(AsrScopeTag.SYSTEM_ASR, 13L, 103L)
        assertTrue(cancelled.get())
        assertEquals(1, destroyedCount.get())

        transport.shutdown()
    }

    // ==================== OFFLINE_SENSEVOICE (:ai_worker pipe invariant) ====================

    @Test
    fun offlineSessionClosesLocalReadPipeFdImmediatelyAfterOpenReturnsAndOffCallerThread() {
        val callerThread = Thread.currentThread()
        val ipcThreadRef = AtomicReference<Thread>()
        val events = mutableListOf<String>()
        val eventLatch = CountDownLatch(2)
        val droppedReported = AtomicReference<Long>()
        val deadlineReported = AtomicReference<Long>()
        val cancelledReported = AtomicBoolean(false)
        val workerCbRef = AtomicReference<WorkerBinderAsrCallback>()

        val fakeWorker = object : AiWorkerServicePort {
            override fun openAsrSession(
                voiceTxnId: Long,
                captureId: Long,
                readPipeFd: ParcelFileDescriptor?,
                sampleRateHz: Int,
                channelCount: Int,
                pcmBitDepth: Int,
                localOnlyHotwords: List<String>,
                callback: WorkerBinderAsrCallback,
            ) {
                ipcThreadRef.set(Thread.currentThread())
                assertEquals(16_000, sampleRateHz)
                assertEquals(1, channelCount)
                assertEquals(16, pcmBitDepth)
                workerCbRef.set(callback)
                synchronized(events) { events.add("openAsrSession") }
                eventLatch.countDown()
            }
            override fun reportDroppedFrames(voiceTxnId: Long, captureId: Long, droppedFramesTotal: Long) {
                droppedReported.set(droppedFramesTotal)
            }
            override fun finishAudioDeadline(voiceTxnId: Long, captureId: Long, deadlineMs: Long) {
                deadlineReported.set(deadlineMs)
            }
            override fun cancelAsrSession(voiceTxnId: Long, captureId: Long) {
                cancelledReported.set(true)
            }
        }

        val fakePfd = allocateDummyPfd()
        val transport = AndroidAsrSessionTransport(
            gateway = ByokGateway(),
            workerProvider = { fakeWorker },
            pipeCloser = { fd ->
                assertTrue(fd === fakePfd)
                synchronized(events) { events.add("readPipeFd.close") }
                eventLatch.countDown()
            },
        )

        val finalRef = AtomicReference<String>()
        transport.openOfflineSession(
            voiceTxnId = 20L,
            captureId = 200L,
            readPipeFd = fakePfd,
            hotwords = listOf("术语A"),
            listener = object : AsrStreamListener {
                override fun onPartial(voiceTxnId: Long, captureId: Long, text: String) = Unit
                override fun onFinal(voiceTxnId: Long, captureId: Long, finalText: String, readyMonotonicMs: Long) {
                    finalRef.set(finalText)
                }
                override fun onIncompleteOrFailed(voiceTxnId: Long, captureId: Long, lastPartial: String?, reason: String) = Unit
            },
        )

        assertTrue(eventLatch.await(2, TimeUnit.SECONDS))
        assertEquals(listOf("openAsrSession", "readPipeFd.close"), events)
        assertTrue("IPC must not block caller thread", ipcThreadRef.get() !== callerThread)

        workerCbRef.get()!!.onFinalResult(20L, 200L, "离线识别完成", 3L)
        assertEquals("离线识别完成", finalRef.get())

        // Verify dropped frames / deadline / cancel forwarding on a live session
        val livePfd = allocateDummyPfd()
        val openLatch = CountDownLatch(1)
        val liveTransport = AndroidAsrSessionTransport(
            gateway = ByokGateway(),
            workerProvider = {
                object : AiWorkerServicePort by fakeWorker {
                    override fun openAsrSession(
                        voiceTxnId: Long,
                        captureId: Long,
                        readPipeFd: ParcelFileDescriptor?,
                        sampleRateHz: Int,
                        channelCount: Int,
                        pcmBitDepth: Int,
                        localOnlyHotwords: List<String>,
                        callback: WorkerBinderAsrCallback,
                    ) {
                        openLatch.countDown()
                    }
                }
            },
            pipeCloser = {},
        )
        liveTransport.openOfflineSession(21L, 201L, livePfd, emptyList(), noopListener())
        assertTrue(openLatch.await(2, TimeUnit.SECONDS))
        liveTransport.reportDroppedFrames(AsrScopeTag.OFFLINE_SENSEVOICE, 21L, 201L, 9L)
        liveTransport.finishAudio(AsrScopeTag.OFFLINE_SENSEVOICE, 21L, 201L, 2500L)
        liveTransport.cancelSession(AsrScopeTag.OFFLINE_SENSEVOICE, 21L, 201L)
        Thread.sleep(100)
        assertEquals(9L, droppedReported.get())
        assertEquals(2500L, deadlineReported.get())
        assertTrue(cancelledReported.get())

        transport.shutdown()
        liveTransport.shutdown()
    }

    @Test
    fun offlineSessionStillClosesReadPipeFdWhenOpenThrowsOrWorkerUnavailable() {
        val closedOnThrow = CountDownLatch(1)
        val failedOnThrow = CountDownLatch(1)
        val pfd1 = allocateDummyPfd()
        val throwingTransport = AndroidAsrSessionTransport(
            gateway = ByokGateway(),
            workerProvider = {
                object : AiWorkerServicePort {
                    override fun openAsrSession(
                        voiceTxnId: Long,
                        captureId: Long,
                        readPipeFd: ParcelFileDescriptor?,
                        sampleRateHz: Int,
                        channelCount: Int,
                        pcmBitDepth: Int,
                        localOnlyHotwords: List<String>,
                        callback: WorkerBinderAsrCallback,
                    ): Unit = throw RuntimeException("DeadObjectException")
                    override fun reportDroppedFrames(voiceTxnId: Long, captureId: Long, droppedFramesTotal: Long) = Unit
                    override fun finishAudioDeadline(voiceTxnId: Long, captureId: Long, deadlineMs: Long) = Unit
                    override fun cancelAsrSession(voiceTxnId: Long, captureId: Long) = Unit
                }
            },
            pipeCloser = { closedOnThrow.countDown() },
        )
        throwingTransport.openOfflineSession(
            voiceTxnId = 30L,
            captureId = 300L,
            readPipeFd = pfd1,
            hotwords = emptyList(),
            listener = object : AsrStreamListener {
                override fun onPartial(voiceTxnId: Long, captureId: Long, text: String) = Unit
                override fun onFinal(voiceTxnId: Long, captureId: Long, finalText: String, readyMonotonicMs: Long) = Unit
                override fun onIncompleteOrFailed(voiceTxnId: Long, captureId: Long, lastPartial: String?, reason: String) {
                    if (reason.startsWith("WORKER_IPC_FAILED")) failedOnThrow.countDown()
                }
            },
        )
        assertTrue("readPipeFd MUST close even if openAsrSession throws", closedOnThrow.await(2, TimeUnit.SECONDS))
        assertTrue(failedOnThrow.await(2, TimeUnit.SECONDS))
        throwingTransport.shutdown()

        val closedWhenNull = AtomicBoolean(false)
        val failedWhenNull = AtomicBoolean(false)
        val pfd2 = allocateDummyPfd()
        val nullWorkerTransport = AndroidAsrSessionTransport(
            gateway = ByokGateway(),
            workerProvider = { null },
            pipeCloser = { closedWhenNull.set(true) },
        )
        nullWorkerTransport.openOfflineSession(
            voiceTxnId = 31L,
            captureId = 301L,
            readPipeFd = pfd2,
            hotwords = emptyList(),
            listener = object : AsrStreamListener {
                override fun onPartial(voiceTxnId: Long, captureId: Long, text: String) = Unit
                override fun onFinal(voiceTxnId: Long, captureId: Long, finalText: String, readyMonotonicMs: Long) = Unit
                override fun onIncompleteOrFailed(voiceTxnId: Long, captureId: Long, lastPartial: String?, reason: String) {
                    failedWhenNull.set(reason == "WORKER_UNAVAILABLE")
                }
            },
        )
        assertTrue(closedWhenNull.get())
        assertTrue(failedWhenNull.get())
        nullWorkerTransport.shutdown()
    }

    // ==================== CLOUD_ASR (WAV header + MockWebServer + Reauth + Cancel) ====================

    @Test
    fun wavHeaderMatches16kHz16BitMonoSpecExactly() {
        val pcm = byteArrayOf(0x01, 0x02, 0x03, 0x04, 0x05, 0x06)
        val wav = AndroidAsrSessionTransport.buildWavBytes(pcm)
        assertEquals(44 + pcm.size, wav.size)

        val buf = ByteBuffer.wrap(wav).order(ByteOrder.LITTLE_ENDIAN)
        assertEquals("RIFF", String(wav, 0, 4, Charsets.US_ASCII))
        assertEquals(36 + pcm.size, buf.getInt(4))
        assertEquals("WAVE", String(wav, 8, 4, Charsets.US_ASCII))
        assertEquals("fmt ", String(wav, 12, 4, Charsets.US_ASCII))
        assertEquals(16, buf.getInt(16)) // PCM subchunk size
        assertEquals(1, buf.getShort(20).toInt()) // PCM format
        assertEquals(1, buf.getShort(22).toInt()) // mono
        assertEquals(16_000, buf.getInt(24)) // sample rate
        assertEquals(32_000, buf.getInt(28)) // byte rate
        assertEquals(2, buf.getShort(32).toInt()) // block align
        assertEquals(16, buf.getShort(34).toInt()) // bits per sample
        assertEquals("data", String(wav, 36, 4, Charsets.US_ASCII))
        assertEquals(pcm.size, buf.getInt(40))
        assertArrayEquals(pcm, wav.copyOfRange(44, wav.size))
    }

    @Test
    fun cloudAsrUploadsWavMultipartWithFilteredHotwordsAndParsesTranscript() {
        val server = MockWebServer()
        server.start()
        try {
            server.enqueue(
                MockResponse()
                    .setResponseCode(200)
                    .setHeader("Content-Type", "application/json")
                    .setBody("""{"text":"你好，云端转写成功"}"""),
            )

            val baseUrl = server.url("/v1").toString().trimEnd('/')
            val gateway = ByokGateway()
            gateway.saveProvider(
                ProviderConfig(
                    id = "cloud-asr",
                    name = "CloudASR",
                    isBuiltinPreset = false,
                    baseUrl = baseUrl,
                    authorizedBaseUrl = baseUrl,
                    credRef = null,
                    chatModelId = "chat-m",
                    asrModelId = "whisper-1",
                    presetModels = emptyList(),
                ),
                rawApiKeyUpdate = "sk-cloud-secret-123",
            )

            val pcm = ByteArray(320) { (it % 127).toByte() }
            val transport = AndroidAsrSessionTransport(
                gateway = gateway,
                pipeStreamOpener = { ByteArrayInputStream(pcm) },
                pipeCloser = {},
            )

            val finalLatch = CountDownLatch(1)
            val finalRef = AtomicReference<String>()
            transport.openCloudSession(
                providerId = "cloud-asr",
                voiceTxnId = 40L,
                captureId = 400L,
                readPipeFd = allocateDummyPfd(),
                hotwords = listOf("TypeNeo", "小鹤双拼"),
                listener = object : AsrStreamListener {
                    override fun onPartial(voiceTxnId: Long, captureId: Long, text: String) = Unit
                    override fun onFinal(voiceTxnId: Long, captureId: Long, finalText: String, readyMonotonicMs: Long) {
                        finalRef.set(finalText)
                        finalLatch.countDown()
                    }
                    override fun onIncompleteOrFailed(voiceTxnId: Long, captureId: Long, lastPartial: String?, reason: String) = Unit
                },
            )

            assertTrue(finalLatch.await(3, TimeUnit.SECONDS))
            assertEquals("你好，云端转写成功", finalRef.get())

            val req = server.takeRequest(2, TimeUnit.SECONDS)
            assertNotNull(req)
            assertEquals("/v1/audio/transcriptions", req!!.path)
            assertEquals("Bearer sk-cloud-secret-123", req.getHeader("Authorization"))
            val bodyStr = req.body.readUtf8()
            assertTrue(bodyStr.contains("name=\"model\""))
            assertTrue(bodyStr.contains("whisper-1"))
            assertTrue(bodyStr.contains("name=\"prompt\""))
            assertTrue(bodyStr.contains("TypeNeo, 小鹤双拼"))
            assertTrue(bodyStr.contains("filename=\"audio.wav\""))
            assertTrue(bodyStr.contains("RIFF"))
            assertTrue(bodyStr.contains("WAVE"))

            transport.shutdown()
        } finally {
            server.shutdown()
        }
    }

    @Test
    fun cloudAsrRejectsEndpointReauthRequiredWithoutSendingHttpRequest() {
        val server = MockWebServer()
        server.start()
        try {
            val originalUrl = server.url("/v1").toString().trimEnd('/')
            val changedUrl = server.url("/evil").toString().trimEnd('/')
            val gateway = ByokGateway()
            gateway.saveProvider(
                ProviderConfig(
                    id = "reauth-p",
                    name = "ReauthP",
                    isBuiltinPreset = false,
                    baseUrl = originalUrl,
                    authorizedBaseUrl = originalUrl,
                    credRef = null,
                    chatModelId = "m",
                    asrModelId = "whisper-1",
                    presetModels = emptyList(),
                ),
                rawApiKeyUpdate = "sk-keep-safe",
            )
            // Mutate baseUrl WITHOUT calling authorizeEndpointChange
            gateway.saveProvider(
                gateway.getProvider("reauth-p")!!.copy(baseUrl = changedUrl),
            )

            val closed = AtomicBoolean(false)
            val reasonRef = AtomicReference<String>()
            val transport = AndroidAsrSessionTransport(
                gateway = gateway,
                pipeStreamOpener = { ByteArrayInputStream(byteArrayOf(1, 2, 3, 4)) },
                pipeCloser = { closed.set(true) },
            )
            transport.openCloudSession(
                providerId = "reauth-p",
                voiceTxnId = 50L,
                captureId = 500L,
                readPipeFd = allocateDummyPfd(),
                hotwords = emptyList(),
                listener = object : AsrStreamListener {
                    override fun onPartial(voiceTxnId: Long, captureId: Long, text: String) = Unit
                    override fun onFinal(voiceTxnId: Long, captureId: Long, finalText: String, readyMonotonicMs: Long) = Unit
                    override fun onIncompleteOrFailed(voiceTxnId: Long, captureId: Long, lastPartial: String?, reason: String) {
                        reasonRef.set(reason)
                    }
                },
            )

            assertTrue(closed.get())
            assertTrue(reasonRef.get()?.startsWith("ENDPOINT_REAUTH_REQUIRED") == true)
            assertEquals("Zero HTTP requests may be sent before endpoint re-auth", 0, server.requestCount)
            transport.shutdown()
        } finally {
            server.shutdown()
        }
    }

    @Test
    fun cloudAsrCancelAbortsSessionWithoutEmittingCallbacks() {
        val gateway = ByokGateway()
        gateway.saveProvider(
            ProviderConfig(
                id = "cancel-p",
                name = "CancelP",
                isBuiltinPreset = false,
                baseUrl = "https://example.invalid/v1",
                authorizedBaseUrl = "https://example.invalid/v1",
                credRef = null,
                chatModelId = "m",
                asrModelId = "whisper-1",
                presetModels = emptyList(),
            ),
            rawApiKeyUpdate = "sk-cancel-test",
        )

        val pipeOut = PipedOutputStream()
        val pipeIn = PipedInputStream(pipeOut)
        val callbackCount = AtomicInteger(0)
        val closed = CountDownLatch(1)

        val transport = AndroidAsrSessionTransport(
            gateway = gateway,
            pipeStreamOpener = { pipeIn },
            pipeCloser = { closed.countDown() },
        )

        transport.openCloudSession(
            providerId = "cancel-p",
            voiceTxnId = 60L,
            captureId = 600L,
            readPipeFd = allocateDummyPfd(),
            hotwords = emptyList(),
            listener = object : AsrStreamListener {
                override fun onPartial(voiceTxnId: Long, captureId: Long, text: String) {
                    callbackCount.incrementAndGet()
                }
                override fun onFinal(voiceTxnId: Long, captureId: Long, finalText: String, readyMonotonicMs: Long) {
                    callbackCount.incrementAndGet()
                }
                override fun onIncompleteOrFailed(voiceTxnId: Long, captureId: Long, lastPartial: String?, reason: String) {
                    callbackCount.incrementAndGet()
                }
            },
        )

        pipeOut.write(byteArrayOf(1, 2, 3, 4))
        pipeOut.flush()
        transport.cancelSession(AsrScopeTag.CLOUD_ASR, 60L, 600L)
        assertTrue(closed.await(2, TimeUnit.SECONDS))
        Thread.sleep(80)
        assertEquals(0, callbackCount.get())
        try {
            pipeOut.close()
        } catch (_: Throwable) {
        }
        transport.shutdown()
    }

    @Test
    fun postReleaseBatchFallbackNeverAllowsSystemAsrAndSupportsCloudAsr() {
        val server = MockWebServer()
        server.start()
        try {
            server.enqueue(
                MockResponse()
                    .setResponseCode(200)
                    .setHeader("Content-Type", "application/json")
                    .setBody("""{"text":"batch fallback ok"}"""),
            )
            val baseUrl = server.url("/v1").toString().trimEnd('/')
            val gateway = ByokGateway()
            gateway.saveProvider(
                ProviderConfig(
                    id = "fb-cloud",
                    name = "FallbackCloud",
                    isBuiltinPreset = false,
                    baseUrl = baseUrl,
                    authorizedBaseUrl = baseUrl,
                    credRef = null,
                    chatModelId = "m",
                    asrModelId = "whisper-1",
                    presetModels = emptyList(),
                ),
                rawApiKeyUpdate = "sk-fb-secret",
            )
            val transport = AndroidAsrSessionTransport(gateway = gateway)

            // SYSTEM_ASR MUST ALWAYS return false.
            assertFalse(
                transport.submitPostReleaseBatchFallback(
                    targetScope = AsrScopeTag.SYSTEM_ASR,
                    targetProviderId = null,
                    voiceTxnId = 70L,
                    captureId = 700L,
                    bufferedPcm = byteArrayOf(1, 2, 3, 4),
                    hotwords = emptyList(),
                    listener = noopListener(),
                ),
            )

            // CLOUD_ASR batch fallback succeeds with MockWebServer.
            val latch = CountDownLatch(1)
            val textRef = AtomicReference<String>()
            val accepted = transport.submitPostReleaseBatchFallback(
                targetScope = AsrScopeTag.CLOUD_ASR,
                targetProviderId = "fb-cloud",
                voiceTxnId = 71L,
                captureId = 701L,
                bufferedPcm = ByteArray(160) { 7 },
                hotwords = listOf("安全热词"),
                listener = object : AsrStreamListener {
                    override fun onPartial(voiceTxnId: Long, captureId: Long, text: String) = Unit
                    override fun onFinal(voiceTxnId: Long, captureId: Long, finalText: String, readyMonotonicMs: Long) {
                        textRef.set(finalText)
                        latch.countDown()
                    }
                    override fun onIncompleteOrFailed(voiceTxnId: Long, captureId: Long, lastPartial: String?, reason: String) = Unit
                },
            )
            assertTrue(accepted)
            assertTrue(latch.await(3, TimeUnit.SECONDS))
            assertEquals("batch fallback ok", textRef.get())

            val req = server.takeRequest(2, TimeUnit.SECONDS)!!
            assertEquals("/v1/audio/transcriptions", req.path)
            assertTrue(req.body.readUtf8().contains("安全热词"))

            transport.shutdown()
        } finally {
            server.shutdown()
        }
    }

    private fun allocateDummyPfd(): ParcelFileDescriptor {
        return ParcelFileDescriptor(null)
    }

    @Test
    fun multiProviderCloudAsrDispatchesSiliconFlowDashScopeAndDoubaoWithSpeakers() {
        val server = MockWebServer()
        server.start()
        try {
            val baseUrl = server.url("/api").toString().trimEnd('/')
            val gateway = ByokGateway()

            // 1. SiliconFlow SenseVoice (multipart /audio/transcriptions)
            gateway.saveProvider(
                ProviderConfig(
                    id = "siliconflow",
                    name = "硅基流动 SenseVoice",
                    isBuiltinPreset = true,
                    baseUrl = baseUrl,
                    authorizedBaseUrl = baseUrl,
                    credRef = null,
                    chatModelId = "Qwen/Qwen2.5-7B-Instruct",
                    asrModelId = "FunAudioLLM/SenseVoiceSmall",
                    presetModels = emptyList(),
                ),
                rawApiKeyUpdate = "sk-sf-test",
            )
            gateway.authorizeEndpointChange("siliconflow", baseUrl)
            server.enqueue(
                MockResponse()
                    .setResponseCode(200)
                    .setHeader("Content-Type", "application/json")
                    .setBody("""{"text":"硅基流动识别成功"}"""),
            )
            val transport = AndroidAsrSessionTransport(gateway = gateway)
            val wav = AndroidAsrSessionTransport.buildWavBytes(ByteArray(320))
            val sfRes = transport.transcribeWavWithSpeakers(wav, "siliconflow").getOrThrow()
            assertEquals("硅基流动识别成功", sfRes.text)
            val sfReq = server.takeRequest(2, TimeUnit.SECONDS)!!
            assertEquals("/api/audio/transcriptions", sfReq.path)
            assertTrue(sfReq.body.readUtf8().contains("FunAudioLLM/SenseVoiceSmall"))

            // 2. DashScope Qwen3-ASR (input_audio Base64 JSON to /chat/completions)
            gateway.saveProvider(
                ProviderConfig(
                    id = "dashscope",
                    name = "阿里云百炼 Qwen3-ASR",
                    isBuiltinPreset = true,
                    baseUrl = baseUrl,
                    authorizedBaseUrl = baseUrl,
                    credRef = null,
                    chatModelId = "qwen-plus",
                    asrModelId = "qwen3-asr-flash",
                    presetModels = emptyList(),
                ),
                rawApiKeyUpdate = "sk-ds-test",
            )
            gateway.authorizeEndpointChange("dashscope", baseUrl)
            server.enqueue(
                MockResponse()
                    .setResponseCode(200)
                    .setHeader("Content-Type", "application/json")
                    .setBody("""{"choices":[{"message":{"content":"百炼 Qwen3 识别成功"}}]}"""),
            )
            val dsRes = transport.transcribeWavWithSpeakers(wav, "dashscope").getOrThrow()
            assertEquals("百炼 Qwen3 识别成功", dsRes.text)
            val dsReq = server.takeRequest(2, TimeUnit.SECONDS)!!
            assertEquals("/api/chat/completions", dsReq.path)
            val dsBody = dsReq.body.readUtf8()
            assertTrue(dsBody.contains("qwen3-asr-flash"))
            assertTrue(dsBody.contains("input_audio"))

            // 3. Volcengine Doubao Flash ASR (AppID:AccessKey + native speaker utterances)
            gateway.saveProvider(
                ProviderConfig(
                    id = "doubao_asr",
                    name = "火山豆包极速 ASR",
                    isBuiltinPreset = true,
                    baseUrl = baseUrl,
                    authorizedBaseUrl = baseUrl,
                    credRef = null,
                    chatModelId = "",
                    asrModelId = "volc.bigasr.auc_turbo",
                    presetModels = emptyList(),
                ),
                rawApiKeyUpdate = "app123:access456",
            )
            gateway.authorizeEndpointChange("doubao_asr", baseUrl)
            server.enqueue(
                MockResponse()
                    .setResponseCode(200)
                    .setHeader("Content-Type", "application/json")
                    .setBody(
                        """{"result":{"text":"大家好我是张三我是李四","utterances":[{"text":"大家好我是张三","start_time":0,"end_time":1200,"additions":{"speaker":"1"}},{"text":"我是李四","start_time":1300,"end_time":2400,"additions":{"speaker":"2"}}]}}""",
                    ),
            )
            val dbRes = transport.transcribeWavWithSpeakers(wav, "doubao_asr").getOrThrow()
            assertEquals(2, dbRes.segments.size)
            assertEquals("发言人 1", dbRes.segments[0].speaker)
            assertEquals("大家好我是张三", dbRes.segments[0].text)
            assertEquals("发言人 2", dbRes.segments[1].speaker)
            assertEquals("我是李四", dbRes.segments[1].text)
            val dbReq = server.takeRequest(2, TimeUnit.SECONDS)!!
            assertEquals("/api/recognize/flash", dbReq.path)
            assertEquals("app123", dbReq.getHeader("X-Api-App-Key"))
            assertEquals("access456", dbReq.getHeader("X-Api-Access-Key"))
            assertEquals("volc.bigasr.auc_turbo", dbReq.getHeader("X-Api-Resource-Id"))
            assertEquals("-1", dbReq.getHeader("X-Api-Sequence"))
            assertTrue(dbReq.body.readUtf8().contains("\"enable_speaker_info\":true"))

            transport.shutdown()
        } finally {
            server.shutdown()
        }
    }

    @Test
    fun minimaxCloudAsrUsesSpeechToTextEndpointWithResponseFormatAndNestedJsonParsing() {
        val server = MockWebServer()
        server.start()
        try {
            server.enqueue(
                MockResponse()
                    .setResponseCode(200)
                    .setHeader("Content-Type", "application/json")
                    .setBody("""{"data":{"text":"MiniMax 语音转写成功"}}"""),
            )
            val baseUrl = server.url("/v1").toString().trimEnd('/')
            val gateway = ByokGateway()
            gateway.saveProvider(
                ProviderConfig(
                    id = "minimax",
                    name = "MiniMax",
                    isBuiltinPreset = true,
                    baseUrl = baseUrl,
                    authorizedBaseUrl = baseUrl,
                    credRef = null,
                    chatModelId = "MiniMax-M2.5",
                    asrModelId = "asr-1.0",
                    presetModels = listOf("MiniMax-M2.5"),
                ),
                rawApiKeyUpdate = "sk-mm-secret",
            )
            gateway.authorizeEndpointChange("minimax", baseUrl)

            // Verify no double-append when baseUrl already ends with /speech_to_text
            val (noDupEndpoint, isMm) = AndroidAsrSessionTransport.resolveCloudAsrEndpoint(
                gateway.getProvider("minimax")!!.copy(baseUrl = "$baseUrl/speech_to_text"),
                "asr-1.0",
            )
            assertTrue(isMm)
            assertEquals("$baseUrl/speech_to_text", noDupEndpoint)

            // Verify segments fallback parsing (top-level & nested data.segments) and empty top-level fallback
            assertEquals(
                "你好世界",
                AndroidAsrSessionTransport.extractTranscriptText("""{"segments":[{"text":"你好"},{"text":"世界"}]}"""),
            )
            assertEquals(
                "你好",
                AndroidAsrSessionTransport.extractTranscriptText("""{"text":"","data":{"text":"你好"}}"""),
            )
            assertEquals(
                "嵌套片段",
                AndroidAsrSessionTransport.extractTranscriptText("""{"text":"","data":{"segments":[{"text":"嵌套"},{"text":"片段"}]}}"""),
            )
            assertEquals(
                "",
                AndroidAsrSessionTransport.extractTranscriptText("""{"text":""}"""),
            )

            val pcm = ByteArray(320) { 1 }
            val transport = AndroidAsrSessionTransport(
                gateway = gateway,
                pipeStreamOpener = { ByteArrayInputStream(pcm) },
                pipeCloser = {},
            )
            val latch = CountDownLatch(1)
            val textRef = AtomicReference<String>()
            transport.openCloudSession(
                providerId = "minimax",
                voiceTxnId = 80L,
                captureId = 800L,
                readPipeFd = allocateDummyPfd(),
                hotwords = emptyList(),
                listener = object : AsrStreamListener {
                    override fun onPartial(voiceTxnId: Long, captureId: Long, text: String) = Unit
                    override fun onFinal(voiceTxnId: Long, captureId: Long, finalText: String, readyMonotonicMs: Long) {
                        textRef.set(finalText)
                        latch.countDown()
                    }
                    override fun onIncompleteOrFailed(voiceTxnId: Long, captureId: Long, lastPartial: String?, reason: String) = Unit
                },
            )
            assertTrue(latch.await(3, TimeUnit.SECONDS))
            assertEquals("MiniMax 语音转写成功", textRef.get())

            val req = server.takeRequest(2, TimeUnit.SECONDS)!!
            assertEquals("/v1/speech_to_text", req.path)
            assertEquals("Bearer sk-mm-secret", req.getHeader("Authorization"))
            val body = req.body.readUtf8()
            assertTrue(body.contains("name=\"response_format\""))
            assertTrue(body.contains("json"))
            assertTrue(body.contains("name=\"model\""))
            assertTrue(body.contains("asr-1.0"))
            assertTrue(body.contains("filename=\"audio.wav\""))
            transport.shutdown()
        } finally {
            server.shutdown()
        }
    }

    private fun noopListener(): AsrStreamListener = object : AsrStreamListener {
        override fun onPartial(voiceTxnId: Long, captureId: Long, text: String) = Unit
        override fun onFinal(voiceTxnId: Long, captureId: Long, finalText: String, readyMonotonicMs: Long) = Unit
        override fun onIncompleteOrFailed(voiceTxnId: Long, captureId: Long, lastPartial: String?, reason: String) = Unit
    }
}
