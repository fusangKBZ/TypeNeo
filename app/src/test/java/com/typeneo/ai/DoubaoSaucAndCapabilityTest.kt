package com.typeneo.ai

import com.typeneo.ai.gateway.AiGatewayRoutingStore
import com.typeneo.contracts.AiScene
import com.typeneo.contracts.AsrStreamListener
import com.typeneo.contracts.ProbeErrorKind
import com.typeneo.contracts.ProviderConfig
import com.typeneo.contracts.RouteBinding
import com.typeneo.di.InMemoryPrefStore
import com.typeneo.settings.InMemoryPersonalDictRepository
import com.typeneo.settings.OfflinePackItem
import com.typeneo.settings.OverviewSettingsController
import com.typeneo.settings.OverviewUiState
import com.typeneo.settings.ProbeActionOutcome
import com.typeneo.settings.ProviderEditorController
import com.typeneo.settings.SaveActionOutcome
import com.typeneo.settings.VoiceSolutionPreset
import com.typeneo.worker.StreamingAsrProvider
import com.typeneo.worker.StreamingAsrSession
import kotlinx.coroutines.runBlocking
import okhttp3.OkHttpClient
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import okio.ByteString
import okio.ByteString.Companion.toByteString
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.PipedInputStream
import java.io.PipedOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference
import java.util.zip.GZIPInputStream
import java.util.zip.GZIPOutputStream

class DoubaoSaucAndCapabilityTest {

    // ==================== 1. AsrCapabilityResolver ====================

    @Test
    fun capabilityResolverCoversAllProtocolsAndRequiredLocalPacks() {
        val doubaoProvider = ProviderConfig(
            id = "doubao_asr",
            name = "火山豆包语音 ASR",
            isBuiltinPreset = true,
            baseUrl = "https://openspeech.bytedance.com/api/v3/auc/bigmodel",
            authorizedBaseUrl = "https://openspeech.bytedance.com/api/v3/auc/bigmodel",
            credRef = "ref",
            chatModelId = "",
            asrModelId = "volc.seedasr.sauc.duration",
            presetModels = emptyList(),
        )
        val sauc2Duration = AsrCapabilityResolver.resolveCloudProfile(doubaoProvider)
        assertEquals(AsrTransportProtocol.DOUBAO_SAUC_WS, sauc2Duration.protocol)
        assertTrue(sauc2Duration.supportsNativeStreaming)
        assertTrue(sauc2Duration.supportsSessionDiarization)
        assertTrue(sauc2Duration.supportsHotwords)
        assertFalse(sauc2Duration.needsLocalStreamingPreview)
        assertFalse(sauc2Duration.needsLocalSpeakerDiarization)
        assertEquals(emptyList<String>(), AsrCapabilityResolver.requiredLocalPackIds(sauc2Duration))
        assertEquals(
            listOf("streaming_asr", "asr", "speaker"),
            AsrCapabilityResolver.requiredLocalPackIds(sauc2Duration, forOfflineOnly = true),
        )

        val sauc2Concurrent = AsrCapabilityResolver.resolveCloudProfile(
            doubaoProvider,
            modelIdOverride = "volc.seedasr.sauc.concurrent",
        )
        assertEquals(AsrTransportProtocol.DOUBAO_SAUC_WS, sauc2Concurrent.protocol)

        val sauc1 = AsrCapabilityResolver.resolveCloudProfile(
            doubaoProvider,
            modelIdOverride = "volc.bigasr.sauc.duration",
        )
        assertEquals(AsrTransportProtocol.DOUBAO_SAUC_WS, sauc1.protocol)
        assertEquals(
            AndroidAsrSessionTransport.Companion.CloudAsrProviderKind.DOUBAO_SAUC_WS,
            AndroidAsrSessionTransport.resolveCloudAsrKind(doubaoProvider, "volc.bigasr.sauc.duration"),
        )

        val customWs = doubaoProvider.copy(
            id = "custom_ws",
            baseUrl = "wss://example.com/custom/asr",
            asrModelId = "custom-model",
        )
        assertTrue(AsrCapabilityResolver.isDoubaoSaucModel("custom-model", customWs.baseUrl))
        assertEquals(
            AsrTransportProtocol.DOUBAO_SAUC_WS,
            AsrCapabilityResolver.resolveCloudProfile(customWs).protocol,
        )

        val doubaoFlash = AsrCapabilityResolver.resolveCloudProfile(
            doubaoProvider,
            modelIdOverride = "volc.bigasr.auc_turbo",
        )
        assertEquals(AsrTransportProtocol.DOUBAO_FLASH_HTTP, doubaoFlash.protocol)
        assertFalse(doubaoFlash.supportsNativeStreaming)
        assertFalse(doubaoFlash.supportsSessionDiarization)
        assertFalse(doubaoFlash.supportsHotwords)
        assertTrue(doubaoFlash.needsLocalStreamingPreview)
        assertTrue(doubaoFlash.needsLocalSpeakerDiarization)
        assertEquals(listOf("streaming_asr", "speaker"), AsrCapabilityResolver.requiredLocalPackIds(doubaoFlash))

        val deepseek = AsrCapabilityResolver.resolveCloudProfile(
            ProviderConfig(
                id = "deepseek",
                name = "DeepSeek",
                isBuiltinPreset = true,
                baseUrl = "https://api.deepseek.com/v1",
                authorizedBaseUrl = "https://api.deepseek.com/v1",
                credRef = "ref",
                chatModelId = "deepseek-chat",
                asrModelId = "deepseek-asr",
                presetModels = emptyList(),
            ),
        )
        assertEquals(AsrTransportProtocol.DEEPSEEK_HTTP, deepseek.protocol)
        assertTrue(deepseek.needsLocalStreamingPreview)
        assertTrue(deepseek.needsLocalSpeakerDiarization)
        assertEquals(listOf("streaming_asr", "speaker"), AsrCapabilityResolver.requiredLocalPackIds(deepseek))

        val dashscope = AsrCapabilityResolver.resolveCloudProfile(
            ProviderConfig(
                id = "dashscope",
                name = "DashScope",
                isBuiltinPreset = true,
                baseUrl = "https://dashscope.aliyuncs.com/compatible-mode/v1",
                authorizedBaseUrl = "https://dashscope.aliyuncs.com/compatible-mode/v1",
                credRef = "ref",
                chatModelId = "qwen-plus",
                asrModelId = "qwen3-asr-flash",
                presetModels = emptyList(),
            ),
        )
        assertEquals(AsrTransportProtocol.DASHSCOPE_CHAT_HTTP, dashscope.protocol)
        assertEquals(listOf("streaming_asr", "speaker"), AsrCapabilityResolver.requiredLocalPackIds(dashscope))

        val openai = AsrCapabilityResolver.resolveCloudProfile(
            ProviderConfig(
                id = "siliconflow",
                name = "SiliconFlow",
                isBuiltinPreset = true,
                baseUrl = "https://api.siliconflow.cn/v1",
                authorizedBaseUrl = "https://api.siliconflow.cn/v1",
                credRef = "ref",
                chatModelId = "Qwen/Qwen3-8B",
                asrModelId = "FunAudioLLM/SenseVoiceSmall",
                presetModels = emptyList(),
            ),
        )
        assertEquals(AsrTransportProtocol.OPENAI_MULTIPART_HTTP, openai.protocol)
        assertEquals(listOf("streaming_asr", "speaker"), AsrCapabilityResolver.requiredLocalPackIds(openai))

        val offline = AsrCapabilityResolver.resolveForBinding(RouteBinding.OfflineOnly)
        assertEquals(AsrTransportProtocol.OFFLINE_SENSEVOICE, offline.protocol)
        assertTrue(offline.supportsHotwords)
        assertEquals(listOf("streaming_asr", "asr", "speaker"), AsrCapabilityResolver.requiredLocalPackIds(offline))

        val sys = AsrCapabilityResolver.resolveForBinding(RouteBinding.SystemNativeAsr)
        assertEquals(AsrTransportProtocol.SYSTEM_NATIVE, sys.protocol)
        assertTrue(sys.supportsNativeStreaming)
        assertFalse(sys.supportsSessionDiarization)
        assertFalse(sys.needsLocalSpeakerDiarization)
        assertEquals(emptyList<String>(), AsrCapabilityResolver.requiredLocalPackIds(sys))
    }

    // ==================== 2. DoubaoSaucWebSocketClient Protocol ====================

    @Test
    fun saucUrlResolutionAndDualAuthHeaders() {
        assertEquals(
            DoubaoSaucWebSocketClient.DEFAULT_SAUC_WS_URL,
            DoubaoSaucWebSocketClient.resolveSaucWsUrl("https://openspeech.bytedance.com/api/v3/auc/bigmodel"),
        )
        assertEquals(
            "wss://openspeech.bytedance.com/api/v3/sauc/bigmodel_async",
            DoubaoSaucWebSocketClient.resolveSaucWsUrl("https://openspeech.bytedance.com/api/v3/sauc/bigmodel_async"),
        )
        assertEquals(
            "ws://127.0.0.1:8080/api/v3/sauc/bigmodel_async",
            DoubaoSaucWebSocketClient.resolveSaucWsUrl("ws://127.0.0.1:8080/api/v3/sauc/bigmodel_async"),
        )

        val singleKeyReq = DoubaoSaucWebSocketClient.buildHandshakeRequest(
            DoubaoSaucWebSocketClient.SaucSessionConfig(
                wsUrl = "wss://openspeech.bytedance.com/api/v3/sauc/bigmodel_async",
                apiKey = "single-api-key-123",
                resourceId = "volc.seedasr.sauc.duration",
                requestSpeakerInfo = true,
            ),
            requestId = "req-1",
            connectId = "conn-1",
        )
        assertEquals("single-api-key-123", singleKeyReq.header("X-Api-Key"))
        assertNull(singleKeyReq.header("X-Api-App-Key"))
        assertNull(singleKeyReq.header("X-Api-Access-Key"))
        assertEquals("volc.seedasr.sauc.duration", singleKeyReq.header("X-Api-Resource-Id"))
        assertEquals("req-1", singleKeyReq.header("X-Api-Request-Id"))
        assertEquals("conn-1", singleKeyReq.header("X-Api-Connect-Id"))

        val pairKeyReq = DoubaoSaucWebSocketClient.buildHandshakeRequest(
            DoubaoSaucWebSocketClient.SaucSessionConfig(
                wsUrl = "wss://openspeech.bytedance.com/api/v3/sauc/bigmodel_async",
                apiKey = "123456:secret-token",
                resourceId = "volc.bigasr.sauc.duration",
                requestSpeakerInfo = false,
            ),
        )
        assertNull(pairKeyReq.header("X-Api-Key"))
        assertEquals("123456", pairKeyReq.header("X-Api-App-Key"))
        assertEquals("secret-token", pairKeyReq.header("X-Api-Access-Key"))
        assertEquals("volc.bigasr.sauc.duration", pairKeyReq.header("X-Api-Resource-Id"))
    }

    @Test
    fun saucBinaryFrameEncodingAndDecodingRoundTrip() {
        val payload = DoubaoSaucWebSocketClient.buildFullClientRequestPayload(
            DoubaoSaucWebSocketClient.SaucSessionConfig(
                wsUrl = DoubaoSaucWebSocketClient.DEFAULT_SAUC_WS_URL,
                apiKey = "k",
                resourceId = "volc.seedasr.sauc.duration",
                requestSpeakerInfo = true,
                hotwords = listOf("TypeNeo", "小鹤双拼"),
            ),
        )
        val reqObj = payload.getJSONObject("request")
        assertTrue(reqObj.getBoolean("enable_speaker_info"))
        assertTrue(reqObj.getBoolean("enable_nonstream"))
        assertEquals("200", reqObj.getString("ssd_version"))
        assertEquals("full", reqObj.getString("result_type"))
        val contextStr = reqObj.getJSONObject("corpus").getString("context")
        assertTrue(contextStr.contains("TypeNeo"))
        assertTrue(contextStr.contains("小鹤双拼"))

        // When requestSpeakerInfo=false, enable_nonstream and ssd_version MUST be omitted.
        val dictationPayload = DoubaoSaucWebSocketClient.buildFullClientRequestPayload(
            DoubaoSaucWebSocketClient.SaucSessionConfig(
                wsUrl = DoubaoSaucWebSocketClient.DEFAULT_SAUC_WS_URL,
                apiKey = "k",
                resourceId = "volc.seedasr.sauc.duration",
                requestSpeakerInfo = false,
            ),
        )
        val dictationReqObj = dictationPayload.getJSONObject("request")
        assertFalse(dictationReqObj.getBoolean("enable_speaker_info"))
        assertFalse(dictationReqObj.has("enable_nonstream"))
        assertFalse(dictationReqObj.has("ssd_version"))

        val fullFrame = DoubaoSaucWebSocketClient.buildFullClientRequestFrame(payload, sequence = 1)
        assertEquals(0x11.toByte(), fullFrame[0])
        assertEquals(0x11.toByte(), fullFrame[1])
        assertEquals(0x11.toByte(), fullFrame[2])
        assertEquals(0x00.toByte(), fullFrame[3])
        val bbFull = ByteBuffer.wrap(fullFrame).order(ByteOrder.BIG_ENDIAN)
        assertEquals(1, bbFull.getInt(4))
        val gzLen = bbFull.getInt(8)
        assertEquals(fullFrame.size - 12, gzLen)
        val unzippedJson = JSONObject(gunzip(fullFrame.copyOfRange(12, fullFrame.size)).toString(Charsets.UTF_8))
        assertEquals("pcm", unzippedJson.getJSONObject("audio").getString("format"))

        val pcm = ByteArray(100) { (it % 120).toByte() }
        val midFrame = DoubaoSaucWebSocketClient.buildAudioChunkFrame(pcm, 0, pcm.size, sequence = 2, isLast = false)
        assertEquals(0x21.toByte(), midFrame[1])
        assertEquals(2, ByteBuffer.wrap(midFrame).order(ByteOrder.BIG_ENDIAN).getInt(4))

        val lastFrame = DoubaoSaucWebSocketClient.buildAudioChunkFrame(pcm, 0, pcm.size, sequence = 3, isLast = true)
        assertEquals(0x23.toByte(), lastFrame[1])
        assertEquals(-3, ByteBuffer.wrap(lastFrame).order(ByteOrder.BIG_ENDIAN).getInt(4))

        // Parse gzipped FULL_SERVER_RESPONSE with sequence and top-level + additions speaker
        val respJson = JSONObject().put(
            "result",
            JSONObject()
                .put("text", "你好世界")
                .put(
                    "utterances",
                    JSONArray()
                        .put(
                            JSONObject()
                                .put("text", "你好")
                                .put("definite", true)
                                .put("start_time", 0)
                                .put("end_time", 800)
                                .put("speaker", "1"),
                        )
                        .put(
                            JSONObject()
                                .put("text", "世界")
                                .put("definite", false)
                                .put("start_time", 800)
                                .put("end_time", 1500)
                                .put("additions", JSONObject().put("speaker", "2")),
                        ),
                ),
        )
        val gzRespFrame = buildServerResponseFrame(
            json = respJson,
            flags = 0x01,
            sequence = 2,
            gzipped = true,
        )
        val ev1 = DoubaoSaucWebSocketClient.parseServerFrame(gzRespFrame) as DoubaoSaucWebSocketClient.SaucServerEvent.Response
        assertEquals("你好世界", ev1.text)
        assertFalse(ev1.isFinalPacket)
        assertEquals(2, ev1.sequence)
        assertEquals(2, ev1.utterances.size)
        assertEquals("1", ev1.utterances[0].speaker)
        assertTrue(ev1.utterances[0].definite)
        assertEquals("2", ev1.utterances[1].speaker)
        assertFalse(ev1.utterances[1].definite)

        // Parse uncompressed final response wrapped in payload_msg with speaker_id
        val finalJson = JSONObject().put(
            "payload_msg",
            JSONObject().put(
                "result",
                JSONObject()
                    .put("text", "完成")
                    .put(
                        "utterances",
                        JSONArray().put(
                            JSONObject()
                                .put("text", "完成")
                                .put("definite", true)
                                .put("speaker_id", "3"),
                        ),
                    ),
            ),
        )
        val plainFinalFrame = buildServerResponseFrame(
            json = finalJson,
            flags = 0x03,
            sequence = -3,
            gzipped = false,
        )
        val ev2 = DoubaoSaucWebSocketClient.parseServerFrame(plainFinalFrame) as DoubaoSaucWebSocketClient.SaucServerEvent.Response
        assertTrue(ev2.isFinalPacket)
        assertEquals("完成", ev2.text)
        assertEquals("3", ev2.utterances[0].speaker)

        // Parse SERVER_ERROR_RESPONSE
        val errFrame = buildServerErrorFrame(code = 45000001, message = "Invalid resource")
        val evErr = DoubaoSaucWebSocketClient.parseServerFrame(errFrame) as DoubaoSaucWebSocketClient.SaucServerEvent.Error
        assertEquals(45000001, evErr.code)
        assertEquals("Invalid resource", evErr.message)

        // Truncated frame returns null safely
        assertNull(DoubaoSaucWebSocketClient.parseServerFrame(byteArrayOf(0x11, 0x91.toByte())))
    }

    // ==================== 3. End-to-End MockWebServer + Transport Bypass ====================

    @Test
    fun openCloudSessionStreamsViaDoubaoSaucAndBypassesLocalZipformer() {
        val server = MockWebServer()
        val receivedFrames = mutableListOf<ByteArray>()
        val handshakeResourceId = AtomicReference<String>()
        val handshakeAppKey = AtomicReference<String>()
        val handshakeAccessKey = AtomicReference<String>()
        val serverGotLastFrame = CountDownLatch(1)

        server.enqueue(
            MockResponse().withWebSocketUpgrade(object : WebSocketListener() {
                override fun onOpen(webSocket: WebSocket, response: Response) {
                    handshakeResourceId.set(response.request.header("X-Api-Resource-Id"))
                    handshakeAppKey.set(response.request.header("X-Api-App-Key"))
                    handshakeAccessKey.set(response.request.header("X-Api-Access-Key"))
                }

                override fun onMessage(webSocket: WebSocket, bytes: ByteString) {
                    val arr = bytes.toByteArray()
                    receivedFrames.add(arr)
                    val msgType = (arr[1].toInt() ushr 4) and 0x0F
                    val flags = arr[1].toInt() and 0x0F
                    if (msgType == 0x2) {
                        val isLast = (flags and 0x02) != 0
                        if (!isLast) {
                            val partial = buildServerResponseFrame(
                                json = JSONObject().put(
                                    "result",
                                    JSONObject().put("text", "正在说话"),
                                ),
                                flags = 0x01,
                                sequence = 2,
                                gzipped = true,
                            )
                            webSocket.send(partial.toByteString())
                        } else {
                            val finalResp = buildServerResponseFrame(
                                json = JSONObject().put(
                                    "result",
                                    JSONObject().put("text", "正在说话，已完成。"),
                                ),
                                flags = 0x03,
                                sequence = -3,
                                gzipped = true,
                            )
                            webSocket.send(finalResp.toByteString())
                            webSocket.close(1000, "done")
                            serverGotLastFrame.countDown()
                        }
                    }
                }

                override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                    webSocket.close(code, reason)
                }
            }),
        )
        server.start()
        try {
            val wsUrl = server.url("/api/v3/sauc/bigmodel_async").toString().replace("http://", "ws://")
            val gateway = ByokGateway()
            val provider = ProviderConfig(
                id = "doubao_asr",
                name = "火山豆包语音 ASR",
                isBuiltinPreset = true,
                baseUrl = wsUrl,
                authorizedBaseUrl = wsUrl,
                credRef = null,
                chatModelId = "",
                asrModelId = "volc.seedasr.sauc.duration",
                presetModels = emptyList(),
            )
            gateway.saveProvider(provider, "app123:tok456")
            gateway.authorizeEndpointChange("doubao_asr", wsUrl)

            val previewCreateCount = AtomicInteger(0)
            val fakePreviewProvider = object : StreamingAsrProvider {
                override val isAvailable: Boolean = true
                override fun createSession(): StreamingAsrSession {
                    previewCreateCount.incrementAndGet()
                    error("Local Zipformer MUST NOT be instantiated for Doubao SAUC!")
                }
                override fun release() = Unit
            }

            val pipedIn = PipedInputStream(65536)
            val pipedOut = PipedOutputStream(pipedIn)
            val dummyFd = android.os.ParcelFileDescriptor(null) // not opened because pipeStreamOpener is overridden
            val transport = AndroidAsrSessionTransport(
                gateway = gateway,
                httpClient = OkHttpClient(),
                pipeStreamOpener = { pipedIn },
                pipeCloser = { _ -> },
                streamingPreviewProvider = fakePreviewProvider,
            )

            val partials = mutableListOf<String>()
            val finalRef = AtomicReference<String>()
            val failedRef = AtomicReference<String>()
            val doneLatch = CountDownLatch(1)

            transport.openCloudSession(
                providerId = "doubao_asr",
                voiceTxnId = 10L,
                captureId = 20L,
                readPipeFd = dummyFd,
                hotwords = listOf("TypeNeo"),
                listener = object : AsrStreamListener {
                    override fun onPartial(voiceTxnId: Long, captureId: Long, text: String) {
                        synchronized(partials) { partials.add(text) }
                    }

                    override fun onFinal(
                        voiceTxnId: Long,
                        captureId: Long,
                        finalText: String,
                        readyMonotonicMs: Long,
                    ) {
                        finalRef.set(finalText)
                        doneLatch.countDown()
                    }

                    override fun onIncompleteOrFailed(
                        voiceTxnId: Long,
                        captureId: Long,
                        lastPartial: String?,
                        reason: String,
                    ) {
                        failedRef.set(reason)
                        doneLatch.countDown()
                    }
                },
            )

            // Write 8000 bytes (audible non-zero PCM > AUDIO_FRAME_BYTES 6400B)
            val audiblePcm = ByteArray(8000) { i -> ((i * 37) % 120).toByte() }
            pipedOut.write(audiblePcm)
            pipedOut.flush()
            Thread.sleep(250L)
            pipedOut.close()

            assertTrue("Expected server to receive final frame", serverGotLastFrame.await(5, TimeUnit.SECONDS))
            assertTrue("Expected onFinal callback", doneLatch.await(5, TimeUnit.SECONDS))
            assertNull("Unexpected failure: ${failedRef.get()}", failedRef.get())
            assertEquals("正在说话，已完成。", finalRef.get())
            assertTrue("Expected partial callback from cloud WS, got $partials", partials.contains("正在说话"))
            assertEquals(0, previewCreateCount.get())
            assertEquals("volc.seedasr.sauc.duration", handshakeResourceId.get())
            assertEquals("app123", handshakeAppKey.get())
            assertEquals("tok456", handshakeAccessKey.get())
            assertTrue("Expected full client req + audio frames, got ${receivedFrames.size}", receivedFrames.size >= 3)

            transport.shutdown()
        } finally {
            server.shutdown()
        }
    }

    @Test
    fun openCloudSessionPreservesBufferedPcmOnSaucErrorForFallback() {
        val server = MockWebServer()
        server.enqueue(
            MockResponse().withWebSocketUpgrade(object : WebSocketListener() {
                override fun onMessage(webSocket: WebSocket, bytes: ByteString) {
                    val arr = bytes.toByteArray()
                    val msgType = (arr[1].toInt() ushr 4) and 0x0F
                    if (msgType == 0x2) {
                        val errFrame = buildServerErrorFrame(code = 45000099, message = "quota exceeded")
                        webSocket.send(errFrame.toByteString())
                        webSocket.close(1011, "error")
                    }
                }

                override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                    webSocket.close(code, reason)
                }
            }),
        )
        server.start()
        try {
            val wsUrl = server.url("/api/v3/sauc/bigmodel_async").toString().replace("http://", "ws://")
            val gateway = ByokGateway()
            gateway.saveProvider(
                ProviderConfig(
                    id = "doubao_asr",
                    name = "火山豆包语音 ASR",
                    isBuiltinPreset = true,
                    baseUrl = wsUrl,
                    authorizedBaseUrl = wsUrl,
                    credRef = null,
                    chatModelId = "",
                    asrModelId = "volc.seedasr.sauc.duration",
                    presetModels = emptyList(),
                ),
                "single-key",
            )
            gateway.authorizeEndpointChange("doubao_asr", wsUrl)

            val pipedIn = PipedInputStream(65536)
            val pipedOut = PipedOutputStream(pipedIn)
            val transport = AndroidAsrSessionTransport(
                gateway = gateway,
                httpClient = OkHttpClient(),
                pipeStreamOpener = { pipedIn },
                pipeCloser = { _ -> },
            )

            val failedReason = AtomicReference<String>()
            val doneLatch = CountDownLatch(1)
            transport.openCloudSession(
                providerId = "doubao_asr",
                voiceTxnId = 99L,
                captureId = 88L,
                readPipeFd = android.os.ParcelFileDescriptor(null),
                hotwords = emptyList(),
                listener = object : AsrStreamListener {
                    override fun onPartial(voiceTxnId: Long, captureId: Long, text: String) = Unit
                    override fun onFinal(
                        voiceTxnId: Long,
                        captureId: Long,
                        finalText: String,
                        readyMonotonicMs: Long,
                    ) {
                        doneLatch.countDown()
                    }

                    override fun onIncompleteOrFailed(
                        voiceTxnId: Long,
                        captureId: Long,
                        lastPartial: String?,
                        reason: String,
                    ) {
                        failedReason.set(reason)
                        doneLatch.countDown()
                    }
                },
            )

            val audiblePcm = ByteArray(8000) { i -> ((i * 29) % 120).toByte() }
            pipedOut.write(audiblePcm)
            pipedOut.flush()
            Thread.sleep(200L)
            pipedOut.close()

            assertTrue("Expected failure callback", doneLatch.await(5, TimeUnit.SECONDS))
            assertNotNull(failedReason.get())
            assertTrue("Expected DOUBAO_SAUC_ERROR, got ${failedReason.get()}", failedReason.get()!!.contains("45000099"))
            val buffered = transport.getBufferedPcm(99L, 88L)
            assertNotNull("Buffered PCM should be preserved for post-release fallback", buffered)
            assertEquals(8000, buffered!!.size)

            transport.shutdown()
        } finally {
            server.shutdown()
        }
    }

    @Test
    fun byokProbePerformsWebSocketHandshakeForDoubaoSauc() = runBlocking {
        val server = MockWebServer()
        server.enqueue(
            MockResponse().withWebSocketUpgrade(object : WebSocketListener() {
                override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                    webSocket.close(code, reason)
                }
            }),
        )
        server.enqueue(MockResponse().setResponseCode(401).setBody("Unauthorized"))
        server.start()
        try {
            val wsUrl = server.url("/api/v3/sauc/bigmodel_async").toString().replace("http://", "ws://")
            val gateway = ByokGateway()
            gateway.saveProvider(
                ProviderConfig(
                    id = "doubao_asr",
                    name = "火山豆包语音 ASR",
                    isBuiltinPreset = true,
                    baseUrl = wsUrl,
                    authorizedBaseUrl = wsUrl,
                    credRef = null,
                    chatModelId = "",
                    asrModelId = "volc.seedasr.sauc.duration",
                    presetModels = emptyList(),
                ),
                "app:secret",
            )
            gateway.authorizeEndpointChange("doubao_asr", wsUrl)

            val okReport = gateway.probeProvider("doubao_asr")
            assertTrue("Expected probe success: ${okReport.detail}", okReport.chatOk)
            assertTrue(okReport.asrCapable)
            assertEquals(ProbeErrorKind.NONE, okReport.errorKind)

            val failReport = gateway.probeProvider("doubao_asr")
            assertFalse(failReport.chatOk)
            assertEquals(ProbeErrorKind.AUTH_FAILED, failReport.errorKind)
        } finally {
            server.shutdown()
        }
    }

    // ==================== 4. Settings ViewModel Capability Orchestration ====================

    @Test
    fun settingsControllerOrchestratesMissingPacksAndActivePresetByCapability() {
        val allMissing = OverviewUiState.defaultOfflinePacks().map { it.copy(downloaded = false) }
        val doubaoProvider = ProviderConfig(
            id = "doubao_asr",
            name = "火山豆包语音 ASR",
            isBuiltinPreset = true,
            baseUrl = "https://openspeech.bytedance.com/api/v3/auc/bigmodel",
            authorizedBaseUrl = "https://openspeech.bytedance.com/api/v3/auc/bigmodel",
            credRef = "ref",
            chatModelId = "",
            asrModelId = "volc.seedasr.sauc.duration",
            presetModels = emptyList(),
        )
        val saucCap = AsrCapabilityResolver.resolveCloudProfile(doubaoProvider)
        val flashCap = AsrCapabilityResolver.resolveCloudProfile(doubaoProvider, "volc.bigasr.auc_turbo")

        // Doubao SAUC requires 0 missing local packs for cloud/hybrid presets!
        assertEquals(
            emptyList<String>(),
            OverviewSettingsController.missingPackIdsFor(VoiceSolutionPreset.HYBRID_FLAGSHIP, allMissing, saucCap),
        )
        assertEquals(
            emptyList<String>(),
            OverviewSettingsController.missingPackIdsFor(VoiceSolutionPreset.CLOUD_LIGHTWEIGHT, allMissing, saucCap),
        )
        // Doubao Flash HTTP still requires streaming_asr + speaker!
        assertEquals(
            listOf("streaming_asr", "speaker"),
            OverviewSettingsController.missingPackIdsFor(VoiceSolutionPreset.HYBRID_FLAGSHIP, allMissing, flashCap),
        )
        // Default null activeCapability retains backward-compatible behavior.
        assertEquals(
            listOf("streaming_asr", "speaker"),
            OverviewSettingsController.missingPackIdsFor(VoiceSolutionPreset.HYBRID_FLAGSHIP, allMissing),
        )

        // Active voice solution detects HYBRID_FLAGSHIP for native-streaming cloud even without local worker/streaming pack.
        assertEquals(
            VoiceSolutionPreset.HYBRID_FLAGSHIP,
            OverviewSettingsController.detectActiveVoiceSolution(
                asrBinding = RouteBinding.Provider("doubao_asr"),
                streamingReady = false,
                senseVoiceReady = false,
                workerEnabled = false,
                activeCapability = saucCap,
            ),
        )
        assertEquals(
            VoiceSolutionPreset.CLOUD_LIGHTWEIGHT,
            OverviewSettingsController.detectActiveVoiceSolution(
                asrBinding = RouteBinding.Provider("doubao_asr"),
                streamingReady = false,
                senseVoiceReady = false,
                workerEnabled = false,
                activeCapability = flashCap,
            ),
        )

        // Controller integrates routingStore model override into state.activeAsrCapability
        val gateway = ByokGateway()
        gateway.saveProvider(doubaoProvider, "app:key")
        gateway.bindScene(AiScene.ONLINE_ASR, RouteBinding.Provider("doubao_asr"))
        val routingStore = AiGatewayRoutingStore()
        val prefStore = InMemoryPrefStore()
        val dictRepo = InMemoryPersonalDictRepository()
        val ctrl = OverviewSettingsController(
            prefStore = prefStore,
            byokGateway = gateway,
            dictRepository = dictRepo,
            aiGatewayRoutingStore = routingStore,
        )
        assertEquals(AsrTransportProtocol.DOUBAO_SAUC_WS, ctrl.state.value.activeAsrCapability.protocol)
        assertEquals(VoiceSolutionPreset.HYBRID_FLAGSHIP, ctrl.state.value.activeVoiceSolution)

        routingStore.setPrimaryModelOverride(AiScene.ONLINE_ASR, "volc.bigasr.auc_turbo")
        ctrl.refresh()
        assertEquals(AsrTransportProtocol.DOUBAO_FLASH_HTTP, ctrl.state.value.activeAsrCapability.protocol)
        assertEquals(VoiceSolutionPreset.CLOUD_LIGHTWEIGHT, ctrl.state.value.activeVoiceSolution)

        // Non-cloud activeCapability (SYSTEM_NATIVE / OFFLINE_SENSEVOICE) must NOT erase HYBRID_FLAGSHIP requirements.
        val sysCap = AsrCapabilityResolver.resolveForBinding(RouteBinding.SystemNativeAsr)
        val offlineCap = AsrCapabilityResolver.resolveForBinding(RouteBinding.OfflineOnly)
        assertEquals(
            VoiceSolutionPreset.HYBRID_FLAGSHIP.requiredPackIds,
            OverviewSettingsController.missingPackIdsFor(VoiceSolutionPreset.HYBRID_FLAGSHIP, allMissing, sysCap),
        )
        assertEquals(
            VoiceSolutionPreset.HYBRID_FLAGSHIP.requiredPackIds,
            OverviewSettingsController.missingPackIdsFor(VoiceSolutionPreset.HYBRID_FLAGSHIP, allMissing, offlineCap),
        )
    }

    // ==================== 5. Meeting SAUC Utterance Tracker & HTTP Guard ====================

    @Test
    fun saucUtteranceTrackerHandlesOutOfOrderDefinitesFinalClearAndSpeakerContinuity() {
        val tracker = com.typeneo.ime.meeting.MeetingRecorderController.Companion.SaucUtteranceTracker(
            initialBaseOffsetMs = 1_000L,
        )

        // Frame 1: idx=1 becomes definite BEFORE idx=0 (out-of-order definite!)
        val u1 = tracker.onResponse(
            DoubaoSaucWebSocketClient.SaucServerEvent.Response(
                text = "你好世界",
                utterances = listOf(
                    DoubaoSaucWebSocketClient.SaucUtterance("你好", definite = false, startMs = 0L, endMs = 800L, speaker = "1"),
                    DoubaoSaucWebSocketClient.SaucUtterance("世界", definite = true, startMs = 800L, endMs = 2_000L, speaker = "2"),
                ),
                isFinalPacket = false,
            ),
            nowOffsetMs = 3_000L,
        )
        assertEquals(1, u1.committed.size)
        assertEquals("发言人 A", u1.committed[0].speakerId)
        assertEquals("世界", u1.committed[0].text)
        assertEquals(1_800L, u1.committed[0].startOffsetMs)
        assertEquals(3_000L, u1.committed[0].endOffsetMs)
        assertEquals("你好", u1.partialText)

        // Frame 2: idx=0 now becomes definite (endMs 800 < 2000 must NOT be dropped!), idx=1 repeated (must dedup!)
        val u2 = tracker.onResponse(
            DoubaoSaucWebSocketClient.SaucServerEvent.Response(
                text = "你好世界",
                utterances = listOf(
                    DoubaoSaucWebSocketClient.SaucUtterance("你好", definite = true, startMs = 0L, endMs = 800L, speaker = "1"),
                    DoubaoSaucWebSocketClient.SaucUtterance("世界", definite = true, startMs = 800L, endMs = 2_000L, speaker = "2"),
                ),
                isFinalPacket = false,
            ),
            nowOffsetMs = 3_200L,
        )
        assertEquals(1, u2.committed.size)
        assertEquals("发言人 B", u2.committed[0].speakerId)
        assertEquals("你好", u2.committed[0].text)
        assertEquals(1_000L, u2.committed[0].startOffsetMs)
        assertEquals(1_800L, u2.committed[0].endOffsetMs)
        assertEquals("", u2.partialText)

        // Frame 3: isFinalPacket commits trailing non-definite utterance AND clears partialText (no ghost partial!)
        val u3 = tracker.onResponse(
            DoubaoSaucWebSocketClient.SaucServerEvent.Response(
                text = "你好世界再见",
                utterances = listOf(
                    DoubaoSaucWebSocketClient.SaucUtterance("你好", definite = true, startMs = 0L, endMs = 800L, speaker = "1"),
                    DoubaoSaucWebSocketClient.SaucUtterance("世界", definite = true, startMs = 800L, endMs = 2_000L, speaker = "2"),
                    DoubaoSaucWebSocketClient.SaucUtterance("再见", definite = false, startMs = 2_000L, endMs = 2_600L, speaker = "1"),
                ),
                isFinalPacket = true,
            ),
            nowOffsetMs = 3_600L,
        )
        assertEquals(1, u3.committed.size)
        assertEquals("再见", u3.committed[0].text)
        assertEquals("发言人 B", u3.committed[0].speakerId)
        assertEquals("", u3.partialText)

        // Pause/resume or reconnect preserves speaker label mapping while resetting dedup & advancing base offset
        tracker.resetForNewConnection(baseOffsetMs = 10_000L)
        val u4 = tracker.onResponse(
            DoubaoSaucWebSocketClient.SaucServerEvent.Response(
                text = "继续会议",
                utterances = listOf(
                    DoubaoSaucWebSocketClient.SaucUtterance("继续", definite = true, startMs = 0L, endMs = 0L, speaker = "1"),
                    DoubaoSaucWebSocketClient.SaucUtterance("会议", definite = true, startMs = 0L, endMs = 0L, speaker = "2"),
                ),
                isFinalPacket = false,
            ),
            nowOffsetMs = 11_000L,
        )
        assertEquals(2, u4.committed.size)
        assertEquals("发言人 B", u4.committed[0].speakerId) // speaker "1" kept consistent
        assertEquals("发言人 A", u4.committed[1].speakerId) // speaker "2" kept consistent
        assertEquals(10_000L, u4.committed[0].startOffsetMs)
    }

    @Test
    fun transcribeWavWithSpeakersFailsCleanlyForDoubaoSaucModel() {
        val gateway = ByokGateway()
        val wsUrl = "wss://openspeech.bytedance.com/api/v3/sauc/bigmodel_async"
        gateway.saveProvider(
            ProviderConfig(
                id = "doubao_asr",
                name = "火山豆包语音 ASR",
                isBuiltinPreset = true,
                baseUrl = wsUrl,
                authorizedBaseUrl = wsUrl,
                credRef = null,
                chatModelId = "",
                asrModelId = "volc.seedasr.sauc.duration",
                presetModels = emptyList(),
            ),
            "app:key",
        )
        gateway.authorizeEndpointChange("doubao_asr", wsUrl)
        val transport = AndroidAsrSessionTransport(gateway = gateway, httpClient = OkHttpClient())
        val wav = AndroidAsrSessionTransport.buildWavBytes(ByteArray(3200))
        val res = transport.transcribeWavWithSpeakers(wavBytes = wav, providerId = "doubao_asr")
        assertTrue(res.isFailure)
        assertTrue(res.exceptionOrNull()?.message.orEmpty().contains("DOUBAO_SAUC_WS"))
    }

    // ==================== 6. Doubao Realtime 2.5 Protocol, Transport, Probe & Migration ====================

    @Test
    fun realtimeCapabilityResolverAndPayloadBuildersMatchSpec() {
        val doubaoProvider = ProviderConfig(
            id = "doubao_asr",
            name = "火山豆包语音 ASR",
            isBuiltinPreset = true,
            baseUrl = "https://openspeech.bytedance.com/api/v3/auc/bigmodel",
            authorizedBaseUrl = "https://openspeech.bytedance.com/api/v3/auc/bigmodel",
            credRef = "ref",
            chatModelId = "",
            asrModelId = "seed-asr-realtime-2.5-261225",
            presetModels = emptyList(),
        )
        val rt25 = AsrCapabilityResolver.resolveCloudProfile(doubaoProvider)
        assertEquals(AsrTransportProtocol.DOUBAO_REALTIME_WS, rt25.protocol)
        assertTrue(AsrCapabilityResolver.isCloudStreamingWs(rt25.protocol))
        assertTrue(AsrCapabilityResolver.isCloudStreamingWs(AsrTransportProtocol.DOUBAO_SAUC_WS))
        assertFalse(AsrCapabilityResolver.isCloudStreamingWs(AsrTransportProtocol.DOUBAO_FLASH_HTTP))
        assertTrue(rt25.supportsNativeStreaming)
        assertTrue(rt25.supportsSessionDiarization)
        assertTrue(rt25.supportsHotwords)
        assertFalse(rt25.needsLocalStreamingPreview)
        assertFalse(rt25.needsLocalSpeakerDiarization)
        assertEquals(emptyList<String>(), AsrCapabilityResolver.requiredLocalPackIds(rt25))

        val rt20 = AsrCapabilityResolver.resolveCloudProfile(doubaoProvider, "seed-asr-realtime-2.0")
        assertEquals(AsrTransportProtocol.DOUBAO_REALTIME_WS, rt20.protocol)
        assertEquals(
            AndroidAsrSessionTransport.Companion.CloudAsrProviderKind.DOUBAO_REALTIME_WS,
            AndroidAsrSessionTransport.resolveCloudAsrKind(doubaoProvider, "seed-asr-realtime-2.5-261225"),
        )

        // URL resolution
        assertEquals(
            DoubaoRealtimeWebSocketClient.DEFAULT_REALTIME_WS_URL,
            DoubaoRealtimeWebSocketClient.resolveRealtimeWsUrl(""),
        )
        assertEquals(
            DoubaoRealtimeWebSocketClient.DEFAULT_REALTIME_WS_URL,
            DoubaoRealtimeWebSocketClient.resolveRealtimeWsUrl("https://openspeech.bytedance.com/api/v3/auc/bigmodel"),
        )
        assertEquals(
            DoubaoRealtimeWebSocketClient.DEFAULT_REALTIME_WS_URL,
            DoubaoRealtimeWebSocketClient.resolveRealtimeWsUrl("wss://openspeech.bytedance.com/api/v3/sauc/bigmodel_async"),
        )
        assertEquals(
            "wss://openspeech.bytedance.com/api/v3/speech-to-text/realtime",
            DoubaoRealtimeWebSocketClient.resolveRealtimeWsUrl("https://openspeech.bytedance.com/api/v3/speech-to-text/realtime"),
        )
        assertEquals(
            "ws://127.0.0.1:9999/api/v3/speech-to-text/realtime",
            DoubaoRealtimeWebSocketClient.resolveRealtimeWsUrl("http://127.0.0.1:9999/api/v3/speech-to-text/realtime"),
        )
        assertEquals(
            "ws://localhost:8765/custom",
            DoubaoRealtimeWebSocketClient.resolveRealtimeWsUrl("http://localhost:8765/custom"),
        )

        // Handshake sends ONLY X-Api-Key (no SAUC headers)
        val req = DoubaoRealtimeWebSocketClient.buildHandshakeRequest(
            DoubaoRealtimeWebSocketClient.RealtimeSessionConfig(
                apiKey = "rt-secret-key",
            ),
        )
        assertEquals("rt-secret-key", req.header("X-Api-Key"))
        assertNull(req.header("X-Api-Resource-Id"))
        assertNull(req.header("X-Api-App-Key"))
        assertNull(req.header("X-Api-Access-Key"))

        // Dictation payload for 2.0: NO mode, NO turn_detection, noise_suppression=1, keywords included
        val dictationPayload = DoubaoRealtimeWebSocketClient.buildSessionCreatePayload(
            DoubaoRealtimeWebSocketClient.RealtimeSessionConfig(
                apiKey = "k",
                modelId = "seed-asr-realtime-2.0",
                scenario = "ime",
                useServerVad = false,
                delay = "medium",
                noiseSuppression = 1,
                requestSpeakerInfo = false,
                hotwords = listOf("TypeNeo", "小鹤双拼", "TypeNeo"),
            ),
            eventId = "evt_test_1",
        )
        assertEquals("session.create", dictationPayload.getString("type"))
        val dSession = dictationPayload.getJSONObject("session")
        assertEquals("transcription", dSession.getString("type"))
        assertFalse(dSession.has("mode"))
        val dInput = dSession.getJSONObject("audio").getJSONObject("input")
        assertFalse(dInput.has("turn_detection"))
        val dTrans = dInput.getJSONObject("transcription")
        assertEquals("seed-asr-realtime-2.0", dTrans.getString("model"))
        assertEquals("medium", dTrans.getString("delay"))
        assertFalse(dTrans.has("mode"))
        assertEquals(2, dTrans.getJSONArray("keywords").length())
        val dExtReq = dictationPayload.getJSONObject("extension").getJSONObject("request")
        assertEquals("ime", dExtReq.getString("recognition_scenario"))
        assertEquals(1, dExtReq.getInt("noise_suppression"))
        assertFalse(dExtReq.getBoolean("enable_speaker_info"))
        assertFalse(dExtReq.has("enable_speaker_context"))
        assertFalse(dExtReq.has("speaker_context_id"))

        // Meeting payload: server_vad, delay coerced from low->high when speaker info enabled, enable_speaker_context
        val meetingPayload = DoubaoRealtimeWebSocketClient.buildSessionCreatePayload(
            DoubaoRealtimeWebSocketClient.RealtimeSessionConfig(
                apiKey = "k",
                modelId = "seed-asr-realtime-2.5-261225",
                scenario = "meeting",
                useServerVad = true,
                silenceDurationMs = 800,
                delay = "low",
                noiseSuppression = 0,
                requestSpeakerInfo = true,
                enableSpeakerContext = true,
                speakerContextId = null,
            ),
            eventId = "evt_test_2",
        )
        val mInput = meetingPayload.getJSONObject("session").getJSONObject("audio").getJSONObject("input")
        assertEquals("high", mInput.getJSONObject("transcription").getString("delay"))
        assertEquals("server_vad", mInput.getJSONObject("turn_detection").getString("type"))
        assertEquals(800, mInput.getJSONObject("turn_detection").getInt("silence_duration_ms"))
        val mExtReq = meetingPayload.getJSONObject("extension").getJSONObject("request")
        assertEquals("meeting", mExtReq.getString("recognition_scenario"))
        assertEquals(0, mExtReq.getInt("noise_suppression"))
        assertTrue(mExtReq.getBoolean("enable_speaker_info"))
        assertTrue(mExtReq.getBoolean("enable_speaker_context"))
        assertFalse(mExtReq.has("speaker_context_id"))

        // Reconnect meeting payload forwards speaker_context_id and omits enable_speaker_context
        val reconnectPayload = DoubaoRealtimeWebSocketClient.buildSessionCreatePayload(
            DoubaoRealtimeWebSocketClient.RealtimeSessionConfig(
                apiKey = "k",
                scenario = "meeting",
                useServerVad = true,
                requestSpeakerInfo = true,
                enableSpeakerContext = true,
                speakerContextId = "ctx_abc_123",
            ),
        )
        val rExtReq = reconnectPayload.getJSONObject("extension").getJSONObject("request")
        assertEquals("ctx_abc_123", rExtReq.getString("speaker_context_id"))
        assertFalse(rExtReq.has("enable_speaker_context"))

        // transcribeWavWithSpeakers rejects DOUBAO_REALTIME_WS cleanly
        val gateway = ByokGateway()
        gateway.saveProvider(doubaoProvider, "single-key")
        val transport = AndroidAsrSessionTransport(gateway = gateway, httpClient = OkHttpClient())
        val wav = AndroidAsrSessionTransport.buildWavBytes(ByteArray(3200))
        val wavRes = transport.transcribeWavWithSpeakers(wavBytes = wav, providerId = "doubao_asr")
        assertTrue(wavRes.isFailure)
        assertTrue(wavRes.exceptionOrNull()?.message.orEmpty().contains("DOUBAO_REALTIME_WS"))
    }

    @Test
    fun realtimeDictationBuffersUntilSessionCreatedAndCompletesEndToEnd() {
        val server = MockWebServer()
        val receivedEvents = mutableListOf<JSONObject>()
        val serverGotClose = CountDownLatch(1)
        val audioBeforeCreated = AtomicInteger(0)
        val sessionCreatedSent = AtomicInteger(0)
        val xApiKeySeen = AtomicReference<String>()
        val saucHeaderSeen = AtomicReference<String?>()

        server.enqueue(
            MockResponse().withWebSocketUpgrade(object : WebSocketListener() {
                override fun onOpen(webSocket: WebSocket, response: Response) {
                    xApiKeySeen.set(response.request.header("X-Api-Key"))
                    saucHeaderSeen.set(response.request.header("X-Api-Resource-Id"))
                }

                override fun onMessage(webSocket: WebSocket, text: String) {
                    val json = JSONObject(text)
                    synchronized(receivedEvents) { receivedEvents.add(json) }
                    when (json.optString("type")) {
                        "session.create" -> {
                            Thread {
                                Thread.sleep(120L)
                                sessionCreatedSent.set(1)
                                webSocket.send(
                                    JSONObject()
                                        .put("type", "session.created")
                                        .put("session", JSONObject().put("id", "sess_rt_1"))
                                        .toString(),
                                )
                            }.start()
                        }

                        "input_audio_buffer.append" -> {
                            if (sessionCreatedSent.get() == 0) audioBeforeCreated.incrementAndGet()
                            webSocket.send(
                                JSONObject()
                                    .put("type", "conversation.item.input_audio_transcription.partial")
                                    .put("item_id", "item_1")
                                    .put("partial_transcript", "你好")
                                    .toString(),
                            )
                        }

                        "session.close" -> {
                            webSocket.send(
                                JSONObject()
                                    .put("type", "conversation.item.input_audio_transcription.completed")
                                    .put("item_id", "item_1")
                                    .put("transcript", "你好，世界！")
                                    .put("usage", JSONObject().put("audio_duration_ms", 420))
                                    .toString(),
                            )
                            webSocket.send(
                                JSONObject()
                                    .put("type", "session.closed")
                                    .toString(),
                            )
                            serverGotClose.countDown()
                        }
                    }
                }

                override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                    webSocket.close(code, reason)
                }
            }),
        )
        server.start()
        try {
            val wsUrl = server.url("/api/v3/speech-to-text/realtime").toString().replace("http://", "ws://")
            val gateway = ByokGateway()
            gateway.saveProvider(
                ProviderConfig(
                    id = "doubao_asr",
                    name = "火山豆包语音 ASR",
                    isBuiltinPreset = true,
                    baseUrl = wsUrl,
                    authorizedBaseUrl = wsUrl,
                    credRef = null,
                    chatModelId = "",
                    asrModelId = "seed-asr-realtime-2.5-261225",
                    presetModels = emptyList(),
                ),
                "rt-only-key",
            )
            gateway.authorizeEndpointChange("doubao_asr", wsUrl)

            val previewCreateCount = AtomicInteger(0)
            val fakePreview = object : StreamingAsrProvider {
                override val isAvailable: Boolean = true
                override fun createSession(): StreamingAsrSession {
                    previewCreateCount.incrementAndGet()
                    error("Local Zipformer MUST NOT be created for Doubao Realtime 2.5")
                }
                override fun release() = Unit
            }

            val pipedIn = PipedInputStream(65536)
            val pipedOut = PipedOutputStream(pipedIn)
            val transport = AndroidAsrSessionTransport(
                gateway = gateway,
                httpClient = OkHttpClient(),
                pipeStreamOpener = { pipedIn },
                pipeCloser = { _ -> },
                streamingPreviewProvider = fakePreview,
            )

            val partials = mutableListOf<String>()
            val finalRef = AtomicReference<String>()
            val failedRef = AtomicReference<String>()
            val doneLatch = CountDownLatch(1)

            transport.openCloudSession(
                providerId = "doubao_asr",
                voiceTxnId = 50L,
                captureId = 60L,
                readPipeFd = android.os.ParcelFileDescriptor(null),
                hotwords = listOf("TypeNeo"),
                listener = object : AsrStreamListener {
                    override fun onPartial(voiceTxnId: Long, captureId: Long, text: String) {
                        synchronized(partials) { partials.add(text) }
                    }

                    override fun onFinal(
                        voiceTxnId: Long,
                        captureId: Long,
                        finalText: String,
                        readyMonotonicMs: Long,
                    ) {
                        finalRef.set(finalText)
                        doneLatch.countDown()
                    }

                    override fun onIncompleteOrFailed(
                        voiceTxnId: Long,
                        captureId: Long,
                        lastPartial: String?,
                        reason: String,
                    ) {
                        failedRef.set(reason)
                        doneLatch.countDown()
                    }
                },
            )

            // Write immediately before session.created arrives -> MUST be buffered and flushed after session.created!
            val audiblePcm = ByteArray(6000) { i -> ((i * 41) % 120).toByte() }
            pipedOut.write(audiblePcm)
            pipedOut.flush()
            Thread.sleep(60L)
            pipedOut.close()

            assertTrue("Expected server to receive session.close", serverGotClose.await(5, TimeUnit.SECONDS))
            assertTrue("Expected onFinal callback", doneLatch.await(5, TimeUnit.SECONDS))
            assertNull("Unexpected failure: ${failedRef.get()}", failedRef.get())
            assertEquals("你好，世界！", finalRef.get())
            assertTrue("Expected partial callback, got $partials", partials.contains("你好"))
            assertEquals(0, audioBeforeCreated.get())
            assertEquals(0, previewCreateCount.get())
            assertEquals("rt-only-key", xApiKeySeen.get())
            assertNull(saucHeaderSeen.get())

            val appendCount = synchronized(receivedEvents) {
                receivedEvents.count { it.optString("type") == "input_audio_buffer.append" }
            }
            assertTrue("Expected buffered PCM flushed as >=2 append chunks (6000B / 2560B), got $appendCount", appendCount >= 2)

            transport.shutdown()
        } finally {
            server.shutdown()
        }
    }

    @Test
    fun realtimeMeetingCapturesSpeakerContextAndMapsSegmentsWithUniqueTimestamps() {
        val server = MockWebServer()
        val sawCreate = AtomicReference<JSONObject>()
        val closedLatch = CountDownLatch(1)

        server.enqueue(
            MockResponse().withWebSocketUpgrade(object : WebSocketListener() {
                override fun onMessage(webSocket: WebSocket, text: String) {
                    val json = JSONObject(text)
                    when (json.optString("type")) {
                        "session.create" -> {
                            sawCreate.set(json)
                            webSocket.send(
                                JSONObject()
                                    .put("type", "session.created")
                                    .put("session", JSONObject().put("id", "sess_mtg_1"))
                                    .put("speaker_context", JSONObject().put("id", "spk_ctx_99"))
                                    .toString(),
                            )
                        }

                        "session.close" -> {
                            // First completed item with explicit segments (both end_ms=0 to test collision guard!)
                            webSocket.send(
                                JSONObject()
                                    .put("type", "conversation.item.input_audio_transcription.completed")
                                    .put("item_id", "i1")
                                    .put("transcript", "大家好我是小明")
                                    .put(
                                        "extension",
                                        JSONObject().put(
                                            "segments",
                                            JSONArray()
                                                .put(
                                                    JSONObject()
                                                        .put("start_ms", 0)
                                                        .put("end_ms", 0)
                                                        .put("text", "大家好")
                                                        .put("speaker", "1"),
                                                )
                                                .put(
                                                    JSONObject()
                                                        .put("start_ms", 0)
                                                        .put("end_ms", 0)
                                                        .put("text", "我是小明")
                                                        .put("speaker", "2"),
                                                ),
                                        ),
                                    )
                                    .toString(),
                            )
                            webSocket.send(
                                JSONObject()
                                    .put("type", "conversation.item.input_audio_transcription.completed")
                                    .put("item_id", "i2")
                                    .put("transcript", "欢迎开会")
                                    .toString(),
                            )
                            webSocket.send(
                                JSONObject()
                                    .put("type", "session.closed")
                                    .put("speaker_context", JSONObject().put("id", "spk_ctx_99").put("status", "active"))
                                    .toString(),
                            )
                            closedLatch.countDown()
                        }
                    }
                }

                override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                    webSocket.close(code, reason)
                }
            }),
        )
        server.start()
        try {
            val wsUrl = server.url("/api/v3/speech-to-text/realtime").toString().replace("http://", "ws://")
            val tracker = com.typeneo.ime.meeting.MeetingRecorderController.Companion.SaucUtteranceTracker()
            val committedAll = mutableListOf<com.typeneo.ime.meeting.MeetingRecorderController.Companion.SaucUtteranceTracker.CommittedUtterance>()
            val doneLatch = CountDownLatch(1)

            val session = DoubaoRealtimeWebSocketClient.openSession(
                baseClient = OkHttpClient(),
                config = DoubaoRealtimeWebSocketClient.RealtimeSessionConfig(
                    wsUrl = wsUrl,
                    apiKey = "k",
                    scenario = "meeting",
                    useServerVad = true,
                    delay = "high",
                    noiseSuppression = 0,
                    requestSpeakerInfo = true,
                    enableSpeakerContext = true,
                ),
                listener = object : DoubaoSaucWebSocketClient.SaucSessionListener {
                    override fun onResponse(event: DoubaoSaucWebSocketClient.SaucServerEvent.Response) {
                        val upd = tracker.onResponse(event, nowOffsetMs = 1000L)
                        synchronized(committedAll) { committedAll.addAll(upd.committed) }
                        if (event.isFinalPacket) doneLatch.countDown()
                    }

                    override fun onError(code: Int, message: String) {
                        doneLatch.countDown()
                    }

                    override fun onClosed() = Unit
                },
            )
            session.sendPcm(ByteArray(3000) { 1 })
            session.finishAudio()

            assertTrue(closedLatch.await(5, TimeUnit.SECONDS))
            assertTrue(doneLatch.await(5, TimeUnit.SECONDS))
            assertEquals("spk_ctx_99", session.speakerContextId)
            assertEquals(3, committedAll.size)
            assertEquals("大家好", committedAll[0].text)
            assertEquals("发言人 A", committedAll[0].speakerId)
            assertEquals("我是小明", committedAll[1].text)
            assertEquals("发言人 B", committedAll[1].speakerId)
            assertEquals("欢迎开会", committedAll[2].text)
            assertTrue(sawCreate.get().getJSONObject("extension").getJSONObject("request").getBoolean("enable_speaker_context"))
            session.cancel()
        } finally {
            server.shutdown()
        }
    }

    @Test
    fun realtimeSessionHandlesFatalSessionFailedAndPreReadyErrorAndNonFatalPostReadyError() {
        val server = MockWebServer()
        // Scenario 1: pre-ready error is fatal
        server.enqueue(
            MockResponse().withWebSocketUpgrade(object : WebSocketListener() {
                override fun onMessage(webSocket: WebSocket, text: String) {
                    webSocket.send(
                        JSONObject()
                            .put("type", "error")
                            .put("error", JSONObject().put("code", "45000010").put("message", "bad key"))
                            .toString(),
                    )
                }

                override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                    webSocket.close(code, reason)
                }
            }),
        )
        // Scenario 2: session.failed is fatal
        server.enqueue(
            MockResponse().withWebSocketUpgrade(object : WebSocketListener() {
                override fun onMessage(webSocket: WebSocket, text: String) {
                    webSocket.send(
                        JSONObject()
                            .put("type", "session.created")
                            .put("session", JSONObject().put("id", "s2"))
                            .toString(),
                    )
                    webSocket.send(
                        JSONObject()
                            .put("type", "session.failed")
                            .put("error", JSONObject().put("code", 45000099).put("message", "boom"))
                            .toString(),
                    )
                }

                override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                    webSocket.close(code, reason)
                }
            }),
        )
        // Scenario 3: post-ready error is non-fatal and session still completes
        server.enqueue(
            MockResponse().withWebSocketUpgrade(object : WebSocketListener() {
                override fun onMessage(webSocket: WebSocket, text: String) {
                    when (JSONObject(text).optString("type")) {
                        "session.create" -> {
                            webSocket.send(
                                JSONObject()
                                    .put("type", "session.created")
                                    .put("session", JSONObject().put("id", "s3"))
                                    .toString(),
                            )
                            webSocket.send(
                                JSONObject()
                                    .put("type", "error")
                                    .put("error", JSONObject().put("code", 429).put("message", "transient"))
                                    .toString(),
                            )
                        }

                        "session.close" -> {
                            webSocket.send(
                                JSONObject()
                                    .put("type", "conversation.item.input_audio_transcription.completed")
                                    .put("item_id", "i1")
                                    .put("transcript", "仍可完成")
                                    .toString(),
                            )
                            webSocket.send(JSONObject().put("type", "session.closed").toString())
                        }
                    }
                }

                override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                    webSocket.close(code, reason)
                }
            }),
        )
        server.start()
        try {
            val wsUrl = server.url("/api/v3/speech-to-text/realtime").toString().replace("http://", "ws://")

            val err1 = AtomicReference<String>()
            val latch1 = CountDownLatch(1)
            DoubaoRealtimeWebSocketClient.openSession(
                OkHttpClient(),
                DoubaoRealtimeWebSocketClient.RealtimeSessionConfig(wsUrl = wsUrl, apiKey = "k"),
                object : DoubaoSaucWebSocketClient.SaucSessionListener {
                    override fun onResponse(event: DoubaoSaucWebSocketClient.SaucServerEvent.Response) = Unit
                    override fun onError(code: Int, message: String) {
                        err1.set("$code:$message")
                        latch1.countDown()
                    }
                    override fun onClosed() = Unit
                },
            )
            assertTrue(latch1.await(5, TimeUnit.SECONDS))
            assertTrue(err1.get().orEmpty().contains("bad key"))

            val err2 = AtomicReference<String>()
            val latch2 = CountDownLatch(1)
            DoubaoRealtimeWebSocketClient.openSession(
                OkHttpClient(),
                DoubaoRealtimeWebSocketClient.RealtimeSessionConfig(wsUrl = wsUrl, apiKey = "k"),
                object : DoubaoSaucWebSocketClient.SaucSessionListener {
                    override fun onResponse(event: DoubaoSaucWebSocketClient.SaucServerEvent.Response) = Unit
                    override fun onError(code: Int, message: String) {
                        err2.set("$code:$message")
                        latch2.countDown()
                    }
                    override fun onClosed() = Unit
                },
            )
            assertTrue(latch2.await(5, TimeUnit.SECONDS))
            assertTrue(err2.get().orEmpty().contains("boom"))

            val err3 = AtomicReference<String?>()
            val final3 = AtomicReference<String>()
            val latch3 = CountDownLatch(1)
            val s3 = DoubaoRealtimeWebSocketClient.openSession(
                OkHttpClient(),
                DoubaoRealtimeWebSocketClient.RealtimeSessionConfig(wsUrl = wsUrl, apiKey = "k"),
                object : DoubaoSaucWebSocketClient.SaucSessionListener {
                    override fun onResponse(event: DoubaoSaucWebSocketClient.SaucServerEvent.Response) {
                        if (event.isFinalPacket) {
                            final3.set(event.text)
                            latch3.countDown()
                        }
                    }
                    override fun onError(code: Int, message: String) {
                        err3.set(message)
                        latch3.countDown()
                    }
                    override fun onClosed() = Unit
                },
            )
            Thread.sleep(100L)
            s3.finishAudio()
            assertTrue(latch3.await(5, TimeUnit.SECONDS))
            assertNull("Post-ready error should be non-fatal, got ${err3.get()}", err3.get())
            assertEquals("仍可完成", final3.get())
        } finally {
            server.shutdown()
        }
    }

    @Test
    fun byokMigrationProbeAndPureAsrEditorSaveWorkCleanly() = runBlocking {
        // 1. Legacy doubao_asr with seed-asr-realtime-2.5-261225 stuck in chatModelId migrates cleanly
        val legacyDoubao = ProviderConfig(
            id = "doubao_asr",
            name = "火山豆包极速 ASR",
            isBuiltinPreset = true,
            baseUrl = "https://openspeech.bytedance.com/api/v3/auc/bigmodel",
            authorizedBaseUrl = "https://openspeech.bytedance.com/api/v3/auc/bigmodel",
            credRef = "cred_doubao_123",
            chatModelId = "seed-asr-realtime-2.5-261225",
            asrModelId = null,
            presetModels = emptyList(),
        )
        val migrated = ByokGateway.refreshBuiltinPresetModelsIfNeeded(legacyDoubao)
        assertEquals("火山豆包语音 ASR", migrated.name)
        assertEquals("", migrated.chatModelId)
        assertEquals("seed-asr-realtime-2.5-261225", migrated.asrModelId)
        assertEquals(legacyDoubao.baseUrl, migrated.baseUrl)
        assertEquals(legacyDoubao.authorizedBaseUrl, migrated.authorizedBaseUrl)
        assertEquals(legacyDoubao.credRef, migrated.credRef)

        // Blank asrModelId defaults to seed-asr-realtime-2.5-261225; existing SAUC is preserved
        val blankAsr = ByokGateway.refreshBuiltinPresetModelsIfNeeded(
            legacyDoubao.copy(chatModelId = "", asrModelId = null),
        )
        assertEquals("seed-asr-realtime-2.5-261225", blankAsr.asrModelId)
        val existingSauc = ByokGateway.refreshBuiltinPresetModelsIfNeeded(
            legacyDoubao.copy(chatModelId = "", asrModelId = "volc.seedasr.sauc.duration"),
        )
        assertEquals("volc.seedasr.sauc.duration", existingSauc.asrModelId)

        // 2. Realtime WS probe against MockWebServer (success, server error, HTTP 401)
        val server = MockWebServer()
        server.enqueue(
            MockResponse().withWebSocketUpgrade(object : WebSocketListener() {
                override fun onMessage(webSocket: WebSocket, text: String) {
                    if (JSONObject(text).optString("type") == "session.create") {
                        webSocket.send(
                            JSONObject()
                                .put("type", "session.created")
                                .put("session", JSONObject().put("id", "probe_ok"))
                                .toString(),
                        )
                    }
                }

                override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                    webSocket.close(code, reason)
                }
            }),
        )
        server.enqueue(
            MockResponse().withWebSocketUpgrade(object : WebSocketListener() {
                override fun onMessage(webSocket: WebSocket, text: String) {
                    webSocket.send(
                        JSONObject()
                            .put("type", "error")
                            .put("error", JSONObject().put("code", 45000010).put("message", "invalid key"))
                            .toString(),
                    )
                }

                override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                    webSocket.close(code, reason)
                }
            }),
        )
        server.enqueue(MockResponse().setResponseCode(401).setBody("Unauthorized"))
        server.start()
        try {
            val wsUrl = server.url("/api/v3/speech-to-text/realtime").toString().replace("http://", "ws://")
            val gateway = ByokGateway()
            gateway.saveProvider(
                ProviderConfig(
                    id = "doubao_asr",
                    name = "火山豆包语音 ASR",
                    isBuiltinPreset = true,
                    baseUrl = wsUrl,
                    authorizedBaseUrl = wsUrl,
                    credRef = null,
                    chatModelId = "",
                    asrModelId = "seed-asr-realtime-2.5-261225",
                    presetModels = emptyList(),
                ),
                "super-secret-rt-key",
            )
            gateway.authorizeEndpointChange("doubao_asr", wsUrl)

            // 3. Pure-ASR ProviderEditorController saves cleanly and never injects "default" chatModelId on probe
            val editor = ProviderEditorController(byokGateway = gateway)
            editor.openProvider("doubao_asr")
            assertTrue(editor.state.value.isPureAsrProvider)
            assertEquals("", editor.state.value.chatModelId)

            val probeOutcome = editor.requestProbe()
            assertTrue(probeOutcome is ProbeActionOutcome.Completed)
            val report = (probeOutcome as ProbeActionOutcome.Completed).report
            assertTrue("Expected Realtime probe ok: ${report.detail}", report.chatOk)
            assertTrue(report.asrCapable)
            assertEquals(ProbeErrorKind.NONE, report.errorKind)
            assertFalse(report.detail.contains("super-secret-rt-key"))
            assertEquals("", gateway.listProviders().first { it.id == "doubao_asr" }.chatModelId)

            val saveOk = editor.requestSave()
            assertTrue(saveOk is SaveActionOutcome.Saved)

            // Clearing both chat and ASR model IDs fails validation
            editor.updateAsrModelId("")
            assertTrue(editor.requestSave() is SaveActionOutcome.ValidationError)

            // Server error maps cleanly to AUTH_FAILED
            val errReport = gateway.probeProvider("doubao_asr")
            assertFalse(errReport.chatOk)
            assertEquals(ProbeErrorKind.AUTH_FAILED, errReport.errorKind)
            assertTrue(errReport.detail.contains("45000010"))

            // HTTP 401 maps cleanly to AUTH_FAILED
            val http401 = gateway.probeProvider("doubao_asr")
            assertFalse(http401.chatOk)
            assertEquals(ProbeErrorKind.AUTH_FAILED, http401.errorKind)
        } finally {
            server.shutdown()
        }
    }

    @Test
    fun realtimeDictationPreservesTrailingPartialOnSessionClosedAndIgnoresPostCloseFailure() {
        val server = MockWebServer()
        server.enqueue(
            MockResponse().withWebSocketUpgrade(object : WebSocketListener() {
                override fun onMessage(webSocket: WebSocket, text: String) {
                    when (JSONObject(text).optString("type")) {
                        "session.create" -> {
                            webSocket.send(
                                JSONObject()
                                    .put("type", "session.created")
                                    .put("session", JSONObject().put("id", "s_multi"))
                                    .toString(),
                            )
                        }

                        "session.close" -> {
                            // Sentence 1 completes; sentence 2 only emits partial before session.closed.
                            webSocket.send(
                                JSONObject()
                                    .put("type", "conversation.item.input_audio_transcription.completed")
                                    .put("item_id", "i1")
                                    .put("transcript", "今天天气真好。")
                                    .toString(),
                            )
                            webSocket.send(
                                JSONObject()
                                    .put("type", "conversation.item.input_audio_transcription.partial")
                                    .put("item_id", "i2")
                                    .put("partial_transcript", "我们去散步吧")
                                    .toString(),
                            )
                            webSocket.send(JSONObject().put("type", "session.closed").toString())
                            // Close abnormally right after session.closed to simulate post-close disconnect.
                            webSocket.close(1011, "post_close_drop")
                        }
                    }
                }

                override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                    webSocket.close(code, reason)
                }
            }),
        )
        server.start()
        try {
            val wsUrl = server.url("/api/v3/speech-to-text/realtime").toString().replace("http://", "ws://")
            val finalRef = AtomicReference<String>()
            val errRef = AtomicReference<String?>()
            val closedLatch = CountDownLatch(1)
            val session = DoubaoRealtimeWebSocketClient.openSession(
                OkHttpClient(),
                DoubaoRealtimeWebSocketClient.RealtimeSessionConfig(
                    wsUrl = wsUrl,
                    apiKey = "k",
                    scenario = "ime",
                    useServerVad = false,
                ),
                object : DoubaoSaucWebSocketClient.SaucSessionListener {
                    override fun onResponse(event: DoubaoSaucWebSocketClient.SaucServerEvent.Response) {
                        if (event.isFinalPacket) {
                            finalRef.set(event.text)
                        }
                    }

                    override fun onError(code: Int, message: String) {
                        errRef.set("$code:$message")
                    }

                    override fun onClosed() {
                        closedLatch.countDown()
                    }
                },
            )
            session.sendPcm(ByteArray(3000) { 2 })
            session.finishAudio()
            assertTrue(closedLatch.await(5, TimeUnit.SECONDS))
            Thread.sleep(150L)
            assertEquals("今天天气真好。我们去散步吧", finalRef.get())
            assertNull("Post-close TCP drop must not fire onError, got ${errRef.get()}", errRef.get())
        } finally {
            server.shutdown()
        }
    }

    @Test
    fun realtimeMeetingPreservesTrailingPartialOnSessionClosed() {
        val server = MockWebServer()
        server.enqueue(
            MockResponse().withWebSocketUpgrade(object : WebSocketListener() {
                override fun onMessage(webSocket: WebSocket, text: String) {
                    when (JSONObject(text).optString("type")) {
                        "session.create" -> {
                            webSocket.send(
                                JSONObject()
                                    .put("type", "session.created")
                                    .put("session", JSONObject().put("id", "s_mtg_tail"))
                                    .toString(),
                            )
                        }

                        "session.close" -> {
                            webSocket.send(
                                JSONObject()
                                    .put("type", "conversation.item.input_audio_transcription.completed")
                                    .put("item_id", "m1")
                                    .put("transcript", "第一句已完成")
                                    .toString(),
                            )
                            webSocket.send(
                                JSONObject()
                                    .put("type", "conversation.item.input_audio_transcription.partial")
                                    .put("item_id", "m2")
                                    .put("partial_transcript", "第二句还没完")
                                    .toString(),
                            )
                            webSocket.send(JSONObject().put("type", "session.closed").toString())
                        }
                    }
                }

                override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                    webSocket.close(code, reason)
                }
            }),
        )
        server.start()
        try {
            val wsUrl = server.url("/api/v3/speech-to-text/realtime").toString().replace("http://", "ws://")
            val tracker = com.typeneo.ime.meeting.MeetingRecorderController.Companion.SaucUtteranceTracker()
            val committedAll = mutableListOf<com.typeneo.ime.meeting.MeetingRecorderController.Companion.SaucUtteranceTracker.CommittedUtterance>()
            val doneLatch = CountDownLatch(1)
            val session = DoubaoRealtimeWebSocketClient.openSession(
                OkHttpClient(),
                DoubaoRealtimeWebSocketClient.RealtimeSessionConfig(
                    wsUrl = wsUrl,
                    apiKey = "k",
                    scenario = "meeting",
                    useServerVad = true,
                    requestSpeakerInfo = true,
                ),
                object : DoubaoSaucWebSocketClient.SaucSessionListener {
                    override fun onResponse(event: DoubaoSaucWebSocketClient.SaucServerEvent.Response) {
                        val upd = tracker.onResponse(event, nowOffsetMs = 2000L)
                        synchronized(committedAll) { committedAll.addAll(upd.committed) }
                        if (event.isFinalPacket) doneLatch.countDown()
                    }

                    override fun onError(code: Int, message: String) {
                        doneLatch.countDown()
                    }

                    override fun onClosed() = Unit
                },
            )
            session.sendPcm(ByteArray(3000) { 3 })
            session.finishAudio()
            assertTrue(doneLatch.await(5, TimeUnit.SECONDS))
            assertEquals(2, committedAll.size)
            assertEquals("第一句已完成", committedAll[0].text)
            assertEquals("第二句还没完", committedAll[1].text)
            session.cancel()
        } finally {
            server.shutdown()
        }
    }

    @Test
    fun realtimeProbeFailsPromptlyOnPolicyCloseAndPureAsrSaveClearsStaleChatModel() = runBlocking {
        val server = MockWebServer()
        server.enqueue(
            MockResponse().withWebSocketUpgrade(object : WebSocketListener() {
                override fun onMessage(webSocket: WebSocket, text: String) {
                    webSocket.close(1008, "policy violation")
                }

                override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                    webSocket.close(code, reason)
                }
            }),
        )
        server.start()
        try {
            val wsUrl = server.url("/api/v3/speech-to-text/realtime").toString().replace("http://", "ws://")
            val gateway = ByokGateway()
            gateway.saveProvider(
                ProviderConfig(
                    id = "doubao_asr",
                    name = "火山豆包语音 ASR",
                    isBuiltinPreset = true,
                    baseUrl = wsUrl,
                    authorizedBaseUrl = wsUrl,
                    credRef = null,
                    chatModelId = "default",
                    asrModelId = "seed-asr-realtime-2.5-261225",
                    presetModels = emptyList(),
                ),
                "rt-key",
            )
            gateway.authorizeEndpointChange("doubao_asr", wsUrl)

            val startMs = System.currentTimeMillis()
            val report = gateway.probeProvider("doubao_asr")
            val elapsedMs = System.currentTimeMillis() - startMs
            assertFalse(report.chatOk)
            assertEquals(ProbeErrorKind.AUTH_FAILED, report.errorKind)
            assertTrue("Expected prompt close failure (<4s), took ${elapsedMs}ms", elapsedMs < 4000L)
            assertTrue(report.detail.contains("1008"))

            val editor = ProviderEditorController(byokGateway = gateway)
            editor.openProvider("doubao_asr")
            assertTrue(editor.requestSave() is SaveActionOutcome.Saved)
            assertEquals("", gateway.listProviders().first { it.id == "doubao_asr" }.chatModelId)
        } finally {
            server.shutdown()
        }
    }

    @Test
    fun meetingStateResolvesSpeakerBadgeModeWithCloudPrecedence() {
        assertEquals(
            com.typeneo.ime.meeting.MeetingSpeakerBadgeMode.CLOUD_DIARIZATION,
            com.typeneo.ime.meeting.MeetingState(
                neuralSpeakerIdReady = true,
                cloudDiarizationActive = true,
                activeEngineBinding = RouteBinding.Provider("doubao_asr"),
            ).resolveSpeakerBadgeMode(),
        )
        assertEquals(
            com.typeneo.ime.meeting.MeetingSpeakerBadgeMode.LOCAL_CAMPPLUS,
            com.typeneo.ime.meeting.MeetingState(
                neuralSpeakerIdReady = true,
                cloudDiarizationActive = false,
                activeEngineBinding = RouteBinding.OfflineOnly,
            ).resolveSpeakerBadgeMode(),
        )
        assertEquals(
            com.typeneo.ime.meeting.MeetingSpeakerBadgeMode.LOCAL_LIGHTWEIGHT,
            com.typeneo.ime.meeting.MeetingState(
                neuralSpeakerIdReady = false,
                cloudDiarizationActive = false,
                activeEngineBinding = RouteBinding.Provider("siliconflow"),
            ).resolveSpeakerBadgeMode(),
        )
        assertEquals(
            com.typeneo.ime.meeting.MeetingSpeakerBadgeMode.UNSUPPORTED,
            com.typeneo.ime.meeting.MeetingState(
                neuralSpeakerIdReady = true,
                cloudDiarizationActive = false,
                activeEngineBinding = RouteBinding.SystemNativeAsr,
            ).resolveSpeakerBadgeMode(),
        )
        assertEquals(
            com.typeneo.ime.meeting.MeetingSpeakerBadgeMode.UNSUPPORTED,
            com.typeneo.ime.meeting.MeetingState(
                neuralSpeakerIdReady = false,
                cloudDiarizationActive = false,
                activeEngineBinding = RouteBinding.Unconfigured,
            ).resolveSpeakerBadgeMode(),
        )
    }

    // ==================== Helpers ====================

    private fun buildServerResponseFrame(
        json: JSONObject,
        flags: Int,
        sequence: Int?,
        gzipped: Boolean,
    ): ByteArray {
        val raw = json.toString().toByteArray(Charsets.UTF_8)
        val payload = if (gzipped) gzip(raw) else raw
        val hasSeq = (flags and 0x01) != 0
        val extra = if (hasSeq) 4 else 0
        val bb = ByteBuffer.allocate(4 + extra + 4 + payload.size).order(ByteOrder.BIG_ENDIAN)
        bb.put(0x11.toByte())
        bb.put(((0x9 shl 4) or (flags and 0x0F)).toByte())
        bb.put(((0x1 shl 4) or (if (gzipped) 0x1 else 0x0)).toByte())
        bb.put(0x00.toByte())
        if (hasSeq) {
            bb.putInt(sequence ?: 0)
        }
        bb.putInt(payload.size)
        bb.put(payload)
        return bb.array()
    }

    private fun buildServerErrorFrame(code: Int, message: String): ByteArray {
        val raw = JSONObject().put("message", message).toString().toByteArray(Charsets.UTF_8)
        val bb = ByteBuffer.allocate(4 + 4 + 4 + raw.size).order(ByteOrder.BIG_ENDIAN)
        bb.put(0x11.toByte())
        bb.put(0xF0.toByte())
        bb.put(0x10.toByte())
        bb.put(0x00.toByte())
        bb.putInt(code)
        bb.putInt(raw.size)
        bb.put(raw)
        return bb.array()
    }

    private fun gzip(bytes: ByteArray): ByteArray {
        val bos = ByteArrayOutputStream()
        GZIPOutputStream(bos).use { it.write(bytes) }
        return bos.toByteArray()
    }

    private fun gunzip(bytes: ByteArray): ByteArray =
        GZIPInputStream(ByteArrayInputStream(bytes)).use { it.readBytes() }
}
