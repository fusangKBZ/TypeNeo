package com.typeneo.ai

import com.typeneo.ai.gateway.AiGatewayCatalog
import com.typeneo.contracts.AsrScopeTag
import com.typeneo.contracts.AsrStreamListener
import com.typeneo.contracts.ProbeErrorKind
import com.typeneo.contracts.ProviderConfig
import com.typeneo.contracts.RouteBinding
import com.typeneo.ime.meeting.MeetingRecorderController
import com.typeneo.settings.ProbeActionOutcome
import com.typeneo.settings.ProviderEditorController
import com.typeneo.settings.SaveActionOutcome
import kotlinx.coroutines.runBlocking
import okhttp3.OkHttpClient
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import okio.ByteString
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.charset.StandardCharsets
import java.util.Base64
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference
import javax.crypto.Mac
import javax.crypto.spec.SecretKeySpec

class XfyunRtasrWebSocketClientTest {

    // ==================== 1. Credential Parsing & URL Normalization ====================

    @Test
    fun parseCredentialsSupportsColonPipeNewlineAndRejectsInvalid() {
        val fromColon = XfyunRtasrWebSocketClient.parseCredentials("app123:key456:sec789")
        assertEquals(XfyunRtasrWebSocketClient.RtasrCredentials("app123", "key456", "sec789"), fromColon)

        val fromPipe = XfyunRtasrWebSocketClient.parseCredentials("  app123 | key456 | sec789  ")
        assertEquals(XfyunRtasrWebSocketClient.RtasrCredentials("app123", "key456", "sec789"), fromPipe)

        val fromNewline = XfyunRtasrWebSocketClient.parseCredentials("app123\nkey456\r\nsec789\n")
        assertEquals(XfyunRtasrWebSocketClient.RtasrCredentials("app123", "key456", "sec789"), fromNewline)

        // Invalid cases
        assertNull(XfyunRtasrWebSocketClient.parseCredentials(""))
        assertNull(XfyunRtasrWebSocketClient.parseCredentials("   "))
        assertNull(XfyunRtasrWebSocketClient.parseCredentials("onlyone"))
        assertNull(XfyunRtasrWebSocketClient.parseCredentials("app:key"))
        assertNull(XfyunRtasrWebSocketClient.parseCredentials("app:key:sec:extra"))
        assertNull(XfyunRtasrWebSocketClient.parseCredentials("app::sec"))
        assertNull(XfyunRtasrWebSocketClient.parseCredentials("app:key:"))
        assertNull(XfyunRtasrWebSocketClient.parseCredentials(":key:sec"))
        assertNull(XfyunRtasrWebSocketClient.parseCredentials("app|key|"))
        assertNull(XfyunRtasrWebSocketClient.parseCredentials("app\nkey"))
    }

    @Test
    fun resolveRtasrWsUrlAndLangMapping() {
        assertEquals(
            XfyunRtasrWebSocketClient.DEFAULT_RTASR_WS_URL,
            XfyunRtasrWebSocketClient.resolveRtasrWsUrl(""),
        )
        assertEquals(
            "wss://office-api-ast-dx.iflyaisol.com/ast/communicate/v1",
            XfyunRtasrWebSocketClient.resolveRtasrWsUrl("https://office-api-ast-dx.iflyaisol.com/ast/communicate/v1"),
        )
        assertEquals(
            "ws://127.0.0.1:8080/ast/communicate/v1",
            XfyunRtasrWebSocketClient.resolveRtasrWsUrl("http://127.0.0.1:8080/ast/communicate/v1"),
        )
        assertEquals(
            "wss://custom.example.com/rtasr",
            XfyunRtasrWebSocketClient.resolveRtasrWsUrl("wss://custom.example.com/rtasr"),
        )

        assertEquals("autodialect", XfyunRtasrWebSocketClient.resolveLang("rtasr-llm-autodialect"))
        assertEquals("autodialect", XfyunRtasrWebSocketClient.resolveLang(""))
        assertEquals("autominor", XfyunRtasrWebSocketClient.resolveLang("rtasr-llm-autominor"))
        assertEquals("autominor", XfyunRtasrWebSocketClient.resolveLang("RTASR-LLM-AUTOMINOR"))
    }

    // ==================== 2. RFC3986 Encoding & Deterministic HMAC-SHA1 Signing ====================

    @Test
    fun rfc3986EncodeAndHmacSha1SignatureAreDeterministic() {
        assertEquals("2026-12-31T08%3A00%3A00%2B0800", XfyunRtasrWebSocketClient.rfc3986Encode("2026-12-31T08:00:00+0800"))
        assertEquals("a%20b%2Bc%3Ad%2Fe%3Df", XfyunRtasrWebSocketClient.rfc3986Encode("a b+c:d/e=f"))
        assertEquals("AZaz09-._~", XfyunRtasrWebSocketClient.rfc3986Encode("AZaz09-._~"))
        assertFalse(XfyunRtasrWebSocketClient.rfc3986Encode("a b").contains("+"))

        val creds = XfyunRtasrWebSocketClient.RtasrCredentials(
            appId = "testApp",
            accessKeyId = "testKey+Id",
            accessKeySecret = "testSecretKey",
        )
        val config = XfyunRtasrWebSocketClient.RtasrSessionConfig(
            wsUrl = "https://office-api-ast-dx.iflyaisol.com/ast/communicate/v1",
            apiKey = "testApp:testKey+Id:testSecretKey",
            modelId = "rtasr-llm-autominor",
            requestSpeakerInfo = true,
        )
        val utc = "2026-12-31T10:20:30+0800"
        val uuid = "0123456789abcdef0123456789abcdef"

        val signedUrl = XfyunRtasrWebSocketClient.buildSignedWsUrl(config, creds, utc = utc, uuid = uuid)
        val expectedBaseString = listOf(
            "accessKeyId=testKey%2BId",
            "appId=testApp",
            "audio_encode=pcm_s16le",
            "lang=autominor",
            "role_type=2",
            "samplerate=16000",
            "utc=2026-12-31T10%3A20%3A30%2B0800",
            "uuid=0123456789abcdef0123456789abcdef",
        ).joinToString("&")

        val mac = Mac.getInstance("HmacSHA1")
        mac.init(SecretKeySpec("testSecretKey".toByteArray(StandardCharsets.UTF_8), "HmacSHA1"))
        val expectedSig = Base64.getEncoder().encodeToString(
            mac.doFinal(expectedBaseString.toByteArray(StandardCharsets.UTF_8)),
        )
        val expectedUrl = "wss://office-api-ast-dx.iflyaisol.com/ast/communicate/v1?$expectedBaseString&signature=${
            XfyunRtasrWebSocketClient.rfc3986Encode(expectedSig)
        }"
        assertEquals(expectedUrl, signedUrl)

        // Dictation mode sets role_type=0 and default lang=autodialect
        val dictationUrl = XfyunRtasrWebSocketClient.buildSignedWsUrl(
            config.copy(modelId = "rtasr-llm-autodialect", requestSpeakerInfo = false),
            creds,
            utc = utc,
            uuid = uuid,
        )
        assertTrue(dictationUrl.contains("lang=autodialect"))
        assertTrue(dictationUrl.contains("role_type=0"))
        assertFalse(dictationUrl.contains(" "))
    }

    // ==================== 3. Server Message Parsing ====================

    @Test
    fun parseServerMessageHandlesStartedAsrSpeakerTrackingAndFrcError() {
        val started = XfyunRtasrWebSocketClient.parseServerMessage(
            """{"msg_type":"action","data":{"action":"started","sessionId":"sess_xyz"}}""",
        )
        assertEquals(XfyunRtasrWebSocketClient.RtasrServerEvent.Started("sess_xyz"), started)

        val partial = XfyunRtasrWebSocketClient.parseServerMessage(
            """
            {
              "msg_type": "result",
              "res_type": "asr",
              "data": {
                "ls": false,
                "cn": {
                  "st": {
                    "bg": "100",
                    "ed": "900",
                    "type": "1",
                    "rt": [{
                      "ws": [{
                        "cw": [
                          {"w": "你好", "wp": "n", "rl": "1"},
                          {"w": "MARKER", "wp": "g", "rl": "9"},
                          {"w": "啊", "wp": "n", "rl": "0"}
                        ]
                      }]
                    }]
                  }
                }
              }
            }
            """.trimIndent(),
            activeSpeaker = "",
        ) as XfyunRtasrWebSocketClient.RtasrServerEvent.AsrResult
        assertEquals("你好啊", partial.text)
        assertFalse(partial.isFinalUtterance)
        assertFalse(partial.isFinalPacket)
        assertEquals(100L, partial.startMs)
        assertEquals(900L, partial.endMs)
        assertEquals("1", partial.speaker)
        assertEquals("1", partial.updatedActiveSpeaker)

        // rl="0" continues previous activeSpeaker ("1"); st.type="0" marks definite utterance
        val continuedFinal = XfyunRtasrWebSocketClient.parseServerMessage(
            """
            {
              "msg_type": "result",
              "res_type": "asr",
              "data": {
                "ls": false,
                "cn": {
                  "st": {
                    "bg": 900,
                    "ed": 2100,
                    "type": "0",
                    "rt": [{
                      "ws": [{
                        "cw": [
                          {"w": "世界", "wp": "n", "rl": "0"},
                          {"w": "。", "wp": "p", "rl": "0"}
                        ]
                      }]
                    }]
                  }
                }
              }
            }
            """.trimIndent(),
            activeSpeaker = partial.updatedActiveSpeaker,
        ) as XfyunRtasrWebSocketClient.RtasrServerEvent.AsrResult
        assertEquals("世界。", continuedFinal.text)
        assertTrue(continuedFinal.isFinalUtterance)
        assertFalse(continuedFinal.isFinalPacket)
        assertEquals(900L, continuedFinal.startMs)
        assertEquals(2100L, continuedFinal.endMs)
        assertEquals("1", continuedFinal.speaker)

        // Speaker switches to rl="2" and data.ls=true marks final packet
        val switchedFinal = XfyunRtasrWebSocketClient.parseServerMessage(
            """
            {
              "msg_type": "result",
              "res_type": "asr",
              "data": {
                "ls": true,
                "cn": {
                  "st": {
                    "bg": "2200",
                    "ed": "3400",
                    "type": "0",
                    "rt": [{
                      "ws": [{
                        "cw": [
                          {"w": "收到", "wp": "n", "rl": "2"}
                        ]
                      }]
                    }]
                  }
                }
              }
            }
            """.trimIndent(),
            activeSpeaker = continuedFinal.updatedActiveSpeaker,
        ) as XfyunRtasrWebSocketClient.RtasrServerEvent.AsrResult
        assertEquals("收到", switchedFinal.text)
        assertTrue(switchedFinal.isFinalUtterance)
        assertTrue(switchedFinal.isFinalPacket)
        assertEquals("2", switchedFinal.speaker)

        // frc error
        val frcErr = XfyunRtasrWebSocketClient.parseServerMessage(
            """{"msg_type":"result","res_type":"frc","code":10105,"desc":"illegal access"}""",
        ) as XfyunRtasrWebSocketClient.RtasrServerEvent.Error
        assertEquals(10105, frcErr.code)
        assertEquals("10105", frcErr.rawCode)
        assertEquals("illegal access", frcErr.message)
    }

    // ==================== 4. MockWebSocket E2E Streaming ====================

    @Test
    fun mockWebSocketStreamsBufferedPcmIn1280ByteChunksAndSendsEndFrame() {
        val server = MockWebServer()
        val wsOpened = CountDownLatch(1)
        val allReceived = CountDownLatch(4) // 3 binary chunks (1280+1280+440) + 1 end text frame
        val binarySizes = CopyOnWriteArrayList<Int>()
        val textFrames = CopyOnWriteArrayList<String>()
        val serverWsRef = AtomicReference<WebSocket>()

        server.enqueue(
            MockResponse().withWebSocketUpgrade(object : WebSocketListener() {
                override fun onOpen(webSocket: WebSocket, response: Response) {
                    serverWsRef.set(webSocket)
                    wsOpened.countDown()
                }

                override fun onMessage(webSocket: WebSocket, bytes: ByteString) {
                    binarySizes.add(bytes.size)
                    allReceived.countDown()
                }

                override fun onMessage(webSocket: WebSocket, text: String) {
                    textFrames.add(text)
                    allReceived.countDown()
                    webSocket.send(
                        """{"msg_type":"result","res_type":"asr","data":{"ls":true,"cn":{"st":{"bg":"100","ed":"1200","type":"0","rt":[{"ws":[{"cw":[{"w":"完成","wp":"n","rl":"0"}]}]}]}}}}""",
                    )
                }

                override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                    webSocket.close(code, reason)
                }
            }),
        )
        server.start()
        try {
            val responses = CopyOnWriteArrayList<DoubaoSaucWebSocketClient.SaucServerEvent.Response>()
            val finalLatch = CountDownLatch(1)
            val errors = CopyOnWriteArrayList<String>()

            val session = XfyunRtasrWebSocketClient.openSession(
                baseClient = OkHttpClient(),
                config = XfyunRtasrWebSocketClient.RtasrSessionConfig(
                    wsUrl = server.url("/ast/communicate/v1").toString(),
                    apiKey = "app1:key1:secret1",
                    modelId = "rtasr-llm-autodialect",
                    requestSpeakerInfo = false,
                ),
                listener = object : DoubaoSaucWebSocketClient.SaucSessionListener {
                    override fun onResponse(event: DoubaoSaucWebSocketClient.SaucServerEvent.Response) {
                        responses.add(event)
                        if (event.isFinalPacket) finalLatch.countDown()
                    }

                    override fun onError(code: Int, message: String) {
                        errors.add("$code:$message")
                        finalLatch.countDown()
                    }

                    override fun onClosed() = Unit
                },
            )

            assertTrue(wsOpened.await(5, TimeUnit.SECONDS))
            // Send 3000 bytes BEFORE started frame arrives: must be buffered, not sent yet.
            val pcm = ByteArray(3000) { (it % 127).toByte() }
            session.sendPcm(pcm)
            Thread.sleep(100)
            assertTrue("No binary frames may be sent before started", binarySizes.isEmpty())

            // Now server sends started with sessionId
            serverWsRef.get().send("""{"msg_type":"action","data":{"action":"started","sessionId":"xf_sess_01"}}""")
            Thread.sleep(150)
            assertEquals(listOf(1280, 1280), binarySizes.toList())

            // Server sends sentence 1 final, then session finishes -> flushes 440B remainder + end frame
            serverWsRef.get().send(
                """{"msg_type":"result","res_type":"asr","data":{"ls":false,"cn":{"st":{"bg":"0","ed":"100","type":"0","rt":[{"ws":[{"cw":[{"w":"第一句","wp":"n","rl":"1"}]}]}]}}}}""",
            )
            session.finishAudio()

            assertTrue(allReceived.await(5, TimeUnit.SECONDS))
            assertTrue(finalLatch.await(5, TimeUnit.SECONDS))
            assertTrue("Unexpected errors: $errors", errors.isEmpty())

            assertEquals(listOf(1280, 1280, 440), binarySizes.toList())
            assertEquals(1, textFrames.size)
            val endJson = JSONObject(textFrames[0])
            assertTrue(endJson.getBoolean("end"))
            assertEquals("xf_sess_01", endJson.getString("sessionId"))

            // Verify dictation mode concatenated sentence 1 + final sentence 2
            val finalResp = responses.last()
            assertTrue(finalResp.isFinalPacket)
            assertEquals("第一句完成", finalResp.text)
            val upgradePath = server.takeRequest(2, TimeUnit.SECONDS)?.path.orEmpty()
            assertTrue("Expected signature in $upgradePath", upgradePath.contains("signature="))
            assertTrue("Expected role_type=0 in $upgradePath", upgradePath.contains("role_type=0"))
            session.cancel()
        } finally {
            server.shutdown()
        }
    }

    @Test
    fun invalidCredentialsReportErrorImmediately() {
        val errorRef = AtomicReference<Pair<Int, String>?>()
        val latch = CountDownLatch(1)
        val session = XfyunRtasrWebSocketClient.openSession(
            baseClient = OkHttpClient(),
            config = XfyunRtasrWebSocketClient.RtasrSessionConfig(
                wsUrl = "ws://127.0.0.1:1/ast/communicate/v1",
                apiKey = "missing_parts",
                modelId = "rtasr-llm-autodialect",
            ),
            listener = object : DoubaoSaucWebSocketClient.SaucSessionListener {
                override fun onResponse(event: DoubaoSaucWebSocketClient.SaucServerEvent.Response) = Unit
                override fun onError(code: Int, message: String) {
                    errorRef.set(code to message)
                    latch.countDown()
                }
                override fun onClosed() = Unit
            },
        )
        assertTrue(latch.await(3, TimeUnit.SECONDS))
        assertEquals(401, errorRef.get()?.first)
        session.cancel()
    }

    // ==================== 5. ByokGateway Probe & Seeding ====================

    @Test
    fun mockWebSocketMeetingModeSpeakerTrackingAndPreStartedEndFrame() {
        val server = MockWebServer()
        val wsOpened = CountDownLatch(1)
        val receivedAll = CountDownLatch(2) // 1 audio chunk (600B) + 1 end text frame
        val binarySizes = CopyOnWriteArrayList<Int>()
        val textFrames = CopyOnWriteArrayList<String>()
        val serverWsRef = AtomicReference<WebSocket>()

        server.enqueue(
            MockResponse().withWebSocketUpgrade(object : WebSocketListener() {
                override fun onOpen(webSocket: WebSocket, response: Response) {
                    serverWsRef.set(webSocket)
                    wsOpened.countDown()
                }

                override fun onMessage(webSocket: WebSocket, bytes: ByteString) {
                    binarySizes.add(bytes.size)
                    receivedAll.countDown()
                }

                override fun onMessage(webSocket: WebSocket, text: String) {
                    textFrames.add(text)
                    receivedAll.countDown()
                    webSocket.send(
                        """{"msg_type":"result","res_type":"asr","data":{"ls":false,"cn":{"st":{"bg":"0","ed":"500","type":"0","rt":[{"ws":[{"cw":[{"w":"你好","wp":"n","rl":"1"}]}]}]}}}}""",
                    )
                    webSocket.send(
                        """{"msg_type":"result","res_type":"asr","data":{"ls":true,"cn":{"st":{"bg":"500","ed":"900","type":"0","rt":[{"ws":[{"cw":[{"w":"继续","wp":"n","rl":"0"}]}]}]}}}}""",
                    )
                }

                override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                    webSocket.close(code, reason)
                }
            }),
        )
        server.start()
        try {
            val responses = CopyOnWriteArrayList<DoubaoSaucWebSocketClient.SaucServerEvent.Response>()
            val finalLatch = CountDownLatch(1)
            val session = XfyunRtasrWebSocketClient.openSession(
                baseClient = OkHttpClient(),
                config = XfyunRtasrWebSocketClient.RtasrSessionConfig(
                    wsUrl = server.url("/ast/communicate/v1").toString(),
                    apiKey = "appM|keyM|secM",
                    modelId = "rtasr-llm-autominor",
                    requestSpeakerInfo = true,
                ),
                listener = object : DoubaoSaucWebSocketClient.SaucSessionListener {
                    override fun onResponse(event: DoubaoSaucWebSocketClient.SaucServerEvent.Response) {
                        responses.add(event)
                        if (event.isFinalPacket) finalLatch.countDown()
                    }
                    override fun onError(code: Int, message: String) {
                        finalLatch.countDown()
                    }
                    override fun onClosed() = Unit
                },
            )
            assertTrue(wsOpened.await(5, TimeUnit.SECONDS))
            // Send PCM and call finishAudio() BEFORE started frame arrives
            session.sendPcm(ByteArray(600) { 1 })
            session.finishAudio()
            Thread.sleep(80)
            assertTrue(binarySizes.isEmpty())
            assertTrue(textFrames.isEmpty())

            // Started arrives with no sessionId -> end frame should omit sessionId
            serverWsRef.get().send("""{"msg_type":"action","data":{"action":"started"}}""")
            assertTrue(receivedAll.await(5, TimeUnit.SECONDS))
            assertTrue(finalLatch.await(5, TimeUnit.SECONDS))
            assertEquals(listOf(600), binarySizes.toList())
            val endJson = JSONObject(textFrames[0])
            assertTrue(endJson.getBoolean("end"))
            assertFalse(endJson.has("sessionId"))
            val upgradePath = server.takeRequest(2, TimeUnit.SECONDS)?.path.orEmpty()
            assertTrue("Expected role_type=2 in $upgradePath", upgradePath.contains("role_type=2"))
            assertTrue("Expected lang=autominor in $upgradePath", upgradePath.contains("lang=autominor"))

            // Speaker role rl="0" continued rl="1" across utterances in meeting mode
            assertEquals(2, responses.size)
            assertEquals("1", responses[0].utterances.single().speaker)
            assertEquals("1", responses[1].utterances.single().speaker)
            assertEquals("继续", responses[1].text)
            session.cancel()
        } finally {
            server.shutdown()
        }
    }

    @Test
    fun byokGatewaySeedsXfyunAndProbesStartedFrcAndInvalidCredentials() = runBlocking {
        val vault = InMemoryCredentialVault()
        var persistedState: ByokPersistedState? = ByokPersistedState(
            providers = listOf(
                ProviderConfig(
                    id = "doubao_asr",
                    name = "火山豆包语音 ASR",
                    isBuiltinPreset = true,
                    baseUrl = "https://openspeech.bytedance.com/api/v3/auc/bigmodel",
                    authorizedBaseUrl = "https://openspeech.bytedance.com/api/v3/auc/bigmodel",
                    credRef = "cred:doubao:keep",
                    chatModelId = "",
                    asrModelId = "seed-asr-realtime-2.0",
                    presetModels = emptyList(),
                ),
            ),
            bindings = emptyMap(),
        )
        val stateStore = object : ByokStateStore {
            override fun load(): ByokPersistedState? = persistedState
            override fun save(state: ByokPersistedState) {
                persistedState = state
            }
        }
        val gateway = ByokGateway(
            vault = vault,
            stateStore = stateStore,
            seedBuiltinPresets = true,
        )

        val seeded = gateway.getProvider("xfyun_asr")
        assertNotNull(seeded)
        assertTrue(seeded!!.isBuiltinPreset)
        assertEquals("", seeded.chatModelId)
        assertEquals("rtasr-llm-autodialect", seeded.asrModelId)
        val doubao = gateway.getProvider("doubao_asr")
        assertNotNull(doubao)
        assertEquals("cred:doubao:keep", doubao!!.credRef)
        assertEquals("seed-asr-realtime-2.0", doubao.asrModelId)
        assertEquals(2, AiGatewayCatalog.asrPresetIdsFor("xfyun_asr").size)

        // refreshBuiltinPresetModelsIfNeeded fills blank asrModelId and clears chatModelId
        val refreshed = ByokGateway.refreshBuiltinPresetModelsIfNeeded(
            seeded.copy(chatModelId = "stale-chat", asrModelId = ""),
        )
        assertEquals("", refreshed.chatModelId)
        assertEquals("rtasr-llm-autodialect", refreshed.asrModelId)

        // Probe with invalid 1-part credential -> AUTH_FAILED
        gateway.saveProvider(seeded, rawApiKeyUpdate = "bad_single_key")
        val badCredReport = gateway.probeProvider("xfyun_asr")
        assertFalse(badCredReport.chatOk)
        assertEquals(ProbeErrorKind.AUTH_FAILED, badCredReport.errorKind)

        // Probe with MockWebSocket returning started -> OK & sends end frame with sessionId
        val server = MockWebServer()
        val endFrameLatch = CountDownLatch(1)
        val receivedEndFrame = AtomicReference("")
        server.enqueue(
            MockResponse().withWebSocketUpgrade(object : WebSocketListener() {
                override fun onOpen(webSocket: WebSocket, response: Response) {
                    webSocket.send("""{"msg_type":"action","data":{"action":"started","sessionId":"probe_123"}}""")
                }

                override fun onMessage(webSocket: WebSocket, text: String) {
                    receivedEndFrame.set(text)
                    endFrameLatch.countDown()
                }

                override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                    webSocket.close(code, reason)
                }
            }),
        )
        // Second connection returns frc auth error
        server.enqueue(
            MockResponse().withWebSocketUpgrade(object : WebSocketListener() {
                override fun onOpen(webSocket: WebSocket, response: Response) {
                    webSocket.send("""{"msg_type":"result","res_type":"frc","code":10105,"desc":"illegal access"}""")
                }

                override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                    webSocket.close(code, reason)
                }
            }),
        )
        server.start()
        try {
            val mockUrl = server.url("/ast/communicate/v1").toString()
            val mockProvider = seeded.copy(baseUrl = mockUrl, authorizedBaseUrl = mockUrl)
            gateway.saveProvider(mockProvider, rawApiKeyUpdate = "appX:keyX:secX")
            gateway.authorizeEndpointChange("xfyun_asr", mockUrl)

            // Verify secret is never persisted in byok_state.json equivalent
            val savedProviders = stateStore.load()?.providers.orEmpty()
            val serialized = savedProviders.joinToString("|") { "${it.id}:${it.credRef}:${it.baseUrl}" }
            assertFalse(serialized.contains("secX"))
            assertFalse(serialized.contains("keyX"))

            val okReport = gateway.probeProvider("xfyun_asr")
            assertTrue("Expected ok probe, got $okReport", okReport.chatOk)
            assertTrue(okReport.asrCapable)
            assertEquals(ProbeErrorKind.NONE, okReport.errorKind)
            assertTrue(endFrameLatch.await(3, TimeUnit.SECONDS))
            val endJson = JSONObject(receivedEndFrame.get())
            assertTrue(endJson.getBoolean("end"))
            assertEquals("probe_123", endJson.getString("sessionId"))

            val frcReport = gateway.probeProvider("xfyun_asr")
            assertFalse(frcReport.chatOk)
            assertEquals(ProbeErrorKind.AUTH_FAILED, frcReport.errorKind)
            assertTrue(frcReport.detail.contains("10105"))
        } finally {
            server.shutdown()
        }
    }

    // ==================== 6. Capability Resolver & ProviderEditorController ====================

    @Test
    fun capabilityResolverAutoDedupsAndRoutesBeforeGenericWss() {
        val xfyun = ProviderConfig(
            id = "xfyun_asr",
            name = "讯飞实时转写大模型",
            isBuiltinPreset = true,
            baseUrl = "wss://office-api-ast-dx.iflyaisol.com/ast/communicate/v1",
            authorizedBaseUrl = "wss://office-api-ast-dx.iflyaisol.com/ast/communicate/v1",
            credRef = "ref",
            chatModelId = "",
            asrModelId = "rtasr-llm-autodialect",
            presetModels = emptyList(),
        )
        assertTrue(AsrCapabilityResolver.isXfyunRtasrModel("rtasr-llm-autodialect", xfyun.baseUrl, xfyun.id))
        assertFalse(AsrCapabilityResolver.isDoubaoSaucModel("rtasr-llm-autodialect", xfyun.baseUrl))

        val profile = AsrCapabilityResolver.resolveCloudProfile(xfyun)
        assertEquals(AsrTransportProtocol.XFYUN_RTASR_WS, profile.protocol)
        assertTrue(AsrCapabilityResolver.isCloudStreamingWs(profile.protocol))
        assertTrue(profile.supportsNativeStreaming)
        assertTrue(profile.supportsSessionDiarization)
        assertFalse(profile.supportsHotwords)
        assertFalse(profile.needsLocalStreamingPreview)
        assertFalse(profile.needsLocalSpeakerDiarization)
        assertEquals(emptyList<String>(), AsrCapabilityResolver.requiredLocalPackIds(profile))
        assertEquals("讯飞实时大模型 + 声纹", profile.summaryBadge)

        val kind = AndroidAsrSessionTransport.resolveCloudAsrKind(xfyun, "rtasr-llm-autominor")
        assertEquals(AndroidAsrSessionTransport.Companion.CloudAsrProviderKind.XFYUN_RTASR_WS, kind)
        assertFalse(AndroidAsrSessionTransport.supportsM4aUpload(kind))

        // ProviderEditorController validates partial 3-part credentials without overwriting stored secret
        val vault = InMemoryCredentialVault()
        val gateway = ByokGateway(vault = vault, seedBuiltinPresets = true)
        val seeded = gateway.getProvider("xfyun_asr")!!
        gateway.saveProvider(seeded, rawApiKeyUpdate = "origApp:origKey:origSec")

        val editor = ProviderEditorController(gateway)
        editor.openProvider("xfyun_asr")
        assertTrue(editor.state.value.isPureAsrProvider)

        // All blank preserves existing stored secret when changing model
        editor.updateAsrModelId("rtasr-llm-autominor")
        assertTrue(editor.requestSave() is SaveActionOutcome.Saved)
        assertEquals(
            "origApp:origKey:origSec",
            (gateway.resolveAuthorizedCredential("xfyun_asr") as CredentialAuthResult.Authorized).apiKey,
        )

        // Partial draft (1 or 2 parts) fails validation on save and probe, leaving vault intact
        editor.updateApiKeyDraft("onlyApp::")
        assertTrue(editor.requestSave() is SaveActionOutcome.ValidationError)
        runBlocking {
            assertTrue(editor.requestProbe() is ProbeActionOutcome.ValidationError)
        }
        assertEquals(
            "origApp:origKey:origSec",
            (gateway.resolveAuthorizedCredential("xfyun_asr") as CredentialAuthResult.Authorized).apiKey,
        )

        editor.updateApiKeyDraft("newApp:newKey:")
        assertTrue(editor.requestSave() is SaveActionOutcome.ValidationError)
        assertEquals(
            "origApp:origKey:origSec",
            (gateway.resolveAuthorizedCredential("xfyun_asr") as CredentialAuthResult.Authorized).apiKey,
        )

        // Complete 3-part draft succeeds
        editor.updateApiKeyDraft("newApp:newKey:newSec")
        assertTrue(editor.requestSave() is SaveActionOutcome.Saved)
        assertEquals(
            "newApp:newKey:newSec",
            (gateway.resolveAuthorizedCredential("xfyun_asr") as CredentialAuthResult.Authorized).apiKey,
        )

        // Binding check
        assertEquals(
            RouteBinding.Provider("xfyun_asr"),
            RouteBinding.Provider("xfyun_asr"),
        )
    }

    @Test
    fun formatUtcTimestampAndZeroPaddedCodeAndDataActionError() {
        val formatted = XfyunRtasrWebSocketClient.formatUtcTimestamp(
            java.time.Instant.parse("2026-12-31T02:20:30Z"),
        )
        assertEquals("2026-12-31T10:20:30+0800", formatted)

        // Zero-padded code "00000" must NOT be misclassified as an error
        val okStarted = XfyunRtasrWebSocketClient.parseServerMessage(
            """{"msg_type":"action","code":"00000","data":{"action":"started","sessionId":"s_ok"}}""",
        )
        assertEquals(XfyunRtasrWebSocketClient.RtasrServerEvent.Started("s_ok"), okStarted)

        // Nested data.action == "error" without code field must be surfaced as Error
        val nestedErr = XfyunRtasrWebSocketClient.parseServerMessage(
            """{"msg_type":"action","data":{"action":"error","desc":"bad handshake"}}""",
        ) as XfyunRtasrWebSocketClient.RtasrServerEvent.Error
        assertEquals("bad handshake", nestedErr.message)
    }

    @Test
    fun preStartedBufferIsCappedAt128Kb() {
        val server = MockWebServer()
        val wsOpened = CountDownLatch(1)
        val totalBinaryBytes = java.util.concurrent.atomic.AtomicInteger(0)
        val endLatch = CountDownLatch(1)
        val serverWsRef = AtomicReference<WebSocket>()

        server.enqueue(
            MockResponse().withWebSocketUpgrade(object : WebSocketListener() {
                override fun onOpen(webSocket: WebSocket, response: Response) {
                    serverWsRef.set(webSocket)
                    wsOpened.countDown()
                }

                override fun onMessage(webSocket: WebSocket, bytes: ByteString) {
                    totalBinaryBytes.addAndGet(bytes.size)
                }

                override fun onMessage(webSocket: WebSocket, text: String) {
                    endLatch.countDown()
                }

                override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                    webSocket.close(code, reason)
                }
            }),
        )
        server.start()
        try {
            val session = XfyunRtasrWebSocketClient.openSession(
                baseClient = OkHttpClient(),
                config = XfyunRtasrWebSocketClient.RtasrSessionConfig(
                    wsUrl = server.url("/ast/communicate/v1").toString(),
                    apiKey = "appB:keyB:secB",
                    modelId = "rtasr-llm-autodialect",
                ),
                listener = object : DoubaoSaucWebSocketClient.SaucSessionListener {
                    override fun onResponse(event: DoubaoSaucWebSocketClient.SaucServerEvent.Response) = Unit
                    override fun onError(code: Int, message: String) = Unit
                    override fun onClosed() = Unit
                },
            )
            assertTrue(wsOpened.await(5, TimeUnit.SECONDS))
            // Write 160 KB (> 128 KB limit) before started arrives
            session.sendPcm(ByteArray(160 * 1024) { 2 })
            session.finishAudio()
            serverWsRef.get().send("""{"msg_type":"action","data":{"action":"started","sessionId":"buf_cap"}}""")

            assertTrue(endLatch.await(5, TimeUnit.SECONDS))
            assertEquals(XfyunRtasrWebSocketClient.MAX_PRE_READY_BUFFER_BYTES, totalBinaryBytes.get())
            session.cancel()
        } finally {
            server.shutdown()
        }
    }

    @Test
    fun meetingModePreservesDuplicateOrZeroEndMsAndDictationPreservesTrailingPartialOnEmptyFinal() {
        // Meeting mode: consecutive definite utterances with ed=0 and duplicate ed=1000
        val meetingServer = MockWebServer()
        val mOpened = CountDownLatch(1)
        val mFinal = CountDownLatch(1)
        val mServerWs = AtomicReference<WebSocket>()
        meetingServer.enqueue(
            MockResponse().withWebSocketUpgrade(object : WebSocketListener() {
                override fun onOpen(webSocket: WebSocket, response: Response) {
                    mServerWs.set(webSocket)
                    mOpened.countDown()
                }
                override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                    webSocket.close(code, reason)
                }
            }),
        )
        meetingServer.start()

        // Dictation mode: partial followed by empty ls=true packet
        val dictServer = MockWebServer()
        val dOpened = CountDownLatch(1)
        val dFinal = CountDownLatch(1)
        val dServerWs = AtomicReference<WebSocket>()
        dictServer.enqueue(
            MockResponse().withWebSocketUpgrade(object : WebSocketListener() {
                override fun onOpen(webSocket: WebSocket, response: Response) {
                    dServerWs.set(webSocket)
                    dOpened.countDown()
                }
                override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                    webSocket.close(code, reason)
                }
            }),
        )
        dictServer.start()

        try {
            val tracker = MeetingRecorderController.Companion.SaucUtteranceTracker()
            val committedTexts = CopyOnWriteArrayList<String>()
            val meetingSession = XfyunRtasrWebSocketClient.openSession(
                baseClient = OkHttpClient(),
                config = XfyunRtasrWebSocketClient.RtasrSessionConfig(
                    wsUrl = meetingServer.url("/ast/communicate/v1").toString(),
                    apiKey = "appT:keyT:secT",
                    modelId = "rtasr-llm-autodialect",
                    requestSpeakerInfo = true,
                ),
                listener = object : DoubaoSaucWebSocketClient.SaucSessionListener {
                    override fun onResponse(event: DoubaoSaucWebSocketClient.SaucServerEvent.Response) {
                        tracker.onResponse(event, nowOffsetMs = 5000L).committed.forEach {
                            committedTexts.add("${it.speakerId}:${it.text}")
                        }
                        if (event.isFinalPacket) mFinal.countDown()
                    }
                    override fun onError(code: Int, message: String) {
                        mFinal.countDown()
                    }
                    override fun onClosed() = Unit
                },
            )
            assertTrue(mOpened.await(5, TimeUnit.SECONDS))
            val ws = mServerWs.get()
            ws.send("""{"msg_type":"action","data":{"action":"started","sessionId":"m1"}}""")
            ws.send("""{"msg_type":"result","res_type":"asr","data":{"ls":false,"cn":{"st":{"bg":0,"ed":0,"type":"0","rt":[{"ws":[{"cw":[{"w":"第一句","wp":"n","rl":"1"}]}]}]}}}}""")
            ws.send("""{"msg_type":"result","res_type":"asr","data":{"ls":false,"cn":{"st":{"bg":0,"ed":0,"type":"0","rt":[{"ws":[{"cw":[{"w":"第二句","wp":"n","rl":"2"}]}]}]}}}}""")
            ws.send("""{"msg_type":"result","res_type":"asr","data":{"ls":false,"cn":{"st":{"bg":100,"ed":1000,"type":"0","rt":[{"ws":[{"cw":[{"w":"第三句","wp":"n","rl":"0"}]}]}]}}}}""")
            ws.send("""{"msg_type":"result","res_type":"asr","data":{"ls":false,"cn":{"st":{"bg":100,"ed":1000,"type":"0","rt":[{"ws":[{"cw":[{"w":"第四句","wp":"n","rl":"1"}]}]}]}}}}""")
            ws.send("""{"msg_type":"result","res_type":"asr","data":{"ls":false,"cn":{"st":{"bg":1200,"ed":1500,"type":"1","rt":[{"ws":[{"cw":[{"w":"尾句","wp":"n","rl":"1"}]}]}]}}}}""")
            ws.send("""{"msg_type":"result","res_type":"asr","data":{"ls":true}}""")
            assertTrue(mFinal.await(5, TimeUnit.SECONDS))
            assertEquals(
                listOf("发言人 A:第一句", "发言人 B:第二句", "发言人 B:第三句", "发言人 A:第四句", "发言人 A:尾句"),
                committedTexts.toList(),
            )
            meetingSession.cancel()

            val dictResponses = CopyOnWriteArrayList<DoubaoSaucWebSocketClient.SaucServerEvent.Response>()
            val dictSession = XfyunRtasrWebSocketClient.openSession(
                baseClient = OkHttpClient(),
                config = XfyunRtasrWebSocketClient.RtasrSessionConfig(
                    wsUrl = dictServer.url("/ast/communicate/v1").toString(),
                    apiKey = "appD:keyD:secD",
                    modelId = "rtasr-llm-autodialect",
                    requestSpeakerInfo = false,
                ),
                listener = object : DoubaoSaucWebSocketClient.SaucSessionListener {
                    override fun onResponse(event: DoubaoSaucWebSocketClient.SaucServerEvent.Response) {
                        dictResponses.add(event)
                        if (event.isFinalPacket) dFinal.countDown()
                    }
                    override fun onError(code: Int, message: String) {
                        dFinal.countDown()
                    }
                    override fun onClosed() = Unit
                },
            )
            assertTrue(dOpened.await(5, TimeUnit.SECONDS))
            val dws = dServerWs.get()
            dws.send("""{"msg_type":"action","data":{"action":"started","sessionId":"d1"}}""")
            dws.send("""{"msg_type":"result","res_type":"asr","data":{"ls":false,"cn":{"st":{"bg":0,"ed":300,"type":"0","rt":[{"ws":[{"cw":[{"w":"前文","wp":"n","rl":"0"}]}]}]}}}}""")
            dws.send("""{"msg_type":"result","res_type":"asr","data":{"ls":false,"cn":{"st":{"bg":300,"ed":600,"type":"1","rt":[{"ws":[{"cw":[{"w":"未定稿","wp":"n","rl":"0"}]}]}]}}}}""")
            dws.send("""{"msg_type":"result","res_type":"asr","data":{"ls":true}}""")
            assertTrue(dFinal.await(5, TimeUnit.SECONDS))
            assertEquals("前文未定稿", dictResponses.last().text)
            assertTrue(dictResponses.last().isFinalPacket)
            dictSession.cancel()
        } finally {
            meetingServer.shutdown()
            dictServer.shutdown()
        }
    }

    @Test
    fun malformedUrlAndPostReleaseFallbackAreHandledSafely() = runBlocking {
        // Malformed URL reports error cleanly instead of throwing uncaught
        val errRef = AtomicReference<String?>(null)
        val errLatch = CountDownLatch(1)
        val session = XfyunRtasrWebSocketClient.openSession(
            baseClient = OkHttpClient(),
            config = XfyunRtasrWebSocketClient.RtasrSessionConfig(
                wsUrl = "ftp://invalid-scheme.example/ast/communicate/v1",
                apiKey = "app1:key1:sec1",
            ),
            listener = object : DoubaoSaucWebSocketClient.SaucSessionListener {
                override fun onResponse(event: DoubaoSaucWebSocketClient.SaucServerEvent.Response) = Unit
                override fun onError(code: Int, message: String) {
                    errRef.set(message)
                    errLatch.countDown()
                }
                override fun onClosed() = Unit
            },
        )
        assertTrue(errLatch.await(3, TimeUnit.SECONDS))
        assertTrue(errRef.get().orEmpty().contains("INVALID_XFYUN_URL"))
        session.cancel()

        // ByokGateway.probeProvider handles malformed URL cleanly
        val gateway = ByokGateway(vault = InMemoryCredentialVault(), seedBuiltinPresets = true)
        val xfyun = gateway.getProvider("xfyun_asr")!!
        val badUrl = "ftp://invalid-scheme.example/ast/communicate/v1"
        gateway.saveProvider(xfyun.copy(baseUrl = badUrl, authorizedBaseUrl = badUrl), rawApiKeyUpdate = "a:b:c")
        gateway.authorizeEndpointChange("xfyun_asr", badUrl)
        val probe = gateway.probeProvider("xfyun_asr")
        assertFalse(probe.chatOk)
        assertEquals(ProbeErrorKind.UNKNOWN, probe.errorKind)

        // submitPostReleaseBatchFallback must return false for xfyun_asr (WS-only)
        val transport = AndroidAsrSessionTransport(gateway = gateway)
        val accepted = transport.submitPostReleaseBatchFallback(
            targetScope = AsrScopeTag.CLOUD_ASR,
            targetProviderId = "xfyun_asr",
            voiceTxnId = 900L,
            captureId = 901L,
            bufferedPcm = ByteArray(320) { 1 },
            hotwords = emptyList(),
            listener = object : AsrStreamListener {
                override fun onPartial(voiceTxnId: Long, captureId: Long, text: String) = Unit
                override fun onFinal(voiceTxnId: Long, captureId: Long, text: String, readyMs: Long) = Unit
                override fun onIncompleteOrFailed(voiceTxnId: Long, captureId: Long, partialText: String?, reason: String) = Unit
            },
        )
        assertFalse("xfyun_asr must not enter HTTP upload fallback", accepted)
        transport.shutdown()
    }
}
