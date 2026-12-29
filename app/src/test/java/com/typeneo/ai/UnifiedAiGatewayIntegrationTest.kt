package com.typeneo.ai

import android.os.ParcelFileDescriptor
import com.typeneo.ai.gateway.AiGatewayCatalog
import com.typeneo.ai.gateway.AiGatewayRoutingStore
import com.typeneo.ai.gateway.ModelCapability
import com.typeneo.ai.gateway.SceneModelTarget
import com.typeneo.ai.gateway.ThinkingPolicy
import com.typeneo.contracts.AiActionTxn
import com.typeneo.contracts.AiScene
import com.typeneo.contracts.AsrScopeTag
import com.typeneo.contracts.AsrStreamListener
import com.typeneo.contracts.InputTarget
import com.typeneo.contracts.ProbeErrorKind
import com.typeneo.contracts.ProviderConfig
import com.typeneo.contracts.RouteBinding
import com.typeneo.contracts.ScopedRead
import com.typeneo.contracts.TypeNeoPrefs
import kotlinx.coroutines.runBlocking
import okhttp3.OkHttpClient
import okhttp3.mockwebserver.Dispatcher
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import okhttp3.mockwebserver.RecordedRequest
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

class UnifiedAiGatewayIntegrationTest {

    private lateinit var server: MockWebServer
    private lateinit var vault: InMemoryCredentialVault
    private lateinit var revocationStore: InMemoryLegacyRevocationStore
    private lateinit var tempDir: File

    @Before
    fun setUp() {
        server = MockWebServer()
        server.start()
        vault = InMemoryCredentialVault()
        revocationStore = InMemoryLegacyRevocationStore()
        tempDir = createTempDir("typeneo-gateway-test")
    }

    @After
    fun tearDown() {
        server.shutdown()
        tempDir.deleteRecursively()
    }

    private fun newTxn(id: Long, text: String): AiActionTxn = AiActionTxn(
        aiTxnId = id,
        target = InputTarget.HOST_EDITOR,
        sessionId = 1L,
        conversationId = 10L,
        editVersion = 1L,
        policyRev = 1L,
        readScope = ScopedRead.FullText(text, 123L),
        sanitizedRequest = PrivacySanitizer().sanitize(text, emptySet()),
    )

    private fun saveAndAuthorize(
        gateway: ByokGateway,
        id: String,
        name: String,
        baseUrl: String,
        apiKey: String,
        chatModel: String,
        asrModel: String? = null,
    ) {
        gateway.saveProvider(
            ProviderConfig(
                id = id,
                name = name,
                isBuiltinPreset = true,
                baseUrl = baseUrl,
                authorizedBaseUrl = baseUrl,
                credRef = null,
                chatModelId = chatModel,
                asrModelId = asrModel,
                presetModels = emptyList(),
            ),
            rawApiKeyUpdate = apiKey,
        )
        gateway.authorizeEndpointChange(id, baseUrl)
    }

    @Test
    fun thinkingPolicyIsolation_canDisableAndAdaptiveOnlyAndReasoningSuppression() {
        val primaryUrl = server.url("/ant/v1").toString().trimEnd('/')
        val gateway = ByokGateway(vault = vault, legacyRevocationStore = revocationStore)
        saveAndAuthorize(
            gateway = gateway,
            id = "antdigital",
            name = "AntDigital",
            baseUrl = primaryUrl,
            apiKey = "sk-ant-test-key-123456",
            chatModel = "DeepSeek-V4.1-Flash",
        )
        saveAndAuthorize(
            gateway = gateway,
            id = "minimax",
            name = "MiniMax",
            baseUrl = server.url("/mm/v1").toString().trimEnd('/'),
            apiKey = "sk-mm-test-key-123456",
            chatModel = "MiniMax-M4-Highspeed",
            asrModel = "asr-1.0",
        )

        val routingStore = AiGatewayRoutingStore()
        val client = AiTextClient(gateway = gateway, routingStore = routingStore)

        // 1) VOICE_POST_PROCESS + CAN_DISABLE (DeepSeek-V4.1-Flash) => thinking.disabled + temp 0.2
        gateway.bindScene(AiScene.VOICE_POST_PROCESS, RouteBinding.Provider("antdigital"))
        routingStore.setPrimaryModelOverride(AiScene.VOICE_POST_PROCESS, "DeepSeek-V4.1-Flash")
        server.enqueue(
            MockResponse()
                .setHeader("Content-Type", "text/event-stream; charset=utf-8")
                .setBody("data: {\"choices\":[{\"delta\":{\"content\":\"润色完成。\"}}]}\n\ndata: [DONE]\n\n"),
        )
        val latch1 = CountDownLatch(1)
        val out1 = AtomicReference("")
        client.streamForScene(
            scene = AiScene.VOICE_POST_PROCESS,
            txnId = 1L,
            systemPrompt = "polish",
            userText = "呃你好啊",
            historyPairs = emptyList(),
            onDelta = { _, _ -> },
            onComplete = { _, full -> out1.set(full); latch1.countDown() },
            onError = { _, _, _ -> latch1.countDown() },
        )
        assertTrue(latch1.await(5, TimeUnit.SECONDS))
        assertEquals("润色完成。", out1.get())
        val req1Json = JSONObject(server.takeRequest().body.readUtf8())
        assertEquals("DeepSeek-V4.1-Flash", req1Json.getString("model"))
        assertEquals("disabled", req1Json.getJSONObject("thinking").getString("type"))
        assertEquals(0.2, req1Json.getDouble("temperature"), 0.001)

        // 2) VOICE_POST_PROCESS + ADAPTIVE_ONLY (MiniMax-M4-Highspeed) => NEVER thinking.disabled or none
        gateway.bindScene(AiScene.VOICE_POST_PROCESS, RouteBinding.Provider("minimax"))
        routingStore.setPrimaryModelOverride(AiScene.VOICE_POST_PROCESS, "MiniMax-M4-Highspeed")
        server.enqueue(
            MockResponse()
                .setHeader("Content-Type", "text/event-stream; charset=utf-8")
                .setBody(
                    "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"内部思考不能泄漏\"}}]}\n\n" +
                        "data: {\"choices\":[{\"delta\":{\"content\":\"最终输出\"}}]}\n\n" +
                        "data: [DONE]\n\n",
                ),
        )
        val latch2 = CountDownLatch(1)
        val out2 = AtomicReference("")
        val deltas2 = StringBuilder()
        client.streamForScene(
            scene = AiScene.VOICE_POST_PROCESS,
            txnId = 2L,
            systemPrompt = "polish",
            userText = "测试",
            historyPairs = emptyList(),
            onDelta = { _, chunk -> deltas2.append(chunk) },
            onComplete = { _, full -> out2.set(full); latch2.countDown() },
            onError = { _, _, _ -> latch2.countDown() },
        )
        assertTrue(latch2.await(5, TimeUnit.SECONDS))
        assertEquals("最终输出", out2.get())
        assertFalse(deltas2.toString().contains("内部思考"))
        val req2Json = JSONObject(server.takeRequest().body.readUtf8())
        assertFalse(req2Json.has("thinking"))
        assertEquals("low", req2Json.getString("reasoning_effort"))

        // 3) THINK_REWRITE_ASK with askAiEffort = "high"
        routingStore.setAskAiEffort("high")
        gateway.bindScene(AiScene.THINK_REWRITE_ASK, RouteBinding.Provider("minimax"))
        routingStore.setPrimaryModelOverride(AiScene.THINK_REWRITE_ASK, "MiniMax-M4-Highspeed")
        server.enqueue(
            MockResponse()
                .setHeader("Content-Type", "text/event-stream; charset=utf-8")
                .setBody("data: {\"choices\":[{\"delta\":{\"content\":\"回答\"}}]}\n\ndata: [DONE]\n\n"),
        )
        val latch3 = CountDownLatch(1)
        client.streamAsk(
            txn = newTxn(3L, "hi"),
            historyPairs = emptyList(),
            onDelta = { _, _ -> },
            onComplete = { _, _ -> latch3.countDown() },
            onError = { _, _, _ -> latch3.countDown() },
        )
        assertTrue(latch3.await(5, TimeUnit.SECONDS))
        val req3Json = JSONObject(server.takeRequest().body.readUtf8())
        assertEquals("high", req3Json.getString("reasoning_effort"))
        assertFalse(req3Json.has("thinking"))
    }

    @Test
    fun probeProvider_succeedsWithReasoningContentOnlyChunkBeforeContent() = runBlocking {
        val gateway = ByokGateway(vault = vault, legacyRevocationStore = revocationStore)
        saveAndAuthorize(
            gateway = gateway,
            id = "minimax",
            name = "MiniMax",
            baseUrl = server.url("/mm/v1").toString().trimEnd('/'),
            apiKey = "sk-mm-test-key-123456",
            chatModel = "MiniMax-M4-Highspeed",
            asrModel = "asr-1.0",
        )
        server.enqueue(
            MockResponse()
                .setHeader("Content-Type", "text/event-stream; charset=utf-8")
                .setBody("data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"thinking\"}}]}\n\ndata: [DONE]\n\n"),
        )
        val report = gateway.probeProvider("minimax")
        assertTrue("Expected probe to pass on reasoning_content chunk, got $report", report.chatOk)
        assertEquals(ProbeErrorKind.NONE, report.errorKind)
        val reqJson = JSONObject(server.takeRequest().body.readUtf8())
        assertFalse(reqJson.has("thinking"))
        assertEquals("low", reqJson.getString("reasoning_effort"))
        assertEquals(64, reqJson.getInt("max_tokens"))
    }

    @Test
    fun fetchAvailableModels_mergesWithoutDuplicatesAndSkipsMiniMax() = runBlocking {
        val gateway = ByokGateway(vault = vault, legacyRevocationStore = revocationStore)
        saveAndAuthorize(
            gateway = gateway,
            id = "antdigital",
            name = "AntDigital",
            baseUrl = server.url("/ant/v1").toString().trimEnd('/'),
            apiKey = "sk-ant-123456",
            chatModel = "DeepSeek-V4.1-Flash",
        )
        saveAndAuthorize(
            gateway = gateway,
            id = "minimax",
            name = "MiniMax",
            baseUrl = server.url("/mm/v1").toString().trimEnd('/'),
            apiKey = "sk-mm-123456",
            chatModel = "MiniMax-M4-Highspeed",
            asrModel = "asr-1.0",
        )

        server.enqueue(
            MockResponse().setBody(
                """
                {
                  "data": [
                    {"id": "DeepSeek-V4.1-Flash", "name": "Dup"},
                    {"id": "Custom-Ling-Pro", "name": "Ling Pro"},
                    {"id": "Vendor-ASR-Fast", "name": "Fast ASR"}
                  ]
                }
                """.trimIndent(),
            ),
        )
        val antModels = gateway.fetchAvailableModels("antdigital").getOrThrow()
        assertEquals(1, antModels.count { it.id == "DeepSeek-V4.1-Flash" })
        assertTrue(antModels.any { it.id == "Custom-Ling-Pro" && it.capability == ModelCapability.CHAT })
        assertTrue(antModels.any { it.id == "Vendor-ASR-Fast" && it.capability == ModelCapability.ASR })

        // MiniMax has modelsPath = null -> returns presets directly with 0 HTTP calls.
        val beforeCount = server.requestCount
        val mmModels = gateway.fetchAvailableModels("minimax").getOrThrow()
        assertEquals(beforeCount, server.requestCount)
        assertTrue(mmModels.any { it.id == "MiniMax-M4-Highspeed" && it.thinkingPolicy == ThinkingPolicy.ADAPTIVE_ONLY })
    }

    @Test
    fun aiTextClient_preFirstTokenFallbackAndNoPostFirstTokenFallback() {
        val gateway = ByokGateway(vault = vault, legacyRevocationStore = revocationStore)
        saveAndAuthorize(
            gateway = gateway,
            id = "antdigital",
            name = "AntDigital",
            baseUrl = server.url("/ant/v1").toString().trimEnd('/'),
            apiKey = "sk-ant-123456",
            chatModel = "DeepSeek-V4.1-Flash",
        )
        saveAndAuthorize(
            gateway = gateway,
            id = "minimax",
            name = "MiniMax",
            baseUrl = server.url("/mm/v1").toString().trimEnd('/'),
            apiKey = "sk-mm-123456",
            chatModel = "DeepSeek-Flash",
        )
        val routingStore = AiGatewayRoutingStore()
        gateway.bindScene(AiScene.VOICE_POST_PROCESS, RouteBinding.Provider("antdigital"))
        routingStore.setFallback(AiScene.VOICE_POST_PROCESS, SceneModelTarget("minimax", "DeepSeek-Flash"))
        val client = AiTextClient(gateway = gateway, routingStore = routingStore)

        // Primary 429 -> falls back seamlessly to MiniMax DeepSeek-Flash
        server.dispatcher = object : Dispatcher() {
            override fun dispatch(request: RecordedRequest): MockResponse {
                return if (request.path?.startsWith("/ant/") == true) {
                    MockResponse().setResponseCode(429).setBody("rate limit")
                } else {
                    MockResponse()
                        .setHeader("Content-Type", "text/event-stream; charset=utf-8")
                        .setBody("data: {\"choices\":[{\"delta\":{\"content\":\"兜底成功\"}}]}\n\ndata: [DONE]\n\n")
                }
            }
        }
        val latch = CountDownLatch(1)
        val textRef = AtomicReference("")
        client.streamForScene(
            scene = AiScene.VOICE_POST_PROCESS,
            txnId = 10L,
            systemPrompt = "polish",
            userText = "你好",
            historyPairs = emptyList(),
            onDelta = { _, _ -> },
            onComplete = { _, full -> textRef.set(full); latch.countDown() },
            onError = { _, _, _ -> latch.countDown() },
        )
        assertTrue(latch.await(5, TimeUnit.SECONDS))
        assertEquals("兜底成功", textRef.get())

        // OfflineOnly MUST NEVER fall back to cloud
        gateway.bindScene(AiScene.VOICE_POST_PROCESS, RouteBinding.OfflineOnly)
        val offLatch = CountDownLatch(1)
        val offErr = AtomicReference<ProbeErrorKind?>(null)
        client.streamForScene(
            scene = AiScene.VOICE_POST_PROCESS,
            txnId = 11L,
            systemPrompt = "polish",
            userText = "你好",
            historyPairs = emptyList(),
            onDelta = { _, _ -> },
            onComplete = { _, _ -> offLatch.countDown() },
            onError = { _, kind, _ -> offErr.set(kind); offLatch.countDown() },
        )
        assertTrue(offLatch.await(5, TimeUnit.SECONDS))
        assertEquals(ProbeErrorKind.NETWORK_UNREACHABLE, offErr.get())
    }

    @Test
    fun deepSeekAsr_omitsModelFieldAndRejectsOversizedAudioWith413() {
        val dsProvider = ProviderConfig(
            id = "deepseek",
            name = "DeepSeek",
            isBuiltinPreset = true,
            baseUrl = "https://api.deepseek.com/v1",
            authorizedBaseUrl = "https://api.deepseek.com/v1",
            credRef = "cred:ds",
            chatModelId = "deepseek-flash",
            asrModelId = "deepseek-asr",
            presetModels = emptyList(),
        )
        val smallWav = AndroidAsrSessionTransport.buildWavBytes(ByteArray(320))
        val req = AndroidAsrSessionTransport.buildCloudAsrRequest(
            provider = dsProvider,
            apiKey = "sk-ds-test",
            asrModel = "deepseek-asr",
            wavBytes = smallWav,
            hotwords = listOf("张三"),
            requestSpeakerInfo = false,
        )
        assertEquals("https://api.deepseek.com/v1/tools/asr", req.url.toString())
        val sink = okio.Buffer()
        req.body!!.writeTo(sink)
        val bodyStr = sink.readUtf8()
        assertTrue(bodyStr.contains("name=\"file\""))
        assertFalse("DeepSeek ASR MUST NOT send model field", bodyStr.contains("name=\"model\""))

        // > 8 MiB rejected locally with HTTP_413
        var threw413 = false
        try {
            AndroidAsrSessionTransport.buildCloudAsrRequest(
                provider = dsProvider,
                apiKey = "sk-ds-test",
                asrModel = "deepseek-asr",
                wavBytes = ByteArray(AndroidAsrSessionTransport.DEEPSEEK_MAX_AUDIO_BYTES + 1),
                hotwords = emptyList(),
                requestSpeakerInfo = false,
            )
        } catch (e: AndroidAsrSessionTransport.Companion.DeepSeekPayloadTooLargeException) {
            threw413 = e.message.orEmpty().contains("HTTP_413")
        }
        assertTrue(threw413)
    }

    @Test
    fun asrRouter_siliconFlow429FallsBackToMiniMaxAnd413DoesNotFallback() {
        val gateway = ByokGateway(vault = vault, legacyRevocationStore = revocationStore)
        saveAndAuthorize(
            gateway = gateway,
            id = "siliconflow",
            name = "SiliconFlow",
            baseUrl = server.url("/sf/v1").toString().trimEnd('/'),
            apiKey = "sk-sf-123456",
            chatModel = "Qwen/Qwen3-8B",
            asrModel = "FunAudioLLM/SenseVoiceSmall",
        )
        saveAndAuthorize(
            gateway = gateway,
            id = "minimax",
            name = "MiniMax",
            baseUrl = server.url("/mm/v1").toString().trimEnd('/'),
            apiKey = "sk-mm-123456",
            chatModel = "MiniMax-M4-Highspeed",
            asrModel = "asr-1.0",
        )
        gateway.bindScene(AiScene.ONLINE_ASR, RouteBinding.Provider("siliconflow"))

        val transport = AndroidAsrSessionTransport(
            gateway = gateway,
            httpClient = OkHttpClient(),
            pipeStreamOpener = { ByteArrayInputStream(ByteArray(320)) },
            pipeCloser = {},
        )
        val router = AsrRouter(
            gateway = gateway,
            aiTextClient = AiTextClient(gateway),
            transport = transport,
            prefsProvider = { TypeNeoPrefs(autoFallbackOn = false) },
            explicitCloudFallbackProvider = { failed -> if (failed == "siliconflow") "minimax" else null },
            pipeFactory = { ParcelFileDescriptor(null) to ParcelFileDescriptor(null) },
            bufferedPcmProvider = { txnId, capId -> transport.getBufferedPcm(txnId, capId) },
        )

        // Case 1: SiliconFlow returns 429 -> falls back to MiniMax /speech_to_text
        val paths = mutableListOf<String>()
        server.dispatcher = object : Dispatcher() {
            override fun dispatch(request: RecordedRequest): MockResponse {
                val p = request.path.orEmpty()
                paths.add(p)
                return if (p.startsWith("/sf/")) {
                    MockResponse().setResponseCode(429).setBody("too many requests")
                } else {
                    MockResponse().setResponseCode(200).setBody("{\"text\":\"兜底识别成功\"}")
                }
            }
        }
        val latch1 = CountDownLatch(1)
        val res1 = AtomicReference("")
        router.startSession(
            sessionId = 1L,
            voiceTxnId = 100L,
            captureId = 1L,
            hotwordProvider = { emptyList() },
            listener = object : AsrStreamListener {
                override fun onPartial(voiceTxnId: Long, captureId: Long, text: String) {}
                override fun onFinal(voiceTxnId: Long, captureId: Long, finalText: String, readyMonotonicMs: Long) {
                    res1.set(finalText)
                    latch1.countDown()
                }
                override fun onIncompleteOrFailed(voiceTxnId: Long, captureId: Long, lastPartial: String?, reason: String) {
                    latch1.countDown()
                }
            },
        )
        router.finishAudio(100L, 1L, 3_000L)
        assertTrue(latch1.await(5, TimeUnit.SECONDS))
        assertEquals("兜底识别成功", res1.get())
        assertTrue(paths.any { it.contains("/sf/v1/audio/transcriptions") })
        assertTrue(paths.any { it.contains("/mm/v1/speech_to_text") })

        // Case 2: SiliconFlow returns 413 -> MUST NOT fall back to MiniMax
        paths.clear()
        server.dispatcher = object : Dispatcher() {
            override fun dispatch(request: RecordedRequest): MockResponse {
                paths.add(request.path.orEmpty())
                return MockResponse().setResponseCode(413).setBody("payload too large")
            }
        }
        val latch2 = CountDownLatch(1)
        val failReason = AtomicReference("")
        router.startSession(
            sessionId = 1L,
            voiceTxnId = 101L,
            captureId = 2L,
            hotwordProvider = { emptyList() },
            listener = object : AsrStreamListener {
                override fun onPartial(voiceTxnId: Long, captureId: Long, text: String) {}
                override fun onFinal(voiceTxnId: Long, captureId: Long, finalText: String, readyMonotonicMs: Long) {
                    latch2.countDown()
                }
                override fun onIncompleteOrFailed(voiceTxnId: Long, captureId: Long, lastPartial: String?, reason: String) {
                    failReason.set(reason)
                    latch2.countDown()
                }
            },
        )
        router.finishAudio(101L, 2L, 3_000L)
        assertTrue(latch2.await(5, TimeUnit.SECONDS))
        assertTrue(failReason.get().contains("413"))
        assertFalse("HTTP 413 must NOT fall back to MiniMax", paths.any { it.startsWith("/mm/") })
        transport.shutdown()
        router.shutdown()
    }

    @Test
    fun routingStore_persistsAtomicallyWithoutKeysAndApplyRecommendedPreservesCredentials() {
        val file = File(tempDir, AiGatewayRoutingStore.FILE_NAME)
        val gateway = ByokGateway(vault = vault, legacyRevocationStore = revocationStore)
        gateway.saveProvider(
            gateway.getProvider("siliconflow")!!,
            rawApiKeyUpdate = "sk-secret-do-not-leak-123456",
        )
        val credBefore = gateway.getProvider("siliconflow")!!.credRef
        assertNotNull(credBefore)

        val store = AiGatewayRoutingStore(file)
        store.applyRecommendedRouting(gateway)

        // Credentials remain untouched
        assertEquals(credBefore, gateway.getProvider("siliconflow")!!.credRef)
        assertEquals("sk-secret-do-not-leak-123456", vault.getSecret(credBefore!!))

        // Verify persisted JSON contains NO secrets and round-trips cleanly
        val rawJson = file.readText(Charsets.UTF_8)
        assertFalse(rawJson.contains("sk-secret-do-not-leak"))
        val reloaded = AiGatewayRoutingStore(file)
        assertEquals("FunAudioLLM/SenseVoiceSmall", reloaded.getPrimaryModelOverride(AiScene.ONLINE_ASR))
        assertEquals("DeepSeek-V4.1-Flash", reloaded.getPrimaryModelOverride(AiScene.VOICE_POST_PROCESS))
        assertEquals("MiniMax-M4-Highspeed", reloaded.getPrimaryModelOverride(AiScene.THINK_REWRITE_ASK))
        assertEquals(SceneModelTarget("minimax", "asr-1.0"), reloaded.getFallback(AiScene.ONLINE_ASR))
        assertEquals(SceneModelTarget("minimax", "DeepSeek-Flash"), reloaded.getFallback(AiScene.VOICE_POST_PROCESS))
        assertEquals(SceneModelTarget("antdigital", "DeepSeek-V4.1-Flash"), reloaded.getFallback(AiScene.THINK_REWRITE_ASK))
        assertEquals("low", reloaded.askAiEffort())

        // Catalog safety check
        assertEquals(ThinkingPolicy.ADAPTIVE_ONLY, AiGatewayCatalog.inferThinkingPolicy("minimax", "MiniMax-M4-Highspeed"))
        assertEquals(ThinkingPolicy.CAN_DISABLE, AiGatewayCatalog.inferThinkingPolicy("antdigital", "DeepSeek-V4.1-Flash"))
        assertNull(AiGatewayCatalog.modelsPathFor("minimax"))
    }

    @Test
    fun asrRouter_cloud429FallsBackToExplicitOfflineSenseVoiceWhenReady() {
        val gateway = ByokGateway(vault = vault, legacyRevocationStore = revocationStore)
        saveAndAuthorize(
            gateway = gateway,
            id = "siliconflow",
            name = "SiliconFlow",
            baseUrl = server.url("/sf/v1").toString().trimEnd('/'),
            apiKey = "sk-sf-123456",
            chatModel = "Qwen/Qwen3-8B",
            asrModel = "FunAudioLLM/SenseVoiceSmall",
        )
        gateway.bindScene(AiScene.ONLINE_ASR, RouteBinding.Provider("siliconflow"))

        val fallbackScopes = mutableListOf<AsrScopeTag>()
        val fallbackProviderIds = mutableListOf<String?>()
        val offlineReady = java.util.concurrent.atomic.AtomicBoolean(true)
        var capturedListener: AsrStreamListener? = null
        val transport = object : AsrSessionTransport {
            override fun openOfflineSession(
                voiceTxnId: Long,
                captureId: Long,
                readPipeFd: ParcelFileDescriptor?,
                hotwords: List<String>,
                listener: AsrStreamListener,
            ) {}
            override fun openCloudSession(
                providerId: String,
                voiceTxnId: Long,
                captureId: Long,
                readPipeFd: ParcelFileDescriptor?,
                hotwords: List<String>,
                listener: AsrStreamListener,
            ) {
                capturedListener = listener
            }
            override fun openSystemSession(
                voiceTxnId: Long,
                captureId: Long,
                hotwords: List<String>,
                listener: AsrStreamListener,
            ) {}
            override fun reportDroppedFrames(scope: AsrScopeTag, voiceTxnId: Long, captureId: Long, droppedFramesTotal: Long) {}
            override fun finishAudio(scope: AsrScopeTag, voiceTxnId: Long, captureId: Long, deadlineMs: Long) {
                capturedListener?.onIncompleteOrFailed(voiceTxnId, captureId, null, "HTTP_429")
            }
            override fun cancelSession(scope: AsrScopeTag, voiceTxnId: Long, captureId: Long) {}
            override fun submitPostReleaseBatchFallback(
                targetScope: AsrScopeTag,
                targetProviderId: String?,
                voiceTxnId: Long,
                captureId: Long,
                bufferedPcm: ByteArray,
                hotwords: List<String>,
                listener: AsrStreamListener,
            ): Boolean {
                fallbackScopes.add(targetScope)
                fallbackProviderIds.add(targetProviderId)
                listener.onFinal(voiceTxnId, captureId, "离线兜底成功", 123L)
                return true
            }
        }

        val router = AsrRouter(
            gateway = gateway,
            aiTextClient = AiTextClient(gateway),
            transport = transport,
            prefsProvider = { TypeNeoPrefs(autoFallbackOn = false) },
            offlinePackReadyProvider = { offlineReady.get() },
            explicitFallbackTargetProvider = { AsrScopeTag.OFFLINE_SENSEVOICE to null },
            pipeFactory = { null },
            bufferedPcmProvider = { _, _ -> ByteArray(320) { 1 } },
        )

        val latch1 = CountDownLatch(1)
        val res1 = AtomicReference("")
        router.startSession(
            sessionId = 1L,
            voiceTxnId = 200L,
            captureId = 1L,
            hotwordProvider = { scope -> if (scope == AsrScopeTag.OFFLINE_SENSEVOICE) listOf("本地词") else emptyList() },
            listener = object : AsrStreamListener {
                override fun onPartial(voiceTxnId: Long, captureId: Long, text: String) {}
                override fun onFinal(voiceTxnId: Long, captureId: Long, finalText: String, readyMonotonicMs: Long) {
                    res1.set(finalText)
                    latch1.countDown()
                }
                override fun onIncompleteOrFailed(voiceTxnId: Long, captureId: Long, lastPartial: String?, reason: String) {
                    latch1.countDown()
                }
            },
        )
        router.finishAudio(200L, 1L, 3_000L)
        assertTrue(latch1.await(3, TimeUnit.SECONDS))
        assertEquals("离线兜底成功", res1.get())
        assertEquals(listOf(AsrScopeTag.OFFLINE_SENSEVOICE), fallbackScopes)
        assertEquals(listOf<String?>(null), fallbackProviderIds)

        // When offline pack is NOT ready and autoFallbackOn = false, must NOT attempt offline fallback.
        fallbackScopes.clear()
        offlineReady.set(false)
        val latch2 = CountDownLatch(1)
        val fail2 = AtomicReference("")
        router.startSession(
            sessionId = 1L,
            voiceTxnId = 201L,
            captureId = 2L,
            hotwordProvider = { emptyList() },
            listener = object : AsrStreamListener {
                override fun onPartial(voiceTxnId: Long, captureId: Long, text: String) {}
                override fun onFinal(voiceTxnId: Long, captureId: Long, finalText: String, readyMonotonicMs: Long) {
                    latch2.countDown()
                }
                override fun onIncompleteOrFailed(voiceTxnId: Long, captureId: Long, lastPartial: String?, reason: String) {
                    fail2.set(reason)
                    latch2.countDown()
                }
            },
        )
        router.finishAudio(201L, 2L, 3_000L)
        assertTrue(latch2.await(3, TimeUnit.SECONDS))
        assertTrue(fallbackScopes.isEmpty())
        assertEquals("HTTP_429", fail2.get())
        router.shutdown()
    }

    @Test
    fun asrRouter_http413NeverTriggersExplicitOfflineFallbackAndRejectedFallbackRestoresScope() {
        val gateway = ByokGateway(vault = vault, legacyRevocationStore = revocationStore)
        saveAndAuthorize(
            gateway = gateway,
            id = "siliconflow",
            name = "SiliconFlow",
            baseUrl = server.url("/sf/v1").toString().trimEnd('/'),
            apiKey = "sk-sf-123456",
            chatModel = "Qwen/Qwen3-8B",
            asrModel = "FunAudioLLM/SenseVoiceSmall",
        )
        gateway.bindScene(AiScene.ONLINE_ASR, RouteBinding.Provider("siliconflow"))

        val fallbackCalls = mutableListOf<AsrScopeTag>()
        val cancelledScopes = mutableListOf<AsrScopeTag>()
        var failReason = "HTTP_413"
        var rejectFallback = false
        var capturedListener: AsrStreamListener? = null
        val transport = object : AsrSessionTransport {
            override fun openOfflineSession(
                voiceTxnId: Long,
                captureId: Long,
                readPipeFd: ParcelFileDescriptor?,
                hotwords: List<String>,
                listener: AsrStreamListener,
            ) {}
            override fun openCloudSession(
                providerId: String,
                voiceTxnId: Long,
                captureId: Long,
                readPipeFd: ParcelFileDescriptor?,
                hotwords: List<String>,
                listener: AsrStreamListener,
            ) {
                capturedListener = listener
            }
            override fun openSystemSession(
                voiceTxnId: Long,
                captureId: Long,
                hotwords: List<String>,
                listener: AsrStreamListener,
            ) {}
            override fun reportDroppedFrames(scope: AsrScopeTag, voiceTxnId: Long, captureId: Long, droppedFramesTotal: Long) {}
            override fun finishAudio(scope: AsrScopeTag, voiceTxnId: Long, captureId: Long, deadlineMs: Long) {
                capturedListener?.onIncompleteOrFailed(voiceTxnId, captureId, null, failReason)
            }
            override fun cancelSession(scope: AsrScopeTag, voiceTxnId: Long, captureId: Long) {
                cancelledScopes.add(scope)
            }
            override fun submitPostReleaseBatchFallback(
                targetScope: AsrScopeTag,
                targetProviderId: String?,
                voiceTxnId: Long,
                captureId: Long,
                bufferedPcm: ByteArray,
                hotwords: List<String>,
                listener: AsrStreamListener,
            ): Boolean {
                fallbackCalls.add(targetScope)
                return !rejectFallback
            }
        }

        val explicitTarget = AtomicReference<Pair<AsrScopeTag, String?>?>(AsrScopeTag.OFFLINE_SENSEVOICE to null)
        val router = AsrRouter(
            gateway = gateway,
            aiTextClient = AiTextClient(gateway),
            transport = transport,
            prefsProvider = { TypeNeoPrefs(autoFallbackOn = false) },
            offlinePackReadyProvider = { true },
            explicitFallbackTargetProvider = { explicitTarget.get() },
            pipeFactory = { null },
            bufferedPcmProvider = { _, _ -> ByteArray(320) { 1 } },
        )

        // 1. HTTP 413 must NEVER fall back to explicit offline SenseVoice.
        val latch1 = CountDownLatch(1)
        val resReason1 = AtomicReference("")
        router.startSession(
            sessionId = 1L,
            voiceTxnId = 300L,
            captureId = 1L,
            hotwordProvider = { emptyList() },
            listener = object : AsrStreamListener {
                override fun onPartial(voiceTxnId: Long, captureId: Long, text: String) {}
                override fun onFinal(voiceTxnId: Long, captureId: Long, finalText: String, readyMonotonicMs: Long) {
                    latch1.countDown()
                }
                override fun onIncompleteOrFailed(voiceTxnId: Long, captureId: Long, lastPartial: String?, reason: String) {
                    resReason1.set(reason)
                    latch1.countDown()
                }
            },
        )
        router.finishAudio(300L, 1L, 3_000L)
        assertTrue(latch1.await(3, TimeUnit.SECONDS))
        assertTrue(fallbackCalls.isEmpty())
        assertEquals("HTTP_413", resReason1.get())

        // 2. Blank cloud explicit fallback ID with autoFallbackOn = false must NOT fall through to offline.
        failReason = "HTTP_429"
        explicitTarget.set(AsrScopeTag.CLOUD_ASR to "  ")
        val latch2 = CountDownLatch(1)
        val resReason2 = AtomicReference("")
        router.startSession(
            sessionId = 1L,
            voiceTxnId = 301L,
            captureId = 2L,
            hotwordProvider = { emptyList() },
            listener = object : AsrStreamListener {
                override fun onPartial(voiceTxnId: Long, captureId: Long, text: String) {}
                override fun onFinal(voiceTxnId: Long, captureId: Long, finalText: String, readyMonotonicMs: Long) {
                    latch2.countDown()
                }
                override fun onIncompleteOrFailed(voiceTxnId: Long, captureId: Long, lastPartial: String?, reason: String) {
                    resReason2.set(reason)
                    latch2.countDown()
                }
            },
        )
        router.finishAudio(301L, 2L, 3_000L)
        assertTrue(latch2.await(3, TimeUnit.SECONDS))
        assertTrue(fallbackCalls.isEmpty())
        assertEquals("HTTP_429", resReason2.get())

        // 3. When submitPostReleaseBatchFallback returns false, original HTTP_429 is propagated
        // and session.currentScope is restored to CLOUD_ASR before termination.
        explicitTarget.set(AsrScopeTag.OFFLINE_SENSEVOICE to null)
        rejectFallback = true
        val latch3 = CountDownLatch(1)
        val reason3 = AtomicReference("")
        var capturedListener3: AsrStreamListener? = null
        val transport3 = object : AsrSessionTransport by transport {
            override fun openCloudSession(
                providerId: String,
                voiceTxnId: Long,
                captureId: Long,
                readPipeFd: ParcelFileDescriptor?,
                hotwords: List<String>,
                listener: AsrStreamListener,
            ) {
                capturedListener3 = listener
            }
            override fun finishAudio(scope: AsrScopeTag, voiceTxnId: Long, captureId: Long, deadlineMs: Long) {
                capturedListener3?.onIncompleteOrFailed(voiceTxnId, captureId, null, "HTTP_429")
            }
        }
        val router3 = AsrRouter(
            gateway = gateway,
            aiTextClient = AiTextClient(gateway),
            transport = transport3,
            prefsProvider = { TypeNeoPrefs(autoFallbackOn = false) },
            offlinePackReadyProvider = { true },
            explicitFallbackTargetProvider = { AsrScopeTag.OFFLINE_SENSEVOICE to null },
            pipeFactory = { null },
            bufferedPcmProvider = { _, _ -> ByteArray(320) { 1 } },
        )
        router3.startSession(
            sessionId = 1L,
            voiceTxnId = 302L,
            captureId = 3L,
            hotwordProvider = { emptyList() },
            listener = object : AsrStreamListener {
                override fun onPartial(voiceTxnId: Long, captureId: Long, text: String) {}
                override fun onFinal(voiceTxnId: Long, captureId: Long, finalText: String, readyMonotonicMs: Long) {
                    latch3.countDown()
                }
                override fun onIncompleteOrFailed(voiceTxnId: Long, captureId: Long, lastPartial: String?, reason: String) {
                    reason3.set(reason)
                    latch3.countDown()
                }
            },
        )
        router3.finishAudio(302L, 3L, 3_000L)
        assertTrue(latch3.await(3, TimeUnit.SECONDS))
        assertEquals(listOf(AsrScopeTag.OFFLINE_SENSEVOICE), fallbackCalls)
        assertEquals("HTTP_429", reason3.get())

        // Directly verify session.currentScope is restored when tryPostReleaseBatchFallback rejects.
        val sessionsField = AsrRouter::class.java.getDeclaredField("sessions").apply { isAccessible = true }
        val tryFallback = AsrRouter::class.java.declaredMethods.first { it.name == "tryPostReleaseBatchFallback" }
            .apply { isAccessible = true }
        var observedScopeAfterReject: AsrScopeTag? = null
        val transport4 = object : AsrSessionTransport by transport {
            override fun openCloudSession(
                providerId: String,
                voiceTxnId: Long,
                captureId: Long,
                readPipeFd: ParcelFileDescriptor?,
                hotwords: List<String>,
                listener: AsrStreamListener,
            ) {}
            override fun finishAudio(scope: AsrScopeTag, voiceTxnId: Long, captureId: Long, deadlineMs: Long) = Unit
            override fun reportDroppedFrames(scope: AsrScopeTag, voiceTxnId: Long, captureId: Long, droppedFramesTotal: Long) {
                observedScopeAfterReject = scope
            }
            override fun submitPostReleaseBatchFallback(
                targetScope: AsrScopeTag,
                targetProviderId: String?,
                voiceTxnId: Long,
                captureId: Long,
                bufferedPcm: ByteArray,
                hotwords: List<String>,
                listener: AsrStreamListener,
            ): Boolean = false
        }
        val router4 = AsrRouter(
            gateway = gateway,
            aiTextClient = AiTextClient(gateway),
            transport = transport4,
            prefsProvider = { TypeNeoPrefs(autoFallbackOn = false) },
            offlinePackReadyProvider = { true },
            explicitFallbackTargetProvider = { AsrScopeTag.OFFLINE_SENSEVOICE to null },
            pipeFactory = { null },
            bufferedPcmProvider = { _, _ -> ByteArray(320) { 1 } },
        )
        router4.startSession(
            sessionId = 1L,
            voiceTxnId = 303L,
            captureId = 4L,
            hotwordProvider = { emptyList() },
            listener = object : AsrStreamListener {
                override fun onPartial(voiceTxnId: Long, captureId: Long, text: String) {}
                override fun onFinal(voiceTxnId: Long, captureId: Long, finalText: String, readyMonotonicMs: Long) {}
                override fun onIncompleteOrFailed(voiceTxnId: Long, captureId: Long, lastPartial: String?, reason: String) {}
            },
        )
        router4.finishAudio(303L, 4L, 3_000L)
        @Suppress("UNCHECKED_CAST")
        val activeSession = (sessionsField.get(router4) as Map<String, Any>)["303:4"]!!
        assertFalse(tryFallback.invoke(router4, activeSession, "HTTP_429") as Boolean)
        router4.reportDroppedFrames(303L, 4L, 1L)
        assertEquals(AsrScopeTag.CLOUD_ASR, observedScopeAfterReject)
        router4.shutdown()
        router3.shutdown()
        router.shutdown()
    }

    @Test
    fun voicePostProcessAutoRecoversStaleOverrideFallsBackToAskSceneAndRejectsBlankOutput() {
        val baseUrl = server.url("/v1").toString().trimEnd('/')
        val gateway = ByokGateway(vault = vault, legacyRevocationStore = revocationStore)
        val routingStore = AiGatewayRoutingStore()
        saveAndAuthorize(
            gateway = gateway,
            id = "antdigital",
            name = "AntDigital",
            baseUrl = baseUrl,
            apiKey = "sk-ant-test",
            chatModel = "deepseek-v4.1-flash-1214",
        )
        saveAndAuthorize(
            gateway = gateway,
            id = "minimax",
            name = "MiniMax",
            baseUrl = baseUrl,
            apiKey = "sk-mm-test",
            chatModel = "MiniMax-M4-Highspeed",
        )

        gateway.bindScene(AiScene.VOICE_POST_PROCESS, RouteBinding.Provider("antdigital"))
        routingStore.setPrimaryModelOverride(AiScene.VOICE_POST_PROCESS, "DeepSeek-V4.1-Flash-Stale")
        gateway.bindScene(AiScene.THINK_REWRITE_ASK, RouteBinding.Provider("minimax"))

        val client = AiTextClient(gateway = gateway, routingStore = routingStore)

        // Attempt 1: stale override returns 404
        server.enqueue(MockResponse().setResponseCode(404).setBody("""{"error":"model not found"}"""))
        // Attempt 2: provider.chatModelId returns blank SSE completion -> must retry fallback!
        server.enqueue(
            MockResponse()
                .setResponseCode(200)
                .setHeader("Content-Type", "text/event-stream")
                .setBody("data: {\"choices\":[{\"delta\":{\"content\":\"   \"}}]}\n\ndata: [DONE]\n\n"),
        )
        // Attempt 3: THINK_REWRITE_ASK fallback returns valid polished text
        server.enqueue(
            MockResponse()
                .setResponseCode(200)
                .setHeader("Content-Type", "text/event-stream")
                .setBody("data: {\"choices\":[{\"delta\":{\"content\":\"润色成功\"}}]}\n\ndata: [DONE]\n\n"),
        )

        val latch = CountDownLatch(1)
        val resultRef = AtomicReference<String?>(null)
        val errRef = AtomicReference<String?>(null)
        val deltas = java.util.Collections.synchronizedList(mutableListOf<String>())
        client.streamForScene(
            scene = AiScene.VOICE_POST_PROCESS,
            txnId = 9001L,
            systemPrompt = "润色",
            userText = "嗯那个测试一下",
            historyPairs = emptyList(),
            onDelta = { _, chunk -> deltas.add(chunk) },
            onComplete = { _, full ->
                resultRef.set(full)
                latch.countDown()
            },
            onError = { _, kind, msg ->
                errRef.set("$kind: $msg")
                latch.countDown()
            },
        )
        assertTrue(latch.await(5, TimeUnit.SECONDS))
        assertNull("Unexpected error: ${errRef.get()}", errRef.get())
        assertEquals("润色成功", resultRef.get())
        assertEquals("Blank attempt must not emit spurious whitespace deltas", listOf("润色成功"), deltas.toList())

        val req1 = JSONObject(server.takeRequest(2, TimeUnit.SECONDS)!!.body.readUtf8())
        val req2 = JSONObject(server.takeRequest(2, TimeUnit.SECONDS)!!.body.readUtf8())
        val req3 = JSONObject(server.takeRequest(2, TimeUnit.SECONDS)!!.body.readUtf8())
        assertEquals("DeepSeek-V4.1-Flash-Stale", req1.getString("model"))
        assertEquals(512, req1.getInt("max_tokens"))
        assertEquals("deepseek-v4.1-flash-1214", req2.getString("model"))
        assertEquals("MiniMax-M4-Highspeed", req3.getString("model"))
    }

    @Test
    fun voicePostProcessNeverBypassesEndpointReauthRequired() {
        val baseUrl = server.url("/v1").toString().trimEnd('/')
        val modifiedUrl = server.url("/v2").toString().trimEnd('/')
        val gateway = ByokGateway(vault = vault, legacyRevocationStore = revocationStore)
        saveAndAuthorize(
            gateway = gateway,
            id = "primary_reauth",
            name = "Primary",
            baseUrl = baseUrl,
            apiKey = "sk-primary",
            chatModel = "model-a",
        )
        saveAndAuthorize(
            gateway = gateway,
            id = "ask_ok",
            name = "AskFallback",
            baseUrl = baseUrl,
            apiKey = "sk-ask",
            chatModel = "model-b",
        )
        gateway.bindScene(AiScene.VOICE_POST_PROCESS, RouteBinding.Provider("primary_reauth"))
        gateway.bindScene(AiScene.THINK_REWRITE_ASK, RouteBinding.Provider("ask_ok"))

        // Tamper baseUrl without re-authorizing -> must fail with ENDPOINT_REAUTH_REQUIRED
        gateway.saveProvider(
            ProviderConfig(
                id = "primary_reauth",
                name = "Primary",
                isBuiltinPreset = false,
                baseUrl = modifiedUrl,
                authorizedBaseUrl = baseUrl,
                credRef = null,
                chatModelId = "model-a",
                asrModelId = null,
                presetModels = emptyList(),
            ),
            rawApiKeyUpdate = null,
        )

        val client = AiTextClient(gateway = gateway)
        val latch = CountDownLatch(1)
        val errKindRef = AtomicReference<com.typeneo.contracts.ProbeErrorKind?>(null)
        client.streamForScene(
            scene = AiScene.VOICE_POST_PROCESS,
            txnId = 9002L,
            systemPrompt = "润色",
            userText = "测试",
            historyPairs = emptyList(),
            onDelta = { _, _ -> },
            onComplete = { _, _ -> latch.countDown() },
            onError = { _, kind, _ ->
                errKindRef.set(kind)
                latch.countDown()
            },
        )
        assertTrue(latch.await(5, TimeUnit.SECONDS))
        assertEquals(com.typeneo.contracts.ProbeErrorKind.ENDPOINT_REAUTH_REQUIRED, errKindRef.get())

        val router = AsrRouter(
            gateway = gateway,
            transport = NoopAsrSessionTransport,
            aiTextClient = client,
        )
        try {
            val routerLatch = CountDownLatch(1)
            val failReason = AtomicReference<String?>(null)
            router.runVoicePostProcess(
                sessionId = 1L,
                voiceTxnId = 9003L,
                action = com.typeneo.contracts.VoicePostAction.POLISH,
                targetLangCode = null,
                finalAsrText = "测试",
                timeoutMs = 3_000L,
                onSuccess = { _, _, _ -> routerLatch.countDown() },
                onTimeoutOrFail = { _, reason ->
                    failReason.set(reason)
                    routerLatch.countDown()
                },
            )
            assertTrue(routerLatch.await(5, TimeUnit.SECONDS))
            assertTrue(
                "Expected ENDPOINT_REAUTH_REQUIRED, got: ${failReason.get()}",
                failReason.get()?.startsWith("ENDPOINT_REAUTH_REQUIRED") == true,
            )
        } finally {
            router.shutdown()
        }
    }

    @Test
    fun asrRouterFallsBackToAskRouteWhenVoicePostProcessUnconfiguredAndRejectsBlank() {
        val baseUrl = server.url("/v1").toString().trimEnd('/')
        val gateway = ByokGateway(vault = vault, legacyRevocationStore = revocationStore)
        saveAndAuthorize(
            gateway = gateway,
            id = "ask_only",
            name = "AskOnly",
            baseUrl = baseUrl,
            apiKey = "sk-ask",
            chatModel = "model-ask",
        )
        gateway.bindScene(AiScene.VOICE_POST_PROCESS, RouteBinding.Unconfigured)
        gateway.bindScene(AiScene.THINK_REWRITE_ASK, RouteBinding.Provider("ask_only"))

        val client = AiTextClient(gateway = gateway)
        val router = AsrRouter(
            gateway = gateway,
            transport = NoopAsrSessionTransport,
            aiTextClient = client,
        )
        try {
            server.enqueue(
                MockResponse()
                    .setResponseCode(200)
                    .setHeader("Content-Type", "text/event-stream")
                    .setBody("data: {\"choices\":[{\"delta\":{\"content\":\"   \"}}]}\n\ndata: [DONE]\n\n"),
            )
            val latch = CountDownLatch(1)
            val failReason = AtomicReference<String?>(null)
            router.runVoicePostProcess(
                sessionId = 1L,
                voiceTxnId = 9004L,
                action = com.typeneo.contracts.VoicePostAction.TRANSLATE_LEFT,
                targetLangCode = "JA",
                finalAsrText = "你好",
                timeoutMs = 3_000L,
                onSuccess = { _, _, _ -> latch.countDown() },
                onTimeoutOrFail = { _, reason ->
                    failReason.set(reason)
                    latch.countDown()
                },
            )
            assertTrue(latch.await(5, TimeUnit.SECONDS))
            assertEquals("POST_PROCESS_EMPTY_OUTPUT", failReason.get())
            val req = JSONObject(server.takeRequest(2, TimeUnit.SECONDS)!!.body.readUtf8())
            val sys = req.getJSONArray("messages").getJSONObject(0).getString("content")
            assertTrue("Expected readable Japanese label in system prompt, got: $sys", sys.contains("日语"))
        } finally {
            router.shutdown()
        }
    }
}
