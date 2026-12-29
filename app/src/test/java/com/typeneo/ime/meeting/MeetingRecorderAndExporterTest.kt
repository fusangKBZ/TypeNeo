package com.typeneo.ime.meeting

import com.typeneo.ai.ByokGateway
import com.typeneo.ai.InMemoryCredentialVault
import com.typeneo.ai.gateway.AiGatewayRoutingStore
import com.typeneo.contracts.AiScene
import com.typeneo.contracts.RouteBinding
import com.typeneo.di.InMemoryPrefStore
import com.typeneo.worker.ModelPackKind
import com.typeneo.worker.ModelPackRegistry
import com.typeneo.worker.ModelPackSpec
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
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

    @Test
    fun speakerClustererKeepsConsistentLabelAcrossInterleavedTurns() {
        val clusterer = MeetingSpeakerClusterer(sampleRateHz = 16_000)
        // Speaker A: 120 Hz fundamental with warm low harmonics
        val turnA1 = synthHarmonicPcm16(
            fundamentalHz = 120.0,
            harmonics = listOf(1.0 to 1.0, 2.0 to 0.55, 3.0 to 0.25),
            amplitude = 9_000.0,
            durationMs = 500,
        )
        // Speaker B: 240 Hz fundamental with brighter upper harmonics
        val turnB1 = synthHarmonicPcm16(
            fundamentalHz = 240.0,
            harmonics = listOf(1.0 to 0.7, 2.0 to 0.5, 4.0 to 0.45, 7.0 to 0.35),
            amplitude = 10_000.0,
            durationMs = 500,
        )
        // Speaker A returning: slightly higher pitch (123 Hz) and notably louder (loudness invariance)
        val turnA2 = synthHarmonicPcm16(
            fundamentalHz = 123.0,
            harmonics = listOf(1.0 to 1.0, 2.0 to 0.55, 3.0 to 0.25),
            amplitude = 20_000.0,
            durationMs = 500,
        )

        val spk1 = clusterer.assignSpeaker(turnA1)
        val spk2 = clusterer.assignSpeaker(turnB1)
        val spk3 = clusterer.assignSpeaker(turnA2)

        assertEquals("发言人 A", spk1)
        assertEquals("发言人 B", spk2)
        assertEquals("Returning speaker A must map consistently back to 发言人 A", spk1, spk3)
    }

    @Test
    fun orderedChunkCommitterEmitsInChronologicalOrderAndAdvancesPastFailedChunks() {
        val committer = OrderedChunkCommitter<Int>()
        val s0 = committer.allocateSeq()
        val s1 = committer.allocateSeq()
        val s2 = committer.allocateSeq()
        val s3 = committer.allocateSeq()
        assertEquals(0L, s0)
        assertEquals(1L, s1)
        assertEquals(2L, s2)
        assertEquals(3L, s3)

        // Complete seq 1 before seq 0 -> must buffer
        assertTrue(committer.complete(s1, 1).isEmpty())
        // Complete seq 0 -> must emit [0, 1] in strict chronological order
        assertEquals(listOf(0, 1), committer.complete(s0, 0))
        // Fail seq 2 with null -> must advance without emitting anything
        assertTrue(committer.complete(s2, null).isEmpty())
        // Complete seq 3 -> must emit [3] without wedging
        assertEquals(listOf(3), committer.complete(s3, 3))

        // Reset clears internal counters cleanly
        committer.reset()
        assertEquals(0L, committer.allocateSeq())
    }

    @Test
    fun pcmSliceHandlesBoundsAndEvenAlignment() {
        val sampleRate = 16_000
        // 1000ms = 32,000 bytes
        val pcm = ByteArray(sampleRate * 2) { idx -> (idx and 0x7F).toByte() }

        // Normal slice: 100ms..300ms = 200ms = 6,400 bytes
        val normal = MeetingSpeakerClusterer.slicePcm(pcm, 100L, 300L, sampleRate)
        assertEquals(6_400, normal.size)
        assertEquals(0, normal.size % 2)
        assertEquals(pcm[3_200], normal[0])

        // Clamped out-of-bounds: -50ms..2000ms -> full buffer
        val clamped = MeetingSpeakerClusterer.slicePcm(pcm, -50L, 2_000L, sampleRate)
        assertEquals(pcm.size, clamped.size)

        // Odd-aligned input buffer & inverted bounds
        val oddPcm = ByteArray(101)
        assertEquals(0, MeetingSpeakerClusterer.slicePcm(oddPcm, 10L, 10L, sampleRate).size)
        assertEquals(0, MeetingSpeakerClusterer.slicePcm(oddPcm, 20L, 10L, sampleRate).size)
        assertEquals(0, MeetingSpeakerClusterer.slicePcm(ByteArray(0), 0L, 500L, sampleRate).size)
        val alignedOdd = MeetingSpeakerClusterer.slicePcm(oddPcm, 0L, 100L, sampleRate)
        assertEquals(100, alignedOdd.size)
        assertEquals(0, alignedOdd.size % 2)
    }

    @Test
    fun engineSelectionClearsStaleModelOverrideAndRejectsUnavailableOfflinePack() {
        val tempDir = Files.createTempDirectory("typeneo_meeting_engine").toFile()
        try {
            val prefs = InMemoryPrefStore()
            prefs.update { it.copy(workerEnabled = false) }
            val vault = InMemoryCredentialVault()
            val gateway = ByokGateway(
                vault = vault,
                prefsProvider = { prefs.prefs.value },
                offlinePackReadyProvider = { false },
            )
            gateway.saveProvider(requireNotNull(gateway.getProvider("siliconflow")), "sk-test-sf")
            gateway.saveProvider(requireNotNull(gateway.getProvider("doubao_asr")), "app:secret")
            val routingStore = AiGatewayRoutingStore(File(tempDir, AiGatewayRoutingStore.FILE_NAME))
            val registry = ModelPackRegistry(File(tempDir, "models"))

            // Bind initial provider with a stale custom model override
            gateway.bindScene(AiScene.ONLINE_ASR, RouteBinding.Provider("siliconflow"))
            routingStore.setPrimaryModelOverride(AiScene.ONLINE_ASR, "custom-stale-asr")

            // 1. Listing engines marks offline SenseVoice unavailable when not downloaded
            val initialOptions = MeetingRecorderController.buildEngineOptions(gateway, registry, routingStore)
            val offlineOptBefore = initialOptions.first { it.binding == RouteBinding.OfflineOnly }
            assertFalse("Offline SenseVoice must be unavailable before download", offlineOptBefore.isAvailable)
            assertTrue(initialOptions.first { it.binding == RouteBinding.Provider("siliconflow") }.isAvailable)
            assertTrue(initialOptions.first { it.binding == RouteBinding.SystemNativeAsr }.isAvailable)

            // 2. Selecting unavailable offline pack must FAIL and keep existing binding & override intact
            val rejectRes = MeetingRecorderController.applyEngineSelection(
                binding = RouteBinding.OfflineOnly,
                byokGateway = gateway,
                prefStore = prefs,
                modelPackRegistry = registry,
                aiGatewayRoutingStore = routingStore,
            )
            assertTrue(rejectRes.isFailure)
            assertEquals(RouteBinding.Provider("siliconflow"), gateway.getBinding(AiScene.ONLINE_ASR))
            assertEquals("custom-stale-asr", routingStore.getPrimaryModelOverride(AiScene.ONLINE_ASR))

            // 3. Selecting the SAME provider must NOT clear override
            val sameRes = MeetingRecorderController.applyEngineSelection(
                binding = RouteBinding.Provider("siliconflow"),
                byokGateway = gateway,
                prefStore = prefs,
                modelPackRegistry = registry,
                aiGatewayRoutingStore = routingStore,
            )
            assertTrue(sameRes.isSuccess)
            assertEquals("custom-stale-asr", routingStore.getPrimaryModelOverride(AiScene.ONLINE_ASR))

            // 4. Selecting a DIFFERENT cloud provider clears stale override
            val switchCloudRes = MeetingRecorderController.applyEngineSelection(
                binding = RouteBinding.Provider("doubao_asr"),
                byokGateway = gateway,
                prefStore = prefs,
                modelPackRegistry = registry,
                aiGatewayRoutingStore = routingStore,
            )
            assertTrue(switchCloudRes.isSuccess)
            assertEquals(RouteBinding.Provider("doubao_asr"), gateway.getBinding(AiScene.ONLINE_ASR))
            assertNull(routingStore.getPrimaryModelOverride(AiScene.ONLINE_ASR))

            // 5. Mark offline SenseVoice pack ready -> becomes available and auto-enables workerEnabled
            val modelsDir = File(tempDir, "models").apply { mkdirs() }
            val modelFile = File(modelsDir, "sensevoice.onnx").apply { writeBytes(byteArrayOf(1, 2, 3, 4)) }
            registry.markPackReady(
                spec = ModelPackSpec(
                    packId = "offline_asr_sv",
                    kind = ModelPackKind.OFFLINE_ASR,
                    version = "1",
                    downloadUrl = "https://example.invalid/sv.onnx",
                    fileName = "sensevoice.onnx",
                    expectedSha256Hex = "0".repeat(64),
                ),
                targetFile = modelFile,
                sha256Hex = "0".repeat(64),
                sizeBytes = modelFile.length(),
            )
            val afterOptions = MeetingRecorderController.buildEngineOptions(gateway, registry, routingStore)
            assertTrue(afterOptions.first { it.binding == RouteBinding.OfflineOnly }.isAvailable)

            val offlineSelectRes = MeetingRecorderController.applyEngineSelection(
                binding = RouteBinding.OfflineOnly,
                byokGateway = gateway,
                prefStore = prefs,
                modelPackRegistry = registry,
                aiGatewayRoutingStore = routingStore,
            )
            assertTrue(offlineSelectRes.isSuccess)
            assertEquals(RouteBinding.OfflineOnly, gateway.getBinding(AiScene.ONLINE_ASR))
            assertTrue("Selecting offline SenseVoice must auto-enable workerEnabled", prefs.prefs.value.workerEnabled)
        } finally {
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun resolveCaptureModeHandlesPresetOnlyProviderAndRejectsUnreadyOfflineWithoutSilentFallback() {
        val tempDir = Files.createTempDirectory("typeneo_meeting_mode").toFile()
        try {
            val prefs = InMemoryPrefStore()
            prefs.update { it.copy(workerEnabled = false) }
            val vault = InMemoryCredentialVault()
            val gateway = ByokGateway(
                vault = vault,
                prefsProvider = { prefs.prefs.value },
                offlinePackReadyProvider = { false },
            )
            val routingStore = AiGatewayRoutingStore(File(tempDir, AiGatewayRoutingStore.FILE_NAME))
            val registry = ModelPackRegistry(File(tempDir, "models"))

            // 1. Unconfigured maps to SystemNativeAsr binding and SystemAsr mode
            assertEquals(RouteBinding.SystemNativeAsr, MeetingRecorderController.effectiveEngineBinding(gateway))
            assertEquals(
                MeetingCaptureMode.SystemAsr,
                MeetingRecorderController.resolveCaptureModeForState(gateway, prefs, registry, routingStore),
            )

            // 2. OfflineOnly without downloaded model returns Unavailable (never silently falls back to SystemAsr)
            gateway.bindScene(AiScene.ONLINE_ASR, RouteBinding.OfflineOnly)
            val offlineMode = MeetingRecorderController.resolveCaptureModeForState(gateway, prefs, registry, routingStore)
            assertTrue("Expected Unavailable when offline pack missing, got $offlineMode", offlineMode is MeetingCaptureMode.Unavailable)

            // 3. Preset-only cloud provider (blank asrModelId, no override, catalog preset exists)
            val baseProvider = requireNotNull(gateway.getProvider("siliconflow"))
            val presetOnlyProvider = baseProvider.copy(asrModelId = null)
            gateway.saveProvider(presetOnlyProvider, "sk-test-preset-only")
            gateway.bindScene(AiScene.ONLINE_ASR, RouteBinding.Provider("siliconflow"))

            val options = MeetingRecorderController.buildEngineOptions(gateway, registry, routingStore)
            assertTrue(options.first { it.binding == RouteBinding.Provider("siliconflow") }.isAvailable)
            assertTrue(
                MeetingRecorderController.applyEngineSelection(
                    binding = RouteBinding.Provider("siliconflow"),
                    byokGateway = gateway,
                    prefStore = prefs,
                    modelPackRegistry = registry,
                    aiGatewayRoutingStore = routingStore,
                ).isSuccess,
            )
            val cloudMode = MeetingRecorderController.resolveCaptureModeForState(gateway, prefs, registry, routingStore)
            assertTrue("Preset-only provider must resolve to CloudAsr, got $cloudMode", cloudMode is MeetingCaptureMode.CloudAsr)
            cloudMode as MeetingCaptureMode.CloudAsr
            assertEquals("siliconflow", cloudMode.providerId)
            assertFalse("Preset model ID override must be populated", cloudMode.modelIdOverride.isNullOrBlank())

            // 4. Duplicate display name provider still resolves exact RouteBinding
            val dupCustom = baseProvider.copy(
                id = "custom_dup_sf",
                name = baseProvider.name,
                asrModelId = "custom/asr-v1",
            )
            gateway.saveProvider(dupCustom, "sk-test-dup")
            gateway.bindScene(AiScene.ONLINE_ASR, RouteBinding.Provider("custom_dup_sf"))
            assertEquals(
                RouteBinding.Provider("custom_dup_sf"),
                MeetingRecorderController.effectiveEngineBinding(gateway),
            )
        } finally {
            tempDir.deleteRecursively()
        }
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

    private fun synthHarmonicPcm16(
        fundamentalHz: Double,
        harmonics: List<Pair<Double, Double>>,
        amplitude: Double,
        durationMs: Int,
        sampleRateHz: Int = 16_000,
    ): ByteArray {
        val samples = sampleRateHz * durationMs / 1000
        val weightSum = harmonics.sumOf { it.second }.coerceAtLeast(1e-6)
        val buf = ByteBuffer.allocate(samples * 2).order(ByteOrder.LITTLE_ENDIAN)
        for (i in 0 until samples) {
            var v = 0.0
            for ((mult, weight) in harmonics) {
                v += weight * sin(2.0 * PI * (fundamentalHz * mult) * i / sampleRateHz)
            }
            val s = ((v / weightSum) * amplitude).toInt().coerceIn(-32_767, 32_767).toShort()
            buf.putShort(s)
        }
        return buf.array()
    }

    @Test
    fun neuralEmbeddingSeparatesSamePitchVoicesAndMidSessionAttachAvoidsDuplicates() {
        var ready = false
        var releaseCount = 0
        var nextEmb: FloatArray? = null
        val fakeProvider = object : SpeakerEmbeddingProvider {
            override val isAvailable: Boolean get() = ready
            override fun extractEmbedding(pcm16Bytes: ByteArray, sampleRateHz: Int): FloatArray? = nextEmb
            override fun release() {
                releaseCount++
            }
        }

        val clusterer = MeetingSpeakerClusterer(
            sampleRateHz = 16_000,
            embeddingProvider = fakeProvider,
            neuralSimilarityThreshold = 0.55f,
        )

        // Identical pitch PCM so acoustic-only would merge them into one speaker
        val samePitch1 = synthSinePcm16(freqHz = 130.0, durationMs = 500)
        val samePitch2 = synthSinePcm16(freqHz = 130.0, durationMs = 500)
        val samePitch3 = synthSinePcm16(freqHz = 130.0, durationMs = 500)

        // 1) Acoustic fallback first (neural pack not yet downloaded)
        val firstAcoustic = clusterer.assignSpeakerWithGender(samePitch1)
        assertEquals("发言人 A", firstAcoustic.first)
        assertEquals(SpeakerGender.MALE, firstAcoustic.second)

        // 2) Mid-session pack download completes: attach embedding onto matching acoustic cluster A (no duplicate!)
        ready = true
        val embA = floatArrayOf(1f, 0f, 0f, 0f)
        val embB = floatArrayOf(0f, 1f, 0f, 0f)
        nextEmb = embA
        val attached = clusterer.assignSpeakerWithGender(samePitch2)
        assertEquals("发言人 A", attached.first)

        // 3) Same-pitch different voice separates cleanly via orthogonal embedding
        nextEmb = embB
        val spkB = clusterer.assignSpeakerWithGender(samePitch3)
        assertEquals("发言人 B", spkB.first)

        // 4) Returning Speaker A maps back to 发言人 A consistently
        nextEmb = floatArrayOf(0.95f, 0.05f, 0f, 0f)
        val returnA = clusterer.assignSpeakerWithGender(samePitch1)
        assertEquals("发言人 A", returnA.first)

        // 5) releaseResources delegates to embeddingProvider.release()
        clusterer.releaseResources()
        assertEquals(1, releaseCount)
    }

    @Test
    fun automaticGenderTaggingAppliesToDefaultRenamedAndMarkdownExport() {
        val clusterer = MeetingSpeakerClusterer(sampleRateHz = 16_000)
        val maleVoice = synthSinePcm16(freqHz = 120.0, durationMs = 400)
        val femaleVoice = synthSinePcm16(freqHz = 240.0, durationMs = 400)

        val (spkA, genderA) = clusterer.assignSpeakerWithGender(maleVoice)
        val (spkB, genderB) = clusterer.assignSpeakerWithGender(femaleVoice)
        assertEquals("发言人 A", spkA)
        assertEquals(SpeakerGender.MALE, genderA)
        assertEquals("发言人 B", spkB)
        assertEquals(SpeakerGender.FEMALE, genderB)

        val genders = clusterer.allSpeakerGenders()
        val state = MeetingState(
            speakerNames = mapOf(spkB to "李梅"),
            speakerGenders = genders,
            segments = listOf(
                MeetingSegment(1L, spkA, 0L, 1_000L, "你好"),
                MeetingSegment(2L, spkB, 1_200L, 2_200L, "大家好"),
            ),
        )
        assertEquals("发言人 A（男）", state.displayNameFor(spkA))
        assertEquals("李梅（女）", state.displayNameFor(spkB))
        assertEquals("李梅", state.rawNameFor(spkB))

        val md = MeetingMarkdownExporter.formatMarkdown(
            startedAtMillis = 1_700_000_000_000L,
            durationMs = 3_000L,
            speakerNames = mapOf(spkB to "李梅"),
            segments = state.segments,
            speakerGenders = genders,
        )
        assertTrue(md.contains("发言人 A（男）"))
        assertTrue(md.contains("李梅（女）"))

        // User-provided custom parentheses suppress duplicate suffix
        val customState = state.copy(speakerNames = mapOf(spkB to "李梅(主持)"))
        assertEquals("李梅(主持)", customState.displayNameFor(spkB))
    }

    @Test
    fun neuralEmbeddingMidSessionTwoAcousticSpeakersAttachWithoutDuplicateIds() {
        var ready = false
        var nextEmb: FloatArray? = null
        val fakeProvider = object : SpeakerEmbeddingProvider {
            override val isAvailable: Boolean get() = ready
            override fun extractEmbedding(pcm16Bytes: ByteArray, sampleRateHz: Int): FloatArray? = nextEmb
            override fun release() {}
        }

        val clusterer = MeetingSpeakerClusterer(
            sampleRateHz = 16_000,
            embeddingProvider = fakeProvider,
            neuralSimilarityThreshold = 0.55f,
        )

        val malePcm = synthHarmonicPcm16(
            fundamentalHz = 120.0,
            harmonics = listOf(1.0 to 1.0, 2.0 to 0.55, 3.0 to 0.25),
            amplitude = 9_000.0,
            durationMs = 500,
        )
        val femalePcm = synthHarmonicPcm16(
            fundamentalHz = 240.0,
            harmonics = listOf(1.0 to 0.7, 2.0 to 0.5, 4.0 to 0.45, 7.0 to 0.35),
            amplitude = 10_000.0,
            durationMs = 500,
        )

        // 1) Two acoustic-only speakers created before CAM++ finishes downloading
        assertEquals("发言人 A", clusterer.assignSpeakerWithGender(malePcm).first)
        assertEquals("发言人 B", clusterer.assignSpeakerWithGender(femalePcm).first)

        // 2) Pack finishes downloading mid-session; Speaker A speaks first and attaches embA -> 发言人 A
        ready = true
        nextEmb = floatArrayOf(1f, 0f, 0f, 0f)
        assertEquals("发言人 A", clusterer.assignSpeakerWithGender(malePcm).first)

        // 3) Speaker B speaks next with orthogonal embB; must attach to existing 发言人 B (NOT create 发言人 C!)
        nextEmb = floatArrayOf(0f, 1f, 0f, 0f)
        assertEquals("发言人 B", clusterer.assignSpeakerWithGender(femalePcm).first)

        // 4) Third distinct speaker with same pitch as B now creates 发言人 C
        nextEmb = floatArrayOf(0f, 0f, 1f, 0f)
        assertEquals("发言人 C", clusterer.assignSpeakerWithGender(femalePcm).first)

        // 5) Returning speakers stay mapped to A and B
        nextEmb = floatArrayOf(0.96f, 0.04f, 0f, 0f)
        assertEquals("发言人 A", clusterer.assignSpeakerWithGender(malePcm).first)
        nextEmb = floatArrayOf(0.03f, 0.97f, 0f, 0f)
        assertEquals("发言人 B", clusterer.assignSpeakerWithGender(femalePcm).first)
    }

    @Test
    fun neuralEmbeddingMidSessionAtMaxSpeakersPrefersMatchingUnembeddedCluster() {
        var ready = false
        var nextEmb: FloatArray? = null
        val fakeProvider = object : SpeakerEmbeddingProvider {
            override val isAvailable: Boolean get() = ready
            override fun extractEmbedding(pcm16Bytes: ByteArray, sampleRateHz: Int): FloatArray? = nextEmb
            override fun release() {}
        }

        val clusterer = MeetingSpeakerClusterer(
            sampleRateHz = 16_000,
            maxSpeakers = 2,
            embeddingProvider = fakeProvider,
            neuralSimilarityThreshold = 0.55f,
        )

        val malePcm = synthHarmonicPcm16(
            fundamentalHz = 120.0,
            harmonics = listOf(1.0 to 1.0, 2.0 to 0.55, 3.0 to 0.25),
            amplitude = 9_000.0,
            durationMs = 500,
        )
        val femalePcm = synthHarmonicPcm16(
            fundamentalHz = 240.0,
            harmonics = listOf(1.0 to 0.7, 2.0 to 0.5, 4.0 to 0.45, 7.0 to 0.35),
            amplitude = 10_000.0,
            durationMs = 500,
        )

        assertEquals("发言人 A", clusterer.assignSpeakerWithGender(malePcm).first)
        assertEquals("发言人 B", clusterer.assignSpeakerWithGender(femalePcm).first)

        ready = true
        nextEmb = floatArrayOf(1f, 0f, 0f, 0f)
        assertEquals("发言人 A", clusterer.assignSpeakerWithGender(malePcm).first)

        nextEmb = floatArrayOf(0f, 1f, 0f, 0f)
        assertEquals("发言人 B", clusterer.assignSpeakerWithGender(femalePcm).first)
    }

    @Test
    fun meetingRecorderToggleWhisperPickupUpdatesCallbackAndState() {
        var backedWhisper = false
        val gateway = ByokGateway(vault = InMemoryCredentialVault())
        val controller = MeetingRecorderController(
            context = android.content.ContextWrapper(null),
            byokGateway = gateway,
            asrTransport = com.typeneo.ai.AndroidAsrSessionTransport(gateway = gateway),
            aiTextClient = com.typeneo.ai.AiTextClient(gateway),
            whisperModeProvider = { backedWhisper },
            onToggleWhisperMode = { enabled -> backedWhisper = enabled },
        )
        try {
            assertFalse(controller.state.value.whisperPickupOn)
            assertTrue(controller.toggleWhisperPickup())
            assertTrue(backedWhisper)
            assertTrue(controller.state.value.whisperPickupOn)

            assertFalse(controller.toggleWhisperPickup())
            assertFalse(backedWhisper)
            assertFalse(controller.state.value.whisperPickupOn)

            // Syncs from external provider change on refreshAvailableEngines / clear
            backedWhisper = true
            controller.refreshAvailableEngines()
            assertTrue(controller.state.value.whisperPickupOn)
            controller.clear()
            assertTrue(controller.state.value.whisperPickupOn)
        } finally {
            controller.destroy()
        }
    }
}
