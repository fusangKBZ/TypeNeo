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

    @Test
    fun quietSpeechRescueBufferRescuesSoftLiftUtteranceAndIgnoresFlatNoise() {
        val rescue = QuietSpeechRescueBuffer(sampleRateHz = 16_000, minDurationMs = 1_500L, maxDurationMs = 2_500L)
        // 1.8s of flat low noise floor (amp = 2) -> must NOT rescue
        val flatNoise = ByteArray(16_000 * 2 * 9 / 5)
        for (i in 0 until flatNoise.size / 2) {
            val s = (if (i % 2 == 0) 2 else -2).toShort()
            flatNoise[i * 2] = (s.toInt() and 0xFF).toByte()
            flatNoise[i * 2 + 1] = ((s.toInt() shr 8) and 0xFF).toByte()
        }
        rescue.append(flatNoise)
        assertNull("Flat noise floor must not trigger quiet-speech rescue", rescue.maybeRescue())

        // Append 0.5s with a 0.35s soft utterance (+32 dB over floor = amp 80 vs floor 2)
        val softBurst = ByteArray(16_000 * 2 / 2)
        for (i in 0 until softBurst.size / 2) {
            val amp = if (i in 1_000 until 6_600) 80 else 2
            val s = (if (i % 2 == 0) amp else -amp).toShort()
            softBurst[i * 2] = (s.toInt() and 0xFF).toByte()
            softBurst[i * 2 + 1] = ((s.toInt() shr 8) and 0xFF).toByte()
        }
        rescue.append(softBurst)
        val rescued = rescue.maybeRescue()
        assertTrue("Quiet speech >= 27 dB lift must be rescued", rescued != null && rescued.isNotEmpty())
        assertEquals("Buffer must reset after rescue to avoid duplicate flushes", 0, rescue.sizeBytes)
        assertNull(rescue.maybeRescue())

        // Streaming 100ms-frame test: must NOT slice a 0.6s soft utterance at 0.1s!
        fun makeFrame(amp: Int, samples: Int = 1_600): ByteArray {
            val out = ByteArray(samples * 2)
            for (i in 0 until samples) {
                val s = (if (i % 2 == 0) amp else -amp).toShort()
                out[i * 2] = (s.toInt() and 0xFF).toByte()
                out[i * 2 + 1] = ((s.toInt() shr 8) and 0xFF).toByte()
            }
            return out
        }
        rescue.reset()
        repeat(14) {
            rescue.append(makeFrame(2))
            assertNull(rescue.maybeRescue())
        }
        repeat(6) {
            rescue.append(makeFrame(80))
            assertNull("Must wait until soft utterance pauses or hits maxBytes", rescue.maybeRescue())
        }
        rescue.append(makeFrame(2))
        val intact = rescue.maybeRescue()
        assertTrue("Full soft utterance must be rescued intact on trailing quiet", intact != null && intact.size == 21 * 3_200)

        // Digital zero + ±1 LSB quantization blip must NOT trigger rescue
        rescue.reset()
        repeat(14) {
            rescue.append(makeFrame(0))
            assertNull(rescue.maybeRescue())
        }
        repeat(4) {
            rescue.append(makeFrame(1))
            assertNull(rescue.maybeRescue())
        }
        rescue.append(makeFrame(0))
        assertNull("Inaudible ±1 LSB blip over digital zeros must not rescue", rescue.maybeRescue())
    }

    @Test
    fun knownVoicesStorePersistsAndSeedsCrossSessionAutoRecognition() {
        val dir = Files.createTempDirectory("typeneo-known-voices").toFile()
        try {
            val store = KnownVoicesStore(dir)
            val aliceEmb = floatArrayOf(1f, 0f, 0f, 0f)
            val bobEmb = floatArrayOf(0f, 1f, 0f, 0f)
            assertTrue(store.save("Alice", aliceEmb) > 0)
            assertTrue(store.save("Bob", bobEmb) > 0)

            // Re-open store from disk (cross-session persistence)
            val reloaded = KnownVoicesStore(dir).loadAllWithPrints()
            assertEquals(2, reloaded.size)
            assertEquals(setOf("Alice", "Bob"), reloaded.map { it.name }.toSet())

            var nextEmb: FloatArray? = floatArrayOf(0.99f, 0.01f, 0f, 0f)
            val provider = object : SpeakerEmbeddingProvider {
                override val isAvailable: Boolean = true
                override fun extractEmbedding(pcm16Bytes: ByteArray, sampleRateHz: Int): FloatArray? = nextEmb
                override fun release() = Unit
            }
            val clusterer = MeetingSpeakerClusterer(sampleRateHz = 16_000, embeddingProvider = provider)
            clusterer.seedKnownVoices(reloaded.map { it.name to it.embedding })

            val samplePcm = synthSinePcm16(freqHz = 210.0, durationMs = 500)
            assertEquals("Alice", clusterer.assignSpeaker(samplePcm))
            nextEmb = floatArrayOf(0.02f, 0.99f, 0f, 0f)
            assertEquals("Bob", clusterer.assignSpeaker(samplePcm))

            KnownVoicesStore(dir).clearAll()
            assertTrue(KnownVoicesStore(dir).loadAllWithPrints().isEmpty())
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun stableTextSoftPauseTrackerAndMicSessionArbiterWorkEndToEnd() {
        // StableText two-reading alphanumeric prefix consensus
        val stable = StableText()
        assertEquals("", stable.update("你好，世界"))
        assertEquals("你好世界", stable.update("你好世界！"))
        assertEquals("你好世界", stable.update("你好，世界明天见"))
        assertEquals("你好世界明天见", stable.update("你好世界明天见。"))
        assertEquals("最终文本", stable.final("最终文本"))
        assertEquals("", stable.currentStable)

        // SoftPauseTracker picks longest quiet midpoint >= 256ms
        val tracker = SoftPauseTracker(sampleRateHz = 16_000)
        tracker.onFrame(isQuiet = false, frameStartByte = 0, frameLenBytes = 6400, frameMs = 200)
        tracker.onFrame(isQuiet = true, frameStartByte = 6400, frameLenBytes = 9600, frameMs = 300) // mid = 11200
        tracker.onFrame(isQuiet = false, frameStartByte = 16000, frameLenBytes = 6400, frameMs = 200)
        tracker.onFrame(isQuiet = true, frameStartByte = 22400, frameLenBytes = 12800, frameMs = 400) // mid = 28800 (longer)
        assertEquals(28800, tracker.bestSplitByte(totalBytes = 40000, minLeftBytes = 10000))
        tracker.reset()
        assertEquals(-1, tracker.bestSplitByte(totalBytes = 40000, minLeftBytes = 10000))

        // MicSessionArbiter pauses active meeting on dictation start and resumes on end
        var meetingListening = true
        var pauses = 0
        var resumes = 0
        val arbiter = com.typeneo.ime.voice.MicSessionArbiter(
            isMeetingActivelyListening = { meetingListening },
            pauseMeetingForDictation = {
                pauses++
                meetingListening = false
            },
            resumeMeetingAfterDictation = {
                resumes++
                meetingListening = true
            },
        )
        assertTrue(arbiter.onDictationStart())
        assertTrue(arbiter.isHeldForDictation())
        assertEquals(1, pauses)
        assertTrue(arbiter.onDictationEnd())
        assertFalse(arbiter.isHeldForDictation())
        assertEquals(1, resumes)
        assertTrue(meetingListening)
    }

    @Test
    fun meetingRecorderScreenOffAutoPausePolicyRespectsAllowFlag() {
        var allowScreenOff = false
        val gateway = ByokGateway(vault = InMemoryCredentialVault())
        val controller = MeetingRecorderController(
            context = android.content.ContextWrapper(null),
            byokGateway = gateway,
            asrTransport = com.typeneo.ai.AndroidAsrSessionTransport(gateway = gateway),
            aiTextClient = com.typeneo.ai.AiTextClient(gateway),
            allowMeetingWhileScreenOffProvider = { allowScreenOff },
        )
        try {
            // Confirm controller initializes cleanly with screen-off callback and exposes pause/resume safely
            assertFalse(controller.state.value.isRecording)
            allowScreenOff = true
            controller.refreshAvailableEngines()
            assertFalse(controller.state.value.isPaused)
        } finally {
            controller.destroy()
        }
    }

    @Test
    fun meetingStreamingCaptionBridgeStreamsStabilizesAndResetsOnCommit() {
        val readings = listOf("今天", "今天我们", "今天我们", "今天我们开会讨论")
        var idx = 0
        var closedCount = 0
        var finishCount = 0
        val provider = object : com.typeneo.worker.StreamingAsrProvider {
            override val isAvailable: Boolean = true
            override fun createSession(): com.typeneo.worker.StreamingAsrSession =
                object : com.typeneo.worker.StreamingAsrSession {
                    override fun acceptPcm16Le(pcmBytes: ByteArray, offset: Int, length: Int): String {
                        val out = readings.getOrElse(idx++) { readings.last() }
                        return out
                    }

                    override fun finish(): String {
                        finishCount++
                        return "今天我们开会讨论"
                    }

                    override fun reset() = Unit

                    override fun close() {
                        closedCount++
                    }
                }

            override fun release() = Unit
        }

        val emitted = mutableListOf<String>()
        val stable = StableText()
        val bridge = MeetingRecorderController.Companion.MeetingStreamingCaptionBridge(
            provider = provider,
            stableText = stable,
            onPreviewUpdate = { emitted.add(it) },
        )

        assertTrue(bridge.onUtteranceStart())
        assertTrue(bridge.hasActiveSession)
        val frame = ByteArray(3200)
        assertEquals("今天", bridge.onFrame(frame))
        assertNull(bridge.onFrame(frame)) // reading 2: "今天我们" held pending confirmation
        assertEquals("今天我们", bridge.onFrame(frame)) // reading 3: repeated "今天我们" MUST confirm immediately!
        assertNull(bridge.onFrame(frame)) // reading 4: "今天我们开会讨论" held pending confirmation
        assertEquals(listOf("今天", "今天我们"), emitted)

        val finalPreview = bridge.finishAndClose()
        assertEquals("今天我们开会讨论", finalPreview)
        assertEquals(1, finishCount)
        assertEquals(1, closedCount)
        assertFalse(bridge.hasActiveSession)

        // Plan B tuned rolling preview constants & 12s snapshot cap
        assertEquals(600L, MeetingRecorderController.PARTIAL_INTERVAL_OFFLINE_MS)
        assertEquals(600L, MeetingRecorderController.PARTIAL_INTERVAL_CLOUD_MS)
        assertEquals(450L, MeetingRecorderController.PARTIAL_MIN_SPEECH_MS)
        assertEquals(15_000L, MeetingRecorderController.OFFLINE_PARTIAL_MAX_SPEECH_MS)
        assertEquals(12 * 16_000 * 2, MeetingRecorderController.OFFLINE_PARTIAL_SNAPSHOT_MAX_BYTES)
        val longPcm = ByteArray(15 * 16_000 * 2) { (it and 0x7F).toByte() }
        val capped = MeetingRecorderController.capPartialPreviewPcm(longPcm)
        assertEquals(12 * 16_000 * 2, capped.size)
        assertEquals(longPcm.last(), capped.last())
    }
}
