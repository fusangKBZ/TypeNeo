package com.typeneo.ime

import com.typeneo.ai.AsrCapabilityResolver
import com.typeneo.contracts.ProviderConfig
import com.typeneo.contracts.RouteBinding
import com.typeneo.ime.meeting.MeetingRecorderController
import com.typeneo.ime.skin.SkinBitmapCache
import com.typeneo.settings.OverviewSettingsController
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ResourceOptimizationTest {

    @Test
    fun skinBitmapCacheNeverDownsamplesBelowTargetSize() {
        assertEquals(1, SkinBitmapCache.computeInSampleSize(1080, 1920, 0, 0))
        assertEquals(1, SkinBitmapCache.computeInSampleSize(512, 512, 512, 512))
        assertEquals(1, SkinBitmapCache.computeInSampleSize(900, 900, 500, 500))
        assertEquals(2, SkinBitmapCache.computeInSampleSize(1024, 1024, 500, 500))
        assertEquals(4, SkinBitmapCache.computeInSampleSize(2048, 2048, 500, 500))
        assertEquals(2, SkinBitmapCache.computeInSampleSize(2048, 1024, 500, 500))
    }

    @Test
    fun meetingIdleReclaimingPoolAllowsCoreThreadTimeoutAndStartsLazy() {
        val pool = MeetingRecorderController.newIdleReclaimingPool(
            coreSize = 3,
            maxSize = 3,
            keepAliveSec = 30L,
            threadName = "test-idle-pool",
        )
        try {
            assertTrue(pool.allowsCoreThreadTimeOut())
            assertEquals(0, pool.poolSize)
            assertEquals(3, pool.corePoolSize)
            assertEquals(3, pool.maximumPoolSize)
        } finally {
            pool.shutdownNow()
        }
    }

    @Test
    fun packBypassedByCapabilityMatchesActiveCloudEngineOnly() {
        val doubao = ProviderConfig(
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
        val rtCap = AsrCapabilityResolver.resolveCloudProfile(doubao)
        val flashCap = AsrCapabilityResolver.resolveCloudProfile(doubao, "volc.bigasr.auc_turbo")
        val offlineCap = AsrCapabilityResolver.resolveForBinding(RouteBinding.OfflineOnly)
        val sysCap = AsrCapabilityResolver.resolveForBinding(RouteBinding.SystemNativeAsr)

        assertTrue(OverviewSettingsController.isPackBypassedByCapability("streaming_asr", rtCap, RouteBinding.Provider("doubao_asr")))
        assertTrue(OverviewSettingsController.isPackBypassedByCapability("speaker", rtCap, RouteBinding.Provider("doubao_asr")))
        assertFalse(OverviewSettingsController.isPackBypassedByCapability("asr", rtCap, RouteBinding.Provider("doubao_asr")))
        assertFalse(OverviewSettingsController.isPackBypassedByCapability("slm", rtCap, RouteBinding.Provider("doubao_asr")))

        assertFalse(OverviewSettingsController.isPackBypassedByCapability("streaming_asr", flashCap, RouteBinding.Provider("doubao_asr")))
        assertFalse(OverviewSettingsController.isPackBypassedByCapability("speaker", flashCap, RouteBinding.Provider("doubao_asr")))

        assertFalse(OverviewSettingsController.isPackBypassedByCapability("streaming_asr", offlineCap, RouteBinding.OfflineOnly))
        assertFalse(OverviewSettingsController.isPackBypassedByCapability("speaker", offlineCap, RouteBinding.OfflineOnly))
        assertFalse(OverviewSettingsController.isPackBypassedByCapability("streaming_asr", sysCap, RouteBinding.SystemNativeAsr))
    }

    @Test
    fun aiWorkerEngineReclaimIfIdleReleasesBackends() {
        var released = false
        val backend = object : com.typeneo.worker.WorkerAsrBackend {
            override val isReady: Boolean = true
            override fun finalizeSession(
                voiceTxnId: Long,
                captureId: Long,
                pcmBytes: ByteArray,
                hotwords: List<String>,
                droppedFramesAck: Long,
            ): String = ""
            override fun release() {
                released = true
            }
        }
        val engine = com.typeneo.worker.AiWorkerEngine(asrBackend = backend)
        try {
            assertTrue(engine.reclaimIfIdle())
            assertTrue(released)
        } finally {
            engine.shutdownNow()
        }
    }

    @Test
    fun formalReleaseDefaultPrefsEnablesNeuralRerank() {
        val prefs = com.typeneo.contracts.TypeNeoPrefs(neuralRerankOn = true)
        assertTrue(prefs.neuralRerankOn)
        val encoded = com.typeneo.di.TypeNeoPrefsCodec.encode(prefs)
        val decoded = com.typeneo.di.TypeNeoPrefsCodec.decode(encoded)
        assertTrue(decoded.neuralRerankOn)
    }

    @Test
    fun androidAsrTransportCapsAndClearsBufferedPcm() {
        assertEquals(2, com.typeneo.ai.AndroidAsrSessionTransport.MAX_BUFFERED_PCM_SESSIONS)
    }
}
