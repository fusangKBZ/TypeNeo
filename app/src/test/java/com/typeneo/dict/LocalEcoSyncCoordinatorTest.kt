package com.typeneo.dict

import android.os.ParcelFileDescriptor
import com.typeneo.ai.AiTextClient
import com.typeneo.ai.AsrRouter
import com.typeneo.ai.AsrSessionTransport
import com.typeneo.ai.ByokGateway
import com.typeneo.contracts.AiScene
import com.typeneo.contracts.AsrScopeTag
import com.typeneo.contracts.AsrStreamListener
import com.typeneo.contracts.ProviderConfig
import com.typeneo.contracts.RouteBinding
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class LocalEcoSyncCoordinatorTest {

    @Test
    fun contactsRemainPermanentlyLocalOnlyEvenWhenAllAppHotwordFlowsEnabled() {
        val recorded = linkedMapOf<Int, List<LocalEcoEntry>>()
        val sink = object : LocalEcoLexiconSink {
            override fun replaceSourceEntries(sourceFlag: Int, entries: List<LocalEcoEntry>) {
                recorded[sourceFlag] = entries
            }
        }
        val scanner = LocalEcoScanner(
            contactsSource = { listOf("陈明轩", "林医生") },
            appsSource = { listOf("微信", "飞书") },
        )
        val allFlows = LocalEcoConstants.FLOW_LOCAL_DECODE or
            LocalEcoConstants.FLOW_OFFLINE_ASR_HOTWORD or
            LocalEcoConstants.FLOW_CLOUD_ASR_HOTWORD or
            LocalEcoConstants.FLOW_SYSTEM_ASR_HOTWORD

        val coordinator = LocalEcoSyncCoordinator(
            scanner = scanner,
            sink = sink,
            defaultAppAllowedFlows = allFlows,
        )

        val report = coordinator.sync()
        assertEquals(2, report.contactsSynced)
        assertEquals(2, report.appsSynced)
        assertTrue(report.contactsLocalOnlyEnforced)

        val contactEntries = recorded[LocalEcoConstants.SOURCE_CONTACTS]!!
        assertEquals(2, contactEntries.size)
        for (entry in contactEntries) {
            assertEquals(LocalEcoConstants.SOURCE_CONTACTS, entry.sourceFlags)
            assertEquals(LocalEcoConstants.FLOW_LOCAL_DECODE, entry.allowedFlows)
        }

        val appEntries = recorded[LocalEcoConstants.SOURCE_APPS]!!
        assertEquals(listOf("微信", "飞书"), appEntries.map { it.text })
        for (entry in appEntries) {
            assertEquals(LocalEcoConstants.SOURCE_APPS, entry.sourceFlags)
            assertEquals(allFlows, entry.allowedFlows)
        }

        // Anti-leakage: zero contacts in ANY ASR hotword scope.
        for (scope in AsrScopeTag.entries) {
            val hotwords = coordinator.getHotwordsForScope(scope)
            assertFalse("Contact leaked into $scope!", hotwords.contains("陈明轩"))
            assertFalse("Contact leaked into $scope!", hotwords.contains("林医生"))
            assertEquals(listOf("微信", "飞书"), hotwords)
        }
    }

    @Test
    fun endToEndWithAsrRouterNeverLeaksContactsToCloudOfflineOrSystemHotwords() {
        val sink = object : LocalEcoLexiconSink {
            override fun replaceSourceEntries(sourceFlag: Int, entries: List<LocalEcoEntry>) = Unit
        }
        val coordinator = LocalEcoSyncCoordinator(
            scanner = LocalEcoScanner(
                contactsSource = { listOf("绝密联系人") },
                appsSource = { listOf("钉钉") },
            ),
            sink = sink,
            defaultAppAllowedFlows = LocalEcoConstants.FLOW_LOCAL_DECODE or
                LocalEcoConstants.FLOW_OFFLINE_ASR_HOTWORD or
                LocalEcoConstants.FLOW_CLOUD_ASR_HOTWORD,
        )
        coordinator.sync()

        val gateway = ByokGateway(offlinePackReadyProvider = { true })
        gateway.saveProvider(
            ProviderConfig(
                id = "cloud-p",
                name = "CloudP",
                isBuiltinPreset = false,
                baseUrl = "https://example.invalid/v1",
                authorizedBaseUrl = "https://example.invalid/v1",
                credRef = null,
                chatModelId = "m",
                asrModelId = "whisper-1",
                presetModels = emptyList(),
            ),
            rawApiKeyUpdate = "sk-test-123456",
        )

        val seenCloud = mutableListOf<String>()
        val seenOffline = mutableListOf<String>()
        val seenSystem = mutableListOf<String>()
        val transport = object : AsrSessionTransport {
            override fun openOfflineSession(voiceTxnId: Long, captureId: Long, readPipeFd: ParcelFileDescriptor?, hotwords: List<String>, listener: AsrStreamListener) {
                seenOffline.addAll(hotwords)
            }
            override fun openCloudSession(providerId: String, voiceTxnId: Long, captureId: Long, readPipeFd: ParcelFileDescriptor?, hotwords: List<String>, listener: AsrStreamListener) {
                seenCloud.addAll(hotwords)
            }
            override fun openSystemSession(voiceTxnId: Long, captureId: Long, hotwords: List<String>, listener: AsrStreamListener) {
                seenSystem.addAll(hotwords)
            }
            override fun reportDroppedFrames(scope: AsrScopeTag, voiceTxnId: Long, captureId: Long, droppedFramesTotal: Long) = Unit
            override fun finishAudio(scope: AsrScopeTag, voiceTxnId: Long, captureId: Long, deadlineMs: Long) = Unit
            override fun cancelSession(scope: AsrScopeTag, voiceTxnId: Long, captureId: Long) = Unit
        }

        val router = AsrRouter(gateway = gateway, aiTextClient = AiTextClient(gateway), transport = transport)

        gateway.bindScene(AiScene.ONLINE_ASR, RouteBinding.OfflineOnly)
        router.startSession(1L, 1L, 1L, coordinator::getHotwordsForScope, noopListener())

        gateway.bindScene(AiScene.ONLINE_ASR, RouteBinding.Provider("cloud-p"))
        router.startSession(1L, 2L, 2L, coordinator::getHotwordsForScope, noopListener())

        gateway.bindScene(AiScene.ONLINE_ASR, RouteBinding.SystemNativeAsr)
        router.startSession(1L, 3L, 3L, coordinator::getHotwordsForScope, noopListener())

        assertEquals(listOf("钉钉"), seenOffline)
        assertEquals(listOf("钉钉"), seenCloud)
        assertTrue(seenSystem.isEmpty())
        assertFalse(seenOffline.contains("绝密联系人"))
        assertFalse(seenCloud.contains("绝密联系人"))
        assertFalse(seenSystem.contains("绝密联系人"))

        router.shutdown()
    }

    @Test
    fun clearAndSelectiveSyncUpdateOnlyTargetSource() {
        val recorded = linkedMapOf<Int, List<LocalEcoEntry>>()
        val sink = object : LocalEcoLexiconSink {
            override fun replaceSourceEntries(sourceFlag: Int, entries: List<LocalEcoEntry>) {
                recorded[sourceFlag] = entries
            }
        }
        val coordinator = LocalEcoSyncCoordinator(
            scanner = LocalEcoScanner(
                contactsSource = { listOf("张三") },
                appsSource = { listOf("高德地图") },
            ),
            sink = sink,
            defaultAppAllowedFlows = LocalEcoConstants.FLOW_LOCAL_DECODE or LocalEcoConstants.FLOW_OFFLINE_ASR_HOTWORD,
        )

        coordinator.sync(includeContacts = true, includeApps = true)
        assertEquals(1, recorded[LocalEcoConstants.SOURCE_CONTACTS]!!.size)
        assertEquals(1, recorded[LocalEcoConstants.SOURCE_APPS]!!.size)

        coordinator.clearContacts()
        assertTrue(recorded[LocalEcoConstants.SOURCE_CONTACTS]!!.isEmpty())
        assertEquals(listOf("高德地图"), coordinator.getHotwordsForScope(AsrScopeTag.OFFLINE_SENSEVOICE))

        coordinator.clearApps()
        assertTrue(recorded[LocalEcoConstants.SOURCE_APPS]!!.isEmpty())
        assertTrue(coordinator.getHotwordsForScope(AsrScopeTag.OFFLINE_SENSEVOICE).isEmpty())
    }

    private fun noopListener(): AsrStreamListener = object : AsrStreamListener {
        override fun onPartial(voiceTxnId: Long, captureId: Long, text: String) = Unit
        override fun onFinal(voiceTxnId: Long, captureId: Long, finalText: String, readyMonotonicMs: Long) = Unit
        override fun onIncompleteOrFailed(voiceTxnId: Long, captureId: Long, lastPartial: String?, reason: String) = Unit
    }
}
