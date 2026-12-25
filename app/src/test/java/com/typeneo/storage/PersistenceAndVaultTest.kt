package com.typeneo.storage

import android.text.InputType
import android.view.inputmethod.EditorInfo
import com.typeneo.ai.ByokGateway
import com.typeneo.ai.CredentialAuthResult
import com.typeneo.ai.EncryptedFileCredentialVault
import com.typeneo.ai.FileByokStateStore
import com.typeneo.ai.FileLegacyRevocationStore
import com.typeneo.ai.JceAesGcmCipher
import com.typeneo.contracts.AiScene
import com.typeneo.contracts.BackupRestoreMode
import com.typeneo.contracts.BackupResult
import com.typeneo.contracts.ClipboardBucket
import com.typeneo.contracts.HandModePref
import com.typeneo.contracts.KeyboardHeightTier
import com.typeneo.contracts.LayoutPref
import com.typeneo.contracts.ProviderConfig
import com.typeneo.contracts.RouteBinding
import com.typeneo.contracts.SylRailPolicy
import com.typeneo.contracts.TypeNeoPrefs
import com.typeneo.di.BackupCoordinator
import com.typeneo.di.PersistentPrefStore
import com.typeneo.di.PolicySynthesizer
import com.typeneo.di.PrefPersistenceBacking
import com.typeneo.di.RustBackupBridge
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class PersistenceAndVaultTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    private class MemoryBacking(var json: String? = null) : PrefPersistenceBacking {
        override fun readJson(): String? = json
        override fun writeJson(json: String) {
            this.json = json
        }
    }

    private class FakeRustBackupBridge : RustBackupBridge {
        var nextGen: Long = 10L
        var stagedPayload: String = "[]"
        val activated = mutableListOf<Pair<String, Long>>()
        val discarded = mutableListOf<String>()

        override fun acquireExportSnapshot(): RustBackupBridge.SnapshotToken = object : RustBackupBridge.SnapshotToken {
            override val snapshotTsMs: Long = 1234L
            override fun release() = Unit
        }

        override fun exportTnbakFromSnapshot(
            snapshot: RustBackupBridge.SnapshotToken,
            passphrase: String,
            phrasesJson: String,
            dstPath: String,
        ) {
            File(dstPath).writeText(phrasesJson, Charsets.UTF_8)
        }

        override fun prepareRestoreTnbak(
            restoreId: String,
            srcPath: String,
            passphrase: String,
            mode: BackupRestoreMode,
            importTouchCalib: Boolean,
        ): RustBackupBridge.StagedRestore = RustBackupBridge.StagedRestore(
            restoreId = restoreId,
            rustGen = nextGen++,
            pendingPhrasesJson = stagedPayload,
            schemaVersion = 1,
        )

        override fun activateRestoreGeneration(restoreId: String, rustGen: Long) {
            activated.add(restoreId to rustGen)
        }

        override fun discardRestoreStaging(restoreId: String) {
            discarded.add(restoreId)
        }
    }

    @Test
    fun persistentPrefStoreRoundTripsAllFieldsAndHandlesCorruptJson() {
        val backing = MemoryBacking()
        val store1 = PersistentPrefStore(backing)
        assertEquals(1L, store1.prefs.value.prefRev)

        val updated = store1.update {
            it.copy(
                darkMode = true,
                heightTier = KeyboardHeightTier.TALL,
                opacity = 0.85f,
                keyFontScale = 1.15f,
                handMode = HandModePref.RIGHT,
                soundOn = false,
                vibrateOn = false,
                layout = LayoutPref.LOW_CONFLICT_14,
                sylRailPolicy = SylRailPolicy.ALWAYS_RESERVED,
                suffixSuggestOn = false,
                autoCapsOn = false,
                touchCalibOn = false,
                enWhitelistOn = false,
                neuralRerankOn = true,
                learningWriteOn = false,
                personalRankingOn = false,
                hotwordToOfflineAsrOn = false,
                hotwordToCloudAsrOn = true,
                autoFallbackOn = true,
                optionalEmailRedactionOn = false,
                voiceDefaultPolishOn = false,
                voiceLeftLang = "FR",
                voiceRightLang = "KO",
                workerEnabled = true,
                floatCapsuleOn = true,
                toolbarItemIds = listOf("menu", "emoji", "hide"),
            )
        }
        assertEquals(2L, updated.prefRev)
        assertNotNull(backing.json)

        // Fresh store simulates process restart
        val store2 = PersistentPrefStore(backing)
        assertEquals(updated, store2.prefs.value)

        // Corrupt backing falls back safely without throwing
        val corruptStore = PersistentPrefStore(MemoryBacking("{not-json"))
        assertEquals(TypeNeoPrefs(), corruptStore.prefs.value)
    }

    @Test
    fun filePhraseStorePersistsAndReconcilesIdempotentlyAcrossRestart() = runTest {
        val dir = tempFolder.newFolder("phrases")
        val activeRestore = File(dir, "active_restore.json")
        val fakeRust = FakeRustBackupBridge().apply {
            stagedPayload = """["你好世界","常用短语B"]"""
        }

        val store1 = FilePhraseStore(dir, initialPhrases = listOf("原有短语"))
        store1.addPhrase("你好世界")
        store1.addPhrase("待删除")
        store1.deletePhrase("待删除")

        // Reload confirms direct CRUD persistence
        val store2 = FilePhraseStore(dir)
        assertEquals(listOf("原有短语", "你好世界"), store2.listPhrases())

        // Snapshot lock emits valid JSON array
        val snap = store2.withReadSnapshotLock { it }
        assertTrue(snap.contains("原有短语") && snap.contains("你好世界"))

        // Perform two-phase restore via BackupCoordinator
        val coordinator1 = BackupCoordinator(fakeRust, store2, activeRestore)
        val result = coordinator1.restoreTnbak("fake.tnbak", "pass", BackupRestoreMode.MERGE)
        assertTrue(result is BackupResult.Success)
        val restoreId = (result as BackupResult.Success).restoreId!!

        assertEquals(listOf("原有短语", "你好世界", "常用短语B"), store2.listPhrases())
        assertTrue(activeRestore.isFile)

        // Simulate restart & repeated reconciliation: MUST be idempotent (no double-merge)
        val store3 = FilePhraseStore(dir)
        val coordinator2 = BackupCoordinator(fakeRust, store3, activeRestore)
        val rec = coordinator2.reconcileOnStartup()
        assertEquals(restoreId, rec?.restoreId)
        assertEquals(listOf("原有短语", "你好世界", "常用短语B"), store3.listPhrases())

        // Discard removes orphan staging file cleanly
        val orphanGen = store3.prepareRestoreStage("orphan-1", """["不该生效"]""", overwrite = false)
        assertTrue(orphanGen > 1L)
        store3.discardStage("orphan-1")
        assertEquals(listOf("原有短语", "你好世界", "常用短语B"), store3.listPhrases())
        val store4 = FilePhraseStore(dir)
        assertEquals(listOf("原有短语", "你好世界", "常用短语B"), store4.listPhrases())
    }

    @Test
    fun fileClipboardStorePersistsPrunesRecentAndBlocksSensitiveWrites() {
        val dir = tempFolder.newFolder("clip")
        val synth = PolicySynthesizer()
        val normalPolicy = synth.synthesize(
            EditorInfo().apply { inputType = InputType.TYPE_CLASS_TEXT },
            TypeNeoPrefs(),
            hostSupportsComposing = true,
        )
        val secretPolicy = synth.synthesize(
            EditorInfo().apply { inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD },
            TypeNeoPrefs(),
            hostSupportsComposing = false,
        )

        val store1 = FileClipboardStore(dir, maxRecentRecords = 3)
        store1.recordCopy("SECRET_PASSWORD_999", isSensitive = true, policy = secretPolicy)
        store1.recordCopy("pinned-item", isSensitive = false, policy = normalPolicy)
        val pinnedId = store1.listByBucket(ClipboardBucket.RECENT, 10).first().id
        store1.moveBucket(pinnedId, ClipboardBucket.PINNED)

        // Add 4 recent items -> oldest pruned, pinned stays intact
        for (i in 1..4) {
            store1.recordCopy("recent-$i", isSensitive = false, policy = normalPolicy)
            Thread.sleep(2)
        }

        // Verify disk file does NOT contain blocked password
        val rawDisk = File(dir, "clipboard_store.json").readText(Charsets.UTF_8)
        assertFalse("Password must never hit disk", rawDisk.contains("SECRET_PASSWORD_999"))

        // Fresh instance simulates process restart
        val store2 = FileClipboardStore(dir, maxRecentRecords = 3)
        assertEquals(listOf("pinned-item"), store2.listByBucket(ClipboardBucket.PINNED, 10).map { it.text })
        val recents = store2.listByBucket(ClipboardBucket.RECENT, 10).map { it.text }
        assertEquals(3, recents.size)
        assertFalse(recents.contains("recent-1"))
        assertTrue(recents.contains("recent-4"))
    }

    @Test
    fun encryptedFileCredentialVaultEncryptsOnDiskAndDetectsTamper() {
        val dir = tempFolder.newFolder("vault")
        val vaultFile = File(dir, "byok_vault.json")
        val cipher = JceAesGcmCipher(JceAesGcmCipher.generateTestKey())
        val secret = "sk-live-super-secret-token-12345"

        val vault1 = EncryptedFileCredentialVault(vaultFile, cipher)
        vault1.putSecret("cred_deepseek", secret)

        // Raw file MUST NOT contain plaintext secret
        val raw = vaultFile.readText(Charsets.UTF_8)
        assertFalse("Vault file must not contain plaintext key", raw.contains(secret))

        // Fresh instance decrypts cleanly
        val vault2 = EncryptedFileCredentialVault(vaultFile, cipher)
        assertEquals(secret, vault2.getSecret("cred_deepseek"))

        // Wrong key fails authentication safely and returns null
        val wrongVault = EncryptedFileCredentialVault(vaultFile, JceAesGcmCipher(JceAesGcmCipher.generateTestKey()))
        assertNull(wrongVault.getSecret("cred_deepseek"))

        // Delete removes permanently from disk
        vault2.deleteSecret("cred_deepseek")
        val vault3 = EncryptedFileCredentialVault(vaultFile, cipher)
        assertNull(vault3.getSecret("cred_deepseek"))
    }

    @Test
    fun byokGatewayStateAndRevocationPersistAcrossRestart() {
        val dir = tempFolder.newFolder("byok")
        val cipher = JceAesGcmCipher(JceAesGcmCipher.generateTestKey())
        val vaultFile = File(dir, "byok_vault.json")
        val revFile = File(dir, "legacy_revocations.json")
        val stateFile = File(dir, "byok_state.json")

        val gw1 = ByokGateway(
            vault = EncryptedFileCredentialVault(vaultFile, cipher),
            legacyRevocationStore = FileLegacyRevocationStore(revFile),
            stateStore = FileByokStateStore(stateFile),
        )
        val custom = ProviderConfig(
            id = "custom_openai",
            name = "Custom Relay",
            isBuiltinPreset = false,
            baseUrl = "https://relay.example.com/v1",
            authorizedBaseUrl = "https://relay.example.com/v1",
            credRef = null,
            chatModelId = "gpt-4o-mini",
            asrModelId = null,
            presetModels = listOf("gpt-4o-mini"),
        )
        gw1.saveProvider(custom, rawApiKeyUpdate = "sk-relay-secret")
        gw1.bindScene(AiScene.THINK_REWRITE_ASK, RouteBinding.Provider("custom_openai"))

        // Raw state file must NOT contain plaintext API key
        assertFalse(stateFile.readText(Charsets.UTF_8).contains("sk-relay-secret"))

        // Fresh gateway instance restores provider, authorized endpoint, credential, and binding
        val gw2 = ByokGateway(
            vault = EncryptedFileCredentialVault(vaultFile, cipher),
            legacyRevocationStore = FileLegacyRevocationStore(revFile),
            stateStore = FileByokStateStore(stateFile),
        )
        assertEquals(RouteBinding.Provider("custom_openai"), gw2.getBinding(AiScene.THINK_REWRITE_ASK))
        val auth = gw2.resolveAuthorizedCredential("custom_openai")
        assertTrue(auth is CredentialAuthResult.Authorized)
        assertEquals("sk-relay-secret", (auth as CredentialAuthResult.Authorized).apiKey)

        // Delete provider destroys secret, unbinds scene, and persists revocation
        gw2.deleteProvider("custom_openai")

        val rev3 = FileLegacyRevocationStore(revFile)
        val gw3 = ByokGateway(
            vault = EncryptedFileCredentialVault(vaultFile, cipher),
            legacyRevocationStore = rev3,
            stateStore = FileByokStateStore(stateFile),
        )
        assertNull(gw3.getProvider("custom_openai"))
        assertEquals(RouteBinding.Unconfigured, gw3.getBinding(AiScene.THINK_REWRITE_ASK))
        assertTrue(rev3.isRevoked("custom_openai"))
    }
}
