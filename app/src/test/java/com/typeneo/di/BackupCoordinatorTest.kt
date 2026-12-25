package com.typeneo.di

import com.typeneo.contracts.BackupRestoreMode
import com.typeneo.contracts.BackupResult
import com.typeneo.contracts.RestoreRecordState
import com.typeneo.storage.InMemoryPhraseStore
import java.io.File
import kotlinx.coroutines.test.runTest
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class BackupCoordinatorTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    private class FakeRustBackupBridge : RustBackupBridge {
        var snapshotAcquired = false
        var snapshotReleased = false
        var exportSawPhrases: String? = null
        var prepareError: Throwable? = null
        var nextRustGen = 10L
        val activated = mutableListOf<Pair<String, Long>>()
        val discarded = mutableListOf<String>()
        var pendingPhrasesJson = "[\"新短语一\",\"新短语二\"]"

        override fun acquireExportSnapshot(): RustBackupBridge.SnapshotToken {
            snapshotAcquired = true
            return object : RustBackupBridge.SnapshotToken {
                override val snapshotTsMs: Long = 12345L
                override fun release() {
                    snapshotReleased = true
                }
            }
        }

        override fun exportTnbakFromSnapshot(
            snapshot: RustBackupBridge.SnapshotToken,
            passphrase: String,
            phrasesJson: String,
            dstPath: String,
        ) {
            assertTrue(snapshotAcquired)
            assertFalse(snapshotReleased)
            exportSawPhrases = phrasesJson
            File(dstPath).writeText("tnbak:$passphrase:$phrasesJson", Charsets.UTF_8)
        }

        override fun prepareRestoreTnbak(
            restoreId: String,
            srcPath: String,
            passphrase: String,
            mode: BackupRestoreMode,
            importTouchCalib: Boolean,
        ): RustBackupBridge.StagedRestore {
            prepareError?.let { throw it }
            return RustBackupBridge.StagedRestore(
                restoreId = restoreId,
                rustGen = nextRustGen++,
                pendingPhrasesJson = pendingPhrasesJson,
                schemaVersion = 1,
            )
        }

        override fun activateRestoreGeneration(restoreId: String, rustGen: Long) {
            activated += restoreId to rustGen
        }

        override fun discardRestoreStaging(restoreId: String) {
            discarded += restoreId
        }
    }

    @Test
    fun exportHoldsJointReadSnapshotAndReleasesToken() = runTest {
        val rust = FakeRustBackupBridge()
        val phrases = InMemoryPhraseStore().apply { addPhrase("你好世界") }
        val activeFile = File(tempFolder.root, "active_restore.json")
        val dst = File(tempFolder.root, "out.tnbak")
        val coordinator = BackupCoordinator(rust, phrases, activeFile)

        val result = coordinator.exportTnbak("secret-pass", dst.absolutePath)
        assertTrue(result is BackupResult.Success)
        assertTrue(rust.snapshotAcquired)
        assertTrue(rust.snapshotReleased)
        assertEquals("[\"你好世界\"]", rust.exportSawPhrases)
        assertTrue(dst.isFile)
    }

    @Test
    fun prepareFailureDiscardsBothStagesWithoutWritingCommitPointer() = runTest {
        val rust = FakeRustBackupBridge()
        // Corrupt pending phrases JSON so PhraseStore.prepareRestoreStage fails after Rust staged
        rust.pendingPhrasesJson = "[\"bad\",]"
        val phrases = InMemoryPhraseStore().apply { addPhrase("原有短语") }
        val activeFile = File(tempFolder.root, "active_restore.json")
        val coordinator = BackupCoordinator(rust, phrases, activeFile)

        val res = coordinator.restoreTnbak("src.tnbak", "pw", BackupRestoreMode.OVERWRITE)
        assertTrue(res is BackupResult.Failed)
        assertFalse(activeFile.exists())
        assertEquals(1, rust.discarded.size)
        assertTrue(rust.activated.isEmpty())
        assertEquals(listOf("原有短语"), phrases.listPhrases())
    }

    @Test
    fun wrongPassphraseFailureLeavesNoCommitPointerAndNoActivation() = runTest {
        val rust = FakeRustBackupBridge().apply {
            prepareError = SecurityException("BackupCryptoFailed: invalid passphrase")
        }
        val phrases = InMemoryPhraseStore().apply { addPhrase("保留短语") }
        val activeFile = File(tempFolder.root, "active_restore.json")
        val coordinator = BackupCoordinator(rust, phrases, activeFile)

        val res = coordinator.restoreTnbak("src.tnbak", "wrong", BackupRestoreMode.MERGE)
        assertTrue(res is BackupResult.Failed)
        assertFalse(activeFile.exists())
        assertTrue(rust.activated.isEmpty())
        assertEquals(listOf("保留短语"), phrases.listPhrases())
    }

    @Test
    fun restoreWritesSingleCommitPointAndStartupReconcileIsIdempotent() = runTest {
        val rust = FakeRustBackupBridge()
        val phrases = InMemoryPhraseStore().apply { addPhrase("旧短语") }
        val activeFile = File(tempFolder.root, "active_restore.json")
        val coordinator = BackupCoordinator(rust, phrases, activeFile, clockEpochMs = { 9999L })

        val res = coordinator.restoreTnbak("src.tnbak", "ok-pass", BackupRestoreMode.OVERWRITE)
        assertTrue(res is BackupResult.Success)
        val rid = (res as BackupResult.Success).restoreId
        assertNotNull(rid)
        assertTrue(activeFile.isFile)
        val json = JSONObject(activeFile.readText(Charsets.UTF_8))
        assertEquals(rid, json.getString("restore_id"))
        assertEquals(RestoreRecordState.COMMITTED.name, json.getString("state"))
        assertEquals(listOf("新短语一", "新短语二"), phrases.listPhrases())
        assertEquals(1, rust.activated.size)

        // Simulate restart replay: idempotently re-activates committed generation without double-merge
        val replayed = coordinator.reconcileOnStartup()
        assertNotNull(replayed)
        assertEquals(rid, replayed!!.restoreId)
        assertEquals(2, rust.activated.size)
        assertEquals(listOf("新短语一", "新短语二"), phrases.listPhrases())
    }

    @Test
    fun startupReconcileDiscardsPreparingRecord() {
        val rust = FakeRustBackupBridge()
        val phrases = InMemoryPhraseStore().apply { addPhrase("旧短语") }
        val activeFile = File(tempFolder.root, "active_restore.json")
        activeFile.writeText(
            JSONObject()
                .put("restore_id", "orphan-1")
                .put("rust_gen", 7L)
                .put("phrase_gen", 3L)
                .put("state", RestoreRecordState.PREPARING.name)
                .put("committed_at_epoch_ms", 100L)
                .toString(),
            Charsets.UTF_8,
        )
        val coordinator = BackupCoordinator(rust, phrases, activeFile)
        val rec = coordinator.reconcileOnStartup()
        assertNull(rec)
        assertFalse(activeFile.exists())
        assertEquals(listOf("orphan-1"), rust.discarded)
        assertTrue(rust.activated.isEmpty())
    }
}
