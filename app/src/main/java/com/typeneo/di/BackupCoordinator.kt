package com.typeneo.di

import com.typeneo.contracts.ActiveRestoreRecord
import com.typeneo.contracts.BackupCoordinatorPort
import com.typeneo.contracts.BackupRestoreMode
import com.typeneo.contracts.BackupResult
import com.typeneo.contracts.PhraseStorePort
import com.typeneo.contracts.RestoreRecordState
import java.io.File
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.util.UUID
import org.json.JSONObject
import uniffi.rust_ime_core.ExportSnapshotHandle
import uniffi.rust_ime_core.RestoreMode
import uniffi.rust_ime_core.RestoreStageResult
import uniffi.rust_ime_core.TypeNeoCore

/** JVM-testable bridge abstracting Rust `TypeNeoCore` backup & two-phase restore methods. */
interface RustBackupBridge {
    interface SnapshotToken {
        val snapshotTsMs: Long
        fun release()
    }

    data class StagedRestore(
        val restoreId: String,
        val rustGen: Long,
        val pendingPhrasesJson: String,
        val schemaVersion: Int,
    )

    fun acquireExportSnapshot(): SnapshotToken
    fun exportTnbakFromSnapshot(
        snapshot: SnapshotToken,
        passphrase: String,
        phrasesJson: String,
        dstPath: String,
    )

    fun prepareRestoreTnbak(
        restoreId: String,
        srcPath: String,
        passphrase: String,
        mode: BackupRestoreMode,
        importTouchCalib: Boolean,
    ): StagedRestore

    fun activateRestoreGeneration(restoreId: String, rustGen: Long)
    fun discardRestoreStaging(restoreId: String)
}

/** Production UniFFI adapter delegating to `uniffi.rust_ime_core.TypeNeoCore`. */
class UniFFIRustBackupBridge(
    private val core: TypeNeoCore,
) : RustBackupBridge {

    private class HandleToken(val handle: ExportSnapshotHandle) : RustBackupBridge.SnapshotToken {
        override val snapshotTsMs: Long get() = handle.snapshotTsMs().toLong()
        override fun release() = handle.release()
    }

    override fun acquireExportSnapshot(): RustBackupBridge.SnapshotToken =
        HandleToken(core.acquireExportSnapshot())

    override fun exportTnbakFromSnapshot(
        snapshot: RustBackupBridge.SnapshotToken,
        passphrase: String,
        phrasesJson: String,
        dstPath: String,
    ) {
        require(snapshot is HandleToken) { "Unexpected SnapshotToken type: ${snapshot::class.java}" }
        core.exportTnbakFromSnapshot(snapshot.handle, passphrase, phrasesJson, dstPath)
    }

    override fun prepareRestoreTnbak(
        restoreId: String,
        srcPath: String,
        passphrase: String,
        mode: BackupRestoreMode,
        importTouchCalib: Boolean,
    ): RustBackupBridge.StagedRestore {
        val rustMode = when (mode) {
            BackupRestoreMode.MERGE -> RestoreMode.MERGE
            BackupRestoreMode.OVERWRITE -> RestoreMode.OVERWRITE
        }
        val res: RestoreStageResult = core.prepareRestoreTnbak(
            restoreId = restoreId,
            srcPath = srcPath,
            passphrase = passphrase,
            mode = rustMode,
            importTouchCalib = importTouchCalib,
        )
        return RustBackupBridge.StagedRestore(
            restoreId = res.restoreId,
            rustGen = res.rustGen.toLong(),
            pendingPhrasesJson = res.pendingPhrasesJson,
            schemaVersion = res.schemaVersion.toInt(),
        )
    }

    override fun activateRestoreGeneration(restoreId: String, rustGen: Long) {
        core.activateRestoreGeneration(restoreId, rustGen.toULong())
    }

    override fun discardRestoreStaging(restoreId: String) {
        core.discardRestoreStaging(restoreId)
    }
}

/**
 * Single-commit-point cross-store backup/restore coordinator implementing C-6 `BackupCoordinatorPort`.
 *
 * Protocol:
 * - Export: holds `PhraseStore.withReadSnapshotLock` and `RustBackupBridge.acquireExportSnapshot()`
 *   simultaneously so both stores reflect the exact same logical point in time.
 * - Restore:
 *   1. Allocate unique `restoreId`;
 *   2. Stage both Rust personal DB and `PhraseStore` (keeping old generation active);
 *   3. Atomically write `active_restore.json` with `state = COMMITTED` (single commit point);
 *   4. Activate both generations idempotently.
 * - Crash before step 3: `reconcileOnStartup()` discards orphan staging and reads old generation.
 * - Crash after step 3: `reconcileOnStartup()` replays activation from `active_restore.json`.
 */
class BackupCoordinator(
    private val rustBridge: RustBackupBridge,
    private val phraseStore: PhraseStorePort,
    private val activeRestoreFile: File,
    private val clockEpochMs: () -> Long = { System.currentTimeMillis() },
) : BackupCoordinatorPort {

    private val opLock = Any()

    override suspend fun exportTnbak(passphrase: String, dstPath: String): BackupResult = synchronized(opLock) {
        if (passphrase.isEmpty()) {
            return BackupResult.Failed("Backup passphrase must not be empty")
        }
        return try {
            phraseStore.withReadSnapshotLock { phrasesJson ->
                val snapshot = rustBridge.acquireExportSnapshot()
                try {
                    rustBridge.exportTnbakFromSnapshot(snapshot, passphrase, phrasesJson, dstPath)
                } finally {
                    snapshot.release()
                }
            }
            BackupResult.Success(restoreId = null, summary = "Exported .tnbak snapshot to $dstPath")
        } catch (e: Throwable) {
            BackupResult.Failed("Export failed: ${e.message ?: e::class.java.simpleName}")
        }
    }

    override suspend fun restoreTnbak(
        srcPath: String,
        passphrase: String,
        mode: BackupRestoreMode,
        importTouchCalib: Boolean,
    ): BackupResult = synchronized(opLock) {
        if (passphrase.isEmpty()) {
            return BackupResult.Failed("Backup passphrase must not be empty")
        }
        val restoreId = UUID.randomUUID().toString()
        var rustStaged = false
        var phraseStaged = false
        var committed = false
        return try {
            // Phase 1: Prepare both stores independently (old generation stays active)
            val rustStage = rustBridge.prepareRestoreTnbak(
                restoreId = restoreId,
                srcPath = srcPath,
                passphrase = passphrase,
                mode = mode,
                importTouchCalib = importTouchCalib,
            )
            rustStaged = true

            val phraseGen = phraseStore.prepareRestoreStage(
                restoreId = restoreId,
                phrasesJson = rustStage.pendingPhrasesJson,
                overwrite = (mode == BackupRestoreMode.OVERWRITE),
            )
            phraseStaged = true

            // Phase 2: Atomic single commit point (active_restore.json -> COMMITTED)
            val record = ActiveRestoreRecord(
                restoreId = restoreId,
                rustGen = rustStage.rustGen,
                phraseGen = phraseGen,
                state = RestoreRecordState.COMMITTED,
                committedAtEpochMs = clockEpochMs(),
            )
            writeRecordAtomic(record)
            committed = true

            // Phase 3: Activate both committed generations
            rustBridge.activateRestoreGeneration(record.restoreId, record.rustGen)
            phraseStore.activateGeneration(record.restoreId, record.phraseGen)

            BackupResult.Success(
                restoreId = restoreId,
                summary = "Restored generation rust=${record.rustGen}, phrase=${record.phraseGen} ($mode)",
            )
        } catch (e: Throwable) {
            if (!committed) {
                if (rustStaged) runCatching { rustBridge.discardRestoreStaging(restoreId) }
                if (phraseStaged) runCatching { phraseStore.discardStage(restoreId) }
            }
            BackupResult.Failed("Restore failed (committed=$committed): ${e.message ?: e::class.java.simpleName}")
        }
    }

    override fun reconcileOnStartup(): ActiveRestoreRecord? = synchronized(opLock) {
        if (!activeRestoreFile.isFile) {
            return null
        }
        val record = try {
            readRecord(activeRestoreFile)
        } catch (_: Throwable) {
            // Corrupt pointer file: safely drop it so stores continue on last active generation.
            runCatching { activeRestoreFile.delete() }
            return null
        }
        return when (record.state) {
            RestoreRecordState.COMMITTED -> {
                // Idempotently complete activation on both stores (never double-merges).
                rustBridge.activateRestoreGeneration(record.restoreId, record.rustGen)
                phraseStore.activateGeneration(record.restoreId, record.phraseGen)
                record
            }

            RestoreRecordState.PREPARING -> {
                runCatching { rustBridge.discardRestoreStaging(record.restoreId) }
                runCatching { phraseStore.discardStage(record.restoreId) }
                runCatching { activeRestoreFile.delete() }
                null
            }
        }
    }

    private fun writeRecordAtomic(record: ActiveRestoreRecord) {
        val parent = activeRestoreFile.parentFile
        if (parent != null && !parent.exists()) {
            parent.mkdirs()
        }
        val tmpFile = File(activeRestoreFile.parentFile ?: File("."), "${activeRestoreFile.name}.tmp")
        val json = JSONObject()
            .put("restore_id", record.restoreId)
            .put("rust_gen", record.rustGen)
            .put("phrase_gen", record.phraseGen)
            .put("state", record.state.name)
            .put("committed_at_epoch_ms", record.committedAtEpochMs)
            .toString()
        tmpFile.writeText(json, Charsets.UTF_8)
        try {
            Files.move(
                tmpFile.toPath(),
                activeRestoreFile.toPath(),
                StandardCopyOption.REPLACE_EXISTING,
                StandardCopyOption.ATOMIC_MOVE,
            )
        } catch (_: AtomicMoveNotSupportedException) {
            Files.move(
                tmpFile.toPath(),
                activeRestoreFile.toPath(),
                StandardCopyOption.REPLACE_EXISTING,
            )
        }
    }

    private fun readRecord(file: File): ActiveRestoreRecord {
        val obj = JSONObject(file.readText(Charsets.UTF_8))
        return ActiveRestoreRecord(
            restoreId = obj.getString("restore_id"),
            rustGen = obj.getLong("rust_gen"),
            phraseGen = obj.getLong("phrase_gen"),
            state = RestoreRecordState.valueOf(obj.getString("state")),
            committedAtEpochMs = obj.getLong("committed_at_epoch_ms"),
        )
    }
}
