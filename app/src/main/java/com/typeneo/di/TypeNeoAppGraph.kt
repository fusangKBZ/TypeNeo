package com.typeneo.di

import android.content.Context
import android.util.Log
import com.typeneo.ai.AndroidKeystoreCredentialVault
import com.typeneo.ai.ByokGateway
import com.typeneo.ai.ByokStateStore
import com.typeneo.ai.CredentialVault
import com.typeneo.ai.FileByokStateStore
import com.typeneo.ai.FileLegacyRevocationStore
import com.typeneo.ai.LegacyRevocationStore
import com.typeneo.contracts.ActiveRestoreRecord
import com.typeneo.contracts.BackupCoordinatorPort
import com.typeneo.contracts.BackupRestoreMode
import com.typeneo.contracts.BackupResult
import com.typeneo.contracts.ClipboardStorePort
import com.typeneo.contracts.PhraseStorePort
import com.typeneo.contracts.PrefStorePort
import com.typeneo.ime.host.ImeCoreEngineBridge
import com.typeneo.ime.host.NoOpImeCoreEngineBridge
import com.typeneo.ime.host.UniffiImeCoreEngineBridge
import com.typeneo.settings.InMemoryPersonalDictRepository
import com.typeneo.settings.PersonalDictRepository
import com.typeneo.settings.SettingsDependencies
import com.typeneo.storage.FileClipboardStore
import com.typeneo.storage.FilePhraseStore
import uniffi.rust_ime_core.TypeNeoCore
import java.io.File

/**
 * Process-wide persistent dependency graph shared between [com.typeneo.ime.host.TypeNeoImeService]
 * and [com.typeneo.settings.SettingsActivity].
 *
 * Ensures single-writer ownership over `SharedPreferences`, `filesDir/storage/`, Android Keystore
 * vault, Rust `TypeNeoCore`, and `BackupCoordinator` across the entire `:ime` process.
 */
class TypeNeoAppGraph private constructor(appContext: Context) {

    val storageDir: File = File(appContext.filesDir, "storage").apply { mkdirs() }
    val dataDir: File = File(appContext.filesDir, "typeneo_data").apply { mkdirs() }

    val prefStore: PrefStorePort = SharedPreferencesPrefStore(appContext)
    val phraseStore: PhraseStorePort = FilePhraseStore(storageDir)
    val clipboardStore: ClipboardStorePort = FileClipboardStore(storageDir)

    val credentialVault: CredentialVault = AndroidKeystoreCredentialVault(storageDir)
    val revocationStore: LegacyRevocationStore =
        FileLegacyRevocationStore(File(storageDir, "legacy_revocations.json"))
    val byokStateStore: ByokStateStore =
        FileByokStateStore(File(storageDir, "byok_state.json"))

    val byokGateway: ByokGateway = ByokGateway(
        vault = credentialVault,
        prefsProvider = { prefStore.prefs.value },
        legacyRevocationStore = revocationStore,
        stateStore = byokStateStore,
    )

    val rustCore: TypeNeoCore? = runCatching {
        openRustCore(appContext, dataDir)
    }.onFailure { t ->
        Log.e("TypeNeo", "Failed to initialize Rust TypeNeoCore; falling back to NoOp", t)
    }.getOrNull()

    val engineBridge: ImeCoreEngineBridge = rustCore?.let { UniffiImeCoreEngineBridge(it) }
        ?: NoOpImeCoreEngineBridge()

    val backupCoordinator: BackupCoordinatorPort = if (rustCore != null) {
        BackupCoordinator(
            rustBridge = UniFFIRustBackupBridge(rustCore),
            phraseStore = phraseStore,
            activeRestoreFile = File(dataDir, "active_restore.json"),
        )
    } else {
        UnavailableBackupCoordinator
    }

    val dictRepository: PersonalDictRepository = InMemoryPersonalDictRepository()

    init {
        runCatching { backupCoordinator.reconcileOnStartup() }
            .onFailure { t -> Log.w("TypeNeo", "Startup restore reconciliation failed", t) }
    }

    companion object {
        @Volatile
        private var instance: TypeNeoAppGraph? = null

        fun get(context: Context): TypeNeoAppGraph {
            instance?.let { return it }
            return synchronized(this) {
                instance ?: TypeNeoAppGraph(context.applicationContext ?: context).also {
                    instance = it
                }
            }
        }

        /**
         * Installs shared persistent dependencies into [SettingsDependencies] unless a test
         * has already called [SettingsDependencies.install].
         */
        fun ensureSettingsInstalled(context: Context) {
            if (SettingsDependencies.isExplicitlyInstalled) return
            val graph = get(context)
            SettingsDependencies.install(
                prefStore = graph.prefStore,
                byokGateway = graph.byokGateway,
                dictRepository = graph.dictRepository,
                backupCoordinator = graph.backupCoordinator,
            )
        }

        private fun openRustCore(appContext: Context, dataDir: File): TypeNeoCore {
            System.setProperty("uniffi.component.rust_ime_core.libraryOverride", "rust_ime_core")
            val assetFiles = listOf("asset_manifest.json", "core.tndat1", "lm.tngm1", "en_whitelist.tnenw1")
            val coreDir = File(appContext.filesDir, "core_assets").apply { mkdirs() }
            val stampFile = File(coreDir, ".manifest_stamp")
            val manifestBytes = appContext.assets.open("core_assets/asset_manifest.json").use { it.readBytes() }
            val manifestStamp = manifestBytes.contentHashCode().toString() + ":" + manifestBytes.size

            val upToDate = stampFile.isFile &&
                runCatching { stampFile.readText(Charsets.UTF_8) }.getOrNull() == manifestStamp &&
                assetFiles.all { name ->
                    val f = File(coreDir, name)
                    f.isFile && f.length() > 0L
                }

            if (!upToDate) {
                val buf = ByteArray(64 * 1024)
                for (name in assetFiles) {
                    val outFile = File(coreDir, name)
                    val tmpFile = File(coreDir, "$name.tmp")
                    appContext.assets.open("core_assets/$name").use { input ->
                        tmpFile.outputStream().use { output ->
                            while (true) {
                                val read = input.read(buf)
                                if (read <= 0) break
                                output.write(buf, 0, read)
                            }
                            output.flush()
                        }
                    }
                    if (outFile.exists()) outFile.delete()
                    check(tmpFile.renameTo(outFile)) { "Failed to rename $tmpFile -> $outFile" }
                }
                stampFile.writeText(manifestStamp, Charsets.UTF_8)
            }

            val manifestFile = File(coreDir, "asset_manifest.json")
            val activeRestore = File(dataDir, "active_restore.json").takeIf { it.isFile }?.absolutePath
            val core = TypeNeoCore(
                dataDir = dataDir.absolutePath,
                coreManifestPath = manifestFile.absolutePath,
                activeRestoreJsonPath = activeRestore,
            )
            Log.i("TypeNeo", "Loaded Rust TypeNeoCore from ${manifestFile.absolutePath} (extracted=${!upToDate})")
            return core
        }
    }
}

private object UnavailableBackupCoordinator : BackupCoordinatorPort {
    override suspend fun exportTnbak(passphrase: String, dstPath: String): BackupResult =
        BackupResult.Failed("Rust 核心引擎不可用，无法导出备份")

    override suspend fun restoreTnbak(
        srcPath: String,
        passphrase: String,
        mode: BackupRestoreMode,
        importTouchCalib: Boolean,
    ): BackupResult = BackupResult.Failed("Rust 核心引擎不可用，无法恢复备份")

    override fun reconcileOnStartup(): ActiveRestoreRecord? = null
}
