package com.typeneo.di

import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.os.IBinder
import android.util.Log
import com.typeneo.ai.AiTextClient
import com.typeneo.ai.AidlAiWorkerServiceAdapter
import com.typeneo.ai.AiWorkerServicePort
import com.typeneo.ai.AndroidAsrSessionTransport
import com.typeneo.ai.AndroidKeystoreCredentialVault
import com.typeneo.ai.AndroidSystemSpeechRecognizer
import com.typeneo.ai.AsrRouter
import com.typeneo.ai.ByokGateway
import com.typeneo.ai.ByokStateStore
import com.typeneo.ai.CredentialVault
import com.typeneo.ai.FileByokStateStore
import com.typeneo.ai.FileLegacyRevocationStore
import com.typeneo.ai.LegacyRevocationStore
import com.typeneo.ai.PrivacySanitizer
import com.typeneo.ai.gateway.AiGatewayRoutingStore
import com.typeneo.contracts.ActiveRestoreRecord
import com.typeneo.contracts.AiScene
import com.typeneo.contracts.AsrScopeTag
import com.typeneo.contracts.BackupCoordinatorPort
import com.typeneo.contracts.BackupRestoreMode
import com.typeneo.contracts.BackupResult
import com.typeneo.contracts.ClipboardStorePort
import com.typeneo.contracts.PhraseStorePort
import com.typeneo.contracts.PrefStorePort
import com.typeneo.contracts.RouteBinding
import com.typeneo.contracts.TypeNeoPrefs
import com.typeneo.contracts.worker.IAiWorkerService
import com.typeneo.dict.HanziXiaoheEncoder
import com.typeneo.dict.LocalEcoScanner
import com.typeneo.dict.LocalEcoSyncCoordinator
import com.typeneo.dict.RustLocalEcoLexiconSink
import com.typeneo.dict.RustPersonalDictRepository
import com.typeneo.ime.host.ImeCoreEngineBridge
import com.typeneo.ime.host.NoOpImeCoreEngineBridge
import com.typeneo.ime.host.UniffiImeCoreEngineBridge
import com.typeneo.settings.InMemoryPersonalDictRepository
import com.typeneo.settings.PersonalDictRepository
import com.typeneo.settings.SettingsDependencies
import com.typeneo.storage.FileClipboardStore
import com.typeneo.storage.FilePhraseStore
import com.typeneo.worker.AiWorkerService
import com.typeneo.worker.ModelDownloader
import com.typeneo.worker.ModelPackKind
import com.typeneo.worker.ModelPackRegistry
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.launch
import uniffi.rust_ime_core.AsrEngineScope
import uniffi.rust_ime_core.TypeNeoCore
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.Future
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Pure-Kotlin ASR hotword gate enforcing user preference toggles and `LOCAL_ONLY` contacts isolation.
 */
fun filterHotwordsForScope(
    prefs: TypeNeoPrefs,
    scope: AsrScopeTag,
    rustHotwordsProvider: (AsrScopeTag, Int) -> List<String>,
    ecoCoordinator: LocalEcoSyncCoordinator,
    limit: Int = 64,
): List<String> {
    if (limit <= 0) return emptyList()
    if (scope == AsrScopeTag.OFFLINE_SENSEVOICE && !prefs.hotwordToOfflineAsrOn) {
        return emptyList()
    }
    if (scope == AsrScopeTag.CLOUD_ASR && !prefs.hotwordToCloudAsrOn) {
        return emptyList()
    }
    val merged = LinkedHashSet<String>()
    val rustWords = runCatching { rustHotwordsProvider(scope, limit) }.getOrDefault(emptyList())
    for (w in rustWords) {
        val t = w.trim()
        if (t.isNotEmpty()) merged.add(t)
        if (merged.size >= limit) return merged.toList()
    }
    val ecoWords = ecoCoordinator.getHotwordsForScope(scope)
    for (w in ecoWords) {
        val t = w.trim()
        if (t.isNotEmpty()) merged.add(t)
        if (merged.size >= limit) break
    }
    return merged.toList()
}

/**
 * Non-blocking binder client for `:ai_worker` (`IAiWorkerService`).
 * Never blocks the caller or main thread waiting for service binding.
 */
class AiWorkerBinderClient(
    private val appContext: Context,
) {
    private val reclaimExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "typeneo-worker-reclaim").apply { isDaemon = true }
    }
    private val bindingRequested = AtomicBoolean(false)

    @Volatile
    private var rawService: IAiWorkerService? = null

    @Volatile
    private var servicePort: AiWorkerServicePort? = null

    private val connection = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName?, service: IBinder?) {
            val proxy = IAiWorkerService.Stub.asInterface(service)
            rawService = proxy
            servicePort = proxy?.let { AidlAiWorkerServiceAdapter(it) }
            Log.i("TypeNeo", "Connected to :ai_worker service")
        }

        override fun onServiceDisconnected(name: ComponentName?) {
            rawService = null
            servicePort = null
            bindingRequested.set(false)
            Log.w("TypeNeo", ":ai_worker service disconnected")
        }
    }

    fun getServicePortOrBind(): AiWorkerServicePort? {
        servicePort?.let { return it }
        if (bindingRequested.compareAndSet(false, true)) {
            runCatching {
                val intent = Intent(appContext, AiWorkerService::class.java)
                val bound = appContext.bindService(intent, connection, Context.BIND_AUTO_CREATE)
                if (!bound) {
                    bindingRequested.set(false)
                }
            }.onFailure {
                bindingRequested.set(false)
            }
        }
        return servicePort
    }

    fun reclaim() {
        val current = rawService
        rawService = null
        servicePort = null
        val wasBound = bindingRequested.getAndSet(false)
        reclaimExecutor.execute {
            runCatching { current?.shutdownNow() }
            if (wasBound) {
                runCatching { appContext.unbindService(connection) }
            }
        }
    }
}

/**
 * Process-wide persistent dependency graph shared between [com.typeneo.ime.host.TypeNeoImeService]
 * and [com.typeneo.settings.SettingsActivity].
 *
 * Ensures single-writer ownership over `SharedPreferences`, `filesDir/storage/`, Android Keystore
 * vault, Rust `TypeNeoCore`, `BackupCoordinator`, `:ai_worker` binder, and `AsrRouter`.
 */
class TypeNeoAppGraph private constructor(appContext: Context) {

    private val appCtx: Context = appContext.applicationContext ?: appContext
    private val graphScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val rerankModelExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "typeneo-rerank-loader").apply { isDaemon = true }
    }
    private val rerankLoadLock = Any()

    @Volatile
    var neuralRerankLoaded: Boolean = false
        private set

    val storageDir: File = File(appCtx.filesDir, "storage").apply { mkdirs() }
    val dataDir: File = File(appCtx.filesDir, "typeneo_data").apply { mkdirs() }
    val modelsDir: File = File(appCtx.filesDir, "models").apply { mkdirs() }
    val shardsDir: File = File(appCtx.filesDir, "shards").apply { mkdirs() }

    val hanziXiaoheEncoder: HanziXiaoheEncoder by lazy { HanziXiaoheEncoder.fromAssets(appCtx) }

    val prefStore: PrefStorePort = SharedPreferencesPrefStore(appCtx)
    val extraPrefsStore: com.typeneo.settings.ExtraImePrefsStore =
        com.typeneo.settings.ExtraImePrefsStore.fromContext(appCtx, dataDir)
    val phraseStore: PhraseStorePort = FilePhraseStore(storageDir)
    val clipboardStore: ClipboardStorePort = FileClipboardStore(storageDir)
    val rewriteStyleStore: com.typeneo.settings.RewriteStyleStorePort =
        com.typeneo.settings.FileRewriteStyleStore(File(storageDir, "rewrite_styles.json"))
    val aiGatewayRoutingStore: AiGatewayRoutingStore =
        AiGatewayRoutingStore(File(storageDir, AiGatewayRoutingStore.FILE_NAME))

    val modelPackRegistry: ModelPackRegistry = ModelPackRegistry(modelsDir)
    val modelDownloader: ModelDownloader = ModelDownloader(modelPackRegistry)

    val credentialVault: CredentialVault = AndroidKeystoreCredentialVault(storageDir)
    val revocationStore: LegacyRevocationStore =
        FileLegacyRevocationStore(File(storageDir, "legacy_revocations.json"))
    val byokStateStore: ByokStateStore =
        FileByokStateStore(File(storageDir, "byok_state.json"))

    val byokGateway: ByokGateway = ByokGateway(
        vault = credentialVault,
        prefsProvider = { prefStore.prefs.value },
        offlinePackReadyProvider = { scene ->
            prefStore.prefs.value.workerEnabled && when (scene) {
                AiScene.ONLINE_ASR -> modelPackRegistry.isKindReady(ModelPackKind.OFFLINE_ASR)
                AiScene.THINK_REWRITE_ASK, AiScene.VOICE_POST_PROCESS ->
                    modelPackRegistry.isKindReady(ModelPackKind.OFFLINE_SLM)
            }
        },
        legacyRevocationStore = revocationStore,
        stateStore = byokStateStore,
        defaultAsrBinding = RouteBinding.SystemNativeAsr,
    )

    val privacySanitizer: PrivacySanitizer = PrivacySanitizer()
    val aiTextClient: AiTextClient = AiTextClient(
        gateway = byokGateway,
        sanitizer = privacySanitizer,
        rewritePromptResolver = { id -> rewriteStyleStore.findById(id)?.promptInstruction },
        routingStore = aiGatewayRoutingStore,
    )

    val aiWorkerClient: AiWorkerBinderClient = AiWorkerBinderClient(appContext)
    val asrTransport: AndroidAsrSessionTransport = AndroidAsrSessionTransport(
        gateway = byokGateway,
        workerProvider = { aiWorkerClient.getServicePortOrBind() },
        systemRecognizerFactory = { AndroidSystemSpeechRecognizer(appContext) },
        asrModelOverrideProvider = { providerId ->
            val primary = byokGateway.getBinding(AiScene.ONLINE_ASR) as? RouteBinding.Provider
            if (primary?.providerId == providerId) {
                aiGatewayRoutingStore.getPrimaryModelOverride(AiScene.ONLINE_ASR)
            } else {
                null
            }
        },
        fallbackAsrModelOverrideProvider = { providerId ->
            aiGatewayRoutingStore.getFallback(AiScene.ONLINE_ASR)
                ?.takeIf { it.providerId == providerId }
                ?.modelId
        },
    )
    val asrRouter: AsrRouter = AsrRouter(
        gateway = byokGateway,
        aiTextClient = aiTextClient,
        sanitizer = privacySanitizer,
        transport = asrTransport,
        prefsProvider = { prefStore.prefs.value },
        offlinePackReadyProvider = {
            prefStore.prefs.value.workerEnabled && modelPackRegistry.isKindReady(ModelPackKind.OFFLINE_ASR)
        },
        explicitFallbackTargetProvider = { failedId ->
            val fb = aiGatewayRoutingStore.getFallback(AiScene.ONLINE_ASR)
            when {
                fb?.providerId == AiGatewayRoutingStore.OFFLINE_ASR_FALLBACK_PROVIDER_ID -> {
                    if (prefStore.prefs.value.workerEnabled && modelPackRegistry.isKindReady(ModelPackKind.OFFLINE_ASR)) {
                        AsrScopeTag.OFFLINE_SENSEVOICE to null
                    } else {
                        null
                    }
                }
                fb != null && fb.providerId.isNotBlank() && fb.providerId != failedId -> {
                    AsrScopeTag.CLOUD_ASR to fb.providerId
                }
                else -> null
            }
        },
        bufferedPcmProvider = { txnId, capId -> asrTransport.getBufferedPcm(txnId, capId) },
    )

    val rustCore: TypeNeoCore? = runCatching {
        openRustCore(appContext, dataDir)
    }.onFailure { t ->
        Log.e("TypeNeo", "Failed to initialize Rust TypeNeoCore; falling back to NoOp", t)
    }.getOrNull()

    val localEcoSyncCoordinator: LocalEcoSyncCoordinator = LocalEcoSyncCoordinator(
        scanner = LocalEcoScanner.fromContext(appCtx),
        sink = RustLocalEcoLexiconSink(
            rustCore = rustCore,
            shardsDir = shardsDir,
            encoder = hanziXiaoheEncoder,
            cacheDir = appCtx.cacheDir,
        ),
    )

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

    val dictRepository: PersonalDictRepository = if (rustCore != null) {
        RustPersonalDictRepository(
            rustCore = rustCore,
            shardsDir = shardsDir,
            encoder = hanziXiaoheEncoder,
            onClearContacts = { localEcoSyncCoordinator.clearContacts() },
            onClearApps = { localEcoSyncCoordinator.clearApps() },
        )
    } else {
        InMemoryPersonalDictRepository()
    }

    val dailyHotwordsUpdater: com.typeneo.dict.DailyHotwordsUpdater by lazy {
        com.typeneo.dict.DailyHotwordsUpdater(
            prefsStore = extraPrefsStore,
            encoder = hanziXiaoheEncoder,
            dictRepositoryProvider = { dictRepository as? RustPersonalDictRepository },
        )
    }

    val meetingRecorderController: com.typeneo.ime.meeting.MeetingRecorderController by lazy {
        com.typeneo.ime.meeting.MeetingRecorderController(
            context = appCtx,
            byokGateway = byokGateway,
            asrTransport = asrTransport,
            aiTextClient = aiTextClient,
            onRecordingStateChanged = { active ->
                meetingFloatController.setRecordingState(active)
            },
        )
    }

    val meetingOverlayPanel: com.typeneo.ime.meeting.MeetingOverlayPanel by lazy {
        com.typeneo.ime.meeting.MeetingOverlayPanel(
            context = appCtx,
            controller = meetingRecorderController,
            onMinimize = { syncMeetingFloatCapsule(suppressForSensitiveInput = false) },
        )
    }

    val meetingFloatController: com.typeneo.ime.capsule.FloatCapsuleController by lazy {
        com.typeneo.ime.capsule.FloatCapsuleController(
            prefStore = prefStore,
            permissionProxy = com.typeneo.ime.host.PermissionProxyActivity.AndroidPermissionProxy(appCtx),
            overlayHost = com.typeneo.ime.capsule.AndroidFloatOverlayHost(appCtx),
            onCapsuleClick = { meetingOverlayPanel.toggle() },
        )
    }

    fun syncMeetingFloatCapsule(suppressForSensitiveInput: Boolean = false) {
        meetingFloatController.sync(suppressForSensitiveInput = suppressForSensitiveInput)
    }

    init {
        runCatching { backupCoordinator.reconcileOnStartup() }
            .onFailure { t -> Log.w("TypeNeo", "Startup restore reconciliation failed", t) }
        graphScope.launch {
            prefStore.prefs
                .map { it.neuralRerankOn }
                .distinctUntilChanged()
                .collect { enabled ->
                    syncNeuralRerankModel(enabled)
                }
        }
    }

    /**
     * Schedules P3.5 neural rerank model loading/unloading on a dedicated background thread.
     */
    fun syncNeuralRerankModel(enabled: Boolean): Future<Boolean> {
        return rerankModelExecutor.submit<Boolean> {
            syncNeuralRerankModelBlocking(enabled)
        }
    }

    /**
     * Synchronously extracts (if bundled in APK assets) and loads or unloads the P3.5 rerank model.
     * Safe to call from tests or background threads; never throws on missing model packs.
     */
    fun syncNeuralRerankModelBlocking(enabled: Boolean): Boolean = synchronized(rerankLoadLock) {
        val core = rustCore ?: return@synchronized false
        if (!enabled) {
            if (neuralRerankLoaded) {
                runCatching { core.unloadRerankModel() }
                neuralRerankLoaded = false
                Log.i("TypeNeo", "Unloaded neural rerank model")
            }
            return@synchronized false
        }
        if (neuralRerankLoaded) {
            return@synchronized true
        }

        return@synchronized runCatching {
            val manifestFile = ensureBundledRerankExtracted()
                ?: File(modelsDir, "rerank_v4_2m/rerank_manifest.json").takeIf { it.isFile }
                ?: File(modelsDir, "rerank_v3_b2/rerank_manifest.json").takeIf { it.isFile }
                ?: File(modelsDir, "rerank_v2_fusion/rerank_manifest.json").takeIf { it.isFile }
            if (manifestFile == null) {
                neuralRerankLoaded = false
                Log.w("TypeNeo", "Neural rerank pack not found; staying on pure L1 first-pass")
                return@runCatching false
            }
            val t0 = System.nanoTime()
            core.loadRerankModel(manifestFile.absolutePath)
            val elapsedMs = (System.nanoTime() - t0) / 1_000_000.0
            neuralRerankLoaded = true
            val tag = when (manifestFile.parentFile?.name) {
                "rerank_v4_2m" -> "v4_2m"
                "rerank_v3_b2" -> "v3_b2"
                else -> "legacy"
            }
            Log.i(
                "TypeNeo",
                "Loaded neural rerank model ($tag) from ${manifestFile.absolutePath} in ${"%.2f".format(elapsedMs)}ms",
            )
            true
        }.onFailure { t ->
            neuralRerankLoaded = false
            Log.w("TypeNeo", "Failed to load neural rerank model; falling back to L1", t)
        }.getOrDefault(false)
    }

    private fun ensureBundledRerankExtracted(): File? {
        val bundledFiles = listOf(
            "rerank_v4_2m/rerank_int8.onnx",
            "rerank_v4_2m/char_vocab.json",
            "rerank_v4_2m/rerank_manifest.json",
        )
        val manifestBytes = runCatching {
            appCtx.assets.open("models/rerank_v4_2m/rerank_manifest.json").use { it.readBytes() }
        }.getOrNull() ?: return null

        val stampFile = File(modelsDir, ".v4_2m_manifest_stamp")
        val stamp = manifestBytes.contentHashCode().toString() + ":" + manifestBytes.size
        val upToDate = stampFile.isFile &&
            runCatching { stampFile.readText(Charsets.UTF_8) }.getOrNull() == stamp &&
            bundledFiles.all { rel ->
                val f = File(modelsDir, rel)
                f.isFile && f.length() > 0L
            }

        if (!upToDate) {
            val buf = ByteArray(64 * 1024)
            for (rel in bundledFiles) {
                val outFile = File(modelsDir, rel)
                outFile.parentFile?.mkdirs()
                val tmpFile = File(outFile.parentFile, "${outFile.name}.tmp")
                appCtx.assets.open("models/$rel").use { input ->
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
            stampFile.writeText(stamp, Charsets.UTF_8)
            // Remove stale v3/v2 extracted directories so device storage stays lean.
            runCatching { File(modelsDir, "rerank_v3_b2").deleteRecursively() }
            runCatching { File(modelsDir, "rerank_v2_500k").deleteRecursively() }
            runCatching { File(modelsDir, "rerank_v2_fusion").deleteRecursively() }
            runCatching { File(modelsDir, ".v3_b2_manifest_stamp").delete() }
            runCatching { File(modelsDir, ".p35_manifest_stamp").delete() }
        }
        return File(modelsDir, "rerank_v4_2m/rerank_manifest.json")
    }

    /**
     * Propagates Android system memory pressure to Rust core & `:ai_worker` under `rerankLoadLock`.
     */
    fun onMemoryPressure(level: Int) = synchronized(rerankLoadLock) {
        val clamped = level.coerceIn(0, 255)
        runCatching { rustCore?.onMemoryPressure(clamped.toUByte()) }
        if (clamped >= 2) {
            neuralRerankLoaded = false
            reclaimWorker()
        }
        Log.i("TypeNeo", "Memory pressure level=$clamped applied (rerankLoaded=$neuralRerankLoaded)")
    }

    /**
     * Reloads P3.5 neural rerank model on a background thread if user preference is ON
     * but the model was previously unloaded under memory pressure (`level >= 2`).
     */
    fun ensureNeuralRerankLoadedIfEnabled() {
        if (prefStore.prefs.value.neuralRerankOn && !neuralRerankLoaded) {
            syncNeuralRerankModel(true)
        }
    }

    fun hotwordsForAsrScope(scope: AsrScopeTag, limit: Int = 64): List<String> {
        return filterHotwordsForScope(
            prefs = prefStore.prefs.value,
            scope = scope,
            rustHotwordsProvider = { s, max ->
                val rustScope = when (s) {
                    AsrScopeTag.OFFLINE_SENSEVOICE -> AsrEngineScope.OFFLINE_SENSE_VOICE
                    AsrScopeTag.CLOUD_ASR -> AsrEngineScope.CLOUD_ASR
                    AsrScopeTag.SYSTEM_ASR -> AsrEngineScope.SYSTEM_ASR
                }
                rustCore?.exportHotwords(rustScope, max.toUInt()).orEmpty()
            },
            ecoCoordinator = localEcoSyncCoordinator,
            limit = limit,
        )
    }

    fun reclaimWorker() {
        aiWorkerClient.reclaim()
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
                workerReclaimAction = { graph.reclaimWorker() },
                modelPackRegistry = graph.modelPackRegistry,
                modelDownloader = graph.modelDownloader,
                rewriteStyleStore = graph.rewriteStyleStore,
                extraPrefsStore = graph.extraPrefsStore,
                aiGatewayRoutingStore = graph.aiGatewayRoutingStore,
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
