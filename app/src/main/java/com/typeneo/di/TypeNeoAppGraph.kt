package com.typeneo.di

import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.util.Log
import okhttp3.OkHttpClient
import java.util.concurrent.TimeUnit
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
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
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
    private val bindLock = Object()

    @Volatile
    private var rawService: IAiWorkerService? = null

    @Volatile
    private var servicePort: AiWorkerServicePort? = null

    private val connection = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName?, service: IBinder?) {
            val proxy = IAiWorkerService.Stub.asInterface(service)
            synchronized(bindLock) {
                rawService = proxy
                servicePort = proxy?.let { AidlAiWorkerServiceAdapter(it) }
                bindLock.notifyAll()
            }
            Log.i("TypeNeo", "Connected to :ai_worker service")
        }

        override fun onServiceDisconnected(name: ComponentName?) {
            synchronized(bindLock) {
                rawService = null
                servicePort = null
                bindingRequested.set(false)
                bindLock.notifyAll()
            }
            Log.w("TypeNeo", ":ai_worker service disconnected")
        }

        override fun onBindingDied(name: ComponentName?) {
            synchronized(bindLock) {
                rawService = null
                servicePort = null
                bindingRequested.set(false)
                bindLock.notifyAll()
            }
            Log.w("TypeNeo", ":ai_worker service binding died")
        }

        override fun onNullBinding(name: ComponentName?) {
            synchronized(bindLock) {
                rawService = null
                servicePort = null
                bindingRequested.set(false)
                bindLock.notifyAll()
            }
            Log.w("TypeNeo", ":ai_worker service returned null binding")
        }
    }

    fun getServicePortOrBind(): AiWorkerServicePort? {
        servicePort?.let { return it }
        if (bindingRequested.compareAndSet(false, true)) {
            runCatching {
                val intent = Intent(appContext, AiWorkerService::class.java)
                val bound = appContext.bindService(intent, connection, Context.BIND_AUTO_CREATE)
                if (!bound) {
                    synchronized(bindLock) {
                        bindingRequested.set(false)
                        bindLock.notifyAll()
                    }
                }
            }.onFailure {
                synchronized(bindLock) {
                    bindingRequested.set(false)
                    bindLock.notifyAll()
                }
            }
        }
        return servicePort
    }

    fun waitForServicePort(timeoutMs: Long = 1_500L): AiWorkerServicePort? {
        if (Looper.myLooper() == Looper.getMainLooper()) {
            return getServicePortOrBind()
        }
        servicePort?.let { return it }

        val shouldBind = synchronized(bindLock) {
            servicePort?.let { return it }
            bindingRequested.compareAndSet(false, true)
        }
        if (shouldBind) {
            val bound = runCatching {
                val intent = Intent(appContext, AiWorkerService::class.java)
                appContext.bindService(intent, connection, Context.BIND_AUTO_CREATE)
            }.getOrDefault(false)
            if (!bound) {
                synchronized(bindLock) {
                    bindingRequested.set(false)
                    bindLock.notifyAll()
                }
                return null
            }
        }

        val deadlineNanos = System.nanoTime() + timeoutMs.coerceAtLeast(0L) * 1_000_000L
        synchronized(bindLock) {
            while (servicePort == null && bindingRequested.get()) {
                val remainingMs = (deadlineNanos - System.nanoTime()) / 1_000_000L
                if (remainingMs <= 0L) break
                try {
                    bindLock.wait(remainingMs)
                } catch (_: InterruptedException) {
                    Thread.currentThread().interrupt()
                    break
                }
            }
            return servicePort
        }
    }

    fun reclaim() {
        val current: IAiWorkerService?
        val wasBound: Boolean
        synchronized(bindLock) {
            current = rawService
            rawService = null
            servicePort = null
            wasBound = bindingRequested.getAndSet(false)
            bindLock.notifyAll()
        }
        reclaimExecutor.execute {
            runCatching { current?.shutdownNow() }
            if (wasBound) {
                runCatching { appContext.unbindService(connection) }
            }
        }
    }

    /**
     * Releases idle offline ASR weights inside `:ai_worker` without tearing down active sessions.
     */
    fun releaseIdleAsrIfBound() {
        val current = synchronized(bindLock) { rawService } ?: return
        reclaimExecutor.execute {
            runCatching {
                val bundle = android.os.Bundle().apply {
                    putBoolean(com.typeneo.worker.AiWorkerEngine.CONFIG_RELEASE_IDLE_ASR, true)
                }
                current.pushWorkerConfig(bundle)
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
    private val idleRerankHandler = Handler(Looper.getMainLooper())
    private val idleRerankUnloadDelayMs = 4L * 60L * 1000L // 4 min idle after IME closes

    @Volatile
    private var imeVisible: Boolean = false

    private val idleRerankUnloadRunnable = Runnable {
        if (!imeVisible && neuralRerankLoaded) {
            rerankModelExecutor.execute {
                unloadRerankModelIfIdle()
            }
        }
    }

    private val idleLocalAsrUnloadRunnable = Runnable {
        if (!meetingRecorderController.isActivelyListening() &&
            !meetingRecorderController.state.value.isRecording
        ) {
            aiWorkerClient.releaseIdleAsrIfBound()
            releaseIdleLocalModelsIfInitialized()
        }
    }

    private val screenOffReceiver = object : android.content.BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: android.content.Intent?) {
            if (intent?.action != android.content.Intent.ACTION_SCREEN_OFF) return
            if (!imeVisible && neuralRerankLoaded) {
                idleRerankHandler.removeCallbacks(idleRerankUnloadRunnable)
                rerankModelExecutor.execute {
                    unloadRerankModelIfIdle()
                }
            }
            if (!meetingRecorderController.isActivelyListening() &&
                !meetingRecorderController.state.value.isRecording
            ) {
                idleRerankHandler.removeCallbacks(idleLocalAsrUnloadRunnable)
                aiWorkerClient.releaseIdleAsrIfBound()
                releaseIdleLocalModelsIfInitialized()
            }
        }
    }

    @Volatile
    private var streamingAsrInitialized: Boolean = false

    @Volatile
    private var speakerBackendInitialized: Boolean = false

    /**
     * Single shared OkHttp base client so BYOK probes, LLM streams, cloud ASR, and model downloads
     * reuse one ConnectionPool and Dispatcher instead of spawning redundant pools/threads.
     * Sub-components MUST use `.newBuilder()` and NEVER shut down this dispatcher.
     */
    val sharedOkHttpClient: OkHttpClient = OkHttpClient.Builder()
        .connectTimeout(12, TimeUnit.SECONDS)
        .readTimeout(30, TimeUnit.SECONDS)
        .writeTimeout(30, TimeUnit.SECONDS)
        .build()

    @Volatile
    var neuralRerankLoaded: Boolean = false
        private set

    @Volatile
    var neuralRerankStatusText: String = "未开启"
        private set

    private val _neuralRerankStatusFlow = MutableStateFlow("未开启")
    val neuralRerankStatusFlow: StateFlow<String> = _neuralRerankStatusFlow.asStateFlow()

    private fun updateNeuralRerankStatus(status: String) {
        neuralRerankStatusText = status
        _neuralRerankStatusFlow.value = status
    }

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
    val modelDownloader: ModelDownloader = ModelDownloader(
        registry = modelPackRegistry,
        httpClient = sharedOkHttpClient.newBuilder()
            .connectTimeout(15, TimeUnit.SECONDS)
            .readTimeout(60, TimeUnit.SECONDS)
            .writeTimeout(30, TimeUnit.SECONDS)
            .build(),
    )

    val credentialVault: CredentialVault = AndroidKeystoreCredentialVault(storageDir)
    val revocationStore: LegacyRevocationStore =
        FileLegacyRevocationStore(File(storageDir, "legacy_revocations.json"))
    val byokStateStore: ByokStateStore =
        FileByokStateStore(File(storageDir, "byok_state.json"))

    val byokGateway: ByokGateway = ByokGateway(
        vault = credentialVault,
        httpClient = sharedOkHttpClient.newBuilder()
            .connectTimeout(10, TimeUnit.SECONDS)
            .readTimeout(15, TimeUnit.SECONDS)
            .writeTimeout(10, TimeUnit.SECONDS)
            .callTimeout(20, TimeUnit.SECONDS)
            .build(),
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
        httpClient = sharedOkHttpClient.newBuilder()
            .connectTimeout(10, TimeUnit.SECONDS)
            .readTimeout(30, TimeUnit.SECONDS)
            .writeTimeout(10, TimeUnit.SECONDS)
            .followRedirects(false)
            .followSslRedirects(false)
            .build(),
        rewritePromptResolver = { id -> rewriteStyleStore.findById(id)?.promptInstruction },
        routingStore = aiGatewayRoutingStore,
    )

    val aiWorkerClient: AiWorkerBinderClient = AiWorkerBinderClient(appContext)
    val streamingAsrEngine: com.typeneo.worker.SherpaStreamingAsrEngine by lazy {
        streamingAsrInitialized = true
        com.typeneo.worker.SherpaStreamingAsrEngine(modelPackRegistry)
    }
    val asrTransport: AndroidAsrSessionTransport = AndroidAsrSessionTransport(
        gateway = byokGateway,
        workerProvider = { aiWorkerClient.getServicePortOrBind() },
        systemRecognizerFactory = { AndroidSystemSpeechRecognizer(appContext) },
        httpClient = sharedOkHttpClient.newBuilder()
            .connectTimeout(10, TimeUnit.SECONDS)
            .readTimeout(30, TimeUnit.SECONDS)
            .writeTimeout(30, TimeUnit.SECONDS)
            .callTimeout(45, TimeUnit.SECONDS)
            .followRedirects(false)
            .followSslRedirects(false)
            .build(),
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
        whisperModeProvider = { extraPrefsStore.whisperPickupOn.value },
        streamingPreviewProvider = streamingAsrEngine,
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
        bufferedPcmCleaner = { txnId, capId -> asrTransport.clearBufferedPcm(txnId, capId) },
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

    @Volatile
    private var lastSensitiveSuppress: Boolean = false

    @Volatile
    private var meetingPanelExpanded: Boolean = false

    val speakerEmbeddingBackend: com.typeneo.ime.meeting.SherpaSpeakerEmbeddingBackend by lazy {
        speakerBackendInitialized = true
        com.typeneo.ime.meeting.SherpaSpeakerEmbeddingBackend(modelPackRegistry)
    }

    val knownVoicesStore: com.typeneo.ime.meeting.KnownVoicesStore by lazy {
        com.typeneo.ime.meeting.KnownVoicesStore.fromContext(appCtx)
    }

    val customEnWhitelistStore: com.typeneo.dict.CustomEnWhitelistStore by lazy {
        com.typeneo.dict.CustomEnWhitelistStore(
            File(appCtx.filesDir, "personal/custom_en_whitelist.json"),
        )
    }

    val webDavSyncManager: com.typeneo.sync.WebDavSyncManager by lazy {
        com.typeneo.sync.WebDavSyncManager(
            vault = credentialVault,
            backupPort = backupCoordinator,
            tempDir = File(appCtx.cacheDir, "webdav_sync"),
            knownVoicesFile = File(appCtx.filesDir, "known_voices/index.tsv"),
            customEnStore = customEnWhitelistStore,
            sceneOverridesExporter = { extraPrefsStore.exportSceneOverridesJson() },
            sceneOverridesMerger = { json -> extraPrefsStore.mergeSceneOverridesJson(json) },
            statusFile = File(storageDir, "webdav_sync_status.json"),
        )
    }

    val micSessionArbiter: com.typeneo.ime.voice.MicSessionArbiter by lazy {
        com.typeneo.ime.voice.MicSessionArbiter(
            isMeetingActivelyListening = { meetingRecorderController.isActivelyListening() },
            pauseMeetingForDictation = { meetingRecorderController.pauseForDictation() },
            resumeMeetingAfterDictation = { meetingRecorderController.resumeFromDictation() },
        )
    }

    val meetingRecorderController: com.typeneo.ime.meeting.MeetingRecorderController by lazy {
        com.typeneo.ime.meeting.MeetingRecorderController(
            context = appCtx,
            byokGateway = byokGateway,
            asrTransport = asrTransport,
            aiTextClient = aiTextClient,
            prefStore = prefStore,
            modelPackRegistry = modelPackRegistry,
            aiGatewayRoutingStore = aiGatewayRoutingStore,
            offlineWorkerProvider = { aiWorkerClient.waitForServicePort(1_500L) },
            prewarmOfflineWorker = { aiWorkerClient.getServicePortOrBind() },
            onRecordingStateChanged = { active ->
                meetingFloatController.setRecordingState(active)
            },
            speakerEmbeddingProvider = speakerEmbeddingBackend,
            whisperModeProvider = { extraPrefsStore.whisperPickupOn.value },
            onToggleWhisperMode = { enabled -> extraPrefsStore.setWhisperPickupOn(enabled) },
            knownVoicesStore = knownVoicesStore,
            allowMeetingWhileScreenOffProvider = { extraPrefsStore.allowMeetingWhileScreenOff.value },
            onExternalPauseOrStop = { micSessionArbiter.clearHeldForDictation() },
            streamingAsrProvider = streamingAsrEngine,
        )
    }

    fun releaseIdleAsrAndSpeakerIfMemoryTight(isVoiceActive: Boolean) {
        if (isVoiceActive || meetingRecorderController.isActivelyListening() || meetingRecorderController.state.value.isRecording) {
            return
        }
        if (com.typeneo.worker.AsrMemoryPressure.isSystemMemoryTight(appCtx)) {
            aiWorkerClient.releaseIdleAsrIfBound()
            releaseIdleLocalModelsIfInitialized()
        }
    }

    private fun releaseIdleLocalModelsIfInitialized() {
        if (streamingAsrInitialized) {
            runCatching { streamingAsrEngine.release() }
        }
        if (speakerBackendInitialized) {
            runCatching { speakerEmbeddingBackend.release() }
        }
    }

    private fun unloadRerankModelIfIdle() = synchronized(rerankLoadLock) {
        if (imeVisible || !neuralRerankLoaded) return@synchronized
        val core = rustCore ?: return@synchronized
        runCatching { core.unloadRerankModel() }
        neuralRerankLoaded = false
        updateNeuralRerankStatus("待机已休眠（弹起键盘自动恢复）")
        Log.i("TypeNeo", "Idle timeout reached (4m/screen-off): unloaded neural rerank model")
    }

    fun onImeVisibilityChanged(visible: Boolean) {
        imeVisible = visible
        idleRerankHandler.removeCallbacks(idleRerankUnloadRunnable)
        idleRerankHandler.removeCallbacks(idleLocalAsrUnloadRunnable)
        if (visible) {
            ensureNeuralRerankLoadedIfEnabled()
        } else {
            if (prefStore.prefs.value.neuralRerankOn && neuralRerankLoaded) {
                idleRerankHandler.postDelayed(idleRerankUnloadRunnable, idleRerankUnloadDelayMs)
            }
            idleRerankHandler.postDelayed(idleLocalAsrUnloadRunnable, idleRerankUnloadDelayMs)
        }
    }

    val meetingOverlayPanel: com.typeneo.ime.meeting.MeetingOverlayPanel by lazy {
        com.typeneo.ime.meeting.MeetingOverlayPanel(
            context = appCtx,
            controller = meetingRecorderController,
            onMinimize = {
                meetingPanelExpanded = false
                syncMeetingFloatCapsule(suppressForSensitiveInput = lastSensitiveSuppress)
            },
            onExpandChanged = { expanded ->
                meetingPanelExpanded = expanded
                if (expanded) {
                    meetingFloatController.sync(suppressForSensitiveInput = true)
                } else {
                    syncMeetingFloatCapsule(suppressForSensitiveInput = lastSensitiveSuppress)
                }
            },
            skinProvider = {
                com.typeneo.settings.KeyboardSkinCatalog.byId(extraPrefsStore.skinId.value)
            },
            skinIdFlow = extraPrefsStore.skinId,
        )
    }

    private val capsuleHapticDriver: com.typeneo.ime.panels.AndroidKeyFeedbackDriver by lazy {
        com.typeneo.ime.panels.AndroidKeyFeedbackDriver(
            context = appCtx,
            soundVolumeProvider = { extraPrefsStore.soundVolume.value },
            hapticStrengthProvider = { extraPrefsStore.hapticStrength.value },
        )
    }

    val meetingFloatController: com.typeneo.ime.capsule.FloatCapsuleController by lazy {
        com.typeneo.ime.capsule.FloatCapsuleController(
            prefStore = prefStore,
            permissionProxy = com.typeneo.ime.host.PermissionProxyActivity.AndroidPermissionProxy(appCtx),
            overlayHost = com.typeneo.ime.capsule.AndroidFloatOverlayHost(
                context = appCtx,
                onTapHaptic = {
                    if (prefStore.prefs.value.vibrateOn) {
                        capsuleHapticDriver.performClickHaptic(com.typeneo.ime.panels.KeyFeedbackKind.MODIFIER)
                    }
                },
                initialSkinProvider = {
                    com.typeneo.settings.KeyboardSkinCatalog.byId(extraPrefsStore.skinId.value)
                },
            ),
            onCapsuleClick = { meetingOverlayPanel.toggle() },
        )
    }

    fun syncMeetingFloatCapsule(suppressForSensitiveInput: Boolean = false) {
        lastSensitiveSuppress = suppressForSensitiveInput
        meetingFloatController.sync(
            suppressForSensitiveInput = suppressForSensitiveInput || meetingPanelExpanded,
        )
    }

    init {
        com.typeneo.ai.AndroidAacAudioCompressor.tempDirProvider = { appCtx.cacheDir }
        runCatching { backupCoordinator.reconcileOnStartup() }
            .onFailure { t -> Log.w("TypeNeo", "Startup restore reconciliation failed", t) }
        (dictRepository as? RustPersonalDictRepository)?.let { repo ->
            Thread({ repo.refreshStaleBuiltinShardsOnce(appCtx) }, "typeneo-builtin-refresh").apply {
                isDaemon = true
                start()
            }
        }
        graphScope.launch {
            prefStore.prefs
                .map { it.neuralRerankOn }
                .distinctUntilChanged()
                .collect { enabled ->
                    syncNeuralRerankModel(enabled)
                }
        }
        runCatching {
            androidx.core.content.ContextCompat.registerReceiver(
                appCtx,
                screenOffReceiver,
                android.content.IntentFilter(android.content.Intent.ACTION_SCREEN_OFF),
                androidx.core.content.ContextCompat.RECEIVER_NOT_EXPORTED,
            )
        }
        graphScope.launch {
            kotlinx.coroutines.flow.combine(
                prefStore.prefs.map { it.floatCapsuleOn }.distinctUntilChanged(),
                extraPrefsStore.skinId,
                extraPrefsStore.customFloatIconEnabled,
                extraPrefsStore.customFloatIconRevision,
            ) { floatOn, skinId, customEnabled, rev ->
                arrayOf<Any>(floatOn, skinId, customEnabled, rev)
            }.collect { state ->
                val floatOn = state[0] as Boolean
                if (!floatOn) return@collect
                val skinId = state[1] as String
                val customEnabled = state[2] as Boolean
                val skin = com.typeneo.settings.KeyboardSkinCatalog.byId(skinId)
                val customBmp = if (customEnabled) {
                    kotlinx.coroutines.withContext(Dispatchers.IO) {
                        com.typeneo.settings.CustomSkinMediaStore.loadFloatIcon(appCtx)
                    }
                } else {
                    null
                }
                meetingFloatController.updateAppearance(skin, customBmp)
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
     * Synchronously extracts (if bundled in APK assets) and loads or unloads the P3.5 `6×384 ctx=24` rerank model.
     * Safe to call from tests or background threads; never throws on missing model packs.
     */
    fun syncNeuralRerankModelBlocking(enabled: Boolean): Boolean = synchronized(rerankLoadLock) {
        val core = rustCore
        if (core == null) {
            neuralRerankLoaded = false
            updateNeuralRerankStatus(if (enabled) "核心引擎不可用（回落 L1）" else "未开启（纯 L1）")
            return@synchronized false
        }
        if (!enabled) {
            if (neuralRerankLoaded) {
                runCatching { core.unloadRerankModel() }
                neuralRerankLoaded = false
                Log.i("TypeNeo", "Unloaded neural rerank model")
            }
            updateNeuralRerankStatus("未开启（纯 L1）")
            return@synchronized false
        }
        if (neuralRerankLoaded) {
            return@synchronized true
        }

        updateNeuralRerankStatus("正在加载（v6 口语 · 6×384 · 24字 FP16）…")
        return@synchronized runCatching {
            val initialManifest = ensureBundledRerankExtracted()
                ?: File(modelsDir, "rerank_v6_ctx24/rerank_manifest.json").takeIf { it.isFile }
                ?: File(modelsDir, "rerank_v5_ctx24/rerank_manifest.json").takeIf { it.isFile }
                ?: File(modelsDir, "rerank_v2_fusion/rerank_manifest.json").takeIf { it.isFile }
                ?: run {
                    neuralRerankLoaded = false
                    updateNeuralRerankStatus("未找到模型包（回落 L1）")
                    Log.w("TypeNeo", "Neural rerank pack not found; staying on pure L1 first-pass")
                    return@runCatching false
                }
            val t0 = System.nanoTime()
            var loadedManifest = initialManifest
            try {
                core.loadRerankModel(initialManifest.absolutePath)
            } catch (firstError: Throwable) {
                Log.w(
                    "TypeNeo",
                    "Initial neural rerank load failed; force re-extracting bundled assets and retrying once",
                    firstError,
                )
                val retryManifest = ensureBundledRerankExtracted(forceReextract = true)
                    ?: throw firstError
                core.loadRerankModel(retryManifest.absolutePath)
                loadedManifest = retryManifest
            }
            val elapsedMs = (System.nanoTime() - t0) / 1_000_000.0
            neuralRerankLoaded = true
            val statusDetail = when (loadedManifest.parentFile?.name) {
                "rerank_v6_ctx24" -> "v6 口语 · 6×384 · 24字 FP16"
                "rerank_v5_ctx24" -> "6×384 · 24字 FP16"
                "rerank_v2_fusion" -> "P3.5 上下文 PMI · FP16"
                else -> "v6 口语 · 6×384 · 24字 FP16"
            }
            updateNeuralRerankStatus("已加载（$statusDetail）")
            Log.i(
                "TypeNeo",
                "Loaded neural rerank model ($statusDetail) from ${loadedManifest.absolutePath} in ${"%.2f".format(elapsedMs)}ms",
            )
            true
        }.onFailure { t ->
            neuralRerankLoaded = false
            updateNeuralRerankStatus("加载失败（回落 L1：${t.message?.take(40) ?: t::class.java.simpleName}）")
            Log.w("TypeNeo", "Failed to load neural rerank model; falling back to L1", t)
        }.getOrDefault(false)
    }

    private fun ensureBundledRerankExtracted(forceReextract: Boolean = false): File? {
        val v6DirName = "rerank_v6_ctx24"
        val v6ManifestBytes = runCatching {
            appCtx.assets.open("models/$v6DirName/rerank_manifest.json").use { it.readBytes() }
        }.getOrNull()

        if (v6ManifestBytes != null) {
            val bundledFiles = listOf(
                "$v6DirName/rerank_fp16.onnx",
                "$v6DirName/char_vocab.json",
                "$v6DirName/rerank_manifest.json",
                "$v6DirName/fusion_head_unified_pmi_mlp.onnx",
                "$v6DirName/fusion_head_unified_pmi_linear.json",
            )
            val normalizedManifest = normalizeJsonLineEndings(v6ManifestBytes)
            val stampFile = File(modelsDir, ".v6_colloquial_6x384_lf_stamp")
            val stamp = normalizedManifest.contentHashCode().toString() + ":" + normalizedManifest.size
            val upToDate = stampFile.isFile &&
                runCatching { stampFile.readText(Charsets.UTF_8) }.getOrNull() == stamp &&
                bundledFiles.all { rel ->
                    val f = File(modelsDir, rel)
                    f.isFile && f.length() > 0L
                }
            if (forceReextract || !upToDate) {
                extractBundledFiles(bundledFiles)
                stampFile.writeText(stamp, Charsets.UTF_8)
            }
            // Remove stale v5 and legacy model directories/stamps so device storage stays clean.
            runCatching { File(modelsDir, "rerank_v5_ctx24").deleteRecursively() }
            runCatching { File(modelsDir, ".v5_full_6x384_lf_v2_stamp").delete() }
            runCatching { File(modelsDir, ".v5_full_6x384_stamp").delete() }
            runCatching { File(modelsDir, "rerank_v5_4x384_ctx24").deleteRecursively() }
            runCatching { File(modelsDir, ".v5_fast_4x384_stamp").delete() }
            runCatching { File(modelsDir, "rerank_v2_500k").deleteRecursively() }
            runCatching { File(modelsDir, "rerank_v2_fusion").deleteRecursively() }
            runCatching { File(modelsDir, "rerank_v4_2m").deleteRecursively() }
            runCatching { File(modelsDir, "rerank_v3_b2").deleteRecursively() }
            runCatching { File(modelsDir, ".p35_v2_fusion_manifest_stamp").delete() }
            runCatching { File(modelsDir, ".v4_2m_manifest_stamp").delete() }
            runCatching { File(modelsDir, ".v3_b2_manifest_stamp").delete() }
            return File(modelsDir, "$v6DirName/rerank_manifest.json")
        }

        val dirName = "rerank_v5_ctx24"
        val manifestBytes = runCatching {
            appCtx.assets.open("models/$dirName/rerank_manifest.json").use { it.readBytes() }
        }.getOrNull()

        if (manifestBytes != null) {
            val bundledFiles = listOf(
                "$dirName/rerank_fp16.onnx",
                "$dirName/char_vocab.json",
                "$dirName/rerank_manifest.json",
                "$dirName/fusion_head_unified_pmi_mlp.onnx",
                "$dirName/fusion_head_unified_pmi_linear.json",
            )
            val normalizedManifest = normalizeJsonLineEndings(manifestBytes)
            val stampFile = File(modelsDir, ".v5_full_6x384_lf_v2_stamp")
            val stamp = normalizedManifest.contentHashCode().toString() + ":" + normalizedManifest.size
            val upToDate = stampFile.isFile &&
                runCatching { stampFile.readText(Charsets.UTF_8) }.getOrNull() == stamp &&
                bundledFiles.all { rel ->
                    val f = File(modelsDir, rel)
                    f.isFile && f.length() > 0L
                }
            if (forceReextract || !upToDate) {
                extractBundledFiles(bundledFiles)
                stampFile.writeText(stamp, Charsets.UTF_8)
            }
            // Remove stale legacy model directories and old pre-LF stamp so device storage stays clean.
            runCatching { File(modelsDir, ".v5_full_6x384_stamp").delete() }
            runCatching { File(modelsDir, "rerank_v5_4x384_ctx24").deleteRecursively() }
            runCatching { File(modelsDir, ".v5_fast_4x384_stamp").delete() }
            runCatching { File(modelsDir, "rerank_v2_500k").deleteRecursively() }
            runCatching { File(modelsDir, "rerank_v2_fusion").deleteRecursively() }
            runCatching { File(modelsDir, "rerank_v4_2m").deleteRecursively() }
            runCatching { File(modelsDir, "rerank_v3_b2").deleteRecursively() }
            runCatching { File(modelsDir, ".p35_v2_fusion_manifest_stamp").delete() }
            runCatching { File(modelsDir, ".v4_2m_manifest_stamp").delete() }
            runCatching { File(modelsDir, ".v3_b2_manifest_stamp").delete() }
            return File(modelsDir, "$dirName/rerank_manifest.json")
        }

        // Legacy fallback when only v2 assets are present in APK
        val legacyManifestBytes = runCatching {
            appCtx.assets.open("models/rerank_v2_fusion/rerank_manifest.json").use { it.readBytes() }
        }.getOrNull() ?: return null
        val legacyFiles = listOf(
            "rerank_v2_500k/rerank_fp16.onnx",
            "rerank_v2_500k/char_vocab.json",
            "rerank_v2_fusion/rerank_manifest.json",
            "rerank_v2_fusion/fusion_head_unified_pmi_mlp.onnx",
            "rerank_v2_fusion/fusion_head_unified_pmi_linear.json",
        )
        val normalizedLegacyManifest = normalizeJsonLineEndings(legacyManifestBytes)
        val stampFile = File(modelsDir, ".p35_v2_fusion_manifest_stamp")
        val stamp = normalizedLegacyManifest.contentHashCode().toString() + ":" + normalizedLegacyManifest.size
        val upToDate = stampFile.isFile &&
            runCatching { stampFile.readText(Charsets.UTF_8) }.getOrNull() == stamp &&
            legacyFiles.all { rel ->
                val f = File(modelsDir, rel)
                f.isFile && f.length() > 0L
            }
        if (forceReextract || !upToDate) {
            extractBundledFiles(legacyFiles)
            stampFile.writeText(stamp, Charsets.UTF_8)
        }
        return File(modelsDir, "rerank_v2_fusion/rerank_manifest.json")
    }

    private fun extractBundledFiles(bundledFiles: List<String>) {
        val buf = ByteArray(64 * 1024)
        for (rel in bundledFiles) {
            val outFile = File(modelsDir, rel)
            outFile.parentFile?.mkdirs()
            val tmpFile = File(outFile.parentFile, "${outFile.name}.tmp")
            try {
                if (rel.endsWith(".json", ignoreCase = true)) {
                    val rawBytes = appCtx.assets.open("models/$rel").use { it.readBytes() }
                    val normalized = normalizeJsonLineEndings(rawBytes)
                    tmpFile.outputStream().use { output ->
                        output.write(normalized)
                        output.flush()
                    }
                } else {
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
                }
                if (outFile.exists()) outFile.delete()
                check(tmpFile.renameTo(outFile)) { "Failed to rename $tmpFile -> $outFile" }
            } catch (t: Throwable) {
                runCatching { tmpFile.delete() }
                throw t
            }
        }
    }

    /**
     * Propagates Android system memory pressure to Rust core, skin cache, local ASR/speaker & `:ai_worker`.
     */
    fun onMemoryPressure(level: Int) = synchronized(rerankLoadLock) {
        val clamped = level.coerceIn(0, 255)
        runCatching { rustCore?.onMemoryPressure(clamped.toUByte()) }
        if (clamped >= 1) {
            com.typeneo.ime.skin.SkinBitmapCache.clear()
            if (!meetingRecorderController.isActivelyListening() &&
                !meetingRecorderController.state.value.isRecording
            ) {
                releaseIdleLocalModelsIfInitialized()
            }
        }
        if (clamped >= 2) {
            val wasLoaded = neuralRerankLoaded
            neuralRerankLoaded = false
            if (wasLoaded) {
                updateNeuralRerankStatus("内存回收已卸载（回落 L1）")
            }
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

        internal fun normalizeJsonLineEndings(bytes: ByteArray): ByteArray {
            var hasCrLf = false
            for (i in 0 until bytes.size - 1) {
                if (bytes[i] == '\r'.code.toByte() && bytes[i + 1] == '\n'.code.toByte()) {
                    hasCrLf = true
                    break
                }
            }
            if (!hasCrLf) return bytes
            val out = java.io.ByteArrayOutputStream(bytes.size)
            var i = 0
            while (i < bytes.size) {
                if (bytes[i] == '\r'.code.toByte() && i + 1 < bytes.size && bytes[i + 1] == '\n'.code.toByte()) {
                    out.write('\n'.code)
                    i += 2
                } else {
                    out.write(bytes[i].toInt())
                    i += 1
                }
            }
            return out.toByteArray()
        }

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
            (graph.dictRepository as? RustPersonalDictRepository)?.let { repo ->
                val appCtx = context.applicationContext
                Thread({ repo.refreshStaleBuiltinShardsOnce(appCtx) }, "typeneo-builtin-refresh").apply {
                    isDaemon = true
                    start()
                }
            }
            SettingsDependencies.install(
                prefStore = graph.prefStore,
                byokGateway = graph.byokGateway,
                dictRepository = graph.dictRepository,
                backupCoordinator = graph.backupCoordinator,
                workerReclaimAction = {
                    graph.releaseIdleLocalModelsIfInitialized()
                    graph.reclaimWorker()
                },
                speakerPackRemovedAction = {
                    if (graph.speakerBackendInitialized) {
                        runCatching { graph.speakerEmbeddingBackend.release() }
                    }
                },
                streamingAsrPackRemovedAction = {
                    if (graph.streamingAsrInitialized) {
                        runCatching { graph.streamingAsrEngine.release() }
                    }
                    graph.aiWorkerClient.releaseIdleAsrIfBound()
                },
                modelPackRegistry = graph.modelPackRegistry,
                modelDownloader = graph.modelDownloader,
                rewriteStyleStore = graph.rewriteStyleStore,
                extraPrefsStore = graph.extraPrefsStore,
                aiGatewayRoutingStore = graph.aiGatewayRoutingStore,
                neuralRerankStatusReader = { graph.neuralRerankStatusText },
                neuralRerankLoadedReader = { graph.neuralRerankLoaded },
                neuralRerankStatusFlowProvider = { graph.neuralRerankStatusFlow },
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
