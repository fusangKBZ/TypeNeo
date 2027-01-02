package com.typeneo.settings

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.ColorDrawable
import android.graphics.drawable.Drawable
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Bundle
import android.os.Debug
import android.provider.OpenableColumns
import android.provider.Settings
import com.typeneo.dict.DictImportExecutionResult
import com.typeneo.worker.ModelDownloader
import com.typeneo.worker.ModelPackRegistry
import com.typeneo.worker.OfflineModelCatalog
import android.text.Editable
import android.text.InputType
import android.text.TextUtils
import android.text.TextWatcher
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.view.inputmethod.EditorInfo
import android.widget.CheckBox
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.Space
import android.widget.TextView
import android.widget.Toast
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import androidx.core.graphics.Insets
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import com.typeneo.ai.AiConfigCryptoPortability
import com.typeneo.ai.AiConfigImportMode
import com.typeneo.ai.ByokGateway
import com.typeneo.ai.DecryptedAiConfigBundle
import com.typeneo.ai.gateway.AiGatewayCatalog
import com.typeneo.ai.gateway.AiGatewayRoutingStore
import com.typeneo.ai.gateway.ModelCapability
import com.typeneo.ai.gateway.ModelOption
import com.typeneo.ime.BuildConfig
import com.typeneo.update.ApkDownloadResult
import com.typeneo.update.AppUpdateManager
import com.typeneo.update.UpdateCheckResult
import com.typeneo.update.UpdateReleaseInfo
import com.typeneo.contracts.ActiveRestoreRecord
import com.typeneo.contracts.AiScene
import com.typeneo.contracts.BackupCoordinatorPort
import com.typeneo.contracts.BackupRestoreMode
import com.typeneo.contracts.BackupResult
import com.typeneo.contracts.ByokGatewayPort
import com.typeneo.contracts.HandModePref
import com.typeneo.contracts.KeyboardHeightTier
import com.typeneo.contracts.LayoutPref
import com.typeneo.contracts.PrefStorePort
import com.typeneo.contracts.ProbeErrorKind
import com.typeneo.contracts.RouteBinding
import com.typeneo.contracts.SylRailPolicy
import com.typeneo.di.InMemoryPrefStore
import com.typeneo.di.TypeNeoAppGraph
import com.typeneo.ime.clipboard.OtpMemoryVault
import com.typeneo.ime.clipboard.TypeNeoOtpNotificationListener
import com.typeneo.ime.panels.AndroidKeyFeedbackDriver
import com.typeneo.ime.panels.KeyFeedbackKind
import com.typeneo.ime.scene.AppSceneKind
import com.typeneo.ime.scene.AppSceneProfileResolver
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull
import java.io.File
import java.text.Collator
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.roundToInt

/**
 * Runtime dependency holder so host DI can wire production implementations into [SettingsActivity]
 * without modifying outside packages.
 */
object SettingsDependencies {
    @Volatile
    var prefStore: PrefStorePort = InMemoryPrefStore()

    @Volatile
    var byokGateway: ByokGatewayPort = ByokGateway(prefsProvider = { prefStore.prefs.value })

    @Volatile
    var dictRepository: PersonalDictRepository = InMemoryPersonalDictRepository()

    @Volatile
    var backupCoordinator: BackupCoordinatorPort = UnboundBackupCoordinator

    @Volatile
    var isExplicitlyInstalled: Boolean = false
        private set

    @Volatile
    var workerReclaimAction: () -> Unit = {}

    @Volatile
    var speakerPackRemovedAction: () -> Unit = {}

    @Volatile
    var streamingAsrPackRemovedAction: () -> Unit = {}

    @Volatile
    var modelPackRegistry: ModelPackRegistry? = null

    @Volatile
    var modelDownloader: ModelDownloader? = null

    @Volatile
    var rewriteStyleStore: RewriteStyleStorePort = InMemoryRewriteStyleStore()

    @Volatile
    var extraPrefsStore: ExtraImePrefsStore = ExtraImePrefsStore()

    @Volatile
    var aiGatewayRoutingStore: AiGatewayRoutingStore = AiGatewayRoutingStore()

    @Volatile
    var neuralRerankStatusReader: () -> String = { "" }

    @Volatile
    var neuralRerankLoadedReader: () -> Boolean = { false }

    @Volatile
    var neuralRerankStatusFlowProvider: () -> StateFlow<String>? = { null }

    fun install(
        prefStore: PrefStorePort,
        byokGateway: ByokGatewayPort,
        dictRepository: PersonalDictRepository,
        backupCoordinator: BackupCoordinatorPort,
        workerReclaimAction: () -> Unit = {},
        speakerPackRemovedAction: () -> Unit = {},
        streamingAsrPackRemovedAction: () -> Unit = {},
        modelPackRegistry: ModelPackRegistry? = null,
        modelDownloader: ModelDownloader? = null,
        rewriteStyleStore: RewriteStyleStorePort = InMemoryRewriteStyleStore(),
        extraPrefsStore: ExtraImePrefsStore = ExtraImePrefsStore(),
        aiGatewayRoutingStore: AiGatewayRoutingStore = AiGatewayRoutingStore(),
        neuralRerankStatusReader: () -> String = { "" },
        neuralRerankLoadedReader: () -> Boolean = { false },
        neuralRerankStatusFlowProvider: () -> StateFlow<String>? = { null },
    ) {
        this.prefStore = prefStore
        this.byokGateway = byokGateway
        this.dictRepository = dictRepository
        this.backupCoordinator = backupCoordinator
        this.workerReclaimAction = workerReclaimAction
        this.speakerPackRemovedAction = speakerPackRemovedAction
        this.streamingAsrPackRemovedAction = streamingAsrPackRemovedAction
        this.modelPackRegistry = modelPackRegistry
        this.modelDownloader = modelDownloader
        this.rewriteStyleStore = rewriteStyleStore
        this.extraPrefsStore = extraPrefsStore
        this.aiGatewayRoutingStore = aiGatewayRoutingStore
        this.neuralRerankStatusReader = neuralRerankStatusReader
        this.neuralRerankLoadedReader = neuralRerankLoadedReader
        this.neuralRerankStatusFlowProvider = neuralRerankStatusFlowProvider
        this.isExplicitlyInstalled = true
    }

    fun resetForTests() {
        this.isExplicitlyInstalled = false
    }
}

private object UnboundBackupCoordinator : BackupCoordinatorPort {
    override suspend fun exportTnbak(passphrase: String, dstPath: String): BackupResult =
        BackupResult.Failed("备份引擎尚未初始化")

    override suspend fun restoreTnbak(
        srcPath: String,
        passphrase: String,
        mode: BackupRestoreMode,
        importTouchCalib: Boolean,
    ): BackupResult = BackupResult.Failed("备份引擎尚未初始化")

    override fun reconcileOnStartup(): ActiveRestoreRecord? = null
}

/**
 * Full 4-view zero-clipping native Settings Activity built strictly with [ZeroClipComponents]
 * and pure Kotlin controllers in [SettingsViewModels].
 *
 * Production hygiene: zero demo-only controls (no inputType simulator, no `.tnbak-demo`,
 * no sample API key fill).
 */
class SettingsActivity : AppCompatActivity() {

    private val activityScope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)

    private lateinit var overviewController: OverviewSettingsController
    private lateinit var byokController: ByokGatewayController
    private lateinit var editorController: ProviderEditorController
    private lateinit var dictController: DictManagerController
    private lateinit var updateManager: AppUpdateManager

    private var currentRoute: SettingsViewRoute = SettingsViewRoute.OVERVIEW
    private val routeBackStack = ArrayDeque<SettingsViewRoute>()
    private var silentUpdateCheckTriggered: Boolean = false
    private var latestUpdateReleaseInfo: UpdateReleaseInfo? = null
    private var pendingAiConfigExportPassword: CharArray? = null
    private var activeUpdateDialog: AlertDialog? = null
    private var activeUpdateDownloadJob: Job? = null
    private var lastRenderedRoute: SettingsViewRoute? = null
    private var lastRenderedThemeKey: String? = null
    private val routeScrollY = mutableMapOf<SettingsViewRoute, Int>()
    private val busyBuiltinPackIds = mutableSetOf<String>()
    private var isDailyHotwordsBusy: Boolean = false
    private var showDiagnosticsExpanded: Boolean = false
    private var showAdvancedPacksExpanded: Boolean = false
    private var showAdvancedInputExpanded: Boolean = false
    private var lastSystemBarsInsets: Insets = Insets.NONE
    private var shellInitialized: Boolean = false
    private var baseHeaderPadL: Int = 0
    private var baseHeaderPadT: Int = 0
    private var baseHeaderPadR: Int = 0
    private var baseHeaderPadB: Int = 0
    private var baseHeaderMinH: Int = 0
    private lateinit var headerDividerView: View
    private lateinit var contentHost: FrameLayout
    private var outgoingPageView: View? = null
    private var activeScrollListener: android.view.ViewTreeObserver.OnScrollChangedListener? = null
    private data class PackProgressViews(
        val progressBar: android.widget.ProgressBar,
        val statusText: android.widget.TextView,
        val actionButton: android.widget.Button?,
    )

    private val downloadingPackViews = mutableMapOf<String, PackProgressViews>()
    private var activeScrollView: ScrollView? = null
    private var rewriteStylesSectionView: View? = null
    private var pendingScrollToSection: String? = null
    private data class InstalledAppTile(
        val label: String,
        val pkg: String,
        val icon: Drawable?,
    )

    private var activeReauthDialog: AlertDialog? = null
    private var selectedSceneTab: AppSceneKind = AppSceneKind.CHAT
    private var sceneSearchQuery: String = ""
    private var sceneOnlySelectedFilter: Boolean = false
    private var cachedInstalledApps: List<InstalledAppTile>? = null
    private var isLoadingInstalledApps: Boolean = false
    private var activeSceneGridRefresher: (() -> Unit)? = null
    private var previewFeedbackDriver: AndroidKeyFeedbackDriver? = null
    private var activeSkinPreviewView: MiniKeyboardPreviewView? = null
    private var cachedPreviewCustomBgRev: Long = -1L
    private var cachedPreviewCustomBgBmp: android.graphics.Bitmap? = null
    private var cachedPreviewFloatIconRev: Long = -1L
    private var cachedPreviewFloatIconBmp: android.graphics.Bitmap? = null
    private lateinit var rootContainer: LinearLayout
    private lateinit var headerViews: ZeroClipComponents.HeaderViews
    private lateinit var scrollContent: LinearLayout

    private val pickKeyboardBgLauncher = registerForActivityResult(
        ActivityResultContracts.GetContent(),
    ) { uri ->
        if (uri != null) {
            handlePickedKeyboardBgUri(uri)
        }
    }

    private val pickFloatIconLauncher = registerForActivityResult(
        ActivityResultContracts.GetContent(),
    ) { uri ->
        if (uri != null) {
            handlePickedFloatIconUri(uri)
        }
    }

    private val pickDictLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocument(),
    ) { uri ->
        if (uri != null) {
            handlePickedDictUri(uri)
        }
    }

    private val exportBackupLauncher = registerForActivityResult(
        ActivityResultContracts.CreateDocument("application/octet-stream"),
    ) { uri ->
        if (uri != null) {
            promptExportPassphrase(uri)
        }
    }

    private val pickBackupLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocument(),
    ) { uri ->
        if (uri != null) {
            promptRestoreDialog(uri)
        }
    }

    private val exportMergedDictTxtLauncher = registerForActivityResult(
        ActivityResultContracts.CreateDocument("text/plain"),
    ) { uri ->
        if (uri != null) {
            executeExportMergedDictTxt(uri)
        }
    }

    private val exportSettingsPrefsLauncher = registerForActivityResult(
        ActivityResultContracts.CreateDocument("application/octet-stream"),
    ) { uri ->
        if (uri != null) {
            executeExportSettingsPrefs(uri)
        }
    }

    private val pickSettingsPrefsLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocument(),
    ) { uri ->
        if (uri != null) {
            executePreviewSettingsPrefs(uri)
        }
    }

    private val exportAiConfigLauncher = registerForActivityResult(
        ActivityResultContracts.CreateDocument("application/octet-stream"),
    ) { uri ->
        val pwd = pendingAiConfigExportPassword
        pendingAiConfigExportPassword = null
        if (uri != null && pwd != null) {
            executeAiConfigExport(uri, pwd)
        } else if (pwd != null) {
            java.util.Arrays.fill(pwd, '\u0000')
        }
    }

    private val pickAiConfigLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocument(),
    ) { uri ->
        if (uri != null) {
            promptImportAiConfigPassword(uri)
        }
    }

    private val requestContactsLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { granted ->
        if (granted) {
            syncLocalEcoInBackground(includeContacts = true, includeApps = false)
        } else {
            showToast("未授予通讯录权限，通讯录词条未导入")
        }
    }

    private val requestSmsPermissionsLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions(),
    ) { results ->
        val extraStore = SettingsDependencies.extraPrefsStore
        val granted = results[Manifest.permission.RECEIVE_SMS] == true
        if (granted) {
            extraStore.setOtpSmsFallbackOn(true)
            showToast("已开启短信直读兜底（小米澎湃 OS 请同步允许「通知类短信」）")
        } else {
            extraStore.setOtpSmsFallbackOn(false)
            showToast("未授予短信权限，仍可仅使用通知监听获取验证码")
        }
        renderCurrentRoute(preserveScroll = true)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        WindowCompat.setDecorFitsSystemWindows(window, false)
        TypeNeoAppGraph.ensureSettingsInstalled(applicationContext)
        applySystemBarAppearance(currentTheme())

        overviewController = OverviewSettingsController(
            prefStore = SettingsDependencies.prefStore,
            byokGateway = SettingsDependencies.byokGateway,
            dictRepository = SettingsDependencies.dictRepository,
            memoryReader = ::readLiveMemorySummary,
            onWorkerReclaim = SettingsDependencies.workerReclaimAction,
            modelPackRegistry = SettingsDependencies.modelPackRegistry,
            modelDownloader = SettingsDependencies.modelDownloader,
            packSpecResolver = { packId ->
                when (packId) {
                    "asr" -> OfflineModelCatalog.senseVoiceAsrSpec(
                        SettingsDependencies.extraPrefsStore.offlineAsrMirrorBaseUrl.value,
                    )
                    "streaming_asr" -> OfflineModelCatalog.streamingZipformerZh14mSpec(
                        SettingsDependencies.extraPrefsStore.offlineAsrMirrorBaseUrl.value,
                    )
                    "speaker" -> OfflineModelCatalog.speakerEmbeddingSpec(
                        SettingsDependencies.extraPrefsStore.offlineAsrMirrorBaseUrl.value,
                    )
                    "slm" -> null
                    else -> null
                }
            },
            onSpeakerPackRemoved = SettingsDependencies.speakerPackRemovedAction,
            onStreamingAsrPackRemoved = SettingsDependencies.streamingAsrPackRemovedAction,
            aiGatewayRoutingStore = SettingsDependencies.aiGatewayRoutingStore,
        )
        activityScope.launch {
            overviewController.state.collect { st ->
                val isOverviewBacked = currentRoute == SettingsViewRoute.OVERVIEW ||
                    currentRoute == SettingsViewRoute.KEYBOARD_UX ||
                    currentRoute == SettingsViewRoute.VOICE_AND_MEETING ||
                    currentRoute == SettingsViewRoute.PRIVACY_AND_DIAG
                if (!isOverviewBacked) return@collect
                st.offlinePacks.forEach { pack ->
                    val views = downloadingPackViews[pack.id] ?: return@forEach
                    if (pack.downloading) {
                        views.progressBar.progress = pack.progressPercent
                        views.statusText.text = "下载中 ${pack.progressPercent}%"
                        views.actionButton?.text = "${pack.progressPercent}%"
                    }
                }
            }
        }
        SettingsDependencies.neuralRerankStatusFlowProvider()?.let { statusFlow ->
            activityScope.launch {
                var lastStatus = SettingsDependencies.neuralRerankStatusReader()
                statusFlow.collect { status ->
                    if (status != lastStatus) {
                        lastStatus = status
                        if ((currentRoute == SettingsViewRoute.KEYBOARD_UX ||
                                currentRoute == SettingsViewRoute.PRIVACY_AND_DIAG) &&
                            !isFinishing && !isDestroyed
                        ) {
                            renderCurrentRoute(preserveScroll = true)
                        }
                    }
                }
            }
        }
        byokController = ByokGatewayController(
            prefStore = SettingsDependencies.prefStore,
            byokGateway = SettingsDependencies.byokGateway,
            routingStore = SettingsDependencies.aiGatewayRoutingStore,
            modelPackRegistry = SettingsDependencies.modelPackRegistry,
        )
        editorController = ProviderEditorController(
            byokGateway = SettingsDependencies.byokGateway,
            onProbeRecorded = { id, report -> byokController.recordProbeResult(id, report) },
            routingStore = SettingsDependencies.aiGatewayRoutingStore,
        )
        dictController = DictManagerController(
            prefStore = SettingsDependencies.prefStore,
            repository = SettingsDependencies.dictRepository,
            backupCoordinator = SettingsDependencies.backupCoordinator,
        )
        updateManager = AppUpdateManager(
            context = applicationContext,
            httpClient = TypeNeoAppGraph.get(applicationContext).sharedOkHttpClient.newBuilder()
                .connectTimeout(8, java.util.concurrent.TimeUnit.SECONDS)
                .readTimeout(15, java.util.concurrent.TimeUnit.SECONDS)
                .writeTimeout(10, java.util.concurrent.TimeUnit.SECONDS)
                .build(),
        )

        if (savedInstanceState != null) {
            savedInstanceState.getString(STATE_CURRENT_ROUTE)?.let { raw ->
                currentRoute = runCatching { SettingsViewRoute.valueOf(raw) }
                    .getOrDefault(SettingsViewRoute.OVERVIEW)
            }
            savedInstanceState.getStringArrayList(STATE_ROUTE_BACK_STACK)?.let { stackNames ->
                routeBackStack.clear()
                stackNames.forEach { raw ->
                    runCatching { SettingsViewRoute.valueOf(raw) }.getOrNull()?.let { routeBackStack.addLast(it) }
                }
            }
        } else {
            intent?.getStringExtra(EXTRA_INITIAL_ROUTE)?.let { raw ->
                currentRoute = runCatching { SettingsViewRoute.valueOf(raw) }
                    .getOrDefault(SettingsViewRoute.OVERVIEW)
            }
        }
        pendingScrollToSection = intent?.getStringExtra(EXTRA_SCROLL_TO_SECTION)

        onBackPressedDispatcher.addCallback(
            this,
            object : OnBackPressedCallback(true) {
                override fun handleOnBackPressed() {
                    navigateBack()
                }
            },
        )

        renderCurrentRoute(preserveScroll = false, transitionDir = 0)
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putString(STATE_CURRENT_ROUTE, currentRoute.name)
        outState.putStringArrayList(
            STATE_ROUTE_BACK_STACK,
            ArrayList(routeBackStack.map { it.name }),
        )
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        val section = intent.getStringExtra(EXTRA_SCROLL_TO_SECTION)
        if (section != null) {
            pendingScrollToSection = section
        }
        val raw = intent.getStringExtra(EXTRA_INITIAL_ROUTE)
        val nextRoute = raw?.let { runCatching { SettingsViewRoute.valueOf(it) }.getOrNull() }
        if (nextRoute == null && section == null) return
        activeReauthDialog?.dismiss()
        activeReauthDialog = null
        if (nextRoute != null && nextRoute != currentRoute) {
            if (nextRoute == SettingsViewRoute.OVERVIEW) {
                routeBackStack.clear()
            } else {
                routeBackStack.addLast(currentRoute)
            }
            currentRoute = nextRoute
        }
        renderCurrentRoute(preserveScroll = false, transitionDir = 0)
    }

    override fun onResume() {
        super.onResume()
        if (!isFinishing && !isDestroyed) {
            if (currentRoute == SettingsViewRoute.KEYBOARD_UX || currentThemeKey() != lastRenderedThemeKey) {
                renderCurrentRoute(preserveScroll = true)
            } else {
                applySystemBarAppearance(currentTheme())
            }
        }
    }

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        if (hasFocus && !isFinishing && !isDestroyed) {
            applySystemBarAppearance(currentTheme())
        }
    }

    private fun ensurePreviewFeedbackDriver(): AndroidKeyFeedbackDriver {
        val existing = previewFeedbackDriver
        if (existing != null) return existing
        val extraStore = SettingsDependencies.extraPrefsStore
        return AndroidKeyFeedbackDriver(
            context = this,
            soundVolumeProvider = { extraStore.soundVolume.value },
            hapticStrengthProvider = { extraStore.hapticStrength.value },
        ).also { previewFeedbackDriver = it }
    }

    override fun onDestroy() {
        outgoingPageView?.animate()?.cancel()
        outgoingPageView = null
        detachActiveScrollListener()
        previewFeedbackDriver?.release()
        previewFeedbackDriver = null
        activeReauthDialog?.dismiss()
        activeReauthDialog = null
        activeUpdateDownloadJob?.cancel()
        activeUpdateDownloadJob = null
        activeUpdateDialog?.dismiss()
        activeUpdateDialog = null
        pendingAiConfigExportPassword?.let { java.util.Arrays.fill(it, '\u0000') }
        pendingAiConfigExportPassword = null
        activeSceneGridRefresher = null
        activeSkinPreviewView = null
        cachedPreviewCustomBgBmp = null
        cachedPreviewFloatIconBmp = null
        cachedInstalledApps = null
        activityScope.cancel()
        super.onDestroy()
    }

    private fun currentTheme(): ZeroClipTheme {
        val skinState = SettingsDependencies.extraPrefsStore.currentSkinState()
        return ZeroClipTheme.ofSkin(
            skin = skinState.activeSkin,
            customBgEnabled = skinState.customBgEnabled,
            effectiveIsDark = skinState.effectiveIsDark,
        )
    }

    private fun currentThemeKey(): String {
        val s = SettingsDependencies.extraPrefsStore.currentSkinState()
        return "${s.skinId}|${s.customBgEnabled}|${s.effectiveIsDark}"
    }

    private fun navigateTo(route: SettingsViewRoute) {
        activeScrollView?.let { routeScrollY[currentRoute] = it.scrollY }
        if (route != currentRoute) {
            routeBackStack.addLast(currentRoute)
            currentRoute = route
            renderCurrentRoute(preserveScroll = false, transitionDir = 1)
        } else {
            renderCurrentRoute(preserveScroll = true, transitionDir = 0)
        }
    }

    private fun navigateBack() {
        val leavingRoute = currentRoute
        activeScrollView?.let { routeScrollY[leavingRoute] = it.scrollY }
        val popped = if (routeBackStack.isNotEmpty()) routeBackStack.removeLast() else null
        val target = popped ?: resolveParentRoute(leavingRoute)
        if (target == null) {
            finish()
            return
        }
        if (leavingRoute == SettingsViewRoute.PROVIDER_EDITOR) {
            byokController.refresh()
        }
        if (target == SettingsViewRoute.OVERVIEW) {
            overviewController.refresh()
        }
        currentRoute = target
        renderCurrentRoute(preserveScroll = true, transitionDir = -1)
    }

    private fun detachActiveScrollListener() {
        val listener = activeScrollListener ?: return
        val scroll = activeScrollView
        if (scroll != null && scroll.viewTreeObserver.isAlive) {
            scroll.viewTreeObserver.removeOnScrollChangedListener(listener)
        }
        activeScrollListener = null
    }

    private fun ensureShellInitialized(theme: ZeroClipTheme) {
        if (shellInitialized) return
        rootContainer = ZeroClipComponents.createPageRoot(this, theme).apply {
            descendantFocusability = ViewGroup.FOCUS_BEFORE_DESCENDANTS
            isFocusable = true
            isFocusableInTouchMode = true
        }
        headerViews = ZeroClipComponents.createHeader(
            context = this,
            theme = theme,
            title = "TypeNeo",
            rightText = "v${BuildConfig.VERSION_NAME}",
            showBack = true,
            onBack = ::navigateBack,
        )
        val headerContainer = headerViews.container
        baseHeaderPadL = headerContainer.paddingLeft
        baseHeaderPadT = headerContainer.paddingTop
        baseHeaderPadR = headerContainer.paddingRight
        baseHeaderPadB = headerContainer.paddingBottom
        baseHeaderMinH = headerContainer.minimumHeight
        val insetsMask = WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout()
        fun applyCachedInsets(targetRoot: View, bars: Insets) {
            targetRoot.setPadding(bars.left, 0, bars.right, bars.bottom)
            headerContainer.setPadding(baseHeaderPadL, baseHeaderPadT + bars.top, baseHeaderPadR, baseHeaderPadB)
            headerContainer.minimumHeight = baseHeaderMinH + bars.top
        }
        if (lastSystemBarsInsets == Insets.NONE) {
            ViewCompat.getRootWindowInsets(window.decorView)?.getInsets(insetsMask)?.let { live ->
                if (live != Insets.NONE) {
                    lastSystemBarsInsets = live
                }
            }
        }
        applyCachedInsets(rootContainer, lastSystemBarsInsets)
        ViewCompat.setOnApplyWindowInsetsListener(rootContainer) { v, insets ->
            val bars = insets.getInsets(insetsMask)
            lastSystemBarsInsets = bars
            applyCachedInsets(v, bars)
            insets
        }
        rootContainer.addView(headerContainer)

        headerDividerView = ZeroClipComponents.createFullDivider(this, theme).apply {
            alpha = 0f
        }
        rootContainer.addView(headerDividerView)

        contentHost = FrameLayout(this).apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                0,
                1f,
            )
            clipChildren = false
            clipToPadding = false
        }
        rootContainer.addView(contentHost)
        setContentView(rootContainer)
        if (rootContainer.isAttachedToWindow) {
            ViewCompat.requestApplyInsets(rootContainer)
        } else {
            rootContainer.addOnAttachStateChangeListener(
                object : View.OnAttachStateChangeListener {
                    override fun onViewAttachedToWindow(v: View) {
                        v.removeOnAttachStateChangeListener(this)
                        ViewCompat.requestApplyInsets(v)
                    }

                    override fun onViewDetachedFromWindow(v: View) = Unit
                },
            )
            ViewCompat.requestApplyInsets(rootContainer)
        }
        shellInitialized = true
    }

    private fun updateShellThemeAndHeader(
        theme: ZeroClipTheme,
        title: String,
        rightText: String?,
        showBack: Boolean,
    ) {
        ZeroClipComponents.applyPageRootBackground(rootContainer, theme)
        headerViews.container.setBackgroundColor(theme.headerBg)
        headerViews.titleView.text = title
        headerViews.titleView.setTextColor(theme.text)
        headerViews.rightView.text = rightText.orEmpty()
        headerViews.rightView.setTextColor(theme.subText)
        headerViews.rightView.visibility = if (rightText.isNullOrBlank()) View.GONE else View.VISIBLE
        headerViews.backButton.visibility = if (showBack) View.VISIBLE else View.GONE
        headerViews.backIconDrawable.setTintColor(theme.text)
        headerViews.backButton.background = ZeroClipComponents.pressableRoundedBg(
            fillColor = Color.TRANSPARENT,
            radiusPx = ZeroClipComponents.dpF(this, 22f),
            rippleColor = ZeroClipComponents.defaultRippleColor(theme),
        )
        headerDividerView.setBackgroundColor(ZeroClipComponents.softDividerColor(theme))
    }

    private fun applySystemBarAppearance(theme: ZeroClipTheme) {
        WindowCompat.setDecorFitsSystemWindows(window, false)
        window.setBackgroundDrawable(ColorDrawable(theme.bg))
        @Suppress("DEPRECATION")
        window.statusBarColor = Color.TRANSPARENT
        @Suppress("DEPRECATION")
        window.navigationBarColor = theme.bgColors.lastOrNull() ?: theme.bg
        val lightIcons = !theme.isDark
        val applyController = {
            WindowInsetsControllerCompat(window, window.decorView).apply {
                isAppearanceLightStatusBars = lightIcons
                isAppearanceLightNavigationBars = lightIcons
            }
        }
        applyController()
        window.decorView.post {
            if (!isFinishing && !isDestroyed) {
                applyController()
            }
        }
    }

    private fun renderCurrentRoute(preserveScroll: Boolean = true, transitionDir: Int = 0) {
        val prevRoute = lastRenderedRoute
        val prevPage = activeScrollView
        if (prevRoute != null && prevPage != null) {
            routeScrollY[prevRoute] = prevPage.scrollY
        }
        detachActiveScrollListener()
        outgoingPageView?.let { outView ->
            outView.animate().cancel()
            contentHost.removeView(outView)
            outgoingPageView = null
        }

        val targetScrollY = if (preserveScroll) {
            routeScrollY[currentRoute] ?: 0
        } else {
            routeScrollY[currentRoute] = 0
            0
        }
        rewriteStylesSectionView = null
        activeSceneGridRefresher = null
        activeSkinPreviewView = null
        downloadingPackViews.clear()

        val theme = currentTheme()
        lastRenderedThemeKey = currentThemeKey()
        ensureShellInitialized(theme)

        val sectionTarget = pendingScrollToSection
        if (sectionTarget == "rewrite_styles" && currentRoute != SettingsViewRoute.BYOK_GATEWAY) {
            currentRoute = SettingsViewRoute.BYOK_GATEWAY
        }

        val (title, rightText, showBack) = when (currentRoute) {
            SettingsViewRoute.OVERVIEW -> {
                overviewController.refresh()
                Triple("TypeNeo", "v${BuildConfig.VERSION_NAME}", true)
            }
            SettingsViewRoute.KEYBOARD_UX -> {
                overviewController.refresh()
                Triple("键盘与输入体验", "双拼 / 手感", true)
            }
            SettingsViewRoute.KEYBOARD_SKINS -> {
                val skinName = KeyboardSkinCatalog.byId(SettingsDependencies.extraPrefsStore.skinId.value).name
                Triple("皮肤与外观", skinName, true)
            }
            SettingsViewRoute.APP_SCENES -> {
                val assignedCount = SettingsDependencies.extraPrefsStore.perAppSceneOverrides.value.size
                Triple("应用场景管理", "$assignedCount 个已指定", true)
            }
            SettingsViewRoute.VOICE_AND_MEETING -> {
                overviewController.refresh()
                val presetBadge = overviewController.state.value.activeVoiceSolution.badge
                Triple("语音与会议方案", presetBadge, true)
            }
            SettingsViewRoute.BYOK_GATEWAY -> {
                byokController.refresh()
                val st = byokController.state.value
                val configured = st.providers.count { it.hasCredential }
                Triple("AI 服务与模型", "$configured/${st.providers.size} 已配置", true)
            }
            SettingsViewRoute.PROVIDER_EDITOR -> {
                val st = editorController.state.value
                val header = if (st.isNew) "添加自定义供应商" else "配置 ${st.name}"
                val tag = if (st.isBuiltinPreset) "预设" else "自定义"
                Triple(header, tag, true)
            }
            SettingsViewRoute.DICT_MANAGER -> {
                dictController.refresh()
                val wordsWan = String.format(Locale.ROOT, "%.2f 万词", dictController.state.value.totalActiveWords / 10000.0)
                Triple("词库、习惯与备份", wordsWan, true)
            }
            SettingsViewRoute.PRIVACY_AND_DIAG -> {
                overviewController.refresh()
                Triple("隐私保护与运行状态", "安全 / 诊断", true)
            }
        }

        updateShellThemeAndHeader(theme, title, rightText, showBack)

        val (scroll, content) = ZeroClipComponents.createScrollBody(this, theme)
        scroll.layoutParams = FrameLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT,
            ViewGroup.LayoutParams.MATCH_PARENT,
        )
        activeScrollView = scroll
        scrollContent = content

        when (currentRoute) {
            SettingsViewRoute.OVERVIEW -> renderOverviewView(theme, content)
            SettingsViewRoute.KEYBOARD_UX -> renderKeyboardUxView(theme, content)
            SettingsViewRoute.KEYBOARD_SKINS -> renderKeyboardSkinsView(theme, content)
            SettingsViewRoute.APP_SCENES -> renderAppScenesView(theme, content)
            SettingsViewRoute.VOICE_AND_MEETING -> renderVoiceAndMeetingView(theme, content)
            SettingsViewRoute.BYOK_GATEWAY -> renderByokGatewayView(theme, content)
            SettingsViewRoute.PROVIDER_EDITOR -> renderProviderEditorView(theme, content)
            SettingsViewRoute.DICT_MANAGER -> renderDictManagerView(theme, content)
            SettingsViewRoute.PRIVACY_AND_DIAG -> renderPrivacyAndDiagView(theme, content)
        }

        val dividerRangePx = ZeroClipComponents.dpF(this, 16f).coerceAtLeast(1f)
        headerDividerView.alpha = (targetScrollY / dividerRangePx).coerceIn(0f, 1f)
        val scrollListener = android.view.ViewTreeObserver.OnScrollChangedListener {
            headerDividerView.alpha = (scroll.scrollY / dividerRangePx).coerceIn(0f, 1f)
        }
        activeScrollListener = scrollListener
        scroll.viewTreeObserver.addOnScrollChangedListener(scrollListener)

        val shouldAnimate = transitionDir != 0 && prevPage != null && prevRoute != null && prevRoute != currentRoute && prevPage.parent === contentHost
        if (shouldAnimate && prevPage != null) {
            val shiftPx = ZeroClipComponents.dpF(this, 24f)
            val enterOffset = if (transitionDir > 0) shiftPx else -shiftPx
            val exitOffset = if (transitionDir > 0) -shiftPx * 0.45f else shiftPx * 0.45f
            outgoingPageView = prevPage
            scroll.alpha = 0f
            scroll.translationX = enterOffset
            contentHost.addView(scroll)
            val interp = android.view.animation.DecelerateInterpolator(2.2f)
            prevPage.animate()
                .alpha(0f)
                .translationX(exitOffset)
                .setDuration(150L)
                .setInterpolator(interp)
                .withEndAction {
                    if (outgoingPageView === prevPage) {
                        outgoingPageView = null
                    }
                    contentHost.removeView(prevPage)
                }
                .start()
            scroll.animate()
                .alpha(1f)
                .translationX(0f)
                .setDuration(180L)
                .setInterpolator(interp)
                .start()
        } else {
            contentHost.removeAllViews()
            contentHost.addView(scroll)
        }

        lastRenderedRoute = currentRoute
        applySystemBarAppearance(theme)
        rootContainer.requestFocus()

        val activeScrollTarget = pendingScrollToSection
        if (activeScrollTarget == "phrases") {
            pendingScrollToSection = null
            rootContainer.post { showQuickPhraseAddDialog() }
        } else if (activeScrollTarget == "rewrite_styles" && currentRoute == SettingsViewRoute.BYOK_GATEWAY && rewriteStylesSectionView != null) {
            pendingScrollToSection = null
            val anchorView = rewriteStylesSectionView!!
            scroll.viewTreeObserver.addOnGlobalLayoutListener(
                object : android.view.ViewTreeObserver.OnGlobalLayoutListener {
                    override fun onGlobalLayout() {
                        scroll.viewTreeObserver.removeOnGlobalLayoutListener(this)
                        val y = anchorView.top.coerceAtLeast(0)
                        scroll.scrollTo(0, y)
                        routeScrollY[currentRoute] = y
                        headerDividerView.alpha = (y / dividerRangePx).coerceIn(0f, 1f)
                    }
                },
            )
        } else if (preserveScroll && targetScrollY > 0) {
            scroll.viewTreeObserver.addOnGlobalLayoutListener(
                object : android.view.ViewTreeObserver.OnGlobalLayoutListener {
                    override fun onGlobalLayout() {
                        scroll.viewTreeObserver.removeOnGlobalLayoutListener(this)
                        scroll.scrollTo(0, targetScrollY)
                        scroll.post { scroll.scrollTo(0, targetScrollY) }
                    }
                },
            )
        }
    }

    // ==================== View 1: Overview Hub ====================

    private fun renderOverviewView(theme: ZeroClipTheme, container: LinearLayout) {
        val st = overviewController.state.value
        val activePreset = st.activeVoiceSolution
        val skinState = SettingsDependencies.extraPrefsStore.currentSkinState()
        val dictWan = String.format(Locale.ROOT, "%.2f 万词", st.totalDictWords / 10000.0)
        val readyPackCount = st.offlinePacks.count { it.downloaded }

        // 1. Minimalist Zero-Bitmap Brand Hero Card (no mini keyboard, no try-out EditText)
        val heroCard = ZeroClipComponents.createCard(this, theme)
        heroCard.addView(
            ZeroClipComponents.createVerticalBlock(this).apply {
                val topRow = LinearLayout(this@SettingsActivity).apply {
                    orientation = LinearLayout.HORIZONTAL
                    gravity = Gravity.CENTER_VERTICAL
                    layoutParams = LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT,
                        ViewGroup.LayoutParams.WRAP_CONTENT,
                    )
                }
                val titleCol = LinearLayout(this@SettingsActivity).apply {
                    orientation = LinearLayout.VERTICAL
                    layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
                }
                titleCol.addView(
                    TextView(this@SettingsActivity).apply {
                        text = "TypeNeo 输入法"
                        textSize = 18f
                        typeface = Typeface.DEFAULT_BOLD
                        setTextColor(theme.text)
                    },
                )
                titleCol.addView(
                    TextView(this@SettingsActivity).apply {
                        text = "14 键小鹤双拼 · 本地隐私优先"
                        textSize = 12.5f
                        setTextColor(theme.subText)
                        setPadding(0, ZeroClipComponents.dp(this@SettingsActivity, 3), 0, 0)
                    },
                )
                topRow.addView(titleCol)
                topRow.addView(
                    ZeroClipComponents.createBadge(
                        this@SettingsActivity,
                        theme,
                        activePreset.badge,
                        if (activePreset == VoiceSolutionPreset.HYBRID_FLAGSHIP || activePreset == VoiceSolutionPreset.LOCAL_ALL_IN_ONE) {
                            BadgeTone.OK
                        } else {
                            BadgeTone.BLUE
                        },
                    ),
                )
                addView(topRow)
                addView(ZeroClipComponents.createSpacer(this@SettingsActivity, 10))
                addView(
                    ZeroClipComponents.createBodyText(
                        this@SettingsActivity,
                        theme,
                        "语音：${st.asrActualLabel}  ·  AI：${st.thinkRouteLabel}",
                        color = theme.subText,
                    ),
                )
            },
        )
        container.addView(heroCard)

        st.offlineRouteConflictNotice?.let { notice ->
            container.addView(ZeroClipComponents.createSpacer(this, 10))
            container.addView(ZeroClipComponents.createInfoBox(this, theme, notice, BadgeTone.WARN))
        }

        // 2. Two-Column Quick Bento Cards (Skins & Voice/Meeting)
        container.addView(ZeroClipComponents.createSpacer(this, 12))
        val skinSubtitle = if (skinState.customBgEnabled) "自定义背景" else skinState.activeSkin.name
        val bentoRow = ZeroClipComponents.createBentoRow(
            this,
            ZeroClipComponents.createBentoCard(
                context = this,
                theme = theme,
                icon = SettingsIconKind.PALETTE,
                iconColor = theme.accent,
                iconBg = theme.accentSoft,
                title = "皮肤与外观",
                subtitle = skinSubtitle,
                onClick = { navigateTo(SettingsViewRoute.KEYBOARD_SKINS) },
            ),
            ZeroClipComponents.createBentoCard(
                context = this,
                theme = theme,
                icon = SettingsIconKind.VOICE,
                iconColor = theme.success,
                iconBg = theme.successSoft,
                title = "语音与会议",
                subtitle = "${activePreset.badge} · $readyPackCount 个离线包",
                onClick = { navigateTo(SettingsViewRoute.VOICE_AND_MEETING) },
            ),
        )
        container.addView(bentoRow)

        // 3. Group 1: Core Input & AI
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "输入与智能"))
        val coreGroup = ZeroClipComponents.createCard(this, theme)
        coreGroup.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "键盘与输入体验",
                subtitle = "高度、手感、音效震动、模糊音与分应用场景",
                leadingIcon = SettingsIconKind.KEYBOARD,
                leadingTint = theme.accent,
                leadingBg = theme.accentSoft,
                showChevron = true,
                onClick = { navigateTo(SettingsViewRoute.KEYBOARD_UX) },
            ),
        )
        coreGroup.addView(ZeroClipComponents.createInsetDivider(this, theme))
        coreGroup.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "AI 服务与模型",
                subtitle = "帮写：${st.thinkRouteLabel} · 润色：${st.postProcessRouteLabel}",
                leadingIcon = SettingsIconKind.AI_SPARKLE,
                leadingTint = theme.accent,
                leadingBg = theme.accentSoft,
                showChevron = true,
                onClick = { navigateTo(SettingsViewRoute.BYOK_GATEWAY) },
            ),
        )
        coreGroup.addView(ZeroClipComponents.createInsetDivider(this, theme))
        coreGroup.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "词库、习惯与备份",
                subtitle = "$dictWan · 精选词包、每日热词与加密备份",
                leadingIcon = SettingsIconKind.DICT,
                leadingTint = theme.success,
                leadingBg = theme.successSoft,
                showChevron = true,
                onClick = { navigateTo(SettingsViewRoute.DICT_MANAGER) },
            ),
        )
        container.addView(coreGroup)

        // 4. Group 2: Privacy & About
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "隐私与关于"))
        val sysGroup = ZeroClipComponents.createCard(this, theme)
        sysGroup.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "隐私保护与运行状态",
                subtitle = "敏感信息脱敏、离线引擎回收、配置迁移与内存诊断",
                leadingIcon = SettingsIconKind.SHIELD,
                leadingTint = theme.subText,
                leadingBg = theme.mutedBg,
                showChevron = true,
                onClick = { navigateTo(SettingsViewRoute.PRIVACY_AND_DIAG) },
            ),
        )
        sysGroup.addView(ZeroClipComponents.createInsetDivider(this, theme))
        val versionLabel = "v${BuildConfig.VERSION_NAME}"
        val hasCachedUpdate = updateManager.shouldShowUpdateBadge(BuildConfig.VERSION_NAME)
        val cachedTag = updateManager.getCachedLatestTag()
        val updateBadgeText = if (hasCachedUpdate && cachedTag.isNotBlank()) {
            "新版本 v${AppUpdateManager.stripVersionPrefix(cachedTag)}"
        } else {
            versionLabel
        }
        val updateSubtitle = if (hasCachedUpdate && cachedTag.isNotBlank()) {
            "当前 $versionLabel · 发现新版本，点击查看更新日志并下载"
        } else {
            "当前 $versionLabel · 点击检查更新或配置镜像加速"
        }
        sysGroup.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "版本与更新",
                subtitle = updateSubtitle,
                leadingIcon = SettingsIconKind.UPDATE,
                leadingTint = if (hasCachedUpdate) theme.success else theme.subText,
                leadingBg = if (hasCachedUpdate) theme.successSoft else theme.mutedBg,
                trailing = ZeroClipComponents.createBadge(
                    this,
                    theme,
                    updateBadgeText,
                    if (hasCachedUpdate) BadgeTone.OK else BadgeTone.MUTED,
                ),
                onClick = { triggerManualUpdateCheck() },
            ),
        )
        container.addView(sysGroup)

        maybeRunDailySilentUpdateCheck()

        st.statusMessage?.let { msg ->
            container.addView(ZeroClipComponents.createSpacer(this, 10))
            container.addView(ZeroClipComponents.createInfoBox(this, theme, msg, BadgeTone.BLUE))
        }
    }


    // ==================== View 1B: Keyboard & Input UX ====================

    private fun renderKeyboardUxView(theme: ZeroClipTheme, container: LinearLayout) {
        val st = overviewController.state.value
        val prefs = st.prefs

        // 1. 外观与布局
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "外观与布局"))
        val uiCard = ZeroClipComponents.createCard(this, theme)
        val extraSkinState = SettingsDependencies.extraPrefsStore.currentSkinState()
        val skinSummary = buildString {
            append("当前：").append(extraSkinState.activeSkin.name)
            if (extraSkinState.customBgEnabled) append(" · 自定义背景")
            if (extraSkinState.customFloatIconEnabled) append(" · 自定义悬浮图标")
        }
        uiCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "皮肤与自定义背景",
                subtitle = "$skinSummary（含悬浮窗与会议卡片联动）",
                showChevron = true,
                onClick = { navigateTo(SettingsViewRoute.KEYBOARD_SKINS) },
            ),
        )
        uiCard.addView(ZeroClipComponents.createDivider(this, theme))
        uiCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "夜间模式",
                subtitle = "主键盘、面板与设置页同步切换深色主题",
                trailing = ZeroClipComponents.createSwitch(this, prefs.darkMode, theme = theme) { enabled ->
                    overviewController.setDarkMode(enabled)
                    if (!SettingsDependencies.extraPrefsStore.customBgEnabled.value) {
                        SettingsDependencies.extraPrefsStore.syncSkinForDarkMode(enabled)
                    }
                    renderCurrentRoute(preserveScroll = true)
                },
            ),
        )
        uiCard.addView(ZeroClipComponents.createDivider(this, theme))
        uiCard.addView(
            ZeroClipComponents.createVerticalBlock(this).apply {
                addView(ZeroClipComponents.createLabel(this@SettingsActivity, theme, "键盘高度"))
                addView(
                    ZeroClipComponents.createBodyText(
                        this@SettingsActivity,
                        theme,
                        "包含顶栏与底部留白的总高度（240 / 268 / 296 dp）",
                    ),
                )
                addView(
                    ZeroClipComponents.createSegmentedControl(
                        this@SettingsActivity,
                        theme,
                        listOf(
                            KeyboardHeightTier.COMPACT.name to "紧凑",
                            KeyboardHeightTier.STANDARD.name to "标准",
                            KeyboardHeightTier.TALL.name to "舒适",
                        ),
                        prefs.heightTier.name,
                    ) { key ->
                        overviewController.setHeightTier(KeyboardHeightTier.valueOf(key))
                    },
                )
            },
        )
        uiCard.addView(ZeroClipComponents.createDivider(this, theme))
        val opacityOptions = listOf("0.82" to "82%", "0.92" to "92%", "1.0" to "100%")
        val selectedOpacityKey = opacityOptions.minByOrNull { (k, _) ->
            kotlin.math.abs(k.toFloat() - prefs.opacity)
        }?.first ?: "1.0"
        uiCard.addView(
            ZeroClipComponents.createVerticalBlock(this).apply {
                addView(ZeroClipComponents.createLabel(this@SettingsActivity, theme, "键盘透明度"))
                addView(
                    ZeroClipComponents.createSegmentedControl(
                        this@SettingsActivity,
                        theme,
                        opacityOptions,
                        selectedOpacityKey,
                    ) { key ->
                        overviewController.setOpacity(key.toFloat())
                    },
                )
            },
        )
        uiCard.addView(ZeroClipComponents.createDivider(this, theme))
        uiCard.addView(
            ZeroClipComponents.createVerticalBlock(this).apply {
                addView(ZeroClipComponents.createLabel(this@SettingsActivity, theme, "单手模式"))
                addView(
                    ZeroClipComponents.createSegmentedControl(
                        this@SettingsActivity,
                        theme,
                        listOf(
                            HandModePref.OFF.name to "关闭",
                            HandModePref.LEFT.name to "靠左",
                            HandModePref.RIGHT.name to "靠右",
                        ),
                        prefs.handMode.name,
                    ) { key ->
                        overviewController.setHandMode(HandModePref.valueOf(key))
                    },
                )
            },
        )
        uiCard.addView(ZeroClipComponents.createDivider(this, theme))
        uiCard.addView(
            ZeroClipComponents.createSliderRow(
                context = this,
                theme = theme,
                title = "键面字号",
                initialPercent = ((if (prefs.keyFontScale.isFinite()) prefs.keyFontScale else 1.0f).coerceIn(0.80f, 1.30f) * 100f).roundToInt(),
                minValue = 80,
                maxValue = 130,
                defaultValue = 100,
                valueFormatter = { pct -> if (pct == 100) "100% · 标准" else "${pct}%" },
                onProgressChanged = { pct ->
                    overviewController.setKeyFontScale(pct / 100f)
                },
                onStopTracking = { pct ->
                    overviewController.setKeyFontScale(pct / 100f)
                },
            ),
        )
        uiCard.addView(ZeroClipComponents.createDivider(this, theme))
        val extraStore = SettingsDependencies.extraPrefsStore
        uiCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "按键显示声母/韵母辅助",
                subtitle = "开启后在 14 键每个字母下沿显示对应小鹤双拼韵母/声母",
                trailing = ZeroClipComponents.createSwitch(this, extraStore.showShuangpinHints.value, theme = theme) {
                    extraStore.setShowShuangpinHints(it)
                    showToast(if (it) "已开启按键声韵母辅助" else "已关闭按键声韵母辅助")
                },
            ),
        )
        uiCard.addView(ZeroClipComponents.createDivider(this, theme))
        if (prefs.soundOn || prefs.vibrateOn) {
            ensurePreviewFeedbackDriver()
        }
        var soundSwitchView: JellySwitchView? = null
        val soundSliderDivider = ZeroClipComponents.createDivider(this, theme).apply {
            visibility = if (prefs.soundOn) View.VISIBLE else View.GONE
        }
        val soundSliderRow = ZeroClipComponents.createSliderRow(
            context = this,
            theme = theme,
            title = "按键声音大小",
            initialPercent = (extraStore.soundVolume.value * 100f).roundToInt().coerceIn(0, 100),
            defaultValue = (ExtraImePrefsStore.DEFAULT_SOUND_VOLUME * 100f).roundToInt(),
            onProgressChanged = { pct ->
                extraStore.setSoundVolume(pct / 100f)
                val curOn = overviewController.state.value.prefs.soundOn
                if (pct == 0 && curOn) {
                    overviewController.setSoundOn(false)
                    soundSwitchView?.setChecked(false, animate = true, notifyListener = false)
                } else if (pct > 0 && !curOn) {
                    overviewController.setSoundOn(true)
                    soundSwitchView?.setChecked(true, animate = true, notifyListener = false)
                }
            },
            onStopTracking = { pct ->
                if (pct == 0) {
                    soundSliderDivider.visibility = View.GONE
                    // Keep slider visible? Collapse gently when volume hits 0
                    renderCurrentRoute(preserveScroll = true)
                } else {
                    ensurePreviewFeedbackDriver().playClickSound(KeyFeedbackKind.LETTER)
                }
            },
        ).apply {
            visibility = if (prefs.soundOn) View.VISIBLE else View.GONE
        }
        soundSwitchView = ZeroClipComponents.createSwitch(this, prefs.soundOn, theme = theme) { checked ->
            if (checked && extraStore.soundVolume.value <= 0.005f) {
                extraStore.setSoundVolume(ExtraImePrefsStore.DEFAULT_SOUND_VOLUME)
            }
            overviewController.setSoundOn(checked)
            val vis = if (checked) View.VISIBLE else View.GONE
            soundSliderDivider.visibility = vis
            soundSliderRow.visibility = vis
        }
        uiCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "按键轻击音效",
                subtitle = "点击键面时播放清脆短促按键提示音",
                trailing = soundSwitchView,
            ),
        )
        uiCard.addView(soundSliderDivider)
        uiCard.addView(soundSliderRow)

        uiCard.addView(ZeroClipComponents.createDivider(this, theme))
        var vibrateSwitchView: JellySwitchView? = null
        val vibrateSliderDivider = ZeroClipComponents.createDivider(this, theme).apply {
            visibility = if (prefs.vibrateOn) View.VISIBLE else View.GONE
        }
        val vibrateSliderRow = ZeroClipComponents.createSliderRow(
            context = this,
            theme = theme,
            title = "震动强度",
            initialPercent = (extraStore.hapticStrength.value * 100f).roundToInt().coerceIn(0, 100),
            defaultValue = (ExtraImePrefsStore.DEFAULT_HAPTIC_STRENGTH * 100f).roundToInt(),
            onProgressChanged = { pct ->
                extraStore.setHapticStrength(pct / 100f)
                val curOn = overviewController.state.value.prefs.vibrateOn
                if (pct == 0 && curOn) {
                    overviewController.setVibrateOn(false)
                    vibrateSwitchView?.setChecked(false, animate = true, notifyListener = false)
                } else if (pct > 0 && !curOn) {
                    overviewController.setVibrateOn(true)
                    vibrateSwitchView?.setChecked(true, animate = true, notifyListener = false)
                }
            },
            onStopTracking = { pct ->
                extraStore.setHapticStrength(pct / 100f)
                if (pct == 0) {
                    vibrateSliderDivider.visibility = View.GONE
                    renderCurrentRoute(preserveScroll = true)
                } else {
                    ensurePreviewFeedbackDriver().performClickHaptic(KeyFeedbackKind.LETTER)
                }
            },
        ).apply {
            visibility = if (prefs.vibrateOn) View.VISIBLE else View.GONE
        }
        vibrateSwitchView = ZeroClipComponents.createSwitch(this, prefs.vibrateOn, theme = theme) { checked ->
            if (checked && extraStore.hapticStrength.value <= 0.005f) {
                extraStore.setHapticStrength(ExtraImePrefsStore.DEFAULT_HAPTIC_STRENGTH)
            }
            overviewController.setVibrateOn(checked)
            val vis = if (checked) View.VISIBLE else View.GONE
            vibrateSliderDivider.visibility = vis
            vibrateSliderRow.visibility = vis
        }
        uiCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "触感振动反馈",
                subtitle = "针对线性马达优化的 Taptic 级短促轻点手感",
                trailing = vibrateSwitchView,
            ),
        )
        uiCard.addView(vibrateSliderDivider)
        uiCard.addView(vibrateSliderRow)
        container.addView(uiCard)

        // 2. 智能输入
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "智能输入"))
        val coreCard = ZeroClipComponents.createCard(this, theme)
        coreCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "符号智能联想",
                subtitle = "输入 @ 或 . 时提示常见邮箱与域名后缀",
                trailing = ZeroClipComponents.createSwitch(this, prefs.suffixSuggestOn, theme = theme) {
                    overviewController.setSuffixSuggestOn(it)
                },
            ),
        )
        coreCard.addView(ZeroClipComponents.createDivider(this, theme))
        coreCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "英文 26 键句首自动大写",
                subtitle = "按输入框规则自动切换大小写，密码与邮箱框自动关闭",
                trailing = ZeroClipComponents.createSwitch(this, prefs.autoCapsOn, theme = theme) {
                    overviewController.setAutoCapsOn(it)
                },
            ),
        )
        coreCard.addView(ZeroClipComponents.createDivider(this, theme))
        coreCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "智能联想候选",
                subtitle = "打完词后结合上下文自动推荐后续词（仅点击上屏，不抢空格）",
                trailing = ZeroClipComponents.createSwitch(
                    this,
                    extraStore.nextWordPredictionOn.value,
                    theme = theme,
                ) {
                    extraStore.setNextWordPredictionOn(it)
                },
            ),
        )
        container.addView(coreCard)

        // 3. 模糊音设置（默认开启 in ↔ ing）
        renderFuzzyPinyinCard(theme, container)

        // 4. 按应用自动切换场景（标点 / 语音风格）
        renderPerAppSceneCard(theme, container)

        // 5. 验证码快捷填入（通知监听为主 + 可选短信直读兜底，纯本地零上传）
        renderOtpAutoFillCard(theme, container)

        // 6. 渐进式披露：高级输入选项（默认折叠，保留全部安全默认值）
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "高级输入选项"))
        val advCard = ZeroClipComponents.createCard(this, theme)
        advCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "高级输入选项",
                subtitle = if (showAdvancedInputExpanded) {
                    "点击收起专家布局、拼音栏、热区校准与智能精排选项"
                } else {
                    "14 键布局、音节筛选栏、拼音栏防抖、热区校准、英文白名单与智能精排"
                },
                trailing = ZeroClipComponents.createBadge(
                    this,
                    theme,
                    if (showAdvancedInputExpanded) "收起 ▲" else "展开 ▼",
                    BadgeTone.MUTED,
                ),
                onClick = {
                    showAdvancedInputExpanded = !showAdvancedInputExpanded
                    renderCurrentRoute(preserveScroll = true)
                },
            ),
        )
        if (showAdvancedInputExpanded) {
            advCard.addView(ZeroClipComponents.createDivider(this, theme))
            advCard.addView(
                ZeroClipComponents.createVerticalBlock(this).apply {
                    addView(ZeroClipComponents.createLabel(this@SettingsActivity, theme, "中文 14 键布局"))
                    addView(
                        ZeroClipComponents.createBodyText(
                            this@SettingsActivity,
                            theme,
                            "可切换标准 QWERTY 14 键或低冲突实验布局",
                        ),
                    )
                    addView(
                        ZeroClipComponents.createSegmentedControl(
                            this@SettingsActivity,
                            theme,
                            listOf(
                                LayoutPref.STANDARD_14.name to "标准 14 键",
                                LayoutPref.LOW_CONFLICT_14.name to "低冲突 14 键",
                            ),
                            prefs.layout.name,
                        ) { key ->
                            overviewController.setLayout(LayoutPref.valueOf(key))
                        },
                    )
                },
            )
            advCard.addView(ZeroClipComponents.createDivider(this, theme))
            advCard.addView(
                ZeroClipComponents.createVerticalBlock(this).apply {
                    addView(ZeroClipComponents.createLabel(this@SettingsActivity, theme, "音节筛选栏"))
                    addView(
                        ZeroClipComponents.createSegmentedControl(
                            this@SettingsActivity,
                            theme,
                            listOf(
                                SylRailPolicy.EXPAND_ONLY.name to "展开态",
                                SylRailPolicy.ALWAYS_RESERVED.name to "常驻",
                                SylRailPolicy.HIDDEN.name to "隐藏",
                            ),
                            prefs.sylRailPolicy.name,
                        ) { key ->
                            overviewController.setSylRailPolicy(SylRailPolicy.valueOf(key))
                        },
                    )
                },
            )
            advCard.addView(ZeroClipComponents.createDivider(this, theme))
            advCard.addView(
                ZeroClipComponents.createVerticalBlock(this).apply {
                    addView(ZeroClipComponents.createLabel(this@SettingsActivity, theme, "拼音栏显示方式（防抖动）"))
                    addView(
                        ZeroClipComponents.createBodyText(
                            this@SettingsActivity,
                            theme,
                            "悬浮透明可与输入框无缝贴合且不跳动；内嵌进顶栏不重叠输入框",
                        ),
                    )
                    addView(
                        ZeroClipComponents.createSegmentedControl(
                            this@SettingsActivity,
                            theme,
                            listOf(
                                PinyinBarStyle.FIXED_SLOT.name to "悬浮透明",
                                PinyinBarStyle.INLINE_TOPBAR.name to "内嵌进顶栏",
                            ),
                            extraStore.pinyinBarStyle.value.name,
                        ) { key ->
                            extraStore.setPinyinBarStyle(PinyinBarStyle.valueOf(key))
                            showToast("已切换拼音栏显示方式")
                        },
                    )
                },
            )
            advCard.addView(ZeroClipComponents.createDivider(this, theme))
            advCard.addView(
                ZeroClipComponents.createRow(
                    this,
                    theme,
                    title = "分场景触控热区校准",
                    subtitle = "按布局与握持姿势自动微调按键热区",
                    trailing = ZeroClipComponents.createSwitch(this, prefs.touchCalibOn, theme = theme) {
                        overviewController.setTouchCalibOn(it)
                    },
                ),
            )
            advCard.addView(ZeroClipComponents.createDivider(this, theme))
            advCard.addView(
                ZeroClipComponents.createRow(
                    this,
                    theme,
                    title = "中文态高频英文白名单",
                    subtitle = "中文输入时保留常见英文词作为次选候选（如 OK / AI / PDF）",
                    trailing = ZeroClipComponents.createSwitch(this, prefs.enWhitelistOn, theme = theme) {
                        overviewController.setEnWhitelistOn(it)
                    },
                ),
            )
            advCard.addView(ZeroClipComponents.createDivider(this, theme))
            val rerankLoaded = SettingsDependencies.neuralRerankLoadedReader()
            val rerankSubtitle = when {
                !prefs.neuralRerankOn -> "已关闭，当前仅使用本地基础排序"
                rerankLoaded -> "结合上下文后台静默优化候选排序 · 已开启"
                else -> "结合上下文后台静默优化候选排序 · 待加载"
            }
            advCard.addView(
                ZeroClipComponents.createRow(
                    this,
                    theme,
                    title = "端侧智能精排",
                    subtitle = rerankSubtitle,
                    trailing = ZeroClipComponents.createSwitch(this, prefs.neuralRerankOn, theme = theme) {
                        overviewController.setNeuralRerankOn(it)
                        renderCurrentRoute(preserveScroll = true)
                    },
                ),
            )
        }
        container.addView(advCard)
    }

    private fun renderPerAppSceneCard(theme: ZeroClipTheme, container: LinearLayout) {
        val extraStore = SettingsDependencies.extraPrefsStore
        val autoOn = extraStore.perAppSceneAutoOn.value
        val overrides = extraStore.perAppSceneOverrides.value
        val chatCount = overrides.values.count { it == AppSceneKind.CHAT }
        val docCount = overrides.values.count { it == AppSceneKind.DOC_FORMAL }
        val codeCount = overrides.values.count { it == AppSceneKind.CODE_TERMINAL }
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "按应用自动切换场景"))
        val card = ZeroClipComponents.createCard(this, theme)
        card.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "按应用自动切换场景（标点/语音风格）",
                subtitle = "聊天去除语音句尾句号，文档正式措辞，代码/终端与网址邮箱自动切换半角标点（仅本地记录最近应用）",
                trailing = ZeroClipComponents.createSwitch(
                    this,
                    autoOn,
                    theme = theme,
                ) {
                    extraStore.setPerAppSceneAutoOn(it)
                    renderCurrentRoute(preserveScroll = true)
                },
            ),
        )
        card.addView(ZeroClipComponents.createDivider(this, theme))
        val summarySub = if (autoOn) {
            "聊天社交 $chatCount 个 · 公文文档 $docCount 个 · 代码终端 $codeCount 个（同一应用仅归属一个场景）"
        } else {
            "开关已关闭，点击仍可预设各场景应用"
        }
        card.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "管理各场景应用（图标勾选）",
                subtitle = summarySub,
                showChevron = true,
                onClick = { navigateTo(SettingsViewRoute.APP_SCENES) },
            ),
        )
        container.addView(card)
    }

    private fun shortScenePillLabel(kind: AppSceneKind): String = when (kind) {
        AppSceneKind.CHAT -> "聊天"
        AppSceneKind.DOC_FORMAL -> "文档"
        AppSceneKind.CODE_TERMINAL -> "代码"
        AppSceneKind.GENERAL -> "默认"
    }

    private fun sceneBehaviorHint(kind: AppSceneKind): String = when (kind) {
        AppSceneKind.CHAT -> "语音去句末句号，语气自然简短，中文全角标点"
        AppSceneKind.DOC_FORMAL -> "正式措辞并保留句末标点，适合公文、邮件与文档"
        AppSceneKind.CODE_TERMINAL -> "自动切换半角标点，适合终端、编辑器与代码工具"
        AppSceneKind.GENERAL -> "保持默认标点与语音风格"
    }

    // ==================== View 1C: Keyboard Skins & Custom Background ====================

    private fun renderKeyboardSkinsView(theme: ZeroClipTheme, container: LinearLayout) {
        val extraStore = SettingsDependencies.extraPrefsStore
        val skinState = extraStore.currentSkinState()
        val activeSkin = skinState.activeSkin
        val density = resources.displayMetrics.density

        // 1. Live interactive preview card
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "实时效果预览"))
        val previewCard = ZeroClipComponents.createCard(this, theme)
        val previewWrap = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            val p8 = ZeroClipComponents.dp(this@SettingsActivity, 8)
            setPadding(p8, p8, p8, ZeroClipComponents.dp(this@SettingsActivity, 12))
        }
        val previewView = MiniKeyboardPreviewView(this).apply {
            this.cornerRadiusDp = KeyboardSkinCatalog.computeConcentricRadiusDp(
                outerRadiusDp = ZeroClipDefaults.MODERN_CARD_RADIUS_DP.toFloat(),
                borderWidthDp = 0.5f,
                paddingDp = 8f,
                minRadiusDp = 8f,
            )
            this.skin = activeSkin
            this.customBgEnabled = skinState.customBgEnabled
            this.customBgBitmap = if (skinState.customBgEnabled && cachedPreviewCustomBgRev == skinState.customBgRevision) {
                cachedPreviewCustomBgBmp
            } else {
                null
            }
            this.customFloatIconBitmap = if (skinState.customFloatIconEnabled && cachedPreviewFloatIconRev == skinState.customFloatIconRevision) {
                cachedPreviewFloatIconBmp
            } else {
                null
            }
            this.keyOpacity = skinState.keyOpacity
            this.bgVeilOpacity = skinState.bgVeilOpacity
            this.effectiveIsDark = skinState.effectiveIsDark
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }
        activeSkinPreviewView = previewView
        previewWrap.addView(previewView)

        val statusSummary = TextView(this).apply {
            val pct = (skinState.keyOpacity * 100f).roundToInt()
            val veilPct = (skinState.bgVeilOpacity * 100f).roundToInt()
            val bgMode = if (skinState.customBgEnabled) "自定义背景（遮罩 $veilPct%）" else "预置皮肤「${activeSkin.name}」"
            val floatMode = if (skinState.customFloatIconEnabled) "自定义悬浮图标" else "同步皮肤悬浮图标"
            text = "当前：$bgMode · 键帽不透明度 $pct% · $floatMode"
            textSize = 12f
            setTextColor(theme.subText)
            setPadding(0, (8 * density).toInt(), 0, 0)
        }
        previewWrap.addView(statusSummary)
        previewCard.addView(previewWrap)
        container.addView(previewCard)

        // Load cached custom bitmaps asynchronously on IO without blocking Main
        val needBgLoad = skinState.customBgEnabled &&
            (cachedPreviewCustomBgRev != skinState.customBgRevision || cachedPreviewCustomBgBmp == null)
        val needIconLoad = skinState.customFloatIconEnabled &&
            (cachedPreviewFloatIconRev != skinState.customFloatIconRevision || cachedPreviewFloatIconBmp == null)
        if (needBgLoad || needIconLoad) {
            val bgRevSnapshot = skinState.customBgRevision
            val iconRevSnapshot = skinState.customFloatIconRevision
            activityScope.launch {
                val bgBmp = if (needBgLoad) {
                    withContext(Dispatchers.IO) {
                        CustomSkinMediaStore.loadKeyboardBackground(applicationContext, 960, 540)
                    }
                } else {
                    cachedPreviewCustomBgBmp
                }
                val iconBmp = if (needIconLoad) {
                    withContext(Dispatchers.IO) {
                        CustomSkinMediaStore.loadFloatIcon(applicationContext)
                    }
                } else {
                    cachedPreviewFloatIconBmp
                }
                if (isFinishing || isDestroyed) return@launch
                if (needBgLoad) {
                    cachedPreviewCustomBgRev = bgRevSnapshot
                    cachedPreviewCustomBgBmp = bgBmp
                }
                if (needIconLoad) {
                    cachedPreviewFloatIconRev = iconRevSnapshot
                    cachedPreviewFloatIconBmp = iconBmp
                }
                activeSkinPreviewView?.let { pv ->
                    val latest = extraStore.currentSkinState()
                    if (latest.customBgEnabled) pv.customBgBitmap = cachedPreviewCustomBgBmp
                    pv.customFloatIconBitmap = if (latest.customFloatIconEnabled) cachedPreviewFloatIconBmp else null
                }
            }
        }

        // 2. Preset Skins + Custom Photo 2×3 Balanced Gallery
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "预置皮肤与自定义背景"))
        val presets = KeyboardSkinCatalog.PRESETS
        var idx = 0
        while (idx < presets.size) {
            val rowLayout = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                ).apply { bottomMargin = (10 * density).toInt() }
            }
            for (col in 0 until 2) {
                val spec = presets.getOrNull(idx + col)
                if (spec != null) {
                    val isSelected = !skinState.customBgEnabled && skinState.skinId == spec.id
                    val card = createSkinPresetCard(theme, spec, isSelected, density) {
                        extraStore.setSkinId(spec.id, applyDefaultKeyOpacity = true)
                        if (skinState.customBgEnabled) {
                            extraStore.setCustomBgEnabled(false)
                        }
                        overviewController.setDarkMode(spec.isDark)
                        showToast("已切换皮肤：${spec.name}")
                        renderCurrentRoute(preserveScroll = true)
                    }
                    card.layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 1f).apply {
                        if (col == 0) marginEnd = (6 * density).toInt() else marginStart = (6 * density).toInt()
                    }
                    rowLayout.addView(card)
                } else {
                    val customCard = createCustomBgGalleryCard(theme, skinState.customBgEnabled, density) {
                        pickKeyboardBgLauncher.launch("image/*")
                    }
                    customCard.layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 1f).apply {
                        marginStart = (6 * density).toInt()
                    }
                    rowLayout.addView(customCard)
                }
            }
            container.addView(rowLayout)
            idx += 2
        }

        // 3. Custom Local Photo Background & Independent Opacity Sliders
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "自定义键盘背景与透明度"))
        val bgCard = ZeroClipComponents.createCard(this, theme)
        bgCard.addView(
            ZeroClipComponents.createVerticalBlock(this).apply {
                addView(
                    ZeroClipComponents.createBodyText(
                        this@SettingsActivity,
                        theme,
                        "支持从本地相册选择任意照片作为键盘背景（纯本地存储，零上传）。按键不透明度仅作用于键帽底色，文字与双拼辅码始终保持 100% 清晰。",
                    ),
                )
                val btnRow = LinearLayout(this@SettingsActivity).apply {
                    orientation = LinearLayout.HORIZONTAL
                    layoutParams = LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT,
                        ViewGroup.LayoutParams.WRAP_CONTENT,
                    ).apply { topMargin = (10 * density).toInt() }
                }
                val pickBgBtn = ZeroClipComponents.createButton(
                    this@SettingsActivity,
                    theme,
                    text = if (skinState.customBgEnabled) "更换背景图片" else "选择本地图片",
                    style = ButtonStyle.PRIMARY,
                ) {
                    pickKeyboardBgLauncher.launch("image/*")
                }.apply {
                    layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                        marginEnd = (8 * density).toInt()
                    }
                }
                val resetBgBtn = ZeroClipComponents.createButton(
                    this@SettingsActivity,
                    theme,
                    text = "恢复预置背景",
                    style = ButtonStyle.SECONDARY,
                    enabled = skinState.customBgEnabled,
                ) {
                    if (!skinState.customBgEnabled) {
                        showToast("当前已是预置皮肤背景")
                    } else {
                        CustomSkinMediaStore.clearKeyboardBackground(applicationContext)
                        extraStore.clearCustomBg()
                        cachedPreviewCustomBgBmp = null
                        cachedPreviewCustomBgRev = -1L
                        overviewController.setDarkMode(extraStore.currentSkinState().activeSkin.isDark)
                        showToast("已恢复预置皮肤背景")
                        renderCurrentRoute(preserveScroll = true)
                    }
                }.apply {
                    layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
                }
                btnRow.addView(pickBgBtn)
                btnRow.addView(resetBgBtn)
                addView(btnRow)
            },
        )
        bgCard.addView(ZeroClipComponents.createDivider(this, theme))
        bgCard.addView(
            ZeroClipComponents.createSliderRow(
                context = this,
                theme = theme,
                title = "按键不透明度",
                subtitle = "15%–100%，仅调整键帽底色，文字保持清晰",
                initialPercent = (skinState.keyOpacity * 100f).roundToInt().coerceIn(15, 100),
                minValue = 15,
                maxValue = 100,
                valueFormatter = { "${it}%" },
                onProgressChanged = { pct ->
                    val safePct = pct.coerceIn(15, 100)
                    val op = safePct / 100f
                    activeSkinPreviewView?.keyOpacity = op
                    extraStore.setKeyOpacity(op)
                },
                onStopTracking = { pct ->
                    val safePct = pct.coerceIn(15, 100)
                    val op = safePct / 100f
                    activeSkinPreviewView?.keyOpacity = op
                    extraStore.setKeyOpacity(op)
                },
            ),
        )
        bgCard.addView(ZeroClipComponents.createDivider(this, theme))
        bgCard.addView(
            ZeroClipComponents.createSliderRow(
                context = this,
                theme = theme,
                title = "背景遮罩浓度",
                subtitle = "0%–80%，适度加深遮罩提升照片可读性",
                initialPercent = (skinState.bgVeilOpacity * 100f).roundToInt().coerceIn(0, 80),
                minValue = 0,
                maxValue = 80,
                valueFormatter = { if (it == 0) "关闭" else "${it}%" },
                onProgressChanged = { pct ->
                    val safePct = pct.coerceIn(0, 80)
                    val veil = safePct / 100f
                    activeSkinPreviewView?.bgVeilOpacity = veil
                    extraStore.setBgVeilOpacity(veil)
                },
                onStopTracking = { pct ->
                    val safePct = pct.coerceIn(0, 80)
                    val veil = safePct / 100f
                    activeSkinPreviewView?.bgVeilOpacity = veil
                    extraStore.setBgVeilOpacity(veil)
                },
            ),
        )
        bgCard.addView(ZeroClipComponents.createDivider(this, theme))
        bgCard.addView(
            ZeroClipComponents.createVerticalBlock(this).apply {
                addView(ZeroClipComponents.createLabel(this@SettingsActivity, theme, "自定义背景文字极性"))
                addView(
                    ZeroClipComponents.createSegmentedControl(
                        this@SettingsActivity,
                        theme,
                        CustomBgTextPolarity.entries.map { it.name to it.label },
                        skinState.customBgTextPolarity.name,
                    ) { key ->
                        val nextPolarity = runCatching { CustomBgTextPolarity.valueOf(key) }
                            .getOrDefault(CustomBgTextPolarity.AUTO)
                        extraStore.setCustomBgTextPolarity(nextPolarity)
                        val latest = extraStore.currentSkinState()
                        activeSkinPreviewView?.effectiveIsDark = latest.effectiveIsDark
                        if (latest.customBgEnabled) {
                            overviewController.setDarkMode(latest.effectiveIsDark)
                            renderCurrentRoute(preserveScroll = true)
                        }
                    },
                )
            },
        )
        container.addView(bgCard)

        // 4. Custom Floating Window Icon Upload
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "悬浮窗图标自定义"))
        val floatCard = ZeroClipComponents.createCard(this, theme)
        floatCard.addView(
            ZeroClipComponents.createVerticalBlock(this).apply {
                addView(
                    ZeroClipComponents.createBodyText(
                        this@SettingsActivity,
                        theme,
                        if (skinState.customFloatIconEnabled) {
                            "当前使用自定义上传图标（覆盖皮肤默认样式，自动圆形裁剪并保留透明通道）。"
                        } else {
                            "当前跟随皮肤「${activeSkin.name}」默认悬浮图标（角色皮肤会在待机与录音状态自动切换表情）。"
                        },
                    ),
                )
                val btnRow = LinearLayout(this@SettingsActivity).apply {
                    orientation = LinearLayout.HORIZONTAL
                    layoutParams = LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT,
                        ViewGroup.LayoutParams.WRAP_CONTENT,
                    ).apply { topMargin = (10 * density).toInt() }
                }
                val uploadBtn = ZeroClipComponents.createButton(
                    this@SettingsActivity,
                    theme,
                    text = if (skinState.customFloatIconEnabled) "更换悬浮图标" else "上传自定义悬浮图标",
                    style = ButtonStyle.SECONDARY,
                ) {
                    pickFloatIconLauncher.launch("image/*")
                }.apply {
                    layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                        marginEnd = (8 * density).toInt()
                    }
                }
                val resetBtn = ZeroClipComponents.createButton(
                    this@SettingsActivity,
                    theme,
                    text = "恢复皮肤默认",
                    style = ButtonStyle.SECONDARY,
                    enabled = skinState.customFloatIconEnabled,
                ) {
                    if (!skinState.customFloatIconEnabled) {
                        showToast("当前已是皮肤默认悬浮图标")
                    } else {
                        CustomSkinMediaStore.clearFloatIcon(applicationContext)
                        extraStore.clearCustomFloatIcon()
                        cachedPreviewFloatIconBmp = null
                        cachedPreviewFloatIconRev = -1L
                        showToast("已恢复皮肤默认悬浮图标")
                        renderCurrentRoute(preserveScroll = true)
                    }
                }.apply {
                    layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
                }
                btnRow.addView(uploadBtn)
                btnRow.addView(resetBtn)
                addView(btnRow)
            },
        )
        container.addView(floatCard)
    }

    private fun createSkinPresetCard(
        theme: ZeroClipTheme,
        spec: KeyboardSkinSpec,
        isSelected: Boolean,
        density: Float,
        onClick: () -> Unit,
    ): LinearLayout = LinearLayout(this).apply {
        val outerRadiusDp = 16f
        val padDp = 10f
        val borderDp = if (isSelected) 2f else 1f
        val swatchRadiusPx = KeyboardSkinCatalog.computeConcentricRadiusDp(
            outerRadiusDp = outerRadiusDp,
            borderWidthDp = borderDp,
            paddingDp = padDp,
            minRadiusDp = 6f,
        ) * density
        orientation = LinearLayout.VERTICAL
        setPadding((padDp * density).toInt(), (padDp * density).toInt(), (padDp * density).toInt(), (padDp * density).toInt())
        background = ZeroClipComponents.pressableRoundedBg(
            fillColor = theme.surface,
            radiusPx = outerRadiusDp * density,
            strokeColor = if (isSelected) theme.accent else theme.border,
            strokeWidthPx = (borderDp * density).toInt().coerceAtLeast(1),
            rippleColor = ZeroClipComponents.defaultRippleColor(theme),
        )
        isClickable = true
        isFocusable = true
        ZeroClipComponents.attachPressScale(this)
        setOnClickListener { onClick() }

        val swatch = FrameLayout(this@SettingsActivity).apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                (52 * density).toInt(),
            ).apply { bottomMargin = (8 * density).toInt() }
            background = GradientDrawable().apply {
                if (spec.bgColors.size >= 2) {
                    orientation = GradientDrawable.Orientation.TOP_BOTTOM
                    colors = spec.bgColors
                } else {
                    setColor(spec.bgColors.firstOrNull() ?: Color.WHITE)
                }
                cornerRadius = swatchRadiusPx
                setStroke(density.toInt().coerceAtLeast(1), spec.topBarBorder)
            }
        }
        val miniRow = LinearLayout(this@SettingsActivity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding((6 * density).toInt(), 0, (6 * density).toInt(), 0)
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT,
            )
        }
        val avatarResId = KeyboardSkinCatalog.resolveDrawableResId(spec.floatIcon.idleAvatarResName)
        if (avatarResId != 0) {
            val avSz = (32 * density).toInt().coerceAtLeast(32)
            val avBmp = com.typeneo.ime.skin.SkinBitmapCache.decodeDrawable(
                resources,
                avatarResId,
                reqWidthPx = avSz,
                reqHeightPx = avSz,
            )
            if (avBmp != null) {
                miniRow.addView(ImageView(this@SettingsActivity).apply {
                    setImageBitmap(avBmp)
                    scaleType = ImageView.ScaleType.FIT_CENTER
                    layoutParams = LinearLayout.LayoutParams((32 * density).toInt(), (32 * density).toInt()).apply {
                        marginEnd = (6 * density).toInt()
                    }
                })
            }
        }
        repeat(2) {
            miniRow.addView(View(this@SettingsActivity).apply {
                background = GradientDrawable().apply {
                    setColor(KeyboardSkinCatalog.applyAlpha(spec.keyNormal, spec.defaultKeyOpacity.coerceAtLeast(0.75f)))
                    cornerRadius = 4f * density
                    if (spec.keyStroke != 0) {
                        setStroke(density.toInt().coerceAtLeast(1), spec.keyStroke)
                    }
                }
                layoutParams = LinearLayout.LayoutParams(0, (22 * density).toInt(), 1f).apply {
                    marginEnd = (4 * density).toInt()
                }
            })
        }
        miniRow.addView(View(this@SettingsActivity).apply {
            background = GradientDrawable().apply {
                if (spec.accentEnd != spec.accent) {
                    orientation = GradientDrawable.Orientation.TL_BR
                    colors = intArrayOf(spec.accent, spec.accentEnd)
                } else {
                    setColor(spec.accent)
                }
                cornerRadius = 4f * density
            }
            layoutParams = LinearLayout.LayoutParams(0, (22 * density).toInt(), 1.15f)
        })
        swatch.addView(miniRow)
        addView(swatch)

        val titleRow = LinearLayout(this@SettingsActivity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        titleRow.addView(TextView(this@SettingsActivity).apply {
            text = spec.name
            textSize = 14f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(theme.text)
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        })
        if (isSelected) {
            titleRow.addView(ZeroClipComponents.createBadge(this@SettingsActivity, theme, "使用中", BadgeTone.OK))
        }
        addView(titleRow)
        addView(TextView(this@SettingsActivity).apply {
            text = spec.subtitle
            textSize = 11.5f
            setTextColor(theme.subText)
            setPadding(0, (3 * density).toInt(), 0, 0)
        })
    }

    private fun createCustomBgGalleryCard(
        theme: ZeroClipTheme,
        isActive: Boolean,
        density: Float,
        onClick: () -> Unit,
    ): LinearLayout = LinearLayout(this).apply {
        val outerRadiusDp = 16f
        val padDp = 10f
        val borderDp = if (isActive) 2f else 1.25f
        val swatchRadiusPx = KeyboardSkinCatalog.computeConcentricRadiusDp(
            outerRadiusDp = outerRadiusDp,
            borderWidthDp = borderDp,
            paddingDp = padDp,
            minRadiusDp = 6f,
        ) * density
        orientation = LinearLayout.VERTICAL
        setPadding((padDp * density).toInt(), (padDp * density).toInt(), (padDp * density).toInt(), (padDp * density).toInt())
        val baseCard = GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = outerRadiusDp * density
            setColor(if (isActive) theme.accentSoft else theme.surface)
            setStroke(
                (borderDp * density).toInt().coerceAtLeast(1),
                if (isActive) theme.accent else theme.border,
                if (isActive) 0f else 6f * density,
                if (isActive) 0f else 4f * density,
            )
        }
        val maskCard = GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = outerRadiusDp * density
            setColor(Color.WHITE)
        }
        background = android.graphics.drawable.RippleDrawable(
            android.content.res.ColorStateList.valueOf(ZeroClipComponents.defaultRippleColor(theme)),
            baseCard,
            maskCard,
        )
        isClickable = true
        isFocusable = true
        ZeroClipComponents.attachPressScale(this)
        setOnClickListener { onClick() }

        val swatch = FrameLayout(this@SettingsActivity).apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                (52 * density).toInt(),
            ).apply { bottomMargin = (8 * density).toInt() }
            background = GradientDrawable().apply {
                setColor(theme.accentSoft)
                cornerRadius = swatchRadiusPx
                setStroke(
                    density.toInt().coerceAtLeast(1),
                    theme.accent,
                    5f * density,
                    3.5f * density,
                )
            }
        }
        swatch.addView(
            TextView(this@SettingsActivity).apply {
                text = "＋"
                textSize = 22f
                typeface = Typeface.DEFAULT_BOLD
                gravity = Gravity.CENTER
                setTextColor(theme.accent)
                layoutParams = FrameLayout.LayoutParams(
                    FrameLayout.LayoutParams.MATCH_PARENT,
                    FrameLayout.LayoutParams.MATCH_PARENT,
                )
            },
        )
        addView(swatch)

        val titleRow = LinearLayout(this@SettingsActivity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        titleRow.addView(TextView(this@SettingsActivity).apply {
            text = "自定义相册背景"
            textSize = 14f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(theme.accent)
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        })
        if (isActive) {
            titleRow.addView(ZeroClipComponents.createBadge(this@SettingsActivity, theme, "使用中", BadgeTone.OK))
        }
        addView(titleRow)
        addView(TextView(this@SettingsActivity).apply {
            text = "从本地相册挑选"
            textSize = 11.5f
            setTextColor(theme.subText)
            setPadding(0, (3 * density).toInt(), 0, 0)
        })
    }

    private fun handlePickedKeyboardBgUri(uri: Uri) {
        showToast("正在处理背景图片…")
        activityScope.launch {
            val result = CustomSkinMediaStore.importKeyboardBackground(applicationContext, uri)
            if (isFinishing || isDestroyed) return@launch
            result.onSuccess { imported ->
                val extraStore = SettingsDependencies.extraPrefsStore
                extraStore.recordCustomBgImported(avgLuma = imported.avgLuma)
                val latest = extraStore.currentSkinState()
                cachedPreviewCustomBgRev = -1L
                cachedPreviewCustomBgBmp = null
                overviewController.setDarkMode(latest.effectiveIsDark)
                showToast("已应用自定义键盘背景")
                currentRoute = SettingsViewRoute.KEYBOARD_SKINS
                renderCurrentRoute(preserveScroll = true)
            }.onFailure { e ->
                showToast("导入背景失败：${e.message ?: "图片无效"}")
            }
        }
    }

    private fun handlePickedFloatIconUri(uri: Uri) {
        showToast("正在处理悬浮窗图标…")
        activityScope.launch {
            val result = CustomSkinMediaStore.importFloatIcon(applicationContext, uri)
            if (isFinishing || isDestroyed) return@launch
            result.onSuccess {
                val extraStore = SettingsDependencies.extraPrefsStore
                extraStore.recordCustomFloatIconImported()
                cachedPreviewFloatIconRev = -1L
                cachedPreviewFloatIconBmp = null
                showToast("已更新自定义悬浮窗图标")
                currentRoute = SettingsViewRoute.KEYBOARD_SKINS
                renderCurrentRoute(preserveScroll = true)
            }.onFailure { e ->
                showToast("导入图标失败：${e.message ?: "图片无效"}")
            }
        }
    }

    private fun renderAppScenesView(theme: ZeroClipTheme, container: LinearLayout) {
        val extraStore = SettingsDependencies.extraPrefsStore
        val density = resources.displayMetrics.density
        fun dp(v: Int): Int = (v * density).roundToInt()
        fun dpF(v: Float): Float = v * density
        fun pillBg(fill: Int, radiusDp: Float, strokeColor: Int? = null, strokeWidthDp: Float = 1f): GradientDrawable =
            GradientDrawable().apply {
                shape = GradientDrawable.RECTANGLE
                cornerRadius = dpF(radiusDp)
                setColor(fill)
                if (strokeColor != null) {
                    setStroke(dpF(strokeWidthDp).roundToInt().coerceAtLeast(1), strokeColor)
                }
            }

        val tabs = listOf(AppSceneKind.CHAT, AppSceneKind.DOC_FORMAL, AppSceneKind.CODE_TERMINAL)

        // Top control card: global switch + 3 segmented scene tabs + active tab hint & clear button
        val topCard = ZeroClipComponents.createCard(this, theme)
        lateinit var switchRow: LinearLayout
        switchRow = ZeroClipComponents.createRow(
            this,
            theme,
            title = "启用按应用自动切换场景",
            subtitle = if (extraStore.perAppSceneAutoOn.value) {
                "按前台应用自动切换标点与语音风格（仅本地匹配，不上传）"
            } else {
                "已暂停自动切换，当前预设仍会保留"
            },
            trailing = ZeroClipComponents.createSwitch(
                this,
                extraStore.perAppSceneAutoOn.value,
                theme = theme,
            ) { checked ->
                extraStore.setPerAppSceneAutoOn(checked)
                ZeroClipComponents.updateRowSubtitle(
                    switchRow,
                    if (checked) {
                        "按前台应用自动切换标点与语音风格（仅本地匹配，不上传）"
                    } else {
                        "已暂停自动切换，当前预设仍会保留"
                    },
                )
            },
        )
        topCard.addView(switchRow)
        topCard.addView(ZeroClipComponents.createDivider(this, theme))

        val tabBlock = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(12), dp(12), dp(12), dp(12))
        }
        val tabBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            background = pillBg(theme.bg, 12f, theme.border, 1f)
            setPadding(dp(3), dp(3), dp(3), dp(3))
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }
        val tabViews = LinkedHashMap<AppSceneKind, TextView>()
        val hintRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = dp(8) }
        }
        val hintTv = TextView(this).apply {
            textSize = 12f
            setTextColor(theme.subText)
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                rightMargin = dp(8)
            }
        }
        val clearBtn = TextView(this).apply {
            text = "清空本场景"
            textSize = 12f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(theme.danger)
            setPadding(dp(10), dp(6), dp(10), dp(6))
            background = ZeroClipComponents.pressableRoundedBg(
                fillColor = theme.dangerSoft,
                radiusPx = dp(8).toFloat(),
                rippleColor = ZeroClipComponents.defaultRippleColor(theme),
            )
            isClickable = true
            isFocusable = true
            ZeroClipComponents.attachPressScale(this)
        }
        hintRow.addView(hintTv)
        hintRow.addView(clearBtn)

        // Search + "仅看本场景已选" row
        val searchRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = dp(10) }
        }
        val searchBox = EditText(this).apply {
            hint = "搜索应用名称或包名…"
            setText(sceneSearchQuery)
            setSelection(sceneSearchQuery.length)
            setHintTextColor(theme.subText)
            setTextColor(theme.text)
            textSize = 13.5f
            isSingleLine = true
            maxLines = 1
            inputType = InputType.TYPE_CLASS_TEXT
            imeOptions = EditorInfo.IME_ACTION_SEARCH
            minimumHeight = dp(42)
            setPadding(dp(12), dp(8), dp(12), dp(8))
            background = pillBg(theme.surface, 12f, theme.border, 1f)
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        }
        val filterPill = TextView(this).apply {
            text = "仅看本场景已选"
            textSize = 12f
            gravity = Gravity.CENTER
            minHeight = dp(42)
            setPadding(dp(12), dp(8), dp(12), dp(8))
            isClickable = true
            isFocusable = true
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { leftMargin = dp(8) }
        }
        searchRow.addView(searchBox)
        searchRow.addView(filterPill)

        val gridContainer = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = dp(10) }
        }

        fun updateChrome(overrides: Map<String, AppSceneKind>) {
            headerViews.rightView.text = "${overrides.size} 个已指定"
            for (kind in tabs) {
                val tv = tabViews[kind] ?: continue
                val count = overrides.values.count { it == kind }
                val active = kind == selectedSceneTab
                tv.text = "${kind.label} ($count)"
                tv.setTextColor(if (active) Color.WHITE else theme.subText)
                tv.typeface = if (active) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
                tv.background = if (active) pillBg(theme.accent, 9f) else null
            }
            val activeCount = overrides.values.count { it == selectedSceneTab }
            hintTv.text = sceneBehaviorHint(selectedSceneTab)
            clearBtn.visibility = if (activeCount > 0) View.VISIBLE else View.GONE

            filterPill.text = "仅看本场景已选"
            if (sceneOnlySelectedFilter) {
                filterPill.setTextColor(theme.accent)
                filterPill.typeface = Typeface.DEFAULT_BOLD
                filterPill.background = pillBg(theme.accentSoft, 12f, theme.accent, 1.25f)
            } else {
                filterPill.setTextColor(theme.subText)
                filterPill.typeface = Typeface.DEFAULT
                filterPill.background = pillBg(theme.surface, 12f, theme.border, 1f)
            }
        }

        lateinit var refreshGrid: () -> Unit

        fun createAppTile(
            tile: InstalledAppTile,
            assigned: AppSceneKind?,
        ): FrameLayout {
            val isCheckedHere = assigned == selectedSceneTab
            val isOtherScene = assigned != null && assigned != selectedSceneTab
            val isDefaultMatch = assigned == null &&
                AppSceneProfileResolver.detectKind(tile.pkg, 0, emptyMap()) == selectedSceneTab

            val bgDrawable = when {
                isCheckedHere -> ZeroClipComponents.pressableRoundedBg(
                    fillColor = theme.accentSoft,
                    radiusPx = dpF(12f),
                    strokeColor = theme.accent,
                    strokeWidthPx = dpF(1.5f).roundToInt().coerceAtLeast(1),
                    rippleColor = ZeroClipComponents.defaultRippleColor(theme),
                )
                else -> ZeroClipComponents.pressableRoundedBg(
                    fillColor = theme.surface,
                    radiusPx = dpF(12f),
                    strokeColor = ZeroClipComponents.softHairlineColor(theme),
                    strokeWidthPx = ZeroClipComponents.hairlineStrokePx(this),
                    rippleColor = ZeroClipComponents.defaultRippleColor(theme),
                )
            }
            val tileView = FrameLayout(this).apply {
                background = bgDrawable
                alpha = if (isOtherScene) 0.72f else 1f
                isClickable = true
                isFocusable = true
                ZeroClipComponents.attachPressScale(this, 0.96f)
                setOnClickListener {
                    val curAssigned = extraStore.perAppSceneOverrides.value[tile.pkg]
                    when {
                        curAssigned == selectedSceneTab -> {
                            extraStore.setSceneOverride(tile.pkg, null)
                        }
                        curAssigned == null -> {
                            extraStore.setSceneOverride(tile.pkg, selectedSceneTab)
                        }
                        else -> {
                            extraStore.setSceneOverride(tile.pkg, selectedSceneTab)
                            showToast("已将「${tile.label}」从${curAssigned.label}移至${selectedSceneTab.label}")
                        }
                    }
                    refreshGrid()
                }
            }

            val inner = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                gravity = Gravity.CENTER_HORIZONTAL
                setPadding(dp(6), dp(14), dp(6), dp(10))
                layoutParams = FrameLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                )
            }
            val iconView = ImageView(this).apply {
                scaleType = ImageView.ScaleType.FIT_CENTER
                if (tile.icon != null) {
                    setImageDrawable(tile.icon)
                } else {
                    background = pillBg(theme.mutedBg, 10f)
                }
                layoutParams = LinearLayout.LayoutParams(dp(42), dp(42))
            }
            val labelView = TextView(this).apply {
                text = tile.label
                textSize = 11.5f
                setTextColor(theme.text)
                gravity = Gravity.CENTER
                maxLines = 1
                ellipsize = TextUtils.TruncateAt.END
                includeFontPadding = false
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                ).apply { topMargin = dp(5) }
            }
            inner.addView(iconView)
            inner.addView(labelView)
            tileView.addView(inner)

            when {
                isCheckedHere -> {
                    val badge = TextView(this).apply {
                        text = "✓"
                        textSize = 11f
                        typeface = Typeface.DEFAULT_BOLD
                        setTextColor(Color.WHITE)
                        gravity = Gravity.CENTER
                        includeFontPadding = false
                        background = GradientDrawable().apply {
                            shape = GradientDrawable.OVAL
                            setColor(theme.accent)
                        }
                        layoutParams = FrameLayout.LayoutParams(dp(18), dp(18), Gravity.TOP or Gravity.END).apply {
                            topMargin = dp(5)
                            rightMargin = dp(5)
                        }
                    }
                    tileView.addView(badge)
                }
                isOtherScene -> {
                    val pill = TextView(this).apply {
                        text = shortScenePillLabel(assigned!!)
                        textSize = 9.5f
                        setTextColor(theme.subText)
                        gravity = Gravity.CENTER
                        includeFontPadding = false
                        setPadding(dp(5), dp(2), dp(5), dp(2))
                        background = pillBg(theme.mutedBg, 6f)
                        layoutParams = FrameLayout.LayoutParams(
                            ViewGroup.LayoutParams.WRAP_CONTENT,
                            ViewGroup.LayoutParams.WRAP_CONTENT,
                            Gravity.TOP or Gravity.END,
                        ).apply {
                            topMargin = dp(4)
                            rightMargin = dp(4)
                        }
                    }
                    tileView.addView(pill)
                }
                isDefaultMatch -> {
                    val pill = TextView(this).apply {
                        text = "默认"
                        textSize = 9f
                        setTextColor(theme.subText)
                        gravity = Gravity.CENTER
                        includeFontPadding = false
                        setPadding(dp(4), dp(1), dp(4), dp(1))
                        background = pillBg(theme.mutedBg, 5f)
                        alpha = 0.85f
                        layoutParams = FrameLayout.LayoutParams(
                            ViewGroup.LayoutParams.WRAP_CONTENT,
                            ViewGroup.LayoutParams.WRAP_CONTENT,
                            Gravity.TOP or Gravity.END,
                        ).apply {
                            topMargin = dp(4)
                            rightMargin = dp(4)
                        }
                    }
                    tileView.addView(pill)
                }
            }

            return tileView
        }

        fun renderEmptyState(message: String) {
            val emptyCard = ZeroClipComponents.createCard(this, theme)
            val tv = TextView(this).apply {
                text = message
                textSize = 13.5f
                setTextColor(theme.subText)
                gravity = Gravity.CENTER
                setPadding(dp(16), dp(28), dp(16), dp(28))
            }
            emptyCard.addView(tv)
            gridContainer.addView(emptyCard)
        }

        refreshGrid = {
            val overrides = extraStore.perAppSceneOverrides.value
            updateChrome(overrides)
            gridContainer.removeAllViews()

            val allApps = cachedInstalledApps
            if (allApps == null) {
                renderEmptyState("正在加载已安装应用…")
            } else {
                val q = sceneSearchQuery.trim().lowercase(Locale.getDefault())
                val filtered = allApps.filter { app ->
                    if (sceneOnlySelectedFilter && overrides[app.pkg] != selectedSceneTab) {
                        return@filter false
                    }
                    if (q.isEmpty()) {
                        true
                    } else {
                        app.label.lowercase(Locale.getDefault()).contains(q) ||
                            app.pkg.lowercase(Locale.getDefault()).contains(q)
                    }
                }.sortedBy { app ->
                    when (overrides[app.pkg]) {
                        selectedSceneTab -> 0
                        null -> 1
                        else -> 2
                    }
                }

                if (filtered.isEmpty()) {
                    val emptyMsg = when {
                        allApps.isEmpty() -> "未读取到已安装应用列表"
                        sceneOnlySelectedFilter && q.isEmpty() -> "「${selectedSceneTab.label}」暂无已指定应用\n关闭右上筛选后点选应用图标即可添加"
                        else -> "没有匹配的应用"
                    }
                    renderEmptyState(emptyMsg)
                } else {
                    var i = 0
                    while (i < filtered.size) {
                        val row = LinearLayout(this).apply {
                            orientation = LinearLayout.HORIZONTAL
                            layoutParams = LinearLayout.LayoutParams(
                                ViewGroup.LayoutParams.MATCH_PARENT,
                                ViewGroup.LayoutParams.WRAP_CONTENT,
                            ).apply { bottomMargin = dp(8) }
                        }
                        for (col in 0 until 4) {
                            val idx = i + col
                            val lp = LinearLayout.LayoutParams(
                                0,
                                if (idx < filtered.size) ViewGroup.LayoutParams.WRAP_CONTENT else 0,
                                1f,
                            ).apply {
                                leftMargin = if (col == 0) 0 else dp(4)
                                rightMargin = if (col == 3) 0 else dp(4)
                            }
                            if (idx < filtered.size) {
                                val tile = filtered[idx]
                                row.addView(createAppTile(tile, overrides[tile.pkg]), lp)
                            } else {
                                row.addView(Space(this), lp)
                            }
                        }
                        gridContainer.addView(row)
                        i += 4
                    }
                }
            }
        }

        for (kind in tabs) {
            val tv = TextView(this).apply {
                textSize = 12.5f
                gravity = Gravity.CENTER
                maxLines = 1
                ellipsize = TextUtils.TruncateAt.END
                minHeight = dp(38)
                setPadding(dp(4), dp(6), dp(4), dp(6))
                isClickable = true
                isFocusable = true
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
                setOnClickListener {
                    if (selectedSceneTab != kind) {
                        selectedSceneTab = kind
                        refreshGrid()
                    }
                }
            }
            tabViews[kind] = tv
            tabBar.addView(tv)
        }

        clearBtn.setOnClickListener {
            val targetKind = selectedSceneTab
            val assignedCount = extraStore.perAppSceneOverrides.value.values.count { it == targetKind }
            if (assignedCount == 0) {
                showToast("「${targetKind.label}」暂无已指定应用")
                return@setOnClickListener
            }
            AlertDialog.Builder(this)
                .setTitle("清空「${targetKind.label}」场景")
                .setMessage("确定清空该场景下的 $assignedCount 个应用归类吗？清空后这些应用将恢复默认场景。")
                .setNegativeButton("取消", null)
                .setPositiveButton("确认清空") { _, _ ->
                    val removed = extraStore.clearSceneOverridesForKind(targetKind)
                    if (removed > 0) {
                        showToast("已清空「${targetKind.label}」的 $removed 个应用")
                    }
                    refreshGrid()
                }
                .show()
        }

        filterPill.setOnClickListener {
            sceneOnlySelectedFilter = !sceneOnlySelectedFilter
            refreshGrid()
        }

        searchBox.addTextChangedListener(
            SimpleTextWatcher { text ->
                sceneSearchQuery = text
                refreshGrid()
            },
        )

        tabBlock.addView(tabBar)
        tabBlock.addView(hintRow)
        topCard.addView(tabBlock)

        container.addView(topCard)
        container.addView(searchRow)
        container.addView(gridContainer)

        activeSceneGridRefresher = refreshGrid
        refreshGrid()

        if (cachedInstalledApps == null && !isLoadingInstalledApps) {
            isLoadingInstalledApps = true
            val selfPkg = packageName
            val pm = packageManager
            activityScope.launch {
                val loaded = withContext(Dispatchers.IO) {
                    val collator = Collator.getInstance(Locale.CHINA)
                    val launcherIntent = Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER)
                    val seen = HashSet<String>()
                    runCatching {
                        pm.queryIntentActivities(launcherIntent, 0)
                    }.getOrDefault(emptyList())
                        .mapNotNull { ri ->
                            val pkg = ri.activityInfo?.packageName?.trim() ?: return@mapNotNull null
                            if (pkg.isEmpty() || pkg == selfPkg || !seen.add(pkg)) return@mapNotNull null
                            val label = runCatching {
                                ri.loadLabel(pm)?.toString()?.trim()?.takeIf { it.isNotEmpty() }
                            }.getOrNull() ?: pkg
                            val icon = runCatching { ri.loadIcon(pm) }.getOrNull()
                            InstalledAppTile(label = label, pkg = pkg, icon = icon)
                        }
                        .sortedWith { a, b -> collator.compare(a.label, b.label) }
                }
                isLoadingInstalledApps = false
                if (!isFinishing && !isDestroyed) {
                    cachedInstalledApps = loaded
                    if (currentRoute == SettingsViewRoute.APP_SCENES) {
                        activeSceneGridRefresher?.invoke()
                    }
                }
            }
        }
    }

    private fun renderOtpAutoFillCard(theme: ZeroClipTheme, container: LinearLayout) {
        val extraStore = SettingsDependencies.extraPrefsStore
        val listenerEnabled = TypeNeoOtpNotificationListener.isNotificationListenerEnabled(this)
        val smsGranted = ContextCompat.checkSelfPermission(
            this,
            Manifest.permission.RECEIVE_SMS,
        ) == PackageManager.PERMISSION_GRANTED
        if (!smsGranted && extraStore.otpSmsFallbackOn.value) {
            extraStore.setOtpSmsFallbackOn(false)
        }
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "验证码快捷填入（纯本地零上传）"))
        val card = ZeroClipComponents.createCard(this, theme)
        card.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "启用验证码顶栏一键填入",
                subtitle = "收到验证码后在键盘顶栏弹出「验证码 XXXXXX · 填入」，仅内存暂存 90 秒，点选即焚，不写剪贴板历史、不落盘、不上传",
                trailing = ZeroClipComponents.createSwitch(
                    this,
                    extraStore.otpAutoFillOn.value,
                    theme = theme,
                ) {
                    extraStore.setOtpAutoFillOn(it)
                    if (!it) {
                        OtpMemoryVault.consume()
                    }
                    renderCurrentRoute(preserveScroll = true)
                },
            ),
        )
        card.addView(ZeroClipComponents.createDivider(this, theme))
        card.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "通知监听读取验证码（推荐主路径）",
                subtitle = "免短信敏感权限，同时兼容短信、微信、邮箱、银行 App 验证码",
                trailing = ZeroClipComponents.createBadge(
                    this,
                    theme,
                    if (listenerEnabled) "已开启" else "去开启",
                    if (listenerEnabled) BadgeTone.OK else BadgeTone.BLUE,
                ),
                onClick = {
                    TypeNeoOtpNotificationListener.openNotificationListenerSettings(this)
                },
            ),
        )
        card.addView(ZeroClipComponents.createDivider(this, theme))
        card.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "短信直读兜底（可选）",
                subtitle = "当系统隐藏通知内容或锁屏通知被折叠时作为兜底；小米澎湃 OS 需同时允许「通知类短信」权限",
                trailing = ZeroClipComponents.createSwitch(
                    this,
                    extraStore.otpSmsFallbackOn.value && smsGranted,
                    theme = theme,
                ) { enabled ->
                    if (!enabled) {
                        extraStore.setOtpSmsFallbackOn(false)
                        renderCurrentRoute(preserveScroll = true)
                    } else if (ContextCompat.checkSelfPermission(
                            this,
                            Manifest.permission.RECEIVE_SMS,
                        ) == PackageManager.PERMISSION_GRANTED
                    ) {
                        extraStore.setOtpSmsFallbackOn(true)
                        showToast("已开启短信直读兜底")
                        renderCurrentRoute(preserveScroll = true)
                    } else {
                        requestSmsPermissionsLauncher.launch(
                            arrayOf(Manifest.permission.RECEIVE_SMS, Manifest.permission.READ_SMS),
                        )
                    }
                },
            ),
        )
        container.addView(card)
    }

    // ==================== View 1C: Unified Voice & Meeting Solutions ====================

    private fun renderVoiceAndMeetingView(theme: ZeroClipTheme, container: LinearLayout) {
        val st = overviewController.state.value
        val prefs = st.prefs
        val extraStore = SettingsDependencies.extraPrefsStore
        val activePreset = st.activeVoiceSolution
        val hasCloudAsr = SettingsDependencies.byokGateway.listProviders().any {
            !it.credRef.isNullOrBlank() && !it.asrModelId.isNullOrBlank()
        }

        // Section 0: Active ASR capability & automatic deduplication/orchestration summary
        val cap = st.activeAsrCapability
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "当前模型能力与自动编排"))
        val capCard = ZeroClipComponents.createCard(this, theme)
        capCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = st.asrActualLabel.ifBlank { "未配置语音引擎" },
                subtitle = "流式预览：${cap.streamingOwnerLabel}\n声纹分离：${cap.diarizationOwnerLabel}",
                trailing = ZeroClipComponents.createBadge(
                    this,
                    theme,
                    cap.summaryBadge,
                    if (cap.supportsNativeStreaming && cap.supportsSessionDiarization) BadgeTone.OK else BadgeTone.MUTED,
                ),
            ),
        )
        if (cap.orchestrationNote.isNotBlank()) {
            capCard.addView(ZeroClipComponents.createDivider(this, theme))
            capCard.addView(
                ZeroClipComponents.createVerticalBlock(this).apply {
                    addView(
                        ZeroClipComponents.createBodyText(
                            this@SettingsActivity,
                            theme,
                            cap.orchestrationNote,
                            color = theme.subText,
                        ),
                    )
                },
            )
        }
        container.addView(capCard)

        // Section 1: Unified 4-Preset Selector
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "一键选择语音与离线整体方案"))
        val presetCard = ZeroClipComponents.createCard(this, theme)
        VoiceSolutionPreset.entries.forEachIndexed { idx, preset ->
            if (idx > 0) presetCard.addView(ZeroClipComponents.createDivider(this, theme))
            val isActive = preset == activePreset
            val missingIds = OverviewSettingsController.missingPackIdsFor(
                preset = preset,
                packs = st.offlinePacks,
                activeCapability = st.activeAsrCapability,
            )
            val missingMb = missingIds.sumOf { OverviewSettingsController.approxPackSizeMb(it) }
            presetCard.addView(
                ZeroClipComponents.createRow(
                    this,
                    theme,
                    title = preset.title,
                    subtitle = "${preset.composition}\n${preset.summary}",
                    trailing = ZeroClipComponents.createBadge(
                        this,
                        theme,
                        if (isActive) "当前生效" else "切换",
                        if (isActive) BadgeTone.OK else BadgeTone.MUTED,
                    ),
                    onClick = {
                        val msg = overviewController.applyVoiceSolutionPreset(preset)
                        showToast(msg)
                        renderCurrentRoute(preserveScroll = true)
                    },
                ),
            )
            if (isActive && missingIds.isNotEmpty()) {
                val anyBusy = missingIds.any { id -> st.offlinePacks.firstOrNull { it.id == id }?.downloading == true }
                presetCard.addView(
                    LinearLayout(this).apply {
                        orientation = LinearLayout.HORIZONTAL
                        setPadding(
                            ZeroClipComponents.dp(this@SettingsActivity, ZeroClipDefaults.ROW_HORIZONTAL_PADDING_DP),
                            0,
                            ZeroClipComponents.dp(this@SettingsActivity, ZeroClipDefaults.ROW_HORIZONTAL_PADDING_DP),
                            ZeroClipComponents.dp(this@SettingsActivity, 10),
                        )
                        addView(
                            ZeroClipComponents.createButton(
                                this@SettingsActivity,
                                theme,
                                text = if (anyBusy) "正在下载所需模型…" else "一键补齐缺失模型（约 $missingMb MB）",
                                style = ButtonStyle.PRIMARY,
                                enabled = !anyBusy,
                            ) {
                                triggerSequentialPackDownloads(missingIds)
                            },
                        )
                    },
                )
            }
            if ((preset == VoiceSolutionPreset.HYBRID_FLAGSHIP || preset == VoiceSolutionPreset.CLOUD_LIGHTWEIGHT) && !hasCloudAsr && isActive) {
                presetCard.addView(
                    LinearLayout(this).apply {
                        orientation = LinearLayout.HORIZONTAL
                        setPadding(
                            ZeroClipComponents.dp(this@SettingsActivity, ZeroClipDefaults.ROW_HORIZONTAL_PADDING_DP),
                            0,
                            ZeroClipComponents.dp(this@SettingsActivity, ZeroClipDefaults.ROW_HORIZONTAL_PADDING_DP),
                            ZeroClipComponents.dp(this@SettingsActivity, 10),
                        )
                        addView(
                            ZeroClipComponents.createButton(
                                this@SettingsActivity,
                                theme,
                                text = "去配置云端语音 API ›",
                                style = ButtonStyle.SECONDARY,
                            ) {
                                navigateTo(SettingsViewRoute.BYOK_GATEWAY)
                            },
                        )
                    },
                )
            }
        }
        container.addView(presetCard)

        // Section 2: Pickup & Meeting Settings
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "拾音与会议实录"))
        val meetingCard = ZeroClipComponents.createCard(this, theme)
        meetingCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "轻声 / 远场拾音增强",
                subtitle = "普通模式已内置 6× 轻声增益；开启后提升至 9× 增益与超低门槛拾音，适合轻声耳语或远场会议",
                trailing = ZeroClipComponents.createSwitch(this, extraStore.whisperPickupOn.value, theme = theme) { enabled ->
                    extraStore.setWhisperPickupOn(enabled)
                },
            ),
        )
        meetingCard.addView(ZeroClipComponents.createDivider(this, theme))
        meetingCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "悬浮会议实录按钮",
                subtitle = "浅色极简悬浮图标，点击随时开启多人语音转写与导出文本记录",
                trailing = ZeroClipComponents.createSwitch(this, prefs.floatCapsuleOn, theme = theme) { desired ->
                    if (desired && !Settings.canDrawOverlays(this)) {
                        overviewController.setFloatCapsuleOn(false)
                        showToast("请先授予“显示在其他应用上层”权限后再次开启")
                        runCatching {
                            startActivity(
                                Intent(
                                    Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                                    Uri.parse("package:$packageName"),
                                ),
                            )
                        }
                        renderCurrentRoute()
                    } else {
                        overviewController.setFloatCapsuleOn(desired)
                        TypeNeoAppGraph.get(this).syncMeetingFloatCapsule(suppressForSensitiveInput = false)
                    }
                },
            ),
        )
        meetingCard.addView(ZeroClipComponents.createDivider(this, theme))
        meetingCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "允许息屏继续会议录音",
                subtitle = "默认关闭：息屏时自动暂停会议录音以节省电量与云端转写额度",
                trailing = ZeroClipComponents.createSwitch(this, extraStore.allowMeetingWhileScreenOff.value, theme = theme) { enabled ->
                    extraStore.setAllowMeetingWhileScreenOff(enabled)
                },
            ),
        )
        meetingCard.addView(ZeroClipComponents.createDivider(this, theme))
        val knownCount = TypeNeoAppGraph.get(this).knownVoicesStore.list().size
        meetingCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "清除已记住的声纹",
                subtitle = if (knownCount > 0) "本机已记住 $knownCount 位说话人声纹（仅本机保存，不上传云端）" else "暂无已保存的说话人声纹",
                trailing = ZeroClipComponents.createButton(this, theme, "清除") {
                    TypeNeoAppGraph.get(this).meetingRecorderController.clearKnownVoices()
                    showToast("已清除本机全部说话人声纹")
                    renderCurrentRoute()
                },
            ),
        )
        container.addView(meetingCard)

        // Section 3: Collapsible Advanced Per-Pack Manager & Mirror Config
        val anyDownloading = st.offlinePacks.any { it.downloading }
        val expanded = showAdvancedPacksExpanded || anyDownloading
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "高级：单独管理模型包与镜像"))
        val workerCard = ZeroClipComponents.createCard(this, theme)
        workerCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "独立模型包管理、镜像与防冲突详情",
                subtitle = if (expanded) "点击收起详情" else "单独下载/删除流式包、SenseVoice、声纹包或设置自定义镜像",
                trailing = ZeroClipComponents.createBadge(
                    this,
                    theme,
                    if (expanded) "收起 ▴" else "展开 ▾",
                    BadgeTone.MUTED,
                ),
                onClick = {
                    showAdvancedPacksExpanded = !showAdvancedPacksExpanded
                    renderCurrentRoute(preserveScroll = true)
                },
            ),
        )
        if (expanded) {
            workerCard.addView(ZeroClipComponents.createDivider(this, theme))
            workerCard.addView(
                ZeroClipComponents.createVerticalBlock(this).apply {
                    addView(ZeroClipComponents.createLabel(this@SettingsActivity, theme, "在线 / 离线防冲突说明与当前路由"))
                    addView(ZeroClipComponents.createSpacer(this@SettingsActivity, 4))
                    addView(
                        ZeroClipComponents.createBodyText(
                            this@SettingsActivity,
                            theme,
                            "每个场景同一时刻仅生效唯一主路由；下载或启用离线包绝不覆盖、抢占已绑定的在线云端模型，也不会双路并发。离线包仅在你手动将某场景切换为「仅离线」，或开启「允许自动回退」且云端不可用时才介入。",
                        ),
                    )
                    addView(ZeroClipComponents.createSpacer(this@SettingsActivity, 6))
                    addView(
                        ZeroClipComponents.createBodyText(
                            this@SettingsActivity,
                            theme,
                            "语音识别：${st.asrActualLabel}\n帮写与问 AI：${st.thinkRouteLabel}\n语音后处理：${st.postProcessRouteLabel}\n自动回退：${if (st.autoFallbackOn) "开" else "关"}",
                            color = theme.text,
                        ),
                    )
                    st.offlineRouteConflictNotice?.let { notice ->
                        addView(ZeroClipComponents.createSpacer(this@SettingsActivity, 6))
                        addView(ZeroClipComponents.createInfoBox(this@SettingsActivity, theme, notice, BadgeTone.WARN))
                        addView(ZeroClipComponents.createSpacer(this@SettingsActivity, 6))
                        addView(
                            ZeroClipComponents.createButton(
                                this@SettingsActivity,
                                theme,
                                text = "前往 AI 服务与模型调整 ›",
                                style = ButtonStyle.SECONDARY,
                            ) {
                                navigateTo(SettingsViewRoute.BYOK_GATEWAY)
                            },
                        )
                    }
                },
            )
            val redundantDownloadedPacks = st.offlinePacks.filter { it.downloaded && it.bypassedByActiveCloud }
            if (redundantDownloadedPacks.isNotEmpty()) {
                val reclaimMb = redundantDownloadedPacks.sumOf { OverviewSettingsController.approxPackSizeMb(it.id) }
                workerCard.addView(ZeroClipComponents.createDivider(this, theme))
                workerCard.addView(
                    LinearLayout(this).apply {
                        orientation = LinearLayout.VERTICAL
                        setPadding(
                            ZeroClipComponents.dp(this@SettingsActivity, ZeroClipDefaults.ROW_HORIZONTAL_PADDING_DP),
                            ZeroClipComponents.dp(this@SettingsActivity, 8),
                            ZeroClipComponents.dp(this@SettingsActivity, ZeroClipDefaults.ROW_HORIZONTAL_PADDING_DP),
                            ZeroClipComponents.dp(this@SettingsActivity, 8),
                        )
                        addView(
                            ZeroClipComponents.createInfoBox(
                                this@SettingsActivity,
                                theme,
                                "当前云端方案已自动旁路 ${redundantDownloadedPacks.size} 个本地包（约 ${reclaimMb} MB），可按需移除以释放手机存储空间；日后若切回离线/HTTP 方案可随时重新下载。",
                                BadgeTone.BLUE,
                            ),
                        )
                    },
                )
            }
            st.offlinePacks.forEach { pack ->
                workerCard.addView(ZeroClipComponents.createDivider(this, theme))
                val actionButton = ZeroClipComponents.createButton(
                    this,
                    theme,
                    text = when {
                        pack.downloading -> "${pack.progressPercent}%"
                        pack.downloaded -> "移除"
                        else -> "下载"
                    },
                    style = if (pack.downloaded) ButtonStyle.SECONDARY else ButtonStyle.PRIMARY,
                    enabled = !pack.downloading,
                ) {
                    if (pack.downloaded) {
                        val removeMsg = if (pack.bypassedByActiveCloud) {
                            "「${pack.name}」当前已被云端模型能力接管且未参与运行，移除可释放约 ${OverviewSettingsController.approxPackSizeMb(pack.id)} MB 空间。是否确认移除？"
                        } else {
                            "移除「${pack.name}」（约 ${OverviewSettingsController.approxPackSizeMb(pack.id)} MB）后，依赖该离线包的本地识别功能需重新下载才能使用。是否确认移除？"
                        }
                        AlertDialog.Builder(this@SettingsActivity)
                            .setTitle(if (pack.bypassedByActiveCloud) "移除未启用模型包" else "移除本地模型包")
                            .setMessage(removeMsg)
                            .setNegativeButton("取消", null)
                            .setPositiveButton("确认移除") { _, _ ->
                                overviewController.removeOfflinePack(pack.id)
                                renderCurrentRoute(preserveScroll = true)
                            }
                            .show()
                    } else {
                        triggerSequentialPackDownloads(listOf(pack.id))
                    }
                }
                val statusLabel = when {
                    pack.downloaded && pack.bypassedByActiveCloud -> "已就绪 · 当前方案未启用"
                    pack.downloaded -> "已就绪"
                    else -> "未下载"
                }
                workerCard.addView(
                    ZeroClipComponents.createRow(
                        this,
                        theme,
                        title = pack.name,
                        subtitle = "${pack.sizeLabel} · $statusLabel · 仅手动点击后下载",
                        trailing = actionButton,
                    ),
                )
                if (pack.roleSummary.isNotBlank() || pack.pros.isNotBlank() || pack.cons.isNotBlank()) {
                    workerCard.addView(
                        LinearLayout(this).apply {
                            orientation = LinearLayout.VERTICAL
                            setPadding(
                                ZeroClipComponents.dp(this@SettingsActivity, ZeroClipDefaults.ROW_HORIZONTAL_PADDING_DP),
                                0,
                                ZeroClipComponents.dp(this@SettingsActivity, ZeroClipDefaults.ROW_HORIZONTAL_PADDING_DP),
                                ZeroClipComponents.dp(this@SettingsActivity, 10),
                            )
                            if (pack.roleSummary.isNotBlank()) {
                                addView(ZeroClipComponents.createBodyText(this@SettingsActivity, theme, "适用场景：${pack.roleSummary}", color = theme.text))
                            }
                            if (pack.pros.isNotBlank()) {
                                addView(ZeroClipComponents.createBodyText(this@SettingsActivity, theme, pack.pros, color = theme.success))
                            }
                            if (pack.cons.isNotBlank()) {
                                addView(ZeroClipComponents.createBodyText(this@SettingsActivity, theme, pack.cons, color = theme.subText))
                            }
                        },
                    )
                }
                if (pack.downloading) {
                    val progressBar = ZeroClipComponents.createProgressBar(this@SettingsActivity, pack.progressPercent, theme)
                    val statusText = ZeroClipComponents.createBodyText(this@SettingsActivity, theme, "下载中 ${pack.progressPercent}%", color = theme.text)
                    downloadingPackViews[pack.id] = PackProgressViews(progressBar, statusText, actionButton)
                    workerCard.addView(
                        LinearLayout(this).apply {
                            orientation = LinearLayout.VERTICAL
                            setPadding(
                                ZeroClipComponents.dp(this@SettingsActivity, ZeroClipDefaults.ROW_HORIZONTAL_PADDING_DP),
                                0,
                                ZeroClipComponents.dp(this@SettingsActivity, ZeroClipDefaults.ROW_HORIZONTAL_PADDING_DP),
                                ZeroClipComponents.dp(this@SettingsActivity, 10),
                            )
                            addView(
                                LinearLayout(this@SettingsActivity).apply {
                                    orientation = LinearLayout.HORIZONTAL
                                    gravity = Gravity.CENTER_VERTICAL
                                    addView(statusText, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
                                    addView(
                                        ZeroClipComponents.createButton(this@SettingsActivity, theme, text = "取消", style = ButtonStyle.SECONDARY) {
                                            overviewController.cancelOfflinePackDownload(pack.id)
                                            showToast("已取消下载")
                                            renderCurrentRoute()
                                        },
                                    )
                                },
                            )
                            addView(ZeroClipComponents.createSpacer(this@SettingsActivity, 6))
                            addView(progressBar)
                        },
                    )
                }
                if (pack.id == "asr") {
                    val customMirror = SettingsDependencies.extraPrefsStore.offlineAsrMirrorBaseUrl.value
                    val mirrorDesc = if (customMirror.isBlank()) {
                        "当前使用默认：HF-Mirror 国内直连 → HuggingFace 备选"
                    } else {
                        "当前优先自定义：$customMirror（失败自动回落默认双镜像）"
                    }
                    workerCard.addView(
                        LinearLayout(this).apply {
                            orientation = LinearLayout.VERTICAL
                            setPadding(
                                ZeroClipComponents.dp(this@SettingsActivity, ZeroClipDefaults.ROW_HORIZONTAL_PADDING_DP),
                                0,
                                ZeroClipComponents.dp(this@SettingsActivity, ZeroClipDefaults.ROW_HORIZONTAL_PADDING_DP),
                                ZeroClipComponents.dp(this@SettingsActivity, 10),
                            )
                            addView(ZeroClipComponents.createBodyText(this@SettingsActivity, theme, mirrorDesc, color = theme.subText))
                            addView(ZeroClipComponents.createSpacer(this@SettingsActivity, 6))
                            addView(
                                ZeroClipComponents.createButton(
                                    this@SettingsActivity,
                                    theme,
                                    text = "离线 ASR 自定义镜像地址（可选）",
                                    style = ButtonStyle.SECONDARY,
                                    enabled = !pack.downloading,
                                ) {
                                    showOfflineAsrMirrorDialog(theme)
                                },
                            )
                        },
                    )
                }
            }
        }
        container.addView(workerCard)

        st.statusMessage?.let { msg ->
            container.addView(ZeroClipComponents.createInfoBox(this, theme, msg, BadgeTone.BLUE))
        }
    }


    private fun triggerSequentialPackDownloads(packIds: List<String>) {
        if (packIds.isEmpty()) return
        showAdvancedPacksExpanded = true
        activityScope.launch {
            for (packId in packIds) {
                if (isFinishing || isDestroyed) return@launch
                val packName = overviewController.state.value.offlinePacks.firstOrNull { it.id == packId }?.name ?: packId
                val started = overviewController.requestOfflinePackDownload(packId, userInitiated = true)
                if (!started) {
                    overviewController.state.value.statusMessage?.let { showToast(it) }
                    renderCurrentRoute(preserveScroll = true)
                    break
                }
                renderCurrentRoute(preserveScroll = true)
                val dlResult = kotlinx.coroutines.withContext(Dispatchers.IO) {
                    overviewController.downloadOfflinePack(packId, userInitiated = true)
                }
                if (isFinishing || isDestroyed) return@launch
                when (dlResult) {
                    is com.typeneo.worker.DownloadResult.Failed -> {
                        showToast("下载失败（$packName）：${dlResult.reason}")
                        renderCurrentRoute(preserveScroll = true)
                        break
                    }
                    is com.typeneo.worker.DownloadResult.Success -> {
                        showToast("离线包已就绪：$packName")
                        renderCurrentRoute(preserveScroll = true)
                    }
                    is com.typeneo.worker.DownloadResult.Cancelled -> {
                        renderCurrentRoute(preserveScroll = true)
                        break
                    }
                }
            }
        }
    }

    // ==================== View 1D: Privacy & Diagnostics ====================

    private fun renderPrivacyAndDiagView(theme: ZeroClipTheme, container: LinearLayout) {
        val st = overviewController.state.value
        val prefs = st.prefs
        val ref = st.referenceConfig

        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "隐私脱敏策略"))
        val privacyCard = ZeroClipComponents.createCard(this, theme)
        privacyCard.addView(
            ZeroClipComponents.createVerticalBlock(this).apply {
                addView(
                    ZeroClipComponents.createBodyText(
                        this@SettingsActivity,
                        theme,
                        "手机号、身份证号、银行卡号与 API 密钥在发送给任何云端 AI 模型前始终强制脱敏；个人声纹仅保存在本机私有目录，绝不上传云端。",
                        color = theme.text,
                    ),
                )
            },
        )
        privacyCard.addView(ZeroClipComponents.createDivider(this, theme))
        privacyCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "可选邮箱脱敏",
                subtitle = "开启后在发送到云端 AI 前自动隐藏电子邮箱地址",
                trailing = ZeroClipComponents.createSwitch(this, prefs.optionalEmailRedactionOn, theme = theme) {
                    overviewController.setOptionalEmailRedactionOn(it)
                    renderCurrentRoute(preserveScroll = true)
                },
            ),
        )
        container.addView(privacyCard)

        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "离线进程与性能诊断"))
        val diagCard = ZeroClipComponents.createCard(this, theme)
        diagCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "独立离线进程",
                subtitle = "与打字主进程隔离，异常或释放内存不影响正常输入",
                trailing = ZeroClipComponents.createSwitch(this, prefs.workerEnabled, theme = theme) {
                    overviewController.setWorkerEnabled(it)
                    renderCurrentRoute(preserveScroll = true)
                },
            ),
        )
        diagCard.addView(ZeroClipComponents.createDivider(this, theme))
        diagCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "释放离线进程内存",
                subtitle = "空闲 3 分钟后自动回收，也可手动立即释放",
                trailing = ZeroClipComponents.createButton(this, theme, "立即释放", ButtonStyle.SECONDARY) {
                    overviewController.reclaimWorkerNow()
                    showToast(overviewController.state.value.statusMessage ?: "离线进程已释放")
                    renderCurrentRoute(preserveScroll = true)
                },
            ),
        )
        diagCard.addView(ZeroClipComponents.createDivider(this, theme))
        diagCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "性能指标与内存诊断",
                subtitle = if (showDiagnosticsExpanded) "点击收起运行详情" else "查看语料目标、延迟口径与实时内存占用",
                trailing = ZeroClipComponents.createBadge(
                    this,
                    theme,
                    if (showDiagnosticsExpanded) "收起 ▴" else "展开 ▾",
                    BadgeTone.MUTED,
                ),
                onClick = {
                    showDiagnosticsExpanded = !showDiagnosticsExpanded
                    renderCurrentRoute(preserveScroll = true)
                },
            ),
        )
        if (showDiagnosticsExpanded) {
            diagCard.addView(ZeroClipComponents.createDivider(this, theme))
            val rerankLoaded = SettingsDependencies.neuralRerankLoadedReader()
            val rerankStatus = SettingsDependencies.neuralRerankStatusReader().trim()
            val rerankStatValue = when {
                rerankLoaded -> "精排已加载"
                prefs.neuralRerankOn -> "精排未就绪"
                else -> "首轮独立"
            }
            val rerankStatTone = when {
                rerankLoaded -> BadgeTone.OK
                prefs.neuralRerankOn -> BadgeTone.WARN
                else -> BadgeTone.MUTED
            }
            diagCard.addView(
                ZeroClipComponents.createStatGrid(
                    this,
                    theme,
                    listOf(
                        StatItem(ref.corpusGoal, "语料目标", BadgeTone.BLUE),
                        StatItem("无门槛", "模型体积策略", BadgeTone.OK),
                        StatItem(rerankStatValue, "排序模式", rerankStatTone),
                    ),
                ),
            )
            diagCard.addView(ZeroClipComponents.createDivider(this, theme))
            diagCard.addView(
                ZeroClipComponents.createVerticalBlock(this).apply {
                    addView(
                        ZeroClipComponents.createBodyText(
                            this@SettingsActivity,
                            theme,
                            "目标延迟：帧 P99 ≤ ${ref.frameP99TargetMs}ms · 首轮 P95 ≤ ${ref.firstPassP95TargetMs}ms / P99 ≤ ${ref.firstPassP99TargetMs}ms · 精排 P95 ≤ ${ref.rerankP95TargetMs}ms / P99 ≤ ${ref.rerankP99TargetMs}ms",
                        ),
                    )
                    if (rerankStatus.isNotEmpty()) {
                        addView(ZeroClipComponents.createSpacer(this@SettingsActivity, 4))
                        addView(ZeroClipComponents.createBodyText(this@SettingsActivity, theme, "神经精排状态：$rerankStatus"))
                    }
                    addView(ZeroClipComponents.createSpacer(this@SettingsActivity, 6))
                    val mem = st.memorySummary
                    val memLine = String.format(
                        Locale.ROOT,
                        "当前内存：PSS %.1f MB · Native Heap %.1f MB · 离线进程%s（空闲 %ds 回收）",
                        mem.pssMb,
                        mem.nativeHeapMb,
                        if (mem.workerRunning) "运行中" else "未启动",
                        mem.workerIdleAutoReclaimSec,
                    )
                    addView(ZeroClipComponents.createBodyText(this@SettingsActivity, theme, memLine).apply {
                        fontFeatureSettings = "tnum"
                    })
                    addView(ZeroClipComponents.createSpacer(this@SettingsActivity, 4))
                    addView(ZeroClipComponents.createBodyText(this@SettingsActivity, theme, "所有离线模型包仅在用户主动点击后才会开始下载。"))
                },
            )
        }
        container.addView(diagCard)

        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "个性化配置迁移 (.tnprefs)"))
        val prefsMigCard = ZeroClipComponents.createCard(this, theme)
        prefsMigCard.addView(
            ZeroClipComponents.createVerticalBlock(this).apply {
                addView(
                    ZeroClipComponents.createBodyText(
                        this@SettingsActivity,
                        theme,
                        "一键导出/导入皮肤、背景图与悬浮图标（≤2MB）、字体、音效振动、模糊音、分应用开关、工具栏、改写风格与更新镜像。绝不包含任何 API Key、词库或本机触控校准。",
                    ),
                )
                val expPrefsBtn = ZeroClipComponents.createButton(this@SettingsActivity, theme, "导出设置 (.tnprefs)", ButtonStyle.PRIMARY) {
                    exportSettingsPrefsLauncher.launch(SettingsPortability.DEFAULT_FILE_NAME)
                }
                val impPrefsBtn = ZeroClipComponents.createButton(this@SettingsActivity, theme, "导入设置 (.tnprefs)", ButtonStyle.SECONDARY) {
                    pickSettingsPrefsLauncher.launch(arrayOf("*/*"))
                }
                addView(ZeroClipComponents.createButtonRow(this@SettingsActivity, listOf(expPrefsBtn, impPrefsBtn)))
            },
        )
        container.addView(prefsMigCard)

        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "版本与更新"))
        val aboutCard = ZeroClipComponents.createCard(this, theme)
        val aboutMirror = updateManager.getMirrorPrefix()
        val aboutVersion = "v${BuildConfig.VERSION_NAME}"
        val aboutHasUpdate = updateManager.shouldShowUpdateBadge(BuildConfig.VERSION_NAME)
        val aboutCachedTag = updateManager.getCachedLatestTag()
        aboutCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "TypeNeo $aboutVersion",
                subtitle = if (aboutHasUpdate && aboutCachedTag.isNotBlank()) {
                    "检测到新版本 v${AppUpdateManager.stripVersionPrefix(aboutCachedTag)} · 包名 ${BuildConfig.APPLICATION_ID}"
                } else {
                    "包名 ${BuildConfig.APPLICATION_ID} · build ${BuildConfig.VERSION_CODE}"
                },
                trailing = ZeroClipComponents.createButton(this, theme, "立即检查更新", ButtonStyle.SECONDARY) {
                    triggerManualUpdateCheck()
                },
            ),
        )
        aboutCard.addView(ZeroClipComponents.createDivider(this, theme))
        aboutCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "更新加速镜像",
                subtitle = if (aboutMirror.isBlank()) "当前：官方直连（GitHub）" else "当前：$aboutMirror",
                trailing = ZeroClipComponents.createButton(this, theme, "镜像设置", ButtonStyle.SECONDARY) {
                    showUpdateMirrorDialog()
                },
            ),
        )
        container.addView(aboutCard)

        st.statusMessage?.let { msg ->
            container.addView(ZeroClipComponents.createInfoBox(this, theme, msg, BadgeTone.BLUE))
        }
    }


    private fun renderFuzzyPinyinCard(theme: ZeroClipTheme, container: LinearLayout) {
        val extraStore = SettingsDependencies.extraPrefsStore
        val cfg = extraStore.fuzzyPinyin.value
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "模糊音设置"))
        val card = ZeroClipComponents.createCard(this, theme)
        card.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "启用模糊音匹配",
                subtitle = "实时生效（默认启用 in ↔ ing），精确输入始终优先排序",
                trailing = ZeroClipComponents.createSwitch(this, cfg.enabled, theme = theme) { on ->
                    extraStore.updateFuzzyPinyin { it.copy(enabled = on) }
                    renderCurrentRoute(preserveScroll = true)
                },
            ),
        )
        if (cfg.enabled) {
            card.addView(ZeroClipComponents.createDivider(this, theme))
            card.addView(
                ZeroClipComponents.createVerticalBlock(this).apply {
                    addView(ZeroClipComponents.createLabel(this@SettingsActivity, theme, "韵母模糊音"))
                    val finals = ZeroClipComponents.createChipGroup(this@SettingsActivity)
                    finals.addView(ZeroClipComponents.createChip(this@SettingsActivity, theme, "in ↔ ing", cfg.inIng) {
                        extraStore.updateFuzzyPinyin { it.copy(inIng = !it.inIng) }
                        renderCurrentRoute(preserveScroll = true)
                    })
                    finals.addView(ZeroClipComponents.createChip(this@SettingsActivity, theme, "en ↔ eng", cfg.enEng) {
                        extraStore.updateFuzzyPinyin { it.copy(enEng = !it.enEng) }
                        renderCurrentRoute(preserveScroll = true)
                    })
                    finals.addView(ZeroClipComponents.createChip(this@SettingsActivity, theme, "an ↔ ang", cfg.anAng) {
                        extraStore.updateFuzzyPinyin { it.copy(anAng = !it.anAng) }
                        renderCurrentRoute(preserveScroll = true)
                    })
                    finals.addView(ZeroClipComponents.createChip(this@SettingsActivity, theme, "ian ↔ iang", cfg.ianIang) {
                        extraStore.updateFuzzyPinyin { it.copy(ianIang = !it.ianIang) }
                        renderCurrentRoute(preserveScroll = true)
                    })
                    finals.addView(ZeroClipComponents.createChip(this@SettingsActivity, theme, "uan ↔ uang", cfg.uanUang) {
                        extraStore.updateFuzzyPinyin { it.copy(uanUang = !it.uanUang) }
                        renderCurrentRoute(preserveScroll = true)
                    })
                    addView(finals)

                    addView(ZeroClipComponents.createSpacer(this@SettingsActivity, 8))
                    addView(ZeroClipComponents.createLabel(this@SettingsActivity, theme, "声母模糊音"))
                    val initials = ZeroClipComponents.createChipGroup(this@SettingsActivity)
                    initials.addView(ZeroClipComponents.createChip(this@SettingsActivity, theme, "z ↔ zh", cfg.zZh) {
                        extraStore.updateFuzzyPinyin { it.copy(zZh = !it.zZh) }
                        renderCurrentRoute(preserveScroll = true)
                    })
                    initials.addView(ZeroClipComponents.createChip(this@SettingsActivity, theme, "c ↔ ch", cfg.cCh) {
                        extraStore.updateFuzzyPinyin { it.copy(cCh = !it.cCh) }
                        renderCurrentRoute(preserveScroll = true)
                    })
                    initials.addView(ZeroClipComponents.createChip(this@SettingsActivity, theme, "s ↔ sh", cfg.sSh) {
                        extraStore.updateFuzzyPinyin { it.copy(sSh = !it.sSh) }
                        renderCurrentRoute(preserveScroll = true)
                    })
                    initials.addView(ZeroClipComponents.createChip(this@SettingsActivity, theme, "l ↔ n", cfg.lN) {
                        extraStore.updateFuzzyPinyin { it.copy(lN = !it.lN) }
                        renderCurrentRoute(preserveScroll = true)
                    })
                    initials.addView(ZeroClipComponents.createChip(this@SettingsActivity, theme, "f ↔ h", cfg.fH) {
                        extraStore.updateFuzzyPinyin { it.copy(fH = !it.fH) }
                        renderCurrentRoute(preserveScroll = true)
                    })
                    initials.addView(ZeroClipComponents.createChip(this@SettingsActivity, theme, "r ↔ l", cfg.rL) {
                        extraStore.updateFuzzyPinyin { it.copy(rL = !it.rL) }
                        renderCurrentRoute(preserveScroll = true)
                    })
                    addView(initials)
                },
            )
        }
        container.addView(card)
    }

    private fun showOfflineAsrMirrorDialog(theme: ZeroClipTheme) {
        val extraStore = SettingsDependencies.extraPrefsStore
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            val pad = ZeroClipComponents.dp(this@SettingsActivity, 18)
            setPadding(pad, ZeroClipComponents.dp(this@SettingsActivity, 10), pad, 0)
        }
        box.addView(
            ZeroClipComponents.createBodyText(
                this,
                theme,
                "留空则使用内置默认镜像顺序：\n1. HF-Mirror 国内直连\n2. HuggingFace 备选\n\n若填写自定义镜像 Base URL（需包含 model.int8.onnx 与 tokens.txt），将优先尝试该地址，失败时自动回落至默认双镜像。",
                color = theme.subText,
            ),
        )
        box.addView(ZeroClipComponents.createSpacer(this, 10))
        val input = ZeroClipComponents.createInput(
            this,
            theme,
            hint = "https://your-mirror.example.com/sensevoice",
            initialValue = extraStore.offlineAsrMirrorBaseUrl.value,
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI,
        )
        box.addView(input)
        AlertDialog.Builder(this)
            .setTitle("离线 ASR 自定义镜像地址")
            .setView(box)
            .setNeutralButton("恢复默认") { _, _ ->
                extraStore.setOfflineAsrMirrorBaseUrl("")
                showToast("已恢复默认 HF-Mirror → HuggingFace 双镜像")
                renderCurrentRoute(preserveScroll = true)
            }
            .setNegativeButton("取消", null)
            .setPositiveButton("保存") { _, _ ->
                val url = input.text.toString().trim().trimEnd('/')
                if (url.isNotEmpty() && url.toHttpUrlOrNull() == null) {
                    showToast("请输入有效的 http:// 或 https:// 镜像地址")
                    return@setPositiveButton
                }
                extraStore.setOfflineAsrMirrorBaseUrl(url)
                showToast(if (url.isEmpty()) "已恢复默认双镜像" else "已保存自定义镜像地址")
                renderCurrentRoute(preserveScroll = true)
            }
            .show()
    }

    private fun showQuickPhraseAddDialog() {
        val theme = currentTheme()
        val phraseStore = TypeNeoAppGraph.get(applicationContext).phraseStore
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            val pad = ZeroClipComponents.dp(this@SettingsActivity, 18)
            setPadding(pad, ZeroClipComponents.dp(this@SettingsActivity, 10), pad, 0)
        }
        val input = ZeroClipComponents.createInput(this, theme, hint = "输入常用短语（如地址、邮箱、常用回复）").apply {
            minLines = 2
            maxLines = 5
            isSingleLine = false
            gravity = Gravity.TOP or Gravity.START
        }
        box.addView(input)
        AlertDialog.Builder(this)
            .setTitle("添加常用短语")
            .setView(box)
            .setNegativeButton("取消", null)
            .setPositiveButton("保存") { _, _ ->
                val text = input.text.toString().trim()
                if (text.isEmpty()) {
                    showToast("内容不能为空")
                    return@setPositiveButton
                }
                phraseStore.addPhrase(text)
                showToast("已添加到常用短语")
            }
            .show()
    }

    private fun renderRewriteStylesCard(theme: ZeroClipTheme, container: LinearLayout) {
        val sectionTitle = ZeroClipComponents.createSectionTitle(this, theme, "帮写改写风格自定义")
        rewriteStylesSectionView = sectionTitle
        container.addView(sectionTitle)
        val styleStore = SettingsDependencies.rewriteStyleStore
        val styles = styleStore.listAll()
        val firstEnabledId = styles.firstOrNull { it.enabled }?.id
        val card = ZeroClipComponents.createCard(this, theme)

        fun createCompactStyleAction(
            label: String,
            enabled: Boolean = true,
            isDanger: Boolean = false,
            contentDesc: String = label,
            onClick: () -> Unit,
        ): TextView {
            val fill = when {
                isDanger -> theme.dangerSoft
                else -> theme.mutedBg
            }
            val fg = when {
                isDanger -> theme.danger
                else -> theme.text
            }
            val stroke = when {
                isDanger -> theme.danger
                theme.useObsidianHairline -> 0x26FFFFFF
                else -> theme.border
            }
            return TextView(this).apply {
                text = label
                contentDescription = contentDesc
                gravity = Gravity.CENTER
                isSingleLine = true
                textSize = 12f
                typeface = Typeface.DEFAULT_BOLD
                setTextColor(fg)
                isEnabled = enabled
                isClickable = enabled
                isFocusable = enabled
                alpha = if (enabled) 1f else 0.36f
                minHeight = ZeroClipComponents.dp(this@SettingsActivity, 32)
                minWidth = ZeroClipComponents.dp(this@SettingsActivity, 34)
                setPadding(
                    ZeroClipComponents.dp(this@SettingsActivity, 10),
                    ZeroClipComponents.dp(this@SettingsActivity, 5),
                    ZeroClipComponents.dp(this@SettingsActivity, 10),
                    ZeroClipComponents.dp(this@SettingsActivity, 5),
                )
                background = ZeroClipComponents.pressableRoundedBg(
                    fillColor = fill,
                    radiusPx = ZeroClipComponents.dpF(this@SettingsActivity, 9f),
                    strokeColor = stroke,
                    strokeWidthPx = ZeroClipComponents.dp(this@SettingsActivity, 1).coerceAtLeast(1),
                    rippleColor = ZeroClipComponents.defaultRippleColor(theme, isPrimaryFilled = false),
                )
                if (enabled) {
                    ZeroClipComponents.attachPressScale(this)
                    setOnClickListener { onClick() }
                }
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                )
            }
        }

        fun createCompactPill(text: String, bg: Int, fg: Int): TextView = TextView(this).apply {
            this.text = text
            textSize = 10.5f
            typeface = Typeface.DEFAULT_BOLD
            isSingleLine = true
            setTextColor(fg)
            gravity = Gravity.CENTER
            setPadding(
                ZeroClipComponents.dp(this@SettingsActivity, 7),
                ZeroClipComponents.dp(this@SettingsActivity, 2),
                ZeroClipComponents.dp(this@SettingsActivity, 7),
                ZeroClipComponents.dp(this@SettingsActivity, 2),
            )
            background = GradientDrawable().apply {
                setColor(bg)
                cornerRadius = ZeroClipComponents.dpF(this@SettingsActivity, 999f)
            }
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }

        // Top subtle guidance row so users know #1 enabled style becomes the default in Rewrite panel
        card.addView(
            TextView(this).apply {
                text = "第 1 个已启用风格将在打开「帮写改写」时默认选中，可通过置顶或上下箭头调整顺序。"
                textSize = 12f
                setTextColor(theme.subText)
                setLineSpacing(0f, 1.3f)
                setPadding(
                    ZeroClipComponents.dp(this@SettingsActivity, 16),
                    ZeroClipComponents.dp(this@SettingsActivity, 10),
                    ZeroClipComponents.dp(this@SettingsActivity, 16),
                    ZeroClipComponents.dp(this@SettingsActivity, 10),
                )
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                )
            },
        )
        card.addView(ZeroClipComponents.createDivider(this, theme))

        styles.forEachIndexed { idx, item ->
            if (idx > 0) card.addView(ZeroClipComponents.createDivider(this, theme))
            val isDefaultFirst = item.id == firstEnabledId
            val itemAlpha = if (item.enabled) 1f else 0.56f
            val rowBlock = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                setPadding(
                    ZeroClipComponents.dp(this@SettingsActivity, 16),
                    ZeroClipComponents.dp(this@SettingsActivity, 12),
                    ZeroClipComponents.dp(this@SettingsActivity, 16),
                    ZeroClipComponents.dp(this@SettingsActivity, 12),
                )
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                )
            }

            // Row 1: Order index + Style name (flex, single-line) + Compact badges + Switch
            val headerRow = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                )
            }
            val indexPill = createCompactPill(
                text = "#${idx + 1}",
                bg = if (isDefaultFirst) theme.accentSoft else theme.mutedBg,
                fg = if (isDefaultFirst) theme.accent else theme.subText,
            )
            headerRow.addView(indexPill)

            val titleTv = TextView(this).apply {
                text = item.label
                textSize = 15f
                typeface = Typeface.DEFAULT_BOLD
                setTextColor(theme.text)
                alpha = itemAlpha
                maxLines = 1
                ellipsize = android.text.TextUtils.TruncateAt.END
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                    marginStart = ZeroClipComponents.dp(this@SettingsActivity, 8)
                    marginEnd = ZeroClipComponents.dp(this@SettingsActivity, 6)
                }
            }
            headerRow.addView(titleTv)

            if (isDefaultFirst) {
                headerRow.addView(
                    createCompactPill("默认", theme.accentSoft, theme.accent).apply {
                        (layoutParams as LinearLayout.LayoutParams).marginEnd =
                            ZeroClipComponents.dp(this@SettingsActivity, 5)
                    },
                )
            }
            headerRow.addView(
                createCompactPill(
                    text = if (item.isBuiltin) "内置" else "自定义",
                    bg = if (item.isBuiltin) theme.mutedBg else theme.successSoft,
                    fg = if (item.isBuiltin) theme.subText else theme.success,
                ).apply {
                    (layoutParams as LinearLayout.LayoutParams).marginEnd =
                        ZeroClipComponents.dp(this@SettingsActivity, 10)
                },
            )
            headerRow.addView(
                ZeroClipComponents.createSwitch(this@SettingsActivity, item.enabled, theme = theme) { desired ->
                    val ok = styleStore.setEnabled(item.id, desired)
                    if (!ok) {
                        showToast("至少需保留 1 个启用风格")
                    }
                    renderCurrentRoute(preserveScroll = true)
                },
            )
            rowBlock.addView(headerRow)

            // Row 2: Full-width prompt summary (2 lines max, clean ellipsis)
            rowBlock.addView(
                TextView(this).apply {
                    text = item.promptInstruction
                    textSize = 12.5f
                    setTextColor(theme.subText)
                    alpha = itemAlpha
                    maxLines = 2
                    ellipsize = android.text.TextUtils.TruncateAt.END
                    setLineSpacing(0f, 1.32f)
                    layoutParams = LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT,
                        ViewGroup.LayoutParams.WRAP_CONTENT,
                    ).apply {
                        topMargin = ZeroClipComponents.dp(this@SettingsActivity, 6)
                    }
                },
            )

            // Row 3: Dedicated action bar — Sort controls (left) + Edit / Delete (right)
            val actionBar = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                ).apply {
                    topMargin = ZeroClipComponents.dp(this@SettingsActivity, 10)
                }
            }
            val btnGap = ZeroClipComponents.dp(this@SettingsActivity, 6)
            actionBar.addView(
                createCompactStyleAction(
                    label = "置顶",
                    enabled = idx > 0,
                    contentDesc = "置顶${item.label}",
                ) {
                    if (styleStore.moveToTop(item.id)) {
                        showToast("已将「${item.label}」移到第 1 位")
                        renderCurrentRoute(preserveScroll = true)
                    }
                }.apply {
                    (layoutParams as LinearLayout.LayoutParams).marginEnd = btnGap
                },
            )
            actionBar.addView(
                createCompactStyleAction(
                    label = "↑",
                    enabled = idx > 0,
                    contentDesc = "上移${item.label}",
                ) {
                    if (styleStore.moveBy(item.id, -1)) {
                        renderCurrentRoute(preserveScroll = true)
                    }
                }.apply {
                    (layoutParams as LinearLayout.LayoutParams).marginEnd = btnGap
                },
            )
            actionBar.addView(
                createCompactStyleAction(
                    label = "↓",
                    enabled = idx < styles.lastIndex,
                    contentDesc = "下移${item.label}",
                ) {
                    if (styleStore.moveBy(item.id, +1)) {
                        renderCurrentRoute(preserveScroll = true)
                    }
                },
            )
            actionBar.addView(
                View(this).apply {
                    layoutParams = LinearLayout.LayoutParams(0, 1, 1f)
                },
            )
            actionBar.addView(
                createCompactStyleAction(
                    label = "编辑",
                    contentDesc = "编辑${item.label}",
                ) {
                    showRewriteStyleDialog(existing = item)
                },
            )
            if (!item.isBuiltin) {
                actionBar.addView(
                    createCompactStyleAction(
                        label = "删除",
                        isDanger = true,
                        contentDesc = "删除${item.label}",
                    ) {
                        AlertDialog.Builder(this@SettingsActivity)
                            .setTitle("删除自定义风格")
                            .setMessage("确认删除「${item.label}」吗？")
                            .setNegativeButton("取消", null)
                            .setPositiveButton("删除") { _, _ ->
                                styleStore.deleteCustom(item.id)
                                showToast("已删除「${item.label}」")
                                renderCurrentRoute(preserveScroll = true)
                            }
                            .show()
                    }.apply {
                        (layoutParams as LinearLayout.LayoutParams).marginStart = btnGap
                    },
                )
            }
            rowBlock.addView(actionBar)
            card.addView(rowBlock)
        }
        card.addView(ZeroClipComponents.createDivider(this, theme))
        card.addView(
            ZeroClipComponents.createButtonRow(
                this,
                listOf(
                    ZeroClipComponents.createButton(this, theme, "+ 新增风格", ButtonStyle.PRIMARY) {
                        showRewriteStyleDialog(existing = null)
                    },
                    ZeroClipComponents.createButton(this, theme, "恢复默认", ButtonStyle.SECONDARY) {
                        AlertDialog.Builder(this)
                            .setTitle("恢复默认改写风格")
                            .setMessage("将恢复 6 个内置风格与默认排序并清除自定义风格，确认继续？")
                            .setNegativeButton("取消", null)
                            .setPositiveButton("确认恢复") { _, _ ->
                                styleStore.resetDefaults()
                                showToast("已恢复默认风格")
                                renderCurrentRoute(preserveScroll = true)
                            }
                            .show()
                    },
                ),
            ).apply {
                (layoutParams as? LinearLayout.LayoutParams)?.topMargin = 0
                setPadding(
                    ZeroClipComponents.dp(this@SettingsActivity, 16),
                    ZeroClipComponents.dp(this@SettingsActivity, 12),
                    ZeroClipComponents.dp(this@SettingsActivity, 16),
                    ZeroClipComponents.dp(this@SettingsActivity, 14),
                )
            },
        )
        container.addView(card)
    }

    private fun showRewriteStyleDialog(existing: RewriteStyleItem?) {
        val theme = currentTheme()
        val styleStore = SettingsDependencies.rewriteStyleStore
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            val pad = ZeroClipComponents.dp(this@SettingsActivity, 18)
            setPadding(pad, ZeroClipComponents.dp(this@SettingsActivity, 10), pad, 0)
        }
        val labelInput = ZeroClipComponents.createInput(
            this,
            theme,
            hint = "风格名称（如：小红书风、公文摘要）",
        ).apply {
            setText(existing?.label.orEmpty())
        }
        val promptInput = ZeroClipComponents.createInput(
            this,
            theme,
            hint = "改写指令（如：请用简洁干练的条目化商务口吻重写）",
        ).apply {
            setText(existing?.promptInstruction.orEmpty())
            minLines = 3
            maxLines = 6
            isSingleLine = false
            gravity = Gravity.TOP or Gravity.START
        }
        box.addView(ZeroClipComponents.createLabel(this, theme, "按钮名称"))
        box.addView(labelInput)
        box.addView(ZeroClipComponents.createSpacer(this, 8))
        box.addView(ZeroClipComponents.createLabel(this, theme, "提示词指令"))
        box.addView(promptInput)

        AlertDialog.Builder(this)
            .setTitle(if (existing == null) "新增自定义改写风格" else "编辑风格：${existing.label}")
            .setView(box)
            .setNegativeButton("取消", null)
            .setPositiveButton("保存") { _, _ ->
                val label = labelInput.text.toString().trim()
                val prompt = promptInput.text.toString().trim()
                if (label.isEmpty() || prompt.isEmpty()) {
                    showToast("名称和提示词指令不能为空")
                    return@setPositiveButton
                }
                if (existing == null) {
                    val created = styleStore.addCustom(label, prompt)
                    if (created != null) {
                        showToast("已添加风格「${created.label}」")
                    }
                } else {
                    styleStore.update(existing.id, label, prompt)
                    showToast("已更新风格「$label」")
                }
                renderCurrentRoute(preserveScroll = true)
            }
            .show()
    }

    // ==================== View 2: BYOK & Online ASR Gateway ====================

    private fun renderByokGatewayView(theme: ZeroClipTheme, container: LinearLayout) {
        val st = byokController.state.value

        container.addView(
            ZeroClipComponents.createSectionTitle(
                this,
                theme,
                "场景路由（同时展示已选与实际生效）",
            ),
        )
        val routeCard = ZeroClipComponents.createCard(this, theme)
        st.sceneRoutes.forEachIndexed { idx, route ->
            if (idx > 0) routeCard.addView(ZeroClipComponents.createDivider(this, theme))
            routeCard.addView(
                ZeroClipComponents.createVerticalBlock(this).apply {
                    addView(
                        ZeroClipComponents.createFormLabelRow(
                            this@SettingsActivity,
                            theme,
                            label = route.title,
                            actionText = if (route.selectedBinding != RouteBinding.Unconfigured) "解绑" else null,
                            onAction = if (route.selectedBinding != RouteBinding.Unconfigured) {
                                {
                                    byokController.unbindScene(route.scene)
                                    renderCurrentRoute()
                                }
                            } else {
                                null
                            },
                        ),
                    )
                    val scopeText = route.actualScope?.let { " ｜ 作用域：$it" } ?: ""
                    addView(
                        ZeroClipComponents.createBodyText(
                            this@SettingsActivity,
                            theme,
                            "用户已选：${route.selectedLabel}\n本次实际生效：${route.actualLabel}$scopeText\n原因：${route.reason}",
                            color = if (route.isAvailable) theme.text else theme.danger,
                        ),
                    )
                    if (route.offlineUnavailableNotice != null) {
                        addView(
                            ZeroClipComponents.createInfoBox(
                                this@SettingsActivity,
                                theme,
                                route.offlineUnavailableNotice,
                                BadgeTone.WARN,
                            ),
                        )
                    } else if (route.isFallbackActive) {
                        addView(
                            ZeroClipComponents.createInfoBox(
                                this@SettingsActivity,
                                theme,
                                "注意：当前通过自动回退生效（已选与实际不同）",
                                BadgeTone.WARN,
                            ),
                        )
                    }
                    val chips = ZeroClipComponents.createChipGroup(this@SettingsActivity)
                    chips.addView(
                        ZeroClipComponents.createChip(
                            this@SettingsActivity,
                            theme,
                            if (route.scene == AiScene.ONLINE_ASR) {
                                if (st.offlineAsrDownloaded) "离线 SenseVoice (已下载)" else "仅离线 (未下载)"
                            } else {
                                "仅离线"
                            },
                            route.selectedBinding == RouteBinding.OfflineOnly,
                        ) {
                            byokController.bindScene(route.scene, RouteBinding.OfflineOnly)
                            val updatedRoute = byokController.state.value.sceneRoutes.firstOrNull { it.scene == route.scene }
                            val workerOn = SettingsDependencies.prefStore.prefs.value.workerEnabled
                            if (!workerOn || updatedRoute?.isAvailable != true) {
                                showToast("“仅离线”需开启「独立离线进程」并下载对应离线包（绝不会静默访问云端）")
                            }
                            renderCurrentRoute()
                        },
                    )
                    if (route.scene == AiScene.ONLINE_ASR) {
                        chips.addView(
                            ZeroClipComponents.createChip(
                                this@SettingsActivity,
                                theme,
                                "系统原生 ASR",
                                route.selectedBinding == RouteBinding.SystemNativeAsr,
                            ) {
                                byokController.bindScene(AiScene.ONLINE_ASR, RouteBinding.SystemNativeAsr)
                                renderCurrentRoute()
                            },
                        )
                    }
                    st.providers.forEach { p ->
                        chips.addView(
                            ZeroClipComponents.createChip(
                                this@SettingsActivity,
                                theme,
                                p.config.name,
                                route.selectedBinding == RouteBinding.Provider(p.config.id),
                            ) {
                                byokController.bindScene(route.scene, RouteBinding.Provider(p.config.id))
                                renderCurrentRoute()
                            },
                        )
                    }
                    addView(chips)

                    if (route.scene == AiScene.ONLINE_ASR && route.selectedBinding == RouteBinding.OfflineOnly) {
                        addView(ZeroClipComponents.createSpacer(this@SettingsActivity, 8))
                        addView(
                            ZeroClipComponents.createInfoBox(
                                this@SettingsActivity,
                                theme,
                                "端侧主模型：${AiGatewayRoutingStore.OFFLINE_ASR_MODEL_LABEL}（${if (st.offlineAsrDownloaded) "已下载 · 纯本地零上传" else "尚未下载，请前往总览页下载"}）",
                                if (st.offlineAsrDownloaded) BadgeTone.OK else BadgeTone.WARN,
                            ),
                        )
                    } else if (route.selectedBinding is RouteBinding.Provider) {
                        val pid = route.selectedBinding.providerId
                        val currentModel = route.primaryModelId.ifBlank { "默认模型" }
                        addView(ZeroClipComponents.createSpacer(this@SettingsActivity, 8))
                        addView(
                            ZeroClipComponents.createButton(
                                this@SettingsActivity,
                                theme,
                                text = "主模型：$currentModel ▾",
                                style = ButtonStyle.SECONDARY,
                            ) {
                                val options = byokController.availableModelsFor(pid, route.scene)
                                showModelPickerDialog(
                                    title = "${route.title} · 选择主模型",
                                    options = options,
                                    currentId = route.primaryModelId,
                                ) { chosen ->
                                    byokController.setPrimaryModel(route.scene, chosen.id)
                                    renderCurrentRoute(preserveScroll = true)
                                }
                            },
                        )
                    }

                    // Fallback provider & model selectors
                    addView(ZeroClipComponents.createSpacer(this@SettingsActivity, 6))
                    addView(
                        ZeroClipComponents.createButton(
                            this@SettingsActivity,
                            theme,
                            text = "兜底引擎：${route.fallbackLabel}" +
                                (if (route.fallbackProviderId != null && route.fallbackModelId.isNotBlank()) " (${route.fallbackModelId})" else "") +
                                " ▾",
                            style = ButtonStyle.SECONDARY,
                        ) {
                            showFallbackProviderPickerDialog(route, st.providers)
                        },
                    )
                    if (route.fallbackProviderId == AiGatewayRoutingStore.OFFLINE_ASR_FALLBACK_PROVIDER_ID) {
                        addView(ZeroClipComponents.createSpacer(this@SettingsActivity, 4))
                        addView(
                            ZeroClipComponents.createInfoBox(
                                this@SettingsActivity,
                                theme,
                                "兜底模型：${AiGatewayRoutingStore.OFFLINE_ASR_MODEL_LABEL}（${if (st.offlineAsrDownloaded) "端侧已就绪" else "未下载"}）",
                                if (st.offlineAsrDownloaded) BadgeTone.OK else BadgeTone.WARN,
                            ),
                        )
                    } else if (route.fallbackProviderId != null) {
                        val fbPid = route.fallbackProviderId
                        val fbModelLabel = route.fallbackModelId.ifBlank { "默认模型" }
                        addView(ZeroClipComponents.createSpacer(this@SettingsActivity, 4))
                        addView(
                            ZeroClipComponents.createButton(
                                this@SettingsActivity,
                                theme,
                                text = "兜底模型：$fbModelLabel ▾",
                                style = ButtonStyle.SECONDARY,
                            ) {
                                val options = byokController.availableModelsFor(fbPid, route.scene)
                                showModelPickerDialog(
                                    title = "${route.title} · 选择兜底模型",
                                    options = options,
                                    currentId = route.fallbackModelId,
                                ) { chosen ->
                                    byokController.setFallback(route.scene, fbPid, chosen.id)
                                    renderCurrentRoute(preserveScroll = true)
                                }
                            },
                        )
                    }

                    if (route.scene == AiScene.THINK_REWRITE_ASK) {
                        addView(ZeroClipComponents.createSpacer(this@SettingsActivity, 8))
                        addView(
                            ZeroClipComponents.createFormLabelRow(
                                this@SettingsActivity,
                                theme,
                                label = "Ask AI 思考深度",
                            ),
                        )
                        val effortChips = ZeroClipComponents.createChipGroup(this@SettingsActivity)
                        AiGatewayCatalog.EFFORT_OPTIONS.forEach { effort ->
                            effortChips.addView(
                                ZeroClipComponents.createChip(
                                    this@SettingsActivity,
                                    theme,
                                    effort,
                                    st.askAiEffort == effort,
                                ) {
                                    byokController.setAskAiEffort(effort)
                                    renderCurrentRoute(preserveScroll = true)
                                },
                            )
                        }
                        addView(effortChips)
                    }
                },
            )
        }
        routeCard.addView(ZeroClipComponents.createDivider(this, theme))
        routeCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "允许自动回退",
                subtitle = "关闭时失败或解绑不自动切换；选择“仅离线”时绝不访问云端",
                trailing = ZeroClipComponents.createSwitch(this, st.autoFallbackOn, theme = theme) {
                    byokController.setAutoFallbackOn(it)
                    renderCurrentRoute()
                },
            ),
        )
        routeCard.addView(
            LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                setPadding(
                    ZeroClipComponents.dp(this@SettingsActivity, ZeroClipDefaults.ROW_HORIZONTAL_PADDING_DP),
                    0,
                    ZeroClipComponents.dp(this@SettingsActivity, ZeroClipDefaults.ROW_HORIZONTAL_PADDING_DP),
                    ZeroClipComponents.dp(this@SettingsActivity, ZeroClipDefaults.ROW_VERTICAL_PADDING_DP),
                )
                addView(
                    ZeroClipComponents.createInfoBox(
                        this@SettingsActivity,
                        theme,
                        "单路互斥规则：每个场景同一时刻仅生效唯一主路由；下载或启用离线包绝不覆盖、抢占已绑定的在线云端模型，也不会双路并发。",
                        BadgeTone.BLUE,
                    ),
                )
            },
        )
        container.addView(routeCard)

        val recBtn = ZeroClipComponents.createButton(
            this,
            theme,
            text = "一键应用推荐路由",
            style = ButtonStyle.PRIMARY,
        ) {
            byokController.applyRecommendedRouting()
            showToast("已应用推荐路由（保留现有 API Key）")
            renderCurrentRoute(preserveScroll = true)
        }
        container.addView(ZeroClipComponents.createButtonRow(this, listOf(recBtn)))

        val probeBtn = ZeroClipComponents.createButton(
            this,
            theme,
            text = if (st.isBatchProbing) "探测中…" else "分项探测已配置供应商",
            style = ButtonStyle.SECONDARY,
            enabled = !st.isBatchProbing,
        ) {
            activityScope.launch {
                byokController.probeAllConfigured()
                renderCurrentRoute(preserveScroll = true)
            }
        }
        val addBtn = ZeroClipComponents.createButton(this, theme, "+ 添加自定义供应商", ButtonStyle.SECONDARY) {
            editorController.openNewCustomProvider()
            navigateTo(SettingsViewRoute.PROVIDER_EDITOR)
        }
        container.addView(ZeroClipComponents.createButtonRow(this, listOf(probeBtn, addBtn)))

        container.addView(
            ZeroClipComponents.createSectionTitle(
                this,
                theme,
                "供应商预设与自定义（修改已授权端点需重新授权确认）",
            ),
        )
        val pCard = ZeroClipComponents.createCard(this, theme)
        st.providers.forEachIndexed { idx, item ->
            if (idx > 0) pCard.addView(ZeroClipComponents.createDivider(this, theme))
            val cfg = item.config
            val badge = when {
                cfg.requiresEndpointReauth -> ZeroClipComponents.createBadge(this, theme, "需重授权", BadgeTone.WARN)
                item.boundScenes.isNotEmpty() -> ZeroClipComponents.createBadge(this, theme, "已绑定(${item.boundScenes.size})", BadgeTone.BLUE)
                item.hasCredential -> ZeroClipComponents.createBadge(
                    this,
                    theme,
                    item.latestProbe?.streamTtftMs?.let { "TTFT ${it}ms" } ?: "已配 Key",
                    BadgeTone.OK,
                )
                else -> ZeroClipComponents.createBadge(this, theme, "未配置 ›", BadgeTone.MUTED)
            }
            val asrPart = cfg.asrModelId?.takeIf { it.isNotBlank() }?.let { "ASR: $it" } ?: ""
            val chatPart = cfg.chatModelId.takeIf { it.isNotBlank() }?.let { "对话模型：$it" } ?: "纯语音 ASR 引擎"
            val cachedCount = st.cachedModelCounts[cfg.id] ?: 0
            val cachePart = if (cachedCount > 0) "\n已拉取 $cachedCount 个模型" else ""
            val modelLine = if (asrPart.isNotEmpty()) "$chatPart · $asrPart$cachePart" else "$chatPart$cachePart"
            pCard.addView(
                ZeroClipComponents.createRow(
                    this,
                    theme,
                    title = cfg.name,
                    subtitle = "${cfg.baseUrl}\n$modelLine",
                    trailing = badge,
                    onClick = {
                        editorController.openProvider(cfg.id)
                        navigateTo(SettingsViewRoute.PROVIDER_EDITOR)
                    },
                ),
            )
        }
        container.addView(pCard)

        renderAiConfigPortabilityCard(theme, container)

        // 帮写改写风格自定义（迁移至 AI 助手与云端网关页面）
        renderRewriteStylesCard(theme, container)

        st.statusMessage?.let { msg ->
            container.addView(ZeroClipComponents.createInfoBox(this, theme, msg, BadgeTone.BLUE))
        }
    }


    // ==================== View 3: Provider Editor & Probe Card ====================

    private fun renderProviderEditorView(theme: ZeroClipTheme, container: LinearLayout) {
        val st = editorController.state.value
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "服务凭据与接口"))
        val card = ZeroClipComponents.createCard(this, theme)

        if (!st.isBuiltinPreset) {
            card.addView(
                ZeroClipComponents.createVerticalBlock(this).apply {
                    addView(ZeroClipComponents.createFormLabelRow(this@SettingsActivity, theme, "供应商名称"))
                    val nameInput = ZeroClipComponents.createInput(
                        this@SettingsActivity,
                        theme,
                        hint = "例如：硅基流动 / OpenRouter / 自建服务",
                        initialValue = st.name,
                    )
                    nameInput.addTextChangedListener(SimpleTextWatcher { editorController.updateName(it) })
                    addView(nameInput)
                },
            )
            card.addView(ZeroClipComponents.createDivider(this, theme))
        }

        // API Key input (NO sample key fill button)
        if (st.providerId == "xfyun_asr") {
            card.addView(
                ZeroClipComponents.createVerticalBlock(this).apply {
                    addView(
                        ZeroClipComponents.createFormLabelRow(
                            this@SettingsActivity,
                            theme,
                            label = "讯飞三要素凭据（APPID / APIKey / APISecret）",
                            actionText = if (st.hasCredentialOrDraft) "清空凭据" else null,
                            onAction = if (st.hasCredentialOrDraft) {
                                {
                                    editorController.requestClearStoredKey()
                                    renderCurrentRoute()
                                }
                            } else {
                                null
                            },
                        ),
                    )
                    val initialParts = if (st.apiKeyDraft.isNotBlank()) {
                        val split = st.apiKeyDraft.split(':', limit = 3)
                        Triple(
                            split.getOrElse(0) { "" },
                            split.getOrElse(1) { "" },
                            split.getOrElse(2) { "" },
                        )
                    } else {
                        Triple("", "", "")
                    }
                    var appIdDraft = initialParts.first
                    var accessKeyIdDraft = initialParts.second
                    var accessKeySecretDraft = initialParts.third
                    fun syncXfyunDraft() {
                        val a = appIdDraft.trim()
                        val k = accessKeyIdDraft.trim()
                        val s = accessKeySecretDraft.trim()
                        if (a.isEmpty() && k.isEmpty() && s.isEmpty()) {
                            editorController.updateApiKeyDraft("")
                        } else {
                            editorController.updateApiKeyDraft("$a:$k:$s")
                        }
                    }
                    val hasStored = !st.existingCredRef.isNullOrBlank() && !st.clearStoredKeyRequested
                    val storedHint = if (hasStored) "已安全保存，留空则保持不变" else null

                    addView(ZeroClipComponents.createBodyText(this@SettingsActivity, theme, "APPID", color = theme.subText))
                    val appIdInput = ZeroClipComponents.createInput(
                        this@SettingsActivity,
                        theme,
                        hint = storedHint ?: "输入讯飞控制台 APPID",
                        initialValue = appIdDraft,
                    )
                    appIdInput.addTextChangedListener(
                        SimpleTextWatcher {
                            appIdDraft = it
                            syncXfyunDraft()
                        },
                    )
                    addView(appIdInput)
                    addView(ZeroClipComponents.createSpacer(this@SettingsActivity, 8))

                    addView(ZeroClipComponents.createBodyText(this@SettingsActivity, theme, "APIKey (accessKeyId)", color = theme.subText))
                    val accessKeyIdInput = ZeroClipComponents.createInput(
                        this@SettingsActivity,
                        theme,
                        hint = storedHint ?: "输入 accessKeyId（APIKey）",
                        initialValue = accessKeyIdDraft,
                        isPassword = true,
                    )
                    accessKeyIdInput.addTextChangedListener(
                        SimpleTextWatcher {
                            accessKeyIdDraft = it
                            syncXfyunDraft()
                        },
                    )
                    addView(accessKeyIdInput)
                    addView(ZeroClipComponents.createSpacer(this@SettingsActivity, 8))

                    addView(ZeroClipComponents.createBodyText(this@SettingsActivity, theme, "APISecret (accessKeySecret)", color = theme.subText))
                    val accessKeySecretInput = ZeroClipComponents.createInput(
                        this@SettingsActivity,
                        theme,
                        hint = storedHint ?: "输入 accessKeySecret（APISecret）",
                        initialValue = accessKeySecretDraft,
                        isPassword = true,
                    )
                    accessKeySecretInput.addTextChangedListener(
                        SimpleTextWatcher {
                            accessKeySecretDraft = it
                            syncXfyunDraft()
                        },
                    )
                    addView(accessKeySecretInput)
                    addView(ZeroClipComponents.createSpacer(this@SettingsActivity, 6))
                    addView(
                        ZeroClipComponents.createBodyText(
                            this@SettingsActivity,
                            theme,
                            "保存时将自动打包为 appId:accessKeyId:accessKeySecret 存入安全凭据库，绝不写入 byok_state.json 或 .tnbak 备份。修改时三项全留空可保留原有凭据。",
                        ),
                    )
                },
            )
        } else {
            card.addView(
                ZeroClipComponents.createVerticalBlock(this).apply {
                    addView(
                        ZeroClipComponents.createFormLabelRow(
                            this@SettingsActivity,
                            theme,
                            label = "API Key",
                            actionText = if (st.hasCredentialOrDraft) "清空凭据" else null,
                            onAction = if (st.hasCredentialOrDraft) {
                                {
                                    editorController.requestClearStoredKey()
                                    renderCurrentRoute()
                                }
                            } else {
                                null
                            },
                        ),
                    )
                    val keyHint = if (!st.existingCredRef.isNullOrBlank() && !st.clearStoredKeyRequested) {
                        "已安全保存凭据，留空则保持不变"
                    } else {
                        "输入你的 API Key（受控存储在安全凭据库）"
                    }
                    val keyInput = ZeroClipComponents.createInput(
                        this@SettingsActivity,
                        theme,
                        hint = keyHint,
                        initialValue = st.apiKeyDraft,
                        isPassword = true,
                    )
                    keyInput.addTextChangedListener(SimpleTextWatcher { editorController.updateApiKeyDraft(it) })
                    addView(keyInput)
                    addView(ZeroClipComponents.createSpacer(this@SettingsActivity, 6))
                    addView(
                        ZeroClipComponents.createBodyText(
                            this@SettingsActivity,
                            theme,
                            "凭据仅通过受控句柄引用，绝不写入 .tnbak 备份文件。",
                        ),
                    )
                },
            )
        }
        container.addView(card)
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "模型与场景绑定"))
        val modelCard = ZeroClipComponents.createCard(this, theme)

        // Chat model ID (hidden for pure-ASR providers such as doubao_asr)
        if (!st.isPureAsrProvider) {
            modelCard.addView(
                ZeroClipComponents.createVerticalBlock(this).apply {
                    addView(
                        ZeroClipComponents.createFormLabelRow(
                            this@SettingsActivity,
                            theme,
                            label = "对话模型 ID",
                            actionText = if (st.supportsModelFetch) {
                                if (st.isFetchingModels) "拉取中…" else "拉取在线模型 (/models)"
                            } else {
                                null
                            },
                            onAction = if (st.supportsModelFetch && !st.isFetchingModels) {
                                {
                                    activityScope.launch {
                                        val result = editorController.fetchRemoteModels()
                                        if (editorController.state.value.reauthDialog != null) {
                                            showEndpointReauthDialog(editorController.state.value.reauthDialog!!)
                                        } else {
                                            result.onSuccess { list ->
                                                showToast("已拉取 ${list.size} 个可用模型")
                                            }.onFailure { err ->
                                                showToast(err.message ?: "拉取失败")
                                            }
                                            renderCurrentRoute(preserveScroll = true)
                                        }
                                    }
                                }
                            } else {
                                null
                            },
                        ),
                    )
                    val chatOptions = st.availableModels.filter { it.capability == ModelCapability.CHAT }
                    if (chatOptions.isNotEmpty()) {
                        addView(
                            ZeroClipComponents.createButton(
                                this@SettingsActivity,
                                theme,
                                text = "从列表选择模型（共 ${chatOptions.size} 个）▾",
                                style = ButtonStyle.SECONDARY,
                            ) {
                                showModelPickerDialog(
                                    title = "选择对话模型",
                                    options = chatOptions,
                                    currentId = st.chatModelId,
                                ) { chosen ->
                                    editorController.updateChatModelId(chosen.id)
                                    renderCurrentRoute(preserveScroll = true)
                                }
                            },
                        )
                        addView(ZeroClipComponents.createSpacer(this@SettingsActivity, 6))
                    }
                    val modelInput = ZeroClipComponents.createInput(
                        this@SettingsActivity,
                        theme,
                        hint = "输入或点选预设对话模型 ID",
                        initialValue = st.chatModelId,
                    )
                    modelInput.addTextChangedListener(SimpleTextWatcher { editorController.updateChatModelId(it) })
                    addView(modelInput)
                    if (st.presetModels.isNotEmpty()) {
                        val chips = ZeroClipComponents.createChipGroup(this@SettingsActivity)
                        st.presetModels.forEach { modelId ->
                            chips.addView(
                                ZeroClipComponents.createChip(this@SettingsActivity, theme, modelId, st.chatModelId == modelId) {
                                    editorController.updateChatModelId(modelId)
                                    renderCurrentRoute(preserveScroll = true)
                                },
                            )
                        }
                        addView(chips)
                    }
                },
            )
            modelCard.addView(ZeroClipComponents.createDivider(this, theme))
        }

        // ASR model ID (required for pure-ASR providers, optional otherwise)
        modelCard.addView(
            ZeroClipComponents.createVerticalBlock(this).apply {
                val asrLabel = if (st.isPureAsrProvider) "ASR 语音识别模型 ID" else "可选 ASR 语音识别模型 ID"
                addView(ZeroClipComponents.createFormLabelRow(this@SettingsActivity, theme, asrLabel))
                val asrHint = when (st.providerId) {
                    "siliconflow" -> "推荐 FunAudioLLM/SenseVoiceSmall 或 TeleAI/TeleSpeechASR"
                    "dashscope" -> "推荐 qwen3-asr-flash"
                    "doubao_asr" -> "默认 seed-asr-realtime-2.5-261225（仅填单个 X-Api-Key 即可保存）"
                    "xfyun_asr" -> "默认 rtasr-llm-autodialect（中英 + 202 种方言免切 + 角色分离）"
                    "minimax" -> "默认 asr-1.0"
                    "deepseek" -> "默认 deepseek-asr（官方 /v1/tools/asr，无需传 model）"
                    else -> "例如：FunAudioLLM/SenseVoiceSmall / qwen3-asr-flash（留空表示不提供 ASR）"
                }
                val asrOptions = st.availableModels.filter { it.capability == ModelCapability.ASR }
                if (asrOptions.isNotEmpty()) {
                    addView(
                        ZeroClipComponents.createButton(
                            this@SettingsActivity,
                            theme,
                            text = "从列表选择 ASR 模型（共 ${asrOptions.size} 个）▾",
                            style = ButtonStyle.SECONDARY,
                        ) {
                            showModelPickerDialog(
                                title = "选择 ASR 语音模型",
                                options = asrOptions,
                                currentId = st.asrModelId,
                            ) { chosen ->
                                editorController.updateAsrModelId(chosen.id)
                                renderCurrentRoute(preserveScroll = true)
                            }
                        },
                    )
                    addView(ZeroClipComponents.createSpacer(this@SettingsActivity, 6))
                }
                val asrInput = ZeroClipComponents.createInput(
                    this@SettingsActivity,
                    theme,
                    hint = asrHint,
                    initialValue = st.asrModelId,
                )
                asrInput.addTextChangedListener(SimpleTextWatcher { editorController.updateAsrModelId(it) })
                addView(asrInput)
                val asrPresets = when (st.providerId) {
                    "siliconflow" -> listOf("FunAudioLLM/SenseVoiceSmall", "TeleAI/TeleSpeechASR")
                    "dashscope" -> listOf("qwen3-asr-flash")
                    "doubao_asr" -> listOf(
                        "seed-asr-realtime-2.5-261225",
                        "seed-asr-realtime-2.0",
                        "volc.seedasr.sauc.duration",
                        "volc.bigasr.auc_turbo",
                    )
                    "xfyun_asr" -> listOf(
                        "rtasr-llm-autodialect",
                        "rtasr-llm-autominor",
                    )
                    "minimax" -> listOf("asr-1.0")
                    "deepseek" -> listOf("deepseek-asr")
                    else -> emptyList()
                }
                if (asrPresets.isNotEmpty()) {
                    val asrChips = ZeroClipComponents.createChipGroup(this@SettingsActivity)
                    asrPresets.forEach { preset ->
                        asrChips.addView(
                            ZeroClipComponents.createChip(this@SettingsActivity, theme, preset, st.asrModelId == preset) {
                                editorController.updateAsrModelId(preset)
                                renderCurrentRoute(preserveScroll = true)
                            },
                        )
                    }
                    addView(asrChips)
                }
                if (st.providerId == "doubao_asr") {
                    addView(ZeroClipComponents.createSpacer(this@SettingsActivity, 4))
                    addView(
                        ZeroClipComponents.createBodyText(
                            this@SettingsActivity,
                            theme,
                            "提示：seed-asr-realtime-* 使用新版 Realtime JSON WebSocket 协议（仅需单个 X-Api-Key，原生支持逐字流式、主讲人降噪与会议声纹分离，自动旁路本地流式与声纹包）；sauc 型号保留旧版二进制流式兼容。",
                            color = theme.subText,
                        ),
                    )
                } else if (st.providerId == "xfyun_asr") {
                    addView(ZeroClipComponents.createSpacer(this@SettingsActivity, 4))
                    addView(
                        ZeroClipComponents.createBodyText(
                            this@SettingsActivity,
                            theme,
                            "提示：讯飞实时转写大模型（rtasr_llm）原生支持逐字流式、方言/多语种免切与会议角色分离，已自动旁路本地流式与声纹包；rtasr-llm-autodialect 支持中英及 202 种方言免切，rtasr-llm-autominor 支持多语种免切。",
                            color = theme.subText,
                        ),
                    )
                }
            },
        )
        container.addView(modelCard)
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "接口地址与安全策略"))
        val endpointCard = ZeroClipComponents.createCard(this, theme)

        // Base URL with mandatory re-auth note
        endpointCard.addView(
            ZeroClipComponents.createVerticalBlock(this).apply {
                addView(
                    ZeroClipComponents.createFormLabelRow(
                        this@SettingsActivity,
                        theme,
                        label = "接口地址 (Base URL)",
                        actionText = if (st.defaultBaseUrl.isNotBlank()) "恢复默认" else null,
                        onAction = if (st.defaultBaseUrl.isNotBlank()) {
                            {
                                editorController.resetDefaultBaseUrl()
                                renderCurrentRoute()
                            }
                        } else {
                            null
                        },
                    ),
                )
                val urlInput = ZeroClipComponents.createInput(
                    this@SettingsActivity,
                    theme,
                    hint = "例如：https://api.example.com/v1",
                    initialValue = st.baseUrl,
                    inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI,
                )
                urlInput.addTextChangedListener(SimpleTextWatcher { editorController.updateBaseUrl(it) })
                addView(urlInput)
                addView(ZeroClipComponents.createSpacer(this@SettingsActivity, 6))
                val hintColor = if (st.requiresEndpointReauth) theme.warning else theme.subText
                addView(
                    ZeroClipComponents.createBodyText(
                        this@SettingsActivity,
                        theme,
                        if (st.requiresEndpointReauth) {
                            "检测到接口地址已变更：测速与保存均已锁定，需弹窗确认重新授权。"
                        } else {
                            "安全策略：修改已绑定凭据的接口地址后，测速与保存均须重新授权确认。"
                        },
                        color = hintColor,
                    ),
                )
            },
        )
        endpointCard.addView(ZeroClipComponents.createDivider(this, theme))

        // Scene bindings
        endpointCard.addView(
            ZeroClipComponents.createVerticalBlock(this).apply {
                addView(ZeroClipComponents.createFormLabelRow(this@SettingsActivity, theme, "场景独立绑定 / 解绑"))
                val chips = ZeroClipComponents.createChipGroup(this@SettingsActivity)
                chips.addView(
                    ZeroClipComponents.createChip(this@SettingsActivity, theme, "帮写 / 改写 / 问 AI", st.bindThink) {
                        editorController.setBindThink(!st.bindThink)
                        renderCurrentRoute()
                    },
                )
                chips.addView(
                    ZeroClipComponents.createChip(this@SettingsActivity, theme, "语音顺句 / 直译", st.bindVoice) {
                        editorController.setBindVoice(!st.bindVoice)
                        renderCurrentRoute()
                    },
                )
                chips.addView(
                    ZeroClipComponents.createChip(this@SettingsActivity, theme, "在线 ASR 识别", st.bindAsr) {
                        editorController.setBindAsr(!st.bindAsr)
                        renderCurrentRoute()
                    },
                )
                addView(chips)
            },
        )
        container.addView(endpointCard)
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "连通性与测速报告"))
        val probeCard = ZeroClipComponents.createCard(this, theme)

        // Itemized Probe Report Card
        probeCard.addView(
            ZeroClipComponents.createVerticalBlock(this).apply {
                addView(ZeroClipComponents.createFormLabelRow(this@SettingsActivity, theme, "分项能力探测报告"))
                val report = st.probeReport
                if (report == null) {
                    addView(
                        ZeroClipComponents.createBodyText(
                            this@SettingsActivity,
                            theme,
                            "点击下方「分项测速」执行真实流式探测，检查连通性、首字延迟与生成速率。",
                        ),
                    )
                } else {
                    val ttftText = report.streamTtftMs?.let { "$it ms" } ?: "—"
                    val tpsText = report.tokPerSec?.let { String.format(Locale.ROOT, "%.1f tok/s", it) } ?: "—"
                    val summary = buildString {
                        appendLine("对话连通性：${if (report.chatOk) "通过" else "失败"}")
                        appendLine("首字延迟：$ttftText")
                        appendLine("生成速度：$tpsText")
                        appendLine("语音识别支持：${if (report.asrCapable) "支持" else "不支持"}")
                        if (report.errorKind != ProbeErrorKind.NONE) {
                            appendLine("异常类型：${report.errorKind}")
                        }
                        append("说明：${report.detail}")
                    }
                    val tone = if (report.chatOk && report.errorKind == ProbeErrorKind.NONE) BadgeTone.OK else BadgeTone.DANGER
                    addView(ZeroClipComponents.createInfoBox(this@SettingsActivity, theme, summary, tone))
                }
            },
        )
        container.addView(probeCard)

        // Actions
        val probeBtn = ZeroClipComponents.createButton(
            this,
            theme,
            text = if (st.isProbing) "探测中…" else "分项测速",
            style = ButtonStyle.SECONDARY,
            enabled = !st.isProbing,
        ) {
            activityScope.launch {
                val outcome = editorController.requestProbe()
                if (outcome is ProbeActionOutcome.ReauthRequired) {
                    showEndpointReauthDialog(outcome.dialog)
                } else {
                    renderCurrentRoute()
                }
            }
        }
        val saveBtn = ZeroClipComponents.createButton(this, theme, "保存配置", ButtonStyle.PRIMARY) {
            when (val outcome = editorController.requestSave()) {
                is SaveActionOutcome.ReauthRequired -> showEndpointReauthDialog(outcome.dialog)
                is SaveActionOutcome.Saved -> {
                    showToast("配置已保存")
                    byokController.refresh()
                    renderCurrentRoute(preserveScroll = true)
                }
                is SaveActionOutcome.ValidationError -> {
                    showToast(outcome.message)
                    renderCurrentRoute()
                }
            }
        }
        container.addView(ZeroClipComponents.createButtonRow(this, listOf(probeBtn, saveBtn)))

        if (!st.isNew && !st.isBuiltinPreset) {
            val delBtn = ZeroClipComponents.createButton(this, theme, "删除此自定义供应商", ButtonStyle.DANGER) {
                AlertDialog.Builder(this)
                    .setTitle("删除自定义供应商")
                    .setMessage("删除后将彻底销毁对应凭据，并把原绑定场景置为「未配置」。")
                    .setNegativeButton("取消", null)
                    .setPositiveButton("确认删除") { _, _ ->
                        editorController.deleteCurrentProvider()
                        byokController.refresh()
                        navigateTo(SettingsViewRoute.BYOK_GATEWAY)
                    }
                    .show()
            }
            container.addView(ZeroClipComponents.createButtonRow(this, listOf(delBtn)))
        }

        st.statusMessage?.let { msg ->
            container.addView(ZeroClipComponents.createInfoBox(this, theme, msg, BadgeTone.BLUE))
        }

        st.reauthDialog?.let { showEndpointReauthDialog(it) }
    }

    private fun showFallbackProviderPickerDialog(
        route: SceneRouteDisplay,
        providers: List<ProviderSummaryItem>,
    ) {
        val st = byokController.state.value
        val includeOfflineSenseVoice = route.scene == AiScene.ONLINE_ASR
        val eligible = providers.filter { item ->
            if (route.scene == AiScene.ONLINE_ASR) {
                !item.config.asrModelId.isNullOrBlank() ||
                    AiGatewayCatalog.asrPresetIdsFor(item.config.id).isNotEmpty()
            } else {
                item.config.chatModelId.isNotBlank() ||
                    AiGatewayCatalog.chatPresetIdsFor(item.config.id).isNotEmpty()
            }
        }
        val labelList = mutableListOf("无（不配置兜底）")
        if (includeOfflineSenseVoice) {
            labelList.add(
                "离线 SenseVoice（${if (st.offlineAsrDownloaded) "端侧已下载 · 零费用" else "未下载"}）",
            )
        }
        eligible.forEach { item ->
            val keyTag = if (item.hasCredential) "已配 Key" else "未配 Key"
            labelList.add("${item.config.name}（$keyTag）")
        }

        AlertDialog.Builder(this)
            .setTitle("${route.title} · 选择兜底引擎")
            .setItems(labelList.toTypedArray()) { _, which ->
                val providerOffset = if (includeOfflineSenseVoice) 2 else 1
                when {
                    which == 0 -> {
                        byokController.setFallback(route.scene, null, null)
                    }
                    includeOfflineSenseVoice && which == 1 -> {
                        byokController.setFallback(
                            route.scene,
                            AiGatewayRoutingStore.OFFLINE_ASR_FALLBACK_PROVIDER_ID,
                            AiGatewayRoutingStore.OFFLINE_ASR_MODEL_LABEL,
                        )
                    }
                    else -> {
                        val chosen = eligible[which - providerOffset].config
                        val defaultModel = if (route.scene == AiScene.ONLINE_ASR) {
                            chosen.asrModelId ?: AiGatewayCatalog.asrPresetIdsFor(chosen.id).firstOrNull().orEmpty()
                        } else {
                            chosen.chatModelId.ifBlank { AiGatewayCatalog.chatPresetIdsFor(chosen.id).firstOrNull().orEmpty() }
                        }
                        byokController.setFallback(route.scene, chosen.id, defaultModel)
                    }
                }
                renderCurrentRoute(preserveScroll = true)
            }
            .setNegativeButton("取消", null)
            .show()
    }

    private fun showModelPickerDialog(
        title: String,
        options: List<ModelOption>,
        currentId: String,
        onSelected: (ModelOption) -> Unit,
    ) {
        if (options.isEmpty()) {
            showToast("暂无可选模型，请先点击「拉取在线模型」或手动输入")
            return
        }
        val density = resources.displayMetrics.density
        val container = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding((16 * density).roundToInt(), (10 * density).roundToInt(), (16 * density).roundToInt(), 0)
        }
        val listView = android.widget.ListView(this)
        var filtered = options
        fun buildLabels(items: List<ModelOption>): List<String> = items.map { opt ->
            val check = if (opt.id == currentId) "✓ " else ""
            val tagPart = if (opt.tag.isNotBlank()) " [${opt.tag}]" else ""
            val namePart = if (opt.displayName != opt.id) "${opt.displayName}\n${opt.id}" else opt.id
            "$check$namePart$tagPart"
        }
        val adapter = android.widget.ArrayAdapter(this, android.R.layout.simple_list_item_1, buildLabels(filtered).toMutableList())
        listView.adapter = adapter

        if (options.size > 12) {
            val search = android.widget.EditText(this).apply {
                hint = "搜索模型名称或 ID…"
                setSingleLine(true)
            }
            search.addTextChangedListener(SimpleTextWatcher { query ->
                val q = query.trim().lowercase(Locale.ROOT)
                filtered = if (q.isEmpty()) {
                    options
                } else {
                    options.filter {
                        it.id.lowercase(Locale.ROOT).contains(q) ||
                            it.displayName.lowercase(Locale.ROOT).contains(q) ||
                            it.tag.lowercase(Locale.ROOT).contains(q)
                    }
                }
                adapter.clear()
                adapter.addAll(buildLabels(filtered))
                adapter.notifyDataSetChanged()
            })
            container.addView(search)
        }
        container.addView(
            listView,
            LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                (340 * density).roundToInt(),
            ),
        )
        val dialog = AlertDialog.Builder(this)
            .setTitle(title)
            .setView(container)
            .setNegativeButton("取消", null)
            .create()
        listView.setOnItemClickListener { _, _, position, _ ->
            val chosen = filtered.getOrNull(position) ?: return@setOnItemClickListener
            dialog.dismiss()
            onSelected(chosen)
        }
        dialog.show()
    }

    private fun showEndpointReauthDialog(dialog: EndpointReauthDialogState) {
        activeReauthDialog?.dismiss()
        activeReauthDialog = AlertDialog.Builder(this)
            .setTitle("请求地址变更 · 需重新授权")
            .setMessage(dialog.message)
            .setCancelable(false)
            .setNegativeButton("取消") { _, _ ->
                activeReauthDialog = null
                editorController.dismissEndpointReauth()
                renderCurrentRoute()
            }
            .setPositiveButton("确认重新授权") { _, _ ->
                activeReauthDialog = null
                activityScope.launch {
                    val result = editorController.confirmEndpointReauth()
                    if (result is SaveActionOutcome.Saved) {
                        showToast("已重新授权并保存")
                        byokController.refresh()
                        renderCurrentRoute(preserveScroll = true)
                    } else {
                        renderCurrentRoute()
                    }
                }
            }
            .show()
    }

    // ==================== View 4: Dict Manager, Self-Evolution & .tnbak Backup ====================

    private fun renderDictManagerView(theme: ZeroClipTheme, container: LinearLayout) {
        val st = dictController.state.value

        // 1. 词库总览
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "词库总览"))
        val ovCard = ZeroClipComponents.createCard(this, theme)
        ovCard.addView(
            ZeroClipComponents.createStatGrid(
                this,
                theme,
                listOf(
                    StatItem(String.format(Locale.ROOT, "%.2f 万", st.totalActiveWords / 10000.0), "活跃总词条", BadgeTone.BLUE),
                    StatItem("${st.enabledShardCount} 个", "已启用分片", BadgeTone.MUTED),
                    StatItem("${st.unigramCount}/${st.bigramCount}", "个人词/搭配", BadgeTone.OK),
                ),
            ),
        )
        container.addView(ovCard)

        // 2. 导入外部词库
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "导入外部词库"))
        val impCard = ZeroClipComponents.createCard(this, theme)
        impCard.addView(
            ZeroClipComponents.createVerticalBlock(this).apply {
                addView(
                    ZeroClipComponents.createBodyText(
                        this@SettingsActivity,
                        theme,
                        "支持格式：.scel（搜狗细胞词库） / .dict.yaml（Rime） / .txt / .csv\n实验性支持：.bdict（百度词库）",
                    ),
                )
                val pickBtn = ZeroClipComponents.createButton(
                    this@SettingsActivity,
                    theme,
                    "选择本地词库文件导入",
                    ButtonStyle.PRIMARY,
                ) {
                    pickDictLauncher.launch(DictImportFilter.SAF_MIME_TYPES)
                }
                addView(ZeroClipComponents.createButtonRow(this@SettingsActivity, listOf(pickBtn)))
            },
        )
        container.addView(impCard)

        // 2.5 内置精选词包（按需启停，默认关闭）
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "内置精选词包（按需启停）"))
        val builtinCard = ZeroClipComponents.createCard(this, theme)
        val rustRepo = SettingsDependencies.dictRepository as? com.typeneo.dict.RustPersonalDictRepository
        com.typeneo.dict.BuiltinDictCatalog.packs.forEachIndexed { idx, pack ->
            if (idx > 0) builtinCard.addView(ZeroClipComponents.createDivider(this, theme))
            val mounted = st.shards.firstOrNull {
                com.typeneo.dict.BuiltinDictCatalog.packIdFromShard(it.id) == pack.id
            }
            val isBusy = busyBuiltinPackIds.contains(pack.id)
            val packEnabled = mounted?.enabled == true
            val statusBadge = when {
                isBusy -> "加载中…"
                mounted == null -> "未启用 · ${pack.approxCountLabel}"
                mounted.enabled -> "已启用 · ${mounted.wordCount} 词"
                else -> "已载入 · 已停用（${mounted.wordCount} 词）"
            }
            val toggle = ZeroClipComponents.createSwitch(this, packEnabled, theme = theme) { desired ->
                if (rustRepo == null) {
                    showToast("词库引擎尚未就绪")
                    renderCurrentRoute(preserveScroll = true)
                    return@createSwitch
                }
                if (busyBuiltinPackIds.contains(pack.id)) return@createSwitch
                busyBuiltinPackIds.add(pack.id)
                renderCurrentRoute(preserveScroll = true)
                activityScope.launch {
                    val res = kotlinx.coroutines.withContext(Dispatchers.IO) {
                        rustRepo.setBuiltinPackEnabled(applicationContext, pack, desired)
                    }
                    busyBuiltinPackIds.remove(pack.id)
                    dictController.refresh()
                    when (res) {
                        is DictImportExecutionResult.Success -> {
                            val msg = if (desired) {
                                "已启用「${pack.name}」（${res.wordCount} 词）"
                            } else {
                                "已停用「${pack.name}」"
                            }
                            showToast(msg)
                        }
                        is DictImportExecutionResult.Failed -> showToast(res.reason)
                    }
                    renderCurrentRoute(preserveScroll = true)
                }
            }.apply {
                this.isEnabled = !isBusy
            }
            builtinCard.addView(
                ZeroClipComponents.createRow(
                    this,
                    theme,
                    title = pack.name,
                    subtitle = "${pack.subtitle}\n$statusBadge",
                    trailing = toggle,
                ),
            )
        }
        container.addView(builtinCard)

        // 2.6 每日热词热梗词库（按需开启，每 24 小时自动更新）
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "每日热词热梗词库"))
        val hotwordsCard = ZeroClipComponents.createCard(this, theme)
        val extraStore = SettingsDependencies.extraPrefsStore
        val hwEnabled = extraStore.dailyHotwordsEnabled.value
        val hwUpdatedMs = extraStore.dailyHotwordsLastUpdatedMs.value
        val hwCount = extraStore.dailyHotwordsWordCount.value
        val hwTimeLabel = if (hwUpdatedMs > 0L) {
            java.text.SimpleDateFormat("yyyy-MM-dd HH:mm", Locale.ROOT).format(java.util.Date(hwUpdatedMs))
        } else {
            "尚未更新"
        }
        val hwStatusLine = if (isDailyHotwordsBusy) {
            "正在抓取热搜词条并编译本地双拼分片…"
        } else {
            "上次更新：$hwTimeLabel · 当前词数：$hwCount 词\nB站 / 抖音 / 百度 / 头条热榜聚合 · 30天滚动词池（自动过滤残句噪声）"
        }
        val triggerHotwordsRefresh: () -> Unit = {
            if (!isDailyHotwordsBusy) {
                val updater = runCatching { com.typeneo.di.TypeNeoAppGraph.get(applicationContext).dailyHotwordsUpdater }.getOrNull()
                if (updater == null) {
                    showToast("热词更新器尚未就绪")
                } else {
                    isDailyHotwordsBusy = true
                    renderCurrentRoute(preserveScroll = true)
                    activityScope.launch {
                        val res = kotlinx.coroutines.withContext(Dispatchers.IO) {
                            updater.refreshNow(applicationContext)
                        }
                        isDailyHotwordsBusy = false
                        dictController.refresh()
                        when (res) {
                            is com.typeneo.dict.DailyHotwordsSyncResult.Updated -> {
                                val srcText = if (res.sourcesSucceeded.isNotEmpty()) res.sourcesSucceeded.joinToString("/") else "热搜源"
                                showToast("已更新 ${res.wordCount} 个热词（$srcText）")
                            }
                            is com.typeneo.dict.DailyHotwordsSyncResult.Skipped -> showToast(res.reason)
                            is com.typeneo.dict.DailyHotwordsSyncResult.Failed -> showToast(res.reason)
                        }
                        renderCurrentRoute(preserveScroll = true)
                    }
                }
            }
        }
        val hwToggle = ZeroClipComponents.createSwitch(this, hwEnabled, theme = theme) { desired ->
            extraStore.setDailyHotwordsEnabled(desired)
            if (desired) {
                rustRepo?.setDailyHotwordsShardEnabled(true)
                dictController.refresh()
                renderCurrentRoute(preserveScroll = true)
                triggerHotwordsRefresh()
            } else {
                rustRepo?.setDailyHotwordsShardEnabled(false)
                dictController.refresh()
                showToast("已停用每日热词热梗词库")
                renderCurrentRoute(preserveScroll = true)
            }
        }.apply {
            this.isEnabled = !isDailyHotwordsBusy
        }
        hotwordsCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "每日自动更新热词热梗（每 24 小时）",
                subtitle = hwStatusLine,
                trailing = hwToggle,
            ),
        )
        hotwordsCard.addView(ZeroClipComponents.createDivider(this, theme))
        hotwordsCard.addView(
            ZeroClipComponents.createButtonRow(
                this,
                listOf(
                    ZeroClipComponents.createButton(
                        this,
                        theme,
                        if (isDailyHotwordsBusy) "更新中…" else "立即更新",
                        ButtonStyle.SECONDARY,
                    ) {
                        if (!isDailyHotwordsBusy) triggerHotwordsRefresh()
                    }.apply {
                        this.isEnabled = !isDailyHotwordsBusy
                    },
                ),
            ),
        )
        container.addView(hotwordsCard)

        // 3. 本机生态词库分片（通讯录 / 本机应用）
        val ecoShards = st.shards.filter { it.kind == DictShardKind.CONTACTS || it.kind == DictShardKind.APPS }
        if (ecoShards.isNotEmpty()) {
            container.addView(ZeroClipComponents.createSectionTitle(this, theme, "本机生态词库分片"))
            val ecoCard = ZeroClipComponents.createCard(this, theme)
            ecoShards.forEachIndexed { idx, shard ->
                if (idx > 0) ecoCard.addView(ZeroClipComponents.createDivider(this, theme))
                val triggerImport = {
                    if (shard.kind == DictShardKind.CONTACTS) {
                        promptContactsPrivacyAndSync()
                    } else {
                        syncLocalEcoInBackground(includeContacts = false, includeApps = true)
                    }
                }
                val trailing: View = LinearLayout(this).apply {
                    orientation = LinearLayout.HORIZONTAL
                    gravity = Gravity.CENTER_VERTICAL
                    addView(
                        ZeroClipComponents.createButton(
                            this@SettingsActivity,
                            theme,
                            if (shard.installed) "重扫" else "导入",
                            if (shard.installed) ButtonStyle.SECONDARY else ButtonStyle.PRIMARY,
                        ) { triggerImport() },
                    )
                    if (shard.installed) {
                        addView(View(this@SettingsActivity).apply {
                            layoutParams = LinearLayout.LayoutParams(ZeroClipComponents.dp(this@SettingsActivity, 6), 1)
                        })
                        addView(
                            ZeroClipComponents.createButton(this@SettingsActivity, theme, "卸载", ButtonStyle.DANGER) {
                                AlertDialog.Builder(this@SettingsActivity)
                                    .setTitle("卸载本机生态分片")
                                    .setMessage("确认卸载「${shard.name}」？卸载后不会影响通讯录或已安装应用，随时可重新导入。")
                                    .setNegativeButton("取消", null)
                                    .setPositiveButton("确认卸载") { _, _ ->
                                        dictController.uninstallLocalShard(shard.kind)
                                        renderCurrentRoute(preserveScroll = true)
                                    }
                                    .show()
                            },
                        )
                    }
                }
                ecoCard.addView(
                    ZeroClipComponents.createRow(
                        this,
                        theme,
                        title = shard.name,
                        subtitle = "${shard.sizeLabel} · ${shard.wordCount} 词 · ${shard.flowBadge}",
                        trailing = trailing,
                    ),
                )
            }
            container.addView(ecoCard)
        }

        // 4. 分片管理
        val otherShards = st.shards.filter {
            it.kind != DictShardKind.CONTACTS &&
                it.kind != DictShardKind.APPS &&
                !com.typeneo.dict.BuiltinDictCatalog.isBuiltinShard(it.id) &&
                !com.typeneo.dict.DailyHotwordsUpdater.isDailyHotwordsShard(it.id)
        }
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "分片管理"))
        val shardCard = ZeroClipComponents.createCard(this, theme)
        otherShards.forEachIndexed { idx, shard ->
            if (idx > 0) shardCard.addView(ZeroClipComponents.createDivider(this, theme))
            val trailing: View = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                if (shard.kind == DictShardKind.IMPORTED_EXT) {
                    addView(
                        ZeroClipComponents.createButton(this@SettingsActivity, theme, "移除", ButtonStyle.DANGER) {
                            AlertDialog.Builder(this@SettingsActivity)
                                .setTitle("移除外部词库分片")
                                .setMessage("确认移除已导入的「${shard.name}」（${shard.wordCount} 词）？")
                                .setNegativeButton("取消", null)
                                .setPositiveButton("确认移除") { _, _ ->
                                    dictController.removeImportedShard(shard.id)
                                    renderCurrentRoute(preserveScroll = true)
                                }
                                .show()
                        },
                    )
                    addView(ZeroClipComponents.createSwitch(this@SettingsActivity, shard.enabled, theme = theme) {
                        dictController.toggleShardEnabled(shard.id, it)
                        renderCurrentRoute()
                    })
                } else {
                    addView(ZeroClipComponents.createBadge(this@SettingsActivity, theme, shard.flowBadge, BadgeTone.BLUE))
                }
            }
            val expSuffix = if (shard.experimental) " · 实验性" else ""
            shardCard.addView(
                ZeroClipComponents.createRow(
                    this,
                    theme,
                    title = shard.name,
                    subtitle = "${shard.sizeLabel} · ${shard.wordCount} 词 · ${shard.flowBadge}$expSuffix",
                    trailing = trailing,
                ),
            )
        }
        container.addView(shardCard)

        // 5. 个人自进化控制
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "个人自进化控制"))
        val learnCard = ZeroClipComponents.createCard(this, theme)
        learnCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "记录本地输入习惯",
                subtitle = "仅控制新词与搭配写入；密码框与无痕模式会自动暂停",
                trailing = ZeroClipComponents.createSwitch(this, st.learningWriteOn, theme = theme) {
                    dictController.setLearningWriteOn(it)
                    renderCurrentRoute()
                },
            ),
        )
        learnCard.addView(ZeroClipComponents.createDivider(this, theme))
        learnCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "启用个性化重排",
                subtitle = "仅控制个人词频读取与排序；关闭不影响已保存词库",
                trailing = ZeroClipComponents.createSwitch(this, st.personalRankingOn, theme = theme) {
                    dictController.setPersonalRankingOn(it)
                    renderCurrentRoute()
                },
            ),
        )
        learnCard.addView(ZeroClipComponents.createDivider(this, theme))
        learnCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "热词反哺离线语音",
                subtitle = "仅在使用离线语音识别时用于提升专有名词准确率",
                trailing = ZeroClipComponents.createSwitch(this, st.hotwordToOfflineAsrOn, theme = theme) {
                    dictController.setHotwordToOfflineAsrOn(it)
                },
            ),
        )
        learnCard.addView(ZeroClipComponents.createDivider(this, theme))
        learnCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "热词反哺云端语音（默认关闭）",
                subtitle = "通讯录姓名仅限本地使用，即使开启也不会发往云端",
                trailing = ZeroClipComponents.createSwitch(this, st.hotwordToCloudAsrOn, theme = theme) {
                    dictController.setHotwordToCloudAsrOn(it)
                },
            ),
        )
        container.addView(learnCard)

        // Paginated Unigrams / Bigrams / Staging CRUD
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "个人词条与搭配"))
        val crudCard = ZeroClipComponents.createCard(this, theme)
        crudCard.addView(
            ZeroClipComponents.createVerticalBlock(this).apply {
                addView(
                    ZeroClipComponents.createSegmentedControl(
                        this@SettingsActivity,
                        theme,
                        listOf(
                            DictEntryTab.UNIGRAMS.name to "个人词 (${st.unigramCount})",
                            DictEntryTab.BIGRAMS.name to "二元搭配 (${st.bigramCount})",
                            DictEntryTab.STAGING.name to "观察池 (${st.stagingCount})",
                        ),
                        st.activeTab.name,
                    ) { key ->
                        dictController.selectTab(DictEntryTab.valueOf(key))
                        renderCurrentRoute()
                    },
                )

                when (st.activeTab) {
                    DictEntryTab.UNIGRAMS -> renderUnigramsTab(theme, this, st)
                    DictEntryTab.BIGRAMS -> renderBigramsTab(theme, this, st)
                    DictEntryTab.STAGING -> renderStagingTab(theme, this, st)
                }

                val clearBtn = ZeroClipComponents.createButton(this@SettingsActivity, theme, "清空观察池", ButtonStyle.SECONDARY) {
                    AlertDialog.Builder(this@SettingsActivity)
                        .setTitle("清空观察池")
                        .setMessage("确认清空尚未转正的候选新词观察池？不影响已保存的个人词与二元搭配。")
                        .setNegativeButton("取消", null)
                        .setPositiveButton("确认清空") { _, _ ->
                            dictController.clearStaging()
                            renderCurrentRoute(preserveScroll = true)
                        }
                        .show()
                }
                val resetBtn = ZeroClipComponents.createButton(this@SettingsActivity, theme, "重置学习数据", ButtonStyle.DANGER) {
                    AlertDialog.Builder(this@SettingsActivity)
                        .setTitle("重置个人学习数据")
                        .setMessage("将清空个人词频、二元搭配与观察池数据，此操作不可撤销。")
                        .setNegativeButton("取消", null)
                        .setPositiveButton("确认重置") { _, _ ->
                            dictController.resetAllLearning()
                            renderCurrentRoute()
                        }
                        .show()
                }
                addView(ZeroClipComponents.createButtonRow(this@SettingsActivity, listOf(clearBtn, resetBtn)))
            },
        )
        container.addView(crudCard)

        // 6. .tnbak 加密备份与恢复
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, ".tnbak 加密备份与恢复"))
        val bakCard = ZeroClipComponents.createCard(this, theme)
        bakCard.addView(
            ZeroClipComponents.createVerticalBlock(this).apply {
                addView(
                    ZeroClipComponents.createBodyText(
                        this@SettingsActivity,
                        theme,
                        "备份文件使用 Argon2id + AES-256-GCM 加密，自动合并所有已导入的个人词库分片（ext_*）与自学习词/双字/短语（不含内置词包、通讯录、应用名、每日热词与 API Key），换机只需导出/导入一次。恢复默认不导入跨设备触控校准。",
                    ),
                )
                st.lastBackupSummary?.let { summary ->
                    addView(ZeroClipComponents.createInfoBox(this@SettingsActivity, theme, summary, BadgeTone.OK))
                }
                val expBtn = ZeroClipComponents.createButton(this@SettingsActivity, theme, "导出 .tnbak", ButtonStyle.PRIMARY) {
                    exportBackupLauncher.launch("typeneo_backup.tnbak")
                }
                val resBtn = ZeroClipComponents.createButton(this@SettingsActivity, theme, "恢复 .tnbak", ButtonStyle.SECONDARY) {
                    dictController.openRestoreDialog()
                    pickBackupLauncher.launch(arrayOf("*/*"))
                }
                addView(ZeroClipComponents.createButtonRow(this@SettingsActivity, listOf(expBtn, resBtn)))
                val expTxtBtn = ZeroClipComponents.createButton(this@SettingsActivity, theme, "导出合并词表 (.txt)", ButtonStyle.SECONDARY) {
                    exportMergedDictTxtLauncher.launch("typeneo_personal_dict_merged.txt")
                }
                addView(expTxtBtn)
            },
        )
        container.addView(bakCard)

        // 7. 自定义英文专词（14键直出）
        renderCustomEnWhitelistCard(theme, container)

        // 8. WebDAV 端到端加密同步
        renderWebDavSyncCard(theme, container)

        st.statusMessage?.let { msg ->
            container.addView(ZeroClipComponents.createInfoBox(this, theme, msg, BadgeTone.BLUE))
        }
    }

    private fun renderCustomEnWhitelistCard(theme: ZeroClipTheme, container: LinearLayout) {
        val store = TypeNeoAppGraph.get(this).customEnWhitelistStore
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "自定义英文专词（14键直出）"))
        val card = ZeroClipComponents.createCard(this, theme)
        card.addView(
            ZeroClipComponents.createVerticalBlock(this).apply {
                addView(
                    ZeroClipComponents.createBodyText(
                        this@SettingsActivity,
                        theme,
                        "在 14 键双拼模式下输入对应按键序列时，专词固定出现在第 2 候选位（绝不抢占中文默认第 1 位）。",
                    ),
                )
                val input = ZeroClipComponents.createInput(this@SettingsActivity, theme, hint = "输入英文词（如 DeepSeek、API）")
                addView(input)
                val addBtn = ZeroClipComponents.createButton(this@SettingsActivity, theme, "添加专词", ButtonStyle.PRIMARY) {
                    val ok = store.addWord(input.text?.toString().orEmpty())
                    Toast.makeText(
                        this@SettingsActivity,
                        if (ok) "已添加专词" else "添加失败（需 2-32 位纯英文字母且不重复）",
                        Toast.LENGTH_SHORT,
                    ).show()
                    renderCurrentRoute(preserveScroll = true)
                }
                val packBtn = ZeroClipComponents.createButton(this@SettingsActivity, theme, "导入常用包", ButtonStyle.SECONDARY) {
                    val count = store.importStarterPack()
                    Toast.makeText(
                        this@SettingsActivity,
                        if (count > 0) "已导入 $count 个常用英文专词" else "常用包词条已全部存在",
                        Toast.LENGTH_SHORT,
                    ).show()
                    renderCurrentRoute(preserveScroll = true)
                }
                addView(ZeroClipComponents.createButtonRow(this@SettingsActivity, listOf(addBtn, packBtn)))
            },
        )
        val wordList = store.words.value
        if (wordList.isNotEmpty()) {
            for (word in wordList) {
                card.addView(ZeroClipComponents.createDivider(this, theme))
                val keySeq = com.typeneo.dict.CustomEnWhitelistStore.encodeTo14KeySequence(word).orEmpty()
                card.addView(
                    ZeroClipComponents.createRow(
                        this,
                        theme,
                        title = word,
                        subtitle = "14键序列：$keySeq",
                        trailing = ZeroClipComponents.createBadge(this, theme, "删除", BadgeTone.DANGER),
                        onClick = {
                            store.removeWord(word)
                            renderCurrentRoute(preserveScroll = true)
                        },
                    ),
                )
            }
        }
        container.addView(card)
    }

    private fun renderWebDavSyncCard(theme: ZeroClipTheme, container: LinearLayout) {
        val syncMgr = TypeNeoAppGraph.get(this).webDavSyncManager
        val creds = syncMgr.loadCredentials()
        val status = syncMgr.loadStatus()
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "WebDAV 端到端加密同步"))
        val card = ZeroClipComponents.createCard(this, theme)
        card.addView(
            ZeroClipComponents.createVerticalBlock(this).apply {
                addView(
                    ZeroClipComponents.createBodyText(
                        this@SettingsActivity,
                        theme,
                        "所有凭据保存在 Android Keystore 加密库中。上传前本地完成 Argon2id/PBKDF2 + AES-256-GCM 加密，0 字节明文离开设备（不含 API Key）。",
                    ),
                )
                val tsLabel = if (status.lastSyncTsMs > 0L) {
                    val fmt = java.text.SimpleDateFormat("yyyy-MM-dd HH:mm", java.util.Locale.getDefault())
                    "${status.lastMessage} · ${fmt.format(java.util.Date(status.lastSyncTsMs))}"
                } else {
                    status.lastMessage
                }
                addView(ZeroClipComponents.createInfoBox(this@SettingsActivity, theme, tsLabel, BadgeTone.BLUE))

                val urlInput = ZeroClipComponents.createInput(this@SettingsActivity, theme, hint = "WebDAV 地址（https://...）").apply {
                    setText(creds.serverUrl)
                }
                val userInput = ZeroClipComponents.createInput(this@SettingsActivity, theme, hint = "用户名").apply {
                    setText(creds.username)
                }
                val passInput = ZeroClipComponents.createInput(this@SettingsActivity, theme, hint = "应用密码").apply {
                    inputType = android.text.InputType.TYPE_CLASS_TEXT or android.text.InputType.TYPE_TEXT_VARIATION_PASSWORD
                    setText(creds.password)
                }
                val e2eInput = ZeroClipComponents.createInput(this@SettingsActivity, theme, hint = "端到端加密口令（至少 4 位）").apply {
                    inputType = android.text.InputType.TYPE_CLASS_TEXT or android.text.InputType.TYPE_TEXT_VARIATION_PASSWORD
                    setText(creds.syncPassphrase)
                }
                addView(urlInput)
                addView(ZeroClipComponents.createSpacer(this@SettingsActivity, 6))
                addView(userInput)
                addView(ZeroClipComponents.createSpacer(this@SettingsActivity, 6))
                addView(passInput)
                addView(ZeroClipComponents.createSpacer(this@SettingsActivity, 6))
                addView(e2eInput)

                var allowHttp = creds.allowInsecureHttp
                addView(
                    ZeroClipComponents.createRow(
                        this@SettingsActivity,
                        theme,
                        title = "允许局域网 HTTP（仅自建 NAS 使用）",
                        subtitle = "默认强制 HTTPS 传输",
                        trailing = ZeroClipComponents.createSwitch(this@SettingsActivity, allowHttp, theme = theme) {
                            allowHttp = it
                        },
                    ),
                )

                fun collectAndSave(): com.typeneo.sync.WebDavCredentials {
                    val next = com.typeneo.sync.WebDavCredentials(
                        serverUrl = urlInput.text?.toString().orEmpty(),
                        username = userInput.text?.toString().orEmpty(),
                        password = passInput.text?.toString().orEmpty(),
                        syncPassphrase = e2eInput.text?.toString().orEmpty(),
                        allowInsecureHttp = allowHttp,
                    )
                    syncMgr.saveCredentials(next)
                    return next
                }

                val testBtn = ZeroClipComponents.createButton(this@SettingsActivity, theme, "测试连接", ButtonStyle.SECONDARY) {
                    val next = collectAndSave()
                    Toast.makeText(this@SettingsActivity, "正在测试 WebDAV 连接…", Toast.LENGTH_SHORT).show()
                    activityScope.launch {
                        val res = syncMgr.testConnection(next)
                        val msg = when (res) {
                            is com.typeneo.sync.WebDavSyncManager.SyncOpResult.Ok -> res.message
                            is com.typeneo.sync.WebDavSyncManager.SyncOpResult.Err -> res.message
                        }
                        Toast.makeText(this@SettingsActivity, msg, Toast.LENGTH_LONG).show()
                    }
                }
                val upBtn = ZeroClipComponents.createButton(this@SettingsActivity, theme, "加密上传", ButtonStyle.PRIMARY) {
                    val next = collectAndSave()
                    Toast.makeText(this@SettingsActivity, "正在本地加密并上传…", Toast.LENGTH_SHORT).show()
                    activityScope.launch {
                        val res = syncMgr.uploadNow(next)
                        val msg = when (res) {
                            is com.typeneo.sync.WebDavSyncManager.SyncOpResult.Ok -> res.message
                            is com.typeneo.sync.WebDavSyncManager.SyncOpResult.Err -> res.message
                        }
                        Toast.makeText(this@SettingsActivity, msg, Toast.LENGTH_LONG).show()
                        renderCurrentRoute(preserveScroll = true)
                    }
                }
                val downBtn = ZeroClipComponents.createButton(this@SettingsActivity, theme, "拉取合并", ButtonStyle.SECONDARY) {
                    val next = collectAndSave()
                    Toast.makeText(this@SettingsActivity, "正在拉取并解密合并…", Toast.LENGTH_SHORT).show()
                    activityScope.launch {
                        val res = syncMgr.downloadAndMergeNow(next)
                        val msg = when (res) {
                            is com.typeneo.sync.WebDavSyncManager.SyncOpResult.Ok -> res.message
                            is com.typeneo.sync.WebDavSyncManager.SyncOpResult.Err -> res.message
                        }
                        Toast.makeText(this@SettingsActivity, msg, Toast.LENGTH_LONG).show()
                        renderCurrentRoute(preserveScroll = true)
                    }
                }
                addView(ZeroClipComponents.createButtonRow(this@SettingsActivity, listOf(testBtn, upBtn, downBtn)))
            },
        )
        container.addView(card)
    }

    private fun renderUnigramsTab(theme: ZeroClipTheme, parent: LinearLayout, st: DictManagerUiState) {
        parent.addView(ZeroClipComponents.createSpacer(this, 8))
        val wordInput = ZeroClipComponents.createInput(this, theme, hint = "新增个人词条（纯汉字自动生成小鹤码）")
        val addBtn = ZeroClipComponents.createButton(this, theme, "添加词条", ButtonStyle.PRIMARY) {
            dictController.addUnigram(wordInput.text.toString())
            renderCurrentRoute()
        }
        parent.addView(wordInput)
        parent.addView(ZeroClipComponents.createButtonRow(this, listOf(addBtn)))
        parent.addView(ZeroClipComponents.createSpacer(this, 8))

        val page = st.unigramPage
        if (page.items.isEmpty()) {
            parent.addView(ZeroClipComponents.createBodyText(this, theme, "当前页暂无正式个人词条。"))
        } else {
            val wrap = ZeroClipComponents.createChipGroup(this)
            page.items.forEach { rec ->
                wrap.addView(
                    ZeroClipComponents.createTagPill(this, theme, "${rec.word} · ${rec.freq}", BadgeTone.BLUE) {
                        dictController.deleteUnigram(rec.word)
                        renderCurrentRoute()
                    },
                )
            }
            parent.addView(wrap)
        }
        addPaginationControls(theme, parent, page.pageIndex, page.totalPages, page.hasPrev, page.hasNext)
    }

    private fun renderBigramsTab(theme: ZeroClipTheme, parent: LinearLayout, st: DictManagerUiState) {
        parent.addView(ZeroClipComponents.createSpacer(this, 8))
        parent.addView(
            ZeroClipComponents.createBodyText(
                this,
                theme,
                "二元搭配由输入法打字自动学习沉淀；点击下方词条可删除。",
            ),
        )
        parent.addView(ZeroClipComponents.createSpacer(this, 8))

        val page = st.bigramPage
        if (page.items.isEmpty()) {
            parent.addView(ZeroClipComponents.createBodyText(this, theme, "当前页暂无二元搭配。"))
        } else {
            val wrap = ZeroClipComponents.createChipGroup(this)
            page.items.forEach { rec ->
                wrap.addView(
                    ZeroClipComponents.createTagPill(this, theme, "${rec.prevWord} → ${rec.word} ×${rec.freq}", BadgeTone.OK) {
                        dictController.deleteBigram(rec.prevWord, rec.word)
                        renderCurrentRoute()
                    },
                )
            }
            parent.addView(wrap)
        }
        addPaginationControls(theme, parent, page.pageIndex, page.totalPages, page.hasPrev, page.hasNext)
    }

    private fun renderStagingTab(theme: ZeroClipTheme, parent: LinearLayout, st: DictManagerUiState) {
        parent.addView(ZeroClipComponents.createSpacer(this, 8))
        val page = st.stagingPage
        if (page.items.isEmpty()) {
            parent.addView(ZeroClipComponents.createBodyText(this, theme, "观察池为空。"))
        } else {
            val wrap = ZeroClipComponents.createChipGroup(this)
            page.items.forEach { rec ->
                wrap.addView(
                    ZeroClipComponents.createTagPill(this, theme, "${rec.word} (${rec.confirmCount})", BadgeTone.WARN) {
                        dictController.deleteStaging(rec.word)
                        renderCurrentRoute()
                    },
                )
            }
            parent.addView(wrap)
        }
        addPaginationControls(theme, parent, page.pageIndex, page.totalPages, page.hasPrev, page.hasNext)
    }

    private fun addPaginationControls(
        theme: ZeroClipTheme,
        parent: LinearLayout,
        pageIndex: Int,
        totalPages: Int,
        hasPrev: Boolean,
        hasNext: Boolean,
    ) {
        val prevBtn = ZeroClipComponents.createButton(this, theme, "上一页", ButtonStyle.SECONDARY, enabled = hasPrev) {
            dictController.prevPage()
            renderCurrentRoute()
        }
        val nextBtn = ZeroClipComponents.createButton(this, theme, "下一页", ButtonStyle.SECONDARY, enabled = hasNext) {
            dictController.nextPage()
            renderCurrentRoute()
        }
        parent.addView(ZeroClipComponents.createSpacer(this, 8))
        parent.addView(ZeroClipComponents.createBodyText(this, theme, "第 ${pageIndex + 1} / $totalPages 页"))
        parent.addView(ZeroClipComponents.createButtonRow(this, listOf(prevBtn, nextBtn)))
    }

    private fun promptContactsPrivacyAndSync() {
        AlertDialog.Builder(this)
            .setTitle("导入通讯录词条（仅本地）")
            .setMessage("通讯录姓名仅用于本机中文解码（LOCAL_ONLY），永久禁止导出给离线、云端或系统语音识别，也不上传任何服务器。可随时在此一键卸载清除。")
            .setNegativeButton("取消", null)
            .setPositiveButton("同意并导入") { _, _ ->
                if (checkSelfPermission(Manifest.permission.READ_CONTACTS) == PackageManager.PERMISSION_GRANTED) {
                    syncLocalEcoInBackground(includeContacts = true, includeApps = false)
                } else {
                    requestContactsLauncher.launch(Manifest.permission.READ_CONTACTS)
                }
            }
            .show()
    }

    private fun syncLocalEcoInBackground(includeContacts: Boolean, includeApps: Boolean) {
        val label = if (includeContacts) "通讯录" else "本机应用名称"
        showToast("正在本地扫描并导入$label…")
        activityScope.launch {
            val report = kotlinx.coroutines.withContext(Dispatchers.IO) {
                TypeNeoAppGraph.get(applicationContext).localEcoSyncCoordinator.sync(
                    includeContacts = includeContacts,
                    includeApps = includeApps,
                )
            }
            dictController.refresh()
            val count = if (includeContacts) report.contactsSynced else report.appsSynced
            showToast("已完成$label 本地导入（$count 条）")
            renderCurrentRoute()
        }
    }

    private fun handlePickedDictUri(uri: Uri) {
        val (name, _) = queryDocumentMeta(uri)
        val check = DictImportFilter.checkFileName(name)
        if (check is DictImportCheck.Unsupported) {
            showToast(check.reason)
            renderCurrentRoute()
            return
        }
        val safeName = name.replace(Regex("[^a-zA-Z0-9._\\-\\u4e00-\\u9fff]"), "_")
        showToast("正在导入词库：$name …")
        activityScope.launch {
            val result = kotlinx.coroutines.withContext(Dispatchers.IO) {
                val tempFile = File(cacheDir, "saf_import_${System.currentTimeMillis()}_$safeName")
                try {
                    contentResolver.openInputStream(uri)?.use { input ->
                        tempFile.outputStream().use { out -> input.copyTo(out) }
                    } ?: return@withContext DictImportExecutionResult.Failed(name, "无法读取所选文件")
                    dictController.importExternalDictFile(tempFile, name)
                } catch (t: Throwable) {
                    DictImportExecutionResult.Failed(name, "导入失败：${t.message ?: t::class.java.simpleName}")
                } finally {
                    runCatching { tempFile.delete() }
                }
            }
            when (result) {
                is DictImportExecutionResult.Success ->
                    showToast("已导入 ${result.fileName}（${result.wordCount} 词）")
                is DictImportExecutionResult.Failed ->
                    showToast(result.reason)
            }
            renderCurrentRoute()
        }
    }

    private fun maybeRunDailySilentUpdateCheck() {
        if (silentUpdateCheckTriggered) return
        if (!updateManager.shouldRunDailySilentCheck()) return
        silentUpdateCheckTriggered = true
        activityScope.launch {
            val result = updateManager.checkLatestRelease(
                currentVersion = BuildConfig.VERSION_NAME,
                force = false,
            )
            if (result is UpdateCheckResult.Success && !isFinishing && !isDestroyed) {
                latestUpdateReleaseInfo = result.info
                if (result.info.hasUpdate && currentRoute == SettingsViewRoute.OVERVIEW) {
                    renderCurrentRoute(preserveScroll = true)
                }
            }
        }
    }

    private fun triggerManualUpdateCheck() {
        showToast("正在检查更新…")
        activityScope.launch {
            val result = updateManager.checkLatestRelease(
                currentVersion = BuildConfig.VERSION_NAME,
                force = true,
            )
            if (isFinishing || isDestroyed) return@launch
            when (result) {
                is UpdateCheckResult.Success -> {
                    latestUpdateReleaseInfo = result.info
                    if (currentRoute == SettingsViewRoute.OVERVIEW || currentRoute == SettingsViewRoute.PRIVACY_AND_DIAG) {
                        renderCurrentRoute(preserveScroll = true)
                    }
                    showUpdateReleaseDialog(result.info)
                }
                is UpdateCheckResult.Failed -> {
                    val theme = currentTheme()
                    val box = LinearLayout(this@SettingsActivity).apply {
                        orientation = LinearLayout.VERTICAL
                        setPadding(
                            ZeroClipComponents.dp(this@SettingsActivity, 18),
                            ZeroClipComponents.dp(this@SettingsActivity, 10),
                            ZeroClipComponents.dp(this@SettingsActivity, 18),
                            0,
                        )
                        addView(ZeroClipComponents.createBodyText(this@SettingsActivity, theme, result.message, color = theme.text))
                    }
                    activeUpdateDialog?.dismiss()
                    activeUpdateDialog = AlertDialog.Builder(this@SettingsActivity)
                        .setTitle("检查更新失败")
                        .setView(box)
                        .setNegativeButton("关闭", null)
                        .setNeutralButton("镜像加速设置") { _, _ -> showUpdateMirrorDialog() }
                        .setPositiveButton("前往 Releases 页面") { _, _ ->
                            runCatching {
                                startActivity(
                                    Intent(Intent.ACTION_VIEW, Uri.parse(AppUpdateManager.RELEASES_PAGE_URL)),
                                )
                            }.onFailure { showToast("无法打开浏览器") }
                        }
                        .show()
                }
            }
        }
    }

    private fun showUpdateReleaseDialog(info: UpdateReleaseInfo) {
        val theme = currentTheme()
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(
                ZeroClipComponents.dp(this@SettingsActivity, 18),
                ZeroClipComponents.dp(this@SettingsActivity, 10),
                ZeroClipComponents.dp(this@SettingsActivity, 18),
                0,
            )
        }
        val currentVer = "v${BuildConfig.VERSION_NAME}"
        val remoteVer = "v${AppUpdateManager.stripVersionPrefix(info.tagName)}"
        val summaryText = if (info.hasUpdate) {
            "当前版本：$currentVer → 最新版本：$remoteVer"
        } else {
            "当前已是最新版本（$currentVer）"
        }
        box.addView(
            ZeroClipComponents.createBadge(
                this,
                theme,
                if (info.hasUpdate) "发现新版本 $remoteVer" else "已是最新",
                if (info.hasUpdate) BadgeTone.OK else BadgeTone.BLUE,
            ),
        )
        box.addView(ZeroClipComponents.createSpacer(this, 8))
        box.addView(ZeroClipComponents.createBodyText(this, theme, summaryText, color = theme.text))
        info.apkAsset?.let { asset ->
            val sizeMb = asset.sizeBytes / (1024.0 * 1024.0)
            val sizeText = if (sizeMb >= 0.1) String.format(Locale.ROOT, "%.1f MB", sizeMb) else "未知大小"
            val shaLabel = if (info.expectedSha256 != null || info.sha256SidecarAsset != null) " · 含 SHA-256 校验" else ""
            box.addView(ZeroClipComponents.createSpacer(this, 4))
            box.addView(ZeroClipComponents.createBodyText(this, theme, "安装包：${asset.name}（$sizeText$shaLabel）"))
        }

        val notes = info.body.trim().ifBlank { "暂无更新说明" }
        val notesScroll = ScrollView(this).apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ZeroClipComponents.dp(this@SettingsActivity, 160),
            ).apply { topMargin = ZeroClipComponents.dp(this@SettingsActivity, 8) }
            addView(ZeroClipComponents.createBodyText(this@SettingsActivity, theme, notes, color = theme.text))
        }
        box.addView(notesScroll)

        val mirrorRowText = updateManager.getMirrorPrefix().ifBlank { "官方直连" }
        val mirrorBtn = ZeroClipComponents.createButton(
            this,
            theme,
            "镜像加速设置（当前：$mirrorRowText）",
            ButtonStyle.SECONDARY,
        ) {
            activeUpdateDialog?.dismiss()
            showUpdateMirrorDialog { showUpdateReleaseDialog(info) }
        }
        box.addView(ZeroClipComponents.createSpacer(this, 8))
        box.addView(mirrorBtn)

        val progressBar = ZeroClipComponents.createProgressBar(this, 0, theme).apply {
            visibility = View.GONE
        }
        val progressLabel = ZeroClipComponents.createBodyText(this, theme, "").apply {
            visibility = View.GONE
        }
        box.addView(progressBar)
        box.addView(progressLabel)

        val builder = AlertDialog.Builder(this)
            .setTitle(if (info.hasUpdate) "发现新版本：${info.title}" else "版本与更新")
            .setView(box)
            .setNegativeButton("关闭", null)
            .setNeutralButton("浏览器下载") { _, _ ->
                runCatching {
                    startActivity(updateManager.buildBrowserDownloadIntent(info))
                }.onFailure { showToast("无法打开浏览器下载") }
            }

        if (info.hasUpdate && info.apkAsset != null) {
            builder.setPositiveButton("应用内下载安装", null)
        } else if (info.hasUpdate) {
            builder.setPositiveButton("忽略此版本") { _, _ ->
                updateManager.setIgnoredVersion(info.tagName)
                showToast("已忽略 $remoteVer")
                renderCurrentRoute(preserveScroll = true)
            }
        }

        val dialog = builder.create()
        activeUpdateDownloadJob?.cancel()
        activeUpdateDownloadJob = null
        activeUpdateDialog?.dismiss()
        activeUpdateDialog = dialog
        var localDownloadJob: Job? = null
        dialog.setOnDismissListener {
            localDownloadJob?.cancel()
            if (activeUpdateDownloadJob === localDownloadJob) {
                activeUpdateDownloadJob = null
            }
            if (activeUpdateDialog === dialog) {
                activeUpdateDialog = null
            }
        }
        dialog.show()

        if (info.hasUpdate && info.apkAsset != null) {
            val installBtn = dialog.getButton(AlertDialog.BUTTON_POSITIVE)
            installBtn?.setOnClickListener {
                installBtn.isEnabled = false
                installBtn.text = "下载中…"
                progressBar.visibility = View.VISIBLE
                progressLabel.visibility = View.VISIBLE
                progressBar.isIndeterminate = false
                progressBar.progress = 0
                progressLabel.text = "正在连接下载服务器…"

                localDownloadJob?.cancel()
                val job = activityScope.launch {
                    val dlRes = updateManager.downloadApk(
                        releaseInfo = info,
                        onProgress = { downloaded, total ->
                            runOnUiThread {
                                if (isFinishing || isDestroyed || !dialog.isShowing) return@runOnUiThread
                                if (total > 0L) {
                                    progressBar.isIndeterminate = false
                                    val pct = ((downloaded * 100L) / total).toInt().coerceIn(0, 100)
                                    progressBar.progress = pct
                                    val dlMb = downloaded / (1024.0 * 1024.0)
                                    progressLabel.text = String.format(Locale.ROOT, "下载中 %d%%（%.1f / %.1f MB）", pct, dlMb, total / (1024.0 * 1024.0))
                                } else {
                                    progressBar.isIndeterminate = true
                                    val dlMb = downloaded / (1024.0 * 1024.0)
                                    progressLabel.text = String.format(Locale.ROOT, "已下载 %.1f MB", dlMb)
                                }
                            }
                        },
                    )
                    if (isFinishing || isDestroyed || !dialog.isShowing) return@launch
                    progressBar.isIndeterminate = false
                    when (dlRes) {
                        is ApkDownloadResult.Success -> {
                            progressBar.progress = 100
                            val verifiedMsg = if (dlRes.sha256Verified) "（SHA-256 校验通过）" else ""
                            progressLabel.text = "下载完成$verifiedMsg"
                            installBtn.isEnabled = true
                            installBtn.text = "立即安装"
                            launchApkInstallFlow(dlRes.file)
                            installBtn.setOnClickListener { launchApkInstallFlow(dlRes.file) }
                        }
                        is ApkDownloadResult.Failed -> {
                            progressLabel.text = dlRes.message
                            installBtn.isEnabled = true
                            installBtn.text = "重试下载"
                            showToast(dlRes.message)
                        }
                    }
                }
                localDownloadJob = job
                activeUpdateDownloadJob = job
            }
        }
    }

    private fun launchApkInstallFlow(apkFile: File) {
        if (!updateManager.canRequestPackageInstalls()) {
            showToast("请先授予「安装未知应用」权限，返回后再次点击安装")
            runCatching {
                startActivity(updateManager.createUnknownSourcesSettingsIntent())
            }.onFailure {
                showToast("无法打开权限设置，请手动在系统设置中允许安装未知应用")
            }
            return
        }
        runCatching {
            startActivity(updateManager.buildInstallIntent(apkFile))
        }.onFailure {
            showToast("唤起安装器失败：${it.message ?: it::class.java.simpleName}")
        }
    }

    private fun showUpdateMirrorDialog(onSaved: (() -> Unit)? = null) {
        val theme = currentTheme()
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(
                ZeroClipComponents.dp(this@SettingsActivity, 18),
                ZeroClipComponents.dp(this@SettingsActivity, 10),
                ZeroClipComponents.dp(this@SettingsActivity, 18),
                0,
            )
        }
        val currentPrefix = updateManager.getMirrorPrefix()
        val input = ZeroClipComponents.createInput(
            this,
            theme,
            hint = "留空为官方直连，例如 https://gh-proxy.com/",
            initialValue = currentPrefix,
        )
        box.addView(ZeroClipComponents.createBodyText(this, theme, "可选 GitHub 下载加速镜像前缀（仅用于下载 APK 与校验文件）："))
        box.addView(ZeroClipComponents.createSpacer(this, 8))
        val chipGroup = ZeroClipComponents.createChipGroup(this)
        AppUpdateManager.MIRROR_PRESETS.forEach { (label, prefix) ->
            chipGroup.addView(
                ZeroClipComponents.createChip(this, theme, label, currentPrefix == prefix) {
                    input.setText(prefix)
                },
            )
        }
        box.addView(chipGroup)
        box.addView(ZeroClipComponents.createSpacer(this, 8))
        box.addView(input)

        val dialog = AlertDialog.Builder(this)
            .setTitle("更新加速镜像设置")
            .setView(box)
            .setNegativeButton("取消", null)
            .setPositiveButton("保存", null)
            .create()
        dialog.show()
        dialog.getButton(AlertDialog.BUTTON_POSITIVE)?.setOnClickListener {
            val rawPrefix = input.text?.toString().orEmpty().trim()
            if (!AppUpdateManager.isValidMirrorPrefix(rawPrefix)) {
                showToast("镜像地址无效，请输入 http:// 或 https:// 开头的域名（或留空直连）")
                return@setOnClickListener
            }
            updateManager.setMirrorPrefix(rawPrefix)
            val saved = updateManager.getMirrorPrefix()
            dialog.dismiss()
            showToast(if (saved.isBlank()) "已切换为官方直连" else "已保存镜像：$saved")
            if (currentRoute == SettingsViewRoute.PRIVACY_AND_DIAG || currentRoute == SettingsViewRoute.OVERVIEW) {
                renderCurrentRoute(preserveScroll = true)
            }
            onSaved?.invoke()
        }
    }

    private fun renderAiConfigPortabilityCard(theme: ZeroClipTheme, container: LinearLayout) {
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "跨设备配置迁移（密码加密导出 / 导入）"))
        val card = ZeroClipComponents.createCard(this, theme)
        card.addView(
            ZeroClipComponents.createVerticalBlock(this).apply {
                addView(
                    ZeroClipComponents.createBodyText(
                        this@SettingsActivity,
                        theme,
                        "使用独立密码与 AES-256-GCM 打包供应商、API Key、场景路由与模型覆盖为 .tnaicfg 文件；与零密钥 .tnbak 词库备份完全隔离。",
                        color = theme.subText,
                    ),
                )
            },
        )
        card.addView(ZeroClipComponents.createDivider(this, theme))
        card.addView(
            ZeroClipComponents.createVerticalBlock(this).apply {
                val exportBtn = ZeroClipComponents.createButton(
                    this@SettingsActivity,
                    theme,
                    "设置密码导出 .tnaicfg",
                    ButtonStyle.SECONDARY,
                ) {
                    promptExportAiConfigPassword()
                }
                val importBtn = ZeroClipComponents.createButton(
                    this@SettingsActivity,
                    theme,
                    "导入 .tnaicfg 配置",
                    ButtonStyle.SECONDARY,
                ) {
                    pickAiConfigLauncher.launch(arrayOf("*/*"))
                }
                addView(ZeroClipComponents.createButtonRow(this@SettingsActivity, listOf(exportBtn, importBtn)))
            },
        )
        container.addView(card)
    }

    private fun promptExportAiConfigPassword() {
        val gateway = SettingsDependencies.byokGateway as? ByokGateway
        if (gateway == null) {
            showToast("当前网关实例不支持加密导出")
            return
        }
        val theme = currentTheme()
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(
                ZeroClipComponents.dp(this@SettingsActivity, 18),
                ZeroClipComponents.dp(this@SettingsActivity, 10),
                ZeroClipComponents.dp(this@SettingsActivity, 18),
                0,
            )
        }
        val pwd1 = ZeroClipComponents.createInput(this, theme, hint = "设置导出密码（至少 6 位）", isPassword = true)
        val pwd2 = ZeroClipComponents.createInput(this, theme, hint = "再次输入确认密码", isPassword = true)
        box.addView(ZeroClipComponents.createBodyText(this, theme, "请妥善保管此密码；导入到其他手机时必须输入完全相同的密码。"))
        box.addView(ZeroClipComponents.createSpacer(this, 8))
        box.addView(pwd1)
        box.addView(ZeroClipComponents.createSpacer(this, 8))
        box.addView(pwd2)

        val dialog = AlertDialog.Builder(this)
            .setTitle("导出 .tnaicfg 加密配置")
            .setView(box)
            .setNegativeButton("取消", null)
            .setPositiveButton("下一步：选择保存位置", null)
            .create()
        dialog.show()
        dialog.getButton(AlertDialog.BUTTON_POSITIVE)?.setOnClickListener {
            val s1 = pwd1.text?.toString().orEmpty()
            val s2 = pwd2.text?.toString().orEmpty()
            when {
                s1.length < AiConfigCryptoPortability.MIN_PASSWORD_LENGTH -> {
                    showToast("密码长度至少需要 ${AiConfigCryptoPortability.MIN_PASSWORD_LENGTH} 位")
                }
                s1 != s2 -> {
                    showToast("两次输入的密码不一致")
                }
                else -> {
                    pendingAiConfigExportPassword?.let { java.util.Arrays.fill(it, '\u0000') }
                    pendingAiConfigExportPassword = s1.toCharArray()
                    pwd1.setText("")
                    pwd2.setText("")
                    dialog.dismiss()
                    val dateTag = SimpleDateFormat("yyyyMMdd", Locale.ROOT).format(Date())
                    exportAiConfigLauncher.launch("TypeNeo_AI_Config_$dateTag.tnaicfg")
                }
            }
        }
    }

    private fun executeAiConfigExport(uri: Uri, password: CharArray) {
        val gateway = SettingsDependencies.byokGateway as? ByokGateway
        if (gateway == null) {
            java.util.Arrays.fill(password, '\u0000')
            showToast("当前网关实例不支持加密导出")
            return
        }
        val exportJob = activityScope.launch {
            val dateTag = SimpleDateFormat("yyyyMMdd", Locale.ROOT).format(Date())
            val fileName = "TypeNeo_AI_Config_$dateTag.tnaicfg"
            val result = withContext(Dispatchers.IO) {
                try {
                    val bundle = AiConfigCryptoPortability.exportBundle(
                        byokGateway = gateway,
                        routingStore = SettingsDependencies.aiGatewayRoutingStore,
                        appVersion = BuildConfig.VERSION_NAME,
                    )
                    val encrypted = AiConfigCryptoPortability.encrypt(bundle, password).getOrThrow()
                    contentResolver.openOutputStream(uri)?.use { out ->
                        out.write(encrypted)
                        out.flush()
                    } ?: error("无法写入目标文件")
                    val tempShare = AiConfigCryptoPortability.writeTempExportFile(cacheDir, encrypted, fileName)
                    Result.success(Triple(tempShare, bundle.providers.size, bundle.providers.count { !it.apiKey.isNullOrBlank() }))
                } catch (t: Throwable) {
                    Result.failure(t)
                } finally {
                    java.util.Arrays.fill(password, '\u0000')
                }
            }
            if (isFinishing || isDestroyed) return@launch
            result.onSuccess { (shareFile, provCount, keyCount) ->
                AlertDialog.Builder(this@SettingsActivity)
                    .setTitle("加密导出成功")
                    .setMessage("已导出 $provCount 个渠道（含 $keyCount 个加密密钥）及场景路由配置。\n\n如需立刻迁移到另一部手机，可一键分享发送此加密文件。")
                    .setNegativeButton("完成", null)
                    .setPositiveButton("分享发送到其他手机") { _, _ ->
                        shareExportedAiConfigFile(shareFile)
                    }
                    .show()
            }.onFailure { err ->
                showToast("导出失败：${err.message ?: err::class.java.simpleName}")
            }
        }
        exportJob.invokeOnCompletion { java.util.Arrays.fill(password, '\u0000') }
    }

    private fun executeExportMergedDictTxt(uri: Uri) {
        val repo = SettingsDependencies.dictRepository as? com.typeneo.dict.RustPersonalDictRepository
        if (repo == null) {
            showToast("个人词库引擎尚未初始化")
            return
        }
        showToast("正在合并导出个人词表…")
        activityScope.launch {
            val result = withContext(Dispatchers.IO) {
                runCatching {
                    val tmp = File(cacheDir, "merged_personal_${System.currentTimeMillis()}.txt")
                    try {
                        val count = repo.exportMergedPersonalDictTsv(tmp).getOrThrow()
                        contentResolver.openOutputStream(uri)?.use { out ->
                            tmp.inputStream().use { input -> input.copyTo(out) }
                        } ?: error("无法写入目标文件")
                        count
                    } finally {
                        runCatching { tmp.delete() }
                    }
                }
            }
            result.onSuccess { count ->
                showToast("已导出合并词表（$count 条唯一词条）")
            }.onFailure { err ->
                showToast("导出合并词表失败：${err.message ?: err::class.java.simpleName}")
            }
        }
    }

    private fun executeExportSettingsPrefs(uri: Uri) {
        val graph = TypeNeoAppGraph.get(this)
        activityScope.launch {
            val res = withContext(Dispatchers.IO) {
                runCatching {
                    val bundle = SettingsPortability.exportBundle(
                        prefStore = SettingsDependencies.prefStore,
                        extraPrefsStore = SettingsDependencies.extraPrefsStore,
                        rewriteStyleStore = SettingsDependencies.rewriteStyleStore,
                        customEnWhitelistStore = graph.customEnWhitelistStore,
                        updateMirrorPrefix = updateManager.getMirrorPrefix(),
                        customBgFile = CustomSkinMediaStore.keyboardBackgroundFile(this@SettingsActivity),
                        customFloatIconFile = CustomSkinMediaStore.floatIconFile(this@SettingsActivity),
                        appVersion = BuildConfig.VERSION_NAME,
                    )
                    val bytes = SettingsPortability.encode(bundle).getOrThrow()
                    contentResolver.openOutputStream(uri)?.use { out ->
                        out.write(bytes)
                        out.flush()
                    } ?: error("无法写入目标文件")
                    val shareFile = SettingsPortability.writeTempExportFile(
                        cacheDir,
                        bytes,
                        SettingsPortability.DEFAULT_FILE_NAME,
                    )
                    Triple(bytes.size, shareFile, bundle)
                }
            }
            res.onSuccess { (sizeBytes, shareFile, bundle) ->
                val kb = (sizeBytes / 1024.0).coerceAtLeast(0.1)
                val extras = buildList {
                    if (bundle.customBgJpegB64 != null) add("含背景图")
                    if (bundle.customFloatIconPngB64 != null) add("含悬浮图标")
                    if (bundle.extraPrefs.perAppSceneOverrides.isNotEmpty()) add("分应用 ${bundle.extraPrefs.perAppSceneOverrides.size} 项")
                    if (bundle.rewriteStyles.isNotEmpty()) add("改写风格 ${bundle.rewriteStyles.size} 项")
                }.joinToString(" · ")
                val msg = "已导出设置（${"%.1f".format(Locale.ROOT, kb)} KB）" +
                    if (extras.isNotEmpty()) "\n$extras" else ""
                AlertDialog.Builder(this@SettingsActivity)
                    .setTitle("个性化设置已导出")
                    .setMessage(msg + "\n\n不含任何 API Key、个人词库或本机触控校准。")
                    .setNegativeButton("完成", null)
                    .setPositiveButton("直接分享") { _, _ ->
                        runCatching {
                            val shareUri = FileProvider.getUriForFile(
                                this@SettingsActivity,
                                "${packageName}.fileprovider",
                                shareFile,
                            )
                            val sendIntent = Intent(Intent.ACTION_SEND).apply {
                                type = "application/octet-stream"
                                putExtra(Intent.EXTRA_STREAM, shareUri)
                                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                            }
                            startActivity(Intent.createChooser(sendIntent, "发送 .tnprefs 个性化设置"))
                        }.onFailure { e -> showToast("分享失败：${e.message}") }
                    }
                    .show()
            }.onFailure { err ->
                showToast("导出设置失败：${err.message ?: err::class.java.simpleName}")
            }
        }
    }

    private fun executePreviewSettingsPrefs(uri: Uri) {
        val graph = TypeNeoAppGraph.get(this)
        activityScope.launch {
            val res = withContext(Dispatchers.IO) {
                runCatching {
                    val bytes = contentResolver.openInputStream(uri)?.use { input ->
                        readBoundedBytes(input, SettingsPortability.MAX_FILE_SIZE_BYTES)
                    } ?: error("无法读取所选文件")
                    SettingsPortability.decodeAndPreview(bytes).getOrThrow()
                }
            }
            res.onSuccess { decoded ->
                val p = decoded.preview
                val detail = buildString {
                    appendLine("来源版本：v${p.appVersion.ifBlank { "未知" }}")
                    appendLine("主题皮肤：${p.skinLabel}")
                    appendLine("自定义背景：${if (p.hasCustomBg) "包含" else "无"} · 悬浮图标：${if (p.hasCustomFloatIcon) "包含" else "无"}")
                    appendLine("工具栏：${p.toolbarCount} 项 · 分应用规则：${p.sceneOverrideCount} 项")
                    appendLine("改写风格：${p.rewriteStyleCount} 项 · 自定义英文词：${p.customEnWordCount} 个")
                    if (p.hasUpdateMirror) appendLine("更新镜像：包含")
                    append("\n导入将保留本机 API Key、个人词库及触控校准。")
                }
                AlertDialog.Builder(this@SettingsActivity)
                    .setTitle("确认导入个性化设置")
                    .setMessage(detail)
                    .setNegativeButton("取消", null)
                    .setPositiveButton("一键应用") { _, _ ->
                        activityScope.launch {
                            val summary = withContext(Dispatchers.IO) {
                                SettingsPortability.applyImport(
                                    bundle = decoded.bundle,
                                    prefStore = SettingsDependencies.prefStore,
                                    extraPrefsStore = SettingsDependencies.extraPrefsStore,
                                    rewriteStyleStore = SettingsDependencies.rewriteStyleStore,
                                    customEnWhitelistStore = graph.customEnWhitelistStore,
                                    updateMirrorSetter = { mirror -> updateManager.setMirrorPrefix(mirror) },
                                    customBgFile = CustomSkinMediaStore.keyboardBackgroundFile(this@SettingsActivity),
                                    customFloatIconFile = CustomSkinMediaStore.floatIconFile(this@SettingsActivity),
                                )
                            }
                            graph.syncMeetingFloatCapsule(suppressForSensitiveInput = false)
                            showToast("已应用：${summary.skinApplied}" +
                                (if (summary.customBgRestored) " · 已恢复背景图" else "") +
                                (if (summary.customFloatIconRestored) " · 已恢复悬浮图标" else ""))
                            renderCurrentRoute(preserveScroll = true)
                        }
                    }
                    .show()
            }.onFailure { err ->
                showToast("读取设置失败：${err.message ?: err::class.java.simpleName}")
            }
        }
    }

    private fun shareExportedAiConfigFile(file: File) {
        runCatching {
            val shareUri = FileProvider.getUriForFile(
                this,
                "${packageName}.fileprovider",
                file,
            )
            val sendIntent = Intent(Intent.ACTION_SEND).apply {
                type = "application/octet-stream"
                putExtra(Intent.EXTRA_STREAM, shareUri)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            startActivity(Intent.createChooser(sendIntent, "发送 .tnaicfg 加密配置"))
        }.onFailure { err ->
            showToast("分享失败：${err.message ?: err::class.java.simpleName}")
        }
    }

    private fun promptImportAiConfigPassword(uri: Uri) {
        val gateway = SettingsDependencies.byokGateway as? ByokGateway
        if (gateway == null) {
            showToast("当前网关实例不支持加密导入")
            return
        }
        val theme = currentTheme()
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(
                ZeroClipComponents.dp(this@SettingsActivity, 18),
                ZeroClipComponents.dp(this@SettingsActivity, 10),
                ZeroClipComponents.dp(this@SettingsActivity, 18),
                0,
            )
        }
        val pwdInput = ZeroClipComponents.createInput(this, theme, hint = "输入 .tnaicfg 解密密码（至少 6 位）", isPassword = true)
        box.addView(pwdInput)

        val dialog = AlertDialog.Builder(this)
            .setTitle("导入 .tnaicfg 加密配置")
            .setView(box)
            .setNegativeButton("取消", null)
            .setPositiveButton("解密并预览", null)
            .create()
        dialog.show()
        dialog.getButton(AlertDialog.BUTTON_POSITIVE)?.setOnClickListener {
            val pwd = pwdInput.text?.toString().orEmpty()
            if (pwd.length < AiConfigCryptoPortability.MIN_PASSWORD_LENGTH) {
                showToast("密码长度至少需要 ${AiConfigCryptoPortability.MIN_PASSWORD_LENGTH} 位")
                return@setOnClickListener
            }
            val pwdChars = pwd.toCharArray()
            pwdInput.setText("")
            dialog.dismiss()
            val importJob = activityScope.launch {
                val decryptResult = withContext(Dispatchers.IO) {
                    try {
                        val bytes = contentResolver.openInputStream(uri)?.use { input ->
                            readBoundedBytes(input, AiConfigCryptoPortability.MAX_FILE_SIZE_BYTES)
                        } ?: error("无法读取所选文件")
                        AiConfigCryptoPortability.decryptAndPreview(bytes, pwdChars)
                    } catch (t: Throwable) {
                        Result.failure(t)
                    } finally {
                        java.util.Arrays.fill(pwdChars, '\u0000')
                    }
                }
                if (isFinishing || isDestroyed) return@launch
                decryptResult.onSuccess { decrypted ->
                    showAiConfigImportPreviewDialog(decrypted, gateway)
                }.onFailure { err ->
                    showToast("解密失败：${err.message ?: err::class.java.simpleName}")
                }
            }
            importJob.invokeOnCompletion { java.util.Arrays.fill(pwdChars, '\u0000') }
        }
    }

    private fun showAiConfigImportPreviewDialog(
        decrypted: DecryptedAiConfigBundle,
        gateway: ByokGateway,
    ) {
        val preview = decrypted.preview
        val dateStr = if (preview.exportedAtEpochMs > 0L) {
            SimpleDateFormat("yyyy-MM-dd HH:mm", Locale.ROOT).format(Date(preview.exportedAtEpochMs))
        } else {
            "未知时间"
        }
        val providerSummary = if (preview.providerNames.isEmpty()) {
            "无"
        } else {
            preview.providerNames.joinToString("、")
        }
        val message = buildString {
            append("导出版本：v").append(preview.appVersion.ifBlank { "未知" }).append('\n')
            append("导出时间：").append(dateStr).append("\n\n")
            append("渠道数量：").append(preview.providerCount)
            if (preview.customProviderCount > 0) {
                append("（含 ").append(preview.customProviderCount).append(" 个自定义渠道）")
            }
            append('\n')
            append("渠道列表：").append(providerSummary).append('\n')
            append("包含密钥：").append(preview.credentialCount).append(" 个（预览不显示明文 Key）\n")
            append("场景路由：").append(preview.sceneBindingCount).append(" 个绑定\n")
            append("模型覆盖：").append(preview.routingOverrideCount).append(" 项 · 兜底 ").append(preview.fallbackCount).append(" 项\n")
            append("Ask AI 思考深度：").append(preview.askAiEffort)
        }

        val dialog = AlertDialog.Builder(this)
            .setTitle("确认导入配置（非敏感预览）")
            .setMessage(message)
            .setNegativeButton("取消", null)
            .setNeutralButton("完整覆盖", null)
            .setPositiveButton("合并导入（推荐）", null)
            .create()

        fun executeApply(mode: AiConfigImportMode) {
            dialog.getButton(AlertDialog.BUTTON_POSITIVE)?.isEnabled = false
            dialog.getButton(AlertDialog.BUTTON_NEUTRAL)?.isEnabled = false
            dialog.getButton(AlertDialog.BUTTON_NEGATIVE)?.isEnabled = false
            activityScope.launch {
                val applyResult = withContext(Dispatchers.IO) {
                    runCatching {
                        AiConfigCryptoPortability.applyImport(
                            bundle = decrypted.bundle,
                            byokGateway = gateway,
                            routingStore = SettingsDependencies.aiGatewayRoutingStore,
                            mode = mode,
                        )
                    }
                }
                if (isFinishing || isDestroyed) return@launch
                dialog.dismiss()
                applyResult.onSuccess { summary ->
                    byokController.refresh()
                    overviewController.refresh()
                    val modeText = if (mode == AiConfigImportMode.MERGE) "合并导入" else "完整覆盖"
                    showToast(
                        "$modeText 完成：${summary.providersImported} 渠道 / ${summary.credentialsImported} 密钥 / ${summary.scenesBound} 路由",
                    )
                    renderCurrentRoute(preserveScroll = true)
                }.onFailure { err ->
                    showToast("导入失败：${err.message ?: err::class.java.simpleName}")
                }
            }
        }

        dialog.show()
        dialog.getButton(AlertDialog.BUTTON_NEUTRAL)?.setOnClickListener {
            executeApply(AiConfigImportMode.OVERWRITE)
        }
        dialog.getButton(AlertDialog.BUTTON_POSITIVE)?.setOnClickListener {
            executeApply(AiConfigImportMode.MERGE)
        }
    }

    private fun readBoundedBytes(input: java.io.InputStream, maxBytes: Int): ByteArray {
        val out = java.io.ByteArrayOutputStream()
        val buf = ByteArray(16 * 1024)
        var total = 0
        while (true) {
            val read = input.read(buf)
            if (read == -1) break
            total += read
            if (total > maxBytes) {
                error("文件过大（超过 ${maxBytes / (1024 * 1024)}MB），请确认选择的是 .tnaicfg 文件")
            }
            out.write(buf, 0, read)
        }
        return out.toByteArray()
    }

    private fun promptExportPassphrase(uri: Uri) {
        val theme = currentTheme()
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(ZeroClipComponents.dp(this@SettingsActivity, 18), ZeroClipComponents.dp(this@SettingsActivity, 10), ZeroClipComponents.dp(this@SettingsActivity, 18), 0)
        }
        val pwdInput = ZeroClipComponents.createInput(this, theme, hint = "设置 .tnbak 加密口令", isPassword = true)
        box.addView(pwdInput)

        AlertDialog.Builder(this)
            .setTitle("导出 .tnbak 加密备份")
            .setView(box)
            .setNegativeButton("取消", null)
            .setPositiveButton("导出") { _, _ ->
                val pwd = pwdInput.text.toString()
                activityScope.launch {
                    val tempFile = File(cacheDir, "export_${System.currentTimeMillis()}.tnbak")
                    val res = dictController.exportBackup(pwd, tempFile.absolutePath)
                    if (res is BackupResult.Success && tempFile.isFile) {
                        runCatching {
                            contentResolver.openOutputStream(uri)?.use { out ->
                                tempFile.inputStream().use { input -> input.copyTo(out) }
                            }
                        }
                    }
                    runCatching { tempFile.delete() }
                    renderCurrentRoute()
                }
            }
            .show()
    }

    private fun promptRestoreDialog(uri: Uri) {
        val theme = currentTheme()
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(ZeroClipComponents.dp(this@SettingsActivity, 18), ZeroClipComponents.dp(this@SettingsActivity, 10), ZeroClipComponents.dp(this@SettingsActivity, 18), 0)
        }
        val pwdInput = ZeroClipComponents.createInput(this, theme, hint = "输入 .tnbak 解密口令", isPassword = true)
        var selectedMode = BackupRestoreMode.MERGE
        val calibCheckbox = CheckBox(this).apply {
            text = "同时导入跨设备触控校准参数（默认关）"
            isChecked = false // Explicit default: FALSE
            setTextColor(theme.text)
        }
        val modeGroup = ZeroClipComponents.createChipGroup(this)
        fun rebuildModeChips() {
            modeGroup.removeAllViews()
            modeGroup.addView(
                ZeroClipComponents.createChip(this, theme, "合并 (MERGE)", selectedMode == BackupRestoreMode.MERGE) {
                    selectedMode = BackupRestoreMode.MERGE
                    dictController.setRestoreMode(BackupRestoreMode.MERGE)
                    rebuildModeChips()
                },
            )
            modeGroup.addView(
                ZeroClipComponents.createChip(this, theme, "覆盖 (OVERWRITE)", selectedMode == BackupRestoreMode.OVERWRITE) {
                    selectedMode = BackupRestoreMode.OVERWRITE
                    dictController.setRestoreMode(BackupRestoreMode.OVERWRITE)
                    rebuildModeChips()
                },
            )
        }
        rebuildModeChips()

        box.addView(pwdInput)
        box.addView(ZeroClipComponents.createSpacer(this, 8))
        box.addView(ZeroClipComponents.createLabel(this, theme, "恢复模式"))
        box.addView(modeGroup)
        box.addView(ZeroClipComponents.createSpacer(this, 8))
        box.addView(calibCheckbox)

        AlertDialog.Builder(this)
            .setTitle("恢复 .tnbak 备份")
            .setView(box)
            .setNegativeButton("取消", null)
            .setPositiveButton("校验并恢复") { _, _ ->
                val pwd = pwdInput.text.toString()
                val importTouch = calibCheckbox.isChecked
                dictController.setImportTouchCalib(importTouch)
                activityScope.launch {
                    val tempFile = File(cacheDir, "restore_${System.currentTimeMillis()}.tnbak")
                    runCatching {
                        contentResolver.openInputStream(uri)?.use { input ->
                            tempFile.outputStream().use { out -> input.copyTo(out) }
                        }
                    }
                    dictController.restoreBackup(
                        srcPath = tempFile.absolutePath,
                        passphrase = pwd,
                        mode = selectedMode,
                        importTouchCalib = importTouch,
                    )
                    runCatching { tempFile.delete() }
                    renderCurrentRoute()
                }
            }
            .show()
    }

    private fun queryDocumentMeta(uri: Uri): Pair<String, Long> {
        var displayName = uri.lastPathSegment ?: "imported_dict"
        var size = 0L
        runCatching {
            contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE), null, null, null)?.use { c ->
                if (c.moveToFirst()) {
                    val nameIdx = c.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                    val sizeIdx = c.getColumnIndex(OpenableColumns.SIZE)
                    if (nameIdx >= 0 && !c.isNull(nameIdx)) displayName = c.getString(nameIdx)
                    if (sizeIdx >= 0 && !c.isNull(sizeIdx)) size = c.getLong(sizeIdx)
                }
            }
        }
        return displayName to size
    }

    private fun readLiveMemorySummary(): MemoryMonitorSummary {
        val memInfo = Debug.MemoryInfo()
        Debug.getMemoryInfo(memInfo)
        val pssMb = memInfo.totalPss / 1024.0
        val nativeMb = Debug.getNativeHeapAllocatedSize() / (1024.0 * 1024.0)
        return MemoryMonitorSummary(
            pssMb = pssMb,
            nativeHeapMb = nativeMb,
            workerRunning = SettingsDependencies.prefStore.prefs.value.workerEnabled,
            workerIdleAutoReclaimSec = 180,
        )
    }

    private fun showToast(message: String) {
        Toast.makeText(this, message, Toast.LENGTH_SHORT).show()
    }

    private class SimpleTextWatcher(private val onChanged: (String) -> Unit) : TextWatcher {
        override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) = Unit
        override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) = Unit
        override fun afterTextChanged(s: Editable?) {
            onChanged(s?.toString().orEmpty())
        }
    }

    companion object {
        const val EXTRA_INITIAL_ROUTE = "typeneo_settings_initial_route"
        const val EXTRA_SCROLL_TO_SECTION = "typeneo_settings_scroll_to_section"
        private const val STATE_CURRENT_ROUTE = "state_current_route"
        private const val STATE_ROUTE_BACK_STACK = "state_route_back_stack"

        internal fun resolveParentRoute(route: SettingsViewRoute): SettingsViewRoute? = when (route) {
            SettingsViewRoute.KEYBOARD_SKINS,
            SettingsViewRoute.APP_SCENES,
            -> SettingsViewRoute.KEYBOARD_UX
            SettingsViewRoute.PROVIDER_EDITOR -> SettingsViewRoute.BYOK_GATEWAY
            SettingsViewRoute.KEYBOARD_UX,
            SettingsViewRoute.VOICE_AND_MEETING,
            SettingsViewRoute.BYOK_GATEWAY,
            SettingsViewRoute.DICT_MANAGER,
            SettingsViewRoute.PRIVACY_AND_DIAG,
            -> SettingsViewRoute.OVERVIEW
            SettingsViewRoute.OVERVIEW -> null
        }

        fun createIntent(context: android.content.Context, initialRoute: SettingsViewRoute = SettingsViewRoute.OVERVIEW): Intent =
            Intent(context, SettingsActivity::class.java).putExtra(EXTRA_INITIAL_ROUTE, initialRoute.name)
    }
}
