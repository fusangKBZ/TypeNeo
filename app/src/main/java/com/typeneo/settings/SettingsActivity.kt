package com.typeneo.settings

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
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
import android.text.TextWatcher
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.CheckBox
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.Toast
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import com.typeneo.ai.ByokGateway
import com.typeneo.ai.gateway.AiGatewayCatalog
import com.typeneo.ai.gateway.AiGatewayRoutingStore
import com.typeneo.ai.gateway.ModelCapability
import com.typeneo.ai.gateway.ModelOption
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
import com.typeneo.ime.panels.AndroidKeyFeedbackDriver
import com.typeneo.ime.panels.KeyFeedbackKind
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull
import java.io.File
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

    private var currentRoute: SettingsViewRoute = SettingsViewRoute.OVERVIEW
    private var lastRenderedRoute: SettingsViewRoute? = null
    private val routeScrollY = mutableMapOf<SettingsViewRoute, Int>()
    private val busyBuiltinPackIds = mutableSetOf<String>()
    private var isDailyHotwordsBusy: Boolean = false
    private var showDiagnosticsExpanded: Boolean = false
    private data class PackProgressViews(
        val progressBar: android.widget.ProgressBar,
        val statusText: android.widget.TextView,
        val actionButton: android.widget.Button?,
    )

    private val downloadingPackViews = mutableMapOf<String, PackProgressViews>()
    private var activeScrollView: ScrollView? = null
    private var rewriteStylesSectionView: View? = null
    private var pendingScrollToSection: String? = null
    private var activeReauthDialog: AlertDialog? = null
    private var previewFeedbackDriver: AndroidKeyFeedbackDriver? = null
    private lateinit var rootContainer: LinearLayout
    private lateinit var headerViews: ZeroClipComponents.HeaderViews
    private lateinit var scrollContent: LinearLayout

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

    private val requestContactsLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { granted ->
        if (granted) {
            syncLocalEcoInBackground(includeContacts = true, includeApps = false)
        } else {
            showToast("未授予通讯录权限，通讯录词条未导入")
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        TypeNeoAppGraph.ensureSettingsInstalled(applicationContext)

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
                    "speaker" -> OfflineModelCatalog.speakerEmbeddingSpec(
                        SettingsDependencies.extraPrefsStore.offlineAsrMirrorBaseUrl.value,
                    )
                    "slm" -> null
                    else -> null
                }
            },
            onSpeakerPackRemoved = SettingsDependencies.speakerPackRemovedAction,
        )
        activityScope.launch {
            overviewController.state.collect { st ->
                if (currentRoute != SettingsViewRoute.OVERVIEW) return@collect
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
                        if (currentRoute == SettingsViewRoute.OVERVIEW && !isFinishing && !isDestroyed) {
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

        intent?.getStringExtra(EXTRA_INITIAL_ROUTE)?.let { raw ->
            currentRoute = runCatching { SettingsViewRoute.valueOf(raw) }
                .getOrDefault(SettingsViewRoute.OVERVIEW)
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

        renderCurrentRoute()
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
        if (nextRoute != null) {
            currentRoute = nextRoute
        }
        renderCurrentRoute(preserveScroll = false)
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
        previewFeedbackDriver?.release()
        previewFeedbackDriver = null
        activeReauthDialog?.dismiss()
        activeReauthDialog = null
        activityScope.cancel()
        super.onDestroy()
    }

    private fun currentTheme(): ZeroClipTheme =
        ZeroClipTheme.of(SettingsDependencies.prefStore.prefs.value.darkMode)

    private fun navigateTo(route: SettingsViewRoute) {
        activeScrollView?.let { routeScrollY[currentRoute] = it.scrollY }
        currentRoute = route
        renderCurrentRoute(preserveScroll = true)
    }

    private fun navigateBack() {
        when (currentRoute) {
            SettingsViewRoute.PROVIDER_EDITOR -> {
                byokController.refresh()
                navigateTo(SettingsViewRoute.BYOK_GATEWAY)
            }
            SettingsViewRoute.BYOK_GATEWAY, SettingsViewRoute.DICT_MANAGER -> {
                overviewController.refresh()
                navigateTo(SettingsViewRoute.OVERVIEW)
            }
            SettingsViewRoute.OVERVIEW -> finish()
        }
    }

    private fun renderCurrentRoute(preserveScroll: Boolean = true) {
        val prevRoute = lastRenderedRoute
        if (prevRoute != null) {
            activeScrollView?.let { routeScrollY[prevRoute] = it.scrollY }
        }
        val targetScrollY = if (preserveScroll) {
            routeScrollY[currentRoute] ?: 0
        } else {
            routeScrollY[currentRoute] = 0
            0
        }
        rewriteStylesSectionView = null
        downloadingPackViews.clear()

        val theme = currentTheme()
        rootContainer = ZeroClipComponents.createPageRoot(this, theme).apply {
            descendantFocusability = ViewGroup.FOCUS_BEFORE_DESCENDANTS
            isFocusable = true
            isFocusableInTouchMode = true
        }
        ViewCompat.setOnApplyWindowInsetsListener(rootContainer) { v, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            v.setPadding(bars.left, bars.top, bars.right, bars.bottom)
            insets
        }

        val (title, rightText, showBack) = when (currentRoute) {
            SettingsViewRoute.OVERVIEW -> {
                overviewController.refresh()
                Triple("设置", "TypeNeo", true)
            }
            SettingsViewRoute.BYOK_GATEWAY -> {
                byokController.refresh()
                val st = byokController.state.value
                val configured = st.providers.count { it.hasCredential }
                Triple("BYOK 与语音网关", "$configured/${st.providers.size} 已配置", true)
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
                Triple("词库管理与个人自进化", wordsWan, true)
            }
        }

        headerViews = ZeroClipComponents.createHeader(
            context = this,
            theme = theme,
            title = title,
            rightText = rightText,
            showBack = showBack,
            onBack = ::navigateBack,
        )
        rootContainer.addView(headerViews.container)
        rootContainer.addView(ZeroClipComponents.createDivider(this, theme))

        val (scroll, content) = ZeroClipComponents.createScrollBody(this, theme)
        activeScrollView = scroll
        scrollContent = content
        rootContainer.addView(scroll)

        when (currentRoute) {
            SettingsViewRoute.OVERVIEW -> renderOverviewView(theme, content)
            SettingsViewRoute.BYOK_GATEWAY -> renderByokGatewayView(theme, content)
            SettingsViewRoute.PROVIDER_EDITOR -> renderProviderEditorView(theme, content)
            SettingsViewRoute.DICT_MANAGER -> renderDictManagerView(theme, content)
        }

        lastRenderedRoute = currentRoute
        setContentView(rootContainer)
        rootContainer.requestFocus()

        val sectionTarget = pendingScrollToSection
        if (sectionTarget == "phrases") {
            pendingScrollToSection = null
            rootContainer.post { showQuickPhraseAddDialog() }
        } else if (sectionTarget == "rewrite_styles" && currentRoute == SettingsViewRoute.OVERVIEW && rewriteStylesSectionView != null) {
            pendingScrollToSection = null
            val anchorView = rewriteStylesSectionView!!
            scroll.viewTreeObserver.addOnGlobalLayoutListener(
                object : android.view.ViewTreeObserver.OnGlobalLayoutListener {
                    override fun onGlobalLayout() {
                        scroll.viewTreeObserver.removeOnGlobalLayoutListener(this)
                        val y = anchorView.top.coerceAtLeast(0)
                        scroll.scrollTo(0, y)
                        routeScrollY[currentRoute] = y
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

    // ==================== View 1: Overview ====================

    private fun renderOverviewView(theme: ZeroClipTheme, container: LinearLayout) {
        val st = overviewController.state.value
        val prefs = st.prefs
        val ref = st.referenceConfig

        // 1. 核心服务（AI、语音与词库）— Top card immediately visible on opening Settings
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "核心服务（AI、语音与词库）"))
        val coreServiceCard = ZeroClipComponents.createCard(this, theme)
        coreServiceCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "BYOK 多模型与语音网关",
                subtitle = "推理：${st.thinkRouteLabel} ｜ 语音：${st.asrActualLabel}",
                trailing = ZeroClipComponents.createBadge(this, theme, "配置 ›", BadgeTone.BLUE),
                onClick = { navigateTo(SettingsViewRoute.BYOK_GATEWAY) },
            ),
        )
        coreServiceCard.addView(ZeroClipComponents.createDivider(this, theme))
        coreServiceCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "词库管理、外部导入与加密备份",
                subtitle = String.format(
                    Locale.ROOT,
                    "总计 %.2f 万词 · 支持搜狗 .scel / Rime / 通讯录 / .tnbak",
                    st.totalDictWords / 10000.0,
                ),
                trailing = ZeroClipComponents.createBadge(this, theme, "管理与导入 ›", BadgeTone.BLUE),
                onClick = { navigateTo(SettingsViewRoute.DICT_MANAGER) },
            ),
        )
        coreServiceCard.addView(ZeroClipComponents.createDivider(this, theme))
        coreServiceCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "可选邮箱脱敏",
                subtitle = "手机、身份证、银行卡与密钥始终强制脱敏；邮箱可按需开启",
                trailing = ZeroClipComponents.createSwitch(this, prefs.optionalEmailRedactionOn, theme = theme) {
                    overviewController.setOptionalEmailRedactionOn(it)
                    renderCurrentRoute()
                },
            ),
        )
        container.addView(coreServiceCard)

        // 2. 外观与手感
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "外观与手感"))
        val uiCard = ZeroClipComponents.createCard(this, theme)
        uiCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "夜间模式",
                subtitle = "主键盘、面板与设置页同步切换深色主题",
                trailing = ZeroClipComponents.createSwitch(this, prefs.darkMode, theme = theme) {
                    overviewController.setDarkMode(it)
                    renderCurrentRoute()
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
                        renderCurrentRoute()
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
                        renderCurrentRoute()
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
                        renderCurrentRoute()
                    },
                )
            },
        )
        uiCard.addView(ZeroClipComponents.createDivider(this, theme))
        val fontScaleOptions = listOf("0.88" to "小", "1.0" to "标准", "1.12" to "大", "1.24" to "特大")
        val selectedFontScaleKey = fontScaleOptions.minByOrNull { (k, _) ->
            kotlin.math.abs(k.toFloat() - prefs.keyFontScale)
        }?.first ?: "1.0"
        uiCard.addView(
            ZeroClipComponents.createVerticalBlock(this).apply {
                addView(ZeroClipComponents.createLabel(this@SettingsActivity, theme, "键面字号"))
                addView(
                    ZeroClipComponents.createSegmentedControl(
                        this@SettingsActivity,
                        theme,
                        fontScaleOptions,
                        selectedFontScaleKey,
                    ) { key ->
                        overviewController.setKeyFontScale(key.toFloat())
                        renderCurrentRoute()
                    },
                )
            },
        )
        uiCard.addView(ZeroClipComponents.createDivider(this, theme))
        val extraStore = SettingsDependencies.extraPrefsStore
        uiCard.addView(
            ZeroClipComponents.createVerticalBlock(this).apply {
                addView(ZeroClipComponents.createLabel(this@SettingsActivity, theme, "拼音栏显示方式（防抖动）"))
                addView(
                    ZeroClipComponents.createBodyText(
                        this@SettingsActivity,
                        theme,
                        "固定留白可彻底消除输入框跳动；内嵌进顶栏可节省 28dp 空间",
                    ),
                )
                addView(
                    ZeroClipComponents.createSegmentedControl(
                        this@SettingsActivity,
                        theme,
                        listOf(
                            PinyinBarStyle.FIXED_SLOT.name to "固定留白",
                            PinyinBarStyle.INLINE_TOPBAR.name to "内嵌进顶栏",
                        ),
                        extraStore.pinyinBarStyle.value.name,
                    ) { key ->
                        extraStore.setPinyinBarStyle(PinyinBarStyle.valueOf(key))
                        showToast("已切换拼音栏显示方式")
                        renderCurrentRoute(preserveScroll = true)
                    },
                )
            },
        )
        uiCard.addView(ZeroClipComponents.createDivider(this, theme))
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
        var syncingSoundSwitch = false
        var soundSwitchView: androidx.appcompat.widget.SwitchCompat? = null
        soundSwitchView = ZeroClipComponents.createSwitch(this, prefs.soundOn, theme = theme) { checked ->
            if (syncingSoundSwitch) return@createSwitch
            if (checked && extraStore.soundVolume.value <= 0.005f) {
                extraStore.setSoundVolume(ExtraImePrefsStore.DEFAULT_SOUND_VOLUME)
            }
            overviewController.setSoundOn(checked)
            renderCurrentRoute(preserveScroll = true)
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
        uiCard.addView(ZeroClipComponents.createDivider(this, theme))
        uiCard.addView(
            ZeroClipComponents.createSliderRow(
                context = this,
                theme = theme,
                title = "按键声音大小",
                initialPercent = if (prefs.soundOn) (extraStore.soundVolume.value * 100f).roundToInt().coerceIn(0, 100) else 0,
                onProgressChanged = { pct ->
                    extraStore.setSoundVolume(pct / 100f)
                    val curOn = overviewController.state.value.prefs.soundOn
                    if (pct == 0 && curOn) {
                        overviewController.setSoundOn(false)
                        syncingSoundSwitch = true
                        soundSwitchView?.isChecked = false
                        syncingSoundSwitch = false
                    } else if (pct > 0 && !curOn) {
                        overviewController.setSoundOn(true)
                        syncingSoundSwitch = true
                        soundSwitchView?.isChecked = true
                        syncingSoundSwitch = false
                    }
                },
                onStopTracking = { pct ->
                    if (pct > 0) {
                        ensurePreviewFeedbackDriver().playClickSound(KeyFeedbackKind.LETTER)
                    }
                },
            ),
        )
        uiCard.addView(ZeroClipComponents.createDivider(this, theme))
        var syncingVibrateSwitch = false
        var vibrateSwitchView: androidx.appcompat.widget.SwitchCompat? = null
        vibrateSwitchView = ZeroClipComponents.createSwitch(this, prefs.vibrateOn, theme = theme) { checked ->
            if (syncingVibrateSwitch) return@createSwitch
            if (checked && extraStore.hapticStrength.value <= 0.005f) {
                extraStore.setHapticStrength(ExtraImePrefsStore.DEFAULT_HAPTIC_STRENGTH)
            }
            overviewController.setVibrateOn(checked)
            renderCurrentRoute(preserveScroll = true)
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
        uiCard.addView(ZeroClipComponents.createDivider(this, theme))
        uiCard.addView(
            ZeroClipComponents.createSliderRow(
                context = this,
                theme = theme,
                title = "震动强度",
                initialPercent = if (prefs.vibrateOn) (extraStore.hapticStrength.value * 100f).roundToInt().coerceIn(0, 100) else 0,
                onProgressChanged = { pct ->
                    extraStore.setHapticStrength(pct / 100f)
                    val curOn = overviewController.state.value.prefs.vibrateOn
                    if (pct == 0 && curOn) {
                        overviewController.setVibrateOn(false)
                        syncingVibrateSwitch = true
                        vibrateSwitchView?.isChecked = false
                        syncingVibrateSwitch = false
                    } else if (pct > 0 && !curOn) {
                        overviewController.setVibrateOn(true)
                        syncingVibrateSwitch = true
                        vibrateSwitchView?.isChecked = true
                        syncingVibrateSwitch = false
                    }
                },
                onStopTracking = { pct ->
                    extraStore.setHapticStrength(pct / 100f)
                    if (pct > 0) {
                        ensurePreviewFeedbackDriver().performClickHaptic(KeyFeedbackKind.LETTER)
                    }
                },
            ),
        )
        uiCard.addView(ZeroClipComponents.createDivider(this, theme))
        uiCard.addView(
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
        uiCard.addView(ZeroClipComponents.createDivider(this, theme))
        uiCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "悬浮会议实录按钮",
                subtitle = "浅色极简悬浮图标，点击随时开启多人语音转写与导出 Markdown",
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
        container.addView(uiCard)

        // 3. 14 键双拼与英文核心
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "14 键双拼与英文核心"))
        val coreCard = ZeroClipComponents.createCard(this, theme)
        coreCard.addView(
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
                        renderCurrentRoute()
                    },
                )
            },
        )
        coreCard.addView(ZeroClipComponents.createDivider(this, theme))
        coreCard.addView(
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
                        renderCurrentRoute()
                    },
                )
            },
        )
        coreCard.addView(ZeroClipComponents.createDivider(this, theme))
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
                title = "分场景触控热区校准",
                subtitle = "按布局与握持姿势自动微调按键热区",
                trailing = ZeroClipComponents.createSwitch(this, prefs.touchCalibOn, theme = theme) {
                    overviewController.setTouchCalibOn(it)
                },
            ),
        )
        coreCard.addView(ZeroClipComponents.createDivider(this, theme))
        coreCard.addView(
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
        coreCard.addView(ZeroClipComponents.createDivider(this, theme))
        val rerankStatus = SettingsDependencies.neuralRerankStatusReader().trim()
        val rerankSubtitle = if (rerankStatus.isNotEmpty()) {
            "异步重排 Top-8 候选 · 当前：$rerankStatus"
        } else {
            "在不阻塞首轮候选的情况下后台优化排序"
        }
        coreCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "端侧异步神经精排",
                subtitle = rerankSubtitle,
                trailing = ZeroClipComponents.createSwitch(this, prefs.neuralRerankOn, theme = theme) {
                    overviewController.setNeuralRerankOn(it)
                    renderCurrentRoute(preserveScroll = true)
                },
            ),
        )
        coreCard.addView(ZeroClipComponents.createDivider(this, theme))
        val activeRerankProfile = extraStore.rerankModelProfile.value
        coreCard.addView(
            ZeroClipComponents.createVerticalBlock(this).apply {
                addView(ZeroClipComponents.createLabel(this@SettingsActivity, theme, "精排模型档位"))
                addView(
                    ZeroClipComponents.createBodyText(
                        this@SettingsActivity,
                        theme,
                        activeRerankProfile.subtitle,
                    ),
                )
                addView(
                    ZeroClipComponents.createSegmentedControl(
                        this@SettingsActivity,
                        theme,
                        listOf(
                            RerankModelProfile.FULL_6X384.id to "精准版 6×384",
                            RerankModelProfile.FAST_4X384.id to "轻量版 4×384",
                        ),
                        activeRerankProfile.id,
                    ) { key ->
                        val next = RerankModelProfile.fromStored(key)
                        extraStore.setRerankModelProfile(next)
                        showToast("已切换精排档位：${next.label}")
                        renderCurrentRoute(preserveScroll = true)
                    },
                )
            },
        )
        coreCard.addView(ZeroClipComponents.createDivider(this, theme))
        coreCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "智能联想候选",
                subtitle = "打完词后结合上下文与端侧神经模型自动推荐后续词（仅点击上屏，不抢空格）",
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

        // 4. 离线引擎与外置模型包
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "离线引擎与外置模型包"))
        val workerCard = ZeroClipComponents.createCard(this, theme)
        workerCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "独立离线进程",
                subtitle = "与打字主进程隔离，异常或释放内存不影响正常输入",
                trailing = ZeroClipComponents.createSwitch(this, prefs.workerEnabled, theme = theme) {
                    overviewController.setWorkerEnabled(it)
                    renderCurrentRoute()
                },
            ),
        )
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
                            text = "前往 AI 与语音网关调整 ›",
                            style = ButtonStyle.SECONDARY,
                        ) {
                            navigateTo(SettingsViewRoute.BYOK_GATEWAY)
                        },
                    )
                }
            },
        )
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
                    overviewController.removeOfflinePack(pack.id)
                    renderCurrentRoute()
                } else {
                    val started = overviewController.requestOfflinePackDownload(pack.id, userInitiated = true)
                    if (!started) {
                        overviewController.state.value.statusMessage?.let { showToast(it) }
                        renderCurrentRoute()
                    } else {
                        renderCurrentRoute()
                        activityScope.launch {
                            val dlResult = kotlinx.coroutines.withContext(Dispatchers.IO) {
                                overviewController.downloadOfflinePack(pack.id, userInitiated = true)
                            }
                            if (isFinishing || isDestroyed) return@launch
                            if (dlResult is com.typeneo.worker.DownloadResult.Failed) {
                                showToast("下载失败：${dlResult.reason}")
                            } else if (dlResult is com.typeneo.worker.DownloadResult.Success) {
                                showToast("离线包已就绪：${pack.name}")
                            }
                            if (dlResult !is com.typeneo.worker.DownloadResult.Cancelled || downloadingPackViews.containsKey(pack.id)) {
                                renderCurrentRoute()
                            }
                        }
                    }
                }
            }
            workerCard.addView(
                ZeroClipComponents.createRow(
                    this,
                    theme,
                    title = pack.name,
                    subtitle = "${pack.sizeLabel} · ${if (pack.downloaded) "已就绪" else "未下载"} · 仅手动点击后下载",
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
                            addView(
                                ZeroClipComponents.createBodyText(
                                    this@SettingsActivity,
                                    theme,
                                    "适用场景：${pack.roleSummary}",
                                    color = theme.text,
                                ),
                            )
                        }
                        if (pack.pros.isNotBlank()) {
                            addView(
                                ZeroClipComponents.createBodyText(
                                    this@SettingsActivity,
                                    theme,
                                    pack.pros,
                                    color = theme.success,
                                ),
                            )
                        }
                        if (pack.cons.isNotBlank()) {
                            addView(
                                ZeroClipComponents.createBodyText(
                                    this@SettingsActivity,
                                    theme,
                                    pack.cons,
                                    color = theme.subText,
                                ),
                            )
                        }
                    },
                )
            }
            if (pack.downloading) {
                val progressBar = ZeroClipComponents.createProgressBar(this@SettingsActivity, pack.progressPercent)
                val statusText = ZeroClipComponents.createBodyText(
                    this@SettingsActivity,
                    theme,
                    "下载中 ${pack.progressPercent}%",
                    color = theme.text,
                )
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
                                addView(
                                    statusText,
                                    LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f),
                                )
                                addView(
                                    ZeroClipComponents.createButton(
                                        this@SettingsActivity,
                                        theme,
                                        text = "取消",
                                        style = ButtonStyle.SECONDARY,
                                    ) {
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
                        addView(
                            ZeroClipComponents.createBodyText(
                                this@SettingsActivity,
                                theme,
                                mirrorDesc,
                                color = theme.subText,
                            ),
                        )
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
        workerCard.addView(ZeroClipComponents.createDivider(this, theme))
        workerCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "释放离线进程内存",
                subtitle = "空闲 3 分钟后自动回收，也可手动立即释放",
                trailing = ZeroClipComponents.createButton(this, theme, "立即释放", ButtonStyle.SECONDARY) {
                    overviewController.reclaimWorkerNow()
                    showToast(overviewController.state.value.statusMessage ?: "离线进程已释放")
                    renderCurrentRoute()
                },
            ),
        )
        container.addView(workerCard)

        // 5. 高级与运行诊断（默认折叠）
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "高级与运行诊断"))
        val diagCard = ZeroClipComponents.createCard(this, theme)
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
                    renderCurrentRoute()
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
                        addView(
                            ZeroClipComponents.createBodyText(
                                this@SettingsActivity,
                                theme,
                                "神经精排状态：$rerankStatus",
                            ),
                        )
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
                    addView(ZeroClipComponents.createBodyText(this@SettingsActivity, theme, memLine))
                    addView(ZeroClipComponents.createSpacer(this@SettingsActivity, 4))
                    addView(
                        ZeroClipComponents.createBodyText(
                            this@SettingsActivity,
                            theme,
                            "所有离线模型包仅在用户主动点击后才会开始下载。",
                        ),
                    )
                },
            )
        }
        container.addView(diagCard)

        // 模糊音设置（默认开启 in ↔ ing）
        renderFuzzyPinyinCard(theme, container)

        // 帮写改写风格自定义（增删改、启停、恢复默认）
        renderRewriteStylesCard(theme, container)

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
        val card = ZeroClipComponents.createCard(this, theme)
        styles.forEachIndexed { idx, item ->
            if (idx > 0) card.addView(ZeroClipComponents.createDivider(this, theme))
            val tag = if (item.isBuiltin) "内置" else "自定义"
            val subtitle = "$tag · ${item.promptInstruction}"
            val trailing: View = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                addView(
                    ZeroClipComponents.createButton(this@SettingsActivity, theme, "编辑", ButtonStyle.SECONDARY) {
                        showRewriteStyleDialog(existing = item)
                    },
                )
                if (!item.isBuiltin) {
                    addView(View(this@SettingsActivity).apply {
                        layoutParams = LinearLayout.LayoutParams(ZeroClipComponents.dp(this@SettingsActivity, 4), 1)
                    })
                    addView(
                        ZeroClipComponents.createButton(this@SettingsActivity, theme, "删", ButtonStyle.DANGER) {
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
                        },
                    )
                }
                addView(
                    ZeroClipComponents.createSwitch(this@SettingsActivity, item.enabled, theme = theme) { desired ->
                        val ok = styleStore.setEnabled(item.id, desired)
                        if (!ok) {
                            showToast("至少需保留 1 个启用风格")
                        }
                        renderCurrentRoute(preserveScroll = true)
                    },
                )
            }
            card.addView(
                ZeroClipComponents.createRow(
                    this,
                    theme,
                    title = item.label,
                    subtitle = subtitle,
                    trailing = trailing,
                ),
            )
        }
        card.addView(ZeroClipComponents.createDivider(this, theme))
        card.addView(
            ZeroClipComponents.createButtonRow(
                this,
                listOf(
                    ZeroClipComponents.createButton(this, theme, "+ 新增自定义风格", ButtonStyle.PRIMARY) {
                        showRewriteStyleDialog(existing = null)
                    },
                    ZeroClipComponents.createButton(this, theme, "恢复默认", ButtonStyle.SECONDARY) {
                        AlertDialog.Builder(this)
                            .setTitle("恢复默认改写风格")
                            .setMessage("将恢复 6 个内置风格并清除自定义风格，确认继续？")
                            .setNegativeButton("取消", null)
                            .setPositiveButton("确认恢复") { _, _ ->
                                styleStore.resetDefaults()
                                showToast("已恢复默认风格")
                                renderCurrentRoute(preserveScroll = true)
                            }
                            .show()
                    },
                ),
            ),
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

        st.statusMessage?.let { msg ->
            container.addView(ZeroClipComponents.createInfoBox(this, theme, msg, BadgeTone.BLUE))
        }
    }

    // ==================== View 3: Provider Editor & Probe Card ====================

    private fun renderProviderEditorView(theme: ZeroClipTheme, container: LinearLayout) {
        val st = editorController.state.value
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
        card.addView(ZeroClipComponents.createDivider(this, theme))

        // Chat model ID
        card.addView(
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
        card.addView(ZeroClipComponents.createDivider(this, theme))

        // Optional ASR model ID
        card.addView(
            ZeroClipComponents.createVerticalBlock(this).apply {
                addView(ZeroClipComponents.createFormLabelRow(this@SettingsActivity, theme, "可选 ASR 语音识别模型 ID"))
                val asrHint = when (st.providerId) {
                    "siliconflow" -> "推荐 FunAudioLLM/SenseVoiceSmall 或 TeleAI/TeleSpeechASR"
                    "dashscope" -> "推荐 qwen3-asr-flash"
                    "doubao_asr" -> "默认 volc.bigasr.auc_turbo（Key 支持单 Key 或 AppID:AccessKey）"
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
                    "doubao_asr" -> listOf("volc.bigasr.auc_turbo")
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
                                renderCurrentRoute()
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
                            "提示：火山豆包极速 ASR 支持原生说话人分离，API Key 可直接填 X-Api-Key 或填写「AppID:AccessKey」。",
                            color = theme.subText,
                        ),
                    )
                }
            },
        )
        card.addView(ZeroClipComponents.createDivider(this, theme))

        // Base URL with mandatory re-auth note
        card.addView(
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
                            "⚠ 检测到 Base URL 已变更：测速与保存均已锁定，需弹窗确认重新授权。"
                        } else {
                            "安全策略：修改已绑定凭据的 Base URL 后，测速与保存均须重新授权确认。"
                        },
                        color = hintColor,
                    ),
                )
            },
        )
        card.addView(ZeroClipComponents.createDivider(this, theme))

        // Scene bindings
        card.addView(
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
        card.addView(ZeroClipComponents.createDivider(this, theme))

        // Itemized Probe Report Card
        card.addView(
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
        container.addView(card)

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
                    "📂 选择本地词库文件导入",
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
            "上次更新：$hwTimeLabel · 当前词数：$hwCount 词\n百度 / 头条 / B站热搜聚合，仅提取 2–6 字纯中文热词"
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
                                dictController.uninstallLocalShard(shard.kind)
                                renderCurrentRoute()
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
                            dictController.removeImportedShard(shard.id)
                            renderCurrentRoute()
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
                    dictController.clearStaging()
                    renderCurrentRoute()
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
                        "备份文件使用 Argon2id + AES-256-GCM 加密，不含任何 API Key。恢复支持合并或覆盖，默认不导入跨设备触控校准。",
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
            },
        )
        container.addView(bakCard)

        st.statusMessage?.let { msg ->
            container.addView(ZeroClipComponents.createInfoBox(this, theme, msg, BadgeTone.BLUE))
        }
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

        fun createIntent(context: android.content.Context, initialRoute: SettingsViewRoute = SettingsViewRoute.OVERVIEW): Intent =
            Intent(context, SettingsActivity::class.java).putExtra(EXTRA_INITIAL_ROUTE, initialRoute.name)
    }
}
