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
import android.text.Editable
import android.text.InputType
import android.text.TextWatcher
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.CheckBox
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import com.typeneo.ai.ByokGateway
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
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import java.io.File
import java.util.Locale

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
    var modelPackRegistry: ModelPackRegistry? = null

    @Volatile
    var modelDownloader: ModelDownloader? = null

    fun install(
        prefStore: PrefStorePort,
        byokGateway: ByokGatewayPort,
        dictRepository: PersonalDictRepository,
        backupCoordinator: BackupCoordinatorPort,
        workerReclaimAction: () -> Unit = {},
        modelPackRegistry: ModelPackRegistry? = null,
        modelDownloader: ModelDownloader? = null,
    ) {
        this.prefStore = prefStore
        this.byokGateway = byokGateway
        this.dictRepository = dictRepository
        this.backupCoordinator = backupCoordinator
        this.workerReclaimAction = workerReclaimAction
        this.modelPackRegistry = modelPackRegistry
        this.modelDownloader = modelDownloader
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
    private var showDiagnosticsExpanded: Boolean = false
    private var activeScrollView: ScrollView? = null
    private var activeReauthDialog: AlertDialog? = null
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
        )
        byokController = ByokGatewayController(
            prefStore = SettingsDependencies.prefStore,
            byokGateway = SettingsDependencies.byokGateway,
        )
        editorController = ProviderEditorController(
            byokGateway = SettingsDependencies.byokGateway,
            onProbeRecorded = { id, report -> byokController.recordProbeResult(id, report) },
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
        val raw = intent.getStringExtra(EXTRA_INITIAL_ROUTE) ?: return
        val nextRoute = runCatching { SettingsViewRoute.valueOf(raw) }.getOrNull() ?: return
        activeReauthDialog?.dismiss()
        activeReauthDialog = null
        currentRoute = nextRoute
        renderCurrentRoute(preserveScroll = false)
    }

    override fun onDestroy() {
        activeReauthDialog?.dismiss()
        activeReauthDialog = null
        activityScope.cancel()
        super.onDestroy()
    }

    private fun currentTheme(): ZeroClipTheme =
        ZeroClipTheme.of(SettingsDependencies.prefStore.prefs.value.darkMode)

    private fun navigateTo(route: SettingsViewRoute) {
        currentRoute = route
        renderCurrentRoute()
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
        val shouldRestoreScroll = preserveScroll && lastRenderedRoute == currentRoute
        val prevScrollY = if (shouldRestoreScroll) (activeScrollView?.scrollY ?: 0) else 0

        val theme = currentTheme()
        rootContainer = ZeroClipComponents.createPageRoot(this, theme)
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
        if (shouldRestoreScroll && prevScrollY > 0) {
            scroll.post { scroll.scrollTo(0, prevScrollY) }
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
        uiCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "按键轻击音效",
                subtitle = "点击键面时播放轻柔按键提示音",
                trailing = ZeroClipComponents.createSwitch(this, prefs.soundOn, theme = theme) {
                    overviewController.setSoundOn(it)
                },
            ),
        )
        uiCard.addView(ZeroClipComponents.createDivider(this, theme))
        uiCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "触感振动反馈",
                subtitle = "点击键面时提供短促震动反馈",
                trailing = ZeroClipComponents.createSwitch(this, prefs.vibrateOn, theme = theme) {
                    overviewController.setVibrateOn(it)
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
        coreCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "端侧异步神经精排",
                subtitle = "在不阻塞首轮候选的情况下后台优化排序",
                trailing = ZeroClipComponents.createSwitch(this, prefs.neuralRerankOn, theme = theme) {
                    overviewController.setNeuralRerankOn(it)
                    renderCurrentRoute()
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
        st.offlinePacks.forEach { pack ->
            workerCard.addView(ZeroClipComponents.createDivider(this, theme))
            workerCard.addView(
                ZeroClipComponents.createRow(
                    this,
                    theme,
                    title = pack.name,
                    subtitle = "${pack.sizeLabel} · ${if (pack.downloaded) "已就绪" else "未下载"} · 仅手动点击后下载",
                    trailing = ZeroClipComponents.createButton(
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
                                    kotlinx.coroutines.withContext(Dispatchers.IO) {
                                        overviewController.downloadOfflinePack(pack.id, userInitiated = true)
                                    }
                                    renderCurrentRoute()
                                }
                            }
                        }
                    },
                ),
            )
            if (pack.downloading) {
                workerCard.addView(
                    LinearLayout(this).apply {
                        orientation = LinearLayout.VERTICAL
                        setPadding(
                            ZeroClipComponents.dp(this@SettingsActivity, ZeroClipDefaults.ROW_HORIZONTAL_PADDING_DP),
                            0,
                            ZeroClipComponents.dp(this@SettingsActivity, ZeroClipDefaults.ROW_HORIZONTAL_PADDING_DP),
                            ZeroClipComponents.dp(this@SettingsActivity, 10),
                        )
                        addView(ZeroClipComponents.createProgressBar(this@SettingsActivity, pack.progressPercent))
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
                    showToast("离线进程已释放")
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
            diagCard.addView(
                ZeroClipComponents.createStatGrid(
                    this,
                    theme,
                    listOf(
                        StatItem(ref.corpusGoal, "语料目标", BadgeTone.BLUE),
                        StatItem("无门槛", "模型体积策略", BadgeTone.OK),
                        StatItem(if (prefs.neuralRerankOn) "异步精排" else "首轮独立", "排序模式", BadgeTone.WARN),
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

        st.statusMessage?.let { msg ->
            container.addView(ZeroClipComponents.createInfoBox(this, theme, msg, BadgeTone.BLUE))
        }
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
                    if (route.scene == AiScene.ONLINE_ASR) {
                        val chips = ZeroClipComponents.createChipGroup(this@SettingsActivity)
                        chips.addView(
                            ZeroClipComponents.createChip(
                                this@SettingsActivity,
                                theme,
                                "仅离线",
                                route.selectedBinding == RouteBinding.OfflineOnly,
                            ) {
                                byokController.bindScene(AiScene.ONLINE_ASR, RouteBinding.OfflineOnly)
                                renderCurrentRoute()
                            },
                        )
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
                        st.providers.forEach { p ->
                            chips.addView(
                                ZeroClipComponents.createChip(
                                    this@SettingsActivity,
                                    theme,
                                    p.config.name,
                                    route.selectedBinding == RouteBinding.Provider(p.config.id),
                                ) {
                                    byokController.bindScene(AiScene.ONLINE_ASR, RouteBinding.Provider(p.config.id))
                                    renderCurrentRoute()
                                },
                            )
                        }
                        addView(chips)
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
        container.addView(routeCard)

        val probeBtn = ZeroClipComponents.createButton(
            this,
            theme,
            text = if (st.isBatchProbing) "探测中…" else "分项探测已配置供应商",
            style = ButtonStyle.SECONDARY,
            enabled = !st.isBatchProbing,
        ) {
            activityScope.launch {
                byokController.probeAllConfigured()
                renderCurrentRoute()
            }
        }
        val addBtn = ZeroClipComponents.createButton(this, theme, "+ 添加自定义供应商", ButtonStyle.PRIMARY) {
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
            val modelLine = if (asrPart.isNotEmpty()) "$chatPart · $asrPart" else chatPart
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
                addView(ZeroClipComponents.createFormLabelRow(this@SettingsActivity, theme, "对话模型 ID"))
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
                                renderCurrentRoute()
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
                    else -> "例如：FunAudioLLM/SenseVoiceSmall / qwen3-asr-flash（留空表示不提供 ASR）"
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
                    navigateTo(SettingsViewRoute.BYOK_GATEWAY)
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
                        navigateTo(SettingsViewRoute.BYOK_GATEWAY)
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
        val otherShards = st.shards.filter { it.kind != DictShardKind.CONTACTS && it.kind != DictShardKind.APPS }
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

        fun createIntent(context: android.content.Context, initialRoute: SettingsViewRoute = SettingsViewRoute.OVERVIEW): Intent =
            Intent(context, SettingsActivity::class.java).putExtra(EXTRA_INITIAL_ROUTE, initialRoute.name)
    }
}
