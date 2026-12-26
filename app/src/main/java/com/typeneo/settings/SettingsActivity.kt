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

    private fun renderCurrentRoute() {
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
                Triple("设置", "体验优先", false)
            }
            SettingsViewRoute.BYOK_GATEWAY -> {
                byokController.refresh()
                val st = byokController.state.value
                val configured = st.providers.count { it.hasCredential }
                Triple("BYOK 与在线 ASR 网关", "$configured/${st.providers.size} 已配置", true)
            }
            SettingsViewRoute.PROVIDER_EDITOR -> {
                val st = editorController.state.value
                val header = if (st.isNew) "添加自定义供应商" else "配置 ${st.name}"
                val tag = if (st.isBuiltinPreset) "预设候选" else "自定义"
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
        scrollContent = content
        rootContainer.addView(scroll)

        when (currentRoute) {
            SettingsViewRoute.OVERVIEW -> renderOverviewView(theme, content)
            SettingsViewRoute.BYOK_GATEWAY -> renderByokGatewayView(theme, content)
            SettingsViewRoute.PROVIDER_EDITOR -> renderProviderEditorView(theme, content)
            SettingsViewRoute.DICT_MANAGER -> renderDictManagerView(theme, content)
        }

        setContentView(rootContainer)
    }

    // ==================== View 1: Overview ====================

    private fun renderOverviewView(theme: ZeroClipTheme, container: LinearLayout) {
        val st = overviewController.state.value
        val prefs = st.prefs
        val ref = st.referenceConfig

        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "体验优先参考配置（无文件大小门槛 · 刷新率与精确分位口径）"))
        val refCard = ZeroClipComponents.createCard(this, theme)
        refCard.addView(
            ZeroClipComponents.createStatGrid(
                this,
                theme,
                listOf(
                    StatItem(ref.corpusGoal, "语料建设目标", BadgeTone.BLUE),
                    StatItem("无门槛", "TNGM1 体积策略", BadgeTone.OK),
                    StatItem(if (prefs.neuralRerankOn) "Last-Wins" else "首轮独立", "异步神经精排", BadgeTone.WARN),
                ),
            ),
        )
        refCard.addView(ZeroClipComponents.createDivider(this, theme))
        refCard.addView(
            ZeroClipComponents.createVerticalBlock(this).apply {
                addView(
                    ZeroClipComponents.createBodyText(
                        this@SettingsActivity,
                        theme,
                        "延迟考核口径：帧首帧/掉帧 P99 ≤ ${ref.frameP99TargetMs}ms · 首轮就绪 P95 ≤ ${ref.firstPassP95TargetMs}ms / P99 ≤ ${ref.firstPassP99TargetMs}ms · 精排 P95 ≤ ${ref.rerankP95TargetMs}ms / P99 ≤ ${ref.rerankP99TargetMs}ms",
                    ),
                )
                addView(ZeroClipComponents.createSpacer(this@SettingsActivity, 6))
                val mem = st.memorySummary
                val memLine = String.format(
                    Locale.ROOT,
                    "内存监控：PSS %.1f MB · Native Heap %.1f MB · :ai_worker %s（空闲 %ds 自动回收）",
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
                        "下载策略：严禁静默下载，所有外置模型与离线包仅在用户主动点击后下载。",
                    ),
                )
            },
        )
        container.addView(refCard)

        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "AI 服务、BYOK 与在线 ASR 路由"))
        val aiCard = ZeroClipComponents.createCard(this, theme)
        aiCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "BYOK 多模型与 ASR 网关",
                subtitle = "推理生效：${st.thinkRouteLabel} ｜ ASR 生效：${st.asrActualLabel}",
                trailing = ZeroClipComponents.createBadge(this, theme, "配置 ›", BadgeTone.BLUE),
                onClick = { navigateTo(SettingsViewRoute.BYOK_GATEWAY) },
            ),
        )
        aiCard.addView(ZeroClipComponents.createDivider(this, theme))
        aiCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "可选邮箱脱敏（核心敏感项强制开启）",
                subtitle = "手机 / 身份证 / 银行卡 / API Key 强制脱敏，邮箱支持按需开关",
                trailing = ZeroClipComponents.createSwitch(this, prefs.optionalEmailRedactionOn) {
                    overviewController.setOptionalEmailRedactionOn(it)
                    renderCurrentRoute()
                },
            ),
        )
        container.addView(aiCard)

        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "14 键小鹤双拼与英文 26 键核心"))
        val coreCard = ZeroClipComponents.createCard(this, theme)
        coreCard.addView(
            ZeroClipComponents.createVerticalBlock(this).apply {
                addView(ZeroClipComponents.createLabel(this@SettingsActivity, theme, "中文 14 键布局方案"))
                addView(
                    ZeroClipComponents.createBodyText(
                        this@SettingsActivity,
                        theme,
                        "标准 QWERTY 14 键，或低冲突实验布局（以同文本碰撞矩阵为准）",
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
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "符号智能联想（@ 邮箱 / . 域名）",
                subtitle = "低误报规则触发邮箱与常见域名后缀联想",
                trailing = ZeroClipComponents.createSwitch(this, prefs.suffixSuggestOn) {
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
                subtitle = "对接宿主 getCursorCapsMode()，密码/邮箱/网址框自动关闭",
                trailing = ZeroClipComponents.createSwitch(this, prefs.autoCapsOn) {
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
                subtitle = "满 3s 且学习资格有效后合入 EMA，按布局与握持分别保存",
                trailing = ZeroClipComponents.createSwitch(this, prefs.touchCalibOn) {
                    overviewController.setTouchCalibOn(it)
                },
            ),
        )
        coreCard.addView(ZeroClipComponents.createDivider(this, theme))
        coreCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "中文态高频英文白名单次选",
                subtitle = "TNENW1 独立分支，不污染中文全覆盖默认候选",
                trailing = ZeroClipComponents.createSwitch(this, prefs.enWhitelistOn) {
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
                subtitle = "精排池 Top-8 内外严格隔离；关闭时首轮独立输出",
                trailing = ZeroClipComponents.createSwitch(this, prefs.neuralRerankOn) {
                    overviewController.setNeuralRerankOn(it)
                    renderCurrentRoute()
                },
            ),
        )
        coreCard.addView(ZeroClipComponents.createDivider(this, theme))
        coreCard.addView(
            ZeroClipComponents.createVerticalBlock(this).apply {
                addView(ZeroClipComponents.createLabel(this@SettingsActivity, theme, "音节筛选栏策略"))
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
                title = "词库管理与个人自进化",
                subtitle = String.format(
                    Locale.ROOT,
                    "总计 %.2f 万词 · 个人 %d 词 / %d 搭配 · 支持 .tnbak 加密迁移",
                    st.totalDictWords / 10000.0,
                    st.userUnigramCount,
                    st.userBigramCount,
                ),
                trailing = ZeroClipComponents.createBadge(this, theme, "管理 ›", BadgeTone.BLUE),
                onClick = { navigateTo(SettingsViewRoute.DICT_MANAGER) },
            ),
        )
        container.addView(coreCard)

        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "独立离线进程（:ai_worker · 严禁静默下载）"))
        val workerCard = ZeroClipComponents.createCard(this, theme)
        workerCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "启用独立离线进程 (:ai_worker)",
                subtitle = "主路径永不等待 :ai_worker，强杀或异常退出不影响正常打字",
                trailing = ZeroClipComponents.createSwitch(this, prefs.workerEnabled) {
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
                    subtitle = "${pack.sizeLabel} · ${if (pack.downloaded) "已就绪" else "未下载"} · ${pack.policyNote}",
                    trailing = ZeroClipComponents.createButton(
                        this,
                        theme,
                        text = when {
                            pack.downloading -> "${pack.progressPercent}%"
                            pack.downloaded -> "移除"
                            else -> "主动下载"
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
                title = "活动请求归零后自动回收",
                subtitle = "无活动任务 3 分钟自动退出释放内存，也可立即释放",
                trailing = ZeroClipComponents.createButton(this, theme, "立即释放", ButtonStyle.SECONDARY) {
                    overviewController.reclaimWorkerNow()
                    showToast(":ai_worker 已销毁释放")
                    renderCurrentRoute()
                },
            ),
        )
        container.addView(workerCard)

        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "外观与交互"))
        val uiCard = ZeroClipComponents.createCard(this, theme)
        uiCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "夜间模式",
                subtitle = "主键盘、AI 面板与 4 视图设置页同步深色主题",
                trailing = ZeroClipComponents.createSwitch(this, prefs.darkMode) {
                    overviewController.setDarkMode(it)
                    renderCurrentRoute()
                },
            ),
        )
        uiCard.addView(ZeroClipComponents.createDivider(this, theme))
        uiCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "全局悬浮 AI 胶囊",
                subtitle = "默认关闭 · 开启后按需申请悬浮窗权限，密码框自动隐藏",
                trailing = ZeroClipComponents.createSwitch(this, prefs.floatCapsuleOn) { desired ->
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
                    }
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
                        "总高统一含顶栏与底留白（240 / 268 / 296 dp）",
                    ),
                )
                addView(
                    ZeroClipComponents.createSegmentedControl(
                        this@SettingsActivity,
                        theme,
                        listOf(
                            KeyboardHeightTier.COMPACT.name to "紧凑 240",
                            KeyboardHeightTier.STANDARD.name to "标准 268",
                            KeyboardHeightTier.TALL.name to "舒适 296",
                        ),
                        prefs.heightTier.name,
                    ) { key ->
                        overviewController.setHeightTier(KeyboardHeightTier.valueOf(key))
                        renderCurrentRoute()
                    },
                )
            },
        )
        container.addView(uiCard)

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
                "3 场景独立路由（同时展示「已选」与「实际生效」及原因）",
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
                                "仅离线 (OfflineOnly)",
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
                title = "独立自动回退开关 (autoFallbackOn)",
                subtitle = "关闭时失败或解绑严禁静默回落；即使开启，OfflineOnly 仍绝不越界至云端或系统",
                trailing = ZeroClipComponents.createSwitch(this, st.autoFallbackOn) {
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
            val asrPart = cfg.asrModelId?.takeIf { it.isNotBlank() }?.let { " · ASR: $it" } ?: ""
            pCard.addView(
                ZeroClipComponents.createRow(
                    this,
                    theme,
                    title = cfg.name,
                    subtitle = "${cfg.baseUrl}\n对话模型：${cfg.chatModelId}$asrPart",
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
                val asrInput = ZeroClipComponents.createInput(
                    this@SettingsActivity,
                    theme,
                    hint = "例如：glm-asr / whisper-1（留空表示不提供 ASR）",
                    initialValue = st.asrModelId,
                )
                asrInput.addTextChangedListener(SimpleTextWatcher { editorController.updateAsrModelId(it) })
                addView(asrInput)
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
                            "点击下方「分项测速」执行真实流式探测（汇报 chatOk、TTFT、tok/s、asrCapable、errorKind）。",
                        ),
                    )
                } else {
                    val ttftText = report.streamTtftMs?.let { "$it ms" } ?: "N/A"
                    val tpsText = report.tokPerSec?.let { String.format(Locale.ROOT, "%.1f tok/s", it) } ?: "N/A"
                    val summary = buildString {
                        appendLine("chatOk：${if (report.chatOk) "通过" else "失败"}")
                        appendLine("streamTtftMs：$ttftText")
                        appendLine("tokPerSec：$tpsText")
                        appendLine("asrCapable：${if (report.asrCapable) "是" else "否"}")
                        appendLine("errorKind：${report.errorKind}")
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

        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "个人自进化控制（写入与重排独立开关）"))
        val learnCard = ZeroClipComponents.createCard(this, theme)
        learnCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "记录本地输入习惯（learningWriteOn）",
                subtitle = "仅控制新词/搭配写入；密码框与无痕模式由系统硬熔断",
                trailing = ZeroClipComponents.createSwitch(this, st.learningWriteOn) {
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
                title = "启用个性化重排（personalRankingOn）",
                subtitle = "仅控制个人词频读取与重排；关闭不影响已保存词库或学习写入",
                trailing = ZeroClipComponents.createSwitch(this, st.personalRankingOn) {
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
                title = "热词反哺离线 ASR",
                subtitle = "仅当实际作用域为 OFFLINE_SENSEVOICE 且通过 allowed_flows 过滤时生效",
                trailing = ZeroClipComponents.createSwitch(this, st.hotwordToOfflineAsrOn) {
                    dictController.setHotwordToOfflineAsrOn(it)
                },
            ),
        )
        learnCard.addView(ZeroClipComponents.createDivider(this, theme))
        learnCard.addView(
            ZeroClipComponents.createRow(
                this,
                theme,
                title = "热词反哺云端 ASR（默认关闭）",
                subtitle = "通讯录姓名永久标记 LOCAL_ONLY，即使开启也不会发往云端",
                trailing = ZeroClipComponents.createSwitch(this, st.hotwordToCloudAsrOn) {
                    dictController.setHotwordToCloudAsrOn(it)
                },
            ),
        )
        container.addView(learnCard)

        // Paginated Unigrams / Bigrams / Staging CRUD
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "个人词条 / 二元搭配 / 观察池（分页 CRUD）"))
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

        // .tnbak Encrypted Backup & Restore
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, ".tnbak 加密备份与跨库原子恢复"))
        val bakCard = ZeroClipComponents.createCard(this, theme)
        bakCard.addView(
            ZeroClipComponents.createVerticalBlock(this).apply {
                addView(
                    ZeroClipComponents.createBodyText(
                        this@SettingsActivity,
                        theme,
                        "采用 Argon2id + AES-256-GCM 与 active_restore.json 单提交点协议。恢复支持合并/覆盖，默认关闭跨设备触控校准导入。",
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

        // Shards & Independent Local Uninstall
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "分片管理（通讯录与本机应用支持独立卸载）"))
        val shardCard = ZeroClipComponents.createCard(this, theme)
        st.shards.forEachIndexed { idx, shard ->
            if (idx > 0) shardCard.addView(ZeroClipComponents.createDivider(this, theme))
            val trailing: View = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                if (shard.kind == DictShardKind.CONTACTS || shard.kind == DictShardKind.APPS) {
                    if (shard.installed) {
                        addView(
                            ZeroClipComponents.createButton(this@SettingsActivity, theme, "卸载", ButtonStyle.DANGER) {
                                dictController.uninstallLocalShard(shard.kind)
                                renderCurrentRoute()
                            },
                        )
                    } else {
                        addView(
                            ZeroClipComponents.createButton(this@SettingsActivity, theme, "导入", ButtonStyle.PRIMARY) {
                                if (shard.kind == DictShardKind.CONTACTS) {
                                    promptContactsPrivacyAndSync()
                                } else {
                                    syncLocalEcoInBackground(includeContacts = false, includeApps = true)
                                }
                            },
                        )
                    }
                } else if (shard.kind == DictShardKind.IMPORTED_EXT) {
                    addView(
                        ZeroClipComponents.createButton(this@SettingsActivity, theme, "移除", ButtonStyle.DANGER) {
                            dictController.removeImportedShard(shard.id)
                            renderCurrentRoute()
                        },
                    )
                    addView(ZeroClipComponents.createSwitch(this@SettingsActivity, shard.enabled) {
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

        // SAF External Import
        container.addView(ZeroClipComponents.createSectionTitle(this, theme, "SAF 导入外部词库"))
        val impCard = ZeroClipComponents.createCard(this, theme)
        impCard.addView(
            ZeroClipComponents.createVerticalBlock(this).apply {
                addView(
                    ZeroClipComponents.createBodyText(
                        this@SettingsActivity,
                        theme,
                        "核心支持：.scel / .dict.yaml / .txt / .csv\n实验性支持：.bdict（格式兼容因版本而异）",
                    ),
                )
                val pickBtn = ZeroClipComponents.createButton(this@SettingsActivity, theme, "选择本地词库文件 (SAF)", ButtonStyle.PRIMARY) {
                    pickDictLauncher.launch(DictImportFilter.SAF_MIME_TYPES)
                }
                addView(ZeroClipComponents.createButtonRow(this@SettingsActivity, listOf(pickBtn)))
            },
        )
        container.addView(impCard)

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
