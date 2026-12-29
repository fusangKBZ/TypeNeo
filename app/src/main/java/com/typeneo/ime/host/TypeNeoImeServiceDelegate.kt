package com.typeneo.ime.host

import android.content.Context
import android.content.Intent
import android.content.res.Configuration
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.inputmethodservice.InputMethodService
import android.os.SystemClock
import android.speech.SpeechRecognizer
import android.util.Log
import android.view.Gravity
import android.view.KeyEvent
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputMethodManager
import android.widget.FrameLayout
import android.widget.HorizontalScrollView
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import com.typeneo.ai.AiTextClient
import com.typeneo.ai.AsrRouter
import com.typeneo.ai.ByokGateway
import com.typeneo.ai.ContextProvider
import com.typeneo.ai.PrivacySanitizer
import com.typeneo.contracts.AiScene
import com.typeneo.contracts.AsrScopeTag
import com.typeneo.contracts.ClipboardBucket
import com.typeneo.contracts.ClipboardStorePort
import com.typeneo.contracts.DefaultKeyboardKind
import com.typeneo.contracts.GraphemeCount
import com.typeneo.contracts.HandModePref
import com.typeneo.contracts.InputCapabilityPolicy
import com.typeneo.contracts.InputTarget
import com.typeneo.contracts.PendingIntentKind
import com.typeneo.contracts.PhraseStorePort
import com.typeneo.contracts.PrefStorePort
import com.typeneo.contracts.PrivacySanitizerPort
import com.typeneo.contracts.ReadResult
import com.typeneo.contracts.RedactionRuleKind
import com.typeneo.contracts.RouteBinding
import com.typeneo.contracts.RuntimePermissionKind
import com.typeneo.contracts.ScopedRead
import com.typeneo.contracts.SubPanelHost
import com.typeneo.contracts.SubPanelId
import com.typeneo.contracts.SylRailPolicy
import com.typeneo.contracts.ThemeTokens
import com.typeneo.contracts.TypeNeoPrefs
import com.typeneo.contracts.VoiceTerminalState
import com.typeneo.contracts.WriteResult
import com.typeneo.di.PolicySynthesizer
import com.typeneo.di.TypeNeoAppGraph
import com.typeneo.ime.capsule.FloatCapsuleController
import com.typeneo.ime.guard.AndroidInputConnectionPort
import com.typeneo.ime.guard.EditorGuard
import com.typeneo.ime.keyboard.EnShiftState
import com.typeneo.ime.keyboard.KeyboardCanvasView
import com.typeneo.ime.keyboard.KeyboardEventListener
import com.typeneo.ime.keyboard.KeyboardMode
import com.typeneo.ime.keyboard.SwipeBubbleOverlay
import com.typeneo.ime.panels.AndroidKeyFeedbackDriver
import com.typeneo.ime.panels.AndroidSystemClipboard
import com.typeneo.ime.panels.AskAiPanelController
import com.typeneo.ime.panels.AskAiPanelView
import com.typeneo.ime.panels.BigBangPanelView
import com.typeneo.ime.panels.BigBangSelectionController
import com.typeneo.ime.panels.CandidateExpandedPanelView
import com.typeneo.ime.panels.ClipboardPanelController
import com.typeneo.ime.panels.ClipboardPanelView
import com.typeneo.ime.panels.CursorPanelController
import com.typeneo.ime.panels.CursorPanelView
import com.typeneo.ime.panels.EmojiPanelController
import com.typeneo.ime.panels.EmojiPanelView
import com.typeneo.ime.panels.InMemoryAskBuffer
import com.typeneo.ime.panels.KeyFeedbackController
import com.typeneo.ime.panels.Numpad123Controller
import com.typeneo.ime.panels.Numpad123PanelView
import com.typeneo.ime.panels.QuickByokProviderOption
import com.typeneo.ime.panels.QuickMenuCallbacks
import com.typeneo.ime.panels.QuickMenuController
import com.typeneo.ime.panels.QuickMenuItemId
import com.typeneo.ime.panels.QuickMenuPanelView
import com.typeneo.ime.panels.QuickSubPanelView
import com.typeneo.ime.panels.RewritePanelController
import com.typeneo.ime.panels.RewritePanelView
import com.typeneo.ime.panels.SymbolsPanelController
import com.typeneo.ime.panels.SymbolsPanelView
import com.typeneo.ime.panels.SystemClipboardPort
import com.typeneo.ime.topbar.ComposingPhase
import com.typeneo.ime.topbar.SuffixSuggester
import com.typeneo.ime.topbar.TopBarActionCallbacks
import com.typeneo.ime.topbar.TopBarIconDrawable
import com.typeneo.ime.topbar.TopBarMode
import com.typeneo.ime.topbar.TopBarStateMachine
import com.typeneo.ime.topbar.TopBarUiState
import com.typeneo.ime.voice.ImePcmRecorder
import com.typeneo.ime.voice.VoiceInsetsHelper
import com.typeneo.ime.voice.VoiceLanguageMeta
import com.typeneo.ime.voice.VoiceOverlayView
import com.typeneo.ime.voice.VoiceSessionController
import com.typeneo.ime.voice.VoiceSessionObserver
import com.typeneo.ime.voice.VoiceTerminalEvent
import com.typeneo.settings.SettingsActivity
import com.typeneo.settings.SettingsViewRoute
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import uniffi.rust_ime_core.CandidateBatch
import uniffi.rust_ime_core.KeyInput
import uniffi.rust_ime_core.RerankCallback
import kotlin.math.roundToInt

internal const val MAX_TOPBAR_CANDIDATES = 18
internal const val MAX_TOPBAR_CANDIDATES_LOCKED = 24

internal data class TopBarCandidateFingerprint(
    val mode: TopBarMode,
    val isDark: Boolean,
    val defaultCandidateId: Long?,
    val visibleItems: List<Pair<Long, String>>,
)

internal fun computeTopBarCandidateFingerprint(
    state: TopBarUiState,
    isDark: Boolean,
): TopBarCandidateFingerprint? {
    if (state.mode != TopBarMode.CANDIDATE) return null
    val cap = if (state.pinyinSegments.any { it.isLocked }) {
        MAX_TOPBAR_CANDIDATES_LOCKED
    } else {
        MAX_TOPBAR_CANDIDATES
    }
    val visible = ArrayList<Pair<Long, String>>(minOf(state.candidates.size, cap))
    for (i in 0 until minOf(state.candidates.size, cap)) {
        val c = state.candidates[i]
        visible.add(c.candidateId.toLong() to c.text)
    }
    return TopBarCandidateFingerprint(
        mode = state.mode,
        isDark = isDark,
        defaultCandidateId = state.defaultCandidateId,
        visibleItems = visible,
    )
}

/**
 * Coordinates the IME lifecycle, keyboard canvas, 42dp TopBar state machine,
 * [SuffixSuggester], [EditorGuard], and [RustImeEngineAdapter].
 */
class TypeNeoImeServiceDelegate(
    private val service: InputMethodService,
    private val policySynthesizer: PolicySynthesizer = PolicySynthesizer(),
    private val prefStore: PrefStorePort = TypeNeoAppGraph.get(service).prefStore,
    private val clipboardStore: ClipboardStorePort = TypeNeoAppGraph.get(service).clipboardStore,
    private val phraseStore: PhraseStorePort = TypeNeoAppGraph.get(service).phraseStore,
    private val byokGateway: ByokGateway = TypeNeoAppGraph.get(service).byokGateway,
    private val asrRouter: AsrRouter = TypeNeoAppGraph.get(service).asrRouter,
    private val hotwordProvider: (AsrScopeTag) -> List<String> = { scope ->
        TypeNeoAppGraph.get(service).hotwordsForAsrScope(scope)
    },
    private val engineFactory: () -> ImeCoreEngineBridge = { TypeNeoAppGraph.get(service).engineBridge },
) {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)

    private val engineBridge: ImeCoreEngineBridge = try {
        engineFactory()
    } catch (t: Throwable) {
        Log.e("TypeNeo", "Failed to initialize Rust engine bridge; falling back to NoOp", t)
        NoOpImeCoreEngineBridge()
    }

    private val engineAdapter = RustImeEngineAdapter(engineBridge) { target, policy ->
        val prefs = prefStore.prefs.value
        RustImeEngineAdapter.defaultSessionConfig(
            target = target,
            policy = policy,
            layout = prefs.layout,
            handMode = prefs.handMode,
            keyboardWidthPx = service.resources.displayMetrics.widthPixels.coerceAtLeast(1),
            allowNeuralRerank = prefs.neuralRerankOn,
        )
    }

    private val suffixSuggester = SuffixSuggester()

    private val initialPolicy = policySynthesizer.synthesize(
        editorInfo = null,
        prefs = prefStore.prefs.value,
        hostSupportsComposing = true,
    )

    private val privacySanitizer = PrivacySanitizer()
    private val rewriteStyleStore: com.typeneo.settings.RewriteStyleStorePort by lazy {
        TypeNeoAppGraph.get(service).rewriteStyleStore
    }
    private val aiTextClient = AiTextClient(
        gateway = byokGateway,
        sanitizer = privacySanitizer,
        rewritePromptResolver = { id -> rewriteStyleStore.findById(id)?.promptInstruction },
    )
    private val askBuffer = InMemoryAskBuffer()
    private val contextProvider: ContextProvider by lazy { ContextProvider(editorGuard) }
    private val systemClipboard: AndroidSystemClipboard by lazy { AndroidSystemClipboard(service) }
    private var keyFeedbackDriverInitialized: Boolean = false
    private val keyFeedbackDriver: AndroidKeyFeedbackDriver by lazy {
        keyFeedbackDriverInitialized = true
        AndroidKeyFeedbackDriver(
            context = service,
            soundVolumeProvider = { extraPrefsStore.soundVolume.value },
            hapticStrengthProvider = { extraPrefsStore.hapticStrength.value },
        )
    }
    private val keyFeedbackController: KeyFeedbackController by lazy { KeyFeedbackController(prefStore, keyFeedbackDriver) }

    val voiceController: VoiceSessionController by lazy {
        VoiceSessionController(
            dispatcher = editorGuard,
            asrRouter = asrRouter,
            asrFinishDeadlineMs = 12_000L,
            postProcessTimeoutMs = 10_000L,
            observer = object : VoiceSessionObserver {
                override fun onPartialPreview(voiceTxnId: Long, captureId: Long, text: String, hostSupportsComposing: Boolean) {
                    scope.launch {
                        val activeTxn = voiceController.currentTxn
                        if (activeTxn != null && activeTxn.voiceTxnId == voiceTxnId && !activeTxn.isTerminated) {
                            voiceOverlayView?.updateLiveText(text)
                        }
                    }
                }

                override fun onTerminal(event: VoiceTerminalEvent) {
                    Log.i("TypeNeo", "Voice onTerminal state=${event.terminalState} action=${event.action} reason=${event.reason}")
                    scope.launch {
                        val activeTxn = voiceController.currentTxn
                        if (activeTxn == null || activeTxn.voiceTxnId == event.voiceTxnId) {
                            pcmRecorder.stop()
                            voiceOverlayView?.hideOverlay()
                        }
                        if (activeSubPanel == SubPanelId.ASK_AI) {
                            askController?.syncBufferSnapshot()
                        }
                        val toastMsg = event.notice?.takeIf { it.isNotBlank() } ?: when {
                            event.terminalState == VoiceTerminalState.CANCELLED && event.reason == "NO_EFFECTIVE_VOICE" ->
                                "未检测到有效语音，请重试"
                            event.terminalState == VoiceTerminalState.ASR_INCOMPLETE_NO_AUTO_COMMIT ->
                                "语音识别未完成（${event.reason}），请重试"
                            event.terminalState == VoiceTerminalState.POST_PROCESS_FALLBACK_RAW ->
                                "语音后处理失败（${event.reason}），已保留原始转写"
                            event.terminalState == VoiceTerminalState.INTERRUPTED && event.reason == "OWNERSHIP_LOST_BEFORE_COMMIT" ->
                                "输入框状态变化，未写入语音结果"
                            else -> null
                        }
                        toastMsg?.let { Toast.makeText(service, it, Toast.LENGTH_SHORT).show() }
                    }
                }
            },
        )
    }

    private val pcmRecorder: ImePcmRecorder by lazy {
        ImePcmRecorder(
            asrRouter = asrRouter,
            onPipeError = { vTxnId, cId, reason -> voiceController.onPipeError(vTxnId, cId, reason) },
            skipStartupMs = 60L,
            whisperModeProvider = { extraPrefsStore.whisperPickupOn.value },
        )
    }

    private val subPanelHost: SubPanelHost = object : SubPanelHost {
        override fun openPanel(panelId: SubPanelId, preserveTarget: Boolean) {
            if (panelId == SubPanelId.KEYBOARD) {
                closeToActiveKeyboard()
                return
            }
            val target = if (preserveTarget) editorGuard.currentTarget() else InputTarget.HOST_EDITOR
            showSubPanel(panelId, target)
        }

        override fun closeToActiveKeyboard() {
            val shouldReturnToAsk = returnToAskOnClose &&
                activeSubPanel != SubPanelId.ASK_AI &&
                askController?.uiState?.isOpen == true
            if (shouldReturnToAsk) {
                returnToAskOnClose = false
                openAskHeader(askController)
                showSubPanel(SubPanelId.ASK_AI, InputTarget.ASK_PANEL)
                return
            }
            returnToAskOnClose = false
            val wasAsk = activeSubPanel == SubPanelId.ASK_AI
            candidateExpandedView = null
            activeQuickMenuView = null
            activeQuickSubView = null
            activeClipboardView = null
            activeRewriteView = null
            activeAskView = null
            activeQuickSubId = null
            subPanelContainer?.removeAllViews()
            subPanelContainer?.visibility = View.GONE
            keyboardView?.visibility = View.VISIBLE
            activeSubPanel = SubPanelId.KEYBOARD
            topBarMachine.closeSubPanelHeader()
            if (wasAsk) {
                editorGuard.switchTarget(InputTarget.HOST_EDITOR)
                topBarMachine.switchTarget(InputTarget.HOST_EDITOR)
                invalidateComposingContextCache()
            }
        }

        override fun setAskPanelExpanded(expanded: Boolean) {
            applySubPanelHeight(
                panelId = SubPanelId.ASK_AI,
                expandedOverride = expanded,
                dockedOverride = if (!expanded) false else askController?.uiState?.isKeyboardDocked,
            )
        }

        override fun setAskKeyboardDocked(docked: Boolean) {
            keyboardView?.visibility = if (docked) View.VISIBLE else View.GONE
            if (activeSubPanel == SubPanelId.ASK_AI) {
                applySubPanelHeight(
                    panelId = SubPanelId.ASK_AI,
                    expandedOverride = if (docked) true else askController?.uiState?.isExpanded,
                    dockedOverride = docked,
                )
            }
        }

        override fun showToast(message: String) {
            Toast.makeText(service, message, Toast.LENGTH_SHORT).show()
        }
    }

    val editorGuard: EditorGuard = EditorGuard(
        initialPolicy = initialPolicy,
        clockMs = { SystemClock.elapsedRealtime() },
        onExternalEditListener = { target, reason ->
            voiceController.onExternalOrManualEdit(target, reason)
        },
        onReconciledListener = { event -> topBarMachine.onCommitRangesReconciled(event) },
    )

    private val topBarActions = object : TopBarActionCallbacks {
        override fun onSwitchToEnglish(target: InputTarget) {
            keyboardView?.mode = KeyboardMode.EN_26
            keyboardView?.shiftController?.onBoxSwitched()
            refreshAutoCaps()
        }

        override fun onOpenSubPanel(target: InputTarget, panelId: SubPanelId) {
            if (panelId == SubPanelId.ASK_AI) {
                openAskHeader(askController)
            } else {
                topBarMachine.openSubPanelHeader(panelId, panelLabel(panelId))
            }
            showSubPanel(panelId, target)
        }

        override fun onPerformEnterAction(target: InputTarget) {
            invalidateComposingContextCache()
            val info = currentEditorInfo
            val action = info?.imeOptions?.and(EditorInfo.IME_MASK_ACTION) ?: EditorInfo.IME_ACTION_UNSPECIFIED
            if (action != EditorInfo.IME_ACTION_NONE && action != EditorInfo.IME_ACTION_UNSPECIFIED) {
                editorGuard.performEditorAction(target, action)
            } else {
                editorGuard.commitText(target, "\n", 1)
            }
        }

        override fun onToast(message: String) {
            Toast.makeText(service, message, Toast.LENGTH_SHORT).show()
        }
    }

    val topBarMachine: TopBarStateMachine = TopBarStateMachine(
        dispatcher = editorGuard,
        editorGuard = editorGuard,
        suffixSuggester = suffixSuggester,
        callbacks = topBarActions,
        clockMs = { SystemClock.elapsedRealtime() },
    )

    private var rootFrame: FrameLayout? = null
    private var columnView: LinearLayout? = null
    private var hairlineView: View? = null
    private var topBarRow: LinearLayout? = null
    private var candScrollView: HorizontalScrollView? = null
    private var candidateRow: LinearLayout? = null
    private var lastTopBarMode: TopBarMode = TopBarMode.IDLE
    private var lastCandLockSignature: String = ""
    private var lastCandSegmentCount: Int = 0
    private val candTextViewPool = ArrayList<TextView>(MAX_TOPBAR_CANDIDATES_LOCKED)
    private var lastRenderedCandFingerprint: TopBarCandidateFingerprint? = null
    private var lastCandThemeDark: Boolean? = null
    private var hasCachedComposingContext: Boolean = false
    private var cachedComposingContext: String? = null
    private var cachedComposingContextTarget: InputTarget? = null
    private var candExpandBtnView: FrameLayout? = null
    private var candExpandIconView: ImageView? = null
    private var badgeView: TextView? = null
    private var pyFloatSlotView: FrameLayout? = null
    private var pyFloatRowView: LinearLayout? = null
    private var pinyinStripView: LinearLayout? = null
    private var inlinePyScrollView: HorizontalScrollView? = null
    private var inlinePyStripView: LinearLayout? = null
    private var tempSylBarView: LinearLayout? = null
    private var undoFloatView: LinearLayout? = null
    private var undoMsgView: TextView? = null
    private var swipeBubbleView: TextView? = null
    private var keyboardView: KeyboardCanvasView? = null
    private var subPanelContainer: FrameLayout? = null
    private var candidateExpandedView: CandidateExpandedPanelView? = null
    private var activeQuickMenuView: QuickMenuPanelView? = null
    private var activeQuickSubView: QuickSubPanelView? = null
    private var activeQuickSubId: QuickMenuItemId? = null
    private var activeClipboardView: ClipboardPanelView? = null
    private var activeRewriteView: RewritePanelView? = null
    private var activeAskView: AskAiPanelView? = null
    private var voiceOverlayView: VoiceOverlayView? = null
    private var activeSubPanel: SubPanelId = SubPanelId.KEYBOARD
    private var returnToAskOnClose: Boolean = false
    private var askController: AskAiPanelController? = null
    private var lastSyncedClipText: String? = null
    private var clipListenerRegistered: Boolean = false
    private val clipChangedListener: () -> Unit = {
        scope.launch { syncSystemClipboardToStore() }
    }

    private val floatCapsuleController: FloatCapsuleController? by lazy {
        TypeNeoAppGraph.get(service).meetingFloatController
    }

    private var currentEditorInfo: EditorInfo? = null
    private var currentPolicy: InputCapabilityPolicy = initialPolicy
    private var lastUserMode: KeyboardMode = KeyboardMode.ZH_14
    private var associationJob: Job? = null
    private var lastAssocScheduleTsMs: Long = 0L

    private val hostRerankCallback = object : RerankCallback {
        override fun onRerankBatch(batch: CandidateBatch) {
            scope.launch {
                runCatching {
                    topBarMachine.onRerankBatch(batch, InputTarget.HOST_EDITOR)
                }.onFailure { t ->
                    Log.w("TypeNeo", "Ignored rerank batch error", t)
                }
            }
        }
    }

    private val askRerankCallback = object : RerankCallback {
        override fun onRerankBatch(batch: CandidateBatch) {
            scope.launch {
                runCatching {
                    topBarMachine.onRerankBatch(batch, InputTarget.ASK_PANEL)
                }.onFailure { t ->
                    Log.w("TypeNeo", "Ignored rerank batch error", t)
                }
            }
        }
    }

    private fun syncFloatCapsule(forceSuppress: Boolean = false) {
        val suppress = forceSuppress || currentPolicy.isPasswordOrPin || currentPolicy.isIncognito
        TypeNeoAppGraph.get(service).syncMeetingFloatCapsule(suppressForSensitiveInput = suppress)
    }

    private val extraPrefsStore: com.typeneo.settings.ExtraImePrefsStore by lazy {
        TypeNeoAppGraph.get(service).extraPrefsStore
    }

    fun onCreate() {
        TypeNeoAppGraph.ensureSettingsInstalled(service)
        scope.launch {
            topBarMachine.uiState.collect { renderTopBarState(it) }
        }
        scope.launch {
            prefStore.prefs.collect { prefs -> applyPrefs(prefs) }
        }
        scope.launch {
            extraPrefsStore.showShuangpinHints.collect { enabled ->
                keyboardView?.showShuangpinHints = enabled
            }
        }
        scope.launch {
            extraPrefsStore.pinyinBarStyle.collect {
                applyPinyinBarStyle()
                renderTopBarState(topBarMachine.uiState.value)
            }
        }
    }

    private fun isLandscape(config: Configuration = service.resources.configuration): Boolean =
        config.orientation == Configuration.ORIENTATION_LANDSCAPE

    private fun screenHeightDp(config: Configuration = service.resources.configuration): Int {
        val dm = service.resources.displayMetrics
        if (dm.density > 0f && dm.heightPixels > 0 && dm.widthPixels > 0) {
            // During orientation changes, displayMetrics can lag by one frame; pick the matching axis.
            val land = isLandscape(config)
            val heightPx = if (land) minOf(dm.widthPixels, dm.heightPixels) else maxOf(dm.widthPixels, dm.heightPixels)
            return (heightPx / dm.density).roundToInt()
        }
        return config.screenHeightDp
    }

    private fun screenWidthPx(config: Configuration = service.resources.configuration): Int {
        val dm = service.resources.displayMetrics
        if (dm.widthPixels > 0 && dm.heightPixels > 0) {
            val land = isLandscape(config)
            return if (land) maxOf(dm.widthPixels, dm.heightPixels) else minOf(dm.widthPixels, dm.heightPixels)
        }
        return dm.widthPixels
    }

    private fun applyOrientationMetrics(config: Configuration = service.resources.configuration) {
        val land = isLandscape(config)
        val scrHDp = screenHeightDp(config)
        val d = service.resources.displayMetrics.density

        keyboardView?.isLandscapeMode = land
        keyboardView?.screenHeightDp = scrHDp

        val bottomPadPx = dp(
            if (land) KeyboardCanvasView.LANDSCAPE_BOTTOM_PADDING_DP else KeyboardCanvasView.BOTTOM_PADDING_DP,
            d,
        )
        columnView?.let { col ->
            if (col.paddingBottom != bottomPadPx) {
                col.setPadding(col.paddingLeft, col.paddingTop, col.paddingRight, bottomPadPx)
            }
        }

        topBarRow?.let { bar ->
            val targetH = dp(
                if (land) KeyboardCanvasView.LANDSCAPE_TOP_BAR_HEIGHT_DP else KeyboardCanvasView.TOP_BAR_HEIGHT_DP,
                d,
            )
            val lp = bar.layoutParams
            if (lp != null && lp.height != targetH) {
                lp.height = targetH
                bar.layoutParams = lp
            }
        }

        candExpandBtnView?.let { btn ->
            val targetSz = dp(if (land) 28 else 34, d)
            val lp = btn.layoutParams
            if (lp != null && (lp.width != targetSz || lp.height != targetSz)) {
                lp.width = targetSz
                lp.height = targetSz
                btn.layoutParams = lp
            }
        }

        applyPinyinBarStyle(config)
        applySubPanelContainerHandMode(prefStore.prefs.value.handMode, config)
        applySubPanelHeight(activeSubPanel, config = config)
        columnView?.requestLayout()
    }

    fun onConfigurationChanged(newConfig: Configuration) {
        applyOrientationMetrics(newConfig)
        renderTopBarState(topBarMachine.uiState.value, newConfig)
    }

    private fun applyPinyinBarStyle(config: Configuration = service.resources.configuration) {
        val style = extraPrefsStore.pinyinBarStyle.value
        val slot = pyFloatSlotView ?: return
        val inlineScroll = inlinePyScrollView ?: return
        if (isLandscape(config)) {
            slot.visibility = View.GONE
            inlineScroll.visibility = View.GONE
            return
        }
        when (style) {
            com.typeneo.settings.PinyinBarStyle.FIXED_SLOT -> {
                slot.visibility = View.VISIBLE
                inlineScroll.visibility = View.GONE
            }
            com.typeneo.settings.PinyinBarStyle.INLINE_TOPBAR -> {
                slot.visibility = View.GONE
                inlineScroll.visibility = View.GONE
            }
        }
    }

    fun onCreateInputView(): View {
        val density = service.resources.displayMetrics.density
        val prefs = prefStore.prefs.value

        // Root FrameLayout with clipChildren=false so Row-1 swipe-up bubble floats cleanly above TopBar!
        val root = FrameLayout(service).apply {
            clipChildren = false
            clipToPadding = false
            layoutParams = ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }

        val column = LinearLayout(service).apply {
            orientation = LinearLayout.VERTICAL
            clipChildren = false
            clipToPadding = false
            setBackgroundColor(if (prefs.darkMode) 0xFF161920.toInt() else 0xFFEBEEF2.toInt())
            val initLand = isLandscape()
            setPadding(
                0,
                0,
                0,
                dp(
                    if (initLand) KeyboardCanvasView.LANDSCAPE_BOTTOM_PADDING_DP else KeyboardCanvasView.BOTTOM_PADDING_DP,
                    density,
                ),
            )
        }

        // Non-shrinking floating temporary syllable strip (renders above TopBar without shifting key centers)
        val tempSylBar = LinearLayout(service).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(8, density), dp(4, density), dp(8, density), dp(4, density))
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply {
                setMargins(dp(6, density), dp(2, density), dp(6, density), dp(3, density))
            }
            visibility = View.GONE
        }
        column.addView(tempSylBar)

        // Fixed-height 28dp top slot holding pyFloatRow + undoFloat as overlays so IME height
        // NEVER jumps when composing starts/ends! (Collapsed permanently in INLINE_TOPBAR mode.)
        val pyFloatSlot = FrameLayout(service).apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                dp(28, density),
            )
            visibility = if (!isLandscape() &&
                extraPrefsStore.pinyinBarStyle.value == com.typeneo.settings.PinyinBarStyle.FIXED_SLOT
            ) {
                View.VISIBLE
            } else {
                View.GONE
            }
        }

        // Float row holding rounded pinyin strip on the left and partitioned incognito/password pill on the right
        val pyFloatRow = LinearLayout(service).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.BOTTOM
            setPadding(0, 0, dp(6, density), 0)
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT,
            )
            visibility = View.INVISIBLE
        }

        val pyStrip = LinearLayout(service).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(8, density), dp(3, density), dp(8, density), dp(3, density))
            visibility = View.GONE
        }
        val pyStripScroll = HorizontalScrollView(service).apply {
            isHorizontalScrollBarEnabled = false
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
            addView(pyStrip)
        }
        pyFloatRow.addView(pyStripScroll)

        // Strictly partitioned incognito / password badge on the right side of the float row
        val badge = TextView(service).apply {
            textSize = 11f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(0xFF1F1300.toInt())
            setPadding(dp(9, density), dp(3, density), dp(9, density), dp(3, density))
            background = GradientDrawable().apply {
                cornerRadius = 999f * density
                setColor(0xF0F59E0B.toInt())
            }
            elevation = 3f * density
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply {
                marginStart = dp(6, density)
                bottomMargin = dp(3, density)
            }
            visibility = View.GONE
        }
        pyFloatRow.addView(badge)
        pyFloatSlot.addView(pyFloatRow)

        // Dark pill undo bar overlaid inside the fixed 28dp slot (never alters column height!)
        var undoMsgRef: TextView? = null
        val undoFloat = LinearLayout(service).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(12, density), dp(4, density), dp(12, density), dp(4, density))
            background = GradientDrawable().apply {
                cornerRadius = 999f * density
                setColor(0xEB181B20.toInt())
            }
            elevation = 6f * density
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.END or Gravity.CENTER_VERTICAL,
            ).apply {
                marginEnd = dp(10, density)
            }
            val undoMsg = TextView(service).apply {
                text = "已清空待定编码"
                textSize = 12f
                setTextColor(Color.WHITE)
            }
            undoMsgRef = undoMsg
            val undoBtn = TextView(service).apply {
                text = "撤销"
                textSize = 12f
                typeface = Typeface.DEFAULT_BOLD
                setTextColor(0xFF60A5FA.toInt())
                setPadding(dp(10, density), 0, 0, 0)
                setOnClickListener {
                    handleUndoClearClick()
                }
            }
            addView(undoMsg)
            addView(undoBtn)
            visibility = View.GONE
        }
        pyFloatSlot.addView(undoFloat)
        column.addView(pyFloatSlot)

        // 1dp top hairline
        val hairline = View(service).apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                dp(KeyboardCanvasView.HAIRLINE_HEIGHT_DP, density).coerceAtLeast(1),
            )
            setBackgroundColor(if (prefs.darkMode) 0xFF2A303B.toInt() else 0xFFE5E7EB.toInt())
        }
        column.addView(hairline)

        // Single 42dp TopBar
        val topBar = LinearLayout(service).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                dp(
                    if (isLandscape()) KeyboardCanvasView.LANDSCAPE_TOP_BAR_HEIGHT_DP else KeyboardCanvasView.TOP_BAR_HEIGHT_DP,
                    density,
                ),
            )
            setPadding(dp(6, density), 0, dp(6, density), 0)
            setBackgroundColor(if (prefs.darkMode) 0xFF1D212A.toInt() else 0xFFF4F6F8.toInt())
        }

        // Optional inline pinyin pill embedded cleanly inside the 42dp TopBar (INLINE_TOPBAR mode)
        val inlinePyStrip = LinearLayout(service).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(6, density), dp(2, density), dp(6, density), dp(2, density))
        }
        val inlinePyScroll = HorizontalScrollView(service).apply {
            isHorizontalScrollBarEnabled = false
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply {
                marginEnd = dp(6, density)
            }
            addView(inlinePyStrip)
            visibility = View.GONE
        }
        topBar.addView(inlinePyScroll)

        val candScroll = HorizontalScrollView(service).apply {
            isHorizontalScrollBarEnabled = false
            isFillViewport = true
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 1f)
        }
        val candRow = LinearLayout(service).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        candScroll.addView(candRow)
        topBar.addView(candScroll)

        // Right-side 34dp candidate expand / collapse / suffix-close button
        val expandIcon = ImageView(service).apply {
            scaleType = ImageView.ScaleType.FIT_CENTER
            layoutParams = FrameLayout.LayoutParams(dp(18, density), dp(18, density), Gravity.CENTER)
        }
        val expandBtn = FrameLayout(service).apply {
            layoutParams = LinearLayout.LayoutParams(dp(34, density), dp(34, density))
            addView(expandIcon)
            visibility = View.GONE
        }
        topBar.addView(expandBtn)

        column.addView(topBar)

        // Canvas-drawn dual-mode keyboard
        val kbd = KeyboardCanvasView(service).apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
            heightTier = prefs.heightTier
            isLandscapeMode = isLandscape()
            screenHeightDp = screenHeightDp()
            layoutPref = prefs.layout
            sylRailPolicy = prefs.sylRailPolicy
            handMode = prefs.handMode
            isDark = prefs.darkMode
            keyFontScale = prefs.keyFontScale
            showShuangpinHints = extraPrefsStore.showShuangpinHints.value
            onKeyTouchFeedback = { kind -> keyFeedbackController.onKeyFeedback(kind) }
            listener = createKeyboardListener()
            swipeBubbleOverlay = object : SwipeBubbleOverlay {
                override fun showSwipeBubble(text: String, anchorCenterX: Float, anchorTopY: Float) {
                    val bubble = swipeBubbleView ?: return
                    val fallbackTopBar = if (isLandscape()) KeyboardCanvasView.LANDSCAPE_TOP_BAR_HEIGHT_DP else KeyboardCanvasView.TOP_BAR_HEIGHT_DP
                    val kbdTop = keyboardView?.top ?: dp(KeyboardCanvasView.HAIRLINE_HEIGHT_DP + fallbackTopBar, density)
                    val isClearAll = text == "清空全部"
                    bubble.text = text
                    bubble.textSize = if (isClearAll) 13f else 17f
                    val hPad = if (isClearAll) dp(10, density) else dp(6, density)
                    bubble.setPadding(hPad, 0, hPad, 0)
                    (bubble.background as? GradientDrawable)?.setColor(
                        if (isClearAll) 0xFFEF4444.toInt() else 0xFF2B7BF4.toInt(),
                    )
                    bubble.measure(
                        View.MeasureSpec.makeMeasureSpec(0, View.MeasureSpec.UNSPECIFIED),
                        View.MeasureSpec.makeMeasureSpec(dp(36, density), View.MeasureSpec.EXACTLY),
                    )
                    val bw = bubble.measuredWidth.coerceAtLeast(dp(34, density))
                    val maxLeft = (keyboardView?.width ?: bw * 4) - bw - dp(4, density)
                    val targetX = (anchorCenterX - bw * 0.5f).coerceIn(dp(4, density).toFloat(), maxLeft.coerceAtLeast(4).toFloat())
                    bubble.translationX = targetX
                    bubble.translationY = (kbdTop + anchorTopY - dp(42, density)).coerceAtLeast(0f)
                    bubble.visibility = View.VISIBLE
                }

                override fun hideSwipeBubble() {
                    swipeBubbleView?.visibility = View.GONE
                }
            }
        }
        // Equal-height sub-panel host container (above keyboard when AskAI is docked)
        val panelHost = FrameLayout(service).apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                KeyboardCanvasView.keyAreaHeightPx(prefs.heightTier, density, isLandscape(), screenHeightDp()),
            )
            visibility = View.GONE
        }
        column.addView(panelHost)
        column.addView(kbd)
        root.addView(column)

        // Outer floating swipe-up preview bubble (zero clipping above Row 1!)
        val bubble = TextView(service).apply {
            minWidth = dp(34, density)
            height = dp(36, density)
            gravity = Gravity.CENTER
            textSize = 17f
            setTextColor(Color.WHITE)
            background = GradientDrawable().apply {
                cornerRadius = 8f * density
                setColor(0xFF2B7BF4.toInt())
            }
            visibility = View.GONE
            elevation = 8f * density
        }
        root.addView(
            bubble,
            FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                dp(36, density),
                Gravity.TOP or Gravity.START,
            ),
        )

        // 4-bubble full-screen voice overlay (compact fallback in split-screen/short windows)
        val voiceOverlay = VoiceOverlayView(service).apply {
            syncLanguages(prefs)
            onActionSelected = { action ->
                pcmRecorder.stop()
                if (action == com.typeneo.ime.voice.VoiceOrbAction.CANCEL) {
                    voiceController.cancel("ORB_CANCEL")
                } else {
                    val lang = when (action) {
                        com.typeneo.ime.voice.VoiceOrbAction.TRANSLATE_LEFT -> prefStore.prefs.value.voiceLeftLang
                        com.typeneo.ime.voice.VoiceOrbAction.TRANSLATE_RIGHT -> prefStore.prefs.value.voiceRightLang
                        else -> null
                    }
                    when (action) {
                        com.typeneo.ime.voice.VoiceOrbAction.POLISH ->
                            Toast.makeText(service, "正在润色…", Toast.LENGTH_SHORT).show()
                        com.typeneo.ime.voice.VoiceOrbAction.TRANSLATE_LEFT,
                        com.typeneo.ime.voice.VoiceOrbAction.TRANSLATE_RIGHT,
                        -> {
                            val meta = VoiceLanguageMeta.resolve(lang.orEmpty())
                            Toast.makeText(service, "正在译为${meta.plainName}…", Toast.LENGTH_SHORT).show()
                        }
                        else -> Unit
                    }
                    voiceController.finishRecording(action?.toVoicePostActionOrNull(), targetLangCode = lang)
                }
                hideOverlay()
            }
        }
        root.addView(
            voiceOverlay,
            FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT,
            ),
        )

        rootFrame = root
        columnView = column
        hairlineView = hairline
        topBarRow = topBar
        candScrollView = candScroll
        candidateRow = candRow
        candTextViewPool.clear()
        lastRenderedCandFingerprint = null
        lastCandThemeDark = null
        candExpandBtnView = expandBtn
        candExpandIconView = expandIcon
        badgeView = badge
        pyFloatSlotView = pyFloatSlot
        pyFloatRowView = pyFloatRow
        pinyinStripView = pyStrip
        inlinePyScrollView = inlinePyScroll
        inlinePyStripView = inlinePyStrip
        tempSylBarView = tempSylBar
        undoFloatView = undoFloat
        undoMsgView = undoMsgRef
        swipeBubbleView = bubble
        keyboardView = kbd
        subPanelContainer = panelHost
        voiceOverlayView = voiceOverlay
        if (!clipListenerRegistered) {
            systemClipboard.addOnPrimaryClipChangedListener(clipChangedListener)
            clipListenerRegistered = true
        }
        applySubPanelContainerHandMode(prefs.handMode)
        columnView?.alpha = prefs.opacity.coerceIn(0.6f, 1.0f)
        applyOrientationMetrics()
        renderTopBarState(topBarMachine.uiState.value)

        return root
    }

    fun onStartInputView(info: EditorInfo?, restarting: Boolean) {
        // Hard C-2 window focus invariant: IME window must stay FLAG_NOT_FOCUSABLE!
        service.window?.window?.addFlags(WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE)

        currentEditorInfo = info
        cancelPendingAssociation()
        invalidateComposingContextCache()
        val prefs = prefStore.prefs.value
        val policy = policySynthesizer.synthesize(
            editorInfo = info,
            prefs = prefs,
            hostSupportsComposing = true,
        )
        currentPolicy = policy

        val now = SystemClock.elapsedRealtime()
        runCatching { TypeNeoAppGraph.get(service).ensureNeuralRerankLoadedIfEnabled() }
        if (extraPrefsStore.dailyHotwordsEnabled.value &&
            !policy.isPasswordOrPin &&
            !policy.isIncognito &&
            policy.allowPersonalRank
        ) {
            scope.launch(Dispatchers.IO) {
                runCatching {
                    TypeNeoAppGraph.get(service).dailyHotwordsUpdater.refreshIfDue(
                        context = service,
                        incognito = policy.isIncognito,
                    )
                }
            }
        }
        val managed = engineAdapter.resetForNewHostBox(
            policy = policy,
            monotonicTsMs = now,
            hostRerankCallback = hostRerankCallback,
        )
        val askManaged = engineAdapter.resetAskSession(
            policy = policy,
            monotonicTsMs = now,
            askRerankCallback = askRerankCallback,
        )

        val connPort = AndroidInputConnectionPort { service.currentInputConnection }
        editorGuard.attachHost(
            sessionId = managed.sessionId,
            editorInfo = info,
            connection = connPort,
            policy = policy,
        )
        editorGuard.attachAsk(
            sessionId = askManaged.sessionId,
            buffer = askBuffer,
            policy = policy,
        )
        editorGuard.switchTarget(InputTarget.HOST_EDITOR)
        returnToAskOnClose = false
        subPanelHost.closeToActiveKeyboard()
        voiceOverlayView?.hideOverlay()

        topBarMachine.onBoxSwitched()
        topBarMachine.attachSession(InputTarget.HOST_EDITOR, managed.sessionId, managed.session, policy)
        topBarMachine.attachSession(InputTarget.ASK_PANEL, askManaged.sessionId, askManaged.session, policy)
        topBarMachine.switchTarget(InputTarget.HOST_EDITOR)
        invalidateComposingContextCache()
        applyOrientationMetrics()
        renderTopBarState(topBarMachine.uiState.value)

        suffixSuggester.onCommitBoundary()

        val kbd = keyboardView
        if (kbd != null) {
            kbd.shiftController.onBoxSwitched()
            kbd.allowVoice = policy.allowVoice
            kbd.enterLabel = resolveEnterLabel(info)
            kbd.isComposing = false
            kbd.mode = when (policy.defaultKeyboard) {
                DefaultKeyboardKind.EN_26 -> KeyboardMode.EN_26
                DefaultKeyboardKind.NUM_123 -> lastUserMode
                DefaultKeyboardKind.RESTORE_LAST -> lastUserMode
            }
            refreshAutoCaps()
            kbd.invalidate()
        }
        // Table 2.2: NUMBER / PHONE / PIN boxes open the dedicated 123 numpad panel immediately.
        if (policy.defaultKeyboard == DefaultKeyboardKind.NUM_123) {
            topBarMachine.openSubPanelHeader(SubPanelId.NUMPAD_123, panelLabel(SubPanelId.NUMPAD_123))
            showSubPanel(SubPanelId.NUMPAD_123, InputTarget.HOST_EDITOR)
        }
        syncSystemClipboardToStore()
        syncFloatCapsule()
    }

    fun onUpdateSelection(
        oldSelStart: Int,
        oldSelEnd: Int,
        newSelStart: Int,
        newSelEnd: Int,
        candidatesStart: Int,
        candidatesEnd: Int,
    ) {
        editorGuard.onUpdateSelection(
            oldSelStart = oldSelStart,
            oldSelEnd = oldSelEnd,
            newSelStart = newSelStart,
            newSelEnd = newSelEnd,
            candidatesStart = candidatesStart,
            candidatesEnd = candidatesEnd,
        )
        if (topBarMachine.uiState.value.composingPhase != ComposingPhase.IDLE &&
            candidatesStart < 0 &&
            candidatesEnd < 0 &&
            (oldSelStart != newSelStart || oldSelEnd != newSelEnd) &&
            editorGuard.pendingOptimisticCount() == 0
        ) {
            invalidateComposingContextCache()
        }
        if (topBarMachine.uiState.value.mode == TopBarMode.ASSOCIATION) {
            val selectionChanged = oldSelStart != newSelStart || oldSelEnd != newSelEnd
            val hasRangeSelection = newSelStart >= 0 && newSelEnd >= 0 && newSelStart != newSelEnd
            val staleCursorMove = selectionChanged &&
                editorGuard.pendingOptimisticCount() == 0 &&
                (SystemClock.elapsedRealtime() - lastAssocScheduleTsMs) > 400L
            if (hasRangeSelection || staleCursorMove) {
                cancelPendingAssociation()
                topBarMachine.dismissAssociations(editorGuard.currentTarget())
            }
        }
        refreshAutoCaps()
    }

    fun onFinishInputView(finishingInput: Boolean) {
        val now = SystemClock.elapsedRealtime()
        cancelPendingAssociation()
        invalidateComposingContextCache()
        pcmRecorder.stop()
        voiceController.onExternalOrManualEdit(editorGuard.currentTarget(), "FINISH_INPUT_VIEW")
        voiceOverlayView?.hideOverlay()
        returnToAskOnClose = false
        // Keep the standalone meeting floating icon visible across apps after closing the keyboard.
        TypeNeoAppGraph.get(service).syncMeetingFloatCapsule(suppressForSensitiveInput = false)
        subPanelHost.closeToActiveKeyboard()
        topBarMachine.onBoxSwitched()
        editorGuard.detachHost()
        engineAdapter.endAllSessions(now)
        swipeBubbleView?.visibility = View.GONE
    }

    fun onComputeInsets(outInsets: InputMethodService.Insets) {
        if (voiceOverlayView?.isOverlayOpen != true) {
            return
        }
        val root = rootFrame ?: return
        val kbdH = keyboardView?.height?.takeIf { it > 0 }
            ?: dp(prefStore.prefs.value.heightTier.totalHeightDp, service.resources.displayMetrics.density)
        val state = VoiceInsetsHelper.compute(
            windowWidth = root.width,
            windowHeight = root.height,
            keyboardHeight = kbdH,
            overlayOpen = true,
        )
        VoiceInsetsHelper.applyTo(outInsets, state)
    }

    fun onKeyDown(keyCode: Int, event: KeyEvent?): Boolean {
        if (event == null) return false
        val target = editorGuard.currentTarget()

        // Esc closes suffix suggestion bar on physical keyboard
        if (keyCode == KeyEvent.KEYCODE_ESCAPE && suffixSuggester.currentSuggestion != null) {
            topBarMachine.dismissSuffixSuggestion()
            return true
        }

        val kbd = keyboardView
        if (kbd?.mode == KeyboardMode.ZH_14 && keyCode in KeyEvent.KEYCODE_A..KeyEvent.KEYCODE_Z) {
            cancelPendingAssociation()
            val ch = ('a' + (keyCode - KeyEvent.KEYCODE_A)).toString()
            val batch = topBarMachine.onKeyInput(
                key = KeyInput.PhysicalKey(ch, SystemClock.elapsedRealtime().toULong()),
                contextBefore = readContextBeforeCursor(target),
                target = target,
            )
            kbd.isComposing = batch != null && (batch.activeDisplayPath.isNotEmpty() || batch.hasOddTailKey || batch.items.isNotEmpty())
            if (target == InputTarget.ASK_PANEL) askController?.syncBufferSnapshot()
            return true
        }

        return when (keyCode) {
            KeyEvent.KEYCODE_SPACE -> {
                cancelPendingAssociation()
                val curState = topBarMachine.uiState.value
                if (curState.composingPhase != ComposingPhase.IDLE) {
                    val committedText = curState.defaultCandidateId?.let { id ->
                        curState.candidates.firstOrNull { it.candidateId.toLong() == id }?.text
                    }
                    val ok = topBarMachine.submitIntent(PendingIntentKind.SPACE_COMMIT, target = target)
                    invalidateComposingContextCache()
                    if (target == InputTarget.ASK_PANEL) askController?.syncBufferSnapshot()
                    if (ok &&
                        keyboardView?.mode == KeyboardMode.ZH_14 &&
                        topBarMachine.uiState.value.composingPhase == ComposingPhase.IDLE
                    ) {
                        scheduleAssociationRefresh(target, committedText)
                    }
                    true
                } else {
                    topBarMachine.dismissAssociations(target)
                    false
                }
            }

            KeyEvent.KEYCODE_DEL -> {
                cancelPendingAssociation()
                invalidateComposingContextCache()
                if (topBarMachine.onBackspaceKeyInComposing(target = target)) {
                    if (target == InputTarget.ASK_PANEL) askController?.syncBufferSnapshot()
                    true
                } else {
                    false
                }
            }

            else -> false
        }
    }

    fun onDestroy() {
        // End ONLY this IME service's sessions; never close the shared TypeNeoAppGraph singleton rustCore!
        cancelPendingAssociation()
        invalidateComposingContextCache()
        candTextViewPool.clear()
        lastRenderedCandFingerprint = null
        lastCandThemeDark = null
        if (clipListenerRegistered) {
            systemClipboard.removeOnPrimaryClipChangedListener(clipChangedListener)
            clipListenerRegistered = false
        }
        if (keyFeedbackDriverInitialized) {
            runCatching { keyFeedbackDriver.release() }
        }
        engineAdapter.endAllSessions(SystemClock.elapsedRealtime())
        scope.cancel()
    }

    private fun createKeyboardListener(): KeyboardEventListener = object : KeyboardEventListener {
        override fun onSoftKeyDown() {
            topBarMachine.onActionDown(editorGuard.currentTarget())
        }

        override fun onSoftKeyUpOrCancel() {
            topBarMachine.onActionUpOrCancel(editorGuard.currentTarget())
        }

        override fun onZh14LetterKey(keyId: String, normX: Float, normY: Float) {
            cancelPendingAssociation()
            val target = editorGuard.currentTarget()
            val key = KeyInput.SoftKeyTouch(keyId, normX, normY, SystemClock.elapsedRealtime().toULong())
            val batch = topBarMachine.onKeyInput(
                key = key,
                contextBefore = readContextBeforeCursor(target),
                target = target,
            )
            keyboardView?.isComposing = batch != null && (batch.activeDisplayPath.isNotEmpty() || batch.hasOddTailKey || batch.items.isNotEmpty())
            if (target == InputTarget.ASK_PANEL) askController?.syncBufferSnapshot()
        }

        override fun onEn26LetterKey(ch: String) {
            val target = editorGuard.currentTarget()
            topBarMachine.clearUndoState(target)
            editorGuard.commitText(target, ch, 1)
            if (target == InputTarget.ASK_PANEL) {
                askController?.syncBufferSnapshot()
            } else {
                evaluateSuffixAfterInput(ch)
                refreshAutoCaps()
            }
        }

        override fun onPunctuationKey(text: String) {
            cancelPendingAssociation()
            val target = editorGuard.currentTarget()
            val curState = topBarMachine.uiState.value
            if (curState.composingPhase != ComposingPhase.IDLE &&
                keyboardView?.mode == KeyboardMode.ZH_14
            ) {
                val quickPickIdx = when (text) {
                    "，" -> 1
                    "。" -> 2
                    else -> -1
                }
                if (quickPickIdx >= 0) {
                    val pickedText = curState.candidates.getOrNull(quickPickIdx)?.text
                    val outcome = topBarMachine.commitCandidateAtIndex(quickPickIdx, target)
                    if (outcome != null) {
                        invalidateComposingContextCache()
                        if (target == InputTarget.ASK_PANEL) {
                            askController?.syncBufferSnapshot()
                        } else {
                            refreshAutoCaps()
                        }
                        if (outcome.result == WriteResult.COMMITTED &&
                            topBarMachine.uiState.value.composingPhase == ComposingPhase.IDLE
                        ) {
                            scheduleAssociationRefresh(target, pickedText)
                        }
                        return
                    }
                }
            }
            topBarMachine.submitIntent(PendingIntentKind.PUNCTUATION_AFTER_COMMIT, payload = text, target = target)
            invalidateComposingContextCache()
            if (target == InputTarget.ASK_PANEL) {
                askController?.syncBufferSnapshot()
            } else {
                evaluateSuffixAfterInput(text)
                refreshAutoCaps()
            }
        }

        override fun onSwipeUpSymbol(symbol: String) {
            cancelPendingAssociation()
            val target = editorGuard.currentTarget()
            topBarMachine.submitIntent(PendingIntentKind.SWIPE_UP_SYMBOL_AFTER_COMMIT, payload = symbol, target = target)
            invalidateComposingContextCache()
            if (target == InputTarget.ASK_PANEL) {
                askController?.syncBufferSnapshot()
            } else {
                evaluateSuffixAfterInput(symbol)
                refreshAutoCaps()
            }
        }

        override fun onSpaceTap() {
            cancelPendingAssociation()
            val target = editorGuard.currentTarget()
            val curState = topBarMachine.uiState.value
            val wasComposing = curState.composingPhase != ComposingPhase.IDLE
            val defaultText = if (wasComposing) {
                curState.defaultCandidateId?.let { id ->
                    curState.candidates.firstOrNull { it.candidateId.toLong() == id }?.text
                }
            } else {
                null
            }
            val ok = topBarMachine.submitIntent(PendingIntentKind.SPACE_COMMIT, target = target)
            invalidateComposingContextCache()
            if (target == InputTarget.ASK_PANEL) {
                askController?.syncBufferSnapshot()
            } else {
                refreshAutoCaps()
            }
            if (wasComposing && ok &&
                keyboardView?.mode == KeyboardMode.ZH_14 &&
                topBarMachine.uiState.value.composingPhase == ComposingPhase.IDLE
            ) {
                scheduleAssociationRefresh(target, defaultText)
            }
        }

        override fun onSpaceCursorSwipe(deltaSteps: Int) {
            cancelPendingAssociation()
            invalidateComposingContextCache()
            val target = editorGuard.currentTarget()
            topBarMachine.dismissAssociations(target)
            editorGuard.moveCursorByGraphemes(target, deltaSteps, extendSelection = false)
            if (target == InputTarget.ASK_PANEL) {
                askController?.syncBufferSnapshot()
            } else {
                refreshAutoCaps()
            }
        }

        override fun onVoiceStart() {
            startVoiceInputWithPreflight(forAskPanel = false)
        }

        override fun onVoiceMove(rawX: Float, rawY: Float) {
            val kbd = keyboardView ?: return
            val overlay = voiceOverlayView ?: return
            if (!overlay.isOverlayOpen || overlay.width == 0 || overlay.height == 0) return
            val kbdLoc = IntArray(2)
            val ovLoc = IntArray(2)
            kbd.getLocationInWindow(kbdLoc)
            overlay.getLocationInWindow(ovLoc)
            overlay.handlePointerMove(rawX + (kbdLoc[0] - ovLoc[0]), rawY + (kbdLoc[1] - ovLoc[1]))
        }

        override fun onVoiceEnd(cancelled: Boolean) {
            val overlay = voiceOverlayView ?: return
            if (!overlay.isOverlayOpen) return
            val selected = if (cancelled) {
                overlay.handlePointerCancel()
            } else {
                overlay.activeAction
            }
            Log.i("TypeNeo", "onVoiceEnd cancelled=$cancelled selected=$selected")
            pcmRecorder.stop()
            if (cancelled || selected == com.typeneo.ime.voice.VoiceOrbAction.CANCEL) {
                voiceController.cancel("VOICE_END_CANCEL")
            } else {
                val lang = when (selected) {
                    com.typeneo.ime.voice.VoiceOrbAction.TRANSLATE_LEFT -> prefStore.prefs.value.voiceLeftLang
                    com.typeneo.ime.voice.VoiceOrbAction.TRANSLATE_RIGHT -> prefStore.prefs.value.voiceRightLang
                    else -> null
                }
                when (selected) {
                    com.typeneo.ime.voice.VoiceOrbAction.POLISH ->
                        Toast.makeText(service, "正在润色…", Toast.LENGTH_SHORT).show()
                    com.typeneo.ime.voice.VoiceOrbAction.TRANSLATE_LEFT,
                    com.typeneo.ime.voice.VoiceOrbAction.TRANSLATE_RIGHT,
                    -> {
                        val meta = VoiceLanguageMeta.resolve(lang.orEmpty())
                        Toast.makeText(service, "正在译为${meta.plainName}…", Toast.LENGTH_SHORT).show()
                    }
                    else -> Unit
                }
                voiceController.finishRecording(selected?.toVoicePostActionOrNull(), targetLangCode = lang)
            }
            overlay.hideOverlay()
        }

        override fun onBackspaceTap() {
            cancelPendingAssociation()
            invalidateComposingContextCache()
            val target = editorGuard.currentTarget()
            if (!topBarMachine.onBackspaceKeyInComposing(target = target)) {
                topBarMachine.clearUndoState(target)
                editorGuard.deleteGraphemesBefore(target, GraphemeCount(1))
                if (target == InputTarget.ASK_PANEL) {
                    askController?.syncBufferSnapshot()
                } else {
                    val sg = suffixSuggester.onBackspace(
                        policy = currentPolicy,
                        isEmailBox = isEmailBox(currentEditorInfo),
                        isUriBox = isUriBox(currentEditorInfo),
                        readBeforeCursor = { max -> editorGuard.getTextBeforeCursor(target, max) },
                    )
                    topBarMachine.updateSuffixSuggestion(sg)
                    refreshAutoCaps()
                }
            } else if (target == InputTarget.ASK_PANEL) {
                askController?.syncBufferSnapshot()
            }
        }

        override fun onBackspaceClearComposing() {
            cancelPendingAssociation()
            invalidateComposingContextCache()
            val target = editorGuard.currentTarget()
            topBarMachine.onClearComposingWithSnapshot(target = target)
            keyboardView?.isComposing = false
            if (target == InputTarget.ASK_PANEL) askController?.syncBufferSnapshot()
        }

        override fun onBackspaceUndoClear() {
            handleUndoClearClick()
        }

        override fun onIdleLeftSwipeBlocked() {
            Toast.makeText(service, "无待定编码（左滑不会误删草稿）", Toast.LENGTH_SHORT).show()
        }

        override fun onBackspaceClearAllHostText() {
            cancelPendingAssociation()
            invalidateComposingContextCache()
            val target = editorGuard.currentTarget()
            topBarMachine.dismissAssociations(target)
            val snapId = topBarMachine.onClearComposingWithSnapshot(target = target)
            keyboardView?.isComposing = false
            val cleared = editorGuard.clearAllTextWithSnapshot(target)
            topBarMachine.onClearAllEditorText(
                target = target,
                clearedText = cleared?.text,
                cursorOffset = cleared?.cursorOffset ?: 0,
                composingSnapshotId = snapId,
            )
            if (target == InputTarget.ASK_PANEL) {
                askController?.syncBufferSnapshot()
            } else {
                refreshAutoCaps()
            }
            if (cleared == null && snapId == null) {
                Toast.makeText(service, "已清空输入框", Toast.LENGTH_SHORT).show()
            }
        }

        override fun onToggleLanguage() {
            cancelPendingAssociation()
            invalidateComposingContextCache()
            val kbd = keyboardView ?: return
            val target = editorGuard.currentTarget()
            topBarMachine.dismissAssociations(target)
            if (kbd.mode == KeyboardMode.ZH_14) {
                topBarMachine.submitIntent(PendingIntentKind.SWITCH_TO_EN, target = target)
            } else {
                kbd.mode = KeyboardMode.ZH_14
                lastUserMode = KeyboardMode.ZH_14
            }
        }

        override fun onOpenSubPanel(panelId: SubPanelId) {
            cancelPendingAssociation()
            topBarMachine.submitIntent(
                PendingIntentKind.SWITCH_SUB_PANEL,
                targetPanel = panelId,
                target = editorGuard.currentTarget(),
            )
        }

        override fun onEnterOrResetKey() {
            cancelPendingAssociation()
            invalidateComposingContextCache()
            val target = editorGuard.currentTarget()
            if (topBarMachine.uiState.value.composingPhase != com.typeneo.ime.topbar.ComposingPhase.IDLE) {
                topBarMachine.onClearComposingWithSnapshot(target = target)
                keyboardView?.isComposing = false
                if (target == InputTarget.ASK_PANEL) askController?.syncBufferSnapshot()
            } else if (target == InputTarget.ASK_PANEL) {
                askController?.sendPrompt()
            } else {
                topBarMachine.submitIntent(PendingIntentKind.ENTER_ACTION, target = target)
            }
        }

        override fun onEnterSwipeLeftNewline() {
            cancelPendingAssociation()
            invalidateComposingContextCache()
            val target = editorGuard.currentTarget()
            topBarMachine.clearUndoState(target)
            if (topBarMachine.uiState.value.composingPhase != ComposingPhase.IDLE) {
                if (topBarMachine.uiState.value.defaultCandidateId != null) {
                    topBarMachine.submitIntent(PendingIntentKind.SPACE_COMMIT, target = target)
                } else {
                    editorGuard.finishComposingText(target)
                }
                keyboardView?.isComposing = topBarMachine.uiState.value.composingPhase != ComposingPhase.IDLE
            }
            editorGuard.commitText(target, "\n", 1)
            if (target == InputTarget.ASK_PANEL) {
                askController?.syncBufferSnapshot()
            }
        }

        override fun onEnterSwipeUpSend() {
            cancelPendingAssociation()
            invalidateComposingContextCache()
            val target = editorGuard.currentTarget()
            topBarMachine.clearUndoState(target)
            if (target == InputTarget.ASK_PANEL) {
                if (topBarMachine.uiState.value.composingPhase != ComposingPhase.IDLE) {
                    if (topBarMachine.uiState.value.defaultCandidateId != null) {
                        topBarMachine.submitIntent(PendingIntentKind.SPACE_COMMIT, target = target)
                    } else {
                        editorGuard.finishComposingText(target)
                    }
                    keyboardView?.isComposing = topBarMachine.uiState.value.composingPhase != ComposingPhase.IDLE
                    askController?.syncBufferSnapshot()
                }
                askController?.sendPrompt()
                return
            }
            if (topBarMachine.uiState.value.composingPhase != ComposingPhase.IDLE) {
                if (topBarMachine.uiState.value.defaultCandidateId != null) {
                    topBarMachine.submitIntent(PendingIntentKind.SPACE_COMMIT, target = target)
                } else {
                    editorGuard.finishComposingText(target)
                }
                keyboardView?.isComposing = topBarMachine.uiState.value.composingPhase != ComposingPhase.IDLE
            }
            if (editorGuard.performEditorAction(target, EditorInfo.IME_ACTION_SEND)) {
                return
            }
            val declared = currentEditorInfo?.imeOptions?.and(EditorInfo.IME_MASK_ACTION)
                ?: EditorInfo.IME_ACTION_UNSPECIFIED
            if ((declared == EditorInfo.IME_ACTION_GO ||
                    declared == EditorInfo.IME_ACTION_SEARCH ||
                    declared == EditorInfo.IME_ACTION_DONE) &&
                editorGuard.performEditorAction(target, declared)
            ) {
                return
            }
            editorGuard.sendEnterKeyEvent(target)
        }

        override fun onSyllableRailSelected(code: String) {
            val ui = topBarMachine.uiState.value
            val slot = ui.activeSyllableSlot ?: return
            val target = editorGuard.currentTarget()
            val alreadyLocked = ui.activeSyllableOptions.firstOrNull { it.code == code }?.isLocked == true
            if (alreadyLocked) {
                topBarMachine.onUnlockSlot(slot, target = target)
            } else {
                topBarMachine.onLockSyllable(slot, code, target = target)
            }
        }

        override fun onShiftStateChanged(state: EnShiftState) {
            keyboardView?.invalidate()
        }
    }

    private fun evaluateSuffixAfterInput(justTyped: String) {
        val target = editorGuard.currentTarget()
        val isComposing = topBarMachine.uiState.value.composingPhase != com.typeneo.ime.topbar.ComposingPhase.IDLE
        val sg = suffixSuggester.evaluateOnInput(
            policy = currentPolicy,
            isEmailBox = isEmailBox(currentEditorInfo),
            isUriBox = isUriBox(currentEditorInfo),
            isComposing = isComposing,
            isVoiceActive = false,
            justTyped = justTyped,
            readBeforeCursor = { max -> editorGuard.getTextBeforeCursor(target, max) },
        )
        topBarMachine.updateSuffixSuggestion(sg)
    }

    private fun refreshAutoCaps() {
        val kbd = keyboardView ?: return
        if (kbd.mode != KeyboardMode.EN_26) return
        val caps = editorGuard.getCursorCapsMode(editorGuard.currentTarget())
        kbd.shiftController.applyAutoCaps(currentPolicy, caps)
        kbd.invalidate()
    }

    private fun applyPrefs(prefs: TypeNeoPrefs) {
        val policy = policySynthesizer.synthesize(
            editorInfo = currentEditorInfo,
            prefs = prefs,
            hostSupportsComposing = true,
        )
        currentPolicy = policy
        editorGuard.updatePolicy(InputTarget.HOST_EDITOR, policy)
        editorGuard.updatePolicy(InputTarget.ASK_PANEL, policy)
        engineAdapter.updatePolicy(InputTarget.HOST_EDITOR, policy)
        engineAdapter.updatePolicy(InputTarget.ASK_PANEL, policy)
        topBarMachine.updatePolicy(InputTarget.HOST_EDITOR, policy)
        topBarMachine.updatePolicy(InputTarget.ASK_PANEL, policy)
        syncFloatCapsule()

        keyboardView?.apply {
            heightTier = prefs.heightTier
            isLandscapeMode = isLandscape()
            screenHeightDp = screenHeightDp()
            layoutPref = prefs.layout
            sylRailPolicy = prefs.sylRailPolicy
            handMode = prefs.handMode
            isDark = prefs.darkMode
            keyFontScale = prefs.keyFontScale
            allowVoice = policy.allowVoice
        }
        columnView?.alpha = prefs.opacity.coerceIn(0.6f, 1.0f)
        applySubPanelContainerHandMode(prefs.handMode)
        applyOrientationMetrics()
        applySubPanelHeight(activeSubPanel)
        val isDark = prefs.darkMode
        columnView?.setBackgroundColor(if (isDark) 0xFF161920.toInt() else 0xFFEBEEF2.toInt())
        hairlineView?.setBackgroundColor(if (isDark) 0xFF2A303B.toInt() else 0xFFE5E7EB.toInt())
        topBarRow?.setBackgroundColor(if (isDark) 0xFF1D212A.toInt() else 0xFFF4F6F8.toInt())
        voiceOverlayView?.syncLanguages(prefs)
        activeQuickMenuView?.updateTokens(currentThemeTokens())
        activeQuickSubView?.render()
        renderTopBarState(topBarMachine.uiState.value)
    }

    private fun currentThemeTokens(): ThemeTokens {
        val p = prefStore.prefs.value
        return ThemeTokens(
            isDark = p.darkMode,
            keyboardHeightDp = p.heightTier.totalHeightDp,
            askExpandedMaxHeightDp = 448,
            opacity = p.opacity,
            keyFontScale = p.keyFontScale,
        )
    }

    private fun showSubPanel(panelId: SubPanelId, originatingTarget: InputTarget) {
        val host = subPanelContainer ?: return
        val tokens = currentThemeTokens()
        val view: View = when (panelId) {
            SubPanelId.CANDIDATE_EXPANDED -> {
                val showRail = prefStore.prefs.value.sylRailPolicy != SylRailPolicy.HIDDEN
                val exp = CandidateExpandedPanelView(
                    context = service,
                    tokens = tokens,
                    showSyllableRail = showRail,
                    onSyllableClick = { slot, code, wasLocked ->
                        val activeTarget = editorGuard.currentTarget()
                        if (wasLocked) {
                            topBarMachine.onUnlockSlot(slot, target = activeTarget)
                        } else {
                            topBarMachine.onLockSyllable(slot, code, target = activeTarget)
                        }
                    },
                    onUnlockClick = { slot ->
                        topBarMachine.onUnlockSlot(slot, target = editorGuard.currentTarget())
                    },
                    onCandidateClick = { candId ->
                        val activeTarget = editorGuard.currentTarget()
                        val clickedText = topBarMachine.uiState.value.candidates
                            .firstOrNull { it.candidateId.toLong() == candId }?.text
                        val outcome = topBarMachine.onCandidateClicked(candId, target = activeTarget)
                        invalidateComposingContextCache()
                        if (outcome?.result == WriteResult.COMMITTED &&
                            keyboardView?.mode == KeyboardMode.ZH_14 &&
                            topBarMachine.uiState.value.composingPhase == ComposingPhase.IDLE
                        ) {
                            scheduleAssociationRefresh(activeTarget, clickedText)
                        }
                    },
                )
                exp.update(topBarMachine.uiState.value, tokens, showRail)
                candidateExpandedView = exp
                exp
            }

            SubPanelId.NUMPAD_123 -> Numpad123PanelView(
                service,
                Numpad123Controller(originatingTarget, editorGuard, subPanelHost),
                tokens,
            )

            SubPanelId.SYMBOLS -> SymbolsPanelView(
                service,
                SymbolsPanelController(originatingTarget, editorGuard, subPanelHost, extraPrefsStore.recentSymbolStore),
                tokens,
            )

            SubPanelId.EMOJI -> EmojiPanelView(
                service,
                EmojiPanelController(originatingTarget, editorGuard, subPanelHost),
                tokens,
            )

            SubPanelId.CURSOR_EDIT -> CursorPanelView(
                service,
                CursorPanelController(
                    originatingTarget = originatingTarget,
                    dispatcher = editorGuard,
                    clipboardStore = clipboardStore,
                    systemClipboard = systemClipboard,
                    subPanelHost = subPanelHost,
                    selectAllHandler = { t -> editorGuard.selectAll(t) },
                    copyActionHandler = { t -> editorGuard.performContextCopy(t) },
                    cutActionHandler = { t -> editorGuard.performContextCut(t) },
                    moveToBoundaryHandler = { t, toEnd, extend -> editorGuard.moveCursorToBoundary(t, toEnd, extend) },
                    moveVerticalHandler = { t, down, extend -> editorGuard.moveCursorVertically(t, down, extend) },
                    sensitiveDetector = { text -> privacySanitizer.sanitize(text, optionalRedactionRules()).redactions.isNotEmpty() },
                ),
                tokens,
            )

            SubPanelId.CLIPBOARD -> {
                syncSystemClipboardToStore()
                ClipboardPanelView(
                    context = service,
                    controller = ClipboardPanelController(
                        originatingTarget = originatingTarget,
                        dispatcher = editorGuard,
                        clipboardStore = clipboardStore,
                        subPanelHost = subPanelHost,
                        onLaunchBigBang = { text, target ->
                            showBigBangPanel(text, target)
                        },
                        phraseStore = phraseStore,
                    ),
                    tokens = tokens,
                    onSyncSystemClipboard = { syncSystemClipboardToStore(forceShowToast = true) },
                    systemClipboardProvider = { systemClipboard.getText() },
                    currentInputTextProvider = { readCurrentInputTextForPhrase(originatingTarget) },
                    onOpenPhraseEditor = { openSettingsSection("phrases") },
                ).also { activeClipboardView = it }
            }

            SubPanelId.BIG_BANG -> {
                val resolved = resolveBigBangSourceText(originatingTarget)
                showBigBangPanel(resolved, originatingTarget)
                return
            }

            SubPanelId.QUICK_MENU -> QuickMenuPanelView(
                service,
                createQuickMenuController(originatingTarget),
                tokens,
            ).also {
                activeQuickMenuView = it
                activeQuickSubView = null
            }

            SubPanelId.QUICK_SUB -> {
                val subId = activeQuickSubId ?: QuickMenuItemId.SIZE
                val ctrl = createQuickMenuController(originatingTarget)
                QuickSubPanelView(
                    context = service,
                    itemId = subId,
                    controller = ctrl,
                    tokens = tokens,
                    activeThinkLabelProvider = {
                        val binding = byokGateway.getBinding(AiScene.THINK_REWRITE_ASK)
                        if (binding is RouteBinding.Provider) {
                            byokGateway.listProviders().firstOrNull { it.id == binding.providerId }?.name ?: binding.providerId
                        } else {
                            "未配置"
                        }
                    },
                    configuredByokProviders = {
                        val activeThink = (byokGateway.getBinding(AiScene.THINK_REWRITE_ASK) as? RouteBinding.Provider)?.providerId
                        byokGateway.listProviders()
                            .filter { !it.credRef.isNullOrBlank() }
                            .map { p ->
                                QuickByokProviderOption(
                                    id = p.id,
                                    name = p.name,
                                    modelId = p.chatModelId,
                                    isActiveThink = p.id == activeThink,
                                )
                            }
                    },
                    onSelectThinkProvider = { providerId ->
                        byokGateway.bindScene(AiScene.THINK_REWRITE_ASK, RouteBinding.Provider(providerId))
                        Toast.makeText(service, "已切换 AI 推理供应商", Toast.LENGTH_SHORT).show()
                    },
                    onOpenByokSettings = { openSettingsRoute(SettingsViewRoute.BYOK_GATEWAY) },
                    systemClipboardProvider = { systemClipboard.getText() },
                    currentInputTextProvider = { readCurrentInputTextForPhrase(originatingTarget) },
                    soundVolumeProvider = { extraPrefsStore.soundVolume.value },
                    onSoundVolumeChanged = { extraPrefsStore.setSoundVolume(it) },
                    hapticStrengthProvider = { extraPrefsStore.hapticStrength.value },
                    onHapticStrengthChanged = { extraPrefsStore.setHapticStrength(it) },
                ).also {
                    activeQuickSubView = it
                    activeQuickMenuView = null
                }
            }

            SubPanelId.REWRITE -> {
                val ctrl = RewritePanelController(
                    originatingTarget = originatingTarget,
                    dispatcher = editorGuard,
                    aiClient = aiTextClient,
                    contextProvider = contextProvider,
                    sanitizer = privacySanitizer,
                    systemClipboard = systemClipboard,
                    clipboardStore = clipboardStore,
                    subPanelHost = subPanelHost,
                    selectRangeHandler = { t, s, e -> editorGuard.setSelection(t, s, e) },
                    styleStore = rewriteStyleStore,
                    onStateChanged = { st -> scope.launch { activeRewriteView?.render(st) } },
                )
                ctrl.open()
                RewritePanelView(
                    context = service,
                    controller = ctrl,
                    tokens = tokens,
                    onOpenByokSettings = { openSettingsRoute(SettingsViewRoute.BYOK_GATEWAY) },
                    onReadClipboardText = { systemClipboard.getText() },
                    onOpenStyleSettings = { openSettingsSection("rewrite_styles") },
                ).also { activeRewriteView = it }
            }

            SubPanelId.ASK_AI -> {
                val ctrl = askController ?: AskAiPanelController(
                    dispatcher = editorGuard,
                    askBuffer = askBuffer,
                    aiClient = aiTextClient,
                    contextProvider = contextProvider,
                    sanitizer = privacySanitizer,
                    systemClipboard = systemClipboard,
                    clipboardStore = clipboardStore,
                    subPanelHost = subPanelHost,
                    onBatchRecomputeRequested = { target, _ ->
                        invalidateComposingContextCache()
                        topBarMachine.switchTarget(target)
                        topBarMachine.redecode(target)
                    },
                    onTargetChanged = { nextTarget ->
                        invalidateComposingContextCache()
                        editorGuard.switchTarget(nextTarget)
                        topBarMachine.switchTarget(nextTarget)
                    },
                    onStateChanged = { st -> scope.launch { activeAskView?.render(st) } },
                ).also { askController = it }
                val askView = AskAiPanelView(
                    context = service,
                    controller = ctrl,
                    tokens = tokens,
                    byokConfiguredProvider = { byokGateway.getBinding(AiScene.THINK_REWRITE_ASK) != RouteBinding.Unconfigured },
                    onOpenByokSettings = { openSettingsRoute(SettingsViewRoute.BYOK_GATEWAY) },
                    onVoiceClick = {
                        startVoiceInputWithPreflight(forAskPanel = true)
                    },
                ).also { activeAskView = it }
                ctrl.open()
                openAskHeader(ctrl)
                askView.render(ctrl.uiState)
                askView
            }

            else -> return
        }

        if (panelId != SubPanelId.ASK_AI &&
            originatingTarget == InputTarget.ASK_PANEL &&
            askController?.uiState?.isOpen == true
        ) {
            returnToAskOnClose = true
        }
        activeSubPanel = panelId
        if (panelId != SubPanelId.CLIPBOARD) activeClipboardView = null
        if (panelId != SubPanelId.REWRITE) activeRewriteView = null
        if (panelId != SubPanelId.ASK_AI) activeAskView = null
        if (panelId != SubPanelId.QUICK_MENU) activeQuickMenuView = null
        if (panelId != SubPanelId.QUICK_SUB) activeQuickSubView = null

        applySubPanelContainerHandMode(prefStore.prefs.value.handMode)
        applySubPanelHeight(panelId)
        host.removeAllViews()
        host.addView(
            view,
            FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT,
            ),
        )
        host.visibility = View.VISIBLE
        keyboardView?.visibility = when (panelId) {
            SubPanelId.ASK_AI -> if (askController?.uiState?.isKeyboardDocked == true) View.VISIBLE else View.GONE
            else -> View.GONE
        }
    }

    private fun showBigBangPanel(sourceText: String, target: InputTarget) {
        val host = subPanelContainer ?: return
        val tokens = currentThemeTokens()
        val ctrl = BigBangSelectionController(target, sourceText)
        val view = BigBangPanelView(service, ctrl, editorGuard, clipboardStore, systemClipboard, subPanelHost, tokens)
        if (target == InputTarget.ASK_PANEL && askController?.uiState?.isOpen == true) {
            returnToAskOnClose = true
        }
        activeSubPanel = SubPanelId.BIG_BANG
        activeClipboardView = null
        activeRewriteView = null
        activeAskView = null
        activeQuickMenuView = null
        activeQuickSubView = null
        applySubPanelContainerHandMode(prefStore.prefs.value.handMode)
        applySubPanelHeight(SubPanelId.BIG_BANG)
        host.removeAllViews()
        host.addView(
            view,
            FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT,
            ),
        )
        host.visibility = View.VISIBLE
        keyboardView?.visibility = View.GONE
        topBarMachine.openSubPanelHeader(SubPanelId.BIG_BANG, panelLabel(SubPanelId.BIG_BANG))
    }

    private fun renderTopBarState(
        state: TopBarUiState,
        config: Configuration = service.resources.configuration,
    ) {
        val candRow = candidateRow ?: return
        val badge = badgeView ?: return
        val pyFloatRow = pyFloatRowView ?: return
        val pyStrip = pinyinStripView ?: return
        val tempBar = tempSylBarView ?: return
        val undoFloat = undoFloatView ?: return
        val expandBtn = candExpandBtnView
        val expandIcon = candExpandIconView
        val density = service.resources.displayMetrics.density
        val prefs = prefStore.prefs.value
        val isDark = prefs.darkMode

        val textColor = if (isDark) 0xFFF2F4F8.toInt() else 0xFF1A1D22.toInt()
        val subColor = if (isDark) 0xFF7E8796.toInt() else 0xFF88909C.toInt()
        val accentColor = if (isDark) 0xFF4C94FF.toInt() else 0xFF2B7BF4.toInt()
        val accentSoftColor = if (isDark) 0x2E4C94FF else 0x1F2B7BF4
        val barBgColor = if (isDark) 0xFF1D212A.toInt() else 0xFFF4F6F8.toInt()
        val borderColor = if (isDark) 0xFF2A303B.toInt() else 0xFFE5E7EB.toInt()
        val surfaceColor = if (isDark) 0xFF2B303C.toInt() else 0xFFFFFFFF.toInt()
        val chipBgColor = if (isDark) 0xFF161920.toInt() else 0xFFEBEEF2.toInt()

        columnView?.setBackgroundColor(chipBgColor)
        hairlineView?.setBackgroundColor(borderColor)
        topBarRow?.setBackgroundColor(barBgColor)

        keyboardView?.isComposing = state.composingPhase != com.typeneo.ime.topbar.ComposingPhase.IDLE
        keyboardView?.syllableOptions = state.activeSyllableOptions

        // Sync expanded candidate panel state in-place or auto-close when composing empties
        if (activeSubPanel == SubPanelId.CANDIDATE_EXPANDED) {
            if (state.activePanel != SubPanelId.CANDIDATE_EXPANDED) {
                subPanelHost.closeToActiveKeyboard()
                // DO NOT return early: fall through so candRow, pyStrip, inlinePyScroll, and
                // the default 7-icon TopBar are cleared and redrawn immediately!
            } else {
                candidateExpandedView?.update(
                    state,
                    currentThemeTokens(),
                    prefs.sylRailPolicy != SylRailPolicy.HIDDEN,
                )
            }
        }

        // Partitioned incognito / password badge
        if (state.badgeText != null) {
            badge.text = state.badgeText
            badge.visibility = View.VISIBLE
        } else {
            badge.visibility = View.GONE
        }

        // Right-side candidate expand / collapse / suffix-close button
        if (expandBtn != null && expandIcon != null) {
            when (state.mode) {
                TopBarMode.CANDIDATE -> {
                    val isExp = state.activePanel == SubPanelId.CANDIDATE_EXPANDED
                    expandBtn.visibility = View.VISIBLE
                    expandBtn.contentDescription = if (isExp) "收起候选" else "展开候选"
                    expandIcon.setImageDrawable(
                        TopBarIconDrawable(if (isExp) "expand_down" else "expand_right", subColor, density),
                    )
                    expandBtn.setOnClickListener {
                        if (activeSubPanel == SubPanelId.CANDIDATE_EXPANDED) {
                            subPanelHost.closeToActiveKeyboard()
                        } else {
                            topBarMachine.openSubPanelHeader(SubPanelId.CANDIDATE_EXPANDED, "全部候选")
                            subPanelHost.openPanel(SubPanelId.CANDIDATE_EXPANDED, preserveTarget = true)
                        }
                    }
                }

                TopBarMode.SUFFIX_SUGGEST -> {
                    expandBtn.visibility = View.VISIBLE
                    expandBtn.contentDescription = "关闭联想"
                    expandIcon.setImageDrawable(TopBarIconDrawable("close_x", subColor, density))
                    expandBtn.setOnClickListener {
                        topBarMachine.dismissSuffixSuggestion()
                    }
                }

                TopBarMode.ASSOCIATION -> {
                    expandBtn.visibility = View.VISIBLE
                    expandBtn.contentDescription = "关闭联想"
                    expandIcon.setImageDrawable(TopBarIconDrawable("close_x", subColor, density))
                    expandBtn.setOnClickListener {
                        cancelPendingAssociation()
                        topBarMachine.dismissAssociations(editorGuard.currentTarget())
                    }
                }

                else -> {
                    expandBtn.visibility = View.GONE
                    expandBtn.setOnClickListener(null)
                }
            }
        }

        val barStyle = extraPrefsStore.pinyinBarStyle.value
        val forceInline = isLandscape(config)
        val useInlineBar = forceInline || barStyle == com.typeneo.settings.PinyinBarStyle.INLINE_TOPBAR

        // TopBar single-row content
        if (lastCandThemeDark != isDark) {
            lastRenderedCandFingerprint = null
            lastCandThemeDark = isDark
        }
        if (state.mode == TopBarMode.CANDIDATE) {
            val candFp = computeTopBarCandidateFingerprint(state, isDark)
            if (candFp != lastRenderedCandFingerprint) {
                if (lastRenderedCandFingerprint == null) {
                    candRow.removeAllViews()
                }
                val visibleCount = candFp?.visibleItems?.size ?: 0
                val padH = dp(10, density)
                val padV = dp(4, density)
                for (i in 0 until visibleCount) {
                    val cand = state.candidates[i]
                    val isDefault = cand.candidateId.toLong() == state.defaultCandidateId
                    val btn = if (i < candTextViewPool.size) {
                        candTextViewPool[i]
                    } else {
                        TextView(service).also {
                            it.setPadding(padH, padV, padH, padV)
                            candTextViewPool.add(it)
                        }
                    }
                    btn.text = cand.text
                    btn.textSize = if (isDefault) 17f else 16f
                    btn.typeface = if (isDefault) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
                    btn.setTextColor(if (isDefault) accentColor else textColor)
                    btn.setPadding(padH, padV, padH, padV)
                    btn.setOnClickListener {
                        val activeTarget = editorGuard.currentTarget()
                        val outcome = topBarMachine.onCandidateClicked(cand.candidateId.toLong(), target = activeTarget)
                        invalidateComposingContextCache()
                        if (outcome?.result == WriteResult.COMMITTED &&
                            keyboardView?.mode == KeyboardMode.ZH_14 &&
                            topBarMachine.uiState.value.composingPhase == ComposingPhase.IDLE
                        ) {
                            scheduleAssociationRefresh(activeTarget, cand.text)
                        }
                    }
                    if (i >= candRow.childCount) {
                        candRow.addView(btn)
                    }
                }
                if (candRow.childCount > visibleCount) {
                    candRow.removeViews(visibleCount, candRow.childCount - visibleCount)
                }
                lastRenderedCandFingerprint = candFp
            }
        } else {
            lastRenderedCandFingerprint = null
            candRow.removeAllViews()
        }
        when (state.mode) {
            TopBarMode.CANDIDATE -> Unit

            TopBarMode.ASSOCIATION -> {
                val chipBatchId = state.associationBatchId
                val chipInputRev = state.associationInputRev
                for (cand in state.candidates.take(8)) {
                    val chip = TextView(service).apply {
                        text = cand.text
                        textSize = 14f
                        setTextColor(textColor)
                        setPadding(dp(11, density), dp(5, density), dp(11, density), dp(5, density))
                        background = GradientDrawable().apply {
                            cornerRadius = 999f * density
                            setColor(surfaceColor)
                            setStroke(dp(1, density).coerceAtLeast(1), borderColor)
                        }
                        elevation = density
                        layoutParams = LinearLayout.LayoutParams(
                            ViewGroup.LayoutParams.WRAP_CONTENT,
                            ViewGroup.LayoutParams.WRAP_CONTENT,
                        ).apply {
                            marginStart = dp(2, density)
                            marginEnd = dp(4, density)
                        }
                        setOnClickListener {
                            val activeTarget = editorGuard.currentTarget()
                            val outcome = topBarMachine.onAssociationClicked(
                                candidateId = cand.candidateId.toLong(),
                                target = activeTarget,
                                expectedBatchId = chipBatchId,
                                expectedInputRev = chipInputRev,
                            )
                            invalidateComposingContextCache()
                            if (outcome?.result == WriteResult.COMMITTED) {
                                scheduleAssociationRefresh(activeTarget, cand.text)
                            }
                        }
                    }
                    candRow.addView(chip)
                }
            }

            TopBarMode.SUFFIX_SUGGEST -> {
                val sg = state.suffixSuggestion
                if (sg != null) {
                    val kindTag = TextView(service).apply {
                        text = if (sg.kind == com.typeneo.ime.topbar.SuffixKind.EMAIL) "邮箱" else "域名"
                        textSize = 10.5f
                        typeface = Typeface.DEFAULT_BOLD
                        setTextColor(accentColor)
                        setPadding(dp(7, density), dp(2, density), dp(7, density), dp(2, density))
                        background = GradientDrawable().apply {
                            cornerRadius = 999f * density
                            setColor(accentSoftColor)
                        }
                        layoutParams = LinearLayout.LayoutParams(
                            ViewGroup.LayoutParams.WRAP_CONTENT,
                            ViewGroup.LayoutParams.WRAP_CONTENT,
                        ).apply { marginEnd = dp(4, density) }
                    }
                    candRow.addView(kindTag)
                    sg.items.forEachIndexed { idx, item ->
                        val isFirst = idx == 0
                        val chip = TextView(service).apply {
                            text = item
                            textSize = 14f
                            typeface = if (isFirst) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
                            setTextColor(if (isFirst) Color.WHITE else textColor)
                            setPadding(dp(11, density), dp(5, density), dp(11, density), dp(5, density))
                            background = GradientDrawable().apply {
                                cornerRadius = 999f * density
                                setColor(if (isFirst) accentColor else surfaceColor)
                            }
                            elevation = density
                            layoutParams = LinearLayout.LayoutParams(
                                ViewGroup.LayoutParams.WRAP_CONTENT,
                                ViewGroup.LayoutParams.WRAP_CONTENT,
                            ).apply {
                                marginStart = dp(2, density)
                                marginEnd = dp(2, density)
                            }
                            setOnClickListener {
                                topBarMachine.onSuffixAccepted(item)
                                invalidateComposingContextCache()
                            }
                        }
                        candRow.addView(chip)
                    }
                }
            }

            TopBarMode.SUB_PANEL_HEADER -> {
                val title = TextView(service).apply {
                    text = state.subPanelTitle ?: ""
                    textSize = 13.5f
                    typeface = Typeface.DEFAULT_BOLD
                    setTextColor(textColor)
                    setPadding(dp(8, density), 0, dp(6, density), 0)
                }
                candRow.addView(title)

                val statusTag = state.subPanelTag
                if (!statusTag.isNullOrBlank()) {
                    val tagView = TextView(service).apply {
                        text = statusTag
                        textSize = 10.5f
                        setTextColor(subColor)
                        setPadding(dp(6, density), dp(2, density), dp(6, density), dp(2, density))
                        background = GradientDrawable().apply {
                            cornerRadius = 999f * density
                            setColor(surfaceColor)
                        }
                        layoutParams = LinearLayout.LayoutParams(
                            ViewGroup.LayoutParams.WRAP_CONTENT,
                            ViewGroup.LayoutParams.WRAP_CONTENT,
                        ).apply { marginEnd = dp(4, density) }
                    }
                    candRow.addView(tagView)
                }

                candRow.addView(View(service).apply {
                    layoutParams = LinearLayout.LayoutParams(0, 1, 1f)
                })

                val actionTag = state.subPanelActionTag
                if (!actionTag.isNullOrBlank()) {
                    val actionBtn = TextView(service).apply {
                        text = actionTag
                        textSize = 11.5f
                        typeface = Typeface.DEFAULT_BOLD
                        setTextColor(accentColor)
                        setPadding(dp(9, density), dp(3, density), dp(9, density), dp(3, density))
                        background = GradientDrawable().apply {
                            cornerRadius = 999f * density
                            setColor(accentSoftColor)
                        }
                        layoutParams = LinearLayout.LayoutParams(
                            ViewGroup.LayoutParams.WRAP_CONTENT,
                            ViewGroup.LayoutParams.WRAP_CONTENT,
                        ).apply { marginEnd = dp(6, density) }
                        setOnClickListener {
                            when (state.activePanel) {
                                SubPanelId.ASK_AI -> askController?.startNewChat()
                                SubPanelId.QUICK_MENU -> openSettingsRoute(SettingsViewRoute.OVERVIEW)
                                else -> Unit
                            }
                        }
                    }
                    candRow.addView(actionBtn)
                }

                val backBtn = TextView(service).apply {
                    text = state.subPanelCloseLabel
                    textSize = 12.5f
                    setTextColor(subColor)
                    gravity = Gravity.CENTER
                    setPadding(dp(10, density), dp(4, density), dp(10, density), dp(4, density))
                    setOnClickListener {
                        when (state.activePanel) {
                            SubPanelId.QUICK_SUB -> {
                                activeQuickSubId = null
                                openToolPanel(SubPanelId.QUICK_MENU)
                            }
                            SubPanelId.ASK_AI -> askController?.collapse()
                            else -> subPanelHost.closeToActiveKeyboard()
                        }
                    }
                }
                candRow.addView(backBtn)
            }

            TopBarMode.IDLE -> {
                if (useInlineBar && state.showUndoChip) {
                    val msgTv = TextView(service).apply {
                        text = state.undoChipLabel ?: "已清空待定编码"
                        textSize = if (forceInline) 12f else 12.5f
                        setTextColor(subColor)
                        setPadding(dp(8, density), 0, dp(6, density), 0)
                    }
                    candRow.addView(msgTv)
                    candRow.addView(View(service).apply {
                        layoutParams = LinearLayout.LayoutParams(0, 1, 1f)
                    })
                    val undoTv = TextView(service).apply {
                        text = "撤销"
                        textSize = if (forceInline) 12.5f else 13f
                        typeface = Typeface.DEFAULT_BOLD
                        setTextColor(accentColor)
                        setPadding(dp(12, density), dp(4, density), dp(10, density), dp(4, density))
                        setOnClickListener { handleUndoClearClick() }
                    }
                    candRow.addView(undoTv)
                    val dismissTv = TextView(service).apply {
                        text = "×"
                        textSize = if (forceInline) 15f else 16f
                        setTextColor(subColor)
                        setPadding(dp(8, density), dp(2, density), dp(10, density), dp(2, density))
                        setOnClickListener { topBarMachine.clearUndoState(editorGuard.currentTarget()) }
                    }
                    candRow.addView(dismissTv)
                } else {
                val hasSelection = currentPolicy.allowRewrite && hasHostSelection()
                val hasDraft = currentPolicy.allowAskAi && hasHostDraftText()
                val toolbarIds = prefs.toolbarItemIds
                for (id in toolbarIds) {
                    val action = idleToolbarItemAction(id)
                    val enabled = when (id) {
                        "rewrite" -> currentPolicy.allowRewrite
                        "ask" -> currentPolicy.allowAskAi
                        "clip" -> currentPolicy.allowClipAutoPresent
                        else -> true
                    }
                    val showDot = (id == "rewrite" && hasSelection) || (id == "ask" && hasDraft)
                    val tintedColor = if (id == "rewrite" && hasSelection) accentColor else textColor
                    val frame = FrameLayout(service).apply {
                        layoutParams = LinearLayout.LayoutParams(0, dp(36, density), 1f)
                        contentDescription = id
                        alpha = when {
                            !enabled -> 0.24f
                            id == "rewrite" && hasSelection -> 1f
                            else -> 0.84f
                        }
                        val icon = ImageView(service).apply {
                            setImageDrawable(TopBarIconDrawable(id, tintedColor, density))
                            scaleType = ImageView.ScaleType.FIT_CENTER
                            layoutParams = FrameLayout.LayoutParams(
                                dp(20, density),
                                dp(20, density),
                                Gravity.CENTER,
                            )
                        }
                        addView(icon)
                        if (showDot) {
                            val dot = View(service).apply {
                                background = GradientDrawable().apply {
                                    shape = GradientDrawable.OVAL
                                    setColor(accentColor)
                                }
                                layoutParams = FrameLayout.LayoutParams(
                                    dp(6, density),
                                    dp(6, density),
                                    Gravity.CENTER,
                                ).apply {
                                    leftMargin = dp(10, density)
                                    bottomMargin = dp(9, density)
                                }
                            }
                            addView(dot)
                        }
                        setOnClickListener {
                            if (!enabled) {
                                Toast.makeText(
                                    service,
                                    "🔒 当前输入框类型已按隐私策略禁用此功能",
                                    Toast.LENGTH_SHORT,
                                ).show()
                            } else {
                                action()
                            }
                        }
                    }
                    candRow.addView(frame)
                }
                }
            }
        }

        val lockSig = state.pinyinSegments
            .filter { it.isLocked }
            .joinToString(",") { "${it.slot}:${it.display}" }
        val segCount = state.pinyinSegments.size
        if (state.mode == TopBarMode.CANDIDATE &&
            (lastTopBarMode != TopBarMode.CANDIDATE ||
                lockSig != lastCandLockSignature ||
                segCount != lastCandSegmentCount)
        ) {
            candScrollView?.let { sc ->
                sc.scrollTo(0, 0)
                sc.post { sc.scrollTo(0, 0) }
            }
        }
        lastTopBarMode = state.mode
        lastCandLockSignature = lockSig
        lastCandSegmentCount = segCount

        // Pinyin strip: either fixed 28dp top slot (INVISIBLE when empty so height NEVER jumps)
        // or compact inline pill embedded inside the fixed 42dp TopBar.
        val pySlot = pyFloatSlotView
        val inlineScroll = inlinePyScrollView
        val inlineStrip = inlinePyStripView
        val hasPinyin = state.pinyinSegments.isNotEmpty()
        fun populatePinyinStrip(targetStrip: LinearLayout, textSizeSp: Float) {
            targetStrip.removeAllViews()
            for (seg in state.pinyinSegments) {
                val tv = TextView(service).apply {
                    text = seg.display
                    textSize = textSizeSp
                    val bg = when {
                        seg.isEditing -> GradientDrawable().apply {
                            cornerRadius = 5f * density
                            setColor(accentColor)
                        }

                        seg.isPinned -> GradientDrawable().apply {
                            cornerRadius = 5f * density
                            setColor(Color.TRANSPARENT)
                            setStroke(dp(1, density).coerceAtLeast(1), accentColor)
                        }

                        seg.isLocked -> GradientDrawable().apply {
                            cornerRadius = 5f * density
                            setColor(accentSoftColor)
                        }

                        else -> null
                    }
                    background = bg
                    typeface = when {
                        seg.isPinned -> Typeface.DEFAULT_BOLD
                        seg.isOddTail -> Typeface.create(Typeface.DEFAULT, Typeface.ITALIC)
                        else -> Typeface.create(Typeface.DEFAULT, Typeface.NORMAL)
                    }
                    setTextColor(
                        when {
                            seg.isEditing -> Color.WHITE
                            seg.isPinned || seg.isLocked -> accentColor
                            seg.isOddTail -> subColor
                            else -> textColor
                        },
                    )
                    setPadding(dp(4, density), dp(1, density), dp(4, density), dp(1, density))
                    layoutParams = LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.WRAP_CONTENT,
                        ViewGroup.LayoutParams.WRAP_CONTENT,
                    ).apply { marginEnd = dp(2, density) }
                    if (!seg.isOddTail) {
                        setOnClickListener {
                            topBarMachine.openSpotEdit(seg.slot, target = editorGuard.currentTarget())
                        }
                    }
                }
                targetStrip.addView(tv)
            }
        }

        if (useInlineBar) {
            pySlot?.visibility = View.GONE
            if (inlineStrip != null && inlineScroll != null) {
                if (hasPinyin && state.mode == TopBarMode.CANDIDATE) {
                    populatePinyinStrip(inlineStrip, if (forceInline) 10.5f else 11.5f)
                    inlineStrip.background = GradientDrawable().apply {
                        cornerRadius = 7f * density
                        setColor(barBgColor)
                        setStroke(dp(1, density).coerceAtLeast(1), borderColor)
                    }
                    inlineScroll.visibility = View.VISIBLE
                    inlineScroll.post { inlineScroll.fullScroll(View.FOCUS_RIGHT) }
                } else {
                    inlineStrip.removeAllViews()
                    inlineScroll.visibility = View.GONE
                }
            }
        } else {
            pySlot?.visibility = View.VISIBLE
            inlineScroll?.visibility = View.GONE
            if (hasPinyin) {
                populatePinyinStrip(pyStrip, 13f)
                pyStrip.visibility = View.VISIBLE
                pyStrip.background = GradientDrawable().apply {
                    setColor(barBgColor)
                    setStroke(dp(1, density).coerceAtLeast(1), borderColor)
                    cornerRadii = floatArrayOf(
                        8f * density, 8f * density,
                        8f * density, 8f * density,
                        0f, 0f,
                        0f, 0f,
                    )
                }
            } else {
                pyStrip.removeAllViews()
                pyStrip.visibility = View.GONE
            }
            // Use INVISIBLE (never GONE) inside the fixed 28dp slot so IME top edge stays rock-solid!
            pyFloatRow.visibility = if (hasPinyin || state.badgeText != null) View.VISIBLE else View.INVISIBLE
        }

        // Non-shrinking floating temporary syllable bar
        tempBar.removeAllViews()
        val tempSlot = state.tempSyllableSlot
        if (state.showTempSyllableBar && tempSlot != null) {
            tempBar.visibility = View.VISIBLE
            tempBar.background = GradientDrawable().apply {
                cornerRadius = 10f * density
                setColor(surfaceColor)
                setStroke(dp(1, density).coerceAtLeast(1), borderColor)
            }
            tempBar.elevation = 4f * density

            val row = LinearLayout(service).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
            }
            val label = TextView(service).apply {
                text = "第${tempSlot + 1}段:"
                textSize = 10.5f
                setTextColor(subColor)
                setPadding(0, 0, dp(5, density), 0)
            }
            row.addView(label)

            if (state.tempSyllableOptions.any { it.isLocked }) {
                val unlockChip = TextView(service).apply {
                    text = "解锁"
                    textSize = 12f
                    setTextColor(0xFFE5484D.toInt())
                    setPadding(dp(9, density), dp(4, density), dp(9, density), dp(4, density))
                    background = GradientDrawable().apply {
                        cornerRadius = 999f * density
                        setColor(0x1AE5484D)
                    }
                    layoutParams = LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.WRAP_CONTENT,
                        ViewGroup.LayoutParams.WRAP_CONTENT,
                    ).apply { marginEnd = dp(4, density) }
                    setOnClickListener {
                        val activeTarget = editorGuard.currentTarget()
                        topBarMachine.onUnlockSlot(tempSlot, target = activeTarget)
                        topBarMachine.closeSpotEdit(target = activeTarget)
                    }
                }
                row.addView(unlockChip)
            }

            for (opt in state.tempSyllableOptions) {
                val chip = TextView(service).apply {
                    text = opt.displayPinyin
                    textSize = 12f
                    typeface = if (opt.isLocked) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
                    setTextColor(if (opt.isLocked) Color.WHITE else textColor)
                    setPadding(dp(9, density), dp(4, density), dp(9, density), dp(4, density))
                    background = GradientDrawable().apply {
                        cornerRadius = 999f * density
                        setColor(if (opt.isLocked) accentColor else chipBgColor)
                    }
                    layoutParams = LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.WRAP_CONTENT,
                        ViewGroup.LayoutParams.WRAP_CONTENT,
                    ).apply { marginEnd = dp(4, density) }
                    setOnClickListener {
                        val activeTarget = editorGuard.currentTarget()
                        if (opt.isLocked) {
                            topBarMachine.onUnlockSlot(tempSlot, target = activeTarget)
                        } else {
                            topBarMachine.onLockSyllable(tempSlot, opt.code, target = activeTarget)
                        }
                        topBarMachine.closeSpotEdit(target = activeTarget)
                    }
                }
                row.addView(chip)
            }
            val scroller = HorizontalScrollView(service).apply {
                isHorizontalScrollBarEnabled = false
                addView(row)
            }
            tempBar.addView(scroller)
        } else {
            tempBar.visibility = View.GONE
        }

        // Undo chip shown above TopBar in fixed-slot mode, or inline in TopBarMode.IDLE
        undoMsgView?.text = state.undoChipLabel ?: "已清空待定编码"
        undoFloat.visibility = if (!useInlineBar && state.showUndoChip) View.VISIBLE else View.GONE

        if (state.target == InputTarget.ASK_PANEL && activeSubPanel == SubPanelId.ASK_AI) {
            activeAskView?.render()
        }
    }

    private fun handleUndoClearClick() {
        cancelPendingAssociation()
        invalidateComposingContextCache()
        val target = editorGuard.currentTarget()
        topBarMachine.dismissAssociations(target)
        val batch = topBarMachine.onUndoClear(target = target)
        keyboardView?.isComposing = batch != null &&
            (batch.activeDisplayPath.isNotEmpty() || batch.hasOddTailKey || batch.items.isNotEmpty())
        if (target == InputTarget.ASK_PANEL) {
            askController?.syncBufferSnapshot()
        } else {
            refreshAutoCaps()
        }
    }

    private fun startVoiceInputWithPreflight(forAskPanel: Boolean) {
        cancelPendingAssociation()
        topBarMachine.clearUndoState(editorGuard.currentTarget())
        topBarMachine.dismissAssociations(editorGuard.currentTarget())
        if (!currentPolicy.allowVoice) {
            Toast.makeText(service, "当前输入框已禁用语音输入", Toast.LENGTH_SHORT).show()
            return
        }
        if (!PermissionProxyActivity.isPermissionGranted(service, RuntimePermissionKind.RECORD_AUDIO)) {
            Toast.makeText(service, "请先授予麦克风权限以使用语音输入", Toast.LENGTH_SHORT).show()
            PermissionProxyActivity.AndroidPermissionProxy(service).requestPermission(
                RuntimePermissionKind.RECORD_AUDIO,
                "语音输入需要麦克风权限",
            ) { granted ->
                scope.launch {
                    val msg = if (granted) {
                        "麦克风权限已授予，请再次长按空格使用语音输入"
                    } else {
                        "未授予麦克风权限，无法使用语音输入"
                    }
                    Toast.makeText(service, msg, Toast.LENGTH_SHORT).show()
                }
            }
            return
        }
        val route = byokGateway.resolveEffectiveRoute(AiScene.ONLINE_ASR)
        if (!route.isAvailable) {
            Toast.makeText(
                service,
                "当前语音引擎不可用（${route.reason}），请在 设置 → AI 与语音网关 配置语音引擎",
                Toast.LENGTH_LONG,
            ).show()
            return
        }
        if (route.actualScope == AsrScopeTag.SYSTEM_ASR && !SpeechRecognizer.isRecognitionAvailable(service)) {
            Toast.makeText(
                service,
                "本机未安装系统语音识别服务，请在 设置 → AI 与语音网关 绑定 MiniMax / 智谱 ASR 或下载离线语音包",
                Toast.LENGTH_LONG,
            ).show()
            return
        }
        if (forAskPanel && editorGuard.currentTarget() != InputTarget.ASK_PANEL) {
            invalidateComposingContextCache()
            editorGuard.switchTarget(InputTarget.ASK_PANEL)
            topBarMachine.switchTarget(InputTarget.ASK_PANEL)
        }
        val overlay = voiceOverlayView ?: return
        val density = service.resources.displayMetrics.density
        Log.i("TypeNeo", "startVoiceInput route=${route.actualScope}/${route.actualLabel} avail=${route.isAvailable}")
        val txn = voiceController.startVoiceSession(
            hotwordProvider = hotwordProvider,
            onAsrHandleReady = { activeTxn, handle ->
                pcmRecorder.start(activeTxn.voiceTxnId, activeTxn.captureId, handle)
            },
        )
        if (!txn.isTerminated) {
            overlay.syncLanguages(prefStore.prefs.value)
            overlay.elevation = 12f * density
            overlay.showOverlay()
        }
    }

    private fun openSettingsRoute(route: SettingsViewRoute) {
        val intent = SettingsActivity.createIntent(service, route).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        runCatching { service.startActivity(intent) }
    }

    private fun openSettingsSection(section: String) {
        val intent = SettingsActivity.createIntent(service, SettingsViewRoute.OVERVIEW).apply {
            putExtra(SettingsActivity.EXTRA_SCROLL_TO_SECTION, section)
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        runCatching { service.startActivity(intent) }
    }

    private fun createQuickMenuController(originatingTarget: InputTarget): QuickMenuController =
        QuickMenuController(
            originatingTarget = originatingTarget,
            prefStore = prefStore,
            phraseStore = phraseStore,
            dispatcher = editorGuard,
            subPanelHost = subPanelHost,
            feedbackController = keyFeedbackController,
            callbacks = object : QuickMenuCallbacks {
                override fun onOpenSettings() = openSettingsRoute(SettingsViewRoute.OVERVIEW)

                override fun onOpenByokSettings() {
                    activeQuickSubId = QuickMenuItemId.BYOK
                    topBarMachine.openSubPanelHeader(
                        SubPanelId.QUICK_SUB,
                        QuickMenuItemId.BYOK.label,
                        closeLabel = "返回菜单",
                    )
                    showSubPanel(SubPanelId.QUICK_SUB, originatingTarget)
                }

                override fun onOpenQuickSub(itemId: QuickMenuItemId, label: String) {
                    activeQuickSubId = itemId
                    topBarMachine.openSubPanelHeader(
                        SubPanelId.QUICK_SUB,
                        label,
                        closeLabel = "返回菜单",
                    )
                    showSubPanel(SubPanelId.QUICK_SUB, originatingTarget)
                }

                override fun onToggleFloatCapsule(desiredEnabled: Boolean) {
                    floatCapsuleController?.setEnabled(desiredEnabled) {
                        subPanelHost.showToast("未授予悬浮窗权限，已保持关闭")
                    }
                    syncFloatCapsule()
                    activeQuickMenuView?.render()
                }

                override fun onSwitchInputMethod() {
                    subPanelHost.closeToActiveKeyboard()
                    (service.getSystemService(Context.INPUT_METHOD_SERVICE) as? InputMethodManager)
                        ?.showInputMethodPicker()
                }
            },
        )

    private fun openAskHeader(ctrl: AskAiPanelController?) {
        val title = if (ctrl?.uiState?.isIncognitoSingleTurn == true) "问 AI · 无痕单轮" else "问 AI"
        topBarMachine.openSubPanelHeader(
            panelId = SubPanelId.ASK_AI,
            title = title,
            actionTag = "新对话",
            closeLabel = "收起",
        )
    }

    private fun applySubPanelHeight(
        panelId: SubPanelId,
        expandedOverride: Boolean? = null,
        dockedOverride: Boolean? = null,
        config: Configuration = service.resources.configuration,
    ) {
        val host = subPanelContainer ?: return
        val d = service.resources.displayMetrics.density
        val prefs = prefStore.prefs.value
        val land = isLandscape(config)
        val scrHDp = screenHeightDp(config)
        val baseKeyH = KeyboardCanvasView.keyAreaHeightPx(prefs.heightTier, d, land, scrHDp)
        val rawScreenH = if (scrHDp > 0) dp(scrHDp, d) else service.resources.displayMetrics.heightPixels
        val screenH = rawScreenH.coerceAtLeast(baseKeyH + dp(120, d))
        val maxSafeH = (screenH * 0.62f).toInt().coerceAtLeast(baseKeyH)
        val targetH = if (panelId == SubPanelId.ASK_AI) {
            val isExpanded = expandedOverride ?: (askController?.uiState?.isExpanded == true)
            val isDocked = dockedOverride ?: (askController?.uiState?.isKeyboardDocked == true)
            val topBarH = dp(
                (if (land) KeyboardCanvasView.LANDSCAPE_TOP_BAR_HEIGHT_DP else KeyboardCanvasView.TOP_BAR_HEIGHT_DP) +
                    KeyboardCanvasView.HAIRLINE_HEIGHT_DP,
                d,
            )
            when {
                isDocked -> {
                    val roomForPanel = (screenH - baseKeyH - topBarH - dp(24, d)).coerceAtLeast(dp(110, d))
                    dp(196, d).coerceAtMost(roomForPanel)
                }
                isExpanded -> dp(448, d).coerceAtMost(maxSafeH)
                else -> baseKeyH
            }
        } else {
            baseKeyH
        }
        val lp = host.layoutParams as? LinearLayout.LayoutParams
            ?: LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, targetH)
        if (lp.height != targetH) {
            lp.height = targetH
            host.layoutParams = lp
        }
    }

    private fun applySubPanelContainerHandMode(
        handMode: HandModePref,
        config: Configuration = service.resources.configuration,
    ) {
        val host = subPanelContainer ?: return
        val screenW = screenWidthPx(config)
        val lp = host.layoutParams as? LinearLayout.LayoutParams
            ?: LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
        when (handMode) {
            HandModePref.LEFT -> {
                lp.width = if (screenW > 0) (screenW * 0.84f).toInt() else ViewGroup.LayoutParams.MATCH_PARENT
                lp.gravity = Gravity.START
            }
            HandModePref.RIGHT -> {
                lp.width = if (screenW > 0) (screenW * 0.84f).toInt() else ViewGroup.LayoutParams.MATCH_PARENT
                lp.gravity = Gravity.END
            }
            HandModePref.OFF -> {
                lp.width = ViewGroup.LayoutParams.MATCH_PARENT
                lp.gravity = Gravity.START
            }
        }
        host.layoutParams = lp
    }

    private fun syncSystemClipboardToStore(forceShowToast: Boolean = false) {
        val text = systemClipboard.getText()?.trim().orEmpty()
        if (text.isEmpty()) {
            if (forceShowToast) Toast.makeText(service, "系统剪贴板为空", Toast.LENGTH_SHORT).show()
            return
        }
        if (!currentPolicy.allowClipHistoryWrite) {
            if (forceShowToast) Toast.makeText(service, "当前输入框已禁止写入剪贴板历史", Toast.LENGTH_SHORT).show()
            return
        }
        val top = clipboardStore.listByBucket(ClipboardBucket.RECENT, 1).firstOrNull()
        val shouldRecord = text != lastSyncedClipText || (forceShowToast && top?.text != text)
        if (shouldRecord) {
            val isSensitive = systemClipboard.isCurrentClipSensitive() ||
                currentPolicy.isPasswordOrPin ||
                privacySanitizer.sanitize(text, optionalRedactionRules()).redactions.isNotEmpty()
            clipboardStore.recordCopy(text, isSensitive, currentPolicy)
            lastSyncedClipText = text
            if (activeSubPanel == SubPanelId.CLIPBOARD) {
                activeClipboardView?.render()
            }
            if (forceShowToast) Toast.makeText(service, "已同步系统剪贴板", Toast.LENGTH_SHORT).show()
        } else if (forceShowToast) {
            Toast.makeText(service, "剪贴板已是最新", Toast.LENGTH_SHORT).show()
        }
    }

    private fun optionalRedactionRules(): Set<RedactionRuleKind> =
        if (prefStore.prefs.value.optionalEmailRedactionOn) setOf(RedactionRuleKind.EMAIL) else emptySet()

    private fun resolveBigBangSourceText(target: InputTarget): String {
        val scope = contextProvider.readForRewrite(target, currentPolicy)
        val fromHost = when (scope) {
            is ScopedRead.PartialSnippet -> scope.selectedText.trim()
            is ScopedRead.FullText -> {
                val sel = editorGuard.snapshot(target).selection
                if (sel != null && sel.start != sel.end) {
                    val s = minOf(sel.start, sel.end).coerceIn(0, scope.text.length)
                    val e = maxOf(sel.start, sel.end).coerceIn(s, scope.text.length)
                    scope.text.substring(s, e).trim().ifBlank { scope.text.trim() }
                } else {
                    scope.text.trim()
                }
            }
            is ScopedRead.Unreadable -> ""
        }
        if (fromHost.isNotEmpty()) return fromHost
        return resolveBigBangFallback(
            currentPolicy = currentPolicy,
            systemClipboard = systemClipboard,
            clipboardStore = clipboardStore,
            privacySanitizer = privacySanitizer,
            optionalRules = optionalRedactionRules(),
        )
    }

    private fun readCurrentInputTextForPhrase(target: InputTarget): String {
        val scope = contextProvider.readForRewrite(target, currentPolicy)
        return when (scope) {
            is ScopedRead.PartialSnippet -> scope.selectedText.trim()
            is ScopedRead.FullText -> {
                val sel = editorGuard.snapshot(target).selection
                if (sel != null && sel.start != sel.end) {
                    val s = minOf(sel.start, sel.end).coerceIn(0, scope.text.length)
                    val e = maxOf(sel.start, sel.end).coerceIn(s, scope.text.length)
                    scope.text.substring(s, e).trim()
                } else {
                    scope.text.trim()
                }
            }
            is ScopedRead.Unreadable -> ""
        }
    }

    private fun hasHostSelection(): Boolean = runCatching {
        val ic = service.currentInputConnection ?: return false
        !ic.getSelectedText(0).isNullOrEmpty()
    }.getOrDefault(false)

    private fun hasHostDraftText(): Boolean = runCatching {
        val ic = service.currentInputConnection ?: return false
        !ic.getTextBeforeCursor(1, 0).isNullOrEmpty() || !ic.getTextAfterCursor(1, 0).isNullOrEmpty()
    }.getOrDefault(false)

    private fun resolveEnterLabel(info: EditorInfo?): String {
        val action = info?.imeOptions?.and(EditorInfo.IME_MASK_ACTION) ?: EditorInfo.IME_ACTION_UNSPECIFIED
        return when {
            action == EditorInfo.IME_ACTION_GO || isUriBox(info) -> "前往"
            action == EditorInfo.IME_ACTION_NEXT || isEmailBox(info) -> "下一项"
            action == EditorInfo.IME_ACTION_SEARCH -> "搜索"
            action == EditorInfo.IME_ACTION_SEND -> "发送"
            action == EditorInfo.IME_ACTION_DONE -> "完成"
            else -> "换行"
        }
    }

    private fun isEmailBox(info: EditorInfo?): Boolean {
        val type = info?.inputType ?: return false
        val cls = type and android.text.InputType.TYPE_MASK_CLASS
        val variation = type and android.text.InputType.TYPE_MASK_VARIATION
        return cls == android.text.InputType.TYPE_CLASS_TEXT &&
            (variation == android.text.InputType.TYPE_TEXT_VARIATION_EMAIL_ADDRESS ||
                variation == android.text.InputType.TYPE_TEXT_VARIATION_WEB_EMAIL_ADDRESS)
    }

    private fun isUriBox(info: EditorInfo?): Boolean {
        val type = info?.inputType ?: return false
        val cls = type and android.text.InputType.TYPE_MASK_CLASS
        val variation = type and android.text.InputType.TYPE_MASK_VARIATION
        return cls == android.text.InputType.TYPE_CLASS_TEXT &&
            variation == android.text.InputType.TYPE_TEXT_VARIATION_URI
    }

    private fun panelLabel(panelId: SubPanelId): String = when (panelId) {
        SubPanelId.NUMPAD_123 -> "123 数字"
        SubPanelId.SYMBOLS -> "符号"
        SubPanelId.EMOJI -> "表情"
        SubPanelId.CLIPBOARD -> "剪贴板"
        SubPanelId.CURSOR_EDIT -> "光标编辑"
        SubPanelId.BIG_BANG -> "大爆炸"
        SubPanelId.REWRITE -> "帮写/改写"
        SubPanelId.ASK_AI -> "问 AI"
        SubPanelId.CANDIDATE_EXPANDED -> "全部候选"
        SubPanelId.QUICK_MENU -> "快捷菜单"
        SubPanelId.QUICK_SUB -> "快捷设置"
        SubPanelId.KEYBOARD -> ""
    }

    private fun invalidateComposingContextCache() {
        hasCachedComposingContext = false
        cachedComposingContext = null
        cachedComposingContextTarget = null
    }

    private fun readContextBeforeCursor(target: InputTarget): String? {
        if (!currentPolicy.allowPersonalRank ||
            !currentPolicy.allowContextRead ||
            currentPolicy.isPasswordOrPin ||
            currentPolicy.isIncognito ||
            keyboardView?.mode != KeyboardMode.ZH_14
        ) {
            return null
        }
        val isComposing = topBarMachine.uiState.value.composingPhase != ComposingPhase.IDLE
        if (isComposing && hasCachedComposingContext && cachedComposingContextTarget == target) {
            return cachedComposingContext
        }
        val res = editorGuard.getTextBeforeCursor(target, 48)
        val text = (res as? ReadResult.Ok)?.text
        hasCachedComposingContext = true
        cachedComposingContext = text
        cachedComposingContextTarget = target
        return text
    }

    private fun cancelPendingAssociation() {
        associationJob?.cancel()
        associationJob = null
    }

    private fun scheduleAssociationRefresh(target: InputTarget, justCommittedText: String? = null) {
        cancelPendingAssociation()
        if (!extraPrefsStore.nextWordPredictionOn.value ||
            keyboardView?.mode != KeyboardMode.ZH_14 ||
            activeSubPanel != SubPanelId.KEYBOARD ||
            currentPolicy.isPasswordOrPin ||
            currentPolicy.isIncognito ||
            !currentPolicy.allowPersonalRank ||
            !currentPolicy.allowContextRead ||
            topBarMachine.uiState.value.composingPhase != ComposingPhase.IDLE
        ) {
            return
        }
        val rawCtx = readContextBeforeCursor(target)
        val ctx = when {
            !rawCtx.isNullOrBlank() &&
                !justCommittedText.isNullOrEmpty() &&
                !rawCtx.endsWith(justCommittedText) -> (rawCtx + justCommittedText).takeLast(24)
            !rawCtx.isNullOrBlank() -> rawCtx
            !justCommittedText.isNullOrBlank() -> justCommittedText
            else -> return
        }
        lastAssocScheduleTsMs = SystemClock.elapsedRealtime()
        associationJob = scope.launch {
            val batch = withContext(Dispatchers.Default) {
                topBarMachine.fetchAssociationBatch(ctx, justCommittedText, target)
            }
            if (batch != null &&
                isActive &&
                extraPrefsStore.nextWordPredictionOn.value &&
                keyboardView?.mode == KeyboardMode.ZH_14 &&
                activeSubPanel == SubPanelId.KEYBOARD &&
                editorGuard.currentTarget() == target &&
                !currentPolicy.isPasswordOrPin &&
                !currentPolicy.isIncognito &&
                currentPolicy.allowPersonalRank &&
                currentPolicy.allowContextRead
            ) {
                topBarMachine.applyAssociationBatch(batch, target)
            }
        }
    }

    private fun openToolPanel(panelId: SubPanelId) {
        cancelPendingAssociation()
        topBarMachine.dismissAssociations(editorGuard.currentTarget())
        when (panelId) {
            SubPanelId.QUICK_MENU -> topBarMachine.openSubPanelHeader(
                panelId = panelId,
                title = panelLabel(panelId),
                tag = if (prefStore.prefs.value.workerEnabled) ":ai_worker" else null,
            )
            SubPanelId.ASK_AI -> openAskHeader(askController)
            else -> topBarMachine.openSubPanelHeader(panelId, panelLabel(panelId))
        }
        subPanelHost.openPanel(panelId, preserveTarget = true)
    }

    private fun idleToolbarItemAction(id: String): () -> Unit = when (id) {
        "menu" -> { { openToolPanel(SubPanelId.QUICK_MENU) } }
        "emoji" -> { { openToolPanel(SubPanelId.EMOJI) } }
        "cursor" -> { { openToolPanel(SubPanelId.CURSOR_EDIT) } }
        "clip" -> { { openToolPanel(SubPanelId.CLIPBOARD) } }
        "rewrite" -> { { openToolPanel(SubPanelId.REWRITE) } }
        "ask" -> { { openToolPanel(SubPanelId.ASK_AI) } }
        "num" -> { { openToolPanel(SubPanelId.NUMPAD_123) } }
        "sym" -> { { openToolPanel(SubPanelId.SYMBOLS) } }
        "hide" -> { { service.requestHideSelf(0) } }
        else -> { {} }
    }

    private fun dp(value: Int, density: Float): Int = (value * density).roundToInt()

    companion object {
        internal fun resolveBigBangFallback(
            currentPolicy: InputCapabilityPolicy,
            systemClipboard: SystemClipboardPort,
            clipboardStore: ClipboardStorePort,
            privacySanitizer: PrivacySanitizerPort,
            optionalRules: Set<RedactionRuleKind>,
        ): String {
            val recent = clipboardStore.listByBucket(ClipboardBucket.RECENT, 10)
            if (!currentPolicy.isPasswordOrPin && !systemClipboard.isCurrentClipSensitive()) {
                val fromSys = systemClipboard.getText()?.trim().orEmpty()
                if (fromSys.isNotEmpty()) {
                    val knownSensitive = recent.any { it.isSensitive && it.text.trim() == fromSys } ||
                        clipboardStore.listByBucket(ClipboardBucket.PINNED, 20)
                            .any { it.isSensitive && it.text.trim() == fromSys }
                    if (!knownSensitive &&
                        privacySanitizer.sanitize(fromSys, optionalRules).redactions.isEmpty()
                    ) {
                        return fromSys
                    }
                }
            }
            return recent.firstOrNull { !it.isSensitive }?.text.orEmpty()
        }
    }
}
