package com.typeneo.ime.host

import android.content.Intent
import android.graphics.Color
import android.graphics.drawable.GradientDrawable
import android.inputmethodservice.InputMethodService
import android.os.SystemClock
import android.util.Log
import android.view.Gravity
import android.view.KeyEvent
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import android.view.inputmethod.EditorInfo
import android.widget.FrameLayout
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import java.io.File
import com.typeneo.ai.AiTextClient
import com.typeneo.ai.AsrRouter
import com.typeneo.ai.ByokGateway
import com.typeneo.ai.ContextProvider
import com.typeneo.ai.PrivacySanitizer
import com.typeneo.contracts.DefaultKeyboardKind
import com.typeneo.contracts.GraphemeCount
import com.typeneo.contracts.InputCapabilityPolicy
import com.typeneo.contracts.InputTarget
import com.typeneo.contracts.PendingIntentKind
import com.typeneo.contracts.SubPanelHost
import com.typeneo.contracts.SubPanelId
import com.typeneo.contracts.ThemeTokens
import com.typeneo.contracts.TypeNeoPrefs
import com.typeneo.di.InMemoryPrefStore
import com.typeneo.di.PolicySynthesizer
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
import com.typeneo.ime.panels.QuickMenuCallbacks
import com.typeneo.ime.panels.QuickMenuController
import com.typeneo.ime.panels.QuickMenuPanelView
import com.typeneo.ime.panels.RewritePanelController
import com.typeneo.ime.panels.RewritePanelView
import com.typeneo.ime.panels.SymbolsPanelController
import com.typeneo.ime.panels.SymbolsPanelView
import com.typeneo.ime.topbar.SuffixSuggester
import com.typeneo.ime.topbar.TopBarActionCallbacks
import com.typeneo.ime.topbar.TopBarMode
import com.typeneo.ime.topbar.TopBarStateMachine
import com.typeneo.ime.topbar.TopBarUiState
import com.typeneo.ime.voice.ImePcmRecorder
import com.typeneo.ime.voice.VoiceInsetsHelper
import com.typeneo.ime.voice.VoiceOverlayView
import com.typeneo.ime.voice.VoiceSessionController
import com.typeneo.ime.voice.VoiceSessionObserver
import com.typeneo.ime.voice.VoiceSessionTxn
import com.typeneo.ime.voice.VoiceTerminalEvent
import com.typeneo.settings.SettingsActivity
import com.typeneo.storage.InMemoryClipboardStore
import com.typeneo.storage.InMemoryPhraseStore
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import uniffi.rust_ime_core.CandidateBatch
import uniffi.rust_ime_core.KeyInput
import uniffi.rust_ime_core.RerankCallback
import kotlin.math.roundToInt

/**
 * Coordinates the IME lifecycle, keyboard canvas, 42dp TopBar state machine,
 * [SuffixSuggester], [EditorGuard], and [RustImeEngineAdapter].
 */
class TypeNeoImeServiceDelegate(
    private val service: InputMethodService,
    private val policySynthesizer: PolicySynthesizer = PolicySynthesizer(),
    private val prefStore: InMemoryPrefStore = InMemoryPrefStore(),
    private val engineFactory: () -> ImeCoreEngineBridge = { createDefaultRustEngineBridge(service) },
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

    private val clipboardStore = InMemoryClipboardStore()
    private val phraseStore = InMemoryPhraseStore()
    private val privacySanitizer = PrivacySanitizer()
    private val byokGateway = ByokGateway(prefsProvider = { prefStore.prefs.value })
    private val aiTextClient = AiTextClient(gateway = byokGateway, sanitizer = privacySanitizer)
    private val asrRouter = AsrRouter(gateway = byokGateway, sanitizer = privacySanitizer, aiTextClient = aiTextClient)
    private val askBuffer = InMemoryAskBuffer()
    private val contextProvider: ContextProvider by lazy { ContextProvider(editorGuard) }
    private val systemClipboard: AndroidSystemClipboard by lazy { AndroidSystemClipboard(service) }
    private val keyFeedbackDriver: AndroidKeyFeedbackDriver by lazy { AndroidKeyFeedbackDriver(service) }
    private val keyFeedbackController: KeyFeedbackController by lazy { KeyFeedbackController(prefStore, keyFeedbackDriver) }

    val voiceController: VoiceSessionController by lazy {
        VoiceSessionController(
            dispatcher = editorGuard,
            asrRouter = asrRouter,
            observer = object : VoiceSessionObserver {
                override fun onPartialPreview(voiceTxnId: Long, captureId: Long, text: String, hostSupportsComposing: Boolean) {
                    scope.launch { voiceOverlayView?.updateLiveText(text) }
                }

                override fun onTerminal(event: VoiceTerminalEvent) {
                    scope.launch {
                        pcmRecorder.stop()
                        voiceOverlayView?.hideOverlay()
                        event.notice?.let { Toast.makeText(service, it, Toast.LENGTH_SHORT).show() }
                    }
                }
            },
        )
    }

    private val pcmRecorder: ImePcmRecorder by lazy {
        ImePcmRecorder(
            asrRouter = asrRouter,
            onPipeError = { vTxnId, cId, reason -> voiceController.onPipeError(vTxnId, cId, reason) },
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
            subPanelContainer?.removeAllViews()
            subPanelContainer?.visibility = View.GONE
            keyboardView?.visibility = View.VISIBLE
            activeSubPanel = SubPanelId.KEYBOARD
            topBarMachine.closeSubPanelHeader()
        }

        override fun setAskPanelExpanded(expanded: Boolean) {
            askController?.setExpanded(expanded)
        }

        override fun setAskKeyboardDocked(docked: Boolean) {
            keyboardView?.visibility = if (docked) View.VISIBLE else View.GONE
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
            topBarMachine.openSubPanelHeader(panelId, panelLabel(panelId))
            showSubPanel(panelId, target)
        }

        override fun onPerformEnterAction(target: InputTarget) {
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
    private var topBarRow: LinearLayout? = null
    private var candidateRow: LinearLayout? = null
    private var badgeView: TextView? = null
    private var pinyinStripView: LinearLayout? = null
    private var tempSylBarView: LinearLayout? = null
    private var swipeBubbleView: TextView? = null
    private var keyboardView: KeyboardCanvasView? = null
    private var subPanelContainer: FrameLayout? = null
    private var voiceOverlayView: VoiceOverlayView? = null
    private var activeSubPanel: SubPanelId = SubPanelId.KEYBOARD
    private var askController: AskAiPanelController? = null

    private var currentEditorInfo: EditorInfo? = null
    private var currentPolicy: InputCapabilityPolicy = initialPolicy
    private var lastUserMode: KeyboardMode = KeyboardMode.ZH_14

    private val hostRerankCallback = object : RerankCallback {
        override fun onRerankBatch(batch: CandidateBatch) {
            scope.launch {
                topBarMachine.onRerankBatch(batch, InputTarget.HOST_EDITOR)
            }
        }
    }

    fun onCreate() {
        scope.launch {
            topBarMachine.uiState.collect { renderTopBarState(it) }
        }
        scope.launch {
            prefStore.prefs.collect { prefs -> applyPrefs(prefs) }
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
            setPadding(0, 0, 0, dp(KeyboardCanvasView.BOTTOM_PADDING_DP, density))
        }

        // Non-shrinking floating temporary syllable strip (renders above TopBar without shifting key centers)
        val tempSylBar = LinearLayout(service).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(8, density), dp(4, density), dp(8, density), dp(4, density))
            setBackgroundColor(if (prefs.darkMode) 0xEE1B1F27.toInt() else 0xEEFFFFFF.toInt())
            visibility = View.GONE
        }
        column.addView(tempSylBar)

        // Floating pinyin strip positioned cleanly right above the 42dp TopBar
        val pyStrip = LinearLayout(service).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(8, density), dp(2, density), dp(8, density), dp(2, density))
            setBackgroundColor(if (prefs.darkMode) 0xEE1D212A.toInt() else 0xEEF4F6F8.toInt())
            visibility = View.GONE
        }
        column.addView(pyStrip)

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
                dp(KeyboardCanvasView.TOP_BAR_HEIGHT_DP, density),
            )
            setPadding(dp(6, density), 0, dp(6, density), 0)
            setBackgroundColor(if (prefs.darkMode) 0xFF1D212A.toInt() else 0xFFF4F6F8.toInt())
        }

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

        // Strictly partitioned incognito / password badge on the right side
        val badge = TextView(service).apply {
            textSize = 11f
            setTextColor(0xFF1F1300.toInt())
            setPadding(dp(8, density), dp(2, density), dp(8, density), dp(2, density))
            background = GradientDrawable().apply {
                cornerRadius = 999f * density
                setColor(0xFFF59E0B.toInt())
            }
            visibility = View.GONE
        }
        topBar.addView(badge)

        column.addView(topBar)

        // Canvas-drawn dual-mode keyboard
        val kbd = KeyboardCanvasView(service).apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
            heightTier = prefs.heightTier
            layoutPref = prefs.layout
            sylRailPolicy = prefs.sylRailPolicy
            handMode = prefs.handMode
            isDark = prefs.darkMode
            keyFontScale = prefs.keyFontScale
            listener = createKeyboardListener()
            swipeBubbleOverlay = object : SwipeBubbleOverlay {
                override fun showSwipeBubble(text: String, anchorCenterX: Float, anchorTopY: Float) {
                    val bubble = swipeBubbleView ?: return
                    bubble.text = text
                    val topOffset = dp(KeyboardCanvasView.HAIRLINE_HEIGHT_DP + KeyboardCanvasView.TOP_BAR_HEIGHT_DP, density)
                    bubble.translationX = (anchorCenterX - dp(17, density)).coerceAtLeast(dp(4, density).toFloat())
                    bubble.translationY = (topOffset + anchorTopY - dp(40, density)).coerceAtLeast(0f)
                    bubble.visibility = View.VISIBLE
                }

                override fun hideSwipeBubble() {
                    swipeBubbleView?.visibility = View.GONE
                }
            }
        }
        column.addView(kbd)

        // Equal-height sub-panel host container (inherits originating InputTarget)
        val panelHost = FrameLayout(service).apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                KeyboardCanvasView.keyAreaHeightPx(prefs.heightTier, density),
            )
            visibility = View.GONE
        }
        column.addView(panelHost)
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

        // 5-bubble full-screen voice overlay (compact fallback in split-screen/short windows)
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
        topBarRow = topBar
        candidateRow = candRow
        badgeView = badge
        pinyinStripView = pyStrip
        tempSylBarView = tempSylBar
        swipeBubbleView = bubble
        keyboardView = kbd
        subPanelContainer = panelHost
        voiceOverlayView = voiceOverlay
        renderTopBarState(topBarMachine.uiState.value)

        return root
    }

    fun onStartInputView(info: EditorInfo?, restarting: Boolean) {
        // Hard C-2 window focus invariant: IME window must stay FLAG_NOT_FOCUSABLE!
        service.window?.window?.addFlags(WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE)

        currentEditorInfo = info
        val prefs = prefStore.prefs.value
        val policy = policySynthesizer.synthesize(
            editorInfo = info,
            prefs = prefs,
            hostSupportsComposing = true,
        )
        currentPolicy = policy

        val now = SystemClock.elapsedRealtime()
        val managed = engineAdapter.resetForNewHostBox(
            policy = policy,
            monotonicTsMs = now,
            hostRerankCallback = hostRerankCallback,
        )

        val connPort = AndroidInputConnectionPort { service.currentInputConnection }
        editorGuard.attachHost(
            sessionId = managed.sessionId,
            editorInfo = info,
            connection = connPort,
            policy = policy,
        )
        editorGuard.attachAsk(
            sessionId = managed.sessionId,
            buffer = askBuffer,
            policy = policy,
        )
        editorGuard.switchTarget(InputTarget.HOST_EDITOR)
        subPanelHost.closeToActiveKeyboard()
        voiceOverlayView?.hideOverlay()

        topBarMachine.onBoxSwitched()
        topBarMachine.attachSession(InputTarget.HOST_EDITOR, managed.sessionId, managed.session, policy)
        renderTopBarState(topBarMachine.uiState.value)

        suffixSuggester.onCommitBoundary()

        val kbd = keyboardView
        if (kbd != null) {
            kbd.shiftController.onBoxSwitched()
            kbd.allowVoice = policy.allowVoice
            kbd.isComposing = false
            kbd.mode = when (policy.defaultKeyboard) {
                DefaultKeyboardKind.EN_26 -> KeyboardMode.EN_26
                DefaultKeyboardKind.NUM_123 -> KeyboardMode.EN_26 // Fallback until Agent-4 wires 123 panel
                DefaultKeyboardKind.RESTORE_LAST -> lastUserMode
            }
            refreshAutoCaps()
            kbd.invalidate()
        }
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
        refreshAutoCaps()
    }

    fun onFinishInputView(finishingInput: Boolean) {
        val now = SystemClock.elapsedRealtime()
        pcmRecorder.stop()
        voiceController.onExternalOrManualEdit(editorGuard.currentTarget(), "FINISH_INPUT_VIEW")
        voiceOverlayView?.hideOverlay()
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
            val ch = ('a' + (keyCode - KeyEvent.KEYCODE_A)).toString()
            val batch = topBarMachine.onKeyInput(
                key = KeyInput.PhysicalKey(ch, SystemClock.elapsedRealtime().toULong()),
                target = target,
            )
            kbd.isComposing = batch != null && (batch.activeDisplayPath.isNotEmpty() || batch.hasOddTailKey)
            return true
        }

        return when (keyCode) {
            KeyEvent.KEYCODE_SPACE -> {
                if (topBarMachine.uiState.value.composingPhase != com.typeneo.ime.topbar.ComposingPhase.IDLE) {
                    topBarMachine.submitIntent(PendingIntentKind.SPACE_COMMIT, target = target)
                    true
                } else {
                    false
                }
            }

            KeyEvent.KEYCODE_DEL -> {
                if (topBarMachine.onBackspaceKeyInComposing(target = target)) {
                    true
                } else {
                    false
                }
            }

            else -> false
        }
    }

    fun onDestroy() {
        engineAdapter.endAllSessions(SystemClock.elapsedRealtime())
        engineAdapter.close()
        scope.cancel()
    }

    private fun createKeyboardListener(): KeyboardEventListener = object : KeyboardEventListener {
        override fun onSoftKeyDown() {
            topBarMachine.onActionDown()
        }

        override fun onSoftKeyUpOrCancel() {
            topBarMachine.onActionUpOrCancel()
        }

        override fun onZh14LetterKey(keyId: String, normX: Float, normY: Float) {
            val key = KeyInput.SoftKeyTouch(keyId, normX, normY, SystemClock.elapsedRealtime().toULong())
            val batch = topBarMachine.onKeyInput(key)
            keyboardView?.isComposing = batch != null && (batch.activeDisplayPath.isNotEmpty() || batch.hasOddTailKey)
        }

        override fun onEn26LetterKey(ch: String) {
            val target = editorGuard.currentTarget()
            editorGuard.commitText(target, ch, 1)
            evaluateSuffixAfterInput(ch)
            refreshAutoCaps()
        }

        override fun onPunctuationKey(text: String) {
            topBarMachine.submitIntent(PendingIntentKind.PUNCTUATION_AFTER_COMMIT, payload = text)
            evaluateSuffixAfterInput(text)
            refreshAutoCaps()
        }

        override fun onSwipeUpSymbol(symbol: String) {
            topBarMachine.submitIntent(PendingIntentKind.SWIPE_UP_SYMBOL_AFTER_COMMIT, payload = symbol)
            evaluateSuffixAfterInput(symbol)
            refreshAutoCaps()
        }

        override fun onSpaceTap() {
            topBarMachine.submitIntent(PendingIntentKind.SPACE_COMMIT)
            refreshAutoCaps()
        }

        override fun onSpaceCursorSwipe(deltaSteps: Int) {
            editorGuard.moveCursorByGraphemes(editorGuard.currentTarget(), deltaSteps, extendSelection = false)
            refreshAutoCaps()
        }

        override fun onVoiceStart() {
            if (!currentPolicy.allowVoice) {
                Toast.makeText(service, "当前输入框已禁用语音输入", Toast.LENGTH_SHORT).show()
                return
            }
            val overlay = voiceOverlayView ?: return
            overlay.syncLanguages(prefStore.prefs.value)
            overlay.showOverlay()
            voiceController.startVoiceSession(
                hotwordProvider = { _ -> emptyList() },
                onAsrHandleReady = { txn, handle ->
                    pcmRecorder.start(txn.voiceTxnId, txn.captureId, handle)
                },
            )
        }

        override fun onVoiceMove(rawX: Float, rawY: Float) {
            voiceOverlayView?.handlePointerMove(rawX, rawY)
        }

        override fun onVoiceEnd(cancelled: Boolean) {
            val overlay = voiceOverlayView ?: return
            val selected = if (cancelled) {
                overlay.handlePointerCancel()
            } else {
                overlay.activeAction
            }
            pcmRecorder.stop()
            if (cancelled || selected == com.typeneo.ime.voice.VoiceOrbAction.CANCEL) {
                voiceController.cancel("VOICE_END_CANCEL")
            } else {
                val lang = when (selected) {
                    com.typeneo.ime.voice.VoiceOrbAction.TRANSLATE_LEFT -> prefStore.prefs.value.voiceLeftLang
                    com.typeneo.ime.voice.VoiceOrbAction.TRANSLATE_RIGHT -> prefStore.prefs.value.voiceRightLang
                    else -> null
                }
                voiceController.finishRecording(selected?.toVoicePostActionOrNull(), targetLangCode = lang)
            }
            overlay.hideOverlay()
        }

        override fun onBackspaceTap() {
            if (!topBarMachine.onBackspaceKeyInComposing()) {
                val target = editorGuard.currentTarget()
                editorGuard.deleteGraphemesBefore(target, GraphemeCount(1))
                val sg = suffixSuggester.onBackspace(
                    policy = currentPolicy,
                    isEmailBox = isEmailBox(currentEditorInfo),
                    isUriBox = isUriBox(currentEditorInfo),
                    readBeforeCursor = { max -> editorGuard.getTextBeforeCursor(target, max) },
                )
                topBarMachine.updateSuffixSuggestion(sg)
                refreshAutoCaps()
            }
        }

        override fun onBackspaceClearComposing() {
            topBarMachine.onClearComposingWithSnapshot()
            keyboardView?.isComposing = false
        }

        override fun onBackspaceUndoClear() {
            val batch = topBarMachine.onUndoClear()
            keyboardView?.isComposing = batch != null && (batch.activeDisplayPath.isNotEmpty() || batch.hasOddTailKey)
        }

        override fun onIdleLeftSwipeBlocked() {
            Toast.makeText(service, "无待定编码（左滑不会误删草稿）", Toast.LENGTH_SHORT).show()
        }

        override fun onToggleLanguage() {
            val kbd = keyboardView ?: return
            if (kbd.mode == KeyboardMode.ZH_14) {
                topBarMachine.submitIntent(PendingIntentKind.SWITCH_TO_EN)
            } else {
                kbd.mode = KeyboardMode.ZH_14
                lastUserMode = KeyboardMode.ZH_14
            }
        }

        override fun onOpenSubPanel(panelId: SubPanelId) {
            topBarMachine.submitIntent(PendingIntentKind.SWITCH_SUB_PANEL, targetPanel = panelId)
        }

        override fun onEnterOrResetKey() {
            if (topBarMachine.uiState.value.composingPhase != com.typeneo.ime.topbar.ComposingPhase.IDLE) {
                topBarMachine.onClearComposingWithSnapshot()
                keyboardView?.isComposing = false
            } else {
                topBarMachine.submitIntent(PendingIntentKind.ENTER_ACTION)
            }
        }

        override fun onSyllableRailSelected(code: String) {
            val slot = topBarMachine.uiState.value.tempSyllableSlot ?: 0
            topBarMachine.onLockSyllable(slot, code)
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
        engineAdapter.updatePolicy(InputTarget.HOST_EDITOR, policy)
        topBarMachine.updatePolicy(InputTarget.HOST_EDITOR, policy)

        keyboardView?.apply {
            heightTier = prefs.heightTier
            layoutPref = prefs.layout
            sylRailPolicy = prefs.sylRailPolicy
            handMode = prefs.handMode
            isDark = prefs.darkMode
            keyFontScale = prefs.keyFontScale
            allowVoice = policy.allowVoice
        }
        subPanelContainer?.let { host ->
            val targetH = KeyboardCanvasView.keyAreaHeightPx(prefs.heightTier, service.resources.displayMetrics.density)
            if (host.layoutParams?.height != targetH) {
                host.layoutParams = host.layoutParams?.apply { height = targetH }
                    ?: LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, targetH)
            }
        }
        voiceOverlayView?.syncLanguages(prefs)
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
            SubPanelId.NUMPAD_123 -> Numpad123PanelView(
                service,
                Numpad123Controller(originatingTarget, editorGuard, subPanelHost),
                tokens,
            )

            SubPanelId.SYMBOLS -> SymbolsPanelView(
                service,
                SymbolsPanelController(originatingTarget, editorGuard, subPanelHost),
                tokens,
            )

            SubPanelId.EMOJI -> EmojiPanelView(
                service,
                EmojiPanelController(originatingTarget, editorGuard, subPanelHost),
                tokens,
            )

            SubPanelId.CURSOR_EDIT -> CursorPanelView(
                service,
                CursorPanelController(originatingTarget, editorGuard, clipboardStore, systemClipboard, subPanelHost),
                tokens,
            )

            SubPanelId.CLIPBOARD -> ClipboardPanelView(
                service,
                ClipboardPanelController(
                    originatingTarget = originatingTarget,
                    dispatcher = editorGuard,
                    clipboardStore = clipboardStore,
                    subPanelHost = subPanelHost,
                    onLaunchBigBang = { text, target ->
                        showBigBangPanel(text, target)
                    },
                ),
                tokens,
            )

            SubPanelId.BIG_BANG -> {
                val sample = clipboardStore.listByBucket(com.typeneo.contracts.ClipboardBucket.RECENT, 1)
                    .firstOrNull()?.text ?: ""
                showBigBangPanel(sample, originatingTarget)
                return
            }

            SubPanelId.QUICK_MENU -> QuickMenuPanelView(
                service,
                QuickMenuController(
                    originatingTarget = originatingTarget,
                    prefStore = prefStore,
                    phraseStore = phraseStore,
                    dispatcher = editorGuard,
                    subPanelHost = subPanelHost,
                    feedbackController = keyFeedbackController,
                    callbacks = object : QuickMenuCallbacks {
                        override fun onOpenSettings() {
                            val intent = Intent(service, SettingsActivity::class.java).apply {
                                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                            }
                            runCatching { service.startActivity(intent) }
                        }

                        override fun onOpenByokSettings() = onOpenSettings()
                    },
                ),
                tokens,
            )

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
                )
                ctrl.open()
                RewritePanelView(service, ctrl, tokens)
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
                    onTargetChanged = { nextTarget -> editorGuard.switchTarget(nextTarget) },
                ).also { askController = it }
                ctrl.open()
                AskAiPanelView(service, ctrl, tokens)
            }

            else -> return
        }

        activeSubPanel = panelId
        val targetH = KeyboardCanvasView.keyAreaHeightPx(
            prefStore.prefs.value.heightTier,
            service.resources.displayMetrics.density,
        )
        host.layoutParams = host.layoutParams?.apply { height = targetH }
            ?: LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, targetH)
        host.removeAllViews()
        host.addView(
            view,
            FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT,
            ),
        )
        host.visibility = View.VISIBLE
        keyboardView?.visibility = if (panelId == SubPanelId.ASK_AI) View.VISIBLE else View.GONE
    }

    private fun showBigBangPanel(sourceText: String, target: InputTarget) {
        val host = subPanelContainer ?: return
        val tokens = currentThemeTokens()
        val ctrl = BigBangSelectionController(target, sourceText)
        val view = BigBangPanelView(service, ctrl, editorGuard, clipboardStore, systemClipboard, subPanelHost, tokens)
        activeSubPanel = SubPanelId.BIG_BANG
        val targetH = KeyboardCanvasView.keyAreaHeightPx(
            prefStore.prefs.value.heightTier,
            service.resources.displayMetrics.density,
        )
        host.layoutParams = host.layoutParams?.apply { height = targetH }
            ?: LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, targetH)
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

    private fun renderTopBarState(state: TopBarUiState) {
        val candRow = candidateRow ?: return
        val badge = badgeView ?: return
        val pyStrip = pinyinStripView ?: return
        val tempBar = tempSylBarView ?: return
        val density = service.resources.displayMetrics.density

        keyboardView?.isComposing = state.composingPhase != com.typeneo.ime.topbar.ComposingPhase.IDLE

        // Partitioned incognito / password badge
        if (state.badgeText != null) {
            badge.text = state.badgeText
            badge.visibility = View.VISIBLE
        } else {
            badge.visibility = View.GONE
        }

        // TopBar single-row content
        candRow.removeAllViews()
        when (state.mode) {
            TopBarMode.CANDIDATE -> {
                for (cand in state.candidates) {
                    val isDefault = cand.candidateId.toLong() == state.defaultCandidateId
                    val btn = TextView(service).apply {
                        text = cand.text
                        textSize = if (isDefault) 17f else 16f
                        setTextColor(if (isDefault) 0xFF2B7BF4.toInt() else 0xFF1A1D22.toInt())
                        setPadding(dp(10, density), dp(4, density), dp(10, density), dp(4, density))
                        setOnClickListener {
                            topBarMachine.onCandidateClicked(cand.candidateId.toLong())
                        }
                    }
                    candRow.addView(btn)
                }
            }

            TopBarMode.SUFFIX_SUGGEST -> {
                val sg = state.suffixSuggestion
                if (sg != null) {
                    for (item in sg.items) {
                        val chip = TextView(service).apply {
                            text = item
                            textSize = 14f
                            setTextColor(0xFF1A1D22.toInt())
                            setPadding(dp(10, density), dp(4, density), dp(10, density), dp(4, density))
                            setOnClickListener {
                                topBarMachine.onSuffixAccepted(item)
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
                    setTextColor(if (prefStore.prefs.value.darkMode) 0xFFECEFF4.toInt() else 0xFF1A1D22.toInt())
                    setPadding(dp(8, density), 0, dp(8, density), 0)
                    layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
                }
                val backBtn = TextView(service).apply {
                    text = "返回"
                    textSize = 12.5f
                    setTextColor(0xFF2B7BF4.toInt())
                    gravity = Gravity.CENTER
                    setPadding(dp(12, density), dp(4, density), dp(12, density), dp(4, density))
                    setOnClickListener { subPanelHost.closeToActiveKeyboard() }
                }
                candRow.addView(title)
                candRow.addView(backBtn)
            }

            TopBarMode.IDLE -> {
                val isDark = prefStore.prefs.value.darkMode
                val iconColor = if (isDark) 0xFFECEFF4.toInt() else 0xFF1A1D22.toInt()
                val toolbarIds = prefStore.prefs.value.toolbarItemIds
                for (id in toolbarIds) {
                    val (label, action) = idleToolbarItemSpec(id)
                    val btn = TextView(service).apply {
                        text = label
                        textSize = 16f
                        gravity = Gravity.CENTER
                        setTextColor(iconColor)
                        contentDescription = id
                        layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 1f)
                        isEnabled = when (id) {
                            "rewrite" -> currentPolicy.allowRewrite
                            "ask" -> currentPolicy.allowAskAi
                            "clip" -> currentPolicy.allowClipAutoPresent
                            else -> true
                        }
                        alpha = if (isEnabled) 0.9f else 0.25f
                        setOnClickListener { action() }
                    }
                    candRow.addView(btn)
                }
            }
        }

        // Floating pinyin strip
        pyStrip.removeAllViews()
        if (state.pinyinSegments.isNotEmpty()) {
            pyStrip.visibility = View.VISIBLE
            for (seg in state.pinyinSegments) {
                val tv = TextView(service).apply {
                    text = seg.display
                    textSize = 13f
                    setTextColor(if (seg.isLocked || seg.isPinned || seg.isEditing) 0xFF2B7BF4.toInt() else 0xFF1A1D22.toInt())
                    setPadding(dp(6, density), dp(2, density), dp(6, density), dp(2, density))
                    if (!seg.isOddTail) {
                        setOnClickListener { topBarMachine.openSpotEdit(seg.slot) }
                    }
                }
                pyStrip.addView(tv)
            }
        } else {
            pyStrip.visibility = View.GONE
        }

        // Non-shrinking floating temporary syllable bar
        tempBar.removeAllViews()
        if (state.showTempSyllableBar && state.tempSyllableSlot != null) {
            tempBar.visibility = View.VISIBLE
            for (opt in state.tempSyllableOptions) {
                val tv = TextView(service).apply {
                    text = opt.displayPinyin
                    textSize = 12f
                    setTextColor(if (opt.isLocked) Color.WHITE else 0xFF1A1D22.toInt())
                    setPadding(dp(8, density), dp(4, density), dp(8, density), dp(4, density))
                    setOnClickListener {
                        topBarMachine.onLockSyllable(state.tempSyllableSlot, opt.code)
                        topBarMachine.closeSpotEdit()
                    }
                }
                tempBar.addView(tv)
            }
        } else {
            tempBar.visibility = View.GONE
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

    private fun openToolPanel(panelId: SubPanelId) {
        topBarMachine.openSubPanelHeader(panelId, panelLabel(panelId))
        subPanelHost.openPanel(panelId, preserveTarget = true)
    }

    private fun idleToolbarItemSpec(id: String): Pair<String, () -> Unit> = when (id) {
        "menu" -> "⊞" to { openToolPanel(SubPanelId.QUICK_MENU) }
        "emoji" -> "☺" to { openToolPanel(SubPanelId.EMOJI) }
        "cursor" -> "✛" to { openToolPanel(SubPanelId.CURSOR_EDIT) }
        "clip" -> "剪" to { openToolPanel(SubPanelId.CLIPBOARD) }
        "rewrite" -> "✨" to { openToolPanel(SubPanelId.REWRITE) }
        "ask" -> "✦" to { openToolPanel(SubPanelId.ASK_AI) }
        "hide" -> "⌄" to { service.requestHideSelf(0) }
        else -> id.take(1) to { Unit }
    }

    private fun dp(value: Int, density: Float): Int = (value * density).roundToInt()
}

private fun createDefaultRustEngineBridge(service: InputMethodService): ImeCoreEngineBridge {
    System.setProperty("uniffi.component.rust_ime_core.libraryOverride", "rust_ime_core")
    val assetFiles = listOf("asset_manifest.json", "core.tndat1", "lm.tngm1", "en_whitelist.tnenw1")
    val coreDir = File(service.filesDir, "core_assets").apply { mkdirs() }
    val dataDir = File(service.filesDir, "typeneo_data").apply { mkdirs() }

    for (name in assetFiles) {
        val outFile = File(coreDir, name)
        val assetBytes = service.assets.open("core_assets/$name").use { it.readBytes() }
        if (!outFile.isFile || outFile.length() != assetBytes.size.toLong()) {
            outFile.writeBytes(assetBytes)
        }
    }

    val manifestFile = File(coreDir, "asset_manifest.json")
    val activeRestore = File(dataDir, "active_restore.json").takeIf { it.isFile }?.absolutePath
    val core = uniffi.rust_ime_core.TypeNeoCore(
        dataDir = dataDir.absolutePath,
        coreManifestPath = manifestFile.absolutePath,
        activeRestoreJsonPath = activeRestore,
    )
    Log.i("TypeNeo", "Loaded Rust TypeNeoCore from ${manifestFile.absolutePath}")
    return UniffiImeCoreEngineBridge(core)
}
