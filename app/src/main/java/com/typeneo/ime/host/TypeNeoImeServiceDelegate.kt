package com.typeneo.ime.host

import android.graphics.Color
import android.graphics.drawable.GradientDrawable
import android.inputmethodservice.InputMethodService
import android.os.SystemClock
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
import com.typeneo.contracts.DefaultKeyboardKind
import com.typeneo.contracts.GraphemeCount
import com.typeneo.contracts.InputCapabilityPolicy
import com.typeneo.contracts.InputTarget
import com.typeneo.contracts.PendingIntentKind
import com.typeneo.contracts.SubPanelId
import com.typeneo.contracts.TypeNeoPrefs
import com.typeneo.di.PolicySynthesizer
import com.typeneo.di.InMemoryPrefStore
import com.typeneo.ime.guard.AndroidInputConnectionPort
import com.typeneo.ime.guard.EditorGuard
import com.typeneo.ime.keyboard.EnShiftState
import com.typeneo.ime.keyboard.KeyboardCanvasView
import com.typeneo.ime.keyboard.KeyboardEventListener
import com.typeneo.ime.keyboard.KeyboardMode
import com.typeneo.ime.keyboard.SwipeBubbleOverlay
import com.typeneo.ime.topbar.SuffixSuggester
import com.typeneo.ime.topbar.TopBarActionCallbacks
import com.typeneo.ime.topbar.TopBarMode
import com.typeneo.ime.topbar.TopBarStateMachine
import com.typeneo.ime.topbar.TopBarUiState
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
    private val engineFactory: () -> ImeCoreEngineBridge = { NoOpImeCoreEngineBridge() },
) {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)

    private val engineBridge: ImeCoreEngineBridge = try {
        engineFactory()
    } catch (_: UnsatisfiedLinkError) {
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

    val editorGuard: EditorGuard = EditorGuard(
        initialPolicy = initialPolicy,
        clockMs = { SystemClock.elapsedRealtime() },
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

        // Non-shrinking floating temporary syllable strip (renders above keys without shifting key centers)
        val tempSylBar = LinearLayout(service).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(8, density), dp(4, density), dp(8, density), dp(4, density))
            setBackgroundColor(if (prefs.darkMode) 0xEE1B1F27.toInt() else 0xEEFFFFFF.toInt())
            visibility = View.GONE
        }

        // Floating pinyin strip container
        val pyStrip = LinearLayout(service).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(8, density), dp(2, density), dp(8, density), dp(2, density))
            setBackgroundColor(if (prefs.darkMode) 0xEE1D212A.toInt() else 0xEEF4F6F8.toInt())
            visibility = View.GONE
        }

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
        root.addView(column)

        // Outer floating pinyin & temp syllable stack positioned at TopBar edge
        val floatStack = LinearLayout(service).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.TOP,
            ).apply {
                topMargin = dp(KeyboardCanvasView.HAIRLINE_HEIGHT_DP, density)
            }
        }
        floatStack.addView(pyStrip)
        floatStack.addView(tempSylBar)
        root.addView(floatStack)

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

        rootFrame = root
        topBarRow = topBar
        candidateRow = candRow
        badgeView = badge
        pinyinStripView = pyStrip
        tempSylBarView = tempSylBar
        swipeBubbleView = bubble
        keyboardView = kbd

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
        editorGuard.switchTarget(InputTarget.HOST_EDITOR)

        topBarMachine.onBoxSwitched()
        topBarMachine.attachSession(InputTarget.HOST_EDITOR, managed.sessionId, managed.session, policy)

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
        topBarMachine.onBoxSwitched()
        editorGuard.detachHost()
        engineAdapter.endAllSessions(now)
        swipeBubbleView?.visibility = View.GONE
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
            // Voice overlay wired by A3-04 / VoiceOverlayView
        }

        override fun onVoiceMove(rawX: Float, rawY: Float) = Unit

        override fun onVoiceEnd(cancelled: Boolean) = Unit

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
                    setTextColor(0xFF1A1D22.toInt())
                    setPadding(dp(8, density), 0, dp(8, density), 0)
                }
                candRow.addView(title)
            }

            TopBarMode.IDLE -> {
                val hint = TextView(service).apply {
                    text = state.statusHint ?: "TypeNeo"
                    textSize = 13f
                    setTextColor(0xFF88909C.toInt())
                    setPadding(dp(8, density), 0, dp(8, density), 0)
                }
                candRow.addView(hint)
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

    private fun dp(value: Int, density: Float): Int = (value * density).roundToInt()
}
