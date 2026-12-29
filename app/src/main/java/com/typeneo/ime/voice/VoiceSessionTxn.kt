package com.typeneo.ime.voice

import com.typeneo.contracts.AsrRouterPort
import com.typeneo.contracts.AsrScopeTag
import com.typeneo.contracts.AsrSessionHandle
import com.typeneo.contracts.AsrStreamListener
import com.typeneo.contracts.InputActionDispatcher
import com.typeneo.contracts.InputTarget
import com.typeneo.contracts.Utf16Range
import com.typeneo.contracts.VoicePostAction
import com.typeneo.contracts.VoiceTerminalState
import com.typeneo.ime.scene.AppSceneKind
import com.typeneo.ime.scene.AppSceneProfile
import com.typeneo.ime.scene.AppSceneProfileResolver
import com.typeneo.contracts.WriteOutcome
import com.typeneo.contracts.WriteResult
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledExecutorService
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong

/**
 * Lifecycle stage for a single [VoiceSessionTxn] (Table 3.1).
 */
enum class VoiceSessionStage {
    RECORDING,
    ASR_FINALIZING,
    LLM_WAITING,
    COMMITTED,
    CANCELLED,
    ASR_INCOMPLETE_NO_AUTO_COMMIT,
    POST_PROCESS_FALLBACK_RAW,
    INTERRUPTED,
}

/**
 * Cancellable handle returned by [VoiceScheduler].
 */
interface VoiceCancellable {
    fun cancel()
}

/**
 * Injectable timer abstraction so 3s ASR finish deadline and 4s post-process timeout
 * are 100% deterministic in JVM unit tests without real sleeps.
 */
interface VoiceScheduler {
    fun schedule(delayMs: Long, task: Runnable): VoiceCancellable
}

/**
 * Default daemon-thread [VoiceScheduler] for production runtime.
 */
class ExecutorVoiceScheduler(
    private val executor: ScheduledExecutorService = Executors.newSingleThreadScheduledExecutor { r ->
        Thread(r, "typeneo-voice-txn-timer").apply { isDaemon = true }
    },
) : VoiceScheduler {
    override fun schedule(delayMs: Long, task: Runnable): VoiceCancellable {
        val future: ScheduledFuture<*> = executor.schedule(task, delayMs.coerceAtLeast(1L), TimeUnit.MILLISECONDS)
        return object : VoiceCancellable {
            override fun cancel() {
                future.cancel(false)
            }
        }
    }

    fun shutdown() {
        executor.shutdownNow()
    }
}

/**
 * Immutable snapshot describing the single mutually exclusive terminal outcome
 * of a [VoiceSessionTxn] (Table 3.2).
 */
data class VoiceTerminalEvent(
    val sessionId: Long,
    val voiceTxnId: Long,
    val captureId: Long,
    val target: InputTarget,
    val terminalState: VoiceTerminalState,
    val action: VoicePostAction?,
    val committedText: String? = null,
    val restoredComposing: Boolean = false,
    val manualKeepCandidate: String? = null,
    val askAiPrompt: String? = null,
    val handedOffToAskAi: Boolean = false,
    val usedRouteLabel: String? = null,
    val notice: String? = null,
    val reason: String,
    val hostWriteCount: Int,
)

/**
 * Callbacks surfaced to the IME UI / AskPanel host by [VoiceSessionController].
 */
interface VoiceSessionObserver {
    fun onPartialPreview(voiceTxnId: Long, captureId: Long, text: String, hostSupportsComposing: Boolean) {}
    fun onStageChanged(txn: VoiceSessionTxn) {}
    fun onAskAiHandoff(sessionId: Long, voiceTxnId: Long, transcript: String) {}
    fun onTerminal(event: VoiceTerminalEvent) {}
}

/**
 * Transaction state record strictly separating [sessionId], [voiceTxnId], and [captureId]
 * (Table 3.1).
 */
data class VoiceSessionTxn(
    val sessionId: Long,
    val voiceTxnId: Long,
    val captureId: Long,
    val target: InputTarget,
    val policyRev: Long,
    val hostSupportsComposing: Boolean,
    val origSelectedText: String,
    val origRange: Utf16Range,
    val composingRange: Utf16Range? = null,
    val wroteComposing: Boolean = false,
    val expectedEditVersion: Long = 0L,
    val stage: VoiceSessionStage = VoiceSessionStage.RECORDING,
    val selectedAction: VoicePostAction? = null,
    val targetLangCode: String? = null,
    val partialText: String = "",
    val finalAsrText: String? = null,
    val asrStopDeadlineMs: Long? = null,
    val asrFinalReadyMs: Long? = null,
    val terminalState: VoiceTerminalState? = null,
    val hostWriteCount: Int = 0,
) {
    val isTerminated: Boolean
        get() = terminalState != null
}

/**
 * Coordinates the 5 mutually exclusive voice terminal states defined in Table 3.2:
 *
 * 1. [VoiceTerminalState.CANCELLED]: cancel / permission-interrupt / pointercancel /
 *    leave-zone / no-voice -> restores composing ONLY if `wroteComposing == true` and
 *    this txn still owns the range.
 * 2. [VoiceTerminalState.ASR_INCOMPLETE_NO_AUTO_COMMIT]: ASR incomplete / disconnect /
 *    EPIPE / 3s deadline -> NEVER auto-commits partial transcript; clears composing if
 *    owned and surfaces `manualKeepCandidate`.
 * 3. [VoiceTerminalState.POST_PROCESS_FALLBACK_RAW]: ASR final ready, post-process fails
 *    or 4s timeout -> commits final raw ASR ONCE with explicit notice; late responses dropped.
 * 4. `ASK_AI` handoff: waits for ASR final transcript, restores host composing if owned,
 *    invokes [VoiceSessionObserver.onAskAiHandoff], terminates as [VoiceTerminalState.COMMITTED].
 * 5. [VoiceTerminalState.INTERRUPTED]: ANY manual/external edit (including first Chinese
 *    soft-key push, space swipe, emoji backspace, cursor op, send draft, box/target switch)
 *    immediately cancels pending waits and NEVER writes or restores stale ranges.
 *
 * Non-composing host rule (`policy.hostSupportsComposing == false`):
 * - NEVER calls `setComposingText()` or `commitText()` during streaming partials or release;
 * - Calls `commitText()` EXACTLY ONCE only after the final result is settled.
 */
class VoiceSessionController(
    private val dispatcher: InputActionDispatcher,
    private val asrRouter: AsrRouterPort,
    private val observer: VoiceSessionObserver = object : VoiceSessionObserver {},
    private val scheduler: VoiceScheduler = ExecutorVoiceScheduler(),
    private val clockMs: () -> Long = { System.nanoTime() / 1_000_000L },
    private val asrFinishDeadlineMs: Long = DEFAULT_ASR_FINISH_DEADLINE_MS,
    private val postProcessTimeoutMs: Long = DEFAULT_POST_PROCESS_TIMEOUT_MS,
    private val sceneProfileProvider: () -> AppSceneProfile = {
        AppSceneProfileResolver.profileForKind(AppSceneKind.GENERAL)
    },
) {
    private val lock = Any()
    // Disjoint numeric domains so a swapped sessionId / voiceTxnId / captureId can never collide.
    private val voiceTxnSeq = AtomicLong(1_000_000L)
    private val captureSeq = AtomicLong(1_000_000_000L)

    private var activeTxn: VoiceSessionTxn? = null
    private var asrDeadlineHandle: VoiceCancellable? = null
    private var postProcessTimeoutHandle: VoiceCancellable? = null

    /** Retains the last incomplete partial for explicit user-initiated keep action. */
    private var lastManualKeep: ManualKeepRecord? = null

    private data class ManualKeepRecord(
        val sessionId: Long,
        val target: InputTarget,
        val text: String,
    )

    val currentTxn: VoiceSessionTxn?
        get() = synchronized(lock) { activeTxn }

    val lastManualKeepCandidate: String?
        get() = synchronized(lock) { lastManualKeep?.text }

    /**
     * Starts a brand-new voice transaction with distinct [voiceTxnId] and [captureId],
     * scoped to the current host [InputTarget] and [sessionId].
     */
    fun startVoiceSession(
        hotwordProvider: (scope: AsrScopeTag) -> List<String> = { emptyList() },
        onAsrHandleReady: ((VoiceSessionTxn, AsrSessionHandle) -> Unit)? = null,
    ): VoiceSessionTxn {
        val target = dispatcher.currentTarget()
        val policy = dispatcher.currentPolicy()
        val snap = dispatcher.snapshot(target)

        val origSel = snap.selection ?: Utf16Range(0, 0)
        val normStart = minOf(origSel.start, origSel.end)
        val normEnd = maxOf(origSel.start, origSel.end)
        val origRange = Utf16Range(normStart, normEnd)

        val origSelectedText = if (normEnd > normStart) {
            when (val selected = dispatcher.getSelectedText(target)) {
                is com.typeneo.contracts.ReadResult.Ok -> selected.text
                else -> ""
            }
        } else {
            ""
        }

        val txn = VoiceSessionTxn(
            sessionId = snap.sessionId,
            voiceTxnId = voiceTxnSeq.getAndIncrement(),
            captureId = captureSeq.getAndIncrement(),
            target = target,
            policyRev = policy.policyRev,
            hostSupportsComposing = policy.hostSupportsComposing,
            origSelectedText = origSelectedText,
            origRange = origRange,
            composingRange = null,
            wroteComposing = false,
            expectedEditVersion = snap.editVersion,
            stage = VoiceSessionStage.RECORDING,
        )

        // Any prior uncommitted voice txn is strictly interrupted and replaced atomically
        // so synchronous observers (e.g. Dispatchers.Main.immediate) already see the new txn.
        val priorInterrupt: Triple<VoiceTerminalEvent, Pair<Long, Long>?, Long?>? = synchronized(lock) {
            val interrupted = if (activeTxn != null && activeTxn?.isTerminated == false) {
                interruptLocked("NEW_VOICE_SESSION_STARTED")
            } else {
                null
            }
            lastManualKeep = null
            activeTxn = txn
            interrupted
        }
        priorInterrupt?.let { (event, cancelAsr, cancelPostTxnId) ->
            cancelAsr?.let { (vId, cId) -> asrRouter.cancelSession(vId, cId) }
            cancelPostTxnId?.let { vId -> asrRouter.cancelVoicePostProcess(vId) }
            observer.onTerminal(event)
        }
        observer.onStageChanged(txn)

        val listener = createAsrListener(
            expectedSessionId = txn.sessionId,
            expectedVoiceTxnId = txn.voiceTxnId,
            expectedCaptureId = txn.captureId,
        )

        val handle = asrRouter.startSession(
            sessionId = txn.sessionId,
            voiceTxnId = txn.voiceTxnId,
            captureId = txn.captureId,
            hotwordProvider = hotwordProvider,
            listener = listener,
        )
        onAsrHandleReady?.invoke(currentTxn ?: txn, handle)

        return synchronized(lock) { activeTxn ?: txn }
    }

    /**
     * Called when the user releases on one of the 5 orbs (or the base release pad).
     * `action == null` represents releasing on the pad / neutral area (`DIRECT_RAW`).
     */
    fun finishRecording(
        action: VoicePostAction? = VoicePostAction.DIRECT_RAW,
        targetLangCode: String? = null,
    ) {
        val resolvedAction = action ?: VoicePostAction.DIRECT_RAW
        var shouldStartFinishAudio = false
        var shouldRunPostProcessWithFinal: String? = null
        var shouldAskAiWithFinal: String? = null
        var voiceTxnId = 0L
        var captureId = 0L
        var sessionId = 0L

        synchronized(lock) {
            val txn = activeTxn ?: return
            if (txn.isTerminated) return
            if (txn.stage != VoiceSessionStage.RECORDING) return

            voiceTxnId = txn.voiceTxnId
            captureId = txn.captureId
            sessionId = txn.sessionId

            val finalAlready = txn.finalAsrText
            if (finalAlready != null) {
                if (resolvedAction == VoicePostAction.ASK_AI) {
                    shouldAskAiWithFinal = finalAlready
                    activeTxn = txn.copy(
                        selectedAction = resolvedAction,
                        targetLangCode = targetLangCode,
                        stage = VoiceSessionStage.LLM_WAITING,
                    )
                } else {
                    shouldRunPostProcessWithFinal = finalAlready
                    activeTxn = txn.copy(
                        selectedAction = resolvedAction,
                        targetLangCode = targetLangCode,
                        stage = VoiceSessionStage.LLM_WAITING,
                    )
                }
            } else {
                val deadlineAt = clockMs() + asrFinishDeadlineMs
                val updated = txn.copy(
                    selectedAction = resolvedAction,
                    targetLangCode = targetLangCode,
                    stage = VoiceSessionStage.ASR_FINALIZING,
                    asrStopDeadlineMs = deadlineAt,
                )
                activeTxn = updated
                shouldStartFinishAudio = true
                scheduleAsrDeadlineLocked(updated)
            }
            activeTxn?.let { observer.onStageChanged(it) }
        }

        if (shouldStartFinishAudio) {
            asrRouter.finishAudio(voiceTxnId, captureId, asrFinishDeadlineMs)
        } else if (shouldAskAiWithFinal != null) {
            completeAskAiHandoff(sessionId, voiceTxnId, captureId, shouldAskAiWithFinal!!)
        } else if (shouldRunPostProcessWithFinal != null) {
            dispatchPostProcess(sessionId, voiceTxnId, captureId, resolvedAction, targetLangCode, shouldRunPostProcessWithFinal!!)
        }
    }

    /**
     * Explicit cancel (center cancel orb, permission interrupt, `pointercancel`, leave-zone, or no-voice).
     * Restores composing range ONLY if `wroteComposing == true` and this transaction still owns the range.
     */
    fun cancel(reason: String = "EXPLICIT_CANCEL") {
        val terminalEvent: VoiceTerminalEvent
        val cancelAsr: Pair<Long, Long>?
        val cancelPostTxnId: Long?

        synchronized(lock) {
            val txn = activeTxn ?: return
            if (txn.isTerminated) return

            cancelTimersLocked()
            cancelAsr = if (txn.stage == VoiceSessionStage.RECORDING || txn.stage == VoiceSessionStage.ASR_FINALIZING) {
                txn.voiceTxnId to txn.captureId
            } else {
                null
            }
            cancelPostTxnId = if (txn.stage == VoiceSessionStage.LLM_WAITING) txn.voiceTxnId else null

            val restored = restoreComposingIfOwnedLocked(txn)
            val updated = txn.copy(
                stage = VoiceSessionStage.CANCELLED,
                terminalState = VoiceTerminalState.CANCELLED,
                wroteComposing = if (restored) false else txn.wroteComposing,
                composingRange = if (restored) null else txn.composingRange,
                hostWriteCount = txn.hostWriteCount + if (restored) 1 else 0,
            )
            activeTxn = updated
            terminalEvent = VoiceTerminalEvent(
                sessionId = updated.sessionId,
                voiceTxnId = updated.voiceTxnId,
                captureId = updated.captureId,
                target = updated.target,
                terminalState = VoiceTerminalState.CANCELLED,
                action = updated.selectedAction,
                restoredComposing = restored,
                reason = reason,
                hostWriteCount = updated.hostWriteCount,
            )
        }

        cancelAsr?.let { (vId, cId) -> asrRouter.cancelSession(vId, cId) }
        cancelPostTxnId?.let { vId -> asrRouter.cancelVoicePostProcess(vId) }
        observer.onTerminal(terminalEvent)
    }

    /**
     * Terminal state ⑤: MUST be called on ANY manual/external edit, including first Chinese
     * soft-key push, space swipe, emoji backspace, cursor op, send draft, box switch, or target switch.
     * Immediately stops pending wait and NEVER writes or restores stale ranges.
     */
    fun onExternalOrManualEdit(target: InputTarget, reason: String) {
        val result: Triple<VoiceTerminalEvent, Pair<Long, Long>?, Long?> = synchronized(lock) {
            val txn = activeTxn ?: return
            if (txn.isTerminated) return
            // Any edit on the active host or a box/target switch invalidates the pending txn.
            interruptLocked(reason) ?: return
        }
        result.second?.let { (vId, cId) -> asrRouter.cancelSession(vId, cId) }
        result.third?.let { vId -> asrRouter.cancelVoicePostProcess(vId) }
        observer.onTerminal(result.first)
    }

    /**
     * Convenience hook when the host box or [InputTarget] switches.
     */
    fun onSessionOrTargetSwitched(reason: String = "BOX_OR_TARGET_SWITCHED") {
        val result: Triple<VoiceTerminalEvent, Pair<Long, Long>?, Long?> = synchronized(lock) {
            val txn = activeTxn ?: return
            if (txn.isTerminated) {
                lastManualKeep = null
                return
            }
            lastManualKeep = null
            interruptLocked(reason) ?: return
        }
        result.second?.let { (vId, cId) -> asrRouter.cancelSession(vId, cId) }
        result.third?.let { vId -> asrRouter.cancelVoicePostProcess(vId) }
        observer.onTerminal(result.first)
    }

    /**
     * Called by [ImePcmRecorder] when the PCM write pipe encounters `IOException` / `EPIPE`.
     * Converges strictly to terminal state ② [VoiceTerminalState.ASR_INCOMPLETE_NO_AUTO_COMMIT].
     */
    fun onPipeError(voiceTxnId: Long, captureId: Long, reason: String) {
        transitionIncomplete(voiceTxnId, captureId, lastPartial = null, reason = reason)
    }

    /**
     * Explicit user action to keep the saved incomplete partial after
     * [VoiceTerminalState.ASR_INCOMPLETE_NO_AUTO_COMMIT].
     * Never called automatically.
     */
    fun manualKeepLastPartial(): WriteOutcome? {
        val record = synchronized(lock) {
            val rec = lastManualKeep ?: return null
            val currentSnap = dispatcher.snapshot(rec.target)
            if (dispatcher.currentTarget() != rec.target || currentSnap.sessionId != rec.sessionId) {
                lastManualKeep = null
                return null
            }
            lastManualKeep = null
            rec
        }
        return dispatcher.commitText(record.target, record.text, 1)
    }

    fun dismissManualKeep() {
        synchronized(lock) {
            lastManualKeep = null
        }
    }

    private fun createAsrListener(
        expectedSessionId: Long,
        expectedVoiceTxnId: Long,
        expectedCaptureId: Long,
    ): AsrStreamListener = object : AsrStreamListener {
        override fun onPartial(voiceTxnId: Long, captureId: Long, text: String) {
            if (voiceTxnId != expectedVoiceTxnId || captureId != expectedCaptureId) return
            val shouldPreview: Pair<Boolean, String>? = synchronized(lock) {
                val txn = activeTxn ?: return
                if (txn.isTerminated) return
                if (txn.sessionId != expectedSessionId || txn.voiceTxnId != expectedVoiceTxnId || txn.captureId != expectedCaptureId) return
                if (txn.stage != VoiceSessionStage.RECORDING && txn.stage != VoiceSessionStage.ASR_FINALIZING) return

                var updated = txn.copy(partialText = text)
                if (txn.hostSupportsComposing && isStillOwnedLocked(txn)) {
                    val outcome = dispatcher.setComposingText(txn.target, text)
                    if (outcome.result == WriteResult.COMMITTED) {
                        val afterSnap = dispatcher.snapshot(txn.target)
                        val compStart = txn.origRange.start
                        updated = updated.copy(
                            wroteComposing = true,
                            composingRange = Utf16Range(compStart, compStart + text.length),
                            expectedEditVersion = afterSnap.editVersion,
                            hostWriteCount = txn.hostWriteCount + 1,
                        )
                    }
                }
                activeTxn = updated
                updated.hostSupportsComposing to text
            }
            shouldPreview?.let { (composing, previewText) ->
                observer.onPartialPreview(expectedVoiceTxnId, expectedCaptureId, previewText, composing)
            }
        }

        override fun onFinal(
            voiceTxnId: Long,
            captureId: Long,
            finalText: String,
            readyMonotonicMs: Long,
        ) {
            if (voiceTxnId != expectedVoiceTxnId || captureId != expectedCaptureId) return
            var runPostAction: Pair<VoicePostAction, String?>? = null
            var runAskAi = false

            synchronized(lock) {
                val txn = activeTxn ?: return
                if (txn.isTerminated) return
                if (txn.sessionId != expectedSessionId || txn.voiceTxnId != expectedVoiceTxnId || txn.captureId != expectedCaptureId) return
                if (txn.stage != VoiceSessionStage.RECORDING && txn.stage != VoiceSessionStage.ASR_FINALIZING) return

                asrDeadlineHandle?.cancel()
                asrDeadlineHandle = null

                if (finalText.isBlank()) {
                    // No effective voice -> Terminal state ① CANCELLED
                    val restored = restoreComposingIfOwnedLocked(txn)
                    val cancelled = txn.copy(
                        stage = VoiceSessionStage.CANCELLED,
                        terminalState = VoiceTerminalState.CANCELLED,
                        asrFinalReadyMs = readyMonotonicMs,
                        wroteComposing = if (restored) false else txn.wroteComposing,
                        composingRange = if (restored) null else txn.composingRange,
                        hostWriteCount = txn.hostWriteCount + if (restored) 1 else 0,
                    )
                    activeTxn = cancelled
                    observer.onTerminal(
                        VoiceTerminalEvent(
                            sessionId = cancelled.sessionId,
                            voiceTxnId = cancelled.voiceTxnId,
                            captureId = cancelled.captureId,
                            target = cancelled.target,
                            terminalState = VoiceTerminalState.CANCELLED,
                            action = cancelled.selectedAction,
                            restoredComposing = restored,
                            reason = "NO_EFFECTIVE_VOICE",
                            hostWriteCount = cancelled.hostWriteCount,
                        ),
                    )
                    return
                }

                val updated = txn.copy(
                    finalAsrText = finalText,
                    asrFinalReadyMs = readyMonotonicMs,
                    partialText = finalText,
                )

                val selected = updated.selectedAction
                if (updated.stage == VoiceSessionStage.RECORDING || selected == null) {
                    // Final arrived before user released; hold settled ASR text until finishRecording().
                    activeTxn = updated
                    observer.onPartialPreview(expectedVoiceTxnId, expectedCaptureId, finalText, updated.hostSupportsComposing)
                    return
                }

                if (selected == VoicePostAction.ASK_AI) {
                    activeTxn = updated.copy(stage = VoiceSessionStage.LLM_WAITING)
                    runAskAi = true
                } else {
                    activeTxn = updated.copy(stage = VoiceSessionStage.LLM_WAITING)
                    runPostAction = selected to updated.targetLangCode
                }
                activeTxn?.let { observer.onStageChanged(it) }
            }

            if (runAskAi) {
                completeAskAiHandoff(expectedSessionId, expectedVoiceTxnId, expectedCaptureId, finalText)
            } else {
                runPostAction?.let { (action, langCode) ->
                    dispatchPostProcess(expectedSessionId, expectedVoiceTxnId, expectedCaptureId, action, langCode, finalText)
                }
            }
        }

        override fun onIncompleteOrFailed(
            voiceTxnId: Long,
            captureId: Long,
            lastPartial: String?,
            reason: String,
        ) {
            if (voiceTxnId != expectedVoiceTxnId || captureId != expectedCaptureId) return
            transitionIncomplete(voiceTxnId, captureId, lastPartial, reason)
        }
    }

    private fun dispatchPostProcess(
        expectedSessionId: Long,
        expectedVoiceTxnId: Long,
        expectedCaptureId: Long,
        action: VoicePostAction,
        targetLangCode: String?,
        finalAsrText: String,
    ) {
        if (action == VoicePostAction.DIRECT_RAW) {
            commitSettledText(
                expectedSessionId = expectedSessionId,
                expectedVoiceTxnId = expectedVoiceTxnId,
                expectedCaptureId = expectedCaptureId,
                textToCommit = finalAsrText,
                terminalState = VoiceTerminalState.COMMITTED,
                usedRouteLabel = "direct-raw",
                notice = null,
                reason = "DIRECT_RAW_COMMITTED",
            )
            return
        }

        // Schedule local 4s fallback guard (defends against slow/unresponsive post-process routes).
        synchronized(lock) {
            val txn = activeTxn ?: return
            if (txn.isTerminated || txn.voiceTxnId != expectedVoiceTxnId || txn.captureId != expectedCaptureId) return
            postProcessTimeoutHandle?.cancel()
            postProcessTimeoutHandle = scheduler.schedule(
                postProcessTimeoutMs,
                Runnable {
                    onPostProcessFallback(
                        expectedSessionId = expectedSessionId,
                        expectedVoiceTxnId = expectedVoiceTxnId,
                        expectedCaptureId = expectedCaptureId,
                        reason = "POST_PROCESS_4S_TIMEOUT",
                    )
                },
            )
        }

        asrRouter.runVoicePostProcess(
            sessionId = expectedSessionId,
            voiceTxnId = expectedVoiceTxnId,
            action = action,
            targetLangCode = targetLangCode,
            finalAsrText = finalAsrText,
            timeoutMs = postProcessTimeoutMs,
            onSuccess = { callbackTxnId, processedText, usedRouteLabel ->
                if (callbackTxnId != expectedVoiceTxnId) return@runVoicePostProcess
                commitSettledText(
                    expectedSessionId = expectedSessionId,
                    expectedVoiceTxnId = expectedVoiceTxnId,
                    expectedCaptureId = expectedCaptureId,
                    textToCommit = processedText,
                    terminalState = VoiceTerminalState.COMMITTED,
                    usedRouteLabel = usedRouteLabel,
                    notice = null,
                    reason = "POST_PROCESS_COMMITTED",
                )
            },
            onTimeoutOrFail = { callbackTxnId, reason ->
                if (callbackTxnId != expectedVoiceTxnId) return@runVoicePostProcess
                onPostProcessFallback(
                    expectedSessionId = expectedSessionId,
                    expectedVoiceTxnId = expectedVoiceTxnId,
                    expectedCaptureId = expectedCaptureId,
                    reason = reason,
                )
            },
        )
    }

    private fun completeAskAiHandoff(
        expectedSessionId: Long,
        expectedVoiceTxnId: Long,
        expectedCaptureId: Long,
        finalAsrText: String,
    ) {
        val event: VoiceTerminalEvent? = synchronized(lock) {
            val txn = activeTxn ?: return
            if (txn.isTerminated) return
            if (txn.sessionId != expectedSessionId || txn.voiceTxnId != expectedVoiceTxnId || txn.captureId != expectedCaptureId) return
            cancelTimersLocked()

            if (!isStillOwnedLocked(txn)) {
                val interrupted = txn.copy(
                    stage = VoiceSessionStage.INTERRUPTED,
                    terminalState = VoiceTerminalState.INTERRUPTED,
                )
                activeTxn = interrupted
                return@synchronized VoiceTerminalEvent(
                    sessionId = interrupted.sessionId,
                    voiceTxnId = interrupted.voiceTxnId,
                    captureId = interrupted.captureId,
                    target = interrupted.target,
                    terminalState = VoiceTerminalState.INTERRUPTED,
                    action = VoicePostAction.ASK_AI,
                    reason = "OWNERSHIP_LOST_BEFORE_ASK_AI_HANDOFF",
                    hostWriteCount = interrupted.hostWriteCount,
                )
            }

            val restored = restoreComposingIfOwnedLocked(txn)
            val updated = txn.copy(
                stage = VoiceSessionStage.COMMITTED,
                terminalState = VoiceTerminalState.COMMITTED,
                wroteComposing = if (restored) false else txn.wroteComposing,
                composingRange = if (restored) null else txn.composingRange,
                hostWriteCount = txn.hostWriteCount + if (restored) 1 else 0,
            )
            activeTxn = updated
            VoiceTerminalEvent(
                sessionId = updated.sessionId,
                voiceTxnId = updated.voiceTxnId,
                captureId = updated.captureId,
                target = updated.target,
                terminalState = VoiceTerminalState.COMMITTED,
                action = VoicePostAction.ASK_AI,
                restoredComposing = restored,
                askAiPrompt = finalAsrText,
                handedOffToAskAi = true,
                reason = "ASK_AI_HANDOFF",
                hostWriteCount = updated.hostWriteCount,
            )
        }

        if (event != null) {
            if (event.handedOffToAskAi && event.askAiPrompt != null) {
                observer.onAskAiHandoff(event.sessionId, event.voiceTxnId, event.askAiPrompt)
            }
            observer.onTerminal(event)
        }
    }

    private fun onPostProcessFallback(
        expectedSessionId: Long,
        expectedVoiceTxnId: Long,
        expectedCaptureId: Long,
        reason: String,
    ) {
        val rawText: String? = synchronized(lock) {
            val txn = activeTxn ?: return
            if (txn.isTerminated) return
            if (txn.sessionId != expectedSessionId || txn.voiceTxnId != expectedVoiceTxnId || txn.captureId != expectedCaptureId) return
            txn.finalAsrText
        }
        if (rawText == null) {
            transitionIncomplete(expectedVoiceTxnId, expectedCaptureId, null, reason)
            return
        }
        asrRouter.cancelVoicePostProcess(expectedVoiceTxnId)
        commitSettledText(
            expectedSessionId = expectedSessionId,
            expectedVoiceTxnId = expectedVoiceTxnId,
            expectedCaptureId = expectedCaptureId,
            textToCommit = rawText,
            terminalState = VoiceTerminalState.POST_PROCESS_FALLBACK_RAW,
            usedRouteLabel = "asr-raw-fallback",
            notice = POST_PROCESS_FALLBACK_NOTICE,
            reason = reason,
        )
    }

    private fun commitSettledText(
        expectedSessionId: Long,
        expectedVoiceTxnId: Long,
        expectedCaptureId: Long,
        textToCommit: String,
        terminalState: VoiceTerminalState,
        usedRouteLabel: String?,
        notice: String?,
        reason: String,
    ) {
        val event: VoiceTerminalEvent = synchronized(lock) {
            val txn = activeTxn ?: return
            if (txn.isTerminated) return
            if (txn.sessionId != expectedSessionId || txn.voiceTxnId != expectedVoiceTxnId || txn.captureId != expectedCaptureId) return

            cancelTimersLocked()

            // Verify ownership before writing; if external edit / box switch occurred, convert to INTERRUPTED.
            val stillOwned = if (!txn.wroteComposing) {
                dispatcher.currentTarget() == txn.target &&
                    dispatcher.snapshot(txn.target).sessionId == txn.sessionId
            } else {
                isStillOwnedLocked(txn)
            }
            if (!stillOwned) {
                val interrupted = txn.copy(
                    stage = VoiceSessionStage.INTERRUPTED,
                    terminalState = VoiceTerminalState.INTERRUPTED,
                )
                activeTxn = interrupted
                return@synchronized VoiceTerminalEvent(
                    sessionId = interrupted.sessionId,
                    voiceTxnId = interrupted.voiceTxnId,
                    captureId = interrupted.captureId,
                    target = interrupted.target,
                    terminalState = VoiceTerminalState.INTERRUPTED,
                    action = interrupted.selectedAction,
                    reason = "OWNERSHIP_LOST_BEFORE_COMMIT",
                    hostWriteCount = interrupted.hostWriteCount,
                )
            }

            val profile = sceneProfileProvider()
            val finalCommittedText = if (
                profile.stripTrailingPeriodInVoice &&
                (txn.selectedAction == VoicePostAction.DIRECT_RAW || txn.selectedAction == VoicePostAction.POLISH)
            ) {
                AppSceneProfileResolver.stripTrailingChinesePeriod(textToCommit)
            } else {
                textToCommit
            }

            var writeIncrement = 0
            if (txn.hostSupportsComposing && txn.wroteComposing) {
                val replaceOutcome = dispatcher.setComposingText(txn.target, finalCommittedText)
                if (replaceOutcome.result == WriteResult.COMMITTED) {
                    writeIncrement += 1
                    dispatcher.finishComposingText(txn.target)
                }
            } else {
                // Non-composing hosts (or composing hosts that never wrote partials) write EXACTLY ONCE.
                val commitOutcome = dispatcher.commitText(txn.target, finalCommittedText, 1)
                if (commitOutcome.result == WriteResult.COMMITTED) {
                    writeIncrement += 1
                }
            }

            val stage = when (terminalState) {
                VoiceTerminalState.POST_PROCESS_FALLBACK_RAW -> VoiceSessionStage.POST_PROCESS_FALLBACK_RAW
                VoiceTerminalState.COMMITTED -> VoiceSessionStage.COMMITTED
                VoiceTerminalState.CANCELLED -> VoiceSessionStage.CANCELLED
                VoiceTerminalState.ASR_INCOMPLETE_NO_AUTO_COMMIT -> VoiceSessionStage.ASR_INCOMPLETE_NO_AUTO_COMMIT
                VoiceTerminalState.INTERRUPTED -> VoiceSessionStage.INTERRUPTED
            }

            val afterSnap = dispatcher.snapshot(txn.target)
            val updated = txn.copy(
                stage = stage,
                terminalState = terminalState,
                wroteComposing = false,
                composingRange = null,
                expectedEditVersion = afterSnap.editVersion,
                hostWriteCount = txn.hostWriteCount + writeIncrement,
            )
            activeTxn = updated
            VoiceTerminalEvent(
                sessionId = updated.sessionId,
                voiceTxnId = updated.voiceTxnId,
                captureId = updated.captureId,
                target = updated.target,
                terminalState = terminalState,
                action = updated.selectedAction,
                committedText = textToCommit,
                usedRouteLabel = usedRouteLabel,
                notice = notice,
                reason = reason,
                hostWriteCount = updated.hostWriteCount,
            )
        }

        observer.onTerminal(event)
    }

    private fun transitionIncomplete(
        voiceTxnId: Long,
        captureId: Long,
        lastPartial: String?,
        reason: String,
    ) {
        val event: VoiceTerminalEvent
        val cancelAsr: Boolean
        synchronized(lock) {
            val txn = activeTxn ?: return
            if (txn.isTerminated) return
            if (txn.voiceTxnId != voiceTxnId || txn.captureId != captureId) return

            cancelTimersLocked()
            cancelAsr = txn.stage == VoiceSessionStage.RECORDING || txn.stage == VoiceSessionStage.ASR_FINALIZING

            // Terminal state ②: NEVER auto-commit partial transcript; clear composing if owned.
            val cleared = clearComposingForIncompleteLocked(txn)
            val candidate = (lastPartial ?: txn.partialText).takeIf { it.isNotBlank() }
            if (candidate != null) {
                lastManualKeep = ManualKeepRecord(txn.sessionId, txn.target, candidate)
            } else {
                lastManualKeep = null
            }

            val updated = txn.copy(
                stage = VoiceSessionStage.ASR_INCOMPLETE_NO_AUTO_COMMIT,
                terminalState = VoiceTerminalState.ASR_INCOMPLETE_NO_AUTO_COMMIT,
                wroteComposing = if (cleared) false else txn.wroteComposing,
                composingRange = if (cleared) null else txn.composingRange,
                hostWriteCount = txn.hostWriteCount + if (cleared) 1 else 0,
            )
            activeTxn = updated
            event = VoiceTerminalEvent(
                sessionId = updated.sessionId,
                voiceTxnId = updated.voiceTxnId,
                captureId = updated.captureId,
                target = updated.target,
                terminalState = VoiceTerminalState.ASR_INCOMPLETE_NO_AUTO_COMMIT,
                action = updated.selectedAction,
                committedText = null, // NEVER auto-committed!
                restoredComposing = cleared,
                manualKeepCandidate = candidate,
                notice = if (candidate != null) INCOMPLETE_KEEP_NOTICE else INCOMPLETE_NO_VOICE_NOTICE,
                reason = reason,
                hostWriteCount = updated.hostWriteCount,
            )
        }

        if (cancelAsr) {
            asrRouter.cancelSession(voiceTxnId, captureId)
        }
        observer.onTerminal(event)
    }

    private fun scheduleAsrDeadlineLocked(txn: VoiceSessionTxn) {
        asrDeadlineHandle?.cancel()
        asrDeadlineHandle = scheduler.schedule(
            asrFinishDeadlineMs,
            Runnable {
                transitionIncomplete(
                    voiceTxnId = txn.voiceTxnId,
                    captureId = txn.captureId,
                    lastPartial = null,
                    reason = "ASR_FINISH_3S_DEADLINE",
                )
            },
        )
    }

    private fun interruptLocked(reason: String): Triple<VoiceTerminalEvent, Pair<Long, Long>?, Long?>? {
        val txn = activeTxn ?: return null
        if (txn.isTerminated) return null

        cancelTimersLocked()
        val cancelAsr = if (txn.stage == VoiceSessionStage.RECORDING || txn.stage == VoiceSessionStage.ASR_FINALIZING) {
            txn.voiceTxnId to txn.captureId
        } else {
            null
        }
        val cancelPostTxnId = if (txn.stage == VoiceSessionStage.LLM_WAITING) txn.voiceTxnId else null

        // Terminal state ⑤: NEVER write or restore stale composing ranges.
        val updated = txn.copy(
            stage = VoiceSessionStage.INTERRUPTED,
            terminalState = VoiceTerminalState.INTERRUPTED,
        )
        activeTxn = updated
        val event = VoiceTerminalEvent(
            sessionId = updated.sessionId,
            voiceTxnId = updated.voiceTxnId,
            captureId = updated.captureId,
            target = updated.target,
            terminalState = VoiceTerminalState.INTERRUPTED,
            action = updated.selectedAction,
            committedText = null,
            restoredComposing = false,
            reason = reason,
            hostWriteCount = updated.hostWriteCount,
        )
        return Triple(event, cancelAsr, cancelPostTxnId)
    }

    private fun cancelTimersLocked() {
        asrDeadlineHandle?.cancel()
        asrDeadlineHandle = null
        postProcessTimeoutHandle?.cancel()
        postProcessTimeoutHandle = null
    }

    private fun isStillOwnedLocked(txn: VoiceSessionTxn): Boolean {
        if (dispatcher.currentTarget() != txn.target) return false
        val snap = dispatcher.snapshot(txn.target)
        if (snap.target != txn.target) return false
        if (snap.sessionId != txn.sessionId) return false
        if (snap.editVersion != txn.expectedEditVersion) return false
        return true
    }

    private fun restoreComposingIfOwnedLocked(txn: VoiceSessionTxn): Boolean {
        if (!txn.wroteComposing) return false
        if (!isStillOwnedLocked(txn)) return false
        val outcome = dispatcher.setComposingText(txn.target, txn.origSelectedText)
        if (outcome.result == WriteResult.COMMITTED) {
            dispatcher.finishComposingText(txn.target)
            return true
        }
        return false
    }

    private fun clearComposingForIncompleteLocked(txn: VoiceSessionTxn): Boolean {
        if (!txn.wroteComposing) return false
        if (!isStillOwnedLocked(txn)) return false
        val outcome = dispatcher.setComposingText(txn.target, txn.origSelectedText)
        if (outcome.result == WriteResult.COMMITTED) {
            dispatcher.finishComposingText(txn.target)
            return true
        }
        return false
    }

    companion object {
        const val DEFAULT_ASR_FINISH_DEADLINE_MS: Long = 3_000L
        const val DEFAULT_POST_PROCESS_TIMEOUT_MS: Long = 4_000L
        const val POST_PROCESS_FALLBACK_NOTICE: String = "后处理未完成，已保留原始转写"
        const val INCOMPLETE_KEEP_NOTICE: String = "语音识别未完成，已清理临时文字（可手动保留片段）"
        const val INCOMPLETE_NO_VOICE_NOTICE: String = "语音识别未完成，请重试"
    }
}
