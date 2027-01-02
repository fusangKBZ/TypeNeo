package com.typeneo.ime.host

import com.typeneo.contracts.HandModePref
import com.typeneo.contracts.InputCapabilityPolicy
import com.typeneo.contracts.InputTarget
import com.typeneo.contracts.LayoutPref
import uniffi.rust_ime_core.AsrEngineScope
import uniffi.rust_ime_core.BackspaceOutcome
import uniffi.rust_ime_core.CandidateBatch
import uniffi.rust_ime_core.CommitPlan
import uniffi.rust_ime_core.EngineSession
import uniffi.rust_ime_core.HandMode
import uniffi.rust_ime_core.InputTarget as RustInputTarget
import uniffi.rust_ime_core.KeyInput
import uniffi.rust_ime_core.LayoutId
import uniffi.rust_ime_core.RangeConfidence as RustRangeConfidence
import uniffi.rust_ime_core.RerankCallback
import uniffi.rust_ime_core.SessionConfig
import uniffi.rust_ime_core.SyllableOption
import uniffi.rust_ime_core.TypeNeoCore
import uniffi.rust_ime_core.Utf16Range as RustUtf16Range
import uniffi.rust_ime_core.WriteResult as RustWriteResult
import java.util.concurrent.atomic.AtomicLong

/**
 * JVM-testable session interface mirroring UniFFI [EngineSession].
 */
interface EngineSessionBridge {
    fun pushKey(key: KeyInput, contextBefore: String?, prevWord: String?): CandidateBatch
    fun popKey(contextBefore: String?, prevWord: String?): CandidateBatch
    fun redecode(contextBefore: String?, prevWord: String?): CandidateBatch
    fun lockSyllable(slot: Int, code: String, contextBefore: String?, prevWord: String?): CandidateBatch
    fun pinChar(slot: Int, ch: String, contextBefore: String?, prevWord: String?): CandidateBatch
    fun clearTempFilter(contextBefore: String?, prevWord: String?): CandidateBatch
    fun unlockSlot(slot: Int, contextBefore: String?, prevWord: String?): CandidateBatch
    fun unlockAll(contextBefore: String?, prevWord: String?): CandidateBatch
    fun enumerateValidSyllables(slot: Int): List<SyllableOption>
    fun clearComposingWithSnapshot(): Long
    fun restoreSnapshot(snapshotId: Long, contextBefore: String?, prevWord: String?): CandidateBatch
    fun prepareCommit(inputRev: Long, batchId: Long, candidateId: Long): CommitPlan
    fun finishCommit(
        commitId: Long,
        result: RustWriteResult,
        writtenRange: RustUtf16Range?,
        rangeConfidence: RustRangeConfidence,
        monotonicTsMs: Long,
    )
    fun reconcileCommitRange(
        commitId: Long,
        verifiedRange: RustUtf16Range?,
        upgradePriorOptimistic: Boolean,
        monotonicTsMs: Long,
    )
    fun reconcileCommitRangesUpTo(
        upToCommitId: Long,
        verifiedRange: RustUtf16Range?,
        monotonicTsMs: Long,
    )
    fun onBackspaceProgress(
        deletedRange: RustUtf16Range,
        isContiguousSuffixFromTail: Boolean,
        monotonicTsMs: Long,
    ): BackspaceOutcome
    fun onExternalEditOrInsert(affectedRange: RustUtf16Range, monotonicTsMs: Long)
    fun flushMaturedLearning(monotonicTsMs: Long)
    fun abortPendingRollbacks()
    fun cancelRerank()
    fun setRerankCallback(callback: RerankCallback?)
    fun updateConfig(config: SessionConfig)
    fun endSession(monotonicTsMs: Long)
}

/**
 * JVM-testable core engine bridge decoupling [RustImeEngineAdapter] and
 * `TopBarStateMachine` from Android `arm64-v8a` `.so` loading.
 */
interface ImeCoreEngineBridge {
    fun openSession(target: InputTarget, sessionId: Long, config: SessionConfig): EngineSessionBridge
    fun setActiveScene(sceneId: Byte) = Unit
    fun onMemoryPressure(level: Byte)
    fun exportHotwords(scope: AsrEngineScope, limit: Int): List<String>
    fun close()
}

class UniffiEngineSessionBridge(
    private val delegate: EngineSession,
) : EngineSessionBridge {

    override fun pushKey(key: KeyInput, contextBefore: String?, prevWord: String?): CandidateBatch =
        delegate.pushKey(key, contextBefore, prevWord)

    override fun popKey(contextBefore: String?, prevWord: String?): CandidateBatch =
        delegate.popKey(contextBefore, prevWord)

    override fun redecode(contextBefore: String?, prevWord: String?): CandidateBatch =
        delegate.redecode(contextBefore, prevWord)

    override fun lockSyllable(slot: Int, code: String, contextBefore: String?, prevWord: String?): CandidateBatch =
        delegate.lockSyllable(slot.toUInt(), code, contextBefore, prevWord)

    override fun pinChar(slot: Int, ch: String, contextBefore: String?, prevWord: String?): CandidateBatch =
        delegate.pinChar(slot.toUInt(), ch, contextBefore, prevWord)

    override fun clearTempFilter(contextBefore: String?, prevWord: String?): CandidateBatch =
        delegate.clearTempFilter(contextBefore, prevWord)

    override fun unlockSlot(slot: Int, contextBefore: String?, prevWord: String?): CandidateBatch =
        delegate.unlockSlot(slot.toUInt(), contextBefore, prevWord)

    override fun unlockAll(contextBefore: String?, prevWord: String?): CandidateBatch =
        delegate.unlockAll(contextBefore, prevWord)

    override fun enumerateValidSyllables(slot: Int): List<SyllableOption> =
        delegate.enumerateValidSyllables(slot.toUInt())

    override fun clearComposingWithSnapshot(): Long =
        delegate.clearComposingWithSnapshot().toLong()

    override fun restoreSnapshot(snapshotId: Long, contextBefore: String?, prevWord: String?): CandidateBatch =
        delegate.restoreSnapshot(snapshotId.toULong(), contextBefore, prevWord)

    override fun prepareCommit(inputRev: Long, batchId: Long, candidateId: Long): CommitPlan =
        delegate.prepareCommit(inputRev.toULong(), batchId.toULong(), candidateId.toULong())

    override fun finishCommit(
        commitId: Long,
        result: RustWriteResult,
        writtenRange: RustUtf16Range?,
        rangeConfidence: RustRangeConfidence,
        monotonicTsMs: Long,
    ) {
        delegate.finishCommit(commitId.toULong(), result, writtenRange, rangeConfidence, monotonicTsMs.toULong())
    }

    override fun reconcileCommitRange(
        commitId: Long,
        verifiedRange: RustUtf16Range?,
        upgradePriorOptimistic: Boolean,
        monotonicTsMs: Long,
    ) {
        delegate.reconcileCommitRange(commitId.toULong(), verifiedRange, upgradePriorOptimistic, monotonicTsMs.toULong())
    }

    override fun reconcileCommitRangesUpTo(
        upToCommitId: Long,
        verifiedRange: RustUtf16Range?,
        monotonicTsMs: Long,
    ) {
        delegate.reconcileCommitRangesUpTo(upToCommitId.toULong(), verifiedRange, monotonicTsMs.toULong())
    }

    override fun onBackspaceProgress(
        deletedRange: RustUtf16Range,
        isContiguousSuffixFromTail: Boolean,
        monotonicTsMs: Long,
    ): BackspaceOutcome = delegate.onBackspaceProgress(deletedRange, isContiguousSuffixFromTail, monotonicTsMs.toULong())

    override fun onExternalEditOrInsert(affectedRange: RustUtf16Range, monotonicTsMs: Long) {
        delegate.onExternalEditOrInsert(affectedRange, monotonicTsMs.toULong())
    }

    override fun flushMaturedLearning(monotonicTsMs: Long) {
        delegate.flushMaturedLearning(monotonicTsMs.toULong())
    }

    override fun abortPendingRollbacks() {
        delegate.abortPendingRollbacks()
    }

    override fun cancelRerank() {
        delegate.cancelRerank()
    }

    override fun setRerankCallback(callback: RerankCallback?) {
        delegate.setRerankCallback(callback)
    }

    override fun updateConfig(config: SessionConfig) {
        delegate.updateConfig(config)
    }

    override fun endSession(monotonicTsMs: Long) {
        delegate.endSession(monotonicTsMs.toULong())
        delegate.close()
    }
}

class UniffiImeCoreEngineBridge(
    private val core: TypeNeoCore,
) : ImeCoreEngineBridge {

    override fun openSession(target: InputTarget, sessionId: Long, config: SessionConfig): EngineSessionBridge {
        val session = core.openSession(target.toRust(), sessionId.toULong(), config)
        return UniffiEngineSessionBridge(session)
    }

    override fun setActiveScene(sceneId: Byte) {
        core.setActiveScene(sceneId.toUByte())
    }

    override fun onMemoryPressure(level: Byte) {
        core.onMemoryPressure(level.toUByte())
    }

    override fun exportHotwords(scope: AsrEngineScope, limit: Int): List<String> =
        core.exportHotwords(scope, limit.toUInt())

    override fun close() {
        core.close()
    }
}

/**
 * Safe empty bridge used when the native `.so` / model assets are not yet bundled
 * during bring-up, preventing hard crashes on unsupported hosts/builds.
 */
class NoOpImeCoreEngineBridge : ImeCoreEngineBridge {
    override fun openSession(target: InputTarget, sessionId: Long, config: SessionConfig): EngineSessionBridge =
        object : EngineSessionBridge {
            private var inputRev = 0UL
            private var batchId = 0UL
            private var commitId = 0UL

            private fun emptyBatch(): CandidateBatch {
                batchId += 1UL
                return CandidateBatch(
                    target = target.toRust(),
                    sessionId = sessionId.toULong(),
                    inputRev = inputRev,
                    batchId = batchId,
                    isReranked = false,
                    defaultCandidateId = null,
                    items = emptyList(),
                    activeDisplayPath = emptyList(),
                    hasOddTailKey = false,
                    oddTailDisplay = null,
                )
            }

            override fun pushKey(key: KeyInput, contextBefore: String?, prevWord: String?): CandidateBatch {
                inputRev += 1UL
                return emptyBatch()
            }

            override fun popKey(contextBefore: String?, prevWord: String?): CandidateBatch {
                inputRev += 1UL
                return emptyBatch()
            }

            override fun redecode(contextBefore: String?, prevWord: String?): CandidateBatch = emptyBatch()
            override fun lockSyllable(slot: Int, code: String, contextBefore: String?, prevWord: String?): CandidateBatch = emptyBatch()
            override fun pinChar(slot: Int, ch: String, contextBefore: String?, prevWord: String?): CandidateBatch = emptyBatch()
            override fun clearTempFilter(contextBefore: String?, prevWord: String?): CandidateBatch = emptyBatch()
            override fun unlockSlot(slot: Int, contextBefore: String?, prevWord: String?): CandidateBatch = emptyBatch()
            override fun unlockAll(contextBefore: String?, prevWord: String?): CandidateBatch = emptyBatch()
            override fun enumerateValidSyllables(slot: Int): List<SyllableOption> = emptyList()
            override fun clearComposingWithSnapshot(): Long = 0L
            override fun restoreSnapshot(snapshotId: Long, contextBefore: String?, prevWord: String?): CandidateBatch = emptyBatch()
            override fun prepareCommit(inputRev: Long, batchId: Long, candidateId: Long): CommitPlan {
                commitId += 1UL
                return CommitPlan(
                    commitId = commitId,
                    target = target.toRust(),
                    sessionId = sessionId.toULong(),
                    inputRev = inputRev.toULong(),
                    batchId = batchId.toULong(),
                    candidateId = candidateId.toULong(),
                    text = "",
                    consumedKeys = uniffi.rust_ime_core.KeyRange(0u, 0u),
                    wordSegments = emptyList(),
                )
            }
            override fun finishCommit(commitId: Long, result: RustWriteResult, writtenRange: RustUtf16Range?, rangeConfidence: RustRangeConfidence, monotonicTsMs: Long) = Unit
            override fun reconcileCommitRange(commitId: Long, verifiedRange: RustUtf16Range?, upgradePriorOptimistic: Boolean, monotonicTsMs: Long) = Unit
            override fun reconcileCommitRangesUpTo(upToCommitId: Long, verifiedRange: RustUtf16Range?, monotonicTsMs: Long) = Unit
            override fun onBackspaceProgress(deletedRange: RustUtf16Range, isContiguousSuffixFromTail: Boolean, monotonicTsMs: Long): BackspaceOutcome =
                BackspaceOutcome(0u, 0u, false)
            override fun onExternalEditOrInsert(affectedRange: RustUtf16Range, monotonicTsMs: Long) = Unit
            override fun flushMaturedLearning(monotonicTsMs: Long) = Unit
            override fun abortPendingRollbacks() = Unit
            override fun cancelRerank() = Unit
            override fun setRerankCallback(callback: RerankCallback?) = Unit
            override fun updateConfig(config: SessionConfig) = Unit
            override fun endSession(monotonicTsMs: Long) = Unit
        }

    override fun setActiveScene(sceneId: Byte) = Unit
    override fun onMemoryPressure(level: Byte) = Unit
    override fun exportHotwords(scope: AsrEngineScope, limit: Int): List<String> = emptyList()
    override fun close() = Unit
}

data class ManagedSession(
    val target: InputTarget,
    val sessionId: Long,
    val session: EngineSessionBridge,
)

/**
 * Manages separate `HOST_EDITOR` and `ASK_PANEL` engine sessions over [ImeCoreEngineBridge],
 * enforcing Table 1.1 session isolation: switching host box tears down ALL targets under it.
 */
class RustImeEngineAdapter(
    private val engine: ImeCoreEngineBridge,
    private val configBuilder: (InputTarget, InputCapabilityPolicy) -> SessionConfig = ::defaultSessionConfig,
) {
    private val sessionSeq = AtomicLong(1L)
    private var hostSession: ManagedSession? = null
    private var askSession: ManagedSession? = null

    /**
     * Opens a new `HOST_EDITOR` session and destroys any previous host + ask sessions.
     */
    fun resetForNewHostBox(
        policy: InputCapabilityPolicy,
        monotonicTsMs: Long,
        hostRerankCallback: RerankCallback? = null,
    ): ManagedSession {
        endAllSessions(monotonicTsMs)
        val sid = sessionSeq.getAndIncrement()
        val session = engine.openSession(InputTarget.HOST_EDITOR, sid, configBuilder(InputTarget.HOST_EDITOR, policy))
        session.setRerankCallback(hostRerankCallback)
        return ManagedSession(InputTarget.HOST_EDITOR, sid, session).also { hostSession = it }
    }

    /**
     * Opens or resets the independent `ASK_PANEL` session without disturbing `HOST_EDITOR`.
     */
    fun resetAskSession(
        policy: InputCapabilityPolicy,
        monotonicTsMs: Long,
        askRerankCallback: RerankCallback? = null,
    ): ManagedSession {
        endAskSession(monotonicTsMs)
        val sid = sessionSeq.getAndIncrement()
        val session = engine.openSession(InputTarget.ASK_PANEL, sid, configBuilder(InputTarget.ASK_PANEL, policy))
        session.setRerankCallback(askRerankCallback)
        return ManagedSession(InputTarget.ASK_PANEL, sid, session).also { askSession = it }
    }

    fun getManagedSession(target: InputTarget): ManagedSession? =
        if (target == InputTarget.HOST_EDITOR) hostSession else askSession

    fun updatePolicy(target: InputTarget, policy: InputCapabilityPolicy) {
        val managed = getManagedSession(target) ?: return
        managed.session.updateConfig(configBuilder(target, policy))
    }

    fun endAskSession(monotonicTsMs: Long) {
        askSession?.session?.endSession(monotonicTsMs)
        askSession = null
    }

    fun endAllSessions(monotonicTsMs: Long) {
        askSession?.session?.endSession(monotonicTsMs)
        askSession = null
        hostSession?.session?.endSession(monotonicTsMs)
        hostSession = null
    }

    fun setActiveScene(sceneId: Byte) {
        engine.setActiveScene(sceneId)
    }

    fun onMemoryPressure(level: Byte) {
        engine.onMemoryPressure(level)
    }

    fun close() {
        engine.close()
    }

    companion object {
        fun defaultSessionConfig(
            target: InputTarget,
            policy: InputCapabilityPolicy,
            layout: LayoutPref = LayoutPref.STANDARD_14,
            handMode: HandModePref = HandModePref.OFF,
            keyboardWidthPx: Int = 1080,
            allowNeuralRerank: Boolean = false,
        ): SessionConfig = SessionConfig(
            layoutId = if (layout == LayoutPref.LOW_CONFLICT_14) LayoutId.LOW_CONFLICT14 else LayoutId.STANDARD14,
            handMode = when (handMode) {
                HandModePref.LEFT -> HandMode.LEFT_HAND
                HandModePref.RIGHT -> HandMode.RIGHT_HAND
                HandModePref.OFF -> HandMode.STANDARD
            },
            keyboardWidthPx = keyboardWidthPx.coerceAtLeast(1).toUInt(),
            readableSourceMask = policy.readableSourceMask.toUInt(),
            allowLearn = policy.allowLearn,
            allowPersonalRank = policy.allowPersonalRank,
            allowTouchCalib = policy.allowTouchCalib,
            allowNeuralRerank = allowNeuralRerank,
            allowEnWhitelist = policy.allowEnWhitelist,
        )
    }
}

fun InputTarget.toRust(): RustInputTarget = when (this) {
    InputTarget.HOST_EDITOR -> RustInputTarget.HOST_EDITOR
    InputTarget.ASK_PANEL -> RustInputTarget.ASK_PANEL
}

fun com.typeneo.contracts.WriteResult.toRust(): RustWriteResult = when (this) {
    com.typeneo.contracts.WriteResult.COMMITTED -> RustWriteResult.COMMITTED
    com.typeneo.contracts.WriteResult.FAILED -> RustWriteResult.FAILED
    com.typeneo.contracts.WriteResult.CANCELLED -> RustWriteResult.CANCELLED
    com.typeneo.contracts.WriteResult.UNCERTAIN -> RustWriteResult.UNCERTAIN
}

fun com.typeneo.contracts.RangeConfidence.toRust(): RustRangeConfidence = when (this) {
    com.typeneo.contracts.RangeConfidence.OPTIMISTIC -> RustRangeConfidence.OPTIMISTIC
    com.typeneo.contracts.RangeConfidence.VERIFIED -> RustRangeConfidence.VERIFIED
    com.typeneo.contracts.RangeConfidence.UNKNOWN -> RustRangeConfidence.UNKNOWN
}

fun com.typeneo.contracts.Utf16Range.toRust(): RustUtf16Range =
    RustUtf16Range(start = start.coerceAtLeast(0).toUInt(), end = end.coerceAtLeast(start).toUInt())
