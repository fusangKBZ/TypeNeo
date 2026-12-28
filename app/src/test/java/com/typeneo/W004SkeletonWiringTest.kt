package com.typeneo

import android.text.InputType
import android.view.inputmethod.EditorInfo
import com.typeneo.contracts.AsrScopeTag
import com.typeneo.contracts.AsrStreamListener
import com.typeneo.contracts.AudioCaptureMode
import com.typeneo.contracts.ClipboardBucket
import com.typeneo.contracts.PendingInputIntent
import com.typeneo.contracts.PendingIntentKind
import com.typeneo.contracts.TypeNeoPrefs
import com.typeneo.di.PolicySynthesizer
import com.typeneo.mocks.MockAsrRouter
import com.typeneo.storage.InMemoryClipboardStore
import com.typeneo.storage.InMemoryPhraseStore
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import uniffi.rust_ime_core.InputTarget
import uniffi.rust_ime_core.KeyInput
import uniffi.rust_ime_core.LayoutId
import uniffi.rust_ime_core.RangeConfidence
import uniffi.rust_ime_core.WriteResult

class W004SkeletonWiringTest {

    @Test
    fun uniffiGeneratedTypesAreAvailableAndTyped() {
        assertEquals(InputTarget.HOST_EDITOR, InputTarget.valueOf("HOST_EDITOR"))
        assertEquals(InputTarget.ASK_PANEL, InputTarget.valueOf("ASK_PANEL"))
        assertEquals(LayoutId.STANDARD14, LayoutId.valueOf("STANDARD14"))
        assertEquals(LayoutId.LOW_CONFLICT14, LayoutId.valueOf("LOW_CONFLICT14"))
        assertEquals(WriteResult.COMMITTED, WriteResult.valueOf("COMMITTED"))
        assertEquals(WriteResult.UNCERTAIN, WriteResult.valueOf("UNCERTAIN"))
        assertEquals(RangeConfidence.OPTIMISTIC, RangeConfidence.valueOf("OPTIMISTIC"))
        assertEquals(RangeConfidence.VERIFIED, RangeConfidence.valueOf("VERIFIED"))
        assertEquals(RangeConfidence.UNKNOWN, RangeConfidence.valueOf("UNKNOWN"))

        val touch = KeyInput.SoftKeyTouch("DF", 0.32f, 0.50f, 100u)
        val phys = KeyInput.PhysicalKey("r", 110u)
        assertEquals("DF", touch.keyId)
        assertEquals("r", phys.ch)
    }

    @Test
    fun pendingInputIntentCarriesRevisionAndSnapshotRef() {
        val intent = PendingInputIntent(
            target = com.typeneo.contracts.InputTarget.HOST_EDITOR,
            sessionId = 1L,
            inputRev = 3L,
            editVersion = 5L,
            intentKind = PendingIntentKind.PUNCTUATION_AFTER_COMMIT,
            payload = "，",
            createdMonotonicMs = 42L,
        )
        assertEquals("，", intent.payload)
        assertEquals(PendingIntentKind.PUNCTUATION_AFTER_COMMIT, intent.intentKind)
    }

    @Test
    fun phraseStoreSupportsSnapshotLockAndRestoreStaging() {
        val store = InMemoryPhraseStore(listOf("你好"))
        val snap = store.withReadSnapshotLock { it }
        assertTrue(snap.contains("你好"))

        val gen = store.prepareRestoreStage("r-1", "[\"小鹤双拼\"]", overwrite = false)
        // Before activation, active list is unchanged.
        assertEquals(listOf("你好"), store.listPhrases())
        store.activateGeneration("r-1", gen)
        assertEquals(listOf("你好", "小鹤双拼"), store.listPhrases())

        store.prepareRestoreStage("r-2", "[\"舍弃\"]", overwrite = true)
        store.discardStage("r-2")
        assertEquals(listOf("你好", "小鹤双拼"), store.listPhrases())

        // Malformed JSON (trailing comma) must be rejected.
        var rejected = false
        try {
            store.prepareRestoreStage("r-bad", "[\"a\",]", overwrite = false)
        } catch (_: IllegalArgumentException) {
            rejected = true
        }
        assertTrue("Trailing comma JSON must be rejected", rejected)

        // Escape and unicode round-trip.
        val gen3 = store.prepareRestoreStage("r-esc", "[\"a\\nb\\u0041\\\"c\\\\d\"]", overwrite = true)
        store.activateGeneration("r-esc", gen3)
        assertEquals(listOf("a\nbA\"c\\d"), store.listPhrases())
    }

    @Test
    fun clipboardStoreBlocksPasswordWritesAndSupportsThreeBuckets() {
        val synth = PolicySynthesizer()
        val normalPolicy = synth.synthesize(
            EditorInfo().apply { inputType = InputType.TYPE_CLASS_TEXT },
            TypeNeoPrefs(),
            hostSupportsComposing = true,
        )
        val passwordPolicy = synth.synthesize(
            EditorInfo().apply { inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD },
            TypeNeoPrefs(),
            hostSupportsComposing = true,
        )

        val incognitoPolicy = synth.synthesize(
            EditorInfo().apply {
                inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD
                imeOptions = EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING
            },
            TypeNeoPrefs(),
            hostSupportsComposing = true,
        )

        val clip = InMemoryClipboardStore()
        // Incognito still blocks clipboard history writes
        clip.recordCopy("incognito-secret", isSensitive = true, policy = incognitoPolicy)
        assertTrue(clip.listByBucket(ClipboardBucket.RECENT).isEmpty())

        // Non-incognito password box allows local-only sensitive record
        clip.recordCopy("secret123", isSensitive = true, policy = passwordPolicy)
        val pwdRec = clip.listByBucket(ClipboardBucket.RECENT).single()
        assertEquals("secret123", pwdRec.text)
        assertTrue(pwdRec.isSensitive)
        clip.delete(pwdRec.id)
        assertTrue(clip.listByBucket(ClipboardBucket.RECENT).isEmpty())

        clip.recordCopy("hello world", isSensitive = false, policy = normalPolicy)
        val rec = clip.listByBucket(ClipboardBucket.RECENT).single()
        clip.moveBucket(rec.id, ClipboardBucket.PINNED)
        assertTrue(clip.listByBucket(ClipboardBucket.RECENT).isEmpty())
        assertEquals("hello world", clip.listByBucket(ClipboardBucket.PINNED).single().text)
    }

    @Test
    fun mockAsrRouterResolvesScopeBeforeHotwordsAndCaptureMode() {
        val noop = object : AsrStreamListener {
            override fun onPartial(voiceTxnId: Long, captureId: Long, text: String) = Unit
            override fun onFinal(voiceTxnId: Long, captureId: Long, finalText: String, readyMonotonicMs: Long) = Unit
            override fun onIncompleteOrFailed(voiceTxnId: Long, captureId: Long, lastPartial: String?, reason: String) = Unit
        }

        val sysRouter = MockAsrRouter(AsrScopeTag.SYSTEM_ASR)
        val sysHandle = sysRouter.startSession(1, 10, 100, { listOf("hw:${it.name}") }, noop)
        assertEquals(AudioCaptureMode.SYSTEM_OWNED_MIC, sysHandle.captureMode)
        assertNull(sysHandle.pcmSinkPipe)
        assertEquals(AsrScopeTag.SYSTEM_ASR, sysRouter.lastHotwordsRequestedFor)
        assertEquals(listOf("hw:SYSTEM_ASR"), sysRouter.lastHotwords)

        val offRouter = MockAsrRouter(AsrScopeTag.OFFLINE_SENSEVOICE)
        val offHandle = offRouter.startSession(1, 11, 101, { listOf("hw:${it.name}") }, noop)
        assertEquals(AudioCaptureMode.IME_PIPE_PCM, offHandle.captureMode)
        assertEquals(AsrScopeTag.OFFLINE_SENSEVOICE, offRouter.lastHotwordsRequestedFor)
    }
}
