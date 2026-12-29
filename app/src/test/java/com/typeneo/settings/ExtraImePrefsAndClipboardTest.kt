package com.typeneo.settings

import com.typeneo.contracts.ClipboardBucket
import com.typeneo.contracts.ClipboardRecord
import com.typeneo.contracts.ClipboardStorePort
import com.typeneo.contracts.InputCapabilityPolicy
import com.typeneo.contracts.InputTarget
import com.typeneo.contracts.KeyboardHeightTier
import com.typeneo.contracts.PhraseStorePort
import com.typeneo.contracts.SubPanelHost
import com.typeneo.contracts.SubPanelId
import com.typeneo.di.InMemoryPrefStore
import com.typeneo.di.PolicySynthesizer
import com.typeneo.ime.guard.EditorGuard
import com.typeneo.ime.keyboard.KeyboardCanvasView
import com.typeneo.ime.panels.AndroidKeyFeedbackDriver
import com.typeneo.ime.panels.ClipboardPanelController
import com.typeneo.ime.panels.KeyFeedbackController
import com.typeneo.ime.panels.KeyFeedbackDriver
import com.typeneo.ime.panels.KeyFeedbackKind
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files

class ExtraImePrefsAndClipboardTest {

    @Test
    fun extraPrefsDefaultsAndFuzzyJsonPersistence() {
        val dir = Files.createTempDirectory("typeneo_fuzzy_test").toFile()
        try {
            val file = File(dir, FuzzyPinyinConfig.FILE_NAME)
            val store = ExtraImePrefsStore(prefs = null, fuzzyFile = file)
            assertFalse(store.showShuangpinHints.value)
            assertEquals(PinyinBarStyle.FIXED_SLOT, store.pinyinBarStyle.value)
            assertTrue(store.fuzzyPinyin.value.enabled)
            assertTrue(store.fuzzyPinyin.value.inIng)
            assertFalse(store.fuzzyPinyin.value.enEng)
            assertTrue("Default fuzzy_pinyin.json should be materialized on disk", file.isFile)

            store.updateFuzzyPinyin { it.copy(inIng = false, zZh = true, enEng = true) }
            val reloaded = ExtraImePrefsStore(prefs = null, fuzzyFile = file)
            assertFalse(reloaded.fuzzyPinyin.value.inIng)
            assertTrue(reloaded.fuzzyPinyin.value.zZh)
            assertTrue(reloaded.fuzzyPinyin.value.enEng)

            store.setPinyinBarStyle(PinyinBarStyle.INLINE_TOPBAR)
            assertEquals(PinyinBarStyle.INLINE_TOPBAR, store.pinyinBarStyle.value)
            store.setShowShuangpinHints(true)
            assertTrue(store.showShuangpinHints.value)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun clipboardPanelUnifiesFrequentBucketWithPhraseStore() {
        val phrases = mutableListOf<String>()
        val fakePhraseStore = object : PhraseStorePort {
            override fun listPhrases(): List<String> = phrases.toList()
            override fun addPhrase(text: String) {
                if (text.isNotBlank() && !phrases.contains(text)) phrases.add(0, text)
            }
            override fun deletePhrase(text: String) {
                phrases.remove(text)
            }
            override fun exportJsonSnapshot(): String = "[]"
            override fun <T> withReadSnapshotLock(block: (String) -> T): T = block("[]")
            override fun prepareRestoreStage(restoreId: String, phrasesJson: String, overwrite: Boolean): Long = 0L
            override fun activateGeneration(restoreId: String, phraseGen: Long) = Unit
            override fun discardStage(restoreId: String) = Unit
        }
        val clips = mutableListOf(
            ClipboardRecord(1L, ClipboardBucket.RECENT, "上海市浦东新区张江", false, 100L),
        )
        val fakeClipStore = object : ClipboardStorePort {
            override fun listByBucket(bucket: ClipboardBucket, limit: Int) = clips.filter { it.bucket == bucket }
            override fun recordCopy(text: String, isSensitive: Boolean, policy: InputCapabilityPolicy) = Unit
            override fun moveBucket(id: Long, targetBucket: ClipboardBucket) = Unit
            override fun delete(id: Long) {
                clips.removeAll { it.id == id }
            }
            override fun clearBucket(bucket: ClipboardBucket) {
                clips.removeAll { it.bucket == bucket }
            }
        }
        val toasts = mutableListOf<String>()
        val host = object : SubPanelHost {
            override fun openPanel(panelId: SubPanelId, preserveTarget: Boolean) = Unit
            override fun closeToActiveKeyboard() = Unit
            override fun setAskPanelExpanded(expanded: Boolean) = Unit
            override fun setAskKeyboardDocked(docked: Boolean) = Unit
            override fun showToast(message: String) {
                toasts.add(message)
            }
        }
        val guard = EditorGuard(initialPolicy = PolicySynthesizer().synthesize(null, InMemoryPrefStore().prefs.value, true))
        val controller = ClipboardPanelController(
            originatingTarget = InputTarget.HOST_EDITOR,
            dispatcher = guard,
            clipboardStore = fakeClipStore,
            subPanelHost = host,
            onLaunchBigBang = { _, _ -> },
            phraseStore = fakePhraseStore,
        )

        assertTrue(controller.usesUnifiedPhraseStore)
        // Right swipe adds clipboard record to shared phraseStore
        controller.addRecordToFrequent(clips.first())
        assertEquals(listOf("上海市浦东新区张江"), fakePhraseStore.listPhrases())
        assertEquals(listOf("上海市浦东新区张江"), controller.listFrequentPhrases())

        // Manual custom add in FREQUENT tab writes to same phraseStore
        assertTrue(controller.addFrequentPhrase("收到，马上处理"))
        assertEquals(listOf("收到，马上处理", "上海市浦东新区张江"), fakePhraseStore.listPhrases())

        // Delete removes from shared phraseStore
        controller.deleteFrequentPhrase("收到，马上处理")
        assertEquals(listOf("上海市浦东新区张江"), fakePhraseStore.listPhrases())
    }

    @Test
    fun keyFeedbackControllerRespectsPrefsAndKinds() {
        val prefStore = InMemoryPrefStore()
        val sounds = mutableListOf<KeyFeedbackKind>()
        val haptics = mutableListOf<KeyFeedbackKind>()
        val driver = object : KeyFeedbackDriver {
            override fun playClickSound(kind: KeyFeedbackKind) {
                sounds.add(kind)
            }
            override fun performClickHaptic(kind: KeyFeedbackKind) {
                haptics.add(kind)
            }
        }
        val ctrl = KeyFeedbackController(prefStore, driver)

        prefStore.update { it.copy(soundOn = true, vibrateOn = true) }
        ctrl.onKeyFeedback(KeyFeedbackKind.LETTER)
        ctrl.onKeyFeedback(KeyFeedbackKind.MODIFIER)
        assertEquals(listOf(KeyFeedbackKind.LETTER, KeyFeedbackKind.MODIFIER), sounds)
        assertEquals(listOf(KeyFeedbackKind.LETTER, KeyFeedbackKind.MODIFIER), haptics)

        sounds.clear()
        haptics.clear()
        prefStore.update { it.copy(soundOn = false, vibrateOn = true) }
        ctrl.onKeyFeedback(KeyFeedbackKind.HEAVY)
        assertTrue(sounds.isEmpty())
        assertEquals(listOf(KeyFeedbackKind.HEAVY), haptics)
    }

    @Test
    fun extraPrefsSoundVolumeAndHapticStrengthDefaultsClampingAndPersistence() {
        val backing = mutableMapOf<String, Any?>()
        val fakePrefs = object : android.content.SharedPreferences {
            override fun getAll(): MutableMap<String, *> = backing.toMutableMap()
            override fun getString(key: String?, defValue: String?): String? = backing[key] as? String ?: defValue
            @Suppress("UNCHECKED_CAST")
            override fun getStringSet(key: String?, defValues: MutableSet<String>?): MutableSet<String>? =
                backing[key] as? MutableSet<String> ?: defValues
            override fun getInt(key: String?, defValue: Int): Int = backing[key] as? Int ?: defValue
            override fun getLong(key: String?, defValue: Long): Long = backing[key] as? Long ?: defValue
            override fun getFloat(key: String?, defValue: Float): Float = backing[key] as? Float ?: defValue
            override fun getBoolean(key: String?, defValue: Boolean): Boolean = backing[key] as? Boolean ?: defValue
            override fun contains(key: String?): Boolean = backing.containsKey(key)
            override fun edit(): android.content.SharedPreferences.Editor = object : android.content.SharedPreferences.Editor {
                private val pending = mutableMapOf<String, Any?>()
                private val removed = mutableSetOf<String>()
                private var cleared = false
                override fun putString(key: String?, value: String?) = apply { if (key != null) pending[key] = value }
                override fun putStringSet(key: String?, values: MutableSet<String>?) = apply { if (key != null) pending[key] = values }
                override fun putInt(key: String?, value: Int) = apply { if (key != null) pending[key] = value }
                override fun putLong(key: String?, value: Long) = apply { if (key != null) pending[key] = value }
                override fun putFloat(key: String?, value: Float) = apply { if (key != null) pending[key] = value }
                override fun putBoolean(key: String?, value: Boolean) = apply { if (key != null) pending[key] = value }
                override fun remove(key: String?) = apply { if (key != null) removed.add(key) }
                override fun clear() = apply { cleared = true }
                override fun commit(): Boolean {
                    apply()
                    return true
                }
                override fun apply() {
                    if (cleared) backing.clear()
                    removed.forEach { backing.remove(it) }
                    backing.putAll(pending)
                }
            }
            override fun registerOnSharedPreferenceChangeListener(listener: android.content.SharedPreferences.OnSharedPreferenceChangeListener?) = Unit
            override fun unregisterOnSharedPreferenceChangeListener(listener: android.content.SharedPreferences.OnSharedPreferenceChangeListener?) = Unit
        }

        val store = ExtraImePrefsStore(prefs = fakePrefs, fuzzyFile = null)
        assertEquals(0.55f, store.soundVolume.value, 0.0001f)
        assertEquals(0.32f, store.hapticStrength.value, 0.0001f)

        // Clamping out-of-range values
        store.setSoundVolume(1.75f)
        store.setHapticStrength(-0.4f)
        assertEquals(1.0f, store.soundVolume.value, 0.0001f)
        assertEquals(0.0f, store.hapticStrength.value, 0.0001f)

        // Normal values persist across reload
        store.setSoundVolume(0.73f)
        store.setHapticStrength(0.61f)
        val reloaded = ExtraImePrefsStore(prefs = fakePrefs, fuzzyFile = null)
        assertEquals(0.73f, reloaded.soundVolume.value, 0.0001f)
        assertEquals(0.61f, reloaded.hapticStrength.value, 0.0001f)

        // Out-of-range values already stored in SharedPreferences are clamped on load
        backing[ExtraImePrefsStore.KEY_SOUND_VOLUME] = 2.5f
        backing[ExtraImePrefsStore.KEY_HAPTIC_STRENGTH] = -1.2f
        val clampedReload = ExtraImePrefsStore(prefs = fakePrefs, fuzzyFile = null)
        assertEquals(1.0f, clampedReload.soundVolume.value, 0.0001f)
        assertEquals(0.0f, clampedReload.hapticStrength.value, 0.0001f)

        // NaN inputs and corrupted NaN prefs fall back to safe defaults instead of propagating NaN
        clampedReload.setSoundVolume(Float.NaN)
        clampedReload.setHapticStrength(Float.NaN)
        assertEquals(ExtraImePrefsStore.DEFAULT_SOUND_VOLUME, clampedReload.soundVolume.value, 0.0001f)
        assertEquals(ExtraImePrefsStore.DEFAULT_HAPTIC_STRENGTH, clampedReload.hapticStrength.value, 0.0001f)

        backing[ExtraImePrefsStore.KEY_SOUND_VOLUME] = Float.NaN
        backing[ExtraImePrefsStore.KEY_HAPTIC_STRENGTH] = Float.NaN
        val nanReload = ExtraImePrefsStore(prefs = fakePrefs, fuzzyFile = null)
        assertEquals(ExtraImePrefsStore.DEFAULT_SOUND_VOLUME, nanReload.soundVolume.value, 0.0001f)
        assertEquals(ExtraImePrefsStore.DEFAULT_HAPTIC_STRENGTH, nanReload.hapticStrength.value, 0.0001f)
    }

    @Test
    fun computePrimitiveScaleScalesMonotonicallyHandlesZeroAndNanAndBounds() {
        for (kind in KeyFeedbackKind.entries) {
            assertNull(AndroidKeyFeedbackDriver.computePrimitiveScale(kind, 0f))
            assertNull(AndroidKeyFeedbackDriver.computePrimitiveScale(kind, 0.005f))
            assertNull(AndroidKeyFeedbackDriver.computePrimitiveScale(kind, -0.5f))

            val nanScale = AndroidKeyFeedbackDriver.computePrimitiveScale(kind, Float.NaN)
            val defaultScale = AndroidKeyFeedbackDriver.computePrimitiveScale(kind, 0.32f)
            assertNotNull(nanScale)
            assertEquals(defaultScale!!, nanScale!!, 0.0001f)

            val s01 = AndroidKeyFeedbackDriver.computePrimitiveScale(kind, 0.1f)!!
            val s03 = AndroidKeyFeedbackDriver.computePrimitiveScale(kind, 0.3f)!!
            val s06 = AndroidKeyFeedbackDriver.computePrimitiveScale(kind, 0.6f)!!
            val s10 = AndroidKeyFeedbackDriver.computePrimitiveScale(kind, 1.0f)!!

            assertTrue("Scale not strictly monotonic for $kind: $s01 $s03 $s06 $s10",
                s01 < s03 && s03 < s06 && s06 < s10)

            val (minBound, maxBound) = when (kind) {
                KeyFeedbackKind.LETTER -> 0.08f to 0.80f
                KeyFeedbackKind.MODIFIER -> 0.14f to 1.00f
                KeyFeedbackKind.HEAVY -> 0.20f to 1.00f
            }
            for (v in listOf(s01, s03, s06, s10)) {
                assertTrue("Scale out of [$minBound, $maxBound] for $kind: $v", v in minBound..maxBound)
            }
            assertEquals(maxBound, s10, 0.0001f)
            assertEquals(s10, AndroidKeyFeedbackDriver.computePrimitiveScale(kind, 5.0f)!!, 0.0001f)
        }

        for (s in listOf(0.1f, 0.3f, 0.6f, 1.0f)) {
            val l = AndroidKeyFeedbackDriver.computePrimitiveScale(KeyFeedbackKind.LETTER, s)!!
            val m = AndroidKeyFeedbackDriver.computePrimitiveScale(KeyFeedbackKind.MODIFIER, s)!!
            val h = AndroidKeyFeedbackDriver.computePrimitiveScale(KeyFeedbackKind.HEAVY, s)!!
            assertTrue("Scale kind order failed at $s: $l $m $h", l < m && m <= h)
        }
    }

    @Test
    fun computeOneShotParamsScalesMonotonicallyHandlesZeroAndNanAndBounds() {
        for (kind in KeyFeedbackKind.entries) {
            assertNull(AndroidKeyFeedbackDriver.computeOneShotParams(kind, 0f))
            assertNull(AndroidKeyFeedbackDriver.computeOneShotParams(kind, 0.005f))
            assertNull(AndroidKeyFeedbackDriver.computeOneShotParams(kind, -0.5f))

            // NaN falls back to default 0.32f
            val nanParams = AndroidKeyFeedbackDriver.computeOneShotParams(kind, Float.NaN)
            val defaultParams = AndroidKeyFeedbackDriver.computeOneShotParams(kind, 0.32f)
            assertNotNull(nanParams)
            assertEquals(defaultParams, nanParams)

            // Non-decreasing viable LRA duration and strictly increasing amplitude across 0.1 < 0.3 < 0.6 < 1.0
            val p01 = AndroidKeyFeedbackDriver.computeOneShotParams(kind, 0.1f)!!
            val p03 = AndroidKeyFeedbackDriver.computeOneShotParams(kind, 0.3f)!!
            val p06 = AndroidKeyFeedbackDriver.computeOneShotParams(kind, 0.6f)!!
            val p10 = AndroidKeyFeedbackDriver.computeOneShotParams(kind, 1.0f)!!

            val (minMs, maxMs) = when (kind) {
                KeyFeedbackKind.LETTER -> 4L to 6L
                KeyFeedbackKind.MODIFIER -> 6L to 8L
                KeyFeedbackKind.HEAVY -> 8L to 10L
            }
            assertTrue("Duration not non-decreasing for $kind: $p01 $p03 $p06 $p10",
                p01.first <= p03.first && p03.first <= p06.first && p06.first <= p10.first)
            assertTrue("Duration outside [$minMs, $maxMs] ms for $kind: $p01 $p10",
                p01.first >= minMs && p10.first <= maxMs)
            assertTrue("Amplitude not strictly monotonic for $kind: $p01 $p03 $p06 $p10",
                p01.second < p03.second && p03.second < p06.second && p06.second < p10.second)

            // Amplitude clamped 30..255 even above 1.0f
            val pOver = AndroidKeyFeedbackDriver.computeOneShotParams(kind, 5.0f)!!
            assertEquals(p10, pOver)
            for (p in listOf(p01, p03, p06, p10)) {
                assertTrue(p.second in 30..255)
            }
        }

        // Ordering across kinds: LETTER < MODIFIER < HEAVY
        for (s in listOf(0.1f, 0.3f, 0.6f)) {
            val l = AndroidKeyFeedbackDriver.computeOneShotParams(KeyFeedbackKind.LETTER, s)!!
            val m = AndroidKeyFeedbackDriver.computeOneShotParams(KeyFeedbackKind.MODIFIER, s)!!
            val h = AndroidKeyFeedbackDriver.computeOneShotParams(KeyFeedbackKind.HEAVY, s)!!
            assertTrue("Duration kind order failed at $s: $l $m $h", l.first < m.first && m.first < h.first)
            assertTrue("Amplitude kind order failed at $s: $l $m $h", l.second < m.second && m.second < h.second)
        }
        val l1 = AndroidKeyFeedbackDriver.computeOneShotParams(KeyFeedbackKind.LETTER, 1.0f)!!
        val m1 = AndroidKeyFeedbackDriver.computeOneShotParams(KeyFeedbackKind.MODIFIER, 1.0f)!!
        val h1 = AndroidKeyFeedbackDriver.computeOneShotParams(KeyFeedbackKind.HEAVY, 1.0f)!!
        assertTrue(l1.first < m1.first && m1.first < h1.first)
        assertEquals(255, l1.second)
        assertEquals(255, m1.second)
        assertEquals(255, h1.second)
    }

    @Test
    fun landscapeHeightCapAndKeyAreaStayWithinTwoFifths() {
        for (tier in KeyboardHeightTier.entries) {
            // Portrait keeps full tier height unchanged
            assertEquals(tier.totalHeightDp, KeyboardCanvasView.effectiveTotalHeightDp(tier, false, 800))
            assertEquals(
                (tier.totalHeightDp - KeyboardCanvasView.TOP_BAR_HEIGHT_DP -
                    KeyboardCanvasView.HAIRLINE_HEIGHT_DP - KeyboardCanvasView.BOTTOM_PADDING_DP).coerceAtLeast(160),
                KeyboardCanvasView.keyAreaHeightDp(tier),
            )
            // Invalid screenHeightDp falls back cleanly
            assertEquals(tier.totalHeightDp, KeyboardCanvasView.effectiveTotalHeightDp(tier, true, 0))
            assertEquals(KeyboardCanvasView.keyAreaHeightDp(tier), KeyboardCanvasView.keyAreaHeightDp(tier, true, 0))

            // Landscape caps strictly <= 40% (2/5) of screen height across common phones
            for (screenH in listOf(360, 375, 412)) {
                val effTotal = KeyboardCanvasView.effectiveTotalHeightDp(tier, true, screenH)
                val keyArea = KeyboardCanvasView.keyAreaHeightDp(tier, true, screenH)
                val maxAllowed = (screenH * 0.40f).toInt()
                assertTrue("effTotal=$effTotal exceeded 40% ($maxAllowed) for screenH=$screenH tier=$tier", effTotal <= maxAllowed)
                assertTrue("keyArea=$keyArea below 88dp for screenH=$screenH tier=$tier", keyArea >= 88)
                assertEquals(
                    effTotal,
                    KeyboardCanvasView.LANDSCAPE_TOP_BAR_HEIGHT_DP +
                        KeyboardCanvasView.HAIRLINE_HEIGHT_DP +
                        keyArea +
                        KeyboardCanvasView.LANDSCAPE_BOTTOM_PADDING_DP,
                )
            }
        }
        // Xiaomi 17 Pro landscape (375dp): capped to exactly 150dp total, 115dp key area
        assertEquals(150, KeyboardCanvasView.effectiveTotalHeightDp(KeyboardHeightTier.STANDARD, true, 375))
        assertEquals(115, KeyboardCanvasView.keyAreaHeightDp(KeyboardHeightTier.STANDARD, true, 375))
    }

    @Test
    fun keyFeedbackControllerSampleHelpersTriggerIndividualDriverMethodsRegardlessOfPrefs() {
        val prefStore = InMemoryPrefStore()
        prefStore.update { it.copy(soundOn = false, vibrateOn = false) }
        val sounds = mutableListOf<KeyFeedbackKind>()
        val haptics = mutableListOf<KeyFeedbackKind>()
        val driver = object : KeyFeedbackDriver {
            override fun playClickSound(kind: KeyFeedbackKind) {
                sounds.add(kind)
            }
            override fun performClickHaptic(kind: KeyFeedbackKind) {
                haptics.add(kind)
            }
        }
        val ctrl = KeyFeedbackController(prefStore, driver)
        ctrl.playSoundSample()
        assertEquals(listOf(KeyFeedbackKind.LETTER), sounds)
        assertTrue(haptics.isEmpty())

        ctrl.playHapticSample(KeyFeedbackKind.MODIFIER)
        assertEquals(listOf(KeyFeedbackKind.LETTER), sounds)
        assertEquals(listOf(KeyFeedbackKind.MODIFIER), haptics)
    }

    @Test
    fun nextWordPredictionPrefDefaultsTrueAndPersists() {
        val backing = mutableMapOf<String, Any?>()
        val editor = object : android.content.SharedPreferences.Editor {
            override fun putString(key: String?, value: String?) = apply { if (key != null) backing[key] = value }
            override fun putStringSet(key: String?, values: MutableSet<String>?) = apply { if (key != null) backing[key] = values }
            override fun putInt(key: String?, value: Int) = apply { if (key != null) backing[key] = value }
            override fun putLong(key: String?, value: Long) = apply { if (key != null) backing[key] = value }
            override fun putFloat(key: String?, value: Float) = apply { if (key != null) backing[key] = value }
            override fun putBoolean(key: String?, value: Boolean) = apply { if (key != null) backing[key] = value }
            override fun remove(key: String?) = apply { if (key != null) backing.remove(key) }
            override fun clear() = apply { backing.clear() }
            override fun commit() = true
            override fun apply() = Unit
        }
        val prefs = object : android.content.SharedPreferences {
            override fun getAll(): MutableMap<String, *> = backing
            override fun getString(key: String?, defValue: String?) = backing[key] as? String ?: defValue
            @Suppress("UNCHECKED_CAST")
            override fun getStringSet(key: String?, defValues: MutableSet<String>?) = backing[key] as? MutableSet<String> ?: defValues
            override fun getInt(key: String?, defValue: Int) = backing[key] as? Int ?: defValue
            override fun getLong(key: String?, defValue: Long) = backing[key] as? Long ?: defValue
            override fun getFloat(key: String?, defValue: Float) = backing[key] as? Float ?: defValue
            override fun getBoolean(key: String?, defValue: Boolean) = backing[key] as? Boolean ?: defValue
            override fun contains(key: String?) = backing.containsKey(key)
            override fun edit() = editor
            override fun registerOnSharedPreferenceChangeListener(listener: android.content.SharedPreferences.OnSharedPreferenceChangeListener?) = Unit
            override fun unregisterOnSharedPreferenceChangeListener(listener: android.content.SharedPreferences.OnSharedPreferenceChangeListener?) = Unit
        }

        val store = ExtraImePrefsStore(prefs = prefs, fuzzyFile = null)
        assertTrue(store.nextWordPredictionOn.value)

        store.setNextWordPredictionOn(false)
        assertFalse(store.nextWordPredictionOn.value)
        assertEquals(false, backing[ExtraImePrefsStore.KEY_NEXT_WORD_PREDICTION])

        val reloaded = ExtraImePrefsStore(prefs = prefs, fuzzyFile = null)
        assertFalse(reloaded.nextWordPredictionOn.value)
    }

    @Test
    fun extraPrefsWhisperPickupDefaultsFalseAndPersists() {
        val backing = mutableMapOf<String, Any?>()
        val editor = object : android.content.SharedPreferences.Editor {
            override fun putString(key: String?, value: String?) = apply { if (key != null) backing[key] = value }
            override fun putStringSet(key: String?, values: MutableSet<String>?) = apply { if (key != null) backing[key] = values }
            override fun putInt(key: String?, value: Int) = apply { if (key != null) backing[key] = value }
            override fun putLong(key: String?, value: Long) = apply { if (key != null) backing[key] = value }
            override fun putFloat(key: String?, value: Float) = apply { if (key != null) backing[key] = value }
            override fun putBoolean(key: String?, value: Boolean) = apply { if (key != null) backing[key] = value }
            override fun remove(key: String?) = apply { if (key != null) backing.remove(key) }
            override fun clear() = apply { backing.clear() }
            override fun commit() = true
            override fun apply() = Unit
        }
        val prefs = object : android.content.SharedPreferences {
            override fun getAll(): MutableMap<String, *> = backing
            override fun getString(key: String?, defValue: String?) = backing[key] as? String ?: defValue
            @Suppress("UNCHECKED_CAST")
            override fun getStringSet(key: String?, defValues: MutableSet<String>?) = backing[key] as? MutableSet<String> ?: defValues
            override fun getInt(key: String?, defValue: Int) = backing[key] as? Int ?: defValue
            override fun getLong(key: String?, defValue: Long) = backing[key] as? Long ?: defValue
            override fun getFloat(key: String?, defValue: Float) = backing[key] as? Float ?: defValue
            override fun getBoolean(key: String?, defValue: Boolean) = backing[key] as? Boolean ?: defValue
            override fun contains(key: String?) = backing.containsKey(key)
            override fun edit() = editor
            override fun registerOnSharedPreferenceChangeListener(listener: android.content.SharedPreferences.OnSharedPreferenceChangeListener?) = Unit
            override fun unregisterOnSharedPreferenceChangeListener(listener: android.content.SharedPreferences.OnSharedPreferenceChangeListener?) = Unit
        }

        val store = ExtraImePrefsStore(prefs = prefs, fuzzyFile = null)
        assertFalse(store.whisperPickupOn.value)

        store.setWhisperPickupOn(true)
        assertTrue(store.whisperPickupOn.value)
        assertEquals(true, backing[ExtraImePrefsStore.KEY_WHISPER_PICKUP_ON])

        val reloaded = ExtraImePrefsStore(prefs = prefs, fuzzyFile = null)
        assertTrue(reloaded.whisperPickupOn.value)
    }

    @Test
    fun rerankModelProfileDefaultsToFull6x384AndPersists() {
        val backing = mutableMapOf<String, Any?>()
        val editor = object : android.content.SharedPreferences.Editor {
            override fun putString(key: String?, value: String?) = apply { if (key != null) backing[key] = value }
            override fun putStringSet(key: String?, values: MutableSet<String>?) = apply { if (key != null) backing[key] = values }
            override fun putInt(key: String?, value: Int) = apply { if (key != null) backing[key] = value }
            override fun putLong(key: String?, value: Long) = apply { if (key != null) backing[key] = value }
            override fun putFloat(key: String?, value: Float) = apply { if (key != null) backing[key] = value }
            override fun putBoolean(key: String?, value: Boolean) = apply { if (key != null) backing[key] = value }
            override fun remove(key: String?) = apply { if (key != null) backing.remove(key) }
            override fun clear() = apply { backing.clear() }
            override fun commit() = true
            override fun apply() = Unit
        }
        val prefs = object : android.content.SharedPreferences {
            override fun getAll(): MutableMap<String, *> = backing.toMutableMap()
            override fun getString(key: String?, defValue: String?) = backing[key] as? String ?: defValue
            @Suppress("UNCHECKED_CAST")
            override fun getStringSet(key: String?, defValues: MutableSet<String>?) = backing[key] as? MutableSet<String> ?: defValues
            override fun getInt(key: String?, defValue: Int) = backing[key] as? Int ?: defValue
            override fun getLong(key: String?, defValue: Long) = backing[key] as? Long ?: defValue
            override fun getFloat(key: String?, defValue: Float) = backing[key] as? Float ?: defValue
            override fun getBoolean(key: String?, defValue: Boolean) = backing[key] as? Boolean ?: defValue
            override fun contains(key: String?) = backing.containsKey(key)
            override fun edit() = editor
            override fun registerOnSharedPreferenceChangeListener(listener: android.content.SharedPreferences.OnSharedPreferenceChangeListener?) = Unit
            override fun unregisterOnSharedPreferenceChangeListener(listener: android.content.SharedPreferences.OnSharedPreferenceChangeListener?) = Unit
        }

        val store = ExtraImePrefsStore(prefs = prefs, fuzzyFile = null)
        assertEquals(RerankModelProfile.FULL_6X384, store.rerankModelProfile.value)

        store.setRerankModelProfile(RerankModelProfile.FAST_4X384)
        assertEquals(RerankModelProfile.FAST_4X384, store.rerankModelProfile.value)
        assertEquals("fast_4x384", backing[ExtraImePrefsStore.KEY_RERANK_MODEL_PROFILE])

        val reloaded = ExtraImePrefsStore(prefs = prefs, fuzzyFile = null)
        assertEquals(RerankModelProfile.FAST_4X384, reloaded.rerankModelProfile.value)

        backing[ExtraImePrefsStore.KEY_RERANK_MODEL_PROFILE] = "unknown_garbage"
        val fallback = ExtraImePrefsStore(prefs = prefs, fuzzyFile = null)
        assertEquals(RerankModelProfile.FULL_6X384, fallback.rerankModelProfile.value)
    }
}
