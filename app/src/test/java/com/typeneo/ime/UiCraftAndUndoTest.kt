package com.typeneo.ime

import com.typeneo.contracts.ClipboardBucket
import com.typeneo.contracts.InputTarget
import com.typeneo.contracts.PhraseStorePort
import com.typeneo.contracts.SubPanelHost
import com.typeneo.contracts.SubPanelId
import com.typeneo.di.InMemoryPrefStore
import com.typeneo.di.PolicySynthesizer
import com.typeneo.ime.guard.EditorGuard
import com.typeneo.ime.host.ImeFloatingInsetsHelper
import com.typeneo.ime.host.ImeInsetsRect
import com.typeneo.ime.keyboard.EnShiftState
import com.typeneo.ime.keyboard.KeyboardCanvasView
import com.typeneo.ime.keyboard.ShiftStateController
import com.typeneo.ime.keyboard.SwipeBubbleGeometry
import com.typeneo.ime.panels.ClipboardPanelController
import com.typeneo.ime.panels.QuickMenuController
import com.typeneo.ime.voice.VoiceWaveformMath
import com.typeneo.settings.KeyboardSkinCatalog
import com.typeneo.settings.SettingsActivity
import com.typeneo.settings.SettingsViewRoute
import com.typeneo.settings.TactileSpring
import com.typeneo.settings.ZeroClipDefaults
import com.typeneo.storage.FileClipboardStore
import com.typeneo.storage.InMemoryClipboardStore
import java.nio.file.Files
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class UiCraftAndUndoTest {

    // ==================== 1. Concentric Radii Calculation ====================

    @Test
    fun computeConcentricRadiusDpMatchesDesignSystemSpecsAndEdgeCases() {
        // Syllable rail: 4dp inner pill inside 7dp rail (pad = 3dp), compact 3dp inside 5dp
        assertEquals(
            4f,
            KeyboardSkinCatalog.computeConcentricRadiusDp(
                outerRadiusDp = 7f,
                borderWidthDp = 0f,
                paddingDp = 3f,
                minRadiusDp = 3f,
            ),
            1e-4f,
        )
        assertEquals(
            3f,
            KeyboardSkinCatalog.computeConcentricRadiusDp(
                outerRadiusDp = 5f,
                borderWidthDp = 0f,
                paddingDp = 3f,
                minRadiusDp = 3f,
            ),
            1e-4f,
        )

        // Skin preset card: outer 16dp, border 1..2dp, padding 10dp, min 6dp -> 6dp inner swatch
        assertEquals(
            6f,
            KeyboardSkinCatalog.computeConcentricRadiusDp(
                outerRadiusDp = 16f,
                borderWidthDp = 2f,
                paddingDp = 10f,
                minRadiusDp = 6f,
            ),
            1e-4f,
        )
        assertEquals(
            6f,
            KeyboardSkinCatalog.computeConcentricRadiusDp(
                outerRadiusDp = 16f,
                borderWidthDp = 1f,
                paddingDp = 10f,
                minRadiusDp = 6f,
            ),
            1e-4f,
        )

        // MiniKeyboardPreviewView: 10dp inside 14dp outer card
        assertEquals(
            10f,
            KeyboardSkinCatalog.computeConcentricRadiusDp(
                outerRadiusDp = ZeroClipDefaults.CARD_RADIUS_DP.toFloat(),
                borderWidthDp = 0f,
                paddingDp = 4f,
                minRadiusDp = 4f,
            ),
            1e-4f,
        )

        // Edge cases: NaN / Infinity / negative inputs clamp safely without throwing
        assertEquals(4f, KeyboardSkinCatalog.computeConcentricRadiusDp(Float.NaN, 1f, 2f), 1e-4f)
        assertEquals(4f, KeyboardSkinCatalog.computeConcentricRadiusDp(2f, 5f, 10f, minRadiusDp = 4f), 1e-4f)
        assertEquals(12f, KeyboardSkinCatalog.computeConcentricRadiusDp(12f, -3f, -4f, minRadiusDp = 4f), 1e-4f)
    }

    // ==================== 2. Syllable Rail Zero-Dead-Zone Nearest-Y Hit Testing ====================

    @Test
    fun resolveNearestSyllableHitIndexEliminatesGapDeadZoneAndHandlesBoundaries() {
        // Three 26dp pills separated by 3dp gaps: [3..29], [32..58], [61..87]
        val bounds = listOf(
            3f to 29f,
            32f to 58f,
            61f to 87f,
        )

        // Direct hits inside pills
        assertEquals(0, KeyboardCanvasView.resolveNearestSyllableHitIndex(15f, bounds))
        assertEquals(1, KeyboardCanvasView.resolveNearestSyllableHitIndex(45f, bounds))
        assertEquals(2, KeyboardCanvasView.resolveNearestSyllableHitIndex(70f, bounds))

        // Dead-zone gap between pill 0 (bottom 29) and pill 1 (top 32) resolves to nearest pill
        assertEquals(0, KeyboardCanvasView.resolveNearestSyllableHitIndex(30.0f, bounds))
        assertEquals(1, KeyboardCanvasView.resolveNearestSyllableHitIndex(31.2f, bounds))

        // Dead-zone gap between pill 1 (bottom 58) and pill 2 (top 61)
        assertEquals(1, KeyboardCanvasView.resolveNearestSyllableHitIndex(59.0f, bounds))
        assertEquals(2, KeyboardCanvasView.resolveNearestSyllableHitIndex(60.4f, bounds))

        // Rail padding margins above first and below last pill
        assertEquals(0, KeyboardCanvasView.resolveNearestSyllableHitIndex(0.5f, bounds))
        assertEquals(2, KeyboardCanvasView.resolveNearestSyllableHitIndex(95f, bounds))

        // Empty list & NaN safety
        assertEquals(-1, KeyboardCanvasView.resolveNearestSyllableHitIndex(20f, emptyList()))
        assertEquals(-1, KeyboardCanvasView.resolveNearestSyllableHitIndex(Float.NaN, bounds))
    }

    // ==================== 3. Clipboard Soft-Delete & 5s Undo Restore ====================

    private fun buildClipboardHarness(clock: () -> Long): Triple<ClipboardPanelController, InMemoryClipboardStore, MutableList<String>> {
        val phrases = mutableListOf<String>()
        val phraseStore = object : PhraseStorePort {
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
        val clipStore = InMemoryClipboardStore()
        val policy = PolicySynthesizer().synthesize(null, InMemoryPrefStore().prefs.value, true)
        val guard = EditorGuard(initialPolicy = policy)
        val host = object : SubPanelHost {
            override fun openPanel(panelId: SubPanelId, preserveTarget: Boolean) = Unit
            override fun closeToActiveKeyboard() = Unit
            override fun setAskPanelExpanded(expanded: Boolean) = Unit
            override fun setAskKeyboardDocked(docked: Boolean) = Unit
            override fun showToast(message: String) = Unit
        }
        val controller = ClipboardPanelController(
            originatingTarget = InputTarget.HOST_EDITOR,
            dispatcher = guard,
            clipboardStore = clipStore,
            subPanelHost = host,
            onLaunchBigBang = { _, _ -> },
            phraseStore = phraseStore,
            clockMs = clock,
        )
        return Triple(controller, clipStore, phrases)
    }

    @Test
    fun clipboardDeleteRecordAndUndoRestoresBothRecentAndPinnedRecords() {
        var now = 1_000L
        val (ctrl, store, _) = buildClipboardHarness { now }
        val policy = PolicySynthesizer().synthesize(null, InMemoryPrefStore().prefs.value, true)
        store.recordCopy("普通记录A", isSensitive = false, policy = policy)
        store.recordCopy("置顶记录B", isSensitive = false, policy = policy)
        val pinnedOriginal = store.listByBucket(ClipboardBucket.RECENT).first { it.text == "置顶记录B" }
        store.moveBucket(pinnedOriginal.id, ClipboardBucket.PINNED)

        // Delete RECENT record -> undo restores it
        val recentRec = ctrl.listActiveRecords().first { it.text == "普通记录A" }
        ctrl.deleteRecord(recentRec.id)
        assertTrue(ctrl.listActiveRecords().isEmpty())
        assertTrue(ctrl.hasPendingUndo())
        assertNotNull(ctrl.pendingUndoEntry())

        assertTrue(ctrl.undoLastDelete())
        assertFalse(ctrl.hasPendingUndo())
        assertEquals(listOf("普通记录A"), ctrl.listActiveRecords().map { it.text })

        // Switch to PINNED -> delete pinned record -> undo restores back into PINNED bucket!
        ctrl.selectBucket(ClipboardBucket.PINNED)
        val pinRec = ctrl.listActiveRecords().single()
        ctrl.deleteRecord(pinRec.id)
        assertTrue(ctrl.listActiveRecords().isEmpty())
        assertTrue(ctrl.hasPendingUndo())

        assertTrue(ctrl.undoLastDelete())
        assertEquals(listOf("置顶记录B"), ctrl.listActiveRecords().map { it.text })
    }

    @Test
    fun clipboardClearBucketAndFrequentPhraseDeleteSupportUndoAndExpireAfter5Seconds() {
        var now = 10_000L
        val (ctrl, store, phrases) = buildClipboardHarness { now }
        val policy = PolicySynthesizer().synthesize(null, InMemoryPrefStore().prefs.value, true)
        store.recordCopy("第一条", isSensitive = false, policy = policy)
        store.recordCopy("第二条", isSensitive = false, policy = policy)

        // Clear RECENT bucket -> undo restores all cleared records in exact original order
        val orderBeforeClear = ctrl.listActiveRecords().map { it.text }
        ctrl.clearActiveBucket()
        assertTrue(ctrl.listActiveRecords().isEmpty())
        assertTrue(ctrl.hasPendingUndo())
        assertEquals(ClipboardPanelController.UNDO_WINDOW_MS, ctrl.remainingUndoMs())
        now += 3_200L
        assertEquals(1_800L, ctrl.remainingUndoMs())
        assertTrue(ctrl.undoLastDelete())
        assertEquals(0L, ctrl.remainingUndoMs())
        assertEquals(orderBeforeClear, ctrl.listActiveRecords().map { it.text })

        // Clearing an already-empty bucket does not create spurious undo entry
        ctrl.selectBucket(ClipboardBucket.PINNED)
        ctrl.clearActiveBucket()
        assertFalse(ctrl.hasPendingUndo())
        assertNull(ctrl.pendingUndoEntry())

        // Frequent phrase delete + undo restores phrase
        ctrl.selectBucket(ClipboardBucket.FREQUENT)
        ctrl.addFrequentPhrase("短语1")
        ctrl.addFrequentPhrase("短语2")
        ctrl.deleteFrequentPhrase("短语2")
        assertEquals(listOf("短语1"), phrases)
        assertTrue(ctrl.hasPendingUndo())
        assertTrue(ctrl.undoLastDelete())
        assertEquals(listOf("短语2", "短语1"), phrases)

        // Undo expires strictly after 5000ms window
        ctrl.deleteFrequentPhrase("短语1")
        assertTrue(ctrl.hasPendingUndo())
        now += ClipboardPanelController.UNDO_WINDOW_MS + 1L
        assertFalse(ctrl.hasPendingUndo())
        assertEquals(0L, ctrl.remainingUndoMs())
        assertFalse(ctrl.undoLastDelete())
        assertEquals(listOf("短语2"), phrases)
    }

    @Test
    fun fileClipboardStoreUndoPreservesOrderTimestampsAndDoesNotPruneFullRecentWhenRestoringPinned() {
        val tempDir = Files.createTempDirectory("typeneo_clip_undo_test").toFile()
        try {
            var now = 50_000L
            val fileStore = FileClipboardStore(tempDir, maxRecentRecords = 3)
            val policy = PolicySynthesizer().synthesize(null, InMemoryPrefStore().prefs.value, true)
            val guard = EditorGuard(initialPolicy = policy)
            val host = object : SubPanelHost {
                override fun openPanel(panelId: SubPanelId, preserveTarget: Boolean) = Unit
                override fun closeToActiveKeyboard() = Unit
                override fun setAskPanelExpanded(expanded: Boolean) = Unit
                override fun setAskKeyboardDocked(docked: Boolean) = Unit
                override fun showToast(message: String) = Unit
            }
            val ctrl = ClipboardPanelController(
                originatingTarget = InputTarget.HOST_EDITOR,
                dispatcher = guard,
                clipboardStore = fileStore,
                subPanelHost = host,
                onLaunchBigBang = { _, _ -> },
                clockMs = { now },
            )

            // Seed 1 PINNED + 3 RECENT (at maxRecentRecords capacity) with distinct timestamps
            fileStore.restoreRecord(
                com.typeneo.contracts.ClipboardRecord(10L, ClipboardBucket.PINNED, "置顶条目", false, 1_000L),
                policy,
            )
            fileStore.restoreRecord(
                com.typeneo.contracts.ClipboardRecord(1L, ClipboardBucket.RECENT, "最早", false, 2_000L),
                policy,
            )
            fileStore.restoreRecord(
                com.typeneo.contracts.ClipboardRecord(2L, ClipboardBucket.RECENT, "中间", false, 3_000L),
                policy,
            )
            fileStore.restoreRecord(
                com.typeneo.contracts.ClipboardRecord(3L, ClipboardBucket.RECENT, "最新", false, 4_000L),
                policy,
            )

            // 1. Delete PINNED while RECENT is full -> Undo must NOT evict oldest RECENT item
            ctrl.selectBucket(ClipboardBucket.PINNED)
            ctrl.deleteRecord(10L)
            assertTrue(ctrl.listActiveRecords().isEmpty())
            assertTrue(ctrl.undoLastDelete())
            val restoredPinned = ctrl.listActiveRecords().single()
            assertEquals("置顶条目", restoredPinned.text)
            assertEquals(1_000L, restoredPinned.createdAtMs)

            ctrl.selectBucket(ClipboardBucket.RECENT)
            assertEquals(listOf("最新", "中间", "最早"), ctrl.listActiveRecords().map { it.text })

            // 2. Clear all RECENT -> Undo restores exact newest-first order and original timestamps
            ctrl.clearActiveBucket()
            assertTrue(ctrl.listActiveRecords().isEmpty())
            assertTrue(ctrl.undoLastDelete())
            assertEquals(listOf("最新", "中间", "最早"), ctrl.listActiveRecords().map { it.text })
            assertEquals(listOf(4_000L, 3_000L, 2_000L), ctrl.listActiveRecords().map { it.createdAtMs })
        } finally {
            tempDir.deleteRecursively()
        }
    }

    // ==================== 4. Swipe-Up Preview Bubble Thumb Clearance ====================

    @Test
    fun swipeBubbleGeometryLiftsAboveUpwardSlidingThumbAndDodgesOnRow1() {
        val density = 3f
        val kbdTop = 43f * density // 1dp hairline + 42dp TopBar
        val containerW = 360f * density
        val bw = 42f * density
        val bh = 42f * density

        // Case A: Bottom row "。" key swiped upward -> bubble stays >= 52dp above thumb pointerY!
        val anchorTopBottomRow = 160f * density
        val pointerYSwipedUp = 132f * density
        val pointerX = 290f * density
        val bottomSwipe = SwipeBubbleGeometry.computePosition(
            kbdTopPx = kbdTop,
            anchorCenterX = pointerX,
            anchorTopY = anchorTopBottomRow,
            pointerX = pointerX,
            pointerY = pointerYSwipedUp,
            bubbleWidthPx = bw,
            bubbleHeightPx = bh,
            containerWidthPx = containerW,
            density = density,
            isSwipeGesture = true,
        )
        val thumbScreenY = kbdTop + pointerYSwipedUp
        val bubbleBottom = bottomSwipe.y + bh
        assertFalse(bottomSwipe.dodgedLaterally)
        assertTrue(
            "Expected >= 52dp clearance between bubble bottom ($bubbleBottom) and thumb ($thumbScreenY)",
            thumbScreenY - bubbleBottom >= SwipeBubbleGeometry.THUMB_CLEARANCE_DP * density - 0.5f,
        )

        // Case B: Top row (Row 1) swiped upward -> hits top ceiling, deterministically dodges right when on left half
        val leftTopRow = SwipeBubbleGeometry.computePosition(
            kbdTopPx = kbdTop,
            anchorCenterX = 50f * density,
            anchorTopY = 8f * density,
            pointerX = 50f * density,
            pointerY = -20f * density,
            bubbleWidthPx = bw,
            bubbleHeightPx = bh,
            containerWidthPx = containerW,
            density = density,
            isSwipeGesture = true,
        )
        assertTrue(leftTopRow.dodgedLaterally)
        assertEquals(SwipeBubbleGeometry.MIN_TOP_MARGIN_DP * density, leftTopRow.y, 0.5f)
        assertTrue("Left-side thumb should dodge bubble to the right", leftTopRow.x > 50f * density)

        // Case C: Top row on right half -> dodges left away from right thumb
        val rightTopRow = SwipeBubbleGeometry.computePosition(
            kbdTopPx = kbdTop,
            anchorCenterX = 310f * density,
            anchorTopY = 8f * density,
            pointerX = 310f * density,
            pointerY = -20f * density,
            bubbleWidthPx = bw,
            bubbleHeightPx = bh,
            containerWidthPx = containerW,
            density = density,
            isSwipeGesture = true,
        )
        assertTrue(rightTopRow.dodgedLaterally)
        assertTrue("Right-side thumb should dodge bubble to the left", rightTopRow.x + bw < 310f * density)

        // Case D: Regular EN_26 tap preview stays centered directly above key without lateral dodge
        val tapPreview = SwipeBubbleGeometry.computePosition(
            kbdTopPx = kbdTop,
            anchorCenterX = 180f * density,
            anchorTopY = 60f * density,
            pointerX = 180f * density,
            pointerY = 70f * density,
            bubbleWidthPx = bw,
            bubbleHeightPx = bh,
            containerWidthPx = containerW,
            density = density,
            isSwipeGesture = false,
        )
        assertFalse(tapPreview.dodgedLaterally)
        assertEquals(180f * density - bw * 0.5f, tapPreview.x, 0.5f)
    }

    // ==================== 5. TactileSpring, VoiceWaveformMath, QuickPhrases Undo & Back-Stack ====================

    @Test
    fun tactileSpringAndVoiceWaveformMathProduceValidBoundedOutputs() {
        assertEquals(0f, TactileSpring.evalCriticallyDamped(0f), 1e-4f)
        assertEquals(1f, TactileSpring.evalCriticallyDamped(1f), 1e-4f)
        assertTrue(TactileSpring.evalCriticallyDamped(0.5f) in 0.7f..1.05f)
        assertEquals(0.5f, TactileSpring.valueToRatio(90, 80, 100), 1e-4f)
        assertEquals(90, TactileSpring.ratioToValue(0.5f, 80, 100))
        assertEquals(0xFF000000.toInt(), TactileSpring.blendArgb(0xFF000000.toInt(), 0xFFFFFFFF.toInt(), 0f))
        assertEquals(0xFFFFFFFF.toInt(), TactileSpring.blendArgb(0xFF000000.toInt(), 0xFFFFFFFF.toInt(), 1f))

        assertEquals(0f, VoiceWaveformMath.perceptualLevel(0f), 1e-4f)
        assertEquals(0f, VoiceWaveformMath.perceptualLevel(Float.NaN), 1e-4f)
        val quiet = VoiceWaveformMath.perceptualLevel(0.05f)
        val loud = VoiceWaveformMath.perceptualLevel(0.25f)
        assertTrue("Perceptual curve should boost quiet speech ($quiet) above linear", quiet > 0.35f)
        assertTrue("Loud speech ($loud) should be >= quiet ($quiet) and <= 1f", loud in quiet..1f)

        val sysBar = VoiceWaveformMath.barTargetRatio(3, 0f, 1.0f, isSystemOwnedMic = true)
        val idlePipeBar = VoiceWaveformMath.barTargetRatio(3, 0f, 1.0f, isSystemOwnedMic = false)
        assertTrue("SYSTEM_OWNED_MIC should breathe above silent IME_PIPE_PCM", sysBar > idlePipeBar)

        // 15-bar Prismatic Obsidian waveform curve: bounded & peak-weighted at center
        assertEquals(15, VoiceWaveformMath.PRISMATIC_BAR_COUNT)
        val centerPeak = VoiceWaveformMath.prismaticBarTargetRatio(7, 0.9f, 0f, isSystemOwnedMic = false)
        val edgeBar = VoiceWaveformMath.prismaticBarTargetRatio(0, 0.9f, 0f, isSystemOwnedMic = false)
        assertTrue("Center prismatic bar ($centerPeak) should rise higher than edge ($edgeBar)", centerPeak > edgeBar)
        for (i in 0 until VoiceWaveformMath.PRISMATIC_BAR_COUNT) {
            val pipeVal = VoiceWaveformMath.prismaticBarTargetRatio(i, 0.6f, 1.2f, isSystemOwnedMic = false)
            val sysVal = VoiceWaveformMath.prismaticBarTargetRatio(i, 0f, 1.2f, isSystemOwnedMic = true)
            assertTrue("Pipe prismatic bar $i out of bounds: $pipeVal", pipeVal in 0.14f..1.0f)
            assertTrue("System prismatic bar $i out of bounds: $sysVal", sysVal in 0.16f..0.94f)
        }
    }

    @Test
    fun quickMenuControllerDeletePhraseSupportsUndoAndSettingsParentRoutingIsCanonical() {
        val phrases = mutableListOf("测试短语A", "测试短语B")
        val phraseStore = object : PhraseStorePort {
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
        val policy = PolicySynthesizer().synthesize(null, InMemoryPrefStore().prefs.value, true)
        val guard = EditorGuard(initialPolicy = policy)
        val host = object : SubPanelHost {
            override fun openPanel(panelId: SubPanelId, preserveTarget: Boolean) = Unit
            override fun closeToActiveKeyboard() = Unit
            override fun setAskPanelExpanded(expanded: Boolean) = Unit
            override fun setAskKeyboardDocked(docked: Boolean) = Unit
            override fun showToast(message: String) = Unit
        }
        val prefStore = InMemoryPrefStore()
        val quickCtrl = QuickMenuController(
            originatingTarget = InputTarget.HOST_EDITOR,
            prefStore = prefStore,
            phraseStore = phraseStore,
            dispatcher = guard,
            subPanelHost = host,
            feedbackController = com.typeneo.ime.panels.KeyFeedbackController(
                prefStore = prefStore,
                driver = object : com.typeneo.ime.panels.KeyFeedbackDriver {
                    override fun playClickSound(kind: com.typeneo.ime.panels.KeyFeedbackKind) = Unit
                    override fun performClickHaptic(kind: com.typeneo.ime.panels.KeyFeedbackKind) = Unit
                },
            ),
        )
        quickCtrl.deletePhrase("测试短语A")
        assertEquals(listOf("测试短语B"), quickCtrl.listPhrases())
        assertTrue(quickCtrl.hasPendingDeletedPhraseUndo())
        assertEquals("测试短语A", quickCtrl.pendingDeletedPhrasePreview())
        assertTrue(quickCtrl.undoLastDeletedPhrase())
        assertFalse(quickCtrl.hasPendingDeletedPhraseUndo())
        assertTrue(quickCtrl.listPhrases().contains("测试短语A"))

        // SettingsActivity canonical parent resolution for empty-backstack deep links
        assertNull(SettingsActivity.resolveParentRoute(SettingsViewRoute.OVERVIEW))
        assertEquals(SettingsViewRoute.KEYBOARD_UX, SettingsActivity.resolveParentRoute(SettingsViewRoute.KEYBOARD_SKINS))
        assertEquals(SettingsViewRoute.KEYBOARD_UX, SettingsActivity.resolveParentRoute(SettingsViewRoute.APP_SCENES))
        assertEquals(SettingsViewRoute.BYOK_GATEWAY, SettingsActivity.resolveParentRoute(SettingsViewRoute.PROVIDER_EDITOR))
        assertEquals(SettingsViewRoute.OVERVIEW, SettingsActivity.resolveParentRoute(SettingsViewRoute.KEYBOARD_UX))
        assertEquals(SettingsViewRoute.OVERVIEW, SettingsActivity.resolveParentRoute(SettingsViewRoute.VOICE_AND_MEETING))
        assertEquals(SettingsViewRoute.OVERVIEW, SettingsActivity.resolveParentRoute(SettingsViewRoute.BYOK_GATEWAY))
        assertEquals(SettingsViewRoute.OVERVIEW, SettingsActivity.resolveParentRoute(SettingsViewRoute.DICT_MANAGER))
        assertEquals(SettingsViewRoute.OVERVIEW, SettingsActivity.resolveParentRoute(SettingsViewRoute.PRIVACY_AND_DIAG))
    }

    // ==================== 6. Floating Transparent Pinyin Overlay Insets ====================

    @Test
    fun floatingPinyinInsetsFlushWhenIdleAndOverlayWithoutPushingHostWhenTyping() {
        val col = ImeInsetsRect(left = 0, top = 0, right = 1080, bottom = 840)
        val anchorTop = 84 // 28dp @ 3x density

        // Idle: host sits flush at anchorTop (84), touchable region excludes the 28dp transparent band
        val idle = ImeFloatingInsetsHelper.compute(
            columnRect = col,
            anchorTopInWindow = anchorTop,
            floatingOverlayRects = emptyList(),
        )
        assertEquals(anchorTop, idle.contentTopInsets)
        assertEquals(anchorTop, idle.visibleTopInsets)
        assertEquals(listOf(ImeInsetsRect(0, 84, 1080, 840)), idle.touchableRects)

        // Composing: contentTopInsets NEVER changes (zero host jump!), only compact pinyin pill is added
        val pyPill = ImeInsetsRect(left = 18, top = 12, right = 210, bottom = 78)
        val typing = ImeFloatingInsetsHelper.compute(
            columnRect = col,
            anchorTopInWindow = anchorTop,
            floatingOverlayRects = listOf(pyPill),
        )
        assertEquals(idle.contentTopInsets, typing.contentTopInsets)
        assertEquals(idle.visibleTopInsets, typing.visibleTopInsets)
        assertEquals(
            listOf(ImeInsetsRect(0, 84, 1080, 840), pyPill),
            typing.touchableRects,
        )

        // Undo chip + temp syllable bar visible: empty rects filtered, visible pills unioned cleanly
        val undoPill = ImeInsetsRect(left = 720, top = 12, right = 1050, bottom = 78)
        val emptyRect = ImeInsetsRect(0, 0, 0, 0)
        val withOverlays = ImeFloatingInsetsHelper.compute(
            columnRect = col,
            anchorTopInWindow = anchorTop,
            floatingOverlayRects = listOf(pyPill, emptyRect, undoPill),
        )
        assertEquals(3, withOverlays.touchableRects.size)
        assertTrue(withOverlays.touchableRects.contains(undoPill))
        assertFalse(withOverlays.touchableRects.contains(emptyRect))

        // Inline / landscape mode (anchorTop == col.top): zero headroom offset
        val inline = ImeFloatingInsetsHelper.compute(
            columnRect = ImeInsetsRect(0, 0, 1080, 756),
            anchorTopInWindow = 0,
            floatingOverlayRects = emptyList(),
        )
        assertEquals(0, inline.contentTopInsets)
        assertEquals(listOf(ImeInsetsRect(0, 0, 1080, 756)), inline.touchableRects)
    }

    // ==================== 7. EN_26 Long-Press Case Inversion ====================

    @Test
    fun en26LongPressOutputsUppercaseNormallyAndLowercaseWhenCapsLocked() {
        // LOWER: short tap -> lowercase, long press -> uppercase
        assertEquals("a", KeyboardCanvasView.resolveEn26LetterOutput("a", EnShiftState.LOWER, isLongPress = false))
        assertEquals("A", KeyboardCanvasView.resolveEn26LetterOutput("a", EnShiftState.LOWER, isLongPress = true))

        // SHIFT_ONCE: both short tap and long press output uppercase
        assertEquals("M", KeyboardCanvasView.resolveEn26LetterOutput("m", EnShiftState.SHIFT_ONCE, isLongPress = false))
        assertEquals("M", KeyboardCanvasView.resolveEn26LetterOutput("m", EnShiftState.SHIFT_ONCE, isLongPress = true))

        // CAPS_LOCK: short tap -> uppercase, long press -> lowercase, and CAPS_LOCK stays locked
        val shift = ShiftStateController()
        shift.onShiftDown()
        assertEquals(EnShiftState.CAPS_LOCK, shift.onShiftLongPress())
        assertEquals("Q", KeyboardCanvasView.resolveEn26LetterOutput("q", shift.state, isLongPress = false))
        assertEquals("q", KeyboardCanvasView.resolveEn26LetterOutput("q", shift.state, isLongPress = true))
        shift.onNonShiftKeyPressed()
        assertEquals(EnShiftState.CAPS_LOCK, shift.state)
    }
}
