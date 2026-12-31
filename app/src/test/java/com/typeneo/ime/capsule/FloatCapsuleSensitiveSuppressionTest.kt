package com.typeneo.ime.capsule

import com.typeneo.contracts.PermissionProxyPort
import com.typeneo.contracts.RuntimePermissionKind
import com.typeneo.contracts.TypeNeoPrefs
import com.typeneo.di.InMemoryPrefStore
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class FloatCapsuleSensitiveSuppressionTest {

    private class FakeOverlayHost : FloatOverlayHostPort {
        override var isShowing: Boolean = false
        var screenConfigChangeCount: Int = 0
        override fun show(x: Int, y: Int, onClick: () -> Unit, onDragTo: (x: Int, y: Int) -> Unit) {
            isShowing = true
        }
        override fun updatePosition(x: Int, y: Int) = Unit
        override fun hide() {
            isShowing = false
        }
        override fun onScreenConfigChanged() {
            screenConfigChangeCount++
        }
    }

    private class AlwaysGrantedProxy : PermissionProxyPort {
        override fun isGranted(permission: RuntimePermissionKind): Boolean = true
        override fun requestPermission(permission: RuntimePermissionKind, rationale: String, onResult: (Boolean) -> Unit) {
            onResult(true)
        }
    }

    @Test
    fun suppressesCapsuleOnSensitiveFieldsAndRestoresAfterwards() {
        val prefs = InMemoryPrefStore(TypeNeoPrefs(floatCapsuleOn = true))
        val host = FakeOverlayHost()
        val controller = FloatCapsuleController(prefs, AlwaysGrantedProxy(), host)

        assertEquals(CapsuleSyncState.VISIBLE, controller.sync(suppressForSensitiveInput = false))
        assertTrue(host.isShowing)

        assertEquals(CapsuleSyncState.HIDDEN_SENSITIVE_INPUT, controller.sync(suppressForSensitiveInput = true))
        assertFalse(host.isShowing)

        assertEquals(CapsuleSyncState.VISIBLE, controller.sync(suppressForSensitiveInput = false))
        assertTrue(host.isShowing)
    }

    @Test
    fun computeFloatingIconTuckOffsetPxFollowsDockAndDragState() {
        val sizePx = 100
        assertEquals(
            52f,
            computeFloatingIconTuckOffsetPx(sizePx = sizePx, dockedRight = true, dragging = false),
            0.001f,
        )
        assertEquals(
            -52f,
            computeFloatingIconTuckOffsetPx(sizePx = sizePx, dockedRight = false, dragging = false),
            0.001f,
        )
        assertEquals(
            0f,
            computeFloatingIconTuckOffsetPx(sizePx = sizePx, dockedRight = true, dragging = true),
            0.001f,
        )
        assertEquals(
            0f,
            computeFloatingIconTuckOffsetPx(sizePx = sizePx, dockedRight = false, dragging = true),
            0.001f,
        )
        assertEquals(
            0f,
            computeFloatingIconTuckOffsetPx(sizePx = 0, dockedRight = false, dragging = false),
            0.0f,
        )
        // Expanded from edge (tucked = false) keeps full icon visible on both sides
        assertEquals(
            0f,
            computeFloatingIconTuckOffsetPx(sizePx = sizePx, dockedRight = true, dragging = false, tucked = false),
            0.0f,
        )
        assertEquals(
            0f,
            computeFloatingIconTuckOffsetPx(sizePx = sizePx, dockedRight = false, dragging = false, tucked = false),
            0.0f,
        )
    }

    @Test
    fun resolveFloatIconTapActionRequiresTwoStepWhenTucked() {
        assertEquals(FloatIconTapAction.EXPAND_FROM_EDGE, resolveFloatIconTapAction(currentlyTucked = true))
        assertEquals(FloatIconTapAction.OPEN_PANEL, resolveFloatIconTapAction(currentlyTucked = false))
    }

    @Test
    fun computeEdgeDockedPositionReanchorsAcrossPortraitLandscapePortrait() {
        val density = 3f
        val sizePx = (36 * density).toInt()
        val portraitW = 1200
        val portraitH = 2600
        val landscapeW = 2600
        val landscapeH = 1200

        // Right-docked round-trip: portrait -> landscape -> portrait
        val p1Right = computeEdgeDockedPosition(portraitW, portraitH, sizePx, density, dockedRight = true, yFraction = 0.38f)
        assertEquals(portraitW - sizePx, p1Right.first)
        assertEquals((portraitH * 0.38f).toInt(), p1Right.second)

        val lRight = computeEdgeDockedPosition(landscapeW, landscapeH, sizePx, density, dockedRight = true, yFraction = 0.38f)
        assertEquals(landscapeW - sizePx, lRight.first)
        assertTrue("Landscape Y must be within screen bounds: ${lRight.second}", lRight.second in (24 * density).toInt()..(landscapeH - sizePx - (36 * density).toInt()))

        val p2Right = computeEdgeDockedPosition(portraitW, portraitH, sizePx, density, dockedRight = true, yFraction = 0.38f)
        assertEquals(p1Right, p2Right)

        // Left-docked round-trip: portrait -> landscape -> portrait
        val p1Left = computeEdgeDockedPosition(portraitW, portraitH, sizePx, density, dockedRight = false, yFraction = 0.55f)
        assertEquals(0, p1Left.first)

        val lLeft = computeEdgeDockedPosition(landscapeW, landscapeH, sizePx, density, dockedRight = false, yFraction = 0.55f)
        assertEquals(0, lLeft.first)
        assertTrue(lLeft.second in (24 * density).toInt()..(landscapeH - sizePx - (36 * density).toInt()))

        val p2Left = computeEdgeDockedPosition(portraitW, portraitH, sizePx, density, dockedRight = false, yFraction = 0.55f)
        assertEquals(p1Left, p2Left)

        // NaN / extreme yFraction and bad density safely clamp
        val nanPos = computeEdgeDockedPosition(landscapeW, landscapeH, sizePx, density = Float.NaN, dockedRight = true, yFraction = Float.NaN)
        assertEquals(landscapeW - sizePx, nanPos.first)
        assertEquals((landscapeH * 0.38f).toInt(), nanPos.second)

        val belowMin = computeEdgeDockedPosition(landscapeW, landscapeH, sizePx, density, dockedRight = false, yFraction = -5f)
        assertEquals(0, belowMin.first)
        assertEquals((24 * density).toInt(), belowMin.second)

        val aboveMax = computeEdgeDockedPosition(landscapeW, landscapeH, sizePx, density, dockedRight = true, yFraction = 9f)
        assertEquals(landscapeW - sizePx, aboveMax.first)
        assertEquals(landscapeH - sizePx - (36 * density).toInt(), aboveMax.second)

        // Tiny screen (smaller than sizePx) stays safe
        val tiny = computeEdgeDockedPosition(50, 50, sizePx, density, dockedRight = true, yFraction = 0.5f)
        assertEquals(0, tiny.first)
        assertEquals((48 * density).toInt(), tiny.second)
    }

    @Test
    fun onConfigurationChangedDelegatesToOverlayHost() {
        val prefs = InMemoryPrefStore(TypeNeoPrefs(floatCapsuleOn = true))
        val host = FakeOverlayHost()
        val controller = FloatCapsuleController(prefs, AlwaysGrantedProxy(), host)

        assertEquals(0, host.screenConfigChangeCount)
        controller.onConfigurationChanged()
        assertEquals(1, host.screenConfigChangeCount)
        controller.onConfigurationChanged()
        assertEquals(2, host.screenConfigChangeCount)
    }

    @Test
    fun syncTrackedPositionUpdatesCoordinatesWithoutOverlayLoop() {
        var updateCalls = 0
        val host = object : FloatOverlayHostPort {
            override var isShowing: Boolean = true
            override fun show(x: Int, y: Int, onClick: () -> Unit, onDragTo: (x: Int, y: Int) -> Unit) = Unit
            override fun updatePosition(x: Int, y: Int) {
                updateCalls++
            }
            override fun hide() = Unit
        }
        val controller = FloatCapsuleController(InMemoryPrefStore(TypeNeoPrefs(floatCapsuleOn = true)), AlwaysGrantedProxy(), host)
        controller.syncTrackedPosition(2492, 456)
        assertEquals(2492, controller.posX)
        assertEquals(456, controller.posY)
        assertEquals(0, updateCalls)
    }
}
