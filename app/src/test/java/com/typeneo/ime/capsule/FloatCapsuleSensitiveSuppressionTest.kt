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
        override fun show(x: Int, y: Int, onClick: () -> Unit, onDragTo: (x: Int, y: Int) -> Unit) {
            isShowing = true
        }
        override fun updatePosition(x: Int, y: Int) = Unit
        override fun hide() {
            isShowing = false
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
    }
}
