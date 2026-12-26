package com.typeneo.ime.capsule

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.PixelFormat
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import com.typeneo.contracts.PermissionProxyPort
import com.typeneo.contracts.PrefStorePort
import com.typeneo.contracts.RuntimePermissionKind

/**
 * Pure JVM abstraction over system floating overlay window management.
 */
interface FloatOverlayHostPort {
    val isShowing: Boolean
    fun show(x: Int, y: Int, onClick: () -> Unit, onDragTo: (x: Int, y: Int) -> Unit)
    fun updatePosition(x: Int, y: Int)
    fun hide()
    fun setRecordingState(recording: Boolean) {}
}

enum class CapsuleSyncState {
    HIDDEN_PREF_OFF,
    HIDDEN_PERMISSION_MISSING,
    HIDDEN_SENSITIVE_INPUT,
    VISIBLE,
}

/**
 * Default-OFF optional floating capsule controller strictly gated by:
 * 1. `prefs.floatCapsuleOn == true`
 * 2. `SYSTEM_ALERT_WINDOW` permission granted via [PermissionProxyPort]
 * 3. Active field is NOT password/PIN/incognito (`suppressForSensitiveInput == false`)
 */
class FloatCapsuleController(
    private val prefStore: PrefStorePort,
    private val permissionProxy: PermissionProxyPort,
    private val overlayHost: FloatOverlayHostPort,
    private val onCapsuleClick: () -> Unit = {},
    initialX: Int = 24,
    initialY: Int = 260,
) {
    var posX: Int = initialX
        private set

    var posY: Int = initialY
        private set

    var lastState: CapsuleSyncState = CapsuleSyncState.HIDDEN_PREF_OFF
        private set

    fun sync(suppressForSensitiveInput: Boolean = false): CapsuleSyncState {
        if (suppressForSensitiveInput) {
            overlayHost.hide()
            lastState = CapsuleSyncState.HIDDEN_SENSITIVE_INPUT
            return lastState
        }
        val prefs = prefStore.prefs.value
        if (!prefs.floatCapsuleOn) {
            overlayHost.hide()
            lastState = CapsuleSyncState.HIDDEN_PREF_OFF
            return lastState
        }
        if (!permissionProxy.isGranted(RuntimePermissionKind.SYSTEM_ALERT_WINDOW)) {
            overlayHost.hide()
            lastState = CapsuleSyncState.HIDDEN_PERMISSION_MISSING
            return lastState
        }
        overlayHost.show(
            x = posX,
            y = posY,
            onClick = onCapsuleClick,
            onDragTo = { x, y -> onDragTo(x, y) },
        )
        lastState = CapsuleSyncState.VISIBLE
        return lastState
    }

    fun setEnabled(
        enabled: Boolean,
        rationale: String = "开启悬浮胶囊需要“显示在其他应用上层”权限",
        onDenied: (() -> Unit)? = null,
    ) {
        if (!enabled) {
            prefStore.update { it.copy(floatCapsuleOn = false) }
            sync()
            return
        }
        if (permissionProxy.isGranted(RuntimePermissionKind.SYSTEM_ALERT_WINDOW)) {
            prefStore.update { it.copy(floatCapsuleOn = true) }
            sync()
            return
        }
        permissionProxy.requestPermission(
            permission = RuntimePermissionKind.SYSTEM_ALERT_WINDOW,
            rationale = rationale,
        ) { granted ->
            if (granted) {
                prefStore.update { it.copy(floatCapsuleOn = true) }
                sync()
            } else {
                prefStore.update { it.copy(floatCapsuleOn = false) }
                sync()
                onDenied?.invoke()
            }
        }
    }

    fun onDragTo(x: Int, y: Int) {
        posX = x
        posY = y
        if (overlayHost.isShowing) {
            overlayHost.updatePosition(x, y)
        }
    }

    fun destroy() {
        overlayHost.hide()
        lastState = CapsuleSyncState.HIDDEN_PREF_OFF
    }

    fun setRecordingState(recording: Boolean) {
        overlayHost.setRecordingState(recording)
    }
}

/**
 * Light frosted icon-only floating button (`46x46dp`, `#F2FFFFFF`, `#DCE3EE` stroke,
 * cobalt-blue 3-bar voice wave matching the TypeNeo logo; zero text).
 */
class AndroidFloatOverlayHost(private val context: Context) : FloatOverlayHostPort {
    private val windowManager: WindowManager? =
        context.getSystemService(Context.WINDOW_SERVICE) as? WindowManager

    private var capsuleView: FloatingIconView? = null
    private var layoutParams: WindowManager.LayoutParams? = null
    private var isRecording: Boolean = false

    override val isShowing: Boolean
        get() = capsuleView != null

    override fun setRecordingState(recording: Boolean) {
        isRecording = recording
        capsuleView?.let { v ->
            v.post { v.recording = recording }
        }
    }

    override fun show(x: Int, y: Int, onClick: () -> Unit, onDragTo: (x: Int, y: Int) -> Unit) {
        val wm = windowManager ?: return
        if (capsuleView != null) {
            updatePosition(x, y)
            return
        }
        val d = context.resources.displayMetrics.density
        val sizePx = (46 * d).toInt()
        val view = FloatingIconView(context).apply {
            recording = isRecording
            elevation = 6f * d
            contentDescription = "TypeNeo 会议实录悬浮图标"
        }

        val params = WindowManager.LayoutParams(
            sizePx,
            sizePx,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT,
        ).apply {
            gravity = Gravity.TOP or Gravity.START
            this.x = x
            this.y = y
        }

        var downRawX = 0f
        var downRawY = 0f
        var startX = x
        var startY = y
        var moved = false
        view.setOnTouchListener { _, event ->
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    downRawX = event.rawX
                    downRawY = event.rawY
                    startX = params.x
                    startY = params.y
                    moved = false
                    true
                }

                MotionEvent.ACTION_MOVE -> {
                    val dx = (event.rawX - downRawX).toInt()
                    val dy = (event.rawY - downRawY).toInt()
                    if (kotlin.math.abs(dx) > 6 || kotlin.math.abs(dy) > 6) {
                        moved = true
                    }
                    onDragTo(startX + dx, startY + dy)
                    true
                }

                MotionEvent.ACTION_UP -> {
                    if (!moved) onClick()
                    true
                }

                else -> false
            }
        }

        try {
            wm.addView(view, params)
            capsuleView = view
            layoutParams = params
        } catch (_: Throwable) {
            capsuleView = null
            layoutParams = null
        }
    }

    override fun updatePosition(x: Int, y: Int) {
        val wm = windowManager ?: return
        val view = capsuleView ?: return
        val params = layoutParams ?: return
        params.x = x
        params.y = y
        try {
            wm.updateViewLayout(view, params)
        } catch (_: Throwable) {
            // Window may have been detached externally.
        }
    }

    override fun hide() {
        val wm = windowManager ?: return
        val view = capsuleView ?: return
        try {
            wm.removeView(view)
        } catch (_: Throwable) {
            // Ignore if already removed.
        } finally {
            capsuleView = null
            layoutParams = null
        }
    }

    private class FloatingIconView(context: Context) : View(context) {
        var recording: Boolean = false
            set(value) {
                if (field != value) {
                    field = value
                    invalidate()
                }
            }

        private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            color = 0xF2FFFFFF.toInt()
        }
        private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
        }
        private val barPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            color = 0xFF1B5FE6.toInt()
        }
        private val dotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            color = 0xFFEF4444.toInt()
        }

        override fun onDraw(canvas: Canvas) {
            super.onDraw(canvas)
            val d = resources.displayMetrics.density
            val cx = width * 0.5f
            val cy = height * 0.5f
            val radius = (minOf(width, height) * 0.5f) - 2f * d

            // Soft white translucent circle
            fillPaint.color = 0xF2FFFFFF.toInt()
            canvas.drawCircle(cx, cy, radius, fillPaint)

            // Hairline border (cobalt blue tint while recording)
            strokePaint.strokeWidth = if (recording) 1.8f * d else 1.0f * d
            strokePaint.color = if (recording) 0xFF1B5FE6.toInt() else 0xFFDCE3EE.toInt()
            canvas.drawCircle(cx, cy, radius, strokePaint)

            // 3-bar minimalist voice wave icon matching the TypeNeo logo
            val barW = 3.2f * d
            val gap = 3.4f * d
            val hSide = 8.5f * d
            val hCenter = 16.5f * d
            val r = barW * 0.5f
            barPaint.color = if (recording) 0xFFEF4444.toInt() else 0xFF1B5FE6.toInt()
            // Left bar
            val lx = cx - gap - barW * 1.5f
            canvas.drawRoundRect(lx, cy - hSide * 0.5f, lx + barW, cy + hSide * 0.5f, r, r, barPaint)
            // Center bar
            val mx = cx - barW * 0.5f
            canvas.drawRoundRect(mx, cy - hCenter * 0.5f, mx + barW, cy + hCenter * 0.5f, r, r, barPaint)
            // Right bar
            val rx = cx + gap + barW * 0.5f
            canvas.drawRoundRect(rx, cy - hSide * 0.5f, rx + barW, cy + hSide * 0.5f, r, r, barPaint)

            // Tiny red recording dot at top-right when listening
            if (recording) {
                val dotX = cx + radius * 0.68f
                val dotY = cy - radius * 0.68f
                fillPaint.color = 0xFFFFFFFF.toInt()
                canvas.drawCircle(dotX, dotY, 5.2f * d, fillPaint)
                canvas.drawCircle(dotX, dotY, 3.6f * d, dotPaint)
            }
        }
    }
}
