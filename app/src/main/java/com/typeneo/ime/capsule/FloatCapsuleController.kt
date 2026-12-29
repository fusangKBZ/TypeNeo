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
 * Horizontal tuck offset for the edge-docked semi-hidden floating icon.
 * Returns `0f` while dragging; when docked idle, shifts 52% of `sizePx` off-edge
 * so a ~48% (~17dp) semicircle remains cleanly visible and easy to tap.
 */
internal fun computeFloatingIconTuckOffsetPx(
    sizePx: Int,
    dockedRight: Boolean,
    dragging: Boolean,
): Float {
    if (dragging || sizePx <= 0) return 0f
    val shift = sizePx * 0.52f
    return if (dockedRight) shift else -shift
}

/**
 * Light frosted icon-only circular floating button (`36x36dp`, `#E6FFFFFF` idle / `#F5FFFFFF`
 * dragging or recording, `#DCE3EE` stroke / `#1B5FE6` when recording, cobalt-blue 3-bar voice
 * wave matching the TypeNeo logo; zero text).
 */
class AndroidFloatOverlayHost(private val context: Context) : FloatOverlayHostPort {
    private val windowManager: WindowManager? =
        context.getSystemService(Context.WINDOW_SERVICE) as? WindowManager

    private var capsuleView: FloatingIconView? = null
    private var layoutParams: WindowManager.LayoutParams? = null
    private var isRecording: Boolean = false
    private var hasUserPositioned: Boolean = false
    private var dockedRight: Boolean = true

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
            if (hasUserPositioned) {
                updatePosition(x, y)
            }
            return
        }
        val dm = context.resources.displayMetrics
        val d = dm.density
        val screenW = dm.widthPixels
        val screenH = dm.heightPixels
        val sizePx = (36 * d).toInt()
        val initX = if (hasUserPositioned) {
            if (dockedRight) (screenW - sizePx).coerceAtLeast(0) else 0
        } else {
            dockedRight = true
            (screenW - sizePx).coerceAtLeast(0)
        }
        val minY = (48 * d).toInt()
        val maxY = (screenH - sizePx - (80 * d).toInt()).coerceAtLeast(minY)
        val initY = (if (hasUserPositioned) y else (screenH * 0.38f).toInt()).coerceIn(minY, maxY)

        val view = FloatingIconView(context).apply {
            recording = isRecording
            dragging = false
            dockedRight = this@AndroidFloatOverlayHost.dockedRight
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
            this.x = initX
            this.y = initY
        }

        var downRawX = 0f
        var downRawY = 0f
        var startX = initX
        var startY = initY
        var moved = false
        val snapToNearestEdge = {
            val curDm = context.resources.displayMetrics
            val curW = curDm.widthPixels
            val curH = curDm.heightPixels
            val curMinY = (48 * d).toInt()
            val curMaxY = (curH - sizePx - (80 * d).toInt()).coerceAtLeast(curMinY)
            val snapRight = (params.x + sizePx / 2) >= (curW / 2)
            val snapX = if (snapRight) {
                (curW - sizePx).coerceAtLeast(0)
            } else {
                0
            }
            val snapY = params.y.coerceIn(curMinY, curMaxY)
            hasUserPositioned = true
            dockedRight = snapRight
            view.dockedRight = snapRight
            view.dragging = false
            onDragTo(snapX, snapY)
        }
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
                    if (!moved && (kotlin.math.abs(dx) > 6 || kotlin.math.abs(dy) > 6)) {
                        moved = true
                        view.dragging = true
                    }
                    if (moved) {
                        onDragTo(startX + dx, startY + dy)
                    }
                    true
                }

                MotionEvent.ACTION_UP -> {
                    if (moved) {
                        snapToNearestEdge()
                    } else {
                        view.dragging = false
                        onClick()
                    }
                    true
                }

                MotionEvent.ACTION_CANCEL -> {
                    if (moved) {
                        snapToNearestEdge()
                    } else {
                        view.dragging = false
                    }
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

        var dragging: Boolean = false
            set(value) {
                if (field != value) {
                    field = value
                    invalidate()
                }
            }

        var dockedRight: Boolean = true
            set(value) {
                if (field != value) {
                    field = value
                    invalidate()
                }
            }

        private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            color = 0xE6FFFFFF.toInt()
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
            val w = width.toFloat()
            val h = height.toFloat()
            val tuckX = computeFloatingIconTuckOffsetPx(width, dockedRight, dragging)
            val cx = w * 0.5f + tuckX
            val cy = h * 0.5f
            val strokeW = if (recording) 1.5f * d else 1.0f * d
            val radius = (minOf(w, h) * 0.5f) - strokeW * 0.5f - 1f * d

            fillPaint.color = if (dragging || recording) 0xF5FFFFFF.toInt() else 0xE6FFFFFF.toInt()
            canvas.drawCircle(cx, cy, radius, fillPaint)

            strokePaint.strokeWidth = strokeW
            strokePaint.color = if (recording) 0xFF1B5FE6.toInt() else 0xFFDCE3EE.toInt()
            canvas.drawCircle(cx, cy, radius, strokePaint)

            val barW = 2.4f * d
            val gap = 2.4f * d
            val hSide = 7f * d
            val hCenter = 13f * d
            val r = barW * 0.5f
            barPaint.color = 0xFF1B5FE6.toInt()
            val lx = cx - gap - barW * 1.5f
            canvas.drawRoundRect(lx, cy - hSide * 0.5f, lx + barW, cy + hSide * 0.5f, r, r, barPaint)
            val mx = cx - barW * 0.5f
            canvas.drawRoundRect(mx, cy - hCenter * 0.5f, mx + barW, cy + hCenter * 0.5f, r, r, barPaint)
            val rx = cx + gap + barW * 0.5f
            canvas.drawRoundRect(rx, cy - hSide * 0.5f, rx + barW, cy + hSide * 0.5f, r, r, barPaint)

            if (recording) {
                val dotX = if (dragging) {
                    cx + radius * 0.68f
                } else if (dockedRight) {
                    cx - radius * 0.58f
                } else {
                    cx + radius * 0.58f
                }
                val dotY = cy - radius * 0.55f
                fillPaint.color = 0xFFFFFFFF.toInt()
                canvas.drawCircle(dotX, dotY, 4.4f * d, fillPaint)
                canvas.drawCircle(dotX, dotY, 3.0f * d, dotPaint)
            }
        }
    }
}
