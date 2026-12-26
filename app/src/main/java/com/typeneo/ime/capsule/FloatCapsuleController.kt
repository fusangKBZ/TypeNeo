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
        val sizePx = (46 * d).toInt()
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
            dockedRight = this@AndroidFloatOverlayHost.dockedRight
            tucked = true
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
                        view.tucked = false
                    }
                    if (moved) {
                        onDragTo(startX + dx, startY + dy)
                    }
                    true
                }

                MotionEvent.ACTION_UP -> {
                    if (moved) {
                        val curDm = context.resources.displayMetrics
                        val curW = curDm.widthPixels
                        val curH = curDm.heightPixels
                        val curMinY = (48 * d).toInt()
                        val curMaxY = (curH - sizePx - (80 * d).toInt()).coerceAtLeast(curMinY)
                        val snapRight = (params.x + sizePx / 2) >= (curW / 2)
                        val snapX = if (snapRight) (curW - sizePx).coerceAtLeast(0) else 0
                        val snapY = params.y.coerceIn(curMinY, curMaxY)
                        hasUserPositioned = true
                        dockedRight = snapRight
                        view.dockedRight = snapRight
                        view.tucked = true
                        onDragTo(snapX, snapY)
                    } else {
                        onClick()
                    }
                    true
                }

                MotionEvent.ACTION_CANCEL -> {
                    view.tucked = true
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

        var tucked: Boolean = true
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
            val w = width.toFloat()
            val h = height.toFloat()
            val cy = h * 0.5f

            if (tucked) {
                // Slim translucent edge-tucked tab (~22dp peeking inward, flat against screen edge)
                val tabW = 22f * d
                val tabH = 40f * d
                val top = cy - tabH * 0.5f
                val bottom = cy + tabH * 0.5f
                val corner = 14f * d
                val left = if (dockedRight) w - tabW else 0f
                val right = if (dockedRight) w else tabW
                val radii = if (dockedRight) {
                    floatArrayOf(corner, corner, 0f, 0f, 0f, 0f, corner, corner)
                } else {
                    floatArrayOf(0f, 0f, corner, corner, corner, corner, 0f, 0f)
                }
                val bgAlpha = if (recording) 0xF0 else 0xB8
                fillPaint.color = (bgAlpha shl 24) or 0x00FFFFFF
                val path = android.graphics.Path().apply {
                    addRoundRect(android.graphics.RectF(left, top, right, bottom), radii, android.graphics.Path.Direction.CW)
                }
                canvas.drawPath(path, fillPaint)

                strokePaint.strokeWidth = if (recording) 1.5f * d else 1.0f * d
                strokePaint.color = if (recording) 0xFF1B5FE6.toInt() else 0xFFDCE3EE.toInt()
                canvas.drawPath(path, strokePaint)

                // Compact 3-bar wave centered in the visible tab
                val barCx = if (dockedRight) right - tabW * 0.52f else left + tabW * 0.52f
                val barW = 2.4f * d
                val gap = 2.4f * d
                val hSide = 7.5f * d
                val hCenter = 14f * d
                val r = barW * 0.5f
                barPaint.color = if (recording) 0xFFEF4444.toInt() else 0xE61B5FE6.toInt()
                canvas.drawRoundRect(barCx - gap - barW * 1.5f, cy - hSide * 0.5f, barCx - gap - barW * 0.5f, cy + hSide * 0.5f, r, r, barPaint)
                canvas.drawRoundRect(barCx - barW * 0.5f, cy - hCenter * 0.5f, barCx + barW * 0.5f, cy + hCenter * 0.5f, r, r, barPaint)
                canvas.drawRoundRect(barCx + gap + barW * 0.5f, cy - hSide * 0.5f, barCx + gap + barW * 1.5f, cy + hSide * 0.5f, r, r, barPaint)

                if (recording) {
                    val dotX = if (dockedRight) left + 5.5f * d else right - 5.5f * d
                    val dotY = top + 6f * d
                    fillPaint.color = 0xFFFFFFFF.toInt()
                    canvas.drawCircle(dotX, dotY, 4.2f * d, fillPaint)
                    canvas.drawCircle(dotX, dotY, 2.8f * d, dotPaint)
                }
                return
            }

            // Full translucent circle while dragging
            val cx = w * 0.5f
            val radius = (minOf(w, h) * 0.5f) - 2f * d
            fillPaint.color = 0xF2FFFFFF.toInt()
            canvas.drawCircle(cx, cy, radius, fillPaint)

            strokePaint.strokeWidth = if (recording) 1.8f * d else 1.0f * d
            strokePaint.color = if (recording) 0xFF1B5FE6.toInt() else 0xFFDCE3EE.toInt()
            canvas.drawCircle(cx, cy, radius, strokePaint)

            val barW = 3.2f * d
            val gap = 3.4f * d
            val hSide = 8.5f * d
            val hCenter = 16.5f * d
            val r = barW * 0.5f
            barPaint.color = if (recording) 0xFFEF4444.toInt() else 0xFF1B5FE6.toInt()
            val lx = cx - gap - barW * 1.5f
            canvas.drawRoundRect(lx, cy - hSide * 0.5f, lx + barW, cy + hSide * 0.5f, r, r, barPaint)
            val mx = cx - barW * 0.5f
            canvas.drawRoundRect(mx, cy - hCenter * 0.5f, mx + barW, cy + hCenter * 0.5f, r, r, barPaint)
            val rx = cx + gap + barW * 0.5f
            canvas.drawRoundRect(rx, cy - hSide * 0.5f, rx + barW, cy + hSide * 0.5f, r, r, barPaint)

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
