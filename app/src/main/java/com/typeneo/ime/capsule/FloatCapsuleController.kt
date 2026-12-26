package com.typeneo.ime.capsule

import android.content.Context
import android.graphics.PixelFormat
import android.graphics.drawable.GradientDrawable
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import android.widget.LinearLayout
import android.widget.TextView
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
}

/**
 * Android `WindowManager` overlay host using `TYPE_APPLICATION_OVERLAY` + `FLAG_NOT_FOCUSABLE`.
 */
class AndroidFloatOverlayHost(private val context: Context) : FloatOverlayHostPort {
    private val windowManager: WindowManager? =
        context.getSystemService(Context.WINDOW_SERVICE) as? WindowManager

    private var capsuleView: View? = null
    private var layoutParams: WindowManager.LayoutParams? = null

    override val isShowing: Boolean
        get() = capsuleView != null

    override fun show(x: Int, y: Int, onClick: () -> Unit, onDragTo: (x: Int, y: Int) -> Unit) {
        val wm = windowManager ?: return
        if (capsuleView != null) {
            updatePosition(x, y)
            return
        }
        val d = context.resources.displayMetrics.density
        val view = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding((12 * d).toInt(), (7 * d).toInt(), (12 * d).toInt(), (7 * d).toInt())
            background = GradientDrawable().apply {
                setColor(0xE6181B20.toInt())
                cornerRadius = 999f * d
            }
            addView(View(context).apply {
                background = GradientDrawable().apply {
                    shape = GradientDrawable.OVAL
                    setColor(0xFF60A5FA.toInt())
                }
                layoutParams = LinearLayout.LayoutParams((7 * d).toInt(), (7 * d).toInt()).apply {
                    marginEnd = (6 * d).toInt()
                }
            })
            addView(TextView(context).apply {
                text = "TypeNeo AI"
                textSize = 12f
                setTextColor(0xFFFFFFFF.toInt())
            })
        }

        val params = WindowManager.LayoutParams(
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.WRAP_CONTENT,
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
}
