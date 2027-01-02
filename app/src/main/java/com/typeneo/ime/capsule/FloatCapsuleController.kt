package com.typeneo.ime.capsule

import android.animation.Animator
import android.animation.AnimatorListenerAdapter
import android.animation.ValueAnimator
import android.content.ComponentCallbacks
import android.content.Context
import android.content.res.Configuration
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.BitmapShader
import android.graphics.Canvas
import android.graphics.LinearGradient
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.PixelFormat
import android.graphics.Shader
import android.graphics.SweepGradient
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.view.Gravity
import android.view.MotionEvent
import android.view.VelocityTracker
import android.view.View
import android.view.ViewConfiguration
import android.view.WindowManager
import android.view.animation.LinearInterpolator
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.roundToInt
import kotlin.math.roundToLong
import com.typeneo.contracts.PermissionProxyPort
import com.typeneo.contracts.PrefStorePort
import com.typeneo.contracts.RuntimePermissionKind
import com.typeneo.ime.keyboard.SkinSparkleDrawer
import com.typeneo.settings.FloatIconStyle
import com.typeneo.settings.KeyboardSkinCatalog
import com.typeneo.settings.KeyboardSkinSpec

/**
 * Pure JVM abstraction over system floating overlay window management.
 */
interface FloatOverlayHostPort {
    val isShowing: Boolean
    fun show(x: Int, y: Int, onClick: () -> Unit, onDragTo: (x: Int, y: Int) -> Unit)
    fun updatePosition(x: Int, y: Int)
    fun hide()
    fun setRecordingState(recording: Boolean) {}
    fun updateAppearance(skin: KeyboardSkinSpec, customIconBitmap: Bitmap?) {}
    fun onScreenConfigChanged() {}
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

    internal fun syncTrackedPosition(x: Int, y: Int) {
        posX = x
        posY = y
    }

    fun onConfigurationChanged() {
        overlayHost.onScreenConfigChanged()
    }

    fun destroy() {
        overlayHost.hide()
        lastState = CapsuleSyncState.HIDDEN_PREF_OFF
    }

    fun setRecordingState(recording: Boolean) {
        overlayHost.setRecordingState(recording)
    }

    fun updateAppearance(skin: KeyboardSkinSpec, customIconBitmap: Bitmap?) {
        overlayHost.updateAppearance(skin, customIconBitmap)
    }
}

internal enum class FloatIconTapAction {
    EXPAND_FROM_EDGE,
    OPEN_PANEL,
}

internal fun resolveFloatIconTapAction(currentlyTucked: Boolean): FloatIconTapAction =
    if (currentlyTucked) FloatIconTapAction.EXPAND_FROM_EDGE else FloatIconTapAction.OPEN_PANEL

/**
 * Horizontal tuck offset for the edge-docked semi-hidden floating icon.
 * Returns `0f` while dragging or expanded (`tucked == false`); when docked idle,
 * shifts 52% of `sizePx` off-edge so a ~48% (~17dp) semicircle remains cleanly visible.
 */
internal fun computeFloatingIconTuckOffsetPx(
    sizePx: Int,
    dockedRight: Boolean,
    dragging: Boolean,
    tucked: Boolean = true,
): Float {
    if (dragging || !tucked || sizePx <= 0) return 0f
    val shift = sizePx * 0.52f
    return if (dockedRight) shift else -shift
}

/**
 * Pure-Kotlin edge-docking position calculation for both portrait and landscape screens.
 * Keeps the icon flush against the docked left/right edge and proportionally clamped along Y.
 */
internal fun computeEdgeDockedPosition(
    screenW: Int,
    screenH: Int,
    sizePx: Int,
    density: Float,
    dockedRight: Boolean,
    yFraction: Float,
): Pair<Int, Int> {
    val safeSize = sizePx.coerceAtLeast(0)
    val safeW = screenW.coerceAtLeast(safeSize)
    val safeH = screenH.coerceAtLeast(safeSize)
    val safeDensity = if (density.isFinite() && density > 0f) density else 1f
    val isLandscape = safeW > safeH
    val minY = ((if (isLandscape) 24f else 48f) * safeDensity).toInt()
    val bottomInset = ((if (isLandscape) 36f else 80f) * safeDensity).toInt()
    val maxY = (safeH - safeSize - bottomInset).coerceAtLeast(minY)
    val safeFrac = if (yFraction.isFinite()) yFraction.coerceIn(0f, 1f) else 0.38f
    val x = if (dockedRight) (safeW - safeSize).coerceAtLeast(0) else 0
    val y = (safeH * safeFrac).toInt().coerceIn(minY, maxY)
    return x to y
}

/**
 * Light frosted icon-only circular floating button (`36x36dp`, `#E6FFFFFF` idle / `#F5FFFFFF`
 * dragging or recording, `#DCE3EE` stroke / `#1B5FE6` when recording, cobalt-blue 3-bar voice
 * wave matching the TypeNeo logo; zero text).
 */
class AndroidFloatOverlayHost(
    private val context: Context,
    private val onTapHaptic: (() -> Unit)? = null,
    private val initialSkinProvider: (() -> KeyboardSkinSpec)? = null,
) : FloatOverlayHostPort {
    private val windowManager: WindowManager? =
        context.getSystemService(Context.WINDOW_SERVICE) as? WindowManager

    private val appearanceLock = Any()
    private var appearanceSynced: Boolean = false
    private var capsuleView: FloatingIconView? = null
    private var layoutParams: WindowManager.LayoutParams? = null
    private var isRecording: Boolean = false
    private var hasUserPositioned: Boolean = false
    private var dockedRight: Boolean = true
    private var dockedYFraction: Float = 0.38f
    private var lastOnDragTo: ((Int, Int) -> Unit)? = null
    private val mainHandler = Handler(Looper.getMainLooper())
    private var componentCallbacks: ComponentCallbacks? = null
    private var pendingImmediateRunnable: Runnable? = null
    private var pendingReanchorRunnable: Runnable? = null
    private var pendingRetuckRunnable: Runnable? = null
    private var edgeSnapAnimator: ValueAnimator? = null
    private var velocityTracker: VelocityTracker? = null
    private var currentSkin: KeyboardSkinSpec = KeyboardSkinCatalog.CLOUD_MIST
    private var customIconBitmap: Bitmap? = null
    private var cachedIdleAvatarName: String? = null
    private var cachedIdleAvatarBmp: Bitmap? = null
    private var cachedRecAvatarName: String? = null
    private var cachedRecAvatarBmp: Bitmap? = null

    override val isShowing: Boolean
        get() = capsuleView != null

    override fun setRecordingState(recording: Boolean) {
        isRecording = recording
        capsuleView?.let { v ->
            v.post { v.recording = recording }
        }
    }

    override fun updateAppearance(skin: KeyboardSkinSpec, customIconBitmap: Bitmap?) {
        val idleName = skin.floatIcon.idleAvatarResName
        val recName = skin.floatIcon.recordingAvatarResName
        val targetView: FloatingIconView?
        val idleBmpSnapshot: Bitmap?
        val recBmpSnapshot: Bitmap?
        synchronized(appearanceLock) {
            currentSkin = skin
            this.customIconBitmap = customIconBitmap
            appearanceSynced = true
            if (idleName != cachedIdleAvatarName) {
                cachedIdleAvatarName = idleName
                cachedIdleAvatarBmp = decodeRes(idleName)
            }
            if (recName != cachedRecAvatarName) {
                cachedRecAvatarName = recName
                cachedRecAvatarBmp = decodeRes(recName)
            }
            targetView = capsuleView
            idleBmpSnapshot = cachedIdleAvatarBmp
            recBmpSnapshot = cachedRecAvatarBmp
        }
        targetView?.let { v ->
            v.post {
                v.applyAppearance(
                    skin = skin,
                    customBmp = customIconBitmap,
                    idleBmp = idleBmpSnapshot,
                    recBmp = recBmpSnapshot,
                )
            }
        }
    }

    private fun decodeRes(resName: String?): Bitmap? {
        val resId = KeyboardSkinCatalog.resolveDrawableResId(resName)
        if (resId == 0) return null
        val targetPx = (56f * context.resources.displayMetrics.density).toInt().coerceAtLeast(160)
        return com.typeneo.ime.skin.SkinBitmapCache.decodeDrawable(
            context.resources,
            resId,
            reqWidthPx = targetPx,
            reqHeightPx = targetPx,
        )
    }

    private fun resolveScreenBounds(): Pair<Int, Int> {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val b = windowManager?.currentWindowMetrics?.bounds
            if (b != null && b.width() > 0 && b.height() > 0) {
                return b.width() to b.height()
            }
        }
        val dm = context.resources.displayMetrics
        return dm.widthPixels to dm.heightPixels
    }

    private fun registerComponentCallbacks() {
        if (componentCallbacks != null) return
        val appCtx = context.applicationContext ?: return
        val cb = object : ComponentCallbacks {
            override fun onConfigurationChanged(newConfig: Configuration) {
                scheduleEdgeReanchor()
            }

            override fun onLowMemory() = Unit
        }
        try {
            appCtx.registerComponentCallbacks(cb)
            componentCallbacks = cb
        } catch (_: Throwable) {
            componentCallbacks = null
        }
    }

    private fun unregisterComponentCallbacks() {
        val cb = componentCallbacks ?: return
        componentCallbacks = null
        val appCtx = context.applicationContext ?: return
        try {
            appCtx.unregisterComponentCallbacks(cb)
        } catch (_: Throwable) {
            // Ignore if already unregistered.
        }
    }

    private fun scheduleEdgeReanchor() {
        val view = capsuleView ?: return
        pendingImmediateRunnable?.let { view.removeCallbacks(it) }
        pendingReanchorRunnable?.let { view.removeCallbacks(it) }
        val immediate = Runnable {
            pendingImmediateRunnable = null
            if (capsuleView === view) {
                reanchorToEdgeForCurrentScreen()
            }
        }
        pendingImmediateRunnable = immediate
        view.post(immediate)
        val delayed = Runnable {
            pendingReanchorRunnable = null
            if (capsuleView === view) {
                reanchorToEdgeForCurrentScreen()
            }
        }
        pendingReanchorRunnable = delayed
        view.postDelayed(delayed, 150L)
    }

    private fun cancelPendingRetuck(view: View? = null) {
        val r = pendingRetuckRunnable ?: return
        pendingRetuckRunnable = null
        mainHandler.removeCallbacks(r)
        view?.removeCallbacks(r)
    }

    private fun cancelEdgeSnapAnimator() {
        edgeSnapAnimator?.cancel()
        edgeSnapAnimator = null
    }

    private fun recycleVelocityTracker() {
        velocityTracker?.recycle()
        velocityTracker = null
    }

    private fun scheduleAutoRetuck(view: FloatingIconView) {
        cancelPendingRetuck(view)
        val r = Runnable {
            pendingRetuckRunnable = null
            if (capsuleView === view && !view.dragging) {
                view.setTucked(true, animate = true)
            }
        }
        pendingRetuckRunnable = r
        mainHandler.postDelayed(r, AUTO_RETUCK_DELAY_MS)
    }

    private fun reanchorToEdgeForCurrentScreen() {
        val view = capsuleView ?: return
        val params = layoutParams ?: return
        if (view.dragging) return
        val wm = windowManager ?: return
        val (curW, curH) = resolveScreenBounds()
        val d = context.resources.displayMetrics.density
        val sizePx = params.width.takeIf { it > 0 } ?: (WINDOW_SIZE_DP * d).roundToInt()
        val (snapX, snapY) = computeEdgeDockedPosition(
            screenW = curW,
            screenH = curH,
            sizePx = sizePx,
            density = d,
            dockedRight = dockedRight,
            yFraction = dockedYFraction,
        )
        cancelEdgeSnapAnimator()
        cancelPendingRetuck(view)
        view.dockedRight = dockedRight
        view.dragging = false
        view.tucked = true
        if (params.x != snapX || params.y != snapY) {
            params.x = snapX
            params.y = snapY
            try {
                wm.updateViewLayout(view, params)
            } catch (_: Throwable) {
                // Window may have been detached externally.
            }
            lastOnDragTo?.invoke(snapX, snapY)
        }
    }

    override fun onScreenConfigChanged() {
        scheduleEdgeReanchor()
    }

    override fun show(x: Int, y: Int, onClick: () -> Unit, onDragTo: (x: Int, y: Int) -> Unit) {
        val wm = windowManager ?: return
        lastOnDragTo = onDragTo
        if (capsuleView != null) {
            if (capsuleView?.dragging != true) {
                reanchorToEdgeForCurrentScreen()
            }
            return
        }
        val d = context.resources.displayMetrics.density
        val (screenW, screenH) = resolveScreenBounds()
        val sizePx = (WINDOW_SIZE_DP * d).roundToInt()
        val touchSlop = ViewConfiguration.get(context).scaledTouchSlop.coerceAtLeast((6f * d).roundToInt())
        if (!hasUserPositioned) {
            dockedRight = true
        }
        val (initX, initY) = computeEdgeDockedPosition(
            screenW = screenW,
            screenH = screenH,
            sizePx = sizePx,
            density = d,
            dockedRight = dockedRight,
            yFraction = dockedYFraction,
        )

        // Synchronously resolve the active skin & avatar before Frame 1 so the floating capsule
        // never flashes default CLOUD_MIST before the async appearance Flow emits.
        val initSkinSnapshot: KeyboardSkinSpec
        val initCustomBmpSnapshot: Bitmap?
        val initIdleBmpSnapshot: Bitmap?
        val initRecBmpSnapshot: Bitmap?
        synchronized(appearanceLock) {
            if (!appearanceSynced && initialSkinProvider != null) {
                val resolvedSkin = initialSkinProvider.invoke()
                currentSkin = resolvedSkin
                val idleName = resolvedSkin.floatIcon.idleAvatarResName
                if (idleName != cachedIdleAvatarName) {
                    cachedIdleAvatarName = idleName
                    cachedIdleAvatarBmp = decodeRes(idleName)
                }
                val recName = resolvedSkin.floatIcon.recordingAvatarResName
                if (recName != cachedRecAvatarName) {
                    cachedRecAvatarName = recName
                    cachedRecAvatarBmp = decodeRes(recName)
                }
                appearanceSynced = true
            }
            initSkinSnapshot = currentSkin
            initCustomBmpSnapshot = customIconBitmap
            initIdleBmpSnapshot = cachedIdleAvatarBmp
            initRecBmpSnapshot = cachedRecAvatarBmp
        }

        val view = FloatingIconView(context).apply {
            recording = isRecording
            dragging = false
            dockedRight = this@AndroidFloatOverlayHost.dockedRight
            onConfigChangedCallback = { scheduleEdgeReanchor() }
            elevation = 6f * d
            contentDescription = "TypeNeo 会议实录悬浮图标"
            applyAppearance(
                skin = initSkinSnapshot,
                customBmp = initCustomBmpSnapshot,
                idleBmp = initIdleBmpSnapshot,
                recBmp = initRecBmpSnapshot,
            )
        }

        val params = WindowManager.LayoutParams(
            sizePx,
            sizePx,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
                WindowManager.LayoutParams.FLAG_WATCH_OUTSIDE_TOUCH,
            PixelFormat.TRANSLUCENT,
        ).apply {
            gravity = Gravity.TOP or Gravity.START
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                layoutInDisplayCutoutMode =
                    WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
            }
            this.x = initX
            this.y = initY
        }

        var downRawX = 0f
        var downRawY = 0f
        var startX = initX
        var startY = initY
        var moved = false

        fun addRawVelocitySample(ev: MotionEvent) {
            val vt = velocityTracker ?: return
            val screenEv = MotionEvent.obtain(ev)
            screenEv.setLocation(ev.rawX, ev.rawY)
            vt.addMovement(screenEv)
            screenEv.recycle()
        }

        val snapToNearestEdge: (Float, Float) -> Unit = { velocityX, velocityY ->
            cancelEdgeSnapAnimator()
            val (curW, curH) = resolveScreenBounds()
            val curD = context.resources.displayMetrics.density.coerceAtLeast(1f)
            val snapRight = resolveFloatSnapRight(
                centerX = params.x + sizePx * 0.5f,
                screenW = curW,
                velocityXPxPerSec = velocityX,
                density = curD,
            )
            val (_, curMinY) = computeEdgeDockedPosition(curW, curH, sizePx, curD, snapRight, 0f)
            val (_, curMaxY) = computeEdgeDockedPosition(curW, curH, sizePx, curD, snapRight, 1f)
            val snapX = if (snapRight) {
                (curW - sizePx).coerceAtLeast(0)
            } else {
                0
            }
            val projectedY = params.y + (velocityY * 0.055f).roundToInt()
            val snapY = projectedY.coerceIn(curMinY, curMaxY)
            hasUserPositioned = true
            dockedRight = snapRight
            dockedYFraction = (snapY.toFloat() / curH.coerceAtLeast(1)).coerceIn(0f, 1f)
            cancelPendingRetuck(view)
            view.dockedRight = snapRight
            view.dragging = false

            val fromX = params.x
            val fromY = params.y
            val dx = (snapX - fromX).toFloat()
            val dy = (snapY - fromY).toFloat()
            val distPx = kotlin.math.hypot(dx.toDouble(), dy.toDouble()).toFloat()
            if (distPx < 2f) {
                view.setTucked(true, animate = true)
                onDragTo(snapX, snapY)
            } else {
                val speed = abs(velocityX)
                val durationMs = ((260f - (speed / (curD * 18f)).coerceIn(0f, 80f)) +
                    (distPx / (curD * 22f)).coerceIn(0f, 50f))
                    .roundToLong()
                    .coerceIn(170L, 300L)
                val velocityRatio = if (abs(dx) > 1f) {
                    (velocityX / dx * (durationMs / 1000f)).coerceIn(-1.5f, 3.0f)
                } else {
                    0f
                }
                var wasCancelled = false
                val animator = ValueAnimator.ofFloat(0f, 1f).apply {
                    duration = durationMs
                    interpolator = LinearInterpolator()
                    val maxX = (curW - sizePx).coerceAtLeast(0)
                    addUpdateListener { anim ->
                        if (capsuleView !== view) {
                            anim.cancel()
                            return@addUpdateListener
                        }
                        val t = anim.animatedValue as Float
                        val p = evalDampedSpringProgress(t, velocityRatio)
                        val curX = (fromX + dx * p).roundToInt().coerceIn(0, maxX)
                        val curY = (fromY + dy * p).roundToInt().coerceIn(curMinY, curMaxY)
                        onDragTo(curX, curY)
                    }
                    addListener(object : AnimatorListenerAdapter() {
                        override fun onAnimationCancel(animation: Animator) {
                            wasCancelled = true
                        }

                        override fun onAnimationEnd(animation: Animator) {
                            if (edgeSnapAnimator === animation) {
                                edgeSnapAnimator = null
                            }
                            if (!wasCancelled && capsuleView === view && !view.dragging) {
                                onDragTo(snapX, snapY)
                                view.setTucked(true, animate = true)
                            }
                        }
                    })
                }
                edgeSnapAnimator = animator
                animator.start()
            }
        }
        view.setOnTouchListener { _, event ->
            when (event.actionMasked) {
                MotionEvent.ACTION_OUTSIDE -> {
                    if (!view.dragging && !view.tucked) {
                        cancelPendingRetuck(view)
                        view.setTucked(true, animate = true)
                    }
                    false
                }

                MotionEvent.ACTION_DOWN -> {
                    cancelEdgeSnapAnimator()
                    cancelPendingRetuck(view)
                    recycleVelocityTracker()
                    velocityTracker = VelocityTracker.obtain()
                    addRawVelocitySample(event)
                    downRawX = event.rawX
                    downRawY = event.rawY
                    startX = params.x
                    startY = params.y
                    moved = false
                    view.setPressedVisual(true)
                    true
                }

                MotionEvent.ACTION_MOVE -> {
                    addRawVelocitySample(event)
                    val dx = (event.rawX - downRawX).toInt()
                    val dy = (event.rawY - downRawY).toInt()
                    if (!moved && (abs(dx) > touchSlop || abs(dy) > touchSlop)) {
                        cancelPendingRetuck(view)
                        moved = true
                        view.dragging = true
                    }
                    if (moved) {
                        onDragTo(startX + dx, startY + dy)
                    }
                    true
                }

                MotionEvent.ACTION_UP -> {
                    view.setPressedVisual(false)
                    addRawVelocitySample(event)
                    var vx = 0f
                    var vy = 0f
                    velocityTracker?.let { vt ->
                        vt.computeCurrentVelocity(1000)
                        vx = vt.xVelocity
                        vy = vt.yVelocity
                    }
                    recycleVelocityTracker()
                    if (moved) {
                        snapToNearestEdge(vx, vy)
                    } else {
                        view.dragging = false
                        onTapHaptic?.invoke()
                        when (resolveFloatIconTapAction(view.tucked)) {
                            FloatIconTapAction.EXPAND_FROM_EDGE -> {
                                view.setTucked(false, animate = true)
                                scheduleAutoRetuck(view)
                            }
                            FloatIconTapAction.OPEN_PANEL -> {
                                cancelPendingRetuck(view)
                                view.setTucked(true, animate = true)
                                onClick()
                            }
                        }
                    }
                    true
                }

                MotionEvent.ACTION_CANCEL -> {
                    view.setPressedVisual(false)
                    recycleVelocityTracker()
                    if (moved) {
                        snapToNearestEdge(0f, 0f)
                    } else {
                        view.dragging = false
                        if (!view.tucked) {
                            scheduleAutoRetuck(view)
                        }
                    }
                    true
                }

                else -> false
            }
        }

        try {
            wm.addView(view, params)
            val latestSkin: KeyboardSkinSpec
            val latestCustom: Bitmap?
            val latestIdle: Bitmap?
            val latestRec: Bitmap?
            synchronized(appearanceLock) {
                capsuleView = view
                layoutParams = params
                latestSkin = currentSkin
                latestCustom = customIconBitmap
                latestIdle = cachedIdleAvatarBmp
                latestRec = cachedRecAvatarBmp
            }
            view.applyAppearance(
                skin = latestSkin,
                customBmp = latestCustom,
                idleBmp = latestIdle,
                recBmp = latestRec,
            )
            registerComponentCallbacks()
            onDragTo(initX, initY)
        } catch (_: Throwable) {
            synchronized(appearanceLock) {
                capsuleView = null
                layoutParams = null
            }
        }
    }

    override fun updatePosition(x: Int, y: Int) {
        val wm = windowManager ?: return
        val view = capsuleView ?: return
        val params = layoutParams ?: return
        if (params.x == x && params.y == y) return
        params.x = x
        params.y = y
        try {
            wm.updateViewLayout(view, params)
        } catch (_: Throwable) {
            // Window may have been detached externally.
        }
    }

    override fun hide() {
        cancelEdgeSnapAnimator()
        recycleVelocityTracker()
        unregisterComponentCallbacks()
        val wm = windowManager
        val view: FloatingIconView?
        synchronized(appearanceLock) {
            view = capsuleView
            capsuleView = null
            layoutParams = null
        }
        if (view != null) {
            view.stopAllAnimators()
            pendingImmediateRunnable?.let { view.removeCallbacks(it) }
            pendingReanchorRunnable?.let { view.removeCallbacks(it) }
            cancelPendingRetuck(view)
        }
        pendingImmediateRunnable = null
        pendingReanchorRunnable = null
        pendingRetuckRunnable = null
        lastOnDragTo = null
        if (wm == null || view == null) {
            return
        }
        try {
            wm.removeView(view)
        } catch (_: Throwable) {
            // Ignore if already removed.
        }
    }

    private class FloatingIconView(context: Context) : View(context) {
        var recording: Boolean = false
            set(value) {
                if (field != value) {
                    field = value
                    syncPulseAnimator()
                    invalidate()
                }
            }

        var dragging: Boolean = false
            set(value) {
                if (field != value) {
                    field = value
                    if (value) {
                        tuckAnimator?.cancel()
                        tuckAnimator = null
                        tuckProgress = 0f
                        tuckedBacking = false
                    }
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

        private var tuckedBacking: Boolean = true

        var tucked: Boolean
            get() = tuckedBacking
            set(value) {
                setTucked(value, animate = true)
            }

        fun setTucked(value: Boolean, animate: Boolean = true) {
            val target = if (value && !dragging) 1f else 0f
            val changed = tuckedBacking != value
            tuckedBacking = value
            if (changed || abs(tuckProgress - target) > 0.001f) {
                if (animate) {
                    animateTuckTo(target)
                } else {
                    tuckAnimator?.cancel()
                    tuckAnimator = null
                    tuckProgress = target
                    invalidate()
                }
            }
        }

        var onConfigChangedCallback: (() -> Unit)? = null

        private var tuckProgress: Float = 1f
        private var pressScale: Float = 1f
        private var pulsePhase: Float = 0f
        private var tuckAnimator: ValueAnimator? = null
        private var pressAnimator: ValueAnimator? = null
        private var pulseAnimator: ValueAnimator? = null

        fun setPressedVisual(pressed: Boolean) {
            val target = if (pressed) 0.92f else 1.0f
            pressAnimator?.cancel()
            pressAnimator = ValueAnimator.ofFloat(pressScale, target).apply {
                duration = 95L
                interpolator = LinearInterpolator()
                addUpdateListener { anim ->
                    pressScale = anim.animatedValue as Float
                    invalidate()
                }
            }.also { it.start() }
        }

        private fun animateTuckTo(target: Float) {
            tuckAnimator?.cancel()
            val animatorsEnabled = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                ValueAnimator.areAnimatorsEnabled()
            } else {
                true
            }
            if (!isAttachedToWindow || !animatorsEnabled) {
                tuckProgress = target
                invalidate()
                return
            }
            val start = tuckProgress
            var cancelled = false
            tuckAnimator = ValueAnimator.ofFloat(0f, 1f).apply {
                duration = 200L
                interpolator = LinearInterpolator()
                addUpdateListener { anim ->
                    val t = anim.animatedValue as Float
                    val p = evalDampedSpringProgress(t, 0f).coerceIn(0f, 1.04f)
                    tuckProgress = (start + (target - start) * p).coerceIn(0f, 1f)
                    invalidate()
                }
                addListener(object : AnimatorListenerAdapter() {
                    override fun onAnimationCancel(animation: Animator) {
                        cancelled = true
                    }

                    override fun onAnimationEnd(animation: Animator) {
                        if (tuckAnimator === animation) {
                            tuckAnimator = null
                        }
                        if (!cancelled) {
                            tuckProgress = target
                            invalidate()
                        }
                    }
                })
            }.also { it.start() }
        }

        private fun syncPulseAnimator() {
            val shouldRun = recording && isAttachedToWindow && windowVisibility == View.VISIBLE
            if (shouldRun) {
                if (pulseAnimator?.isRunning != true) {
                    pulseAnimator = ValueAnimator.ofFloat(0f, 1f).apply {
                        duration = 1400L
                        repeatCount = ValueAnimator.INFINITE
                        interpolator = LinearInterpolator()
                        addUpdateListener { anim ->
                            pulsePhase = anim.animatedValue as Float
                            invalidate()
                        }
                    }.also { it.start() }
                }
            } else {
                pulseAnimator?.cancel()
                pulseAnimator = null
                pulsePhase = 0f
            }
        }

        fun stopAllAnimators() {
            tuckAnimator?.cancel()
            tuckAnimator = null
            pressAnimator?.cancel()
            pressAnimator = null
            pulseAnimator?.cancel()
            pulseAnimator = null
            pressScale = 1f
            pulsePhase = 0f
        }

        override fun onAttachedToWindow() {
            super.onAttachedToWindow()
            syncPulseAnimator()
        }

        override fun onWindowVisibilityChanged(visibility: Int) {
            super.onWindowVisibilityChanged(visibility)
            syncPulseAnimator()
        }

        override fun onDetachedFromWindow() {
            stopAllAnimators()
            super.onDetachedFromWindow()
        }

        override fun onConfigurationChanged(newConfig: Configuration?) {
            super.onConfigurationChanged(newConfig)
            onConfigChangedCallback?.invoke()
        }

        private var skin: KeyboardSkinSpec = KeyboardSkinCatalog.CLOUD_MIST
        private var customBitmap: Bitmap? = null
        private var idleAvatarBitmap: Bitmap? = null
        private var recAvatarBitmap: Bitmap? = null

        private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            color = 0xE6FFFFFF.toInt()
        }
        private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
        }
        private val pulsePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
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
        private val bitmapPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
        private val sparklePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
        private val sparkleLinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
        private val shaderMatrix = Matrix()
        private val prismaticSweepMatrix = Matrix()
        private val prismaticSweepShader = SweepGradient(
            0f, 0f,
            KeyboardSkinCatalog.PRISMATIC_SPECTRUM_CLOSED,
            null,
        )
        private val prismaticRingPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            shader = prismaticSweepShader
        }
        private var cachedShaderBmp: Bitmap? = null
        private var cachedShader: BitmapShader? = null
        private var cachedGradSkinId: String? = null
        private var cachedGradActive: Boolean = false
        private var cachedGradRadius: Float = -1f
        private var cachedGradShader: LinearGradient? = null

        fun applyAppearance(
            skin: KeyboardSkinSpec,
            customBmp: Bitmap?,
            idleBmp: Bitmap?,
            recBmp: Bitmap?,
        ) {
            this.skin = skin
            this.customBitmap = customBmp
            this.idleAvatarBitmap = idleBmp
            this.recAvatarBitmap = recBmp
            cachedGradSkinId = null
            invalidate()
        }

        override fun onDraw(canvas: Canvas) {
            super.onDraw(canvas)
            val d = resources.displayMetrics.density
            val w = width.toFloat()
            val h = height.toFloat()
            val expanded = dragging || !tucked
            val maxTuckX = computeFloatingIconTuckOffsetPx(width, dockedRight, dragging = false, tucked = true)
            val tuckX = if (dragging) 0f else maxTuckX * tuckProgress
            val cx = w * 0.5f + tuckX
            val cy = h * 0.5f
            val fp = skin.floatIcon
            val strokeW = if (recording) 1.8f * d else 1.2f * d
            val visualDiameter = VISUAL_DIAMETER_DP * d
            val radius = (minOf(w, h, visualDiameter) * 0.5f) - strokeW * 0.5f

            canvas.save()
            canvas.translate(cx, cy)
            if (pressScale != 1f) {
                canvas.scale(pressScale, pressScale)
            }

            val isObsidianPrismaticRec = recording && fp.style == FloatIconStyle.WAVE_DARK && customBitmap == null
            if (isObsidianPrismaticRec) {
                // Video Control 01: dual rotating concentric prismatic rings + crisp white core + dark stop glyph,
                // strictly bounded within WINDOW_SIZE_DP (48dp -> half 24dp) so WindowManager never clips edges.
                prismaticSweepMatrix.setRotate(pulsePhase * 360f, 0f, 0f)
                prismaticSweepShader.setLocalMatrix(prismaticSweepMatrix)

                fillPaint.shader = null
                fillPaint.color = 0xF5090B10.toInt()
                canvas.drawCircle(0f, 0f, radius, fillPaint)

                // Outer breathing prismatic ring (max radius <= ~20.6dp < 24dp)
                val outerR = radius * (1.00f + 0.13f * pulsePhase)
                prismaticRingPaint.strokeWidth = 1.25f * d
                prismaticRingPaint.alpha = (180 - (pulsePhase * 95f).roundToInt()).coerceIn(65, 190)
                canvas.drawCircle(0f, 0f, outerR, prismaticRingPaint)

                // Inner primary prismatic ring
                val midR = radius * 0.84f
                prismaticRingPaint.strokeWidth = 1.65f * d
                prismaticRingPaint.alpha = 245
                canvas.drawCircle(0f, 0f, midR, prismaticRingPaint)

                // Crisp high-contrast white circular core + dark rounded-square stop glyph (17:1 contrast)
                val coreR = radius * 0.62f
                fillPaint.color = 0xFFF4F6FA.toInt()
                canvas.drawCircle(0f, 0f, coreR, fillPaint)

                val stopHalf = 4.6f * d
                barPaint.color = 0xFF090B10.toInt()
                canvas.drawRoundRect(-stopHalf, -stopHalf, stopHalf, stopHalf, 2.2f * d, 2.2f * d, barPaint)

                canvas.restore()
                return
            }

            // Subtle breathing halo when recording
            if (recording && pulsePhase > 0f) {
                val pulseR = radius + 4.5f * d * pulsePhase
                val pulseAlpha = ((1f - pulsePhase) * 110f).roundToInt().coerceIn(0, 110)
                pulsePaint.color = (fp.strokeRecordingColor and 0x00FFFFFF) or (pulseAlpha shl 24)
                pulsePaint.strokeWidth = 1.6f * d
                canvas.drawCircle(0f, 0f, pulseR, pulsePaint)
            }

            // Origin-centered circular fill (zero per-frame String or LinearGradient allocations)
            if (fp.style == FloatIconStyle.WAVE_AURORA && customBitmap == null) {
                val activeFlag = expanded || recording
                if (cachedGradSkinId != skin.id || cachedGradActive != activeFlag || abs(cachedGradRadius - radius) > 0.5f || cachedGradShader == null) {
                    cachedGradSkinId = skin.id
                    cachedGradActive = activeFlag
                    cachedGradRadius = radius
                    cachedGradShader = LinearGradient(
                        -radius, -radius, radius, radius,
                        if (activeFlag) fp.bgActiveColor else fp.bgColor,
                        fp.bgGradientEnd,
                        Shader.TileMode.CLAMP,
                    )
                }
                fillPaint.shader = cachedGradShader
            } else {
                fillPaint.shader = null
                fillPaint.color = if (expanded || recording) fp.bgActiveColor else fp.bgColor
            }
            canvas.drawCircle(0f, 0f, radius, fillPaint)
            fillPaint.shader = null

            val drawBmp: Bitmap? = when {
                customBitmap != null && !customBitmap!!.isRecycled -> customBitmap
                fp.style == FloatIconStyle.AVATAR_DEEPSEEK || fp.style == FloatIconStyle.AVATAR_GEMINI -> {
                    val chosen = if (recording && recAvatarBitmap != null) recAvatarBitmap else idleAvatarBitmap
                    chosen?.takeIf { !it.isRecycled }
                }
                else -> null
            }

            if (drawBmp != null) {
                if (cachedShaderBmp !== drawBmp || cachedShader == null) {
                    cachedShaderBmp = drawBmp
                    cachedShader = BitmapShader(drawBmp, Shader.TileMode.CLAMP, Shader.TileMode.CLAMP)
                }
                val innerR = (radius - strokeW * 0.5f).coerceAtLeast(1f)
                val side = minOf(drawBmp.width, drawBmp.height).coerceAtLeast(1).toFloat()
                val scale = (innerR * 2f) / side
                shaderMatrix.reset()
                shaderMatrix.setScale(scale, scale)
                shaderMatrix.postTranslate(-drawBmp.width * scale * 0.5f, -drawBmp.height * scale * 0.5f)
                cachedShader?.setLocalMatrix(shaderMatrix)
                bitmapPaint.shader = cachedShader
                canvas.drawCircle(0f, 0f, innerR, bitmapPaint)
                bitmapPaint.shader = null
            } else {
                val barW = 2.4f * d
                val gap = 2.4f * d
                val hSide = 7f * d
                val hCenter = 13f * d
                val r = barW * 0.5f
                barPaint.color = fp.waveOrAccentColor
                val lx = -gap - barW * 1.5f
                canvas.drawRoundRect(lx, -hSide * 0.5f, lx + barW, hSide * 0.5f, r, r, barPaint)
                val mx = -barW * 0.5f
                canvas.drawRoundRect(mx, -hCenter * 0.5f, mx + barW, hCenter * 0.5f, r, r, barPaint)
                val rx = gap + barW * 0.5f
                canvas.drawRoundRect(rx, -hSide * 0.5f, rx + barW, hSide * 0.5f, r, r, barPaint)
            }

            // Rim ring
            strokePaint.strokeWidth = strokeW
            strokePaint.color = if (recording) fp.strokeRecordingColor else fp.strokeColor
            canvas.drawCircle(0f, 0f, radius, strokePaint)

            // Tiny skin sparkle when idle character avatar is visible
            if (!recording && customBitmap == null && fp.sparkleColor != 0 && fp.sparkleKind != 0) {
                val spX = if (dockedRight && !expanded) -radius * 0.62f else radius * 0.62f
                val spY = -radius * 0.58f
                if (fp.sparkleKind == 1) {
                    SkinSparkleDrawer.drawEightRayStarburst(
                        canvas, spX, spY, 3.0f * d, fp.sparkleColor, sparklePaint, sparkleLinePaint,
                    )
                } else {
                    SkinSparkleDrawer.drawFourPointStar(
                        canvas, spX, spY, 3.8f * d, fp.sparkleColor, sparklePaint,
                    )
                }
            }

            if (recording) {
                val dotX = if (expanded) {
                    radius * 0.68f
                } else if (dockedRight) {
                    -radius * 0.58f
                } else {
                    radius * 0.58f
                }
                val dotY = -radius * 0.55f
                fillPaint.color = 0xFFFFFFFF.toInt()
                canvas.drawCircle(dotX, dotY, 4.4f * d, fillPaint)
                canvas.drawCircle(dotX, dotY, 3.0f * d, dotPaint)
            }

            canvas.restore()
        }
    }

    companion object {
        internal const val WINDOW_SIZE_DP = 48
        internal const val VISUAL_DIAMETER_DP = 38f
        internal const val AUTO_RETUCK_DELAY_MS = 2_500L
        internal const val FLING_EDGE_THRESHOLD_DP_PER_SEC = 420f

        internal fun resolveFloatSnapRight(
            centerX: Float,
            screenW: Int,
            velocityXPxPerSec: Float,
            density: Float,
        ): Boolean {
            val safeD = if (density.isFinite() && density > 0f) density else 1f
            val threshold = FLING_EDGE_THRESHOLD_DP_PER_SEC * safeD
            if (velocityXPxPerSec.isFinite() && abs(velocityXPxPerSec) >= threshold) {
                return velocityXPxPerSec > 0f
            }
            return centerX >= screenW * 0.5f
        }

        internal fun evalDampedSpringProgress(
            t: Float,
            initialVelocityRatio: Float = 0f,
        ): Float {
            if (!t.isFinite() || t <= 0f) return 0f
            if (t >= 1f) return 1f
            val k = 6.5f
            val v0 = if (initialVelocityRatio.isFinite()) initialVelocityRatio.coerceIn(-1.5f, 3.0f) else 0f
            val raw = 1f - exp((-k * t).toDouble()).toFloat() * (1f + k * t - v0 * t)
            val endVal = 1f - exp((-k).toDouble()).toFloat() * (1f + k - v0)
            if (abs(endVal) < 1e-4f) return t
            return (raw / endVal).coerceIn(-0.12f, 1.04f)
        }
    }
}
