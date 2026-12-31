package com.typeneo.ime.capsule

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
import android.os.Build
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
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
class AndroidFloatOverlayHost(private val context: Context) : FloatOverlayHostPort {
    private val windowManager: WindowManager? =
        context.getSystemService(Context.WINDOW_SERVICE) as? WindowManager

    private var capsuleView: FloatingIconView? = null
    private var layoutParams: WindowManager.LayoutParams? = null
    private var isRecording: Boolean = false
    private var hasUserPositioned: Boolean = false
    private var dockedRight: Boolean = true
    private var dockedYFraction: Float = 0.38f
    private var lastOnDragTo: ((Int, Int) -> Unit)? = null
    private var componentCallbacks: ComponentCallbacks? = null
    private var pendingImmediateRunnable: Runnable? = null
    private var pendingReanchorRunnable: Runnable? = null
    private var pendingRetuckRunnable: Runnable? = null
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
        currentSkin = skin
        this.customIconBitmap = customIconBitmap
        val idleName = skin.floatIcon.idleAvatarResName
        if (idleName != cachedIdleAvatarName) {
            cachedIdleAvatarName = idleName
            cachedIdleAvatarBmp = decodeRes(idleName)
        }
        val recName = skin.floatIcon.recordingAvatarResName
        if (recName != cachedRecAvatarName) {
            cachedRecAvatarName = recName
            cachedRecAvatarBmp = decodeRes(recName)
        }
        capsuleView?.let { v ->
            v.post {
                v.applyAppearance(
                    skin = currentSkin,
                    customBmp = this.customIconBitmap,
                    idleBmp = cachedIdleAvatarBmp,
                    recBmp = cachedRecAvatarBmp,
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

    private fun cancelPendingRetuck(view: View?) {
        val r = pendingRetuckRunnable ?: return
        pendingRetuckRunnable = null
        view?.removeCallbacks(r)
    }

    private fun scheduleAutoRetuck(view: FloatingIconView) {
        cancelPendingRetuck(view)
        val r = Runnable {
            pendingRetuckRunnable = null
            if (capsuleView === view && !view.dragging) {
                view.tucked = true
            }
        }
        pendingRetuckRunnable = r
        view.postDelayed(r, AUTO_RETUCK_DELAY_MS)
    }

    private fun reanchorToEdgeForCurrentScreen() {
        val view = capsuleView ?: return
        val params = layoutParams ?: return
        if (view.dragging) return
        val wm = windowManager ?: return
        val (curW, curH) = resolveScreenBounds()
        val d = context.resources.displayMetrics.density
        val sizePx = params.width.takeIf { it > 0 } ?: (36 * d).toInt()
        val (snapX, snapY) = computeEdgeDockedPosition(
            screenW = curW,
            screenH = curH,
            sizePx = sizePx,
            density = d,
            dockedRight = dockedRight,
            yFraction = dockedYFraction,
        )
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
        val sizePx = (36 * d).toInt()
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

        val view = FloatingIconView(context).apply {
            recording = isRecording
            dragging = false
            dockedRight = this@AndroidFloatOverlayHost.dockedRight
            onConfigChangedCallback = { scheduleEdgeReanchor() }
            elevation = 6f * d
            contentDescription = "TypeNeo 会议实录悬浮图标"
            applyAppearance(
                skin = currentSkin,
                customBmp = customIconBitmap,
                idleBmp = cachedIdleAvatarBmp,
                recBmp = cachedRecAvatarBmp,
            )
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
        val snapToNearestEdge = {
            val (curW, curH) = resolveScreenBounds()
            val curD = context.resources.displayMetrics.density
            val snapRight = (params.x + sizePx / 2) >= (curW / 2)
            val (_, curMinY) = computeEdgeDockedPosition(curW, curH, sizePx, curD, snapRight, 0f)
            val (_, curMaxY) = computeEdgeDockedPosition(curW, curH, sizePx, curD, snapRight, 1f)
            val snapX = if (snapRight) {
                (curW - sizePx).coerceAtLeast(0)
            } else {
                0
            }
            val snapY = params.y.coerceIn(curMinY, curMaxY)
            hasUserPositioned = true
            dockedRight = snapRight
            dockedYFraction = (snapY.toFloat() / curH.coerceAtLeast(1)).coerceIn(0f, 1f)
            cancelPendingRetuck(view)
            view.dockedRight = snapRight
            view.dragging = false
            view.tucked = true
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
                    if (moved) {
                        snapToNearestEdge()
                    } else {
                        view.dragging = false
                        when (resolveFloatIconTapAction(view.tucked)) {
                            FloatIconTapAction.EXPAND_FROM_EDGE -> {
                                view.tucked = false
                                scheduleAutoRetuck(view)
                            }
                            FloatIconTapAction.OPEN_PANEL -> {
                                cancelPendingRetuck(view)
                                view.tucked = true
                                onClick()
                            }
                        }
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
            registerComponentCallbacks()
            onDragTo(initX, initY)
        } catch (_: Throwable) {
            capsuleView = null
            layoutParams = null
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
        unregisterComponentCallbacks()
        val wm = windowManager
        val view = capsuleView
        if (view != null) {
            pendingImmediateRunnable?.let { view.removeCallbacks(it) }
            pendingReanchorRunnable?.let { view.removeCallbacks(it) }
            cancelPendingRetuck(view)
        }
        pendingImmediateRunnable = null
        pendingReanchorRunnable = null
        pendingRetuckRunnable = null
        lastOnDragTo = null
        if (wm == null || view == null) {
            capsuleView = null
            layoutParams = null
            return
        }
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

        var tucked: Boolean = true
            set(value) {
                if (field != value) {
                    field = value
                    invalidate()
                }
            }

        var onConfigChangedCallback: (() -> Unit)? = null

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
        private var cachedShaderBmp: Bitmap? = null
        private var cachedShader: BitmapShader? = null
        private var cachedGradKey: String? = null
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
            cachedGradKey = null
            invalidate()
        }

        override fun onDraw(canvas: Canvas) {
            super.onDraw(canvas)
            val d = resources.displayMetrics.density
            val w = width.toFloat()
            val h = height.toFloat()
            val expanded = dragging || !tucked
            val tuckX = computeFloatingIconTuckOffsetPx(width, dockedRight, dragging, tucked)
            val cx = w * 0.5f + tuckX
            val cy = h * 0.5f
            val fp = skin.floatIcon
            val strokeW = if (recording) 1.8f * d else 1.3f * d
            val radius = (minOf(w, h) * 0.5f) - strokeW * 0.5f - 1f * d

            // Circular fill (gradient for Aurora, solid for others)
            if (fp.style == FloatIconStyle.WAVE_AURORA && customBitmap == null) {
                val gKey = "${skin.id}:${recording || expanded}:$cx:$cy:$radius"
                if (gKey != cachedGradKey || cachedGradShader == null) {
                    cachedGradKey = gKey
                    cachedGradShader = LinearGradient(
                        cx - radius, cy - radius, cx + radius, cy + radius,
                        if (expanded || recording) fp.bgActiveColor else fp.bgColor,
                        fp.bgGradientEnd,
                        Shader.TileMode.CLAMP,
                    )
                }
                fillPaint.shader = cachedGradShader
            } else {
                fillPaint.shader = null
                fillPaint.color = if (expanded || recording) fp.bgActiveColor else fp.bgColor
            }
            canvas.drawCircle(cx, cy, radius, fillPaint)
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
                shaderMatrix.postTranslate(cx - drawBmp.width * scale * 0.5f, cy - drawBmp.height * scale * 0.5f)
                cachedShader?.setLocalMatrix(shaderMatrix)
                bitmapPaint.shader = cachedShader
                canvas.drawCircle(cx, cy, innerR, bitmapPaint)
                bitmapPaint.shader = null
            } else {
                val barW = 2.4f * d
                val gap = 2.4f * d
                val hSide = 7f * d
                val hCenter = 13f * d
                val r = barW * 0.5f
                barPaint.color = fp.waveOrAccentColor
                val lx = cx - gap - barW * 1.5f
                canvas.drawRoundRect(lx, cy - hSide * 0.5f, lx + barW, cy + hSide * 0.5f, r, r, barPaint)
                val mx = cx - barW * 0.5f
                canvas.drawRoundRect(mx, cy - hCenter * 0.5f, mx + barW, cy + hCenter * 0.5f, r, r, barPaint)
                val rx = cx + gap + barW * 0.5f
                canvas.drawRoundRect(rx, cy - hSide * 0.5f, rx + barW, cy + hSide * 0.5f, r, r, barPaint)
            }

            // Rim ring
            strokePaint.strokeWidth = strokeW
            strokePaint.color = if (recording) fp.strokeRecordingColor else fp.strokeColor
            canvas.drawCircle(cx, cy, radius, strokePaint)

            // Tiny skin sparkle when idle character avatar is visible
            if (!recording && customBitmap == null && fp.sparkleColor != 0 && fp.sparkleKind != 0) {
                val spX = if (dockedRight && !expanded) cx - radius * 0.62f else cx + radius * 0.62f
                val spY = cy - radius * 0.58f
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

    companion object {
        internal const val AUTO_RETUCK_DELAY_MS = 4_000L
    }
}
