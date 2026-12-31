package com.typeneo.ime.host

import android.content.ComponentCallbacks2
import android.content.res.Configuration
import android.inputmethodservice.InputMethodService
import android.view.KeyEvent
import android.view.View
import android.view.inputmethod.EditorInfo
import com.typeneo.di.TypeNeoAppGraph

/**
 * Greenfield IME service entry point for `com.typeneo.ime`.
 * Legacy `com.typefree.ime` thin proxy compatibility is intentionally not included.
 */
class TypeNeoImeService : InputMethodService() {

    private lateinit var delegate: TypeNeoImeServiceDelegate

    override fun onCreate() {
        super.onCreate()
        delegate = TypeNeoImeServiceDelegate(this)
        delegate.onCreate()
    }

    override fun onEvaluateFullscreenMode(): Boolean = false

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        delegate.onConfigurationChanged(newConfig)
    }

    override fun onCreateInputView(): View {
        return delegate.onCreateInputView()
    }

    override fun onStartInputView(info: EditorInfo?, restarting: Boolean) {
        super.onStartInputView(info, restarting)
        delegate.onStartInputView(info, restarting)
    }

    override fun onUpdateSelection(
        oldSelStart: Int,
        oldSelEnd: Int,
        newSelStart: Int,
        newSelEnd: Int,
        candidatesStart: Int,
        candidatesEnd: Int,
    ) {
        super.onUpdateSelection(oldSelStart, oldSelEnd, newSelStart, newSelEnd, candidatesStart, candidatesEnd)
        delegate.onUpdateSelection(oldSelStart, oldSelEnd, newSelStart, newSelEnd, candidatesStart, candidatesEnd)
    }

    override fun onFinishInputView(finishingInput: Boolean) {
        delegate.onFinishInputView(finishingInput)
        super.onFinishInputView(finishingInput)
    }

    override fun onComputeInsets(outInsets: Insets) {
        super.onComputeInsets(outInsets)
        delegate.onComputeInsets(outInsets)
    }

    override fun onKeyDown(keyCode: Int, event: KeyEvent?): Boolean {
        if (delegate.onKeyDown(keyCode, event)) return true
        return super.onKeyDown(keyCode, event)
    }

    @Suppress("DEPRECATION")
    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        val pressureLevel = when {
            level >= ComponentCallbacks2.TRIM_MEMORY_BACKGROUND ||
                level == ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL -> 2
            level == ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN ||
                level == ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW -> 1
            else -> 0
        }
        if (pressureLevel > 0) {
            TypeNeoAppGraph.get(this).onMemoryPressure(pressureLevel)
        }
        if (::delegate.isInitialized) {
            delegate.onTrimMemory(level)
        }
    }

    override fun onLowMemory() {
        super.onLowMemory()
        TypeNeoAppGraph.get(this).onMemoryPressure(2)
        if (::delegate.isInitialized) {
            delegate.onLowMemory()
        }
    }

    override fun onDestroy() {
        delegate.onDestroy()
        super.onDestroy()
    }
}
