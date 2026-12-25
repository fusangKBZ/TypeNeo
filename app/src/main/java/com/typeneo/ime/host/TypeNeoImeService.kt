package com.typeneo.ime.host

import android.inputmethodservice.InputMethodService
import android.view.KeyEvent
import android.view.View
import android.view.inputmethod.EditorInfo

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

    override fun onDestroy() {
        delegate.onDestroy()
        super.onDestroy()
    }
}
