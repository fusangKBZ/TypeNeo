package com.typeneo.ime.host

import android.inputmethodservice.InputMethodService
import android.view.View
import android.widget.TextView

/**
 * Greenfield IME service entry point for `com.typeneo.ime`.
 * Legacy `com.typefree.ime` thin proxy compatibility is intentionally not included.
 */
class TypeNeoImeService : InputMethodService() {
    override fun onCreateInputView(): View {
        return TextView(this).apply {
            text = "TypeNeo Wave 0"
        }
    }
}
