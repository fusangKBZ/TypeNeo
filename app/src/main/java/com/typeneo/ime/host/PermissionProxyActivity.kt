package com.typeneo.ime.host

import android.app.Activity
import android.os.Bundle

/**
 * Transparent permission proxy Activity stub (implemented fully in Wave 1 A3-01).
 */
class PermissionProxyActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        finish()
    }
}
