package com.typeneo.ime.host

import android.Manifest
import android.app.Activity
import android.content.ActivityNotFoundException
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Bundle
import android.provider.Settings
import android.widget.Toast
import com.typeneo.contracts.PermissionProxyPort
import com.typeneo.contracts.RuntimePermissionKind
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicInteger

/**
 * Transparent permission proxy Activity implementing C-2 [PermissionProxyPort].
 *
 * Special permission contract:
 * - `SYSTEM_ALERT_WINDOW` MUST route through `Settings.ACTION_MANAGE_OVERLAY_PERMISSION`
 *   (NEVER `requestPermissions()`), and safely degrade on Android 14+ BAL restrictions.
 * - `RECORD_AUDIO` and `READ_CONTACTS` use standard runtime permission requests with
 *   callback registry keyed by requestId.
 */
class PermissionProxyActivity : Activity() {

    private var activeRequestId: Int = -1
    private var activePermission: RuntimePermissionKind? = null
    private var awaitingOverlayResult: Boolean = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val requestId = intent.getIntExtra(EXTRA_REQUEST_ID, -1)
        val kindName = intent.getStringExtra(EXTRA_PERMISSION_KIND)
        val rationale = intent.getStringExtra(EXTRA_RATIONALE).orEmpty()

        val kind = kindName?.let {
            runCatching { RuntimePermissionKind.valueOf(it) }.getOrNull()
        }

        if (requestId < 0 || kind == null) {
            finish()
            return
        }

        activeRequestId = requestId
        activePermission = kind

        if (isPermissionGranted(this, kind)) {
            deliverResult(requestId, true)
            finish()
            return
        }

        when (kind) {
            RuntimePermissionKind.SYSTEM_ALERT_WINDOW -> {
                launchOverlayPermissionSettings(requestId, rationale)
            }

            RuntimePermissionKind.RECORD_AUDIO -> {
                requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), REQ_CODE_RUNTIME)
            }

            RuntimePermissionKind.READ_CONTACTS -> {
                requestPermissions(arrayOf(Manifest.permission.READ_CONTACTS), REQ_CODE_RUNTIME)
            }
        }
    }

    private fun launchOverlayPermissionSettings(requestId: Int, rationale: String) {
        awaitingOverlayResult = true
        val overlayIntent = Intent(
            Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
            Uri.parse("package:$packageName"),
        )
        try {
            @Suppress("DEPRECATION")
            startActivityForResult(overlayIntent, REQ_CODE_OVERLAY)
        } catch (_: ActivityNotFoundException) {
            awaitingOverlayResult = false
            if (rationale.isNotBlank()) {
                Toast.makeText(this, rationale, Toast.LENGTH_LONG).show()
            }
            deliverResult(requestId, false)
            finish()
        } catch (_: SecurityException) {
            // Android 14+ BAL restriction or OEM block fallback
            awaitingOverlayResult = false
            if (rationale.isNotBlank()) {
                Toast.makeText(this, rationale, Toast.LENGTH_LONG).show()
            }
            deliverResult(requestId, false)
            finish()
        }
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray,
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQ_CODE_RUNTIME) {
            val granted = grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED
            deliverResult(activeRequestId, granted)
            finish()
        }
    }

    @Suppress("DEPRECATION")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == REQ_CODE_OVERLAY && awaitingOverlayResult) {
            awaitingOverlayResult = false
            val granted = Settings.canDrawOverlays(this)
            deliverResult(activeRequestId, granted)
            finish()
        }
    }

    override fun onDestroy() {
        // Ensure callback never leaks if Activity is killed unexpectedly.
        if (activeRequestId >= 0) {
            val remaining = callbackRegistry.remove(activeRequestId)
            remaining?.invoke(false)
            activeRequestId = -1
        }
        super.onDestroy()
    }

    class AndroidPermissionProxy(private val context: Context) : PermissionProxyPort {
        override fun isGranted(permission: RuntimePermissionKind): Boolean =
            isPermissionGranted(context, permission)

        override fun requestPermission(
            permission: RuntimePermissionKind,
            rationale: String,
            onResult: (granted: Boolean) -> Unit,
        ) {
            if (isPermissionGranted(context, permission)) {
                onResult(true)
                return
            }

            val reqId = registerCallback(onResult)
            val intent = Intent(context, PermissionProxyActivity::class.java).apply {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                putExtra(EXTRA_REQUEST_ID, reqId)
                putExtra(EXTRA_PERMISSION_KIND, permission.name)
                putExtra(EXTRA_RATIONALE, rationale)
            }

            try {
                context.startActivity(intent)
            } catch (_: Throwable) {
                // Safe fallback for Android 14+ background activity launch (BAL) restrictions
                if (rationale.isNotBlank()) {
                    Toast.makeText(context, rationale, Toast.LENGTH_LONG).show()
                }
                deliverResult(reqId, false)
            }
        }
    }

    companion object {
        const val EXTRA_REQUEST_ID: String = "extra_request_id"
        const val EXTRA_PERMISSION_KIND: String = "extra_permission_kind"
        const val EXTRA_RATIONALE: String = "extra_rationale"

        private const val REQ_CODE_RUNTIME: Int = 1001
        private const val REQ_CODE_OVERLAY: Int = 1002

        private val requestIdSeq = AtomicInteger(1)
        private val callbackRegistry = ConcurrentHashMap<Int, (Boolean) -> Unit>()

        fun registerCallback(onResult: (Boolean) -> Unit): Int {
            val id = requestIdSeq.getAndIncrement()
            callbackRegistry[id] = onResult
            return id
        }

        fun deliverResult(requestId: Int, granted: Boolean) {
            val cb = callbackRegistry.remove(requestId)
            cb?.invoke(granted)
        }

        fun isPermissionGranted(context: Context, permission: RuntimePermissionKind): Boolean =
            when (permission) {
                RuntimePermissionKind.SYSTEM_ALERT_WINDOW -> Settings.canDrawOverlays(context)
                RuntimePermissionKind.RECORD_AUDIO ->
                    context.checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
                RuntimePermissionKind.READ_CONTACTS ->
                    context.checkSelfPermission(Manifest.permission.READ_CONTACTS) == PackageManager.PERMISSION_GRANTED
            }
    }
}
