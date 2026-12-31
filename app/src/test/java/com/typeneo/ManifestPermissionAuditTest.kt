package com.typeneo

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import javax.xml.parsers.DocumentBuilderFactory

class ManifestPermissionAuditTest {

    @Test
    fun manifestHasNoForbiddenPermissionsAndDeclaresRequiredComponents() {
        val candidates = listOf(
            File("src/main/AndroidManifest.xml"),
            File("app/src/main/AndroidManifest.xml"),
        )
        val manifestFile = candidates.firstOrNull { it.exists() }
            ?: error("Could not locate AndroidManifest.xml from ${File(".").absolutePath}")

        val raw = manifestFile.readText(Charsets.UTF_8)
        assertFalse("Manifest must NOT reference AccessibilityService", raw.contains("ACCESSIBILITY", ignoreCase = true))
        assertFalse("Manifest must NOT request QUERY_ALL_PACKAGES", raw.contains("QUERY_ALL_PACKAGES", ignoreCase = true))
        assertFalse("Manifest must NOT reference legacy com.typefree.ime", raw.contains("com.typefree.ime"))

        val doc = DocumentBuilderFactory.newInstance().newDocumentBuilder().parse(manifestFile)
        val permissions = mutableSetOf<String>()
        val permNodes = doc.getElementsByTagName("uses-permission")
        for (i in 0 until permNodes.length) {
            val name = permNodes.item(i).attributes.getNamedItem("android:name")?.nodeValue
            if (name != null) permissions.add(name)
        }
        assertEqualsSet(
            setOf(
                "android.permission.INTERNET",
                "android.permission.VIBRATE",
                "android.permission.RECORD_AUDIO",
                "android.permission.READ_CONTACTS",
                "android.permission.SYSTEM_ALERT_WINDOW",
                "android.permission.FOREGROUND_SERVICE",
                "android.permission.FOREGROUND_SERVICE_MICROPHONE",
                "android.permission.POST_NOTIFICATIONS",
                "android.permission.RECEIVE_SMS",
                "android.permission.READ_SMS",
                "android.permission.REQUEST_INSTALL_PACKAGES",
            ),
            permissions,
        )

        val services = doc.getElementsByTagName("service")
        var hasImeService = false
        var hasAiWorker = false
        var hasMeetingService = false
        var hasOtpListener = false
        for (i in 0 until services.length) {
            val attrs = services.item(i).attributes
            val name = attrs.getNamedItem("android:name")?.nodeValue
            val proc = attrs.getNamedItem("android:process")?.nodeValue
            val fgType = attrs.getNamedItem("android:foregroundServiceType")?.nodeValue
            val perm = attrs.getNamedItem("android:permission")?.nodeValue
            if (name == "com.typeneo.ime.host.TypeNeoImeService") hasImeService = true
            if (name == "com.typeneo.worker.AiWorkerService" && proc == ":ai_worker") hasAiWorker = true
            if (name == "com.typeneo.ime.meeting.MeetingForegroundService" && fgType == "microphone") hasMeetingService = true
            if (name == "com.typeneo.ime.clipboard.TypeNeoOtpNotificationListener" &&
                perm == "android.permission.BIND_NOTIFICATION_LISTENER_SERVICE"
            ) {
                hasOtpListener = true
            }
        }
        assertTrue("Expected com.typeneo.ime.host.TypeNeoImeService", hasImeService)
        assertTrue("Expected com.typeneo.worker.AiWorkerService in :ai_worker", hasAiWorker)
        assertTrue("Expected com.typeneo.ime.meeting.MeetingForegroundService with microphone foregroundServiceType", hasMeetingService)
        assertTrue("Expected com.typeneo.ime.clipboard.TypeNeoOtpNotificationListener with BIND_NOTIFICATION_LISTENER_SERVICE", hasOtpListener)

        val receivers = doc.getElementsByTagName("receiver")
        var hasSmsOtpReceiver = false
        for (i in 0 until receivers.length) {
            val attrs = receivers.item(i).attributes
            val name = attrs.getNamedItem("android:name")?.nodeValue
            val perm = attrs.getNamedItem("android:permission")?.nodeValue
            if (name == "com.typeneo.ime.clipboard.TypeNeoSmsOtpReceiver" &&
                perm == "android.permission.BROADCAST_SMS"
            ) {
                hasSmsOtpReceiver = true
            }
        }
        assertTrue("Expected com.typeneo.ime.clipboard.TypeNeoSmsOtpReceiver with BROADCAST_SMS", hasSmsOtpReceiver)
    }

    private fun assertEqualsSet(expected: Set<String>, actual: Set<String>) {
        assertTrue("Expected permissions=$expected, actual=$actual", expected == actual)
    }
}
