package com.typeneo.sync

import com.typeneo.ai.CredentialVault
import com.typeneo.contracts.BackupCoordinatorPort
import com.typeneo.contracts.BackupRestoreMode
import com.typeneo.contracts.BackupResult
import com.typeneo.dict.CustomEnWhitelistStore
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File
import java.nio.charset.StandardCharsets
import java.security.SecureRandom
import javax.crypto.Cipher
import javax.crypto.SecretKeyFactory
import javax.crypto.spec.GCMParameterSpec
import javax.crypto.spec.PBEKeySpec
import javax.crypto.spec.SecretKeySpec

data class WebDavCredentials(
    val serverUrl: String,
    val username: String,
    val password: String,
    val syncPassphrase: String,
    val allowInsecureHttp: Boolean = false,
)

data class WebDavSyncStatus(
    val lastSyncTsMs: Long = 0L,
    val lastMessage: String = "尚未同步",
)

/**
 * End-to-end encrypted WebDAV sync manager.
 *
 * Security invariants:
 * - Credentials (`serverUrl`, `username`, `password`, `syncPassphrase`) are stored exclusively
 *   in [CredentialVault] (Android Keystore AES-256-GCM backed in production). Never logged or
 *   written to plaintext SharedPreferences.
 * - ZERO plaintext leaves the device:
 *   1. Rust `user_dict` + `touch_calib` + `phrases` are sealed via `BackupPort.exportTnbak` (Argon2id + AES-256-GCM).
 *   2. Sidecar bundle (`known_voices.json` + `custom_en_whitelist.json` + `per_app_scene_overrides.json`)
 *      is sealed via PBKDF2-HMAC-SHA256 + AES-256-GCM under the same user sync passphrase.
 * - Never runs on IME keystroke hot path; triggered only manually or from Settings.
 */
class WebDavSyncManager(
    private val vault: CredentialVault,
    private val backupPort: BackupCoordinatorPort,
    private val tempDir: File,
    private val knownVoicesFile: File?,
    private val customEnStore: CustomEnWhitelistStore?,
    private val sceneOverridesExporter: () -> String = { "{}" },
    private val sceneOverridesMerger: (String) -> Unit = {},
    private val client: WebDavSyncClient = WebDavSyncClient(),
    private val statusFile: File? = null,
) {
    sealed class SyncOpResult {
        data class Ok(val message: String) : SyncOpResult()
        data class Err(val message: String) : SyncOpResult()
    }

    fun saveCredentials(creds: WebDavCredentials) {
        vault.putSecret(CRED_URL, creds.serverUrl.trim())
        vault.putSecret(CRED_USER, creds.username.trim())
        vault.putSecret(CRED_PASS, creds.password)
        vault.putSecret(CRED_PASSPHRASE, creds.syncPassphrase)
        vault.putSecret(CRED_ALLOW_HTTP, if (creds.allowInsecureHttp) "1" else "0")
    }

    fun loadCredentials(): WebDavCredentials = WebDavCredentials(
        serverUrl = vault.getSecret(CRED_URL).orEmpty(),
        username = vault.getSecret(CRED_USER).orEmpty(),
        password = vault.getSecret(CRED_PASS).orEmpty(),
        syncPassphrase = vault.getSecret(CRED_PASSPHRASE).orEmpty(),
        allowInsecureHttp = vault.getSecret(CRED_ALLOW_HTTP) == "1",
    )

    fun clearCredentials() {
        vault.deleteSecret(CRED_URL)
        vault.deleteSecret(CRED_USER)
        vault.deleteSecret(CRED_PASS)
        vault.deleteSecret(CRED_PASSPHRASE)
        vault.deleteSecret(CRED_ALLOW_HTTP)
    }

    fun loadStatus(): WebDavSyncStatus {
        val f = statusFile ?: return WebDavSyncStatus()
        if (!f.isFile) return WebDavSyncStatus()
        return runCatching {
            val obj = JSONObject(f.readText(StandardCharsets.UTF_8))
            WebDavSyncStatus(
                lastSyncTsMs = obj.optLong("last_sync_ts_ms", 0L),
                lastMessage = obj.optString("last_message", "尚未同步"),
            )
        }.getOrDefault(WebDavSyncStatus())
    }

    private fun saveStatus(message: String, tsMs: Long = System.currentTimeMillis()) {
        val f = statusFile ?: return
        runCatching {
            f.parentFile?.mkdirs()
            val obj = JSONObject()
                .put("last_sync_ts_ms", tsMs)
                .put("last_message", message)
            f.writeText(obj.toString(), StandardCharsets.UTF_8)
        }
    }

    suspend fun testConnection(creds: WebDavCredentials = loadCredentials()): SyncOpResult =
        withContext(Dispatchers.IO) {
            val cfg = WebDavConfig(creds.serverUrl, creds.username, creds.password, creds.allowInsecureHttp)
            when (val res = client.propfind(cfg)) {
                is WebDavSyncClient.DavResult.Ok -> SyncOpResult.Ok("连接成功（HTTP ${res.value}）")
                is WebDavSyncClient.DavResult.Err -> SyncOpResult.Err("连接失败：${res.message}")
            }
        }

    suspend fun uploadNow(creds: WebDavCredentials = loadCredentials()): SyncOpResult =
        withContext(Dispatchers.IO) {
            if (creds.syncPassphrase.length < 4) {
                return@withContext SyncOpResult.Err("请先设置至少 4 位的端到端加密口令")
            }
            val cfg = WebDavConfig(creds.serverUrl, creds.username, creds.password, creds.allowInsecureHttp)
            client.validateUrl(cfg.serverUrl, cfg.allowInsecureHttp)?.let {
                return@withContext SyncOpResult.Err(it)
            }
            when (val mk = client.mkcol(cfg, REMOTE_DIR)) {
                is WebDavSyncClient.DavResult.Err -> {
                    return@withContext SyncOpResult.Err("创建远端目录失败：${mk.message}")
                }
                is WebDavSyncClient.DavResult.Ok -> Unit
            }

            tempDir.mkdirs()
            val tmpTnbak = File(tempDir, "sync_upload_${System.nanoTime()}.tnbak")
            try {
                // 1. Export & upload Argon2id + AES-256-GCM .tnbak
                when (val exp = backupPort.exportTnbak(creds.syncPassphrase, tmpTnbak.absolutePath)) {
                    is BackupResult.Success -> Unit
                    is BackupResult.Failed -> {
                        return@withContext SyncOpResult.Err("导出加密备份失败：${exp.reason}")
                    }
                }
                val tnbakBytes = tmpTnbak.readBytes()
                when (val putMain = client.putBytes(cfg, "$REMOTE_DIR/$REMOTE_TNBAK_FILE", tnbakBytes)) {
                    is WebDavSyncClient.DavResult.Err -> {
                        return@withContext SyncOpResult.Err("上传主备份失败：${putMain.message}")
                    }
                    is WebDavSyncClient.DavResult.Ok -> Unit
                }

                // 2. Build & encrypt sidecar bundle (zero plaintext leaves device!)
                val sidecarJson = buildSidecarJson()
                val sealedSidecar = sealSidecar(sidecarJson.toByteArray(StandardCharsets.UTF_8), creds.syncPassphrase)
                when (val putSidecar = client.putBytes(cfg, "$REMOTE_DIR/$REMOTE_SIDECAR_FILE", sealedSidecar)) {
                    is WebDavSyncClient.DavResult.Err -> {
                        return@withContext SyncOpResult.Err("上传附加配置失败：${putSidecar.message}")
                    }
                    is WebDavSyncClient.DavResult.Ok -> Unit
                }

                val msg = "已加密上传（主备份 ${tnbakBytes.size / 1024} KB）"
                saveStatus(msg)
                SyncOpResult.Ok(msg)
            } finally {
                tmpTnbak.delete()
            }
        }

    suspend fun downloadAndMergeNow(creds: WebDavCredentials = loadCredentials()): SyncOpResult =
        withContext(Dispatchers.IO) {
            if (creds.syncPassphrase.length < 4) {
                return@withContext SyncOpResult.Err("请先输入端到端加密口令")
            }
            val cfg = WebDavConfig(creds.serverUrl, creds.username, creds.password, creds.allowInsecureHttp)
            client.validateUrl(cfg.serverUrl, cfg.allowInsecureHttp)?.let {
                return@withContext SyncOpResult.Err(it)
            }

            // 1. Download & merge .tnbak
            val mainBytes = when (val getMain = client.getBytes(cfg, "$REMOTE_DIR/$REMOTE_TNBAK_FILE")) {
                is WebDavSyncClient.DavResult.Ok -> getMain.value
                is WebDavSyncClient.DavResult.Err -> {
                    return@withContext SyncOpResult.Err("拉取主备份失败：${getMain.message}")
                }
            } ?: return@withContext SyncOpResult.Err("远端尚未找到 TypeNeo 加密备份")

            tempDir.mkdirs()
            val tmpTnbak = File(tempDir, "sync_download_${System.nanoTime()}.tnbak")
            try {
                tmpTnbak.writeBytes(mainBytes)
                when (
                    val imp = backupPort.restoreTnbak(
                        srcPath = tmpTnbak.absolutePath,
                        passphrase = creds.syncPassphrase,
                        mode = BackupRestoreMode.MERGE,
                        importTouchCalib = true,
                    )
                ) {
                    is BackupResult.Success -> Unit
                    is BackupResult.Failed -> {
                        return@withContext SyncOpResult.Err("解密/合并主备份失败：${imp.reason}")
                    }
                }
            } finally {
                tmpTnbak.delete()
            }

            // 2. Download & decrypt sidecar bundle if present
            var sidecarNote = ""
            when (val getSidecar = client.getBytes(cfg, "$REMOTE_DIR/$REMOTE_SIDECAR_FILE")) {
                is WebDavSyncClient.DavResult.Ok -> {
                    val sealed = getSidecar.value
                    if (sealed != null && sealed.isNotEmpty()) {
                        val plain = runCatching {
                            openSidecar(sealed, creds.syncPassphrase)
                        }.getOrElse {
                            return@withContext SyncOpResult.Err("主备份已合并，但附加配置解密失败（口令不匹配或文件损坏）")
                        }
                        mergeSidecarJson(String(plain, StandardCharsets.UTF_8))
                        sidecarNote = "，含附加配置"
                    }
                }
                is WebDavSyncClient.DavResult.Err -> {
                    sidecarNote = "（附加配置拉取跳过：${getSidecar.message}）"
                }
            }

            val msg = "已拉取并合并$sidecarNote"
            saveStatus(msg)
            SyncOpResult.Ok(msg)
        }

    internal fun buildSidecarJson(): String {
        val knownVoices = knownVoicesFile?.takeIf { it.isFile }?.let {
            runCatching { it.readText(StandardCharsets.UTF_8) }.getOrNull()
        } ?: ""
        val customEn = customEnStore?.exportJson() ?: ""
        val sceneOverrides = runCatching { sceneOverridesExporter() }.getOrDefault("{}")
        return JSONObject()
            .put("schema_version", 1)
            .put("known_voices_json", knownVoices)
            .put("custom_en_whitelist_json", customEn)
            .put("per_app_scene_overrides_json", sceneOverrides)
            .toString()
    }

    internal fun mergeSidecarJson(json: String) {
        val obj = runCatching { JSONObject(json) }.getOrNull() ?: return
        val knownVoices = obj.optString("known_voices_json", "")
        val kvFile = knownVoicesFile
        if (knownVoices.isNotBlank() && kvFile != null) {
            runCatching {
                kvFile.parentFile?.mkdirs()
                val existingLines = if (kvFile.isFile) {
                    kvFile.readLines(StandardCharsets.UTF_8)
                } else {
                    emptyList()
                }
                val merged = LinkedHashMap<String, String>()
                for (line in existingLines) {
                    val trimmed = line.trim()
                    if (trimmed.isEmpty()) continue
                    val id = trimmed.substringBefore('\t')
                    merged.putIfAbsent(id, trimmed)
                }
                for (line in knownVoices.lineSequence()) {
                    val trimmed = line.trim()
                    if (trimmed.isEmpty()) continue
                    val id = trimmed.substringBefore('\t')
                    merged.putIfAbsent(id, trimmed)
                }
                if (merged.isNotEmpty()) {
                    kvFile.writeText(merged.values.joinToString("\n") + "\n", StandardCharsets.UTF_8)
                }
            }
        }
        val customEn = obj.optString("custom_en_whitelist_json", "")
        if (customEn.isNotBlank()) {
            customEnStore?.mergeFromJson(customEn)
        }
        val sceneOverrides = obj.optString("per_app_scene_overrides_json", "")
        if (sceneOverrides.isNotBlank()) {
            runCatching { sceneOverridesMerger(sceneOverrides) }
        }
    }

    companion object {
        const val REMOTE_DIR = "TypeNeoSync"
        const val REMOTE_TNBAK_FILE = "typeneo_personal.tnbak"
        const val REMOTE_SIDECAR_FILE = "typeneo_sidecar.tnsync"

        private const val CRED_URL = "webdav_server_url_v1"
        private const val CRED_USER = "webdav_username_v1"
        private const val CRED_PASS = "webdav_password_v1"
        private const val CRED_PASSPHRASE = "webdav_sync_passphrase_v1"
        private const val CRED_ALLOW_HTTP = "webdav_allow_http_v1"

        private val SIDECAR_MAGIC = byteArrayOf('T'.code.toByte(), 'N'.code.toByte(), 'S'.code.toByte(), 'Y'.code.toByte(), '1'.code.toByte())
        private const val SALT_BYTES = 16
        private const val IV_BYTES = 12
        private const val GCM_TAG_BITS = 128
        private const val PBKDF2_ITERS = 120_000

        /**
         * Envelope format: `MAGIC(5) || SALT(16) || IV(12) || AES-256-GCM(ciphertext+tag)`.
         */
        fun sealSidecar(plaintext: ByteArray, passphrase: String, random: SecureRandom = SecureRandom()): ByteArray {
            val salt = ByteArray(SALT_BYTES).also { random.nextBytes(it) }
            val iv = ByteArray(IV_BYTES).also { random.nextBytes(it) }
            val key = deriveKey(passphrase, salt)
            val cipher = Cipher.getInstance("AES/GCM/NoPadding")
            cipher.init(Cipher.ENCRYPT_MODE, key, GCMParameterSpec(GCM_TAG_BITS, iv))
            cipher.updateAAD(SIDECAR_MAGIC)
            val ct = cipher.doFinal(plaintext)
            return ByteArray(SIDECAR_MAGIC.size + salt.size + iv.size + ct.size).also { out ->
                var pos = 0
                System.arraycopy(SIDECAR_MAGIC, 0, out, pos, SIDECAR_MAGIC.size); pos += SIDECAR_MAGIC.size
                System.arraycopy(salt, 0, out, pos, salt.size); pos += salt.size
                System.arraycopy(iv, 0, out, pos, iv.size); pos += iv.size
                System.arraycopy(ct, 0, out, pos, ct.size)
            }
        }

        fun openSidecar(blob: ByteArray, passphrase: String): ByteArray {
            val headerSize = SIDECAR_MAGIC.size + SALT_BYTES + IV_BYTES
            require(blob.size > headerSize) { "Encrypted sidecar too short" }
            for (i in SIDECAR_MAGIC.indices) {
                require(blob[i] == SIDECAR_MAGIC[i]) { "Invalid sidecar header magic" }
            }
            val saltStart = SIDECAR_MAGIC.size
            val ivStart = saltStart + SALT_BYTES
            val salt = blob.copyOfRange(saltStart, ivStart)
            val iv = blob.copyOfRange(ivStart, headerSize)
            val ct = blob.copyOfRange(headerSize, blob.size)
            val key = deriveKey(passphrase, salt)
            val cipher = Cipher.getInstance("AES/GCM/NoPadding")
            cipher.init(Cipher.DECRYPT_MODE, key, GCMParameterSpec(GCM_TAG_BITS, iv))
            cipher.updateAAD(SIDECAR_MAGIC)
            return cipher.doFinal(ct)
        }

        private fun deriveKey(passphrase: String, salt: ByteArray): SecretKeySpec {
            val chars = passphrase.toCharArray()
            val spec = PBEKeySpec(chars, salt, PBKDF2_ITERS, 256)
            return try {
                val skf = SecretKeyFactory.getInstance("PBKDF2WithHmacSHA256")
                val keyBytes = skf.generateSecret(spec).encoded
                try {
                    SecretKeySpec(keyBytes, "AES")
                } finally {
                    keyBytes.fill(0)
                }
            } finally {
                spec.clearPassword()
                chars.fill('\u0000')
            }
        }
    }
}
