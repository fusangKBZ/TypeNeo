package com.typeneo.ime.scene

import android.text.InputType
import com.typeneo.settings.ExtraImePrefsStore
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class AppSceneProfileResolverTest {
    @Test
    fun resolvesBuiltInPackageCategories() {
        val chat = AppSceneProfileResolver.resolveByParams("com.tencent.mm", 0, autoEnabled = true, emptyMap())
        assertEquals(AppSceneKind.CHAT, chat.kind)
        assertFalse(chat.preferHalfWidthPunct)
        assertTrue(chat.stripTrailingPeriodInVoice)

        val doc = AppSceneProfileResolver.resolveByParams("cn.wps.moffice_eng", 0, autoEnabled = true, emptyMap())
        assertEquals(AppSceneKind.DOC_FORMAL, doc.kind)
        assertFalse(doc.stripTrailingPeriodInVoice)

        val code = AppSceneProfileResolver.resolveByParams("com.termux", 0, autoEnabled = true, emptyMap())
        assertEquals(AppSceneKind.CODE_TERMINAL, code.kind)
        assertTrue(code.preferHalfWidthPunct)
    }

    @Test
    fun uriAndEmailFieldsForceHalfWidthPunct() {
        val uriType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI
        val emailType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_EMAIL_ADDRESS
        assertTrue(AppSceneProfileResolver.resolveByParams("unknown.app", uriType, true, emptyMap()).preferHalfWidthPunct)
        assertTrue(AppSceneProfileResolver.resolveByParams("unknown.app", emailType, true, emptyMap()).preferHalfWidthPunct)
    }

    @Test
    fun overridesAndDisabledAutoToggleRespected() {
        val ov = mapOf("com.tencent.mm" to AppSceneKind.CODE_TERMINAL)
        assertEquals(
            AppSceneKind.CODE_TERMINAL,
            AppSceneProfileResolver.resolveByParams("com.tencent.mm", 0, true, ov).kind,
        )
        assertEquals(
            AppSceneKind.GENERAL,
            AppSceneProfileResolver.resolveByParams("com.tencent.mm", 0, false, ov).kind,
        )
    }

    @Test
    fun mapsPunctuationAndStripsTrailingChinesePeriod() {
        assertEquals(",", AppSceneProfileResolver.mapPunctuation("，", halfWidth = true))
        assertEquals(".", AppSceneProfileResolver.mapPunctuation("。", halfWidth = true))
        assertEquals("/", AppSceneProfileResolver.mapPunctuation("、", halfWidth = true))
        assertEquals("，", AppSceneProfileResolver.mapPunctuation("，", halfWidth = false))
        assertEquals("你好", AppSceneProfileResolver.stripTrailingChinesePeriod("你好。"))
        assertEquals("。", AppSceneProfileResolver.stripTrailingChinesePeriod("。"))
    }

    @Test
    fun recentPackagesCappedAt16AndOverrideCycles() {
        var list = emptyList<String>()
        for (i in 1..20) {
            list = AppSceneProfileResolver.recordRecentPackage(list, "pkg.$i")
        }
        assertEquals(16, list.size)
        assertEquals("pkg.20", list.first())
        assertEquals(AppSceneKind.CHAT, AppSceneProfileResolver.nextOverrideCycle(null))
        assertNull(AppSceneProfileResolver.nextOverrideCycle(AppSceneKind.GENERAL))
    }

    @Test
    fun extraPrefsStore_enforcesSingleSceneMutualExclusion() {
        val store = ExtraImePrefsStore(prefs = null, fuzzyFile = null)
        store.setSceneOverride("com.example.app", AppSceneKind.CHAT)
        assertEquals(AppSceneKind.CHAT, store.perAppSceneOverrides.value["com.example.app"])
        assertEquals(1, store.perAppSceneOverrides.value.count { it.value == AppSceneKind.CHAT })
        assertEquals(0, store.perAppSceneOverrides.value.count { it.value == AppSceneKind.DOC_FORMAL })

        // Reassigning the same package atomically moves it to DOC_FORMAL
        store.setSceneOverride("com.example.app", AppSceneKind.DOC_FORMAL)
        assertEquals(AppSceneKind.DOC_FORMAL, store.perAppSceneOverrides.value["com.example.app"])
        assertEquals(1, store.perAppSceneOverrides.value.size)
        assertEquals(0, store.perAppSceneOverrides.value.count { it.value == AppSceneKind.CHAT })
        assertEquals(1, store.perAppSceneOverrides.value.count { it.value == AppSceneKind.DOC_FORMAL })

        // Clearing via null removes the entry completely
        store.setSceneOverride("com.example.app", null)
        assertTrue(store.perAppSceneOverrides.value.isEmpty())
    }

    @Test
    fun extraPrefsStore_clearSceneOverridesForKindLeavesOtherScenesUntouched() {
        val store = ExtraImePrefsStore(prefs = null, fuzzyFile = null)
        store.setSceneOverride("com.chat.one", AppSceneKind.CHAT)
        store.setSceneOverride("com.chat.two", AppSceneKind.CHAT)
        store.setSceneOverride("com.doc.one", AppSceneKind.DOC_FORMAL)
        store.setSceneOverride("com.code.one", AppSceneKind.CODE_TERMINAL)

        val removed = store.clearSceneOverridesForKind(AppSceneKind.CHAT)
        assertEquals(2, removed)
        assertEquals(
            mapOf(
                "com.doc.one" to AppSceneKind.DOC_FORMAL,
                "com.code.one" to AppSceneKind.CODE_TERMINAL,
            ),
            store.perAppSceneOverrides.value,
        )

        // Clearing an already-empty scene is a safe no-op returning 0
        assertEquals(0, store.clearSceneOverridesForKind(AppSceneKind.CHAT))
        assertEquals(2, store.perAppSceneOverrides.value.size)
    }

    @Test
    fun extraPrefsStore_persistsMutualExclusionAndClearAcrossReload() {
        val backing = mutableMapOf<String, Any?>()
        val fakePrefs = object : android.content.SharedPreferences {
            override fun getAll(): MutableMap<String, *> = backing.toMutableMap()
            override fun getString(key: String?, defValue: String?): String? =
                (backing[key] as? String) ?: defValue
            override fun getStringSet(key: String?, defValues: MutableSet<String>?): MutableSet<String>? = defValues
            override fun getInt(key: String?, defValue: Int): Int = (backing[key] as? Int) ?: defValue
            override fun getLong(key: String?, defValue: Long): Long = (backing[key] as? Long) ?: defValue
            override fun getFloat(key: String?, defValue: Float): Float = (backing[key] as? Float) ?: defValue
            override fun getBoolean(key: String?, defValue: Boolean): Boolean = (backing[key] as? Boolean) ?: defValue
            override fun contains(key: String?): Boolean = backing.containsKey(key)
            override fun edit(): android.content.SharedPreferences.Editor =
                object : android.content.SharedPreferences.Editor {
                    private val staged = mutableMapOf<String, Any?>()
                    private val removals = mutableSetOf<String>()
                    private var clearAll = false
                    override fun putString(key: String?, value: String?) = apply { if (key != null) staged[key] = value }
                    override fun putStringSet(key: String?, values: MutableSet<String>?) = this
                    override fun putInt(key: String?, value: Int) = apply { if (key != null) staged[key] = value }
                    override fun putLong(key: String?, value: Long) = apply { if (key != null) staged[key] = value }
                    override fun putFloat(key: String?, value: Float) = apply { if (key != null) staged[key] = value }
                    override fun putBoolean(key: String?, value: Boolean) = apply { if (key != null) staged[key] = value }
                    override fun remove(key: String?) = apply { if (key != null) removals.add(key) }
                    override fun clear() = apply { clearAll = true }
                    override fun commit(): Boolean {
                        apply()
                        return true
                    }
                    override fun apply() {
                        if (clearAll) backing.clear()
                        removals.forEach { backing.remove(it) }
                        backing.putAll(staged)
                    }
                }
            override fun registerOnSharedPreferenceChangeListener(
                listener: android.content.SharedPreferences.OnSharedPreferenceChangeListener?,
            ) = Unit
            override fun unregisterOnSharedPreferenceChangeListener(
                listener: android.content.SharedPreferences.OnSharedPreferenceChangeListener?,
            ) = Unit
        }

        val first = ExtraImePrefsStore(prefs = fakePrefs, fuzzyFile = null)
        first.setSceneOverride("com.chat.app", AppSceneKind.CHAT)
        first.setSceneOverride("  com.chat.app  ", AppSceneKind.DOC_FORMAL)
        first.setSceneOverride("com.code.app", AppSceneKind.CODE_TERMINAL)
        first.setSceneOverride("   ", AppSceneKind.CHAT)

        val reloaded = ExtraImePrefsStore(prefs = fakePrefs, fuzzyFile = null)
        assertEquals(
            mapOf(
                "com.chat.app" to AppSceneKind.DOC_FORMAL,
                "com.code.app" to AppSceneKind.CODE_TERMINAL,
            ),
            reloaded.perAppSceneOverrides.value,
        )

        assertEquals(1, reloaded.clearSceneOverridesForKind(AppSceneKind.DOC_FORMAL))
        val reloadedAfterClear = ExtraImePrefsStore(prefs = fakePrefs, fuzzyFile = null)
        assertEquals(
            mapOf("com.code.app" to AppSceneKind.CODE_TERMINAL),
            reloadedAfterClear.perAppSceneOverrides.value,
        )
    }
}
