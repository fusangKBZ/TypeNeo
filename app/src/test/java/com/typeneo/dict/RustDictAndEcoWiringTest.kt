package com.typeneo.dict

import com.typeneo.settings.DictShardKind
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import uniffi.rust_ime_core.ShardInfo

class RustDictAndEcoWiringTest {

    @Test
    fun contactsAreHardClampedToLocalDecodeOnlyAndFormattedTwoColumn() {
        val encoder = HanziXiaoheEncoder(mapOf('陈' to "if", '明' to "mk", '轩' to "xr", '微' to "ww", '信' to "xb"))
        val contacts = listOf(
            LocalEcoEntry("陈明轩", LocalEcoConstants.SOURCE_CONTACTS, LocalEcoConstants.FLOW_LOCAL_DECODE),
            LocalEcoEntry("陈明轩", LocalEcoConstants.SOURCE_CONTACTS, LocalEcoConstants.FLOW_LOCAL_DECODE),
            LocalEcoEntry("Bob", LocalEcoConstants.SOURCE_CONTACTS, LocalEcoConstants.FLOW_LOCAL_DECODE),
        )
        val lines = RustLocalEcoLexiconSink.formatTwoColumnEntries(contacts, encoder)
        assertEquals(listOf("陈明轩\tifmkxr"), lines)

        val enforcedContacts = RustLocalEcoLexiconSink.enforcedAllowedFlowsFor(
            LocalEcoConstants.SOURCE_CONTACTS,
            listOf(
                LocalEcoEntry(
                    "微信",
                    LocalEcoConstants.SOURCE_APPS,
                    LocalEcoConstants.FLOW_LOCAL_DECODE or LocalEcoConstants.FLOW_CLOUD_ASR_HOTWORD,
                ),
            ),
        )
        assertEquals(LocalEcoConstants.FLOW_LOCAL_DECODE, enforcedContacts)
        assertEquals("contacts.tnshd1", RustLocalEcoLexiconSink.shardFileNameFor(LocalEcoConstants.SOURCE_CONTACTS))
        assertEquals("apps.tnshd1", RustLocalEcoLexiconSink.shardFileNameFor(LocalEcoConstants.SOURCE_APPS))
    }

    @Test
    fun bigramKeysSplitAndJoinWithRightArrowAndShardsSynthesizePlaceholders() {
        assertEquals("去见→陈明轩", RustPersonalDictRepository.formatBigramKey("去见", "陈明轩"))
        assertEquals("去见" to "陈明轩", RustPersonalDictRepository.splitBigramKey("去见→陈明轩"))
        assertEquals("" to "陈明轩", RustPersonalDictRepository.splitBigramKey("陈明轩"))

        val mapped = RustPersonalDictRepository.mapRustShards(
            listOf(
                ShardInfo(
                    shardId = "core_zh_v1",
                    displayName = "Core",
                    sourceFlags = LocalEcoConstants.SOURCE_CORE.toUInt(),
                    allowedFlows = LocalEcoConstants.FLOW_LOCAL_DECODE.toUInt(),
                    wordCount = 250000u,
                    enabled = true,
                ),
            ),
        )
        assertEquals(3, mapped.size)
        assertEquals(DictShardKind.CORE, mapped[0].kind)
        assertTrue(mapped[0].installed)
        assertEquals(DictShardKind.CONTACTS, mapped[1].kind)
        assertFalse(mapped[1].installed)
        assertEquals(DictShardKind.APPS, mapped[2].kind)
        assertFalse(mapped[2].installed)
    }
}
