package com.typeneo.dict

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class CustomEnWhitelistStoreTest {
    @Test
    fun encodesMatchesPersistsAndMerges() {
        val tmp = File.createTempFile("custom_en_test_", ".json").apply { delete() }
        try {
            val store = CustomEnWhitelistStore(tmp)
            assertTrue(store.addWord("API"))
            assertFalse(store.addWord("api")) // case-insensitive dedup
            assertFalse(store.addWord("a")) // too short
            assertFalse(store.addWord("bad-1")) // non-alpha rejected
            assertTrue(store.importStarterPack() > 0)

            assertEquals(listOf("API"), store.matchKeySequence(listOf("AS", "OP", "UI")))
            assertEquals(listOf("DeepSeek"), store.matchKeySequence(listOf("DF", "ER", "ER", "OP", "AS", "ER", "ER", "JK")))

            // Reload from disk
            val reloaded = CustomEnWhitelistStore(tmp)
            assertTrue(reloaded.words.value.contains("DeepSeek"))
            assertTrue(reloaded.removeWord("API"))
            assertTrue(reloaded.matchKeySequence(listOf("AS", "OP", "UI")).isEmpty())

            // Merge JSON
            assertEquals(1, reloaded.mergeFromJson("""{"schema_version":1,"words":["API","DeepSeek"]}"""))
            assertEquals(listOf("API"), reloaded.matchKeySequence(listOf("AS", "OP", "UI")))
        } finally {
            tmp.delete()
        }
    }
}
