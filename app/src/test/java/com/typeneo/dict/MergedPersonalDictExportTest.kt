package com.typeneo.dict

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

class MergedPersonalDictExportTest {

    @Test
    fun shardClassifierIncludesOnlyUserImportedExtShards() {
        assertTrue(
            RustPersonalDictRepository.isUserImportedPersonalShard(
                shardId = "/data/shards/ext_imp_123_mywords.tnshd1",
                displayName = "ext_imp_123_mywords.tnshd1",
                sourceFlags = LocalEcoConstants.SOURCE_EXT,
            ),
        )
        assertTrue(
            RustPersonalDictRepository.isUserImportedPersonalShard(
                shardId = "/data/shards/ext_merged_personal.tnshd1",
                displayName = "ext_merged_personal.tnshd1",
                sourceFlags = LocalEcoConstants.SOURCE_EXT,
            ),
        )
        assertFalse(
            RustPersonalDictRepository.isUserImportedPersonalShard(
                shardId = "/data/shards/builtin_daily_colloquial.tnshd1",
                displayName = "builtin_daily_colloquial.tnshd1",
                sourceFlags = LocalEcoConstants.SOURCE_EXT,
            ),
        )
        assertFalse(
            RustPersonalDictRepository.isUserImportedPersonalShard(
                shardId = "/data/shards/daily_hotwords.tnshd1",
                displayName = "daily_hotwords.tnshd1",
                sourceFlags = LocalEcoConstants.SOURCE_EXT,
            ),
        )
        assertFalse(
            RustPersonalDictRepository.isUserImportedPersonalShard(
                shardId = "/data/shards/ext_contacts.tnshd1",
                displayName = "ext_contacts.tnshd1",
                sourceFlags = LocalEcoConstants.SOURCE_CONTACTS,
            ),
        )
        assertFalse(
            RustPersonalDictRepository.isUserImportedPersonalShard(
                shardId = "/data/shards/ext_apps.tnshd1",
                displayName = "ext_apps.tnshd1",
                sourceFlags = LocalEcoConstants.SOURCE_APPS,
            ),
        )
        assertFalse(
            RustPersonalDictRepository.isUserImportedPersonalShard(
                shardId = RustLocalEcoLexiconSink.CORE_SHARD_ID,
                displayName = "core_dict.tnshd1",
                sourceFlags = LocalEcoConstants.SOURCE_EXT,
            ),
        )
    }

    @Test
    fun parsesValidTnshd1RecordsAccurately() {
        val code1 = "nihk".toByteArray(Charsets.UTF_8)
        val word1 = "你好".toByteArray(Charsets.UTF_8)
        val code2 = "uupb".toByteArray(Charsets.UTF_8)
        val word2 = "双拼".toByteArray(Charsets.UTF_8)

        val headerSize = 112
        val recordSize = 32
        val indexOffset = headerSize.toLong()
        val poolOffset = (headerSize + recordSize * 2).toLong()
        val poolBytes = code1 + word1 + code2 + word2
        val totalSize = poolOffset.toInt() + poolBytes.size

        val buf = ByteBuffer.allocate(totalSize).order(ByteOrder.LITTLE_ENDIAN)
        buf.put("TNSHD1".toByteArray(Charsets.UTF_8))
        buf.putInt(0x50, 2)
        buf.putLong(0x58, indexOffset)
        buf.putLong(0x60, poolOffset)

        // Entry 0
        var off = indexOffset.toInt()
        buf.putInt(off + 0, 0)
        buf.putShort(off + 4, code1.size.toShort())
        buf.putInt(off + 8, code1.size)
        buf.putShort(off + 12, word1.size.toShort())
        buf.putFloat(off + 16, 2.5f)

        // Entry 1
        off += recordSize
        val c2Off = code1.size + word1.size
        buf.putInt(off + 0, c2Off)
        buf.putShort(off + 4, code2.size.toShort())
        buf.putInt(off + 8, c2Off + code2.size)
        buf.putShort(off + 12, word2.size.toShort())
        buf.putFloat(off + 16, 1.25f)

        buf.position(poolOffset.toInt())
        buf.put(poolBytes)

        val parsed = RustPersonalDictRepository.parseTnshd1Entries(buf.array())
        assertEquals(2, parsed.size)
        assertEquals("nihk", parsed[0].code)
        assertEquals("你好", parsed[0].word)
        assertEquals(2.5f, parsed[0].freqScoreLn, 0.0001f)
        assertEquals("uupb", parsed[1].code)
        assertEquals("双拼", parsed[1].word)
        assertEquals(1.25f, parsed[1].freqScoreLn, 0.0001f)
    }
}
