package com.typeneo.dict

import android.provider.ContactsContract
import com.typeneo.ai.ContextProvider
import com.typeneo.ai.ContextReadResult
import com.typeneo.contracts.DefaultKeyboardKind
import com.typeneo.contracts.EditorSnapshot
import com.typeneo.contracts.GraphemeCount
import com.typeneo.contracts.InputActionDispatcher
import com.typeneo.contracts.InputCapabilityPolicy
import com.typeneo.contracts.InputTarget
import com.typeneo.contracts.RangeConfidence
import com.typeneo.contracts.ReadResult
import com.typeneo.contracts.ScopedRead
import com.typeneo.contracts.Utf16Range
import com.typeneo.contracts.WriteOutcome
import com.typeneo.contracts.WriteResult
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class LocalEcoAndContextTest {

    @Test
    fun localEcoScannerTagsContactsPermanentlyAsLocalOnlyAndDeduplicates() {
        val scanner = LocalEcoScanner(
            contactsSource = { listOf(" 张三 ", "张三", "李四\n", "", "   ") },
            appsSource = { listOf("微信", " 微信 ", "支付宝", "") },
        )

        val result = scanner.scan()
        assertEquals(listOf("张三", "李四"), result.contacts.map { it.text })
        assertEquals(listOf("微信", "支付宝"), result.apps.map { it.text })

        for (contact in result.contacts) {
            assertEquals(LocalEcoConstants.SOURCE_CONTACTS, contact.sourceFlags)
            assertEquals(LocalEcoConstants.FLOW_LOCAL_DECODE, contact.allowedFlows)
            assertEquals(0, contact.allowedFlows and LocalEcoConstants.FLOW_OFFLINE_ASR_HOTWORD)
            assertEquals(0, contact.allowedFlows and LocalEcoConstants.FLOW_CLOUD_ASR_HOTWORD)
            assertEquals(0, contact.allowedFlows and LocalEcoConstants.FLOW_SYSTEM_ASR_HOTWORD)
        }

        // Verify enforceFlowPolicy strips every non-local bit for contacts
        val allFlows = LocalEcoConstants.FLOW_LOCAL_DECODE or
            LocalEcoConstants.FLOW_OFFLINE_ASR_HOTWORD or
            LocalEcoConstants.FLOW_CLOUD_ASR_HOTWORD or
            LocalEcoConstants.FLOW_SYSTEM_ASR_HOTWORD
        assertEquals(
            LocalEcoConstants.FLOW_LOCAL_DECODE,
            LocalEcoConstants.enforceFlowPolicy(LocalEcoConstants.SOURCE_CONTACTS, allFlows),
        )
    }

    @Test
    fun contactNameNormalizerCleansRolesOrgsDelimitersAndKeepsShortHonorifics() {
        // Space/delimiter + role -> keeps person name only, drops generic role
        assertEquals(listOf("张三"), ContactNameNormalizer.extractTerms("张三 经理"))
        assertEquals(listOf("李四", "财务部"), ContactNameNormalizer.extractTerms("李四（财务部）"))
        assertEquals(listOf("华为", "王五"), ContactNameNormalizer.extractTerms("A-华为-王五"))
        assertEquals(listOf("字节跳动", "王建国"), ContactNameNormalizer.extractTerms("1 字节跳动 - 王建国（技术总监）"))

        // Glued name + role (4+ chars) -> extracts clean person name only (no 4+ char glued title)
        assertEquals(listOf("张三"), ContactNameNormalizer.extractTerms("张三经理"))
        assertEquals(listOf("王建国"), ContactNameNormalizer.extractTerms("王建国主任"))
        assertEquals(listOf("欧阳明"), ContactNameNormalizer.extractTerms("欧阳明经理"))
        assertEquals(listOf("李明"), ContactNameNormalizer.extractTerms("李明副总经理"))
        assertEquals(listOf("张三"), ContactNameNormalizer.extractTerms("张三总"))

        // Short 2-3 char honorifics preserved verbatim
        assertEquals(listOf("张总"), ContactNameNormalizer.extractTerms("张总"))
        assertEquals(listOf("林医生"), ContactNameNormalizer.extractTerms("林医生"))
        assertEquals(listOf("张秘书"), ContactNameNormalizer.extractTerms("张秘书"))
        assertEquals(listOf("王老板"), ContactNameNormalizer.extractTerms("王老板"))

        // Glued org + name & name + org -> extracts both person name and 2-6 char org short name
        assertEquals(listOf("李明", "财务部"), ContactNameNormalizer.extractTerms("财务部李明"))
        assertEquals(listOf("张三", "华为科技"), ContactNameNormalizer.extractTerms("华为科技张三"))
        assertEquals(listOf("张三", "华为科技"), ContactNameNormalizer.extractTerms("华为科技张三经理"))
        assertEquals(listOf("王建国", "市教育局"), ContactNameNormalizer.extractTerms("市教育局王建国"))
        assertEquals(listOf("李明", "财务部"), ContactNameNormalizer.extractTerms("李明财务部"))
        assertEquals(listOf("张三", "华为科技"), ContactNameNormalizer.extractTerms("张三华为科技"))

        // Generic noise & unparseable long notes / pure digits are filtered cleanly
        assertEquals(emptyList<String>(), ContactNameNormalizer.extractTerms("13800138000"))
        assertEquals(emptyList<String>(), ContactNameNormalizer.extractTerms("快递 经理"))
        assertEquals(listOf("陈静"), ContactNameNormalizer.extractTerms("陈静（13800138000）"))
        assertEquals(listOf("字节跳动"), ContactNameNormalizer.extractTerms("字节跳动有限公司"))

        // End-to-end through LocalEcoScanner preserves LOCAL_ONLY and deduplicates across contacts
        val scanner = LocalEcoScanner(
            contactsSource = { listOf("张三 经理", "张三经理", "华为科技张三", "林医生") },
            appsSource = { emptyList() },
        )
        val result = scanner.scan(includeContacts = true, includeApps = false)
        assertEquals(listOf("张三", "华为科技", "林医生"), result.contacts.map { it.text })
        assertTrue(result.contacts.all { it.allowedFlows == LocalEcoConstants.FLOW_LOCAL_DECODE })
    }

    @Test
    fun contactsProjectionContainsOnlyDisplayNameAndNoPhoneColumns() {
        assertEquals(1, LocalEcoScanner.CONTACTS_PROJECTION.size)
        assertEquals(ContactsContract.Contacts.DISPLAY_NAME_PRIMARY, LocalEcoScanner.CONTACTS_PROJECTION[0])
    }

    @Test(expected = IllegalArgumentException::class)
    fun contactEntryRejectsNonLocalFlowMask() {
        LocalEcoEntry(
            text = "王五",
            sourceFlags = LocalEcoConstants.SOURCE_CONTACTS,
            allowedFlows = LocalEcoConstants.FLOW_LOCAL_DECODE or LocalEcoConstants.FLOW_CLOUD_ASR_HOTWORD,
        )
    }

    @Test
    fun contextProviderRespectsPolicyAndPreservesScopedReadVariants() {
        val normalPolicy = makePolicy(allowContextRead = true, allowAskAi = true, allowRewrite = true, askDefaultEmpty = false)
        val emailPolicy = makePolicy(allowContextRead = true, allowAskAi = true, allowRewrite = true, askDefaultEmpty = true)
        val secretPolicy = makePolicy(allowContextRead = false, allowAskAi = false, allowRewrite = false, askDefaultEmpty = false)

        val fullDisp = FakeDispatcher(normalPolicy, ScopedRead.FullText("打给13800138000", 1L))
        val fullCtx = ContextProvider(fullDisp)
        val fullRes = fullCtx.readSanitized(forAsk = false)
        assertTrue(fullRes is ContextReadResult.Ready)
        assertEquals("打给[PHONE_1]", (fullRes as ContextReadResult.Ready).sanitized.sanitizedText)

        val partialDisp = FakeDispatcher(normalPolicy, ScopedRead.PartialSnippet("选区文本", Utf16Range(0, 4), 2L))
        val partialScope = ContextProvider(partialDisp).readDraft()
        assertTrue(partialScope is ScopedRead.PartialSnippet)

        val emailDisp = FakeDispatcher(emailPolicy, ScopedRead.FullText("should not read", 3L))
        val askEmail = ContextProvider(emailDisp).readForAsk()
        assertTrue(askEmail is ScopedRead.Unreadable)
        assertEquals("ASK_DEFAULT_EMPTY_PROMPT", (askEmail as ScopedRead.Unreadable).reason)
        assertFalse(emailDisp.draftReadCalled)

        val secretDisp = FakeDispatcher(secretPolicy, ScopedRead.FullText("secret", 4L))
        val secretRead = ContextProvider(secretDisp).readDraft()
        assertTrue(secretRead is ScopedRead.Unreadable)
        assertFalse(secretDisp.draftReadCalled)
    }

    private fun makePolicy(
        allowContextRead: Boolean,
        allowAskAi: Boolean,
        allowRewrite: Boolean,
        askDefaultEmpty: Boolean,
    ) = InputCapabilityPolicy(
        policyRev = 1L,
        isPasswordOrPin = false,
        isIncognito = false,
        defaultKeyboard = DefaultKeyboardKind.RESTORE_LAST,
        allowAutoCaps = true,
        allowSuffixSuggest = true,
        allowContextRead = allowContextRead,
        readableSourceMask = 1,
        allowLearn = true,
        allowPersonalRank = true,
        allowTouchCalib = true,
        allowEnWhitelist = true,
        allowVoice = true,
        allowRewrite = allowRewrite,
        allowAskAi = allowAskAi,
        askDefaultEmptyPrompt = askDefaultEmpty,
        askSingleTurnOnly = false,
        allowClipAutoPresent = true,
        allowClipHistoryWrite = true,
        hostSupportsComposing = true,
    )

    private class FakeDispatcher(
        private val policy: InputCapabilityPolicy,
        private val draft: ScopedRead,
    ) : InputActionDispatcher {
        var draftReadCalled = false
        override fun currentTarget(): InputTarget = InputTarget.HOST_EDITOR
        override fun currentPolicy(): InputCapabilityPolicy = policy
        override fun snapshot(target: InputTarget): EditorSnapshot = error("unused")
        override fun onExternalOrManualEdit(target: InputTarget, reason: String) = Unit
        override fun commitText(target: InputTarget, text: String, newCursorPosition: Int): WriteOutcome =
            WriteOutcome(WriteResult.COMMITTED, null, RangeConfidence.UNKNOWN, 0L)
        override fun setComposingText(target: InputTarget, text: String): WriteOutcome = error("unused")
        override fun finishComposingText(target: InputTarget): WriteOutcome = error("unused")
        override fun deleteGraphemesBefore(target: InputTarget, count: GraphemeCount): WriteOutcome = error("unused")
        override fun moveCursorByGraphemes(target: InputTarget, delta: Int, extendSelection: Boolean): Boolean = false
        override fun getTextBeforeCursor(target: InputTarget, maxChars: Int): ReadResult = ReadResult.Unavailable
        override fun getSelectedText(target: InputTarget): ReadResult = ReadResult.Unavailable
        override fun getDraftWithScope(target: InputTarget): ScopedRead {
            draftReadCalled = true
            return draft
        }
        override fun getCursorCapsMode(target: InputTarget): Int = 0
        override fun performEditorAction(target: InputTarget, imeAction: Int): Boolean = false
        override fun commitCrossTargetToHost(expectedHostSessionId: Long, text: String): WriteOutcome = error("unused")
    }
}
