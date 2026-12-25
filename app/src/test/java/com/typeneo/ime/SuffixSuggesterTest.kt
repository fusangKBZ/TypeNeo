package com.typeneo.ime

import android.text.InputType
import android.view.inputmethod.EditorInfo
import com.typeneo.contracts.ReadResult
import com.typeneo.contracts.TypeNeoPrefs
import com.typeneo.di.PolicySynthesizer
import com.typeneo.ime.topbar.SuffixKind
import com.typeneo.ime.topbar.SuffixSuggester
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class SuffixSuggesterTest {

    private val policySynth = PolicySynthesizer()

    private fun normalPolicy() = policySynth.synthesize(
        EditorInfo().apply { inputType = InputType.TYPE_CLASS_TEXT },
        TypeNeoPrefs(suffixSuggestOn = true),
        hostSupportsComposing = true,
    )

    private fun emailPolicy() = policySynth.synthesize(
        EditorInfo().apply { inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_EMAIL_ADDRESS },
        TypeNeoPrefs(suffixSuggestOn = true),
        hostSupportsComposing = true,
    )

    private fun uriPolicy() = policySynth.synthesize(
        EditorInfo().apply { inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI },
        TypeNeoPrefs(suffixSuggestOn = true),
        hostSupportsComposing = true,
    )

    @Test
    fun blocksFalsePositivesInNormalTextBox() {
        val blocked = listOf(
            "meeting.",
            "ok.",
            "thanks.",
            "Hello.",
            "e.g.",
            "i.e.",
            "wait..",
            "3.14",
            "v2.",
            "v10.",
            "@",
            "@某人",
            "x.",
            "g.",
            "t.",
        )
        for (sample in blocked) {
            assertNull(
                "Expected '$sample' to be BLOCKED in normal text box",
                SuffixSuggester.evaluateText(sample, isEmailBox = false, isUriBox = false),
            )
        }
    }

    @Test
    fun allowsStrongDomainAndEmailTriggers() {
        val abcEmail = SuffixSuggester.evaluateText("abc@163.", isEmailBox = false, isUriBox = false)
        assertNotNull("abc@163. must trigger", abcEmail)
        assertEquals(SuffixKind.DOMAIN, abcEmail!!.kind)

        val userEmail = SuffixSuggester.evaluateText("alice@g", isEmailBox = false, isUriBox = false)
        assertNotNull("alice@g must trigger email suffix", userEmail)
        assertEquals(SuffixKind.EMAIL, userEmail!!.kind)
        assertTrue(userEmail.items.contains("gmail.com"))

        assertNotNull("web3. must trigger", SuffixSuggester.evaluateText("web3.", isEmailBox = false, isUriBox = false))
        assertNotNull("51job. must trigger", SuffixSuggester.evaluateText("51job.", isEmailBox = false, isUriBox = false))
        assertNotNull("docs.typeneo. must trigger", SuffixSuggester.evaluateText("docs.typeneo.", isEmailBox = false, isUriBox = false))
        assertNotNull("www.example. must trigger", SuffixSuggester.evaluateText("www.example.", isEmailBox = false, isUriBox = false))
        assertNotNull("https://foo. must trigger", SuffixSuggester.evaluateText("https://foo.", isEmailBox = false, isUriBox = false))
    }

    @Test
    fun allowsSingleLetterDomainsInUriBoxAndStandaloneAtInEmailBox() {
        val xUri = SuffixSuggester.evaluateText("x.", isEmailBox = false, isUriBox = true)
        assertNotNull("x. must trigger in URI box", xUri)
        assertEquals(SuffixKind.DOMAIN, xUri!!.kind)
        assertTrue(xUri.items.contains("com"))

        val gUri = SuffixSuggester.evaluateText("g.c", isEmailBox = false, isUriBox = true)
        assertNotNull("g.c must trigger in URI box", gUri)
        assertTrue(gUri!!.items.contains("cn"))

        val tUri = SuffixSuggester.evaluateText("t.", isEmailBox = false, isUriBox = true)
        assertNotNull("t. must trigger in URI box", tUri)
        assertTrue(tUri!!.items.contains("co"))

        val atEmailBox = SuffixSuggester.evaluateText("@", isEmailBox = true, isUriBox = false)
        assertNotNull("@ must trigger in EMAIL box", atEmailBox)
        assertEquals(SuffixKind.EMAIL, atEmailBox!!.kind)

        // Single-letter abbreviation remains blocked in normal text box
        assertNull(SuffixSuggester.evaluateText("x.", isEmailBox = false, isUriBox = false))
        // Ellipsis remains blocked even in URI box
        assertNull(SuffixSuggester.evaluateText("x..", isEmailBox = false, isUriBox = true))
    }

    @Test
    fun throttleInvariantZeroHostReadsWhenIdleWithoutTriggerChar() {
        val suggester = SuffixSuggester()
        val policy = normalPolicy()
        var readCalls = 0
        val reader: (Int) -> ReadResult = {
            readCalls++
            ReadResult.Ok("hello world")
        }

        // Typing normal characters with no suggestion visible and no '@' or '.'
        for (ch in listOf("h", "e", "l", "l", "o", " ", "w", "o", "r", "l", "d")) {
            val res = suggester.evaluateOnInput(
                policy = policy,
                isEmailBox = false,
                isUriBox = false,
                isComposing = false,
                isVoiceActive = false,
                justTyped = ch,
                readBeforeCursor = reader,
            )
            assertNull(res)
        }
        assertEquals("Must issue ZERO getTextBeforeCursor calls when idle without trigger char", 0, readCalls)

        // Now type '.' -> exactly 1 read allowed
        val dotRes = suggester.evaluateOnInput(
            policy = policy,
            isEmailBox = false,
            isUriBox = false,
            isComposing = false,
            isVoiceActive = false,
            justTyped = ".",
            readBeforeCursor = {
                readCalls++
                ReadResult.Ok("web3.")
            },
        )
        assertNotNull(dotRes)
        assertEquals(1, readCalls)

        // Typing 'c' while bar IS visible updates locally with 0 additional host reads
        val cRes = suggester.evaluateOnInput(
            policy = policy,
            isEmailBox = false,
            isUriBox = false,
            isComposing = false,
            isVoiceActive = false,
            justTyped = "c",
            readBeforeCursor = {
                readCalls++
                ReadResult.Ok("web3.c")
            },
        )
        assertNotNull(cRes)
        assertTrue(cRes!!.items.contains("com"))
        assertTrue(cRes.items.contains("cn"))
        assertEquals("Incremental suffix filter must not call getTextBeforeCursor again", 1, readCalls)
    }

    @Test
    fun disabledPolicyOrComposingNeverReadsHost() {
        val suggester = SuffixSuggester()
        val disabled = policySynth.synthesize(
            EditorInfo().apply { inputType = InputType.TYPE_CLASS_TEXT },
            TypeNeoPrefs(suffixSuggestOn = false),
            hostSupportsComposing = true,
        )
        var readCalls = 0
        val reader: (Int) -> ReadResult = {
            readCalls++
            ReadResult.Ok("user@")
        }

        assertNull(suggester.evaluateOnInput(disabled, false, false, false, false, "@", reader))
        assertNull(suggester.evaluateOnInput(emailPolicy(), true, false, isComposing = true, false, "@", reader))
        assertNull(suggester.evaluateOnInput(uriPolicy(), false, true, false, isVoiceActive = true, ".", reader))
        assertEquals(0, readCalls)
    }
}
