package com.typeneo.ai

import com.typeneo.contracts.InputActionDispatcher
import com.typeneo.contracts.InputCapabilityPolicy
import com.typeneo.contracts.InputTarget
import com.typeneo.contracts.PrivacySanitizerPort
import com.typeneo.contracts.RedactionRuleKind
import com.typeneo.contracts.SanitizedPayload
import com.typeneo.contracts.ScopedRead

sealed interface ContextReadResult {
    data class Ready(
        val scope: ScopedRead,
        val sanitized: SanitizedPayload,
    ) : ContextReadResult

    data class Unavailable(val reason: String) : ContextReadResult
}

/**
 * Shared context reader wrapping [InputActionDispatcher.getDraftWithScope].
 * Preserves [ScopedRead.FullText] / [ScopedRead.PartialSnippet] / [ScopedRead.Unreadable]
 * and enforces [InputCapabilityPolicy] privacy boundaries.
 */
class ContextProvider(
    private val dispatcher: InputActionDispatcher,
    private val sanitizer: PrivacySanitizerPort = PrivacySanitizer(),
) {
    fun readDraft(target: InputTarget = dispatcher.currentTarget()): ScopedRead {
        val policy = dispatcher.currentPolicy()
        if (!policy.allowContextRead) {
            return ScopedRead.Unreadable("FORBIDDEN_BY_POLICY")
        }
        return dispatcher.getDraftWithScope(target)
    }

    fun readForAsk(
        target: InputTarget = dispatcher.currentTarget(),
        policy: InputCapabilityPolicy = dispatcher.currentPolicy(),
    ): ScopedRead {
        if (!policy.allowAskAi) {
            return ScopedRead.Unreadable("ASK_DISABLED_BY_POLICY")
        }
        if (policy.askDefaultEmptyPrompt) {
            return ScopedRead.Unreadable("ASK_DEFAULT_EMPTY_PROMPT")
        }
        if (!policy.allowContextRead) {
            return ScopedRead.Unreadable("FORBIDDEN_BY_POLICY")
        }
        return dispatcher.getDraftWithScope(target)
    }

    fun readForRewrite(
        target: InputTarget = dispatcher.currentTarget(),
        policy: InputCapabilityPolicy = dispatcher.currentPolicy(),
    ): ScopedRead {
        if (!policy.allowRewrite) {
            return ScopedRead.Unreadable("REWRITE_DISABLED_BY_POLICY")
        }
        if (!policy.allowContextRead) {
            return ScopedRead.Unreadable("FORBIDDEN_BY_POLICY")
        }
        return dispatcher.getDraftWithScope(target)
    }

    fun readSanitized(
        target: InputTarget = dispatcher.currentTarget(),
        forAsk: Boolean = false,
        enabledOptionalRules: Set<RedactionRuleKind> = setOf(RedactionRuleKind.EMAIL),
    ): ContextReadResult {
        val scope = if (forAsk) readForAsk(target) else readForRewrite(target)
        return when (scope) {
            is ScopedRead.FullText -> ContextReadResult.Ready(
                scope = scope,
                sanitized = sanitizer.sanitize(scope.text, enabledOptionalRules),
            )
            is ScopedRead.PartialSnippet -> ContextReadResult.Ready(
                scope = scope,
                sanitized = sanitizer.sanitize(scope.selectedText, enabledOptionalRules),
            )
            is ScopedRead.Unreadable -> ContextReadResult.Unavailable(scope.reason)
        }
    }
}
