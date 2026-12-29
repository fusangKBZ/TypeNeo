package com.typeneo.ai

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class PolishOutputGuardTest {
    @Test
    fun acceptsNaturalChinesePolishRemovingFillers() {
        assertTrue(PolishOutputGuard.accept("嗯那个我明天上午十点去公司开会就是", "我明天上午十点去公司开会。"))
        assertTrue(PolishOutputGuard.accept("请联系[PHONE_1]确认一下啊", "请联系[PHONE_1]确认。"))
        assertTrue(PolishOutputGuard.accept("今天花¥120.50买了3本书", "今天花¥120.50买了3本书。"))
        assertTrue(PolishOutputGuard.accept("请检查 https://example.com/a?x=1 和 userName", "请检查 https://example.com/a?x=1 和 userName。"))
    }

    @Test
    fun rejectsEmptyControlCharsAndTooLong() {
        assertFalse(PolishOutputGuard.accept("你好世界", ""))
        assertFalse(PolishOutputGuard.accept("你好世界", "   "))
        assertFalse(PolishOutputGuard.accept("你好世界", "你好\u0007世界"))
        assertFalse(PolishOutputGuard.accept("你好世界", "你".repeat(PolishOutputGuard.MAX_OUTPUT_CHARS + 1)))
    }

    @Test
    fun rejectsMarkdownNewlinesWrapperPrefixesAndAddedQuotes() {
        assertFalse(PolishOutputGuard.accept("你好世界明天见", "你好世界\n明天见"))
        assertFalse(PolishOutputGuard.accept("你好世界明天见", "**你好世界**明天见"))
        assertFalse(PolishOutputGuard.accept("你好世界明天见", "`你好世界`明天见"))
        assertFalse(PolishOutputGuard.accept("你好世界明天见", "```你好世界明天见```"))
        assertFalse(PolishOutputGuard.accept("你好世界明天见", "- 你好世界明天见"))
        assertFalse(PolishOutputGuard.accept("你好世界明天见", "# 你好世界明天见"))
        assertFalse(PolishOutputGuard.accept("你好世界明天见", "> 你好世界明天见"))
        assertFalse(PolishOutputGuard.accept("你好世界明天见", "润色后：你好世界明天见"))
        assertFalse(PolishOutputGuard.accept("你好世界明天见", "以下是润色结果：你好世界明天见"))
        assertFalse(PolishOutputGuard.accept("你好世界明天见", "抱歉，我无法处理"))
        assertFalse(PolishOutputGuard.accept("你好世界明天见", "Sure, 你好世界明天见"))
        assertFalse(PolishOutputGuard.accept("你好世界明天见", "Here is the text: 你好世界明天见"))
        assertFalse(PolishOutputGuard.accept("你好世界明天见", "\"你好世界明天见\""))
        assertFalse(PolishOutputGuard.accept("你好世界明天见", "“你好世界明天见”"))
        assertFalse(PolishOutputGuard.accept("你好世界明天见", "「你好世界明天见」"))
        // Original already wrapped with quotes -> allowed.
        assertTrue(PolishOutputGuard.accept("“嗯你好世界”", "“你好世界”"))
    }

    @Test
    fun preservesPlaceholdersNumbersAmountsNegationsUrlsEmailsAndCodeTokens() {
        assertFalse(PolishOutputGuard.accept("打电话给[PHONE_1]", "打电话给张三"))
        assertFalse(PolishOutputGuard.accept("证件号[ID_CARD_1]和[EMAIL_1]", "证件号[ID_CARD_1]"))
        assertFalse(PolishOutputGuard.accept("明天3点开会", "明天4点开会"))
        assertFalse(PolishOutputGuard.accept("金额¥100元", "金额$100元"))
        assertFalse(PolishOutputGuard.accept("一共两千三百块", "一共两千五百块"))
        assertFalse(PolishOutputGuard.accept("敲了十一下门", "敲了十二下门"))
        assertFalse(PolishOutputGuard.accept("玩了一下午游戏", "玩了两下午游戏"))
        assertFalse(PolishOutputGuard.accept("我不同意这个方案", "我同意这个方案"))
        assertFalse(PolishOutputGuard.accept("我同意这个方案", "我不同意这个方案"))
        assertFalse(PolishOutputGuard.accept("Please do not send it", "Please send it"))
        assertFalse(PolishOutputGuard.accept("I won't go tomorrow", "I will go tomorrow"))
        assertFalse(PolishOutputGuard.accept("访问 https://a.b/c 查看", "访问网站查看"))
        assertFalse(PolishOutputGuard.accept("发邮件给 dev@example.com 确认", "发邮件给开发者确认"))
        assertFalse(PolishOutputGuard.accept("修复 parseUserToken 方法", "修复解析用户方法"))
    }

    @Test
    fun blocksSpontaneousTranslationAndMultiWordEnglishDropOrMerge() {
        assertFalse(PolishOutputGuard.accept("今天天气很好我们去散步吧", "The weather is nice today let's walk."))
        assertFalse(PolishOutputGuard.accept("今天天气很好", "今日はいい天気ですね"))
        // Allows minor typo fix in English word >= 4 letters
        assertTrue(PolishOutputGuard.accept("测试 Gemin 模型效果", "测试 Gemini 模型效果。"))
        // Rejects dropping or merging multi-word English names
        assertFalse(PolishOutputGuard.accept("比较 Gemini Claude 的能力", "比较 Gemini 的能力。"))
        assertFalse(PolishOutputGuard.accept("比较 Gemini Claude 的能力", "比较 GeminiClaude 的能力。"))
    }

    @Test
    fun enforcesChineseSpokenPolishLengthBudgetAndSanitizeOrFallback() {
        // Filler removal down to >= 50% passes
        assertTrue(PolishOutputGuard.accept("嗯啊那个就是明天见吧", "明天见吧啊"))
        // Too short (< 50% for len >= 6) fails
        assertFalse(PolishOutputGuard.accept("明天上午十点我们去会议室开会", "开会"))
        // Huge hallucinated expansion fails
        assertFalse(PolishOutputGuard.accept("你好", "你好，很高兴为您服务，请问还有什么可以帮助您的吗？"))
        // sanitizeOrFallback returns original on rejection
        assertEquals("原话不同意", PolishOutputGuard.sanitizeOrFallback("原话不同意", "原话同意"))
        assertEquals("你好。", PolishOutputGuard.sanitizeOrFallback("嗯你好", "你好。"))
    }

    @Test
    fun handlesTrailingCjkPunctuationOnUrlsC1AndBidiControlsAndExtraPrefixes() {
        assertTrue(PolishOutputGuard.accept("请打开https://example.com，谢谢", "请打开https://example.com。谢谢"))
        assertFalse(PolishOutputGuard.accept("你好世界明天见", "你好\u0085世界明天见"))
        assertFalse(PolishOutputGuard.accept("你好世界明天见", "你好\u202E世界明天见"))
        assertFalse(PolishOutputGuard.accept("你好世界明天见", "润色结果：你好世界明天见"))
        assertFalse(PolishOutputGuard.accept("你好世界明天见", "润色后的文本：你好世界明天见"))
    }

    @Test
    fun exemptsConversationalYiPhrasesWhileRejectingNumericTimeAndCurrencyEdits() {
        // Common conversational non-numeric '一' phrases can be tightened/dropped safely
        assertTrue(PolishOutputGuard.accept("我们一起去吃饭吧", "我们去吃饭吧。"))
        assertTrue(PolishOutputGuard.accept("我一定准时到公司", "我准时到公司。"))
        assertTrue(PolishOutputGuard.accept("这个方案一般吧", "这个方案还可以吧。"))
        assertTrue(PolishOutputGuard.accept("你稍微等一下啊", "你稍微等会儿。"))
        assertTrue(PolishOutputGuard.accept("我一直在这里等你", "我在这里等你。"))
        assertTrue(PolishOutputGuard.accept("可以快一点吗", "可以快吗？"))
        assertTrue(PolishOutputGuard.accept("结果和之前一样", "结果和之前相同。"))
        assertTrue(PolishOutputGuard.accept("我买了一些水果", "我买了水果。"))
        assertTrue(PolishOutputGuard.accept("你稍微休息一会儿", "你稍微休息。"))
        assertTrue(PolishOutputGuard.accept("你稍微等一会吧", "你稍微等吧。"))
        assertTrue(PolishOutputGuard.accept("他一边走一边看", "他边走边看。"))
        assertTrue(PolishOutputGuard.accept("灯一下子就亮了", "灯突然就亮了。"))

        // Real numbers, decimals, times, amounts, currencies, negations, and injections MUST still be rejected
        assertFalse(PolishOutputGuard.accept("敲了十一下门", "敲了十二下门"))
        assertFalse(PolishOutputGuard.accept("玩了一下午游戏", "玩了两下午游戏"))
        assertFalse(PolishOutputGuard.accept("明天一点钟开会", "明天开会"))
        assertFalse(PolishOutputGuard.accept("下午一点半出发", "下午出发"))
        assertFalse(PolishOutputGuard.accept("今天买了一点五斤苹果", "今天买了五斤苹果"))
        assertFalse(PolishOutputGuard.accept("融资一点二亿元", "融资二亿元"))
        assertFalse(PolishOutputGuard.accept("一点一刻出发", "一刻出发"))
        assertFalse(PolishOutputGuard.accept("预算¥5000元", "预算$5000元"))
        assertFalse(PolishOutputGuard.accept("一共3个需求", "一共4个需求"))
        assertFalse(PolishOutputGuard.accept("我不想去开会", "我想去开会"))
        assertFalse(PolishOutputGuard.accept("我们一起去吃饭吧", "**我们去吃饭吧**"))
    }
}
