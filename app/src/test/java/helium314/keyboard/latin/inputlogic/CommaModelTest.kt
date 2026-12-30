// SPDX-License-Identifier: GPL-3.0-only
package helium314.keyboard.latin.inputlogic

import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

class CommaModelTest {
    private val model = File("src/main/assets/ru_commas.bin").inputStream().buffered().use { CommaModel(it) }

    private fun commas(sentence: String, sentenceEnd: Boolean, mode: String = "balanced"): List<Int> {
        val words = sentence.split(" ").map { CommaModel.normalize(it) }.toTypedArray()
        val p = model.predict(words, BooleanArray(words.size), BooleanArray(words.size), sentenceEnd)
        val newest = p.size - 1
        return (maxOf(1, newest - CommaModel.LAGS + 1) until words.size).filter {
            RussianCommaAutocorrect.wantsComma(p, model.thresholds, it, RussianCommaAutocorrect.shift(mode))
        }
    }

    @Test fun cacheIsCleared() {
        commas("если хочешь приходи", false)
        assertEquals(listOf("если", "хочешь", "приходи"), model.cachedWords())
        RussianCommaAutocorrect.setModel(model)
        RussianCommaAutocorrect().reset() // what a new text field does
        assertEquals(emptyList(), RussianCommaAutocorrect.cachedWords())
        assertEquals(listOf(2), commas("если хочешь приходи", false))
        RussianCommaAutocorrect.clearCache()
        assertEquals(emptyList(), model.cachedWords())
        RussianCommaAutocorrect.setModel(null)
    }

    @Test fun commaBeforeImperative() = assertEquals(listOf(2), commas("если хочешь приходи", false))

    @Test fun noCommaInQuestion() = assertEquals(emptyList(), commas("ты когда придёшь домой", true))

    @Test fun laughterIsOneWord() {
        for (word in listOf("хахаха", "Ахах", "хпхпхпх", "ха-ха", "хехе"))
            assertEquals("хаха", CommaModel.normalize(word), word)
        for (word in listOf("пах", "паха", "хата", "эхо"))
            assertEquals(word, CommaModel.normalize(word))
    }

    @Test fun commasAroundLaughter() {
        assertEquals(listOf(3), commas("это было сильно хахаха", true))
        assertEquals(listOf(1), commas("хахаха помнишь", true))
    }

    @Test fun decimalNumberIsOneWord() {
        for (text in listOf("скидка 12,5% сегодня", "версия 3.14 вышла", "это 4% всего"))
            assertEquals(3, RussianCommaAutocorrect.split(text, 0, text.length).size, text)
        assertEquals(3, RussianCommaAutocorrect.split("пять 2, 3", 0, 9).size)
    }

    @Test fun damagedModelIsRejected() {
        // magic, then an absurd size that must not be allocated
        val header = java.nio.ByteBuffer.allocate(8).putInt(0x52434D31).putInt(Int.MAX_VALUE).array()
        assertFailsWith<java.io.IOException> { CommaModel(header.inputStream()) }
    }

    @Test fun olderStepIsStillChecked() {
        val p = Array(4) { FloatArray(CommaModel.LAGS) }
        p[2][0] = 0.99f
        assertEquals(true, RussianCommaAutocorrect.wantsComma(p, model.thresholds, 2, 0f))
    }

    @Test fun tailWordWithoutFullStop() {
        assertEquals(listOf(1), commas("сделаю честно", false))
        assertEquals(listOf(2), commas("позвони мне хорошо", false))
    }

    @Test fun asideOnBothSides() = assertEquals(listOf(1), commas("я если что", false))

    @Test fun noCommaBeforeAdverbOfManner() {
        assertEquals(emptyList(), commas("отвечай мне честно", true))
        assertEquals(emptyList(), commas("веди себя там хорошо", true))
    }
}
