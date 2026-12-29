// SPDX-License-Identifier: GPL-3.0-only
package helium314.keyboard.latin.inputlogic

import java.io.File
import java.util.Locale
import kotlin.math.max
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** Diagnostic benchmark for the Russian comma model. */
class CommaModelBenchmarkTest {
    private data class Case(val category: String, val input: String, val expected: String)
    private data class Counts(
        var tp: Int = 0, var fp: Int = 0, var fn: Int = 0, var tn: Int = 0,
        var exact: Int = 0, var total: Int = 0
    )

    private val model = File("src/main/assets/ru_commas.bin").inputStream().buffered().use {
        CommaModel(it)
    }

    @Test
    fun reportManualCorpusBaseline() {
        val corpusResources = listOf(
            "/comma-eval/cases.tsv",
            "/comma-eval/complex-stress.tsv",
            "/comma-eval/user-sample.tsv"
        )
        val cases = corpusResources.flatMap { resource ->
            javaClass.getResourceAsStream(resource)!!
                .bufferedReader(Charsets.UTF_8).use { readCases(it) }
        }.toMutableList()
        System.getenv("COMMA_EVAL_TSV")?.takeIf { it.isNotBlank() }?.let { path ->
            cases += File(path).bufferedReader(Charsets.UTF_8).use { readCases(it) }
        }
        assertTrue(cases.isNotEmpty(), "Benchmark corpus is empty")

        val byCategory = linkedMapOf<String, Counts>()
        val all = Counts()
        val failures = mutableListOf<String>()
        for (case in cases) {
            val (counts, failure) = evaluate(case)
            add(byCategory.getOrPut(case.category) { Counts() }, counts)
            add(all, counts)
            if (failure != null) failures += failure
        }
        println("Russian comma model diagnostic benchmark: ${cases.size} cases")
        println("Overall: ${format(all)}")
        byCategory.forEach { (category, counts) -> println("$category: ${format(counts)}") }
        println("Mismatches: ${failures.size}")
        failures.forEach(::println)
    }

    private fun readCases(reader: java.io.BufferedReader): List<Case> = reader.useLines { lines ->
        lines.drop(1).filter { it.isNotBlank() }.map { line ->
            val fields = line.split('\t', limit = 3)
            require(fields.size == 3) { "Malformed benchmark row: $line" }
            Case(fields[0], fields[1], fields[2])
        }.toList()
    }

    private fun evaluate(case: Case): Pair<Counts, String?> {
        // Each TSV row is an independent sentence; never let a shared prefix reuse
        // recurrent state from the previous row.
        model.reset()
        val sourceWords = RussianCommaAutocorrect.split(case.input, 0, case.input.length)
        val expectedWords = RussianCommaAutocorrect.split(case.expected, 0, case.expected.length)
        assertEquals(sourceWords.size, expectedWords.size, "Token count differs: ${case.input}")
        val sourceTokens = sourceWords.map {
            case.input.substring(it.start, it.end).lowercase(Locale.ROOT).replace('ё', 'е')
        }
        val expectedTokens = expectedWords.map {
            case.expected.substring(it.start, it.end).lowercase(Locale.ROOT).replace('ё', 'е')
        }
        assertEquals(sourceTokens, expectedTokens, "Benchmark must change punctuation only: ${case.input}")

        val normalized = sourceWords.map {
            CommaModel.normalize(case.input.substring(it.start, it.end))
        }.toTypedArray()
        val inserted = BooleanArray(sourceWords.size)
        val other = BooleanArray(sourceWords.size) { sourceWords[it].other }

        // Mirror the production rolling window: evaluate after each typed word separator.
        for (count in 2..sourceWords.size) {
            val probabilities = model.predict(
                normalized.copyOf(count), inserted.copyOf(count), other.copyOf(count), false
            )
            applyPredictions(probabilities, count, inserted, sourceWords)
        }

        // The production path makes a final prediction only after sentence-ending punctuation.
        val sentenceEnd = case.input.trimEnd().lastOrNull() in listOf('.', '!', '?', '…')
        if (sentenceEnd) {
            val probabilities = model.predict(normalized, inserted, other, true)
            applyPredictions(probabilities, sourceWords.size, inserted, sourceWords)
        }

        val counts = Counts(total = 1)
        for (gap in 1 until sourceWords.size) {
            val wanted = expectedWords[gap].comma
            val got = inserted[gap]
            when {
                wanted && got -> counts.tp++
                !wanted && got -> counts.fp++
                wanted && !got -> counts.fn++
                else -> counts.tn++
            }
        }
        if ((1 until sourceWords.size).all { expectedWords[it].comma == inserted[it] }) counts.exact = 1
        if (counts.fp == 0 && counts.fn == 0) return counts to null

        val output = StringBuilder(case.input)
        for (gap in inserted.indices.reversed()) {
            if (gap > 0 && inserted[gap]) output.insert(sourceWords[gap].start, ',')
        }
        return counts to "[${case.category}] input=${case.input} | expected=${case.expected} | model=$output | FP=${counts.fp} FN=${counts.fn}"
    }

    private fun applyPredictions(
        probabilities: Array<FloatArray>,
        count: Int,
        inserted: BooleanArray,
        words: List<RussianCommaAutocorrect.Word>
    ) {
        val newest = probabilities.size - 1
        for (gap in max(1, newest - (CommaModel.LAGS - 1)) until count) {
            if (inserted[gap] || words[gap].comma || words[gap].other) continue
            if (RussianCommaAutocorrect.wantsComma(probabilities, model.thresholds, gap, 0f)) {
                inserted[gap] = true
            }
        }
    }

    private fun add(target: Counts, source: Counts) {
        target.tp += source.tp; target.fp += source.fp
        target.fn += source.fn; target.tn += source.tn
        target.exact += source.exact; target.total += source.total
    }

    private fun format(c: Counts): String {
        val precision = c.tp.toDouble() / (c.tp + c.fp).coerceAtLeast(1)
        val recall = c.tp.toDouble() / (c.tp + c.fn).coerceAtLeast(1)
        val f1 = if (precision + recall == 0.0) 0.0 else 2 * precision * recall / (precision + recall)
        return "P=${"%.3f".format(Locale.ROOT, precision)} " +
            "R=${"%.3f".format(Locale.ROOT, recall)} " +
            "F1=${"%.3f".format(Locale.ROOT, f1)} " +
            "exact=${c.exact}/${c.total} TP=${c.tp} FP=${c.fp} FN=${c.fn} TN=${c.tn}"
    }
}
