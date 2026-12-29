# Russian comma-model evaluation

This is an experimental, AI-assisted evaluation scaffold. It does not change the Android runtime or model weights. Review the corpus and test code before using it as a contribution.

## Diagnostic corpora

The benchmark combines two small, explicitly diagnostic sets:

- `cases.tsv`: 74 short examples covering introductory phrases, subordinate clauses, enumerations, conversational text, technical text, decimals, and negative cases.
- `complex-stress.tsv`: 30 longer and structurally harder examples, including nested subordinate clauses, parenthetical phrases, conjunctions, lists, and contrastive constructions.
- `user-sample.tsv`: 18 anonymized punctuation-only samples based on text supplied in the conversation, including introductory phrases, subordinate clauses, lists, and decimals.

Both sets were drafted with AI assistance and checked against Russian punctuation references. They have **not** been independently reviewed by a human linguist or a panel of native speakers. They are not a representative estimate of real-world quality and must not be used as the sole model-selection criterion.

Reference rules used during the rule check:
- [Gramota.ru: introductory words and phrases](https://gramota.ru/biblioteka/spravochniki/pravila-russkoy-orfografii-i-punktuatsii/znaki-prepinaniya-pri-vvodnykh-slovakh-sochetaniyakh-slov-i-predlozheniyakh)
- [Gramota.ru: punctuation between homogeneous sentence members](https://gramota.ru/biblioteka/spravochniki/pravila-russkoy-orfografii-i-punktuatsii/znaki-prepinaniya-pri-odnorodnykh-chlenakh-predlozheniya)
- [Rosenthal: punctuation in compound sentences](https://old-rozental.ru/punctuatio.php?sid=132)

## Human-written Russian data

For broader validation, use the test splits of the public [SAGE Russian Spellcheck/Punctuation Benchmark](https://huggingface.co/datasets/ai-forever/spellcheck_punctuation_benchmark). RUSpellRU contains manually annotated social-network and internet-blog texts originally collected from LiveJournal. MultidomainGold covers several domains.

These datasets include spelling and punctuation edits. Do not feed every pair to a comma-only model: first filter to examples where wording is unchanged and only punctuation differs. The checked-in diagnostic sets above are not a substitute for this human-written test data.

Download the relevant JSONL files, then run:

```bash
python3 tools/comma-eval/filter_punctuation_only.py \
  /path/to/RUSpellRU/test.json \
  /path/to/MultidomainGold/test.json \
  --output /tmp/comma-human-test.tsv
```

The filter preserves decimal commas such as `12,5`, removes sentence commas from model input, retains final sentence punctuation as context, and rejects multi-sentence or overlong records. Inspect output before treating it as gold data; punctuation may be context-dependent.

## Running the benchmark

Run `CommaModelBenchmarkTest` in the app module. It loads the packaged model and all three diagnostic corpora, simulates the model's rolling three-word prediction window, and reports precision, recall, F1, exact-sentence accuracy, and mismatches by category. It is diagnostic rather than a brittle pass/fail quality gate.

An optional human-written TSV can be added with environment variable `COMMA_EVAL_TSV`. The test exercises `CommaModel` and the production threshold decision, not Android editor callbacks or actual text replacement. End-to-end typing, deletion, and latency still require device testing.

Keep model-only predictions, actual insertion behavior, and typing/deletion latency as separate measurements. Do not tune thresholds or fine-tune on the diagnostic sets. Keep train, development and test splits separate to avoid leakage.

## Provenance

- Dataset reference: [ai-forever/spellcheck_punctuation_benchmark](https://huggingface.co/datasets/ai-forever/spellcheck_punctuation_benchmark)
- Documentation and evaluation code: [ai-forever/sage](https://github.com/ai-forever/sage)
- Evaluation scaffold and diagnostic examples in this branch: AI-assisted; human review required before merging.
