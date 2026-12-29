# Russian comma-model evaluation

This is an experimental, AI-assisted evaluation scaffold. It does not change the Android runtime or model weights. Review the corpus and code before using it as a contribution.

## Diagnostic corpus

`app/src/test/resources/comma-eval/cases.tsv` contains 74 manually authored Russian examples covering introductory phrases, subordinate clauses, enumerations, conversational text, technical text, decimals, and negative cases where no comma is required. It is a small diagnostic set, not a representative estimate of real-world quality and not a standalone model-selection criterion.

## Human-written Russian data

For broader validation, use the test splits of the public [SAGE Russian Spellcheck/Punctuation Benchmark](https://huggingface.co/datasets/ai-forever/spellcheck_punctuation_benchmark). RUSpellRU contains manually annotated social-network and internet-blog texts originally collected from LiveJournal. MultidomainGold covers several domains. The SAGE dataset documentation states that its datasets are published under the MIT License. Cite the benchmark authors when using the data.

These datasets include spelling and punctuation edits. Do not feed every pair to a comma-only model: first filter to examples where wording is unchanged and only punctuation differs.

Download the relevant JSONL files, then run:

```bash
python3 tools/comma-eval/filter_punctuation_only.py \
  /path/to/RUSpellRU/test.json \
  /path/to/MultidomainGold/test.json \
  --output /tmp/comma-human-test.tsv
```

The filter preserves decimal commas such as `12,5`, removes sentence commas from model input, retains final sentence punctuation as context, and rejects multi-sentence or overlong records. Inspect output before treating it as gold data; punctuation may be context-dependent.

## Running the benchmark

Run `CommaModelBenchmarkTest` in the app module. It loads the packaged model and reports precision, recall, F1, exact-sentence accuracy, and mismatches by category. It is diagnostic rather than a brittle pass/fail quality gate.

An optional human-written TSV can be added with environment variable `COMMA_EVAL_TSV`. The test exercises the model and threshold decision, not Android editor callbacks or actual text replacement. End-to-end typing, deletion, and latency still require device testing.

Keep model-only predictions, actual insertion behavior, and typing/deletion latency as separate measurements. Do not tune thresholds or fine-tune on the diagnostic set. Keep train, development, and test splits separate to avoid leakage.

## Provenance

- Dataset: [ai-forever/spellcheck_punctuation_benchmark](https://huggingface.co/datasets/ai-forever/spellcheck_punctuation_benchmark)
- Documentation and evaluation code: [ai-forever/sage](https://github.com/ai-forever/sage)
- Evaluation scaffold in this branch: AI-assisted; human review required before merging.
