# Experimental training and comparison log

> AI-assisted research notes. This file records experiments, not a production-quality claim. Review the methods and code before adopting any result.

## Scope and reproducibility

All model comparisons below were run locally on 2026-12-29 using the extracted model binaries and the Python inference simulator in the working environment. The simulator follows the model's rolling three-word prediction logic, but it is not an Android device test and does not measure real typing latency.

The hand-authored diagnostic corpus contains 156 sentences:
- 108 general punctuation examples;
- 30 longer structural stress examples;
- 18 examples derived from text supplied in the conversation.

The examples require punctuation-only differences between input and reference. They are useful for regression checks, but they are not a representative random-text benchmark and have not been independently reviewed by a panel of linguists.

## Model comparison

| Corpus | Claude older model F1 | Claude larger model F1 | Exact sentences, older / larger |
|---|---:|---:|---:|
| 108 general examples | 94.19% | 94.19% | 98 / 98 |
| 30 complex stress examples | 86.54% | 92.45% | 20 / 25 |
| 18 conversation examples | 96.97% | 95.38% | 16 / 16 |
| Combined 156 examples | 92.40% | 93.88% | 134 / 139 |

Combined counts:
- Older model: TP=158, FP=6, FN=20.
- Larger model: TP=161, FP=4, FN=17.

The larger model is ahead by 1.48 F1 percentage points on this diagnostic set. It is not better in every subgroup: the older model performed better on the 18 conversation examples. These figures must not be presented as performance on arbitrary real-world Russian text.

A separate 50-sentence synthetic grammar holdout gave F1=90.16% for the older model and 89.58% for the larger model. Both had zero false positives in that small sample. This result reinforces that model ranking depends on the text distribution.

## Fine-tuning experiments

The larger H512/M512 model was used as the starting checkpoint. PyTorch fine-tuning experiments used the synthetic chat phrase generator supplied in the retraining archive and additional grammar-pattern examples. Diagnostic evaluation corpora were excluded from the generated training samples.

- Experiment 1: 3,755 usable synthetic examples (3,379 train / 376 dev), one epoch, full-network fine-tuning. The resulting quantized model made no prediction changes on the 156 diagnostic examples.
- Experiment 2: 4,709 usable examples (4,238 train / 471 dev), one epoch, full-network fine-tuning with additional complex templates. It added one false positive on the 30-example stress corpus and reduced F1 from 92.45% to 91.59%. Rejected.
- Experiment 3: same data, output-head-only fine-tuning. Predictions on the 156 diagnostic examples were unchanged.

No fine-tuned weights are included in this branch or the Android APK. The experiments do not establish an improvement, so none of these candidates should replace the current model.

The archive's `final.npz` is not a drop-in checkpoint for the current APK: it has H192/M192 and a 36,000-row word embedding, while the larger APK uses H512/M512 and a 50,000-entry word vocabulary. Its vocabulary mapping is also absent from the archive. Do not copy those weights into the current asset.

## Public corpus assessment

The SAGE documentation describes RUSpellRU and MultidomainGold as Russian datasets with two-stage manual annotation; punctuation is described as being marked according to Russian punctuation rules. The benchmark is published under MIT according to its dataset documentation:
- https://github.com/ai-forever/sage
- https://huggingface.co/datasets/ai-forever/spellcheck_punctuation_benchmark

The small `data/example_data/RUSpellRU` source/correction text pair in the SAGE GitHub repository was inspected. Its correction side strips punctuation from many examples, so it is unsuitable as a comma gold corpus and was not used for training. The actual benchmark JSON files need to be acquired and filtered separately. No benchmark test data has been used to train these candidates.

## Parser and security checks

The hardened Java parser was compiled and exercised locally against the actual 5,704,023-byte larger-model asset and a fine-tuned candidate asset.

- The original asset loaded successfully.
- NaN threshold: rejected.
- Trailing byte: rejected.
- Truncated file: rejected.
- Malformed UTF-8 vocabulary: rejected.
- Zero matrix scale: rejected.

The current model's vocabulary entries are within the new bounds, and its total matrix element count is below the configured 6,000,000-element ceiling.

No Android manifest permissions or model assets were changed by these experiments. The two modified GitHub Actions workflows now explicitly request `contents: read`. No workflow run has yet validated the branch changes; do not treat them as CI-passing.

## Next steps

1. Obtain the actual SAGE benchmark JSON files and filter examples where only punctuation differs.
2. Keep a human-reviewed, held-out test split completely separate from training.
3. Add broader conversational, technical, nested-clause, and negative examples with reviewed gold punctuation.
4. Compare the older, larger, and any newly trained candidate using the same evaluator and report precision, recall, F1, exact-sentence accuracy, and per-category errors.
5. Run the Android unit tests and device tests for insertion, deletion, latency, and repeated insertion before considering any candidate for release.
