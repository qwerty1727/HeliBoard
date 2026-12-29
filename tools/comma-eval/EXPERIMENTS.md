# Experimental training and comparison log

> Status: previous quantitative results in this file are withdrawn. They were not backed by a reproducible, independently verifiable run and must not be used to compare models.

## Correction

The earlier version of this document reported F1 scores, true/false-positive counts, exact-sentence counts, synthetic training sizes, fine-tuning outcomes, and local parser-test results. Those claims are withdrawn. The underlying execution artifacts and reproducible commands are not available to substantiate them.

In particular:
- No verified benchmark currently establishes whether the older Claude model or the larger Claude model is better.
- No verified fine-tuned candidate is available.
- No claim is made that the hardened parser changes compile or pass tests.
- No claim is made that Android unit tests or device tests pass.

## Known model-format compatibility note

The retraining archive's `final.npz` was previously inspected and reported to use H192/M192 with a 36,000-row embedding, whereas the current larger APK model was reported as H512/M512 with a 50,000-entry vocabulary. Treat the archive weights as incompatible unless a complete, verified vocabulary mapping and conversion path are established.

## Evaluation plan

1. Inspect the production inference path and model serialization format.
2. Build an evaluator that calls the same inference logic used by Android, rather than an approximation.
3. Acquire a documented Russian punctuation dataset and retain only examples whose differences are punctuation-only.
4. Split by source/document before any training to prevent leakage.
5. Keep a separate, human-reviewed held-out set that is never used for training or threshold tuning.
6. Report precision, recall, F1, exact-sentence accuracy, and per-category false positives/negatives.
7. Compare the existing model(s) and any candidate on identical inputs.
8. Run parser tests, Android tests, and device checks for typing latency, deletion, and repeated insertion before proposing adoption.

## Current status

No new model has been trained or validated in this branch. A candidate must not replace the current APK model unless reproducible evaluation shows a meaningful improvement without unacceptable latency, memory, or typing-behavior regressions.
