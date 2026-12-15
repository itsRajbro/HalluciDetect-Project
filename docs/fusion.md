# SE + SEP fusion: method and reproduction

This is the canonical document for the project's late-fusion method: what is combined, how it is fitted and evaluated, how to reproduce the saved run, and what the results do and do not establish. It consolidates the earlier analysis plan, runbook, and fusion handoff. The protocol was originally recorded before the fusion evaluation; this consolidated reference describes the implementation and saved outcomes and should not be treated as a new preregistration.

## Summary

The primary fusion combines candidate-aware Semantic Entropy (SE) with the Semantic Entropy Probe (SEP) using L2-regularized logistic regression. The model learns the combination on validation data only. The main saved run selected `C = 10` by five-fold cross-validation grouped by question pair. It also records an unfitted equal-weight average as a simple comparison baseline.

The result is **inconclusive against SEP**: fusion's paired AUROC confidence interval includes zero on both the full test set and the length-controlled subset. It improves over the equal-weight average in paired AUROC comparisons. Because SE requires additional generated answers and semantic clustering, this evaluation does not establish that fusion is operationally preferable to SEP.

## Dataset and inputs

The run uses the frozen HaluEval QA split:

| Split | Samples | Question pairs |
|---|---:|---:|
| Train | 15,998 | 7,999 |
| Validation | 2,002 | 1,001 |
| Test | 2,000 | 1,000 |

The fusion fit uses validation scores and labels. Test scores are passed through the frozen fit; test labels are used only afterward for evaluation. Label `1` means hallucinated; all input scores must be oriented so higher means greater hallucination risk.

The primary inputs in the saved run are:

| Input | Saved score source | Input transform | Role |
|---|---|---|---|
| Candidate-aware SE | `outputs/detectors/se_candidate/nli/validation_validation_anchor_v1.jsonl` and `test_full_anchor_v1.jsonl` | None | Sample-based mismatch between the supplied answer and semantic clusters of generated answers |
| SEP | `results/detector_runs/sep/mean_answer_layer_16/validation.jsonl` and `test.jsonl` | Logit | Supervised hidden-state probe score |

The candidate-aware SE run generates 10 answers per prompt with the configured Llama checkpoint. It clusters generated answers using a pinned `facebook/bart-large-mnli` equivalence model (revision `d7645e127eaf1aefc7862fd59a17a5aa8558b8ce`) and the project's short-answer anchoring matcher. The candidate answer is added to find its cluster but excluded from the generated-cluster probability calculation. Its score is `1 - probability mass of its cluster`; if it does not match any generated cluster, its mismatch score is 1. The matcher is heuristic, not a fact checker.

SEP uses a saved logistic-regression probe over the 3,072-dimensional mean of answer-token hidden states from Llama layer 16. The frozen base Llama model is not fine-tuned for this probe. Its reported score is the probe's class-1 (hallucinated) score; its validation-selected threshold is approximately `0.985456`.

SEP scores are probabilities and cluster near 0 and 1, so the saved fusion transforms them using `logit(clip(p, 1e-12, 1 - 1e-12))` before standardization. SE scores are used on their original scale. The primary saved fusion does not add answer length.

Before fitting, the runner validates each input's schema, split, coverage, validation/test metadata consistency, and compatible `config_hash` and `prompt_version`. It aligns records by `sample_id`. The normal run requires full coverage of both official splits. The optional partial-coverage mode fits and evaluates only the IDs covered by every input, requires at least 100 validation question pairs by default, and reports coverage; claims are limited to those covered samples.

## How fusion is fitted

For each input feature, the runner calculates its mean and standard deviation on validation and uses those same values for validation and test. A zero-variance validation input is rejected. The standardized score vector is then fitted with scikit-learn logistic regression using L2 regularization:

```text
fusion margin = intercept + sum(weight_i * standardized_input_i)
```

The fitting sequence is:

1. Divide validation question pairs into five deterministic folds (`seed = 0`); both answers for a question stay in the same fold.
2. For each `C` in `{0.01, 0.1, 1, 10, 100}`, fit on four folds and predict the held-out fold, repeating until all validation examples have out-of-fold predictions.
3. Select `C` with the lowest pooled out-of-fold log-loss. The saved run selected `C = 10`.
4. Select the classification threshold by Youden's J on the selected model's out-of-fold validation decision scores.
5. Fit a final logistic model on all validation samples at the selected `C`; use it to score the test inputs. Keep the out-of-fold validation scores and the final test scores in the standard detector-run schema.

The validation standardization statistics are calculated once across the full validation set before the CV folds are created, matching the implementation. A stricter nested-CV analysis could fit scaling inside each fold; that was not done for this saved run. Learned negative weights, if any, are reported as fitted and are never clipped.

The equal-weight comparator averages the standardized input features without fitting weights. Its own threshold is selected on validation data. It tests whether learned coefficients help beyond a simple average; it is not a third trained detector.

For the saved fit, validation means/standard deviations were SE `0.796753 / 0.316519` and logit-SEP `0.309647 / 17.328890`. The standardized coefficients were SE `+0.714500`, SEP `+8.246454`, and intercept `-0.254326`. The Youden threshold on the fusion decision margin was `1.754416`.

| C | Out-of-fold validation log-loss |
|---:|---:|
| 0.01 | 0.166324 |
| 0.1 | 0.053165 |
| 1 | 0.026308 |
| 10 | 0.023310 |
| 100 | 0.023693 |

### Additional analyses supported by the runner

- `--add-length` adds `log(max(answer_length_chars, 1))` as a feature. This is a secondary sensitivity analysis, not part of the saved primary model.
- Global SE can be supplied as a secondary input. Because it assigns the same value to both answers for a question, it cannot distinguish those two answers in pair-level accuracy.
- `--allow-partial` enables aligned-subset analysis when an input does not cover the full split. The report records sample coverage and skips full-test pair-level metrics when the subset has incomplete question pairs.
- `--allow-mixed-provenance` permits differing input configuration hashes or prompt versions only when explicitly requested; it emits a warning and records the input metadata.

## Evaluation and decision rule

After the fusion parameters and threshold are fixed, the analysis reports AUROC, accuracy, F1, pair accuracy on the full test, and matched accuracy on the length-controlled subset. It uses 5,000 bootstrap resamples with seed 0, resampling original question pairs for the full test and constructed length-match groups for the controlled set. Paired bootstrap differences compare the hybrid with each component and with the equal-weight average. The runner also reports error overlap, an oracle ceiling diagnostic, validation input diagnostics, and the input cost metadata.

The primary comparison is on the 274-sample length-controlled subset (137 matched groups). Fusion is considered to improve over its inputs only if the paired 95% AUROC-difference intervals for **both** fusion-minus-SE and fusion-minus-SEP are strictly above zero. An interval that includes zero is called **inconclusive**; it does not demonstrate equality or prove there is no possible benefit.

## Saved findings

The saved run is `results/fusion/se-sep.json`. The table below records its estimates; AUROC intervals are 95% bootstrap confidence intervals. Thresholded accuracies use validation-selected thresholds.

| Method | Test AUROC (95% CI) | Test accuracy | Test pair accuracy | Controlled AUROC (95% CI) | Controlled accuracy | Match accuracy |
|---|---:|---:|---:|---:|---:|---:|
| SE | 0.8583 [0.8429, 0.8736] | 0.8605 | 0.8525 | 0.7512 [0.7016, 0.7983] | 0.7518 | 0.7445 |
| SEP | 0.9996 [0.9989, 1.0000] | 0.9890 | 1.0000 | 0.9947 [0.9863, 0.9995] | 0.9599 | 1.0000 |
| Learned SE + SEP | 0.9996 [0.9990, 0.9999] | 0.9895 | 1.0000 | 0.9946 [0.9871, 0.9994] | 0.9635 | 1.0000 |
| Standardized equal-weight average | 0.9821 [0.9760, 0.9880] | 0.9710 | 0.9830 | 0.9769 [0.9533, 0.9941] | 0.9672 | 0.9708 |

Paired AUROC differences (fusion minus comparator):

| Comparator | Full test difference (95% CI) | Controlled difference (95% CI) | Interpretation |
|---|---:|---:|---|
| SE | +0.14124 [0.12600, 0.15660] | +0.24343 [0.19676, 0.29266] | Fusion is higher in these paired comparisons. |
| SEP | +0.00002 [-0.00015, 0.00023] | -0.00011 [-0.00234, 0.00181] | Both intervals include zero; no clear AUROC improvement over SEP was established. |
| Equal-weight average | +0.01749 [0.01164, 0.02357] | +0.01774 [0.00224, 0.03943] | Both intervals are above zero. |

The official test set has a strong answer-length association with its labels. In a separate saved comparison, the character-length-only baseline has AUROC 0.9665 on the full test and 0.5097 [0.5047, 0.5177] on the length-controlled subset. This is why full-test performance should not be read without the controlled evaluation.

## Limitations and interpretation

- The controlled subset contains only 137 constructed matched groups, so differences are less precisely estimated than on the full test.
- SEP is a label-supervised hidden-state classifier, not a purely unsupervised uncertainty measure. Its very high scores may reflect dataset-specific patterns and should be checked on new data.
- SE depends on sampled generations and an NLI-based heuristic for semantic equivalence; the matcher may merge non-equivalent answers or split paraphrases.
- Exact-match audits found repeated answer and knowledge strings across splits, although question and pair IDs do not overlap. Filtered SEP scores remain high, but these audits do not rule out near-duplicate or source-level leakage.
- The saved SE files use an `anchor_v1` filename, while the threshold artifact calls the detector `nli_short_answer_anchor_experimental`; validation metadata was reconstructed. Confirm this historical variant-to-matcher mapping before publication-level provenance claims.
- A threshold selected on HaluEval validation may not transfer to user prompts, other models, or prompts without supporting knowledge. Scores are risk signals and are not guaranteed calibrated probabilities.
- Fusion inherits both inputs' inference costs. SE generation is substantially more expensive than scoring cached SEP feature vectors; the recorded SEP timing excludes Llama loading and hidden-state extraction, so it is not an end-to-end cost comparison.
- The recorded SE test run used 20,000 generations and reported 53,269 seconds of runtime, 403,825 generated tokens, and 4,283.76 MB peak GPU memory. These are run metadata from one hardware/setup; they should not be presented as universal latency figures.
- These findings describe one dataset, one model configuration, and one prompt/evaluation protocol. They do not establish deployment performance or generalization to other domains or languages.

## Reproduce the saved analysis

Run these commands from the repository root in the project environment. The processed HaluEval splits, length-controlled file, and saved input runs must exist at the paths above. For model versions and the broader environment, see the root README.

### 1. Inspect the fit without writing outputs

```powershell
python -m experiments.run_fusion --dry-run `
  --input se outputs/detectors/se_candidate/nli/validation_validation_anchor_v1.jsonl outputs/detectors/se_candidate/nli/test_full_anchor_v1.jsonl `
  --input sep results/detector_runs/sep/mean_answer_layer_16/validation.jsonl results/detector_runs/sep/mean_answer_layer_16/test.jsonl `
  --logit sep
```

The dry run checks input coverage and provenance, fits on validation, and prints selected weights and validation diagnostics. It writes no fusion runs and does not use test labels.

### 2. Fit, score, and evaluate the fusion

```powershell
python -m experiments.run_fusion --n-boot 5000 --seed 0 --out results/fusion/se-sep.json `
  --input se outputs/detectors/se_candidate/nli/validation_validation_anchor_v1.jsonl outputs/detectors/se_candidate/nli/test_full_anchor_v1.jsonl `
  --input sep results/detector_runs/sep/mean_answer_layer_16/validation.jsonl results/detector_runs/sep/mean_answer_layer_16/test.jsonl `
  --logit sep
```

This writes `outputs/detectors/hybrid/se-sep-lr/{validation,test}.jsonl` and `se-sep-avg/{validation,test}.jsonl`, plus metadata, and updates the JSON analysis at `results/fusion/se-sep.json`. It overwrites outputs at those paths. Inspect `git diff` before keeping regenerated artifacts.

### 3. Compare with the saved detector runs (optional)

```powershell
python -m experiments.compare_detectors length_only/chars transformer/distilroberta-base_a transformer/distilroberta-base_qak sep/mean_answer_layer_16 hybrid/se-sep-lr hybrid/se-sep-avg --n-boot 5000
```

The comparison runner searches `results/detector_runs/` and then `outputs/detectors/`. It requires the local data splits and saved run records.

## Code map

- `src/detectors/fusion/fusion.py` — input validation, transforms, standardization, grouped CV, fitting, outputs, and paired analysis.
- `experiments/run_fusion.py` — command-line entry point and report formatting.
- `experiments/compare_detectors.py` — comparison with baseline and saved detector runs.
- `tests/test_fusion.py` — fusion behavior and no-test-label fitting safeguards.
- `results/fusion/se-sep.json` — saved parameters, metrics, confidence intervals, and paired differences.
