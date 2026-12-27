# HalluciDetect

HalluciDetect is a completed research implementation for comparing signals that may indicate hallucinations in large language model answers. It includes a Streamlit interface for interactive analysis, dataset and evaluation utilities, three detector approaches (Semantic Entropy, a Semantic Entropy Probe, and their learned fusion), baselines, saved benchmark results, and reproducibility notes.

**Live interface:** [hallucidetect-project.streamlit.app](https://hallucidetect-project.streamlit.app/)

> **Interpretation:** detector outputs are research risk signals. They do not verify claims against the world and should not be used as proof that an answer is true or false.

## What the app does

The Streamlit app has Home, Analyze, and About pages. On Analyze, a user enters a question and model answer and selects one method. The interactive app uses a question-only prompt; the benchmark used supporting knowledge as context.

- **SEP:** runs the saved supervised probe on Llama hidden states.
- **SE:** samples multiple answers, groups semantically similar answers with a natural language inference (NLI) model, and scores the supplied answer against those clusters.
- **Fusion:** combines the saved SE candidate-mismatch score and SEP score with a validation-fitted logistic model.

The result includes the method-specific scores, the saved validation threshold classification where applicable, timing, and technical metadata. The app does not train models when it starts. Model loading is cached for reuse within a running Streamlit process.

### Runtime requirements for interactive inference

The current inference implementation uses the gated `meta-llama/Llama-3.2-3B-Instruct` checkpoint in 4-bit NF4 mode and is configured for an NVIDIA CUDA device. The Semantic Entropy method also downloads the pinned `facebook/bart-large-mnli` checkpoint. A Hugging Face account with access to the gated Llama repository and an `HF_TOKEN` are needed when the checkpoint is not already cached.

The app interface is deployed on Streamlit Community Cloud. That deployment platform does not provide the CUDA runtime required by the current inference implementation, so a visible website does not by itself mean model-backed analysis is available there. Run inference on a compatible GPU host or connect the app to a separately hosted GPU inference API to enable the Analyze feature in production. The current code calls its inference service in-process; a remote inference API has not been implemented.

For Streamlit Community Cloud, store the token in the app's **Settings → Secrets** as a root-level secret (for example, `HF_TOKEN = "hf_…"`). Do not commit a token, `.env`, or `.streamlit/secrets.toml` to Git. The model must also be accessible from the deployed runtime. Community Cloud dependency and runtime limits are documented in the [Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud).

## Research setup

### Dataset

The project uses the English QA task from [HaluEval](https://huggingface.co/datasets/pminervini/HaluEval). Each question has a factual answer and a hallucinated answer. The frozen pair-level split contains **20,000 labeled samples (10,000 question pairs)**:

| Split | Samples | Question pairs | Use |
|---|---:|---:|---|
| Train | 15,998 | 7,999 | Train supervised detectors |
| Validation | 2,002 | 1,001 | Select model settings, fit fusion, select thresholds |
| Test | 2,000 | 1,000 | Held-out evaluation |

Labels follow `0 = factual` and `1 = hallucinated`; all detector scores are oriented so higher means greater hallucination risk. `data/split_manifest.json` records the official split. The processed split data are local/ignored artifacts and are not included in this repository; obtain the HaluEval source and run the documented preprocessing and split pipeline to recreate them.

A secondary **length-controlled test subset** contains 274 samples (137 factual/hallucinated matched pairs). Matching uses answer character length within one character. It is a useful stress test for length effects, but is much smaller than the full test set.

### Detectors and baselines

| Method | Implementation |
|---|---|
| Semantic Entropy (SE) | Generates 10 candidate answers per prompt, clusters equivalent answers using a pinned NLI model, and calculates question uncertainty and a separate candidate-answer mismatch score. |
| Semantic Entropy Probe (SEP) | A supervised logistic probe over mean answer-token hidden states from layer 16 of the frozen Llama 3.2 3B Instruct model. The probe's threshold is selected on validation data. |
| SE + SEP fusion | L2-regularized logistic regression on the SE candidate score and SEP logit. Standardization and fitting use validation data; C is selected by five-fold, pair-grouped cross-validation; the decision threshold is selected from out-of-fold validation scores. The saved run selected `C = 10`. |
| Equal-weight average | Unfitted score-combination reference for the fusion analysis. |
| Length-only baseline | Uses answer character length to quantify dataset length bias. |
| Transformer baselines | Supervised text classifiers are implemented and their saved runs are in `results/detector_runs/transformer/`. |

The saved fusion model and evaluation are in `results/fusion/se-sep.json`. The single detailed description of the method and reproduction steps is `docs/fusion.md`.

## Evaluation results

The table reports saved estimates from the 5,000-resample fusion evaluation. AUROC confidence intervals are 95% bootstrap intervals; pair accuracy compares the factual/hallucinated answers associated with each original question. For the length-controlled subset, “matched accuracy” evaluates the 137 constructed length-matched pairs.

| Detector | Full-test AUROC (95% CI) | Accuracy | Pair accuracy | Length-controlled AUROC (95% CI) | Accuracy | Matched accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Length-only | 0.9665 | 0.9345 | 0.9705 | 0.5097 [0.5047, 0.5177] | 0.5219 | 0.5876 |
| Candidate-aware SE | 0.8583 [0.8429, 0.8736] | 0.8605 | 0.8525 | 0.7512 [0.7016, 0.7983] | 0.7518 | 0.7445 |
| SEP | 0.9996 [0.9989, 1.0000] | 0.9890 | 1.0000 | 0.9947 [0.9863, 0.9995] | 0.9599 | 1.0000 |
| Learned SE + SEP fusion | 0.9996 [0.9990, 0.9999] | 0.9895 | 1.0000 | 0.9946 [0.9871, 0.9994] | 0.9635 | 1.0000 |
| Equal-weight average | 0.9821 [0.9760, 0.9880] | 0.9710 | 0.9830 | 0.9769 [0.9533, 0.9941] | 0.9672 | 0.9708 |

**Finding:** learned fusion outperforms SE and the equal-weight average in these saved comparisons, but does **not** show a statistically clear AUROC improvement over SEP. On the length-controlled set the paired AUROC difference for fusion minus SEP is `-0.00011`, with a 95% interval from `-0.00234` to `0.00181`; the pre-specified verdict is **inconclusive**. Fusion also incurs the generation and NLI costs of SE in addition to SEP inference.

The length-only baseline falls from 0.9665 full-test AUROC to about 0.51 on the length-controlled subset. This large change shows why full-test results alone can overstate detector quality on this dataset.

The comparison figure used by the app's Results page can be regenerated with `python -m experiments.plot_model_aurocs`; the output is `results/figures/auroc_all_models.png`.

Accuracy and thresholds depend on the selected operating point. A displayed score is not necessarily calibrated as a real-world probability. The app's question-only prompt differs from the knowledge-conditioned benchmark, so validation thresholds may not transfer to interactive inputs.

## Limitations and future work

- **Dataset scope:** results cover one English QA benchmark and one frozen split. They do not establish generalization to other subjects, answer styles, model families, languages, or tasks.
- **Potential data overlap:** the exact-match audit found repeated answer and knowledge strings across splits, despite no repeated question IDs/pairs. SEP remains high on a filtered subset, but near-duplicate and source-level leakage analyses should be completed before broad claims.
- **Length and label artifacts:** hallucinated answers have different length/form patterns in the full dataset. The length-controlled subset helps measure this effect but contains only 137 matched pairs.
- **Method interpretation:** SEP is label-supervised, not a purely unsupervised uncertainty estimate. SE depends on sampled generations and heuristic semantic-equivalence decisions from NLI.
- **Threshold transfer:** thresholds were selected on the benchmark validation split and may not be calibrated for user-entered prompts, missing knowledge, or production traffic.
- **Deployment:** the public Streamlit interface and CUDA model runtime have different hosting needs. A GPU-backed inference service, remote API integration, and deployment monitoring are future engineering work.
- **Cost and usefulness:** SEP is already very strong on this benchmark; no clear AUROC gain from fusion over SEP was established, while fusion requires additional SE generation and NLI inference.

Recommended next work is to finish near-duplicate/leakage review, evaluate on additional datasets and model families, assess score calibration and human review utility, measure end-to-end cost/latency, and then connect the public app to a GPU-backed inference service. Hindi and Hinglish evaluation are possible extensions, not current supported capabilities.

## Repository structure

```text
streamlit_app.py                 Streamlit user interface
src/application/inference.py     Interactive SE, SEP, and fusion inference
src/application/streamlit.css    App styling
src/common/                      Configuration, data, model, prompt, and evaluation utilities
src/detectors/                   SE, SEP, fusion, and baseline implementations
src/data/                        Download, preprocessing, split, and EDA scripts
experiments/                     Training, scoring, evaluation, and plotting entry points
scripts/                         Smoke checks and saved-run helpers
tests/                           Unit and regression tests
data/split_manifest.json         Frozen split manifest
outputs/                         Saved detector artifacts and score records
results/                         Evaluation records, summaries, and figures
docs/                             Method, dataset, and handoff documentation
```

Large/raw/processed data and most generated outputs may be ignored by Git. The interactive app requires the saved SEP probe/config, SE validation threshold, and fusion fit files referenced by `src/application/inference.py`; check that they are present in any deployment checkout.

## Local setup

The benchmark environment used Python 3.11, PyTorch 2.6.0 with CUDA 12.4, and an NVIDIA GPU. On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

Set `HF_TOKEN` in the shell or your local secret manager after accepting the gated Llama model terms on Hugging Face:

```powershell
$env:HF_TOKEN = "hf_your_token"
```

Then start the UI:

```powershell
streamlit run streamlit_app.py
```

### Keep the Streamlit Community Cloud UI and use a local GPU for inference

Streamlit Community Cloud does not share your computer's GPU. To keep the deployed UI on
Community Cloud without changing the trained model or detectors, run the authenticated
inference bridge on the GPU computer and let the deployed UI call it. The computer, model
process, and tunnel must stay online while the deployed UI is used.

In PowerShell, activate the project environment, set a random API token for this session,
and start the bridge:

```powershell
.\.venv\Scripts\Activate.ps1
$env:INFERENCE_API_TOKEN = (& python -c "import secrets; print(secrets.token_urlsafe(32))").Trim()
$env:INFERENCE_API_TOKEN
python -m src.application.inference_api
```

Copy the printed token into the deployed app's **Settings → Secrets**. In a second PowerShell
window, create a tunnel to the bridge (port 8502):

```powershell
& "$env:USERPROFILE\Downloads\cloudflared-windows-amd64.exe" tunnel --url http://127.0.0.1:8502
```

In the Streamlit app's **Settings → Secrets**, set these root-level values, using the URL
printed by `cloudflared` and the same API token:

```toml
INFERENCE_API_URL = "https://your-tunnel.trycloudflare.com"
INFERENCE_API_TOKEN = "paste-the-generated-token-here"
```

Do not add the token to Git. Quick Tunnel URLs change when restarted, so update
`INFERENCE_API_URL` in the app secrets after starting a new tunnel. The tunnel has no email
PIN because the deployed app's server-to-server API request cannot complete an interactive
email challenge; the API requires the bearer token instead. Push the updated app code to the
GitHub branch connected to Streamlit Community Cloud so it redeploys.

To install test and notebook tools as well:

```powershell
python -m pip install -r requirements-dev.txt
```

Raw/processed dataset files and detector artifacts are not regenerated by opening the app. Reproducing the research pipeline requires downloading/preparing HaluEval and following the source scripts and experiment documentation.

## Development and reproducibility

Run the unit/regression suite with:

```powershell
python -m pytest tests -q
```

No current test count is claimed here; run the suite on the checkout you intend to release. Keep the frozen split and score direction (`higher = more hallucination risk`) consistent. Fit model settings, fusion weights, and thresholds on training/validation data only; reserve the test set for final evaluation. The fusion method is documented in `docs/fusion.md` and implemented in `experiments/run_fusion.py`.

The repository does not currently declare an open-source license. The empty license placeholder was removed during cleanup; contact the maintainers before reusing the project code if you need reuse rights.
