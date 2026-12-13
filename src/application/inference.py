"""Reusable inference service for the HalluciDetect Streamlit application.

This layer connects the UI to existing generation, hidden-state, entropy,
probe, and fusion functions. It does not import experiment runners or train
models. Model and artifact loading happens once per Streamlit process.
"""
from __future__ import annotations

import json
import logging
import math
import time
import threading
import uuid
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np

from src.common.config import REPO_ROOT, get_config
from src.common.generation import generate_samples
from src.common.hidden_states import extract_hidden_states
from src.common.llama_loader import load_llama
from src.detectors.fusion.fusion import apply_transform
from src.detectors.semantic_entropy.candidate_aware import score_candidate
from src.detectors.semantic_entropy.nli_equivalence import (
    MODEL_REVISION as NLI_MODEL_REVISION,
    NLISemanticEquivalence,
)

log = logging.getLogger("hallucidetect.inference")

SEP_DIR = REPO_ROOT / "outputs/detector_models/sep/mean_answer_layer_16"
SE_THRESHOLD_FILE = REPO_ROOT / "outputs/detectors/se_candidate/nli/threshold_validation_anchor_v1.json"
FUSION_FILE = REPO_ROOT / "results/fusion/se-sep.json"


class InferenceUnavailable(RuntimeError):
    """Raised when required local inference assets or hardware are unavailable."""


class HalluciDetectService:
    """Loads shared model assets once and scores user-provided answers."""

    def __init__(self) -> None:
        required = [
            SEP_DIR / "probe.joblib",
            SEP_DIR / "frozen_config.json",
            SE_THRESHOLD_FILE,
            FUSION_FILE,
        ]
        missing = [str(path.relative_to(REPO_ROOT)) for path in required if not path.is_file()]
        if missing:
            raise InferenceUnavailable(
                "Required detector artifacts are missing: " + ", ".join(missing)
            )

        try:
            self.base_config = get_config()
            self.model, self.tokenizer = load_llama(cfg=self.base_config)
            self.probe = joblib.load(SEP_DIR / "probe.joblib")
            with (SEP_DIR / "frozen_config.json").open(encoding="utf-8") as f:
                self.sep_config = json.load(f)
            with SE_THRESHOLD_FILE.open(encoding="utf-8") as f:
                se_meta = json.load(f)
            self.se_threshold = float(se_meta["threshold"]["value"])
            with FUSION_FILE.open(encoding="utf-8") as f:
                self.fusion_fit = json.load(f)["fit"]
        except Exception as exc:
            raise InferenceUnavailable(
                "Could not load the project model or detector artifacts. "
                "Check the CUDA environment, Hugging Face access, and local model files."
            ) from exc

        self._equivalence: NLISemanticEquivalence | None = None
        self._lock = threading.RLock()

    def _config_for(self, knowledge: str):
        """Keep the frozen knowledge prompt when supplied; support question-only input transparently."""
        return replace(
            self.base_config,
            prompt=replace(self.base_config.prompt, include_knowledge=bool(knowledge.strip())),
        )

    def _semantic_equivalence(self) -> NLISemanticEquivalence:
        if self._equivalence is None:
            try:
                self._equivalence = NLISemanticEquivalence()
            except Exception as exc:
                raise InferenceUnavailable(
                    "Could not load the NLI model required for semantic answer clustering."
                ) from exc
        return self._equivalence

    def _score_se(self, question: str, answer: str, knowledge: str, cfg, request_id: str) -> dict:
        generated = generate_samples(
            self.model, self.tokenizer, question, knowledge or None,
            sample_id=request_id, cfg=cfg,
        )
        answers = [item.text for item in generated.generations if item.text.strip()]
        if len(answers) < 2:
            raise InferenceUnavailable("SE needs at least two non-empty sampled responses.")
        scored = score_candidate(
            answers,
            answer,
            equivalent=self._semantic_equivalence(),
        )
        candidate_score = float(scored["candidate_score"])
        return {
            "method": "Candidate-aware Semantic Entropy",
            "metrics": [
                {
                    "name": "Question uncertainty",
                    "value": float(scored["global_entropy"]),
                    "display": f"{float(scored['global_entropy']):.3f} nats",
                    "explanation": "Entropy across semantic clusters of sampled answers; this is question-level uncertainty, not a hallucination probability.",
                },
                {
                    "name": "Candidate mismatch score",
                    "value": candidate_score,
                    "display": f"{candidate_score:.3f} / 1.000",
                    "explanation": "One minus the sampled probability mass in the supplied answer’s semantic cluster. Higher means less support among sampled responses.",
                },
            ],
            "classification": self._label(candidate_score, self.se_threshold),
            "score_note": f"Validation-selected exploratory threshold: {self.se_threshold:.3f}. The threshold uses the project’s recorded experimental NLI matcher.",
            "details": {
                "detector": "se_candidate",
                "variant": "nli",
                "experimental_matcher": "nli_short_answer_anchor_experimental",
                "base_model": self.base_config.model.model_id,
                "base_model_revision": self.base_config.model.revision,
                "nli_model": "facebook/bart-large-mnli",
                "nli_model_revision": NLI_MODEL_REVISION,
                "sampled_answers": len(answers),
                "threshold_source": "validation",
            },
        }

    def _score_sep(self, question: str, answer: str, knowledge: str, cfg) -> dict:
        layer = int(self.sep_config["selected_layer"])
        pooling = str(self.sep_config["pooling"])
        hidden = extract_hidden_states(
            self.model,
            self.tokenizer,
            question,
            knowledge or None,
            answer,
            sample_id="interactive",
            layers=[layer],
            poolings=[pooling],
            cfg=cfg,
            clear_cache=True,
        )
        features = hidden.features[pooling][0].numpy().astype(np.float64).reshape(1, -1)
        score = float(self.probe.predict_proba(features)[0, 1])
        threshold = float(self.sep_config["threshold"])
        return {
            "method": "Semantic Entropy Prediction (SEP)",
            "metrics": [
                {
                    "name": "SEP score",
                    "value": score,
                    "display": f"{score:.4f} / 1.0000",
                    "explanation": "The saved probe’s score for the hallucinated-answer class. It is a model score, not a universally calibrated probability.",
                }
            ],
            "classification": self._label(score, threshold),
            "score_note": f"Frozen validation threshold: {threshold:.6f}.",
            "details": {
                "detector": "sep",
                "variant": "mean_answer_layer_16",
                "base_model": self.base_config.model.model_id,
                "base_model_revision": self.base_config.model.revision,
                "pooling": pooling,
                "layer": layer,
                "threshold_source": self.sep_config["threshold_source"],
            },
        }

    def analyze(self, method: str, question: str, answer: str, knowledge: str = "") -> dict:
        # Streamlit sessions share cached model objects within this process.
        with self._lock:
            return self._analyze_locked(method, question, answer, knowledge)

    def _analyze_locked(self, method: str, question: str, answer: str, knowledge: str = "") -> dict:
        if method not in {"SEP", "SE", "Fusion"}:
            raise ValueError("Choose SEP, SE, or Fusion.")
        question, answer, knowledge = question.strip(), answer.strip(), knowledge.strip()
        if len(question) < 3:
            raise ValueError("Enter a question with at least 3 characters.")
        if len(answer) < 2:
            raise ValueError("Enter the model answer you want to analyze.")
        if len(question) > 1200 or len(answer) > 6000 or len(knowledge) > 12000:
            raise ValueError("Input is too long. Shorten the text and try again.")

        started = time.perf_counter()
        cfg = self._config_for(knowledge)
        request_id = uuid.uuid4().hex[:12]
        try:
            if method == "SEP":
                result = self._score_sep(question, answer, knowledge, cfg)
            else:
                se = self._score_se(question, answer, knowledge, cfg, request_id)
                if method == "SE":
                    result = se
                else:
                    sep = self._score_sep(question, answer, knowledge, cfg)
                    se_score = float(se["metrics"][1]["value"])
                    sep_score = float(sep["metrics"][0]["value"])
                    sep_logit = float(apply_transform(np.asarray([sep_score]), "logit")[0])
                    weights = self.fusion_fit["weights_raw_scale"]
                    margin = (
                        float(weights["w0"])
                        + float(weights["se"]) * se_score
                        + float(weights["sep"]) * sep_logit
                    )
                    threshold = float(self.fusion_fit["threshold"]["value"])
                    # This probability is the saved logistic model's transform of its decision score.
                    probability = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, margin))))
                    result = {
                        "method": "SE + SEP Fusion",
                        "metrics": [
                            {
                                "name": "Fusion model score",
                                "value": probability,
                                "display": f"{probability:.4f} / 1.0000",
                                "explanation": "Logistic transform of the validation-fitted fusion model’s decision score; not guaranteed to be calibrated for individual answers.",
                            },
                            {
                                "name": "Decision margin",
                                "value": margin,
                                "display": f"{margin:.4f} (threshold {threshold:.4f})",
                                "explanation": "Classification uses the threshold selected on out-of-fold validation scores.",
                            },
                        ],
                        "classification": self._label(margin, threshold),
                        "score_note": "The fusion model combines the candidate mismatch score with the SEP logit using saved validation-fit parameters.",
                        "details": {
                            "detector": "hybrid/se-sep-lr",
                            "base_model": self.base_config.model.model_id,
                            "base_model_revision": self.base_config.model.revision,
                            "threshold_source": self.fusion_fit["threshold"]["selected_on"],
                            "C": self.fusion_fit["C"],
                        },
                    }
            result["request_id"] = request_id
            result["elapsed_seconds"] = round(time.perf_counter() - started, 2)
            result["prompt_note"] = (
                "Supporting knowledge was omitted. This question-only prompt differs from the knowledge-conditioned benchmark, so validation thresholds may not transfer."
                if not knowledge
                else "Supporting knowledge was included in the model prompt."
            )
            log.info(
                "analysis_complete request_id=%s method=%s elapsed_s=%.2f knowledge_supplied=%s",
                request_id, method, time.perf_counter() - started, bool(knowledge),
            )
            return result
        except Exception as exc:
            log.error(
                "analysis_failed request_id=%s method=%s error_type=%s",
                request_id, method, type(exc).__name__,
            )
            raise

    @staticmethod
    def _label(score: float, threshold: float) -> str:
        return "Higher hallucination-risk signal" if score >= threshold else "Lower hallucination-risk signal"
