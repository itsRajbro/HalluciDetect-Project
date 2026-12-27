"""Streamlit interface for interactive HalluciDetect research inference."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import streamlit as st


st.markdown("""
<style>
    /* Hide Streamlit's default header */
    header[data-testid="stHeader"] {
        display: none;
    }

    /* Hide Streamlit toolbar */
    div[data-testid="stToolbar"] {
        display: none;
    }

    /* Hide deploy button */
    .stDeployButton {
        display: none;
    }

    /* Remove unnecessary top spacing */
    .block-container {
        padding-top: 0rem;
    }
</style>
""", unsafe_allow_html=True)


from src.application.inference import HalluciDetectService, InferenceUnavailable


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

st.set_page_config(
    page_title="HalluciDetect",
    page_icon="H",
    layout="wide",
    initial_sidebar_state="collapsed",
)

style = (Path(__file__).parent / "src/application/streamlit.css").read_text(encoding="utf-8")
st.markdown(f"<style>{style}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading HalluciDetect model and saved detector artifacts…")
def get_service() -> HalluciDetectService:
    """Initialize once per Streamlit process and reuse for later analyses."""
    return HalluciDetectService()


def analyze_answer(method: str, question: str, answer: str) -> dict:
    """Use a remote local-GPU inference API when configured; otherwise run locally."""
    api_url = os.environ.get("INFERENCE_API_URL", "").strip().rstrip("/")
    if not api_url:
        return get_service().analyze(method, question, answer)

    api_token = os.environ.get("INFERENCE_API_TOKEN", "")
    if not api_token:
        raise InferenceUnavailable(
            "INFERENCE_API_TOKEN is missing from the Streamlit app secrets."
        )

    body = json.dumps(
        {"method": method, "question": question, "answer": answer}
    ).encode("utf-8")
    request = Request(
        f"{api_url}/analyze",
        data=body,
        headers={
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=600) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        try:
            detail = json.loads(exc.read().decode("utf-8")).get("error")
        except (UnicodeDecodeError, json.JSONDecodeError):
            detail = None
        raise InferenceUnavailable(
            detail or f"The inference service returned HTTP {exc.code}."
        ) from exc
    except URLError as exc:
        raise InferenceUnavailable(
            "The local inference service is unreachable. Check that it and its Cloudflare tunnel are running."
        ) from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InferenceUnavailable(
            "The inference service returned an invalid response."
        ) from exc

    if not isinstance(result, dict):
        raise InferenceUnavailable("The inference service returned an invalid response.")
    return result


def go_to_analyze() -> None:
    st.session_state["page_nav"] = "Analyze"


def go_to_about() -> None:
    st.session_state["page_nav"] = "About"


left, center, right = st.columns([1.15, 2.6, 1.1], vertical_alignment="center")
with left:
    st.markdown('<div class="brand"><span class="brand-mark">H</span> HalluciDetect</div>', unsafe_allow_html=True)
with center:
    page = st.radio(
        "Main navigation",
        ["Home", "Analyze", "Results", "About"],
        horizontal=True,
        label_visibility="collapsed",
        key="page_nav",
    )
with right:
    if page != "Analyze":
        st.button("Analyze an Answer", type="primary", on_click=go_to_analyze, use_container_width=True, key="nav_analyze_button")
    else:
        st.markdown('<div class="small-muted">INTERACTIVE RESEARCH TOOL</div>', unsafe_allow_html=True)
st.markdown('<hr class="soft-rule">', unsafe_allow_html=True)


if page == "Home":
    hero, signal_panel = st.columns([1.15, .85], gap="large", vertical_alignment="center")
    with hero:
        st.markdown('<div class="eyebrow">RESEARCH PROJECT · HALUEVAL QA</div>', unsafe_allow_html=True)
        st.title("When an answer sounds right,\ncheck the signal.")
        st.markdown(
            '<div class="lede">HalluciDetect compares semantic uncertainty, a learned hidden-state probe, and a fusion of both to surface hallucination risk signals in LLM answers.</div>',
            unsafe_allow_html=True,
        )
        st.write("")
        action, learn = st.columns([1, 1.15])
        with action:
            st.button("Analyze an Answer", type="primary", on_click=go_to_analyze, use_container_width=True, key="home_analyze_button")
        with learn:
            st.button("Learn About the Research", on_click=go_to_about, use_container_width=True, key="home_about_button")
        st.caption("Research signals for review—not an independent fact-check or guarantee of truth.")
    with signal_panel:
        with st.container(border=True):
            st.markdown('<div class="eyebrow">THREE RESEARCH SIGNALS</div>', unsafe_allow_html=True)
            st.markdown("**Semantic Entropy**")
            st.caption("Uncertainty across sampled, clustered answers.")
            st.markdown("**Semantic Entropy Probe**")
            st.caption("A saved probe over frozen Llama representations.")
            st.markdown("**Fusion**")
            st.caption("A validation-fitted combination of SE and SEP.")
    st.markdown('<hr class="soft-rule">', unsafe_allow_html=True)
    st.subheader("Dataset used in the evaluation")
    split_cols = st.columns(4)
    for col, value, label in zip(split_cols, ["20,000", "15,998", "2,002", "2,000"], ["total samples", "train", "validation", "held-out test"]):
        with col:
            st.metric(label, value)
    st.markdown('<hr class="soft-rule">', unsafe_allow_html=True)
    st.subheader("Research components")
    se_col, sep_col, fusion_col = st.columns(3, gap="large")
    with se_col:
        st.markdown("**Semantic Entropy (SE)**")
        st.write("Measures uncertainty across sampled responses by clustering semantically similar answers.")
    with sep_col:
        st.markdown("**Semantic Entropy Prediction (SEP)**")
        st.write("Predicts hallucination labels using a trained probe on internal model representations.")
    with fusion_col:
        st.markdown("**Fusion**")
        st.write("Combines SE and SEP signals with a logistic model fitted on validation data.")
    st.caption("The methods are research signals. They do not independently verify facts against the world.")

elif page == "Analyze":
    st.markdown('<div class="eyebrow">INTERACTIVE RESEARCH TOOL</div>', unsafe_allow_html=True)
    st.title("Analyze an Answer")
    st.markdown('<div class="lede">Provide a question and a model answer to examine uncertainty and hallucination-risk signals.</div>', unsafe_allow_html=True)
    st.write("")
    with st.container(border=True):
        st.markdown('<div class="eyebrow">INPUT</div>', unsafe_allow_html=True)
        with st.form("analysis_form", clear_on_submit=False):
            question = st.text_area("Question", height=90, max_chars=1200, placeholder="Enter the question that was asked.")
            answer = st.text_area("Model answer", height=125, max_chars=6000, placeholder="Paste the answer you want to analyze.")
            method = st.selectbox(
                "Analysis method",
                ["SEP", "SE", "Fusion"],
                format_func=lambda value: {
                    "SEP": "SEP · saved hidden-state probe",
                    "SE": "SE · semantic sampling and clustering",
                    "Fusion": "Fusion · saved SE + SEP model",
                }[value],
            )
            submitted = st.form_submit_button("Analyze Answer", type="primary", use_container_width=True)

    if submitted:
        if len(question.strip()) < 3:
            st.error("Enter a question with at least 3 characters.")
        elif len(answer.strip()) < 2:
            st.error("Enter the model answer you want to analyze.")
        else:
            try:
                with st.spinner(f"Running {method} inference…"):
                    result = analyze_answer(method, question, answer)
                st.markdown('<hr class="soft-rule">', unsafe_allow_html=True)
                with st.container(border=True):
                    st.markdown('<div class="eyebrow">RESULT</div>', unsafe_allow_html=True)
                    st.subheader(result["method"])
                    if result.get("classification"):
                        label = result["classification"]
                        if label.startswith("Higher"):
                            st.warning(label)
                        else:
                            st.success(label)
                        st.caption(result.get("score_note", ""))
                    metric_cols = st.columns(min(3, len(result["metrics"])))
                    for col, metric in zip(metric_cols, result["metrics"]):
                        with col:
                            st.metric(metric["name"], metric["display"])
                            st.caption(metric["explanation"])
                    with st.expander("Analyzed answer"):
                        st.write(answer.strip())
                    st.caption(result["prompt_note"])
                    st.caption(f"Inference time · {result['elapsed_seconds']:.2f} seconds")
                    with st.expander("Technical Details"):
                        st.json(result["details"])
                        st.caption(f"Request ID: {result['request_id']}")
                st.caption("These are detector signals, not proof of factuality. Compare answers with reliable evidence.")
            except InferenceUnavailable as exc:
                st.error(str(exc))
                st.caption("Check that the inference host is running with its saved model artifacts, Hugging Face access, and CUDA available.")
            except ValueError as exc:
                st.error(str(exc))
            except Exception as exc:
                logging.getLogger("hallucidetect.ui").error(
                    "Interactive inference failed; error_type=%s", type(exc).__name__
                )
                st.error("Analysis could not be completed. Check the inference environment and try again.")
                st.caption(f"Technical error: {type(exc).__name__}")

elif page == "Results":
    st.markdown('<div class="eyebrow">HELD-OUT EVALUATION</div>', unsafe_allow_html=True)
    st.title("Results")
    st.markdown('<div class="lede">AUROC compares how well each method ranks hallucinated answers above factual answers. Higher is better.</div>', unsafe_allow_html=True)
    figure_path = Path(__file__).parent / "results/figures/auroc_all_models.png"
    if figure_path.is_file():
        st.image(str(figure_path), use_container_width=True)
        st.caption("Bars show saved AUROC estimates; error bars show 95% bootstrap confidence intervals. The length-controlled subset has 274 samples (137 matched groups). Fusion did not show a statistically clear AUROC improvement over SEP.")
    else:
        st.info("The saved AUROC figure is not available in this checkout. Generate it with `python -m experiments.plot_model_aurocs`.")

else:
    st.markdown('<div class="eyebrow">PROJECT NOTES</div>', unsafe_allow_html=True)
    st.title("About HalluciDetect")
    st.markdown(
        "HalluciDetect studies signals that may help identify hallucinated answers. It compares uncertainty from sampled responses, a probe trained on hidden-state features, and a validation-fitted fusion of those signals. These methods do not independently verify facts against the world.")
    st.subheader("Why hallucinations matter")
    st.write("Language models can produce fluent answers that are unsupported or incorrect. A detector can surface uncertainty for review, but should be interpreted alongside reliable sources and task context.")
    st.subheader("Methods")
    se_col, sep_col, fusion_col = st.columns(3, gap="large")
    with se_col:
        st.markdown("**Semantic Entropy (SE)**")
        st.write("Samples multiple responses, clusters semantic equivalents, and measures question uncertainty. Candidate mismatch is shown separately; entropy is not a hallucination probability.")
    with sep_col:
        st.markdown("**Semantic Entropy Probe (SEP)**")
        st.write("Applies the saved logistic probe to mean answer-token hidden states at Llama layer 16. The decision threshold was selected on validation data.")
    with fusion_col:
        st.markdown("**Fusion**")
        st.write("Combines the SE candidate score and SEP logit with saved validation-fit logistic regression. The evaluation did not establish a clear AUROC improvement over SEP on the length-controlled subset.")
    st.subheader("Evaluation setup")
    st.write("The project uses HaluEval QA with 20,000 samples: 15,998 train, 2,002 validation, and 2,000 held-out test samples. Results are specific to this dataset, prompt, model, and evaluation protocol.")
st.markdown('<hr class="soft-rule">', unsafe_allow_html=True)
st.markdown('<div class="small-muted">HalluciDetect · Research application · Outputs are risk signals, not factual guarantees.</div>', unsafe_allow_html=True)
