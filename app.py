from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "model.json"


def load_model() -> dict:
    return json.loads(MODEL_PATH.read_text(encoding="utf-8"))


def logistic(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


def calculate_radiomics_score(
    feature_values: dict[str, float], specification: dict
) -> float:
    score = float(specification["intercept"])
    means = specification["training_means_after_imputation"]
    standard_deviations = specification["training_sd"]
    for feature, coefficient in specification["features"].items():
        standardized = (
            feature_values[feature] - means[feature]
        ) / standard_deviations[feature]
        score += coefficient * standardized
    return score


def model_prediction(
    model: dict,
    afp: float,
    bclc_stage: str,
    albi_grade: int,
    ecog: int,
    nlr: float,
    extrahepatic_spread: str,
    tlg: float,
    alt: float,
    radiomics_score: float,
) -> tuple[float, float, list[dict[str, float | str]]]:
    transformed = {
        "log_AFP": math.log(afp + 1.0),
        "BCLC_C": 1.0 if bclc_stage == "C" else 0.0,
        "ALBI_grade": float(albi_grade),
        "ECOG": float(ecog),
        "log_NLR": math.log(nlr),
        "extrahepatic_spread": (
            1.0 if extrahepatic_spread == "Yes" else 0.0
        ),
        "log_TLG": math.log(tlg),
        "log_ALT": math.log(alt),
        "radiomics_score": float(radiomics_score),
    }
    preprocessing = model["fusion_preprocessing"]
    standardized = {
        feature: (
            transformed[feature]
            - preprocessing["training_means_after_imputation"][feature]
        )
        / preprocessing["training_sd"][feature]
        for feature in transformed
    }
    display_names = {
        "log_AFP": "ln(AFP + 1)",
        "BCLC_C": "BCLC stage C",
        "ALBI_grade": "ALBI grade",
        "ECOG": "ECOG performance status",
        "log_NLR": "ln(NLR)",
        "extrahepatic_spread": "Extrahepatic spread",
        "log_TLG": "ln(TLG)",
        "log_ALT": "ln(ALT)",
        "radiomics_score": "Radiomics score",
    }
    linear_predictor = float(model["intercept"])
    contributions = []
    for feature, coefficient in model["coefficients"].items():
        contribution = float(coefficient) * standardized[feature]
        linear_predictor += contribution
        contributions.append(
            {
                "Predictor": display_names[feature],
                "Standardized value": standardized[feature],
                "Coefficient": float(coefficient),
                "Contribution": contribution,
            }
        )
    contributions.sort(key=lambda item: abs(item["Contribution"]), reverse=True)
    return logistic(linear_predictor), linear_predictor, contributions


def outside_reference_range(
    value: float, model: dict, field: str
) -> bool:
    reference = model["development_ranges"][field]
    return value < reference["q01"] or value > reference["q99"]


st.set_page_config(
    page_title="HCC PET/CT Response Calculator",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #1f2933;
        --muted: #52606d;
        --line: #d9e2ec;
        --surface: #ffffff;
        --teal: #0f766e;
        --teal-soft: #e7f4f2;
        --amber: #a16207;
        --amber-soft: #fffbeb;
    }
    .stApp {
        background: #f5f7f8;
        color: var(--ink);
    }
    .block-container {
        max-width: 1180px;
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
    }
    h1, h2, h3 {
        color: var(--ink);
        letter-spacing: 0;
    }
    h1 {
        font-size: 2rem;
        margin-bottom: 0.25rem;
    }
    .notice {
        border: 1px solid #fde68a;
        border-left: 4px solid var(--amber);
        background: var(--amber-soft);
        color: #713f12;
        padding: 0.7rem 0.9rem;
        margin: 0.75rem 0 1.25rem;
        font-size: 0.92rem;
        font-weight: 500;
    }
    .subtle {
        color: var(--muted);
        margin-bottom: 0.25rem;
    }
    .result-panel {
        background: var(--surface);
        border: 1px solid var(--line);
        border-top: 4px solid var(--teal);
        padding: 1.25rem;
        min-height: 250px;
    }
    .result-label {
        color: var(--muted);
        font-size: 0.95rem;
        margin-bottom: 0.25rem;
    }
    .result-value {
        color: var(--teal);
        font-size: 3rem;
        line-height: 1;
        font-weight: 750;
        margin: 0.25rem 0 0.75rem;
    }
    .result-class {
        display: inline-block;
        background: var(--teal-soft);
        color: #115e59;
        border: 1px solid #99d5cf;
        padding: 0.35rem 0.55rem;
        font-weight: 650;
        margin-bottom: 0.75rem;
    }
    div[data-testid="stForm"] {
        background: var(--surface);
        border: 1px solid var(--line);
        padding: 1rem;
    }
    div[data-testid="stMetric"] {
        background: var(--surface);
        border: 1px solid var(--line);
        padding: 0.75rem;
    }
    .stButton > button,
    .stDownloadButton > button,
    div[data-testid="stFormSubmitButton"] > button {
        border-radius: 4px;
        min-height: 2.65rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

model = load_model()
defaults = model["development_defaults"]
threshold = float(model["classification_threshold"])

st.title("HCC PET/CT 12-Week Response Calculator")
st.markdown(
    '<div class="subtle">Locked fusion logistic-regression model using '
    "baseline clinical variables, PET total lesion glycolysis, and a "
    "radiomics score.</div>",
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="notice"><strong>Research reference only.</strong> '
    "The current parameters were generated from inner data "
    "and have not undergone clinical validation. Do not use this output for "
    "clinical guidance or treatment decisions.</div>",
    unsafe_allow_html=True,
)

input_column, result_column = st.columns([1.2, 0.8], gap="large")

with input_column:
    st.subheader("Radiomics input mode")
    radiomics_mode = st.radio(
        "Input mode",
        ["Enter locked radiomics score", "Calculate from six features"],
        horizontal=True,
    )
    with st.form("response_calculator"):
        st.subheader("Model inputs")
        first, second = st.columns(2)
        with first:
            afp = st.number_input(
                "AFP (ng/mL)",
                min_value=0.01,
                value=float(defaults["AFP_ng_mL"]),
                step=1.0,
                help="The model applies ln(AFP + 1).",
            )
            bclc_stage = st.selectbox(
                "BCLC stage",
                options=["B", "C"],
                index=1 if defaults["BCLC_stage"] == "C" else 0,
            )
            albi_grade = st.selectbox(
                "ALBI grade",
                options=[1, 2, 3],
                index=int(defaults["ALBI_grade"]) - 1,
            )
            ecog = st.selectbox(
                "ECOG performance status",
                options=[0, 1],
                index=int(defaults["ECOG"]),
            )
        with second:
            nlr = st.number_input(
                "Neutrophil-to-lymphocyte ratio",
                min_value=0.01,
                value=float(defaults["NLR"]),
                step=0.1,
                help="The model applies the natural logarithm.",
            )
            extrahepatic_spread = st.selectbox(
                "Extrahepatic spread",
                options=["No", "Yes"],
                index=int(defaults["extrahepatic_spread"]),
            )
            tlg = st.number_input(
                "Index-lesion TLG (g)",
                min_value=0.01,
                value=float(defaults["TLG_g"]),
                step=1.0,
                help="Measured from the index hepatic lesion VOI; "
                "the model applies the natural logarithm.",
            )
            alt = st.number_input(
                "ALT (U/L)",
                min_value=0.01,
                value=float(defaults["ALT_U_L"]),
                step=1.0,
                help="The model applies the natural logarithm.",
            )

        st.subheader("Radiomics input")
        if radiomics_mode == "Enter locked radiomics score":
            radiomics_score = st.number_input(
                "Radiomics score",
                value=float(defaults["radiomics_score"]),
                step=0.05,
                format="%.4f",
                help="Use the score generated by the locked image-processing "
                "and feature-extraction workflow.",
            )
        else:
            radiomics_specification = model["radiomics_score_specification"]
            feature_labels = {
                "PET_intratumoral_wavelet-HLH_GLCM_Idmn": (
                    "PET wavelet-HLH GLCM Idmn"
                ),
                "CT_intratumoral_logarithm_GLCM_Idn": (
                    "CT logarithm GLCM Idn"
                ),
                "PET_intratumoral_wavelet-HLL_GLRLM_ShortRunEmphasis": (
                    "PET wavelet-HLL GLRLM ShortRunEmphasis"
                ),
                "CT_intratumoral_gradient_GLCM_Imc2": (
                    "CT gradient GLCM Imc2"
                ),
                "PET_intratumoral_square_GLCM_Idm": (
                    "PET square GLCM Idm"
                ),
                (
                    "CT_intratumoral_wavelet-HHH_GLRLM_"
                    "RunLengthNonUniformityNormalized"
                ): "CT wavelet-HHH GLRLM RLN normalized",
            }
            feature_values = {}
            feature_columns = st.columns(2)
            for index, feature in enumerate(
                radiomics_specification["features"].keys()
            ):
                with feature_columns[index % 2]:
                    feature_values[feature] = st.number_input(
                        feature_labels[feature],
                        value=float(
                            radiomics_specification[
                                "training_means_after_imputation"
                            ][feature]
                        ),
                        step=0.05,
                        format="%.4f",
                    )
            radiomics_score = calculate_radiomics_score(
                feature_values, radiomics_specification
            )
            st.caption(f"Calculated radiomics score: {radiomics_score:.4f}")

        calculate = st.form_submit_button(
            "Calculate response probability", type="primary", use_container_width=True
        )

probability, linear_predictor, contributions = model_prediction(
    model,
    afp,
    bclc_stage,
    albi_grade,
    ecog,
    nlr,
    extrahepatic_spread,
    tlg,
    alt,
    radiomics_score,
)

with result_column:
    classification = (
        "Model-positive classification"
        if probability >= threshold
        else "Model-negative classification"
    )
    st.markdown(
        f"""
        <div class="result-panel">
            <div class="result-label">
                Predicted probability of 12-week objective response
            </div>
            <div class="result-value">{probability:.1%}</div>
            <div class="result-class">{classification}</div>
            <div class="subtle">
                Locked classification threshold: {threshold:.3f}
            </div>
            <div class="subtle">
                Linear predictor: {linear_predictor:.3f}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(probability)

    out_of_range = [
        label
        for value, field, label in [
            (afp, "AFP_ng_mL", "AFP"),
            (nlr, "NLR", "NLR"),
            (tlg, "TLG_g", "TLG"),
            (alt, "ALT_U_L", "ALT"),
            (radiomics_score, "radiomics_score", "radiomics score"),
        ]
        if outside_reference_range(value, model, field)
    ]
    if out_of_range:
        st.warning(
            "Outside the central 98% of the development reference range: "
            + ", ".join(out_of_range)
            + ". Extrapolated probabilities are less reliable."
        )

    export_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_status": model["status"],
        "outcome": model["outcome"],
        "inputs": {
            "AFP_ng_mL": afp,
            "BCLC_stage": bclc_stage,
            "ALBI_grade": albi_grade,
            "ECOG": ecog,
            "NLR": nlr,
            "extrahepatic_spread": extrahepatic_spread,
            "TLG_g": tlg,
            "ALT_U_L": alt,
            "radiomics_score": radiomics_score,
        },
        "predicted_probability": probability,
        "classification_threshold": threshold,
        "classification": classification,
    }
    st.download_button(
        "Download calculation record",
        data=json.dumps(export_payload, indent=2),
        file_name="hcc_petct_response_calculation.json",
        mime="application/json",
        use_container_width=True,
    )

st.subheader("Model contribution audit")
contribution_frame = pd.DataFrame(contributions)
contribution_frame["Standardized value"] = contribution_frame[
    "Standardized value"
].map(
    lambda value: f"{value:.4f}"
)
contribution_frame["Coefficient"] = contribution_frame["Coefficient"].map(
    lambda value: f"{value:.4f}"
)
contribution_frame["Contribution"] = contribution_frame["Contribution"].map(
    lambda value: f"{value:+.4f}"
)
st.dataframe(
    contribution_frame,
    hide_index=True,
    use_container_width=True,
    column_config={
        "Predictor": st.column_config.TextColumn(width="large"),
        "Standardized value": st.column_config.TextColumn(width="small"),
        "Coefficient": st.column_config.TextColumn(width="small"),
        "Contribution": st.column_config.TextColumn(width="small"),
    },
)

with st.expander("Model scope and limitations"):
    st.markdown(
        """
        - Outcome: objective response at 12 weeks by mRECIST.
        - Development sample: 182 cases in the current demonstration dataset.
        - The radiomics score requires the locked PET/CT preprocessing,
          segmentation, resampling, discretization, and feature-extraction workflow.
        - Every transformed predictor is standardized with the development-cohort
          mean and population standard deviation stored in `model.json`.
        - TLG and radiomics inputs represent the selected index hepatic lesion,
          not the complete whole-body tumor burden.
        - The displayed probability is a model output, not a treatment
          recommendation. Clinical validation, prospective evaluation, and
          independent implementation testing are required before any clinical use.
        """
    )
