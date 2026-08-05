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


def calculate_radiomics_score(values: dict[str, float], specification: dict) -> float:
    score = float(specification["intercept"])
    for feature, coefficient in specification["features"].items():
        standardized = (
            values[feature]
            - specification["training_means_after_imputation"][feature]
        ) / specification["training_sd"][feature]
        score += float(coefficient) * standardized
    return score


def branch_prediction(
    branch: dict, transformed: dict[str, float], labels: dict[str, str]
) -> tuple[float, float, list[dict[str, float | str]]]:
    linear_predictor = float(branch["intercept"])
    contributions: list[dict[str, float | str]] = []
    for feature, coefficient in branch["coefficients"].items():
        standardized = (
            transformed[feature]
            - branch["training_means_after_imputation"][feature]
        ) / branch["training_sd"][feature]
        contribution = float(coefficient) * standardized
        linear_predictor += contribution
        contributions.append(
            {
                "Branch": "Clinical-PET",
                "Predictor": labels[feature],
                "Standardized value": standardized,
                "Coefficient": float(coefficient),
                "Contribution": contribution,
            }
        )
    return logistic(linear_predictor), linear_predictor, contributions


def predict(
    model: dict,
    afp: float,
    bclc_stage: str,
    albi_grade: int,
    nlr: float,
    tlg: float,
    radiomics_score: float,
) -> dict:
    transformed = {
        "log_AFP": math.log(afp),
        "BCLC_C": 1.0 if bclc_stage == "C" else 0.0,
        "ALBI_grade": float(albi_grade),
        "log_NLR": math.log(nlr),
        "log_TLG": math.log(tlg),
        "radiomics_score": float(radiomics_score),
    }
    labels = {
        "log_AFP": "ln(AFP)",
        "BCLC_C": "BCLC stage C",
        "ALBI_grade": "ALBI grade",
        "log_NLR": "ln(NLR)",
        "log_TLG": "ln(index-lesion TLG)",
    }
    clinical_probability, clinical_logit, contributions = branch_prediction(
        model["clinical_pet_branch"], transformed, labels
    )
    radiomics_branch = model["radiomics_branch"]
    standardized_score = (
        radiomics_score
        - radiomics_branch["training_means_after_imputation"]["radiomics_score"]
    ) / radiomics_branch["training_sd"]["radiomics_score"]
    radiomics_contribution = (
        radiomics_branch["coefficients"]["radiomics_score"] * standardized_score
    )
    radiomics_logit = radiomics_branch["intercept"] + radiomics_contribution
    radiomics_probability = logistic(radiomics_logit)
    contributions.append(
        {
            "Branch": "Radiomics",
            "Predictor": "Radiomics score",
            "Standardized value": standardized_score,
            "Coefficient": radiomics_branch["coefficients"]["radiomics_score"],
            "Contribution": radiomics_contribution,
        }
    )
    meta = model["fusion_meta_model"]
    fusion_logit = (
        meta["intercept"]
        + meta["coefficients"]["clinical_pet_logit"] * clinical_logit
        + meta["coefficients"]["radiomics_logit"] * radiomics_logit
    )
    return {
        "clinical_probability": clinical_probability,
        "clinical_logit": clinical_logit,
        "radiomics_probability": radiomics_probability,
        "radiomics_logit": radiomics_logit,
        "fusion_probability": logistic(fusion_logit),
        "fusion_logit": fusion_logit,
        "contributions": sorted(
            contributions, key=lambda item: abs(item["Contribution"]), reverse=True
        ),
    }


def outside_reference_range(value: float, model: dict, field: str) -> bool:
    reference = model["ui_reference_ranges"][field]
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
    :root {--ink:#1f2933;--muted:#52606d;--line:#d9e2ec;--surface:#fff;
           --teal:#0f766e;--teal-soft:#e7f4f2;--amber:#a16207;--amber-soft:#fffbeb;}
    .stApp {background:#f5f7f8;color:var(--ink);}
    .block-container {max-width:1180px;padding-top:1.4rem;padding-bottom:2.5rem;}
    h1,h2,h3 {color:var(--ink);letter-spacing:0;}
    h1 {font-size:2rem;margin-bottom:.25rem;}
    .notice {border:1px solid #fde68a;border-left:4px solid var(--amber);
             background:var(--amber-soft);color:#713f12;padding:.7rem .9rem;
             margin:.75rem 0 1.25rem;font-size:.92rem;font-weight:500;}
    .subtle {color:var(--muted);margin-bottom:.25rem;}
    .result-panel {background:var(--surface);border:1px solid var(--line);
                   border-top:4px solid var(--teal);padding:1.1rem;min-height:225px;}
    .result-label {color:var(--muted);font-size:.95rem;margin-bottom:.25rem;}
    .result-value {color:var(--teal);font-size:3rem;line-height:1;font-weight:750;
                   margin:.25rem 0 .75rem;}
    .result-class {display:inline-block;background:var(--teal-soft);color:#115e59;
                   border:1px solid #99d5cf;padding:.35rem .55rem;font-weight:650;
                   margin-bottom:.75rem;}
    div[data-testid="stForm"] {background:var(--surface);border:1px solid var(--line);padding:1rem;}
    div[data-testid="stMetric"] {background:var(--surface);border:1px solid var(--line);padding:.75rem;}
    .stButton>button,.stDownloadButton>button,div[data-testid="stFormSubmitButton"]>button
    {border-radius:4px;min-height:2.65rem;}
    @media (max-width:700px) {
      html,body,.stApp,[data-testid="stAppViewContainer"] {overflow-x:hidden;}
      .block-container,[data-testid="stMainBlockContainer"] {
        width:100%;min-width:0;max-width:100%;padding:1rem .9rem 2rem;
      }
      h1 {font-size:1.75rem;line-height:1.2;white-space:normal;overflow-wrap:anywhere;}
      h2,h3 {white-space:normal;overflow-wrap:anywhere;}
      .subtle,.notice {white-space:normal;overflow-wrap:anywhere;}
      [data-testid="stHorizontalBlock"] {flex-direction:column;gap:1rem;}
      [data-testid="stColumn"] {width:100%;min-width:0;flex:1 1 100%;}
      div[role="radiogroup"] {display:flex;flex-wrap:wrap;}
      .result-value {font-size:2.5rem;}
    }
    </style>
    """,
    unsafe_allow_html=True,
)

model = load_model()
defaults = model["ui_defaults"]
fusion_threshold = float(model["classification_thresholds"]["Fusion"])

st.title("HCC PET/CT 12-Week Response Calculator")
st.markdown(
    '<div class="subtle">Estimated probability of objective response at 12 weeks '
    "after combined targeted therapy and immunotherapy, based on five baseline "
    "Clinical-PET predictors and a PET/CT radiomics score.</div>",
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="notice"><strong>Research reference only.</strong> '
    "Do not use this output for clinical guidance or treatment decisions.</div>",
    unsafe_allow_html=True,
)

input_column, result_column = st.columns([1.2, 0.8], gap="large")
with input_column:
    st.subheader("Radiomics score input")
    radiomics_mode = st.radio(
        "Input mode",
        ["Enter radiomics score", "Calculate from four selected features"],
        horizontal=True,
    )
    with st.form("response_calculator"):
        st.subheader("Patient and imaging inputs")
        first, second = st.columns(2)
        with first:
            afp = st.number_input(
                "AFP (ng/mL)", min_value=0.01, value=float(defaults["AFP_ng_mL"]),
                step=1.0, help="Pretreatment serum alpha-fetoprotein concentration."
            )
            bclc_stage = st.selectbox(
                "BCLC stage", ["B", "C"], index=1 if defaults["BCLC_stage"] == "C" else 0
            )
            albi_grade = st.selectbox(
                "ALBI grade", [1, 2, 3], index=int(defaults["ALBI_grade"]) - 1,
                help="Pretreatment albumin-bilirubin grade."
            )
        with second:
            nlr = st.number_input(
                "Neutrophil-to-lymphocyte ratio", min_value=0.01,
                value=float(defaults["NLR"]), step=0.1,
                help="Pretreatment neutrophil-to-lymphocyte ratio."
            )
            tlg = st.number_input(
                "Index-lesion TLG (g)", min_value=0.01, value=float(defaults["TLG_g"]),
                step=1.0,
                help="Total lesion glycolysis measured from the selected index hepatic lesion."
            )

        st.subheader("Radiomics input")
        if radiomics_mode == "Enter radiomics score":
            radiomics_score = st.number_input(
                "Radiomics score", value=float(defaults["radiomics_score"]),
                step=0.05, format="%.4f",
                help="Score derived using the specified PET/CT radiomics workflow."
            )
        else:
            score_spec = model["radiomics_score_specification"]
            feature_labels = {
                "CT_intratumoral_logarithm_GLCM_Idn": "CT logarithm GLCM Idn",
                "CT_intratumoral_gradient_GLCM_Imc2": "CT gradient GLCM Imc2",
                "PET_intratumoral_square_GLCM_Idm": "PET square GLCM Idm",
                "CT_intratumoral_wavelet-HHH_GLRLM_RunLengthNonUniformityNormalized": "CT wavelet-HHH GLRLM RLN normalized",
            }
            feature_values: dict[str, float] = {}
            feature_columns = st.columns(2)
            for index, feature in enumerate(score_spec["features"]):
                with feature_columns[index % 2]:
                    feature_values[feature] = st.number_input(
                        feature_labels[feature],
                        value=float(score_spec["training_means_after_imputation"][feature]),
                        step=0.05, format="%.4f"
                    )
            radiomics_score = calculate_radiomics_score(feature_values, score_spec)
            st.caption(f"Calculated radiomics score: {radiomics_score:.4f}")
        st.form_submit_button(
            "Calculate response probability", type="primary", use_container_width=True
        )

prediction = predict(
    model, afp, bclc_stage, albi_grade, nlr, tlg, radiomics_score
)
with result_column:
    probability = prediction["fusion_probability"]
    classification = (
        "Above the model threshold"
        if probability >= fusion_threshold else "Below the model threshold"
    )
    st.markdown(
        f"""
        <div class="result-panel">
          <div class="result-label">Estimated probability of objective response at 12 weeks</div>
          <div class="result-value">{probability:.1%}</div>
          <div class="result-class">{classification}</div>
          <div class="subtle">Model threshold: {fusion_threshold:.1%}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(probability)
    metric_left, metric_right = st.columns(2)
    metric_left.metric("Clinical-PET estimate", f"{prediction['clinical_probability']:.1%}")
    metric_right.metric("Radiomics estimate", f"{prediction['radiomics_probability']:.1%}")

    out_of_range = [
        label for value, field, label in [
            (afp, "AFP_ng_mL", "AFP"), (nlr, "NLR", "NLR"),
            (tlg, "TLG_g", "TLG"),
            (radiomics_score, "radiomics_score", "radiomics score")
        ] if outside_reference_range(value, model, field)
    ]
    if out_of_range:
        st.warning(
            "Outside the central 98% of the development reference range: "
            + ", ".join(out_of_range) + "."
        )
    export_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_status": model["status"],
        "outcome": model["outcome"],
        "inputs": {
            "AFP_ng_mL": afp, "BCLC_stage": bclc_stage,
            "ALBI_grade": albi_grade, "NLR": nlr, "TLG_g": tlg,
            "radiomics_score": radiomics_score,
        },
        "clinical_pet_probability": prediction["clinical_probability"],
        "radiomics_probability": prediction["radiomics_probability"],
        "fusion_probability": probability,
        "classification_threshold": fusion_threshold,
        "classification": classification,
    }
    st.download_button(
        "Download calculation record", data=json.dumps(export_payload, indent=2),
        file_name="hcc_petct_response_calculation.json", mime="application/json",
        use_container_width=True
    )

with st.expander("Detailed model output"):
    st.caption(f"Fusion linear predictor: {prediction['fusion_logit']:.3f}")
    contribution_frame = pd.DataFrame(prediction["contributions"])
    for column in ["Standardized value", "Coefficient"]:
        contribution_frame[column] = contribution_frame[column].map(
            lambda value: f"{value:.4f}"
        )
    contribution_frame["Contribution"] = contribution_frame["Contribution"].map(
        lambda value: f"{value:+.4f}"
    )
    st.dataframe(contribution_frame, hide_index=True, use_container_width=True)

with st.expander("Model scope and limitations"):
    st.markdown(
        """
        - Outcome: objective response at 12 weeks by mRECIST.
        - The Clinical-PET component includes AFP, BCLC stage, ALBI grade, neutrophil-to-lymphocyte ratio, and index-lesion TLG.
        - The final probability integrates the Clinical-PET estimate with the PET/CT radiomics estimate.
        - The radiomics score requires the locked image-processing, segmentation, resampling, discretization, and feature-extraction workflow.
        - TLG and radiomics inputs represent the selected index hepatic lesion rather than complete whole-body tumor burden.
        - The displayed probability is a model output and does not constitute a treatment recommendation.
        """
    )
