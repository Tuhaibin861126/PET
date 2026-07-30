# HCC PET/CT Response Calculator

This is a Streamlit implementation of the locked fusion logistic-regression
model used in the internal retrospective revision rehearsal.

## Status

The model specification and development cohort are simulated. The application
is for workflow demonstration and software verification only. It is not a
clinical decision-support device and must not be used for treatment selection,
patient counseling, or journal claims based on observed clinical evidence.

## Run locally

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL shown by Streamlit.

## Deploy with GitHub and Streamlit Community Cloud

1. Create a GitHub repository and place the contents of this folder at the
   repository root.
2. Confirm that `app.py`, `model.json`, `requirements.txt`, and
   `.streamlit/config.toml` are committed.
3. Sign in at `https://share.streamlit.io` with the GitHub account that has
   administrative access to the repository.
4. Choose **Create app**, select the repository and branch, and set the
   entrypoint to `app.py`.
5. Keep the application private or retain the visible simulated-data warning
   until the model has been rebuilt and validated with observed multicenter
   data.

Streamlit Community Cloud uses the GitHub repository as the deployment source.
Future commits trigger application updates.

## Model inputs

- AFP, transformed as `ln(AFP + 1)`
- BCLC stage
- ALBI grade
- ECOG performance status
- NLR, transformed as `ln(NLR)`
- Extrahepatic spread
- Index-lesion TLG, transformed as `ln(TLG)`
- ALT, transformed as `ln(ALT)`
- Locked radiomics score, entered directly or calculated from six standardized
  PET/CT radiomics features

The intercept, coefficients, threshold, development defaults, development
ranges, missing-value medians, predictor-standardization parameters, and
radiomics-score preprocessing parameters are stored in `model.json`.
