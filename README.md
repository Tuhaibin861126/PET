# HCC PET/CT 12-Week Response Calculator

Public interface: <https://vpwa4fwfhmtbdcdhddfghy.streamlit.app/>

This Streamlit application estimates the probability of an objective response
at 12 weeks after combined targeted therapy and immunotherapy. It implements
the locked two-branch model supplied in `model.json`.

Six inputs are required:

1. AFP (ng/mL)
2. BCLC stage
3. ALBI grade
4. Neutrophil-to-lymphocyte ratio
5. Index-lesion TLG (g)
6. PET/CT radiomics score

The application reports the Clinical-PET branch probability, radiomics branch
probability, stacked fusion probability, and locked classification. The
radiomics score may be entered directly or calculated from the four nonzero
features in the locked radiomics signature.

## Local launch

```powershell
python -m streamlit run app.py
```

## Streamlit Community Cloud

Create or update a GitHub repository containing these files, then select
`app.py` as the main file in Streamlit Community Cloud. Upload `app.py`,
`model.json`, `requirements.txt`, and `.gitignore` together so the deployed
interface and model parameters remain synchronized.

Research reference only. Do not use the output for clinical guidance or
treatment decisions.
