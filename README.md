# Enterprise Backup Intelligence

A role-aware, multi-page Streamlit application for predicting enterprise backup job outcomes with the trained ensemble model in `artifacts/best_model.joblib`.

## What is included

- Prediction and batch prediction using the exact trained schema
- Role-aware navigation for **Admin**, **Backup Operation**, and **User**
- Dual light/dark Streamlit theme with a clean operations-dashboard aesthetic
- Model analytics backed by the saved metrics and feature-importance artifacts
- Local account management; Firebase is intentionally not connected

## Project structure

```text
app.py                  Streamlit entrypoint and authentication gate
pages/                  Page-level UI modules
services/               Model, navigation, and shared UI services
artifacts/               Preserved trained model and evaluation files
data/                    Reference and model-ready datasets
tests/                   Pure model-service regression tests
.streamlit/config.toml   Light/dark theme configuration
```

## Run locally

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Default local administrator account:

```text
Username: admin
Password: admin123
```

Change the default password before sharing or deploying the prototype.

## Batch CSV schema

The CSV must include these columns (additional columns are ignored):

```text
Backup_Type
Workload_Type
Day_Of_Week
Backup_Size_GB
Throughput_MBps
Compression_Ratio
Backup_Hour
Weekend
```

Use the downloadable template on the Batch prediction page for a working example.

## Verify

```powershell
pytest -q
```
