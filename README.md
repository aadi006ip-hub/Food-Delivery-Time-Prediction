# Food Delivery Time Prediction

A machine-learning application that estimates how long a food delivery will take using historical delivery data, rider details, Haversine-based distance, traffic, weather, order time and other operational conditions.

## Streamlit web app

- **Predict ETA:** Enter a single order using distance in km or restaurant/customer coordinates.
- **Traffic scenarios:** Compare the same order under Low, Medium, High and Jam traffic.
- **Batch predictions:** Upload a CSV of orders and download estimated minutes.
- **Model insights:** Review held-out metrics, sample predictions, feature importance and original model comparisons.

## Model performance

Original notebook comparison (held-out test set):

| Model | Test R² | Test RMSE (min) | Train R² |
|---|---:|---:|---:|
| Linear Regression | 0.57 | 6.21 | 0.58 |
| Decision Tree | 0.67 | 5.46 | 1.00 |
| Random Forest | 0.82 | 4.03 | 0.97 |
| **XGBoost (tuned)** | **0.83** | **3.91** | **0.85** |

The saved deployment artifact was regenerated from the original CSV using the notebook's best XGBoost parameters and the same 21 encoded features. Unlike the exploratory notebook, the deployment training script fits missing-value imputation on the training partition only.

| Deployment model metric | Result |
|---|---:|
| Test R² | 0.8296 |
| Test RMSE | 3.9080 min |
| Test MAE | 3.1116 min |
| Cleaned orders | 45,162 |
| Held-out orders | 9,033 |

RMSE is the root mean squared error, not a guarantee of prediction accuracy. The app uses user-entered conditions, not live traffic or weather, and Haversine distance is straight-line distance rather than road distance.

## Tech stack

Python · Streamlit · Pandas · NumPy · Scikit-learn · XGBoost · Joblib · Plotly

## Run locally

Use Python 3.12. Clone the repository and open its project directory:

```bash
git clone https://github.com/aadi006ip-hub/Food-Delivery-Time-Prediction.git
cd Food-Delivery-Time-Prediction
python -m venv .venv
```

Activate the environment:

- Windows PowerShell: `.venv\Scripts\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

Then install the dependencies and launch the app:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the Local URL printed in your terminal. No API credentials, external database, or runtime model training are required. The model and scaler are bundled as a trusted Joblib artifact.

## Streamlit Community Cloud deployment

1. Publish the app files, including all three `artifacts/` files, to your GitHub repository.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with your GitHub account.
3. Create an app from `aadi006ip-hub/Food-Delivery-Time-Prediction`.
4. Select the branch containing these changes and set the main file to `app.py`.
5. In advanced settings, select Python 3.12. No secrets are required.
6. Deploy; then check the single-order, batch, and model-insights pages.

## Reproduce the model and run tests

```bash
python -m pip install -r requirements-dev.txt
python train_model.py
python -m pytest -q
```

The training script reads the original `Food delivery.csv`, cleans the fields, calculates Haversine distance, removes trips of 100 km or more, splits 80/20 with random state 42, imputes from training rows, ordinal-encodes traffic, one-hot encodes the remaining categorical features, scales the 21-column matrix and fits the tuned XGBoost model. It writes the model, scaler, feature schema, metrics and a small held-out sample. Do not load untrusted Joblib or pickle files.

The original exploratory notebook is preserved. Its first load cell references a Google Colab path; change that to `Food delivery.csv` if you want to run the notebook locally.

## Project structure

```text
Food-Delivery-Time-Prediction/
├── app.py                              # Streamlit UI
├── prediction.py                       # Shared preprocessing and inference
├── train_model.py                      # Reproducible XGBoost training
├── artifacts/
│   ├── delivery_model.joblib           # fitted model, scaler and metadata
│   ├── metrics.json
│   └── holdout_sample.csv
├── tests/
│   ├── test_prediction.py
│   └── test_app.py
├── .streamlit/config.toml
├── .python-version
├── requirements.txt
├── requirements-dev.txt
├── Food_Delivery_Time_Prediction.ipynb  # original EDA and model research
├── Food delivery.csv                    # original dataset
├── README.md
└── LICENSE
```
