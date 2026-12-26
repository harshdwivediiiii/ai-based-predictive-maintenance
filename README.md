# AI-Based Predictive Maintenance System

An end-to-end Python project for machine-failure classification, unsupervised anomaly detection, ANN failure prediction, and NASA C-MAPSS Remaining Useful Life (RUL) estimation.

The project keeps the two datasets scientifically separate:

- AI4I 2020 is used for exploratory analysis, failure classification, failure-mode classification, anomaly diagnostics, and the ANN.
- NASA C-MAPSS FD001 is used for lifecycle regression and genuine RUL evaluation.

AI4I 2020 has no true RUL labels. This project never derives or fabricates RUL targets from AI4I.

## Objectives

- Detect machine failure risk with imbalance-aware supervised models.
- Identify unusual sensor combinations without using failure labels during detector fitting.
- Predict the AI4I failure-mode flags (`TWF`, `HDF`, `PWF`, `OSF`, and `RNF`) from non-leaking sensor inputs.
- Train a regularized TensorFlow/Keras ANN with class weighting and validation-based threshold selection.
- Estimate RUL from C-MAPSS run-to-failure trajectories with engine-level leakage prevention.
- Provide reusable inference functions and a Streamlit dashboard that reads local artifacts.

## Datasets

### AI4I 2020

Source: [UCI AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)

Place the CSV at:

```text
data/raw/ai4i2020.csv
```

The repository may already contain a local copy. The failure-mode columns are labels, not model features, so they are excluded from the main failure and anomaly pipelines to prevent leakage.

### NASA C-MAPSS FD001

Source: [NASA Prognostics Center of Excellence Data Set Repository](https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository)

Manually place these files at `data/raw/cmapss/`:

```text
train_FD001.txt
test_FD001.txt
RUL_FD001.txt
```

The RUL workflow validates all three files. If any is absent, it reports the missing input and skips RUL training without creating a model.

## Installation

Python 3.11 is recommended.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Training workflows

Run these commands from the repository root in this order:

```bash
python main.py preprocess
python main.py eda
python main.py failure
python main.py failure_modes
python main.py anomaly
python main.py ann
python main.py rul
```

The combined command is also available:

```bash
python main.py all
```

`main.py` only orchestrates the existing modules. The RUL command is safe to run before C-MAPSS is available; it will skip with a clear message.

## Notebook execution order

The canonical notebooks are complete source files and are intentionally not pre-executed:

1. `notebooks/01_data_understanding.ipynb`
2. `notebooks/02_data_preprocessing.ipynb`
3. `notebooks/03_failure_prediction.ipynb`
4. `notebooks/04_anomaly_detection.ipynb`
5. `notebooks/05_ann_model.ipynb`
6. `notebooks/06_rul_prediction.ipynb`

Start Jupyter from the repository root:

```bash
jupyter notebook
```

## Module design

| Module | Responsibility |
| --- | --- |
| `src/config.py` | Central paths, schema constants, bounds, and seeds |
| `src/data_processing.py` | AI4I loading, cleaning, leakage-safe feature engineering, preprocessing, and splits |
| `src/eda.py` | AI4I plots under `reports/figures/` |
| `src/failure_prediction.py` | Cross-validated classical failure models, threshold tuning, metrics, plots, and failure modes |
| `src/anomaly_detection.py` | Unsupervised Isolation Forest, LOF, One-Class SVM, proxy diagnostics, and PCA plots |
| `src/ann_model.py` | Keras ANN training, class weights, callbacks, evaluation, and model saving |
| `src/rul_prediction.py` | C-MAPSS parsing, capped RUL labels, causal rolling features, engine-level split, regressors, plots, and RUL inference |
| `src/prediction.py` | Validated AI4I inference, anomaly consensus, optional ANN, optional C-MAPSS trajectory RUL, and recommendations |

All learned preprocessing objects are fitted inside training pipelines or saved with the model artifact. Test labels are not used for training or model selection. Failure-mode flags remain targets and are never used as predictors.

## Models and evaluation

### Failure classification

The classical workflow compares Logistic Regression, Decision Tree, Random Forest, RBF SVM, and XGBoost when installed, with a majority-class baseline. It uses stratified cross-validation, PR-AUC for model selection, class balancing, out-of-fold F2 threshold tuning, and a final untouched test report containing accuracy, precision, recall, F1, ROC-AUC, PR-AUC, and the confusion matrix.

### Anomaly detection

Isolation Forest, Local Outlier Factor, and One-Class SVM are trained on sensor geometry without `Machine failure` labels. Precision/recall against the available failure flag are shown only as proxy diagnostics; those labels are not ground-truth anomaly annotations.

### ANN

The ANN uses dense ReLU layers, batch normalization, dropout, L2 regularization, sigmoid output, binary cross-entropy, Adam, class weighting, early stopping, and learning-rate reduction. It is saved as `models/ann_model.keras` with its fitted preprocessor.

### RUL

The FD001 training labels are calculated per engine as:

```text
RUL = min(engine_final_cycle - current_cycle, 125)
```

Rolling features are backward-only and the validation split is made by engine ID, so cycles from one engine cannot appear in both training and validation. Linear Regression, Random Forest, XGBoost when available, and a Keras regressor are compared using RMSE, MAE, R², and the asymmetric NASA PHM08 score. `RUL_FD001.txt` is reserved for final test evaluation.

## Dashboard

After training the desired workflows, start Streamlit from the repository root:

```bash
streamlit run dashboard/app.py
```

Pages:

- Project Overview — dataset and artifact availability.
- Dataset Analysis — AI4I quality summary and EDA figures.
- Failure Prediction — manually supplied AI4I sensor reading, failure probability, failure modes, anomaly consensus, and recommendations.
- Anomaly Detection — unsupervised reports and proxy diagnostics.
- RUL Prediction — upload one C-MAPSS engine trajectory and score it with the saved RUL pipeline.
- Model Performance — saved evaluation reports and figures.

The dashboard does not generate fake live measurements. Missing datasets and missing model artifacts are shown as actionable messages.

## Reusable inference

For AI4I failure and anomaly inference:

```python
from src.prediction import predict_machine_health

result = predict_machine_health({
    "Type": "M",
    "Air temperature [K]": 300.0,
    "Process temperature [K]": 310.0,
    "Rotational speed [rpm]": 1500.0,
    "Torque [Nm]": 40.0,
    "Tool wear [min]": 100.0,
})
```

For a trained C-MAPSS artifact, pass a one-engine `pandas.DataFrame` with the standard FD001 columns to `src.rul_prediction.predict_rul_from_artifacts` or `PredictiveMaintenanceSystem.predict_rul`. AI4I rows cannot be passed to the RUL estimator.

## Tests

The tests are intentionally small and do not train models:

```bash
pytest -q
```

They cover physical feature engineering, sensor validation, classification metric structure, capped RUL labels, and engine-level split disjointness.

## Project structure

```text
predictive-maintenance/
├── dashboard/
│   ├── app.py
│   ├── components/
│   └── pages/
├── data/
│   ├── raw/
│   │   └── cmapss/
│   └── processed/
├── models/
├── notebooks/
├── reports/figures/
├── src/
├── tests/
├── main.py
├── requirements.txt
└── README.md
```

## Limitations and future work

- AI4I is a small tabular benchmark and is not a substitute for calibrated plant data.
- The AI4I anomaly evaluation is proxy evaluation because the dataset supplies failure labels, not independent anomaly annotations.
- The current RUL inference endpoint expects a C-MAPSS trajectory and is intentionally separate from the AI4I single-reading endpoint.
- Production use would require sensor calibration, drift monitoring, cost-sensitive threshold governance, model registry/versioning, access control, and plant-specific validation.
- Future extensions could add sequence models, probabilistic RUL intervals, multi-dataset domain adaptation, and authenticated deployment.
# ai-based-predictive-maintenance
