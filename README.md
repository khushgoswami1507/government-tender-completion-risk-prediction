# Government Tender Completion Risk Prediction

A Machine Learning-based binary classification project that estimates the probability of delay in government infrastructure projects after contractor award and before project execution.

The project includes data analysis, feature engineering, model development, model persistence, a Flask REST API, and an interactive Streamlit dashboard.

> **Important:** This project uses a synthetic dataset created for learning and demonstration. It is not trained on official government tender records and must not be used for actual government procurement decisions.

---

## 1. Project Objective

Government infrastructure projects may experience delays because of factors such as contractor experience, previous project delays, project duration, monsoon exposure, funding status, and site accessibility.

The objective is to develop a binary classification model that predicts whether a project is likely to be:

- **Delayed**
- **On-time**

The model also provides a delay probability and a risk category to support preliminary project screening.

**Prediction stage:** Post-award, before project execution.

## 2. Project Architecture

```text
Synthetic Dataset
       |
       v
Data Understanding & EDA
       |
       v
Data Cleaning & Feature Engineering
       |
       v
Preprocessing Pipeline
       |
       v
Logistic Regression Model
       |
       v
Model Persistence (Joblib)
       |
       v
Flask REST API
       |
       v
Streamlit Dashboard
       |
       +---- Single Prediction
       |
       +---- Batch Prediction
       |
       +---- Risk Analytics
```

## 3. Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn |
| Model Persistence | Joblib |
| Backend API | Flask |
| Frontend | Streamlit |
| Development | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

## 4. Dataset Overview

- Original dataset: 8,512 records
- Exact duplicate records removed: 12
- Records after duplicate removal: 8,500
- Original features: 37
- Final model features: 21
- Target variable: `delay_status`

The dataset contains project, contractor, procurement, funding, geographical, and scheduling information.

### Target Variable

`delay_status` is the binary classification target:

- `Delayed`
- `On-time`

## 5. Data Cleaning and Feature Engineering

Important preprocessing decisions:

- Removed exact duplicate records.
- Standardized inconsistent categorical values.
- Handled invalid and missing date values.
- Investigated repeated tender identifiers and excluded identifiers from model features.
- Excluded actual completion information and other outcome-derived fields to avoid data leakage.
- Excluded execution-stage features that would not be available at prediction time.
- Engineered `contractor_historical_delay_rate` using previous delays and previous projects.
- Extracted planned start year, month, and quarter.
- Excluded unreliable district labels and identifier columns.

### Temporal Train-Test Split

| Dataset | Planned start year | Records |
|---|---|---:|
| Training | 2017–2022 | 6,320 |
| Testing | 2023–2024 | 2,170 |

The planned start date was used as a temporal proxy because an actual award date was unavailable in the synthetic dataset. This is a project limitation.

## 6. Model Development

**Selected algorithm:** Logistic Regression

The preprocessing pipeline includes:

- Numerical features: median imputation and StandardScaler.
- Categorical features: most-frequent imputation and OneHotEncoder.
- ColumnTransformer to combine both preprocessing workflows.
- Logistic Regression for binary classification.

The final model was trained on the training period (2017–2022) and evaluated on the later test period (2023–2024).

### Classification Threshold

The default classification threshold of 0.50 was not suitable for the intended recall-oriented screening objective.

A threshold of **0.20** was selected using the validation period (2022).

This means a project is classified as Delayed when its predicted delay probability is at least 20%.

## 7. Model Evaluation

### Final Test Results

| Metric | Score |
|---|---:|
| Accuracy | 70.88% |
| Precision (Delayed) | 29.34% |
| Recall (Delayed) | 48.01% |
| F1-score (Delayed) | 36.42% |
| ROC-AUC | 67.97% |
| Average Precision | 32.09% |

The model identifies approximately 48% of delayed projects in the test set at the selected threshold.

The relatively low precision means that many projects flagged as delayed are actually on-time. Therefore, predictions should be treated as screening signals, not confirmed outcomes.

## 8. Risk Categorization

The application provides three probability-based risk categories:

| Delay Probability | Risk Category |
|---|---|
| Below 10% | Low |
| 10% to below 20% | Moderate |
| 20% or above | High |

Risk category and predicted status are separate outputs. A project can have a Moderate risk category while still being classified as On-time at the 20% classification threshold.

## 9. Application Features

### Flask REST API

The Flask backend provides:

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | API information |
| `/health` | GET | API and model health |
| `/predict` | POST | Single project prediction |
| `/predict/batch` | POST | Batch project predictions |

Batch prediction supports up to 100 records per request.

### Streamlit Dashboard

The interactive dashboard includes:

1. Executive Dashboard
2. Single Prediction
3. Batch Prediction
4. Risk Analytics
5. About Project

Additional features:

- Light and dark themes
- Individual project prediction
- CSV-based batch prediction
- Probability and risk category display
- Risk distribution visualizations
- Highest-risk project analysis
- Downloadable prediction results

## 10. Project Structure

```text
Government_Tender_Risk_Prediction/
│
├── dataset/
│   ├── government_tender_completion_risk.csv
│   └── batch_test.csv
│
├── notebooks/
│   ├── 01_data_understanding_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_model_persistence_and_prediction.ipynb
│
├── src/
│
├── models/
│   └── logistic_regression_model.joblib
│
├── reports/
│   └── batch_prediction_report.csv
│
├── app/
│   ├── app.py
│   └── streamlit_app.py
│
├── .streamlit/
│   └── config.toml
│
├── .gitignore
├── requirements.txt
└── README.md
```

The trained model artifact is excluded from Git using `.gitignore`. Generate it locally by executing the model persistence workflow in Notebook 03 before starting the application.

## 11. Installation and Setup

### Step 1: Clone the repository

```bash
git clone <your-github-repository-url>
cd Government_Tender_Risk_Prediction
```

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Generate the model artifact

Open and execute:

```text
notebooks/03_model_persistence_and_prediction.ipynb
```

Confirm that the model is saved at:

```text
models/logistic_regression_model.joblib
```

### Step 5: Start Flask API

Open the first terminal:

```bash
python app/app.py
```

The API runs at:

```text
http://127.0.0.1:5000
```

Check its health:

```text
http://127.0.0.1:5000/health
```

### Step 6: Start Streamlit Dashboard

Open a second terminal, activate the same virtual environment, and run:

```bash
streamlit run app/streamlit_app.py
```

The dashboard is available at:

```text
http://localhost:8501
```

Keep the Flask API running while using the Streamlit dashboard.

## 12. Limitations and Future Scope

- The dataset is synthetic and does not represent actual government project records.
- The model's evaluation results are specific to this synthetic dataset.
- Planned start date is used as a proxy for award timing.
- The selected threshold prioritizes identifying delayed projects, which results in false positives.
- The Flask development server is intended for local development, not production deployment.
- The application does not currently include authentication or production monitoring.

Potential future improvements include evaluation on verified real-world data, improved calibration, monitoring, secure deployment, and integration with official project-management systems.

## 13. Disclaimer

This project is developed for educational, portfolio, and demonstration purposes only. Its predictions are experimental and should not be interpreted as official government risk assessments or used as the sole basis for procurement, financial, or administrative decisions.

---

**Project:** Government Tender Completion Risk Prediction
**Problem Type:** Supervised Machine Learning – Binary Classification
**Model:** Logistic Regression
**Backend:** Flask
**Frontend:** Streamlit
