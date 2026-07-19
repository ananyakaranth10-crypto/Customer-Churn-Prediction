# Customer Churn Prediction

A web app that predicts whether a telecom customer is likely to churn, based on their
subscription, service, and billing details. Built with Flask and a scikit-learn
Random Forest classifier, trained on the IBM Telco Customer Churn dataset.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Flask](https://img.shields.io/badge/Flask-3.0-black)
![scikit--learn](https://img.shields.io/badge/scikit--learn-1.5-orange)

---

## Overview

Given 19 attributes about a customer — demographics, phone/internet services, contract
type, and billing — the app returns:

- A **churn / no-churn prediction**
- A **confidence score** for that prediction
- A **risk level** (Low / Medium / High)
- The underlying **churn probability**

The interface is a single-page form: fill in a customer's details, click **Predict
Customer Churn**, and the result panel updates in place.

## Model

| | |
|---|---|
| Algorithm | Random Forest (`scikit-learn`) |
| Dataset | [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (7,043 customers) |
| Accuracy | 76.93% |
| ROC-AUC | 0.834 |

**Classification report** (held-out 20% test split):

| | Precision | Recall | F1 |
|---|---|---|---|
| No Churn | 0.87 | 0.80 | 0.84 |
| Churn | 0.55 | 0.68 | 0.61 |

Class weights were balanced during training to account for the dataset's ~73/27
no-churn/churn imbalance, which is why recall on the churn class is prioritized over
raw accuracy — missing an at-risk customer is costlier than a false alarm in a
retention context.

## Tech stack

- **Backend:** Python, Flask
- **Model:** scikit-learn (`RandomForestClassifier`)
- **Data processing:** Pandas
- **Frontend:** HTML, CSS (no external framework), Jinja2 templates

## Project structure

```
.
├── app.py                                    # Flask app: routes, preprocessing, inference
├── train_model.py                            # Training script: cleans data, trains, saves model
├── model.sav                                  # Trained Random Forest model (joblib)
├── columns.pkl                                # Training-time feature columns
├── first_telc.csv                             # Reference rows used to align live requests
├── WA_Fn-UseC_-Telco-Customer-Churn.csv       # Source dataset
├── requirements.txt
├── templates/
│   ├── base.html
│   └── home.html
└── static/
    └── css/
        └── style.css
```

## Setup

```bash
# 1. Clone the repo and move into it
git clone <repo-url>
cd Customer-Churn-Prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Retrain the model from scratch
python train_model.py

# 4. Run the app
python app.py
```

Then open **http://127.0.0.1:8000** in your browser.

## How prediction works

1. The form submits 19 fields to `/` via `POST`.
2. `app.py` merges the submitted row with a small reference dataset (`first_telc.csv`)
   so that one-hot encoding produces a consistent set of columns.
3. `tenure` is bucketed into 6-month-aligned groups (`tenure_group`), matching the
   bucketing used during training.
4. The row is one-hot encoded and reindexed onto the exact column set the model was
   trained on (`columns.pkl`), filling any missing columns with 0.
5. The model returns a churn probability, which is converted into a prediction,
   confidence score, and risk tier (Low <35%, Medium 35–65%, High ≥65%).

## Notes on data leakage / evaluation

Earlier iterations of this project's exploratory notebook used SMOTEENN oversampling
and evaluated on the resampled (synthetic) test set, which inflates reported metrics.
The current `train_model.py` evaluates only on a real, untouched, stratified 20%
holdout split, and uses class weighting instead of resampling to handle imbalance.

## License

For educational/portfolio use.
