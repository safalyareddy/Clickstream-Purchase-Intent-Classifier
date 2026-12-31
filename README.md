# Clickstream Purchase Intent Classifier

Predicts whether an online shopping session will end in a purchase, and explains
each prediction with SHAP. A tuned Random Forest, trained on 12,330 sessions from
the UCI Online Shoppers Purchasing Intention dataset, is served through a Streamlit
app that verifies its model file and reproduces the training preprocessing exactly.

**Python · scikit-learn · SHAP · Streamlit · pytest**

> **Credit:** the model, its experiments and the first version of the app are by
> [Harshitha724](https://github.com/Harshitha724/Online-shopping-intent-predictor).
> This repository adds the corrected inference pipeline, reliability work, tests
> and documentation. See [What changed from the original](#what-changed-from-the-original).

## Live app

**[clickstream-purchase-intent.streamlit.app](https://clickstream-purchase-intent.streamlit.app/)**

The app sleeps when unused, so the first visit may take a minute to load.

The original version is a separate app at
[online-shopping-intent-predictor.streamlit.app](https://online-shopping-intent-predictor-ngxme7ivmaef6xfbrrtjpx.streamlit.app/).
It runs the original code, so its predictions differ from this repository's.

## Problem

Only about 15% of the sessions in this dataset end in a purchase. Knowing which
visits are likely to convert helps a shop decide where to spend attention, such as
offers or live chat. A score alone is hard to act on, so every prediction comes with
the features that drove it.

Both kinds of error cost something: a false positive spends effort on someone who
was not going to buy, and a false negative misses a buyer. Models were therefore
compared on F1 as well as AUC.

## Dataset

[UCI Online Shoppers Purchasing Intention](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)
(Sakar and Kastro, 2018, CC BY 4.0).

| | Sessions | Share |
|---|---:|---:|
| No purchase | 10,422 | 84.5% |
| Purchase | 1,908 | 15.5% |
| **Total** | **12,330** | |

Each session has page counts and durations, Google Analytics metrics (bounce rate,
exit rate, page value), closeness to a special day, month, visitor type, and
technical codes for browser, operating system, region and traffic source.

## Exploratory findings

Recomputed from the dataset for this README:

- **Page value is the strongest signal.** Its correlation with purchase is 0.49; the
  next strongest feature, exit rate, is -0.21.
- **November converts best**, at 25.4%, although May has the most sessions.
- **New visitors convert more often** than returning ones: 24.9% against 13.9%.
- **Region shows no significant relationship** with purchase (chi-square p = 0.32).
- **Bounce rate and exit rate are nearly redundant**, with a correlation of 0.91.

## Preprocessing and feature engineering

1. Remove 125 duplicate rows, leaving 12,205 sessions.
2. Drop `Region` (no signal) and `BounceRates` (redundant with `ExitRates`).
3. Add `IsHolidaySeason` for November and December.
4. One-hot encode the categorical columns, dropping the first level of each.
5. Split 80/20, stratified on the target: 9,764 training and 2,441 test sessions.
6. Standardize the nine numeric features using training-set statistics.

This gives 60 features. The linear models used a second version of the data, with
skewed features log-transformed and capped at the 99th percentile.

## Model comparison

All results are on the same 2,441-session test set.

| Model | AUC | Precision | Recall | F1 | Verified here |
|---|---:|---:|---:|---:|---|
| **Random Forest** (tuned, `class_weight`) | 0.930 | 0.677 | 0.720 | **0.698** | Yes, published model |
| XGBoost (tuned, `scale_pos_weight`) | **0.938** | 0.557 | 0.848 | 0.672 | No |
| Voting classifier (RF + XGBoost + LR) | 0.934 | 0.580 | 0.785 | 0.667 | No |
| Logistic Regression (balanced baseline) | 0.927 | 0.560 | 0.825 | 0.667 | Yes, refitted |
| AdaBoost (baseline) | 0.920 | 0.690 | 0.605 | 0.644 | Yes, refitted |

The original repository does not include its training code. The Random Forest row was
checked by scoring the published model on the reconstructed test set, and it is
re-checked by the test suite. Logistic Regression and AdaBoost were refitted and
matched to three decimals. The XGBoost and voting results are **as reported by the
original author**: their hyperparameters were not published, so they could not be
reproduced.

### Why Random Forest

XGBoost has the highest AUC (0.938 against 0.930), so it ranks sessions slightly
better overall. At the 0.5 threshold, Random Forest has the highest F1 of the models
listed, with a better balance between precision and recall:

- Random Forest is right about 68% of the sessions it flags and finds 72% of buyers.
- XGBoost finds 85% of buyers, but only 56% of the sessions it flags are buyers.

Random Forest fits the goal of not over-targeting unlikely buyers. If missing a buyer
were the costlier mistake, XGBoost would be the better choice.

### Class imbalance

The original project compared class weighting, SMOTE and random undersampling. It
reports that SMOTE and undersampling raised recall but cost too much precision, and
that undersampling also discarded about 70% of the training data. Class weighting was
kept. These experiments were not re-run here.

## Explainability

SHAP splits each prediction into one contribution per feature. The contributions plus
a base value add up to the model's probability.

**Global:** mean absolute SHAP value over the 500 sample sessions published with the
original project:

| Feature | Mean \|SHAP\| |
|---|---:|
| `PageValues` | 0.227 |
| `ExitRates` | 0.041 |
| `Month_Nov` | 0.034 |
| `ProductRelated_Duration` | 0.028 |
| `ProductRelated` | 0.021 |

Page value has more than five times the influence of the next feature, in line with
the exploratory analysis.

**Local:** the app draws a waterfall plot for each session, labelled with the values
the user entered.

SHAP describes how the model behaves. It does not show that changing a feature would
cause more purchases.

## Architecture

```mermaid
flowchart LR
    R[GitHub Release<br/>final_model.pkl] -->|download, check SHA-256| A[artifacts.py]
    A -->|load once per process| M[Random Forest]
    M --> E[SHAP TreeExplainer]
    F[Streamlit form<br/>app.py] --> V[features.py<br/>validate, encode, scale]
    V --> P[predictor.py]
    M --> P
    E --> P
    P --> O[Prediction and<br/>waterfall plot]
```

- **One process, no backend.** Streamlit runs the model directly.
- **Loaded once.** `st.cache_resource` shares the model and explainer between users,
  and `st.cache_data` keeps the last 128 results.
- **One worker thread** does all scoring and drawing, which keeps memory from growing with
  the number of visitors.
- **Clear failures.** Users see a short message; details go to the server log.

Measured in a local container, which will differ from Streamlit's servers: under a
second for a first prediction with its explanation, and a peak of about 640 MB of memory
after 120 predictions from groups of six simultaneous users.

### Model artifact

The 54 MB model is not stored in Git. On a cold start the app downloads it from the
original project's
[v1.0 release](https://github.com/Harshitha724/Online-shopping-intent-predictor/releases/tag/v1.0),
retrying up to three times, and saves it to `artifacts/`.

A pickle can run code when it is loaded, so the file is opened only if its SHA-256
matches the value pinned in `purchase_intent/artifacts.py`. A corrupted copy is
downloaded again. If no valid copy is available, the app says so and does not fall
back to another model.

The release also has a `shap_explainer.pkl`. The app builds the explainer from the
model instead: the SHAP values are identical, and it avoids an 80 MB download.

## Run locally

Requires Python 3.12 or later; tested on 3.12 and 3.14.

```bash
git clone https://github.com/safalyareddy/Clickstream-Purchase-Intent-Classifier.git
cd Clickstream-Purchase-Intent-Classifier
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The first start needs internet access to download the model.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use the real published model and cover:

- **Metrics:** all 2,441 test sessions, in raw units, go through the app's own
  preprocessing and must score the AUC, precision, recall and F1 in the table above.
- **Features:** column order, encoding, scaling and rejection of invalid input.
- **Explanations:** SHAP contributions add up to the predicted probability.
- **Artifacts:** checksum mismatch, corrupted cache, retries, and no loading of
  unverified files.
- **Charts:** bars add up to the prediction, and drawing survives other users' activity.
- **App:** cold start, a full prediction, invalid input, and model or chart failures.

GitHub Actions runs them on Python 3.12 and 3.14, on pull requests and on pushes to
`main`.

### Reproducing the preprocessing

`purchase_intent/preprocessing.json` holds the column order and scaler statistics.
To rebuild it, download the dataset CSV from UCI and run:

```bash
python -m scripts.build_preprocessing data/online_shoppers_intention.csv
```

Adding `--verify path/to/X_train.csv`, with the file from the original repository,
checks that the result matches the original training matrix.

## Deployment

The app is set up for the free tier of
[Streamlit Community Cloud](https://share.streamlit.io/). It needs no secrets.

1. Sign in at [share.streamlit.io](https://share.streamlit.io/) with GitHub.
2. Choose **Create app**, then deploy from an existing GitHub repository.
3. Select this repository, branch `main`, and main file `app.py`.
4. Choose **Deploy** and wait for the dependencies to install.

Free apps go to sleep after 12 hours without traffic. The next visitor wakes the app,
which may need to download the model again.

The model was saved with `scikit-learn` 1.6.1, which has no prebuilt package for Python
3.14, which new Streamlit apps may use. The app pins 1.7.2 instead, which gives
identical probabilities for all 2,441 test sessions. Release 1.10 cannot load the model.

## Repository structure

```
├── app.py                        Streamlit interface
├── purchase_intent/
│   ├── artifacts.py              Model download, verification and loading
│   ├── charts.py                 Waterfall chart of an explanation
│   ├── features.py               Input validation, encoding and scaling
│   ├── predictor.py              Prediction and SHAP explanation
│   └── preprocessing.json        Column order and scaler statistics
├── scripts/
│   └── build_preprocessing.py    Rebuilds preprocessing.json and the test data
├── tests/
│   └── fixtures/                 Held-out sessions from the UCI dataset
├── .github/workflows/tests.yml   Continuous integration
├── .streamlit/config.toml        Streamlit settings
├── requirements.txt              Pinned runtime dependencies
└── requirements-dev.txt          Adds pytest
```

## What changed from the original

- **Inputs are now standardized.** The model was trained on standardized features, but
  the original app gave it raw values. On the test set, raw inputs score 0.666 AUC and
  0.141 F1, against 0.930 and 0.698 with the correct preprocessing. The model itself is
  unchanged.
- **Hidden fields match their description.** Browser, operating system and traffic type
  now use the most common values, as the form says.
- **Dependencies are pinned**, and the unused `xgboost` was removed.
- **The model file is verified** before loading.
- **Training CSVs are not included.** The app only used one of them for its column
  names, which are now in `preprocessing.json`.

## Limitations and future work

- **Single split.** Results come from one 80/20 split. Cross-validated final metrics
  would show how much they vary.
- **Threshold and model choice.** Both were compared on the test set, so the reported F1
  may be slightly optimistic.
- **Uncalibrated probabilities.** Class weighting distorts them, so treat the output as
  a relative score. Calibration has not been done.
- **Page value may not be known early.** It is derived from transactions, so its
  usefulness for scoring a visit in progress needs checking.
- **`IsHolidaySeason` groups unlike months.** December converts at only 12.5%, below
  the overall average.
- **Limited data.** The dataset covers one year and has no January or April sessions.
- **Training code is not available,** so the model cannot be fully rebuilt from this
  repository.
- **External model hosting.** The model depends on the original project's release
  staying online.
