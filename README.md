# RiskPulse — Pre-Pricing Credit Risk Assessment Dashboard

RiskPulse is a credit risk screening dashboard designed to evaluate loan and Buy Now, Pay Later (BNPL) applications at pre-approval time—**before an interest rate is quoted or an approval decision is finalized**.

The application combines a supervised machine learning model (Random Forest) trained on application-time applicant features with an explicit, rule-based policy overlay to produce an auditable recommendation: **Approve**, **Manual Review**, or **Decline**.

> **Educational & Demonstration Notice:** RiskPulse is an educational demonstrator trained on a public personal-loan dataset. It is **not** trained on Tamara's internal data, actual commercial BNPL transaction records, or any private lender's customer portfolio. It is not intended for real-world automated credit decisions without calibration, fairness audits, and regulatory review.

---

## Key Capabilities

- **Application-Time Screening:** Restricted exclusively to features available when an applicant applies (age, income, employment duration, home ownership, credit history length, prior default, requested amount, and loan purpose). Post-decision variables such as lender-assigned loan grades and quoted interest rates are strictly excluded.
- **Dual-Signal Architecture:** Clear architectural separation between the machine learning model's default probability estimate and the rule-based policy score.
- **Auditable Policy Overlay:** A transparent, deterministic score: the model's clipped probability plus two small, capped policy premiums (a high loan-to-income ratio and a recorded prior default).
- **Transparent Decisioning:** Deterministic mapping to Approve (< 15%), Manual Review (15%–35%), or Decline (> 35%), accompanied by risk driver identification and actionable next steps.
- **Empirical Model Evaluation:** Evaluated on a hold-out test set (6,482 applicants) across class-imbalance metrics: PR-AUC, default recall, ROC AUC, and Brier score.
- **Dual-Theme Dashboard:** High-contrast Streamlit interface supporting light and dark modes with WCAG AA-compliant contrast ratios.

---

## Technology Stack

| Layer | Technologies |
| --- | --- |
| **Language & Runtime** | Python 3.10+ (tested on Python 3.12) |
| **Machine Learning** | scikit-learn (RandomForestClassifier, Pipeline, ColumnTransformer) |
| **Data Processing** | pandas, NumPy |
| **Artifact Persistence** | joblib, JSON |
| **User Interface** | Streamlit, Apache ECharts (streamlit-echarts) |
| **Testing & QA** | pytest, Playwright / Patchright (headless browser QA) |

---

## Architecture & Project Structure

RiskPulse follows a strict separation of concerns: `app.py` acts solely as a presentation layer, while all risk logic, feature validation, and persistence live in `src/`. Learned transformations are encapsulated inside the persisted scikit-learn pipeline, ensuring training and inference preprocessing never diverge.

```
RiskPulse/
├── app.py                      # Streamlit presentation dashboard
├── train_model.py              # End-to-end training and evaluation pipeline
├── backtest_policy.py          # Back-tests the decision policy against observed defaults
├── requirements.txt            # Runtime dependencies
├── requirements-dev.txt        # Development and testing dependencies
├── .gitignore                  # Git ignore rules for Python, logs, and artifacts
├── .streamlit/
│   └── config.toml             # Theme configuration (light & dark palettes)
├── src/
│   ├── __init__.py
│   ├── config.py               # Paths, feature schemas, blend weights, thresholds
│   ├── features.py             # Input validation and raw model frame assembly
│   ├── risk.py                 # Risk calculations, signal blending, and decision rules
│   ├── data_prep.py            # Row-level cleaning, deduplication, and LTI recomputation
│   └── artifacts.py            # Loaders for pipeline, schema, metrics, and profiles
├── models/
│   ├── risk_pipeline.pkl       # Fitted Pipeline (imputer + one-hot encoder + RandomForest)
│   ├── feature_schema.json     # Feature names, categories, and preprocessing contract
│   ├── metrics.json            # Verified hold-out test set evaluation report
│   ├── precision_recall_curve.png  # Precision-recall curve with the swept thresholds marked
│   └── backup_pre_setc/        # Reference model artifacts from earlier iterations
├── data/
│   ├── credit_risk_dataset.csv # Raw credit risk dataset
│   ├── reference_profiles.csv  # Deduplicated historical dataset for portfolio benchmarking
│   └── clean_credit_risk.csv   # Cleaned dataset copy
├── notebooks/
│   ├── inspect_data.py         # Summary profiling script for the raw dataset
│   └── clean_data.py           # Rebuilds reference profiles from raw data
└── tests/
    ├── test_backtest.py        # Backtest helpers on small synthetic data
    ├── test_model_validity.py  # Pipeline integrity, schema compatibility, boundary tests
    ├── test_stale_flow.py      # Input validation, UI state flow, and zero-income guards
    └── test_theme_contrast.py  # WCAG AA contrast regression suite for light and dark modes
```

---

## Dataset Description & Preprocessing

The model is trained on a public personal-loan credit risk dataset containing applicant demographics, credit bureau variables, and loan characteristics.

### Preprocessing & Data Hygiene (`src/data_prep.py`)

1. **Age Filtering:** Outlier and erroneous records outside the range of 18 to 100 years are excluded.
2. **Deduplication:** Duplicate applicant records are removed prior to splitting.
3. **LTI Recomputation:** Loan-to-income (`loan_percent_income = loan_amnt / person_income`) is recomputed directly from raw values to resolve data entry inconsistencies in the source data.
4. **Train / Test Split:** A stratified 80/20 split (`random_state=42`) is performed **before** fitting any imputers or encoders to prevent data leakage.
5. **In-Pipeline Imputation & Encoding:**
   - Missing numeric values: Median imputation fitted on training data only.
   - Missing categorical values: Mode (`most_frequent`) imputation fitted on training data only.
   - Categorical encoding: `OneHotEncoder` with strict known categories and `handle_unknown="error"`.

### Feature Schema

| Feature Name | Type | Description |
| --- | --- | --- |
| `person_age` | Numeric | Applicant age in years (18–100) |
| `person_income` | Numeric | Annual gross income in USD |
| `person_emp_length` | Numeric | Employment length in years |
| `person_home_ownership` | Categorical | Housing status: `RENT`, `MORTGAGE`, `OWN`, `OTHER` |
| `loan_amnt` | Numeric | Requested loan amount in USD |
| `loan_intent` | Categorical | Purpose: `PERSONAL`, `EDUCATION`, `MEDICAL`, `VENTURE`, `HOMEIMPROVEMENT`, `DEBTCONSOLIDATION` |
| `loan_percent_income` | Numeric | Derived ratio: `loan_amnt / person_income` |
| `cb_person_default_on_file` | Categorical | Bureau record of historical default: `Y` / `N` |
| `cb_person_cred_hist_length` | Numeric | Length of credit history in years |

**Target Variable:** `loan_status` (Binary: `0` = non-default / repaid, `1` = default). Base default rate is 21.87%.

### Explicitly Excluded Features

- `loan_grade`: A post-decision credit grade assigned by the lender, which is 98% collinear with the quoted interest rate.
- `loan_int_rate`: The interest rate quoted by the lender at pricing, i.e., after pre-approval screening.
- `loan_status`: The ground-truth target variable.

---

## Model Evaluation & Performance

The classifier is a `RandomForestClassifier` (100 estimators, default parameters, `random_state=42`) evaluated on a held-out test split of 6,482 applicants.

### Hold-Out Test Metrics (`models/metrics.json`)

| Metric | Verified Value | Interpretation |
| --- | --- | --- |
| **Accuracy** | **88.48%** | Overall correct rate. In an unbalanced dataset (78.12% non-default), accuracy alone is misleading; a naive majority-class classifier reaches 78.12%. |
| **Precision** | **87.74%** | When the model predicts default, it is correct ~88% of the time. |
| **Recall (Default Class)** | **55.01%** | Proportion of actual defaulting borrowers captured at the conventional 0.5 decision threshold (see the threshold table below; the app does not use 0.5). |
| **F1 Score** | **67.62%** | Harmonic mean of precision and recall for the default class. |
| **ROC AUC** | **0.8749** | Discrimination ability across all classification thresholds. |
| **PR-AUC (Average Precision)** | **0.7811** | Primary ranking quality metric under class imbalance (baseline = 0.2188). |
| **Brier Score** | **0.0904** | Mean squared probability error (lower is better). |
| **Test Set Size** | **6,482** | 5,064 non-defaults (`0`) and 1,418 defaults (`1`). |

### Confusion Matrix (Test Split)

- **TN / FP / FN / TP:** `4,955 / 109 / 638 / 780`

| | Predicted Non-Default | Predicted Default |
| --- | --- | --- |
| **Actual Non-Default (`0`)** | 4,955 (TN) | 109 (FP) |
| **Actual Default (`1`)** | 638 (FN) | 780 (TP) |

### Thresholds, Precision-Recall and the Policy Decision

The headline precision, recall, F1 and accuracy above are computed at a decision threshold of **0.5**: an applicant counts as a predicted default when the model probability is at least 50%. That cut-off is a convention, and **the dashboard does not use it**. At 0.5 the model catches 55% of the defaults, so it would miss 45% of them. The table shows how the same hold-out predictions behave at other cut-offs (`threshold_report` in `models/metrics.json`, printed by `train_model.py`):

| Threshold | Precision | Recall | F1 | Applicants flagged |
| --- | --- | --- | --- | --- |
| 0.15 | 44.6% | 82.9% | 58.0% | 40.7% |
| 0.20 | 52.7% | 77.5% | 62.7% | 32.2% |
| 0.25 | 59.7% | 72.5% | 65.5% | 26.6% |
| 0.30 | 66.7% | 67.8% | 67.2% | 22.2% |
| 0.35 | 73.1% | 63.8% | 68.1% | 19.1% |
| 0.40 | 78.4% | 60.9% | 68.6% | 17.0% |
| 0.45 | 82.9% | 58.0% | 68.2% | 15.3% |
| 0.50 | 87.7% | 55.0% | 67.6% | 13.7% |

![Precision-recall curve of the model on the hold-out test set, with the thresholds above marked](models/precision_recall_curve.png)

Lowering the threshold catches more defaults (higher recall) but flags many more applicants who would have repaid (lower precision). F1 is highest around 0.40 and is nearly flat between 0.30 and 0.45, so no single cut-off is "correct": the right one depends on how a missed default compares with a wrongly declined applicant, which is a business decision, not a statistical one.

How this relates to the decision the app shows:

- The policy is not one threshold on the model probability. It applies two cut-offs, 15% and 35%, to the **policy score** (model probability plus the LTI and prior-default premiums), which creates three outcomes: Approve, Manual Review and Decline. The two cut-offs are rows of the table (0.15 and 0.35), but the table scores the model probability alone, not the policy score.
- Read the 0.35 row as "Decline-like" behaviour (precision 73%, recall 64%) and the 0.15 row as "anything other than Approve" (recall 83% at the price of flagging 41% of applicants).
- The measures that describe the decisions the app actually makes are in the **Policy backtest** below (`python backtest_policy.py`): the share of applicants in each band, the default rate inside it, and the defaults that slip through "Approve". Precision and recall at 0.5 describe the classifier, not the policy.
- The PR-AUC (0.7811 against a 0.2188 baseline) summarises the whole curve and is the threshold-free measure to quote for the model.

### Note on Probability Calibration

Random Forest probability outputs (`predict_proba`) represent tree ensemble vote shares and are **not calibrated** probabilities. The model outputs are bounded to `[0.02, 0.98]` as a guardrail. No post-hoc calibration technique (such as Platt scaling or isotonic regression) has been applied in this release.

---

## Decision Architecture: Model Probability vs. Policy Risk Score

RiskPulse distinguishes between statistical estimates and credit policy decisions:

```
[ Applicant Inputs ]
         │
         ├──► [ scikit-learn Pipeline ] ────► Model Default Probability (2% – 98%) [Weight: 100%]
         │
         ├──► [ LTI Calculation ]       ────► LTI Premium Level (0% – 100%)        [Max: +10 pts] ──► Blended Score ──► Decision Rule
         │
         └──► [ Bureau Default Check ]  ────► History Flag (0% or 100%)           [Max: +10 pts]
```

1. **Model Default Probability:** The raw tree vote share from the Random Forest model, clipped to `[0.02, 0.98]`. This is the sole statistically trained and evaluated metric.
2. **Blended Risk Score (Policy Overlay):** An illustrative, rule-based screening score: the model probability plus two explicit premiums, capped at 100%:
   $$\text{Blended Score} = \min\left(1,\; P(\text{Default}) + 0.10 \times \text{Level}_{\text{LTI}} + 0.10 \times \text{Flag}_{\text{Default}}\right)$$
   - $\text{Level}_{\text{LTI}} = \text{clip}\left(\frac{\text{LTI} - 0.30}{0.60 - 0.30},\, 0,\, 1\right)$: zero up to 30% loan-to-income, the full premium from 60%, linear in between. Ordinary ratios add nothing because the model already prices them; in the training data default rates jump at roughly 30% LTI.
   - $\text{Flag}_{\text{Default}} \in \{0.0, 1.0\}$: Binary indicator of past credit default on file.
   - *Design note:* LTI and prior default are already features within the Random Forest model, so the premiums are deliberately small guardrails rather than a second full estimate. An earlier 40/40/20 weighted blend counted the same evidence twice: in a 5-fold out-of-fold backtest it lowered ROC AUC from 0.869 (model alone) to 0.842, made "Approve" unreachable for any LTI above about 15% and for every applicant with a prior default, and approved only 31% of applicants.
3. **Recommendation:** A deterministic mapping from the blended score to an underwriting action:

| Blended Risk Score | Risk Level | Policy Decision | Operational Action |
| --- | --- | --- | --- |
| `< 15.0%` | **Low** | **Approve** | Eligible for automated standard approval. |
| `15.0% – 35.0%` | **Medium** | **Manual Review** | Route to credit analyst; verify income and bank statements. |
| `> 35.0%` | **High** | **Decline** | Request outside policy; suggest smaller amount, shorter tenor, or guarantor. |

**Policy backtest** (5-fold out-of-fold predictions; 32,409 applicants, overall default rate 21.9%):

| Decision | Policy score: share | Policy score: default rate | Policy score: defaults inside | Model only: share | Model only: default rate | Model only: defaults inside |
| --- | --- | --- | --- | --- | --- | --- |
| Approve | 55.2% | 6.3% | 16% | 58.6% | 6.6% | 18% |
| Manual review | 23.7% | 16.8% | 18% | 22.9% | 18.9% | 20% |
| Decline | 21.1% | 68.4% | 66% | 18.5% | 73.8% | 62% |

| Measure | Policy score | Model only |
| --- | --- | --- |
| ROC AUC of the ranking | 0.868 | 0.869 |
| Applicants approved | 55.2% | 58.6% |
| Defaults approved (missed, share of all defaults) | 15.9% | 17.7% |
| Defaults declined (caught, share of all defaults) | 66.0% | 62.5% |
| Good applicants declined (share of non-defaults) | 8.6% | 6.2% |

Bands: Approve below 15%, Manual review up to 35%, Decline above. "Defaults inside" is the share of all observed defaults that fall in that band.

Compared with splitting the same applicants on the model probability alone (same 15%/35% bands), the policy score approves about 3 points fewer applicants (55.2% vs 58.6%), lets through fewer defaults (15.9% vs 17.7% of all defaults) and declines more of them (66.0% vs 62.5%), at the price of declining more applicants who would have repaid (8.6% vs 6.2%). The ranking quality is essentially unchanged (ROC AUC 0.868 vs 0.869). Among applicants with a prior default, 5% reach "Approve" (observed default rate 6.2%), which requires a model probability below about 5%. The premiums and the 15%/35% bands were chosen by hand and evaluated on the same data, so read these figures as a description of the policy's behaviour, not as an out-of-sample guarantee.

Reproduce the tables with `python backtest_policy.py --cv` (out-of-fold predictions, as above) or `python backtest_policy.py` (the hold-out test split used for the metrics in this README). Add `--out reports/policy_backtest.md` to save the markdown.

---

## Installation & Setup

### Prerequisites

- Python 3.10, 3.11, or 3.12 (developed and verified on Python 3.12)
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/RiskPulse.git
cd RiskPulse
```

### 2. Set Up a Virtual Environment

```bash
# macOS / Linux
python3 -m venv venv
source venv/bin/activate

# Windows (PowerShell)
python -m venv venv
venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt

# Optional: Install development and test dependencies
pip install -r requirements-dev.txt
```

---

## Running the Application

Pre-trained model artifacts are included in `models/`, allowing immediate execution without a retraining step:

```bash
streamlit run app.py
```

Once started, navigate to `http://localhost:8501` in your browser.

### Re-training the Model (Optional)

To retrain the Random Forest pipeline and regenerate `models/risk_pipeline.pkl`, `models/feature_schema.json`, and `models/metrics.json`:

```bash
python train_model.py
```

---

## Running the Test Suite

The test suite consists of 47 automated tests covering input validation, pipeline schema adherence, risk blend calculations, stale session detection, and UI theme contrast:

```bash
python -m pytest tests -q
```

### Test Scope

- **`tests/test_model_validity.py` (22 tests):** Verifies feature order, exclusion of post-pricing features (`loan_grade`, `loan_int_rate`), LTI calculation, unknown-category handling, missing-value imputation, decision thresholds, and advice generation.
- **`tests/test_stale_flow.py` (21 tests):** Verifies input validation (zero/negative income rejection, age bounds), fingerprint change detection, and UI session state management.
- **`tests/test_theme_contrast.py` (4 tests):** Validates WCAG AA contrast compliance across all foreground/background color combinations in both light and dark mode palettes.

---

## Known Limitations

- **Dataset Origin:** The model is trained on an open-source personal loan dataset. It does not reflect BNPL micro-instalment behaviors, specific merchant risk categories, or regional economic conditions.
- **Uncalibrated Probabilities:** Output probabilities reflect tree ensemble vote distributions and have not undergone isotonic calibration.
- **Policy Premiums and Bands:** The 10-point premiums, the 30%–60% LTI ramp and the 15%/35% decision bands represent illustrative underwriting heuristics rather than mathematically loss-optimized business boundaries.
- **Session-Only Storage:** Assessment history is stored in Streamlit session memory and resets when the browser session ends.

---

## Disclaimer

RiskPulse is an academic and portfolio demonstrator developed for educational purposes in machine learning and credit risk engineering. It is not licensed lending software, does not constitute financial advice, and should never be used as the sole decision mechanism in commercial lending operations without extensive domain adaptation, bias/fairness auditing, and regulatory compliance validation.
