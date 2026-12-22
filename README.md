# RiskPulse — Pre-Pricing Credit Risk Assessment Dashboard

<p align="center">
  <a href="https://youtu.be/4xqm7oYRtus" title="Watch the RiskPulse demo on YouTube">
    <img src="assets/riskpulse-demo-thumbnail.png" alt="Watch the RiskPulse demo video on YouTube (1 minute)" width="720">
  </a>
  <br>
  <em>Watch the 1-minute demo on YouTube</em>
</p>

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
- **Careful Input Handling:** Numeric fields are text inputs that accept `12000`, `12,000`, `12 000` and Arabic-Indic digits, and refuse ambiguous forms such as `5,5` or `60.000` instead of guessing. Values the model never saw during training (for example a loan far above the dataset's maximum) are accepted but flagged with a warning, because the model can only extrapolate there.
- **Dual-Theme Dashboard:** Streamlit interface supporting light and dark modes. An automated test checks the palette against WCAG AA (4.5:1 for text); the one known exception is the light theme's primary accent on the page background (4.33:1).

---

## Technology Stack

| Layer | Technologies |
| --- | --- |
| **Language & Runtime** | Python 3.12+ (the pinned library versions require it) |
| **Machine Learning** | scikit-learn (RandomForestClassifier, Pipeline, ColumnTransformer) |
| **Data Processing** | pandas, NumPy |
| **Artifact Persistence** | joblib, JSON |
| **User Interface** | Streamlit (including its native Apache ECharts chart) |
| **Testing & QA** | pytest, Streamlit `AppTest` (UI state and input-flow tests) |

---

## Architecture & Project Structure

RiskPulse follows a strict separation of concerns: `app.py` acts solely as a presentation layer, while all risk logic, feature validation, and persistence live in `src/`. Learned transformations are encapsulated inside the persisted scikit-learn pipeline, ensuring training and inference preprocessing never diverge.

```
RiskPulse/
├── app.py                      # Streamlit presentation dashboard
├── train_model.py              # End-to-end training and evaluation pipeline
├── tune_model.py               # Cross-validated RandomForest regularisation search
├── backtest_policy.py          # Back-tests the decision policy against observed defaults
├── requirements.txt            # Runtime dependencies
├── requirements-dev.txt        # Development and testing dependencies
├── .gitignore                  # Git ignore rules for Python, logs, and artifacts
├── .gitattributes              # Line endings: LF for every text file
├── .editorconfig               # Editor settings: UTF-8 and LF
├── assets/
│   └── riskpulse-demo-thumbnail.png  # Thumbnail linking to the demo video in the README
├── riskpulse-logo-horizontal-reversed.svg  # Brand logo used by the app
├── .devcontainer/
│   └── devcontainer.json       # Dev container / Codespaces setup that installs the requirements and starts the app
├── .streamlit/
│   └── config.toml             # Theme configuration (light & dark palettes)
├── src/
│   ├── __init__.py
│   ├── config.py               # Paths, feature schemas, blend weights, thresholds
│   ├── features.py             # Input parsing and validation, training-range warnings, model frame assembly
│   ├── risk.py                 # Risk calculations, signal blending, and decision rules
│   ├── data_prep.py            # Row-level cleaning, deduplication, and LTI recomputation
│   └── artifacts.py            # Loaders for pipeline, schema, metrics, and profiles
├── models/
│   ├── risk_pipeline.pkl       # Fitted Pipeline (imputer + one-hot encoder + RandomForest)
│   ├── feature_schema.json     # Feature names, categories, training ranges, and preprocessing contract
│   ├── metrics.json            # Verified hold-out test set evaluation report
│   ├── precision_recall_curve.png  # Precision-recall curve with the swept thresholds marked
│   └── tuning_results.json     # All tuned configurations and the chosen one
├── data/
│   ├── credit_risk_dataset.csv # Raw credit risk dataset
│   └── reference_profiles.csv  # Loan-to-income of 32,409 historical applicants (one column) for the portfolio view
├── notebooks/
│   ├── inspect_data.py         # Summary profiling script for the raw dataset
│   └── clean_data.py           # Rebuilds reference profiles from raw data
└── tests/
    ├── test_advice_wording.py  # Advice text only names levers the assessment really uses
    ├── test_backtest.py        # Backtest helpers on small synthetic data
    ├── test_chart_colors.py    # Contribution-chart bar colour per theme
    ├── test_input_messages.py  # Each input problem is reported once (inline or page-level)
    ├── test_logo_theme.py      # The logo is re-inked per theme, not recoloured by CSS
    ├── test_model_validity.py  # Pipeline integrity, schema compatibility, boundary tests
    ├── test_number_parsing.py  # Accepted and refused numeric text formats
    ├── test_stale_flow.py      # Input validation, UI state flow, and zero-income guards
    ├── test_theme_contrast.py  # WCAG AA contrast regression suite for light and dark modes
    ├── test_theme_tokens.py    # Theme colours follow the Streamlit theme, not the OS preference
    └── test_training_range.py  # Training-range warnings for out-of-distribution inputs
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

**Target Variable:** `loan_status` (Binary: `0` = non-default / repaid, `1` = default). Base default rate is 21.87% (cleaned dataset, 32,409 applicants).

### Training Ranges and Input Warnings

The app accepts any value that passes validation (for example, ages 18–100), but a Random Forest cannot learn beyond the data it saw. The range of every numeric feature in the training split is recorded in `models/feature_schema.json` (`numeric_ranges`), and the dashboard shows a warning, without blocking the assessment, when an application falls outside it:

| Feature | Training range |
| --- | --- |
| `person_age` | 20 – 94 |
| `person_income` | 4,080 – 2,039,784 |
| `person_emp_length` | 0 – 38 |
| `loan_amnt` | 500 – 35,000 |
| `loan_percent_income` | 0.2% – 83% |
| `cb_person_cred_hist_length` | 2 – 30 |

Inside these ranges the probability is an interpolation of historical behaviour; outside them it is an extrapolation and should be treated with caution.

### Explicitly Excluded Features

- `loan_grade`: A post-decision credit grade assigned by the lender, which is 98% collinear with the quoted interest rate.
- `loan_int_rate`: The interest rate quoted by the lender at pricing, i.e., after pre-approval screening.
- `loan_status`: The ground-truth target variable.

---

## Model Evaluation & Performance

The classifier is a `RandomForestClassifier` (100 estimators, `max_depth=12`, `min_samples_leaf=5`, `random_state=42`; the two regularisation settings were chosen by cross-validation, see below) evaluated on a held-out test split of 6,482 applicants.

### Hold-Out Test Metrics (`models/metrics.json`)

| Metric | Verified Value | Interpretation |
| --- | --- | --- |
| **Accuracy** | **88.35%** | Overall correct rate. In an unbalanced dataset (78.12% non-default), accuracy alone is misleading; a naive majority-class classifier reaches 78.12%. |
| **Precision** | **92.77%** | When the model predicts default, it is correct ~93% of the time. |
| **Recall (Default Class)** | **50.71%** | Proportion of actual defaulting borrowers captured at the conventional 0.5 decision threshold (see the threshold table below; the app does not use 0.5). |
| **F1 Score** | **65.57%** | Harmonic mean of precision and recall for the default class. |
| **ROC AUC** | **0.8781** | Discrimination ability across all classification thresholds. |
| **PR-AUC (Average Precision)** | **0.7868** | Primary ranking quality metric under class imbalance (baseline = 0.2188). |
| **Brier Score** | **0.0902** | Mean squared probability error (lower is better). |
| **Test Set Size** | **6,482** | 5,064 non-defaults (`0`) and 1,418 defaults (`1`). |

### Confusion Matrix (Test Split)

- **TN / FP / FN / TP:** `5,008 / 56 / 699 / 719`

| | Predicted Non-Default | Predicted Default |
| --- | --- | --- |
| **Actual Non-Default (`0`)** | 5,008 (TN) | 56 (FP) |
| **Actual Default (`1`)** | 699 (FN) | 719 (TP) |

### Thresholds, Precision-Recall and the Policy Decision

The headline precision, recall, F1 and accuracy above are computed at a decision threshold of **0.5**: an applicant counts as a predicted default when the model probability is at least 50%. That cut-off is a convention, and **the dashboard does not use it**. At 0.5 the model catches 51% of the defaults, so it would miss 49% of them. The table shows how the same hold-out predictions behave at other cut-offs (`threshold_report` in `models/metrics.json`, printed by `train_model.py`):

| Threshold | Precision | Recall | F1 | Applicants flagged |
| --- | --- | --- | --- | --- |
| 0.15 | 46.7% | 80.5% | 59.1% | 37.7% |
| 0.20 | 58.2% | 73.8% | 65.1% | 27.7% |
| 0.25 | 68.9% | 67.6% | 68.3% | 21.5% |
| 0.30 | 75.7% | 63.5% | 69.0% | 18.3% |
| 0.35 | 80.2% | 59.9% | 68.6% | 16.4% |
| 0.40 | 85.8% | 56.6% | 68.2% | 14.4% |
| 0.45 | 89.0% | 53.7% | 67.0% | 13.2% |
| 0.50 | 92.8% | 50.7% | 65.6% | 12.0% |

![Precision-recall curve of the model on the hold-out test set, with the thresholds above marked](models/precision_recall_curve.png)

Lowering the threshold catches more defaults (higher recall) but flags many more applicants who would have repaid (lower precision). F1 is highest at 0.30 and stays within about one point of that from 0.25 to 0.40, so no single cut-off is "correct": the right one depends on how a missed default compares with a wrongly declined applicant, which is a business decision, not a statistical one.

How this relates to the decision the app shows:

- The policy is not one threshold on the model probability. It applies two cut-offs, 15% and 35%, to the **policy score** (model probability plus the LTI and prior-default premiums), which creates three outcomes: Approve, Manual Review and Decline. The two cut-offs are rows of the table (0.15 and 0.35), but the table scores the model probability alone, not the policy score.
- Read the 0.35 row as "Decline-like" behaviour (precision 80%, recall 60%) and the 0.15 row as "anything other than Approve" (recall 81% at the price of flagging 38% of applicants).
- The measures that describe the decisions the app actually makes are in the **Policy backtest** below (`python backtest_policy.py`): the share of applicants in each band, the default rate inside it, and the defaults that slip through "Approve". Precision and recall at 0.5 describe the classifier, not the policy.
- The PR-AUC (0.7868 against a 0.2188 baseline) summarises the whole curve and is the threshold-free measure to quote for the model.

### Regularisation and Model Size (`tune_model.py`)

The first version used a fully grown forest (`max_depth=None`, `min_samples_leaf=1`): its training ROC AUC was 1.000 (it memorised the training set) and the pickled pipeline was 54.8 MB. `tune_model.py` cross-validates a small grid (3 values of `max_depth` × 6 of `min_samples_leaf`, 5 folds) on the **training split only**; the test split is not touched. The rule is the smallest pickle among the configurations whose mean cross-validated PR-AUC is within one standard error of the best. Selected rows (all 18 are in `models/tuning_results.json`):

| max_depth | min_samples_leaf | CV PR-AUC | Train ROC AUC | Pickle size | |
| --- | --- | --- | --- | --- | --- |
| none | 1 | 0.7680 (±0.0036) | 1.000 | 54.8 MB | original |
| none | 5 | 0.7775 (±0.0036) | 0.980 | 21.9 MB | best CV PR-AUC |
| 12 | 1 | 0.7771 (±0.0045) | 0.946 | 11.0 MB |  |
| 12 | 5 | 0.7763 (±0.0044) | 0.928 | 8.0 MB | **chosen** |
| 12 | 10 | 0.7745 (±0.0042) | 0.916 | 6.2 MB |  |
| 12 | 20 | 0.7706 (±0.0044) | 0.902 | 4.4 MB |  |

Every regularised setting scored at least as well as the original in cross-validation. The chosen one is the smallest that stays within one standard error of the best. On the untouched hold-out split, before and after:

| | Fully grown forest | Chosen (`max_depth=12`, `min_samples_leaf=5`) |
| --- | --- | --- |
| ROC AUC | 0.8749 | 0.8781 |
| PR-AUC | 0.7811 | 0.7868 |
| Brier score | 0.0904 | 0.0902 |
| Train ROC AUC | 1.000 | 0.928 |
| Pickle size | 54.8 MB | 8.0 MB |
| Precision / recall at 0.5 | 87.7% / 55.0% | 92.8% / 50.7% |

The threshold-free measures improve slightly and the file is about 85% smaller. The gain in PR-AUC is modest (about the size of the fold-to-fold spread), so the main benefits are the smaller artifact and a model that no longer memorises. Precision and recall at 0.5 moved in opposite directions because the regularised forest produces smoother, less extreme probabilities, so fewer applicants reach 0.5: this is a shift along the same curve, not a loss of ranking quality (see the threshold table above).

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
   - *Design note:* LTI and prior default are already features within the Random Forest model, so the premiums are deliberately small guardrails rather than a second full estimate. An earlier 40/40/20 weighted blend counted the same evidence twice: in a 5-fold out-of-fold backtest it lowered ROC AUC from 0.873 (model alone) to 0.833, made "Approve" unreachable for any LTI above about 15% and for every applicant with a prior default, and approved only 31% of applicants.
3. **Recommendation:** A deterministic mapping from the blended score to an underwriting action:

| Blended Risk Score | Risk Level | Policy Decision | Operational Action |
| --- | --- | --- | --- |
| `< 15.0%` | **Low** | **Approve** | Eligible for automated standard approval. |
| `15.0% – 35.0%` | **Medium** | **Manual Review** | Route to credit analyst; verify income and bank statements. |
| `> 35.0%` | **High** | **Decline** | Request outside policy; suggest a smaller loan amount or a guarantor. |

**Policy backtest** (5-fold out-of-fold predictions; 32,409 applicants, overall default rate 21.9%):

| Decision | Policy score: share | Policy score: default rate | Policy score: defaults inside | Model only: share | Model only: default rate | Model only: defaults inside |
| --- | --- | --- | --- | --- | --- | --- |
| Approve | 59.2% | 6.7% | 18% | 62.2% | 6.9% | 20% |
| Manual review | 21.7% | 18.7% | 19% | 21.5% | 21.1% | 21% |
| Decline | 19.2% | 72.2% | 63% | 16.3% | 79.8% | 60% |

| Measure | Policy score | Model only |
| --- | --- | --- |
| ROC AUC of the ranking | 0.869 | 0.873 |
| Applicants approved | 59.2% | 62.2% |
| Defaults approved (missed, share of all defaults) | 18.2% | 19.6% |
| Defaults declined (caught, share of all defaults) | 63.3% | 59.7% |
| Good applicants declined (share of non-defaults) | 6.8% | 4.2% |

Bands: Approve below 15%, Manual review up to 35%, Decline above. "Defaults inside" is the share of all observed defaults that fall in that band.

Compared with splitting the same applicants on the model probability alone (same 15%/35% bands), the policy score approves about 3 points fewer applicants (59.2% vs 62.2%), lets through fewer defaults (18.2% vs 19.6% of all defaults) and declines more of them (63.3% vs 59.7%), at the price of declining more applicants who would have repaid (6.8% vs 4.2%). Its ranking is slightly weaker than the model's (ROC AUC 0.869 vs 0.873): the premiums add policy emphasis, not information. Among applicants with a prior default, 2% reach "Approve" (observed default rate 1.8%), which requires a model probability below about 5%. The premiums and the 15%/35% bands were chosen by hand and evaluated on the same data, so read these figures as a description of the policy's behaviour, not as an out-of-sample guarantee.

Reproduce the tables with `python backtest_policy.py --cv` (out-of-fold predictions, as above) or `python backtest_policy.py` (the hold-out test split used for the metrics in this README). Add `--out reports/policy_backtest.md` to save the markdown.

---

## Installation & Setup

### Prerequisites

- Python 3.12 or newer (the pinned `numpy` requires it; developed and verified on Python 3.12)
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/ShahadAlmalki-cs/RiskPulse.git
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

**Library versions are pinned on purpose.** `scikit-learn`, `pandas`, `numpy` and `joblib` are fixed in `requirements.txt` to the exact versions the saved model was trained with, and `models/feature_schema.json` records the same versions (`library_versions`). A pickled scikit-learn pipeline has no guarantee of loading, or of predicting the same values, under another scikit-learn version. So `load_pipeline()` compares the installed versions with the recorded ones **before** it opens the pickle:

| Library | Rule | On mismatch |
| --- | --- | --- |
| `scikit-learn` | exactly the recorded version | error; the app shows "Library versions do not match the model" |
| `numpy` | same major version (pickles are not portable between 1.x and 2.x) | error |
| `pandas`, `joblib` | any version | warning only |

If you change a pin, retrain with `python train_model.py`; it rewrites `feature_schema.json` with the versions it ran under. The tests fail if `requirements.txt` and the schema drift apart.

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

The suite covers input parsing and validation, pipeline schema adherence, risk blend calculations, advice wording, stale session detection, and UI theme handling. Install the development dependencies first (`pip install -r requirements-dev.txt`), then run:

```bash
python -m pytest tests -q
```

The number of collected tests is printed at the end of the run; it is not repeated here so it cannot drift as tests are added.

### Test Scope

- **`tests/test_model_validity.py`:** Verifies feature order, exclusion of post-pricing features (`loan_grade`, `loan_int_rate`), LTI calculation, unknown-category handling, missing-value imputation, decision thresholds, advice generation, and that the pinned library versions match the saved model.
- **`tests/test_stale_flow.py`:** Verifies input validation (zero/negative income rejection, age bounds), fingerprint change detection, and UI session state management, by running the app with Streamlit's `AppTest`.
- **`tests/test_input_messages.py`:** Verifies that an unreadable or ambiguous value is reported once under its field, and a range error once in the page-level notice.
- **`tests/test_number_parsing.py`:** Verifies which numeric texts are accepted (`12,000`, `12 000`, Arabic-Indic digits) and which are refused (`5,5`, `60.000`, `nan`).
- **`tests/test_training_range.py`:** Verifies that the schema records the training ranges and that out-of-range inputs produce a warning.
- **`tests/test_advice_wording.py`:** Verifies that the advice text does not mention levers the assessment does not use (such as a loan tenor).
- **`tests/test_backtest.py`:** Verifies the policy back-test helpers on small synthetic data.
- **`tests/test_theme_contrast.py`:** Validates WCAG AA contrast across the foreground/background pairs of both palettes (the light theme's primary accent on the page background is a documented exception at 4.33:1).
- **`tests/test_theme_tokens.py`, `tests/test_logo_theme.py`, `tests/test_chart_colors.py`:** Check that theme-dependent colours follow the Streamlit theme (not the operating-system preference), that the logo is not recoloured twice, and that chart bars use the theme's primary colour.

---

## Known Limitations

- **Dataset Origin:** The model is trained on an open-source personal loan dataset. It does not reflect BNPL micro-instalment behaviors, specific merchant risk categories, or regional economic conditions.
- **Uncalibrated Probabilities:** Output probabilities reflect tree ensemble vote distributions and have not undergone isotonic calibration.
- **Extrapolation Outside the Training Data:** Inputs beyond the training ranges (for example a loan above 35,000 or an age under 20) are accepted with a warning, but the model's probability there is not supported by data.
- **Policy Premiums and Bands:** The 10-point premiums, the 30%–60% LTI ramp and the 15%/35% decision bands represent illustrative underwriting heuristics rather than mathematically loss-optimized business boundaries.
- **Session-Only Storage:** Assessment history is stored in Streamlit session memory and resets when the browser session ends.

---

## Disclaimer

RiskPulse is an academic and portfolio demonstrator developed for educational purposes in machine learning and credit risk engineering. It is not licensed lending software, does not constitute financial advice, and should never be used as the sole decision mechanism in commercial lending operations without extensive domain adaptation, bias/fairness auditing, and regulatory compliance validation.
