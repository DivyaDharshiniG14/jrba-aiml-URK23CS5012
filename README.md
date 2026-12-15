# Malligai Fibernet (MFN) — Customer Churn & Support Ticket ML Project

Practical AI/ML Developer assessment project (**JRBA Section 2**, Register Number: `URK23CS5012`) built for **Malligai Fibernet (MFN)**, a fictional Madurai broadband provider.

The repository implements an end-to-end, leak-free Python machine learning workflow that runs locally on a standard Windows laptop without a GPU or paid APIs:
1. **Data cleaning & exploratory data analysis** on messy customer records (`prep.py`).
2. **Customer churn prediction, cross-validation, leakage auditing, and fairness evaluation** (`train.py`, `MODEL_CARD.md`).
3. **NLP WhatsApp/Tanglish support-ticket classification** with low-confidence human escalation (`tickets.py`).
4. **Debugging, automated testing, and CI** (`ml_utils.py`, `tests/test_ml.py`, `BUGS.md`, `.github/workflows/tests.yml`).

---

## Project Structure

```text
jrba-aiml-URK23CS5012/
├── .github/
│   └── workflows/
│       └── tests.yml        # GitHub Actions CI workflow (Python 3.12 + pytest)
├── data/
│   ├── customers.csv        # Raw customer records (621 rows, 13 columns)
│   └── tickets.csv          # Support tickets dataset (240 rows, 3 columns)
├── tests/
│   └── test_ml.py           # 18 pytest unit and integration tests
├── .gitignore               # Excludes .venv/, __pycache__/, out/
├── BUGS.md                  # Root-cause log for the 6 ml_utils.py bugs
├── MODEL_CARD.md            # Churn model documentation, business trade-off & fairness
├── README.md                # Project guide and command reference
├── ml_utils.py              # Debugged ML helper utilities (6 incremental fixes)
├── prep.py                  # Task 1: Customer CSV cleaning & EDA chart generation
├── requirements.txt         # Third-party Python dependencies
├── tickets.py               # Task 3: TF-IDF + MultinomialNB ticket classifier & CLI
└── train.py                 # Task 2: Churn pipelines, 5-fold CV, leakage & fairness
```

---

## Datasets

| File | Rows | Columns | Purpose |
|---|---:|---:|---|
| `data/customers.csv` | 621 | 13 | Customer demographics/plan (`customer_id`, `area`, `area_type`, `plan`, `monthly_fee`, `tenure_months`), service/billing signals (`avg_speed_mbps`, `outages_last_3m`, `support_calls_last_3m`, `late_payments_last_6m`, `payment_mode`, `final_bill_raised`), and target (`churned`). |
| `data/tickets.csv` | 240 | 3 | Customer complaints (`ticket_id`, `text`, `category`) in English and Tanglish across 4 categories: `billing` (68), `installation` (46), `no_connection` (66), and `slow_speed` (60). |

*(Both starter CSV files are preserved unmodified.)*

---

## Modules Overview

| Module | Key Functions / Constants | Responsibility |
|---|---|---|
| `prep.py` | `load_raw`, `clean_customers`, `churn_rate_by`, `main` | Applies cleaning rules R1–R8 in order (621 → 600 rows), computes grouped churn rates, exports `out/customers_clean.csv`, and generates `out/eda.png`. |
| `train.py` | `NUMERIC`, `CATEGORICAL`, `FEATURES`, `TARGET`, `split_data`, `build_pipeline`, `evaluate`, `group_report`, `main` | Trains `baseline`, `logistic`, `logistic_balanced`, `tree`, and a separate `leakage` experiment (`final_bill_raised`), computes 5-fold CV F1, audits `area_type` fairness, and writes `out/metrics.json`. |
| `tickets.py` | `CATEGORIES`, `clean_text`, `build_text_model`, `train_and_evaluate`, `top_words`, `predict_ticket`, `main` | Builds a `TfidfVectorizer` (`ngram_range=(1, 2)`) + `MultinomialNB(alpha=0.1)` pipeline, evaluates a 75/25 split, extracts top n-grams, and flags low-confidence inputs (`< 0.50`) as `needs_human`. |
| `ml_utils.py` | `LABELS`, `encode_labels`, `split_and_scale`, `apply_threshold`, `confusion_counts`, `precision_recall`, `f1` | Reusable ML helper module debugged across 6 individual `Fix:` commits. |

---

## Technologies Used

* **Python**: 3.13 locally (compatible with Python 3.12 in GitHub Actions)
* **Libraries**: `pandas`, `scikit-learn`, `matplotlib`, `pytest` (plus standard library modules `argparse`, `json`, `pathlib`, `re`, `sys`)
* **Version Control & CI**: Git and GitHub Actions

---

## Setup & Installation (Windows)

Run all commands from the repository root (`jrba-aiml-URK23CS5012/`):

```powershell
# 1. Create a virtual environment (if not already present)
python -m venv .venv

# 2. Activate the virtual environment (Windows PowerShell)
.venv\Scripts\Activate.ps1
# (Or in Command Prompt: .venv\Scripts\activate.bat)

# 3. Install required packages
pip install -r requirements.txt
```

---

## Commands Reference

| Command | Script | What It Does | Outputs |
|---|---|---|---|
| `python prep.py` | `prep.py` | Cleans `data/customers.csv` (rules R1–R8) and generates EDA charts | Prints 4 summary lines; writes `out/customers_clean.csv` and `out/eda.png` |
| `python train.py` | `train.py` | Trains 4 valid churn models + leakage check, 5-fold CV, and fairness audit | Prints metrics, CV F1, and `area_type` table; writes `out/metrics.json` |
| `python tickets.py "<text>"` | `tickets.py` | Trains NLP classifier on `data/tickets.csv` and classifies the input ticket | Prints predicted category + confidence (or `needs_human` guidance); prints usage to stderr with exit code `1` if empty |

### Running Each Task & Expected Outputs

1. **Task 1 — Customer Data Cleaning & EDA**
   ```powershell
   python prep.py
   ```
   Expected output:
   ```text
   Raw rows: 621
   Clean rows: 600
   Churn rate: 26.3%
   Missing avg_speed_mbps: 31
   ```

2. **Task 2 — Churn Model Training & Fairness**
   ```powershell
   python train.py
   ```
   Expected highlights:
   * `baseline`: accuracy `0.733`, recall `0.000`, F1 `0.000`
   * `logistic`: accuracy `0.800`, precision `0.750`, recall `0.375`, F1 `0.500`
   * `logistic_balanced`: accuracy `0.680`, precision `0.429`, recall `0.600`, F1 `0.500`, confusion `[[78, 32], [16, 24]]`
   * `tree` (`max_depth=4`): accuracy `0.747`, precision `0.571`, recall `0.200`, F1 `0.296`
   * `leakage` (*invalid for deployment*): accuracy `0.993`, precision `1.000`, recall `0.975`, F1 `0.987`
   * 5-fold CV F1 (`logistic_balanced`, training rows only): `0.527 ± 0.055`
   * Group fairness (`Rural` vs `Urban`): `Rural` recall `0.500` (68 customers), `Urban` recall `0.682` (82 customers)

3. **Task 3 — Support Ticket Classifier**
   ```powershell
   python tickets.py "Net not working since morning"
   python tickets.py "hello"
   python tickets.py
   ```
   Expected outputs:
   * `"Net not working since morning"` → `no_connection` (`1.00`)
   * `"hello"` → `needs_human` (`0.36`, low-confidence escalation message)
   * No argument → `Usage: python tickets.py "<ticket text>"` on `stderr`, exit code `1`

---

## Running Tests & CI

Run the full automated test suite locally from the repository root:

```powershell
python -m pytest -v
```

Latest verified local run: **`18 passed in 15.87s`** (covering `prep.py`, `train.py`, `tickets.py`, and `ml_utils.py`).

### GitHub Actions Workflow

[.github/workflows/tests.yml](.github/workflows/tests.yml) automatically runs `pip install -r requirements.txt` followed by `python -m pytest -v` on `ubuntu-latest` with Python `"3.12"` on every `push` and `pull_request` once pushed to GitHub.
