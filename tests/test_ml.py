import pandas as pd
import pytest

import ml_utils
import prep
import tickets
import train


@pytest.fixture(scope="module")
def customers():
    return prep.clean_customers(prep.load_raw("data/customers.csv"))


def test_clean_customers_row_count(customers):
    assert len(customers) == 600


def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]


def test_clean_text():
    assert tickets.clean_text("Net NOT working!!") == "net not working"


def test_baseline_model(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    model = train.DummyClassifier(strategy="most_frequent")
    pipe = train.build_pipeline(model).fit(X_train, y_train)
    assert train.evaluate(pipe, X_test, y_test)["accuracy"] == 0.733


# ---- my own tests below ----


def test_encode_labels_strips_spaces_and_ignores_case():
    assert ml_utils.encode_labels(["Yes", " no ", "YES", "No"]) == [1, 0, 1, 0]
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])


def test_split_and_scale_fits_scaler_on_training_rows_only():
    X = [[float(i), float(i * i)] for i in range(40)]
    y = [0] * 28 + [1] * 12
    X_train_s, X_test_s, y_train, y_test, scaler = ml_utils.split_and_scale(X, y)
    assert len(X_train_s) == 30
    assert len(X_test_s) == 10
    assert sum(y_test) == 3
    assert list(X_train_s.mean(axis=0)) == pytest.approx([0.0, 0.0], abs=1e-6)


def test_apply_threshold_boundary_and_custom_threshold():
    assert ml_utils.apply_threshold([0.2, 0.5, 0.71]) == [0, 1, 1]
    assert ml_utils.apply_threshold([0.3, 0.29], 0.3) == [1, 0]


def test_confusion_counts_returns_tn_fp_fn_tp():
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]
    assert ml_utils.confusion_counts(y_true, y_pred) == (3, 1, 2, 2)


def test_precision_recall_handles_zero_denominators():
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]
    assert ml_utils.precision_recall(y_true, y_pred) == (0.667, 0.5)
    assert ml_utils.precision_recall([1, 1, 0], [0, 0, 0]) == (0.0, 0.0)
    assert ml_utils.precision_recall([0, 0, 0], [1, 1, 0]) == (0.0, 0.0)


def test_f1_uses_harmonic_mean_and_handles_zeros():
    assert ml_utils.f1(1.0, 0.5) == 0.667
    assert ml_utils.f1(0.667, 0.5) == 0.572
    assert ml_utils.f1(0, 0) == 0.0


# AI-assisted (Antigravity), checked by me
def test_clean_customers_preserves_input_and_applies_rules():
    raw = prep.load_raw("data/customers.csv")
    raw_copy = raw.copy(deep=True)
    clean = prep.clean_customers(raw)

    pd.testing.assert_frame_equal(raw, raw_copy)
    assert list(clean.columns) == list(raw.columns)
    assert int(clean["churned"].sum()) == 158
    assert int(clean["avg_speed_mbps"].isna().sum()) == 31
    assert set(clean["plan"]) == {"Basic", "Plus", "Pro"}
    assert set(clean["payment_mode"]) == {"AutoPay", "Cash", "UPI"}


def test_churn_rate_by_payment_mode(customers):
    rates = prep.churn_rate_by(customers, "payment_mode")
    assert rates.to_dict() == {"AutoPay": 15.9, "Cash": 37.9, "UPI": 23.8}


# AI-assisted (Antigravity), checked by me
def test_prep_main_with_tmp_path_and_capsys(tmp_path, monkeypatch, capsys):
    raw_csv = tmp_path / "sample.csv"
    raw_csv.write_text(
        "customer_id,area,area_type,plan,monthly_fee,tenure_months,avg_speed_mbps,"
        "outages_last_3m,support_calls_last_3m,late_payments_last_6m,payment_mode,"
        "final_bill_raised,churned\n"
        "MFN0001,Melur,rural, plus ,Rs 699,12,80.0,1,2,0,Cash,Yes,Yes\n"
        "MFN0002,Melur,Urban,Basic,499,10,,0,0,0,AutoPay,No,No\n"
        "MFN0003,Melur,Urban,Basic,499,0,30.0,0,0,0,UPI,No,No\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    exit_code = prep.main([str(raw_csv)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Raw rows: 3" in captured.out
    assert "Clean rows: 2" in captured.out
    assert "Churn rate: 50.0%" in captured.out
    assert "Missing avg_speed_mbps: 1" in captured.out
    assert (tmp_path / "out" / "customers_clean.csv").exists()
    assert (tmp_path / "out" / "eda.png").exists()


def test_train_features_exclude_leakage_and_ids(customers):
    for forbidden in ["customer_id", "area", "area_type", "final_bill_raised"]:
        assert forbidden not in train.FEATURES
    X_train, X_test, y_train, y_test = train.split_data(customers)
    assert len(X_train) == 450
    assert len(X_test) == 150
    assert int(y_test.sum()) == 40


# AI-assisted (Antigravity), checked by me
def test_balanced_logistic_and_evaluate(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    model = train.LogisticRegression(max_iter=1000, class_weight="balanced")
    pipe = train.build_pipeline(model).fit(X_train, y_train)
    metrics = train.evaluate(pipe, X_test, y_test)
    assert metrics["recall"] == 0.6
    assert metrics["f1"] == 0.5
    assert metrics["confusion"] == [[78, 32], [16, 24]]


def test_group_report_handles_zero_churn_group():
    report = train.group_report([1, 0, 0, 1, 1], [1, 1, 0, 0, 1], ["B", "A", "A", "B", "B"])
    assert list(report.index) == ["A", "B"]
    assert report.loc["A", "customers"] == 2
    assert report.loc["A", "actual_churn_pct"] == 0.0
    assert report.loc["A", "recall"] == 0.0
    assert report.loc["B", "recall"] == 0.667


def test_tickets_train_and_top_words():
    df = pd.read_csv("data/tickets.csv")
    model, metrics, X_test, y_test = tickets.train_and_evaluate(df)
    assert len(X_test) == 60
    assert metrics["accuracy"] == 0.967
    assert metrics["macro_f1"] == 0.963
    assert tickets.top_words(model, "no_connection", 3) == ["internet", "no", "no internet"]


# AI-assisted (Antigravity), checked by me
def test_tickets_predict_and_cli_no_args(capsys):
    assert tickets.clean_text("Bill: Rs.1,250??") == "bill rs 1 250"
    df = pd.read_csv("data/tickets.csv")
    model = tickets.build_text_model().fit(df["text"], df["category"])
    cat_hello, _ = tickets.predict_ticket(model, "hello")
    cat_tamil, _ = tickets.predict_ticket(model, "இணையம் வேலை செய்யவில்லை")
    assert cat_hello == "needs_human"
    assert cat_tamil == "needs_human"

    exit_code = tickets.main([])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.err.strip() == 'Usage: python tickets.py "<ticket text>"'
