import numpy as np
import pandas as pd

import model


def test_model_never_sees_leaky_or_future_columns():
    used = set(model.NUMERIC + model.CATEGORICAL)
    assert not used & {"TermInMonths", "LoanStatus", "ChargeOffDate", "PaidInFullDate",
                       "GrossChargeOffAmount", "SoldSecMrktInd", "InitialInterestRate"}


def test_perfectly_calibrated_predictions_score_as_calibrated():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.01, 0.3, 200_000)
    intercept, slope = model.calibration_line(rng.binomial(1, p), p)
    assert abs(intercept) < 0.06 and abs(slope - 1) < 0.04


def test_recalibration_fixes_predictions_that_are_twice_too_high():
    rng = np.random.default_rng(2)
    p = rng.uniform(0.01, 0.2, 200_000)
    y = rng.binomial(1, p)
    fixed = model.recalibrate(2 * p, y, 2 * p)
    assert abs(fixed.mean() - y.mean()) < 0.001


def test_wilson_interval_matches_known_value():
    low, high = model.wilson(10, 100)
    assert round(low, 4) == 0.0552 and round(high, 4) == 0.1744


def test_label_window_and_exclusions(tmp_path, monkeypatch):
    base = dict(InitialInterestRate=6.0, GrossApproval=1000.0, SBAGuaranteedApproval=500.0,
                JobsSupported=1.0, NaicsCode=722511.0, FranchiseCode=None, BusinessAge="x",
                BusinessType="x", ProcessingMethod="x", ProjectState="GA", RevolverStatus="N",
                FixedorVariableInterestInd="V", CollateralInd="Y", ApprovalDate="2010-01-01")
    rows = [("in", "CHGOFF", "2014-12-31"), ("late", "CHGOFF", "2015-01-02"), ("paid", "P I F", None),
            ("open", "EXEMPT", None), ("cancelled", "CANCLD", None), ("undated", "CHGOFF", None)]
    f = tmp_path / "loans.csv"
    pd.DataFrame([{**base, "BorrName": n, "LoanStatus": s, "ChargeOffDate": c} for n, s, c in rows]).to_csv(f, index=False)
    monkeypatch.setattr(model, "DATA", f)
    d = model.load().set_index("BorrName")
    assert d["y"].to_dict() == {"in": 1, "late": 0, "paid": 0, "open": 0}
    assert d["rate_spread"].iloc[0] == 2.75
