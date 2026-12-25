"""Predict the probability that a small-business loan is charged off within 5 years,
and check whether those probabilities are well calibrated on later loans.

Set-up: pretend it is 1 October 2017. A 5-year outcome is only known for loans
approved by 30 September 2012, so that is all the model may learn from.

    train      FY2010-FY2011   fit the models
    calibrate  FY2012          correct the predicted probabilities
    test       FY2018-FY2019   loans approved after the cut-off, used only for evaluation
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

DATA = Path("data/FOIA_7a_FY2010_FY2019_asof_260930.csv")
PRIME = Path("prime_rate.csv")  # JPMorgan Chase historical prime rate page
OUT = Path("results")
HORIZON_YEARS = 5
SEED = 0

NUMERIC = ["log_amount", "guarantee_share", "rate_spread", "log_jobs"]
CATEGORICAL = ["sector", "BusinessAge", "BusinessType", "ProcessingMethod", "ProjectState",
               "FixedorVariableInterestInd", "RevolverStatus", "CollateralInd", "franchise"]


def load() -> pd.DataFrame:
    d = pd.read_csv(DATA, encoding="latin1", low_memory=False).drop_duplicates()
    status = d["LoanStatus"].str.replace(" ", "")
    # Cancelled and never-disbursed loans carried no risk. EXEMPT loans are still being
    # repaid, so they are known survivors: dropping them would overstate the default rate.
    d = d[status.isin(["PIF", "CHGOFF", "EXEMPT"])].copy()
    status = status.loc[d.index]
    for c in ("ApprovalDate", "ChargeOffDate"):
        d[c] = pd.to_datetime(d[c])
    # A charge-off with no date cannot be placed inside or outside the 5-year window.
    d = d[~((status == "CHGOFF") & d["ChargeOffDate"].isna())].copy()

    deadline = d["ApprovalDate"] + pd.DateOffset(years=HORIZON_YEARS)
    d["y"] = (d["ChargeOffDate"] <= deadline).astype(int)
    return add_features(d)


def add_features(d: pd.DataFrame) -> pd.DataFrame:
    """Only facts known on the approval date. See README for what is left out and why."""
    prime = pd.read_csv(PRIME, parse_dates=["observation_date"]).dropna()
    d = pd.merge_asof(d.sort_values("ApprovalDate"), prime,
                      left_on="ApprovalDate", right_on="observation_date")
    # The base rate rose from 3.25% to 5.5% between the training and test years. The margin
    # over it reflects the lender's view of risk; the raw rate mostly reflects the calendar.
    d["rate_spread"] = d["InitialInterestRate"] - d["DPRIME"]
    d["log_amount"] = np.log(d["GrossApproval"].clip(lower=1))
    d["guarantee_share"] = d["SBAGuaranteedApproval"] / d["GrossApproval"].clip(lower=1)
    d["log_jobs"] = np.log1p(d["JobsSupported"].clip(lower=0))
    d["sector"] = d["NaicsCode"].astype("Int64").astype(str).str[:2]
    d["franchise"] = np.where(d["FranchiseCode"].isna(), "no", "yes")
    d[CATEGORICAL] = d[CATEGORICAL].astype(object).where(d[CATEGORICAL].notna(), "missing").astype(str)
    return d


def logistic(num, cat):
    prep = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=200), cat)])
    return make_pipeline(prep, LogisticRegression(max_iter=2000))


def boosting(num, cat):
    prep = ColumnTransformer([
        ("num", "passthrough", num),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                               min_frequency=200), cat)])
    is_cat = [False] * len(num) + [True] * len(cat)
    return make_pipeline(prep, HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=200,
        categorical_features=is_cat, early_stopping=False, random_state=SEED))


def safe_logit(p):
    return logit(np.clip(p, 1e-6, 1 - 1e-6))


def calibration_line(y, p):
    """Regress outcomes on predicted log-odds. Perfect calibration: intercept 0, slope 1."""
    m = LogisticRegression(C=1e10, max_iter=1000).fit(safe_logit(p).reshape(-1, 1), y)
    return float(m.intercept_[0]), float(m.coef_[0, 0])


def recalibrate(p_cal, y_cal, p_new):
    """Platt scaling: learn the calibration line on FY2012 and apply it to new loans."""
    a, b = calibration_line(y_cal, p_cal)
    return expit(a + b * safe_logit(p_new))


def wilson(k, n, z=1.96):
    c = (k + z * z / 2) / (n + z * z)
    h = z * np.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return c - h, c + h


def reliability(y, p, bins=10):
    g = pd.DataFrame({"y": y, "p": p}).groupby(pd.qcut(p, bins, duplicates="drop"), observed=True)
    t = g.agg(n=("y", "size"), predicted=("p", "mean"), defaults=("y", "sum"))
    t["observed"] = t.defaults / t.n
    t["low"], t["high"] = wilson(t.defaults, t.n)
    return t.reset_index(drop=True)


def score(y, p, base_rate):
    a, b = calibration_line(y, p)
    ref = brier_score_loss(y, np.full(len(y), base_rate))
    cut = np.quantile(p, 0.9)
    return {"auc": roc_auc_score(y, p), "log_loss": log_loss(y, p),
            "brier_skill": 1 - brier_score_loss(y, p) / ref,
            "mean_predicted": float(np.mean(p)), "observed": float(np.mean(y)),
            "observed_over_predicted": float(np.mean(y) / np.mean(p)),
            "calibration_intercept": a, "calibration_slope": b,
            "defaults_in_riskiest_10pct": float(y[p >= cut].sum() / y.sum())}


def bootstrap_auc_gap(y, p1, p2, n=500):
    rng = np.random.default_rng(SEED)
    gaps = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        gaps.append(roc_auc_score(y[i], p1[i]) - roc_auc_score(y[i], p2[i]))
    return [float(v) for v in np.quantile(gaps, [0.025, 0.975])]


def plot(tables, path):
    fig, axes = plt.subplots(1, len(tables), figsize=(5 * len(tables), 4.6), sharex=True, sharey=True)
    for ax, (name, t) in zip(np.atleast_1d(axes), tables.items()):
        top = 100 * max(t.high.max(), t.predicted.max()) * 1.05
        ax.plot([0, top], [0, top], "--", color="grey", lw=1, label="perfect calibration")
        ax.errorbar(100 * t.predicted, 100 * t.observed,
                    yerr=[100 * (t.observed - t.low), 100 * (t.high - t.observed)],
                    fmt="o", color="black", capsize=3, ms=4, label="tenth of loans, 95% interval")
        ax.set_title(name)
        ax.set_xlabel("Predicted charge-off rate (%)")
    np.atleast_1d(axes)[0].set_ylabel("Actual charge-off rate (%)")
    np.atleast_1d(axes)[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    OUT.mkdir(exist_ok=True)
    d = load()
    train, cal = d[d.ApprovalFY.isin([2010, 2011])], d[d.ApprovalFY == 2012]
    test = d[d.ApprovalFY.isin([2018, 2019])]
    y_tr, y_cal, y_te = (s["y"].to_numpy() for s in (train, cal, test))
    res = {"loans": {"train": len(train), "calibrate": len(cal), "test": len(test)},
           "charge_off_rate": {"train": y_tr.mean(), "calibrate": y_cal.mean(), "test": y_te.mean()},
           "test_by_year": test.groupby("ApprovalFY")["y"].mean().to_dict(), "models": {}}

    raw, final = {}, {}
    for name, build in (("logistic", logistic), ("boosting", boosting)):
        m = build(NUMERIC, CATEGORICAL).fit(train, y_tr)
        p_cal, p_te = m.predict_proba(cal)[:, 1], m.predict_proba(test)[:, 1]
        raw[name], final[name] = p_te, recalibrate(p_cal, y_cal, p_te)
        res["models"][name] = {"uncalibrated": score(y_te, p_te, y_te.mean()),
                               "calibrated": score(y_te, final[name], y_te.mean())}
    res["auc_gap_boosting_minus_logistic_95ci"] = bootstrap_auc_gap(y_te, final["boosting"], final["logistic"])

    # What each trap would have done to the results.
    traps = {}
    m = boosting(NUMERIC + ["TermInMonths"], CATEGORICAL).fit(train, y_tr)
    traps["auc_if_leaky_term_used"] = roc_auc_score(y_te, m.predict_proba(test)[:, 1])
    num = [c for c in NUMERIC if c != "rate_spread"] + ["InitialInterestRate"]
    for name, build in (("logistic", logistic), ("boosting", boosting)):
        m = build(num, CATEGORICAL).fit(train, y_tr)
        p = recalibrate(m.predict_proba(cal)[:, 1], y_cal, m.predict_proba(test)[:, 1])
        traps[f"{name}_if_raw_rate_used"] = score(y_te, p, y_te.mean())
    closed = test["LoanStatus"].str.replace(" ", "") != "EXEMPT"
    traps["test_rate_if_open_loans_dropped"] = float(test.loc[closed, "y"].mean())
    res["traps"] = traps

    tables = {"Logistic regression": reliability(y_te, final["logistic"]),
              "Gradient boosting": reliability(y_te, final["boosting"])}
    plot(tables, OUT / "reliability.png")
    for k, t in tables.items():
        t.to_csv(OUT / f"reliability_{k.split()[0].lower()}.csv", index=False)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps(res, indent=2, default=float))
    for k, t in tables.items():
        print("\n" + k + "\n" + t.round(4).to_string())


if __name__ == "__main__":
    main()
