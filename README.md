# Are small-business default probabilities calibrated on later loans?

Predicts the chance that a US small-business loan is charged off within five years of approval, then checks whether the predicted probabilities match what happened to loans approved years later.

**Short answer:** the ranking holds up modestly, but the probabilities come out too low. Gradient boosting predicted an average 3.0% charge-off rate on FY2018-FY2019 loans; 4.3% were charged off.

![Reliability plot](results/reliability.png)

## Design

The model is built as if on 1 October 2017, using only outcomes known by then.

| Step | Loans approved | Number | Charged off within 5 years |
|---|---|---|---|
| Train | FY2010-FY2011 | 85,494 | 4.2% |
| Calibrate (Platt scaling) | FY2012 | 38,854 | 3.3% |
| Test | FY2018-FY2019 | 99,827 | 4.3% |

## Results on the test loans (after calibration)

| | Logistic regression | Gradient boosting |
|---|---|---|
| AUC | 0.645 | 0.676 |
| Average predicted rate | 3.6% | 3.0% |
| Actual rate | 4.3% | 4.3% |
| Calibration slope (ideal 1) | 0.86 | 1.03 |
| Calibration intercept (ideal 0) | -0.25 | 0.48 |
| Charge-offs found in the riskiest 10% | 19.5% | 19.4% |

Boosting ranks loans better (AUC gap 0.025 to 0.038, 95% bootstrap interval). Its slope is close to 1, so the spread of risk is about right, but the overall level is too low. FY2012 loans performed better than the test loans, so correcting the level on that one year did not carry forward.

As it stands, the model could help choose loans for manual review. It should not be used to set prices or loss provisions.

## Traps in the data

- **Loan term leaks the outcome.** `TermInMonths` appears to be overwritten when a loan fails: about 10% of charged-off loans have a term in whole years, against about 86% of repaid loans. Including it lifts AUC to 0.925. It is left out.
- **Open loans are survivors.** Loans marked `EXEMPT` are still being repaid. Dropping them would raise the apparent test charge-off rate from 4.3% to 5.7%.
- **The raw interest rate carries the calendar.** The US prime rate rose from 3.25% to 5.5% between training and test, so the model uses the margin over prime.

## Limits

- Approved loans only, so it says nothing about declined applicants.
- The charge-off date is when the loss was recorded, often long after the borrower stopped paying.
- The five-year window of the test loans includes the pandemic and its relief payments. Their effect is not separated out.
- Hyperparameters were set by hand, not tuned. The test years were not used to choose them.

## Run it

Download `FOIA_7a_FY2010_FY2019_asof_260930.csv` from the [SBA 7(a) and 504 FOIA dataset](https://data.sba.gov/dataset/7a-504-foia) into `data/`, then:

```
pip install -r requirements.txt
python model.py
pytest
```

Prime rates in `prime_rate.csv` are from [JPMorgan Chase's historical prime rate page](https://www.jpmorganchase.com/legal/historical-prime-rate).

Built with Claude Code.
