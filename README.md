# Random Forest, explained — with employee attrition as the worked example

A Streamlit app that teaches what a random forest *is* by building one on the
IBM HR Analytics dataset (1,470 employees, 16.1% left) and letting you watch
it work.

## Run it

```bash
pip install -r requirements.txt
python train_model.py HR.csv          # ~3 minutes
python -m streamlit run app.py
```

Use `python -m streamlit`, not `streamlit` — on Windows the `streamlit.exe`
shim often lands outside PATH.

Run the training step yourself even though `model.joblib` ships here. A
pickled scikit-learn pipeline is tied to the version that built it.

A virtual environment is worth the extra two lines, because installing
Streamlit upgrades `starlette` and can break an existing FastAPI install:

```bash
python -m venv .venv
.venv\Scripts\activate      # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## The five pages

**1 · What is a random forest?** The explanation, in three steps: grow one
tree, grow hundreds that each see different data, let them vote. Then the
proof on this dataset, an interactive viewer for any individual tree, and a
curve showing what each extra tree buys you.

**2 · Watch it decide** Change an employee and watch all 300 trees vote. The
histogram shows the spread of their opinions; a wide spread means the trees
disagree and the prediction is shakier than the headline number suggests.

**3 · What it learned** Which columns matter, cross-checked against the
actual rates in the raw data.

**4 · How good is it** The honest numbers, with accuracy deliberately
de-emphasised.

**5 · Explore the data** Attrition rates by group and distributions by
outcome.

## The one number that explains the whole method

| | ROC-AUC |
| --- | --- |
| A single tree from the forest | **0.517** — a coin flip is 0.500 |
| Typical single tree (25 sampled) | 0.517 – 0.678 |
| All 300 averaged | **0.791** |

Each tree on its own is close to worthless. Averaged, they are strong. That
gap is the entire point of the method, and it is why the technique is called
*ensemble* learning: individual errors are random and cancel out, while the
real signal is shared across trees and survives.

Two design choices make the trees different enough for this to work.
**Bagging**: each tree trains on a random sample of rows, drawn with
replacement. **Random feature subsets**: at every split a tree may only
consider a random handful of columns, so no single strong predictor dominates
every tree.

## Modelling decisions

**Dropped four columns.** `EmployeeCount`, `Over18` and `StandardHours` never
vary. `EmployeeNumber` is a row ID — leaving it in lets the model memorise
individuals.

**Tuned on ROC-AUC, not accuracy.** At a 16% base rate, predicting "nobody
leaves" scores 84%.

**The threshold is tuned and adjustable.** 0.5 is arbitrary on an imbalanced
problem. The F1-optimal threshold (0.39) is picked from cross-validated
predictions on the *training* folds — picking it on the test set would leak.
The sidebar exposes it, because where it sits is a business decision.

**Permutation importance, not impurity importance.** The built-in
`feature_importances_` flatters high-cardinality numeric columns.

**Numeric detection, not dtype names.** Columns are split by
`select_dtypes(include="number")` and everything else is treated as
categorical. Naming string dtypes directly is not portable across pandas
versions.

## Results

| | |
| --- | --- |
| ROC-AUC (5-fold CV / held-out test) | 0.818 / 0.791 |
| PR-AUC | 0.439 against a 0.160 baseline, ≈2.7× lift |
| Recall / precision on leavers | 0.62 / 0.42 at the tuned threshold |

Of the 47 test-set employees who actually left, the model catches 29 and
wrongly flags 40 who stayed. That is the honest trade-off at this threshold.

`OverTime` dominates: shuffling it costs ≈0.096 ROC-AUC, about six times the
next feature.

## Two caveats

Random forest is not the strongest model here. Regularised logistic
regression usually matches it and gradient boosting often edges ahead,
because the signal is largely additive. It is a good default, not an optimum.

The dataset is synthetic — IBM built it for teaching. Treat the patterns as
practice, not as findings about real workplaces.

## Files

| | |
| --- | --- |
| `app.py` | The Streamlit app |
| `train_model.py` | Pipeline, tuning, evaluation, saves `model.joblib` and `metrics.json` |
| `profile_data.py` | The exploratory pass that decided what to drop |
| `smoke_test.py` | Renders every page headlessly and fails on any exception |
