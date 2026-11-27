"""Streamlit app: learn what a random forest is, using HR attrition as the
worked example.

    python -m streamlit run app.py

Expects model.joblib (from train_model.py) and HR.csv beside it.
"""
from pathlib import Path

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from joblib import load
from sklearn.tree import plot_tree

HERE = Path(__file__).resolve().parent
MODEL_PATH, CSV_PATH = HERE / "model.joblib", HERE / "HR.csv"

LEAVE, STAY = "#E11D74", "#0E9384"
AMBER, VIOLET, BLUE, GREEN = "#E08900", "#7C3AED", "#2563EB", "#16A34A"
INK, MUTED, FAINT = "#1B1225", "#6F6478", "#C9BCD6"

st.set_page_config(page_title="Random Forest, explained",
                   page_icon="🌲", layout="wide")

st.markdown(f"""<style>
.card {{ border-radius: 14px; padding: 18px 22px; margin-bottom: 14px;
        border-left: 7px solid {VIOLET}; background: #F7F5FD; }}
.card h4 {{ margin: 0 0 6px 0; font-size: 1.05rem; color: {INK}; }}
.card p  {{ margin: 0; color: #44384F; font-size: 0.94rem; line-height: 1.5; }}
.c-pink   {{ border-left-color: {LEAVE};  background: #FDEFF6; }}
.c-teal   {{ border-left-color: {STAY};   background: #E8F7F5; }}
.c-amber  {{ border-left-color: {AMBER};  background: #FDF4E6; }}
.c-blue   {{ border-left-color: {BLUE};   background: #EDF3FD; }}
.big {{ font-size: 2.6rem; font-weight: 700; line-height: 1.1; }}
</style>""", unsafe_allow_html=True)


def card(title, body, kind="c-blue"):
    st.markdown(f'<div class="card {kind}"><h4>{title}</h4><p>{body}</p></div>',
                unsafe_allow_html=True)


# ----------------------------------------------------------------- loading
@st.cache_resource
def load_model():
    return load(MODEL_PATH) if MODEL_PATH.exists() else None


@st.cache_data
def load_data():
    if not CSV_PATH.exists():
        return None
    df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
    return df.drop(columns=[c for c in
                            ["EmployeeCount", "Over18", "StandardHours"]
                            if c in df.columns])


bundle = load_model()
if bundle is None:
    st.error(f"No model at {MODEL_PATH}. Run `python train_model.py HR.csv`.")
    st.stop()

pipe, meta, metrics = bundle["pipeline"], bundle["meta"], bundle["metrics"]
pre, forest = pipe.named_steps["pre"], pipe.named_steps["rf"]
df = load_data()
N_TREES = metrics.get("n_trees", len(forest.estimators_))

KEY_FIELDS = ["OverTime", "JobSatisfaction", "StockOptionLevel",
              "MaritalStatus", "EnvironmentSatisfaction", "BusinessTravel",
              "Age", "MonthlyIncome", "YearsAtCompany"]
LIKERT = {1: "1 · Low", 2: "2 · Medium", 3: "3 · High", 4: "4 · Very high"}
LIKERT_COLS = {"JobSatisfaction", "EnvironmentSatisfaction", "JobInvolvement",
               "RelationshipSatisfaction", "WorkLifeBalance"}


def widget(col):
    if col in meta["categorical"]:
        return st.selectbox(col, meta["categorical"][col], key=col)
    spec = meta["numeric"][col]
    lo, hi, mid = int(spec["min"]), int(spec["max"]), int(spec["median"])
    if col in LIKERT_COLS:
        return st.select_slider(col, [1, 2, 3, 4], value=mid,
                                format_func=lambda v: LIKERT[v], key=col)
    if hi - lo <= 10:
        return st.slider(col, lo, hi, mid, key=col)
    return st.number_input(col, lo, hi, mid, step=max(1, (hi - lo) // 100),
                           key=col)


def defaults():
    return {c: (meta["categorical"][c][0] if c in meta["categorical"]
                else meta["numeric"][c]["median"])
            for c in meta["column_order"]}


def tree_votes(X):
    """What each tree in the forest says about this one person."""
    Xt = pre.transform(X)
    return np.array([t.predict_proba(Xt)[0, 1] for t in forest.estimators_])


# --------------------------------------------------------------------- nav
st.sidebar.title("🌲 Random Forest")
st.sidebar.caption(f"{N_TREES} trees · {metrics['n_rows']:,} employees · "
                   f"{metrics['attrition_rate']:.1%} left")
page = st.sidebar.radio("Page", [
    "1 · What is a random forest?",
    "2 · Watch it decide",
    "3 · What it learned",
    "4 · How good is it",
    "5 · Explore the data"], label_visibility="collapsed")

st.sidebar.divider()
tuned = float(meta["threshold"])
threshold = st.sidebar.slider("Decision threshold", 0.05, 0.95,
                              round(tuned, 2), 0.01)
st.sidebar.caption(f"Above this, we call it *will leave*. Tuned default "
                   f"{tuned:.2f}.")


# =================================================== 1 · what is a forest
if page.startswith("1"):
    st.title("What is a random forest?")
    st.markdown("#### It is a committee of bad decision-makers that is "
                "collectively good.")

    a, b, c = st.columns(3)
    with a:
        card("🌱 Step 1 — grow one tree",
             "A decision tree asks yes/no questions until it reaches a "
             "guess. <i>Overtime? Yes. Satisfaction below 2? Yes. → likely "
             "to leave.</i> Easy to read, and on its own, unreliable.",
             "c-teal")
    with b:
        card("🌲 Step 2 — grow hundreds, all different",
             f"Each of our {N_TREES} trees is trained on a random sample of "
             "employees, and at every split it may only consider a random "
             "handful of columns. So no two trees are the same.", "c-amber")
    with c:
        card("🗳️ Step 3 — let them vote",
             "To predict, every tree votes and the forest averages them. "
             "Individual mistakes are random and cancel out; the real "
             "signal is shared, so it survives.", "c-pink")

    st.divider()
    st.subheader("Does that actually work? Here is the proof, on your data.")

    spread = metrics.get("single_tree_spread", [])
    forest_auc = metrics["test"]["roc_auc"]
    if spread:
        l, r = st.columns([2, 1])
        with r:
            st.markdown(f'<div class="big" style="color:{LEAVE}">'
                        f'{np.mean(spread):.3f}</div>', unsafe_allow_html=True)
            st.caption("average score of a **single** tree "
                       "(0.5 would be a coin flip)")
            st.markdown(f'<div class="big" style="color:{STAY}">'
                        f'{forest_auc:.3f}</div>', unsafe_allow_html=True)
            st.caption(f"score of all **{N_TREES} together**")
            st.success(f"Every tree is close to useless. Averaged, they are "
                       f"{(forest_auc - 0.5) / max(np.mean(spread) - 0.5, 1e-9):.1f}× "
                       f"better than the typical one. That gap *is* the "
                       f"random forest.")
        with l:
            pts = pd.DataFrame({"tree": [f"#{i+1}" for i in range(len(spread))],
                                "score": spread})
            rule = pd.DataFrame({"score": [forest_auc], "lbl": ["the forest"]})
            coin = pd.DataFrame({"score": [0.5], "lbl": ["coin flip"]})
            st.altair_chart(
                alt.Chart(pts).mark_circle(size=170, opacity=0.8,
                                           color=FAINT).encode(
                    x=alt.X("score:Q", title="ROC-AUC on held-out employees",
                            scale=alt.Scale(domain=[0.45, 0.85])),
                    y=alt.Y("tree:N", title="individual trees", sort=None,
                            axis=alt.Axis(labels=False, ticks=False)),
                    tooltip=["tree", alt.Tooltip("score:Q", format=".3f")])
                + alt.Chart(rule).mark_rule(color=STAY, size=3).encode(x="score:Q")
                + alt.Chart(coin).mark_rule(color=LEAVE, strokeDash=[6, 4],
                                            size=2).encode(x="score:Q"),
                width="stretch")
            st.caption("Grey dots are 25 individual trees. The green line is "
                       "all of them averaged. The dashed pink line is random "
                       "guessing.")

    st.divider()
    st.subheader("How many trees do you need?")
    g = pd.DataFrame(metrics.get("growth_curve", []))
    if not g.empty:
        st.altair_chart(
            alt.Chart(g).mark_line(color=VIOLET, size=3,
                                   point=alt.OverlayMarkDef(
                                       color=VIOLET, size=60)).encode(
                x=alt.X("trees:Q", title="Trees in the forest",
                        scale=alt.Scale(type="log")),
                y=alt.Y("roc_auc:Q", title="ROC-AUC",
                        scale=alt.Scale(zero=False)),
                tooltip=["trees", alt.Tooltip("roc_auc:Q", format=".3f")]
            ).properties(height=300), width="stretch")
        st.caption("Steep at first, then flat. Past a point more trees cost "
                   "time and buy nothing — which is why we stopped at "
                   f"{N_TREES}. More trees never *hurt* accuracy, unlike "
                   "most model settings. That is the other reason forests "
                   "are popular: they are hard to get badly wrong.")

    st.divider()
    st.subheader("Look inside one real tree")
    st.caption("Pick any tree. They differ because each saw a different "
               "random sample. Showing the top 3 levels — the real tree "
               "goes much deeper.")
    idx = st.slider("Tree number", 1, N_TREES, 1)
    names = metrics.get("feature_names_out") or [
        f"f{i}" for i in range(pre.transform(
            pd.DataFrame([defaults()])[meta["column_order"]]).shape[1])]
    fig, ax = plt.subplots(figsize=(18, 7))
    plot_tree(forest.estimators_[idx - 1], max_depth=2, feature_names=names,
              class_names=["Stay", "Leave"], filled=True, rounded=True,
              impurity=False, proportion=True, fontsize=9, ax=ax)
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    st.divider()
    card("Where else you would reach for this",
         "Anywhere you have rows of mixed numeric and categorical columns and "
         "want a strong baseline fast: churn, credit risk, fraud, demand "
         "forecasting, medical triage. It needs no feature scaling, handles "
         "non-linear relationships, and rarely collapses when you tune it "
         "badly. It is weaker on images, text and anything with a time "
         "ordering, and it cannot extrapolate past the range it was trained "
         "on.", "c-blue")

# ====================================================== 2 · watch it decide
elif page.startswith("2"):
    st.title("Watch the forest decide")
    st.caption("Change an employee below and watch all "
               f"{N_TREES} trees vote.")

    row = defaults()
    cols = st.columns(3)
    for i, f in enumerate(KEY_FIELDS):
        if f in meta["column_order"]:
            with cols[i % 3]:
                row[f] = widget(f)
    rest = [c for c in meta["column_order"] if c not in KEY_FIELDS]
    with st.expander(f"Everything else ({len(rest)} fields, set to the "
                     f"dataset median)"):
        cols = st.columns(3)
        for i, f in enumerate(rest):
            with cols[i % 3]:
                row[f] = widget(f)

    X = pd.DataFrame([row])[meta["column_order"]]
    votes = tree_votes(X)
    proba = float(votes.mean())
    n_leave = int((votes >= 0.5).sum())
    flagged = proba >= threshold

    st.divider()
    a, b = st.columns([1, 2])
    with a:
        st.markdown(f'<div class="big" style="color:'
                    f'{LEAVE if flagged else STAY}">{proba:.0%}</div>',
                    unsafe_allow_html=True)
        st.caption("the forest's average vote")
        (st.error if flagged else st.success)(
            "⚠️ Flagged as at risk" if flagged else "✅ Not flagged")
        st.caption(f"Threshold {threshold:.2f} · base rate "
                   f"{metrics['attrition_rate']:.1%}")
        st.metric("Trees voting LEAVE", f"{n_leave} of {N_TREES}")
    with b:
        st.markdown("**How the vote split**")
        vdf = pd.DataFrame({"p": votes})
        vdf["side"] = np.where(vdf["p"] >= 0.5, "votes LEAVE", "votes STAY")
        st.altair_chart(
            alt.Chart(vdf).mark_bar().encode(
                x=alt.X("p:Q", bin=alt.Bin(maxbins=30),
                        title="what each tree thinks the probability is"),
                y=alt.Y("count()", title="trees"),
                color=alt.Color("side:N", title=None,
                                scale=alt.Scale(
                                    domain=["votes STAY", "votes LEAVE"],
                                    range=[STAY, LEAVE]))
            ).properties(height=290)
            + alt.Chart(pd.DataFrame({"x": [proba]})).mark_rule(
                color=INK, size=2.5, strokeDash=[6, 4]).encode(x="x:Q"),
            width="stretch")
        st.caption("Each bar counts trees. The dashed line is their average "
                   "— the number the forest reports. A wide spread means "
                   "the trees disagree and the prediction is shakier.")

    st.info("This is a statistical pattern across 1,470 records, not a "
            "judgement about a person. Use it to ask better questions.")

# ====================================================== 3 · what it learned
elif page.startswith("3"):
    st.title("What the forest learned")
    st.caption("Permutation importance: how much the score drops when one "
               "column is shuffled into nonsense. Preferred over the "
               "built-in importances, which flatter columns that simply "
               "have many possible values.")

    imp = pd.DataFrame(metrics["permutation_importance"]).head(15)
    st.altair_chart(
        alt.Chart(imp).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("importance:Q", title="Drop in ROC-AUC when shuffled"),
            y=alt.Y("feature:N", sort="-x", title=None),
            color=alt.Color("importance:Q", legend=None,
                            scale=alt.Scale(scheme="plasma")),
            tooltip=["feature", alt.Tooltip("importance:Q", format=".4f")]
        ).properties(height=440), width="stretch")

    top, second = imp.iloc[0], imp.iloc[1]
    st.warning(f"**{top['feature']}** dominates — "
               f"{top['importance'] / max(second['importance'], 1e-9):.0f}× "
               f"the next feature. Most of what this model knows is that "
               f"people working overtime leave more often.")

    if df is not None:
        st.divider()
        st.subheader("Check it against the raw data")
        st.caption("A model is only believable if the pattern is really "
                   "there. Pick a column and see the actual rates.")
        numeric = df.select_dtypes(include="number").columns.tolist()
        cats = [c for c in df.columns
                if c not in numeric and c != "Attrition"]
        pick = st.selectbox("Column", cats,
                            index=cats.index("OverTime")
                            if "OverTime" in cats else 0)
        rate = (df.assign(left=(df["Attrition"] == "Yes").astype(int))
                  .groupby(pick, as_index=False)
                  .agg(rate=("left", "mean"), n=("left", "size")))
        st.altair_chart(
            alt.Chart(rate).mark_bar(color=LEAVE, cornerRadiusEnd=4).encode(
                x=alt.X("rate:Q", title="Share who left",
                        axis=alt.Axis(format="%")),
                y=alt.Y(f"{pick}:N", sort="-x", title=None),
                tooltip=[pick, alt.Tooltip("rate:Q", format=".1%"), "n:Q"]
            ).properties(height=min(70 + 36 * len(rate), 420)),
            width="stretch")

# ====================================================== 4 · how good is it
elif page.startswith("4"):
    st.title("How good is it, honestly?")
    t = metrics["test"]

    st.error(f"**Ignore accuracy.** Only {metrics['attrition_rate']:.1%} of "
             f"employees left, so a model that says *nobody ever leaves* "
             f"scores {t['accuracy_all_no']:.1%} and is worth nothing. "
             f"Judge it on the numbers below instead.")

    c = st.columns(4)
    c[0].metric("ROC-AUC (test)", f"{t['roc_auc']:.3f}",
                help="Chance a random leaver is ranked above a random stayer. "
                     "0.5 is a coin flip, 1.0 is perfect.")
    c[1].metric("PR-AUC", f"{t['pr_auc']:.3f}",
                f"{t['pr_auc'] / t['baseline_pr_auc']:.1f}× baseline")
    c[2].metric("Recall on leavers",
                f"{t['report_at_threshold']['Leave']['recall']:.0%}",
                help="Of everyone who actually left, how many we caught.")
    c[3].metric("Precision on leavers",
                f"{t['report_at_threshold']['Leave']['precision']:.0%}",
                help="Of everyone we flagged, how many actually left.")

    cm = np.array(t["confusion_at_threshold"])
    left, right = st.columns(2)
    with left:
        st.subheader("Where it is right and wrong")
        heat = pd.DataFrame([
            {"actual": a, "predicted": p, "n": int(cm[i][j])}
            for i, a in enumerate(["Stayed", "Left"])
            for j, p in enumerate(["Predict stay", "Predict leave"])])
        st.altair_chart(
            alt.Chart(heat).mark_rect().encode(
                x=alt.X("predicted:N", title=None),
                y=alt.Y("actual:N", title=None),
                color=alt.Color("n:Q", legend=None,
                                scale=alt.Scale(scheme="pinkyellowgreen",
                                                reverse=True)),
            ).properties(height=240)
            + alt.Chart(heat).mark_text(fontSize=24, fontWeight="bold").encode(
                x="predicted:N", y="actual:N", text="n:Q"),
            width="stretch")
        st.caption(f"Of {cm[1].sum()} who really left, it caught "
                   f"**{cm[1][1]}**. It also wrongly flagged **{cm[0][1]}** "
                   f"who stayed. Drag the threshold in the sidebar to trade "
                   f"one against the other.")
    with right:
        st.subheader("ROC curve")
        roc = pd.DataFrame({"fpr": metrics["roc_curve"]["fpr"],
                            "tpr": metrics["roc_curve"]["tpr"]})
        st.altair_chart(
            alt.Chart(roc).mark_area(opacity=0.18, color=VIOLET).encode(
                x=alt.X("fpr:Q", title="False alarms"),
                y=alt.Y("tpr:Q", title="Leavers caught"))
            + alt.Chart(roc).mark_line(color=VIOLET, size=3).encode(
                x="fpr:Q", y="tpr:Q")
            + alt.Chart(pd.DataFrame({"fpr": [0, 1], "tpr": [0, 1]})).mark_line(
                color=FAINT, strokeDash=[6, 4]).encode(x="fpr:Q", y="tpr:Q"),
            width="stretch")
        st.caption("Further above the dashed line is better. The dashed line "
                   "is guessing.")

    with st.expander("Settings the tuning search picked"):
        st.json(metrics["best_params"])

# ===================================================== 5 · explore the data
else:
    st.title("Explore the data")
    if df is None:
        st.error(f"HR.csv not found at {CSV_PATH}.")
        st.stop()

    numeric = df.select_dtypes(include="number").columns.tolist()
    cats = [c for c in df.columns if c not in numeric and c != "Attrition"]
    nums = [c for c in numeric if c != "EmployeeNumber"]

    a, b = st.columns(2)
    with a:
        st.subheader("Who leaves, by group")
        by = st.selectbox("Group by", cats,
                          index=cats.index("JobRole")
                          if "JobRole" in cats else 0)
        rate = (df.assign(left=(df["Attrition"] == "Yes").astype(int))
                  .groupby(by, as_index=False)
                  .agg(rate=("left", "mean"), n=("left", "size")))
        st.altair_chart(
            alt.Chart(rate).mark_bar(cornerRadiusEnd=4).encode(
                x=alt.X("rate:Q", title="Share who left",
                        axis=alt.Axis(format="%")),
                y=alt.Y(f"{by}:N", sort="-x", title=None),
                color=alt.Color("rate:Q", legend=None,
                                scale=alt.Scale(scheme="plasma")),
                tooltip=[by, alt.Tooltip("rate:Q", format=".1%"), "n:Q"]
            ).properties(height=min(70 + 34 * len(rate), 420)),
            width="stretch")
    with b:
        st.subheader("Distribution by outcome")
        col = st.selectbox("Column", nums,
                           index=nums.index("MonthlyIncome")
                           if "MonthlyIncome" in nums else 0)
        st.altair_chart(
            alt.Chart(df).mark_bar(opacity=0.7).encode(
                x=alt.X(f"{col}:Q", bin=alt.Bin(maxbins=30), title=col),
                y=alt.Y("count()", stack=None, title="Employees"),
                color=alt.Color("Attrition:N", title="Left?",
                                scale=alt.Scale(domain=["No", "Yes"],
                                                range=[STAY, LEAVE]))
            ).properties(height=min(70 + 34 * 10, 420)), width="stretch")

    with st.expander("Raw data"):
        st.dataframe(df, width="stretch", hide_index=True)
