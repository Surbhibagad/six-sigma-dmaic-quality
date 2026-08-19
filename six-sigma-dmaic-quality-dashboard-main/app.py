# app.py  — Six Sigma + ML (DMAIC) Dashboard
import io
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# -------------------- PAGE + THEME --------------------
st.set_page_config(page_title="DMAIC Quality Dashboard", page_icon="✅", layout="wide")

# lightweight CSS for a cleaner look
st.markdown("""
<style>
/* app container width tweak */
.block-container{padding-top:1.2rem; padding-bottom:2rem;}
/* cards */
.card{border-radius:16px; padding:14px 16px; border:1px solid rgba(255,255,255,0.08); background:rgba(255,255,255,0.03);}
.kpi{font-size:14px; opacity:0.7; margin-bottom:4px;}
.kpi-val{font-size:24px; font-weight:700; line-height:1.1;}
.badge{display:inline-block; padding:4px 10px; border-radius:999px; font-size:12px; border:1px solid rgba(255,255,255,0.12);}
.hint{opacity:.8; font-size:13px;}
hr{opacity:.2}
</style>
""", unsafe_allow_html=True)

# -------------------- CONSTANTS --------------------
REQUIRED_COLS = ["defect_type", "defect_location", "inspection_method", "repair_cost"]
DATE_COL = "defect_date"  # optional
APP_DIR = Path(__file__).resolve().parent

# -------------------- HELPERS --------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load(APP_DIR / "severity_model.pkl")            # sklearn Pipeline (ColumnTransformer + RF)
    y_le = joblib.load(APP_DIR / "severity_label_encoder.pkl")      # LabelEncoder for target
    return model, y_le

def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if DATE_COL in out.columns:
        out[DATE_COL] = pd.to_datetime(out[DATE_COL], errors="coerce")
    if "repair_cost" in out.columns:
        out["repair_cost"] = pd.to_numeric(out["repair_cost"], errors="coerce")
    return out

def pareto_table(series: pd.Series) -> pd.DataFrame:
    counts = series.value_counts(dropna=False).sort_values(ascending=False)
    cum = (counts.cumsum() / counts.sum() * 100).round(2)
    tb = pd.DataFrame({"Count": counts, "CumPercent": cum})
    tb.index.name = "Category"
    return tb

def weekly_counts(dates: pd.Series):
    if dates.isna().all(): return None
    ts = dates.dropna().dt.to_period("W").value_counts().sort_index().astype(int)
    ts.index = ts.index.to_timestamp()
    return ts

def kpi(label, value, fmt=None):
    st.markdown('<div class="card"><div class="kpi">'+label+'</div><div class="kpi-val">'+
                (fmt.format(value) if fmt else str(value))+'</div></div>', unsafe_allow_html=True)

def validate_cols(df: pd.DataFrame):
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    return missing

# -------------------- LOAD MODEL --------------------
MODEL_OK, MODEL_ERR = True, ""
try:
    model, y_le = load_artifacts()
except Exception as e:
    MODEL_OK, MODEL_ERR = False, str(e)

# -------------------- SIDEBAR (DMAIC NAV) --------------------
st.sidebar.header("DMAIC Navigation")
section = st.sidebar.radio("Go to", ["Define / Measure", "Analyze (ML)", "Improve", "Control", "Single Prediction", "About"], index=0)
st.sidebar.markdown("---")

st.sidebar.subheader("Upload Data")
uploaded = st.sidebar.file_uploader(
    f"CSV with: {', '.join(REQUIRED_COLS)}  (+ optional {DATE_COL})",
    type=["csv"], key="uploader"
)

# keep df in session for Single Prediction dropdowns
if "df_store" not in st.session_state:
    st.session_state.df_store = None

if uploaded:
    try:
        df_raw = pd.read_csv(uploaded)
        st.session_state.df_store = clean_df(df_raw)
    except Exception as e:
        st.sidebar.error(f"Failed to read CSV: {e}")

df = st.session_state.df_store

# -------------------- HEADER --------------------
st.markdown("### ✅ Six Sigma + ML Quality Dashboard")
st.caption("A practical DMAIC-aligned dashboard to measure, analyze, improve and control defect severity and cost.")

# -------------------- DEFINE / MEASURE --------------------
if section == "Define / Measure":
    st.markdown('<span class="badge">Step: Define + Measure</span>', unsafe_allow_html=True)
    st.write("Identify the problem, understand the baseline, and measure current performance.")
    st.markdown('<div class="hint">Tip: Upload your latest defects CSV in the sidebar to begin.</div>', unsafe_allow_html=True)
    if df is None:
        st.info("No data loaded yet. Upload a CSV from the sidebar.")
        st.stop()

    miss = validate_cols(df)
    if miss:
        st.error(f"Missing required columns: {miss}")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi("Rows", len(df))
    with c2: kpi("Unique Defect Types", df["defect_type"].nunique())
    with c3: kpi("Unique Locations", df["defect_location"].nunique())
    with c4: kpi("Avg Repair Cost", df["repair_cost"].mean(), "{:.2f}")

    st.markdown("#### Data Preview")
    st.dataframe(df.head(25), use_container_width=True)

    st.markdown("#### Distribution — Defect Types")
    st.bar_chart(df["defect_type"].value_counts())

    st.markdown("#### Distribution — Inspection Methods")
    st.bar_chart(df["inspection_method"].value_counts())

    st.markdown("#### Pareto — Defect Types (Count)")
    pt = pareto_table(df["defect_type"])
    st.dataframe(pt, use_container_width=True)
    st.bar_chart(pt["Count"])

# -------------------- ANALYZE (ML) --------------------
elif section == "Analyze (ML)":
    st.markdown('<span class="badge">Step: Analyze</span>', unsafe_allow_html=True)
    st.write("Use ML to predict severity and reveal high-risk combinations (root-cause focus).")

    if df is None:
        st.info("Upload a CSV in the sidebar to run predictions.")
        st.stop()
    if not MODEL_OK:
        st.error(f"Model not loaded: {MODEL_ERR}")
        st.stop()

    miss = validate_cols(df)
    if miss:
        st.error(f"Missing required columns: {miss}")
        st.stop()

    # keep only the needed columns, ensure numeric cost
    X = df[REQUIRED_COLS].copy()
    X["repair_cost"] = pd.to_numeric(X["repair_cost"], errors="coerce")
    X = X.dropna(subset=["repair_cost"])
    if X.empty:
        st.warning("After cleaning, no rows left to predict. Check 'repair_cost' values.")
        st.stop()

    # PREDICT
    try:
        y_pred = model.predict(X)
        y_prob = None
        # if clf supports predict_proba, show probability summary
        if hasattr(model, "predict_proba"):
            try:
                y_prob = model.predict_proba(X)
            except Exception:
                y_prob = None
        pred_labels = y_le.inverse_transform(y_pred)
    except Exception as e:
        st.error(f"Prediction failed. Check data types & categories. Details: {e}")
        st.stop()

    df_pred = df.loc[X.index].copy()
    df_pred["PredictedSeverity"] = pred_labels

    # KPIs
    counts = df_pred["PredictedSeverity"].value_counts()
    total = int(len(df_pred))
    pcrit = float(counts.get("Critical", 0)/total*100 if total else 0)

    c1, c2, c3 = st.columns(3)
    with c1: kpi("Predicted Records", total)
    with c2: kpi("Predicted Critical (%)", pcrit, "{:.1f}%")
    with c3: kpi("Avg Repair Cost", df_pred["repair_cost"].mean(), "{:.2f}")

    st.markdown("#### Predicted Severity Distribution")
    st.bar_chart(counts)

    st.markdown("#### Avg Repair Cost by Predicted Severity")
    grp = df_pred.groupby("PredictedSeverity")["repair_cost"].mean().sort_values(ascending=False)
    st.bar_chart(grp)

    st.markdown("#### Highest-Risk Combinations (by Critical rate)")
    risk = (
        df_pred.assign(is_crit=(df_pred["PredictedSeverity"]=="Critical").astype(int))
               .groupby(["defect_type","defect_location"])
               .agg(Count=("is_crit","size"), CriticalRate=("is_crit","mean"),
                    AvgCost=("repair_cost","mean"))
               .reset_index()
               .sort_values(["CriticalRate","Count"], ascending=[False, False])
    )
    st.dataframe(risk.head(25), use_container_width=True)

    # optional probability summary (if available)
    if y_prob is not None:
        try:
            prob_df = pd.DataFrame(y_prob, columns=[f"P({c})" for c in y_le.classes_], index=X.index)
            preview = pd.concat([df_pred[["defect_type","defect_location","inspection_method","repair_cost","PredictedSeverity"]], prob_df], axis=1)
            with st.expander("View per-row prediction probabilities"):
                st.dataframe(preview.head(50), use_container_width=True)
        except Exception:
            pass

    # Download
    out = io.BytesIO()
    df_pred.to_csv(out, index=False)
    st.download_button("📥 Download Predictions CSV", out.getvalue(), "predictions_with_severity.csv", "text/csv")

    st.markdown('<div class="hint">Analyze takeaway: Focus on top type×location pairs with highest CriticalRate; revise inspection or process parameters accordingly.</div>', unsafe_allow_html=True)

# -------------------- IMPROVE --------------------
elif section == "Improve":
    st.markdown('<span class="badge">Step: Improve</span>', unsafe_allow_html=True)
    st.write("Translate insights to actions and simulate impact.")
    st.markdown("""
- **Inspection Upgrade:** If manual checks correlate with Critical, trial **Automated** for those pairs.
- **Standard Work:** Create checklists for Top-3 risky type×location combos.
- **Cost Gates:** Auto-flag items when `repair_cost` > threshold; add senior QA review.
- **Focused Sampling:** Increase sampling frequency for high-risk combinations.
- **Feedback Loop:** Capture operator notes → re-train quarterly.
    """)
    if df is None:
        st.info("Upload a CSV to tailor actions to your data.")

# -------------------- CONTROL --------------------
elif section == "Control":
    st.markdown('<span class="badge">Step: Control</span>', unsafe_allow_html=True)
    st.write("Monitor KPIs and stability; prevent regression.")
    if df is None:
        st.info(f"Upload a CSV (with optional `{DATE_COL}`) to see a control-like chart.")
        st.stop()

    if DATE_COL in df.columns:
        ts = weekly_counts(df[DATE_COL])
        if ts is not None and len(ts) > 0:
            center_line = float(ts.mean())
            ucl = center_line + 3 * np.sqrt(center_line)
            lcl = max(0.0, center_line - 3 * np.sqrt(center_line))
            control_data = pd.DataFrame({
                "Weekly defects": ts,
                "Center line": center_line,
                "UCL": ucl,
                "LCL": lcl,
            }, index=ts.index)

            st.markdown("#### Weekly Defect c-Chart")
            st.line_chart(control_data)

            out_of_control = ts[(ts > ucl) | (ts < lcl)]
            if out_of_control.empty:
                st.success("No weekly counts fall outside the calculated control limits.")
            else:
                st.warning(f"{len(out_of_control)} week(s) fall outside the control limits and should be investigated.")
                st.dataframe(out_of_control.rename("Defect count"), use_container_width=True)

            st.caption(
                f"Center line: {center_line:.2f} · UCL: {ucl:.2f} · LCL: {lcl:.2f}. "
                "Limits use a c-chart approximation for weekly defect counts."
            )
        else:
            st.warning(f"`{DATE_COL}` found but no usable dates. Ensure valid timestamps.")
    else:
        st.info(f"No `{DATE_COL}` column found. Add it to unlock a time-trend control view.")

    st.markdown("#### KPIs to Track")
    st.markdown("""
- % Predicted **Critical**
- Average **Repair Cost**
- Top-3 **type×location** risk combos
- **Model drift** (re-train quarterly)
    """)

# -------------------- SINGLE PREDICTION --------------------
elif section == "Single Prediction":
    st.markdown('<span class="badge">Quick Check: Single Prediction</span>', unsafe_allow_html=True)
    if not MODEL_OK:
        st.error(f"Model not loaded: {MODEL_ERR}")
        st.stop()

    # options from data if available; else free-text fallbacks
    if df is not None:
        dt_opts = sorted(df["defect_type"].dropna().astype(str).unique().tolist())
        loc_opts = sorted(df["defect_location"].dropna().astype(str).unique().tolist())
        insp_opts = sorted(df["inspection_method"].dropna().astype(str).unique().tolist())
    else:
        dt_opts = ["Cosmetic","Functional","Structural"]
        loc_opts = ["Top","Bottom","Left","Right","Center"]
        insp_opts = ["Manual","Automated"]

    c1, c2 = st.columns(2)
    with c1:
        defect_type = st.selectbox("defect_type", options=dt_opts, index=0)
        defect_location = st.selectbox("defect_location", options=loc_opts, index=0)
        inspection_method = st.selectbox("inspection_method", options=insp_opts, index=0)
    with c2:
        repair_cost = st.number_input("repair_cost", min_value=0.0, value=1000.0, step=50.0)

    if st.button("Predict"):
        row = pd.DataFrame([{
            "defect_type": defect_type,
            "defect_location": defect_location,
            "inspection_method": inspection_method,
            "repair_cost": repair_cost
        }])
        try:
            pred = model.predict(row)
            label = y_le.inverse_transform(pred)[0]
            st.success(f"Predicted Severity: **{label}**")

            # show probabilities if available
            if hasattr(model, "predict_proba"):
                try:
                    prob = model.predict_proba(row)[0]
                    prob_df = pd.DataFrame({"Class": y_le.classes_, "Probability": prob}).sort_values("Probability", ascending=False)
                    st.markdown("#### Confidence")
                    st.bar_chart(prob_df.set_index("Class")["Probability"])
                except Exception:
                    pass

            st.markdown('<div class="hint">Action: if this combo trends Critical, tighten inspection or add a cost gate.</div>', unsafe_allow_html=True)
        except Exception as e:
            st.error(f"Prediction failed: {e}")

# -------------------- ABOUT --------------------
else:
    st.subheader("How this maps to Six Sigma (DMAIC)")
    st.markdown("""
- **Define**: Quality issue = high severity + high cost.
- **Measure**: Ingest data, compute distributions, Pareto on major CTQs.
- **Analyze**: Use ML to predict severity; identify risky type×location pairs.
- **Improve**: Apply targeted inspection/process changes.
- **Control**: Track KPIs and time trends; re-train to prevent drift.
    """)
    st.caption("Built with scikit-learn (pipeline + RandomForest) and Streamlit.")
