# app/app.py
"""
CLV UI (updated)
- Prediction horizon moved to main UI inside the "Predict" tab.
- Added "Segmentation" tab to filter / list High / Medium / Low customers.
- Training remains manual (sidebar). Terminal prints training metrics.
- Uses a pre-trained 90-day XGBoost model (train in sidebar then use Predict/Segment).
"""
import io
import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from xgboost import XGBRegressor
import plotly.express as px
import plotly.graph_objects as go


# allow importing sibling backend package
APP_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(APP_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from backend.storage import data_path, model_path

# -------------------- Page config & CSS (dark theme + blue buttons) --------------------
st.set_page_config(page_title="CLV Prediction", layout="wide")

st.markdown(
    """
    <style>
      .reportview-container, .main, .block-container { background-color: #0f1115; color: #e6eef8; }
      .css-1d391kg { background-color: #0b0c0f; }
      h1, h2, h3, .stMarkdown h1 { color: #ffffff; }
      .stButton>button { background-color:#1e6fff; color: white; padding: 8px 16px; border-radius: 8px; font-weight: 600; }
      .css-1lsmgbg .css-1e5imcs { padding: 8px 10px; font-size: 14px; }
      .stMetric > div[role="figure"] { background-color: #0b1a2b; }
      .css-1v0mbdj { gap: 6px; }
      .stDownloadButton>button { background-color:#1e6fff; color:white; border-radius:8px; padding:6px 12px; }
      .stSelectbox>div>div>div { background-color:#111317; color:#e6eef8; }

      /* Reduce global font size */
html, body, .block-container {
    font-size: 14px !important;
}

/* Reduce header sizes */
h1 {
    font-size: 28px !important;
}
h2 {
    font-size: 22px !important;
}
h3 {
    font-size: 18px !important;
}

/* Reduce input/select sizes */
.stSelectbox > div > div > div,
.stNumberInput input,
.stTextInput input {
    font-size: 14px !important;
    padding: 6px 10px !important;
}

/* Reduce button text size */
.stButton > button {
    font-size: 14px !important;
    padding: 6px 14px !important;
}

/* Metric font fix */
.stMetric label, .stMetric div {
    font-size: 16px !important;
}

    </style>
    """,
    unsafe_allow_html=True,
)

# -------------------- Constants --------------------
MODEL_HORIZON = 90  # model trained for 90-day horizon
FEATURES = ["RecencyDays", "TotalOrders", "AvgOrderValue", "TotalSpend", "SpendPerDay", "CustomerAgeDays"]
DEFAULT_MODEL_FILE = "clv_model_xgb.joblib"
RANDOM_SEED = 42

# -------------------- Helpers: load file from /data candidates --------------------
def try_load_from_data_folder():
    candidates = [
        "realistic_ecom_clv_90d.csv",
        "clv_1m_90d.csv",
        "customer_model.csv",
        "realistic_ecom_clv.csv",
        "clv_dataset.csv",
    ]
    for name in candidates:
        p = data_path(name)
        if os.path.exists(p):
            try:
                df = pd.read_csv(p)
                return df, name
            except Exception:
                continue
    # fallback: first CSV in data dir
    data_dir = Path(data_path(""))
    if data_dir.exists():
        csvs = sorted(data_dir.glob("*.csv"))
        if csvs:
            try:
                df = pd.read_csv(str(csvs[0]))
                return df, os.path.basename(str(csvs[0]))
            except Exception:
                pass
    return None, None

def load_trained_model():
    model_file = model_path(DEFAULT_MODEL_FILE)
    if not os.path.exists(model_file):
        return None, None
    obj = joblib.load(model_file)
    return obj.get("model"), obj.get("features")

# -------------------- Sidebar: Data & Train --------------------
with st.sidebar:
    st.title("Data")
    uploaded = st.file_uploader("Upload dataset (CSV/XLSX)", type=["csv", "xlsx", "xls"])
    if st.button("Load from /data"):
        st.session_state["_use_local"] = True

    st.write("---")
    st.header("Model training")
    # st.caption("Click Train to train a 90-day model. Metrics print to terminal only.")
    train_btn = st.button("Train model")

    st.write("---")
    # st.caption("Notes: model horizon = 90 days. For best accuracy retrain on transaction-level data for desired horizon.")

# -------------------- Load dataset --------------------
df = None
loaded_name = None
if uploaded is not None:
    try:
        if uploaded.name.endswith((".xls", ".xlsx")):
            df = pd.read_excel(uploaded)
        else:
            df = pd.read_csv(uploaded)
        loaded_name = uploaded.name
        st.sidebar.success(f"Uploaded: {uploaded.name}")
    except Exception as e:
        st.sidebar.error(f"Failed to parse upload: {e}")
        st.stop()
elif st.session_state.get("_use_local", False):
    df, loaded_name = try_load_from_data_folder()
    if df is None:
        st.sidebar.error("No valid CSV found in /data.")
    else:
        st.sidebar.success(f"Loaded dataset from /data: {loaded_name}")

if df is None:
    st.title("Customer Lifetime Value (CLV)")
    st.info("Upload a dataset or click 'Load from /data' to continue.")
    st.stop()

# Ensure features exist
for c in FEATURES:
    if c not in df.columns:
        df[c] = 0.0

# detect aggregated vs transactional
is_transactional = {"InvoiceDate", "CustomerID"}.issubset(set(df.columns))
can_train_aggregated = "FutureSpend" in df.columns

# -------------------- Page header and tabs --------------------
st.title("Customer Lifetime Value (CLV) Prediction System")
# st.markdown("Upload an aggregated customer dataset (one row per customer). Train the 90-day model in the sidebar, then use the tabs below.")

tab_predict, tab_segment, tab_visuals = st.tabs(["Predict", "Segmentation", "Visuals"])

# -------------------- TRAINING behavior (sidebar button) --------------------
if train_btn:
    if not can_train_aggregated:
        st.sidebar.error("Training requires aggregated dataset with 'FutureSpend' column.")
    else:
        X = df[FEATURES].astype(float)
        y = df["FutureSpend"].astype(float)
        stratify_arr = (y > 0).astype(int).values
        try:
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=stratify_arr)
        except Exception:
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=RANDOM_SEED)

        st.sidebar.info("Training XGBoost model (90-day) — this runs in the app process, please wait...")
        model = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, random_state=RANDOM_SEED, n_jobs=-1, verbosity=0)
        model.fit(Xtr, ytr)

        ypred = model.predict(Xte)
        r2 = r2_score(yte, ypred)
        mae = mean_absolute_error(yte, ypred)

        joblib.dump({"model": model, "features": FEATURES, "model_horizon": MODEL_HORIZON}, model_path(DEFAULT_MODEL_FILE))
        st.sidebar.success("Model trained & saved.")

        # Terminal output
        total_customers = len(df)
        buyers = int((df["FutureSpend"] > 0).sum())
        non_buyers = total_customers - buyers
        print()
        print("Model Training Completed (XGBoost)")
        print(f"R² Score: {r2:.4f}")
        print(f"Mean Absolute Error (MAE): {mae:.4f}")
        print()
        print()
        print("--- Customer CLV Training Summary ---")
        print(f"Total customers in dataset: {total_customers:,}")
        print()
        print("Breakdown:")
        print(f"💰 FutureSpend > 0 : {buyers:,} customers")
        print(f"❌ FutureSpend = 0 : {non_buyers:,} customers")
        print()
        if hasattr(model, "feature_importances_"):
            fi = pd.DataFrame({"Feature": FEATURES, "Importance": model.feature_importances_}).sort_values("Importance", ascending=False).head(5)
            fi["Importance"] = fi["Importance"].map(lambda x: f"{x:.6f}")
            print("--- Top 5 Feature Importance (What the model learned) ---")
            print(fi.to_string(index=False))
        print()

# -------------------- PREDICT TAB --------------------
with tab_predict:
    st.header("Predict for a single CustomerID")
    # st.markdown("Choose horizon (days) and a CustomerID. The model is trained for 90 days; results are scaled to the chosen horizon (scaled = model90d * horizon/90).")
    # Horizon moved here (main area)
    predict_horizon = st.number_input("Prediction horizon (days)", min_value=1, max_value=365, value=90, step=1, key="predict_horizon")

    st.write("")  # spacing
    # customer select
    cust_ids = df["CustomerID"].astype(str).unique().tolist()
    cust_options = cust_ids if len(cust_ids) <= 20000 else cust_ids[:20000]
    selected = st.selectbox("CustomerID (limited list)", options=cust_options)

    if st.button("Predict for selected CustomerID"):
        model, feats = load_trained_model()
        if model is None:
            st.error("No trained model found. Train the model first in the sidebar.")
        else:
            row = df[df["CustomerID"].astype(str) == str(selected)]
            if row.empty:
                st.error("Selected customer not found in dataset.")
            else:
                # ensure feature alignment
                for f in feats:
                    if f not in row.columns:
                        row[f] = 0.0
                rowX = row[feats].astype(float)
                pred90 = float(model.predict(rowX)[0])
                scaled = max(0.0, round(pred90 * (float(predict_horizon) / float(MODEL_HORIZON)), 2))
                st.success(f"Predicted CLV (next {predict_horizon} days): ₹{scaled:,.2f}")
                print(f"[PREDICT single] customer={selected} | model90d=₹{pred90:.2f} | scaled_{predict_horizon}d=₹{scaled:.2f}")

    st.write("---")
    # st.caption("Tip: Use the Segmentation tab to run predictions for the entire dataset and filter high/medium/low customers.")

# -------------------- SEGMENTATION TAB --------------------
with tab_segment:
# Assumptions: df is the aggregated customer dataframe, FEATURES is list of feature columns,
# model_path(...) saves the model as clv_model_xgb.joblib and load_artifacts loads it (or use joblib.load).


    # keys used in session_state
    _SS_PRED_KEY = "__seg_preds_df__"
    _SS_PARAMS_KEY = "__seg_params__"

    # small helper to load model (returns model & features)
    def _load_model_for_seg():
        model_file = model_path("clv_model_xgb.joblib")
        if not os.path.exists(model_file):
            return None, None
        try:
            obj = joblib.load(model_file)
            return obj.get("model"), obj.get("features", FEATURES)
        except Exception:
            return None, None

    def _compute_predictions(df_in, model, feats):
        """
        Predict for all customers. Return DataFrame with CustomerID, Predicted, and other columns.
        """
        X_all = df_in[feats].copy()
        # ensure numeric dtype
        X_all = X_all.astype(float, errors="ignore").fillna(0.0)
        preds = model.predict(X_all)
        out = df_in[["CustomerID"]].copy()
        out["Predicted"] = np.round(preds, 2)
        # keep original features to show in table if needed
        out = out.join(df_in[feats], how="left")
        return out

    def _segment_df(pred_df, high_thr, med_thr):
        dfc = pred_df.copy()
        # thresholds: >= high -> High; >= med & < high -> Medium; < med -> Low
        dfc["Segment"] = np.where(dfc["Predicted"] >= high_thr, "High",
                                np.where(dfc["Predicted"] >= med_thr, "Medium", "Low"))
        return dfc

    # --- PAGE UI ---
    st.header("Segmentation")
    st.write("Run predictions for all customers, then filter by High / Medium / Low value. You can download the lists.")

    # controls
    seg_horizon = st.number_input("Segmentation horizon (days)", min_value=1, value=MODEL_HORIZON, step=1)
    high_threshold = st.number_input("High threshold (₹)", min_value=0.0, value=1000.0, step=50.0)
    medium_threshold = st.number_input("Medium threshold (₹)", min_value=0.0, value=200.0, step=50.0)

    # load model and check
    model_obj, model_feats = _load_model_for_seg()
    if model_obj is None:
        st.warning("No trained model found. Train a 90-day model first under 'Model training' tab.")
    else:
        # decide if we must recompute predictions (if missing or parameters changed)
        prev_params = st.session_state.get(_SS_PARAMS_KEY)
        need_compute = False
        if _SS_PRED_KEY not in st.session_state:
            need_compute = True
        else:
            # if model feature list changed or thresholds/horizon changed we may recompute later when user asks
            if prev_params is None:
                need_compute = True
            else:
                # only recompute model preds if features changed (model updated) or horizon changed (we will scale)
                if prev_params.get("feats") != model_feats or prev_params.get("model_mtime") != os.path.getmtime(model_path("clv_model_xgb.joblib")):
                    need_compute = True

        # run predictions on demand
        if st.button("Predict & Segment (all customers)") or need_compute:
            with st.spinner("Running predictions for all customers — this may take a moment..."):
                try:
                    preds_df = _compute_predictions(df, model_obj, model_feats)
                    # store raw preds
                    st.session_state[_SS_PRED_KEY] = preds_df
                    st.session_state[_SS_PARAMS_KEY] = {
                        "high_thr": float(high_threshold),
                        "med_thr": float(medium_threshold),
                        "horizon": int(seg_horizon),
                        "feats": model_feats,
                        "model_mtime": os.path.getmtime(model_path("clv_model_xgb.joblib"))
                    }
                    st.success("Predictions completed and cached for UI.")
                except Exception as e:
                    st.error(f"Failed to run predictions: {e}")

        # if cached predictions exist, show controls to filter
        if _SS_PRED_KEY in st.session_state:
            preds_df = st.session_state[_SS_PRED_KEY].copy()

            # if user changed thresholds/horizon after caching, re-segment in-memory (no need to re-predict)
            params = st.session_state.get(_SS_PARAMS_KEY, {})
            if params.get("high_thr") != float(high_threshold) or params.get("med_thr") != float(medium_threshold):
                # re-segment stored preds and update stored params
                seged = _segment_df(preds_df, float(high_threshold), float(medium_threshold))
                st.session_state[_SS_PRED_KEY] = seged
                params["high_thr"] = float(high_threshold)
                params["med_thr"] = float(medium_threshold)
                st.session_state[_SS_PARAMS_KEY] = params
                preds_df = seged
            else:
                # ensure Segment column exists
                if "Segment" not in preds_df.columns:
                    preds_df = _segment_df(preds_df, float(high_threshold), float(medium_threshold))
                    st.session_state[_SS_PRED_KEY] = preds_df

            # compute counts
            counts = preds_df["Segment"].value_counts().reindex(["High","Medium","Low"]).fillna(0).astype(int)

            c1, c2, c3 = st.columns(3)
            c1.metric("High-value", f"{counts['High']:,}")
            c2.metric("Medium-value", f"{counts['Medium']:,}")
            c3.metric("Low-value", f"{counts['Low']:,}")

            st.markdown("---")
            show_segment = st.selectbox("Show segment", options=["High", "Medium", "Low"], index=0)
            rows_to_show = st.slider("Rows to show", min_value=5, max_value=500, value=25, step=5)

            # filter and display
            filtered = preds_df[preds_df["Segment"] == show_segment].sort_values("Predicted", ascending=False)
            st.write(f"Showing top {rows_to_show:,} customers in **{show_segment}** segment (by predicted {seg_horizon}-day spend).")
            st.dataframe(filtered[["CustomerID", "Predicted"] + model_feats].head(rows_to_show), use_container_width=True)

            # allow download of that segment
            csv_buf = io.StringIO()
            filtered.to_csv(csv_buf, index=False)
            csv_bytes = csv_buf.getvalue().encode("utf-8")
            st.download_button(f"Download {show_segment} customers CSV", data=csv_bytes, file_name=f"{show_segment.lower()}_segment_{seg_horizon}d.csv", mime="text/csv")

        else:
            st.info("No cached predictions — click 'Predict & Segment (all customers)' to run predictions for all customers.")

# -------------------- Footer --------------------
st.write("---")
# st.caption("Notes: Model trains for 90 days. Predictions for other horizons are scaled (model90d * horizon/90). For production accuracy retrain on transaction-level data for the chosen horizon.")

# -------------------- VISUALS TAB --------------------

with tab_visuals:
    st.header("Visual Dashboard — Predictions & Charts (Auto-Run)")

    # Read horizon from Predict tab (fallback to MODEL_HORIZON)
    vis_horizon = int(st.session_state.get("predict_horizon", MODEL_HORIZON))
    st.caption(f"Using horizon from Predict tab: {vis_horizon} days")

    # Load model (must exist)
    model, feats = load_trained_model()
    if model is None:
        st.error("No trained model found. Train the model first in the sidebar.")
        st.stop()

    # Cached prediction function
    # NOTE: leading underscore in `_model` tells Streamlit not to hash the model object.
    @st.cache_data(show_spinner=False)
    def run_visual_predictions(_model, df_hashable, feats_tuple, vis_horizon_val, model_mtime):
        """
        _model : model object (not hashed)
        df_hashable : a small hashable fingerprint of the dataframe (avoid passing whole df if very large)
        feats_tuple : tuple of feature names (hashable)
        vis_horizon_val : int
        model_mtime : float (file mtime) to invalidate cache when model changes
        Returns: out_df (with Predicted_{vis_horizon}d), pred_col
        """
        # NOTE: we purposely do not use the df_hashable as data — the caller will reconstruct df from outer scope.
        # Reconstruct features DataFrame from outer-scope `df` (which is not hashed here):
        X_all = df[list(feats_tuple)].astype(float).copy()
        for f in feats_tuple:
            if f not in X_all.columns:
                X_all[f] = 0.0
        X_all = X_all[list(feats_tuple)]
        preds_90d = _model.predict(X_all)
        scale = float(vis_horizon_val) / float(MODEL_HORIZON)
        preds_scaled = np.round(preds_90d * scale, 2)
        out = df.copy()
        pred_col = f"Predicted_{vis_horizon_val}d"
        out[pred_col] = preds_scaled
        return out, pred_col

    # create small fingerprint to include in cache key (avoid passing whole df)
    # using len & last modified mtime of dataset file if available, else row count
    try:
        data_file_path = data_path(loaded_name) if loaded_name else None
        data_mtime = os.path.getmtime(data_file_path) if data_file_path and os.path.exists(data_file_path) else None
        df_fingerprint = (len(df), int(data_mtime) if data_mtime else 0)
    except Exception:
        df_fingerprint = (len(df), 0)

    model_file_path = model_path(DEFAULT_MODEL_FILE)
    model_mtime = os.path.getmtime(model_file_path) if os.path.exists(model_file_path) else 0

    # Call cached function (pass model as _model)
    with st.spinner("Preparing visuals..."):
        out, pred_col = run_visual_predictions(model, df_fingerprint, tuple(feats), vis_horizon, model_mtime)

    # ---------- Distribution (Plotly) ----------
    fig_dist = px.histogram(
        out, x=pred_col, nbins=80, marginal="rug",
        title=f"Distribution of predicted CLV ({vis_horizon}d)",
        labels={pred_col: "Predicted CLV (₹)"}
    )
    fig_dist.update_layout(template="plotly_dark", bargap=0.02)
    st.plotly_chart(fig_dist, width="stretch")

    # ---------- Top N bar (Plotly) ----------
    TOP_N = st.slider("Top N customers", 5, 100, 20, key="vis_topN")
    topN = out.sort_values(by=pred_col, ascending=False).head(TOP_N)
    if not topN.empty:
        fig_top = px.bar(
            topN[::-1], x=pred_col, y="CustomerID", orientation="h",
            title=f"Top {TOP_N} customers by predicted CLV ({vis_horizon}d)",
            text=pred_col
        )
        fig_top.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
        fig_top.update_layout(template="plotly_dark", margin=dict(l=100))
        st.plotly_chart(fig_top, width="stretch")
    else:
        st.info("No customers to show in top-N chart.")

    # ---------- Quick segment counts ----------
    th_high = st.session_state.get("seg_high", 1000)
    th_med = st.session_state.get("seg_med", 200)

    high_mask = out[pred_col] > th_high
    med_mask = (out[pred_col] > th_med) & (~high_mask)
    low_mask = ~high_mask & ~med_mask

    c1, c2, c3 = st.columns(3)
    c1.metric("High-value", f"{int(high_mask.sum()):,}")
    c2.metric("Medium-value", f"{int(med_mask.sum()):,}")
    c3.metric("Low-value", f"{int(low_mask.sum()):,}")

    # ---------- Segment table + download ----------
    seg_choice = st.selectbox("Show segment table", ["High", "Medium", "Low"], key="vis_seg_show")
    SHOW_N = st.slider("Rows to show", 5, 200, 25, key="vis_seg_rows")

    if seg_choice == "High":
        subset = out[high_mask]
    elif seg_choice == "Medium":
        subset = out[med_mask]
    else:
        subset = out[low_mask]

    st.dataframe(
        subset[["CustomerID", pred_col]].sort_values(by=pred_col, ascending=False).head(SHOW_N).rename(columns={pred_col: "Predicted (₹)"})
    )

    st.download_button(
        "Download full predictions CSV",
        data=out.to_csv(index=False).encode("utf-8"),
        file_name=f"predictions_{vis_horizon}d.csv",
        mime="text/csv"
    )

