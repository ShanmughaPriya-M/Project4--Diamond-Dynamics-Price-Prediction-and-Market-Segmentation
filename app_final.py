import streamlit as st
import pandas as pd
import numpy as np
import pickle

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="💎 Diamond Dynamics", page_icon="💎", layout="wide")
st.title("💎 Diamond Dynamics")
st.markdown("Price Prediction & Market Segmentation")
st.markdown("---")

# ── Load all saved artifacts ──────────────────────────────────────────────────
@st.cache(allow_output_mutation=True)
def load_models():
    # ── Price prediction artifacts (from untitled7.py) ────────────────────────
    caps                     = pickle.load(open("caps.pkl",                 "rb"))
    pt_features, skewed_cols = pickle.load(open("pt_features.pkl",          "rb"))
    pt_target                = pickle.load(open("pt_target.pkl",             "rb"))
    oe                       = pickle.load(open("ordinal_encoder.pkl",       "rb"))
    preprocessor             = pickle.load(open("preprocessor.pkl",          "rb"))
    reg_model                = pickle.load(open("best_regression_model.pkl", "rb"))

    # ── Clustering artifacts (from clustering.py) ─────────────────────────────
    scaler_cluster = pickle.load(open("scaler_cluster.pkl",        "rb"))
    kmeans         = pickle.load(open("cluster_model.pkl", "rb"))
    enc_cluster    = pickle.load(open("encoder_model.pkl", "rb"))

    return (caps, pt_features, skewed_cols, pt_target,
            oe, preprocessor, reg_model,
            scaler_cluster, kmeans, enc_cluster)

try:
    (caps, pt_features, skewed_cols, pt_target,
     oe, preprocessor, reg_model,
     scaler_cluster, kmeans, enc_cluster) = load_models()
    models_loaded = True
except Exception as e:
    st.warning(f"⚠️ Run both notebooks first to generate model files.\n\n`{e}`")
    models_loaded = False

# ── Cluster name mapping (from clustering.py) ─────────────────────────────────
CLUSTER_NAMES = {
    0: "Affordable Small Diamonds",
    1: "Mid-range Balanced Diamonds",
    2: "Premium Heavy Diamonds"
}

# ── Sidebar — User Inputs ─────────────────────────────────────────────────────
st.sidebar.header("🔷 Enter Diamond Attributes")

carat   = st.sidebar.number_input("Carat",           min_value=0.2,  max_value=5.0,   value=0.9,  step=0.01)
depth   = st.sidebar.number_input("Depth (%)",       min_value=40.0, max_value=80.0,  value=61.5, step=0.1)
table   = st.sidebar.number_input("Table (%)",       min_value=40.0, max_value=100.0, value=57.0, step=0.1)
x       = st.sidebar.number_input("X — Length (mm)", min_value=0.1,  max_value=15.0,  value=4.5,  step=0.01)
y_dim   = st.sidebar.number_input("Y — Width (mm)",  min_value=0.1,  max_value=60.0,  value=4.5,  step=0.01)
z       = st.sidebar.number_input("Z — Depth (mm)",  min_value=0.1,  max_value=10.0,  value=2.8,  step=0.01)

cut     = st.sidebar.selectbox("Cut",     ['Fair', 'Good', 'Very Good', 'Premium', 'Ideal'])
color   = st.sidebar.selectbox("Color",   ['J', 'I', 'H', 'G', 'F', 'E', 'D'])
clarity = st.sidebar.selectbox("Clarity", ['I1', 'SI2', 'SI1', 'VS2', 'VS1', 'VVS2', 'VVS1', 'IF'])

# ── Feature Engineering (must match untitled7.py exactly) ────────────────────
volume          = x * y_dim * z
dimension_ratio = (x + y_dim) / (2 * z) if z != 0 else 0

if carat <= 0.5:
    carat_cat = 'Light'
elif carat <= 1.5:
    carat_cat = 'Medium'
else:
    carat_cat = 'Heavy'

# ── Helper: prepare input for price prediction ────────────────────────────────
def prepare_price_input():
    # Step 1 — encode using ordinal encoder from untitled7.py
    cat_df = pd.DataFrame(
        [[cut, color, clarity, carat_cat]],
        columns=['cut', 'color', 'clarity', 'carat_category']
    )
    cut_enc, color_enc, clarity_enc, carat_cat_enc = oe.transform(cat_df)[0]

    # Step 2 — build raw input row
    input_data = pd.DataFrame([{
        'carat'          : carat,
        'depth'          : depth,
        'table'          : table,
        'x'              : x,
        'y'              : y_dim,
        'z'              : z,
        'volume'         : volume,
        'dimension_ratio': dimension_ratio,
        'cut_enc'        : cut_enc,
        'color_enc'      : color_enc,
        'clarity_enc'    : clarity_enc,
        'carat_cat_enc'  : carat_cat_enc
    }])

    # Step 3 — apply IQR caps (skip carat)
    for col in caps:
        if col in input_data.columns and col != 'carat':
            input_data[col] = np.clip(
                input_data[col],
                caps[col]['lower'],
                caps[col]['upper']
            )

    # Step 4 — apply PowerTransformer on skewed feature cols
    cols_to_transform = [c for c in skewed_cols if c in input_data.columns]
    if cols_to_transform:
        input_data[cols_to_transform] = pt_features.transform(
            input_data[cols_to_transform]
        )

    # Step 5 — apply preprocessor (StandardScaler via ColumnTransformer)
    X_input = preprocessor.transform(input_data)
    return X_input

# ── Helper: prepare input for clustering ─────────────────────────────────────
def prepare_cluster_input():
    # clustering.py used its own OrdinalEncoder (enc_cluster) on
    # ['cut', 'color', 'clarity'] only — no carat_category
    cluster_df = pd.DataFrame(
        [[carat, x, y_dim, z, cut, color, clarity]],
        columns=['carat', 'x', 'y', 'z', 'cut', 'color', 'clarity']
    )
    cluster_df[['cut', 'color', 'clarity']] = enc_cluster.transform(
        cluster_df[['cut', 'color', 'clarity']]
    )
    # Apply StandardScaler from clustering.py
    scaled_input = scaler_cluster.transform(cluster_df)
    return scaled_input

# ── Main Layout — Two Columns ─────────────────────────────────────────────────
col1, col2 = st.columns(2)

# ── Price Prediction ──────────────────────────────────────────────────────────
with col1:
    st.subheader("Price Prediction")
    if st.button("Predict Price"):
        if models_loaded:
            try:
                X_input = prepare_price_input()

                # Predict in transformed space then inverse transform
                pred_transformed = reg_model.predict(X_input)
                pred_inr = pt_target.inverse_transform(
                    pred_transformed.reshape(-1, 1)
                ).ravel()[0]

                st.success("**Estimated Diamond Price**")
                st.metric(label="Price (INR)", value=f"₹ {pred_inr:,.0f}")

            except Exception as e:
                st.error(f"Prediction error: {e}")
        else:
            st.error("Models not loaded.")

# ── Market Segmentation ───────────────────────────────────────────────────────
with col2:
    st.subheader("Market Segment")
    if st.button("Find Market Segment"):
        if models_loaded:
            try:
                scaled_input = prepare_cluster_input()

                # Predict cluster
                cluster_id   = kmeans.predict(scaled_input)[0]
                cluster_name = CLUSTER_NAMES.get(cluster_id, f"Cluster {cluster_id}")

                if "Premium" in cluster_name:
                    st.success(f"**{cluster_name}** 💎")
                elif "Affordable" in cluster_name:
                    st.info(f"**{cluster_name}** 💠")
                else:
                    st.warning(f"**{cluster_name}** 🔹")

                st.metric("Cluster ID",      str(cluster_id))
                st.metric("Carat Category",  carat_cat)

            except Exception as e:
                st.error(f"Cluster prediction error: {e}")
        else:
            st.error("Models not loaded.")

# ── Input Summary ─────────────────────────────────────────────────────────────
st.markdown("---")
with st.expander("📋 View Input Summary"):
    summary = {
        "Carat"          : carat,
        "Cut"            : cut,
        "Color"          : color,
        "Clarity"        : clarity,
        "Depth (%)"      : depth,
        "Table (%)"      : table,
        "X (mm)"         : x,
        "Y (mm)"         : y_dim,
        "Z (mm)"         : z,
        "Volume"         : round(volume, 3),
        "Dimension Ratio": round(dimension_ratio, 3),
        "Carat Category" : carat_cat,
    }
    st.table(pd.DataFrame(
        [(k, str(v)) for k, v in summary.items()],
        columns=["Attribute", "Value"]
    ))

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
