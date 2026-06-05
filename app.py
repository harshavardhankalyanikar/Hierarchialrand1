import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')
plt.style.use('ggplot')

st.set_page_config(page_title="Credit Card Segmentation with Hierarchical Clustering", layout="wide")

# Load CSS

def load_css(file):
    if os.path.exists(file):
        with open(file) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css("style.css")

st.markdown(
    """
<div class="card">
<h1>💳 Credit Card Customer Segmentation</h1>
<p>Explore unsupervised segmentation using <b>hierarchical clustering</b> on the credit card dataset and predict cluster membership for new customers.</p>
</div>
""",
    unsafe_allow_html=True,
)

@st.cache_data
def load_data():
    return pd.read_csv(os.path.join("data", "CC GENERAL.csv"))

@st.cache_data
def load_artifacts():
    model_dir = os.path.join("models")
    return {
        "model": joblib.load(os.path.join(model_dir, "hierarchical_model.pkl")),
        "scaler": joblib.load(os.path.join(model_dir, "scaler.pkl")),
        "feature_columns": joblib.load(os.path.join(model_dir, "feature_columns.pkl")),
    }


def engineer_features(df_in):
    df = df_in.copy()
    df["MINIMUM_PAYMENTS"] = df["MINIMUM_PAYMENTS"].fillna(df["MINIMUM_PAYMENTS"].median())
    df["CREDIT_LIMIT"] = df["CREDIT_LIMIT"].fillna(df["CREDIT_LIMIT"].median())
    df["AVG_PURCHASE_VALUE"] = np.where(
        df["PURCHASES_TRX"] > 0,
        df["PURCHASES"] / df["PURCHASES_TRX"],
        0,
    )
    df["PAYMENT_RATIO"] = np.where(
        df["CREDIT_LIMIT"] > 0,
        df["PAYMENTS"] / df["CREDIT_LIMIT"],
        0,
    )
    df["BALANCE_RATIO"] = np.where(
        df["CREDIT_LIMIT"] > 0,
        df["BALANCE"] / df["CREDIT_LIMIT"],
        0,
    )
    df["CASH_ADVANCE_RATIO"] = np.where(
        df["PURCHASES"] + 1 > 0,
        df["CASH_ADVANCE"] / (df["PURCHASES"] + 1),
        0,
    )
    df["PURCHASES_FRACTION"] = np.where(
        df["BALANCE"] > 0,
        df["PURCHASES"] / (df["BALANCE"] + 1),
        0,
    )
    return df

try:
    df = load_data()
    artifacts = load_artifacts()
except FileNotFoundError as error:
    st.error(f"Required dataset or model artifact not found: {error}")
    st.stop()

model = artifacts["model"]
scaler = artifacts["scaler"]
feature_columns = artifacts["feature_columns"]

st.markdown("<div class='card'>", unsafe_allow_html=True)
st.subheader("📊 Dataset Preview")
st.write(f"**Dataset shape:** {df.shape[0]} rows × {df.shape[1]} columns")
st.dataframe(df.head(10))
st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<div class='card'>", unsafe_allow_html=True)
st.subheader("🧹 Data Cleaning and Feature Engineering")

cleaned = engineer_features(df)
st.write("Missing values are filled for key numeric fields, and derived features are added for clustering.")
st.dataframe(cleaned[feature_columns].head(5))
st.markdown("</div>", unsafe_allow_html=True)

X = cleaned[feature_columns]
X_scaled = scaler.transform(X)
cluster_labels = getattr(model, "labels_", None)
if cluster_labels is None:
    cluster_labels = model.fit_predict(X_scaled)
cleaned["Cluster"] = cluster_labels

cluster_centroids = np.vstack(
    [X_scaled[cluster_labels == cluster].mean(axis=0) for cluster in sorted(np.unique(cluster_labels))]
)

st.markdown("<div class='card'>", unsafe_allow_html=True)
st.subheader("📌 Cluster Assignment Summary")
st.write("The dataset has been clustered using the saved hierarchical clustering model.")
cluster_counts = cleaned["Cluster"].value_counts().sort_index()
st.table(cluster_counts.rename_axis('Cluster').reset_index(name='Count'))

fig_counts, ax_counts = plt.subplots(figsize=(8, 4))
bright_colors = ["#ff6f61", "#6b5b95", "#88b04b", "#ffcc5c", "#009688", "#e76f51", "#2a9d8f"]
cluster_counts.plot(kind='bar', color=bright_colors[: len(cluster_counts)], ax=ax_counts)
ax_counts.set_title('Cluster Counts', color='#333333')
ax_counts.set_xlabel('Cluster', color='#333333')
ax_counts.set_ylabel('Number of Customers', color='#333333')
ax_counts.grid(axis='y', linestyle='--', alpha=0.6)
ax_counts.set_facecolor('#fcfcfc')
for spine in ax_counts.spines.values():
    spine.set_visible(False)
st.pyplot(fig_counts)
st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<div class='card'>", unsafe_allow_html=True)
st.subheader("📈 Cluster Profile")
cluster_profile = (
    cleaned.groupby("Cluster")[
        ["BALANCE", "PURCHASES", "CASH_ADVANCE", "PAYMENTS", "CREDIT_LIMIT", "AVG_PURCHASE_VALUE", "PAYMENT_RATIO", "BALANCE_RATIO"]
    ]
    .mean()
    .round(2)
)
st.dataframe(cluster_profile)
st.markdown("</div>", unsafe_allow_html=True)

pca = PCA(n_components=2, random_state=42)
pca_components = pca.fit_transform(X_scaled)
cleaned["PCA1"] = pca_components[:, 0]
cleaned["PCA2"] = pca_components[:, 1]

st.markdown("<div class='card'>", unsafe_allow_html=True)
st.subheader("🎯 Cluster Visualization (PCA)")
fig, ax = plt.subplots(figsize=(10, 7))
bright_palette = ["#ff6f61", "#6b5b95", "#88b04b", "#ffcc5c", "#009688", "#e76f51", "#2a9d8f"]
sns.scatterplot(
    data=cleaned,
    x="PCA1",
    y="PCA2",
    hue="Cluster",
    palette=bright_palette[: cleaned['Cluster'].nunique()],
    s=120,
    edgecolor='black',
    linewidth=0.7,
    alpha=0.9,
    ax=ax,
)
ax.set_title('Hierarchical Cluster Visualization in PCA Space', color='#222222', fontsize=18)
ax.set_xlabel("PCA Component 1", color='#222222')
ax.set_ylabel("PCA Component 2", color='#222222')
ax.set_facecolor('#fafafa')
ax.grid(color='#dddddd', linestyle='--', linewidth=0.8)
legend = ax.legend(title='Cluster', frameon=True)
legend.get_frame().set_facecolor('#ffffff')
legend.get_frame().set_edgecolor('#dddddd')
st.pyplot(fig)
st.markdown("</div>", unsafe_allow_html=True)

def assign_cluster_to_new_sample(sample_scaled, centroids):
    distances = np.linalg.norm(centroids - sample_scaled, axis=1)
    return int(np.argmin(distances))

st.markdown("<div class='card'>", unsafe_allow_html=True)
st.subheader("🔍 Lookup Customer Cluster")
selected_customer = st.selectbox("Select customer ID", df["CUST_ID"].tolist())
selected_row = df[df["CUST_ID"] == selected_customer]
selected_row_features = engineer_features(selected_row)[feature_columns]
selected_cluster = assign_cluster_to_new_sample(scaler.transform(selected_row_features)[0], cluster_centroids)

st.write(f"**Customer {selected_customer} belongs to Cluster {selected_cluster}.**")
profile = cluster_profile.loc[selected_cluster] if selected_cluster in cluster_profile.index else None
if profile is not None:
    st.write("Cluster average profile:")
    st.table(profile)
st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<div class='card'>", unsafe_allow_html=True)
st.subheader("🧪 Predict Cluster for a New Customer")
with st.form(key="new_customer_form"):
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        balance = st.number_input("Balance", min_value=0.0, value=1000.0)
        purchases = st.number_input("Purchases", min_value=0.0, value=500.0)
        cash_advance = st.number_input("Cash Advance", min_value=0.0, value=0.0)
        purchases_trx = st.number_input("Purchases Transactions", min_value=0, value=5)
    with col2:
        balance_frequency = st.number_input("Balance Frequency", min_value=0.0, max_value=1.0, value=0.8)
        oneoff_purchases = st.number_input("One-off Purchases", min_value=0.0, value=250.0)
        purchases_frequency = st.number_input("Purchases Frequency", min_value=0.0, max_value=1.0, value=0.45)
        credit_limit = st.number_input("Credit Limit", min_value=0.0, value=5000.0)
    with col3:
        installments_purchases = st.number_input("Installments Purchases", min_value=0.0, value=250.0)
        oneoff_purchases_frequency = st.number_input("One-off Purchase Frequency", min_value=0.0, max_value=1.0, value=0.15)
        purchases_installments_frequency = st.number_input("Installment Purchase Frequency", min_value=0.0, max_value=1.0, value=0.2)
        payments = st.number_input("Payments", min_value=0.0, value=700.0)
    with col4:
        cash_advance_frequency = st.number_input("Cash Advance Frequency", min_value=0.0, max_value=1.0, value=0.0)
        cash_advance_trx = st.number_input("Cash Advance Transactions", min_value=0, value=0)
        minimum_payments = st.number_input("Minimum Payments", min_value=0.0, value=200.0)
        tenure = st.number_input("Tenure", min_value=1, max_value=12, value=12)

    prc_full_payment = st.number_input("Percent Full Payment", min_value=0.0, max_value=1.0, value=0.0)
    submit = st.form_submit_button("Predict Cluster")

if submit:
    new_customer = pd.DataFrame([
        {
            "BALANCE": balance,
            "BALANCE_FREQUENCY": balance_frequency,
            "PURCHASES": purchases,
            "ONEOFF_PURCHASES": oneoff_purchases,
            "INSTALLMENTS_PURCHASES": installments_purchases,
            "CASH_ADVANCE": cash_advance,
            "PURCHASES_FREQUENCY": purchases_frequency,
            "ONEOFF_PURCHASES_FREQUENCY": oneoff_purchases_frequency,
            "PURCHASES_INSTALLMENTS_FREQUENCY": purchases_installments_frequency,
            "CASH_ADVANCE_FREQUENCY": cash_advance_frequency,
            "CASH_ADVANCE_TRX": cash_advance_trx,
            "PURCHASES_TRX": purchases_trx,
            "CREDIT_LIMIT": credit_limit,
            "PAYMENTS": payments,
            "MINIMUM_PAYMENTS": minimum_payments,
            "PRC_FULL_PAYMENT": prc_full_payment,
            "TENURE": tenure,
        }
    ])
    new_features = engineer_features(new_customer)[feature_columns]
    new_scaled = scaler.transform(new_features)
    new_cluster = assign_cluster_to_new_sample(new_scaled[0], cluster_centroids)
    st.success(f"New customer is assigned to Cluster {new_cluster}.")
    if new_cluster in cluster_profile.index:
        st.write("Cluster summary for this assignment:")
        st.table(cluster_profile.loc[[new_cluster]])

st.markdown("</div>", unsafe_allow_html=True)