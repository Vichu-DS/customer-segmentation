from pathlib import Path
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.clustering import ClusteringModels
from src.preprocessor import Preprocessor


DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Mall_Customers.csv"
FEATURES = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
SEGMENT_NAMES = {
    0: "Conservative Spenders",
    1: "Target Customers",
    2: "Luxury Shoppers",
    3: "Young Spenders",
    4: "Mature Savers",
}
RECOMMENDATIONS = {
    0: "Focus on value-based marketing and discounts.",
    1: "Use premium recommendations and loyalty offers.",
    2: "Promote exclusive products and luxury bundles.",
    3: "Use trend-led offers and social campaigns.",
    4: "Use family-oriented offers and dependable value messaging.",
}


st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="CS",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.4rem;
        font-weight: 700;
        color: #184a90;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .subtle {
        color: #596579;
        text-align: center;
        margin-bottom: 1.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data():
    """Load the customer CSV once per app session."""
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def train_prediction_model(n_clusters):
    """Train a reusable K-Means model for the prediction tab."""
    df = load_data()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[FEATURES])
    model, labels = ClusteringModels.kmeans(X_scaled, n_clusters=n_clusters)
    return model, scaler, labels


def run_clustering(X_scaled, model_choice, n_clusters):
    """Run the selected clustering model and return model plus labels."""
    if model_choice == "K-Means":
        return ClusteringModels.kmeans(X_scaled, n_clusters=n_clusters)
    if model_choice == "Hierarchical":
        return ClusteringModels.hierarchical(X_scaled, n_clusters=n_clusters)
    if model_choice == "DBSCAN":
        return ClusteringModels.dbscan(X_scaled)
    return ClusteringModels.gmm(X_scaled, n_components=n_clusters)


def valid_silhouette_labels(labels):
    unique_labels = set(labels)
    return len(unique_labels) > 1 and -1 not in unique_labels


def main():
    st.markdown('<p class="main-header">Customer Segmentation System</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="subtle">Explore mall customer groups using clustering models.</p>',
        unsafe_allow_html=True,
    )

    st.sidebar.header("Configuration")
    n_clusters = st.sidebar.slider("Number of Clusters", 2, 10, 5)
    model_choice = st.sidebar.selectbox(
        "Algorithm",
        ["K-Means", "Hierarchical", "DBSCAN", "GMM"],
    )

    df = load_data()
    preprocessor = Preprocessor()
    X_scaled, _ = preprocessor.preprocess(df, FEATURES)

    if "clustered_df" not in st.session_state:
        default_model, default_labels = ClusteringModels.kmeans(X_scaled, n_clusters=n_clusters)
        clustered_df = df.copy()
        clustered_df["Cluster"] = default_labels
        st.session_state.clustered_df = clustered_df
        st.session_state.model = default_model
        st.session_state.model_choice = "K-Means"

    metric_col1, metric_col2, metric_col3 = st.columns(3)
    metric_col1.metric("Total Customers", len(df))
    metric_col2.metric("Avg Age", f"{df['Age'].mean():.1f}")
    metric_col3.metric("Avg Income", f"${df['Annual Income (k$)'].mean():.1f}k")

    tab1, tab2, tab3, tab4 = st.tabs(["Data Overview", "Clustering", "Visualizations", "Predict"])

    with tab1:
        st.subheader("Raw Data")
        st.dataframe(df.head(10), width="stretch")

        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            st.subheader("Age Distribution")
            fig = px.histogram(df, x="Age", nbins=20, color_discrete_sequence=["#1f77b4"])
            st.plotly_chart(fig, width="stretch")

        with chart_col2:
            st.subheader("Income vs Spending Score")
            fig = px.scatter(
                df,
                x="Annual Income (k$)",
                y="Spending Score (1-100)",
                color="Gender",
                size="Age",
                hover_data=["CustomerID"],
            )
            st.plotly_chart(fig, width="stretch")

    with tab2:
        st.subheader("Run Clustering Algorithm")

        if st.button("Run Clustering", type="primary"):
            with st.spinner("Training model..."):
                model, labels = run_clustering(X_scaled, model_choice, n_clusters)
                clustered_df = df.copy()
                clustered_df["Cluster"] = labels

                st.session_state.clustered_df = clustered_df
                st.session_state.model = model
                st.session_state.model_choice = model_choice

        labels = st.session_state.clustered_df["Cluster"].to_numpy()
        if valid_silhouette_labels(labels):
            score = silhouette_score(X_scaled, labels)
            st.success(f"{st.session_state.model_choice} silhouette score: {score:.3f}")
        else:
            st.info("Silhouette score is unavailable when clusters include noise or only one group.")

        st.subheader("Clustered Data")
        st.dataframe(
            st.session_state.clustered_df[
                ["CustomerID", "Gender", "Age", "Annual Income (k$)", "Spending Score (1-100)", "Cluster"]
            ].head(20),
            width="stretch",
        )

        csv = st.session_state.clustered_df.to_csv(index=False)
        st.download_button(
            label="Download Results",
            data=csv,
            file_name="clustered_customers.csv",
            mime="text/csv",
        )

    with tab3:
        st.subheader("Interactive 3D Visualization")
        clustered_df = st.session_state.clustered_df

        fig = px.scatter_3d(
            clustered_df,
            x="Age",
            y="Annual Income (k$)",
            z="Spending Score (1-100)",
            color=clustered_df["Cluster"].astype(str),
            symbol="Gender",
            size="Annual Income (k$)",
            opacity=0.75,
            title="Customer Segments in 3D Space",
        )
        st.plotly_chart(fig, width="stretch")

        st.subheader("Cluster Profiles")
        cluster_profiles = clustered_df.groupby("Cluster")[FEATURES].mean()
        st.bar_chart(cluster_profiles)

    with tab4:
        st.subheader("Predict Segment for New Customer")

        input_col1, input_col2, input_col3 = st.columns(3)
        with input_col1:
            age = st.number_input("Age", 18, 100, 30)
        with input_col2:
            income = st.number_input("Annual Income (k$)", 10, 200, 50)
        with input_col3:
            spending = st.number_input("Spending Score (1-100)", 1, 100, 50)

        if st.button("Predict Segment", type="primary"):
            model, scaler, _ = train_prediction_model(n_clusters)
            input_data = np.array([[age, income, spending]])
            input_scaled = scaler.transform(input_data)
            cluster = int(model.predict(input_scaled)[0])

            segment = SEGMENT_NAMES.get(cluster, f"Segment {cluster}")
            recommendation = RECOMMENDATIONS.get(cluster, "Use a general marketing approach.")

            st.success(f"This customer belongs to: {segment}")
            st.info(f"Marketing strategy: {recommendation}")


if __name__ == "__main__":
    main()
