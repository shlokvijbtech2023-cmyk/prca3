import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import AgglomerativeClustering

from scipy.cluster.hierarchy import dendrogram, linkage

st.set_page_config(page_title="Hierarchical Clustering", layout="wide")

st.title("Shlok Vij's Agglomerative Hierarchical Clustering on Credit Card Dataset")

# ---------------------------
# Upload Dataset
# ---------------------------
uploaded_file = st.file_uploader("Upload CC GENERAL Dataset", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.subheader("Raw Dataset")
    st.write(df.head())

    # ---------------------------
    # Data Cleaning
    # ---------------------------
    df = df.fillna(df.mean(numeric_only=True))

    # Select only numeric columns
    df_numeric = df.select_dtypes(include=[np.number])

    st.subheader("After Cleaning (Numeric Data)")
    st.write(df_numeric.head())

    # ---------------------------
    # Scaling
    # ---------------------------
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df_numeric)

    # ---------------------------
    # PCA
    # ---------------------------
    st.subheader("PCA Dimensionality Reduction")

    pca = PCA(n_components=2)
    pca_data = pca.fit_transform(scaled_data)

    st.write("Explained Variance Ratio:", pca.explained_variance_ratio_)

    # ---------------------------
    # Dendrogram
    # ---------------------------
    st.subheader("Dendrogram")

    linked = linkage(scaled_data, method='ward')

    fig1, ax1 = plt.subplots(figsize=(10, 5))
    dendrogram(linked, ax=ax1)
    ax1.set_title("Dendrogram")
    ax1.set_xlabel("Data Points")
    ax1.set_ylabel("Distance")

    st.pyplot(fig1)

    # ---------------------------
    # Select number of clusters
    # ---------------------------
    st.subheader("Select Number of Clusters")
    k = st.slider("Number of clusters", 2, 6, 3)

    # ---------------------------
    # Agglomerative Clustering
    # ---------------------------
    model = AgglomerativeClustering(n_clusters=k, linkage='ward')
    labels = model.fit_predict(scaled_data)

    # ---------------------------
    # Visualization
    # ---------------------------
    st.subheader("Cluster Visualization")

    fig2, ax2 = plt.subplots()
    scatter = ax2.scatter(pca_data[:, 0], pca_data[:, 1], c=labels)
    ax2.set_title("Clusters (PCA Reduced)")
    ax2.set_xlabel("Principal Component 1")
    ax2.set_ylabel("Principal Component 2")

    st.pyplot(fig2)

    # ---------------------------
    # Add cluster labels
    # ---------------------------
    df['Cluster'] = labels

    st.subheader("Clustered Data")
    st.write(df.head())

    # ---------------------------
    # Cluster Insights
    # ---------------------------
    st.subheader("Cluster Insights")

    cluster_summary = df.groupby('Cluster').mean(numeric_only=True)
    st.write(cluster_summary)

    st.success("Clustering Completed Successfully")