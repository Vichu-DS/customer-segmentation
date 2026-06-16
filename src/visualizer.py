import matplotlib.pyplot as plt
from numbers import Integral
import plotly.express as px
import plotly.graph_objects as go

class Visualizer:
    @staticmethod
    def plot_clusters_3d(df, labels, features, title="3D Cluster Visualization"):
        """Interactive 3D plot using Plotly"""
        if len(features) < 3:
            raise ValueError("plot_clusters_3d requires at least three feature names.")

        df_plot = df.copy()
        df_plot['Cluster'] = [str(label) for label in labels]
        
        fig = px.scatter_3d(
            df_plot, 
            x=features[0], 
            y=features[1], 
            z=features[2],
            color='Cluster',
            title=title,
            opacity=0.7
        )
        return fig
    
    @staticmethod
    def plot_elbow(inertias, max_k=None, silhouette_scores=None):
        """Plot inertia values and optional silhouette scores for k values."""
        if silhouette_scores is None and max_k is not None and not isinstance(max_k, Integral):
            silhouette_scores = max_k
            max_k = None

        if max_k is not None and max_k < 2:
            raise ValueError("max_k must be at least 2.")

        if max_k is not None and len(inertias) != max_k - 1:
            raise ValueError("Length of inertias must match k values from 2 to max_k.")

        if silhouette_scores is not None and len(silhouette_scores) != len(inertias):
            raise ValueError("silhouette_scores must have the same length as inertias.")

        k_range = list(range(2, max_k + 1)) if max_k is not None else list(range(2, len(inertias) + 2))

        if silhouette_scores is None:
            fig, ax1 = plt.subplots(figsize=(8, 5))
            ax2 = None
        else:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Elbow plot
        ax1.plot(k_range, inertias, 'bo-')
        ax1.set_xlabel('Number of Clusters (k)')
        ax1.set_ylabel('Inertia')
        ax1.set_title('Elbow Method')
        ax1.grid(True)
        
        if ax2 is not None:
            # Silhouette plot
            ax2.plot(k_range, silhouette_scores, 'ro-')
            ax2.set_xlabel('Number of Clusters (k)')
            ax2.set_ylabel('Silhouette Score')
            ax2.set_title('Silhouette Analysis')
            ax2.grid(True)
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def plot_cluster_profiles(df, labels, features):
        """Radar chart for cluster profiles"""
        df_plot = df.copy()
        df_plot['Cluster'] = labels
        cluster_means = df_plot.groupby('Cluster')[features].mean()
        
        fig = go.Figure()
        for cluster in cluster_means.index:
            fig.add_trace(go.Scatterpolar(
                r=cluster_means.loc[cluster].values,
                theta=features,
                fill='toself',
                name=f'Cluster {cluster}'
            ))
        
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            showlegend=True,
            title='Cluster Profiles'
        )
        return fig


ClusteringVisualizer = Visualizer
