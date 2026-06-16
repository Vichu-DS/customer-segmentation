# Customer Segmentation using Unsupervised Learning

## Overview
End-to-end customer segmentation system using multiple clustering algorithms 
with interactive Streamlit deployment.

##  Features
- 4 Clustering Algorithms (K-Means, Hierarchical, DBSCAN, GMM)
- Automated Model Evaluation & Comparison
- Interactive 3D Visualizations
- Real-time Customer Prediction
- Docker Deployment Support

## Results
| Algorithm | Silhouette Score | Davies-Bouldin | Clusters |
|-----------|------------------|----------------|----------|
| K-Means   | 0.553            | 0.659          | 5        |
| Hierarchical | 0.541         | 0.671          | 5        |
| GMM       | 0.548            | 0.665          | 5        |
| DBSCAN    | 0.489            | 0.712          | 4        |

## Tech Stack
- Python, Scikit-learn, Pandas
- Plotly, Matplotlib, Seaborn
- Streamlit, Docker
- YAML Configuration

## Quick Start
```bash
git clone &lt;repo-url&gt;
cd customer-segmentation
pip install -r requirements.txt
python main.py
cd deployment && streamlit run app.py