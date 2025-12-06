# PatrolIQ - Smart Safety Analytics Platform

<div align="center">

🚔 **AI-Powered Crime Analytics for Urban Safety**

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.29+-FF4B4B.svg)](https://streamlit.io)
[![MLflow](https://img.shields.io/badge/MLflow-2.9+-0194E2.svg)](https://mlflow.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

## 📋 Overview

PatrolIQ is a comprehensive urban safety intelligence platform that analyzes **500,000 Chicago crime records** using unsupervised machine learning to identify crime hotspots, understand temporal patterns, and provide data-driven insights for law enforcement resource optimization.

### ✨ Key Features

- **🗺️ Geographic Hotspot Detection**: K-Means, DBSCAN, and Hierarchical clustering for crime zone identification
- **⏰ Temporal Pattern Analysis**: Time-based clustering to identify peak crime periods
- **📉 Dimensionality Reduction**: PCA and t-SNE for data visualization and feature importance
- **📊 MLflow Integration**: Complete experiment tracking and model versioning
- **🎨 Interactive Dashboard**: Multi-page Streamlit application with real-time analytics
- **☁️ Cloud Deployment**: Ready for Streamlit Cloud deployment

## 🎯 Project Objectives

| Objective | Description |
|-----------|-------------|
| **Crime Hotspot Identification** | Use geographic clustering to find high-crime areas |
| **Temporal Pattern Discovery** | Identify when crimes occur most frequently |
| **Data Visualization** | Make complex patterns understandable through PCA & t-SNE |
| **Resource Optimization** | Help law enforcement deploy resources effectively |

## 📊 Dataset

- **Source**: [Chicago Data Portal - Crimes 2001 to Present](https://data.cityofchicago.org/Public-Safety/Crimes-2001-to-Present/ijzp-q8t2)
- **Total Records**: 8.4+ million crimes
- **Sample Size**: 500,000 records (configurable)
- **Features**: 22 variables including crime type, location, time, and outcomes
- **Crime Types**: 33 categories (Theft, Battery, Assault, Burglary, etc.)
- **Geographic Coverage**: Full Chicago city districts and wards

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip package manager
- 4GB+ RAM recommended

### Installation

1. **Clone the repository**:
```bash
cd PatrolIQ
```

2. **Create virtual environment** (optional but recommended):
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

### Running the Complete Pipeline

Execute the full analysis pipeline in order:

```powershell
# 1. Data Preprocessing (5-10 minutes)
python src/data_preprocessing.py

# 2. Feature Engineering (2-5 minutes)
python src/feature_engineering.py

# 3. Geographic Clustering (5-10 minutes)
python src/clustering/geographic_clustering.py

# 4. Temporal Clustering (3-5 minutes)
python src/clustering/temporal_clustering.py

# 5. PCA Analysis (2-3 minutes)
python src/dimensionality_reduction/pca_analysis.py

# 6. t-SNE Analysis (10-15 minutes - uses sampling for speed)
python src/dimensionality_reduction/tsne_analysis.py

# 7. MLflow Tracking (1 minute)
python src/mlflow_tracking.py
```

### Launch the Streamlit App

```bash
streamlit run app/main.py
```

The application will open in your browser at `http://localhost:8501`

## 📁 Project Structure

```
PatrolIQ/
├── data/
│   ├── raw/                          # Raw crime data (CSV)
│   └── processed/                    # Processed datasets
├── src/
│   ├── data_preprocessing.py         # Data sampling and cleaning
│   ├── feature_engineering.py        # Feature creation
│   ├── mlflow_tracking.py           # Experiment tracking
│   ├── clustering/
│   │   ├── geographic_clustering.py  # K-Means, DBSCAN, Hierarchical
│   │   └── temporal_clustering.py    # Time-based clustering
│   └── dimensionality_reduction/
│       ├── pca_analysis.py          # Principal Component Analysis
│       └── tsne_analysis.py         # t-SNE visualization
├── app/
│   ├── main.py                      # Streamlit main page
│   └── pages/
│       ├── 1_Geographic_Hotspots.py
│       ├── 2_Temporal_Analysis.py
│       ├── 3_Dimensionality_Reduction.py
│       └── 4_Model_Performance.py
├── models/                          # Saved models and results
├── config/
│   └── config.yaml                  # Configuration settings
├── requirements.txt                 # Python dependencies
└── README.md                        # This file
```

## 🔬 Methodology

### Clustering Algorithms

#### Geographic Hotspot Analysis
- **K-Means**: Identifies 5-10 distinct crime concentration zones
- **DBSCAN**: Density-based clustering with automatic noise detection
- **Hierarchical**: Creates dendrogram showing zone relationships
- **Evaluation**: Silhouette score (target: >0.5), Davies-Bouldin, Calinski-Harabasz

#### Temporal Pattern Analysis
- **K-Means**: Discovers 3-5 distinct time-based crime patterns
- **Features**: Hour, day of week, month, season with cyclical encoding
- **Insights**: Peak crime hours, weekend vs weekday, seasonal trends

### Dimensionality Reduction

#### PCA (Principal Component Analysis)
- Reduces 22+ features to 2-3 components
- Retains 70%+ variance
- Identifies most important features
- Creates interpretable 2D visualizations

#### t-SNE (t-Distributed Stochastic Neighbor Embedding)
- Non-linear dimensionality reduction
- 2D visualization of crime patterns
- Color-coded by crime type, time, season, arrest status

## 📈 Model Performance

### Geographic Clustering Results
- **Best Model**: Selected based on silhouette score
- **Silhouette Score**: >0.5 (good clustering)
- **Crime Zones**: 5-10 distinct hotspots identified
- **Noise Detection**: DBSCAN filters outliers effectively

### Temporal Clustering Results
- **Patterns Discovered**: 3-5 distinct time-based patterns
- **Peak Hours**: Identified through cluster analysis
- **Seasonal Trends**: Summer vs Winter crime variations

### Dimensionality Reduction Results
- **PCA Variance Explained**: 70-80%
- **Top Features**: Geographic coordinates, time variables, crime severity
- **t-SNE Convergence**: KL divergence < 3.0

## 🎨 Streamlit Application Pages

### 1. 🏠 Home
- Project overview and objectives
- Dataset summary statistics
- Quick navigation guide

### 2. 🗺️ Geographic Hotspots
- Interactive crime heatmap
- Cluster boundary visualization
- Risk zone identification (red/yellow/green)
- Cluster characteristics and statistics
- Filters: Crime type, date range, district

### 3. ⏰ Temporal Analysis
- Hourly crime distribution charts
- Day of week and monthly trends
- Seasonal pattern visualization
- Peak danger time identification
- Weekday vs weekend comparison
- Pattern-specific insights

### 4. 📉 Dimensionality Reduction
- PCA explained variance plots
- Feature importance rankings
- Component loadings analysis
- Interactive t-SNE visualizations
- Multi-perspective color coding

### 5. 📊 Model Performance
- Clustering metrics comparison
- Algorithm performance evaluation
- Best model selection
- Quality indicators and thresholds

## 🔧 Configuration

Edit `config/config.yaml` to customize:

```yaml
data:
  sample_size: 500000          # Number of records to sample
  random_seed: 42              # For reproducibility

clustering:
  geographic:
    kmeans:
      n_clusters_range: [5, 10]
    dbscan:
      eps: 0.01
      min_samples: 50

dimensionality_reduction:
  pca:
    n_components: 3
    variance_threshold: 0.70
  tsne:
    perplexity: 30
    n_iter: 1000
```

## 📦 Dependencies

Key packages:
- `pandas==2.1.4` - Data manipulation
- `numpy==1.26.2` - Numerical computing
- `scikit-learn==1.3.2` - Machine learning
- `streamlit==1.29.0` - Web application
- `mlflow==2.9.2` - Experiment tracking
- `plotly==5.18.0` - Interactive visualizations
- `pyyaml==6.0.1` - Configuration management

See `requirements.txt` for complete list.

## 🌐 Deployment to Streamlit Cloud

1. **Push to GitHub**:
```bash
git init
git add .
git commit -m "Initial commit"
git remote add origin <your-repo-url>
git push -u origin main
```

2. **Deploy on Streamlit Cloud**:
   - Go to [share.streamlit.io](https://share.streamlit.io)
   - Connect your GitHub repository
   - Select `app/main.py` as the main file
   - Click "Deploy"

## 📊 MLflow Experiment Tracking

View all experiments:

```bash
mlflow ui
```

Then navigate to `http://localhost:5000` to see:
- All clustering experiments
- Model parameters and metrics
- Artifacts (models, visualizations)
- Performance comparisons

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📝 :

This project is licensed under the MIT License.

## 🙏 Acknowledgments

- **Data Source**: [Chicago Data Portal](https://data.cityofchicago.org/)
- **Chicago Police Department**: For maintaining public crime data
- **Streamlit**: For the amazing web framework
- **scikit-learn**: For machine learning algorithms

## 📧 Contact

For questions or feedback, please open an issue on GitHub.

---

<div align="center">

**Built with ❤️ for safer cities**

*PatrolIQ - Making urban areas safer through data-driven insights*

</div>
