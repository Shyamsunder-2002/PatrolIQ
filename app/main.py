"""
PatrolIQ - Smart Safety Analytics Platform
Main Streamlit Application
"""

import streamlit as st
import pandas as pd
import yaml
import os

# Page configuration
st.set_page_config(
    page_title="PatrolIQ - Smart Safety Analytics",
    page_icon="🚔",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #FF4B4B;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #FAFAFA;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #262730;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border-left: 4px solid #FF4B4B;
    }
    .info-box {
        background-color: #1E1E1E;
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    # Removed external image link that was not loading
    st.title("🚔 PatrolIQ")
    st.markdown("---")
    st.markdown("### Navigation")
    st.markdown("""
    Use the pages in the sidebar to explore:
    - **Geographic Hotspots**: Crime concentration zones
    - **Temporal Analysis**: Time-based crime patterns
    - **Dimensionality Reduction**: PCA & t-SNE visualizations
    - **Model Performance**: Clustering metrics
    """)
    st.markdown("---")
    st.markdown("### About")
    st.info("""
    PatrolIQ analyzes **500,000 Chicago crime records** using unsupervised machine learning 
    to identify hotspots and patterns for data-driven police deployment.
    """)

# Main page
st.markdown('<div class="main-header">🚔 PatrolIQ</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Smart Safety Analytics Platform</div>', unsafe_allow_html=True)

# Introduction
st.markdown("""
## Welcome to PatrolIQ

PatrolIQ is a comprehensive urban safety intelligence platform that leverages unsupervised machine learning 
to analyze crime patterns and optimize police resource allocation.

### 🎯 Project Objectives

- **Crime Hotspot Identification**: Geographic clustering to identify high-crime areas
- **Temporal Pattern Analysis**: Understand when crimes occur most frequently
- **Data-Driven Insights**: Visualize complex patterns using dimensionality reduction
- **Resource Optimization**: Help law enforcement deploy resources effectively

### 📊 Dataset Overview
""")

# Load and display data summary
try:
    data_summary_path = os.path.join('data', 'processed', 'data_summary.yaml')
    if os.path.exists(data_summary_path):
        with open(data_summary_path, 'r') as f:
            summary = yaml.safe_load(f)
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Records", f"{summary.get('total_records', 'N/A'):,}")
        
        with col2:
            st.metric("Crime Types", summary.get('crime_types', 'N/A'))
        
        with col3:
            st.metric("Districts", summary.get('districts', 'N/A'))
        
        with col4:
            st.metric("Arrest Rate", summary.get('arrest_rate', 'N/A'))
        
        st.markdown(f"**Date Range**: {summary.get('date_range', 'N/A')}")
    else:
        st.warning("ℹ️ Data summary not available. Please run the preprocessing pipeline first.")
except Exception as e:
    st.error(f"Error loading data summary: {e}")

st.markdown("---")

# Methodology
st.markdown("""
## 🔬 Methodology

### Clustering Analysis
- **K-Means**: Identifies distinct crime concentration zones
- **DBSCAN**: Detects high-density areas and filters noise
- **Hierarchical**: Shows relationships between crime zones

### Dimensionality Reduction
- **PCA**: Reduces features while retaining 70%+ variance
- **t-SNE**: Creates 2D visualizations of crime patterns

### MLflow Integration
All experiments are tracked with MLflow for reproducibility and model management.
""")

st.markdown("---")

# Key Features
col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    ### 🗺️ Geographic Analysis
    - Interactive crime heatmaps
    - Cluster boundary visualization
    - Risk zone identification
    - District-level statistics
    """)

with col2:
    st.markdown("""
    ### ⏰ Temporal Analysis
    - Hourly crime distribution
    - Day of week patterns
    - Seasonal trends
    - Peak danger time identification
    """)

st.markdown("---")

# Getting Started
st.markdown("""
## 🚀 Getting Started

1. **Explore Geographic Hotspots**: Navigate to the Geographic Hotspots page to see crime concentration zones
2. **Analyze Temporal Patterns**: Check the Temporal Analysis page for time-based insights
3. **View Dimensionality Reduction**: Explore PCA and t-SNE visualizations
4. **Review Model Performance**: Compare clustering algorithm metrics

💡 **Tip**: Use the sidebar to navigate between different analysis pages.
""")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #888;'>
    <p>Built with ❤️ using Streamlit | Data Source: Chicago Data Portal | Powered by ML</p>
</div>
""", unsafe_allow_html=True)
