"""
Dimensionality Reduction Page
PCA and t-SNE visualizations
"""

import streamlit as st
import pandas as pd
import yaml
import os
import plotly.express as px
import numpy as np
import plotly.graph_objects as go
from PIL import Image

st.set_page_config(page_title="Dimensionality Reduction", page_icon="📉", layout="wide")

st.title("📉 Dimensionality Reduction")
st.markdown("---")

# Create tabs
tab1, tab2 = st.tabs(["🔍 PCA Analysis", "🎨 t-SNE Visualization"])

with tab1:
    st.subheader("Principal Component Analysis (PCA)")
    
    try:
        # Load PCA results
        results_path = os.path.join('models', 'pca_results.yaml')
        transformed_path = os.path.join('models', 'pca_transformed.csv')
        
        with open(results_path, 'r') as f:
            pca_results = yaml.load(f, Loader=yaml.Loader)
        
        pca_data = pd.read_csv(transformed_path)
        
        # Display metrics
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Variance Explained", 
                     f"{pca_results['total_variance_explained']*100:.2f}%")
        
        with col2:
            st.metric("Number of Components", pca_results['n_components'])
        
        with col3:
            st.metric("Top Feature", pca_results['top_5_features'][0])
        
        st.markdown("---")
        
        # Explained variance
        st.markdown("### Explained Variance by Component")
        
        var_df = pd.DataFrame({
            'Component': [f'PC{i+1}' for i in range(len(pca_results['explained_variance_ratio']))],
            'Explained Variance': pca_results['explained_variance_ratio'],
            'Cumulative Variance': pca_results['cumulative_variance']
        })
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.bar(var_df, x='Component', y='Explained Variance',
                        title="Explained Variance Ratio",
                        color='Explained Variance',
                        color_continuous_scale='Blues')
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.line(var_df, x='Component', y='Cumulative Variance',
                         title="Cumulative Explained Variance",
                         markers=True)
            fig.add_hline(y=0.7, line_dash="dash", line_color="red",
                         annotation_text="70% threshold")
            st.plotly_chart(fig, use_container_width=True)
        
        # Feature importance
        st.markdown("### Feature Importance")
        
        importance_df = pd.DataFrame(pca_results['feature_importance']).head(15)
        
        fig = px.bar(importance_df, x='Importance', y='Feature',
                    orientation='h',
                    title="Top 15 Most Important Features",
                    color='Importance',
                    color_continuous_scale='Viridis')
        fig.update_layout(yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig, use_container_width=True)
        
        # Component loadings
        st.markdown("### Principal Component Loadings")
        
        selected_pc = st.selectbox("Select Principal Component", 
                                   [f'PC{i+1}' for i in range(pca_results['n_components'])])
        
        loadings = pca_results['component_loadings'][selected_pc]
        loadings_df = pd.DataFrame(loadings)
        
        fig = px.bar(loadings_df, x='Loading', y='Feature',
                    orientation='h',
                    title=f"Top Features for {selected_pc}",
                    color='Loading',
                    color_continuous_scale='RdBu_r',
                    range_color=[-loadings_df['Loading'].abs().max(), 
                                loadings_df['Loading'].abs().max()])
        fig.update_layout(yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig, use_container_width=True)
        
        # Display visualization
        st.markdown("### PCA Visualizations")
        viz_path = os.path.join('models', 'pca_analysis.png')
        if os.path.exists(viz_path):
            image = Image.open(viz_path)
            st.image(image, caption="PCA Analysis Results", use_column_width=True)
        
    except FileNotFoundError:
        st.error("""
        ⚠️ **PCA results not found!**
        
        Please run: `python src/dimensionality_reduction/pca_analysis.py`
        """)
    except Exception as e:
        st.error(f"Error loading PCA results: {e}")

with tab2:
    st.subheader("t-SNE Visualization")
    
    try:
        # Load t-SNE results
        results_path = os.path.join('models', 'tsne_results.csv')
        summary_path = os.path.join('models', 'tsne_summary.yaml')
        
        tsne_data = pd.read_csv(results_path, parse_dates=['Date'])
        
        with open(summary_path, 'r') as f:
            tsne_summary = yaml.load(f, Loader=yaml.Loader)
        
        # Display metrics
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("KL Divergence", f"{tsne_summary['kl_divergence']:.4f}")
        
        with col2:
            st.metric("Perplexity", tsne_summary['perplexity'])
        
        with col3:
            st.metric("Samples", f"{tsne_summary['n_samples']:,}")
        
        st.markdown("---")
        
        # Color by selection
        color_options = ['Primary Type', 'Season', 'TimeOfDay', 'Arrest', 'Domestic', 'District']
        selected_color = st.selectbox("Color Points By", color_options)
        
        # Create visualization
        st.markdown("### t-SNE 2D Projection")
        
        if selected_color == 'Primary Type':
            # Show only top 10 crime types for clarity
            top_types = tsne_data['Primary Type'].value_counts().head(10).index
            plot_data = tsne_data[tsne_data['Primary Type'].isin(top_types)]
            
            fig = px.scatter(plot_data, x='tsne1', y='tsne2',
                           color='Primary Type',
                           title=f"t-SNE colored by {selected_color} (Top 10)",
                            hover_data=['Date', 'District'],
                           opacity=0.6)
        elif selected_color == 'District':
            # Show only top 10 districts
            top_districts = tsne_data['District'].value_counts().head(10).index
            plot_data = tsne_data[tsne_data['District'].isin(top_districts)]
            plot_data['District'] = plot_data['District'].astype(str)
            
            fig = px.scatter(plot_data, x='tsne1', y='tsne2',
                           color='District',
                           title=f"t-SNE colored by {selected_color} (Top 10)",
                           hover_data=['Primary Type', 'Date'],
                           opacity=0.6)
        else:
            fig = px.scatter(tsne_data, x='tsne1', y='tsne2',
                           color=selected_color,
                           title=f"t-SNE colored by {selected_color}",
                           hover_data=['Primary Type', 'Date', 'District'],
                           opacity=0.6)
        
        fig.update_layout(height=600)
        st.plotly_chart(fig, use_container_width=True)
        
        # Display visualization
        st.markdown("### All t-SNE Visualizations")
        viz_path = os.path.join('models', 'tsne_analysis.png')
        if os.path.exists(viz_path):
            image = Image.open(viz_path)
            st.image(image, caption="t-SNE Analysis Results", use_column_width=True)
        
        # Insights
        st.markdown("### Key Insights")
        st.markdown("""
        - **Clusters**: Groups of similar crime patterns are visible in the visualization
        - **Separation**: Clear separation indicates distinct crime characteristics
        - **Overlap**: Overlapping points suggest similar crime profiles across different categories
        - **Outliers**: Isolated points represent unique crime incidents
        """)
        
    except FileNotFoundError:
        st.error("""
        ⚠️ **t-SNE results not found!**
        
        Please run: `python src/dimensionality_reduction/tsne_analysis.py`
        """)
    except Exception as e:
        st.error(f"Error loading t-SNE results: {e}")
