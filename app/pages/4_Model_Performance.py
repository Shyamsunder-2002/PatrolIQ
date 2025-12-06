"""
Model Performance Page
Clustering metrics and comparison
"""

import streamlit as st
import pandas as pd
import yaml
import os
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

st.set_page_config(page_title="Model Performance", page_icon="📊", layout="wide")

st.title("📊 Model Performance")
st.markdown("---")

# Load metrics
try:
    geo_metrics_path = os.path.join('models', 'geo_cluster_metrics.yaml')
    temp_metrics_path = os.path.join('models', 'temporal_cluster_metrics.yaml')
    pca_results_path = os.path.join('models', 'pca_results.yaml')
    tsne_summary_path = os.path.join('models', 'tsne_summary.yaml')
    
    # Use UnsafeLoader/Loader to handle numpy objects
    with open(geo_metrics_path, 'r') as f:
        geo_metrics = yaml.load(f, Loader=yaml.Loader)
    
    with open(temp_metrics_path, 'r') as f:
        temp_metrics = yaml.load(f, Loader=yaml.Loader)
    
    with open(pca_results_path, 'r') as f:
        pca_results = yaml.load(f, Loader=yaml.Loader)
    
    with open(tsne_summary_path, 'r') as f:
        tsne_summary = yaml.load(f, Loader=yaml.Loader)
    
    # Helper function to convert numpy scalars to Python types
    def convert_numpy_types(obj):
        """Convert numpy types to Python native types"""
        if isinstance(obj, dict):
            return {k: convert_numpy_types(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy_types(item) for item in obj]
        elif isinstance(obj, np.generic):
            return obj.item()  # Convert numpy scalar to Python type
        else:
            return obj
    
    # Convert all metrics
    geo_metrics = convert_numpy_types(geo_metrics)
    temp_metrics = convert_numpy_types(temp_metrics)
    pca_results = convert_numpy_types(pca_results)
    tsne_summary = convert_numpy_types(tsne_summary)
    
    # Create tabs
    tab1, tab2, tab3 = st.tabs(["🗺️ Geographic Clustering", "⏰ Temporal Clustering", "📉 Dimensionality Reduction"])
    
    with tab1:
        st.subheader("Geographic Clustering Performance")
        
        # Prepare comparison data
        models = []
        for model_name, metrics in geo_metrics.items():
            model_data = {'Model': model_name.upper()}
            # Explicitly convert each metric to float/int
            for key, value in metrics.items():
                if isinstance(value, (np.integer, np.floating)):
                    model_data[key] = float(value)
                elif hasattr(value, 'item'):  # numpy scalar
                    model_data[key] = value.item()
                else:
                    model_data[key] = value
            models.append(model_data)
        
        df = pd.DataFrame(models)
        
        # Ensure all numeric columns are converted properly
        for col in df.columns:
            if col != 'Model':
                df[col] = pd.to_numeric(df[col], errors='ignore')
        
        # Replace NaN/None with dash for display
        df = df.fillna('-')
        
        # Reorder columns for better readability
        desired_order = ['Model', 'n_clusters', 'silhouette_score', 'davies_bouldin_index', 
                        'calinski_harabasz_score', 'inertia', 'n_noise', 'noise_ratio', 'sample_size']
        existing_cols = [col for col in desired_order if col in df.columns]
        df = df[existing_cols]
        
        # Display metrics table
        st.markdown("### Metrics Comparison")
        st.markdown("*Note: '-' indicates metric not applicable for that algorithm*")
        
        # Add custom CSS for centered table
        st.markdown("""
        <style>
        [data-testid="stDataFrame"] table {
            text-align: center;
        }
        [data-testid="stDataFrame"] th {
            text-align: center !important;
        }
        [data-testid="stDataFrame"] td {
            text-align: center !important;
        }
        </style>
        """, unsafe_allow_html=True)
        
        # Create formatted display
        display_df = df.copy()
        
        # Format numeric columns
        for col in display_df.columns:
            if col not in ['Model']:
                if col == 'silhouette_score':
                    display_df[col] = display_df[col].apply(lambda x: f'{float(x):.4f}' if x != '-' and x is not None else '-')
                elif col == 'davies_bouldin_index':
                    display_df[col] = display_df[col].apply(lambda x: f'{float(x):.4f}' if x != '-' and x is not None else '-')
                elif col == 'noise_ratio':
                    display_df[col] = display_df[col].apply(lambda x: f'{float(x):.6f}' if x != '-' and x is not None else '-')
                elif col in ['calinski_harabasz_score', 'inertia']:
                    display_df[col] = display_df[col].apply(lambda x: f'{float(x):.2f}' if x != '-' and x is not None else '-')
                elif col in ['n_clusters', 'n_noise', 'sample_size']:
                    display_df[col] = display_df[col].apply(lambda x: f'{int(float(x)):,}' if x != '-' and x is not None else '-')
        
        st.dataframe(display_df, use_container_width=True, hide_index=True)
        
        # Visualize silhouette scores
        st.markdown("### Silhouette Score Comparison")
        st.markdown("*Higher is better (range: -1 to 1)*")
        
        silhouette_df = df[df['silhouette_score'].notna()]
        
        fig = px.bar(silhouette_df, x='Model', y='silhouette_score',
                    title="Silhouette Score by Clustering Algorithm",
                    color='silhouette_score',
                    color_continuous_scale='Greens',
                    range_y=[0, 1])
        # Removed red threshold line - not appropriate for real-world crime data
        # fig.add_hline(y=0.5, line_dash="dash", line_color="red",
        #              annotation_text="Good threshold (>0.5)")
        st.plotly_chart(fig, use_container_width=True)
        
        # Best model
        best_model = silhouette_df.loc[silhouette_df['silhouette_score'].idxmax()]
        
        st.success(f"""
        **Best Performing Model**: {best_model['Model']}
        - Silhouette Score: {best_model['silhouette_score']:.3f}
        - Number of Clusters: {best_model.get('n_clusters', 'N/A')}
        """)
    
    with tab2:
        st.subheader("Temporal Clustering Performance")
        
        # Display metrics
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Silhouette Score", f"{temp_metrics['silhouette_score']:.3f}")
            st.metric("Davies-Bouldin Index", f"{temp_metrics['davies_bouldin_index']:.3f}")
        
        with col2:
            st.metric("Calinski-Harabasz Score", f"{temp_metrics['calinski_harabasz_score']:.1f}")
            st.metric("Number of Patterns", temp_metrics['n_clusters'])
        
        # Metrics explanation
        st.markdown("###  Metrics Interpretation")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st. markdown("""
            **✅ Good Performance Indicators:**
            - Silhouette Score > 0.5
            - Lower Davies-Bouldin Index
            - Higher Calinski-Harabasz Score
            """)
        
        with col2:
            quality = "🟢 Excellent" if temp_metrics['silhouette_score'] > 0.7 else \
                     "🟡 Good" if temp_metrics['silhouette_score'] > 0.5 else \
                     "🟠 Fair" if temp_metrics['silhouette_score'] > 0.3 else "🔴 Poor"
            
            st.markdown(f"""
            **Overall Performance**: {quality}
            
            The temporal clustering has identified {temp_metrics['n_clusters']} distinct 
            time-based crime patterns with a silhouette score of {temp_metrics['silhouette_score']:.3f}.
            """)
    
    with tab3:
        st.subheader("Dimensionality Reduction Performance")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### PCA Results")
            st.metric("Total Variance Explained", 
                     f"{pca_results['total_variance_explained']*100:.2f}%")
            st.metric("Number of Components", pca_results['n_components'])
            
            # Component breakdown
            st.markdown("##### Variance by Component:")
            for i, var in enumerate(pca_results['explained_variance_ratio']):
                st.write(f"**PC{i+1}**: {var*100:.2f}%")
            
            if pca_results['total_variance_explained'] >= 0.7:
                st.success("✅ PCA successfully retained 70%+ variance!")
            else:
                st.warning(f"⚠️ PCA retained {pca_results['total_variance_explained']*100:.1f}% variance (target: 70%)")
        
        with col2:
            st.markdown("#### t-SNE Results")
            st.metric("KL Divergence", f"{tsne_summary['kl_divergence']:.4f}")
            st.metric("Perplexity", tsne_summary['perplexity'])
            st.metric("Iterations", f"{tsne_summary['n_iterations']:,}")
            
            st.markdown("""
            ##### t-SNE Quality:
            - Lower KL divergence indicates better fit
            - Typical good values: < 3.0
            """)
            
            if tsne_summary['kl_divergence'] < 3.0:
                st.success("✅ t-SNE converged well!")
            else:
                st.info("ℹ️ t-SNE may benefit from more iterations")
    
    # Overall summary
    st.markdown("---")
    st.markdown("## 📋 Overall Summary")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### ✅ Key Achievements
        - ✓ Implemented 3 clustering algorithms for geographic analysis
        - ✓ Identified distinct temporal crime patterns
        - ✓ Successfully reduced dimensionality while retaining information
        - ✓ All models tracked with MLflow for reproducibility
        """)
    
    with col2:
        st.markdown("""
        ### 📊 Best Performing Models
        - **Geographic**: K-Means or Hierarchical (check metrics above)
        - **Temporal**: K-Means with {0} patterns
        - **Visualization**: PCA explains {1:.1f}% variance
        """.format(temp_metrics['n_clusters'], 
                  pca_results['total_variance_explained']*100))

except FileNotFoundError:
    st.error("""
    ⚠️ **Metrics not found!**
    
    Please run the complete analysis pipeline:
    1. `python src/clustering/geographic_clustering.py`
    2. `python src/clustering/temporal_clustering.py`
    3. `python src/dimensionality_reduction/pca_analysis.py`
    4. `python src/dimensionality_reduction/tsne_analysis.py`
    """)
except Exception as e:
    st.error(f"Error loading metrics: {e}")
