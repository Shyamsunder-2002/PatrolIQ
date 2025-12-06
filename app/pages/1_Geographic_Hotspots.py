"""
Geographic Hotspots Page
Interactive map and cluster analysis
"""

import streamlit as st
import pandas as pd
import numpy as np
import yaml
import os
import plotly.express as px
import plotly.graph_objects as go
import pickle

st.set_page_config(page_title="Geographic Hotspots", page_icon="🗺️", layout="wide")

st.title("🗺️ Geographic Crime Hotspots")
st.markdown("---")

# Load data with performance optimization
@st.cache_data
def load_data():
    """Load crime data and clustering results (optimized)"""
    data_path = os.path.join('data', 'processed', 'sampled_crimes.csv')
    predictions_path = os.path.join('models', 'geo_cluster_predictions.csv')
    metrics_path = os.path.join('models', 'geo_cluster_metrics.yaml')
    analyses_path = os.path.join('models', 'geo_cluster_analyses.yaml')
    
    # Load only necessary columns for better performance
    columns_to_load = ['Date', 'Primary Type', 'District', 'Arrest', 'Domestic', 
                       'Latitude', 'Longitude', 'CrimeSeverity']
    
    data = pd.read_csv(data_path, parse_dates=['Date'], usecols=columns_to_load)
    predictions = pd.read_csv(predictions_path)
    
    with open(metrics_path, 'r') as f:
        metrics = yaml.load(f, Loader=yaml.Loader)
    
    with open(analyses_path, 'r') as f:
        analyses = yaml.load(f, Loader=yaml.Loader)
    
    # Combine data
    data = pd.concat([data, predictions], axis=1)
    
    return data, predictions, metrics, analyses

try:
    data, predictions, metrics, analyses = load_data()
    
    # Sidebar filters
    st.sidebar.header("Filters")
    
    # Model selection
    model_options = [col for col in predictions.columns]
    selected_model = st.sidebar.selectbox("Select Clustering Algorithm", model_options)
    
    # Crime type filter
    crime_types = ['All'] + sorted(data['Primary Type'].unique().tolist())
    selected_crime_type = st.sidebar.selectbox("Crime Type", crime_types)
    
    # Date range filter with smart default (last 3 months) - SEPARATE FIELDS
    min_date = data['Date'].min().date()
    max_date = data['Date'].max().date()
    
    # Default to last 3 months for better performance
    from datetime import timedelta
    default_start = max_date - timedelta(days=90)  # 3 months
    
    st.sidebar.markdown("### Date Range")
    start_date = st.sidebar.date_input(
        "Start Date",
        value=default_start,
        min_value=min_date,
        max_value=max_date,
        help="Default: 3 months ago for optimal performance"
    )
    
    end_date = st.sidebar.date_input(
        "End Date",
        value=max_date,
        min_value=min_date,
        max_value=max_date,
        help="Default: Most recent date"
    )
    
    # Combine into tuple for compatibility with existing code
    selected_dates = (start_date, end_date)
    
    # Apply filters
    filtered_data = data.copy()
    if selected_crime_type != 'All':
        filtered_data = filtered_data[filtered_data['Primary Type'] == selected_crime_type]
    
    if len(selected_dates) == 2:
        filtered_data = filtered_data[
            (filtered_data['Date'].dt.date >= selected_dates[0]) &
            (filtered_data['Date'].dt.date <= selected_dates[1])
        ]
    
    # Display metrics
    st.markdown(f"### {selected_model.upper()} Clustering Results")
    
    col1, col2, col3, col4 = st.columns(4)
    
    model_metrics = metrics[selected_model]
    
    with col1:
        st.metric("Silhouette Score", f"{model_metrics.get('silhouette_score', 0):.3f}")
    
    with col2:
        davies_bouldin = model_metrics.get('davies_bouldin_index', None)
        if davies_bouldin:
            st.metric("Davies-Bouldin Index", f"{davies_bouldin:.3f}")
        else:
            st.metric("Clusters", model_metrics.get('n_clusters', 'N/A'))
    
    with col3:
        calinski = model_metrics.get('calinski_harabasz_score', None)
        if calinski:
            st.metric("Calinski-Harabasz", f"{calinski:.1f}")
        else:
            noise_ratio = model_metrics.get('noise_ratio', None)
            if noise_ratio is not None:
                st.metric("Noise Ratio", f"{noise_ratio*100:.1f}%")
    
    with col4:
        st.metric("Total Records", f"{len(filtered_data):,}")
    
    st.markdown("---")
    
    # Create tabs
    tab1, tab2, tab3 = st.tabs(["🗺️ Crime Heatmap", "📊 Cluster Analysis", "📈 Statistics"])
    
    with tab1:
        st.subheader("Interactive Crime Heatmap")
        
        # DYNAMIC sampling based on date range
        # Calculate days in selected range
        if len(selected_dates) == 2:
            days_selected = (selected_dates[1] - selected_dates[0]).days
        else:
            days_selected = 90  # default
        
        # Adjust max points based on date range:
        # 3 months (90 days) = 10K points
        # 6 months (180 days) = 20K points
        # 1 year+ (365+ days) = 30K points
        if days_selected <= 90:
            max_map_points = 10000
        elif days_selected <= 180:
            max_map_points = 20000
        elif days_selected <= 365:
            max_map_points = 30000
        else:
            max_map_points = 50000
        
        map_data = filtered_data
        
        if len(filtered_data) > max_map_points:
            st.warning(f"⚡ Displaying {max_map_points:,} sampled points out of {len(filtered_data):,} for performance (Date range: {days_selected} days).")
            map_data = filtered_data.sample(n=max_map_points, random_state=42)
        else:
            st.success(f"✅ Displaying all {len(filtered_data):,} points (Date range: {days_selected} days)")
        
        # Create scatter mapbox with optimizations
        fig = px.scatter_mapbox(
            map_data,
            lat='Latitude',
            lon='Longitude',
            color=selected_model,
            hover_data=['Primary Type', 'Arrest'],  # Reduced hover data for performance
            color_continuous_scale="Viridis",
            zoom=10,
            height=600,
            title=f"Crime Distribution ({len(map_data):,} points)"
        )
        
        fig.update_layout(
            mapbox_style="carto-positron",
            margin={"r":0,"t":40,"l":0,"b":0}
        )
        
        st.plotly_chart(fig, use_container_width=True, key="crime_map")
    
    with tab2:
        st.subheader("Cluster Characteristics")
        
        if selected_model in analyses:
            cluster_stats = analyses[selected_model]
            
            # Display cluster table
            cluster_df = pd.DataFrame([{
                'Cluster': stat['cluster_id'],
                'Size': stat['size'],
                'Percentage': f"{stat['percentage']:.1f}%",
                'Center (Lat, Lon)': f"({stat['avg_latitude']:.4f}, {stat['avg_longitude']:.4f})",
                'Arrest Rate': f"{stat['arrest_rate']:.1f}%",
                'Avg Severity': f"{stat['avg_severity']:.2f}"
            } for stat in cluster_stats])
            
            st.dataframe(cluster_df, use_container_width=True)
            
            # Top crimes per cluster
            st.markdown("#### Top Crime Types by Cluster")
            
            selected_cluster = st.selectbox("Select Cluster", 
                                          sorted([stat['cluster_id'] for stat in cluster_stats]))
            
            cluster_info = next(stat for stat in cluster_stats if stat['cluster_id'] == selected_cluster)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("Cluster Size", f"{cluster_info['size']:,} crimes")
                st.metric("Percentage of Total", f"{cluster_info['percentage']:.1f}%")
                st.metric("Arrest Rate", f"{cluster_info['arrest_rate']:.1f}%")
            
            with col2:
                st.metric("Average Severity", f"{cluster_info['avg_severity']:.2f}")
                st.metric("Domestic Incident Rate", f"{cluster_info['domestic_rate']:.1f}%")
            
            # Crime types bar chart
            top_crimes = cluster_info['top_crime_types']
            crime_df = pd.DataFrame(list(top_crimes.items()), columns=['Crime Type', 'Count'])
            
            fig = px.bar(crime_df, x='Crime Type', y='Count', 
                        title=f"Top Crime Types in Cluster {selected_cluster}",
                        color='Count', color_continuous_scale='Reds')
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.subheader("Overall Statistics")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Crime type distribution
            crime_dist = filtered_data['Primary Type'].value_counts().head(10)
            fig = px.bar(crime_dist, 
                        title="Top 10 Crime Types",
                        labels={'value': 'Count', 'index': 'Crime Type'},
                        color=crime_dist.values,
                        color_continuous_scale='Blues')
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # District distribution
            district_dist = filtered_data['District'].value_counts().head(10)
            fig = px.bar(district_dist,
                        title="Top 10 Districts by Crime Count",
                        labels={'value': 'Count', 'index': 'District'},
                        color=district_dist.values,
                        color_continuous_scale='Greens')
            st.plotly_chart(fig, use_container_width=True)
        
        # Arrest rate by cluster
        arrest_by_cluster = filtered_data.groupby(selected_model)['Arrest'].mean() * 100
        fig = px.line(arrest_by_cluster,
                     title=f"Arrest Rate by {selected_model} Cluster",
                     labels={'value': 'Arrest Rate (%)', 'index': 'Cluster'},
                     markers=True)
        st.plotly_chart(fig, use_container_width=True)

except FileNotFoundError as e:
    st.error(f"""
    ⚠️ **Data not found!**
    
    Please run the following pipelines first:
    1. Data preprocessing: `python src/data_preprocessing.py`
    2. Feature engineering: `python src/feature_engineering.py`
    3. Geographic clustering: `python src/clustering/geographic_clustering.py`
    """)
except Exception as e:
    st.error(f"Error loading data: {e}")
