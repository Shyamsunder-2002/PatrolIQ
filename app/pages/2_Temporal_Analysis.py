"""
Temporal Analysis Page
Time-based crime pattern analysis
"""

import streamlit as st
import pandas as pd
import yaml
import os
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="Temporal Analysis", page_icon="⏰", layout="wide")

st.title("⏰ Temporal Crime Patterns")
st.markdown("---")

#Load data
@st.cache_data
def load_data():
    """Load crime data and temporal clustering results"""
    data_path = os.path.join('data', 'processed', 'sampled_crimes.csv')
    predictions_path = os.path.join('models', 'temporal_cluster_predictions.csv')
    metrics_path = os.path.join('models', 'temporal_cluster_metrics.yaml')
    analysis_path = os.path.join('models', 'temporal_cluster_analysis.yaml')
    
    data = pd.read_csv(data_path, parse_dates=['Date'])
    predictions = pd.read_csv(predictions_path)
    
    with open(metrics_path, 'r') as f:
        metrics = yaml.load(f, Loader=yaml.Loader)
    
    with open(analysis_path, 'r') as f:
        analysis = yaml.load(f, Loader=yaml.Loader)
    
    # Combine data
    data = pd.concat([data, predictions], axis=1)
    
    return data, metrics, analysis

try:
    data, metrics, analysis = load_data()
    
    # Display metrics
    st.markdown("### Temporal Clustering Results")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Silhouette Score", f"{metrics['silhouette_score']:.3f}")
    
    with col2:
        st.metric("Number of Patterns", metrics['n_clusters'])
    
    with col3:
        st.metric("Davies-Bouldin Index", f"{metrics['davies_bouldin_index']:.3f}")
    
    with col4:
        st.metric("Total Records", f"{len(data):,}")
    
    st.markdown("---")
    
    # Create tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📅 Hourly Patterns", "📆 Weekly Patterns", "📊 Pattern Analysis", "🌡️ Seasonal Trends"])
    
    with tab1:
        st.subheader("Hourly Crime Distribution")
        
        # Overall hourly distribution
        hourly_data = data.groupby('Hour').size().reset_index(name='Count')
        
        fig = px.line(hourly_data, x='Hour', y='Count',
                     title="Total Crimes by Hour of Day",
                     markers=True)
        fig.update_layout(xaxis_title="Hour (0-23)", yaxis_title="Number of Crimes")
        fig.add_vline(x=hourly_data.loc[hourly_data['Count'].idxmax(), 'Hour'], 
                     line_dash="dash", line_color="red",
                     annotation_text="Peak Hour")
        st.plotly_chart(fig, use_container_width=True)
        
        # Hourly by cluster
        st.markdown("#### Hourly Distribution by Temporal Cluster")
        
        cluster_hourly = data.groupby(['TemporalCluster', 'Hour']).size().reset_index(name='Count')
        
        fig = px.line(cluster_hourly, x='Hour', y='Count', color='TemporalCluster',
                     title="Hourly Crimes by Temporal Pattern",
                     markers=True)
        fig.update_layout(xaxis_title="Hour (0-23)", yaxis_title="Number of Crimes")
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.subheader("Day of Week Patterns")
        
        # Day of week distribution
        dow_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        data['DayName_Ordered'] = pd.Categorical(data['DayName'], categories=dow_names, ordered=True)
        
        dow_data = data.groupby('DayName_Ordered').size().reset_index(name='Count')
        
        fig = px.bar(dow_data, x='DayName_Ordered', y='Count',
                    title="Crimes by Day of Week",
                    color='Count', color_continuous_scale='Blues')
        fig.update_layout(xaxis_title="Day of Week", yaxis_title="Number of Crimes", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        
        # Weekend vs Weekday
        col1, col2 = st.columns(2)
        
        with col1:
            weekend_data = data.groupby('IsWeekend').size()
            fig = px.pie(values=weekend_data.values,
                        names=['Weekday', 'Weekend'],
                        title="Weekday vs Weekend Distribution",
                        color_discrete_sequence=['#636EFA', '#EF553B'])
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            timeofday_data = data['TimeOfDay'].value_counts()
            fig = px.pie(values=timeofday_data.values,
                        names=timeofday_data.index,
                        title="Time of Day Distribution",
                        color_discrete_sequence=px.colors.sequential.RdBu)
            st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.subheader("Temporal Pattern Analysis")
        
        # Pattern selection
        pattern_ids = sorted([p['cluster_id'] for p in analysis])
        selected_pattern = st.selectbox("Select Temporal Pattern", pattern_ids)
        
        pattern_info = next(p for p in analysis if p['cluster_id'] == selected_pattern)
        
        # Display pattern characteristics
        st.markdown(f"### Pattern {selected_pattern} Characteristics")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Size", f"{pattern_info['size']:,} crimes")
            st.metric("Percentage", f"{pattern_info['percentage']:.1f}%")
        
        with col2:
            st.metric("Arrest Rate", f"{pattern_info['arrest_rate']:.1f}%")
            st.metric("Avg Severity", f"{pattern_info['avg_severity']:.2f}")
        
        with col3:
            st.metric("Weekend Ratio", f"{pattern_info['weekend_ratio']:.1f}%")
            st.metric("Dominant Season", pattern_info['dominant_season'])
        
        # Peak times
        st.markdown("#### Peak Activity Times")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Peak Hours:**")
            for hour in pattern_info['peak_hours']:
                st.write(f"- {hour}:00")
        
        with col2:
            st.markdown("**Peak Days:**")
            for day in pattern_info['peak_days']:
                st.write(f"- {day}")
        
        # Top crime types
        st.markdown("#### Top Crime Types in This Pattern")
        
        top_crimes = pattern_info['top_crime_types']
        crime_df = pd.DataFrame(list(top_crimes.items()), columns=['Crime Type', 'Count'])
        
        fig = px.bar(crime_df, x='Crime Type', y='Count',
                    title=f"Top Crime Types in Pattern {selected_pattern}",
                    color='Count', color_continuous_scale='Reds')
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        
        # Time of day distribution for this pattern
        tod_dist = pattern_info['time_of_day_distribution']
        tod_df = pd.DataFrame(list(tod_dist.items()), columns=['Time of Day', 'Count'])
        
        fig = px.pie(tod_df, values='Count', names='Time of Day',
                    title=f"Time of Day Distribution - Pattern {selected_pattern}",
                    color_discrete_sequence=px.colors.sequential.Sunset)
        st.plotly_chart(fig, use_container_width=True)
    
    with tab4:
        st.subheader("Seasonal Trends")
        
        # Monthly distribution
        monthly_data = data.groupby('Month').size().reset_index(name='Count')
        month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                      'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        monthly_data['Month_Name'] = monthly_data['Month'].apply(lambda x: month_names[x-1])
        
        fig = px.line(monthly_data, x='Month_Name', y='Count',
                     title="Crimes by Month",
                     markers=True)
        fig.update_layout(xaxis_title="Month", yaxis_title="Number of Crimes")
        st.plotly_chart(fig, use_container_width=True)
        
        # Seasonal distribution
        col1, col2 = st.columns(2)
        
        with col1:
            seasonal_data = data['Season'].value_counts()
            fig = px.bar(seasonal_data,
                        title="Crimes by Season",
                        labels={'value': 'Count', 'index': 'Season'},
                        color=seasonal_data.values,
                        color_continuous_scale='Viridis')
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Heatmap: Month vs Hour
            heatmap_data = data.groupby(['Month', 'Hour']).size().reset_index(name='Count')
            heatmap_pivot = heatmap_data.pivot(index='Hour', columns='Month', values='Count')
            
            fig = px.imshow(heatmap_pivot,
                           labels=dict(x="Month", y="Hour", color="Crime Count"),
                           title="Crime Intensity: Month vs Hour Heatmap",
                           color_continuous_scale='YlOrRd',
                           aspect="auto")
            st.plotly_chart(fig, use_container_width=True)

except FileNotFoundError:
    st.error("""
    ⚠️ **Data not found!**
    
    Please run the following pipelines first:
    1. Data preprocessing: `python src/data_preprocessing.py`
    2. Feature engineering: `python src/feature_engineering.py`
    3. Temporal clustering: `python src/clustering/temporal_clustering.py`
    """)
except Exception as e:
    st.error(f"Error loading data: {e}")
