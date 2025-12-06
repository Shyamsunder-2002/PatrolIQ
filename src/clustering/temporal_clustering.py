"""
Temporal Clustering Module for PatrolIQ
Implements K-Means clustering for temporal crime pattern analysis
"""

import pandas as pd
import numpy as np
import yaml
import os
import logging
import pickle
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import matplotlib.pyplot as plt
import seaborn as sns

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class TemporalClusterer:
    """Performs temporal clustering analysis"""
    
    def __init__(self, config_path='config/config.yaml'):
        """Initialize clusterer with configuration"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.features = None
        self.original_data = None
        self.model = None
        self.predictions = None
        self.metrics = {}
        self.cluster_analysis = None
        
    def load_features(self):
        """Load temporal features"""
        features_path = os.path.join(self.config['data']['processed_path'], 'temporal_features.csv')
        data_path = os.path.join(self.config['data']['processed_path'], 'sampled_crimes.csv')
        
        logger.info(f"Loading temporal features from {features_path}")
        self.features = pd.read_csv(features_path)
        self.original_data = pd.read_csv(data_path, parse_dates=['Date'])
        
        logger.info(f"Loaded {self.features.shape[0]:,} samples with {self.features.shape[1]} features")
        
        return self
    
    def fit_kmeans(self):
        """Fit K-Means clustering with optimal K selection"""
        logger.info("Fitting K-Means temporal clustering...")
        
        kmeans_config = self.config['clustering']['temporal']['kmeans']
        n_clusters_range = range(kmeans_config['n_clusters_range'][0], 
                                 kmeans_config['n_clusters_range'][1] + 1)
                                 
        # Use sampling for faster K selection (50K samples max)
        max_samples = min(50000, len(self.features))
        if len(self.features) > max_samples:
            logger.info(f"Using {max_samples:,} samples for Temporal K-Means optimization")
            sample_indices = np.random.choice(len(self.features), max_samples, replace=False)
            features_sample = self.features.iloc[sample_indices]
        else:
            features_sample = self.features
        
        # Find optimal K using silhouette score
        silhouette_scores = []
        
        for k in n_clusters_range:
            kmeans = KMeans(n_clusters=k, random_state=kmeans_config['random_state'], n_init=10)
            labels = kmeans.fit_predict(features_sample)
            
            score = silhouette_score(features_sample, labels)
            silhouette_scores.append(score)
            
            logger.info(f"K={k}: Silhouette Score={score:.3f}")
        
        # Select optimal K
        if silhouette_scores:
            optimal_idx = np.argmax(silhouette_scores)
            optimal_k = n_clusters_range[optimal_idx]
        else:
            optimal_k = n_clusters_range[0]
        
        logger.info(f"Optimal K selected: {optimal_k}")
        
        # Fit final model on full dataset (or sample if huge, but we do full here)
        logger.info("Fitting final Temporal K-Means model on full dataset...")
        final_kmeans = KMeans(n_clusters=optimal_k, random_state=kmeans_config['random_state'], n_init=10)
        self.predictions = final_kmeans.fit_predict(self.features)
        self.model = final_kmeans
        
        # Calculate metrics (on sample for speed)
        metrics_sample_size = min(50000, len(self.features))
        if len(self.features) > metrics_sample_size:
             metrics_indices = np.random.choice(len(self.features), metrics_sample_size, replace=False)
             features_metrics = self.features.iloc[metrics_indices]
             labels_metrics = self.predictions[metrics_indices]
        else:
             features_metrics = self.features
             labels_metrics = self.predictions

        self.metrics = {
            'silhouette_score': silhouette_score(features_metrics, labels_metrics),
            'davies_bouldin_index': davies_bouldin_score(features_metrics, labels_metrics),
            'calinski_harabasz_score': calinski_harabasz_score(features_metrics, labels_metrics),
            'n_clusters': optimal_k,
            'inertia': self.model.inertia_
        }
        
        logger.info(f"Temporal clustering metrics: {self.metrics}")
        
        return self
    
    def analyze_temporal_patterns(self):
        """Analyze temporal patterns in each cluster"""
        logger.info("Analyzing temporal patterns...")
        
        df = self.original_data.copy()
        df['Cluster'] = self.predictions
        
        cluster_patterns = []
        
        for cluster_id in sorted(df['Cluster'].unique()):
            cluster_data = df[df['Cluster'] == cluster_id]
            
            # Hourly distribution
            hourly_dist = cluster_data['Hour'].value_counts().sort_index()
            peak_hours = hourly_dist.nlargest(3).index.tolist()
            
            # Day of week distribution
            dow_dist = cluster_data['DayName'].value_counts()
            peak_days = dow_dist.nlargest(3).index.tolist()
            
            # Monthly distribution
            monthly_dist = cluster_data['Month'].value_counts().sort_index()
            peak_months = monthly_dist.nlargest(3).index.tolist()
            
            # Seasonal distribution
            season_dist = cluster_data['Season'].value_counts()
            dominant_season = season_dist.idxmax()
            
            pattern = {
                'cluster_id': int(cluster_id),
                'size': len(cluster_data),
                'percentage': len(cluster_data) / len(df) * 100,
                'peak_hours': [int(h) for h in peak_hours],
                'peak_days': peak_days,
                'peak_months': [int(m) for m in peak_months],
                'dominant_season': dominant_season,
                'weekend_ratio': cluster_data['IsWeekend'].mean() * 100,
                'top_crime_types': cluster_data['Primary Type'].value_counts().head(3).to_dict(),
                'arrest_rate': cluster_data['Arrest'].mean() * 100,
                'avg_severity': cluster_data['CrimeSeverity'].mean(),
                'time_of_day_distribution': cluster_data['TimeOfDay'].value_counts().to_dict()
            }
            
            cluster_patterns.append(pattern)
        
        self.cluster_analysis = cluster_patterns
        
        # Print summary
        logger.info("\nTemporal Pattern Summary:")
        for pattern in cluster_patterns:
            logger.info(f"\nCluster {pattern['cluster_id']} ({pattern['size']:,} crimes, {pattern['percentage']:.1f}%):")
            logger.info(f"  Peak hours: {pattern['peak_hours']}")
            logger.info(f"  Peak days: {pattern['peak_days']}")
            logger.info(f"  Dominant season: {pattern['dominant_season']}")
            logger.info(f"  Weekend ratio: {pattern['weekend_ratio']:.1f}%")
        
        return self
    
    def create_visualizations(self):
        """Create temporal pattern visualizations"""
        logger.info("Creating temporal visualizations...")
        
        df = self.original_data.copy()
        df['Cluster'] = self.predictions
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Hourly distribution by cluster
        ax1 = axes[0, 0]
        for cluster_id in sorted(df['Cluster'].unique()):
            cluster_data = df[df['Cluster'] == cluster_id]
            hourly = cluster_data['Hour'].value_counts().sort_index()
            ax1.plot(hourly.index, hourly.values, marker='o', label=f'Cluster {cluster_id}')
        ax1.set_xlabel('Hour of Day')
        ax1.set_ylabel('Crime Count')
        ax1.set_title('Hourly Crime Distribution by Cluster')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Day of week distribution by cluster
        ax2 = axes[0, 1]
        dow_data = df.groupby(['Cluster', 'DayOfWeek']).size().unstack(fill_value=0)
        dow_data.T.plot(kind='bar', ax=ax2)
        ax2.set_xlabel('Day of Week (0=Mon, 6=Sun)')
        ax2.set_ylabel('Crime Count')
        ax2.set_title('Day of Week Distribution by Cluster')
        ax2.legend(title='Cluster')
        ax2.grid(True, alpha=0.3)
        
        # Monthly distribution by cluster
        ax3 = axes[1, 0]
        for cluster_id in sorted(df['Cluster'].unique()):
            cluster_data = df[df['Cluster'] == cluster_id]
            monthly = cluster_data['Month'].value_counts().sort_index()
            ax3.plot(monthly.index, monthly.values, marker='s', label=f'Cluster {cluster_id}')
        ax3.set_xlabel('Month')
        ax3.set_ylabel('Crime Count')
        ax3.set_title('Monthly Crime Distribution by Cluster')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Cluster size distribution
        ax4 = axes[1, 1]
        cluster_sizes = df['Cluster'].value_counts().sort_index()
        ax4.bar(cluster_sizes.index, cluster_sizes.values, color='steelblue')
        ax4.set_xlabel('Cluster ID')
        ax4.set_ylabel('Number of Crimes')
        ax4.set_title('Cluster Size Distribution')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        viz_path = os.path.join('models', 'temporal_patterns.png')
        os.makedirs(os.path.dirname(viz_path), exist_ok=True)
        plt.savefig(viz_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved temporal visualizations to {viz_path}")
        plt.close()
        
        return self
    
    def save_results(self):
        """Save clustering results and model"""
        output_dir = 'models'
        os.makedirs(output_dir, exist_ok=True)
        
        # Save model
        model_path = os.path.join(output_dir, 'temporal_cluster_kmeans.pkl')
        with open(model_path, 'wb') as f:
            pickle.dump(self.model, f)
        logger.info(f"Saved model to {model_path}")
        
        # Save predictions
        predictions_df = pd.DataFrame({'TemporalCluster': self.predictions})
        predictions_path = os.path.join(output_dir, 'temporal_cluster_predictions.csv')
        predictions_df.to_csv(predictions_path, index=False)
        logger.info(f"Saved predictions to {predictions_path}")
        
        # Save metrics
        metrics_path = os.path.join(output_dir, 'temporal_cluster_metrics.yaml')
        with open(metrics_path, 'w') as f:
            yaml.dump(self.metrics, f)
        logger.info(f"Saved metrics to {metrics_path}")
        
        # Save cluster analysis
        analysis_path = os.path.join(output_dir, 'temporal_cluster_analysis.yaml')
        with open(analysis_path, 'w') as f:
            yaml.dump(self.cluster_analysis, f)
        logger.info(f"Saved cluster analysis to {analysis_path}")
        
        return self


def main():
    """Main temporal clustering pipeline"""
    try:
        clusterer = TemporalClusterer()
        
        (clusterer
         .load_features()
         .fit_kmeans()
         .analyze_temporal_patterns()
         .create_visualizations()
         .save_results())
        
        logger.info("\n✓ Temporal clustering complete!")
        logger.info(f"Identified {clusterer.metrics['n_clusters']} temporal patterns")
        logger.info(f"Silhouette score: {clusterer.metrics['silhouette_score']:.3f}")
        
    except Exception as e:
        logger.error(f"Temporal clustering failed: {e}")
        raise


if __name__ == "__main__":
    main()
