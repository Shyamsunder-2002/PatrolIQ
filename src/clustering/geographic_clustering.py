"""
Geographic Clustering Module for PatrolIQ
Implements K-Means, DBSCAN, and Hierarchical clustering for crime hotspot analysis
"""

import pandas as pd
import numpy as np
import yaml
import os
import logging
import pickle
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from scipy.cluster.hierarchy import dendrogram, linkage
import matplotlib.pyplot as plt
import seaborn as sns

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class GeographicClusterer:
    """Performs geographic clustering analysis"""
    
    def __init__(self, config_path='config/config.yaml'):
        """Initialize clusterer with configuration"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.features = None
        self.original_data = None
        self.models = {}
        self.predictions = {}
        self.metrics = {}
        
    def load_features(self):
        """Load geographic features"""
        features_path = os.path.join(self.config['data']['processed_path'], 'geo_features.csv')
        data_path = os.path.join(self.config['data']['processed_path'], 'sampled_crimes.csv')
        
        logger.info(f"Loading geographic features from {features_path}")
        self.features = pd.read_csv(features_path)
        self.original_data = pd.read_csv(data_path, parse_dates=['Date'])
        
        logger.info(f"Loaded {self.features.shape[0]:,} samples with {self.features.shape[1]} features")
        
        return self
    
    def fit_kmeans(self):
        """Fit K-Means clustering with optimal K selection (using only Lat/Long)"""
        logger.info("Fitting K-Means clustering (using only Latitude and Longitude)...")
        
        # Use ONLY Lat/Long for geographic clustering
        lat_lon_features = self.features[['Latitude', 'Longitude']].values
        
        kmeans_config = self.config['clustering']['geographic']['kmeans']
        n_clusters_range = range(kmeans_config['n_clusters_range'][0], 
                                 kmeans_config['n_clusters_range'][1] + 1)
        
        # Use sampling for faster K selection (50K samples max)
        max_samples = min(50000, len(lat_lon_features))
        if len(lat_lon_features) > max_samples:
            logger.info(f"Using {max_samples:,} samples for K-Means optimization")
            sample_indices = np.random.choice(len(lat_lon_features), max_samples, replace=False)
            features_sample = lat_lon_features[sample_indices]
        else:
            features_sample = lat_lon_features
            
        # Find optimal K using elbow method and silhouette score
        inertias = []
        silhouette_scores = []
        
        for k in n_clusters_range:
            kmeans = KMeans(n_clusters=k, random_state=kmeans_config['random_state'], n_init=10)
            labels = kmeans.fit_predict(features_sample)
            
            inertias.append(kmeans.inertia_)
            if k > 1:
                score = silhouette_score(features_sample, labels)
                silhouette_scores.append(score)
                logger.info(f"K={k}: Inertia={kmeans.inertia_:.2f}, Silhouette={score:.3f}")
        
        # Select optimal K (highest silhouette score)
        if silhouette_scores:
            optimal_k = n_clusters_range[np.argmax(silhouette_scores) + 1]  # +1 because we skip k=1
        else:
            optimal_k = n_clusters_range[0]
            
        logger.info(f"Optimal K selected: {optimal_k}")
        
        # Fit final model on full dataset
        logger.info("Fitting final K-Means model on full dataset...")
        final_kmeans = KMeans(n_clusters=optimal_k, random_state=kmeans_config['random_state'], n_init=10)
        labels = final_kmeans.fit_predict(lat_lon_features)
        
        self.models['kmeans'] = final_kmeans
        self.predictions['kmeans'] = labels
        
        # Calculate metrics (using sample for silhouette to save time if dataset is huge)
        metrics_sample_size = min(50000, len(lat_lon_features))
        if len(lat_lon_features) > metrics_sample_size:
             metrics_indices = np.random.choice(len(lat_lon_features), metrics_sample_size, replace=False)
             features_metrics = lat_lon_features[metrics_indices]
             labels_metrics = labels[metrics_indices]
        else:
             features_metrics = lat_lon_features
             labels_metrics = labels

        self.metrics['kmeans'] = {
            'silhouette_score': silhouette_score(features_metrics, labels_metrics),
            'davies_bouldin_index': davies_bouldin_score(features_metrics, labels_metrics),
            'calinski_harabasz_score': calinski_harabasz_score(features_metrics, labels_metrics),
            'n_clusters': optimal_k,
            'inertia': final_kmeans.inertia_
        }
        
        logger.info(f"K-Means metrics: {self.metrics['kmeans']}")
        
        return self

    def fit_dbscan(self):
        """Fit DBSCAN clustering (using only Lat/Long)"""
        logger.info("Fitting DBSCAN clustering (using only Latitude and Longitude)...")
        
        # Use ONLY Lat/Long for geographic clustering
        lat_lon_features = self.features[['Latitude', 'Longitude']].values
        
        dbscan_config = self.config['clustering']['geographic']['dbscan']
        
        logger.info(f"Using eps={dbscan_config['eps']}, min_samples={dbscan_config['min_samples']}")
        
        dbscan = DBSCAN(
            eps=dbscan_config['eps'], 
            min_samples=dbscan_config['min_samples'],
            n_jobs=-1
        )
        labels = dbscan.fit_predict(lat_lon_features)
        
        self.models['dbscan'] = dbscan
        self.predictions['dbscan'] = labels
        
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = list(labels).count(-1)
        
        logger.info(f"DBSCAN found {n_clusters} clusters and {n_noise} noise points")
        
        # Calculate metrics on sample to speed up
        metrics_sample_size = min(50000, len(lat_lon_features))
        if len(lat_lon_features) > metrics_sample_size:
             metrics_indices = np.random.choice(len(lat_lon_features), metrics_sample_size, replace=False)
             features_metrics = lat_lon_features[metrics_indices]
             labels_metrics = labels[metrics_indices]
        else:
             features_metrics = lat_lon_features
             labels_metrics = labels

        if n_clusters > 1:
            self.metrics['dbscan'] = {
                'silhouette_score': silhouette_score(features_metrics, labels_metrics),
                'n_clusters': n_clusters,
                'n_noise': n_noise,
                'noise_ratio': n_noise / len(lat_lon_features)
            }
        else:
            self.metrics['dbscan'] = {'n_clusters': n_clusters, 'n_noise': n_noise, 'noise_ratio': n_noise / len(lat_lon_features)}
            
        logger.info(f"DBSCAN metrics: {self.metrics['dbscan']}")
        
        return self

    def fit_hierarchical(self):
        """Fit Hierarchical clustering (Agglomerative) using only Lat/Long"""
        logger.info("Fitting Hierarchical clustering (using only Latitude and Longitude)...")
        
        # Use ONLY Lat/Long for geographic clustering
        lat_lon_features = self.features[['Latitude', 'Longitude']].values
        
        hierarchical_config = self.config['clustering']['geographic']['hierarchical']
        
        # Hierarchical Clustering is O(N^2) memory. 
        # We sample for memory efficiency. Using 25,000 points (5% of dataset).
        
        max_samples = 25000  # Increased from 10K to 25K for better quality
        if len(lat_lon_features) > max_samples:
            logger.info(f"Sampling {max_samples:,} points from {len(lat_lon_features):,} for Hierarchical Clustering.")
            sample_indices = np.random.choice(len(lat_lon_features), max_samples, replace=False)
            features_hierarchical = lat_lon_features[sample_indices]
        else:
            features_hierarchical = lat_lon_features
            sample_indices = np.arange(len(lat_lon_features))
        
        hierarchical = AgglomerativeClustering(
            n_clusters=hierarchical_config['n_clusters'],
            linkage=hierarchical_config['linkage']
        )
        
        logger.info(f"Fitting hierarchical clustering on {len(features_hierarchical):,} samples...")
        labels_sample = hierarchical.fit_predict(features_hierarchical)
        
        self.models['hierarchical'] = hierarchical
        
        # Store predictions for the full dataset (sampled points get labels, rest get -1)
        full_labels = np.full(len(lat_lon_features), -1)
        if len(lat_lon_features) > max_samples:
            full_labels[sample_indices] = labels_sample
        else:
            full_labels = labels_sample
            
        self.predictions['hierarchical'] = full_labels
        
        self.metrics['hierarchical'] = {
            'silhouette_score': silhouette_score(features_hierarchical, labels_sample),
            'n_clusters': hierarchical_config['n_clusters'],
            'sample_size': len(features_hierarchical)
        }
        
        logger.info(f"Hierarchical metrics: {self.metrics['hierarchical']}")
        
        return self

    def create_dendrogram(self, save_path=None):
        """Create and save dendrogram for hierarchical clustering"""
        logger.info("Creating dendrogram...")
        
        # Use sample for dendrogram (full dataset might be too large)
        sample_size = min(1000, len(self.features))
        sample_indices = np.random.choice(len(self.features), sample_size, replace=False)
        sample_features = self.features.iloc[sample_indices][['Latitude', 'Longitude']].values
        
        # Create linkage matrix
        Z = linkage(sample_features, method=self.config['clustering']['geographic']['hierarchical']['linkage'])
        
        # Plot dendrogram
        plt.figure(figsize=(12, 8))
        dendrogram(Z, truncate_mode='lastp', p=20)
        plt.title('Hierarchical Clustering Dendrogram (Top 20 Clusters)', fontsize=14)
        plt.xlabel('Cluster Size', fontsize=12)
        plt.ylabel('Distance', fontsize=12)
        plt.tight_layout()
        
        if save_path is None:
            save_path = os.path.join('models', 'dendrogram.png')
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved dendrogram to {save_path}")
        plt.close()
        
        return self
    
    def analyze_clusters(self):
        """Analyze cluster characteristics"""
        logger.info("Analyzing cluster characteristics...")
        
        cluster_analyses = {}
        
        for model_name in ['kmeans', 'dbscan', 'hierarchical']:
            if model_name not in self.predictions:
                continue
            
            labels = self.predictions[model_name]
            df = self.original_data.copy()
            df['Cluster'] = labels
            
            # Analyze each cluster
            cluster_stats = []
            
            for cluster_id in sorted(df['Cluster'].unique()):
                if cluster_id == -1:  # Skip noise points
                    continue
                
                cluster_data = df[df['Cluster'] == cluster_id]
                
                stats = {
                    'cluster_id': int(cluster_id),
                    'size': len(cluster_data),
                    'percentage': len(cluster_data) / len(df) * 100,
                    'avg_latitude': cluster_data['Latitude'].mean(),
                    'avg_longitude': cluster_data['Longitude'].mean(),
                    'top_crime_types': cluster_data['Primary Type'].value_counts().head(3).to_dict(),
                    'arrest_rate': cluster_data['Arrest'].mean() * 100,
                    'domestic_rate': cluster_data['Domestic'].mean() * 100,
                    'avg_severity': cluster_data['CrimeSeverity'].mean()
                }
                
                cluster_stats.append(stats)
            
            cluster_analyses[model_name] = cluster_stats
        
        self.cluster_analyses = cluster_analyses
        
        return self
    
    def save_results(self):
        """Save clustering results and models"""
        output_dir = 'models'
        os.makedirs(output_dir, exist_ok=True)
        
        # Save models
        for model_name, model in self.models.items():
            model_path = os.path.join(output_dir, f'geo_cluster_{model_name}.pkl')
            with open(model_path, 'wb') as f:
                pickle.dump(model, f)
            logger.info(f"Saved {model_name} model to {model_path}")
        
        # Save predictions
        predictions_df = pd.DataFrame(self.predictions)
        predictions_path = os.path.join(output_dir, 'geo_cluster_predictions.csv')
        predictions_df.to_csv(predictions_path, index=False)
        logger.info(f"Saved predictions to {predictions_path}")
        
        # Save metrics
        metrics_path = os.path.join(output_dir, 'geo_cluster_metrics.yaml')
        with open(metrics_path, 'w') as f:
            yaml.dump(self.metrics, f)
        logger.info(f"Saved metrics to {metrics_path}")
        
        # Save cluster analyses
        analyses_path = os.path.join(output_dir, 'geo_cluster_analyses.yaml')
        with open(analyses_path, 'w') as f:
            yaml.dump(self.cluster_analyses, f)
        logger.info(f"Saved cluster analyses to {analyses_path}")
        
        return self
    
    def select_best_model(self):
        """Select best performing model based on silhouette score"""
        best_model = max(self.metrics.items(), 
                        key=lambda x: x[1].get('silhouette_score', -1))
        
        logger.info(f"\nBest model: {best_model[0]}")
        logger.info(f"Silhouette score: {best_model[1]['silhouette_score']:.3f}")
        
        return best_model[0]


def main():
    """Main geographic clustering pipeline"""
    try:
        clusterer = GeographicClusterer()
        
        (clusterer
         .load_features()
         .fit_kmeans()
         .fit_dbscan()
         .fit_hierarchical()
         .create_dendrogram()
         .analyze_clusters()
         .save_results())
        
        best_model = clusterer.select_best_model()
        
        logger.info("\n✓ Geographic clustering complete!")
        logger.info(f"Best performing model: {best_model}")
        
    except Exception as e:
        logger.error(f"Geographic clustering failed: {e}")
        raise


if __name__ == "__main__":
    main()
