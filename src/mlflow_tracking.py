"""
MLflow Tracking Module for PatrolIQ
Tracks experiments and logs models for crime analytics
"""

import mlflow
import mlflow.sklearn
import yaml
import os
import logging
import pickle
from datetime import datetime
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class MLflowTracker:
    """Manages MLflow experiment tracking"""
    
    def __init__(self, config_path='config/config.yaml'):
        """Initialize MLflow tracker"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Set up MLflow
        mlflow.set_tracking_uri(self.config['mlflow']['tracking_uri'])
        mlflow.set_experiment(self.config['mlflow']['experiment_name'])
        
        logger.info(f"MLflow tracking URI: {self.config['mlflow']['tracking_uri']}")
        logger.info(f"Experiment: {self.config['mlflow']['experiment_name']}")
        
    def log_geographic_clustering(self):
        """Log geographic clustering experiments"""
        logger.info("Logging geographic clustering experiments...")
        
        # Load metrics
        metrics_path = os.path.join('models', 'geo_cluster_metrics.yaml')
        with open(metrics_path, 'r') as f:
            # Use UnsafeLoader to handle numpy objects serialized by yaml.dump
            metrics = yaml.load(f, Loader=yaml.Loader)
        
        # Log each clustering algorithm
        for model_name, model_metrics in metrics.items():
            with mlflow.start_run(run_name=f"geo_clustering_{model_name}"):
                # Log parameters
                mlflow.log_param("model_type", model_name)
                mlflow.log_param("clustering_type", "geographic")
                
                if model_name == 'kmeans':
                    mlflow.log_param("n_clusters", model_metrics['n_clusters'])
                    mlflow.log_param("algorithm", "k-means")
                elif model_name == 'dbscan':
                    mlflow.log_param("eps", self.config['clustering']['geographic']['dbscan']['eps'])
                    mlflow.log_param("min_samples", self.config['clustering']['geographic']['dbscan']['min_samples'])
                elif model_name == 'hierarchical':
                    mlflow.log_param("n_clusters", model_metrics['n_clusters'])
                    mlflow.log_param("linkage", self.config['clustering']['geographic']['hierarchical']['linkage'])
                
                # Log metrics
                if 'silhouette_score' in model_metrics:
                    mlflow.log_metric("silhouette_score", float(model_metrics['silhouette_score']))
                if 'davies_bouldin_index' in model_metrics:
                    mlflow.log_metric("davies_bouldin_index", float(model_metrics['davies_bouldin_index']))
                if 'calinski_harabasz_score' in model_metrics:
                    mlflow.log_metric("calinski_harabasz_score", float(model_metrics['calinski_harabasz_score']))
                
                # Log model
                model_path = os.path.join('models', f'geo_cluster_{model_name}.pkl')
                if os.path.exists(model_path):
                    mlflow.log_artifact(model_path)
                
                # Log dendrogram for hierarchical
                if model_name == 'hierarchical':
                    dendrogram_path = os.path.join('models', 'dendrogram.png')
                    if os.path.exists(dendrogram_path):
                        mlflow.log_artifact(dendrogram_path)
                
                logger.info(f"Logged {model_name} geographic clustering")
        
        return self
    
    def log_temporal_clustering(self):
        """Log temporal clustering experiments"""
        logger.info("Logging temporal clustering experiments...")
        
        # Load metrics
        metrics_path = os.path.join('models', 'temporal_cluster_metrics.yaml')
        with open(metrics_path, 'r') as f:
            metrics = yaml.load(f, Loader=yaml.Loader)
        
        with mlflow.start_run(run_name="temporal_clustering_kmeans"):
            # Log parameters
            mlflow.log_param("model_type", "kmeans")
            mlflow.log_param("clustering_type", "temporal")
            mlflow.log_param("n_clusters", metrics['n_clusters'])
            
            # Log metrics
            mlflow.log_metric("silhouette_score", float(metrics['silhouette_score']))
            mlflow.log_metric("davies_bouldin_index", float(metrics['davies_bouldin_index']))
            mlflow.log_metric("calinski_harabasz_score", float(metrics['calinski_harabasz_score']))
            mlflow.log_metric("inertia", float(metrics['inertia']))
            
            # Log model and visualizations
            model_path = os.path.join('models', 'temporal_cluster_kmeans.pkl')
            if os.path.exists(model_path):
                mlflow.log_artifact(model_path)
            
            viz_path = os.path.join('models', 'temporal_patterns.png')
            if os.path.exists(viz_path):
                mlflow.log_artifact(viz_path)
            
            logger.info("Logged temporal clustering")
        
        return self
    
    def log_pca_analysis(self):
        """Log PCA experiments"""
        logger.info("Logging PCA analysis...")
        
        # Load results
        results_path = os.path.join('models', 'pca_results.yaml')
        with open(results_path, 'r') as f:
            results = yaml.load(f, Loader=yaml.Loader)
        
        with mlflow.start_run(run_name="pca_analysis"):
            # Log parameters
            mlflow.log_param("method", "PCA")
            mlflow.log_param("n_components", results['n_components'])
            
            # Log metrics
            mlflow.log_metric("total_variance_explained", float(results['total_variance_explained']))
            for i, var in enumerate(results['explained_variance_ratio']):
                mlflow.log_metric(f"pc{i+1}_variance", float(var))
            
            # Log model and visualizations
            model_path = os.path.join('models', 'pca_model.pkl')
            if os.path.exists(model_path):
                mlflow.log_artifact(model_path)
            
            viz_path = os.path.join('models', 'pca_analysis.png')
            if os.path.exists(viz_path):
                mlflow.log_artifact(viz_path)
            
            logger.info("Logged PCA analysis")
        
        return self
    
    def log_tsne_analysis(self):
        """Log t-SNE experiments"""
        logger.info("Logging t-SNE analysis...")
        
        # Load summary
        summary_path = os.path.join('models', 'tsne_summary.yaml')
        with open(summary_path, 'r') as f:
            summary = yaml.load(f, Loader=yaml.Loader)
        
        with mlflow.start_run(run_name="tsne_analysis"):
            # Log parameters
            mlflow.log_param("method", "t-SNE")
            mlflow.log_param("n_components", summary['n_components'])
            mlflow.log_param("perplexity", summary['perplexity'])
            mlflow.log_param("n_iterations", summary['n_iterations'])
            mlflow.log_param("n_samples", summary['n_samples'])
            
            # Log metrics
            mlflow.log_metric("kl_divergence", float(summary['kl_divergence']))
            
            # Log visualizations
            viz_path = os.path.join('models', 'tsne_analysis.png')
            if os.path.exists(viz_path):
                mlflow.log_artifact(viz_path)
            
            logger.info("Logged t-SNE analysis")
        
        return self
    
    def log_data_processing_info(self):
        """Log data processing metadata"""
        logger.info("Logging data processing info...")
        
        # Load data summary
        summary_path = os.path.join(self.config['data']['processed_path'], 'data_summary.yaml')
        with open(summary_path, 'r') as f:
            summary = yaml.load(f, Loader=yaml.Loader)
        
        with mlflow.start_run(run_name="data_processing"):
            # Log parameters
            mlflow.log_param("sample_size", self.config['data']['sample_size'])
            mlflow.log_param("random_seed", self.config['data']['random_seed'])
            
            # Log metrics
            mlflow.log_param("total_records", summary['total_records'])
            mlflow.log_param("crime_types", summary['crime_types'])
            mlflow.log_param("districts", summary['districts'])
            mlflow.log_param("arrest_rate", summary['arrest_rate'])
            mlflow.log_param("domestic_rate", summary['domestic_rate'])
            
            logger.info("Logged data processing info")
        
        return self


def main():
    """Main MLflow tracking pipeline"""
    try:
        tracker = MLflowTracker()
        
        # Log all experiments
        (tracker
         .log_data_processing_info()
         .log_geographic_clustering()
         .log_temporal_clustering()
         .log_pca_analysis()
         .log_tsne_analysis())
        
        logger.info("\n✓ MLflow tracking complete!")
        logger.info(f"View experiments at: mlflow ui --backend-store-uri {tracker.config['mlflow']['tracking_uri']}")
        
    except Exception as e:
        logger.error(f"MLflow tracking failed: {e}")
        raise


if __name__ == "__main__":
    main()
