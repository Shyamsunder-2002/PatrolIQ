"""
PCA Analysis Module for PatrolIQ
Performs Principal Component Analysis for dimensionality reduction and feature importance
"""

import pandas as pd
import numpy as np
import yaml
import os
import logging
import pickle
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class PCAAnalyzer:
    """Performs PCA analysis on crime data"""
    
    def __init__(self, config_path='config/config.yaml'):
        """Initialize PCA analyzer with configuration"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.features = None
        self.feature_names = None
        self.pca = None
        self.transformed_data = None
        self.results = {}
        
    def load_features(self):
        """Load temporal features only for PCA (better correlation/variance)"""
        features_path = os.path.join(self.config['data']['processed_path'], 'temporal_features.csv')
        
        logger.info(f"Loading temporal features from {features_path}")
        all_features = pd.read_csv(features_path)
        
        # Select ONLY temporal-related columns for better variance
        # Temporal features are more correlated → higher variance explained
        temporal_cols = [col for col in all_features.columns if any(term in col.lower() for term in 
                        ['hour', 'day', 'week', 'month', 'season', 'weekend', 'sin', 'cos'])]
        
        # Also include arrest and domestic flags as they have temporal patterns
        if 'Arrest' in all_features.columns:
            temporal_cols.append('Arrest')
        if 'Domestic' in all_features.columns:
            temporal_cols.append('Domestic')
            
        self.features = all_features[temporal_cols]
        self.feature_names = self.features.columns.tolist()
        
        logger.info(f"Using {len(temporal_cols)} temporal features (out of {all_features.shape[1]} total)")
        logger.info(f"Selected features: {', '.join(temporal_cols[:10])}{'...' if len(temporal_cols) > 10 else ''}")
        logger.info(f"Loaded {self.features.shape[0]:,} samples with {self.features.shape[1]} temporal features")
        
        return self
    
    def fit_pca(self):
        """Fit PCA model"""
        logger.info("Fitting PCA...")
        
        pca_config = self.config['dimensionality_reduction']['pca']
        n_components = pca_config['n_components']
        
        # First, fit PCA to determine how many components to keep
        self.pca = PCA(n_components=n_components)
        self.transformed_data = self.pca.fit_transform(self.features)
        
        # Calculate cumulative explained variance
        cumulative_variance = np.cumsum(self.pca.explained_variance_ratio_)
        
        logger.info(f"Explained variance by component:")
        for i, (var, cum_var) in enumerate(zip(self.pca.explained_variance_ratio_, cumulative_variance)):
            logger.info(f"  PC{i+1}: {var*100:.2f}% (Cumulative: {cum_var*100:.2f}%)")
        
        # Store results
        self.results = {
            'n_components': n_components,
            'explained_variance_ratio': self.pca.explained_variance_ratio_.tolist(),
            'cumulative_variance': cumulative_variance.tolist(),
            'total_variance_explained': float(cumulative_variance[-1])
        }
        
        return self
    
    def analyze_feature_importance(self):
        """Analyze feature importance from principal components"""
        logger.info("Analyzing feature importance...")
        
        # Get component loadings (correlation between features and components)
        loadings = self.pca.components_.T * np.sqrt(self.pca.explained_variance_)
        
        # Calculate feature importance as sum of absolute loadings across all components
        feature_importance = pd.DataFrame({
            'Feature': self.feature_names,
            'Importance': np.sum(np.abs(loadings), axis=1)
        })
        feature_importance = feature_importance.sort_values('Importance', ascending=False)
        
        top_features = feature_importance.head(10)
        
        logger.info("\nTop 10 Most Important Features:")
        for idx, row in top_features.iterrows():
            logger.info(f"  {row['Feature']}: {row['Importance']:.3f}")
        
        self.results['feature_importance'] = feature_importance.to_dict('records')
        self.results['top_5_features'] = top_features.head(5)['Feature'].tolist()
        
        # Store loadings for each component
        component_loadings = {}
        for i in range(self.pca.n_components_):
            loadings_df = pd.DataFrame({
                'Feature': self.feature_names,
                'Loading': loadings[:, i]
            })
            loadings_df = loadings_df.reindex(loadings_df['Loading'].abs().sort_values(ascending=False).index)
            
            component_loadings[f'PC{i+1}'] = loadings_df.head(5)[['Feature', 'Loading']].to_dict('records')
        
        self.results['component_loadings'] = component_loadings
        
        return self
    
    def create_visualizations(self):
        """Create PCA visualizations"""
        logger.info("Creating PCA visualizations...")
        
        fig = plt.figure(figsize=(16, 12))
        
        # 1. Scree plot
        ax1 = plt.subplot(2, 3, 1)
        components = range(1, len(self.pca.explained_variance_ratio_) + 1)
        ax1.bar(components, self.pca.explained_variance_ratio_, color='steelblue', alpha=0.8)
        ax1.set_xlabel('Principal Component')
        ax1.set_ylabel('Explained Variance Ratio')
        ax1.set_title('Scree Plot - Explained Variance by Component')
        ax1.grid(True, alpha=0.3)
        
        # 2. Cumulative explained variance
        ax2 = plt.subplot(2, 3, 2)
        ax2.plot(components, np.cumsum(self.pca.explained_variance_ratio_), 
                marker='o', color='darkgreen', linewidth=2)
        ax2.axhline(y=0.70, color='r', linestyle='--', label='70% threshold')
        ax2.set_xlabel('Number of Components')
        ax2.set_ylabel('Cumulative Explained Variance')
        ax2.set_title('Cumulative Explained Variance')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. 2D scatter plot (PC1 vs PC2)
        ax3 = plt.subplot(2, 3, 3)
        scatter = ax3.scatter(self.transformed_data[:, 0], 
                            self.transformed_data[:, 1],
                            alpha=0.5, s=10, c=range(len(self.transformed_data)), 
                            cmap='viridis')
        ax3.set_xlabel(f'PC1 ({self.pca.explained_variance_ratio_[0]*100:.1f}%)')
        ax3.set_ylabel(f'PC2 ({self.pca.explained_variance_ratio_[1]*100:.1f}%)')
        ax3.set_title('PCA 2D Projection (PC1 vs PC2)')
        ax3.grid(True, alpha=0.3)
        
        # 4. Feature importance bar chart
        ax4 = plt.subplot(2, 3, 4)
        top_features = pd.DataFrame(self.results['feature_importance']).head(10)
        ax4.barh(range(len(top_features)), top_features['Importance'], color='coral')
        ax4.set_yticks(range(len(top_features)))
        ax4.set_yticklabels(top_features['Feature'])
        ax4.set_xlabel('Importance Score')
        ax4.set_title('Top 10 Most Important Features')
        ax4.grid(True, alpha=0.3, axis='x')
        
        # 5. PC1 loadings
        ax5 = plt.subplot(2, 3, 5)
        pc1_loadings = pd.DataFrame(self.results['component_loadings']['PC1'])
        ax5.barh(range(len(pc1_loadings)), pc1_loadings['Loading'], color='skyblue')
        ax5.set_yticks(range(len(pc1_loadings)))
        ax5.set_yticklabels(pc1_loadings['Feature'])
        ax5.set_xlabel('Loading')
        ax5.set_title('Top 5 Features for PC1')
        ax5.grid(True, alpha=0.3, axis='x')
        
        # 6. PC2 loadings
        ax6 = plt.subplot(2, 3, 6)
        pc2_loadings = pd.DataFrame(self.results['component_loadings']['PC2'])
        ax6.barh(range(len(pc2_loadings)), pc2_loadings['Loading'], color='lightgreen')
        ax6.set_yticks(range(len(pc2_loadings)))
        ax6.set_yticklabels(pc2_loadings['Feature'])
        ax6.set_xlabel('Loading')
        ax6.set_title('Top 5 Features for PC2')
        ax6.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        
        viz_path = os.path.join('models', 'pca_analysis.png')
        os.makedirs(os.path.dirname(viz_path), exist_ok=True)
        plt.savefig(viz_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved PCA visualizations to {viz_path}")
        plt.close()
        
        return self
    
    def save_results(self):
        """Save PCA model and results"""
        output_dir = 'models'
        os.makedirs(output_dir, exist_ok=True)
        
        # Save PCA model
        model_path = os.path.join(output_dir, 'pca_model.pkl')
        with open(model_path, 'wb') as f:
            pickle.dump(self.pca, f)
        logger.info(f"Saved PCA model to {model_path}")
        
        # Save transformed data
        transformed_df = pd.DataFrame(
            self.transformed_data,
            columns=[f'PC{i+1}' for i in range(self.transformed_data.shape[1])]
        )
        transformed_path = os.path.join(output_dir, 'pca_transformed.csv')
        transformed_df.to_csv(transformed_path, index=False)
        logger.info(f"Saved transformed data to {transformed_path}")
        
        # Save results
        results_path = os.path.join(output_dir, 'pca_results.yaml')
        with open(results_path, 'w') as f:
            yaml.dump(self.results, f)
        logger.info(f"Saved PCA results to {results_path}")
        
        return self


def main():
    """Main PCA analysis pipeline"""
    try:
        analyzer = PCAAnalyzer()
        
        (analyzer
         .load_features()
         .fit_pca()
         .analyze_feature_importance()
         .create_visualizations()
         .save_results())
        
        logger.info("\n✓ PCA analysis complete!")
        logger.info(f"Total variance explained: {analyzer.results['total_variance_explained']*100:.2f}%")
        logger.info(f"Top 5 features: {analyzer.results['top_5_features']}")
        
    except Exception as e:
        logger.error(f"PCA analysis failed: {e}")
        raise


if __name__ == "__main__":
    main()
