"""
t-SNE Analysis Module for PatrolIQ
Performs t-SNE for 2D visualization of high-dimensional crime patterns
"""

import pandas as pd
import numpy as np
import yaml
import os
import logging
import pickle
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class TSNEAnalyzer:
    """Performs t-SNE analysis on crime data"""
    
    def __init__(self, config_path='config/config.yaml'):
        """Initialize t-SNE analyzer with configuration"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.features = None
        self.original_data = None
        self.tsne = None
        self.transformed_data = None
        
    def load_features(self):
        """Load full feature matrix and original data"""
        features_path = os.path.join(self.config['data']['processed_path'], 'full_features.csv')
        data_path = os.path.join(self.config['data']['processed_path'], 'sampled_crimes.csv')
        
        logger.info(f"Loading features from {features_path}")
        self.features = pd.read_csv(features_path)
        self.original_data = pd.read_csv(data_path, parse_dates=['Date'])
        
        logger.info(f"Loaded {self.features.shape[0]:,} samples with {self.features.shape[1]} features")
        
        return self
    
    def fit_tsne(self):
        """Fit t-SNE model"""
        logger.info("Fitting t-SNE (this may take a while)...")
        
        tsne_config = self.config['dimensionality_reduction']['tsne']
        
        # Use a sample for t-SNE if dataset is too large (t-SNE is computationally expensive)
        max_samples = 10000
        if len(self.features) > max_samples:
            logger.info(f"Using {max_samples:,} random samples for t-SNE")
            sample_indices = np.random.choice(len(self.features), max_samples, replace=False)
            features_sample = self.features.iloc[sample_indices]
            data_sample = self.original_data.iloc[sample_indices]
        else:
            features_sample = self.features
            data_sample = self.original_data
        
        # Fit t-SNE
        self.tsne = TSNE(
            n_components=tsne_config['n_components'],
            perplexity=tsne_config['perplexity'],
            n_iter=tsne_config['n_iter'],
            random_state=tsne_config['random_state'],
            verbose=1
        )
        
        self.transformed_data = self.tsne.fit_transform(features_sample)
        self.sample_data = data_sample.reset_index(drop=True)
        
        logger.info(f"t-SNE complete! Final KL divergence: {self.tsne.kl_divergence_:.4f}")
        
        return self
    
    def create_visualizations(self):
        """Create t-SNE visualizations"""
        logger.info("Creating t-SNE visualizations...")
        
        df = self.sample_data.copy()
        df['tsne1'] = self.transformed_data[:, 0]
        df['tsne2'] = self.transformed_data[:, 1]
        
        fig = plt.figure(figsize=(20, 15))
        
        # 1. Color by crime type (top 10 types only)
        ax1 = plt.subplot(2, 3, 1)
        top_crime_types = df['Primary Type'].value_counts().head(10).index
        df_top = df[df['Primary Type'].isin(top_crime_types)]
        for crime_type in top_crime_types:
            mask = df_top['Primary Type'] == crime_type
            ax1.scatter(df_top[mask]['tsne1'], df_top[mask]['tsne2'], 
                       label=crime_type, alpha=0.6, s=10)
        ax1.set_xlabel('t-SNE 1')
        ax1.set_ylabel('t-SNE 2')
        ax1.set_title('t-SNE: Colored by Crime Type (Top 10)')
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax1.grid(True, alpha=0.3)
        
        # 2. Color by time of day
        ax2 = plt.subplot(2, 3, 2)
        time_colors = {'Morning': 'gold', 'Afternoon': 'orange', 
                      'Evening': 'purple', 'Night': 'darkblue'}
        for time_of_day, color in time_colors.items():
            mask = df['TimeOfDay'] == time_of_day
            ax2.scatter(df[mask]['tsne1'], df[mask]['tsne2'], 
                       label=time_of_day, alpha=0.6, s=10, c=color)
        ax2.set_xlabel('t-SNE 1')
        ax2.set_ylabel('t-SNE 2')
        ax2.set_title('t-SNE: Colored by Time of Day')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Color by season
        ax3 = plt.subplot(2, 3, 3)
        season_colors = {'Winter': 'lightblue', 'Spring': 'lightgreen', 
                        'Summer': 'yellow', 'Fall': 'orange'}
        for season, color in season_colors.items():
            mask = df['Season'] == season
            ax3.scatter(df[mask]['tsne1'], df[mask]['tsne2'], 
                       label=season, alpha=0.6, s=10, c=color)
        ax3.set_xlabel('t-SNE 1')
        ax3.set_ylabel('t-SNE 2')
        ax3.set_title('t-SNE: Colored by Season')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Color by arrest status
        ax4 = plt.subplot(2, 3, 4)
        arrest_colors = {True: 'green', False: 'red'}
        for arrest, color in arrest_colors.items():
            mask = df['Arrest'] == arrest
            label = 'Arrest Made' if arrest else 'No Arrest'
            ax4.scatter(df[mask]['tsne1'], df[mask]['tsne2'], 
                       label=label, alpha=0.6, s=10, c=color)
        ax4.set_xlabel('t-SNE 1')
        ax4.set_ylabel('t-SNE 2')
        ax4.set_title('t-SNE: Colored by Arrest Status')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # 5. Color by crime severity
        ax5 = plt.subplot(2, 3, 5)
        scatter = ax5.scatter(df['tsne1'], df['tsne2'], 
                            c=df['CrimeSeverity'], cmap='YlOrRd',
                            alpha=0.6, s=10)
        plt.colorbar(scatter, ax=ax5, label='Severity Score')
        ax5.set_xlabel('t-SNE 1')
        ax5.set_ylabel('t-SNE 2')
        ax5.set_title('t-SNE: Colored by Crime Severity')
        ax5.grid(True, alpha=0.3)
        
        # 6. Color by district (top 10 districts)
        ax6 = plt.subplot(2, 3, 6)
        top_districts = df['District'].value_counts().head(10).index
        df_districts = df[df['District'].isin(top_districts)]
        for district in top_districts:
            mask = df_districts['District'] == district
            ax6.scatter(df_districts[mask]['tsne1'], df_districts[mask]['tsne2'], 
                       label=f'District {int(district)}', alpha=0.6, s=10)
        ax6.set_xlabel('t-SNE 1')
        ax6.set_ylabel('t-SNE 2')
        ax6.set_title('t-SNE: Colored by District (Top 10)')
        ax6.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax6.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        viz_path = os.path.join('models', 'tsne_analysis.png')
        os.makedirs(os.path.dirname(viz_path), exist_ok=True)
        plt.savefig(viz_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved t-SNE visualizations to {viz_path}")
        plt.close()
        
        return self
    
    def save_results(self):
        """Save t-SNE results"""
        output_dir = 'models'
        os.makedirs(output_dir, exist_ok=True)
        
        # Save transformed data with metadata
        df_output = self.sample_data[['Date', 'Primary Type', 'District', 
                                      'Arrest', 'Domestic', 'Season', 'TimeOfDay']].copy()
        df_output['tsne1'] = self.transformed_data[:, 0]
        df_output['tsne2'] = self.transformed_data[:, 1]
        
        output_path = os.path.join(output_dir, 'tsne_results.csv')
        df_output.to_csv(output_path, index=False)
        logger.info(f"Saved t-SNE results to {output_path}")
        
        # Save summary
        summary = {
            'n_components': 2,
            'perplexity': self.config['dimensionality_reduction']['tsne']['perplexity'],
            'n_iterations': self.config['dimensionality_reduction']['tsne']['n_iter'],
            'kl_divergence': float(self.tsne.kl_divergence_),
            'n_samples': len(self.transformed_data)
        }
        
        summary_path = os.path.join(output_dir, 'tsne_summary.yaml')
        with open(summary_path, 'w') as f:
            yaml.dump(summary, f)
        logger.info(f"Saved t-SNE summary to {summary_path}")
        
        return self


def main():
    """Main t-SNE analysis pipeline"""
    try:
        analyzer = TSNEAnalyzer()
        
        (analyzer
         .load_features()
         .fit_tsne()
         .create_visualizations()
         .save_results())
        
        logger.info("\n✓ t-SNE analysis complete!")
        logger.info(f"Final KL divergence: {analyzer.tsne.kl_divergence_:.4f}")
        
    except Exception as e:
        logger.error(f"t-SNE analysis failed: {e}")
        raise


if __name__ == "__main__":
    main()
