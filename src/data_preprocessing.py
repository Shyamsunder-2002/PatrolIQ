"""
Data Preprocessing Module for PatrolIQ
Loads, cleans, and samples crime data for analysis
"""

import pandas as pd
import numpy as np
import yaml
import os
from datetime import datetime
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class CrimeDataPreprocessor:
    """Preprocesses Chicago crime data for analysis"""
    
    def __init__(self, config_path='config/config.yaml'):
        """Initialize preprocessor with configuration"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.data = None
        self.processed_data = None
        
    def load_and_sample_data(self):
        """Load crime data and sample specified number of records"""
        logger.info(f"Loading data from {self.config['data']['raw_path']}")
        
        try:
            # Load the full dataset
            self.data = pd.read_csv(self.config['data']['raw_path'])
            logger.info(f"Loaded {len(self.data):,} total records")
            
            # Sample the specified number of records
            sample_size = self.config['data']['sample_size']
            random_seed = self.config['data']['random_seed']
            
            if len(self.data) > sample_size:
                self.data = self.data.sample(n=sample_size, random_state=random_seed)
                logger.info(f"Sampled {sample_size:,} records")
            else:
                logger.info(f"Dataset has fewer records than sample size, using all {len(self.data):,} records")
            
            # Sort by date for consistency
            self.data = self.data.sort_values('Date').reset_index(drop=True)
            
            return self
            
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise
    
    def clean_data(self):
        """Clean and prepare data"""
        logger.info("Cleaning data...")
        
        # Make a copy to work with
        df = self.data.copy()
        
        # Parse date column
        df['Date'] = pd.to_datetime(df['Date'], format='%m/%d/%Y %I:%M:%S %p', errors='coerce')
        
        # Remove records with missing critical information
        critical_columns = ['Date', 'Primary Type', 'Latitude', 'Longitude']
        initial_count = len(df)
        
        # Drop rows with missing critical data
        df = df.dropna(subset=critical_columns)
        logger.info(f"Removed {initial_count - len(df):,} records with missing critical data")
        
        # Handle missing values in other columns
        df['Arrest'] = df['Arrest'].fillna(False)
        df['Domestic'] = df['Domestic'].fillna(False)
        df['District'] = df['District'].fillna(0).astype(int)
        df['Ward'] = df['Ward'].fillna(0).astype(int)
        df['Community Area'] = df['Community Area'].fillna(0).astype(int)
        df['Location Description'] = df['Location Description'].fillna('UNKNOWN')
        
        # Remove records with invalid coordinates
        df = df[(df['Latitude'] != 0) & (df['Longitude'] != 0)]
        df = df[(df['Latitude'].between(41.6, 42.1)) & (df['Longitude'].between(-87.95, -87.50))]
        
        logger.info(f"Final dataset: {len(df):,} records")
        
        self.processed_data = df
        return self
    
    def extract_temporal_features(self):
        """Extract temporal features from datetime column"""
        logger.info("Extracting temporal features...")
        
        df = self.processed_data.copy()
        
        # Extract temporal components
        df['Hour'] = df['Date'].dt.hour
        df['DayOfWeek'] = df['Date'].dt.dayofweek  # 0=Monday, 6=Sunday
        df['DayName'] = df['Date'].dt.day_name()
        df['Month'] = df['Date'].dt.month
        df['Year'] = df['Date'].dt.year
        df['DayOfYear'] = df['Date'].dt.dayofyear
        
        # Create derived features
        df['IsWeekend'] = df['DayOfWeek'].isin([5, 6]).astype(int)
        
        # Create season feature
        df['Season'] = df['Month'].apply(self._get_season)
        
        # Create time of day categories
        df['TimeOfDay'] = df['Hour'].apply(self._get_time_of_day)
        
        self.processed_data = df
        logger.info("Temporal features extracted successfully")
        
        return self
    
    def create_crime_severity_score(self):
        """Create crime severity scores based on crime type"""
        logger.info("Creating crime severity scores...")
        
        severity_mapping = self.config['features']['crime_severity_mapping']
        default_score = severity_mapping['default']
        
        # Map crime types to severity scores
        self.processed_data['CrimeSeverity'] = self.processed_data['Primary Type'].map(
            {k: v for k, v in severity_mapping.items() if k != 'default'}
        ).fillna(default_score)
        
        logger.info("Crime severity scores created")
        
        return self
    
    def save_processed_data(self):
        """Save processed data to file"""
        output_path = os.path.join(self.config['data']['processed_path'], 'sampled_crimes.csv')
        os.makedirs(self.config['data']['processed_path'], exist_ok=True)
        
        self.processed_data.to_csv(output_path, index=False)
        logger.info(f"Saved processed data to {output_path}")
        
        # Also save a summary
        summary = {
            'total_records': len(self.processed_data),
            'date_range': f"{self.processed_data['Date'].min()} to {self.processed_data['Date'].max()}",
            'crime_types': self.processed_data['Primary Type'].nunique(),
            'districts': self.processed_data['District'].nunique(),
            'arrest_rate': f"{self.processed_data['Arrest'].mean() * 100:.2f}%",
            'domestic_rate': f"{self.processed_data['Domestic'].mean() * 100:.2f}%"
        }
        
        summary_path = os.path.join(self.config['data']['processed_path'], 'data_summary.yaml')
        with open(summary_path, 'w') as f:
            yaml.dump(summary, f)
        
        logger.info(f"Saved data summary to {summary_path}")
        
        return self
    
    @staticmethod
    def _get_season(month):
        """Get season from month"""
        if month in [12, 1, 2]:
            return 'Winter'
        elif month in [3, 4, 5]:
            return 'Spring'
        elif month in [6, 7, 8]:
            return 'Summer'
        else:
            return 'Fall'
    
    @staticmethod
    def _get_time_of_day(hour):
        """Categorize time of day"""
        if 6 <= hour < 12:
            return 'Morning'
        elif 12 <= hour < 18:
            return 'Afternoon'
        elif 18 <= hour < 22:
            return 'Evening'
        else:
            return 'Night'
    
    def get_summary_statistics(self):
        """Get summary statistics of processed data"""
        if self.processed_data is None:
            raise ValueError("No processed data available. Run preprocessing first.")
        
        summary = {
            'Total Records': len(self.processed_data),
            'Date Range': f"{self.processed_data['Date'].min().date()} to {self.processed_data['Date'].max().date()}",
            'Unique Crime Types': self.processed_data['Primary Type'].nunique(),
            'Unique Districts': self.processed_data['District'].nunique(),
            'Arrest Rate': f"{self.processed_data['Arrest'].mean() * 100:.2f}%",
            'Domestic Incident Rate': f"{self.processed_data['Domestic'].mean() * 100:.2f}%",
            'Top 5 Crime Types': self.processed_data['Primary Type'].value_counts().head(5).to_dict()
        }
        
        return summary


def main():
    """Main preprocessing pipeline"""
    try:
        # Initialize preprocessor
        preprocessor = CrimeDataPreprocessor()
        
        # Run preprocessing pipeline
        (preprocessor
         .load_and_sample_data()
         .clean_data()
         .extract_temporal_features()
         .create_crime_severity_score()
         .save_processed_data())
        
        # Print summary
        summary = preprocessor.get_summary_statistics()
        logger.info("\n=== Data Summary ===")
        for key, value in summary.items():
            logger.info(f"{key}: {value}")
        
        logger.info("\n✓ Preprocessing complete!")
        
    except Exception as e:
        logger.error(f"Preprocessing failed: {e}")
        raise


if __name__ == "__main__":
    main()
