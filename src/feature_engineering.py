"""
Feature Engineering Module for PatrolIQ
Prepares features for clustering and dimensionality reduction
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import yaml
import logging
import os

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Creates feature matrices for machine learning analysis"""
    
    def __init__(self, config_path='config/config.yaml'):
        """Initialize feature engineer with configuration"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.data = None
        self.geo_features = None
        self.temporal_features = None
        self.full_features = None
        self.scalers = {}
        self.encoders = {}
        
    def load_processed_data(self):
        """Load preprocessed data"""
        data_path = os.path.join(self.config['data']['processed_path'], 'sampled_crimes.csv')
        logger.info(f"Loading processed data from {data_path}")
        
        self.data = pd.read_csv(data_path, parse_dates=['Date'])
        logger.info(f"Loaded {len(self.data):,} records")
        
        return self
    
    def create_geographic_features(self):
        """Create features for geographic clustering"""
        logger.info("Creating geographic features...")
        
        df = self.data.copy()
        
        # Select geographic features
        geo_features = pd.DataFrame()
        
        # Primary coordinates (scaled)
        geo_features['Latitude'] = df['Latitude']
        geo_features['Longitude'] = df['Longitude']
        
        # Administrative boundaries
        geo_features['District'] = df['District']
        geo_features['Ward'] = df['Ward']
        geo_features['Community Area'] = df['Community Area']
        
        # Crime severity as geographic context
        geo_features['CrimeSeverity'] = df['CrimeSeverity']
        
        # Arrest indicator
        geo_features['Arrest'] = df['Arrest'].astype(int)
        
        # Domestic indicator
        geo_features['Domestic'] = df['Domestic'].astype(int)
        
        # Encode crime type
        le_crime = LabelEncoder()
        geo_features['CrimeType_Encoded'] = le_crime.fit_transform(df['Primary Type'])
        self.encoders['crime_type'] = le_crime
        
        # Encode location description
        le_location = LabelEncoder()
        geo_features['LocationDesc_Encoded'] = le_location.fit_transform(df['Location Description'])
        self.encoders['location_desc'] = le_location
        
        # Time of day as numeric (useful for geographic patterns)
        geo_features['Hour'] = df['Hour']
        
        # Remove any remaining null values
        geo_features = geo_features.fillna(0)
        
        # Scale features for clustering
        scaler_geo = StandardScaler()
        geo_features_scaled = pd.DataFrame(
            scaler_geo.fit_transform(geo_features),
            columns=geo_features.columns,
            index=geo_features.index
        )
        
        self.scalers['geographic'] = scaler_geo
        self.geo_features = geo_features_scaled
        
        logger.info(f"Created {geo_features_scaled.shape[1]} geographic features")
        
        return self
    
    def create_temporal_features(self):
        """Create features for temporal clustering"""
        logger.info("Creating temporal features...")
        
        df = self.data.copy()
        
        # Select temporal features
        temp_features = pd.DataFrame()
        
        # Time-based features
        temp_features['Hour'] = df['Hour']
        temp_features['DayOfWeek'] = df['DayOfWeek']
        temp_features['Month'] = df['Month']
        temp_features['DayOfYear'] = df['DayOfYear']
        temp_features['IsWeekend'] = df['IsWeekend']
        
        # Cyclical encoding for hour (24-hour cycle)
        temp_features['Hour_Sin'] = np.sin(2 * np.pi * df['Hour'] / 24)
        temp_features['Hour_Cos'] = np.cos(2 * np.pi * df['Hour'] / 24)
        
        # Cyclical encoding for day of week (7-day cycle)
        temp_features['DayOfWeek_Sin'] = np.sin(2 * np.pi * df['DayOfWeek'] / 7)
        temp_features['DayOfWeek_Cos'] = np.cos(2 * np.pi * df['DayOfWeek'] / 7)
        
        # Cyclical encoding for month (12-month cycle)
        temp_features['Month_Sin'] = np.sin(2 * np.pi * df['Month'] / 12)
        temp_features['Month_Cos'] = np.cos(2 * np.pi * df['Month'] / 12)
        
        # Crime severity
        temp_features['CrimeSeverity'] = df['CrimeSeverity']
        
        # Arrest and domestic indicators
        temp_features['Arrest'] = df['Arrest'].astype(int)
        temp_features['Domestic'] = df['Domestic'].astype(int)
        
        # Encode crime type
        temp_features['CrimeType_Encoded'] = self.encoders['crime_type'].transform(df['Primary Type'])
        
        # Remove any remaining null values
        temp_features = temp_features.fillna(0)
        
        # Scale features for clustering
        scaler_temp = StandardScaler()
        temp_features_scaled = pd.DataFrame(
            scaler_temp.fit_transform(temp_features),
            columns=temp_features.columns,
            index=temp_features.index
        )
        
        self.scalers['temporal'] = scaler_temp
        self.temporal_features = temp_features_scaled
        
        logger.info(f"Created {temp_features_scaled.shape[1]} temporal features")
        
        return self
    
    def create_full_feature_matrix(self):
        """Create complete feature matrix for dimensionality reduction"""
        logger.info("Creating full feature matrix...")
        
        df = self.data.copy()
        
        # Combine all features
        full_features = pd.DataFrame()
        
        # Geographic features (unscaled for interpretation)
        full_features['Latitude'] = df['Latitude']
        full_features['Longitude'] = df['Longitude']
        full_features['District'] = df['District']
        full_features['Ward'] = df['Ward']
        full_features['Community Area'] = df['Community Area']
        
        # Temporal features
        full_features['Hour'] = df['Hour']
        full_features['DayOfWeek'] = df['DayOfWeek']
        full_features['Month'] = df['Month']
        full_features['IsWeekend'] = df['IsWeekend']
        
        # Cyclical temporal features
        full_features['Hour_Sin'] = np.sin(2 * np.pi * df['Hour'] / 24)
        full_features['Hour_Cos'] = np.cos(2 * np.pi * df['Hour'] / 24)
        full_features['DayOfWeek_Sin'] = np.sin(2 * np.pi * df['DayOfWeek'] / 7)
        full_features['DayOfWeek_Cos'] = np.cos(2 * np.pi * df['DayOfWeek'] / 7)
        full_features['Month_Sin'] = np.sin(2 * np.pi * df['Month'] / 12)
        full_features['Month_Cos'] = np.cos(2 * np.pi * df['Month'] / 12)
        
        # Crime characteristics
        full_features['CrimeSeverity'] = df['CrimeSeverity']
        full_features['Arrest'] = df['Arrest'].astype(int)
        full_features['Domestic'] = df['Domestic'].astype(int)
        full_features['CrimeType_Encoded'] = self.encoders['crime_type'].transform(df['Primary Type'])
        full_features['LocationDesc_Encoded'] = self.encoders['location_desc'].transform(df['Location Description'])
        
        # Remove any remaining null values
        full_features = full_features.fillna(0)
        
        # Scale all features
        scaler_full = StandardScaler()
        full_features_scaled = pd.DataFrame(
            scaler_full.fit_transform(full_features),
            columns=full_features.columns,
            index=full_features.index
        )
        
        self.scalers['full'] = scaler_full
        self.full_features = full_features_scaled
        
        logger.info(f"Created {full_features_scaled.shape[1]} total features")
        
        return self
    
    def save_features(self):
        """Save feature matrices and metadata"""
        output_dir = self.config['data']['processed_path']
        
        # Save geographic features
        geo_path = os.path.join(output_dir, 'geo_features.csv')
        self.geo_features.to_csv(geo_path, index=False)
        logger.info(f"Saved geographic features to {geo_path}")
        
        # Save temporal features
        temp_path = os.path.join(output_dir, 'temporal_features.csv')
        self.temporal_features.to_csv(temp_path, index=False)
        logger.info(f"Saved temporal features to {temp_path}")
        
        # Save full feature matrix
        full_path = os.path.join(output_dir, 'full_features.csv')
        self.full_features.to_csv(full_path, index=False)
        logger.info(f"Saved full features to {full_path}")
        
        # Save feature metadata
        metadata = {
            'geographic_features': {
                'count': self.geo_features.shape[1],
                'columns': list(self.geo_features.columns)
            },
            'temporal_features': {
                'count': self.temporal_features.shape[1],
                'columns': list(self.temporal_features.columns)
            },
            'full_features': {
                'count': self.full_features.shape[1],
                'columns': list(self.full_features.columns)
            },
            'encodings': {
                'crime_types': len(self.encoders['crime_type'].classes_),
                'location_descriptions': len(self.encoders['location_desc'].classes_)
            }
        }
        
        metadata_path = os.path.join(output_dir, 'feature_metadata.yaml')
        with open(metadata_path, 'w') as f:
            yaml.dump(metadata, f)
        
        logger.info(f"Saved feature metadata to {metadata_path}")
        
        return self


def main():
    """Main feature engineering pipeline"""
    try:
        # Initialize feature engineer
        engineer = FeatureEngineer()
        
        # Run feature engineering pipeline
        (engineer
         .load_processed_data()
         .create_geographic_features()
         .create_temporal_features()
         .create_full_feature_matrix()
         .save_features())
        
        logger.info("\n✓ Feature engineering complete!")
        logger.info(f"Geographic features: {engineer.geo_features.shape}")
        logger.info(f"Temporal features: {engineer.temporal_features.shape}")
        logger.info(f"Full features: {engineer.full_features.shape}")
        
    except Exception as e:
        logger.error(f"Feature engineering failed: {e}")
        raise


if __name__ == "__main__":
    main()
