import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')
import json

from math import radians, cos, sin, asin, sqrt
#import pickle


def haversine_distance(lat1, lon1, lat2, lon2):
    """
    Calculate the great circle distance between two points 
    on the earth (specified in decimal degrees)
    Returns distance in kilometers
    """
    # Convert decimal degrees to radians
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    
    # Haversine formula
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    
    # Radius of earth in kilometers
    r = 6371
    
    return c * r

def get_distance_estimates(df, stations, postcodes, sample_df):
    """
    Calculate haversine and estimated route distances for fire brigade incidents
    """
    
    # Create the target dataframe structure
    df_coords = df.copy()

    # Map coordinates (assuming [lat, lon] format only)
    df_coords['station_lat'] = df_coords['FirstPumpArriving_DeployedFromStation'].map(
        lambda x: stations[x][0] if pd.notna(x) and x in stations else None
    )
    df_coords['station_lon'] = df_coords['FirstPumpArriving_DeployedFromStation'].map(
        lambda x: stations[x][1] if pd.notna(x) and x in stations else None
    )
    df_coords['incident_lat'] = df_coords['Postcode_district'].map(
        lambda x: postcodes[x][0] if pd.notna(x) and x in postcodes else None
    )
    df_coords['incident_lon'] = df_coords['Postcode_district'].map(
        lambda x: postcodes[x][1] if pd.notna(x) and x in postcodes else None
    )

    # Check for missing coordinates
    missing_station = df_coords['station_lat'].isna().sum()
    missing_incident = df_coords['incident_lat'].isna().sum()

    print(f"Missing station coordinates: {missing_station}")
    print(f"Missing incident coordinates: {missing_incident}")

    # Calculate straight line distance
    df_coords['haversine_dist_km'] = df_coords.apply(
        lambda row: haversine_distance(
            row['station_lat'], row['station_lon'],
            row['incident_lat'], row['incident_lon']
        ) if pd.notna([row['station_lat'], row['station_lon'], 
                      row['incident_lat'], row['incident_lon']]).all() 
        else np.nan, 
        axis=1
    )

    # Count zero distances
    zero_distances = (df_coords['haversine_dist_km'] == 0).sum()
    print(f"Zero haversine distances: {zero_distances}")

    # Load sample and calculate complexity factor
    try:
        if not all(col in sample_df.columns for col in ['route_dist_km_major', 'haversine_distance_km']):
            print("Warning: Sample file missing required columns")
            df_coords['est_route_dist'] = np.nan
            return df_coords

        complexity_factor = (sample_df['route_dist_km_major'] / sample_df['haversine_distance_km']).median()
        print(f"Route complexity factor: {complexity_factor:.2f}")
        
        # Apply to full dataset
        df_coords['est_route_dist'] = df_coords['haversine_dist_km'] * complexity_factor

    except FileNotFoundError:
        print("Warning: Sample file not found")
        df_coords['est_route_dist'] = np.nan
    except Exception as e:
        print(f"Error processing sample file: {e}")
        df_coords['est_route_dist'] = np.nan
    print(df_coords['est_route_dist'].describe())
    print(df_coords['haversine_dist_km'].describe())
    return df_coords


