import pandas as pd

# Load the cleaned dataset
df_cleaned = pd.read_csv('/Users/jansta/learn/DS-bootcamp/jul25_bmlops_london_fire/data/processed/df_cleaned_from_2021.csv')
df_coords = pd.read_csv('/Users/jansta/learn/DS-bootcamp/jul25_bmlops_london_fire/data/processed/incident_coords_dists_major.csv')
print(f"Original cleaned dataset shape: {df_cleaned.shape}")
print(f"Coordinates dataset shape: {df_coords.shape}")

# Merge keeping all records from df_cleaned_from_2021.csv (left join)
df_final = df_cleaned.merge(df_coords, on='IncidentNumber', how='left')

print(f"Merged dataset shape: {df_final.shape}")
print(f"Records retained from original: {len(df_final)} (should equal {len(df_cleaned)})")

# Check if any records were lost
if len(df_final) != len(df_cleaned):
    print("WARNING: Some records were lost during merge!")
    lost_records = len(df_cleaned) - len(df_final)
    print(f"Lost records: {lost_records}")
else:
    print("✓ All original records retained")

# List missing values in distance columns
print("\n" + "="*50)
print("MISSING VALUES ANALYSIS")
print("="*50)

distance_columns = ['route_dist_km_major', 'haversine_distance_km']

for col in distance_columns:
    if col in df_final.columns:
        missing_count = df_final[col].isna().sum()
        total_count = len(df_final)
        missing_percentage = (missing_count / total_count) * 100
        
        print(f"{col}:")
        print(f"  Missing values: {missing_count:,} out of {total_count:,}")
        print(f"  Missing percentage: {missing_percentage:.2f}%")
        print()
    else:
        print(f"{col}: Column not found in merged dataset")
        print()

# Check if coordinate columns exist and their missing values
coord_columns = ['station_lat', 'station_lon', 'incident_lat', 'incident_lon']
print("COORDINATE COLUMNS MISSING VALUES:")
print("-" * 40)

for col in coord_columns:
    if col in df_final.columns:
        missing_count = df_final[col].isna().sum()
        total_count = len(df_final)
        missing_percentage = (missing_count / total_count) * 100
        
        print(f"{col}: {missing_count:,} ({missing_percentage:.2f}%)")
    else:
        print(f"{col}: Column not found")

# Summary of complete distance calculations
if 'route_distance_km' in df_final.columns and 'haversine_distance_km' in df_final.columns:
    complete_both = df_final[['route_distance_km', 'haversine_distance_km']].dropna().shape[0]
    print(f"\nRecords with both distance calculations: {complete_both:,}")
    print(f"Percentage complete: {(complete_both / len(df_final)) * 100:.2f}%")

# Save the merged dataset
output_path = '/Users/jansta/learn/DS-bootcamp/jul25_bmlops_london_fire/data/processed/df_with_distances.csv'
df_final.to_csv(output_path, index=False)
print(f"\nMerged dataset saved to: {output_path}")

# Show sample of the merged data
print("\nSample of merged data:")
sample_columns = ['IncidentNumber', 'station_lat', 'station_lon', 'incident_lat', 'incident_lon', 'haversine_distance_km', 'route_distance_km']
available_columns = [col for col in sample_columns if col in df_final.columns]
print(df_final[available_columns].head())