import json
import pandas as pd
import numpy as np
import holidays
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.data.geo_calculations import get_distance_estimates
import sqlite3
import random # for test/train data
import glob # to delete old test/train data whenever this script runs

START_YEAR = 2021

def main(START_YEAR):
    
    # Local Paths:
    
    data_path = "data/raw/"
    processed_data_path = "data/processed/"
    data_misc = 'data/misc/'
    sql_path = 'data/sql/'

    ## Load mobilization data:
    mob1 = pd.read_csv(data_path + 'LFB Mobilisation data from 2021 - 2024.csv',
                    dtype={'IncidentNumber': str},
                    dayfirst=True)
    
    # Use the headers from mob1
    expected_columns = mob1.columns.tolist()



    mob2 = pd.read_csv(data_path + 'LFB Mobilisation data from 2025.csv',
                    dtype={'IncidentNumber': str},
                    header=None, # bc missing in the csv
                    names=expected_columns, # to align with mob1
                    dayfirst=True)

    mob = pd.concat([mob1, mob2])
    mob.drop(columns=["BoroughName", "WardName"], inplace=True)

    # list of the columns
    datetime_cols= ['DateAndTimeMobilised',
                    'DateAndTimeMobile',
                    'DateAndTimeArrived',
                    'DateAndTimeLeft',
                    'DateAndTimeReturned']
    # convert
    mob[datetime_cols] = mob[datetime_cols].apply(lambda col: pd.to_datetime(col, dayfirst=True, errors='coerce'))

    # Load incident data:
    incident = pd.read_csv(data_path + 'LFB Incident data from 2018 onwards.csv', header=None)
    metadata = pd.read_excel(data_path + 'Metadata.xlsx')

    # use the metadata to set the column names
    new_column_names = metadata.iloc[:, 0].tolist()
    incident.columns = new_column_names
    # Drop the first row since it was sample data
    incident = incident.iloc[1:].reset_index(drop=True)

    # # Convert 'IncidentNumber' to string before finding min/max if it's not already
    # print("mob IncidentNumber range:", mob['IncidentNumber'].astype(str).min(), "to", mob['IncidentNumber'].astype(str).max())
    # print("incident IncidentNumber range:", incident['IncidentNumber'].astype(str).min(), "to", incident['IncidentNumber'].astype(str).max())

    # mob has many rows per incident (e.g. multiple pumps)
    mob_first_pump = mob[mob['PumpOrder'] == 1]
    print(f"Number of rows in mob_first_pump: {mob_first_pump.shape[0]}")
    
    
    
    ## Merge on the three keys: 
    # combine all of the data but only keep rows with common characteristics -> inner
    df = pd.merge(mob_first_pump, incident, on=['IncidentNumber', 'CalYear', 'HourOfCall'], how='inner')


    stations = json.load(open(data_misc + 'stations_complete.json', 'r'))['LFB_STATIONS'] 
    postcodes = json.load(open(data_misc + 'postcodes_complete.json', 'r'))
    sample_df = pd.read_csv(data_misc + 'incident_coords_dists_mid.csv') # or mid

    df=get_distance_estimates(df, stations, postcodes, sample_df)

    #-----FEATURE ENGINEERING------
    ## considering data only from incl. 2021
    df = df[df['CalYear'] >= START_YEAR].reset_index(drop=True)

    # sanity check
    min_year = int(df['CalYear'].min())
    max_year = int(df['CalYear'].max())
    print(f"CalYear range: {min_year} to {max_year}")

    #df.to_csv(processed_data_path + 'df_1stPumpOnly.csv', index=False)
    print(f"Number of rows after merging: {df.shape[0]}")
    print(f"Number of unique incidents after merging: {df['IncidentNumber'].nunique()}")
    #print(df.head(3))
    #print('Data saved to', processed_data_path + 'df_1stPumpOnly.csv')

    # 1. Drop columns where all values are NaN
    df = df.dropna(axis=1, how="all")
    # 2. Drop columns with more than small ammount of missing values
    df = df.dropna(subset=[
    "DeployedFromStation_Code",
    "DeployedFromLocation",
    "NumCalls",
    "FirstPumpArriving_AttendanceTime",
    "FirstPumpArriving_DeployedFromStation",
    "TurnoutTimeSeconds",
    #"TravelTimeSeconds",
    "AttendanceTimeSeconds"])

    # 3. Drop columns that are not useful for prediction (see list below)
    columns_to_drop = [
    "ResourceMobilisationId",  # Unique ID per mobilisation record → redundant
    "PerformanceReporting",    # Admin/flag for reporting, not related to response time
    "IncGeo_BoroughName",      # Borough name is categorical but very high cardinality + redundant if better geo features used
    "PumpCount",               # Number of pumps dispatched → outcome of mobilisation (leakage)
    "PumpMinutesRounded",      # Duration measure → derived from response (leakage)
    #"NumCalls",                # Number of calls made → post-incident info, not known before response
    "DelayCodeId",             # Reason for delay assigned after → leakage of target variable
    "FRS",                     # Fire & Rescue Service label, redundant (all rows = London)
    "Postcode_full",           # 46.545750% Missing values
    "UPRN",                    # Unique Property Reference Number → identifier, no generalisation
    "USRN",                    # Unique Street Reference Number → identifier, too granular
    "IncGeo_WardCode",         # Ward code → high cardinality, administrative, not generalisable
    "IncGeo_WardName",         # Old ward name → categorical with too many unique values
    "IncGeo_WardNameNew",      # New ward name → same as above, redundant with old name
    "Easting_m",               # 46.545750% Missing values
    "Northing_m",              # 46.545750% Missing values
    "Easting_rounded",         # Rounded coordinate → still redundant
    "Northing_rounded",        # Same as above
    "Latitude",                # 46.545750% Missing values
    "Longitude"                # 46.545750% Missing values
    ]
    df.drop(columns=columns_to_drop, inplace=True)

    # Create binary flag: 1 if SpecialServiceType is present, 0 if missing
    # -> keeps the signal that a special service was requested, without high-cardinality text labels
    df["SpecialService_Binary"] = df["SpecialServiceType"].notna().astype(int)

    # # Create binary flag: 1 if a second pump was deployed, 0 if not
    # # -> preserves info about multi-pump mobilisation, avoids sparse station name field
    # df["SecondPump_Binary"] = df["SecondPumpArriving_DeployedFromStation"].notna().astype(int)
    # However We even don't need "SecondPump_Binary" column since this happens only after the first pump arrived.
    # and
    # "DelayCode_Description" --> So much Null values
    # "IncidentStationGround" -->
    # Text-based IDs: Names like "Soho" or "Paddington" are just labels, not numerical distances.
    # - Redundant: Deployment location info is already captured in other fields
    #   (e.g., DeployedFromStation_Code, DeployedFromLocation, TravelTimeSeconds).

    df.drop(columns=["SpecialServiceType", "SecondPumpArriving_AttendanceTime",
        "SecondPumpArriving_DeployedFromStation", "DelayCode_Description"],inplace=True )#,"IncidentStationGround"], inplace=True ) 
          # drop original text columns after encoding

    # Date time features

    # Combine DateOfCall and TimeOfCall into a datetime
    try:
        df["DateOfCall_dt"] = pd.to_datetime(df["DateOfCall"] + " " + df["TimeOfCall"])
    except Exception as e:
        print(f"Error parsing datetime: {e}")
    # Extract Month and Day
    df["MonthOfCall"] = df["DateOfCall_dt"].dt.month
    df["DayOfCall"] = df["DateOfCall_dt"].dt.day
    df["WeekdayOfCall"] = df["DateOfCall_dt"].dt.dayofweek
    # Drop old columns
    df = df.drop(columns=["DateOfCall", "TimeOfCall"])

    
    uk_holidays = holidays.UK(years=range(int(df["CalYear"].min()), int(df["CalYear"].max()) + 1))
    df["IsUKHoliday"] = df["DateOfCall_dt"].dt.date.apply(lambda x: 1 if x in uk_holidays else 0)
    #df = df.drop(columns=["DateOfCall_dt"])

    print(df.shape)
    df.dropna(axis=1, how='all', inplace=True)
    df.dropna(axis=0, how='all', inplace=True)
    print(df.shape)

    #Additional cleaning steps could be added here as needed
    columns_to_drop = [
        "DateAndTimeMobilised",     # has 61.532597% Null values
        "DateAndTimeMobile",        # has 61.532597% Null values
        "DateAndTimeArrived",       # has 61.532597% Null values
        "DateAndTimeLeft",          # has 61.532597% Null values
        #"Unnamed: 0",               # Auto-generated index from CSV → redundant
        "DeployedFromStation_Name", # Station name is high-cardinality text; better to use numeric features like distance or station code
        "PlusCode_Code",            # PlusCode identifier → location info already captured by deployment location
        "PlusCode_Description",     # Text description of PlusCode → high-cardinality, sparse, not predictive
        "AddressQualifier",         # not directly useful for response time modelling
        "ProperCase",               # Text formatting column → irrelevant for prediction
        "Notional Cost (£)",        # Financial/administrative info → unrelated to response time
        "FirstPumpArriving_AttendanceTime",  # Redundant with AttendanceTimeSeconds
        "PumpOrder",                # only one value 1
        "PropertyType",             #  too descriptive, we have PropertyCategory  instead
        "IncidentGroup",            # incident group - known after the first pump arrived, not necessary for predicting the response time
        "StopCodeDescription",      # same as above
        "SpecialService_Binary"     # same, not available before the fire brigade arrival
    ]

    df.drop(columns=columns_to_drop, inplace=True)
     # drop rows where DeployedFromLocation is NaN
    df.dropna(subset=["DeployedFromLocation"], inplace=True)

    df["RushHourFlag"] = df.apply(lambda row: 1 if (row["WeekdayOfCall"] < 5) and ((7 <= row["HourOfCall"] <= 9)
                                                                                    or (16 <= row["HourOfCall"] <= 19)) 
                                                else 0, axis=1)
    
    # Check if TurnoutTimeSeconds + TravelTimeSeconds equals AttendanceTimeSeconds
    df["CheckTime"] = df["TurnoutTimeSeconds"] + df["TravelTimeSeconds"]
    # Count how many rows match exactly
    matching_rows = (df["CheckTime"] == df["AttendanceTimeSeconds"]).sum()
    total_rows = len(df)
    print(f"Rows where 'TurnoutTimeSeconds' + 'TravelTimeSeconds'  sum matches AttendanceTimeSeconds: {matching_rows} / {total_rows}")
    print(f"Percentage: {matching_rows / total_rows * 100:.2f}%")
    df.drop(columns=["CheckTime", "TurnoutTimeSeconds"], inplace=True) # redundant now

    df.sort_values(by="DateOfCall_dt", inplace=True)
    is_sorted = df["DateOfCall_dt"].is_monotonic_increasing
    print(f"Is df sorted by DateOfCall_dt (ascending)? {is_sorted}")

    # save to csv( X newest rows, i.e. last rows)
    output_path = processed_data_path + f'df_cleaned_from_{str(START_YEAR)}.csv'
    row_nums = 400000
    df.tail(row_nums).to_csv(output_path, index=False)
    

    # Create the sql directory if it doesn't exist
    os.makedirs(sql_path, exist_ok=True)
    # save to sql
    db_filename = sql_path + f'df_cleaned_from_{START_YEAR}.db'
    conn = sqlite3.connect(db_filename)
    
    df.tail(row_nums).to_sql(
        name='df_cleaned',
        con=conn,
        if_exists='replace',
        index=False
    )
    
    conn.close()
    
    print(f"""
    Data (newest {row_nums} rows) saved to:
    - CSV: {processed_data_path}df_cleaned_from_{START_YEAR}.csv
    - SQL: {db_filename}
    """)
    


    
    # ---- TRAIN/TEST SPLITTING ----
    
    # delete old test/train files
    for file_path in glob.glob(os.path.join(processed_data_path, "train*_from_*.csv")):
        os.remove(file_path)
    for file_path in glob.glob(os.path.join(processed_data_path, "test*_from_*.csv")):
        os.remove(file_path)
    
    print(f"Deleted old train/test files in: {processed_data_path}")

    ## create new test/train files
    def chronological_split(dataframe, train_ratio):
        total_len = len(dataframe)
        train_len = int(total_len * train_ratio)
        train_df = dataframe.iloc[:train_len].copy()
        test_df = dataframe.iloc[train_len:].copy()
        return train_df, test_df
    
    # random train ratio between 0.6 and 0.9 (e.g. 60% to 90%)
    train_ratio = round(random.uniform(0.6, 0.9), 2)
    test_ratio = round(1 - train_ratio, 2)
    
    # convert ratios to percentage integers for filenames
    train_pct = int(train_ratio * 100)
    test_pct = int(test_ratio * 100)
    
    # split
    train_df, test_df = chronological_split(df, train_ratio=train_ratio)
    
    # save to CSV
    train_filename = f"train_{train_pct}_from_{START_YEAR}.csv"
    test_filename = f"test_{test_pct}_from_{START_YEAR}.csv"
    
    train_df.to_csv(processed_data_path + train_filename, index=False)
    test_df.to_csv(processed_data_path + test_filename, index=False)
    
    # print confirmation
    print(f"Saved randomised train/test split ({train_pct}/{test_pct}) to CSV under {processed_data_path}")


if __name__ == "__main__":
    main(START_YEAR)
