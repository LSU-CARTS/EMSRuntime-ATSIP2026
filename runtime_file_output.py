from runtime_ETL import runtime_etl

# Make sure dates are saved in %m/%d/%y %H:%M format
filepath = '2024-2025 EMS Matched with Crash Data (Lat-Long).csv'
td_cols = ['notification_to_scene', 'notification_to_patient', 'notification_to_hospital', 'scene_to_hospital']

df = runtime_etl(filepath=filepath, td_cols=td_cols)

df.to_csv('EMS_Runtimes_w_lat-long.csv', index=False)

