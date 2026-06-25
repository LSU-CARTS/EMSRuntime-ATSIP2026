import pandas as pd
import numpy as np




def runtime_etl(filepath, td_cols):

    dt_col_names = ['notification_time', 'arrive_on_scene_time', 'arrive_at_patient_time', 'left_scene_time', 'arrive_at_destination_time']
    dtype_specs = {'HourRange': 'object', 'HourDescription': 'object'}

    df = pd.read_csv(filepath,
                     dtype=dtype_specs,
                     parse_dates=dt_col_names,
                     date_format='%m/%d/%y %H:%M',
                     low_memory=False)


    # ===== DATA CLEANING =====
    df.drop(df.index[df['CrashSeverity'] == 'Unknown'], inplace=True)
    df.drop(df.index[df['InjuryStatus'] == '(?) Unknown Injury'], inplace=True)
    df.replace({'PersonType':'Other cyclist'},'Bicyclist',inplace=True)
    df.replace({'PersonType':'Other pedestrian on personal conveyance'},'Pedestrian', inplace=True)
    df['PersonType'] = df['PersonType'].str.capitalize()
    df = df[~df['RuralUrban'].isin(['UNK'])]

    # df = df[df['PatientDisposition'] == 'Patient Treated, Transported by this EMS Unit']

    # ===== ADD CALCULATED COLUMNS =====
    # Severity Score
    sev_score_dict = {'(O) No Apparent Injury':1,
            '(C) Possible Injury':5,
            '(B) Suspected Minor Injury':10,
            '(A) Suspected Serious Injury':15,
            '(K) Fatal Injury':25}

    df['SeverityScore'] = df['InjuryStatus'].map(sev_score_dict)

    # Fatal Injury Binary
    df['fatal_inj'] = df['InjuryStatus'].case_when(caselist=[
        (df['InjuryStatus'] == '(K) Fatal Injury',1),
        (df['InjuryStatus'] != '(K) Fatal Injury',0)
    ])

    df['Weekend'] = df['DayofWeek'].case_when(caselist=[
        (df['DayofWeek'].isin(['SUNDAY','SATURDAY']), 'we'),
        (~df['DayofWeek'].isin(['SUNDAY','SATURDAY']), 'wd')
    ])

    df['SingleVehicle'] = df['SingleVehicle'].replace({0: 'no_sv', 1: 'sv'})

    df['NonMotorist'] = df['NonMotorist'].replace({0: 'no_nm', 1: 'nm'})

    # calculate time differences and convert them to only minutes
    df['notification_to_scene'] = (df['arrive_on_scene_time'] - df['notification_time'])/ np.timedelta64(1,'m')
    df['notification_to_patient'] = (df['arrive_at_patient_time'] - df['notification_time'])/ np.timedelta64(1,'m')
    df['notification_to_hospital'] = (df['arrive_at_destination_time'] - df['notification_time'])/ np.timedelta64(1,'m')
    df['scene_to_hospital'] = (df['arrive_at_destination_time'] - df['left_scene_time'])/ np.timedelta64(1,'m')



    # Drop records with obviously incorrect timedeltas (negative, >=120)
    for col in td_cols:
        mask = df[(df[col] <= 0) | (df[col] >= 120)].index
        print(len(mask), ' out of ', len(df), f' records removed from {col}.')
        df = df.drop(index = mask)

    # Drop EMS Air from consideration for now
    df = df.drop(index = df[df['MedicalTransportationType'] == 'EMS AIR'].index)

    return df


