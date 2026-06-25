from runtime_ETL import runtime_etl
from runtime_funcs import (basic_stats, time_models, sev_models, format_ordered_model_results,
                           numerical_marginal_effect, result_write, ordered_marginal_effects_table)
from numpy import linspace

filepath = '2024-2025 EMS Matched with Crash Data (Lat-Long).csv'
td_cols = ['notification_to_scene', 'notification_to_patient', 'notification_to_hospital', 'scene_to_hospital']

df = runtime_etl(filepath=filepath, td_cols=td_cols)


# get distribution of td columns
for col in td_cols:
    # Print basic stats of each timedelta column
    basic_stats(df,col)

    do_time_models = True
    if do_time_models:
        # Choose predictors and reference/baseline values for those predictors
        preds = {
            'RuralUrban':'URBAN',
            'HourRange': '12 A.M. - 6 A.M.',
            'SingleVehicle': 'sv',
            'NonMotorist':'nm',
            'Weekend': 'we',
        }

        # Values from any of the selected predictors that you don't want considered.
        vals_to_remove = ['UNK']
        result, pm = time_models(df,col, preds, vals_to_remove)

        result_write([result.summary(), pm], col,time_models=do_time_models)


    # Predict Injury Status (ordinal) using time deltas
    do_sev_models = False
    if do_sev_models:
        # bit/bool fields will need actual values before using as predictors
        preds = {
            # 'RuralUrban': 'RURAL',
            # 'HourRange': '12 A.M. - 6 A.M.',
            'SingleVehicle': 'sv',
            'NonMotorist':'nm',
            # 'Weekend': 'we',
        }

        # Need a new argument about whether to do grouped severities or not.
        result, endog, exog = sev_models(df, col, preds, group_sev=False)

        f_result = format_ordered_model_results(result,col).to_string(index=False)

        marg_effects = ordered_marginal_effects_table(result,exog).to_string(index=False)

        print(f_result)
        print(marg_effects)

        result_write([f_result, marg_effects], col,sev_models=do_sev_models)









