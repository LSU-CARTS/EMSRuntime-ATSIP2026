
import matplotlib.pyplot as plt
from runtime_ETL import runtime_etl
from runtime_funcs import foi_func, gradient_histogram

filepath = '2024-2025 EMS Matched with Crash Data (Lat-Long).csv'
td_cols = ['notification_to_scene', 'notification_to_patient', 'notification_to_hospital', 'scene_to_hospital']

df = runtime_etl(filepath=filepath, td_cols=td_cols)


# Field of Interest
foi = 'SingleVehicle'
vals_to_remove = ['UNK']
df, foi_values = foi_func(df,foi,vals_to_remove)

do_gradient = False

for col in td_cols:
    colors = ["blue", "orange", "red", "green", "purple"]
    ncol = 0
    # Plot overlapping histograms
    for f in foi_values:

        data = df[(df[foi] == f) & (~df[col].isna())]
        if do_gradient:
            # Plot a histogram with color gradient based on severity
            gradient_histogram(data[col], data['SeverityScore'], bins=25)
            plt.legend(fontsize='x-small')
            plt.title(col)
            plt.show()
            continue
        else:
            plt.hist(data[col], bins=50, alpha=1/len(foi_values), label=f)
            # Plot mean of each histogram
            plt.axvline(data[col].mean(),
                        color=colors[ncol],
                        linestyle='dashed', label=f'{f} Avg')
            ncol += 1

    plt.legend(fontsize='x-small')
    plt.title(col)
    plt.xlabel('Time (minutes)')
    plt.show()