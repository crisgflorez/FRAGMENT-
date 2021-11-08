from read_hdf5_fidas import read_hdf5_fidas, read_hdf5_promo
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.ticker import AutoMinorLocator
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error
import pandas as pd
import math
import datetime
from datetime import datetime
from datetime import timedelta
from Open_netcdf_files import open_psd_level2_netcdf
from plots_PSD import plot_total_nb_15min1h2h, plot_PSD_together_upper_lower
from calculations_PSD import PSD_in_mass, PSD_mean


#For calculating lambdas we use 15min average concentrations from 2019-10-01 10:00:00':'2019-10-02 08:02:00'
#Take into account that this 15min average comes from the original 2min resolution data.
#In fidas 1_original data we removed the peaks at 15:35h, 15:37, 15:39 and 15:43h on 1/10/2019 and at 07:59:50h on 2/10/2019.
#In Fidas2 we removed the peaks at 15:36h, 15:38, 15:40 and 15:42h on 1/10/2019 and at 08:00:12h on 2/10/2019.

##Fidas1 15min calibration day
path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_fidas1_15avg_20191001_101500_filtered.nc'
psd_fidas1_avg15, diameters = open_psd_level2_netcdf(path)
psd_fidas1_avg15 = psd_fidas1_avg15.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

##Fidas2 15min avg calibration day
path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_fidas2_15avg_20191001_101500_filtered.nc'
psd_fidas2_avg15, diameters = open_psd_level2_netcdf(path)
psd_fidas2_avg15 = psd_fidas2_avg15.replace(-9999, np.nan)  # This is to replace all the -9999 by nans


###We aggregate by two the intervals
def aggregation_intervals(psd_dataframe_upper, psd_dataframe_lower, diameters):
    psd_dataframe_upper_aggregate = pd.DataFrame()
    psd_dataframe_lower_aggregate = pd.DataFrame()
    diameters_aggregate_min = []
    diameters_aggregate_max = []
    for idx, i in enumerate(range(0, psd_dataframe_upper.shape[1], 2)):
        psd_dataframe_upper_aggregate[idx] = (psd_dataframe_upper.iloc[:, i:i + 2]).sum(axis=1, min_count=2)
        psd_dataframe_lower_aggregate[idx] = (psd_dataframe_lower.iloc[:, i:i + 2]).sum(axis=1, min_count=2)
        diameters_aggregate_min.append(diameters.iloc[i, 0])
        diameters_aggregate_max.append(diameters.iloc[i + 1, 2])

    diameters = pd.DataFrame({'diam_min': diameters_aggregate_min, 'diam_max': diameters_aggregate_max})
    # We calculate mean_diameter for each interval
    diameters['diam_mean'] = diameters.diam_min + ((diameters.diam_max - diameters.diam_min) / 2)
    return psd_dataframe_upper_aggregate, psd_dataframe_lower_aggregate, diameters

psd_fidas1_avg15_aggregate, psd_fidas2_avg15_aggregate, diameters_aggreg=aggregation_intervals(psd_fidas1_avg15,psd_fidas2_avg15, diameters)

def lambda_corr_calc(psd_fidas1_avg15,psd_fidas2_avg15,diameters):
    correlations = []
    lambdas = []  # lambda=Concentration_fidas1/Concentration_fidas2
    # we calculate lambda from a linear regression y=m*x+n where n=0
    # where y=Concentration_fidas1  x=Concentration_fidas2  n=0
    for i in range(0, len(diameters)):
        # We delete nan values because if not we can't apply linear regression
        model = LinearRegression(fit_intercept=False).fit(
            np.array(psd_fidas2_avg15.iloc[:, i].dropna()).reshape((-1, 1)),
            np.array(psd_fidas1_avg15.iloc[:, i].dropna()))  # fit_intercept=False sets the y-intercept to 0
        slope = (model.coef_).item()  # slope
        intercept = model.intercept_  # intercept
        lambdas.append(slope)

        corr, _ = pearsonr(psd_fidas2_avg15.iloc[:, i].dropna(), psd_fidas1_avg15.iloc[:, i].dropna())
        correlations.append(corr)
        # Predicted y using the model
        y_pred = model.predict(np.array(psd_fidas2_avg15.iloc[:, i].dropna()).reshape(-1, 1))
        mean_squared_error(np.array(psd_fidas1_avg15.iloc[:, i].dropna()), y_pred)
        # plot regression line
        plt.figure()
        plt.scatter(psd_fidas2_avg15.iloc[:, i], psd_fidas1_avg15.iloc[:, i], label=diameters.diam_mean[i])
        plt.scatter(np.array(psd_fidas2_avg15.iloc[:,i].dropna()),np.array(psd_fidas1_avg15.iloc[:,i].dropna()))
        plt.plot(np.array(psd_fidas2_avg15.iloc[:,i].dropna()), slope * np.array(psd_fidas2_avg15.iloc[:,i].dropna()) + intercept, color='black', linewidth=2)
        plt.text(np.array(psd_fidas2_avg15.iloc[:,i].min()),np.array(psd_fidas2_avg15.iloc[:,i].max()), 'y={:.2f}*x+{:.2f}  R={:.2f}'.format(slope, intercept, corr), color='brown', fontweight='bold',
                 size=20)
        plt.gca().yaxis.set_minor_locator(AutoMinorLocator())
        plt.gca().xaxis.set_minor_locator(AutoMinorLocator())
        plt.rc('ytick', labelsize=20)
        plt.rc('xtick', labelsize=20)
        plt.grid(b=True, which='major', color='k', linestyle='-')
        plt.grid(b=True, which='minor', color='grey', linestyle='--')
        plt.ylabel('Cn_fidas1', fontsize=25)
        plt.xlabel('Cn_fidas2', fontsize=25)
        plt.legend(framealpha=0.4,fontsize=20, title='Mean_diam (μm)')
        #plt.loglog()
        plt.tight_layout()
        plt.xlim(0)
        plt.ylim(0)

    lambdas_new = [np.nan if x == 0 else x for x in lambdas]  # we change 0 by nans
    correlations_new = [np.nan if x == 0 else x for x in correlations]  # we change 0 by nans

    return lambdas_new, correlations_new
lambdas_new, correlations_new=lambda_corr_calc(psd_fidas1_avg15_aggregate,psd_fidas2_avg15_aggregate,diameters_aggreg)
lambdas, correlations=lambda_corr_calc(psd_fidas1_avg15,psd_fidas2_avg15,diameters)
plt.figure()
plt.plot(diameters_aggreg.diam_mean,lambdas_new,'.-',label='lamda_agregated_int=Fidas1/Fidas2 15min avg 1/10/2019 10UTC- 2/10/2019 8UTC')
plt.plot(diameters.diam_mean,lambdas,'.-',label='lamda=Fidas1/Fidas2 15min avg 1/10/2019 10UTC- 2/10/2019 8UTC')
plt.legend()
plt.ylabel('Lamda')
plt.xlabel('Mean_diameter')
plt.grid()

plt.figure()
plt.plot(diameters_aggreg.diam_mean,correlations_new,'.-',label='Pearson_corr_aggreg_int 15min avg 1/10/2019 10UTC- 2/10/2019 8UTC')
plt.plot(diameters.diam_mean,correlations,'.-',label='Pearson_corr 15min avg 1/10/2019 10UTC- 2/10/2019 8UTC')
plt.legend()
plt.ylabel('R_pearson')
plt.xlabel('Mean_diameter')
plt.grid()