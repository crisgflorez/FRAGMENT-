from read_hdf5_fidas import read_hdf5_fidas, read_hdf5_promo
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.ticker import AutoMinorLocator
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr
import pandas as pd
import math
import datetime
from datetime import datetime
from datetime import timedelta
from Open_netcdf_files import open_psd_level2_netcdf
from plots_PSD import plot_total_nb_15min1h2h, plot_PSD_together_upper_lower
from calculations_PSD import PSD_in_mass, PSD_mean
import copy

def lamda_and_random_dev_calc(limit_lambda):
    #If limit_lamda==True we limit lambda to the maximum value obtained for the bins with R^2>0.95

    ##Fidas1 15min calibration day
    path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_fidas1_15avg_20191001_101500_filtered.nc'
    psd_fidas1_avg15, diameters = open_psd_level2_netcdf(path)
    psd_fidas1_avg15 = psd_fidas1_avg15.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

    ##Fidas2 15min avg calibration day
    path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_fidas2_15avg_20191001_101500_filtered.nc'
    psd_fidas2_avg15, diameters = open_psd_level2_netcdf(path)
    psd_fidas2_avg15 = psd_fidas2_avg15.replace(-9999, np.nan)  # This is to replace all the -9999 by nans


    #We eliminate bins below 0.20 because all values are zero and above 19.109 micras
    psd_fidas1_avg15 = psd_fidas1_avg15.iloc[:, 10:73]
    psd_fidas1_avg15= psd_fidas1_avg15.T.reset_index(drop=True).T
    psd_fidas2_avg15 = psd_fidas2_avg15.iloc[:, 10:73]
    psd_fidas2_avg15 = psd_fidas2_avg15.T.reset_index(drop=True).T
    diameters = diameters[10:73].reset_index(drop=True)


    ###We aggregate by two or three the intervals once the PSD has been transformed to mass
    def aggregation_intervals(psd_fidas1_avg15, psd_fidas2_avg15,
                              diameters, nb_group_int, last_col):
        psd_fidas1_avg15_aggregate = pd.DataFrame()
        psd_fidas2_avg15_aggregate = pd.DataFrame()
        diameters_aggregate_min = []
        diameters_aggregate_max = []
        if last_col == True:
            psd_fidas1_avg15 = psd_fidas1_avg15.iloc[:, :-1]  # To not use last column that contains Cn
            psd_fidas2_avg15 = psd_fidas2_avg15.iloc[:, :-1]
        for idx, i in enumerate(range(0, psd_fidas1_avg15.shape[1], nb_group_int)):
            psd_fidas1_avg15_aggregate[idx] = (psd_fidas1_avg15.iloc[:, i:i + nb_group_int]).sum(axis=1, min_count=1)
            psd_fidas2_avg15_aggregate[idx] = (psd_fidas2_avg15.iloc[:, i:i + nb_group_int]).sum(axis=1, min_count=1)

            diameters_aggregate_min.append(diameters.diam_min[i])
            if nb_group_int == 4 and i == 60:
                diameters_aggregate_max.append(diameters.diam_max[i + nb_group_int - 2])
            else:
                diameters_aggregate_max.append(diameters.diam_max[i + nb_group_int - 1])

        diameters = pd.DataFrame({'diam_min': diameters_aggregate_min, 'diam_max': diameters_aggregate_max})
        # We calculate mean_diameter for each interval
        # diameters['diam_mean'] = diameters.diam_min + ((diameters.diam_max - diameters.diam_min) / 2)
        diameters['diam_mean'] = np.sqrt(diameters.diam_min * diameters.diam_max)
        return psd_fidas1_avg15_aggregate, psd_fidas2_avg15_aggregate, diameters

    psd_fidas1_avg15, psd_fidas2_avg15, diameters=aggregation_intervals(psd_fidas1_avg15, psd_fidas2_avg15,
                              diameters, nb_group_int=4, last_col=False)
    # We transform psd from number to mass in micrograms/m³
    psd_fidas1_avg15['Cn'] = psd_fidas1_avg15.iloc[:, 0:(psd_fidas1_avg15.shape[1])].sum(axis=1, min_count=1)
    psd_fidas1_avg15 = psd_fidas1_avg15 * pow(10, 6)  # we transform Particles/cm³ to Particles/m³

    psd_fidas2_avg15['Cn'] = psd_fidas2_avg15.iloc[:, 0:(psd_fidas2_avg15.shape[1])].sum(axis=1, min_count=1)
    psd_fidas2_avg15 = psd_fidas2_avg15 * pow(10, 6)  # we transform Particles/cm³ to Particles/m³


    def lambda_corr_calc(psd_fidas1_avg15,psd_fidas2_avg15,diameters,plots):
        #if plots==True we display the plots
        correlations = []
        lambdas = []  # lambda=Concentration_fidas2/Concentration_fidas1
        # we calculate lambda from a linear regression y=m*x+n where n=0
        # where y=Concentration_fidas2  x=Concentration_fidas1  n=0
        for i in range(0, len(diameters)):
            # We delete nan values because if not we can't apply linear regression
            model = LinearRegression(fit_intercept=False).fit(
                np.array(psd_fidas1_avg15.iloc[:, i].dropna()).reshape((-1, 1)),
                np.array(psd_fidas2_avg15.iloc[:, i].dropna()))  # fit_intercept=False sets the y-intercept to 0
            slope = (model.coef_).item()  # slope
            intercept = model.intercept_  # intercept
            lambdas.append(slope)

            corr, _ = pearsonr(psd_fidas2_avg15.iloc[:, i].dropna(), psd_fidas1_avg15.iloc[:, i].dropna())
            correlations.append(corr)
            # Predicted y using the model
            y_pred = model.predict(np.array(psd_fidas1_avg15.iloc[:, i].dropna()).reshape(-1, 1))
            mean_squared_error(np.array(psd_fidas2_avg15.iloc[:, i].dropna()), y_pred)
            # plot regression line
            if plots==True:
                plt.figure()
                plt.scatter(psd_fidas1_avg15.iloc[:, i], psd_fidas2_avg15.iloc[:, i], label=diameters.diam_mean[i])
                plt.scatter(np.array(psd_fidas1_avg15.iloc[:,i].dropna()),np.array(psd_fidas2_avg15.iloc[:,i].dropna()))
                plt.plot(np.array(psd_fidas1_avg15.iloc[:,i].dropna()), slope * np.array(psd_fidas1_avg15.iloc[:,i].dropna()) + intercept, color='black', linewidth=2)
                plt.text(np.array(psd_fidas1_avg15.iloc[:,i].min()),np.array(psd_fidas1_avg15.iloc[:,i].max()), 'y={:.2f}*x+{:.2f}  R={:.2f}'.format(slope, intercept, corr), color='brown', fontweight='bold',
                         size=20)
                plt.gca().yaxis.set_minor_locator(AutoMinorLocator())
                plt.gca().xaxis.set_minor_locator(AutoMinorLocator())
                plt.rc('ytick', labelsize=20)
                plt.rc('xtick', labelsize=20)
                plt.grid(b=True, which='major', color='k', linestyle='-')
                plt.grid(b=True, which='minor', color='grey', linestyle='--')
                plt.ylabel('Cn_fidas2', fontsize=25)
                plt.xlabel('Cn_fidas1', fontsize=25)
                plt.legend(framealpha=0.4,fontsize=20, title='Mean_diam (μm)')
                #plt.loglog()
                plt.tight_layout()
                plt.xlim(0)
                plt.ylim(0)

        lambdas_new = [np.nan if x == 0 else x for x in lambdas]  # we change 0 by nans
        correlations_new = [np.nan if x == 0 else x for x in correlations]  # we change 0 by nans

        return lambdas_new, correlations_new
    lambdas_new, correlations_new=lambda_corr_calc(psd_fidas1_avg15,psd_fidas2_avg15,diameters,plots=False)


    ###Step 2
    #We correct upper fidas data during the intercomparison period using lamda=F2_lower/F1_upper.
    #We have two options now:
    #1) limiting lambda to the maximum value obtained for the bins with R^2>0.95
    #2) not limiting

    def std_random_dev(psd_fidas1_avg15,lambdas_ne,diameters,limit_lambda):
        lambdas_new=copy.deepcopy(lambdas_ne)
        if limit_lambda==True:
            #Only the last two bins show R²<0.95
            #Excluding the last two bins the highest value of abs(lambda-1)=0.07094051
            #therefore if we want to limit lambda to the maximum value obtained for the bins with R^2>0.95
            #We will consider a lambda of 1.07094051 for last two bins
            lambdas_new[-2]=1.07094051
            lambdas_new[-1] =1.07094051

        plt.figure()
        plt.plot(diameters.diam_mean, lambdas_new, '.-',
                 label='lamda=Fidas2/Fidas1 15min avg 1/10/2019 10UTC- 2/10/2019 8UTC')
        # plt.plot(diameters.diam_mean,lambdas,'.-',label='lamda=Fidas1/Fidas2 15min avg 1/10/2019 10UTC- 2/10/2019 8UTC')
        plt.legend()
        plt.ylabel('Lamda',fontsize=15)
        plt.xlabel('Mean_diameter',fontsize=15)
        plt.grid()

        psd_fidas1_avg15_corrected=psd_fidas1_avg15.iloc[:,:-1]*lambdas_new
        #psd_fidas1_avg15_mass_corrected=psd_fidas1_avg15_mass.iloc[:,:-1]*lambdas_new

        lambda_recalculated_timestep=pd.DataFrame()
        for i in range(psd_fidas1_avg15_corrected.shape[1]):
            lambda_recalculated_timestep[i]=np.array(psd_fidas2_avg15.iloc[:,i])/np.array(psd_fidas1_avg15_corrected.iloc[:,i])

        lambda_recalculated_timestep_minus1=lambda_recalculated_timestep-1
        lambda_recalculated_std=lambda_recalculated_timestep_minus1.std(axis=0)

        plt.figure()
        plt.plot(diameters.diam_mean, lambda_recalculated_std, '.-',
                 label='Std random dev for each bin')
        # plt.plot(diameters.diam_mean,lambdas,'.-',label='lamda=Fidas1/Fidas2 15min avg 1/10/2019 10UTC- 2/10/2019 8UTC')
        plt.legend()
        plt.ylabel('Std random dev for each bin',fontsize=15)
        plt.xlabel('Mean_diameter',fontsize=15)
        plt.grid()
        return lambda_recalculated_std,lambdas_new

    lambda_recalculated_std,lambdas_new=std_random_dev(psd_fidas1_avg15, lambdas_new, diameters, limit_lambda)

    return lambdas_new,lambda_recalculated_std

