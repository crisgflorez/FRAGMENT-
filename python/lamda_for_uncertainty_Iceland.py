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
import statsmodels.api as sm
from Open_netcdf_files import open_netcdf_sylv,open_saltation_netcdf,open_psd_netcdf,open_psd_level2_netcdf, open_friction_vel_netcdf, open_datalogger_netcdf, open_any_netcdf
from wind_direction_mean_functions import wind_components, wind_direction, mean_sdir
from windrose_adapted import WindroseAxes, clean

path_folder = '/home/Earth/cgonzal6/Documents/Cristina/iceland/new_graphs/'
#Load Wind
common_path = '/esarchive/scratch/cgonzal6'
# We specify the frequency of the data (for instruments connected to datalogger 1 is always 1S) and the path where we have the netcdf files
Freq = '1S'
dat_nb = 1  # dat_nb=1 refers to datalogger1 and dat_nb=2 refers to datalogger2
##### WIND SPEED ######
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/2dsonics/wspd.nc'  # Path where it is the wind speed file
wspd = open_datalogger_netcdf(path, Freq, dat_nb)
wspd = wspd.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
##### WIND DIRECTION ######
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/2dsonics/sdir.nc'  # Path where it is the wind direction file
sdir = open_datalogger_netcdf(path, Freq, dat_nb)
sdir = sdir.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

################ 15 MIN AVG FOR FILES FROM DATALOGGER 1 #########################
# We do a 15-min average for wind speed
wspd_avg15min = wspd.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00

# We calculate the wind components for each height at 1s resolution
wind_comp_004 = wind_components(wspd.wspd004, sdir.sdir004)
wind_comp_008 = wind_components(wspd.wspd008, sdir.sdir008)
wind_comp_02 = wind_components(wspd.wspd02, sdir.sdir02)
wind_comp_05 = wind_components(wspd.wspd05, sdir.sdir05)
wind_comp_10 = wind_components(wspd.wspd10, sdir.sdir10)
wind_comp = pd.concat([wind_comp_004, wind_comp_008, wind_comp_02, wind_comp_05, wind_comp_10], axis=1)
wind_comp.columns = ['U_004', 'V_004', 'U_008', 'V_008', 'U_02', 'V_02', 'U_05', 'V_05', 'U_10', 'V_10']
del wind_comp_02, wind_comp_008, wind_comp_004, wind_comp_10, wind_comp_05
sdir_avg15min = mean_sdir(wind_comp)  # We calculate 15min avg wind direction of 2 sonics

#File after the flooding
path = '/home/Earth/cgonzal6/Documents/Cristina/iceland/datos_sylvain_islandia/stage_2023/ICELAND_20210825-000000_20210905-233000_15min.nc'
data_sylv_af = open_netcdf_sylv(path)
# Iterate through the dictionary and replace -9999 with np.nan in each DataFrame
for df_name, df in data_sylv_af.items():
    data_sylv_af[df_name] = df.replace(-999, np.nan)

data_sylv_af['dust_1_7m'][data_sylv_af['dust_1_7m'] < 0] = np.nan
welas1_7=data_sylv_af['dust_1_7m']
welas1_7['Cn'] = welas1_7.iloc[:, 0:(welas1_7.shape[1])].sum(axis=1,min_count=1)
welas1_7 = welas1_7 / pow(10, 6)  # we transform Particles/m³ to Particles/cm³
#diameters_welas=pd.DataFrame({'diam_mean':data_sylv_af['diameter'][0]})
common_path = '/esarchive/scratch/cgonzal6'
path_upper = common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190903_111500.nc'
psd_dataframe_upper_aux, diameters_morocco = open_psd_level2_netcdf(path_upper)
del psd_dataframe_upper_aux
diameters_morocco['diam_mean']=np.sqrt(diameters_morocco.diam_min*diameters_morocco.diam_max)
diameters_welas=diameters_morocco.iloc[9:64,:]
diameters_welas=diameters_welas.reset_index(drop=True)

##Fidas1 first period of intercomparison AFTER THE CAMPAIGN
path = '/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev1b/fidas1_upper/psd_fidas1_20210904_110000.nc'
psd_fidas1_04092021, diameters = open_psd_level2_netcdf(path)
diameters['diam_mean']=np.sqrt(diameters.diam_min*diameters.diam_max)
psd_fidas1_04092021 = psd_fidas1_04092021.replace(-9999, np.nan)
psd_fidas1_04092021['Cn'] = psd_fidas1_04092021.iloc[:, 0:(psd_fidas1_04092021.shape[1])].sum(axis=1,min_count=1)

##Fidas2 first period of intercomparison AFTER THE CAMPAIGN
path = '/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev1b/fidas2_lower/psd_fidas2_20210904_110000.nc'
psd_fidas2_04092021, diameters = open_psd_level2_netcdf(path)
diameters['diam_mean']=np.sqrt(diameters.diam_min*diameters.diam_max)
psd_fidas2_04092021 = psd_fidas2_04092021.replace(-9999, np.nan)
psd_fidas2_04092021['Cn'] = psd_fidas2_04092021.iloc[:, 0:(psd_fidas2_04092021.shape[1])].sum(axis=1,min_count=1)

#We select the common periods between both fidas
#psd_fidas1_04092021 = psd_fidas1_04092021.loc[psd_fidas2_04092021.index[0]:psd_fidas2_04092021.index[-1]]
#psd_fidas2_04092021 = psd_fidas2_04092021.loc[psd_fidas1_04092021.index[0]:psd_fidas1_04092021.index[-1]]

interval_of_study_start = '2021-09-04 11:00:00'
interval_of_study_end = '2021-09-04 17:29:59'
psd_fidas1_04092021 = psd_fidas1_04092021.loc[interval_of_study_start:interval_of_study_end]
psd_fidas2_04092021 = psd_fidas2_04092021.loc[interval_of_study_start:interval_of_study_end]

#I remove the periods where there are not valid data in one of both fidas
psd_fidas1_04092021.iloc[psd_fidas2_04092021.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
psd_fidas2_04092021.iloc[psd_fidas1_04092021.Cn.isna().to_numpy().nonzero()[0], :] = np.nan

#Original data in #/cm³. We transfor them to micrograms/m³
psd_fidas1_04092021_mass = PSD_in_mass(psd_fidas1_04092021, diameters,type_mean_diam='log_mean') #in microgramos/m³
psd_fidas1_04092021 = psd_fidas1_04092021 * pow(10, 6)  # we transform Particles/cm³ to Particles/m³
psd_fidas2_04092021_mass = PSD_in_mass(psd_fidas2_04092021, diameters,type_mean_diam='log_mean') #in microgramos/m³
psd_fidas2_04092021 = psd_fidas2_04092021 * pow(10, 6)  # we transform Particles/cm³ to Particles/m³
welas1_7_mass=PSD_in_mass(welas1_7, diameters_welas,'')
welas1_7 = welas1_7 * pow(10, 6)  # we transform Particles/cm³ to Particles/m³

###We aggregate by four the intervals once the PSD has been transformed to mass
#there are 65 size bins but I have checked and the first one is not efficient so in any case we will have to delete it.
#For this reason I do not use it and I group the intervals four by four  starting in the bin 1
def aggregation_intervals(psd_fidas1_avg15, psd_fidas2_avg15,welas1_7,
                          diameters,diameters_welas, nb_group_int, last_col):
    psd_fidas1_avg15_aggregate = pd.DataFrame()
    psd_fidas2_avg15_aggregate = pd.DataFrame()
    welas1_7_aggregate = pd.DataFrame()
    diameters_aggregate_min = []
    diameters_aggregate_max = []
    diameters_aggregate_min_welas = []
    diameters_aggregate_max_welas = []
    if last_col == True:
        psd_fidas1_avg15 = psd_fidas1_avg15.iloc[:, :-1]  # To not use last column that contains Cn
        psd_fidas2_avg15 = psd_fidas2_avg15.iloc[:, :-1]
        welas1_7 = welas1_7.iloc[:, :-1]
    #Both in the fidas and in the welas we remove the first bin from the original size bin resolution
    #For the welas there are 55 bins and for the fidas 65
    #We remove the last bin of the welas in the original size bin resolution
    
    #In order to agree with the fidas integrated bins:
    #We remove the first bin of welas in original size bin
    #We integrate bins 1 and 2 together
    #From the third one we integrate 4 by 4
    #until bin 50
    # we integrate the last 3 bins together 47-50
    #we delete the last bin of welas in the original size bin resolution
    for idx, i in enumerate(range(1, psd_fidas1_avg15.shape[1], nb_group_int)):
        psd_fidas1_avg15_aggregate[idx] = (psd_fidas1_avg15.iloc[:, i:i + nb_group_int]).sum(axis=1, min_count=1)
        psd_fidas2_avg15_aggregate[idx] = (psd_fidas2_avg15.iloc[:, i:i + nb_group_int]).sum(axis=1, min_count=1)

        diameters_aggregate_min.append(diameters.diam_min[i])
        diameters_aggregate_max.append(diameters.diam_max[i + nb_group_int - 1])

    welas1_7_aggregate[0] = (welas1_7.iloc[:, 1:3]).sum(axis=1, min_count=1)
    diameters_aggregate_max_welas.append(diameters_welas.diam_max[2])
    diameters_aggregate_min_welas.append(diameters_welas.diam_min[1])
    for idx, i in enumerate(range(3, welas1_7.shape[1], nb_group_int)):
        diameters_aggregate_min_welas.append(diameters_welas.diam_min[i])
        if nb_group_int == 4 and i == 51:
            welas1_7_aggregate[idx+1] = (welas1_7.iloc[:, i:i + 3]).sum(axis=1, min_count=1)
            diameters_aggregate_max_welas.append(diameters_welas.diam_max[i+ nb_group_int - 2])
        else:
            welas1_7_aggregate[idx+1] = (welas1_7.iloc[:, i:i + nb_group_int]).sum(axis=1, min_count=1)
            diameters_aggregate_max_welas.append(diameters_welas.diam_max[i + nb_group_int - 1])

    diameters = pd.DataFrame({'diam_min': diameters_aggregate_min, 'diam_max': diameters_aggregate_max})
    diameters_welas = pd.DataFrame({'diam_min': diameters_aggregate_min_welas, 'diam_max': diameters_aggregate_max_welas})
    # We calculate mean_diameter for each interval
    # diameters['diam_mean'] = diameters.diam_min + ((diameters.diam_max - diameters.diam_min) / 2)
    diameters['diam_mean'] = np.sqrt(diameters.diam_min * diameters.diam_max)
    diameters_welas['diam_mean'] = np.sqrt(diameters_welas.diam_min * diameters_welas.diam_max)
    return psd_fidas1_avg15_aggregate, psd_fidas2_avg15_aggregate,welas1_7_aggregate, diameters, diameters_welas

aggreg_int = True
if aggreg_int == True:
    psd_fidas1_04092021, psd_fidas2_04092021,welas1_7, diameters_int, diameters_welas_int = aggregation_intervals(psd_fidas1_04092021, psd_fidas2_04092021,welas1_7,
                                                                              diameters,diameters_welas, nb_group_int=4, last_col=True)

    psd_fidas1_04092021_mass, psd_fidas2_04092021_mass,welas1_7_mass, diameters_int,diameters_welas_int= aggregation_intervals(psd_fidas1_04092021_mass,
                                                                                        psd_fidas2_04092021_mass,welas1_7_mass,
                                                                                        diameters,diameters_welas, nb_group_int=4,
                                                                                        last_col=True)
    # We calculate Cn and Cn_mass
    psd_fidas1_04092021['Cn'] = psd_fidas1_04092021.iloc[:, 0:(psd_fidas1_04092021.shape[1])].sum(axis=1, min_count=1)
    psd_fidas1_04092021_mass['Cn_mass'] = psd_fidas1_04092021_mass.iloc[:, 0:(psd_fidas1_04092021_mass.shape[1])].sum(axis=1,
                                                                                                             min_count=1)

    psd_fidas2_04092021['Cn'] = psd_fidas2_04092021.iloc[:, 0:(psd_fidas2_04092021.shape[1])].sum(axis=1, min_count=1)
    psd_fidas2_04092021_mass['Cn_mass'] = psd_fidas2_04092021_mass.iloc[:, 0:(psd_fidas2_04092021_mass.shape[1])].sum(axis=1,
                                                                                                             min_count=1)
    welas1_7['Cn'] = welas1_7.iloc[:, 0:(welas1_7.shape[1])].sum(axis=1,min_count=1)
    welas1_7_mass['Cn_mass'] = welas1_7_mass.iloc[:, 0:(welas1_7_mass.shape[1])].sum(axis=1, min_count=1)
else:
    diameters_int = diameters
    diameters_welas_int = diameters_welas

##15min avg Fidas1
psd_fidas1_04092021_avg15min = psd_fidas1_04092021.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
psd_fidas1_04092021_mass_avg15min = psd_fidas1_04092021_mass.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
##15min avg Fidas2
psd_fidas2_04092021_avg15min = psd_fidas2_04092021.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
psd_fidas2_04092021_mass_avg15min = psd_fidas2_04092021_mass.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00

#We select the common periods between both fidas and welas
welas1_7=welas1_7.loc[psd_fidas1_04092021_avg15min.index[0]:psd_fidas1_04092021_avg15min.index[-1]]
welas1_7.iloc[psd_fidas1_04092021_avg15min.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
welas1_7_mass.iloc[psd_fidas1_04092021_avg15min.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
#I remove the periods where there are not valid data in one of both fidas and in the welas
psd_fidas1_04092021_avg15min.iloc[welas1_7.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
psd_fidas1_04092021_mass_avg15min.iloc[welas1_7.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
psd_fidas2_04092021_avg15min.iloc[welas1_7.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
psd_fidas2_04092021_mass_avg15min.iloc[welas1_7.Cn.isna().to_numpy().nonzero()[0], :] = np.nan

##1min avg Fidas1
psd_fidas1_04092021_avg1min = psd_fidas1_04092021.resample('1min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
psd_fidas1_04092021_mass_avg1min = psd_fidas1_04092021_mass.resample('1min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
##1min avg Fidas2
psd_fidas2_04092021_avg1min = psd_fidas2_04092021.resample('1min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
psd_fidas2_04092021_mass_avg1min = psd_fidas2_04092021_mass.resample('1min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00

dlogd = [(math.log(diameters_int.diam_max.iloc[idx] * pow(10, -6)) - math.log(diameters_int.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters_int))]
#dlogd = [(math.log10(diameters_int.diam_max.iloc[idx] * pow(10, -6)) - math.log10(diameters_int.diam_min.iloc[idx] * pow(10, -6)))
#         for idx in range(len(diameters_int))]
dlogd_welas = [(math.log(diameters_welas_int.diam_max.iloc[idx] * pow(10, -6)) - math.log(diameters_welas_int.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters_welas_int))]
#dlogd_welas = [(math.log10(diameters_welas_int.diam_max.iloc[idx] * pow(10, -6)) - math.log10(diameters_welas_int.diam_min.iloc[idx] * pow(10, -6)))
#         for idx in range(len(diameters_welas_int))]
##Mean PSD of the selected period using 15min values
#First I calculate the cutted normalizations
psd_fidas1_4sept_avg_dlogd,psd_fidas1_4sept_avg_dlogd_norm,se_psd_fidas1_4sept_avg_dlogd,se_psd_fidas1_4sept_avg_dlogd_norm,nb_samples_fidas1_4sept=PSD_mean(
    psd_fidas1_04092021_avg15min, dlogd,'',10,only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=True)

psd_fidas2_4sept_avg_dlogd,psd_fidas2_4sept_avg_dlogd_norm,se_psd_fidas2_4sept_avg_dlogd,se_psd_fidas2_4sept_avg_dlogd_norm,nb_samples_fidas2_4sept=PSD_mean(
    psd_fidas2_04092021_avg15min, dlogd,'',10,only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=True)

welas1_7_avg_dlogd,welas1_7_avg_dlogd_norm,se_welas1_7_avg_dlogd,se_welas1_7_avg_dlogd_norm,nb_samples_welas1_7=PSD_mean(
    welas1_7, dlogd_welas,3,13,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)


psd_fidas1_mass_4sept_avg_dlogd,psd_fidas1_mass_4sept_avg_dlogd_norm,se_psd_fidas1_mass_4sept_avg_dlogd,se_psd_fidas1_mass_4sept_avg_dlogd_norm,nb_samples_fidas1_mass_4sept=PSD_mean(
    psd_fidas1_04092021_mass_avg15min, dlogd,'',10,only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=True)

psd_fidas2_mass_4sept_avg_dlogd,psd_fidas2_mass_4sept_avg_dlogd_norm,se_psd_fidas2_mass_4sept_avg_dlogd,se_psd_fidas2_mass_4sept_avg_dlogd_norm,nb_samples_fidas2_mass_4sept=PSD_mean(
    psd_fidas2_04092021_mass_avg15min, dlogd,'',10,only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=True)

welas1_7_mass_avg_dlogd,welas1_7_mass_avg_dlogd_norm,se_welas1_7_mass_avg_dlogd,se_welas1_7_mass_avg_dlogd_norm,nb_samples_welas1_7_mass=PSD_mean(
    welas1_7_mass, dlogd_welas,3,13,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)

#Now without cutting
psd_fidas1_4sept_avg_dlogd,psd_fidas1_4sept_avg_dlogd_norm_2,se_psd_fidas1_4sept_avg_dlogd,se_psd_fidas1_4sept_avg_dlogd_norm_2,nb_samples_fidas1_4sept=PSD_mean(
    psd_fidas1_04092021_avg15min, dlogd,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_fidas2_4sept_avg_dlogd,psd_fidas2_4sept_avg_dlogd_norm_2,se_psd_fidas2_4sept_avg_dlogd,se_psd_fidas2_4sept_avg_dlogd_norm_2,nb_samples_fidas2_4sept=PSD_mean(
    psd_fidas2_04092021_avg15min, dlogd,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

welas1_7_avg_dlogd,welas1_7_avg_dlogd_norm_2,se_welas1_7_avg_dlogd,se_welas1_7_avg_dlogd_norm_2,nb_samples_welas1_7=PSD_mean(
    welas1_7, dlogd_welas,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)


psd_fidas1_mass_4sept_avg_dlogd,psd_fidas1_mass_4sept_avg_dlogd_norm_2,se_psd_fidas1_mass_4sept_avg_dlogd,se_psd_fidas1_mass_4sept_avg_dlogd_norm_2,nb_samples_fidas1_mass_4sept=PSD_mean(
    psd_fidas1_04092021_mass_avg15min, dlogd,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_fidas2_mass_4sept_avg_dlogd,psd_fidas2_mass_4sept_avg_dlogd_norm_2,se_psd_fidas2_mass_4sept_avg_dlogd,se_psd_fidas2_mass_4sept_avg_dlogd_norm_2,nb_samples_fidas2_mass_4sept=PSD_mean(
    psd_fidas2_04092021_mass_avg15min, dlogd,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

welas1_7_mass_avg_dlogd,welas1_7_mass_avg_dlogd_norm_2,se_welas1_7_mass_avg_dlogd,se_welas1_7_mass_avg_dlogd_norm_2,nb_samples_welas1_7_mass=PSD_mean(
    welas1_7_mass, dlogd_welas,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

# We plot the PSD calculating averages, median and percentiles taking into account each bin
def plot_PSD_together_upper_lower_per_bin(psd_fidas1_4sept_avg_dlogd,psd_fidas2_4sept_avg_dlogd,welas1_7_avg_dlogd,psd_fidas1_4sept_avg_dlogd_norm,psd_fidas2_4sept_avg_dlogd_norm,welas1_7_avg_dlogd_norm,psd_fidas1_mass_4sept_avg_dlogd,psd_fidas2_mass_4sept_avg_dlogd,welas1_7_mass_avg_dlogd,psd_fidas1_mass_4sept_avg_dlogd_norm,psd_fidas2_mass_4sept_avg_dlogd_norm,welas1_7_mass_avg_dlogd_norm,diameters,diameters_welas,label1,label2,label3,path_folder, name):
    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,
                                                  gridspec_kw={'hspace': 0.07})
    mean_log_diam = np.sqrt(diameters.diam_min*diameters.diam_max)

    # Subplot particles
    ax1.plot(mean_log_diam, psd_fidas1_4sept_avg_dlogd, '.-', markersize=4, label=label1,
             color='red')
    ax1.plot(mean_log_diam, psd_fidas2_4sept_avg_dlogd, '.-', markersize=4, label=label2,
             color='blue')
    ax1.plot(diameters_welas.diam_mean, welas1_7_avg_dlogd, '.-', markersize=4, label=label3,
             color='orange')
    ax1.set_ylim(2*10**4, 2*10**8)
    ax1.legend(loc='upper center',
               bbox_to_anchor=(1.1, 1.3), fontsize=14, fancybox=False, shadow=False, ncol=4)
    ax1.set_ylabel('dN/dlogd (# m⁻³)', fontsize=18, labelpad=-1)
    ax1.set_xlim(0.18, 43)
    # ax1.set_ylim(bottom=1 * pow(10, 3), top=4 * pow(10, 8))
    # ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=16)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')

    # Subplot particles
    ax2.plot(mean_log_diam, psd_fidas1_4sept_avg_dlogd_norm, '.-', markersize=4,
             label=label1, color='red')
    ax2.plot(mean_log_diam, psd_fidas2_4sept_avg_dlogd_norm, '.-', markersize=4,
             label=label2, color='blue')
    ax2.plot(diameters_welas.diam_mean, welas1_7_avg_dlogd_norm, '.-', markersize=4, label=label3,
             color='orange')
    ax2.set_ylim( 6 * 10 ** (-4),4 * 10 ** (0))
    ax2.set_xlim(0.18, 43)
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax2.set_ylabel('Norm. dN/dlogd', fontsize=18, labelpad=-1)
    # ax2.set_ylim(bottom=1 * pow(10, -5), top=0.2)
    # ax1.set_ylim(bottom=0, top = 13)
    # ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=16)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xscale('log')
    ax2.set_yscale('log')

    # Subplot mass
    ax3.plot(mean_log_diam, psd_fidas1_mass_4sept_avg_dlogd, '.-', markersize=4,
             label=label1, color='red')
    ax3.plot(mean_log_diam, psd_fidas2_mass_4sept_avg_dlogd, '.-', markersize=4,
             label=label2, color='blue')
    ax3.plot(diameters_welas.diam_mean, welas1_7_mass_avg_dlogd, '.-', markersize=4, label=label3,
             color='orange')
    ax3.set_xlim(0.18, 43)
    ax3.set_ylim(10**(-1), 3 * 10 ** 4)
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax3.set_ylabel('dM/dlogd (μgm⁻³)', fontsize=18, labelpad=-1)
    # ax3.set_ylim(bottom=1 * pow(10, -2), top=50 * pow(10, 3))
    # ax1.set_ylim(bottom=0, top = 13)
    ax3.set_xlabel('Mean diameter (µm)', fontsize=18)
    plt.rc('ytick', labelsize=16)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.xaxis.set_minor_locator(AutoMinorLocator())
    ax3.set_xscale('log')
    ax3.set_yscale('log')
    ax3.tick_params(axis='x', labelsize=16)

    # Subplot mass
    ax4.plot(mean_log_diam, psd_fidas1_mass_4sept_avg_dlogd_norm, '.-', markersize=4,
             label=label1, color='red')
    ax4.plot(mean_log_diam, psd_fidas2_mass_4sept_avg_dlogd_norm, '.-', markersize=4,
             label=label2, color='blue')
    ax4.plot(diameters_welas.diam_mean, welas1_7_mass_avg_dlogd_norm, '.-', markersize=4, label=label3,
             color='orange')
    ax4.set_xlim(0.18, 43)
    ax4.set_ylim(1 * 10 ** (-5), 10 ** 0)
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax4.legend(framealpha=1, frameon=True, fontsize=13, markerscale=2, loc='best')
    ax4.set_ylabel('Norm. dM/dlogd', fontsize=18, labelpad=-1)
    # ax4.set_ylim(bottom=0.5 * pow(10, -6), top=9 * pow(10, -2))
    # ax1.set_ylim(bottom=0, top = 13)
    ax4.set_xlabel('Mean diameter (µm)', fontsize=18)
    plt.rc('ytick', labelsize=16)
    ax4.grid(b=True, which='major', color='k', linestyle='-')
    ax4.grid(b=True, which='minor', color='grey', linestyle='--')
    ax4.yaxis.set_minor_locator(AutoMinorLocator())
    ax4.set_xscale('log')
    ax4.set_yscale('log')
    ax4.tick_params(axis='x', labelsize=16)

    fig2.set_size_inches(13, 9)
    fig2.savefig(path_folder + name)

plot_PSD_together_upper_lower_per_bin(psd_fidas1_4sept_avg_dlogd,psd_fidas2_4sept_avg_dlogd,welas1_7_avg_dlogd,psd_fidas1_4sept_avg_dlogd_norm,psd_fidas2_4sept_avg_dlogd_norm,welas1_7_avg_dlogd_norm,psd_fidas1_mass_4sept_avg_dlogd,psd_fidas2_mass_4sept_avg_dlogd,welas1_7_mass_avg_dlogd,psd_fidas1_mass_4sept_avg_dlogd_norm,psd_fidas2_mass_4sept_avg_dlogd_norm,welas1_7_mass_avg_dlogd_norm,diameters_int,diameters_welas_int,'Fidas1 4th Sept 11UTC-17:30UTC','Fidas2 4th Sept 11UTC-17:30UTC','Welas1_7 4th Sept 11UTC-17:30UTC',path_folder,'PSD_fidas1_vs_fidas2_welas1_7_4sept_11UTC17h30UTC_dlnD.png')

# We plot the PSD calculating averages, median and percentiles taking into account each bin
def plot_PSD_together_upper_lower_per_bin(psd_fidas1_4sept_avg_dlogd,psd_fidas2_4sept_avg_dlogd,psd_fidas1_4sept_avg_dlogd_norm,psd_fidas2_4sept_avg_dlogd_norm,psd_fidas1_mass_4sept_avg_dlogd,psd_fidas2_mass_4sept_avg_dlogd,psd_fidas1_mass_4sept_avg_dlogd_norm,psd_fidas2_mass_4sept_avg_dlogd_norm,diameters,label1,label2,path_folder, name):
    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,
                                                  gridspec_kw={'hspace': 0.07})
    mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
                np.log(diameters.diam_max) - np.log(diameters.diam_min))

    # Subplot particles
    ax1.plot(mean_log_diam, psd_fidas1_4sept_avg_dlogd, '.-', markersize=4, label=label1,
             color='red')
    ax1.plot(mean_log_diam, psd_fidas2_4sept_avg_dlogd, '.-', markersize=4, label=label2,
             color='blue')
    ax1.legend(loc='upper center',
               bbox_to_anchor=(1.1, 1.3), fontsize=14, fancybox=False, shadow=False, ncol=4)
    ax1.set_ylabel('dN/dlogd (# m⁻³)', fontsize=18, labelpad=-1)
    ax1.set_xlim(0.18, 43)
    ax1.set_ylim(2*10**4, 4*10**7)
    # ax1.set_ylim(bottom=1 * pow(10, 3), top=4 * pow(10, 8))
    # ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=16)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')

    # Subplot particles
    ax2.plot(mean_log_diam, psd_fidas1_4sept_avg_dlogd_norm, '.-', markersize=4,
             label=label1, color='red')
    ax2.plot(mean_log_diam, psd_fidas2_4sept_avg_dlogd_norm, '.-', markersize=4,
             label=label2, color='blue')
    ax2.set_xlim(0.18, 43)
    ax2.set_ylim( 8 * 10 ** (-4),6 * 10 ** (-1))
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax2.set_ylabel('Norm. dN/dlogd', fontsize=18, labelpad=-1)
    # ax2.set_ylim(bottom=1 * pow(10, -5), top=0.2)
    # ax1.set_ylim(bottom=0, top = 13)
    # ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=16)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xscale('log')
    ax2.set_yscale('log')

    # Subplot mass
    ax3.plot(mean_log_diam, psd_fidas1_mass_4sept_avg_dlogd, '.-', markersize=4,
             label=label1, color='red')
    ax3.plot(mean_log_diam, psd_fidas2_mass_4sept_avg_dlogd, '.-', markersize=4,
             label=label2, color='blue')
    ax3.set_xlim(0.18, 43)
    ax3.set_ylim(0.1, 2 * 10 ** 4)
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax3.set_ylabel('dM/dlogd (μgm⁻³)', fontsize=18, labelpad=-1)
    # ax3.set_ylim(bottom=1 * pow(10, -2), top=50 * pow(10, 3))
    # ax1.set_ylim(bottom=0, top = 13)
    ax3.set_xlabel('Mean diameter (µm)', fontsize=18)
    plt.rc('ytick', labelsize=16)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.xaxis.set_minor_locator(AutoMinorLocator())
    ax3.set_xscale('log')
    ax3.set_yscale('log')
    ax3.tick_params(axis='x', labelsize=16)

    # Subplot mass
    ax4.plot(mean_log_diam, psd_fidas1_mass_4sept_avg_dlogd_norm, '.-', markersize=4,
             label=label1, color='red')
    ax4.plot(mean_log_diam, psd_fidas2_mass_4sept_avg_dlogd_norm, '.-', markersize=4,
             label=label2, color='blue')
    ax4.set_xlim(0.18, 43)
    ax4.set_ylim(9 * 10 ** (-5), 10 ** 0)
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax4.legend(framealpha=1, frameon=True, fontsize=13, markerscale=2, loc='best')
    ax4.set_ylabel('Norm. dM/dlogd', fontsize=18, labelpad=-1)
    # ax4.set_ylim(bottom=0.5 * pow(10, -6), top=9 * pow(10, -2))
    # ax1.set_ylim(bottom=0, top = 13)
    ax4.set_xlabel('Mean diameter (µm)', fontsize=18)
    plt.rc('ytick', labelsize=16)
    ax4.grid(b=True, which='major', color='k', linestyle='-')
    ax4.grid(b=True, which='minor', color='grey', linestyle='--')
    ax4.yaxis.set_minor_locator(AutoMinorLocator())
    ax4.set_xscale('log')
    ax4.set_yscale('log')
    ax4.tick_params(axis='x', labelsize=16)

    fig2.set_size_inches(13, 9)
    fig2.savefig(path_folder + name)


plot_PSD_together_upper_lower_per_bin(psd_fidas1_4sept_avg_dlogd,psd_fidas2_4sept_avg_dlogd,psd_fidas1_4sept_avg_dlogd_norm,psd_fidas2_4sept_avg_dlogd_norm,psd_fidas1_mass_4sept_avg_dlogd,psd_fidas2_mass_4sept_avg_dlogd,psd_fidas1_mass_4sept_avg_dlogd_norm,psd_fidas2_mass_4sept_avg_dlogd_norm,diameters_int,'Fidas1 4th Sept 11UTC-23UTC','Fidas2 4th Sept 11UTC-23UTC',path_folder,'PSD_fidas1_vs_fidas2_same_inlet_4sept11UTC23UTC.png')


def lambda_corr_calc(psd_fidas1_avg15, psd_fidas2_avg15, diameters, plots,name_file):
    # if plots==True we display the plots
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
        if len(diameters)==65:
            plots_per_figure = 24
            rows_plot=4
            cols_plot=6
        else:
            plots_per_figure = 16
            rows_plot=4
            cols_plot=4
        plt.rc('ytick', labelsize=48)
        plt.rc('xtick', labelsize=48)
        if plots == True:
            # Check if it's time to create a new figure
            if i % plots_per_figure == 0:

                # Create a new figure
                fig, axs = plt.subplots(rows_plot, cols_plot, figsize=(90, 50))

            # Example: Plot something in each subplot
            subplot_row = (i % plots_per_figure) // cols_plot
            subplot_col = (i % plots_per_figure) % cols_plot

            axs[subplot_row, subplot_col].scatter(np.array(psd_fidas1_avg15.iloc[:, i].dropna()), np.array(psd_fidas2_avg15.iloc[:, i].dropna()),s=150,label=diameters.diam_mean[i])
            axs[subplot_row, subplot_col].plot(np.array(psd_fidas1_avg15.iloc[:, i].dropna()),
                     slope * np.array(psd_fidas1_avg15.iloc[:, i].dropna()) + intercept, color='black', linewidth=2)
            axs[subplot_row, subplot_col].text(np.array(psd_fidas1_avg15.iloc[:, i].min()), np.array(psd_fidas1_avg15.iloc[:, i].max()),
                     'y={:.2f}*x+{:.2f}  R={:.2f}'.format(slope, intercept, corr), color='brown', fontweight='bold',
                     size=48)
            axs[subplot_row, subplot_col].yaxis.set_minor_locator(AutoMinorLocator())
            axs[subplot_row, subplot_col].xaxis.set_minor_locator(AutoMinorLocator())

            axs[subplot_row, subplot_col].yaxis.grid(which='minor', color='gray', linestyle='dashed')
            axs[subplot_row, subplot_col].xaxis.grid(which='minor', color='gray', linestyle='dashed')
            axs[subplot_row, subplot_col].yaxis.grid(which='major', color='black', linestyle='dashed')
            axs[subplot_row, subplot_col].xaxis.grid(which='major', color='black', linestyle='dashed')
            axs[subplot_row, subplot_col].minorticks_on()
            axs[subplot_row, subplot_col].set_ylabel('Cn_fidas2', fontsize=55)
            axs[subplot_row, subplot_col].set_xlabel('Cn_fidas1', fontsize=55)
            axs[subplot_row, subplot_col].legend(framealpha=0.4, fontsize=48, title='Mean_diam (μm)',loc=4,title_fontsize=48)
            # plt.loglog()
            #axs[subplot_row, subplot_col].tight_layout()
            axs[subplot_row, subplot_col].set_xlim(0)
            axs[subplot_row, subplot_col].set_ylim(0)
            # Check if it's time to save the figure
            if (i + 1) % plots_per_figure == 0 or i == len(diameters) - 1:
                fig.savefig(path_folder + name_file + str(i),
                            bbox_inches='tight', dpi=50)

    lambdas_new = [np.nan if x == 0 else x for x in lambdas]  # we change 0 by nans
    correlations_new = [np.nan if x == 0 else x for x in correlations]  # we change 0 by nans

    return lambdas_new, correlations_new


lambdas_new_nb_15avg, correlations_nb_15avg = lambda_corr_calc(psd_fidas1_04092021_avg15min, psd_fidas2_04092021_avg15min, diameters_int, plots=True,name_file='fidas1_vs_fidas2_04092021_15avg_original_size_bin_')
lambdas_new_nb_1seg, correlations_nb_1seg = lambda_corr_calc(psd_fidas1_04092021, psd_fidas2_04092021, diameters_int, plots=True,name_file='fidas1_vs_fidas2_04092021_1seg_original_size_bin_')
lambdas_new_nb_1avg, correlations_nb_1avg = lambda_corr_calc(psd_fidas1_04092021_avg1min, psd_fidas2_04092021_avg1min, diameters_int, plots=True,name_file='fidas1_vs_fidas2_04092021_1avg_original_size_bin_')


plt.xticks(fontsize=22)
plt.yticks(fontsize=22)
fig, (ax2, ax1) = plt.subplots(1, 2)
ax1.plot(diameters_int.diam_mean[1:], correlations_nb_1seg[1:], '.-', color='green', label='1sec resolution')
ax1.plot(diameters_int.diam_mean[1:], correlations_nb_1avg[1:], '.-', color='magenta', label='1min average resolution')
ax1.plot(diameters_int.diam_mean[1:], correlations_nb_15avg[1:], '.-', color='orange', label='15min average resolution')
ax1.grid()
ax1.set_ylim(0,1.1)
ax1.legend(fontsize=16)
ax1.tick_params(axis='both', labelsize=16)
# ax1.legend()
ax1.set_ylabel('Pearson coefficient (r)', fontsize=18)
ax1.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=18)

ax2.plot(diameters_int.diam_mean[1:], lambdas_new_nb_1seg[1:], '.-', color='green', label='1sec resolution')
ax2.plot(diameters_int.diam_mean[1:], lambdas_new_nb_1avg[1:], '.-', color='magenta', label='1min average resolution')
ax2.plot(diameters_int.diam_mean[1:], lambdas_new_nb_15avg[1:], '.-', color='orange', label='15min average resolution')
ax2.tick_params(axis='both', labelsize=16)
ax2.grid()
ax2.set_ylim(0,1.7)
ax2.legend(fontsize=16)
ax2.set_ylabel('λ', fontsize=18)
ax2.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=18)
fig.text(0.05, 0.89, '(a)', fontsize=18)
fig.text(0.50, 0.89, '(b)', fontsize=18)

fig, axs = plt.subplots(6, 1, figsize=(20, 10))
for i in range(6):
    # Example: Plot something in each subplot
    axs[i].plot(psd_fidas2_04092021_avg1min.iloc[:, i+10], color='green',
             label='15min resolution Fidas2 integrated size bin  (4bins) diam_mean=' + str(
                 diameters_int.diam_mean[i+10]) + 'µm')
    axs[i].plot(psd_fidas1_04092021_avg1min.iloc[:, i+10], color='magenta',
             label='15min resolution Fidas1 integrated size bin  (4bins) diam_mean=' + str(
                 diameters_int.diam_mean[i+10]) + 'µm')
    axs[i].grid(b=True, which='major', color='k', linestyle='-')
    axs[i].grid(b=True, which='minor', color='grey', linestyle='--')
    axs[i].set_xlim(psd_fidas1_04092021.index[0], psd_fidas1_04092021.index[len(psd_fidas1_04092021.index) - 1])
    hours = md.HourLocator(interval=2)  # interval=2 means mark every two hours at 00min
    dateFmt = md.DateFormatter('%d%b %Hh')
    plt.xticks(rotation=30)
    xlocator = md.HourLocator(interval=1)  # interval=1 means mark every hour
    axs[i].xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    axs[i].xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    axs[i].xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    axs[i].tick_params(axis='x', labelsize=16)
    axs[i].tick_params(axis='y', labelsize=16)
    axs[i].legend(fontsize=18)
    axs[i].set_ylabel('Number concentration (#m⁻³)', size=16)
    if i < 6 - 1:
        axs[i].set_xticklabels([])
fig.set_size_inches(40, 20)
fig.savefig(path_folder + 'time_series_15min_coarsest_integrated_bins_4sept', bbox_inches='tight', dpi=50)

fig, axs = plt.subplots(6, 1, figsize=(20, 10))
cbar_ax = fig.add_axes([0.91, 0.15, 0.02, 0.7])  # Adjust the position of the color bar
vmin_value = 70  # Set your desired minimum value
vmax_value = 350  # Set your desired maximum value

for i in range(6):
    # Example: Plot something in each subplot
    axs[i].plot(psd_fidas1_04092021_avg15min.index, (
                psd_fidas2_04092021_avg15min.iloc[:, i + 10] - psd_fidas1_04092021_avg15min.iloc[:,
                                                               i + 10]) / psd_fidas2_04092021_avg15min.iloc[:, i + 10],
                color='black')
    t = axs[i].scatter(psd_fidas1_04092021_avg15min.index, (
                psd_fidas2_04092021_avg15min.iloc[:, i + 10] - psd_fidas1_04092021_avg15min.iloc[:,
                                                               i + 10]) / psd_fidas2_04092021_avg15min.iloc[:, i + 10],
                       c=sdir_avg15min.sdir02.loc[
                         psd_fidas2_04092021_avg15min.index[0]:psd_fidas2_04092021_avg15min.index[-1]],vmin=vmin_value,
                       vmax=vmax_value,cmap='viridis',s=200,
                       label='15min time integrated size bin (4bins) diam_mean=' + str(
                           diameters_int.diam_mean[i + 10]) + 'µm')
    axs[i].grid(b=True, which='major', color='k', linestyle='-')
    axs[i].grid(b=True, which='minor', color='grey', linestyle='--')
    axs[i].set_xlim(psd_fidas1_04092021_avg15min.index[0],
                    psd_fidas1_04092021_avg15min.index[len(psd_fidas1_04092021_avg15min.index) - 1])
    hours = md.HourLocator(interval=2)  # interval=2 means mark every two hours at 00min
    dateFmt = md.DateFormatter('%d%b %Hh')
    plt.xticks(rotation=30)
    xlocator = md.HourLocator(interval=1)  # interval=1 means mark every hour
    axs[i].xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    axs[i].xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    axs[i].xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    axs[i].tick_params(axis='x', labelsize=16)
    axs[i].tick_params(axis='y', labelsize=16)
    axs[i].legend(fontsize=18)

    if i < 6 - 1:
        axs[i].set_xticklabels([])
fig.set_size_inches(40, 20)
# Create a single colorbar for all subplots
cb = plt.colorbar(t, cax=cbar_ax)
cb.set_label('Wind direction 2dsonic at 1.7m',fontsize=24)
# Set font size of colorbar ticks
cb.ax.tick_params(labelsize=24)  # Adjust fontsize of colorbar ticks here

# Set a unique y-label for the entire figure
fig.text(0.1, 0.5, 'Nb (Fidas2-Fidas1)/Fidas2', va='center', rotation='vertical', size=24)

fig.savefig(path_folder + 'time_series_Fidas2_minusFidas1_divided_fidas2coarsest_integrated_bins_4sept',
            bbox_inches='tight', dpi=50)


fig, axs = plt.subplots(2, 3, figsize=(20, 10))  # 2 rows, 3 columns
cbar_ax = fig.add_axes([1.01, 0.15, 0.02, 0.7])  # Adjust the position of the color bar

for i in range(2):  # Iterate over rows
    for j in range(3):  # Iterate over columns
        index = i * 3 + j  # Convert 2D index to 1D
        t = axs[i, j].scatter((psd_fidas2_04092021_avg15min.iloc[:, index + 10] - psd_fidas1_04092021_avg15min.iloc[:, index + 10]) /
                              psd_fidas2_04092021_avg15min.iloc[:, index + 10],
                              sdir_avg15min.sdir02.loc[psd_fidas2_04092021_avg15min.index[0]:psd_fidas2_04092021_avg15min.index[-1]],
                              c=wspd_avg15min.wspd02.loc[psd_fidas2_04092021_avg15min.index[0]:psd_fidas2_04092021_avg15min.index[-1]],
                              cmap='viridis', s=200,
                              label='diam_mean=' + str(diameters_int.diam_mean[index + 10]) + 'µm')
        axs[i, j].grid(b=True, which='major', color='k', linestyle='-')
        axs[i, j].grid(b=True, which='minor', color='grey', linestyle='--')
        axs[i, j].set_xlabel('Nb (Fidas2-Fidas1)/Fidas2', fontsize=20)
        axs[i, j].set_ylabel('Wind direction 1.7m', fontsize=20)
        axs[i, j].set_ylim(70,350)
        axs[i, j].legend(fontsize=12)
        axs[i, j].tick_params(axis='x', labelsize=20)
        axs[i, j].tick_params(axis='y', labelsize=20)

# Adjust layout
fig.tight_layout()

# Create a single colorbar for all subplots
cb = plt.colorbar(t, cax=cbar_ax)
cb.set_label('Wind speed 2dsonic at 1.7m', fontsize=24)
# Set font size of colorbar ticks
cb.ax.tick_params(labelsize=24)  # Adjust fontsize of colorbar ticks here

fig.savefig(path_folder + 'Fidas2_minusFidas1_divided_fidas2coarsest_integrated_bins_4sept_vs_wind_dir',
            bbox_inches='tight', dpi=50)




fig, (ax1) = plt.subplots(1, 1)
ax1.plot(psd_fidas2_04092021_avg1min.iloc[:,14],color='green', label='1min resolution Fidas2 integrated size bin  (4bins) diam_mean='+str(diameters_int.diam_mean[14])+'µm')
ax1.plot(psd_fidas1_04092021_avg1min.iloc[:,14],color='magenta', label='1min resolution Fidas1 integrated size bin  (4bins) diam_mean='+str(diameters_int.diam_mean[14])+'µm')

ax1.grid(b=True, which='major', color='k', linestyle='-')
ax1.grid(b=True, which='minor', color='grey', linestyle='--')
ax1.set_xlim(psd_fidas1_04092021.index[0], psd_fidas1_04092021.index[len(psd_fidas1_04092021.index) - 1])
hours = md.HourLocator(interval=2)  # interval=2 means mark every two hours at 00min
dateFmt = md.DateFormatter('%d%b %Hh')
plt.xticks(rotation=30)
xlocator = md.HourLocator(interval=1)  # interval=1 means mark every hour
ax1.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
ax1.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
ax1.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
ax1.tick_params(axis='x', labelsize=16)
ax1.tick_params(axis='y', labelsize=16)
ax1.legend(fontsize=18)
ax1.set_ylabel('Number concentration (#m⁻³)', size=16)


plt.xticks(fontsize=22)
plt.yticks(fontsize=22)
fig, (ax2, ax1) = plt.subplots(2, 1)
ax1.plot(psd_fidas1_04092021.Cn,color='green', label='1sec resolution Fidas1')
ax1.plot(psd_fidas1_04092021_avg1min.Cn,color='magenta', label='1min average resolution Fidas1')
ax1.plot(psd_fidas1_04092021_avg15min.Cn,color='orange', label='15min average resolution Fidas1')
ax1.grid(b=True, which='major', color='k', linestyle='-')
ax1.grid(b=True, which='minor', color='grey', linestyle='--')
ax1.set_xlim(psd_fidas1_04092021.index[0], psd_fidas1_04092021.index[len(psd_fidas1_04092021.index) - 1])
hours = md.HourLocator(interval=2)  # interval=2 means mark every two hours at 00min
dateFmt = md.DateFormatter('%d%b %Hh')
plt.xticks(rotation=30)
xlocator = md.HourLocator(interval=1)  # interval=1 means mark every hour
ax1.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
ax1.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
ax1.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
ax1.tick_params(axis='x', labelsize=16)
ax1.tick_params(axis='y', labelsize=16)
ax1.legend(fontsize=18)
ax1.set_ylabel('Number concentration (#m⁻³)', size=16)

ax2.plot(psd_fidas2_04092021.Cn,color='green', label='15sec resolution Fidas2')
ax2.plot(psd_fidas2_04092021_avg1min.Cn,color='magenta', label='1min average resolution Fidas2')
ax2.plot(psd_fidas2_04092021_avg15min.Cn,color='orange', label='15min average resolution Fidas2')
ax2.grid(b=True, which='major', color='k', linestyle='-')
ax2.grid(b=True, which='minor', color='grey', linestyle='--')
ax2.set_xlim(psd_fidas2_04092021.index[0], psd_fidas2_04092021.index[len(psd_fidas2_04092021.index) - 1])
hours = md.HourLocator(interval=2)  # interval=2 means mark every two hours at 00min
dateFmt = md.DateFormatter('%d%b %Hh')
plt.xticks(rotation=30)
xlocator = md.HourLocator(interval=1)  # interval=1 means mark every hour
ax2.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
ax2.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
ax2.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
ax2.tick_params(axis='x', labelsize=16)
ax2.tick_params(axis='y', labelsize=16)
ax2.set_ylabel('Number concentration (#m⁻³)', size=16)
ax2.legend(fontsize=18)
fig.set_size_inches(40, 10)
fig.savefig(path_folder + 'comparison_cn_04092021_1sec_15avg_1avg', bbox_inches='tight', dpi=50)



#Time series coarser bins
plt.xticks(fontsize=22)
plt.yticks(fontsize=22)
fig, (ax2, ax1) = plt.subplots(2, 1)
for i in range(len(diameters)):
    if i > 52:
        ax1.plot(psd_fidas1_04092021_avg1min.iloc[:, i],
                    label='Mean diam.=' + "{:.2f}".format(diameters.diam_mean[i]) + 'µm')
ax1.grid(b=True, which='major', color='k', linestyle='-')
ax1.grid(b=True, which='minor', color='grey', linestyle='--')
ax1.set_xlim(psd_fidas1_04092021.index[0], psd_fidas1_04092021.index[len(psd_fidas1_04092021.index) - 1])
hours = md.HourLocator(interval=2)  # interval=2 means mark every two hours at 00min
dateFmt = md.DateFormatter('%d%b %Hh')
plt.xticks(rotation=30)
xlocator = md.HourLocator(interval=1)  # interval=1 means mark every hour
ax1.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
ax1.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
ax1.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
ax1.tick_params(axis='x', labelsize=16)
ax1.tick_params(axis='y', labelsize=16)
ax1.legend(fontsize=18)
ax1.set_ylabel('Number concentration (#m⁻³)', size=16)

for i in range(len(diameters)):
    if i > 52:
        ax2.plot(psd_fidas2_04092021_avg1min.iloc[:, i],
                    label='Mean diam.=' + "{:.2f}".format(diameters.diam_mean[i]) + 'µm')
ax2.grid(b=True, which='major', color='k', linestyle='-')
ax2.grid(b=True, which='minor', color='grey', linestyle='--')
ax2.set_xlim(psd_fidas2_04092021.index[0], psd_fidas2_04092021.index[len(psd_fidas2_04092021.index) - 1])
hours = md.HourLocator(interval=2)  # interval=2 means mark every two hours at 00min
dateFmt = md.DateFormatter('%d%b %Hh')
plt.xticks(rotation=30)
xlocator = md.HourLocator(interval=1)  # interval=1 means mark every hour
ax2.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
ax2.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
ax2.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
ax2.tick_params(axis='x', labelsize=16)
ax2.tick_params(axis='y', labelsize=16)
ax2.set_ylabel('Number concentration (#m⁻³)', size=16)
ax2.legend(fontsize=18)
fig.set_size_inches(40, 10)
fig.savefig(path_folder + 'cn_1avg_coarserbins_fidas1_fidas2_timeseries', bbox_inches='tight', dpi=50)


fig, (ax1) = plt.subplots(1, 1)
ax1.tick_params(axis='both', labelsize=18)
ax1.grid(zorder=1)
colors_n = ['#00008B', '#104E8B', '#436EEE', '#63B8FF', '#76EEC6', '#EEC900', '#CD8162', '#8B5A00', '#8B2323',
            'grey', 'black', 'yellow', 'olive', 'magenta', 'darkgreen', 'pink']

for i in range(len(diameters_int)):
    if i == 0:
        continue
    print(diameters_int)
    ax1.scatter(psd_fidas1_04092021.iloc[:, i], psd_fidas2_04092021.iloc[:, i],
                label='Mean diam.=' + "{:.2f}".format(diameters_int.diam_mean[i]) + 'µm',color=colors_n[i],
                zorder=10)
ax1.plot(np.linspace(psd_fidas1_04092021.iloc[:, :-1].min().min(),
                     psd_fidas1_04092021.iloc[:, :-1].max().max(), 1000),
         np.linspace(psd_fidas1_04092021.iloc[:, :-1].min().min(),
                     psd_fidas1_04092021.iloc[:, :-1].max().max(), 1000), label='x=y')
ax1.set_xlabel('Fidas1 (# m⁻³)', fontsize=18)
ax1.set_ylabel('Fidas2 (# m⁻³)', fontsize=18)
ax1.set_xscale('log')
ax1.set_yscale('log')
ax1.set_xlim(10, 5*10**8)
ax1.set_ylim(10, 5*10**8)
ax1.legend(loc='upper left', bbox_to_anchor=(1, 1),ncol=1,fontsize=20)
fig.set_size_inches(15, 15)
fig.savefig(path_folder + 'fidas1_vs_fidas2_per_bin_1sec', bbox_inches='tight', dpi=50)


def plot_windrose_appendix(dataframe_wsp, dataframe_sdi, bins, wspd_var, sdir_var, lab_height, lab_title_legend,
                           path_folder, name):
    dataframe_wspd = copy.deepcopy(dataframe_wsp)
    dataframe_sdir = copy.deepcopy(dataframe_sdi)

    dataframe_wspd.iloc[dataframe_sdir[sdir_var].isna().nonzero()[0], :] = np.nan
    dataframe_sdir.iloc[dataframe_wspd[wspd_var].isna().nonzero()[0], :] = np.nan

    dataframe_sdir = dataframe_sdir[sdir_var].dropna()
    dataframe_wspd = dataframe_wspd[wspd_var].dropna()

    new_labels = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]
    ax = WindroseAxes.from_ax(theta_labels=new_labels)
    ax.radii_angle = 157.5
    colors_new_cmap = ['#CD919E', '#8B2323', '#8B5A00', '#CD8162', '#EEC900', '#66CDAA', '#00008B',
                       '#EE1289']
    #colors_new_cmap = ['#CD919E', '#8B2323', '#8B5A00', '#CD8162', '#EEC900', '#66CDAA', '#EEEE00', '#00008B',
    #                   '#EE1289']
    # colors_new_cmap = ['#1874CD', '#00008B', '#EEEE00', '#66CDAA', '#EEC900', '#CD8162', '#8B5A00',
    #                   '#8B2323', '#CD919E']
    if bins != 0:
        bins = bins
    else:
        bins = len(colors_new_cmap)
    ax.bar(np.array(dataframe_sdir), np.array(dataframe_wspd), nsector=16, normed=True, opening=0.95
           , colors=colors_new_cmap, bins=bins)  # edgecolor='white'
    ax.set_legend(title=lab_title_legend, loc=4, decimal_places=2)
    ax.tick_params('both', labelsize=20)
    plt.setp(ax.get_legend().get_texts(), fontsize='20')  # for legend text
    plt.setp(ax.get_legend().get_title(), fontsize='20')  # for legend title
    ax.set_title(lab_height, fontsize=24)
    # plt.gca().tight_layout()
    # plt.gca().set_size_inches(18, 12)
    # plt.savefig(path_folder + name, bbox_inches='tight', dpi=300)


plot_windrose_appendix(wspd_avg15min.loc['2021-08-09 17:45:00':'2021-08-11 17:30:00'], sdir_avg15min.loc['2021-08-09 17:45:00':'2021-08-11 17:30:00'], [0, 2.5, 5, 7.5, 10, 12.5, 15, 17.5], 'wspd02',
                           'sdir02', 'Wind direction 2 m', 'Wind speed (ms⁻¹)', path_folder,
                           'wind_rose_iceland2m_09_11aug.png')

plot_windrose_appendix(wspd_avg15min.loc['2021-09-04 11:00:00':'2021-09-05 09:15:00'], sdir_avg15min.loc['2021-09-04 11:00:00':'2021-09-05 09:15:00'], [0, 2.5, 5, 7.5, 10, 12.5, 15, 17.5], 'wspd02',
                           'sdir02', 'Wind direction 2 m', 'Wind speed (ms⁻¹)', path_folder,
                           'wind_rose_iceland2m_4sept.png')

plt.figure()
plt.plot(wspd_avg15min.wspd02.loc['2021-08-09 17:45:00':'2021-08-11 17:30:00'])
dateFmt = md.DateFormatter('%d%b %Hh')
xlocator = md.HourLocator(interval=2)
hours = md.HourLocator(interval=1)  # mark every day at 00min
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.gca().set_xlim(wspd_avg15min.wspd02.loc['2021-08-09 17:45:00':'2021-08-11 17:30:00'].index[0], wspd_avg15min.wspd02.loc['2021-08-09 17:45:00':'2021-08-11 17:30:00'].index[len(wspd_avg15min.wspd02.loc['2021-08-09 17:45:00':'2021-08-11 17:30:00'].index) - 1])
plt.xticks(rotation=30)
plt.gca().xaxis.set_major_formatter(dateFmt)
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
plt.ylabel('Wind speed at 2m (m/s)', fontsize=16)
plt.rc('ytick', labelsize=12)
plt.rc('xtick', labelsize=12)
plt.yticks(fontsize=12)
plt.xticks(fontsize=12)
plt.ylim(0,15)
plt.grid()

plt.figure()
plt.plot(wspd_avg15min.wspd02.loc['2021-09-04 11:00:00':'2021-09-05 09:15:00'])
dateFmt = md.DateFormatter('%d%b %Hh')
xlocator = md.HourLocator(interval=2)
hours = md.HourLocator(interval=1)  # mark every day at 00min
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.gca().set_xlim(wspd_avg15min.wspd02.loc['2021-09-04 11:00:00':'2021-09-05 09:15:00'].index[0], wspd_avg15min.wspd02.loc['2021-09-04 11:00:00':'2021-09-05 09:15:00'].index[len(wspd_avg15min.wspd02.loc['2021-09-04 11:00:00':'2021-09-05 09:15:00'].index) - 1])
plt.xticks(rotation=30)
plt.gca().xaxis.set_major_formatter(dateFmt)
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
plt.ylabel('Wind speed at 2m (m/s)', fontsize=16)
plt.rc('ytick', labelsize=12)
plt.rc('xtick', labelsize=12)
plt.yticks(fontsize=12)
plt.xticks(fontsize=12)
plt.ylim(0,15)
plt.grid()

plt.figure()
plt.plot(sdir_avg15min.sdir02.loc['2021-08-09 17:45:00':'2021-08-11 17:30:00'])
dateFmt = md.DateFormatter('%d%b %Hh')
xlocator = md.HourLocator(interval=2)
hours = md.HourLocator(interval=1)  # mark every day at 00min
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.gca().set_xlim(sdir_avg15min.sdir02.loc['2021-08-09 17:45:00':'2021-08-11 17:30:00'].index[0], sdir_avg15min.sdir02.loc['2021-08-09 17:45:00':'2021-08-11 17:30:00'].index[len(sdir_avg15min.sdir02.loc['2021-08-09 17:45:00':'2021-08-11 17:30:00'].index) - 1])
plt.xticks(rotation=30)
plt.gca().xaxis.set_major_formatter(dateFmt)
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
plt.ylabel('Wind direction at 2m (m/s)', fontsize=16)
plt.rc('ytick', labelsize=12)
plt.rc('xtick', labelsize=12)
plt.yticks(fontsize=12)
plt.xticks(fontsize=12)
plt.grid()
plt.ylim(0,360)


plt.figure()
plt.plot(sdir_avg15min.sdir02.loc['2021-09-04 11:00:00':'2021-09-05 09:15:00'])
dateFmt = md.DateFormatter('%d%b %Hh')
xlocator = md.HourLocator(interval=2)
hours = md.HourLocator(interval=1)  # mark every day at 00min
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.gca().set_xlim(sdir_avg15min.sdir02.loc['2021-09-04 11:00:00':'2021-09-05 09:15:00'].index[0], sdir_avg15min.sdir02.loc['2021-09-04 11:00:00':'2021-09-05 09:15:00'].index[len(sdir_avg15min.sdir02.loc['2021-09-04 11:00:00':'2021-09-05 09:15:00'].index) - 1])
plt.xticks(rotation=30)
plt.gca().xaxis.set_major_formatter(dateFmt)
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
plt.ylabel('Wind direction at 2m (m/s)', fontsize=16)
plt.rc('ytick', labelsize=12)
plt.rc('xtick', labelsize=12)
plt.yticks(fontsize=12)
plt.xticks(fontsize=12)
plt.ylim(0,360)
plt.grid()

##Fidas1 first period of intercomparison BEFORE THE CAMPAIGN
path = '/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev1b/fidas1_upper/psd_fidas1_20210809_173100.nc'
psd_fidas1_09082021, diameters = open_psd_level2_netcdf(path)
psd_fidas1_09082021 = psd_fidas1_09082021.replace(-9999, np.nan)
psd_fidas1_09082021['Cn'] = psd_fidas1_09082021.iloc[:, 0:(psd_fidas1_09082021.shape[1])].sum(axis=1,min_count=1)
psd_fidas1_09082021_mass = PSD_in_mass(psd_fidas1_09082021, diameters,type_mean_diam='log_mean') #in microgramos/m³

##Fidas2 first period of intercomparison BEFORE THE CAMPAIGN
path = '/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev1b/fidas2_lower/psd_fidas2_20210809_173100.nc'
psd_fidas2_09082021, diameters = open_psd_level2_netcdf(path)
psd_fidas2_09082021 = psd_fidas2_09082021.replace(-9999, np.nan)
psd_fidas2_09082021['Cn'] = psd_fidas2_09082021.iloc[:, 0:(psd_fidas2_09082021.shape[1])].sum(axis=1,min_count=1)
psd_fidas2_09082021_mass = PSD_in_mass(psd_fidas2_09082021, diameters,type_mean_diam='log_mean') #in microgramos/m³


##Fidas1 second period of intercomparison AFTER THE CAMPAIGN
path = '/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev1b/fidas1_upper/psd_fidas1_20210905_091501.nc'
psd_fidas1_05092021, diameters = open_psd_level2_netcdf(path)
psd_fidas1_05092021 = psd_fidas1_05092021.replace(-9999, np.nan)
psd_fidas1_05092021['Cn'] = psd_fidas1_05092021.iloc[:, 0:(psd_fidas1_05092021.shape[1])].sum(axis=1,min_count=1)
psd_fidas1_05092021_mass = PSD_in_mass(psd_fidas1_05092021, diameters,type_mean_diam='log_mean') #in microgramos/m³

##Fidas2 second period of intercomparison AFTER THE CAMPAIGN
path = '/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev1b/fidas2_lower/psd_fidas2_20210905_091501.nc'
psd_fidas2_05092021, diameters = open_psd_level2_netcdf(path)
psd_fidas2_05092021 = psd_fidas2_05092021.replace(-9999, np.nan)
psd_fidas2_05092021['Cn'] = psd_fidas2_05092021.iloc[:, 0:(psd_fidas2_05092021.shape[1])].sum(axis=1,min_count=1)
psd_fidas2_05092021_mass = PSD_in_mass(psd_fidas2_05092021, diameters,type_mean_diam='log_mean') #in microgramos/m³




###Comparison between fidas
############## SELECT TYPE OF PLOT ################################
########################################################################################################
def type_plot(x):
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    if x == 1:
        hours = md.HourLocator(interval=2) #interval=2 means mark every two hours at 00min
        dateFmt = md.DateFormatter('%d%b %H:%M')
        xlocator = md.HourLocator(interval=1) #interval=1 means mark every hour

    if x == 2:
        hours = md.DayLocator(interval=2) #mark every day at 00min
        dateFmt = md.DateFormatter('%d%b')
        xlocator = md.HourLocator(byhour=[0]) #Limits the datetimes to those whose hours are equal to 12

    if x == 3:
        hours = md.MinuteLocator(interval=30)
        dateFmt = md.DateFormatter('%d%b %H:%M')
        xlocator = md.MinuteLocator(byminute=[0, 15, 30, 45], interval=1)
    return hours, dateFmt, xlocator
############################################################################################################

def plot_variables(dataframe1,dataframe2,name_var,units_var,x, path_folder,name_plot):
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    hours, dateFmt, xlocator = type_plot(x)
    fig, ax3 = plt.subplots()
    #plt.scatter(L01.index, L01, label='L at 1m', marker='.',s=2, color='red')
    #plt.scatter(L03.index, L03, label='L at 3m', marker='.',s=2, color='orange')
    plt.plot(dataframe1.index, dataframe1[name_var], '.-', markersize=4, label=(name_var+'_Fidas1'), color='red')
    plt.plot(dataframe2.index, dataframe2[name_var], '.-', markersize=4, label=(name_var+'_Fidas2'), color='blue')
    #plt.plot(dataframe.index, L03, '.-', markersize=2, label='L at 3m', color='orange')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=16, markerscale=4)
    plt.rc('ytick', labelsize=17)
    # plt.title('Info')
    plt.ylabel((name_var + units_var),fontsize=18)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    #plt.xticks(rotation=30)
    ax3.set_xlim(dataframe1.index[0], dataframe1.index[len(dataframe1.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    plt.tight_layout()
    fig.set_size_inches(16, 10)
    fig.savefig(path_folder + name_plot)

path_folder = '/home/Earth/cgonzal6/Documents/Cristina/iceland/Graphs/'
day_name= '9_11Aug'
plot_variables(psd_fidas1_09082021,psd_fidas2_09082021,'Cn','(cm⁻³)',1, path_folder, 'Total_cn_particles_'+ day_name+'2021.png')
plot_variables(psd_fidas1_09082021_mass,psd_fidas2_09082021_mass,'Cn_mass','(μgm⁻³)',1, path_folder, 'Total_cn_mass_'+ day_name+'2021.png')

day_name= '4Sept'
plot_variables(psd_fidas1_04092021,psd_fidas2_04092021,'Cn','(cm⁻³)',1, path_folder, 'Total_cn_particles_'+ day_name+'2021.png')
plot_variables(psd_fidas1_04092021_mass,psd_fidas2_04092021_mass,'Cn_mass','(μgm⁻³)',1, path_folder, 'Total_cn_mass_'+ day_name+'2021.png')

day_name= '5Sept'
plot_variables(psd_fidas1_05092021,psd_fidas2_05092021,'Cn','(cm⁻³)',1, path_folder, 'Total_cn_particles_'+ day_name+'2021.png')
plot_variables(psd_fidas1_05092021_mass,psd_fidas2_05092021_mass,'Cn_mass','(μgm⁻³)',1, path_folder, 'Total_cn_mass_'+ day_name+'2021.png')

# we transform Particles/cm³ to Particles/m³
psd_fidas1_04092021=psd_fidas1_04092021* pow(10, 6)
psd_fidas1_05092021=psd_fidas1_05092021* pow(10, 6)
psd_fidas1_09082021=psd_fidas1_09082021* pow(10, 6)
psd_fidas2_04092021=psd_fidas2_04092021* pow(10, 6)
psd_fidas2_05092021=psd_fidas2_05092021* pow(10, 6)
psd_fidas2_09082021=psd_fidas2_09082021* pow(10, 6)

##15min avg
psd_fidas2_09082021_avg15min = psd_fidas2_09082021.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
psd_fidas2_09082021_mass_avg15min = psd_fidas2_09082021_mass.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00

psd_fidas1_09082021_avg15min = psd_fidas1_09082021.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
psd_fidas1_09082021_mass_avg15min = psd_fidas1_09082021_mass.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00


psd_fidas2_04092021_avg15min = psd_fidas2_04092021.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
psd_fidas2_04092021_mass_avg15min = psd_fidas2_04092021_mass.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00

psd_fidas1_04092021_avg15min = psd_fidas1_04092021.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
psd_fidas1_04092021_mass_avg15min = psd_fidas1_04092021_mass.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00

psd_fidas2_05092021_avg15min = psd_fidas2_05092021.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
psd_fidas2_05092021_mass_avg15min = psd_fidas2_05092021_mass.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00

psd_fidas1_05092021_avg15min = psd_fidas1_05092021.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
psd_fidas1_05092021_mass_avg15min = psd_fidas1_05092021_mass.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00

day_name= '9_11Aug'
plot_variables(psd_fidas1_09082021_avg15min,psd_fidas2_09082021_avg15min,'Cn','(m⁻³)',1, path_folder, 'Total_cn_particles_'+ day_name+'2021_avg15.png')
plot_variables(psd_fidas1_09082021_mass_avg15min,psd_fidas2_09082021_mass_avg15min,'Cn_mass','(μgm⁻³)',1, path_folder, 'Total_cn_mass_'+ day_name+'2021_avg15.png')

day_name= '4Sept'
plot_variables(psd_fidas1_04092021_avg15min,psd_fidas2_04092021_avg15min,'Cn','(m⁻³)',1, path_folder, 'Total_cn_particles_'+ day_name+'2021_avg15.png')
plot_variables(psd_fidas1_04092021_mass_avg15min,psd_fidas2_04092021_mass_avg15min,'Cn_mass','(μgm⁻³)',1, path_folder, 'Total_cn_mass_'+ day_name+'2021_avg15.png')

day_name= '5Sept'
plot_variables(psd_fidas1_05092021_avg15min,psd_fidas2_05092021_avg15min,'Cn','(m⁻³)',1, path_folder, 'Total_cn_particles_'+ day_name+'2021_avg15.png')
plot_variables(psd_fidas1_05092021_mass_avg15min,psd_fidas2_05092021_mass_avg15min,'Cn_mass','(μgm⁻³)',1, path_folder, 'Total_cn_mass_'+ day_name+'2021_avg15.png')


dlogd = [(math.log(diameters.diam_max.iloc[idx] * pow(10, -6)) - math.log(diameters.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters))]

##Mean of the period with the same inlet 4sept
psd_fidas1_4sept_avg_dlogd,psd_fidas1_4sept_avg_dlogd_norm,se_psd_fidas1_4sept_avg_dlogd,se_psd_fidas1_4sept_avg_dlogd_norm,nb_samples_fidas1_4sept=PSD_mean(
    psd_fidas1_04092021_avg15min, dlogd,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_fidas2_4sept_avg_dlogd,psd_fidas2_4sept_avg_dlogd_norm,se_psd_fidas2_4sept_avg_dlogd,se_psd_fidas2_4sept_avg_dlogd_norm,nb_samples_fidas2_4sept=PSD_mean(
    psd_fidas2_04092021_avg15min, dlogd,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_fidas1_mass_4sept_avg_dlogd,psd_fidas1_mass_4sept_avg_dlogd_norm,se_psd_fidas1_mass_4sept_avg_dlogd,se_psd_fidas1_mass_4sept_avg_dlogd_norm,nb_samples_fidas1_mass_4sept=PSD_mean(
    psd_fidas1_04092021_mass_avg15min, dlogd,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_fidas2_mass_4sept_avg_dlogd,psd_fidas2_mass_4sept_avg_dlogd_norm,se_psd_fidas2_mass_4sept_avg_dlogd,se_psd_fidas2_mass_4sept_avg_dlogd_norm,nb_samples_fidas2_mass_4sept=PSD_mean(
    psd_fidas2_04092021_mass_avg15min, dlogd,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

##Mean of the period with the same inlet 9aug
psd_fidas1_9aug_avg_dlogd,psd_fidas1_9aug_avg_dlogd_norm,se_psd_fidas1_9aug_avg_dlogd,se_psd_fidas1_9aug_avg_dlogd_norm,nb_samples_fidas1_9aug=PSD_mean(
    psd_fidas1_09082021_avg15min, dlogd,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_fidas2_9aug_avg_dlogd,psd_fidas2_9aug_avg_dlogd_norm,se_psd_fidas2_9aug_avg_dlogd,se_psd_fidas2_9aug_avg_dlogd_norm,nb_samples_fidas2_9aug=PSD_mean(
    psd_fidas2_09082021_avg15min, dlogd,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_fidas1_mass_9aug_avg_dlogd,psd_fidas1_mass_9aug_avg_dlogd_norm,se_psd_fidas1_mass_9aug_avg_dlogd,se_psd_fidas1_mass_9aug_avg_dlogd_norm,nb_samples_fidas1_mass_9aug=PSD_mean(
    psd_fidas1_09082021_mass_avg15min, dlogd,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_fidas2_mass_9aug_avg_dlogd,psd_fidas2_mass_9aug_avg_dlogd_norm,se_psd_fidas2_mass_9aug_avg_dlogd,se_psd_fidas2_mass_9aug_avg_dlogd_norm,nb_samples_fidas2_mass_9aug=PSD_mean(
    psd_fidas2_09082021_mass_avg15min, dlogd,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)





# We plot the PSD calculating averages, median and percentiles taking into account each bin
def plot_PSD_together_upper_lower_per_bin(psd_fidas1_4sept_avg_dlogd,psd_fidas2_4sept_avg_dlogd,psd_fidas1_4sept_avg_dlogd_norm,psd_fidas2_4sept_avg_dlogd_norm,psd_fidas1_mass_4sept_avg_dlogd,psd_fidas2_mass_4sept_avg_dlogd,psd_fidas1_mass_4sept_avg_dlogd_norm,psd_fidas2_mass_4sept_avg_dlogd_norm,diameters,label1,label2,path_folder, name):
    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,
                                                  gridspec_kw={'hspace': 0.07})
    mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
                np.log(diameters.diam_max) - np.log(diameters.diam_min))

    # Subplot particles
    ax1.plot(mean_log_diam, psd_fidas1_4sept_avg_dlogd, '.-', markersize=4, label=label1,
             color='red')
    ax1.plot(mean_log_diam, psd_fidas2_4sept_avg_dlogd, '.-', markersize=4, label=label2,
             color='blue')
    #ax1.plot(diameters_welas, welas1_7_avg_dlogd, '.-', markersize=4, label=label3,
    #         color='orange')
    #ax1.plot(diameters_welas, welas2_7_avg_dlogd, '.-', markersize=4, label=label4,
    #         color='green')
    #ax1.plot(diameters_welas, welas3_7_avg_dlogd, '.-', markersize=4, label=label5,
    #         color='yellow')
    ax1.legend(loc='upper center',
               bbox_to_anchor=(1.1, 1.3), fontsize=14, fancybox=False, shadow=False, ncol=4)
    ax1.set_ylabel('dN/dlogd (# m⁻³)', fontsize=18, labelpad=-1)
    ax1.set_xlim(0.18, 43)
    # ax1.set_ylim(bottom=1 * pow(10, 3), top=4 * pow(10, 8))
    # ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=16)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')

    # Subplot particles
    ax2.plot(mean_log_diam, psd_fidas1_4sept_avg_dlogd_norm, '.-', markersize=4,
             label=label1, color='red')
    ax2.plot(mean_log_diam, psd_fidas2_4sept_avg_dlogd_norm, '.-', markersize=4,
             label=label2, color='blue')
    #ax2.plot(diameters_welas, welas1_7_avg_dlogd_norm, '.-', markersize=4, label=label3,
    #         color='orange')
    #ax2.plot(diameters_welas, welas2_7_avg_dlogd_norm, '.-', markersize=4, label=label4,
    #         color='green')
    #ax2.plot(diameters_welas, welas3_7_avg_dlogd_norm, '.-', markersize=4, label=label5,
    #         color='yellow')
    ax2.set_xlim(0.18, 43)
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax2.set_ylabel('Norm. dN/dlogd', fontsize=18, labelpad=-1)
    # ax2.set_ylim(bottom=1 * pow(10, -5), top=0.2)
    # ax1.set_ylim(bottom=0, top = 13)
    # ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=16)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xscale('log')
    ax2.set_yscale('log')

    # Subplot mass
    ax3.plot(mean_log_diam, psd_fidas1_mass_4sept_avg_dlogd, '.-', markersize=4,
             label=label1, color='red')
    ax3.plot(mean_log_diam, psd_fidas2_mass_4sept_avg_dlogd, '.-', markersize=4,
             label=label2, color='blue')
    #ax3.plot(diameters_welas, welas1_7_mass_avg_dlogd, '.-', markersize=4, label=label3,
    #         color='orange')
    #ax3.plot(diameters_welas, welas2_7_mass_avg_dlogd, '.-', markersize=4, label=label4,
    #         color='green')
    #ax3.plot(diameters_welas, welas3_7_mass_avg_dlogd, '.-', markersize=4, label=label5,
    #         color='yellow')
    ax3.set_xlim(0.18, 43)
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax3.set_ylabel('dM/dlogd (μgm⁻³)', fontsize=18, labelpad=-1)
    # ax3.set_ylim(bottom=1 * pow(10, -2), top=50 * pow(10, 3))
    # ax1.set_ylim(bottom=0, top = 13)
    ax3.set_xlabel('Mean diameter (µm)', fontsize=18)
    plt.rc('ytick', labelsize=16)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.xaxis.set_minor_locator(AutoMinorLocator())
    ax3.set_xscale('log')
    ax3.set_yscale('log')
    ax3.tick_params(axis='x', labelsize=16)

    # Subplot mass
    ax4.plot(mean_log_diam, psd_fidas1_mass_4sept_avg_dlogd_norm, '.-', markersize=4,
             label=label1, color='red')
    ax4.plot(mean_log_diam, psd_fidas2_mass_4sept_avg_dlogd_norm, '.-', markersize=4,
             label=label2, color='blue')
    #ax4.plot(diameters_welas, welas1_7_mass_avg_dlogd_norm, '.-', markersize=4, label=label3,
    #         color='orange')
    #ax4.plot(diameters_welas, welas2_7_mass_avg_dlogd_norm, '.-', markersize=4, label=label4,
    #      color='green')
    #ax4.plot(diameters_welas, welas3_7_mass_avg_dlogd_norm, '.-', markersize=4, label=label5,
    #         color='yellow')
    ax4.set_xlim(0.18, 43)
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax4.legend(framealpha=1, frameon=True, fontsize=13, markerscale=2, loc='best')
    ax4.set_ylabel('Norm. dM/dlogd', fontsize=18, labelpad=-1)
    # ax4.set_ylim(bottom=0.5 * pow(10, -6), top=9 * pow(10, -2))
    # ax1.set_ylim(bottom=0, top = 13)
    ax4.set_xlabel('Mean diameter (µm)', fontsize=18)
    plt.rc('ytick', labelsize=16)
    ax4.grid(b=True, which='major', color='k', linestyle='-')
    ax4.grid(b=True, which='minor', color='grey', linestyle='--')
    ax4.yaxis.set_minor_locator(AutoMinorLocator())
    ax4.set_xscale('log')
    ax4.set_yscale('log')
    ax4.tick_params(axis='x', labelsize=16)

    fig2.set_size_inches(13, 9)
    fig2.savefig(path_folder + name)


plot_PSD_together_upper_lower_per_bin(psd_fidas1_4sept_avg_dlogd,psd_fidas2_4sept_avg_dlogd,psd_fidas1_4sept_avg_dlogd_norm,psd_fidas2_4sept_avg_dlogd_norm,psd_fidas1_mass_4sept_avg_dlogd,psd_fidas2_mass_4sept_avg_dlogd,psd_fidas1_mass_4sept_avg_dlogd_norm,psd_fidas2_mass_4sept_avg_dlogd_norm,diameters,'Fidas1 4th Sept','Fidas2 4th Sept',path_folder,'PSD_fidas1_vs_fidas2_same_inlet_4sept.png')
plot_PSD_together_upper_lower_per_bin(psd_fidas1_9aug_avg_dlogd,psd_fidas2_9aug_avg_dlogd,psd_fidas1_9aug_avg_dlogd_norm,psd_fidas2_9aug_avg_dlogd_norm,psd_fidas1_mass_9aug_avg_dlogd,psd_fidas2_mass_9aug_avg_dlogd,psd_fidas1_mass_9aug_avg_dlogd_norm,psd_fidas2_mass_9aug_avg_dlogd_norm,diameters,'Fidas1 9th Aug','Fidas2 9th Aug',path_folder,'PSD_fidas1_vs_fidas2_same_inlet_9aug.png')


def calculate_tot_particles_per_size(psd_fidas1_04092021_avg15min,psd_fidas2_04092021_avg15min,cn_or_cmass):
    #We calculate the total amount of particles up to 1 micron Bins 0 (diam_mean=0.40705microns) to 12 (diam_mean=0.965microns) (both included)
    psd_fidas1_04092021_avg15min[cn_or_cmass+'_1']=psd_fidas1_04092021_avg15min.iloc[:,0:12+1].sum(axis=1,min_count=1)
    psd_fidas2_04092021_avg15min[cn_or_cmass + '_1'] = psd_fidas2_04092021_avg15min.iloc[:, 0:12 + 1].sum(axis=1,min_count=1)

    #We calculate the total amount of particles up to 2.5 micron Bins 0 (diam_mean=0.40705microns) to 25 (diam_mean=2.459microns) (both included)
    psd_fidas1_04092021_avg15min[cn_or_cmass+'_2.5'] = psd_fidas1_04092021_avg15min.iloc[:, 0:25 + 1].sum(axis=1,min_count=1)
    psd_fidas2_04092021_avg15min[cn_or_cmass+'_2.5'] = psd_fidas2_04092021_avg15min.iloc[:, 0:25 + 1].sum(axis=1,min_count=1)

    #We calculate the total amount of particles up to 10 micron Bins 0 (diam_mean=0.40705microns) to 44 (diam_mean=9.65microns) (both included)
    psd_fidas1_04092021_avg15min[cn_or_cmass+'_10'] = psd_fidas1_04092021_avg15min.iloc[:, 0:44 + 1].sum(axis=1,min_count=1)
    psd_fidas2_04092021_avg15min[cn_or_cmass+'_10'] = psd_fidas2_04092021_avg15min.iloc[:, 0:44 + 1].sum(axis=1,min_count=1)

    #We calculate the total amount of particles up to 20 micron Bins 0 (diam_mean=0.40705microns) to 54 (diam_mean=19.82microns) (both included)
    psd_fidas1_04092021_avg15min[cn_or_cmass+'_20'] = psd_fidas1_04092021_avg15min.iloc[:, 0:54 + 1].sum(axis=1,min_count=1)
    psd_fidas2_04092021_avg15min[cn_or_cmass+'_20'] = psd_fidas2_04092021_avg15min.iloc[:, 0:54 + 1].sum(axis=1,min_count=1)
    #We calculate the total amount of particles up to 30 micron Bins 0 (diam_mean=0.40705microns) to 60 (diam_mean=30.52microns) (both included)
    psd_fidas1_04092021_avg15min[cn_or_cmass+'_30']=psd_fidas1_04092021_avg15min.iloc[:,0:60+1].sum(axis=1,min_count=1)
    psd_fidas2_04092021_avg15min[cn_or_cmass+'_30'] = psd_fidas2_04092021_avg15min.iloc[:, 0:60 + 1].sum(axis=1,min_count=1)
    return psd_fidas1_04092021_avg15min,psd_fidas2_04092021_avg15min

psd_fidas1_09082021_avg15min,psd_fidas2_09082021_avg15min=calculate_tot_particles_per_size(psd_fidas1_09082021_avg15min,psd_fidas2_09082021_avg15min,'Cn')
psd_fidas1_09082021_mass_avg15min,psd_fidas2_09082021_mass_avg15min=calculate_tot_particles_per_size(psd_fidas1_09082021_mass_avg15min,psd_fidas2_09082021_mass_avg15min,'Cn_mass')

psd_fidas1_04092021_avg15min,psd_fidas2_04092021_avg15min=calculate_tot_particles_per_size(psd_fidas1_04092021_avg15min,psd_fidas2_04092021_avg15min,'Cn')
psd_fidas1_04092021_mass_avg15min,psd_fidas2_04092021_mass_avg15min=calculate_tot_particles_per_size(psd_fidas1_04092021_mass_avg15min,psd_fidas2_04092021_mass_avg15min,'Cn_mass')

psd_fidas1_05092021_avg15min,psd_fidas2_05092021_avg15min=calculate_tot_particles_per_size(psd_fidas1_05092021_avg15min,psd_fidas2_05092021_avg15min,'Cn')
psd_fidas1_05092021_mass_avg15min,psd_fidas2_05092021_mass_avg15min=calculate_tot_particles_per_size(psd_fidas1_05092021_mass_avg15min,psd_fidas2_05092021_mass_avg15min,'Cn_mass')

def plot_Cn_per_intervals(dataframe1,dataframe2,name_var0,name_var1,name_var2,name_var3,name_var4,name_var5,units_var,x, path_folder,name_plot):
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    hours, dateFmt, xlocator = type_plot(x)
    fig, ax3 = plt.subplots()
    #plt.scatter(L01.index, L01, label='L at 1m', marker='.',s=2, color='red')
    #plt.scatter(L03.index, L03, label='L at 3m', marker='.',s=2, color='orange')
    plt.plot(dataframe1.index, dataframe1[name_var0], '.-', markersize=4, label=(name_var0+'_Fidas1'), color='black')
    plt.plot(dataframe2.index, dataframe2[name_var0], '.-', markersize=4, label=(name_var0+'_Fidas2'), color='grey')
    plt.plot(dataframe1.index, dataframe1[name_var1], '.-', markersize=4, label=(name_var1+'_Fidas1'), color='brown')
    plt.plot(dataframe2.index, dataframe2[name_var1], '.-', markersize=4, label=(name_var1+'_Fidas2'), color='orange')
    plt.plot(dataframe1.index, dataframe1[name_var2], '.-', markersize=4, label=(name_var2+'_Fidas1'), color='magenta')
    plt.plot(dataframe2.index, dataframe2[name_var2], '.-', markersize=4, label=(name_var2+'_Fidas2'), color='pink')
    plt.plot(dataframe1.index, dataframe1[name_var3], '.-', markersize=4, label=(name_var3+'_Fidas1'), color='darkgreen')
    plt.plot(dataframe2.index, dataframe2[name_var3], '.-', markersize=4, label=(name_var3+'_Fidas2'), color='lime')
    plt.plot(dataframe1.index, dataframe1[name_var4], '.-', markersize=4, label=(name_var4+'_Fidas1'), color='darkblue')
    plt.plot(dataframe2.index, dataframe2[name_var4], '.-', markersize=4, label=(name_var4+'_Fidas2'), color='blue')
    plt.plot(dataframe1.index, dataframe1[name_var5], '.-', markersize=4, label=(name_var5+'_Fidas1'), color='darkred')
    plt.plot(dataframe2.index, dataframe2[name_var5], '.-', markersize=4, label=(name_var5+'_Fidas2'), color='red')
    #plt.plot(dataframe.index, L03, '.-', markersize=2, label='L at 3m', color='orange')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=16, markerscale=4)
    plt.rc('ytick', labelsize=17)
    # plt.title('Info')
    plt.ylabel((name_var5 + units_var),fontsize=18)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    #plt.xticks(rotation=30)
    ax3.set_xlim(dataframe1.index[0], dataframe1.index[len(dataframe1.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    plt.tight_layout()
    fig.set_size_inches(16, 10)
    fig.savefig(path_folder + name_plot)

day_name= '4Sept'
plot_Cn_per_intervals(psd_fidas1_04092021_avg15min,psd_fidas2_04092021_avg15min,'Cn_1','Cn_2.5','Cn_10','Cn_20','Cn_30','Cn','(m⁻³)',1, path_folder, 'cn_per_intervals_'+ day_name+'2021_avg15.png')
plot_Cn_per_intervals(psd_fidas1_04092021_mass_avg15min,psd_fidas2_04092021_mass_avg15min,'Cn_mass_1','Cn_mass_2.5','Cn_mass_10','Cn_mass_20','Cn_mass_30','Cn_mass','(μgm⁻³)',1, path_folder, 'cn_mass_per_intervals_'+ day_name+'2021_avg15.png')








###We aggregate by two,three or four the intervals once the PSD has been transformed to mass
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


if aggreg_int == True:
    psd_fidas1_avg15, psd_fidas2_avg15, diameters_int = aggregation_intervals(psd_fidas1_avg15, psd_fidas2_avg15,
                                                                              diameters, nb_group_int=4, last_col=True)

    psd_fidas1_avg15_mass, psd_fidas2_avg15_mass, diameters_int = aggregation_intervals(psd_fidas1_avg15_mass,
                                                                                        psd_fidas2_avg15_mass,
                                                                                        diameters, nb_group_int=4,
                                                                                        last_col=True)
else:
    diameters_int = diameters


def lamda_and_random_dev_calc(local,limit_lambda,aggreg_int):
    #If limit_lamda==True we limit lambda to the maximum value obtained for the bins with R^2>0.95
    if local==True:
        common_path = '/home/cgonzal6/Documents'
    else:
        common_path = '/esarchive/scratch/cgonzal6'

    ##Fidas1 15min calibration day
    path = common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_fidas1_15avg_20191001_101500_filtered.nc'
    psd_fidas1_avg15, diameters = open_psd_level2_netcdf(path)
    psd_fidas1_avg15 = psd_fidas1_avg15.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

    ##Fidas2 15min avg calibration day
    path = common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_fidas2_15avg_20191001_101500_filtered.nc'
    psd_fidas2_avg15, diameters = open_psd_level2_netcdf(path)
    psd_fidas2_avg15 = psd_fidas2_avg15.replace(-9999, np.nan)  # This is to replace all the -9999 by nans


    #We eliminate bins below 0.20 because all values are zero and above 19.109 micras
    psd_fidas1_avg15 = psd_fidas1_avg15.iloc[:, 10:73]
    psd_fidas1_avg15= psd_fidas1_avg15.T.reset_index(drop=True).T
    psd_fidas2_avg15 = psd_fidas2_avg15.iloc[:, 10:73]
    psd_fidas2_avg15 = psd_fidas2_avg15.T.reset_index(drop=True).T
    diameters = diameters[10:73].reset_index(drop=True)

    #We transform psd from number to mass in micrograms/m³
    psd_fidas1_avg15['Cn'] = psd_fidas1_avg15.iloc[:, 0:(psd_fidas1_avg15.shape[1])].sum(axis=1,min_count=1)
    psd_fidas1_avg15_mass = PSD_in_mass(psd_fidas1_avg15, diameters,'log_mean')
    psd_fidas1_avg15=psd_fidas1_avg15*pow(10, 6)#we transform Particles/cm³ to Particles/m³

    psd_fidas2_avg15['Cn'] = psd_fidas2_avg15.iloc[:, 0:(psd_fidas2_avg15.shape[1])].sum(axis=1,min_count=1)
    psd_fidas2_avg15_mass = PSD_in_mass(psd_fidas2_avg15, diameters,'log_mean')
    psd_fidas2_avg15=psd_fidas2_avg15*pow(10, 6)#we transform Particles/cm³ to Particles/m³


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

    if aggreg_int==True:
        psd_fidas1_avg15, psd_fidas2_avg15, diameters_int=aggregation_intervals(psd_fidas1_avg15, psd_fidas2_avg15,
                                  diameters, nb_group_int=4, last_col=True)

        psd_fidas1_avg15_mass, psd_fidas2_avg15_mass, diameters_int=aggregation_intervals(psd_fidas1_avg15_mass, psd_fidas2_avg15_mass,
                                  diameters, nb_group_int=4, last_col=True)
    else:
        diameters_int=diameters

    #We calculate Cn and Cn_mass
    psd_fidas1_avg15['Cn'] = psd_fidas1_avg15.iloc[:, 0:(psd_fidas1_avg15.shape[1])].sum(axis=1, min_count=1)
    psd_fidas1_avg15_mass['Cn_mass'] = psd_fidas1_avg15_mass.iloc[:, 0:(psd_fidas1_avg15_mass.shape[1])].sum(axis=1, min_count=1)

    psd_fidas2_avg15['Cn'] = psd_fidas2_avg15.iloc[:, 0:(psd_fidas2_avg15.shape[1])].sum(axis=1, min_count=1)
    psd_fidas2_avg15_mass['Cn_mass'] = psd_fidas2_avg15_mass.iloc[:, 0:(psd_fidas2_avg15_mass.shape[1])].sum(axis=1, min_count=1)

    #Alternative option. We transform to mass once we have the integrated size distr. in number
    #psd_fidas1_avg15_mass2 = PSD_in_mass(psd_fidas1_avg15/pow(10, 6), diameters_int,'log_mean')
    #psd_fidas2_avg15_mass2 = PSD_in_mass(psd_fidas2_avg15/pow(10, 6), diameters_int, 'log_mean')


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

    lambdas_new_nb, correlations_nb=lambda_corr_calc(psd_fidas1_avg15,psd_fidas2_avg15,diameters_int,plots=False)
    lambdas_new_mass, correlations_mass=lambda_corr_calc(psd_fidas1_avg15_mass,psd_fidas2_avg15_mass,diameters_int,plots=False)

    #lambdas in mass calculated directly from the integrated size distr. in number
    #lambdas_new_mass2, correlations_new2=lambda_corr_calc(psd_fidas1_avg15_mass2,psd_fidas2_avg15_mass2,diameters_int,plots=False)

    #plt.figure()
    #plt.xticks(fontsize=22)
    #plt.yticks(fontsize=22)
    #plt.plot(diameters_int.diam_mean, lambdas_new_mass,
    #         label='lambda=F2_lower_mass/F1_upper_mass. Transf. orig. size dist. to mass and then integrat.',color='red',linewidth=2)
    #plt.plot(diameters_int.diam_mean, lambdas_new_mass2,
    #         label='lambda=F2_lower_mass/F1_upper_mass. Transf. integ. nb size dist. directly to mass',color='cyan',linewidth=2)
    #plt.plot(diameters_int.diam_mean, lambdas_new_nb, label='lambda=F2_lower_nb/F1_upper_nb',color='darkgreen',linewidth=2)
    #plt.legend(fontsize=22)
    #plt.grid()
    #plt.ylabel('Lambda',fontsize=24)
    #plt.xlabel('Mean diameter',fontsize=24)

    #fig, (ax2, ax1) = plt.subplots(1, 2)
    #ax1.plot(diameters_int.diam_mean[1:], correlations_nb[1:], '.-', color='green',label='Nb.')
    #ax1.plot(diameters_int.diam_mean[1:], correlations_mass[1:], '.-', color='black', label='Mass')
    #ax1.grid()
    #ax1.tick_params(axis='both', labelsize=16)
    #ax1.legend()
    #ax1.set_ylabel('Pearson coefficient (r)', fontsize=18)
    #ax1.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=18)

    #ax2.plot(diameters_int.diam_mean[1:], lambdas_new_nb[1:], '.-', color='green', label='Nb.')
    #ax2.plot(diameters_int.diam_mean[1:], lambdas_new_mass[1:], '.-', color='black', label='Mass ')
    #ax2.legend()
    #ax2.tick_params(axis='both', labelsize=16)
    #ax2.grid()
    #ax2.set_ylabel('λ', fontsize=18)
    #ax2.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=18)
    #fig.text(0.05, 0.89, '(a)', fontsize=18)
    #fig.text(0.50, 0.89, '(b)', fontsize=18)

    #colors_n = ['#00008B', '#104E8B', '#436EEE', '#63B8FF', '#76EEC6', '#EEC900', '#CD8162', '#8B5A00', '#8B2323',
    #            'grey', 'black', 'yellow', 'olive', 'magenta', 'darkgreen', 'pink']
    #plt.figure()
    #plt.xticks(fontsize=15)
    #plt.yticks(fontsize=15)
    #plt.grid(zorder=1)
    #for i in range(len(diameters_int)):
    #    if i==0:
    #        continue
    #    print(diameters_int)
    #    plt.scatter(psd_fidas1_avg15.iloc[:, i], psd_fidas2_avg15.iloc[:, i],
    #                label='Mean diam.=' + "{:.2f}".format(diameters_int.diam_mean[i])+'µm', color=colors_n[i], zorder=10)
    #plt.plot(np.linspace(psd_fidas1_avg15.iloc[:, :-1].min().min(), psd_fidas1_avg15.iloc[:, :-1].max().max(), 1000),np.linspace(psd_fidas1_avg15.iloc[:, :-1].min().min(), psd_fidas1_avg15.iloc[:, :-1].max().max(), 1000),label='x=y')
    #plt.xlabel('FidasU (# m⁻³)', fontsize=18)
    #plt.ylabel('FidasL (# m⁻³)', fontsize=18)
    #plt.xscale('log')
    #plt.yscale('log')
    #plt.legend()

    #plt.figure()
    #plt.xticks(fontsize=18)
    #plt.yticks(fontsize=18)
    #plt.grid(zorder=1)
    #for i in range(len(diameters_int)):
    #    if i == 0:
    #        continue
    #    print(diameters_int)
    #    plt.scatter((psd_fidas1_avg15.iloc[:, :-1] * lambdas_new_nb).iloc[:, i], psd_fidas2_avg15.iloc[:, i],
    #                label='Mean diam.=' + "{:.2f}".format(diameters_int.diam_mean[i]) + 'µm', color=colors_n[i],
    #                zorder=10)
    #plt.plot(np.linspace((psd_fidas1_avg15.iloc[:, :-1] * lambdas_new_nb).min().min(),
    #                     (psd_fidas1_avg15.iloc[:, :-1] * lambdas_new_nb).max().max(), 1000),
    #         np.linspace((psd_fidas1_avg15.iloc[:, :-1] * lambdas_new_nb).min().min(),
    #                     (psd_fidas1_avg15.iloc[:, :-1] * lambdas_new_nb).max().max(), 1000))

    #plt.xlabel('FidasU corrected (# m⁻³)', fontsize=15)
    #plt.ylabel('FidasL (# m⁻³)', fontsize=15)
    #plt.xscale('log')
    #plt.yscale('log')
    #plt.legend()


    ###Step 2
    #We correct upper fidas data during the intercomparison period using lamda=F2_lower/F1_upper.
    #We have two options now:
    #1) limiting lambda to the maximum value obtained for the bins with R^2>0.95
    #2) not limiting

    def std_random_dev(psd_fidas1_avg15,lambdas_ne,diameters,limit_lambda,nb_or_mass):
        # nb_or_mass='nb' #lambda refers to number
        # nb_or_mass='mass' #lambda refers to mass
        lambdas_new=copy.deepcopy(lambdas_ne)
        if limit_lambda==True:
            #Only the last two bins show R²<0.95
            #Excluding the last two bins the highest value of abs(lambda-1)=0.07094051
            #therefore if we want to limit lambda to the maximum value obtained for the bins with R^2>0.95
            #We will consider a lambda of 1.07094051 for last two bins in terms of number
            # We will consider a lambda of 1.06704363 for last two bins in terms of mass
            if nb_or_mass=='nb':
                lambdas_new[-2]=1.07094051
                lambdas_new[-1] =1.07094051
            else:
                lambdas_new[-2]=1.06704363
                lambdas_new[-1] =1.06704363

        #plt.figure()
        #plt.xticks(fontsize=26)
        #plt.yticks(fontsize=26)
        #plt.plot(diameters.diam_mean, lambdas_new, '.-',
        #         label='lamda=Fidas2/Fidas1 15min avg 1/10/2019 10UTC- 2/10/2019 8UTC')
        # plt.plot(diameters.diam_mean,lambdas,'.-',label='lamda=Fidas1/Fidas2 15min avg 1/10/2019 10UTC- 2/10/2019 8UTC')
        #plt.legend()
        #plt.ylabel('Lamda',fontsize=26)
        #plt.xlabel('Mean_diameter',fontsize=26)
        #plt.grid()

        #plt.figure()
        #plt.xticks(fontsize=18)
        #plt.yticks(fontsize=18)
        #plt.plot(diameters.diam_mean[3:], lambdas_new[3:], '.-', color='black', )
        #plt.grid()
        #plt.ylabel('λ', fontsize=18)
        #plt.xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=18)


        psd_fidas1_avg15_corrected=psd_fidas1_avg15.iloc[:,:-1]*lambdas_new
        #psd_fidas1_avg15_mass_corrected=psd_fidas1_avg15_mass.iloc[:,:-1]*lambdas_new

        lambda_recalculated_timestep=pd.DataFrame()
        for i in range(psd_fidas1_avg15_corrected.shape[1]):
            lambda_recalculated_timestep[i]=np.array(psd_fidas2_avg15.iloc[:,i])/np.array(psd_fidas1_avg15_corrected.iloc[:,i])

        #lambda_recalculated_timestep_minus1=lambda_recalculated_timestep-1
        #lambda_recalculated_std=lambda_recalculated_timestep_minus1.std(axis=0)

        lambda_recalculated_timestep.replace(np.inf,np.nan,inplace=True)
        lambda_recalculated_std=lambda_recalculated_timestep.std(axis=0)


        #plt.figure()
        #plt.xticks(fontsize=24)
        #plt.yticks(fontsize=24)
        #plt.plot(diameters.diam_mean, lambda_recalculated_std, '.-',
        #         label='Std random dev for each bin')
        # plt.plot(diameters.diam_mean,lambdas,'.-',label='lamda=Fidas1/Fidas2 15min avg 1/10/2019 10UTC- 2/10/2019 8UTC')
        #plt.legend()
        #plt.ylabel('Std random dev for each bin',fontsize=24)
        #plt.xlabel('Mean_diameter',fontsize=24)
        #plt.grid()
        return lambda_recalculated_std,lambdas_new

    lambda_recalculated_std,lambdas_new_nb=std_random_dev(psd_fidas1_avg15, lambdas_new_nb, diameters_int, limit_lambda,nb_or_mass='nb')
    lambda_recalculated_std_mass,lambdas_new_mass=std_random_dev(psd_fidas1_avg15, lambdas_new_mass, diameters_int, limit_lambda,nb_or_mass='mass')


    def std_random_dev_by_mass_(psd_fidas1_avg1,psd_fidas2_avg1,lambdas_ne,aggreg_int,nb_or_mass):
        # nb_or_mass='nb' #lambda refers to number
        # nb_or_mass='mass' #lambda refers to mass
        lambdas_new=copy.deepcopy(lambdas_ne)
        psd_fidas1_avg15=copy.deepcopy(psd_fidas1_avg1)
        psd_fidas2_avg15 = copy.deepcopy(psd_fidas2_avg1)

        psd_fidas1_avg15_corrected=psd_fidas1_avg15.iloc[:,:-1]*lambdas_new
        #psd_fidas1_avg15_mass_corrected=psd_fidas1_avg15_mass.iloc[:,:-1]*lambdas_new

        lambda_recalculated_timestep=pd.DataFrame()
        for i in range(psd_fidas1_avg15_corrected.shape[1]):
            lambda_recalculated_timestep[i]=np.array(psd_fidas2_avg15.iloc[:,i])/np.array(psd_fidas1_avg15_corrected.iloc[:,i])
        lambda_recalculated_timestep.index=psd_fidas1_avg15_corrected.index
        lambda_recalculated_timestep.replace(np.inf, np.nan, inplace=True)

        if nb_or_mass=='nb' and aggreg_int==True:
            intervals_mass=[10**3,10**4,10**5,10**6,10**7]
        elif nb_or_mass=='nb' and aggreg_int==False:
            intervals_mass=[10**2,10**3,10**4,10**5,10**6,10**7]
        elif (nb_or_mass=='mass' and aggreg_int==True):
            intervals_mass = [10 ** (-1), 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3]
        else:
            intervals_mass = [10**(-2),10 ** (-1), 10 ** 0, 10 ** 1, 10 ** 2]

        lambda_recalculated_per_mass = list(range(len(intervals_mass)-1))
        lambda_recalculated_std_per_mass= list(range(len(intervals_mass)-1))
        for s in range(len(lambda_recalculated_per_mass)):
            lambda_recalculated_per_mass[s] = pd.DataFrame(
                np.zeros([len(psd_fidas1_avg15_corrected), len(psd_fidas1_avg15_corrected.columns)]) * np.nan)
            lambda_recalculated_per_mass[s].index = psd_fidas1_avg15_corrected.index
            for i in range(psd_fidas1_avg15_corrected.shape[1]):
                lambda_recalculated_per_mass[s][i]=lambda_recalculated_timestep[i][(psd_fidas1_avg15_corrected[i] > intervals_mass[s]) & (psd_fidas1_avg15_corrected[i] < intervals_mass[s+1])]
            #plt.figure()
            #plt.plot(lambda_recalculated_per_mass[s],label=s)
            #plt.legend()
            #print(lambda_recalculated_per_mass[s].max().max())
            #lambda_recalculated_per_mass_minus1=(lambda_recalculated_per_mass[s]) #(lambda_recalculated_per_mass[s]-1)
            #lambda_recalculated_std_per_mass[s]=np.nanstd((lambda_recalculated_per_mass[s]).to_numpy(),ddof=1)

            lambda_recalculated_per_mass_minus1=(lambda_recalculated_per_mass[s]-1)**2 #(lambda_recalculated_per_mass[s]-1)
            lambda_recalculated_std_per_mass[s] = np.sqrt((np.nansum(lambda_recalculated_per_mass_minus1))/(lambda_recalculated_per_mass_minus1.count().sum()-1))

            lambda_recalculated_std_per_mass = [x for x in lambda_recalculated_std_per_mass]

        intervals_mass_geom_mean = []
        for i in range(len(intervals_mass)):
            if i==(len(intervals_mass)-1):
                break
            intervals_mass_geom_mean.append(np.sqrt(intervals_mass[i]*intervals_mass[i+1]))

        #Now we make a linear regression in order to create a function of sigma and Cn
        x_1 = sm.add_constant(np.log(intervals_mass_geom_mean))
        res1 = sm.OLS(endog=np.log(lambda_recalculated_std_per_mass), exog=x_1).fit()
        print(res1.summary())
        slope = res1.params[1]
        intercept = res1.params[0]
        a=np.exp(intercept)
        b=slope
        if aggreg_int==True:
            fig, (ax1, ax2) = plt.subplots(1, 2)
            ax2.scatter(intervals_mass_geom_mean,lambda_recalculated_std_per_mass,label='')
            ax2.set_ylabel('$\sigma_{r}$',fontsize=18)
            if nb_or_mass=='nb':
                x = np.linspace(0, 9.5*10**8, 10000000)
                ax2.set_xlabel('FidasU$_{corr.}$ (# m⁻³)', fontsize=18)
            else:
                x = np.linspace(0, 5200, 1000000)
                ax2.set_xlabel('FidasU$_{corr.}$ (μgm⁻³)', fontsize=18)

            ax2.scatter(x, x ** slope * np.exp(intercept), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
            if nb_or_mass=='nb':
                # regression equations
                ax2.text(10**4, 5*10**0,
                         '$\sigma_{r}$=(%.2e)c$_{u}$$^{%.2f}$, R$^2$=%.2f' % (np.exp(intercept), slope, res1.rsquared),
                         color='#EE9A00',
                         size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, -0.310
            else:
                ax2.text(10**1,10**(0) ,
                         '$\sigma_{r}$=(%.2e)FidasU$_{corr.}$$^{%.2f}$, R$^2$=%.2f' % (np.exp(intercept), slope, res1.rsquared),
                         color='#EE9A00',
                         size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, -0.310

            ax2.set_xscale('log')
            ax2.set_yscale('log')
            ax2.tick_params(axis='both', labelsize=16)
            ax2.grid(zorder=1)
            #In reality we are interested in a and b
            # where sigma=a*Cn**b

            colors_n = ['#00008B', '#104E8B', '#436EEE', '#63B8FF', '#76EEC6', '#EEC900', '#CD8162', '#8B5A00', '#8B2323',
                        'grey', 'black', 'yellow', 'olive', 'magenta', 'darkgreen', 'pink']

            ax1.tick_params(axis='both', labelsize=16)
            ax1.grid(zorder=1)
            for i in range(len(diameters_int)):
                if i == 0:
                    continue
                print(diameters_int)
                ax1.scatter(psd_fidas1_avg15_corrected.iloc[:, i], psd_fidas2_avg15.iloc[:, i],
                            label='Mean diam.=' + "{:.2f}".format(diameters_int.diam_mean[i]) + 'µm', color=colors_n[i],
                            zorder=10)
            ax1.plot(np.linspace(psd_fidas1_avg15_corrected.iloc[:, :-1].min().min(),
                                 psd_fidas1_avg15_corrected.iloc[:, :-1].max().max(), 1000),
                     np.linspace(psd_fidas1_avg15_corrected.iloc[:, :-1].min().min(),
                                 psd_fidas1_avg15_corrected.iloc[:, :-1].max().max(), 1000), label='x=y')
            ax1.set_xlabel('FidasU$_{corr.}$ (# m⁻³)', fontsize=18)
            ax1.set_ylabel('FidasL (# m⁻³)', fontsize=18)
            ax1.set_xscale('log')
            ax1.set_yscale('log')
            ax1.legend()
            fig.text(0.03, 0.92, '(a)', fontsize=18)
            fig.text(0.53, 0.92, '(b)', fontsize=18)

        return a,b,psd_fidas1_avg15_corrected,lambda_recalculated_per_mass

    a_nb,b_nb,psd_fidas1_avg15_corrected,lambda_recalculated_per_nb=std_random_dev_by_mass_(psd_fidas1_avg15,psd_fidas2_avg15,lambdas_new_nb,aggreg_int,nb_or_mass='nb')
    a_mass, b_mass,psd_fidas1_avg15_mass_corrected,lambda_recalculated_per_mass = std_random_dev_by_mass_(psd_fidas1_avg15_mass,psd_fidas2_avg15_mass, lambdas_new_mass,aggreg_int,nb_or_mass='mass')

    if aggreg_int==True:
        colors_n = ['#00008B', '#104E8B', '#436EEE', '#63B8FF', '#76EEC6', '#EEC900', '#CD8162', '#8B5A00', '#8B2323',
                    'grey', 'black', 'yellow', 'olive', 'magenta', 'darkgreen', 'pink']
        fig, (ax1, ax2) = plt.subplots(1, 2)
        ax1.tick_params(axis='both', labelsize=16)
        ax1.grid(zorder=1)
        for i in range(len(diameters_int)):
            if i == 0:
                continue
            print(diameters_int)
            ax1.scatter(psd_fidas1_avg15_corrected.iloc[:, i], psd_fidas2_avg15.iloc[:, i],
                        label='Mean diam.=' + "{:.2f}".format(diameters_int.diam_mean[i]) + 'µm', color=colors_n[i],
                        zorder=10)
        ax1.plot(np.linspace(psd_fidas1_avg15_corrected.iloc[:, :-1].min().min(),
                             psd_fidas1_avg15_corrected.iloc[:, :-1].max().max(), 1000),
                 np.linspace(psd_fidas1_avg15_corrected.iloc[:, :-1].min().min(),
                             psd_fidas1_avg15_corrected.iloc[:, :-1].max().max(), 1000), label='x=y')
        ax1.set_xlabel('FidasU$_{corr.}$ (# m⁻³)', fontsize=18)
        ax1.set_ylabel('FidasL (# m⁻³)', fontsize=18)
        ax1.set_xscale('log')
        ax1.set_yscale('log')
        ax1.legend()

        ax2.tick_params(axis='both', labelsize=16)
        ax2.grid(zorder=1)
        for i in range(len(diameters_int)):
            if i == 0:
                continue
            print(diameters_int)
            ax2.scatter(psd_fidas1_avg15_mass_corrected.iloc[:, i], psd_fidas2_avg15_mass.iloc[:, i],
                        label='Mean diam.=' + "{:.2f}".format(diameters_int.diam_mean[i]) + 'µm', color=colors_n[i],
                        zorder=10)
        ax2.plot(np.linspace(psd_fidas1_avg15_mass_corrected.iloc[:, :-1].min().min(),
                             psd_fidas1_avg15_mass_corrected.iloc[:, :-1].max().max(), 1000),
                 np.linspace(psd_fidas1_avg15_mass_corrected.iloc[:, :-1].min().min(),
                             psd_fidas1_avg15_mass_corrected.iloc[:, :-1].max().max(), 1000), label='x=y')
        ax2.set_xlabel('FidasU$_{corr.}$ (μgm⁻³)', fontsize=18)
        ax2.set_ylabel('FidasL (μgm⁻³)', fontsize=18)
        ax2.set_xscale('log')
        ax2.set_yscale('log')
        ax2.legend()
        fig.text(0.03, 0.92, 'a)', fontsize=18)
        fig.text(0.53, 0.92, 'b)', fontsize=18)


    return lambdas_new_nb,lambdas_new_mass,lambda_recalculated_std,lambda_recalculated_std_mass,a_nb,b_nb,a_mass,b_mass

