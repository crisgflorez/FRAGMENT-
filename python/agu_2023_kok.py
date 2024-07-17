#!/usr/bin/env python
#program updated on 7th sept 2022
import pandas as pd
import numpy as np
import datetime
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
from Open_netcdf_files import open_psd_netcdf,open_saltation_netcdf,open_psd_level2_netcdf, open_friction_vel_netcdf, open_datalogger_netcdf, open_any_netcdf
from collections import OrderedDict
from calculations_PSD import flux_uncert_wd_u_star_avg_with_norm,flux_uncert_wd_u_star_avg_norm,flux_uncert_wd_u_star_avg2,flux_total_uncert_wd_u_star_avg,flux_uncert_syst_wd_u_star_avg,flux_uncert_wd_u_star_avg,variable_classified_per_interval_ustar,dM_dlogd_kok2011,dN_dlogd_kok2011,flux_u_star_or_zeta_avg,psd_classified_per_interval_ustar,psd_u_star_or_zeta_avg,variable_classified_per_wd_per_interval_ustar,flux_wd_u_star_or_zeta_avg,psd_per_wind_direction_per_u_star_or_zeta,psd_wd_u_star_or_zeta_avg,psd_classified_per_wd,PSD_in_mass, PSD_mean,PSD_median,PSD_P10,PSD_P90, PSD_in_volume,vol_weighted_diameter,nb_weighted_diameter,variable_classified_per_wd
from plots_PSD import plot_PSD_together_upper_lower,plot_PSD_together_dust_fluxes,plot_total_dust_flux_nb_per_bin, plot_total_dust_flux_mass_per_bin, plot_total_dust_flux_nb, plot_total_dust_flux_mass, plot_comparison_total_dust_flux_nb
from matplotlib.pyplot import cm
import math
from plots_PSD import plot_mean_PSD_ustar_int,plot_total_nb_15min1h2h,plot_total_nb_15min
from matplotlib.ticker import AutoMinorLocator
from wind_direction_mean_functions import wind_components, wind_direction, mean_sdir
from plots_PSD import type_plot
from matplotlib import ticker, cm
import matplotlib.ticker as mticker
import matplotlib.ticker as mtick
from Dust_flux_calculations_final_v3 import calculations_dust_fluxes
from Dust_flux_calculations_Iceland import calculations_dust_fluxes_iceland
from matplotlib.ticker import AutoMinorLocator
import copy
from scipy.integrate import quad
import matplotlib as mpl
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr
from matplotlib.colors import LogNorm
from windrose_adapted import WindroseAxes, clean
from windrose_adapted import WindAxes
import statsmodels.formula.api as smf
import statsmodels.api as sm
from matplotlib.lines import Line2D
from lamda_for_uncertainty import lamda_and_random_dev_calc
from matplotlib.ticker import FormatStrFormatter
from glob import glob
from plots import plot_total_nb_15min

path_folder = '/home/Earth/cgonzal6/Documents/Cristina/iceland/new_graphs/'

plot_temp_rh_soil_humidity=False
plot_figfluxes_vs_u_star=False
plot_figfluxes_per_day=False

###We aggregate by two or three the intervals once the PSD has been transformed to mass
##this code is adapted to be used both for Morocco and Iceland
def aggregation_intervals(psd_dataframe_upper, psd_dataframe_lower, F_diffusive_nb, deposition_flux_nb_dry_dep,
                          diameters, nb_group_int, last_col,tot,campaign):
    #campaign can be "Morocco" or "Iceland"
    #nb_group_int: is the number of bins grouped
    psd_dataframe_upper_aggregate = pd.DataFrame()
    psd_dataframe_lower_aggregate = pd.DataFrame()
    F_diffusive_nb_aggregate = pd.DataFrame()
    deposition_flux_nb_dry_dep_aggregate = pd.DataFrame()
    diameters_aggregate_min = []
    diameters_aggregate_max = []
    if last_col == True:
        psd_dataframe_upper = psd_dataframe_upper.iloc[:, :-1]  # To not use last column that contains Cn
        psd_dataframe_lower = psd_dataframe_lower.iloc[:, :-1]
        F_diffusive_nb = F_diffusive_nb.iloc[:, :-1]
        deposition_flux_nb_dry_dep = deposition_flux_nb_dry_dep.iloc[:, :-1]
    for idx, i in enumerate(range(0, psd_dataframe_upper.shape[1], nb_group_int)):
        print(idx, i, psd_dataframe_upper.shape[1], nb_group_int)
        psd_dataframe_upper_aggregate[idx] = (psd_dataframe_upper.iloc[:, i:i + nb_group_int]).sum(axis=1, min_count=1)
        psd_dataframe_lower_aggregate[idx] = (psd_dataframe_lower.iloc[:, i:i + nb_group_int]).sum(axis=1, min_count=1)
        F_diffusive_nb_aggregate[idx] = (F_diffusive_nb.iloc[:, i:i + nb_group_int]).sum(axis=1, min_count=1)
        deposition_flux_nb_dry_dep_aggregate[idx] = (deposition_flux_nb_dry_dep.iloc[:, i:i + nb_group_int]).sum(axis=1,
                                                                                                                 min_count=1)
        diameters_aggregate_min.append(diameters.diam_min[i])
        if nb_group_int == 4 and i == 60:
            if campaign=='Morocco':
                diameters_aggregate_max.append(diameters.diam_max[i + nb_group_int - 2])
            else:
                diameters_aggregate_max.append(diameters.diam_max[len(diameters) - 1])
        else:
            diameters_aggregate_max.append(diameters.diam_max[i + nb_group_int - 1])

    diameters_aggregate = pd.DataFrame({'diam_min': diameters_aggregate_min, 'diam_max': diameters_aggregate_max})
    # We calculate mean_diameter for each interval
    # diameters['diam_mean'] = diameters.diam_min + ((diameters.diam_max - diameters.diam_min) / 2)
    diameters_aggregate['diam_mean'] = np.sqrt(diameters_aggregate.diam_min * diameters_aggregate.diam_max)
    psd_dataframe_upper_aggregate[tot] = psd_dataframe_upper_aggregate.iloc[:,
                                         0:(psd_dataframe_upper_aggregate.shape[1])].sum(axis=1, min_count=1)
    psd_dataframe_lower_aggregate[tot] = psd_dataframe_lower_aggregate.iloc[:,
                                         0:(psd_dataframe_lower_aggregate.shape[1])].sum(axis=1, min_count=1)
    F_diffusive_nb_aggregate[tot] = F_diffusive_nb_aggregate.iloc[:, 0:(F_diffusive_nb_aggregate.shape[1])].sum(axis=1,
                                                                                                                min_count=1)
    deposition_flux_nb_dry_dep_aggregate[tot] = deposition_flux_nb_dry_dep_aggregate.iloc[:,
                                                0:(deposition_flux_nb_dry_dep_aggregate.shape[1])].sum(axis=1,
                                                                                                       min_count=1)
    return psd_dataframe_upper_aggregate, psd_dataframe_lower_aggregate, F_diffusive_nb_aggregate, deposition_flux_nb_dry_dep_aggregate, diameters_aggregate

# Specify the path of the file that you want to open
common_path = '/esarchive/scratch/cgonzal6'
# We specify the frequency of the data (for instruments connected to datalogger 1 is always 1S) and the path where we have the netcdf files
Freq = '1S'
dat_nb = 1  # dat_nb=1 refers to datalogger1 and dat_nb=2 refers to datalogger2

################### DATA FROM ICELAND ################################
#Friction velocity from Iceland
path_u = common_path + '/FRAGMENT_ICELAND/data_organized/lev2/friction_vel/u_star_law_3dsonics.nc'
u_star_law_iceland = open_friction_vel_netcdf(path_u)
u_star_law_iceland = u_star_law_iceland.replace(-9999, np.nan)
#z0 from Iceland
path_z0 = common_path + '/FRAGMENT_ICELAND/data_organized/lev2/friction_vel/z0_law_3dsonics.nc'
z0_law_iceland = open_friction_vel_netcdf(path_z0)
z0_law_iceland = z0_law_iceland.replace(-9999, np.nan)
#L from Iceland
path_L_law = common_path + '/FRAGMENT_ICELAND/data_organized/lev2/friction_vel/L_law_3dsonics.nc'
L_law_iceland = open_friction_vel_netcdf(path_L_law)
L_law_iceland = L_law_iceland.replace(-9999, np.nan)
#Wind speed from Iceland
Freq = '1S'
dat_nb = 1  # dat_nb=1 refers to datalogger1 and dat_nb=2 refers to datalogger2
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/2dsonics/wspd.nc'  # Path where it is the wind speed file
wspd = open_datalogger_netcdf(path, Freq, dat_nb)
wspd = wspd.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
#Wind direction from Iceland
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/2dsonics/sdir.nc'  # Path where it is the wind direction file
sdir = open_datalogger_netcdf(path, Freq, dat_nb)
sdir = sdir.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
# We calculate the wind components for each height at 1s resolution
wind_comp_004 = wind_components(wspd.wspd004, sdir.sdir004)
wind_comp_008 = wind_components(wspd.wspd008, sdir.sdir008)
wind_comp_02 = wind_components(wspd.wspd02, sdir.sdir02)
wind_comp_05 = wind_components(wspd.wspd05, sdir.sdir05)
wind_comp_10 = wind_components(wspd.wspd10, sdir.sdir10)
wind_comp = pd.concat([wind_comp_004, wind_comp_008, wind_comp_02, wind_comp_05, wind_comp_10], axis=1)
wind_comp.columns = ['U_004', 'V_004', 'U_008', 'V_008', 'U_02', 'V_02', 'U_05', 'V_05', 'U_10', 'V_10']
del wind_comp_02, wind_comp_008, wind_comp_004, wind_comp_10, wind_comp_05,wspd
sdir_avg15min_iceland = mean_sdir(wind_comp)  # We calculate 15min avg wind direction of 2 sonics

######## TEMPERATURE ##########
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/rtd_temp/t.nc'  # Path where it is the temperature file
t = open_datalogger_netcdf(path, Freq, dat_nb)
t = t.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

######## TEMPERATURE 0.5m ##########
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/temp_rh/t005.nc'  # Path where it is the temperature at 0,5m file
t005 = open_datalogger_netcdf(path, Freq, dat_nb)
t005 = t005.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

######## RELATIVE HUMIDITY 0.5m ##########
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/temp_rh/rh005.nc'  # Path where it is the relative humidity at 0.5m file
rh005 = open_datalogger_netcdf(path, Freq, dat_nb)
rh005 = rh005.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev2/santris/ICE21_2021'
#### SALTATION FLUX ######
Q = pd.DataFrame()
Q_avg15min = pd.DataFrame()
dmean_1min = pd.DataFrame()
dmean_15min = pd.DataFrame()
for j in range(8,10):
    mes = "%02d" % (j)
    if j==8:
        day_ini=8
        day_fin=31
    else:
        day_ini=1
        day_fin=5
    for i in range(day_ini, day_fin+1):
        dia = "%02d" % (i)
        whole_path = path + mes+ dia + '_saltation_flux.nc'
        if i==28 and j==8:
            continue
        Q_daily, Q_avg15min_daily, dmean1min_daily, dmean_avg15min_daily = open_saltation_netcdf(whole_path)
        print(whole_path)
        Q = Q.append(Q_daily)
        Q_avg15min = Q_avg15min.append(Q_avg15min_daily)
        dmean_1min = dmean_1min.append(dmean1min_daily)
        dmean_15min = dmean_15min.append(dmean_avg15min_daily)
##### SOIL HUMIDITY1######
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/reflectometers/smch1.nc'  # Path where it is the smch1 file
smch1 = open_datalogger_netcdf(path, Freq, dat_nb)
smch1 = smch1.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
##### SOIL HUMIDITY2######
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/reflectometers/smch2.nc'  # Path where it is the smch2 file
smch2 = open_datalogger_netcdf(path, Freq, dat_nb)
smch2 = smch2.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
##### SOIL HUMIDITY3######
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/reflectometers/smcv.nc'  # Path where it is the smcv file
smcv = open_datalogger_netcdf(path, Freq, dat_nb)
smcv = smcv.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

################ 15 MIN AVG FOR FILES FROM DATALOGGER 1 #########################
# We do a 15-min average
smch1_avg15min = smch1.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
smch2_avg15min = smch2.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
smcv_avg15min = smcv.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
t_avg15min = t.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
t005_avg15min = t005.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
rh005_avg15min = rh005.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00

#Fidas data from Iceland
limit_int=True #we remove part of the intervals in the PSD

###Fidas 1_ upper level2 Iceland
path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev2/fidas1_upper/psd_upper_15avg_20210811_173000.nc'
psd_dataframe_upper_15avg_iceland, diameters_fidas_iceland=open_psd_netcdf(path)
psd_dataframe_upper_15avg_iceland= psd_dataframe_upper_15avg_iceland.replace(-9999, np.nan)

###Fidas 2_ lower level2 Iceland
path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev2/fidas2_lower/psd_lower_15avg_20210811_173000.nc'
psd_dataframe_lower_15avg_iceland, diameters_fidas_iceland=open_psd_netcdf(path)
psd_dataframe_lower_15avg_iceland= psd_dataframe_lower_15avg_iceland.replace(-9999, np.nan)

diameters_fidas_iceland['diam_mean']=np.sqrt(diameters_fidas_iceland.diam_min*diameters_fidas_iceland.diam_max)

##For some applications we want to limit the size intervals
# 0.48 to 42.16microns. Fidas is not efficient below 0.48 microns
if limit_int == True:
    psd_dataframe_upper_15avg_iceland = psd_dataframe_upper_15avg_iceland.iloc[:, 3:]
    psd_dataframe_upper_15avg_iceland = psd_dataframe_upper_15avg_iceland.T.reset_index(drop=True).T
    psd_dataframe_lower_15avg_iceland = psd_dataframe_lower_15avg_iceland.iloc[:, 3:]
    psd_dataframe_lower_15avg_iceland = psd_dataframe_lower_15avg_iceland.T.reset_index(drop=True).T
    diameters_fidas_iceland = diameters_fidas_iceland[3:].reset_index(drop=True)

# We calculate the total number of particles
psd_dataframe_upper_15avg_iceland['Cn'] = psd_dataframe_upper_15avg_iceland.iloc[:, 0:(psd_dataframe_upper_15avg_iceland.shape[1])].sum(axis=1, min_count=1)
psd_dataframe_lower_15avg_iceland['Cn'] = psd_dataframe_lower_15avg_iceland.iloc[:, 0:(psd_dataframe_lower_15avg_iceland.shape[1])].sum(axis=1, min_count=1)

method='original_diameters' #can be also 'Yue' or 'Jeronimo' or 'original_diameters
#dust_shape can be 'sphere' or shape='ellipsoid'
dust_shape='ellipsoid'
ref_ind=3
correction_fidasU=False #We correct fidas upper according to lambdas
# We load diffusive fluxes
VDDP1,cte_uncert,F_diffusive_nb_without_heavy_correction_ice, F_diffusive_mass_without_heavy_correction_ice, diameters_ice,deposition_flux_mass_dry_dep_ice,deposition_flux_nb_dry_dep_ice=calculations_dust_fluxes_iceland(correction_fidasU,method,dust_shape,ref_ind,diameters_fidas_iceland,psd_dataframe_upper_15avg_iceland,psd_dataframe_lower_15avg_iceland,u_star_law_iceland,L_law_iceland,z0_law_iceland)

#We do not correct the heavy particle
F_diffusive_nb_iceland=F_diffusive_nb_without_heavy_correction_ice
F_diffusive_mass_iceland=F_diffusive_mass_without_heavy_correction_ice
F_diffusive_nb_iceland['Cn'] = F_diffusive_nb_iceland.iloc[:, 0:(F_diffusive_nb_iceland.shape[1])].sum(axis=1, min_count=1)
F_diffusive_mass_iceland['Cn_mass'] = F_diffusive_mass_iceland.iloc[:, 0:(F_diffusive_mass_iceland.shape[1])].sum(axis=1, min_count=1)

# We transform psd from number to mass in micrograms/m³
psd_dataframe_upper_15avg_iceland_mass = PSD_in_mass(psd_dataframe_upper_15avg_iceland, diameters_fidas_iceland, 'log_mean')
psd_dataframe_upper_15avg_iceland = psd_dataframe_upper_15avg_iceland * pow(10, 6)  # we transform Particles/cm³ to Particles/m³

# We transform psd from number to mass in micrograms/m³
psd_dataframe_lower_15avg_iceland_mass = PSD_in_mass(psd_dataframe_lower_15avg_iceland, diameters_fidas_iceland, 'log_mean')
psd_dataframe_lower_15avg_iceland = psd_dataframe_lower_15avg_iceland * pow(10, 6)  # we transform Particles/cm³ to Particles/m³


interval_of_study_start = '2021-08-11 17:30:00'
interval_of_study_end = '2021-09-04 11:00:00'
u_star_law_iceland = u_star_law_iceland.loc[interval_of_study_start:interval_of_study_end]
z0_law_iceland = z0_law_iceland.loc[interval_of_study_start:interval_of_study_end]
psd_dataframe_upper_15avg_iceland= psd_dataframe_upper_15avg_iceland.loc[interval_of_study_start:interval_of_study_end]
psd_dataframe_upper_15avg_iceland_mass = psd_dataframe_upper_15avg_iceland_mass.loc[interval_of_study_start:interval_of_study_end]
psd_dataframe_lower_15avg_iceland = psd_dataframe_lower_15avg_iceland.loc[interval_of_study_start:interval_of_study_end]
psd_dataframe_lower_15avg_iceland_mass = psd_dataframe_lower_15avg_iceland_mass.loc[interval_of_study_start:interval_of_study_end]
sdir_avg15min_iceland = sdir_avg15min_iceland.loc[interval_of_study_start:interval_of_study_end]
F_diffusive_nb_iceland = F_diffusive_nb_iceland.loc[interval_of_study_start:interval_of_study_end]
F_diffusive_mass_iceland = F_diffusive_mass_iceland.loc[interval_of_study_start:interval_of_study_end]

Q_avg15min = Q_avg15min.loc[interval_of_study_start:interval_of_study_end]
dmean_15min=dmean_15min.loc[interval_of_study_start:interval_of_study_end]
# We have less values of Q because data finish on 29sept at 23:45h so we add nans until 1oct 8h
Q_avg15min = Q_avg15min.reindex(
    pd.date_range(start=u_star_law_iceland.index[0], end=u_star_law_iceland.index[-1],
                  freq='900s'))  # Filling the gaps with NaN
dmean_15min = dmean_15min.reindex(
    pd.date_range(start=u_star_law_iceland.index[0], end=u_star_law_iceland.index[-1],
                  freq='900s'))  # Filling the gaps with NaN

sandblasting_eff = pd.DataFrame((F_diffusive_mass_iceland.Cn_mass / 10 ** (9)) / (Q_avg15min.Q_santri4_bf))
sandblasting_eff.iloc[(np.where(sandblasting_eff < 0))[0]] = np.nan

smch1_avg15min = smch1_avg15min.loc[interval_of_study_start:interval_of_study_end]
smch2_avg15min = smch2_avg15min.loc[interval_of_study_start:interval_of_study_end]
smcv_avg15min = smcv_avg15min.loc[interval_of_study_start:interval_of_study_end]
t_avg15min = t_avg15min.loc[interval_of_study_start:interval_of_study_end]
t005_avg15min = t005_avg15min.loc[interval_of_study_start:interval_of_study_end]
rh005_avg15min = rh005_avg15min.loc[interval_of_study_start:interval_of_study_end]

###We aggregate by four the intervals once the PSD has been transformed to mass
psd_dataframe_upper_aggregate_iceland, psd_dataframe_lower_aggregate_iceland, F_diffusive_nb_aggregate_iceland,deposition_flux_nb_dry_dep_aggregate_iceland, diameters_aggreg_iceland = aggregation_intervals(
    psd_dataframe_upper_15avg_iceland,
    psd_dataframe_lower_15avg_iceland, F_diffusive_nb_iceland,deposition_flux_nb_dry_dep_ice, diameters_fidas_iceland, nb_group_int=4, last_col=True,tot='Cn',campaign='Iceland')
psd_dataframe_upper_mass_aggregate_iceland, psd_dataframe_lower_mass_aggregate_iceland, F_diffusive_mass_aggregate_iceland,deposition_flux_mass_dry_dep_aggregate_iceland, diameters_aggreg_iceland = aggregation_intervals(
    psd_dataframe_upper_15avg_iceland_mass,
    psd_dataframe_lower_15avg_iceland_mass, F_diffusive_mass_iceland, deposition_flux_mass_dry_dep_ice,diameters_fidas_iceland, nb_group_int=4, last_col=True,tot='Cn_mass',campaign='Iceland')

dlogd_iceland_integ = [(math.log(diameters_aggreg_iceland.diam_max.iloc[idx] * pow(10, -6)) - math.log(
    diameters_aggreg_iceland.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters_aggreg_iceland))]

def temp_rh_soil_humidity(t_avg15min, t005_avg15min, rh005_avg15min, smch1_avg15min, smch2_avg15min, smcv_avg15min, x,
                          path_folder):
    # fig, ax3 = plt.subplots()
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    hours, dateFmt, xlocator = type_plot(x)
    fig, (ax1, ax2, ax4, ax7) = plt.subplots(4, sharex=True, gridspec_kw={'hspace': 0.09})

    # Subplot air temperature
    ax1.plot(t_avg15min.index, t_avg15min['t01'], label='Temp. 1m', color=(252 / 255, 209 / 255, 197 / 255))
    ax1.plot(t_avg15min.index, t_avg15min['t02'], label='Temp. 2m', color=(178 / 255, 178 / 255, 178 / 255))
    ax1.plot(t_avg15min.index, t_avg15min['t04'], label='Temp. 4m', color=(128 / 255, 205 / 255, 193 / 255))
    ax1.plot(t_avg15min.index, t_avg15min['t08'], label='Temp. 8m', color=(153 / 255, 0 / 255, 2 / 255))
    ax1.set_ylabel('Temperature (º)', fontsize=14)
    ax1.set_ylim(bottom=0, top=30)
    # ax2.margins(0)
    leg = ax1.legend(framealpha=0.8, frameon=True, fontsize=12, markerscale=7, loc='best', ncol=4)
    leg_lines = leg.get_lines()
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    # plt.xticks(rotation=30)
    ax1.set_xlim(t_avg15min.index[0], t_avg15min.index[len(t_avg15min.index) - 1])
    ax1.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    # Subplot temp and relative humidity at 0.5m
    ax3 = ax2.twinx()
    ax3.set_ylabel('RH (%)', fontsize=14)
    ax3.set_yticks(np.linspace(40, 100, 13))
    ax3.set_ylim(40, 100)
    # ax3.yaxis.set_minor_locator(AutoMinorLocator())
    lns2 = ax3.plot(rh005_avg15min.index, rh005_avg15min['rh005'], label='Rel. Hum. 0.5m', color='blue')
    lns1 = ax2.plot(t005_avg15min.index, t005_avg15min['t005'], label='Temp. 0.5m', color='orange')
    lns = lns1 + lns2
    labs = [l.get_label() for l in lns]
    ax2.legend(lns, labs, loc='upper right', fontsize=12, markerscale=4, ncol=2)  # Legend
    ax2.set_ylabel('Temperature (º)', fontsize=14)
    plt.rc('ytick', labelsize=13)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    # plt.xticks(rotation=30)
    ax2.set_yticks(np.linspace(0, 30, 13))
    ax2.set_ylim(0, 30)
    # ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xlim(rh005_avg15min.index[0], rh005_avg15min.index[len(rh005_avg15min.index) - 1])
    ax2.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax2.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax2.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    # Subplot soil humidity horizontal sensors
    ax4.plot(smch1_avg15min.index, smch1_avg15min['smch1'], label='VWC1', color=(252 / 255, 209 / 255, 197 / 255))
    ax4.plot(smch2_avg15min.index, smch2_avg15min['smch2'], label='VWC2', color=(128 / 255, 205 / 255, 193 / 255))
    # ax4.plot(smcv_avg15min.index, smcv_avg15min['smcv'], label='VWC3', color=(153 / 255, 0 / 255, 2 / 255))
    ax4.set_ylabel('VWC (%)', fontsize=14)
    # ax4.set_ylim(bottom=0, top=0.27)
    # ax2.margins(0)
    leg = ax4.legend(framealpha=0.5, frameon=True, fontsize=12, markerscale=7, loc='best', ncol=3)
    leg_lines = leg.get_lines()
    ax4.grid(b=True, which='major', color='k', linestyle='-')
    ax4.grid(b=True, which='minor', color='grey', linestyle='--')
    ax4.set_xlim(smch1_avg15min.index[0], smch1_avg15min.index[len(smch1_avg15min.index) - 1])
    ax4.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax4.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax4.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    # Subplot soil humidity vertical sensors
    ax7.plot(smcv_avg15min.index, smcv_avg15min['smcv'], label='VWC3', color=(153 / 255, 0 / 255, 2 / 255))
    ax7.set_ylabel('VWC (%)', fontsize=14)
    # ax7.set_ylim(bottom=10, top=45)
    # ax2.margins(0)
    leg = ax7.legend(framealpha=0.8, frameon=True, fontsize=12, markerscale=7, loc='best', ncol=1)
    leg_lines = leg.get_lines()
    ax7.yaxis.set_minor_locator(AutoMinorLocator())
    ax7.grid(b=True, which='major', color='k', linestyle='-')
    ax7.grid(b=True, which='minor', color='grey', linestyle='--')
    # plt.xticks(rotation=30)
    ax7.set_xlim(t_avg15min.index[0], t_avg15min.index[len(t_avg15min.index) - 1])
    ax7.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax7.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax7.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    ax7.tick_params(axis='x', labelsize=18)
    for index, label in enumerate(ax7.xaxis.get_ticklabels()):
        if index % 2 != 0:
            label.set_visible(False)
    fig.set_size_inches(16, 14)
    name = '/temp_rh_soil_humidity.png'
    fig.savefig(path_folder + name)


if plot_temp_rh_soil_humidity==True:
    temp_rh_soil_humidity(t_avg15min, t005_avg15min, rh005_avg15min, smch1_avg15min, smch2_avg15min, smcv_avg15min,
                          2,
                          path_folder)


def figfluxes_vs_u_star(u_star_la, color_variable_name,color_variable,F_diffusive_nb_ori, F_diffusive_n,F_diffusive_mass_ori, F_diffusive_mas, Q_avg15mi,dmean_15mi,
               common_vals, common_size_with_morocco, dir_w, name,name2, path_folder):
    # This figure has to be done with the integrated resolution of the bins (4 by 4)
    # select_wind_dir==True means we want to make the plot considering only one wind direction
    # dir_w=='mhamid'means we consider only wind direction coming from M'hamid'
    # common_vals==True means we consider exactly the same values of F and Q
    #F_diffusive_nb_ori and F_diffusive_mass_ori in original size bin resolution
    #F_diffusive_n and F_diffusive_mas in integrated size bin resolution
    #I use the integration of bins 4 by 4 but then in order to select the same size range as in Morocco
    #I recalculate the total amount of particles using the original size bin because in Morocco the last integrated bin had 3 bins instead of 4
    #if common_size_with_morocco==True this means we use the total amount of particles from 0.86 microns to 19.11microns
    #if common_size_with_morocco==False this means we use the total amount of particles from 0.86 microns to 27.38microns


    F_diffusive_mass_orig = copy.deepcopy(F_diffusive_mass_ori)
    F_diffusive_nb_orig = copy.deepcopy(F_diffusive_nb_ori)
    F_diffusive_mass = copy.deepcopy(F_diffusive_mas)
    F_diffusive_nb = copy.deepcopy(F_diffusive_n)
    dmean_15min = copy.deepcopy(dmean_15mi)
    # We remove the diffusive_flux values in which total net diffusive flux in mass and number is negative
    F_diffusive_mass.iloc[(np.where(F_diffusive_nb.Cn < 0))[0]] = np.nan
    F_diffusive_nb.iloc[(np.where(F_diffusive_mass.Cn_mass < 0))[0]] = np.nan
    F_diffusive_mass.iloc[(np.where(F_diffusive_mass.Cn_mass < 0))[0]] = np.nan
    F_diffusive_nb.iloc[(np.where(F_diffusive_nb.Cn < 0))[0]] = np.nan
    color_variable = copy.deepcopy(color_variable)
    Q_avg15min = copy.deepcopy(Q_avg15mi)
    u_star_law = copy.deepcopy(u_star_la)

    # We also select only the timesteps in which all the bins above the anthropogenic mode are positive
    # 1:14 means from diam_min=0.65microns to diam_max=27.38microns
    F_diffusive_nb.loc[
        F_diffusive_mass[(F_diffusive_mass.iloc[:, 1:14] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass.loc[
        F_diffusive_nb[(F_diffusive_nb.iloc[:, 1:14] <= 0).any(axis=1)].index] = np.nan
    # we filter the rest of the negative values
    F_diffusive_nb.loc[
        F_diffusive_nb[(F_diffusive_nb.iloc[:, 1:14] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass.loc[
        F_diffusive_mass[(F_diffusive_mass.iloc[:, 1:14] <= 0).any(axis=1)].index] = np.nan

    # We recalculate the total nb and mass of particles removing the first 2 bins in integrated size bin
    # So cn and cn_mass are the total amount of particles from 0.65microns to 27.38 microns in integrated size bin
    F_diffusive_nb.Cn = F_diffusive_nb.iloc[:, 1:14].sum(axis=1, min_count=1)
    F_diffusive_mass.Cn_mass = F_diffusive_mass.iloc[:, 1:14].sum(axis=1, min_count=1)

    # So cn and cn_mass are the total amount of particles from 0.65microns to 19.10 microns in original size bin to match Moroccan results
    F_diffusive_nb_orig.Cn = F_diffusive_nb_orig.iloc[:, 4:51].sum(axis=1, min_count=1)
    F_diffusive_mass_orig.Cn_mass = F_diffusive_mass_orig.iloc[:, 4:51].sum(axis=1, min_count=1)

    if common_vals == True:
        #common vals refers to coincident measurements between F and Q
        # We remove the diffusive_flux values in which saltation flux is nan
        # Be careful because sometimes we do not have a value of Q but we have a value of the diameter of the saltator
        #This is because Martina considered fluxes only if fit had r^2 > 0.5
        dmean_15min.iloc[Q_avg15min.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
        F_diffusive_mass.iloc[Q_avg15min.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
        Q_avg15min.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
        dmean_15min.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
        #We remove the periods in which I have determined that there is not F with the criteria of above 0.65microns and below 27.38microns
        F_diffusive_nb_orig.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
        F_diffusive_mass_orig.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan

    if common_size_with_morocco == True:
        F_diffusive_nb.Cn=F_diffusive_nb_orig.Cn
        F_diffusive_mass.Cn_mass=F_diffusive_mass_orig.Cn_mass

    sandblasting_eff = pd.DataFrame((F_diffusive_mass.Cn_mass / 10 ** (9)) / (Q_avg15min.Q_santri4_bf))

    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=False, sharey=False,
                                                  gridspec_kw={'hspace': 0.19})
    # We plot diffusive flux in microg/m²s versus u_star_law
    plt.rc('ytick', labelsize=15)
    plt.rc('xtick', labelsize=15)

    a = np.linspace(0, 360, 9)
    colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']

    b = []
    for i in colors_new_cmap:
        b.append(mpl.colors.to_hex(i))

    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        'Custom cmap', b, len(a) - 1)

    norm = mpl.colors.BoundaryNorm(a, len(a) - 1)

    ax1.minorticks_on()
    ax1.set_axisbelow(True)
    # sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=zeta_law.zeta_law, cmap=cmap, marker="*",
    #                 s=21, norm=norm, alpha=1, edgecolors='none')
    if color_variable_name=='Wind direction 2m (°)':
        sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=color_variable.sdir02, cmap=cmap, norm=norm,
                         marker="*",
                         s=50, alpha=1, edgecolors='none', zorder=33)
    elif color_variable_name=='Saltation flux (gm⁻¹s⁻¹)':
        sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=color_variable.Q_santri4_bf*1000, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
    elif color_variable_name=='Mean diameter of saltator (µm)':
        sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=color_variable.dmean_Q_santri4, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
    # sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=zeta_law.zeta_law, cmap=cmap, norm=norm,marker="*",
    #                 s=21,alpha=1, edgecolors='none',zorder=10)
    # We delete nan values because if not we can't apply linear regression
    # We remove the diffusive_flux values in which total net diffusive flux in mass is negative
    F_diffusive_mass2 = copy.deepcopy(F_diffusive_mass)
    u_star_law2 = copy.deepcopy(u_star_law)
    F_diffusive_mass2.iloc[u_star_law2.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    u_star_law2.iloc[F_diffusive_mass2.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
    F_diffusive_mass2 = F_diffusive_mass2.Cn_mass.dropna()
    u_star_law2 = u_star_law2.u_star_law.dropna()

    # We focus for u*>0.16
    #u_star_law2[u_star_law2 < 0.16] = np.nan
    #F_diffusive_mass2[u_star_law2.isna().to_numpy().nonzero()[0]] = np.nan
    F_diffusive_mass2 = F_diffusive_mass2.dropna()
    u_star_law2 = u_star_law2.dropna()
    fit = np.polyfit(np.log(u_star_law2), np.log(F_diffusive_mass2), 1)
    x = np.linspace(u_star_law2.min(), u_star_law2.max(), 1000000)
    ax1.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
    #print('F vs u* for u*>0.16m/s')
    print(fit)
    x_1 = sm.add_constant(np.log(u_star_law2))
    res1 = sm.OLS(endog=np.log(F_diffusive_mass2), exog=x_1).fit()
    slope = res1.params[0]
    print(res1.summary())
    ax1.text(0.011, 0.935,
             'F=(%.2e)u$_*^{%.2f}$, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=ax1.transAxes,
             color='black',
             size=17, bbox=dict(facecolor='white', edgecolor='none'),
             weight='bold')  # 0.011, 0.88 'F$_{{d}}$=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.1ms⁻¹'
    #F=(%.2e)u$_*^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f
    # We focus for u*>0.2
    # u_star_law2[u_star_law2 < 0.2] = np.nan
    # F_diffusive_mass2[u_star_law2.isna().to_numpy().nonzero()[0]] = np.nan
    # F_diffusive_mass2 = F_diffusive_mass2.dropna()
    # u_star_law2 = u_star_law2.dropna()
    # fit = np.polyfit(np.log(u_star_law2), np.log(F_diffusive_mass2), 1)
    # x = np.linspace(u_star_law2.min(), u_star_law2.max(), 1000000)
    # ax1.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
    # print('F vs u* for u*>0.2m/s')
    # print(fit)
    # x_1 = sm.add_constant(np.log(u_star_law2))
    # res1 = sm.OLS(endog=np.log(F_diffusive_mass2), exog=x_1).fit()
    # print(res1.summary())
    # ax1.text(0.011, 0.88,
    #          'F=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
    #          transform=ax1.transAxes,
    #          color='#EE9A00',
    #          size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 0.011, 0.81,

    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.set_ylabel('Diffusive flux (μgm⁻²s⁻¹)', fontsize=17)
    ax1.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    ax1.set_ylim(2 * 10 ** (0), 2 * 10 ** 4)
    # ax1.set_ylim(8 * 10 ** (-4), 1 * 10 ** 4)
    ax1.set_xlim(0.1, 0.7)
    ax1.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax1.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax1.set_axisbelow(True)
    ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')

    # We plot saltation flux in g/ms versus u_star_law. Data are in kg but for representation we use g so we multiply by 1000
    ax2.minorticks_on()
    if color_variable_name=='Wind direction 2m (°)':
        sc = ax2.scatter(u_star_law.u_star_law, Q_avg15min.Q_santri4_bf * 1000, c=color_variable.sdir02, cmap=cmap, norm=norm,
                         marker="*",
                         s=50, alpha=1, edgecolors='none', zorder=33)
    elif color_variable_name=='Saltation flux (gm⁻¹s⁻¹)':
        sc = ax2.scatter(u_star_law.u_star_law, Q_avg15min.Q_santri4_bf * 1000, c=color_variable.Q_santri4_bf*1000, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
    elif color_variable_name=='Mean diameter of saltator (µm)':
        sc = ax2.scatter(u_star_law.u_star_law, Q_avg15min.Q_santri4_bf * 1000, c=color_variable.dmean_Q_santri4, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5,zorder=33)

    Q_avg15min2 = copy.deepcopy(Q_avg15min)
    u_star_law4 = copy.deepcopy(u_star_law)
    Q_avg15min2.iloc[u_star_law4.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    u_star_law4.iloc[Q_avg15min2.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
    Q_avg15min2 = Q_avg15min2.Q_santri4_bf.dropna()
    u_star_law4 = u_star_law4.u_star_law.dropna()

    # We focus for u*>0.16
    #u_star_law4[u_star_law4 < 0.16] = np.nan
    #Q_avg15min2[u_star_law4.isna().to_numpy().nonzero()[0]] = np.nan
    Q_avg15min2 = Q_avg15min2.dropna()
    u_star_law4 = u_star_law4.dropna()
    fit = np.polyfit(np.log(u_star_law4), np.log(Q_avg15min2 * 1000), 1)
    x = np.linspace(u_star_law4.min(), u_star_law4.max(), 1000000)
    ax2.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
    #print('Q vs u* for u*>0.16')
    print(fit)
    x_1 = sm.add_constant(np.log(u_star_law4))
    res1 = sm.OLS(endog=np.log(Q_avg15min2 * 1000), exog=x_1).fit()
    print(res1.summary())
    ax2.text(1.211, 0.935,
             'Q=(%.2e)u$_*^{%.2f}$, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=ax1.transAxes,
             color='black',
             size=17, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, 0.88
    #'Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f'
    # # We focus for u*>0.2
    # u_star_law4[u_star_law4 < 0.2] = np.nan
    # Q_avg15min2[u_star_law4.isna().to_numpy().nonzero()[0]] = np.nan
    # Q_avg15min2 = Q_avg15min2.dropna()
    # u_star_law4 = u_star_law4.dropna()
    # fit = np.polyfit(np.log(u_star_law4), np.log(Q_avg15min2*1000), 1)
    # x = np.linspace(u_star_law4.min(), u_star_law4.max(), 1000000)
    # ax2.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
    # print('Q vs u* for u*>0.2')
    # print(fit)
    # x_1 = sm.add_constant(np.log(u_star_law4))
    # res1 = sm.OLS(endog=np.log(Q_avg15min2*1000), exog=x_1).fit()
    # print(res1.summary())
    # ax2.text(1.211, 0.88,
    #          'Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
    #          transform=ax1.transAxes,
    #          color='#EE9A00',
    #          size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, 0.81

    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_ylabel('Saltation flux (gm⁻¹s⁻¹)', fontsize=17)
    ax2.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    ax2.set_ylim(1 * 10 ** (-2), 10 ** 3)
    # ax2.set_ylim(1 * 10 ** (-5), 10 ** 0)
    ax2.set_xlim(0.1, 0.7)
    ax2.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax2.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax2.set_axisbelow(True)
    ax2.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax2.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax2.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax2.xaxis.grid(which='minor', color='gray', linestyle='dashed')

    if color_variable_name=='Wind direction 2m (°)':
        sc = ax3.scatter(u_star_law.u_star_law, sandblasting_eff, c=color_variable.sdir02, cmap=cmap, norm=norm,
                         marker="*",
                         s=50, alpha=1, edgecolors='none', zorder=33)
    elif color_variable_name=='Saltation flux (gm⁻¹s⁻¹)':
        sc = ax3.scatter(u_star_law.u_star_law, sandblasting_eff, c=color_variable.Q_santri4_bf*1000, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
    elif color_variable_name=='Mean diameter of saltator (µm)':
        sc = ax3.scatter(u_star_law.u_star_law, sandblasting_eff, c=color_variable.dmean_Q_santri4, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
    sandblasting_eff2 = copy.deepcopy(sandblasting_eff)
    u_star_law5 = copy.deepcopy(u_star_law)
    sandblasting_eff2.iloc[u_star_law5.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    u_star_law5.iloc[sandblasting_eff2[0].isna().to_numpy().nonzero()[0], :] = np.nan
    sandblasting_eff2 = sandblasting_eff2[0].dropna()
    u_star_law5 = u_star_law5.u_star_law.dropna()

    # We focus for u*>0.16
    #u_star_law5[u_star_law5 < 0.16] = np.nan
    #sandblasting_eff2[u_star_law5.isna().to_numpy().nonzero()[0]] = np.nan
    sandblasting_eff2 = sandblasting_eff2.dropna()
    u_star_law5 = u_star_law5.dropna()
    fit = np.polyfit(np.log(u_star_law5), np.log(sandblasting_eff2), 1)
    x = np.linspace(u_star_law5.min(), u_star_law5.max(), 1000000)
    ax3.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
    #print('F/Q vs u* for u*>0.16m/s')
    print(fit)
    x_1 = sm.add_constant(np.log(u_star_law5))
    res1 = sm.OLS(endog=np.log(sandblasting_eff2), exog=x_1).fit()
    print(res1.summary())
    ax3.text(0.011, -0.25,
             'F/Q=(%.2e)u$_*^{%.2f}$, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=ax1.transAxes,
             color='black',
             size=17, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 0.011, -0.307
    #'F/Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f'
    # # We focus for u*>0.2
    # u_star_law5[u_star_law5 < 0.2] = np.nan
    # sandblasting_eff2[u_star_law5.isna().to_numpy().nonzero()[0]] = np.nan
    # sandblasting_eff2 = sandblasting_eff2.dropna()
    # u_star_law5 = u_star_law5.dropna()
    # fit = np.polyfit(np.log(u_star_law5), np.log(sandblasting_eff2), 1)
    # x = np.linspace(u_star_law5.min(), u_star_law5.max(), 1000000)
    # ax3.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
    # print('F/Q vs u* for u*>0.2m/s')
    # print(fit)
    # x_1 = sm.add_constant(np.log(u_star_law5))
    # res1 = sm.OLS(endog=np.log(sandblasting_eff2), exog=x_1).fit()
    # print(res1.summary())
    # ax3.text(0.011, -0.307,
    #          'F/Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
    #          transform=ax1.transAxes,
    #          color='#EE9A00',
    #          size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 0.011, -0.377
    ax3.set_xscale('log')
    ax3.set_yscale('log')
    ax3.set_ylim(10 ** (-6), 5 * 10 ** (-3))
    ax3.set_xlim(0.1, 0.7)
    ax3.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax3.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax3.set_ylabel('F/Q (m⁻¹)', fontsize=17)
    ax3.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    ax3.set_axisbelow(True)
    ax3.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax3.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax3.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax3.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax3.minorticks_on()

    if color_variable_name=='Wind direction 2m (°)':
        sc = ax4.scatter(Q_avg15min.Q_santri4_bf * 1000, sandblasting_eff, c=color_variable.sdir02, cmap=cmap, norm=norm,
                         marker="*",
                         s=50, alpha=1, edgecolors='none', zorder=33)
    elif color_variable_name=='Saltation flux (gm⁻¹s⁻¹)':
        sc = ax4.scatter(Q_avg15min.Q_santri4_bf * 1000, sandblasting_eff, c=color_variable.Q_santri4_bf*1000, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
    elif color_variable_name=='Mean diameter of saltator (µm)':
        sc = ax4.scatter(Q_avg15min.Q_santri4_bf * 1000, sandblasting_eff, c=color_variable.dmean_Q_santri4, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)

    sandblasting_eff3 = copy.deepcopy(sandblasting_eff)
    Q_avg15min3 = copy.deepcopy(Q_avg15min)
    sandblasting_eff3.iloc[Q_avg15min3.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
    Q_avg15min3.iloc[sandblasting_eff3[0].isna().to_numpy().nonzero()[0], :] = np.nan
    sandblasting_eff3 = sandblasting_eff3[0].dropna()
    Q_avg15min3 = Q_avg15min3.Q_santri4_bf.dropna()

    # We focus for u*>0.16
    sandblasting_eff4 = copy.deepcopy(sandblasting_eff)
    Q_avg15min4 = copy.deepcopy(Q_avg15min)
    sandblasting_eff4.iloc[Q_avg15min4.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
    Q_avg15min4.iloc[sandblasting_eff4[0].isna().to_numpy().nonzero()[0], :] = np.nan
    #sandblasting_eff4[u_star_law.u_star_law < 0.16] = np.nan
    #Q_avg15min4[u_star_law.u_star_law < 0.16] = np.nan

    sandblasting_eff4 = sandblasting_eff4[0].dropna()
    Q_avg15min4 = Q_avg15min4.Q_santri4_bf.dropna()

    fit = np.polyfit(np.log(Q_avg15min4 * 1000), np.log(sandblasting_eff4), 1)
    #print('F/Q vs Q for u*>0.16m/s')
    print(fit)
    x_1 = sm.add_constant(np.log(Q_avg15min4 * 1000))
    res1 = sm.OLS(endog=np.log(sandblasting_eff4), exog=x_1).fit()
    print(res1.summary())
    x = np.linspace(Q_avg15min4.min() * 1000, Q_avg15min4.max() * 1000, 1000000)
    ax4.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
    # regression equations
    ax4.text(1.211, -0.256,
             'F/Q=(%.2e)Q$^{%.2f}$, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=ax1.transAxes,
             color='black',
             size=17, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, -0.310
    # 'F/Q=(%.2e)Q$^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f'
    # # We focus for u*>0.2
    # sandblasting_eff5 = copy.deepcopy(sandblasting_eff)
    # Q_avg15min5 = copy.deepcopy(Q_avg15min)
    # sandblasting_eff5.iloc[Q_avg15min5.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
    # Q_avg15min5.iloc[sandblasting_eff5[0].isna().to_numpy().nonzero()[0], :] = np.nan
    # sandblasting_eff5[u_star_law.u_star_law < 0.2] = np.nan
    # Q_avg15min5[u_star_law.u_star_law < 0.2] = np.nan
    #
    # sandblasting_eff5 = sandblasting_eff5[0].dropna()
    # Q_avg15min5 = Q_avg15min5.Q_santri4_bf.dropna()
    #
    # fit = np.polyfit(np.log(Q_avg15min5*1000), np.log(sandblasting_eff5), 1)
    # print('F/Q vs Q for u*>0.2m/s')
    # print(fit)
    # x_1 = sm.add_constant(np.log(Q_avg15min5*1000))
    # res1 = sm.OLS(endog=np.log(sandblasting_eff5), exog=x_1).fit()
    # print(res1.summary())
    # x = np.linspace(Q_avg15min5.min()*1000, Q_avg15min5.max()*1000, 1000000)
    # ax4.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
    # # regression equations
    # ax4.text(1.211, -0.310,
    #          'F/Q=(%.2e)Q$^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
    #          transform=ax1.transAxes,
    #          color='#EE9A00',
    #          size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, -0.380

    ax4.set_xscale('log')
    ax4.set_yscale('log')
    ax4.set_ylim(10 ** (-6), 5 * 10 ** (-3))
    # ax4.set_xlim(10 ** (-7), 10 ** (0))
    ax4.set_xlim(10 ** (-1), 10 ** (3))
    ax4.set_ylabel('F/Q (m⁻¹)', fontsize=17)
    ax4.set_xlabel('Q (gm⁻¹s⁻¹)', fontsize=17)
    ax4.set_axisbelow(True)
    ax4.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax4.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax4.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax4.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax4.minorticks_on()

    # Adding the colorbar
    cbaxes = fig2.add_axes([0.13, 0.92, 0.765, 0.01])
    if color_variable_name=='Wind direction 2m (°)':
        axcb = fig2.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
    elif color_variable_name == 'Saltation flux (gm⁻¹s⁻¹)':
        axcb = fig2.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(0,135)  # For Q between 0 and 135 and for dmean between 115-295
    elif color_variable_name == 'Mean diameter of saltator (µm)':
        axcb = fig2.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(115,295)  # For Q between 0 and 135 and for dmean between 115-295
    axcb.ax.tick_params(labelsize=12)
    axcb.solids.set(alpha=1)
    # axcb.mappable.set_clim(-6,2)
    axcb.set_label(color_variable_name, fontsize=17, labelpad=-44)
    fig2.text(0.07, 0.865, '(a)', fontsize=18)
    fig2.text(0.49, 0.865, '(b)', fontsize=18)
    fig2.text(0.07, 0.465, '(c)', fontsize=18)
    fig2.text(0.49, 0.465, '(d)', fontsize=18)
    fig2.tight_layout()
    fig2.set_size_inches(18, 12)
    fig2.savefig(path_folder + '/' + name, bbox_inches='tight', dpi=600)

    fig3, ax1 = plt.subplots(nrows=1, ncols=1, sharex=False, sharey=False,
                                                  gridspec_kw={'hspace': 0.19})
    # We plot diffusive flux in microg/m²s versus u_star_law
    plt.rc('ytick', labelsize=15)
    plt.rc('xtick', labelsize=15)

    ax1.minorticks_on()
    ax1.set_axisbelow(True)
    if color_variable_name=='Wind direction 2m (°)':
        sc = ax1.scatter(u_star_law.u_star_law, dmean_15min.dmean_Q_santri4, c=color_variable.sdir02, cmap=cmap, norm=norm,
                         marker="*",
                         s=90, alpha=1, edgecolors='none', zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Wind direction 2m (°)', fontsize=17, labelpad=-44)
    elif color_variable_name=='Saltation flux (gm⁻¹s⁻¹)':
        sc = ax1.scatter(u_star_law.u_star_law, dmean_15min.dmean_Q_santri4, c=color_variable.Q_santri4_bf*1000, cmap='hot_r',
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(0, 135)  # For Q between 0 and 135 and for dmean between 115-295
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Saltation flux (gm⁻¹s⁻¹)', fontsize=17, labelpad=-44)
    elif color_variable_name=='Mean diameter of saltator (µm)':
        sc = ax1.scatter(u_star_law.u_star_law, dmean_15min.dmean_Q_santri4,
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)

    ax1.set_xscale('log')
    #ax1.set_yscale('log')
    ax1.set_ylabel('Mean diam saltation flux (μm)', fontsize=17)
    ax1.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    #ax1.set_ylim(2 * 10 ** (0), 2 * 10 ** 4)
    # ax1.set_ylim(8 * 10 ** (-4), 1 * 10 ** 4)
    ax1.set_xlim(0.1, 0.7)
    ax1.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax1.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax1.set_axisbelow(True)
    ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    fig3.tight_layout()
    fig3.set_size_inches(18, 12)
    fig3.savefig(path_folder + '/' + name2, bbox_inches='tight', dpi=600)


if plot_figfluxes_vs_u_star == True:
    plt.rc('ytick', labelsize=15)
    plt.rc('xtick', labelsize=15)
    figfluxes_vs_u_star(u_star_law_iceland,'Wind direction 2m (°)', sdir_avg15min_iceland, F_diffusive_nb_iceland, F_diffusive_nb_aggregate_iceland,
               F_diffusive_mass_iceland, F_diffusive_mass_aggregate_iceland, Q_avg15min, dmean_15min,
               True, True, '',
               'figfluxes_against_u_star065to19_by_wind_direction.png', 'dmean_against_u_star_by_wind_direction.png',
               path_folder)
    figfluxes_vs_u_star(u_star_law_iceland,'Saltation flux (gm⁻¹s⁻¹)', Q_avg15min, F_diffusive_nb_iceland, F_diffusive_nb_aggregate_iceland,
               F_diffusive_mass_iceland, F_diffusive_mass_aggregate_iceland, Q_avg15min, dmean_15min,
               True, True, '',
               'figfluxes_against_u_star065to19_by_Q.png', 'dmean_against_u_star_by_Q.png',
               path_folder)
    figfluxes_vs_u_star(u_star_law_iceland,'Mean diameter of saltator (µm)', dmean_15min, F_diffusive_nb_iceland, F_diffusive_nb_aggregate_iceland,
               F_diffusive_mass_iceland, F_diffusive_mass_aggregate_iceland, Q_avg15min, dmean_15min,
               True, True, '',
               'figfluxes_against_u_star065to19_by_mean_diam_saltator.png', 'dmean_against_u_star.png',
               path_folder)



def figfluxes_per_day(dlogd_iceland_integ,diameters_aggreg_iceland,u_star_la, sdir_avg15mi,F_diffusive_nb_ori, F_diffusive_n,F_diffusive_mass_ori, F_diffusive_mas, Q_avg15mi,dmean_15mi,
               common_vals, common_size_with_morocco, dir_w, name,name2, path_folder):
    # This figure has to be done with the integrated resolution of the bins (4 by 4)
    # select_wind_dir==True means we want to make the plot considering only one wind direction
    # dir_w=='mhamid'means we consider only wind direction coming from M'hamid'
    # common_vals==True means we consider exactly the same values of F and Q
    #F_diffusive_nb_ori and F_diffusive_mass_ori in original size bin resolution
    #F_diffusive_n and F_diffusive_mas in integrated size bin resolution
    #I use the integration of bins 4 by 4 but then in order to select the same size range as in Morocco
    #I recalculate the total amount of particles using the original size bin because in Morocco the last integrated bin had 3 bins instead of 4
    #if common_size_with_morocco==True this means we use the total amount of particles from 0.86 microns to 19.11microns
    #if common_size_with_morocco==False this means we use the total amount of particles from 0.86 microns to 27.38microns


    F_diffusive_mass_orig = copy.deepcopy(F_diffusive_mass_ori)
    F_diffusive_nb_orig = copy.deepcopy(F_diffusive_nb_ori)
    F_diffusive_mass = copy.deepcopy(F_diffusive_mas)
    F_diffusive_nb = copy.deepcopy(F_diffusive_n)
    dmean_15min = copy.deepcopy(dmean_15mi)
    # We remove the diffusive_flux values in which total net diffusive flux in mass and number is negative
    F_diffusive_mass.iloc[(np.where(F_diffusive_nb.Cn < 0))[0]] = np.nan
    F_diffusive_nb.iloc[(np.where(F_diffusive_mass.Cn_mass < 0))[0]] = np.nan
    F_diffusive_mass.iloc[(np.where(F_diffusive_mass.Cn_mass < 0))[0]] = np.nan
    F_diffusive_nb.iloc[(np.where(F_diffusive_nb.Cn < 0))[0]] = np.nan
    sdir_avg15min = copy.deepcopy(sdir_avg15mi)
    Q_avg15min = copy.deepcopy(Q_avg15mi)
    u_star_law = copy.deepcopy(u_star_la)

    # We also select only the timesteps in which all the bins above the anthropogenic mode are positive
    F_diffusive_nb.loc[
        F_diffusive_mass[(F_diffusive_mass.iloc[:, 2:14] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass.loc[
        F_diffusive_nb[(F_diffusive_nb.iloc[:, 2:14] <= 0).any(axis=1)].index] = np.nan
    # we filter the rest of the negative values
    F_diffusive_nb.loc[
        F_diffusive_nb[(F_diffusive_nb.iloc[:, 2:14] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass.loc[
        F_diffusive_mass[(F_diffusive_mass.iloc[:, 2:14] <= 0).any(axis=1)].index] = np.nan

    # We recalculate the total nb and mass of particles removing the first 2 bins in integrated size bin
    # So cn and cn_mass are the total amount of particles from 0.86microns to 27.38 microns
    F_diffusive_nb.Cn = F_diffusive_nb.iloc[:, 2:14].sum(axis=1, min_count=1)
    F_diffusive_mass.Cn_mass = F_diffusive_mass.iloc[:, 2:14].sum(axis=1, min_count=1)
    F_diffusive_nb_orig.Cn = F_diffusive_nb_orig.iloc[:, 8:51].sum(axis=1, min_count=1)
    F_diffusive_mass_orig.Cn_mass = F_diffusive_mass_orig.iloc[:, 8:51].sum(axis=1, min_count=1)

    if common_vals == True:
        # We remove the diffusive_flux values in which saltation flux is nan
        F_diffusive_mass.iloc[Q_avg15min.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
        Q_avg15min.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
        dmean_15min.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
        u_star_law.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
        sdir_avg15min.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
        F_diffusive_nb_orig.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
        F_diffusive_mass_orig.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan

    if common_size_with_morocco == True:
        F_diffusive_nb.Cn=F_diffusive_nb_orig.Cn
        F_diffusive_mass.Cn_mass=F_diffusive_mass_orig.Cn_mass

    sandblasting_eff = pd.DataFrame((F_diffusive_mass.Cn_mass / 10 ** (9)) / (Q_avg15min.Q_santri4_bf))

    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=False, sharey=False,
                                                  gridspec_kw={'hspace': 0.19})
    # We plot diffusive flux in microg/m²s versus u_star_law
    plt.rc('ytick', labelsize=15)
    plt.rc('xtick', labelsize=15)
    unique_dates = F_diffusive_mass.index.to_series().apply(lambda x: f"{x.day:02d}-{x.month:02d}").unique()
    ax1.minorticks_on()
    ax1.set_axisbelow(True)
    for date_str in unique_dates:
        day, month = map(int, date_str.split('-'))
        # Filter data for the current day
        # Filter data for the current day and month
        current_day_data = F_diffusive_mass.loc[
            (F_diffusive_mass.index.day == day) & (F_diffusive_mass.index.month == month)
            ]
        u_st_day_data = u_star_law.loc[
            (F_diffusive_mass.index.day == day) & (F_diffusive_mass.index.month == month)
            ]
        # Check if there is valid data for the current day
        if not current_day_data['Cn_mass'].isna().all():
            # Plot scatter only if there is non-NaN data for the day
            sc = ax1.scatter(u_st_day_data, current_day_data['Cn_mass'], label=str(day) + '/' + str(month))

    # sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=zeta_law.zeta_law, cmap=cmap, norm=norm,marker="*",
    #                 s=21,alpha=1, edgecolors='none',zorder=10)
    # We delete nan values because if not we can't apply linear regression
    # We remove the diffusive_flux values in which total net diffusive flux in mass is negative
    F_diffusive_mass2 = copy.deepcopy(F_diffusive_mass)
    u_star_law2 = copy.deepcopy(u_star_law)
    F_diffusive_mass2.iloc[u_star_law2.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    u_star_law2.iloc[F_diffusive_mass2.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
    F_diffusive_mass2 = F_diffusive_mass2.Cn_mass.dropna()
    u_star_law2 = u_star_law2.u_star_law.dropna()

    # We focus for u*>0.16
    u_star_law2[u_star_law2 < 0.16] = np.nan
    F_diffusive_mass2[u_star_law2.isna().to_numpy().nonzero()[0]] = np.nan
    F_diffusive_mass2 = F_diffusive_mass2.dropna()
    u_star_law2 = u_star_law2.dropna()
    fit = np.polyfit(np.log(u_star_law2), np.log(F_diffusive_mass2), 1)
    x = np.linspace(u_star_law2.min(), u_star_law2.max(), 1000000)
    ax1.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
    print('F vs u* for u*>0.16m/s')
    print(fit)
    x_1 = sm.add_constant(np.log(u_star_law2))
    res1 = sm.OLS(endog=np.log(F_diffusive_mass2), exog=x_1).fit()
    slope = res1.params[0]
    print(res1.summary())
    ax1.text(0.011, 0.935,
             'F=(%.2e)u$_*^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=ax1.transAxes,
             color='black',
             size=17, bbox=dict(facecolor='white', edgecolor='none'),
             weight='bold')  # 0.011, 0.88 'F$_{{d}}$=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.1ms⁻¹'

    # We focus for u*>0.2
    # u_star_law2[u_star_law2 < 0.2] = np.nan
    # F_diffusive_mass2[u_star_law2.isna().to_numpy().nonzero()[0]] = np.nan
    # F_diffusive_mass2 = F_diffusive_mass2.dropna()
    # u_star_law2 = u_star_law2.dropna()
    # fit = np.polyfit(np.log(u_star_law2), np.log(F_diffusive_mass2), 1)
    # x = np.linspace(u_star_law2.min(), u_star_law2.max(), 1000000)
    # ax1.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
    # print('F vs u* for u*>0.2m/s')
    # print(fit)
    # x_1 = sm.add_constant(np.log(u_star_law2))
    # res1 = sm.OLS(endog=np.log(F_diffusive_mass2), exog=x_1).fit()
    # print(res1.summary())
    # ax1.text(0.011, 0.88,
    #          'F=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
    #          transform=ax1.transAxes,
    #          color='#EE9A00',
    #          size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 0.011, 0.81,

    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.set_ylabel('Diffusive flux (μgm⁻²s⁻¹)', fontsize=17)
    ax1.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    ax1.set_ylim(2 * 10 ** (0), 2 * 10 ** 4)
    # ax1.set_ylim(8 * 10 ** (-4), 1 * 10 ** 4)
    ax1.set_xlim(0.1, 0.7)
    ax1.legend(loc='upper left', bbox_to_anchor=(0.05, 0.8))
    ax1.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax1.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax1.set_axisbelow(True)
    ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')

    # We plot saltation flux in g/ms versus u_star_law. Data are in kg but for representation we use g so we multiply by 1000
    ax2.minorticks_on()
    unique_dates = Q_avg15min.index.to_series().apply(lambda x: f"{x.day:02d}-{x.month:02d}").unique()
    ax2.set_axisbelow(True)
    for date_str in unique_dates:
        day, month = map(int, date_str.split('-'))
        # Filter data for the current day
        # Filter data for the current day and month
        current_day_data = Q_avg15min.loc[
            (Q_avg15min.index.day == day) & (Q_avg15min.index.month == month)
            ]
        u_st_day_data = u_star_law.loc[
            (Q_avg15min.index.day == day) & (Q_avg15min.index.month == month)
            ]
        # Check if there is valid data for the current day
        if not current_day_data['Q_santri4_bf'].isna().all():
            # Plot scatter only if there is non-NaN data for the day
            sc = ax2.scatter(u_st_day_data, current_day_data['Q_santri4_bf']*1000, label=str(day) + '/' + str(month))

    Q_avg15min2 = copy.deepcopy(Q_avg15min)
    u_star_law4 = copy.deepcopy(u_star_law)
    Q_avg15min2.iloc[u_star_law4.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    u_star_law4.iloc[Q_avg15min2.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
    Q_avg15min2 = Q_avg15min2.Q_santri4_bf.dropna()
    u_star_law4 = u_star_law4.u_star_law.dropna()

    # We focus for u*>0.16
    u_star_law4[u_star_law4 < 0.16] = np.nan
    Q_avg15min2[u_star_law4.isna().to_numpy().nonzero()[0]] = np.nan
    Q_avg15min2 = Q_avg15min2.dropna()
    u_star_law4 = u_star_law4.dropna()
    fit = np.polyfit(np.log(u_star_law4), np.log(Q_avg15min2 * 1000), 1)
    x = np.linspace(u_star_law4.min(), u_star_law4.max(), 1000000)
    ax2.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
    print('Q vs u* for u*>0.16')
    print(fit)
    x_1 = sm.add_constant(np.log(u_star_law4))
    res1 = sm.OLS(endog=np.log(Q_avg15min2 * 1000), exog=x_1).fit()
    print(res1.summary())
    ax2.text(1.211, 0.935,
             'Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=ax1.transAxes,
             color='black',
             size=17, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, 0.88

    # # We focus for u*>0.2
    # u_star_law4[u_star_law4 < 0.2] = np.nan
    # Q_avg15min2[u_star_law4.isna().to_numpy().nonzero()[0]] = np.nan
    # Q_avg15min2 = Q_avg15min2.dropna()
    # u_star_law4 = u_star_law4.dropna()
    # fit = np.polyfit(np.log(u_star_law4), np.log(Q_avg15min2*1000), 1)
    # x = np.linspace(u_star_law4.min(), u_star_law4.max(), 1000000)
    # ax2.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
    # print('Q vs u* for u*>0.2')
    # print(fit)
    # x_1 = sm.add_constant(np.log(u_star_law4))
    # res1 = sm.OLS(endog=np.log(Q_avg15min2*1000), exog=x_1).fit()
    # print(res1.summary())
    # ax2.text(1.211, 0.88,
    #          'Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
    #          transform=ax1.transAxes,
    #          color='#EE9A00',
    #          size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, 0.81
    ax2.legend(loc='upper left', bbox_to_anchor=(1, 0.8))
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_ylabel('Saltation flux (gm⁻¹s⁻¹)', fontsize=17)
    ax2.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    ax2.set_ylim(1 * 10 ** (-1), 10 ** 3)
    # ax2.set_ylim(1 * 10 ** (-5), 10 ** 0)
    ax2.set_xlim(0.1, 0.7)
    ax2.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax2.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax2.set_axisbelow(True)
    ax2.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax2.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax2.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax2.xaxis.grid(which='minor', color='gray', linestyle='dashed')


    unique_dates = sandblasting_eff.index.to_series().apply(lambda x: f"{x.day:02d}-{x.month:02d}").unique()
    ax3.set_axisbelow(True)
    for date_str in unique_dates:
        day, month = map(int, date_str.split('-'))
        # Filter data for the current day
        # Filter data for the current day and month
        current_day_data = sandblasting_eff.loc[
            (sandblasting_eff.index.day == day) & (sandblasting_eff.index.month == month)
            ]
        u_st_day_data = u_star_law.loc[
            (sandblasting_eff.index.day == day) & (sandblasting_eff.index.month == month)
            ]
        # Check if there is valid data for the current day
        if not current_day_data[0].isna().all():
            # Plot scatter only if there is non-NaN data for the day
            sc = ax3.scatter(u_st_day_data, current_day_data, label=str(day) + '/' + str(month))

    sandblasting_eff2 = copy.deepcopy(sandblasting_eff)
    u_star_law5 = copy.deepcopy(u_star_law)
    sandblasting_eff2.iloc[u_star_law5.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    u_star_law5.iloc[sandblasting_eff2[0].isna().to_numpy().nonzero()[0], :] = np.nan
    sandblasting_eff2 = sandblasting_eff2[0].dropna()
    u_star_law5 = u_star_law5.u_star_law.dropna()

    # We focus for u*>0.16
    u_star_law5[u_star_law5 < 0.16] = np.nan
    sandblasting_eff2[u_star_law5.isna().to_numpy().nonzero()[0]] = np.nan
    sandblasting_eff2 = sandblasting_eff2.dropna()
    u_star_law5 = u_star_law5.dropna()
    fit = np.polyfit(np.log(u_star_law5), np.log(sandblasting_eff2), 1)
    x = np.linspace(u_star_law5.min(), u_star_law5.max(), 1000000)
    ax3.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
    print('F/Q vs u* for u*>0.16m/s')
    print(fit)
    x_1 = sm.add_constant(np.log(u_star_law5))
    res1 = sm.OLS(endog=np.log(sandblasting_eff2), exog=x_1).fit()
    print(res1.summary())
    ax3.text(0.011, -0.25,
             'F/Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=ax1.transAxes,
             color='black',
             size=17, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 0.011, -0.307

    # # We focus for u*>0.2
    # u_star_law5[u_star_law5 < 0.2] = np.nan
    # sandblasting_eff2[u_star_law5.isna().to_numpy().nonzero()[0]] = np.nan
    # sandblasting_eff2 = sandblasting_eff2.dropna()
    # u_star_law5 = u_star_law5.dropna()
    # fit = np.polyfit(np.log(u_star_law5), np.log(sandblasting_eff2), 1)
    # x = np.linspace(u_star_law5.min(), u_star_law5.max(), 1000000)
    # ax3.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
    # print('F/Q vs u* for u*>0.2m/s')
    # print(fit)
    # x_1 = sm.add_constant(np.log(u_star_law5))
    # res1 = sm.OLS(endog=np.log(sandblasting_eff2), exog=x_1).fit()
    # print(res1.summary())
    # ax3.text(0.011, -0.307,
    #          'F/Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
    #          transform=ax1.transAxes,
    #          color='#EE9A00',
    #          size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 0.011, -0.377
    ax3.set_xscale('log')
    ax3.set_yscale('log')
    ax3.set_ylim(10 ** (-6), 5 * 10 ** (-3))
    ax3.set_xlim(0.1, 0.7)
    ax3.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax3.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax3.set_ylabel('F/Q (m⁻¹)', fontsize=17)
    ax3.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    ax3.set_axisbelow(True)
    ax3.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax3.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax3.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax3.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax3.minorticks_on()

    unique_dates = sandblasting_eff.index.to_series().apply(lambda x: f"{x.day:02d}-{x.month:02d}").unique()
    ax4.set_axisbelow(True)
    for date_str in unique_dates:
        day, month = map(int, date_str.split('-'))
        # Filter data for the current day
        # Filter data for the current day and month
        current_day_data = sandblasting_eff.loc[
            (sandblasting_eff.index.day == day) & (sandblasting_eff.index.month == month)
            ]
        Q_day_data = Q_avg15min.loc[
            (sandblasting_eff.index.day == day) & (sandblasting_eff.index.month == month)
            ]
        # Check if there is valid data for the current day
        if not current_day_data[0].isna().all():
            # Plot scatter only if there is non-NaN data for the day
            sc = ax4.scatter(Q_day_data.Q_santri4_bf * 1000, current_day_data, label=str(day) + '/' + str(month))

    sandblasting_eff3 = copy.deepcopy(sandblasting_eff)
    Q_avg15min3 = copy.deepcopy(Q_avg15min)
    sandblasting_eff3.iloc[Q_avg15min3.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
    Q_avg15min3.iloc[sandblasting_eff3[0].isna().to_numpy().nonzero()[0], :] = np.nan
    sandblasting_eff3 = sandblasting_eff3[0].dropna()
    Q_avg15min3 = Q_avg15min3.Q_santri4_bf.dropna()

    # We focus for u*>0.16
    sandblasting_eff4 = copy.deepcopy(sandblasting_eff)
    Q_avg15min4 = copy.deepcopy(Q_avg15min)
    sandblasting_eff4.iloc[Q_avg15min4.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
    Q_avg15min4.iloc[sandblasting_eff4[0].isna().to_numpy().nonzero()[0], :] = np.nan
    sandblasting_eff4[u_star_law.u_star_law < 0.16] = np.nan
    Q_avg15min4[u_star_law.u_star_law < 0.16] = np.nan

    sandblasting_eff4 = sandblasting_eff4[0].dropna()
    Q_avg15min4 = Q_avg15min4.Q_santri4_bf.dropna()

    fit = np.polyfit(np.log(Q_avg15min4 * 1000), np.log(sandblasting_eff4), 1)
    print('F/Q vs Q for u*>0.16m/s')
    print(fit)
    x_1 = sm.add_constant(np.log(Q_avg15min4 * 1000))
    res1 = sm.OLS(endog=np.log(sandblasting_eff4), exog=x_1).fit()
    print(res1.summary())
    x = np.linspace(Q_avg15min4.min() * 1000, Q_avg15min4.max() * 1000, 1000000)
    ax4.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
    # regression equations
    ax4.text(1.211, -0.256,
             'F/Q=(%.2e)Q$^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=ax1.transAxes,
             color='black',
             size=17, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, -0.310

    # # We focus for u*>0.2
    # sandblasting_eff5 = copy.deepcopy(sandblasting_eff)
    # Q_avg15min5 = copy.deepcopy(Q_avg15min)
    # sandblasting_eff5.iloc[Q_avg15min5.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
    # Q_avg15min5.iloc[sandblasting_eff5[0].isna().to_numpy().nonzero()[0], :] = np.nan
    # sandblasting_eff5[u_star_law.u_star_law < 0.2] = np.nan
    # Q_avg15min5[u_star_law.u_star_law < 0.2] = np.nan
    #
    # sandblasting_eff5 = sandblasting_eff5[0].dropna()
    # Q_avg15min5 = Q_avg15min5.Q_santri4_bf.dropna()
    #
    # fit = np.polyfit(np.log(Q_avg15min5*1000), np.log(sandblasting_eff5), 1)
    # print('F/Q vs Q for u*>0.2m/s')
    # print(fit)
    # x_1 = sm.add_constant(np.log(Q_avg15min5*1000))
    # res1 = sm.OLS(endog=np.log(sandblasting_eff5), exog=x_1).fit()
    # print(res1.summary())
    # x = np.linspace(Q_avg15min5.min()*1000, Q_avg15min5.max()*1000, 1000000)
    # ax4.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
    # # regression equations
    # ax4.text(1.211, -0.310,
    #          'F/Q=(%.2e)Q$^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
    #          transform=ax1.transAxes,
    #          color='#EE9A00',
    #          size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, -0.380

    ax4.set_xscale('log')
    ax4.set_yscale('log')
    ax4.set_ylim(10 ** (-6), 5 * 10 ** (-3))
    # ax4.set_xlim(10 ** (-7), 10 ** (0))
    ax4.set_xlim(10 ** (-1), 10 ** (3))
    ax4.set_ylabel('F/Q (m⁻¹)', fontsize=17)
    ax4.set_xlabel('Q (gm⁻¹s⁻¹)', fontsize=17)
    ax4.set_axisbelow(True)
    ax4.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax4.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax4.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax4.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax4.minorticks_on()
    ax4.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    fig2.text(0.07, 0.865, '(a)', fontsize=18)
    fig2.text(0.49, 0.865, '(b)', fontsize=18)
    fig2.text(0.07, 0.465, '(c)', fontsize=18)
    fig2.text(0.49, 0.465, '(d)', fontsize=18)
    fig2.tight_layout()
    fig2.set_size_inches(18, 12)
    fig2.savefig(path_folder + '/' + name, bbox_inches='tight', dpi=600)

    fig3, ax1 = plt.subplots(nrows=1, ncols=1, sharex=False, sharey=False,
                                                  gridspec_kw={'hspace': 0.19})
    # We plot diffusive flux in microg/m²s versus u_star_law
    plt.rc('ytick', labelsize=15)
    plt.rc('xtick', labelsize=15)
    ax1.minorticks_on()
    ax1.set_axisbelow(True)
    # sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=zeta_law.zeta_law, cmap=cmap, marker="*",
    #                 s=21, norm=norm, alpha=1, edgecolors='none')

    unique_dates = dmean_15min.index.to_series().apply(lambda x: f"{x.day:02d}-{x.month:02d}").unique()
    ax1.set_axisbelow(True)
    for date_str in unique_dates:
        day, month = map(int, date_str.split('-'))
        # Filter data for the current day
        # Filter data for the current day and month
        current_day_data = dmean_15min.loc[
            (dmean_15min.index.day == day) & (dmean_15min.index.month == month)
            ]
        u_st_day_data = u_star_law.loc[
            (dmean_15min.index.day == day) & (dmean_15min.index.month == month)
            ]
        # Check if there is valid data for the current day
        if not current_day_data['dmean_Q_santri4'].isna().all():
            # Plot scatter only if there is non-NaN data for the day
            sc = ax1.scatter(u_st_day_data, current_day_data.dmean_Q_santri4, label=str(day) + '/' + str(month))
    ax1.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    ax1.set_xscale('log')
    #ax1.set_yscale('log')
    ax1.set_ylabel('Mean diam saltation flux (μm)', fontsize=17)
    ax1.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    #ax1.set_ylim(2 * 10 ** (0), 2 * 10 ** 4)
    # ax1.set_ylim(8 * 10 ** (-4), 1 * 10 ** 4)
    ax1.set_xlim(0.1, 0.7)
    ax1.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax1.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax1.set_axisbelow(True)
    ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    fig3.tight_layout()
    fig3.set_size_inches(18, 12)
    fig3.savefig(path_folder + '/' + name2, bbox_inches='tight', dpi=600)

    fig4, ax1 = plt.subplots(nrows=1, ncols=1, sharex=False, sharey=False,
                                                  gridspec_kw={'hspace': 0.19})
    # We plot diffusive flux in microg/m²s versus u_star_law
    plt.rc('ytick', labelsize=15)
    plt.rc('xtick', labelsize=15)
    ax1.minorticks_on()
    ax1.set_axisbelow(True)
    # sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=zeta_law.zeta_law, cmap=cmap, marker="*",
    #                 s=21, norm=norm, alpha=1, edgecolors='none')

    unique_dates = F_diffusive_nb.index.to_series().apply(lambda x: f"{x.day:02d}-{x.month:02d}").unique()
    ax1.set_axisbelow(True)
    for date_str in unique_dates:
        day, month = map(int, date_str.split('-'))
        # Filter data for the current day
        # Filter data for the current day and month
        current_day_data = F_diffusive_nb.loc[
            (F_diffusive_nb.index.day == day) & (F_diffusive_nb.index.month == month)
            ]
        u_st_day_data = u_star_law.loc[
            (F_diffusive_nb.index.day == day) & (F_diffusive_nb.index.month == month)
            ]
        # Check if there is valid data for the current day
        if not current_day_data['Cn'].isna().all():
            plt.figure()
            for i in range(len(current_day_data)):
            # Plot scatter only if there is non-NaN data for the day
                plt.plot(diameters_aggreg_iceland.diam_mean, current_day_data.iloc[i,0:-1]/dlogd_iceland_integ, label=str(day) + '/' + str(month))
            plt.suptitle(str(day) + '/' + str(month))
            plt.ylim(10, 2 * 10 ** 8)
            plt.xlim(0.18, 43)
            plt.rc('ytick', labelsize=20)
            plt.rc('xtick', labelsize=20)
            plt.grid(b=True, which='major', color='k', linestyle='-')
            plt.grid(b=True, which='minor', color='grey', linestyle='--')
            plt.gca().yaxis.set_minor_locator(AutoMinorLocator())
            plt.xscale('log')
            plt.yscale('log')
            plt.ylabel('d$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)', fontsize=20)
            plt.xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=20)

if plot_figfluxes_per_day == True:
    plt.rc('ytick', labelsize=15)
    plt.rc('xtick', labelsize=15)
    figfluxes_per_day(dlogd_iceland_integ,diameters_aggreg_iceland,u_star_law_iceland, sdir_avg15min_iceland, F_diffusive_nb_iceland, F_diffusive_nb_aggregate_iceland,
               F_diffusive_mass_iceland, F_diffusive_mass_aggregate_iceland, Q_avg15min, dmean_15min,
               True, True, '',
               'figfluxes_against_u_star086to19_per_event.png', 'dmean_against_u_star_per_event.png',
               path_folder)



def plot_fig05(u_star_la, sdir_avg15mi, F_diffusive_n,F_diffusive_mas, Q_avg15mi,diameters_aggreg_iceland,
               common_vals, name, path_folder):
    # This figure has to be done with the integrated resolution of the bins (4 by 4)
    # select_wind_dir==True means we want to make the plot considering only one wind direction
    # common_vals==True means we consider exactly the same values of F and Q
    #F_diffusive_nb_ori and F_diffusive_mass_ori in original size bin resolution
    #F_diffusive_n and F_diffusive_mas in integrated size bin resolution
    #I use the integration of bins 4 by 4 but then in order to select the same size range as in Morocco
    #I recalculate the total amount of particles using the original size bin because in Morocco the last integrated bin had 3 bins instead of 4
    #if common_size_with_morocco==True this means we use the total amount of particles from 0.86 microns to 19.11microns
    #if common_size_with_morocco==False this means we use the total amount of particles from 0.86 microns to 27.38microns

    F_diffusive_mass = copy.deepcopy(F_diffusive_mas)
    F_diffusive_nb = copy.deepcopy(F_diffusive_n)
    # We remove the diffusive_flux values in which total net diffusive flux in mass and number is negative
    F_diffusive_mass.iloc[(np.where(F_diffusive_nb.Cn < 0))[0]] = np.nan
    F_diffusive_nb.iloc[(np.where(F_diffusive_mass.Cn_mass < 0))[0]] = np.nan
    F_diffusive_mass.iloc[(np.where(F_diffusive_mass.Cn_mass < 0))[0]] = np.nan
    F_diffusive_nb.iloc[(np.where(F_diffusive_nb.Cn < 0))[0]] = np.nan
    sdir_avg15min = copy.deepcopy(sdir_avg15mi)
    Q_avg15min = copy.deepcopy(Q_avg15mi)
    u_star_law = copy.deepcopy(u_star_la)

    # We also select only the timesteps in which all the bins above the anthropogenic mode are positive
    F_diffusive_nb.loc[
        F_diffusive_mass[(F_diffusive_mass.iloc[:, 2:14] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass.loc[
        F_diffusive_nb[(F_diffusive_nb.iloc[:, 2:14] <= 0).any(axis=1)].index] = np.nan
    # we filter the rest of the negative values
    F_diffusive_nb.loc[
        F_diffusive_nb[(F_diffusive_nb.iloc[:, 2:14] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass.loc[
        F_diffusive_mass[(F_diffusive_mass.iloc[:, 2:14] <= 0).any(axis=1)].index] = np.nan

    for bin in range(2,14):
        # We recalculate the total nb and mass of particles removing the first 2 bins in integrated size bin
        # So cn and cn_mass are the total amount of particles from 0.86microns to 27.38 microns
        F_diffusive_nb.Cn = F_diffusive_nb.iloc[:, bin:(bin+1)].sum(axis=1, min_count=1)
        F_diffusive_mass.Cn_mass = F_diffusive_mass.iloc[:, bin:(bin+1)].sum(axis=1, min_count=1)

        if common_vals == True:
            # We remove the diffusive_flux values in which saltation flux is nan
            F_diffusive_mass.iloc[Q_avg15min.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
            Q_avg15min.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan


        sandblasting_eff = pd.DataFrame((F_diffusive_mass.Cn_mass / 10 ** (9)) / (Q_avg15min.Q_santri4_bf))

        fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=False, sharey=False,
                                                      gridspec_kw={'hspace': 0.19})
        # We plot diffusive flux in microg/m²s versus u_star_law
        plt.rc('ytick', labelsize=15)
        plt.rc('xtick', labelsize=15)
        fig2.suptitle('Mean diameter='+str(diameters_aggreg_iceland.diam_mean[bin]), fontsize=16)
        a = np.linspace(0, 360, 9)
        colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']

        b = []
        for i in colors_new_cmap:
            b.append(mpl.colors.to_hex(i))

        cmap = mpl.colors.LinearSegmentedColormap.from_list(
            'Custom cmap', b, len(a) - 1)

        norm = mpl.colors.BoundaryNorm(a, len(a) - 1)

        ax1.minorticks_on()
        ax1.set_axisbelow(True)
        # sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=zeta_law.zeta_law, cmap=cmap, marker="*",
        #                 s=21, norm=norm, alpha=1, edgecolors='none')
        sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=sdir_avg15min.sdir02, cmap=cmap, norm=norm,
                         marker="*",
                         s=46, alpha=1, edgecolors='none', zorder=33)


        # sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=zeta_law.zeta_law, cmap=cmap, norm=norm,marker="*",
        #                 s=21,alpha=1, edgecolors='none',zorder=10)
        # We delete nan values because if not we can't apply linear regression
        # We remove the diffusive_flux values in which total net diffusive flux in mass is negative
        F_diffusive_mass2 = copy.deepcopy(F_diffusive_mass)
        u_star_law2 = copy.deepcopy(u_star_law)
        F_diffusive_mass2.iloc[u_star_law2.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
        u_star_law2.iloc[F_diffusive_mass2.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
        F_diffusive_mass2 = F_diffusive_mass2.Cn_mass.dropna()
        u_star_law2 = u_star_law2.u_star_law.dropna()

        # We focus for u*>0.16
        u_star_law2[u_star_law2 < 0.16] = np.nan
        F_diffusive_mass2[u_star_law2.isna().to_numpy().nonzero()[0]] = np.nan
        F_diffusive_mass2 = F_diffusive_mass2.dropna()
        u_star_law2 = u_star_law2.dropna()
        fit = np.polyfit(np.log(u_star_law2), np.log(F_diffusive_mass2), 1)
        x = np.linspace(u_star_law2.min(), u_star_law2.max(), 1000000)
        ax1.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
        print('F vs u* for u*>0.16m/s')
        print(fit)
        x_1 = sm.add_constant(np.log(u_star_law2))
        res1 = sm.OLS(endog=np.log(F_diffusive_mass2), exog=x_1).fit()
        slope = res1.params[0]
        print(res1.summary())
        ax1.text(0.011, 0.935,
                 'F=(%.2e)u$_*^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
                 transform=ax1.transAxes,
                 color='black',
                 size=17, bbox=dict(facecolor='white', edgecolor='none'),
                 weight='bold')  # 0.011, 0.88 'F$_{{d}}$=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.1ms⁻¹'

        # We focus for u*>0.2
        # u_star_law2[u_star_law2 < 0.2] = np.nan
        # F_diffusive_mass2[u_star_law2.isna().to_numpy().nonzero()[0]] = np.nan
        # F_diffusive_mass2 = F_diffusive_mass2.dropna()
        # u_star_law2 = u_star_law2.dropna()
        # fit = np.polyfit(np.log(u_star_law2), np.log(F_diffusive_mass2), 1)
        # x = np.linspace(u_star_law2.min(), u_star_law2.max(), 1000000)
        # ax1.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
        # print('F vs u* for u*>0.2m/s')
        # print(fit)
        # x_1 = sm.add_constant(np.log(u_star_law2))
        # res1 = sm.OLS(endog=np.log(F_diffusive_mass2), exog=x_1).fit()
        # print(res1.summary())
        # ax1.text(0.011, 0.88,
        #          'F=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
        #          transform=ax1.transAxes,
        #          color='#EE9A00',
        #          size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 0.011, 0.81,

        ax1.set_xscale('log')
        ax1.set_yscale('log')
        ax1.set_ylabel('Diffusive flux (μgm⁻²s⁻¹)', fontsize=17)
        ax1.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
        ax1.set_ylim(1 * 10 ** (-4), 2 * 10 ** 4)
        # ax1.set_ylim(8 * 10 ** (-4), 1 * 10 ** 4)
        ax1.set_xlim(0.1, 0.7)
        ax1.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        ax1.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
        ax1.set_axisbelow(True)
        ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
        ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
        ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
        ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')

        # We plot saltation flux in g/ms versus u_star_law. Data are in kg but for representation we use g so we multiply by 1000
        ax2.minorticks_on()
        sc = ax2.scatter(u_star_law.u_star_law, Q_avg15min.Q_santri4_bf * 1000, c=sdir_avg15min.sdir02, cmap=cmap,
                         marker="*",
                         s=46, norm=norm, alpha=1, edgecolors='none')

        Q_avg15min2 = copy.deepcopy(Q_avg15min)
        u_star_law4 = copy.deepcopy(u_star_law)
        Q_avg15min2.iloc[u_star_law4.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
        u_star_law4.iloc[Q_avg15min2.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
        Q_avg15min2 = Q_avg15min2.Q_santri4_bf.dropna()
        u_star_law4 = u_star_law4.u_star_law.dropna()

        # We focus for u*>0.16
        u_star_law4[u_star_law4 < 0.16] = np.nan
        Q_avg15min2[u_star_law4.isna().to_numpy().nonzero()[0]] = np.nan
        Q_avg15min2 = Q_avg15min2.dropna()
        u_star_law4 = u_star_law4.dropna()
        fit = np.polyfit(np.log(u_star_law4), np.log(Q_avg15min2 * 1000), 1)
        x = np.linspace(u_star_law4.min(), u_star_law4.max(), 1000000)
        ax2.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
        print('Q vs u* for u*>0.16')
        print(fit)
        x_1 = sm.add_constant(np.log(u_star_law4))
        res1 = sm.OLS(endog=np.log(Q_avg15min2 * 1000), exog=x_1).fit()
        print(res1.summary())
        ax2.text(1.211, 0.935,
                 'Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
                 transform=ax1.transAxes,
                 color='black',
                 size=17, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, 0.88

        # # We focus for u*>0.2
        # u_star_law4[u_star_law4 < 0.2] = np.nan
        # Q_avg15min2[u_star_law4.isna().to_numpy().nonzero()[0]] = np.nan
        # Q_avg15min2 = Q_avg15min2.dropna()
        # u_star_law4 = u_star_law4.dropna()
        # fit = np.polyfit(np.log(u_star_law4), np.log(Q_avg15min2*1000), 1)
        # x = np.linspace(u_star_law4.min(), u_star_law4.max(), 1000000)
        # ax2.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
        # print('Q vs u* for u*>0.2')
        # print(fit)
        # x_1 = sm.add_constant(np.log(u_star_law4))
        # res1 = sm.OLS(endog=np.log(Q_avg15min2*1000), exog=x_1).fit()
        # print(res1.summary())
        # ax2.text(1.211, 0.88,
        #          'Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
        #          transform=ax1.transAxes,
        #          color='#EE9A00',
        #          size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, 0.81

        ax2.set_xscale('log')
        ax2.set_yscale('log')
        ax2.set_ylabel('Saltation flux (gm⁻¹s⁻¹)', fontsize=17)
        ax2.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
        ax2.set_ylim(1 * 10 ** (-1), 10 ** 3)
        # ax2.set_ylim(1 * 10 ** (-5), 10 ** 0)
        ax2.set_xlim(0.1, 0.7)
        ax2.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        ax2.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
        ax2.set_axisbelow(True)
        ax2.yaxis.grid(which='major', color='black', linestyle='dashed')
        ax2.yaxis.grid(which='minor', color='gray', linestyle='dashed')
        ax2.xaxis.grid(which='major', color='black', linestyle='dashed')
        ax2.xaxis.grid(which='minor', color='gray', linestyle='dashed')

        sc = ax3.scatter(u_star_law.u_star_law, sandblasting_eff, c=sdir_avg15min.sdir02, cmap=cmap, marker="*", s=46,
                         norm=norm, alpha=1, edgecolors='none')
        sandblasting_eff2 = copy.deepcopy(sandblasting_eff)
        u_star_law5 = copy.deepcopy(u_star_law)
        sandblasting_eff2.iloc[u_star_law5.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
        u_star_law5.iloc[sandblasting_eff2[0].isna().to_numpy().nonzero()[0], :] = np.nan
        sandblasting_eff2 = sandblasting_eff2[0].dropna()
        u_star_law5 = u_star_law5.u_star_law.dropna()

        # We focus for u*>0.16
        u_star_law5[u_star_law5 < 0.16] = np.nan
        sandblasting_eff2[u_star_law5.isna().to_numpy().nonzero()[0]] = np.nan
        sandblasting_eff2 = sandblasting_eff2.dropna()
        u_star_law5 = u_star_law5.dropna()
        fit = np.polyfit(np.log(u_star_law5), np.log(sandblasting_eff2), 1)
        x = np.linspace(u_star_law5.min(), u_star_law5.max(), 1000000)
        ax3.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
        print('F/Q vs u* for u*>0.16m/s')
        print(fit)
        x_1 = sm.add_constant(np.log(u_star_law5))
        res1 = sm.OLS(endog=np.log(sandblasting_eff2), exog=x_1).fit()
        print(res1.summary())
        ax3.text(0.011, -0.25,
                 'F/Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
                 transform=ax1.transAxes,
                 color='black',
                 size=17, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 0.011, -0.307

        # # We focus for u*>0.2
        # u_star_law5[u_star_law5 < 0.2] = np.nan
        # sandblasting_eff2[u_star_law5.isna().to_numpy().nonzero()[0]] = np.nan
        # sandblasting_eff2 = sandblasting_eff2.dropna()
        # u_star_law5 = u_star_law5.dropna()
        # fit = np.polyfit(np.log(u_star_law5), np.log(sandblasting_eff2), 1)
        # x = np.linspace(u_star_law5.min(), u_star_law5.max(), 1000000)
        # ax3.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
        # print('F/Q vs u* for u*>0.2m/s')
        # print(fit)
        # x_1 = sm.add_constant(np.log(u_star_law5))
        # res1 = sm.OLS(endog=np.log(sandblasting_eff2), exog=x_1).fit()
        # print(res1.summary())
        # ax3.text(0.011, -0.307,
        #          'F/Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
        #          transform=ax1.transAxes,
        #          color='#EE9A00',
        #          size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 0.011, -0.377
        ax3.set_xscale('log')
        ax3.set_yscale('log')
        ax3.set_ylim(10 ** (-10), 5 * 10 ** (-3))
        ax3.set_xlim(0.1, 0.7)
        ax3.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        ax3.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
        ax3.set_ylabel('F/Q (m⁻¹)', fontsize=17)
        ax3.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
        ax3.set_axisbelow(True)
        ax3.yaxis.grid(which='major', color='black', linestyle='dashed')
        ax3.yaxis.grid(which='minor', color='gray', linestyle='dashed')
        ax3.xaxis.grid(which='major', color='black', linestyle='dashed')
        ax3.xaxis.grid(which='minor', color='gray', linestyle='dashed')
        ax3.minorticks_on()

        sc = ax4.scatter(Q_avg15min.Q_santri4_bf * 1000, sandblasting_eff, c=sdir_avg15min.sdir02, cmap=cmap, marker="*",
                         s=46,
                         norm=norm, alpha=1, edgecolors='none')  # s=18 and alpha=0.2 //alpha=0.3 and marker='o'
        sandblasting_eff3 = copy.deepcopy(sandblasting_eff)
        Q_avg15min3 = copy.deepcopy(Q_avg15min)
        sandblasting_eff3.iloc[Q_avg15min3.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
        Q_avg15min3.iloc[sandblasting_eff3[0].isna().to_numpy().nonzero()[0], :] = np.nan
        sandblasting_eff3 = sandblasting_eff3[0].dropna()
        Q_avg15min3 = Q_avg15min3.Q_santri4_bf.dropna()

        # We focus for u*>0.16
        sandblasting_eff4 = copy.deepcopy(sandblasting_eff)
        Q_avg15min4 = copy.deepcopy(Q_avg15min)
        sandblasting_eff4.iloc[Q_avg15min4.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
        Q_avg15min4.iloc[sandblasting_eff4[0].isna().to_numpy().nonzero()[0], :] = np.nan
        sandblasting_eff4[u_star_law.u_star_law < 0.16] = np.nan
        Q_avg15min4[u_star_law.u_star_law < 0.16] = np.nan

        sandblasting_eff4 = sandblasting_eff4[0].dropna()
        Q_avg15min4 = Q_avg15min4.Q_santri4_bf.dropna()

        fit = np.polyfit(np.log(Q_avg15min4 * 1000), np.log(sandblasting_eff4), 1)
        print('F/Q vs Q for u*>0.16m/s')
        print(fit)
        x_1 = sm.add_constant(np.log(Q_avg15min4 * 1000))
        res1 = sm.OLS(endog=np.log(sandblasting_eff4), exog=x_1).fit()
        print(res1.summary())
        x = np.linspace(Q_avg15min4.min() * 1000, Q_avg15min4.max() * 1000, 1000000)
        ax4.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
        # regression equations
        ax4.text(1.211, -0.256,
                 'F/Q=(%.2e)Q$^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
                 transform=ax1.transAxes,
                 color='black',
                 size=17, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, -0.310

        # # We focus for u*>0.2
        # sandblasting_eff5 = copy.deepcopy(sandblasting_eff)
        # Q_avg15min5 = copy.deepcopy(Q_avg15min)
        # sandblasting_eff5.iloc[Q_avg15min5.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
        # Q_avg15min5.iloc[sandblasting_eff5[0].isna().to_numpy().nonzero()[0], :] = np.nan
        # sandblasting_eff5[u_star_law.u_star_law < 0.2] = np.nan
        # Q_avg15min5[u_star_law.u_star_law < 0.2] = np.nan
        #
        # sandblasting_eff5 = sandblasting_eff5[0].dropna()
        # Q_avg15min5 = Q_avg15min5.Q_santri4_bf.dropna()
        #
        # fit = np.polyfit(np.log(Q_avg15min5*1000), np.log(sandblasting_eff5), 1)
        # print('F/Q vs Q for u*>0.2m/s')
        # print(fit)
        # x_1 = sm.add_constant(np.log(Q_avg15min5*1000))
        # res1 = sm.OLS(endog=np.log(sandblasting_eff5), exog=x_1).fit()
        # print(res1.summary())
        # x = np.linspace(Q_avg15min5.min()*1000, Q_avg15min5.max()*1000, 1000000)
        # ax4.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
        # # regression equations
        # ax4.text(1.211, -0.310,
        #          'F/Q=(%.2e)Q$^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
        #          transform=ax1.transAxes,
        #          color='#EE9A00',
        #          size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, -0.380

        ax4.set_xscale('log')
        ax4.set_yscale('log')
        ax4.set_ylim(10 ** (-10), 5 * 10 ** (-3))
        # ax4.set_xlim(10 ** (-7), 10 ** (0))
        ax4.set_xlim(10 ** (-1), 10 ** (3))
        ax4.set_ylabel('F/Q (m⁻¹)', fontsize=17)
        ax4.set_xlabel('Q (gm⁻¹s⁻¹)', fontsize=17)
        ax4.set_axisbelow(True)
        ax4.yaxis.grid(which='major', color='black', linestyle='dashed')
        ax4.yaxis.grid(which='minor', color='gray', linestyle='dashed')
        ax4.xaxis.grid(which='major', color='black', linestyle='dashed')
        ax4.xaxis.grid(which='minor', color='gray', linestyle='dashed')
        ax4.minorticks_on()

        # Adding the colorbar
        cbaxes = fig2.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig2.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        # axcb.mappable.set_clim(-6,2)
        axcb.set_label('Wind direction 2m (°)', fontsize=17, labelpad=-44)
        fig2.text(0.07, 0.865, '(a)', fontsize=18)
        fig2.text(0.49, 0.865, '(b)', fontsize=18)
        fig2.text(0.07, 0.465, '(c)', fontsize=18)
        fig2.text(0.49, 0.465, '(d)', fontsize=18)
        fig2.tight_layout()
        fig2.set_size_inches(18, 12)
        fig2.savefig(path_folder + '/' + name+str(diameters_aggreg_iceland.diam_mean[bin])+'.png', bbox_inches='tight', dpi=600)


if fig05 == True:
    plt.rc('ytick', labelsize=15)
    plt.rc('xtick', labelsize=15)
    plot_fig05(u_star_law_iceland, sdir_avg15min_iceland, F_diffusive_nb_aggregate_iceland,
               F_diffusive_mass_aggregate_iceland, Q_avg15min,diameters_aggreg_iceland,
               True,
               'figfluxes_against_u_starQ_',
               path_folder)





u_star_law_iceland, sdir_avg15min_iceland, F_diffusive_nb_iceland, F_diffusive_nb_aggregate_iceland,
           F_diffusive_mass_iceland, F_diffusive_mass_aggregate_iceland, Q_avg15min, dmean_15min,
           True, True, '',
           'figfluxes_against_u_star086to19_morocco.png', 'dmean_against_u_star.png',
           path_folder


#morocco
def plot_fig04(u_star_la, sdir_avg15mi, F_diffusive_n, F_diffusive_mas, Q_avg15mi, dmean_15mi,
               lower_limit_PSD_bin, common_vals, select_wind_dir, dir_w, name, name2, path_folder):
    # This figure has to be done with the integrated resolution of the bins (4 by 4)
    # select_wind_dir==True means we want to make the plot considering only one wind direction
    # dir_w=='mhamid'means we consider only wind direction coming from M'hamid'
    # common_vals==True means we consider exactly the same values of F and Q
    F_diffusive_mass = copy.deepcopy(F_diffusive_mas)
    F_diffusive_nb = copy.deepcopy(F_diffusive_n)
    # We remove the diffusive_flux values in which total net diffusive flux in mass and number is negative
    F_diffusive_mass.iloc[(np.where(F_diffusive_nb.Cn < 0))[0]] = np.nan
    F_diffusive_nb.iloc[(np.where(F_diffusive_mass.Cn_mass < 0))[0]] = np.nan
    F_diffusive_mass.iloc[(np.where(F_diffusive_mass.Cn_mass < 0))[0]] = np.nan
    F_diffusive_nb.iloc[(np.where(F_diffusive_nb.Cn < 0))[0]] = np.nan
    sdir_avg15min = copy.deepcopy(sdir_avg15mi)
    Q_avg15min = copy.deepcopy(Q_avg15mi)
    u_star_law = copy.deepcopy(u_star_la)
    dmean_15min = copy.deepcopy(dmean_15mi)
    # We also select only the timesteps in which all the bins above the anthropogenic mode are positive
    F_diffusive_nb.loc[
        F_diffusive_mass[(F_diffusive_mass.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass.loc[
        F_diffusive_nb[(F_diffusive_nb.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
    # we filter the rest of the negative values
    F_diffusive_nb.loc[
        F_diffusive_nb[(F_diffusive_nb.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass.loc[
        F_diffusive_mass[(F_diffusive_mass.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
    # We recalculate the total nb and mass of particles removing the first 2 bins in integrated size bin
    # So cn and cn_mass are the total amount of particles from 0.36microns to 15.39 microns
    F_diffusive_nb.Cn = F_diffusive_nb.iloc[:, 5:-1].sum(axis=1, min_count=1)
    F_diffusive_mass.Cn_mass = F_diffusive_mass.iloc[:, 5:-1].sum(axis=1, min_count=1)
    if common_vals == True:
        # We remove the diffusive_flux values in which saltation flux is nan
        F_diffusive_mass.iloc[Q_avg15min.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
        Q_avg15min.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
        dmean_15min.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
    sandblasting_eff = pd.DataFrame((F_diffusive_mass.Cn_mass / 10 ** (9)) / (Q_avg15min.Q_santri4_bf))

    F_diffusive_mass_haboob6 = F_diffusive_mass.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
    Q_avg15min_haboob6 = Q_avg15min.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
    sandblasting_eff_haboob6 = sandblasting_eff.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
    sdir_avg15min_haboob6 = sdir_avg15min.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
    F_diffusive_mass_haboob4 = F_diffusive_mass.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
    Q_avg15min_haboob4 = Q_avg15min.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
    sandblasting_eff_haboob4 = sandblasting_eff.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
    sdir_avg15min_haboob4 = sdir_avg15min.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
    u_star_law_haboob6 = u_star_law.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
    u_star_law_haboob4 = u_star_law.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
    if select_wind_dir == True:
        if dir_w == 'mhamid':
            F_diffusive_mass.loc[(sdir_avg15min.sdir02 < 45) | (sdir_avg15min.sdir02 > 90)] = np.nan
            u_star_law.loc[(sdir_avg15min.sdir02 < 45) | (sdir_avg15min.sdir02 > 90)] = np.nan
            Q_avg15min.loc[(sdir_avg15min.sdir02 < 45) | (sdir_avg15min.sdir02 > 90)] = np.nan
            sandblasting_eff.loc[(sdir_avg15min.sdir02 < 45) | (sdir_avg15min.sdir02 > 90)] = np.nan
            sdir_avg15min.loc[(sdir_avg15min.sdir02 < 45) | (sdir_avg15min.sdir02 > 90)] = np.nan
        else:
            F_diffusive_mass.loc[(sdir_avg15min.sdir02 < 225) | (sdir_avg15min.sdir02 > 270)] = np.nan
            u_star_law.loc[(sdir_avg15min.sdir02 < 225) | (sdir_avg15min.sdir02 > 270)] = np.nan
            Q_avg15min.loc[(sdir_avg15min.sdir02 < 225) | (sdir_avg15min.sdir02 > 270)] = np.nan
            sandblasting_eff.loc[(sdir_avg15min.sdir02 < 225) | (sdir_avg15min.sdir02 > 270)] = np.nan
            sdir_avg15min.loc[(sdir_avg15min.sdir02 < 225) | (sdir_avg15min.sdir02 > 270)] = np.nan
    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=False, sharey=False,
                                                  gridspec_kw={'hspace': 0.19})
    # We plot diffusive flux in microg/m²s versus u_star_law
    plt.rc('ytick', labelsize=15)
    plt.rc('xtick', labelsize=15)
    a = np.linspace(0, 360, 9)
    colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']
    b = []
    for i in colors_new_cmap:
        b.append(mpl.colors.to_hex(i))
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        'Custom cmap', b, len(a) - 1)
    norm = mpl.colors.BoundaryNorm(a, len(a) - 1)
    ax1.minorticks_on()
    ax1.set_axisbelow(True)
    # sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=zeta_law.zeta_law, cmap=cmap, marker="*",
    #                 s=21, norm=norm, alpha=1, edgecolors='none')
    sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=sdir_avg15min.sdir02, cmap=cmap, norm=norm,
                     marker="*",
                     s=46, alpha=1, edgecolors='none', zorder=33)
    sc = ax1.scatter(u_star_law_haboob4.u_star_law, F_diffusive_mass_haboob4.Cn_mass,
                     c=sdir_avg15min_haboob4.sdir02, cmap=cmap, norm=norm, marker='s', s=33,
                     edgecolors='dimgrey', label='Haboob 04/09')
    sc = ax1.scatter(u_star_law_haboob6.u_star_law, F_diffusive_mass_haboob6.Cn_mass,
                     c=sdir_avg15min_haboob6.sdir02, cmap=cmap, norm=norm, marker="^", s=49,
                     edgecolors='dimgrey', label='Haboob 06/09')
    legend_elements = [Line2D([0], [0], linestyle='None', marker='s', color='dimgrey', label='Haboob 04/09',
                              markerfacecolor='white', markersize=8),
                       Line2D([0], [0], linestyle='None', marker='^', color='dimgrey', label='Haboob 06/09',
                              markerfacecolor='white', markersize=8)]
    ax1.legend(handles=legend_elements, loc=4, fontsize=15)
    # sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=zeta_law.zeta_law, cmap=cmap, norm=norm,marker="*",
    #                 s=21,alpha=1, edgecolors='none',zorder=10)
    # We delete nan values because if not we can't apply linear regression
    # We remove the diffusive_flux values in which total net diffusive flux in mass is negative
    F_diffusive_mass2 = copy.deepcopy(F_diffusive_mass)
    u_star_law2 = copy.deepcopy(u_star_law)
    F_diffusive_mass2.iloc[u_star_law2.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    u_star_law2.iloc[F_diffusive_mass2.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
    F_diffusive_mass2 = F_diffusive_mass2.Cn_mass.dropna()
    u_star_law2 = u_star_law2.u_star_law.dropna()
    # We focus for u*>0.16
    u_star_law2[u_star_law2 < 0.16] = np.nan
    F_diffusive_mass2[u_star_law2.isna().to_numpy().nonzero()[0]] = np.nan
    F_diffusive_mass2 = F_diffusive_mass2.dropna()
    u_star_law2 = u_star_law2.dropna()
    fit = np.polyfit(np.log(u_star_law2), np.log(F_diffusive_mass2), 1)
    x = np.linspace(u_star_law2.min(), u_star_law2.max(), 1000000)
    ax1.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
    print('F vs u* for u*>0.16m/s')
    print(fit)
    x_1 = sm.add_constant(np.log(u_star_law2))
    res1 = sm.OLS(endog=np.log(F_diffusive_mass2), exog=x_1).fit()
    slope = res1.params[0]
    print(res1.summary())
    ax1.text(0.011, 0.935,
             'F=(%.2e)u$_*^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=ax1.transAxes,
             color='black',
             size=17, bbox=dict(facecolor='white', edgecolor='none'),
             weight='bold')  # 0.011, 0.88 'F$_{{d}}$=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.1ms⁻¹'
    # We focus for u*>0.2
    # u_star_law2[u_star_law2 < 0.2] = np.nan
    # F_diffusive_mass2[u_star_law2.isna().to_numpy().nonzero()[0]] = np.nan
    # F_diffusive_mass2 = F_diffusive_mass2.dropna()
    # u_star_law2 = u_star_law2.dropna()
    # fit = np.polyfit(np.log(u_star_law2), np.log(F_diffusive_mass2), 1)
    # x = np.linspace(u_star_law2.min(), u_star_law2.max(), 1000000)
    # ax1.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
    # print('F vs u* for u*>0.2m/s')
    # print(fit)
    # x_1 = sm.add_constant(np.log(u_star_law2))
    # res1 = sm.OLS(endog=np.log(F_diffusive_mass2), exog=x_1).fit()
    # print(res1.summary())
    # ax1.text(0.011, 0.88,
    #          'F=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
    #          transform=ax1.transAxes,
    #          color='#EE9A00',
    #          size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 0.011, 0.81,
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.set_ylabel('Diffusive flux (μgm⁻²s⁻¹)', fontsize=17)
    ax1.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    ax1.set_ylim(2 * 10 ** (0), 2 * 10 ** 4)
    # ax1.set_ylim(8 * 10 ** (-4), 1 * 10 ** 4)
    ax1.set_xlim(0.1, 0.7)
    ax1.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax1.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax1.set_axisbelow(True)
    ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    # We plot saltation flux in g/ms versus u_star_law. Data are in kg but for representation we use g so we multiply by 1000
    ax2.minorticks_on()
    sc = ax2.scatter(u_star_law.u_star_law, Q_avg15min.Q_santri4_bf * 1000, c=sdir_avg15min.sdir02, cmap=cmap,
                     marker="*",
                     s=46, norm=norm, alpha=1, edgecolors='none')
    sc = ax2.scatter(u_star_law_haboob4.u_star_law, Q_avg15min_haboob4.Q_santri4_bf * 1000,
                     c=sdir_avg15min_haboob4.sdir02,
                     cmap=cmap, norm=norm, marker='s', s=33,
                     edgecolors='dimgrey', label='Haboob 04/09')
    sc = ax2.scatter(u_star_law_haboob6.u_star_law, Q_avg15min_haboob6.Q_santri4_bf * 1000,
                     c=sdir_avg15min_haboob6.sdir02,
                     cmap=cmap, norm=norm, marker="^", s=49,
                     edgecolors='dimgrey', label='Haboob 06/09')
    legend_elements = [Line2D([0], [0], linestyle='None', marker='s', color='dimgrey', label='Haboob 04/09',
                              markerfacecolor='white', markersize=8),
                       Line2D([0], [0], linestyle='None', marker='^', color='dimgrey', label='Haboob 06/09',
                              markerfacecolor='white', markersize=8)]
    ax2.legend(handles=legend_elements, loc=4, fontsize=15)
    Q_avg15min2 = copy.deepcopy(Q_avg15min)
    u_star_law4 = copy.deepcopy(u_star_law)
    Q_avg15min2.iloc[u_star_law4.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    u_star_law4.iloc[Q_avg15min2.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
    Q_avg15min2 = Q_avg15min2.Q_santri4_bf.dropna()
    u_star_law4 = u_star_law4.u_star_law.dropna()
    # We focus for u*>0.16
    u_star_law4[u_star_law4 < 0.16] = np.nan
    Q_avg15min2[u_star_law4.isna().to_numpy().nonzero()[0]] = np.nan
    Q_avg15min2 = Q_avg15min2.dropna()
    u_star_law4 = u_star_law4.dropna()
    fit = np.polyfit(np.log(u_star_law4), np.log(Q_avg15min2 * 1000), 1)
    x = np.linspace(u_star_law4.min(), u_star_law4.max(), 1000000)
    ax2.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
    print('Q vs u* for u*>0.16')
    print(fit)
    x_1 = sm.add_constant(np.log(u_star_law4))
    res1 = sm.OLS(endog=np.log(Q_avg15min2 * 1000), exog=x_1).fit()
    print(res1.summary())
    ax2.text(1.211, 0.935,
             'Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=ax1.transAxes,
             color='black',
             size=17, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, 0.88
    # # We focus for u*>0.2
    # u_star_law4[u_star_law4 < 0.2] = np.nan
    # Q_avg15min2[u_star_law4.isna().to_numpy().nonzero()[0]] = np.nan
    # Q_avg15min2 = Q_avg15min2.dropna()
    # u_star_law4 = u_star_law4.dropna()
    # fit = np.polyfit(np.log(u_star_law4), np.log(Q_avg15min2*1000), 1)
    # x = np.linspace(u_star_law4.min(), u_star_law4.max(), 1000000)
    # ax2.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
    # print('Q vs u* for u*>0.2')
    # print(fit)
    # x_1 = sm.add_constant(np.log(u_star_law4))
    # res1 = sm.OLS(endog=np.log(Q_avg15min2*1000), exog=x_1).fit()
    # print(res1.summary())
    # ax2.text(1.211, 0.88,
    #          'Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
    #          transform=ax1.transAxes,
    #          color='#EE9A00',
    #          size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, 0.81
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_ylabel('Saltation flux (gm⁻¹s⁻¹)', fontsize=17)
    ax2.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    ax2.set_ylim(1 * 10 ** (-1), 10 ** 3)
    # ax2.set_ylim(1 * 10 ** (-5), 10 ** 0)
    ax2.set_xlim(0.1, 0.7)
    ax2.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax2.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax2.set_axisbelow(True)
    ax2.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax2.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax2.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax2.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    sc = ax3.scatter(u_star_law.u_star_law, sandblasting_eff, c=sdir_avg15min.sdir02, cmap=cmap, marker="*", s=46,
                     norm=norm, alpha=1, edgecolors='none')
    sc = ax3.scatter(u_star_law_haboob4.u_star_law, sandblasting_eff_haboob4, c=sdir_avg15min_haboob4.sdir02,
                     cmap=cmap, norm=norm, marker='s', s=33,
                     edgecolors='dimgrey', label='Haboob 04/09')
    sc = ax3.scatter(u_star_law_haboob6.u_star_law, sandblasting_eff_haboob6, c=sdir_avg15min_haboob6.sdir02,
                     cmap=cmap, norm=norm, marker="^", s=49,
                     edgecolors='dimgrey', label='Haboob 06/09')
    legend_elements = [Line2D([0], [0], linestyle='None', marker='s', color='dimgrey', label='Haboob 04/09',
                              markerfacecolor='white', markersize=8),
                       Line2D([0], [0], linestyle='None', marker='^', color='dimgrey', label='Haboob 06/09',
                              markerfacecolor='white', markersize=8)]
    ax3.legend(handles=legend_elements, loc=4, fontsize=15)
    sandblasting_eff2 = copy.deepcopy(sandblasting_eff)
    u_star_law5 = copy.deepcopy(u_star_law)
    sandblasting_eff2.iloc[u_star_law5.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    u_star_law5.iloc[sandblasting_eff2[0].isna().to_numpy().nonzero()[0], :] = np.nan
    sandblasting_eff2 = sandblasting_eff2[0].dropna()
    u_star_law5 = u_star_law5.u_star_law.dropna()
    # We focus for u*>0.16
    u_star_law5[u_star_law5 < 0.16] = np.nan
    sandblasting_eff2[u_star_law5.isna().to_numpy().nonzero()[0]] = np.nan
    sandblasting_eff2 = sandblasting_eff2.dropna()
    u_star_law5 = u_star_law5.dropna()
    fit = np.polyfit(np.log(u_star_law5), np.log(sandblasting_eff2), 1)
    x = np.linspace(u_star_law5.min(), u_star_law5.max(), 1000000)
    ax3.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
    print('F/Q vs u* for u*>0.16m/s')
    print(fit)
    x_1 = sm.add_constant(np.log(u_star_law5))
    res1 = sm.OLS(endog=np.log(sandblasting_eff2), exog=x_1).fit()
    print(res1.summary())
    ax3.text(0.011, -0.25,
             'F/Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=ax1.transAxes,
             color='black',
             size=17, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 0.011, -0.307
    # # We focus for u*>0.2
    # u_star_law5[u_star_law5 < 0.2] = np.nan
    # sandblasting_eff2[u_star_law5.isna().to_numpy().nonzero()[0]] = np.nan
    # sandblasting_eff2 = sandblasting_eff2.dropna()
    # u_star_law5 = u_star_law5.dropna()
    # fit = np.polyfit(np.log(u_star_law5), np.log(sandblasting_eff2), 1)
    # x = np.linspace(u_star_law5.min(), u_star_law5.max(), 1000000)
    # ax3.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
    # print('F/Q vs u* for u*>0.2m/s')
    # print(fit)
    # x_1 = sm.add_constant(np.log(u_star_law5))
    # res1 = sm.OLS(endog=np.log(sandblasting_eff2), exog=x_1).fit()
    # print(res1.summary())
    # ax3.text(0.011, -0.307,
    #          'F/Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
    #          transform=ax1.transAxes,
    #          color='#EE9A00',
    #          size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 0.011, -0.377
    ax3.set_xscale('log')
    ax3.set_yscale('log')
    ax3.set_ylim(10 ** (-6), 5 * 10 ** (-3))
    ax3.set_xlim(0.1, 0.7)
    ax3.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax3.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax3.set_ylabel('F/Q (m⁻¹)', fontsize=17)
    ax3.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    ax3.set_axisbelow(True)
    ax3.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax3.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax3.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax3.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax3.minorticks_on()
    sc = ax4.scatter(Q_avg15min.Q_santri4_bf * 1000, sandblasting_eff, c=sdir_avg15min.sdir02, cmap=cmap, marker="*",
                     s=46,
                     norm=norm, alpha=1, edgecolors='none')  # s=18 and alpha=0.2 //alpha=0.3 and marker='o'
    sc = ax4.scatter(Q_avg15min_haboob4.Q_santri4_bf * 1000, sandblasting_eff_haboob4, c=sdir_avg15min_haboob4.sdir02,
                     cmap=cmap, norm=norm, marker='s', s=33,
                     edgecolors='dimgrey', label='Haboob 04/09')
    sc = ax4.scatter(Q_avg15min_haboob6.Q_santri4_bf * 1000, sandblasting_eff_haboob6, c=sdir_avg15min_haboob6.sdir02,
                     cmap=cmap, norm=norm, marker="^", s=49,
                     edgecolors='dimgrey', label='Haboob 06/09')
    legend_elements = [Line2D([0], [0], linestyle='None', marker='s', color='dimgrey', label='Haboob 04/09',
                              markerfacecolor='white', markersize=8),
                       Line2D([0], [0], linestyle='None', marker='^', color='dimgrey', label='Haboob 06/09',
                              markerfacecolor='white', markersize=8)]
    ax4.legend(handles=legend_elements, loc=4, fontsize=15)
    sandblasting_eff3 = copy.deepcopy(sandblasting_eff)
    Q_avg15min3 = copy.deepcopy(Q_avg15min)
    sandblasting_eff3.iloc[Q_avg15min3.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
    Q_avg15min3.iloc[sandblasting_eff3[0].isna().to_numpy().nonzero()[0], :] = np.nan
    sandblasting_eff3 = sandblasting_eff3[0].dropna()
    Q_avg15min3 = Q_avg15min3.Q_santri4_bf.dropna()
    # We focus for u*>0.16
    sandblasting_eff4 = copy.deepcopy(sandblasting_eff)
    Q_avg15min4 = copy.deepcopy(Q_avg15min)
    sandblasting_eff4.iloc[Q_avg15min4.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
    Q_avg15min4.iloc[sandblasting_eff4[0].isna().to_numpy().nonzero()[0], :] = np.nan
    sandblasting_eff4[u_star_law.u_star_law < 0.16] = np.nan
    Q_avg15min4[u_star_law.u_star_law < 0.16] = np.nan
    sandblasting_eff4 = sandblasting_eff4[0].dropna()
    Q_avg15min4 = Q_avg15min4.Q_santri4_bf.dropna()
    fit = np.polyfit(np.log(Q_avg15min4 * 1000), np.log(sandblasting_eff4), 1)
    print('F/Q vs Q for u*>0.16m/s')
    print(fit)
    x_1 = sm.add_constant(np.log(Q_avg15min4 * 1000))
    res1 = sm.OLS(endog=np.log(sandblasting_eff4), exog=x_1).fit()
    print(res1.summary())
    x = np.linspace(Q_avg15min4.min() * 1000, Q_avg15min4.max() * 1000, 1000000)
    ax4.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
    # regression equations
    ax4.text(1.211, -0.256,
             'F/Q=(%.2e)Q$^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=ax1.transAxes,
             color='black',
             size=17, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, -0.310
    # # We focus for u*>0.2
    # sandblasting_eff5 = copy.deepcopy(sandblasting_eff)
    # Q_avg15min5 = copy.deepcopy(Q_avg15min)
    # sandblasting_eff5.iloc[Q_avg15min5.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
    # Q_avg15min5.iloc[sandblasting_eff5[0].isna().to_numpy().nonzero()[0], :] = np.nan
    # sandblasting_eff5[u_star_law.u_star_law < 0.2] = np.nan
    # Q_avg15min5[u_star_law.u_star_law < 0.2] = np.nan
    #
    # sandblasting_eff5 = sandblasting_eff5[0].dropna()
    # Q_avg15min5 = Q_avg15min5.Q_santri4_bf.dropna()
    #
    # fit = np.polyfit(np.log(Q_avg15min5*1000), np.log(sandblasting_eff5), 1)
    # print('F/Q vs Q for u*>0.2m/s')
    # print(fit)
    # x_1 = sm.add_constant(np.log(Q_avg15min5*1000))
    # res1 = sm.OLS(endog=np.log(sandblasting_eff5), exog=x_1).fit()
    # print(res1.summary())
    # x = np.linspace(Q_avg15min5.min()*1000, Q_avg15min5.max()*1000, 1000000)
    # ax4.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
    # # regression equations
    # ax4.text(1.211, -0.310,
    #          'F/Q=(%.2e)Q$^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
    #          transform=ax1.transAxes,
    #          color='#EE9A00',
    #          size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, -0.380
    ax4.set_xscale('log')
    ax4.set_yscale('log')
    ax4.set_ylim(10 ** (-6), 5 * 10 ** (-3))
    # ax4.set_xlim(10 ** (-7), 10 ** (0))
    ax4.set_xlim(10 ** (-1), 10 ** (3))
    ax4.set_ylabel('F/Q (m⁻¹)', fontsize=17)
    ax4.set_xlabel('Q (gm⁻¹s⁻¹)', fontsize=17)
    ax4.set_axisbelow(True)
    ax4.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax4.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax4.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax4.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax4.minorticks_on()
    # Adding the colorbar
    cbaxes = fig2.add_axes([0.13, 0.92, 0.765, 0.01])
    axcb = fig2.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
    axcb.ax.tick_params(labelsize=12)
    axcb.solids.set(alpha=1)
    # axcb.mappable.set_clim(-6,2)
    axcb.set_label('Wind direction 2m (°)', fontsize=17, labelpad=-44)
    fig2.text(0.07, 0.865, '(a)', fontsize=18)
    fig2.text(0.49, 0.865, '(b)', fontsize=18)
    fig2.text(0.07, 0.465, '(c)', fontsize=18)
    fig2.text(0.49, 0.465, '(d)', fontsize=18)
    fig2.tight_layout()
    fig2.set_size_inches(18, 12)
    fig2.savefig(path_folder + '/' + name, bbox_inches='tight', dpi=600)
    plt.figure()
    plt.plot(dmean_15min.dmean_Q_santri4)
    dateFmt = md.DateFormatter('%d%b')
    xlocator = md.HourLocator(byhour=[12])
    hours = md.DayLocator(interval=1)  # mark every day at 00min
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.gca().set_xlim(dmean_15min.index[0], dmean_15min.index[len(dmean_15min.index) - 1])
    plt.gca().xaxis.set_major_formatter(dateFmt)
    plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    plt.ylabel('dmean saltation flux (µm)', fontsize=20)
    plt.rc('ytick', labelsize=12)
    plt.rc('xtick', labelsize=12)
    plt.yticks(fontsize=16)
    plt.xticks(fontsize=16)
    for index, label in enumerate(plt.gca().xaxis.get_ticklabels()):
        if index % 2 != 0:
            label.set_visible(False)
    fig3, ax1 = plt.subplots(nrows=1, ncols=1, sharex=False, sharey=False,
                             gridspec_kw={'hspace': 0.19})
    # We plot diffusive flux in microg/m²s versus u_star_law
    plt.rc('ytick', labelsize=15)
    plt.rc('xtick', labelsize=15)
    a = np.linspace(0, 360, 9)
    colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']
    b = []
    for i in colors_new_cmap:
        b.append(mpl.colors.to_hex(i))
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        'Custom cmap', b, len(a) - 1)
    norm = mpl.colors.BoundaryNorm(a, len(a) - 1)
    ax1.minorticks_on()
    ax1.set_axisbelow(True)
    # sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=zeta_law.zeta_law, cmap=cmap, marker="*",
    #                 s=21, norm=norm, alpha=1, edgecolors='none')
    sc = ax1.scatter(u_star_law.u_star_law, dmean_15min.dmean_Q_santri4, c=sdir_avg15min.sdir02, cmap=cmap, norm=norm,
                     marker="*",
                     s=46, alpha=1, edgecolors='none', zorder=33)
    ax1.set_xscale('log')
    # ax1.set_yscale('log')
    ax1.set_ylabel('Mean diam saltation flux (μm)', fontsize=17)
    ax1.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    # ax1.set_ylim(2 * 10 ** (0), 2 * 10 ** 4)
    # ax1.set_ylim(8 * 10 ** (-4), 1 * 10 ** 4)
    ax1.set_xlim(0.1, 0.7)
    ax1.set_ylim(115, 300)
    ax1.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax1.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax1.set_axisbelow(True)
    ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    # Adding the colorbar
    cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
    axcb = fig3.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
    axcb.ax.tick_params(labelsize=12)
    axcb.solids.set(alpha=1)
    # axcb.mappable.set_clim(-6,2)
    axcb.set_label('Wind direction 2m (°)', fontsize=17, labelpad=-44)
    fig3.tight_layout()
    fig3.set_size_inches(18, 12)
    fig3.savefig(path_folder + '/' + name2, bbox_inches='tight', dpi=600)


plot_fig04(u_star_law, sdir_avg15min, F_diffusive_nb_aggregate_mor, F_diffusive_mass_aggregate_mor, Q_avg15min, dmean_15min,
           lower_limit_PSD_bin, True, False, '',
           'fig04.png',
           path_folder)

plot_fig04(u_star_law, sdir_avg15min, F_diffusive_nb_aggregate_mor, F_diffusive_mass_aggregate_mor, Q_avg15min, dmean_15min,
           lower_limit_PSD_bin=2,True, True, '',
           'figfluxes_against_u_star086to19_morocco.png', 'dmean_against_u_star.png',
           path_folder)



u_star_la, sdir_avg15mi, F_diffusive_n, F_diffusive_mas, Q_avg15mi, dmean_15mi,
               lower_limit_PSD_bin, common_vals, select_wind_dir, dir_w, name, name2, path_folder


nb_weighted_diameter_upper = nb_weighted_diameter(psd_dataframe_upper_15avg_iceland/pow(10, 6), diameters_fidas_iceland, type_mean_diam='log_mean')
nb_weighted_diameter_lower = nb_weighted_diameter(psd_dataframe_lower_15avg_iceland/pow(10, 6), diameters_fidas_iceland, type_mean_diam='log_mean')