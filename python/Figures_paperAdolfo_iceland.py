#!/usr/bin/env python
#program updated on 7th sept 2022
import pandas as pd
import numpy as np
import datetime
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
from Open_netcdf_files import open_netcdf_sylv,open_netcdf_psd_soil,open_psd_netcdf,open_saltation_netcdf,open_psd_level2_netcdf, open_friction_vel_netcdf, open_datalogger_netcdf, open_any_netcdf
from collections import OrderedDict
from calculations_PSD import flux_uncert_wd_u_star_avg_with_norm,flux_uncert_wd_u_star_avg_norm,flux_uncert_wd_u_star_avg2,flux_total_uncert_wd_u_star_avg,flux_uncert_syst_wd_u_star_avg,flux_uncert_wd_u_star_avg,variable_classified_per_interval_ustar,dM_dlogd_kok2011,dN_dlogd_kok2011,flux_u_star_or_zeta_avg,psd_classified_per_interval_ustar,psd_u_star_or_zeta_avg,variable_classified_per_wd_per_interval_ustar,flux_wd_u_star_or_zeta_avg,psd_per_wind_direction_per_u_star_or_zeta,psd_wd_u_star_or_zeta_avg,psd_classified_per_wd,PSD_in_mass, PSD_mean,PSD_median,PSD_P10,PSD_P90, PSD_in_volume,vol_weighted_diameter,nb_weighted_diameter,variable_classified_per_wd
from plots_PSD import plot_PSD_together_upper_lower,plot_PSD_together_dust_fluxes,plot_total_dust_flux_nb_per_bin, plot_total_dust_flux_mass_per_bin, plot_total_dust_flux_nb, plot_total_dust_flux_mass, plot_comparison_total_dust_flux_nb
from matplotlib.pyplot import cm
import math
from plots_PSD import plot_mean_PSD_ustar_int,plot_total_nb_15min1h2h,plot_total_nb_15min
from matplotlib.ticker import AutoMinorLocator
from wind_direction_mean_functions import wind_components, wind_direction, mean_sdir
from plots_PSD import type_plot
from plots import plot_twovariables_series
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

figplot_fig_atmospheric_conditions=False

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

path_folder = '/home/Earth/cgonzal6/Documents/Cristina/iceland/new_graphs/'

################### DATA FROM ICELAND ################################
# Specify the path of the file that you want to open
common_path = '/esarchive/scratch/cgonzal6'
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
del wind_comp_02, wind_comp_008, wind_comp_004, wind_comp_10, wind_comp_05
sdir_avg15min_iceland = mean_sdir(wind_comp)  # We calculate 15min avg wind direction of 2 sonics


######## TEMPERATURE 0.5m ##########
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/temp_rh/t005.nc'  # Path where it is the temperature at 0,5m file
t005 = open_datalogger_netcdf(path, Freq, dat_nb)
t005 = t005.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
######## RELATIVE HUMIDITY 0.5m ##########
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/temp_rh/rh005.nc'  # Path where it is the relative humidity at 0.5m file
rh005 = open_datalogger_netcdf(path, Freq, dat_nb)
rh005 = rh005.replace(-9999, np.nan)  # This is to replace all the -9999 by nans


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
smch1_avg15min = smch1_avg15min.loc[interval_of_study_start:interval_of_study_end]
smch2_avg15min = smch2_avg15min.loc[interval_of_study_start:interval_of_study_end]
smcv_avg15min = smcv_avg15min.loc[interval_of_study_start:interval_of_study_end]
t005_avg15min = t005.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
rh005_avg15min = rh005.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
wspd_avg15min = wspd.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00

#Dew point
Td=t005_avg15min.t005-(100-rh005_avg15min.rh005)/5
B1=243.04
A1=17.625
C1=610.94
Td2=(B1*(np.log(rh005_avg15min.rh005/100)+(A1*t005_avg15min.t005)/(B1+t005_avg15min.t005)))/(A1-np.log(rh005_avg15min.rh005/100)-(A1*t005_avg15min.t005)/(B1+t005_avg15min.t005))

#Load camera data from Konrad
cam_data=pd.read_excel('/home/Earth/cgonzal6/Documents/Cristina/iceland/N3E_Cam_time_series.xlsx')
cam_data.index = pd.to_datetime(cam_data.iloc[:,0], format='%Y-%m-%d %H:%M:%S')

#For Iceland we have 62 efficient bins (0.48-42.16 microns)
###We aggregate by four the intervals once the PSD has been transformed to mass
psd_dataframe_upper_aggregate_iceland, psd_dataframe_lower_aggregate_iceland, F_diffusive_nb_aggregate_iceland,deposition_flux_nb_dry_dep_aggregate_iceland, diameters_aggreg_iceland = aggregation_intervals(
    psd_dataframe_upper_15avg_iceland,
    psd_dataframe_lower_15avg_iceland, F_diffusive_nb_iceland,deposition_flux_nb_dry_dep_ice, diameters_fidas_iceland, nb_group_int=4, last_col=True,tot='Cn',campaign='Iceland')
psd_dataframe_upper_mass_aggregate_iceland, psd_dataframe_lower_mass_aggregate_iceland, F_diffusive_mass_aggregate_iceland,deposition_flux_mass_dry_dep_aggregate_iceland, diameters_aggreg_iceland = aggregation_intervals(
    psd_dataframe_upper_15avg_iceland_mass,
    psd_dataframe_lower_15avg_iceland_mass, F_diffusive_mass_iceland, deposition_flux_mass_dry_dep_ice,diameters_fidas_iceland, nb_group_int=4, last_col=True,tot='Cn_mass',campaign='Iceland')


def plot_fig_atmospheric_conditions_final(cam_data,Td,t005_avg15min, rh005_avg15min, smch1_avg15min, smch2_avg15min, smcv_avg15min,wspd_avg15min, dataframe_15min_mass,
               diameters, lab_15min, x, yaxis_log, rel_conc, path_folder):
    # dataframe_15min, dataframe_1h and dataframe_2h must contain a column called "Cn" which is the total amount of particles (cm⁻3) in the whole range
    # dataframe_15min_mass, dataframe_1h_mass and dataframe_2h_mass must contain a column called "Cn_mass" which is the total amount of mass (microgr/m3) in the whole range
    # lab_15min, lab_1h, lab_2h : labels of the lines plotted in the figures
    # Title of the whole plot: example -> Fidas1 or Fidas2
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    # diameters is a dataframe containing 3 columns called "diam_min", "diam_mean" and "diam_max"
    # type_mean_diam=='mean' or type_mean_diam=='log_mean'
    # If we choose mean this means we use the intermediate value between the two ends of each size interval
    # if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    # yaxis_log == True or ==False
    # rel_conc == True or ==False
    # type_mean_diam=='mean' or type_mean_diam=='log_mean'
    # daily plot x==1; monthly plot x==2; hourly plot x==3


    hours, dateFmt, xlocator = type_plot(x)
    plt.rc('ytick', labelsize=24)
    plt.rc('xtick', labelsize=24)
    # yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
    # rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes

    last_col = dataframe_15min_mass.shape[1] - 1

    gs_top = plt.GridSpec(4, 1, hspace=0.07)
    gs_base = plt.GridSpec(4, 1, hspace=0.26)
    fig = plt.figure()
    ax_top = fig.add_subplot(gs_top[0, :])  # Need to create the first one to share...
    other_axes_top = [fig.add_subplot(gs_top[i, :], sharex=ax_top) for i in range(1, 3)]
    top_axes = [ax_top] + other_axes_top

    bottom_axes = fig.add_subplot(gs_base[3, :])  # Need to create the first one to share...

    # Hide shared x-tick labels
    for ax in top_axes:
        plt.setp(ax.get_xticklabels(), visible=False)

    ax8 = top_axes[0]
    # Subplot temp and relative humidity at 0.5m
    #ax9 = ax8.twinx()
    #ax9.set_ylabel('RH (%)', fontsize=24)
    #ax9.set_yticks(np.linspace(30, 100, 8))
    #ax9.set_ylim(30, 100)
    #ax9.yaxis.set_minor_locator(AutoMinorLocator(2))
    #ax9.tick_params(axis='both', which='minor', length=5, labelsize=22)
    #ax8.tick_params(axis='both', which='minor', length=5, labelsize=22)
    #lns2 = ax9.plot(rh005_avg15min.index, rh005_avg15min['rh005'], label='RH 0.5m', color='#008B00')
    lns1 = ax8.plot(t005_avg15min.index, t005_avg15min['t005'], label='0.5m', color='#8B0000')
    #lns3 = ax8.plot(Td.index, Td, label='Dew point temp.', color='#63B8FF')
    lns = lns1
    labs = [l.get_label() for l in lns]
    leg = ax8.legend(lns, labs,framealpha=1, frameon=True, loc='lower left',bbox_to_anchor=(0, -0.02), borderpad=0.2, fontsize=24, markerscale=10, ncol=3)  # Legend
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    # ax8.set_ylabel('Temperature (º)',fontsize=14)
    ax8.grid(b=True, which='major', color='k', linestyle='-')
    ax8.grid(b=True, which='minor', color='grey', linestyle='--')
    ax8.set_yticks(np.linspace(0, 25, 6))
    ax8.set_ylim(0, 25)
    ax8.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax8.set_xlim(rh005_avg15min.index[0], rh005_avg15min.index[len(rh005_avg15min.index) - 1])
    ax8.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax8.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax8.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    ax5=top_axes[1]
    #Subplot wind speed
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd004'], label='0.4m', color='#8B0000')
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd008'], label='0.8m', color='#EE6A50')
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd02'], label='2m', color='goldenrod')
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd05'], label='5m', color='#63B8FF')
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd10'], label='9.9m', color='#00008B')
    # colors: (252 / 255, 209 / 255, 197 / 255), (112 / 255, 160 / 255, 205 / 255), (178 / 255, 178 / 255, 178 / 255), (128 / 255, 205 / 255, 193 / 255),(153 / 255, 0 / 255, 2 / 255)
    #colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']
    #ax5.tick_params(axis='both', which='minor', length=5, labelsize=30)
    #ax5.set_ylabel('Wind (m/s)', fontsize=18)
    ax5.set_ylim(bottom=0, top = 25)
    #ax2.margins(0)
    leg = ax5.legend(framealpha=1, frameon=True,borderpad=0.2, fontsize=24, markerscale=10, loc='best', ncol=5)
    leg_lines = leg.get_lines()
    ax5.set_yticks(np.linspace(0,25,6))
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    ax5.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax5.grid(b=True, which='major', color='k', linestyle='-')
    ax5.grid(b=True, which='minor', color='grey', linestyle='--')
    ax5.set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index)-1])
    ax5.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax5.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax5.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

    # Subplot soil humidity sensors
    ax1 = top_axes[2]
    for index_lines in cam_data[cam_data.Water==2].index:
        ax1.axvline(x=index_lines, color='dodgerblue', alpha=0.15,linewidth=2)
    for index_lines in cam_data[cam_data.Water==1].index:
        ax1.axvline(x=index_lines, color='paleturquoise', alpha=0.3,linewidth=2)
    for index_lines in cam_data[cam_data.Rain==2].index:
        ax1.axvline(x=index_lines, color='darkgreen', alpha=0.4,linewidth=2)
    ax1.plot(smch1_avg15min.loc[:'2021-08-28 00:00:00'].index, smch1_avg15min['smch1'].loc[:'2021-08-28 00:00:00'], label='VWC1', color='#8B0000',linewidth=3)
    ax1.plot(smch1_avg15min.loc['2021-08-28 00:00:00':].index, smch1_avg15min['smch1'].loc['2021-08-28 00:00:00':], color='#8B0000', linestyle=(0,(5,1)),linewidth=3)
    ax1.plot(smch2_avg15min.loc[:'2021-08-28 00:00:00'].index, smch2_avg15min['smch2'].loc[:'2021-08-28 00:00:00'], label='VWC2', color='#EE6A50',linewidth=3)
    ax1.plot(smch2_avg15min.loc['2021-08-28 00:00:00':].index, smch2_avg15min['smch2'].loc['2021-08-28 00:00:00':],
             color='#EE6A50', linestyle='dashed',linewidth=3)
    ax1.plot(smcv_avg15min.loc[:'2021-08-28 00:00:00'].index, smcv_avg15min['smcv'].loc[:'2021-08-28 00:00:00'], label='VWC3', color='goldenrod',linewidth=3)
    ax1.plot(smcv_avg15min.loc['2021-08-28 00:00:00':].index, smcv_avg15min['smcv'].loc['2021-08-28 00:00:00':], color='goldenrod', linestyle=(0,(5,1)),linewidth=3)
    # ax4.set_ylim(bottom=0, top=0.27)
    # ax2.margins(0)
    leg = ax1.legend(framealpha=1, frameon=True,borderpad=0.2, fontsize=24, markerscale=10, loc='upper left', ncol=3)
    leg_lines = leg.get_lines()
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    # Create custom legend handles for vertical lines
    legend_elements = [Line2D([0.5, 0.5], [0, 0.5], color='dodgerblue', linewidth=2, label='Flood on site'),
                       Line2D([0.5, 0.5], [0, 0.5], color='paleturquoise', linewidth=2, label='Flood in distance'),
                       Line2D([0.5, 0.5], [0, 0.5], color='darkgreen', linewidth=2, label='Rain on site')]
    leg2=ax1.legend(handles=legend_elements,framealpha=1, frameon=True,borderpad=0.2, fontsize=24, loc='upper right')
    for line in leg2.get_lines():
        line.set_linewidth(4.0)
    # Restore the first legend
    ax1.add_artist(leg)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    #ax1.tick_params(axis='both', which='minor', length=5, labelsize=22)
    ax1.set_xlim(smch1_avg15min.index[0], smch1_avg15min.index[len(smch1_avg15min.index) - 1])
    ax1.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    # Subplot mass concent 15min
    ax3 = bottom_axes
    ax3.plot(dataframe_15min_mass.index,
             dataframe_15min_mass['Cn_mass'], label=lab_15min, color='black')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax3.set_ylabel(' Mass conc.(μgm⁻³)', fontsize=18)
    ax3.set_yscale('log')
    # ax1.set_ylim(bottom=0, top = 1200)
    #ax3.tick_params(axis='both', labelsize=22)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    # ax1.yaxis.set_minor_locator(AutoMinorLocator())

    # 8B7500
    colors_new_cmap = ['#00008B', '#104E8B', '#436EEE', '#63B8FF', '#76EEC6', '#EEC900', '#CD8162', '#8B7500',
                       '#8B5A00', '#8B2323']
    b = []
    for i in colors_new_cmap:
        b.append(mpl.colors.to_hex(i))

    cmap2 = mpl.colors.LinearSegmentedColormap.from_list(
        'Custom cmap', b, 9)
    ax4 = ax3.twinx()
    CS = ax4.contourf(dataframe_15min_mass.index, diameters.diam_mean,
                      np.transpose(dataframe_15min_mass.iloc[:, 0:last_col]),
                      locator=ticker.LogLocator(), cmap=cmap2, alpha=0.5)
    if yaxis_log == True:
        ax4.set_yscale('log')
    p2 = ax4.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.273, p2[2] - p2[0], 0.014])
    cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out', length=3, pad=-0.02, labelsize=20)
    cbar.solids.set(alpha=0.8)
    if rel_conc == True:
        cbar.set_label('% Mass concent. per bin between 0.49-42.17µm (%)', fontsize=22, labelpad=-18, y=0.8)
    else:
        cbar.set_label('Mass concent. per bin between 0.49-42.17µm (μgm⁻³)', fontsize=22, labelpad=-18, y=0.8)
    ax4.set_ylabel('$\mathregular{D_i}$ (μm)', fontsize=25)
    ax4.set_ylim(0.50, diameters.diam_mean.max())
    #ax4.tick_params(axis='both', length=8, labelsize=22)
    #ax4.tick_params(axis='both', which='minor', length=5, labelsize=22)
    leg1 = ax3.legend(frameon=False, fontsize=24, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax3.set_zorder(ax4.get_zorder() + 1)
    ax3.patch.set_visible(False)
    ax3.set_xlim(dataframe_15min_mass.index[0], dataframe_15min_mass.index[len(dataframe_15min_mass.index) - 1])
    ax3.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    for index, label in enumerate(ax3.xaxis.get_ticklabels()):
        if index % 2 != 0:
            label.set_visible(False)
    fig.text(0.07, 0.74, 'Temperature (°C)', fontsize=24, rotation=90)
    fig.text(0.07, 0.88, '(a)', fontsize=24)
    fig.text(0.07, 0.55, 'Wind (ms⁻¹)', fontsize=24, rotation=90)
    fig.text(0.07, 0.69, '(b)', fontsize=24)
    fig.text(0.07, 0.365, 'VWC (%)', fontsize=24, rotation=90)
    fig.text(0.07, 0.49, '(c)', fontsize=24)
    fig.text(0.07, 0.29, '(d)', fontsize=24)
    fig.text(0.07, 0.16, 'C$_{l}^m$ (μgm⁻³)', fontsize=24, rotation=90)
    fig.tight_layout()
    fig.set_size_inches(21, 23)
    name = '/fig_paper_Adolfo_final_final.png'
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=150)

if figplot_fig_atmospheric_conditions==True:
    plot_fig_atmospheric_conditions_final(cam_data,Td,t005_avg15min, rh005_avg15min, smch1_avg15min, smch2_avg15min, smcv_avg15min,wspd_avg15min, psd_dataframe_lower_15avg_iceland_mass,
               diameters_fidas_iceland, '15min_avg', 2, True, False, path_folder)


def nb_weighted_diam_dust_events_iceland(F_diffusive_n, F_diffusive_mas,psd_dataframe_upper,psd_dataframe_lower, diameters
                   ):

    F_diffusive_nb = copy.deepcopy(F_diffusive_nb_aggregate_iceland)
    F_diffusive_mass = copy.deepcopy(F_diffusive_mass_aggregate_iceland)

    # Diffusive flux per wind direction
    # We want to keep only the PSD which contains positive values in the whole PSD starting from
    # from bin 1: 0.65-0.87
    # from bin 2: 0.86-1.15 until bin 13: 20.53-27.38
    F_diffusive_nb.loc[
        F_diffusive_mass[(F_diffusive_mass.iloc[:, 1:14] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass.loc[
        F_diffusive_nb[(F_diffusive_nb.iloc[:, 1:14] <= 0).any(axis=1)].index] = np.nan
    # we filter the rest of the negative values
    F_diffusive_nb.loc[
        F_diffusive_nb[(F_diffusive_nb.iloc[:, 1:14] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass.loc[
        F_diffusive_mass[(F_diffusive_mass.iloc[:, 1:14] <= 0).any(axis=1)].index] = np.nan

    nb_weighted_diameter_upper = nb_weighted_diameter(psd_dataframe_upper_15avg_iceland / pow(10, 6),
                                                      diameters_fidas_iceland, type_mean_diam='log_mean')
    nb_weighted_diameter_lower = nb_weighted_diameter(psd_dataframe_lower_15avg_iceland / pow(10, 6),
                                                      diameters_fidas_iceland, type_mean_diam='log_mean')

    #We only select the periods where there was significant dust emission
    nb_weighted_diameter_upper.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0]] = np.nan
    nb_weighted_diameter_lower.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0]] = np.nan

    return nb_weighted_diameter_upper,nb_weighted_diameter_lower

nb_weighted_diameter_upper,nb_weighted_diameter_lower=nb_weighted_diam_dust_events_iceland(F_diffusive_nb_aggregate_iceland, F_diffusive_mass_aggregate_iceland,psd_dataframe_upper_15avg_iceland,psd_dataframe_lower_15avg_iceland, diameters_fidas_iceland)

#plot_twovariables_series(nb_weighted_diameter_upper,nb_weighted_diameter_lower,'Fidas_upper','Fidas_lower','Nb weighted diam. (m)',2,path_folder,'nb_weight_diam_fidas')
#We calculate the mean and the median
nb_weighted_diameter_upper.mean()
nb_weighted_diameter_upper.median()

#We create a dataframe with the data of the fidas only for dusty conditions
psd_dataframe_lower_dust_events=copy.deepcopy(psd_dataframe_lower_15avg_iceland_mass)
psd_dataframe_lower_dust_events.iloc[nb_weighted_diameter_upper.isna().to_numpy().nonzero()]=np.nan
#We do the mean of all the samples with dusty conditions
mean_mass_PSD=psd_dataframe_lower_dust_events.mean().iloc[:-1]
#In order to compare with the soil we select common bins:
#0 means we start (0.487-0.523)microns
#1 means we start (0.523-0.562)microns
#-1 we end (36.52-39.24)microns
bin_min=1
total_mass=mean_mass_PSD.iloc[bin_min:-1].sum()
accumulated_mass = [sum(mean_mass_PSD.iloc[bin_min:-1][:i+1]) for i in range(len(mean_mass_PSD.iloc[bin_min:-1]))]

# Paso 3: Encontrar el bin que divide el 50% de la masa acumulada
indice_bin_50_porcentaje = next(i for i, acumulada in enumerate(accumulated_mass) if acumulada >= total_mass/2)
print('The mean mass diameter is ' +str((diameters_fidas_iceland.iloc[bin_min:-1]).iloc[indice_bin_50_porcentaje]))

plt.figure()
plt.plot(diameters_fidas_iceland.diam_mean.iloc[bin_min:-1],mean_mass_PSD.iloc[bin_min:-1])
plt.xscale('log')
plt.yscale('log')
plt.grid()
plt.xlabel('Mean diameter')
plt.ylabel('Mean PSD random samples')

plt.figure()
plt.plot(diameters_fidas_iceland.diam_mean.iloc[bin_min:-1],accumulated_mass)
plt.xscale('log')
plt.grid()
plt.xlabel('Mean diameter')
plt.ylabel('Accumulated volume')


#We load the PSDs from the soil
path = '/home/Earth/cgonzal6/Documents/Cristina/iceland/data_soil_PSD_Adolfo/PSD_dry_iceland.xlsx'
data_soil_PSD_dry_dlogd_i=pd.read_excel(path)
diams=list(data_soil_PSD_dry_dlogd_i.columns[5:])
diams_min=diams

diams=list(data_soil_PSD_dry_dlogd_i.columns[5:])
diams_max=diams[1:]
diams_max.insert(len(diams_max),2000)

diameterss=pd.DataFrame({'diam_min':diams_min,'diam_max':diams_max})
diameterss['diam_mean']=np.sqrt(diameterss.diam_min*diameterss.diam_max)

dlogd = [(math.log10(diameterss.diam_max.iloc[idx] * pow(10, -6)) - math.log10(diameterss.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameterss))]

labels_cols = ['Bin'+str(x) for x in range(len(diameterss))]
data_soil_PSD_dry_dlogd_i.rename(columns=dict(zip(data_soil_PSD_dry_dlogd_i.columns[5:], labels_cols)), inplace=True)

surf_dry_dlogd=(data_soil_PSD_dry_dlogd_i[(data_soil_PSD_dry_dlogd_i.location=='Random Samp.') & (data_soil_PSD_dry_dlogd_i.type=='Surface') ])
surf_dry=surf_dry_dlogd.iloc[:,5:]*dlogd

#We calculate the mean PSD of all the samples
mean_surf_dry_PSD=surf_dry.mean()
#We plot it
plt.figure()
plt.plot(diameterss.diam_mean,mean_surf_dry_PSD)
plt.xscale('log')
plt.yscale('log')
plt.grid()
plt.xlabel('Mean diameter')
plt.ylabel('Mean PSD random samples')
#We calculate the total mass taking into account the whole size range
total_mass_surf_dry=mean_surf_dry_PSD.sum()
accumulated_mass_dry = [sum(mean_surf_dry_PSD[:i+1]) for i in range(len(mean_surf_dry_PSD))]
plt.figure()
plt.plot(diameterss.diam_mean,accumulated_mass_dry)
plt.xscale('log')
plt.grid()
plt.xlabel('Mean diameter')
plt.ylabel('Accumulated volume')

# We look for the bin that exceeds the half ot the total mass/volume
indice_bin_50_porcentaje = next(i for i, acumulada in enumerate(accumulated_mass_dry) if acumulada >= total_mass_surf_dry/2)

#We look for the bin diameter that exceeds the half ot the total mass/volume
print(diameterss.iloc[indice_bin_50_porcentaje])

#Now we want to limit to the same bins as the fidas
#I only select the same bins than the fidas
# 28 means (0.50-0.56 microns)
# 66 means (35.57-39.91 microns)
mean_surf_dry_PSD_lim=mean_surf_dry_PSD.iloc[28:66]
total_mass_surf_dry_lim=mean_surf_dry_PSD_lim.sum()
accumulated_mass_lim = [sum(mean_surf_dry_PSD_lim[:i+1]) for i in range(len(mean_surf_dry_PSD_lim))]
plt.figure()
plt.plot(diameterss.diam_mean.iloc[28:66],mean_surf_dry_PSD_lim)
plt.xscale('log')
plt.yscale('log')
plt.grid()
plt.xlabel('Mean diameter')
plt.ylabel('Mean PSD random samples')
plt.figure()
plt.plot(diameterss.diam_mean.iloc[28:66],accumulated_mass_lim)
plt.xscale('log')
plt.grid()
plt.xlabel('Mean diameter')
plt.ylabel('Accumulated volume')

#We look for the bin diameter that exceeds the half ot the total mass/volume
indice_bin_50_lim = next(i for i, acumulada in enumerate(accumulated_mass_lim) if acumulada >= total_mass_surf_dry_lim/2)
print('The mean mass diameter is ' +str((diameterss.iloc[28:66]).iloc[indice_bin_50_lim]))


path = '/home/Earth/cgonzal6/Documents/Cristina/iceland/data_soil_PSD_Adolfo/PSD_wet_iceland.xlsx'
data_soil_PSD_wet_dlogd_i=pd.read_excel(path)
diams=list(data_soil_PSD_wet_dlogd_i.columns[5:])
diams_min=diams

diams=list(data_soil_PSD_wet_dlogd_i.columns[5:])
diams_max=diams[1:]
diams_max.insert(len(diams_max),2000)

diameterss=pd.DataFrame({'diam_min':diams_min,'diam_max':diams_max})
diameterss['diam_mean']=np.sqrt(diameterss.diam_min*diameterss.diam_max)

dlogd = [(math.log10(diameterss.diam_max.iloc[idx] * pow(10, -6)) - math.log10(diameterss.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameterss))]

labels_cols = ['Bin'+str(x) for x in range(len(diameterss))]
data_soil_PSD_wet_dlogd_i.rename(columns=dict(zip(data_soil_PSD_wet_dlogd_i.columns[5:], labels_cols)), inplace=True)

surf_wet_dlogd=(data_soil_PSD_wet_dlogd_i[(data_soil_PSD_wet_dlogd_i.location=='Random Samp.') & (data_soil_PSD_wet_dlogd_i.type=='Surface') ])
surf_wet=surf_wet_dlogd.iloc[:,5:]*dlogd

#In this case we calculate directly the value of the mean mass diameter in the bins we are interested
#We calculate the mean PSD of all the samples
mean_surf_wet_PSD=surf_wet.mean()
#I only select the same bins than the fidas
# 28 means (0.50-0.56 microns)
# 66 means (35.57-39.91 microns)
mean_surf_wet_PSD_lim=mean_surf_wet_PSD.iloc[28:66]
total_mass_surf_wet_lim=mean_surf_wet_PSD_lim.sum()
accumulated_mass_wet_lim = [sum(mean_surf_wet_PSD_lim[:i+1]) for i in range(len(mean_surf_wet_PSD_lim))]
#We plot these results
plt.figure()
plt.plot(diameterss.diam_mean.iloc[28:66],mean_surf_wet_PSD_lim)
plt.xscale('log')
plt.yscale('log')
plt.grid()
plt.xlabel('Mean diameter')
plt.ylabel('Mean PSD random samples')
plt.figure()
plt.plot(diameterss.diam_mean.iloc[28:66],accumulated_mass_lim)
plt.xscale('log')
plt.grid()
plt.xlabel('Mean diameter')
plt.ylabel('Accumulated volume')

# Paso 3: Encontrar el bin que divide el 50% de la masa acumulada
indice_bin_50_lim_wet = next(i for i, acumulada in enumerate(accumulated_mass_wet_lim) if acumulada >= total_mass_surf_wet_lim/2)
print('The mean mass diameter is ' +str((diameterss.iloc[28:66]).iloc[indice_bin_50_lim_wet]))





def plot_fig_atmospheric_conditions(cam_dat,Td,t005_avg15min, rh005_avg15min, smch1_avg15min, smch2_avg15min, smcv_avg15min,wspd_avg15min, dataframe_15min_mass,
               diameters, lab_15min, x, yaxis_log, rel_conc, path_folder):
    # dataframe_15min, dataframe_1h and dataframe_2h must contain a column called "Cn" which is the total amount of particles (cm⁻3) in the whole range
    # dataframe_15min_mass, dataframe_1h_mass and dataframe_2h_mass must contain a column called "Cn_mass" which is the total amount of mass (microgr/m3) in the whole range
    # lab_15min, lab_1h, lab_2h : labels of the lines plotted in the figures
    # Title of the whole plot: example -> Fidas1 or Fidas2
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    # diameters is a dataframe containing 3 columns called "diam_min", "diam_mean" and "diam_max"
    # type_mean_diam=='mean' or type_mean_diam=='log_mean'
    # If we choose mean this means we use the intermediate value between the two ends of each size interval
    # if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    # yaxis_log == True or ==False
    # rel_conc == True or ==False
    # type_mean_diam=='mean' or type_mean_diam=='log_mean'
    # daily plot x==1; monthly plot x==2; hourly plot x==3

    cam_data=copy.deepcopy(cam_dat)
    hours, dateFmt, xlocator = type_plot(x)
    plt.rc('ytick', labelsize=24)
    plt.rc('xtick', labelsize=24)
    # yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
    # rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes

    last_col = dataframe_15min_mass.shape[1] - 1

    gs_top = plt.GridSpec(5, 1, hspace=0.07)
    gs_base = plt.GridSpec(5, 1, hspace=0.24)
    fig = plt.figure()
    ax_top = fig.add_subplot(gs_top[0, :])  # Need to create the first one to share...
    other_axes_top = [fig.add_subplot(gs_top[i, :], sharex=ax_top) for i in range(1, 4)]
    top_axes = [ax_top] + other_axes_top

    bottom_axes = fig.add_subplot(gs_base[4, :])  # Need to create the first one to share...

    # Hide shared x-tick labels
    for ax in top_axes:
        plt.setp(ax.get_xticklabels(), visible=False)

    ax8 = top_axes[0]
    # Subplot temp and relative humidity at 0.5m
    ax9 = ax8.twinx()
    ax9.set_ylabel('RH (%)', fontsize=24)
    ax9.set_yticks(np.linspace(30, 100, 8))
    ax9.set_ylim(30, 100)
    ax9.yaxis.set_minor_locator(AutoMinorLocator(2))
    #ax9.tick_params(axis='both', which='minor', length=5, labelsize=22)
    #ax8.tick_params(axis='both', which='minor', length=5, labelsize=22)
    lns2 = ax9.plot(rh005_avg15min.index, rh005_avg15min['rh005'], label='RH 0.5m', color='#008B00')
    lns1 = ax8.plot(t005_avg15min.index, t005_avg15min['t005'], label='Temp. 0.5m', color='#8B0000')
    lns3 = ax8.plot(Td.index, Td, label='Dew point temp.', color='#63B8FF')
    lns = lns1 + lns2+lns3
    labs = [l.get_label() for l in lns]
    leg = ax8.legend(lns, labs, loc='lower left', borderpad=0.07, fontsize=24, markerscale=10, ncol=3)  # Legend
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    # ax8.set_ylabel('Temperature (º)',fontsize=14)
    ax8.grid(b=True, which='major', color='k', linestyle='-')
    ax8.grid(b=True, which='minor', color='grey', linestyle='--')
    ax8.set_yticks(np.linspace(-5, 30, 8))
    ax8.set_ylim(-5, 30)
    ax8.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax8.set_xlim(rh005_avg15min.index[0], rh005_avg15min.index[len(rh005_avg15min.index) - 1])
    ax8.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax8.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax8.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    ax5=top_axes[1]
    #Subplot wind speed
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd004'], label='0.4m', color='#8B0000')
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd008'], label='0.8m', color='#EE6A50')
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd02'], label='2m', color='#EEC900')
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd05'], label='5m', color='#63B8FF')
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd10'], label='9.9m', color='#00008B')
    # colors: (252 / 255, 209 / 255, 197 / 255), (112 / 255, 160 / 255, 205 / 255), (178 / 255, 178 / 255, 178 / 255), (128 / 255, 205 / 255, 193 / 255),(153 / 255, 0 / 255, 2 / 255)
    #colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']
    #ax5.tick_params(axis='both', which='minor', length=5, labelsize=30)
    #ax5.set_ylabel('Wind (m/s)', fontsize=18)
    ax5.set_ylim(bottom=0, top = 25)
    #ax2.margins(0)
    leg = ax5.legend(framealpha=0.5, frameon=True,borderpad=0.07, fontsize=24, markerscale=10, loc='best', ncol=5)
    leg_lines = leg.get_lines()
    ax5.set_yticks(np.linspace(0,25,6))
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    ax5.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax5.grid(b=True, which='major', color='k', linestyle='-')
    ax5.grid(b=True, which='minor', color='grey', linestyle='--')
    ax5.set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index)-1])
    ax5.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax5.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax5.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

    # Subplot soil humidity sensors
    ax1 = top_axes[2]
    ax1.plot(smch1_avg15min.loc[:'2021-08-28 00:00:00'].index, smch1_avg15min['smch1'].loc[:'2021-08-28 00:00:00'], label='VWC1', color='#8B0000',linewidth=2)
    ax1.plot(smch1_avg15min.loc['2021-08-28 00:00:00':].index, smch1_avg15min['smch1'].loc['2021-08-28 00:00:00':], color='#8B0000', linestyle='dotted',linewidth=2)
    ax1.plot(smch2_avg15min.loc[:'2021-08-28 00:00:00'].index, smch2_avg15min['smch2'].loc[:'2021-08-28 00:00:00'], label='VWC2', color='#EE6A50',linewidth=2)
    ax1.plot(smch2_avg15min.loc['2021-08-28 00:00:00':].index, smch2_avg15min['smch2'].loc['2021-08-28 00:00:00':],
             color='#EE6A50', linestyle='dotted',linewidth=2)
    ax1.plot(smcv_avg15min.loc[:'2021-08-28 00:00:00'].index, smcv_avg15min['smcv'].loc[:'2021-08-28 00:00:00'], label='VWC3', color='#EEC900',linewidth=2)
    ax1.plot(smcv_avg15min.loc['2021-08-28 00:00:00':].index, smcv_avg15min['smcv'].loc['2021-08-28 00:00:00':], color='#EEC900', linestyle='dotted',linewidth=2)
    # ax4.set_ylim(bottom=0, top=0.27)
    # ax2.margins(0)
    leg = ax1.legend(framealpha=0.5, frameon=True,borderpad=0.07, fontsize=24, markerscale=10, loc='best', ncol=3)
    leg_lines = leg.get_lines()
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    #ax1.tick_params(axis='both', which='minor', length=5, labelsize=22)
    ax1.set_xlim(smch1_avg15min.index[0], smch1_avg15min.index[len(smch1_avg15min.index) - 1])
    ax1.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    ax6 = top_axes[3]
    # Initialize counters for y-values of each category
    y_values = {'Camera': 0, 'Dust': 1, 'Water': 2, 'Rain': 3}
    # Replace 0 with NaN in Dust, Water, and Rain columns
    cam_data['Dust'] = cam_data['Dust'].replace(0, np.nan)
    cam_data['Water'] = cam_data['Water'].replace(0, np.nan)
    cam_data['Rain'] = cam_data['Rain'].replace(0, np.nan)
    # Define marker colors based on values
    marker_colors = {
        'Camera': {0: 'lime', 1: 'peru', 2: 'gold', 3: 'red'},
        'Dust': {1: 'orange', 2: 'brown'},
        'Water': {1: 'cyan', 2: 'blue'},
        'Rain': {1: 'cyan', 2: 'blue'}
    }

    # Define markers for each series
    markers = {'Camera': 's', 'Dust': '*', 'Water': '*', 'Rain': '*'}

    # Plot each series
    for key in marker_colors.keys():
        dates = cam_data.index
        results = cam_data[key]
        filtered_data = [(date, result) for date, result in zip(dates, results) if not np.isnan(result)]
        dates, results = zip(*filtered_data)
        colors = [marker_colors[key].get(result, 'black') for result in results]
        ax6.scatter(dates, [y_values[key]] * len(dates), s=15, marker=markers[key], color=colors, label=key)
        # Increment y-value counter for the next category
        y_values[key] += 1

    # Subplot mass concent 15min
    ax3 = bottom_axes
    ax3.plot(dataframe_15min_mass.index,
             dataframe_15min_mass['Cn_mass'], label=lab_15min, color='black')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax3.set_ylabel(' Mass conc.(μgm⁻³)', fontsize=18)
    ax3.set_yscale('log')
    # ax1.set_ylim(bottom=0, top = 1200)
    #ax3.tick_params(axis='both', labelsize=22)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    # ax1.yaxis.set_minor_locator(AutoMinorLocator())

    # 8B7500
    colors_new_cmap = ['#00008B', '#104E8B', '#436EEE', '#63B8FF', '#76EEC6', '#EEC900', '#CD8162', '#8B7500',
                       '#8B5A00', '#8B2323']
    b = []
    for i in colors_new_cmap:
        b.append(mpl.colors.to_hex(i))

    cmap2 = mpl.colors.LinearSegmentedColormap.from_list(
        'Custom cmap', b, 9)
    ax4 = ax3.twinx()
    CS = ax4.contourf(dataframe_15min_mass.index, diameters.diam_mean,
                      np.transpose(dataframe_15min_mass.iloc[:, 0:last_col]),
                      locator=ticker.LogLocator(), cmap=cmap2, alpha=0.5)
    if yaxis_log == True:
        ax4.set_yscale('log')
    p2 = ax4.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.24, p2[2] - p2[0], 0.011])
    cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out', length=3, pad=-0.02, labelsize=20)
    cbar.solids.set(alpha=0.8)
    if rel_conc == True:
        cbar.set_label('% Mass concent. per bin between 0.49-42.17µm (%)', fontsize=22, labelpad=-18, y=0.8)
    else:
        cbar.set_label('Mass concent. per bin between 0.49-42.17µm (μgm⁻³)', fontsize=22, labelpad=-18, y=0.8)
    ax4.set_ylabel('$\mathregular{D_i}$ (μm)', fontsize=25)
    ax4.set_ylim(0.50, diameters.diam_mean.max())
    #ax4.tick_params(axis='both', length=8, labelsize=22)
    #ax4.tick_params(axis='both', which='minor', length=5, labelsize=22)
    leg1 = ax3.legend(frameon=False, fontsize=24, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax3.set_zorder(ax4.get_zorder() + 1)
    ax3.patch.set_visible(False)
    ax3.set_xlim(dataframe_15min_mass.index[0], dataframe_15min_mass.index[len(dataframe_15min_mass.index) - 1])
    ax3.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    for index, label in enumerate(ax3.xaxis.get_ticklabels()):
        if index % 2 != 0:
            label.set_visible(False)
    fig.text(0.07, 0.75, 'Temperature (°C)', fontsize=24, rotation=90)
    fig.text(0.07, 0.88, '(a)', fontsize=24)
    fig.text(0.07, 0.61, 'Wind (ms⁻¹)', fontsize=24, rotation=90)
    fig.text(0.07, 0.72, '(b)', fontsize=24)
    fig.text(0.07, 0.46, 'VWC (%)', fontsize=24, rotation=90)
    fig.text(0.07, 0.57, '(c)', fontsize=24)
    fig.text(0.07, 0.4, '(d)', fontsize=24)
    fig.text(0.07, 0.24, '(e)', fontsize=24)
    fig.text(0.07, 0.14, 'C$_{l}^m$ (μgm⁻³)', fontsize=24, rotation=90)
    fig.tight_layout()
    fig.set_size_inches(21, 23)
    name = '/fig_paper_Adolfo_new.png'
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=150)

if figplot_fig_atmospheric_conditions==True:
    plot_fig_atmospheric_conditions(cam_data,Td,t005_avg15min, rh005_avg15min, smch1_avg15min, smch2_avg15min, smcv_avg15min,wspd_avg15min, psd_dataframe_lower_15avg_iceland_mass,
               diameters_fidas_iceland, '15min_avg', 2, True, False, path_folder)


def plot_fig_atmospheric_conditions_4panels(cam_data,Td,t005_avg15min, rh005_avg15min, smch1_avg15min, smch2_avg15min, smcv_avg15min,wspd_avg15min, dataframe_15min_mass,
               diameters, lab_15min, x, yaxis_log, rel_conc, path_folder):
    # dataframe_15min, dataframe_1h and dataframe_2h must contain a column called "Cn" which is the total amount of particles (cm⁻3) in the whole range
    # dataframe_15min_mass, dataframe_1h_mass and dataframe_2h_mass must contain a column called "Cn_mass" which is the total amount of mass (microgr/m3) in the whole range
    # lab_15min, lab_1h, lab_2h : labels of the lines plotted in the figures
    # Title of the whole plot: example -> Fidas1 or Fidas2
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    # diameters is a dataframe containing 3 columns called "diam_min", "diam_mean" and "diam_max"
    # type_mean_diam=='mean' or type_mean_diam=='log_mean'
    # If we choose mean this means we use the intermediate value between the two ends of each size interval
    # if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    # yaxis_log == True or ==False
    # rel_conc == True or ==False
    # type_mean_diam=='mean' or type_mean_diam=='log_mean'
    # daily plot x==1; monthly plot x==2; hourly plot x==3


    hours, dateFmt, xlocator = type_plot(x)
    plt.rc('ytick', labelsize=24)
    plt.rc('xtick', labelsize=24)
    # yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
    # rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes

    last_col = dataframe_15min_mass.shape[1] - 1

    gs_top = plt.GridSpec(4, 1, hspace=0.07)
    gs_base = plt.GridSpec(4, 1, hspace=0.26)
    fig = plt.figure()
    ax_top = fig.add_subplot(gs_top[0, :])  # Need to create the first one to share...
    other_axes_top = [fig.add_subplot(gs_top[i, :], sharex=ax_top) for i in range(1, 3)]
    top_axes = [ax_top] + other_axes_top

    bottom_axes = fig.add_subplot(gs_base[3, :])  # Need to create the first one to share...

    # Hide shared x-tick labels
    for ax in top_axes:
        plt.setp(ax.get_xticklabels(), visible=False)

    ax8 = top_axes[0]
    # Subplot temp and relative humidity at 0.5m
    ax9 = ax8.twinx()
    ax9.set_ylabel('RH (%)', fontsize=24)
    ax9.set_yticks(np.linspace(30, 100, 8))
    ax9.set_ylim(30, 100)
    ax9.yaxis.set_minor_locator(AutoMinorLocator(2))
    #ax9.tick_params(axis='both', which='minor', length=5, labelsize=22)
    #ax8.tick_params(axis='both', which='minor', length=5, labelsize=22)
    lns2 = ax9.plot(rh005_avg15min.index, rh005_avg15min['rh005'], label='RH 0.5m', color='#008B00')
    lns1 = ax8.plot(t005_avg15min.index, t005_avg15min['t005'], label='Temp. 0.5m', color='#8B0000')
    lns3 = ax8.plot(Td.index, Td, label='Dew point temp.', color='#63B8FF')
    lns = lns1 + lns2+lns3
    labs = [l.get_label() for l in lns]
    leg = ax8.legend(lns, labs,framealpha=1, frameon=True, loc='lower left',bbox_to_anchor=(0, -0.02), borderpad=0.2, fontsize=24, markerscale=10, ncol=3)  # Legend
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    # ax8.set_ylabel('Temperature (º)',fontsize=14)
    ax8.grid(b=True, which='major', color='k', linestyle='-')
    ax8.grid(b=True, which='minor', color='grey', linestyle='--')
    ax8.set_yticks(np.linspace(-5, 30, 8))
    ax8.set_ylim(-5, 30)
    ax8.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax8.set_xlim(rh005_avg15min.index[0], rh005_avg15min.index[len(rh005_avg15min.index) - 1])
    ax8.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax8.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax8.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    ax5=top_axes[1]
    #Subplot wind speed
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd004'], label='0.4m', color='#8B0000')
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd008'], label='0.8m', color='#EE6A50')
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd02'], label='2m', color='#EEC900')
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd05'], label='5m', color='#63B8FF')
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd10'], label='9.9m', color='#00008B')
    # colors: (252 / 255, 209 / 255, 197 / 255), (112 / 255, 160 / 255, 205 / 255), (178 / 255, 178 / 255, 178 / 255), (128 / 255, 205 / 255, 193 / 255),(153 / 255, 0 / 255, 2 / 255)
    #colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']
    #ax5.tick_params(axis='both', which='minor', length=5, labelsize=30)
    #ax5.set_ylabel('Wind (m/s)', fontsize=18)
    ax5.set_ylim(bottom=0, top = 25)
    #ax2.margins(0)
    leg = ax5.legend(framealpha=1, frameon=True,borderpad=0.2, fontsize=24, markerscale=10, loc='best', ncol=5)
    leg_lines = leg.get_lines()
    ax5.set_yticks(np.linspace(0,25,6))
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    ax5.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax5.grid(b=True, which='major', color='k', linestyle='-')
    ax5.grid(b=True, which='minor', color='grey', linestyle='--')
    ax5.set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index)-1])
    ax5.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax5.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax5.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

    # Subplot soil humidity sensors
    ax1 = top_axes[2]
    for index_lines in cam_data[cam_data.Water==2].index:
        ax1.axvline(x=index_lines, color='dodgerblue', alpha=0.1,linewidth=2)
    for index_lines in cam_data[cam_data.Water==1].index:
        ax1.axvline(x=index_lines, color='aquamarine', alpha=0.1,linewidth=2)
    for index_lines in cam_data[cam_data.Rain==2].index:
        ax1.axvline(x=index_lines, color='forestgreen', alpha=0.1,linewidth=2)
    ax1.plot(smch1_avg15min.loc[:'2021-08-28 00:00:00'].index, smch1_avg15min['smch1'].loc[:'2021-08-28 00:00:00'], label='VWC1', color='#8B0000',linewidth=3)
    ax1.plot(smch1_avg15min.loc['2021-08-28 00:00:00':].index, smch1_avg15min['smch1'].loc['2021-08-28 00:00:00':], color='#8B0000', linestyle='dotted',linewidth=3)
    ax1.plot(smch2_avg15min.loc[:'2021-08-28 00:00:00'].index, smch2_avg15min['smch2'].loc[:'2021-08-28 00:00:00'], label='VWC2', color='#EE6A50',linewidth=3)
    ax1.plot(smch2_avg15min.loc['2021-08-28 00:00:00':].index, smch2_avg15min['smch2'].loc['2021-08-28 00:00:00':],
             color='#EE6A50', linestyle='dotted',linewidth=3)
    ax1.plot(smcv_avg15min.loc[:'2021-08-28 00:00:00'].index, smcv_avg15min['smcv'].loc[:'2021-08-28 00:00:00'], label='VWC3', color='#EEC900',linewidth=3)
    ax1.plot(smcv_avg15min.loc['2021-08-28 00:00:00':].index, smcv_avg15min['smcv'].loc['2021-08-28 00:00:00':], color='#EEC900', linestyle='dotted',linewidth=3)
    # ax4.set_ylim(bottom=0, top=0.27)
    # ax2.margins(0)
    leg = ax1.legend(framealpha=1, frameon=True,borderpad=0.2, fontsize=24, markerscale=10, loc='upper left', ncol=3)
    leg_lines = leg.get_lines()
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    # Create custom legend handles for vertical lines
    legend_elements = [Line2D([0.5, 0.5], [0, 0.5], color='dodgerblue', linewidth=2, label='Flood on site'),
                       Line2D([0.5, 0.5], [0, 0.5], color='aquamarine', linewidth=2, label='Flood in distance'),
                       Line2D([0.5, 0.5], [0, 0.5], color='forestgreen', linewidth=2, label='Rain on site')]
    leg2=ax1.legend(handles=legend_elements,framealpha=1, frameon=True,borderpad=0.2, fontsize=24, loc='upper right')
    for line in leg2.get_lines():
        line.set_linewidth(4.0)
    # Restore the first legend
    ax1.add_artist(leg)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    #ax1.tick_params(axis='both', which='minor', length=5, labelsize=22)
    ax1.set_xlim(smch1_avg15min.index[0], smch1_avg15min.index[len(smch1_avg15min.index) - 1])
    ax1.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    # Subplot mass concent 15min
    ax3 = bottom_axes
    ax3.plot(dataframe_15min_mass.index,
             dataframe_15min_mass['Cn_mass'], label=lab_15min, color='black')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax3.set_ylabel(' Mass conc.(μgm⁻³)', fontsize=18)
    ax3.set_yscale('log')
    # ax1.set_ylim(bottom=0, top = 1200)
    #ax3.tick_params(axis='both', labelsize=22)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    # ax1.yaxis.set_minor_locator(AutoMinorLocator())

    # 8B7500
    colors_new_cmap = ['#00008B', '#104E8B', '#436EEE', '#63B8FF', '#76EEC6', '#EEC900', '#CD8162', '#8B7500',
                       '#8B5A00', '#8B2323']
    b = []
    for i in colors_new_cmap:
        b.append(mpl.colors.to_hex(i))

    cmap2 = mpl.colors.LinearSegmentedColormap.from_list(
        'Custom cmap', b, 9)
    ax4 = ax3.twinx()
    CS = ax4.contourf(dataframe_15min_mass.index, diameters.diam_mean,
                      np.transpose(dataframe_15min_mass.iloc[:, 0:last_col]),
                      locator=ticker.LogLocator(), cmap=cmap2, alpha=0.5)
    if yaxis_log == True:
        ax4.set_yscale('log')
    p2 = ax4.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.273, p2[2] - p2[0], 0.014])
    cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out', length=3, pad=-0.02, labelsize=20)
    cbar.solids.set(alpha=0.8)
    if rel_conc == True:
        cbar.set_label('% Mass concent. per bin between 0.49-42.17µm (%)', fontsize=22, labelpad=-18, y=0.8)
    else:
        cbar.set_label('Mass concent. per bin between 0.49-42.17µm (μgm⁻³)', fontsize=22, labelpad=-18, y=0.8)
    ax4.set_ylabel('$\mathregular{D_i}$ (μm)', fontsize=25)
    ax4.set_ylim(0.50, diameters.diam_mean.max())
    #ax4.tick_params(axis='both', length=8, labelsize=22)
    #ax4.tick_params(axis='both', which='minor', length=5, labelsize=22)
    leg1 = ax3.legend(frameon=False, fontsize=24, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax3.set_zorder(ax4.get_zorder() + 1)
    ax3.patch.set_visible(False)
    ax3.set_xlim(dataframe_15min_mass.index[0], dataframe_15min_mass.index[len(dataframe_15min_mass.index) - 1])
    ax3.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    for index, label in enumerate(ax3.xaxis.get_ticklabels()):
        if index % 2 != 0:
            label.set_visible(False)
    fig.text(0.07, 0.74, 'Temperature (°C)', fontsize=24, rotation=90)
    fig.text(0.07, 0.88, '(a)', fontsize=24)
    fig.text(0.07, 0.55, 'Wind (ms⁻¹)', fontsize=24, rotation=90)
    fig.text(0.07, 0.69, '(b)', fontsize=24)
    fig.text(0.07, 0.365, 'VWC (%)', fontsize=24, rotation=90)
    fig.text(0.07, 0.49, '(c)', fontsize=24)
    fig.text(0.07, 0.29, '(d)', fontsize=24)
    fig.text(0.07, 0.16, 'C$_{l}^m$ (μgm⁻³)', fontsize=24, rotation=90)
    fig.tight_layout()
    fig.set_size_inches(21, 23)
    name = '/fig_paper_Adolfo_4panels.png'
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=150)

if figplot_fig_atmospheric_conditions==True:
    plot_fig_atmospheric_conditions_4panels(cam_data,Td,t005_avg15min, rh005_avg15min, smch1_avg15min, smch2_avg15min, smcv_avg15min,wspd_avg15min, psd_dataframe_lower_15avg_iceland_mass,
               diameters_fidas_iceland, '15min_avg', 2, True, False, path_folder)



#test

######## TEMPERATURE 0.5m ##########
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/temp_rh/t005.nc'  # Path where it is the temperature at 0,5m file
path = common_path + '/FRAGMENT_MOROCCO/data_organized/lev1b/temp_rh/t005.nc'  # Path where it is the temperature at 0,5m file
t005 = open_datalogger_netcdf(path, Freq, dat_nb)
t005 = t005.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

######## RELATIVE HUMIDITY 0.5m ##########
path = common_path + '/FRAGMENT_MOROCCO/data_organized/lev1b/temp_rh/rh005.nc'  # Path where it is the relative humidity at 0.5m file
rh005 = open_datalogger_netcdf(path, Freq, dat_nb)
rh005 = rh005.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

interval_of_study_start = '2019-09-04 00:00:00'
# interval_of_study_end = '2019-09-29 23:45:00'
interval_of_study_end = '2019-10-01 08:00:00'
t005_avg15min = t005.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
rh005_avg15min = rh005.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00

hours, dateFmt, xlocator = type_plot(2)
fig, ax = plt.subplots()
ax9 = ax.twinx()
ax.set_ylabel('Temperature (°C)', fontsize=24)
ax9.set_ylabel('RH (%)', fontsize=24)
ax9.set_yticks(np.linspace(0, 100, 11))
ax9.set_ylim(0, 100)
ax9.yaxis.set_minor_locator(AutoMinorLocator(2))
# ax9.tick_params(axis='both', which='minor', length=5, labelsize=22)
# ax8.tick_params(axis='both', which='minor', length=5, labelsize=22)
lns2 = ax9.plot(rh005_avg15min.index, rh005_avg15min['rh005'], label='RH 0.5m', color='#008B00')
lns1 = ax.plot(t005_avg15min.index, t005_avg15min['t005'], label='Temp. 0.5m', color='#8B0000')
lns = lns1 + lns2
labs = [l.get_label() for l in lns]
leg = ax.legend(lns, labs, loc='lower right', borderpad=0.07, fontsize=24, markerscale=10, ncol=2,frameon=False)  # Legend
# change the line width for the legend
for line in leg.get_lines():
    line.set_linewidth(4.0)
# ax8.set_ylabel('Temperature (º)',fontsize=14)
ax.grid(b=True, which='major', color='k', linestyle='-')
ax.grid(b=True, which='minor', color='grey', linestyle='--')
ax.set_yticks(np.linspace(0, 50, 6))
ax.set_ylim(0, 50)

ax.grid(b=True, which='major', color='k', linestyle='-')
ax.grid(b=True, which='minor', color='grey', linestyle='--')
ax.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index) - 1])
ax.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
ax.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
ax.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

plt.rc('ytick', labelsize=18)
plt.rc('xtick', labelsize=18)
ax.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
ax.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
ax.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

for index, label in enumerate(ax.xaxis.get_ticklabels()):
    if index % 2 != 0:
        label.set_visible(False)

