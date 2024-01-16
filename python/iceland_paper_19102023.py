#!/usr/bin/env python
#program updated on 7th sept 2022
import pandas as pd
import numpy as np
import datetime
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
from calculations_PSD import flux_uncert_wd_u_star_avg_with_norm,flux_uncert_wd_u_star_avg_norm,flux_uncert_wd_u_star_avg2,flux_total_uncert_wd_u_star_avg,flux_uncert_syst_wd_u_star_avg,flux_uncert_wd_u_star_avg,variable_classified_per_interval_ustar,dM_dlogd_kok2011,dN_dlogd_kok2011,flux_u_star_or_zeta_avg,psd_classified_per_interval_ustar,psd_u_star_or_zeta_avg,variable_classified_per_wd_per_interval_ustar,flux_wd_u_star_or_zeta_avg,psd_per_wind_direction_per_u_star_or_zeta,psd_wd_u_star_or_zeta_avg,psd_classified_per_wd,PSD_in_mass, PSD_mean,PSD_median,PSD_P10,PSD_P90, PSD_in_volume,vol_weighted_diameter,nb_weighted_diameter,variable_classified_per_wd
from Open_netcdf_files import open_netcdf_sylv,open_saltation_netcdf,open_psd_netcdf,open_psd_level2_netcdf, open_friction_vel_netcdf, open_datalogger_netcdf, open_any_netcdf
from collections import OrderedDict
from plots_PSD import plot_PSD_together_upper_lower,plot_PSD_together_dust_fluxes,plot_total_dust_flux_nb_per_bin, plot_total_dust_flux_mass_per_bin, plot_total_dust_flux_nb, plot_total_dust_flux_mass, plot_comparison_total_dust_flux_nb
from matplotlib.pyplot import cm
import math
from plots_PSD import plot_mean_PSD_ustar_int,plot_total_nb_15min1h2h,plot_total_nb_15min
from matplotlib.ticker import AutoMinorLocator
from wind_direction_mean_functions import wind_components, wind_direction, mean_sdir
from plots_PSD import type_plot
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
from matplotlib.ticker import FormatStrFormatter
import matplotlib.ticker as mticker
#from Dust_flux_calculations_Iceland import calculations_dust_fluxes
from matplotlib import ticker, cm
from glob import glob
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr

path_folder = '/home/Earth/cgonzal6/Documents/Cristina/iceland/new_graphs/'
common_path = '/esarchive/scratch/cgonzal6'

#Open file of Sylvain
#File before the flooding
path = '/home/Earth/cgonzal6/Documents/Cristina/iceland/datos_sylvain_islandia/stage_2023/ICELAND_20210810-000000_20210824-233000_15min.nc'
data_sylv_bf = open_netcdf_sylv(path)
# Iterate through the dictionary and replace -9999 with np.nan in each DataFrame
for df_name, df in data_sylv_bf.items():
    data_sylv_bf[df_name] = df.replace(-999, np.nan)

#File after the flooding
path = '/home/Earth/cgonzal6/Documents/Cristina/iceland/datos_sylvain_islandia/stage_2023/ICELAND_20210825-000000_20210905-233000_15min.nc'
data_sylv_af = open_netcdf_sylv(path)
# Iterate through the dictionary and replace -9999 with np.nan in each DataFrame
for df_name, df in data_sylv_af.items():
    data_sylv_af[df_name] = df.replace(-999, np.nan)

#We want to compare the differences of concentration between the closest fidas and welas
data_sylv_af['dust_1_7m'][data_sylv_af['dust_1_7m'] < 0] = np.nan
welas1_7=data_sylv_af['dust_1_7m']
welas1_7['Cn'] = welas1_7.iloc[:, 0:(welas1_7.shape[1])].sum(axis=1,min_count=1)
#welas1_7 = welas1_7 / pow(10, 6)  # we transform Particles/m³ to Particles/cm³
#diameters_welas=pd.DataFrame({'diam_mean':data_sylv_af['diameter'][0]})
common_path = '/esarchive/scratch/cgonzal6'
path_upper = common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190903_111500.nc'
psd_dataframe_upper_aux, diameters_morocco = open_psd_level2_netcdf(path_upper)
del psd_dataframe_upper_aux
diameters_morocco['diam_mean']=np.sqrt(diameters_morocco.diam_min*diameters_morocco.diam_max)
diameters_welas=diameters_morocco.iloc[9:64,:]
diameters_welas=diameters_welas.reset_index(drop=True)

##### FRICTION VELOCITY using 3dsonics and law#######
path_u = common_path + '/FRAGMENT_ICELAND/data_organized/lev2/friction_vel/u_star_law_3dsonics.nc'
u_star_law3dsonic = open_friction_vel_netcdf(path_u)
u_star_law3dsonic = u_star_law3dsonic.replace(-9999, np.nan)


# We specify the frequency of the data (for instruments connected to datalogger 1 is always 1S) and the path where we have the netcdf files
Freq = '1S'
dat_nb = 1  # dat_nb=1 refers to datalogger1 and dat_nb=2 refers to datalogger2
###PRESSURE###
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/barometer/p015.nc'
p = open_datalogger_netcdf(path, Freq='1S', dat_nb=1)
p = p.replace(-9999, np.nan)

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

##### WIND SPEED ######
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/2dsonics/wspd.nc'  # Path where it is the wind speed file
wspd = open_datalogger_netcdf(path, Freq, dat_nb)
wspd = wspd.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
##### WIND DIRECTION ######
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/2dsonics/sdir.nc'  # Path where it is the wind direction file
sdir = open_datalogger_netcdf(path, Freq, dat_nb)
sdir = sdir.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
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

#### RADIOMETER ####
#Outgoing long wave radiation
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/radiometer/radout.nc'  # Path where it is the smcv file
radout = open_datalogger_netcdf(path, Freq, dat_nb)
radout = radout.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
#Incoming long wave radiation
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/radiometer/rlwin.nc'  # Path where it is the smcv file
rlwin = open_datalogger_netcdf(path, Freq, dat_nb)
rlwin = rlwin.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
#Outgoing short wave radiation
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/radiometer/rswout.nc'  # Path where it is the smcv file
rswout = open_datalogger_netcdf(path, Freq, dat_nb)
rswout = rswout.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
#Incoming short wave radiation
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/radiometer/rswin.nc'  # Path where it is the smcv file
rswin = open_datalogger_netcdf(path, Freq, dat_nb)
rswin  = rswin .replace(-9999, np.nan)  # This is to replace all the -9999 by nans

################ 15 MIN AVG FOR FILES FROM DATALOGGER 1 #########################
# We do a 15-min average for wind speed
wspd_avg15min = wspd.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
smch1_avg15min = smch1.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
smch2_avg15min = smch2.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
smcv_avg15min = smcv.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
# We calculate the wind components for each height at 1s resolution
wind_comp_004 = wind_components(wspd.wspd004, sdir.sdir004)
wind_comp_008 = wind_components(wspd.wspd008, sdir.sdir008)
wind_comp_02 = wind_components(wspd.wspd02, sdir.sdir02)
wind_comp_05 = wind_components(wspd.wspd05, sdir.sdir05)
wind_comp_10 = wind_components(wspd.wspd10, sdir.sdir10)
wind_comp = pd.concat([wind_comp_004, wind_comp_008, wind_comp_02, wind_comp_05, wind_comp_10], axis=1)
wind_comp.columns = ['U_004', 'V_004', 'U_008', 'V_008', 'U_02', 'V_02', 'U_05', 'V_05', 'U_10', 'V_10']
del wind_comp_02, wind_comp_008, wind_comp_004, wind_comp_10, wind_comp_05

# We do a 15-min average
t_avg15min = t.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
t005_avg15min = t005.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
p_avg15min = p.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
rh005_avg15min = rh005.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
sdir_avg15min = mean_sdir(wind_comp)  # We calculate 15min avg wind direction of 2 sonics
radout_avg15min =radout.resample('15min', label='right').mean()
rlwin_avg15min =rlwin.resample('15min', label='right').mean()
rswout_avg15min =rswout.resample('15min', label='right').mean()
rswin_avg15min =rswin.resample('15min', label='right').mean()

##### FRICTION VELOCITY #######
path_u = common_path + '/FRAGMENT_ICELAND/data_organized/lev2/friction_vel/u_star_law_3dsonics.nc'
u_star_law = open_friction_vel_netcdf(path_u)
u_star_law = u_star_law.replace(-9999, np.nan)
##### ROUGHNESS LENGTH #######
path_z0 = common_path + '/FRAGMENT_ICELAND/data_organized/lev2/friction_vel/z0_law_3dsonics.nc'
z0_law = open_friction_vel_netcdf(path_z0)
z0_law = z0_law.replace(-9999, np.nan)
##### HEAT FLUX #######
path_hfx = common_path + '/FRAGMENT_ICELAND/data_organized/lev2/friction_vel/hfx_law_3dsonics.nc'
hfx_law = open_friction_vel_netcdf(path_hfx)
hfx_law = hfx_law.replace(-9999, np.nan)
#### Z/l=ZETA ####
path_zeta_law = common_path + '/FRAGMENT_ICELAND/data_organized/lev2/friction_vel/zeta_law_3dsonics.nc'
zeta_law = open_friction_vel_netcdf(path_zeta_law)
zeta_law = zeta_law.replace(-9999, np.nan)
#### L ####
path_L_law = common_path + '/FRAGMENT_ICELAND/data_organized/lev2/friction_vel/L_law.nc'
L_law = open_friction_vel_netcdf(path_L_law)
L_law = L_law.replace(-9999, np.nan)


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

del Q_avg15min_daily
###Fidas 1_ upper level2 Iceland
path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev2/fidas1_upper/psd_upper_15avg_20210811_173000.nc'
psd_dataframe_upper_15avg_iceland, diameters_fidas_iceland=open_psd_netcdf(path)
psd_dataframe_upper_15avg_iceland= psd_dataframe_upper_15avg_iceland.replace(-9999, np.nan)
psd_dataframe_upper_15avg_iceland['Cn'] = psd_dataframe_upper_15avg_iceland.iloc[:, 0:(psd_dataframe_upper_15avg_iceland.shape[1])].sum(axis=1, min_count=1)

###Fidas 2_ lower level2 Iceland
path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev2/fidas2_lower/psd_lower_15avg_20210811_173000.nc'
psd_dataframe_lower_15avg_iceland, diameters_fidas_iceland=open_psd_netcdf(path)
psd_dataframe_lower_15avg_iceland= psd_dataframe_lower_15avg_iceland.replace(-9999, np.nan)
psd_dataframe_lower_15avg_iceland['Cn'] = psd_dataframe_lower_15avg_iceland.iloc[:, 0:(psd_dataframe_lower_15avg_iceland.shape[1])].sum(axis=1, min_count=1)

#I remove the periods where there are not valid data in one of both fidas
psd_dataframe_upper_15avg_iceland.iloc[psd_dataframe_lower_15avg_iceland.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
psd_dataframe_lower_15avg_iceland.iloc[psd_dataframe_upper_15avg_iceland.Cn.isna().to_numpy().nonzero()[0], :] = np.nan

#I select the period before or after the campaign
interval_of_study_start = '2021-08-25 00:15:00'
interval_of_study_end = '2021-09-04 11:00:00'
psd_dataframe_upper_15avg_iceland = psd_dataframe_upper_15avg_iceland.loc[interval_of_study_start:interval_of_study_end]
psd_dataframe_lower_15avg_iceland = psd_dataframe_lower_15avg_iceland.loc[interval_of_study_start:interval_of_study_end]
welas1_7=welas1_7.loc[interval_of_study_start:interval_of_study_end]
diameters_fidas_iceland['diam_mean']=np.sqrt(diameters_fidas_iceland.diam_min*diameters_fidas_iceland.diam_max)

#Original data in #/cm³. We transfor them to micrograms/m³
psd_dataframe_upper_15avg_iceland_mass = PSD_in_mass(psd_dataframe_upper_15avg_iceland, diameters_fidas_iceland,type_mean_diam='log_mean') #in microgramos/m³
psd_dataframe_upper_15avg_iceland = psd_dataframe_upper_15avg_iceland * pow(10, 6)  # we transform Particles/cm³ to Particles/m³
psd_dataframe_lower_15avg_iceland_mass = PSD_in_mass(psd_dataframe_lower_15avg_iceland, diameters_fidas_iceland,type_mean_diam='log_mean') #in microgramos/m³
psd_dataframe_lower_15avg_iceland = psd_dataframe_lower_15avg_iceland * pow(10, 6)  # we transform Particles/cm³ to Particles/m³



#Mean of the PSDs
dlogd = [(math.log(diameters_fidas_iceland.diam_max.iloc[idx] * pow(10, -6)) - math.log(diameters_fidas_iceland.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters_fidas_iceland))]

psd_dataframe_upper_avg_dlogd,psd_dataframe_upper_avg_dlogd_norm,se_psd_dataframe_upper_avg_dlogd,se_psd_dataframe_upper_avg_dlogd_norm,nb_samples_dataframe_upper=PSD_mean(
    psd_dataframe_upper_15avg_iceland, dlogd,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_dataframe_lower_avg_dlogd,psd_dataframe_lower_avg_dlogd_norm,se_psd_dataframe_lower_avg_dlogd,se_psd_dataframe_lower_avg_dlogd_norm,nb_samples_dataframe_lower=PSD_mean(
    psd_dataframe_lower_15avg_iceland, dlogd,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)


psd_dataframe_upper_mass_avg_dlogd,psd_dataframe_upper_mass_avg_dlogd_norm,se_psd_dataframe_upper_mass_avg_dlogd,se_psd_dataframe_upper_mass_avg_dlogd_norm,nb_samples_dataframe_upper_mass=PSD_mean(
    psd_dataframe_upper_15avg_iceland_mass, dlogd,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_dataframe_lower_mass_avg_dlogd,psd_dataframe_lower_mass_avg_dlogd_norm,se_psd_dataframe_lower_mass_avg_dlogd,se_psd_dataframe_lower_mass_avg_dlogd_norm,nb_samples_dataframe_lower_mass=PSD_mean(
    psd_dataframe_lower_15avg_iceland_mass, dlogd,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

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
    ax1.set_ylim(5*10**2, 2*10**8)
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
    ax2.set_ylim( 1 * 10 ** (-5),4 * 10 ** (0))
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


plot_PSD_together_upper_lower_per_bin(psd_dataframe_upper_avg_dlogd,psd_dataframe_lower_avg_dlogd,psd_dataframe_upper_avg_dlogd_norm,psd_dataframe_lower_avg_dlogd_norm,psd_dataframe_upper_mass_avg_dlogd,psd_dataframe_lower_mass_avg_dlogd,psd_dataframe_upper_mass_avg_dlogd_norm,psd_dataframe_lower_mass_avg_dlogd_norm,diameters_fidas_iceland,'Fidas upper 11/08/2021 17:30UTC-25/08/2021 00UTC','Fidas lower 11/08/2021 17:30UTC-25/08/2021 00UTC',path_folder,'PSD_fidasupper_vs_fidaslower_bf.png')
plot_PSD_together_upper_lower_per_bin(psd_dataframe_upper_avg_dlogd,psd_dataframe_lower_avg_dlogd,psd_dataframe_upper_avg_dlogd_norm,psd_dataframe_lower_avg_dlogd_norm,psd_dataframe_upper_mass_avg_dlogd,psd_dataframe_lower_mass_avg_dlogd,psd_dataframe_upper_mass_avg_dlogd_norm,psd_dataframe_lower_mass_avg_dlogd_norm,diameters_fidas_iceland,'Fidas upper 25/08/2021 00:15UTC-04/09/2021 11UTC-','Fidas lower 25/08/2021 00:15UTC-04/09/2021 11UTC',path_folder,'PSD_fidasupper_vs_fidaslower_af.png')







################# TIME PERIODS FOR FILES FROM DATALOGGER 1 ######################
# We specify the dates to have the same timestamp in all the measurements
# interval_of_study_start = '2019-09-03 11:15:00'
interval_of_study_start = '2021-09-1 00:15:00'
# interval_of_study_end = '2019-09-29 23:45:00'
interval_of_study_end = '2021-09-02 00:00:00'

smch1_avg15min = smch1_avg15min.loc[interval_of_study_start:interval_of_study_end]
smch2_avg15min = smch2_avg15min.loc[interval_of_study_start:interval_of_study_end]
smcv_avg15min = smcv_avg15min.loc[interval_of_study_start:interval_of_study_end]
# smch1_avg15min.iloc[u_star_law.u_star_law.isna().nonzero()[0], :] = np.nan
# smch2_avg15min.iloc[u_star_law.u_star_law.isna().nonzero()[0], :] = np.nan
# u_star_law.iloc[smch1_avg15min.smch1.isna().nonzero()[0], :] = np.nan
t_avg15min = t_avg15min.loc[interval_of_study_start:interval_of_study_end]
p_avg15min = p_avg15min.loc[interval_of_study_start:interval_of_study_end]
t005_avg15min = t005_avg15min.loc[interval_of_study_start:interval_of_study_end]
rh005_avg15min = rh005_avg15min.loc[interval_of_study_start:interval_of_study_end]
wspd_avg15min = wspd_avg15min.loc[interval_of_study_start:interval_of_study_end]
sdir_avg15min = sdir_avg15min.loc[interval_of_study_start:interval_of_study_end]
u_star_law = u_star_law.loc[interval_of_study_start:interval_of_study_end]
L_law = L_law.loc[interval_of_study_start:interval_of_study_end]
z0_law = z0_law.loc[interval_of_study_start:interval_of_study_end]
hfx_law = hfx_law.loc[interval_of_study_start:interval_of_study_end]
zeta_law = zeta_law.loc[interval_of_study_start:interval_of_study_end]

#We select the same periods in Sylvain's data and my data
wspd_avg15min_af = wspd_avg15min.loc[data_sylv_af['u_sonic_1_7m'].index[0]:]
wspd_avg15min_bf = wspd_avg15min.loc[data_sylv_bf['u_sonic_2_0m'].index[0]:data_sylv_bf['u_sonic_2_0m'].index[-1]]
for df_name, df in data_sylv_af.items():
    if df_name!='diameter':
        data_sylv_af[df_name] = data_sylv_af[df_name].loc[:wspd_avg15min['wspd02'].index[-1]]
for df_name, df in data_sylv_bf.items():
    if df_name!='diameter':
        data_sylv_bf[df_name] = data_sylv_bf[df_name].loc[wspd_avg15min['wspd02'].index[0]:]

#Comparison wind profile
for i in data_sylv_af['u_sonic_1_7m'].loc['2021-09-01 11:00:00':'2021-09-01 14:00:00'].index:
    fig=plt.figure()
    plt.scatter(np.array([data_sylv_af['u_sonic_0_7m'].loc[i][0],data_sylv_af['u_sonic_1_7m'].loc[i][0],data_sylv_af['u_sonic_2_7m'].loc[i][0],data_sylv_af['u_sonic_3_7m'].loc[i][0]]),np.array([0.7, 1.7, 2.7, 3.7]),s=15, color='blue',label='3D sonics '+str(i))
    model = LinearRegression().fit(np.array([data_sylv_af['u_sonic_0_7m'].loc[i][0],data_sylv_af['u_sonic_1_7m'].loc[i][0],data_sylv_af['u_sonic_2_7m'].loc[i][0],data_sylv_af['u_sonic_3_7m'].loc[i][0]]).reshape((-1, 1)),
                                   np.array([0.7, 1.7, 2.7, 3.7]))
    intercept = model.intercept_  # intercept
    slope = (model.coef_).item()  # slope
    # plot regression line
    plt.plot(np.array([data_sylv_af['u_sonic_0_7m'].loc[i][0],data_sylv_af['u_sonic_1_7m'].loc[i][0],data_sylv_af['u_sonic_2_7m'].loc[i][0],data_sylv_af['u_sonic_3_7m'].loc[i][0]]), slope * np.array([data_sylv_af['u_sonic_0_7m'].loc[i][0],data_sylv_af['u_sonic_1_7m'].loc[i][0],data_sylv_af['u_sonic_2_7m'].loc[i][0],data_sylv_af['u_sonic_3_7m'].loc[i][0]]) + intercept, color='blue', linewidth=2)

    plt.scatter(np.array([wspd_avg15min['wspd004'].loc[i],wspd_avg15min['wspd008'].loc[i],wspd_avg15min['wspd02'].loc[i],wspd_avg15min['wspd05'].loc[i],wspd_avg15min['wspd10'].loc[i]]),np.array([0.58,1.02,1.72,4.72,9.62]),s=15, color='magenta',label='2D sonics '+str(i))
    model = LinearRegression().fit(np.array([wspd_avg15min['wspd004'].loc[i],wspd_avg15min['wspd008'].loc[i],wspd_avg15min['wspd02'].loc[i],wspd_avg15min['wspd05'].loc[i],wspd_avg15min['wspd10'].loc[i]]).reshape((-1, 1)),
                                   np.array([0.58,1.02,1.72,4.72,9.62]))
    intercept = model.intercept_  # intercept
    slope = (model.coef_).item()  # slope
    # plot regression line
    plt.plot(np.array([wspd_avg15min['wspd004'].loc[i],wspd_avg15min['wspd008'].loc[i],wspd_avg15min['wspd02'].loc[i],wspd_avg15min['wspd05'].loc[i],wspd_avg15min['wspd10'].loc[i]]), slope * np.array([wspd_avg15min['wspd004'].loc[i],wspd_avg15min['wspd008'].loc[i],wspd_avg15min['wspd02'].loc[i],wspd_avg15min['wspd05'].loc[i],wspd_avg15min['wspd10'].loc[i]])+ intercept, color='magenta', linewidth=2)

    plt.xlim(6.5,16)
    plt.ylim(0,10)
    plt.xlabel('Wind speed (ms⁻¹)',fontsize=16)
    plt.ylabel('Height (m)', fontsize=16)
    plt.grid()
    plt.legend()
    fig.set_size_inches(5,5)

#Comparison wind profile
for i in data_sylv_af['u_sonic_1_7m'].loc['2021-09-01 11:00:00':'2021-09-01 14:00:00'].index:
    fig=plt.figure()
    plt.scatter(np.log([0.7, 1.7, 2.7, 3.7]),np.array([data_sylv_af['u_sonic_0_7m'].loc[i][0],data_sylv_af['u_sonic_1_7m'].loc[i][0],data_sylv_af['u_sonic_2_7m'].loc[i][0],data_sylv_af['u_sonic_3_7m'].loc[i][0]]),s=15, color='blue',label='3D sonics '+str(i))
    model = LinearRegression().fit(np.log([0.7, 1.7, 2.7, 3.7]
                                          ).reshape((-1, 1)), np.array([data_sylv_af['u_sonic_0_7m'].loc[i][0],
                                                                        data_sylv_af['u_sonic_1_7m'].loc[i][0],
                                                                        data_sylv_af['u_sonic_2_7m'].loc[i][0],
                                                                        data_sylv_af['u_sonic_3_7m'].loc[i][0]]))
    intercept = model.intercept_  # intercept
    slope = (model.coef_).item()  # slope
    # plot regression line
    plt.plot(np.log([0.7, 1.7, 2.7, 3.7]), slope * np.log([0.7, 1.7, 2.7, 3.7]) + intercept, color='blue', linewidth=2)

    plt.scatter(np.log([0.58,1.02,1.72,4.72,9.62]),np.array([wspd_avg15min['wspd004'].loc[i],wspd_avg15min['wspd008'].loc[i],wspd_avg15min['wspd02'].loc[i],wspd_avg15min['wspd05'].loc[i],wspd_avg15min['wspd10'].loc[i]]),s=15, color='magenta',label='2D sonics '+str(i))
    model = LinearRegression().fit(np.log([0.58,1.02,1.72,4.72,9.62]).reshape((-1, 1)), np.array([wspd_avg15min['wspd004'].loc[i],wspd_avg15min['wspd008'].loc[i],wspd_avg15min['wspd02'].loc[i],wspd_avg15min['wspd05'].loc[i],wspd_avg15min['wspd10'].loc[i]])
                                   )
    intercept = model.intercept_  # intercept
    slope = (model.coef_).item()  # slope
    # plot regression line
    plt.plot(np.log([0.58,1.02,1.72,4.72,9.62]), slope * np.log([0.58,1.02,1.72,4.72,9.62])+ intercept, color='magenta', linewidth=2)

    plt.ylim(6,16)
    #plt.ylim(0,10)
    plt.ylabel('Wind speed (ms⁻¹)',fontsize=16)
    plt.xlabel('Ln(z) (m)', fontsize=16)
    plt.grid()
    plt.legend()
    fig.set_size_inches(5,5)


#Differences between 3dsonic and 2dsonic at 2m versus wind direction at 2m
plt.figure()
s=plt.scatter((np.array(data_sylv_af['u_sonic_1_7m'][0])-np.array(wspd_avg15min_af['wspd02']))/(np.array(data_sylv_af['u_sonic_1_7m'][0])),data_sylv_af['dir_wind_1_7m'][0],c=data_sylv_af['u_sonic_1_7m'][0])
cb = plt.colorbar(s)
cb.set_label('Wind speed 3dsonic at 1.7m')
plt.xlabel('(Wind 3dsonic - 2dsonic at 1.7m)/(Wind 3dsonic at 1.7m)',fontsize=14)
plt.ylabel('Wind direction 3dsonic at 1.7m (º)',fontsize=14)
plt.grid()

#Comparison 2dsonics and 3dsonics wind speed
fig=plt.figure()
plt.plot(wspd_avg15min.index, wspd_avg15min['wspd004'], label='0.58m 2Dsonic', color='#8B0000',linewidth=2)
plt.plot(wspd_avg15min.index, wspd_avg15min['wspd008'], label='1.02m 2Dsonic', color='#EE6A50',linewidth=2)
plt.plot(wspd_avg15min.index, wspd_avg15min['wspd02'], label='1.72m 2Dsonic', color='#EEC900',linewidth=2)
plt.plot(wspd_avg15min.index, wspd_avg15min['wspd05'], label='4.72m 2Dsonic', color='#63B8FF',linewidth=2)
plt.plot(wspd_avg15min.index, wspd_avg15min['wspd10'], label='9.62m 2Dsonic', color='#00008B',linewidth=2)

plt.plot(data_sylv['u_sonic_0_7m'].index, data_sylv['u_sonic_0_7m'][0], label='0.7m 3Dsonic', color='#8B0000',linestyle='dashed',linewidth=1.5)
plt.plot(data_sylv['u_sonic_1_7m'].index, data_sylv['u_sonic_1_7m'][0], label='1.7m 3Dsonic', color='#EEC900',linestyle='dashed',linewidth=1.5)
plt.plot(data_sylv['u_sonic_2_7m'].index, data_sylv['u_sonic_2_7m'][0], label='2.7m 3Dsonic', color='green',linestyle='dashed',linewidth=1.5)
plt.plot(data_sylv['u_sonic_3_7m'].index, data_sylv['u_sonic_3_7m'][0], label='3.7m 3Dsonic', color='#63B8FF',linestyle='dashed',linewidth=1.5)
plt.legend(ncol=2)
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index) - 1])
hours = md.HourLocator(interval=2)  # interval=2 means mark every two hours at 00min
dateFmt = md.DateFormatter('%d%b %H:%M')
plt.xticks(rotation=30)
xlocator = md.HourLocator(interval=1)  # interval=1 means mark every hour
plt.gca().xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
plt.gca().tick_params(axis='x', labelsize=16)
plt.gca().tick_params(axis='y', labelsize=16)
plt.ylabel('Wind speed (ms⁻¹)', size=16)
fig.tight_layout()
fig.set_size_inches(35,7)
fig.savefig(path_folder + 'comparison_wspd_2d_3d_sonics.png', bbox_inches='tight', dpi=200)

#Comparison 2dsonics and 3dsonics wind direction
fig=plt.figure()
plt.plot(sdir_avg15min.index, sdir_avg15min['sdir004'], label='0.58m 2Dsonic', color='#8B0000',linewidth=2)
plt.plot(sdir_avg15min.index, sdir_avg15min['sdir008'], label='1.02m 2Dsonic', color='#EE6A50',linewidth=2)
plt.plot(sdir_avg15min.index, sdir_avg15min['sdir02'], label='1.72m 2Dsonic', color='#EEC900',linewidth=2)
plt.plot(sdir_avg15min.index, sdir_avg15min['sdir05'], label='4.72m 2Dsonic', color='#63B8FF',linewidth=2)
plt.plot(sdir_avg15min.index, sdir_avg15min['sdir10'], label='9.62m 2Dsonic', color='#00008B',linewidth=2)

plt.plot(data_sylv['dir_wind_0_7m'].index, data_sylv['dir_wind_0_7m'][0], label='0.7m 3Dsonic', color='#8B0000',linestyle='dashed',linewidth=1.5)
plt.plot(data_sylv['dir_wind_1_7m'].index, data_sylv['dir_wind_1_7m'][0], label='1.7m 3Dsonic', color='#EEC900',linestyle='dashed',linewidth=1.5)
plt.plot(data_sylv['dir_wind_2_7m'].index, data_sylv['dir_wind_2_7m'][0], label='2.7m 3Dsonic', color='green',linestyle='dashed',linewidth=1.5)
plt.plot(data_sylv['dir_wind_3_7m'].index, data_sylv['dir_wind_3_7m'][0], label='3.7m 3Dsonic', color='#63B8FF',linestyle='dashed',linewidth=1.5)
plt.legend(ncol=2)
plt.ylim(230,340)
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index) - 1])
hours = md.HourLocator(interval=2)  # interval=2 means mark every two hours at 00min
dateFmt = md.DateFormatter('%d%b %H:%M')
plt.xticks(rotation=30)
xlocator = md.HourLocator(interval=1)  # interval=1 means mark every hour
plt.gca().xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
plt.gca().tick_params(axis='x', labelsize=16)
plt.gca().tick_params(axis='y', labelsize=16)
plt.ylabel('Wind direction (º)', size=16)
fig.set_size_inches(35,7)
fig.savefig(path_folder + 'comparison_sdir_2d_3d_sonics.png', bbox_inches='tight', dpi=200)

#Comparison Friction velocity Eddy covariance Sylvain
fig=plt.figure()
plt.plot(u_star_law.index, u_star_law['u_star_law'], label='LoW 2Dsonic', color='black',linewidth=2)

plt.plot(data_sylv['ustar_0_7m'].index, data_sylv['ustar_0_7m'][0], label='EC 0.7m 3Dsonic', color='#8B0000',linestyle='dashed',linewidth=1.5)
plt.plot(data_sylv['ustar_1_7m'].index, data_sylv['ustar_1_7m'][0], label='EC 1.7m 3Dsonic', color='#EEC900',linestyle='dashed',linewidth=1.5)
plt.plot(data_sylv['ustar_2_7m'].index, data_sylv['ustar_2_7m'][0], label='EC 2.7m 3Dsonic', color='green',linestyle='dashed',linewidth=1.5)
plt.plot(data_sylv['ustar_3_7m'].index, data_sylv['ustar_3_7m'][0], label='EC 3.7m 3Dsonic', color='#63B8FF',linestyle='dashed',linewidth=1.5)
plt.plot(data_sylv['ustar0_EC'].index, data_sylv['ustar0_EC'][0], label='EC surface 3Dsonic', color='grey',linestyle='dashed',linewidth=1.5)
plt.plot(data_sylv['ustar0_LoW'].index, data_sylv['ustar0_LoW'][0], label='LoW surface 3Dsonic', color='magenta',linestyle='dashed',linewidth=1.5)
plt.legend(ncol=2)
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index) - 1])
hours = md.HourLocator(interval=2)  # interval=2 means mark every two hours at 00min
dateFmt = md.DateFormatter('%d%b %H:%M')
plt.xticks(rotation=30)
xlocator = md.HourLocator(interval=1)  # interval=1 means mark every hour
plt.gca().xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
plt.gca().tick_params(axis='x', labelsize=16)
plt.gca().tick_params(axis='y', labelsize=16)
plt.ylabel('Friction velocity (ms⁻¹)', size=16)
fig.set_size_inches(35,7)
fig.savefig(path_folder + 'comparison_ustar_EC_LOW_Sylv_Cris.png', bbox_inches='tight', dpi=200)

#Comparison Friction velocity Eddy covariance Sylvain
fig=plt.figure()
plt.plot(u_star_law.index, u_star_law['u_star_law'], label='LoW 2Dsonic', color='black',linewidth=2)
plt.plot(data_sylv_bf['ustar0_LoW'].index, data_sylv_bf['ustar0_LoW'][0], color='magenta',linestyle='dashed',linewidth=1.5)
plt.plot(data_sylv_af['ustar0_LoW'].index, data_sylv_af['ustar0_LoW'][0], label='LoW surface 3Dsonic Sylvain', color='magenta',linestyle='dashed',linewidth=1.5)
plt.plot(u_star_law3dsonic.index, u_star_law3dsonic['u_star_law'], label='LoW 3Dsonic Cris', color='green',linewidth=2)
plt.legend(ncol=2)
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index) - 1])
hours = md.HourLocator(interval=24)  # interval=2 means mark every two hours at 00min
dateFmt = md.DateFormatter('%d%b %Hh')
plt.xticks(rotation=30)
xlocator = md.HourLocator(interval=12)  # interval=1 means mark every hour
plt.gca().xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
plt.gca().tick_params(axis='x', labelsize=16)
plt.gca().tick_params(axis='y', labelsize=16)
plt.ylabel('Friction velocity (ms⁻¹)', size=16)
fig.set_size_inches(35,7)
fig.savefig(path_folder + 'comparison_ustar_EC_LOW_Sylv_Cris_final.png', bbox_inches='tight', dpi=200)



###PLOTS time series
def plot_fig01(t_avg15min, t005_avg15min, rh005_avg15min, wspd_avg15min, sdir_avg15min, lab_15min, x, path_folder):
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
    plt.rc('ytick', labelsize=18)
    plt.rc('xtick', labelsize=18)
    # yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
    # rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes

    gs_top = plt.GridSpec(5, 1, hspace=0.07)
    gs_base = plt.GridSpec(7, 1, hspace=0.26)
    fig = plt.figure()
    ax_top = fig.add_subplot(gs_top[0, :])  # Need to create the first one to share...
    other_axes_top = [fig.add_subplot(gs_top[i, :], sharex=ax_top) for i in range(1, 5)]
    top_axes = [ax_top] + other_axes_top


    # Hide shared x-tick labels
    for ax in top_axes[:-1]:
        plt.setp(ax.get_xticklabels(), visible=False)

    ax7 = top_axes[0]
    # Subplot air temperature
    ax7.plot(t_avg15min.index, t_avg15min['t01'], label='1m', color='#CD3700')  # color=[0,0.83,1]
    ax7.plot(t_avg15min.index, t_avg15min['t02'], label='2m', color='#EEC900')  # color=[0.67, 1,0.3]
    ax7.plot(t_avg15min.index, t_avg15min['t04'], label='4m', color='#87CEFF')  # color=[1,0.7,0]
    ax7.plot(t_avg15min.index, t_avg15min['t08'], label='8m', color='#3A5FCD')  # color=[0.5,0,0]
    # colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']

    # ax7.set_ylabel('Temperature (º)', fontsize=14)
    ax7.set_ylim(bottom=0, top=30)
    # ax2.margins(0)
    leg = ax7.legend(framealpha=0.8, frameon=True, borderpad=0.07, fontsize=18, markerscale=10, loc='best', ncol=4)
    leg_lines = leg.get_lines()
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    ax7.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax7.grid(b=True, which='major', color='k', linestyle='-')
    ax7.grid(b=True, which='minor', color='grey', linestyle='--')
    ax7.set_xlim(t_avg15min.index[0], t_avg15min.index[len(t_avg15min.index) - 1])
    ax7.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax7.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax7.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    #for index_lines in u_star_law[u_star_law.u_star_law > 0.15].index:
    #    ax7.axvline(x=index_lines, color='grey', alpha=0.2)

    ax8 = top_axes[1]
    # Subplot temp and relative humidity at 0.5m
    ax9 = ax8.twinx()
    ax9.set_ylabel('RH (%)', fontsize=18)
    ax9.set_yticks(np.linspace(20, 100, 9))
    ax9.set_ylim(20, 100)
    ax9.yaxis.set_minor_locator(AutoMinorLocator(2))
    lns2 = ax9.plot(rh005_avg15min.index, rh005_avg15min['rh005'], label='RH 0.5m', color='#008B00')
    lns1 = ax8.plot(t005_avg15min.index, t005_avg15min['t005'], label='Temp. 0.5m', color='#8B0000')
    lns = lns1 + lns2
    labs = [l.get_label() for l in lns]
    leg = ax8.legend(lns, labs, loc='upper right', borderpad=0.07, fontsize=18, markerscale=10, ncol=2)  # Legend
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    # ax8.set_ylabel('Temperature (º)',fontsize=14)
    plt.rc('ytick', labelsize=13)
    ax8.grid(b=True, which='major', color='k', linestyle='-')
    ax8.grid(b=True, which='minor', color='grey', linestyle='--')
    ax8.set_yticks(np.linspace(0, 30, 7))
    ax8.set_ylim(0, 30)
    ax8.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax8.set_xlim(rh005_avg15min.index[0], rh005_avg15min.index[len(rh005_avg15min.index) - 1])
    ax8.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax8.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax8.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    #for index_lines in u_star_law[u_star_law.u_star_law > 0.15].index:
    #    ax8.axvline(x=index_lines, color='grey', alpha=0.2)
    # fig, (ax5, ax6, ax7, ax8,ax9,ax1,ax3) = plt.subplots(7, sharex=True,gridspec_kw={'height_ratios': [1, 1,1,1,1,0.8,0.8],'hspace': 0.09})

    ax9 = top_axes[2]
    # Subplot air temperature
    ax9.plot(p_avg15min.index, p_avg15min['p015'], label='1.5m', color='#8B0000')  # color=[0,0.83,1]
    # colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']

    # ax7.set_ylabel('Temperature (º)', fontsize=14)
    # ax9.set_ylim(bottom=15, top=45)
    # ax2.margins(0)
    leg = ax9.legend(framealpha=0.8, frameon=True, borderpad=0.07, fontsize=18, markerscale=10, loc='best', ncol=4)
    leg_lines = leg.get_lines()
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    ax9.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax9.grid(b=True, which='major', color='k', linestyle='-')
    ax9.grid(b=True, which='minor', color='grey', linestyle='--')
    ax9.set_xlim(p_avg15min.index[0], p_avg15min.index[len(p_avg15min.index) - 1])
    ax9.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax9.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax9.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    #for index_lines in u_star_law[u_star_law.u_star_law > 0.15].index:
    #    ax9.axvline(x=index_lines, color='grey', alpha=0.2)

    ax5 = top_axes[3]
    # Subplot wind speed
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd004'], label='0.4m', color='#8B0000')
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd008'], label='0.8m', color='#EE6A50')
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd02'], label='2m', color='#EEC900')
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd05'], label='5m', color='#63B8FF')
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd10'], label='10m', color='#00008B')
    # colors: (252 / 255, 209 / 255, 197 / 255), (112 / 255, 160 / 255, 205 / 255), (178 / 255, 178 / 255, 178 / 255), (128 / 255, 205 / 255, 193 / 255),(153 / 255, 0 / 255, 2 / 255)
    # colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']

    # ax5.set_ylabel('Wind (m/s)', fontsize=18)
    ax5.set_ylim(bottom=0, top=20)
    # ax2.margins(0)
    leg = ax5.legend(framealpha=0.5, frameon=True, borderpad=0.07, fontsize=18, markerscale=10, loc='best', ncol=5)
    leg_lines = leg.get_lines()
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    ax5.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax5.grid(b=True, which='major', color='k', linestyle='-')
    ax5.grid(b=True, which='minor', color='grey', linestyle='--')
    ax5.set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index) - 1])
    ax5.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax5.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax5.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    #for index_lines in u_star_law[u_star_law.u_star_law > 0.15].index:
    #    ax5.axvline(x=index_lines, color='grey', alpha=0.2)

    # ax6 = ax5.twinx()
    # mn, mx = ax5.get_ylim()
    # ax6.set_ylim(mn * 3600 / 1000, mx * 3600 / 1000)
    # ax6.set_yticks(np.linspace(mn, mx * 3600 / 1000, 7))
    # ax6.set_ylabel('Wind (km/h)', fontsize=16)

    # Subplot wind direction
    ax6 = top_axes[4]
    #for index_lines in sdir_avg15min.sdir02[u_star_law.u_star_law > 0.15]:
    #    ax6.axhline(y=index_lines, color='grey', alpha=0.05)
    ax6.plot(sdir_avg15min.index, sdir_avg15min['sdir004'], label='Wind dir. 0.4m', color='#8B0000')#, s=0.5)
    ax6.plot(sdir_avg15min.index, sdir_avg15min['sdir008'], label='Wind dir. 0.8m', color='#EE6A50')#, s=0.5)
    ax6.plot(sdir_avg15min.index, sdir_avg15min['sdir02'], label='Wind dir. 2m', color='#EEC900')#, s=0.5)
    ax6.plot(sdir_avg15min.index, sdir_avg15min['sdir05'], label='Wind dir. 5m', color='#63B8FF')#, s=0.5)
    ax6.plot(sdir_avg15min.index, sdir_avg15min['sdir10'], label='Wind dir. 10m', color='#00008B')#, s=0.5)
    # ax6.set_ylabel('Wind Dir. (º)', fontsize=18)
    ax6.set_ylim(bottom=225, top=360)
    ax6.yaxis.set_major_locator(mticker.FixedLocator([0, 90, 180, 270, 360]))
    ax6.yaxis.set_minor_locator(AutoMinorLocator(2))
    # ax6.yaxis.set_minor_locator(mticker.FixedLocator([45,135,225,315]))
    # ax6.legend(bbox_to_anchor=(0.984, 0.236),handletextpad=0.04,framealpha=0.5, frameon=False, fontsize=12, markerscale=7, loc='best', ncol=1)
    ax6.grid(b=True, which='major', color='k', linestyle='-')
    ax6.grid(b=True, which='minor', color='grey', linestyle='--')
    ax6.set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index) - 1])
    ax6.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax6.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax6.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    ax6.tick_params(axis='x', labelsize=18)
    for index, label in enumerate(ax6.xaxis.get_ticklabels()):
        if index % 2 != 0:
            label.set_visible(False)
    fig.text(0.085, 0.76, 'Temperature (°C)', fontsize=17, rotation=90)
    fig.text(0.080, 0.88, '(a)', fontsize=17)
    fig.text(0.085, 0.615, 'Temperature (°C)', fontsize=17, rotation=90)
    fig.text(0.080, 0.72, '(b)', fontsize=17)
    fig.text(0.085, 0.47, 'Pressure (hPa)', fontsize=17, rotation=90)
    fig.text(0.080, 0.565, '(c)', fontsize=17)
    fig.text(0.085, 0.31, 'Wind (ms⁻¹)', fontsize=17, rotation=90)
    fig.text(0.080, 0.41, '(d)', fontsize=17)
    fig.text(0.085, 0.15, 'Wind Dir. (°)', fontsize=17, rotation=90)
    fig.text(0.080, 0.25, '(e)', fontsize=17)

    fig.tight_layout()
    fig.set_size_inches(21, 23)
    name = '/fig01_iceland_meteo.png'
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=150)



plot_fig01(t_avg15min, t005_avg15min, rh005_avg15min, wspd_avg15min, sdir_avg15min, '15min_avg', 3, path_folder)


def plot_fig03(u_star_law, zeta_law,x, path_folder):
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
    plt.rc('ytick', labelsize=18)
    plt.rc('xtick', labelsize=18)
    # yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
    # rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes

    gs_top = plt.GridSpec(2, 1, hspace=0.07)
    gs_base = plt.GridSpec(2, 1, top=0.87, hspace=0.2)
    fig = plt.figure()
    ax_top = fig.add_subplot(gs_top[0, :])  # Need to create the first one to share...
    other_axes_top = [fig.add_subplot(gs_top[i, :], sharex=ax_top) for i in range(1, 2)]
    top_axes = [ax_top] + other_axes_top


    # Hide shared x-tick labels
    for ax in top_axes[:-1]:
        plt.setp(ax.get_xticklabels(), visible=False)

    # Subplot friction velocity
    ax7 = top_axes[0]
    ax7.plot(u_star_law.index, u_star_law['u_star_law'], color="black")
    ax7.scatter(u_star_law.index, u_star_law['u_star_law'], s=2, color='black')
    # ax7.set_ylabel('u* (ms⁻¹)', fontsize=18)
    ax7.set_ylim(bottom=0, top=1)
    ax7.yaxis.set_minor_locator(AutoMinorLocator())
    ax7.grid(b=True, which='major', color='k', linestyle='-')
    ax7.grid(b=True, which='minor', color='grey', linestyle='--')
    ax7.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index) - 1])
    ax7.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax7.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax7.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    ax7.tick_params(axis='x', labelsize=18)
    for index_lines in u_star_law[u_star_law.u_star_law > 0.15].index:
        ax7.axvline(x=index_lines, color='grey', alpha=0.2)

    # Subplot zeta
    ax8 = top_axes[1]
    ax8.plot(zeta_law.index, zeta_law['zeta_law'], color="black")
    ax8.scatter(zeta_law.index, zeta_law['zeta_law'], s=2, color='black')
    # ax8.set_ylabel('z/L', fontsize=18)
    ax8.set_ylim(bottom=-3, top=2)
    ax8.yaxis.set_minor_locator(AutoMinorLocator())
    ax8.grid(b=True, which='major', color='k', linestyle='-')
    ax8.grid(b=True, which='minor', color='grey', linestyle='--')
    ax8.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index) - 1])
    ax8.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax8.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax8.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    ax8.tick_params(axis='x', labelsize=18)
    for index_lines in u_star_law[u_star_law.u_star_law > 0.15].index:
        ax8.axvline(x=index_lines, color='grey', alpha=0.2)
    ax8.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index) - 1])
    ax8.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax8.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax8.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    for index, label in enumerate(ax8.xaxis.get_ticklabels()):
        if index % 2 != 0:
            label.set_visible(False)
    ax8.tick_params(axis='x', labelsize=18)

    fig.text(0.078, 0.7, 'u$_{*}$ (ms⁻¹)', fontsize=18, rotation=90)
    fig.text(0.065, 0.88, '(a)', fontsize=18)
    fig.text(0.065, 0.5, '(b)', fontsize=18)
    fig.text(0.078, 0.3, 'z/L', fontsize=18, rotation=90)
    fig.tight_layout()
    fig.set_size_inches(21, 23)  # 29.7
    name = '/u_star_zeta.png'
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=300)

plot_fig03(u_star_law, zeta_law,1, path_folder)


def plot_fig05(u_star_la, z0_la, sdir_avg15min):
    z0_law = copy.deepcopy(z0_la)
    u_star_law = copy.deepcopy(u_star_la)

    # We filter values of u*<0.15
    #z0_law.z0_law[u_star_law.u_star_law < 0.16] = np.nan
    #u_star_law.u_star_law[u_star_law.u_star_law < 0.16] = np.nan

    z0_law2 = copy.deepcopy(z0_law)
    u_star_law2 = copy.deepcopy(u_star_law)
    # u_star_law.u_star_law[z0_law.z0_law < 10**(-6)]=np.nan
    plt.rc('ytick', labelsize=15)
    plt.rc('xtick', labelsize=15)
    a = np.linspace(0, 360, 9)
    colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']

    # colors_new_cmap = ['#984ea3','cyan', 'lightseagreen', '#dede00', 'pink', '#e41a1c', 'maroon', '#999999']
    # colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
    #              'black']

    # colors_new_cmap = ['indigo','blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'black']
    # colors_new_cmap = ["maroon", "red", "orange", "yellow",
    #                   "chartreuse", "deepskyblue",
    #                   "blueviolet", "fuchsia"]
    b = []
    for i in colors_new_cmap:
        b.append(mpl.colors.to_hex(i))

    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        'Custom cmap', b, len(a) - 1)

    norm = mpl.colors.BoundaryNorm(a, len(a) - 1)

    fig, ax1 = plt.subplots()
    # spec = plt.GridSpec(ncols=2, nrows=2, height_ratios=[1, 1], width_ratios=[0.5, 0.5], left=0.1,
    #                    right=0.95, top=0.98, bottom=0.03, hspace=0.05,
    #                    wspace=0.18)  # 6 columns evenly divides both 2 & 3

    # ax1 = fig.add_subplot(spec[0:2, 0])  # row 0 with axes spanning 2 cols on evens
    # ax2 = fig.add_subplot(spec[0, 1])
    # ax3 = fig.add_subplot(spec[1, 1])
    # plt.setp(ax2.get_xticklabels(), visible=False)
    sc = ax1.scatter(u_star_law.u_star_law, z0_law.z0_law, c=sdir_avg15min.sdir02, cmap=cmap, norm=norm, s=26,
                     edgecolors='none')
    ax1.set_yscale('log')
    # ax1.set_xscale('log')
    ax1.set_xlim(0.1, 1)
    # ax1.set_ylim(10 ** -7, 10 ** -2)
    ax1.set_ylim(10 ** -7, 10 ** -1)
    ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.minorticks_on()
    ax1.set_axisbelow(True)
    # Adding the colorbar
    cbaxes = fig.add_axes([0.14, 1.02, 0.81, 0.01])
    axcb = fig.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
    axcb.ax.tick_params(labelsize=15)
    axcb.solids.set(alpha=1)
    # axcb.mappable.set_clim(-6,2)
    axcb.set_label('Wind direction 2m (°)', fontsize=17, labelpad=-49)

    # We delete nan values because if not we can't apply linear regression
    u_star_law.iloc[z0_law.z0_law.isna().to_numpy().nonzero()[0], :] = np.nan
    z0_law.iloc[u_star_law.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    u_star_law = u_star_law.u_star_law.dropna()
    z0_law = z0_law.z0_law.dropna()

    # Fit y = B*x, no intercept
    res1 = sm.OLS(endog=z0_law, exog=u_star_law ** (2)).fit()
    slope = res1.params[0]

    print(res1.summary())
    # model = LinearRegression(fit_intercept=False).fit(np.array(u_star_law ** (2)).reshape((-1, 1)),
    #                                                  z0_law)
    # intercept = model.intercept_  # intercept
    # slope = (model.coef_).item()  # slope
    x = np.linspace(u_star_law.min(), u_star_law.max(), 1000000)
    # ax1.scatter(x, x ** (2) * slope, color='grey', s=1, alpha=0.6, zorder=0)
    # # ax1.plot(np.log10(Q_avg15min),fit[1]*np.log10(Q_avg15min)+fit[0], color='brown', linewidth=2)
    # print(slope)
    # #print(intercept)
    # # regression equations
    # ax1.text(0.28, 0.13, 'z$_{{0}}$=(%.2e/g)u$_*^2$, R$^2$=%.2f  ' % (slope * 9.81, res1.rsquared), transform=ax1.transAxes,
    #          color='grey',
    #          size=16,bbox=dict(facecolor='white', edgecolor='none'))
    ax1.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    ax1.set_ylabel('z$_{0}$ (m)', fontsize=17)
    ax1.minorticks_on()

    # sc = ax2.scatter(u_star_law2.loc[(sdir_avg15min.sdir02 >= 225) & (sdir_avg15min.sdir02 <= 270)].u_star_law,
    #                 z0_law2.loc[(sdir_avg15min.sdir02 >= 225) & (sdir_avg15min.sdir02 <= 270)].z0_law, s=20,
    #                 color='#00EEEE', edgecolors='none')
    # ax2.set_yscale('log')
    # ax1.set_xscale('log')
    # ax2.set_xlim(0.1, 0.6)
    # ax2.set_ylim(10 ** -7, 10 ** -2)
    # ax2.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    # ax2.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    # ax2.yaxis.grid(which='major', color='black', linestyle='dashed')
    # ax2.xaxis.grid(which='major', color='black', linestyle='dashed')
    # ax2.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=15)
    # ax2.set_ylabel('z$_{0}$ (m)', fontsize=17)
    # ax2.minorticks_on()
    # ax2.set_axisbelow(True)
    # We delete nan values because if not we can't apply linear regression
    # We remove the diffusive_flux values in which total net diffusive flux in mass is negative

    # ax1.scatter(x, x ** (2) * slope, color='#EE6A50', s=1, alpha=0.6, zorder=0)
    # ax1.text(0.28, 0.03, 'z$_{{0}}$=(%.2e/g)u$_*^2$ for wind dir. (45-90)°, R$^2$=%.2f' % (slope * 9.81,res1.rsquared), transform=ax1.transAxes,
    #          color='#EE6A50',
    #          size=16,bbox=dict(facecolor='white', edgecolor='none'))
    # ax1.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE6A50', s=1, alpha=0.6, zorder=0)
    # ax1.plot(np.log10(Q_avg15min),fit[1]*np.log10(Q_avg15min)+fit[0], color='brown', linewidth=2)
    # print(fit)
    # regression equations
    # ax1.text(0.9,0.7, 'z$_{{0}}$=(%.2e/g)u$_*^{%.2f}$' % ((np.exp(fit[1]) * 9.81), fit[0]),
    #         transform=ax1.transAxes,
    #         color='#EE6A50',
    #         size=15,bbox=dict(facecolor='white', edgecolor='none'))
    # model = LinearRegression(fit_intercept=False).fit(np.array(u_star_law4 ** (2)).reshape((-1, 1)),
    #                                                  z0_law4)
    # intercept = model.intercept_  # intercept
    # slope = (model.coef_).item()  # slope
    # ax3.scatter(x, x ** (2) * slope, color='grey', s=1, alpha=0.6, zorder=0)
    # ax1.plot(np.log10(Q_avg15min),fit[1]*np.log10(Q_avg15min)+fit[0], color='brown', linewidth=2)
    # print(slope)
    # print(intercept)
    # regression equations
    # ax3.text(1.20, 0.39, 'z$_{{0}}$=(%.2e/g)u$_*^2$' % (slope * 9.81), transform=ax1.transAxes,
    #         color='grey',
    #         size=15,bbox=dict(facecolor='white', edgecolor='none'))

    # fig.text(0.03, 0.962, 'a)', fontsize=18, fontweight='bold')
    # fig.text(0.5, 0.962, 'b)', fontsize=18, fontweight='bold')
    # fig.text(0.5, 0.48, 'c)', fontsize=18, fontweight='bold')

    fig.set_size_inches(7, 6)
    fig.tight_layout()
    name = '/u_star_vs_z0_sdir.png'
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=300)

plot_fig05(u_star_law, z0_law,sdir_avg15min)


###Fidas 1 level1b Iceland 4 sept intercomparison
path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev1b/fidas1_upper/psd_fidas1_20210904_110000.nc'
psd_fidas1_4sept, diameters_fidas_iceland=open_psd_netcdf(path)
psd_fidas1_4sept= psd_fidas1_4sept.replace(-9999, np.nan)
psd_fidas1_4sept['Cn'] = psd_fidas1_4sept.iloc[:, 0:(psd_fidas1_4sept.shape[1])].sum(axis=1, min_count=1)

###Fidas 2 level1b Iceland 4 sept intercomparison
path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev1b/fidas2_lower/psd_fidas2_20210904_110000.nc'
psd_fidas2_4sept, diameters_fidas_iceland=open_psd_netcdf(path)
psd_fidas2_4sept= psd_fidas2_4sept.replace(-9999, np.nan)
psd_fidas2_4sept['Cn'] = psd_fidas2_4sept.iloc[:, 0:(psd_fidas2_4sept.shape[1])].sum(axis=1, min_count=1)

################# TIME PERIODS FOR INTERCOMPARISON ######################
# We specify the dates to have the same timestamp in both fidas
interval_of_study_start = '2021-09-04 11:04:46'
interval_of_study_end = '2021-09-05 09:15:00'
psd_fidas1_4sept = psd_fidas1_4sept.loc[interval_of_study_start:interval_of_study_end]
psd_fidas2_4sept = psd_fidas2_4sept.loc[interval_of_study_start:interval_of_study_end]
#plt.figure()
#plt.plot(psd_fidas1_4sept.Cn, label='Fidas1_up')
#plt.plot(psd_fidas2_4sept.Cn, label='Fidas2_low')
#plt.legend()
#plt.grid(b=True, which='major', color='k', linestyle='-')
#plt.grid(b=True, which='minor', color='grey', linestyle='--')
#plt.xlim(psd_fidas1_4sept.index[0], psd_fidas1_4sept.index[len(psd_fidas1_4sept.index) - 1])
#hours = md.HourLocator(interval=2)  # interval=2 means mark every two hours at 00min
#dateFmt = md.DateFormatter('%d%b %H:%M')
#plt.xticks(rotation=30)
#xlocator = md.HourLocator(interval=1)  # interval=1 means mark every hour
#plt.gca().xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
#plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
#plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
#plt.gca().tick_params(axis='x', labelsize=16)
#plt.ylabel('Cn (#cm⁻³)', size=16)

psd_fidas1_4sept_15avg = psd_fidas1_4sept.resample('15min',label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
psd_fidas2_4sept_15avg = psd_fidas2_4sept.resample('15min',label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00

#I want to filter the values where one of the fidas is frozen more than 10 seconds
psd_fidas1_4sept_filtered=psd_fidas1_4sept[~psd_fidas1_4sept.Cn.isin(psd_fidas1_4sept.Cn.value_counts().loc[lambda x: x > 10].index)]
psd_fidas1_4sept_filtered = psd_fidas1_4sept_filtered.reindex(pd.date_range(start=psd_fidas1_4sept.index[0], end=psd_fidas1_4sept.index[-1],
                                                        freq='1s'))  # Filling the gaps with NaN
psd_fidas2_4sept_filtered=psd_fidas2_4sept[~psd_fidas2_4sept.Cn.isin(psd_fidas2_4sept.Cn.value_counts().loc[lambda x: x > 10].index)]
psd_fidas2_4sept_filtered = psd_fidas2_4sept_filtered.reindex(pd.date_range(start=psd_fidas2_4sept.index[0], end=psd_fidas2_4sept.index[-1],
                                                        freq='1s'))  # Filling the gaps with NaN
#I remove the periods where there are not valid data in one of both fidas
psd_fidas1_4sept_filtered.iloc[psd_fidas2_4sept_filtered.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
psd_fidas2_4sept_filtered.iloc[psd_fidas1_4sept_filtered.Cn.isna().to_numpy().nonzero()[0], :] = np.nan

psd_fidas1_4sept_15avg_filtered = psd_fidas1_4sept_filtered.resample('15min',label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
psd_fidas2_4sept_15avg_filtered = psd_fidas2_4sept_filtered.resample('15min',label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00



# We transform psd from number to mass in micrograms/m³
psd_fidas1_4sept_filtered_mass = PSD_in_mass(psd_fidas1_4sept_filtered, diameters_fidas_iceland, 'log_mean')
psd_fidas1_4sept_filtered = psd_fidas1_4sept_filtered * pow(10, 6)  # we transform Particles/cm³ to Particles/m³

# We transform psd from number to mass in micrograms/m³
psd_fidas2_4sept_filtered_mass = PSD_in_mass(psd_fidas2_4sept_filtered, diameters_fidas_iceland, 'log_mean')
psd_fidas2_4sept_filtered = psd_fidas2_4sept_filtered * pow(10, 6)  # we transform Particles/cm³ to Particles/m³


#fig, ax1 = plt.subplots()
#a = np.linspace(0, 360, 9)
#colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']
#b = []
#for i in colors_new_cmap:
#    b.append(mpl.colors.to_hex(i))

#cmap = mpl.colors.LinearSegmentedColormap.from_list(
#    'Custom cmap', b, len(a) - 1)

#norm = mpl.colors.BoundaryNorm(a, len(a) - 1)
#sc = ax1.scatter(psd_fidas1_4sept_filtered.Cn,psd_fidas2_4sept_filtered.Cn, c=sdir.loc[psd_fidas1_4sept.index[0]:psd_fidas1_4sept.index[-1]].sdir02, cmap=cmap, norm=norm, s=26,
#                 edgecolors='none')
#ax1.set_xlabel('Cn Fidas1_filtered_4sept',size=15)
#ax1.set_ylabel('Cn Fidas2_filtered_4sept',size=15)
#ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
#ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')
#ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
#ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
# Adding the colorbar
#cbaxes = fig.add_axes([0.14, 0.92, 0.81, 0.01])
#axcb = fig.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
#axcb.ax.tick_params(labelsize=15)
#axcb.solids.set(alpha=1)
# axcb.mappable.set_clim(-6,2)
#axcb.set_label('Wind direction 2m (°)', fontsize=17, labelpad=-49)
#ax1.minorticks_on()
#ax1.set_axisbelow(True)


def plot_fig01_extended(u_star_law, t_avg15min, t005_avg15min, rh005_avg15min, wspd_avg15min, sdir_avg15min, dataframe_15min,
               dataframe_15min_mass, diameters, type_mean_diam, lab_15min, x, yaxis_log, rel_conc, path_folder):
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
    plt.rc('ytick', labelsize=18)
    plt.rc('xtick', labelsize=18)
    # yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
    # rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes
    mean_log_diam = np.sqrt(diameters.diam_min * diameters.diam_max)
    if type_mean_diam == 'log_mean':
        diameters.diam_mean = mean_log_diam

    last_col = dataframe_15min.shape[1] - 1

    gs_top = plt.GridSpec(7, 1, hspace=0.07)
    gs_base = plt.GridSpec(7, 1, hspace=0.26)
    fig = plt.figure()
    ax_top = fig.add_subplot(gs_top[0, :])  # Need to create the first one to share...
    other_axes_top = [fig.add_subplot(gs_top[i, :], sharex=ax_top) for i in range(1, 5)]
    top_axes = [ax_top] + other_axes_top

    ax_bo = fig.add_subplot(gs_base[5, :])  # Need to create the first one to share...
    other_axes_bo = [fig.add_subplot(gs_base[i, :], sharex=ax_bo) for i in range(6, 7)]
    bottom_axes = [ax_bo] + other_axes_bo

    # Hide shared x-tick labels
    for ax in top_axes:
        plt.setp(ax.get_xticklabels(), visible=False)
    for ax in bottom_axes[:-1]:
        plt.setp(ax.get_xticklabels(), visible=False)

    ax7 = top_axes[0]
    # Subplot air temperature
    ax7.plot(t_avg15min.index, t_avg15min['t01'], label='1m', color='#CD3700')  # color=[0,0.83,1]
    ax7.plot(t_avg15min.index, t_avg15min['t02'], label='2m', color='#EEC900')  # color=[0.67, 1,0.3]
    ax7.plot(t_avg15min.index, t_avg15min['t04'], label='4m', color='#87CEFF')  # color=[1,0.7,0]
    ax7.plot(t_avg15min.index, t_avg15min['t08'], label='8m', color='#3A5FCD')  # color=[0.5,0,0]
    # colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']

    # ax7.set_ylabel('Temperature (º)', fontsize=14)
    ax7.set_ylim(bottom=0, top=20)
    # ax2.margins(0)
    leg = ax7.legend(framealpha=0.8, frameon=True, borderpad=0.07, fontsize=18, markerscale=10, loc='best', ncol=4)
    leg_lines = leg.get_lines()
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    ax7.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax7.grid(b=True, which='major', color='k', linestyle='-')
    ax7.grid(b=True, which='minor', color='grey', linestyle='--')
    ax7.set_xlim(t_avg15min.index[0], t_avg15min.index[len(t_avg15min.index) - 1])
    ax7.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax7.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax7.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    for index_lines in u_star_law[u_star_law.u_star_law > 0.15].index:
        ax7.axvline(x=index_lines, color='grey', alpha=0.2)

    ax8 = top_axes[1]
    # Subplot temp and relative humidity at 0.5m
    ax9 = ax8.twinx()
    ax9.set_ylabel('RH (%)', fontsize=18)
    ax9.set_yticks(np.linspace(50, 100, 5))
    ax9.set_ylim(50, 100)
    ax9.yaxis.set_minor_locator(AutoMinorLocator(2))
    lns2 = ax9.plot(rh005_avg15min.index, rh005_avg15min['rh005'], label='RH 0.5m', color='#008B00')
    lns1 = ax8.plot(t005_avg15min.index, t005_avg15min['t005'], label='Temp. 0.5m', color='#8B0000')
    lns = lns1 + lns2
    labs = [l.get_label() for l in lns]
    leg = ax8.legend(lns, labs, loc='upper right', borderpad=0.07, fontsize=18, markerscale=10, ncol=2)  # Legend
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    # ax8.set_ylabel('Temperature (º)',fontsize=14)
    plt.rc('ytick', labelsize=13)
    ax8.grid(b=True, which='major', color='k', linestyle='-')
    ax8.grid(b=True, which='minor', color='grey', linestyle='--')
    ax8.set_yticks(np.linspace(0, 20, 5))
    ax8.set_ylim(0, 20)
    ax8.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax8.set_xlim(rh005_avg15min.index[0], rh005_avg15min.index[len(rh005_avg15min.index) - 1])
    ax8.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax8.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax8.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    for index_lines in u_star_law[u_star_law.u_star_law > 0.15].index:
        ax8.axvline(x=index_lines, color='grey', alpha=0.2)
    # fig, (ax5, ax6, ax7, ax8,ax9,ax1,ax3) = plt.subplots(7, sharex=True,gridspec_kw={'height_ratios': [1, 1,1,1,1,0.8,0.8],'hspace': 0.09})

    ax9 = top_axes[2]
    # Subplot air temperature
    ax9.plot(u_star_law.index, u_star_law['u_star_law'], color='#8B0000')  # color=[0,0.83,1]
    # colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']

    # ax7.set_ylabel('Temperature (º)', fontsize=14)
    # ax9.set_ylim(bottom=15, top=45)
    # ax2.margins(0)
    leg = ax9.legend(framealpha=0.8, frameon=True, borderpad=0.07, fontsize=18, markerscale=10, loc='best', ncol=4)
    leg_lines = leg.get_lines()
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    ax9.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax9.grid(b=True, which='major', color='k', linestyle='-')
    ax9.grid(b=True, which='minor', color='grey', linestyle='--')
    ax9.set_xlim(p_avg15min.index[0], p_avg15min.index[len(p_avg15min.index) - 1])
    ax9.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax9.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax9.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    for index_lines in u_star_law[u_star_law.u_star_law > 0.15].index:
        ax9.axvline(x=index_lines, color='grey', alpha=0.2)

    ax5 = top_axes[3]
    # Subplot wind speed
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd004'], label='0.4m', color='#8B0000')
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd008'], label='0.8m', color='#EE6A50')
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd02'], label='2m', color='#EEC900')
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd05'], label='5m', color='#63B8FF')
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd10'], label='10m', color='#00008B')
    # colors: (252 / 255, 209 / 255, 197 / 255), (112 / 255, 160 / 255, 205 / 255), (178 / 255, 178 / 255, 178 / 255), (128 / 255, 205 / 255, 193 / 255),(153 / 255, 0 / 255, 2 / 255)
    # colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']

    # ax5.set_ylabel('Wind (m/s)', fontsize=18)
    ax5.set_ylim(bottom=0, top=20)
    # ax2.margins(0)
    leg = ax5.legend(framealpha=0.5, frameon=True, borderpad=0.07, fontsize=18, markerscale=10, loc='best', ncol=5)
    leg_lines = leg.get_lines()
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    ax5.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax5.grid(b=True, which='major', color='k', linestyle='-')
    ax5.grid(b=True, which='minor', color='grey', linestyle='--')
    ax5.set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index) - 1])
    ax5.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax5.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax5.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    for index_lines in u_star_law[u_star_law.u_star_law > 0.15].index:
        ax5.axvline(x=index_lines, color='grey', alpha=0.2)

    # ax6 = ax5.twinx()
    # mn, mx = ax5.get_ylim()
    # ax6.set_ylim(mn * 3600 / 1000, mx * 3600 / 1000)
    # ax6.set_yticks(np.linspace(mn, mx * 3600 / 1000, 7))
    # ax6.set_ylabel('Wind (km/h)', fontsize=16)

    # Subplot wind direction
    ax6 = top_axes[4]
    for index_lines in sdir_avg15min.sdir02[u_star_law.u_star_law > 0.15]:
        ax6.axhline(y=index_lines, color='grey', alpha=0.05)
    ax6.plot(sdir_avg15min.index, sdir_avg15min['sdir004'], label='Wind dir. 0.4m',color='#8B0000')
    ax6.plot(sdir_avg15min.index, sdir_avg15min['sdir008'], label='Wind dir. 0.8m', color='#EE6A50')
    ax6.plot(sdir_avg15min.index, sdir_avg15min['sdir02'], label='Wind dir. 2m', color='#EEC900')
    ax6.plot(sdir_avg15min.index, sdir_avg15min['sdir05'], label='Wind dir. 5m', color='#63B8FF')
    ax6.plot(sdir_avg15min.index, sdir_avg15min['sdir10'], label='Wind dir. 10m', color='#00008B')
    # ax6.set_ylabel('Wind Dir. (º)', fontsize=18)
    ax6.set_ylim(bottom=0, top=360)
    ax6.yaxis.set_major_locator(mticker.FixedLocator([0, 90, 180, 270, 360]))
    ax6.yaxis.set_minor_locator(AutoMinorLocator(2))
    # ax6.yaxis.set_minor_locator(mticker.FixedLocator([45,135,225,315]))
    # ax6.legend(bbox_to_anchor=(0.984, 0.236),handletextpad=0.04,framealpha=0.5, frameon=False, fontsize=12, markerscale=7, loc='best', ncol=1)
    ax6.grid(b=True, which='major', color='k', linestyle='-')
    ax6.grid(b=True, which='minor', color='grey', linestyle='--')
    ax6.set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index) - 1])
    ax6.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax6.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax6.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    ax6.tick_params(axis='x', labelsize=18)

    # Subplot total number particles
    ax1 = bottom_axes[0]
    ax1.plot(dataframe_15min.index,
             dataframe_15min['Cn'], label=lab_15min, color='black')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax1.set_ylabel(' Number conc.(# m⁻³)', fontsize=18)
    # ax1.set_ylabel(' Number conc. 0.20-17.78µm (# m⁻³)',fontsize=18)
    ax1.set_yscale('log')
    # ax1.set_ylim(bottom=0, top = 1200)
    ax1.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=18)
    plt.rc('xtick', labelsize=18)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    # ax1.yaxis.set_minor_locator(AutoMinorLocator())

    colors_new_cmap = ['#00008B', '#104E8B', '#436EEE', '#63B8FF', '#76EEC6', '#EEC900', '#CD8162', '#8B5A00',
                       '#8B2323']
    b = []
    for i in colors_new_cmap:
        b.append(mpl.colors.to_hex(i))

    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        'Custom cmap', b, 8)

    ax2 = ax1.twinx()
    CS = ax2.contourf(dataframe_15min.index, diameters.diam_mean, np.transpose(dataframe_15min.iloc[:, 0:last_col]),
                      locator=ticker.LogLocator(), cmap=cmap, alpha=0.5)
    if yaxis_log == True:
        ax2.set_yscale('log')
    p2 = ax2.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.3147, p2[2] - p2[0], 0.006])
    cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out', length=1, pad=-0.02, labelsize=14)
    cbar.solids.set(alpha=0.8)
    if rel_conc == True:
        cbar.set_label('% Nb. concent. per bin between 0.39-42.17µm (%)', fontsize=12, labelpad=-11, y=0.8)
    else:
        cbar.set_label('Nb. concent. per bin between 0.39-42.17µm (# m⁻³)', fontsize=12, labelpad=-11, y=0.8)
    ax2.set_ylabel('$\mathregular{D_i}$ (μm)', fontsize=18)
    ax2.set_ylim(diameters.diam_mean.min(), diameters.diam_mean.max())
    leg1 = ax1.legend(frameon=False, fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax1.set_zorder(ax2.get_zorder() + 1)
    ax1.patch.set_visible(False)
    # ax2.add_artist(leg1)
    # leg1.remove()
    ax1.set_xlim(dataframe_15min.index[0], dataframe_15min.index[len(dataframe_15min.index) - 1])
    # ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    # Subplot mass concent 15min
    ax3 = bottom_axes[1]
    ax3.plot(dataframe_15min_mass.index,
             dataframe_15min_mass['Cn_mass'], label=lab_15min, color='black')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax3.set_ylabel(' Mass conc.(μgm⁻³)', fontsize=18)
    ax3.set_yscale('log')
    # ax1.set_ylim(bottom=0, top = 1200)
    ax3.tick_params(axis='both', labelsize=18)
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
    ax_cbar1 = fig.add_axes([p2[0], 0.201, p2[2] - p2[0], 0.006])
    cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out', length=1, pad=-0.02, labelsize=14)
    cbar.solids.set(alpha=0.8)
    if rel_conc == True:
        cbar.set_label('% Mass concent. per bin between 0.39-42.17µm (%)', fontsize=12, labelpad=-11, y=0.8)
    else:
        cbar.set_label('Mass concent. per bin between 0.39-42.17µm (μgm⁻³)', fontsize=12, labelpad=-11, y=0.8)
    ax4.set_ylabel('$\mathregular{D_i}$ (μm)', fontsize=17)
    ax4.set_ylim(diameters.diam_mean.min(), diameters.diam_mean.max())
    leg1 = ax3.legend(frameon=False, fontsize=18, markerscale=2, loc='best')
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

    fig.text(0.086, 0.788, 'Temperature (°C)', fontsize=17, rotation=90)
    fig.text(0.07, 0.88, '(a)', fontsize=17)
    fig.text(0.086, 0.676, 'Temperature (°C)', fontsize=17, rotation=90)
    fig.text(0.07, 0.769, '(b)', fontsize=17)
    fig.text(0.086, 0.573, 'u* (ms⁻¹)', fontsize=17, rotation=90)
    fig.text(0.07, 0.658, '(c)', fontsize=17)
    fig.text(0.086, 0.469, 'Wind (ms⁻¹)', fontsize=17, rotation=90)
    fig.text(0.07, 0.547, '(d)', fontsize=17)
    fig.text(0.086, 0.350, 'Wind Dir. (°)', fontsize=17, rotation=90)
    fig.text(0.07, 0.438, '(e)', fontsize=17)
    fig.text(0.086, 0.217, ' C$_{l}^n$ (# m⁻³)', fontsize=17, rotation=90)
    fig.text(0.07, 0.32, '(f)', fontsize=17)
    fig.text(0.086, 0.097, ' C$_{l}^m$ (μgm⁻³)', fontsize=17, rotation=90)
    fig.text(0.07, 0.20, '(g)', fontsize=17)
    fig.tight_layout()
    fig.set_size_inches(21, 23)
    name = '/fig01_extended_iceland.png'
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=150)


plot_fig01_extended(u_star_law.loc[psd_fidas1_4sept.index[0]:psd_fidas1_4sept.index[-1]], t_avg15min.loc[psd_fidas1_4sept.index[0]:psd_fidas1_4sept.index[-1]], t005_avg15min.loc[psd_fidas1_4sept.index[0]:psd_fidas1_4sept.index[-1]], rh005_avg15min.loc[psd_fidas1_4sept.index[0]:psd_fidas1_4sept.index[-1]], wspd_avg15min.loc[psd_fidas1_4sept.index[0]:psd_fidas1_4sept.index[-1]], sdir_avg15min.loc[psd_fidas1_4sept.index[0]:psd_fidas1_4sept.index[-1]], psd_fidas1_4sept_filtered,
           psd_fidas1_4sept_filtered_mass, diameters_fidas_iceland, 'log_mean', '15min_avg', 2, True, False, path_folder)

# I want to filter the values where one of the fidas is frozen more than 10 seconds
psd_fidas1_4sept_filtered = psd_fidas1_4sept[
    ~psd_fidas1_4sept.Cn.isin(psd_fidas1_4sept.Cn.value_counts().loc[lambda x: x > 10].index)]
psd_fidas1_4sept_filtered = psd_fidas1_4sept_filtered.reindex(
    pd.date_range(start=psd_fidas1_4sept.index[0], end=psd_fidas1_4sept.index[-1],
                  freq='1s'))  # Filling the gaps with NaN
psd_fidas2_4sept_filtered = psd_fidas2_4sept[
    ~psd_fidas2_4sept.Cn.isin(psd_fidas2_4sept.Cn.value_counts().loc[lambda x: x > 10].index)]
psd_fidas2_4sept_filtered = psd_fidas2_4sept_filtered.reindex(
    pd.date_range(start=psd_fidas2_4sept.index[0], end=psd_fidas2_4sept.index[-1],
                  freq='1s'))  # Filling the gaps with NaN
# I remove the periods where there are not valid data in one of both fidas
psd_fidas1_4sept_filtered.iloc[psd_fidas2_4sept_filtered.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
psd_fidas2_4sept_filtered.iloc[psd_fidas1_4sept_filtered.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
