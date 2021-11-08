#!/usr/bin/env python
import pandas as pd
import numpy as np
import datetime
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
import numpy as np
from Open_netcdf_files import open_psd_level2_netcdf, open_friction_vel_netcdf, open_datalogger_netcdf, open_any_netcdf
from collections import OrderedDict
from calculations_PSD import PSD_in_mass, PSD_mean,PSD_median,PSD_P10,PSD_P90
from plots_PSD import plot_PSD_together_upper_lower,plot_PSD_together_dust_fluxes,plot_total_dust_flux_nb_per_bin, plot_total_dust_flux_mass_per_bin, plot_total_dust_flux_nb, plot_total_dust_flux_mass, plot_comparison_total_dust_flux_nb
from matplotlib.pyplot import cm
import math
from wind_direction_mean_functions import wind_components, mean_sdir
from calculations_PSD import PSD_in_volume,nb_weighted_diameter,vol_weighted_diameter
from plots import plot_twovariables_series
from matplotlib.ticker import AutoMinorLocator
from plots import plot_correlation_two_vars

interval_of_study_start = '2019-09-03 11:15:00'
interval_of_study_end = '2019-10-01 08:15:00'

path_u = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/u_star_law.nc'
u_star_law = open_friction_vel_netcdf(path_u)
u_star_law = u_star_law.replace(-9999, np.nan)

path_u = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/u_star_ec.nc'
u_star_ec = open_friction_vel_netcdf(path_u)
u_star_ec = u_star_ec.replace(-9999, np.nan)

u_star_law = u_star_law.loc[interval_of_study_start:interval_of_study_end]
u_star_ec = u_star_ec.loc[interval_of_study_start:interval_of_study_end]

def PSD_grouped(corrected_val):
    if corrected_val == True:
        path_lower = [
            '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190903_111500_corrected.nc',
            '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190907_111500_corrected.nc']
    else:
        path_lower = [
            '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190903_111500.nc',
            '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190907_111500.nc']

    path_upper = [
        '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190903_111500.nc',
        '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190907_111500.nc']
    psd_dataframe_upper = pd.DataFrame()
    psd_dataframe_lower = pd.DataFrame()

    # We open and combine both files (from 3rd to 7th Sept and from 7th Sept to 1st Oct)
    for i in range(len(path_lower)):
        ### We open all the netcdf files of the campaign and save each one in one element of a list (array of arrays)
        psd_dataframe_upper_aux, diameters = open_psd_level2_netcdf(path_upper[i])
        psd_dataframe_lower_aux, diameters = open_psd_level2_netcdf(path_lower[i])
        psd_dataframe_upper = psd_dataframe_upper.append(psd_dataframe_upper_aux)
        psd_dataframe_lower = psd_dataframe_lower.append(psd_dataframe_lower_aux)

    del psd_dataframe_upper_aux, psd_dataframe_lower_aux
    # We fill the gaps between files with nans
    psd_dataframe_upper = psd_dataframe_upper.reindex(
        pd.date_range(start=psd_dataframe_upper.index[0], end=psd_dataframe_upper.index[-1], freq='15min'))
    psd_dataframe_lower = psd_dataframe_lower.reindex(
        pd.date_range(start=psd_dataframe_lower.index[0], end=psd_dataframe_lower.index[-1], freq='15min'))

    # We replace -9999 values by nans
    psd_dataframe_upper = psd_dataframe_upper.replace(-9999, np.nan)
    psd_dataframe_lower = psd_dataframe_lower.replace(-9999, np.nan)

    #We limit the interval to 0.20 to 17.78microns
    psd_dataframe_upper = psd_dataframe_upper.iloc[:, 10:72]
    psd_dataframe_upper = psd_dataframe_upper.T.reset_index(drop=True).T
    psd_dataframe_lower = psd_dataframe_lower.iloc[:, 10:72]
    psd_dataframe_lower = psd_dataframe_lower.T.reset_index(drop=True).T
    diameters = diameters[10:72].reset_index(drop=True)
    return psd_dataframe_upper,psd_dataframe_lower,diameters

psd_dataframe_upper,psd_dataframe_lower,diameters=PSD_grouped(corrected_val=False)
psd_dataframe_upper['Cn'] = psd_dataframe_upper.iloc[:, 0:(psd_dataframe_upper.shape[1])].sum(axis=1,min_count=1)
psd_dataframe_lower['Cn'] = psd_dataframe_lower.iloc[:, 0:(psd_dataframe_lower.shape[1])].sum(axis=1,min_count=1)

psd_dataframe_upper_vol=PSD_in_volume(psd_dataframe_upper, diameters,type_mean_diam='log_mean')
psd_dataframe_lower_vol=PSD_in_volume(psd_dataframe_lower, diameters,type_mean_diam='log_mean')

nb_weighted_diameter_upper=nb_weighted_diameter(psd_dataframe_upper,diameters,type_mean_diam='log_mean')
nb_weighted_diameter_lower=nb_weighted_diameter(psd_dataframe_lower,diameters,type_mean_diam='log_mean')

vol_weighted_diameter_upper=vol_weighted_diameter(psd_dataframe_upper_vol,diameters,type_mean_diam='log_mean')
vol_weighted_diameter_lower=vol_weighted_diameter(psd_dataframe_lower_vol,diameters,type_mean_diam='log_mean')

###PLOTS
path_folder = '/home/Earth/cgonzal6/Documents/Cristina//M_HAMID/graphs/Dust_fluxes_01072021/'
plot_twovariables_series(nb_weighted_diameter_upper,nb_weighted_diameter_lower,'Fidas_upper','Fidas_lower','Nb weighted diam. (m)',2,path_folder,'nb_weight_diam_fidas')
plot_twovariables_series(vol_weighted_diameter_upper,vol_weighted_diameter_lower,'Fidas_upper','Fidas_lower','Vol weighted diam. (m)',2,path_folder,'vol_weight_diam_fidas')

#Correlation between nb_weigthed diameter and friction velocity
#We put a nan in vol_weighted diameter when there is a nan in friction velocity
nb_weighted_diameter_upper.iloc[np.where(np.isnan(u_star_law.u_star_law))] = np.nan
vol_weighted_diameter_upper.iloc[np.where(np.isnan(u_star_law.u_star_law))] = np.nan

u_star_law.iloc[np.where(np.isnan(nb_weighted_diameter_upper))] = np.nan

plot_correlation_two_vars(nb_weighted_diameter_upper,u_star_law.u_star_law,'nb_weighted_diameter (m) ', 'u*(m/s)',path_folder,'corr_nb_weigt_dia_u*.png')
plot_correlation_two_vars(vol_weighted_diameter_upper,u_star_law.u_star_law,'vol_weighted_diameter (m) ', 'u*(m/s)',path_folder,'corr_vol_weigt_dia_u*.png')



path_hfx_law = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/hfx_law.nc'
hfx_law = (open_friction_vel_netcdf(path_hfx_law))
hfx_law = hfx_law.replace(-9999, np.nan)


path_hfx_ec = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/hfx_ec.nc'
hfx_ec = (open_friction_vel_netcdf(path_hfx_ec))
hfx_ec = hfx_ec.replace(-9999, np.nan)

hfx_law = hfx_law.loc[interval_of_study_start:interval_of_study_end]
hfx_ec = hfx_ec.loc[interval_of_study_start:interval_of_study_end]

plt.figure()
plt.plot(hfx_ec.hfx_3m_ec,label='hfx_ec_3m')
plt.plot(hfx_ec.hfx_1m_ec,label='hfx_ec_1m')
plt.plot(hfx_law,label='hfx_law')
dateFmt = md.DateFormatter('%d%b')
xlocator = md.DayLocator(interval=1)
hours = md.DayLocator(interval=2)  # mark every day at 00min
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.gca().set_xlim(hfx_law.index[0], hfx_law.index[len(hfx_law.index) - 1])
plt.gca().tick_params(axis='x', labelsize=18)
plt.gca().yaxis.set_minor_locator(AutoMinorLocator())
plt.gca().xaxis.set_major_formatter(dateFmt)
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
plt.ylabel('Heat flux (W/m²)', fontsize=18)
plt.rc('ytick', labelsize=12)
plt.rc('xtick', labelsize=12)
plt.yticks(fontsize=16)
plt.xticks(fontsize=16)
plt.legend(framealpha=0.3, frameon=True, fontsize=18, markerscale=14,ncol=3)



plt.figure()
plt.plot(u_star_ec.u_star_3m_ec,label='u*_ec_3m')
plt.plot(u_star_ec.u_star_1m_ec,label='u*_ec_1m')
plt.plot(u_star_law.u_star_law,label='u*_law')
dateFmt = md.DateFormatter('%d%b')
xlocator = md.DayLocator(interval=1)
hours = md.DayLocator(interval=2)  # mark every day at 00min
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.gca().set_xlim(hfx_law.index[0], hfx_law.index[len(hfx_law.index) - 1])
plt.gca().tick_params(axis='x', labelsize=18)
plt.gca().yaxis.set_minor_locator(AutoMinorLocator())
plt.gca().xaxis.set_major_formatter(dateFmt)
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
plt.ylabel('u* (m/s)', fontsize=18)
plt.rc('ytick', labelsize=12)
plt.rc('xtick', labelsize=12)
plt.yticks(fontsize=16)
plt.xticks(fontsize=16)
plt.legend(framealpha=0.3, frameon=True, fontsize=18, markerscale=14,ncol=3)


path_L_law = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/L_law.nc'
L_law = (open_friction_vel_netcdf(path_L_law))
L_law = L_law.replace(-9999, np.nan)


path_L_ec = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/L_ec.nc'
L_ec = (open_friction_vel_netcdf(path_L_ec))
L_ec = L_ec.replace(-9999, np.nan)

L_law = L_law.loc[interval_of_study_start:interval_of_study_end]
L_ec = L_ec.loc[interval_of_study_start:interval_of_study_end]




path_z0 = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/z0_law.nc'
z0_law = (open_friction_vel_netcdf(path_z0))
z0_law = z0_law.replace(-9999, np.nan)

# We load wind speed (wspd)
wspd = open_datalogger_netcdf(
    path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/2dsonics/wspd.nc', Freq='1S', dat_nb=1)
wspd = wspd.replace(-9999, np.nan)
# We do a 15-min average
wspd_avg15min = wspd.resample('15min', label='right').mean()  # from 00:00:00.00 to 00:14:59.98

# We load wind direction (sdir)
sdir = open_datalogger_netcdf(
    path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/2dsonics/sdir.nc', Freq='1S', dat_nb=1)
sdir = sdir.replace(-9999, np.nan)

# We calculate the wind components for each height at 1s resolution because we want 15min average of wind direction
wind_comp_004 = wind_components(wspd.wspd004, sdir.sdir004)
wind_comp_008 = wind_components(wspd.wspd008, sdir.sdir008)
wind_comp_02 = wind_components(wspd.wspd02, sdir.sdir02)
wind_comp_05 = wind_components(wspd.wspd05, sdir.sdir05)
wind_comp_10 = wind_components(wspd.wspd10, sdir.sdir10)

wind_comp = pd.concat([wind_comp_004, wind_comp_008, wind_comp_02, wind_comp_05, wind_comp_10], axis=1)
wind_comp.columns = ['U_004', 'V_004', 'U_008', 'V_008', 'U_02', 'V_02', 'U_05', 'V_05', 'U_10', 'V_10']
del wind_comp_02, wind_comp_008, wind_comp_004, wind_comp_10, wind_comp_05
sdir_avg15min = mean_sdir(wind_comp)  # We calculate 15min avg wind direction of 2 sonics


sdir_avg15min.iloc[np.where(np.isnan(u_star_law.u_star_law))] = np.nan
wspd_avg15min.iloc[np.where(np.isnan(u_star_law.u_star_law))] = np.nan

plt.figure()
plt.scatter(sdir_avg15min.index,sdir_avg15min['sdir02'])





sdir_avg15min.iloc[(np.where(z0_law.z0_law<10**(-6)))[0],2]
wspd_avg15min.iloc[(np.where(z0_law.z0_law<10**(-6)))[0],2]
(wspd_avg15min.iloc[(np.where(z0_law.z0_law<10**(-6)))]).iloc[:,2]

u_star_law.iloc[(np.where(z0_law.z0_law<10**(-6)))[0],0]=np.nan
C_r_upper_inst_F.iloc[(np.where(C_r_upper_inst_F.Cn_mass<0))[0]]
plt.scatter(z0_law.iloc[(np.where(C_r_upper_inst_F.Cn_mass<0))[0],0],u_star_law.iloc[(np.where(C_r_upper_inst_F.Cn_mass<0))[0],0])

plt.plot(C_r_upper_inst_K.Cn_mass,label='C_r_upp_inst_kind',color='blue')
plt.plot(C_r_upper_inst_S.Cn_mass,label='C_r_upp_inst_shao',color='red')
plt.plot(C_r_upper_inst_F.Cn_mass,label='C_r_upp_inst_freire',color='green')

plt.figure()
plt.plot(u_star_law,label='u_star_law')
dateFmt = md.DateFormatter('%d%b')
xlocator = md.DayLocator(interval=1)
hours = md.DayLocator(interval=2)  # mark every day at 00min
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.gca().set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index) - 1])
plt.xticks(rotation=30)
plt.gca().xaxis.set_major_formatter(dateFmt)
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
plt.ylabel('u*', fontsize=32)
plt.rc('ytick', labelsize=12)
plt.rc('xtick', labelsize=12)
plt.yticks(fontsize=16)
plt.xticks(fontsize=16)
plt.legend(framealpha=0.3, frameon=True, fontsize=28, markerscale=14)

plt.figure()
plt.plot(L_law,label='L_law')
plt.plot(L_ec['L_1m_ec'],label='L_1m_ec')
plt.plot(L_ec['L_3m_ec'],label='L_3m_ec')
plt.grid()
plt.legend()

