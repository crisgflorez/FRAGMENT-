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
from calculations_PSD import flux_wd_u_star_zeta_avg,psd_per_wind_direction_per_u_star_per_zeta,flux_wd_u_star_or_zeta_avg,psd_wd_u_star_or_zeta_avg,variable_classified_per_wd_per_interval_ustar,psd_per_wind_direction_per_u_star_or_zeta,variable_classified_per_wd,psd_classified_per_interval_ustar,psd_classified_per_wd,PSD_in_mass, PSD_mean,PSD_median,PSD_P10,PSD_P90, PSD_in_volume,vol_weighted_diameter,nb_weighted_diameter
from plots_PSD import plot_PSD_together_upper_lower,plot_PSD_together_dust_fluxes,plot_total_dust_flux_nb_per_bin, plot_total_dust_flux_mass_per_bin, plot_total_dust_flux_nb, plot_total_dust_flux_mass, plot_comparison_total_dust_flux_nb
from matplotlib.pyplot import cm
import math
from plots_PSD import plot_mean_PSD_flux_per_interval_u_star_per_zeta_all_wind_sectors,plot_mean_PSD_flux_per_interval_u_star_all_wind_sectors,plot_F_diffusive_flux_wind_sectors,plot_PSD_diffusive_flux,plot_specific_mean_PSD_per_interval_u_star_all_wind_sectors,plot_total_nb_15min1h2h,plot_total_nb_15min
from matplotlib.ticker import AutoMinorLocator
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
from plots_PSD import plot_all_PSD_colorbar_specific_var,plot_mean_PSD_per_interval_u_star_per_wind_sector,plot_PSD_together_specific_timesteps,plot_PSD_all_timesteps_limit_norm,plot_PSD_wind_sectors
from wind_direction_mean_functions import wind_components, mean_sdir
from Dust_flux_calculations_final import calculations_dust_fluxes
########################################################################################
########################################################################################

#We load fluxes
psd_dataframe_lower, psd_dataframe_lower_mass, psd_dataframe_upper, psd_dataframe_upper_mass, F_diffusive_nb, F_diffusive_mass, F_diffusive_nb_without_heavy_correction, F_diffusive_mass_without_heavy_correction, deposition_flux_nb, deposition_flux_mass, a_upper_inst, b_upper_inst, c_upper_inst, C_r_nb_upper_inst, C_r_nb_upper_mean, C_r_nb_lower_inst, C_r_nb_lower_mean, C_r_upper_inst, C_r_upper_mean, C_r_lower_inst, C_r_lower_mean, F_c_nb, F_c_mass, surf_deposition_flux_nb_upper_inst, surf_deposition_flux_mass_upper_inst, dust_flux_nb, dust_flux_mass, diameters, u_star_law = calculations_dust_fluxes(
    limit_int=True, aggreg_int=False, corrected_val=False, friction_vel='law')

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

###We load z/L data
path_zeta_law = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/zeta_law.nc'
zeta_law = open_friction_vel_netcdf(path_zeta_law)
zeta_law = zeta_law.replace(-9999, np.nan)

#We select the time in which there are fidas data
wspd_avg15min = wspd_avg15min.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]
sdir_avg15min = sdir_avg15min.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]
zeta_law = zeta_law.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]


###PLOTS OF DIFFUSIVE FLUX
path_folder = '/home/Earth/cgonzal6/Documents/Cristina//M_HAMID/graphs/Dust_fluxes_01072021/'
dlogd = [(math.log(diameters.diam_max.iloc[idx] * pow(10, -6)) - math.log(diameters.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters))]

# We remove flux values in which friction velocity is nan
F_diffusive_mass.iloc[np.where(np.isnan(u_star_law.u_star_law))] = np.nan
F_diffusive_nb.iloc[np.where(np.isnan(u_star_law.u_star_law))] = np.nan

# We remove friction velocity values in which diffusive flux is nan
u_star_law.iloc[np.where(np.isnan(F_diffusive_mass.Cn_mass))] = np.nan

#We define the wind sectors
limits_sectors = [((sdir_avg15min.sdir02 >= 50) & (sdir_avg15min.sdir02 < 100)),
                  ((sdir_avg15min.sdir02 >= 100) & (sdir_avg15min.sdir02 < 150)),
                  ((sdir_avg15min.sdir02 >= 150) & (sdir_avg15min.sdir02 < 300)),
                  ((sdir_avg15min.sdir02 >= 300) & (sdir_avg15min.sdir02 <= 360)) | (
                          (sdir_avg15min.sdir02 >= 0) & (sdir_avg15min.sdir02 < 50))]
limits_sectors_labels = ['(sdir_avg15min.sdir02 >= 50) & (sdir_avg15min.sdir02 < 100)',
                         '(sdir_avg15min.sdir02 >= 100) & (sdir_avg15min.sdir02 < 150)',
                         '(sdir_avg15min.sdir02 >= 150) & (sdir_avg15min.sdir02 < 300)',
                         '((sdir_avg15min.sdir02 >= 300) & (sdir_avg15min.sdir02 <= 360)) | ((sdir_avg15min.sdir02 >= 0) & (sdir_avg15min.sdir02 < 50))']

# Diffusive flux per wind direction
F_diffusive_nb_wd, F_diffusive_nb_wd_dlogd, F_diffusive_nb_wd_dlogd_norm, F_diffusive_mass_wd, F_diffusive_mass_wd_dlogd, F_diffusive_mass_wd_dlogd_norm = psd_classified_per_wd(
    F_diffusive_nb, F_diffusive_mass, sdir_avg15min, limits_sectors, dlogd, '', only_normalization=True, last_col=True,
    limit_PSD=False)

# Friction velocity per wind direction
u_star_wd = variable_classified_per_wd(u_star_law, sdir_avg15min, limits_sectors)
# Zeta_law per wind direction
zeta_law_wd = variable_classified_per_wd(zeta_law, sdir_avg15min, limits_sectors)

def plots_F_diffusive_per_wind_sectors_all_u_star():
    # We plot dN/dlogd and dM/dlogd for diffusive flux according to friction velocity
    plot_F_diffusive_flux_wind_sectors('Diffusive flux', 'dFn/dlogd (# m⁻²s⁻¹)', u_star_wd, 'u_star_law',
                                       F_diffusive_nb_wd_dlogd[0].dropna(), F_diffusive_nb_wd_dlogd[1].dropna(),
                                       F_diffusive_nb_wd_dlogd[2].dropna(), F_diffusive_nb_wd_dlogd[3].dropna(), diameters,
                                       'log_mean',
                                       path_folder, 'Diff_flux_dN_dlogd_wd')
    plot_F_diffusive_flux_wind_sectors('Diffusive flux', 'dFm/dlogd (μg m⁻²s⁻¹)', u_star_wd, 'u_star_law',
                                       F_diffusive_mass_wd_dlogd[0].dropna(), F_diffusive_mass_wd_dlogd[1].dropna(),
                                       F_diffusive_mass_wd_dlogd[2].dropna(), F_diffusive_mass_wd_dlogd[3].dropna(),
                                       diameters, 'log_mean',
                                       path_folder, 'F_diffusive_dM_dlogd_wd')
#plots_F_diffusive_per_wind_sectors_all_u_star()

def plots_F_diffusive_per_wind_sectors_all_zeta():
    # We plot dN/dlogd and dM/dlogd for diffusive flux according to z/L
    plot_F_diffusive_flux_wind_sectors('Diffusive flux', 'dFn/dlogd (# m⁻²s⁻¹)', zeta_law_wd, 'zeta_law',
                                       F_diffusive_nb_wd_dlogd[0].dropna(), F_diffusive_nb_wd_dlogd[1].dropna(),
                                       F_diffusive_nb_wd_dlogd[2].dropna(), F_diffusive_nb_wd_dlogd[3].dropna(), diameters,
                                       'log_mean',
                                       path_folder, 'Diff_flux_dN_dlogd_wd_zeta')
    plot_F_diffusive_flux_wind_sectors('Diffusive flux', 'dFm/dlogd (μg m⁻²s⁻¹)', zeta_law_wd, 'zeta_law',
                                       F_diffusive_mass_wd_dlogd[0].dropna(), F_diffusive_mass_wd_dlogd[1].dropna(),
                                       F_diffusive_mass_wd_dlogd[2].dropna(), F_diffusive_mass_wd_dlogd[3].dropna(),
                                       diameters, 'log_mean',
                                       path_folder, 'F_diffusive_dM_dlogd__wd_zeta')

#plots_F_diffusive_per_wind_sectors_all_zeta()

# We create intervals of friction velocity
u_star_law['intervals'] = pd.cut(u_star_law.u_star_law,
                                 bins=[0, 0.05, 0.1, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 1]).astype(str)
index_0_005 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.0, 0.05]')[0], 0].index
index_005_01 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.05, 0.1]')[0], 0].index
index_01_015 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.1, 0.15]')[0], 0].index
index_015_02 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.15, 0.2]')[0], 0].index
index_020_025 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.2, 0.25]')[0], 0].index
index_025_030 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.25, 0.3]')[0], 0].index
index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.3, 0.35]')[0], 0].index
index_035_040 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.35, 0.4]')[0], 0].index
index_040_1 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.4, 1.0]')[0], 0].index

#labels_intervals = np.sort(u_star_law.intervals.unique())
#labels_intervals = labels_intervals[0:-1]
labels_intervals=['_(0.0, 0.05]','_(0.05, 0.1]','_(0.1, 0.15]','_(0.15, 0.2]','(0.2, 0.25]','(0.25, 0.3]','(0.3, 0.35]','(0.35, 0.4]','(0.4, 1.0]']

labels_intervals_zeta = np.sort(zeta_law.intervals.unique())
labels_intervals_zeta = labels_intervals_zeta[0:-1]
el0 = np.sort(zeta_law.intervals.unique())[0]
el1 = np.sort(zeta_law.intervals.unique())[1]
el3 = np.sort(zeta_law.intervals.unique())[3]
el4 = np.sort(zeta_law.intervals.unique())[4]
labels_intervals_zeta[0] = el4
labels_intervals_zeta[1] = el3
labels_intervals_zeta[3] = el1
labels_intervals_zeta[4] = el0
#labels_intervals_zeta =['(-6.0, -4.0]', '(-4.0, -2.0]', '(-2.0, -1.0]', '(-1.0, -0.5]', '(-0.5, 0.0]', '(0.0, 0.5]', '(0.5, 1.0]', '(1.0, 2.0]']

# We join in a list of list all the timesteps of all the friction velocity intervals
indexes_timestamps = []
indexes_timestamps.append([index_0_005])
indexes_timestamps.append([index_005_01])
indexes_timestamps.append([index_01_015])
indexes_timestamps.append([index_015_02])
indexes_timestamps.append([index_020_025])
indexes_timestamps.append([index_025_030])
indexes_timestamps.append([index_030_035])
indexes_timestamps.append([index_035_040])
indexes_timestamps.append([index_040_1])

# We create intervals of zeta(z/L)
zeta_law['intervals'] = pd.cut(zeta_law.zeta_law,
                               bins=[-6, -4, -2, -1, -0.5, 0, 0.5, 1, 2]).astype(str)
index_m6_m4 = zeta_law.iloc[np.where(zeta_law.intervals == '(-6.0, -4.0]')[0], 0].index
index_m4_m2 = zeta_law.iloc[np.where(zeta_law.intervals == '(-4.0, -2.0]')[0], 0].index
index_m2_m1 = zeta_law.iloc[np.where(zeta_law.intervals == '(-2.0, -1.0]')[0], 0].index
index_m1_m05 = zeta_law.iloc[np.where(zeta_law.intervals == '(-1.0, -0.5]')[0], 0].index
index_m05_m0 = zeta_law.iloc[np.where(zeta_law.intervals == '(-0.5, 0.0]')[0], 0].index
index_m0_05 = zeta_law.iloc[np.where(zeta_law.intervals == '(0.0, 0.5]')[0], 0].index
index_05_1 = zeta_law.iloc[np.where(zeta_law.intervals == '(0.5, 1.0]')[0], 0].index
index_1_2 = zeta_law.iloc[np.where(zeta_law.intervals == '(1.0, 2.0]')[0], 0].index

# We join in a list of list all the timesteps of all the zeta intervals
indexes_timestamps_zeta = []
indexes_timestamps_zeta.append([index_m6_m4])
indexes_timestamps_zeta.append([index_m4_m2])
indexes_timestamps_zeta.append([index_m2_m1])
indexes_timestamps_zeta.append([index_m1_m05])
indexes_timestamps_zeta.append([index_m05_m0])
indexes_timestamps_zeta.append([index_m0_05])
indexes_timestamps_zeta.append([index_05_1])
indexes_timestamps_zeta.append([index_1_2])

######## F_diffusive per wind direction and per u_star ###########
F_diffusive_nb_wd_u_star, F_diffusive_mass_wd_u_star = psd_per_wind_direction_per_u_star_or_zeta(
    F_diffusive_nb_wd, F_diffusive_mass_wd, indexes_timestamps, limits_sectors)

# F_diffusive_dlogd per wind direction and per u_star
F_diffusive_nb_wd_u_star_dlogd, F_diffusive_mass_wd_u_star_dlogd = psd_per_wind_direction_per_u_star_or_zeta(
    F_diffusive_nb_wd_dlogd, F_diffusive_mass_wd_dlogd, indexes_timestamps, limits_sectors)

# We calculate the mean PSD of diffusive flux per wd and u_star taking into account all values in each bin
F_diffusive_nb_wd_u_star_avg_dlogd_all, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_all = flux_wd_u_star_or_zeta_avg(
    F_diffusive_nb_wd_u_star, dlogd,10, limits_sectors, indexes_timestamps, 'all', only_normalization=False, last_col=True)
F_diffusive_mass_wd_u_star_avg_dlogd_all, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_all = flux_wd_u_star_or_zeta_avg(
    F_diffusive_mass_wd_u_star, dlogd,10, limits_sectors, indexes_timestamps, 'all', only_normalization=False,
    last_col=True)


plot_mean_PSD_flux_per_interval_u_star_all_wind_sectors('F_diffusive per u*', 'Norm. dN/dlogd',
                                                        F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_all, diameters,
                                                        labels_intervals, 'log_mean',
                                                        path_folder, 'F_diff_norm_dn_dlogd_all_val')


plot_mean_PSD_flux_per_interval_u_star_all_wind_sectors('F_diffusive per u*', 'Norm. dM/dlogd',
                                                        F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_all, diameters,
                                                        labels_intervals, 'log_mean',
                                                        path_folder, 'F_diff_norm_dm_dlogd_all_val')


# We calculate the mean PSD of diffusive flux per wd and u_star only taking into account positive values in each bin
F_diffusive_nb_wd_u_star_avg_dlogd_pos, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_pos = flux_wd_u_star_or_zeta_avg(
    F_diffusive_nb_wd_u_star, dlogd, 10, limits_sectors, indexes_timestamps, 'positive', only_normalization=False,
    last_col=True)
F_diffusive_mass_wd_u_star_avg_dlogd_pos,F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_pos = flux_wd_u_star_or_zeta_avg(
    F_diffusive_mass_wd_u_star, dlogd,10, limits_sectors, indexes_timestamps, 'positive', only_normalization=False,
    last_col=True)

plot_mean_PSD_flux_per_interval_u_star_all_wind_sectors('F_diffusive per u*', 'Norm. dN/dlogd',
                                                        F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_pos, diameters,
                                                        labels_intervals, 'log_mean',
                                                        path_folder, 'F_diff_norm_dn_dlogd_pos_val')


plot_mean_PSD_flux_per_interval_u_star_all_wind_sectors('F_diffusive per u*', 'Norm. dM/dlogd',
                                                        F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_pos, diameters,
                                                        labels_intervals, 'log_mean',
                                                        path_folder, 'F_diff_norm_dm_dlogd_pos_val')



# We calculate the mean PSD of diffusive flux per wd and u_star only taking into account negative values in each bin
F_diffusive_nb_wd_u_star_avg_dlogd_neg, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_neg = flux_wd_u_star_or_zeta_avg(
    F_diffusive_nb_wd_u_star, dlogd,10, limits_sectors, indexes_timestamps, 'negative', only_normalization=False,
    last_col=True)
F_diffusive_mass_wd_u_star_avg_dlogd_neg,F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_neg = flux_wd_u_star_or_zeta_avg(
    F_diffusive_mass_wd_u_star, dlogd,10, limits_sectors, indexes_timestamps, 'negative', only_normalization=False,
    last_col=True)

plot_mean_PSD_flux_per_interval_u_star_all_wind_sectors('F_diffusive per u*', 'Norm. dN/dlogd',
                                                        F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_neg, diameters,
                                                        labels_intervals, 'log_mean',
                                                        path_folder, 'F_diff_norm_dn_dlogd_neg_val')


plot_mean_PSD_flux_per_interval_u_star_all_wind_sectors('F_diffusive per u*', 'Norm. dM/dlogd',
                                                        F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_neg, diameters,
                                                        labels_intervals, 'log_mean',
                                                        path_folder, 'F_diff_norm_dm_dlogd_neg_val')



############ F_diffusive per wind direction, per u_star and per zeta ###############
F_diffusive_nb_wd_u_star_zeta, F_diffusive_mass_wd_u_star_zeta=psd_per_wind_direction_per_u_star_per_zeta(F_diffusive_nb_wd_u_star, F_diffusive_mass_wd_u_star,
                                              indexes_timestamps_zeta, limits_sectors,indexes_timestamps)

# We calculate the mean PSD of diffusive flux per wd per u_star per zeta only taking into account positive values in each bin
F_diffusive_nb_wd_u_star_zeta_avg_dlogd_pos, F_diffusive_nb_wd_u_star_zeta_avg_dlogd_norm_lim_pos=flux_wd_u_star_zeta_avg(F_diffusive_nb_wd_u_star_zeta,dlogd,10,indexes_timestamps_zeta, limits_sectors,
                            indexes_timestamps,'positive')

plot_mean_PSD_flux_per_interval_u_star_per_zeta_all_wind_sectors('F_diffusive for u* between (0.2-0.25]m/s', 'dN/dlogd (# m⁻²s⁻¹)',
                                                        F_diffusive_nb_wd_u_star_zeta_avg_dlogd_pos, diameters,
                                                        4,labels_intervals_zeta, 'log_mean',True,
                                                        path_folder, 'F_diff_dn_dlogd_pos_val_zeta')

plot_mean_PSD_flux_per_interval_u_star_per_zeta_all_wind_sectors('F_diffusive for u* between (0.2-0.25]m/s', 'Norm. dN/dlogd',
                                                        F_diffusive_nb_wd_u_star_zeta_avg_dlogd_norm_lim_pos, diameters,
                                                        4,labels_intervals_zeta, 'log_mean',True,
                                                        path_folder, 'F_diff_norm_dn_dlogd_neg_val')




######### F_diffusive per wind direction and per zeta  ##############
F_diffusive_nb_wd_zeta, F_diffusive_mass_wd_zeta = psd_per_wind_direction_per_u_star_or_zeta(
    F_diffusive_nb_wd, F_diffusive_mass_wd, indexes_timestamps_zeta, limits_sectors)

F_diffusive_nb_wd_zeta_dlogd, F_diffusive_mass_wd_zeta_dlogd = psd_per_wind_direction_per_u_star_or_zeta(
    F_diffusive_nb_wd_dlogd, F_diffusive_mass_wd_dlogd, indexes_timestamps_zeta, limits_sectors)

# We calculate the mean PSD of diffusive flux per wd and zeta only taking into account positive values in each bin
F_diffusive_nb_wd_zeta_avg_dlogd_pos, F_diffusive_nb_wd_zeta_avg_dlogd_norm_lim_pos = flux_wd_u_star_or_zeta_avg(
    F_diffusive_nb_wd_zeta, dlogd, 10, limits_sectors, indexes_timestamps_zeta, 'positive', only_normalization=False,
    last_col=True)

F_diffusive_mass_wd_zeta_avg_dlogd_pos,F_diffusive_mass_wd_zeta_avg_dlogd_norm_lim_pos = flux_wd_u_star_or_zeta_avg(
    F_diffusive_mass_wd_zeta, dlogd,10, limits_sectors, indexes_timestamps_zeta, 'positive', only_normalization=False,
    last_col=True)

plot_mean_PSD_flux_per_interval_u_star_all_wind_sectors('F_diffusive per zeta', 'dN/dlogd (# m⁻²s⁻¹)',
                                                        F_diffusive_nb_wd_zeta_avg_dlogd_pos, diameters,
                                                        labels_intervals_zeta, 'log_mean',
                                                        path_folder, 'F_diff_DN_dlogd_upper_fidas_wd_zeta_mean')

plot_mean_PSD_flux_per_interval_u_star_all_wind_sectors('F_diffusive per zeta', 'Norm. dM/dlogd',
                                                        F_diffusive_mass_wd_zeta_avg_dlogd_norm_lim_pos, diameters,
                                                        labels_intervals_zeta, 'log_mean',
                                                        path_folder, 'F_diff_norm_dm_dlogd_pos_val')





plot_F_diffusive_flux_wind_sectors('Diffusive flux', 'dFn/dlogd (# m⁻²s⁻¹)', u_star_wd, 'u_star_law',
                                   F_diffusive_nb_wd_dlogd[0].dropna(), F_diffusive_nb_wd_dlogd[1].dropna(),
                                   F_diffusive_nb_wd_dlogd[2].dropna(), F_diffusive_nb_wd_dlogd[3].dropna(), diameters,
                                   'log_mean',
                                   path_folder, 'Diff_flux_dN_dlogd_wd')
plot_F_diffusive_flux_wind_sectors('Diffusive flux', 'dFm/dlogd (μg m⁻²s⁻¹)', u_star_wd, 'u_star_law',
                                   F_diffusive_mass_wd_dlogd[0].dropna(), F_diffusive_mass_wd_dlogd[1].dropna(),
                                   F_diffusive_mass_wd_dlogd[2].dropna(), F_diffusive_mass_wd_dlogd[3].dropna(),
                                   diameters, 'log_mean',
                                   path_folder, 'F_diffusive_dM_dlogd_wd')







plot_mean_PSD_flux_per_interval_u_star_all_wind_sectors('F_diffusive per u*', 'dN/dlogd (# m⁻²s⁻¹)',
                                                        F_diffusive_nb_wd_u_star_avg_dlogd_all, diameters,
                                                        labels_intervals, 'log_mean',
                                                        path_folder, 'F_diff_DN_dlogd_upper_fidas_wd_zeta_mean')

plot_mean_PSD_flux_per_interval_u_star_all_wind_sectors('F_diffusive per u*', 'dN/dlogd (# m⁻²s⁻¹)',
                                                        F_diffusive_nb_wd_u_star_avg_dlogd_pos, diameters,
                                                        labels_intervals, 'log_mean',
                                                        path_folder, 'F_diff_DN_dlogd_upper_fidas_wd_zeta_mean')

plot_mean_PSD_flux_per_interval_u_star_all_wind_sectors('F_diffusive per u*', 'dN/dlogd (# m⁻²s⁻¹)',
                                                        F_diffusive_nb_wd_u_star_avg_dlogd_neg, diameters,
                                                        labels_intervals, 'log_mean',
                                                        path_folder, 'F_diff_neg_DN_dlogd_upper_fidas_wd_zeta_mean')

plot_F_diffusive_flux_wind_sectors('Diffusive flux', 'dFn/dlogd (# m⁻²s⁻¹)', u_star_wd, 'u_star_law',
                                   F_diffusive_nb_wd_dlogd[0].dropna(), F_diffusive_nb_wd_dlogd[1].dropna(),
                                   F_diffusive_nb_wd_dlogd[2].dropna(), F_diffusive_nb_wd_dlogd[3].dropna(), diameters,
                                   'log_mean',
                                   path_folder, 'Diff_flux_dN_dlogd_wd')

plot_F_diffusive_flux_wind_sectors('Diffusive flux', 'dFn/dlogd (# m⁻²s⁻¹)', zeta_law_wd, 'zeta_law',
                                   F_diffusive_nb_wd_dlogd[0].dropna(), F_diffusive_nb_wd_dlogd[1].dropna(),
                                   F_diffusive_nb_wd_dlogd[2].dropna(), F_diffusive_nb_wd_dlogd[3].dropna(), diameters,
                                   'log_mean',
                                   path_folder, 'Diff_flux_dN_dlogd_wd')

for i in range(len(indexes_timestamps)):
    plot_F_diffusive_flux_wind_sectors('Diffusive flux', 'dFn/dlogd (# m⁻²s⁻¹)', u_star_wd, 'u_star_law',
                                       F_diffusive_nb_wd_u_star_dlogd[0][i].dropna(),
                                       F_diffusive_nb_wd_u_star_dlogd[1][i].dropna(),
                                       F_diffusive_nb_wd_u_star_dlogd[2][i].dropna(),
                                       F_diffusive_nb_wd_u_star_dlogd[3][i].dropna(), diameters, 'log_mean',
                                       path_folder, 'Diff_flux_dN_dlogd_wd')

# F_diffusive per wind direction and per zeta


F_diffusive_nb_wd_zeta, F_diffusive_mass_wd_zeta = psd_per_wind_direction_per_u_star_or_zeta(
    F_diffusive_nb_wd, F_diffusive_mass_wd, indexes_timestamps_zeta, limits_sectors)

F_diffusive_nb_wd_zeta_dlogd, F_diffusive_mass_wd_zeta_dlogd = psd_per_wind_direction_per_u_star_or_zeta(
    F_diffusive_nb_wd_dlogd, F_diffusive_mass_wd_dlogd, indexes_timestamps_zeta, limits_sectors)












#####DRAFT del paper

def plot_PSD_per_wind_sectors_per_stability_for_specific_friction_vel_int(title, lab, var_colorbar, name_var_colorbar,
                                                                          dust_fluxes_above_threshold_avg_dlogd0,
                                                                          dust_fluxes_above_threshold_avg_dlogd1,
                                                                          dust_fluxes_above_threshold_avg_dlogd2,
                                                                          dust_fluxes_above_threshold_avg_dlogd3,
                                                                          diameters, type_mean_diam,
                                                                          path_folder, name):
    # type_mean_diam=='mean' or type_mean_diam=='log_mean'
    # If we choose mean this means we use the intermediate value between the two ends of each size interval
    # if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
            np.log(diameters.diam_max) - np.log(diameters.diam_min))

    # lab='dN/dlogd (# m⁻³)' or 'Norm. dN/dlogd' or 'dM/dlogd (μgm⁻³)' or 'Norm. dM/dlogd'
    # var_colorbar: list of lists containing the variable that we want to represent in the colorbar already splitted per wind sectors
    # E.g: u_star_wd or zeta_law_wd
    # name_var_colorbar: name of the specific variable in which we are interested. E.g: u_star_law, zeta_law

    if lab == 'dFn/dlogd (# m⁻²s⁻¹)':
        ymin = 10 ** 2
        ymax = 1 * 10 ** 8
    # elif lab=='Norm. dN/dlogd':
    #    ymin=1 * 10 ** (-4)
    #    ymax= 3
    elif lab == 'dFm/dlogd (μg m⁻²s⁻¹)':
        ymin = 1 * 10 ** (-5)
        ymax = 5 * 10 ** (3)
    # elif lab=='Norm. dM/dlogd':
    #    ymin=4 * 10 ** (-7)
    #    ymax=10

    if name_var_colorbar == 'zeta_law':
        color_cmap = 'Paired'
    else:
        color_cmap = 'jet'

    if type_mean_diam == 'log_mean':
        diameters.diam_mean = mean_log_diam
    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,
                                                  gridspec_kw={'hspace': 0.07})

    segs = np.zeros(
        (dust_fluxes_above_threshold_avg_dlogd0.shape[0], dust_fluxes_above_threshold_avg_dlogd0.shape[1], 2))
    segs[:, :, 1] = dust_fluxes_above_threshold_avg_dlogd0
    segs[:, :, 0] = diameters.diam_mean

    ax1.set_xlim(0.18, 18)
    ax1.set_ylim(ymin, ymax)
    # ax1.set_ylim((np.array(dust_fluxes_above_threshold_avg_dlogd)).min(),
    #            (np.array(dust_fluxes_above_threshold_avg_dlogd)).max())
    line_segments = LineCollection(segs, cmap=color_cmap, linestyle='dotted')
    u_star = var_colorbar[0].loc[dust_fluxes_above_threshold_avg_dlogd0.index]
    line_segments.set_array(np.asarray(u_star[name_var_colorbar]))
    ax1.add_collection(line_segments)
    ax1.set_ylabel(lab, fontsize=16)
    # ax1.set_ylabel('dN/dlogd (# m⁻³)', fontsize=16)
    # ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    # axcb = fig.colorbar(line_segments)
    # axcb.set_label('Line Number')
    # plt.show()
    # Adding the colorbar
    cbaxes = fig2.add_axes([0.15, 0.91, 0.72, 0.01])
    axcb = fig2.colorbar(line_segments, cax=cbaxes, orientation='horizontal')
    if name_var_colorbar == 'zeta_law':
        axcb.mappable.set_clim(-6, 2)
        axcb.set_label('z/L', fontsize=16, labelpad=-40)
    else:
        axcb.mappable.set_clim(0, 0.6)
        axcb.set_label('u* (m/s)', fontsize=16, labelpad=-40)

    segs = np.zeros(
        (dust_fluxes_above_threshold_avg_dlogd1.shape[0], dust_fluxes_above_threshold_avg_dlogd1.shape[1], 2))
    segs[:, :, 1] = dust_fluxes_above_threshold_avg_dlogd1
    segs[:, :, 0] = diameters.diam_mean
    ax2.set_xlim(0.18, 18)
    # ax2.set_ylim((np.array(dust_fluxes_above_threshold_avg_dlogd_norm)).min(),
    #            (np.array(dust_fluxes_above_threshold_avg_dlogd_norm)).max())
    line_segments = LineCollection(segs, cmap=color_cmap, linestyle='dotted')
    u_star = var_colorbar[1].loc[dust_fluxes_above_threshold_avg_dlogd1.index]
    line_segments.set_array(np.asarray(u_star[name_var_colorbar]))
    ax2.add_collection(line_segments)
    ax2.set_ylabel(lab, fontsize=16)
    ax2.set_ylim(bottom=ymin, top=ymax)
    # ax2.set_ylim(bottom=2 * 10 ** (-6), top=0.2)
    # ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    # Adding the colorbar
    cbaxes = fig2.add_axes([0.15, 0.91, 0.72, 0.01])
    axcb = fig2.colorbar(line_segments, cax=cbaxes, orientation='horizontal')
    if name_var_colorbar == 'zeta_law':
        axcb.mappable.set_clim(-6, 2)
        axcb.set_label('z/L', fontsize=16, labelpad=-40)
    else:
        axcb.mappable.set_clim(0, 0.6)
        axcb.set_label('u* (m/s)', fontsize=16, labelpad=-40)

    segs = np.zeros(
        (dust_fluxes_above_threshold_avg_dlogd2.shape[0], dust_fluxes_above_threshold_avg_dlogd2.shape[1], 2))
    segs[:, :, 1] = dust_fluxes_above_threshold_avg_dlogd2
    segs[:, :, 0] = diameters.diam_mean
    ax3.set_xlim(0.18, 18)
    # ax3.set_ylim((np.array(dust_fluxes_mass_above_threshold_avg_dlogd)).min(),
    #            (np.array(dust_fluxes_mass_above_threshold_avg_dlogd)).max())
    line_segments = LineCollection(segs, cmap=color_cmap, linestyle='dotted')
    u_star = var_colorbar[2].loc[dust_fluxes_above_threshold_avg_dlogd2.index]
    line_segments.set_array(np.asarray(u_star[name_var_colorbar]))
    ax3.add_collection(line_segments)
    ax3.set_ylabel(lab, fontsize=16)
    ax3.set_ylim(bottom=ymin, top=ymax)
    # ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.set_xscale('log')
    ax3.set_yscale('log')
    # Adding the colorbar
    cbaxes = fig2.add_axes([0.15, 0.91, 0.72, 0.01])
    axcb = fig2.colorbar(line_segments, cax=cbaxes, orientation='horizontal')
    if name_var_colorbar == 'zeta_law':
        axcb.mappable.set_clim(-6, 2)
        axcb.set_label('z/L', fontsize=16, labelpad=-40)
    else:
        axcb.mappable.set_clim(0, 0.6)
        axcb.set_label('u* (m/s)', fontsize=16, labelpad=-40)

    segs = np.zeros(
        (dust_fluxes_above_threshold_avg_dlogd3.shape[0], dust_fluxes_above_threshold_avg_dlogd3.shape[1], 2))
    segs[:, :, 1] = dust_fluxes_above_threshold_avg_dlogd3
    segs[:, :, 0] = diameters.diam_mean
    ax4.set_xlim(0.18, 18)
    ax4.set_ylim(ymin, ymax)
    # ax4.set_ylim((np.array(dust_fluxes_mass_above_threshold_avg_dlogd_norm)).min(),
    #            (np.array(dust_fluxes_mass_above_threshold_avg_dlogd_norm)).max())
    line_segments = LineCollection(segs, cmap=color_cmap, linestyle='dotted')
    u_star = var_colorbar[3].loc[dust_fluxes_above_threshold_avg_dlogd3.index]
    line_segments.set_array(np.asarray(u_star[name_var_colorbar]))
    ax4.add_collection(line_segments)
    ax4.set_ylabel(lab, fontsize=16)
    # ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax4.grid(b=True, which='major', color='k', linestyle='-')
    ax4.grid(b=True, which='minor', color='grey', linestyle='--')
    ax4.yaxis.set_minor_locator(AutoMinorLocator())
    ax4.set_xscale('log')
    ax4.set_yscale('log')

    # Adding the colorbar
    cbaxes = fig2.add_axes([0.15, 0.91, 0.72, 0.01])
    axcb = fig2.colorbar(line_segments, cax=cbaxes, orientation='horizontal')
    if name_var_colorbar == 'zeta_law':
        axcb.mappable.set_clim(-6, 2)
        axcb.set_label('z/L', fontsize=16, labelpad=-40)
    else:
        axcb.mappable.set_clim(0, 0.6)
        axcb.set_label('u* (m/s)', fontsize=16, labelpad=-40)

    # name = '/PSD_dust_fluxes.png'
    fig2.suptitle(title, fontsize=16)
    fig2.set_size_inches(16, 10)
    fig2.savefig(path_folder + name)


# Zeta_law per wind direction per friction velocity
zeta_law_wd = variable_classified_per_wd(zeta_law, sdir_avg15min, limits_sectors)
zeta_law_wd_u_star = variable_classified_per_wd_per_interval_ustar(zeta_law_wd, limits_sectors, indexes_timestamps)


def plots_F_diffusive_per_wind_sectors_all_zeta():
    for i in range(4, len(F_diffusive_nb_wd_u_star_dlogd[0])):
    # We plot dN/dlogd and dM/dlogd for diffusive flux according to z/L
    plot_F_diffusive_flux_wind_sectors('Diffusive flux', 'dFn/dlogd (# m⁻²s⁻¹)', zeta_law_wd_u_star, 'zeta_law',
                                       F_diffusive_nb_wd_u_star_dlogd[0][i].dropna(),
                                       F_diffusive_nb_wd_u_star_dlogd[1][i].dropna(),
                                       F_diffusive_nb_wd_u_star_dlogd[2][i].dropna(),
                                       F_diffusive_nb_wd_u_star_dlogd[3][i].dropna(),
                                       diameters,
                                       'log_mean',
                                       path_folder, 'Diff_flux_dN_dlogd_wd_zeta')
    plot_F_diffusive_flux_wind_sectors('Diffusive flux', 'dFm/dlogd (μg m⁻²s⁻¹)', zeta_law_wd, 'zeta_law',
                                       F_diffusive_mass_wd_dlogd[0].dropna(), F_diffusive_mass_wd_dlogd[1].dropna(),
                                       F_diffusive_mass_wd_dlogd[2].dropna(), F_diffusive_mass_wd_dlogd[3].dropna(),
                                       diameters, 'log_mean',
                                       path_folder, 'F_diffusive_dM_dlogd__wd_zeta')


def PSD_per_friction_vel_per_stability(diameters, zeta_law, F_diffusive_nb_wd_u_star, F_diffusive_nb_wd_u_star_dlog,
                                       F_diffusive_mass_wd_u_star, F_diffusive_mass_wd_u_star_dlog, path_folder):
    F_diffusive_mass_wd_u_star_dlogd = copy.deepcopy(F_diffusive_mass_wd_u_star_dlog)
    F_diffusive_nb_wd_u_star_dlogd = copy.deepcopy(F_diffusive_nb_wd_u_star_dlog)

    # We remove the diffusive_flux values in which total net diffusive flux in mass or number is negative
    for i in range(len(F_diffusive_mass_wd_u_star_dlogd)):
        for j in range(len(F_diffusive_mass_wd_u_star_dlogd[i])):
            F_diffusive_mass_wd_u_star_dlogd[i][j].iloc[(np.where(F_diffusive_nb_wd_u_star[i][j].Cn < 0))[0]] = np.nan
            F_diffusive_nb_wd_u_star_dlogd[i][j].iloc[
                (np.where(F_diffusive_mass_wd_u_star[i][j].Cn_mass < 0))[0]] = np.nan
            F_diffusive_mass_wd_u_star_dlogd[i][j].iloc[
                (np.where(F_diffusive_mass_wd_u_star[i][j].Cn_mass < 0))[0]] = np.nan
            F_diffusive_nb_wd_u_star_dlogd[i][j].iloc[(np.where(F_diffusive_nb_wd_u_star[i][j].Cn < 0))[0]] = np.nan

    fig2, axs = plt.subplots(nrows=2, ncols=2, sharex=False, sharey=False, gridspec_kw={'hspace': 0.19})
    # We plot diffusive flux in microg/m²s versus u_star_law

    for i in range(len(F_diffusive_mass_wd_u_star_dlogd)):
        for j in range(4, len(F_diffusive_mass_wd_u_star_dlogd[i])):
            axs[i].plot(diameters.diam_mean, F_diffusive_mass_wd_u_star_dlogd[i][j].iloc[j, :], '.-',
                        markersize=4, color=colors_lab[j])

    # Top subplots
    for i in range(0, 4):
        ax1 = all_axes[i]
        for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd[i].shape[0]):
            if title == 'Diffusive flux':
                if j == 0 or j == 1 or j == 2 or j == 3:
                    continue
                else:
                    ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], '.-',
                             markersize=4, color=colors_lab[j - 4])
            if title == 'Upper fidas' or title == 'Lower fidas':
                ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], '.-',
                         markersize=4, color=colors_lab[j])

        ax1.axvline(x=mean_log_diam[3], color='darkred', linestyle='dashed', linewidth=4)
        ax1.axvline(x=mean_log_diam[10], color='darkblue', linestyle='dashed', linewidth=4)
        ax1.set_ylabel(lab_var_top, fontsize=20)
        ax1.set_ylim(ymin_top, ymax_top)
        ax1.set_xlim(0.18, 18)
        plt.rc('ytick', labelsize=18)
        plt.rc('xtick', labelsize=18)
        ax1.grid(b=True, which='major', color='k', linestyle='-')
        ax1.grid(b=True, which='minor', color='grey', linestyle='--')
        ax1.yaxis.set_minor_locator(AutoMinorLocator())
        ax1.set_xscale('log')
        ax1.set_yscale('log')
        ax1.title.set_text(titles_subplots[i])
        if i == 3 or i == 2:
            ax1.set_xlabel('Mean diameter', fontsize=20)
        if i == 3:
            ax1.legend(labels_u_star_intervals, title='Friction velocity (m/s)', title_fontsize=16, framealpha=1,
                       frameon=True, fontsize=16, markerscale=4,
                       handletextpad=0.1, loc='best', ncol=2)

    ax1.grid()
    a = np.array([[-6, -1, -0.5, -0.08, -0.04, -0.03, -0.02, -0.01, 0, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.5, 1, 2]])
    norm = matplotlib.colors.BoundaryNorm(a[0], len(a[0]) - 1)
    sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=zeta_law.zeta_law, cmap='tab20b', norm=norm,
                     s=15, alpha=0.7)
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.set_ylabel('Diffusive flux (μgm⁻²s⁻¹)', fontsize=15)
    ax1.set_xlabel('u* (ms⁻¹)', fontsize=15)
    ax1.set_ylim(8 * 10 ** (-4), 5 * 10 ** 3)
    ax1.set_xlim(0.01, 1)

    # We plot diffusive flux in microg/m²s versus u_star_law
    ax2.grid()
    a = np.array([[-6, -1, -0.5, -0.08, -0.04, -0.03, -0.02, -0.01, 0, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.5, 1, 2]])
    norm = matplotlib.colors.BoundaryNorm(a[0], len(a[0]) - 1)
    sc = ax2.scatter(u_star_law.u_star_law, Q_avg15min.Q_santri4_bf, c=zeta_law.zeta_law, cmap='tab20b', norm=norm,
                     s=15, alpha=0.7)
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_ylabel('Saltation flux (kgm⁻¹s⁻¹)', fontsize=15)
    ax2.set_xlabel('u* (ms⁻¹)', fontsize=15)
    ax2.set_ylim(1 * 10 ** (-7), 10 ** 0)
    ax2.set_xlim(0.01, 1)

    ax3.grid()
    a = np.array([[-6, -1, -0.5, -0.08, -0.04, -0.03, -0.02, -0.01, 0, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.5, 1, 2]])
    norm = matplotlib.colors.BoundaryNorm(a[0], len(a[0]) - 1)
    sc = ax3.scatter(u_star_law.u_star_law, sandblasting_eff, c=zeta_law.zeta_law, cmap='tab20b', norm=norm,
                     s=15, alpha=0.7)
    ax3.set_xscale('log')
    ax3.set_yscale('log')
    ax3.set_ylim(10 ** (-8), 10 ** (-2))
    ax3.set_xlim(0.01, 1)
    ax3.set_ylabel('F/Q (m⁻¹)', fontsize=15)
    ax3.set_xlabel('u* (ms⁻¹)', fontsize=15)

    ax4.grid()
    sc = plt.scatter(Q_avg15min.Q_santri4_bf, sandblasting_eff, c=zeta_law.zeta_law, cmap='tab20b', norm=norm,
                     s=15, alpha=0.7)
    ax4.set_xscale('log')
    ax4.set_yscale('log')
    ax4.set_ylim(10 ** (-8), 10 ** (-2))
    ax4.set_xlim(10 ** (-7), 10 ** (0))
    ax4.set_ylabel('F/Q (m⁻¹)', fontsize=15)
    ax4.set_xlabel('Q(kgm⁻¹s⁻1)', fontsize=15)

    # Adding the colorbar
    cbaxes = fig2.add_axes([0.15, 0.91, 0.72, 0.01])
    axcb = fig2.colorbar(sc, cax=cbaxes, orientation='horizontal')
    axcb.mappable.set_clim(-6, 2)
    axcb.set_label('z/L', fontsize=16, labelpad=-40)

    fig2.tight_layout()
    fig2.set_size_inches(12, 10)
    name = '/diff_salt_sand_vs_fric_zeta.png'
    fig2.savefig(path_folder + name, bbox_inches='tight')
