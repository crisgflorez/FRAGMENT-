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
from calculations_PSD import psd_wd_u_star_zeta_avg,psd_per_wind_direction_per_u_star_per_zeta,psd_wd_u_star_or_zeta_avg,variable_classified_per_wd_per_interval_ustar,psd_per_wind_direction_per_u_star_or_zeta,variable_classified_per_wd,psd_classified_per_interval_ustar,psd_classified_per_wd,PSD_in_mass, PSD_mean,PSD_median,PSD_P10,PSD_P90, PSD_in_volume,vol_weighted_diameter,nb_weighted_diameter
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

##For some applications we want to limit the interval to 0.20 to 17.78microns
#limit_int=True
##For some applications we want to reduce the number of intervals, aggregation by two intervals
#aggreg_int=False
##For some applications we want to use the original PSD of fidas 2 instead of the corrected values by intercomparison
#corrected_val=False
#friction_vel='law'

def fidas_whole_campaign(limit_int,aggreg_int,corrected_val,friction_vel):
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


    #We open netcdf files of PSD from fidas1_upper and fidas2_lower
    #PSD are in particles/cm³
    #Specify the path of the file that you want to open
    if corrected_val==True:
        path_lower= ['/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190903_111500_corrected.nc', '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190907_111500_corrected.nc']
    else:
        path_lower= ['/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190903_111500.nc', '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190907_111500.nc']

    path_upper= ['/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190903_111500.nc', '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190907_111500.nc']
    psd_dataframe_upper = pd.DataFrame()
    psd_dataframe_lower = pd.DataFrame()

    #We open and combine both files (from 3rd to 7th Sept and from 7th Sept to 1st Oct)
    for i in range(len(path_lower)):
        ### We open all the netcdf files of the campaign and save each one in one element of a list (array of arrays)
        psd_dataframe_upper_aux, diameters = open_psd_level2_netcdf(path_upper[i])
        psd_dataframe_lower_aux, diameters = open_psd_level2_netcdf(path_lower[i])
        psd_dataframe_upper = psd_dataframe_upper.append(psd_dataframe_upper_aux)
        psd_dataframe_lower = psd_dataframe_lower.append(psd_dataframe_lower_aux)

    del psd_dataframe_upper_aux, psd_dataframe_lower_aux
    #We fill the gaps between files with nans
    psd_dataframe_upper = psd_dataframe_upper.reindex(pd.date_range(start=psd_dataframe_upper.index[0], end=psd_dataframe_upper.index[-1], freq='15min'))
    psd_dataframe_lower = psd_dataframe_lower.reindex(pd.date_range(start=psd_dataframe_lower.index[0], end=psd_dataframe_lower.index[-1], freq='15min'))

    #We replace -9999 values by nans
    psd_dataframe_upper = psd_dataframe_upper.replace(-9999, np.nan)
    psd_dataframe_lower = psd_dataframe_lower.replace(-9999, np.nan)

    ##For some applications we want to limit the interval to 0.20 to 17.78microns
    if limit_int==True:
        psd_dataframe_upper=psd_dataframe_upper.iloc[:,10:72]
        psd_dataframe_upper = psd_dataframe_upper.T.reset_index(drop=True).T
        psd_dataframe_lower=psd_dataframe_lower.iloc[:,10:72]
        psd_dataframe_lower = psd_dataframe_lower.T.reset_index(drop=True).T
        diameters = diameters[10:72].reset_index(drop=True)

    ###We aggregate by two the intervals
    def aggregation_intervals(psd_dataframe_upper,psd_dataframe_lower,diameters):
        psd_dataframe_upper_aggregate = pd.DataFrame()
        psd_dataframe_lower_aggregate = pd.DataFrame()
        diameters_aggregate_min = []
        diameters_aggregate_max = []
        for idx,i in enumerate(range(0,psd_dataframe_upper.shape[1],2)):
            psd_dataframe_upper_aggregate[idx]=(psd_dataframe_upper.iloc[:,i:i+2]).sum(axis=1, min_count=2)
            psd_dataframe_lower_aggregate[idx]=(psd_dataframe_lower.iloc[:,i:i+2]).sum(axis=1, min_count=2)
            diameters_aggregate_min.append(diameters.iloc[i,0])
            diameters_aggregate_max.append(diameters.iloc[i+1,2])

        diameters = pd.DataFrame({'diam_min': diameters_aggregate_min, 'diam_max': diameters_aggregate_max})
        # We calculate mean_diameter for each interval
        diameters['diam_mean']= diameters.diam_min+((diameters.diam_max - diameters.diam_min) / 2)
        return psd_dataframe_upper_aggregate,psd_dataframe_lower_aggregate,diameters

    if aggreg_int==True:
        psd_dataframe_upper,psd_dataframe_lower,diameters=aggregation_intervals(psd_dataframe_upper,psd_dataframe_lower,diameters)

    #We transform psd from number to mass in micrograms/m³
    psd_dataframe_upper['Cn'] = psd_dataframe_upper.iloc[:, 0:(psd_dataframe_upper.shape[1])].sum(axis=1,min_count=1)
    psd_dataframe_upper_mass = PSD_in_mass(psd_dataframe_upper, diameters,'log_mean')
    psd_dataframe_upper=psd_dataframe_upper*pow(10, 6)#we transform Particles/cm³ to Particles/m³

    psd_dataframe_lower['Cn'] = psd_dataframe_lower.iloc[:, 0:(psd_dataframe_lower.shape[1])].sum(axis=1,min_count=1)
    psd_dataframe_lower_mass = PSD_in_mass(psd_dataframe_lower, diameters,'log_mean')
    psd_dataframe_lower=psd_dataframe_lower*pow(10, 6)#we transform Particles/cm³ to Particles/m³

    ###We load friction velocity data
    #Specify the path of the file that you want to open
    if friction_vel=='law':
        path_u='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/u_star_law.nc'
    else:
        path_u = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/u_star_1m_ec.nc'

    u_star_law = open_friction_vel_netcdf(path_u)
    u_star_law = u_star_law.rename(columns={'u_star_1m_ec': 'u_star_law'})

    ###We load z/L data
    path_zeta_law = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/zeta_law.nc'
    zeta_law = open_friction_vel_netcdf(path_zeta_law)

    path_zeta_ec = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/zeta_ec.nc'
    zeta_ec = open_friction_vel_netcdf(path_zeta_ec)

    ###We load heat flux calculated through law of the wall method
    path_hfx_law = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/hfx_law.nc'
    hfx_law = (open_friction_vel_netcdf(path_hfx_law))


    #We select only the periods where we have fidas data
    u_star_law = u_star_law.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]
    wspd_avg15min = wspd_avg15min.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]
    sdir_avg15min = sdir_avg15min.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]
    zeta_law = zeta_law.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]
    zeta_ec = zeta_ec.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]
    hfx_law = hfx_law.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]

    #We replace -9999 values by nans
    u_star_law = u_star_law.replace(-9999, np.nan)
    zeta_law = zeta_law.replace(-9999, np.nan)
    zeta_ec = zeta_ec.replace(-9999, np.nan)
    hfx_law = hfx_law.replace(-9999, np.nan)


    #We calculate hourly and two hourly averages
    def psd_avg(psd_dataframe_lower, psd_dataframe_lower_mass,last_col):
        ######If psd_dataframe_lower, psd_dataframe_lower_mass contain a column with the total amount 'Cn' or 'Cn_mass' we remove them
        if last_col == True:
            psd_dataframe_lower=psd_dataframe_lower.iloc[:,0:(psd_dataframe_lower.shape[1]-1)]
            psd_dataframe_lower_mass = psd_dataframe_lower_mass.iloc[:, 0:(psd_dataframe_lower_mass.shape[1] - 1)]

        psd_lower_avg60min = psd_dataframe_lower.resample('3600s', closed='right',label='right', base=0).mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
        psd_lower_avg60min['Cn'] = psd_lower_avg60min.iloc[:,0:(psd_lower_avg60min.shape[1])].sum(axis=1,min_count=0)
        psd_lower_avg120min = psd_dataframe_lower.resample('7200s', closed='right',label='right', base=0).mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
        psd_lower_avg120min['Cn'] = psd_lower_avg120min.iloc[:, 0:(psd_lower_avg120min.shape[1])].sum(axis=1,min_count=0)
        psd_lower_mass_avg60min = psd_dataframe_lower_mass.resample('3600s', closed='right',label='right', base=0).mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
        psd_lower_mass_avg60min['Cn_mass'] = psd_lower_mass_avg60min.iloc[:, 0:(psd_lower_mass_avg60min.shape[1])].sum(axis=1,min_count=0)
        psd_lower_mass_avg120min = psd_dataframe_lower_mass.resample('7200s', closed='right',label='right', base=0).mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
        psd_lower_mass_avg120min['Cn_mass'] = psd_lower_mass_avg120min.iloc[:, 0:(psd_lower_mass_avg120min.shape[1])].sum(axis=1,min_count=0)
        return psd_lower_avg60min, psd_lower_avg120min, psd_lower_mass_avg60min, psd_lower_mass_avg120min

    psd_dataframe_lower_avg60min, psd_dataframe_lower_avg120min, psd_dataframe_lower_mass_avg60min, psd_dataframe_lower_mass_avg120min = psd_avg(psd_dataframe_lower, psd_dataframe_lower_mass,last_col=True)
    psd_dataframe_upper_avg60min, psd_dataframe_upper_avg120min, psd_dataframe_upper_mass_avg60min, psd_dataframe_upper_mass_avg120min = psd_avg(psd_dataframe_upper, psd_dataframe_upper_mass,last_col=True)

    def psd_relative(psd_dataframe_lower, psd_dataframe_lower_mass):
        # psd_dataframe_lower must contain a column called "Cn" with the total amount of particles
        # psd_dataframe_lower_mass must contain a column called "Cn_mass" with the total amount of particles
        psd_dataframe_lower_relative = []
        for idx, i in enumerate(psd_dataframe_lower.index):
            print(i, idx)
            psd_dataframe_lower_relative.append(((psd_dataframe_lower.loc[i]).iloc[0:-1]).apply(
                lambda x: x * 100 / (psd_dataframe_lower.Cn.iloc[idx])))

        psd_dataframe_lower_relative = pd.DataFrame(psd_dataframe_lower_relative)
        #We add a column with the total number of Cn for each timestep
        psd_dataframe_lower_relative['Cn'] = psd_dataframe_lower.Cn

        psd_dataframe_lower_mass_relative = []
        for idx, i in enumerate(psd_dataframe_lower_mass.index):
            print(i, idx)
            psd_dataframe_lower_mass_relative.append(((psd_dataframe_lower_mass.loc[i]).iloc[0:-1]).apply(
                lambda x: x * 100 / (psd_dataframe_lower_mass.Cn_mass.iloc[idx])))

        psd_dataframe_lower_mass_relative = pd.DataFrame(psd_dataframe_lower_mass_relative)
        #We add a column with the total number of Cn for each timestep
        psd_dataframe_lower_mass_relative['Cn_mass'] = psd_dataframe_lower_mass.Cn_mass

        return psd_dataframe_lower_relative, psd_dataframe_lower_mass_relative

    # Relative number and mass lower fidas
    psd_dataframe_lower_rel, psd_dataframe_lower_mass_rel = psd_relative(psd_dataframe_lower,psd_dataframe_lower_mass)
    psd_dataframe_lower_avg60min_rel, psd_dataframe_lower_avg120min_rel, psd_dataframe_lower_mass_avg60min_rel, psd_dataframe_lower_mass_avg120min_rel = psd_avg(psd_dataframe_lower_rel, psd_dataframe_lower_mass_rel,last_col=True)
    psd_dataframe_lower_avg60min_rel['Cn']=psd_dataframe_lower_avg60min['Cn']
    psd_dataframe_lower_avg120min_rel['Cn']=psd_dataframe_lower_avg120min['Cn']
    psd_dataframe_lower_mass_avg60min_rel['Cn_mass']=psd_dataframe_lower_mass_avg60min['Cn_mass']
    psd_dataframe_lower_mass_avg120min_rel['Cn_mass']=psd_dataframe_lower_mass_avg120min['Cn_mass']

    # Relative number and mass upper fidas
    psd_dataframe_upper_rel, psd_dataframe_upper_mass_rel = psd_relative(psd_dataframe_upper,psd_dataframe_upper_mass)
    psd_dataframe_upper_avg60min_rel, psd_dataframe_upper_avg120min_rel, psd_dataframe_upper_mass_avg60min_rel, psd_dataframe_upper_mass_avg120min_rel = psd_avg(psd_dataframe_upper_rel, psd_dataframe_upper_mass_rel,last_col=True)
    psd_dataframe_upper_avg60min_rel['Cn']=psd_dataframe_upper_avg60min['Cn']
    psd_dataframe_upper_avg120min_rel['Cn']=psd_dataframe_upper_avg120min['Cn']
    psd_dataframe_upper_mass_avg60min_rel['Cn_mass']=psd_dataframe_upper_mass_avg60min['Cn_mass']
    psd_dataframe_upper_mass_avg120min_rel['Cn_mass']=psd_dataframe_upper_mass_avg120min['Cn_mass']

    ###PLOTS OF TIME SERIES FOR FIDAS UPPER AND LOWER
    path_folder = '/home/Earth/cgonzal6/Documents/Cristina//M_HAMID/graphs/Dust_fluxes_01072021/'

    #plot_total_nb_15min(psd_dataframe_upper, psd_dataframe_upper_mass,diameters,'log_mean', '15min_avg',
    #                        'Fidas_upper', 2, True, False, path_folder,
    #                        'fidas_upper_nb_mass_15min_whole_campaign_log_scale')

    #plot_total_nb_15min(psd_dataframe_upper_rel, psd_dataframe_upper_mass_rel,diameters,'log_mean', '15min_avg',
    #                        'Fidas_upper', 2, True, True, path_folder,
    #                        'fidas_upper_nb_mass_15min_rel_whole_campaign_log_scale')


    #plot_total_nb_15min1h2h(psd_dataframe_upper, psd_dataframe_upper_mass, psd_dataframe_upper_avg60min, psd_dataframe_upper_mass_avg60min,
    #                        psd_dataframe_upper_avg120min, psd_dataframe_upper_mass_avg120min,diameters,'log_mean', '15min_avg', '1h_avg', '2h_avg',
    #                        'Fidas_upper', 2, True, False, path_folder,
    #                        'fidas_upper_nb_mass_15min_1h_2h_whole_campaign_log_scale')

    #plot_total_nb_15min1h2h(psd_dataframe_upper, psd_dataframe_upper_mass, psd_dataframe_upper_avg60min, psd_dataframe_upper_mass_avg60min,
    #                        psd_dataframe_upper_avg120min, psd_dataframe_upper_mass_avg120min, diameters,'log_mean','15min_avg', '1h_avg', '2h_avg',
    #                        'Fidas_upper', 2, False, False, path_folder,
    #                        'fidas_upper_nb_mass_15min_1h_2h_whole_campaign_lineal_scale')

    #plot_total_nb_15min1h2h(psd_dataframe_upper_rel, psd_dataframe_upper_mass_rel, psd_dataframe_upper_avg60min_rel, psd_dataframe_upper_mass_avg60min_rel,
    #                        psd_dataframe_upper_avg120min_rel, psd_dataframe_upper_mass_avg120min_rel,diameters,'log_mean', '15min_avg', '1h_avg', '2h_avg',
    #                        'Fidas_upper', 2, True, True, path_folder,
    #                        'fidas_upper_nb_mass_rel_15min_1h_2h_whole_campaign_log_scale')

    #plot_total_nb_15min1h2h(psd_dataframe_lower, psd_dataframe_lower_mass, psd_dataframe_lower_avg60min, psd_dataframe_lower_mass_avg60min,
    #                        psd_dataframe_lower_avg120min, psd_dataframe_lower_mass_avg120min,diameters,'log_mean', '15min_avg', '1h_avg', '2h_avg',
    #                        'Fidas_lower', 2, True, False, path_folder,
    #                        'fidas_lower_nb_mass_15min_1h_2h_whole_campaign_log_scale')

    #plot_total_nb_15min1h2h(psd_dataframe_lower, psd_dataframe_lower_mass, psd_dataframe_lower_avg60min, psd_dataframe_lower_mass_avg60min,
    #                        psd_dataframe_lower_avg120min, psd_dataframe_lower_mass_avg120min,diameters,'log_mean', '15min_avg', '1h_avg', '2h_avg',
    #                        'Fidas_lower', 2, False, False, path_folder,
    #                        'fidas_lower_nb_mass_15min_1h_2h_whole_campaign_lineal_scale')

    #plot_total_nb_15min1h2h(psd_dataframe_lower_rel, psd_dataframe_lower_mass_rel, psd_dataframe_lower_avg60min_rel, psd_dataframe_lower_mass_avg60min_rel,
    #                        psd_dataframe_lower_avg120min_rel, psd_dataframe_lower_mass_avg120min_rel,diameters,'log_mean', '15min_avg', '1h_avg', '2h_avg',
    #                        'Fidas_lower', 2, True, True, path_folder,
    #                        'fidas_lower_nb_mass_rel_15min_1h_2h_whole_campaign_log_scale')


    #u_star_law=u_star_law.mask(u_star_law < 0.2)
    # We remove psd values in which friction velocity is nan
    #psd_dataframe_upper_mass.iloc[np.where(np.isnan(u_star_law.u_star_law))] = np.nan
    #psd_dataframe_lower_mass.iloc[np.where(np.isnan(u_star_law.u_star_law))] = np.nan
    #psd_dataframe_upper.iloc[np.where(np.isnan(u_star_law.u_star_law))] = np.nan
    #psd_dataframe_lower.iloc[np.where(np.isnan(u_star_law.u_star_law))] = np.nan
    # We remove u_star values in which psd is nan
    #u_star_law.iloc[np.where(np.isnan(psd_dataframe_upper.Cn))] = np.nan
    # We remove zeta_law values in which psd is nan
    #zeta_law.iloc[np.where(np.isnan(psd_dataframe_upper.Cn))] = np.nan

    dlogd = [(math.log(diameters.diam_max.iloc[idx] * pow(10, -6)) - math.log(diameters.diam_min.iloc[idx] * pow(10, -6))) for idx in range(len(diameters))]

    #F_diffusive_nb_avg_dlogd, F_diffusive_nb_avg_dlogd_norm = PSD_mean(F_diffusive_nb, dlogd, only_normalization=True,
    #                                                                   last_col=True, limit_PSD=False)
    #F_diffusive_mass_avg_dlogd, F_diffusive_mass_avg_dlogd_norm = PSD_mean(F_diffusive_mass, dlogd,
    #                                                                       only_normalization=True, last_col=True,
    #                                                                       limit_PSD=False)

    #plot_PSD_diffusive_flux('F_diffusive, all u* and Wind.dir.', u_star_law.dropna(), F_diffusive_nb_avg_dlogd.dropna(),
    #                        F_diffusive_mass_avg_dlogd.dropna(), diameters, 'log_mean', path_folder, 'F_diff_PSD')

    limits_sectors = [((sdir_avg15min.sdir02 >= 50) & (sdir_avg15min.sdir02 < 100)),
                      ((sdir_avg15min.sdir02 >= 100) & (sdir_avg15min.sdir02 < 150)),
                      ((sdir_avg15min.sdir02 >= 150) & (sdir_avg15min.sdir02 < 300)),
                      ((sdir_avg15min.sdir02 >= 300) & (sdir_avg15min.sdir02 <= 360)) | (
                                  (sdir_avg15min.sdir02 >= 0) & (sdir_avg15min.sdir02 < 50))]
    limits_sectors_labels=['(sdir_avg15min.sdir02 >= 50) & (sdir_avg15min.sdir02 < 100)',
                      '(sdir_avg15min.sdir02 >= 100) & (sdir_avg15min.sdir02 < 150)',
                      '(sdir_avg15min.sdir02 >= 150) & (sdir_avg15min.sdir02 < 300)',
                      '((sdir_avg15min.sdir02 >= 300) & (sdir_avg15min.sdir02 <= 360)) | ((sdir_avg15min.sdir02 >= 0) & (sdir_avg15min.sdir02 < 50))']

    #Upper fidas per wind direction
    psd_dataframe_upper_wd, psd_dataframe_upper_wd_dlogd, psd_dataframe_upper_wd_dlogd_norm, psd_dataframe_upper_mass_wd, psd_dataframe_upper_mass_wd_dlogd, psd_dataframe_upper_mass_wd_dlogd_norm=psd_classified_per_wd(psd_dataframe_upper,psd_dataframe_upper_mass,sdir_avg15min,limits_sectors,dlogd,'',only_normalization=True,last_col=True,limit_PSD=False)
    #We remove the finner mode to normalize the PSD
    psd_dataframe_upper_wd, psd_dataframe_upper_wd_dlogd_lim, psd_dataframe_upper_wd_dlogd_norm_lim, psd_dataframe_upper_mass_wd, psd_dataframe_upper_mass_wd_dlogd_lim, psd_dataframe_upper_mass_wd_dlogd_norm_lim=psd_classified_per_wd(psd_dataframe_upper,psd_dataframe_upper_mass,sdir_avg15min,limits_sectors,dlogd,10,only_normalization=True,last_col=True,limit_PSD=True)

    #Lower fidas per wind direction
    psd_dataframe_lower_wd, psd_dataframe_lower_wd_dlogd, psd_dataframe_lower_wd_dlogd_norm, psd_dataframe_lower_mass_wd, psd_dataframe_lower_mass_wd_dlogd, psd_dataframe_lower_mass_wd_dlogd_norm=psd_classified_per_wd(psd_dataframe_lower,psd_dataframe_lower_mass,sdir_avg15min,limits_sectors,dlogd,'',only_normalization=True,last_col=True,limit_PSD=False)
    #We remove the finner mode to normalize the PSD
    psd_dataframe_lower_wd, psd_dataframe_lower_wd_dlogd_lim, psd_dataframe_lower_wd_dlogd_norm_lim, psd_dataframe_lower_mass_wd, psd_dataframe_lower_mass_wd_dlogd_lim, psd_dataframe_lower_mass_wd_dlogd_norm_lim=psd_classified_per_wd(psd_dataframe_lower,psd_dataframe_lower_mass,sdir_avg15min,limits_sectors,dlogd,10,only_normalization=True,last_col=True,limit_PSD=True)


    #Friction velocity per wind direction
    u_star_wd=variable_classified_per_wd(u_star_law, sdir_avg15min, limits_sectors)
    #Zeta_law per wind direction
    zeta_law_wd=variable_classified_per_wd(zeta_law, sdir_avg15min, limits_sectors)

    fig2 = plt.figure()
    plt.grid()
    plt.ylabel('F_diffusive (#/(m²s))', fontsize=20)
    plt.xlabel('u* (m/s)', fontsize=20)
    sc = plt.scatter(u_star_law[F_diffusive_nb.Cn > 0].u_star_law, F_diffusive_nb[F_diffusive_nb.Cn > 0].Cn, c=zeta_law[F_diffusive_nb.Cn > 0].zeta_law, cmap='Paired', marker='.',
                     s=60)
    cbar = plt.colorbar(sc)
    sc.set_clim(vmin=-6, vmax=2)  # Ratio_10 2.5
    # sc.set_clim(vmin=7.5, vmax=21) #Ratio_1_2.5
    # sc.set_clim(vmin=6, vmax=18) #Ratio_10 2.5
    cbar.set_label('z/L', fontsize=20, labelpad=-50, rotation=270)
    # plt.title('Fidas_lower',fontsize=20)
    fig2.set_size_inches(10, 8)

    fig2 = plt.figure()
    plt.grid()
    plt.ylabel('F_diffusive (µg/(m²s))', fontsize=20)
    plt.xlabel('u* (m/s)', fontsize=20)
    sc = plt.scatter(u_star_law[F_diffusive_mass.Cn_mass > 0].u_star_law, F_diffusive_mass[F_diffusive_mass.Cn_mass > 0].Cn_mass, c=zeta_law[F_diffusive_mass.Cn_mass > 0].zeta_law, cmap='Paired', marker='.',
                     s=60)
    cbar = plt.colorbar(sc)
    sc.set_clim(vmin=-6, vmax=2)  # Ratio_10 2.5
    # sc.set_clim(vmin=7.5, vmax=21) #Ratio_1_2.5
    # sc.set_clim(vmin=6, vmax=18) #Ratio_10 2.5
    cbar.set_label('z/L', fontsize=20, labelpad=-50, rotation=270)
    # plt.title('Fidas_lower',fontsize=20)
    fig2.set_size_inches(10, 8)


    #psd_dataframe_upper_wd_dlogd_norm_lim[0][(u_star_wd[0].u_star_law > 0.3) & (u_star_wd[0].u_star_law < 0.35)]


    for i in range(len(limits_sectors)):
        plot_PSD_together_specific_timesteps('Fidas_upper, All u* Wind interval '+str(i), u_star_wd[i].dropna(),
                                             psd_dataframe_upper_wd_dlogd[i].dropna(),
                                             psd_dataframe_upper_wd_dlogd_norm[i].dropna(),
                                             psd_dataframe_upper_mass_wd_dlogd[i].dropna(),
                                             psd_dataframe_upper_mass_wd_dlogd_norm[i].dropna(), diameters, 'log_mean',
                                             path_folder, 'Upper_fidas_wd_'+str(i))

    #We plot dN/dlogd, Norm. dN/dlogd, Norm. dN/dlogd without finner mode,
    #dM/dlogd, Norm. dM/dlogd and Norm. dM/dlogd without finner mode per wind sectors and according to u_star values
    plot_PSD_wind_sectors('Upper_Fidas','dN/dlogd (# m⁻³)', u_star_wd,'u_star_law', psd_dataframe_upper_wd_dlogd[0].dropna(), psd_dataframe_upper_wd_dlogd[1].dropna(),
                          psd_dataframe_upper_wd_dlogd[2].dropna(), psd_dataframe_upper_wd_dlogd[3].dropna(), diameters,'log_mean',
                                             path_folder, 'PSD_dN_dlogd_Upper_fidas_wd')

    plot_PSD_wind_sectors('Lower_Fidas','dN/dlogd (# m⁻³)', u_star_wd,'u_star_law', psd_dataframe_lower_wd_dlogd[0].dropna(), psd_dataframe_lower_wd_dlogd[1].dropna(),
                          psd_dataframe_lower_wd_dlogd[2].dropna(), psd_dataframe_lower_wd_dlogd[3].dropna(), diameters,'log_mean',
                                             path_folder, 'PSD_dN_dlogd_lower_fidas_wd')


    plot_PSD_wind_sectors('Upper_Fidas','Norm. dN/dlogd', u_star_wd,'u_star_law', psd_dataframe_upper_wd_dlogd_norm[0].dropna(), psd_dataframe_upper_wd_dlogd_norm[1].dropna(),
                          psd_dataframe_upper_wd_dlogd_norm[2].dropna(), psd_dataframe_upper_wd_dlogd_norm[3].dropna(), diameters,'log_mean',
                                             path_folder, 'PSD_norm_dN_dlogd_Upper_fidas_wd')

    plot_PSD_wind_sectors('Lower_Fidas','Norm. dN/dlogd', u_star_wd,'u_star_law', psd_dataframe_lower_wd_dlogd_norm[0].dropna(), psd_dataframe_lower_wd_dlogd_norm[1].dropna(),
                          psd_dataframe_lower_wd_dlogd_norm[2].dropna(), psd_dataframe_lower_wd_dlogd_norm[3].dropna(), diameters,'log_mean',
                                             path_folder, 'PSD_norm_dN_dlogd_Lower_fidas_wd')


    plot_PSD_wind_sectors('Upper_Fidas', 'Norm. dN/dlogd', u_star_wd,'u_star_law',
                          psd_dataframe_upper_wd_dlogd_norm_lim[0].iloc[:, 8:].dropna(),
                          psd_dataframe_upper_wd_dlogd_norm_lim[1].iloc[:, 8:].dropna(),
                          psd_dataframe_upper_wd_dlogd_norm_lim[2].iloc[:, 8:].dropna(),
                          psd_dataframe_upper_wd_dlogd_norm_lim[3].iloc[:, 8:].dropna(), diameters.iloc[8:, :],
                          'log_mean',
                          path_folder, 'PSD_norm_lim_dN_dlogd_Upper_fidas_wd')
    plot_PSD_wind_sectors('Lower_Fidas', 'Norm. dN/dlogd', u_star_wd,'u_star_law',
                          psd_dataframe_lower_wd_dlogd_norm_lim[0].iloc[:, 8:].dropna(),
                          psd_dataframe_lower_wd_dlogd_norm_lim[1].iloc[:, 8:].dropna(),
                          psd_dataframe_lower_wd_dlogd_norm_lim[2].iloc[:, 8:].dropna(),
                          psd_dataframe_lower_wd_dlogd_norm_lim[3].iloc[:, 8:].dropna(), diameters.iloc[8:, :],
                          'log_mean',
                          path_folder, 'PSD_norm_lim_dN_dlogd_lower_fidas_wd')


    plot_PSD_wind_sectors('Upper_Fidas','dM/dlogd (μgm⁻³)', u_star_wd,'u_star_law', psd_dataframe_upper_mass_wd_dlogd[0].dropna(), psd_dataframe_upper_mass_wd_dlogd[1].dropna(),
                          psd_dataframe_upper_mass_wd_dlogd[2].dropna(), psd_dataframe_upper_mass_wd_dlogd[3].dropna(), diameters,'log_mean',
                                             path_folder, 'PSD_dM_dlogd_Upper_fidas_wd')
    plot_PSD_wind_sectors('Lower_Fidas','dM/dlogd (μgm⁻³)', u_star_wd,'u_star_law', psd_dataframe_lower_mass_wd_dlogd[0].dropna(), psd_dataframe_lower_mass_wd_dlogd[1].dropna(),
                          psd_dataframe_lower_mass_wd_dlogd[2].dropna(), psd_dataframe_lower_mass_wd_dlogd[3].dropna(), diameters,'log_mean',
                                             path_folder, 'PSD_dM_dlogd_lower_fidas_wd')



    plot_PSD_wind_sectors('Upper_Fidas','Norm. dM/dlogd', u_star_wd,'u_star_law', psd_dataframe_upper_mass_wd_dlogd_norm[0].dropna(), psd_dataframe_upper_mass_wd_dlogd_norm[1].dropna(),
                          psd_dataframe_upper_mass_wd_dlogd_norm[2].dropna(), psd_dataframe_upper_mass_wd_dlogd_norm[3].dropna(), diameters,'log_mean',
                                             path_folder, 'PSD_norm_dM_dlogd_Upper_fidas_wd')

    plot_PSD_wind_sectors('Lower_Fidas','Norm. dM/dlogd', u_star_wd,'u_star_law', psd_dataframe_lower_mass_wd_dlogd_norm[0].dropna(), psd_dataframe_lower_mass_wd_dlogd_norm[1].dropna(),
                          psd_dataframe_lower_mass_wd_dlogd_norm[2].dropna(), psd_dataframe_lower_mass_wd_dlogd_norm[3].dropna(), diameters,'log_mean',
                                             path_folder, 'PSD_norm_dM_dlogd_Lower_fidas_wd')

    plot_PSD_wind_sectors('Upper_Fidas','Norm. dM/dlogd', u_star_wd,'u_star_law', psd_dataframe_upper_mass_wd_dlogd_norm_lim[0].dropna(axis=1, how='all'), psd_dataframe_upper_mass_wd_dlogd_norm_lim[1].dropna(axis=1, how='all'),
                          psd_dataframe_upper_mass_wd_dlogd_norm_lim[2].dropna(axis=1, how='all'), psd_dataframe_upper_mass_wd_dlogd_norm_lim[3].dropna(axis=1, how='all'), diameters.iloc[8:,:],'log_mean',
                                             path_folder, 'PSD_norm_lim_dM_dlogd_Upper_fidas_wd')
    plot_PSD_wind_sectors('Lower_Fidas','Norm. dM/dlogd', u_star_wd,'u_star_law', psd_dataframe_lower_mass_wd_dlogd_norm_lim[0].dropna(axis=1, how='all'), psd_dataframe_lower_mass_wd_dlogd_norm_lim[1].dropna(axis=1, how='all'),
                          psd_dataframe_lower_mass_wd_dlogd_norm_lim[2].dropna(axis=1, how='all'), psd_dataframe_lower_mass_wd_dlogd_norm_lim[3].dropna(axis=1, how='all'), diameters.iloc[8:,:],'log_mean',
                                             path_folder, 'PSD_norm_lim_dM_dlogd_Lower_fidas_wd')

    plot_PSD_wind_sectors('Upper_Fidas', 'Norm. dM/dlogd', u_star_wd,'u_star_law',
                          psd_dataframe_upper_mass_wd_dlogd_norm_lim[0].iloc[:, 8:].dropna(),
                          psd_dataframe_upper_mass_wd_dlogd_norm_lim[1].iloc[:, 8:].dropna(),
                          psd_dataframe_upper_mass_wd_dlogd_norm_lim[2].iloc[:, 8:].dropna(),
                          psd_dataframe_upper_mass_wd_dlogd_norm_lim[3].iloc[:, 8:].dropna(), diameters.iloc[8:, :],
                          'log_mean',
                          path_folder, 'PSD_norm_lim_dM_dlogd_Upper_fidas_wd')
    plot_PSD_wind_sectors('Lower_Fidas', 'Norm. dM/dlogd', u_star_wd,'u_star_law',
                          psd_dataframe_lower_mass_wd_dlogd_norm_lim[0].iloc[:, 8:].dropna(),
                          psd_dataframe_lower_mass_wd_dlogd_norm_lim[1].iloc[:, 8:].dropna(),
                          psd_dataframe_lower_mass_wd_dlogd_norm_lim[2].iloc[:, 8:].dropna(),
                          psd_dataframe_lower_mass_wd_dlogd_norm_lim[3].iloc[:, 8:].dropna(), diameters.iloc[8:, :],
                          'log_mean',
                          path_folder, 'PSD_norm_lim_dM_dlogd_lower_fidas_wd')




    #We create intervals of friction velocity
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

    # We join in a list of list all the timesteps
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

    #We create intervals of zeta(z/L)
    zeta_law['intervals'] = pd.cut(zeta_law.zeta_law,
                                     bins=[-6, -4,-2,-1,-0.5,0,0.5,1,2]).astype(str)
    index_m6_m4 = zeta_law.iloc[np.where(zeta_law.intervals == '(-6.0, -4.0]')[0], 0].index
    index_m4_m2 = zeta_law.iloc[np.where(zeta_law.intervals == '(-4.0, -2.0]')[0], 0].index
    index_m2_m1 = zeta_law.iloc[np.where(zeta_law.intervals == '(-2.0, -1.0]')[0], 0].index
    index_m1_m05 = zeta_law.iloc[np.where(zeta_law.intervals == '(-1.0, -0.5]')[0], 0].index
    index_m05_m0 = zeta_law.iloc[np.where(zeta_law.intervals == '(-0.5, 0.0]')[0], 0].index
    index_m0_05 = zeta_law.iloc[np.where(zeta_law.intervals == '(0.0, 0.5]')[0], 0].index
    index_05_1 = zeta_law.iloc[np.where(zeta_law.intervals == '(0.5, 1.0]')[0], 0].index
    index_1_2 = zeta_law.iloc[np.where(zeta_law.intervals == '(1.0, 2.0]')[0], 0].index

    # We join in a list of list all the timesteps
    indexes_timestamps_zeta = []
    indexes_timestamps_zeta.append([index_m6_m4])
    indexes_timestamps_zeta.append([index_m4_m2])
    indexes_timestamps_zeta.append([index_m2_m1])
    indexes_timestamps_zeta.append([index_m1_m05])
    indexes_timestamps_zeta.append([index_m05_m0])
    indexes_timestamps_zeta.append([index_m0_05])
    indexes_timestamps_zeta.append([index_05_1])
    indexes_timestamps_zeta.append([index_1_2])

    #u* per wind direction and per interval
    u_star_wd_u_star=variable_classified_per_wd_per_interval_ustar(u_star_wd,limits_sectors,indexes_timestamps)

    #UPPER PSD per wind direction and per u_star
    psd_dataframe_upper_wd_u_star, psd_dataframe_upper_mass_wd_u_star=psd_per_wind_direction_per_u_star_or_zeta(psd_dataframe_upper_wd,psd_dataframe_upper_mass_wd,indexes_timestamps,limits_sectors)
    #Mean PSD per wind direction and per u_star
    psd_dataframe_upper_wd_u_star_avg_dlogd,psd_dataframe_upper_wd_u_star_avg_dlogd_norm,psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim=psd_wd_u_star_or_zeta_avg(psd_dataframe_upper_wd_u_star,dlogd,10,limits_sectors,indexes_timestamps)
    psd_dataframe_upper_mass_wd_u_star_avg_dlogd,psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm,psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim=psd_wd_u_star_or_zeta_avg(psd_dataframe_upper_mass_wd_u_star,dlogd,10,limits_sectors,indexes_timestamps)
    #LOWER PSD per wind direction and per u_star
    psd_dataframe_lower_wd_u_star, psd_dataframe_lower_mass_wd_u_star=psd_per_wind_direction_per_u_star_or_zeta(psd_dataframe_lower_wd,psd_dataframe_lower_mass_wd,indexes_timestamps,limits_sectors)
    #Mean PSD per wind direction and per u_star
    psd_dataframe_lower_wd_u_star_avg_dlogd,psd_dataframe_lower_wd_u_star_avg_dlogd_norm,psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim=psd_wd_u_star_or_zeta_avg(psd_dataframe_lower_wd_u_star,dlogd,10,limits_sectors,indexes_timestamps)
    psd_dataframe_lower_mass_wd_u_star_avg_dlogd,psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm,psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim=psd_wd_u_star_or_zeta_avg(psd_dataframe_lower_mass_wd_u_star,dlogd,10,limits_sectors,indexes_timestamps)

    #PSD per wind direction and per zeta
    psd_dataframe_upper_wd_zeta, psd_dataframe_upper_mass_wd_zeta=psd_per_wind_direction_per_u_star_or_zeta(psd_dataframe_upper_wd,psd_dataframe_upper_mass_wd,indexes_timestamps_zeta,limits_sectors)
    psd_dataframe_upper_wd_zeta_avg_dlogd,psd_dataframe_upper_wd_zeta_avg_dlogd_norm,psd_dataframe_upper_wd_zeta_avg_dlogd_norm_lim=psd_wd_u_star_or_zeta_avg(psd_dataframe_upper_wd_zeta,dlogd,10,limits_sectors,indexes_timestamps_zeta,only_normalization=False,last_col=True,limit_PSD=False)
    psd_dataframe_upper_mass_wd_zeta_avg_dlogd,psd_dataframe_upper_mass_wd_zeta_avg_dlogd_norm,psd_dataframe_upper_mass_wd_zeta_avg_dlogd_norm_lim=psd_wd_u_star_or_zeta_avg(psd_dataframe_upper_mass_wd_zeta,dlogd,limits_sectors,indexes_timestamps_zeta,only_normalization=False,last_col=True,limit_PSD=False)

    psd_dataframe_lower_wd_zeta, psd_dataframe_lower_mass_wd_zeta=psd_per_wind_direction_per_u_star_or_zeta(psd_dataframe_lower_wd,psd_dataframe_lower_mass_wd,indexes_timestamps_zeta,limits_sectors)
    psd_dataframe_lower_wd_zeta_avg_dlogd,psd_dataframe_lower_wd_zeta_avg_dlogd_norm,psd_dataframe_lower_wd_zeta_avg_dlogd_norm_lim=psd_wd_u_star_or_zeta_avg(psd_dataframe_lower_wd_zeta,dlogd,10,limits_sectors,indexes_timestamps_zeta,only_normalization=False,last_col=True,limit_PSD=False)
    psd_dataframe_lower_mass_wd_zeta_avg_dlogd,psd_dataframe_lower_mass_wd_zeta_avg_dlogd_norm,psd_dataframe_lower_mass_wd_zeta_avg_dlogd_norm_lim=psd_wd_u_star_or_zeta_avg(psd_dataframe_lower_mass_wd_zeta,dlogd,limits_sectors,indexes_timestamps_zeta,only_normalization=False,last_col=True,limit_PSD=False)

    ############ PSD per wind direction, per u_star and per zeta ###############
    psd_dataframe_upper_wd_u_star_zeta, psd_dataframe_upper_mass_wd_u_star_zeta = psd_per_wind_direction_per_u_star_per_zeta(
        psd_dataframe_upper_wd_u_star, psd_dataframe_upper_mass_wd_u_star,
        indexes_timestamps_zeta, limits_sectors, indexes_timestamps)

    psd_dataframe_lower_wd_u_star_zeta, psd_dataframe_lower_mass_wd_u_star_zeta = psd_per_wind_direction_per_u_star_per_zeta(
        psd_dataframe_lower_wd_u_star, psd_dataframe_lower_mass_wd_u_star,
        indexes_timestamps_zeta, limits_sectors, indexes_timestamps)

    # We calculate the mean PSD of diffusive flux per wd per u_star per zeta only taking into account positive values in each bin
    psd_dataframe_upper_wd_u_star_zeta_avg_dlogd, psd_dataframe_upper_wd_u_star_zeta_avg_dlogd_norm, psd_dataframe_upper_wd_u_star_zeta_avg_dlogd_norm_lim= psd_wd_u_star_zeta_avg(psd_dataframe_upper_wd_u_star_zeta, dlogd, 10, limits_sectors,
                           indexes_timestamps, indexes_timestamps_zeta)
    psd_dataframe_upper_mass_wd_u_star_zeta_avg_dlogd, psd_dataframe_upper_mass_wd_u_star_zeta_avg_dlogd_norm, psd_dataframe_upper_mass_wd_u_star_zeta_avg_dlogd_norm_lim= psd_wd_u_star_zeta_avg(psd_dataframe_upper_mass_wd_u_star_zeta, dlogd, 10, limits_sectors,
                           indexes_timestamps, indexes_timestamps_zeta)

    psd_dataframe_lower_wd_u_star_zeta_avg_dlogd, psd_dataframe_lower_wd_u_star_zeta_avg_dlogd_norm, psd_dataframe_lower_wd_u_star_zeta_avg_dlogd_norm_lim= psd_wd_u_star_zeta_avg(psd_dataframe_lower_wd_u_star_zeta, dlogd, 10, limits_sectors,
                           indexes_timestamps, indexes_timestamps_zeta)
    psd_dataframe_lower_mass_wd_u_star_zeta_avg_dlogd, psd_dataframe_lower_mass_wd_u_star_zeta_avg_dlogd_norm, psd_dataframe_lower_mass_wd_u_star_zeta_avg_dlogd_norm_lim= psd_wd_u_star_zeta_avg(psd_dataframe_lower_mass_wd_u_star_zeta, dlogd, 10, limits_sectors,
                           indexes_timestamps, indexes_timestamps_zeta)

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
    # labels_intervals_zeta =['(-6.0, -4.0]', '(-4.0, -2.0]', '(-2.0, -1.0]', '(-1.0, -0.5]', '(-0.5, 0.0]', '(0.0, 0.5]', '(0.5, 1.0]', '(1.0, 2.0]']

    #In terms of number
    plot_mean_PSD_flux_per_interval_u_star_per_zeta_all_wind_sectors('Lower Fidas for u* between (0-0.05]m/s',
                                                                     'dN/dlogd (# m⁻²s⁻¹)',
                                                                     psd_dataframe_lower_wd_u_star_zeta_avg_dlogd,
                                                                     diameters,
                                                                     0, labels_intervals_zeta, 'log_mean', True,
                                                                     path_folder, 'F_diff_dn_dlogd_pos_val_zeta')

    plot_mean_PSD_flux_per_interval_u_star_per_zeta_all_wind_sectors('Lower Fidas for u* between (0.05-0.1]m/s',
                                                                     'Norm. dN/dlogd',
                                                                     psd_dataframe_lower_wd_u_star_zeta_avg_dlogd_norm,
                                                                     diameters,
                                                                     0, labels_intervals_zeta, 'log_mean', True,
                                                                     path_folder, 'F_diff_norm_dn_dlogd_neg_val')

    plot_mean_PSD_flux_per_interval_u_star_per_zeta_all_wind_sectors('Lower Fidas for u* between (0.05-0.1]m/s',
                                                                     'Norm. dN/dlogd',
                                                                     psd_dataframe_lower_wd_u_star_zeta_avg_dlogd_norm_lim,
                                                                     diameters,
                                                                     0, labels_intervals_zeta, 'log_mean', True,
                                                                     path_folder, 'F_diff_norm_dn_dlogd_neg_val')

    #In terms of mass
    plot_mean_PSD_flux_per_interval_u_star_per_zeta_all_wind_sectors('Lower Fidas for u* between (0-0.05]m/s',
                                                                     'dM/dlogd (μg m⁻²s⁻¹)',
                                                                     psd_dataframe_lower_mass_wd_u_star_zeta_avg_dlogd,
                                                                     diameters,
                                                                     0, labels_intervals_zeta, 'log_mean', True,
                                                                     path_folder, 'F_diff_dn_dlogd_pos_val_zeta')

    plot_mean_PSD_flux_per_interval_u_star_per_zeta_all_wind_sectors('Lower Fidas for u* between (0.05-0.1]m/s',
                                                                     'Norm. dM/dlogd',
                                                                     psd_dataframe_lower_mass_wd_u_star_zeta_avg_dlogd_norm,
                                                                     diameters,
                                                                     0, labels_intervals_zeta, 'log_mean', True,
                                                                     path_folder, 'F_diff_norm_dn_dlogd_neg_val')

    plot_mean_PSD_flux_per_interval_u_star_per_zeta_all_wind_sectors('Lower Fidas for u* between (0.05-0.1]m/s',
                                                                     'Norm. dM/dlogd',
                                                                     psd_dataframe_lower_mass_wd_u_star_zeta_avg_dlogd_norm_lim,
                                                                     diameters,
                                                                     0, labels_intervals_zeta, 'log_mean', True,
                                                                     path_folder, 'F_diff_norm_dn_dlogd_neg_val')


    #We plot

    plot_PSD_wind_sectors('Upper_Fidas','dN/dlogd (# m⁻³)', zeta_law_wd,'zeta_law', psd_dataframe_upper_wd_dlogd[0].loc[psd_dataframe_upper_wd_u_star[0][4].dropna().index], psd_dataframe_upper_wd_dlogd[1].loc[psd_dataframe_upper_wd_u_star[1][4].dropna().index],
                          psd_dataframe_upper_wd_dlogd[2].loc[psd_dataframe_upper_wd_u_star[2][4].dropna().index], psd_dataframe_upper_wd_dlogd[3].loc[psd_dataframe_upper_wd_u_star[3][4].dropna().index], diameters,'log_mean',
                                             path_folder, 'PSD_dN_dlogd_Upper_fidas_wd')

    plot_all_PSD_colorbar_specific_var('Upper_Fidas, all wind dir and u*', u_star_law, 'u_star_law', psd_dataframe_upper_wd_dlogd,
                                       psd_dataframe_upper_wd_dlogd_norm,psd_dataframe_upper_wd_dlogd_norm_lim,
                                       psd_dataframe_upper_mass_wd_dlogd,
                                       psd_dataframe_upper_mass_wd_dlogd_norm,psd_dataframe_upper_mass_wd_dlogd_norm_lim, diameters,'log_mean',
                                       path_folder, 'PSD_whole_campaign_per_u*')

    plot_all_PSD_colorbar_specific_var('Lower_Fidas, all wind dir and u*', u_star_law, 'u_star_law', psd_dataframe_lower_wd_dlogd,
                                       psd_dataframe_lower_wd_dlogd_norm,psd_dataframe_lower_wd_dlogd_norm_lim,
                                       psd_dataframe_lower_mass_wd_dlogd,
                                       psd_dataframe_lower_mass_wd_dlogd_norm,psd_dataframe_lower_mass_wd_dlogd_norm_lim, diameters,'log_mean',
                                       path_folder, 'PSD_whole_campaign_lower_fidas_per_u*')

    plot_all_PSD_colorbar_specific_var('Upper_Fidas, all wind dir and u*', zeta_law, 'zeta_law', psd_dataframe_upper_wd_dlogd,
                                       psd_dataframe_upper_wd_dlogd_norm,psd_dataframe_upper_wd_dlogd_norm_lim,
                                       psd_dataframe_upper_mass_wd_dlogd,
                                       psd_dataframe_upper_mass_wd_dlogd_norm,psd_dataframe_upper_mass_wd_dlogd_norm_lim, diameters,'log_mean',
                                       path_folder, 'PSD_whole_campaign_per_zeta_law')

    plot_all_PSD_colorbar_specific_var('Lower_Fidas, all wind dir and u*', zeta_law, 'zeta_law', psd_dataframe_lower_wd_dlogd,
                                       psd_dataframe_lower_wd_dlogd_norm,psd_dataframe_lower_wd_dlogd_norm_lim,
                                       psd_dataframe_lower_mass_wd_dlogd,
                                       psd_dataframe_lower_mass_wd_dlogd_norm,psd_dataframe_lower_mass_wd_dlogd_norm_lim, diameters,'log_mean',
                                       path_folder, 'PSD_whole_campaign_lower_fidas_per_zeta_law')

    fig=plt.figure()
    dateFmt = md.DateFormatter('%d%b')
    xlocator = md.DayLocator(interval=1)
    hours = md.DayLocator(interval=2)  # mark every day at 00min
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.gca().set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index) - 1])
    plt.gca().xaxis.set_major_formatter(dateFmt)
    plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    plt.ylabel('Mass conc.(μgm⁻³)', fontsize=14)
    plt.rc('ytick', labelsize=12)
    plt.rc('xtick', labelsize=12)
    plt.yticks(fontsize=16)
    plt.xticks(fontsize=16)
    sc=plt.scatter(psd_dataframe_upper_mass.index, psd_dataframe_upper_mass.Cn_mass, c=zeta_law.zeta_law, cmap='Paired', marker='.', s=12)
    cbaxes = fig.add_axes([0.15, 0.91, 0.72, 0.01])
    cbar = plt.colorbar(sc,cax=cbaxes,orientation='horizontal')
    cbar.mappable.set_clim(-6, 2)
    cbar.set_label('z/L', fontsize=14, labelpad=-50)

    plt.figure()
    plt.scatter(zeta_law.zeta_law, u_star_law.u_star_law, c=psd_dataframe_upper_mass.Cn_mass,)
    plt.
    cbar = plt.colorbar(sc,locator = ticker.LogLocator())
    cbar.set_label('Mass conc.(μgm⁻³)', fontsize=25, labelpad=-50, rotation=270)


    labels_intervals=np.sort(u_star_law.intervals.unique())
    labels_intervals=labels_intervals[0:-1]


    labels_intervals_zeta=np.sort(zeta_law.intervals.unique())
    labels_intervals_zeta=labels_intervals_zeta[0:-1]
    el0=np.sort(zeta_law.intervals.unique())[0]
    el1=np.sort(zeta_law.intervals.unique())[1]
    el3=np.sort(zeta_law.intervals.unique())[3]
    el4=np.sort(zeta_law.intervals.unique())[4]
    labels_intervals_zeta[0]=el4
    labels_intervals_zeta[1]=el3
    labels_intervals_zeta[3]=el1
    labels_intervals_zeta[4]=el0

    plot_mean_PSD_flux_per_interval_u_star_all_wind_sectors('F_diffusive per zeta', 'dN/dlogd (# m⁻²s⁻¹)',
                                                                F_diffusive_nb_wd_zeta_avg_dlogd_pos, diameters,
                                                                labels_intervals_zeta, 'log_mean',
                                                                path_folder, 'F_diff_DN_dlogd_upper_fidas_wd_zeta_mean')




    plot_specific_mean_PSD_per_interval_u_star_all_wind_sectors('Upper_fidas_z/L', 'dN/dlogd (# m⁻³)',
                                                                psd_dataframe_upper_wd_zeta_avg_dlogd, diameters,
                                                                labels_intervals_zeta, 'log_mean',
                                                                path_folder, 'PSD_DN_dlogd_upper_fidas_wd_zeta_mean')

    plot_specific_mean_PSD_per_interval_u_star_all_wind_sectors('Upper_fidas_z/L','Norm. dN/dlogd',psd_dataframe_upper_wd_zeta_avg_dlogd_norm, diameters,
                                                                labels_intervals_zeta, 'log_mean',
                                                                path_folder, 'PSD_norm_DN_dlogd_upper_fidas_wd_zeta_mean')

    plot_specific_mean_PSD_per_interval_u_star_all_wind_sectors('Upper_fidas_z/L','dM/dlogd (μgm⁻³)',psd_dataframe_upper_mass_wd_zeta_avg_dlogd, diameters,
                                                                labels_intervals_zeta, 'log_mean',
                                                                path_folder, 'PSD_DM_dlogd_upper_fidas_wd_zeta_mean')

    plot_specific_mean_PSD_per_interval_u_star_all_wind_sectors('Upper_fidas_z/L','Norm. dM/dlogd',psd_dataframe_upper_mass_wd_zeta_avg_dlogd_norm, diameters,
                                                                labels_intervals_zeta, 'log_mean',
                                                                path_folder, 'PSD_norm_DM_dlogd_upper_fidas_wd_zeta_mean')


    plot_specific_mean_PSD_per_interval_u_star_all_wind_sectors('Lower_fidas_z/L', 'dN/dlogd (# m⁻³)',
                                                                psd_dataframe_lower_wd_zeta_avg_dlogd, diameters,
                                                                labels_intervals_zeta, 'log_mean',
                                                                path_folder, 'PSD_DN_dlogd_lower_fidas_wd_zeta_mean')

    plot_specific_mean_PSD_per_interval_u_star_all_wind_sectors('Lower_fidas_z/L','Norm. dN/dlogd',psd_dataframe_lower_wd_zeta_avg_dlogd_norm, diameters,
                                                                labels_intervals_zeta, 'log_mean',
                                                                path_folder, 'PSD_norm_DN_dlogd_lower_fidas_wd_zeta_mean')

    plot_specific_mean_PSD_per_interval_u_star_all_wind_sectors('Lower_fidas_z/L','dM/dlogd (μgm⁻³)',psd_dataframe_lower_mass_wd_zeta_avg_dlogd, diameters,
                                                                labels_intervals_zeta, 'log_mean',
                                                                path_folder, 'PSD_DM_dlogd_lower_fidas_wd_zeta_mean')

    plot_specific_mean_PSD_per_interval_u_star_all_wind_sectors('Lower_fidas_z/L','Norm. dM/dlogd',psd_dataframe_lower_mass_wd_zeta_avg_dlogd_norm, diameters,
                                                                labels_intervals_zeta, 'log_mean',
                                                                path_folder, 'PSD_norm_DM_dlogd_lower_fidas_wd_zeta_mean')


    for i in range(len(limits_sectors)):
        plot_mean_PSD_per_interval_u_star_per_wind_sector(limits_sectors_labels[i], psd_dataframe_upper_wd_u_star_avg_dlogd[i],
                                       psd_dataframe_upper_wd_u_star_avg_dlogd_norm[i],
                                       psd_dataframe_upper_mass_wd_u_star_avg_dlogd[i],
                                       psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm[i], diameters,labels_intervals, path_folder, 'test')


    plot_specific_mean_PSD_per_interval_u_star_all_wind_sectors('Upper_fidas','dN/dlogd (# m⁻³)',psd_dataframe_upper_wd_u_star_avg_dlogd, diameters,
                                                                labels_intervals, 'log_mean',
                                                                path_folder, 'PSD_DN_dlogd_upper_fidas_wd_mean')
    plot_specific_mean_PSD_per_interval_u_star_all_wind_sectors('Lower_fidas', 'dN/dlogd (# m⁻³)',
                                                                psd_dataframe_lower_wd_u_star_avg_dlogd, diameters,
                                                                labels_intervals, 'log_mean',
                                                                path_folder, 'PSD_DN_dlogd_lower_fidas_wd_mean')

    plot_specific_mean_PSD_per_interval_u_star_all_wind_sectors('Upper_fidas','Norm. dN/dlogd',psd_dataframe_upper_wd_u_star_avg_dlogd_norm, diameters,
                                                                labels_intervals, 'log_mean',
                                                                path_folder, 'PSD_norm_DN_dlogd_upper_fidas_wd_mean')
    plot_specific_mean_PSD_per_interval_u_star_all_wind_sectors('Lower_fidas','Norm. dN/dlogd',psd_dataframe_lower_wd_u_star_avg_dlogd_norm, diameters,
                                                                labels_intervals, 'log_mean',
                                                                path_folder, 'PSD_norm_DN_dlogd_lower_fidas_wd_mean')
    plot_specific_mean_PSD_per_interval_u_star_all_wind_sectors('Upper_fidas','Norm. dN/dlogd',psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim, diameters,
                                                                labels_intervals, 'log_mean',
                                                                path_folder, 'PSD_norm_DN_dlogd_upper_fidas_wd_mean_lim')
    plot_specific_mean_PSD_per_interval_u_star_all_wind_sectors('Lower_fidas','Norm. dN/dlogd',psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, diameters,
                                                                labels_intervals, 'log_mean',
                                                                path_folder, 'PSD_norm_DN_dlogd_lower_fidas_wd_mean_lim')


    plot_specific_mean_PSD_per_interval_u_star_all_wind_sectors('Upper_fidas','dM/dlogd (μgm⁻³)',psd_dataframe_upper_mass_wd_u_star_avg_dlogd, diameters,
                                                                labels_intervals, 'log_mean',
                                                                path_folder, 'PSD_DM_dlogd_upper_fidas_wd_mean')
    plot_specific_mean_PSD_per_interval_u_star_all_wind_sectors('Upper_fidas','Norm. dM/dlogd',psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm, diameters,
                                                                labels_intervals, 'log_mean',
                                                                path_folder, 'PSD_norm_DM_dlogd_upper_fidas_wd_mean')

    plot_specific_mean_PSD_per_interval_u_star_all_wind_sectors('Upper_fidas','Norm. dM/dlogd',psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim, diameters,
                                                                labels_intervals, 'log_mean',
                                                                path_folder, 'PSD_norm_DM_dlogd_upper_fidas_wd_mean_lim')



    #We calculate the mean of PSD of whole campaign
    psd_dataframe_upper_mass_dlogd, psd_dataframe_upper_mass_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
        psd_dataframe_upper_mass, dlogd, only_normalization=True, last_col=True,limit_PSD=False)
    psd_dataframe_upper_dlogd, psd_dataframe_upper_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
        psd_dataframe_upper, dlogd, only_normalization=True, last_col=True,limit_PSD=False)

    #We calculate the mean of PSD of whole campaign removing first 8 bins
    psd_dataframe_upper_mass_dlogd_lim, psd_dataframe_upper_mass_dlogd_norm_lim,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
        psd_dataframe_upper_mass, dlogd, only_normalization=True, last_col=True,limit_PSD=True)
    psd_dataframe_upper_dlogd_lim, psd_dataframe_upper_dlogd_norm_lim,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
        psd_dataframe_upper, dlogd, only_normalization=True, last_col=True,limit_PSD=True)

    #We calculate the mean of PSD of whole campaign
    psd_dataframe_lower_mass_dlogd, psd_dataframe_lower_mass_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
        psd_dataframe_lower_mass, dlogd, only_normalization=True, last_col=True,limit_PSD=False)
    psd_dataframe_lower_dlogd, psd_dataframe_lower_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
        psd_dataframe_lower, dlogd, only_normalization=True, last_col=True,limit_PSD=False)

    #We calculate the mean of PSD of whole campaign removing first 8 bins
    psd_dataframe_lower_mass_dlogd_lim, psd_dataframe_lower_mass_dlogd_norm_lim,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
        psd_dataframe_lower_mass, dlogd, only_normalization=True, last_col=True,limit_PSD=True)
    psd_dataframe_lower_dlogd_lim, psd_dataframe_lower_dlogd_norm_lim,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
        psd_dataframe_lower, dlogd, only_normalization=True, last_col=True,limit_PSD=True)




    plot_PSD_all_timesteps_limit_norm('Fidas_upper, All u* & Wind.dir.', u_star_law.dropna(), psd_dataframe_upper_dlogd,
                                      psd_dataframe_upper_dlogd_norm,
                                      psd_dataframe_upper_dlogd_norm_lim.dropna(axis=1, how='all'),
                                      psd_dataframe_upper_mass_dlogd,
                                      psd_dataframe_upper_mass_dlogd_norm,psd_dataframe_upper_mass_dlogd_norm_lim.dropna(axis=1, how='all'), diameters, 'log_mean',
                                      path_folder, 'upper_fidas_all_u*_winddir_norm')

    plot_PSD_together_specific_timesteps('Fidas_upper, All u* & Wind.dir.', u_star_law.dropna(),
                                         psd_dataframe_upper_dlogd.dropna(axis=1, how='all'),
                                         psd_dataframe_upper_dlogd_norm.dropna(axis=1, how='all'),
                                         psd_dataframe_upper_mass_dlogd.dropna(axis=1, how='all'),
                                         psd_dataframe_upper_mass_dlogd_norm.dropna(axis=1, how='all'), diameters.iloc[8:,:], 'log_mean',
                                         path_folder, 'Upper_fidas_all_u*andwd')
    plot_PSD_together_specific_timesteps('Fidas_lower, All u* & Wind.dir.', u_star_law.dropna(),
                                         psd_dataframe_lower_dlogd.dropna(),
                                         psd_dataframe_lower_dlogd_norm.dropna(),
                                         psd_dataframe_lower_mass_dlogd.dropna(),
                                         psd_dataframe_lower_mass_dlogd_norm.dropna(), diameters.iloc[8:,:], 'log_mean',
                                         path_folder, 'Lower_fidas_all_u*wd')

    # Mean
    psd_dataframe_upper_nb_avg_dlogd, psd_dataframe_upper_nb_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(psd_dataframe_upper, dlogd, only_normalization=False,
                                                                   last_col=True,limit_PSD=False)
    psd_dataframe_upper_mass_avg_dlogd, psd_dataframe_upper_mass_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(psd_dataframe_upper_mass, dlogd, only_normalization=False,
                                                                   last_col=True,limit_PSD=False)
    psd_dataframe_lower_nb_avg_dlogd, psd_dataframe_lower_nb_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(psd_dataframe_lower, dlogd, only_normalization=False,
                                                                   last_col=True,limit_PSD=False)
    psd_dataframe_lower_mass_avg_dlogd, psd_dataframe_lower_mass_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(psd_dataframe_lower_mass, dlogd, only_normalization=False,
                                                                   last_col=True,limit_PSD=False)

    # Median
    psd_dataframe_upper_nb_median_dlogd, psd_dataframe_upper_nb_median_dlogd_norm = PSD_median(psd_dataframe_upper, dlogd,last_col=True)
    psd_dataframe_upper_mass_median_dlogd, psd_dataframe_upper_mass_median_dlogd_norm = PSD_median(psd_dataframe_upper_mass, dlogd,last_col=True)
    psd_dataframe_lower_nb_median_dlogd, psd_dataframe_lower_nb_median_dlogd_norm = PSD_median(psd_dataframe_lower, dlogd,last_col=True)
    psd_dataframe_lower_mass_median_dlogd, psd_dataframe_lower_mass_median_dlogd_norm = PSD_median(psd_dataframe_lower_mass, dlogd,last_col=True)


    # Percentile 10
    psd_dataframe_upper_nb_p10_dlogd, psd_dataframe_upper_nb_p10_dlogd_norm = PSD_P10(psd_dataframe_upper, dlogd,last_col=True)
    psd_dataframe_upper_mass_p10_dlogd, psd_dataframe_upper_mass_p10_dlogd_norm = PSD_P10(psd_dataframe_upper_mass, dlogd,last_col=True)
    psd_dataframe_lower_nb_p10_dlogd, psd_dataframe_lower_nb_p10_dlogd_norm = PSD_P10(psd_dataframe_lower, dlogd,last_col=True)
    psd_dataframe_lower_mass_p10_dlogd, psd_dataframe_lower_mass_p10_dlogd_norm = PSD_P10(psd_dataframe_lower_mass, dlogd,last_col=True)


    # Percentile 90
    psd_dataframe_upper_nb_p90_dlogd, psd_dataframe_upper_nb_p90_dlogd_norm = PSD_P90(psd_dataframe_upper, dlogd,last_col=True)
    psd_dataframe_upper_mass_p90_dlogd, psd_dataframe_upper_mass_p90_dlogd_norm = PSD_P90(psd_dataframe_upper_mass, dlogd,last_col=True)
    psd_dataframe_lower_nb_p90_dlogd, psd_dataframe_lower_nb_p90_dlogd_norm = PSD_P90(psd_dataframe_lower, dlogd,last_col=True)
    psd_dataframe_lower_mass_p90_dlogd, psd_dataframe_lower_mass_p90_dlogd_norm = PSD_P90(psd_dataframe_lower_mass, dlogd,last_col=True)

    mean_log_diam = (diameters.diam_max - diameters.diam_min) / (np.log(diameters.diam_max) - np.log(diameters.diam_min))

    #We plot the PSD calculating averages, median and percentiles taking into account each bin
    def plot_PSD_together_upper_lower_per_bin():

        fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,
                                                      gridspec_kw={'hspace': 0.07})
        #mean_log_diam=diameters.diam_mean
        # Subplot particles
        ax1.plot(mean_log_diam, psd_dataframe_upper_nb_avg_dlogd, '.-', markersize=4, label='Mean upper fidas',
                 color='red')
        ax1.plot(mean_log_diam, psd_dataframe_upper_nb_median_dlogd, '.-', markersize=4,
                 label='Median upper fidas', color='green')
        ax1.plot(mean_log_diam, psd_dataframe_upper_nb_p10_dlogd, '.-', markersize=4,
                 label='Percentile 10 upper fidas', color='blue')
        ax1.plot(mean_log_diam, psd_dataframe_upper_nb_p90_dlogd, '.-', markersize=4,
                 label='Percentile 90 upper fidas', color='purple')

        ax1.plot(mean_log_diam, psd_dataframe_lower_nb_avg_dlogd, '*--', markersize=4,
                 label='Mean lower fidas', color='darkred')
        ax1.plot(mean_log_diam, psd_dataframe_lower_nb_median_dlogd, '*--', markersize=4,
                 label='Median lower fidas', color='darkgreen')
        ax1.plot(mean_log_diam, psd_dataframe_lower_nb_p10_dlogd, '*--', markersize=4,
                 label='Percentile 10 lower fidas', color='darkblue')
        ax1.plot(mean_log_diam, psd_dataframe_lower_nb_p90_dlogd, '*--', markersize=4,
                 label='Percentile 90 lower fidas', color='violet')

        handles, labels = ax1.get_legend_handles_labels()
        handles = [handles[0], handles[4], handles[1], handles[5], handles[2], handles[6], handles[3], handles[7]]
        labels = [labels[0], labels[4], labels[1], labels[5], labels[2], labels[6], labels[3], labels[7]]
        # plt.ylim(-20, 40) #the maximum is around 27m/s
        ax1.legend(handles,labels,loc='upper center',
                   bbox_to_anchor=(1.1, 1.3),fontsize=14, fancybox=False, shadow=False, ncol=4)
        ax1.set_ylabel('dN/dlogd (# m⁻³)', fontsize=18,labelpad=-1)
        #ax1.set_ylim(bottom=1 * pow(10, 3), top=4 * pow(10, 8))
        # ax1.set_xlabel('Mean diameter', fontsize=16)
        plt.rc('ytick', labelsize=16)
        ax1.grid(b=True, which='major', color='k', linestyle='-')
        ax1.grid(b=True, which='minor', color='grey', linestyle='--')
        ax1.yaxis.set_minor_locator(AutoMinorLocator())
        ax1.set_xscale('log')
        ax1.set_yscale('log')

        # Subplot particles
        ax2.plot(mean_log_diam, psd_dataframe_upper_nb_avg_dlogd_norm, '.-', markersize=4,
                 label='Mean upper fidas', color='red')
        ax2.plot(mean_log_diam, psd_dataframe_upper_nb_median_dlogd_norm, '.-', markersize=4,
                 label='Median upper fidas', color='green')
        ax2.plot(mean_log_diam, psd_dataframe_upper_nb_p10_dlogd_norm, '.-', markersize=4,
                 label='Percentile 10 upper fidas', color='blue')
        ax2.plot(mean_log_diam, psd_dataframe_upper_nb_p90_dlogd_norm, '.-', markersize=4,
                 label='Percentile 90 upper fidas', color='purple')

        ax2.plot(mean_log_diam, psd_dataframe_lower_nb_avg_dlogd_norm, '*--', markersize=4,
                 label='Mean lower fidas', color='darkred')
        ax2.plot(mean_log_diam, psd_dataframe_lower_nb_median_dlogd_norm, '*--', markersize=4,
                 label='Median lower fidas', color='darkgreen')
        ax2.plot(mean_log_diam, psd_dataframe_lower_nb_p10_dlogd_norm, '*--', markersize=4,
                 label='Percentile 10 lower fidas', color='darkblue')
        ax2.plot(mean_log_diam, psd_dataframe_lower_nb_p90_dlogd_norm, '*--', markersize=4,
                 label='Percentile 90 lower fidas', color='violet')
        # plt.ylim(-20, 40) #the maximum is around 27m/s
        # ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
        ax2.set_ylabel('Norm. dN/dlogd', fontsize=18,labelpad=-1)
        #ax2.set_ylim(bottom=1 * pow(10, -5), top=0.2)
        # ax1.set_ylim(bottom=0, top = 13)
        # ax1.set_xlabel('Mean diameter', fontsize=16)
        plt.rc('ytick', labelsize=16)
        ax2.grid(b=True, which='major', color='k', linestyle='-')
        ax2.grid(b=True, which='minor', color='grey', linestyle='--')
        ax2.yaxis.set_minor_locator(AutoMinorLocator())
        ax2.set_xscale('log')
        ax2.set_yscale('log')

        # Subplot mass
        ax3.plot(mean_log_diam, psd_dataframe_upper_mass_avg_dlogd, '.-', markersize=4,
                 label='Mean upper fidas', color='red')
        ax3.plot(mean_log_diam, psd_dataframe_upper_mass_median_dlogd, '.-', markersize=4,
                 label='Median upper fidas', color='green')
        ax3.plot(mean_log_diam, psd_dataframe_upper_mass_p10_dlogd, '.-', markersize=4,
                 label='Percentile 10 upper fidas', color='blue')
        ax3.plot(mean_log_diam, psd_dataframe_upper_mass_p90_dlogd, '.-', markersize=4,
                 label='Percentile 90 upper fidas', color='purple')

        ax3.plot(mean_log_diam, psd_dataframe_lower_mass_avg_dlogd, '*--', markersize=4,
                 label='Mean lower fidas', color='darkred')
        ax3.plot(mean_log_diam, psd_dataframe_lower_mass_median_dlogd, '*--', markersize=4,
                 label='Median lower fidas', color='darkgreen')
        ax3.plot(mean_log_diam, psd_dataframe_lower_mass_p10_dlogd, '*--', markersize=4,
                 label='Percentile 10 lower fidas', color='darkblue')
        ax3.plot(mean_log_diam, psd_dataframe_lower_mass_p90_dlogd, '*--', markersize=4,
                 label='Percentile 90 lower fidas', color='violet')
        # plt.ylim(-20, 40) #the maximum is around 27m/s
        # ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
        ax3.set_ylabel('dM/dlogd (μgm⁻³)', fontsize=18,labelpad=-1)
        #ax3.set_ylim(bottom=1 * pow(10, -2), top=50 * pow(10, 3))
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
        ax4.plot(mean_log_diam, psd_dataframe_upper_mass_avg_dlogd_norm, '.-', markersize=4,
                 label='Mean upper fidas', color='red')
        ax4.plot(mean_log_diam, psd_dataframe_upper_mass_median_dlogd_norm, '.-', markersize=4,
                 label='Median upper fidas', color='green')
        ax4.plot(mean_log_diam, psd_dataframe_upper_mass_p10_dlogd_norm, '.-', markersize=4,
                 label='Percentile 10 upper fidas', color='blue')
        ax4.plot(mean_log_diam, psd_dataframe_upper_mass_p90_dlogd_norm, '.-', markersize=4,
                 label='Percentile 90 upper fidas', color='purple')

        ax4.plot(mean_log_diam, psd_dataframe_lower_mass_avg_dlogd_norm, '*--', markersize=4,
                 label='Mean lower fidas', color='darkred')
        ax4.plot(mean_log_diam, psd_dataframe_lower_mass_median_dlogd_norm, '*--', markersize=4,
                 label='Median lower fidas', color='darkgreen')
        ax4.plot(mean_log_diam, psd_dataframe_lower_mass_p10_dlogd_norm, '*--', markersize=4,
                 label='Percentile 10 lower fidas', color='darkblue')
        ax4.plot(mean_log_diam, psd_dataframe_lower_mass_p90_dlogd_norm, '*--', markersize=4,
                 label='Percentile 90 lower fidas', color='violet')

        # plt.ylim(-20, 40) #the maximum is around 27m/s
        #ax4.legend(framealpha=1, frameon=True, fontsize=13, markerscale=2, loc='best')
        ax4.set_ylabel('Norm. dM/dlogd', fontsize=18,labelpad=-1)
        #ax4.set_ylim(bottom=0.5 * pow(10, -6), top=9 * pow(10, -2))
        # ax1.set_ylim(bottom=0, top = 13)
        ax4.set_xlabel('Mean diameter (µm)', fontsize=18)
        plt.rc('ytick', labelsize=16)
        ax4.grid(b=True, which='major', color='k', linestyle='-')
        ax4.grid(b=True, which='minor', color='grey', linestyle='--')
        ax4.yaxis.set_minor_locator(AutoMinorLocator())
        ax4.set_xscale('log')
        ax4.set_yscale('log')
        ax4.tick_params(axis='x', labelsize=16)

        name = '/PSD_agrupation_upper_and_lower.png'
        fig2.set_size_inches(13, 9)
        fig2.savefig(path_folder + name)


    plot_PSD_together_upper_lower_per_bin()

    psd_dataframe_upper_vol = PSD_in_volume(psd_dataframe_upper, diameters, type_mean_diam='log_mean')
    psd_dataframe_lower_vol = PSD_in_volume(psd_dataframe_lower, diameters, type_mean_diam='log_mean')

    nb_weighted_diameter_upper = nb_weighted_diameter(psd_dataframe_upper, diameters, type_mean_diam='log_mean')
    nb_weighted_diameter_lower = nb_weighted_diameter(psd_dataframe_lower, diameters, type_mean_diam='log_mean')

    vol_weighted_diameter_upper = vol_weighted_diameter(psd_dataframe_upper_vol, diameters, type_mean_diam='log_mean')
    vol_weighted_diameter_lower = vol_weighted_diameter(psd_dataframe_lower_vol, diameters, type_mean_diam='log_mean')

    #We calculate the median and percentiles 10 and 90 of the volume weighted diameter for upper fidas
    vol_weighted_diameter_upper_median=vol_weighted_diameter_upper.quantile(0.5,interpolation='nearest')
    psd_dataframe_upper_nb_median=psd_dataframe_upper.loc[vol_weighted_diameter_upper[vol_weighted_diameter_upper == vol_weighted_diameter_upper_median].index]
    psd_dataframe_upper_nb_median_dlogd = psd_dataframe_upper_nb_median.iloc[0,0:(psd_dataframe_upper_nb_median.shape[1]-1)] / dlogd
    psd_dataframe_upper_nb_median_dlogd_norm = psd_dataframe_upper_nb_median_dlogd/psd_dataframe_upper_nb_median_dlogd.sum()
    psd_dataframe_upper_mass_median=psd_dataframe_upper_mass.loc[vol_weighted_diameter_upper[vol_weighted_diameter_upper == vol_weighted_diameter_upper_median].index]
    psd_dataframe_upper_mass_median_dlogd = psd_dataframe_upper_mass_median.iloc[0,0:(psd_dataframe_upper_mass_median.shape[1]-1)] / dlogd
    psd_dataframe_upper_mass_median_dlogd_norm = psd_dataframe_upper_mass_median_dlogd/psd_dataframe_upper_mass_median_dlogd.sum()

    ###Interpolation='nearest' allows to select the closest value to the percentile 0.1 and only use a single PSD instead of doing an average of two
    vol_weighted_diameter_upper_p10=vol_weighted_diameter_upper.quantile(0.1, interpolation='nearest')
    psd_dataframe_upper_nb_p10=psd_dataframe_upper.loc[vol_weighted_diameter_upper[vol_weighted_diameter_upper == vol_weighted_diameter_upper_p10].index]
    psd_dataframe_upper_nb_p10_dlogd = psd_dataframe_upper_nb_p10.iloc[0,0:(psd_dataframe_upper_nb_p10.shape[1]-1)] / dlogd
    psd_dataframe_upper_nb_p10_dlogd_norm = psd_dataframe_upper_nb_p10_dlogd/psd_dataframe_upper_nb_p10_dlogd.sum()
    psd_dataframe_upper_mass_p10 = psd_dataframe_upper_mass.loc[vol_weighted_diameter_upper[vol_weighted_diameter_upper == vol_weighted_diameter_upper_p10].index]
    psd_dataframe_upper_mass_p10_dlogd = psd_dataframe_upper_mass_p10.iloc[0,0:(psd_dataframe_upper_mass_p10.shape[1] - 1)] / dlogd
    psd_dataframe_upper_mass_p10_dlogd_norm = psd_dataframe_upper_mass_p10_dlogd / psd_dataframe_upper_mass_p10_dlogd.sum()

    vol_weighted_diameter_upper_p90=vol_weighted_diameter_upper.quantile(0.9, interpolation='nearest')
    psd_dataframe_upper_nb_p90=psd_dataframe_upper.loc[vol_weighted_diameter_upper[vol_weighted_diameter_upper == vol_weighted_diameter_upper_p90].index]
    psd_dataframe_upper_nb_p90_dlogd = psd_dataframe_upper_nb_p90.iloc[0,0:(psd_dataframe_upper_nb_p90.shape[1]-1)] / dlogd
    psd_dataframe_upper_nb_p90_dlogd_norm = psd_dataframe_upper_nb_p90_dlogd/psd_dataframe_upper_nb_p90_dlogd.sum()
    psd_dataframe_upper_mass_p90=psd_dataframe_upper_mass.loc[vol_weighted_diameter_upper[vol_weighted_diameter_upper == vol_weighted_diameter_upper_p90].index]
    psd_dataframe_upper_mass_p90_dlogd = psd_dataframe_upper_mass_p90.iloc[0,0:(psd_dataframe_upper_mass_p90.shape[1]-1)] / dlogd
    psd_dataframe_upper_mass_p90_dlogd_norm = psd_dataframe_upper_mass_p90_dlogd/psd_dataframe_upper_mass_p90_dlogd.sum()

    #We calculate the median and percentiles 10 and 90 of the volume weighted diameter for lower fidas
    vol_weighted_diameter_lower_median=vol_weighted_diameter_lower.quantile(0.5,interpolation='nearest')
    psd_dataframe_lower_nb_median = psd_dataframe_lower.loc[vol_weighted_diameter_lower[vol_weighted_diameter_lower == vol_weighted_diameter_lower_median].index]
    psd_dataframe_lower_nb_median_dlogd = psd_dataframe_lower_nb_median.iloc[0,
                                          0:(psd_dataframe_lower_nb_median.shape[1] - 1)] / dlogd
    psd_dataframe_lower_nb_median_dlogd_norm = psd_dataframe_lower_nb_median_dlogd / psd_dataframe_lower_nb_median_dlogd.sum()
    psd_dataframe_lower_mass_median = psd_dataframe_lower_mass.loc[vol_weighted_diameter_lower[vol_weighted_diameter_lower == vol_weighted_diameter_lower_median].index]
    psd_dataframe_lower_mass_median_dlogd = psd_dataframe_lower_mass_median.iloc[0,
                                          0:(psd_dataframe_lower_mass_median.shape[1] - 1)] / dlogd
    psd_dataframe_lower_mass_median_dlogd_norm = psd_dataframe_lower_mass_median_dlogd / psd_dataframe_lower_mass_median_dlogd.sum()

    vol_weighted_diameter_lower_p10=vol_weighted_diameter_lower.quantile(0.1,interpolation='nearest')
    psd_dataframe_lower_nb_p10 = psd_dataframe_lower.loc[vol_weighted_diameter_lower[vol_weighted_diameter_lower == vol_weighted_diameter_lower_p10].index]
    psd_dataframe_lower_nb_p10_dlogd = psd_dataframe_lower_nb_p10.iloc[0,0:(psd_dataframe_lower_nb_p10.shape[1] - 1)] / dlogd
    psd_dataframe_lower_nb_p10_dlogd_norm = psd_dataframe_lower_nb_p10_dlogd / psd_dataframe_lower_nb_p10_dlogd.sum()
    psd_dataframe_lower_mass_p10 = psd_dataframe_lower_mass.loc[vol_weighted_diameter_lower[vol_weighted_diameter_lower == vol_weighted_diameter_lower_p10].index]
    psd_dataframe_lower_mass_p10_dlogd = psd_dataframe_lower_mass_p10.iloc[0,0:(psd_dataframe_lower_mass_p10.shape[1] - 1)] / dlogd
    psd_dataframe_lower_mass_p10_dlogd_norm = psd_dataframe_lower_mass_p10_dlogd / psd_dataframe_lower_mass_p10_dlogd.sum()

    vol_weighted_diameter_lower_p90=vol_weighted_diameter_lower.quantile(0.9,interpolation='nearest')
    psd_dataframe_lower_nb_p90 = psd_dataframe_lower.loc[vol_weighted_diameter_lower[vol_weighted_diameter_lower == vol_weighted_diameter_lower_p90].index]
    psd_dataframe_lower_nb_p90_dlogd = psd_dataframe_lower_nb_p90.iloc[0,0:(psd_dataframe_lower_nb_p90.shape[1] - 1)] / dlogd
    psd_dataframe_lower_nb_p90_dlogd_norm = psd_dataframe_lower_nb_p90_dlogd / psd_dataframe_lower_nb_p90_dlogd.sum()
    psd_dataframe_lower_mass_p90 = psd_dataframe_lower_mass.loc[vol_weighted_diameter_lower[vol_weighted_diameter_lower == vol_weighted_diameter_lower_p90].index]
    psd_dataframe_lower_mass_p90_dlogd = psd_dataframe_lower_mass_p90.iloc[0,0:(psd_dataframe_lower_mass_p90.shape[1] - 1)] / dlogd
    psd_dataframe_lower_mass_p90_dlogd_norm = psd_dataframe_lower_mass_p90_dlogd / psd_dataframe_lower_mass_p90_dlogd.sum()

    #We plot the PSD calculating median and percentiles according to volume weighted diameter
    def plot_PSD_together_upper_lower_whole_dist():

        fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,
                                                      gridspec_kw={'hspace': 0.07})
        #mean_log_diam=diameters.diam_mean
        # Subplot particles
        ax1.plot(mean_log_diam, psd_dataframe_upper_nb_avg_dlogd, '.-', markersize=4, label='Mean upper fidas',
                 color='red')
        ax1.plot(mean_log_diam, psd_dataframe_upper_nb_median_dlogd, '.-', markersize=4,
                 label='Median upper fidas', color='green')
        ax1.plot(mean_log_diam, psd_dataframe_upper_nb_p10_dlogd, '.-', markersize=4,
                 label='Percentile 10 upper fidas', color='blue')
        ax1.plot(mean_log_diam, psd_dataframe_upper_nb_p90_dlogd, '.-', markersize=4,
                 label='Percentile 90 upper fidas', color='purple')

        ax1.plot(mean_log_diam, psd_dataframe_lower_nb_avg_dlogd, '*--', markersize=4,
                 label='Mean lower fidas', color='darkred')
        ax1.plot(mean_log_diam, psd_dataframe_lower_nb_median_dlogd, '*--', markersize=4,
                 label='Median lower fidas', color='darkgreen')
        ax1.plot(mean_log_diam, psd_dataframe_lower_nb_p10_dlogd, '*--', markersize=4,
                 label='Percentile 10 lower fidas', color='darkblue')
        ax1.plot(mean_log_diam, psd_dataframe_lower_nb_p90_dlogd, '*--', markersize=4,
                 label='Percentile 90 lower fidas', color='violet')

        handles, labels = ax1.get_legend_handles_labels()
        handles = [handles[0], handles[4], handles[1], handles[5], handles[2], handles[6], handles[3], handles[7]]
        labels = [labels[0], labels[4], labels[1], labels[5], labels[2], labels[6], labels[3], labels[7]]
        # plt.ylim(-20, 40) #the maximum is around 27m/s
        ax1.legend(handles,labels,loc='upper center',
                   bbox_to_anchor=(1.1, 1.3),fontsize=14, fancybox=False, shadow=False, ncol=4)
        ax1.set_ylabel('dN/dlogd (# m⁻³)', fontsize=18,labelpad=-1)
        #ax1.set_ylim(bottom=1 * pow(10, 3), top=4 * pow(10, 8))
        # ax1.set_xlabel('Mean diameter', fontsize=16)
        plt.rc('ytick', labelsize=16)
        ax1.grid(b=True, which='major', color='k', linestyle='-')
        ax1.grid(b=True, which='minor', color='grey', linestyle='--')
        ax1.yaxis.set_minor_locator(AutoMinorLocator())
        ax1.set_xscale('log')
        ax1.set_yscale('log')

        # Subplot particles
        ax2.plot(mean_log_diam, psd_dataframe_upper_nb_avg_dlogd_norm, '.-', markersize=4,
                 label='Mean upper fidas', color='red')
        ax2.plot(mean_log_diam, psd_dataframe_upper_nb_median_dlogd_norm, '.-', markersize=4,
                 label='Median upper fidas', color='green')
        ax2.plot(mean_log_diam, psd_dataframe_upper_nb_p10_dlogd_norm, '.-', markersize=4,
                 label='Percentile 10 upper fidas', color='blue')
        ax2.plot(mean_log_diam, psd_dataframe_upper_nb_p90_dlogd_norm, '.-', markersize=4,
                 label='Percentile 90 upper fidas', color='purple')

        ax2.plot(mean_log_diam, psd_dataframe_lower_nb_avg_dlogd_norm, '*--', markersize=4,
                 label='Mean lower fidas', color='darkred')
        ax2.plot(mean_log_diam, psd_dataframe_lower_nb_median_dlogd_norm, '*--', markersize=4,
                 label='Median lower fidas', color='darkgreen')
        ax2.plot(mean_log_diam, psd_dataframe_lower_nb_p10_dlogd_norm, '*--', markersize=4,
                 label='Percentile 10 lower fidas', color='darkblue')
        ax2.plot(mean_log_diam, psd_dataframe_lower_nb_p90_dlogd_norm, '*--', markersize=4,
                 label='Percentile 90 lower fidas', color='violet')
        # plt.ylim(-20, 40) #the maximum is around 27m/s
        # ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
        ax2.set_ylabel('Norm. dN/dlogd', fontsize=18,labelpad=-1)
        #ax2.set_ylim(bottom=1 * pow(10, -5), top=0.2)
        # ax1.set_ylim(bottom=0, top = 13)
        # ax1.set_xlabel('Mean diameter', fontsize=16)
        plt.rc('ytick', labelsize=16)
        ax2.grid(b=True, which='major', color='k', linestyle='-')
        ax2.grid(b=True, which='minor', color='grey', linestyle='--')
        ax2.yaxis.set_minor_locator(AutoMinorLocator())
        ax2.set_xscale('log')
        ax2.set_yscale('log')

        # Subplot mass
        ax3.plot(mean_log_diam, psd_dataframe_upper_mass_avg_dlogd, '.-', markersize=4,
                 label='Mean upper fidas', color='red')
        ax3.plot(mean_log_diam, psd_dataframe_upper_mass_median_dlogd, '.-', markersize=4,
                 label='Median upper fidas', color='green')
        ax3.plot(mean_log_diam, psd_dataframe_upper_mass_p10_dlogd, '.-', markersize=4,
                 label='Percentile 10 upper fidas', color='blue')
        ax3.plot(mean_log_diam, psd_dataframe_upper_mass_p90_dlogd, '.-', markersize=4,
                 label='Percentile 90 upper fidas', color='purple')

        ax3.plot(mean_log_diam, psd_dataframe_lower_mass_avg_dlogd, '*--', markersize=4,
                 label='Mean lower fidas', color='darkred')
        ax3.plot(mean_log_diam, psd_dataframe_lower_mass_median_dlogd, '*--', markersize=4,
                 label='Median lower fidas', color='darkgreen')
        ax3.plot(mean_log_diam, psd_dataframe_lower_mass_p10_dlogd, '*--', markersize=4,
                 label='Percentile 10 lower fidas', color='darkblue')
        ax3.plot(mean_log_diam, psd_dataframe_lower_mass_p90_dlogd, '*--', markersize=4,
                 label='Percentile 90 lower fidas', color='violet')
        # plt.ylim(-20, 40) #the maximum is around 27m/s
        # ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
        ax3.set_ylabel('dM/dlogd (μgm⁻³)', fontsize=18,labelpad=-1)
        #ax3.set_ylim(bottom=1 * pow(10, -2), top=50 * pow(10, 3))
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
        ax4.plot(mean_log_diam, psd_dataframe_upper_mass_avg_dlogd_norm, '.-', markersize=4,
                 label='Mean upper fidas', color='red')
        ax4.plot(mean_log_diam, psd_dataframe_upper_mass_median_dlogd_norm, '.-', markersize=4,
                 label='Median upper fidas', color='green')
        ax4.plot(mean_log_diam, psd_dataframe_upper_mass_p10_dlogd_norm, '.-', markersize=4,
                 label='Percentile 10 upper fidas', color='blue')
        ax4.plot(mean_log_diam, psd_dataframe_upper_mass_p90_dlogd_norm, '.-', markersize=4,
                 label='Percentile 90 upper fidas', color='purple')

        ax4.plot(mean_log_diam, psd_dataframe_lower_mass_avg_dlogd_norm, '*--', markersize=4,
                 label='Mean lower fidas', color='darkred')
        ax4.plot(mean_log_diam, psd_dataframe_lower_mass_median_dlogd_norm, '*--', markersize=4,
                 label='Median lower fidas', color='darkgreen')
        ax4.plot(mean_log_diam, psd_dataframe_lower_mass_p10_dlogd_norm, '*--', markersize=4,
                 label='Percentile 10 lower fidas', color='darkblue')
        ax4.plot(mean_log_diam, psd_dataframe_lower_mass_p90_dlogd_norm, '*--', markersize=4,
                 label='Percentile 90 lower fidas', color='violet')

        # plt.ylim(-20, 40) #the maximum is around 27m/s
        #ax4.legend(framealpha=1, frameon=True, fontsize=13, markerscale=2, loc='best')
        ax4.set_ylabel('Norm. dM/dlogd', fontsize=18,labelpad=-1)
        #ax4.set_ylim(bottom=0.5 * pow(10, -6), top=9 * pow(10, -2))
        # ax1.set_ylim(bottom=0, top = 13)
        ax4.set_xlabel('Mean diameter (µm)', fontsize=18)
        plt.rc('ytick', labelsize=16)
        ax4.grid(b=True, which='major', color='k', linestyle='-')
        ax4.grid(b=True, which='minor', color='grey', linestyle='--')
        ax4.yaxis.set_minor_locator(AutoMinorLocator())
        ax4.set_xscale('log')
        ax4.set_yscale('log')
        ax4.tick_params(axis='x', labelsize=16)

        name = '/PSD_agrupation_upper_and_lower_whole_dist.png'
        fig2.set_size_inches(13, 9)
        fig2.savefig(path_folder + name)

    plot_PSD_together_upper_lower_whole_dist()

    # We calculate the total number particle concentrations
    psd_dataframe_lower['Cn_0.2_1'] = psd_dataframe_lower.iloc[:, 0:22].sum(axis=1)
    psd_dataframe_lower_mass['Cn_mass_0.2_1'] = psd_dataframe_lower_mass.iloc[:, 0:22].sum(axis=1)
    psd_dataframe_upper['Cn_0.2_1'] = psd_dataframe_upper.iloc[:, 0:22].sum(axis=1)
    psd_dataframe_upper_mass['Cn_mass_0.2_1'] = psd_dataframe_upper_mass.iloc[:, 0:22].sum(axis=1)

    psd_dataframe_lower['Cn_0.2_2.5'] = psd_dataframe_lower.iloc[:, 0:35].sum(axis=1)
    psd_dataframe_lower_mass['Cn_mass_0.2_2.5'] = psd_dataframe_lower_mass.iloc[:, 0:35].sum(axis=1)
    psd_dataframe_upper['Cn_0.2_2.5'] = psd_dataframe_upper.iloc[:, 0:35].sum(axis=1)
    psd_dataframe_upper_mass['Cn_mass_0.2_2.5'] = psd_dataframe_upper_mass.iloc[:, 0:35].sum(axis=1)

    psd_dataframe_lower['Cn_0.2_10'] = psd_dataframe_lower.iloc[:, 0:54].sum(axis=1)
    psd_dataframe_lower_mass['Cn_mass_0.2_10'] = psd_dataframe_lower_mass.iloc[:, 0:54].sum(axis=1)
    psd_dataframe_upper['Cn_0.2_10'] = psd_dataframe_upper.iloc[:, 0:54].sum(axis=1)
    psd_dataframe_upper_mass['Cn_mass_0.2_10'] = psd_dataframe_upper_mass.iloc[:, 0:54].sum(axis=1)

    psd_dataframe_lower['Ratio_2.5_1'] = psd_dataframe_lower['Cn_0.2_2.5'] / psd_dataframe_lower['Cn_0.2_1']
    psd_dataframe_lower_mass['Ratio_2.5_1'] = psd_dataframe_lower_mass['Cn_mass_0.2_2.5'] / psd_dataframe_lower_mass[
        'Cn_mass_0.2_1']
    psd_dataframe_upper['Ratio_2.5_1'] = psd_dataframe_upper['Cn_0.2_2.5'] / psd_dataframe_upper['Cn_0.2_1']
    psd_dataframe_upper_mass['Ratio_2.5_1'] = psd_dataframe_upper_mass['Cn_mass_0.2_2.5'] / psd_dataframe_upper_mass[
        'Cn_mass_0.2_1']

    psd_dataframe_lower['Ratio_10_2.5'] = psd_dataframe_lower['Cn_0.2_10'] / psd_dataframe_lower['Cn_0.2_2.5']
    psd_dataframe_lower_mass['Ratio_10_2.5'] = psd_dataframe_lower_mass['Cn_mass_0.2_10'] / psd_dataframe_lower_mass[
        'Cn_mass_0.2_2.5']
    psd_dataframe_upper['Ratio_10_2.5'] = psd_dataframe_upper['Cn_0.2_10'] / psd_dataframe_upper['Cn_0.2_2.5']
    psd_dataframe_upper_mass['Ratio_10_2.5'] = psd_dataframe_upper_mass['Cn_mass_0.2_10'] / psd_dataframe_upper_mass[
        'Cn_mass_0.2_2.5']

    psd_dataframe_lower['Ratio_tot_10'] = psd_dataframe_lower['Cn'] / psd_dataframe_lower['Cn_0.2_10']
    psd_dataframe_lower_mass['Ratio_tot_10'] = psd_dataframe_lower_mass['Cn_mass'] / psd_dataframe_lower_mass[
        'Cn_mass_0.2_10']
    psd_dataframe_upper['Ratio_tot_10'] = psd_dataframe_upper['Cn'] / psd_dataframe_upper['Cn_0.2_10']
    psd_dataframe_upper_mass['Ratio_tot_10'] = psd_dataframe_upper_mass['Cn_mass'] / psd_dataframe_upper_mass[
        'Cn_mass_0.2_10']

    plt.figure
    plt.plot(psd_dataframe_lower_mass['Ratio_tot_10'], color='red', label='PMtot/PM10')
    plt.plot(psd_dataframe_lower_mass['Ratio_10_2.5'], color='green', label='PM10/PM2.5')
    plt.plot(psd_dataframe_lower_mass['Ratio_2.5_1'], color='orange', label='PM2.5/PM1')
    dateFmt = md.DateFormatter('%d%b')
    xlocator = md.DayLocator(interval=1)
    hours = md.DayLocator(interval=2)  # mark every day at 00min
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.gca().set_xlim(psd_dataframe_lower.index[0], psd_dataframe_lower.index[len(psd_dataframe_lower.index) - 1])
    plt.xticks(rotation=30)
    plt.gca().xaxis.set_major_formatter(dateFmt)
    plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    plt.ylabel('Ratio PM', fontsize=32)
    plt.rc('ytick', labelsize=12)
    plt.rc('xtick', labelsize=12)
    plt.yticks(fontsize=16)
    plt.xticks(fontsize=16)
    plt.legend(framealpha=0.3, frameon=True, fontsize=22, markerscale=14,ncol=3)



    plt.figure
    #plt.plot(psd_dataframe_lower_mass['Ratio_tot_10'], color='red', label='PMtot/PM10_Fidas_lower')
    #plt.plot(psd_dataframe_upper_mass['Ratio_tot_10'], color='pink', label='PMtot/PM10_Fidas_upper')
    #plt.plot(psd_dataframe_lower_mass['Ratio_10_2.5'], color='green', label='PM10/PM2.5_Fidas_lower')
    #plt.plot(psd_dataframe_upper_mass['Ratio_10_2.5'], color='yellow', label='PM10/PM2.5_Fidas_upper')
    plt.plot(psd_dataframe_lower_mass['Ratio_2.5_1'], color='orange', label='PM2.5/PM1_Fidas_lower')
    plt.plot(psd_dataframe_upper_mass['Ratio_2.5_1'], color='grey', label='PM2.5/PM1_Fidas_upper')
    dateFmt = md.DateFormatter('%d%b')
    xlocator = md.DayLocator(interval=1)
    hours = md.DayLocator(interval=2)  # mark every day at 00min
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.gca().set_xlim(psd_dataframe_lower.index[0], psd_dataframe_lower.index[len(psd_dataframe_lower.index) - 1])
    plt.xticks(rotation=30)
    plt.gca().xaxis.set_major_formatter(dateFmt)
    plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    plt.ylabel('Ratio PM', fontsize=32)
    plt.rc('ytick', labelsize=12)
    plt.rc('xtick', labelsize=12)
    plt.yticks(fontsize=16)
    plt.xticks(fontsize=16)
    plt.legend(framealpha=0.3, frameon=True, fontsize=22, markerscale=14,ncol=3)

fidas_whole_campaign(limit_int=True,aggreg_int=False,corrected_val=False)

fig = plt.figure()
plt.grid()
a = np.array([[-6, -1, -0.5, -0.08, -0.04, -0.03, -0.02, -0.01, 0, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.5, 1, 2]])
norm = matplotlib.colors.BoundaryNorm(a[0], len(a[0]) - 1)
sc = plt.scatter(u_star_law.u_star_law, wspd_avg15min.wspd02, c=zeta_law.zeta_law, cmap='tab20b', norm=norm,
                 s=15, alpha=0.7)
plt.ylabel('Wind 2m (m/s)', fontsize=16)
plt.xlabel('u* (m/s)', fontsize=16)
cbaxes = fig.add_axes([0.15, 0.91, 0.72, 0.01])
axcb = fig.colorbar(sc, cax=cbaxes, orientation='horizontal')
axcb.mappable.set_clim(-6, 2)
axcb.set_label('z/L', fontsize=15, labelpad=-42)
axcb.ax.tick_params(labelsize=15)

plt.figure()
plt.plot(wspd_avg15min.wspd02, label='Wind speed 2m')
plt.plot(u_star_law.u_star_law * 10, label='Friction vel * 10')
plt.legend()
plt.ylabel('(m/s)')
dateFmt = md.DateFormatter('%d%b')
xlocator = md.DayLocator(interval=1)
hours = md.DayLocator(interval=2)  # mark every day at 00min
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.gca().set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index) - 1])
plt.gca().xaxis.set_major_formatter(dateFmt)
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

plt.figure()
plt.plot(zeta_law.zeta_law, label='z/L')
plt.legend()
plt.ylabel('z/L')
dateFmt = md.DateFormatter('%d%b')
xlocator = md.DayLocator(interval=1)
hours = md.DayLocator(interval=2)  # mark every day at 00min
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.gca().set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index) - 1])
plt.gca().xaxis.set_major_formatter(dateFmt)
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

fig = plt.figure()
sc = plt.scatter(psd_dataframe_lower_mass.Cn_mass[u_star_law.u_star_law > 0.2].index,
                 sdir_avg15min.sdir02[u_star_law.u_star_law > 0.2],
                 c=psd_dataframe_lower_mass['Ratio_2.5_1'][u_star_law.u_star_law > 0.2], cmap='tab20c', s=15,
                 alpha=0.7, label='Lower Fidas')
plt.ylabel('Wind direction (º)', fontsize=15)
plt.grid()
plt.legend()
dateFmt = md.DateFormatter('%d%b')
xlocator = md.DayLocator(interval=1)
hours = md.DayLocator(interval=2)  # mark every day at 00min
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.gca().set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index) - 1])
plt.gca().xaxis.set_major_formatter(dateFmt)
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
cbaxes = fig.add_axes([0.15, 0.91, 0.72, 0.01])
axcb = fig.colorbar(sc, cax=cbaxes, orientation='horizontal')
axcb.set_label('Ratio PM2.5/PM1', fontsize=15, labelpad=-42)
axcb.ax.tick_params(labelsize=15)

a = np.array([[-6, -1, -0.5, -0.08, -0.04, -0.03, -0.02, -0.01, 0, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.5, 1, 2]])
norm = matplotlib.colors.BoundaryNorm(a[0], len(a[0]) - 1)
fig = plt.figure()
sc = plt.scatter(psd_dataframe_upper_mass['Ratio_2.5_1'], sdir_avg15min.sdir02, c=zeta_law.zeta_law, cmap='tab20c',
                 norm=norm, s=15,
                 alpha=0.7, label='Upper Fidas')
plt.xlabel('Ratio PM2.5/PM1', fontsize=15)
plt.ylabel('Wind direction (º)', fontsize=15)
plt.grid()
plt.legend()
cbaxes = fig.add_axes([0.15, 0.91, 0.72, 0.01])
axcb = fig.colorbar(sc, cax=cbaxes, orientation='horizontal')
axcb.set_label('z/L', fontsize=15, labelpad=-42)
axcb.ax.tick_params(labelsize=15)

fig = plt.figure()
sc = plt.scatter(u_star_law.u_star_law, psd_dataframe_lower_mass['Ratio_tot_10'],
                 s=15,
                 alpha=0.7, label='PMtot/PM10')
sc = plt.scatter(u_star_law.u_star_law, psd_dataframe_lower_mass['Ratio_10_2.5'],
                 s=15,
                 alpha=0.7, label='PM10/PM2.5')
sc = plt.scatter(u_star_law.u_star_law, psd_dataframe_lower_mass['Ratio_2.5_1'],
                 s=15,
                 alpha=0.7, label='PM2.5/PM1')

plt.ylabel('Ratio PM', fontsize=15)
plt.xlabel('u* (ms⁻¹)', fontsize=15)
plt.grid()
plt.legend()

fig = plt.figure()
plt.grid()
sc = plt.scatter(Q_avg15min.Q_santri4_bf, F_diffusive_mass.Cn_mass, c=psd_dataframe_lower_mass['Ratio_2.5_1'],
                 cmap='tab20c', s=15,
                 alpha=0.7)
plt.ylabel('Diffusive flux (μgm⁻²s⁻¹)', fontsize=15)
plt.ylim(8 * 10 ** (-4), 5 * 10 ** 3)
plt.yscale('log')
plt.xlabel('Saltation flux (kgm⁻¹s⁻¹)', fontsize=15)
plt.xscale('log')
plt.xlim(1 * 10 ** (-7), 10 ** 0)
cbaxes = fig.add_axes([0.15, 0.91, 0.72, 0.01])
axcb = fig.colorbar(sc, cax=cbaxes, orientation='horizontal')
axcb.set_label('Ratio PM2.5/PM1', fontsize=15, labelpad=-42)
axcb.ax.tick_params(labelsize=15)

fig = plt.figure()
plt.grid()
sc = plt.scatter(Q_avg15min.Q_santri4_bf, F_diffusive_mass.Cn_mass, c=psd_dataframe_lower_mass['Ratio_10_2.5'],
                 cmap='tab20c', s=15,
                 alpha=0.7)
plt.ylabel('Diffusive flux (μgm⁻²s⁻¹)', fontsize=15)
plt.ylim(8 * 10 ** (-4), 5 * 10 ** 3)
plt.yscale('log')
plt.xlabel('Saltation flux (kgm⁻¹s⁻¹)', fontsize=15)
plt.xscale('log')
plt.xlim(1 * 10 ** (-7), 10 ** 0)
cbaxes = fig.add_axes([0.15, 0.91, 0.72, 0.01])
axcb = fig.colorbar(sc, cax=cbaxes, orientation='horizontal')
axcb.set_label('Ratio PM10/PM2.5', fontsize=15, labelpad=-42)
axcb.ax.tick_params(labelsize=15)

fig = plt.figure()
plt.grid()
sc = plt.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=psd_dataframe_lower_mass['Ratio_2.5_1'],
                 cmap='tab20c', s=15,
                 alpha=0.7)
plt.xscale('log')
plt.yscale('log')
plt.ylabel('Diffusive flux (μgm⁻²s⁻¹)', fontsize=15)
plt.xlabel('u* (ms⁻¹)', fontsize=15)
plt.ylim(8 * 10 ** (-4), 5 * 10 ** 3)
plt.xlim(0.01, 1)
cbaxes = fig.add_axes([0.15, 0.91, 0.72, 0.01])
axcb = fig.colorbar(sc, cax=cbaxes, orientation='horizontal')
axcb.set_label('Ratio PM2.5/PM1', fontsize=15, labelpad=-42)
axcb.ax.tick_params(labelsize=15)
