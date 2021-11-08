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
from calculations_PSD import PSD_in_mass, PSD_mean,PSD_median,PSD_P10,PSD_P90, PSD_in_volume,vol_weighted_diameter,nb_weighted_diameter
from plots_PSD import plot_PSD_together_upper_lower,plot_PSD_together_dust_fluxes,plot_total_dust_flux_nb_per_bin, plot_total_dust_flux_mass_per_bin, plot_total_dust_flux_nb, plot_total_dust_flux_mass, plot_comparison_total_dust_flux_nb
from matplotlib.pyplot import cm
import math
from plots_PSD import plot_total_nb_15min1h2h,plot_total_nb_15min
from matplotlib.ticker import AutoMinorLocator
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
from plots_PSD import plot_PSD_together_specific_timesteps,plot_PSD_all_timesteps_limit_norm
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
    #We select only the periods where we have fidas data
    u_star_law = u_star_law.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]
    #We replace -9999 values by nans
    u_star_law = u_star_law.replace(-9999, np.nan)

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

    plot_total_nb_15min(psd_dataframe_upper, psd_dataframe_upper_mass,diameters,'log_mean', '15min_avg',
                            'Fidas_upper', 2, True, False, path_folder,
                            'fidas_upper_nb_mass_15min_whole_campaign_log_scale')

    plot_total_nb_15min(psd_dataframe_upper_rel, psd_dataframe_upper_mass_rel,diameters,'log_mean', '15min_avg',
                            'Fidas_upper', 2, True, True, path_folder,
                            'fidas_upper_nb_mass_15min_rel_whole_campaign_log_scale')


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

    dlogd = [(math.log(diameters.diam_max.iloc[idx] * pow(10, -6)) - math.log(diameters.diam_min.iloc[idx] * pow(10, -6))) for idx in range(len(diameters))]

    #We calculate the mean of PSD of whole campaign
    psd_dataframe_upper_mass_dlogd, psd_dataframe_upper_mass_dlogd_norm = PSD_mean(
        psd_dataframe_upper_mass, dlogd, only_normalization=True, last_col=True,limit_PSD=False)
    psd_dataframe_upper_dlogd, psd_dataframe_upper_dlogd_norm = PSD_mean(
        psd_dataframe_upper, dlogd, only_normalization=True, last_col=True,limit_PSD=False)

    #We calculate the mean of PSD of whole campaign removing first 8 bins
    psd_dataframe_upper_mass_dlogd_lim, psd_dataframe_upper_mass_dlogd_norm_lim = PSD_mean(
        psd_dataframe_upper_mass, dlogd, only_normalization=True, last_col=True,limit_PSD=True)
    psd_dataframe_upper_dlogd_lim, psd_dataframe_upper_dlogd_norm_lim = PSD_mean(
        psd_dataframe_upper, dlogd, only_normalization=True, last_col=True,limit_PSD=True)

    #We calculate the mean of PSD of whole campaign
    psd_dataframe_lower_mass_dlogd, psd_dataframe_lower_mass_dlogd_norm = PSD_mean(
        psd_dataframe_lower_mass, dlogd, only_normalization=True, last_col=True,limit_PSD=False)
    psd_dataframe_lower_dlogd, psd_dataframe_lower_dlogd_norm = PSD_mean(
        psd_dataframe_lower, dlogd, only_normalization=True, last_col=True,limit_PSD=False)

    #We calculate the mean of PSD of whole campaign removing first 8 bins
    psd_dataframe_lower_mass_dlogd_lim, psd_dataframe_lower_mass_dlogd_norm_lim = PSD_mean(
        psd_dataframe_lower_mass, dlogd, only_normalization=True, last_col=True,limit_PSD=True)
    psd_dataframe_lower_dlogd_lim, psd_dataframe_lower_dlogd_norm_lim = PSD_mean(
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
    psd_dataframe_upper_nb_avg_dlogd, psd_dataframe_upper_nb_avg_dlogd_norm = PSD_mean(psd_dataframe_upper, dlogd, specific_timestep=False,
                                                                   last_col=True,limit_PSD=True)
    psd_dataframe_upper_mass_avg_dlogd, psd_dataframe_upper_mass_avg_dlogd_norm = PSD_mean(psd_dataframe_upper_mass, dlogd, specific_timestep=False,
                                                                   last_col=True,limit_PSD=True)
    psd_dataframe_lower_nb_avg_dlogd, psd_dataframe_lower_nb_avg_dlogd_norm = PSD_mean(psd_dataframe_lower, dlogd, specific_timestep=False,
                                                                   last_col=True,limit_PSD=True)
    psd_dataframe_lower_mass_avg_dlogd, psd_dataframe_lower_mass_avg_dlogd_norm = PSD_mean(psd_dataframe_lower_mass, dlogd, specific_timestep=False,
                                                                   last_col=True,limit_PSD=True)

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