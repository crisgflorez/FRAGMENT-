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
from calculations_PSD import psd_classified_per_interval_ustar,psd_classified_per_wd,PSD_in_mass, PSD_mean,PSD_median,PSD_P10,PSD_P90, PSD_in_volume,vol_weighted_diameter,nb_weighted_diameter
from plots_PSD import plot_PSD_together_upper_lower,plot_PSD_together_dust_fluxes,plot_total_dust_flux_nb_per_bin, plot_total_dust_flux_mass_per_bin, plot_total_dust_flux_nb, plot_total_dust_flux_mass, plot_comparison_total_dust_flux_nb
from matplotlib.pyplot import cm
import math
from plots_PSD import plot_specific_mean_PSD_per_interval_u_star_all_wind_sectors,plot_total_nb_15min1h2h,plot_total_nb_15min
from matplotlib.ticker import AutoMinorLocator
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
from plots_PSD import plot_mean_PSD_per_interval_u_star_per_wind_sector,plot_PSD_together_specific_timesteps,plot_PSD_all_timesteps_limit_norm,plot_PSD_wind_sectors
from wind_direction_mean_functions import wind_components, mean_sdir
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

    #We are only interested in PSD when u*>0.2m/s
    u_star_law=u_star_law.mask(u_star_law < 0.2)
    # We remove psd values in which friction velocity is nan
    psd_dataframe_upper_mass.iloc[np.where(np.isnan(u_star_law.u_star_law))] = np.nan
    psd_dataframe_lower_mass.iloc[np.where(np.isnan(u_star_law.u_star_law))] = np.nan
    psd_dataframe_upper.iloc[np.where(np.isnan(u_star_law.u_star_law))] = np.nan
    psd_dataframe_lower.iloc[np.where(np.isnan(u_star_law.u_star_law))] = np.nan
    # We remove u_star values in which psd is nan
    u_star_law.iloc[np.where(np.isnan(psd_dataframe_upper.Cn))] = np.nan
    dlogd = [(math.log(diameters.diam_max.iloc[idx] * pow(10, -6)) - math.log(diameters.diam_min.iloc[idx] * pow(10, -6))) for idx in range(len(diameters))]

    #We calculate the mean of PSD of whole campaign for upper fidas for u*>0.2m/s
    psd_dataframe_upper_mass_avg_dlogd, psd_dataframe_upper_mass_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
        psd_dataframe_upper_mass, dlogd, only_normalization=False, last_col=True,limit_PSD=False)
    psd_dataframe_upper_avg_dlogd, psd_dataframe_upper_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
        psd_dataframe_upper, dlogd, only_normalization=False, last_col=True,limit_PSD=False)

    #We calculate the mean of PSD of whole campaign for lower fidas for u*>0.2m/s
    psd_dataframe_lower_mass_avg_dlogd, psd_dataframe_lower_mass_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
        psd_dataframe_lower_mass, dlogd, only_normalization=False, last_col=True,limit_PSD=False)
    psd_dataframe_lower_avg_dlogd, psd_dataframe_lower_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
        psd_dataframe_lower, dlogd, only_normalization=False, last_col=True,limit_PSD=False)


    #We plot the PSD calculating averages taking into account each bin
    def plot_PSD_together_upper_lower_per_bin():

        mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
                np.log(diameters.diam_max) - np.log(diameters.diam_min))

        fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,
                                                      gridspec_kw={'hspace': 0.07})

        # Subplot particles
        ax1.plot(mean_log_diam, psd_dataframe_upper_avg_dlogd, '.-', markersize=4, label='Mean upper fidas',
                 color='red')
        ax1.plot(mean_log_diam, psd_dataframe_lower_avg_dlogd, '*--', markersize=4,
                 label='Mean lower fidas', color='darkred')
        # plt.ylim(-20, 40) #the maximum is around 27m/s
        ax1.set_ylabel('dN/dlogd (# m⁻³)', fontsize=18,labelpad=-1)
        plt.rc('ytick', labelsize=16)
        ax1.grid(b=True, which='major', color='k', linestyle='-')
        ax1.grid(b=True, which='minor', color='grey', linestyle='--')
        ax1.yaxis.set_minor_locator(AutoMinorLocator())
        ax1.set_xscale('log')
        ax1.set_yscale('log')

        # Subplot particles
        ax2.plot(mean_log_diam, psd_dataframe_upper_avg_dlogd_norm, '.-', markersize=4,
                 label='Mean upper fidas', color='red')
        ax2.plot(mean_log_diam, psd_dataframe_lower_avg_dlogd_norm, '*--', markersize=4,
                 label='Mean lower fidas', color='darkred')
        ax2.set_ylabel('Norm. dN/dlogd', fontsize=18,labelpad=-1)
        plt.rc('ytick', labelsize=16)
        ax2.grid(b=True, which='major', color='k', linestyle='-')
        ax2.grid(b=True, which='minor', color='grey', linestyle='--')
        ax2.yaxis.set_minor_locator(AutoMinorLocator())
        ax2.set_xscale('log')
        ax2.set_yscale('log')

        # Subplot mass
        ax3.plot(mean_log_diam, psd_dataframe_upper_mass_avg_dlogd, '.-', markersize=4,
                 label='Mean upper fidas', color='red')

        ax3.plot(mean_log_diam, psd_dataframe_lower_mass_avg_dlogd, '*--', markersize=4,
                 label='Mean lower fidas', color='darkred')
        ax3.set_ylabel('dM/dlogd (μgm⁻³)', fontsize=18,labelpad=-1)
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

        ax4.plot(mean_log_diam, psd_dataframe_lower_mass_avg_dlogd_norm, '*--', markersize=4,
                 label='Mean lower fidas', color='darkred')
        ax4.legend(loc='best',fontsize=14, fancybox=False, shadow=False)
        ax4.set_ylabel('Norm. dM/dlogd', fontsize=18,labelpad=-1)
        ax4.set_xlabel('Mean diameter (µm)', fontsize=18)
        plt.rc('ytick', labelsize=16)
        ax4.grid(b=True, which='major', color='k', linestyle='-')
        ax4.grid(b=True, which='minor', color='grey', linestyle='--')
        ax4.yaxis.set_minor_locator(AutoMinorLocator())
        ax4.set_xscale('log')
        ax4.set_yscale('log')
        ax4.tick_params(axis='x', labelsize=16)

        fig2.suptitle('Mean PSD of the whole campaign when u*>0.2m/s', fontsize=16)
        fig2.set_size_inches(13, 9)



    plot_PSD_together_upper_lower_per_bin()
    psd_dataframe_upper_avg_dlogd.to_excel("psd_dataframe_upper_nb_avg_dlogd.xlsx")
    psd_dataframe_lower_avg_dlogd.to_excel("psd_dataframe_lower_nb_avg_dlogd.xlsx")
    psd_dataframe_upper_avg_dlogd_norm.to_excel("psd_dataframe_upper_nb_avg_dlogd_norm.xlsx")
    psd_dataframe_lower_avg_dlogd_norm.to_excel("psd_dataframe_lower_nb_avg_dlogd_norm.xlsx")

    psd_dataframe_upper_mass_avg_dlogd.to_excel("psd_dataframe_upper_mass_avg_dlogd.xlsx")
    psd_dataframe_lower_mass_avg_dlogd.to_excel("psd_dataframe_lower_mass_avg_dlogd.xlsx")
    psd_dataframe_upper_mass_avg_dlogd_norm.to_excel("psd_dataframe_upper_mass_avg_dlogd_norm.xlsx")
    psd_dataframe_lower_mass_avg_dlogd_norm.to_excel("psd_dataframe_lower_mass_avg_dlogd_norm.xlsx")

    diameters.to_excel("fidas_diameters.xlsx")
