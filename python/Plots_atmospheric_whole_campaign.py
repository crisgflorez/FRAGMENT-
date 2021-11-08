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
from wind_direction_mean_functions import wind_components, wind_direction, mean_sdir
from plots_PSD import type_plot
########################################################################################
########################################################################################


def atmospheric_whole_campaign():
    ############## NETCDF FILES DATALOGGER 1 ################################
    #We specify the frequency of the data (for instruments connected to datalogger 1 is always 1S) and the path where we have the netcdf files
    Freq = '1S'
    dat_nb = 1  #dat_nb=1 refers to datalogger1 and dat_nb=2 refers to datalogger2
    path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/2dsonics/wspd.nc'  #Path where it is the wind speed file
    wspd = open_datalogger_netcdf(path, Freq, dat_nb)
    wspd = wspd.replace(-9999, np.nan) #This is to replace all the -9999 by nans

    path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/2dsonics/sdir.nc'  #Path where it is the wind direction file
    sdir = open_datalogger_netcdf(path, Freq, dat_nb)
    sdir = sdir.replace(-9999, np.nan) #This is to replace all the -9999 by nans

    path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/rtd_temp/t.nc'  #Path where it is the temperature file
    t= open_datalogger_netcdf(path, Freq, dat_nb)
    t = t.replace(-9999, np.nan) #This is to replace all the -9999 by nans

    path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/temp_rh/t005.nc'  #Path where it is the temperature at 0,5m file
    t005= open_datalogger_netcdf(path, Freq, dat_nb)
    t005 = t005.replace(-9999, np.nan) #This is to replace all the -9999 by nans

    path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/temp_rh/rh005.nc'  #Path where it is the relative humidity at 0.5m file
    rh005 = open_datalogger_netcdf(path, Freq, dat_nb)
    rh005 = rh005.replace(-9999, np.nan) #This is to replace all the -9999 by nans

    path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/reflectometers/smch1.nc'  #Path where it is the smch1 file
    smch1 = open_datalogger_netcdf(path, Freq, dat_nb)
    smch1 = smch1.replace(-9999, np.nan) #This is to replace all the -9999 by nans

    path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/reflectometers/smch2.nc'  #Path where it is the smch2 file
    smch2 = open_datalogger_netcdf(path, Freq, dat_nb)
    smch2 = smch2.replace(-9999, np.nan) #This is to replace all the -9999 by nans

    path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/reflectometers/smcv.nc'  #Path where it is the smcv file
    smcv = open_datalogger_netcdf(path, Freq, dat_nb)
    smcv = smcv.replace(-9999, np.nan) #This is to replace all the -9999 by nans

    ################# TIME PERIODS FOR FILES FROM DATALOGGER 1 ######################
    #We specify the dates to have the same timestamp than with the fidas data
    interval_of_study_start = '2019-09-03 11:00:00'
    interval_of_study_end = '2019-10-01 08:14:59'
    wspd = wspd.loc[interval_of_study_start:interval_of_study_end]
    sdir = sdir.loc[interval_of_study_start:interval_of_study_end]
    t = t.loc[interval_of_study_start:interval_of_study_end]
    t005 = t005.loc[interval_of_study_start:interval_of_study_end]
    rh005 = rh005.loc[interval_of_study_start:interval_of_study_end]
    smch1 = smch1.loc[interval_of_study_start:interval_of_study_end]
    smch2 = smch2.loc[interval_of_study_start:interval_of_study_end]
    smcv = smcv.loc[interval_of_study_start:interval_of_study_end]

    ################ 15 MIN AVG FOR FILES FROM DATALOGGER 1 #########################
    #We do a 15-min average for wind speed, temperature, relative humidity and soil humidity
    wspd_avg15min = wspd.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00
    t_avg15min = t.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00
    t005_avg15min = t005.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00
    rh005_avg15min = rh005.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00
    smch1_avg15min = smch1.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00
    smch2_avg15min = smch2.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00
    smcv_avg15min = smcv.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00

    #We calculate the wind components for each height at 1s resolution
    wind_comp_004=wind_components(wspd.wspd004,sdir.sdir004)
    wind_comp_008=wind_components(wspd.wspd008,sdir.sdir008)
    wind_comp_02=wind_components(wspd.wspd02,sdir.sdir02)
    wind_comp_05=wind_components(wspd.wspd05,sdir.sdir05)
    wind_comp_10=wind_components(wspd.wspd10,sdir.sdir10)
    wind_comp = pd.concat([wind_comp_004,wind_comp_008,wind_comp_02,wind_comp_05,wind_comp_10], axis=1)
    wind_comp.columns=['U_004','V_004','U_008','V_008','U_02','V_02','U_05','V_05','U_10','V_10']
    del wind_comp_02, wind_comp_008, wind_comp_004, wind_comp_10, wind_comp_05

    #We do a 15-min average for wind direction
    sdir_avg15min = mean_sdir(wind_comp) #We calculate 15min avg wind direction of 2 sonics


    def temp_rh_soil_humidity(t_avg15min, t005_avg15min, rh005_avg15min, smch1_avg15min, smch2_avg15min, smcv_avg15min,x, path_folder):
        #fig, ax3 = plt.subplots()
        # daily plot x==1; monthly plot x==2; hourly plot x==3
        hours, dateFmt, xlocator = type_plot(x)
        fig, (ax1, ax2, ax4, ax7) = plt.subplots(4, sharex=True,gridspec_kw={'hspace': 0.09})

        #Subplot air temperature
        ax1.plot(t_avg15min.index, t_avg15min['t01'], label='Temp. 1m', color=(252 / 255, 209 / 255, 197 / 255))
        ax1.plot(t_avg15min.index, t_avg15min['t02'], label='Temp. 2m', color=(178 / 255, 178 / 255, 178 / 255))
        ax1.plot(t_avg15min.index, t_avg15min['t04'], label='Temp. 4m', color=(128 / 255, 205 / 255, 193 / 255))
        ax1.plot(t_avg15min.index, t_avg15min['t08'], label='Temp. 8m', color=(153 / 255, 0 / 255, 2 / 255))
        ax1.set_ylabel('Temperature (º)', fontsize=14)
        ax1.set_ylim(bottom=10, top=45)
        #ax2.margins(0)
        leg = ax1.legend(framealpha=0.8, frameon=True, fontsize=12, markerscale=7, loc='best', ncol=4)
        leg_lines = leg.get_lines()
        ax1.yaxis.set_minor_locator(AutoMinorLocator())
        ax1.grid(b=True, which='major', color='k', linestyle='-')
        ax1.grid(b=True, which='minor', color='grey', linestyle='--')
        #plt.xticks(rotation=30)
        ax1.set_xlim(t_avg15min.index[0], t_avg15min.index[len(t_avg15min.index)-1])
        ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax1.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax1.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

        #Subplot temp and relative humidity at 0.5m
        ax3 = ax2.twinx()
        ax3.set_ylabel('RH (%)',fontsize=14)
        ax3.set_yticks(np.linspace(5,85,9))
        ax3.set_ylim(5, 85)
        #ax3.yaxis.set_minor_locator(AutoMinorLocator())
        lns2=ax3.plot(rh005_avg15min.index, rh005_avg15min['rh005'], label='Rel. Hum. 0.5m', color='blue')
        lns1=ax2.plot(t005_avg15min.index, t005_avg15min['t005'], label='Temp. 0.5m', color='orange')
        lns=lns1+lns2
        labs=[l.get_label() for l in lns]
        ax2.legend(lns,labs,loc='upper right',fontsize=12, markerscale=4, ncol=2) #Legend
        ax2.set_ylabel('Temperature (º)',fontsize=14)
        plt.rc('ytick', labelsize=13)
        ax2.grid(b=True, which='major', color='k', linestyle='-')
        ax2.grid(b=True, which='minor', color='grey', linestyle='--')
        #plt.xticks(rotation=30)
        ax2.set_yticks(np.linspace(15,55,9))
        ax2.set_ylim(15, 55)
        #ax2.yaxis.set_minor_locator(AutoMinorLocator())
        ax2.set_xlim(rh005_avg15min.index[0], rh005_avg15min.index[len(rh005_avg15min.index)-1])
        ax2.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax2.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax2.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

        #Subplot soil humidity horizontal sensors
        ax4.plot(smch1_avg15min.index, smch1_avg15min['smch1'], label='VWC1', color=(252 / 255, 209 / 255, 197 / 255))
        ax4.plot(smch2_avg15min.index, smch2_avg15min['smch2'], label='VWC2', color=(128 / 255, 205 / 255, 193 / 255))
        #ax4.plot(smcv_avg15min.index, smcv_avg15min['smcv'], label='VWC3', color=(153 / 255, 0 / 255, 2 / 255))
        ax4.set_ylabel('VWC (%)', fontsize=14)
        #ax4.set_ylim(bottom=0, top=0.27)
        #ax2.margins(0)
        leg = ax4.legend(framealpha=0.5, frameon=True, fontsize=12, markerscale=7, loc='best', ncol=3)
        leg_lines = leg.get_lines()
        ax4.grid(b=True, which='major', color='k', linestyle='-')
        ax4.grid(b=True, which='minor', color='grey', linestyle='--')
        ax4.set_xlim(smch1_avg15min.index[0], smch1_avg15min.index[len(smch1_avg15min.index)-1])
        ax4.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax4.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax4.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker


        #Subplot soil humidity vertical sensors
        ax7.plot(smcv_avg15min.index, smcv_avg15min['smcv'], label='VWC3', color=(153 / 255, 0 / 255, 2 / 255))
        ax7.set_ylabel('VWC (%)', fontsize=14)
        #ax7.set_ylim(bottom=10, top=45)
        #ax2.margins(0)
        leg = ax7.legend(framealpha=0.8, frameon=True, fontsize=12, markerscale=7, loc='best', ncol=1)
        leg_lines = leg.get_lines()
        ax7.yaxis.set_minor_locator(AutoMinorLocator())
        ax7.grid(b=True, which='major', color='k', linestyle='-')
        ax7.grid(b=True, which='minor', color='grey', linestyle='--')
        #plt.xticks(rotation=30)
        ax7.set_xlim(t_avg15min.index[0], t_avg15min.index[len(t_avg15min.index)-1])
        ax7.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax7.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax7.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        ax7.tick_params(axis='x', labelsize=18)
        fig.set_size_inches(16, 14)
        name ='/temp_rh_soil_humidity.png'
        fig.savefig(path_folder+name)

    path_folder = '/home/Earth/cgonzal6/Documents/Cristina//M_HAMID/graphs/Dust_fluxes_01072021/'
    temp_rh_soil_humidity(t_avg15min, t005_avg15min, rh005_avg15min, smch1_avg15min, smch2_avg15min, smcv_avg15min,
                          2,
                          path_folder)



    def wind_speed_dir(wspd_avg15min,x, path_folder):
        #fig, ax3 = plt.subplots()
        # daily plot x==1; monthly plot x==2; hourly plot x==3
        hours, dateFmt, xlocator = type_plot(x)
        fig, (ax5, ax7) = plt.subplots(2, sharex=True,gridspec_kw={'hspace': 0.09})

        #Subplot wind speed
        ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd004'], label='Wspd 0.4m', color=(252 / 255, 209 / 255, 197 / 255))
        ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd008'], label='Wspd 0.8m', color=(112 / 255, 160 / 255, 205 / 255))
        ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd02'], label='Wspd 2m', color=(178 / 255, 178 / 255, 178 / 255))
        ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd05'], label='Wspd 5m', color=(128 / 255, 205 / 255, 193 / 255))
        ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd10'], label='Wspd 10m', color=(153 / 255, 0 / 255, 2 / 255))
        ax5.set_ylabel('Wind (m/s)', fontsize=14)
        ax5.set_ylim(bottom=0, top = 15)
        #ax2.margins(0)
        leg = ax5.legend(framealpha=0.5, frameon=True, fontsize=12, markerscale=7, loc='best', ncol=5)
        leg_lines = leg.get_lines()
        ax5.yaxis.set_minor_locator(AutoMinorLocator())
        ax5.grid(b=True, which='major', color='k', linestyle='-')
        ax5.grid(b=True, which='minor', color='grey', linestyle='--')
        ax5.set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index)-1])
        ax5.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax5.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax5.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        ax6 = ax5.twinx()
        mn, mx = ax5.get_ylim()
        ax6.set_ylim(mn * 3600 / 1000, mx * 3600 / 1000)
        ax6.set_yticks(np.linspace(mn, mx * 3600 / 1000, 7))
        ax6.set_ylabel('Wind (km/h)', fontsize=16)

        #Subplot wind direction
        ax7.scatter(sdir_avg15min.index, sdir_avg15min['sdir004'], label='Wind dir. 0.4m', color=(252 / 255, 209 / 255, 197 / 255),s=0.5)
        ax7.scatter(sdir_avg15min.index, sdir_avg15min['sdir008'], label='Wind dir. 0.8m', color=(112 / 255, 160 / 255, 205 / 255),s=0.5)
        ax7.scatter(sdir_avg15min.index, sdir_avg15min['sdir02'], label='Wind dir. 2m', color=(178 / 255, 178 / 255, 178 / 255),s=0.5)
        ax7.scatter(sdir_avg15min.index, sdir_avg15min['sdir05'], label='Wind dir. 5m', color=(128 / 255, 205 / 255, 193 / 255),s=0.5)
        ax7.scatter(sdir_avg15min.index, sdir_avg15min['sdir10'], label='Wind dir. 10m', color=(153 / 255, 0 / 255, 2 / 255),s=0.5)
        ax7.set_ylabel('Wind Dir. (º)', fontsize=14)
        ax7.set_ylim(bottom=0, top = 360)
        ax7.yaxis.set_minor_locator(AutoMinorLocator())
        ax7.legend(bbox_to_anchor=(0.984, 0.236),handletextpad=0.04,framealpha=0.5, frameon=False, fontsize=12, markerscale=7, loc='best', ncol=1)
        ax7.grid(b=True, which='major', color='k', linestyle='-')
        ax7.grid(b=True, which='minor', color='grey', linestyle='--')
        ax7.set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index)-1])
        ax7.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax7.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax7.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        ax7.tick_params(axis='x', labelsize=18)
        fig.set_size_inches(16, 14)
        name ='/wind_speed_dir.png'
        fig.savefig(path_folder+name)


        #We plot RH and soil humidity horizontal sensor
        hours, dateFmt, xlocator = type_plot(2)
        fig, (ax2) = plt.subplots(1, sharex=True,gridspec_kw={'hspace': 0.09})

        ax3 = ax2.twinx()
        ax3.set_ylabel('RH (%)',fontsize=14)
        ax3.set_yticks(np.linspace(5,85,9))
        ax3.set_ylim(5, 85)
        #ax3.yaxis.set_minor_locator(AutoMinorLocator())
        lns2=ax3.plot(rh005_avg15min.index, rh005_avg15min['rh005'], label='Rel. Hum. 0.5m', color='blue')
        lns1=ax2.plot(smch2_avg15min.index, smch2_avg15min['smch2'], label='VWC2', color=(128 / 255, 205 / 255, 193 / 255))
        lns=lns1+lns2
        labs=[l.get_label() for l in lns]
        ax2.legend(lns,labs,loc='upper right',fontsize=12, markerscale=4, ncol=2) #Legend
        ax2.set_ylabel('VWC2 (%)',fontsize=14)
        plt.rc('ytick', labelsize=13)
        ax2.grid(b=True, which='major', color='k', linestyle='-')
        ax2.grid(b=True, which='minor', color='grey', linestyle='--')
        #plt.xticks(rotation=30)
        #ax2.set_yticks(np.linspace(15,55,9))
        #ax2.set_ylim(15, 55)
        #ax2.yaxis.set_minor_locator(AutoMinorLocator())
        ax2.set_xlim(rh005_avg15min.index[0], rh005_avg15min.index[len(rh005_avg15min.index)-1])
        ax2.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax2.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax2.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        ax2.tick_params(axis='x', labelsize=18)

        #We plot RH and soil humidity vertical sensor
        hours, dateFmt, xlocator = type_plot(2)
        fig, (ax2) = plt.subplots(1, sharex=True,gridspec_kw={'hspace': 0.09})

        ax3 = ax2.twinx()
        ax3.set_ylabel('RH (%)',fontsize=14)
        ax3.set_yticks(np.linspace(5,85,9))
        ax3.set_ylim(5, 85)
        #ax3.yaxis.set_minor_locator(AutoMinorLocator())
        lns2=ax3.plot(rh005_avg15min.index, rh005_avg15min['rh005'], label='Rel. Hum. 0.5m', color='blue')
        lns1=ax2.plot(smcv_avg15min.index, smcv_avg15min['smcv'], label='VWC3', color=(153 / 255, 0 / 255, 2 / 255))
        lns=lns1+lns2
        labs=[l.get_label() for l in lns]
        ax2.legend(lns,labs,loc='upper right',fontsize=12, markerscale=4, ncol=2) #Legend
        ax2.set_ylabel('VWC3 (%)',fontsize=14)
        plt.rc('ytick', labelsize=13)
        ax2.grid(b=True, which='major', color='k', linestyle='-')
        ax2.grid(b=True, which='minor', color='grey', linestyle='--')
        #plt.xticks(rotation=30)
        #ax2.set_yticks(np.linspace(15,55,9))
        #ax2.set_ylim(15, 55)
        #ax2.yaxis.set_minor_locator(AutoMinorLocator())
        ax2.set_xlim(rh005_avg15min.index[0], rh005_avg15min.index[len(rh005_avg15min.index)-1])
        ax2.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax2.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax2.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        ax2.tick_params(axis='x', labelsize=18)


