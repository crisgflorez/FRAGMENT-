#!/usr/bin/env python
##Program to write psd_welas level2 15min avg

import pandas as pd
import datetime
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.ticker import AutoMinorLocator
import h5py
import datetime
from datetime import datetime
from datetime import timedelta
from calendar import monthrange
import numpy as np
import netCDF4 as nc4
from netCDF4 import Dataset as nc
from io import StringIO
import os.path
import glob
import pytz
import math
import numpy.ma as ma
import time
import matplotlib.cm as cm
from scipy import stats
import math
from metpy.units import units
import metpy.calc
from Open_netcdf_files import open_psd_level2_netcdf,open_saltation_netcdf,open_psd_level2_netcdf, open_friction_vel_netcdf, open_datalogger_netcdf, open_any_netcdf
from calculations_PSD import PSD_in_mass,PSD_mean
from plots_PSD import plot_total_nb_15min

# We open netcdf files of PSD from fidas1_upper and fidas2_lower
# PSD are in particles/cm³
# Specify the path of the file that you want to open
corrected_val = True
limit_int = True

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


psd_welas_avg15, diameters_welas=open_psd_level2_netcdf('/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/welas/psd_welas_15avg_20190903_110000.nc')


# We replace -9999 values by nans
psd_dataframe_upper = psd_dataframe_upper.replace(-9999, np.nan)
psd_dataframe_lower = psd_dataframe_lower.replace(-9999, np.nan)
psd_welas_avg15 = psd_welas_avg15.replace(-9999, np.nan)



##For some applications we want to limit the interval to 0.20 to 17.78microns
if limit_int == True:
    psd_dataframe_upper = psd_dataframe_upper.iloc[:, 10:72]
    psd_dataframe_upper = psd_dataframe_upper.T.reset_index(drop=True).T
    psd_dataframe_lower = psd_dataframe_lower.iloc[:, 10:72]
    psd_dataframe_lower = psd_dataframe_lower.T.reset_index(drop=True).T
    diameters = diameters[10:72].reset_index(drop=True)
    psd_welas_avg15 = psd_welas_avg15.iloc[:, 10:72]
    psd_welas_avg15 = psd_welas_avg15.T.reset_index(drop=True).T
    diameters_welas = diameters_welas[10:72].reset_index(drop=True)

interval_of_study_start = '2019-09-03 11:15:00'
interval_of_study_end = '2019-09-29 23:45:00'

psd_dataframe_lower = psd_dataframe_lower.loc[interval_of_study_start:interval_of_study_end]
psd_dataframe_upper = psd_dataframe_upper.loc[interval_of_study_start:interval_of_study_end]
psd_welas_avg15 = psd_welas_avg15.loc[interval_of_study_start:interval_of_study_end]


# We transform psd from number to mass in micrograms/m³
psd_dataframe_upper['Cn'] = psd_dataframe_upper.iloc[:, 0:(psd_dataframe_upper.shape[1])].sum(axis=1, min_count=1)
psd_dataframe_upper_mass = PSD_in_mass(psd_dataframe_upper, diameters, 'log_mean')
psd_dataframe_upper = psd_dataframe_upper * pow(10, 6)  # we transform Particles/cm³ to Particles/m³

psd_dataframe_lower['Cn'] = psd_dataframe_lower.iloc[:, 0:(psd_dataframe_lower.shape[1])].sum(axis=1, min_count=1)
psd_dataframe_lower_mass = PSD_in_mass(psd_dataframe_lower, diameters, 'log_mean')
psd_dataframe_lower = psd_dataframe_lower * pow(10, 6)  # we transform Particles/cm³ to Particles/m³

psd_welas_avg15['Cn'] = psd_welas_avg15.iloc[:, 0:(psd_welas_avg15.shape[1])].sum(axis=1, min_count=1)
psd_welas_avg15_mass = PSD_in_mass(psd_welas_avg15, diameters_welas, 'log_mean')
psd_welas_avg15 = psd_welas_avg15* pow(10, 6)  # we transform Particles/cm³ to Particles/m³


dlogd = [(math.log(diameters.diam_max.iloc[idx] * pow(10, -6)) - math.log(diameters.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters))]

dlogd_welas = [(math.log(diameters_welas.diam_max.iloc[idx] * pow(10, -6)) - math.log(diameters_welas.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters_welas))]


# We calculate the mean of PSD of whole campaign in number
psd_dataframe_lower_avg_dlogd, psd_dataframe_lower_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm=PSD_mean(psd_dataframe_lower, dlogd,10, only_normalization=False,last_col=True, limit_PSD=False)
psd_dataframe_upper_avg_dlogd, psd_dataframe_upper_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm=PSD_mean(psd_dataframe_upper, dlogd,10, only_normalization=False,last_col=True, limit_PSD=False)
psd_welas_avg15_avg_dlogd, psd_welas_avg15_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm=PSD_mean(psd_welas_avg15, dlogd_welas,10, only_normalization=False,last_col=True, limit_PSD=False)

# We calculate the mean of PSD of whole campaign in number removing finner mode
psd_dataframe_lower_avg_dlogd_lim, psd_dataframe_lower_avg_dlogd_norm_lim,estandar_error_dlogd,estandar_error_dlogd_norm=PSD_mean(psd_dataframe_lower, dlogd,10, only_normalization=False,last_col=True, limit_PSD=True)
psd_dataframe_upper_avg_dlogd_lim, psd_dataframe_upper_avg_dlogd_norm_lim,estandar_error_dlogd,estandar_error_dlogd_norm=PSD_mean(psd_dataframe_upper, dlogd,10, only_normalization=False,last_col=True, limit_PSD=True)
psd_welas_avg15_avg_dlogd_lim, psd_welas_avg15_avg_dlogd_norm_lim,estandar_error_dlogd,estandar_error_dlogd_norm=PSD_mean(psd_welas_avg15, dlogd_welas,10, only_normalization=False,last_col=True, limit_PSD=True)

# We calculate the mean of PSD of whole campaign in mass
psd_dataframe_lower_mass_avg_dlogd, psd_dataframe_lower_mass_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm=PSD_mean(psd_dataframe_lower_mass, dlogd,10, only_normalization=False,last_col=True, limit_PSD=False)
psd_dataframe_upper_mass_avg_dlogd, psd_dataframe_upper_mass_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm=PSD_mean(psd_dataframe_upper_mass, dlogd,10, only_normalization=False,last_col=True, limit_PSD=False)
psd_welas_mass_avg15_avg_dlogd, psd_welas_avg15_mass_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm=PSD_mean(psd_welas_avg15_mass, dlogd_welas,10, only_normalization=False,last_col=True, limit_PSD=False)

# We calculate the mean of PSD of whole campaign in mass removing finner mode
psd_dataframe_lower_mass_avg_dlogd_lim, psd_dataframe_lower_mass_avg_dlogd_norm_lim,estandar_error_dlogd,estandar_error_dlogd_norm=PSD_mean(psd_dataframe_lower_mass, dlogd,10, only_normalization=False,last_col=True, limit_PSD=True)
psd_dataframe_upper_mass_avg_dlogd_lim, psd_dataframe_upper_mass_avg_dlogd_norm_lim,estandar_error_dlogd,estandar_error_dlogd_norm=PSD_mean(psd_dataframe_upper_mass, dlogd,10, only_normalization=False,last_col=True, limit_PSD=True)
psd_welas_mass_avg15_avg_dlogd_lim, psd_welas_avg15_mass_avg_dlogd_norm_lim,estandar_error_dlogd,estandar_error_dlogd_norm=PSD_mean(psd_welas_avg15_mass, dlogd_welas,10, only_normalization=False,last_col=True, limit_PSD=True)


def plot_PSD_together_upper_lower(diameters_up, diameters_low, diameters_welas,psd_upper_above_threshold_avg_dlogd, psd_lower_above_threshold_avg_dlogd,psd_welas_above_threshold_avg_dlogd,psd_upper_above_threshold_avg_dlogd_norm, psd_lower_above_threshold_avg_dlogd_norm,psd_welas_above_threshold_avg_dlogd_norm,psd_upper_mass_above_threshold_avg_dlogd, psd_lower_mass_above_threshold_avg_dlogd,psd_welas_mass_above_threshold_avg_dlogd,psd_upper_mass_above_threshold_avg_dlogd_norm, psd_lower_mass_above_threshold_avg_dlogd_norm,psd_welas_mass_above_threshold_avg_dlogd_norm,label_dat1,label_dat2,label_dat3,path_folder,name):

    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,gridspec_kw={'hspace': 0.1})

    # Subplot particles
    ax1.plot(diameters_up.diam_mean,psd_upper_above_threshold_avg_dlogd, '.-', markersize=4, label= label_dat1, color='red')
    ax1.plot(diameters_low.diam_mean, psd_lower_above_threshold_avg_dlogd, '*--', markersize=4, label=label_dat2,color='darkred')
    ax1.plot(diameters_welas.diam_mean, psd_welas_above_threshold_avg_dlogd, '*--', markersize=4, label=label_dat3,color='blue')


    #plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax1.set_ylabel('dN/dlogd (m⁻³)', fontsize=20)
    #ax1.set_ylim(bottom=1* pow(10, 3), top=4* pow(10, 8))
    #ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=12)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')

    # Subplot particles
    ax2.plot(diameters_up.diam_mean,psd_upper_above_threshold_avg_dlogd_norm, '.-', markersize=4, label= label_dat1, color='red')
    ax2.plot(diameters_low.diam_mean, psd_lower_above_threshold_avg_dlogd_norm, '*--', markersize=4, label=label_dat2,color='darkred')
    ax2.plot(diameters_welas.diam_mean, psd_welas_above_threshold_avg_dlogd_norm, '*--', markersize=4, label=label_dat3,
             color='blue')

    # plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax2.set_ylabel('Norm. dN/dlogd', fontsize=20)
    #ax2.set_ylim(bottom=1* pow(10, -5),top=0.2)
    # ax1.set_ylim(bottom=0, top = 13)
    #ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=12)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xscale('log')
    ax2.set_yscale('log')

    # Subplot mass
    ax3.plot(diameters_up.diam_mean,psd_upper_mass_above_threshold_avg_dlogd, '.-', markersize=4, label= label_dat1, color='red')
    ax3.plot(diameters_low.diam_mean, psd_lower_mass_above_threshold_avg_dlogd, '*--', markersize=4, label=label_dat2,color='darkred')
    ax3.plot(diameters_welas.diam_mean, psd_welas_mass_above_threshold_avg_dlogd, '*--', markersize=4, label=label_dat3,color='blue')

    # plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax3.set_ylabel('dM/dlogd (μgm⁻³)', fontsize=20)
    #ax3.set_ylim(bottom=1* pow(10, -2), top=50* pow(10, 3))
    # ax1.set_ylim(bottom=0, top = 13)
    ax3.set_xlabel('Mean diameter (µm)', fontsize=20)
    plt.rc('ytick', labelsize=12)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.xaxis.set_minor_locator(AutoMinorLocator())
    ax3.set_xscale('log')
    ax3.set_yscale('log')
    ax3.tick_params(axis='x', labelsize=16)

    # Subplot mass
    ax4.plot(diameters_up.diam_mean, psd_upper_mass_above_threshold_avg_dlogd_norm, '.-', markersize=4,
             label=label_dat1, color='red')
    ax4.plot(diameters_low.diam_mean, psd_lower_mass_above_threshold_avg_dlogd_norm, '*--', markersize=4, label=label_dat2, color='darkred')
    ax4.plot(diameters_welas.diam_mean, psd_welas_mass_above_threshold_avg_dlogd_norm, '*--', markersize=4, label=label_dat3, color='blue')

    # plt.ylim(-20, 40) #the maximum is around 27m/s
    ax4.legend(framealpha=1, frameon=True, fontsize=13, markerscale=2, loc='best')
    ax4.set_ylabel('Norm. dM/dlogd', fontsize=20)
    #ax4.set_ylim(bottom=0.5* pow(10, -6), top=9* pow(10, -2))
    # ax1.set_ylim(bottom=0, top = 13)
    ax4.set_xlabel('Mean diameter (µm)', fontsize=20)
    plt.rc('ytick', labelsize=12)
    ax4.grid(b=True, which='major', color='k', linestyle='-')
    ax4.grid(b=True, which='minor', color='grey', linestyle='--')
    ax4.yaxis.set_minor_locator(AutoMinorLocator())
    ax4.set_xscale('log')
    ax4.set_yscale('log')
    ax4.tick_params(axis='x', labelsize=16)
    fig2.set_size_inches(16, 10)
    fig2.savefig(path_folder + name)

###PLOTS OF TIME SERIES FOR FIDAS UPPER AND LOWER
path_folder = '/home/Earth/cgonzal6/Documents/Cristina//M_HAMID/graphs/Dust_fluxes_01072021/'


plt.figure()
plt.plot(psd_welas_avg15.Cn,label='Welas')
plt.plot(psd_dataframe_lower.Cn,label='Lower fidas')
plt.plot(psd_dataframe_upper.Cn,label='Upper fidas')
plt.legend()
dateFmt = md.DateFormatter('%d%b')
xlocator = md.HourLocator(byhour=[12])
hours = md.DayLocator(interval=1)  # mark every day at 00min
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.gca().set_xlim(psd_welas_avg15.index[0], psd_welas_avg15.index[len(psd_welas_avg15.index) - 1])
plt.xticks(rotation=30)
plt.gca().xaxis.set_major_formatter(dateFmt)
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
plt.ylabel('Total concent.(#m⁻³)')

plt.figure()
plt.plot(psd_welas_avg15_mass.Cn_mass,label='Welas')
plt.plot(psd_dataframe_lower_mass.Cn_mass,label='Lower fidas')
plt.plot(psd_dataframe_upper_mass.Cn_mass,label='Upper fidas')
plt.legend()
dateFmt = md.DateFormatter('%d%b')
xlocator = md.HourLocator(byhour=[12])
hours = md.DayLocator(interval=1)  # mark every day at 00min
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.gca().set_xlim(psd_welas_avg15.index[0], psd_welas_avg15.index[len(psd_welas_avg15.index) - 1])
plt.xticks(rotation=30)
plt.gca().xaxis.set_major_formatter(dateFmt)
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
plt.ylabel('Total concent.(μgm⁻³)')


plot_total_nb_15min(psd_welas_avg15, psd_welas_avg15_mass,diameters_welas,'log_mean', '15min_avg',
                       'Welas', 2, True, False, path_folder,
                       'welas_nb_mass_15min_whole_campaign_log_scale')

plot_PSD_together_upper_lower(diameters,diameters,diameters_welas,psd_dataframe_upper_avg_dlogd,psd_dataframe_lower_avg_dlogd,psd_welas_avg15_avg_dlogd,psd_dataframe_upper_avg_dlogd_norm,psd_dataframe_lower_avg_dlogd_norm,psd_welas_avg15_avg_dlogd_norm, psd_dataframe_upper_mass_avg_dlogd,psd_dataframe_lower_mass_avg_dlogd,psd_welas_mass_avg15_avg_dlogd,psd_dataframe_upper_mass_avg_dlogd_norm,psd_dataframe_lower_mass_avg_dlogd_norm, psd_welas_avg15_mass_avg_dlogd_norm,'upper fidas','lower fidas','welas',path_folder,'PSD_fidas_welas_whole_campaign.png')
plot_PSD_together_upper_lower(diameters,diameters,diameters_welas,psd_dataframe_upper_avg_dlogd,psd_dataframe_lower_avg_dlogd,psd_welas_avg15_avg_dlogd,psd_dataframe_upper_avg_dlogd_norm_lim,psd_dataframe_lower_avg_dlogd_norm_lim,psd_welas_avg15_avg_dlogd_norm_lim, psd_dataframe_upper_mass_avg_dlogd,psd_dataframe_lower_mass_avg_dlogd,psd_welas_mass_avg15_avg_dlogd,psd_dataframe_upper_mass_avg_dlogd_norm_lim,psd_dataframe_lower_mass_avg_dlogd_norm_lim, psd_welas_avg15_mass_avg_dlogd_norm_lim,'upper fidas','lower fidas','welas',path_folder,'PSD_fidas_welas_whole_campaign_norm_lim.png')
