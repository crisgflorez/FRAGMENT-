#!/usr/bin/env python
import pandas as pd
import numpy as np
import datetime
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
from Open_netcdf_files import open_saltation_netcdf,open_psd_level2_netcdf, open_friction_vel_netcdf, open_datalogger_netcdf, open_any_netcdf
from collections import OrderedDict
from calculations_PSD import dM_dlogd_kok2011,dN_dlogd_kok2011,flux_u_star_or_zeta_avg,psd_classified_per_interval_ustar,psd_u_star_or_zeta_avg,variable_classified_per_wd_per_interval_ustar,flux_wd_u_star_or_zeta_avg,psd_per_wind_direction_per_u_star_or_zeta,psd_wd_u_star_or_zeta_avg,psd_classified_per_wd,PSD_in_mass, PSD_mean,PSD_median,PSD_P10,PSD_P90, PSD_in_volume,vol_weighted_diameter,nb_weighted_diameter,variable_classified_per_wd
from plots_PSD import plot_PSD_together_upper_lower,plot_PSD_together_dust_fluxes,plot_total_dust_flux_nb_per_bin, plot_total_dust_flux_mass_per_bin, plot_total_dust_flux_nb, plot_total_dust_flux_mass, plot_comparison_total_dust_flux_nb
from matplotlib.pyplot import cm
import math
from plots_PSD import plot_mean_PSD_ustar_int,plot_total_nb_15min1h2h,plot_total_nb_15min
from matplotlib.ticker import AutoMinorLocator
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
from wind_direction_mean_functions import wind_components, wind_direction, mean_sdir
from plots_PSD import type_plot
from matplotlib import ticker, cm
import matplotlib.ticker as mticker
import matplotlib.ticker as mtick
from Dust_flux_calculations_final import calculations_dust_fluxes
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
from matplotlib.ticker import AutoMinorLocator
import copy
from scipy.integrate import quad
import matplotlib as mpl
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr
from Open_netcdf_files import open_psd_netcdf, open_op_par_netcdf
from calculations_PSD import PSD_mean
import os
from netCDF4 import Dataset as nc
from io import StringIO
from datetime import datetime
import os.path
from glob import glob
import readTob1
import pytz
import datetime
from datetime import datetime
from datetime import timedelta
from calendar import monthrange
import math
import struct
import os
import numpy.ma as ma
from read_hdf5_fidas import read_hdf5_fidas, read_hdf5_promo
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.ticker import AutoMinorLocator
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr
import pandas as pd
import math
from datetime import datetime
from calculations_PSD import PSD_in_mass, PSD_mean
from plots_PSD import plot_total_nb_15min
import math
from datetime import datetime
from calculations_PSD import PSD_in_mass, PSD_mean
from plots_PSD import plot_total_nb_15min
import pandas as pd
import numpy as np
import netCDF4 as nc4
from netCDF4 import Dataset as nc
import matplotlib.pyplot as plt
import numpy.ma as ma
import datetime
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
from matplotlib.ticker import AutoMinorLocator
import numpy as np
import matplotlib.cm as cm
from scipy import stats
import math
from metpy.units import units
import metpy.calc
import time
import glob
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
from matplotlib import ticker, cm

path_folder = '/home/Earth/cgonzal6/Documents/Cristina/iceland/Graphs/'
common_path = '/esarchive/scratch/cgonzal6'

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


def plot_fig02(u_star_law,t_avg15min, t005_avg15min, rh005_avg15min, wspd_avg15min, sdir_avg15min, dataframe_15min,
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
    for index_lines in u_star_law[u_star_law.u_star_law > 0.15].index:
        ax7.axvline(x=index_lines, color='grey', alpha=0.2)

    ax8 = top_axes[1]
    # Subplot temp and relative humidity at 0.5m
    ax9 = ax8.twinx()
    ax9.set_ylabel('RH (%)', fontsize=18)
    ax9.set_yticks(np.linspace(15, 95, 5))
    ax9.set_ylim(5, 85)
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
    ax8.set_yticks(np.linspace(0, 30, 5))
    ax8.set_ylim(0, 30)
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
    ax5.set_ylim(bottom=0, top=15)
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
    ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir004'], label='Wind dir. 0.4m', color='#8B0000', s=0.5)
    ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir008'], label='Wind dir. 0.8m', color='#EE6A50', s=0.5)
    ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir02'], label='Wind dir. 2m', color='#EEC900', s=0.5)
    ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir05'], label='Wind dir. 5m', color='#63B8FF', s=0.5)
    ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir10'], label='Wind dir. 10m', color='#00008B', s=0.5)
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
        cbar.set_label('% Nb. concent. per bin between 0.25-19.11µm (%)', fontsize=12, labelpad=-11, y=0.8)
    else:
        cbar.set_label('Nb. concent. per bin between 0.25-19.11µm (# m⁻³)', fontsize=12, labelpad=-11, y=0.8)
    ax2.set_ylabel('$\mathregular{D_i}$ (μm)', fontsize=18)
    ax2.set_ylim(0.26417, diameters.diam_mean.max())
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
        cbar.set_label('% Mass concent. per bin between 0.25-19.11µm (%)', fontsize=12, labelpad=-11, y=0.8)
    else:
        cbar.set_label('Mass concent. per bin between 0.25-19.11µm (μgm⁻³)', fontsize=12, labelpad=-11, y=0.8)
    ax4.set_ylabel('$\mathregular{D_i}$ (μm)', fontsize=17)
    ax4.set_ylim(0.26417, diameters.diam_mean.max())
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
    fig.text(0.086, 0.573, 'Pressure (hPa)', fontsize=17, rotation=90)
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



plot_fig02(ustar0_EC,t_avg15min, t005_avg15min, rh005_avg15min, wspd_avg15min, sdir_avg15min, psd_dataframe_lower_15avg_iceland,
           psd_dataframe_lower_mass_15avg_iceland, diameters_fidas_iceland, 'log_mean', '15min_avg', 2, True, False, path_folder)


########################################################################################
########################################################################################
###Open friction velocity files from Iceland (Sylvain)
def load_all_u_star_ec(specific_file):
    #We create a function to read the psd_ .nc netcdf file lev1a and convert it into a dataframe
    def open_sylvain_netcdf(path):

        #Open netcdf file
        f = nc(path, "r", format="NETCDF4")

        #First examination of the netcdf file
        f.variables

        for ncvar_name in f.variables:
            # List of name, units and shape of the variables in the netcdf file
            print(ncvar_name, f.variables[ncvar_name].units, f.variables[ncvar_name].shape)


        #Saving the metadata of time
        time_metadata = f.variables['time']
        time_start = datetime.strptime(time_metadata.getncattr('units')[8:34],'%d/%m/%Y %H:%M:%S')
        #Accessing data from time
        time_var = ma.getdata(f.variables['time'][:])
        date_time=[time_start + timedelta(seconds=int(time_var[i])) for i in range(len(time_var))]

        u_sonic_1_0m= pd.DataFrame()
        for idx, ncvar_name in enumerate(list(f.variables)[1:3]):
                ncvar_val = f.variables[ncvar_name][:]
                # Removing the mask
                ncvar_val = ma.getdata(ncvar_val)
                u_sonic_1_0m[ncvar_name]=ncvar_val
        u_sonic_1_0m= u_sonic_1_0m.replace(-999, np.nan)  # This is to replace all the -9999 by nans
        u_sonic_1_0m.index = date_time # setting 'date' as index
        #height_1_0m=float((u_sonic_1_0m.columns[0][8:11]).replace('_','.'))
        labels_usonic_first_lev=['u_sonic_first_lev','dir_first_lev']
        u_sonic_1_0m.columns=labels_usonic_first_lev

        u_sonic_2_0m= pd.DataFrame()
        for idx, ncvar_name in enumerate(list(f.variables)[3:5]):
                ncvar_val = f.variables[ncvar_name][:]
                # Removing the mask
                ncvar_val = ma.getdata(ncvar_val)
                u_sonic_2_0m[ncvar_name]=ncvar_val
        u_sonic_2_0m= u_sonic_2_0m.replace(-999, np.nan)  # This is to replace all the -9999 by nans
        u_sonic_2_0m.index = date_time # setting 'date' as index
        #height_2_0m=float((u_sonic_2_0m.columns[0][8:11]).replace('_','.'))
        labels_usonic_second_lev=['u_sonic_second_lev','dir_second_lev']
        u_sonic_2_0m.columns=labels_usonic_second_lev

        u_sonic_3_0m= pd.DataFrame()
        for idx, ncvar_name in enumerate(list(f.variables)[5:7]):
                ncvar_val = f.variables[ncvar_name][:]
                # Removing the mask
                ncvar_val = ma.getdata(ncvar_val)
                u_sonic_3_0m[ncvar_name]=ncvar_val
        u_sonic_3_0m= u_sonic_3_0m.replace(-999, np.nan)  # This is to replace all the -9999 by nans
        u_sonic_3_0m.index = date_time # setting 'date' as index
        #height_3_0m=float((u_sonic_3_0m.columns[0][8:11]).replace('_','.'))
        labels_usonic_third_lev=['u_sonic_third_lev','dir_third_lev']
        u_sonic_3_0m.columns=labels_usonic_third_lev

        u_sonic_4_0m= pd.DataFrame()
        for idx, ncvar_name in enumerate(list(f.variables)[7:9]):
                ncvar_val = f.variables[ncvar_name][:]
                # Removing the mask
                ncvar_val = ma.getdata(ncvar_val)
                u_sonic_4_0m[ncvar_name]=ncvar_val
        u_sonic_4_0m= u_sonic_4_0m.replace(-999, np.nan)  # This is to replace all the -9999 by nans
        u_sonic_4_0m.index = date_time # setting 'date' as index
        #height_4_0m=float((u_sonic_4_0m.columns[0][8:11]).replace('_','.'))
        labels_usonic_fourth_lev=['u_sonic_fourth_lev','dir_fourth_lev']
        u_sonic_4_0m.columns=labels_usonic_fourth_lev

        ustar0_EC= pd.DataFrame()
        for idx, ncvar_name in enumerate(list(f.variables)[9:10]):
                ncvar_val = f.variables[ncvar_name][:]
                # Removing the mask
                ncvar_val = ma.getdata(ncvar_val)
                ustar0_EC[ncvar_name]=ncvar_val
        ustar0_EC= ustar0_EC.replace(-999, np.nan)  # This is to replace all the -9999 by nans
        ustar0_EC.index = date_time # setting 'date' as index

        #Close the netcdf file
        f.close()

        return u_sonic_1_0m,u_sonic_2_0m,u_sonic_3_0m,u_sonic_4_0m,ustar0_EC

    #sonics3d_complete = pd.DataFrame()  # To create an empty data frame
    u_sonic_1_0m_complete =pd.DataFrame()
    u_sonic_2_0m_complete=pd.DataFrame()
    u_sonic_3_0m_complete=pd.DataFrame()
    u_sonic_4_0m_complete=pd.DataFrame()
    ustar0_EC_complete=pd.DataFrame()

    #height_sonics3d_complete=[]
    height_1_0m_complete=[]
    height_2_0m_complete = []
    height_3_0m_complete = []
    height_4_0m_complete = []

    path_dia = '/home/Earth/cgonzal6/Documents/Cristina/iceland/datos_sylvain_islandia/netcdf_friction_vel/'
    print(path_dia)
    if len(specific_file)!=0:
        name_file=specific_file
        u_sonic_1_0m,u_sonic_2_0m,u_sonic_3_0m,u_sonic_4_0m,ustar0_EC = open_sylvain_netcdf(
            path_dia + name_file)
        u_sonic_1_0m_complete = u_sonic_1_0m_complete.append(u_sonic_1_0m)
        #height_1_0m_complete = height_1_0m_complete.append(height_1_0m)
        u_sonic_2_0m_complete = u_sonic_2_0m_complete.append(u_sonic_2_0m)
        #height_2_0m_complete = height_2_0m_complete.append(height_2_0m)
        u_sonic_3_0m_complete = u_sonic_3_0m_complete.append(u_sonic_3_0m)
        #height_3_0m_complete = height_3_0m_complete.append(height_3_0m)
        u_sonic_4_0m_complete = u_sonic_4_0m_complete.append(u_sonic_4_0m)
        #height_4_0m_complete = height_4_0m_complete.append(height_4_0m)
        ustar0_EC_complete = ustar0_EC_complete.append(ustar0_EC)
    else:
        all_files=os.listdir(path_dia)
        all_files.sort()
        for name_file in all_files:
            if name_file.endswith(".nc"):
                print(name_file)
                u_sonic_1_0m,u_sonic_2_0m,u_sonic_3_0m,u_sonic_4_0m,ustar0_EC=open_sylvain_netcdf(path_dia+name_file)
                #sonics3d_complete=sonics3d_complete.append(sonics3d)
                #height_sonics3d_complete = np.append(height_sonics3d_complete, np.array(height_sonics3d))
                u_sonic_1_0m_complete = u_sonic_1_0m_complete.append(u_sonic_1_0m)
                #height_1_0m_complete = height_1_0m_complete.append(height_1_0m)
                u_sonic_2_0m_complete = u_sonic_2_0m_complete.append(u_sonic_2_0m)
                #height_2_0m_complete = height_2_0m_complete.append(height_2_0m)
                u_sonic_3_0m_complete = u_sonic_3_0m_complete.append(u_sonic_3_0m)
                #height_3_0m_complete = height_3_0m_complete.append(height_3_0m)
                u_sonic_4_0m_complete = u_sonic_4_0m_complete.append(u_sonic_4_0m)
                #height_4_0m_complete = height_4_0m_complete.append(height_4_0m)
                ustar0_EC_complete = ustar0_EC_complete.append(ustar0_EC)


    return u_sonic_1_0m_complete,u_sonic_2_0m_complete,u_sonic_3_0m_complete,u_sonic_4_0m_complete,ustar0_EC_complete

u_sonic_1_0m,u_sonic_2_0m,u_sonic_3_0m,u_sonic_4_0m,ustar0_EC=load_all_u_star_ec(specific_file='')


#In order to have the same timestamp as the fidas we add 7.5min=450s
ustar0_EC.index = ustar0_EC.index+ timedelta(seconds=450)
ustar0_EC.index=ustar0_EC.index.tz_localize('UTC')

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

#We select common periods of friction velocity and u_star
psd_dataframe_lower_15avg_iceland=psd_dataframe_lower_15avg_iceland.loc[ustar0_EC.index[0]:psd_dataframe_lower_15avg_iceland.index[-1]]
psd_dataframe_upper_15avg_iceland=psd_dataframe_upper_15avg_iceland.loc[psd_dataframe_lower_15avg_iceland.index[0]:psd_dataframe_lower_15avg_iceland.index[-1]]

ustar0_EC=ustar0_EC.loc[psd_dataframe_lower_15avg_iceland.index[0]:psd_dataframe_lower_15avg_iceland.index[-1]]

#We change diam_mean because we want this to be sqrt(diam_min*diam_max)
diameters_fidas_iceland['diam_mean']=np.sqrt(diameters_fidas_iceland.diam_min*diameters_fidas_iceland.diam_max)
dlogd_fidas_iceland = [(math.log10(diameters_fidas_iceland.diam_max.iloc[idx] * pow(10, -6)) - math.log10(diameters_fidas_iceland.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters_fidas_iceland))]

#Transform to mass
psd_dataframe_upper_mass_15avg_iceland = PSD_in_mass(psd_dataframe_upper_15avg_iceland, diameters_fidas_iceland, 'log_mean')
psd_dataframe_upper_15avg_iceland = psd_dataframe_upper_15avg_iceland * pow(10, 6)  # we transform Particles/cm³ to Particles/m³
psd_dataframe_lower_mass_15avg_iceland = PSD_in_mass(psd_dataframe_lower_15avg_iceland, diameters_fidas_iceland, 'log_mean')
psd_dataframe_lower_15avg_iceland = psd_dataframe_lower_15avg_iceland * pow(10, 6)  # we transform Particles/cm³ to Particles/m³


# We create intervals of friction velocity
ustar0_EC['intervals'] = pd.cut(ustar0_EC.ustar0_EC,
                                 bins=[0, 0.05, 0.1, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,0.55,0.60,0.65]).astype(str)


def timestamps_friction_vel_intervals(u_star_law):
    index_0_005 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.0, 0.05]')[0], 0].index
    index_005_01 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.05, 0.1]')[0], 0].index
    index_01_015 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.1, 0.15]')[0], 0].index
    index_015_02 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.15, 0.2]')[0], 0].index
    index_020_025 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.2, 0.25]')[0], 0].index
    index_025_030 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.25, 0.3]')[0], 0].index
    index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.3, 0.35]')[0], 0].index
    index_035_040 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.35, 0.4]')[0], 0].index
    index_040_045 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.4, 0.45]')[0], 0].index
    index_045_050 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.45, 0.5]')[0], 0].index
    index_050_055 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.5, 0.55]')[0], 0].index
    index_055_060 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.55, 0.6]')[0], 0].index
    index_060_065 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.6, 0.65]')[0], 0].index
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
    indexes_timestamps.append([index_040_045])
    indexes_timestamps.append([index_045_050])
    indexes_timestamps.append([index_050_055])
    indexes_timestamps.append([index_055_060])
    indexes_timestamps.append([index_060_065])
    return indexes_timestamps


indexes_timestamps_iceland = timestamps_friction_vel_intervals(ustar0_EC)



######Fidas Morocco data and friction velocity
##### FRICTION VELOCITY #######
path_u = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/u_star_law.nc'
u_star_law = open_friction_vel_netcdf(path_u)
u_star_law = u_star_law.replace(-9999, np.nan)

corrected_val = False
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
psd_dataframe_upper_15avg_morocco = pd.DataFrame()
psd_dataframe_lower_15avg_morocco = pd.DataFrame()

# We open and combine both files (from 3rd to 7th Sept and from 7th Sept to 1st Oct)
for i in range(len(path_lower)):
    ### We open all the netcdf files of the campaign and save each one in one element of a list (array of arrays)
    psd_dataframe_upper_aux, diameters_fidas_morocco = open_psd_level2_netcdf(path_upper[i])
    psd_dataframe_lower_aux, diameters_fidas_morocco = open_psd_level2_netcdf(path_lower[i])
    psd_dataframe_upper_15avg_morocco = psd_dataframe_upper_15avg_morocco.append(psd_dataframe_upper_aux)
    psd_dataframe_lower_15avg_morocco = psd_dataframe_lower_15avg_morocco.append(psd_dataframe_lower_aux)

del psd_dataframe_upper_aux, psd_dataframe_lower_aux
# We fill the gaps between files with nans
psd_dataframe_upper_15avg_morocco = psd_dataframe_upper_15avg_morocco.reindex(
    pd.date_range(start=psd_dataframe_upper_15avg_morocco.index[0], end=psd_dataframe_upper_15avg_morocco.index[-1], freq='15min'))
psd_dataframe_lower_15avg_morocco = psd_dataframe_lower_15avg_morocco.reindex(
    pd.date_range(start=psd_dataframe_lower_15avg_morocco.index[0], end=psd_dataframe_lower_15avg_morocco.index[-1], freq='15min'))

# We replace -9999 values by nans
psd_dataframe_upper_15avg_morocco = psd_dataframe_upper_15avg_morocco.replace(-9999, np.nan)
psd_dataframe_lower_15avg_morocco = psd_dataframe_lower_15avg_morocco.replace(-9999, np.nan)


##For some applications we want to limit the interval to 0.20 to 17.78microns
if limit_int == True:
    psd_dataframe_upper_15avg_morocco = psd_dataframe_upper_15avg_morocco.iloc[:, 10:73]
    psd_dataframe_upper_15avg_morocco = psd_dataframe_upper_15avg_morocco.T.reset_index(drop=True).T
    psd_dataframe_lower_15avg_morocco = psd_dataframe_lower_15avg_morocco.iloc[:, 10:73]
    psd_dataframe_lower_15avg_morocco = psd_dataframe_lower_15avg_morocco.T.reset_index(drop=True).T
    diameters_fidas_morocco = diameters_fidas_morocco[10:73].reset_index(drop=True)


# We want the sqrt(dmin*dmax) as diam_mean
diameters_fidas_morocco['diam_mean'] = np.sqrt(diameters_fidas_morocco.diam_min * diameters_fidas_morocco.diam_max)


interval_of_study_start = '2019-09-04 00:00:00'
interval_of_study_end = '2019-10-01 08:00:00'

psd_dataframe_lower_15avg_morocco = psd_dataframe_lower_15avg_morocco.loc[interval_of_study_start:interval_of_study_end]
psd_dataframe_upper_15avg_morocco = psd_dataframe_upper_15avg_morocco.loc[interval_of_study_start:interval_of_study_end]

psd_dataframe_upper_15avg_morocco['Cn'] = psd_dataframe_upper_15avg_morocco.iloc[:, 0:(psd_dataframe_upper_15avg_morocco.shape[1])].sum(axis=1, min_count=1)
psd_dataframe_lower_15avg_morocco['Cn'] = psd_dataframe_lower_15avg_morocco.iloc[:, 0:(psd_dataframe_lower_15avg_morocco.shape[1])].sum(axis=1, min_count=1)

#We select common period between friction velocity and fidas data
u_star_law = u_star_law.loc[interval_of_study_start:interval_of_study_end]


# We transform psd from number to mass in micrograms/m³
psd_dataframe_upper_mass_15avg_morocco = PSD_in_mass(psd_dataframe_upper_15avg_morocco, diameters_fidas_morocco, 'log_mean')
psd_dataframe_upper_15avg_morocco = psd_dataframe_upper_15avg_morocco * pow(10, 6)  # we transform Particles/cm³ to Particles/m³

psd_dataframe_lower_mass_15avg_morocco = PSD_in_mass(psd_dataframe_lower_15avg_morocco, diameters_fidas_morocco, 'log_mean')
psd_dataframe_lower_15avg_morocco = psd_dataframe_lower_15avg_morocco * pow(10, 6)  # we transform Particles/cm³ to Particles/m³


dlogd_fidas_morocco = [(math.log10(diameters_fidas_morocco.diam_max.iloc[idx] * pow(10, -6)) - math.log10(diameters_fidas_morocco.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters_fidas_morocco))]

dlogd_fidas_morocco = [(math.log(diameters_fidas_morocco.diam_max.iloc[idx] * pow(10, -6)) - math.log(diameters_fidas_morocco.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters_fidas_morocco))]

# We create intervals of friction velocity
u_star_law['intervals'] = pd.cut(u_star_law.u_star_law,
                                 bins=[0, 0.05, 0.1, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45,0.5,0.55,0.60]).astype(str)


def timestamps_friction_vel_intervals2(u_star_law):
    index_0_005 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.0, 0.05]')[0], 0].index
    index_005_01 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.05, 0.1]')[0], 0].index
    index_01_015 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.1, 0.15]')[0], 0].index
    index_015_02 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.15, 0.2]')[0], 0].index
    index_020_025 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.2, 0.25]')[0], 0].index
    index_025_030 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.25, 0.3]')[0], 0].index
    index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.3, 0.35]')[0], 0].index
    index_035_040 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.35, 0.4]')[0], 0].index
    index_040_045 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.4, 0.45]')[0], 0].index
    index_045_050 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.45, 0.5]')[0], 0].index
    index_050_055 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.5, 0.55]')[0], 0].index
    index_055_060 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.55, 0.6]')[0], 0].index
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
    indexes_timestamps.append([index_040_045])
    indexes_timestamps.append([index_045_050])
    indexes_timestamps.append([index_050_055])
    indexes_timestamps.append([index_055_060])
    return indexes_timestamps


indexes_timestamps_morocco = timestamps_friction_vel_intervals2(u_star_law)
for i in range(len(indexes_timestamps_morocco)):
    indexes_timestamps_morocco[i][0].name = None

path_folder = '/home/Earth/cgonzal6/Documents/Cristina/iceland/Graphs/'
lower_limit_PSD_bin_morocco=10
upper_limit_PSD_bin_morocco =''
lower_limit_PSD_bin_iceland=1 #This is to start in the interval 0.42-0.45
upper_limit_PSD_bin_iceland =''


def PSDs_peru_star(psd_dataframe_lowe_m, psd_dataframe_lower_mas_m,psd_dataframe_lowe_i, psd_dataframe_lower_mas_i, indexes_timestamps_morocco,indexes_timestamps_iceland, diameters_morocco,diameters_iceland,dlogd_morocco,dlogd_iceland,
                                                         lower_limit_PSD_bin_morocco, upper_limit_PSD_bin_morocco,lower_limit_PSD_bin_iceland, upper_limit_PSD_bin_iceland,path_folder, name_png):
    plt.rc('ytick', labelsize=13)
    plt.rc('xtick', labelsize=13)
    # Final figure
    psd_dataframe_lower_m = copy.deepcopy(psd_dataframe_lowe_m)
    psd_dataframe_lower_mass_m = copy.deepcopy(psd_dataframe_lower_mas_m)

    psd_dataframe_lower_i = copy.deepcopy(psd_dataframe_lowe_i)
    psd_dataframe_lower_mass_i = copy.deepcopy(psd_dataframe_lower_mas_i)

    # LOWER FIDAS morocco
    # We merge all the wind directions and separate per friction velocity
    psd_dataframe_lower_u_star_m, psd_dataframe_lower_mass_u_star_m = psd_classified_per_interval_ustar(psd_dataframe_lower_m,
                                                                                                    psd_dataframe_lower_mass_m,
                                                                                                    indexes_timestamps_morocco)
    # LOWER FIDAS iceland
    # We merge all the wind directions and separate per friction velocity
    psd_dataframe_lower_u_star_i, psd_dataframe_lower_mass_u_star_i = psd_classified_per_interval_ustar(psd_dataframe_lower_i,
                                                                                                    psd_dataframe_lower_mass_i,
                                                                                                    indexes_timestamps_iceland)
    # Mean PSD per u_star morocco
    psd_dataframe_lower_u_star_avg_dlogd_m, psd_dataframe_lower_u_star_avg_dlogd_norm_m, psd_dataframe_lower_u_star_avg_dlogd_norm_lim_m, se_psd_dataframe_lower_u_star_avg_dlogd_m, se_psd_dataframe_lower_u_star_avg_dlogd_norm_m, se_psd_dataframe_lower_u_star_avg_dlogd_norm_lim_m, nb_samples_psd_dataframe_lower_u_star_m = psd_u_star_or_zeta_avg(
        psd_dataframe_lower_u_star_m, dlogd_fidas_morocco, lower_limit_PSD_bin_morocco, upper_limit_PSD_bin_morocco, indexes_timestamps_morocco,
        upper_limit_PSD=False)

    psd_dataframe_lower_mass_u_star_avg_dlogd_m, psd_dataframe_lower_mass_u_star_avg_dlogd_norm_m, psd_dataframe_lower_mass_u_star_avg_dlogd_norm_lim_m, se_psd_dataframe_lower_mass_u_star_avg_dlogd_m, se_psd_dataframe_lower_mass_u_star_avg_dlogd_norm_m, se_psd_dataframe_lower_mass_u_star_avg_dlogd_norm_lim_m, nb_samples_psd_dataframe_lower_mass_u_star_m = psd_u_star_or_zeta_avg(
        psd_dataframe_lower_mass_u_star_m, dlogd_fidas_morocco, lower_limit_PSD_bin_morocco, upper_limit_PSD_bin_morocco, indexes_timestamps_morocco,
        upper_limit_PSD=False)


    # Mean PSD per u_star iceland
    psd_dataframe_lower_u_star_avg_dlogd_i, psd_dataframe_lower_u_star_avg_dlogd_norm_i, psd_dataframe_lower_u_star_avg_dlogd_norm_lim_i, se_psd_dataframe_lower_u_star_avg_dlogd_i, se_psd_dataframe_lower_u_star_avg_dlogd_norm_i, se_psd_dataframe_lower_u_star_avg_dlogd_norm_lim_i, nb_samples_psd_dataframe_lower_u_star_i = psd_u_star_or_zeta_avg(
        psd_dataframe_lower_u_star_i, dlogd_fidas_iceland, lower_limit_PSD_bin_iceland, upper_limit_PSD_bin_iceland, indexes_timestamps_iceland,
        upper_limit_PSD=False)

    psd_dataframe_lower_mass_u_star_avg_dlogd_i, psd_dataframe_lower_mass_u_star_avg_dlogd_norm_i, psd_dataframe_lower_mass_u_star_avg_dlogd_norm_lim_i, se_psd_dataframe_lower_mass_u_star_avg_dlogd_i, se_psd_dataframe_lower_mass_u_star_avg_dlogd_norm_i, se_psd_dataframe_lower_mass_u_star_avg_dlogd_norm_lim_i, nb_samples_psd_dataframe_lower_mass_u_star_i = psd_u_star_or_zeta_avg(
        psd_dataframe_lower_mass_u_star_i, dlogd_fidas_iceland, lower_limit_PSD_bin_iceland, upper_limit_PSD_bin_iceland, indexes_timestamps_iceland,
        upper_limit_PSD=False)



    def plot_PSD_per_ustar():
        plt.rc('ytick', labelsize=15)
        plt.rc('xtick', labelsize=15)
        fig = plt.figure()
        spec = plt.GridSpec(ncols=2, nrows=2, height_ratios=[1, 1], width_ratios=[0.5, 0.5], left=0.1,
                            right=0.95, top=0.98, bottom=0.1, hspace=0.1,
                            wspace=0.26)  # 6 columns evenly divides both 2 & 3
        all_axes = []
        for i in range(2):
            ax1 = fig.add_subplot(spec[i, 0])  # row 0 with axes spanning 2 cols on evens
            ax2 = fig.add_subplot(spec[i, 1])
            all_axes = all_axes + [ax1] + [ax2]

        gs_extra1 = plt.GridSpec(1, 1, top=0.82, bottom=0.58, left=0.135, right=0.31)
        gs_extra2 = plt.GridSpec(1, 1, top=0.82, bottom=0.58, left=0.595, right=0.77)
        gs_extra3 = plt.GridSpec(1, 1, top=0.36, bottom=0.12, left=0.135, right=0.31)
        gs_extra4 = plt.GridSpec(1, 1, top=0.36, bottom=0.12, left=0.77, right=0.945)
        extra2 = fig.add_subplot(gs_extra2[0, 0])
        extra4 = fig.add_subplot(gs_extra4[0, 0])

        extra_axes = [extra2,extra4]
        for i in range(2):
            plt.setp(all_axes[i].get_xticklabels(), visible=False)
        colors_lab = ['indigo','purple', 'blue', 'darkblue','cyan', 'lightseagreen','green', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
                      'grey','black']

        #marks_morocco = ["-v", "-D", "-8", "-s", "-p", "-^", "-*", "-d", "-h", "->","-o","-x","-+","-P"]
        labels_u_star_intervals = np.sort(u_star_law.intervals.unique())
        labels_u_star_intervals = labels_u_star_intervals[0:-1]
        labels_u_star_intervals ='M'+labels_u_star_intervals + ' ms⁻¹'

        labels_u_star_intervals2 = np.sort(ustar0_EC.intervals.unique())
        labels_u_star_intervals2 = labels_u_star_intervals2[0:-1]
        labels_u_star_intervals2 ='I'+labels_u_star_intervals2 + ' ms⁻¹'

        labs_int = np.concatenate((labels_u_star_intervals[4:], labels_u_star_intervals2[4:]),axis=0)

        for i in range(4):
            ax = all_axes[i]
            if i==1:
                ax2 = extra_axes[0]
            elif i==3:
                ax2 = extra_axes[1]

            if i == 1:
                variab = psd_dataframe_lower_u_star_avg_dlogd_norm_lim_m
                variab2 = psd_dataframe_lower_u_star_avg_dlogd_norm_lim_i
                laby = 'Norm. dN/dlogd'
                tp = 7
                supt = 'Lower Fidas'
            if i == 3:
                variab = psd_dataframe_lower_mass_u_star_avg_dlogd_norm_lim_m
                variab2 = psd_dataframe_lower_mass_u_star_avg_dlogd_norm_lim_i
                laby = 'Norm. dM/dlogd'
                tp = 2
                supt = 'Lower Fidas'
            if i == 0:
                variab = psd_dataframe_lower_u_star_avg_dlogd_m
                variab2 = psd_dataframe_lower_u_star_avg_dlogd_i
                laby = ' dN/dlogd (# m-3)'
                tp = 1*10**8
                supt = 'Lower Fidas'
            if i == 2:
                variab = psd_dataframe_lower_mass_u_star_avg_dlogd_m
                variab2 = psd_dataframe_lower_mass_u_star_avg_dlogd_i
                laby = ' dM/dlogd (µgm-3)'
                tp = 5*10**3
                supt = 'Lower Fidas'


            for j in range(4,len(psd_dataframe_lower_mass_u_star_avg_dlogd_i)):
                ax.plot(diameters_fidas_iceland.diam_mean, variab2.loc[j, :], color=colors_lab[j])
                if i==1 or i==3:
                    ax2.plot(diameters_fidas_iceland.diam_mean, variab2.loc[j, :], color=colors_lab[j])

            for j in range(4,len(psd_dataframe_lower_mass_u_star_avg_dlogd_m)):
                ax.plot(diameters_fidas_morocco.diam_mean, variab.loc[j, :], "-P",
                        markersize=5, color=colors_lab[j])

                ax.set_ylabel(laby, fontsize=16)
                if i == 2 or i == 3:
                    ax.set_xlabel('Mean diameter (µm)', fontsize=16, labelpad=3)
                #ax.set_ylim(bottom=5 * 10 ** -4, top=1.1)  # 5*10**-4, top=0.65
                ax.set_xlim(0.18, 45)
                # ax1.set_xlabel('Mean diameter', fontsize=16)
                plt.rc('ytick', labelsize=13)
                ax.grid(b=True, which='major', color='k', linestyle='-')
                ax.grid(b=True, which='minor', color='lightgrey', linestyle='--')
                ax.yaxis.set_minor_locator(AutoMinorLocator())
                ax.set_xscale('log')
                ax.set_yscale('log')
                ax.title.set_text(supt)

                if i==1 or i==3:
                    ax2.plot(diameters_fidas_morocco.diam_mean, variab.loc[j, :], "-P",
                             markersize=5, color=colors_lab[j])
                    ax2.set_ylim(bottom=5 * 10 ** -4, top=tp)  # 5*10**-4, top=0.65
                    # ax1.set_xlabel('Mean diameter', fontsize=16)
                    plt.rc('ytick', labelsize=13)
                    ax2.set_xlim(0.18, 45)
                    ax2.grid(b=True, which='major', color='k', linestyle='-')
                    ax2.grid(b=True, which='minor', color='lightgrey', linestyle='--')
                    ax2.yaxis.set_minor_locator(AutoMinorLocator())
                    ax2.set_xscale('log')
                handles_, labels_ = ax.get_legend_handles_labels()
        fig.legend(handles,labs_int,bbox_to_anchor=(0.02, 0.03, 1.05, 0.2), loc='lower left', borderaxespad=0, ncol=7, fontsize=14,
                   handletextpad=0.2, columnspacing=0.8)
        fig.text(0.04, 0.97, 'a)', fontsize=22)
        fig.text(0.04, 0.51, 'b)', fontsize=22)
        fig.tight_layout()
        fig.set_size_inches(15, 15)
        fig.savefig(path_folder + name_png, dpi=600)


    plot_PSD_per_ustar()



lower_limit_PSD_bin=1 #This is to start in the interval 0.42-0.45
upper_limit_PSD_bin =''
PSDs_peru_star(psd_dataframe_lower_15avg_morocco, psd_dataframe_lower_mass_15avg_morocco,psd_dataframe_lower_15avg_iceland, psd_dataframe_lower_mass_15avg_iceland, indexes_timestamps_morocco,indexes_timestamps_iceland, diameters_fidas_morocco,diameters_fidas_iceland,dlogd_fidas_morocco,dlogd_fidas_iceland,
                                                         lower_limit_PSD_bin_morocco, upper_limit_PSD_bin_morocco,lower_limit_PSD_bin_iceland, upper_limit_PSD_bin_iceland,path_folder, 'Iceland_vs_morocco_PSD_per_ustar_from02')



psd_dataframe_lowe_m, psd_dataframe_lower_mas_m,psd_dataframe_lowe_i, psd_dataframe_lower_mas_i, indexes_timestamps_morocco,indexes_timestamps_iceland, diameters_morocco,diameters_iceland,dlogd_morocco,dlogd_iceland,
                                                         lower_limit_PSD_bin_morocco, upper_limit_PSD_bin_morocco,lower_limit_PSD_bin_iceland, upper_limit_PSD_bin_iceland,path_folder, name_png):
    plt.rc('ytick', labelsize=13)





####Working with welas data
#Load welas data from Iceland
def load_all_welas_data(specific_file):
    #We create a function to read the psd_ .nc netcdf file lev1a and convert it into a dataframe
    def open_sylvain_netcdf(path):

        #Open netcdf file
        f = nc(path, "r", format="NETCDF4")

        #First examination of the netcdf file
        f.variables

        for ncvar_name in f.variables:
            # List of name, units and shape of the variables in the netcdf file
            print(ncvar_name, f.variables[ncvar_name].units, f.variables[ncvar_name].shape)


        #Saving the metadata of time
        time_metadata_50hz = f.variables['time_series_50hz']
        time_start = datetime.strptime(time_metadata_50hz.getncattr('units')[14:34],'%d/%m/%Y %H:%M:%S')
        #Accessing data from time
        time_var = ma.getdata(f.variables['time_series_50hz'][:])
        time_end = datetime.strptime(time.strftime('%d/%m/%Y %H:%M:%S',time.localtime(time_start.timestamp()+time_var[-1])),'%d/%m/%Y %H:%M:%S')
        date_time_50hz = pd.date_range(time_start,time_end,  periods= time_var.shape[0], tz='UTC')

        time_metadata_1hz = f.variables['time_series_1hz']
        time_start = datetime.strptime(time_metadata_1hz.getncattr('units')[14:34],'%d/%m/%Y %H:%M:%S')
        #Accessing data from time
        time_var = ma.getdata(f.variables['time_series_1hz'][:])
        time_end = datetime.strptime(time.strftime('%d/%m/%Y %H:%M:%S',time.localtime(time_start.timestamp()+time_var[-1])),'%d/%m/%Y %H:%M:%S')
        date_time_1hz = pd.date_range(time_start,time_end,  periods= time_var.shape[0], tz='UTC')


        #We construct a dataframe with datetime and main variables of the netcdf file
        #Variables: psd_up, diam_min, diam_mean and diam_max
        #sonics3d= pd.DataFrame()
        #for idx, ncvar_name in enumerate(list(f.variables)[4:20]):
        #        ncvar_val = f.variables[ncvar_name][:]
                # Removing the mask
        #        ncvar_val = ma.getdata(ncvar_val)
        #        sonics3d[ncvar_name]=ncvar_val

        #sonics3d.index = date_time_50hz # setting 'date' as index
        #heights=['u_1','v_1','w_1','t_1','u_2','v_2','w_2','t_2','u_3','v_3','w_3','t_3','u_4','v_4','w_4','t_4']
        #height_sonics3d = float((sonics3d.columns[0][8:11]).replace('_', '.'))
        #sonics3d.columns=heights

        welas2_7= pd.DataFrame()
        for idx, ncvar_name in enumerate(list(f.variables)[20:34]):
                ncvar_val = f.variables[ncvar_name][:]
                # Removing the mask
                ncvar_val = ma.getdata(ncvar_val)
                welas2_7[ncvar_name]=ncvar_val
        welas2_7=  welas2_7.replace(-999, np.nan)  # This is to replace all the -9999 by nans
        welas2_7.index = date_time_1hz # setting 'date' as index
        welas2_7['Cn']= welas2_7.iloc[:, 0:(welas2_7.shape[1])].sum(axis=1,min_count=1)
        bins = ['Bin' + str(n + 1) for n in range(14)]
        bins.append('Cn')
        height_welas2_7=float((welas2_7.columns[0][7:10]).replace('_','.'))
        welas2_7.columns=bins

        welas3_7= pd.DataFrame()
        for idx, ncvar_name in enumerate(list(f.variables)[34:48]):
                ncvar_val = f.variables[ncvar_name][:]
                # Removing the mask
                ncvar_val = ma.getdata(ncvar_val)
                welas3_7[ncvar_name]=ncvar_val
        welas3_7 = welas3_7.replace(-999, np.nan)
        welas3_7.index = date_time_1hz # setting 'date' as index
        welas3_7['Cn']= welas3_7.iloc[:, 0:(welas3_7.shape[1])].sum(axis=1,min_count=1)
        height_welas3_7=float((welas3_7.columns[0][7:10]).replace('_','.'))
        welas3_7.columns = bins

        welas1_7= pd.DataFrame()
        for idx, ncvar_name in enumerate(list(f.variables)[48:62]):
                ncvar_val = f.variables[ncvar_name][:]
                # Removing the mask
                ncvar_val = ma.getdata(ncvar_val)
                welas1_7[ncvar_name]=ncvar_val
        welas1_7 = welas1_7.replace(-999, np.nan)
        welas1_7.index = date_time_1hz # setting 'date' as index
        welas1_7['Cn']= welas1_7.iloc[:, 0:(welas1_7.shape[1])].sum(axis=1,min_count=1)
        height_welas1_7=float((welas1_7.columns[0][7:10]).replace('_','.'))
        welas1_7.columns = bins
        diameters = pd.DataFrame(f.variables['diameter'][:])
        dlogd=pd.DataFrame(f.variables['Log10(delta_diameter)'][:])
        #Close the netcdf file
        f.close()

        return welas1_7,height_welas1_7,welas2_7,height_welas2_7,welas3_7,height_welas3_7,dlogd,diameters

    #sonics3d_complete = pd.DataFrame()  # To create an empty data frame
    welas1_7_complete =pd.DataFrame()
    welas2_7_complete=pd.DataFrame()
    welas3_7_complete=pd.DataFrame()
    #height_sonics3d_complete=[]
    height_welas1_7_complete=[]
    height_welas2_7_complete = []
    height_welas3_7_complete = []

    path_dia = '/home/Earth/cgonzal6/Documents/Cristina/iceland/datos_sylvain_islandia/'
    print(path_dia)
    if len(specific_file)!=0:
        name_file=specific_file
        welas1_7, height_welas1_7, welas2_7, height_welas2_7, welas3_7, height_welas3_7, dlogd, diameters = open_sylvain_netcdf(
            path_dia + name_file)
        welas1_7_complete = welas1_7_complete.append(welas1_7)
        height_welas1_7_complete= height_welas1_7_complete.append(height_welas1_7)
        welas2_7_complete = welas2_7_complete.append(welas2_7)
        height_welas2_7_complete = height_welas2_7_complete.append(height_welas2_7)
        welas3_7_complete = welas3_7_complete.append(welas3_7)
        height_welas3_7_complete = height_welas3_7_complete.append(height_welas3_7)
    else:
        all_files=os.listdir(path_dia)
        all_files.sort()
        for name_file in all_files:
            if name_file.endswith(".nc"):
                welas1_7,height_welas1_7,welas2_7,height_welas2_7,welas3_7,height_welas3_7,dlogd,diameters=open_sylvain_netcdf(path_dia+name_file)
                #sonics3d_complete=sonics3d_complete.append(sonics3d)
                #height_sonics3d_complete = np.append(height_sonics3d_complete, np.array(height_sonics3d))
                welas1_7_complete=welas1_7_complete.append(welas1_7)
                height_welas1_7_complete=np.append(height_welas1_7_complete,np.array(height_welas1_7))
                welas2_7_complete=welas2_7_complete.append(welas2_7)
                height_welas2_7_complete=np.append(height_welas2_7_complete,np.array(height_welas2_7))
                welas3_7_complete=welas3_7_complete.append(welas3_7)
                height_welas3_7_complete=np.append(height_welas3_7_complete,np.array(height_welas3_7))
    #height_sonics3d_complete=pd.DataFrame(height_sonics3d_complete)
    #height_sonics3d_complete.index=height_sonics3d_complete.index
    #height_welas1_7_complete=pd.DataFrame(height_welas1_7_complete)
    #height_welas1_7_complete.index=welas1_7_complete.index
    #height_welas2_7_complete = pd.DataFrame(height_welas2_7_complete)
    #height_welas2_7_complete.index = welas2_7_complete.index
    #height_welas3_7_complete = pd.DataFrame(height_welas3_7_complete)
    #height_welas3_7_complete.index = welas3_7_complete.index

    return welas1_7_complete,height_welas1_7_complete,welas2_7_complete,height_welas2_7_complete,welas3_7_complete,height_welas3_7_complete,dlogd,diameters

welas1,height_welas1,welas2,height_welas2,welas3,height_welas3,dlogd_welas_iceland,diameters_welas_iceland=load_all_welas_data(specific_file='')

#15min average
welas1_15avg_iceland=welas1.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00
welas2_15avg_iceland=welas2.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00
welas3_15avg_iceland=welas3.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00

del welas1,welas2,welas3

###Fidas 1_ upper level2
path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev2/fidas1_upper/psd_upper_15avg_20210811_173000.nc'
psd_dataframe_upper_15avg_iceland, diameters_fidas_iceland=open_psd_netcdf(path)
psd_dataframe_upper_15avg_iceland= psd_dataframe_upper_15avg_iceland.replace(-9999, np.nan)

psd_dataframe_upper_15avg_iceland['Cn'] = psd_dataframe_upper_15avg_iceland.iloc[:, 0:(psd_dataframe_upper_15avg_iceland.shape[1])].sum(axis=1, min_count=1)

###Fidas 2_ lower level2
path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev2/fidas2_lower/psd_lower_15avg_20210811_173000.nc'
psd_dataframe_lower_15avg_iceland, diameters_fidas_iceland=open_psd_netcdf(path)
psd_dataframe_lower_15avg_iceland= psd_dataframe_lower_15avg_iceland.replace(-9999, np.nan)

psd_dataframe_lower_15avg_iceland['Cn'] = psd_dataframe_lower_15avg_iceland.iloc[:, 0:(psd_dataframe_lower_15avg_iceland.shape[1])].sum(axis=1, min_count=1)

#We change diam_mean because we want this to be sqrt(diam_min*diam_max)
diameters_fidas_iceland['diam_mean']=np.sqrt(diameters_fidas_iceland.diam_min*diameters_fidas_iceland.diam_max)
dlogd_fidas_iceland = [(math.log10(diameters_fidas_iceland.diam_max.iloc[idx] * pow(10, -6)) - math.log10(diameters_fidas_iceland.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters_fidas_iceland))]

#We select the common periods in which fidas and welas were working at the same time
welas1_15avg_iceland=welas1_15avg_iceland.loc[welas1_15avg_iceland.index[0]:psd_dataframe_lower_15avg_iceland.index[-1]]
welas2_15avg_iceland=welas2_15avg_iceland.loc[welas1_15avg_iceland.index[0]:welas1_15avg_iceland.index[-1]]
welas3_15avg_iceland=welas3_15avg_iceland.loc[welas1_15avg_iceland.index[0]:welas1_15avg_iceland.index[-1]]
psd_dataframe_lower_15avg_iceland=psd_dataframe_lower_15avg_iceland.loc[welas1_15avg_iceland.index[0]:welas1_15avg_iceland.index[-1]]
psd_dataframe_upper_15avg_iceland=psd_dataframe_upper_15avg_iceland.loc[welas1_15avg_iceland.index[0]:welas1_15avg_iceland.index[-1]]

psd_dataframe_upper_15avg_iceland.iloc[psd_dataframe_lower_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
psd_dataframe_lower_15avg_iceland.iloc[psd_dataframe_upper_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan

welas1_15avg_iceland.iloc[psd_dataframe_upper_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
welas2_15avg_iceland.iloc[psd_dataframe_upper_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
welas3_15avg_iceland.iloc[psd_dataframe_upper_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan

psd_dataframe_upper_15avg_iceland.iloc[welas1_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
psd_dataframe_lower_15avg_iceland.iloc[welas1_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
psd_dataframe_upper_15avg_iceland.iloc[welas2_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
psd_dataframe_lower_15avg_iceland.iloc[welas2_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
psd_dataframe_upper_15avg_iceland.iloc[welas3_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
psd_dataframe_lower_15avg_iceland.iloc[welas3_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan

welas1_15avg_iceland.iloc[welas2_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
welas1_15avg_iceland.iloc[welas3_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
welas2_15avg_iceland.iloc[welas1_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
welas2_15avg_iceland.iloc[welas3_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
welas3_15avg_iceland.iloc[welas2_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
welas3_15avg_iceland.iloc[welas1_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan

#We convert concentrations to mass
#Original data in #/cm³. We transfor them to micrograms/m³
welas1_mass_15avg_iceland=PSD_in_mass(welas1_15avg_iceland, diameters_welas_iceland,'')
welas1_15avg_iceland=welas1_15avg_iceland* pow(10, 6)  # we transform Particles/cm³ to Particles/m³
welas2_mass_15avg_iceland=PSD_in_mass(welas2_15avg_iceland, diameters_welas_iceland,'')
welas2_15avg_iceland=welas2_15avg_iceland* pow(10, 6)  # we transform Particles/cm³ to Particles/m³
welas3_mass_15avg_iceland=PSD_in_mass(welas3_15avg_iceland, diameters_welas_iceland,'')
welas3_15avg_iceland=welas3_15avg_iceland* pow(10, 6)  # we transform Particles/cm³ to Particles/m³
psd_dataframe_upper_mass_15avg_iceland = PSD_in_mass(psd_dataframe_upper_15avg_iceland, diameters_fidas_iceland, 'log_mean')
psd_dataframe_upper_15avg_iceland = psd_dataframe_upper_15avg_iceland * pow(10, 6)  # we transform Particles/cm³ to Particles/m³
psd_dataframe_lower_mass_15avg_iceland = PSD_in_mass(psd_dataframe_lower_15avg_iceland, diameters_fidas_iceland, 'log_mean')
psd_dataframe_lower_15avg_iceland = psd_dataframe_lower_15avg_iceland * pow(10, 6)  # we transform Particles/cm³ to Particles/m³

#We create the same columns than in diameters_fidas
diameters_welas_iceland['diam_min']=diameters_welas_iceland[0]/np.sqrt(10**dlogd_welas_iceland[0])
diameters_welas_iceland['diam_max']=(diameters_welas_iceland[0])**2/diameters_welas_iceland['diam_min']
diameters_welas_iceland=diameters_welas_iceland.iloc[:,1:]

##Mean PSD of the whole campaign
psd_fidas1_iceland_avg_dlogd,psd_fidas1_iceland_avg_dlogd_norm,se_psd_fidas1_iceland_avg_dlogd,se_psd_fidas1_iceland_avg_dlogd_norm,nb_samples_fidas1_iceland=PSD_mean(
    psd_dataframe_upper_15avg_iceland, dlogd_fidas_iceland,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_fidas2_iceland_avg_dlogd,psd_fidas2_iceland_avg_dlogd_norm,se_psd_fidas2_iceland_avg_dlogd,se_psd_fidas2_iceland_avg_dlogd_norm,nb_samples_fidas2_iceland=PSD_mean(
    psd_dataframe_lower_15avg_iceland, dlogd_fidas_iceland,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_welas1_iceland_avg_dlogd,psd_welas1_iceland_avg_dlogd_norm,se_psd_welas1_iceland_avg_dlogd,se_psd_welas1_iceland_avg_dlogd_norm,nb_samples_welas1_iceland=PSD_mean(
    welas1_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_welas2_iceland_avg_dlogd,psd_welas2_iceland_avg_dlogd_norm,se_psd_welas2_iceland_avg_dlogd,se_psd_welas2_iceland_avg_dlogd_norm,nb_samples_welas2_iceland=PSD_mean(
    welas2_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_welas3_iceland_avg_dlogd,psd_welas3_iceland_avg_dlogd_norm,se_psd_welas3_iceland_avg_dlogd,se_psd_welas3_iceland_avg_dlogd_norm,nb_samples_welas3_iceland=PSD_mean(
    welas3_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)


psd_fidas1_mass_iceland_avg_dlogd,psd_fidas1_mass_iceland_avg_dlogd_norm,se_psd_fidas1_mass_iceland_avg_dlogd,se_psd_fidas1_mass_iceland_avg_dlogd_norm,nb_samples_fidas1_mass_iceland=PSD_mean(
    psd_dataframe_upper_mass_15avg_iceland, dlogd_fidas_iceland,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_fidas2_mass_iceland_avg_dlogd,psd_fidas2_mass_iceland_avg_dlogd_norm,se_psd_fidas2_mass_iceland_avg_dlogd,se_psd_fidas2_mass_iceland_avg_dlogd_norm,nb_samples_fidas2_mass_iceland=PSD_mean(
    psd_dataframe_lower_mass_15avg_iceland, dlogd_fidas_iceland,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_welas1_mass_iceland_avg_dlogd,psd_welas1_mass_iceland_avg_dlogd_norm,se_psd_welas1_mass_iceland_avg_dlogd,se_psd_welas1_mass_iceland_avg_dlogd_norm,nb_samples_welas1_mass_iceland=PSD_mean(
    welas1_mass_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_welas2_mass_iceland_avg_dlogd,psd_welas2_mass_iceland_avg_dlogd_norm,se_psd_welas2_mass_iceland_avg_dlogd,se_psd_welas2_mass_iceland_avg_dlogd_norm,nb_samples_welas2_mass_iceland=PSD_mean(
    welas2_mass_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_welas3_mass_iceland_avg_dlogd,psd_welas3_mass_iceland_avg_dlogd_norm,se_psd_welas3_mass_iceland_avg_dlogd,se_psd_welas3_mass_iceland_avg_dlogd_norm,nb_samples_welas3_mass_iceland=PSD_mean(
    welas3_mass_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)


# We plot the PSD calculating averages, median and percentiles taking into account each bin
def plot_PSD_together_upper_lower_per_bin(psd_fidas1_4sept_avg_dlogd,psd_fidas2_4sept_avg_dlogd,welas1_7_avg_dlogd,welas2_7_avg_dlogd,welas3_7_avg_dlogd,psd_fidas1_4sept_avg_dlogd_norm,psd_fidas2_4sept_avg_dlogd_norm,welas1_7_avg_dlogd_norm,welas2_7_avg_dlogd_norm,welas3_7_avg_dlogd_norm,psd_fidas1_mass_4sept_avg_dlogd,psd_fidas2_mass_4sept_avg_dlogd,welas1_7_mass_avg_dlogd,welas2_7_mass_avg_dlogd,welas3_7_mass_avg_dlogd,psd_fidas1_mass_4sept_avg_dlogd_norm,psd_fidas2_mass_4sept_avg_dlogd_norm,welas1_7_mass_avg_dlogd_norm,welas2_7_mass_avg_dlogd_norm,welas3_7_mass_avg_dlogd_norm,diameters,diameters_welas,label1,label2,label3,label4,label5,path_folder, name):

    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,
                                                  gridspec_kw={'hspace': 0.07})

    # Subplot particles
    ax1.plot(diameters.diam_mean, psd_fidas1_4sept_avg_dlogd, '.-', markersize=4, label=label1,
             color='red')
    ax1.plot(diameters.diam_mean, psd_fidas2_4sept_avg_dlogd, '.-', markersize=4, label=label2,
             color='blue')
    ax1.plot(diameters_welas.diam_mean, welas1_7_avg_dlogd, '.-', markersize=4, label=label3,
             color='orange')
    if len(welas2_7_avg_dlogd)!=0:
        ax1.plot(diameters_welas.diam_mean, welas2_7_avg_dlogd, '.-', markersize=4, label=label4,
                 color='green')
        ax1.plot(diameters_welas.diam_mean, welas3_7_avg_dlogd, '.-', markersize=4, label=label5,
                 color='yellow')
    ax1.legend(loc='upper center',
               bbox_to_anchor=(1.1, 1.3), fontsize=14, fancybox=False, shadow=False, ncol=4)
    ax1.set_ylabel('dN/dlogd (# m⁻³)', fontsize=18, labelpad=-1)
    ax1.set_xlim(0.18, 43)
    # ax1.set_ylim(bottom=1 * pow(10, 3), top=4 * pow(10, 8))
    # ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=16)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')

    # Subplot particles
    ax2.plot(diameters.diam_mean, psd_fidas1_4sept_avg_dlogd_norm, '.-', markersize=4,
             label=label1, color='red')
    ax2.plot(diameters.diam_mean, psd_fidas2_4sept_avg_dlogd_norm, '.-', markersize=4,
             label=label2, color='blue')
    ax2.plot(diameters_welas.diam_mean, welas1_7_avg_dlogd_norm, '.-', markersize=4, label=label3,
             color='orange')
    if len(welas2_7_avg_dlogd)!=0:
        ax2.plot(diameters_welas.diam_mean, welas2_7_avg_dlogd_norm, '.-', markersize=4, label=label4,
                 color='green')
        ax2.plot(diameters_welas.diam_mean, welas3_7_avg_dlogd_norm, '.-', markersize=4, label=label5,
                 color='yellow')
    ax2.set_xlim(0.18, 43)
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
    ax3.plot(diameters.diam_mean, psd_fidas1_mass_4sept_avg_dlogd, '.-', markersize=4,
             label=label1, color='red')
    ax3.plot(diameters.diam_mean, psd_fidas2_mass_4sept_avg_dlogd, '.-', markersize=4,
             label=label2, color='blue')
    ax3.plot(diameters_welas.diam_mean, welas1_7_mass_avg_dlogd, '.-', markersize=4, label=label3,
             color='orange')
    if len(welas2_7_avg_dlogd)!=0:
        ax3.plot(diameters_welas.diam_mean, welas2_7_mass_avg_dlogd, '.-', markersize=4, label=label4,
                 color='green')
        ax3.plot(diameters_welas.diam_mean, welas3_7_mass_avg_dlogd, '.-', markersize=4, label=label5,
                 color='yellow')
    ax3.set_xlim(0.18, 43)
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
    ax4.plot(diameters.diam_mean, psd_fidas1_mass_4sept_avg_dlogd_norm, '.-', markersize=4,
             label=label1, color='red')
    ax4.plot(diameters.diam_mean, psd_fidas2_mass_4sept_avg_dlogd_norm, '.-', markersize=4,
             label=label2, color='blue')
    ax4.plot(diameters_welas.diam_mean, welas1_7_mass_avg_dlogd_norm, '.-', markersize=4, label=label3,
             color='orange')
    if len(welas2_7_avg_dlogd)!=0:
        ax4.plot(diameters_welas.diam_mean, welas2_7_mass_avg_dlogd_norm, '.-', markersize=4, label=label4,
              color='green')
        ax4.plot(diameters_welas.diam_mean, welas3_7_mass_avg_dlogd_norm, '.-', markersize=4, label=label5,
                 color='yellow')
    ax4.set_xlim(0.18, 43)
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

path_folder = '/home/Earth/cgonzal6/Documents/Cristina/iceland/Graphs/'
plot_PSD_together_upper_lower_per_bin(psd_fidas1_iceland_avg_dlogd,psd_fidas2_iceland_avg_dlogd,psd_welas1_iceland_avg_dlogd, psd_welas2_iceland_avg_dlogd,psd_welas3_iceland_avg_dlogd,psd_fidas1_iceland_avg_dlogd_norm,psd_fidas2_iceland_avg_dlogd_norm,psd_welas1_iceland_avg_dlogd_norm,psd_welas2_iceland_avg_dlogd_norm,psd_welas3_iceland_avg_dlogd_norm,psd_fidas1_mass_iceland_avg_dlogd,psd_fidas2_mass_iceland_avg_dlogd,psd_welas1_mass_iceland_avg_dlogd,psd_welas2_mass_iceland_avg_dlogd,psd_welas3_mass_iceland_avg_dlogd,psd_fidas1_mass_iceland_avg_dlogd_norm,psd_fidas2_mass_iceland_avg_dlogd_norm,psd_welas1_mass_iceland_avg_dlogd_norm,psd_welas2_mass_iceland_avg_dlogd_norm,psd_welas3_mass_iceland_avg_dlogd_norm,diameters_fidas_iceland,diameters_welas_iceland,'Fidas 1_upper','Fidas 2_lower','Welas 1','Welas 2','Welas 3',path_folder, 'PSD_iceland_comparison.png')

##Mean PSD of the whole campaign selecting the common size range
#diameters_welas common range: 0.36517 0.42170  0.48697 micrometer
                            #  8.65964 8.97687  9.30572 micrometer
#diameters_fidas common range: 0.39240 0.40679 0.42170 micrometer
                            #  8.65964 8.97687  9.30572 micrometer

psd_fidas1_iceland_avg_dlogd,psd_fidas1_iceland_avg_dlogd_norm,se_psd_fidas1_iceland_avg_dlogd,se_psd_fidas1_iceland_avg_dlogd_norm,nb_samples_fidas1_iceland=PSD_mean(
    psd_dataframe_upper_15avg_iceland, dlogd_fidas_iceland,'',44,only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=True)

psd_fidas2_iceland_avg_dlogd,psd_fidas2_iceland_avg_dlogd_norm,se_psd_fidas2_iceland_avg_dlogd,se_psd_fidas2_iceland_avg_dlogd_norm,nb_samples_fidas2_iceland=PSD_mean(
    psd_dataframe_lower_15avg_iceland, dlogd_fidas_iceland,'',44,only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=True)

psd_welas1_iceland_avg_dlogd,psd_welas1_iceland_avg_dlogd_norm,se_psd_welas1_iceland_avg_dlogd,se_psd_welas1_iceland_avg_dlogd_norm,nb_samples_welas1_iceland=PSD_mean(
    welas1_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),2,'',only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=False)

psd_welas2_iceland_avg_dlogd,psd_welas2_iceland_avg_dlogd_norm,se_psd_welas2_iceland_avg_dlogd,se_psd_welas2_iceland_avg_dlogd_norm,nb_samples_welas2_iceland=PSD_mean(
    welas2_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),2,'',only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=False)

psd_welas3_iceland_avg_dlogd,psd_welas3_iceland_avg_dlogd_norm,se_psd_welas3_iceland_avg_dlogd,se_psd_welas3_iceland_avg_dlogd_norm,nb_samples_welas3_iceland=PSD_mean(
    welas3_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),2,'',only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=False)


psd_fidas1_mass_iceland_avg_dlogd,psd_fidas1_mass_iceland_avg_dlogd_norm,se_psd_fidas1_mass_iceland_avg_dlogd,se_psd_fidas1_mass_iceland_avg_dlogd_norm,nb_samples_fidas1_mass_iceland=PSD_mean(
    psd_dataframe_upper_mass_15avg_iceland, dlogd_fidas_iceland,'',44,only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=True)

psd_fidas2_mass_iceland_avg_dlogd,psd_fidas2_mass_iceland_avg_dlogd_norm,se_psd_fidas2_mass_iceland_avg_dlogd,se_psd_fidas2_mass_iceland_avg_dlogd_norm,nb_samples_fidas2_mass_iceland=PSD_mean(
    psd_dataframe_lower_mass_15avg_iceland, dlogd_fidas_iceland,'',44,only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=True)

psd_welas1_mass_iceland_avg_dlogd,psd_welas1_mass_iceland_avg_dlogd_norm,se_psd_welas1_mass_iceland_avg_dlogd,se_psd_welas1_mass_iceland_avg_dlogd_norm,nb_samples_welas1_mass_iceland=PSD_mean(
    welas1_mass_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),2,'',only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=False)

psd_welas2_mass_iceland_avg_dlogd,psd_welas2_mass_iceland_avg_dlogd_norm,se_psd_welas2_mass_iceland_avg_dlogd,se_psd_welas2_mass_iceland_avg_dlogd_norm,nb_samples_welas2_mass_iceland=PSD_mean(
    welas2_mass_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),2,'',only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=False)

psd_welas3_mass_iceland_avg_dlogd,psd_welas3_mass_iceland_avg_dlogd_norm,se_psd_welas3_mass_iceland_avg_dlogd,se_psd_welas3_mass_iceland_avg_dlogd_norm,nb_samples_welas3_mass_iceland=PSD_mean(
    welas3_mass_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),2,'',only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=False)

plot_PSD_together_upper_lower_per_bin(psd_fidas1_iceland_avg_dlogd,psd_fidas2_iceland_avg_dlogd,psd_welas1_iceland_avg_dlogd,psd_welas2_iceland_avg_dlogd,psd_welas3_iceland_avg_dlogd,psd_fidas1_iceland_avg_dlogd_norm,psd_fidas2_iceland_avg_dlogd_norm,psd_welas1_iceland_avg_dlogd_norm,psd_welas2_iceland_avg_dlogd_norm,psd_welas3_iceland_avg_dlogd_norm,psd_fidas1_mass_iceland_avg_dlogd,psd_fidas2_mass_iceland_avg_dlogd,psd_welas1_mass_iceland_avg_dlogd,psd_welas2_mass_iceland_avg_dlogd,psd_welas3_mass_iceland_avg_dlogd,psd_fidas1_mass_iceland_avg_dlogd_norm,psd_fidas2_mass_iceland_avg_dlogd_norm,psd_welas1_mass_iceland_avg_dlogd_norm,psd_welas2_mass_iceland_avg_dlogd_norm,psd_welas3_mass_iceland_avg_dlogd_norm,diameters_fidas_iceland,diameters_welas_iceland,'Fidas 1_upper','Fidas 2_lower','Welas 1','Welas 2','Welas 3',path_folder, 'PSD_iceland_comparison_same_size_range.png')


######Morocco data
corrected_val = False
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
psd_dataframe_upper_15avg_morocco = pd.DataFrame()
psd_dataframe_lower_15avg_morocco = pd.DataFrame()

# We open and combine both files (from 3rd to 7th Sept and from 7th Sept to 1st Oct)
for i in range(len(path_lower)):
    ### We open all the netcdf files of the campaign and save each one in one element of a list (array of arrays)
    psd_dataframe_upper_aux, diameters_fidas_morocco = open_psd_level2_netcdf(path_upper[i])
    psd_dataframe_lower_aux, diameters_fidas_morocco = open_psd_level2_netcdf(path_lower[i])
    psd_dataframe_upper_15avg_morocco = psd_dataframe_upper_15avg_morocco.append(psd_dataframe_upper_aux)
    psd_dataframe_lower_15avg_morocco = psd_dataframe_lower_15avg_morocco.append(psd_dataframe_lower_aux)

del psd_dataframe_upper_aux, psd_dataframe_lower_aux
# We fill the gaps between files with nans
psd_dataframe_upper_15avg_morocco = psd_dataframe_upper_15avg_morocco.reindex(
    pd.date_range(start=psd_dataframe_upper_15avg_morocco.index[0], end=psd_dataframe_upper_15avg_morocco.index[-1], freq='15min'))
psd_dataframe_lower_15avg_morocco = psd_dataframe_lower_15avg_morocco.reindex(
    pd.date_range(start=psd_dataframe_lower_15avg_morocco.index[0], end=psd_dataframe_lower_15avg_morocco.index[-1], freq='15min'))


psd_welas_avg15_morocco, diameters_welas_morocco=open_psd_level2_netcdf('/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/welas/psd_welas_15avg_20190903_110000.nc')


# We replace -9999 values by nans
psd_dataframe_upper_15avg_morocco = psd_dataframe_upper_15avg_morocco.replace(-9999, np.nan)
psd_dataframe_lower_15avg_morocco = psd_dataframe_lower_15avg_morocco.replace(-9999, np.nan)
psd_welas_avg15_morocco = psd_welas_avg15_morocco.replace(-9999, np.nan)



##For some applications we want to limit the interval to 0.20 to 17.78microns
if limit_int == True:
    psd_dataframe_upper_15avg_morocco = psd_dataframe_upper_15avg_morocco.iloc[:, 10:73]
    psd_dataframe_upper_15avg_morocco = psd_dataframe_upper_15avg_morocco.T.reset_index(drop=True).T
    psd_dataframe_lower_15avg_morocco = psd_dataframe_lower_15avg_morocco.iloc[:, 10:73]
    psd_dataframe_lower_15avg_morocco = psd_dataframe_lower_15avg_morocco.T.reset_index(drop=True).T
    diameters_fidas_morocco = diameters_fidas_morocco[10:73].reset_index(drop=True)
    psd_welas_avg15_morocco = psd_welas_avg15_morocco.iloc[:, 10:73]
    psd_welas_avg15_morocco = psd_welas_avg15_morocco.T.reset_index(drop=True).T
    diameters_welas_morocco = diameters_welas_morocco[10:73].reset_index(drop=True)

interval_of_study_start = '2019-09-03 11:15:00'
interval_of_study_end = '2019-09-29 23:45:00'

psd_dataframe_lower_15avg_morocco = psd_dataframe_lower_15avg_morocco.loc[interval_of_study_start:interval_of_study_end]
psd_dataframe_upper_15avg_morocco = psd_dataframe_upper_15avg_morocco.loc[interval_of_study_start:interval_of_study_end]
psd_welas_avg15_morocco = psd_welas_avg15_morocco.loc[interval_of_study_start:interval_of_study_end]

psd_dataframe_upper_15avg_morocco['Cn'] = psd_dataframe_upper_15avg_morocco.iloc[:, 0:(psd_dataframe_upper_15avg_morocco.shape[1])].sum(axis=1, min_count=1)
psd_dataframe_lower_15avg_morocco['Cn'] = psd_dataframe_lower_15avg_morocco.iloc[:, 0:(psd_dataframe_lower_15avg_morocco.shape[1])].sum(axis=1, min_count=1)
psd_welas_avg15_morocco['Cn'] = psd_welas_avg15_morocco.iloc[:, 0:(psd_welas_avg15_morocco.shape[1])].sum(axis=1, min_count=1)

#We select the common periods in which fidas and welas were working at the same time
psd_dataframe_upper_15avg_morocco.iloc[psd_dataframe_lower_15avg_morocco.Cn.isna().nonzero()[0], :] = np.nan
psd_dataframe_lower_15avg_morocco.iloc[psd_dataframe_upper_15avg_morocco.Cn.isna().nonzero()[0], :] = np.nan

psd_welas_avg15_morocco.iloc[psd_dataframe_upper_15avg_morocco.Cn.isna().nonzero()[0], :] = np.nan

psd_dataframe_upper_15avg_morocco.iloc[psd_welas_avg15_morocco.Cn.isna().nonzero()[0], :] = np.nan
psd_dataframe_lower_15avg_morocco.iloc[psd_welas_avg15_morocco.Cn.isna().nonzero()[0], :] = np.nan

# We transform psd from number to mass in micrograms/m³
psd_dataframe_upper_mass_15avg_morocco = PSD_in_mass(psd_dataframe_upper_15avg_morocco, diameters_fidas_morocco, 'log_mean')
psd_dataframe_upper_15avg_morocco = psd_dataframe_upper_15avg_morocco * pow(10, 6)  # we transform Particles/cm³ to Particles/m³

psd_dataframe_lower_mass_15avg_morocco = PSD_in_mass(psd_dataframe_lower_15avg_morocco, diameters_fidas_morocco, 'log_mean')
psd_dataframe_lower_15avg_morocco = psd_dataframe_lower_15avg_morocco * pow(10, 6)  # we transform Particles/cm³ to Particles/m³

psd_welas_mass_avg15_morocco = PSD_in_mass(psd_welas_avg15_morocco, diameters_welas_morocco, 'log_mean')
psd_welas_avg15_morocco = psd_welas_avg15_morocco* pow(10, 6)  # we transform Particles/cm³ to Particles/m³


dlogd_fidas_morocco = [(math.log10(diameters_fidas_morocco.diam_max.iloc[idx] * pow(10, -6)) - math.log10(diameters_fidas_morocco.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters_fidas_morocco))]

dlogd_welas_morocco = [(math.log10(diameters_welas_morocco.diam_max.iloc[idx] * pow(10, -6)) - math.log10(diameters_welas_morocco.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters_welas_morocco))]



##Mean PSD of the whole campaign
psd_fidas1_morocco_avg_dlogd,psd_fidas1_morocco_avg_dlogd_norm,se_psd_fidas1_morocco_avg_dlogd,se_psd_fidas1_morocco_avg_dlogd_norm,nb_samples_fidas1_iceland=PSD_mean(
    psd_dataframe_upper_15avg_morocco, dlogd_fidas_morocco,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_fidas2_morocco_avg_dlogd,psd_fidas2_morocco_avg_dlogd_norm,se_psd_fidas2_morocco_avg_dlogd,se_psd_fidas2_morocco_avg_dlogd_norm,nb_samples_fidas2_morocco=PSD_mean(
    psd_dataframe_lower_15avg_morocco, dlogd_fidas_morocco,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_welas_morocco_avg_dlogd,psd_welas_morocco_avg_dlogd_norm,se_psd_welas_morocco_avg_dlogd,se_psd_welas_morocco_avg_dlogd_norm,nb_samples_welas_morocco=PSD_mean(
    psd_welas_avg15_morocco, dlogd_welas_morocco,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_fidas1_mass_morocco_avg_dlogd,psd_fidas1_mass_morocco_avg_dlogd_norm,se_psd_fidas1_mass_morocco_avg_dlogd,se_psd_fidas1_mass_morocco_avg_dlogd_norm,nb_samples_fidas1_mass_morocco=PSD_mean(
    psd_dataframe_upper_mass_15avg_morocco, dlogd_fidas_morocco,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_fidas2_mass_morocco_avg_dlogd,psd_fidas2_mass_morocco_avg_dlogd_norm,se_psd_fidas2_mass_morocco_avg_dlogd,se_psd_fidas2_mass_morocco_avg_dlogd_norm,nb_samples_fidas2_mass_morocco=PSD_mean(
    psd_dataframe_lower_mass_15avg_morocco, dlogd_fidas_morocco,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_welas_mass_morocco_avg_dlogd,psd_welas_mass_morocco_avg_dlogd_norm,se_psd_welas_mass_morocco_avg_dlogd,se_psd_welas_mass_morocco_avg_dlogd_norm,nb_samples_welas_mass_morocco=PSD_mean(
    psd_welas_mass_avg15_morocco, dlogd_welas_morocco,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

plot_PSD_together_upper_lower_per_bin(psd_fidas1_morocco_avg_dlogd,psd_fidas2_morocco_avg_dlogd,psd_welas_morocco_avg_dlogd,'','',psd_fidas1_morocco_avg_dlogd_norm,psd_fidas2_morocco_avg_dlogd_norm,psd_welas_morocco_avg_dlogd_norm,'','',psd_fidas1_mass_morocco_avg_dlogd,psd_fidas2_mass_morocco_avg_dlogd,psd_welas_mass_morocco_avg_dlogd,'','',psd_fidas1_mass_morocco_avg_dlogd_norm,psd_fidas2_mass_morocco_avg_dlogd_norm,psd_welas_mass_morocco_avg_dlogd_norm,'','',diameters_fidas_morocco,diameters_welas_morocco,'Fidas 1_upper','Fidas 2_lower','Welas','','',path_folder, 'PSD_morocco_comparison.png')

##Mean PSD of the whole campaign selecting the common size range
#diameters_welas morocco common range: 0.20535 0.21301  0.22067 micrometer
                            #  15.3992   15.9737   16.548 micrometer  [60]
#diameters_fidas morocco common range: 0.20535 0.21301  0.22067 micrometer
                            #  15.3992   15.9737   16.548 micrometer [60]
##Mean PSD of the whole campaign
psd_fidas1_morocco_avg_dlogd,psd_fidas1_morocco_avg_dlogd_norm,se_psd_fidas1_morocco_avg_dlogd,se_psd_fidas1_morocco_avg_dlogd_norm,nb_samples_fidas1_iceland=PSD_mean(
    psd_dataframe_upper_15avg_morocco, dlogd_fidas_morocco,'',61,only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=True)

psd_fidas2_morocco_avg_dlogd,psd_fidas2_morocco_avg_dlogd_norm,se_psd_fidas2_morocco_avg_dlogd,se_psd_fidas2_morocco_avg_dlogd_norm,nb_samples_fidas2_morocco=PSD_mean(
    psd_dataframe_lower_15avg_morocco, dlogd_fidas_morocco,'',61,only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=True)

psd_welas_morocco_avg_dlogd,psd_welas_morocco_avg_dlogd_norm,se_psd_welas_morocco_avg_dlogd,se_psd_welas_morocco_avg_dlogd_norm,nb_samples_welas_morocco=PSD_mean(
    psd_welas_avg15_morocco, dlogd_welas_morocco,'',61,only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=True)

psd_fidas1_mass_morocco_avg_dlogd,psd_fidas1_mass_morocco_avg_dlogd_norm,se_psd_fidas1_mass_morocco_avg_dlogd,se_psd_fidas1_mass_morocco_avg_dlogd_norm,nb_samples_fidas1_mass_morocco=PSD_mean(
    psd_dataframe_upper_mass_15avg_morocco, dlogd_fidas_morocco,'',61,only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=True)

psd_fidas2_mass_morocco_avg_dlogd,psd_fidas2_mass_morocco_avg_dlogd_norm,se_psd_fidas2_mass_morocco_avg_dlogd,se_psd_fidas2_mass_morocco_avg_dlogd_norm,nb_samples_fidas2_mass_morocco=PSD_mean(
    psd_dataframe_lower_mass_15avg_morocco, dlogd_fidas_morocco,'',61,only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=True)

psd_welas_mass_morocco_avg_dlogd,psd_welas_mass_morocco_avg_dlogd_norm,se_psd_welas_mass_morocco_avg_dlogd,se_psd_welas_mass_morocco_avg_dlogd_norm,nb_samples_welas_mass_morocco=PSD_mean(
    psd_welas_mass_avg15_morocco, dlogd_welas_morocco,'',61,only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=True)

plot_PSD_together_upper_lower_per_bin(psd_fidas1_morocco_avg_dlogd,psd_fidas2_morocco_avg_dlogd,psd_welas_morocco_avg_dlogd,'','',psd_fidas1_morocco_avg_dlogd_norm,psd_fidas2_morocco_avg_dlogd_norm,psd_welas_morocco_avg_dlogd_norm,'','',psd_fidas1_mass_morocco_avg_dlogd,psd_fidas2_mass_morocco_avg_dlogd,psd_welas_mass_morocco_avg_dlogd,'','',psd_fidas1_mass_morocco_avg_dlogd_norm,psd_fidas2_mass_morocco_avg_dlogd_norm,psd_welas_mass_morocco_avg_dlogd_norm,'','',diameters_fidas_morocco,diameters_welas_morocco,'Fidas 1_upper','Fidas 2_lower','Welas','','',path_folder, 'PSD_morocco_comparison_same_size_range.png')

##Mean PSD of the whole campaign selecting the common size range
#diameters_welas morocco common range: 0.45316  0.4700  0.486 micrometer [11]
                            #  15.3992   15.9737   16.548 micrometer  [60]
#diameters_fidas morocco common range: 0.45316  0.4700  0.486 micrometer [11]
                            #  15.3992   15.9737   16.548 micrometer [60]
##Mean PSD of the whole campaign
psd_fidas1_morocco_avg_dlogd,psd_fidas1_morocco_avg_dlogd_norm,se_psd_fidas1_morocco_avg_dlogd,se_psd_fidas1_morocco_avg_dlogd_norm,nb_samples_fidas1_iceland=PSD_mean(
    psd_dataframe_upper_15avg_morocco, dlogd_fidas_morocco,11,61,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)

psd_fidas2_morocco_avg_dlogd,psd_fidas2_morocco_avg_dlogd_norm,se_psd_fidas2_morocco_avg_dlogd,se_psd_fidas2_morocco_avg_dlogd_norm,nb_samples_fidas2_morocco=PSD_mean(
    psd_dataframe_lower_15avg_morocco, dlogd_fidas_morocco,11,61,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)

psd_welas_morocco_avg_dlogd,psd_welas_morocco_avg_dlogd_norm,se_psd_welas_morocco_avg_dlogd,se_psd_welas_morocco_avg_dlogd_norm,nb_samples_welas_morocco=PSD_mean(
    psd_welas_avg15_morocco, dlogd_welas_morocco,11,61,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)

psd_fidas1_mass_morocco_avg_dlogd,psd_fidas1_mass_morocco_avg_dlogd_norm,se_psd_fidas1_mass_morocco_avg_dlogd,se_psd_fidas1_mass_morocco_avg_dlogd_norm,nb_samples_fidas1_mass_morocco=PSD_mean(
    psd_dataframe_upper_mass_15avg_morocco, dlogd_fidas_morocco,11,61,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)

psd_fidas2_mass_morocco_avg_dlogd,psd_fidas2_mass_morocco_avg_dlogd_norm,se_psd_fidas2_mass_morocco_avg_dlogd,se_psd_fidas2_mass_morocco_avg_dlogd_norm,nb_samples_fidas2_mass_morocco=PSD_mean(
    psd_dataframe_lower_mass_15avg_morocco, dlogd_fidas_morocco,11,61,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)

psd_welas_mass_morocco_avg_dlogd,psd_welas_mass_morocco_avg_dlogd_norm,se_psd_welas_mass_morocco_avg_dlogd,se_psd_welas_mass_morocco_avg_dlogd_norm,nb_samples_welas_mass_morocco=PSD_mean(
    psd_welas_mass_avg15_morocco, dlogd_welas_morocco,11,61,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)

plot_PSD_together_upper_lower_per_bin(psd_fidas1_morocco_avg_dlogd,psd_fidas2_morocco_avg_dlogd,psd_welas_morocco_avg_dlogd,'','',psd_fidas1_morocco_avg_dlogd_norm,psd_fidas2_morocco_avg_dlogd_norm,psd_welas_morocco_avg_dlogd_norm,'','',psd_fidas1_mass_morocco_avg_dlogd,psd_fidas2_mass_morocco_avg_dlogd,psd_welas_mass_morocco_avg_dlogd,'','',psd_fidas1_mass_morocco_avg_dlogd_norm,psd_fidas2_mass_morocco_avg_dlogd_norm,psd_welas_mass_morocco_avg_dlogd_norm,'','',diameters_fidas_morocco,diameters_welas_morocco,'Fidas 1_upper','Fidas 2_lower','Welas','','',path_folder, 'PSD_morocco_comparison_same_size_range_cutted.png')


######COMPARISON MOROCCO VS ICELAND###############
#diameters_welas morocco common range: 0.39  0.407  0.421  [9]
                            #  8.65   8.97  9.30 micrometer  [52]
                            #  8.05  8.35  8.65 micrometer [51]
#diameters_fidas morocco common range: 0.39  0.407  0.421  [9]
                            #  8.65   8.97  9.30 micrometer  [52]
                            #  8.05  8.35  8.65 micrometer [51]
##Mean PSD of the whole campaign Morocco
psd_fidas1_morocco_avg_dlogd,psd_fidas1_morocco_avg_dlogd_norm,se_psd_fidas1_morocco_avg_dlogd,se_psd_fidas1_morocco_avg_dlogd_norm,nb_samples_fidas1_iceland=PSD_mean(
    psd_dataframe_upper_15avg_morocco, dlogd_fidas_morocco,9,52,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)

psd_fidas2_morocco_avg_dlogd,psd_fidas2_morocco_avg_dlogd_norm,se_psd_fidas2_morocco_avg_dlogd,se_psd_fidas2_morocco_avg_dlogd_norm,nb_samples_fidas2_morocco=PSD_mean(
    psd_dataframe_lower_15avg_morocco, dlogd_fidas_morocco,9,52,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)

psd_welas_morocco_avg_dlogd,psd_welas_morocco_avg_dlogd_norm,se_psd_welas_morocco_avg_dlogd,se_psd_welas_morocco_avg_dlogd_norm,nb_samples_welas_morocco=PSD_mean(
    psd_welas_avg15_morocco, dlogd_welas_morocco,9,52,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)

psd_fidas1_mass_morocco_avg_dlogd,psd_fidas1_mass_morocco_avg_dlogd_norm,se_psd_fidas1_mass_morocco_avg_dlogd,se_psd_fidas1_mass_morocco_avg_dlogd_norm,nb_samples_fidas1_mass_morocco=PSD_mean(
    psd_dataframe_upper_mass_15avg_morocco, dlogd_fidas_morocco,9,52,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)

psd_fidas2_mass_morocco_avg_dlogd,psd_fidas2_mass_morocco_avg_dlogd_norm,se_psd_fidas2_mass_morocco_avg_dlogd,se_psd_fidas2_mass_morocco_avg_dlogd_norm,nb_samples_fidas2_mass_morocco=PSD_mean(
    psd_dataframe_lower_mass_15avg_morocco, dlogd_fidas_morocco,9,52,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)

psd_welas_mass_morocco_avg_dlogd,psd_welas_mass_morocco_avg_dlogd_norm,se_psd_welas_mass_morocco_avg_dlogd,se_psd_welas_mass_morocco_avg_dlogd_norm,nb_samples_welas_mass_morocco=PSD_mean(
    psd_welas_mass_avg15_morocco, dlogd_welas_morocco,9,52,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)


##Mean PSD of the whole campaign selecting the common size range
#diameters_welas common range: 0.36517 0.42170  0.48697 micrometer [2]
                            #  8.65964 8.97687  9.30572 micrometer
                            #  6.49   7.49    8.65 micrometer [12]
#diameters_fidas common range: 0.39240 0.40679 0.42170 micrometer [0]
                            #  8.65964 8.97687  9.30572 micrometer [43]
                            #  8.05  8.35  8.65 micrometer [42]

psd_fidas1_iceland_avg_dlogd,psd_fidas1_iceland_avg_dlogd_norm,se_psd_fidas1_iceland_avg_dlogd,se_psd_fidas1_iceland_avg_dlogd_norm,nb_samples_fidas1_iceland=PSD_mean(
    psd_dataframe_upper_15avg_iceland, dlogd_fidas_iceland,'',43,only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=True)

psd_fidas2_iceland_avg_dlogd,psd_fidas2_iceland_avg_dlogd_norm,se_psd_fidas2_iceland_avg_dlogd,se_psd_fidas2_iceland_avg_dlogd_norm,nb_samples_fidas2_iceland=PSD_mean(
    psd_dataframe_lower_15avg_iceland, dlogd_fidas_iceland,'',43,only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=True)

psd_welas1_iceland_avg_dlogd,psd_welas1_iceland_avg_dlogd_norm,se_psd_welas1_iceland_avg_dlogd,se_psd_welas1_iceland_avg_dlogd_norm,nb_samples_welas1_iceland=PSD_mean(
    welas1_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),2,13,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)

psd_welas2_iceland_avg_dlogd,psd_welas2_iceland_avg_dlogd_norm,se_psd_welas2_iceland_avg_dlogd,se_psd_welas2_iceland_avg_dlogd_norm,nb_samples_welas2_iceland=PSD_mean(
    welas2_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),2,13,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)

psd_welas3_iceland_avg_dlogd,psd_welas3_iceland_avg_dlogd_norm,se_psd_welas3_iceland_avg_dlogd,se_psd_welas3_iceland_avg_dlogd_norm,nb_samples_welas3_iceland=PSD_mean(
    welas3_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),2,13,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)


psd_fidas1_mass_iceland_avg_dlogd,psd_fidas1_mass_iceland_avg_dlogd_norm,se_psd_fidas1_mass_iceland_avg_dlogd,se_psd_fidas1_mass_iceland_avg_dlogd_norm,nb_samples_fidas1_mass_iceland=PSD_mean(
    psd_dataframe_upper_mass_15avg_iceland, dlogd_fidas_iceland,'',43,only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=True)

psd_fidas2_mass_iceland_avg_dlogd,psd_fidas2_mass_iceland_avg_dlogd_norm,se_psd_fidas2_mass_iceland_avg_dlogd,se_psd_fidas2_mass_iceland_avg_dlogd_norm,nb_samples_fidas2_mass_iceland=PSD_mean(
    psd_dataframe_lower_mass_15avg_iceland, dlogd_fidas_iceland,'',43,only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=True)

psd_welas1_mass_iceland_avg_dlogd,psd_welas1_mass_iceland_avg_dlogd_norm,se_psd_welas1_mass_iceland_avg_dlogd,se_psd_welas1_mass_iceland_avg_dlogd_norm,nb_samples_welas1_mass_iceland=PSD_mean(
    welas1_mass_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),2,13,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)

psd_welas2_mass_iceland_avg_dlogd,psd_welas2_mass_iceland_avg_dlogd_norm,se_psd_welas2_mass_iceland_avg_dlogd,se_psd_welas2_mass_iceland_avg_dlogd_norm,nb_samples_welas2_mass_iceland=PSD_mean(
    welas2_mass_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),2,13,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)

psd_welas3_mass_iceland_avg_dlogd,psd_welas3_mass_iceland_avg_dlogd_norm,se_psd_welas3_mass_iceland_avg_dlogd,se_psd_welas3_mass_iceland_avg_dlogd_norm,nb_samples_welas3_mass_iceland=PSD_mean(
    welas3_mass_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),2,13,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)


# We plot the PSD calculating averages, median and percentiles taking into account each bin
def plot_PSD_comparison_iceland_morocco(psd_fidas1_iceland_avg_dlogd,psd_fidas2_iceland_avg_dlogd,psd_fidas1_morocco_avg_dlogd,psd_fidas2_morocco_avg_dlogd,psd_welas1_iceland_avg_dlogd,psd_welas2_iceland_avg_dlogd,psd_welas3_iceland_avg_dlogd,psd_welas_morocco_avg_dlogd,psd_fidas1_iceland_avg_dlogd_norm,psd_fidas2_iceland_avg_dlogd_norm,psd_fidas1_morocco_avg_dlogd_norm,psd_fidas2_morocco_avg_dlogd_norm,psd_welas1_iceland_avg_dlogd_norm,psd_welas2_iceland_avg_dlogd_norm,psd_welas3_iceland_avg_dlogd_norm,psd_welas_morocco_avg_dlogd_norm,psd_fidas1_mass_iceland_avg_dlogd,psd_fidas2_mass_iceland_avg_dlogd,psd_fidas1_mass_morocco_avg_dlogd,psd_fidas2_mass_morocco_avg_dlogd,psd_welas1_mass_iceland_avg_dlogd,psd_welas2_mass_iceland_avg_dlogd,psd_welas3_mass_iceland_avg_dlogd,psd_welas_mass_morocco_avg_dlogd,psd_fidas1_mass_iceland_avg_dlogd_norm,psd_fidas2_mass_iceland_avg_dlogd_norm,psd_fidas1_mass_morocco_avg_dlogd_norm,psd_fidas2_mass_morocco_avg_dlogd_norm,psd_welas1_mass_iceland_avg_dlogd_norm,psd_welas2_mass_iceland_avg_dlogd_norm,psd_welas3_mass_iceland_avg_dlogd_norm,psd_welas_mass_morocco_avg_dlogd_norm,diameters_fidas_iceland,diameters_welas_iceland,diameters_fidas_morocco,diameters_welas_morocco,label1,label1_2,label2,label2_2,label3,label3_2,label4,label5,path_folder, name):

    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,
                                                  gridspec_kw={'hspace': 0.07})

    # Subplot particles
    ax1.plot(diameters_fidas_iceland.diam_mean, psd_fidas1_iceland_avg_dlogd, '.-', markersize=4, label=label1,
             color='red')
    ax1.plot(diameters_fidas_morocco.diam_mean, psd_fidas1_morocco_avg_dlogd, '*', markersize=4, label=label1_2,
             color='darkred')
    ax1.plot(diameters_fidas_iceland.diam_mean, psd_fidas2_iceland_avg_dlogd, '.-', markersize=4, label=label2,
             color='blue')
    ax1.plot(diameters_fidas_morocco.diam_mean, psd_fidas2_morocco_avg_dlogd, '*', markersize=4, label=label2_2,
             color='darkblue')
    ax1.plot(diameters_welas_iceland.diam_mean, psd_welas1_iceland_avg_dlogd, '.-', markersize=4, label=label3,
             color='orange')
    ax1.plot(diameters_welas_morocco.diam_mean, psd_welas_morocco_avg_dlogd, '*', markersize=4, label=label3_2,
             color='darkorange')
    ax1.plot(diameters_welas_iceland.diam_mean, psd_welas2_iceland_avg_dlogd, '.-', markersize=4, label=label4,
             color='green')
    ax1.plot(diameters_welas_iceland.diam_mean, psd_welas3_iceland_avg_dlogd, '.-', markersize=4, label=label5,
             color='yellow')
    ax1.legend(loc='upper center',
               bbox_to_anchor=(1.1, 1.3), fontsize=14, fancybox=False, shadow=False, ncol=4)
    ax1.set_ylabel('dN/dlogd (# m⁻³)', fontsize=18, labelpad=-1)
    ax1.set_xlim(0.18, 43)
    # ax1.set_ylim(bottom=1 * pow(10, 3), top=4 * pow(10, 8))
    # ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=16)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')

    # Subplot particles
    ax2.plot(diameters_fidas_iceland.diam_mean, psd_fidas1_iceland_avg_dlogd_norm, '.-', markersize=4, label=label1,
             color='red')
    ax2.plot(diameters_fidas_morocco.diam_mean, psd_fidas1_morocco_avg_dlogd_norm, '*', markersize=4, label=label1_2,
             color='darkred')
    ax2.plot(diameters_fidas_iceland.diam_mean, psd_fidas2_iceland_avg_dlogd_norm, '.-', markersize=4, label=label2,
             color='blue')
    ax2.plot(diameters_fidas_morocco.diam_mean, psd_fidas2_morocco_avg_dlogd_norm, '*', markersize=4, label=label2_2,
             color='darkblue')
    ax2.plot(diameters_welas_iceland.diam_mean, psd_welas1_iceland_avg_dlogd_norm, '.-', markersize=4, label=label3,
             color='orange')
    ax2.plot(diameters_welas_morocco.diam_mean, psd_welas_morocco_avg_dlogd_norm, '*', markersize=4, label=label3_2,
             color='darkorange')
    ax2.plot(diameters_welas_iceland.diam_mean, psd_welas2_iceland_avg_dlogd_norm, '.-', markersize=4, label=label4,
             color='green')
    ax2.plot(diameters_welas_iceland.diam_mean, psd_welas3_iceland_avg_dlogd_norm, '.-', markersize=4, label=label5,
             color='yellow')
    ax2.set_xlim(0.18, 43)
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
    ax3.plot(diameters_fidas_iceland.diam_mean, psd_fidas1_mass_iceland_avg_dlogd, '.-', markersize=4, label=label1,
             color='red')
    ax3.plot(diameters_fidas_morocco.diam_mean, psd_fidas1_mass_morocco_avg_dlogd, '*', markersize=4, label=label1_2,
             color='darkred')
    ax3.plot(diameters_fidas_iceland.diam_mean, psd_fidas2_mass_iceland_avg_dlogd, '.-', markersize=4, label=label2,
             color='blue')
    ax3.plot(diameters_fidas_morocco.diam_mean, psd_fidas2_mass_morocco_avg_dlogd, '*', markersize=4, label=label2_2,
             color='darkblue')
    ax3.plot(diameters_welas_iceland.diam_mean, psd_welas1_mass_iceland_avg_dlogd, '.-', markersize=4, label=label3,
             color='orange')
    ax3.plot(diameters_welas_morocco.diam_mean, psd_welas_mass_morocco_avg_dlogd, '*', markersize=4, label=label3_2,
             color='darkorange')
    ax3.plot(diameters_welas_iceland.diam_mean, psd_welas2_mass_iceland_avg_dlogd, '.-', markersize=4, label=label4,
             color='green')
    ax3.plot(diameters_welas_iceland.diam_mean, psd_welas3_mass_iceland_avg_dlogd, '.-', markersize=4, label=label5,
             color='yellow')
    ax3.set_xlim(0.18, 43)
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
    ax4.plot(diameters_fidas_iceland.diam_mean, psd_fidas1_mass_iceland_avg_dlogd_norm, '.-', markersize=4, label=label1,
             color='red')
    ax4.plot(diameters_fidas_morocco.diam_mean, psd_fidas1_mass_morocco_avg_dlogd_norm, '*', markersize=4, label=label1_2,
             color='darkred')
    ax4.plot(diameters_fidas_iceland.diam_mean, psd_fidas2_mass_iceland_avg_dlogd_norm, '.-', markersize=4, label=label2,
             color='blue')
    ax4.plot(diameters_fidas_morocco.diam_mean, psd_fidas2_mass_morocco_avg_dlogd_norm, '*', markersize=4, label=label2_2,
             color='darkblue')
    ax4.plot(diameters_welas_iceland.diam_mean, psd_welas1_mass_iceland_avg_dlogd_norm, '.-', markersize=4, label=label3,
             color='orange')
    ax4.plot(diameters_welas_morocco.diam_mean, psd_welas_mass_morocco_avg_dlogd_norm, '*', markersize=4, label=label3_2,
             color='darkorange')
    ax4.plot(diameters_welas_iceland.diam_mean, psd_welas2_mass_iceland_avg_dlogd_norm, '.-', markersize=4, label=label4,
             color='green')
    ax4.plot(diameters_welas_iceland.diam_mean, psd_welas3_mass_iceland_avg_dlogd_norm, '.-', markersize=4, label=label5,
             color='yellow')
    ax4.set_xlim(0.18, 43)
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

path_folder = '/home/Earth/cgonzal6/Documents/Cristina/iceland/Graphs/'
plot_PSD_comparison_iceland_morocco(psd_fidas1_iceland_avg_dlogd,psd_fidas2_iceland_avg_dlogd,psd_fidas1_morocco_avg_dlogd,psd_fidas2_morocco_avg_dlogd,psd_welas1_iceland_avg_dlogd,psd_welas2_iceland_avg_dlogd,psd_welas3_iceland_avg_dlogd,psd_welas_morocco_avg_dlogd,psd_fidas1_iceland_avg_dlogd_norm,psd_fidas2_iceland_avg_dlogd_norm,psd_fidas1_morocco_avg_dlogd_norm,psd_fidas2_morocco_avg_dlogd_norm,psd_welas1_iceland_avg_dlogd_norm,psd_welas2_iceland_avg_dlogd_norm,psd_welas3_iceland_avg_dlogd_norm,psd_welas_morocco_avg_dlogd_norm,psd_fidas1_mass_iceland_avg_dlogd,psd_fidas2_mass_iceland_avg_dlogd,psd_fidas1_mass_morocco_avg_dlogd,psd_fidas2_mass_morocco_avg_dlogd,psd_welas1_mass_iceland_avg_dlogd,psd_welas2_mass_iceland_avg_dlogd,psd_welas3_mass_iceland_avg_dlogd,psd_welas_mass_morocco_avg_dlogd,psd_fidas1_mass_iceland_avg_dlogd_norm,psd_fidas2_mass_iceland_avg_dlogd_norm,psd_fidas1_mass_morocco_avg_dlogd_norm,psd_fidas2_mass_morocco_avg_dlogd_norm,psd_welas1_mass_iceland_avg_dlogd_norm,psd_welas2_mass_iceland_avg_dlogd_norm,psd_welas3_mass_iceland_avg_dlogd_norm,psd_welas_mass_morocco_avg_dlogd_norm,diameters_fidas_iceland,diameters_welas_iceland,diameters_fidas_morocco,diameters_welas_morocco,'Fidas_upper_iceland','Fidas_upper_morocco','Fidas_lower_iceland','Fidas_lower_morocco','Welas1_iceland','Welas_morocco','Welas2_iceland','Welas3_iceland',path_folder, 'PSD_iceland_vs_morocco_same_ranges.png')



##Intercomparison 5th Sept
#Fidas2:old inlet
#Fidas1:new inlet

welas1,height_welas1,welas2,height_welas2,welas3,height_welas3,dlogd_welas_iceland,diameters_welas_iceland=load_all_welas_data(specific_file='ICELAND_20210903_rawdata_sonic3D.nc')
#15min average
welas1_15avg_iceland=welas1.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00
welas2_15avg_iceland=welas2.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00
welas3_15avg_iceland=welas3.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00

del welas1,welas2,welas3

def load_all_fidas1_and_fidas2(mes_study_s,mes_study_e,day_study_s,end_day):
    psd_fidas1_hdf5 = pd.DataFrame()  # To create an empty data frame
    psd_fidas2_hdf5 = pd.DataFrame()  # To create an empty data frame
    status_and_op_values_FIDAS1 =pd.DataFrame()
    status_and_op_values_FIDAS2 =pd.DataFrame()
    meteo_values_fidas1_hdf5=pd.DataFrame()
    meteo_values_fidas2_hdf5=pd.DataFrame()
    PM_values_fidas1_hdf5=pd.DataFrame()
    PM_values_fidas2_hdf5=pd.DataFrame()
    for k in range(mes_study_s, (mes_study_e + 1)):
        mes = "%02d" % (k)
        mes_int = int(mes)
        if k==8:
            end_day=31
        else:
            #day_study_s=5
            end_day=5

        for i in range(day_study_s, (end_day + 1)):
            if i==25 or i==26:
                #25 Aug there is no data due to the flooding
                #26 Aug there is no data due to the flooding
                continue
            dia = "%02d" % (i)
            dia_int = int(dia)
            path_dia_fidas1 = '/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/original_files/fidas1_upper/2021' + mes + dia
            path_dia_fidas2 = '/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/original_files/fidas2_lower/2021' + mes + dia
            print(path_dia_fidas1)
            print(path_dia_fidas2)
            path_dia_fidas1_hdf5 = path_dia_fidas1+'/'+dia+mes+'21_F1_UP.h5'
            path_dia_fidas2_hdf5 = path_dia_fidas2+'/'+dia+mes+'21_F2_DOWN.h5'
            status_and_op_values_FIDAS1_daily,meteo_values_fidas1_hdf5_daily, psd_fidas1_hdf5_daily, PM_values_fidas1_hdf5_daily, diameters_fidas1_hdf5 = read_hdf5_fidas(path_dia_fidas1_hdf5)
            status_and_op_values_FIDAS2_daily, meteo_values_fidas2_hdf5_daily, psd_fidas2_hdf5_daily, PM_values_fidas2_hdf5_daily, diameters_fidas2_hdf5 = read_hdf5_fidas(
                path_dia_fidas2_hdf5)
            psd_fidas1_hdf5 = psd_fidas1_hdf5.append(psd_fidas1_hdf5_daily)
            psd_fidas2_hdf5 = psd_fidas2_hdf5.append(psd_fidas2_hdf5_daily)
            status_and_op_values_FIDAS1=status_and_op_values_FIDAS1.append(status_and_op_values_FIDAS1_daily)
            status_and_op_values_FIDAS2=status_and_op_values_FIDAS2.append(status_and_op_values_FIDAS2_daily)
            meteo_values_fidas1_hdf5=meteo_values_fidas1_hdf5.append(meteo_values_fidas1_hdf5_daily)
            meteo_values_fidas2_hdf5=meteo_values_fidas2_hdf5.append(meteo_values_fidas2_hdf5_daily)
            PM_values_fidas1_hdf5=PM_values_fidas1_hdf5.append(PM_values_fidas1_hdf5_daily)
            PM_values_fidas2_hdf5=PM_values_fidas2_hdf5.append(PM_values_fidas2_hdf5_daily)

    return status_and_op_values_FIDAS1,status_and_op_values_FIDAS2,meteo_values_fidas1_hdf5,meteo_values_fidas2_hdf5, psd_fidas1_hdf5,  psd_fidas2_hdf5,PM_values_fidas1_hdf5,PM_values_fidas2_hdf5, diameters_fidas1_hdf5,diameters_fidas2_hdf5

status_and_op_values_FIDAS1,status_and_op_values_FIDAS2,meteo_values_fidas1_hdf5,meteo_values_fidas2_hdf5, psd_fidas1_hdf5,psd_fidas2_hdf5, PM_values_fidas1_hdf5, PM_values_fidas2_hdf5,diameters_fidas_iceland,diameters_fidas_iceland = load_all_fidas1_and_fidas2(mes_study_s=9,mes_study_e=9,day_study_s=5,end_day=5)


#there are 65 bins the rest contain not valid data
psd_fidas1_hdf5 = psd_fidas1_hdf5.iloc[:, 0:65]
psd_fidas1_hdf5['Cn']=psd_fidas1_hdf5.iloc[:, 0:65].sum(axis=1,min_count=1)
psd_fidas2_hdf5 = psd_fidas2_hdf5.iloc[:, 0:65]
psd_fidas2_hdf5['Cn']=psd_fidas2_hdf5.iloc[:, 0:65].sum(axis=1,min_count=1)

#We cut in bin 65 because is the last one covered by the fidas
diameters_fidas_iceland=diameters_fidas_iceland.iloc[0:65,:]

#15min average
psd_dataframe_upper_15avg_iceland=psd_fidas1_hdf5.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00
psd_dataframe_lower_15avg_iceland=psd_fidas2_hdf5.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00

del psd_fidas1_hdf5,psd_fidas2_hdf5


#We change diam_mean because we want this to be sqrt(diam_min*diam_max)
diameters_fidas_iceland['diam_mean']=np.sqrt(diameters_fidas_iceland.diam_min*diameters_fidas_iceland.diam_max)
dlogd_fidas_iceland = [(math.log10(diameters_fidas_iceland.diam_max.iloc[idx] * pow(10, -6)) - math.log10(diameters_fidas_iceland.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters_fidas_iceland))]

#We select the common periods in which fidas and welas were working at the same time
welas1_15avg_iceland=welas1_15avg_iceland.loc[welas1_15avg_iceland.index[0]:psd_dataframe_lower_15avg_iceland.index[-1]]
welas2_15avg_iceland=welas2_15avg_iceland.loc[welas1_15avg_iceland.index[0]:welas1_15avg_iceland.index[-1]]
welas3_15avg_iceland=welas3_15avg_iceland.loc[welas1_15avg_iceland.index[0]:welas1_15avg_iceland.index[-1]]
psd_dataframe_lower_15avg_iceland=psd_dataframe_lower_15avg_iceland.loc[welas1_15avg_iceland.index[0]:welas1_15avg_iceland.index[-1]]
psd_dataframe_upper_15avg_iceland=psd_dataframe_upper_15avg_iceland.loc[welas1_15avg_iceland.index[0]:welas1_15avg_iceland.index[-1]]

psd_dataframe_upper_15avg_iceland.iloc[psd_dataframe_lower_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
psd_dataframe_lower_15avg_iceland.iloc[psd_dataframe_upper_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan

welas1_15avg_iceland.iloc[psd_dataframe_upper_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
welas2_15avg_iceland.iloc[psd_dataframe_upper_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
welas3_15avg_iceland.iloc[psd_dataframe_upper_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan

psd_dataframe_upper_15avg_iceland.iloc[welas1_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
psd_dataframe_lower_15avg_iceland.iloc[welas1_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
psd_dataframe_upper_15avg_iceland.iloc[welas2_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
psd_dataframe_lower_15avg_iceland.iloc[welas2_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
psd_dataframe_upper_15avg_iceland.iloc[welas3_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
psd_dataframe_lower_15avg_iceland.iloc[welas3_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan

welas1_15avg_iceland.iloc[welas2_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
welas1_15avg_iceland.iloc[welas3_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
welas2_15avg_iceland.iloc[welas1_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
welas2_15avg_iceland.iloc[welas3_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
welas3_15avg_iceland.iloc[welas2_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
welas3_15avg_iceland.iloc[welas1_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan

#We convert concentrations to mass
#Original data in #/cm³. We transfor them to micrograms/m³
welas1_mass_15avg_iceland=PSD_in_mass(welas1_15avg_iceland, diameters_welas_iceland,'')
welas1_15avg_iceland=welas1_15avg_iceland* pow(10, 6)  # we transform Particles/cm³ to Particles/m³
welas2_mass_15avg_iceland=PSD_in_mass(welas2_15avg_iceland, diameters_welas_iceland,'')
welas2_15avg_iceland=welas2_15avg_iceland* pow(10, 6)  # we transform Particles/cm³ to Particles/m³
welas3_mass_15avg_iceland=PSD_in_mass(welas3_15avg_iceland, diameters_welas_iceland,'')
welas3_15avg_iceland=welas3_15avg_iceland* pow(10, 6)  # we transform Particles/cm³ to Particles/m³
psd_dataframe_upper_mass_15avg_iceland = PSD_in_mass(psd_dataframe_upper_15avg_iceland, diameters_fidas_iceland, 'log_mean')
psd_dataframe_upper_15avg_iceland = psd_dataframe_upper_15avg_iceland * pow(10, 6)  # we transform Particles/cm³ to Particles/m³
psd_dataframe_lower_mass_15avg_iceland = PSD_in_mass(psd_dataframe_lower_15avg_iceland, diameters_fidas_iceland, 'log_mean')
psd_dataframe_lower_15avg_iceland = psd_dataframe_lower_15avg_iceland * pow(10, 6)  # we transform Particles/cm³ to Particles/m³

#We create the same columns than in diameters_fidas
diameters_welas_iceland['diam_min']=diameters_welas_iceland[0]/np.sqrt(10**dlogd_welas_iceland[0])
diameters_welas_iceland['diam_max']=(diameters_welas_iceland[0])**2/diameters_welas_iceland['diam_min']
diameters_welas_iceland=diameters_welas_iceland.iloc[:,1:]

##Mean PSD of the whole campaign
psd_fidas1_iceland_avg_dlogd,psd_fidas1_iceland_avg_dlogd_norm,se_psd_fidas1_iceland_avg_dlogd,se_psd_fidas1_iceland_avg_dlogd_norm,nb_samples_fidas1_iceland=PSD_mean(
    psd_dataframe_upper_15avg_iceland, dlogd_fidas_iceland,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_fidas2_iceland_avg_dlogd,psd_fidas2_iceland_avg_dlogd_norm,se_psd_fidas2_iceland_avg_dlogd,se_psd_fidas2_iceland_avg_dlogd_norm,nb_samples_fidas2_iceland=PSD_mean(
    psd_dataframe_lower_15avg_iceland, dlogd_fidas_iceland,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_welas1_iceland_avg_dlogd,psd_welas1_iceland_avg_dlogd_norm,se_psd_welas1_iceland_avg_dlogd,se_psd_welas1_iceland_avg_dlogd_norm,nb_samples_welas1_iceland=PSD_mean(
    welas1_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_welas2_iceland_avg_dlogd,psd_welas2_iceland_avg_dlogd_norm,se_psd_welas2_iceland_avg_dlogd,se_psd_welas2_iceland_avg_dlogd_norm,nb_samples_welas2_iceland=PSD_mean(
    welas2_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_welas3_iceland_avg_dlogd,psd_welas3_iceland_avg_dlogd_norm,se_psd_welas3_iceland_avg_dlogd,se_psd_welas3_iceland_avg_dlogd_norm,nb_samples_welas3_iceland=PSD_mean(
    welas3_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)


psd_fidas1_mass_iceland_avg_dlogd,psd_fidas1_mass_iceland_avg_dlogd_norm,se_psd_fidas1_mass_iceland_avg_dlogd,se_psd_fidas1_mass_iceland_avg_dlogd_norm,nb_samples_fidas1_mass_iceland=PSD_mean(
    psd_dataframe_upper_mass_15avg_iceland, dlogd_fidas_iceland,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_fidas2_mass_iceland_avg_dlogd,psd_fidas2_mass_iceland_avg_dlogd_norm,se_psd_fidas2_mass_iceland_avg_dlogd,se_psd_fidas2_mass_iceland_avg_dlogd_norm,nb_samples_fidas2_mass_iceland=PSD_mean(
    psd_dataframe_lower_mass_15avg_iceland, dlogd_fidas_iceland,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_welas1_mass_iceland_avg_dlogd,psd_welas1_mass_iceland_avg_dlogd_norm,se_psd_welas1_mass_iceland_avg_dlogd,se_psd_welas1_mass_iceland_avg_dlogd_norm,nb_samples_welas1_mass_iceland=PSD_mean(
    welas1_mass_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_welas2_mass_iceland_avg_dlogd,psd_welas2_mass_iceland_avg_dlogd_norm,se_psd_welas2_mass_iceland_avg_dlogd,se_psd_welas2_mass_iceland_avg_dlogd_norm,nb_samples_welas2_mass_iceland=PSD_mean(
    welas2_mass_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_welas3_mass_iceland_avg_dlogd,psd_welas3_mass_iceland_avg_dlogd_norm,se_psd_welas3_mass_iceland_avg_dlogd,se_psd_welas3_mass_iceland_avg_dlogd_norm,nb_samples_welas3_mass_iceland=PSD_mean(
    welas3_mass_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

plot_PSD_together_upper_lower_per_bin(psd_fidas1_iceland_avg_dlogd,psd_fidas2_iceland_avg_dlogd,psd_welas1_iceland_avg_dlogd, psd_welas2_iceland_avg_dlogd,psd_welas3_iceland_avg_dlogd,psd_fidas1_iceland_avg_dlogd_norm,psd_fidas2_iceland_avg_dlogd_norm,psd_welas1_iceland_avg_dlogd_norm,psd_welas2_iceland_avg_dlogd_norm,psd_welas3_iceland_avg_dlogd_norm,psd_fidas1_mass_iceland_avg_dlogd,psd_fidas2_mass_iceland_avg_dlogd,psd_welas1_mass_iceland_avg_dlogd,psd_welas2_mass_iceland_avg_dlogd,psd_welas3_mass_iceland_avg_dlogd,psd_fidas1_mass_iceland_avg_dlogd_norm,psd_fidas2_mass_iceland_avg_dlogd_norm,psd_welas1_mass_iceland_avg_dlogd_norm,psd_welas2_mass_iceland_avg_dlogd_norm,psd_welas3_mass_iceland_avg_dlogd_norm,diameters_fidas_iceland,diameters_welas_iceland,'Fidas 1_upper','Fidas 2_lower','Welas 1','Welas 2','Welas 3',path_folder, 'PSD_iceland_comparison_5thsept.png')



###Open friction velocity files from Iceland (Sylvain)

def load_all_u_star_ec(specific_file):
    #We create a function to read the psd_ .nc netcdf file lev1a and convert it into a dataframe
    def open_sylvain_netcdf(path):

        #Open netcdf file
        f = nc(path, "r", format="NETCDF4")

        #First examination of the netcdf file
        f.variables

        for ncvar_name in f.variables:
            # List of name, units and shape of the variables in the netcdf file
            print(ncvar_name, f.variables[ncvar_name].units, f.variables[ncvar_name].shape)


        #Saving the metadata of time
        time_metadata = f.variables['time']
        time_start = datetime.strptime(time_metadata.getncattr('units')[8:34],'%d/%m/%Y %H:%M:%S')
        #Accessing data from time
        time_var = ma.getdata(f.variables['time'][:])
        date_time=[time_start + timedelta(seconds=int(time_var[i])) for i in range(len(time_var))]

        u_sonic_1_0m= pd.DataFrame()
        for idx, ncvar_name in enumerate(list(f.variables)[1:3]):
                ncvar_val = f.variables[ncvar_name][:]
                # Removing the mask
                ncvar_val = ma.getdata(ncvar_val)
                u_sonic_1_0m[ncvar_name]=ncvar_val
        u_sonic_1_0m= u_sonic_1_0m.replace(-999, np.nan)  # This is to replace all the -9999 by nans
        u_sonic_1_0m.index = date_time # setting 'date' as index
        #height_1_0m=float((u_sonic_1_0m.columns[0][8:11]).replace('_','.'))
        labels_usonic_first_lev=['u_sonic_first_lev','dir_first_lev']
        u_sonic_1_0m.columns=labels_usonic_first_lev

        u_sonic_2_0m= pd.DataFrame()
        for idx, ncvar_name in enumerate(list(f.variables)[3:5]):
                ncvar_val = f.variables[ncvar_name][:]
                # Removing the mask
                ncvar_val = ma.getdata(ncvar_val)
                u_sonic_2_0m[ncvar_name]=ncvar_val
        u_sonic_2_0m= u_sonic_2_0m.replace(-999, np.nan)  # This is to replace all the -9999 by nans
        u_sonic_2_0m.index = date_time # setting 'date' as index
        #height_2_0m=float((u_sonic_2_0m.columns[0][8:11]).replace('_','.'))
        labels_usonic_second_lev=['u_sonic_second_lev','dir_second_lev']
        u_sonic_2_0m.columns=labels_usonic_second_lev

        u_sonic_3_0m= pd.DataFrame()
        for idx, ncvar_name in enumerate(list(f.variables)[5:7]):
                ncvar_val = f.variables[ncvar_name][:]
                # Removing the mask
                ncvar_val = ma.getdata(ncvar_val)
                u_sonic_3_0m[ncvar_name]=ncvar_val
        u_sonic_3_0m= u_sonic_3_0m.replace(-999, np.nan)  # This is to replace all the -9999 by nans
        u_sonic_3_0m.index = date_time # setting 'date' as index
        #height_3_0m=float((u_sonic_3_0m.columns[0][8:11]).replace('_','.'))
        labels_usonic_third_lev=['u_sonic_third_lev','dir_third_lev']
        u_sonic_3_0m.columns=labels_usonic_third_lev

        u_sonic_4_0m= pd.DataFrame()
        for idx, ncvar_name in enumerate(list(f.variables)[7:9]):
                ncvar_val = f.variables[ncvar_name][:]
                # Removing the mask
                ncvar_val = ma.getdata(ncvar_val)
                u_sonic_4_0m[ncvar_name]=ncvar_val
        u_sonic_4_0m= u_sonic_4_0m.replace(-999, np.nan)  # This is to replace all the -9999 by nans
        u_sonic_4_0m.index = date_time # setting 'date' as index
        #height_4_0m=float((u_sonic_4_0m.columns[0][8:11]).replace('_','.'))
        labels_usonic_fourth_lev=['u_sonic_fourth_lev','dir_fourth_lev']
        u_sonic_4_0m.columns=labels_usonic_fourth_lev

        ustar0_EC= pd.DataFrame()
        for idx, ncvar_name in enumerate(list(f.variables)[9:10]):
                ncvar_val = f.variables[ncvar_name][:]
                # Removing the mask
                ncvar_val = ma.getdata(ncvar_val)
                ustar0_EC[ncvar_name]=ncvar_val
        ustar0_EC= ustar0_EC.replace(-999, np.nan)  # This is to replace all the -9999 by nans
        ustar0_EC.index = date_time # setting 'date' as index

        #Close the netcdf file
        f.close()

        return u_sonic_1_0m,u_sonic_2_0m,u_sonic_3_0m,u_sonic_4_0m,ustar0_EC

    #sonics3d_complete = pd.DataFrame()  # To create an empty data frame
    u_sonic_1_0m_complete =pd.DataFrame()
    u_sonic_2_0m_complete=pd.DataFrame()
    u_sonic_3_0m_complete=pd.DataFrame()
    u_sonic_4_0m_complete=pd.DataFrame()
    ustar0_EC_complete=pd.DataFrame()

    #height_sonics3d_complete=[]
    height_1_0m_complete=[]
    height_2_0m_complete = []
    height_3_0m_complete = []
    height_4_0m_complete = []

    path_dia = '/home/Earth/cgonzal6/Documents/Cristina/iceland/datos_sylvain_islandia/netcdf_friction_vel/'
    print(path_dia)
    if len(specific_file)!=0:
        name_file=specific_file
        u_sonic_1_0m,u_sonic_2_0m,u_sonic_3_0m,u_sonic_4_0m,ustar0_EC = open_sylvain_netcdf(
            path_dia + name_file)
        u_sonic_1_0m_complete = u_sonic_1_0m_complete.append(u_sonic_1_0m)
        #height_1_0m_complete = height_1_0m_complete.append(height_1_0m)
        u_sonic_2_0m_complete = u_sonic_2_0m_complete.append(u_sonic_2_0m)
        #height_2_0m_complete = height_2_0m_complete.append(height_2_0m)
        u_sonic_3_0m_complete = u_sonic_3_0m_complete.append(u_sonic_3_0m)
        #height_3_0m_complete = height_3_0m_complete.append(height_3_0m)
        u_sonic_4_0m_complete = u_sonic_4_0m_complete.append(u_sonic_4_0m)
        #height_4_0m_complete = height_4_0m_complete.append(height_4_0m)
        ustar0_EC_complete = ustar0_EC_complete.append(ustar0_EC)
    else:
        all_files=os.listdir(path_dia)
        all_files.sort()
        for name_file in all_files:
            if name_file.endswith(".nc"):
                print(name_file)
                u_sonic_1_0m,u_sonic_2_0m,u_sonic_3_0m,u_sonic_4_0m,ustar0_EC=open_sylvain_netcdf(path_dia+name_file)
                #sonics3d_complete=sonics3d_complete.append(sonics3d)
                #height_sonics3d_complete = np.append(height_sonics3d_complete, np.array(height_sonics3d))
                u_sonic_1_0m_complete = u_sonic_1_0m_complete.append(u_sonic_1_0m)
                #height_1_0m_complete = height_1_0m_complete.append(height_1_0m)
                u_sonic_2_0m_complete = u_sonic_2_0m_complete.append(u_sonic_2_0m)
                #height_2_0m_complete = height_2_0m_complete.append(height_2_0m)
                u_sonic_3_0m_complete = u_sonic_3_0m_complete.append(u_sonic_3_0m)
                #height_3_0m_complete = height_3_0m_complete.append(height_3_0m)
                u_sonic_4_0m_complete = u_sonic_4_0m_complete.append(u_sonic_4_0m)
                #height_4_0m_complete = height_4_0m_complete.append(height_4_0m)
                ustar0_EC_complete = ustar0_EC_complete.append(ustar0_EC)


    return u_sonic_1_0m_complete,u_sonic_2_0m_complete,u_sonic_3_0m_complete,u_sonic_4_0m_complete,ustar0_EC_complete

u_sonic_1_0m,u_sonic_2_0m,u_sonic_3_0m,u_sonic_4_0m,ustar0_EC=load_all_u_star_ec(specific_file='')


#In order to have the same timestamp as the fidas we add 7.5min=450s
ustar0_EC.index = ustar0_EC.index+ timedelta(seconds=450)
ustar0_EC.index=ustar0_EC.index.tz_localize('UTC')

#We select common periods of friction velocity and u_star
psd_dataframe_lower_15avg_iceland=psd_dataframe_lower_15avg_iceland.loc[ustar0_EC.index[0]:psd_dataframe_lower_15avg_iceland.index[-1]]
psd_dataframe_upper_15avg_iceland=psd_dataframe_upper_15avg_iceland.loc[psd_dataframe_lower_15avg_iceland.index[0]:psd_dataframe_lower_15avg_iceland.index[-1]]

psd_dataframe_lower_mass_15avg_iceland=psd_dataframe_lower_mass_15avg_iceland.loc[psd_dataframe_lower_15avg_iceland.index[0]:psd_dataframe_lower_15avg_iceland.index[-1]]
psd_dataframe_upper_mass_15avg_iceland=psd_dataframe_upper_mass_15avg_iceland.loc[psd_dataframe_lower_15avg_iceland.index[0]:psd_dataframe_lower_15avg_iceland.index[-1]]

ustar0_EC=ustar0_EC.loc[psd_dataframe_lower_15avg_iceland.index[0]:psd_dataframe_lower_15avg_iceland.index[-1]]


# We create intervals of friction velocity
ustar0_EC['intervals'] = pd.cut(ustar0_EC.ustar0_EC,
                                 bins=[0, 0.05, 0.1, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,0.55,0.60,0.65]).astype(str)


def timestamps_friction_vel_intervals(u_star_law):
    index_0_005 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.0, 0.05]')[0], 0].index
    index_005_01 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.05, 0.1]')[0], 0].index
    index_01_015 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.1, 0.15]')[0], 0].index
    index_015_02 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.15, 0.2]')[0], 0].index
    index_020_025 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.2, 0.25]')[0], 0].index
    index_025_030 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.25, 0.3]')[0], 0].index
    index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.3, 0.35]')[0], 0].index
    index_035_040 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.35, 0.4]')[0], 0].index
    index_040_045 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.4, 0.45]')[0], 0].index
    index_045_050 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.45, 0.5]')[0], 0].index
    index_050_055 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.5, 0.55]')[0], 0].index
    index_055_060 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.55, 0.6]')[0], 0].index
    index_060_065 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.6, 0.65]')[0], 0].index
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
    indexes_timestamps.append([index_040_045])
    indexes_timestamps.append([index_045_050])
    indexes_timestamps.append([index_050_055])
    indexes_timestamps.append([index_055_060])
    indexes_timestamps.append([index_060_065])
    return indexes_timestamps


indexes_timestamps = timestamps_friction_vel_intervals(ustar0_EC)



def PSDs_peru_star(psd_dataframe_lowe,psd_dataframe_uppe, psd_dataframe_lower_mas,psd_dataframe_upper_mas, indexes_timestamps, diameters,dlogd,
                                                         lower_limit_PSD_bin, upper_limit_PSD_bin,path_folder, name_png):
    plt.rc('ytick', labelsize=13)
    plt.rc('xtick', labelsize=13)
    # Final figure
    psd_dataframe_lower = copy.deepcopy(psd_dataframe_lowe)
    psd_dataframe_lower_mass = copy.deepcopy(psd_dataframe_lower_mas)

    psd_dataframe_upper = copy.deepcopy(psd_dataframe_uppe)
    psd_dataframe_upper_mass = copy.deepcopy(psd_dataframe_upper_mas)


    # LOWER FIDAS
    # We merge all the wind directions and separate per friction velocity
    psd_dataframe_lower_u_star, psd_dataframe_lower_mass_u_star = psd_classified_per_interval_ustar(psd_dataframe_lower,
                                                                                                    psd_dataframe_lower_mass,
                                                                                                    indexes_timestamps)
    # Mean PSD per u_star
    psd_dataframe_lower_u_star_avg_dlogd, psd_dataframe_lower_u_star_avg_dlogd_norm, psd_dataframe_lower_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_u_star_avg_dlogd, se_psd_dataframe_lower_u_star_avg_dlogd_norm, se_psd_dataframe_lower_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_u_star = psd_u_star_or_zeta_avg(
        psd_dataframe_lower_u_star, dlogd, lower_limit_PSD_bin, upper_limit_PSD_bin, indexes_timestamps,
        upper_limit_PSD=False)

    psd_dataframe_lower_mass_u_star_avg_dlogd, psd_dataframe_lower_mass_u_star_avg_dlogd_norm, psd_dataframe_lower_mass_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_mass_u_star_avg_dlogd, se_psd_dataframe_lower_mass_u_star_avg_dlogd_norm, se_psd_dataframe_lower_mass_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_mass_u_star = psd_u_star_or_zeta_avg(
        psd_dataframe_lower_mass_u_star, dlogd, lower_limit_PSD_bin, upper_limit_PSD_bin, indexes_timestamps,
        upper_limit_PSD=False)

    # UPPER FIDAS
    # We merge all the wind directions and separate per friction velocity
    psd_dataframe_upper_u_star, psd_dataframe_upper_mass_u_star = psd_classified_per_interval_ustar(psd_dataframe_upper,
                                                                                                    psd_dataframe_upper_mass,
                                                                                                    indexes_timestamps)
    # Mean PSD per u_star
    psd_dataframe_upper_u_star_avg_dlogd, psd_dataframe_upper_u_star_avg_dlogd_norm, psd_dataframe_upper_u_star_avg_dlogd_norm_lim, se_psd_dataframe_upper_u_star_avg_dlogd, se_psd_dataframe_upper_u_star_avg_dlogd_norm, se_psd_dataframe_upper_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_upper_u_star = psd_u_star_or_zeta_avg(
        psd_dataframe_upper_u_star, dlogd, lower_limit_PSD_bin, upper_limit_PSD_bin, indexes_timestamps,
        upper_limit_PSD=False)

    psd_dataframe_upper_mass_u_star_avg_dlogd, psd_dataframe_upper_mass_u_star_avg_dlogd_norm, psd_dataframe_upper_mass_u_star_avg_dlogd_norm_lim, se_psd_dataframe_upper_mass_u_star_avg_dlogd, se_psd_dataframe_upper_mass_u_star_avg_dlogd_norm, se_psd_dataframe_upper_mass_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_upper_mass_u_star = psd_u_star_or_zeta_avg(
        psd_dataframe_upper_mass_u_star, dlogd, lower_limit_PSD_bin, upper_limit_PSD_bin, indexes_timestamps,
        upper_limit_PSD=False)


    def plot_PSD_per_ustar():
        plt.rc('ytick', labelsize=15)
        plt.rc('xtick', labelsize=15)
        fig = plt.figure()
        spec = plt.GridSpec(ncols=2, nrows=2, height_ratios=[1, 1], width_ratios=[0.5, 0.5], left=0.1,
                            right=0.95, top=0.98, bottom=0.1, hspace=0.1,
                            wspace=0.26)  # 6 columns evenly divides both 2 & 3
        all_axes = []
        for i in range(2):
            ax1 = fig.add_subplot(spec[i, 0])  # row 0 with axes spanning 2 cols on evens
            ax2 = fig.add_subplot(spec[i, 1])
            all_axes = all_axes + [ax1] + [ax2]

        gs_extra1 = plt.GridSpec(1, 1, top=0.82, bottom=0.58, left=0.135, right=0.31)
        gs_extra2 = plt.GridSpec(1, 1, top=0.82, bottom=0.58, left=0.595, right=0.77)
        gs_extra3 = plt.GridSpec(1, 1, top=0.36, bottom=0.12, left=0.135, right=0.31)
        gs_extra4 = plt.GridSpec(1, 1, top=0.36, bottom=0.12, left=0.77, right=0.945)
        extra2 = fig.add_subplot(gs_extra2[0, 0])
        extra4 = fig.add_subplot(gs_extra4[0, 0])

        extra_axes = [extra2,extra4]
        for i in range(2):
            plt.setp(all_axes[i].get_xticklabels(), visible=False)
        colors_lab = ['indigo','purple', 'blue', 'darkblue','cyan', 'lightseagreen','green', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
                      'grey','black']
        marks = ["-v", "-D", "-8", "-s", "-p", "-^", "-*", "-d", "-h", "->","-o","-x","-+","-P"]
        labels_u_star_intervals = np.sort(ustar0_EC.intervals.unique())
        labels_u_star_intervals = labels_u_star_intervals[0:-1]
        labels_u_star_intervals =labels_u_star_intervals + ' ms⁻¹'
        #labs_int = ['Kok, 2011']

        for i in range(4):
            ax = all_axes[i]
            if i==1:
                ax2 = extra_axes[0]
            elif i==3:
                ax2 = extra_axes[1]

            if i == 1:
                variab = psd_dataframe_lower_u_star_avg_dlogd_norm_lim
                laby = 'Norm. dN/dlogd'
                tp = 7
                supt = 'Lower Fidas'
            if i == 3:
                variab = psd_dataframe_lower_mass_u_star_avg_dlogd_norm_lim
                laby = 'Norm. dM/dlogd'
                tp = 2
                supt = 'Lower Fidas'
            if i == 0:
                variab = psd_dataframe_lower_u_star_avg_dlogd
                laby = ' dN/dlogd (# m-3)'
                tp = 1*10**8
                supt = 'Lower Fidas'
            if i == 2:
                variab = psd_dataframe_lower_mass_u_star_avg_dlogd
                laby = ' dM/dlogd (µgm-3)'
                tp = 5*10**3
                supt = 'Lower Fidas'

            for j in range(len(psd_dataframe_lower_mass_u_star_avg_dlogd)):
                ax.plot(diameters.diam_mean, variab.loc[j, :], marks[j],
                        markersize=5, color=colors_lab[j])
                ax.set_ylabel(laby, fontsize=16)
                if i == 2 or i == 3:
                    ax.set_xlabel('Mean diameter (µm)', fontsize=16, labelpad=3)
                #ax.set_ylim(bottom=5 * 10 ** -4, top=1.1)  # 5*10**-4, top=0.65
                ax.set_xlim(0.18, 45)
                # ax1.set_xlabel('Mean diameter', fontsize=16)
                plt.rc('ytick', labelsize=13)
                ax.grid(b=True, which='major', color='k', linestyle='-')
                ax.grid(b=True, which='minor', color='lightgrey', linestyle='--')
                ax.yaxis.set_minor_locator(AutoMinorLocator())
                ax.set_xscale('log')
                ax.set_yscale('log')
                ax.title.set_text(supt)

                if i==1 or i==3:
                    ax2.plot(diameters.diam_mean, variab.loc[j, :], marks[j],
                             markersize=5, color=colors_lab[j])
                    ax2.set_ylim(bottom=5 * 10 ** -4, top=tp)  # 5*10**-4, top=0.65
                    # ax1.set_xlabel('Mean diameter', fontsize=16)
                    plt.rc('ytick', labelsize=13)
                    ax2.set_xlim(0.18, 45)
                    ax2.grid(b=True, which='major', color='k', linestyle='-')
                    ax2.grid(b=True, which='minor', color='lightgrey', linestyle='--')
                    ax2.yaxis.set_minor_locator(AutoMinorLocator())
                    ax2.set_xscale('log')

        fig.legend(labels_u_star_intervals, bbox_to_anchor=(0.02, 0.03, 1.05, 0.2), loc='lower left', borderaxespad=0, ncol=7, fontsize=14,
                   handletextpad=0.2, columnspacing=0.8)
        fig.text(0.04, 0.97, 'a)', fontsize=22)
        fig.text(0.04, 0.51, 'b)', fontsize=22)
        fig.tight_layout()
        fig.set_size_inches(15, 15)
        fig.savefig(path_folder + name_png, dpi=600)


    plot_PSD_per_ustar()

path_folder = '/home/Earth/cgonzal6/Documents/Cristina/iceland/Graphs/'
lower_limit_PSD_bin=1 #This is to start in the interval 0.42-0.45
upper_limit_PSD_bin =''
PSDs_peru_star(psd_dataframe_lower_15avg_iceland,psd_dataframe_upper_15avg_iceland, psd_dataframe_lower_mass_15avg_iceland,psd_dataframe_upper_mass_15avg_iceland, indexes_timestamps, diameters_fidas_iceland, dlogd_fidas_iceland,
               lower_limit_PSD_bin, upper_limit_PSD_bin, path_folder, 'Iceland_PSD_per_ustar')
