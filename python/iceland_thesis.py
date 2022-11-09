#!/usr/bin/env python
#program updated on 7th sept 2022
import pandas as pd
import numpy as np
import datetime
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
from Open_netcdf_files import open_saltation_netcdf,open_psd_level2_netcdf, open_friction_vel_netcdf, open_datalogger_netcdf, open_any_netcdf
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
    ax9.set_yticks(np.linspace(40, 100, 7))
    ax9.set_ylim(40, 100)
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



plot_fig01(t_avg15min, t005_avg15min, rh005_avg15min, wspd_avg15min, sdir_avg15min, '15min_avg', 2, path_folder)


def plot_windrose_appendix(dataframe_wsp, dataframe_sdi, bins, wspd_var, sdir_var, lab_height, lab_title_legend,
                           path_folder, name):
    dataframe_wspd = copy.deepcopy(dataframe_wsp)
    dataframe_sdir = copy.deepcopy(dataframe_sdi)

    dataframe_wspd.iloc[dataframe_sdir[sdir_var].isna().nonzero()[0], :] = np.nan
    dataframe_sdir.iloc[dataframe_wspd[wspd_var].isna().nonzero()[0], :] = np.nan

    dataframe_sdir = dataframe_sdir[sdir_var].dropna()
    dataframe_wspd = dataframe_wspd[wspd_var].dropna()

    new_labels = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]
    ax = WindroseAxes.from_ax(theta_labels=new_labels)
    ax.radii_angle = 157.5
    colors_new_cmap = ['#CD919E', '#8B2323', '#8B5A00', '#CD8162', '#EEC900', '#66CDAA', '#00008B',
                       '#EE1289']
    #colors_new_cmap = ['#CD919E', '#8B2323', '#8B5A00', '#CD8162', '#EEC900', '#66CDAA', '#EEEE00', '#00008B',
    #                   '#EE1289']
    # colors_new_cmap = ['#1874CD', '#00008B', '#EEEE00', '#66CDAA', '#EEC900', '#CD8162', '#8B5A00',
    #                   '#8B2323', '#CD919E']
    if bins != 0:
        bins = bins
    else:
        bins = len(colors_new_cmap)
    ax.bar(np.array(dataframe_sdir), np.array(dataframe_wspd), nsector=16, normed=True, opening=0.95
           , colors=colors_new_cmap, bins=bins)  # edgecolor='white'
    ax.set_legend(title=lab_title_legend, loc=4, decimal_places=2)
    ax.tick_params('both', labelsize=20)
    plt.setp(ax.get_legend().get_texts(), fontsize='20')  # for legend text
    plt.setp(ax.get_legend().get_title(), fontsize='20')  # for legend title
    ax.set_title(lab_height, fontsize=24)
    # plt.gca().tight_layout()
    # plt.gca().set_size_inches(18, 12)
    # plt.savefig(path_folder + name, bbox_inches='tight', dpi=300)


plot_windrose_appendix(wspd_avg15min, sdir_avg15min, [0, 2.5, 5, 7.5, 10, 12.5, 15, 17.5], 'wspd02',
                           'sdir02', 'Wind direction 2 m', 'Wind speed (ms⁻¹)', path_folder,
                           'wind_rose_iceland2m.png')
