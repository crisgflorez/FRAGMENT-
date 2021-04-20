#!/usr/bin/env python

#Libraries to import
import pandas as pd
import numpy as np
import netCDF4 as nc4
from netCDF4 import Dataset as nc
import matplotlib.pyplot as plt
import numpy.ma as ma
import datetime
from datetime import datetime
import matplotlib as mpl
import matplotlib.colors
import matplotlib.dates as md
import matplotlib.ticker as mticker
import matplotlib.ticker as mtick
from matplotlib.ticker import AutoMinorLocator
import numpy as np
import matplotlib.cm as cm
from scipy import stats
import math
from metpy.units import units
import metpy.calc
import time
from datetime import timedelta
import glob
from Open_netcdf_files import open_psd_level2_netcdf, open_datalogger_netcdf, open_friction_vel_netcdf
from wind_direction_mean_functions import wind_components, wind_direction, mean_sdir
from numpy.ma import masked_array
from filters1b_sonics3d import filters1b_sonics3d
from collections import OrderedDict
from sonics3d_axis_rotations import first_rotation, second_rotation
from mpl_toolkits.axes_grid1.inset_locator import zoomed_inset_axes, mark_inset
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
import matplotlib.cm as cm
from windrose import WindroseAxes, clean
from windrose import WindAxes

def open_fidas_lev2():
    ############## NETCDF FILES FIDAS1_UPPER AND FIDAS2_LOWER ################################
    #Specify the path of the file that you want to open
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

    #We fill the gaps between files with nans
    psd_dataframe_upper = psd_dataframe_upper.reindex(pd.date_range(start=psd_dataframe_upper.index[0], end=psd_dataframe_upper.index[-1], freq='15min'))
    psd_dataframe_lower = psd_dataframe_lower.reindex(pd.date_range(start=psd_dataframe_lower.index[0], end=psd_dataframe_lower.index[-1], freq='15min'))

    #We replace -9999 values by nans
    psd_dataframe_upper = psd_dataframe_upper.replace(-9999, np.nan)
    psd_dataframe_lower = psd_dataframe_lower.replace(-9999, np.nan)

    ### We calculate mass from dN (P/cm³) for each interval
    rho = 2.5 * pow(10, 12)  # dust density=2.5g/cm³=2.5*10¹2 microgramos/m³
    psd_dataframe_upper_mass = pd.DataFrame(index=psd_dataframe_upper.index)
    for idx, i in enumerate(diameters.diam_mean):
        print(i, idx)
        psd_dataframe_upper_mass[idx] = (psd_dataframe_upper[idx]).apply(
            lambda x: x * 1 * pow(10, 6) * math.pi * rho * (1 / 6) * ((i * pow(10, -6)) ** 3))

    psd_dataframe_lower_mass = pd.DataFrame(index=psd_dataframe_lower.index)
    for idx, i in enumerate(diameters.diam_mean):
        print(i, idx)
        psd_dataframe_lower_mass[idx] = (psd_dataframe_lower[idx]).apply(
            lambda x: x * 1 * pow(10, 6) * math.pi * rho * (1 / 6) * ((i * pow(10, -6)) ** 3))


    # We calculate total particle number concentration from 0.1 to 27 micrometers
    psd_dataframe_upper['Cn'] = psd_dataframe_upper.iloc[:, 0:78].sum(axis=1, min_count=5)
    psd_dataframe_lower['Cn'] = psd_dataframe_lower.iloc[:, 0:78].sum(axis=1, min_count=5)

    # We calculate total mass concentration from 0.1 to 27 micrometers
    psd_dataframe_upper_mass['Cn_mass'] = psd_dataframe_upper_mass.iloc[:, 0:78].sum(axis=1,min_count=5)
    psd_dataframe_lower_mass['Cn_mass'] = psd_dataframe_lower_mass.iloc[:, 0:78].sum(axis=1,min_count=5)

    return diameters, psd_dataframe_upper, psd_dataframe_upper_mass, psd_dataframe_lower, psd_dataframe_lower_mass

############## SELECT TYPE OF PLOT ################################
########################################################################################################
def type_plot(x):
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    if x == 1:
        hours = md.HourLocator(interval=2) #interval=2 means mark every two hours at 00min
        dateFmt = md.DateFormatter('%H:%M')
        xlocator = md.HourLocator(interval=1) #interval=1 means mark every hour

    if x == 2:
        hours = md.DayLocator(interval=2) #mark every day at 00min
        dateFmt = md.DateFormatter('%d%b')
        xlocator = md.HourLocator(byhour=[0]) #Limits the datetimes to those whose hours are equal to 12

    if x == 3:
        hours = md.MinuteLocator(interval=30)
        dateFmt = md.DateFormatter('%d%b %H:%M')
        xlocator = md.MinuteLocator(byminute=[0, 15, 30, 45], interval=1)

    if x == 4:
        hours = md.HourLocator(interval=2)
        dateFmt = md.DateFormatter('%d/%m %H:%M')
        xlocator = md.HourLocator(interval=4)


    return hours, dateFmt, xlocator
############################################################################################################

def plot_total_nb(dataframe,lab, x, path_folder, name_png):
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    hours, dateFmt, xlocator = type_plot(x)
    fig, (ax1) = plt.subplots(1, sharex=True,gridspec_kw={'hspace': 0.07})

    #Subplot total number particles
    ax1.plot(dataframe.index,
             dataframe['Cn'], label=lab,color='black', marker=".")
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    ax1.set_ylabel(' Number conc. 0.1-27 (cm⁻³)',fontsize=18)
    ax1.set_yscale('log')
    #ax1.set_ylim(bottom=0, top = 1200)
    ax1.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    #ax1.yaxis.set_minor_locator(AutoMinorLocator())

    ax2 = ax1.twinx()
    CS = ax2.contourf(dataframe.index, diameters.diam_mean, np.transpose(dataframe.iloc[:, 0:78]),
                      cmap='jet', alpha=0.7)
    ax2.set_yscale('log')
    cax = fig.add_axes([0.15, .92, 0.72, 0.03])
    cbar=fig.colorbar(CS, orientation ='horizontal', cax=cax)
    cbar.set_label('Number conc. (cm⁻³ µm)', fontsize=16, labelpad=-40, y=1.3)
    ax2.set_ylabel('$d_P (µm)$',fontsize=18)
    fig.legend(framealpha=0.8, frameon=True, fontsize=18, markerscale=2, loc='upper right', bbox_to_anchor=(0.70, .85, 0.2, 0.03))
    ax1.set_xlim(dataframe.index[0], dataframe.index[len(dataframe.index)-1])
    ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    fig.set_size_inches(16, 10)
    fig.savefig(path_folder + name_png)
    return fig


def plot_total_mass(dataframe,lab, x, path_folder, name_png):
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    hours, dateFmt, xlocator = type_plot(x)
    fig, (ax1) = plt.subplots(1, sharex=True,gridspec_kw={'hspace': 0.07})

    #Subplot total number particles
    ax1.plot(dataframe.index,
             dataframe['Cn_mass'], label=lab,color='black', marker=".")
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    ax1.set_ylabel(' Mass conc. 0.1-27 (μgm⁻³)',fontsize=18)
    ax1.set_yscale('log')
    #ax1.set_ylim(bottom=0, top = 1200)
    ax1.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    #ax1.yaxis.set_minor_locator(AutoMinorLocator())

    ax2 = ax1.twinx()
    CS = ax2.contourf(dataframe.index, diameters.diam_mean, np.transpose(dataframe.iloc[:, 0:78]),
                      cmap='jet', alpha=0.7)
    ax2.set_yscale('log')
    cax = fig.add_axes([0.15, .92, 0.72, 0.03])
    cbar=fig.colorbar(CS, orientation ='horizontal', cax=cax)
    cbar.set_label('Mass conc. 0.1-27 (μgm⁻³ µm)', fontsize=16, labelpad=-40, y=1.3)
    ax2.set_ylabel('$d_P (µm)$',fontsize=18)
    fig.legend(framealpha=1, frameon=True, fontsize=18, markerscale=2, loc='upper right', bbox_to_anchor=(0.70, .85, 0.2, 0.03))
    ax1.set_xlim(dataframe.index[0], dataframe.index[len(dataframe.index)-1])
    ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    fig.set_size_inches(16, 10)
    fig.savefig(path_folder + name_png)
    return fig


def plot_total_nb_15min1h2h(dataframe_15min, dataframe_15min_mass, dataframe_1h,dataframe_1h_mass,dataframe_2h, dataframe_2h_mass, lab_15min,lab_1h,lab_2h,title, x,yaxis_log,rel_conc, path_folder, name_png):
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    hours, dateFmt, xlocator = type_plot(x)
    fig, axs = plt.subplots(nrows=3, ncols=2, sharex='col', sharey=False,gridspec_kw={'hspace': 0.2, 'wspace':0.3})
    #Subplot total number particles
    ax1=axs[0,0]
    ax1.plot(dataframe_15min.index,
             dataframe_15min['Cn'], label=lab_15min,color='black', marker=".")
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.set_ylabel(' Number conc. 0.1-27 (cm⁻³)',fontsize=18)
    ax1.set_yscale('log')
    #ax1.set_ylim(bottom=0, top = 1200)
    ax1.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    #ax1.yaxis.set_minor_locator(AutoMinorLocator())

    ax2 = ax1.twinx()
    CS = ax2.contourf(dataframe_15min.index, diameters.diam_mean, np.transpose(dataframe_15min.iloc[:, 0:78]),
                      cmap='jet', alpha=0.5)
    if yaxis_log == True:
        ax2.set_yscale('log')
    p2 = ax2.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.884, p2[2] - p2[0], 0.015])
    cbar=plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out',length=2,pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% Number conc. (% cm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('Number conc. (cm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    ax2.set_ylabel('$d_P (µm)$',fontsize=18)
    leg1=ax1.legend(frameon=False,fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    #ax2.add_artist(leg1)
    #leg1.remove()
    ax1.set_xlim(dataframe_15min.index[0], dataframe_15min.index[len(dataframe_15min.index)-1])
    ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker


    #Subplot mass concent 15min
    ax3=axs[0,1]
    ax3.plot(dataframe_15min_mass.index,
             dataframe_15min_mass['Cn_mass'], label=lab_15min,color='black', marker=".")
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax3.set_ylabel('Mass conc. 0.1-27 (μgm⁻³)',fontsize=18)
    ax3.set_yscale('log')
    #ax1.set_ylim(bottom=0, top = 1200)
    ax3.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    #ax1.yaxis.set_minor_locator(AutoMinorLocator())

    ax4 = ax3.twinx()
    CS = ax4.contourf(dataframe_15min_mass.index, diameters.diam_mean, np.transpose(dataframe_15min_mass.iloc[:, 0:78]),
                      cmap='jet', alpha=0.5)
    if yaxis_log == True:
        ax4.set_yscale('log')
    p2 = ax4.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.884, p2[2] - p2[0], 0.015])
    cbar=plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out',length=2,pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% Mass conc. 0.1-27 (% μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('Mass conc. 0.1-27 (μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    ax4.set_ylabel('$d_P (µm)$',fontsize=18)
    leg1=ax3.legend(frameon=False,fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax3.set_xlim(dataframe_15min_mass.index[0], dataframe_15min_mass.index[len(dataframe_15min_mass.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

    ax5=axs[1,0]
    ax5.plot(dataframe_1h.index,
             dataframe_1h['Cn'], label=lab_1h,color='black', marker=".")
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax5.set_ylabel(' Number conc. 0.1-27 (cm⁻³)',fontsize=18)
    ax5.set_yscale('log')
    #ax1.set_ylim(bottom=0, top = 1200)
    ax5.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax5.grid(b=True, which='major', color='k', linestyle='-')
    ax5.grid(b=True, which='minor', color='grey', linestyle='--')
    #ax1.yaxis.set_minor_locator(AutoMinorLocator())

    ax6 = ax5.twinx()
    CS = ax6.contourf(dataframe_1h.index, diameters.diam_mean, np.transpose(dataframe_1h.iloc[:, 0:78]),
                      cmap='jet', alpha=0.5)
    if yaxis_log == True:
        ax6.set_yscale('log')
    p2 = ax6.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.611, p2[2] - p2[0], 0.015])
    cbar=plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out',length=2,pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% Number conc. (% cm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('Number conc. (cm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    ax6.set_ylabel('$d_P (µm)$',fontsize=18)
    leg1=ax5.legend(frameon=False,fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax6.set_xlim(dataframe_1h.index[0], dataframe_1h.index[len(dataframe_1h.index)-1])
    ax6.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax6.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax6.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

    ax7=axs[1,1]
    ax7.plot(dataframe_1h_mass.index,
             dataframe_1h_mass['Cn_mass'], label=lab_1h,color='black', marker=".")
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax7.set_ylabel(' Mass conc. 0.1-27 (μgm⁻³)',fontsize=18)
    ax7.set_yscale('log')
    #ax1.set_ylim(bottom=0, top = 1200)
    ax7.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax7.grid(b=True, which='major', color='k', linestyle='-')
    ax7.grid(b=True, which='minor', color='grey', linestyle='--')
    #ax1.yaxis.set_minor_locator(AutoMinorLocator())

    ax8 = ax7.twinx()
    CS = ax8.contourf(dataframe_1h_mass.index, diameters.diam_mean, np.transpose(dataframe_1h_mass.iloc[:, 0:78]),
                      cmap='jet', alpha=0.5)
    if yaxis_log == True:
        ax8.set_yscale('log')
    p2 = ax8.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.611, p2[2] - p2[0], 0.015])
    cbar=plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out',length=2,pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% Mass conc. 0.1-27 (% μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('Mass conc. 0.1-27 (μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    ax8.set_ylabel('$d_P (µm)$',fontsize=18)
    leg1=ax7.legend(frameon=False,fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax7.set_xlim(dataframe_1h_mass.index[0], dataframe_1h_mass.index[len(dataframe_1h_mass.index)-1])
    ax7.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax7.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax7.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

    ax9=axs[2,0]
    ax9.plot(dataframe_2h.index,
             dataframe_2h['Cn'], label=lab_2h,color='black', marker=".")
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax9.set_ylabel(' Number conc. 0.1-27 (cm⁻³)',fontsize=18)
    ax9.set_yscale('log')
    #ax1.set_ylim(bottom=0, top = 1200)
    ax9.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax9.grid(b=True, which='major', color='k', linestyle='-')
    ax9.grid(b=True, which='minor', color='grey', linestyle='--')
    #ax1.yaxis.set_minor_locator(AutoMinorLocator())

    ax10 = ax9.twinx()
    CS = ax10.contourf(dataframe_2h.index, diameters.diam_mean, np.transpose(dataframe_2h.iloc[:, 0:78]),
                      cmap='jet', alpha=0.5)
    if yaxis_log == True:
        ax10.set_yscale('log')
    p2 = ax9.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.34, p2[2] - p2[0], 0.015])
    cbar=plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out',length=2,pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% Number conc. 0.1-27 (% cm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('Number conc. 0.1-27 (cm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    ax10.set_ylabel('$d_P (µm)$',fontsize=18)
    leg1=ax9.legend(frameon=False,fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax9.set_xlim(dataframe_2h.index[0], dataframe_2h.index[len(dataframe_2h.index)-1])
    ax9.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax9.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax9.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    ax9.tick_params(rotation=30)

    ax11=axs[2,1]
    ax11.plot(dataframe_2h_mass.index,
             dataframe_2h_mass['Cn_mass'], label=lab_2h,color='black', marker=".")
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax11.set_ylabel(' Mass conc. 0.1-27 (μgm⁻³)',fontsize=18)
    ax11.set_yscale('log')
    #ax1.set_ylim(bottom=0, top = 1200)
    ax11.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax11.grid(b=True, which='major', color='k', linestyle='-')
    ax11.grid(b=True, which='minor', color='grey', linestyle='--')
    #ax1.yaxis.set_minor_locator(AutoMinorLocator())

    ax12 = ax11.twinx()
    CS = ax12.contourf(dataframe_2h_mass.index, diameters.diam_mean, np.transpose(dataframe_2h_mass.iloc[:, 0:78]),
                      cmap='jet', alpha=0.5)
    if yaxis_log == True:
        ax12.set_yscale('log')
    p2 = ax11.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.34, p2[2] - p2[0], 0.015])
    cbar=plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out',length=2,pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% Mass conc. 0.1-27 (% μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('Mass conc. 0.1-27 (μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    ax12.set_ylabel('$d_P (µm)$',fontsize=18)
    leg1=ax11.legend(frameon=False,fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax11.set_xlim(dataframe_2h_mass.index[0], dataframe_2h_mass.index[len(dataframe_2h_mass.index)-1])
    ax11.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax11.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax11.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    ax11.tick_params(rotation=30)
    fig.set_size_inches(20, 10)
    fig.text(0.08, 0.5, ' Number conc. 0.1-27 (cm⁻³)',fontsize=18,va='center', rotation='vertical',weight='bold')
    fig.text(0.52, 0.5, ' Mass conc. 0.1-27 (μgm⁻³)',fontsize=18, va='center', rotation='vertical',weight='bold')
    fig.suptitle(title,fontsize=30, weight='bold')
    fig.savefig(path_folder + name_png)

def plot_019_031_total_nb_15min1h2h(dataframe_15min, dataframe_15min_mass,dataframe_1h,dataframe_1h_mass,dataframe_2h,dataframe_2h_mass,lab_15min,lab_1h,lab_2h,Cn_range,Cn_range_lab,Cn_mass_range,Cn_mass_range_lab,title, x,yaxis_log,rel_conc, path_folder, name_png):
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    hours, dateFmt, xlocator = type_plot(x)
    fig, axs = plt.subplots(nrows=3, ncols=2, sharex='col', sharey=False,gridspec_kw={'hspace': 0.2, 'wspace':0.3})
    #Subplot total number particles
    ax1=axs[0,0]
    ax1.plot(dataframe_15min.index,
             dataframe_15min[Cn_range], label=lab_15min,color='black', marker=".")
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.set_ylabel(' Number conc. 0.1-27 (cm⁻³)',fontsize=18)
    #ax1.set_yscale('log')
    #ax1.set_ylim(bottom=0, top = 1200)
    ax1.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    #ax1.yaxis.set_minor_locator(AutoMinorLocator())

    ax2 = ax1.twinx()
    CS = ax2.contourf(dataframe_15min.index, diameters.diam_mean[9:16], np.transpose(dataframe_15min.iloc[:, 9:16]),
                      cmap='jet', alpha=0.5)
    if yaxis_log == True:
        ax2.set_yscale('log')
    p2 = ax2.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.884, p2[2] - p2[0], 0.015])
    cbar=plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out',length=2,pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% Number conc.(% cm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('Number conc.(cm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    ax2.set_ylabel('$d_P (µm)$',fontsize=18)
    leg1=ax1.legend(frameon=False,fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    #ax2.add_artist(leg1)
    #leg1.remove()
    ax1.set_xlim(dataframe_15min.index[0], dataframe_15min.index[len(dataframe_15min.index)-1])
    ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker


    #Subplot mass concent 15min
    ax3=axs[0,1]
    ax3.plot(dataframe_15min_mass.index,
             dataframe_15min_mass[Cn_mass_range], label=lab_15min,color='black', marker=".")
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax3.set_ylabel('Mass conc. 0.1-27 (μgm⁻³)',fontsize=18)
    #ax3.set_yscale('log')
    #ax1.set_ylim(bottom=0, top = 1200)
    ax3.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    #ax1.yaxis.set_minor_locator(AutoMinorLocator())

    ax4 = ax3.twinx()
    CS = ax4.contourf(dataframe_15min_mass.index, diameters.diam_mean[9:16], np.transpose(dataframe_15min_mass.iloc[:, 9:16]),
                      cmap='jet', alpha=0.5)
    if yaxis_log == True:
        ax4.set_yscale('log')
    p2 = ax4.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.884, p2[2] - p2[0], 0.015])
    cbar=plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out',length=2,pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% Mass conc.(% μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('Mass conc.(μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    ax4.set_ylabel('$d_P (µm)$',fontsize=18)
    leg1=ax3.legend(frameon=False,fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax3.set_xlim(dataframe_15min_mass.index[0], dataframe_15min_mass.index[len(dataframe_15min_mass.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

    ax5=axs[1,0]
    ax5.plot(dataframe_1h.index,
             dataframe_1h[Cn_range], label=lab_1h,color='black', marker=".")
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax5.set_ylabel(' Number conc. 0.1-27 (cm⁻³)',fontsize=18)
    #ax5.set_yscale('log')
    #ax1.set_ylim(bottom=0, top = 1200)
    ax5.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax5.grid(b=True, which='major', color='k', linestyle='-')
    ax5.grid(b=True, which='minor', color='grey', linestyle='--')
    #ax1.yaxis.set_minor_locator(AutoMinorLocator())

    ax6 = ax5.twinx()
    CS = ax6.contourf(dataframe_1h.index, diameters.diam_mean[9:16], np.transpose(dataframe_1h.iloc[:, 9:16]),
                      cmap='jet', alpha=0.5)
    if yaxis_log == True:
        ax6.set_yscale('log')
    p2 = ax6.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.611, p2[2] - p2[0], 0.015])
    cbar=plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out',length=2,pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% Number conc.(% cm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('Number conc.(cm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    ax6.set_ylabel('$d_P (µm)$',fontsize=18)
    leg1=ax5.legend(frameon=False,fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax6.set_xlim(dataframe_1h.index[0], dataframe_1h.index[len(dataframe_1h.index)-1])
    ax6.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax6.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax6.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

    ax7=axs[1,1]
    ax7.plot(dataframe_1h_mass.index,
             dataframe_1h_mass[Cn_mass_range], label=lab_1h,color='black', marker=".")
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax7.set_ylabel(' Mass conc. 0.1-27 (μgm⁻³)',fontsize=18)
    #ax7.set_yscale('log')
    #ax1.set_ylim(bottom=0, top = 1200)
    ax7.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax7.grid(b=True, which='major', color='k', linestyle='-')
    ax7.grid(b=True, which='minor', color='grey', linestyle='--')
    #ax1.yaxis.set_minor_locator(AutoMinorLocator())

    ax8 = ax7.twinx()
    CS = ax8.contourf(dataframe_1h_mass.index, diameters.diam_mean[9:16], np.transpose(dataframe_1h_mass.iloc[:, 9:16]),
                      cmap='jet', alpha=0.5)
    if yaxis_log == True:
        ax8.set_yscale('log')
    p2 = ax8.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.611, p2[2] - p2[0], 0.015])
    cbar=plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out',length=2,pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% Mass conc.(% μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('Mass conc.(μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    ax8.set_ylabel('$d_P (µm)$',fontsize=18)
    leg1=ax7.legend(frameon=False,fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax7.set_xlim(dataframe_1h_mass.index[0], dataframe_1h_mass.index[len(dataframe_1h_mass.index)-1])
    ax7.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax7.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax7.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

    ax9=axs[2,0]
    ax9.plot(dataframe_2h.index,
             dataframe_2h[Cn_range], label=lab_2h,color='black', marker=".")
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax9.set_ylabel(' Number conc. 0.1-27 (cm⁻³)',fontsize=18)
    #ax9.set_yscale('log')
    #ax1.set_ylim(bottom=0, top = 1200)
    ax9.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax9.grid(b=True, which='major', color='k', linestyle='-')
    ax9.grid(b=True, which='minor', color='grey', linestyle='--')
    #ax1.yaxis.set_minor_locator(AutoMinorLocator())

    ax10 = ax9.twinx()
    CS = ax10.contourf(dataframe_2h.index, diameters.diam_mean[9:16], np.transpose(dataframe_2h.iloc[:, 9:16]),
                      cmap='jet', alpha=0.5)
    if yaxis_log == True:
        ax10.set_yscale('log')
    p2 = ax9.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.34, p2[2] - p2[0], 0.015])
    cbar=plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out',length=2,pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% Number conc.(% cm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('Number conc.(cm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    ax10.set_ylabel('$d_P (µm)$',fontsize=18)
    leg1=ax9.legend(frameon=False,fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax9.set_xlim(dataframe_2h.index[0], dataframe_2h.index[len(dataframe_2h.index)-1])
    ax9.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax9.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax9.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    ax9.tick_params(axis='x',rotation=30)

    ax11=axs[2,1]
    ax11.plot(dataframe_2h_mass.index,
             dataframe_2h_mass[Cn_mass_range], label=lab_2h,color='black', marker=".")
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax11.set_ylabel(' Mass conc. 0.1-27 (μgm⁻³)',fontsize=18)
    #ax11.set_yscale('log')
    #ax1.set_ylim(bottom=0, top = 1200)
    ax11.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax11.grid(b=True, which='major', color='k', linestyle='-')
    ax11.grid(b=True, which='minor', color='grey', linestyle='--')
    #ax1.yaxis.set_minor_locator(AutoMinorLocator())

    ax12 = ax11.twinx()
    CS = ax12.contourf(dataframe_2h_mass.index, diameters.diam_mean[9:16], np.transpose(dataframe_2h_mass.iloc[:, 9:16]),
                      cmap='jet', alpha=0.5)
    if yaxis_log == True:
        ax12.set_yscale('log')
    p2 = ax11.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.34, p2[2] - p2[0], 0.015])
    cbar=plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out',length=2,pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% Mass conc.(% μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('Mass conc.(μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    ax12.set_ylabel('$d_P (µm)$',fontsize=18)
    leg1=ax11.legend(frameon=False,fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax11.set_xlim(dataframe_2h_mass.index[0], dataframe_2h_mass.index[len(dataframe_2h_mass.index)-1])
    ax11.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax11.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax11.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    ax11.tick_params(axis='x',rotation=30)
    fig.set_size_inches(20, 10)
    fig.text(0.08, 0.5, Cn_range_lab,fontsize=18,va='center', rotation='vertical',weight='bold')
    fig.text(0.52, 0.5, Cn_mass_range_lab,fontsize=18, va='center', rotation='vertical',weight='bold')
    fig.suptitle(title,fontsize=30, weight='bold')
    fig.savefig(path_folder + name_png)

def plot_total_nb_15min_rh_wspd(dataframe_15min_upper,dataframe_15min_lower,Cn_range,Cn_range_lab,rel_hum,datalogger1, sdir_mean, path_folder,name_png):
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    hours, dateFmt, xlocator = type_plot(x)
    fig, axs = plt.subplots(nrows=4, ncols=1, sharex='col', sharey=False,gridspec_kw={'hspace': 0.2, 'wspace':0.3})
    #Subplot total number particles
    ax1=axs[0]
    ax1.plot(dataframe_15min_lower.index,
             dataframe_15min_lower[Cn_range], label='15min_avg_nb_conc_Fidas_lower',color='red', marker=".")
    ax1.plot(dataframe_15min_upper.index,
             dataframe_15min_upper[Cn_range], label='15min_avg_nb_conc_Fidas_upper',color='blue', marker=".")
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    ax1.set_ylabel(Cn_range_lab,multialignment='center',fontsize=18)
    #ax1.set_yscale('log')
    #ax1.set_ylim(bottom=0, top = 1200)
    ax1.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.legend(framealpha=0.3, frameon=True, fontsize=12, markerscale=2)
    ax1.yaxis.set_minor_locator(AutoMinorLocator())

    ax1.set_xlim(dataframe_15min_lower.index[0], dataframe_15min_lower.index[len(dataframe_15min_lower.index)-1])
    ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

    #Subplot mass concent 15min
    ax2=axs[1]
    ax2.plot(rel_hum.index, rel_hum['rh005'], label='15min avg RH at 0.5m', color='darkblue')
    #ax3.fill_between(d, 5, 14,facecolor='green', alpha=0.2,)
    #plt.scatter(datalogger1.index, datalogger1['wspd004'], label='WS_1 at 0.4m', marker='.',s=2)
    #plt.scatter(datalogger1.index, datalogger1['wspd008'], label='WS_2 at 0.8m', marker='.',s=2)
    #plt.scatter(datalogger1.index, datalogger1['wspd02'], label='WS_3 at 2m', marker='.',s=2)
    #plt.scatter(datalogger1.index, datalogger1['wspd05'], label='WS_4 at 5m', marker='.',s=2)
    #plt.scatter(datalogger1.index, datalogger1['wspd10'], label='WS_5 at 10m', marker='.',s=2)
    ax2.legend(framealpha=0.3, frameon=True, fontsize=12, markerscale=2)
    ax2.set_ylabel('Rel. \nHum. (%)',fontsize=18)
    #ax3.set_yscale('log')
    #ax1.set_ylim(bottom=0, top = 1200)
    ax2.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    ax2.set_xlim(rel_hum.index[0], rel_hum.index[len(rel_hum.index)-1])
    ax2.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax2.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax2.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    ax2.yaxis.set_minor_locator(AutoMinorLocator())

    #Subplot mass concent 15min
    ax3=axs[2]
    ax3.plot(datalogger1.index, datalogger1['wspd004'], label='15min avg wspd at 0.4m', color=(252/255, 209/255, 197/255))
    ax3.plot(datalogger1.index, datalogger1['wspd008'], label='15min avg wspd at 0.8m', color=(112/255, 160/255, 205/255))
    ax3.plot(datalogger1.index, datalogger1['wspd02'], label='15min avg wspd at 2m', color=(178/255, 178/255, 178/255))
    ax3.plot(datalogger1.index, datalogger1['wspd05'], label='15min avg wspd at 5m', color=(128/255, 205/255, 193/255))
    ax3.plot(datalogger1.index, datalogger1['wspd10'], label='15min avg wspd at 10m', color=(153/255, 0/255, 2/255))
    d = datalogger1.index.values
    #ax3.fill_between(d, 5, 14,facecolor='green', alpha=0.2,)
    #plt.scatter(datalogger1.index, datalogger1['wspd004'], label='WS_1 at 0.4m', marker='.',s=2)
    #plt.scatter(datalogger1.index, datalogger1['wspd008'], label='WS_2 at 0.8m', marker='.',s=2)
    #plt.scatter(datalogger1.index, datalogger1['wspd02'], label='WS_3 at 2m', marker='.',s=2)
    #plt.scatter(datalogger1.index, datalogger1['wspd05'], label='WS_4 at 5m', marker='.',s=2)
    #plt.scatter(datalogger1.index, datalogger1['wspd10'], label='WS_5 at 10m', marker='.',s=2)
    ax3.set_ylim(0, 14) #the maximum is around 27m/s
    ax3.legend(framealpha=0.3, frameon=True, fontsize=12, markerscale=2)
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    ax3.set_ylabel('Wind \nspeed (m/s)',fontsize=18)
    #ax3.set_yscale('log')
    #ax1.set_ylim(bottom=0, top = 1200)
    ax3.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.set_xlim(datalogger1.index[0], datalogger1.index[len(datalogger1.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

    ax5=axs[3]
    ax5.plot(sdir_mean.index, sdir_mean['sdir004'], color=(252/255, 209/255, 197/255), label='15-min avg sdir at 0.4m ')
    ax5.plot(sdir_mean.index, sdir_mean['sdir008'], color=(112/255, 160/255, 205/255), label='15-min avg sdir at 0.8m ')
    ax5.plot(sdir_mean.index, sdir_mean['sdir02'], color=(178/255, 178/255, 178/255), label='15-min avg sdir at 2m')
    ax5.plot(sdir_mean.index, sdir_mean['sdir05'], color=(128/255, 205/255, 193/255), label='15-min avg sdir at 5m')
    ax5.plot(sdir_mean.index, sdir_mean['sdir10'], color=(153/255, 0/255, 2/255),label='15-min avg sdir at 10m')
    ax5.set_ylim(0, 360)
    ax5.set_ylabel('Wind \ndirection (º)',fontsize=18)
    ax5.legend(framealpha=0.3, frameon=True, fontsize=12, markerscale=7)
    ax5.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax5.grid(b=True, which='major', color='k', linestyle='-')
    ax5.grid(b=True, which='minor', color='grey', linestyle='--')
    ax5.yaxis.set_minor_locator(AutoMinorLocator())
    ax5.set_xlim(sdir_mean.index[0], sdir_mean.index[len(sdir_mean.index)-1])
    ax5.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax5.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax5.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    fig.savefig(path_folder + name_png)


plot_total_nb_15min_rh_wspd(psd_dataframe_upper,psd_dataframe_lower,'Cn_0.1_0.3','Number conc. \n0.1-0.31 (cm⁻³)',rh_avg15min,wspd_avg15min, sdir_avg15min, path_folder,'nb_conc_01_03_wind_speed_dir_whole_campaign')
plot_total_nb_15min_rh_wspd(psd_dataframe_upper,psd_dataframe_lower,'Cn_0.19_0.24','Number conc. \n0.19-0.24 (cm⁻³)',rh_avg15min,wspd_avg15min, sdir_avg15min, path_folder,'nb_conc_019_023_wind_speed_dir_whole_campaign')

def plot_windrose(dataframe_wspd, dataframe_sdir, wspd_var, sdir_var,lab_height):
    new_labels = ["E", "N-E", "N", "N-W", "W", "S-W", "S", "S-E"]
    ax = WindroseAxes.from_ax(theta_labels=new_labels)
    ax.bar(np.array(dataframe_sdir[sdir_var]),np.array(dataframe_wspd[wspd_var]), bins=[0,2,5,10,15,30], normed=True, opening=0.8, edgecolor='white')
    #bins=np.arange(0, 12, 1)
    ax.set_legend()
    plt.setp(ax.get_legend().get_texts(), fontsize='20')  # for legend text
    ax.set_title(lab_height, fontsize=20)

plot_windrose(psd_dataframe_lower, sdir_avg15min, 'Cn_0.1_0.3', 'sdir10','10m')


#We open fidas data
diameters, psd_dataframe_upper, psd_dataframe_upper_mass, psd_dataframe_lower, psd_dataframe_lower_mass = open_fidas_lev2()
path_folder = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/nb_particles/'

#We calculate the total number particle concentrations between 0.1 and 0.31623 microns
psd_dataframe_lower['Cn_0.1_0.3']= psd_dataframe_lower.iloc[:,0:16].sum(axis=1)
psd_dataframe_lower_mass['Cn_mass_0.1_0.3']= psd_dataframe_lower_mass.iloc[:,0:16].sum(axis=1)
psd_dataframe_upper['Cn_0.1_0.3']= psd_dataframe_upper.iloc[:,0:16].sum(axis=1)
psd_dataframe_upper_mass['Cn_mass_0.1_0.3']= psd_dataframe_upper_mass.iloc[:,0:16].sum(axis=1)

psd_dataframe_lower['Cn_0.19_0.31']= psd_dataframe_lower.iloc[:,0:16].sum(axis=1)
psd_dataframe_lower_mass['Cn_mass_0.19_0.31']= psd_dataframe_lower_mass.iloc[:,0:16].sum(axis=1)
psd_dataframe_upper['Cn_0.19_0.31']= psd_dataframe_upper.iloc[:,0:16].sum(axis=1)
psd_dataframe_upper_mass['Cn_mass_0.19_0.31']= psd_dataframe_upper_mass.iloc[:,0:16].sum(axis=1)

psd_dataframe_lower['Cn_0.19_0.24']= psd_dataframe_lower.iloc[:,9:12].sum(axis=1)
psd_dataframe_lower_mass['Cn_mass_0.19_0.24']= psd_dataframe_lower_mass.iloc[:,9:12].sum(axis=1)
psd_dataframe_upper['Cn_0.19_0.24']= psd_dataframe_upper.iloc[:,9:12].sum(axis=1)
psd_dataframe_upper_mass['Cn_mass_0.19_0.24']= psd_dataframe_upper_mass.iloc[:,9:12].sum(axis=1)

psd_dataframe_lower['Cn_0.1_1']= psd_dataframe_lower.iloc[:,0:32].sum(axis=1)
psd_dataframe_lower_mass['Cn_mass_0.1_1']= psd_dataframe_lower_mass.iloc[:,0:32].sum(axis=1)
psd_dataframe_upper['Cn_0.1_1']= psd_dataframe_upper.iloc[:,0:32].sum(axis=1)
psd_dataframe_upper_mass['Cn_mass_0.1_1']= psd_dataframe_upper_mass.iloc[:,0:32].sum(axis=1)

psd_dataframe_lower['Cn_0.1_2.5']= psd_dataframe_lower.iloc[:,0:45].sum(axis=1)
psd_dataframe_lower_mass['Cn_mass_0.1_2.5']= psd_dataframe_lower_mass.iloc[:,0:45].sum(axis=1)
psd_dataframe_upper['Cn_0.1_2.5']= psd_dataframe_upper.iloc[:,0:45].sum(axis=1)
psd_dataframe_upper_mass['Cn_mass_0.1_2.5']= psd_dataframe_upper_mass.iloc[:,0:45].sum(axis=1)

psd_dataframe_lower['Cn_0.1_10']= psd_dataframe_lower.iloc[:,0:64].sum(axis=1)
psd_dataframe_lower_mass['Cn_mass_0.1_10']= psd_dataframe_lower_mass.iloc[:,0:64].sum(axis=1)
psd_dataframe_upper['Cn_0.1_10']= psd_dataframe_upper.iloc[:,0:64].sum(axis=1)
psd_dataframe_upper_mass['Cn_mass_0.1_10']= psd_dataframe_upper_mass.iloc[:,0:64].sum(axis=1)


psd_dataframe_lower['Ratio_1_2.5']= psd_dataframe_lower['Cn_0.1_2.5']/psd_dataframe_lower['Cn_0.1_1']
psd_dataframe_lower_mass['Ratio_1_2.5']= psd_dataframe_lower_mass['Cn_mass_0.1_2.5']/psd_dataframe_lower_mass['Cn_mass_0.1_1']
psd_dataframe_upper['Ratio_1_2.5']= psd_dataframe_upper['Cn_0.1_2.5']/psd_dataframe_upper['Cn_0.1_1']
psd_dataframe_upper_mass['Ratio_1_2.5']= psd_dataframe_upper_mass['Cn_mass_0.1_2.5']/psd_dataframe_upper_mass['Cn_mass_0.1_1']

psd_dataframe_lower['Ratio_10_2.5']= psd_dataframe_lower['Cn_0.1_10']/psd_dataframe_lower['Cn_0.1_2.5']
psd_dataframe_lower_mass['Ratio_10_2.5']= psd_dataframe_lower_mass['Cn_mass_0.1_10']/psd_dataframe_lower_mass['Cn_mass_0.1_2.5']
psd_dataframe_upper['Ratio_10_2.5']= psd_dataframe_upper['Cn_0.1_10']/psd_dataframe_upper['Cn_0.1_2.5']
psd_dataframe_upper_mass['Ratio_10_2.5']= psd_dataframe_upper_mass['Cn_mass_0.1_10']/psd_dataframe_upper_mass['Cn_mass_0.1_2.5']

psd_dataframe_lower['Ratio_tot_10']= psd_dataframe_lower['Cn']/psd_dataframe_lower['Cn_0.1_10']
psd_dataframe_lower_mass['Ratio_tot_10']= psd_dataframe_lower_mass['Cn_mass']/psd_dataframe_lower_mass['Cn_mass_0.1_10']
psd_dataframe_upper['Ratio_tot_10']= psd_dataframe_upper['Cn']/psd_dataframe_upper['Cn_0.1_10']
psd_dataframe_upper_mass['Ratio_tot_10']= psd_dataframe_upper_mass['Cn_mass']/psd_dataframe_upper_mass['Cn_mass_0.1_10']



rh = open_datalogger_netcdf(path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/temp_rh/rh005.nc', Freq='1S', dat_nb=1)
rh = rh.replace(-9999, np.nan)
#wspd = wspd.loc['2019-09-02 18:00:00':'2019-10-01 08:00:00']
#We do a 15-min average
rh_avg15min = rh.resample('15min',label='right').mean() #from 00:00:00.00 to 00:14:59.98

wspd = open_datalogger_netcdf(path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/2dsonics/wspd.nc', Freq='1S', dat_nb=1)
wspd = wspd.replace(-9999, np.nan)
#wspd = wspd.loc['2019-09-02 18:00:00':'2019-10-01 08:00:00']
#We do a 15-min average
wspd_avg15min = wspd.resample('15min',label='right').mean() #from 00:00:00.00 to 00:14:59.98


sdir = open_datalogger_netcdf(path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/2dsonics/sdir.nc', Freq='1S', dat_nb=1)
sdir = sdir.replace(-9999, np.nan)
#sdir = sdir.loc['2019-09-02 18:00:00':'2019-10-01 08:00:00']

#We calculate the wind components for each height at 1s resolution
wind_comp_004=wind_components(wspd.wspd004,sdir.sdir004)
wind_comp_008=wind_components(wspd.wspd008,sdir.sdir008)
wind_comp_02=wind_components(wspd.wspd02,sdir.sdir02)
wind_comp_05=wind_components(wspd.wspd05,sdir.sdir05)
wind_comp_10=wind_components(wspd.wspd10,sdir.sdir10)

wind_comp = pd.concat([wind_comp_004,wind_comp_008,wind_comp_02,wind_comp_05,wind_comp_10], axis=1)
wind_comp.columns=['U_004','V_004','U_008','V_008','U_02','V_02','U_05','V_05','U_10','V_10']
del wind_comp_02, wind_comp_008, wind_comp_004, wind_comp_10, wind_comp_05
sdir_avg15min = mean_sdir(wind_comp) #We calculate 15min avg wind direction of 2 sonics

wspd_avg15min = wspd_avg15min.loc['2019-09-03 11:15:00':'2019-10-01 08:15:00']
sdir_avg15min = sdir_avg15min.loc['2019-09-03 11:15:00':'2019-10-01 08:15:00']
rh_avg15min = rh_avg15min.loc['2019-09-03 11:15:00':'2019-10-01 08:15:00']


rh_daily_cycle=rh.groupby(rh.index.hour).mean()
psd_lower_daily_cycle=psd_dataframe_lower.groupby(psd_dataframe_lower.index.hour).mean()

fig, ax1 = plt.subplots()
ax1.plot(rh_daily_cycle.index, rh_daily_cycle)
ax2 = ax1.twinx()
ax2.plot(psd_lower_daily_cycle.index, psd_lower_daily_cycle['Cn_0.19_0.24'], color='red')
#ax2.plot(psd_lower_daily_cycle.index, psd_lower_daily_cycle.iloc[:,9:12], color='red')

fig, ax1 = plt.subplots()
ax1.plot(rh.index, rh)
ax2 = ax1.twinx()
ax2.plot(psd_dataframe_lower.index, psd_dataframe_lower['Cn_0.19_0.24'], color='red')
dateFmt = md.DateFormatter('%d%b')
xlocator = md.HourLocator(byhour=[12])
hours = md.DayLocator(interval=1)  # mark every day at 00min
ax1.grid(b=True, which='major', color='k', linestyle='-')
ax1.grid(b=True, which='minor', color='grey', linestyle='--')
ax1.set_xlim(psd_dataframe_lower.index[0], psd_dataframe_lower.index[len(psd_dataframe_lower.index) - 1])
ax1.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
ax1.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
ax1.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

fig, ax1 = plt.subplots()
ax1.plot(psd_dataframe_lower.index, psd_dataframe_lower.iloc[:,9], color='red')
dateFmt = md.DateFormatter('%d%b')
xlocator = md.HourLocator(byhour=[12])
hours = md.DayLocator(interval=1)  # mark every day at 00min
ax1.grid(b=True, which='major', color='k', linestyle='-')
ax1.grid(b=True, which='minor', color='grey', linestyle='--')
ax1.set_xlim(psd_dataframe_lower.index[0], psd_dataframe_lower.index[len(psd_dataframe_lower.index) - 1])
ax1.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
ax1.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
ax1.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

def plot_correlation(dataframe_fidas1,dataframe_fidas2,name_var1,name_var2,label_varx, label_vary):
    #len_dataframe1=len(dataframe_fidas1)
    #len_dataframe2=len(dataframe_fidas2)
    #if (len_dataframe1!=len_dataframe2) & (len_dataframe1>len_dataframe2):
    #    dataframe_fidas1=dataframe_fidas1[0:len_dataframe2]
    #elif (len_dataframe1!=len_dataframe2) & (len_dataframe2>len_dataframe1):
    #    dataframe_fidas2 = dataframe_fidas2[0:len_dataframe1]
    dataframe_fidas1 = dataframe_fidas1[name_var1]
    dataframe_fidas2 = dataframe_fidas2[name_var2]
    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    #plt.scatter(sdir_mean['sdir008'], sdir_mean['sdir01'], marker='.',s=5)
    #plt.scatter(sdir_mean['sdir008'], sdir_mean['sdir02'],  marker='.',s=5)
    #plt.scatter(sdir_mean['sdir01'], sdir_mean['sdir02'],  marker='.',s=5)
    #plt.scatter(sdir_mean['sdir01'], sdir_mean['sdir03'],  marker='.',s=5)

    plt.scatter(dataframe_fidas1, dataframe_fidas2, marker='.',s=5)
    #We delete nan values because if not we can't apply linear regression
    dataframe_fidas1 = dataframe_fidas1.dropna()
    dataframe_fidas2 = dataframe_fidas2.dropna()

    model = LinearRegression().fit(np.array(dataframe_fidas1).reshape((-1, 1)),
                                   dataframe_fidas2)
    intercept = model.intercept_  # intercept
    slope = (model.coef_).item()  # slope
    corr, _ = pearsonr(dataframe_fidas1, dataframe_fidas2)
    # plot regression line
    plt.plot(dataframe_fidas1, slope * dataframe_fidas1 + intercept, color='brown', linewidth=2)

    # regression equations
    plt.text(dataframe_fidas2.min(),dataframe_fidas2.max(), 'y={:.2f}*x+{:.2f}  R={:.2f}'.format(slope, intercept, corr), color='brown', fontweight='bold',
             size=25)
    #dataframe_fidas1[0], dataframe_fidas2[-1]
    #plt.ylim(0, 360)
    #plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=32)
    plt.title('Correlation')
    plt.ylabel((label_vary),fontsize=32)
    plt.xlabel((label_varx),fontsize=32)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    #plt.tight_layout()
    fig.set_size_inches(16, 10)

plot_correlation(rh_avg15min,psd_dataframe_lower,'rh005','Cn_0.19_0.24','RH(%)', 'Cn_0.19_0.24')


#We calculate hourly averages
def psd_avg(psd_dataframe_lower, psd_dataframe_lower_mass):
    psd_lower_avg60min = psd_dataframe_lower.resample('3600s', closed='right',label='right', base=0).mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
    psd_lower_avg120min = psd_dataframe_lower.resample('7200s', closed='right',label='right', base=0).mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
    psd_lower_mass_avg60min = psd_dataframe_lower_mass.resample('3600s', closed='right',label='right', base=0).mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
    psd_lower_mass_avg120min = psd_dataframe_lower_mass.resample('7200s', closed='right',label='right', base=0).mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
    return psd_lower_avg60min, psd_lower_avg120min, psd_lower_mass_avg60min, psd_lower_mass_avg120min

psd_lower_avg60min, psd_lower_avg120min, psd_lower_mass_avg60min, psd_lower_mass_avg120min = psd_avg(psd_dataframe_lower, psd_dataframe_lower_mass)
psd_upper_avg60min, psd_upper_avg120min, psd_upper_mass_avg60min, psd_upper_mass_avg120min = psd_avg(psd_dataframe_upper, psd_dataframe_upper_mass)


#We select our day of interest
psd_dataframe_lower = psd_dataframe_lower['2019-09-07 00:15:00':'2019-09-12 00:00:00']
psd_dataframe_lower_mass = psd_dataframe_lower_mass['2019-09-07 00:15:00':'2019-09-12 00:00:00']
psd_dataframe_upper = psd_dataframe_upper['2019-09-07 00:15:00':'2019-09-12 00:00:00']
psd_dataframe_upper_mass = psd_dataframe_upper_mass['2019-09-07 00:15:00':'2019-09-12 00:00:00']

#We add a new column for z/L
psd_dataframe_lower['z_L_1m'] = z_L.L_1m.loc['2019-09-03 11:15:00':'2019-10-01 08:15:00']
psd_dataframe_lower_mass['z_L_1m'] = z_L.L_1m.loc['2019-09-03 11:15:00':'2019-10-01 08:15:00']

psd_dataframe_lower_stable = psd_dataframe_lower.iloc[np.where(psd_dataframe_lower.z_L_1m > 0)]
psd_dataframe_lower_unstable = psd_dataframe_lower.iloc[np.where(psd_dataframe_lower.z_L_1m < 0)]

psd_dataframe_lower_mass_stable = psd_dataframe_lower_mass.iloc[np.where(psd_dataframe_lower_mass.z_L_1m > 0)]
psd_dataframe_lower_mass_unstable = psd_dataframe_lower_mass.iloc[np.where(psd_dataframe_lower_mass.z_L_1m < 0)]

plt.scatter(psd_dataframe_lower_unstable.index, psd_dataframe_lower_unstable.Cn, marker='.', linestyle='-',color='red', label='Unstable')
plt.scatter(psd_dataframe_lower_stable.index, psd_dataframe_lower_stable.Cn, marker='.', linestyle='-', color='green',label='Stable')
dateFmt = md.DateFormatter('%d%b')
xlocator = md.HourLocator(byhour=[12])
hours = md.DayLocator(interval=1)  # mark every day at 00min
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.gca().set_xlim(psd_dataframe_lower.index[0], psd_dataframe_lower.index[len(psd_dataframe_lower.index) - 1])
plt.xticks(rotation=30)
plt.gca().xaxis.set_major_formatter(dateFmt)
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
plt.ylabel('Cn', fontsize=32)
plt.rc('ytick', labelsize=12)
plt.rc('xtick', labelsize=12)
plt.yticks(fontsize=16)
plt.xticks(fontsize=16)
plt.legend()


plt.figure
plt.plot(psd_dataframe_lower_mass['Ratio_tot_10'], color='red', label='PMtot/PM10')
plt.plot(psd_dataframe_lower_mass['Ratio_10_2.5'], color='green', label='PM10/PM2.5')
plt.plot(psd_dataframe_lower_mass['Ratio_1_2.5'], color='orange', label='PM1/PM2.5')


def psd_relative(psd_dataframe_lower, psd_dataframe_lower_mass):
    psd_dataframe_lower_relative = []
    for idx, i in enumerate(psd_dataframe_lower.index):
        print(i, idx)
        psd_dataframe_lower_relative.append(((psd_dataframe_lower.loc[i]).iloc[0:-1]).apply(
            lambda x: x *100/ (psd_dataframe_lower.Cn.iloc[idx])))

    psd_dataframe_lower_relative=pd.DataFrame(psd_dataframe_lower_relative)
    psd_dataframe_lower_relative['Cn']=psd_dataframe_lower.Cn

    psd_dataframe_lower_mass_relative = []
    for idx, i in enumerate(psd_dataframe_lower_mass.index):
        print(i, idx)
        psd_dataframe_lower_mass_relative.append(((psd_dataframe_lower_mass.loc[i]).iloc[0:-1]).apply(
            lambda x: x *100/ (psd_dataframe_lower_mass.Cn_mass.iloc[idx])))

    psd_dataframe_lower_mass_relative=pd.DataFrame(psd_dataframe_lower_mass_relative)
    psd_dataframe_lower_mass_relative['Cn_mass']=psd_dataframe_lower_mass.Cn_mass

    return psd_dataframe_lower_relative, psd_dataframe_lower_mass_relative

psd_lower_avg60min, psd_lower_avg120min, psd_lower_mass_avg60min, psd_lower_mass_avg120min = psd_avg(psd_dataframe_lower, psd_dataframe_lower_mass)
psd_upper_avg60min, psd_upper_avg120min, psd_upper_mass_avg60min, psd_upper_mass_avg120min = psd_avg(psd_dataframe_upper, psd_dataframe_upper_mass)

#differences between upper and lower fidas
diff_upper_lower=psd_dataframe_lower-psd_dataframe_upper
diff_upp_lower_mass=psd_dataframe_lower_mass-psd_dataframe_upper_mass
diff_avg60min, diff_avg120min, diff_mass_avg60min, diff_mass_avg120min = psd_avg(diff_upper_lower, diff_upp_lower_mass)


#Relative number and mass
psd_dataframe_lower_relative, psd_dataframe_lower_mass_relative = psd_relative(psd_dataframe_lower, psd_dataframe_lower_mass)
psd_lower_avg60min_rel, psd_lower_avg120min_rel, psd_lower_mass_avg60min_rel, psd_lower_mass_avg120min_rel = psd_avg(psd_dataframe_lower_relative, psd_dataframe_lower_mass_relative)

#We only select values above 10² particles
timestamp_nan=(psd_dataframe_lower.iloc[np.where(psd_dataframe_lower.Cn<10**2)]).index
psd_dataframe_lower.loc[timestamp_nan] = np.nan
psd_dataframe_lower_mass.loc[timestamp_nan] = np.nan

plot_total_nb_15min1h2h(psd_dataframe_upper,psd_dataframe_upper_mass, psd_upper_avg60min,psd_upper_mass_avg60min,psd_upper_avg120min,psd_upper_mass_avg120min,'15min_avg','1h_avg','2h_avg','Fidas_upper',2,True,False,path_folder, 'fidas_upper_nb_mass_15min_1h_2h_whole_campaign_log_scale')
plot_total_nb_15min1h2h(psd_dataframe_upper,psd_dataframe_upper_mass, psd_upper_avg60min,psd_upper_mass_avg60min,psd_upper_avg120min,psd_upper_mass_avg120min,'15min_avg','1h_avg','2h_avg','Fidas_upper',2,False,False,path_folder, 'fidas_upper_nb_mass_15min_1h_2h_whole_campaign_lineal_scale')

plot_total_nb_15min1h2h(psd_dataframe_lower_relative, psd_dataframe_lower_mass_relative,psd_lower_avg60min_rel,psd_lower_mass_avg60min_rel,psd_lower_avg120min_rel,psd_lower_mass_avg120min_rel,'15min_avg','1h_avg','2h_avg','Fidas_lower',2,True,True,path_folder, 'fidas_lower__relative_nb_mass_15min_1h_2h_whole_campaign_log_scale_01_27')
plot_total_nb_15min1h2h(psd_dataframe_lower_relative, psd_dataframe_lower_mass_relative,psd_lower_avg60min_rel,psd_lower_mass_avg60min_rel,psd_lower_avg120min_rel,psd_lower_mass_avg120min_rel,'15min_avg','1h_avg','2h_avg','Fidas_lower',2,False,True,path_folder, 'fidas_lower__relative_nb_mass_15min_1h_2h_whole_campaign_lineal_scale_01_27')

plot_total_nb_15min1h2h(psd_dataframe_lower_relative, psd_dataframe_lower_mass_relative,psd_lower_avg60min_rel,psd_lower_mass_avg60min_rel,psd_lower_avg120min_rel,psd_lower_mass_avg120min_rel,'15min_avg','1h_avg','2h_avg','Fidas_lower',2,True,True,path_folder, 'fidas_lower__relative_nb_mass_15min_1h_2h_10_12sept_log_scale_01_27')
plot_total_nb_15min1h2h(psd_dataframe_lower_relative, psd_dataframe_lower_mass_relative,psd_lower_avg60min_rel,psd_lower_mass_avg60min_rel,psd_lower_avg120min_rel,psd_lower_mass_avg120min_rel,'15min_avg','1h_avg','2h_avg','Fidas_lower',2,False,True,path_folder, 'fidas_lower__relative_nb_mass_15min_1h_2h_10_12sept_lineal_scale_01_27')

plot_total_nb_15min1h2h(psd_dataframe_lower_relative, psd_dataframe_lower_mass_relative,psd_lower_avg60min_rel,psd_lower_mass_avg60min_rel,psd_lower_avg120min_rel,psd_lower_mass_avg120min_rel,'15min_avg','1h_avg','2h_avg','Fidas_lower',2,True,True,path_folder, 'fidas_lower__relative_nb_mass_15min_1h_2h_7_12sept_log_scale_01_27')
plot_total_nb_15min1h2h(psd_dataframe_lower_relative, psd_dataframe_lower_mass_relative,psd_lower_avg60min_rel,psd_lower_mass_avg60min_rel,psd_lower_avg120min_rel,psd_lower_mass_avg120min_rel,'15min_avg','1h_avg','2h_avg','Fidas_lower',2,False,True,path_folder, 'fidas_lower__relative_nb_mass_15min_1h_2h_7_12sept_lineal_scale_01_27')


plot_total_nb(psd_dataframe_lower, 'Nb_conc_fidas_lower 15min avg', 2, path_folder, 'nb_conc_fidas_lower_15minavg_whole_campaign')
plot_total_nb(psd_lower_avg60min, 'Nb_conc_fidas_lower 1h avg', 2, path_folder, 'nb_conc_fidas_lower_1havg_whole_campaign')
plot_total_nb(psd_lower_avg120min, 'Nb_conc_fidas_lower 2h avg', 2, path_folder, 'nb_conc_fidas_lower_2havg_whole_campaign')

plot_total_mass(psd_dataframe_lower_mass, 'Mass_conc_fidas_lower 15min avg', 2, path_folder, 'mass_conc_fidas_lower_15minavg_whole_campaign')
plot_total_mass(psd_lower_mass_avg60min, 'Mass_conc_fidas_lower 1h avg', 2, path_folder, 'mass_conc_fidas_lower_1havg_whole_campaign')
plot_total_mass(psd_lower_mass_avg120min, 'Mass_conc_fidas_lower 2h avg', 2, path_folder, 'mass_conc_fidas_lower_2havg_whole_campaign')

plot_total_nb(psd_dataframe_lower, 'Nb_conc_fidas_lower 15min avg', 1, path_folder, 'nb_conc_fidas_lower_15minavg_6sept')
plot_total_nb(psd_lower_avg60min, 'Nb_conc_fidas_lower 1h avg', 1, path_folder, 'nb_conc_fidas_lower_1havg_6sept')
plot_total_nb(psd_lower_avg120min, 'Nb_conc_fidas_lower 2h avg', 1, path_folder, 'nb_conc_fidas_lower_2havg_6sept')

plot_total_mass(psd_dataframe_lower_mass, 'Mass_conc_fidas_lower 15min avg', 1, path_folder, 'mass_conc_fidas_lower_15minavg_6sept')
plot_total_mass(psd_lower_mass_avg60min, 'Mass_conc_fidas_lower 1h avg', 1, path_folder, 'mass_conc_fidas_lower_1havg_6sept')
plot_total_mass(psd_lower_mass_avg120min, 'Mass_conc_fidas_lower 2h avg', 1, path_folder, 'mass_conc_fidas_lower_2havg_6sept')

plot_total_nb_15min1h2h(psd_dataframe_lower, psd_lower_avg60min,'Nb_conc_fidas_lower 15min avg','Nb_conc_fidas_lower 1h avg',1, path_folder, 'test')
plot_total_nb(psd_dataframe_lower, 'Nb_conc_fidas_lower 15min avg', 1, path_folder, 'nb_conc_fidas_lower_15minavg_6sept')

plot_total_nb_15min1h2h(psd_dataframe_lower,psd_dataframe_lower_mass, psd_lower_avg60min,psd_lower_mass_avg60min,psd_lower_avg120min,psd_lower_mass_avg120min,'15min_avg','1h_avg','2h_avg','Fidas_lower',2,True,False,path_folder, 'fidas_lower_nb_mass_15min_1h_2h_whole_campaign_log_scale')
plot_total_nb_15min1h2h(psd_dataframe_lower,psd_dataframe_lower_mass, psd_lower_avg60min,psd_lower_mass_avg60min,psd_lower_avg120min,psd_lower_mass_avg120min,'15min_avg','1h_avg','2h_avg','Fidas_lower',2,False,False,path_folder, 'fidas_lower_nb_mass_15min_1h_2h_whole_campaign_lineal_scale')

plot_total_nb_15min1h2h(psd_dataframe_lower,psd_dataframe_lower_mass, psd_lower_avg60min,psd_lower_mass_avg60min,psd_lower_avg120min,psd_lower_mass_avg120min,'15min_avg','1h_avg','2h_avg','Fidas_lower',2,True,False,path_folder, 'fidas_lower_nb_mass_15min_1h_2h_4_17sept_log_scale')
plot_total_nb_15min1h2h(psd_dataframe_lower,psd_dataframe_lower_mass, psd_lower_avg60min,psd_lower_mass_avg60min,psd_lower_avg120min,psd_lower_mass_avg120min,'15min_avg','1h_avg','2h_avg','Fidas_lower',2,False,False,path_folder, 'fidas_lower_nb_mass_15min_1h_2h_4_17sept_lineal_scale')

plot_total_nb_15min1h2h(psd_dataframe_lower,psd_dataframe_lower_mass, psd_lower_avg60min,psd_lower_mass_avg60min,psd_lower_avg120min,psd_lower_mass_avg120min,'15min_avg','1h_avg','2h_avg','Fidas_lower',2,True,False,path_folder, 'fidas_lower_nb_mass_15min_1h_2h_6_8sept_log_scale')
plot_total_nb_15min1h2h(psd_dataframe_lower,psd_dataframe_lower_mass, psd_lower_avg60min,psd_lower_mass_avg60min,psd_lower_avg120min,psd_lower_mass_avg120min,'15min_avg','1h_avg','2h_avg','Fidas_lower',2,False,False,path_folder, 'fidas_lower_nb_mass_15min_1h_2h_6_8sept_lineal_scale')

plot_total_nb_15min1h2h(psd_dataframe_lower,psd_dataframe_lower_mass, psd_lower_avg60min,psd_lower_mass_avg60min,psd_lower_avg120min,psd_lower_mass_avg120min,'15min_avg','1h_avg','2h_avg','Fidas_lower',4,True,False,path_folder, 'fidas_lower_nb_mass_15min_1h_2h_17_19sept_log_scale')
plot_total_nb_15min1h2h(psd_dataframe_lower,psd_dataframe_lower_mass, psd_lower_avg60min,psd_lower_mass_avg60min,psd_lower_avg120min,psd_lower_mass_avg120min,'15min_avg','1h_avg','2h_avg','Fidas_lower',4,False,False,path_folder, 'fidas_lower_nb_mass_15min_1h_2h_17_19sept_lineal_scale')

plot_total_nb_15min1h2h(psd_dataframe_lower,psd_dataframe_lower_mass, psd_lower_avg60min,psd_lower_mass_avg60min,psd_lower_avg120min,psd_lower_mass_avg120min,'15min_avg','1h_avg','2h_avg','Fidas_lower',2,True,False,path_folder, 'fidas_lower_nb_mass_15min_1h_2h_19sept_1oct_log_scale')
plot_total_nb_15min1h2h(psd_dataframe_lower,psd_dataframe_lower_mass, psd_lower_avg60min,psd_lower_mass_avg60min,psd_lower_avg120min,psd_lower_mass_avg120min,'15min_avg','1h_avg','2h_avg','Fidas_lower',2,False,False,path_folder, 'fidas_lower_nb_mass_15min_1h_2h_19sept_1oct_lineal_scale')

plot_total_nb_15min1h2h(psd_dataframe_lower,psd_dataframe_lower_mass, psd_lower_avg60min,psd_lower_mass_avg60min,psd_lower_avg120min,psd_lower_mass_avg120min,'15min_avg','1h_avg','2h_avg','Fidas_lower',2,True,False,path_folder, 'fidas_lower_nb_mass_15min_1h_2h_7_11sept_log_scale')
plot_total_nb_15min1h2h(psd_dataframe_lower,psd_dataframe_lower_mass, psd_lower_avg60min,psd_lower_mass_avg60min,psd_lower_avg120min,psd_lower_mass_avg120min,'15min_avg','1h_avg','2h_avg','Fidas_lower',2,False,False,path_folder, 'fidas_lower_nb_mass_15min_1h_2h_7_11sept_lineal_scale')

plot_total_nb_15min1h2h(psd_dataframe_lower,psd_dataframe_lower_mass, psd_lower_avg60min,psd_lower_mass_avg60min,psd_lower_avg120min,psd_lower_mass_avg120min,'15min_avg','1h_avg','2h_avg','Fidas_lower',1,True,False,path_folder, 'fidas_lower_nb_mass_15min_1h_2h_8sept_log_scale')
plot_total_nb_15min1h2h(psd_dataframe_lower,psd_dataframe_lower_mass, psd_lower_avg60min,psd_lower_mass_avg60min,psd_lower_avg120min,psd_lower_mass_avg120min,'15min_avg','1h_avg','2h_avg','Fidas_lower',1,False,False,path_folder, 'fidas_lower_nb_mass_15min_1h_2h_8sept_lineal_scale')

plot_total_nb_15min1h2h(psd_dataframe_lower,psd_dataframe_lower_mass, psd_lower_avg60min,psd_lower_mass_avg60min,psd_lower_avg120min,psd_lower_mass_avg120min,'15min_avg','1h_avg','2h_avg','Fidas_lower',1,True,False,path_folder, 'fidas_lower_nb_mass_15min_1h_2h_12sept_log_scale')
plot_total_nb_15min1h2h(psd_dataframe_lower,psd_dataframe_lower_mass, psd_lower_avg60min,psd_lower_mass_avg60min,psd_lower_avg120min,psd_lower_mass_avg120min,'15min_avg','1h_avg','2h_avg','Fidas_lower',1,False,False,path_folder, 'fidas_lower_nb_mass_15min_1h_2h_12sept_lineal_scale')

plot_total_nb_15min1h2h(psd_dataframe_lower,psd_dataframe_lower_mass, psd_lower_avg60min,psd_lower_mass_avg60min,psd_lower_avg120min,psd_lower_mass_avg120min,'15min_avg','1h_avg','2h_avg','Fidas_lower',2,True,False,path_folder, 'fidas_lower_nb_mass_15min_1h_2h_7_12sept_log_scale')
plot_total_nb_15min1h2h(psd_dataframe_lower,psd_dataframe_lower_mass, psd_lower_avg60min,psd_lower_mass_avg60min,psd_lower_avg120min,psd_lower_mass_avg120min,'15min_avg','1h_avg','2h_avg','Fidas_lower',2,False,False,path_folder, 'fidas_lower_nb_mass_15min_1h_2h_7_12sept_lineal_scale')

plot_total_nb_15min1h2h(diff_upper_lower,diff_upp_lower_mass, diff_avg60min,diff_mass_avg60min,diff_avg120min,diff_mass_avg120min,'15min_avg','1h_avg','2h_avg','Upper-lower',2,True,False,path_folder, 'fidas_lower_nb_mass_15min_1h_2h_whole campaign_log_scale_diff')
plot_total_nb_15min1h2h(diff_upper_lower,diff_upp_lower_mass, diff_avg60min,diff_mass_avg60min,diff_avg120min,diff_mass_avg120min,'15min_avg','1h_avg','2h_avg','Upper-lower',2,False,False,path_folder, 'fidas_lower_nb_mass_15min_1h_2h_whole_campaign_lineal_scale_diff')

plot_019_031_total_nb_15min1h2h(psd_dataframe_lower, psd_dataframe_lower_mass,psd_lower_avg60min,psd_lower_mass_avg60min,psd_lower_avg120min,psd_lower_mass_avg120min, '15min_avg','1h_avg','2h_avg','Cn_0.19_0.31',' Number conc. 0.19-0.31 (cm⁻³)','Cn_mass_0.19_0.31',' Mass conc. 0.19-0.31 (μgm⁻³)','Fidas_lower', 2, False,False, path_folder, 'fidas_lower_nb_mass_019_031_15min_whole_campaign_lineal_scale')
plot_019_031_total_nb_15min1h2h(psd_dataframe_upper, psd_dataframe_upper_mass,psd_upper_avg60min,psd_upper_mass_avg60min,psd_upper_avg120min,psd_upper_mass_avg120min, '15min_avg','1h_avg','2h_avg','Cn_0.19_0.31',' Number conc. 0.19-0.31 (cm⁻³)','Cn_mass_0.19_0.31',' Mass conc. 0.19-0.31 (μgm⁻³)','Fidas_upper', 2, False,False, path_folder, 'fidas_upper_nb_mass_019_031_15min_whole_campaign_lineal_scale')



mass_01_4microns_avg60min= pd.DataFrame(psd_lower_mass_avg60min_hdf5.iloc[:,0:51].sum(axis=1), columns=['Cn_mass'])

plot_total_mass(mass_01_4microns_avg60min, 1)



fig1=plt.figure()
CS=plt.contourf(psd_dataframe_lower.index,diameters.diam_mean,np.transpose(psd_dataframe_lower.iloc[:,0:78]),cmap='jet')
cbar = fig1.colorbar(CS)

