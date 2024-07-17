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
from matplotlib import ticker, cm
import matplotlib.cm as cm
from scipy import stats
import math
from metpy.units import units
import metpy.calc
import time
from datetime import timedelta
from numpy.ma import masked_array
from matplotlib.collections import LineCollection

############## SELECT TYPE OF PLOT ################################
########################################################################################################
def type_plot(x):
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    if x == 1:
        hours = md.HourLocator(interval=2) #interval=2 means mark every two hours at 00min
        dateFmt = md.DateFormatter('%H:%M')
        xlocator = md.HourLocator(interval=1) #interval=1 means mark every hour

    if x == 2:
        hours = md.DayLocator(interval=1) #mark every day at 00min
        dateFmt = md.DateFormatter('%d%b')
        xlocator = md.HourLocator(byhour=[12]) #Limits the datetimes to those whose hours are equal to 12

    if x == 3:
        hours = md.MinuteLocator(interval=30)
        #dateFmt = md.DateFormatter('%d%b %H:%M')
        dateFmt = md.DateFormatter('%H:%M')
        xlocator = md.MinuteLocator(byminute=[0, 15, 30, 45], interval=1)

    if x == 4:
        hours = md.HourLocator(interval=2)
        dateFmt = md.DateFormatter('%d/%m %H:%M')
        xlocator = md.HourLocator(interval=4)


    return hours, dateFmt, xlocator
############################################################################################################

def plot_total_nb_15min_for_fluxes(dataframe_15min, dataframe_15min_mass,diameters,type_mean_diam,lab_15min,title, x,yaxis_log,rel_conc, path_folder, name_png):
    """This function allows to create a plot of the PSD during a time series"""
    # dataframe_15min, dataframe_1h and dataframe_2h must contain a column called "Cn" which is the total amount of particles (cm⁻3) in the whole range
    # dataframe_15min_mass, dataframe_1h_mass and dataframe_2h_mass must contain a column called "Cn_mass" which is the total amount of mass (microgr/m3) in the whole range
    # lab_15min, lab_1h, lab_2h : labels of the lines plotted in the figures
    # Title of the whole plot: example -> Fidas1 or Fidas2
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    #diameters is a dataframe containing 3 columns called "diam_min", "diam_mean" and "diam_max"
    #type_mean_diam=='mean' or type_mean_diam=='log_mean'
    #If we choose mean this means we use the intermediate value between the two ends of each size interval
    #if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    # yaxis_log == True or ==False
    # rel_conc == True or ==False
    # type_mean_diam=='mean' or type_mean_diam=='log_mean'
    hours, dateFmt, xlocator = type_plot(x)

    #yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
    #rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes
    mean_log_diam = (diameters.diam_max - diameters.diam_min) / (np.log(diameters.diam_max) - np.log(diameters.diam_min))
    if type_mean_diam=='log_mean':
        diameters.diam_mean=mean_log_diam

    last_col=dataframe_15min.shape[1]-1

    fig, ((ax1, ax3)) = plt.subplots(nrows=2, ncols=1, sharex='col', sharey=False,gridspec_kw={'hspace': 0.2, 'wspace':0.3})
    #Subplot total number particles
    ax1.plot(dataframe_15min.index,
             dataframe_15min['Cn'], label=lab_15min,color='black')
    ax1.scatter(dataframe_15min.index,
             dataframe_15min['Cn'], color='black')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    ax1.set_ylabel(' F_c flux (# m⁻²s⁻¹)',fontsize=18)
    #ax1.set_ylabel(' Number conc. 0.20-17.78µm (# m⁻³)',fontsize=18)
    #ax1.set_yscale('log')
    #ax1.set_ylim(bottom=10, top = 10**9)
    ax1.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    #ax1.yaxis.set_minor_locator(AutoMinorLocator())
    #n = np.linspace(1, 8, 8)
    #levels=np.power(10,n)
    ax2 = ax1.twinx()
    CS = ax2.contourf(dataframe_15min.index, diameters.diam_mean, np.transpose(dataframe_15min.iloc[:, 0:last_col]),cmap='Accent', alpha=0.5)
    if yaxis_log == True:
        ax2.set_yscale('log')
    p2 = ax2.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0]+0.025, 0.884, p2[2] - p2[0]-0.025, 0.018])
    cbar=plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out',length=2,pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% F_c flux 0.2-19.1µm (% # m⁻²s⁻¹ µm)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('F_c flux 0.2-19.1µm (# m⁻²s⁻¹ µm)', fontsize=13, labelpad=-10, y=0.8)
        #cbar.set_label('Number conc. 0.39-42µm (# m⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    ax2.set_ylabel('$d_P (µm)$',fontsize=18)
    leg1=ax1.legend(frameon=False,fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    #ax2.add_artist(leg1)
    #leg1.remove()
    ax1.set_xlim(dataframe_15min.index[0], dataframe_15min.index[len(dataframe_15min.index)-1])
    #ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker


    #Subplot mass concent 15min
    ax3.plot(dataframe_15min_mass.index,
             dataframe_15min_mass['Cn_mass'], label=lab_15min,color='black')
    ax3.scatter(dataframe_15min_mass.index,
             dataframe_15min_mass['Cn_mass'], color='black')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    ax3.set_ylabel(' F_c flux.(μgm⁻²s⁻¹)',fontsize=18)
    #ax3.set_yscale('log')
    #ax3.set_ylim(bottom=10**-4, top = 7*10**5)
    ax3.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    #ax1.yaxis.set_minor_locator(AutoMinorLocator())
    #n = np.linspace(-4, 5, 10)
    #levels=np.power(10,n)
    ax4 = ax3.twinx()
    CS = ax4.contourf(dataframe_15min_mass.index, diameters.diam_mean, np.transpose(dataframe_15min_mass.iloc[:, 0:last_col]),cmap='Accent', alpha=0.5)
    if yaxis_log == True:
        ax4.set_yscale('log')
    p2 = ax4.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.465, p2[2] - p2[0], 0.018])
    cbar=plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out',length=2,pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% F_c flux. 0.2-19.1µm (% μgm⁻²s⁻¹ µm)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('F_c flux 0.2-19.1µm (μgm⁻²s⁻¹ µm)', fontsize=13, labelpad=-10, y=0.8)
        #cbar.set_label('Mass conc. 0.39-42µm (μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    ax4.set_ylabel('$d_P (µm)$',fontsize=18)
    leg1=ax3.legend(frameon=False,fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax3.set_xlim(dataframe_15min_mass.index[0], dataframe_15min_mass.index[len(dataframe_15min_mass.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    if x==2:
        for index, label in enumerate(ax3.xaxis.get_ticklabels()):
            if index % 2 != 0:
                label.set_visible(False)
    #ax3.tick_params(axis='x',rotation=30)
    fig.set_size_inches(20, 10)
    #fig.text(0.08, 0.5, ' Number conc. 0.20-17.78µm (# m⁻³)',fontsize=18,va='center', rotation='vertical',weight='bold')
    #fig.text(0.52, 0.5, ' Mass conc. 0.20-17.78µm (μgm⁻³)',fontsize=18, va='center', rotation='vertical',weight='bold')
    fig.suptitle(title,fontsize=25, weight='bold')
    fig.savefig(path_folder + name_png)

def plot_total_nb_15min(dataframe_15min, dataframe_15min_mass,diameters,type_mean_diam,lab_15min,title, x,yaxis_log,rel_conc, path_folder, name_png):
    """This function allows to create a plot of the PSD during a time series"""
    # dataframe_15min, dataframe_1h and dataframe_2h must contain a column called "Cn" which is the total amount of particles (cm⁻3) in the whole range
    # dataframe_15min_mass, dataframe_1h_mass and dataframe_2h_mass must contain a column called "Cn_mass" which is the total amount of mass (microgr/m3) in the whole range
    # lab_15min, lab_1h, lab_2h : labels of the lines plotted in the figures
    # Title of the whole plot: example -> Fidas1 or Fidas2
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    #diameters is a dataframe containing 3 columns called "diam_min", "diam_mean" and "diam_max"
    #type_mean_diam=='mean' or type_mean_diam=='log_mean'
    #If we choose mean this means we use the intermediate value between the two ends of each size interval
    #if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    # yaxis_log == True or ==False
    # rel_conc == True or ==False
    # type_mean_diam=='mean' or type_mean_diam=='log_mean'
    hours, dateFmt, xlocator = type_plot(x)

    #yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
    #rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes
    mean_log_diam = (diameters.diam_max - diameters.diam_min) / (np.log(diameters.diam_max) - np.log(diameters.diam_min))
    if type_mean_diam=='log_mean':
        diameters.diam_mean=mean_log_diam

    last_col=dataframe_15min.shape[1]-1

    fig, ((ax1, ax3)) = plt.subplots(nrows=2, ncols=1, sharex='col', sharey=False,gridspec_kw={'hspace': 0.2, 'wspace':0.3})
    #Subplot total number particles
    ax1.plot(dataframe_15min.index,
             dataframe_15min['Cn'], label=lab_15min,color='black')
    #ax1.scatter(dataframe_15min.index,
             #dataframe_15min['Cn'], color='black')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    ax1.set_ylabel(' Number conc.(# m⁻³)',fontsize=18)
    #ax1.set_ylabel(' Number conc. 0.20-17.78µm (# m⁻³)',fontsize=18)
    if yaxis_log == True:
        ax1.set_yscale('log')
    #ax1.set_ylim(bottom=10, top = 10**9)
    ax1.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    #ax1.yaxis.set_minor_locator(AutoMinorLocator())
    #n = np.linspace(1, 8, 8)
    #levels=np.power(10,n)
    ax2 = ax1.twinx()
    CS = ax2.contourf(dataframe_15min.index, diameters.diam_mean, np.transpose(dataframe_15min.iloc[:, 0:last_col]),
                      locator=ticker.LogLocator(),cmap='jet', alpha=0.5)
    if yaxis_log == True:
        ax2.set_yscale('log')
    p2 = ax2.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.884, p2[2] - p2[0], 0.018])
    cbar=plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out',length=2,pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% Number conc. 0.2-19.1µm (% # m⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('Number conc. 0.2-19.1µm (# m⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
        #cbar.set_label('Number conc. 0.39-42µm (# m⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    ax2.set_ylabel('$d_P (µm)$',fontsize=18)
    leg1=ax1.legend(frameon=False,fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    #ax2.add_artist(leg1)
    #leg1.remove()
    ax1.set_xlim(dataframe_15min.index[0], dataframe_15min.index[len(dataframe_15min.index)-1])
    #ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker


    #Subplot mass concent 15min
    ax3.plot(dataframe_15min_mass.index,
             dataframe_15min_mass['Cn_mass'], label=lab_15min,color='black')
    #ax3.scatter(dataframe_15min_mass.index,
             #dataframe_15min_mass['Cn_mass'], color='black')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    ax3.set_ylabel(' Mass conc.(μgm⁻³)',fontsize=18)
    if yaxis_log == True:
        ax3.set_yscale('log')
    #ax3.set_ylim(bottom=10**-4, top = 7*10**5)
    ax3.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    #ax1.yaxis.set_minor_locator(AutoMinorLocator())
    #n = np.linspace(-4, 5, 10)
    #levels=np.power(10,n)
    ax4 = ax3.twinx()
    CS = ax4.contourf(dataframe_15min_mass.index, diameters.diam_mean, np.transpose(dataframe_15min_mass.iloc[:, 0:last_col]),
                      locator=ticker.LogLocator(),cmap='jet', alpha=0.5)
    if yaxis_log == True:
        ax4.set_yscale('log')
    p2 = ax4.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.465, p2[2] - p2[0], 0.018])
    cbar=plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out',length=2,pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% Mass conc. 0.2-19.1µm (% μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('Mass conc. 0.2-19.1µm (μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
        #cbar.set_label('Mass conc. 0.39-42µm (μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    ax4.set_ylabel('$d_P (µm)$',fontsize=18)
    leg1=ax3.legend(frameon=False,fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax3.set_xlim(dataframe_15min_mass.index[0], dataframe_15min_mass.index[len(dataframe_15min_mass.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    if x==2:
        for index, label in enumerate(ax3.xaxis.get_ticklabels()):
            if index % 2 != 0:
                label.set_visible(False)
    #ax3.tick_params(axis='x',rotation=30)
    fig.set_size_inches(20, 10)
    #fig.text(0.08, 0.5, ' Number conc. 0.20-17.78µm (# m⁻³)',fontsize=18,va='center', rotation='vertical',weight='bold')
    #fig.text(0.52, 0.5, ' Mass conc. 0.20-17.78µm (μgm⁻³)',fontsize=18, va='center', rotation='vertical',weight='bold')
    fig.suptitle(title,fontsize=25, weight='bold')
    fig.savefig(path_folder + name_png)


def plot_total_nb_15min1h2h(dataframe_15min, dataframe_15min_mass, dataframe_1h,dataframe_1h_mass,dataframe_2h, dataframe_2h_mass,diameters,type_mean_diam,lab_15min,lab_1h,lab_2h,title, x,yaxis_log,rel_conc, path_folder, name_png):
    """This function allows to create a plot of the PSD during a time series"""
    # dataframe_15min, dataframe_1h and dataframe_2h must contain a column called "Cn" which is the total amount of particles (cm⁻3) in the whole range
    # dataframe_15min_mass, dataframe_1h_mass and dataframe_2h_mass must contain a column called "Cn_mass" which is the total amount of mass (microgr/m3) in the whole range
    # lab_15min, lab_1h, lab_2h : labels of the lines plotted in the figures
    # Title of the whole plot: example -> Fidas1 or Fidas2
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    #diameters is a dataframe containing 3 columns called "diam_min", "diam_mean" and "diam_max"
    #type_mean_diam=='mean' or type_mean_diam=='log_mean'
    #If we choose mean this means we use the intermediate value between the two ends of each size interval
    #if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    # yaxis_log == True or ==False
    # rel_conc == True or ==False
    # type_mean_diam=='mean' or type_mean_diam=='log_mean'
    hours, dateFmt, xlocator = type_plot(x)

    #yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
    #rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes
    mean_log_diam = (diameters.diam_max - diameters.diam_min) / (np.log(diameters.diam_max) - np.log(diameters.diam_min))
    if type_mean_diam=='log_mean':
        diameters.diam_mean=mean_log_diam

    last_col=dataframe_15min.shape[1]-1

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
    CS = ax2.contourf(dataframe_15min.index, diameters.diam_mean, np.transpose(dataframe_15min.iloc[:, 0:last_col]),
                      cmap='jet', alpha=0.5)
    if yaxis_log == True:
        ax2.set_yscale('log')
    p2 = ax2.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.884, p2[2] - p2[0], 0.015])
    cbar=plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out',length=2,pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% Number conc. 0.20-17.78µm (% # m⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('Number conc. 0.20-17.78µm (# m⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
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
    CS = ax4.contourf(dataframe_15min_mass.index, diameters.diam_mean, np.transpose(dataframe_15min_mass.iloc[:, 0:last_col]),
                      cmap='jet', alpha=0.5)
    if yaxis_log == True:
        ax4.set_yscale('log')
    p2 = ax4.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.884, p2[2] - p2[0], 0.015])
    cbar=plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out',length=2,pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% Mass conc. 0.20-17.78µm (% μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('Mass conc. 0.20-17.78µm (μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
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
    CS = ax6.contourf(dataframe_1h.index, diameters.diam_mean, np.transpose(dataframe_1h.iloc[:, 0:last_col]),
                      cmap='jet', alpha=0.5)
    if yaxis_log == True:
        ax6.set_yscale('log')
    p2 = ax6.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.611, p2[2] - p2[0], 0.015])
    cbar=plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out',length=2,pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% Number conc. 0.20-17.78µm (% # m⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('Number conc. 0.20-17.78µm (# m⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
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
    CS = ax8.contourf(dataframe_1h_mass.index, diameters.diam_mean, np.transpose(dataframe_1h_mass.iloc[:, 0:last_col]),
                      cmap='jet', alpha=0.5)
    if yaxis_log == True:
        ax8.set_yscale('log')
    p2 = ax8.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.611, p2[2] - p2[0], 0.015])
    cbar=plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out',length=2,pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% Mass conc. 0.20-17.78µm (% μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('Mass conc. 0.20-17.78µm (μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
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
    CS = ax10.contourf(dataframe_2h.index, diameters.diam_mean, np.transpose(dataframe_2h.iloc[:, 0:last_col]),
                      cmap='jet', alpha=0.5)
    if yaxis_log == True:
        ax10.set_yscale('log')
    p2 = ax9.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.34, p2[2] - p2[0], 0.015])
    cbar=plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out',length=2,pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% Number conc. 0.20-17.78µm (% # m⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('Number conc. 0.20-17.78µm (# m⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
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
    CS = ax12.contourf(dataframe_2h_mass.index, diameters.diam_mean, np.transpose(dataframe_2h_mass.iloc[:, 0:last_col]),
                      cmap='jet', alpha=0.5)
    if yaxis_log == True:
        ax12.set_yscale('log')
    p2 = ax11.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.34, p2[2] - p2[0], 0.015])
    cbar=plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out',length=2,pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% Mass conc. 0.20-17.78µm (% μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('Mass conc. 0.20-17.78µm (μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    ax12.set_ylabel('$d_P (µm)$',fontsize=18)
    leg1=ax11.legend(frameon=False,fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax11.set_xlim(dataframe_2h_mass.index[0], dataframe_2h_mass.index[len(dataframe_2h_mass.index)-1])
    ax11.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax11.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax11.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    ax11.tick_params(axis='x',rotation=30)
    fig.set_size_inches(20, 10)
    fig.text(0.08, 0.5, ' Number conc. 0.20-17.78µm (# m⁻³)',fontsize=18,va='center', rotation='vertical',weight='bold')
    fig.text(0.52, 0.5, ' Mass conc. 0.20-17.78µm (μgm⁻³)',fontsize=18, va='center', rotation='vertical',weight='bold')
    fig.suptitle(title,fontsize=30, weight='bold')
    fig.savefig(path_folder + name_png)

def plot_PSD_together_upper_lower(diameters, psd_upper_above_threshold_avg_dlogd, psd_lower_above_threshold_avg_dlogd,psd_upper_above_threshold_avg_dlogd_norm, psd_lower_above_threshold_avg_dlogd_norm,psd_upper_mass_above_threshold_avg_dlogd, psd_lower_mass_above_threshold_avg_dlogd,psd_upper_mass_above_threshold_avg_dlogd_norm, psd_lower_mass_above_threshold_avg_dlogd_norm, path_folder, name):

    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,gridspec_kw={'hspace': 0.07})

    # Subplot particles
    ax1.plot(diameters.diam_mean,psd_upper_above_threshold_avg_dlogd, '.-', markersize=4, label= 'Mean upper fidas', color='red')
    ax1.plot(diameters.diam_mean,psd_upper_above_threshold_median_dlogd, '.-', markersize=4, label='Median upper fidas', color='green')
    ax1.plot(diameters.diam_mean,psd_upper_above_threshold_p10_dlogd, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    ax1.plot(diameters.diam_mean,psd_upper_above_threshold_p90_dlogd, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    ax1.plot(diameters.diam_mean, psd_lower_above_threshold_avg_dlogd, '*--', markersize=4, label='Mean lower fidas',color='darkred')
    ax1.plot(diameters.diam_mean, psd_lower_above_threshold_median_dlogd, '*--', markersize=4,label='Median lower fidas', color='darkgreen')
    ax1.plot(diameters.diam_mean, psd_lower_above_threshold_p10_dlogd, '*--', markersize=4,label='Percentile 10 lower fidas', color='darkblue')
    ax1.plot(diameters.diam_mean, psd_lower_above_threshold_p90_dlogd, '*--', markersize=4,label='Percentile 90 lower fidas', color='violet')

    #plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax1.set_ylabel('dN/dlogd (m⁻³)', fontsize=18)
    #ax1.set_ylim(bottom=1* pow(10, 3), top=4* pow(10, 8))
    #ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=16)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')

    # Subplot particles
    ax2.plot(diameters.diam_mean,psd_upper_above_threshold_avg_dlogd_norm, '.-', markersize=4, label= 'Mean upper fidas', color='red')
    ax2.plot(diameters.diam_mean,psd_upper_above_threshold_median_dlogd_norm, '.-', markersize=4, label='Median upper fidas', color='green')
    ax2.plot(diameters.diam_mean,psd_upper_above_threshold_p10_dlogd_norm, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    ax2.plot(diameters.diam_mean,psd_upper_above_threshold_p90_dlogd_norm, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    ax2.plot(diameters.diam_mean, psd_lower_above_threshold_avg_dlogd_norm, '*--', markersize=4, label='Mean lower fidas',color='darkred')
    ax2.plot(diameters.diam_mean, psd_lower_above_threshold_median_dlogd_norm, '*--', markersize=4,label='Median lower fidas', color='darkgreen')
    ax2.plot(diameters.diam_mean, psd_lower_above_threshold_p10_dlogd_norm, '*--', markersize=4,label='Percentile 10 lower fidas', color='darkblue')
    ax2.plot(diameters.diam_mean, psd_lower_above_threshold_p90_dlogd_norm, '*--', markersize=4,label='Percentile 90 lower fidas', color='violet')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax2.set_ylabel('Norm. dN/dlogd', fontsize=18)
    #ax2.set_ylim(bottom=1* pow(10, -5),top=0.2)
    # ax1.set_ylim(bottom=0, top = 13)
    #ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=16)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xscale('log')
    ax2.set_yscale('log')

    # Subplot mass
    ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_avg_dlogd, '.-', markersize=4, label= 'Mean upper fidas', color='red')
    ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_median_dlogd, '.-', markersize=4, label='Median upper fidas', color='green')
    ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_p10_dlogd, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_p90_dlogd, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_avg_dlogd, '*--', markersize=4, label='Mean lower fidas',color='darkred')
    ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_median_dlogd, '*--', markersize=4,label='Median lower fidas', color='darkgreen')
    ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p10_dlogd, '*--', markersize=4,label='Percentile 10 lower fidas', color='darkblue')
    ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p90_dlogd, '*--', markersize=4,label='Percentile 90 lower fidas', color='violet')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax3.set_ylabel('dM/dlogd (μgm⁻³)', fontsize=18)
    #ax3.set_ylim(bottom=1* pow(10, -2), top=50* pow(10, 3))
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
    ax4.plot(diameters.diam_mean, psd_upper_mass_above_threshold_avg_dlogd_norm, '.-', markersize=4,
             label='F_diffusive_with_correction_heavy_part', color='red')
    ax4.plot(diameters.diam_mean, psd_upper_mass_above_threshold_median_dlogd_norm, '.-', markersize=4,
             label='Median fidas 1', color='green')
    ax4.plot(diameters.diam_mean, psd_upper_mass_above_threshold_p10_dlogd_norm, '.-', markersize=4,
             label='Percentile 10 fidas 1', color='blue')
    ax4.plot(diameters.diam_mean, psd_upper_mass_above_threshold_p90_dlogd_norm, '.-', markersize=4,
             label='Percentile 90 fidas 1', color='purple')

    ax4.plot(diameters.diam_mean, psd_lower_mass_above_threshold_avg_dlogd_norm, '*--', markersize=4, label='F_diffusive_without_correction_heavy_part', color='darkred')
    ax4.plot(diameters.diam_mean, psd_lower_mass_above_threshold_median_dlogd_norm, '*--', markersize=4,
             label='Median fidas 2', color='darkgreen')
    ax4.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p10_dlogd_norm, '*--', markersize=4,
             label='Percentile 10 fidas 2', color='darkblue')
    ax4.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p90_dlogd_norm, '*--', markersize=4,
             label='Percentile 90 fidas 2', color='violet')

    # plt.ylim(-20, 40) #the maximum is around 27m/s
    ax4.legend(framealpha=1, frameon=True, fontsize=13, markerscale=2, loc='best')
    ax4.set_ylabel('Norm. dM/dlogd', fontsize=18)
    #ax4.set_ylim(bottom=0.5* pow(10, -6), top=9* pow(10, -2))
    # ax1.set_ylim(bottom=0, top = 13)
    ax4.set_xlabel('Mean diameter (µm)', fontsize=18)
    plt.rc('ytick', labelsize=16)
    ax4.grid(b=True, which='major', color='k', linestyle='-')
    ax4.grid(b=True, which='minor', color='grey', linestyle='--')
    ax4.yaxis.set_minor_locator(AutoMinorLocator())
    ax4.set_xscale('log')
    ax4.set_yscale('log')
    ax4.tick_params(axis='x', labelsize=16)
    fig2.set_size_inches(16, 10)
    fig2.savefig(path_folder + name)


def plot_PSD_together_dust_fluxes(title,dust_fluxes_above_threshold_avg_dlogd,dust_fluxes_above_threshold_median_dlogd,dust_fluxes_above_threshold_p10_dlogd,dust_fluxes_above_threshold_p90_dlogd,dust_fluxes_above_threshold_avg_dlogd_norm,dust_fluxes_above_threshold_median_dlogd_norm,dust_fluxes_above_threshold_p10_dlogd_norm,dust_fluxes_above_threshold_p90_dlogd_norm,dust_fluxes_mass_above_threshold_avg_dlogd,dust_fluxes_mass_above_threshold_median_dlogd,dust_fluxes_mass_above_threshold_p10_dlogd,dust_fluxes_mass_above_threshold_p90_dlogd,dust_fluxes_mass_above_threshold_avg_dlogd_norm,dust_fluxes_mass_above_threshold_median_dlogd_norm,dust_fluxes_mass_above_threshold_p10_dlogd_norm,dust_fluxes_mass_above_threshold_p90_dlogd_norm,diameters,path_folder,name):

    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,gridspec_kw={'hspace': 0.07})

    # Subplot particles
    ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd, '.-', markersize=4, label= 'Mean PSD of vertical dust flux', color='red')
    ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_median_dlogd, '.-', markersize=4, label='Median PSD of vertical dust flux', color='green')
    ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_p10_dlogd, '.-', markersize=4, label= 'Percentile 10 PSD of vertical dust flux', color='blue')
    ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_p90_dlogd, '.-', markersize=4, label= 'Percentile 90 PSD of vertical dust flux', color='purple')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax1.set_ylabel('dN/dlogd', fontsize=16)
    # ax1.set_ylim(bottom=0, top = 13)
    #ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')

    # Subplot particles
    ax2.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd_norm, '.-', markersize=4, label= 'Mean PSD of vertical dust flux', color='red')
    ax2.plot(diameters.diam_mean,dust_fluxes_above_threshold_median_dlogd_norm, '.-', markersize=4, label='Median PSD of vertical dust flux', color='green')
    ax2.plot(diameters.diam_mean,dust_fluxes_above_threshold_p10_dlogd_norm, '.-', markersize=4, label= 'Percentile 10 PSD of vertical dust flux', color='blue')
    ax2.plot(diameters.diam_mean,dust_fluxes_above_threshold_p90_dlogd_norm, '.-', markersize=4, label= 'Percentile 90 PSD of vertical dust flux', color='purple')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax2.set_ylabel('Norm. dN/dlogd', fontsize=16)
    # ax1.set_ylim(bottom=0, top = 13)
    #ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xscale('log')
    ax2.set_yscale('log')

    # Subplot mass
    ax3.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_avg_dlogd, '.-', markersize=4, label= 'Mean PSD of vertical dust flux', color='red')
    ax3.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_median_dlogd, '.-', markersize=4, label='Median PSD of vertical dust flux', color='green')
    ax3.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_p10_dlogd, '.-', markersize=4, label= 'Percentile 10 PSD of vertical dust flux', color='blue')
    ax3.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_p90_dlogd, '.-', markersize=4, label= 'Percentile 90 PSD of vertical dust flux', color='purple')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax3.set_ylabel('dM/dlogd', fontsize=16)
    # ax1.set_ylim(bottom=0, top = 13)
    ax3.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.set_xscale('log')
    ax3.set_yscale('log')

    # Subplot mass
    ax4.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_avg_dlogd_norm, '.-', markersize=4, label= 'Mean PSD', color='red')
    ax4.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_median_dlogd_norm, '.-', markersize=4, label='Median PSD', color='green')
    ax4.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_p10_dlogd_norm, '.-', markersize=4, label= 'Percentile 10 PSD', color='blue')
    ax4.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_p90_dlogd_norm, '.-', markersize=4, label= 'Percentile 90 PSD', color='purple')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    ax4.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax4.set_ylabel('Norm. dM/dlogd', fontsize=16)
    # ax1.set_ylim(bottom=0, top = 13)
    ax4.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax4.grid(b=True, which='major', color='k', linestyle='-')
    ax4.grid(b=True, which='minor', color='grey', linestyle='--')
    ax4.yaxis.set_minor_locator(AutoMinorLocator())
    ax4.set_xscale('log')
    ax4.set_yscale('log')

    #name = '/PSD_dust_fluxes.png'
    fig2.suptitle(title, fontsize=16)
    fig2.set_size_inches(16, 10)
    fig2.savefig(path_folder + name)


def plot_mean_PSD_ustar_int(lab_var,DN_kok,diam_kok,F_diffusive_nb_u_star_avg_dlogd_norm_lim_all,psd_dataframe_lower_u_star_avg_dlogd_norm_lim,psd_dataframe_upper_u_star_avg_dlogd_norm_lim,labels_intervals,diameters,logar_scale,path_folder,name):
    fig = plt.figure()
    spec = plt.GridSpec(ncols=6, nrows=2)  # 6 columns evenly divides both 2 & 3
    all_axes = []
    ax1 = fig.add_subplot(spec[0, 0:2])  # row 0 with axes spanning 2 cols on evens
    ax2 = fig.add_subplot(spec[0, 2:4])
    ax3 = fig.add_subplot(spec[0, 4:])
    ax4 = fig.add_subplot(spec[1, 1:3])  # row 0 with axes spanning 2 cols on odds
    ax5 = fig.add_subplot(spec[1, 3:5])
    all_axes=[ax1]+[ax2]+[ax3]+[ax4]+[ax5]
    if lab_var == 'Norm. dN/dlogd':
        ymax = 0.65
        ymin=5*10**-4
    elif lab_var == 'Norm. dM/dlogd':
        ymax = 1.1
        ymin=8*10**-4

    # Top subplots
    for i in range(0, 5):
        ax = all_axes[i]
        ax.plot(diam_kok, DN_kok, '.-', markersize=1,
                       label='Kok')
        ax.plot(diameters.diam_mean, F_diffusive_nb_u_star_avg_dlogd_norm_lim_all.loc[i+4, :], '.-', markersize=4,
                       label='F_diffusive_all')
        ax.plot(diameters.diam_mean, psd_dataframe_lower_u_star_avg_dlogd_norm_lim.loc[i+4, :], '.-', markersize=4,
                       label='Lower fidas')
        ax.plot(diameters.diam_mean, psd_dataframe_upper_u_star_avg_dlogd_norm_lim.loc[i+4, :], '.-', markersize=4,
                       label='upper fidas')

        # plt.ylim(-20, 40) #the maximum is around 27m/s
        # ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
        if i==0 or i==3:
            ax.set_ylabel(lab_var, fontsize=16)
        ax.set_ylim(bottom=ymin, top = ymax)
        # ax1.set_xlabel('Mean diameter', fontsize=16)
        plt.rc('ytick', labelsize=13)
        ax.grid(b=True, which='major', color='k', linestyle='-')
        ax.grid(b=True, which='minor', color='grey', linestyle='--')
        ax.yaxis.set_minor_locator(AutoMinorLocator())
        if logar_scale==True:
            ax.set_xscale('log')
            ax.set_yscale('log')
        ax.legend()
        ax.set_title(labels_intervals[i], fontsize=20)

    #name = '/PSD_dust_fluxes.png'
    fig.set_size_inches(16, 10)
    fig.savefig(path_folder + name)


def plot_specific_PSD(title,dust_fluxes_above_threshold_avg_dlogd,dust_fluxes_above_threshold_avg_dlogd_norm,dust_fluxes_mass_above_threshold_avg_dlogd,dust_fluxes_mass_above_threshold_avg_dlogd_norm,diameters,path_folder,name):

    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,gridspec_kw={'hspace': 0.07})

    # Subplot particles
    for i in dust_fluxes_above_threshold_avg_dlogd.index:
        ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd.loc[i][0:], '.-', markersize=4, label= i)
        # plt.ylim(-20, 40) #the maximum is around 27m/s
        #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
        ax1.set_ylabel('dN/dlogd', fontsize=16)
        # ax1.set_ylim(bottom=0, top = 13)
        #ax1.set_xlabel('Mean diameter', fontsize=16)
        plt.rc('ytick', labelsize=13)
        ax1.grid(b=True, which='major', color='k', linestyle='-')
        ax1.grid(b=True, which='minor', color='grey', linestyle='--')
        ax1.yaxis.set_minor_locator(AutoMinorLocator())
        ax1.set_xscale('log')
        ax1.set_yscale('log')

    # Subplot particles
    for i in dust_fluxes_above_threshold_avg_dlogd.index:
        ax2.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd_norm.loc[i][0:], '.-', markersize=4, label= i)
        # plt.ylim(-20, 40) #the maximum is around 27m/s
        #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
        ax2.set_ylabel('Norm. dN/dlogd', fontsize=16)

        # ax1.set_ylim(bottom=0, top = 13)
        #ax1.set_xlabel('Mean diameter', fontsize=16)
        plt.rc('ytick', labelsize=13)
        ax2.grid(b=True, which='major', color='k', linestyle='-')
        ax2.grid(b=True, which='minor', color='grey', linestyle='--')
        ax2.yaxis.set_minor_locator(AutoMinorLocator())
        ax2.set_xscale('log')
        #ax2.set_yscale('log')

    # Subplot mass
    for i in dust_fluxes_above_threshold_avg_dlogd.index:
        ax3.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_avg_dlogd.loc[i][0:], '.-', markersize=4, label= i)
        # plt.ylim(-20, 40) #the maximum is around 27m/s
        #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
        ax3.set_ylabel('dM/dlogd', fontsize=16)
        # ax1.set_ylim(bottom=0, top = 13)
        ax3.set_xlabel('Mean diameter', fontsize=16)
        plt.rc('ytick', labelsize=13)
        ax3.grid(b=True, which='major', color='k', linestyle='-')
        ax3.grid(b=True, which='minor', color='grey', linestyle='--')
        ax3.yaxis.set_minor_locator(AutoMinorLocator())
        ax3.set_xscale('log')
        ax3.set_yscale('log')

    # Subplot mass
    for i in dust_fluxes_above_threshold_avg_dlogd.index:
        ax4.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_avg_dlogd_norm.loc[i][0:], '.-', markersize=4, label= i)
        # plt.ylim(-20, 40) #the maximum is around 27m/s
        ax4.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='upper left')
        ax4.set_ylabel('Norm. dM/dlogd', fontsize=16)
        # ax1.set_ylim(bottom=0, top = 13)
        ax4.set_xlabel('Mean diameter', fontsize=16)
        plt.rc('ytick', labelsize=13)
        ax4.grid(b=True, which='major', color='k', linestyle='-')
        ax4.grid(b=True, which='minor', color='grey', linestyle='--')
        ax4.yaxis.set_minor_locator(AutoMinorLocator())
        ax4.set_xscale('log')
        #ax4.set_yscale('log')

    #name = '/PSD_dust_fluxes.png'
    fig2.suptitle(title, fontsize=16)
    fig2.set_size_inches(16, 10)
    fig2.savefig(path_folder + name)



def plot_mean_PSD_per_interval_u_star_per_wind_sector(title,dust_fluxes_above_threshold_avg_dlogd,dust_fluxes_above_threshold_avg_dlogd_norm,dust_fluxes_mass_above_threshold_avg_dlogd,dust_fluxes_mass_above_threshold_avg_dlogd_norm,diameters,labels_intervals,path_folder,name):

    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,gridspec_kw={'hspace': 0.07})
    colors_lab=['purple','blue','cyan','green','yellow','orange','red','brown','grey']
    # Subplot particles
    for i in range(dust_fluxes_above_threshold_avg_dlogd.shape[0]):
        ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd.iloc[i,:], '.-', markersize=4, color=colors_lab[i])

    # plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax1.set_ylabel('dN/dlogd (# m⁻³)', fontsize=16)
    # ax1.set_ylim(bottom=0, top = 13)
    #ax1.set_xlabel('Mean diameter', fontsize=16)
    ymin = 10 ** 4
    ymax = 4 * 10 ** 8
    ax1.set_ylim(ymin, ymax)
    plt.rc('ytick', labelsize=13)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')

    # Subplot particles
    for i in range(dust_fluxes_above_threshold_avg_dlogd_norm.shape[0]):
        ax2.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd_norm.iloc[i,:], '.-', markersize=4, color=colors_lab[i])
    ax2.set_ylabel('Norm. dN/dlogd', fontsize=16)
    ymin = 1 * 10 ** (-4)
    ymax = 2
    ax2.set_ylim(ymin, ymax)
    # ax1.set_ylim(bottom=0, top = 13)
    #ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xscale('log')
    ax2.set_yscale('log')

    # Subplot mass
    for i in range(dust_fluxes_mass_above_threshold_avg_dlogd.shape[0]):
        ax3.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_avg_dlogd.iloc[i,:], '.-', markersize=4, color=colors_lab[i])

    ax3.set_ylabel('dM/dlogd (μgm⁻³)', fontsize=16)
    # ax1.set_ylim(bottom=0, top = 13)
    ymin = 7 * 10 ** (-3)
    ymax = 3 * 10 ** (4)
    ax3.set_ylim(ymin, ymax)
    ax3.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.set_xscale('log')
    ax3.set_yscale('log')

    # Subplot mass
    for i in range(dust_fluxes_mass_above_threshold_avg_dlogd_norm.shape[0]):
        ax4.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_avg_dlogd_norm.iloc[i,:], '.-', markersize=4, color=colors_lab[i])

    ax4.legend(labels_intervals,framealpha=0.4, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax4.set_ylabel('Norm. dM/dlogd', fontsize=16)
    ymin = 4 * 10 ** (-7)
    ymax = 0.85
    ax4.set_ylim(ymin, ymax)
    # ax1.set_ylim(bottom=0, top = 13)
    ax4.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax4.grid(b=True, which='major', color='k', linestyle='-')
    ax4.grid(b=True, which='minor', color='grey', linestyle='--')
    ax4.yaxis.set_minor_locator(AutoMinorLocator())
    ax4.set_xscale('log')
    ax4.set_yscale('log')

    #name = '/PSD_dust_fluxes.png'
    fig2.suptitle(title, fontsize=16)
    fig2.set_size_inches(16, 10)
    fig2.savefig(path_folder + name)

def plot_specific_mean_PSD_per_interval_u_star_all_wind_sectors(title,lab_var,dust_fluxes_above_threshold_avg_dlogd,diameters,labels_u_star_intervals,type_mean_diam,path_folder,name):
    #type_mean_diam=='mean' or type_mean_diam=='log_mean'
    #If we choose mean this means we use the intermediate value between the two ends of each size interval
    #if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
                np.log(diameters.diam_max) - np.log(diameters.diam_min))

    #lab='dN/dlogd (# m⁻³)' or 'Norm. dN/dlogd' or 'dM/dlogd (μgm⁻³)' or 'Norm. dM/dlogd'
    if lab_var=='dN/dlogd (# m⁻³)':
        ymin = 10 ** 4
        ymax = 4 * 10 ** 8
    elif lab_var=='Norm. dN/dlogd':
        ymin = 1 * 10 ** (-4)
        ymax=0.85
        #ymax = 0.15
    elif lab_var=='dM/dlogd (μgm⁻³)':
        ymin = 7 * 10 ** (-3)
        ymax = 3 * 10 ** (4)
    elif lab_var=='Norm. dM/dlogd':
        ymin = 4 * 10 ** (-7)
        ymax = 0.85

    if type_mean_diam=='log_mean':
        diameters.diam_mean=mean_log_diam
    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,gridspec_kw={'hspace': 0.07})
    colors_lab=['purple','blue','cyan','green','yellow','orange','red','brown','grey']
    # Subplot particles
    for i in range(dust_fluxes_above_threshold_avg_dlogd[0].shape[0]):
        ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd[0].iloc[i,:], '.-', markersize=4, color=colors_lab[i])
    ax1.set_ylabel(lab_var, fontsize=16)
    ax1.set_ylim(ymin, ymax)
    ax1.set_xlim(0.18, 18)
    plt.rc('ytick', labelsize=13)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')

    # Subplot particles
    for i in range(dust_fluxes_above_threshold_avg_dlogd[1].shape[0]):
        ax2.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd[1].iloc[i,:], '.-', markersize=4, color=colors_lab[i])
    ax2.set_ylabel(lab_var, fontsize=16)
    ax2.set_ylim(ymin, ymax)
    ax2.set_xlim(0.18, 18)
    plt.rc('ytick', labelsize=13)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xscale('log')
    ax2.set_yscale('log')

    # Subplot mass
    for i in range(dust_fluxes_above_threshold_avg_dlogd[2].shape[0]):
        ax3.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd[2].iloc[i,:], '.-', markersize=4, color=colors_lab[i])

    ax3.set_ylabel(lab_var, fontsize=16)
    ax3.set_ylim(ymin, ymax)
    ax3.set_xlim(0.18, 18)
    ax3.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.set_xscale('log')
    ax3.set_yscale('log')

    # Subplot mass
    for i in range(dust_fluxes_above_threshold_avg_dlogd[3].shape[0]):
        ax4.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd[3].iloc[i,:], '.-', markersize=4, color=colors_lab[i])

    ax4.legend(labels_u_star_intervals,framealpha=0.4, frameon=True, fontsize=12, markerscale=4, loc='best',ncol=2)
    ax4.set_ylabel(lab_var, fontsize=16)
    ax4.set_ylim(ymin, ymax)
    ax4.set_xlim(0.18, 18)
    ax4.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax4.grid(b=True, which='major', color='k', linestyle='-')
    ax4.grid(b=True, which='minor', color='grey', linestyle='--')
    ax4.yaxis.set_minor_locator(AutoMinorLocator())
    ax4.set_xscale('log')
    ax4.set_yscale('log')

    #name = '/PSD_dust_fluxes.png'
    fig2.suptitle(title, fontsize=16)
    fig2.set_size_inches(13, 12)
    fig2.savefig(path_folder + name)


def plot_mean_PSD_flux_per_interval_u_star_all_wind_sectors(title,lab_var,dust_fluxes_above_threshold_avg_dlogd,diameters,labels_u_star_intervals,type_mean_diam,path_folder,name):
    #type_mean_diam=='mean' or type_mean_diam=='log_mean'
    #If we choose mean this means we use the intermediate value between the two ends of each size interval
    #if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
                np.log(diameters.diam_max) - np.log(diameters.diam_min))

    #lab='dN/dlogd (# m⁻³)' or 'Norm. dN/dlogd' or 'dM/dlogd (μgm⁻³)' or 'Norm. dM/dlogd'
    if lab_var=='dN/dlogd (# m⁻²s⁻¹)':
        ymin = 10 ** 2
        ymax = 3 * 10 ** 7
    elif lab_var=='Norm. dN/dlogd':
        ymin = 3 * 10 ** (-4)
        ymax=2
        #ymax = 0.15
    elif lab_var=='dM/dlogd (μg m⁻²s⁻¹)':
        ymin = 7 * 10 ** (-3)
        ymax = 3 * 10 ** (4)
    elif lab_var=='Norm. dM/dlogd':
        ymin = 4 * 10 ** (-4)
        ymax = 2

    if type_mean_diam=='log_mean':
        diameters.diam_mean=mean_log_diam
    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,gridspec_kw={'hspace': 0.07})
    colors_lab=['purple','blue','cyan','green','yellow','orange','red','brown','grey']
    # Subplot particles
    for i in range(dust_fluxes_above_threshold_avg_dlogd[0].shape[0]):
        ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd[0].iloc[i,:], '.-', markersize=4, color=colors_lab[i])
    ax1.set_ylabel(lab_var, fontsize=16)
    ax1.set_ylim(ymin, ymax)
    ax1.set_xlim(0.18, 18)
    plt.rc('ytick', labelsize=13)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')

    # Subplot particles
    for i in range(dust_fluxes_above_threshold_avg_dlogd[1].shape[0]):
        ax2.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd[1].iloc[i,:], '.-', markersize=4, color=colors_lab[i])
    ax2.set_ylabel(lab_var, fontsize=16)
    ax2.set_ylim(ymin, ymax)
    ax2.set_xlim(0.18, 18)
    plt.rc('ytick', labelsize=13)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xscale('log')
    ax2.set_yscale('log')

    # Subplot mass
    for i in range(dust_fluxes_above_threshold_avg_dlogd[2].shape[0]):
        ax3.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd[2].iloc[i,:], '.-', markersize=4, color=colors_lab[i])

    ax3.set_ylabel(lab_var, fontsize=16)
    ax3.set_ylim(ymin, ymax)
    ax3.set_xlim(0.18, 18)
    ax3.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.set_xscale('log')
    ax3.set_yscale('log')

    # Subplot mass
    for i in range(dust_fluxes_above_threshold_avg_dlogd[3].shape[0]):
        ax4.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd[3].iloc[i,:], '.-', markersize=4, color=colors_lab[i])

    ax4.legend(labels_u_star_intervals,framealpha=0.4, frameon=True, fontsize=12, markerscale=4, loc='best',ncol=2)
    ax4.set_ylabel(lab_var, fontsize=16)
    ax4.set_ylim(ymin, ymax)
    ax4.set_xlim(0.18, 18)
    ax4.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax4.grid(b=True, which='major', color='k', linestyle='-')
    ax4.grid(b=True, which='minor', color='grey', linestyle='--')
    ax4.yaxis.set_minor_locator(AutoMinorLocator())
    ax4.set_xscale('log')
    ax4.set_yscale('log')

    #name = '/PSD_dust_fluxes.png'
    fig2.suptitle(title, fontsize=16)
    fig2.set_size_inches(13, 12)
    fig2.savefig(path_folder + name)

def plot_mean_PSD_flux_per_interval_u_star_per_zeta_all_wind_sectors(title,lab_var,dust_fluxes_above_threshold_avg_dlogd,diameters,
                                                            u_star_interval,labels_zeta_intervals,type_mean_diam,yscale_log,path_folder,name):
    #u_star_interval is to select the friction velocity interval
    #u_star_interval=0 means we select the interval (0.0-0.05]m/s  u_star_interval=1 means we select the interval (0.05-0.1]m/s
    #u_star_interval=2 means we select the interval (0.1-0.15]m/s  u_star_interval=3 means we select the interval (0.15-0.2]m/s
    #u_star_interval=4 means we select the interval (0.2-0.25]m/s  u_star_interval=5 means we select the interval (0.25-0.3]m/s
    #u_star_interval=6 means we select the interval (0.3-0.35]m/s  u_star_interval=7 means we select the interval (0.35-0.4]m/s
    #u_star_interval=8 means we select the interval (0.4-1]m/s
    #type_mean_diam=='mean' or type_mean_diam=='log_mean'
    #If we choose mean this means we use the intermediate value between the two ends of each size interval
    #if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
                np.log(diameters.diam_max) - np.log(diameters.diam_min))

    #lab='dN/dlogd (# m⁻³)' or 'Norm. dN/dlogd' or 'dM/dlogd (μgm⁻³)' or 'Norm. dM/dlogd'
    if lab_var=='dN/dlogd (# m⁻²s⁻¹)':
        ymin = 10 ** 2
        ymax = 3 * 10 ** 8
    elif lab_var=='Norm. dN/dlogd':
        ymin = 3 * 10 ** (-4)
        ymax=1.2
        #ymax = 0.15
    elif lab_var=='dM/dlogd (μg m⁻²s⁻¹)':
        ymin = 7 * 10 ** (-3)
        ymax = 3 * 10 ** (4)
    elif lab_var=='Norm. dM/dlogd':
        ymin = 4 * 10 ** (-4)
        ymax = 1.2

    if type_mean_diam=='log_mean':
        diameters.diam_mean=mean_log_diam
    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,gridspec_kw={'hspace': 0.07})
    colors_lab=['purple','blue','cyan','green','yellow','orange','red','brown','grey']
    # Subplot particles
    for i in range(dust_fluxes_above_threshold_avg_dlogd[0][u_star_interval].shape[0]):
        ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd[0][u_star_interval].iloc[i,:], '.-', markersize=4, color=colors_lab[i])
    ax1.set_ylabel(lab_var, fontsize=16)
    ax1.set_ylim(ymin, ymax)
    ax1.set_xlim(0.18, 18)
    plt.rc('ytick', labelsize=13)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    if yscale_log==True:
        ax1.set_yscale('log')

    # Subplot particles
    for i in range(dust_fluxes_above_threshold_avg_dlogd[1][u_star_interval].shape[0]):
        ax2.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd[1][u_star_interval].iloc[i,:], '.-', markersize=4, color=colors_lab[i])
    ax2.set_ylabel(lab_var, fontsize=16)
    ax2.set_ylim(ymin, ymax)
    ax2.set_xlim(0.18, 18)
    plt.rc('ytick', labelsize=13)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xscale('log')
    if yscale_log==True:
        ax2.set_yscale('log')

    # Subplot mass
    for i in range(dust_fluxes_above_threshold_avg_dlogd[2][u_star_interval].shape[0]):
        ax3.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd[2][u_star_interval].iloc[i,:], '.-', markersize=4, color=colors_lab[i])

    ax3.set_ylabel(lab_var, fontsize=16)
    ax3.set_ylim(ymin, ymax)
    ax3.set_xlim(0.18, 18)
    ax3.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.set_xscale('log')
    if yscale_log==True:
        ax3.set_yscale('log')

    # Subplot mass
    for i in range(dust_fluxes_above_threshold_avg_dlogd[3][u_star_interval].shape[0]):
        ax4.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd[3][u_star_interval].iloc[i,:], '.-', markersize=4, color=colors_lab[i])

    ax4.legend(labels_zeta_intervals,framealpha=0.4, frameon=True, fontsize=12, markerscale=4, loc='best',ncol=2)
    ax4.set_ylabel(lab_var, fontsize=16)
    ax4.set_ylim(ymin, ymax)
    ax4.set_xlim(0.18, 18)
    ax4.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax4.grid(b=True, which='major', color='k', linestyle='-')
    ax4.grid(b=True, which='minor', color='grey', linestyle='--')
    ax4.yaxis.set_minor_locator(AutoMinorLocator())
    ax4.set_xscale('log')
    if yscale_log==True:
        ax4.set_yscale('log')

    #name = '/PSD_dust_fluxes.png'
    fig2.suptitle(title, fontsize=16)
    fig2.set_size_inches(13, 12)
    fig2.savefig(path_folder + name)




def plot_PSD_fidas_bins_ustar_WD200_300(title,dust_fluxes_above_threshold_avg_dlogd_bin1,dust_fluxes_above_threshold_avg_dlogd_bin2,dust_fluxes_above_threshold_avg_dlogd_bin3,dust_fluxes_above_threshold_avg_dlogd_bin4,dust_fluxes_above_threshold_avg_dlogd_norm_bin1,dust_fluxes_above_threshold_avg_dlogd_norm_bin2,dust_fluxes_above_threshold_avg_dlogd_norm_bin3,dust_fluxes_above_threshold_avg_dlogd_norm_bin4,dust_fluxes_mass_above_threshold_avg_dlogd_bin1,dust_fluxes_mass_above_threshold_avg_dlogd_bin2,dust_fluxes_mass_above_threshold_avg_dlogd_bin3,dust_fluxes_mass_above_threshold_avg_dlogd_bin4,dust_fluxes_mass_above_threshold_avg_dlogd_norm_bin1,dust_fluxes_mass_above_threshold_avg_dlogd_norm_bin2,dust_fluxes_mass_above_threshold_avg_dlogd_norm_bin3,dust_fluxes_mass_above_threshold_avg_dlogd_norm_bin4,diameters,path_folder,name):

    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,gridspec_kw={'hspace': 0.07})

    # Subplot particles
    ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd_bin1, '.-', markersize=4, color='grey')
    ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd_bin2, '.-', markersize=4, color='blue')
    ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd_bin3, '.-', markersize=4, color='green')
    ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd_bin4, '.-', markersize=4, color='orange')
    #ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd_bin5, '.-', markersize=4, color='red')
    #ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd_bin6, '.-', markersize=4, color='orange')
    #ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd_bin7, '.-', markersize=4, color='red')
    #ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd_bin8, '.-', markersize=4, color='brown')

    # plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax1.set_ylabel('dN/dlogd', fontsize=16)
    # ax1.set_ylim(bottom=0, top = 13)
    #ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')

    # Subplot particles
    ax2.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd_norm_bin1, '.-', markersize=4, color='grey')
    ax2.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd_norm_bin2, '.-', markersize=4, color='blue')
    ax2.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd_norm_bin3, '.-', markersize=4, color='green')
    ax2.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd_norm_bin4, '.-', markersize=4, color='orange')
    #ax2.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd_norm_bin5, '.-', markersize=4, color='red')
    #ax2.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd_norm_bin6, '.-', markersize=4, color='orange')
    #ax2.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd_norm_bin7, '.-', markersize=4, color='red')
    #ax2.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd_norm_bin8, '.-', markersize=4, color='brown') # plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax2.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax2.set_ylabel('Norm. dN/dlogd', fontsize=16)
    # ax1.set_ylim(bottom=0, top = 13)
    #ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xscale('log')
    ax2.set_yscale('log')

    # Subplot mass
    ax3.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_avg_dlogd_bin1, '.-', markersize=4, color='grey')
    ax3.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_avg_dlogd_bin2, '.-', markersize=4, color='blue')
    ax3.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_avg_dlogd_bin3, '.-', markersize=4, color='green')
    ax3.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_avg_dlogd_bin4, '.-', markersize=4, color='orange')
    #ax3.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_avg_dlogd_bin5, '.-', markersize=4, color='red')
    #ax3.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_avg_dlogd_bin6, '.-', markersize=4, color='orange')
    #ax3.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_avg_dlogd_bin7, '.-', markersize=4, color='red')
    #ax3.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_avg_dlogd_bin8, '.-', markersize=4, color='brown')    # plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax3.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax3.set_ylabel('dM/dlogd', fontsize=16)
    # ax1.set_ylim(bottom=0, top = 13)
    ax3.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.set_xscale('log')
    ax3.set_yscale('log')

    # Subplot mass
    ax4.plot(diameters.diam_mean, dust_fluxes_mass_above_threshold_avg_dlogd_norm_bin1, '.-', label='(0.20-0.25]m/s',markersize=4, color='grey')
    ax4.plot(diameters.diam_mean, dust_fluxes_mass_above_threshold_avg_dlogd_norm_bin2, '.-',label='(0.25-0.30]m/s', markersize=4, color='blue')
    ax4.plot(diameters.diam_mean, dust_fluxes_mass_above_threshold_avg_dlogd_norm_bin3, '.-', label='(0.30-0.35]m/s',markersize=4, color='green')
    ax4.plot(diameters.diam_mean, dust_fluxes_mass_above_threshold_avg_dlogd_norm_bin4, '.-', label='(0.35-0.40]m/s',markersize=4, color='orange')
    #ax4.plot(diameters.diam_mean, dust_fluxes_mass_above_threshold_avg_dlogd_norm_bin5, '.-', markersize=4, color='red')
    # ax4.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_avg_dlogd_norm_bin6, '.-', markersize=4, color='orange')
    # ax4.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_avg_dlogd_norm_bin7, '.-', markersize=4, color='red')
    # ax4.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_avg_dlogd_norm_bin8, '.-', markersize=4, color='brown') # plt.ylim(-20, 40) #the maximum is around 27m/s
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    ax4.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax4.set_ylabel('Norm. dM/dlogd', fontsize=16)
    # ax1.set_ylim(bottom=0, top = 13)
    ax4.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax4.grid(b=True, which='major', color='k', linestyle='-')
    ax4.grid(b=True, which='minor', color='grey', linestyle='--')
    ax4.yaxis.set_minor_locator(AutoMinorLocator())
    ax4.set_xscale('log')
    ax4.set_yscale('log')

    #name = '/PSD_dust_fluxes.png'
    fig2.suptitle(title, fontsize=16)
    fig2.set_size_inches(16, 10)
    fig2.savefig(path_folder + name)

def plot_PSD_specific_wind_sectors(title,lab,u_star_wd,dust_fluxes_above_threshold_avg_dlogd0,diameters,type_mean_diam,path_folder,name):
    #type_mean_diam=='mean' or type_mean_diam=='log_mean'
    #If we choose mean this means we use the intermediate value between the two ends of each size interval
    #if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
                np.log(diameters.diam_max) - np.log(diameters.diam_min))

    #lab='dN/dlogd (# m⁻³)' or 'Norm. dN/dlogd' or 'dM/dlogd (μgm⁻³)' or 'Norm. dM/dlogd'
    if lab=='dN/dlogd (# m⁻³)':
        ymin=10 ** 3
        ymax=6 * 10 ** 8
    elif lab=='Norm. dN/dlogd':
        ymin=1 * 10 ** (-4)
        ymax= 3
    elif lab=='dM/dlogd (μgm⁻³)':
        ymin=7 * 10 ** (-3)
        ymax=4 * 10 ** (4)
    elif lab=='Norm. dM/dlogd':
        ymin=4 * 10 ** (-7)
        ymax=10

    if type_mean_diam=='log_mean':
        diameters.diam_mean=mean_log_diam
    fig2,ax1 = plt.subplots(nrows=1, ncols=1, sharex=True, sharey=False,gridspec_kw={'hspace': 0.07})

    segs = np.zeros((dust_fluxes_above_threshold_avg_dlogd0.shape[0], dust_fluxes_above_threshold_avg_dlogd0.shape[1], 2))
    segs[:, :, 1] = dust_fluxes_above_threshold_avg_dlogd0
    segs[:, :, 0] = diameters.diam_mean

    ax1.set_xlim(0.18, 18)
    ax1.set_ylim(ymin, ymax)
    #ax1.set_ylim((np.array(dust_fluxes_above_threshold_avg_dlogd)).min(),
    #            (np.array(dust_fluxes_above_threshold_avg_dlogd)).max())
    line_segments = LineCollection(segs, cmap='jet',linestyle='dotted')
    u_star=u_star_wd.dropna()
    line_segments.set_array(np.asarray(u_star['u_star_law']))
    ax1.add_collection(line_segments)
    ax1.set_ylabel(lab, fontsize=16)
    #ax1.set_ylabel('dN/dlogd (# m⁻³)', fontsize=16)
    # ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    #axcb = fig.colorbar(line_segments)
    #axcb.set_label('Line Number')
    #plt.show()
    # Adding the colorbar
    cbaxes = fig2.add_axes([0.15, 0.91, 0.72, 0.01])
    axcb = fig2.colorbar(line_segments,cax=cbaxes, orientation = 'horizontal')
    axcb.mappable.set_clim(0,0.6)


def plot_F_diffusive_flux_wind_sectors(title,lab,var_colorbar,name_var_colorbar,dust_fluxes_above_threshold_avg_dlogd0,dust_fluxes_above_threshold_avg_dlogd1,dust_fluxes_above_threshold_avg_dlogd2,dust_fluxes_above_threshold_avg_dlogd3,diameters,type_mean_diam,path_folder,name):
    #type_mean_diam=='mean' or type_mean_diam=='log_mean'
    #If we choose mean this means we use the intermediate value between the two ends of each size interval
    #if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
                np.log(diameters.diam_max) - np.log(diameters.diam_min))

    #lab='dN/dlogd (# m⁻³)' or 'Norm. dN/dlogd' or 'dM/dlogd (μgm⁻³)' or 'Norm. dM/dlogd'
    #var_colorbar: list of lists containing the variable that we want to represent in the colorbar already splitted per wind sectors
    # E.g: u_star_wd or zeta_law_wd
    #name_var_colorbar: name of the specific variable in which we are interested. E.g: u_star_law, zeta_law

    if lab=='dFn/dlogd (# m⁻²s⁻¹)':
        ymin=10 ** 2
        ymax=1 * 10 ** 8
    #elif lab=='Norm. dN/dlogd':
    #    ymin=1 * 10 ** (-4)
    #    ymax= 3
    elif lab=='dFm/dlogd (μg m⁻²s⁻¹)':
        ymin=1 * 10 ** (-5)
        ymax=5 * 10 ** (3)
    #elif lab=='Norm. dM/dlogd':
    #    ymin=4 * 10 ** (-7)
    #    ymax=10

    if name_var_colorbar=='zeta_law':
        color_cmap='Paired'
    else:
        color_cmap = 'jet'

    if type_mean_diam=='log_mean':
        diameters.diam_mean=mean_log_diam
    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,gridspec_kw={'hspace': 0.07})

    segs = np.zeros((dust_fluxes_above_threshold_avg_dlogd0.shape[0], dust_fluxes_above_threshold_avg_dlogd0.shape[1], 2))
    segs[:, :, 1] = dust_fluxes_above_threshold_avg_dlogd0
    segs[:, :, 0] = diameters.diam_mean

    ax1.set_xlim(0.18, 18)
    ax1.set_ylim(ymin, ymax)
    #ax1.set_ylim((np.array(dust_fluxes_above_threshold_avg_dlogd)).min(),
    #            (np.array(dust_fluxes_above_threshold_avg_dlogd)).max())
    line_segments = LineCollection(segs, cmap=color_cmap,linestyle='dotted')
    u_star=var_colorbar[0].loc[dust_fluxes_above_threshold_avg_dlogd0.index]
    line_segments.set_array(np.asarray(u_star[name_var_colorbar]))
    ax1.add_collection(line_segments)
    ax1.set_ylabel(lab, fontsize=16)
    #ax1.set_ylabel('dN/dlogd (# m⁻³)', fontsize=16)
    # ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    #axcb = fig.colorbar(line_segments)
    #axcb.set_label('Line Number')
    #plt.show()
    # Adding the colorbar
    cbaxes = fig2.add_axes([0.15, 0.91, 0.72, 0.01])
    axcb = fig2.colorbar(line_segments,cax=cbaxes, orientation = 'horizontal')
    if name_var_colorbar=='zeta_law':
        axcb.mappable.set_clim(-6,2)
        axcb.set_label('z/L', fontsize=16, labelpad=-40)
    else:
        axcb.mappable.set_clim(0, 0.6)
        axcb.set_label('u* (m/s)', fontsize=16, labelpad=-40)

    segs = np.zeros((dust_fluxes_above_threshold_avg_dlogd1.shape[0], dust_fluxes_above_threshold_avg_dlogd1.shape[1], 2))
    segs[:, :, 1] = dust_fluxes_above_threshold_avg_dlogd1
    segs[:, :, 0] = diameters.diam_mean
    ax2.set_xlim(0.18, 18)
    #ax2.set_ylim((np.array(dust_fluxes_above_threshold_avg_dlogd_norm)).min(),
    #            (np.array(dust_fluxes_above_threshold_avg_dlogd_norm)).max())
    line_segments = LineCollection(segs,  cmap=color_cmap,linestyle='dotted')
    u_star=var_colorbar[1].loc[dust_fluxes_above_threshold_avg_dlogd1.index]
    line_segments.set_array(np.asarray(u_star[name_var_colorbar]))
    ax2.add_collection(line_segments)
    ax2.set_ylabel(lab, fontsize=16)
    ax2.set_ylim(bottom=ymin, top=ymax)
    #ax2.set_ylim(bottom=2 * 10 ** (-6), top=0.2)
    # ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    # Adding the colorbar
    cbaxes = fig2.add_axes([0.15, 0.91, 0.72, 0.01])
    axcb = fig2.colorbar(line_segments,cax=cbaxes, orientation = 'horizontal')
    if name_var_colorbar=='zeta_law':
        axcb.mappable.set_clim(-6,2)
        axcb.set_label('z/L', fontsize=16, labelpad=-40)
    else:
        axcb.mappable.set_clim(0, 0.6)
        axcb.set_label('u* (m/s)', fontsize=16, labelpad=-40)

    segs = np.zeros((dust_fluxes_above_threshold_avg_dlogd2.shape[0], dust_fluxes_above_threshold_avg_dlogd2.shape[1], 2))
    segs[:, :, 1] = dust_fluxes_above_threshold_avg_dlogd2
    segs[:, :, 0] = diameters.diam_mean
    ax3.set_xlim(0.18, 18)
    #ax3.set_ylim((np.array(dust_fluxes_mass_above_threshold_avg_dlogd)).min(),
    #            (np.array(dust_fluxes_mass_above_threshold_avg_dlogd)).max())
    line_segments = LineCollection(segs,  cmap=color_cmap,linestyle='dotted')
    u_star=var_colorbar[2].loc[dust_fluxes_above_threshold_avg_dlogd2.index]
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
    axcb = fig2.colorbar(line_segments,cax=cbaxes, orientation = 'horizontal')
    if name_var_colorbar=='zeta_law':
        axcb.mappable.set_clim(-6,2)
        axcb.set_label('z/L', fontsize=16, labelpad=-40)
    else:
        axcb.mappable.set_clim(0, 0.6)
        axcb.set_label('u* (m/s)', fontsize=16, labelpad=-40)

    segs = np.zeros((dust_fluxes_above_threshold_avg_dlogd3.shape[0], dust_fluxes_above_threshold_avg_dlogd3.shape[1], 2))
    segs[:, :, 1] = dust_fluxes_above_threshold_avg_dlogd3
    segs[:, :, 0] = diameters.diam_mean
    ax4.set_xlim(0.18, 18)
    ax4.set_ylim(ymin, ymax)
    #ax4.set_ylim((np.array(dust_fluxes_mass_above_threshold_avg_dlogd_norm)).min(),
    #            (np.array(dust_fluxes_mass_above_threshold_avg_dlogd_norm)).max())
    line_segments = LineCollection(segs,  cmap=color_cmap,linestyle='dotted')
    u_star=var_colorbar[3].loc[dust_fluxes_above_threshold_avg_dlogd3.index]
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
    axcb = fig2.colorbar(line_segments,cax=cbaxes, orientation = 'horizontal')
    if name_var_colorbar=='zeta_law':
        axcb.mappable.set_clim(-6,2)
        axcb.set_label('z/L', fontsize=16, labelpad=-40)
    else:
        axcb.mappable.set_clim(0, 0.6)
        axcb.set_label('u* (m/s)', fontsize=16, labelpad=-40)

    #name = '/PSD_dust_fluxes.png'
    fig2.suptitle(title, fontsize=16)
    fig2.set_size_inches(16, 10)
    fig2.savefig(path_folder + name)


def plot_total_flux_vs_u_star_all_wind_sectors(title,lab,flux_wd,x_var_wd,variable_x,zeta_wd,diameters,type_mean_diam,path_folder,name):
    #type_mean_diam=='mean' or type_mean_diam=='log_mean'
    #If we choose mean this means we use the intermediate value between the two ends of each size interval
    #if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
                np.log(diameters.diam_max) - np.log(diameters.diam_min))

    #lab='dN/dlogd (# m⁻³)' or 'Norm. dN/dlogd' or 'dM/dlogd (μgm⁻³)' or 'Norm. dM/dlogd'
    #var_colorbar: list of lists containing the variable that we want to represent in the colorbar already splitted per wind sectors
    # E.g: u_star_wd or zeta_law_wd
    #name_var_colorbar: name of the specific variable in which we are interested. E.g: u_star_law, zeta_law

    if lab=='Diffusive flux (μgm⁻²s⁻¹)':
        ymin=10 ** (-2)
        ymax=1 * 10 ** 4
        var_lab='Cn_mass'
    elif lab=='Diffusive flux (#m⁻²s⁻¹)':
        ymin=10 ** (-2)
        ymax=1 * 10 ** 4
        var_lab='Cn'
    elif lab=='Saltation flux (kg/ms)':
        ymin=1 * 10 ** (-7)
        ymax=10 ** (0)
        var_lab='Q_santri4_bf'
    elif lab == 'F/Q (m⁻¹)':
        ymin = 1 * 10 ** (-8)
        ymax = 10 ** (-2)
        var_lab = 0

    if variable_x=='u_star_wd':
        var_lab_x='u_star_law'
        lab_x='u* (m/s)'
        xmin=0.01
        xmax=1
    elif variable_x=='Q_avg15min_wd':
        var_lab_x='Q_santri4_bf'
        lab_x='Q (kg/ms)'
        xmin=10**(-7)
        xmax=10**0

    color_cmap='tab20b'
    #a = np.array([[-6, -2, -1, -0.5,-0.06, -0.05, -0.04, -0.03, -0.02, -0.01, 0, 0.01, 0.02, 0.03, 0.04, 1, 2]])
    a = np.array([[-6, -1, -0.5, -0.08, -0.04, -0.03, -0.02, -0.01, 0, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.5, 1, 2]])
    norm = matplotlib.colors.BoundaryNorm(a[0], len(a[0]) - 1)

    if type_mean_diam=='log_mean':
        diameters.diam_mean=mean_log_diam
    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,gridspec_kw={'hspace': 0.07})

    sc = ax1.scatter(x_var_wd[0].loc[flux_wd[0].index][var_lab_x], flux_wd[0][var_lab], c=zeta_wd[0].loc[flux_wd[0].index].zeta_law, cmap='tab20b', norm=norm)
    #cbar = ax1.colorbar(sc)
    #cbar.ax.set_ylabel('z/L', labelpad=-55, rotation=270)
    plt.rc('ytick', labelsize=13)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.set_ylabel(lab, fontsize=16)
    ax1.set_xlabel(lab_x, fontsize=16)
    ax1.set_xlim(xmin,xmax)
    ax1.set_ylim(ymin, ymax)

    sc = ax2.scatter(x_var_wd[1].loc[flux_wd[1].index][var_lab_x], flux_wd[1][var_lab], c=zeta_wd[1].loc[flux_wd[1].index].zeta_law, cmap='tab20b', norm=norm)
    #cbar = ax1.colorbar(sc)
    #cbar.ax.set_ylabel('z/L', labelpad=-55, rotation=270)
    plt.rc('ytick', labelsize=13)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_ylabel(lab, fontsize=16)
    ax2.set_xlabel(lab_x, fontsize=16)
    ax2.set_xlim(xmin,xmax)
    ax2.set_ylim(ymin, ymax)

    sc = ax3.scatter(x_var_wd[2].loc[flux_wd[2].index][var_lab_x], flux_wd[2][var_lab], c=zeta_wd[2].loc[flux_wd[2].index].zeta_law, cmap='tab20b', norm=norm)
    #cbar = ax1.colorbar(sc)
    #cbar.ax.set_ylabel('z/L', labelpad=-55, rotation=270)
    plt.rc('ytick', labelsize=13)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.set_xscale('log')
    ax3.set_yscale('log')
    ax3.set_ylabel(lab, fontsize=16)
    ax3.set_xlabel(lab_x, fontsize=16)
    ax3.set_xlim(xmin,xmax)
    ax3.set_ylim(ymin, ymax)

    sc = ax4.scatter(x_var_wd[3].loc[flux_wd[3].index][var_lab_x], flux_wd[3][var_lab], c=zeta_wd[3].loc[flux_wd[3].index].zeta_law, cmap='tab20b', norm=norm)
    #cbar = ax1.colorbar(sc)
    #cbar.ax.set_ylabel('z/L', labelpad=-55, rotation=270)
    plt.rc('ytick', labelsize=13)
    ax4.grid(b=True, which='major', color='k', linestyle='-')
    ax4.grid(b=True, which='minor', color='grey', linestyle='--')
    ax4.yaxis.set_minor_locator(AutoMinorLocator())
    ax4.set_xscale('log')
    ax4.set_yscale('log')
    ax4.set_ylabel(lab, fontsize=16)
    ax4.set_xlabel(lab_x, fontsize=16)
    ax4.set_xlim(xmin,xmax)
    ax4.set_ylim(ymin, ymax)

    # Adding the colorbar
    cbaxes = fig2.add_axes([0.15, 0.91, 0.72, 0.01])
    axcb = fig2.colorbar(sc,cax=cbaxes, orientation = 'horizontal',ticks=a)
    axcb.set_label('z/L', fontsize=16, labelpad=-40)


    #name = '/PSD_dust_fluxes.png'
    fig2.suptitle(title, fontsize=16)
    fig2.set_size_inches(16, 10)
    fig2.savefig(path_folder + name)


def plot_PSD_wind_sectors(title,lab,var_colorbar,name_var_colorbar,dust_fluxes_above_threshold_avg_dlogd0,dust_fluxes_above_threshold_avg_dlogd1,dust_fluxes_above_threshold_avg_dlogd2,dust_fluxes_above_threshold_avg_dlogd3,diameters,type_mean_diam,path_folder,name):
    #type_mean_diam=='mean' or type_mean_diam=='log_mean'
    #If we choose mean this means we use the intermediate value between the two ends of each size interval
    #if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
                np.log(diameters.diam_max) - np.log(diameters.diam_min))

    #lab='dN/dlogd (# m⁻³)' or 'Norm. dN/dlogd' or 'dM/dlogd (μgm⁻³)' or 'Norm. dM/dlogd'
    #var_colorbar: list of lists containing the variable that we want to represent in the colorbar already splitted per wind sectors
    # E.g: u_star_wd or zeta_law_wd
    #name_var_colorbar: name of the specific variable in which we are interested. E.g: u_star_law, zeta_law

    if lab=='dN/dlogd (# m⁻³)':
        ymin=10 ** 3
        ymax=6 * 10 ** 8
    elif lab=='Norm. dN/dlogd':
        ymin=1 * 10 ** (-4)
        ymax= 3
    elif lab=='dM/dlogd (μgm⁻³)':
        ymin=7 * 10 ** (-3)
        ymax=4 * 10 ** (4)
    elif lab=='Norm. dM/dlogd':
        ymin=4 * 10 ** (-7)
        ymax=10

    if type_mean_diam=='log_mean':
        diameters.diam_mean=mean_log_diam
    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,gridspec_kw={'hspace': 0.07})

    segs = np.zeros((dust_fluxes_above_threshold_avg_dlogd0.shape[0], dust_fluxes_above_threshold_avg_dlogd0.shape[1], 2))
    segs[:, :, 1] = dust_fluxes_above_threshold_avg_dlogd0
    segs[:, :, 0] = diameters.diam_mean

    ax1.set_xlim(0.18, 18)
    ax1.set_ylim(ymin, ymax)
    #ax1.set_ylim((np.array(dust_fluxes_above_threshold_avg_dlogd)).min(),
    #            (np.array(dust_fluxes_above_threshold_avg_dlogd)).max())
    line_segments = LineCollection(segs, cmap='jet',linestyle='dotted')
    u_star=var_colorbar[0].loc[dust_fluxes_above_threshold_avg_dlogd0.index]
    line_segments.set_array(np.asarray(u_star[name_var_colorbar]))
    ax1.add_collection(line_segments)
    ax1.set_ylabel(lab, fontsize=16)
    #ax1.set_ylabel('dN/dlogd (# m⁻³)', fontsize=16)
    # ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    #axcb = fig.colorbar(line_segments)
    #axcb.set_label('Line Number')
    #plt.show()
    # Adding the colorbar
    cbaxes = fig2.add_axes([0.15, 0.91, 0.72, 0.01])
    axcb = fig2.colorbar(line_segments,cax=cbaxes, orientation = 'horizontal')
    axcb.mappable.set_clim(0,0.6)

    segs = np.zeros((dust_fluxes_above_threshold_avg_dlogd1.shape[0], dust_fluxes_above_threshold_avg_dlogd1.shape[1], 2))
    segs[:, :, 1] = dust_fluxes_above_threshold_avg_dlogd1
    segs[:, :, 0] = diameters.diam_mean
    ax2.set_xlim(0.18, 18)
    #ax2.set_ylim((np.array(dust_fluxes_above_threshold_avg_dlogd_norm)).min(),
    #            (np.array(dust_fluxes_above_threshold_avg_dlogd_norm)).max())
    line_segments = LineCollection(segs,  cmap='jet',linestyle='dotted')
    u_star=var_colorbar[1].loc[dust_fluxes_above_threshold_avg_dlogd1.index]
    line_segments.set_array(np.asarray(u_star[name_var_colorbar]))
    ax2.add_collection(line_segments)
    ax2.set_ylabel(lab, fontsize=16)
    ax2.set_ylim(bottom=ymin, top=ymax)
    #ax2.set_ylim(bottom=2 * 10 ** (-6), top=0.2)
    # ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    # Adding the colorbar
    cbaxes = fig2.add_axes([0.15, 0.91, 0.72, 0.01])
    axcb = fig2.colorbar(line_segments,cax=cbaxes, orientation = 'horizontal')
    axcb.mappable.set_clim(0,0.6)

    segs = np.zeros((dust_fluxes_above_threshold_avg_dlogd2.shape[0], dust_fluxes_above_threshold_avg_dlogd2.shape[1], 2))
    segs[:, :, 1] = dust_fluxes_above_threshold_avg_dlogd2
    segs[:, :, 0] = diameters.diam_mean
    ax3.set_xlim(0.18, 18)
    #ax3.set_ylim((np.array(dust_fluxes_mass_above_threshold_avg_dlogd)).min(),
    #            (np.array(dust_fluxes_mass_above_threshold_avg_dlogd)).max())
    line_segments = LineCollection(segs,  cmap='jet',linestyle='dotted')
    u_star=var_colorbar[2].loc[dust_fluxes_above_threshold_avg_dlogd2.index]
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
    axcb = fig2.colorbar(line_segments,cax=cbaxes, orientation = 'horizontal')
    axcb.mappable.set_clim(0,0.6)

    segs = np.zeros((dust_fluxes_above_threshold_avg_dlogd3.shape[0], dust_fluxes_above_threshold_avg_dlogd3.shape[1], 2))
    segs[:, :, 1] = dust_fluxes_above_threshold_avg_dlogd3
    segs[:, :, 0] = diameters.diam_mean
    ax4.set_xlim(0.18, 18)
    ax4.set_ylim(ymin, ymax)
    #ax4.set_ylim((np.array(dust_fluxes_mass_above_threshold_avg_dlogd_norm)).min(),
    #            (np.array(dust_fluxes_mass_above_threshold_avg_dlogd_norm)).max())
    line_segments = LineCollection(segs,  cmap='jet',linestyle='dotted')
    u_star=var_colorbar[3].loc[dust_fluxes_above_threshold_avg_dlogd3.index]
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
    axcb = fig2.colorbar(line_segments,cax=cbaxes, orientation = 'horizontal')
    axcb.mappable.set_clim(0,0.6)
    axcb.set_label('u* (m/s)',fontsize=16,labelpad = -40)

    #name = '/PSD_dust_fluxes.png'
    fig2.suptitle(title, fontsize=16)
    fig2.set_size_inches(16, 10)
    fig2.savefig(path_folder + name)

def plot_all_PSD_colorbar_specific_var(title,var_colorbar,name_var_colorbar,dust_fluxes_above_threshold_avg_dlogd,dust_fluxes_above_threshold_avg_dlogd_norm,dust_fluxes_above_threshold_avg_dlogd_norm_lim,dust_fluxes_mass_above_threshold_avg_dlogd,dust_fluxes_mass_above_threshold_avg_dlogd_norm,dust_fluxes_mass_above_threshold_avg_dlogd_norm_lim,diameters,type_mean_diam,path_folder,name):
    #type_mean_diam=='mean' or type_mean_diam=='log_mean'
    #If we choose mean this means we use the intermediate value between the two ends of each size interval
    #if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    #var_colorbar: list of lists containing the variable that we want to represent in the colorbar already splitted per wind sectors
    # E.g: u_star_wd or zeta_law_wd
    #name_var_colorbar: name of the specific variable in which we are interested. E.g: u_star_law, zeta_law
    mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
                np.log(diameters.diam_max) - np.log(diameters.diam_min))
    if type_mean_diam=='log_mean':
        diameters.diam_mean=mean_log_diam

    if name_var_colorbar=='zeta_law':
        col_pal='Paired'
    else:
        col_pal='jet'
    fig2, ((ax1, ax2,ax5), (ax3, ax4,ax6)) = plt.subplots(nrows=2, ncols=3, sharex=True, sharey=False,gridspec_kw={'hspace': 0.07})

    for i in range(len(dust_fluxes_above_threshold_avg_dlogd)):
        segs = np.zeros((dust_fluxes_above_threshold_avg_dlogd[i].dropna().shape[0], dust_fluxes_above_threshold_avg_dlogd[i].dropna().shape[1], 2))
        segs[:, :, 1] = dust_fluxes_above_threshold_avg_dlogd[i].dropna()
        segs[:, :, 0] = diameters.diam_mean
        line_segments = LineCollection(segs, cmap=col_pal,linestyle='dotted')
        u_star = var_colorbar.loc[dust_fluxes_above_threshold_avg_dlogd[i].dropna().index]
        line_segments.set_array(np.asarray(u_star[name_var_colorbar]))
        ax1.add_collection(line_segments)
    ax1.set_ylim(10 ** (3),6 * 10 ** 8)
    ax1.set_ylabel('dN/dlogd (# m⁻³)', fontsize=16,labelpad=-3)
    plt.rc('ytick', labelsize=13)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    # Adding the colorbar
    cbaxes = fig2.add_axes([0.15, 0.91, 0.72, 0.01])
    axcb = fig2.colorbar(line_segments,cax=cbaxes, orientation = 'horizontal')
    if name_var_colorbar=='zeta_law':
        axcb.mappable.set_clim(-6,2)
    else:
        axcb.mappable.set_clim(0,0.6)

    for i in range(len(dust_fluxes_above_threshold_avg_dlogd_norm)):
        segs = np.zeros((dust_fluxes_above_threshold_avg_dlogd_norm[i].dropna().shape[0], dust_fluxes_above_threshold_avg_dlogd_norm[i].dropna().shape[1], 2))
        segs[:, :, 1] = dust_fluxes_above_threshold_avg_dlogd_norm[i].dropna()
        segs[:, :, 0] = diameters.diam_mean
        line_segments = LineCollection(segs,  cmap=col_pal,linestyle='dotted')
        u_star = var_colorbar.loc[dust_fluxes_above_threshold_avg_dlogd_norm[i].dropna().index]
        line_segments.set_array(np.asarray(u_star[name_var_colorbar]))
        ax2.add_collection(line_segments)

    ax2.set_xlim(0.18, 18)
    ax2.set_ylim(1 * 10 ** (-4), 10)
    ax2.set_ylabel('Norm. dN/dlogd', fontsize=16,labelpad=-3)
    plt.rc('ytick', labelsize=13)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    # Adding the colorbar
    cbaxes = fig2.add_axes([0.15, 0.91, 0.72, 0.01])
    axcb = fig2.colorbar(line_segments,cax=cbaxes, orientation = 'horizontal')
    if name_var_colorbar=='zeta_law':
        axcb.mappable.set_clim(-6,2)
    else:
        axcb.mappable.set_clim(0,0.6)

    for i in range(len(dust_fluxes_above_threshold_avg_dlogd_norm_lim)):
        segs = np.zeros((dust_fluxes_above_threshold_avg_dlogd_norm_lim[i].iloc[:, 8:].dropna().shape[0], dust_fluxes_above_threshold_avg_dlogd_norm_lim[i].iloc[:, 8:].dropna().shape[1], 2))
        segs[:, :, 1] = dust_fluxes_above_threshold_avg_dlogd_norm_lim[i].iloc[:, 8:].dropna()
        segs[:, :, 0] = diameters.iloc[8:, :].diam_mean
        line_segments = LineCollection(segs,  cmap=col_pal,linestyle='dotted')
        u_star = var_colorbar.loc[dust_fluxes_above_threshold_avg_dlogd_norm_lim[i].iloc[:, 8:].dropna().index]
        line_segments.set_array(np.asarray(u_star[name_var_colorbar]))
        ax5.add_collection(line_segments)
    ax5.set_xlim(0.18, 18)
    ax5.set_ylim(1 * 10 ** (-4), 3)
    ax5.set_ylabel('Norm. dM/dlogd (μgm⁻³)', fontsize=16,labelpad=-3)
    plt.rc('ytick', labelsize=13)
    ax5.grid(b=True, which='major', color='k', linestyle='-')
    ax5.grid(b=True, which='minor', color='grey', linestyle='--')
    ax5.yaxis.set_minor_locator(AutoMinorLocator())
    ax5.set_xscale('log')
    ax5.set_yscale('log')
    # Adding the colorbar
    cbaxes = fig2.add_axes([0.15, 0.91, 0.72, 0.01])
    axcb = fig2.colorbar(line_segments,cax=cbaxes, orientation = 'horizontal')
    if name_var_colorbar=='zeta_law':
        axcb.mappable.set_clim(-6,2)
    else:
        axcb.mappable.set_clim(0,0.6)

    for i in range(len(dust_fluxes_mass_above_threshold_avg_dlogd)):
        segs = np.zeros((dust_fluxes_mass_above_threshold_avg_dlogd[i].dropna().shape[0], dust_fluxes_mass_above_threshold_avg_dlogd[i].dropna().shape[1], 2))
        segs[:, :, 1] = dust_fluxes_mass_above_threshold_avg_dlogd[i].dropna()
        segs[:, :, 0] = diameters.diam_mean
        line_segments = LineCollection(segs,  cmap=col_pal,linestyle='dotted')
        u_star = var_colorbar.loc[dust_fluxes_mass_above_threshold_avg_dlogd[i].dropna().index]
        line_segments.set_array(np.asarray(u_star[name_var_colorbar]))
        ax3.add_collection(line_segments)
    ax3.set_xlim(0.18, 18)
    ax3.set_ylim(6 * 10 ** (-3), 4*10**(4))
    ax3.set_ylabel('Norm. dM/dlogd', fontsize=16,labelpad=-3)
    plt.rc('ytick', labelsize=13)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.set_xscale('log')
    ax3.set_yscale('log')

    # Adding the colorbar
    cbaxes = fig2.add_axes([0.15, 0.91, 0.72, 0.01])
    axcb = fig2.colorbar(line_segments,cax=cbaxes, orientation = 'horizontal')
    if name_var_colorbar=='zeta_law':
        axcb.mappable.set_clim(-6,2)
    else:
        axcb.mappable.set_clim(0,0.6)

    for i in range(len(dust_fluxes_mass_above_threshold_avg_dlogd_norm)):
        segs = np.zeros((dust_fluxes_mass_above_threshold_avg_dlogd_norm[i].dropna().shape[0], dust_fluxes_mass_above_threshold_avg_dlogd_norm[i].dropna().shape[1], 2))
        segs[:, :, 1] = dust_fluxes_mass_above_threshold_avg_dlogd_norm[i].dropna()
        segs[:, :, 0] = diameters.diam_mean
        line_segments = LineCollection(segs,  cmap=col_pal,linestyle='dotted')
        u_star = var_colorbar.loc[dust_fluxes_mass_above_threshold_avg_dlogd_norm[i].dropna().index]
        line_segments.set_array(np.asarray(u_star[name_var_colorbar]))
        ax4.add_collection(line_segments)
    ax4.set_xlim(0.18, 18)
    ax4.set_ylim(4 * 10 ** (-7), 10)
    ax4.set_ylabel('Norm. dM/dlogd', fontsize=16,labelpad=-3)
    plt.rc('ytick', labelsize=13)
    ax4.grid(b=True, which='major', color='k', linestyle='-')
    ax4.grid(b=True, which='minor', color='grey', linestyle='--')
    ax4.yaxis.set_minor_locator(AutoMinorLocator())
    ax4.set_xscale('log')
    ax4.set_yscale('log')

    # Adding the colorbar
    cbaxes = fig2.add_axes([0.15, 0.91, 0.72, 0.01])
    axcb = fig2.colorbar(line_segments,cax=cbaxes, orientation = 'horizontal')
    if name_var_colorbar=='zeta_law':
        axcb.mappable.set_clim(-6,2)
    else:
        axcb.mappable.set_clim(0,0.6)

    for i in range(len(dust_fluxes_mass_above_threshold_avg_dlogd_norm_lim)):
        segs = np.zeros((dust_fluxes_mass_above_threshold_avg_dlogd_norm_lim[i].iloc[:, 8:].dropna().shape[0], dust_fluxes_mass_above_threshold_avg_dlogd_norm_lim[i].iloc[:, 8:].dropna().shape[1], 2))
        segs[:, :, 1] = dust_fluxes_mass_above_threshold_avg_dlogd_norm_lim[i].iloc[:, 8:].dropna()
        segs[:, :, 0] = diameters.iloc[8:, :].diam_mean
        line_segments = LineCollection(segs,  cmap=col_pal,linestyle='dotted')
        u_star = var_colorbar.loc[dust_fluxes_mass_above_threshold_avg_dlogd_norm_lim[i].iloc[:, 8:].dropna().index]
        line_segments.set_array(np.asarray(u_star[name_var_colorbar]))
        ax6.add_collection(line_segments)
    ax6.set_xlim(0.18, 18)
    ax6.set_ylim(4 * 10 ** (-7), 10)
    ax6.set_ylabel('Norm. dM/dlogd (μgm⁻³)', fontsize=16,labelpad=-3)
    plt.rc('ytick', labelsize=13)
    ax6.grid(b=True, which='major', color='k', linestyle='-')
    ax6.grid(b=True, which='minor', color='grey', linestyle='--')
    ax6.yaxis.set_minor_locator(AutoMinorLocator())
    ax6.set_xscale('log')
    ax6.set_yscale('log')
    # Adding the colorbar
    cbaxes = fig2.add_axes([0.15, 0.91, 0.72, 0.01])
    axcb = fig2.colorbar(line_segments,cax=cbaxes, orientation = 'horizontal')
    if name_var_colorbar=='zeta_law':
        axcb.mappable.set_clim(-6,2)
        axcb.set_label('z/L', fontsize=16, labelpad=-40)
    else:
        axcb.mappable.set_clim(0,0.6)
        axcb.set_label('u* (m/s)', fontsize=16, labelpad=-40)


    #name = '/PSD_dust_fluxes.png'
    fig2.suptitle(title, fontsize=16)
    fig2.set_size_inches(16, 10)
    fig2.savefig(path_folder + name)





def plot_PSD_together_specific_timesteps(title,u_star,dust_fluxes_above_threshold_avg_dlogd,dust_fluxes_above_threshold_avg_dlogd_norm,dust_fluxes_mass_above_threshold_avg_dlogd,dust_fluxes_mass_above_threshold_avg_dlogd_norm,diameters,type_mean_diam,path_folder,name):
    #type_mean_diam=='mean' or type_mean_diam=='log_mean'
    #If we choose mean this means we use the intermediate value between the two ends of each size interval
    #if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
                np.log(diameters.diam_max) - np.log(diameters.diam_min))
    if type_mean_diam=='log_mean':
        diameters.diam_mean=mean_log_diam
    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,gridspec_kw={'hspace': 0.07})

    segs = np.zeros((dust_fluxes_above_threshold_avg_dlogd.shape[0], dust_fluxes_above_threshold_avg_dlogd.shape[1], 2))
    segs[:, :, 1] = dust_fluxes_above_threshold_avg_dlogd
    segs[:, :, 0] = diameters.diam_mean

    ax1.set_xlim(0.18, 18)
    ax1.set_ylim(10 ** 3, 6 * 10 ** 8)
    line_segments = LineCollection(segs, cmap='jet',linestyle='dotted')
    line_segments.set_array(np.asarray(u_star['u_star_law']))
    ax1.add_collection(line_segments)
    ax1.set_ylabel('dN/dlogd (# m⁻³)', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    # Adding the colorbar
    cbaxes = fig2.add_axes([0.15, 0.91, 0.72, 0.01])
    axcb = fig2.colorbar(line_segments,cax=cbaxes, orientation = 'horizontal')
    axcb.mappable.set_clim(0,0.6)

    segs = np.zeros((dust_fluxes_above_threshold_avg_dlogd_norm.shape[0], dust_fluxes_above_threshold_avg_dlogd_norm.shape[1], 2))
    segs[:, :, 1] = dust_fluxes_above_threshold_avg_dlogd_norm
    segs[:, :, 0] = diameters.diam_mean
    ax2.set_xlim(0.18, 18)
    ax2.set_ylim(1 * 10 ** (-4), 10)
    line_segments = LineCollection(segs,  cmap='jet',linestyle='dotted')
    line_segments.set_array(np.asarray(u_star['u_star_law']))
    ax2.add_collection(line_segments)
    ax2.set_ylabel('Norm. dN/dlogd', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    # Adding the colorbar
    cbaxes = fig2.add_axes([0.15, 0.91, 0.72, 0.01])
    axcb = fig2.colorbar(line_segments,cax=cbaxes, orientation = 'horizontal')
    axcb.mappable.set_clim(0,0.6)

    segs = np.zeros((dust_fluxes_mass_above_threshold_avg_dlogd.shape[0], dust_fluxes_mass_above_threshold_avg_dlogd.shape[1], 2))
    segs[:, :, 1] = dust_fluxes_mass_above_threshold_avg_dlogd
    segs[:, :, 0] = diameters.diam_mean
    ax3.set_xlim(0.18, 18)
    ax3.set_ylim(6 * 10 ** (-3), 4 * 10 ** (4))
    line_segments = LineCollection(segs,  cmap='jet',linestyle='dotted')
    line_segments.set_array(np.asarray(u_star['u_star_law']))
    ax3.add_collection(line_segments)
    ax3.set_ylabel('dM/dlogd (μgm⁻³)', fontsize=16)
    ax3.set_ylim(bottom=3 * 10 ** (-3), top=4 * 10 ** (4))
    plt.rc('ytick', labelsize=13)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.set_xscale('log')
    ax3.set_yscale('log')
    # Adding the colorbar
    cbaxes = fig2.add_axes([0.15, 0.91, 0.72, 0.01])
    axcb = fig2.colorbar(line_segments,cax=cbaxes, orientation = 'horizontal')
    axcb.mappable.set_clim(0,0.6)

    segs = np.zeros((dust_fluxes_mass_above_threshold_avg_dlogd_norm.shape[0], dust_fluxes_mass_above_threshold_avg_dlogd_norm.shape[1], 2))
    segs[:, :, 1] = dust_fluxes_mass_above_threshold_avg_dlogd_norm
    segs[:, :, 0] = diameters.diam_mean
    ax4.set_xlim(0.18, 18)
    ax4.set_ylim(4 * 10 ** (-7), 10)
    #ax4.set_ylim((np.array(dust_fluxes_mass_above_threshold_avg_dlogd_norm)).min(),
    #            (np.array(dust_fluxes_mass_above_threshold_avg_dlogd_norm)).max())
    line_segments = LineCollection(segs,  cmap='jet',linestyle='dotted')
    line_segments.set_array(np.asarray(u_star['u_star_law']))
    ax4.add_collection(line_segments)
    ax4.set_ylabel('Norm. dM/dlogd', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax4.grid(b=True, which='major', color='k', linestyle='-')
    ax4.grid(b=True, which='minor', color='grey', linestyle='--')
    ax4.yaxis.set_minor_locator(AutoMinorLocator())
    ax4.set_xscale('log')
    ax4.set_yscale('log')

    # Adding the colorbar
    cbaxes = fig2.add_axes([0.15, 0.91, 0.72, 0.01])
    axcb = fig2.colorbar(line_segments,cax=cbaxes, orientation = 'horizontal')
    axcb.mappable.set_clim(0,0.6)
    axcb.set_label('u* (m/s)',fontsize=16,labelpad = -40)

    #name = '/PSD_dust_fluxes.png'
    fig2.suptitle(title, fontsize=16)
    fig2.set_size_inches(16, 10)
    fig2.savefig(path_folder + name)


def plot_PSD_all_timesteps_limit_norm(title,u_star,dust_fluxes_above_threshold_avg_dlogd,dust_fluxes_above_threshold_avg_dlogd_norm,dust_fluxes_above_threshold_avg_dlogd_norm_lim,dust_fluxes_mass_above_threshold_avg_dlogd,dust_fluxes_mass_above_threshold_avg_dlogd_norm,dust_fluxes_mass_above_threshold_avg_dlogd_norm_lim,diameters,type_mean_diam,path_folder,name):
    #type_mean_diam=='mean' or type_mean_diam=='log_mean'
    #If we choose mean this means we use the intermediate value between the two ends of each size interval
    #if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
                np.log(diameters.diam_max) - np.log(diameters.diam_min))
    if type_mean_diam=='log_mean':
        diameters.diam_mean=mean_log_diam
    fig2, ((ax1, ax2,ax5), (ax3, ax4,ax6)) = plt.subplots(nrows=2, ncols=3, sharex=True, sharey=False,gridspec_kw={'hspace': 0.07})

    segs = np.zeros((dust_fluxes_above_threshold_avg_dlogd.shape[0], dust_fluxes_above_threshold_avg_dlogd.shape[1], 2))
    segs[:, :, 1] = dust_fluxes_above_threshold_avg_dlogd
    segs[:, :, 0] = diameters.diam_mean

    ax1.set_xlim(0.18, 18)
    ax1.set_ylim(10 ** 3, 6 * 10 ** 8)
    #ax1.set_ylim((np.array(dust_fluxes_above_threshold_avg_dlogd)).min(),
    #            (np.array(dust_fluxes_above_threshold_avg_dlogd)).max())
    line_segments = LineCollection(segs, cmap='jet',linestyle='dotted')
    line_segments.set_array(np.asarray(u_star['u_star_law']))
    ax1.add_collection(line_segments)
    ax1.set_ylabel('dN/dlogd (# m⁻³)', fontsize=16)
    ax1.set_ylim(bottom=10 ** 3, top=6 * 10 ** 8)
    # ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    #axcb = fig.colorbar(line_segments)
    #axcb.set_label('Line Number')
    #plt.show()


    segs = np.zeros((dust_fluxes_above_threshold_avg_dlogd_norm.shape[0], dust_fluxes_above_threshold_avg_dlogd_norm.shape[1], 2))
    segs[:, :, 1] = dust_fluxes_above_threshold_avg_dlogd_norm
    segs[:, :, 0] = diameters.diam_mean
    ax2.set_xlim(0.18, 18)
    ax2.set_ylim(2 * 10 ** (-6), 0.2)
    #ax2.set_ylim((np.array(dust_fluxes_above_threshold_avg_dlogd_norm)).min(),
    #            (np.array(dust_fluxes_above_threshold_avg_dlogd_norm)).max())
    line_segments = LineCollection(segs,  cmap='jet',linestyle='dotted')
    line_segments.set_array(np.asarray(u_star['u_star_law']))
    ax2.add_collection(line_segments)
    ax2.set_ylabel('Norm. dN/dlogd', fontsize=16)
    ax2.set_ylim(bottom=2 * 10 ** (-6), top=0.26)
    #ax2.set_ylim(bottom=2 * 10 ** (-6), top=0.2)
    # ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xscale('log')
    ax2.set_yscale('log')

    segs = np.zeros((dust_fluxes_above_threshold_avg_dlogd_norm_lim.shape[0], dust_fluxes_above_threshold_avg_dlogd_norm_lim.shape[1], 2))
    segs[:, :, 1] = dust_fluxes_above_threshold_avg_dlogd_norm_lim
    segs[:, :, 0] = diameters.iloc[8:,:].diam_mean
    ax5.set_xlim(0.18, 18)
    ax5.set_ylim(bottom=2 * 10 ** (-6), top=0.26)
    #ax3.set_ylim((np.array(dust_fluxes_mass_above_threshold_avg_dlogd)).min(),
    #            (np.array(dust_fluxes_mass_above_threshold_avg_dlogd)).max())
    line_segments = LineCollection(segs,  cmap='jet',linestyle='dotted')
    line_segments.set_array(np.asarray(u_star['u_star_law']))
    ax5.add_collection(line_segments)
    ax5.set_ylabel('Norm. dN/dlogd', fontsize=16)
    #ax5.set_ylim(bottom=7 * 10 ** (-3), top=4 * 10 ** (4))
    # ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax5.grid(b=True, which='major', color='k', linestyle='-')
    ax5.grid(b=True, which='minor', color='grey', linestyle='--')
    ax5.yaxis.set_minor_locator(AutoMinorLocator())
    ax5.set_xscale('log')
    ax5.set_yscale('log')

    segs = np.zeros((dust_fluxes_mass_above_threshold_avg_dlogd.shape[0], dust_fluxes_mass_above_threshold_avg_dlogd.shape[1], 2))
    segs[:, :, 1] = dust_fluxes_mass_above_threshold_avg_dlogd
    segs[:, :, 0] = diameters.diam_mean
    ax3.set_xlim(0.18, 18)
    ax3.set_ylim(7 * 10 ** (-3), 4 * 10 ** (4))
    #ax3.set_ylim((np.array(dust_fluxes_mass_above_threshold_avg_dlogd)).min(),
    #            (np.array(dust_fluxes_mass_above_threshold_avg_dlogd)).max())
    line_segments = LineCollection(segs,  cmap='jet',linestyle='dotted')
    line_segments.set_array(np.asarray(u_star['u_star_law']))
    ax3.add_collection(line_segments)
    ax3.set_ylabel('dM/dlogd (μgm⁻³)', fontsize=16)
    ax3.set_ylim(bottom=7 * 10 ** (-3), top=4 * 10 ** (4))
    # ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.set_xscale('log')
    ax3.set_yscale('log')

    segs = np.zeros((dust_fluxes_mass_above_threshold_avg_dlogd_norm.shape[0], dust_fluxes_mass_above_threshold_avg_dlogd_norm.shape[1], 2))
    segs[:, :, 1] = dust_fluxes_mass_above_threshold_avg_dlogd_norm
    segs[:, :, 0] = diameters.diam_mean
    ax4.set_xlim(0.18, 18)
    ax4.set_ylim(2 * 10 ** (-8), 0.2)
    #ax4.set_ylim((np.array(dust_fluxes_mass_above_threshold_avg_dlogd_norm)).min(),
    #            (np.array(dust_fluxes_mass_above_threshold_avg_dlogd_norm)).max())
    line_segments = LineCollection(segs,  cmap='jet',linestyle='dotted')
    line_segments.set_array(np.asarray(u_star['u_star_law']))
    ax4.add_collection(line_segments)
    ax4.set_ylabel('Norm. dM/dlogd', fontsize=16)
    ax4.set_ylim(bottom=2 * 10 ** (-8), top=0.2)
    # ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax4.grid(b=True, which='major', color='k', linestyle='-')
    ax4.grid(b=True, which='minor', color='grey', linestyle='--')
    ax4.yaxis.set_minor_locator(AutoMinorLocator())
    ax4.set_xscale('log')
    ax4.set_yscale('log')


    segs = np.zeros((dust_fluxes_mass_above_threshold_avg_dlogd_norm_lim.shape[0], dust_fluxes_mass_above_threshold_avg_dlogd_norm_lim.shape[1], 2))
    segs[:, :, 1] = dust_fluxes_mass_above_threshold_avg_dlogd_norm_lim
    segs[:, :, 0] = diameters.iloc[8:,:].diam_mean
    ax6.set_xlim(0.18, 18)
    ax6.set_ylim(2 * 10 ** (-8), 0.2)
    #ax4.set_ylim((np.array(dust_fluxes_mass_above_threshold_avg_dlogd_norm)).min(),
    #            (np.array(dust_fluxes_mass_above_threshold_avg_dlogd_norm)).max())
    line_segments = LineCollection(segs,  cmap='jet',linestyle='dotted')
    line_segments.set_array(np.asarray(u_star['u_star_law']))
    ax6.add_collection(line_segments)
    ax6.set_ylabel('Norm. dM/dlogd', fontsize=16)
    ax6.set_ylim(bottom=2 * 10 ** (-8), top=0.2)
    # ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax6.grid(b=True, which='major', color='k', linestyle='-')
    ax6.grid(b=True, which='minor', color='grey', linestyle='--')
    ax6.yaxis.set_minor_locator(AutoMinorLocator())
    ax6.set_xscale('log')
    ax6.set_yscale('log')

    # Adding the colorbar
    cbaxes = fig2.add_axes([0.15, 0.91, 0.72, 0.01])
    axcb = fig2.colorbar(line_segments,cax=cbaxes, orientation = 'horizontal')
    axcb.set_label('u* (m/s)',fontsize=16,labelpad = -40)

    #name = '/PSD_dust_fluxes.png'
    fig2.suptitle(title, fontsize=16)
    fig2.set_size_inches(16, 10)
    fig2.savefig(path_folder + name)


def plot_PSD_diffusive_flux(title,u_star,dust_fluxes_above_threshold_avg_dlogd,dust_fluxes_mass_above_threshold_avg_dlogd,diameters,type_mean_diam,path_folder,name):
    #type_mean_diam=='mean' or type_mean_diam=='log_mean'
    #If we choose mean this means we use the intermediate value between the two ends of each size interval
    #if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
                np.log(diameters.diam_max) - np.log(diameters.diam_min))
    if type_mean_diam=='log_mean':
        diameters.diam_mean=mean_log_diam
    fig2, ((ax1, ax3)) = plt.subplots(nrows=2, ncols=1, sharex=True, sharey=False,gridspec_kw={'hspace': 0.07})

    segs = np.zeros((dust_fluxes_above_threshold_avg_dlogd.shape[0], dust_fluxes_above_threshold_avg_dlogd.shape[1], 2))
    segs[:, :, 1] = dust_fluxes_above_threshold_avg_dlogd
    segs[:, :, 0] = diameters.diam_mean

    ax1.set_xlim(0.18, 18)
    #ax1.set_ylim(top=10 ** 8)
    #ax1.set_ylim(10 ** 2, 10 ** 8)
    ax1.set_ylim(0.1 , 10 ** 8)
    #ax1.set_ylim((np.array(dust_fluxes_above_threshold_avg_dlogd)).min(),
    #            (np.array(dust_fluxes_above_threshold_avg_dlogd)).max())
    line_segments = LineCollection(segs, cmap='jet',linestyle='dotted')
    line_segments.set_array(np.asarray(u_star['u_star_law']))
    ax1.add_collection(line_segments)
    ax1.set_ylabel('dN/dlogd (# m⁻³)', fontsize=16)
    # ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    #axcb = fig.colorbar(line_segments)
    #axcb.set_label('Line Number')
    #plt.show()


    segs = np.zeros((dust_fluxes_mass_above_threshold_avg_dlogd.shape[0], dust_fluxes_mass_above_threshold_avg_dlogd.shape[1], 2))
    segs[:, :, 1] = dust_fluxes_mass_above_threshold_avg_dlogd
    segs[:, :, 0] = diameters.diam_mean
    ax3.set_xlim(0.18, 18)
    #ax3.set_ylim(top= 3 * 10 ** (3))
    #ax3.set_ylim(10 ** (-4), 3 * 10 ** (3))
    ax3.set_ylim(10 ** (-7), 3 * 10 ** (3))
    #ax3.set_ylim((np.array(dust_fluxes_mass_above_threshold_avg_dlogd)).min(),
    #            (np.array(dust_fluxes_mass_above_threshold_avg_dlogd)).max())
    line_segments = LineCollection(segs,  cmap='jet',linestyle='dotted')
    line_segments.set_array(np.asarray(u_star['u_star_law']))
    ax3.add_collection(line_segments)
    ax3.set_ylabel('dM/dlogd (μgm⁻³)', fontsize=16)
    ax3.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.set_xscale('log')
    ax3.set_yscale('log')
    # Adding the colorbar
    cbaxes = fig2.add_axes([0.15, 0.91, 0.72, 0.01])
    axcb = fig2.colorbar(line_segments,cax=cbaxes, orientation = 'horizontal')
    axcb.set_label('u* (m/s)',fontsize=16,labelpad = -40)

    #name = '/PSD_dust_fluxes.png'
    fig2.suptitle(title, fontsize=16)
    fig2.set_size_inches(7, 10)
    fig2.savefig(path_folder + name)


def plot_PSD_diffusive_flux_u_star_per_bin(title,dust_fluxes_above_threshold_avg_dlogd_bin1,dust_fluxes_above_threshold_avg_dlogd_bin2,dust_fluxes_above_threshold_avg_dlogd_bin3,dust_fluxes_above_threshold_avg_dlogd_bin4,dust_fluxes_mass_above_threshold_avg_dlogd_bin1,dust_fluxes_mass_above_threshold_avg_dlogd_bin2,dust_fluxes_mass_above_threshold_avg_dlogd_bin3,dust_fluxes_mass_above_threshold_avg_dlogd_bin4,diameters,type_mean_diam,path_folder,name):
    #type_mean_diam=='mean' or type_mean_diam=='log_mean'
    #If we choose mean this means we use the intermediate value between the two ends of each size interval
    #if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval

    mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
                np.log(diameters.diam_max) - np.log(diameters.diam_min))
    if type_mean_diam=='log_mean':
        diameters.diam_mean=mean_log_diam

    fig2, ((ax1, ax3)) = plt.subplots(nrows=2, ncols=1, sharex=True, sharey=False,gridspec_kw={'hspace': 0.07})

    # Subplot particles
    ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd_bin1, '.-', markersize=4, color='grey')
    ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd_bin2, '.-', markersize=4, color='blue')
    ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd_bin3, '.-', markersize=4, color='green')
    ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd_bin4, '.-', markersize=4, color='orange')
    #ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd_bin5, '.-', markersize=4, color='red')
    #ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd_bin6, '.-', markersize=4, color='orange')
    #ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd_bin7, '.-', markersize=4, color='red')
    #ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd_bin8, '.-', markersize=4, color='brown')

    # plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax1.set_ylabel('dN/dlogd (# m⁻³)', fontsize=16)
    # ax1.set_ylim(bottom=0, top = 13)
    ax1.set_xlim(0.18, 18)
    ax1.set_ylim(10 ** 2, 10 ** 8)
    #ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')

    # Subplot mass
    ax3.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_avg_dlogd_bin1, '.-', label='(0.20-0.25]m/s',markersize=4, color='grey')
    ax3.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_avg_dlogd_bin2, '.-', label='(0.25-0.30]m/s',markersize=4, color='blue')
    ax3.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_avg_dlogd_bin3, '.-', label='(0.30-0.35]m/s',markersize=4, color='green')
    ax3.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_avg_dlogd_bin4, '.-', label='(0.35-0.40]m/s', markersize=4, color='orange')
    #ax3.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_avg_dlogd_bin5, '.-', markersize=4, color='red')
    #ax3.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_avg_dlogd_bin6, '.-', markersize=4, color='orange')
    #ax3.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_avg_dlogd_bin7, '.-', markersize=4, color='red')
    #ax3.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_avg_dlogd_bin8, '.-', markersize=4, color='brown')    # plt.ylim(-20, 40) #the maximum is around 27m/s
    ax3.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax3.set_ylabel('dM/dlogd (μgm⁻³)', fontsize=16)
    ax3.set_xlim(0.18, 18)
    ax3.set_ylim(10 ** (-4), 3 * 10 ** (3))
    # ax1.set_ylim(bottom=0, top = 13)
    ax3.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.set_xscale('log')
    ax3.set_yscale('log')

    #name = '/PSD_dust_fluxes.png'
    fig2.suptitle(title, fontsize=16)
    fig2.set_size_inches(7, 10)
    fig2.savefig(path_folder + name)


def plot_PSD_together_specific_mean_timesteps(title,dust_fluxes_above_threshold_avg_dlogd,dust_fluxes_above_threshold_avg_dlogd_norm,dust_fluxes_mass_above_threshold_avg_dlogd,dust_fluxes_mass_above_threshold_avg_dlogd_norm,dust_fluxes_above_threshold_avg_dlogd2,dust_fluxes_above_threshold_avg_dlogd_norm2,dust_fluxes_mass_above_threshold_avg_dlogd2,dust_fluxes_mass_above_threshold_avg_dlogd_norm2,diameters,type_mean_diam,path_folder,name):
    #type_mean_diam=='mean' or type_mean_diam=='log_mean'
    #If we choose mean this means we use the intermediate value between the two ends of each size interval
    #if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
                np.log(diameters.diam_max) - np.log(diameters.diam_min))
    if type_mean_diam=='log_mean':
        diameters.diam_mean=mean_log_diam
    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,gridspec_kw={'hspace': 0.07})

    # Subplot particles
    ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd, '.-', markersize=4, color='red')
    ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd2, '.-', markersize=4, color='blue')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax1.set_ylabel('dN/dlogd (# m⁻³)', fontsize=16)
    #ax1.set_ylim(bottom=10**3, top = 6*10**8)
    #ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')

    # Subplot particles
    ax2.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd_norm, '.-', markersize=4, color='red')
    ax2.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd_norm2, '.-', markersize=4, color='blue')
     # plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax2.set_ylabel('Norm. dN/dlogd', fontsize=16)
    #ax2.set_ylim(bottom=2*10**(-6), top = 0.2)
    #ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xscale('log')
    ax2.set_yscale('log')

    # Subplot mass
    ax3.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_avg_dlogd, '.-', markersize=4,color='red')
    ax3.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_avg_dlogd2, '.-', markersize=4,color='blue')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax3.set_ylabel('dM/dlogd (μgm⁻³)', fontsize=16)
    #ax3.set_ylim(bottom=7*10**(-3), top = 4*10**(4))
    ax3.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.set_xscale('log')
    ax3.set_yscale('log')

    # Subplot mass
    ax4.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_avg_dlogd_norm, '.-', markersize=4, label= 'Mean PSD WD (200-300)º', color='red')
    ax4.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_avg_dlogd_norm2, '.-', markersize=4, label= 'Mean PSD WD (50-150)º', color='blue')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    ax4.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax4.set_ylabel('Norm. dM/dlogd', fontsize=16)
    #ax4.set_ylim(bottom=2*10**(-8), top = 0.2)
    ax4.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax4.grid(b=True, which='major', color='k', linestyle='-')
    ax4.grid(b=True, which='minor', color='grey', linestyle='--')
    ax4.yaxis.set_minor_locator(AutoMinorLocator())
    ax4.set_xscale('log')
    ax4.set_yscale('log')

    #name = '/PSD_dust_fluxes.png'
    fig2.suptitle(title, fontsize=16)
    fig2.set_size_inches(16, 10)
    fig2.savefig(path_folder + name)


def plot_total_dust_flux_nb_per_bin(dataframe_15min, diameters,type_mean_diam,lab_15min,title, x,yaxis_log,rel_conc, path_folder, name_png):
    """This function allows to create a plot of the PSD during a time series"""
    # dataframe_15min, dataframe_1h and dataframe_2h must contain a column called "Cn" which is the total amount of particles (cm⁻3) in the whole range
    # dataframe_15min_mass, dataframe_1h_mass and dataframe_2h_mass must contain a column called "Cn_mass" which is the total amount of mass (microgr/m3) in the whole range
    # lab_15min, lab_1h, lab_2h : labels of the lines plotted in the figures
    # Title of the whole plot: example -> Fidas1 or Fidas2
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    # diameters dataframe with at least one column called "diam_mean"
    #type_mean_diam=='mean' or type_mean_diam=='log_mean'
    #If we choose mean this means we use the intermediate value between the two ends of each size interval
    #if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    hours, dateFmt, xlocator = type_plot(x)
    mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
                np.log(diameters.diam_max) - np.log(diameters.diam_min))

    #yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
    #rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes


    last_col=dataframe_15min.shape[1]-1
    fig, ax1= plt.subplots(nrows=1, ncols=1, sharex='col', sharey=False,gridspec_kw={'hspace': 0.2, 'wspace':0.3})
    #Subplot total number particles
    ax1.plot(dataframe_15min.index,
             dataframe_15min['Cn'], label=lab_15min,color='black', marker=".")
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    ax1.set_ylabel(title + '(#/(m²s))',fontsize=18)
    #ax1.set_yscale('log')
    #ax1.set_ylim(top = 8.5*10**7)
    ax1.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    #ax1.yaxis.set_minor_locator(AutoMinorLocator())

    ax2 = ax1.twinx()
    if type_mean_diam == 'log_mean':
        i = mean_log_diam
    else:
        i= diameters.diam_mean

    CS = ax2.contourf(dataframe_15min.index, i, np.transpose(dataframe_15min.iloc[:, 0:last_col]),
                      cmap='Dark2', alpha=0.5)
    if yaxis_log == True:
        ax2.set_yscale('log')
    p2 = ax2.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0]+0.022, 0.884, p2[2] - p2[0]-0.022, 0.015])
    cbar=plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out',length=2,pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label(title+'% per bin between 0.20-17.78µm (#/(m²s))', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label(title + ' per bin between 0.20-17.78µm (#/(m²s))', fontsize=13, labelpad=-10, y=0.8)
    ax2.set_ylabel('$d_P (µm)$',fontsize=18)
    leg1=ax1.legend(frameon=False,fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    #ax2.add_artist(leg1)
    #leg1.remove()
    ax1.set_xlim(dataframe_15min.index[0], dataframe_15min.index[len(dataframe_15min.index)-1])
    ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    return fig,ax1


def plot_total_dust_flux_mass_per_bin(dataframe_15min, diameters,type_mean_diam,lab_15min,title, x,yaxis_log,rel_conc, path_folder, name_png):
    """This function allows to create a plot of the PSD during a time series"""
    # dataframe_15min, dataframe_1h and dataframe_2h must contain a column called "Cn" which is the total amount of particles (cm⁻3) in the whole range
    # dataframe_15min_mass, dataframe_1h_mass and dataframe_2h_mass must contain a column called "Cn_mass" which is the total amount of mass (microgr/m3) in the whole range
    # lab_15min, lab_1h, lab_2h : labels of the lines plotted in the figures
    # Title of the whole plot: example -> Fidas1 or Fidas2
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    # diameters dataframe with at least one column called "diam_mean"
    #type_mean_diam=='mean' or type_mean_diam=='log_mean'
    #If we choose mean this means we use the intermediate value between the two ends of each size interval
    #if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    hours, dateFmt, xlocator = type_plot(x)
    mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
                np.log(diameters.diam_max) - np.log(diameters.diam_min))

    #yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
    #rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes


    last_col=dataframe_15min.shape[1]-1
    fig, ax1= plt.subplots(nrows=1, ncols=1, sharex='col', sharey=False,gridspec_kw={'hspace': 0.2, 'wspace':0.3})
    #Subplot total number particles
    ax1.plot(dataframe_15min.index,
             dataframe_15min['Cn_mass'], label=lab_15min,color='black', marker=".")
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    ax1.set_ylabel(title+'(µg/(m²s))',fontsize=18)
    #ax1.set_ylabel(' Diffusive flux (µg/(m²s))',fontsize=18)
    #ax1.set_yscale('log')
    #ax1.set_ylim(bottom=-1000, top = 4200)
    ax1.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    #ax1.yaxis.set_minor_locator(AutoMinorLocator())

    ax2 = ax1.twinx()
    if type_mean_diam == 'log_mean':
        i = mean_log_diam
    else:
        i= diameters.diam_mean
    #levels=np.linspace(-160, 480,9)
    CS = ax2.contourf(dataframe_15min.index, i, np.transpose(dataframe_15min.iloc[:, 0:last_col]),
                      cmap='tab10', alpha=0.5) #levels=levels, cmap='Dark2', Accent, Set1
    if yaxis_log == True:
        ax2.set_yscale('log')
    p2 = ax2.get_position().get_points().flatten()
    #ax2.set_ylim(bottom=-160, top = 420)
    ax_cbar1 = fig.add_axes([p2[0]+0.022, 0.884, p2[2] - p2[0]-0.022, 0.015])
    cbar=plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out',length=2,pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label(title+'% per bin between 0.20-17.78µm (µg/(m²s))', fontsize=13, labelpad=-10, y=0.8)
    else:
        #cbar.set_label(' Diffusive flux per bin between 0.19-27µm (µg/(m²s))', fontsize=13, labelpad=-10, y=0.8)
        cbar.set_label(title+' per bin between 0.20-17.78µm (µg/(m²s))', fontsize=13, labelpad=-10, y=0.8)
    ax2.set_ylabel('$d_P (µm)$',fontsize=18)
    leg1=ax1.legend(frameon=False,fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    #ax2.add_artist(leg1)
    #leg1.remove()
    ax1.set_xlim(dataframe_15min.index[0], dataframe_15min.index[len(dataframe_15min.index)-1])
    ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker


def plot_total_dust_flux_nb(dataframe_15min, diameters,type_mean_diam,lab_15min,title, x,yaxis_log,rel_conc, path_folder, name_png):
    """This function allows to create a plot of the PSD during a time series"""
    # dataframe_15min, dataframe_1h and dataframe_2h must contain a column called "Cn" which is the total amount of particles (cm⁻3) in the whole range
    # dataframe_15min_mass, dataframe_1h_mass and dataframe_2h_mass must contain a column called "Cn_mass" which is the total amount of mass (microgr/m3) in the whole range
    # lab_15min, lab_1h, lab_2h : labels of the lines plotted in the figures
    # Title of the whole plot: example -> Fidas1 or Fidas2
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    # diameters dataframe with at least one column called "diam_mean"
    #type_mean_diam=='mean' or type_mean_diam=='log_mean'
    #If we choose mean this means we use the intermediate value between the two ends of each size interval
    #if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    hours, dateFmt, xlocator = type_plot(x)
    mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
                np.log(diameters.diam_max) - np.log(diameters.diam_min))

    #yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
    #rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes


    last_col=dataframe_15min.shape[1]-1
    fig, ax1= plt.subplots(nrows=1, ncols=1, sharex='col', sharey=False,gridspec_kw={'hspace': 0.2, 'wspace':0.3})
    #Subplot total number particles
    ax1.plot(dataframe_15min.index,
             dataframe_15min['Cn'], label=lab_15min,color='black', marker=".")
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    ax1.set_ylabel(title+' (#/(m²s))',fontsize=18)
    #ax1.set_yscale('log')
    ax1.set_ylim(top = 8.5*10**7)
    ax1.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    #ax1.yaxis.set_minor_locator(AutoMinorLocator())
    leg1=ax1.legend(frameon=False,fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    #ax2.add_artist(leg1)
    #leg1.remove()
    ax1.set_xlim(dataframe_15min.index[0], dataframe_15min.index[len(dataframe_15min.index)-1])
    ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

def plot_total_dust_flux_mass(dataframe_15min, diameters,type_mean_diam,lab_15min,title, x,yaxis_log,rel_conc, path_folder, name_png):
    """This function allows to create a plot of the PSD during a time series"""
    # dataframe_15min, dataframe_1h and dataframe_2h must contain a column called "Cn" which is the total amount of particles (cm⁻3) in the whole range
    # dataframe_15min_mass, dataframe_1h_mass and dataframe_2h_mass must contain a column called "Cn_mass" which is the total amount of mass (microgr/m3) in the whole range
    # lab_15min, lab_1h, lab_2h : labels of the lines plotted in the figures
    # Title of the whole plot: example -> Fidas1 or Fidas2
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    # diameters dataframe with at least one column called "diam_mean"
    #type_mean_diam=='mean' or type_mean_diam=='log_mean'
    #If we choose mean this means we use the intermediate value between the two ends of each size interval
    #if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    hours, dateFmt, xlocator = type_plot(x)
    mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
                np.log(diameters.diam_max) - np.log(diameters.diam_min))

    #yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
    #rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes


    last_col=dataframe_15min.shape[1]-1
    fig, ax1= plt.subplots(nrows=1, ncols=1, sharex='col', sharey=False,gridspec_kw={'hspace': 0.2, 'wspace':0.3})
    #Subplot total number particles
    ax1.plot(dataframe_15min.index,
             dataframe_15min['Cn_mass'], label=lab_15min,color='black', marker=".")
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    ax1.set_ylabel(title+' (µg/(m²s))',fontsize=18)
    #ax1.set_yscale('log')
    ax1.set_ylim(bottom=-1000, top = 4200)
    ax1.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    #ax1.yaxis.set_minor_locator(AutoMinorLocator())
    leg1=ax1.legend(frameon=False,fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    #ax2.add_artist(leg1)
    #leg1.remove()
    ax1.set_xlim(dataframe_15min.index[0], dataframe_15min.index[len(dataframe_15min.index)-1])
    ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

def plot_comparison_total_dust_flux_nb(dataframe1_15min,dataframe2_15min,var,lab_dataframe1,lab_dataframe2,ylab, x,path_folder, name_png):
    """This function allows to create a plot of the PSD during a time series"""
    #var can be 'Cn' or 'Cn_mass'
    #ylab is the title of the ylabel. Example:' Diffusive flux (#/(m²s))'
    # lab_dataframe1,lab_dataframe2 : labels of the lines plotted in the figures
    # Title of the whole plot: example -> Fidas1 or Fidas2
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    # diameters dataframe with at least one column called "diam_mean"
    #type_mean_diam=='mean' or type_mean_diam=='log_mean'
    #If we choose mean this means we use the intermediate value between the two ends of each size interval
    #if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    hours, dateFmt, xlocator = type_plot(x)

    fig, ax1= plt.subplots(nrows=1, ncols=1, sharex='col', sharey=False,gridspec_kw={'hspace': 0.2, 'wspace':0.3})
    #Subplot total number particles
    ax1.plot(dataframe1_15min.index,
             dataframe1_15min[var], label=lab_dataframe1,color='red', marker=".")
    ax1.plot(dataframe2_15min.index,
             dataframe2_15min[var], label=lab_dataframe2,color='blue', marker=".")
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    ax1.set_ylabel(ylab,fontsize=18)
    #ax1.set_yscale('log')
    #ax1.set_ylim(top = 8.5*10**7)
    ax1.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    #ax1.yaxis.set_minor_locator(AutoMinorLocator())
    leg1=ax1.legend(frameon=False,fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    #ax2.add_artist(leg1)
    #leg1.remove()
    ax1.set_xlim(dataframe1_15min.index[0], dataframe1_15min.index[len(dataframe1_15min.index)-1])
    ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
