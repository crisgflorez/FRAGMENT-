##Program to plot at the same time wind and particles/cm³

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
from datetime import timedelta
import glob
from Open_netcdf_files import open_psd_level2_netcdf, open_datalogger_netcdf
#from sklearn.linear_model import LinearRegression
from wind_direction_mean_functions import wind_components, wind_direction, mean_sdir
from numpy.ma import masked_array
from filters1b_sonics3d import filters1b_sonics3d
from collections import OrderedDict
from sonics3d_axis_rotations import first_rotation, second_rotation
import openpyxl

########################################################################################################
# daily plot x==1; monthly plot x==2; hourly plot x==3
x = 2

# Select observations between two datetimes
#datalogger8=datalogger1.loc['2019-09-08 00:00:00':'2019-09-09 00:00:00']
if x == 1:
    hours = md.HourLocator(interval=2) #interval=2 means mark every two hours at 00min
    dateFmt = md.DateFormatter('%d%b %H:%M')
    xlocator = md.HourLocator(interval=1) #interval=1 means mark every hour

if x == 2:
    hours = md.DayLocator(interval=2) #mark every day at 00min
    dateFmt = md.DateFormatter('%d%b')
    xlocator = md.HourLocator(byhour=[0]) #Limits the datetimes to those whose hours are equal to 12

if x == 3:
    hours = md.MinuteLocator(interval=30)
    dateFmt = md.DateFormatter('%d%b %H:%M')
    xlocator = md.MinuteLocator(byminute=[0, 15, 30, 45], interval=1)
############################################################################################################

############## NETCDF FILES FIDAS1_UPPER AND FIDAS2_LOWER ################################
#Specify the path of the file that you want to open
path_lower= ['/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev2/fidas2_lower/psd_lower_15avg_20190903_111500.nc', '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev2/fidas2_lower/psd_lower_15avg_20190907_111500.nc']
path_upper= ['/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev2/fidas1_upper/psd_upper_15avg_20190903_111500.nc', '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev2/fidas1_upper/psd_upper_15avg_20190907_111500.nc']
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

###We calculate the ratio of P/cm³ between upper and lower fidas
Ratio_lower_upper= psd_dataframe_lower/psd_dataframe_upper
Ratio_upper_lower= psd_dataframe_upper/psd_dataframe_lower



# We calculate total particle number concentration from 0.1 to 27 micrometers
psd_dataframe_upper['Cn'] = psd_dataframe_upper.iloc[:, 0:78].sum(axis=1)
psd_dataframe_lower['Cn'] = psd_dataframe_lower.iloc[:, 0:78].sum(axis=1)

# We calculate total mass concentration from 0.1 to 27 micrometers
psd_dataframe_upper_mass['Cn_mass'] = psd_dataframe_upper_mass.iloc[:, 0:78].sum(axis=1)
psd_dataframe_lower_mass['Cn_mass'] = psd_dataframe_lower_mass.iloc[:, 0:78].sum(axis=1)


path_folder = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/AGU_2020/'
def plot_total_nb_concent_two_heights(psd_dataframe_upper, psd_dataframe_lower, psd_dataframe_upper_mass, psd_dataframe_lower_mass):

    label_name_fidas_lower_1stperiod = 'Particle concentration at 1.69 m'
    label_name_fidas_lower_2ndperiod = 'Particle concentration at 1.83 m'
    fig, (ax1,ax2) = plt.subplots(2, sharex=True,gridspec_kw={'hspace': 0.07})

    #Subplot total number particles
    ax1.plot(psd_dataframe_lower['2019-09-03 11:15:00':'2019-09-07 09:45:00'].index,
             psd_dataframe_lower['Cn'].loc['2019-09-03 11:15:00':'2019-09-07 09:45:00'],
             label=label_name_fidas_lower_1stperiod, color='red')
    ax1.plot(psd_dataframe_lower['2019-09-07 11:15:00':'2019-10-01 08:15:00'].index,
             psd_dataframe_lower['Cn'].loc['2019-09-07 11:15:00':'2019-10-01 08:15:00'],
             label=label_name_fidas_lower_2ndperiod, color='orange')
    ax1.plot(psd_dataframe_upper.index, psd_dataframe_upper['Cn'], '--', markersize=2,
             label='Particle concentration at 3.47m', color='green')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    ax1.legend(framealpha=1, frameon=True, fontsize=18, markerscale=4, loc='best')
    ax1.set_ylabel('cm⁻³',fontsize=18)
    ax1.set_ylim(bottom=0, top = 1200)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xlim(psd_dataframe_upper.index[0], psd_dataframe_upper.index[len(psd_dataframe_upper.index)-1])
    ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

    #Subplot total mass concentration
    label_name_fidas_lower_1stperiod = 'Mass concentration at 1.69 m'
    label_name_fidas_lower_2ndperiod = 'Mass concentration at 1.83 m'
    ax2.plot(psd_dataframe_lower_mass['2019-09-03 11:15:00':'2019-09-07 09:45:00'].index, psd_dataframe_lower_mass['Cn_mass'].loc['2019-09-03 11:15:00':'2019-09-07 09:45:00'], label=label_name_fidas_lower_1stperiod, color='red')
    ax2.plot(psd_dataframe_lower_mass['2019-09-07 11:15:00':'2019-10-01 08:15:00'].index, psd_dataframe_lower_mass['Cn_mass'].loc['2019-09-07 11:15:00':'2019-10-01 08:15:00'], label=label_name_fidas_lower_2ndperiod, color='orange')
    ax2.plot(psd_dataframe_upper.index, psd_dataframe_upper_mass['Cn_mass'], '--', markersize=2, label='Mass concentration at 3.47 m', color='green')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    ax2.legend(framealpha=1, frameon=True, fontsize=18, markerscale=4, loc='best')
    ax2.set_ylabel('μg/m³',fontsize=18)
    ax2.set_ylim(bottom=0, top = 54000)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xlim(psd_dataframe_upper_mass.index[0], psd_dataframe_upper_mass.index[len(psd_dataframe_upper_mass.index)-1])
    ax2.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax2.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax2.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    name = '/total_nb_mass_concent_two_heights.png'
    fig.set_size_inches(18, 10)
    fig.savefig(path_folder + name)


def plot_total_nb_concent(psd_dataframe_upper, psd_dataframe_lower):

    label_name_fidas_lower_1stperiod = 'Total P/cm³ at 1.69m'
    label_name_fidas_lower_2ndperiod = 'Total P/cm³ at 1.83m'
    fig, (ax1,ax2) = plt.subplots(2, sharex=True,gridspec_kw={'hspace': 0.07})

    #Subplot total number particles
    ax1.plot(psd_dataframe_upper.index, psd_dataframe_upper['Cn'], '.-', markersize=2, label='Total P/cm³ at 3.47m', color='red')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax1.set_ylabel('P/cm³',fontsize=16)
    ax1.set_ylim(bottom=0, top = 1200)
    plt.rc('ytick', labelsize=13)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xlim(psd_dataframe_upper.index[0], psd_dataframe_upper.index[len(psd_dataframe_upper.index)-1])
    ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

    #Subplot total number particles
    ax2.plot(psd_dataframe_lower['2019-09-03 11:15:00':'2019-09-07 09:45:00'].index, psd_dataframe_lower['Cn'].loc['2019-09-03 11:15:00':'2019-09-07 09:45:00'], '.-', markersize=2, label=label_name_fidas_lower_1stperiod, color='blue')
    ax2.plot(psd_dataframe_lower['2019-09-07 11:15:00':'2019-10-01 08:15:00'].index, psd_dataframe_lower['Cn'].loc['2019-09-07 11:15:00':'2019-10-01 08:15:00'], '.-', markersize=2, label=label_name_fidas_lower_2ndperiod, color='purple')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    ax2.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax2.set_ylabel('P/cm³',fontsize=16)
    ax2.set_ylim(bottom=0, top = 1200)
    plt.rc('ytick', labelsize=13)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xlim(psd_dataframe_upper.index[0], psd_dataframe_upper.index[len(psd_dataframe_upper.index)-1])
    ax2.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax2.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax2.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    name = '/total_nb_concent.png'
    fig.set_size_inches(16, 10)
    fig.savefig(path_folder + name)


def plot_total_mass_concent(psd_dataframe_upper_mass, psd_dataframe_lower_mass):

    label_name_fidas_lower_1stperiod = 'Total μg/m³ at 1.69m'
    label_name_fidas_lower_2ndperiod = 'Total μg/m³ at 1.83m'
    fig, (ax1,ax2) = plt.subplots(2, sharex=True,gridspec_kw={'hspace': 0.07})

    #Subplot total number particles
    ax1.plot(psd_dataframe_upper.index, psd_dataframe_upper_mass['Cn_mass'], '--', markersize=2, label='Total μg/m³ at 3.47m', color='green')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax1.set_ylabel('μg/m³',fontsize=16)
    ax1.set_ylim(bottom=0, top = 54000)
    plt.rc('ytick', labelsize=13)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xlim(psd_dataframe_upper_mass.index[0], psd_dataframe_upper_mass.index[len(psd_dataframe_upper_mass.index)-1])
    ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

    #Subplot total number particles
    ax2.plot(psd_dataframe_lower_mass['2019-09-03 11:15:00':'2019-09-07 09:45:00'].index, psd_dataframe_lower_mass['Cn_mass'].loc['2019-09-03 11:15:00':'2019-09-07 09:45:00'], '--', markersize=2, label=label_name_fidas_lower_1stperiod, color='yellow')
    ax2.plot(psd_dataframe_lower_mass['2019-09-07 11:15:00':'2019-10-01 08:15:00'].index, psd_dataframe_lower_mass['Cn_mass'].loc['2019-09-07 11:15:00':'2019-10-01 08:15:00'], '--', markersize=2, label=label_name_fidas_lower_2ndperiod, color='orange')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    ax2.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax2.set_ylabel('μg/m³',fontsize=16)
    ax2.set_ylim(bottom=0, top = 54000)
    plt.rc('ytick', labelsize=13)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xlim(psd_dataframe_upper.index[0], psd_dataframe_upper.index[len(psd_dataframe_upper.index)-1])
    ax2.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax2.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax2.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    name = '/total_mass_concent.png'
    fig.set_size_inches(16, 10)
    fig.savefig(path_folder + name)

def plot_total_mass_and_nb_concent(psd_dataframe_upper, psd_dataframe_lower,psd_dataframe_upper_mass, psd_dataframe_lower_mass):
    label_name_fidas_lower_1stperiod = 'Total μg/m³ at 1.69m'
    label_name_fidas_lower_2ndperiod = 'Total μg/m³ at 1.83m'
    fig, (ax1,ax2) = plt.subplots(2, sharex=True,gridspec_kw={'hspace': 0.07})

    ax3 = ax1.twinx()
    ax3.set_ylabel('μg/m³',fontsize=16)
    #ax3.set_yticks(np.linspace(5, 85, 9))
    ax3.set_ylim(bottom=0, top = 54000)
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    lns2 = ax3.plot(psd_dataframe_upper.index, psd_dataframe_upper_mass['Cn_mass'], '--', markersize=2, label='Total μg/m³ at 3.47m', color='green')
    lns1 = ax1.plot(psd_dataframe_upper.index, psd_dataframe_upper['Cn'], '.-', markersize=2, label='Total P/cm³ at 3.47m', color='red')
    lns = lns1 + lns2
    labs = [l.get_label() for l in lns]
    ax1.legend(lns, labs, loc='upper right', fontsize=12, markerscale=4)  # Legend
    ax1.set_ylabel('P/cm³',fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    #ax1.set_yticks(np.linspace(15, 55, 9))
    ax1.set_ylim(bottom=0, top = 1200)
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xlim(psd_dataframe_upper.index[0], psd_dataframe_upper.index[len(psd_dataframe_upper.index)-1])
    ax1.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    ax4 = ax2.twinx()
    ax4.set_ylabel('μg/m³',fontsize=16)
    #ax3.set_yticks(np.linspace(5, 85, 9))
    ax4.set_ylim(bottom=0, top = 54000)
    ax4.yaxis.set_minor_locator(AutoMinorLocator())
    lns3 = ax4.plot(psd_dataframe_lower_mass['2019-09-03 11:15:00':'2019-09-07 09:45:00'].index,
             psd_dataframe_lower_mass['Cn_mass'].loc['2019-09-03 11:15:00':'2019-09-07 09:45:00'], '--', markersize=2,
             label='Total μg/m³ at 1.69m', color='yellow')
    lns4 = ax4.plot(psd_dataframe_lower_mass['2019-09-07 11:15:00':'2019-10-01 08:15:00'].index,
             psd_dataframe_lower_mass['Cn_mass'].loc['2019-09-07 11:15:00':'2019-10-01 08:15:00'], '--', markersize=2,
             label='Total μg/m³ at 1.83m', color='orange')

    lns1 = ax2.plot(psd_dataframe_lower['2019-09-03 11:15:00':'2019-09-07 09:45:00'].index,
             psd_dataframe_lower['Cn'].loc['2019-09-03 11:15:00':'2019-09-07 09:45:00'], '.-', markersize=2,
             label='Total P/cm³ at 1.69m', color='blue')
    lns2 = ax2.plot(psd_dataframe_lower['2019-09-07 11:15:00':'2019-10-01 08:15:00'].index,
             psd_dataframe_lower['Cn'].loc['2019-09-07 11:15:00':'2019-10-01 08:15:00'], '.-', markersize=2,
             label='Total P/cm³ at 1.83m', color='purple')
    lns = lns1 + lns2 + lns3 +lns4
    labs = [l.get_label() for l in lns]
    ax2.legend(lns, labs, loc='upper right', fontsize=12, markerscale=4)  # Legend
    ax2.set_ylabel('P/cm³',fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    #ax1.set_yticks(np.linspace(15, 55, 9))
    ax2.set_ylim(bottom=0, top = 1200)
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xlim(psd_dataframe_upper.index[0], psd_dataframe_upper.index[len(psd_dataframe_upper.index)-1])
    ax2.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax2.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax2.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    name = '/total_nb_and_mass_concent.png'
    fig.set_size_inches(16, 10)
    fig.savefig(path_folder + name)


nb_dust_event = 0
path_folder = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/AGU_2020/'
plot_total_nb_concent(psd_dataframe_upper, psd_dataframe_lower)
plot_total_mass_concent(psd_dataframe_upper_mass, psd_dataframe_lower_mass)
plot_total_mass_and_nb_concent(psd_dataframe_upper, psd_dataframe_lower,psd_dataframe_upper_mass, psd_dataframe_lower_mass)


############## NETCDF FILES DATALOGGER 2 ################################
#We specify the frequency of the data (for 3dsonics is '20L' #every 0.02 seconds) and the path where we have the netcdf files
Freq = '20L'
dat_nb = 2 #dat_nb=1 refers to datalogger1 and dat_nb=2 refers to datalogger2
path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1a/3dsonics/tson.nc'  #Path where it is the sonic temperature file
tson = open_datalogger_netcdf(path, Freq, dat_nb)
tson = tson.replace(-9999, np.nan) #This is to replace all the -9999 by nans
sonics3d_tson01_mean = tson.tson01.mean()
sonics3d_tson03_mean = tson.tson03.mean()

path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1a/3dsonics/u.nc'  #Path where it is u file
u = open_datalogger_netcdf(path, Freq, dat_nb)
u = u.replace(-9999, np.nan) #This is to replace all the -9999 by nans

path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1a/3dsonics/v.nc'  #Path where it is v file
v = open_datalogger_netcdf(path, Freq, dat_nb)
v = v.replace(-9999, np.nan) #This is to replace all the -9999 by nans

path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1a/3dsonics/w.nc'  #Path where it is w file
w = open_datalogger_netcdf(path, Freq, dat_nb)
w = w.replace(-9999, np.nan) #This is to replace all the -9999 by nans

days_campaign = list(OrderedDict.fromkeys(list(u.index.day)))
initial_time = u.index[0]
end_time = initial_time + timedelta(days=1) - timedelta(seconds=0.02)
sonics3d = list(range(len(days_campaign)))
for i in range(len(days_campaign)):
    print(i)
    print(initial_time)
    print(end_time)
    sonics3d[i] = pd.concat([u[initial_time:end_time], v[initial_time:end_time], w[initial_time:end_time], tson[initial_time:end_time]], axis=1)
    initial_time = end_time + timedelta(seconds=0.02)
    end_time = end_time + timedelta(days=1)

del u,v,w,tson
sonics3d_filtered = list(range(len(days_campaign)))
sonics3d_avg15min = list(range(len(days_campaign)))
sonics3d_first_rotation = list(range(len(days_campaign)))
sonics3d_first_rotation_avg15min = list(range(len(days_campaign)))
sonics3d_second_rotation = list(range(len(days_campaign)))
sonics3d_second_rotation_avg15min = list(range(len(days_campaign)))
u01w01 = list(range(len(days_campaign)))
u03w03 = list(range(len(days_campaign)))
friction_velocity_1m = list(range(len(days_campaign)))
friction_velocity_3m = list(range(len(days_campaign)))
friction_velocity_surface = list(range(len(days_campaign)))

for i in range(len(days_campaign)):
    print(i)
    sonics3d_filtered[i] = filters1b_sonics3d(sonics3d[i], sonics3d_tson01_mean, sonics3d_tson03_mean)

del sonics3d

for i in range(len(days_campaign)):
    #We do a 15-min average
    sonics3d_avg15min[i] = sonics3d_filtered[i].resample('15min', label='right').mean() #from 00:00:00.00 to 00:14:59.98 we assign 00:15:00

    #We apply a first horizontal rotation so that u represents the horizontal component along the mean wind direction x and v the horizontal component along the transverse direction y
    sonics3d_first_rotation[i] = first_rotation(sonics3d_avg15min[i], sonics3d_filtered[i])
    sonics3d_first_rotation_avg15min[i] = sonics3d_first_rotation[i].resample('15min', label='right').mean()  # from 00:00:00.00 to 00:14:59.98
    #We apply a second rotation around y axis so as the mean vertical veocity is zero
    sonics3d_second_rotation[i] = second_rotation(sonics3d_avg15min[i], sonics3d_first_rotation[i], sonics3d_first_rotation_avg15min[i])
    sonics3d_second_rotation_avg15min[i] = sonics3d_second_rotation[i].resample('15min', label='right').mean()  # from 00:00:00.00 to 00:14:59.98

    ################################### EDDY COVARIANCE METHOD TO CALCULATE FRICTION VELOCITY##########################################
    #function cov of python calculate the covariance by dividing per n-1 instead of n
    #when there is a nan automatically cov deletes that pair of data
    #min_periods=30000 makes that the covariance is only calculated when there are at least 10min of data. If this not happen then it is written a nan
    u01w01 = sonics3d_second_rotation[i].groupby(pd.Grouper(freq='15Min', closed='left',label='right')).apply(lambda x: x['u01'].cov(x['w01'],min_periods=30000))
    u03w03 = sonics3d_second_rotation[i].groupby(pd.Grouper(freq='15Min', closed='left',label='right')).apply(lambda x: x['u03'].cov(x['w03'],min_periods=30000))
    u_star_1m = (abs(u01w01))**(1/2)
    u_star_3m = (abs(u03w03))**(1/2)

    #Linear extrapolation to calculate friction velocity at surface
    #u*(z=1)=a*1+u*0
    #u*(z=3)=a*3+u*0
    #u*0=u(z=1)-a   u*0=u(Z=3)-3a  -->  a= [u(z=3) - u(z=1)]/2
    a = (u_star_3m - u_star_1m)/2
    friction_velocity_1m[i] = u_star_1m.to_frame()
    friction_velocity_3m[i] = u_star_3m.to_frame()
    u_star = (u_star_1m-a).to_frame()
    u_star.columns = ['u_star_surface']
    friction_velocity_surface[i] = u_star
    #friction_velocity_3m_surface=friction_velocity_3m-3*a

del sonics3d_filtered, sonics3d_first_rotation, sonics3d_second_rotation

friction_velocity_surface_total = pd.DataFrame()
friction_velocity_1m_total = pd.DataFrame()
friction_velocity_3m_total = pd.DataFrame()

for i in range(len(days_campaign)):
    val = friction_velocity_surface[i]
    val2 = friction_velocity_1m[i]
    val3 = friction_velocity_3m[i]
    friction_velocity_surface_total = friction_velocity_surface_total.append(val)
    friction_velocity_1m_total = friction_velocity_1m_total.append(val2)
    friction_velocity_3m_total = friction_velocity_3m_total.append(val3)


friction_velocity_1m_total.columns = ['u_star_1m']
friction_velocity_3m_total.columns = ['u_star_3m']
friction_velocity_surface_total.columns = ['u_star_surface']

friction_velocities = pd.concat([friction_velocity_surface_total, friction_velocity_1m_total, friction_velocity_3m_total], axis=1)
friction_velocities.to_excel('/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev2/friction_velocities.xlsx', na_rep="nan")
friction_velocities.to_excel('/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/friction_velocities.xlsx', na_rep="nan")

def plot_friction_velocity(friction_velocity_surface_total,friction_velocity_1m_total,friction_velocity_3m_total):

    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    #plt.scatter(datalogger1.index, datalogger1['w01'], label='w01 at 1m', marker='.',s=2)
    plt.plot(friction_velocity_surface_total.index, friction_velocity_surface_total['u_star_surface'], '.-', markersize=2, color='blue', label='u*_surface')
    plt.plot(friction_velocity_1m_total.index, friction_velocity_1m_total['u_star_1m'], '.-', markersize=2, color='red', label='u*_1m')
    plt.plot(friction_velocity_3m_total.index, friction_velocity_3m_total['u_star_3m'], '.-', markersize=2, color='orange', label='u*_3m')
    #plt.ylim(-10, 10) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('Friction velocity (m/s)',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(friction_velocity_surface_total.index[0], friction_velocity_surface_total.index[len(friction_velocity_surface_total.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    ax2 = ax3.twinx()
    mn, mx = ax3.get_ylim()
    ax2.set_ylim(mn * 3600 / 1000, mx * 3600 / 1000)
    ax2.set_yticks(np.linspace(mn, mx * 3600 / 1000, 7))
    ax2.set_ylabel('Friction velocity (km/h)',fontsize=16)
    plt.tight_layout()
    name = '/friction_velocity_ec_whole_campaign.png'
    fig.set_size_inches(16, 10)
    fig.savefig(path_folder + name)


path_folder = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/AGU_2020/'
plot_friction_velocity(friction_velocity_surface_total,friction_velocity_1m_total,friction_velocity_3m_total)






###We calculate the ratio of P/cm³ between upper and lower fidas
Ratio_lower_upper= psd_dataframe_lower/psd_dataframe_upper
Ratio_upper_lower= psd_dataframe_upper/psd_dataframe_lower

Ratio_lower_upper = Ratio_lower_upper.replace([np.inf], np.nan)
Ratio_upper_lower = Ratio_upper_lower.replace([np.inf], np.nan)

Ratio_upper_lower.iloc[np.where(Ratio_upper_lower>500)]

fig, ax = plt.subplots()
levels = [0, 1, 10, 20, 100, 500,3000]

# pick the desired colormap, sensible levels, and define a normalization
# instance which takes data values and translates those into levels.
cmap = plt.get_cmap('Set1')
norm = matplotlib.colors.BoundaryNorm(levels, ncolors=cmap.N, clip=True)

cm = ax.pcolormesh(Ratio_lower_upper.index, diameters.diam_mean, Ratio_upper_lower.T, cmap=cmap, norm=norm, shading='nearest')
fig.colorbar(cm, ax=ax)


x=np.array([1,2,3,4,5,6,7])
#x= Ratio_upper_lower.index[0:7]
x= Ratio_upper_lower.index[0:6]
y= diameters.diam_min[70:75]
Z=Ratio_upper_lower.iloc[1:6,70:74]

Z.iloc[1,0]=5
Z.iloc[0,2]=np.nan
Z.iloc[0,0]=10
Z.iloc[1,3]=np.inf
Z.iloc[2,2]=7
fig, ax = plt.subplots()
cmap = plt.get_cmap('Set1')
levels = [0, 1,2, 3, 5,7, 8, 12]
norm = matplotlib.colors.BoundaryNorm(levels, ncolors=cmap.N, clip=True)
cm = ax.pcolormesh(x, y, Z.T, cmap=cmap, norm=norm,shading='flat')
fig.colorbar(cm, ax=ax)
ax.set_yscale('log')