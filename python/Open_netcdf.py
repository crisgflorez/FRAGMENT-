#!/usr/bin/env python

import pandas as pd
import numpy as np
import netCDF4 as nc4
from netCDF4 import Dataset as nc
import matplotlib.pyplot as plt
import numpy.ma as ma

######
x = 1 #This means opening data from datalogger 1. Time resolution = 1s
#x = 2 #This means opening data from datalogger 2. Time resolution = 0.02 s (50Hz)

if x==1:
    Freq='1S' #every second
    # Open netcdf file from datalogger 1
    # List of instruments connected to datalogger 1: rtd_temp, barometer, logger, radiometer, raingauge, temp_RH, 2dsonics, reflectometers
    instrument = '/rtd_temp/'
    # List of variables: t, p015, battan, tan, battlog, tlog, rswin, rswout, trad, rlwin, radout, prec, t005, rh005,  wspd, sdir,  smcv, smch1, smch2,
    nc_name = 't'
    lev = '/lev1a'
    path = "/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES" +lev+ instrument + nc_name + '.nc'
else:
    Freq='20L' #every 0.02 seconds
    # Open netcdf file from datalogger 2
    # List of instruments connected to datalogger 2: 3dsonics
    instrument = '/3dsonics/'
    # List of variables: u, v, w, tson, diag
    nc_name='u'
    lev = '/lev1a'
    path = "/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES" +lev+ instrument + nc_name + '.nc'

######


#Open netcdf file
f = nc(path, "r", format="NETCDF4")

#First examination of the netcdf file
f.variables

for ncvar_name in f.variables:
    # List of name, units and shape of the variables in the netcdf file
    print(ncvar_name, f.variables[ncvar_name].units, f.variables[ncvar_name].shape)


#Saving the metadata of time
time_metadata = f.variables['time']
if x==1:
    time_start = time_metadata.getncattr('units')[14:34]
else:
    time_start = time_metadata.getncattr('units')[26:48]

#Accessing data from time, latitude, longitude and altitude
time = ma.getdata(f.variables['time'][:])
date_time = pd.date_range(time_start, periods= time.shape[0], tz='UTC', freq=Freq) #this is for datalogger2  time resolution = 0.02s
latitude = ma.getdata(f.variables['latitude'][:])
longitude = ma.getdata(f.variables['longitude'][:])
altitude =  ma.getdata(f.variables['altitude'][:])

#We construct a dataframe with datetime and main variables of the netcdf file
dataframe=pd.DataFrame()
dataframe['date_time']=date_time

for idx, ncvar_name in enumerate(list(f.variables)[5:]):
    ncvar = f.variables[ncvar_name][:]
    # Removing the mask
    ncvar = ma.getdata(ncvar)
    dataframe[ncvar_name]=ncvar

dataframe = dataframe.set_index('date_time', inplace=False)  # setting column 'date' as index column
#Close the netcdf file
f.close()







#dat2=dataframe.loc['2019-09-19 00:00:00':'2019-09-20 00:00:00']
#dat2['t01'] = np.where((dat2['t01'] == -9999), np.nan, dat2['t01'])
dataframe['wspd004'] = np.where((dataframe['wspd004'] == -9999), np.nan, dataframe['wspd004'])
dataframe['wspd008'] = np.where((dataframe['wspd008'] == -9999), np.nan, dataframe['wspd008'])
dataframe['wspd02'] = np.where((dataframe['wspd02'] == -9999), np.nan, dataframe['wspd02'])
dataframe['wspd05'] = np.where((dataframe['wspd05'] == -9999), np.nan, dataframe['wspd05'])
dataframe['wspd10'] = np.where((dataframe['wspd10'] == -9999), np.nan, dataframe['wspd10'])

#To plot
def plot_pressure(datalogger1) :
    ####BP_mmbar inside datalogger1
    fig, ax1 = plt.subplots()
    plt.scatter(datalogger1.index, datalogger1['Diag_CSAT3B_1'], label='Diag_CSAT3B_1', marker='.',s=2)
    plt.rc('ytick', labelsize=13)
    plt.ylabel('Temperature analog sensor (ºC)',fontsize=16)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax1.set_xlim(datalogger1.index[0], datalogger1.index[len(datalogger1.index) - 1])
    ax1.xaxis.set_major_formatter(dateFmt)
    ax1.xaxis.set_major_locator(hours)
    ax1.xaxis.set_minor_locator(xlocator)
    plt.tight_layout()
    fig.set_size_inches(16, 10)

def plot_windsonic(datalogger1):
    ####WINDSONICS
    ###Heights: WS_1:0,4m; WS_2:0,8m; WS_3:2m; WS_4:5m; WS_5:10m
    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    plt.scatter(datalogger1.index, datalogger1['wspd004'], label='WS_1 at 0.4m', marker='.',s=2)
    plt.scatter(datalogger1.index, datalogger1['wspd008'], label='WS_2 at 0.8m', marker='.',s=2)
    plt.scatter(datalogger1.index, datalogger1['wspd02'], label='WS_3 at 2m', marker='.',s=2)
    plt.scatter(datalogger1.index, datalogger1['wspd05'], label='WS_4 at 5m', marker='.',s=2)
    plt.scatter(datalogger1.index, datalogger1['wspd10'], label='WS_5 at 10m', marker='.',s=2)
    plt.ylim(0, 30) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('Wind (m/s)',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(datalogger1.index[0], datalogger1.index[len(datalogger1.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    ax2 = ax3.twinx()
    mn, mx = ax3.get_ylim()
    ax2.set_ylim(mn * 3600 / 1000, mx * 3600 / 1000)
    ax2.set_yticks(np.linspace(mn, mx * 3600 / 1000, 7))
    ax2.set_ylabel('Wind (km/h)',fontsize=16)
    plt.tight_layout()
    fig.set_size_inches(16, 10)