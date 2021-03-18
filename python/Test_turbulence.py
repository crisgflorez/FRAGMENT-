#!/usr/bin/env python

import pandas as pd
import numpy as np
import netCDF4 as nc4
from netCDF4 import Dataset as nc
import matplotlib.pyplot as plt
import numpy.ma as ma
import pandas as pd
import datetime
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
from matplotlib.ticker import AutoMinorLocator
import matplotlib.cm as cm
from mywindrose import WindroseAxes
from mywindrose import WindAxes


#Open netcdf file
#List of instruments connected to datalogger 1: rtd_temp, barometer, logger, radiometer, raingauge, temp_RH, 2dsonics, reflectometers
instrument = '/2dsonics/'
#List of variables: t, p015, battan, tan, battlog, tlog, rswin, rswout, trad, rlwin, radout, prec, t005, rh005,  wspd, sdir,  smcv, smch1, smch2,
nc_name='wspd'
path= "/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1b/"+ instrument + nc_name + '.nc'

#Open netcdf file
f = nc(path, "r", format="NETCDF4")

#First examination of the netcdf file
f.variables

for ncvar_name in f.variables:
    # List of name, units and shape of the variables in the netcdf file
    print(ncvar_name, f.variables[ncvar_name].units, f.variables[ncvar_name].shape)


#Saving the metadata of time
time_metadata = f.variables['time']

#Accessing data from time, latitude, longitude and altitude
time = ma.getdata(f.variables['time'][:])
date_time = pd.date_range(time_metadata.getncattr('units')[14:34], periods= (time[-1]+1), tz='UTC', freq='1S')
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


datalogger6=dataframe.loc['2019-09-06 00:00:00':'2019-09-07 00:00:00']

########################################################################################################
# daily plot x==1; monthly plot x==2; hourly plot x==3
x = 1

# Select observations between two datetimes
#datalogger8=datalogger1.loc['2019-09-08 00:00:00':'2019-09-09 00:00:00']
if x == 1:
    hours = md.HourLocator(interval=2) #interval=2 means mark every two hours at 00min
    dateFmt = md.DateFormatter('%d%b %H:%M')
    xlocator = md.HourLocator(interval=1) #interval=1 means mark every hour

if x == 2:
    hours = md.DayLocator(interval=1) #mark every day at 00min
    dateFmt = md.DateFormatter('%d%b')
    xlocator = md.HourLocator(byhour=[12]) #Limits the datetimes to those whose hours are equal to 12

if x == 3:
    hours = md.MinuteLocator(interval=30)
    dateFmt = md.DateFormatter('%d%b %H:%M')
    xlocator = md.MinuteLocator(byminute=[0, 15, 30, 45], interval=1)
############################################################################################################


def plot_windsonic(datalogger1):
    ####WINDSONICS
    ###Heights: WS_1:0,4m; WS_2:0,8m; WS_3:2m; WS_4:5m; WS_5:10m
    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    plt.scatter(datalogger1.index, datalogger1['wspd004'], label='WS_1 at 0.4m', marker='.', s=2)
    plt.scatter(datalogger1.index, datalogger1['wspd008'], label='WS_2 at 0.8m', marker='.', s=2)
    plt.scatter(datalogger1.index, datalogger1['wspd02'], label='WS_3 at 2m', marker='.', s=2)
    plt.scatter(datalogger1.index, datalogger1['wspd05'], label='WS_4 at 5m', marker='.', s=2)
    plt.scatter(datalogger1.index, datalogger1['wspd10'], label='WS_5 at 10m', marker='.', s=2)
    plt.ylim(0, 30)  # the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('Wind (m/s)', fontsize=16)
    # plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(datalogger1.index[0], datalogger1.index[len(datalogger1.index) - 1])
    ax3.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    ax2 = ax3.twinx()
    mn, mx = ax3.get_ylim()
    ax2.set_ylim(mn * 3600 / 1000, mx * 3600 / 1000)
    ax2.set_yticks(np.linspace(mn, mx * 3600 / 1000, 7))
    ax2.set_ylabel('Wind (km/h)', fontsize=16)
    plt.tight_layout()
    fig.set_size_inches(16, 10)

plot_windsonic(datalogger6)