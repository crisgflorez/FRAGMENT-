#!/usr/bin/env python

import pandas as pd
import numpy as np
import netCDF4 as nc4
from netCDF4 import Dataset as nc
import matplotlib.pyplot as plt
import numpy.ma as ma
#Open netcdf file
#List of instruments connected to datalogger 1: RTD_temp, barometer, logger, radiometer, raingauge, temp_RH, windsonics, reflectometers
instrument = '/barometer/'
#List of variables: t, p015, battan, tan, battlog, tlog, rswin, rswout, trad, rlwin, radout, prec, t005, rh005,  wspd, sdir,  smcv, smch1, smch2,
nc_name='p015'
path= "/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1a/datalogger1/"+ instrument + nc_name + '.nc'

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


#We explore the metadata (attributes) of the main variable in the netcdf file
#ncvar_metadata = f.variables[ncvar_name]
#for attr in ncvar_metadata.ncattrs():
#    print (attr + ': ' + str(ncvar_metadata.getncattr(attr)))


dataframe['trad'] = np.where((dataframe['trad'] < -2000), np.nan, dataframe['trad'])

#To plot
def plot_pressure(datalogger1) :
    ####BP_mmbar inside datalogger1
    fig, ax1 = plt.subplots()
    plt.scatter(datalogger1.index, datalogger1['rswin'], label='rswin', marker='.',s=2)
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

