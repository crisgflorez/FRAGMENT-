##Functions to open the different netcdf files
# psd_upper_ .nc-->contains particle size distribution data
# op_par_upper_.nc -->contains the operating parameters data of the fidas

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


#We create a function to read the psd_ .nc netcdf file lev1a and convert it into a dataframe
def open_psd_netcdf(path):

    #Open netcdf file
    f = nc(path, "r", format="NETCDF4")

    #First examination of the netcdf file
    f.variables

    for ncvar_name in f.variables:
        # List of name, units and shape of the variables in the netcdf file
        print(ncvar_name, f.variables[ncvar_name].units, f.variables[ncvar_name].shape)


    #Saving the metadata of time
    time_metadata = f.variables['time']
    time_start = datetime.strptime(time_metadata.getncattr('units')[15:34],'%Y-%m-%d %H:%M:%S')

    #Accessing data from time, latitude, longitude and altitude
    time_var = ma.getdata(f.variables['time'][:])
    time_end = datetime.strptime(time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(time_start.timestamp()+time_var[-1])),'%Y-%m-%d %H:%M:%S')
    date_time = pd.date_range(time_start,time_end,  periods= time_var.shape[0], tz='UTC')
    latitude = ma.getdata(f.variables['latitude'][:])
    longitude = ma.getdata(f.variables['longitude'][:])
    altitude = ma.getdata(f.variables['altitude'][:])

    #We construct a dataframe with datetime and main variables of the netcdf file
    #Variables: psd_up, diam_min, diam_mean and diam_max
    diameters= pd.DataFrame()
    for idx, ncvar_name in enumerate(list(f.variables)[5:]):
        if ncvar_name=='psd_upper' or ncvar_name == 'psd_lower':
            ncvar_val = f.variables[ncvar_name][:]
            # Removing the mask
            ncvar_val = ma.getdata(ncvar_val)
            psd_dataframe=pd.DataFrame(ncvar_val)
            psd_dataframe.index = date_time # setting 'date' as index
        else:
            ncvar_val = f.variables[ncvar_name][:]
            diameters[ncvar_name]=ncvar_val

    #Close the netcdf file
    f.close()

    return psd_dataframe, diameters

#We create a function to read the psd_ .nc netcdf file from level 2 (15min averages) and convert it into a dataframe
def open_psd_level2_netcdf(path):

    #Open netcdf file
    f = nc(path, "r", format="NETCDF4")

    #First examination of the netcdf file
    f.variables

    for ncvar_name in f.variables:
        # List of name, units and shape of the variables in the netcdf file
        print(ncvar_name, f.variables[ncvar_name].units, f.variables[ncvar_name].shape)


    #Saving the metadata of time
    time_metadata = f.variables['time']
    time_start = datetime.strptime(time_metadata.getncattr('units')[15:34],'%Y-%m-%d %H:%M:%S')

    #Accessing data from time, latitude, longitude and altitude
    time_var = ma.getdata(f.variables['time'][:])
    time_end = datetime.strptime(time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(time_start.timestamp()+time_var[-1])),'%Y-%m-%d %H:%M:%S')
    date_time = pd.date_range(time_start,time_end,  periods= time_var.shape[0], tz='UTC')
    latitude = ma.getdata(f.variables['latitude'][:])
    longitude = ma.getdata(f.variables['longitude'][:])
    altitude = ma.getdata(f.variables['altitude'][:])

    #We construct a dataframe with datetime and main variables of the netcdf file
    #Variables: psd_up, diam_min, diam_mean and diam_max
    diameters= pd.DataFrame()
    for idx, ncvar_name in enumerate(list(f.variables)[5:]):
        if ncvar_name=='psd_upper_15avg' or ncvar_name == 'psd_lower_15avg':
            ncvar_val = f.variables[ncvar_name][:]
            # Removing the mask
            ncvar_val = ma.getdata(ncvar_val)
            psd_dataframe=pd.DataFrame(ncvar_val)
            psd_dataframe.index = date_time # setting 'date' as index
        else:
            ncvar_val = f.variables[ncvar_name][:]
            diameters[ncvar_name]=ncvar_val

    #Close the netcdf file
    f.close()

    return psd_dataframe, diameters

#We create a function to read the op_par_ .nc netcdf file and convert it into a dataframe
def open_op_par_netcdf(path):

    #Open netcdf file
    f = nc(path, "r", format="NETCDF4")

    #First examination of the netcdf file
    f.variables

    for ncvar_name in f.variables:
        # List of name, units and shape of the variables in the netcdf file
        print(ncvar_name, f.variables[ncvar_name].units, f.variables[ncvar_name].shape)


    #Saving the metadata of time
    time_metadata = f.variables['time']
    time_start = datetime.strptime(time_metadata.getncattr('units')[15:34],'%Y-%m-%d %H:%M:%S')

    #Accessing data from time, latitude, longitude and altitude
    time_var = ma.getdata(f.variables['time'][:])
    time_end = datetime.strptime(time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(time_start.timestamp()+time_var[-1])),'%Y-%m-%d %H:%M:%S')
    date_time = pd.date_range(time_start,time_end,  periods= time_var.shape[0], tz='UTC')
    latitude = ma.getdata(f.variables['latitude'][:])
    longitude = ma.getdata(f.variables['longitude'][:])
    altitude = ma.getdata(f.variables['altitude'][:])

    #We construct a dataframe with datetime and main variables of the netcdf file
    #Variables: psd_up, diam_min, diam_mean and diam_max
    op_par_dataframe= pd.DataFrame()
    for idx, ncvar_name in enumerate(list(f.variables)[5:]):
            ncvar_val = f.variables[ncvar_name][:]
            ncvar_val = ma.getdata(ncvar_val) # Removing the mask
            op_par_dataframe[ncvar_name]=ncvar_val
            op_par_dataframe.index = date_time # setting 'date' as index
    #Close the netcdf file
    f.close()

    return op_par_dataframe

#We create a function to read the netcdf file and convert it into a dataframe
def open_datalogger_netcdf(path, Freq, dat_nb):
    """This function allows to open any file saved by datalogger 1 and datalogger 2"""
    #Freq = '1S' for datalogger1 and Freq = '20L' for datalogger2
    # dat_nb=1 for datalogger1 and dat_nb=2 for datalogger2

    #Open netcdf file
    f = nc(path, "r", format="NETCDF4")

    #First examination of the netcdf file
    f.variables

    for ncvar_name in f.variables:
        # List of name, units and shape of the variables in the netcdf file
        print(ncvar_name, f.variables[ncvar_name].units, f.variables[ncvar_name].shape)


    #Saving the metadata of time
    time_metadata = f.variables['time']
    if dat_nb==1:
        time_start = time_metadata.getncattr('units')[14:34]
    else:
        time_start = time_metadata.getncattr('units')[26:48]

    #Accessing data from time, latitude, longitude and altitude
    time = ma.getdata(f.variables['time'][:])
    date_time = pd.date_range(time_start, periods= time.shape[0], tz='UTC', freq=Freq)
    latitude = ma.getdata(f.variables['latitude'][:])
    longitude = ma.getdata(f.variables['longitude'][:])
    altitude = ma.getdata(f.variables['altitude'][:])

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

    return dataframe



####Examples to run previous functions
##Let's open first for example the wspd.nc file. You need to change your path!!!
path_wspd_nc='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1b/2dsonics/wspd.nc'
wspd = open_datalogger_netcdf(path=path_wspd_nc, Freq='1S', dat_nb=1)
wspd = wspd.replace(-9999, np.nan) #We replace -9999 for nans

#We do a 15-min average
wspd_avg15min = wspd.resample('15min',label='right').mean() #This makes the mean from 00:00:00.00 to 00:14:59.98 and assign it to value 00:15:00

##Let's open now a particle size distribution file from level1a
path_psd_lev1a='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1a/fidas1_upper/psd_upper_20190903_105209.nc'
psd_dataframe_lev1a, diameters_lev1a = open_psd_netcdf(path_psd_lev1a)

path_op_par_lev1a='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1a/fidas1_upper/op_par_upper_20190903_105209.nc'
op_par_dataframe_lev1a = open_op_par_netcdf(path_op_par_lev1a)

##Let's open now a particle size distribution from level 2 (15min averages)
path_psd_lev2='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev2/fidas1_upper/psd_upper_15avg_20190903_111500.nc'
psd_dataframe_upper_lev2, diameters = open_psd_level2_netcdf(path_psd_lev2)

import glob
path_upper=(glob.glob("/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1a/fidas1_upper/op_*"))
path_upper=sorted(path_upper)

path_lower=(glob.glob("/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1a/fidas2_lower/op_*"))
path_lower=sorted(path_lower)

op_dataframe_upper = pd.DataFrame()
op_dataframe_lower = pd.DataFrame()

# We open and combine both files (from 3rd to 7th Sept and from 7th Sept to 1st Oct)
for i in range(len(path_upper)):
    ### We open all the netcdf files of the campaign and save each one in one element of a list (array of arrays)
    op_dataframe_upper_aux=open_op_par_netcdf(path_upper[i])
    op_dataframe_lower_aux=open_op_par_netcdf(path_lower[i])
    op_dataframe_upper = op_dataframe_upper.append(op_dataframe_upper_aux)
    op_dataframe_lower = op_dataframe_lower.append(op_dataframe_lower_aux)

del op_dataframe_upper_aux, op_dataframe_lower_aux

# We fill the gaps between files with nans
op_dataframe_upper = op_dataframe_upper.reindex(
    pd.date_range(start=op_dataframe_upper.index[0], end=op_dataframe_upper.index[-1], freq='15min'))
psd_dataframe_lower = psd_dataframe_lower.reindex(
    pd.date_range(start=psd_dataframe_lower.index[0], end=psd_dataframe_lower.index[-1], freq='15min'))

# We replace -9999 values by nans
psd_dataframe_upper = psd_dataframe_upper.replace(-9999, np.nan)
psd_dataframe_lower = psd_dataframe_lower.replace(-9999, np.nan)