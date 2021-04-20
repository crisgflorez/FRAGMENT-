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
        #print(ncvar_name, f.variables[ncvar_name].units, f.variables[ncvar_name].shape)
        print(ncvar_name, f.variables[ncvar_name].shape)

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


####Examples to run previous function
# We specify the frequency of the data (for 3dsonics is '20L' #every 0.02 seconds) and the path where we have the netcdf files
Freq = '20L'
dat_nb = 2  # dat_nb=1 refers to datalogger1 and dat_nb=2 refers to datalogger2. For data from 3dsonics dat_nb=2


path_u = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1c/3dsonics/u.nc'  # Path where it is u file
u = open_datalogger_netcdf(path_u, Freq, dat_nb)
u = u.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

path_v = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1c/3dsonics/v.nc'  # Path where it is u file
v = open_datalogger_netcdf(path_v, Freq, dat_nb)
v = v.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

path_w = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1c/3dsonics/w.nc'  # Path where it is u file
w = open_datalogger_netcdf(path_w, Freq, dat_nb)
w = w.replace(-9999, np.nan)  # This is to replace all the -9999 by nans