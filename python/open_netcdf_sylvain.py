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


#We create a function to read the psd_ .nc netcdf file and convert it into a dataframe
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
    #altitude = ma.getdata(f.variables['altitude'][:])

    #We construct a dataframe with datetime and main variables of the netcdf file
    #Variables: psd_up, diam_min, diam_mean and diam_max
    diam_min = ma.getdata(f.variables['diam_min'][:])
    diam_mean = ma.getdata(f.variables['diam_mean'][:])
    diam_max = ma.getdata(f.variables['diam_max'][:])
    diameters= pd.DataFrame({'diam_min':diam_min,'diam_mean':diam_mean,'diam_max':diam_max})
    for idx, ncvar_name in enumerate(list(f.variables)):
        if ncvar_name=='psd_upper' or ncvar_name == 'psd_lower' or ncvar_name=='psd_upper_15avg' or ncvar_name == 'psd_lower_15avg':
            ncvar_val = f.variables[ncvar_name][:]
            # Removing the mask
            ncvar_val = ma.getdata(ncvar_val)
            psd_dataframe=pd.DataFrame(ncvar_val)
            psd_dataframe.index = date_time # setting 'date' as index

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
    #altitude = ma.getdata(f.variables['altitude'][:])
    #We construct a dataframe with datetime and main variables of the netcdf file
    #Variables: psd_up, diam_min, diam_mean and diam_max
    op_par_dataframe= pd.DataFrame()
    for idx, ncvar_name in enumerate(list(f.variables)):
        print(ncvar_name)
        if ncvar_name!= 'longitude' and ncvar_name!= 'latitude' and ncvar_name!= 'altitude' and ncvar_name!= 'station_name' and ncvar_name!= 'time':
            ncvar_val = f.variables[ncvar_name][:]
            ncvar_val = ma.getdata(ncvar_val) # Removing the mask
            op_par_dataframe[ncvar_name]=ncvar_val

    op_par_dataframe.index = date_time  # setting 'date' as index
    #Close the netcdf file
    f.close()

    return op_par_dataframe

