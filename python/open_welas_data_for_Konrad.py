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
        if ncvar_name=='psd_upper_15avg' or ncvar_name == 'psd_lower_15avg' or ncvar_name == 'psd_fidas2_15avg' or ncvar_name == 'psd_fidas1_15avg' or ncvar_name == 'psd_fidas2_30avg' or ncvar_name == 'psd_fidas1_30avg' or ncvar_name == 'psd_fidas2' or ncvar_name == 'psd_fidas1' or ncvar_name =='psd_welas_15avg':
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


psd_welas_avg15, diameters_welas=open_psd_level2_netcdf('/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/welas/psd_welas_15avg_20190903_110000.nc')

