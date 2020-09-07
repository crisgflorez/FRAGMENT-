##Program for Adolfo to create a csv file with mean daily wind directions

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



#We create a function to read the netcdf file and convert it into a dataframe
def open_ntcdf():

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


#We specify the frequency of the data (for instruments connected to datalogger 1 is always 1S) and the path where we have the netcdf files
Freq = '1S'
path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1b/2dsonics/wspd.nc'  #Path where it is the wind speed file
wspd = open_ntcdf()
wspd = wspd.replace(-9999, np.nan)

path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1b/2dsonics/sdir.nc'  #Path where it is the wind direction file
sdir = open_ntcdf()
sdir = sdir.replace(-9999, np.nan)

#We create a function to calculate the components of wind from wind speed and wind direction
def wind_components(wspd,sdir):
    wind_comp = pd.DataFrame()
    #wspd an sdir are dataframes
    wind_comp['U']=-wspd* np.sin(np.radians(sdir.astype(np.float64)))
    wind_comp['V']=-wspd* np.cos(np.radians(sdir.astype(np.float64)))
    return wind_comp
#We create a function to calculate the wind direction from components u and v
def wind_direction(wind_comp_daily,comp_u,comp_v):
    wind_dir = (np.degrees(np.arctan2(wind_comp_daily[comp_u], wind_comp_daily[comp_v])))+ 180
    return wind_dir


#We calculate the wind components for each height at 1s resolution
wind_comp_004=wind_components(wspd.wspd004,sdir.sdir004)
wind_comp_008=wind_components(wspd.wspd008,sdir.sdir008)
wind_comp_02=wind_components(wspd.wspd02,sdir.sdir02)
wind_comp_05=wind_components(wspd.wspd05,sdir.sdir05)
wind_comp_10=wind_components(wspd.wspd10,sdir.sdir10)
wind_comp = pd.concat([wind_comp_004, wind_comp_008,wind_comp_02,wind_comp_05,wind_comp_10], axis=1)
wind_comp.columns=['U_004','V_004','U_008','V_008','U_02','V_02','U_05','V_05','U_10','V_10']

#We create a function to perform the wind direction daily mean
def daily_mean_sdir(wind_comp):
    #For wind direction we CAN'T apply directly the mean because we are averaging angles. That's why we first calculate the average for each wind component and then we calculate the mean wind direction
    wind_comp_daily= wind_comp.resample('D').mean()
    wind_dir_daily_004= wind_direction(wind_comp_daily,'U_004','V_004')
    wind_dir_daily_008= wind_direction(wind_comp_daily,'U_008','V_008')
    wind_dir_daily_02= wind_direction(wind_comp_daily,'U_02','V_02')
    wind_dir_daily_05= wind_direction(wind_comp_daily,'U_05','V_05')
    wind_dir_daily_10= wind_direction(wind_comp_daily,'U_10','V_10')
    sdir_daily = pd.concat([wind_dir_daily_004,wind_dir_daily_008,wind_dir_daily_02,wind_dir_daily_05,wind_dir_daily_10],axis=1)
    sdir_daily.columns = ['sdir004','sdir008','sdir02','sdir05','sdir10']

    return sdir_daily

sdir_daily = daily_mean_sdir(wind_comp)

#Finally we save the dataframe in the following path in csv format
path_dia = '~/Documents/Cristina/M_HAMID/Wind_data_Adolfo/sdir_daily_mean.csv'
sdir_daily.to_csv(path_dia, na_rep='NaN',header=True)  # save data in a csv file
