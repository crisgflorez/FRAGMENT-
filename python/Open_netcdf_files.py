##Functions to open the different netcdf files
# psd_upper_ .nc-->contains particle size distribution data
# op_par_upper_.nc -->contains the operating parameters data of the fidas

#Libraries to import
import pandas as pd
import numpy as np
#import netCDF4 as nc4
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
from datetime import timedelta

#We create a function to read the netcdf files of the Icelandic campaign of SANTRI PSDs created by Martina

def open_netcdf_psd_soil(path):
    # Open netcdf file
    f = nc(path, "r", format="NETCDF4")

    # First examination of the netcdf file
    f.variables

    for ncvar_name in f.variables:
        # List of name, units and shape of the variables in the netcdf file
        print(ncvar_name, f.variables[ncvar_name].shape)

    #We construct a dataframe with datetime and main variables of the netcdf file
    #Variables: psd_up, diam_min, diam_mean and diam_max
    diam_min = ma.getdata(f.variables['diam_min'][:])
    diam_max = ma.getdata(f.variables['diam_max'][:])
    diam_mean = ma.getdata(f.variables['diam_mean'][:])

    diameters= pd.DataFrame({'diam_min':diam_min,'diam_mean':diam_mean,'diam_max':diam_max})
    # Create an empty dictionary to store DataFrames
    psd_dataframes = {}
    for idx, ncvar_name in enumerate(list(f.variables)[6:]):
        ncvar_val = f.variables[ncvar_name][:]
        # Removing the mask
        ncvar_val = ma.getdata(ncvar_val)
        # Create a DataFrame and store it in the dictionary with the variable name as the key
        psd_dataframes[ncvar_name] = pd.DataFrame(ncvar_val)

    #Close the netcdf file
    f.close()

    return psd_dataframes, diameters


def open_netcdf_psd_santris(path, instrument,sensor):
    # Open netcdf file
    f = nc(path, "r", format="NETCDF4")

    # First examination of the netcdf file
    f.variables

    for ncvar_name in f.variables:
        # List of name, units and shape of the variables in the netcdf file
        print(ncvar_name, f.variables[ncvar_name].shape)

    # Saving the metadata of time
    time_metadata = f.variables['thour']
    time_start = datetime.strptime(time_metadata.getncattr('long_name')[11:30], '%Y-%m-%d %H:%M:%S')

    # Accessing data from time, latitude, longitude and altitude
    time_var = ma.getdata(f.variables['thour'][:])
    formatted_times = pd.date_range(start=time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time_start.timestamp())),
                                    periods=len(time_var), freq='H')
    date_time = np.array(formatted_times, dtype='datetime64[ns]')

    dbins = ma.getdata(f.variables['dbins'][:])
    diam_max = ma.getdata(f.variables['bins'][:])
    #we create the diam_min array
    diam_min=diam_max
    diam_min = np.insert(diam_min, 0, diam_max[0]-dbins[0])
    diam_min = diam_min[:-1]
    diam_mean = ma.getdata(f.variables['cbins'][:])
    diameters= pd.DataFrame({'diam_min':diam_min,'diam_mean':diam_mean,'diam_max':diam_max})

    npdf = ma.getdata(f.variables['npdf'][:])
    # We construct a dataframe with datetime and main variables of the netcdf file
    dataframes = {}
    for idx, ncvar_name in enumerate(list(f.variables)):
        if idx>=5 and idx<9:
            dataframe_name = str(ncvar_name)
            ncvar_val = f.variables[ncvar_name][:]
            # Removing the mask
            ncvar_val = ma.getdata(ncvar_val)
            dataframes[dataframe_name] = pd.DataFrame(ncvar_val[instrument,sensor,:,:])
            dataframes[dataframe_name] = dataframes[dataframe_name].replace(-9.99, np.nan)  # This is to replace all the -9999 by nans
            dataframes[dataframe_name].index=date_time
    # Close the netcdf file
    f.close()

    return dataframes

# We create a function to read the netcdf files of the Icelandic campaign from Sylvain and convert it into a dataframe
# In the files of Sylvain the 15min  averages the time is represented as the mean value . This means, for the interval 00-00:15h it is assigned the value 7.5min.
# To be consistant with my netcdf files (where for the interval 00-00:15h I assigned the time 00:15h (the end of the interval)) I make some adjustments (I add 7.5min more)
def open_netcdf_sylv(path):
    # Open netcdf file
    f = nc(path, "r", format="NETCDF4")

    # First examination of the netcdf file
    f.variables

    for ncvar_name in f.variables:
        # List of name, units and shape of the variables in the netcdf file
        print(ncvar_name, f.variables[ncvar_name].units, f.variables[ncvar_name].shape)

    # Saving the metadata of time
    time_metadata = f.variables['time']
    time_start = datetime.strptime(time_metadata.getncattr('units')[8:34], '%d/%m/%Y %H:%M:%S')

    # Accessing data from time, latitude, longitude and altitude
    time_var = ma.getdata(f.variables['time'][:])
    formatted_times = [datetime.strptime(time.strftime('%d/%m/%Y %H:%M:%S', time.localtime(time_start.timestamp() + i)),
                                         '%d/%m/%Y %H:%M:%S') for i in time_var]
    date_time = np.array(formatted_times, dtype='datetime64[ns]')

    # We construct a dataframe with datetime and main variables of the netcdf file
    dataframes = {}
    for idx, ncvar_name in enumerate(list(f.variables)):
        if idx==1 or idx>2:
            dataframe_name = str(ncvar_name)
            ncvar_val = f.variables[ncvar_name][:]
            # Removing the mask
            ncvar_val = ma.getdata(ncvar_val)
            if len(ncvar_val.shape)==2:
                dataframes[dataframe_name] = pd.DataFrame(ncvar_val.T)
            else:
                dataframes[dataframe_name] = pd.DataFrame(ncvar_val)
            if ncvar_name !='diameter':
                dataframes[dataframe_name].index = pd.to_datetime(date_time)+ timedelta(seconds=7.5*60)  # setting 'date' as index

    # Close the netcdf file
    f.close()

    return dataframes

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
    diam_max = ma.getdata(f.variables['diam_max'][:])
    #diam_mean = ma.getdata(f.variables['diam_mean'][:])
    diam_mean =  np.sqrt(diam_min * diam_max)
    diameters= pd.DataFrame({'diam_min':diam_min,'diam_mean':diam_mean,'diam_max':diam_max})
    for idx, ncvar_name in enumerate(list(f.variables)):
        if ncvar_name=='psd_upper' or ncvar_name == 'psd_lower' or ncvar_name == 'psd_fidas1'or ncvar_name == 'psd_fidas2'or ncvar_name=='psd_upper_15avg' or ncvar_name == 'psd_lower_15avg':
            ncvar_val = f.variables[ncvar_name][:]
            # Removing the mask
            ncvar_val = ma.getdata(ncvar_val)
            psd_dataframe=pd.DataFrame(ncvar_val)
            psd_dataframe.index = date_time # setting 'date' as index

    #Close the netcdf file
    f.close()

    return psd_dataframe, diameters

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
    if 'altitude' in f.variables:
        altitude = ma.getdata(f.variables['altitude'][:])
        var_i=5
    else:
        var_i=4


    #We construct a dataframe with datetime and main variables of the netcdf file
    #Variables: psd_up, diam_min, diam_mean and diam_max
    diameters= pd.DataFrame()
    for idx, ncvar_name in enumerate(list(f.variables)[var_i:]):
        if ncvar_name=='psd_upper_15avg' or ncvar_name == 'psd_lower_15avg' or ncvar_name == 'psd_fidas2_15avg' or ncvar_name == 'psd_fidas1_15avg' or ncvar_name == 'psd_fidas2_30avg' or ncvar_name == 'psd_fidas1_30avg' or ncvar_name == 'psd_fidas2' or ncvar_name == 'psd_fidas1' or ncvar_name =='psd_welas_15avg'or ncvar_name =='diff_flux_nb_15avg' :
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

#We create a function to read any .nc netcdf file and convert it into a dataframe
def open_any_netcdf(path, var_nam):
    #var_name is the name of the main variable in netcdf file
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
    if 'altitude' in f.variables:
        altitude = ma.getdata(f.variables['altitude'][:])
        var_i=5
    else:
        var_i=4
    #We construct a dataframe with datetime and main variables of the netcdf file
    #Variables: psd_up, diam_min, diam_mean and diam_max
    diameters= pd.DataFrame()
    for idx, ncvar_name in enumerate(list(f.variables)[var_i:]):
        if ncvar_name== var_nam:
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

    return psd_dataframe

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


def open_all_files_fidas1_upper():
    #We specify the path where we have the netcdf file we want to open
    # List of psd_upper files
    name_files_psd_upper = []
    for name in glob.glob('/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1a/fidas1_upper/[p]*.nc'):
        name_files_psd_upper.append(name)

    # List of op_par_upper files
    name_files_op_upper = []
    for name in glob.glob('/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1a/fidas1_upper/[o]*.nc'):
        name_files_op_upper.append(name)

    # Sort names alphabetically
    name_files_psd_upper = sorted(name_files_psd_upper)
    name_files_op_upper= sorted(name_files_op_upper)

    psd_upper_dataframes = list(range(len(name_files_psd_upper)))
    for idx, i in enumerate(name_files_psd_upper):
        path= i #Path where it is the file
        psd_dataframe, diameters = open_psd_netcdf(path)
        psd_dataframe = psd_dataframe.replace(-9999, np.nan) #This is to replace all the -9999 by nans
        psd_upper_dataframes[idx]=psd_dataframe

    op_upper_dataframes = list(range(len(name_files_op_upper)))
    for idx, i in enumerate(name_files_op_upper):
        path= i #Path where it is the file
        op_par_dataframe = open_op_par_netcdf(path)
        op_par_dataframe = op_par_dataframe.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
        op_upper_dataframes[idx] = op_par_dataframe

    return psd_upper_dataframes, op_upper_dataframes, name_files_psd_upper, name_files_op_upper, diameters



def open_all_files_fidas2_lower():
    # We specify the path where we have the netcdf file we want to open
    # List of psd_lower files
    name_files_psd_lower = []
    for name in glob.glob('/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1a/fidas2_lower/[p]*.nc'):
        name_files_psd_lower.append(name)

    # List of op_par_lower files
    name_files_op_lower = []
    for name in glob.glob('/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1a/fidas2_lower/[o]*.nc'):
        name_files_op_lower.append(name)

    #Sort names alphabetically
    name_files_psd_lower = sorted(name_files_psd_lower)
    name_files_op_lower = sorted(name_files_op_lower)

    psd_lower_dataframes = list(range(len(name_files_psd_lower)))
    for idx, i in enumerate(name_files_psd_lower):
        path = i  # Path where it is the file
        psd_dataframe, diameters = open_psd_netcdf(path)
        psd_dataframe = psd_dataframe.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
        psd_lower_dataframes[idx] = psd_dataframe

    op_lower_dataframes = list(range(len(name_files_op_lower)))
    for idx, i in enumerate(name_files_op_lower):
        path = i  # Path where it is the file
        op_par_dataframe = open_op_par_netcdf(path)
        op_par_dataframe = op_par_dataframe.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
        op_lower_dataframes[idx] = op_par_dataframe

    return psd_lower_dataframes, op_lower_dataframes, name_files_psd_lower, name_files_op_lower, diameters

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
    if 'altitude' in f.variables:
        altitude = ma.getdata(f.variables['altitude'][:])
        var_i=5
    else:
        var_i=4

    #We construct a dataframe with datetime and main variables of the netcdf file
    dataframe=pd.DataFrame()
    dataframe['date_time']=date_time

    for idx, ncvar_name in enumerate(list(f.variables)[var_i:]):
        ncvar = f.variables[ncvar_name][:]
        # Removing the mask
        ncvar = ma.getdata(ncvar)
        dataframe[ncvar_name]=ncvar
        for attrname in f.variables[ncvar_name].ncattrs():
            if attrname == 'height_above_ground_level':
                height = (f.variables[ncvar_name]).getncattr('height_above_ground_level')
                if len(height) > 1:
                    dataframe['height_'+ncvar_name] = height

    dataframe = dataframe.set_index('date_time', inplace=False)  # setting column 'date' as index column
    #Close the netcdf file
    f.close()

    return dataframe

def open_saltation_netcdf(path):
    f = nc(path, "r", format="NETCDF4")

    # First examination of the netcdf file
    f.variables

    for ncvar_name in f.variables:
        # List of name, units and shape of the variables in the netcdf file
        print(ncvar_name, f.variables[ncvar_name].shape)

    # Saving the metadata of time
    time_metadata_1min = f.variables['tmin']
    time_metadata_15min = f.variables['t15min']

    # Accessing data from time
    time_var_1min = ma.getdata(f.variables['tmin'][:])
    time_start_1min = datetime.strptime(time_metadata_1min.getncattr('long_name')[13:32], '%Y-%m-%d %H:%M:%S')
    time_start_1min = datetime.strptime(
        time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time_start_1min.timestamp() + time_var_1min[0] * 60)),
        '%Y-%m-%d %H:%M:%S')
    time_end_1min = datetime.strptime(
        time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time_start_1min.timestamp() + (time_var_1min[-1]-time_var_1min[0]) * 60)),
        '%Y-%m-%d %H:%M:%S')
    date_time_1min = pd.date_range(time_start_1min, time_end_1min, periods=time_var_1min.shape[0], tz='UTC')
    time_var_15min = ma.getdata(f.variables['t15min'][:])
    time_start_15min = datetime.strptime(time_metadata_15min.getncattr('long_name')[13:32], '%Y-%m-%d %H:%M:%S')
    time_start_15min = datetime.strptime(
        time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time_start_15min.timestamp() + time_var_15min[0] * 60)),
        '%Y-%m-%d %H:%M:%S')
    time_end_15min = datetime.strptime(
        time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time_start_15min.timestamp() + (time_var_15min[-1]-time_var_15min[0]) * 60)),
        '%Y-%m-%d %H:%M:%S')
    date_time_15min = pd.date_range(time_start_15min, time_end_15min, periods=time_var_15min.shape[0], tz='UTC')

    # We construct a dataframe with datetime and Q
    Q_val = f.variables['Q'][:]
    # Removing the mask
    ncvar_val = ma.getdata(Q_val)
    Q_santri4 = pd.DataFrame(ncvar_val[0])
    Q_santri4.index = date_time_1min  # setting 'date' as index
    Q_santri4 = Q_santri4.replace(-9.9900, np.nan)
    Q_santri5 = pd.DataFrame(ncvar_val[1])
    Q_santri5.index = date_time_1min  # setting 'date' as index
    Q_santri5 = Q_santri5.replace(-9.9900, np.nan)
    Q = pd.concat([Q_santri4, Q_santri5], axis=1)
    Q.columns = ['Q_santri4_bf', 'Q_santri4_bb', 'Q_santri5_bf', 'Q_santri5_bb']

    # We construct a dataframe with datetime and dmean1min
    dmean1min = f.variables['dmean1min'][:]
    # Removing the mask
    ncvar_val_1 = ma.getdata(dmean1min)
    Q_santri4_dmean_avg1min = pd.DataFrame(ncvar_val_1[0])
    Q_santri4_dmean_avg1min.index = date_time_1min  # setting 'date' as index
    Q_santri4_dmean_avg1min = Q_santri4_dmean_avg1min.replace(-9.9900, np.nan)
    Q_santri5_dmean_avg1min = pd.DataFrame(ncvar_val_1[1])
    Q_santri5_dmean_avg1min.index = date_time_1min  # setting 'date' as index
    Q_santri5_dmean_avg1min = Q_santri5_dmean_avg1min.replace(-9.9900, np.nan)
    dmean_avg1min = pd.concat([Q_santri4_dmean_avg1min, Q_santri5_dmean_avg1min], axis=1)
    dmean_avg1min.columns = ['dmean_Q_santri4',  'dmean_Q_santri5']

    # We construct a dataframe with datetime and Q15
    Q_val_15 = f.variables['Q15'][:]
    # Removing the mask
    ncvar_val_15 = ma.getdata(Q_val_15)
    Q_santri4_avg15min = pd.DataFrame(ncvar_val_15[0])
    Q_santri4_avg15min.index = date_time_15min  # setting 'date' as index
    Q_santri4_avg15min = Q_santri4_avg15min.replace(-9.9900, np.nan)
    Q_santri5_avg15min = pd.DataFrame(ncvar_val_15[1])
    Q_santri5_avg15min.index = date_time_15min  # setting 'date' as index
    Q_santri5_avg15min = Q_santri5_avg15min.replace(-9.9900, np.nan)
    Q_avg15min = pd.concat([Q_santri4_avg15min, Q_santri5_avg15min], axis=1)
    Q_avg15min.columns = ['Q_santri4_bf', 'Q_santri4_bb', 'Q_santri5_bf', 'Q_santri5_bb']

    # We construct a dataframe with datetime and dmean15min
    dmean15min = f.variables['dmean15min'][:]
    # Removing the mask
    ncvar_val_15 = ma.getdata(dmean15min)
    Q_santri4_dmean_avg15min = pd.DataFrame(ncvar_val_15[0])
    Q_santri4_dmean_avg15min.index = date_time_15min  # setting 'date' as index
    Q_santri4_dmean_avg15min = Q_santri4_dmean_avg15min.replace(-9.9900, np.nan)
    Q_santri5_dmean_avg15min = pd.DataFrame(ncvar_val_15[1])
    Q_santri5_dmean_avg15min.index = date_time_15min  # setting 'date' as index
    Q_santri5_dmean_avg15min = Q_santri5_dmean_avg15min.replace(-9.9900, np.nan)
    dmean_avg15min = pd.concat([Q_santri4_dmean_avg15min, Q_santri5_dmean_avg15min], axis=1)
    dmean_avg15min.columns = ['dmean_Q_santri4',  'dmean_Q_santri5']

    # Close the netcdf file
    f.close()
    return Q, Q_avg15min, dmean_avg1min, dmean_avg15min




    # Open netcdf file from datalogger 1
    # List of instruments connected to datalogger 1: rtd_temp, barometer, logger, radiometer, raingauge, temp_RH, 2dsonics, reflectometers
    # List of variables: t, p015, battan, tan, battlog, tlog, rswin, rswout, trad, rlwin, radout, prec, t005, rh005,  wspd, sdir,  smcv, smch1, smch2,
    # List of instruments connected to datalogger 2: 3dsonics
    # List of variables: u, v, w, tson, diag

#We create a function to read the psd_ .nc netcdf file and convert it into a dataframe
def open_friction_vel_netcdf(path):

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
    if 'altitude' in f.variables:
        altitude = ma.getdata(f.variables['altitude'][:])
        var_i=5
    else:
        var_i=4


    #We construct a dataframe with datetime and main variables of the netcdf file
    dataframe=pd.DataFrame()
    dataframe['date_time']=date_time

    for idx, ncvar_name in enumerate(list(f.variables)[var_i:]):
        ncvar = f.variables[ncvar_name][:]
        # Removing the mask
        ncvar = ma.getdata(ncvar)
        dataframe[ncvar_name]=ncvar

    dataframe = dataframe.set_index('date_time', inplace=False)  # setting column 'date' as index column

    #Close the netcdf file
    f.close()

    return dataframe

    for idx, ncvar_name in enumerate(list(f.variables)[5:]):
        ncvar = f.variables[ncvar_name][:]
        # Removing the mask
        ncvar = ma.getdata(ncvar)
        dataframe[ncvar_name]=ncvar


    #Close the netcdf file
    #We construct a dataframe with datetime and main variables of the netcdf file
    #Variables: u_star_1m
    for idx, ncvar_name in enumerate(list(f.variables)[5:]):
        ncvar_val = f.variables[ncvar_name][:]
        # Removing the mask
        ncvar_val = ma.getdata(ncvar_val)
        dataframe=pd.DataFrame(ncvar_val)
        dataframe.index = date_time # setting 'date' as index
        dataframe.columns= [ncvar_name]

