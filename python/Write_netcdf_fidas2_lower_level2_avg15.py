#!/usr/bin/env python
##Program to write psd_lower level2 15min avg

import pandas as pd
import datetime
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.ticker import AutoMinorLocator
import h5py
import datetime
from datetime import datetime
from datetime import timedelta
from calendar import monthrange
import numpy as np
import netCDF4 as nc4
from netCDF4 import Dataset as nc
from io import StringIO
import os.path
import glob
import pytz
import math
import numpy.ma as ma
import matplotlib.cm as cm
from scipy import stats
import math
from metpy.units import units
import metpy.calc
import time


#We create 2 different netcdf files to have the same timestamp for fidas1_up and fidas2_dowm
#We changed the height of fidas2_down on 7th September to avoid floodings
#First file contains data until 7th October and the second one from that time

class fidas2_lower_level2_avg15(object):
    """ Class to format data from the campaigns in FRAGMENT """

    #magic method to initiate object
    def __init__(self):
        """ Initialize variables """

        #Directory where we want to save the netcdf files
        self.out_dir = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/'

        #File that contains the latitude, longitude and latitude of each instrument
        self.st_file = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_usb/GARMINS/Instrumentation_ElBour_2019_FRAGMENT.xlsx'

        #Name of the variables of the class fidas1_up_level1a
        self.st_lons = 'Longitude(decimal_degrees)'
        self.st_lats = 'Latitude(decimal_degrees)'
        self.st_alts = 'Elevation(meters)'


        #Initialization of the value of each variable
        self.lon = None
        self.lat = None
        self.alt = None
        self.psd_lower_15avg = None
        self.diam_min = None
        self.diam_mean = None
        self.diam_max = None
        self.height = None

        self.time = None
        self.station_name = 'El_Bour'
        self.station = 1 #because there is only one station
        self.nb_size_intervals= None

        #For invalid values we put -9999
        self.fillval = -9999

        #Number of timesteps in each subperiod
        self.timesteps = None
        #Initial timestamp in each subperiod
        self.initial_datetime = None


    #we specify the dimensions of each netcdf file
    def _nc_dims(self):
        return {
            'time': None,
            'station': self.station,
            'strlen': 80,
            'nb_size_intervals': self.nb_size_intervals,
        }


    # Here we define all the variables of fidas1_up
    # We will create a netcdf file for psd_up and another one for operating parameters
    def _nc_vars(self):
        return {
            'psd_lower_15avg': {
                'dims': ('time', 'nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'cm-3',
                    'height_above_ground_level':  self.height,
                    'instrument': 'fine dust measurement device Fidas® 200 S',
                    'long_name': "15-minute weighted average particle size distribution of number concentration",
                },
                'val': self.psd_lower_15avg,
            },
            'diam_min': {
                'dims': ('nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'µm',
                    'instrument': 'fine dust measurement device Fidas® 200 S',
                    'long_name': "lower limit (in terms of particle diameter) of the size interval",
                },
                'val': self.diam_min,
            },
            'diam_mean': {
                'dims': ('nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'µm',
                    'instrument': 'fine dust measurement device Fidas® 200 S',
                    'long_name': "mean value (in terms of particle diameter) of the size interval",
                },
                'val': self.diam_mean,
            },
            'diam_max': {
                'dims': ('nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'µm',
                    'instrument': 'fine dust measurement device Fidas® 200 S',
                    'long_name': "upper limit (in terms of particle diameter) of the size interval",
                },
                'val': self.diam_max,
            },
        }

    # Here we define the variables associated to the location where measurements were taken (latitude, longitude, altitude and time)
    def _st_vars(self):
        return {
            'longitude': {
                'dims': ('station',),
                'dtype': 'f',
                'attrs': {
                    'standard_name': "longitude",
                    'units': "degrees_east",
                },
                'val': self.lon,
            },
            'latitude': {
                'dims': ('station',),
                'dtype': 'f',
                'attrs': {
                    'standard_name': "latitude",
                    'units': "degrees_north",
                },
                'val': self.lat,
            },
            'altitude': {
                'dims': ('station',),
                'dtype': 'f',
                'attrs': {
                    'standard_name': "altitude above sea level",
                    'units': "m",
                },
                'val': self.alt,
            },
            'time': {
                'dims': ('time',),
                'dtype': 'f',
                'attrs': {
                    'units': "seconds since '%s' UTC",
                    'long_name': "end of time interval",
                },
                'val': self.time,
            },

        }


    # Here we define a variable with the name of the place where the measurements were taken (El Bour)
    def _cm_vars(self):
        return {
            'station_name': {
                'dims': ('station', 'strlen'),
                'dtype': 'c',
                'attrs': {
                    'units': '-',
                    'long_name': "station name",
                },
                'val': self.station_name,
            },
        }


    def write_subperiod_var(self, ncvar, outdir, counter):
        #ncvar is defined inside the function write_netcdf example: psd_upper_15avg
        #outdir is defined inside the function write_netcdf

        """ Write NetCDF4 zipped files according to standards """
        print('estoy en write_subperiod_var')
        nc_dims = self._nc_dims()
        nc_vars = self._nc_vars()
        cm_vars = self._cm_vars()
        cm_vars.update(self._st_vars())

        #We specify the dimensions of the time in the netcdf file
        nc_dims['time'] = self.timesteps #This is for 1 file for each subperiod
        cm_vars['time']['val'] = self.time
        cm_vars['time']['attrs']['units'] = cm_vars['time']['attrs']['units']\
                % (self.initial_datetime.strftime('%Y-%m-%d %H:%M:%S'))  #This is for 1 file for each subperiod

        #We specify the height of fidas2_down for each subperiod
        for var in nc_vars:
            if var == 'diam_min' or var == 'diam_mean' or var == 'diam_max':
                continue
            elif counter == 0:
                self.height = "1.69 m"
                nc_vars[var]['attrs']['height_above_ground_level'] = self.height
            else:
                self.height = "1.83 m"
                nc_vars[var]['attrs']['height_above_ground_level'] = self.height

        # output file name
        fname = os.path.join(outdir, "%s_%s.nc" % (ncvar, self.initial_datetime.strftime('%Y%m%d_%H%M%S')))

        fout = nc(fname, 'w')
        print(fname)

        #First, we create the dimensions of our netcdf file using createDimension method.
        #These dimensions must agree with cm_vars[varname]['dims'] if not there will be a problem later
        for dim in nc_dims:
            print("Creating dimension '%s' with size '%s' ..." % (dim, nc_dims[dim]))
            fout.createDimension(dim, nc_dims[dim])

        #Second, we create the variables of the netcdf file using createVariable method where we have to specify the name of the variable and the datatype
        # example: createVariable("time","f8",("time",))
        #zlib means compression
        #First we create cm_vars in netcdf file (station_name, longitude, latitude, altitude and time)
        for varname in cm_vars:
            print("Creating variable '%s' with dims '%s' ..." % (varname,
                                                                 cm_vars[varname]['dims']))
            if cm_vars[varname]['dtype'] == 'c':
                print("****", varname)
                #var = fout.createVariable(varname, cm_vars[varname]['dtype'], zlib=True)
                var = fout.createVariable(varname, cm_vars[varname]['dtype'],
                                          cm_vars[varname]['dims'], zlib=True)
                #set a bunch of netCDF dataset or group attributes at once using a python dictionary
                var.setncatts(cm_vars[varname]['attrs'])
                var[:] = \
                    nc4.stringtochar(np.array([cm_vars[varname]['val'].encode('ascii', 'ignore')]). \
                                     astype('S%s' % str(nc_dims['strlen'])))
            elif varname in self._st_vars():
                print("----", varname, cm_vars[varname]['val'], "----")
                var = fout.createVariable(varname, cm_vars[varname]['dtype'],
                                          cm_vars[varname]['dims'], zlib=True)
                var.setncatts(cm_vars[varname]['attrs'])
                var[:] = cm_vars[varname]['val']

        if (ncvar == 'psd_lower_15avg'): #this is to save psd_upper15avg, diam_min, diam_mean and diam_max in the same file
            psd_vars = list(nc_vars.keys())[0:4]
            for var_psd in psd_vars:
                if var_psd != 'psd_lower_15avg':
                    # Now we record the desirable variable in the netcdf example: psd_up and we transform the nans in the fillval value
                    var = fout.createVariable(var_psd, nc_vars[var_psd]['dtype'], nc_vars[var_psd]['dims'],
                                              zlib=True)
                    # set a bunch of netCDF dataset  or group attributes at once using a python dictionary
                    var.setncatts(nc_vars[var_psd]['attrs'])
                    var[:] = nc_vars[var_psd]['val']

                else:
                    # Now we record the desirable variable in the netcdf example: psd_up and we transform the nans in the fillval value
                    var = fout.createVariable(var_psd, nc_vars[var_psd]['dtype'], nc_vars[var_psd]['dims'],
                                              zlib=True, fill_value=self.fillval)
                    # set a bunch of netCDF dataset  or group attributes at once using a python dictionary
                    var.setncatts(nc_vars[var_psd]['attrs'])
                    tmp = nc_vars[var_psd]['val']
                    print("Setting variable %s (shape %s) with shape %s from tmp with shape %s" % \
                          (var_psd, var.shape, tmp[~tmp.mask].shape, tmp.shape))
                    var[:] = tmp  # nc_vars[ncvar]['val']
            fout.close()

        print('finish write_subperiod_var')


    def retrieve_stations(self, ncvar, st_file=None):
        """ Read txt file and load coords """

        inp_file = st_file or self.st_file
        print("Station file:", inp_file)

        all_stations = pd.read_excel(inp_file)
        self.alt = all_stations.zcoord[17]
        self.lon = all_stations.xcoord[3]
        self.lat = all_stations.ycoord[3]


    def write_netcdf(self, counter):
        """ Write NetCDF4 zipped files according to department standards plus CF-1.6 """
        #We specify the path of the folder where we save the files
        outdir = os.path.join(self.out_dir, 'fidas2_lower')
        if not os.path.exists(outdir):
            os.makedirs(outdir)

        #Variables of the netcdf are specified at the beginning inside _nc_vars()
        #All the netcdf files are in: /esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1a and inside this folder we create one folder per instrument
        for ncvar in self._nc_vars():
            if (ncvar == 'diam_min' or ncvar == 'diam_mean' or ncvar == 'diam_max'):
                continue
            #ncvar are declared in _nc_vars
            self.retrieve_stations(ncvar,st_file=self.st_file)
            self.write_subperiod_var(ncvar, outdir, counter)


    def open_psd_netcdf(self, path):
        """We create a function to read each psd_ .nc netcdf file level 1a """

        # Open netcdf file
        f = nc(path, "r", format="NETCDF4")

        # First examination of the netcdf file
        f.variables

        for ncvar_name in f.variables:
            # List of name, units and shape of the variables in the netcdf file
            print(ncvar_name, f.variables[ncvar_name].units, f.variables[ncvar_name].shape)

        # Saving the metadata of time
        time_metadata = f.variables['time']
        time_start = datetime.strptime(time_metadata.getncattr('units')[15:34], '%Y-%m-%d %H:%M:%S')

        # Accessing data from time, latitude, longitude and altitude
        time_var = ma.getdata(f.variables['time'][:])
        time_end = datetime.strptime(
            time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time_start.timestamp() + time_var[-1])),
            '%Y-%m-%d %H:%M:%S')
        date_time = pd.date_range(time_start, time_end, periods=time_var.shape[0], tz='UTC')
        latitude = ma.getdata(f.variables['latitude'][:])
        longitude = ma.getdata(f.variables['longitude'][:])
        altitude = ma.getdata(f.variables['altitude'][:])

        # We construct a dataframe with datetime and main variables of the netcdf file
        # Variables: psd_up, diam_min, diam_mean and diam_max
        diameters = pd.DataFrame()
        for idx, ncvar_name in enumerate(list(f.variables)[5:]):
            if ncvar_name == 'psd_upper' or ncvar_name == 'psd_lower':
                ncvar_val = f.variables[ncvar_name][:]
                # Removing the mask
                ncvar_val = ma.getdata(ncvar_val)
                psd_dataframe = pd.DataFrame(ncvar_val)
                psd_dataframe.index = date_time  # setting 'date' as index
            else:
                ncvar_val = f.variables[ncvar_name][:]
                diameters[ncvar_name] = ncvar_val

        # Close the netcdf file
        f.close()

        return psd_dataframe, diameters

    def open_all_files_fidas2_lower(self):
        """We create a function to read each psd_ .nc netcdf file level 1a and gather all together in an array of arrays"""

        # We specify the path where we have the netcdf file we want to open
        # List of psd_lower files
        name_files_psd_lower = []
        for name in glob.glob('/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1a/fidas2_lower/psd_l*.nc'):
            name_files_psd_lower.append(name)

        # Sort names alphabetically
        name_files_psd_lower = sorted(name_files_psd_lower)

        psd_lower_dataframes = list(range(len(name_files_psd_lower)))
        for idx, i in enumerate(name_files_psd_lower):
            path = i  # Path where it is the file
            psd_dataframe, diameters = self.open_psd_netcdf(path)
            psd_dataframe = psd_dataframe.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
            psd_lower_dataframes[idx] = psd_dataframe

        return psd_lower_dataframes, name_files_psd_lower, diameters

    def psd_avg15_all_files_fidas(self, name_files_psd_upper, psd_upper_dataframes):
        psd_upper_15min_avg_dataframes = list(range(len(name_files_psd_upper)))
        tot_weights = list(range(len(name_files_psd_upper)))
        for idx, name_f in enumerate(name_files_psd_upper):
            psd_dataframe_test = psd_upper_dataframes[idx]
            ini_period = datetime((psd_dataframe_test.index[0]).year, (psd_dataframe_test.index[0]).month,
                                  (psd_dataframe_test.index[0]).day, (psd_dataframe_test.index[0]).hour,
                                  15 * ((psd_dataframe_test.index[0]).minute // 15))
            initial_period = ini_period + timedelta(minutes=15)

            en_period = datetime((psd_dataframe_test.index[-1]).year, (psd_dataframe_test.index[-1]).month,
                                 (psd_dataframe_test.index[-1]).day, (psd_dataframe_test.index[-1]).hour,
                                 15 * ((psd_dataframe_test.index[-1]).minute // 15))
            end_period = en_period + timedelta(seconds=119)
            psd_dataframe_test = psd_dataframe_test.loc[initial_period:end_period]

            initial_time = psd_dataframe_test.index[0]
            end_time = initial_time + timedelta(minutes=15)
            date_time_15min = pd.date_range(start=(initial_period + timedelta(minutes=15)), end=end_period, freq='15min')

            nb_intervals = len(date_time_15min)
            psd_15min_avg = pd.DataFrame()
            all_weights = [[] for _ in range(nb_intervals)]

            def weigthed_avg(dat):
                masked_data = np.ma.masked_array(dat, np.isnan(
                    dat))  # We mask the nan data in order to not use these values to calculate the average
                len_data = len(dat)
                nb_nans = np.count_nonzero(np.isnan(dat))
                # print(len_data)
                # print(nb_nans)
                if nb_nans > (len_data / 2):  # If more than the half of the data are nans the average is nan
                    result = np.nan
                else:
                    result = np.ma.average(masked_data,
                                           weights=weights)  # If any of the values are nans (less than the half of the data) we don't take them into account to calculate the weighted avg

                return result

            for i in range(nb_intervals):
                print(i)
                if initial_time.minute % 2 == 0:  # If the initial minute is even (par)
                    if initial_time.minute == 16 or initial_time.minute == 46:
                        subset = psd_dataframe_test[initial_time: end_time]
                    else:
                        subset = psd_dataframe_test[initial_time:(end_time + timedelta(minutes=1))]

                    n_weight_120 = len(subset) - 2
                    weights_120 = [120] * n_weight_120
                    a = (subset.index[0]).timestamp() - (date_time_15min[i] - timedelta(minutes=15)).timestamp()
                    b = 120 - ((subset.index[-1]).timestamp() - (date_time_15min[i]).timestamp())
                    weights = [a] + weights_120 + [b]
                    print(subset)
                    print(weights)
                    avg15 = subset.apply(weigthed_avg, axis=0)
                    avg15_df = pd.DataFrame([avg15])
                    print(avg15)
                else:
                    if initial_time.minute == 15 or initial_time.minute == 45:
                        subset = psd_dataframe_test[initial_time:(end_time + timedelta(minutes=1))]
                    else:
                        subset = psd_dataframe_test[initial_time: end_time]

                    n_weight_120 = len(subset) - 2
                    weights_120 = [120] * n_weight_120
                    a = (subset.index[0]).timestamp() - (date_time_15min[i] - timedelta(minutes=15)).timestamp()
                    b = 120 - ((subset.index[-1]).timestamp() - (date_time_15min[i]).timestamp())
                    weights = [a] + weights_120 + [b]
                    print(subset)
                    print(weights)
                    avg15 = subset.apply(weigthed_avg, axis=0)
                    avg15_df = pd.DataFrame([avg15])
                    print(avg15)

                all_weights[i].append(weights)
                initial_time = subset.index[-1]
                end_time = subset.index[-1] + timedelta(minutes=15)
                psd_15min_avg = psd_15min_avg.append(avg15_df)

            psd_15min_avg.index = date_time_15min
            psd_upper_15min_avg_dataframes[idx] = psd_15min_avg
            tot_weights[idx] = all_weights

        return psd_upper_15min_avg_dataframes

    def prepare_data_netcdf(self, psd_lower_15min_avg_dataframes):
        psd_lower_avg15_20190903_111500 = pd.DataFrame()
        psd_lower_avg15_20190907_111500 = pd.DataFrame()

        for idx, i in enumerate(psd_lower_15min_avg_dataframes):
            if idx == 0 or idx == 1:
                psd_lower_avg15_20190903_111500 = psd_lower_avg15_20190903_111500.append(i)
            else:
                psd_lower_avg15_20190907_111500 = psd_lower_avg15_20190907_111500.append(i)

        psd_lower_avg15_20190903_111500 = psd_lower_avg15_20190903_111500.reindex(
            pd.date_range(start=psd_lower_avg15_20190903_111500.index[0], end=psd_lower_avg15_20190903_111500.index[-1],
                          freq='15min'))  # Filling the gaps with NaN
        psd_lower_avg15_20190907_111500 = psd_lower_avg15_20190907_111500.reindex(
            pd.date_range(start=psd_lower_avg15_20190907_111500.index[0], end=psd_lower_avg15_20190907_111500.index[-1],
                          freq='15min'))  # Filling the gaps with NaN

        psd_lower_avg15_nc = [psd_lower_avg15_20190903_111500, psd_lower_avg15_20190907_111500]

        return psd_lower_avg15_nc

    def retrieve_fidas2_lower_level2data_avg15(self):
        """ This function calls the functions defined above, assign values to the netcdf variables and creating netcdf files """

        ### We open all the netcdf files of the campaign and save each one in one element of a list (array of arrays)
        psd_lower_dataframes, name_files_psd_lower, diameters = self.open_all_files_fidas2_lower()
        psd_lower_15min_avg_dataframes = self.psd_avg15_all_files_fidas(name_files_psd_lower, psd_lower_dataframes)
        psd_lower_avg15_nc = self.prepare_data_netcdf(psd_lower_15min_avg_dataframes)
        self.diam_min = diameters['diam_min'].to_numpy()
        self.diam_mean = diameters['diam_mean'].to_numpy()
        self.diam_max = diameters['diam_max'].to_numpy()
        Number_netcdf_files= 2  #We create 2 netcdf files


        # we fill psd_up values from those of psd_upper_avg15_nc
        for counter in range(Number_netcdf_files):
            if counter == 0:
                psd_down_avg15 = (psd_lower_avg15_nc[0]).to_numpy()
                time_vector = [(psd_lower_avg15_nc[0].index[idx+1]-psd_lower_avg15_nc[0].index[0]).total_seconds() for idx in range(len(psd_lower_avg15_nc[0].index)-1)]
                time_vector.insert(0,0)
                self.time = time_vector
                self.initial_datetime = (psd_lower_avg15_nc[0]).index[0]
            elif counter ==1:
                psd_down_avg15 = (psd_lower_avg15_nc[1]).to_numpy()
                time_vector = [(psd_lower_avg15_nc[1].index[idx + 1] - psd_lower_avg15_nc[1].index[0]).total_seconds() for idx in range(len(psd_lower_avg15_nc[1].index) - 1)]
                time_vector.insert(0,0)
                self.time = time_vector
                self.initial_datetime = (psd_lower_avg15_nc[1]).index[0]

            print("Setting variables ...")
            #We put a mask to differentiate nan values
            self.timesteps = len(self.time) #number of timesteps
            self.nb_size_intervals = psd_down_avg15.shape[1]
            self.psd_lower_15avg = np.ma.masked_where(np.isnan(psd_down_avg15), psd_down_avg15)
            print(self.psd_lower_15avg.shape)
            self.write_netcdf(counter)


if __name__ == "__main__":
    x = fidas2_lower_level2_avg15()
    x.retrieve_fidas2_lower_level2data_avg15()

