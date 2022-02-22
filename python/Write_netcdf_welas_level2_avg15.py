#!/usr/bin/env python
##Program to write psd_welas level2 15min avg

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
import time
import matplotlib.cm as cm
from scipy import stats
import math
from metpy.units import units
import metpy.calc

#We create a netcdf file including 15min averages during the whole campaign

class welas_level2_avg15(object):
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
        self.psd_welas_15avg = None
        self.diam_min = None
        self.diam_mean = None
        self.diam_max = None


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


    # Here we define all the variables of welas
    # We will create a netcdf file for psd_up and another one for operating parameters
    def _nc_vars(self):
        return {
            'psd_welas_15avg': {
                'dims': ('time', 'nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'cm-3',
                    'height_above_ground_level': '3 m',
                    'instrument': 'fine dust measurement device Promo® 2000',
                    'long_name': "15-minute weighted average particle size distribution of number concentration",
                },
                'val': self.psd_welas_15avg,
            },
            'diam_min': {
                'dims': ('nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'µm',
                    'instrument': 'fine dust measurement device Promo® 2000',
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
                    'instrument': 'fine dust measurement device Promo® 2000',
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
                    'instrument': 'fine dust measurement device Promo® 2000',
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


    def write_subperiod_var(self, ncvar, outdir):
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

        if (ncvar == 'psd_welas_15avg'): #this is to save psd_upper15avg, diam_min, diam_mean and diam_max in the same file
            psd_vars = list(nc_vars.keys())[0:4]
            for var_psd in psd_vars:
                if var_psd != 'psd_welas_15avg':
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
        self.lon = all_stations.xcoord[12]
        self.lat = all_stations.ycoord[12]


    def write_netcdf(self):
        """ Write NetCDF4 zipped files according to department standards plus CF-1.6 """
        #We specify the path of the folder where we save the files
        outdir = os.path.join(self.out_dir, 'welas')
        if not os.path.exists(outdir):
            os.makedirs(outdir)

        #Variables of the netcdf are specified at the beginning inside _nc_vars()
        #All the netcdf files are in: /esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1a and inside this folder we create one folder per instrument
        for ncvar in self._nc_vars():
            if (ncvar == 'diam_min' or ncvar == 'diam_mean' or ncvar == 'diam_max'):
                continue
            #ncvar are declared in _nc_vars
            self.retrieve_stations(ncvar,st_file=self.st_file)
            self.write_subperiod_var(ncvar, outdir)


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
            if ncvar_name == 'psd_welas' :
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

    def open_all_files_welas(self):
        """We create a function to read each psd_ .nc netcdf file level 1a and gather all together in an array of arrays"""

        # We specify the path where we have the netcdf file we want to open
        # List of psd_upper files
        name_files_psd_welas = []
        for name in glob.glob('/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1a/welas/psd_w*.nc'):
            name_files_psd_welas.append(name)

        # List of op_par_upper files
        name_files_op_welas = []
        for name in glob.glob('/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1a/welas/[o]*.nc'):
            name_files_op_welas.append(name)

        # Sort names alphabetically
        name_files_psd_welas = sorted(name_files_psd_welas)
        name_files_op_welas = sorted(name_files_op_welas)

        psd_welas_dataframes = list(range(len(name_files_psd_welas)))
        for idx, i in enumerate(name_files_psd_welas):
            path = i  # Path where it is the file
            psd_dataframe, diameters = self.open_psd_netcdf(path)
            psd_dataframe = psd_dataframe.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
            psd_welas_dataframes[idx] = psd_dataframe

        return psd_welas_dataframes, name_files_psd_welas, diameters

    def psd_avg15_all_files_welas(self, name_files_psd_upper, psd_upper_dataframes):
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
            end_period = en_period + timedelta(seconds=59)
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
                subset = psd_dataframe_test[initial_time: end_time]

                n_weight_60 = len(subset) - 2
                weights_60 = [60] * n_weight_60
                a = (subset.index[0]).timestamp() - (date_time_15min[i] - timedelta(minutes=15)).timestamp()
                b = 60 - ((subset.index[-1]).timestamp() - (date_time_15min[i]).timestamp())
                weights = [a] + weights_60 + [b]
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

    def prepare_data_netcdf(self, psd_welas_15min_avg_dataframes):
        psd_welas_avg15 = pd.DataFrame()

        for idx, i in enumerate(psd_welas_15min_avg_dataframes):
            psd_welas_avg15 = psd_welas_avg15.append(i)

        psd_welas_avg15 = psd_welas_avg15.reindex(
            pd.date_range(start=psd_welas_avg15.index[0], end=psd_welas_avg15.index[-1],
                          freq='15min'))  # Filling the gaps with NaN
        return psd_welas_avg15

    def retrieve_welas_level2data_avg15(self):
        """ This function calls the functions defined above, assign values to the netcdf variables and creating netcdf files """

        ### We open all the netcdf files of the campaign and save each one in one element of a list (array of arrays)
        psd_welas_dataframes, name_files_psd_welas, diameters = self.open_all_files_welas()
        psd_welas_15min_avg_dataframes = self.psd_avg15_all_files_welas(name_files_psd_welas, psd_welas_dataframes)
        psd_welas_avg15_nc = self.prepare_data_netcdf(psd_welas_15min_avg_dataframes)
        self.diam_min = diameters['diam_min'].to_numpy()
        self.diam_mean = diameters['diam_mean'].to_numpy()
        self.diam_max = diameters['diam_max'].to_numpy()


        # we fill psd_welas values from those of psd_welas_avg15_nc
        psd_welas_avg15 = (psd_welas_avg15_nc).to_numpy()
        time_vector = [(psd_welas_avg15_nc.index[idx+1]-psd_welas_avg15_nc.index[0]).total_seconds() for idx in range(len(psd_welas_avg15_nc.index)-1)]
        time_vector.insert(0,0)
        self.time = time_vector
        self.initial_datetime = (psd_welas_avg15_nc).index[0]

        print("Setting variables ...")
        #We put a mask to differentiate nan values
        self.timesteps = len(self.time) #number of timesteps
        self.nb_size_intervals = psd_welas_avg15.shape[1]
        self.psd_welas_15avg = np.ma.masked_where(np.isnan(psd_welas_avg15), psd_welas_avg15)
        print(self.psd_welas_15avg.shape)
        self.write_netcdf()



if __name__ == "__main__":
    x = welas_level2_avg15()
    x.retrieve_welas_level2data_avg15()

