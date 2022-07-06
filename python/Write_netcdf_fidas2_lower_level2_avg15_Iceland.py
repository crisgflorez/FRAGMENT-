#!/usr/bin/env python
##Program to write psd_up and op_par_up netcdf files from two excels
# (FIDASup_32_Default and Operating_parametersFIDASup) extracted by PDAnalyzer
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
from glob import glob
import pytz
import math
from read_hdf5_fidas import read_hdf5_fidas, read_hdf5_promo
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr
import math
from datetime import datetime


#We create a unique netcdf file from hdf5 fidas files
#The period starts on 11th Aug at 17:16h (before that we performed an intercomparison of two fidas at the same height) until 4th Sept at 11h  (after that we performed an intercomparison between two fidas)
#Our data have a time frequency of 1s.

class fidas2_lower_level2(object):
    """ Class to format data from the campaigns in FRAGMENT """

    #magic method to initiate object
    def __init__(self):
        """ Initialize variables """

        #Directory where we want to save the netcdf files
        self.out_dir = '/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev2/'

        #File that contains the latitude, longitude and latitude of each instrument
        self.st_file = '/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_usb/instrument_location_main_site_iceland.xlsx'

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
        self.pressure_lower_15avg = None
        self.RH_lower_15avg = None
        self.temp_lower_15avg = None
        self.tled_lower_15avg = None
        self.flor_lower_15avg = None


        self.time = None
        self.station_name = 'Paradise'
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
                    'height_above_ground_level': '2 m',
                    'instrument': 'fine dust measurement device Fidas® 200 S',
                    'long_name': "15-minute particle size distribution of number concentration",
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
            'pressure_lower_15avg': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'hPa',
                    'height_above_ground_level': '2 m',
                    'instrument': 'weather station coupled with the fine dust measurement device Fidas® 200 S',
                    'long_name': "15-minute air pressure",
                },
                'val': self.pressure_lower_15avg,
            },
            'temp_lower_15avg': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'ºC',
                    'height_above_ground_level': '2 m',
                    'instrument': 'weather station coupled with the fine dust measurement device Fidas® 200 S',
                    'long_name': "15-minute temperature",
                },
                'val': self.temp_lower_15avg,
            },
            'RH_lower_15avg': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': '%',
                    'height_above_ground_level': '2 m',
                    'instrument': 'weather station coupled with the fine dust measurement device Fidas® 200 S',
                    'long_name': "15-minute relative humidity",
                },
                'val': self.RH_lower_15avg,
            },
            'tled_lower_15avg': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'degrees_celsius',
                    'height_above_ground_level': '2 m',
                    'instrument': 'fine dust measurement device Fidas® 200 S',
                    'long_name': "15-minute led temperature",
                },
                'val': self.tled_lower_15avg,
            },
            'flor_lower_15avg': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'lmin-1',
                    'height_above_ground_level': '2 m',
                    'instrument': 'fine dust measurement device Fidas® 200 S',
                    'long_name': "15-minute flow rate",
                },
                'val': self.flor_lower_15avg,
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
        #ncvar is defined inside the function write_netcdf example: psd_up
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

        if (ncvar == 'psd_lower_15avg'):
            # output file name
            fname = os.path.join(outdir, "%s_%s.nc" % (ncvar,self.initial_datetime.strftime('%Y%m%d_%H%M%S')))
        elif (ncvar == 'pressure_lower_15avg'):
            # output file name
            fname = os.path.join(outdir, "meteo_lower_15avg_%s.nc" % (self.initial_datetime.strftime('%Y%m%d_%H%M%S')))
        elif (ncvar == 'tled_lower_15avg'):
            fname = os.path.join(outdir, "op_par_lower_15avg_%s.nc" % (self.initial_datetime.strftime('%Y%m%d_%H%M%S')))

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

        if (ncvar == 'psd_lower_15avg'): #this is to save psd_up, diam_min, diam_mean and diam_max in the same file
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


        elif (ncvar == 'pressure_lower_15avg'): #this is to save all the meteo parameters in the same file
            op_vars = list(nc_vars.keys())[4:7]
            for var_op in op_vars:
                # Now we record the desirable variable in the netcdf
                var = fout.createVariable(var_op, nc_vars[var_op]['dtype'], nc_vars[var_op]['dims'],
                                          zlib=True, fill_value=self.fillval)
                # set a bunch of netCDF dataset  or group attributes at once using a python dictionary
                var.setncatts(nc_vars[var_op]['attrs'])
                tmp = nc_vars[var_op]['val']
                print("Setting variable %s (shape %s) with shape %s from tmp with shape %s" % \
                      (var_op, var.shape, tmp[~tmp.mask].shape, tmp.shape))
                var[:] = tmp  # nc_vars[ncvar]['val']
            fout.close()

        elif (ncvar == 'tled_lower_15avg'): #this is to save all the meteo parameters in the same file
            op_vars = list(nc_vars.keys())[7:9]
            for var_op in op_vars:
                # Now we record the desirable variable in the netcdf
                var = fout.createVariable(var_op, nc_vars[var_op]['dtype'], nc_vars[var_op]['dims'],
                                          zlib=True, fill_value=self.fillval)
                # set a bunch of netCDF dataset  or group attributes at once using a python dictionary
                var.setncatts(nc_vars[var_op]['attrs'])
                tmp = nc_vars[var_op]['val']
                print("Setting variable %s (shape %s) with shape %s from tmp with shape %s" % \
                      (var_op, var.shape, tmp[~tmp.mask].shape, tmp.shape))
                var[:] = tmp  # nc_vars[ncvar]['val']
            fout.close()
        print('finish write_subperiod_var')


    def retrieve_stations(self, ncvar, st_file=None):
        """ Read txt file and load coords """

        inp_file = st_file or self.st_file
        print("Station file:", inp_file)

        all_stations = pd.read_excel(inp_file)
        self.lon = all_stations.x[0]
        self.lat = all_stations.y[0]


    def write_netcdf(self):
        """ Write NetCDF4 zipped files according to department standards plus CF-1.6 """
        #We specify the path of the folder where we save the files
        outdir = os.path.join(self.out_dir, 'fidas2_lower')
        if not os.path.exists(outdir):
            os.makedirs(outdir)

        #Variables of the netcdf are specified at the beginning inside _nc_vars()
        #All the netcdf files are in: /esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1a and inside this folder we create one folder per instrument
        for ncvar in self._nc_vars():
            if (ncvar == 'diam_min' or ncvar == 'diam_mean' or ncvar == 'diam_max' or ncvar == 'temp_lower_15avg' or ncvar == 'RH_lower_15avg' or ncvar == 'flor_lower_15avg'):
                continue
            #ncvar are declared in _nc_vars
            self.retrieve_stations(ncvar,st_file=self.st_file)
            self.write_subperiod_var(ncvar, outdir)

    def load_and_correct_data(self):
        ####FIDAS 2_LOWER
        def load_all_fidas2(mes_study_s, mes_study_e, day_study_s, end_day):
            psd_fidas2_hdf5 = pd.DataFrame()  # To create an empty data frame
            status_and_op_values_FIDAS2 = pd.DataFrame()
            meteo_values_fidas2_hdf5 = pd.DataFrame()
            PM_values_fidas2_hdf5 = pd.DataFrame()
            for k in range(mes_study_s, (mes_study_e + 1)):
                mes = "%02d" % (k)
                mes_int = int(mes)
                if k == 9:
                    day_study_s = 1
                    end_day = 4

                for i in range(day_study_s, (end_day + 1)):
                    if i == 25 or i == 26:
                        # I don't know why hdf5 file from 23rd aug is not possible to open. However, if needed, .promo file is available for that day
                        # 25th and 26th flooding in the main site
                        continue
                    dia = "%02d" % (i)
                    dia_int = int(dia)
                    path_dia = '/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/original_files/fidas2_lower/2021' + mes + dia
                    print(path_dia)

                    path_dia_fidas2_hdf5 = path_dia + '/' + dia + mes + '21_F2_DOWN.h5'
                    status_and_op_values_FIDAS2_daily, meteo_values_fidas2_hdf5_daily, psd_fidas2_hdf5_daily, PM_values_fidas2_hdf5_daily, diameters_fidas2_hdf5 = read_hdf5_fidas(
                        path_dia_fidas2_hdf5)
                    psd_fidas2_hdf5 = psd_fidas2_hdf5.append(psd_fidas2_hdf5_daily)
                    status_and_op_values_FIDAS2 = status_and_op_values_FIDAS2.append(status_and_op_values_FIDAS2_daily)
                    meteo_values_fidas2_hdf5 = meteo_values_fidas2_hdf5.append(meteo_values_fidas2_hdf5_daily)
                    PM_values_fidas2_hdf5 = PM_values_fidas2_hdf5.append(PM_values_fidas2_hdf5_daily)

            return status_and_op_values_FIDAS2, meteo_values_fidas2_hdf5, psd_fidas2_hdf5, PM_values_fidas2_hdf5, diameters_fidas2_hdf5

        status_and_op_values_FIDAS2, meteo_values_fidas2_hdf5, psd_fidas2_hdf5, PM_values_fidas2_hdf5, diameters_fidas2_hdf5 = load_all_fidas2(
            mes_study_s=8, mes_study_e=9, day_study_s=11, end_day=31)

        #There are extra columns in diameter dataframe, we remove them
        diameters_fidas2_hdf5 = diameters_fidas2_hdf5.iloc[0:65, :]

        #Data from the campaign having both fidas at the same height goes from
        #11/08/2021 17:16h until 04/09/2021 10:58:28h
        psd_fidas2_hdf5=psd_fidas2_hdf5.loc['2021-08-11 17:16:00':'2021-09-04 10:58:28']
        meteo_values_fidas2_hdf5=meteo_values_fidas2_hdf5.loc['2021-08-11 17:16:00':'2021-09-04 10:58:28']
        status_and_op_values_FIDAS2=status_and_op_values_FIDAS2.loc['2021-08-11 17:16:00':'2021-09-04 10:58:28']

        #There are some repeated timestamps. We remove the first repeated timestamp
        #Because when there is a voltage drop it seems that when the instrument is restarted the first second is repeated
        #I trust more the second repeated value as the instrument needs some time to start measuring correctly.
        psd_fidas2_hdf5 = psd_fidas2_hdf5[~psd_fidas2_hdf5.index.duplicated(keep='last')] #remove the first repeated second
        meteo_values_fidas2_hdf5=meteo_values_fidas2_hdf5[~meteo_values_fidas2_hdf5.index.duplicated(keep='last')]
        status_and_op_values_FIDAS2=status_and_op_values_FIDAS2[~status_and_op_values_FIDAS2.index.duplicated(keep='last')]

        #We put a NaN for missing timestamps
        psd_fidas2_hdf5 = psd_fidas2_hdf5.reindex(pd.date_range(start=psd_fidas2_hdf5.index[0], end=psd_fidas2_hdf5.index[-1],
                                                        freq='1s'))  # Filling the gaps with NaN
        meteo_values_fidas2_hdf5 = meteo_values_fidas2_hdf5.reindex(pd.date_range(start=meteo_values_fidas2_hdf5.index[0], end=meteo_values_fidas2_hdf5.index[-1],
                                                        freq='1s'))  # Filling the gaps with NaN
        status_and_op_values_FIDAS2 = status_and_op_values_FIDAS2.reindex(pd.date_range(start=status_and_op_values_FIDAS2.index[0], end=status_and_op_values_FIDAS2.index[-1],
                                                        freq='1s'))  # Filling the gaps with NaN

        #There are some strange values due to power failures, we remove these values
        meteo_values_fidas2_hdf5['Air Pressure'] = np.where((meteo_values_fidas2_hdf5['Air Pressure'] <800), np.nan,
                                                            meteo_values_fidas2_hdf5['Air Pressure'])
        meteo_values_fidas2_hdf5['Relative Humidity'] = np.where((meteo_values_fidas2_hdf5['Relative Humidity'] <20),
                                                                 np.nan, meteo_values_fidas2_hdf5['Relative Humidity'])
        meteo_values_fidas2_hdf5['Temperature'] = np.where((meteo_values_fidas2_hdf5['Temperature'] <2.5), np.nan,
                                                           meteo_values_fidas2_hdf5['Temperature'])

        #When there is a non valid value of any meteo variable we also remove the PSD
        meteo_values_fidas2_hdf5.iloc[meteo_values_fidas2_hdf5.Temperature.isna().nonzero()[0], :] = np.nan
        meteo_values_fidas2_hdf5.iloc[meteo_values_fidas2_hdf5['Air Pressure'].isna().nonzero()[0], :] = np.nan
        meteo_values_fidas2_hdf5.iloc[meteo_values_fidas2_hdf5['Relative Humidity'].isna().nonzero()[0], :] = np.nan
        psd_fidas2_hdf5.iloc[meteo_values_fidas2_hdf5.Temperature.isna().nonzero()[0], :] = np.nan
        status_and_op_values_FIDAS2.iloc[meteo_values_fidas2_hdf5.Temperature.isna().nonzero()[0], :] = np.nan

        #We detected values are not resfreshed when st_TCP==1
        meteo_values_fidas2_hdf5[status_and_op_values_FIDAS2.st_TCP == 1]=np.nan
        psd_fidas2_hdf5[status_and_op_values_FIDAS2.st_TCP == 1]=np.nan
        status_and_op_values_FIDAS2[status_and_op_values_FIDAS2.st_TCP == 1]=np.nan

        meteo_values_fidas2_hdf5[status_and_op_values_FIDAS2['st_weather station'] == 1]=np.nan
        psd_fidas2_hdf5[status_and_op_values_FIDAS2['st_weather station'] == 1]=np.nan
        status_and_op_values_FIDAS2[status_and_op_values_FIDAS2['st_weather station'] == 1]=np.nan

        meteo_values_fidas2_hdf5[status_and_op_values_FIDAS2['st_sensor flow'] == 1]=np.nan
        psd_fidas2_hdf5[status_and_op_values_FIDAS2['st_sensor flow'] == 1]=np.nan
        status_and_op_values_FIDAS2[status_and_op_values_FIDAS2['st_sensor flow'] == 1]=np.nan

        meteo_values_fidas2_hdf5[status_and_op_values_FIDAS2['st_modus'] == 1]=np.nan
        psd_fidas2_hdf5[status_and_op_values_FIDAS2['st_modus'] == 1]=np.nan
        status_and_op_values_FIDAS2[status_and_op_values_FIDAS2['st_modus'] == 1]=np.nan

        #Even if we remove values when st_TCP=1 this value is not updated with the same frequency than the rest of the data acquisition
        #therefore I remove manually values in which values were not refreshed but do not have 1 for st_TCP
        meteo_values_fidas2_hdf5.loc['2021-08-21 11:53:24': '2021-08-22 15:39:00']=np.nan
        psd_fidas2_hdf5.loc['2021-08-21 11:53:24': '2021-08-22 15:39:00']=np.nan
        status_and_op_values_FIDAS2.loc['2021-08-21 11:53:24': '2021-08-22 15:39:00'] = np.nan

        meteo_values_fidas2_hdf5.loc['2021-08-24 12:07:58': '2021-08-24 16:46:59']=np.nan
        psd_fidas2_hdf5.loc['2021-08-24 12:07:58': '2021-08-24 16:46:59']=np.nan
        status_and_op_values_FIDAS2.loc['2021-08-24 12:07:58': '2021-08-24 16:46:59'] = np.nan

        meteo_values_fidas2_hdf5.loc['2021-08-23 09:28:34': '2021-08-23 16:21:43']=np.nan
        psd_fidas2_hdf5.loc['2021-08-23 09:28:34': '2021-08-23 16:21:43']=np.nan
        status_and_op_values_FIDAS2.loc['2021-08-23 09:28:34': '2021-08-23 16:21:43'] = np.nan

        #Last columns of psd_fidas are empty
        psd_fidas2_hdf5=psd_fidas2_hdf5.iloc[:, 0:65]

        return psd_fidas2_hdf5,meteo_values_fidas2_hdf5,status_and_op_values_FIDAS2,diameters_fidas2_hdf5

    def avg15(self,psd_fidas1_hdf5,meteo_values_fidas1_hdf5,status_and_op_values_FIDAS1):
        psd_fidas1_hdf5_15avg=psd_fidas1_hdf5.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00
        meteo_values_fidas1_hdf5_15avg=meteo_values_fidas1_hdf5.resample('15min', label='right').mean()
        status_and_op_values_FIDAS1_15avg=status_and_op_values_FIDAS1.resample('15min', label='right').mean()
        return psd_fidas1_hdf5_15avg, meteo_values_fidas1_hdf5_15avg, status_and_op_values_FIDAS1_15avg

    def retrieve_fidas2_lw_level2data(self):
        """ This function calls the functions defined above, assign values to the netcdf variables and creating netcdf files """

        psd_fidas2_hdf5,meteo_values_fidas2_hdf5,status_and_op_values_FIDAS2,diameters_fidas2_hdf5 = self.load_and_correct_data()
        psd_fidas2_hdf5_15avg, meteo_values_fidas2_hdf5_15avg, status_and_op_values_FIDAS2_15avg = self.avg15(
            psd_fidas2_hdf5, meteo_values_fidas2_hdf5, status_and_op_values_FIDAS2)

        self.diam_min =(diameters_fidas2_hdf5.iloc[:,0]).to_numpy()
        self.diam_mean = (diameters_fidas2_hdf5.iloc[:,1]).to_numpy()
        self.diam_max =(diameters_fidas2_hdf5.iloc[:,2]).to_numpy()

        # we fill psd_up values from those of the dataframe psd_fidas1_hdf5
        # we fill pvel_up, puperf_up, tled_up and flor_up values from those of the dataframe oper_par_fidas1_up_lev1

        psd_lw = (psd_fidas2_hdf5_15avg.iloc[:,:]).to_numpy()
        pressure_lw = (meteo_values_fidas2_hdf5_15avg['Air Pressure']).to_numpy()
        RH_lw = (meteo_values_fidas2_hdf5_15avg['Relative Humidity']).to_numpy()
        temp_lw=(meteo_values_fidas2_hdf5_15avg['Temperature']).to_numpy()
        tled_lw = (status_and_op_values_FIDAS2_15avg['LED TEMP Fidas status']).to_numpy()
        flor_lw = (status_and_op_values_FIDAS2_15avg['flow rate']).to_numpy()
        time_vector=[(psd_fidas2_hdf5_15avg.index[idx+1]-psd_fidas2_hdf5_15avg.index[0]).total_seconds() for idx in range(len(psd_fidas2_hdf5_15avg.index)-1)]
        time_vector.insert(0,0)
        self.time = time_vector
        self.initial_datetime = psd_fidas2_hdf5_15avg.index[0]

        print("Setting variables ...")
        #We put a mask to differentiate nan values
        self.timesteps = len(self.time) #number of timesteps
        self.nb_size_intervals = psd_lw.shape[1]
        self.psd_lower_15avg = np.ma.masked_where(np.isnan(psd_lw), psd_lw)
        self.pressure_lower_15avg = np.ma.masked_where(np.isnan(pressure_lw), pressure_lw)
        self.RH_lower_15avg = np.ma.masked_where(np.isnan(RH_lw), RH_lw)
        self.temp_lower_15avg = np.ma.masked_where(np.isnan(temp_lw), temp_lw)
        self.tled_lower_15avg = np.ma.masked_where(np.isnan(tled_lw), tled_lw)
        self.flor_lower_15avg = np.ma.masked_where(np.isnan(flor_lw), flor_lw)
        print(self.psd_lower_15avg.shape)
        self.write_netcdf()

if __name__ == "__main__":
    x = fidas2_lower_level2()
    x.retrieve_fidas2_lw_level2data()
