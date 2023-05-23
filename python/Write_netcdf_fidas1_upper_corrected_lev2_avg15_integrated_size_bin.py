#!/usr/bin/env python
##Program to write psd_upper level2 15min avg in integrated size bin resolution after correcting by systematic correction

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
from Open_netcdf_files import open_psd_level2_netcdf
from lamda_for_uncertainty import lamda_and_random_dev_calc

#We create 1 netcdf file with the data of the whole period used in my first paper
#We apply the systematic correction derived from the intercomparison period

class fidas1_upper_level2_avg15(object):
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
        self.psd_upper_15avg = None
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


    # Here we define all the variables of fidas1_up
    # We will create a netcdf file for psd_up and another one for operating parameters
    def _nc_vars(self):
        return {
            'psd_upper_15avg': {
                'dims': ('time', 'nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'm-3',
                    'height_above_ground_level':  '3.47 m',
                    'instrument': 'fine dust measurement device Fidas® 200 S',
                    'long_name': "15-minute weighted average particle size distribution of number concentration in integrated size bin resolution after systematic correction based on the intercomparison period at the end of the campaign. Fidas is considered efficient from the second integrated bin.",
                },
                'val': self.psd_upper_15avg,
            },
            'diam_min': {
                'dims': ('nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'µm',
                    'instrument': 'fine dust measurement device Fidas® 200 S',
                    'long_name': "lower limit (in terms of particle diameter) of the integrated size interval. Fidas is considered efficient from the second integrated bin.",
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
                    'long_name': "mean value (in terms of particle diameter) of the integrated size interval.Fidas is considered efficient from the second integrated bin.",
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
                    'long_name': "upper limit (in terms of particle diameter) of the integrated size interval.Fidas is considered efficient from the second integrated bin.",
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

        # output file name
        fname = os.path.join(outdir, "%s_%s_integrated_bins.nc" % (ncvar, self.initial_datetime.strftime('%Y%m%d_%H%M%S')))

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

        if (ncvar == 'psd_upper_15avg'): #this is to save psd_upper15avg, diam_min, diam_mean and diam_max in the same file
            psd_vars = list(nc_vars.keys())[0:4]
            for var_psd in psd_vars:
                if var_psd != 'psd_upper_15avg':
                    # Now we record the desirable variable in the netcdf example: psd_up and we transform the nans in the fillval value
                    var = fout.createVariable(var_psd, "f8", nc_vars[var_psd]['dims'],
                                              zlib=True) #nc_vars[var_psd]['dtype']
                    # set a bunch of netCDF dataset  or group attributes at once using a python dictionary
                    var.setncatts(nc_vars[var_psd]['attrs'])
                    var[:] = nc_vars[var_psd]['val']

                else:
                    # Now we record the desirable variable in the netcdf example: psd_up and we transform the nans in the fillval value
                    var = fout.createVariable(var_psd, "f8", nc_vars[var_psd]['dims'],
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
        outdir = os.path.join(self.out_dir, 'fidas1_upper')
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



    def open_all_files_fidas1_upper(self):
        #We open netcdf files of PSD from fidas2_lower
        #PSD are in particles/cm³
        #Specify the path of the file that you want to open
        common_path = '/esarchive/scratch/cgonzal6'
        path_upper = [
            common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190903_111500.nc',
            common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190907_111500.nc']
        psd_dataframe_upper = pd.DataFrame()

        #We open and combine both files (from 3rd to 7th Sept and from 7th Sept to 1st Oct)
        for i in range(len(path_upper)):
            ### We open all the netcdf files of the campaign and save each one in one element of a list (array of arrays)
            psd_dataframe_upper_aux, diameters = open_psd_level2_netcdf(path_upper[i])
            psd_dataframe_upper = psd_dataframe_upper.append(psd_dataframe_upper_aux)

        del psd_dataframe_upper_aux
        #We fill the gaps between files with nans
        psd_dataframe_upper = psd_dataframe_upper.reindex(pd.date_range(start=psd_dataframe_upper.index[0], end=psd_dataframe_upper.index[-1], freq='15min'))

        #We replace -9999 values by nans
        psd_dataframe_upper = psd_dataframe_upper.replace(-9999, np.nan)

        #We want the sqrt(dmin*dmax) as diam_mean
        diameters['diam_mean'] = np.sqrt(diameters.diam_min * diameters.diam_max)

        #In the paper we select only this period
        interval_of_study_start = '2019-09-04 00:00:00'
        interval_of_study_end = '2019-10-01 08:00:00'
        psd_dataframe_upper = psd_dataframe_upper * pow(10, 6)  # we transform Particles/cm³ to Particles/m³
        psd_dataframe_upper = [psd_dataframe_upper.loc[interval_of_study_start:interval_of_study_end]]

        return psd_dataframe_upper, diameters


    ###We aggregate by four the intervals except the last one that contains 3 bins
    def aggregation_intervals(self,psd_dataframe_lower,diameters,nb_group_int,last_col):
        psd_dataframe_lower_aggregate = pd.DataFrame()
        diameters_aggregate_min = []
        diameters_aggregate_max = []
        if last_col==True:
            psd_dataframe_lower=psd_dataframe_lower.iloc[:,:-1]#To not use last column that contains Cn
        for idx, i in enumerate(range(0, psd_dataframe_lower.shape[1], nb_group_int)):
            print(idx,i, psd_dataframe_lower.shape[1], nb_group_int)
            psd_dataframe_lower_aggregate[idx] = (psd_dataframe_lower.iloc[:, i:i + nb_group_int]).sum(axis=1,min_count=1)
            diameters_aggregate_min.append(diameters.diam_min[i])
            if nb_group_int==4 and i==60:
                diameters_aggregate_max.append(diameters.diam_max[i + nb_group_int - 2])
            else:
                diameters_aggregate_max.append(diameters.diam_max[i + nb_group_int-1])

        diameters = pd.DataFrame({'diam_min': diameters_aggregate_min, 'diam_max': diameters_aggregate_max})
        # We calculate mean_diameter for each interval
        #diameters['diam_mean'] = diameters.diam_min + ((diameters.diam_max - diameters.diam_min) / 2)
        diameters['diam_mean']=np.sqrt(diameters.diam_min*diameters.diam_max)
        return psd_dataframe_lower_aggregate,diameters


    def retrieve_fidas1_upper_level2data_avg15(self):
        """ This function calls the functions defined above, assign values to the netcdf variables and creating netcdf files """

        ### We open all the netcdf files of the campaign and save each one in one element of a list (array of arrays)
        psd_upper_avg15_nc, diameters = self.open_all_files_fidas1_upper()

        #We want to represent the PSD in the integrated size bin resolution
        psd_upper_avg15_nc[0]=psd_upper_avg15_nc[0].iloc[:,10:73]
        psd_upper_avg15_nc[0] = psd_upper_avg15_nc[0].T.reset_index(drop=True).T
        diameters = diameters[10:73].reset_index(drop=True)


        #In fig07 we represent FidasU corrected in integrated size bin resolution, calcualted as the original lambdas multiplied by the fidasU concentr. and then integrating the size bins
        lambdas_nb, lambdas_mass, std_random_dev_nb, std_random_dev_mass,a_nb,b_nb,a_mass,b_mass = lamda_and_random_dev_calc(local=False,
                                                                                                     limit_lambda=False,
                                                                                                     aggreg_int=False)

        psd_upper_avg15_nc[0] = psd_upper_avg15_nc[0].iloc[:, :] * lambdas_nb
        psd_upper_avg15_nc[0],diameters=self.aggregation_intervals(psd_upper_avg15_nc[0], diameters, nb_group_int=4, last_col=False)


        self.diam_min = diameters['diam_min'].to_numpy()
        self.diam_mean = diameters['diam_mean'].to_numpy()
        self.diam_max = diameters['diam_max'].to_numpy()
        Number_netcdf_files= 1  #We create 1 netcdf files


        # we fill psd_low values from those of psd_lower_avg15_nc
        for counter in range(Number_netcdf_files):
            if counter == 0:
                psd_up_avg15 = (psd_upper_avg15_nc[0]).to_numpy()
                time_vector = [(psd_upper_avg15_nc[0].index[idx+1]-psd_upper_avg15_nc[0].index[0]).total_seconds() for idx in range(len(psd_upper_avg15_nc[0].index)-1)]
                time_vector.insert(0,0)
                self.time = time_vector
                self.initial_datetime = (psd_upper_avg15_nc[0]).index[0]


            height = (pd.Series([1.83])).repeat(len(psd_upper_avg15_nc[0]))
            height.index = psd_upper_avg15_nc[0].index
            height.loc['2019-09-04 00:00:00':'2019-09-07 10:15:00'] = 1.69
            heigh= height.to_numpy()
            print("Setting variables ...")
            #We put a mask to differentiate nan values
            self.height = np.ma.masked_where(np.isnan(height), height)
            self.timesteps = len(self.time) #number of timesteps
            self.nb_size_intervals = psd_up_avg15.shape[1]
            self.psd_upper_15avg = np.ma.masked_where(np.isnan(psd_up_avg15), psd_up_avg15)
            print(self.psd_upper_15avg.shape)
            self.write_netcdf(counter)


if __name__ == "__main__":
    x = fidas1_upper_level2_avg15()
    x.retrieve_fidas1_upper_level2data_avg15()

