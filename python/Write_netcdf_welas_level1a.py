#!/usr/bin/env python
##Program to write psd_welas and op_par_welas netcdf files from two excels
# (WELAS_32_Default and Operating_parametersWELAS) extracted by PDAnalyzer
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
from Open_netcdf_files import open_psd_netcdf
from read_hdf5_fidas import read_hdf5_fidas, read_hdf5_promo
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr
import numpy as np
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr
import numpy as np
import glob
import numpy.ma as ma
import time

#We create  different netcdf files from welas data
#In each file the timestamp changes. Sometimes the data were recorded in odd minutes and sometimes in even minutes.
#The second of recording also varies
#In addition, I have applied time synchronization correction to the data based on the table in FIDASup.docx
#Our data have a time frequency of 1min. Each value is the mean of the previous 60 seconds

class welas_level1a(object):
    """ Class to format data from the campaigns in FRAGMENT """

    #magic method to initiate object
    def __init__(self):
        """ Initialize variables """

        #Directory where we want to save the netcdf files
        self.out_dir = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1a/'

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
        self.psd_welas = None
        self.diam_min = None
        self.diam_mean = None
        self.diam_max = None
        self.pvel_welas = None
        self.puperf_welas = None
        self.flor_welas = None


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
    # We will create a netcdf file for psd_welas and another one for operating parameters
    def _nc_vars(self):
        return {
            'psd_welas': {
                'dims': ('time', 'nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'cm-3',
                    'height_above_ground_level': '3 m',
                    'instrument': 'fine dust measurement device Promo® 2000',
                    'long_name': "1-minute average particle size distribution of number concentration",
                },
                'val': self.psd_welas,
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
            'pvel_welas': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'ms-1',
                    'height_above_ground_level': '3 m',
                    'instrument': 'fine dust measurement device Promo® 2000',
                    'long_name': "instantaneous particle velocity",
                },
                'val': self.pvel_welas,
            },
            'puperf_welas': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': '%',
                    'height_above_ground_level': '3 m',
                    'instrument': 'fine dust measurement device Promo® 2000',
                    'long_name': "instantaneous suction pump performance",
                },
                'val': self.puperf_welas,
            },
            'flor_welas': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'lmin-1',
                    'height_above_ground_level': '3 m',
                    'instrument': 'fine dust measurement device Promo® 2000',
                    'long_name': "instantaneous flow rate",
                },
                'val': self.flor_welas,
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

        if (ncvar == 'psd_welas'):
            # output file name
            fname = os.path.join(outdir, "%s_%s.nc" % (ncvar,self.initial_datetime.strftime('%Y%m%d_%H%M%S')))
        elif (ncvar == 'pvel_welas'):
            fname = os.path.join(outdir, "op_par_welas_%s.nc" % (self.initial_datetime.strftime('%Y%m%d_%H%M%S')))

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

        if (ncvar == 'psd_welas'): #this is to save psd_welas, diam_min, diam_mean and diam_max in the same file
            psd_vars = list(nc_vars.keys())[0:4]
            for var_psd in psd_vars:
                if var_psd != 'psd_welas':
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


        elif (ncvar == 'pvel_welas'): #this is to save all the operating parameters in the same file
            op_vars = list(nc_vars.keys())[4:8]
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
            if (ncvar == 'diam_min' or ncvar == 'diam_mean' or ncvar == 'diam_max' or ncvar == 'puperf_welas' or ncvar == 'flor_welas'):
                continue
            #ncvar are declared in _nc_vars
            self.retrieve_stations(ncvar,st_file=self.st_file)
            self.write_subperiod_var(ncvar, outdir)


    def load_welas_32_def(self):
        """Function to read and process the data contained in WELAS_32_Default.xlsx"""
        ###WELAS_ promo data (1 value every 1min, mean 60s)
        #First I extract the intervals of the size distribution
        welas = pd.read_excel('/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/original_files/promo/WELAS_32_Default.xlsx', header=0, skiprows=[1,2,3], parse_dates=[['date (begin of interval)','time (begin of interval)']])
        diameters =welas.iloc[0:3,5:77]
        del welas
        diameters.index = ['d_min', 'd_cent', 'd_max']
        diameters.columns = [('Int_'+ str(i)) for i in range(diameters.shape[1])]

        welas= pd.read_excel('/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/original_files/promo/WELAS_32_Default.xlsx', header=0, skiprows=[1,2,3,4,5,6,7], parse_dates=[['date (begin of interval)','time (begin of interval)']])
        #~/Documents/Cristina/M_HAMID/Data_fidas_extracted_pdanalyzer/FIDAS_UP/FIDAS_UP/FIDASup_32_Default.xlsx
        #/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/FIDAS1_UP/FIDASup_32_Default.xlsx
        welas = welas.drop(welas.columns[77:155], axis=1) #Delete last columns containing accumulated sum of psd
        welas.rename(columns={'date (begin of interval)_time (begin of interval)': 'Date'}, inplace=True)  # change the name of the columns
        welas.set_index('Date', inplace=True)  # set column 'date' to index
        welas = welas.drop(welas.columns[0:4], axis=1) #Delete the 3rd and 4th columns
        welas.columns.values[0:welas.shape[1]]=list(diameters.columns)
        welas['Cn']=welas.sum(axis=1)

        ###############Checks for choosing a second or the next one in the periods of the data################
        def checks_seconds(welas,sec1,sec2):
            mask_1 = (welas.index.second == sec1) #Checking first second
            period_second1=welas[mask_1]  #len(period_23)=1331
            mask_2 = (welas.index.second == sec2) #Checking second second
            period_second2=welas[mask_2]  #len(period_24)=1494
            max_len=max(len(period_second1),len(period_second2))
            if max_len==len(period_second1):
                seconds_chosen=sec1
            else:
                seconds_chosen=sec2
            #other seconds
            mask_others = (welas.index.second != sec1) & (welas.index.second != sec2)
            period_others=welas[mask_others] #len(period_dif)=23
            print('There are '+ str(len(period_second1))+' values of second '+str(sec1))
            print('There are '+ str(len(period_second2))+' values of second '+str(sec2))
            print('There are '+ str(len(period_others))+' values of other seconds')
            print('We select '+ str(seconds_chosen))
            return seconds_chosen
        ############################################################

        # Periods for data from welas
        welas_per1 = welas.loc['2019-09-03 10:43:47':'2019-09-04 09:30:47']  # second 47
        welas_per2 = welas.loc['2019-09-05 10:16:06':'2019-09-05 11:47:06']  # second 5
        welas_per3 = welas.loc['2019-09-05 11:58:25':'2019-09-05 12:26:25']  # second 25
        welas_per4 = welas.loc['2019-09-05 12:31:17':'2019-09-07 09:49:16']  # second 16
        welas_per5 = welas.loc['2019-09-07 10:48:13':'2019-09-12 10:46:12']  # second 12
        welas_per6 = welas.loc['2019-09-12 10:51:20':'2019-09-16 10:40:20']  # second 20
        welas_per7 = welas.loc['2019-09-16 10:45:08':'2019-09-18 09:33:08']  # second 8
        welas_per8 = welas.loc['2019-09-18 09:35:02':'2019-09-18 10:34:02']  # second 2
        welas_per9 = welas.loc['2019-09-18 10:39:46':'2019-09-22 11:37:46']  # second 46
        welas_per10 = welas.loc['2019-09-22 11:41:31':'2019-09-23 08:53:31']  # second 30
        welas_per11 = welas.loc['2019-09-23 08:53:39':'2019-09-23 08:57:39']  # second 39
        welas_per12 = welas.loc['2019-09-23 16:37:08':'2019-09-25 07:56:08']  # second 8
        welas_per13 = welas.loc['2019-09-25 07:58:45':'2019-09-25 09:53:44']  # second 44
        welas_per14 = welas.loc['2019-09-25 10:16:33':'2019-10-01 08:13:32']  # second 32

        welas_periods=[welas_per1,welas_per2,welas_per3,welas_per4,welas_per5,welas_per6,welas_per7,welas_per8,welas_per9,welas_per10,welas_per11,welas_per12,welas_per13,welas_per14]
        welas_secs=list(range(14))#list with the seconds chosen for each period

        print("Period 1: 2019-09-03 10:43:47':'2019-09-04 09:30:47")
        welas_secs[0]= checks_seconds(welas_per1, 46,47)
        print("Period 2: 2019-09-05 10:16:06':'2019-09-05 11:47:06")
        welas_secs[1]= checks_seconds(welas_per2, 5, 6)
        print("Period 3: 2019-09-05 11:58:25':'2019-09-05 12:26:25")
        welas_secs[2]= checks_seconds(welas_per3, 24,25)
        print("Period 4: 2019-09-05 12:31:17':'2019-09-07 09:49:16")
        welas_secs[3]= checks_seconds(welas_per4, 16,17)
        print("Period 5: 2019-09-07 10:48:13':'2019-09-12 10:46:12")
        welas_secs[4]= checks_seconds(welas_per5, 12, 13)
        print("Period 6: 2019-09-12 10:51:20':'2019-09-16 10:40:20")
        welas_secs[5]= checks_seconds(welas_per6, 19,20)
        print("Period 7: 2019-09-16 10:45:08':'2019-09-18 09:33:08")
        welas_secs[6]= checks_seconds(welas_per7,7,8)
        print("Period 8: 2019-09-18 09:35:02':'2019-09-18 10:34:02")
        welas_secs[7]= checks_seconds(welas_per8, 1, 2)
        print("Period 9: 2019-09-18 10:39:46':'2019-09-22 11:37:46")
        welas_secs[8]= checks_seconds(welas_per9, 45,46)
        print("Period 10: 2019-09-22 11:41:31':'2019-09-23 08:53:31")
        welas_secs[9]= checks_seconds(welas_per10, 30,31)
        print("Period 11: 2019-09-23 08:53:39':'2019-09-23 08:57:39") #This file will be skipped later
        welas_secs[10]= checks_seconds(welas_per11, 38,39)
        print("Period 12: 2019-09-23 16:37:08':'2019-09-25 07:56:08")
        welas_secs[11]= checks_seconds(welas_per12, 7,8)
        print("Period 13: 2019-09-25 07:58:45':'2019-09-25 09:53:44")
        welas_secs[12]= checks_seconds(welas_per13, 44,45)
        print("Period 14: 2019-09-25 10:16:33':'2019-10-01 08:13:32")
        welas_secs[13]= checks_seconds(welas_per14, 32,33)

        def adjust_secondstimestamp(n_period, fidas1_up, sec_chosen):
            # n_period= number of the period. There are 14
            # sec_chosen= second most common in that period
            # Change the values of the seconds that differ from the most common value (sec_chosen)
            fidas1_up.index = fidas1_up.index.map(lambda x: x.replace(second=sec_chosen))
            # Check there is not repeated timestamps
            if len(fidas1_up.loc[fidas1_up.index.duplicated(keep=False)]) == 0:
                print("There are not repeated timestamps")
            else:
                print("There are " + str(
                    len(fidas1_up.loc[fidas1_up.index.duplicated(keep=False)])) + " repeated timestamps")
            print(fidas1_up.loc[fidas1_up.index.duplicated(keep=False)])
            # Filling the gaps with NaN
            fidas1_up = fidas1_up.reindex(pd.date_range(start=fidas1_up.index[0], end=fidas1_up.index[-1], freq='60s'))

            return fidas1_up

        welas_lev1=list(range(14))
        n_period = list(range(0, 14))
        for idx, sec_chosen in enumerate(welas_secs):
            welas_lev1[idx]=adjust_secondstimestamp(n_period[idx],welas_periods[idx], sec_chosen)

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


        def open_all_files_fidas1_upper():
            """We create a function to read each psd_ .nc netcdf file level 1a and gather all together in an array of arrays"""

            # We specify the path where we have the netcdf file we want to open
            # List of psd_upper files
            name_files_psd_upper = []
            for name in glob.glob(
                    '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1a/fidas1_upper/psd_u*.nc'):
                name_files_psd_upper.append(name)

            # List of op_par_upper files
            name_files_op_upper = []
            for name in glob.glob(
                    '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1a/fidas1_upper/[o]*.nc'):
                name_files_op_upper.append(name)

            # Sort names alphabetically
            name_files_psd_upper = sorted(name_files_psd_upper)
            name_files_op_upper = sorted(name_files_op_upper)

            psd_upper_dataframes = list(range(len(name_files_psd_upper)))
            for idx, i in enumerate(name_files_psd_upper):
                path = i  # Path where it is the file
                psd_dataframe, diameters = self.open_psd_netcdf(path)
                psd_dataframe = psd_dataframe.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
                psd_upper_dataframes[idx] = psd_dataframe

            return psd_upper_dataframes, name_files_psd_upper, diameters

        #We open all upper fidas data in order to adjust the timestamp
        #psd_upper_dataframes, name_files_psd_upper, diameters=open_all_files_fidas1_upper()

        def first_inspection_for_time_synchro():
            def adjust_minutstimestamp(welas, secs_test1,psd_upper_dataframes):
                #We try several possibilities for adding or resting minutes to the timestamp
                welas_test1=welas.copy()
                welas_test1.index = welas_test1.index + timedelta(seconds=secs_test1)
                welas_test1_avg2min = welas_test1.resample('120s', closed='left', label='right').mean()

                psd_upper_dataframe=psd_upper_dataframes.copy()
                welas_test1_avg2min=welas_test1_avg2min.loc[psd_upper_dataframe.index[0]:psd_upper_dataframe.index[-1]]
                psd_upper_dataframe=psd_upper_dataframe.loc[welas_test1_avg2min.index[0]:(welas_test1_avg2min.index[-1] + timedelta(seconds=psd_upper_dataframe.index[0].second))]
                if welas_test1_avg2min.shape[0]!=psd_upper_dataframe.shape[0]:
                    welas_test1_avg2min=welas_test1_avg2min[:-1]

                model = LinearRegression().fit(np.array(welas_test1_avg2min.Cn).reshape((-1, 1)),
                                               np.array(psd_upper_dataframe.sum(axis=1)))
                intercept = model.intercept_  # intercept
                slope = (model.coef_).item()  # slope
                corr, _ = pearsonr(np.array(welas_test1_avg2min.Cn), np.array(psd_upper_dataframe.sum(axis=1)))
                plt.figure()
                plt.scatter(np.array(welas_test1_avg2min.Cn), np.array(psd_upper_dataframe.sum(axis=1)), marker='.', s=5)
                # plot regression line
                plt.plot(np.array(welas_test1_avg2min.Cn), slope * np.array(welas_test1_avg2min.Cn) + intercept, color='brown', linewidth=2)
                plt.text(np.array(psd_upper_dataframe.sum(axis=1)).min(), np.array(psd_upper_dataframe.sum(axis=1)).max(),
                         'y={:.2f}*x+{:.2f}  R={:.2f}'.format(slope, intercept, corr), color='brown', fontweight='bold',
                         size=25)
                plt.xlabel('Total Cn welas (#cm-3)')
                plt.ylabel('Total Cn upper Fidas (#cm-3)')
                plt.figure()
                plt.plot(welas_test1_avg2min.Cn,label='welas')
                plt.plot(psd_upper_dataframe.sum(axis=1),label='Upper fidas')
                plt.ylabel('Total Cn (#cm-3)')
                plt.legend()
                dateFmt = md.DateFormatter('%d%b')
                xlocator = md.DayLocator(interval=1)
                hours = md.DayLocator(interval=2)  # mark every day at 00min
                plt.grid(b=True, which='major', color='k', linestyle='-')
                plt.grid(b=True, which='minor', color='grey', linestyle='--')
                plt.gca().set_xlim(welas_test1_avg2min.index[0], welas_test1_avg2min.index[len(welas_test1_avg2min.index) - 1])
                plt.gca().xaxis.set_major_formatter(dateFmt)
                plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
                plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
                return corr

            adjust_minutstimestamp(welas_lev1[0], -360, psd_upper_dataframes[0]) #cor=0.93
            adjust_minutstimestamp(welas_lev1[0], -300, psd_upper_dataframes[0]) #Better choice cor=0.97
            adjust_minutstimestamp(welas_lev1[0], -240, psd_upper_dataframes[0]) #cor=0.87

            adjust_minutstimestamp(welas_lev1[1], -420, psd_upper_dataframes[1]) #cor=0.21
            adjust_minutstimestamp(welas_lev1[1], -360, psd_upper_dataframes[1]) #Better choice cor=0.4
            adjust_minutstimestamp(welas_lev1[1], -300, psd_upper_dataframes[1]) #cor=0.24
            adjust_minutstimestamp(welas_lev1[1], -240, psd_upper_dataframes[1]) #cor=0.039

            adjust_minutstimestamp(welas_lev1[2], -420, psd_upper_dataframes[1]) #cor=0.11
            adjust_minutstimestamp(welas_lev1[2], -360, psd_upper_dataframes[1]) #Better choice cor=0.92
            adjust_minutstimestamp(welas_lev1[2], -300, psd_upper_dataframes[1]) #cor=0.81
            adjust_minutstimestamp(welas_lev1[2], -240, psd_upper_dataframes[1]) #cor=0.1

            adjust_minutstimestamp(welas_lev1[3], -420, psd_upper_dataframes[1]) #cor=0.91
            adjust_minutstimestamp(welas_lev1[3], -360, psd_upper_dataframes[1]) #Better choice cor=0.98
            adjust_minutstimestamp(welas_lev1[3], -300, psd_upper_dataframes[1]) #cor=0.97
            adjust_minutstimestamp(welas_lev1[3], -240, psd_upper_dataframes[1]) #cor=0.87

            adjust_minutstimestamp(welas_lev1[4], -480, psd_upper_dataframes[2]) #cor=0.94
            adjust_minutstimestamp(welas_lev1[4], -420, psd_upper_dataframes[2]) #Better choice cor=0.97
            adjust_minutstimestamp(welas_lev1[4], -360, psd_upper_dataframes[2]) #cor=0.91
            adjust_minutstimestamp(welas_lev1[4], -300, psd_upper_dataframes[2]) #cor=0.83
            adjust_minutstimestamp(welas_lev1[4], -240, psd_upper_dataframes[2]) #cor=0.82

            adjust_minutstimestamp(welas_lev1[4], -480, psd_upper_dataframes[3]) #cor=0.96
            adjust_minutstimestamp(welas_lev1[4], -420, psd_upper_dataframes[3]) # Better choice cor=0.98
            adjust_minutstimestamp(welas_lev1[4], -360, psd_upper_dataframes[3]) #cor=0.91
            adjust_minutstimestamp(welas_lev1[4], -300, psd_upper_dataframes[3]) #cor=0.89
            adjust_minutstimestamp(welas_lev1[4], -240, psd_upper_dataframes[3]) #cor=0.87

            adjust_minutstimestamp(welas_lev1[5], -480, psd_upper_dataframes[4]) #cor=0.89
            adjust_minutstimestamp(welas_lev1[5], -420, psd_upper_dataframes[4]) # Better choice cor=0.96
            adjust_minutstimestamp(welas_lev1[5], -360, psd_upper_dataframes[4]) #cor=0.92
            adjust_minutstimestamp(welas_lev1[5], -300, psd_upper_dataframes[4]) #cor=0.80
            adjust_minutstimestamp(welas_lev1[5], -240, psd_upper_dataframes[4]) #cor=0.74

            adjust_minutstimestamp(welas_lev1[6], -480, psd_upper_dataframes[5]) #cor=0.98
            adjust_minutstimestamp(welas_lev1[6], -420, psd_upper_dataframes[5]) # Better choice cor=0.9939
            adjust_minutstimestamp(welas_lev1[6], -360, psd_upper_dataframes[5]) #cor=0.9935
            adjust_minutstimestamp(welas_lev1[6], -300, psd_upper_dataframes[5]) #cor=0.9839
            adjust_minutstimestamp(welas_lev1[6], -240, psd_upper_dataframes[5]) #cor=0.9704

            adjust_minutstimestamp(welas_lev1[7], -480, psd_upper_dataframes[6]) #cor=0.37
            adjust_minutstimestamp(welas_lev1[7], -420, psd_upper_dataframes[6]) #cor=0.46
            adjust_minutstimestamp(welas_lev1[7], -360, psd_upper_dataframes[6]) #Better choice cor=0.49
            adjust_minutstimestamp(welas_lev1[7], -300, psd_upper_dataframes[6]) #cor=0.13
            adjust_minutstimestamp(welas_lev1[7], -240, psd_upper_dataframes[6]) #cor=0.032

            adjust_minutstimestamp(welas_lev1[8], -480, psd_upper_dataframes[7]) #cor=0.52
            adjust_minutstimestamp(welas_lev1[8], -420, psd_upper_dataframes[7]) #cor=0.90
            adjust_minutstimestamp(welas_lev1[8], -360, psd_upper_dataframes[7]) #Better choice cor=0.965
            adjust_minutstimestamp(welas_lev1[8], -300, psd_upper_dataframes[7]) #cor=0.50558
            adjust_minutstimestamp(welas_lev1[8], -240, psd_upper_dataframes[7]) #cor=0.44

            adjust_minutstimestamp(welas_lev1[9], -480, psd_upper_dataframes[8]) #cor=0.57
            adjust_minutstimestamp(welas_lev1[9], -420, psd_upper_dataframes[8]) #cor=0.73
            adjust_minutstimestamp(welas_lev1[9], -360, psd_upper_dataframes[8]) #Better choice cor=0.77
            adjust_minutstimestamp(welas_lev1[9], -300, psd_upper_dataframes[8]) #cor=0.638
            adjust_minutstimestamp(welas_lev1[9], -240, psd_upper_dataframes[8]) #cor=0.509

            #We skip this file because it only contains 5 values and correlation is very low
            adjust_minutstimestamp(welas_lev1[10], -480, psd_upper_dataframes[8]) #!!!!
            adjust_minutstimestamp(welas_lev1[10], -420, psd_upper_dataframes[8]) #!!!!!
            adjust_minutstimestamp(welas_lev1[10], -360, psd_upper_dataframes[8]) #!!!!!
            adjust_minutstimestamp(welas_lev1[10], -300, psd_upper_dataframes[8]) #!!!!
            adjust_minutstimestamp(welas_lev1[10], -240, psd_upper_dataframes[8]) #!!!!

            adjust_minutstimestamp(welas_lev1[11], -480, psd_upper_dataframes[8]) #cor=0.23
            adjust_minutstimestamp(welas_lev1[11], -420, psd_upper_dataframes[8]) #Better choice cor=0.37
            adjust_minutstimestamp(welas_lev1[11], -360, psd_upper_dataframes[8]) #cor=0.278
            adjust_minutstimestamp(welas_lev1[11], -300, psd_upper_dataframes[8]) #cor=0.118
            adjust_minutstimestamp(welas_lev1[11], -240, psd_upper_dataframes[8]) #cor=0.109

            adjust_minutstimestamp(welas_lev1[12], -480, psd_upper_dataframes[9]) #cor=0.635
            adjust_minutstimestamp(welas_lev1[12], -420, psd_upper_dataframes[9]) #cor=0.768
            adjust_minutstimestamp(welas_lev1[12], -360, psd_upper_dataframes[9]) #cor=0.828
            adjust_minutstimestamp(welas_lev1[12], -300, psd_upper_dataframes[9]) #cor=0.873
            adjust_minutstimestamp(welas_lev1[12], -240, psd_upper_dataframes[9]) #Better choice cor=0.89696
            adjust_minutstimestamp(welas_lev1[12], -180, psd_upper_dataframes[9]) #cor=0.886
            adjust_minutstimestamp(welas_lev1[12], -120, psd_upper_dataframes[9]) #cor=0.745


            adjust_minutstimestamp(welas_lev1[13], -480, psd_upper_dataframes[10]) #cor=0.792
            adjust_minutstimestamp(welas_lev1[13], -420, psd_upper_dataframes[10]) #cor=0.969
            adjust_minutstimestamp(welas_lev1[13], -360, psd_upper_dataframes[10]) #Better choice cor=0.973
            adjust_minutstimestamp(welas_lev1[13], -300, psd_upper_dataframes[10]) #cor=0.778
            adjust_minutstimestamp(welas_lev1[13], -240, psd_upper_dataframes[10]) #cor=0.684

            adjust_minutstimestamp(welas_lev1[13], -480, psd_upper_dataframes[11]) #cor=0.892
            adjust_minutstimestamp(welas_lev1[13], -420, psd_upper_dataframes[11]) #cor=0.972
            adjust_minutstimestamp(welas_lev1[13], -360, psd_upper_dataframes[11]) #Better choice cor=0.988
            adjust_minutstimestamp(welas_lev1[13], -300, psd_upper_dataframes[11]) #cor=0.929
            adjust_minutstimestamp(welas_lev1[13], -240, psd_upper_dataframes[11]) #cor=0.839


        welas_lev1.pop(10) #We delete welas_lev1[10] because there are few values and correlation is low
        welas_lev1_time_synchro=list(range(13))
        n_period = list(range(0, 13))
        for i in n_period:
            if i==1 or i==2 or i==3 or i==8 or i==9 or i==12:
                sec_adjust=-360
            elif i==0:
                sec_adjust=-300
            elif i==4 or i==5 or i==6 or i==7 or i==10:
                sec_adjust=-420
            elif i == 11:
                sec_adjust = -240
            welas_lev1_time_synchro[i] = welas_lev1[i].copy()
            welas_lev1_time_synchro[i].index= welas_lev1_time_synchro[i].index + timedelta(seconds=sec_adjust)

        def plots_timeseries():
            plt.figure()
            for i in welas_lev1_time_synchro:
                plt.plot(i.Cn)
            plt.ylabel(' Welas total Cn (# cm⁻³)')
            dateFmt = md.DateFormatter('%d%b')
            xlocator = md.DayLocator(interval=1)
            hours = md.DayLocator(interval=2)  # mark every day at 00min
            plt.grid(b=True, which='major', color='k', linestyle='-')
            plt.grid(b=True, which='minor', color='grey', linestyle='--')
            plt.gca().set_xlim(welas_lev1_time_synchro[0].index[0], welas_lev1_time_synchro[-1].index[-1])
            plt.gca().xaxis.set_major_formatter(dateFmt)
            plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
            plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

            plt.figure()
            for i in welas_lev1_time_synchro:
                plt.plot(i.resample('120s', closed='left', label='right').mean().Cn)
            plt.ylabel(' Welas total Cn (# cm⁻³)')
            dateFmt = md.DateFormatter('%d%b')
            xlocator = md.DayLocator(interval=1)
            hours = md.DayLocator(interval=2)  # mark every day at 00min
            plt.grid(b=True, which='major', color='k', linestyle='-')
            plt.grid(b=True, which='minor', color='grey', linestyle='--')
            plt.gca().set_xlim(welas_lev1_time_synchro[0].index[0], welas_lev1_time_synchro[-1].index[-1])
            plt.gca().xaxis.set_major_formatter(dateFmt)
            plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
            plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

            plt.figure()
            for i in psd_upper_dataframes:
                plt.plot(i.sum(axis=1))
            plt.ylabel(' Upper fidas total Cn (# cm⁻³)')
            dateFmt = md.DateFormatter('%d%b')
            xlocator = md.DayLocator(interval=1)
            hours = md.DayLocator(interval=2)  # mark every day at 00min
            plt.grid(b=True, which='major', color='k', linestyle='-')
            plt.grid(b=True, which='minor', color='grey', linestyle='--')
            plt.gca().set_xlim(psd_upper_dataframes[0].index[0], psd_upper_dataframes[-1].index[-1])
            plt.gca().xaxis.set_major_formatter(dateFmt)
            plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
            plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

        return welas_lev1_time_synchro,diameters


    def load_oper_par_welas(self):
        """Function to read and process the data contained in FOperating_parametersFIDASup.xlsx"""
        ###Operating parameters from FIDAS 1_UP_ promo data (1 value every 2min, mean 120s)
        oper_par_welas = pd.read_excel('/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/original_files/promo/OperatingParametersWELAS.xlsx', header=3, parse_dates=[['7404  intervals of 1 s date', 'time']])
        oper_par_welas.rename(columns={'7404  intervals of 1 s date_time': 'Date'}, inplace=True)  #change the name of the columns
        oper_par_welas = oper_par_welas.drop(oper_par_welas.columns[1:3], axis=1) #Delete the 2nd and 3rd columns
        oper_par_welas.set_index('Date', inplace=True)  # set column 'date' to index


        ###############Checks for choosing a second or the next one in the periods of the data################
        def checks_seconds(welas,sec1,sec2):
            mask_1 = (welas.index.second == sec1) #Checking first second
            period_second1=welas[mask_1]  #len(period_23)=1331
            mask_2 = (welas.index.second == sec2) #Checking second second
            period_second2=welas[mask_2]  #len(period_24)=1494
            max_len=max(len(period_second1),len(period_second2))
            if max_len==len(period_second1):
                seconds_chosen=sec1
            else:
                seconds_chosen=sec2
            #other seconds
            mask_others = (welas.index.second != sec1) & (welas.index.second != sec2)
            period_others=welas[mask_others] #len(period_dif)=23
            print('There are '+ str(len(period_second1))+' values of second '+str(sec1))
            print('There are '+ str(len(period_second2))+' values of second '+str(sec2))
            print('There are '+ str(len(period_others))+' values of other seconds')
            print('We select '+ str(seconds_chosen))
            return seconds_chosen
        ############################################################

        # Periods for data from welas
        oper_par_welas_per1 = oper_par_welas.loc['2019-09-03 10:44:47':'2019-09-04 09:31:47']  # second 47
        oper_par_welas_per2 = oper_par_welas.loc['2019-09-05 10:17:06':'2019-09-05 11:48:06']  # second 5
        oper_par_welas_per3 = oper_par_welas.loc['2019-09-05 11:59:25':'2019-09-05 12:27:25']  # second 25
        oper_par_welas_per4 = oper_par_welas.loc['2019-09-05 12:32:17':'2019-09-07 09:50:16']  # second 16
        oper_par_welas_per5 = oper_par_welas.loc['2019-09-07 10:49:13':'2019-09-12 10:47:12']  # second 12
        oper_par_welas_per6 = oper_par_welas.loc['2019-09-12 10:52:20':'2019-09-16 10:41:20']  # second 20
        oper_par_welas_per7 = oper_par_welas.loc['2019-09-16 10:46:08':'2019-09-18 09:34:08']  # second 8
        oper_par_welas_per8 = oper_par_welas.loc['2019-09-18 09:36:02':'2019-09-18 10:35:02']  # second 2
        oper_par_welas_per9 = oper_par_welas.loc['2019-09-18 10:40:46':'2019-09-22 11:38:46']  # second 46
        oper_par_welas_per10 = oper_par_welas.loc['2019-09-22 11:42:31':'2019-09-23 08:54:31']  # second 30
        oper_par_welas_per11 = oper_par_welas.loc['2019-09-23 08:56:39':'2019-09-23 08:58:39']  # second 39
        oper_par_welas_per12 = oper_par_welas.loc['2019-09-23 16:38:08':'2019-09-25 07:57:08']  # second 8
        oper_par_welas_per13 = oper_par_welas.loc['2019-09-25 07:59:45':'2019-09-25 09:54:44']  # second 44
        oper_par_welas_per14 = oper_par_welas.loc['2019-09-25 10:17:33':'2019-10-01 08:14:32']  # second 32

        oper_par_welas_periods=[oper_par_welas_per1,oper_par_welas_per2,oper_par_welas_per3,oper_par_welas_per4,oper_par_welas_per5,oper_par_welas_per6,oper_par_welas_per7,oper_par_welas_per8,oper_par_welas_per9,oper_par_welas_per10,oper_par_welas_per11,oper_par_welas_per12,oper_par_welas_per13,oper_par_welas_per14]
        oper_par_welas_secs=list(range(14))#list with the seconds chosen for each period

        print("Period 1: 2019-09-03 10:43:47':'2019-09-04 09:30:47")
        oper_par_welas_secs[0]= checks_seconds(oper_par_welas_per1, 46,47)
        print("Period 2: 2019-09-05 10:16:06':'2019-09-05 11:47:06")
        oper_par_welas_secs[1]= checks_seconds(oper_par_welas_per2, 5, 6)
        print("Period 3: 2019-09-05 11:58:25':'2019-09-05 12:26:25")
        oper_par_welas_secs[2]= checks_seconds(oper_par_welas_per3, 24,25)
        print("Period 4: 2019-09-05 12:31:17':'2019-09-07 09:49:16")
        oper_par_welas_secs[3]= checks_seconds(oper_par_welas_per4, 16,17)
        print("Period 5: 2019-09-07 10:48:13':'2019-09-12 10:46:12")
        oper_par_welas_secs[4]= checks_seconds(oper_par_welas_per5, 12, 13)
        print("Period 6: 2019-09-12 10:51:20':'2019-09-16 10:40:20")
        oper_par_welas_secs[5]= checks_seconds(oper_par_welas_per6, 19,20)
        print("Period 7: 2019-09-16 10:45:08':'2019-09-18 09:33:08")
        oper_par_welas_secs[6]= checks_seconds(oper_par_welas_per7,7,8)
        print("Period 8: 2019-09-18 09:35:02':'2019-09-18 10:34:02")
        oper_par_welas_secs[7]= checks_seconds(oper_par_welas_per8, 1, 2)
        print("Period 9: 2019-09-18 10:39:46':'2019-09-22 11:37:46")
        oper_par_welas_secs[8]= checks_seconds(oper_par_welas_per9, 45,46)
        print("Period 10: 2019-09-22 11:41:31':'2019-09-23 08:53:31")
        oper_par_welas_secs[9]= checks_seconds(oper_par_welas_per10, 30,31)
        print("Period 11: 2019-09-23 08:55:39':'2019-09-23 08:57:39") #This file will be skipped later
        oper_par_welas_secs[10]= checks_seconds(oper_par_welas_per11, 38,39)
        print("Period 12: 2019-09-23 16:37:08':'2019-09-25 07:56:08")
        oper_par_welas_secs[11]= checks_seconds(oper_par_welas_per12, 7,8)
        print("Period 13: 2019-09-25 07:58:45':'2019-09-25 09:53:44")
        oper_par_welas_secs[12]= checks_seconds(oper_par_welas_per13, 44,45)
        print("Period 14: 2019-09-25 10:16:33':'2019-10-01 08:13:32")
        oper_par_welas_secs[13]= checks_seconds(oper_par_welas_per14, 32,33)


        def adjust_secondstimestamp(n_period, fidas1_up, sec_chosen):
            # n_period= number of the period. There are 14
            # sec_chosen= second most common in that period
            # Change the values of the seconds that differ from the most common value (sec_chosen)
            fidas1_up.index = fidas1_up.index.map(lambda x: x.replace(second=sec_chosen))
            # Check there is not repeated timestamps
            if len(fidas1_up.loc[fidas1_up.index.duplicated(keep=False)]) == 0:
                print("There are not repeated timestamps")
            else:
                print("There are " + str(
                    len(fidas1_up.loc[fidas1_up.index.duplicated(keep=False)])) + " repeated timestamps")
            print(fidas1_up.loc[fidas1_up.index.duplicated(keep=False)])
            # Filling the gaps with NaN
            fidas1_up = fidas1_up.reindex(pd.date_range(start=fidas1_up.index[0], end=fidas1_up.index[-1], freq='60s'))

            return fidas1_up

        oper_par_welas_lev1=list(range(14))
        n_period = list(range(0, 14))
        for idx, sec_chosen in enumerate(oper_par_welas_secs):
            oper_par_welas_lev1[idx]=adjust_secondstimestamp(n_period[idx],oper_par_welas_periods[idx], sec_chosen)


        oper_par_welas_lev1.pop(10) #We delete welas_lev1[10] because there are few values and correlation is low
        oper_par_welas_lev1_time_synchro=list(range(13))
        n_period = list(range(0, 13))
        for i in n_period:
            if i==1 or i==2 or i==3 or i==8 or i==9 or i==12:
                sec_adjust=-360
            elif i==0:
                sec_adjust=-300
            elif i==4 or i==5 or i==6 or i==7 or i==10:
                sec_adjust=-420
            elif i == 11:
                sec_adjust = -240
            oper_par_welas_lev1_time_synchro[i] = oper_par_welas_lev1[i].copy()
            # the timestamp of the operating parameters data corresponds to the end of the 1min average interval
            # whereas the timestamp of the original file of psd corresponds to the beginning of the 1min average interval
            #We substract 60s to compensate it
            oper_par_welas_lev1_time_synchro[i].index= oper_par_welas_lev1_time_synchro[i].index + timedelta(seconds=-60)
            oper_par_welas_lev1_time_synchro[i].index= oper_par_welas_lev1_time_synchro[i].index + timedelta(seconds=sec_adjust)
        return oper_par_welas_lev1_time_synchro


    def retrieve_welas_level1adata(self):
        """ This function calls the functions defined above, assign values to the netcdf variables and creating netcdf files """

        welas_lev1_time_synchro,diameters= self.load_welas_32_def()
        oper_par_welas_lev1_time_synchro = self.load_oper_par_welas()
        self.diam_min =(diameters.iloc[0, ]).to_numpy()
        self.diam_mean = (diameters.iloc[1, ]).to_numpy()
        self.diam_max =(diameters.iloc[2, ]).to_numpy()
        Number_netcdf_files= 13  #We have 13 subperiods of data for welas

        '''
        The initial timestamps of the netcdf files are:
        '03092019_103847', '05092019_101105', '05092019_115325', '05092019_122616', '07092019_104212',
        '12092019_104520', '16092019_103908', '18092019_092902', '18091019_103446', '22092019_113630',
                      '23092019_163108', '25092019_075544','25092019_101132']
        '''

        # we fill psd_up values from those of the dataframe welas_lev1_time_synchro
        # we fill pvel_up, puperf_up, tled_up and flor_up values from those of the dataframe oper_par_welas_lev1_time_synchro
        for counter in range(Number_netcdf_files):

            psd_wel = (welas_lev1_time_synchro[counter].iloc[:,0:-1]).to_numpy()
            pvel_wel = (oper_par_welas_lev1_time_synchro[counter].iloc[:,1]).to_numpy()
            puperf_wel = (oper_par_welas_lev1_time_synchro[counter].iloc[:,2]).to_numpy()
            flor_wel = (oper_par_welas_lev1_time_synchro[counter].iloc[:,4]).to_numpy()
            time_vector=[(welas_lev1_time_synchro[counter].index[idx+1]-welas_lev1_time_synchro[counter].index[0]).total_seconds() for idx in range(len(welas_lev1_time_synchro[counter].index)-1)]
            time_vector.insert(0,0)
            self.time = time_vector
            self.initial_datetime = welas_lev1_time_synchro[counter].index[0]

            print("Setting variables ...")
            #We put a mask to differentiate nan values
            self.timesteps = len(self.time) #number of timesteps
            self.nb_size_intervals = psd_wel.shape[1]
            self.psd_welas = np.ma.masked_where(np.isnan(psd_wel), psd_wel)
            self.pvel_welas = np.ma.masked_where(np.isnan(pvel_wel), pvel_wel)
            self.puperf_welas = np.ma.masked_where(np.isnan(puperf_wel), puperf_wel)
            self.flor_welas = np.ma.masked_where(np.isnan(flor_wel), flor_wel)
            print(self.psd_welas.shape)
            self.write_netcdf()



if __name__ == "__main__":
    x = welas_level1a()
    x.retrieve_welas_level1adata()

