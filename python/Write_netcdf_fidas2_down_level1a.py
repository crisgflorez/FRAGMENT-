#!/usr/bin/env python
##Program to write psd_up and op_par_down netcdf files from two excels
# (FIDASdown_32_Default and Operating_parametersFIDASdown) extracted by PDAnalyzer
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


#We create ?? different netcdf files from fidas2_down data
#In each file the timestamp changes. Sometimes the data were recorded in odd minutes and sometimes in even minutes.
#The second of recording also varies
#In addition, I have applied time synchronization correction to the data based on the table in FIDASdown.docx
#Our data have a time frequency of 2min. Each value is the mean of the previous 120 seconds

class fidas2_down_level1a(object):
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
        self.psd_lower = None
        self.diam_min = None
        self.diam_mean = None
        self.diam_max = None
        self.pvel_lower = None
        self.puperf_lower = None
        self.tled_lower = None
        self.flor_lower = None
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
            'psd_lower': {
                'dims': ('time', 'nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'cm-3',
                    'height_above_ground_level': self.height,
                    'instrument': 'fine dust measurement device Fidas® 200 S',
                    'long_name': "2-minute average particle size distribution of number concentration",
                },
                'val': self.psd_lower,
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
            'pvel_lower': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'ms-1',
                    'height_above_ground_level': self.height,
                    'instrument': 'fine dust measurement device Fidas® 200 S',
                    'long_name': "instantaneous particle velocity",
                },
                'val': self.pvel_lower,
            },
            'puperf_lower': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': '%',
                    'height_above_ground_level': self.height,
                    'instrument': 'fine dust measurement device Fidas® 200 S',
                    'long_name': "instantaneous suction pump performance",
                },
                'val': self.puperf_lower,
            },
            'tled_lower': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'degrees_celsius',
                    'height_above_ground_level': self.height,
                    'instrument': 'fine dust measurement device Fidas® 200 S',
                    'long_name': "instantaneous led temperature",
                },
                'val': self.tled_lower,
            },
            'flor_lower': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'lmin-1',
                    'height_above_ground_level': 'self.height',
                    'instrument': 'fine dust measurement device Fidas® 200 S',
                    'long_name': "instantaneous flow rate",
                },
                'val': self.flor_lower,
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
        #ncvar is defined inside the function write_netcdf example: psd_up
        #outdir is defined inside the function write_netcdf
        #counter is defined insider the function retrieve... is the number of the iteration for creating each netcdf of each subperiod

        """ Write NetCDF4 zipped files according to standards """
        print('estoy en write_subperiod_var')
        print(counter)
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
            elif counter == 0 or counter == 1:
                self.height = "1.69 m"
                nc_vars[var]['attrs']['height_above_ground_level'] = self.height
            else:
                self.height = "1.83 m"
                nc_vars[var]['attrs']['height_above_ground_level'] = self.height

        if (ncvar == 'psd_lower'):
            # output file name
            fname = os.path.join(outdir, "%s_%s.nc" % (ncvar,self.initial_datetime.strftime('%Y%m%d_%H%M%S')))
        elif (ncvar == 'pvel_lower'):
            fname = os.path.join(outdir, "op_par_lower_%s.nc" % (self.initial_datetime.strftime('%Y%m%d_%H%M%S')))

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

        if (ncvar == 'psd_lower'): #this is to save psd_up, diam_min, diam_mean and diam_max in the same file
            psd_vars = list(nc_vars.keys())[0:4]
            for var_psd in psd_vars:
                if var_psd != 'psd_down':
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


        elif (ncvar == 'pvel_lower'): #this is to save all the operating parameters in the same file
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
            if (ncvar == 'diam_min' or ncvar == 'diam_mean' or ncvar == 'diam_max' or ncvar == 'puperf_lower' or ncvar == 'tled_lower' or ncvar == 'flor_lower'):
                continue
            #ncvar are declared in _nc_vars
            self.retrieve_stations(ncvar,st_file=self.st_file)
            self.write_subperiod_var(ncvar, outdir, counter)


    def load_fidasdown_32_def(self):
        """Function to read and process the data contained in FIDASdown_32_Default.xlsx"""
        ###FIDAS 2_DOWN_ promo data (1 value every 2min, mean 120s)
        #First I extract the intervals of the size distribution
        fidas2_down = pd.read_excel('/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/original_files/fidas2_down/FIDASdown_32_Default.xlsx', header=0, skiprows=[1,2,3], parse_dates=[['date (begin of interval)','time (begin of interval)']])
        diameters =fidas2_down.iloc[0:3,5:83]
        del fidas2_down
        diameters.index = ['d_min', 'd_cent', 'd_max']
        diameters.columns = [('Int_'+ str(i)) for i in range(78)]

        fidas2_down= pd.read_excel('/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/original_files/fidas2_down/FIDASdown_32_Default.xlsx', header=0, skiprows=[1,2,3,4,5,6,7], parse_dates=[['date (begin of interval)','time (begin of interval)']])
        #~/Documents/Cristina/M_HAMID/Data_fidas_extracted_pdanalyzer/FIDAS_DOWN/FIDAS_DOWN/FIDASdown_32_Default.xlsx
        #/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/FIDAS2_DOWN/FIDASdown_32_Default.xlsx
        fidas2_down.rename(columns={'date (begin of interval)_time (begin of interval)': 'Date'}, inplace=True)  # change the name of the columns
        fidas2_down = fidas2_down.drop(fidas2_down.columns[3:5], axis=1) #Delete the 3rd and 4th columns
        fidas2_down = fidas2_down.drop(fidas2_down.columns[81:165], axis=1) #Delete last columns containing accumulated sum of psd
        fidas2_down.set_index('Date', inplace=True)  # set column 'date' to index
        fidas2_down.columns.values[2:80]=list(diameters.columns)
        #fidas2_down['Cn'] = fidas2_down.iloc[:,2:80].sum(axis=1)


        ###############Checks for choosing a second or the next one in the periods of the data################
        def checks_seconds(fidas2_down,sec1,sec2):
            mask_1 = (fidas2_down.index.second == sec1) #Checking first second
            period_second1=fidas2_down[mask_1]  #len(period_23)=1331
            mask_2 = (fidas2_down.index.second == sec2) #Checking second second
            period_second2=fidas2_down[mask_2]  #len(period_24)=1494
            max_len=max(len(period_second1),len(period_second2))
            if max_len==len(period_second1):
                seconds_chosen=sec1
            else:
                seconds_chosen=sec2
            #other seconds
            mask_others = (fidas2_down.index.second != sec1) & (fidas2_down.index.second != sec2)
            period_others=fidas2_down[mask_others] #len(period_dif)=23
            print('There are '+ str(len(period_second1))+' values of second '+str(sec1))
            print('There are '+ str(len(period_second2))+' values of second '+str(sec2))
            print('There are '+ str(len(period_others))+' values of other seconds')
            print('We select '+ str(seconds_chosen))
            min_dif=period_others.index.minute #checking the minutes of the strange seconds
            if (fidas2_down.index.minute[0]%2 !=0):
                m="odd"
                print("Period with odd(impar) minutes")
                mask_stmin= (fidas2_down.index.minute%2 ==0)
                #mask_stmin= (fidas2_down.index.second != sec1) & (fidas2_down.index.second != sec2) & (fidas2_down.index.minute%2 ==0)
                min_even = fidas2_down[mask_stmin]# even=par --> num%2 == 0    odd=impar --> num%2 != 0
                if (len(min_even) !=0):
                    print('Take care there are ' +str(len(min_even))+ ' even minutes in this period')
                    print(min_even)
            else:
                m="even"
                print("Period with even(par) minutes")
                mask_stmin = (fidas2_down.index.minute % 2 != 0)
                #mask_stmin = (fidas2_down.index.second != sec1) & (fidas2_down.index.second != sec2) & (fidas2_down.index.minute%2 !=0)
                min_odd = fidas2_down[mask_stmin]# even=par --> num%2 == 0    odd=impar --> num%2 != 0
                odd = np.where(min_dif % 2 != 0)  # even=par --> num%2 == 0    odd=impar --> num%2 != 0
                if (len(min_odd) !=0):
                    print('Take care there are ' +str(len(min_odd))+ ' odd minutes in this period')
                    print(min_odd)

            return seconds_chosen, mask_stmin
        ############################################################

        # Periods for data from fidas2_down
        fidas2_down_per1 = fidas2_down.loc['2019-09-03 10:50:09':'2019-09-07 09:46:10']  # second 10, even min
        fidas2_down_per2 = fidas2_down.loc['2019-09-07 10:47:45':'2019-09-12 10:35:46']  # second 46, odd min
        fidas2_down_per3 = fidas2_down.loc['2019-09-12 10:51:21':'2019-09-16 10:33:20']  # second 20, odd min
        fidas2_down_per4 = fidas2_down.loc['2019-09-16 10:44:52':'2019-09-18 09:24:52']  # second 52, even min
        fidas2_down_per5 = fidas2_down.loc['2019-09-18 09:34:40':'2019-09-18 10:26:41']  # second 40, even min
        fidas2_down_per6 = fidas2_down.loc['2019-09-18 10:39:17':'2019-09-22 11:27:18']  # second 18, odd min
        fidas2_down_per7 = fidas2_down.loc['2019-09-22 11:41:21':'2019-09-25 07:49:21']  # second 21, odd min
        fidas2_down_per8 = fidas2_down.loc['2019-09-25 07:56:29':'2019-09-25 09:46:29']  # second 29, even min
        fidas2_down_per9 = fidas2_down.loc['2019-09-25 10:17:29':'2019-09-29 09:53:29']  # second 29, odd min
        fidas2_down_per10 = fidas2_down.loc['2019-09-29 10:07:18':'2019-10-01 08:17:17']  # second 17, odd min

        ###In period 4 '2019-09-16 10:44:52':'2019-09-18 09:24:52' it happenned something strange with the clock
        ###For this reason I remove some values where the timestamp was not constant (120 s aprox)
        indexes = fidas2_down_per4['2019-09-17 07:56:32':'2019-09-17 07:56:54']+fidas2_down_per4['2019-09-17 08:50:49':'2019-09-17 08:50:57']+fidas2_down_per4['2019-09-17 09:09:38':'2019-09-17 09:10:52']+fidas2_down_per4['2019-09-17 09:24:39':'2019-09-17 09:24:52']+fidas2_down_per4['2019-09-17 09:42:15':'2019-09-17 09:42:52']+fidas2_down_per4['2019-09-17 09:54:34':'2019-09-17 09:54:52']
        fidas2_down_per4.drop(list(indexes.index), axis=0, inplace=True)

        fidas2_down_periods=[fidas2_down_per1,fidas2_down_per2,fidas2_down_per3,fidas2_down_per4,fidas2_down_per5,fidas2_down_per6,fidas2_down_per7,fidas2_down_per8,fidas2_down_per9,fidas2_down_per10]
        fidas2_down_secs=list(range(10)  )#list with the seconds chosen for each period
        fidas2_down_strange_min=list(range(10)) #list with the masks that let us identify the strange minutes



        print("Period 1: '2019-09-03 10:50:09':'2019-09-07 09:46:10'")
        fidas2_down_secs[0],fidas2_down_strange_min[0]= checks_seconds(fidas2_down_per1, 9, 10)
        print("Period 2: '2019-09-07 10:47:45':'2019-09-12 10:35:46'")
        fidas2_down_secs[1],fidas2_down_strange_min[1]= checks_seconds(fidas2_down_per2, 45, 46)
        print("Period 3: '2019-09-12 10:51:21':'2019-09-16 10:33:20'")
        fidas2_down_secs[2],fidas2_down_strange_min[2]= checks_seconds(fidas2_down_per3, 20, 21)
        print("Period 4: '2019-09-16 10:44:52':'2019-09-18 09:24:52'")
        fidas2_down_secs[3],fidas2_down_strange_min[3]= checks_seconds(fidas2_down_per4, 52, 53)
        print("Period 5: '2019-09-18 09:34:40':'2019-09-18 10:26:41'")
        fidas2_down_secs[4],fidas2_down_strange_min[4]= checks_seconds(fidas2_down_per5, 40, 41)
        print("Period 6: '2019-09-18 10:39:17':'2019-09-22 11:27:18'")
        fidas2_down_secs[5],fidas2_down_strange_min[5]= checks_seconds(fidas2_down_per6, 17, 18)
        print("Period 7: '2019-09-22 11:41:21':'2019-09-25 07:49:21'")
        fidas2_down_secs[6],fidas2_down_strange_min[6]= checks_seconds(fidas2_down_per7, 21, 22)
        print("Period 8: '2019-09-25 07:56:29':'2019-09-25 09:46:29'")
        fidas2_down_secs[7],fidas2_down_strange_min[7]= checks_seconds(fidas2_down_per8, 29, 30)
        print("Period 9: '2019-09-25 10:17:29':'2019-09-29 09:53:29'")
        fidas2_down_secs[8],fidas2_down_strange_min[8]= checks_seconds(fidas2_down_per9, 28, 29)
        print("Period 10: '2019-09-29 10:07:18':'2019-10-01 08:17:17'")
        fidas2_down_secs[9],fidas2_down_strange_min[9]= checks_seconds(fidas2_down_per10, 17, 18)


        def adjust_timestamp(n_period,fidas2_down,sec_chosen, strange_min):
            #n_period= number of the period. There are 10
            # strange_min= mask with strange minutes in that period
            # sec_chosen= second most common in that period
            #Change the values of the seconds that differ from the most common value (sec_chosen)
            fidas2_down.index = fidas2_down.index.map(lambda x: x.replace(second=sec_chosen))
            print('hi')
            #We change the values of the minutes that do not follow the regular timestamp
            for counter, value in enumerate(fidas2_down.index):
                if strange_min[counter]==True:
                    new_val=(fidas2_down.index.minute[counter-1])+2
                    if new_val==59: #if new minute is 59 we have to subtract 1h to the hour value in the index
                        hour_new_val=(fidas2_down.index.hour[counter])-1
                        print(counter)
                        print(value)
                        value=value.replace(minute=new_val)
                        value=value.replace(hour=hour_new_val)
                    elif new_val==61: #if new minute is 61 we have to indicate 01 of the following hour
                        new_val=1
                        print(counter)
                        print(value)
                        value=value.replace(minute=new_val)
                    else:
                        value=value.replace(minute=new_val)

                    fidas2_down.index.values[counter] = value
            print('fi')
            #Check there is not repeated timestamps
            if len(fidas2_down.loc[fidas2_down.index.duplicated(keep=False)]) ==0:
                print("There are not repeated timestamps")
            else:
                print("There are "+ str(len(fidas2_down.loc[fidas2_down.index.duplicated(keep=False)]))+" repeated timestamps")
            print(fidas2_down.loc[fidas2_down.index.duplicated(keep=False)])

            # Filling the gaps with NaN
            fidas2_down = fidas2_down.reindex(pd.date_range(start=fidas2_down.index[0], end=fidas2_down.index[-1],freq='120s'))

            ###Now we apply the time corrections for time synchronization with the compact
            if n_period==1:
                fidas2_down_sub1 = fidas2_down.loc['2019-09-03 10:50:10':'2019-09-05 09:58:10']  # Subtract 15s
                fidas2_down_sub1.index = fidas2_down_sub1.index - timedelta(seconds=15)
                # We add two minutes because in the original file the timestamp indicates the time of the beginning of the interval
                # We want to have the end of the interval
                fidas2_down_sub1.index = fidas2_down_sub1.index + timedelta(seconds=120)  # Add 2min= 120s

                fidas2_down_sub2 = fidas2_down.loc['2019-09-05 10:00:10':'2019-09-07 09:46:10']  # Add 5s
                fidas2_down_sub2.index = fidas2_down_sub2.index + timedelta(seconds=5)
                # We add two minutes because in the original file the timestamp indicates the time of the beginning of the interval
                # We want to have the end of the interval
                fidas2_down_sub2.index = fidas2_down_sub2.index + timedelta(seconds=120)  # Add 2min= 120s
                fidas2_down=[fidas2_down_sub1,fidas2_down_sub2]

            elif n_period==2:
                fidas2_down_sub3 = fidas2_down.loc['2019-09-07 10:47:46':'2019-09-08 23:59:46']  # Add 5s
                fidas2_down_sub3.index = fidas2_down_sub3.index + timedelta(seconds=5)
                # We add two minutes because in the original file the timestamp indicates the time of the beginning of the interval
                # We want to have the end of the interval
                fidas2_down_sub3.index = fidas2_down_sub3.index + timedelta(seconds=120)  # Add 2min= 120s

                fidas2_down_sub4 = fidas2_down.loc['2019-09-09 00:01:46':'2019-09-12 10:35:46']  # Add 10s
                fidas2_down_sub4.index = fidas2_down_sub4.index + timedelta(seconds=10)
                # We add two minutes because in the original file the timestamp indicates the time of the beginning of the interval
                # We want to have the end of the interval
                fidas2_down_sub4.index = fidas2_down_sub4.index + timedelta(seconds=120)  # Add 2min= 120s
                fidas2_down=[fidas2_down_sub3,fidas2_down_sub4]

            elif n_period==3:
                fidas2_down_sub5 = fidas2_down.loc['2019-09-12 10:51:20':'2019-09-13 23:59:20']  # Add 10s
                fidas2_down_sub5.index = fidas2_down_sub5.index + timedelta(seconds=10)
                # We add two minutes because in the original file the timestamp indicates the time of the beginning of the interval
                # We want to have the end of the interval
                fidas2_down_sub5.index = fidas2_down_sub5.index + timedelta(seconds=120)  # Add 2min= 120s

                fidas2_down_sub6 = fidas2_down.loc['2019-09-14 00:01:20':'2019-09-16 10:33:20']  # Add 15s
                fidas2_down_sub6.index = fidas2_down_sub6.index + timedelta(seconds=15)
                # We add two minutes because in the original file the timestamp indicates the time of the beginning of the interval
                # We want to have the end of the interval
                fidas2_down_sub6.index = fidas2_down_sub6.index + timedelta(seconds=120)  # Add 2min= 120s
                fidas2_down=[fidas2_down_sub5,fidas2_down_sub6]

            elif n_period==4:
                fidas2_down_sub7 = fidas2_down.loc['2019-09-16 10:44:52':'2019-09-16 23:58:52']  # Add 15s
                fidas2_down_sub7.index = fidas2_down_sub7.index + timedelta(seconds=15)
                # We add two minutes because in the original file the timestamp indicates the time of the beginning of the interval
                # We want to have the end of the interval
                fidas2_down_sub7.index = fidas2_down_sub7.index + timedelta(seconds=120)  # Add 2min= 120s

                fidas2_down_sub8 = fidas2_down.loc['2019-09-17 00:00:52':'2019-09-18 09:24:52']  # Add 20s
                fidas2_down_sub8.index = fidas2_down_sub8.index + timedelta(seconds=20)
                # We add two minutes because in the original file the timestamp indicates the time of the beginning of the interval
                # We want to have the end of the interval
                fidas2_down_sub8.index = fidas2_down_sub8.index + timedelta(seconds=120)  # Add 2min= 120s
                fidas2_down=[fidas2_down_sub7,fidas2_down_sub8]

            elif n_period==7:
                fidas2_down_sub9 = fidas2_down.loc['2019-09-22 11:41:21':'2019-09-22 23:59:21']  # Add 20s
                fidas2_down_sub9.index = fidas2_down_sub9.index + timedelta(seconds=20)
                # We add two minutes because in the original file the timestamp indicates the time of the beginning of the interval
                # We want to have the end of the interval
                fidas2_down_sub9.index = fidas2_down_sub9.index + timedelta(seconds=120)  # Add 2min= 120s

                fidas2_down_sub10 = fidas2_down.loc['2019-09-23 00:01:21':'2019-09-25 07:49:21']  # Add 25s
                fidas2_down_sub10.index = fidas2_down_sub10.index + timedelta(seconds=25)
                # We add two minutes because in the original file the timestamp indicates the time of the beginning of the interval
                # We want to have the end of the interval
                fidas2_down_sub10.index = fidas2_down_sub10.index + timedelta(seconds=120)  # Add 2min= 120s
                fidas2_down=[fidas2_down_sub9,fidas2_down_sub10]

            elif n_period==9:
                fidas2_down_sub11 = fidas2_down.loc['2019-09-25 10:17:29':'2019-09-25 23:59:29']  # Add 25s
                fidas2_down_sub11.index = fidas2_down_sub11.index + timedelta(seconds=25)
                # We add two minutes because in the original file the timestamp indicates the time of the beginning of the interval
                # We want to have the end of the interval
                fidas2_down_sub11.index = fidas2_down_sub11.index + timedelta(seconds=120)  # Add 2min= 120s

                fidas2_down_sub12 = fidas2_down.loc['2019-09-26 00:01:29':'2019-09-28 23:59:29']  # Add 25s
                fidas2_down_sub12.index = fidas2_down_sub12.index + timedelta(seconds=30)
                # We add two minutes because in the original file the timestamp indicates the time of the beginning of the interval
                # We want to have the end of the interval
                fidas2_down_sub12.index = fidas2_down_sub12.index + timedelta(seconds=120)  # Add 2min= 120s

                fidas2_down_sub13 = fidas2_down.loc['2019-09-29 00:01:29':'2019-09-29 09:53:29']  # Add 25s
                fidas2_down_sub13.index = fidas2_down_sub13.index + timedelta(seconds=80)
                # We add two minutes because in the original file the timestamp indicates the time of the beginning of the interval
                # We want to have the end of the interval
                fidas2_down_sub13.index = fidas2_down_sub13.index + timedelta(seconds=120)  # Add 2min= 120s

                fidas2_down=[fidas2_down_sub11,fidas2_down_sub12, fidas2_down_sub13]

            else: #This only happens for n_period=5, n_period=6, n_period=8, n_period=10
                if (n_period==5 or n_period==6):
                    sec_syn=20
                elif (n_period==8):
                    sec_syn=25
                elif (n_period==10):
                    sec_syn=80
                fidas2_down.index = fidas2_down.index + timedelta(seconds=sec_syn)  # Add 20s
                # We add two minutes because in the original file the timestamp indicates the time of the beginning of the interval
                # We want to have the end of the interval
                fidas2_down.index = fidas2_down.index + timedelta(seconds=120)  # Add 2min= 120s

            return fidas2_down


        fidas2_down_lev1=list(range(10))
        n_period = list(range(1, 11))
        for idx, sec_chosen in enumerate(fidas2_down_secs):
            print(idx)
            fidas2_down_lev1[idx]=adjust_timestamp(n_period[idx],fidas2_down_periods[idx], sec_chosen, fidas2_down_strange_min[idx])


        return fidas2_down_lev1,diameters


    def load_oper_par_fidasdown(self):
        """Function to read and process the data contained in FOperating_parametersFIDASup.xlsx"""
        ###Operating parameters from FIDAS 1_UP_ promo data (1 value every 2min, mean 120s)
        oper_par_fidas2_down = pd.read_excel('/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/original_files/fidas2_down/OperatingParameters_FIDASdown.xlsx', parse_dates=[['20374  intervals of 1 s date', 'time']])
        oper_par_fidas2_down.rename(columns={'20374  intervals of 1 s date_time': 'Date'}, inplace=True)  #change the name of the columns
        oper_par_fidas2_down = oper_par_fidas2_down.drop(oper_par_fidas2_down.columns[1:3], axis=1) #Delete the 2nd and 3rd columns
        oper_par_fidas2_down.set_index('Date', inplace=True)  # set column 'date' to index


        ###############Checks for choosing a second or the next one in the periods of the data################
        def checks_seconds(fidas2_down,sec1,sec2):
            mask_1 = (fidas2_down.index.second == sec1) #Checking first second
            period_second1=fidas2_down[mask_1]  #len(period_23)=1331
            mask_2 = (fidas2_down.index.second == sec2) #Checking second second
            period_second2=fidas2_down[mask_2]  #len(period_24)=1494
            max_len=max(len(period_second1),len(period_second2))
            if max_len==len(period_second1):
                seconds_chosen=sec1
            else:
                seconds_chosen=sec2
            #other seconds
            mask_others = (fidas2_down.index.second != sec1) & (fidas2_down.index.second != sec2)
            period_others=fidas2_down[mask_others] #len(period_dif)=23
            print('There are '+ str(len(period_second1))+' values of second '+str(sec1))
            print('There are '+ str(len(period_second2))+' values of second '+str(sec2))
            print('There are '+ str(len(period_others))+' values of other seconds')
            print('We select '+ str(seconds_chosen))
            min_dif=period_others.index.minute #checking the minutes of the strange seconds
            if (fidas2_down.index.minute[0]%2 !=0):
                m="odd"
                print("Period with odd(impar) minutes")
                mask_stmin= (fidas2_down.index.second != sec1) & (fidas2_down.index.second != sec2) & (fidas2_down.index.minute%2 ==0)
                min_even = fidas2_down[mask_stmin]# even=par --> num%2 == 0    odd=impar --> num%2 != 0
                if (len(min_even) !=0):
                    print('Take care there are ' +str(len(min_even))+ ' even minutes in this period')
                    print(min_even)
            else:
                m="even"
                print("Period with even(par) minutes")
                mask_stmin = (fidas2_down.index.second != sec1) & (fidas2_down.index.second != sec2) & (fidas2_down.index.minute%2 !=0)
                min_odd = fidas2_down[mask_stmin]# even=par --> num%2 == 0    odd=impar --> num%2 != 0
                odd = np.where(min_dif % 2 != 0)  # even=par --> num%2 == 0    odd=impar --> num%2 != 0
                if (len(min_odd) !=0):
                    print('Take care there are ' +str(len(min_odd))+ ' odd minutes in this period')
                    print(min_odd)

            return seconds_chosen, mask_stmin
        ############################################################

        # Periods for data from fidas2_down
        oper_par_fidas2_down_per1 = oper_par_fidas2_down.loc['2019-09-03 10:52:10':'2019-09-07 09:48:10']  # second 10, even min
        oper_par_fidas2_down_per2 = oper_par_fidas2_down.loc['2019-09-07 10:49:45':'2019-09-12 10:37:46']  # second 46, odd min
        oper_par_fidas2_down_per3 = oper_par_fidas2_down.loc['2019-09-12 10:53:21':'2019-09-16 10:35:20']  # second 20, odd min
        oper_par_fidas2_down_per4 = oper_par_fidas2_down.loc['2019-09-16 10:46:52':'2019-09-18 09:26:52']  # second 52, even min
        oper_par_fidas2_down_per5 = oper_par_fidas2_down.loc['2019-09-18 09:36:40':'2019-09-18 10:28:41']  # second 40, even min
        oper_par_fidas2_down_per6 = oper_par_fidas2_down.loc['2019-09-18 10:41:17':'2019-09-22 11:29:18']  # second 18, odd min
        oper_par_fidas2_down_per7 = oper_par_fidas2_down.loc['2019-09-22 11:43:21':'2019-09-25 07:51:21']  # second 21, odd min
        oper_par_fidas2_down_per8 = oper_par_fidas2_down.loc['2019-09-25 07:58:29':'2019-09-25 09:48:29']  # second 29, even min
        oper_par_fidas2_down_per9 = oper_par_fidas2_down.loc['2019-09-25 10:19:29':'2019-09-29 09:55:29']  # second 29, odd min
        oper_par_fidas2_down_per10 = oper_par_fidas2_down.loc['2019-09-29 10:09:18':'2019-10-01 08:17:17']  # second 17, odd min

        ###In period 4 '2019-09-16 10:46:52':'2019-09-18 09:26:52' it happenned something strange with the clock
        ###For this reason I remove some values where the timestamp was not constant (120 s aprox)
        indexes = oper_par_fidas2_down_per4['2019-09-17 07:58:32':'2019-09-17 07:58:54']+oper_par_fidas2_down_per4['2019-09-17 08:52:49':'2019-09-17 08:52:57']+oper_par_fidas2_down_per4['2019-09-17 09:11:38':'2019-09-17 09:12:52']+oper_par_fidas2_down_per4['2019-09-17 09:26:39':'2019-09-17 09:26:52']+oper_par_fidas2_down_per4['2019-09-17 09:44:15':'2019-09-17 09:44:52']+oper_par_fidas2_down_per4['2019-09-17 09:56:34':'2019-09-17 09:56:52']
        oper_par_fidas2_down_per4.drop(list(indexes.index), axis=0, inplace=True)

        oper_par_fidas2_down_periods=[oper_par_fidas2_down_per1,oper_par_fidas2_down_per2,oper_par_fidas2_down_per3,oper_par_fidas2_down_per4,oper_par_fidas2_down_per5,oper_par_fidas2_down_per6,oper_par_fidas2_down_per7,oper_par_fidas2_down_per8,oper_par_fidas2_down_per9,oper_par_fidas2_down_per10]
        oper_par_fidas2_down_secs=list(range(10)  )#list with the seconds chosen for each period
        oper_par_fidas2_down_strange_min=list(range(10)) #list with the masks that let us identify the strange minutes

        print("Period 1: '2019-09-03 10:50:09':'2019-09-07 09:46:10'")
        oper_par_fidas2_down_secs[0], oper_par_fidas2_down_strange_min[0] = checks_seconds(oper_par_fidas2_down_per1, 9, 10)
        print("Period 2: '2019-09-07 10:47:45':'2019-09-12 10:35:46'")
        oper_par_fidas2_down_secs[1], oper_par_fidas2_down_strange_min[1] = checks_seconds(oper_par_fidas2_down_per2, 45, 46)
        print("Period 3: '2019-09-12 10:51:21':'2019-09-16 10:33:20'")
        oper_par_fidas2_down_secs[2], oper_par_fidas2_down_strange_min[2] = checks_seconds(oper_par_fidas2_down_per3, 20, 21)
        print("Period 4: '2019-09-16 10:44:52':'2019-09-18 09:24:52'")
        oper_par_fidas2_down_secs[3], oper_par_fidas2_down_strange_min[3] = checks_seconds(oper_par_fidas2_down_per4, 52, 53)
        print("Period 5: '2019-09-18 09:34:40':'2019-09-18 10:26:41'")
        oper_par_fidas2_down_secs[4], oper_par_fidas2_down_strange_min[4] = checks_seconds(oper_par_fidas2_down_per5, 40, 41)
        print("Period 6: '2019-09-18 10:39:17':'2019-09-22 11:27:18'")
        oper_par_fidas2_down_secs[5], oper_par_fidas2_down_strange_min[5] = checks_seconds(oper_par_fidas2_down_per6, 17, 18)
        print("Period 7: '2019-09-22 11:41:21':'2019-09-25 07:49:21'")
        oper_par_fidas2_down_secs[6], oper_par_fidas2_down_strange_min[6] = checks_seconds(oper_par_fidas2_down_per7, 21, 22)
        print("Period 8: '2019-09-25 07:56:29':'2019-09-25 09:46:29'")
        oper_par_fidas2_down_secs[7], oper_par_fidas2_down_strange_min[7] = checks_seconds(oper_par_fidas2_down_per8, 29, 30)
        print("Period 9: '2019-09-25 10:17:29':'2019-09-29 09:53:29'")
        oper_par_fidas2_down_secs[8], oper_par_fidas2_down_strange_min[8] = checks_seconds(oper_par_fidas2_down_per9, 28, 29)
        print("Period 10: '2019-09-29 10:07:18':'2019-10-01 08:17:17'")
        oper_par_fidas2_down_secs[9], oper_par_fidas2_down_strange_min[9] = checks_seconds(oper_par_fidas2_down_per10, 17, 18)

        def adjust_timestamp(n_period, fidas2_down, sec_chosen, strange_min):
            # n_period= number of the period. There are 10
            # strange_min= mask with strange minutes in that period
            # sec_chosen= second most common in that period
            # Change the values of the seconds that differ from the most common value (sec_chosen)
            fidas2_down.index = fidas2_down.index.map(lambda x: x.replace(second=sec_chosen))
            print('hi')
            # We change the values of the minutes that do not follow the regular timestamp
            for counter, value in enumerate(fidas2_down.index):
                if strange_min[counter] == True:
                    new_val = (fidas2_down.index.minute[counter - 1]) + 2
                    if new_val == 59:  # if new minute is 59 we have to subtract 1h to the hour value in the index
                        hour_new_val = (fidas2_down.index.hour[counter]) - 1
                        print(counter)
                        print(value)
                        value = value.replace(minute=new_val)
                        value = value.replace(hour=hour_new_val)
                    elif new_val == 61:  # if new minute is 61 we have to indicate 01 of the following hour
                        new_val = 1
                        print(counter)
                        print(value)
                        value = value.replace(minute=new_val)
                    else:
                        value = value.replace(minute=new_val)

                    fidas2_down.index.values[counter] = value
            print('fi')
            # Check there is not repeated timestamps
            if len(fidas2_down.loc[fidas2_down.index.duplicated(keep=False)]) == 0:
                print("There are not repeated timestamps")
            else:
                print("There are " + str(
                    len(fidas2_down.loc[fidas2_down.index.duplicated(keep=False)])) + " repeated timestamps")
            print(fidas2_down.loc[fidas2_down.index.duplicated(keep=False)])

            # Filling the gaps with NaN
            if n_period==10:
                fidas2_down = fidas2_down.reindex(pd.date_range(start=fidas2_down.index[0], end='2019-10-01 08:19:17', freq='120s'))
            else:
                fidas2_down = fidas2_down.reindex(pd.date_range(start=fidas2_down.index[0], end=fidas2_down.index[-1], freq='120s'))

            ###Now we apply the time corrections for time synchronization with the compact
            if n_period == 1:
                fidas2_down_sub1 = fidas2_down.loc['2019-09-03 10:52:10':'2019-09-05 10:00:10']  # Subtract 15s
                fidas2_down_sub1.index = fidas2_down_sub1.index - timedelta(seconds=15)

                fidas2_down_sub2 = fidas2_down.loc['2019-09-05 10:02:10':'2019-09-07 09:48:10']  # Add 5s
                fidas2_down_sub2.index = fidas2_down_sub2.index + timedelta(seconds=5)
                fidas2_down = [fidas2_down_sub1, fidas2_down_sub2]

            elif n_period == 2:
                fidas2_down_sub3 = fidas2_down.loc['2019-09-07 10:49:46':'2019-09-09 00:01:46']  # Add 5s
                fidas2_down_sub3.index = fidas2_down_sub3.index + timedelta(seconds=5)

                fidas2_down_sub4 = fidas2_down.loc['2019-09-09 00:03:46':'2019-09-12 10:37:46']  # Add 10s
                fidas2_down_sub4.index = fidas2_down_sub4.index + timedelta(seconds=10)
                fidas2_down = [fidas2_down_sub3, fidas2_down_sub4]

            elif n_period == 3:
                fidas2_down_sub5 = fidas2_down.loc['2019-09-12 10:53:20':'2019-09-14 00:01:20']  # Add 10s
                fidas2_down_sub5.index = fidas2_down_sub5.index + timedelta(seconds=10)

                fidas2_down_sub6 = fidas2_down.loc['2019-09-14 00:03:20':'2019-09-16 10:35:20']  # Add 15s
                fidas2_down_sub6.index = fidas2_down_sub6.index + timedelta(seconds=15)
                fidas2_down = [fidas2_down_sub5, fidas2_down_sub6]

            elif n_period == 4:
                fidas2_down_sub7 = fidas2_down.loc['2019-09-16 10:46:52':'2019-09-17 00:00:52']  # Add 15s
                fidas2_down_sub7.index = fidas2_down_sub7.index + timedelta(seconds=15)

                fidas2_down_sub8 = fidas2_down.loc['2019-09-17 00:02:52':'2019-09-18 09:26:52']  # Add 20s
                fidas2_down_sub8.index = fidas2_down_sub8.index + timedelta(seconds=20)
                fidas2_down = [fidas2_down_sub7, fidas2_down_sub8]

            elif n_period == 7:
                fidas2_down_sub9 = fidas2_down.loc['2019-09-22 11:43:21':'2019-09-23 00:01:21']  # Add 20s
                fidas2_down_sub9.index = fidas2_down_sub9.index + timedelta(seconds=20)

                fidas2_down_sub10 = fidas2_down.loc['2019-09-23 00:03:21':'2019-09-25 07:51:21']  # Add 25s
                fidas2_down_sub10.index = fidas2_down_sub10.index + timedelta(seconds=25)
                fidas2_down = [fidas2_down_sub9, fidas2_down_sub10]

            elif n_period == 9:
                fidas2_down_sub11 = fidas2_down.loc['2019-09-25 10:19:29':'2019-09-26 00:01:29']  # Add 25s
                fidas2_down_sub11.index = fidas2_down_sub11.index + timedelta(seconds=25)

                fidas2_down_sub12 = fidas2_down.loc['2019-09-26 00:03:29':'2019-09-29 00:01:29']  # Add 25s
                fidas2_down_sub12.index = fidas2_down_sub12.index + timedelta(seconds=30)

                fidas2_down_sub13 = fidas2_down.loc['2019-09-29 00:03:29':'2019-09-29 09:55:29']  # Add 25s
                fidas2_down_sub13.index = fidas2_down_sub13.index + timedelta(seconds=80)

                fidas2_down = [fidas2_down_sub11, fidas2_down_sub12, fidas2_down_sub13]

            else:  # This only happens for n_period=5, n_period=6, n_period=8, n_period=10
                if (n_period == 5 or n_period == 6):
                    sec_syn = 20
                elif (n_period == 8):
                    sec_syn = 25
                elif (n_period == 10):
                    sec_syn = 80
                fidas2_down.index = fidas2_down.index + timedelta(seconds=sec_syn)

            return fidas2_down

        oper_par_fidas2_down_lev1=list(range(10))
        n_period = list(range(1, 11))
        for idx, sec_chosen in enumerate(oper_par_fidas2_down_secs):
            oper_par_fidas2_down_lev1[idx]=adjust_timestamp(n_period[idx],oper_par_fidas2_down_periods[idx], sec_chosen, oper_par_fidas2_down_strange_min[idx])

        return oper_par_fidas2_down_lev1


    def retrieve_fidas2_down_level1adata(self):
        """ This function calls the functions defined above, assign values to the netcdf variables and creating netcdf files """

        fidas2_down_lev1, diameters = self.load_fidasdown_32_def()
        oper_par_fidas2_down_lev1 = self.load_oper_par_fidasdown()
        self.diam_min =(diameters.iloc[0, ]).to_numpy()
        self.diam_mean = (diameters.iloc[1, ]).to_numpy()
        self.diam_max =(diameters.iloc[2, ]).to_numpy()
        Number_netcdf_files= 17  #We have 17 subperiods of data for fidas2_down


        # we fill psd_down values from those of the dataframe fidas2_down_lev1
        # we fill pvel_down, puperf_down, tled_down and flor_down values from those of the dataframe oper_par_fidas2_down_lev1
        for counter in range(Number_netcdf_files):
            period_num = [0, 0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 6, 7, 8, 8, 8, 9]
            if counter == 0 or counter == 2 or counter == 4 or counter == 6 or counter == 10 or counter == 13:
                psd_down = (fidas2_down_lev1[period_num[counter]][0].iloc[:,2:80]).to_numpy()
                pvel_down = (oper_par_fidas2_down_lev1[period_num[counter]][0].iloc[:,1]).to_numpy()
                puperf_down = (oper_par_fidas2_down_lev1[period_num[counter]][0].iloc[:,2]).to_numpy()
                tled_down = (oper_par_fidas2_down_lev1[period_num[counter]][0].iloc[:,3]).to_numpy()
                flor_down = (oper_par_fidas2_down_lev1[period_num[counter]][0].iloc[:,4]).to_numpy()
                time_vector=[(fidas2_down_lev1[period_num[counter]][0].index[idx+1]-fidas2_down_lev1[period_num[counter]][0].index[0]).total_seconds() for idx in range(len(fidas2_down_lev1[period_num[counter]][0].index)-1)]
                time_vector.insert(0,0)
                self.time = time_vector
                self.initial_datetime = fidas2_down_lev1[period_num[counter]][0].index[0]
            elif counter == 1 or counter == 3 or counter == 5 or counter == 7 or counter == 11 or counter == 14:
                psd_down = (fidas2_down_lev1[period_num[counter]][1].iloc[:,2:80]).to_numpy()
                pvel_down = (oper_par_fidas2_down_lev1[period_num[counter]][1].iloc[:,1]).to_numpy()
                puperf_down = (oper_par_fidas2_down_lev1[period_num[counter]][1].iloc[:,2]).to_numpy()
                tled_down = (oper_par_fidas2_down_lev1[period_num[counter]][1].iloc[:,3]).to_numpy()
                flor_down = (oper_par_fidas2_down_lev1[period_num[counter]][1].iloc[:,4]).to_numpy()
                time_vector=[(fidas2_down_lev1[period_num[counter]][1].index[idx+1]-fidas2_down_lev1[period_num[counter]][1].index[0]).total_seconds() for idx in range(len(fidas2_down_lev1[period_num[counter]][1].index)-1)]
                time_vector.insert(0,0)
                self.time = time_vector
                self.initial_datetime = fidas2_down_lev1[period_num[counter]][1].index[0]
            elif counter == 15:
                psd_down = (fidas2_down_lev1[period_num[counter]][2].iloc[:,2:80]).to_numpy()
                pvel_down = (oper_par_fidas2_down_lev1[period_num[counter]][2].iloc[:,1]).to_numpy()
                puperf_down = (oper_par_fidas2_down_lev1[period_num[counter]][2].iloc[:,2]).to_numpy()
                tled_down = (oper_par_fidas2_down_lev1[period_num[counter]][2].iloc[:,3]).to_numpy()
                flor_down = (oper_par_fidas2_down_lev1[period_num[counter]][2].iloc[:,4]).to_numpy()
                time_vector=[(fidas2_down_lev1[period_num[counter]][2].index[idx+1]-fidas2_down_lev1[period_num[counter]][2].index[0]).total_seconds() for idx in range(len(fidas2_down_lev1[period_num[counter]][2].index)-1)]
                time_vector.insert(0,0)
                self.time = time_vector
                self.initial_datetime = fidas2_down_lev1[period_num[counter]][2].index[0]
            else: #In this case the index is counter-2 because fidas1_up_lev1 contains 9 elements instead of 11. But first two contain 2 elements each
                psd_down = (fidas2_down_lev1[period_num[counter]].iloc[:,2:80]).to_numpy()
                pvel_down = (oper_par_fidas2_down_lev1[period_num[counter]].iloc[:,1]).to_numpy()
                puperf_down = (oper_par_fidas2_down_lev1[period_num[counter]].iloc[:,2]).to_numpy()
                tled_down = (oper_par_fidas2_down_lev1[period_num[counter]].iloc[:,3]).to_numpy()
                flor_down = (oper_par_fidas2_down_lev1[period_num[counter]].iloc[:,4]).to_numpy()
                time_vector=[(fidas2_down_lev1[period_num[counter]].index[idx+1]-fidas2_down_lev1[period_num[counter]].index[0]).total_seconds() for idx in range(len(fidas2_down_lev1[period_num[counter]].index)-1)]
                time_vector.insert(0,0)
                self.time = time_vector
                self.initial_datetime = fidas2_down_lev1[period_num[counter]].index[0]

            print("Setting variables ...")
            print(counter)
            #We put a mask to differentiate nan values
            self.timesteps = len(self.time) #number of timesteps
            self.nb_size_intervals = psd_down.shape[1]
            self.psd_lower = np.ma.masked_where(np.isnan(psd_down), psd_down)
            self.pvel_lower = np.ma.masked_where(np.isnan(pvel_down), pvel_down)
            self.puperf_lower = np.ma.masked_where(np.isnan(puperf_down), puperf_down)
            self.tled_lower = np.ma.masked_where(np.isnan(tled_down), tled_down)
            self.flor_lower = np.ma.masked_where(np.isnan(flor_down), flor_down)
            print(self.psd_lower.shape)
            self.write_netcdf(counter)



if __name__ == "__main__":
    x = fidas2_down_level1a()
    x.retrieve_fidas2_down_level1adata()

