#!/usr/bin/env python
##Program to write a netcdf file from an excel extracted by PDAnalyzer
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


#We create different netcdf files from fidas1_up data
#1st file:  3/09/2019 10:50:24 --- 5/09/2019 9:58:24
#2nd file:  5/09/2019 10:00:24 --- 7/09/2019 9:44:24

class fidas1_up_level1a(object):
    """ Class to format data from the campaigns in FRAGMENT """

    #magic method to initiate object
    def __init__(self, frequency='2T'):
        """ Initialize variables """
        #Frequency of the data, in our case 2min
        self.frequency = frequency
        #Directory where we want to save the netcdf files
        self.out_dir = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1a/'

        #File that contains the latitude, longitude and latitude of each instrument
        self.st_file = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/GARMINS/Instrumentation_ElBour_2019_FRAGMENT.xlsx'

        #Name of the variables of the class datalogger1_level1a
        self.st_lons = 'Longitude(decimal_degrees)'
        self.st_lats = 'Latitude(decimal_degrees)'
        self.st_alts = 'Elevation(meters)'


        #Initialization of the value of each variable
        self.lon = None
        self.lat = None
        self.alt = None
        self.psd_up = None
        self.diam_min = None
        self.diam_mean = None
        self.diam_max = None
        self.pvel_up = None
        self.puperf_up = None
        self.tled_up = None
        self.flor_up = None


        self.time = None
        self.station_name = 'El_Bour'
        self.station = 1 #because there is only one station
        self.nb_size_intervals= None

        #For invalid values we put -9999
        self.fillval = -9999

        #Number of timesteps in that subperiod
        self.timesteps = None
        self.initial_datetime = None


    #we specify the dimensions of each netcdf file
    def _nc_dims(self):
        return {
            'time': None,
            'station': self.station,
            'strlen': 80,
            'nb_size_intervals': self.nb_size_intervals,
        }


    # Here we define all the variables of fidas1_up for which there will be a netcdf file
    def _nc_vars(self):
        return {
            'psd_up': {
                'dims': ('time', 'nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'Pcm-3',
                    'height_above_ground_level': '3.47 m',
                    'instrument': 'fine dust measurement device Fidas® 200 S',
                    'long_name': "2-minute average particle size distribution",
                },
                'val': self.psd_up,
            },
            'diam_min': {
                'dims': ('nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'µm',
                    'instrument': 'fine dust measurement device Fidas® 200 S',
                    'long_name': "lower limits (in terms of particle diameter) of the size intervals",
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
                    'long_name': "Mean value (in terms of particle diameter) of the size intervals",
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
                    'long_name': "Upper ends (in terms of particle diameter) of the size intervals",
                },
                'val': self.diam_max,
            },
            'pvel_up': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'ms-1',
                    'height_above_ground level': '3.47 m',
                    'instrument': 'fine dust measurement device Fidas® 200 S',
                    'long_name': "2-minute average particle velocity",
                },
                'val': self.pvel_up,
            },
            'puperf_up': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': '%',
                    'height_above_ground level': '3.47 m',
                    'instrument': 'fine dust measurement device Fidas® 200 S',
                    'long_name': "2-minute average suction pump performance",
                },
                'val': self.puperf_up,
            },
            'tled_up': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'degrees_celsius',
                    'height_above_ground level': '3.47 m',
                    'instrument': 'fine dust measurement device Fidas® 200 S',
                    'long_name': "2-minute average led temperature",
                },
                'val': self.tled_up,
            },
            'flor_up': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'lmin-1',
                    'height_above_ground level': '3.47 m',
                    'instrument': 'fine dust measurement device Fidas® 200 S',
                    'long_name': "2-minute average flow rate",
                },
                'val': self.flor_up,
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
                    'units': "meters",
                },
                'val': self.alt,
            },
            'time': {
                'dims': ('time',),
                'dtype': 'f',
                'attrs': {
                    'units': "seconds since '%s' UTC",
                    'long_name': "end time of average period",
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
        #ncvar is defined inside the function write_netcdf example: RH
        #outdir is defined inside the function write_netcdf

        """ Write NetCDF4 zipped files according to standards """
        print('estoy en write_subperiod_var')
        nc_dims = self._nc_dims()
        nc_vars = self._nc_vars()
        cm_vars = self._cm_vars()
        cm_vars.update(self._st_vars())

        #We specify the dimensions of the time in the netcdf file
        #nc_dims['time'] = m_timesteps.size #This is for 1 file per month
        nc_dims['time'] = self.timesteps #This is for 1 file for each subperiod
        cm_vars['time']['val'] = self.time
        cm_vars['time']['attrs']['units'] = cm_vars['time']['attrs']['units']\
                % (self.initial_datetime.strftime('%Y-%m-%d %H:%M:%S'))  #This is for 1 file for each subperiod

        if (ncvar == 'psd_up'):
            # output file name
            fname = os.path.join(outdir, "%s_%s.nc" % (ncvar,self.initial_datetime.strftime('%Y%m%d_%H%M%S')))
        elif (ncvar == 'pvel_up'):
            fname = os.path.join(outdir, "op_par_up_%s.nc" % (self.initial_datetime.strftime('%Y%m%d_%H%M%S')))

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

        if (ncvar == 'psd_up'): #this is to save psd_up, diam_min, diam_mean and diam_max in the same file
            psd_vars = list(nc_vars.keys())[0:4]
            for var_psd in psd_vars:
                if var_psd != 'psd_up':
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


        elif (ncvar == 'pvel_up'): #this is to save all the operating parameters in the same file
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


    def write_netcdf(self):
        """ Write NetCDF4 zipped files according to department standards plus CF-1.6 """
        #We specify the path of the folder where we save the files
        outdir = os.path.join(self.out_dir, 'fidas1_up')
        if not os.path.exists(outdir):
            os.makedirs(outdir)

        #Variables of the netcdf are specified at the beginning inside _nc_vars()
        #All the netcdf files are in: /esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1a and inside this folder we create one folder per instrument
        for ncvar in self._nc_vars():
            if (ncvar == 'diam_min' or ncvar == 'diam_mean' or ncvar == 'diam_max' or ncvar == 'puperf_up' or ncvar == 'tled_up' or ncvar == 'flor_up'):
                continue
            #ncvar are declared in _nc_vars
            self.retrieve_stations(ncvar,st_file=self.st_file)
            self.write_subperiod_var(ncvar, outdir)


    def load_fidasup_32_def(self):

        ###FIDAS 1_UP_ promo data (1 value every 2min, mean 120s)
        #First I extract the intervals of the size distribution
        fidas1_up = pd.read_excel('/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/FIDAS1_UP/FIDASup_32_Default.xlsx', header=0, skiprows=[1,2,3], parse_dates=[['date (begin of interval)','time (begin of interval)']])
        diameters =fidas1_up.iloc[0:3,5:83]
        del fidas1_up
        diameters.index = ['d_min', 'd_cent', 'd_max']
        diameters.columns = [('Int_'+ str(i)) for i in range(78)]

        fidas1_up= pd.read_excel('/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/FIDAS1_UP/FIDASup_32_Default.xlsx', header=0, skiprows=[1,2,3,4,5,6,7], parse_dates=[['date (begin of interval)','time (begin of interval)']])
        #~/Documents/Cristina/M_HAMID/Data_fidas_extracted_pdanalyzer/FIDAS_UP/FIDAS_UP/FIDASup_32_Default.xlsx
        #/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/FIDAS1_UP/FIDASup_32_Default.xlsx
        fidas1_up.rename(columns={'date (begin of interval)_time (begin of interval)': 'Date'}, inplace=True)  # change the name of the columns
        fidas1_up = fidas1_up.drop(fidas1_up.columns[3:5], axis=1) #Delete the 3rd and 4th columns
        fidas1_up = fidas1_up.drop(fidas1_up.columns[81:165], axis=1) #Delete last columns containing accumulated sum of psd
        fidas1_up.set_index('Date', inplace=True)  # set column 'date' to index
        fidas1_up.columns.values[2:80]=list(diameters.columns)
        #fidas1_up['Cn'] = fidas1_up.iloc[:,2:80].sum(axis=1)


        ###############Checks for choosing a second or the next one in the periods of the data################
        def checks_seconds(fidas1_up,sec1,sec2):
            mask_1 = (fidas1_up.index.second == sec1) #Checking first second
            period_second1=fidas1_up[mask_1]  #len(period_23)=1331
            mask_2 = (fidas1_up.index.second == sec2) #Checking second second
            period_second2=fidas1_up[mask_2]  #len(period_24)=1494
            max_len=max(len(period_second1),len(period_second2))
            if max_len==len(period_second1):
                seconds_chosen=sec1
            else:
                seconds_chosen=sec2
            #other seconds
            mask_others = (fidas1_up.index.second != sec1) & (fidas1_up.index.second != sec2)
            period_others=fidas1_up[mask_others] #len(period_dif)=23
            print('There are '+ str(len(period_second1))+' values of second '+str(sec1))
            print('There are '+ str(len(period_second2))+' values of second '+str(sec2))
            print('There are '+ str(len(period_others))+' values of other seconds')
            print('We select '+ str(seconds_chosen))
            min_dif=period_others.index.minute #checking the minutes of the strange seconds
            if (fidas1_up.index.minute[0]%2 !=0):
                m="odd"
                print("Period with odd(impar) minutes")
                mask_stmin= (fidas1_up.index.second != sec1) & (fidas1_up.index.second != sec2) & (fidas1_up.index.minute%2 ==0)
                min_even = fidas1_up[mask_stmin]# even=par --> num%2 == 0    odd=impar --> num%2 != 0
                if (len(min_even) !=0):
                    print('Take care there are ' +str(len(min_even))+ ' even minutes in this period')
                    print(min_even)
            else:
                m="even"
                print("Period with even(par) minutes")
                mask_stmin = (fidas1_up.index.second != sec1) & (fidas1_up.index.second != sec2) & (fidas1_up.index.minute%2 !=0)
                min_odd = fidas1_up[mask_stmin]# even=par --> num%2 == 0    odd=impar --> num%2 != 0
                odd = np.where(min_dif % 2 != 0)  # even=par --> num%2 == 0    odd=impar --> num%2 != 0
                if (len(min_odd) !=0):
                    print('Take care there are ' +str(len(min_odd))+ ' odd minutes in this period')
                    print(min_odd)

            return seconds_chosen, mask_stmin
        ############################################################

        # Periods for data from fidas1_up
        fidas1_up_per1 = fidas1_up.loc['2019-09-03 10:50:23':'2019-09-07 09:44:24']  # second 24, even min
        fidas1_up_per2 = fidas1_up.loc['2019-09-07 10:47:52':'2019-09-12 10:37:52']  # second 51, odd min
        fidas1_up_per3 = fidas1_up.loc['2019-09-12 10:51:33':'2019-09-16 10:33:33']  # second 33, odd min
        fidas1_up_per4 = fidas1_up.loc['2019-09-16 10:45:11':'2019-09-18 09:25:11']  # second 11, odd min
        fidas1_up_per5 = fidas1_up.loc['2019-09-18 09:35:01':'2019-09-18 10:27:02']  # second 2, odd min
        fidas1_up_per6 = fidas1_up.loc['2019-09-18 10:39:41':'2019-09-22 11:29:42']  # second 41, odd min
        fidas1_up_per7 = fidas1_up.loc['2019-09-22 11:41:48':'2019-09-25 07:49:48']  # second 48, odd min
        fidas1_up_per8 = fidas1_up.loc['2019-09-25 07:56:59':'2019-09-25 09:46:59']  # second 59, even min
        fidas1_up_per9 = fidas1_up.loc['2019-09-25 10:19:59':'2019-09-29 09:53:58']  # second 59, odd min
        fidas1_up_per10 = fidas1_up.loc['2019-09-29 10:09:51':'2019-10-01 08:41:51']  # second 52, odd min

        fidas1_up_periods=[fidas1_up_per1,fidas1_up_per2,fidas1_up_per3,fidas1_up_per4,fidas1_up_per5,fidas1_up_per6,fidas1_up_per7,fidas1_up_per8,fidas1_up_per9,fidas1_up_per10]
        fidas1_up_secs=list(range(10)  )#list with the seconds chosen for each period
        fidas1_up_strange_min=list(range(10)) #list with the masks that let us identify the strange minutes

        print("Period 1: 2019-09-03 10:50:23 : 2019-09-07 09:44:24")
        fidas1_up_secs[0],fidas1_up_strange_min[0]= checks_seconds(fidas1_up_per1, 23, 24)
        print("Period 2: 2019-09-07 10:47:52 : 2019-09-12 10:37:52")
        fidas1_up_secs[1],fidas1_up_strange_min[1]= checks_seconds(fidas1_up_per2, 51, 52)
        print("Period 3: 2019-09-12 10:51:33 : 2019-09-16 10:33:33")
        fidas1_up_secs[2],fidas1_up_strange_min[2]= checks_seconds(fidas1_up_per3, 33, 34)
        print("Period 4: 2019-09-16 10:45:11 : 2019-09-18 09:25:11")
        fidas1_up_secs[3],fidas1_up_strange_min[3]= checks_seconds(fidas1_up_per4, 10, 11)
        print("Period 5: 2019-09-18 09:35:01 : 2019-09-18 10:27:02")
        fidas1_up_secs[4],fidas1_up_strange_min[4]= checks_seconds(fidas1_up_per5, 1, 2)
        print("Period 6: 2019-09-18 10:39:41 : 2019-09-22 11:29:42")
        fidas1_up_secs[5],fidas1_up_strange_min[5]= checks_seconds(fidas1_up_per6, 41, 42)
        print("Period 7: 2019-09-22 11:41:48 : 2019-09-25 07:49:48")
        fidas1_up_secs[6],fidas1_up_strange_min[6]= checks_seconds(fidas1_up_per7, 48, 49)
        print("Period 8: 2019-09-25 07:56:59 : 2019-09-25 09:46:59")
        fidas1_up_secs[7],fidas1_up_strange_min[7]= checks_seconds(fidas1_up_per8, 59, 0)
        print("Period 9: 2019-09-25 10:19:59 : '2019-09-29 09:53:58")
        fidas1_up_secs[8],fidas1_up_strange_min[8]= checks_seconds(fidas1_up_per9, 58, 59)
        print("Period 10: 2019-09-29 10:09:51 : 2019-10-01 08:41:51")
        fidas1_up_secs[9],fidas1_up_strange_min[9]= checks_seconds(fidas1_up_per10, 51, 52)


        def adjust_timestamp(n_period,fidas1_up,sec_chosen, strange_min):
            #n_period= number of the period. There are 10
            # strange_min= mask with strange minutes in that period
            # sec_chosen= second most common in that period
            #Change the values of the seconds that differ from the most common value (sec_chosen)
            fidas1_up.index = fidas1_up.index.map(lambda x: x.replace(second=sec_chosen))

            #We change the values of the minutes that do not follow the regular timestamp
            for counter, value in enumerate(fidas1_up.index):
                if strange_min[counter]==True:
                    new_val=(fidas1_up.index.minute[counter-1])+2
                    if new_val==59: #if new minute is 59 we have to subtract 1h to the hour value in the index
                        hour_new_val=(fidas1_up.index.hour[counter])-1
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

                    fidas1_up.index.values[counter] = value

            #Check there is not repeated timestamps
            if len(fidas1_up.loc[fidas1_up.index.duplicated(keep=False)]) ==0:
                print("There are not repeated timestamps")
            else:
                print("There are "+ str(len(fidas1_up.loc[fidas1_up.index.duplicated(keep=False)]))+" repeated timestamps")
            print(fidas1_up.loc[fidas1_up.index.duplicated(keep=False)])

            # Filling the gaps with NaN
            fidas1_up = fidas1_up.reindex(pd.date_range(start=fidas1_up.index[0], end=fidas1_up.index[-1],freq='120s'))


            if n_period==1:
                fidas1_up_sub1 = fidas1_up.loc['2019-09-03 10:50:24':'2019-09-05 09:58:24']  # Subtract 15s
                fidas1_up_sub1.index = fidas1_up_sub1.index - timedelta(seconds=15)
                # We add two minutes because in the original file the timestamp indicates the time of the beginning of the interval
                # We want to have the end of the interval
                fidas1_up_sub1.index = fidas1_up_sub1.index + timedelta(seconds=120)  # Add 2min= 120s

                fidas1_up_sub2 = fidas1_up.loc['2019-09-05 10:00:24':'2019-09-07 09:44:24']  # Add 0s
                # We add two minutes because in the original file the timestamp indicates the time of the beginning of the interval
                # We want to have the end of the interval
                fidas1_up_sub2.index = fidas1_up_sub2.index + timedelta(seconds=120)  # Add 2min= 120s
                fidas1_up=[fidas1_up_sub1,fidas1_up_sub2]

            elif n_period==2:
                fidas1_up_sub3 = fidas1_up.loc['2019-09-07 10:47:51':'2019-09-11 23:59:51']  # Add 0s
                # We add two minutes because in the original file the timestamp indicates the time of the beginning of the interval
                # We want to have the end of the interval
                fidas1_up_sub3.index = fidas1_up_sub3.index + timedelta(seconds=120)  # Add 2min= 120s

                fidas1_up_sub4 = fidas1_up.loc['2019-09-12 00:01:51':'2019-09-12 10:37:51']  # Subtract 5s
                fidas1_up_sub4.index = fidas1_up_sub4.index - timedelta(seconds=5)
                # We add two minutes because in the original file the timestamp indicates the time of the beginning of the interval
                # We want to have the end of the interval
                fidas1_up_sub4.index = fidas1_up_sub4.index + timedelta(seconds=120)  # Add 2min= 120s
                fidas1_up=[fidas1_up_sub3,fidas1_up_sub4]

            else:
                fidas1_up.index = fidas1_up.index - timedelta(seconds=5)  # Subtract 5s
                # We add two minutes because in the original file the timestamp indicates the time of the beginning of the interval
                # We want to have the end of the interval
                fidas1_up.index = fidas1_up.index + timedelta(seconds=120)  # Add 2min= 120s

            return fidas1_up


        fidas1_up_lev1=list(range(10))
        n_period = list(range(1, 11))
        for idx, sec_chosen in enumerate(fidas1_up_secs):
            fidas1_up_lev1[idx]=adjust_timestamp(n_period[idx],fidas1_up_periods[idx], sec_chosen, fidas1_up_strange_min[idx])


        return fidas1_up_lev1,diameters


    def load_oper_par_fidasup(self):
        ###Operating parameters from FIDAS 1_UP_ promo data (1 value every 2min, mean 120s)
        # First I extract the intervals of the size distribution
        oper_par_fidas1_up = pd.read_excel('/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/FIDAS1_UP/Operating_parametersFIDASup.xlsx', header=3, parse_dates=[['20384  intervals of 1 s date', 'time']])
        oper_par_fidas1_up.rename(columns={'20384  intervals of 1 s date_time': 'Date'}, inplace=True)  #change the name of the columns
        oper_par_fidas1_up = oper_par_fidas1_up.drop(oper_par_fidas1_up.columns[1:3], axis=1) #Delete the 2nd and 3rd columns
        oper_par_fidas1_up.set_index('Date', inplace=True)  # set column 'date' to index


        ###############Checks for choosing a second or the next one in the periods of the data################
        def checks_seconds(fidas1_up,sec1,sec2):
            mask_1 = (fidas1_up.index.second == sec1) #Checking first second
            period_second1=fidas1_up[mask_1]  #len(period_23)=1331
            mask_2 = (fidas1_up.index.second == sec2) #Checking second second
            period_second2=fidas1_up[mask_2]  #len(period_24)=1494
            max_len=max(len(period_second1),len(period_second2))
            if max_len==len(period_second1):
                seconds_chosen=sec1
            else:
                seconds_chosen=sec2
            #other seconds
            mask_others = (fidas1_up.index.second != sec1) & (fidas1_up.index.second != sec2)
            period_others=fidas1_up[mask_others] #len(period_dif)=23
            print('There are '+ str(len(period_second1))+' values of second '+str(sec1))
            print('There are '+ str(len(period_second2))+' values of second '+str(sec2))
            print('There are '+ str(len(period_others))+' values of other seconds')
            print('We select '+ str(seconds_chosen))
            min_dif=period_others.index.minute #checking the minutes of the strange seconds
            if (fidas1_up.index.minute[0]%2 !=0):
                m="odd"
                print("Period with odd(impar) minutes")
                mask_stmin= (fidas1_up.index.second != sec1) & (fidas1_up.index.second != sec2) & (fidas1_up.index.minute%2 ==0)
                min_even = fidas1_up[mask_stmin]# even=par --> num%2 == 0    odd=impar --> num%2 != 0
                if (len(min_even) !=0):
                    print('Take care there are ' +str(len(min_even))+ ' even minutes in this period')
                    print(min_even)
            else:
                m="even"
                print("Period with even(par) minutes")
                mask_stmin = (fidas1_up.index.second != sec1) & (fidas1_up.index.second != sec2) & (fidas1_up.index.minute%2 !=0)
                min_odd = fidas1_up[mask_stmin]# even=par --> num%2 == 0    odd=impar --> num%2 != 0
                odd = np.where(min_dif % 2 != 0)  # even=par --> num%2 == 0    odd=impar --> num%2 != 0
                if (len(min_odd) !=0):
                    print('Take care there are ' +str(len(min_odd))+ ' odd minutes in this period')
                    print(min_odd)

            return seconds_chosen, mask_stmin
        ############################################################

        # Periods for data from fidas1_up
        oper_par_fidas1_up_per1 = oper_par_fidas1_up.loc['2019-09-03 10:52:23':'2019-09-07 09:46:24']  # second 24, even min
        oper_par_fidas1_up_per2 = oper_par_fidas1_up.loc['2019-09-07 10:49:52':'2019-09-12 10:39:52']  # second 51, odd min
        oper_par_fidas1_up_per3 = oper_par_fidas1_up.loc['2019-09-12 10:53:33':'2019-09-16 10:35:33']  # second 33, odd min
        oper_par_fidas1_up_per4 = oper_par_fidas1_up.loc['2019-09-16 10:47:11':'2019-09-18 09:27:11']  # second 11, odd min
        oper_par_fidas1_up_per5 = oper_par_fidas1_up.loc['2019-09-18 09:37:01':'2019-09-18 10:29:02']  # second 2, odd min
        oper_par_fidas1_up_per6 = oper_par_fidas1_up.loc['2019-09-18 10:41:41':'2019-09-22 11:31:42']  # second 41, odd min
        oper_par_fidas1_up_per7 = oper_par_fidas1_up.loc['2019-09-22 11:43:48':'2019-09-25 07:51:48']  # second 48, odd min
        oper_par_fidas1_up_per8 = oper_par_fidas1_up.loc['2019-09-25 07:58:59':'2019-09-25 09:48:59']  # second 59, even min
        oper_par_fidas1_up_per9 = oper_par_fidas1_up.loc['2019-09-25 10:21:59':'2019-09-29 09:55:58']  # second 59, odd min
        oper_par_fidas1_up_per10 = oper_par_fidas1_up.loc['2019-09-29 10:11:51':'2019-10-01 08:43:51']  # second 52, odd min

        oper_par_fidas1_up_periods=[oper_par_fidas1_up_per1,oper_par_fidas1_up_per2,oper_par_fidas1_up_per3,oper_par_fidas1_up_per4,oper_par_fidas1_up_per5,oper_par_fidas1_up_per6,oper_par_fidas1_up_per7,oper_par_fidas1_up_per8,oper_par_fidas1_up_per9,oper_par_fidas1_up_per10]
        oper_par_fidas1_up_secs=list(range(10)  )#list with the seconds chosen for each period
        oper_par_fidas1_up_strange_min=list(range(10)) #list with the masks that let us identify the strange minutes

        print("Period 1: 2019-09-03 10:52:23':'2019-09-07 09:46:24")
        oper_par_fidas1_up_secs[0],oper_par_fidas1_up_strange_min[0]= checks_seconds(oper_par_fidas1_up_per1, 23, 24)
        print("Period 2: 2019-09-07 10:49:52':'2019-09-12 10:39:52")
        oper_par_fidas1_up_secs[1],oper_par_fidas1_up_strange_min[1]= checks_seconds(oper_par_fidas1_up_per2, 51, 52)
        print("Period 3: 2019-09-12 10:53:33':'2019-09-16 10:35:33")
        oper_par_fidas1_up_secs[2],oper_par_fidas1_up_strange_min[2]= checks_seconds(oper_par_fidas1_up_per3, 33, 34)
        print("Period 4: 2019-09-16 10:47:11':'2019-09-18 09:27:11")
        oper_par_fidas1_up_secs[3],oper_par_fidas1_up_strange_min[3]= checks_seconds(oper_par_fidas1_up_per4, 10, 11)
        print("Period 5: 2019-09-18 09:37:01':'2019-09-18 10:29:0")
        oper_par_fidas1_up_secs[4],oper_par_fidas1_up_strange_min[4]= checks_seconds(oper_par_fidas1_up_per5, 1, 2)
        print("Period 6: 2019-09-18 10:41:41 : 2019-09-22 11:31:42")
        oper_par_fidas1_up_secs[5],oper_par_fidas1_up_strange_min[5]= checks_seconds(oper_par_fidas1_up_per6, 41, 42)
        print("Period 7: 2019-09-22 11:43:48 : 2019-09-25 07:51:48")
        oper_par_fidas1_up_secs[6],oper_par_fidas1_up_strange_min[6]= checks_seconds(oper_par_fidas1_up_per7, 48, 49)
        print("Period 8: 2019-09-25 07:58:59 : 2019-09-25 09:48:59")
        oper_par_fidas1_up_secs[7],oper_par_fidas1_up_strange_min[7]= checks_seconds(oper_par_fidas1_up_per8, 59, 0)
        print("Period 9: 2019-09-25 10:21:59 : '2019-09-29 09:55:58")
        oper_par_fidas1_up_secs[8],oper_par_fidas1_up_strange_min[8]= checks_seconds(oper_par_fidas1_up_per9, 58, 59)
        print("Period 10: 2019-09-29 10:11:51 : 2019-10-01 08:43:51")
        oper_par_fidas1_up_secs[9],oper_par_fidas1_up_strange_min[9]= checks_seconds(oper_par_fidas1_up_per10, 51, 52)


        def adjust_timestamp(n_period,fidas1_up,sec_chosen, strange_min):
            #n_period= number of the period. There are 10
            # strange_min= mask with strange minutes in that period
            # sec_chosen= second most common in that period
            #Change the values of the seconds that differ from the most common value (sec_chosen)
            fidas1_up.index = fidas1_up.index.map(lambda x: x.replace(second=sec_chosen))

            #We change the values of the minutes that do not follow the regular timestamp
            for counter, value in enumerate(fidas1_up.index):
                if strange_min[counter]==True:
                    new_val=(fidas1_up.index.minute[counter-1])+2
                    if new_val==59: #if new minute is 59 we have to subtract 1h to the hour value in the index
                        hour_new_val=(fidas1_up.index.hour[counter])-1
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

                    fidas1_up.index.values[counter] = value

            #Check there is not repeated timestamps
            if len(fidas1_up.loc[fidas1_up.index.duplicated(keep=False)]) ==0:
                print("There are not repeated timestamps")
            else:
                print("There are "+ str(len(fidas1_up.loc[fidas1_up.index.duplicated(keep=False)]))+" repeated timestamps")
            print(fidas1_up.loc[fidas1_up.index.duplicated(keep=False)])

            # Filling the gaps with NaN
            fidas1_up = fidas1_up.reindex(pd.date_range(start=fidas1_up.index[0], end=fidas1_up.index[-1],freq='120s'))


            if n_period==1:
                fidas1_up_sub1 = fidas1_up.loc['2019-09-03 10:52:24':'2019-09-05 10:00:24']  # Subtract 15s
                fidas1_up_sub1.index = fidas1_up_sub1.index - timedelta(seconds=15)

                fidas1_up_sub2 = fidas1_up.loc['2019-09-05 10:02:24':'2019-09-07 09:46:24']  # Add 0s
                fidas1_up=[fidas1_up_sub1,fidas1_up_sub2]

            elif n_period==2:
                fidas1_up_sub3 = fidas1_up.loc['2019-09-07 10:49:51':'2019-09-12 00:01:51']  # Add 0s

                fidas1_up_sub4 = fidas1_up.loc['2019-09-12 00:03:51':'2019-09-12 10:39:51']  # Subtract 5s
                fidas1_up_sub4.index = fidas1_up_sub4.index - timedelta(seconds=5)
                fidas1_up=[fidas1_up_sub3,fidas1_up_sub4]

            else:
                fidas1_up.index = fidas1_up.index - timedelta(seconds=5)  # Subtract 5s

            return fidas1_up


        oper_par_fidas1_up_lev1=list(range(10))
        n_period = list(range(1, 11))
        for idx, sec_chosen in enumerate(oper_par_fidas1_up_secs):
            oper_par_fidas1_up_lev1[idx]=adjust_timestamp(n_period[idx],oper_par_fidas1_up_periods[idx], sec_chosen, oper_par_fidas1_up_strange_min[idx])

        return oper_par_fidas1_up_lev1


    def retrieve_fidas1_up_level1adata(self):
        """ Read data from txt file extracted using PDAnalyzer """

        fidas1_up_lev1, diameters = self.load_fidasup_32_def()
        oper_par_fidas1_up_lev1 = self.load_oper_par_fidasup()
        self.diam_min =(diameters.iloc[0, ]).to_numpy()
        self.diam_mean = (diameters.iloc[1, ]).to_numpy()
        self.diam_max =(diameters.iloc[2, ]).to_numpy()
        Number_netcdf_files= 12  #We have 12 subperiods of data for fidas1_up

        '''
        '03092019_105209', '05092019_100224', '07092019_104951', '12092019_000346', '12092019_105328',
        '16092019_104706', '18092019_093657', '18092019_104136', '22091019_114343', '25092019_075854',
                      '25092019_102154', '29092019_101147']
        '''

        # we fill psd_up values from those of the dataframe fidas1_up_lev1
        for counter in range(Number_netcdf_files):
            if counter == 0:
                psd_up = (fidas1_up_lev1[0][0].iloc[:,2:80]).to_numpy()
                pvel_up = (oper_par_fidas1_up_lev1[0][0].iloc[:,1]).to_numpy()
                puperf_up = (oper_par_fidas1_up_lev1[0][0].iloc[:,2]).to_numpy()
                tled_up = (oper_par_fidas1_up_lev1[0][0].iloc[:,3]).to_numpy()
                flor_up = (oper_par_fidas1_up_lev1[0][0].iloc[:,4]).to_numpy()
                time_vector=[(fidas1_up_lev1[0][0].index[idx+1]-fidas1_up_lev1[0][0].index[0]).total_seconds() for idx in range(len(fidas1_up_lev1[0][0].index)-1)]
                time_vector.insert(0,0)
                self.time = time_vector
                self.initial_datetime = fidas1_up_lev1[0][0].index[0]
            elif counter ==1:
                psd_up = (fidas1_up_lev1[0][1].iloc[:,2:80]).to_numpy()
                pvel_up = (oper_par_fidas1_up_lev1[0][1].iloc[:,1]).to_numpy()
                puperf_up = (oper_par_fidas1_up_lev1[0][1].iloc[:,2]).to_numpy()
                tled_up = (oper_par_fidas1_up_lev1[0][1].iloc[:,3]).to_numpy()
                flor_up = (oper_par_fidas1_up_lev1[0][1].iloc[:,4]).to_numpy()
                time_vector=[(fidas1_up_lev1[0][1].index[idx+1]-fidas1_up_lev1[0][1].index[0]).total_seconds() for idx in range(len(fidas1_up_lev1[0][1].index)-1)]
                time_vector.insert(0,0)
                self.time = time_vector
                self.initial_datetime = fidas1_up_lev1[0][1].index[0]
            elif counter == 2:
                psd_up = (fidas1_up_lev1[1][0].iloc[:,2:80]).to_numpy()
                pvel_up = (oper_par_fidas1_up_lev1[1][0].iloc[:,1]).to_numpy()
                puperf_up = (oper_par_fidas1_up_lev1[1][0].iloc[:,2]).to_numpy()
                tled_up = (oper_par_fidas1_up_lev1[1][0].iloc[:,3]).to_numpy()
                flor_up = (oper_par_fidas1_up_lev1[1][0].iloc[:,4]).to_numpy()
                time_vector=[(fidas1_up_lev1[1][0].index[idx+1]-fidas1_up_lev1[1][0].index[0]).total_seconds() for idx in range(len(fidas1_up_lev1[1][0].index)-1)]
                time_vector.insert(0,0)
                self.time = time_vector
                self.initial_datetime = fidas1_up_lev1[1][0].index[0]
            elif counter ==3:
                psd_up = (fidas1_up_lev1[1][1].iloc[:,2:80]).to_numpy()
                pvel_up = (oper_par_fidas1_up_lev1[1][1].iloc[:,1]).to_numpy()
                puperf_up = (oper_par_fidas1_up_lev1[1][1].iloc[:,2]).to_numpy()
                tled_up = (oper_par_fidas1_up_lev1[1][1].iloc[:,3]).to_numpy()
                flor_up = (oper_par_fidas1_up_lev1[1][1].iloc[:,4]).to_numpy()
                time_vector=[(fidas1_up_lev1[1][1].index[idx+1]-fidas1_up_lev1[1][1].index[0]).total_seconds() for idx in range(len(fidas1_up_lev1[1][1].index)-1)]
                time_vector.insert(0,0)
                self.time = time_vector
                self.initial_datetime = fidas1_up_lev1[1][1].index[0]
            else: #In this case the index is counter-2 because fidas1_up_lev1 contains 9 elements instead of 11. But first two contain 2 elements each
                psd_up = (fidas1_up_lev1[counter-2].iloc[:,2:80]).to_numpy()
                pvel_up = (oper_par_fidas1_up_lev1[counter-2].iloc[:,1]).to_numpy()
                puperf_up = (oper_par_fidas1_up_lev1[counter-2].iloc[:,2]).to_numpy()
                tled_up = (oper_par_fidas1_up_lev1[counter-2].iloc[:,3]).to_numpy()
                flor_up = (oper_par_fidas1_up_lev1[counter-2].iloc[:,4]).to_numpy()
                time_vector=[(fidas1_up_lev1[counter-2].index[idx+1]-fidas1_up_lev1[counter-2].index[0]).total_seconds() for idx in range(len(fidas1_up_lev1[counter-2].index)-1)]
                time_vector.insert(0,0)
                self.time = time_vector
                self.initial_datetime = fidas1_up_lev1[counter-2].index[0]

            print("Setting variables ...")
            #We put a mask to differentiate nan values
            self.timesteps = len(self.time) #number of timesteps
            self.nb_size_intervals = psd_up.shape[1]
            self.psd_up = np.ma.masked_where(np.isnan(psd_up), psd_up)
            self.pvel_up = np.ma.masked_where(np.isnan(pvel_up), pvel_up)
            self.puperf_up = np.ma.masked_where(np.isnan(puperf_up), puperf_up)
            self.tled_up = np.ma.masked_where(np.isnan(tled_up), tled_up)
            self.flor_up = np.ma.masked_where(np.isnan(flor_up), flor_up)
            print(self.psd_up.shape)
            self.write_netcdf()



if __name__ == "__main__":
    x = fidas1_up_level1a()
    x.retrieve_fidas1_up_level1adata()







    def load_fidasdown_32_def(self):

        ###FIDAS 2_DOWN_ promo data (1 value every 2min, mean 120s)
        #First I extract the intervals of the size distribution
        fidas2_down = pd.read_excel('/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/FIDAS2_DOWN/FIDASdown_32_Default.xlsx', header=0, skiprows=[1,2,3], parse_dates=[['date (begin of interval)','time (begin of interval)']])
        diameters_fidas2_down =fidas2_down.iloc[0:3,5:83]
        del fidas2_down
        diameters_fidas2_down.index = ['d_min', 'd_cent', 'd_max']
        diameters_fidas2_down.columns = [('Int_'+ str(i)) for i in range(78)]

        fidas2_down= pd.read_excel('/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/FIDAS2_DOWN/FIDASdown_32_Default.xlsx', header=0, skiprows=[1,2,3,4,5,6,7], parse_dates=[['date (begin of interval)','time (begin of interval)']])
        #~/Documents/Cristina/M_HAMID/Data_fidas_extracted_pdanalyzer/FIDAS_UP/FIDAS_UP/FIDASup_32_Default.xlsx
        #/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/FIDAS1_UP/FIDASup_32_Default.xlsx
        fidas2_down.rename(columns={'date (begin of interval)_time (begin of interval)': 'Date'}, inplace=True)  # change the name of the columns
        fidas2_down = fidas2_down.drop(fidas2_down.columns[3:5], axis=1) #Delete the 3rd and 4th columns
        fidas2_down.set_index('Date', inplace=True)  # set column 'date' to index
        fidas2_down.columns.values[2:80]=list(diameters_fidas2_down.columns)
        fidas2_down['Cn'] = fidas2_down.iloc[:,2:80].sum(axis=1)


        ###############Checks for choosing a second or the next one in the periods of the data################
        def checks_seconds(fidas2_down,sec1,sec2):
            mask_1 = (fidas2_down.index.second == sec1) #Checking first second
            period_second1=fidas2_down[mask_1]
            mask_2 = (fidas2_down.index.second == sec2) #Checking second second
            period_second2=fidas2_down[mask_2]
            max_len=max(len(period_second1),len(period_second2))
            if max_len==len(period_second1):
                seconds_chosen=sec1
            else:
                seconds_chosen=sec2
            #other seconds
            mask_others = (fidas1_up.index.second != sec1) & (fidas1_up.index.second != sec2)
            period_others=fidas1_up[mask_others] #len(period_dif)=23
            print('There are '+ str(len(period_second1))+' values of second '+str(sec1))
            print('There are '+ str(len(period_second2))+' values of second '+str(sec2))
            print('There are '+ str(len(period_others))+' values of other seconds')
            print('We select '+ str(seconds_chosen))
            min_dif=period_others.index.minute #checking the minutes of the strange seconds
            if (fidas1_up.index.minute[0]%2 !=0):
                m="odd"
                print("Period with odd(impar) minutes")
                mask_stmin= (fidas1_up.index.second != sec1) & (fidas1_up.index.second != sec2) & (fidas1_up.index.minute%2 ==0)
                min_even = fidas1_up[mask_stmin]# even=par --> num%2 == 0    odd=impar --> num%2 != 0
                if (len(min_even) !=0):
                    print('Take care there are ' +str(len(min_even))+ ' even minutes in this period')
                    print(min_even)
            else:
                m="even"
                print("Period with even(par) minutes")
                mask_stmin = (fidas1_up.index.second != sec1) & (fidas1_up.index.second != sec2) & (fidas1_up.index.minute%2 !=0)
                min_odd = fidas1_up[mask_stmin]# even=par --> num%2 == 0    odd=impar --> num%2 != 0
                odd = np.where(min_dif % 2 != 0)  # even=par --> num%2 == 0    odd=impar --> num%2 != 0
                if (len(min_odd) !=0):
                    print('Take care there are ' +str(len(min_odd))+ ' odd minutes in this period')
                    print(min_odd)

            return seconds_chosen, mask_stmin
        ############################################################

        # Periods for data from fidas1_up
        fidas1_up_per1 = fidas1_up.loc['2019-09-03 10:50:23':'2019-09-07 09:44:24']  # second 24, even min
        fidas1_up_per2 = fidas1_up.loc['2019-09-07 10:47:52':'2019-09-12 10:37:52']  # second 51, odd min
        fidas1_up_per3 = fidas1_up.loc['2019-09-12 10:51:33':'2019-09-16 10:33:33']  # second 33, odd min
        fidas1_up_per4 = fidas1_up.loc['2019-09-16 10:45:11':'2019-09-18 09:25:11']  # second 11, odd min
        fidas1_up_per5 = fidas1_up.loc['2019-09-18 09:35:01':'2019-09-18 10:27:02']  # second 2, odd min
        fidas1_up_per6 = fidas1_up.loc['2019-09-18 10:39:41':'2019-09-22 11:29:42']  # second 41, odd min
        fidas1_up_per7 = fidas1_up.loc['2019-09-22 11:41:48':'2019-09-25 07:49:48']  # second 48, odd min
        fidas1_up_per8 = fidas1_up.loc['2019-09-25 07:56:59':'2019-09-25 09:46:59']  # second 59, even min
        fidas1_up_per9 = fidas1_up.loc['2019-09-25 10:19:59':'2019-09-29 09:53:58']  # second 59, odd min
        fidas1_up_per10 = fidas1_up.loc['2019-09-29 10:09:51':'2019-10-01 08:41:51']  # second 52, odd min

        fidas1_up_periods=[fidas1_up_per1,fidas1_up_per2,fidas1_up_per3,fidas1_up_per4,fidas1_up_per5,fidas1_up_per6,fidas1_up_per7,fidas1_up_per8,fidas1_up_per9,fidas1_up_per10]
        fidas1_up_secs=list(range(10)  )#list with the seconds chosen for each period
        fidas1_up_strange_min=list(range(10)) #list with the masks that let us identify the strange minutes

        print("Period 1: 2019-09-03 10:50:23 : 2019-09-07 09:44:24")
        fidas1_up_secs[0],fidas1_up_strange_min[0]= checks_seconds(fidas1_up_per1, 23, 24)
        print("Period 2: 2019-09-07 10:47:52 : 2019-09-12 10:37:52")
        fidas1_up_secs[1],fidas1_up_strange_min[1]= checks_seconds(fidas1_up_per2, 51, 52)
        print("Period 3: 2019-09-12 10:51:33 : 2019-09-16 10:33:33")
        fidas1_up_secs[2],fidas1_up_strange_min[2]= checks_seconds(fidas1_up_per3, 33, 34)
        print("Period 4: 2019-09-16 10:45:11 : 2019-09-18 09:25:11")
        fidas1_up_secs[3],fidas1_up_strange_min[3]= checks_seconds(fidas1_up_per4, 10, 11)
        print("Period 5: 2019-09-18 09:35:01 : 2019-09-18 10:27:02")
        fidas1_up_secs[4],fidas1_up_strange_min[4]= checks_seconds(fidas1_up_per5, 1, 2)
        print("Period 6: 2019-09-18 10:39:41 : 2019-09-22 11:29:42")
        fidas1_up_secs[5],fidas1_up_strange_min[5]= checks_seconds(fidas1_up_per6, 41, 42)
        print("Period 7: 2019-09-22 11:41:48 : 2019-09-25 07:49:48")
        fidas1_up_secs[6],fidas1_up_strange_min[6]= checks_seconds(fidas1_up_per7, 48, 49)
        print("Period 8: 2019-09-25 07:56:59 : 2019-09-25 09:46:59")
        fidas1_up_secs[7],fidas1_up_strange_min[7]= checks_seconds(fidas1_up_per8, 59, 0)
        print("Period 9: 2019-09-25 10:19:59 : '2019-09-29 09:53:58")
        fidas1_up_secs[8],fidas1_up_strange_min[8]= checks_seconds(fidas1_up_per9, 58, 59)
        print("Period 10: 2019-09-29 10:09:51 : 2019-10-01 08:41:51")
        fidas1_up_secs[9],fidas1_up_strange_min[9]= checks_seconds(fidas1_up_per10, 51, 52)


        def adjust_timestamp(n_period,fidas1_up,sec_chosen, strange_min):
            #n_period= number of the period. There are 10
            # strange_min= mask with strange minutes in that period
            # sec_chosen= second most common in that period
            #Change the values of the seconds that differ from the most common value (sec_chosen)
            fidas1_up.index = fidas1_up.index.map(lambda x: x.replace(second=sec_chosen))

            #We change the values of the minutes that do not follow the regular timestamp
            for counter, value in enumerate(fidas1_up.index):
                if strange_min[counter]==True:
                    new_val=(fidas1_up.index.minute[counter-1])+2
                    if new_val==59: #if new minute is 59 we have to subtract 1h to the hour value in the index
                        hour_new_val=(fidas1_up.index.hour[counter])-1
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

                    fidas1_up.index.values[counter] = value

            #Check there is not repeated timestamps
            if len(fidas1_up.loc[fidas1_up.index.duplicated(keep=False)]) ==0:
                print("There are not repeated timestamps")
            else:
                print("There are "+ str(len(fidas1_up.loc[fidas1_up.index.duplicated(keep=False)]))+" repeated timestamps")
            print(fidas1_up.loc[fidas1_up.index.duplicated(keep=False)])

            # Filling the gaps with NaN
            fidas1_up = fidas1_up.reindex(pd.date_range(start=fidas1_up.index[0], end=fidas1_up.index[-1],freq='120s'))


            if n_period==1:
                fidas1_up_sub1 = fidas1_up.loc['2019-09-03 10:50:24':'2019-09-05 09:58:24']  # Subtract 15s
                fidas1_up_sub1.index = fidas1_up_sub1.index - timedelta(seconds=15)
                fidas1_up_sub2 = fidas1_up.loc['2019-09-05 10:00:24':'2019-09-07 09:44:24']  # Add 0s
                fidas1_up=[fidas1_up_sub1,fidas1_up_sub2]

            elif n_period==2:
                fidas1_up_sub3 = fidas1_up.loc['2019-09-07 10:47:51':'2019-09-11 23:59:51']  # Add 0s
                fidas1_up_sub4 = fidas1_up.loc['2019-09-12 00:01:51':'2019-09-12 10:37:51']  # Subtract 5s
                fidas1_up_sub4.index = fidas1_up_sub4.index - timedelta(seconds=5)
                fidas1_up=[fidas1_up_sub3,fidas1_up_sub4]

            else:
                fidas1_up.index = fidas1_up.index - timedelta(seconds=5)  # Subtract 5s

            return fidas1_up


        fidas1_up_lev1=list(range(10))
        n_period = list(range(1, 11))
        for idx, sec_chosen in enumerate(fidas1_up_secs):
            fidas1_up_lev1[idx]=adjust_timestamp(n_period[idx],fidas1_up_periods[idx], sec_chosen, fidas1_up_strange_min[idx])


        return fidas1_up_lev1,diameters


    fidas1_up_lev1, diameters= load_fidasup_32_def()



    def load_oper_par_fidasup(self):
        ###Operating parameters from FIDAS 1_UP_ promo data (1 value every 2min, mean 120s)
        # First I extract the intervals of the size distribution
        oper_par_fidas1_up = pd.read_excel('/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/FIDAS1_UP/Operating_parametersFIDASup.xlsx', header=3, parse_dates=[['20384  intervals of 1 s date', 'time']])
        oper_par_fidas1_up.rename(columns={'20384  intervals of 1 s date_time': 'Date'}, inplace=True)  #change the name of the columns
        oper_par_fidas1_up = oper_par_fidas1_up.drop(oper_par_fidas1_up.columns[1:3], axis=1) #Delete the 2nd and 3rd columns
        oper_par_fidas1_up.set_index('Date', inplace=True)  # set column 'date' to index


        ###############Checks for choosing a second or the next one in the periods of the data################
        def checks_seconds(fidas1_up,sec1,sec2):
            mask_1 = (fidas1_up.index.second == sec1) #Checking first second
            period_second1=fidas1_up[mask_1]  #len(period_23)=1331
            mask_2 = (fidas1_up.index.second == sec2) #Checking second second
            period_second2=fidas1_up[mask_2]  #len(period_24)=1494
            max_len=max(len(period_second1),len(period_second2))
            if max_len==len(period_second1):
                seconds_chosen=sec1
            else:
                seconds_chosen=sec2
            #other seconds
            mask_others = (fidas1_up.index.second != sec1) & (fidas1_up.index.second != sec2)
            period_others=fidas1_up[mask_others] #len(period_dif)=23
            print('There are '+ str(len(period_second1))+' values of second '+str(sec1))
            print('There are '+ str(len(period_second2))+' values of second '+str(sec2))
            print('There are '+ str(len(period_others))+' values of other seconds')
            print('We select '+ str(seconds_chosen))
            min_dif=period_others.index.minute #checking the minutes of the strange seconds
            if (fidas1_up.index.minute[0]%2 !=0):
                m="odd"
                print("Period with odd(impar) minutes")
                mask_stmin= (fidas1_up.index.second != sec1) & (fidas1_up.index.second != sec2) & (fidas1_up.index.minute%2 ==0)
                min_even = fidas1_up[mask_stmin]# even=par --> num%2 == 0    odd=impar --> num%2 != 0
                if (len(min_even) !=0):
                    print('Take care there are ' +str(len(min_even))+ ' even minutes in this period')
                    print(min_even)
            else:
                m="even"
                print("Period with even(par) minutes")
                mask_stmin = (fidas1_up.index.second != sec1) & (fidas1_up.index.second != sec2) & (fidas1_up.index.minute%2 !=0)
                min_odd = fidas1_up[mask_stmin]# even=par --> num%2 == 0    odd=impar --> num%2 != 0
                odd = np.where(min_dif % 2 != 0)  # even=par --> num%2 == 0    odd=impar --> num%2 != 0
                if (len(min_odd) !=0):
                    print('Take care there are ' +str(len(min_odd))+ ' odd minutes in this period')
                    print(min_odd)

            return seconds_chosen, mask_stmin
        ############################################################

        # Periods for data from fidas1_up
        oper_par_fidas1_up_per1 = oper_par_fidas1_up.loc['2019-09-03 10:52:23':'2019-09-07 09:46:24']  # second 24, even min
        oper_par_fidas1_up_per2 = oper_par_fidas1_up.loc['2019-09-07 10:49:52':'2019-09-12 10:39:52']  # second 51, odd min
        oper_par_fidas1_up_per3 = oper_par_fidas1_up.loc['2019-09-12 10:53:33':'2019-09-16 10:35:33']  # second 33, odd min
        oper_par_fidas1_up_per4 = oper_par_fidas1_up.loc['2019-09-16 10:47:11':'2019-09-18 09:27:11']  # second 11, odd min
        oper_par_fidas1_up_per5 = oper_par_fidas1_up.loc['2019-09-18 09:37:01':'2019-09-18 10:29:02']  # second 2, odd min
        oper_par_fidas1_up_per6 = oper_par_fidas1_up.loc['2019-09-18 10:41:41':'2019-09-22 11:31:42']  # second 41, odd min
        oper_par_fidas1_up_per7 = oper_par_fidas1_up.loc['2019-09-22 11:43:48':'2019-09-25 07:51:48']  # second 48, odd min
        oper_par_fidas1_up_per8 = oper_par_fidas1_up.loc['2019-09-25 07:58:59':'2019-09-25 09:48:59']  # second 59, even min
        oper_par_fidas1_up_per9 = oper_par_fidas1_up.loc['2019-09-25 10:21:59':'2019-09-29 09:55:58']  # second 59, odd min
        oper_par_fidas1_up_per10 = oper_par_fidas1_up.loc['2019-09-29 10:11:51':'2019-10-01 08:43:51']  # second 52, odd min

        oper_par_fidas1_up_periods=[oper_par_fidas1_up_per1,oper_par_fidas1_up_per2,oper_par_fidas1_up_per3,oper_par_fidas1_up_per4,oper_par_fidas1_up_per5,oper_par_fidas1_up_per6,oper_par_fidas1_up_per7,oper_par_fidas1_up_per8,oper_par_fidas1_up_per9,oper_par_fidas1_up_per10]
        oper_par_fidas1_up_secs=list(range(10)  )#list with the seconds chosen for each period
        oper_par_fidas1_up_strange_min=list(range(10)) #list with the masks that let us identify the strange minutes

        print("Period 1: 2019-09-03 10:52:23':'2019-09-07 09:46:24")
        oper_par_fidas1_up_secs[0],oper_par_fidas1_up_strange_min[0]= checks_seconds(oper_par_fidas1_up_per1, 23, 24)
        print("Period 2: 2019-09-07 10:49:52':'2019-09-12 10:39:52")
        oper_par_fidas1_up_secs[1],oper_par_fidas1_up_strange_min[1]= checks_seconds(oper_par_fidas1_up_per2, 51, 52)
        print("Period 3: 2019-09-12 10:53:33':'2019-09-16 10:35:33")
        oper_par_fidas1_up_secs[2],oper_par_fidas1_up_strange_min[2]= checks_seconds(oper_par_fidas1_up_per3, 33, 34)
        print("Period 4: 2019-09-16 10:47:11':'2019-09-18 09:27:11")
        oper_par_fidas1_up_secs[3],oper_par_fidas1_up_strange_min[3]= checks_seconds(oper_par_fidas1_up_per4, 10, 11)
        print("Period 5: 2019-09-18 09:37:01':'2019-09-18 10:29:0")
        oper_par_fidas1_up_secs[4],oper_par_fidas1_up_strange_min[4]= checks_seconds(oper_par_fidas1_up_per5, 1, 2)
        print("Period 6: 2019-09-18 10:41:41 : 2019-09-22 11:31:42")
        oper_par_fidas1_up_secs[5],oper_par_fidas1_up_strange_min[5]= checks_seconds(oper_par_fidas1_up_per6, 41, 42)
        print("Period 7: 2019-09-22 11:43:48 : 2019-09-25 07:51:48")
        oper_par_fidas1_up_secs[6],oper_par_fidas1_up_strange_min[6]= checks_seconds(oper_par_fidas1_up_per7, 48, 49)
        print("Period 8: 2019-09-25 07:58:59 : 2019-09-25 09:48:59")
        oper_par_fidas1_up_secs[7],oper_par_fidas1_up_strange_min[7]= checks_seconds(oper_par_fidas1_up_per8, 59, 0)
        print("Period 9: 2019-09-25 10:21:59 : '2019-09-29 09:55:58")
        oper_par_fidas1_up_secs[8],oper_par_fidas1_up_strange_min[8]= checks_seconds(oper_par_fidas1_up_per9, 58, 59)
        print("Period 10: 2019-09-29 10:11:51 : 2019-10-01 08:43:51")
        oper_par_fidas1_up_secs[9],oper_par_fidas1_up_strange_min[9]= checks_seconds(oper_par_fidas1_up_per10, 51, 52)


        def adjust_timestamp(n_period,fidas1_up,sec_chosen, strange_min):
            #n_period= number of the period. There are 10
            # strange_min= mask with strange minutes in that period
            # sec_chosen= second most common in that period
            #Change the values of the seconds that differ from the most common value (sec_chosen)
            fidas1_up.index = fidas1_up.index.map(lambda x: x.replace(second=sec_chosen))

            #We change the values of the minutes that do not follow the regular timestamp
            for counter, value in enumerate(fidas1_up.index):
                if strange_min[counter]==True:
                    new_val=(fidas1_up.index.minute[counter-1])+2
                    if new_val==59: #if new minute is 59 we have to subtract 1h to the hour value in the index
                        hour_new_val=(fidas1_up.index.hour[counter])-1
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

                    fidas1_up.index.values[counter] = value

            #Check there is not repeated timestamps
            if len(fidas1_up.loc[fidas1_up.index.duplicated(keep=False)]) ==0:
                print("There are not repeated timestamps")
            else:
                print("There are "+ str(len(fidas1_up.loc[fidas1_up.index.duplicated(keep=False)]))+" repeated timestamps")
            print(fidas1_up.loc[fidas1_up.index.duplicated(keep=False)])

            # Filling the gaps with NaN
            fidas1_up = fidas1_up.reindex(pd.date_range(start=fidas1_up.index[0], end=fidas1_up.index[-1],freq='120s'))


            if n_period==1:
                fidas1_up_sub1 = fidas1_up.loc['2019-09-03 10:52:24':'2019-09-05 10:00:24']  # Subtract 15s
                fidas1_up_sub1.index = fidas1_up_sub1.index - timedelta(seconds=15)

                fidas1_up_sub2 = fidas1_up.loc['2019-09-05 10:02:24':'2019-09-07 09:46:24']  # Add 0s
                fidas1_up=[fidas1_up_sub1,fidas1_up_sub2]

            elif n_period==2:
                fidas1_up_sub3 = fidas1_up.loc['2019-09-07 10:49:51':'2019-09-12 00:01:51']  # Add 0s

                fidas1_up_sub4 = fidas1_up.loc['2019-09-12 00:03:51':'2019-09-12 10:39:51']  # Subtract 5s
                fidas1_up_sub4.index = fidas1_up_sub4.index - timedelta(seconds=5)
                fidas1_up=[fidas1_up_sub3,fidas1_up_sub4]

            else:
                fidas1_up.index = fidas1_up.index - timedelta(seconds=5)  # Subtract 5s

            return fidas1_up


        oper_par_fidas1_up_lev1=list(range(10))
        n_period = list(range(1, 11))
        for idx, sec_chosen in enumerate(oper_par_fidas1_up_secs):
            oper_par_fidas1_up_lev1[idx]=adjust_timestamp(n_period[idx],oper_par_fidas1_up_periods[idx], sec_chosen, oper_par_fidas1_up_strange_min[idx])

        return oper_par_fidas1_up_lev1

    oper_par_fidas1_up_lev1=load_oper_par_fidasup()
















###FIDAS 2_DOWN_ promo data (1 value every 2min, mean 120s)
fidas2_down= pd.read_excel('/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/FIDAS2_DOWN/FIDASdown_32_Default.xlsx', header=0, skiprows=[1,2,3,4,5,6,7], parse_dates=[['date (begin of interval)','time (begin of interval)']])
#~/Documents/Cristina/M_HAMID/Data_fidas_extracted_pdanalyzer/FIDAS_DOWN/FIDAS_DOWN/FIDASdown_32_Default.xlsx
#/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/FIDAS2_DOWN/FIDASdown_32_Default.xlsx
fidas2_down.rename(columns={'date (begin of interval)_time (begin of interval)': 'Date'}, inplace=True)  # change the name of the columns
fidas2_down = fidas2_down.drop(fidas2_down.columns[3:5], axis=1) #Delete the 3rd and 4th columns
fidas2_down.set_index('Date', inplace=True)  # set column 'date' to index
fidas2_down.columns.values[2:80]=list(diameters.columns)
fidas2_down['Cn'] = fidas2_down.iloc[:,2:80].sum(axis=1)
#1st period from 3/09/2019 10:50:23 until 7/09/2019 9:44:24
fidas2_down=fidas2_down.loc['2019-09-03 10:50:09':'2019-09-07 09:46:10']

###############Checks for the first period################
#second 9
mask = (fidas2_down.index.second == 9)
period_9=fidas2_down[mask]  #len(period_9)=1365
#second 10
mask = (fidas2_down.index.second == 10)
period_10=fidas2_down[mask]  #len(period_10)=1439
#other seconds
mask = (fidas2_down.index.second != 9) & (fidas2_down.index.second != 10)
period_dif=fidas2_down[mask] #len(period_dif)=45

min_dif=period_dif.index.minute
odd=np.where(min_dif%2 != 0)     #even=par --> num%2 == 0    odd=impar --> num%2 != 0
print(min_dif[odd]) #There are no odd values in the minutes, all of them are even

del period_dif,period_9,period_10,mask,min_dif
############################################################

#exchange 9 and others values for 10
fidas2_down.index = fidas2_down.index.map(lambda x: x.replace(second=10)) #there are 1365 values of 9s and 1439 values of 10s so we change all the 9 s to 10s

#Check there is not repeated timestamps
print(fidas2_down.loc[fidas2_down.index.duplicated(keep=False)])

# Filling the gaps with NaN
fidas2_down = fidas2_down.reindex(pd.date_range(start=fidas2_down.index[0], end=fidas2_down.index[-1],freq='120s'))

#We split the first period into two subperiods
fidas2_down_sub1=fidas2_down.loc['2019-09-03 10:50:10':'2019-09-05 09:58:10']
fidas2_down_sub1.index = fidas2_down_sub1.index - timedelta(seconds=15)

fidas2_down_sub2=fidas2_down.loc['2019-09-05 10:00:10':'2019-09-07 09:46:10']
fidas2_down_sub2.index = fidas2_down_sub2.index + timedelta(seconds=5)

