#!/usr/bin/env python
##Program to write psd_upper level2 15min avg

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

#We create 2 netcdf files one for fidas1 and another one for fidas2 during the period:
#1/10/2019 00:00:00 to 2/10/2019 08:00:00 UTC
#This script creates file for fidas1
#During this period both fidas where placed at the same height: 1.69m
#Attention!!! We do not know exactly at what time they started to be at the same height. It seems it was around 10h (local time) of 1/10/2019
#While comparing the data of fidas 1 and fidas 2 we observed some peaks that seems to be wrong
# We remove the peaks at 15:35h, 15:37, 15:39 and 15:43h on 1/10/2019 and at 07:59:50h on 2/10/2019

class fidas1_same_height_level2_avg15(object):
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
        self.psd_fidas1_15avg = None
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
            'psd_fidas1_15avg': {
                'dims': ('time', 'nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'cm-3',
                    'height_above_ground_level': '1.69 m',
                    'instrument': 'fine dust measurement device Fidas® 200 S',
                    'long_name': "15-minute weighted average particle size distribution of number concentration of fidas1",
                },
                'val': self.psd_fidas1_15avg,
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


    def write_subperiod_var(self, ncvar, outdir):
        #ncvar is defined inside the function write_netcdf example: psd_fidas1_15avg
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
        fname = os.path.join(outdir, "%s_%s_filtered.nc" % (ncvar, self.initial_datetime.strftime('%Y%m%d_%H%M%S')))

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

        if (ncvar == 'psd_fidas1_15avg'): #this is to save psd_fidas1_15avg, diam_min, diam_mean and diam_max in the same file
            psd_vars = list(nc_vars.keys())[0:4]
            for var_psd in psd_vars:
                if var_psd != 'psd_fidas1_15avg':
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


    def write_netcdf(self):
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
            self.write_subperiod_var(ncvar, outdir)


    def load_fidas_sinc(self):
        """Function to read and process the data contained in FIDAS1_Sinc.xlsx and FIDAS2_Sinc.xlsx"""

        def read_promo_files_extracted(path):
            fidas1_up = pd.read_excel(path,
                                      header=0, skiprows=range(1, 69),
                                      parse_dates=[['date (begin of interval)', 'time (begin of interval)']])

            fidas1_up.rename(columns={'date (begin of interval)_time (begin of interval)': 'Date'},
                             inplace=True)  # change the name of the columns
            fidas1_up = fidas1_up.drop(fidas1_up.columns[1:5], axis=1)  # Delete the 3rd and 4th columns
            fidas1_up = fidas1_up.drop(fidas1_up.columns[79:162],
                                       axis=1)  # Delete last columns containing accumulated sum of psd
            fidas1_up.set_index('Date', inplace=True)  # set column 'date' to index
            fidas1_up = fidas1_up.iloc[:, :-1]
            # Dropping last n rows using drop
            fidas1_up.drop(fidas1_up.tail(1).index, inplace=True)
            aux_date = pd.to_datetime(fidas1_up.index, format='%Y-%m-%d %H:%M:%S').strftime('%Y-%d-%m %H:%M:%S')
            fidas1_up.reset_index(drop=True, inplace=True)
            fidas1_up.index = pd.to_datetime(aux_date, format='%Y-%m-%d %H:%M:%S')

            return fidas1_up


        ###############Checks for choosing the second most repeated in the timestamp ################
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
                mask_stmin = (fidas1_up.index.minute % 2 == 0)
                #mask_stmin= (fidas1_up.index.second != sec1) & (fidas1_up.index.second != sec2) & (fidas1_up.index.minute%2 ==0)
                min_even = fidas1_up[mask_stmin]# even=par --> num%2 == 0    odd=impar --> num%2 != 0
                if (len(min_even) !=0):
                    print('Take care there are ' +str(len(min_even))+ ' even minutes in this period')
                    print(min_even)
            else:
                m="even"
                print("Period with even(par) minutes")
                mask_stmin = (fidas1_up.index.minute%2 !=0)
                #mask_stmin = (fidas1_up.index.second != sec1) & (fidas1_up.index.second != sec2) & (fidas1_up.index.minute%2 !=0)
                min_odd = fidas1_up[mask_stmin]# even=par --> num%2 == 0    odd=impar --> num%2 != 0
                odd = np.where(min_dif % 2 != 0)  # even=par --> num%2 == 0    odd=impar --> num%2 != 0
                if (len(min_odd) !=0):
                    print('Take care there are ' +str(len(min_odd))+ ' odd minutes in this period')
                    print(min_odd)

            return seconds_chosen, mask_stmin
        ############################################################

        def adjust_timestamp(fidas1_up,sec_chosen, strange_min):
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

            return fidas1_up

        def psd_avg15_fidas(fidas_dataframe):
            psd_dataframe_test = fidas_dataframe
            ini_period = datetime((psd_dataframe_test.index[0]).year, (psd_dataframe_test.index[0]).month,
                                  (psd_dataframe_test.index[0]).day, (psd_dataframe_test.index[0]).hour,
                                  15 * ((psd_dataframe_test.index[0]).minute // 15))
            initial_period = ini_period #+ timedelta(minutes=15)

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
                    if (initial_time.minute == 0 and initial_time.second == 0) or (initial_time.minute == 30 and initial_time.second == 0):
                        subset = psd_dataframe_test[(initial_time + timedelta(minutes=1)):(end_time + timedelta(minutes=1))]
                    elif initial_time.minute == 16 or initial_time.minute == 46:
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
                    if (initial_time.minute == 15 and initial_time.second == 0) or (initial_time.minute == 45 and initial_time.second == 0):
                        subset = psd_dataframe_test[(initial_time + timedelta(minutes=1)):(end_time + timedelta(minutes=1))]
                    elif initial_time.minute == 15 or initial_time.minute == 45:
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
            return psd_15min_avg

        #First I extract the intervals of the size distribution
        fidas1 = pd.read_excel('/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/original_files/fidas1_up/FIDAS1_Sinc.xlsx', header=0, skiprows=[1,2,3], parse_dates=[['date (begin of interval)','time (begin of interval)']])
        diameters =fidas1.iloc[0:3,5:83]
        del fidas1
        diameters.index = ['d_min', 'd_cent', 'd_max']
        diameters.columns = [('Int_'+ str(i)) for i in range(78)]

        #####FIDAS1######
        path_fidas1_promo = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/original_files/fidas1_up/FIDAS1_Sinc.xlsx'
        fidas1 = read_promo_files_extracted(path_fidas1_promo)
        #fidas1['Cn'] = fidas1.iloc[:, 0:78].sum(axis=1)
        fidas1.index = fidas1.index - timedelta(seconds=2)  # Substract 2s to adjust with compact time
        # We add two minutes because in the original file the timestamp indicates the time of the beginning of the interval
        # We want to have the end of the interval
        fidas1.index = fidas1.index + timedelta(seconds=120)  # Add 2min= 120s

        # We remove data before 10UTC because fidas were not at the same height
        fidas1 = fidas1.loc['2019-10-01 10:00:00':'2019-10-02 08:02:00']
        # We remove the peaks at 15:35h, 15:37, 15:39 and 15:43h on 1/10/2019 and at 07:59:50h on 2/10/2019
        fidas1.iloc[-2] = np.nan
        fidas1.iloc[167:172] = np.nan

        seconds_chosen_fidas1, mask_stmin_fidas1 = checks_seconds(fidas1,49,50)
        fidas1 = adjust_timestamp(fidas1,seconds_chosen_fidas1, mask_stmin_fidas1)
        psd_15min_avg_fidas1 = psd_avg15_fidas(fidas1)

        return psd_15min_avg_fidas1, diameters

    def retrieve_fidas1_same_height_level2data_avg15(self):
        """ This function calls the functions defined above, assign values to the netcdf variables and creating netcdf files """

        ### We open all the netcdf files of the campaign and save each one in one element of a list (array of arrays)
        psd_15min_avg_fidas1, diameters = self.load_fidas_sinc()
        self.diam_min =(diameters.iloc[0, ]).to_numpy()
        self.diam_mean = (diameters.iloc[1, ]).to_numpy()
        self.diam_max =(diameters.iloc[2, ]).to_numpy()

        # we fill psd_up values from those of psd_15min_avg_fidas1
        time_vector = [(psd_15min_avg_fidas1.index[idx + 1] - psd_15min_avg_fidas1.index[0]).total_seconds() for idx
                       in range(len(psd_15min_avg_fidas1.index) - 1)]
        time_vector.insert(0, 0)
        self.time = time_vector
        self.initial_datetime = psd_15min_avg_fidas1.index[0]

        psd_15min_avg_fidas1 = psd_15min_avg_fidas1.to_numpy()
        print("Setting variables ...")
        #We put a mask to differentiate nan values
        self.timesteps = len(self.time) #number of timesteps
        self.nb_size_intervals = psd_15min_avg_fidas1.shape[1]
        self.psd_fidas1_15avg = np.ma.masked_where(np.isnan(psd_15min_avg_fidas1), psd_15min_avg_fidas1)
        print(self.psd_fidas1_15avg.shape)
        self.write_netcdf()



if __name__ == "__main__":
    x = fidas1_same_height_level2_avg15()
    x.retrieve_fidas1_same_height_level2data_avg15()

