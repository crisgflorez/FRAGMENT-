#!/usr/bin/env python

import pandas as pd
import numpy as np
import netCDF4 as nc4
from netCDF4 import Dataset as nc
from io import StringIO
from datetime import datetime
import os.path
from glob import glob
import pytz
import datetime
from datetime import datetime
from datetime import timedelta
from calendar import monthrange
import math
from Open_netcdf_files import open_datalogger_netcdf
from collections import OrderedDict
from wind_direction_mean_functions import wind_components, wind_direction, mean_sdir, hor_wspd
import itertools
from itertools import groupby
from operator import itemgetter

#We create a netcdf file for the whole campaign

class datalogger2_level1b(object):
    """ Class to format data from the campaigns in FRAGMENT """

    #magic method to initiate object
    def __init__(self, curdate=None, frequency='0.02S'):
        """ Initialize variables """
        #curdate is specified outside the class. For data of Morocco curdate=['20190902', '20191001']
        self.curdate = curdate or [(pd.datetime.now()-pd.Timedelta(days=1)).strftime("%Y%m%d")]
        #Frequency of the data, in our case 1s
        self.frequency = frequency
        #Directory where we want to save the netcdf files
        self.out_dir = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b'

        #File that contains the latitude, longitude and atitude of each instrument
        self.st_file = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_usb/GARMINS/Instrumentation_ElBour_2019_FRAGMENT.xlsx'

        #Name of the variables of the class datalogger2_level1a
        self.st_lons = 'Longitude(decimal_degrees)'
        self.st_lats = 'Latitude(decimal_degrees)'
        self.st_alts = 'Elevation(meters)'

        #Names of the variables in the level1a
        ###CSAT3B_1 1430 height:3m CPI connection
        self.u03_var = 'u03'
        self.v03_var = 'v03'


        ###CSAT3B_2 1180 height:1m SDM connection
        self.u01_var = 'u01'
        self.v01_var = 'v01'


        #Initialization of the value of each variable
        self.lon = None
        self.lat = None
        self.alt = None
        self.u03 = None
        self.v03 = None
        self.u01 = None
        self.v01 = None

        self.time = None
        self.station_name = 'El_Bour'
        self.station = 1 #because there is only one station

        #For invalid values we put -9999
        self.fillval = -9999

        #We create a timestamp for the whole period of the campaign (2nd sept to 1st oct 2019) --> This is valid for creating files per month
        #self.timesteps = pd.date_range('%s 17:59:28' % current_date[0], '%s 08:00:00' % current_date[-1], freq='1S')

        #We create a timestamp from 2nd sept 00:00:00 UTC to 1st Oct 23:59:59UTC --> This is valid for creating a netcdf for the whole campaign
        self.timesteps = pd.date_range('%s 00:00:00.00' % current_date[0], '20191001 23:59:59.98', freq='20L')
        #Number of timesteps
        self.t_steps = len(self.timesteps)
        self.period = self.frequency[-1]
        #self.timesteps = pd.date_range('%s 00:00:00' % self.curdate[0], '20191031 23:59:59', freq=self.frequency)
        #pd.date_range('%s 00:00:00' % self.curdate[0], '20191031 23:59:59', tz='UTC', freq=self.frequency)
        #pd.date_range('20190902 17:59:28', %s 08:00:00' % self.curdate[-1], freq='1S')


    #we specify the dimensions of each netcdf file
    def _nc_dims(self):
        return {
            'time': None,
            'station': self.station,
            'strlen': 80,
        }


    # Here we define all the variables of datalogger1 for which there will be a netcdf file
    def _nc_vars(self):
        return {
            'u01': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'ms-1',
                    'height_above_ground level': '1 m',
                    'instrument': 'CSAT3B 3-D Sonic Anemometer with Integrated Electronics (Campbell Scientific) -SDM connection',
                    'long_name': "u wind component",
                },
                'val': self.u01,
            },
            'u03': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'ms-1',
                    'height_above_ground level': '3 m',
                    'instrument': 'CSAT3B 3-D Sonic Anemometer with Integrated Electronics (Campbell Scientific) -CPI connection',
                    'long_name': "u wind component",
                },
                'val': self.u03,
            },
            'v01': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'ms-1',
                    'height_above_ground level': '1 m',
                    'instrument': 'CSAT3B 3-D Sonic Anemometer with Integrated Electronics (Campbell Scientific) -SDM connection',
                    'long_name': "v wind component",
                },
                'val': self.v01,
            },
            'v03': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'ms-1',
                    'height_above_ground level': '3 m',
                    'instrument': 'CSAT3B 3-D Sonic Anemometer with Integrated Electronics (Campbell Scientific) -CPI connection',
                    'long_name': "v wind component",
                },
                'val': self.v03,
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
                    'units': "every 0.02s (50Hz) since '%s' UTC",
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


    def write_monthly_var(self, mon, ncvar, outdir):
        #mon is defined inside the function write_netcdf and has the form of: ['201909']
        #ncvar is defined inside the function write_netcdf example: RH
        #outdir is defined inside the function write_netcdf

        """ Write NetCDF4 zipped files according to standards """
        print('estoy en write_monthly_var')
        nc_dims = self._nc_dims()
        nc_vars = self._nc_vars()
        cm_vars = self._cm_vars()
        cm_vars.update(self._st_vars())

        #THE FOLLOWING COMMENTED LINES ARE NEEDED FOR CREATING 1 FILE PER MONTH
        #BUT NOT FOR 1 FILE FOR THE WHOLE CAMPAIGN
        # set the first day of following month
        #mon is defined inside the function write_netcdf mon = ['201909', '201910']
        #mon1 = (pd.datetime.strptime(mon, '%Y%m') + pd.Timedelta(days=31)).strftime('%Y%m')
        # timestemps for whole month
        #m_timesteps = pd.date_range(mon+'01', mon1+'01', freq=self.frequency)[:-1]
        # indices of the begining and end of the month in the timesteps of the campaign
        #indices desde el principio de timesteps (2sept) hasta el 30 sept
        # slices according data timesteps
        #ts_slices = self.timesteps.slice_indexer(m_timesteps[0], m_timesteps[-1])
        #indices of the start and end day of the campaign in the timestamp of the selected month
        #indices dentro del mes de sept completo desde el dia 2 hasta el último dia de ese mes
        #mts_slices = m_timesteps.slice_indexer(self.timesteps[0], self.timesteps[-1])



        #We specify the dimensions of the time in the netcdf file
        #nc_dims['time'] = m_timesteps.size #This is for 1 file per month
        nc_dims['time'] = self.timesteps.size #This is for 1 file for the whole campaign
        cm_vars['time']['val'] = np.arange(0,(0+ float(self.frequency[:-1]) *nc_dims['time']),float(self.frequency[:-1]))
        #cm_vars['time']['attrs']['units'] = cm_vars['time']['attrs']['units']\
        #        % (m_timesteps[0].strftime('%Y-%m-%d %H:%M:%S'))  #This is for 1 file per month
        cm_vars['time']['attrs']['units'] = cm_vars['time']['attrs']['units']\
                % (self.timesteps[0].strftime('%Y-%m-%d %H:%M:%S.%f')[:-4])  #This is for 1 file for the whole campaign

        #We create init_ncvar of the dimensions of the whole month (ex for 1st iteration: from 1st to 30th sept) and we fill it with data from datalogger1 (ex for 1st iteration: from 2nd sept to 30sept)
        #init_ncvar = np.ma.masked_array(np.ones(nc_dims['time'])*np.nan)
        #init_ncvar[mts_slices] = nc_vars[ncvar]['val'][ts_slices] ##This is for 1 file per month
        #init_ncvar = nc_vars[ncvar]['val']
        #nc_vars[ncvar]['val'] = np.ma.masked_where(np.isnan(init_ncvar), init_ncvar)


        #nc_vars[ncvar]['val'] = nc_vars[ncvar]['val'][ts_slices]
        if (ncvar == 'u01'):
            # output file name
            fname = os.path.join(outdir, "%s.nc" % (ncvar[0]))
        elif (ncvar == 'v01'):
            # output file name
            fname = os.path.join(outdir, "%s.nc" % (ncvar[0]))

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

        if (ncvar == 'u01'): #this is to save u component of both CSAT3B in the same file
            u_vars = list(nc_vars.keys())[0:2]
            for var_u in u_vars:
                # Now we record the desirable variable in the netcdf example: RH, AirTC and we transform the nans in the fillval value
                var = fout.createVariable(var_u, nc_vars[var_u]['dtype'], nc_vars[var_u]['dims'],
                                          zlib=True, fill_value=self.fillval)
                # set a bunch of netCDF dataset  or group attributes at once using a python dictionary
                var.setncatts(nc_vars[var_u]['attrs'])
                tmp = nc_vars[var_u]['val']
                print("Setting variable %s (shape %s) with shape %s from tmp with shape %s" % \
                      (var_u, var.shape, tmp[~tmp.mask].shape, tmp.shape))
                var[:] = tmp  # nc_vars[ncvar]['val']
            fout.close()

        if (ncvar == 'v01'): #this is to save u component of both CSAT3B in the same file
            v_vars = list(nc_vars.keys())[2:4]
            for var_v in v_vars:
                # Now we record the desirable variable in the netcdf example: RH, AirTC and we transform the nans in the fillval value
                var = fout.createVariable(var_v, nc_vars[var_v]['dtype'], nc_vars[var_v]['dims'],
                                          zlib=True, fill_value=self.fillval)
                # set a bunch of netCDF dataset  or group attributes at once using a python dictionary
                var.setncatts(nc_vars[var_v]['attrs'])
                tmp = nc_vars[var_v]['val']
                print("Setting variable %s (shape %s) with shape %s from tmp with shape %s" % \
                      (var_v, var.shape, tmp[~tmp.mask].shape, tmp.shape))
                var[:] = tmp  # nc_vars[ncvar]['val']
            fout.close()

    def retrieve_stations(self, ncvar, st_file=None):
        """ Read txt file and load coords """

        inp_file = st_file or self.st_file
        print("Station file:", inp_file)

        all_stations = pd.read_excel(inp_file)
        self.alt = all_stations.zcoord[17]
        self.lon = all_stations.xcoord[12]
        self.lat = all_stations.ycoord[12]

    def write_netcdf(self, ncvar, curdate=None):
        """ Write NetCDF4 zipped files according to department standards plus CF-1.6 """

        curdate = curdate or self.curdate
        #curdate is specified outside and is: curdate = ['20190902']
        # FIXME print one file per period specified (hardcoded: monthly)
        if (len(curdate) == 1) or (curdate[0][:6] == curdate[-1][:6]):
            # this means if curdate has only one element mfile is only the year and month of that year
            mfiles = [curdate[0][:6],]
        else:
            mfiles = list(set([dat[:6] for dat in curdate]))
            # if curdate has more elements mfile is a list with the months and years

        print("CURDATE", curdate, "MFILES", mfiles)

        # print one file per var
        #Variables of the netcdf are specified at the beginning inside _nc_vars()
        #All the netcdf files are in: /esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1a and inside this folder we create one folder per instrument

        outdir = os.path.join(self.out_dir, '3dsonics')

        if not os.path.exists(outdir):
            os.makedirs(outdir)

        # We create one netcdf file per month or for the whole period of the campaign
        for mon in mfiles:
            # print(mon, ncvar, outdir)
            # mon is of the way: ['202004']
            # ncvar are declared in _nc_vars
            self.retrieve_stations(ncvar, st_file=self.st_file)
            self.write_monthly_var(mon, ncvar, outdir)

    def open_sonics3d_lev1a(self):
        ############## NETCDF FILES DATALOGGER 2 ################################
        # We specify the frequency of the data (for 3dsonics is '20L' #every 0.02 seconds) and the path where we have the netcdf files
        Freq = '20L'
        dat_nb = 2  # dat_nb=1 refers to datalogger1 and dat_nb=2 refers to datalogger2

        # path = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/netcdf_files/u.nc'  # Path where it is u file
        path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1a/3dsonics/u.nc'  # Path where it is u file
        u = open_datalogger_netcdf(path, Freq, dat_nb)
        u = u.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

        # path = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/netcdf_files/v.nc'  # Path where it is v file
        path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1a/3dsonics/v.nc'  # Path where it is v file
        v = open_datalogger_netcdf(path, Freq, dat_nb)
        v = v.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

        sonics3d = pd.concat([u, v],axis=1)
        del u, v
        return sonics3d

    def filters1b_sonics3d(self, sonics3d):
        """Here we change the components of the wind and apply correction for declination"""

        # v component of CSAT3B is in reality u component of the wind
        # u component of CSAT3B is in reality -v component of the wind
        sonics3d.columns = ['v01', 'v03', 'u01', 'u03']

        # According to general convention positive v wind is from the south. So we need to change the sign of v
        sonics3d['v01'] = -sonics3d['v01']
        sonics3d['v03'] = -sonics3d['v03']

        # We calculate the wind direction from u and v components of 3d sonics 50hz
        sdir_01 = wind_direction(sonics3d, 'u01', 'v01')
        wspd_hor_01 = hor_wspd(sonics3d, 'u01', 'v01')
        sdir_03 = wind_direction(sonics3d, 'u03', 'v03')
        wspd_hor_03 = hor_wspd(sonics3d, 'u03', 'v03')
        sonics3d_sdir = pd.concat([sdir_01, wspd_hor_01, sdir_03, wspd_hor_03], axis=1)
        sonics3d_sdir.columns = ['sdir01', 'wspd_hor_01', 'sdir03', 'wspd_hor_03']
        del sdir_01, wspd_hor_01, sdir_03, wspd_hor_03

        # Coordinates of meteorological tower in Morocco Latitude: 29,82511ºN Longitude: 5.87356ºW .
        ### Declination correction using IGRF (1590-2024) for 01/09/2019 = 1.09° W  changing by  0.14° E per year
        ### Declination ºE is considered as positive, means that the magnetic north is on the right of the true north. True north= 360º - declination
        ### Declination ºW is considered as negative, means that the magnetic north is on the left of the true north. True north= 0º + declination
        ### We want to have our wind direction data referred to true north. So, true north must be 0ºN. We apply the declination correction using IGFR (1590-2024),
        ### Our 1.09º is 0º in the true north system, 2.09º is 1.09º in the true north system ... Wind direction corrected = (our wind direction - 1.09º)
        ### if wind direction corrected is < 0 we add 360º
        sonics3d_sdir['sdir01'] = sonics3d_sdir['sdir01'] - 1.09
        sonics3d_sdir['sdir01'] = np.where((sonics3d_sdir['sdir01'] < 0), (sonics3d_sdir['sdir01'] + 360),
                                           sonics3d_sdir['sdir01'])
        sonics3d_sdir['sdir03'] = sonics3d_sdir['sdir03'] - 1.09
        sonics3d_sdir['sdir03'] = np.where((sonics3d_sdir['sdir03'] < 0), (sonics3d_sdir['sdir03'] + 360),
                                           sonics3d_sdir['sdir03'])

        # We recalculate the wind components after declination correction
        wind_comp_01 = wind_components(sonics3d_sdir.wspd_hor_01, sonics3d_sdir.sdir01)
        sonics3d['v01'] = wind_comp_01['V']
        sonics3d['u01'] = wind_comp_01['U']
        wind_comp_03 = wind_components(sonics3d_sdir.wspd_hor_03, sonics3d_sdir.sdir03)
        sonics3d['v03'] = wind_comp_03['V']
        sonics3d['u03'] = wind_comp_03['U']

        del wind_comp_01, wind_comp_03

        return sonics3d


    def retrieve_datalogger2_level1bdata(self, curdate=None):
        """ Read html/csv files daily downloaded from AERONET website """

        curdate = curdate or self.curdate
        sonics3d = self.open_sonics3d_lev1a()
        sonics3d_filtered = self.filters1b_sonics3d(sonics3d)
        del sonics3d

        # we fill netcdf variables from those of the sonics3d_filtered dataframe
        if x==1:
            u01 = sonics3d_filtered[self.u01_var].to_numpy()
            u03 = sonics3d_filtered[self.u03_var].to_numpy()
            #We put a mask to differentiate nan values
            self.u01 = np.ma.masked_where(np.isnan(u01), u01)
            self.u03 = np.ma.masked_where(np.isnan(u03), u03)
            ncvar = list(self._nc_vars())[0]
        elif x==2:
            v01 = sonics3d_filtered[self.v01_var].to_numpy()
            v03 = sonics3d_filtered[self.v03_var].to_numpy()
            #We put a mask to differentiate nan values
            self.v01 = np.ma.masked_where(np.isnan(v01), v01)
            self.v03 = np.ma.masked_where(np.isnan(v03), v03)
            ncvar = list(self._nc_vars())[2]


        print(x)
        print("Setting variables ...")
        self.time = (sonics3d_filtered.index.microsecond)/1000000 #to put every 0.02seconds
        self.write_netcdf(ncvar)


if __name__ == "__main__":
    current_date = ['20190902']
    y = datalogger2_level1b(current_date)
    #print("Formatting for date %s ..." % cl.curdate)
    #for x in range(1, 6):
    x = 5
    y.retrieve_datalogger2_level1adata()
