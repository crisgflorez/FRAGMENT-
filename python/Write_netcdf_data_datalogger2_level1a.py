#!/usr/bin/env python
#This program creates lev1a from 3dsonics
#Take into account that u has been already changed by -v and v by u
import pandas as pd
import numpy as np
import netCDF4 as nc4
from netCDF4 import Dataset as nc
from io import StringIO
from datetime import datetime
import os.path
from glob import glob
import readTob1
import pytz
import datetime
from datetime import datetime
from datetime import timedelta
from calendar import monthrange
import math


#We create a netcdf file for the whole campaign for each variable
#Level 1a (u was changed to v, v to -u, and
#time was adjusted by converting to UTC and correcting time synchronization)

class datalogger2_level1a(object):
    """ Class to format data from the campaigns in FRAGMENT """

    #magic method to initiate object
    def __init__(self, curdate=None, frequency='0.02S'):
        """ Initialize variables """
        #curdate is specified outside the class. For data of Morocco curdate=['20190902', '20191001']
        self.curdate = curdate or [(pd.datetime.now()-pd.Timedelta(days=1)).strftime("%Y%m%d")]
        #Frequency of the data, in our case 1s
        self.frequency = frequency
        #Directory where we want to save the netcdf files
        self.out_dir = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1a'

        #File that contains the latitude, longitude and atitude of each instrument
        self.st_file = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_usb/GARMINS/Instrumentation_ElBour_2019_FRAGMENT.xlsx'

        #Name of the variables of the class datalogger2_level1a
        self.st_lons = 'Longitude(decimal_degrees)'
        self.st_lats = 'Latitude(decimal_degrees)'
        self.st_alts = 'Elevation(meters)'

        #Names of the variables in the original files
        ###CSAT3B_1 1430 height:3m CPI connection
        self.u03_var = 'Ux_CSAT3B_1'
        self.v03_var = 'Uy_CSAT3B_1'
        self.w03_var = 'Uz_CSAT3B_1'
        self.tson03_var = 'SonTemp_CSAT3B_1'
        self.diag03_var = 'Diag_CSAT3B_1'

        ###CSAT3B_2 1180 height:1m SDM connection
        self.u01_var = 'Ux_CSAT3B_2'
        self.v01_var = 'Uy_CSAT3B_2'
        self.w01_var = 'Uz_CSAT3B_2'
        self.tson01_var = 'SonTemp_CSAT3B_2'
        self.diag01_var = 'Diag_CSAT3B_2'

        #Initialization of the value of each variable
        self.lon = None
        self.lat = None
        self.alt = None
        self.u03 = None
        self.v03 = None
        self.w03 = None
        self.tson03 = None
        self.diag03 = None
        self.u01 = None
        self.v01 = None
        self.w01 = None
        self.tson01 = None
        self.diag01 = None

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
                    'level_data': 'Level 1a (u was changed to v, v to -u, and time was adjusted by converting to UTC and correcting time synchronization)',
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
                    'level_data': 'Level 1a (u was changed to v, v to -u, and time was adjusted by converting to UTC and correcting time synchronization)',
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
                    'level_data': 'Level 1a (u was changed to v, v to -u, and time was adjusted by converting to UTC and correcting time synchronization)',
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
                    'level_data': 'Level 1a (u was changed to v, v to -u, and time was adjusted by converting to UTC and correcting time synchronization)',
                },
                'val': self.v03,
            },
            'w01': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'ms-1',
                    'height_above_ground level': '1 m',
                    'instrument': 'CSAT3B 3-D Sonic Anemometer with Integrated Electronics (Campbell Scientific) -SDM connection',
                    'long_name': "vertical wind component",
                    'level_data': 'Level 1a (u was changed to v, v to -u, and time was adjusted by converting to UTC and correcting time synchronization)',
                },
                'val': self.w01,
            },
            'w03': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'ms-1',
                    'height_above_ground level': '3 m',
                    'instrument': 'CSAT3B 3-D Sonic Anemometer with Integrated Electronics (Campbell Scientific) -CPI connection',
                    'long_name': "vertical wind component",
                    'level_data': 'Level 1a (u was changed to v, v to -u, and time was adjusted by converting to UTC and correcting time synchronization)',
                },
                'val': self.w03,
            },
            'tson01': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'degrees_celsius',
                    'height_above_ground level': '1 m',
                    'instrument': 'CSAT3B 3-D Sonic Anemometer with Integrated Electronics (Campbell Scientific) -SDM connection',
                    'long_name': "Sonic temperature",
                    'level_data': 'Level 1a (u was changed to v, v to -u, and time was adjusted by converting to UTC and correcting time synchronization)',
                },
                'val': self.tson01,
            },
            'tson03': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'degrees_celsius',
                    'height_above_ground level': '3 m',
                    'instrument': 'CSAT3B 3-D Sonic Anemometer with Integrated Electronics (Campbell Scientific) -CPI connection',
                    'long_name': "Sonic temperature",
                    'level_data': 'Level 1a (u was changed to v, v to -u, and time was adjusted by converting to UTC and correcting time synchronization)',
                },
                'val': self.tson03,
            },
            'diag01': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'Meaning_value': '1: Low Amplitude; 2: High Amplitude; 4: Tracking; 8: High Delta C; 16: Acquiring; 32: Low voltage; 64: Trigger error; 128: Internal humidity warning; 256: Memory error',
                    'height_above_ground level': '1 m',
                    'instrument': 'CSAT3B 3-D Sonic Anemometer with Integrated Electronics (Campbell Scientific) -SDM connection',
                    'long_name': "Diagnostic word",
                    'level_data': 'Level 1a (u was changed to v, v to -u, and time was adjusted by converting to UTC and correcting time synchronization)',
                },
                'val': self.diag01,
            },
            'diag03': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'Meaning_value': '1: Low Amplitude; 2: High Amplitude; 4: Tracking; 8: High Delta C; 16: Acquiring; 32: Low voltage; 64: Trigger error; 128: Internal humidity warning; 256: Memory error',
                    'height_above_ground level': '3 m',
                    'instrument': 'CSAT3B 3-D Sonic Anemometer with Integrated Electronics (Campbell Scientific) -CPI connection',
                    'long_name': "Diagnostic word",
                    'level_data': 'Level 1a (u was changed to v, v to -u, and time was adjusted by converting to UTC and correcting time synchronization)',
                },
                'val': self.diag03,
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
            fname = os.path.join(outdir, "%s_new.nc" % (ncvar[0]))
        elif (ncvar == 'v01'):
            # output file name
            fname = os.path.join(outdir, "%s_new.nc" % (ncvar[0]))
        elif (ncvar == 'w01'):
            # output file name
            fname = os.path.join(outdir, "%s.nc" % (ncvar[0]))
        elif (ncvar == 'tson01'):
            # output file name
            fname = os.path.join(outdir, "%s.nc" % (ncvar[0:4]))
        elif (ncvar == 'diag01'):
            # output file name
            fname = os.path.join(outdir, "%s.nc" % (ncvar[0:4]))

        fout = nc(fname, 'w')
        print(fname)
        #First, we create the dimensions of our netcdf file using createDimension method.
        #These dimensions must agree with cm_vars[varname]['dims'] if not there will be a problem later
        for dim in nc_dims:
            print("Creating dimension '%s' with size '%s' ..." % (dim, nc_dims[dim]))
            fout.createDimension(dim, nc_dims[dim])

        global_attributes = {
            'source': "Measurements conducted during FRAGMENT field campaign in Morocco 2019; Data processed by Cristina González Flórez (crisgf95@yahoo.es)",
        }
        # Add global attributes to the NetCDF file
        fout.setncatts(global_attributes)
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

        if (ncvar == 'w01'): #this is to save u component of both CSAT3B in the same file
            w_vars = list(nc_vars.keys())[4:6]
            for var_w in w_vars:
                # Now we record the desirable variable in the netcdf example: RH, AirTC and we transform the nans in the fillval value
                var = fout.createVariable(var_w, nc_vars[var_w]['dtype'], nc_vars[var_w]['dims'],
                                          zlib=True, fill_value=self.fillval)
                # set a bunch of netCDF dataset  or group attributes at once using a python dictionary
                var.setncatts(nc_vars[var_w]['attrs'])
                tmp = nc_vars[var_w]['val']
                print("Setting variable %s (shape %s) with shape %s from tmp with shape %s" % \
                      (var_w, var.shape, tmp[~tmp.mask].shape, tmp.shape))
                var[:] = tmp  # nc_vars[ncvar]['val']
            fout.close()
        if (ncvar == 'tson01'): #this is to save u component of both CSAT3B in the same file
            tson_vars = list(nc_vars.keys())[6:8]
            for var_tson in tson_vars:
                # Now we record the desirable variable in the netcdf example: RH, AirTC and we transform the nans in the fillval value
                var = fout.createVariable(var_tson, nc_vars[var_tson]['dtype'], nc_vars[var_tson]['dims'],
                                          zlib=True, fill_value=self.fillval)
                # set a bunch of netCDF dataset  or group attributes at once using a python dictionary
                var.setncatts(nc_vars[var_tson]['attrs'])
                tmp = nc_vars[var_tson]['val']
                print("Setting variable %s (shape %s) with shape %s from tmp with shape %s" % \
                      (var_tson, var.shape, tmp[~tmp.mask].shape, tmp.shape))
                var[:] = tmp  # nc_vars[ncvar]['val']
            fout.close()
        if (ncvar == 'diag01'): #this is to save u component of both CSAT3B in the same file
            diag_vars = list(nc_vars.keys())[8:10]
            for var_diag in diag_vars:
                # Now we record the desirable variable in the netcdf example: RH, AirTC and we transform the nans in the fillval value
                var = fout.createVariable(var_diag, nc_vars[var_diag]['dtype'], nc_vars[var_diag]['dims'],
                                          zlib=True, fill_value=self.fillval)
                # set a bunch of netCDF dataset  or group attributes at once using a python dictionary
                var.setncatts(nc_vars[var_diag]['attrs'])
                tmp = nc_vars[var_diag]['val']
                print("Setting variable %s (shape %s) with shape %s from tmp with shape %s" % \
                      (var_diag, var.shape, tmp[~tmp.mask].shape, tmp.shape))
                var[:] = tmp  # nc_vars[ncvar]['val']
            fout.close()

    def retrieve_stations(self, ncvar, st_file=None):
        """ Read txt file and load coords, to be called after the AERONET """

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


    def load_Tabla_2_sec(self,x):

        # Pay attention, we have to specify x. In this case it is specified outside
        # x=1 means we process Ux_CSAT3B_1 & Ux_CSAT3B_2
        # x=2 means we process Uy_CSAT3B_1 & Uy_CSAT3B_2
        # x=3 means we process Uz_CSAT3B_1 & Uz_CSAT3B_2
        # x=4 means we process SonTemp_CSAT3B_1 & SonTemp_CSAT3B_2
        # x=5 means we process Diag_CSAT3B_1 & Diag_CSAT3B_2

        # Whole campaign from 2/09/2019 18UTC to 1/10/2019 8UTC
        # First we have to subtract 1h from the timestamp of files from 2nd Sept 2019 19h to 3rd Sept 2019 16:31h (local time) to convert to UTC
        mes_study_s = 9  # 9=sept 10=oct s:start e:end
        mes_study_e = 10
        day_study_s = 1  # This means data should start be reading from 1st Sept. but later in the code there is a restriction to start from 2nd Sept at 18UTC
        hour_study_s = 0
        hour_study_e = 23

        # Our datalogger has as a reference to the timestamp 1/1/1990 instead of 1970
        dt = datetime(1990, 1, 1) - datetime(1970, 1, 1)  # This is to transform the timestamp of the binary file
        Ux_CSAT3B = pd.DataFrame()  # To create an empty data frame
        Uy_CSAT3B = pd.DataFrame()  # To create an empty data frame
        Uz_CSAT3B = pd.DataFrame()  # To create an empty data frame
        SonTemp_CSAT3B = pd.DataFrame()  # To create an empty data frame
        Diag_CSAT3B = pd.DataFrame()  # To create an empty data frame

        for k in range(mes_study_s, (mes_study_e + 1)):
            mes = "%02d" % (k)
            mes_int = int(mes)

            if (mes_int == 10):  # For 1st field campaign in Morocco only data from 2nd Sept to 1st Oct
                end_day = 1
            else:
                end_day = monthrange(2019, mes_int)[
                    1]  # Monthrange returns weekday of first day of the month and number of days in month, for the specified year and month.

            for i in range(day_study_s, (end_day + 1)):
                dia = "%02d" % (i)
                dia_int = int(dia)
                path_dia = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/original_files/datalogger2/2019' + mes + dia
                if (
                        dia_int < 2 and mes_int == 9):  # For 1st field campaign in Morocco only data from 2nd Sept to 1st Oct
                    continue

                print(path_dia)

                for j in range(hour_study_s, (hour_study_e + 1)):
                    hora = "%02d" % (j)
                    hora_int = int(hora)
                    name = path_dia + '/SonicData_2019' + mes + dia + '_' + hora + '00.dat'

                    if (mes_int == 10 and dia_int == 1 and hora_int > 8):
                        # Last file 1st Oct at 8UTC
                        break
                    elif (mes_int == 9 and dia_int == 2 and hora_int < 20) or (
                            mes_int == 9 and dia_int == 3 and hora_int == 11) or (
                            mes_int == 9 and dia_int == 4 and hora_int > 16) or (
                            mes_int == 9 and dia_int == 5 and hora_int < 9) or (
                            mes_int == 9 and dia_int == 5 and hora_int == 10) or (
                            mes_int == 9 and dia_int == 12 and hora_int == 19) or (
                            mes_int == 9 and dia_int == 29 and hora_int == 10):
                        # Start from 2nd Sept from 19 local time (18UTC) --> file SonicData_20190902_2000.dat
                        # skip file 3/9/2019 at 11h
                        continue

                    elif (mes_int == 9 and dia_int == 3 and hora_int == 16):
                        name2 = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/original_files/datalogger2/20190903/SonicData_2019-09-03_11-36-32.4545.dat'
                        data2_datalogger2 = readTob1.read(name2)
                        data2_datalogger2 = data2_datalogger2[
                                            :-1]  # Remove last line of the file because if not there is a problem with date
                        data_datalogger2 = readTob1.read(name)
                        print(name)
                        print(data_datalogger2.shape[0])
                        print(name2)
                        print(data2_datalogger2.shape[0])
                        data_datalogger2 = data_datalogger2.append(data2_datalogger2)

                    elif (mes_int == 9 and dia_int == 3 and hora_int == 17):
                        name3 = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/original_files/datalogger2/20190903/SonicData_2019-09-03_11-36-32.4546.dat'
                        print(name3)
                        data_datalogger2 = readTob1.read(name3)
                        print(data_datalogger2.shape[0])
                        print(name)
                        data3_datalogger2 = readTob1.read(name)
                        print(data3_datalogger2.shape[0])
                        data_datalogger2 = data_datalogger2.append(data3_datalogger2)

                    elif (mes_int == 9 and dia_int == 4 and hora_int == 14):
                        data_datalogger2 = readTob1.read(name)
                        print(name)
                        print(data_datalogger2.shape[0])
                        before_sync = data_datalogger2.iloc[
                                      0:163308]  # data of 4th Sep from 13:00:00 UTC to 13:54:34 UTC before synchronization
                        after_sync = data_datalogger2.iloc[
                                     163308:]  # data of 4th Sep from 13:54:01 UTC to 14:00:00 UTC after synchronization
                        data_datalogger2 = before_sync

                    elif (mes_int == 9 and dia_int == 4 and hora_int == 15):
                        data_datalogger2 = after_sync
                        data7_datalogger2 = readTob1.read(name)
                        print(name)
                        data_datalogger2 = data_datalogger2.append(data7_datalogger2)

                    elif (mes_int == 9 and dia_int == 7 and hora_int == 11):
                        data_datalogger2 = readTob1.read(name)
                        print(name)
                        print(data_datalogger2.shape[0])
                        data_datalogger2 = data_datalogger2.drop(
                            data_datalogger2.index[16749:16950])  # Remove repeated timesteps

                    elif (mes_int == 9 and dia_int == 9 and hora_int == 12):
                        data_datalogger2 = readTob1.read(name)
                        print(name)
                        print(data_datalogger2.shape[0])
                        data_datalogger2 = data_datalogger2.drop(
                            data_datalogger2.index[71902:71928])  # Remove repeated timesteps

                    elif (mes_int == 9 and dia_int == 13 and hora_int == 5):
                        data_datalogger2 = readTob1.read(name)
                        print(name)
                        print(data_datalogger2.shape[0])
                        data_datalogger2 = data_datalogger2.drop(
                            data_datalogger2.index[146657:146658])  # Remove repeated timesteps

                    elif (mes_int == 9 and dia_int == 16 and hora_int == 9):
                        data_datalogger2 = readTob1.read(name)
                        print(name)
                        print(data_datalogger2.shape[0])
                        data_datalogger2 = data_datalogger2.drop(
                            data_datalogger2.index[101755:101756])  # Remove repeated timesteps

                    elif (mes_int == 9 and dia_int == 16 and hora_int == 11):
                        data_datalogger2 = readTob1.read(name)
                        print(name)
                        print(data_datalogger2.shape[0])
                        data_datalogger2 = data_datalogger2.drop(
                            data_datalogger2.index[126854:126880])  # Remove repeated timesteps

                    elif (mes_int == 9 and dia_int == 18 and hora_int == 10):
                        data_datalogger2 = readTob1.read(name)
                        print(name)
                        print(data_datalogger2.shape[0])
                        data_datalogger2 = data_datalogger2.drop(
                            data_datalogger2.index[101853:101954])  # Remove repeated timesteps

                    elif (mes_int == 9 and dia_int == 21 and hora_int == 10):
                        data_datalogger2 = readTob1.read(name)
                        print(name)
                        print(data_datalogger2.shape[0])
                        data_datalogger2 = data_datalogger2.drop(
                            data_datalogger2.index[116951:116977])  # Remove repeated timesteps

                    elif (mes_int == 9 and dia_int == 23 and hora_int == 2):
                        data_datalogger2 = readTob1.read(name)
                        print(name)
                        print(data_datalogger2.shape[0])
                        data_datalogger2 = data_datalogger2.drop(
                            data_datalogger2.index[146706:146707])  # Remove repeated timesteps

                    elif (mes_int == 9 and dia_int == 24 and hora_int == 15):
                        data_datalogger2 = readTob1.read(name)
                        print(name)
                        print(data_datalogger2.shape[0])
                        data_datalogger2 = data_datalogger2.drop(
                            data_datalogger2.index[12049:12050])  # Remove repeated timesteps

                    elif (mes_int == 9 and dia_int == 25 and hora_int == 8):
                        data_datalogger2 = readTob1.read(name)
                        print(name)
                        print(data_datalogger2.shape[0])
                        data_datalogger2 = data_datalogger2.drop(
                            data_datalogger2.index[158006:158157])  # Remove repeated timesteps

                    elif (mes_int == 9 and dia_int == 26 and hora_int == 10):
                        data_datalogger2 = readTob1.read(name)
                        print(name)
                        print(data_datalogger2.shape[0])
                        data_datalogger2 = data_datalogger2.drop(
                            data_datalogger2.index[26999:27000])  # Remove repeated timesteps

                    elif (mes_int == 9 and dia_int == 28 and hora_int == 16):
                        data_datalogger2 = readTob1.read(name)
                        print(name)
                        print(data_datalogger2.shape[0])
                        data_datalogger2 = data_datalogger2.drop(
                            data_datalogger2.index[27000:27001])  # Remove repeated timesteps

                    elif (mes_int == 9 and dia_int == 29 and hora_int == 11):
                        data_datalogger2 = readTob1.read(name)
                        print(name)
                        print(data_datalogger2.shape[0])
                        data_datalogger2 = data_datalogger2.drop(
                            data_datalogger2.index[183657:183733])  # Remove repeated timesteps

                    else:
                        data_datalogger2 = readTob1.read(name)
                        print(name)

                    data_datalogger2['Date'] = data_datalogger2['SECONDS'] + (
                                data_datalogger2['NANOSECONDS'] / 10 ** 9)  # sum of seconds and nanoseconds
                    data_datalogger2['Date'] = pd.to_datetime((data_datalogger2['Date'] * 1000),
                                                              unit='ms') + dt  # Convert the column of seconds in date
                    print(data_datalogger2.shape[0])
                    data_datalogger2 = data_datalogger2.set_index('Date',
                                                                  inplace=False)  # setting column 'date' as index column
                    data_datalogger2 = data_datalogger2.reindex(
                        pd.date_range(start=data_datalogger2.index[0], end=data_datalogger2.index[-1],
                                      freq='20L'))  # Filling the gaps with NaN

                    if (mes_int == 9 and dia_int == 2 and hora_int > 19) or (mes_int == 9 and dia_int == 3) or (
                            mes_int == 9 and dia_int == 4 and hora_int < 15):  # This is to adjust the data before 4th Sept 13:52:28 UTC and synchronize the timestamp with the compact
                        # After this time compact and datalogger were synchronized automatically by an ethernet cable
                        data_datalogger2.index = data_datalogger2.index - timedelta(seconds=34)

                    if (mes_int == 9 and dia_int == 2) or (
                            mes_int == 9 and dia_int == 3 and hora_int < 17):  # Between 2nd Sept 20h and 3rd Sept 16:31h timestamp was in local time
                        data_datalogger2.index = data_datalogger2.index.tz_localize('Africa/Casablanca')
                        data_datalogger2.index = data_datalogger2.index.tz_convert('UTC')
                    else:  # From 3rd Sept 17UTC all the files have the timestamp in UTC
                        data_datalogger2.index = data_datalogger2.index.tz_localize('UTC')

                    data_datalogger2.index = data_datalogger2.index - timedelta(
                        seconds=0.02)  # This is because there is a delay of 0.02s between the CSAT3B measurement and the output of datalogger

                    #Here we change u by v and v by -u
                    if x == 1:
                        Ux_CSAT3B_aux = pd.DataFrame({"Ux_CSAT3B_1": (data_datalogger2.Uy_CSAT3B_1), "Ux_CSAT3B_2": (data_datalogger2.Uy_CSAT3B_2)})
                        Ux_CSAT3B = Ux_CSAT3B.append(Ux_CSAT3B_aux)


                    elif x == 2:
                        Uy_CSAT3B_aux = pd.DataFrame({"Uy_CSAT3B_1":(-data_datalogger2.Ux_CSAT3B_1), "Uy_CSAT3B_2":(-data_datalogger2.Ux_CSAT3B_2)})
                        Uy_CSAT3B = Uy_CSAT3B.append(Uy_CSAT3B_aux)

                    elif x == 3:
                        Uz_CSAT3B_aux = data_datalogger2[['Uz_CSAT3B_1', 'Uz_CSAT3B_2']]
                        Uz_CSAT3B = Uz_CSAT3B.append(Uz_CSAT3B_aux)

                    elif x == 4:
                        SonTemp_CSAT3B_aux = data_datalogger2[['SonTemp_CSAT3B_1', 'SonTemp_CSAT3B_2']]
                        SonTemp_CSAT3B = SonTemp_CSAT3B.append(SonTemp_CSAT3B_aux)

                    elif x == 5:
                        Diag_CSAT3B_aux = data_datalogger2[['Diag_CSAT3B_1', 'Diag_CSAT3B_2']]
                        Diag_CSAT3B = Diag_CSAT3B.append(Diag_CSAT3B_aux)

                    # datalogger2 = datalogger2.append(data_datalogger2)

        del data_datalogger2
        # I have completed the gaps in the hourly files with nans but I want also to fill with nans the gaps between the different files starting 2nd sept at 00:00:00.00h until 1st october at 23:59:59.98h
        time_2 = pd.date_range('20190902 00:00:00.00', '20191001 23:59:59.98', tz='UTC', freq='20L')
        # time_2 = pd.date_range('20190902 17:59:26.00', '20191001 08:00:00.00', tz='UTC', freq='20L')

        if x == 1:
            mydata = Ux_CSAT3B.reindex(
                pd.date_range(start=time_2[0], end=time_2[-1], freq='20L'))  # Filling the gaps with NaN
            del Ux_CSAT3B
            # We look for the timestamps when all the variables are nan, first at 3m and then at 1m
            timestamp_nan = []
            timestamp_nan.append((mydata[mydata['Ux_CSAT3B_1'].isna()].index).difference(mydata[mydata['Ux_CSAT3B_2'].isna()].index))
            timestamp_nan.append((mydata[mydata['Ux_CSAT3B_2'].isna()].index).difference(mydata[mydata['Ux_CSAT3B_1'].isna()].index))
            # We save timestamps in which at one level the value was a nan but not in the other height
            all_nan_timestamps = timestamp_nan[0].append(timestamp_nan[1])
            del timestamp_nan
            # We put a nan in u01, v01, w01 and tson01 when at 3m there was a nan
            mydata.loc[all_nan_timestamps] = np.nan
        elif x == 2:
            mydata = Uy_CSAT3B.reindex(
                pd.date_range(start=time_2[0], end=time_2[-1], freq='20L'))  # Filling the gaps with NaN
            del Uy_CSAT3B
            # We look for the timestamps when all the variables are nan, first at 3m and then at 1m
            timestamp_nan = []
            timestamp_nan.append((mydata[mydata['Uy_CSAT3B_1'].isna()].index).difference(mydata[mydata['Uy_CSAT3B_2'].isna()].index))
            timestamp_nan.append((mydata[mydata['Uy_CSAT3B_2'].isna()].index).difference(mydata[mydata['Uy_CSAT3B_1'].isna()].index))
            # We save timestamps in which at one level the value was a nan but not in the other height
            all_nan_timestamps = timestamp_nan[0].append(timestamp_nan[1])
            del timestamp_nan
            # We put a nan in u01, v01, w01 and tson01 when at 3m there was a nan
            mydata.loc[all_nan_timestamps] = np.nan
        elif x == 3:
            mydata = Uz_CSAT3B.reindex(
                pd.date_range(start=time_2[0], end=time_2[-1], freq='20L'))  # Filling the gaps with NaN
            del Uz_CSAT3B
            # We look for the timestamps when all the variables are nan, first at 3m and then at 1m
            timestamp_nan = []
            timestamp_nan.append((mydata[mydata['Uz_CSAT3B_1'].isna()].index).difference(mydata[mydata['Uz_CSAT3B_2'].isna()].index))
            timestamp_nan.append((mydata[mydata['Uz_CSAT3B_2'].isna()].index).difference(mydata[mydata['Uz_CSAT3B_1'].isna()].index))
            # We save timestamps in which at one level the value was a nan but not in the other height
            all_nan_timestamps = timestamp_nan[0].append(timestamp_nan[1])
            del timestamp_nan
            # We put a nan in u01, v01, w01 and tson01 when at 3m there was a nan
            mydata.loc[all_nan_timestamps] = np.nan
        elif x == 4:
            mydata = SonTemp_CSAT3B.reindex(
                pd.date_range(start=time_2[0], end=time_2[-1], freq='20L'))  # Filling the gaps with NaN
            del SonTemp_CSAT3B
            # We look for the timestamps when all the variables are nan, first at 3m and then at 1m
            timestamp_nan = []
            timestamp_nan.append((mydata[mydata['SonTemp_CSAT3B_1'].isna()].index).difference(mydata[mydata['SonTemp_CSAT3B_2'].isna()].index))
            timestamp_nan.append((mydata[mydata['SonTemp_CSAT3B_2'].isna()].index).difference(mydata[mydata['SonTemp_CSAT3B_1'].isna()].index))
            # We save timestamps in which at one level the value was a nan but not in the other height
            all_nan_timestamps = timestamp_nan[0].append(timestamp_nan[1])
            del timestamp_nan
            # We put a nan in u01, v01, w01 and tson01 when at 3m there was a nan
            mydata.loc[all_nan_timestamps] = np.nan
        elif x == 5:
            mydata = Diag_CSAT3B.reindex(
                pd.date_range(start=time_2[0], end=time_2[-1], freq='20L'))  # Filling the gaps with NaN
            del Diag_CSAT3B

        # datalogger2 = datalogger2.reindex(pd.date_range(start=datalogger2.index[0], end=datalogger2.index[-1], freq='20L'))  #Filling the gaps with NaN

        return mydata


    def retrieve_datalogger2_level1adata(self, x, curdate=None):
        """ Read html/csv files daily downloaded from AERONET website """

        curdate = curdate or self.curdate
        dataframe = self.load_Tabla_2_sec(x)


        if x==1: #This represents u component
            # we fill netcdf variables from those of the dataframe
            u01 = dataframe[self.u01_var].to_numpy()
            u03 = dataframe[self.u03_var].to_numpy()
            #We put a mask to differentiate nan values
            self.u01 = np.ma.masked_where(np.isnan(u01), u01)
            self.u03 = np.ma.masked_where(np.isnan(u03), u03)
            ncvar = list(self._nc_vars())[0]
        elif x==2: #This represents v component
            # we fill netcdf variables from those of the dataframe
            v01 = dataframe[self.v01_var].to_numpy()
            v03 = dataframe[self.v03_var].to_numpy()
            #We put a mask to differentiate nan values
            self.v01 = np.ma.masked_where(np.isnan(v01), v01)
            self.v03 = np.ma.masked_where(np.isnan(v03), v03)
            ncvar = list(self._nc_vars())[2]
        elif x==3: #This represents w component
            # we fill netcdf variables from those of the dataframe
            w01 = dataframe[self.w01_var].to_numpy()
            w03 = dataframe[self.w03_var].to_numpy()
            #We put a mask to differentiate nan values
            self.w01 = np.ma.masked_where(np.isnan(w01), w01)
            self.w03 = np.ma.masked_where(np.isnan(w03), w03)
            ncvar = list(self._nc_vars())[4]
        elif x==4: #This represents tson
            # we fill netcdf variables from those of the dataframe
            tson01 = dataframe[self.tson01_var].to_numpy()
            tson03 = dataframe[self.tson03_var].to_numpy()
            #We put a mask to differentiate nan values
            self.tson01 = np.ma.masked_where(np.isnan(tson01), tson01)
            self.tson03 = np.ma.masked_where(np.isnan(tson03), tson03)
            ncvar = list(self._nc_vars())[6]
        elif x==5:#This represents diag variable
            # we fill netcdf variables from those of the dataframe
            diag01 = dataframe[self.diag01_var].to_numpy()
            diag03 = dataframe[self.diag03_var].to_numpy()
            #We put a mask to differentiate nan values
            self.diag01 = np.ma.masked_where(np.isnan(diag01), diag01)
            self.diag03 = np.ma.masked_where(np.isnan(diag03), diag03)
            ncvar = list(self._nc_vars())[8]

        print(x)
        print("Setting variables ...")
        self.time = (dataframe.index.microsecond)/1000000 #to put every 0.02seconds
        self.write_netcdf(ncvar)



if __name__ == "__main__":
    current_date = ['20190902']
    y = datalogger2_level1a(current_date)
    #print("Formatting for date %s ..." % cl.curdate)
    #for x in range(1, 6):
    #for creating the files I did one by one changing manually the x value
    #because if used the for there was not enough memory
    x = 5
    y.retrieve_datalogger2_level1adata(x)
