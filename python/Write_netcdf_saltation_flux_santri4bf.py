#!/usr/bin/env python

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
from Open_netcdf_files import open_saltation_netcdf,open_psd_level2_netcdf, open_friction_vel_netcdf, open_datalogger_netcdf, open_any_netcdf

#We create a netcdf file for the whole campaign of Q_santri4_bf 15min resolution

class Q_santri4_bf_15min(object):
    """ Class to format data from the campaigns in FRAGMENT """

    #magic method to initiate object
    def __init__(self):
        """ Initialize variables """

        #Directory where we want to save the netcdf files
        #self.out_dir = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/netcdf_files/'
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
        self.q_15avg= None

        self.time = None
        self.station_name = 'El_Bour'
        self.station = 1 #because there is only one station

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
        }


    # Here we define all the variables of fidas1_up
    # We will create a netcdf file for psd_up and another one for operating parameters
    def _nc_vars(self):
        return {
            'q_15avg': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'kg m-1 s-1',
                    'standard_name': "saltation_flux_15avg",
                    'long_name': "15-minute average saltation flux from SANTRI4. At the lowest level, the bottom front sensor is used.",
                    'instrument': "Standalone AeoliaN Transport Real-time Instrument (SANTRI), Desert Research Institute (DRI)",
                    'source': "Data originates from the FRAGMENT field campaign in Morocco 2019; Data was processed by Martina Klose (martina.klose@kit.edu)",
                },
                'val': self.q_15avg,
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
        fname = os.path.join(outdir, "%s.nc" % (ncvar))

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

        # Now we record the desirable variable in the netcdf example: psd_up and we transform the nans in the fillval value
        var = fout.createVariable(ncvar, nc_vars[ncvar]['dtype'], nc_vars[ncvar]['dims'],
                                  zlib=True, fill_value=self.fillval)
        # set a bunch of netCDF dataset  or group attributes at once using a python dictionary
        var.setncatts(nc_vars[ncvar]['attrs'])
        tmp = nc_vars[ncvar]['val']
        print("Setting variable %s (shape %s) with shape %s from tmp with shape %s" % \
              (ncvar, var.shape, tmp[~tmp.mask].shape, tmp.shape))
        var[:] = tmp  # nc_vars[ncvar]['val']
        fout.close()

        print('finish write_subperiod_var')


    def retrieve_stations(self, ncvar, st_file=None):
        """ Read txt file and load coords """

        inp_file = st_file or self.st_file
        print("Station file:", inp_file)

        all_stations = pd.read_excel(inp_file)
        self.alt = all_stations.zcoord[17]
        self.lon = all_stations.xcoord[18]
        self.lat = all_stations.ycoord[18]


    def write_netcdf(self):
        """ Write NetCDF4 zipped files according to department standards plus CF-1.6 """
        #We specify the path of the folder where we save the files
        outdir = os.path.join(self.out_dir, 'santris')
        if not os.path.exists(outdir):
            os.makedirs(outdir)

        #Variables of the netcdf are specified at the beginning inside _nc_vars()
        #All the netcdf files are in: /esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1a and inside this folder we create one folder per instrument
        for ncvar in self._nc_vars():
            #ncvar are declared in _nc_vars
            self.retrieve_stations(ncvar,st_file=self.st_file)
            self.write_subperiod_var(ncvar, outdir)

    def open_Q_files(self):
        common_path = '/esarchive/scratch/cgonzal6'
        path = common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/santris/MOR19_201909'
        #### SALTATION FLUX ######
        Q = pd.DataFrame()
        Q_avg15min = pd.DataFrame()
        dmean_1min = pd.DataFrame()
        dmean_15min = pd.DataFrame()
        for i in range(1, 30):
            dia = "%02d" % (i)
            whole_path = path + dia + '_saltation_flux.nc'
            Q_daily, Q_avg15min_daily, dmean1min_daily, dmean_avg15min_daily = open_saltation_netcdf(whole_path)
            print(whole_path)
            Q = Q.append(Q_daily)
            Q_avg15min = Q_avg15min.append(Q_avg15min_daily)
            dmean_1min = dmean_1min.append(dmean1min_daily)
            dmean_15min = dmean_15min.append(dmean_avg15min_daily)

        interval_of_study_start = '2019-09-04 00:00:00'
        # interval_of_study_end = '2019-09-29 23:45:00'
        interval_of_study_end = '2019-10-01 08:00:00'
        Q_avg15min = Q_avg15min.loc[interval_of_study_start:interval_of_study_end]
        # We have less values of Q because data finish on 29sept at 23:45h so we add nans until 1oct 8h
        Q_avg15min = Q_avg15min.reindex(
            pd.date_range(start='2019-09-04 00:00:00+0000', end='2019-10-01 08:00:00+0000',
                          freq='15min'))  # Filling the gaps with NaN
        return Q_avg15min

    def retrieve_Q_santri4bf_level2data(self):
        """ This function calls the functions defined above, assign values to the netcdf variables and creating netcdf files """

        ### We open all the netcdf files of the campaign and save each one in one element of a list (array of arrays)
        Q_avg15min= self.open_Q_files()
        time_vector = [(Q_avg15min.index[idx + 1] - Q_avg15min.index[0]).total_seconds() for idx
                       in range(len(Q_avg15min.index) - 1)]
        time_vector.insert(0, 0)
        self.time = time_vector
        self.initial_datetime = Q_avg15min.index[0]

        Q_avg15min = Q_avg15min['Q_santri4_bf'].to_numpy()


        # We put a mask to differentiate nan values
        self.timesteps = len(self.time)  # number of timesteps
        self.q_15avg = np.ma.masked_where(np.isnan(Q_avg15min), Q_avg15min)

        print("Setting variables ...")
        print(self.q_15avg.shape)
        self.write_netcdf()


if __name__ == "__main__":
    x = Q_santri4_bf_15min()
    x.retrieve_Q_santri4bf_level2data()

