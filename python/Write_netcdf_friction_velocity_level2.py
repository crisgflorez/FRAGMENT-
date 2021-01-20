#!/usr/bin/env python
##Program to write friction velocity level2 15min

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
from filters1b_sonics3d import filters1b_sonics3d
from collections import OrderedDict
from sonics3d_axis_rotations import first_rotation, second_rotation
from friction_velocity_ec_whole_campaign import friction_vel_calc

#We create 2 different netcdf files to have the same timestamp for fidas1_up and fidas2_dowm
#We changed the height of fidas2_down on 7th September to avoid floodings
#First file contains data until 7th October and the second one from that time

class friction_velocity_level2_15min(object):
    """ Class to format data from the campaigns in FRAGMENT """

    #magic method to initiate object
    def __init__(self):
        """ Initialize variables """

        #Directory where we want to save the netcdf files
        #self.out_dir = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/netcdf_files/'
        self.out_dir = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev2/'

        #File that contains the latitude, longitude and latitude of each instrument
        self.st_file = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/GARMINS/Instrumentation_ElBour_2019_FRAGMENT.xlsx'

        #Name of the variables of the class fidas1_up_level1a
        self.st_lons = 'Longitude(decimal_degrees)'
        self.st_lats = 'Latitude(decimal_degrees)'
        self.st_alts = 'Elevation(meters)'


        #Initialization of the value of each variable
        self.lon = None
        self.lat = None
        self.alt = None
        self.u_star_surf= None
        self.u_star_1m = None
        self.u_star_3m = None
        self.L_1m = None
        self.L_3m = None
        self.buoy_1m = None
        self.buoy_3m = None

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
            'u_star_surf': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'ms-1',
                    'instrument': 'CSAT3B 3-D Sonic Anemometer with Integrated Electronics (Campbell Scientific)',
                    'long_name': "15-minute friction velocity extrapolated to surface calculated through eddy covariance method",
                },
                'val': self.u_star_surf,
            },
            'u_star_1m': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'ms-1',
                    'height_above_ground_level': '1m',
                    'instrument': 'CSAT3B 3-D Sonic Anemometer with Integrated Electronics (Campbell Scientific)',
                    'long_name': "15-minute friction velocity at 1m calculated through eddy covariance method",
               },
               'val': self.u_star_1m,
            },
            'u_star_3m': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'ms-1',
                    'height_above_ground_level': '3m',
                    'instrument': 'CSAT3B 3-D Sonic Anemometer with Integrated Electronics (Campbell Scientific)',
                    'long_name': "15-minute friction velocity at 1m calculated through eddy covariance method",
                },
                'val': self.u_star_3m,
            },
            'L_1m': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'm',
                    'height_above_ground_level': '1m',
                    'instrument': 'CSAT3B 3-D Sonic Anemometer with Integrated Electronics (Campbell Scientific)',
                    'long_name': "15-minute Obukhov length at 1m calculated through eddy covariance method",
                },
                'val': self.L_1m,
            },
            'L_3m': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'm',
                    'height_above_ground_level': '1m',
                    'instrument': 'CSAT3B 3-D Sonic Anemometer with Integrated Electronics (Campbell Scientific)',
                    'long_name': "15-minute Obukhov length at 3m calculated through eddy covariance method",
                },
                'val': self.L_3m,
            },
            'buoy_1m': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'J m⁻2 s⁻1',
                    'height_above_ground_level': '1m',
                    'instrument': 'CSAT3B 3-D Sonic Anemometer with Integrated Electronics (Campbell Scientific)',
                    'long_name': "15-minute buoyancy flux at 1m calculated through eddy covariance method assuming rho=1.2 kg m⁻3 and cp=1004 J kg⁻1K",
                },
                'val': self.buoy_1m,
            },
            'buoy_3m': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'J m⁻2 s⁻1',
                    'height_above_ground_level': '3m',
                    'instrument': 'CSAT3B 3-D Sonic Anemometer with Integrated Electronics (Campbell Scientific)',
                    'long_name': "15-minute buoyancy flux at 3m calculated through eddy covariance method assuming rho=1.2 kg m⁻3 and cp=1004 J kg⁻1K",
                },
                'val': self.buoy_3m,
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
        fname = os.path.join(outdir, "%s_new_filter.nc" % (ncvar))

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
        self.lon = all_stations.xcoord[12]
        self.lat = all_stations.ycoord[12]


    def write_netcdf(self):
        """ Write NetCDF4 zipped files according to department standards plus CF-1.6 """
        #We specify the path of the folder where we save the files
        outdir = os.path.join(self.out_dir, 'friction_vel')
        if not os.path.exists(outdir):
            os.makedirs(outdir)

        #Variables of the netcdf are specified at the beginning inside _nc_vars()
        #All the netcdf files are in: /esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1a and inside this folder we create one folder per instrument
        for ncvar in self._nc_vars():
            #ncvar are declared in _nc_vars
            self.retrieve_stations(ncvar,st_file=self.st_file)
            self.write_subperiod_var(ncvar, outdir)


    def retrieve_friction_vel_level2data(self):
        """ This function calls the functions defined above, assign values to the netcdf variables and creating netcdf files """

        ### We open all the netcdf files of the campaign and save each one in one element of a list (array of arrays)
        friction_velocities, L_1m_total, L_3m_total, buoyancy_fluxes = friction_vel_calc() #this function calculates friction velocities through eddy covariance method for whole campaign
        u_star_1m = friction_velocities['u_star_1m'].to_numpy()
        u_star_3m = friction_velocities['u_star_3m'].to_numpy()
        u_star_surf = friction_velocities['u_star_surf'].to_numpy()
        buoy_1m = buoyancy_fluxes['buoy_01'].to_numpy()
        buoy_3m = buoyancy_fluxes['buoy_03'].to_numpy()
        L_1m = L_1m_total['L_1m'].to_numpy()
        L_3m = L_3m_total['L_3m'].to_numpy()
        time_vector = [(friction_velocities.index[idx + 1] - friction_velocities.index[0]).total_seconds() for idx
                       in range(len(friction_velocities.index) - 1)]
        time_vector.insert(0, 0)
        self.time = time_vector
        self.initial_datetime = friction_velocities.index[0]

        # We put a mask to differentiate nan values
        self.timesteps = len(self.time)  # number of timesteps
        self.u_star_1m = np.ma.masked_where(np.isnan(u_star_1m), u_star_1m)
        self.u_star_3m = np.ma.masked_where(np.isnan(u_star_3m), u_star_3m)
        self.u_star_surf = np.ma.masked_where(np.isnan(u_star_surf), u_star_surf)
        self.L_1m = np.ma.masked_where(np.isnan(L_1m), L_1m)
        self.L_3m = np.ma.masked_where(np.isnan(L_3m), L_3m)
        self.buoy_1m = np.ma.masked_where(np.isnan(buoy_1m), buoy_1m)
        self.buoy_3m = np.ma.masked_where(np.isnan(buoy_3m), buoy_3m)
        print("Setting variables ...")
        print(self.u_star_1m.shape)
        print(self.u_star_3m.shape)
        print(self.u_star_surf.shape)
        print(self.L_1m.shape)
        print(self.L_3m.shape)
        print(self.buoy_1m.shape)
        print(self.buoy_3m.shape)
        self.write_netcdf()


if __name__ == "__main__":
    x = friction_velocity_level2_15min()
    x.retrieve_friction_vel_level2data()

