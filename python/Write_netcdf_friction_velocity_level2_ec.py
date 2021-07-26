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
from collections import OrderedDict
from Open_netcdf_files import open_datalogger_netcdf
from wind_direction_mean_functions import hor_wspd

#We create 2 different netcdf files to have the same timestamp for fidas1_up and fidas2_dowm
#We changed the height of fidas2_down on 7th September to avoid floodings
#First file contains data until 7th October and the second one from that time

class friction_velocity_level2_15min_ec(object):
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
        self.u_star_surf_ec= None
        self.u_star_1m_ec = None
        self.u_star_3m_ec = None
        self.L_1m_ec = None
        self.L_3m_ec = None
        #self.z0_1m_ec = None
        #self.z0_3m_ec = None
        self.hfx_1m_ec = None
        self.hfx_3m_ec = None
        self.zeta_1m_ec = None
        self.zeta_3m_ec = None
        self.uw_1m_ec = None
        self.uw_3m_ec = None
        self.vw_1m_ec = None
        self.vw_3m_ec = None
        self.wT_1m_ec = None
        self.wT_3m_ec = None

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
            'u_star_surf_ec': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'ms-1',
                    'instrument': 'CSAT3B 3-D Sonic Anemometer with Integrated Electronics (Campbell Scientific)',
                    'long_name': "15-minute friction velocity extrapolated to surface calculated through eddy covariance method",
                },
                'val': self.u_star_surf_ec,
            },
            'u_star_1m_ec': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'ms-1',
                    'height_above_ground_level': '1m',
                    'instrument': 'CSAT3B 3-D Sonic Anemometer with Integrated Electronics (Campbell Scientific)',
                    'long_name': "15-minute friction velocity at 1m calculated through eddy covariance method",
               },
               'val': self.u_star_1m_ec,
            },
            'u_star_3m_ec': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'ms-1',
                    'height_above_ground_level': '3m',
                    'instrument': 'CSAT3B 3-D Sonic Anemometer with Integrated Electronics (Campbell Scientific)',
                    'long_name': "15-minute friction velocity at 1m calculated through eddy covariance method",
                },
                'val': self.u_star_3m_ec,
            },
            'L_1m_ec': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'm',
                    'height_above_ground_level': '1m',
                    'instrument': 'CSAT3B 3-D Sonic Anemometer with Integrated Electronics (Campbell Scientific)',
                    'long_name': "15-minute Obukhov length at 1m calculated through eddy covariance method",
                },
                'val': self.L_1m_ec,
            },
            'L_3m_ec': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'm',
                    'height_above_ground_level': '1m',
                    'instrument': 'CSAT3B 3-D Sonic Anemometer with Integrated Electronics (Campbell Scientific)',
                    'long_name': "15-minute Obukhov length at 3m calculated through eddy covariance method",
                },
                'val': self.L_3m_ec,
            },
            'zeta_1m_ec': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'adimensional',
                    'height_above_ground_level': '1m',
                    'instrument': 'CSAT3B 3-D Sonic Anemometer with Integrated Electronics (Campbell Scientific)',
                    'long_name': "15-minute z_ref/L=1/L calculated through eddy covariance method assuming cp=1004 J kg⁻1K and using air density values derived from the campaign",
                },
                'val': self.zeta_1m_ec,
            },
            'zeta_3m_ec': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'adimensional',
                    'height_above_ground_level': '3m',
                    'instrument': 'CSAT3B 3-D Sonic Anemometer with Integrated Electronics (Campbell Scientific)',
                    'long_name': "15-minute z_ref/L=3/L calculated through eddy covariance method assuming cp=1004 J kg⁻1K and using air density values derived from the campaign",
                },
                'val': self.zeta_3m_ec,
            },
            'uw_1m_ec': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'm2s-2',
                    'height_above_ground_level': '1m',
                    'instrument': 'CSAT3B 3-D Sonic Anemometer with Integrated Electronics (Campbell Scientific)',
                    'long_name': "15-minute covariance of vertical and horizontal wind components (u'w')",
                },
                'val': self.uw_1m_ec,
            },
            'uw_3m_ec': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'm2s-2',
                    'height_above_ground_level': '3m',
                    'instrument': 'CSAT3B 3-D Sonic Anemometer with Integrated Electronics (Campbell Scientific)',
                    'long_name': "15-minute covariance of vertical and horizontal wind components (u'w')",
                },
                'val': self.uw_3m_ec,
            },
            'vw_1m_ec': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'm2s-2',
                    'height_above_ground_level': '1m',
                    'instrument': 'CSAT3B 3-D Sonic Anemometer with Integrated Electronics (Campbell Scientific)',
                    'long_name': "15-minute covariance of vertical and horizontal wind components (v'w')",
                },
                'val': self.vw_1m_ec,
            },
            'vw_3m_ec': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'm2s-2',
                    'height_above_ground_level': '3m',
                    'instrument': 'CSAT3B 3-D Sonic Anemometer with Integrated Electronics (Campbell Scientific)',
                    'long_name': "15-minute covariance of vertical and horizontal wind components (v'w')",
                },
                'val': self.vw_3m_ec,
            },
            'wT_1m_ec': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'mKs-1',
                    'height_above_ground_level': '1m',
                    'instrument': 'CSAT3B 3-D Sonic Anemometer with Integrated Electronics (Campbell Scientific)',
                    'long_name':  "15-minute covariance of vertical wind component and temperature (w'T')",
                },
                'val': self.wT_1m_ec,
            },
            'wT_3m_ec': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'mKs-1',
                    'height_above_ground_level': '3m',
                    'instrument': 'CSAT3B 3-D Sonic Anemometer with Integrated Electronics (Campbell Scientific)',
                    'long_name': "15-minute covariance of vertical wind component and temperature (w'T')",
                },
                'val': self.wT_3m_ec,
            },
            'hfx_1m_ec': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'Wm⁻2',
                    'height_above_ground_level': '1m',
                    'instrument': 'CSAT3B 3-D Sonic Anemometer with Integrated Electronics (Campbell Scientific)',
                    'long_name': "15-minute sensible heat flux at 1m calculated through eddy covariance method assuming cp=1004 J kg⁻1K and using air density values derived from the campaign",
                },
                'val': self.hfx_1m_ec,
            },
            'hfx_3m_ec': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'Wm⁻2',
                    'height_above_ground_level': '3m',
                    'instrument': 'CSAT3B 3-D Sonic Anemometer with Integrated Electronics (Campbell Scientific)',
                    'long_name': "15-minute buoyancy flux at 3m calculated through eddy covariance method assuming cp=1004 J kg⁻1K and using air density values derived from the campaign",
                },
                'val': self.hfx_3m_ec,
            },
            #'z0_1m_ec': {
            #    'dims': ('time'),
            #    'dtype': 'f',
            #    'attrs': {
            #        'missing_value': self.fillval,
            #        'units': 'm',
            #        'height_above_ground_level': '1m',
            #        'instrument': 'CSAT3B 3-D Sonic Anemometer with Integrated Electronics (Campbell Scientific)',
            #        'long_name': "15-minute roughness length at 1m calculated through eddy covariance method assuming cp=1004 J kg⁻1K and using air density values derived from the campaign",
            #    },
            #    'val': self.z0_1m_ec,
            #},
            #'z0_3m_ec': {
            #    'dims': ('time'),
            #    'dtype': 'f',
            #    'attrs': {
            #        'missing_value': self.fillval,
            #        'units': 'm',
            #        'height_above_ground_level': '3m',
            #        'instrument': 'CSAT3B 3-D Sonic Anemometer with Integrated Electronics (Campbell Scientific)',
            #        'long_name': "15-minute roughness length at 3m calculated through eddy covariance method assuming cp=1004 J kg⁻1K and using air density values derived from the campaign",
            #    },
            #    'val': self.z0_3m_ec,
            #},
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

        #nc_vars[ncvar]['val'] = nc_vars[ncvar]['val'][ts_slices]

        if (ncvar == 'u_star_surf_ec'):
            # output file name
            fname = os.path.join(outdir, "u_star_ec.nc")
        elif (ncvar == 'L_1m_ec'):
            fname = os.path.join(outdir, "L_ec.nc")
        elif (ncvar == 'zeta_1m_ec'):
            fname = os.path.join(outdir, "zeta_ec.nc")
        elif (ncvar == 'uw_1m_ec'):
            fname = os.path.join(outdir, "uw_ec.nc")
        elif (ncvar == 'vw_1m_ec'):
            fname = os.path.join(outdir, "vw_ec.nc")
        elif (ncvar == 'wT_1m_ec'):
            fname = os.path.join(outdir, "wT_ec.nc")
        elif (ncvar == 'hfx_1m_ec'):
            fname = os.path.join(outdir, "hfx_ec.nc")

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

        if (ncvar == 'u_star_surf_ec'): #this is to save all the wspd of different levels in the same file
            u_star_vars = list(nc_vars.keys())[0:3]
            for var_u_star in u_star_vars:
                # Now we record the desirable variable in the netcdf example: RH, AirTC and we transform the nans in the fillval value
                var = fout.createVariable(var_u_star, nc_vars[var_u_star]['dtype'], nc_vars[var_u_star]['dims'],
                                          zlib=True, fill_value=self.fillval)
                # set a bunch of netCDF dataset  or group attributes at once using a python dictionary
                var.setncatts(nc_vars[var_u_star]['attrs'])
                tmp = nc_vars[var_u_star]['val']
                print("Setting variable %s (shape %s) with shape %s from tmp with shape %s" % \
                      (var_u_star, var.shape, tmp[~tmp.mask].shape, tmp.shape))
                var[:] = tmp  # nc_vars[ncvar]['val']
            fout.close()
        elif (ncvar == 'L_1m_ec'): #this is to save all the wspd of different levels in the same file
            L_vars = list(nc_vars.keys())[3:5]
            for var_L in L_vars:
                # Now we record the desirable variable in the netcdf example: RH, AirTC and we transform the nans in the fillval value
                var = fout.createVariable(var_L, nc_vars[var_L]['dtype'], nc_vars[var_L]['dims'],
                                          zlib=True, fill_value=self.fillval)
                # set a bunch of netCDF dataset  or group attributes at once using a python dictionary
                var.setncatts(nc_vars[var_L]['attrs'])
                tmp = nc_vars[var_L]['val']
                print("Setting variable %s (shape %s) with shape %s from tmp with shape %s" % \
                      (var_L, var.shape, tmp[~tmp.mask].shape, tmp.shape))
                var[:] = tmp  # nc_vars[ncvar]['val']
            fout.close()
        elif (ncvar == 'zeta_1m_ec'): #this is to save all the wspd of different levels in the same file
            zeta_vars = list(nc_vars.keys())[5:7]
            for var_zeta in zeta_vars:
                # Now we record the desirable variable in the netcdf example: RH, AirTC and we transform the nans in the fillval value
                var = fout.createVariable(var_zeta, nc_vars[var_zeta]['dtype'], nc_vars[var_zeta]['dims'],
                                          zlib=True, fill_value=self.fillval)
                # set a bunch of netCDF dataset  or group attributes at once using a python dictionary
                var.setncatts(nc_vars[var_zeta]['attrs'])
                tmp = nc_vars[var_zeta]['val']
                print("Setting variable %s (shape %s) with shape %s from tmp with shape %s" % \
                      (var_zeta, var.shape, tmp[~tmp.mask].shape, tmp.shape))
                var[:] = tmp  # nc_vars[ncvar]['val']
            fout.close()
        elif (ncvar == 'uw_1m_ec'): #this is to save all the wspd of different levels in the same file
            uw_vars = list(nc_vars.keys())[7:9]
            for var_uw in uw_vars:
                # Now we record the desirable variable in the netcdf example: RH, AirTC and we transform the nans in the fillval value
                var = fout.createVariable(var_uw, nc_vars[var_uw]['dtype'], nc_vars[var_uw]['dims'],
                                          zlib=True, fill_value=self.fillval)
                # set a bunch of netCDF dataset  or group attributes at once using a python dictionary
                var.setncatts(nc_vars[var_uw]['attrs'])
                tmp = nc_vars[var_uw]['val']
                print("Setting variable %s (shape %s) with shape %s from tmp with shape %s" % \
                      (var_uw, var.shape, tmp[~tmp.mask].shape, tmp.shape))
                var[:] = tmp  # nc_vars[ncvar]['val']
            fout.close()
        elif (ncvar == 'vw_1m_ec'): #this is to save all the wspd of different levels in the same file
            vw_vars = list(nc_vars.keys())[9:11]
            for var_vw in vw_vars:
                # Now we record the desirable variable in the netcdf example: RH, AirTC and we transform the nans in the fillval value
                var = fout.createVariable(var_vw, nc_vars[var_vw]['dtype'], nc_vars[var_vw]['dims'],
                                          zlib=True, fill_value=self.fillval)
                # set a bunch of netCDF dataset  or group attributes at once using a python dictionary
                var.setncatts(nc_vars[var_vw]['attrs'])
                tmp = nc_vars[var_vw]['val']
                print("Setting variable %s (shape %s) with shape %s from tmp with shape %s" % \
                      (var_vw, var.shape, tmp[~tmp.mask].shape, tmp.shape))
                var[:] = tmp  # nc_vars[ncvar]['val']
            fout.close()
        elif (ncvar == 'wT_1m_ec'): #this is to save all the wspd of different levels in the same file
            wT_vars = list(nc_vars.keys())[11:13]
            for var_wT in wT_vars:
                # Now we record the desirable variable in the netcdf example: RH, AirTC and we transform the nans in the fillval value
                var = fout.createVariable(var_wT, nc_vars[var_wT]['dtype'], nc_vars[var_wT]['dims'],
                                          zlib=True, fill_value=self.fillval)
                # set a bunch of netCDF dataset  or group attributes at once using a python dictionary
                var.setncatts(nc_vars[var_wT]['attrs'])
                tmp = nc_vars[var_wT]['val']
                print("Setting variable %s (shape %s) with shape %s from tmp with shape %s" % \
                      (var_wT, var.shape, tmp[~tmp.mask].shape, tmp.shape))
                var[:] = tmp  # nc_vars[ncvar]['val']
            fout.close()
        elif (ncvar == 'hfx_1m_ec'): #this is to save all the wspd of different levels in the same file
            hfx_vars = list(nc_vars.keys())[13:15]
            for var_hfx in hfx_vars:
                # Now we record the desirable variable in the netcdf example: RH, AirTC and we transform the nans in the fillval value
                var = fout.createVariable(var_hfx, nc_vars[var_hfx]['dtype'], nc_vars[var_hfx]['dims'],
                                          zlib=True, fill_value=self.fillval)
                # set a bunch of netCDF dataset  or group attributes at once using a python dictionary
                var.setncatts(nc_vars[var_hfx]['attrs'])
                tmp = nc_vars[var_hfx]['val']
                print("Setting variable %s (shape %s) with shape %s from tmp with shape %s" % \
                      (var_hfx, var.shape, tmp[~tmp.mask].shape, tmp.shape))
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
            if (ncvar == 'u_star_1m_ec' or ncvar == 'u_star_3m_ec' or ncvar == 'L_3m_ec' or ncvar == 'zeta_3m_ec' or ncvar == 'uw_3m_ec' or ncvar == 'vw_3m_ec' or ncvar == 'wT_3m_ec' or ncvar =='hfx_3m_ec'):
                continue
            #ncvar are declared in _nc_vars
            self.retrieve_stations(ncvar,st_file=self.st_file)
            self.write_subperiod_var(ncvar, outdir)


    def calculation_friction_vel_ec(self):
        def open_calculate_needed_vars():
            # We load wind components from level1c
            Freq = '20L'
            dat_nb = 2  # dat_nb=1 refers to datalogger1 and dat_nb=2 refers to datalogger2
            path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1c/3dsonics/u.nc'  # Path where it is u file
            u = open_datalogger_netcdf(path, Freq, dat_nb)
            # u = u['2019-09-06 00:00:00':'2019-09-09 00:00:00']
            u = u.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

            path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1c/3dsonics/v.nc'  # Path where it is v file
            v = open_datalogger_netcdf(path, Freq, dat_nb)
            # v = v['2019-09-06 00:00:00':'2019-09-09 00:00:00']
            v = v.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

            path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1c/3dsonics/w.nc'  # Path where it is w file
            w = open_datalogger_netcdf(path, Freq, dat_nb)
            # v = v['2019-09-06 00:00:00':'2019-09-09 00:00:00']
            w = w.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

            # We load air density (rho)
            rho = open_datalogger_netcdf(
                path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/air_density/rho.nc', Freq='1S', dat_nb=1)
            rho = rho.replace(-9999, np.nan)
            # We do a 15-min average
            rho_avg15min = rho.resample('15min', label='right').mean()  # from 00:00:00.00 to 00:14:59.98

            path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/3dsonics/tson.nc'  # Path where it is tson file
            tson = open_datalogger_netcdf(path, Freq, dat_nb)
            tson = tson.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
            # We do a 15-min average
            tson_avg15min = tson.resample('15min', label='right').mean()  # from 00:00:00.00 to 00:14:59.98

            days_campaign = list(OrderedDict.fromkeys(list(u.index.day)))
            initial_time = u.index[0]
            end_time = initial_time + timedelta(days=1) - timedelta(seconds=0.02)
            sonics3d = list(range(len(days_campaign)))
            tson_rho_avg15min_list = list(range(len(days_campaign)))
            horiz_wspd_avg15min_list = list(range(len(days_campaign)))
            for i in range(len(days_campaign)):
                print(i)
                print(initial_time)
                print(end_time)
                sonics3d[i] = pd.concat(
                    [u[initial_time:end_time], v[initial_time:end_time], w[initial_time:end_time],
                     tson[initial_time:end_time]],
                    axis=1)
                #We calculate 15min average of horizontal wind speed of 3dsonics
                horiz_wspd_avg15min_list[i]= (pd.concat([hor_wspd(u.u01[initial_time:end_time], v.v01[initial_time:end_time]),hor_wspd(u.u03[initial_time:end_time],
                                                                     v.v03[initial_time:end_time])],keys=['hor_wspd01','hor_wspd03'],axis=1)).resample('15min', label='right').mean()
                tson_rho_avg15min_list[i] = pd.concat(
                    [rho_avg15min[initial_time+ timedelta(seconds=0.02):end_time+ timedelta(seconds=0.02)],
                     tson_avg15min[initial_time+ timedelta(seconds=0.02):end_time+ timedelta(seconds=0.02)]],
                    axis=1)
                initial_time = end_time + timedelta(seconds=0.02)
                end_time = end_time + timedelta(days=1)

            del u, v, w, tson

            return sonics3d, tson_rho_avg15min_list, days_campaign, horiz_wspd_avg15min_list

        def ec_method(sonics3d_second_rotation, days_campaign, tson_rho_avg15min_list,horiz_wspd_avg15min_list):
            heights_wind = [1,3]  # Heights for wind sensors
            u01w01 = list(range(len(days_campaign)))
            u03w03 = list(range(len(days_campaign)))
            uw = pd.DataFrame()
            v01w01 = list(range(len(days_campaign)))
            v03w03 = list(range(len(days_campaign)))
            vw = pd.DataFrame()
            w01T01 = list(range(len(days_campaign)))
            w03T03 = list(range(len(days_campaign)))
            wT = pd.DataFrame()
            friction_velocity_1m = list(range(len(days_campaign)))
            friction_velocity_3m = list(range(len(days_campaign)))
            friction_velocity_surface = list(range(len(days_campaign)))
            friction_velocities = pd.DataFrame()
            L_1m = list(range(len(days_campaign)))
            L_3m = list(range(len(days_campaign)))
            L_total = pd.DataFrame()
            buoy_flux01 = list(range(len(days_campaign)))
            buoy_flux03 = list(range(len(days_campaign)))
            buoyancy_fluxes = pd.DataFrame()

            for i in range(len(
                    days_campaign)):  # We calculate friction velocity to each day (for memory issues it is not possible to do everything in the same loop)

                ################################### EDDY COVARIANCE METHOD TO CALCULATE FRICTION VELOCITY##########################################
                # function cov of python calculate the covariance by dividing per n-1 instead of n
                # when there is a nan automatically cov deletes that pair of data
                # min_periods=30000 makes that the covariance is only calculated when there are at least 10min of data. If this not happen then it is written a nan
                u01w01[i] = sonics3d_second_rotation[i].groupby(
                    pd.Grouper(freq='15Min', closed='left', label='right')).apply(
                    lambda x: x['u01'].cov(x['w01'], min_periods=30000))
                v01w01[i] = sonics3d_second_rotation[i].groupby(
                    pd.Grouper(freq='15Min', closed='left', label='right')).apply(
                    lambda x: x['v01'].cov(x['w01'], min_periods=30000))
                u03w03[i] = sonics3d_second_rotation[i].groupby(
                    pd.Grouper(freq='15Min', closed='left', label='right')).apply(
                    lambda x: x['u03'].cov(x['w03'], min_periods=30000))
                v03w03[i] = sonics3d_second_rotation[i].groupby(
                    pd.Grouper(freq='15Min', closed='left', label='right')).apply(
                    lambda x: x['v03'].cov(x['w03'], min_periods=30000))
                #We use the complete equation to calculate friction velocity
                u_star_1m = ((abs(u01w01[i])) ** (2) + (abs(v01w01[i])) ** (2)) ** (1 / 4)
                u_star_3m = ((abs(u03w03[i])) ** (2) + (abs(v03w03[i])) ** (2)) ** (1 / 4)
                # u_star_1m = (abs(u01w01)) ** (1 / 2)
                # u_star_3m = (abs(u03w03)) ** (1 / 2)

                # Linear extrapolation to calculate friction velocity at surface
                # u*(z=1)=a*1+u*0
                # u*(z=3)=a*3+u*0
                # u*0=u(z=1)-a   u*0=u(Z=3)-3a  -->  a= [u(z=3) - u(z=1)]/2
                a = (u_star_3m - u_star_1m) / 2
                friction_velocity_1m[i] = u_star_1m.to_frame(name='u_star_1m')
                friction_velocity_3m[i] = u_star_3m.to_frame(name='u_star_3m')
                u_star = (u_star_1m - a).to_frame(name='u_star_surf')
                friction_velocity_surface[i] = u_star
                # friction_velocity_3m_surface=friction_velocity_3m-3*a

                ########################### L CALCULATION FROM EDDY COVARIANCE ##############################
                w01T01[i] = sonics3d_second_rotation[i].groupby(
                    pd.Grouper(freq='15Min', closed='left', label='right')).apply(
                    lambda x: x['tson01'].cov(x['w01'], min_periods=30000))
                w03T03[i] = sonics3d_second_rotation[i].groupby(
                    pd.Grouper(freq='15Min', closed='left', label='right')).apply(
                    lambda x: x['tson03'].cov(x['w03'], min_periods=30000))
                g = 9.8
                k = 0.4
                #rho = 1.2  # air density; constant?
                cp = 1004  # [J kg-1 K-1] = [W s kg-1 K-1] = [m2 s-2 K-1]
                L_1m[i] = (-(tson_rho_avg15min_list[i].tson01 * (u_star_1m) ** 3) / (k * g * w01T01[i])).to_frame(
                    name='L_1m')
                L_3m[i] = (-(tson_rho_avg15min_list[i].tson03 * (u_star_3m) ** 3) / (k * g * w03T03[i])).to_frame(
                    name='L_3m')
                buoy_flux01[i] = (tson_rho_avg15min_list[i].rho005 * cp * w01T01[i]).to_frame(name='buoy_01')
                buoy_flux03[i] = (tson_rho_avg15min_list[i].rho005 * cp * w03T03[i]).to_frame(name='buoy_03')

                ########################### z0 CALCULATION FROM EDDY COVARIANCE ##############################
                for j in horiz_wspd_avg15min_list[i].index:
                    x = np.array(np.log(heights_wind)).reshape((-1, 1))
                    y = np.array(horiz_wspd_avg15min_list[i].loc[j])
                if np.count_nonzero(np.isnan(y)) == 0 and np.count_nonzero(np.isnan(x.astype(float))) == 0:
                    model = LinearRegression().fit(x, y)
                    intercept = model.intercept_  # intercept
                    slope = (model.coef_).item()  # slope
                    ust[i] = kappa * slope
                    z0[i] = np.exp(-intercept / slope)

            print('first step done')
            for i in range(len(days_campaign)):
                uw = uw.append(pd.concat([u01w01[i], u03w03[i]], axis=1, keys=['u01w01', 'u03w03']))
                vw = vw.append(pd.concat([v01w01[i], v03w03[i]], axis=1, keys=['v01w01', 'v03w03']))
                wT = wT.append(pd.concat([w01T01[i], w03T03[i]], axis=1, keys=['w01T01', 'w03T03']))

                friction_velocities = friction_velocities.append(pd.concat(
                    [friction_velocity_surface[i], friction_velocity_1m[i], friction_velocity_3m[i]], axis=1))

                buoyancy_fluxes = buoyancy_fluxes.append(pd.concat([buoy_flux01[i], buoy_flux03[i]], axis=1))

                L_total = L_total.append(pd.concat([L_1m[i], L_3m[i]], axis=1))

            print('second step done')
            zeta_total = pd.DataFrame()
            zeta_total['1/L'] = 1/L_total.L_1m
            zeta_total['3/L'] = 3/ L_total.L_3m
            del friction_velocity_1m, friction_velocity_3m, friction_velocity_surface, L_1m, L_3m, buoy_flux01, buoy_flux03, u01w01, u03w03, v01w01, v03w03, w01T01, w03T03
            return friction_velocities, L_total, buoyancy_fluxes, uw, vw, wT,zeta_total

        sonics3d, tson_rho_avg15min_list, days_campaign = open_calculate_needed_vars()
        friction_velocities, L_total, buoyancy_fluxes, uw, vw, wT,zeta_total = ec_method(sonics3d, days_campaign, tson_rho_avg15min_list,horiz_wspd_avg15min_list)
        return friction_velocities, L_total, buoyancy_fluxes, uw, vw, wT,zeta_total

    def retrieve_friction_vel_level2data_ec(self):
        """ This function calls the functions defined above, assign values to the netcdf variables and creating netcdf files """

        ### We open all the netcdf files of the campaign and save each one in one element of a list (array of arrays)
        friction_velocities, L_total, buoyancy_fluxes, uw, vw, wT, zeta_total = self.calculation_friction_vel_ec() #this function calculates friction velocities through eddy covariance method for whole campaign
        u_star_1m = friction_velocities['u_star_1m'].to_numpy()
        u_star_3m = friction_velocities['u_star_3m'].to_numpy()
        u_star_surf = friction_velocities['u_star_surf'].to_numpy()
        buoy_1m = buoyancy_fluxes['buoy_01'].to_numpy()
        buoy_3m = buoyancy_fluxes['buoy_03'].to_numpy()
        del buoyancy_fluxes
        L_1m = L_total['L_1m'].to_numpy()
        L_3m = L_total['L_3m'].to_numpy()
        del L_total
        uw_1m = uw['u01w01'].to_numpy()
        uw_3m = uw['u03w03'].to_numpy()
        del uw
        vw_1m = vw['v01w01'].to_numpy()
        vw_3m = vw['v03w03'].to_numpy()
        del vw
        wT_1m = wT['w01T01'].to_numpy()
        wT_3m = wT['w03T03'].to_numpy()
        del wT
        zeta_1m = zeta_total['1/L'].to_numpy()
        zeta_3m = zeta_total['3/L'].to_numpy()
        del zeta_total

        time_vector = [(friction_velocities.index[idx + 1] - friction_velocities.index[0]).total_seconds() for idx
                       in range(len(friction_velocities.index) - 1)]
        time_vector.insert(0, 0)
        self.time = time_vector
        self.initial_datetime = friction_velocities.index[0]

        # We put a mask to differentiate nan values
        self.timesteps = len(self.time)  # number of timesteps
        self.u_star_1m_ec = np.ma.masked_where(np.isnan(u_star_1m), u_star_1m)
        self.u_star_3m_ec = np.ma.masked_where(np.isnan(u_star_3m), u_star_3m)
        self.u_star_surf_ec = np.ma.masked_where(np.isnan(u_star_surf), u_star_surf)
        self.L_1m_ec = np.ma.masked_where(np.isnan(L_1m), L_1m)
        self.L_3m_ec = np.ma.masked_where(np.isnan(L_3m), L_3m)
        self.hfx_1m_ec = np.ma.masked_where(np.isnan(buoy_1m), buoy_1m)
        self.hfx_3m_ec = np.ma.masked_where(np.isnan(buoy_3m), buoy_3m)
        self.uw_1m_ec = np.ma.masked_where(np.isnan(uw_1m), uw_1m)
        self.uw_3m_ec = np.ma.masked_where(np.isnan(uw_3m), uw_3m)
        self.vw_1m_ec = np.ma.masked_where(np.isnan(vw_1m), vw_1m)
        self.vw_3m_ec = np.ma.masked_where(np.isnan(vw_3m), vw_3m)
        self.wT_1m_ec = np.ma.masked_where(np.isnan(wT_1m), wT_1m)
        self.wT_3m_ec = np.ma.masked_where(np.isnan(wT_3m), wT_3m)
        self.zeta_1m_ec = np.ma.masked_where(np.isnan(zeta_1m), zeta_1m)
        self.zeta_3m_ec = np.ma.masked_where(np.isnan(zeta_3m), zeta_3m)
        print("Setting variables ...")
        print(self.u_star_1m_ec.shape)
        print(self.u_star_3m_ec.shape)
        print(self.u_star_surf_ec.shape)
        print(self.L_1m_ec.shape)
        print(self.L_3m_ec.shape)
        print(self.hfx_1m_ec.shape)
        print(self.hfx_3m_ec.shape)
        print(self.uw_1m_ec.shape)
        print(self.uw_3m_ec.shape)
        print(self.vw_1m_ec.shape)
        print(self.vw_3m_ec.shape)
        print(self.wT_1m_ec.shape)
        print(self.wT_3m_ec.shape)
        print(self.zeta_1m_ec.shape)
        print(self.zeta_3m_ec.shape)
        self.write_netcdf()


if __name__ == "__main__":
    x = friction_velocity_level2_15min_ec()
    x.retrieve_friction_vel_level2data_ec()

