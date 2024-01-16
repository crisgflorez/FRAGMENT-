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
from sklearn.linear_model import LinearRegression
from Open_netcdf_files import open_datalogger_netcdf, open_netcdf_sylv
from wind_direction_mean_functions import wind_components, mean_sdir

#In this case I calculate the friction velocity following the law method but using the 3dsonic data processed by Sylvain Dupont
class friction_velocity_level2_15min_law(object):
    """ Class to format data from the campaigns in FRAGMENT """

    #magic method to initiate object
    def __init__(self):
        """ Initialize variables """

        #Directory where we want to save the netcdf files
        #self.out_dir = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/netcdf_files/'
        self.out_dir = '/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev2/'

        #File that contains the latitude, longitude and latitude of each instrument
        self.st_file = '/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_usb/instrument_location_main_site_iceland.xlsx'

        #Name of the variables of the class fidas1_up_level1a
        self.st_lons = 'Longitude(decimal_degrees)'
        self.st_lats = 'Latitude(decimal_degrees)'
        #self.st_alts = 'Elevation(meters)'

        #Initialization of the value of each variable
        self.lon = None
        self.lat = None
        #self.alt = None
        self.u_star_law= None
        self.hfx_law = None
        self.z0_law = None
        self.L_law = None
        self.zeta_law = None

        self.time = None
        self.station_name = 'Paradise'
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


    # Here we define all the variables of the file
    def _nc_vars(self):
        return {
            'u_star_law': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'ms-1',
                    'long_name': "15-minute friction velocity calculated through law of the wall method using 3dsonic data, filtering values when wind speed at second height (1.7m before flooding and 2m after flooding) was fewer than 1.11 ms-1, z/L (where z is the reference height ~ 1.7m) was between -10 and 2 and the difference between predicted and measured wind was higher than 10% ",
                },
                'val': self.u_star_law,
            },
            'hfx_law': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'Wm⁻2 ',
                    'long_name': "15-minute sensible heat flux calculated through law of the wall method using 3dsonic data, filtering values when wind speed at second height (1.7m before flooding and 2m after flooding) was fewer than 1.11 ms-1, z/L (where z is the reference height ~ 1.7m) was between -10 and 2 and the difference between predicted and measured wind was higher than 10% and considering cp=1004 J kg⁻1K and using air density values derived from the campaign",
                },
                'val': self.hfx_law,
            },
            'z0_law': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'm ',
                    'long_name': "15-minute roughness length calculated through law of the wall method using 3dsonic data, filtering values when wind speed at second height (1.7m before flooding and 2m after flooding) was fewer than 1.11 ms-1, z/L (where z is the reference height ~ 1.7m) was between -10 and 2 and the difference between predicted and measured wind was higher than 10%",
                },
                'val': self.z0_law,
            },
            'L_law': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'm',
                    'long_name': "15-minute Obukhov length calculated through law of the wall method using 3dsonic data, filtering values when wind speed at second height (1.7m before flooding and 2m after flooding) was fewer than 1.11 ms-1, z/L (where z is the reference height ~ 1.7m) was between -10 and 2 and the difference between predicted and measured wind was higher than 10%",
                },
                'val': self.L_law,
            },
            'zeta_law': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'adimensional',
                    'long_name': "15-minute z_ref/L (zref is the height of the second 3dsonic 1.7m before flooding and 2m after flooding) calculated through law of the wall method filtering values when wind speed at 1.7m was fewer than 1.11 ms-1, z/L (where z is the reference height ~ 1.7m) was between -10 and 2 and the difference between predicted and measured wind was higher than 10%",
                },
                'val': self.zeta_law,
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
        fname = os.path.join(outdir, "%s_3dsonics.nc" % (ncvar))

        fout = nc(fname, 'w')
        print(fname)

        #First, we create the dimensions of our netcdf file using createDimension method.
        #These dimensions must agree with cm_vars[varname]['dims'] if not there will be a problem later
        for dim in nc_dims:
            print("Creating dimension '%s' with size '%s' ..." % (dim, nc_dims[dim]))
            fout.createDimension(dim, nc_dims[dim])
        global_attributes = {
            'source': "Measurements conducted during FRAGMENT/HiLDA field campaign in Iceland 2021; Data processed by Cristina González Flórez (crisgf95@yahoo.es)",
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
        self.lon = all_stations.x[10]
        self.lat = all_stations.y[10]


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

    def calculation_friction_vel_law(self):
        def open_calculate_needed_vars():
            # We load temperature (t)
            t = open_datalogger_netcdf(path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev1b/rtd_temp/t.nc',
                                       Freq='1S', dat_nb=1)
            t = t.replace(-9999, np.nan)
            # We do a 15-min average
            t_avg15min = t.resample('15min', label='right').mean()  # from 00:00:00.00 to 00:14:59.98

            # We load air density (rho)
            rho = open_datalogger_netcdf(
                path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev2/air_density/rho.nc', Freq='1S', dat_nb=1)
            rho = rho.replace(-9999, np.nan)
            # We do a 15-min average
            rho_avg15min = rho.resample('15min', label='right').mean()  # from 00:00:00.00 to 00:14:59.98

            # We load pressure (p)
            p = open_datalogger_netcdf(
                path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev1b/barometer/p015.nc', Freq='1S', dat_nb=1)
            p = p.replace(-9999, np.nan)
            # We do a 15-min average
            p_avg15min = p.resample('15min', label='right').mean()  # from 00:00:00.00 to 00:14:59.98

            # We load wind speed (wspd) from 3dsonics
            # Open file of Sylvain
            # File before the flooding
            path = '/home/Earth/cgonzal6/Documents/Cristina/iceland/datos_sylvain_islandia/stage_2023/ICELAND_20210810-000000_20210824-233000_15min.nc'
            data_sylv_bf = open_netcdf_sylv(path)
            # Iterate through the dictionary and replace -9999 with np.nan in each DataFrame
            for df_name, df in data_sylv_bf.items():
                data_sylv_bf[df_name] = df.replace(-999, np.nan)

            # File after the flooding
            path = '/home/Earth/cgonzal6/Documents/Cristina/iceland/datos_sylvain_islandia/stage_2023/ICELAND_20210825-000000_20210905-233000_15min.nc'
            data_sylv_af = open_netcdf_sylv(path)
            # Iterate through the dictionary and replace -9999 with np.nan in each DataFrame
            for df_name, df in data_sylv_af.items():
                data_sylv_af[df_name] = df.replace(-999, np.nan)

            #We combine both files in one
            wspd3dsonic_1 = data_sylv_bf['u_sonic_1_0m'].append(data_sylv_af['u_sonic_0_7m'])
            wspd3dsonic_2 = data_sylv_bf['u_sonic_2_0m'].append(data_sylv_af['u_sonic_1_7m'])
            wspd3dsonic_3 = data_sylv_bf['u_sonic_3_0m'].append(data_sylv_af['u_sonic_2_7m'])
            wspd3dsonic_4 = data_sylv_bf['u_sonic_4_0m'].append(data_sylv_af['u_sonic_3_7m'])

            # We load long-wave out (radout)
            radout = open_datalogger_netcdf(
                path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev1b/radiometer/radout.nc', Freq='1S',
                dat_nb=1)
            radout = radout.replace(-9999, np.nan)

            # We calculate skin temperature from radiometer data
            tground = (radout.radout / (5.67 * 10 ** (-8))) ** (
                        1 / 4)  # surface temperature [K] using radiometer equation from manual https://s.campbellsci.com/documents/us/manuals/nr01.pdf
            tground = tground.rename(columns={'radout': 'Tsurf'})
            tground_avg15min = tground.resample('15min', label='right').mean()  # from 00:00:00.00 to 00:14:59.98

            # We select the same periods in Sylvain's data and my data
            wspd3dsonic_1 = wspd3dsonic_1.loc[t_avg15min.index[0]:t_avg15min.index[-1]]
            wspd3dsonic_2 = wspd3dsonic_2.loc[t_avg15min.index[0]:t_avg15min.index[-1]]
            wspd3dsonic_3 = wspd3dsonic_3.loc[t_avg15min.index[0]:t_avg15min.index[-1]]
            wspd3dsonic_4 = wspd3dsonic_4.loc[t_avg15min.index[0]:t_avg15min.index[-1]]
            data_sylv = pd.DataFrame().assign(wspd3dsonic_1=wspd3dsonic_1[0], wspd3dsonic_2=wspd3dsonic_2[0],
                                              wspd3dsonic_3=wspd3dsonic_3[0], wspd3dsonic_4=wspd3dsonic_4[0])
            data_sylv['height_wspd3dsonic_1'] = 1
            data_sylv.height_wspd3dsonic_1.loc['2021-08-25 00:15:00':] = 0.7

            data_sylv['height_wspd3dsonic_2'] = 2
            data_sylv.height_wspd3dsonic_2.loc['2021-08-25 00:15:00':] = 1.7

            data_sylv['height_wspd3dsonic_3'] = 3
            data_sylv.height_wspd3dsonic_3.loc['2021-08-25 00:15:00':] = 2.7

            data_sylv['height_wspd3dsonic_4'] = 4
            data_sylv.height_wspd3dsonic_4.loc['2021-08-25 00:15:00':] = 3.7

            return(data_sylv, tground_avg15min, t_avg15min, p_avg15min, rho_avg15min)

        ########## LAW OF THE WALL  METHOD TO CALCULATE FRICTION VELOCITY ##########################################
        # Stull, 1988
        # To estimate the mean wind speed <U> as a function of height. z. above the ground, we
        # speculate that the following variables are relevant: surface stress (represented by the friction velocity. u*),
        # and surface roughness (represented by the aerodynamic roughness length, zo)'
        # Applying Buckingham Pi Theory:
        # dU/dz = (u* / z k) * phi_m  [1]
        # dtheta/dz = (theta* / z k) * phi_h  [2]
        # where phi_m and phi_h are the universal or similarity functions for momentum and sensible heat fluxes
        # Presently the universal functions derived from the kansas experiment of 1968 by Businger et al (1971) and later modified
        # by Högström (1988) are widely used. Högström (1988) considered important criticisms of the kansas experiment (i.e: wind
        # measurements (Wieringa, 1980) and has recalculated the von kárman constant from k=0.35 to the presently used value of 0.4

        # According to Businger et al (1971) phi_m and phi_h(universal functions) are:
        # Stable: for 0<z/L<1 --> phi_m = 1+4.7*z/L     phi_h=0,74 + 4,7z/L
        # Unstable: for -2<z/L<0 --> phi_m = (1-15z/L)^(-1/4)  phi_h=0,74*(1-9z/L)⁻1/2

        # Based on Businger et al (1971) phi_m and phi_h(universal functions) but recalculated for k=0.4 by Högström:
        # Stable: for 0<z/L<1 --> phi_m = 1+6*z/L  phi_h=0,95 + 7,8z/L
        # Unstable: for -2<z/L<0 --> phi_m = (1-19.3z/L)^(-1/4)   phi_h=0,95*(1-11,6z/L)⁻1/2

        # Integration of eqs [1] and [2] with respect to height yields the velocity and potential temp. profiles in the form:
        # using the definition of the roughness length u(z0)=0 is:
        # u(z)-u(z0)=u(z)=u*/k [lnz/z0 - psi_m(z/L)]
        # theta(z)-theta(z0)= theta*/k* * [lnz/z0 - psi_h(z/L)]

        # where psi_m and psi_h are different similarity functions related to phi_m (similarity function for momentum flux) and phi_h (for sensible heat flux) as:
        # psi_m(zeta)=integral[1-phi_m(zeta)]dzeta/zeta  limits of integral upper=z/L lower=zo/L
        # psi_h(zeta)=integral[1-phi_h(zeta)]dzeta/zeta  limits of integral upper=z/L lower=zo/L
        # For smooth and moderately rough surfaces zo/L is quite small and the lower limit of integration can essentially be replaced by zero

        # <U> = (u * / k) * [ln(z / z0) - psi_m(z/L)]
        # <U> = (u*/k)*[ln(z)-psi_m(z/L)]-(u*/k)*lnz0=A*[ln(z)-psi_m(z/L)]+B
        # u*=k*A  where A is the slope
        # z0=exp(-B/A)  where B is the intercept

        # psi_m and psi_h based on Businger (1971):
        # For stable conditions z/L>0 : psi_m = -4,7*z/L    psi_h = 0,26ln(z/z0)-4,7*z/L
        # For unstable conditions z/L <=0 : psi_m = 2*np.log((1+x)/2)+np.log((1+x**2)/2)-2*(np.arctan(x))+np.pi/2 where x=(1-(15z/L))1/4  # Expression from Paulson, 1970
        # psi_h=2*ln((1+y²)/2) where y = 0,74*(1-9z/L)^1/4

        # psi_m and psi_h based on Businger (1971)+ Högström(1988) are:
        # For stable conditions z/L>0 : psi_m = -6*z/L    psi_h = 0,05ln(z/z0)-7,8*z/L
        # For unstable conditions z/L <=0 : psi_m = 2*np.log((1+x)/2)+np.log((1+x**2)/2)-2*(np.arctan(x))+np.pi/2 where x=(1-(19,3z/L))1/4  # Expression from Paulson, 1970
        # psi_h=2*ln((1+y²)/2) where y = 0,95*(1-11,6z/L)^1/4
        # Last equations for a given Richardson number corresponds with a more than one value of za/L. Nickerson and Smiley (1975) proposed a new expression but it had
        # problem when z/L was very small. Benoît (1977) based on Businger (1971)corrected this issue:
        # psi_m = -ln[(sigma²+1)(sigma0+1)² / (sigma²+1)(sigma+1)²] - 2*[tan⁻1(sigma)-tan⁻1 (sigma0)]]
        # where sigma=(1-15z/L)^(1/4)  sigma0=(1-15zo/L)^(1/4)  Businger (1971)
        # where sigma=(1-19,3z/L)^(1/4)  sigma0=(1-19,3zo/L)^(1/4)  Businger (1971)+ Högström(1988)
        # psi_h = 0,74/k * [ln(z/z0)+2*ln((lambda0-1)/(lambda+1))]
        # where lambda=(1-9z/L)^(1/2)  lambda0=(1-9zo/L)^(1/4)  Businger (1971)
        # psi_h = 0,95/k * [ln(z/z0)+2*ln((lambda0-1)/(lambda+1))]
        # where lambda=(1-11,6z/L)^(1/2)  lambda0=(1-11,6zo/L)^(1/4)  Businger (1971)+ Högström(1988)

        # This way for unstable conditions:
        # U(z) = u*/k [ln(z/zo)+ln[(sigma²+1)(sigma0+1)² / (sigma²+1)(sigma+1)²] + 2*[tan⁻1(sigma)-tan⁻1 (sigma0)]]
        # theta(z)-theta(z0)/theta*= y/k *[ln(z/z0)+2ln(lambda0+1/lambda + 1)]
        # y=0.74 for Businger and y=0.95 for Högstrom
        # To express equation above as: theta(z)-theta(z0)/theta* = 1/k *[ln(z/zo)-psi_h]
        # psi_h=0.26*ln(z/zo)-1.48*ln(lambda0+1/lambda + 1) #Businger
        # psi_h=0,05*ln(z/z0)-1.9*ln(lambda0+1/lambda + 1) #Högstrom

        def psi_m_and_psi_h(z, L, z0, sim_type):
            # sim_type= Similarity function type  sim_type == 'Businger' or sim_type== 'Högstrom'
            zeta = z / L
            zeta0 = z0 / L

            if zeta > 0:  # stable conditions(L > 0)
                if sim_type == 'Businger':
                    psi_m = -4.7 * (zeta-zeta0)  # Following Businger (1971)
                    psi_h = 0.26 * np.log(z / z0) - 4.7 * (zeta-zeta0)
                if sim_type == 'Högstrom':
                    psi_m = -6 * (zeta-zeta0)  # Following Businger+Högström(1988)
                    psi_h = 0.05 * np.log(z / z0) - 7.8 * (zeta-zeta0)

            else:  # neutral (L -> infinity) and unstable (L < 0)  u=u*/k* [ln(z/z0)-psi_m] We apply Benoit(1977) expressions
                if sim_type == 'Businger':
                    sigma = (1 - (15 * zeta)) ** (1 / 4)
                    sigma0 = (1 - (15 * zeta0)) ** (1 / 4)
                    psi_m = -np.log(
                        ((sigma0 ** 2 + 1) * ((sigma0 + 1) ** 2)) / ((sigma ** 2 + 1) * ((sigma + 1) ** 2))) - 2 * (
                                        np.arctan(sigma) - np.arctan(sigma0))
                    lambd = (1 - (9 * zeta)) ** (1 / 2)
                    lambda0 = (1 - (9 * zeta0)) ** (1 / 2)
                    psi_h = 0.26 * np.log(z / z0) - 1.48 * np.log((lambda0 + 1) / (lambd + 1))

                if sim_type == 'Högstrom':
                    sigma = (1 - (19.3 * zeta)) ** (1 / 4)
                    sigma0 = (1 - (19.3 * zeta0)) ** (1 / 4)
                    psi_m = -np.log(
                        ((sigma0 ** 2 + 1) * ((sigma0 + 1) ** 2)) / ((sigma ** 2 + 1) * ((sigma + 1) ** 2))) - 2 * (
                                        np.arctan(sigma) - np.arctan(sigma0))
                    lambd = (1 - (11.6 * zeta)) ** (1 / 2)
                    lambda0 = (1 - (11.6 * zeta0)) ** (1 / 2)
                    psi_h = 0.05 * np.log(z / z0) - 1.9 * np.log((lambda0 + 1) / (lambd + 1))

            return psi_m, psi_h

        def law_method(data_sylv, tground_avg15min, t_avg15min, rho_avg15min):
            # constants for ust calculation
            # rho = 1.2                              # air density [kg/m³]; constant? --> I have calculated it with data from campaign so better to use that file
            cp = 1004  # [J kg-1 K-1] = [W s kg-1 K-1] = [m2 s-2 K-1]
            #heights_wind = [0.4, 0.8, 2, 5, 10]  # Heights for wind sensors
            #heights_temp = [1, 2, 4, 8]  # Heights for temp sensors
            kappa = 0.4
            Rd = 287  # universal gas constant for dry air, [J kg-1 K-1]
            g = 9.81  # Gravity
            tref = t_avg15min['t02'] + 273.15  # [K] temperature at reference height
            theta = (tref) * (1000 / p_avg15min['p015']) ** (Rd / cp)  # potential temperature at reference height
            theta = pd.DataFrame(theta, columns=['theta'])

            # START ITERATIONS
            # fit log wind profile assuming neutral conditions as a first guess; then correct for stability
            ust = [None] * (t_avg15min.shape[0])
            z0 = [None] * (t_avg15min.shape[0])
            wth = [None] * (t_avg15min.shape[0])
            wth_old = [None] * (t_avg15min.shape[0])
            hfx = [None] * (t_avg15min.shape[0])
            L = [None] * (t_avg15min.shape[0])
            zeta_ref = [None] * (t_avg15min.shape[0])
            psi_m = pd.DataFrame(index=t_avg15min.index, columns=['1', '2', '3', '4'])
            psi_h = pd.DataFrame(index=t_avg15min.index, columns=['1', '2', '3', '4'])
            Ch = pd.DataFrame(index=t_avg15min.index, columns=['Ch'])
            aerres = pd.DataFrame(index=t_avg15min.index, columns=['aerres'])
            ust_complete = [[] for _ in range(t_avg15min.shape[0])]
            z0_complete = [[] for _ in range(t_avg15min.shape[0])]
            zeta_ref_complete = [[] for _ in range(t_avg15min.shape[0])]
            wth_control_group = [[] for _ in range(t_avg15min.shape[0])]

            u_pred = [None] * (t_avg15min.shape[0])
            dif_pred = [None] * (t_avg15min.shape[0])

            for i in range(t_avg15min.shape[0]):
                print(i)
                zref = data_sylv.height_wspd3dsonic_2[i]  # I chose 1.7m (height of the third 2dsonic and second temp. sensor) as reference height as we have both temp and wind data and we can compare with eddy cov method at 1 and 3m

                ust[i] = 0.1  # first guess
                z0[i] = 0.01  # first guess
                ust_old = 9999
                z0_old = 9999
                wth[i] = 200 / (rho_avg15min.rho005[i] * cp)  # first guess
                uiterations = 0
                print(ust[i])
                ust_complete[i].append(ust[i])
                z0_complete[i].append(z0[i])

                while (abs(ust_old - ust[i]) > 0.01 * abs(ust_old)) and (abs(z0_old - z0[i]) > 0.01 * abs(z0_old)):
                    print('first while')
                    print(uiterations)
                    if (data_sylv['wspd3dsonic_4'][i] > data_sylv['wspd3dsonic_3'][i]) and (
                            data_sylv['wspd3dsonic_3'][i] > data_sylv['wspd3dsonic_2'][i]) and (
                            data_sylv['wspd3dsonic_2'][i] > data_sylv['wspd3dsonic_1'][i]) and (data_sylv['wspd3dsonic_2'][i] > 1.11):
                        if (uiterations >= 50):
                            print('More than 50 iterations')
                            break
                        # if (abs(ust_old - ust[i]) > 0.01*abs(ust_old)) and (z0[i] < 1*10**(-4) or ust[i] < 0.1) and (uiterations >= 10):
                        #    print('break now')
                        #    break

                        uiterations = uiterations + 1
                        ust_old = ust[i]
                        z0_old = z0[i]

                        if (uiterations == 1):
                            x = np.array(np.log([data_sylv.height_wspd3dsonic_1[i],data_sylv.height_wspd3dsonic_2[i],data_sylv.height_wspd3dsonic_3[i],data_sylv.height_wspd3dsonic_4[i]])).reshape((-1, 1))
                            y = np.array([data_sylv['wspd3dsonic_1'][i],data_sylv['wspd3dsonic_2'][i],data_sylv['wspd3dsonic_3'][i],data_sylv['wspd3dsonic_4'][i]])
                        else:
                            x = (np.array(np.log([data_sylv.height_wspd3dsonic_1[i],data_sylv.height_wspd3dsonic_2[i],data_sylv.height_wspd3dsonic_3[i],data_sylv.height_wspd3dsonic_4[i]])) - np.array(psi_m.iloc[i, 0:5])).reshape((-1, 1))
                            y = np.array([data_sylv['wspd3dsonic_1'][i],data_sylv['wspd3dsonic_2'][i],data_sylv['wspd3dsonic_3'][i],data_sylv['wspd3dsonic_4'][i]])

                        if np.count_nonzero(np.isnan(y)) == 0 and np.count_nonzero(np.isnan(x.astype(float))) == 0:
                            model = LinearRegression().fit(x, y)
                            intercept = model.intercept_  # intercept
                            slope = (model.coef_).item()  # slope
                            ust[i] = kappa * slope
                            z0[i] = np.exp(-intercept / slope)
                            u_pred[i] = slope * x.reshape((1, -1)) + intercept
                            dif_pred[i] = (abs(100 - (u_pred[i] * 100 / np.array(y)))).mean()
                        else:
                            ust[i] = np.nan
                            z0[i] = np.nan

                        print(ust[i])
                        print(z0[i])

                        ust_complete[i].append(ust[i])
                        z0_complete[i].append(z0[i])

                        # Now we compute hfx (wth) and L using ust
                        iterations = 0
                        wth_old[i] = 9999
                        wth_control = []
                        wth_control.append(wth[i])
                        while abs(wth_old[i] - wth[i]) > 0.01 * abs(wth_old[i]):
                            if (iterations >= 50):
                                print('More than 50 iterations')
                                break

                            print('second while')
                            iterations = iterations + 1
                            wth_old[i] = wth[i]
                            L[i] = (-theta['theta'][i] * ust[i] ** 3) / (kappa * g * wth[i])
                            zeta_ref[i] = zref/ L[i]  # zeta_ref=z/L where z here is the height of the second 3dsonic
                            sim_type = 'Högstrom'  # Similarity function type it can be 'Businger' or 'Högstrom'
                            psi_m['1'][i], psi_h['1'][i] = psi_m_and_psi_h(data_sylv.height_wspd3dsonic_1[i], L[i], z0[i], sim_type)
                            psi_m['2'][i], psi_h['2'][i] = psi_m_and_psi_h(data_sylv.height_wspd3dsonic_2[i], L[i], z0[i], sim_type)
                            psi_m['3'][i], psi_h['3'][i] = psi_m_and_psi_h(data_sylv.height_wspd3dsonic_3[i], L[i], z0[i], sim_type)
                            psi_m['4'][i], psi_h['4'][i] = psi_m_and_psi_h(data_sylv.height_wspd3dsonic_4[i], L[i], z0[i], sim_type)

                            Ch['Ch'][i] = (kappa ** 2) / (
                                        (np.log(zref / z0[i]) - psi_m['2'][i]) * (np.log(zref / z0[i]) - psi_h['2'][i]))
                            aerres['aerres'][i] = 1 / (Ch['Ch'][i] * data_sylv['wspd3dsonic_2'][i])
                            wth[i] = (tground_avg15min[i] - tref[i]) / aerres['aerres'][i]
                            wth_control.append(wth[i])
                            print(iterations)
                            print(wth[i])
                            print(abs(wth_old[i] - wth[i]))
                            print(0.01 * abs(wth_old[i]))
                            # if (L[i]>1 or L[i]<-0.2 ):
                            #    print('L is >1 or <-0.2')
                            #    break

                        wth_control_group[i].append(wth_control)
                        hfx[i] = rho_avg15min.rho005[i] * cp * wth_old[i]  # We calculate sensible heat flux in [W m-2]
                        # if wth[i] > 0:
                        #    wst[i] = ((g / theta[i]) * wth[i] * pblh[i]) ** (1 / 3)  # [m s - 1]
                        # else:
                        #    wst[i] = -((g / theta[i]) * abs(wth[i]) * pblh[i]) ** (1 / 3)  # [m s - 1]
                    else:
                        ust[i] = np.nan
                        z0[i] = np.nan
                        wth_old[i] = np.nan
                        hfx[i] = np.nan
                        # wst[i] = np.nan
                        # if wth[i] > 0 :
                        #    wst[i] = ((g / theta[i]) * wth[i] * pblh[i])**(1/3)  #[m s - 1]
                        # else:
                        #    wst[i] = -((g / theta[i]) * abs(wth[i]) * pblh[i])**(1/3)  #[m s - 1]

            return (ust,z0,hfx,zeta_ref,L,dif_pred)


        def convert_to_dataframe(ust, z0, hfx, zeta_ref, L, dif_pred,t_avg15min):
            # We convert the results to dataframes
            ust = pd.DataFrame(ust)
            ust.index = t_avg15min.index
            ust.columns = ['u_star_law']
            z0 = pd.DataFrame(z0)
            z0.index = t_avg15min.index
            z0.columns = ['z0_law']
            hfx = pd.DataFrame(hfx)
            hfx.index = t_avg15min.index
            hfx.columns = ['hfx_law']
            zeta_ref = pd.DataFrame(zeta_ref)
            zeta_ref.index = t_avg15min.index
            zeta_ref.columns = ['zref/L']
            L = pd.DataFrame(L)
            L.index = t_avg15min.index
            L.columns = ['L']

            dif_pred = pd.DataFrame(dif_pred)
            dif_pred.index = t_avg15min.index
            dif_pred.columns = ['diff']
            return (ust, z0, hfx, zeta_ref, L, dif_pred)

        def filter_zeta_dif(zeta_ref, dif_pred, t_avg15min, ust, hfx, z0, L):
            ###Two filters: z/L>2 and <-10 + Difference between predicted wind and measurement > 10%
            filter_zeta_dif = zeta_ref.iloc[
                np.where((zeta_ref['zref/L'] < 2) & (zeta_ref['zref/L'] > -10) & (dif_pred['diff'] < 10))].index
            ust_filter_zeta_dif = ust.loc[filter_zeta_dif]
            ust_filter_zeta_dif = ust_filter_zeta_dif.reindex(
                pd.date_range(start=t_avg15min.index[0], end=t_avg15min.index[-1],
                              freq='15min'))  # Filling the gaps with NaN
            hfx_filter_zeta_dif = hfx.loc[filter_zeta_dif]
            hfx_filter_zeta_dif = hfx_filter_zeta_dif.reindex(
                pd.date_range(start=t_avg15min.index[0], end=t_avg15min.index[-1],
                              freq='15min'))  # Filling the gaps with NaN
            z0_filter_zeta_dif = z0.loc[filter_zeta_dif]
            z0_filter_zeta_dif = z0_filter_zeta_dif.reindex(
                pd.date_range(start=t_avg15min.index[0], end=t_avg15min.index[-1],
                              freq='15min'))  # Filling the gaps with NaN
            zeta_filter_zeta_dif = zeta_ref.loc[filter_zeta_dif]
            zeta_filter_zeta_dif = zeta_filter_zeta_dif.reindex(
                pd.date_range(start=t_avg15min.index[0], end=t_avg15min.index[-1],
                              freq='15min'))  # Filling the gaps with NaN
            L_filter_zeta_dif = L.loc[filter_zeta_dif]
            L_filter_zeta_dif = L_filter_zeta_dif.reindex(
                pd.date_range(start=t_avg15min.index[0], end=t_avg15min.index[-1],
                              freq='15min'))  # Filling the gaps with NaN
            return (ust_filter_zeta_dif, hfx_filter_zeta_dif, z0_filter_zeta_dif, zeta_filter_zeta_dif,L_filter_zeta_dif)

        data_sylv, tground_avg15min, t_avg15min, p_avg15min, rho_avg15min = open_calculate_needed_vars()
        ust,z0,hfx,zeta_ref,L,dif_pred = law_method(data_sylv, tground_avg15min, t_avg15min, rho_avg15min)
        ust, z0, hfx, zeta_ref, L, dif_pred = convert_to_dataframe(ust, z0, hfx, zeta_ref, L, dif_pred,t_avg15min)
        ust_filter_zeta_dif, hfx_filter_zeta_dif, z0_filter_zeta_dif, zeta_filter_zeta_dif,L_filter_zeta_dif = filter_zeta_dif(zeta_ref, dif_pred, t_avg15min, ust, hfx, z0,L)

        return(ust_filter_zeta_dif, hfx_filter_zeta_dif, z0_filter_zeta_dif, zeta_filter_zeta_dif, L_filter_zeta_dif)

    def retrieve_friction_vel_law_level2data(self):
        """ This function calls the functions defined above, assign values to the netcdf variables and creating netcdf files """

        ### We open all the netcdf files of the campaign and save each one in one element of a list (array of arrays)
        ust_filter_zeta_dif, hfx_filter_zeta_dif, z0_filter_zeta_dif, zeta_filter_zeta_dif, L_filter_zeta_dif= self.calculation_friction_vel_law() #this function calculates friction velocities through eddy covariance method for whole campaign
        u_star_law = ust_filter_zeta_dif['u_star_law'].to_numpy()
        hfx_law = hfx_filter_zeta_dif['hfx_law'].to_numpy()
        z0_law = z0_filter_zeta_dif['z0_law'].to_numpy()
        zeta_law = zeta_filter_zeta_dif['zref/L'].to_numpy()
        L_law = L_filter_zeta_dif['L'].to_numpy()

        time_vector = [(ust_filter_zeta_dif.index[idx + 1] - ust_filter_zeta_dif.index[0]).total_seconds() for idx
                       in range(len(ust_filter_zeta_dif.index) - 1)]
        time_vector.insert(0, 0)
        self.time = time_vector
        self.initial_datetime = ust_filter_zeta_dif.index[0]

        # We put a mask to differentiate nan values
        self.timesteps = len(self.time)  # number of timesteps
        self.u_star_law = np.ma.masked_where(np.isnan(u_star_law), u_star_law)
        self.hfx_law = np.ma.masked_where(np.isnan(hfx_law), hfx_law)
        self.z0_law = np.ma.masked_where(np.isnan(z0_law), z0_law)
        self.zeta_law = np.ma.masked_where(np.isnan(zeta_law), zeta_law)
        self.L_law = np.ma.masked_where(np.isnan(L_law), L_law)

        print("Setting variables ...")
        print(self.u_star_law.shape)
        print(self.hfx_law.shape)
        print(self.z0_law.shape)
        print(self.zeta_law.shape)
        print(self.L_law.shape)
        self.write_netcdf()


if __name__ == "__main__":
    x = friction_velocity_level2_15min_law()
    x.retrieve_friction_vel_law_level2data()

