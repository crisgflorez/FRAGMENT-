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
from Open_netcdf_files import open_datalogger_netcdf,open_psd_level2_netcdf

#We create a netcdf file for the whole campaign of terminal velocity for each size interval and timestamp
#We use air density calculated for the campaign

class terminal_vel_level2(object):

    #magic method to initiate object
    def __init__(self, curdate=None, frequency='1S'):
        """ Initialize variables """
        #curdate is specified outside the class. For data of Morocco curdate=['20190902', '20191001']
        self.curdate = curdate or [(pd.datetime.now()-pd.Timedelta(days=1)).strftime("%Y%m%d")]
        ###For some applications we decided to aggregate by two the intervals of the fidas
        # if aggreg_int=True we aggregate the intervals if aggreg_int=False we don't aggregate them
        self.aggreg_int = False

        #Frequency of the data, in our case 1s
        self.frequency = frequency
        #Directory where we want to save the netcdf files
        self.out_dir = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2'

        #File that contains the latitude, longitude and atitude of each instrument
        self.st_file = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_usb/GARMINS/Instrumentation_ElBour_2019_FRAGMENT.xlsx'

        #Name of the variables of the class datalogger1_level1a
        self.st_lons = 'Longitude(decimal_degrees)'
        self.st_lats = 'Latitude(decimal_degrees)'
        self.st_alts = 'Elevation(meters)'

        #Initialization of the value of each variable
        self.lon = None
        self.lat = None
        self.alt = None
        self.terminal_vel = None

        self.time = None
        self.station_name = 'El_Bour'
        self.station = 1 #because there is only one station
        self.nb_size_intervals= None

        #For invalid values we put -9999
        self.fillval = -9999

        #We create a timestamp for the whole period of the campaign (2nd sept to 1st oct 2019) --> This is valid for creating files per month
        #self.timesteps = pd.date_range('%s 17:59:28' % current_date[0], '%s 08:00:00' % current_date[-1], freq='1S')

        #We create a timestamp from 2nd sept 00:00:00 UTC to 1st Oct 23:59:59UTC --> This is valid for creating a netcdf for the whole campaign
        self.timesteps = pd.date_range('%s 00:00:00' % current_date[0], '20191001 23:59:59', freq='1S')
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
            'nb_size_intervals': self.nb_size_intervals,
        }


    # Here we define all the variables of datalogger1 for which there will be a netcdf file
    def _nc_vars(self):
        return {
            'terminal_vel': {
                'dims': ('time','nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'ms-1',
                    'long_name': "Terminal velocity with Cunninghan's correction in Stokes regime for each size interval of the Fidas (refered to the sqrt(diam_min*diam_max) of the interval) calculated using air density of the campaign (derived using temperature and relative humidity at 0.5m and pressure at 1.5m) ",
                },
                'val': self.terminal_vel,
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
        cm_vars['time']['val'] = np.arange(nc_dims['time'])*float(self.frequency[:-1])
        #cm_vars['time']['attrs']['units'] = cm_vars['time']['attrs']['units']\
        #        % (m_timesteps[0].strftime('%Y-%m-%d %H:%M:%S'))  #This is for 1 file per month
        cm_vars['time']['attrs']['units'] = cm_vars['time']['attrs']['units']\
                % (self.timesteps[0].strftime('%Y-%m-%d %H:%M:%S'))  #This is for 1 file for the whole campaign

        #We create init_ncvar of the dimensions of the whole month (ex for 1st iteration: from 1st to 30th sept) and we fill it with data from datalogger1 (ex for 1st iteration: from 2nd sept to 30sept)
        #init_ncvar = np.ma.masked_array(np.ones(nc_dims['time'])*np.nan)
        #init_ncvar[mts_slices] = nc_vars[ncvar]['val'][ts_slices] ##This is for 1 file per month
        #init_ncvar = nc_vars[ncvar]['val']
        #nc_vars[ncvar]['val'] = np.ma.masked_where(np.isnan(init_ncvar), init_ncvar)


        #nc_vars[ncvar]['val'] = nc_vars[ncvar]['val'][ts_slices]

        fname = os.path.join(outdir, "%s_cunninghan_correction_mean_diam_modified.nc" % (ncvar))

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

        if (ncvar == 'terminal_vel'):
            #Now we record the desirable variable in the netcdf example: RH, AirTC and we transform the nans in the fillval value
            var = fout.createVariable(ncvar, nc_vars[ncvar]['dtype'], nc_vars[ncvar]['dims'],
                                      zlib=True, fill_value=self.fillval)
            #set a bunch of netCDF dataset  or group attributes at once using a python dictionary
            var.setncatts(nc_vars[ncvar]['attrs'])
            tmp = nc_vars[ncvar]['val']
            print("Setting variable %s (shape %s) with shape %s from tmp with shape %s" % \
                (ncvar, var.shape, tmp[~tmp.mask].shape, tmp.shape))
            var[:] = tmp #nc_vars[ncvar]['val']
            print('finish')
            fout.close()


    def retrieve_stations(self, ncvar, st_file=None):
        """ Read txt file and load coords, to be called after the AERONET """

        inp_file = st_file or self.st_file
        print("Station file:", inp_file)

        all_stations = pd.read_excel(inp_file)
        self.alt = all_stations.zcoord[17]
        self.lon = all_stations.xcoord[1]
        self.lat = all_stations.ycoord[1]


    def write_netcdf(self, curdate=None):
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
        for ncvar in self._nc_vars():
            outdir = os.path.join(self.out_dir, 'terminal_vel')


            if not os.path.exists(outdir):
                os.makedirs(outdir)

            # We create one netcdf file per month or for the whole period of the campaign
            for mon in mfiles:
                #print(mon, ncvar, outdir)
                #mon is of the way: ['202004']
                #ncvar are declared in _nc_vars
                self.retrieve_stations(ncvar,st_file=self.st_file)
                self.write_monthly_var(mon, ncvar, outdir)

    def calculate_terminal_velocity(self):

        # Open air density file
        rho_air = open_datalogger_netcdf(
            path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/air_density/rho.nc', Freq='1S',
            dat_nb=1)
        # Constants
        viscosity = 1.45 * 10 ** (-5)  # kinematic viscosity in m²/s
        rho_dust = 2500  # dust density=2500 kg/m³
        rho_air = rho_air.replace(-9999, np.nan)
        density_ratio = (rho_dust - rho_air.rho005) / rho_air.rho005  # particle-to-air density ratio defined as rho_dust/rho_air in kg/m³

        gravity = 9.8  # in m/s²

        # We read the diameters of the fidas
        path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_fidas1_15avg_20191001_101500_filtered.nc'
        psd_fidas1_avg15, diameters = open_psd_level2_netcdf(path)
        del psd_fidas1_avg15


        def aggregation_intervals(diameters):
            diameters_aggregate_min = []
            diameters_aggregate_max = []
            for idx, i in enumerate(range(0, diameters.shape[0], 2)):
                diameters_aggregate_min.append(diameters.iloc[i, 0])
                diameters_aggregate_max.append(diameters.iloc[i + 1, 2])

            diameters = pd.DataFrame({'diam_min': diameters_aggregate_min, 'diam_max': diameters_aggregate_max})
            # We calculate mean_diameter for each interval
            diameters['diam_mean'] = diameters.diam_min + ((diameters.diam_max - diameters.diam_min) / 2)
            return diameters
        if self.aggreg_int == True:
            diameters=aggregation_intervals(diameters)

        # We calculate mean_log_diameter for each interval
        #mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
        #            np.log(diameters.diam_max) - np.log(diameters.diam_min))
        mean_log_diam =np.sqrt(diameters.diam_min * diameters.diam_max)

        # As we use the 1second resolution of air_density, we have 1s density ratios and there are 78 size intervals
        # So terminal velocity is a matrix of timestamps x 78

        FREEMP = 0.065*10**(-6)  # free mean path length in m

        terminal_vel_dataframe = pd.DataFrame()
        for idx, i in enumerate(mean_log_diam):
            print(i, idx)
            # CUNNINGHAN CORRECTION
            CC = 1 + ((2 * FREEMP / (i* 10 ** (-6))) * (1.257 + 0.4 * math.exp(-0.55 * i* 10 ** (-6) / FREEMP)))
            print(CC)
            terminal_vel_dataframe[idx] = (CC*density_ratio * gravity * ((i * 10 ** (-6)) ** 2)) / (18 * viscosity)


        return terminal_vel_dataframe

    def retrieve_terminal_vel_level2data(self, curdate=None):
        """ Read html/csv files daily downloaded from AERONET website """

        curdate = curdate or self.curdate
        dataframe = self.calculate_terminal_velocity()

        #dataframe contains data from 2nd Sept at to 1st Oct at 8UTC
        #We extend from 2nd Sept at 00:00:00 UTC to 1st oct at 23:59:59UTC, filling with NaN  --> This is valid for creating a netcdf for the whole campaign. If it is 1file per month remove the following 2 lines
        time_2 = pd.date_range('20190902 00:00:00', '20191001 23:59:59', tz='UTC', freq='1S')
        dataframe = dataframe.reindex(pd.date_range(start=time_2[0], end=time_2[-1], freq='1s'))  # Filling the gaps with NaN

        # we fill AirTC and RH values from those of the dataframe
        terminal_vel = dataframe.to_numpy()
        print("Setting variables ...")
        #We put a mask to differentiate nan values
        self.nb_size_intervals = dataframe.shape[1]
        self.terminal_vel = np.ma.masked_where(np.isnan(terminal_vel), terminal_vel)
        self.time = dataframe.index.second

        #I make a print to show only valid values. This means i hide masked values
        #print(self.RH[~self.RH.mask])
        self.write_netcdf()



if __name__ == "__main__":
    current_date = ['20190902']
    #current_date = ['20190902', '20191001']
    x =terminal_vel_level2(current_date)
    #print("Formatting for date %s ..." % cl.curdate)
    x.retrieve_terminal_vel_level2data()

