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


#We create monthly netcdf files, one for september and another one for october 2019 but our data ranges from 2nd September to 1st October 2019

class datalogger1_level1a(object):
    """ Class to format data from the campaigns in FRAGMENT """

    #magic method to initiate object
    def __init__(self, curdate=None, frequency='1S'):
        """ Initialize variables """
        #curdate is specified outside the class. For data of Morocco curdate=['20190902', '20191001']
        self.curdate = curdate or [(pd.datetime.now()-pd.Timedelta(days=1)).strftime("%Y%m%d")]
        #Frequency of the data, in our case 1s
        self.frequency = frequency
        #Directory where we want to save the netcdf files
        self.out_dir = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1b'

        #File that contains the latitude, longitude and atitude of each instrument
        self.st_file = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/GARMINS/Instrumentation_ElBour_2019_FRAGMENT.xlsx'

        #Name of the variables of the class datalogger1_level1a
        self.st_lons = 'Longitude(decimal_degrees)'
        self.st_lats = 'Latitude(decimal_degrees)'
        self.st_alts = 'Elevation(meters)'

        #Names of the variables in the original files
        self.t005_var = 'AirTC'
        self.rh005_var = 'RH'
        self.rswin_var = 'SR01Up'
        self.rswout_var = 'SR01Dn'
        self.trad_var = 'NR01TK'
        self.rlwin_var = 'IR01UpCo'
        self.radout_var = 'IR01DnCo'
        self.prec_var = 'Rain_mm_Tot'
        self.p015_var = 'BP_mbar'
        self.battan_var = 'CDM1BattV'
        self.tan_var = 'CDM1PTempC1'
        self.battlog_var = 'BattV'
        self.tlog_var = 'Logger_Temp'
        self.wspd004_var = 'WS_ms_1'
        self.wspd008_var = 'WS_ms_2'
        self.wspd02_var = 'WS_ms_3'
        self.wspd05_var = 'WS_ms_4'
        self.wspd10_var = 'WS_ms_5'
        self.sdir004_var = 'WindDir_1'
        self.sdir008_var = 'WindDir_2'
        self.sdir02_var = 'WindDir_3'
        self.sdir05_var = 'WindDir_4'
        self.sdir10_var = 'WindDir_5'
        self.t01_var = 'RTD_C_1'
        self.t02_var = 'RTD_C_2'
        self.t04_var = 'RTD_C_3'
        self.t08_var = 'RTD_C_4'
        self.tch01_var = 'Tach_43502_3'
        self.tch02_var = 'Tach_43502_2'
        self.tch04_var = 'Tach_43502_4'
        self.tch08_var = 'Tach_43502_1'
        self.smcv_var = 'VW_1'
        self.perv_var = 'PA_uS_1'
        self.smch1_var = 'VW_2'
        self.perh1_var = 'PA_uS_2'
        self.smch2_var = 'VW_3'
        self.perh2_var = 'PA_uS_3'


        #Initialization of the value of each variable
        self.lon = None
        self.lat = None
        self.alt = None
        self.t005 = None
        self.rh005 = None
        self.rswin = None
        self.rswout = None
        self.trad = None
        self.rlwin = None
        self.radout = None
        self.prec = None
        self.p015 = None
        self.battan = None
        self.tan = None
        self.battlog = None
        self.tlog = None
        self.wspd004 = None
        self.wspd008 = None
        self.wspd02 = None
        self.wspd05 = None
        self.wspd10 = None
        self.sdir004 = None
        self.sdir008 = None
        self.sdir02 = None
        self.sdir05 = None
        self.sdir10 = None
        self.t01 = None
        self.t02 = None
        self.t04 = None
        self.t08 = None
        self.tch01 = None
        self.tch02 = None
        self.tch04 = None
        self.tch08 = None
        self.smcv = None
        self.perv = None
        self.smch1 = None
        self.perh1 = None
        self.smch2 = None
        self.perh2 = None

        self.time = None
        self.station_name = 'El_Bour'
        self.station = 1 #because there is only one station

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
        }


    # Here we define all the variables of datalogger1 for which there will be a netcdf file
    def _nc_vars(self):
        return {
            't005': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'degrees_celsius',
                    'height_above_ground_level': '0.5 m',
                    'instrument': 'HC2S3 Temperature and Relative Humidity Probe (Campbell Scientific)',
                    'long_name': "Air temperature",
                },
                'val': self.t005,
            },
            'rh005': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': '%',
                    'height_above_ground level': '0.5 m',
                    'instrument': 'HC2S3 Temperature and Relative Humidity Probe (Campbell Scientific)',
                    'long_name': "Relative humidity",
                },
                'val': self.rh005,
            },
            'rswin': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'Wm-2',
                    'height_above_ground level': '1.5 m',
                    'instrument': 'NR01 Four-Component Net Radiation Sensor (Campbell Scientific)',
                    'long_name': "Incoming shortwave radiation",
                },
                'val': self.rswin,
            },
            'rswout': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'Wm-2',
                    'height_above_ground level': '1.5 m',
                    'instrument': 'NR01 Four-Component Net Radiation Sensor (Campbell Scientific)',
                    'long_name': "Outgoing shortwave radiation",
                },
                'val': self.rswout,
            },
            'trad': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'K',
                    'height_above_ground level': '1.5 m',
                    'instrument': 'NR01 Four-Component Net Radiation Sensor (Campbell Scientific)',
                    'long_name': "Temperature",
                },
                'val': self.trad,
            },
            'rlwin': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'Wm-2',
                    'height_above_ground level': '1.5 m',
                    'instrument': 'NR01 Four-Component Net Radiation Sensor (Campbell Scientific)',
                    'long_name': "Incoming longwave radiation",
                },
                'val': self.rlwin,
            },
            'radout': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'Wm-2',
                    'height_above_ground level': '1.5 m',
                    'instrument': 'NR01 Four-Component Net Radiation Sensor (Campbell Scientific)',
                    'long_name': "Outgoing longwave radiation",
                },
                'val': self.radout,
            },
            'prec': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'mm',
                    'height_above_ground level': '1 m',
                    'instrument': '52203 Tipping Bucket Raingauge (Campbell Scientific)',
                    'long_name': "Precipitation",
                },
                'val': self.prec,
            },
            'p015': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'mbar',
                    'height_above_ground level': '1.5 m',
                    'instrument': 'CS106 Barometric Pressure Sensor (Campbell Scientific)',
                    'long_name': "Barometric pressure",
                },
                'val': self.p015,
            },
            'battan': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'V',
                    'height_above_ground level': '1.5 m',
                    'instrument': 'CDM-A116 Analog Input Module (Campbell Scientific)',
                    'long_name': "Battery voltage",
                },
                'val': self.battan,
            },
            'tan': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'degrees_celsius',
                    'height_above_ground level': '1.5 m',
                    'instrument': 'CDM-A116 Analog Input Module (Campbell Scientific)',
                    'long_name': "Temperature",
                },
                'val': self.tan,
            },
            'battlog': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'V',
                    'height_above_ground level': '1.5 m',
                    'instrument': 'CR1000X Measurement and Control Datalogger (Campbell Scientific)',
                    'long_name': "Battery voltage",
                },
                'val': self.battlog,
            },
            'tlog': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'degrees_celsius',
                    'height_above_ground level': '1.5 m',
                    'instrument': 'CR1000X Measurement and Control Datalogger (Campbell Scientific)',
                    'long_name': "Temperature",
                },
                'val': self.tlog,
            },
            'wspd004': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'ms-1',
                    'height_above_ground level': '0.4 m',
                    'instrument': 'WindSonic4 Two-Dimensional Sonic Anemometer (Campbell Scientific)',
                    'long_name': "Wind speed",
                    'Additional_note_original_resolution': " 2 seconds instantaneous"
                },
                'val': self.wspd004,
            },
            'wspd008': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'ms-1',
                    'height_above_ground level': '0.8 m',
                    'instrument': 'WindSonic4 Two-Dimensional Sonic Anemometer (Campbell Scientific)',
                    'long_name': "Wind speed",
                    'Additional_note_original_resolution': " 2 seconds instantaneous"
                },
                'val': self.wspd008,
            },
            'wspd02': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'ms-1',
                    'height_above_ground level': '2 m',
                    'instrument': 'WindSonic4 Two-Dimensional Sonic Anemometer (Campbell Scientific)',
                    'long_name': "Wind speed",
                    'Additional_note_original_resolution': " 2 seconds instantaneous"
                },
                'val': self.wspd02,
            },
            'wspd05': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'ms-1',
                    'height_above_ground level': '5 m',
                    'instrument': 'WindSonic4 Two-Dimensional Sonic Anemometer (Campbell Scientific)',
                    'long_name': "Wind speed",
                    'Additional_note_original_resolution': " 2 seconds instantaneous"
                },
                'val': self.wspd05,
            },
            'wspd10': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'ms-1',
                    'height_above_ground level': '10 m',
                    'instrument': 'WindSonic4 Two-Dimensional Sonic Anemometer (Campbell Scientific)',
                    'long_name': "Wind speed",
                    'Additional_note_original_resolution': " 2 seconds instantaneous"
                },
                'val': self.wspd10,
            },
            'sdir004': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'degrees',
                    'height_above_ground level': '0.4 m',
                    'instrument': 'WindSonic4 Two-Dimensional Sonic Anemometer (Campbell Scientific)',
                    'long_name': "Wind direction",
                    'Additional_note_original_resolution': " 2 seconds instantaneous"
                },
                'val': self.sdir004,
            },
            'sdir008': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'degrees',
                    'height_above_ground level': '0.8 m',
                    'instrument': 'WindSonic4 Two-Dimensional Sonic Anemometer (Campbell Scientific)',
                    'long_name': "Wind direction",
                    'Additional_note_original_resolution': " 2 seconds instantaneous"
                },
                'val': self.sdir008,
            },
            'sdir02': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'degrees',
                    'height_above_ground level': '2 m',
                    'instrument': 'WindSonic4 Two-Dimensional Sonic Anemometer (Campbell Scientific)',
                    'long_name': "Wind direction",
                    'Additional_note_original_resolution': " 2 seconds instantaneous"
                },
                'val': self.sdir02,
            },
            'sdir05': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'degrees',
                    'height_above_ground level': '5 m',
                    'instrument': 'WindSonic4 Two-Dimensional Sonic Anemometer (Campbell Scientific)',
                    'long_name': "Wind direction",
                    'Additional_note_original_resolution': " 2 seconds instantaneous"
                },
                'val': self.sdir05,
            },
            'sdir10': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'degrees',
                    'height_above_ground level': '10 m',
                    'instrument': 'WindSonic4 Two-Dimensional Sonic Anemometer (Campbell Scientific)',
                    'long_name': "Wind direction",
                    'Additional_note_original_resolution': " 2 seconds instantaneous"
                },
                'val': self.sdir10,
            },
            't01': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'degrees_celsius',
                    'height_above_ground level': '1 m',
                    'instrument': '43347 RTD Temperature Probe (Campbell Scientific)',
                    'long_name': "Temperature",
                },
                'val': self.t01,
            },
            'tch01': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'rpm',
                    'height_above_ground level': '1 m',
                    'instrument': '43502-L Compact Aspirated Shield (Campbell Scientific)',
                    'long_name': "Tachometer output",
                },
                'val': self.tch01,
            },
            't02': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'degrees_celsius',
                    'height_above_ground level': '2 m',
                    'instrument': '43347 RTD Temperature Probe (Campbell Scientific)',
                    'long_name': "Temperature",
                },
                'val': self.t02,
            },
            'tch02': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'rpm',
                    'height_above_ground level': '2 m',
                    'instrument': '43502-L Compact Aspirated Shield (Campbell Scientific)',
                    'long_name': "Tachometer output",
                },
                'val': self.tch02,
            },
            't04': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'degrees_celsius',
                    'height_above_ground level': '4 m',
                    'instrument': '43347 RTD Temperature Probe (Campbell Scientific)',
                    'long_name': "Temperature",
                },
                'val': self.t04,
            },
            'tch04': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'rpm',
                    'height_above_ground level': '4 m',
                    'instrument': '43502-L Compact Aspirated Shield (Campbell Scientific)',
                    'long_name': "Tachometer output",
                },
                'val': self.tch04,
            },
            't08': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'degrees_celsius',
                    'height_above_ground level': '8 m',
                    'instrument': '43347 RTD Temperature Probe (Campbell Scientific)',
                    'long_name': "Temperature",
                },
                'val': self.t08,
            },
            'tch08': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'rpm',
                    'height_above_ground level': '8 m',
                    'instrument': '43502-L Compact Aspirated Shield (Campbell Scientific)',
                    'long_name': "Tachometer output",
                },
                'val': self.tch08,
            },
            'smcv': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'fractional',
                    'depth': '30 cm',
                    'instrument': 'CS616 Water Content Reflectometer (Campbell Scientific)',
                    'long_name': "Volumetric soil water content (vertical position)",
                    'Additional_note_original_resolution': " 1 minute instantaneous"
                },
                'val': self.smcv,
            },
            'perv': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'microseconds',
                    'depth': '30 cm',
                    'instrument': 'CS616 Water Content Reflectometer (Campbell Scientific)',
                    'long_name': "Auxiliary variable: period (vertical position)",
                    'Additional_note_original_resolution': " 1 minute instantaneous"
                },
                'val': self.perv,
            },
            'smch1': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'fractional',
                    'depth': '3 cm',
                    'instrument': 'CS616 Water Content Reflectometer (Campbell Scientific)',
                    'long_name': "Volumetric soil water content (horizontal position)",
                    'Additional_note_original_resolution': " 1 minute instantaneous"
                },
                'val': self.smch1,
            },
            'perh1': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'microseconds',
                    'depth': '3 cm',
                    'instrument': 'CS616 Water Content Reflectometer (Campbell Scientific)',
                    'long_name': "Auxiliary variable: period (horizontal position)",
                    'Additional_note_original_resolution': " 1 minute instantaneous"
                },
                'val': self.perh1,
            },
            'smch2': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'fractional',
                    'depth': '3 cm',
                    'instrument': 'CS616 Water Content Reflectometer (Campbell Scientific)',
                    'long_name': "Volumetric soil water content (horizontal position)",
                    'Additional_note_original_resolution': " 1 minute instantaneous"
                },
                'val': self.smch2,
            },
            'perh2': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'microseconds',
                    'depth': '3 cm',
                    'instrument': 'CS616 Water Content Reflectometer (Campbell Scientific)',
                    'long_name': "Auxiliary variable: period (horizontal position)",
                    'Additional_note_original_resolution': " 1 minute instantaneous"
                },
                'val': self.perh2,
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
        if (ncvar == 'wspd004'):
            # output file name
            fname = os.path.join(outdir, "%s.nc" % (ncvar[0:4]))
        elif (ncvar == 'sdir004'):
            fname = os.path.join(outdir, "%s.nc" % (ncvar[0:4]))
        elif (ncvar == 't01'):
            fname = os.path.join(outdir, "%s.nc" % (ncvar[0]))
        else:
            fname = os.path.join(outdir, "%s.nc" % (ncvar))
            #fname = os.path.join(outdir, "%s_%s.nc" % (ncvar, mon))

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

        if (ncvar == 'wspd004'): #this is to save all the wspd of different levels in the same file
            windsp_vars = list(nc_vars.keys())[13:18]
            for var_ws in windsp_vars:
                # Now we record the desirable variable in the netcdf example: RH, AirTC and we transform the nans in the fillval value
                var = fout.createVariable(var_ws, nc_vars[var_ws]['dtype'], nc_vars[var_ws]['dims'],
                                          zlib=True, fill_value=self.fillval)
                # set a bunch of netCDF dataset  or group attributes at once using a python dictionary
                var.setncatts(nc_vars[var_ws]['attrs'])
                tmp = nc_vars[var_ws]['val']
                print("Setting variable %s (shape %s) with shape %s from tmp with shape %s" % \
                      (var_ws, var.shape, tmp[~tmp.mask].shape, tmp.shape))
                var[:] = tmp  # nc_vars[ncvar]['val']
            fout.close()

        elif (ncvar == 'sdir004'): #this is to save all the sdir of different levels in the same file
            winddir_vars = list(nc_vars.keys())[18:23]
            for var_wd in winddir_vars:
                # Now we record the desirable variable in the netcdf example: RH, AirTC and we transform the nans in the fillval value
                var = fout.createVariable(var_wd, nc_vars[var_wd]['dtype'], nc_vars[var_wd]['dims'],
                                          zlib=True, fill_value=self.fillval)
                # set a bunch of netCDF dataset  or group attributes at once using a python dictionary
                var.setncatts(nc_vars[var_wd]['attrs'])
                tmp = nc_vars[var_wd]['val']
                print("Setting variable %s (shape %s) with shape %s from tmp with shape %s" % \
                      (var_wd, var.shape, tmp[~tmp.mask].shape, tmp.shape))
                var[:] = tmp  # nc_vars[ncvar]['val']
            fout.close()

        elif (ncvar == 't01'): #this is to save all the temperature and tachometer of different levels in the same file
            temp_vars = list(nc_vars.keys())[23:31]
            for var_t in temp_vars:
                # Now we record the desirable variable in the netcdf example: RH, AirTC and we transform the nans in the fillval value
                var = fout.createVariable(var_t, nc_vars[var_t]['dtype'], nc_vars[var_t]['dims'],
                                          zlib=True, fill_value=self.fillval)
                # set a bunch of netCDF dataset  or group attributes at once using a python dictionary
                var.setncatts(nc_vars[var_t]['attrs'])
                tmp = nc_vars[var_t]['val']
                print("Setting variable %s (shape %s) with shape %s from tmp with shape %s" % \
                      (var_t, var.shape, tmp[~tmp.mask].shape, tmp.shape))
                var[:] = tmp  # nc_vars[ncvar]['val']
            fout.close()

        elif (ncvar == 'smcv'): #this is to save all the data of the reflectometers in the same netcdf file
            refl_vars = list(nc_vars.keys())[31:33]
            for var_ref in refl_vars:
                # Now we record the desirable variable in the netcdf example: RH, AirTC and we transform the nans in the fillval value
                var = fout.createVariable(var_ref, nc_vars[var_ref]['dtype'], nc_vars[var_ref]['dims'],
                                          zlib=True, fill_value=self.fillval)
                # set a bunch of netCDF dataset  or group attributes at once using a python dictionary
                var.setncatts(nc_vars[var_ref]['attrs'])
                tmp = nc_vars[var_ref]['val']
                print("Setting variable %s (shape %s) with shape %s from tmp with shape %s" % \
                      (var_ref, var.shape, tmp[~tmp.mask].shape, tmp.shape))
                var[:] = tmp  # nc_vars[ncvar]['val']
            fout.close()
        elif (ncvar == 'smch1'): #this is to save all the data of the reflectometers in the same netcdf file
            reflh1_vars = list(nc_vars.keys())[33:35]
            for var_refh1 in reflh1_vars:
                # Now we record the desirable variable in the netcdf example: RH, AirTC and we transform the nans in the fillval value
                var = fout.createVariable(var_refh1, nc_vars[var_refh1]['dtype'], nc_vars[var_refh1]['dims'],
                                          zlib=True, fill_value=self.fillval)
                # set a bunch of netCDF dataset  or group attributes at once using a python dictionary
                var.setncatts(nc_vars[var_refh1]['attrs'])
                tmp = nc_vars[var_refh1]['val']
                print("Setting variable %s (shape %s) with shape %s from tmp with shape %s" % \
                      (var_refh1, var.shape, tmp[~tmp.mask].shape, tmp.shape))
                var[:] = tmp  # nc_vars[ncvar]['val']
            fout.close()
        elif (ncvar == 'smch2'): #this is to save all the data of the reflectometers in the same netcdf file
            reflh2_vars = list(nc_vars.keys())[35:37]
            for var_refh2 in reflh2_vars:
                # Now we record the desirable variable in the netcdf example: RH, AirTC and we transform the nans in the fillval value
                var = fout.createVariable(var_refh2, nc_vars[var_refh2]['dtype'], nc_vars[var_refh2]['dims'],
                                          zlib=True, fill_value=self.fillval)
                # set a bunch of netCDF dataset  or group attributes at once using a python dictionary
                var.setncatts(nc_vars[var_refh2]['attrs'])
                tmp = nc_vars[var_refh2]['val']
                print("Setting variable %s (shape %s) with shape %s from tmp with shape %s" % \
                      (var_refh2, var.shape, tmp[~tmp.mask].shape, tmp.shape))
                var[:] = tmp  # nc_vars[ncvar]['val']
            fout.close()

        else:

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

        if (ncvar == 't005' or ncvar == 'rh005'):
            self.lon = all_stations.xcoord[1]
            self.lat = all_stations.ycoord[1]

        elif (ncvar == 'rswin' or ncvar == 'rswout' or ncvar == 'trad' or ncvar =='rlwin' or ncvar == 'radout' ):
            self.lon = all_stations.xcoord[15]
            self.lat = all_stations.ycoord[15]

        elif (ncvar == 'prec' ):
            self.lon = all_stations.xcoord[0]
            self.lat = all_stations.ycoord[0]

        elif (ncvar == 'p015' or ncvar == 'battan' or ncvar == 'tan' or ncvar == 'battlog' or ncvar == 'tlog'):
            self.lon = all_stations.xcoord[17]
            self.lat = all_stations.ycoord[17]

        elif (ncvar == 'wspd004' or ncvar == 'sdir004' or ncvar == 't01'):
            self.lon = all_stations.xcoord[12]
            self.lat = all_stations.ycoord[12]

        elif (ncvar == 'smcv'):
            self.lon = all_stations.xcoord[9]
            self.lat = all_stations.ycoord[9]

        elif (ncvar == 'smch1'):
            self.lon = all_stations.xcoord[10]
            self.lat = all_stations.ycoord[10]

        elif (ncvar == 'smch2'):
            self.lon = all_stations.xcoord[11]
            self.lat = all_stations.ycoord[11]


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
        #All the netcdf files are in: /esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/ and inside this folder we create one folder per variable
        for ncvar in self._nc_vars():
            if (ncvar == 'wspd008' or ncvar == 'wspd02' or ncvar == 'wspd05' or ncvar == 'wspd10' or ncvar == 'sdir008' or ncvar == 'sdir02' or ncvar == 'sdir05' or ncvar =='sdir10' or ncvar == 'tch01' or ncvar == 't02' or ncvar == 'tch02' or ncvar == 't04' or ncvar == 'tch04' or ncvar == 't08' or ncvar == 'tch08' or ncvar =='perv' or ncvar =='perh1' or ncvar =='perh2'):
                continue
            elif (ncvar == 't005' or ncvar == 'rh005'):
                outdir = os.path.join(self.out_dir, 'temp_rh')
                #outdir = os.path.join(self.out_dir, ncvar)
            elif (ncvar == 'rswin' or ncvar == 'rswout' or ncvar == 'trad' or ncvar =='rlwin' or ncvar == 'radout' ):
                outdir = os.path.join(self.out_dir, 'radiometer')
            elif (ncvar == 'prec'):
                outdir = os.path.join(self.out_dir, 'raingauge')
            elif (ncvar == 'p015'):
                outdir = os.path.join(self.out_dir, 'barometer')
            elif (ncvar == 'battan' or ncvar == 'tan' or ncvar == 'battlog' or ncvar == 'tlog'):
                outdir = os.path.join(self.out_dir, 'logger')
            elif (ncvar == 'wspd004' or ncvar == 'sdir004'):
                outdir = os.path.join(self.out_dir, '2dsonics')
            elif (ncvar == 't01' ):
                outdir = os.path.join(self.out_dir, 'rtd_temp')
            elif (ncvar == 'smcv' or ncvar == 'smch1' or ncvar == 'smch2'):
                outdir = os.path.join(self.out_dir, 'reflectometers')


                #outdir = os.path.join(self.out_dir, ncvar)
            if not os.path.exists(outdir):
                os.makedirs(outdir)

            # We create one netcdf file per month or for the whole period of the campaign
            for mon in mfiles:
                #print(mon, ncvar, outdir)
                #mon is of the way: ['202004']
                #ncvar are declared in _nc_vars
                self.retrieve_stations(ncvar,st_file=self.st_file)
                self.write_monthly_var(mon, ncvar, outdir)




    def load_Tabla_1_sec(self):

        mes_study_s = 9  # 9=sept 10=oct s:start e:end
        mes_study_e = 10
        day_study_s = 1  # This means data should start be reading from 1st Sept. but later in the code there is a restriction to start from 2nd Sept at 18UTC
        hour_study_s = 0
        hour_study_e = 23

        # Our datalogger has as a reference to the timestamp 1/1/1990 instead of 1970
        dt = datetime(1990, 1, 1) - datetime(1970, 1, 1)  # This is to transform the timestamp of the binary file
        datalogger1 = pd.DataFrame()  # To create an empty data frame
        N_samples = []
        names_files = []

        for k in range(mes_study_s, (mes_study_e + 1)):
            mes = "%02d" % (k)
            mes_int = int(mes)
            # end_day = 7

            if (mes_int == 10):  # For 1st field campaign in Morocco only data from 4th Sept to 1st Oct
                end_day = 1
            else:
                end_day = monthrange(2019, mes_int)[
                    1]  # Monthrange returns weekday of first day of the month and number of days in month, for the specified year and month.
                # end_day=5

            for i in range(day_study_s, (end_day + 1)):
                dia = "%02d" % (i)
                dia_int = int(dia)
                path_dia = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/DATALOGGER1/2019' + mes + dia
                if (
                        dia_int < 2 and mes_int == 9):  # For 1st field campaign in Morocco only data from 2nd Sept to 1st Oct
                    continue

                # N = []
                # file = []
                print(path_dia)

                for j in range(hour_study_s, (hour_study_e + 1)):
                    hora = "%02d" % (j)
                    hora_int = int(hora)
                    name = path_dia + '/Tabla_1_sec_2019' + mes + dia + '_' + hora + '00.dat'

                    if (mes_int == 10 and dia_int == 1 and hora_int > 8):
                        # Last file 1st Oct at 8UTC
                        break
                    elif (mes_int == 9 and dia_int == 2 and hora_int < 20) or (
                            mes_int == 9 and dia_int == 19 and hora_int == 20):
                        # Start from 2nd Sept from 19 local time (18UTC)
                        continue

                    elif (mes_int == 9 and dia_int == 3 and hora_int == 16):
                        name2 = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/DATALOGGER1/20190903/Tabla_1_sec_20190903_1531.dat'
                        data2_datalogger1 = readTob1.read(name2)
                        data_datalogger1 = readTob1.read(name)
                        print(name)
                        print(data_datalogger1.shape[0])
                        print(name2)
                        print(data2_datalogger1.shape[0])
                        data_datalogger1 = data_datalogger1.append(data2_datalogger1)

                    elif (mes_int == 9 and dia_int == 3 and hora_int == 17):
                        name3 = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/DATALOGGER1/20190903/Tabla_1_sec_2019-09-03_16-27-52.38125.dat'
                        print(name3)
                        data_datalogger1 = readTob1.read(name3)
                        print(data_datalogger1.shape[0])
                        print(name)
                        data3_datalogger1 = readTob1.read(name)
                        print(data3_datalogger1.shape[0])
                        data_datalogger1 = data_datalogger1.append(data3_datalogger1)
                    elif (mes_int == 9 and dia_int == 4 and hora_int == 14):
                        name4 = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/DATALOGGER1/20190904/Tabla_1_sec_2019-09-04_16-27-52.38147.dat'  # data of 4th Sep from 13:00:01 UTC to 13:29:54 UTC
                        data_datalogger1 = readTob1.read(name4)
                        print(name4)
                        print(data_datalogger1.shape[0])

                        name5 = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/DATALOGGER1/20190904/Tabla_1_sec_2019-09-04_13-30-18.3700.dat'  # data of 4th Sep from 13:30:22 UTC to 13:41:52 UTC
                        print(name5)
                        data5_datalogger1 = readTob1.read(name5)
                        print(data5_datalogger1.shape[0])
                        data_datalogger1 = data_datalogger1.append(data5_datalogger1)

                        data6_datalogger1 = readTob1.read(
                            name)  # Read the whole file '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/DATALOGGER1/20190904/Tabla_1_sec_20190904_1400.dat' but I split it into 2 pieces
                        print(name)  # data of 4th Sep from 13:42:22 UTC to 14:00:00 UTC
                        before_sync = data6_datalogger1.iloc[
                                      0:639]  # data of 4th Sep from 13:42:22 UTC to 13:53:00 UTC before synchronization
                        after_sync = data6_datalogger1.iloc[
                                     639:]  # data of 4th Sep from 13:52:28 UTC to 14:00:00 UTC after synchronization
                        data_datalogger1 = data_datalogger1.append(before_sync)

                    elif (mes_int == 9 and dia_int == 4 and hora_int == 15):
                        data_datalogger1 = after_sync
                        data7_datalogger1 = readTob1.read(name)
                        print(name)
                        data_datalogger1 = data_datalogger1.append(data7_datalogger1)

                    elif (mes_int == 9 and dia_int == 5 and hora_int == 10):
                        name8 = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/DATALOGGER1/20190905/Tabla_1_sec_2019-09-05_13-42-18.46720.dat'  # data of 5th Sep from 09:00:01 UTC to 09:35:46 UTC
                        print(name8)
                        data_datalogger1 = readTob1.read(name8)
                        print(data_datalogger1.shape[0])

                        name9 = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/DATALOGGER1/20190905/Tabla_1_sec_2019-09-05_09-36-02.2910.dat'  # data of 5th Sep from 09:36:06 UTC to 09:37:45 UTC
                        print(name9)
                        data9_datalogger1 = readTob1.read(name9)
                        print(data9_datalogger1.shape[0])
                        data_datalogger1 = data_datalogger1.append(data9_datalogger1)

                        data10_datalogger1 = readTob1.read(
                            name)  # Read the file '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/DATALOGGER1/20190905/Tabla_1_sec_20190905_1000.dat'
                        print(name)  # data of 5th Sep from 09:38:02 UTC to 10:00:00 UTC
                        print(data10_datalogger1.shape[0])
                        data_datalogger1 = data_datalogger1.append(data10_datalogger1)

                    else:
                        data_datalogger1 = readTob1.read(name)
                        print(name)

                    data_datalogger1.rename(columns={'SECONDS': 'Date'}, inplace=True)  # change the name of the columns
                    # print(len(data_datalogger1))
                    data_datalogger1['Date'] = pd.to_datetime(data_datalogger1['Date'],
                                                              unit='s') + dt  # Convert date to date time object and add the 20 years of difference
                    print(data_datalogger1.shape[0])

                    if (mes_int == 9 and dia_int > 5) and (
                            mes_int == 9 and dia_int < 19):  # Prueba para comprobrar dimensiones de cada fichero Tabla_1_sec_ desde 6sept al 18 sept
                        N = data_datalogger1.shape[0]
                        file = name
                        N_samples.append(N)
                        names_files.append(file)

                    data_datalogger1 = data_datalogger1.set_index('Date',
                                                                  inplace=False)  # setting column 'date' as index column
                    data_datalogger1 = data_datalogger1.reindex(
                        pd.date_range(start=data_datalogger1.index[0], end=data_datalogger1.index[-1],
                                      freq='1s'))  # Filling the gaps with NaN

                    if (mes_int == 9 and dia_int == 2 and hora_int > 19) or (mes_int == 9 and dia_int == 3) or (
                            mes_int == 9 and dia_int == 4 and hora_int < 15):  # This is to adjust the data before 4th Sept 13:52:28 UTC and synchronize the timestamp with the compact
                        # After this time compact and datalogger were synchronized automatically by an ethernet cable
                        data_datalogger1.index = data_datalogger1.index - timedelta(seconds=33)

                    if (mes_int == 9 and dia_int == 2 and hora_int > 19) or (
                            mes_int == 9 and dia_int == 3 and hora_int < 17):  # Between 2nd Sept 20h and 3rd Sept 16:31h timestamp was in local time
                        data_datalogger1.index = data_datalogger1.index.tz_localize('Africa/Casablanca')
                        data_datalogger1.index = data_datalogger1.index.tz_convert('UTC')
                    else:  # From 3rd Sept 17UTC all the files have the timestamp in UTC
                        data_datalogger1.index = data_datalogger1.index.tz_localize('UTC')

                    datalogger1 = datalogger1.append(data_datalogger1)

        # I have completed the gaps in the hourly files with nans but I want also to fill with nans also the hourly gaps
        datalogger1 = datalogger1.reindex(pd.date_range(start=datalogger1.index[0], end=datalogger1.index[-1],
                                                        freq='1s'))  # Filling the gaps with NaN
        n_samples = {'name': names_files, 'N_samples': N_samples}
        n_samples = pd.DataFrame(n_samples)
        return datalogger1


    def filters_level1b(self, datalogger1):

        ## In particular before connecting the temp. sensors to the datalogger RTD_C_1 -274.2; RTD_C_2 -240.6; RTD_C_3 -272.9; RTD_C_4 256.2; AirTC -8190. When the value of AirTC is invalid RH too.
        datalogger1['RH'] = np.where(datalogger1['AirTC'] < 0, np.nan,
                                     datalogger1['RH'])  # Put nan at RH when airTC is negative
        datalogger1['AirTC'] = np.where(datalogger1['AirTC'] < 0, np.nan,
                                        datalogger1['AirTC'])  # Put nan at airTC when the value is negative
        # I detected manually three outliers and I removed them
        datalogger1.loc['2019-09-04 13:29:50', ['AirTC', 'RH']] = np.nan
        datalogger1.loc['2019-09-04 13:41:50', ['AirTC', 'RH']] = np.nan
        datalogger1.loc['2019-09-05 09:38:03', ['AirTC', 'RH']] = np.nan

        ## In particular before connecting the sensors of soil humidity to the datalogger VW_, PA_uS_ -8190 and in very few cases VW_ and PA_uS ==0
        datalogger1['VW_1'] = np.where(((datalogger1['VW_1'] < -8000) | (datalogger1['VW_1'] == 0)), np.nan,
                                       datalogger1['VW_1'])
        datalogger1['PA_uS_1'] = np.where(((datalogger1['PA_uS_1'] < -7000) | (datalogger1['PA_uS_1'] == 0)), np.nan,
                                          datalogger1['PA_uS_1'])
        datalogger1['VW_2'] = np.where(((datalogger1['VW_2'] < -8000) | (datalogger1['VW_2'] == 0)), np.nan,
                                       datalogger1['VW_2'])
        datalogger1['PA_uS_2'] = np.where(((datalogger1['PA_uS_2'] < -7000) | (datalogger1['PA_uS_1'] == 0)), np.nan,
                                          datalogger1['PA_uS_2'])
        datalogger1['VW_3'] = np.where(((datalogger1['VW_3'] < -8000) | (datalogger1['VW_3'] == 0)), np.nan,
                                       datalogger1['VW_3'])
        datalogger1['PA_uS_3'] = np.where(((datalogger1['PA_uS_3'] < -7000) | (datalogger1['PA_uS_3'] == 0)), np.nan,
                                          datalogger1['PA_uS_3'])

        # During the first two days of the campaign the values of the horizontal sensors are not representative of natural conditions
        # Becasue to bury them we added some water
        datalogger1.loc['2019-09-02 17:59:28':'2019-09-04 23:59:59', ['VW_2', 'VW_3', 'PA_uS_2', 'PA_uS_3']] = np.nan

        ## In particular before connecting the radiometer to the datalogger SR01Up and SR01Dn show values of +-7999; NR01TK 7999; IR01UpCo 8191; IR01DnCo 8191
        datalogger1['SR01Up'] = np.where((datalogger1['SR01Up'] < -2000), np.nan, datalogger1['SR01Up'])
        datalogger1['SR01Dn'] = np.where((datalogger1['SR01Dn'] < -6000), np.nan, datalogger1['SR01Dn'])
        datalogger1['IR01UpCo'] = np.where(((datalogger1['IR01UpCo'] > 7900) | (datalogger1['IR01UpCo'] < -8000)),
                                           np.nan, datalogger1[
                                               'IR01UpCo'])  # I also found values <-8000 2019-09-13 04:48:00', '2019-09-16 10:43:00', '2019-09-17 10:03:00', '2019-09-18 09:48:00','2019-09-23 01:48:00', '2019-09-25 10:18:00','2019-10-01 07:59:42', '2019-10-01 07:59:48'
        datalogger1['IR01DnCo'] = np.where(((datalogger1['IR01DnCo'] > 7900) | (datalogger1['IR01DnCo'] < -8000)),
                                           np.nan, datalogger1['IR01DnCo'])
        datalogger1['NR01TK'] = np.where(((datalogger1['NR01TK'] > 5000) | (datalogger1['NR01TK'] < -7000)), np.nan,
                                         datalogger1['NR01TK'])


        ##Filter seconds of radiometer cleaning
        datalogger1.loc['2019-09-05 08:38:39':'2019-09-05 08:40:09',
        ['SR01Up', 'SR01Dn', 'IR01UpCo', 'IR01DnCo', 'NR01TK']] = np.nan
        datalogger1.loc['2019-09-08 09:09:33':'2019-09-08 09:11:03',
        ['SR01Up', 'SR01Dn', 'IR01UpCo', 'IR01DnCo', 'NR01TK']] = np.nan
        datalogger1.loc['2019-09-09 08:58:02':'2019-09-09 08:59:32',
        ['SR01Up', 'SR01Dn', 'IR01UpCo', 'IR01DnCo', 'NR01TK']] = np.nan
        datalogger1.loc['2019-09-10 09:18:39':'2019-09-10 09:20:39',
        ['SR01Up', 'SR01Dn', 'IR01UpCo', 'IR01DnCo', 'NR01TK']] = np.nan  # 120seconds instead of 90
        datalogger1.loc['2019-09-11 08:36:48':'2019-09-11 08:38:18',
        ['SR01Up', 'SR01Dn', 'IR01UpCo', 'IR01DnCo', 'NR01TK']] = np.nan
        datalogger1.loc['2019-09-12 08:16:18':'2019-09-12 08:17:48',
        ['SR01Up', 'SR01Dn', 'IR01UpCo', 'IR01DnCo', 'NR01TK']] = np.nan
        datalogger1.loc['2019-09-13 09:46:13':'2019-09-13 09:47:43',
        ['SR01Up', 'SR01Dn', 'IR01UpCo', 'IR01DnCo', 'NR01TK']] = np.nan
        datalogger1.loc['2019-09-14 09:51:24':'2019-09-14 09:52:54',
        ['SR01Up', 'SR01Dn', 'IR01UpCo', 'IR01DnCo', 'NR01TK']] = np.nan
        datalogger1.loc['2019-09-15 08:25:30':'2019-09-15 08:27:00',
        ['SR01Up', 'SR01Dn', 'IR01UpCo', 'IR01DnCo', 'NR01TK']] = np.nan
        datalogger1.loc['2019-09-16 08:08:16':'2019-09-16 08:09:46',
        ['SR01Up', 'SR01Dn', 'IR01UpCo', 'IR01DnCo', 'NR01TK']] = np.nan
        datalogger1.loc['2019-09-17 08:36:03':'2019-09-17 08:37:33',
        ['SR01Up', 'SR01Dn', 'IR01UpCo', 'IR01DnCo', 'NR01TK']] = np.nan
        datalogger1.loc['2019-09-18 08:12:49':'2019-09-18 08:14:19',
        ['SR01Up', 'SR01Dn', 'IR01UpCo', 'IR01DnCo', 'NR01TK']] = np.nan
        datalogger1.loc['2019-09-19 08:33:28':'2019-09-19 08:35:28',
        ['SR01Up', 'SR01Dn', 'IR01UpCo', 'IR01DnCo', 'NR01TK']] = np.nan  # 120seconds instead of 90
        datalogger1.loc['2019-09-20 08:08:01':'2019-09-20 08:10:01',
        ['SR01Up', 'SR01Dn', 'IR01UpCo', 'IR01DnCo', 'NR01TK']] = np.nan  # 120seconds instead of 90
        datalogger1.loc['2019-09-21 08:07:44':'2019-09-21 08:09:44',
        ['SR01Up', 'SR01Dn', 'IR01UpCo', 'IR01DnCo', 'NR01TK']] = np.nan  # 120seconds instead of 90
        datalogger1.loc['2019-09-22 08:14:10':'2019-09-22 08:15:40',
        ['SR01Up', 'SR01Dn', 'IR01UpCo', 'IR01DnCo', 'NR01TK']] = np.nan
        datalogger1.loc['2019-09-23 09:44:59':'2019-09-23 09:46:59',
        ['SR01Up', 'SR01Dn', 'IR01UpCo', 'IR01DnCo', 'NR01TK']] = np.nan  # 120seconds instead of 90
        datalogger1.loc['2019-09-24 08:04:14':'2019-09-24 08:05:44',
        ['SR01Up', 'SR01Dn', 'IR01UpCo', 'IR01DnCo', 'NR01TK']] = np.nan
        datalogger1.loc['2019-09-25 09:26:58':'2019-09-25 09:28:28',
        ['SR01Up', 'SR01Dn', 'IR01UpCo', 'IR01DnCo', 'NR01TK']] = np.nan
        datalogger1.loc['2019-09-26 08:41:06':'2019-09-26 08:42:36',
        ['SR01Up', 'SR01Dn', 'IR01UpCo', 'IR01DnCo', 'NR01TK']] = np.nan
        datalogger1.loc['2019-09-27 08:30:25':'2019-09-27 08:31:55',
        ['SR01Up', 'SR01Dn', 'IR01UpCo', 'IR01DnCo', 'NR01TK']] = np.nan
        datalogger1.loc['2019-09-28 08:13:50':'2019-09-28 08:15:50',
        ['SR01Up', 'SR01Dn', 'IR01UpCo', 'IR01DnCo', 'NR01TK']] = np.nan  # 120seconds instead of 90
        datalogger1.loc['2019-09-29 08:26:25':'2019-09-29 08:28:25',
        ['SR01Up', 'SR01Dn', 'IR01UpCo', 'IR01DnCo', 'NR01TK']] = np.nan  # 120seconds instead of 90
        datalogger1.loc['2019-09-30 08:33:28':'2019-09-30 08:34:58',
        ['SR01Up', 'SR01Dn', 'IR01UpCo', 'IR01DnCo', 'NR01TK']] = np.nan

        ## In particular before connecting the instruments to the datalogger WS_ms and WindDir_ show values of -8190 & 999
        datalogger1['WS_ms_1'] = np.where(((datalogger1['WS_ms_1'] < -8000) | (datalogger1['WS_ms_1'] >= 900)), np.nan,
                                          datalogger1['WS_ms_1'])
        datalogger1['WS_ms_2'] = np.where(((datalogger1['WS_ms_2'] < -8000) | (datalogger1['WS_ms_2'] >= 900)), np.nan,
                                          datalogger1['WS_ms_2'])
        datalogger1['WS_ms_3'] = np.where(((datalogger1['WS_ms_3'] < -8000) | (datalogger1['WS_ms_3'] >= 900)), np.nan,
                                          datalogger1['WS_ms_3'])
        datalogger1['WS_ms_4'] = np.where(((datalogger1['WS_ms_4'] < -8000) | (datalogger1['WS_ms_4'] >= 900)), np.nan,
                                          datalogger1['WS_ms_4'])
        datalogger1['WS_ms_5'] = np.where(((datalogger1['WS_ms_5'] < -8000) | (datalogger1['WS_ms_5'] >= 900)), np.nan,
                                          datalogger1['WS_ms_5'])

        datalogger1['WindDir_1'] = np.where(((datalogger1['WindDir_1'] < -8000) | (datalogger1['WindDir_1'] > 900)),
                                            np.nan, datalogger1['WindDir_1'])
        datalogger1['WindDir_2'] = np.where(((datalogger1['WindDir_2'] < -8000) | (datalogger1['WindDir_2'] > 900)),
                                            np.nan, datalogger1['WindDir_2'])
        datalogger1['WindDir_3'] = np.where(((datalogger1['WindDir_3'] < -8000) | (datalogger1['WindDir_3'] > 900)),
                                            np.nan, datalogger1['WindDir_3'])
        datalogger1['WindDir_4'] = np.where(((datalogger1['WindDir_4'] < -8000) | (datalogger1['WindDir_4'] > 900)),
                                            np.nan, datalogger1['WindDir_4'])
        datalogger1['WindDir_5'] = np.where(((datalogger1['WindDir_5'] < -8000) | (datalogger1['WindDir_5'] > 900)),
                                            np.nan, datalogger1['WindDir_5'])

        # The zeros between these periods of time are not real. So I have replaced them by NaN
        datalogger1.loc['2019-09-04 13:29:49':'2019-09-04 13:29:51',
        ['WS_ms_1', 'WindDir_1', 'WS_ms_2', 'WindDir_2', 'WS_ms_3', 'WindDir_3', 'WS_ms_4', 'WindDir_4', 'WS_ms_5',
         'WindDir_5']] = np.nan
        datalogger1.loc['2019-09-04 13:41:49':'2019-09-04 13:41:51',
        ['WS_ms_1', 'WindDir_1', 'WS_ms_2', 'WindDir_2', 'WS_ms_3', 'WindDir_3', 'WS_ms_4', 'WindDir_4', 'WS_ms_5',
         'WindDir_5']] = np.nan
        datalogger1.loc['2019-09-05 09:36:06':'2019-09-05 09:36:08',
        ['WS_ms_1', 'WindDir_1', 'WS_ms_2', 'WindDir_2', 'WS_ms_3', 'WindDir_3', 'WS_ms_4', 'WindDir_4', 'WS_ms_5',
         'WindDir_5']] = np.nan
        datalogger1.loc['2019-09-05 09:38:02':'2019-09-05 09:38:04',
        ['WS_ms_1', 'WindDir_1', 'WS_ms_2', 'WindDir_2', 'WS_ms_3', 'WindDir_3', 'WS_ms_4', 'WindDir_4', 'WS_ms_5',
         'WindDir_5']] = np.nan

        # Coordinates of meteorological tower in Morocco Latitude: 29,82511ºN Longitude: 5.87356ºW . Model: WMM(2014-2019) Date: 1/09/2019
        ### Declination correction using WMM(2014-2019) = 1.12° W  ± 0.30°  changing by  0.14° E per year
        ### Declination correction using IGRF (1590-2024) = 1.09° W  changing by  0.14° E per year
        ### Declination ºE is considered as positive, means that the magnetic north is on the right of the true north. True north= 360º - declination
        ### Declination ºW is considered as negative, means that the magnetic north is on the left of the true north. True north= 0º + declination
        ### We want to have our wind direction data referred to true north. So, true north must be 0ºN. We apply the declination correction using IGFR (1590-2024),
        ### Our 1.09º is 0º in the true north system, 2.09º is 1.09º in the true north system ... Wind direction corrected = (our wind direction - 1.09º)
        ### if wind direction corrected is < 0 we add 360º

        datalogger1['WindDir_1'] = datalogger1['WindDir_1'] - 1.09
        datalogger1['WindDir_1'] = np.where((datalogger1['WindDir_1'] < 0), (datalogger1['WindDir_1'] + 360),
                                            datalogger1['WindDir_1'])
        datalogger1['WindDir_2'] = datalogger1['WindDir_2'] - 1.09
        datalogger1['WindDir_2'] = np.where((datalogger1['WindDir_2'] < 0), (datalogger1['WindDir_2'] + 360),
                                            datalogger1['WindDir_2'])
        datalogger1['WindDir_3'] = datalogger1['WindDir_3'] - 1.09
        datalogger1['WindDir_3'] = np.where((datalogger1['WindDir_3'] < 0), (datalogger1['WindDir_3'] + 360),
                                            datalogger1['WindDir_3'])
        datalogger1['WindDir_4'] = datalogger1['WindDir_4'] - 1.09
        datalogger1['WindDir_4'] = np.where((datalogger1['WindDir_4'] < 0), (datalogger1['WindDir_4'] + 360),
                                            datalogger1['WindDir_4'])
        datalogger1['WindDir_5'] = datalogger1['WindDir_5'] - 1.09
        datalogger1['WindDir_5'] = np.where((datalogger1['WindDir_5'] < 0), (datalogger1['WindDir_5'] + 360),
                                            datalogger1['WindDir_5'])

        ## In particular before connecting the temp. sensors to the datalogger RTD_C_1 -274.2; RTD_C_2 -240.6; RTD_C_3 -272.9; RTD_C_4 256.2; AirTC -8190
        datalogger1['RTD_C_1'] = np.where(datalogger1['RTD_C_1'] < 0, np.nan, datalogger1['RTD_C_1'])
        datalogger1['RTD_C_2'] = np.where(datalogger1['RTD_C_2'] < 0, np.nan, datalogger1['RTD_C_2'])
        datalogger1['RTD_C_3'] = np.where(datalogger1['RTD_C_3'] < 0, np.nan, datalogger1['RTD_C_3'])
        datalogger1['RTD_C_4'] = np.where(datalogger1['RTD_C_4'] < 0, np.nan, datalogger1['RTD_C_4'])

        # Filter during time of generator maintenance
        datalogger1.loc['2019-09-03 09:19:15':'2019-09-03 10:35:56',
        ['RTD_C_1', 'RTD_C_2', 'RTD_C_3', 'RTD_C_4']] = np.nan
        datalogger1.loc['2019-09-07 10:05:28':'2019-09-07 10:41:46',
        ['RTD_C_1', 'RTD_C_2', 'RTD_C_3', 'RTD_C_4']] = np.nan
        datalogger1.loc['2019-09-12 10:44:45':'2019-09-12 10:44:57',
        ['RTD_C_1', 'RTD_C_2', 'RTD_C_3', 'RTD_C_4']] = np.nan
        datalogger1.loc['2019-09-16 10:33:27':'2019-09-16 10:33:58',
        ['RTD_C_1', 'RTD_C_2', 'RTD_C_3', 'RTD_C_4']] = np.nan
        datalogger1.loc['2019-09-18 10:30:02':'2019-09-18 10:33:31',
        ['RTD_C_1', 'RTD_C_2', 'RTD_C_3', 'RTD_C_4']] = np.nan
        datalogger1.loc['2019-09-22 11:35:14':'2019-09-22 11:35:23',
        ['RTD_C_1', 'RTD_C_2', 'RTD_C_3', 'RTD_C_4']] = np.nan
        datalogger1.loc['2019-09-25 09:54:11':'2019-09-25 10:10:29',
        ['RTD_C_1', 'RTD_C_2', 'RTD_C_3', 'RTD_C_4']] = np.nan
        datalogger1.loc['2019-09-29 10:01:41':'2019-09-29 10:01:43',
        ['RTD_C_1', 'RTD_C_2', 'RTD_C_3', 'RTD_C_4']] = np.nan


        #Filter during raingauge testing
        datalogger1.loc['2019-09-23 17:56:32',['Rain_mm_Tot']] = np.nan
        datalogger1.loc['2019-09-23 17:56:48',['Rain_mm_Tot']] = np.nan

    def retrieve_datalogger_level1adata(self, curdate=None):
        """ Read html/csv files daily downloaded from AERONET website """

        curdate = curdate or self.curdate
        dataframe = self.load_Tabla_1_sec()
        dataframe = self.filters_level1b(dataframe)

        #dataframe contains data from 2nd Sept at to 1st Oct at 8UTC
        #We extend from 2nd Sept at 00:00:00 UTC to 1st oct at 23:59:59UTC, filling with NaN  --> This is valid for creating a netcdf for the whole campaign. If it is 1file per month remove the following 2 lines
        time_2 = pd.date_range('20190902 00:00:00', '20191001 23:59:59', tz='UTC', freq='1S')
        dataframe = dataframe.reindex(pd.date_range(start=time_2[0], end=time_2[-1], freq='1s'))  # Filling the gaps with NaN

        # we fill AirTC and RH values from those of the dataframe
        t005 = dataframe[self.t005_var].to_numpy()
        rh005 = dataframe[self.rh005_var].to_numpy()
        rswin = dataframe[self.rswin_var].to_numpy()
        rswout = dataframe[self.rswout_var].to_numpy()
        trad = dataframe[self.trad_var].to_numpy()
        rlwin = dataframe[self.rlwin_var].to_numpy()
        radout = dataframe[self.radout_var].to_numpy()
        prec = dataframe[self.prec_var].to_numpy()
        p015 = dataframe[self.p015_var].to_numpy()
        battan = dataframe[self.battan_var].to_numpy()
        tan = dataframe[self.tan_var].to_numpy()
        battlog = dataframe[self.battlog_var].to_numpy()
        tlog = dataframe[self.tlog_var].to_numpy()
        wspd004 = dataframe[self.wspd004_var].to_numpy()
        wspd008 = dataframe[self.wspd008_var].to_numpy()
        wspd02 = dataframe[self.wspd02_var].to_numpy()
        wspd05 = dataframe[self.wspd05_var].to_numpy()
        wspd10 = dataframe[self.wspd10_var].to_numpy()
        sdir004 = dataframe[self.sdir004_var].to_numpy()
        sdir008 = dataframe[self.sdir008_var].to_numpy()
        sdir02 = dataframe[self.sdir02_var].to_numpy()
        sdir05 = dataframe[self.sdir05_var].to_numpy()
        sdir10 = dataframe[self.sdir10_var].to_numpy()
        t01 = dataframe[self.t01_var].to_numpy()
        tch01 = dataframe[self.tch01_var].to_numpy()
        t02 = dataframe[self.t02_var].to_numpy()
        tch02 = dataframe[self.tch02_var].to_numpy()
        t04 = dataframe[self.t04_var].to_numpy()
        tch04 = dataframe[self.tch04_var].to_numpy()
        t08 = dataframe[self.t08_var].to_numpy()
        tch08 = dataframe[self.tch08_var].to_numpy()
        smcv = dataframe[self.smcv_var].to_numpy()
        perv = dataframe[self.perv_var].to_numpy()
        smch1 = dataframe[self.smch1_var].to_numpy()
        perh1 = dataframe[self.perh1_var].to_numpy()
        smch2 = dataframe[self.smch2_var].to_numpy()
        perh2 = dataframe[self.perh2_var].to_numpy()

        print("Setting variables ...")
        #We put a mask to differentiate nan values
        self.t005 = np.ma.masked_where(np.isnan(t005), t005)
        self.rh005 = np.ma.masked_where(np.isnan(rh005), rh005)
        self.rswin = np.ma.masked_where(np.isnan(rswin), rswin)
        self.rswout = np.ma.masked_where(np.isnan(rswout), rswout)
        self.trad = np.ma.masked_where(np.isnan(trad), trad)
        self.rlwin = np.ma.masked_where(np.isnan(rlwin), rlwin)
        self.radout = np.ma.masked_where(np.isnan(radout), radout)
        self.prec = np.ma.masked_where(np.isnan(prec), prec)
        self.p015 = np.ma.masked_where(np.isnan(p015), p015)
        self.battan = np.ma.masked_where(np.isnan(battan), battan)
        self.tan = np.ma.masked_where(np.isnan(tan), tan)
        self.battlog = np.ma.masked_where(np.isnan(battlog), battlog)
        self.tlog = np.ma.masked_where(np.isnan(tlog), tlog)
        self.wspd004 = np.ma.masked_where(np.isnan(wspd004), wspd004)
        self.wspd008 = np.ma.masked_where(np.isnan(wspd008), wspd008)
        self.wspd02 = np.ma.masked_where(np.isnan(wspd02), wspd02)
        self.wspd05 = np.ma.masked_where(np.isnan(wspd05), wspd05)
        self.wspd10 = np.ma.masked_where(np.isnan(wspd10), wspd10)
        self.sdir004 = np.ma.masked_where(np.isnan(sdir004), sdir004)
        self.sdir008 = np.ma.masked_where(np.isnan(sdir008), sdir008)
        self.sdir02 = np.ma.masked_where(np.isnan(sdir02), sdir02)
        self.sdir05 = np.ma.masked_where(np.isnan(sdir05), sdir05)
        self.sdir10 = np.ma.masked_where(np.isnan(sdir10), sdir10)
        self.t01 = np.ma.masked_where(np.isnan(t01), t01)
        self.tch01 = np.ma.masked_where(np.isnan(tch01), tch01)
        self.t02 = np.ma.masked_where(np.isnan(t02), t02)
        self.tch02 = np.ma.masked_where(np.isnan(tch02), tch02)
        self.t04 = np.ma.masked_where(np.isnan(t04), t04)
        self.tch04 = np.ma.masked_where(np.isnan(tch04), tch04)
        self.t08 = np.ma.masked_where(np.isnan(t08), t08)
        self.tch08 = np.ma.masked_where(np.isnan(tch08), tch08)
        self.smcv = np.ma.masked_where(np.isnan(smcv), smcv)
        self.perv = np.ma.masked_where(np.isnan(perv), perv)
        self.smch1 = np.ma.masked_where(np.isnan(smch1), smch1)
        self.perh1 = np.ma.masked_where(np.isnan(perh1), perh1)
        self.smch2 = np.ma.masked_where(np.isnan(smch1), smch2)
        self.perh2 = np.ma.masked_where(np.isnan(perh2), perh2)
        self.time = dataframe.index.second
        #I make a print to show only valid values. This means i hide masked values
        #print(self.RH[~self.RH.mask])
        self.write_netcdf()



if __name__ == "__main__":
    current_date = ['20190902']
    #current_date = ['20190902', '20191001']
    x = datalogger1_level1a(current_date)
    #print("Formatting for date %s ..." % cl.curdate)
    x.retrieve_datalogger_level1adata()


