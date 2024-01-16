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

#We create a netcdf file for the whole campaign
# Original data with consistent timestamp in UTC


class datalogger1_level1a(object):
    """ Class to format data from the campaigns in FRAGMENT """

    #magic method to initiate object
    def __init__(self):
        """ Initialize variables """

        #Directory where we want to save the netcdf files
        self.out_dir = '/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev1a/'

        #File that contains the latitude, longitude and latitude of each instrument
        self.st_file = '/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_usb/instrument_location_main_site_iceland.xlsx'


        #Name of the variables of the class datalogger1_level1a
        self.st_lons = 'Longitude(decimal_degrees)'
        self.st_lats = 'Latitude(decimal_degrees)'
        #self.st_alts = 'Elevation(meters)'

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
        #self.alt = None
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
        self.station_name = 'Paradise'
        self.station = 1 #because there is only one station

        #For invalid values we put -9999
        self.fillval = -9999

        #We create a timestamp for the whole period of the campaign (2nd sept to 1st oct 2019) --> This is valid for creating files per month
        #self.timesteps = pd.date_range('%s 17:59:28' % current_date[0], '%s 08:00:00' % current_date[-1], freq='1S')

        #Number of timesteps in each subperiod
        self.timesteps = None
        #Initial timestamp in each subperiod
        self.initial_datetime = None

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
                    'height_above_ground_level': '0.5m except from 24/08/2021 17:00:00UTC until 25/08/2021 14:45:00UTC when it was 0.22m',
                    'instrument': 'HC2S3 Temperature and Relative Humidity Probe (Campbell Scientific)',
                    'long_name': "Air temperature",
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'Additional_note': "There was a flood on 24/08/2021. The height of this instrument from that day around 17:00:00UTC until 25/08/2021 at 14:45:00UTC (when it was dismounted) was different due to the accumulation of ~28cm of sediments. On 27/08/2021 the instrument was reinstalled at 0.5m height.",
                },
                'val': self.t005,
            },
            'rh005': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': '%',
                    'height_above_ground_level': '0.5m except from 24/08/2021 17:00:00UTC until 25/08/2021 14:45:00UTC when it was 0.22m',
                    'instrument': 'HC2S3 Temperature and Relative Humidity Probe (Campbell Scientific)',
                    'long_name': "Relative humidity",
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'Additional_note': "There was a flood on 24/08/2021. The height of this instrument from that day around 17:00:00UTC until 25/08/2021 at 14:45:00UTC (when it was dismounted) was different due to the accumulation of ~28cm of sediments. On 27/08/2021 the instrument was reinstalled at 0.5m height.",
                },
                'val': self.rh005,
            },
            'rswin': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'Wm-2',
                    'height_above_ground_level': '1.57m from the beginning of the campaign until 24/08/2021 17:00:00UTC. Thereafter 1.35m',
                    'instrument': 'NR01 Four-Component Net Radiation Sensor (Campbell Scientific)',
                    'long_name': "Incoming shortwave radiation",
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'Additional_note': "The change in height was due to a flood on 24/08/2021 that caused the accumulation of 25-30cm of sediments",

                },
                'val': self.rswin,
            },
            'rswout': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'Wm-2',
                    'height_above_ground_level':  '1.57m from the beginning of the campaign until 24/08/2021 17:00:00UTC. Thereafter 1.35m',
                    'instrument': 'NR01 Four-Component Net Radiation Sensor (Campbell Scientific)',
                    'long_name': "Outgoing shortwave radiation",
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'Additional_note': "The change in height was due to a flood on 24/08/2021 that caused the accumulation of 25-30cm of sediments",
                },
                'val': self.rswout,
            },
            'trad': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'K',
                    'height_above_ground_level': '1.57m from the beginning of the campaign until 24/08/2021 17:00:00UTC. Thereafter 1.35m',
                    'instrument': 'NR01 Four-Component Net Radiation Sensor (Campbell Scientific)',
                    'long_name': "Temperature",
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'Additional_note': "The change in height was due to a flood on 24/08/2021 that caused the accumulation of 25-30cm of sediments",
                },
                'val': self.trad,
            },
            'rlwin': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'Wm-2',
                    'height_above_ground_level': '1.57m from the beginning of the campaign until 24/08/2021 17:00:00UTC. Thereafter 1.35m',
                    'instrument': 'NR01 Four-Component Net Radiation Sensor (Campbell Scientific)',
                    'long_name': "Incoming longwave radiation",
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'Additional_note': "The change in height was due to a flood on 24/08/2021 that caused the accumulation of 25-30cm of sediments",
                },
                'val': self.rlwin,
            },
            'radout': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'Wm-2',
                    'height_above_ground_level': '1.57m from the beginning of the campaign until 24/08/2021 17:00:00UTC. Thereafter 1.35m',
                    'instrument': 'NR01 Four-Component Net Radiation Sensor (Campbell Scientific)',
                    'long_name': "Outgoing longwave radiation",
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'Additional_note': "The change in height was due to a flood on 24/08/2021 that caused the accumulation of 25-30cm of sediments",
                },
                'val': self.radout,
            },
            'prec': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'mm',
                    'height_above_ground_level': '1m except from 24/08/2021 17:00:00UTC until 25/08/2021 14:45:00UTC when it was 0.72m',
                    'instrument': '52203 Tipping Bucket Raingauge (Campbell Scientific)',
                    'long_name': "Precipitation",
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'Additional_note': "There was a flood on 24/08/2021. The height of this instrument from that day around 17:00:00UTC until 25/08/2021 at 14:45:00UTC (when it was dismounted) was different due to the accumulation of ~28cm of sediments. On 27/08/2021 the instrument was reinstalled at 1m height.",
                },
                'val': self.prec,
            },
            'p015': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'mbar',
                    'height_above_ground_level': '1.5m from the beginning of the campaign until 24/08/2021 17:00:00UTC. Thereafter 1.22m',
                    'instrument': 'CS106 Barometric Pressure Sensor (Campbell Scientific)',
                    'long_name': "Barometric pressure",
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'Additional_note': "There was a flood on 24/08/2021 that caused the accumulation of ~28cm of sediments. The tripod were the barometer was placed was not unearthed after the flood",
                },
                'val': self.p015,
            },
            'battan': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'V',
                    'height_above_ground_level': '1.5m from the beginning of the campaign until 24/08/2021 17:00:00UTC. Thereafter 1.22m',
                    'instrument': 'CDM-A116 Analog Input Module (Campbell Scientific)',
                    'long_name': "Battery voltage",
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'Additional_note': "There was a flood on 24/08/2021 that caused the accumulation of ~28cm of sediments. The tripod were the barometer was placed was not unearthed after the flood",
                },
                'val': self.battan,
            },
            'tan': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'degrees_celsius',
                    'height_above_ground_level': '1.5m from the beginning of the campaign until 24/08/2021 17:00:00UTC. Thereafter 1.22m',
                    'instrument': 'CDM-A116 Analog Input Module (Campbell Scientific)',
                    'long_name': "Temperature",
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'Additional_note': "There was a flood on 24/08/2021 that caused the accumulation of ~28cm of sediments. The tripod were the barometer was placed was not unearthed after the flood",
                },
                'val': self.tan,
            },
            'battlog': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'V',
                    'height_above_ground_level': '1.5m from the beginning of the campaign until 24/08/2021 17:00:00UTC. Thereafter 1.22m',
                    'instrument': 'CR1000X Measurement and Control Datalogger (Campbell Scientific)',
                    'long_name': "Battery voltage",
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'Additional_note': "There was a flood on 24/08/2021 that caused the accumulation of ~28cm of sediments. The tripod were the barometer was placed was not unearthed after the flood",
                },
                'val': self.battlog,
            },
            'tlog': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'degrees_celsius',
                    'height_above_ground_level': '1.5m from the beginning of the campaign until 24/08/2021 17:00:00UTC. Thereafter 1.22m',
                    'instrument': 'CR1000X Measurement and Control Datalogger (Campbell Scientific)',
                    'long_name': "Temperature",
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'Additional_note': "There was a flood on 24/08/2021 that caused the accumulation of ~28cm of sediments. The tripod were the barometer was placed was not unearthed after the flood",
                },
                'val': self.tlog,
            },
            'wspd004': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'ms-1',
                    'height_above_ground_level': '0.4m from the beginning of the campaign until 24/08/2021 16:55:00UTC. Thereafter until the end of the campaign 0.58m',
                    'instrument': 'WindSonic4 Two-Dimensional Sonic Anemometer (Campbell Scientific)',
                    'long_name': "Wind speed",
                    'note_original_resolution': " 2 seconds instantaneous",
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'Additional_note': "There was a flood on 24/08/2021 that caused the accumulation of ~28cm of sediments. On 24/08 around 16:55h Sylvain Dupont moved it to prevent it from getting flooded and placed it at the same height as the second lowest 2dsonic (originally placed at 0.8m but due to the increase in water and the accumulation of sediments this height was probably around 0.55-0.6m). On 27/08 14:13:00UTC Sylvain Dupont reinstalled the 2 lowest 2dsonics, placing this one exactly at 0.58m ",
                },
                'val': self.wspd004,
            },
            'wspd008': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'ms-1',
                    'height_above_ground_level': '0.8m from the beginning of the campaign until 24/08/2021 16:55:00UTC. Thereafter until 27/08 14:13:00UTC 0.58m. Thereafter until the end of the campaign 1.02m',
                    'instrument': 'WindSonic4 Two-Dimensional Sonic Anemometer (Campbell Scientific)',
                    'long_name': "Wind speed",
                    'note_original_resolution': " 2 seconds instantaneous",
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'Additional_note': "There was a flood on 24/08/2021 that caused the accumulation of ~28cm of sediments. On 24/08 around 16:55h Sylvain Dupont moved the lowest 2dsonic to prevent it from getting flooded and placed it at the same height as this 2dsonic (originally placed at 0.8m but due to the increase in water and the accumulation of sediments this height was probably around 0.55-0.6m). On 27/08 14:13:00UTC Sylvain Dupont reinstalled the 2 lowest 2dsonics, placing this one exactly at 1.02m ",
                },
                'val': self.wspd008,
            },
            'wspd02': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'ms-1',
                    'height_above_ground_level': '2m from the beginning of the campaign until 24/08/2021 16:55:00UTC. Thereafter until the end of the campaign 1.72m',
                    'instrument': 'WindSonic4 Two-Dimensional Sonic Anemometer (Campbell Scientific)',
                    'long_name': "Wind speed",
                    'note_original_resolution': " 2 seconds instantaneous",
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'Additional_note': "There was a flood on 24/08/2021 that caused the accumulation of ~28cm of sediments. This instrument was not moved during the whole campaign. From 24/08/2021 16:55:00UTC due first to the height of water and then to the accumulation of sediments the height of this instrument changed ",
                },
                'val': self.wspd02,
            },
            'wspd05': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'ms-1',
                    'height_above_ground_level': '5m from the beginning of the campaign until 24/08/2021 16:55:00UTC. Thereafter until the end of the campaign 4.72m',
                    'instrument': 'WindSonic4 Two-Dimensional Sonic Anemometer (Campbell Scientific)',
                    'long_name': "Wind speed",
                    'note_original_resolution': " 2 seconds instantaneous",
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'Additional_note': "There was a flood on 24/08/2021 that caused the accumulation of ~28cm of sediments. This instrument was not moved during the whole campaign. From 24/08/2021 16:55:00UTC due first to the height of water and then to the accumulation of sediments the height of this instrument changed ",
                },
                'val': self.wspd05,
            },
            'wspd10': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'ms-1',
                    'height_above_ground_level': '9.9m from the beginning of the campaign until 24/08/2021 16:55:00UTC. Thereafter until the end of the campaign 9.62m',
                    'instrument': 'WindSonic4 Two-Dimensional Sonic Anemometer (Campbell Scientific)',
                    'long_name': "Wind speed",
                    'note_original_resolution': " 2 seconds instantaneous",
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'Additional_note': "There was a flood on 24/08/2021 that caused the accumulation of ~28cm of sediments. This instrument was not moved during the whole campaign. From 24/08/2021 16:55:00UTC due first to the height of water and then to the accumulation of sediments the height of this instrument changed. The original height of this instrument was supposed to be 10m (we used the same height mark in the meteorological tower than in Morocco but in Iceland we realized this mark in reality corresponded to 9.9m)",
                },
                'val': self.wspd10,
            },
            'sdir004': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'degrees',
                    'height_above_ground_level': '0.4m from the beginning of the campaign until 24/08/2021 16:55:00UTC. Thereafter until the end of the campaign 0.58m',
                    'instrument': 'WindSonic4 Two-Dimensional Sonic Anemometer (Campbell Scientific)',
                    'long_name': "Wind direction",
                    'note_original_resolution': " 2 seconds instantaneous",
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'Additional_note': "There was a flood on 24/08/2021 that caused the accumulation of ~28cm of sediments. On 24/08 around 16:55h Sylvain Dupont moved it to prevent it from getting flooded and placed it at the same height as the second lowest 2dsonic (originally placed at 0.8m but due to the increase in water and the accumulation of sediments this height was probably around 0.55-0.6m). On 27/08 14:13:00UTC Sylvain Dupont reinstalled the 2 lowest 2dsonics, placing this one exactly at 0.58m ",
                },
                'val': self.sdir004,
            },
            'sdir008': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'degrees',
                    'height_above_ground_level': '0.8m from the beginning of the campaign until 24/08/2021 16:55:00UTC. Thereafter until 27/08 14:13:00UTC 0.58m. Thereafter until the end of the campaign 1.02m',
                    'instrument': 'WindSonic4 Two-Dimensional Sonic Anemometer (Campbell Scientific)',
                    'long_name': "Wind direction",
                    'note_original_resolution': " 2 seconds instantaneous",
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'Additional_note': "There was a flood on 24/08/2021 that caused the accumulation of ~28cm of sediments. On 24/08 around 16:55h Sylvain Dupont moved the lowest 2dsonic to prevent it from getting flooded and placed it at the same height as this 2dsonic (originally placed at 0.8m but due to the increase in water and the accumulation of sediments this height was probably around 0.55-0.6m). On 27/08 14:13:00UTC Sylvain Dupont reinstalled the 2 lowest 2dsonics, placing this one exactly at 1.02m ",
                },
                'val': self.sdir008,
            },
            'sdir02': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'degrees',
                    'height_above_ground_level': '2m from the beginning of the campaign until 24/08/2021 16:55:00UTC. Thereafter until the end of the campaign 1.72m',
                    'instrument': 'WindSonic4 Two-Dimensional Sonic Anemometer (Campbell Scientific)',
                    'long_name': "Wind direction",
                    'note_original_resolution': " 2 seconds instantaneous",
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'Additional_note': "There was a flood on 24/08/2021 that caused the accumulation of ~28cm of sediments. This instrument was not moved during the whole campaign. From 24/08/2021 16:55:00UTC due first to the height of water and then to the accumulation of sediments the height of this instrument changed ",
                },
                'val': self.sdir02,
            },
            'sdir05': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'degrees',
                    'height_above_ground_level': '5m from the beginning of the campaign until 24/08/2021 16:55:00UTC. Thereafter until the end of the campaign 4.72m',
                    'instrument': 'WindSonic4 Two-Dimensional Sonic Anemometer (Campbell Scientific)',
                    'long_name': "Wind direction",
                    'note_original_resolution': " 2 seconds instantaneous",
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'Additional_note': "There was a flood on 24/08/2021 that caused the accumulation of ~28cm of sediments. This instrument was not moved during the whole campaign. From 24/08/2021 16:55:00UTC due first to the height of water and then to the accumulation of sediments the height of this instrument changed ",
                },
                'val': self.sdir05,
            },
            'sdir10': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'degrees',
                    'height_above_ground_level': '9.9m from the beginning of the campaign until 24/08/2021 16:55:00UTC. Thereafter until the end of the campaign 9.62m',
                    'instrument': 'WindSonic4 Two-Dimensional Sonic Anemometer (Campbell Scientific)',
                    'long_name': "Wind direction",
                    'note_original_resolution': " 2 seconds instantaneous",
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'Additional_note': "There was a flood on 24/08/2021 that caused the accumulation of ~28cm of sediments. This instrument was not moved during the whole campaign. From 24/08/2021 16:55:00UTC due first to the height of water and then to the accumulation of sediments the height of this instrument changed. The original height of this instrument was supposed to be 10m (we used the same height mark in the meteorological tower than in Morocco but in Iceland we realized this mark in reality corresponded to 9.9m)",
                },
                'val': self.sdir10,
            },
            't01': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'degrees_celsius',
                    'height_above_ground_level': '1m from the beginning of the campaign until 24/08/2021 16:55:00UTC. Thereafter until the end of the campaign 0.72m',
                    'instrument': '43347 RTD Temperature Probe (Campbell Scientific)',
                    'long_name': "Temperature",
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'Additional_note': "There was a flood on 24/08/2021 that caused the accumulation of ~28cm of sediments. This instrument was not moved during the whole campaign. From 24/08/2021 16:55:00UTC due first to the height of water and then to the accumulation of sediments the height of this instrument changed",
                },
                'val': self.t01,
            },
            'tch01': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'rpm',
                    'height_above_ground_level': '1m from the beginning of the campaign until 24/08/2021 16:55:00UTC. Thereafter until the end of the campaign 0.72m',
                    'instrument': '43502-L Compact Aspirated Shield (Campbell Scientific)',
                    'long_name': "Tachometer output",
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'Additional_note': "There was a flood on 24/08/2021 that caused the accumulation of ~28cm of sediments. This instrument was not moved during the whole campaign. From 24/08/2021 16:55:00UTC due first to the height of water and then to the accumulation of sediments the height of this instrument changed",
                },
                'val': self.tch01,
            },
            't02': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'degrees_celsius',
                    'height_above_ground_level': '2m from the beginning of the campaign until 24/08/2021 16:55:00UTC. Thereafter until the end of the campaign 1.72m',
                    'instrument': '43347 RTD Temperature Probe (Campbell Scientific)',
                    'long_name': "Temperature",
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'Additional_note': "There was a flood on 24/08/2021 that caused the accumulation of ~28cm of sediments. This instrument was not moved during the whole campaign. From 24/08/2021 16:55:00UTC due first to the height of water and then to the accumulation of sediments the height of this instrument changed",
                },
                'val': self.t02,
            },
            'tch02': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'rpm',
                    'height_above_ground_level': '2m from the beginning of the campaign until 24/08/2021 16:55:00UTC. Thereafter until the end of the campaign 1.72m',
                    'instrument': '43502-L Compact Aspirated Shield (Campbell Scientific)',
                    'long_name': "Tachometer output",
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'Additional_note': "There was a flood on 24/08/2021 that caused the accumulation of ~28cm of sediments. This instrument was not moved during the whole campaign. From 24/08/2021 16:55:00UTC due first to the height of water and then to the accumulation of sediments the height of this instrument changed",
                },
                'val': self.tch02,
            },
            't04': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'degrees_celsius',
                    'height_above_ground_level': '4m from the beginning of the campaign until 24/08/2021 16:55:00UTC. Thereafter until the end of the campaign 3.72m',
                    'instrument': '43347 RTD Temperature Probe (Campbell Scientific)',
                    'long_name': "Temperature",
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'Additional_note': "There was a flood on 24/08/2021 that caused the accumulation of ~28cm of sediments. This instrument was not moved during the whole campaign. From 24/08/2021 16:55:00UTC due first to the height of water and then to the accumulation of sediments the height of this instrument changed",
                },
                'val': self.t04,
            },
            'tch04': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'rpm',
                    'height_above_ground_level': '4m from the beginning of the campaign until 24/08/2021 16:55:00UTC. Thereafter until the end of the campaign 3.72m',
                    'instrument': '43502-L Compact Aspirated Shield (Campbell Scientific)',
                    'long_name': "Tachometer output",
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'Additional_note': "There was a flood on 24/08/2021 that caused the accumulation of ~28cm of sediments. This instrument was not moved during the whole campaign. From 24/08/2021 16:55:00UTC due first to the height of water and then to the accumulation of sediments the height of this instrument changed",
                },
                'val': self.tch04,
            },
            't08': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'degrees_celsius',
                    'height_above_ground_level': '8m from the beginning of the campaign until 24/08/2021 16:55:00UTC. Thereafter until the end of the campaign 7.72m',
                    'instrument': '43347 RTD Temperature Probe (Campbell Scientific)',
                    'long_name': "Temperature",
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'Additional_note': "There was a flood on 24/08/2021 that caused the accumulation of ~28cm of sediments. This instrument was not moved during the whole campaign. From 24/08/2021 16:55:00UTC due first to the height of water and then to the accumulation of sediments the height of this instrument changed",
                },
                'val': self.t08,
            },
            'tch08': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'rpm',
                    'height_above_ground_level': '8m from the beginning of the campaign until 24/08/2021 16:55:00UTC. Thereafter until the end of the campaign 7.72m',
                    'instrument': '43502-L Compact Aspirated Shield (Campbell Scientific)',
                    'long_name': "Tachometer output",
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'Additional_note': "There was a flood on 24/08/2021 that caused the accumulation of ~28cm of sediments. This instrument was not moved during the whole campaign. From 24/08/2021 16:55:00UTC due first to the height of water and then to the accumulation of sediments the height of this instrument changed",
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
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'note_original_resolution': " 1 minute instantaneous",
                    'Additional_note': "There was a flood on 24/08/2021 that caused the accumulation of ~28cm of sediments. On 25/08/2021 around 11:00:00UTC we retrieved the humidity sensors that had been trapped under the layer of mud. On 28/08/2021 the soil humidity sensors were reinstalled",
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
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'note_original_resolution': " 1 minute instantaneous",
                    'Additional_note': "There was a flood on 24/08/2021 that caused the accumulation of ~28cm of sediments. On 25/08/2021 around 11:00:00UTC we retrieved the humidity sensors that had been trapped under the layer of mud. On 28/08/2021 the soil humidity sensors were reinstalled",
                },
                'val': self.perv,
            },
            'smch1': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'fractional',
                    'depth': '2 cm',
                    'instrument': 'CS616 Water Content Reflectometer (Campbell Scientific)',
                    'long_name': "Volumetric soil water content (horizontal position)",
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'note_original_resolution': " 1 minute instantaneous",
                    'Additional_note': "There was a flood on 24/08/2021 that caused the accumulation of ~28cm of sediments. On 25/08/2021 around 11:00:00UTC we retrieved the humidity sensors that had been trapped under the layer of mud. On 28/08/2021 the soil humidity sensors were reinstalled",
                },
                'val': self.smch1,
            },
            'perh1': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'microseconds',
                    'depth': '2 cm',
                    'instrument': 'CS616 Water Content Reflectometer (Campbell Scientific)',
                    'long_name': "Auxiliary variable: period (horizontal position)",
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'note_original_resolution': " 1 minute instantaneous",
                    'Additional_note': "There was a flood on 24/08/2021 that caused the accumulation of ~28cm of sediments. On 25/08/2021 around 11:00:00UTC we retrieved the humidity sensors that had been trapped under the layer of mud. On 28/08/2021 the soil humidity sensors were reinstalled",
                },
                'val': self.perh1,
            },
            'smch2': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'fractional',
                    'depth': '5 cm',
                    'instrument': 'CS616 Water Content Reflectometer (Campbell Scientific)',
                    'long_name': "Volumetric soil water content (horizontal position)",
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'note_original_resolution': " 1 minute instantaneous",
                    'Additional_note': "There was a flood on 24/08/2021 that caused the accumulation of ~28cm of sediments. On 25/08/2021 around 11:00:00UTC we retrieved the humidity sensors that had been trapped under the layer of mud. On 28/08/2021 the soil humidity sensors were reinstalled",
                },
                'val': self.smch2,
            },
            'perh2': {
                'dims': ('time'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'microseconds',
                    'depth': '5 cm',
                    'instrument': 'CS616 Water Content Reflectometer (Campbell Scientific)',
                    'long_name': "Auxiliary variable: period (horizontal position)",
                    'Level of data processing': "1a: Original data with consistent timestamp in UTC",
                    'note_original_resolution': " 1 minute instantaneous",
                    'Additional_note': "There was a flood on 24/08/2021 that caused the accumulation of ~28cm of sediments. On 25/08/2021 around 11:00:00UTC we retrieved the humidity sensors that had been trapped under the layer of mud. On 28/08/2021 the soil humidity sensors were reinstalled",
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


    def write_period_var(self, ncvar, outdir):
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
        nc_dims['time'] = self.timesteps #This is for 1 file for the whole campaign
        cm_vars['time']['val'] = self.time
        #cm_vars['time']['attrs']['units'] = cm_vars['time']['attrs']['units']\
        #        % (m_timesteps[0].strftime('%Y-%m-%d %H:%M:%S'))  #This is for 1 file per month
        cm_vars['time']['attrs']['units'] = cm_vars['time']['attrs']['units']\
                % (self.initial_datetime.strftime('%Y-%m-%d %H:%M:%S'))  #This is for 1 file for the whole campaign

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

        if (ncvar == 't005' or ncvar == 'rh005'):
            self.lon = all_stations.x[10]
            self.lat = all_stations.y[10]

        elif (ncvar == 'rswin' or ncvar == 'rswout' or ncvar == 'trad' or ncvar =='rlwin' or ncvar == 'radout' ):
            self.lon = all_stations.x[11]
            self.lat = all_stations.y[11]

        elif (ncvar == 'prec' ):
            self.lon = all_stations.x[6]
            self.lat = all_stations.y[6]

        elif (ncvar == 'p015' or ncvar == 'battan' or ncvar == 'tan' or ncvar == 'battlog' or ncvar == 'tlog'):
            self.lon = all_stations.x[8]
            self.lat = all_stations.y[8]

        elif (ncvar == 'wspd004' or ncvar == 'sdir004' or ncvar == 't01'):
            self.lon = all_stations.x[5]
            self.lat = all_stations.y[5]

        elif (ncvar == 'smcv'):
            self.lon = all_stations.x[12]
            self.lat = all_stations.y[12]

        elif (ncvar == 'smch1'):
            self.lon = all_stations.x[13]
            self.lat = all_stations.y[13]

        elif (ncvar == 'smch2'):
            self.lon = all_stations.x[9]
            self.lat = all_stations.y[9]


    def write_netcdf(self):
        """ Write NetCDF4 zipped files according to department standards plus CF-1.6 """

        # print one file per var
        #Variables of the netcdf are specified at the beginning inside _nc_vars()
        #All the netcdf files are in: /esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1a and inside this folder we create one folder per instrument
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
            self.retrieve_stations(ncvar,st_file=self.st_file)
            self.write_period_var(ncvar, outdir)


    def load_Tabla_1_sec(self):
        mes_study_s = 8
        mes_study_e = 9
        day_study_s = 11
        end_day = 31

        # Our datalogger has as a reference to the timestamp 1/1/1990 instead of 1970
        dt = datetime(1990, 1, 1) - datetime(1970, 1, 1)  # This is to transform the timestamp of the binary file
        datalogger1 = pd.DataFrame()  # To create an empty data frame
        N_samples = []
        names_files = []

        for k in range(mes_study_s, (mes_study_e + 1)):
            mes = "%02d" % (k)
            mes_int = int(mes)
            if k == 9:
                day_study_s = 1
                end_day = 5

            for i in range(day_study_s, (end_day + 1)):
                dia = "%02d" % (i)
                dia_int = int(dia)
                path_dia = '/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/original_files/datalogger1/2021' + mes + dia
                print(path_dia)
                if k == 8 and i == 8:
                    hour_study_s = 14
                else:
                    hour_study_s = 0
                if k == 9 and i == 5:
                    hour_study_e = 9
                else:
                    hour_study_e = 23

                for j in range(hour_study_s, (hour_study_e + 1)):
                    hora = "%02d" % (j)
                    hora_int = int(hora)
                    name = path_dia + '/Tabla_1_sec_2021' + mes + dia + '_' + hora + '00.dat'

                    data_datalogger1 = readTob1.read(name)
                    print(name)

                    data_datalogger1.rename(columns={'SECONDS': 'Date'}, inplace=True)  # change the name of the columns

                    data_datalogger1['Date'] = pd.to_datetime(data_datalogger1['Date'],
                                                              unit='s') + dt  # Convert date to date time object and add the 20 years of difference
                    print(data_datalogger1.shape[0])

                    # Prueba para comprobrar dimensiones de cada fichero Tabla_1_sec_ desde 6sept al 18 sept
                    N = data_datalogger1.shape[0]
                    file = name
                    N_samples.append(N)
                    names_files.append(file)

                    data_datalogger1 = data_datalogger1.set_index('Date',
                                                                  inplace=False)  # setting column 'date' as index column

                    if (mes_int == 8 and dia_int == 10 and hora_int == 10):
                        name = '/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/original_files/datalogger1/20210810/Tabla_1_sec_20210810_0024.dat'
                        data_datalogger1_1 = readTob1.read(name)
                        data_datalogger1_1.rename(columns={'SECONDS': 'Date'},
                                                  inplace=True)  # change the name of the columns
                        data_datalogger1_1['Date'] = pd.to_datetime(data_datalogger1_1['Date'],
                                                                    unit='s') + dt  # Convert date to date time object and add the 20 years of difference
                        data_datalogger1_1 = data_datalogger1_1.set_index('Date',
                                                                          inplace=False)  # setting column 'date' as index column
                        data_datalogger1 = data_datalogger1.append(data_datalogger1_1)

                        name = '/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/original_files/datalogger1/20210810/Tabla_1_sec_20210810_1038.dat'
                        data_datalogger1_2 = readTob1.read(name)
                        data_datalogger1_2.rename(columns={'SECONDS': 'Date'},
                                                  inplace=True)  # change the name of the columns
                        data_datalogger1_2['Date'] = pd.to_datetime(data_datalogger1_2['Date'],
                                                                    unit='s') + dt  # Convert date to date time object and add the 20 years of difference
                        data_datalogger1_2 = data_datalogger1_2.set_index('Date',
                                                                          inplace=False)  # setting column 'date' as index column
                        data_datalogger1_2.index = data_datalogger1_2.index + timedelta(hours=10)
                        data_datalogger1 = data_datalogger1.append(data_datalogger1_2)

                    if (
                            mes_int == 8 and dia_int == 11 and hora_int == 18):  # This is to adjust the data on 11th Sept at 18:52:09h and synchronize the timestamp with the compact
                        # After this time compact and datalogger were synchronized automatically by an ethernet cable
                        name = '/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/original_files/datalogger1/20210811/Tabla_1_sec_2021-08-10_00-31-30.10533.dat'
                        data_datalogger1_1 = readTob1.read(name)
                        data_datalogger1_1.rename(columns={'SECONDS': 'Date'},
                                                  inplace=True)  # change the name of the columns
                        data_datalogger1_1['Date'] = pd.to_datetime(data_datalogger1_1['Date'],
                                                                    unit='s') + dt  # Convert date to date time object and add the 20 years of difference
                        data_datalogger1_1 = data_datalogger1_1.set_index('Date',
                                                                          inplace=False)  # setting column 'date' as index column
                        data_datalogger1 = data_datalogger1.append(data_datalogger1_1)

                    if (
                            mes_int == 8 and dia_int == 11 and hora_int == 19):  # This is to adjust the data on 11th Sept at 18:52:09h and synchronize the timestamp with the compact
                        # After this time compact and datalogger were synchronized automatically by an ethernet cable
                        before_sync = data_datalogger1.iloc[
                                      0:2161]  # data of 11th Aug from 18:16:09 UTC to 18:52:09 UTC before synchronization
                        before_sync.index = before_sync.index - timedelta(seconds=8)
                        after_sync = data_datalogger1.iloc[
                                     2161:]
                        data_datalogger1 = before_sync.append(after_sync)

                    # From 3rd Sept 17UTC all the files have the timestamp in UTC
                    data_datalogger1.index = data_datalogger1.index.tz_localize('UTC')
                    if (
                            mes_int == 8 and dia_int == 11 and hora_int < 19):  # This is to adjust the data and synchronize the timestamp with the compact
                        # After this time compact and datalogger were synchronized automatically by an ethernet cable
                        data_datalogger1.index = data_datalogger1.index - timedelta(seconds=10)

                    data_datalogger1 = data_datalogger1.reindex(
                        pd.date_range(start=data_datalogger1.index[0], end=data_datalogger1.index[-1],
                                      freq='1s'))  # Filling the gaps with NaN
                    datalogger1 = datalogger1.append(data_datalogger1)

        # I have completed the gaps in the hourly files with nans but I want also to fill with nans also the hourly gaps
        datalogger1 = datalogger1.reindex(pd.date_range(start=datalogger1.index[0], end=datalogger1.index[-1],
                                                        freq='1s'))  # Filling the gaps with NaN
        n_samples = {'name': names_files, 'N_samples': N_samples}
        n_samples = pd.DataFrame(n_samples)
        return datalogger1

    def retrieve_datalogger_level1adata(self):
        """ Read html/csv files daily downloaded from AERONET website """

        dataframe = self.load_Tabla_1_sec()
        #dataframe=dataframe.loc['2021-08-11 17:16:00':'2021-09-04 10:58:28']

        time_vector=[(dataframe.index[idx+1]-dataframe.index[0]).total_seconds() for idx in range(len(dataframe.index)-1)]
        time_vector.insert(0,0)
        self.time = time_vector
        self.initial_datetime = dataframe.index[0]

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
        #I make a print to show only valid values. This means i hide masked values
        #print(self.RH[~self.RH.mask])
        self.write_netcdf()

if __name__ == "__main__":
    x = datalogger1_level1a()
    #print("Formatting for date %s ..." % cl.curdate)
    x.retrieve_datalogger_level1adata()


