#!/usr/bin/env python
import pandas as pd
from python_programs import readTob1
import datetime
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
import numpy as np
from calendar import monthrange
import math

def filters1b(datalogger1):
    #Create nans to have the dataset complete from 1st september to 31 october
    #timesteps = pd.date_range('20190901 00:00:00', '20191031 23:59:59', tz='UTC', freq='1S')
    #datalogger1 = datalogger1.reindex(pd.date_range(start=timesteps[0], end=timesteps[-1], freq='1s'))  #Filling the gaps with NaN


    ## In particular before connecting the temp. sensors to the datalogger RTD_C_1 -274.2; RTD_C_2 -240.6; RTD_C_3 -272.9; RTD_C_4 256.2; AirTC -8190. When the value of AirTC is invalid RH too.
    datalogger1['RH'] = np.where(datalogger1['AirTC'] < 0, np.nan, datalogger1['RH'])  #Put nan at RH when airTC is negative
    datalogger1['AirTC'] = np.where(datalogger1['AirTC'] < 0, np.nan, datalogger1['AirTC']) #Put nan at airTC when the value is negative
    #I detected manually three outliers and I removed them
    datalogger1.loc['2019-09-04 13:29:50',['AirTC','RH']] = np.nan
    datalogger1.loc['2019-09-04 13:41:50',['AirTC','RH']] = np.nan
    datalogger1.loc['2019-09-05 09:38:03',['AirTC','RH']] = np.nan

    ## In particular before connecting the sensors of soil humidity to the datalogger VW_, PA_uS_ -8190 and in very few cases VW_ and PA_uS ==0
    datalogger1['VW_1'] = np.where(((datalogger1['VW_1'] < -8000)|(datalogger1['VW_1'] == 0)), np.nan, datalogger1['VW_1'])
    datalogger1['PA_uS_1'] = np.where(((datalogger1['PA_uS_1'] < -7000)|(datalogger1['PA_uS_1'] == 0)), np.nan, datalogger1['PA_uS_1'])
    datalogger1['VW_2'] = np.where(((datalogger1['VW_2'] < -8000)|(datalogger1['VW_2'] == 0)), np.nan, datalogger1['VW_2'])
    datalogger1['PA_uS_2'] = np.where(((datalogger1['PA_uS_2'] < -7000)|(datalogger1['PA_uS_1'] == 0)), np.nan, datalogger1['PA_uS_2'])
    datalogger1['VW_3'] = np.where(((datalogger1['VW_3'] < -8000)|(datalogger1['VW_3'] == 0)), np.nan, datalogger1['VW_3'])
    datalogger1['PA_uS_3'] = np.where(((datalogger1['PA_uS_3'] < -7000)|(datalogger1['PA_uS_3'] == 0)), np.nan, datalogger1['PA_uS_3'])

    #During the first two days of the campaign the values of the horizontal sensors are not representative of natural conditions
    #Becasue to bury them we added some water
    datalogger1.loc['2019-09-02 17:59:28':'2019-09-04 23:59:59' ,['VW_2','VW_3','PA_uS_2','PA_uS_3']] = np.nan

    ## In particular before connecting the radiometer to the datalogger SR01Up and SR01Dn show values of +-7999; NR01TK 7999; IR01UpCo 8191; IR01DnCo 8191
    datalogger1['SR01Up'] = np.where((datalogger1['SR01Up'] < -2000),np.nan, datalogger1['SR01Up'])
    datalogger1['SR01Dn'] = np.where((datalogger1['SR01Dn'] < -6000), np.nan, datalogger1['SR01Dn'])
    datalogger1['IR01UpCo'] = np.where(((datalogger1['IR01UpCo'] > 7900)|(datalogger1['IR01UpCo'] < -8000)), np.nan, datalogger1['IR01UpCo']) #I also found values <-8000 2019-09-13 04:48:00', '2019-09-16 10:43:00', '2019-09-17 10:03:00', '2019-09-18 09:48:00','2019-09-23 01:48:00', '2019-09-25 10:18:00','2019-10-01 07:59:42', '2019-10-01 07:59:48'
    datalogger1['IR01DnCo'] = np.where(((datalogger1['IR01DnCo'] > 7900)|(datalogger1['IR01DnCo'] < -8000)), np.nan, datalogger1['IR01DnCo'])
    datalogger1['NR01TK'] = np.where(((datalogger1['NR01TK'] > 5000)|(datalogger1['NR01TK'] < -7000)), np.nan, datalogger1['NR01TK'])
    datalogger1.loc['2019-09-05 08:38:39':'2019-09-05 08:40:09' ,['SR01Up','SR01Dn','IR01UpCo','IR01DnCo','NR01TK']] = np.nan
    datalogger1.loc['2019-09-08 09:09:33':'2019-09-08 09:11:03' ,['SR01Up','SR01Dn','IR01UpCo','IR01DnCo','NR01TK']] = np.nan
    datalogger1.loc['2019-09-09 08:58:02':'2019-09-09 08:59:32' ,['SR01Up','SR01Dn','IR01UpCo','IR01DnCo','NR01TK']] = np.nan
    datalogger1.loc['2019-09-10 09:18:39':'2019-09-10 09:20:39' ,['SR01Up','SR01Dn','IR01UpCo','IR01DnCo','NR01TK']] = np.nan #120seconds instead of 90
    datalogger1.loc['2019-09-11 08:36:48':'2019-09-11 08:38:18' ,['SR01Up','SR01Dn','IR01UpCo','IR01DnCo','NR01TK']] = np.nan
    datalogger1.loc['2019-09-12 08:16:18':'2019-09-12 08:17:48' ,['SR01Up','SR01Dn','IR01UpCo','IR01DnCo','NR01TK']] = np.nan
    datalogger1.loc['2019-09-13 09:46:13':'2019-09-13 09:47:43' ,['SR01Up','SR01Dn','IR01UpCo','IR01DnCo','NR01TK']] = np.nan
    datalogger1.loc['2019-09-14 09:51:24':'2019-09-14 09:52:54' ,['SR01Up','SR01Dn','IR01UpCo','IR01DnCo','NR01TK']] = np.nan
    datalogger1.loc['2019-09-15 08:25:30':'2019-09-15 08:27:00' ,['SR01Up','SR01Dn','IR01UpCo','IR01DnCo','NR01TK']] = np.nan
    datalogger1.loc['2019-09-16 08:08:16':'2019-09-16 08:09:46' ,['SR01Up','SR01Dn','IR01UpCo','IR01DnCo','NR01TK']] = np.nan
    datalogger1.loc['2019-09-17 08:36:03':'2019-09-17 08:37:33' ,['SR01Up','SR01Dn','IR01UpCo','IR01DnCo','NR01TK']] = np.nan
    datalogger1.loc['2019-09-18 08:12:49':'2019-09-18 08:14:19' ,['SR01Up','SR01Dn','IR01UpCo','IR01DnCo','NR01TK']] = np.nan
    datalogger1.loc['2019-09-19 08:33:28':'2019-09-19 08:35:28' ,['SR01Up','SR01Dn','IR01UpCo','IR01DnCo','NR01TK']] = np.nan #120seconds instead of 90
    datalogger1.loc['2019-09-20 08:08:01':'2019-09-20 08:10:01' ,['SR01Up','SR01Dn','IR01UpCo','IR01DnCo','NR01TK']] = np.nan #120seconds instead of 90
    datalogger1.loc['2019-09-21 08:07:44':'2019-09-21 08:09:44' ,['SR01Up','SR01Dn','IR01UpCo','IR01DnCo','NR01TK']] = np.nan #120seconds instead of 90
    datalogger1.loc['2019-09-22 08:14:10':'2019-09-22 08:15:40' ,['SR01Up','SR01Dn','IR01UpCo','IR01DnCo','NR01TK']] = np.nan
    datalogger1.loc['2019-09-23 09:44:59':'2019-09-23 09:46:59' ,['SR01Up','SR01Dn','IR01UpCo','IR01DnCo','NR01TK']] = np.nan #120seconds instead of 90
    datalogger1.loc['2019-09-24 08:04:14':'2019-09-24 08:05:44' ,['SR01Up','SR01Dn','IR01UpCo','IR01DnCo','NR01TK']] = np.nan
    datalogger1.loc['2019-09-25 09:26:58':'2019-09-25 09:28:28' ,['SR01Up','SR01Dn','IR01UpCo','IR01DnCo','NR01TK']] = np.nan
    datalogger1.loc['2019-09-26 08:41:06':'2019-09-26 08:42:36' ,['SR01Up','SR01Dn','IR01UpCo','IR01DnCo','NR01TK']] = np.nan
    datalogger1.loc['2019-09-27 08:30:25':'2019-09-27 08:31:55' ,['SR01Up','SR01Dn','IR01UpCo','IR01DnCo','NR01TK']] = np.nan
    datalogger1.loc['2019-09-28 08:13:50':'2019-09-28 08:15:50' ,['SR01Up','SR01Dn','IR01UpCo','IR01DnCo','NR01TK']] = np.nan #120seconds instead of 90
    datalogger1.loc['2019-09-29 08:26:25':'2019-09-29 08:28:25' ,['SR01Up','SR01Dn','IR01UpCo','IR01DnCo','NR01TK']] = np.nan #120seconds instead of 90
    datalogger1.loc['2019-09-30 08:33:28':'2019-09-30 08:34:58' ,['SR01Up','SR01Dn','IR01UpCo','IR01DnCo','NR01TK']] = np.nan

    ## In particular before connecting the instruments to the datalogger WS_ms and WindDir_ show values of -8190 & 999
    datalogger1['WS_ms_1'] = np.where(((datalogger1['WS_ms_1'] < -8000) | (datalogger1['WS_ms_1'] >= 900)), np.nan, datalogger1['WS_ms_1'])
    datalogger1['WS_ms_2'] = np.where(((datalogger1['WS_ms_2'] < -8000) | (datalogger1['WS_ms_2'] >= 900)), np.nan, datalogger1['WS_ms_2'])
    datalogger1['WS_ms_3'] = np.where(((datalogger1['WS_ms_3'] < -8000) | (datalogger1['WS_ms_3'] >= 900)), np.nan, datalogger1['WS_ms_3'])
    datalogger1['WS_ms_4'] = np.where(((datalogger1['WS_ms_4'] < -8000) | (datalogger1['WS_ms_4'] >= 900)), np.nan, datalogger1['WS_ms_4'])
    datalogger1['WS_ms_5'] = np.where(((datalogger1['WS_ms_5'] < -8000) | (datalogger1['WS_ms_5'] >= 900)), np.nan, datalogger1['WS_ms_5'])

    datalogger1['WindDir_1'] = np.where(((datalogger1['WindDir_1'] < -8000) | (datalogger1['WindDir_1'] > 900)), np.nan, datalogger1['WindDir_1'])
    datalogger1['WindDir_2'] = np.where(((datalogger1['WindDir_2'] < -8000) | (datalogger1['WindDir_2'] > 900)), np.nan, datalogger1['WindDir_2'])
    datalogger1['WindDir_3'] = np.where(((datalogger1['WindDir_3'] < -8000) | (datalogger1['WindDir_3'] > 900)), np.nan, datalogger1['WindDir_3'])
    datalogger1['WindDir_4'] = np.where(((datalogger1['WindDir_4'] < -8000) | (datalogger1['WindDir_4'] > 900)), np.nan, datalogger1['WindDir_4'])
    datalogger1['WindDir_5'] = np.where(((datalogger1['WindDir_5'] < -8000) | (datalogger1['WindDir_5'] > 900)), np.nan, datalogger1['WindDir_5'])

    #The zeros between these periods of time are not real. So I have replaced them by NaN
    datalogger1.loc['2019-09-04 13:29:49':'2019-09-04 13:29:51' ,['WS_ms_1','WindDir_1','WS_ms_2','WindDir_2','WS_ms_3','WindDir_3','WS_ms_4','WindDir_4','WS_ms_5','WindDir_5']] = np.nan
    datalogger1.loc['2019-09-04 13:41:49':'2019-09-04 13:41:51' ,['WS_ms_1','WindDir_1','WS_ms_2','WindDir_2','WS_ms_3','WindDir_3','WS_ms_4','WindDir_4','WS_ms_5','WindDir_5']] = np.nan
    datalogger1.loc['2019-09-05 09:36:06':'2019-09-05 09:36:08' ,['WS_ms_1','WindDir_1','WS_ms_2','WindDir_2','WS_ms_3','WindDir_3','WS_ms_4','WindDir_4','WS_ms_5','WindDir_5']] = np.nan
    datalogger1.loc['2019-09-05 09:38:02':'2019-09-05 09:38:04' ,['WS_ms_1','WindDir_1','WS_ms_2','WindDir_2','WS_ms_3','WindDir_3','WS_ms_4','WindDir_4','WS_ms_5','WindDir_5']] = np.nan

    # Coordinates of meteorological tower in Morocco Latitude: 29,82511ºN Longitude: 5.87356ºW . Model: WMM(2014-2019) Date: 1/09/2019
    ### Declination correction using WMM(2014-2019) = 1.12° W  ± 0.30°  changing by  0.14° E per year
    ### Declination correction using IGRF (1590-2024) = 1.09° W  changing by  0.14° E per year
    ### Declination ºE is considered as positive, means that the magnetic north is on the right of the true north. True north= 360º - declination
    ### Declination ºW is considered as negative, means that the magnetic north is on the left of the true north. True north= 0º + declination
    ### We want to have our wind direction data referred to true north. So, true north must be 0ºN. We apply the declination correction using IGFR (1590-2024),
    ### Our 1.09º is 0º in the true north system, 2.09º is 1.09º in the true north system ... Wind direction corrected = (our wind direction - 1.09º)
    ### if wind direction corrected is < 0 we add 360º

    datalogger1['WindDir_1'] = datalogger1['WindDir_1'] - 1.09
    datalogger1['WindDir_1'] = np.where((datalogger1['WindDir_1'] < 0), (datalogger1['WindDir_1']+360), datalogger1['WindDir_1'])
    datalogger1['WindDir_2'] = datalogger1['WindDir_2'] - 1.09
    datalogger1['WindDir_2'] = np.where((datalogger1['WindDir_2'] < 0), (datalogger1['WindDir_2']+360), datalogger1['WindDir_2'])
    datalogger1['WindDir_3'] = datalogger1['WindDir_3'] - 1.09
    datalogger1['WindDir_3'] = np.where((datalogger1['WindDir_3'] < 0), (datalogger1['WindDir_3']+360), datalogger1['WindDir_3'])
    datalogger1['WindDir_4'] = datalogger1['WindDir_4'] - 1.09
    datalogger1['WindDir_4'] = np.where((datalogger1['WindDir_4'] < 0), (datalogger1['WindDir_4']+360), datalogger1['WindDir_4'])
    datalogger1['WindDir_5'] = datalogger1['WindDir_5'] - 1.09
    datalogger1['WindDir_5'] = np.where((datalogger1['WindDir_5'] < 0), (datalogger1['WindDir_5']+360), datalogger1['WindDir_5'])

    ## In particular before connecting the temp. sensors to the datalogger RTD_C_1 -274.2; RTD_C_2 -240.6; RTD_C_3 -272.9; RTD_C_4 256.2; AirTC -8190
    datalogger1['RTD_C_1'] = np.where(datalogger1['RTD_C_1'] < 0, np.nan, datalogger1['RTD_C_1'])
    datalogger1['RTD_C_2'] = np.where(datalogger1['RTD_C_2'] < 0, np.nan, datalogger1['RTD_C_2'])
    datalogger1['RTD_C_3'] = np.where(datalogger1['RTD_C_3'] < 0, np.nan, datalogger1['RTD_C_3'])
    datalogger1['RTD_C_4'] = np.where(datalogger1['RTD_C_4'] < 0, np.nan, datalogger1['RTD_C_4'])


    # Filter during time of generator maintenance
    datalogger1.loc['2019-09-03 09:19:15':'2019-09-03 10:35:56',['RTD_C_1', 'RTD_C_2', 'RTD_C_3', 'RTD_C_4']] = np.nan
    datalogger1.loc['2019-09-07 10:05:28':'2019-09-07 10:41:46',['RTD_C_1', 'RTD_C_2', 'RTD_C_3', 'RTD_C_4']] = np.nan
    datalogger1.loc['2019-09-12 10:44:45':'2019-09-12 10:44:57',['RTD_C_1', 'RTD_C_2', 'RTD_C_3', 'RTD_C_4']] = np.nan
    datalogger1.loc['2019-09-16 10:33:27':'2019-09-16 10:33:58',['RTD_C_1', 'RTD_C_2', 'RTD_C_3', 'RTD_C_4']] = np.nan
    datalogger1.loc['2019-09-18 10:30:02':'2019-09-18 10:33:31',['RTD_C_1', 'RTD_C_2', 'RTD_C_3', 'RTD_C_4']] = np.nan
    datalogger1.loc['2019-09-22 11:35:14':'2019-09-22 11:35:23',['RTD_C_1', 'RTD_C_2', 'RTD_C_3', 'RTD_C_4']] = np.nan
    datalogger1.loc['2019-09-25 09:54:11':'2019-09-25 10:10:29',['RTD_C_1', 'RTD_C_2', 'RTD_C_3', 'RTD_C_4']] = np.nan
    datalogger1.loc['2019-09-29 10:01:41':'2019-09-29 10:01:43',['RTD_C_1', 'RTD_C_2', 'RTD_C_3', 'RTD_C_4']] = np.nan

    #Filter during raingauge testing
    datalogger1.loc['2019-09-23 17:56:32',['Rain_mm_Tot']] = np.nan
    datalogger1.loc['2019-09-23 17:56:48',['Rain_mm_Tot']] = np.nan

datalogger1[datalogger1['RH'] < 0]
datalogger2[datalogger2.isnull()]
datalogger1[datalogger1.isin([datalogger1['RH'] < 0])].stack()

from mywindrose import WindroseAxes
from matplotlib import pyplot as plt
import matplotlib.cm as cm
import numpy as np

ws = np.random.random(500) * 6
wd = np.random.random(500) * 360

ax = WindroseAxes.from_ax(rmax=50) #This is for creating the axis of the wind rose rmax is the maximum frequency to represent in the windrose
ax.bar(wd, ws,cmap=cm.OrRd, bins = np.array([0, 2, 4, 6, 8, 10, 12, 14, 16]),nsector=16,normed=True, opening=0.9, edgecolor='white') #This is to add the data to the axis
ax.set_legend()

