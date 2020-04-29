# !/usr/bin/env python
##Program to read all the data from 1st datalogger for the first field campaign in Morocco
#os.chdir("/home/Earth/cgonzal6/Documents/Cristina/M'HAMID/python_programs")

#To delete all the variables
for name in dir():
    if not name.startswith('_'):
        del globals()[name]


import pandas as pd
import readTob1
import datetime
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
import numpy as np

# Our datalogger has as a reference to the timestamp 1/1/1990 instead of 1970
dt = datetime(1990, 1, 1) - datetime(1970, 1, 1)

data_datalogger1 = pd.DataFrame()
for i in range(4, 5):
    # i=14
    dia = "%02d" % (i)
    path_dia = '/esarchive/scratch/cgonzal6/FRAGMENT/DATA MOROCCO/DATALOGGER1/201909' + dia

    for j in range(0, 14):
        hora = "%02d" % (j)
        name = path_dia + '/Tabla_1_sec_201909' + dia + '_' + hora + '00.dat'
        datalogger1 = readTob1.read(name)
        # change the name of the columns
        datalogger1.rename(columns={'SECONDS': 'Date'}, inplace=True)

        # Convert date to date time object and add the 20 years of difference
        datalogger1['Date'] = pd.to_datetime(datalogger1['Date'], unit='s') + dt
        datalogger1.set_index('Date', inplace=True)  # set column 'date' to index
        datalogger1 = datalogger1.reindex(
            pd.date_range(start=datalogger1.index[0], end=datalogger1.index[-1], freq='1s'))

        data_datalogger1 = data_datalogger1.append(datalogger1)
        datalogger1 = data_datalogger1

    for j in range(15, 24):
        hora = "%02d" % (j)
        name = path_dia + '/Tabla_1_sec_201909' + dia + '_' + hora + '00.dat'
        datalogger1 = readTob1.read(name)
        # change the name of the columns
        datalogger1.rename(columns={'SECONDS': 'Date'}, inplace=True)

        # Convert date to date time object and add the 20 years of difference
        datalogger1['Date'] = pd.to_datetime(datalogger1['Date'], unit='s') + dt
        datalogger1.set_index('Date', inplace=True)  # set column 'date' to index
        datalogger1 = datalogger1.reindex(
            pd.date_range(start=datalogger1.index[0], end=datalogger1.index[-1], freq='1s'))

        data_datalogger1 = data_datalogger1.append(datalogger1)
        datalogger1 = data_datalogger1

for i in range(5, 19):
    # i=14
    dia = "%02d" % (i)
    path_dia = '/esarchive/scratch/cgonzal6/FRAGMENT/DATA MOROCCO/DATALOGGER1/201909' + dia

    for j in range(0, 24):
        hora = "%02d" % (j)
        name = path_dia + '/Tabla_1_sec_201909' + dia + '_' + hora + '00.dat'
        datalogger1 = readTob1.read(name)
        # change the name of the columns
        datalogger1.rename(columns={'SECONDS': 'Date'}, inplace=True)

        # Convert date to date time object and add the 20 years of difference
        datalogger1['Date'] = pd.to_datetime(datalogger1['Date'], unit='s') + dt
        datalogger1.set_index('Date', inplace=True)  # set column 'date' to index
        datalogger1 = datalogger1.reindex(
            pd.date_range(start=datalogger1.index[0], end=datalogger1.index[-1], freq='1s'))

        data_datalogger1 = data_datalogger1.append(datalogger1)
        datalogger1 = data_datalogger1

for i in range(19, 20):
    # i=14
    dia = "%02d" % (i)
    path_dia = '/esarchive/scratch/cgonzal6/FRAGMENT/DATA MOROCCO/DATALOGGER1/201909' + dia

    for j in range(0, 20):
        hora = "%02d" % (j)
        name = path_dia + '/Tabla_1_sec_201909' + dia + '_' + hora + '00.dat'
        datalogger1 = readTob1.read(name)
        # change the name of the columns
        datalogger1.rename(columns={'SECONDS': 'Date'}, inplace=True)

        # Convert date to date time object and add the 20 years of difference
        datalogger1['Date'] = pd.to_datetime(datalogger1['Date'], unit='s') + dt
        datalogger1.set_index('Date', inplace=True)  # set column 'date' to index
        datalogger1 = datalogger1.reindex(
            pd.date_range(start=datalogger1.index[0], end=datalogger1.index[-1], freq='1s'))

        data_datalogger1 = data_datalogger1.append(datalogger1)
        datalogger1 = data_datalogger1

    for j in range(21, 24):
        hora = "%02d" % (j)
        name = path_dia + '/Tabla_1_sec_201909' + dia + '_' + hora + '00.dat'
        datalogger1 = readTob1.read(name)
        # change the name of the columns
        datalogger1.rename(columns={'SECONDS': 'Date'}, inplace=True)

        # Convert date to date time object and add the 20 years of difference
        datalogger1['Date'] = pd.to_datetime(datalogger1['Date'], unit='s') + dt
        datalogger1.set_index('Date', inplace=True)  # set column 'date' to index
        datalogger1 = datalogger1.reindex(
            pd.date_range(start=datalogger1.index[0], end=datalogger1.index[-1], freq='1s'))

        data_datalogger1 = data_datalogger1.append(datalogger1)
        datalogger1 = data_datalogger1

for i in range(20, 31):
    # i=14
    dia = "%02d" % (i)
    path_dia = '/esarchive/scratch/cgonzal6/FRAGMENT/DATA MOROCCO/DATALOGGER1/201909' + dia

    for j in range(0, 24):
        hora = "%02d" % (j)
        name = path_dia + '/Tabla_1_sec_201909' + dia + '_' + hora + '00.dat'
        datalogger1 = readTob1.read(name)
        # change the name of the columns
        datalogger1.rename(columns={'SECONDS': 'Date'}, inplace=True)

        # Convert date to date time object and add the 20 years of difference
        datalogger1['Date'] = pd.to_datetime(datalogger1['Date'], unit='s') + dt
        datalogger1.set_index('Date', inplace=True)  # set column 'date' to index
        datalogger1 = datalogger1.reindex(
            pd.date_range(start=datalogger1.index[0], end=datalogger1.index[-1], freq='1s'))

        data_datalogger1 = data_datalogger1.append(datalogger1)
        datalogger1 = data_datalogger1

for i in range(1, 2):
    # i=14
    dia = "%02d" % (i)
    path_dia = '/esarchive/scratch/cgonzal6/FRAGMENT/DATA MOROCCO/DATALOGGER1/201910' + dia

    for j in range(0, 9):
        hora = "%02d" % (j)
        name = path_dia + '/Tabla_1_sec_201910' + dia + '_' + hora + '00.dat'
        datalogger1 = readTob1.read(name)
        # change the name of the columns
        datalogger1.rename(columns={'SECONDS': 'Date'}, inplace=True)

        # Convert date to date time object and add the 20 years of difference
        datalogger1['Date'] = pd.to_datetime(datalogger1['Date'], unit='s') + dt
        datalogger1.set_index('Date', inplace=True)  # set column 'date' to index
        datalogger1 = datalogger1.reindex(
            pd.date_range(start=datalogger1.index[0], end=datalogger1.index[-1], freq='1s'))

        data_datalogger1 = data_datalogger1.append(datalogger1)
        datalogger1 = data_datalogger1

# Find rows with NaN
nan_rows = datalogger1[datalogger1['AirTC'].isnull()]

# Find rows with negative temperatures
datalogger1['RTD_C_1'] = np.where(datalogger1['RTD_C_1'] < 0, 0, datalogger1['RTD_C_1'])
datalogger1['RTD_C_2'] = np.where(datalogger1['RTD_C_2'] < 0, 0, datalogger1['RTD_C_2'])
datalogger1['RTD_C_3'] = np.where(datalogger1['RTD_C_3'] < 0, 0, datalogger1['RTD_C_3'])
datalogger1['RTD_C_4'] = np.where(datalogger1['RTD_C_4'] < 0, 0, datalogger1['RTD_C_4'])
datalogger1['AirTC'] = np.where(datalogger1['AirTC'] < 0, 0, datalogger1['AirTC'])

datalogger1['SR01Up'] = np.where(((datalogger1['SR01Up'] < 0) | (datalogger1['SR01Up'] > 2000)), 0, datalogger1['SR01Up'])
datalogger1['SR01Dn'] = np.where(((datalogger1['SR01Dn'] < 0) |(datalogger1['SR01Dn'] > 2000)), 0, datalogger1['SR01Dn'])
datalogger1['IR01UpCo'] = np.where(((datalogger1['IR01UpCo'] < 0) | (datalogger1['IR01UpCo'] > 2000)), 0, datalogger1['IR01UpCo'])
datalogger1['IR01DnCo'] = np.where(((datalogger1['IR01DnCo'] < 0) | (datalogger1['IR01DnCo'] > 2000)), 0, datalogger1['IR01DnCo'])
datalogger1['NR01TK'] = np.where(((datalogger1['NR01TK'] < 0) | (datalogger1['NR01TK'] > 2000)), 0, datalogger1['NR01TK'])
datalogger1['WS_ms_1'] = np.where(((datalogger1['WS_ms_1'] < 0) | (datalogger1['WS_ms_1'] >= 500)), 0, datalogger1['WS_ms_1'])
datalogger1['WS_ms_2'] = np.where(((datalogger1['WS_ms_2'] < 0) | (datalogger1['WS_ms_2'] >= 500)), 0, datalogger1['WS_ms_2'])
datalogger1['WS_ms_3'] = np.where(((datalogger1['WS_ms_3'] < 0) | (datalogger1['WS_ms_3'] >= 500)), 0, datalogger1['WS_ms_3'])
datalogger1['WS_ms_4'] = np.where(((datalogger1['WS_ms_4'] < 0) | (datalogger1['WS_ms_4'] >= 500)), 0, datalogger1['WS_ms_4'])
datalogger1['WS_ms_5'] = np.where(((datalogger1['WS_ms_5'] < 0) | (datalogger1['WS_ms_5'] >= 500)), 0, datalogger1['WS_ms_5'])
datalogger1['VW_1'] = np.where(datalogger1['VW_1'] < 0, 0, datalogger1['VW_1'])
datalogger1['VW_2'] = np.where(datalogger1['VW_2'] < 0, 0, datalogger1['VW_2'])
datalogger1['VW_3'] = np.where(datalogger1['VW_3'] < 0, 0, datalogger1['VW_3'])

datalogger1 = datalogger1.reset_index()
# Variables datalogger 1
Date = datalogger1['index']
AirTC = datalogger1['AirTC']
RH = datalogger1['RH']
SR01Up = datalogger1['SR01Up']
SR01Dn = datalogger1['SR01Dn']
NR01TK = datalogger1['NR01TK']
IR01UpCo = datalogger1['IR01UpCo']
IR01DnCo = datalogger1['IR01DnCo']
WS_ms_1 = datalogger1['WS_ms_1']
WindDir_1 = datalogger1['WindDir_1']
WS_ms_2 = datalogger1['WS_ms_2']
WindDir_2 = datalogger1['WindDir_2']
WS_ms_3 = datalogger1['WS_ms_3']
WindDir_3 = datalogger1['WindDir_3']
WS_ms_4 = datalogger1['WS_ms_4']
WindDir_4 = datalogger1['WindDir_4']
WS_ms_5 = datalogger1['WS_ms_5']
WindDir_5 = datalogger1['WindDir_5']
RTD_C_1 = datalogger1['RTD_C_1']
Tach_43502_1 = datalogger1['Tach_43502_1']
RTD_C_2 = datalogger1['RTD_C_2']
Tach_43502_2 = datalogger1['Tach_43502_2']
RTD_C_3 = datalogger1['RTD_C_3']
Tach_43502_3 = datalogger1['Tach_43502_3']
RTD_C_4 = datalogger1['RTD_C_4']
Tach_43502_4 = datalogger1['Tach_43502_4']
VW_1 = datalogger1['VW_1']
PA_uS_1 = datalogger1['PA_uS_1']
VW_2 = datalogger1['VW_2']
PA_uS_2 = datalogger1['PA_uS_2']
VW_3 = datalogger1['VW_3']
PA_uS_3 = datalogger1['PA_uS_3']
Rain_mm_Tot = datalogger1['Rain_mm_Tot']
BP_mbar = datalogger1['BP_mbar']
CDM1BattV = datalogger1['CDM1BattV']
CDM1PTempC1 = datalogger1['CDM1PTempC1']
BattV = datalogger1['BattV']
Logger_Temp = datalogger1['Logger_Temp']

