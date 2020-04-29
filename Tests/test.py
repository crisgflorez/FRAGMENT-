# !/usr/bin/env python
##Program to read and plot the files from dataloggers
#os.chdir("/home/Earth/cgonzal6/Documents/Cristina/M'HAMID/python_programs")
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

# Find rows with NaN
nan_rows = datalogger1[datalogger1['AirTC'].isnull()]

# Find rows with negative temperatures
datalogger1['RTD_C_1'] = np.where(datalogger1['RTD_C_1'] < 0, 0, datalogger1['RTD_C_1'])
datalogger1['RTD_C_2'] = np.where(datalogger1['RTD_C_2'] < 0, 0, datalogger1['RTD_C_2'])
datalogger1['RTD_C_3'] = np.where(datalogger1['RTD_C_3'] < 0, 0, datalogger1['RTD_C_3'])
datalogger1['RTD_C_4'] = np.where(datalogger1['RTD_C_4'] < 0, 0, datalogger1['RTD_C_4'])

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

####DATALOGGER BATTERY
#fig, ax = plt.subplots()
ax=plt.subplot(1, 2, 1)
plt.scatter(Date, BattV,marker='.',s=1)
# plt.title('Info')
plt.ylabel('Logger Battery (V)')
plt.xlabel('Time')
# plt.grid(True,color='k', linestyle='-', linewidth=1)
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='k', linestyle='--')
plt.xticks(rotation=30)
hours = md.HourLocator(interval=2)
dateFmt = md.DateFormatter('%d%b %H:%M')
ax.set_xlim(Date[0], Date[len(Date)-1])
ax.xaxis.set_major_formatter(dateFmt)
ax.xaxis.set_major_locator(hours)
# xlocator = md.MinuteLocator(byminute=[0,15,30,45], interval = 1)
xlocator = md.HourLocator(interval=1)
ax.xaxis.set_minor_locator(xlocator)

####DATALOGGER TEMPERATURE
#fig, ax = plt.subplots()
ax=plt.subplot(1, 2, 2)
plt.scatter(Date, Logger_Temp,marker='.',s=1)
# plt.title('Info')
plt.ylabel('Logger Temp (ºC)')
plt.xlabel('Time')
# plt.grid(True,color='k', linestyle='-', linewidth=1)
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='k', linestyle='--')
plt.xticks(rotation=30)
hours = md.HourLocator(interval=2)
dateFmt = md.DateFormatter('%d%b %H:%M')
ax.set_xlim(Date[0], Date[len(Date)-1])
ax.xaxis.set_major_formatter(dateFmt)
ax.xaxis.set_major_locator(hours)
# xlocator = md.MinuteLocator(byminute=[0,15,30,45], interval = 1)
xlocator = md.HourLocator(interval=1)
ax.xaxis.set_minor_locator(xlocator)

#fig.savefig("/home/Earth/cgonzal6/Documents/Cristina/M'HAMID/graphs/4sep_logger.png")



####WINDSONICS
###Heights: WS_1:0,4m; WS_2:0,8m; WS_3:2m; WS_4:5m; WS_5:10m
fig, ax1 = plt.subplots()
#ax1=plt.subplot(4, 3, 2)
plt.scatter(Date, WS_ms_1, label='WS_1 at 0.4m', marker='.',s=2)
plt.scatter(Date, WS_ms_2, label='WS_2 at 0.8m', marker='.',s=2)
plt.scatter(Date, WS_ms_3, label='WS_3 at 2m', marker='.',s=2)
plt.scatter(Date, WS_ms_4, label='WS_4 at 5m', marker='.',s=2)
plt.scatter(Date, WS_ms_5, label='WS_5 at 10m', marker='.',s=2)
plt.legend(framealpha=1, frameon=True)
# plt.title('Info')
plt.ylabel('Wind (m/s)')
plt.xlabel('Time')
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='k', linestyle='--')
plt.xticks(rotation=25)
hours = md.HourLocator(interval=2)
dateFmt = md.DateFormatter('%d %b %H:%M')
ax1.set_xlim(Date[0], Date[len(Date)-1])
ax1.xaxis.set_major_formatter(dateFmt)
ax1.xaxis.set_major_locator(hours)
# xlocator = md.MinuteLocator(byminute=[0,15,30,45], interval = 1)
xlocator = md.HourLocator(interval=1)
ax1.xaxis.set_minor_locator(xlocator)
ax2 = ax1.twinx()
mn, mx = ax1.get_ylim()
ax2.set_ylim(mn * 3600 / 1000, mx * 3600 / 1000)
ax2.set_ylabel('Wind (km/h)')

####TEMPERATURE
###Heights: RTD_C_1: 1m; RTD_C_2: 2m; RTD_C_3: 4m; RTD_C_4:8m
ax1=plt.subplot(2, 1, 1)
#fig, ax1 = plt.subplots()
plt.scatter(Date, RTD_C_1, label='Temp_1 at 1m', marker='.',s=2)
plt.scatter(Date, RTD_C_2, label='Temp_2 at 2m', marker='.',s=2)
plt.scatter(Date, RTD_C_3, label='Temp_3 at 4m', marker='.',s=2)
plt.scatter(Date, RTD_C_4, label='Temp_4 at 8m', marker='.',s=2)
plt.legend(framealpha=1, frameon=True)
# plt.title('Info')
plt.ylabel('Temperature (ºC)')
plt.xlabel('Time')
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='k', linestyle='--')
plt.xticks(rotation=25)
hours = md.HourLocator(interval=2)
dateFmt = md.DateFormatter('%d %b %H:%M')
ax1.set_xlim(Date[0], Date[len(Date)-1])
ax1.xaxis.set_major_formatter(dateFmt)
ax1.xaxis.set_major_locator(hours)
# xlocator = md.MinuteLocator(byminute=[0,15,30,45], interval = 1)
xlocator = md.HourLocator(interval=1)
ax1.xaxis.set_minor_locator(xlocator)

####ASPIRATED SHIELDS
###Heights: Tach_43502_1: 8m; Tach_43502_2: 2m; Tach_43502_3: 1m; Tach_43502_4:4m
ax1=plt.subplot(2, 1, 2)
#fig, ax1 = plt.subplots()
plt.scatter(Date, Tach_43502_3, label='Tach at 1m', marker='.',s=2)
plt.scatter(Date, Tach_43502_2, label='Tach at 2m', marker='.',s=2)
plt.scatter(Date, Tach_43502_4, label='Tach at 4m', marker='.',s=2)
plt.scatter(Date, Tach_43502_1, label='Tach at 8m', marker='.',s=2)
plt.legend(framealpha=1, frameon=True)
# plt.title('Info')
plt.ylabel('(Revolutions/s)')
plt.xlabel('Time')
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='k', linestyle='--')
plt.xticks(rotation=25)
hours = md.HourLocator(interval=2)
ax1.set_xlim(Date[0], Date[len(Date)-1])
dateFmt = md.DateFormatter('%d %b %H:%M')
ax1.xaxis.set_major_formatter(dateFmt)
ax1.xaxis.set_major_locator(hours)
# xlocator = md.MinuteLocator(byminute=[0,15,30,45], interval = 1)
xlocator = md.HourLocator(interval=1)
ax1.xaxis.set_minor_locator(xlocator)

####RAIN
###Heights:
fig, ax1 = plt.subplots()
plt.scatter(Date, Rain_mm_Tot, marker='.',s=2)
# plt.title('Info')
plt.ylabel('Rain (mm)')
plt.xlabel('Time')
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='k', linestyle='--')
plt.xticks(rotation=25)
ax1.set_xlim(Date[0], Date[len(Date)-1])
hours = md.HourLocator(interval=2)
dateFmt = md.DateFormatter('%d %b %H:%M')
ax1.xaxis.set_major_formatter(dateFmt)
ax1.xaxis.set_major_locator(hours)
# ax1.yaxis.set_minor_locator()
# xlocator = md.MinuteLocator(byminute=[0,15,30,45], interval = 1)
xlocator = md.HourLocator(interval=1)
ax1.xaxis.set_minor_locator(xlocator)

####TEMPERATURE
###Heights: 0.5m
#fig, ax1 = plt.subplots()
ax1=plt.subplot(2, 1, 1)
plt.scatter(Date, AirTC, label='Temp. at 0,5 m', marker='.', s=2)
plt.scatter(Date, RH, label='RH. at 0,5 m', marker='.', s=2)
# plt.title('Info')
plt.ylabel('Temperature (ºC)')
plt.xlabel('Time')
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='k', linestyle='--')
plt.xticks(rotation=25)
ax1.set_xlim(Date[0], Date[len(Date)-1])
hours = md.HourLocator(interval=2)
dateFmt = md.DateFormatter('%d %b %H:%M')
ax1.xaxis.set_major_formatter(dateFmt)
ax1.xaxis.set_major_locator(hours)
# ax1.yaxis.set_minor_locator()
# xlocator = md.MinuteLocator(byminute=[0,15,30,45], interval = 1)
xlocator = md.HourLocator(interval=1)
ax1.xaxis.set_minor_locator(xlocator)
ax2 = ax1.twinx()
ax2.set_ylim(0, 100)
ax2.set_ylabel('RH (%)')

####Water vapour content
#fig, ax1 = plt.subplots()
ax1=plt.subplot(2, 1, 2)
plt.scatter(Date, VW_1, label='VW_1', marker='.',s=2)
plt.scatter(Date, VW_2, label='VW_2', marker='.',s=2)
plt.scatter(Date, VW_3, label='VW_3', marker='.',s=2)
plt.legend(framealpha=1, frameon=True)
# plt.title('Info')
plt.ylabel('Volumetric Water Content (fractional)')
plt.xlabel('Time')
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='k', linestyle='--')
plt.xticks(rotation=25)
ax1.set_xlim(Date[0], Date[len(Date)-1])
hours = md.HourLocator(interval=2)
dateFmt = md.DateFormatter('%d %b %H:%M')
ax1.xaxis.set_major_formatter(dateFmt)
ax1.xaxis.set_major_locator(hours)
# xlocator = md.MinuteLocator(byminute=[0,15,30,45], interval = 1)
xlocator = md.HourLocator(interval=1)
ax1.xaxis.set_minor_locator(xlocator)




####Radiometer
###Height: 1.5m
fig, ax1 = plt.subplots()
plt.scatter(Date, SR01Up, label='SR01Up', marker='.',s=2)
plt.scatter(Date, SR01Dn, label='SR01Dn', marker='.',s=2)
plt.scatter(Date, IR01DnCo, label='IR01DnCo', marker='.',s=2)
plt.scatter(Date, IR01UpCo, label='IR01UpCo', marker='.',s=2)
plt.legend(framealpha=1, frameon=True)
# plt.title('Info')
plt.ylabel('(W/m²)')
plt.xlabel('Time')
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='k', linestyle='--')
plt.xticks(rotation=25)
ax1.set_xlim(Date[0], Date[len(Date)-1])
hours = md.HourLocator(interval=2)
dateFmt = md.DateFormatter('%d %b %H:%M')
ax1.xaxis.set_major_formatter(dateFmt)
ax1.xaxis.set_major_locator(hours)
# xlocator = md.MinuteLocator(byminute=[0,15,30,45], interval = 1)
xlocator = md.HourLocator(interval=1)
ax1.xaxis.set_minor_locator(xlocator)


####BP_mmbar
fig, ax1 = plt.subplots()
plt.scatter(Date, BP_mbar, label='Pressure', marker='.',s=2)
plt.legend(framealpha=1, frameon=True)
# plt.title('Info')
plt.ylabel('Pressure(mbar)')
plt.xlabel('Time')
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='k', linestyle='--')
plt.xticks(rotation=25)
ax1.set_xlim(Date[0], Date[len(Date)-1])
hours = md.HourLocator(interval=2)
dateFmt = md.DateFormatter('%d %b %H:%M')
ax1.xaxis.set_major_formatter(dateFmt)
ax1.xaxis.set_major_locator(hours)
# xlocator = md.MinuteLocator(byminute=[0,15,30,45], interval = 1)
xlocator = md.HourLocator(interval=1)
ax1.xaxis.set_minor_locator(xlocator)
