#!/usr/bin/env python
##Program to read and plot the files from dataloggers
import pandas as pd
import readTob1
import datetime 
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
import math 
import numpy as np 

#Our datalogger has as a reference to the timestamp 1/1/1990 instead of 1970
dt = datetime(1990,1,1) - datetime(1970,1,1)
#datalogger2= readTob1.read('CR1000XSeries_datalogger2_SonicData_CSAT3B_2019_07_10_16_35_21.dat')
path_dat2='/esarchive/scratch/cgonzal6/FRAGMENT/DATA_MOROCCO/DATALOGGER2/20190925/'
name=path_dat2+'SonicData_20190925_1100.dat'
name2=path_dat2+'MonitorData_20190925_1100.dat'
name3=path_dat2+'Taula_logger_20190925_1100os.dat'
datalogger2 = readTob1.read(name)
monitorData=readTob1.read(name2)
Taula_logger=readTob1.read(name3)

#list(datalogger2.columns)

#Create a column with the date in seconds (sum of SECONDS and NANOSECONDS columns)
datalogger2['Date'] = datalogger2['SECONDS']+(datalogger2['NANOSECONDS']/10**9)
monitorData['Date'] = monitorData['SECONDS']+(monitorData['NANOSECONDS']/10**9)
Taula_logger['Date'] = Taula_logger['SECONDS']+(Taula_logger['NANOSECONDS']/10**9)

#Create a column with horizontal wind
datalogger2['wind_horizontal_1']=np.sqrt(datalogger2['Ux_CSAT3B_1']**2+datalogger2['Uy_CSAT3B_1']**2)
datalogger2['wind_horizontal_2']=np.sqrt(datalogger2['Ux_CSAT3B_2']**2+datalogger2['Uy_CSAT3B_2']**2)


#change the name of the columns
#datalogger2.rename(columns={'SECONDS':'Date'},inplace=True)

#Convert date to date time object and add the 20 years of difference
datalogger2['Date'] = pd.to_datetime(datalogger2['Date'], unit='s')+dt
monitorData['Date'] = pd.to_datetime(monitorData['Date'], unit='s')+dt
Taula_logger['Date'] = pd.to_datetime(Taula_logger['Date'], unit='s')+dt

#Variables datalogger 2=SonicData
Date_sonic=datalogger2['Date']
###CSAT3B_1 1430 height:3m CPI connection 
Ux_CSAT3B_1=datalogger2['Ux_CSAT3B_1']
Uy_CSAT3B_1=datalogger2['Uy_CSAT3B_1']
Uz_CSAT3B_1=datalogger2['Uz_CSAT3B_1']
SonTemp_CSAT3B_1=datalogger2['SonTemp_CSAT3B_1']
Diag_CSAT3B_1=datalogger2['Diag_CSAT3B_1']
wind_horizontal_1=datalogger2['wind_horizontal_1']

###CSAT3B_2 1180 height:1m SDM connection 
Ux_CSAT3B_2=datalogger2['Ux_CSAT3B_2']
Uy_CSAT3B_2=datalogger2['Uy_CSAT3B_2']
Uz_CSAT3B_2=datalogger2['Uz_CSAT3B_2']
SonTemp_CSAT3B_2=datalogger2['SonTemp_CSAT3B_2']
Diag_CSAT3B_2=datalogger2['Diag_CSAT3B_2']
wind_horizontal_2=datalogger2['wind_horizontal_2']


#Variables Taula_logger
BattV_Avg=Taula_logger['BattV_Avg']
BattV_Min=Taula_logger['BattV_Min']
BattV_TMn=Taula_logger['BattV_TMn']
Logger_Temp_Avg=Taula_logger['Logger_Temp_Avg']
Logger_Temp_Max=Taula_logger['Logger_Temp_Max']
Logger_Temp_TMx=Taula_logger['Logger_Temp_TMx']
Date_Taula=Taula_logger['Date']


#Variables monitorData
BoardTemp_CSAT3B_1=monitorData['BoardTemp_CSAT3B_1']
BoardHumidity_CSAT3B_1=monitorData['BoardHumidity_CSAT3B_1']
InclinePitch_CSAT3B_1=monitorData['InclinePitch_CSAT3B_1']
InclineRoll_CSAT3B_1=monitorData['InclineRoll_CSAT3B_1']
BoardTemp_CSAT3B_2=monitorData['BoardTemp_CSAT3B_2']
BoardHumidity_CSAT3B_2=monitorData['BoardHumidity_CSAT3B_2']
InclinePitch_CSAT3B_2=monitorData['InclinePitch_CSAT3B_2']
InclineRoll_CSAT3B_2=monitorData['InclineRoll_CSAT3B_2']
Date_monitor=monitorData['Date']


#InclinePitch_CSAT3B_1
fig, ax1 = plt.subplots()
plt.plot(Date_monitor,InclinePitch_CSAT3B_1,label='CSAT3B_1')
plt.plot(Date_monitor,InclinePitch_CSAT3B_1,label='CSAT3B_2')
plt.legend(framealpha=1, frameon=True)
plt.ylabel('Inclinometer pitch (º)')
plt.xlabel('Time')
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='k', linestyle='--')
plt.xticks( rotation=25 )
hours = md.HourLocator(interval = 1)  
dateFmt = md.DateFormatter('%d %b %H:%M')
ax1.xaxis.set_major_formatter(dateFmt)
ax1.xaxis.set_major_locator(hours)
xlocator = md.MinuteLocator(byminute=[0,15,30,45], interval = 1)
ax1.xaxis.set_minor_locator(xlocator)
plt.savefig('plot_08092019_7-8.png')


####WIND PLOT
###Heights: WS_1:0,4m; WS_2:0,8m; WS_3:2m; WS_4:5m; WS_5:10m
fig, ax1 = plt.subplots()
plt.plot(Date_sonic,wind_horizontal_1,label='Hor.wind at 3m')
plt.plot(Date_sonic,wind_horizontal_2,label='Hor.wind at 1m')
plt.legend(framealpha=1, frameon=True)
#plt.title('Info')
plt.ylabel('Wind (m/s)')
plt.xlabel('Time')
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='k', linestyle='--')
plt.xticks( rotation=25 )
hours = md.HourLocator(interval = 1)  
dateFmt = md.DateFormatter('%d %b %H:%M')
ax1.xaxis.set_major_formatter(dateFmt)
ax1.xaxis.set_major_locator(hours)
xlocator = md.MinuteLocator(byminute=[0,15,30,45], interval = 1)
ax1.xaxis.set_minor_locator(xlocator)
ax2 = ax1.twinx()
mn, mx = ax1.get_ylim()
ax2.set_ylim(mn*3600/1000, mx*3600/1000)
ax2.set_ylabel('km/h')
plt.savefig('plot_10_11.png')




#plt.plot(Date,BattV)