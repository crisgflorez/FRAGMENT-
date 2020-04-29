#!/usr/bin/env python
##Program to read and plot the files from FIDAS (minute data)
import pandas as pd
import datetime
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
import numpy as np

###FIDAS 1_UP
fidas1_data = pd.read_csv('/esarchive/scratch/cgonzal6/FRAGMENT/DATA_MOROCCO/FIDAS1_UP/20190930/DUSTMONITOR_10075_2019_09.txt', sep='\t',header=0,parse_dates=[['date', 'time']])
fidas1_data.set_index('date_time', inplace=True)  # set column 'date' to index
fidas1_data = fidas1_data.reindex(pd.date_range(start=fidas1_data.index[0], end=fidas1_data.index[-1], freq='1Min'))
#fidas1_data=fidas1_data.reset_index()

###FIDAS 2_DOWN
fidas2_data = pd.read_csv('/esarchive/scratch/cgonzal6/FRAGMENT/DATA_MOROCCO/FIDAS2_DOWN/20190930/DUSTMONITOR_10076_2019_09.txt', sep='\t',header=0,parse_dates=[['date', 'time']])
fidas2_data.set_index('date_time', inplace=True)  # set column 'date' to index
fidas2_data = fidas2_data.reindex(pd.date_range(start=fidas2_data.index[0], end=fidas2_data.index[-1], freq='1Min'))
#fidas2_data=fidas2_data.reset_index()

fidas1_data=fidas1_data.loc['2019-09-06 00:00:00':'2019-09-06 23:59:00']
#Variables Fidas1_up & Fidas2_down
Date=fidas1_data.index
PM1_FIDAS1=fidas1_data['PM1']
PM1_FIDAS2=fidas2_data['PM1']

PM2_5_FIDAS1=fidas1_data['PM2.5']
PM2_5_FIDAS2=fidas2_data['PM2.5']

PM4_FIDAS1=fidas1_data['PM4']
PM4_FIDAS2=fidas2_data['PM4']

PM10_FIDAS1=fidas1_data['PM10']
PM10_FIDAS2=fidas2_data['PM10']

PMtot_FIDAS1=fidas1_data['PMtot']
PMtot_FIDAS2=fidas2_data['PMtot']

Cn_FIDAS1=fidas1_data['Cn']
Cn_FIDAS2=fidas2_data['Cn']

RH_FIDAS1=fidas1_data['rH']
RH_FIDAS2=fidas2_data['rH']

T_FIDAS1=fidas1_data['T']
T_FIDAS2=fidas2_data['T']

# ####PMtot
# ###Heights: Fidas1_up:3.47m  Fidas2_Down:1.83m (since 5/9/2019, before1.69m)
# #ax1=plt.subplot(2, 1, 1)
# fig, ax1 = plt.subplots()
# plt.scatter(Date, PMtot_FIDAS1, label='PMtot at 3.47m', marker='.',s=2)
# plt.scatter(Date, PMtot_FIDAS2, label='PMtot at 1.83m', marker='.',s=2)
# plt.legend(framealpha=1, frameon=True,fontsize=12)
# # plt.title('Info')
# plt.ylabel('PM (μg/m³)',fontsize=16)
# plt.rc('ytick', labelsize=13)
# plt.xlabel('Time')
# plt.grid(b=True, which='major', color='k', linestyle='-')
# plt.grid(b=True, which='minor', color='k', linestyle='--')
# plt.xticks(rotation=30)
# #hours = md.HourLocator(interval=24)
# hours = md.HourLocator(byhour=[0], interval = 1)
# dateFmt = md.DateFormatter('%d%b')
# ax1.set_xlim(Date[0], Date[len(Date)-1])
# ax1.xaxis.set_major_formatter(dateFmt)
# ax1.xaxis.set_major_locator(hours)
# # xlocator = md.MinuteLocator(byminute=[0,15,30,45], interval = 1)
# #xlocator = md.HourLocator(interval=1)
# xlocator = md.HourLocator(byhour=[12],interval=1)
# ax1.xaxis.set_minor_locator(xlocator)



####PMtot
###Heights: Fidas1_up:3.47m  Fidas2_Down:1.83m (since 5/9/2019, before1.69m)
#ax1=plt.subplot(2, 1, 1)
fig, ax1 = plt.subplots()
plt.scatter(Date, PM10_FIDAS1, label='PM10_txt', marker='.',s=2)
# plt.scatter(Date, PM4_FIDAS1, label='PM4', marker='.',s=2)
# plt.scatter(Date, PM2_5_FIDAS1, label='PM2.5', marker='.',s=2)
# plt.scatter(Date, PM1_FIDAS1, label='PM1', marker='.',s=2)
# plt.scatter(Date, PMtot_FIDAS1, label='PMtot', marker='.',s=2)
# plt.legend(framealpha=1, frameon=True,fontsize=12)
# plt.title('Info')
plt.ylabel('PM (μg/m³)',fontsize=16)
plt.rc('ytick', labelsize=13)
plt.xlabel('Time')
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='k', linestyle='--')
plt.xticks(rotation=30)
hours = md.HourLocator(interval=1)
#hours = md.HourLocator(byhour=[0], interval = 1)
dateFmt = md.DateFormatter('%d%b %H')
ax1.set_xlim(Date[0], Date[len(Date)-1])
ax1.xaxis.set_major_formatter(dateFmt)
ax1.xaxis.set_major_locator(hours)
# xlocator = md.MinuteLocator(byminute=[0,15,30,45], interval = 1)
#xlocator = md.HourLocator(interval=1)
xlocator = md.HourLocator(byhour=[12],interval=1)
ax1.xaxis.set_minor_locator(xlocator)