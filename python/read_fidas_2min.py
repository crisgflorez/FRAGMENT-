#!/usr/bin/env python
##Program to read and plot the files from FIDAS (minute data)
import pandas as pd
import datetime
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.ticker import AutoMinorLocator

###FIDAS 2_DOWN
fidas2_data = pd.read_excel('/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/2min_data_fidas_down/PM_FidasDown.xlsx',header=4, skiprows=[5], parse_dates=[['date beginning','time beginning']])
data6sept = fidas2_data[2117:2837]
DATETIM = pd.date_range('2019-09-06 00:00:00', '2019-09-06 23:58:00', freq='2min')
data6sept['DATETIM'] = DATETIM
data6sept['RatioPM10PM2.5'] = data6sept['PM10_ambient - #11']/data6sept['PM2.5_ambient - #11']
data6sept['RatioPM2.5PM1'] = data6sept['PM2.5_ambient - #11']/data6sept['PM1_ambient - #11']
data6sept['RatioPMtotPM10'] = data6sept['PMtotal_ambient - #11']/data6sept['PM10_ambient - #11']
data6sept.set_index('DATETIM', inplace=True)  # set column 'date' to index
numpy.max(data6sept['PMtotal_ambient - #11'])

data6sept=data6sept.loc['2019-09-06 14:00:00':'2019-09-06 20:00:00']


datalogger1_8_12=datalogger1.loc['2019-09-06 19:00:00':'2019-09-06 23:00:00']
datalogger2_minute8_12 = datalogger1_8_12.resample('2min',label='left').mean()  ##1st interval for mean 00:00:00 to 00:00:59 (we assign at this mean the label 00:01:00) 2nd interval from 00:01:00 to 00:01:59 (label 00:02:00)
datalogger2_minute8_12 = datalogger2_minute8_12[:-1]


datalogger1=datalogger1.loc['2019-09-06 14:00:00':'2019-09-06 20:00:00']
datalogger2_minute = datalogger1.resample('2min',label='left').mean()  ##1st interval for mean 00:00:00 to 00:00:59 (we assign at this mean the label 00:01:00) 2nd interval from 00:01:00 to 00:01:59 (label 00:02:00)
datalogger2_minute = datalogger2_minute[:-1]

hours = md.HourLocator(interval=1)
dateFmt = md.DateFormatter('%H:%M')
xlocator = md.HourLocator(interval=1)

def plot_dataloggertemp_bat(datalogger1) :
    fig=plt.figure()
    ####PMvalues
    #fig, ax = plt.subplots()
    ax=plt.subplot(2, 1, 1)
    line1, =plt.plot(data6sept.index, data6sept['PMtotal_ambient - #11'], label='PMtotal', color='b')
    line2, =plt.plot(data6sept.index, data6sept['PM1_ambient - #11'], label='PM1', color='orange')
    line3, =plt.plot(data6sept.index, data6sept['PM2.5_ambient - #11'], label='PM2.5', color='g')
    line4, =plt.plot(data6sept.index, data6sept['PM4_ambient - #11'], label='PM4', color='r')
    line5, =plt.plot(data6sept.index, data6sept['PM10_ambient - #11'], label='PM10', color='grey')
    line6, =plt.plot(data6sept.index, data6sept['RatioPM10PM2.5']*1000, label='(PM10/PM2.5)*1000',linestyle=':', color='magenta')
    line7, =plt.plot(data6sept.index, data6sept['RatioPM2.5PM1']*1000, label='(PM2.5/PM1)*1000',linestyle=':',color='y')
    line8, =plt.plot(data6sept.index, data6sept['RatioPMtotPM10']*1000, label='(PMtot/PM10)*1000',linestyle=':', color='cyan')
    plt.ylabel('PM(µg/m³)', fontsize=13)
    # Create a legend for the first line.
    first_legend = plt.legend(handles=[line1,line2,line3,line4,line5], framealpha=1, frameon=True, fontsize=11, markerscale=1, loc=[0.01, 0.41])
    #plt.legend(framealpha=1, frameon=True, fontsize=14, markerscale=4)
    plt.xticks(rotation=30)
    plt.rc('ytick', labelsize=13)
    plt.rcParams['axes.autolimit_mode'] = 'round_numbers'
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.set_xlim(data6sept.index[0], data6sept.index[len(data6sept.index) - 1])
    ax.set_ylim(ymin=0,ymax=35000) #ymax=15000
    ax.tick_params(labelbottom=False)
    ax.xaxis.set_major_locator(hours)
    ax.xaxis.set_minor_locator(xlocator)

    # Add the legend manually to the current Axes.
    for line in first_legend.get_lines():
        line.set_linewidth(2.0)
    ax = plt.gca().add_artist(first_legend)
    # Create another legend for the second line.
    second_legend=plt.legend(handles=[line6,line7,line8], framealpha=1, frameon=True, fontsize=11, markerscale=1,loc=[0.435, 0.615]) #[0.235, 0.615]
    for line in second_legend.get_lines():
        line.set_linewidth(2.0)
    plt.tight_layout()


    ####DATALOGGER wind
    #fig, ax = plt.subplots()
    ax=plt.subplot(2, 1, 2)
    plt.plot(datalogger2_minute.index, datalogger2_minute['WS_ms_3'], label='WS_3 at 2m')
    plt.ylabel('Wind (m/s)',fontsize=13)
    plt.xlabel('Time (UTC)',fontsize=13)
    plt.rc('ytick', labelsize=12)
    plt.rcParams['axes.autolimit_mode'] = 'round_numbers'
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.margins(x=0)
    plt.xticks(rotation=35,fontsize=13)
    ax.set_xlim(datalogger2_minute.index[0], datalogger2_minute.index[len(datalogger2_minute.index) - 1])
    ax.xaxis.set_major_formatter(dateFmt)
    ax.xaxis.set_major_locator(hours)
    ax.xaxis.set_minor_locator(xlocator)
    ax2 = ax.twinx()
    mn, mx = ax.get_ylim()
    ax2.set_ylim(mn * 3600 / 1000, mx * 3600 / 1000)
    ax2.set_ylabel('Wind (km/h)',fontsize=13)
    plt.tight_layout()
    fig.set_size_inches(7, 6)
    plt.savefig("/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/haboobPM_wind.png",dpi=1000)
