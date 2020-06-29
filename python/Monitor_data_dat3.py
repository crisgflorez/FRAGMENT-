#!/usr/bin/env python
##Program to read and plot the files from dataloggers
import pandas as pd
import readTob1
import datetime
from datetime import datetime
from datetime import timedelta
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
import math
import numpy as np
from calendar import monthrange


# Whole campaign from 2/09/2019 18UTC to 1/10/2019 8UTC
#First we have to subtract 1h from the timestamp of files from 2nd Sept 2019 19h to 3rd Sept 2019 16:31h (local time) to convert to UTC
mes_study_s = 9  # 9=sept 10=oct s:start e:end
mes_study_e = 10
day_study_s = 1  #This means data should start be reading from 1st Sept. but later in the code there is a restriction to start from 2nd Sept at 18UTC
hour_study_s = 0
hour_study_e = 23

# Our datalogger has as a reference to the timestamp 1/1/1990 instead of 1970
dt = datetime(1990, 1, 1) - datetime(1970, 1, 1)  # This is to transform the timestamp of the binary file
datalogger2 = pd.DataFrame()  # To create an empty data frame

for k in range(mes_study_s, (mes_study_e + 1)):
    mes = "%02d" % (k)
    mes_int = int(mes)
    # end_day = 7

    if (mes_int == 10):  # For 1st field campaign in Morocco only data from 4th Sept to 1st Oct
        end_day = 1
    else:
        end_day = monthrange(2019, mes_int)[
            1]  # Monthrange returns weekday of first day of the month and number of days in month, for the specified year and month.
        # end_day = 5

    for i in range(day_study_s, (end_day + 1)):
        dia = "%02d" % (i)
        dia_int = int(dia)
        path_dia = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/DATALOGGER2/2019' + mes + dia
        if (dia_int < 2 and mes_int == 9) :  # For 1st field campaign in Morocco only data from 2nd Sept to 1st Oct
            continue

        print(path_dia)

        for j in range(hour_study_s, (hour_study_e + 1)):
            hora = "%02d" % (j)
            hora_int = int(hora)
            name = path_dia + '/MonitorData_2019' + mes + dia + '_' + hora + '00.dat'

            if (mes_int == 10 and dia_int == 1 and hora_int > 8):
                # Last file 1st Oct at 8UTC
                break
            elif (mes_int == 9 and dia_int == 2 and hora_int < 20) or (mes_int == 9 and dia_int == 3 and hora_int == 11) or (mes_int == 9 and dia_int == 4 and hora_int > 16)  or (mes_int == 9 and dia_int == 5 and hora_int < 9)  or (mes_int == 9 and dia_int == 5 and hora_int == 10) or (mes_int == 9 and dia_int == 6 and hora_int == 0) or (mes_int == 9 and dia_int == 7 and hora_int == 12) or (mes_int == 9 and dia_int == 7 and hora_int == 13) or (mes_int == 9 and dia_int == 7 and hora_int >14 and hora_int<20) or (mes_int == 9 and dia_int == 7 and hora_int == 21) or (mes_int == 9 and dia_int == 8) or (mes_int == 9 and dia_int == 9 and (hora_int < 11 or hora_int==12 or hora_int > 15)) or (mes_int == 9 and (dia_int == 10 or dia_int == 11)) or (mes_int == 9 and dia_int == 12 and (hora_int < 10 or hora_int == 11 or hora_int == 12 or hora_int == 13 or hora_int ==15 or hora_int ==17 or hora_int == 19)) or (mes_int == 9 and dia_int == 29 and hora_int == 10)  :
                # Start from 2nd Sept from 19 local time (18UTC)
                # skip file 3/9/2019 at 11h and files of 4/9/2019 from 17h
                continue

            elif (mes_int == 9 and dia_int == 3 and hora_int == 16):
                name2 = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/DATALOGGER2/20190903/MonitorData_20190903_1535.dat'
                data2_datalogger2 = readTob1.read(name2)
                data2_datalogger2 = data2_datalogger2[
                                    :-1]  # Remove last line of the file because if not there is a problem with date
                data_datalogger2 = readTob1.read(name)
                print(name)
                print(data_datalogger2.shape[0])
                print(name2)
                print(data2_datalogger2.shape[0])
                data_datalogger2 = data_datalogger2.append(data2_datalogger2)

            elif (mes_int == 9 and dia_int == 3 and hora_int == 17):
                name3 = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/DATALOGGER2/20190903/MonitorData_2019-09-03_11-36-32.4576.dat'
                print(name3)
                data_datalogger2 = readTob1.read(name3)
                print(data_datalogger2.shape[0])
                print(name)
                data3_datalogger2 = readTob1.read(name)
                print(data3_datalogger2.shape[0])
                data_datalogger2 = data_datalogger2.append(data3_datalogger2)

            elif (mes_int == 9 and dia_int == 4 and hora_int == 14):
                data_datalogger2 = readTob1.read(name)
                print(name)
                print(data_datalogger2.shape[0])
                before_sync = data_datalogger2.iloc[
                              0:654]  # data of 4th Sep from 13:00:00 UTC to 13:54:30 UTC before synchronization
                after_sync = data_datalogger2.iloc[
                             654:]  # data of 4th Sep from 13:54:05 UTC to 14:00:00 UTC after synchronization
                data_datalogger2 = before_sync

            elif (mes_int == 9 and dia_int == 4 and hora_int == 15):
                data_datalogger2 = after_sync
                data7_datalogger2 = readTob1.read(name)
                print(name)
                data_datalogger2 = data_datalogger2.append(data7_datalogger2)

            elif (mes_int == 9 and dia_int == 5 and hora_int == 9):
                name = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/DATALOGGER2/20190905/MonitorData_2019-09-05_09-39-47.9700.dat'
                print(name)
                data_datalogger2 = readTob1.read(name)
                print(data_datalogger2.shape[0])

            elif (mes_int == 9 and dia_int == 7 and hora_int == 14):
                print(name)
                data_datalogger2 = readTob1.read(name)
                data_datalogger2 = data_datalogger2.iloc[1778:]
                print(data_datalogger2.shape[0])

            elif (mes_int == 9 and dia_int == 7 and hora_int == 20):
                print(name)
                data_datalogger2 = readTob1.read(name)
                data_datalogger2 = data_datalogger2.iloc[3937:]
                print(data_datalogger2.shape[0])

            elif (mes_int == 9 and dia_int == 7 and hora_int == 22):
                print(name)
                data_datalogger2 = readTob1.read(name)
                data_datalogger2 = data_datalogger2.iloc[1016:]
                print(data_datalogger2.shape[0])

            elif (mes_int == 9 and dia_int == 7 and hora_int == 23):
                print(name)
                data_datalogger2 = readTob1.read(name)
                data_datalogger2 = data_datalogger2.iloc[381:]
                print(data_datalogger2.shape[0])

            elif (mes_int == 9 and dia_int == 9 and hora_int == 11):
                print(name)
                data_datalogger2 = readTob1.read(name)
                data_datalogger2 = data_datalogger2.iloc[5080:]
                print(data_datalogger2.shape[0])

            elif (mes_int == 9 and dia_int == 9 and hora_int == 13):
                print(name)
                data_datalogger2 = readTob1.read(name)
                data_datalogger2 = data_datalogger2.iloc[1016:]
                print(data_datalogger2.shape[0])

            elif (mes_int == 9 and dia_int == 9 and hora_int == 14):
                print(name)
                data_datalogger2 = readTob1.read(name)
                data_datalogger2 = data_datalogger2.iloc[381:]
                print(data_datalogger2.shape[0])

            elif (mes_int == 9 and dia_int == 9 and hora_int == 15):
                print(name)
                data_datalogger2 = readTob1.read(name)
                data_datalogger2 = data_datalogger2.iloc[381:]
                print(data_datalogger2.shape[0])

            elif (mes_int == 9 and dia_int == 12 and hora_int == 10):
                print(name)
                data_datalogger2 = readTob1.read(name)
                data_datalogger2 = data_datalogger2.iloc[5080:]
                print(data_datalogger2.shape[0])

            elif (mes_int == 9 and dia_int == 12 and hora_int == 14):
                print(name)
                data_datalogger2 = readTob1.read(name)
                data_datalogger2 = data_datalogger2.iloc[2413:]
                print(data_datalogger2.shape[0])

            elif (mes_int == 9 and dia_int == 12 and hora_int == 16):
                print(name)
                data_datalogger2 = readTob1.read(name)
                data_datalogger2 = data_datalogger2.iloc[1016:]
                print(data_datalogger2.shape[0])

            elif (mes_int == 9 and dia_int == 12 and hora_int == 18):
                print(name)
                data_datalogger2 = readTob1.read(name)
                data_datalogger2 = data_datalogger2.iloc[1143:]
                print(data_datalogger2.shape[0])

            elif (mes_int == 9 and dia_int == 25 and hora_int == 10):
                name4='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/DATALOGGER2/20190925/MonitorData_20190925_1003.dat'
                print(name4)
                data_datalogger2 = readTob1.read(name4)
                print(data_datalogger2.shape[0])

            elif (mes_int == 9 and dia_int == 29 and hora_int == 11):
                print(name)
                data_datalogger2 = readTob1.read(name)
                data_datalogger2 = data_datalogger2.iloc[127:]
                print(data_datalogger2.shape[0])

            else:
                data_datalogger2 = readTob1.read(name)
                print(name)

            data_datalogger2['Date'] = data_datalogger2['SECONDS'] + (data_datalogger2['NANOSECONDS'] / 10 ** 9)
            data_datalogger2['Date'] = pd.to_datetime((data_datalogger2['Date'] * 1000), unit='ms') + dt
            print(data_datalogger2.shape[0])
            data_datalogger2 = data_datalogger2.set_index('Date',
                                                          inplace=False)  # setting column 'date' as index column
            if (mes_int ==9 and dia_int < 11) or (mes_int == 9 and dia_int == 12 and hora_int <20):
                data_datalogger2 = data_datalogger2.reindex(pd.date_range(start=data_datalogger2.index[0], end=data_datalogger2.index[-1],freq='5S'))  # Filling the gaps with NaN
            else:
                data_datalogger2 = data_datalogger2.reindex(pd.date_range(start=data_datalogger2.index[0], end=data_datalogger2.index[-1],freq='15S'))  # Filling the gaps with NaN

            if (mes_int == 9 and dia_int == 2 and hora_int > 19) or (mes_int == 9 and dia_int == 3) or (
                    mes_int == 9 and dia_int == 4 and hora_int < 15):  # This is to adjust the data before 4th Sept 13:52:28 UTC and synchronize the timestamp with the compact
                # After this time compact and datalogger were synchronized automatically by an ethernet cable
                data_datalogger2.index = data_datalogger2.index - timedelta(seconds=30)

            if (mes_int == 9 and dia_int == 2) or (
                    mes_int == 9 and dia_int == 3 and hora_int < 17):  # Between 2nd Sept 20h and 3rd Sept 16:31h timestamp was in local time
                data_datalogger2.index = data_datalogger2.index.tz_localize('Africa/Casablanca')
                data_datalogger2.index = data_datalogger2.index.tz_convert('UTC')
            else:  # From 3rd Sept 17UTC all the files have the timestamp in UTC
                data_datalogger2.index = data_datalogger2.index.tz_localize('UTC')

            datalogger2 = datalogger2.append(data_datalogger2)


dat2=datalogger2.loc['2019-09-19 00:00:00':'2019-09-20 00:00:00']
#Our datalogger has as a reference to the timestamp 1/1/1990 instead of 1970
dt = datetime(1990,1,1) - datetime(1970,1,1)
#datalogger2= readTob1.read('CR1000XSeries_datalogger2_SonicData_CSAT3B_2019_07_10_16_35_21.dat')
path_dat2='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/DATALOGGER2/20190907/'
#name=path_dat2+'SonicData_20190929_1100.dat'
name2=path_dat2+'MonitorData_20190907_1100.dat'
#name3=path_dat2+"Taula_logger_20190902_2000.dat"
#name=path_dat2+'SonicData_2019-09-03_11-36-32.4545.dat'
data_datalogger2 = readTob1.read(name2)
data_datalogger2['Date'] = data_datalogger2['SECONDS'] + (data_datalogger2['NANOSECONDS'] / 10 ** 9)
data_datalogger2['Date'] = pd.to_datetime((data_datalogger2['Date'] * 1000), unit='ms') + dt
print(data_datalogger2.shape[0])
ids = data_datalogger2["Date"]

MonitorData_2019-09-05_09-39-47.9700.dat


def plot_boardtemp(datalogger1):
    fig, ax1 = plt.subplots()

    ###CSAT3B_1 1430 height:3m CPI connection
    plt.scatter(datalogger1.index, datalogger1['BoardTemp_CSAT3B_1'], label='Internal temp. CSAT3B at 3m', marker='.',s=2)
    ###CSAT3B_2 1180 height:1m SDM connection
    plt.scatter(datalogger1.index, datalogger1['BoardTemp_CSAT3B_2'], label='Internal temp. CSAT3B at 1m', marker='.',s=2)

    plt.ylabel('Temperature (ºC)',fontsize=16)
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax1.set_xlim(datalogger1.index[0], datalogger1.index[len(datalogger1.index) - 1])
    ax1.xaxis.set_major_formatter(dateFmt)
    ax1.xaxis.set_major_locator(hours)
    ax1.xaxis.set_minor_locator(xlocator)
    plt.tight_layout()
    fig.set_size_inches(16, 10)

def plot_boardhum(datalogger1):
    fig, ax1 = plt.subplots()

    ###CSAT3B_1 1430 height:3m CPI connection
    plt.scatter(datalogger1.index, datalogger1['BoardHumidity_CSAT3B_1'], label='Internal humidity CSAT3B at 3m', marker='.')
    ###CSAT3B_2 1180 height:1m SDM connection
    plt.scatter(datalogger1.index, datalogger1['BoardHumidity_CSAT3B_2'], label='Internal humidity CSAT3B at 1m', marker='.')

    plt.ylabel('Relative Humidity (%)',fontsize=16)
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax1.set_xlim(datalogger1.index[0], datalogger1.index[len(datalogger1.index) - 1])
    ax1.xaxis.set_major_formatter(dateFmt)
    ax1.xaxis.set_major_locator(hours)
    ax1.xaxis.set_minor_locator(xlocator)
    plt.tight_layout()
    fig.set_size_inches(16, 10)

def plot_inclination_roll(datalogger1):
    fig, ax1 = plt.subplots()

    ###CSAT3B_1 1430 height:3m CPI connection
    plt.scatter(datalogger1.index, datalogger1['InclineRoll_CSAT3B_1'], label='Inclination roll CSAT3B at 3m', marker='.')
    ###CSAT3B_2 1180 height:1m SDM connection
    plt.scatter(datalogger1.index, datalogger1['InclineRoll_CSAT3B_2'], label='Inclination roll CSAT3B at 1m', marker='.')

    plt.ylabel('Inclination roll',fontsize=16)
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax1.set_xlim(datalogger1.index[0], datalogger1.index[len(datalogger1.index) - 1])
    ax1.xaxis.set_major_formatter(dateFmt)
    ax1.xaxis.set_major_locator(hours)
    ax1.xaxis.set_minor_locator(xlocator)
    plt.tight_layout()
    fig.set_size_inches(16, 10)

def plot_inclination_pitch(datalogger1):
    fig, ax1 = plt.subplots()

    ###CSAT3B_1 1430 height:3m CPI connection
    plt.scatter(datalogger1.index, datalogger1['InclinePitch_CSAT3B_1'], label='Inclination pitch CSAT3B at 3m', marker='.')
    ###CSAT3B_2 1180 height:1m SDM connection
    plt.scatter(datalogger1.index, datalogger1['InclinePitch_CSAT3B_2'], label='Inclination pitch CSAT3B at 1m', marker='.')

    plt.ylabel('Inclination pitch',fontsize=16)
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax1.set_xlim(datalogger1.index[0], datalogger1.index[len(datalogger1.index) - 1])
    ax1.xaxis.set_major_formatter(dateFmt)
    ax1.xaxis.set_major_locator(hours)
    ax1.xaxis.set_minor_locator(xlocator)
    plt.tight_layout()
    fig.set_size_inches(16, 10)