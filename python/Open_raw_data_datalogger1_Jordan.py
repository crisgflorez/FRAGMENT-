#!/usr/bin/env python

import pandas as pd
import numpy as np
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
import struct
import os
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
from matplotlib.ticker import AutoMinorLocator
import numpy as np
import matplotlib.cm as cm


def load_Tabla_1_sec(mes_study_s,mes_study_e,day_study_s,end_day):
    #mes_study_s: start month of the campaign
    #mes_study_e: last month of the campaign
    #day_study_s: first day of the campaign
    #end_day: last day of the campaign
    # Our datalogger has as a reference to the timestamp 1/1/1990 instead of 1970
    dt = datetime(1990, 1, 1) - datetime(1970, 1, 1) #This is to transform the timestamp of the binary file
    datalogger1 = pd.DataFrame() #To create an empty data frame
    N_samples = []
    names_files = []


    for k in range(mes_study_s, (mes_study_e +1)):
        mes = "%02d" % (k)
        mes_int = int(mes)

        for i in range(day_study_s, (end_day+1)):
            dia = "%02d" % (i)
            dia_int = int(dia)
            path_dia = '/esarchive/scratch/cgonzal6/FRAGMENT_JORDAN/data_organized/original_files/datalogger1/2022' + mes + dia
            print(path_dia)
            if k==9 and i==4:
                hour_study_s = 15
            else:
                hour_study_s = 0
            if k==9 and i==21:
                hour_study_e=12
            else:
                hour_study_e = 23

            for j in range(hour_study_s, (hour_study_e + 1)):
                if k == 9 and i == 13 and j == 13:
                    continue
                if (i==5 and j>7) or (i==6 and j<14):
                    continue
                hora = "%02d" % (j)
                hora_int=int(hora)
                name = path_dia + '/Tabla_1_sec_2022' + mes + dia + '_' + hora + '00.dat'

                data_datalogger1 = readTob1.read(name)
                print(name)

                data_datalogger1.rename(columns={'SECONDS': 'Date'}, inplace=True) # change the name of the columns

                data_datalogger1['Date'] = pd.to_datetime(data_datalogger1['Date'], unit='s') + dt # Convert date to date time object and add the 20 years of difference
                print(data_datalogger1.shape[0])


                #Prueba para comprobrar dimensiones de cada fichero Tabla_1_sec_ desde 6sept al 18 sept
                N = data_datalogger1.shape[0]
                file = name
                N_samples.append(N)
                names_files.append(file)

                data_datalogger1 = data_datalogger1.set_index('Date', inplace=False)  # setting column 'date' as index column

                #files have the timestamp in UTC
                data_datalogger1.index = data_datalogger1.index.tz_localize('UTC')
                data_datalogger1 = data_datalogger1.reindex(pd.date_range(start=data_datalogger1.index[0], end=data_datalogger1.index[-1], freq='1s'))  # Filling the gaps with NaN
                datalogger1 = datalogger1.append(data_datalogger1)


    # I have completed the gaps in the hourly files with nans but I want also to fill with nans also the hourly gaps
    datalogger1 = datalogger1.reindex(pd.date_range(start=datalogger1.index[0], end=datalogger1.index[-1], freq='1s'))  #Filling the gaps with NaN
    n_samples = {'name': names_files, 'N_samples': N_samples}
    n_samples = pd.DataFrame(n_samples)
    return n_samples, datalogger1

n_samples, datalogger1 = load_Tabla_1_sec(mes_study_s=9,mes_study_e=9,day_study_s=4,end_day=20)


############## SELECT TYPE OF PLOT ################################
########################################################################################################
def type_plot(x):
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    if x == 1:
        hours = md.HourLocator(interval=2) #interval=2 means mark every two hours at 00min
        dateFmt = md.DateFormatter('%H:%M')
        xlocator = md.HourLocator(interval=1) #interval=1 means mark every hour

    if x == 2:
        hours = md.DayLocator(interval=2) #mark every day at 00min
        dateFmt = md.DateFormatter('%d%b')
        xlocator = md.HourLocator(byhour=[0]) #Limits the datetimes to those whose hours are equal to 12

    if x == 3:
        hours = md.MinuteLocator(interval=30)
        dateFmt = md.DateFormatter('%d%b %H:%M')
        xlocator = md.MinuteLocator(byminute=[0, 15, 30, 45], interval=1)

    if x == 4:
        hours = md.HourLocator(interval=2)
        dateFmt = md.DateFormatter('%d/%m %H:%M')
        xlocator = md.HourLocator(interval=4)


    return hours, dateFmt, xlocator
############################################################################################################


def plot_windsonic(datalogger1,x,path_folder, name_png):
    ####WINDSONICS
    ###Heights: WS_1:0,4m; WS_2:0,8m; WS_3:2m; WS_4:5m; WS_5:10m
    hours, dateFmt, xlocator = type_plot(x)
    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    plt.scatter(datalogger1.index, datalogger1['WS_ms_1'], label='WS_1 at 0.4m', marker='.',s=2)
    plt.scatter(datalogger1.index, datalogger1['WS_ms_2'], label='WS_2 at 0.8m', marker='.',s=2)
    plt.scatter(datalogger1.index, datalogger1['WS_ms_3'], label='WS_3 at 2m', marker='.',s=2)
    plt.scatter(datalogger1.index, datalogger1['WS_ms_4'], label='WS_4 at 5m', marker='.',s=2)
    plt.scatter(datalogger1.index, datalogger1['WS_ms_5'], label='WS_5 at 10m', marker='.',s=2)
    plt.ylim(0, 15) #the maximum is around 27m/s in Iceland and Morocco, in Jordan 15m/s
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('Wind (m/s)',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    #plt.xticks(rotation=30)
    ax3.set_xlim(datalogger1.index[0], datalogger1.index[len(datalogger1.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    ax2 = ax3.twinx()
    mn, mx = ax3.get_ylim()
    ax2.set_ylim(mn * 3600 / 1000, mx * 3600 / 1000)
    ax2.set_yticks(np.linspace(mn, mx * 3600 / 1000, 7))
    ax2.set_ylabel('Wind (km/h)',fontsize=16)
    plt.tight_layout()
    fig.set_size_inches(16, 10)
    plt.savefig(path_folder+name_png)


def plot_rain(datalogger1,x,path_folder, name_png):
    ####RAIN
    ###Height: 1m (middle) 1,10m (top)
    hours, dateFmt, xlocator = type_plot(x)
    fig, ax1 = plt.subplots()
    plt.plot(datalogger1.index, datalogger1['Rain_mm_Tot'])
    #plt.scatter(datalogger1.index, datalogger1['Rain_mm_Tot'], marker='.',s=2)
    plt.ylabel('Rain (mm)',fontsize=16)
    plt.rc('ytick', labelsize=13)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_ylim(min(datalogger1['Rain_mm_Tot']), max(datalogger1['Rain_mm_Tot']))
    plt.ylim(0,0.02)
    ax1.set_xlim(datalogger1.index[0], datalogger1.index[len(datalogger1.index)-1])
    ax1.xaxis.set_major_formatter(dateFmt)
    ax1.xaxis.set_major_locator(hours)
    ax1.xaxis.set_minor_locator(xlocator)
    plt.tight_layout()
    fig.set_size_inches(16, 10)
    plt.savefig(path_folder+name_png,dpi=150)

def plot_radiometer(datalogger1,x,path_folder, name_png):
    ####Radiometer
    ###Height: 1.5m
    hours, dateFmt, xlocator = type_plot(x)
    fig, ax1 = plt.subplots()
    plt.scatter(datalogger1.index, datalogger1['SR01Up'], label='SR01Up', marker='.',s=2)
    plt.scatter(datalogger1.index, datalogger1['SR01Dn'], label='SR01Dn', marker='.',s=2)
    plt.scatter(datalogger1.index, datalogger1['IR01DnCo'], label='IR01DnCo', marker='.',s=2)
    plt.scatter(datalogger1.index, datalogger1['IR01UpCo'], label='IR01UpCo', marker='.',s=2)
    plt.legend(framealpha=0.5, frameon=True, fontsize=12, markerscale=6)
    ax1.set_ylim(ymax=1300)  # ymax=15000
    plt.rc('ytick', labelsize=13)
    plt.ylim(-100,1100)
    plt.ylabel('(W/m²)',fontsize=16)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    #plt.xticks(rotation=30,fontsize=13)
    ax1.set_xlim(datalogger1.index[0], datalogger1.index[len(datalogger1.index)-1])
    ax1.xaxis.set_major_formatter(dateFmt)
    ax1.xaxis.set_major_locator(hours)
    ax1.xaxis.set_minor_locator(xlocator)
    plt.tight_layout()
    fig.set_size_inches(14, 6)
    plt.savefig(path_folder+name_png)
    return fig
    #fig.set_size_inches(9, 6)
    #plt.savefig("/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/radiometer_full(19nov).png", dpi=900)


def plot_NRO1TK(datalogger1,x,path_folder, name_png):
    ####Radiometer NR01TK
    ###Height: 1.5m
    hours, dateFmt, xlocator = type_plot(x)
    fig, ax1 = plt.subplots()
    plt.scatter(datalogger1.index, datalogger1['NR01TK'], label='NR01TK', marker='.',s=2)
    plt.legend(framealpha=0.5, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    plt.ylabel('Temperature (K)',fontsize=16)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30,fontsize=13)
    ax1.set_ylim(260,350)
    ax1.set_xlim(datalogger1.index[0], datalogger1.index[len(datalogger1.index)-1])
    ax1.xaxis.set_major_formatter(dateFmt)
    ax1.xaxis.set_major_locator(hours)
    ax1.xaxis.set_minor_locator(xlocator)
    plt.tight_layout()
    fig.set_size_inches(14, 6)
    plt.savefig(path_folder+name_png)
    return fig
    #plt.savefig("/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/radiometerTK_full(19nov).png")


def plot_temp_rh_wv(datalogger1,x,path_folder, name_png) :
    ####TEMPERATURE and RELATIVE HUMIDITY
    ###Heights: 0.5m
    hours, dateFmt, xlocator = type_plot(x)
    fig = plt.figure(figsize=(14,6)) #Create a figure object
    ax1=plt.subplot(2, 1, 1) #Create an axes object in the figure
    ax2 = ax1.twinx()
    ax2.set_ylabel('RH (%)',fontsize=13)
    ax2.set_yticks(np.linspace(5,90,10))
    ax2.set_ylim(5, 90)
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    lns2=ax2.plot(datalogger1.index, datalogger1['RH'],'.', color='orange', markersize=2, label='RH. at 0,5 m')
    lns1=ax1.plot(datalogger1.index, datalogger1['AirTC'],'.b', markersize=2, label='Temp. at 0,5 m')
    ax1.set_xlim(datalogger1.index[0], datalogger1.index[len(datalogger1.index) - 1])
    ax1.xaxis.set_major_formatter(dateFmt)
    ax1.xaxis.set_major_locator(hours)
    ax1.xaxis.set_minor_locator(xlocator)
    plt.xticks(rotation=30,fontsize=13)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.rc('ytick', labelsize=13)
    ax1.set_ylabel('Temperature (ºC)',fontsize=13)
    ax1.set_yticks(np.linspace(15,55,5))
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_ylim(15, 55)
    ax1.tick_params(labelbottom=False)

    lns=lns1+lns2
    labs=[l.get_label() for l in lns]
    ax1.legend(lns,labs,loc='upper right',fontsize=12, markerscale=4) #Legend

    ####Water vapour content
    #fig, ax1 = plt.subplots()
    ax3=plt.subplot(2, 1, 2)
    plt.scatter(datalogger1.index, datalogger1['VW_1'], label='VW_1', marker='.',s=2)
    plt.scatter(datalogger1.index, datalogger1['VW_2'], label='VW_2', marker='.',s=2)
    plt.scatter(datalogger1.index, datalogger1['VW_3'], label='VW_3', marker='.',s=2)
    plt.legend(framealpha=0.5, frameon=True,fontsize=12,markerscale=4)
    plt.rc('ytick', labelsize=13)
    plt.ylabel('VWC (fractional)',fontsize=13) #Volumetric Water Content
    plt.ylim(0,0.1)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    #plt.xticks(rotation=30,fontsize=13)
    ax3.set_xlim(datalogger1.index[0], datalogger1.index[len(datalogger1.index) - 1])
    ax3.xaxis.set_major_formatter(dateFmt)
    ax3.xaxis.set_major_locator(hours)
    ax3.xaxis.set_minor_locator(xlocator)
    #ax3.set_ylim(ymax=0.27)

    plt.tight_layout()
    fig.set_size_inches(14, 6)
    plt.savefig(path_folder+name_png)
    #fig.savefig("/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/RH_temp_VCW_fullperiod.png", dpi=900)
    return fig



def plot_pressure(datalogger1,x,path_folder, name_png):
    ####BP_mmbar inside datalogger1
    hours, dateFmt, xlocator = type_plot(x)
    fig, ax1 = plt.subplots()
    plt.scatter(datalogger1.index, datalogger1['BP_mbar'], label='Pressure', marker='.',s=2)
    plt.rc('ytick', labelsize=13)
    plt.ylabel('Pressure(mbar)',fontsize=16)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    plt.ylim(915,930)
    #plt.xticks(rotation=30)
    ax1.set_xlim(datalogger1.index[0], datalogger1.index[len(datalogger1.index) - 1])
    ax1.xaxis.set_major_formatter(dateFmt)
    ax1.xaxis.set_major_locator(hours)
    ax1.xaxis.set_minor_locator(xlocator)
    plt.tight_layout()
    fig.set_size_inches(16, 10)
    plt.savefig(path_folder+name_png)


def plot_dataloggertemp_bat(datalogger1, x, path_folder, name_png):
    hours, dateFmt, xlocator = type_plot(x)
    ####DATALOGGER BATTERY
    # fig, ax = plt.subplots()
    fig = plt.figure()
    ax = plt.subplot(3, 1, 1)
    plt.scatter(datalogger1.index, datalogger1['BattV'], marker='.', s=1)
    plt.ylabel('Logger Battery (V)', fontsize=10)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='k', linestyle='--')
    plt.xticks(rotation=30)
    plt.rc('ytick', labelsize=13)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.set_xlim(datalogger1.index[0], datalogger1.index[len(datalogger1.index) - 1])
    ax.tick_params(labelbottom=False)
    ax.xaxis.set_major_locator(hours)
    ax.xaxis.set_minor_locator(xlocator)

    ####BATTERY VOLTAGE AT ANALOG SENSOR
    # fig, ax = plt.subplots()
    ax = plt.subplot(3, 1, 2)
    plt.scatter(datalogger1.index, datalogger1['CDM1BattV'], marker='.', color='red', s=4)
    plt.ylabel('Battery analog sensor (V)', fontsize=10)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='k', linestyle='--')
    plt.xticks(rotation=30)
    plt.rc('ytick', labelsize=13)
    plt.ylim(10, 20)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    # plt.xticks(rotation=30)
    ax.set_xlim(datalogger1.index[0], datalogger1.index[len(datalogger1.index) - 1])
    ax.xaxis.set_major_formatter(dateFmt)
    ax.xaxis.set_major_locator(hours)
    ax.xaxis.set_minor_locator(xlocator)

    ####DATALOGGER TEMPERATURE
    # fig, ax = plt.subplots()
    ax = plt.subplot(3, 1, 3)
    plt.scatter(datalogger1.index, datalogger1['Logger_Temp'], marker='.', s=1)
    plt.ylabel('Logger Temp (ºC)', fontsize=10)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='k', linestyle='--')
    #plt.xticks(rotation=30)
    plt.ylim(0, 50)
    plt.rc('ytick', labelsize=13)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    # plt.xticks(rotation=30)
    ax.set_xlim(datalogger1.index[0], datalogger1.index[len(datalogger1.index) - 1])
    ax.xaxis.set_major_formatter(dateFmt)
    ax.xaxis.set_major_locator(hours)
    ax.xaxis.set_minor_locator(xlocator)
    plt.savefig(path_folder + name_png, dpi=900)


def plot_temp_asp(datalogger1,x,path_folder, name_png):
    ####TEMPERATURE
    ###Heights: RTD_C_1: 1m; RTD_C_2: 2m; RTD_C_3: 4m; RTD_C_4:8m
    hours, dateFmt, xlocator = type_plot(x)
    fig=plt.figure()
    ax1=plt.subplot(2, 1, 1)
    plt.scatter(datalogger1.index, datalogger1['RTD_C_1'], label='Temp_1 at 1m', marker='.',s=2)
    plt.scatter(datalogger1.index, datalogger1['RTD_C_2'], label='Temp_2 at 2m', marker='.',s=2)
    plt.scatter(datalogger1.index, datalogger1['RTD_C_3'], label='Temp_3 at 4m', marker='.',s=2)
    plt.scatter(datalogger1.index, datalogger1['RTD_C_4'], label='Temp_4 at 8m', marker='.',s=2)
    plt.ylabel('Temperature (ºC)',fontsize=16)
    plt.legend(framealpha=0.5, frameon=True, fontsize=12, markerscale=4, ncol=4)
    plt.rc('ytick', labelsize=13)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.ylim(15, 45)
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xlim(datalogger1.index[0], datalogger1.index[len(datalogger1.index) - 1])
    ax1.tick_params(labelbottom=False)
    ax1.xaxis.set_major_locator(hours)
    ax1.xaxis.set_minor_locator(xlocator)
    plt.tight_layout()

    ####ASPIRATED SHIELDS
    ###Heights: Tach_43502_1: 8m; Tach_43502_2: 2m; Tach_43502_3: 1m; Tach_43502_4:4m
    ax2=plt.subplot(2, 1, 2)
    plt.scatter(datalogger1.index, datalogger1['Tach_43502_3'], label='Tach at 1m', marker='.',s=2)
    plt.scatter(datalogger1.index, datalogger1['Tach_43502_2'], label='Tach at 2m', marker='.',s=2)
    plt.scatter(datalogger1.index, datalogger1['Tach_43502_4'], label='Tach at 4m', marker='.',s=2)
    plt.scatter(datalogger1.index, datalogger1['Tach_43502_1'], label='Tach at 8m', marker='.',s=2)
    plt.legend(framealpha=0.5, frameon=True,fontsize=12,markerscale=4,ncol=4)
    plt.ylabel('(Revolutions/min)',fontsize=16)
    plt.rc('ytick', labelsize=13)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    #plt.xticks(rotation=30)
    ax2.set_xlim(datalogger1.index[0], datalogger1.index[len(datalogger1.index) - 1])
    ax2.xaxis.set_major_formatter(dateFmt)
    ax2.xaxis.set_major_locator(hours)
    ax2.xaxis.set_minor_locator(xlocator)
    fig.set_size_inches(15, 10)
    plt.tight_layout()
    plt.savefig(path_folder+name_png)
    return fig


#We make plots of the timeseries
path_folder = '/home/Earth/cgonzal6/Documents/Cristina/jordan/Graphs/'
plot_windsonic(datalogger1,2,path_folder, "windsonic_4_20sep.jpg")
plot_temp_asp(datalogger1,2,path_folder,"temp_asp_4_20sep.jpg")
plot_temp_rh_wv(datalogger1,2,path_folder,"temp_rh_wv_4_20sep.jpg")
plot_rain(datalogger1,2,path_folder,"rain_4_20sep.jpg")
plot_pressure(datalogger1,2,path_folder,"pressure_4_20sep.jpg")
plot_dataloggertemp_bat(datalogger1,2,path_folder,"datalogger_temp_4_20sep.jpg")
plot_radiometer(datalogger1,2,path_folder,"radiometer_4_20sep.jpg")
plot_NRO1TK(datalogger1,2,path_folder,"NR01TK_4_20sep.jpg")
