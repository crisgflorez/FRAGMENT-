###Plot all the data from 1st datalogger for the first field campaign in Morocco
import pandas as pd
import datetime
from datetime import datetime

import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
from matplotlib.ticker import AutoMinorLocator
import numpy as np
import matplotlib.cm as cm
from mywindrose import WindroseAxes
from mywindrose import WindAxes

########################################################################################################
# daily plot x==1; monthly plot x==2; hourly plot x==3
x = 2

# Select observations between two datetimes
#datalogger8=datalogger1.loc['2019-09-08 00:00:00':'2019-09-09 00:00:00']
if x == 1:
    hours = md.HourLocator(interval=2) #interval=2 means mark every two hours at 00min
    dateFmt = md.DateFormatter('%d%b %H:%M')
    xlocator = md.HourLocator(interval=1) #interval=1 means mark every hour

if x == 2:
    hours = md.DayLocator(interval=1) #mark every day at 00min
    dateFmt = md.DateFormatter('%d%b')
    xlocator = md.HourLocator(byhour=[12]) #Limits the datetimes to those whose hours are equal to 12

if x == 3:
    hours = md.MinuteLocator(interval=30)
    dateFmt = md.DateFormatter('%d%b %H:%M')
    xlocator = md.MinuteLocator(byminute=[0, 15, 30, 45], interval=1)
############################################################################################################



def plot_windsonic(datalogger1):
    ####WINDSONICS
    ###Heights: WS_1:0,4m; WS_2:0,8m; WS_3:2m; WS_4:5m; WS_5:10m
    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    plt.scatter(datalogger1.index, datalogger1['WS_ms_1'], label='WS_1 at 0.4m', marker='.',s=2)
    plt.scatter(datalogger1.index, datalogger1['WS_ms_2'], label='WS_2 at 0.8m', marker='.',s=2)
    plt.scatter(datalogger1.index, datalogger1['WS_ms_3'], label='WS_3 at 2m', marker='.',s=2)
    plt.scatter(datalogger1.index, datalogger1['WS_ms_4'], label='WS_4 at 5m', marker='.',s=2)
    plt.scatter(datalogger1.index, datalogger1['WS_ms_5'], label='WS_5 at 10m', marker='.',s=2)
    plt.ylim(0, 30) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('Wind (m/s)',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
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
    plt.savefig("/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/windsonic_full(19nov).png")


def plot_windsonic_wd(datalogger1):
    ####WINDSONICS
    ###Heights: WS_1:0,4m; WS_2:0,8m; WS_3:2m; WS_4:5m; WS_5:10m
    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    #sc=plt.scatter(datalogger1.index, datalogger1['WindDir_1'], c=datalogger1['WS_ms_1'], cmap='jet', label='WD_1 at 0.4m', marker='.',s=2)
    #sc=plt.scatter(datalogger1.index, datalogger1['WindDir_2'], c=datalogger1['WS_ms_2'], cmap='jet', label='WD_2 at 0.8m', marker='.',s=2)
    #sc=plt.scatter(datalogger1.index, datalogger1['WindDir_3'], c=datalogger1['WS_ms_3'], cmap='jet', label='WD_1 at 2m', marker='.',s=2)
    #sc=plt.scatter(datalogger1.index, datalogger1['WindDir_4'], c=datalogger1['WS_ms_4'], cmap='jet', label='WD_1 at 5m', marker='.',s=2)
    sc=plt.scatter(datalogger1.index, datalogger1['WindDir_5'], c=datalogger1['WS_ms_5'], cmap='jet', label='WD_1 at 10m', marker='.',s=2)
    plt.colorbar(sc)
    #plt.scatter(datalogger1.index, datalogger1['WindDir_2'], label='WD_2 at 0.8m', marker='.',s=2)
    #plt.scatter(datalogger1.index, datalogger1['WindDir_3'], label='WD_3 at 2m', marker='.',s=2)
    #plt.scatter(datalogger1.index, datalogger1['WindDir_4'], label='WD_4 at 5m', marker='.',s=2)
    #plt.scatter(datalogger1.index, datalogger1['WindDir_5'], label='WD_5 at 10m', marker='.',s=2)
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('Wind direction (º)',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(datalogger1.index[0], datalogger1.index[len(datalogger1.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    plt.tight_layout()
    fig.set_size_inches(16, 10)
    plt.savefig("/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/windsonic_full(19nov).png")


def plot_windrose_hist(datalogger1):

    ax = WindroseAxes.from_ax(rmax=15) #This is for creating the axis of the wind rose rmax is the maximum frequency to represent in the windrose
    ax.bar(datalogger1['WindDir_1'], datalogger1['WS_ms_1'],cmap=cm.OrRd, bins = np.array([0, 2, 4, 6, 8, 10, 12, 14, 16]),nsector=16,normed=True, opening=0.9, edgecolor='white') #This is to add the data to the axis
    #cmap is the colors to use in the wind rose. By default uses cm.OrRd
    #bins number of intervals of wind speed or vector with the intervals
    #nsector number of triangles in the wind rose
    #opening is the separation between the triangles 1 means without separation
    #normed= TRUE means displayed in percent
    ax.set_legend()
    #ax.box(datalogger1['WindDir_1'], datalogger1['WS_ms_1'], bins = np.array([0, 2, 4, 6, 8, 10, 12, 14, 16]))
    #ax.contourf(datalogger1['WindDir_1'], datalogger1['WS_ms_1'],cmap=cm.OrRd, bins = np.array([0, 2, 4, 6, 8, 10, 12, 14, 16]), normed=True)

    #Now we plot the histogram (frequency of each wind direction, for all wind speeds)
    table = ax._info['table'] #Resulting table from ax.bar each line represents a wind speed class and each column a wind direction class
    wd_freq = np.sum(table, axis=0)
    direction = ax._info['dir'] #List of wind directions used to compute the distribution by wind direction sector
    wind_sp= ax._info['bins'] #list of bins (limits) used for wind speeds

    fig1 = plt.figure()  # create a figure object
    ax2 = fig1.add_subplot(1, 1, 1)
    ax2.bar(np.arange(16), wd_freq, align='center', zorder=6)
    #ax2.yaxis.grid(color='gray',linestyle='dashed')
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.grid(b=True, which='major', color='k', linestyle='-',zorder=1)
    ax2.grid(b=True, which='minor', color='grey', linestyle='--', zorder=1)
    #ax2.grid(zorder=0)
    xlabels = ('N', '', 'NE', '', 'E', '', 'SE', '', 'S', '', 'SO', '', 'O', '', 'NO', '')
    xticks = np.arange(16)
    ax2.set_xticks(xticks)
    ax2.set_xticklabels(xlabels)


def plot_windrose_daily_subplot(datalogger1):
    nrows=6
    ncols=5
    fig = plt.figure()
    ndays=30
    i=0
    for idx, day in datalogger1.groupby(datalogger1.index.date):
        i=1+i
        ax1 = fig.add_subplot(nrows,ncols,i, projection='windrose')
        ax1.bar(day['WindDir_1'], day['WS_ms_1'], cmap=cm.OrRd,
               bins=np.array([0, 2, 4, 6, 8, 10, 12, 14, 16]), nsector=16, normed=True, opening=0.9,
               edgecolor='white')  # This is to add the data to the axis
    ax1.set_legend(bbox_to_anchor=(1.2 , -0.8))



def plot_windrose_hourly_subplot(datalogger6):
    nrows=6
    ncols=4
    fig = plt.figure()
    fig.suptitle('Wind 6/09/2019', fontsize=16)
    nhours=24
    i=0
    for idx, hora in datalogger6.groupby(datalogger6.index.hour):
        i=1+i
        if (i == 12):
            ax1 = fig.add_subplot(nrows, ncols, i, projection='windrose')
            ax1.bar(hora['WindDir_1'], hora['WS_ms_1'], cmap=cm.OrRd,
                    bins=np.array([0, 2, 4, 6, 8, 10, 12, 14, 16]), nsector=16, normed=True, opening=0.9,
                    edgecolor='white')  # This is to add the data to the axis
            ax1.set_legend(bbox_to_anchor=(2, -0.8))

        else:
            ax1 = fig.add_subplot(nrows,ncols,i, projection='windrose')
            ax1.bar(hora['WindDir_1'], hora['WS_ms_1'], cmap=cm.OrRd,
                   bins=np.array([0, 2, 4, 6, 8, 10, 12, 14, 16]), nsector=16, normed=True, opening=0.9,
                   edgecolor='white')  # This is to add the data to the axis






def plot_rain(datalogger1):
    ####RAIN
    ###Height: 1m (middle) 1,10m (top)
    fig, ax1 = plt.subplots()
    plt.scatter(datalogger1.index, datalogger1['Rain_mm_Tot'], marker='.',s=2)
    plt.ylabel('Rain (mm)',fontsize=16)
    plt.rc('ytick', labelsize=13)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_ylim(min(datalogger1['Rain_mm_Tot']), max(datalogger1['Rain_mm_Tot']))
    plt.xticks(rotation=30)
    ax1.set_xlim(datalogger1.index[0], datalogger1.index[len(datalogger1.index)-1])
    ax1.xaxis.set_major_formatter(dateFmt)
    ax1.xaxis.set_major_locator(hours)
    ax1.xaxis.set_minor_locator(xlocator)
    plt.tight_layout()
    fig.set_size_inches(16, 10)
    plt.savefig("/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/rain_full(19nov).png",dpi=150)

def plot_radiometer(datalogger1):
    ####Radiometer
    ###Height: 1.5m
    fig, ax1 = plt.subplots()
    plt.scatter(datalogger1.index, datalogger1['SR01Up'], label='SR01Up', marker='.',s=2)
    plt.scatter(datalogger1.index, datalogger1['SR01Dn'], label='SR01Dn', marker='.',s=2)
    plt.scatter(datalogger1.index, datalogger1['IR01DnCo'], label='IR01DnCo', marker='.',s=2)
    plt.scatter(datalogger1.index, datalogger1['IR01UpCo'], label='IR01UpCo', marker='.',s=2)
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=6)
    ax1.set_ylim(ymax=1300)  # ymax=15000
    plt.rc('ytick', labelsize=13)
    plt.ylabel('(W/m²)',fontsize=16)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30,fontsize=13)
    ax1.set_xlim(datalogger1.index[0], datalogger1.index[len(datalogger1.index)-1])
    ax1.xaxis.set_major_formatter(dateFmt)
    ax1.xaxis.set_major_locator(hours)
    ax1.xaxis.set_minor_locator(xlocator)
    plt.tight_layout()
    fig.set_size_inches(14, 6)
    return fig
    #fig.set_size_inches(9, 6)
    #plt.savefig("/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/radiometer_full(19nov).png", dpi=900)


def plot_NRO1TK(datalogger1):
    ####Radiometer NR01TK
    ###Height: 1.5m
    fig, ax1 = plt.subplots()
    plt.scatter(datalogger1.index, datalogger1['NR01TK'], label='NR01TK', marker='.',s=2)
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    plt.ylabel('Temperature (K)',fontsize=16)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30,fontsize=13)
    ax1.set_ylim(ymax=320)
    ax1.set_xlim(datalogger1.index[0], datalogger1.index[len(datalogger1.index)-1])
    ax1.xaxis.set_major_formatter(dateFmt)
    ax1.xaxis.set_major_locator(hours)
    ax1.xaxis.set_minor_locator(xlocator)
    plt.tight_layout()
    fig.set_size_inches(14, 6)
    return fig
    #plt.savefig("/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/radiometerTK_full(19nov).png")


def plot_temp_rh_wv(datalogger1) :
    ####TEMPERATURE and RELATIVE HUMIDITY
    ###Heights: 0.5m
    fig = plt.figure(figsize=(14,6)) #Create a figure object
    ax1=plt.subplot(2, 1, 1) #Create an axes object in the figure
    ax2 = ax1.twinx()
    ax2.set_ylabel('RH (%)',fontsize=13)
    ax2.set_yticks(np.linspace(5,85,9))
    ax2.set_ylim(5, 85)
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
    ax1.set_yticks(np.linspace(15,55,9))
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
    plt.legend(framealpha=1, frameon=True,fontsize=12,markerscale=4)
    plt.rc('ytick', labelsize=13)
    plt.ylabel('VWC (fractional)',fontsize=13) #Volumetric Water Content
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30,fontsize=13)
    ax3.set_xlim(datalogger1.index[0], datalogger1.index[len(datalogger1.index) - 1])
    ax3.xaxis.set_major_formatter(dateFmt)
    ax3.xaxis.set_major_locator(hours)
    ax3.xaxis.set_minor_locator(xlocator)
    ax3.set_ylim(ymax=0.27)

    plt.tight_layout()
    fig.set_size_inches(14, 6)
    #fig.savefig("/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/RH_temp_VCW_fullperiod.png", dpi=900)
    return fig



def plot_pressure(datalogger1) :
    ####BP_mmbar inside datalogger1
    fig, ax1 = plt.subplots()
    plt.scatter(datalogger1.index, datalogger1['BP_mbar'], label='Pressure', marker='.',s=2)
    plt.rc('ytick', labelsize=13)
    plt.ylabel('Pressure(mbar)',fontsize=16)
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
    plt.savefig("/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/pressure_full(19nov).png", dpi=150)

def plot_dataloggertemp_bat(datalogger1) :
    plt.figure()
    ####DATALOGGER BATTERY
    #fig, ax = plt.subplots()
    ax=plt.subplot(2, 1, 1)
    plt.scatter(datalogger1.index, datalogger1['BattV'],marker='.',s=1)
    plt.ylabel('Logger Battery (V)',fontsize=16)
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
    plt.tight_layout()

    ####BATTERY VOLTAGE AT ANALOG SENSOR
    #fig, ax = plt.subplots()
    ax=plt.subplot(2, 1, 2)
    plt.scatter(datalogger1.index, datalogger1['CDM1BattV'],marker='.',color='red',s=4)
    plt.ylabel('Battery analog sensor (V)',fontsize=16)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='k', linestyle='--')
    plt.xticks(rotation=30)
    plt.rc('ytick', labelsize=13)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax.set_xlim(datalogger1.index[0], datalogger1.index[len(datalogger1.index) - 1])
    ax.xaxis.set_major_formatter(dateFmt)
    ax.xaxis.set_major_locator(hours)
    ax.xaxis.set_minor_locator(xlocator)
    plt.tight_layout()

    ####DATALOGGER TEMPERATURE
    #fig, ax = plt.subplots()
    ax=plt.subplot(2, 1, 2)
    plt.scatter(datalogger1.index, datalogger1['Logger_Temp'],marker='.',s=1)
    plt.ylabel('Logger Temp (ºC)',fontsize=16)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='k', linestyle='--')
    plt.xticks(rotation=30)
    plt.rc('ytick', labelsize=13)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax.set_xlim(datalogger1.index[0], datalogger1.index[len(datalogger1.index) - 1])
    ax.xaxis.set_major_formatter(dateFmt)
    ax.xaxis.set_major_locator(hours)
    ax.xaxis.set_minor_locator(xlocator)
    plt.tight_layout()

    plt.savefig("/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/battery_full(19nov).png")

def plot_temp_asp(datalogger1) :
    ####TEMPERATURE
    ###Heights: RTD_C_1: 1m; RTD_C_2: 2m; RTD_C_3: 4m; RTD_C_4:8m
    fig=plt.figure()
    ax1=plt.subplot(2, 1, 1)
    plt.scatter(datalogger1.index, datalogger1['RTD_C_1'], label='Temp_1 at 1m', marker='.',s=2)
    plt.scatter(datalogger1.index, datalogger1['RTD_C_2'], label='Temp_2 at 2m', marker='.',s=2)
    plt.scatter(datalogger1.index, datalogger1['RTD_C_3'], label='Temp_3 at 4m', marker='.',s=2)
    plt.scatter(datalogger1.index, datalogger1['RTD_C_4'], label='Temp_4 at 8m', marker='.',s=2)
    plt.ylabel('Temperature (ºC)',fontsize=16)
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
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
    plt.legend(framealpha=1, frameon=True,fontsize=12,markerscale=4)
    plt.ylabel('(Revolutions/min)',fontsize=16)
    plt.rc('ytick', labelsize=13)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax2.set_xlim(datalogger1.index[0], datalogger1.index[len(datalogger1.index) - 1])
    ax2.xaxis.set_major_formatter(dateFmt)
    ax2.xaxis.set_major_locator(hours)
    ax2.xaxis.set_minor_locator(xlocator)
    plt.tight_layout()

    #plt.savefig("/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/tempas_full(19nov).png")

    return fig

# To create a graph for each day (groupby by index date)
for idx, day in datalogger1.groupby(datalogger1.index.date):
    #fig1=plot_radiometer(day)
    #fig2=plot_NRO1TK(day)
    #fig3=plot_temp_rh_wv(day)
    fig4=plot_temp_asp(day)
    name=str(idx)
    #fig1.savefig('/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/Radiometer_daily/radiometer_'+name+'.png', dpi=900)
    #fig2.savefig('/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/Radiometer_daily/temp_radiometer_'+name+'.png', dpi=900)
    fig4.savefig('/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/temp_asp_daily/temp_asp_'+name+'.png', dpi=900)
    print(name)


def plot_muestras_wind(data_windsonic_flag) :
    ####n_TOT_OK number of correct samples
    fig, ax1 = plt.subplots()
    plt.scatter(data_windsonic_flag.index, data_windsonic_flag['n_TOT_OK'], marker='*', color='red',s=2)
    plt.rc('ytick', labelsize=13)
    plt.ylabel('Nº correct samples',fontsize=16)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax1.set_xlim(data_windsonic_flag.index[0], data_windsonic_flag.index[len(data_windsonic_flag.index) - 1])
    ax1.xaxis.set_major_formatter(dateFmt)
    ax1.xaxis.set_major_locator(hours)
    ax1.xaxis.set_minor_locator(xlocator)
    plt.tight_layout()
