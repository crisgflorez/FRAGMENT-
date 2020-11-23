#!/usr/bin/env python

import pandas as pd
import numpy as np
import netCDF4 as nc4
from netCDF4 import Dataset as nc
import matplotlib.pyplot as plt
import numpy.ma as ma


#To plot
def plot_pressure(datalogger1) :
    ####BP_mmbar inside datalogger1
    fig, ax1 = plt.subplots()
    plt.scatter(datalogger1.index, datalogger1['Diag_CSAT3B_1'], label='Diag_CSAT3B_1', marker='.',s=2)
    plt.rc('ytick', labelsize=13)
    plt.ylabel('Temperature analog sensor (ºC)',fontsize=16)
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

def plot_windsonic(datalogger1):
    ####WINDSONICS
    ###Heights: WS_1:0,4m; WS_2:0,8m; WS_3:2m; WS_4:5m; WS_5:10m
    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    plt.scatter(datalogger1.index, datalogger1['wspd004'], label='WS_1 at 0.4m', marker='.',s=2)
    plt.scatter(datalogger1.index, datalogger1['wspd008'], label='WS_2 at 0.8m', marker='.',s=2)
    plt.scatter(datalogger1.index, datalogger1['wspd02'], label='WS_3 at 2m', marker='.',s=2)
    plt.scatter(datalogger1.index, datalogger1['wspd05'], label='WS_4 at 5m', marker='.',s=2)
    plt.scatter(datalogger1.index, datalogger1['wspd10'], label='WS_5 at 10m', marker='.',s=2)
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