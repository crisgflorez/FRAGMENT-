import pandas as pd
import datetime
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
from matplotlib.ticker import AutoMinorLocator
import numpy as np

# daily plot x==1; monthly plot x==2; hourly plot x==3
x = 1

# Select observations between two datetimes
# datalogger1=datalogger1.loc['2019-09-07 00:00:00':'2019-09-07 01:00:00']
if x == 1:
    hours = md.HourLocator(interval=6)
    dateFmt = md.DateFormatter('%d%b %H:%M')
    xlocator = md.HourLocator(interval=1)


def plot_windsonic(data_windsonic_flag):
    fig, ax1 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    plt.plot(data_windsonic_flag.index, data_windsonic_flag['n_TOT_OK'], '.-', color='blue', label='N_TOT_OK (diag)')
    plt.plot(data_windsonic_flag.index, data_windsonic_flag['N_sinfiltro'], '.-', color='red', label='N_sinfiltro')
    #plt.scatter(data_windsonic_flag.index, data_windsonic_flag['n_TOT_OK'], label='N_TOT_OK (diag)', marker='.',s=2)
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('Nº',fontsize=16)
    plt.rc('ytick', labelsize=13)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_ylim((min(data_windsonic_flag['N_sinfiltro'])), (max(data_windsonic_flag['N_sinfiltro'])))
    plt.xticks(rotation=30)
    ax1.set_xlim(data_windsonic_flag.index[0], data_windsonic_flag.index[len(data_windsonic_flag.index) - 1])
    ax1.xaxis.set_major_formatter(dateFmt)
    ax1.xaxis.set_major_locator(hours)
    ax1.xaxis.set_minor_locator(xlocator)
    plt.tight_layout()
    fig.set_size_inches(16, 10)

plot_windsonic(data_windsonic_flag)


def plot_diag(data_windsonic_flag):
    fig, ax1 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    plt.plot(data_windsonic_flag.index, data_windsonic_flag['diag_1_TOT'], '.-', color='blue', label='diag_1_TOT')
    plt.plot(data_windsonic_flag.index, data_windsonic_flag['diag_2_TOT'], '.-', color='red', label='diag_2_TOT')
    plt.plot(data_windsonic_flag.index, data_windsonic_flag['diag_4_TOT'], '.-', color='grey', label='diag_4_TOT')
    plt.plot(data_windsonic_flag.index, data_windsonic_flag['diag_8_TOT'], '.-', color='black', label='diag_8_TOT')
    plt.plot(data_windsonic_flag.index, data_windsonic_flag['diag_9_TOT'], '.-', color='pink', label='diag_9_TOT')
    plt.plot(data_windsonic_flag.index, data_windsonic_flag['diag_10_TOT'], '.-', color='purple', label='diag_10_TOT')
    plt.plot(data_windsonic_flag.index, data_windsonic_flag['no_data_TOT'], '.-', color='orange', label='no_data_TOT')
    #plt.scatter(data_windsonic_flag.index, data_windsonic_flag['n_TOT_OK'], label='N_TOT_OK (diag)', marker='.',s=2)
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('Nº',fontsize=16)
    plt.rc('ytick', labelsize=13)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    #ax1.set_ylim((min(data_windsonic_flag['N_sinfiltro'])), (max(data_windsonic_flag['N_sinfiltro'])))
    plt.xticks(rotation=30)
    ax1.set_xlim(data_windsonic_flag.index[0], data_windsonic_flag.index[len(data_windsonic_flag.index) - 1])
    ax1.xaxis.set_major_formatter(dateFmt)
    ax1.xaxis.set_major_locator(hours)
    ax1.xaxis.set_minor_locator(xlocator)
    plt.tight_layout()
    fig.set_size_inches(16, 10)

plot_diag(data_windsonic_flag)

def plot_filt(data_windsonic_flag):
    fig, ax1 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    plt.plot(data_windsonic_flag.index, data_windsonic_flag['ext_count_tot'], '.-', color='blue', label='Nº values >900')
    plt.plot(data_windsonic_flag.index, data_windsonic_flag['neg_count_tot'], '.-', color='red', label='Nº values <0')
    plt.plot(data_windsonic_flag.index, data_windsonic_flag['gaps_tot'], '.-', color='grey', label='Nº gaps nan')

    #plt.scatter(data_windsonic_flag.index, data_windsonic_flag['n_TOT_OK'], label='N_TOT_OK (diag)', marker='.',s=2)
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('Nº',fontsize=16)
    plt.rc('ytick', labelsize=13)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(int(AutoMinorLocator()))
    #ax1.set_ylim((min(data_windsonic_flag['N_sinfiltro'])), (max(data_windsonic_flag['N_sinfiltro'])))
    plt.xticks(rotation=30)
    ax1.set_xlim(data_windsonic_flag.index[0], data_windsonic_flag.index[len(data_windsonic_flag.index) - 1])
    ax1.xaxis.set_major_formatter(dateFmt)
    ax1.xaxis.set_major_locator(hours)
    ax1.xaxis.set_minor_locator(xlocator)
    plt.tight_layout()
    fig.set_size_inches(16, 10)

plot_filt(data_windsonic_flag)

