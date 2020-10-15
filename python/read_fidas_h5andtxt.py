#!/usr/bin/env python
import h5py
import numpy as np
import matplotlib.pyplot as plt
from calendar import monthrange
import pandas as pd
import datetime
from datetime import datetime
import matplotlib.dates as md
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.ticker import AutoMinorLocator
from datetime import datetime
from datetime import timedelta

#####TXT FILES ####
##fIDAS 1_UP
fidas1_txt = pd.read_csv('/home/Earth/cgonzal6/Documents/Cristina/Tests_CSIC/whole_week/DUSTMONITOR_10075_2020_09.txt', sep='\t',header=0,parse_dates=[['date', 'time']])
#fidas1_txt = pd.read_csv('/home/Earth/cgonzal6/Documents/Cristina/Tests_CSIC/whole_week/DUSTMONITOR_10075_2020_09.txt', sep='\t',header=0,parse_dates=[['date', 'time']])
fidas1_txt.set_index('date_time', inplace=True)  # set column 'date' to index
#fidas1_data = fidas1_data.reindex(pd.date_range(start=fidas1_data.index[0], end=fidas1_data.index[-1], freq='1Min'))
#fidas1_data=fidas1_data.reset_index()
#Fidas 1 was 1h and 1s in advance compared to compact
#fidas1_txt.index = fidas1_txt.index - timedelta(seconds=3600)

###FIDAS 2_DOWN
fidas2_txt= pd.read_csv('/home/Earth/cgonzal6/Documents/Cristina/Tests_CSIC/whole_week/DUSTMONITOR_10076_2020_09.txt', sep='\t',header=0,parse_dates=[['date', 'time']])
fidas2_txt.set_index('date_time', inplace=True)  # set column 'date' to index
#fidas2_data = fidas2_data.reindex(pd.date_range(start=fidas2_data.index[0], end=fidas2_data.index[-1], freq='1Min'))
#fidas2_data=fidas2_data.reset_index()

#fidas1_txt=fidas1_txt.loc['2020-09-17 00:00:00':'2020-09-17 10:09:00']
#fidas2_txt=fidas2_txt.loc['2020-09-17 03:00:00':'2020-09-17 13:09:00']

PM_fidas1_txt=pd.DataFrame()
PM_fidas1_txt['PM1']= fidas1_txt['PM1']
PM_fidas1_txt['PM2,5']= fidas1_txt['PM2.5']
PM_fidas1_txt['PM4']= fidas1_txt['PM4']
PM_fidas1_txt['PM10']= fidas1_txt['PM10']
PM_fidas1_txt['PMtot']= fidas1_txt['PMtot']
PM_fidas1_txt['Cn']= fidas1_txt['Cn']

PM_fidas2_txt=pd.DataFrame()
PM_fidas2_txt['PM1']= fidas2_txt['PM1']
PM_fidas2_txt['PM2,5']= fidas2_txt['PM2.5']
PM_fidas2_txt['PM4']= fidas2_txt['PM4']
PM_fidas2_txt['PM10']= fidas2_txt['PM10']
PM_fidas2_txt['PMtot']= fidas2_txt['PMtot']
PM_fidas2_txt['Cn']= fidas2_txt['Cn']

### HDF5 files ####
path_dia_fidas1 = '/home/Earth/cgonzal6/Documents/Cristina/Tests_CSIC/170920_F1_UP'+ '.h5'
path_dia_fidas2 = '/home/Earth/cgonzal6/Documents/Cristina/Tests_CSIC/170920_F2_DOWN'+ '.h5'

file_fidas1 = h5py.File(path_dia_fidas1)  # Open the file
file_fidas2 = h5py.File(path_dia_fidas2)  # Open the file

groups = list(file_fidas1.keys())
group_fidas1 = file_fidas1[groups[0]]  # List of groups. In this case there is only one whose name is Fidas1 and contains 27 datasets

groups2 = list(file_fidas2.keys())
group_fidas2 = file_fidas2[groups2[0]]  # List of groups. In this case there is only one whose name is Fidas2 and contains 27 datasets

# Read the names of the datasets:
datasets_name_fidas1 = np.array([])  # empty array to save dataset names

for i in group_fidas1:  # for each dataset in the group
    datasets_name_fidas1 = np.append(datasets_name_fidas1, i)  # array with the names of the datasets

# Read the variables for Fidas1_up:3.47m
PM_fidas1_hdf5=pd.DataFrame()
PM_fidas1_hdf5['PM1']= np.array(group_fidas1['PM1'])
PM_fidas1_hdf5['PM2,5']= np.array(group_fidas1['PM2,5'])
PM_fidas1_hdf5['PM10']= np.array(group_fidas1['PM4'])
PM_fidas1_hdf5['PMtot']= np.array(group_fidas1['PM10'])
PM_fidas1_hdf5['PM?']= np.array(group_fidas1['PMtot'])
PM_fidas1_hdf5['Cn']= np.array(group_fidas1['Cn'])

Timestamp_FIDAS1 = np.array(group_fidas1['Timestamp'])
Timestamp_FIDAS1 = Timestamp_FIDAS1.tolist()
Timestamp_FIDAS1 = [Timestamp_FIDAS1[i].decode() for i in range(len(Timestamp_FIDAS1))]
Timestamp_FIDAS1  = [datetime.strptime(Timestamp_FIDAS1[i], '%d/%m/%Y %H:%M:%S') for i in range(len(Timestamp_FIDAS1))]
PM_fidas1_hdf5.index=Timestamp_FIDAS1

PM_fidas1_hdf5=PM_fidas1_hdf5.loc['2020-09-17 00:00:00':'2020-09-17 10:12:00']

#PM_fidas1_hdf5_avg1min = PM_fidas1_hdf5.resample('1min').mean() #from 00:00:00.00 to 00:14:59.98
PM_fidas1_hdf5_avg1min = PM_fidas1_hdf5.resample('1min', label='right').mean() #from 00:00:00.00 to 00:14:59.98
PM_fidas1_hdf5_avg1min= PM_fidas1_hdf5_avg1min[:-1]
#Size_dist_FIDAS1 = np.array(group_fidas1['Size Dist'])  # En este hay 64 columnas de datos
#P_FIDAS1 = np.array(group_fidas1['Air Pressure'])
#T_FIDAS1 = np.array(group_fidas1['Temperature'])
#RH_FIDAS1 = np.array(group_fidas1['Relative Humidity'])
#Timestamp_FIDAS1 = np.array(group_fidas1['Timestamp'])
#Range_FIDAS1 = np.array(group_fidas1['Range'])



# Read the variables for Fidas2_down:1.83m (since 5/9/2019, before1.69m)
PM_fidas2_hdf5=pd.DataFrame()
PM_fidas2_hdf5['PM1']= np.array(group_fidas2['PM1'])
PM_fidas2_hdf5['PM2,5']= np.array(group_fidas2['PM2,5'])
PM_fidas2_hdf5['PM10']= np.array(group_fidas2['PM4'])
PM_fidas2_hdf5['PMtot']= np.array(group_fidas2['PM10'])
PM_fidas2_hdf5['PM?']= np.array(group_fidas2['PMtot'])
PM_fidas2_hdf5['Cn']= np.array(group_fidas2['Cn'])

Timestamp_FIDAS2 = np.array(group_fidas2['Timestamp'])
Timestamp_FIDAS2 = Timestamp_FIDAS2.tolist()
Timestamp_FIDAS2 = [Timestamp_FIDAS2[i].decode() for i in range(len(Timestamp_FIDAS2))]
Timestamp_FIDAS2  = [datetime.strptime(Timestamp_FIDAS2[i], '%d/%m/%Y %H:%M:%S') for i in range(len(Timestamp_FIDAS2))]
PM_fidas2_hdf5.index=Timestamp_FIDAS2
PM_fidas2_hdf5=PM_fidas2_hdf5.loc['2020-09-17 00:00:00':'2020-09-17 10:12:00']
PM_fidas2_hdf5_avg1min = PM_fidas2_hdf5.resample('1min').mean() #from 00:00:00.00 to 00:14:59.98


#Size_dist_FIDAS2 = np.array(group_fidas2['Size Dist'])  # En este hay 64 columnas de datos
#P_FIDAS2 = np.array(group_fidas2['Air Pressure'])
#T_FIDAS2 = np.array(group_fidas2['Temperature'])
#RH_FIDAS2 = np.array(group_fidas2['Relative Humidity'])
#Timestamp_FIDAS2 = np.array(group_fidas2['Timestamp'])



# daily plot x==1; monthly plot x==2; hourly plot x==3
x = 1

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

def plot_fidas_correlation(PM_fidas1_hdf5, PM_fidas2_hdf5):
    ####3dsonic --> W component
    ###Heights: 1m and 3m
    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    #plt.scatter(sdir_mean['sdir008'], sdir_mean['sdir01'], marker='.',s=5)
    #plt.scatter(sdir_mean['sdir008'], sdir_mean['sdir02'],  marker='.',s=5)
    #plt.scatter(sdir_mean['sdir01'], sdir_mean['sdir02'],  marker='.',s=5)
    #plt.scatter(sdir_mean['sdir01'], sdir_mean['sdir03'],  marker='.',s=5)
    plt.scatter(PM_fidas1_hdf5['PM1'], PM_fidas2_hdf5['PM1'],  marker='.',s=5)
    #plt.ylim(0, 360)
    #plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    plt.title('Relation between PM1_fidas1 and PM1_fidas2')
    plt.ylabel('PM1_fidas2',fontsize=16)
    plt.xlabel('PM1_fidas1',fontsize=16)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.tight_layout()
    #fig.set_size_inches(16, 10)

def plot_PM_values_fidas1(PM_fidas1_hdf5, PM_fidas1_txt):

    fig, ax3 = plt.subplots()
    #if (PM_fidas1_hdf5.equals(PM_fidas1_hdf5_avg1min)):
    #    PM_fidas1_hdf5 = PM_fidas1_hdf5.iloc[1:611]
    # ax1=plt.subplot(4, 3, 2)
    #plt.scatter(datalogger1.index, datalogger1['w01'], label='w01 at 1m', marker='.',s=2)
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM1'], label='PM1',marker='.', s=2, color='red')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM2,5'], marker='.',s=2, color='orange',label='PM2,5')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM4'],  marker='.',s=2, color='blue', label='PM4')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM10'],  marker='.',s=2, color='magenta',label='PM10')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PMtot'],  marker='.',s=2, color='grey',label='PMtot')
    plt.plot(PM_fidas1_hdf5.index, PM_fidas1_hdf5['PM1']*1000, '.-', markersize=2, color='red', label='PM1_fidas1_hdf5_1min_avg*1000')
    plt.plot(PM_fidas1_hdf5.index, PM_fidas1_hdf5['PM2,5']*1000, '.-', markersize=2, color='orange',label='PM2,5_fidas1_hdf5_1min_avg*1000')
    #plt.plot(PM_fidas1_hdf5.index, PM_fidas1_hdf5['PM?']*1000, '.-', markersize=2,color='blue', label='PM?_fidas1_hdf5_1min_avg*1000')
    plt.plot(PM_fidas1_hdf5.index, PM_fidas1_hdf5['PM10']*1000, '.-', markersize=2, color='magenta',label='PM10_fidas1_hdf5_1min_avg*1000')
    plt.plot(PM_fidas1_hdf5.index, PM_fidas1_hdf5['PMtot']*1000, '.-', markersize=2, color='grey',label='PMtot_fidas1_hdf5_1min_avg*1000')
    #plt.plot(friction_velocity_EC.index, friction_velocity_EC['u*_3m_surf'], '.-', markersize=2, label='u*_3m_surf')
    #plt.ylim(-10, 10) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('µg/m³',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(PM_fidas1_hdf5.index[0], PM_fidas1_hdf5.index[len(PM_fidas1_hdf5.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    plt.tight_layout()
    fig.set_size_inches(16, 10)

    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    #plt.scatter(datalogger1.index, datalogger1['w01'], label='w01 at 1m', marker='.',s=2)
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM1'], label='PM1',marker='.', s=2, color='red')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM2,5'], marker='.',s=2, color='orange',label='PM2,5')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM4'],  marker='.',s=2, color='blue', label='PM4')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM10'],  marker='.',s=2, color='magenta',label='PM10')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PMtot'],  marker='.',s=2, color='grey',label='PMtot')
    plt.plot(PM_fidas1_txt.index, PM_fidas1_txt['PM1'], '.-', markersize=2, color='red', label='PM1_fidas1_txt')
    plt.plot(PM_fidas1_txt.index, PM_fidas1_txt['PM2,5'], '.-', markersize=2, color='orange',label='PM2,5_fidas1_txt')
    #plt.plot(PM_fidas1_txt.index, PM_fidas1_txt['PM4'], '.-', markersize=2,color='blue', label='PM4_fidas1_txt')
    plt.plot(PM_fidas1_txt.index, PM_fidas1_txt['PM10'], '.-', markersize=2, color='magenta',label='PM10_fidas1_txt')
    plt.plot(PM_fidas1_txt.index, PM_fidas1_txt['PMtot'], '.-', markersize=2, color='grey',label='PMtot_fidas1_txt')
    #plt.plot(friction_velocity_EC.index, friction_velocity_EC['u*_3m_surf'], '.-', markersize=2, label='u*_3m_surf')
    #plt.ylim(-10, 10) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('µg/m³',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(PM_fidas1_txt.index[0], PM_fidas1_txt.index[len(PM_fidas1_txt.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    plt.tight_layout()
    fig.set_size_inches(16, 10)

    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    #plt.scatter(datalogger1.index, datalogger1['w01'], label='w01 at 1m', marker='.',s=2)
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM1'], label='PM1',marker='.', s=2, color='red')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM2,5'], marker='.',s=2, color='orange',label='PM2,5')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM4'],  marker='.',s=2, color='blue', label='PM4')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM10'],  marker='.',s=2, color='magenta',label='PM10')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PMtot'],  marker='.',s=2, color='grey',label='PMtot')
    #plt.plot(PM_fidas1_hdf5.index, PM_fidas1_hdf5['PM1']*1000, '.-', markersize=2, color='red', label='PM1_fidas1_hdf5_1min_avg*1000')
    #plt.plot(PM_fidas1_hdf5.index, PM_fidas1_txt['PM1'], '.-', markersize=2, color='blue', label='PM1_fidas1_txt')
    #plt.plot(PM_fidas1_hdf5.index, PM_fidas1_hdf5['PM2,5']*1000, '.-', markersize=2, color='red', label='PM2,5_fidas1_hdf5_1min_avg*1000')
    #plt.plot(PM_fidas1_hdf5.index, PM_fidas1_txt['PM2,5'], '.-', markersize=2, color='blue', label='PM2,5_fidas1_txt')
    #plt.plot(PM_fidas1_hdf5.index, PM_fidas1_hdf5['PM10']*1000, '.-', markersize=2, color='red', label='PM10_fidas1_hdf5_1min_avg*1000')
    #plt.plot(PM_fidas1_hdf5.index, PM_fidas1_txt['PM10'], '.-', markersize=2, color='blue', label='PM10_fidas1_txt')
    plt.plot(PM_fidas1_hdf5.index, PM_fidas1_hdf5['PMtot']*1000, '.-', markersize=2, color='red', label='PMtot_fidas1_hdf5_1min_avg*1000')
    plt.plot(PM_fidas1_hdf5.index, PM_fidas1_txt['PMtot'], '.-', markersize=2, color='blue', label='PMtot_fidas1_txt')
    #plt.ylim(-10, 10) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('µg/m³',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(PM_fidas1_hdf5.index[0], PM_fidas1_hdf5.index[len(PM_fidas1_hdf5.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    plt.tight_layout()
    fig.set_size_inches(16, 10)

def plot_PM_values(PM_fidas1_hdf5, PM_fidas2_hdf5, PM_fidas1_txt, PM_fidas2_txt):
    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    if (PM_fidas1_hdf5.equals(PM_fidas1_hdf5_avg1min)):
        PM_fidas1_hdf5 = PM_fidas1_hdf5.iloc[1:]
        PM_fidas2_hdf5 = PM_fidas2_hdf5.iloc[1:]
    #plt.scatter(datalogger1.index, datalogger1['w01'], label='w01 at 1m', marker='.',s=2)
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM1'], label='PM1',marker='.', s=2, color='red')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM2,5'], marker='.',s=2, color='orange',label='PM2,5')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM4'],  marker='.',s=2, color='blue', label='PM4')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM10'],  marker='.',s=2, color='magenta',label='PM10')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PMtot'],  marker='.',s=2, color='grey',label='PMtot')
    plt.plot(PM_fidas2_hdf5.index, PM_fidas2_hdf5['PM1']*1000, '.-', markersize=2, color='red', label='PM1_fidas2_hdf5_1min_avg*1000')
    plt.plot(PM_fidas2_hdf5.index, PM_fidas2_hdf5['PM2,5']*1000, '.-', markersize=2, color='orange',label='PM2,5_fidas2_hdf5_1min_avg*1000')
    plt.plot(PM_fidas2_hdf5.index, PM_fidas2_hdf5['PM?']*1000, '.-', markersize=2,color='blue', label='PM?_fidas2_hdf5_1min_avg*1000')
    plt.plot(PM_fidas2_hdf5.index, PM_fidas2_hdf5['PM10']*1000, '.-', markersize=2, color='magenta',label='PM10_fidas2_hdf5_1min_avg*1000')
    plt.plot(PM_fidas2_hdf5.index, PM_fidas2_hdf5['PMtot']*1000, '.-', markersize=2, color='grey',label='PMtot_fidas2_hdf5_1min_avg*1000')
    #plt.plot(friction_velocity_EC.index, friction_velocity_EC['u*_3m_surf'], '.-', markersize=2, label='u*_3m_surf')
    #plt.ylim(-10, 10) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('µg/m³',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(PM_fidas1_hdf5.index[0], PM_fidas1_hdf5.index[len(PM_fidas1_hdf5.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    plt.tight_layout()
    fig.set_size_inches(16, 10)


    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    #plt.scatter(datalogger1.index, datalogger1['w01'], label='w01 at 1m', marker='.',s=2)
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM1'], label='PM1',marker='.', s=2, color='red')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM2,5'], marker='.',s=2, color='orange',label='PM2,5')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM4'],  marker='.',s=2, color='blue', label='PM4')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM10'],  marker='.',s=2, color='magenta',label='PM10')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PMtot'],  marker='.',s=2, color='grey',label='PMtot')
    plt.plot(PM_fidas2_txt.index, PM_fidas2_txt['PM1'], '.-', markersize=2, color='red', label='PM1_fidas2_txt')
    plt.plot(PM_fidas2_txt.index, PM_fidas2_txt['PM2,5'], '.-', markersize=2, color='orange',label='PM2,5_fidas2_txt')
    plt.plot(PM_fidas2_txt.index, PM_fidas2_txt['PM4'], '.-', markersize=2,color='blue', label='PM4_fidas2_txt')
    plt.plot(PM_fidas2_txt.index, PM_fidas2_txt['PM10'], '.-', markersize=2, color='magenta',label='PM10_fidas2_txt')
    plt.plot(PM_fidas2_txt.index, PM_fidas2_txt['PMtot'], '.-', markersize=2, color='grey',label='PMtot_fidas2_txt')
    #plt.plot(friction_velocity_EC.index, friction_velocity_EC['u*_3m_surf'], '.-', markersize=2, label='u*_3m_surf')
    #plt.ylim(-10, 10) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('µg/m³',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(PM_fidas2_txt.index[0], PM_fidas2_txt.index[len(PM_fidas2_txt.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    plt.tight_layout()
    fig.set_size_inches(16, 10)


def plot_cn_values(PM_fidas1_hdf5,PM_fidas2_hdf5, PM_fidas1_txt, PM_fidas2_txt):

    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    #plt.scatter(datalogger1.index, datalogger1['w01'], label='w01 at 1m', marker='.',s=2)
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM1'], label='PM1',marker='.', s=2, color='red')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM2,5'], marker='.',s=2, color='orange',label='PM2,5')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM4'],  marker='.',s=2, color='blue', label='PM4')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM10'],  marker='.',s=2, color='magenta',label='PM10')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PMtot'],  marker='.',s=2, color='grey',label='PMtot')
    plt.plot(PM_fidas1_hdf5.index, PM_fidas1_hdf5['Cn'], '.-', markersize=2, color='red', label='Cn_fidas1_hdf5_1min_avg')
   #plt.plot(friction_velocity_EC.index, friction_velocity_EC['u*_3m_surf'], '.-', markersize=2, label='u*_3m_surf')
    #plt.ylim(-10, 10) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('Cn',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(PM_fidas1_hdf5.index[0], PM_fidas1_hdf5.index[len(PM_fidas1_hdf5.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    plt.tight_layout()
    fig.set_size_inches(16, 10)

    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    #plt.scatter(datalogger1.index, datalogger1['w01'], label='w01 at 1m', marker='.',s=2)
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM1'], label='PM1',marker='.', s=2, color='red')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM2,5'], marker='.',s=2, color='orange',label='PM2,5')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM4'],  marker='.',s=2, color='blue', label='PM4')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM10'],  marker='.',s=2, color='magenta',label='PM10')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PMtot'],  marker='.',s=2, color='grey',label='PMtot')
    plt.plot(PM_fidas2_hdf5.index, PM_fidas2_hdf5['Cn'], '.-', markersize=2, color='red', label='Cn_fidas2_hdf5_1min_avg')
 #plt.plot(friction_velocity_EC.index, friction_velocity_EC['u*_3m_surf'], '.-', markersize=2, label='u*_3m_surf')
    #plt.ylim(-10, 10) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('Cn',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(PM_fidas1_hdf5.index[0], PM_fidas1_hdf5.index[len(PM_fidas1_hdf5.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    plt.tight_layout()
    fig.set_size_inches(16, 10)


    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    #plt.scatter(datalogger1.index, datalogger1['w01'], label='w01 at 1m', marker='.',s=2)
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM1'], label='PM1',marker='.', s=2, color='red')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM2,5'], marker='.',s=2, color='orange',label='PM2,5')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM4'],  marker='.',s=2, color='blue', label='PM4')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM10'],  marker='.',s=2, color='magenta',label='PM10')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PMtot'],  marker='.',s=2, color='grey',label='PMtot')
    plt.plot(PM_fidas1_txt.index, PM_fidas1_txt['Cn'], '.-', markersize=2, color='red', label='Cn_fidas1_txt')
    #plt.plot(friction_velocity_EC.index, friction_velocity_EC['u*_3m_surf'], '.-', markersize=2, label='u*_3m_surf')
    #plt.ylim(-10, 10) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('Cn',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(PM_fidas1_txt.index[0], PM_fidas1_txt.index[len(PM_fidas1_txt.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    plt.tight_layout()
    fig.set_size_inches(16, 10)

    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    #plt.scatter(datalogger1.index, datalogger1['w01'], label='w01 at 1m', marker='.',s=2)
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM1'], label='PM1',marker='.', s=2, color='red')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM2,5'], marker='.',s=2, color='orange',label='PM2,5')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM4'],  marker='.',s=2, color='blue', label='PM4')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM10'],  marker='.',s=2, color='magenta',label='PM10')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PMtot'],  marker='.',s=2, color='grey',label='PMtot')
    plt.plot(PM_fidas2_txt.index, PM_fidas2_txt['Cn'], '.-', markersize=2, color='red', label='Cn_fidas2_txt')
    #plt.plot(friction_velocity_EC.index, friction_velocity_EC['u*_3m_surf'], '.-', markersize=2, label='u*_3m_surf')
    #plt.ylim(-10, 10) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('Cn',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(PM_fidas1_txt.index[0], PM_fidas1_txt.index[len(PM_fidas1_txt.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    plt.tight_layout()
    fig.set_size_inches(16, 10)