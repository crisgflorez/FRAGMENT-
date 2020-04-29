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

##Choose between specific time period (x=1) or whole period (x=2)
x = 1

if x == 1:
    # Specify the time period of interest
    mes_study_s = 9  # 9=sept 10=oct s:start e:end
    mes_study_e = 9
    day_study_s = 6 #Remember to introduce the end day in the function (variable: end_day)

if x == 2:
    # Whole campaign
    mes_study_s = 9  # 9=sept 10=oct s:start e:end
    mes_study_e = 10
    day_study_s = 1

#Open the file
# file = h5py.File('60919_F1_UP.h5')

for k in range(mes_study_s, (mes_study_e + 1)):
    mes = "%02d" % (k)
    mes_int = int(mes)
    if x == 1:
        end_day = 6  # Insert the desirable end date

    if x == 2:
        if (
                mes_int == 10):  # For 1st field campaign in Morocco only data from 4th Sept to 1st Oct but for muestras_windsonic until 30th sept
            continue
        else:
            end_day = monthrange(2019, mes_int)[
                1]  # Monthrange returns weekday of first day of the month and number of days in month, for the specified year and month.
            # end_day=5

    for i in range(day_study_s, (end_day + 1)):
        dia = "%02d" % (i)
        dia_1 = "%01d" % (i)
        dia_int = int(dia)

        path_dia_fidas1 = '/esarchive/scratch/cgonzal6/FRAGMENT/DATA_MOROCCO/FIDAS1_UP/2019' + mes + dia + '/' +dia_1 + mes +'19'+'_F1_UP' + '.h5'
        path_dia_fidas2 = '/esarchive/scratch/cgonzal6/FRAGMENT/DATA_MOROCCO/FIDAS2_DOWN/2019' + mes + dia + '/' + dia_1 + mes + '19' + '_F2_DOWN' + '.h5'
        print(path_dia_fidas1)
        print(path_dia_fidas2)
        if (dia_int < 4 and mes_int == 9):  # For 1st field campaign in Morocco only data from 4th Sept to 1st Oct
            continue

        file_fidas1 = h5py.File(path_dia_fidas1)  #Open the file
        file_fidas2 = h5py.File(path_dia_fidas2)  # Open the file

        groups = list(file_fidas1.keys())
        group_fidas1 = file_fidas1[groups[0]] #List of groups. In this case there is only one whose name is Fidas1 and contains 27 datasets

        groups2 = list(file_fidas2.keys())
        group_fidas2 = file_fidas2[groups2[0]] #List of groups. In this case there is only one whose name is Fidas2 and contains 27 datasets


        # Read the names of the datasets:
        datasets_name_fidas1 = np.array([])  # empty array to save dataset names

        for i in group_fidas1:  # for each dataset in the group
            datasets_name_fidas1 = np.append(datasets_name_fidas1, i)  #array with the names of the datasets

        #Read the variables for Fidas1_up:3.47m
        PM1_FIDAS1 = np.array(group_fidas1['PM1']) * 1000
        PM2_5_FIDAS1 = np.array(group_fidas1['PM2,5']) * 1000
        PM10_FIDAS1 = np.array(group_fidas1['PM4']) * 1000
        PMtot_FIDAS1 = np.array(group_fidas1['PM10']) * 1000
        Cn_FIDAS1= np.array(group_fidas1['Cn'])
        Size_dist_FIDAS1 = np.array(group_fidas1['Size Dist'])  # En este hay 64 columnas de datos
        P_FIDAS1 = np.array(group_fidas1['Air Pressure'])
        T_FIDAS1 = np.array(group_fidas1['Temperature'])
        RH_FIDAS1 = np.array(group_fidas1['Relative Humidity'])
        Timestamp_FIDAS1 = np.array(group_fidas1['Timestamp'])
        # Timestamp_FIDAS2 = Timestamp_FIDAS2.astype('U23')
        ## Timestamp_FIDAS2 = np.array2string(Timestamp_FIDAS2)

        #Read the variables for Fidas2_Down:1.83m (since 5/9/2019, before1.69m)
        PM1_FIDAS2 = np.array(group_fidas2['PM1']) * 1000
        PM2_5_FIDAS2 = np.array(group_fidas2['PM2,5']) * 1000
        PM10_FIDAS2 = np.array(group_fidas2['PM4']) * 1000
        PMtot_FIDAS2 = np.array(group_fidas2['PM10']) * 1000
        Cn_FIDAS2= np.array(group_fidas2['Cn'])
        Size_dist_FIDAS2 = np.array(group_fidas2['Size Dist'])  # En este hay 64 columnas de datos
        P_FIDAS2 = np.array(group_fidas2['Air Pressure'])
        T_FIDAS2 = np.array(group_fidas2['Temperature'])
        RH_FIDAS2 = np.array(group_fidas2['Relative Humidity'])
        Timestamp_FIDAS2= np.array(group_fidas2['Timestamp'])

#_____________________________________________________________________________________________________
#





#
#
# #Función de medias minutales
# def media_minutal(x):
#     i=0
#     j=59
#     minutos = int(np.size(x)/60)
#     medias_min=np.array([])
#     for minuto in range(minutos):
#         indices = np.arange(i,j,1)
#         suma = 0
#         for indice in indices:
#             segundo = x[indice]
#             suma = segundo + suma
#         media = suma/60
#         medias_min = np.append(medias_min,media)
#         i = i+60
#         j = j+60
#     return medias_min

# #Función de medias minutales
 def media_2minutal(x):
    i=0
    j=119
    minutos = int(np.size(x)/120)
    medias_min=np.array([])
    for minuto in range(minutos):
        indices = np.arange(i,j,1)
        suma = 0
        for indice in indices:
            segundo = x[indice]
            suma = segundo + suma
        media = suma/120
        medias_min = np.append(medias_min,media)
        i = i+120
        j = j+120
    return medias_min

# def media_10_min(x):
#     i=0
#     j=599
#     minutos = int(np.size(x)/600)
#     medias_10min=np.array([])
#     for minuto in range(minutos):
#         indices = np.arange(i,j,1)
#         suma = 0
#         for indice in indices:
#             segundo = x[indice]
#             suma = segundo + suma
#         media = suma/600
#         medias_10min = np.append(medias_10min,media)
#         i = i+600
#         j = j+600
#     return medias_10min
#
#
#
#
# def media_15_min(x):
#     i=0
#     j=899
#     minutos = int(np.size(x)/900)
#     medias_15min=np.array([])
#     for minuto in range(minutos):
#         indices = np.arange(i,j,1)
#         suma = 0
#         for indice in indices:
#             segundo = x[indice]
#             suma = segundo + suma
#         media = suma/900
#         medias_15min = np.append(medias_15min,media)
#         i = i+900
#         j = j+900
#     return medias_15min
#
#
#
#
# #Analisis
# medias_min_pmtot = media_minutal(PMtot_FIDAS1)
# medias_min_size0 = media_minutal(Size_dist_FIDAS1[:,0])
#
# medias_10min_pmtot = media_10_min(PMtot_FIDAS1)
# medias_10min_size0 = media_10_min(Size_dist_FIDAS1[:,0])
#
medias_2min_pmtot = media_2minutal(PM10_FIDAS1)
medias_2min_size0 = media_2minutal(Size_dist_FIDAS1[:,0])

# medias_15min_pmtot = media_15_min(PMtot_FIDAS1)
# medias_15min_size0 = media_15_min(Size_dist_FIDAS1[:,0])
#
# minutos = np.arange(0,1440,1)
# segundos = np.arange(0,86400,1)
#
# fig, ax1 = plt.subplots()
# plt.scatter(minutos, medias_min_pmtot, label='PMtot_Fidas1', marker='.',s=2)
# plt.ylabel('PM(µg/m³)',fontsize=16)
# plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
# plt.rc('ytick', labelsize=13)
# # plt.title('Info')
# #plt.xlabel('Time')
# plt.grid(b=True, which='major', color='k', linestyle='-')
# plt.grid(b=True, which='minor', color='grey', linestyle='--')
# ax1.yaxis.set_minor_locator(AutoMinorLocator())
# plt.xticks(rotation=30)
# #ax1.set_xlim(fidas1_data.index[0], fidas1_data.index[len(fidas1_data.index)-1])
# plt.tight_layout()
# fig.set_figheight(6)
# fig.set_figwidth(10)
# plt.savefig("/home/Earth/cgonzal6/Documents/Cristina/M'HAMID/graphs/PMtot_Fidas1_sec_min.png",dpi=100)
#
#
# fig, ax1 = plt.subplots()
# plt.scatter(segundos, Size_dist_FIDAS1[:,0], label='First bin_Fidas1', marker='.',s=4, color='red')
# plt.ylabel('(P/cm³)',fontsize=16)
# plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
# plt.rc('ytick', labelsize=13)
# # plt.title('Info')
# #plt.xlabel('Time')
# plt.grid(b=True, which='major', color='k', linestyle='-')
# plt.grid(b=True, which='minor', color='grey', linestyle='--')
# ax1.yaxis.set_minor_locator(AutoMinorLocator())
# plt.xticks(rotation=30)
# #ax1.set_xlim(fidas1_data.index[0], fidas1_data.index[len(fidas1_data.index)-1])
# plt.tight_layout()
# fig.set_figheight(6)
# fig.set_figwidth(10)
# plt.savefig("/home/Earth/cgonzal6/Documents/Cristina/M'HAMID/graphs/firstbin_Fidas1_sec.png",dpi=100)
#
# fig, ax1 = plt.subplots()
# plt.scatter(minutos, medias_min_size0, label='First bin_Fidas1', marker='.',s=4, color='red')
# plt.ylabel('(P/cm³)',fontsize=16)
# plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
# plt.rc('ytick', labelsize=13)
# # plt.title('Info')
# #plt.xlabel('Time')
# plt.grid(b=True, which='major', color='k', linestyle='-')
# plt.grid(b=True, which='minor', color='grey', linestyle='--')
# ax1.yaxis.set_minor_locator(AutoMinorLocator())
# plt.xticks(rotation=30)
# #ax1.set_xlim(fidas1_data.index[0], fidas1_data.index[len(fidas1_data.index)-1])
# plt.tight_layout()
# fig.set_figheight(6)
# fig.set_figwidth(10)
# plt.savefig("/home/Earth/cgonzal6/Documents/Cristina/M'HAMID/graphs/firstbin_Fidas1_sec_min.png",dpi=100)
#
#
# fig, ax1 = plt.subplots()
# plt.plot(medias_10min_size0, label='First bin_Fidas1', marker='.',color='red')
# plt.ylabel('(P/cm³)',fontsize=16)
# plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
# plt.rc('ytick', labelsize=13)
# # plt.title('Info')
# #plt.xlabel('Time')
# plt.grid(b=True, which='major', color='k', linestyle='-')
# plt.grid(b=True, which='minor', color='grey', linestyle='--')
# ax1.yaxis.set_minor_locator(AutoMinorLocator())
# plt.xticks(rotation=30)
# #ax1.set_xlim(fidas1_data.index[0], fidas1_data.index[len(fidas1_data.index)-1])
# plt.tight_layout()
# fig.set_figheight(6)
# fig.set_figwidth(10)
# plt.savefig("/home/Earth/cgonzal6/Documents/Cristina/M'HAMID/graphs/firstbin_Fidas1_10min.png",dpi=100)
#
# fig, ax1 = plt.subplots()
# plt.plot(medias_15min_size0, label='First bin_Fidas1', marker='.', color='red')
# plt.ylabel('(P/cm³)',fontsize=16)
# plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
# plt.rc('ytick', labelsize=13)
# # plt.title('Info')
# #plt.xlabel('Time')
# plt.grid(b=True, which='major', color='k', linestyle='-')
# plt.grid(b=True, which='minor', color='grey', linestyle='--')
# ax1.yaxis.set_minor_locator(AutoMinorLocator())
# plt.xticks(rotation=30)
# #ax1.set_xlim(fidas1_data.index[0], fidas1_data.index[len(fidas1_data.index)-1])
# plt.tight_layout()
# fig.set_figheight(6)
# fig.set_figwidth(10)
# plt.savefig("/home/Earth/cgonzal6/Documents/Cristina/M'HAMID/graphs/firstbin_Fidas1_15min.png",dpi=100)
#
#
#
# #
# #         ########################################################################################################
# #         # daily plot x==1; monthly plot x==2; hourly plot x==3
# #         x = 3
# #
# #         # Select observations between two datetimes
# #         # datalogger1=datalogger1.loc['2019-09-07 00:00:00':'2019-09-07 01:00:00']
# #         if x == 1:
# #             hours = md.HourLocator(interval=2)
# #             dateFmt = md.DateFormatter('%d%b %H:%M')
# #             xlocator = md.HourLocator(interval=1)
# #
# #         if x == 2:
# #             hours = md.HourLocator(byhour=[0], interval=1)
# #             dateFmt = md.DateFormatter('%d%b')
# #             xlocator = md.HourLocator(byhour=[12], interval=1)
# #
# #         if x == 3:
# #             hours = md.MinuteLocator(interval=30)
# #             dateFmt = md.DateFormatter('%d%b %H:%M')
# #             xlocator = md.MinuteLocator(byminute=[0, 15, 30, 45], interval=1)
# #         ############################################################################################################
# #
# # ####PMtot
# # ###Heights: Fidas1_up:3.47m  Fidas2_Down:1.83m (since 5/9/2019, before1.69m)
# # #ax1=plt.subplot(2, 1, 1)
# # fig, ax1 = plt.subplots()
# # plt.scatter(Timestamp_FIDAS1, PM10_FIDAS1, label='PM10_Fidas1', marker='.',s=2)
# # plt.scatter(Timestamp_FIDAS1, PM2_5_FIDAS1, label='PM2.5_Fidas1', marker='.',s=2)
# # plt.scatter(Timestamp_FIDAS1, PM1_FIDAS1, label='PM1_Fidas1', marker='.',s=2)
# # plt.scatter(Timestamp_FIDAS1, PMtot_FIDAS1, label='PMtot_Fidas1', marker='.',s=2)
# # plt.ylabel('PM(µg/m³)',fontsize=16)
# # plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
# # plt.rc('ytick', labelsize=13)
# # # plt.title('Info')
# # #plt.xlabel('Time')
# # plt.grid(b=True, which='major', color='k', linestyle='-')
# # plt.grid(b=True, which='minor', color='grey', linestyle='--')
# # ax1.yaxis.set_minor_locator(AutoMinorLocator())
# # plt.xticks(rotation=30)
# # #ax1.set_xlim(fidas1_data.index[0], fidas1_data.index[len(fidas1_data.index)-1])
# # ax1.xaxis.set_major_formatter(dateFmt)
# # ax1.xaxis.set_major_locator(hours)
# # ax1.xaxis.set_minor_locator(xlocator)
# # plt.tight_layout()
# # fig.set_figheight(6)
# # fig.set_figwidth(16)
# # plt.savefig("/home/Earth/cgonzal6/Documents/Cristina/M'HAMID/graphs/PMs_Fidas1.png",dpi=500)
#
#
# #ax1=plt.subplot(2, 1, 1)
# fig, ax1 = plt.subplots()
# plt.scatter(Timestamp_FIDAS1, PM10_FIDAS1, label='PM10_Fidas1', marker='.',s=2)
# plt.ylabel('PM(µg/m³)',fontsize=16)
# plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
# plt.rc('ytick', labelsize=13)
# # plt.title('Info')
# #plt.xlabel('Time')
# plt.grid(b=True, which='major', color='k', linestyle='-')
# plt.grid(b=True, which='minor', color='grey', linestyle='--')
# ax1.yaxis.set_minor_locator(AutoMinorLocator())
# plt.xticks(rotation=30)
# #ax1.set_xlim(fidas1_data.index[0], fidas1_data.index[len(fidas1_data.index)-1])
# ax1.xaxis.set_major_formatter(dateFmt)
# ax1.xaxis.set_major_locator(hours)
# ax1.xaxis.set_minor_locator(xlocator)
# plt.tight_layout()
# fig.set_figheight(6)
# fig.set_figwidth(16)