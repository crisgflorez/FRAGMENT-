#!/usr/bin/env python
#This program creates lev1a from 3dsonics
#Take into account that u has been already changed by -v and v by u
import pandas as pd
import numpy as np
import netCDF4 as nc4
from netCDF4 import Dataset as nc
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


def load_Tabla_2_sec(self):
    # Pay attention, we have to specify x. In this case it is specified outside
    # x=1 means we process Ux_CSAT3B_1 & Ux_CSAT3B_2
    # x=2 means we process Uy_CSAT3B_1 & Uy_CSAT3B_2
    # x=3 means we process Uz_CSAT3B_1 & Uz_CSAT3B_2
    # x=4 means we process SonTemp_CSAT3B_1 & SonTemp_CSAT3B_2
    # x=5 means we process Diag_CSAT3B_1 & Diag_CSAT3B_2

    # Whole campaign from 2/09/2019 18UTC to 1/10/2019 8UTC
    # First we have to subtract 1h from the timestamp of files from 2nd Sept 2019 19h to 3rd Sept 2019 16:31h (local time) to convert to UTC
    mes_study_s = 8  # 9=sept 10=oct s:start e:end
    mes_study_e = 9
    day_study_s = 1  # This means data should start be reading from 1st Aug. but later in the code there is a restriction to start from 2nd Sept at 18UTC
    hour_study_s = 0
    hour_study_e = 23

    # Our datalogger has as a reference to the timestamp 1/1/1990 instead of 1970
    dt = datetime(1990, 1, 1) - datetime(1970, 1, 1)  # This is to transform the timestamp of the binary file
    Ux_CSAT3B = pd.DataFrame()  # To create an empty data frame
    Uy_CSAT3B = pd.DataFrame()  # To create an empty data frame
    Uz_CSAT3B = pd.DataFrame()  # To create an empty data frame
    SonTemp_CSAT3B = pd.DataFrame()  # To create an empty data frame
    Diag_CSAT3B = pd.DataFrame()  # To create an empty data frame

    for k in range(mes_study_s, (mes_study_e + 1)):
        mes = "%02d" % (k)
        mes_int = int(mes)

        if (mes_int == 10):  # For 1st field campaign in Morocco only data from 2nd Sept to 1st Oct
            end_day = 1
        else:
            end_day = monthrange(2019, mes_int)[
                1]  # Monthrange returns weekday of first day of the month and number of days in month, for the specified year and month.

        for i in range(day_study_s, (end_day + 1)):
            dia = "%02d" % (i)
            dia_int = int(dia)
            path_dia = '/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/original_files/csat1m/2019' + mes + dia
            if (
                    dia_int < 2 and mes_int == 9):  # For 1st field campaign in Morocco only data from 2nd Sept to 1st Oct
                continue

            print(path_dia)

            for j in range(hour_study_s, (hour_study_e + 1)):
                hora = "%02d" % (j)
                hora_int = int(hora)
                name = path_dia + '/SonicData_2019' + mes + dia + '_' + hora + '00.dat'

                if (mes_int == 10 and dia_int == 1 and hora_int > 8):
                    # Last file 1st Oct at 8UTC
                    break
                elif (mes_int == 9 and dia_int == 2 and hora_int < 20) or (
                        mes_int == 9 and dia_int == 3 and hora_int == 11) or (
                        mes_int == 9 and dia_int == 4 and hora_int > 16) or (
                        mes_int == 9 and dia_int == 5 and hora_int < 9) or (
                        mes_int == 9 and dia_int == 5 and hora_int == 10) or (
                        mes_int == 9 and dia_int == 12 and hora_int == 19) or (
                        mes_int == 9 and dia_int == 29 and hora_int == 10):
                    # Start from 2nd Sept from 19 local time (18UTC) --> file SonicData_20190902_2000.dat
                    # skip file 3/9/2019 at 11h
                    continue

                elif (mes_int == 9 and dia_int == 3 and hora_int == 16):
                    name2 = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/original_files/datalogger2/20190903/SonicData_2019-09-03_11-36-32.4545.dat'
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
                    name3 = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/original_files/datalogger2/20190903/SonicData_2019-09-03_11-36-32.4546.dat'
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
                                  0:163308]  # data of 4th Sep from 13:00:00 UTC to 13:54:34 UTC before synchronization
                    after_sync = data_datalogger2.iloc[
                                 163308:]  # data of 4th Sep from 13:54:01 UTC to 14:00:00 UTC after synchronization
                    data_datalogger2 = before_sync

                elif (mes_int == 9 and dia_int == 4 and hora_int == 15):
                    data_datalogger2 = after_sync
                    data7_datalogger2 = readTob1.read(name)
                    print(name)
                    data_datalogger2 = data_datalogger2.append(data7_datalogger2)

                elif (mes_int == 9 and dia_int == 7 and hora_int == 11):
                    data_datalogger2 = readTob1.read(name)
                    print(name)
                    print(data_datalogger2.shape[0])
                    data_datalogger2 = data_datalogger2.drop(
                        data_datalogger2.index[16749:16950])  # Remove repeated timesteps

                elif (mes_int == 9 and dia_int == 9 and hora_int == 12):
                    data_datalogger2 = readTob1.read(name)
                    print(name)
                    print(data_datalogger2.shape[0])
                    data_datalogger2 = data_datalogger2.drop(
                        data_datalogger2.index[71902:71928])  # Remove repeated timesteps

                elif (mes_int == 9 and dia_int == 13 and hora_int == 5):
                    data_datalogger2 = readTob1.read(name)
                    print(name)
                    print(data_datalogger2.shape[0])
                    data_datalogger2 = data_datalogger2.drop(
                        data_datalogger2.index[146657:146658])  # Remove repeated timesteps

                elif (mes_int == 9 and dia_int == 16 and hora_int == 9):
                    data_datalogger2 = readTob1.read(name)
                    print(name)
                    print(data_datalogger2.shape[0])
                    data_datalogger2 = data_datalogger2.drop(
                        data_datalogger2.index[101755:101756])  # Remove repeated timesteps

                elif (mes_int == 9 and dia_int == 16 and hora_int == 11):
                    data_datalogger2 = readTob1.read(name)
                    print(name)
                    print(data_datalogger2.shape[0])
                    data_datalogger2 = data_datalogger2.drop(
                        data_datalogger2.index[126854:126880])  # Remove repeated timesteps

                elif (mes_int == 9 and dia_int == 18 and hora_int == 10):
                    data_datalogger2 = readTob1.read(name)
                    print(name)
                    print(data_datalogger2.shape[0])
                    data_datalogger2 = data_datalogger2.drop(
                        data_datalogger2.index[101853:101954])  # Remove repeated timesteps

                elif (mes_int == 9 and dia_int == 21 and hora_int == 10):
                    data_datalogger2 = readTob1.read(name)
                    print(name)
                    print(data_datalogger2.shape[0])
                    data_datalogger2 = data_datalogger2.drop(
                        data_datalogger2.index[116951:116977])  # Remove repeated timesteps

                elif (mes_int == 9 and dia_int == 23 and hora_int == 2):
                    data_datalogger2 = readTob1.read(name)
                    print(name)
                    print(data_datalogger2.shape[0])
                    data_datalogger2 = data_datalogger2.drop(
                        data_datalogger2.index[146706:146707])  # Remove repeated timesteps

                elif (mes_int == 9 and dia_int == 24 and hora_int == 15):
                    data_datalogger2 = readTob1.read(name)
                    print(name)
                    print(data_datalogger2.shape[0])
                    data_datalogger2 = data_datalogger2.drop(
                        data_datalogger2.index[12049:12050])  # Remove repeated timesteps

                elif (mes_int == 9 and dia_int == 25 and hora_int == 8):
                    data_datalogger2 = readTob1.read(name)
                    print(name)
                    print(data_datalogger2.shape[0])
                    data_datalogger2 = data_datalogger2.drop(
                        data_datalogger2.index[158006:158157])  # Remove repeated timesteps

                elif (mes_int == 9 and dia_int == 26 and hora_int == 10):
                    data_datalogger2 = readTob1.read(name)
                    print(name)
                    print(data_datalogger2.shape[0])
                    data_datalogger2 = data_datalogger2.drop(
                        data_datalogger2.index[26999:27000])  # Remove repeated timesteps

                elif (mes_int == 9 and dia_int == 28 and hora_int == 16):
                    data_datalogger2 = readTob1.read(name)
                    print(name)
                    print(data_datalogger2.shape[0])
                    data_datalogger2 = data_datalogger2.drop(
                        data_datalogger2.index[27000:27001])  # Remove repeated timesteps

                elif (mes_int == 9 and dia_int == 29 and hora_int == 11):
                    data_datalogger2 = readTob1.read(name)
                    print(name)
                    print(data_datalogger2.shape[0])
                    data_datalogger2 = data_datalogger2.drop(
                        data_datalogger2.index[183657:183733])  # Remove repeated timesteps

                else:
                    data_datalogger2 = readTob1.read(name)
                    print(name)

                data_datalogger2['Date'] = data_datalogger2['SECONDS'] + (
                        data_datalogger2['NANOSECONDS'] / 10 ** 9)  # sum of seconds and nanoseconds
                data_datalogger2['Date'] = pd.to_datetime((data_datalogger2['Date'] * 1000),
                                                          unit='ms') + dt  # Convert the column of seconds in date
                print(data_datalogger2.shape[0])
                data_datalogger2 = data_datalogger2.set_index('Date',
                                                              inplace=False)  # setting column 'date' as index column
                data_datalogger2 = data_datalogger2.reindex(
                    pd.date_range(start=data_datalogger2.index[0], end=data_datalogger2.index[-1],
                                  freq='20L'))  # Filling the gaps with NaN

                if (mes_int == 9 and dia_int == 2 and hora_int > 19) or (mes_int == 9 and dia_int == 3) or (
                        mes_int == 9 and dia_int == 4 and hora_int < 15):  # This is to adjust the data before 4th Sept 13:52:28 UTC and synchronize the timestamp with the compact
                    # After this time compact and datalogger were synchronized automatically by an ethernet cable
                    data_datalogger2.index = data_datalogger2.index - timedelta(seconds=34)

                if (mes_int == 9 and dia_int == 2) or (
                        mes_int == 9 and dia_int == 3 and hora_int < 17):  # Between 2nd Sept 20h and 3rd Sept 16:31h timestamp was in local time
                    data_datalogger2.index = data_datalogger2.index.tz_localize('Africa/Casablanca')
                    data_datalogger2.index = data_datalogger2.index.tz_convert('UTC')
                else:  # From 3rd Sept 17UTC all the files have the timestamp in UTC
                    data_datalogger2.index = data_datalogger2.index.tz_localize('UTC')

                data_datalogger2.index = data_datalogger2.index - timedelta(
                    seconds=0.02)  # This is because there is a delay of 0.02s between the CSAT3B measurement and the output of datalogger

                # Here we change u by v and v by -u
                if x == 1:
                    Ux_CSAT3B_aux = pd.DataFrame(
                        {"Ux_CSAT3B_1": (data_datalogger2.Uy_CSAT3B_1), "Ux_CSAT3B_2": (data_datalogger2.Uy_CSAT3B_2)})
                    Ux_CSAT3B = Ux_CSAT3B.append(Ux_CSAT3B_aux)


                elif x == 2:
                    Uy_CSAT3B_aux = pd.DataFrame({"Uy_CSAT3B_1": (-data_datalogger2.Ux_CSAT3B_1),
                                                  "Uy_CSAT3B_2": (-data_datalogger2.Ux_CSAT3B_2)})
                    Uy_CSAT3B = Uy_CSAT3B.append(Uy_CSAT3B_aux)

                elif x == 3:
                    Uz_CSAT3B_aux = data_datalogger2[['Uz_CSAT3B_1', 'Uz_CSAT3B_2']]
                    Uz_CSAT3B = Uz_CSAT3B.append(Uz_CSAT3B_aux)

                elif x == 4:
                    SonTemp_CSAT3B_aux = data_datalogger2[['SonTemp_CSAT3B_1', 'SonTemp_CSAT3B_2']]
                    SonTemp_CSAT3B = SonTemp_CSAT3B.append(SonTemp_CSAT3B_aux)

                elif x == 5:
                    Diag_CSAT3B_aux = data_datalogger2[['Diag_CSAT3B_1', 'Diag_CSAT3B_2']]
                    Diag_CSAT3B = Diag_CSAT3B.append(Diag_CSAT3B_aux)

                # datalogger2 = datalogger2.append(data_datalogger2)

    del data_datalogger2
    # I have completed the gaps in the hourly files with nans but I want also to fill with nans the gaps between the different files starting 2nd sept at 00:00:00.00h until 1st october at 23:59:59.98h
    time_2 = pd.date_range('20190902 00:00:00.00', '20191001 23:59:59.98', tz='UTC', freq='20L')
    # time_2 = pd.date_range('20190902 17:59:26.00', '20191001 08:00:00.00', tz='UTC', freq='20L')

    if x == 1:
        mydata = Ux_CSAT3B.reindex(
            pd.date_range(start=time_2[0], end=time_2[-1], freq='20L'))  # Filling the gaps with NaN
        del Ux_CSAT3B
        # We look for the timestamps when all the variables are nan, first at 3m and then at 1m
        timestamp_nan = []
        timestamp_nan.append(
            (mydata[mydata['Ux_CSAT3B_1'].isna()].index).difference(mydata[mydata['Ux_CSAT3B_2'].isna()].index))
        timestamp_nan.append(
            (mydata[mydata['Ux_CSAT3B_2'].isna()].index).difference(mydata[mydata['Ux_CSAT3B_1'].isna()].index))
        # We save timestamps in which at one level the value was a nan but not in the other height
        all_nan_timestamps = timestamp_nan[0].append(timestamp_nan[1])
        del timestamp_nan
        # We put a nan in u01, v01, w01 and tson01 when at 3m there was a nan
        mydata.loc[all_nan_timestamps] = np.nan
    elif x == 2:
        mydata = Uy_CSAT3B.reindex(
            pd.date_range(start=time_2[0], end=time_2[-1], freq='20L'))  # Filling the gaps with NaN
        del Uy_CSAT3B
        # We look for the timestamps when all the variables are nan, first at 3m and then at 1m
        timestamp_nan = []
        timestamp_nan.append(
            (mydata[mydata['Uy_CSAT3B_1'].isna()].index).difference(mydata[mydata['Uy_CSAT3B_2'].isna()].index))
        timestamp_nan.append(
            (mydata[mydata['Uy_CSAT3B_2'].isna()].index).difference(mydata[mydata['Uy_CSAT3B_1'].isna()].index))
        # We save timestamps in which at one level the value was a nan but not in the other height
        all_nan_timestamps = timestamp_nan[0].append(timestamp_nan[1])
        del timestamp_nan
        # We put a nan in u01, v01, w01 and tson01 when at 3m there was a nan
        mydata.loc[all_nan_timestamps] = np.nan
    elif x == 3:
        mydata = Uz_CSAT3B.reindex(
            pd.date_range(start=time_2[0], end=time_2[-1], freq='20L'))  # Filling the gaps with NaN
        del Uz_CSAT3B
        # We look for the timestamps when all the variables are nan, first at 3m and then at 1m
        timestamp_nan = []
        timestamp_nan.append(
            (mydata[mydata['Uz_CSAT3B_1'].isna()].index).difference(mydata[mydata['Uz_CSAT3B_2'].isna()].index))
        timestamp_nan.append(
            (mydata[mydata['Uz_CSAT3B_2'].isna()].index).difference(mydata[mydata['Uz_CSAT3B_1'].isna()].index))
        # We save timestamps in which at one level the value was a nan but not in the other height
        all_nan_timestamps = timestamp_nan[0].append(timestamp_nan[1])
        del timestamp_nan
        # We put a nan in u01, v01, w01 and tson01 when at 3m there was a nan
        mydata.loc[all_nan_timestamps] = np.nan
    elif x == 4:
        mydata = SonTemp_CSAT3B.reindex(
            pd.date_range(start=time_2[0], end=time_2[-1], freq='20L'))  # Filling the gaps with NaN
        del SonTemp_CSAT3B
        # We look for the timestamps when all the variables are nan, first at 3m and then at 1m
        timestamp_nan = []
        timestamp_nan.append((mydata[mydata['SonTemp_CSAT3B_1'].isna()].index).difference(
            mydata[mydata['SonTemp_CSAT3B_2'].isna()].index))
        timestamp_nan.append((mydata[mydata['SonTemp_CSAT3B_2'].isna()].index).difference(
            mydata[mydata['SonTemp_CSAT3B_1'].isna()].index))
        # We save timestamps in which at one level the value was a nan but not in the other height
        all_nan_timestamps = timestamp_nan[0].append(timestamp_nan[1])
        del timestamp_nan
        # We put a nan in u01, v01, w01 and tson01 when at 3m there was a nan
        mydata.loc[all_nan_timestamps] = np.nan
    elif x == 5:
        mydata = Diag_CSAT3B.reindex(
            pd.date_range(start=time_2[0], end=time_2[-1], freq='20L'))  # Filling the gaps with NaN
        del Diag_CSAT3B

    # datalogger2 = datalogger2.reindex(pd.date_range(start=datalogger2.index[0], end=datalogger2.index[-1], freq='20L'))  #Filling the gaps with NaN

    return mydata
