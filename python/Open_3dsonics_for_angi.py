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
from plots_data_datalogger1_Iceland import plot_windsonic, plot_rain, plot_radiometer, plot_temp_asp,plot_pressure,plot_temp_rh_wv,plot_NRO1TK,plot_dataloggertemp_bat


def load_Tabla_2_sec(x,mes_study_s,mes_study_e,day_study_s,end_day):
    # Pay attention, we have to specify x. In this case it is specified outside
    # x=1 means we process Ux_CSAT3B_1 & Ux_CSAT3B_2
    # x=2 means we process Uy_CSAT3B_1 & Uy_CSAT3B_2
    # x=3 means we process Uz_CSAT3B_1 & Uz_CSAT3B_2
    # x=4 means we process SonTemp_CSAT3B_1 & SonTemp_CSAT3B_2
    # x=5 means we process Diag_CSAT3B_1 & Diag_CSAT3B_2

    # Whole campaign from 2/09/2019 18UTC to 1/10/2019 8UTC
    # First we have to subtract 1h from the timestamp of files from 2nd Sept 2019 19h to 3rd Sept 2019 16:31h (local time) to convert to UTC
    mes_study_s = 9  # 9=sept 10=oct s:start e:end
    mes_study_e = 10
    day_study_s = 1  # This means data should start be reading from 1st Sept. but later in the code there is a restriction to start from 2nd Sept at 18UTC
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
            path_dia = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/original_files/datalogger2/2019' + mes + dia
            print(path_dia)

            for j in range(hour_study_s, (hour_study_e + 1)):
                hora = "%02d" % (j)
                hora_int = int(hora)
                name = path_dia + '/SonicData_2019' + mes + dia + '_' + hora + '00.dat'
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

    if x == 1:
        mydata = Ux_CSAT3B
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
        mydata = Uy_CSAT3B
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
        mydata = Uz_CSAT3B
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
        mydata = SonTemp_CSAT3B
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
        mydata = Diag_CSAT3B
        del Diag_CSAT3B

    # datalogger2 = datalogger2.reindex(pd.date_range(start=datalogger2.index[0], end=datalogger2.index[-1], freq='20L'))  #Filling the gaps with NaN

    return mydata


dataframe = load_Tabla_2_sec(x,mes_study_s,mes_study_e,day_study_s,end_day)

