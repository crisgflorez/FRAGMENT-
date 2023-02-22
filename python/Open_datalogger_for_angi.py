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


def load_Tabla_1_sec(mes_study_s,mes_study_e,day_study_s,end_day):
    #This is to read all files within a time period
    #mes_study_s represents the month of start
    #mes_study_e represents the month of end
    #day_study_s represents the day of start
    #end_day represents the day of the end

    # Our datalogger has as a reference to the timestamp 1/1/1990 instead of 1970
    dt = datetime(1990, 1, 1) - datetime(1970, 1, 1) #This is to transform the timestamp of the binary file
    datalogger1 = pd.DataFrame() #To create an empty data frame

    for k in range(mes_study_s, (mes_study_e +1)):
        mes = "%02d" % (k)
        mes_int = int(mes)

        for i in range(day_study_s, (end_day+1)):
            dia = "%02d" % (i)
            dia_int = int(dia)
            #Now you need to indicate the path where you have the files
            path_dia = '/esarchive/scratch/cgonzal6/FRAGMENT_JORDAN/data_organized/original_files/datalogger1/2022' + mes + dia
            print(path_dia)


            if k==9 and i==4: #this has to be adapted depending on the first month (k) and day (i) when you have data
                hour_study_s = 14  #this has to be adapted depending on the first hour when you have data
            else:
                hour_study_s = 0

            if k==9 and i==21:  #this has to be adapted depending on the last month and day when you have data
                hour_study_e=12 #this has to be adapted depending on the last hour when you have data
            else:
                hour_study_e = 23

            for j in range(hour_study_s, (hour_study_e + 1)):
                hora = "%02d" % (j)
                hora_int=int(hora)
                name = path_dia + '/Tabla_1_sec_2022' + mes + dia + '_' + hora + '00.dat'

                data_datalogger1 = readTob1.read(name)
                print(name)

                data_datalogger1.rename(columns={'SECONDS': 'Date'}, inplace=True) # change the name of the columns

                data_datalogger1['Date'] = pd.to_datetime(data_datalogger1['Date'], unit='s') + dt # Convert date to date time object and add the 20 years of difference
                print(data_datalogger1.shape[0])

                data_datalogger1 = data_datalogger1.set_index('Date', inplace=False)  # setting column 'date' as index column

                #From 3rd Sept 17UTC all the files have the timestamp in UTC
                data_datalogger1.index = data_datalogger1.index.tz_localize('UTC')
                data_datalogger1 = data_datalogger1.reindex(pd.date_range(start=data_datalogger1.index[0], end=data_datalogger1.index[-1], freq='1s'))  # Filling the gaps with NaN
                datalogger1 = datalogger1.append(data_datalogger1)


    # I have completed the gaps in the hourly files with nans but I want also to fill with nans also the hourly gaps
    datalogger1 = datalogger1.reindex(pd.date_range(start=datalogger1.index[0], end=datalogger1.index[-1], freq='1s'))  #Filling the gaps with NaN
    return datalogger1

datalogger1 = load_Tabla_1_sec(mes_study_s=9,mes_study_e=9,day_study_s=4,end_day=21)