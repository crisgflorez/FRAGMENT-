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
from plots_data_datalogger1_Iceland import plot_windsonic, plot_rain, plot_radiometer, plot_temp_asp,plot_pressure,plot_temp_rh_wv,plot_NRO1TK,plot_dataloggertemp_bat

def load_Tabla_1_sec(mes_study_s,mes_study_e,day_study_s,end_day):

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
            path_dia = '/home/Earth/cgonzal6/Documents/Cristina/tests_fidas/TESTS_MAY2021/Datalogger1/'
            print(path_dia)
            hour_study_s = 0
            hour_study_e = 23

            for j in range(hour_study_s, (hour_study_e + 1)):
                hora = "%02d" % (j)
                hora_int=int(hora)
                name = path_dia + 'Tabla_1_sec_2021' + mes + dia + '_' + hora + '00.dat'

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
                data_datalogger1 = data_datalogger1.reindex(pd.date_range(start=data_datalogger1.index[0], end=data_datalogger1.index[-1], freq='1s'))  # Filling the gaps with NaN

                #From 3rd Sept 17UTC all the files have the timestamp in UTC
                data_datalogger1.index = data_datalogger1.index.tz_localize('UTC')

                datalogger1 = datalogger1.append(data_datalogger1)


    # I have completed the gaps in the hourly files with nans but I want also to fill with nans also the hourly gaps
    datalogger1 = datalogger1.reindex(pd.date_range(start=datalogger1.index[0], end=datalogger1.index[-1], freq='1s'))  #Filling the gaps with NaN
    n_samples = {'name': names_files, 'N_samples': N_samples}
    n_samples = pd.DataFrame(n_samples)
    return n_samples, datalogger1

n_samples, datalogger1 = load_Tabla_1_sec(mes_study_s=5,mes_study_e=5,day_study_s=4,end_day=11)

path_folder="/home/Earth/cgonzal6/Documents/Cristina/tests_fidas/plots_tests_may2021/"
plot_windsonic(datalogger1,2,path_folder, "windsonic_4_11_may21.jpg")
plot_temp_asp(datalogger1,2,path_folder,"temp_asp_4_11_may21.jpg")
plot_temp_rh_wv(datalogger1,2,path_folder,"temp_rh_wv_4_11_may21.jpg")
plot_rain(datalogger1,2,path_folder,"rain_4_11_may21.jpg")
plot_pressure(datalogger1,2,path_folder,"pressure_4_11_may21.jpg")
plot_dataloggertemp_bat(datalogger1,2,path_folder,"datalogger_temp_4_11_may21.jpg")
plot_radiometer(datalogger1,2,path_folder,"radiometer_4_11_may21.jpg")
plot_NRO1TK(datalogger1,2,path_folder,"NR01TK_4_11_may21.jpg")

datalogger1=datalogger1.loc['2021-06-01 12:27:00':'2021-06-02 06:00:00']
datalogger1_avg1min = datalogger1.resample('60s', label='left').mean()

name='/home/Earth/cgonzal6/Documents/Cristina/tests_fidas/TESTS_MAY2021/sonic1_20210526-143000.dat'
pd.read_csv(name, sep='\t', header=openNone, skiprows=[0], parse_dates={'Date': [0, 1]})

