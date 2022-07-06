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

#end_day = monthrange(2019, mes_int)[1]  # Monthrange returns weekday of first day of the month and number of days in month, for the specified year and month.


def load_Tabla_1_sec(mes_study_s,mes_study_e,day_study_s,end_day):

    # Our datalogger has as a reference to the timestamp 1/1/1990 instead of 1970
    dt = datetime(1990, 1, 1) - datetime(1970, 1, 1) #This is to transform the timestamp of the binary file
    datalogger1 = pd.DataFrame() #To create an empty data frame
    N_samples = []
    names_files = []


    for k in range(mes_study_s, (mes_study_e +1)):
        mes = "%02d" % (k)
        mes_int = int(mes)
        if k==9:
            day_study_s=1
            end_day=5

        for i in range(day_study_s, (end_day+1)):
            dia = "%02d" % (i)
            dia_int = int(dia)
            path_dia = '/home/Earth/cgonzal6/Desktop/test_data_bcn'
            print(path_dia)
            if k==5 and i==19:
                hour_study_s = 10
                hour_study_e = 23
            else:
                hour_study_s = 0
            if k==5 and i==20:
                hour_study_e = 7

            for j in range(hour_study_s, (hour_study_e + 1)):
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
                data_datalogger1 = data_datalogger1.reindex(pd.date_range(start=data_datalogger1.index[0], end=data_datalogger1.index[-1], freq='1s'))  # Filling the gaps with NaN

                #From 3rd Sept 17UTC all the files have the timestamp in UTC
                data_datalogger1.index = data_datalogger1.index.tz_localize('UTC')

                datalogger1 = datalogger1.append(data_datalogger1)


    # I have completed the gaps in the hourly files with nans but I want also to fill with nans also the hourly gaps
    datalogger1 = datalogger1.reindex(pd.date_range(start=datalogger1.index[0], end=datalogger1.index[-1], freq='1s'))  #Filling the gaps with NaN
    n_samples = {'name': names_files, 'N_samples': N_samples}
    n_samples = pd.DataFrame(n_samples)
    return n_samples, datalogger1

n_samples, datalogger1 = load_Tabla_1_sec(mes_study_s=5,mes_study_e=5,day_study_s=19,end_day=20)

raw_data=pd.DataFrame()
raw_data['BP_mbar']=datalogger1.BP_mbar
raw_data['WS_04m_ms']=datalogger1.WS_ms_1
raw_data['WS_08m_ms']=datalogger1.WS_ms_2
raw_data['WS_2m_ms']=datalogger1.WS_ms_3
raw_data['WS_5m_ms']=datalogger1.WS_ms_4
raw_data['WS_10m_ms']=datalogger1.WS_ms_5


raw_data.to_csv('/home/Earth/cgonzal6/Documents/Cristina/iceland/Graphs/raw_meteo_data_Iceland.csv')
df = pd.read_csv('/home/Earth/cgonzal6/Documents/Cristina/iceland/Graphs/raw_meteo_data_Iceland.csv')
#path_dia = '/home/Earth/cgonzal6/Documents/Cristina/tests_fidas/TESTS_MAY2021/Datalogger1/'
path_folder="/home/Earth/cgonzal6/Desktop/test_data_bcn/graphs/"

plot_windsonic(datalogger1,2,path_folder, "windsonic_19_20may.jpg")
plot_temp_asp(datalogger1,2,path_folder,"temp_asp_19_20may.jpg")
plot_temp_rh_wv(datalogger1,2,path_folder,"temp_rh_wv_19_20may.jpg")
plot_rain(datalogger1,2,path_folder,"rain_19_20may.jpg")
plot_pressure(datalogger1,2,path_folder,"pressure_19_20may.jpg")
plot_dataloggertemp_bat(datalogger1,2,path_folder,"datalogger_temp_19_20may.jpg")
plot_radiometer(datalogger1,2,path_folder,"radiometer_19_20may.jpg")
plot_NRO1TK(datalogger1,2,path_folder,"NR01TK_19_20may.jpg")

datalogger1=datalogger1.loc['2021-06-01 12:27:00':'2021-06-02 06:00:00']
datalogger1_avg1min = datalogger1.resample('60s', label='left').mean()

name='/home/Earth/cgonzal6/Documents/Cristina/tests_fidas/TESTS_MAY2021/sonic1_20210526-143000.dat'
pd.read_csv(name, sep='\t', header=openNone, skiprows=[0], parse_dates={'Date': [0, 1]})

