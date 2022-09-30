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
            day_study_s=4
            end_day=21

        for i in range(day_study_s, (end_day+1)):
            dia = "%02d" % (i)
            dia_int = int(dia)
            path_dia = '/esarchive/scratch/cgonzal6/FRAGMENT_JORDAN/data_organized/original_files/datalogger1/2022' + mes + dia
            print(path_dia)
            if k==9 and i==4:
                hour_study_s = 14
            else:
                hour_study_s = 0
            if k==9 and i==21:
                hour_study_e=12
            else:
                hour_study_e = 23

            for j in range(hour_study_s, (hour_study_e + 1)):
                if k == 9 and i == 13 and j == 13:
                    continue
                if (i==5 and j>7) or (i==6 and j<14):
                    continue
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

                #From 3rd Sept 17UTC all the files have the timestamp in UTC
                data_datalogger1.index = data_datalogger1.index.tz_localize('UTC')
                data_datalogger1 = data_datalogger1.reindex(pd.date_range(start=data_datalogger1.index[0], end=data_datalogger1.index[-1], freq='1s'))  # Filling the gaps with NaN
                datalogger1 = datalogger1.append(data_datalogger1)


    # I have completed the gaps in the hourly files with nans but I want also to fill with nans also the hourly gaps
    datalogger1 = datalogger1.reindex(pd.date_range(start=datalogger1.index[0], end=datalogger1.index[-1], freq='1s'))  #Filling the gaps with NaN
    n_samples = {'name': names_files, 'N_samples': N_samples}
    n_samples = pd.DataFrame(n_samples)
    return n_samples, datalogger1

n_samples, datalogger1 = load_Tabla_1_sec(mes_study_s=9,mes_study_e=9,day_study_s=4,end_day=21)
datalogger1=datalogger1.loc['2022-09-04 13:00:00':'2022-09-12 11:00:00']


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
#path_folder="/ntfs/c/Documents and Settings/bscuser/Desktop/iceland_campaign/datalogger1/plots/"
path_folder = '/home/Earth/cgonzal6/Documents/Cristina/jordan/Graphs/'
plot_windsonic(datalogger1,2,path_folder, "windsonic_4_21sep.jpg")
plot_temp_asp(datalogger1,2,path_folder,"temp_asp_4_21sep.jpg")
plot_temp_rh_wv(datalogger1,2,path_folder,"temp_rh_wv_4_21sep.jpg")
plot_rain(datalogger1,2,path_folder,"rain_4_21sepp.jpg")
plot_pressure(datalogger1,2,path_folder,"pressure_4_21sep.jpg")
plot_dataloggertemp_bat(datalogger1,2,path_folder,"datalogger_temp_4_21sep.jpg")
plot_radiometer(datalogger1,2,path_folder,"radiometer_4_21sep.jpg")
plot_NRO1TK(datalogger1,2,path_folder,"NR01TK_4_21sep.jpg")

datalogger1=datalogger1.loc['2021-06-01 12:27:00':'2021-06-02 06:00:00']
datalogger1_avg1min = datalogger1.resample('60s', label='left').mean()

name='/home/Earth/cgonzal6/Documents/Cristina/tests_fidas/TESTS_MAY2021/sonic1_20210526-143000.dat'
pd.read_csv(name, sep='\t', header=openNone, skiprows=[0], parse_dates={'Date': [0, 1]})



def load_csat3b(mes_study_s,mes_study_e,day_study_s,end_day):

    csat3b_complete = pd.DataFrame() #To create an empty data frame

    for k in range(mes_study_s, (mes_study_e +1)):
        mes = "%02d" % (k)
        mes_int = int(mes)
        if k==9:
            day_study_s=1
            end_day=5

        for i in range(day_study_s, (end_day+1)):
            dia = "%02d" % (i)
            dia_int = int(dia)
            path_dia = '/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/original_files/csat2m/2021' + mes + dia+'/'
            print(path_dia)
            all_files=os.listdir(path_dia)
            all_files.sort()
            for name_file in all_files:
                if name_file.endswith(".dat"):
                    print(name_file)
                    f = open((path_dia + name_file), "rb")
                    a = f.seek(0, os.SEEK_END)
                    nlines = int(a / (4 * 7))  # 7 est le nombre de voies
                    f.seek(0, os.SEEK_SET)
                    data_raw = struct.unpack("f" * int(7 * nlines), f.read(4 * 7 * int(nlines)))

                    test = np.asarray(data_raw, dtype=np.float)
                    csat3b = pd.DataFrame(test.reshape(7, int(nlines), order='F').copy().transpose())
                    csat3b.columns = ['Date', 'u', 'v', 'w', 'tson', 'flag', 'index']
                    csat3b['Date'] = (csat3b['Date'] / 10000000000000000) + int(name_file[23:33])
                    csat3b['Date'] = pd.to_datetime((csat3b['Date']), unit='s')
                    csat3b = csat3b.set_index('Date', inplace=False)  # setting column 'date' as index column
                    csat3b.index = csat3b.index.tz_localize('UTC')
                    csat3b_complete=csat3b_complete.append(csat3b)
    return csat3b_complete

csat3b_complete=load_csat3b(mes_study_s=8,mes_study_e=8,day_study_s=11,end_day=11)


csat3b_2sec = csat3b_complete.resample('1S',label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
csat3b_2sec['U'] = np.sqrt((csat3b_2sec.u) ** 2 + (csat3b_2sec.v) ** 2 + (csat3b_2sec.w) ** 2)

csat3b_2sec=csat3b_2sec.loc['2021-08-11 17:16:00':'2021-08-11 18:15:45']
csat3b_2sec = csat3b_2sec.reindex(pd.date_range(start=csat3b_2sec.index[0], end=csat3b_2sec.index[-1], freq='2s'))  # Filling the gaps with NaN



csat3b_2sec=csat3b_2sec.loc['2021-08-11 13:30:02':'2021-08-11 18:15:45']
csat3b_2sec = csat3b_2sec.reindex(pd.date_range(start=csat3b_2sec.index[0], end=csat3b_2sec.index[-1], freq='2s'))  # Filling the gaps with NaN





datalogger1_part=datalogger1.loc['2021-08-11 17:16:00':'2021-08-11 18:15:45']
datalogger1_part = datalogger1_part.reindex(pd.date_range(start=datalogger1_part.index[0], end=datalogger1_part.index[-1], freq='2s'))  # Filling the gaps with NaN


datalogger_time_shif=datalogger1
datalogger_time_shif.index=datalogger_time_shif.index- timedelta(seconds=8)


datalogger1_part_shift=datalogger_time_shif.loc['2021-08-11 17:16:00':'2021-08-11 18:15:45']
datalogger1_part_shift = datalogger1_part_shift.reindex(pd.date_range(start=datalogger1_part_shift.index[0], end=datalogger1_part_shift.index[-1], freq='2s'))  # Filling the gaps with NaN


datalogger1_part_shift.WS_ms_3.corr(csat3b_2sec.U)

csat3b_2sec=csat3b_2sec.loc['2021-08-11 18:52:09':'2021-08-11 23:59:59']
csat3b_2sec = csat3b_2sec.reindex(pd.date_range(start=csat3b_2sec.index[0], end=csat3b_2sec.index[-1], freq='2s'))  # Filling the gaps with NaN
datalogger1_part=datalogger1.loc['2021-08-11 18:52:09':'2021-08-11 23:59:59']
datalogger1_part = datalogger1_part.reindex(pd.date_range(start=datalogger1_part.index[0], end=datalogger1_part.index[-1], freq='2s'))  # Filling the gaps with NaN
