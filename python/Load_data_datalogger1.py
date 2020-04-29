#!/usr/bin/env python
import pandas as pd
from python_programs import readTob1
import datetime
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
import numpy as np
from calendar import monthrange
import math

##############################################################################################
##Choose between specific time period (x=1) or whole period (x=2)
x = 1

if x == 1:
    # Specify the time period of interest
    #the name of the file reflects the last value in time recorded
    mes_study_s = 9  # 9=sept 10=oct s:start e:end
    mes_study_e = 9
    day_study_s = 1 #Remember to introduce the end day in the function (variable: end_day)
    hour_study_s = 0
    hour_study_e = 23
    #If we want to analyse only 1h we have to put the same value in hour_study_s and hour_study_e

if x == 2:
    # Whole campaign
    mes_study_s = 9  # 9=sept 10=oct s:start e:end
    mes_study_e = 10
    day_study_s = 1
    hour_study_s = 0
    hour_study_e = 23
#################################################################################################


def load_Tabla_1_sec():

    # Our datalogger has as a reference to the timestamp 1/1/1990 instead of 1970
    dt = datetime(1990, 1, 1) - datetime(1970, 1, 1)
    datalogger1 = pd.DataFrame()
    N_sinfiltro = []
    gaps_tot=[]
    neg_count_tot=[]
    ext_count_tot=[]

    for k in range(mes_study_s, (mes_study_e +1)):
        mes = "%02d" % (k)
        mes_int = int(mes)
        if x==1 :
            end_day= 7  #Insert the desirable end date

        if x==2 :
            if (mes_int == 10):  # For 1st field campaign in Morocco only data from 4th Sept to 1st Oct
                end_day=1
            else:
                end_day=monthrange(2019, mes_int)[1]  #Monthrange returns weekday of first day of the month and number of days in month, for the specified year and month.
                # end_day=5


        for i in range(day_study_s, (end_day+1)):
            dia = "%02d" % (i)
            dia_int = int(dia)
            path_dia = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/DATALOGGER1/2019' + mes + dia
            if (dia_int < 4 and mes_int == 9) :  #For 1st field campaign in Morocco only data from 4th Sept to 1st Oct
               continue

            print(path_dia)


            for j in range(hour_study_s, (hour_study_e + 1)):
                hora = "%02d" % (j)
                hora_int=int(hora)
                name = path_dia + '/Tabla_1_sec_2019' + mes + dia + '_' + hora + '00.dat'
                print(name)
                # name = path_dia + '/Tabla_1_sec_2019-09-04_13-30-18.3700.dat'
                if (mes_int == 9 and dia_int == 4 and hora_int ==14) or (mes_int == 9 and dia_int == 19 and hora_int ==20) :
                    #Gap on 4th Sept from 13 to 14 UTC (no file) and file on 19th Sept from 19 to 20 UTC is contained in file 21UTC so don't read 20UTC file
                    continue
                if (mes_int==10 and dia_int == 1 and hora_int > 8) :
                    #Last file 1st Oct at 8UTC
                    break
                data_datalogger1 = readTob1.read(name)
                #print(data_datalogger1.shape[0])
                # change the name of the columns
                data_datalogger1.rename(columns={'SECONDS': 'Date'}, inplace=True)
                #print(len(data_datalogger1))

                # Convert date to date time object and add the 20 years of difference
                data_datalogger1['Date'] = pd.to_datetime(data_datalogger1['Date'], unit='s') + dt
                data_datalogger1 = data_datalogger1.set_index('Date', inplace=False)  # setting column 'date' as index column
                N=data_datalogger1.shape[0]
                data_datalogger1 = data_datalogger1.reindex(pd.date_range(start=data_datalogger1.index[0], end=data_datalogger1.index[-1], freq='1s'))  # Filling the gaps with NaN
                #data_datalogger1 = data_datalogger1.reindex(pd.date_range(start=data_datalogger1.index[0], end=data_datalogger1.index[-1], freq='1s'),fill_value='NANS')  #Filling the gaps with NaN
                #print(data_datalogger1.shape[0])
                gaps=data_datalogger1.isna().sum()[9]
                datalogger1 = datalogger1.append(data_datalogger1)
                N_sinfiltro.append(N)
                gaps_tot.append(gaps)
                #print(datalogger1.shape[0])
                only_neg = [num for num in data_datalogger1.WS_ms_1 if num < 0]
                neg_count = len(only_neg)
                neg_count_tot.append(neg_count)

                only_ext = [num for num in data_datalogger1.WS_ms_1 if num >= 900]
                ext_count = len(only_ext)
                ext_count_tot.append(ext_count)

    # I have completed the gaps in the hourly files with NANS but I want also to fill with NANS2 the hourly gaps
    datalogger1 = datalogger1.reindex(pd.date_range(start=datalogger1.index[0], end=datalogger1.index[-1], freq='1s'))  #Filling the gaps with NaN
    #datalogger1 = datalogger1.reindex(pd.date_range(start=datalogger1.index[0], end=datalogger1.index[-1], freq='1s'),fill_value='NANS2')  # Filling the gaps with NaN
    # neg_wind = datalogger1.loc[datalogger1.loc[:, 'WS_ms_1'] < 0]
    # print(neg_wind)

    # NANS=datalogger1.loc[datalogger1.loc[:,'AirTC']=='NANS']  #Rows where there are NANS
    # NANS2=datalogger1.loc[datalogger1.loc[:,'AirTC']=='NANS2']
    # datalogger1['Number_NANS']=0
    # pd.options.mode.chained_assignment = None #to avoid warning for the next command
    # datalogger1.Number_NANS[datalogger1.loc[:,'AirTC']=='NANS']=1
    # datalogger1['Number_NANS2']=0
    # datalogger1.Number_NANS2[datalogger1.loc[:,'AirTC']=='NANS2']=1

    # # #There are some negative values for the wind and others exceding the normal values so I put a filter to this values
    ## In particular before connecting the instruments to the datalogger WS_ms shows values of -8190 and WindDir_ -8190 & 999


    datalogger1['WS_ms_1'] = np.where(((datalogger1['WS_ms_1'] < 0) | (datalogger1['WS_ms_1'] >= 900)), np.nan, datalogger1['WS_ms_1'])
    datalogger1['WS_ms_2'] = np.where(((datalogger1['WS_ms_2'] < 0) | (datalogger1['WS_ms_2'] >= 900)), np.nan, datalogger1['WS_ms_2'])
    datalogger1['WS_ms_3'] = np.where(((datalogger1['WS_ms_3'] < 0) | (datalogger1['WS_ms_3'] >= 900)), np.nan, datalogger1['WS_ms_3'])
    datalogger1['WS_ms_4'] = np.where(((datalogger1['WS_ms_4'] < 0) | (datalogger1['WS_ms_4'] >= 900)), np.nan, datalogger1['WS_ms_4'])
    datalogger1['WS_ms_5'] = np.where(((datalogger1['WS_ms_5'] < 0) | (datalogger1['WS_ms_5'] >= 900)), np.nan, datalogger1['WS_ms_5'])

    datalogger1['WindDir_1'] = np.where(((datalogger1['WindDir_1'] < 0) | (datalogger1['WindDir_1'] > 360)), np.nan, datalogger1['WindDir_1'])
    datalogger1['WindDir_2'] = np.where(((datalogger1['WindDir_2'] < 0) | (datalogger1['WindDir_2'] > 360)), np.nan, datalogger1['WindDir_2'])
    datalogger1['WindDir_3'] = np.where(((datalogger1['WindDir_3'] < 0) | (datalogger1['WindDir_3'] > 360)), np.nan, datalogger1['WindDir_3'])
    datalogger1['WindDir_4'] = np.where(((datalogger1['WindDir_4'] < 0) | (datalogger1['WindDir_4'] > 360)), np.nan, datalogger1['WindDir_4'])
    datalogger1['WindDir_5'] = np.where(((datalogger1['WindDir_5'] < 0) | (datalogger1['WindDir_5'] > 360)), np.nan, datalogger1['WindDir_5'])



    ### Declination correction = 1.12° W  ± 0.30°  changing by  0.14° E per year
    # Coordinates of meteorological tower in Morocco Latitude: 29,825109ºN Longitude: 5.87356ºW . Model: WMM(2014-2019) Date: 1/09/2019
    datalogger1['WindDir_1'] = datalogger1['WindDir_1'] - 1.12
    datalogger1['WindDir_1'] = np.where((datalogger1['WindDir_1'] < 0), (datalogger1['WindDir_1']+360), datalogger1['WindDir_1'])
    datalogger1['WindDir_2'] = datalogger1['WindDir_2'] - 1.12
    datalogger1['WindDir_2'] = np.where((datalogger1['WindDir_2'] < 0), (datalogger1['WindDir_2']+360), datalogger1['WindDir_2'])
    datalogger1['WindDir_3'] = datalogger1['WindDir_3'] - 1.12
    datalogger1['WindDir_3'] = np.where((datalogger1['WindDir_3'] < 0), (datalogger1['WindDir_3']+360), datalogger1['WindDir_3'])
    datalogger1['WindDir_4'] = datalogger1['WindDir_4'] - 1.12
    datalogger1['WindDir_4'] = np.where((datalogger1['WindDir_4'] < 0), (datalogger1['WindDir_4']+360), datalogger1['WindDir_4'])
    datalogger1['WindDir_5'] = datalogger1['WindDir_5'] - 1.12
    datalogger1['WindDir_5'] = np.where((datalogger1['WindDir_5'] < 0), (datalogger1['WindDir_5']+360), datalogger1['WindDir_5'])

    # Calculation of horizontal components of wind
    datalogger1['U_1'] = -datalogger1['WS_ms_1'] * np.sin(np.radians(datalogger1['WindDir_1'].astype(np.float64)))
    datalogger1['V_1'] = -datalogger1['WS_ms_1'] * np.cos(np.radians(datalogger1['WindDir_1'].astype(np.float64)))
    datalogger1['U_2'] = -datalogger1['WS_ms_2'] * np.sin(np.radians(datalogger1['WindDir_2'].astype(np.float64)))
    datalogger1['V_2'] = -datalogger1['WS_ms_2'] * np.cos(np.radians(datalogger1['WindDir_2'].astype(np.float64)))
    datalogger1['U_3'] = -datalogger1['WS_ms_3'] * np.sin(np.radians(datalogger1['WindDir_3'].astype(np.float64)))
    datalogger1['V_3'] = -datalogger1['WS_ms_3'] * np.cos(np.radians(datalogger1['WindDir_3'].astype(np.float64)))
    datalogger1['U_4'] = -datalogger1['WS_ms_4'] * np.sin(np.radians(datalogger1['WindDir_4'].astype(np.float64)))
    datalogger1['V_4'] = -datalogger1['WS_ms_4'] * np.cos(np.radians(datalogger1['WindDir_4'].astype(np.float64)))
    datalogger1['U_5'] = -datalogger1['WS_ms_5'] * np.sin(np.radians(datalogger1['WindDir_5'].astype(np.float64)))
    datalogger1['V_5'] = -datalogger1['WS_ms_5'] * np.cos(np.radians(datalogger1['WindDir_5'].astype(np.float64)))

    # datalogger1['Wind_speed_1'] = np.sqrt(datalogger1['U_1'] ** 2 + datalogger1['V_1'] ** 2)
    # datalogger1['Wind_direction_1'] = (np.degrees(np.arctan2(datalogger1['U_1'], datalogger1['V_1']))) + 180

    ## In particular before connecting the radiometer to the datalogger SR01Up and SR01Dn show values of -7999; NR01TK 7999; IR01UpCo 8191; IR01DnCo 8191

    datalogger1['SR01Up'] = np.where((datalogger1['SR01Up'] < -2000),np.nan, datalogger1['SR01Up'])
    datalogger1['SR01Dn'] = np.where((datalogger1['SR01Dn'] < -6000), np.nan, datalogger1['SR01Dn'])
    datalogger1['IR01UpCo'] = np.where(((datalogger1['IR01UpCo'] > 7000)|(datalogger1['IR01UpCo'] < -8000)), np.nan, datalogger1['IR01UpCo']) #I also found values <-8000 2019-09-13 04:48:00', '2019-09-16 10:43:00', '2019-09-17 10:03:00', '2019-09-18 09:48:00','2019-09-23 01:48:00', '2019-09-25 10:18:00','2019-10-01 07:59:42', '2019-10-01 07:59:48'
    datalogger1['IR01DnCo'] = np.where(((datalogger1['IR01DnCo'] > 7000)|(datalogger1['IR01DnCo'] < -8000)), np.nan, datalogger1['IR01DnCo'])
    datalogger1['NR01TK'] = np.where(((datalogger1['NR01TK'] > 1000)|(datalogger1['NR01TK'] < -7000)), np.nan, datalogger1['NR01TK'])

    ## In particular before connecting the temp. sensors to the datalogger RTD_C_1 -274.2; RTD_C_2 -240.6; RTD_C_3 -272.9; RTD_C_4 256.2; AirTC -8190
    datalogger1['RTD_C_1'] = np.where(datalogger1['RTD_C_1'] < 0, np.nan, datalogger1['RTD_C_1'])
    datalogger1['RTD_C_2'] = np.where(datalogger1['RTD_C_2'] < 0, np.nan, datalogger1['RTD_C_2'])
    datalogger1['RTD_C_3'] = np.where(datalogger1['RTD_C_3'] < 0, np.nan, datalogger1['RTD_C_3'])
    datalogger1['RTD_C_4'] = np.where(datalogger1['RTD_C_4'] < 0, np.nan, datalogger1['RTD_C_4'])
    datalogger1['AirTC'] = np.where(datalogger1['AirTC'] < 0, np.nan, datalogger1['AirTC'])
    datalogger1['RH'] = np.where(((datalogger1['RH'] < 0)|(datalogger1['RH'] > 100)), 0, datalogger1['RH'])

    ## In particular before connecting the sensors of soil humidity to the datalogger VW_, PA_uS_ -8190
    datalogger1['VW_1'] = np.where(datalogger1['VW_1'] < 0, np.nan, datalogger1['VW_1'])
    datalogger1['PA_uS_1'] = np.where(datalogger1['PA_uS_1'] < -7000, np.nan, datalogger1['PA_uS_1'])
    datalogger1['VW_2'] = np.where(datalogger1['VW_2'] < 0, np.nan, datalogger1['VW_2'])
    datalogger1['PA_uS_2'] = np.where(datalogger1['PA_uS_2'] < -7000, np.nan, datalogger1['PA_uS_2'])
    datalogger1['VW_3'] = np.where(datalogger1['VW_3'] < 0, np.nan, datalogger1['VW_3'])
    datalogger1['PA_uS_3'] = np.where(datalogger1['PA_uS_3'] < -7000, np.nan, datalogger1['PA_uS_3'])

    # ##There are only 2 values where rain>0 and these were artificial (23/09/2019)
    # Rain_dates=datalogger1.index[np.where(datalogger1['Rain_mm_Tot'] > 0)]

    # # Find rows with NaN
    # nan_rows = datalogger1[datalogger1['WS_ms_1'].isnull()]

    return datalogger1

datalogger1=load_Tabla_1_sec()


import plotly.express as px
df = px.data.wind()
fig = px.bar_polar(df, r="frequency", theta="direction",
                   color="strength", template="plotly_dark",
                   color_discrete_sequence= px.colors.sequential.Plasma_r)
fig.show()





numpy.mean(datalogger1['WS_ms_3'])
numpy.max(datalogger1['WS_ms_3'])
import numpy
Max_min_temp1 = datalogger1.resample('D')['RTD_C_1'].agg(['min', 'max'])
Max_min_temp1 = Max_min_temp1.iloc[1:-1,]
numpy.mean(Max_min_temp1)
Max_min_temp2 = datalogger1.resample('D')['RTD_C_2'].agg(['min', 'max'])
Max_min_temp2 = Max_min_temp2.iloc[1:-1,]
numpy.mean(Max_min_temp2)
Max_min_temp3 = datalogger1.resample('D')['RTD_C_3'].agg(['min', 'max'])
Max_min_temp2 = Max_min_temp3.iloc[1:-1,]
numpy.mean(Max_min_temp3)
Max_min_temp4 = datalogger1.resample('D')['RTD_C_4'].agg(['min', 'max'])
Max_min_temp2 = Max_min_temp4.iloc[1:-1,]
numpy.mean(Max_min_temp4)
Max_min_wind3 = datalogger1.resample('D')['WS_ms_3'].agg(['min', 'max'])
Max_min_wind3 = Max_min_wind3.iloc[1:-1,]
numpy.mean(Max_min_wind3)

def daily_csv_sec(datalogger1):
    for k in range(mes_study_s, (mes_study_e +1)):
        mes = "%02d" % (k)
        mes_int = int(mes)
        if (mes_int == 10):  # For 1st field campaign in Morocco only data from 4th Sept to 1st Oct
           end_day = 1
        else:
            end_day = monthrange(2019, mes_int)[1]  # Monthrange returns weekday of first day of the month and number of days in month, for the specified year and month.
            # end_day=5

        for i in range(day_study_s, (end_day+1)):
            dia = "%02d" % (i)
            dia_int = int(dia)
            if (dia_int < 4 and mes_int == 9) :  #For 1st field campaign in Morocco only data from 4th Sept to 1st Oct
               continue

            if (mes_int == 10 and dia_int == 1):
               hora_f= ' 08:00:00'  # Last file 4th Sept at 8UTC
            else:
               hora_f = ' 23:59:59'

            if (mes_int == 10 and dia_int > 1):
               break # Last file 4th Sept at 8UTC

            datalogger1_day = datalogger1.loc['2019-'+mes+ '-'+ dia + ' 00:00:00':'2019-'+mes+ '-'+ dia + hora_f]
            path_dia = '/scratch/Earth/cgonzal6/M_HAMID/Data_daily_csv_sec/Tabla_1_sec_2019' + mes + dia + '.csv'
            datalogger1_day.to_csv(path_dia, na_rep='NaN',header=['NANOSECONDS', 'RECORD', 'AirTC (ºC)', 'RH (%)', 'SR01Up (W/m²)', 'SR01Dn (W/m²)', 'NR01TK (K)','IR01UpCo (W/m²)', 'IR01DnCo (W/m²)', 'WS_ms_1 (m/s)', 'WindDir_1 (º from N)', 'WS_ms_2 (m/s)', 'WindDir_2 (º from N)','WS_ms_3 (m/s)', 'WindDir_3 (º from N)', 'WS_ms_4 (m/s)', 'WindDir_4 (º from N)', 'WS_ms_5 (m/s)', 'WindDir_5 (º from N)','RTD_C_1 (ºC)', 'RTD_C_2 (ºC)', 'RTD_C_3 (ºC)', 'RTD_C_4 (ºC)', 'Tach_43502_1 (rpm)','Tach_43502_2 (rpm)', 'Tach_43502_3 (rpm)', 'Tach_43502_4 (rpm)', 'VW_1 (fractional)', 'PA_uS_1 (uSec)','VW_2 (fractional)', 'PA_uS_2 (uSec)', 'VW_3 (fractional)', 'PA_uS_3 (uSec)', 'Rain_mm_Tot (mm)', 'BP_mbar (mbar)','CDM1BattV (V)', 'CDM1PTempC1 (ºC)', 'BattV (V)', 'Logger_Temp (ºC)','U_1 (m/s)','V_1 (m/s)', 'U_2 (m/s)', 'V_2 (m/s)', 'U_3 (m/s)', 'V_3 (m/s)','U_4 (m/s)', 'V_4 (m/s)', 'U_5 (m/s)', 'V_5 (m/s)'])  # save data in a csv file

# daily_csv_sec(datalogger1)





def load_Tabla_1_1min(datalogger1):
    datalogger1 = datalogger1.drop(datalogger1.columns[9:19], axis=1)
    datalogger1_minute= datalogger1.resample('1min',label='right').mean() ##1st interval for mean 00:00:00 to 00:00:59 (we assign at this mean the label 00:01:00) 2nd interval from 00:01:00 to 00:01:59 (label 00:02:00)

    datalogger1_minute.insert(loc=9, column='WS_ms_1', value = np.sqrt(datalogger1_minute['U_1']**2 + datalogger1_minute['V_1']**2))
    datalogger1_minute.insert(loc=10, column='WindDir_1',value=(np.degrees(np.arctan2(datalogger1_minute['U_1'],datalogger1_minute['V_1'])))+180)

    datalogger1_minute.insert(loc=11, column='WS_ms_2', value = np.sqrt(datalogger1_minute['U_2']**2 + datalogger1_minute['V_2']**2))
    datalogger1_minute.insert(loc=12, column='WindDir_2',value=(np.degrees(np.arctan2(datalogger1_minute['U_2'],datalogger1_minute['V_2'])))+180)

    datalogger1_minute.insert(loc=13, column='WS_ms_3', value = np.sqrt(datalogger1_minute['U_3']**2 + datalogger1_minute['V_3']**2))
    datalogger1_minute.insert(loc=14, column='WindDir_3',value=(np.degrees(np.arctan2(datalogger1_minute['U_3'],datalogger1_minute['V_3'])))+180)

    datalogger1_minute.insert(loc=15, column='WS_ms_4', value = np.sqrt(datalogger1_minute['U_4']**2 + datalogger1_minute['V_4']**2))
    datalogger1_minute.insert(loc=16, column='WindDir_4',value=(np.degrees(np.arctan2(datalogger1_minute['U_4'],datalogger1_minute['V_4'])))+180)

    datalogger1_minute.insert(loc=17, column='WS_ms_5', value = np.sqrt(datalogger1_minute['U_5']**2 + datalogger1_minute['V_5']**2))
    datalogger1_minute.insert(loc=18, column='WindDir_5',value=(np.degrees(np.arctan2(datalogger1_minute['U_5'],datalogger1_minute['V_5'])))+180)

    return datalogger1_minute

# datalogger1_minute = load_Tabla_1_1min(datalogger1)

def daily_csv_min(datalogger1_minute):
    for k in range(mes_study_s, (mes_study_e +1)):
        mes = "%02d" % (k)
        mes_int = int(mes)
        if (mes_int == 10):  # For 1st field campaign in Morocco only data from 4th Sept to 1st Oct
           end_day = 1
        else:
            end_day = monthrange(2019, mes_int)[1]  # Monthrange returns weekday of first day of the month and number of days in month, for the specified year and month.
            # end_day=5

        for i in range(day_study_s, (end_day+1)):
            dia = "%02d" % (i)
            dia_int = int(dia)
            if (dia_int < 4 and mes_int == 9) :  #For 1st field campaign in Morocco only data from 4th Sept to 1st Oct
               continue

            if (mes_int == 10 and dia_int == 1):
               hora_f= ' 08:00:00'  # Last file 4th Sept at 8UTC
            else:
               hora_f = ' 23:59:59'

            if (mes_int == 10 and dia_int > 1):
               break # Last file 4th Sept at 8UTC

            datalogger1_day = datalogger1_minute.loc['2019-'+mes+ '-'+ dia + ' 00:00:00':'2019-'+mes+ '-'+ dia + hora_f]
            path_dia = '/scratch/Earth/cgonzal6/M_HAMID/Data_daily_csv_1min/Tabla_1_1min_2019' + mes + dia + '.csv'
            datalogger1_day.to_csv(path_dia, na_rep='NaN',header=['NANOSECONDS', 'RECORD', 'AirTC (ºC)', 'RH (%)', 'SR01Up (W/m²)', 'SR01Dn (W/m²)', 'NR01TK (K)','IR01UpCo (W/m²)', 'IR01DnCo (W/m²)', 'WS_ms_1 (m/s)', 'WindDir_1 (º from N)', 'WS_ms_2 (m/s)', 'WindDir_2 (º from N)','WS_ms_3 (m/s)', 'WindDir_3 (º from N)', 'WS_ms_4 (m/s)', 'WindDir_4 (º from N)', 'WS_ms_5 (m/s)', 'WindDir_5 (º from N)','RTD_C_1 (ºC)', 'RTD_C_2 (ºC)', 'RTD_C_3 (ºC)', 'RTD_C_4 (ºC)', 'Tach_43502_1 (rpm)','Tach_43502_2 (rpm)', 'Tach_43502_3 (rpm)', 'Tach_43502_4 (rpm)', 'VW_1 (fractional)', 'PA_uS_1 (uSec)','VW_2 (fractional)', 'PA_uS_2 (uSec)', 'VW_3 (fractional)', 'PA_uS_3 (uSec)', 'Rain_mm_Tot (mm)', 'BP_mbar (mbar)','CDM1BattV (V)', 'CDM1PTempC1 (ºC)', 'BattV (V)', 'Logger_Temp (ºC)','U_1 (m/s)','V_1 (m/s)', 'U_2 (m/s)', 'V_2 (m/s)', 'U_3 (m/s)', 'V_3 (m/s)','U_4 (m/s)', 'V_4 (m/s)', 'U_5 (m/s)', 'V_5 (m/s)'])  # save data in a csv file

# daily_csv_min(datalogger1_minute)


def load_Tabla_1_30min(datalogger1):
    datalogger1 = datalogger1.drop(datalogger1.columns[9:19], axis=1)
    datalogger1_30minute= datalogger1.resample('30min',label='right').mean() ##1st interval for mean 00:00:00 to 00:29:59 (we assign at this mean the label 00:30:00) 2nd interval from 00:30:00 to 00:59:59 (label 01:00:00)

    datalogger1_30minute.insert(loc=9, column='WS_ms_1', value = np.sqrt(datalogger1_30minute['U_1']**2 + datalogger1_30minute['V_1']**2))
    datalogger1_30minute.insert(loc=10, column='WindDir_1',value=(np.degrees(np.arctan2(datalogger1_30minute['U_1'],datalogger1_30minute['V_1'])))+180)

    datalogger1_30minute.insert(loc=11, column='WS_ms_2', value = np.sqrt(datalogger1_30minute['U_2']**2 + datalogger1_30minute['V_2']**2))
    datalogger1_30minute.insert(loc=12, column='WindDir_2',value=(np.degrees(np.arctan2(datalogger1_30minute['U_2'],datalogger1_30minute['V_2'])))+180)

    datalogger1_30minute.insert(loc=13, column='WS_ms_3', value = np.sqrt(datalogger1_30minute['U_3']**2 + datalogger1_30minute['V_3']**2))
    datalogger1_30minute.insert(loc=14, column='WindDir_3',value=(np.degrees(np.arctan2(datalogger1_30minute['U_3'],datalogger1_30minute['V_3'])))+180)

    datalogger1_30minute.insert(loc=15, column='WS_ms_4', value = np.sqrt(datalogger1_30minute['U_4']**2 + datalogger1_30minute['V_4']**2))
    datalogger1_30minute.insert(loc=16, column='WindDir_4',value=(np.degrees(np.arctan2(datalogger1_30minute['U_4'],datalogger1_30minute['V_4'])))+180)

    datalogger1_30minute.insert(loc=17, column='WS_ms_5', value = np.sqrt(datalogger1_30minute['U_5']**2 + datalogger1_30minute['V_5']**2))
    datalogger1_30minute.insert(loc=18, column='WindDir_5',value=(np.degrees(np.arctan2(datalogger1_30minute['U_5'],datalogger1_30minute['V_5'])))+180)

    return datalogger1_30minute

# datalogger1_30minute = load_Tabla_1_30min(datalogger1)

def daily_csv_30min(datalogger1_30minute):
    for k in range(mes_study_s, (mes_study_e +1)):
        mes = "%02d" % (k)
        mes_int = int(mes)
        if (mes_int == 10):  # For 1st field campaign in Morocco only data from 4th Sept to 1st Oct
           end_day = 1
        else:
            end_day = monthrange(2019, mes_int)[1]  # Monthrange returns weekday of first day of the month and number of days in month, for the specified year and month.
            # end_day=5

        for i in range(day_study_s, (end_day+1)):
            dia = "%02d" % (i)
            dia_int = int(dia)
            if (dia_int < 4 and mes_int == 9) :  #For 1st field campaign in Morocco only data from 4th Sept to 1st Oct
               continue

            if (mes_int == 10 and dia_int == 1):
               hora_f= ' 08:00:00'  # Last file 4th Sept at 8UTC
            else:
               hora_f = ' 23:59:59'

            if (mes_int == 10 and dia_int > 1):
               break # Last file 4th Sept at 8UTC

            datalogger1_day = datalogger1_30minute.loc['2019-'+mes+ '-'+ dia + ' 00:00:00':'2019-'+mes+ '-'+ dia + hora_f]
            path_dia = '/scratch/Earth/cgonzal6/M_HAMID/Data_daily_csv_30min/Tabla_1_30min_2019' + mes + dia + '.csv'
            datalogger1_day.to_csv(path_dia, na_rep='NaN',header=['NANOSECONDS', 'RECORD', 'AirTC (ºC)', 'RH (%)', 'SR01Up (W/m²)', 'SR01Dn (W/m²)', 'NR01TK (K)','IR01UpCo (W/m²)', 'IR01DnCo (W/m²)', 'WS_ms_1 (m/s)', 'WindDir_1 (º from N)', 'WS_ms_2 (m/s)', 'WindDir_2 (º from N)','WS_ms_3 (m/s)', 'WindDir_3 (º from N)', 'WS_ms_4 (m/s)', 'WindDir_4 (º from N)', 'WS_ms_5 (m/s)', 'WindDir_5 (º from N)','RTD_C_1 (ºC)', 'RTD_C_2 (ºC)', 'RTD_C_3 (ºC)', 'RTD_C_4 (ºC)', 'Tach_43502_1 (rpm)','Tach_43502_2 (rpm)', 'Tach_43502_3 (rpm)', 'Tach_43502_4 (rpm)', 'VW_1 (fractional)', 'PA_uS_1 (uSec)','VW_2 (fractional)', 'PA_uS_2 (uSec)', 'VW_3 (fractional)', 'PA_uS_3 (uSec)', 'Rain_mm_Tot (mm)', 'BP_mbar (mbar)','CDM1BattV (V)', 'CDM1PTempC1 (ºC)', 'BattV (V)', 'Logger_Temp (ºC)','U_1 (m/s)','V_1 (m/s)', 'U_2 (m/s)', 'V_2 (m/s)', 'U_3 (m/s)', 'V_3 (m/s)','U_4 (m/s)', 'V_4 (m/s)', 'U_5 (m/s)', 'V_5 (m/s)'])  # save data in a csv file

# daily_csv_30min(datalogger1_30minute)


def load_Tabla_1_hourly(datalogger1):
    datalogger1 = datalogger1.drop(datalogger1.columns[9:19], axis=1)
    datalogger1_hourly= datalogger1.resample('60min',label='right').mean() ##1st interval for mean 00:00:00 to 00:59:59 (we assign at this mean the label 01:00:00) 2nd interval from 01:00:00 to 01:59:59 (label 02:00:00)

    datalogger1_hourly.insert(loc=9, column='WS_ms_1', value = np.sqrt(datalogger1_hourly['U_1']**2 + datalogger1_hourly['V_1']**2))
    datalogger1_hourly.insert(loc=10, column='WindDir_1',value=(np.degrees(np.arctan2(datalogger1_hourly['U_1'],datalogger1_hourly['V_1'])))+180)

    datalogger1_hourly.insert(loc=11, column='WS_ms_2', value = np.sqrt(datalogger1_hourly['U_2']**2 + datalogger1_hourly['V_2']**2))
    datalogger1_hourly.insert(loc=12, column='WindDir_2',value=(np.degrees(np.arctan2(datalogger1_hourly['U_2'],datalogger1_hourly['V_2'])))+180)

    datalogger1_hourly.insert(loc=13, column='WS_ms_3', value = np.sqrt(datalogger1_hourly['U_3']**2 + datalogger1_hourly['V_3']**2))
    datalogger1_hourly.insert(loc=14, column='WindDir_3',value=(np.degrees(np.arctan2(datalogger1_hourly['U_3'],datalogger1_hourly['V_3'])))+180)

    datalogger1_hourly.insert(loc=15, column='WS_ms_4', value = np.sqrt(datalogger1_hourly['U_4']**2 + datalogger1_hourly['V_4']**2))
    datalogger1_hourly.insert(loc=16, column='WindDir_4',value=(np.degrees(np.arctan2(datalogger1_hourly['U_4'],datalogger1_hourly['V_4'])))+180)

    datalogger1_hourly.insert(loc=17, column='WS_ms_5', value = np.sqrt(datalogger1_hourly['U_5']**2 + datalogger1_hourly['V_5']**2))
    datalogger1_hourly.insert(loc=18, column='WindDir_5',value=(np.degrees(np.arctan2(datalogger1_hourly['U_5'],datalogger1_hourly['V_5'])))+180)

    return datalogger1_hourly

# datalogger1_hourly = load_Tabla_1_hourly(datalogger1)

def daily_csv_hourly(datalogger1_hourly):
    for k in range(mes_study_s, (mes_study_e +1)):
        mes = "%02d" % (k)
        mes_int = int(mes)
        if (mes_int == 10):  # For 1st field campaign in Morocco only data from 4th Sept to 1st Oct
           end_day = 1
        else:
            end_day = monthrange(2019, mes_int)[1]  # Monthrange returns weekday of first day of the month and number of days in month, for the specified year and month.
            # end_day=5

        for i in range(day_study_s, (end_day+1)):
            dia = "%02d" % (i)
            dia_int = int(dia)
            if (dia_int < 4 and mes_int == 9) :  #For 1st field campaign in Morocco only data from 4th Sept to 1st Oct
               continue

            if (mes_int == 10 and dia_int == 1):
               hora_f= ' 08:00:00'  # Last file 4th Sept at 8UTC
            else:
               hora_f = ' 23:59:59'

            if (mes_int == 10 and dia_int > 1):
               break # Last file 4th Sept at 8UTC

            datalogger1_day = datalogger1_hourly.loc['2019-'+mes+ '-'+ dia + ' 00:00:00':'2019-'+mes+ '-'+ dia + hora_f]
            path_dia = '/scratch/Earth/cgonzal6/M_HAMID/Data_daily_csv_hourly/Tabla_1_hourly_2019' + mes + dia + '.csv'
            datalogger1_day.to_csv(path_dia, na_rep='NaN',header=['NANOSECONDS', 'RECORD', 'AirTC (ºC)', 'RH (%)', 'SR01Up (W/m²)', 'SR01Dn (W/m²)', 'NR01TK (K)','IR01UpCo (W/m²)', 'IR01DnCo (W/m²)', 'WS_ms_1 (m/s)', 'WindDir_1 (º from N)', 'WS_ms_2 (m/s)', 'WindDir_2 (º from N)','WS_ms_3 (m/s)', 'WindDir_3 (º from N)', 'WS_ms_4 (m/s)', 'WindDir_4 (º from N)', 'WS_ms_5 (m/s)', 'WindDir_5 (º from N)','RTD_C_1 (ºC)', 'RTD_C_2 (ºC)', 'RTD_C_3 (ºC)', 'RTD_C_4 (ºC)', 'Tach_43502_1 (rpm)','Tach_43502_2 (rpm)', 'Tach_43502_3 (rpm)', 'Tach_43502_4 (rpm)', 'VW_1 (fractional)', 'PA_uS_1 (uSec)','VW_2 (fractional)', 'PA_uS_2 (uSec)', 'VW_3 (fractional)', 'PA_uS_3 (uSec)', 'Rain_mm_Tot (mm)', 'BP_mbar (mbar)','CDM1BattV (V)', 'CDM1PTempC1 (ºC)', 'BattV (V)', 'Logger_Temp (ºC)','U_1 (m/s)','V_1 (m/s)', 'U_2 (m/s)', 'V_2 (m/s)', 'U_3 (m/s)', 'V_3 (m/s)','U_4 (m/s)', 'V_4 (m/s)', 'U_5 (m/s)', 'V_5 (m/s)'])  # save data in a csv file

# daily_csv_hourly(datalogger1_hourly)


def muestras_windsonic():
    data_windsonic_flag = pd.DataFrame()

    for k in range(mes_study_s, (mes_study_e +1)):
        mes = "%02d" % (k)
        mes_int = int(mes)
        if x==1 :
            end_day= 10  #Insert the desirable end date

        if x==2 :
            if (mes_int == 10):  # For 1st field campaign in Morocco only data from 4th Sept to 1st Oct but for muestras_windsonic until 30th sept
                continue
            else:
                end_day=monthrange(2019, mes_int)[1]  #Monthrange returns weekday of first day of the month and number of days in month, for the specified year and month.
                # end_day=5

        for i in range(day_study_s, (end_day+1)):
            dia = "%02d" % (i)
            dia_int = int(dia)

            if (dia_int < 4 and mes_int == 9) :  #For 1st field campaign in Morocco only data from 4th Sept to 1st Oct
                continue

            if (dia_int == 4 and mes_int == 9) :
                path_dia_1 = '/esarchive/scratch/cgonzal6/FRAGMENT/DATA_MOROCCO/DATALOGGER1/2019' + mes + dia + '/muestras_windsonic_12019-09-04_16-27-52.4442' + '.dat'
                print(path_dia_1)
                windsonic_flag = pd.read_csv(path_dia_1, sep=',', skiprows=[0, 2, 3])
                windsonic_flag['TIMESTAMP'] = pd.to_datetime(windsonic_flag['TIMESTAMP'])
                windsonic_flag = windsonic_flag.set_index('TIMESTAMP', inplace=False)  # setting column 'TIMESTAMP' as index column
                windsonic_flag = windsonic_flag.reindex(pd.date_range(start=windsonic_flag.index[0], end=windsonic_flag.index[-1], freq='H'))  # Filling the gaps with NaN
                data_windsonic_flag = data_windsonic_flag.append(windsonic_flag)

            if (dia_int == 5 and mes_int == 9) :
                path_dia_1 = '/esarchive/scratch/cgonzal6/FRAGMENT/DATA_MOROCCO/DATALOGGER1/2019' + mes + dia + '/muestras_windsonic_12019-09-04_13-42-18.5291' + '.dat'
                print(path_dia_1)
                windsonic_flag = pd.read_csv(path_dia_1, sep=',', skiprows=[0, 2, 3])
                windsonic_flag['TIMESTAMP'] = pd.to_datetime(windsonic_flag['TIMESTAMP'])
                windsonic_flag = windsonic_flag.set_index('TIMESTAMP', inplace=False)  # setting column 'TIMESTAMP' as index column
                windsonic_flag = windsonic_flag.reindex(pd.date_range(start=windsonic_flag.index[0], end=windsonic_flag.index[-1], freq='H'))  # Filling the gaps with NaN
                data_windsonic_flag = data_windsonic_flag.append(windsonic_flag)

            path_dia = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/DATALOGGER1/2019' + mes + dia + '/muestras_windsonic_1_2019' + mes + dia + '.txt'
            print(path_dia)

            windsonic_flag = pd.read_csv(path_dia, sep=',', skiprows=[0, 2, 3])
            windsonic_flag['TIMESTAMP'] = pd.to_datetime(windsonic_flag['TIMESTAMP'])
            windsonic_flag = windsonic_flag.set_index('TIMESTAMP', inplace=False)  # setting column 'TIMESTAMP' as index column
            windsonic_flag = windsonic_flag.reindex(pd.date_range(start=windsonic_flag.index[0], end=windsonic_flag.index[-1],freq='H'))  # Filling the gaps with NaN
            data_windsonic_flag = data_windsonic_flag.append(windsonic_flag)

    return data_windsonic_flag

data_windsonic_flag=muestras_windsonic()
data_windsonic_flag=data_windsonic_flag.drop(data_windsonic_flag.index[119])
del N_sinfiltro[0]
del gaps_tot[0]
del ext_count_tot[0]
del neg_count_tot[0]

data_windsonic_flag['N_sinfiltro']=N_sinfiltro
data_windsonic_flag['ext_count_tot']=ext_count_tot
data_windsonic_flag['neg_count_tot']=neg_count_tot
data_windsonic_flag['gaps_tot']=gaps_tot