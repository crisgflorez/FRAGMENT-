#!/usr/bin/env python
##Program to read and plot the files from dataloggers
import pandas as pd
import readTob1
import datetime
from datetime import datetime
from datetime import timedelta
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
import math
import numpy as np
from calendar import monthrange

def load_Tabla_2_sec():

    #Pay attention, we have to specify x
    # x=1 means we process Ux_CSAT3B_1 & Ux_CSAT3B_2
    # x=2 means we process Uy_CSAT3B_1 & Uy_CSAT3B_2
    # x=3 means we process Uz_CSAT3B_1 & Uz_CSAT3B_2
    # x=4 means we process SonTemp_CSAT3B_1 & SonTemp_CSAT3B_2
    # x=5 means we process Diag_CSAT3B_1 & Diag_CSAT3B_2

    x = 1

    # Whole campaign from 2/09/2019 18UTC to 1/10/2019 8UTC
    # First we have to subtract 1h from the timestamp of files from 2nd Sept 2019 19h to 3rd Sept 2019 16:31h (local time) to convert to UTC
    mes_study_s = 9  # 9=sept 10=oct s:start e:end
    mes_study_e = 10
    day_study_s = 1  # This means data should start be reading from 1st Sept. but later in the code there is a restriction to start from 2nd Sept at 18UTC
    hour_study_s = 0
    hour_study_e = 23

    # Our datalogger has as a reference to the timestamp 1/1/1990 instead of 1970
    dt = datetime(1990, 1, 1) - datetime(1970, 1, 1) #This is to transform the timestamp of the binary file
    Ux_CSAT3B = pd.DataFrame() #To create an empty data frame
    Uy_CSAT3B = pd.DataFrame() #To create an empty data frame
    Uz_CSAT3B = pd.DataFrame() #To create an empty data frame
    SonTemp_CSAT3B = pd.DataFrame() #To create an empty data frame
    Diag_CSAT3B = pd.DataFrame() #To create an empty data frame

    for k in range(mes_study_s, (mes_study_e +1)):
        mes = "%02d" % (k)
        mes_int = int(mes)

        if (mes_int == 10):  # For 1st field campaign in Morocco only data from 2nd Sept to 1st Oct
            end_day = 1
        else:
            end_day = monthrange(2019, mes_int)[1]  # Monthrange returns weekday of first day of the month and number of days in month, for the specified year and month.

        for i in range(day_study_s, (end_day+1)):
            dia = "%02d" % (i)
            dia_int = int(dia)
            path_dia = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/DATALOGGER2/2019' + mes + dia
            if (dia_int < 2 and mes_int == 9):  # For 1st field campaign in Morocco only data from 2nd Sept to 1st Oct
                continue

            print(path_dia)


            for j in range(hour_study_s, (hour_study_e + 1)):
                hora = "%02d" % (j)
                hora_int=int(hora)
                name = path_dia + '/SonicData_2019' + mes + dia + '_' + hora + '00.dat'

                if (mes_int == 10 and dia_int == 1 and hora_int > 8):
                    # Last file 1st Oct at 8UTC
                    break
                elif (mes_int == 9 and dia_int == 2 and hora_int <20) or (mes_int == 9 and dia_int == 3 and hora_int == 11) or (mes_int == 9 and dia_int == 4 and hora_int > 16) or (mes_int == 9 and dia_int == 5 and hora_int < 9) or (mes_int == 9 and dia_int == 5 and hora_int == 10) or (mes_int == 9 and dia_int == 12 and hora_int == 19) or (mes_int == 9 and dia_int == 29 and hora_int == 10):
                    #Start from 2nd Sept from 19 local time (18UTC) --> file SonicData_20190902_2000.dat
                    #skip file 3/9/2019 at 11h
                    continue

                elif (mes_int == 9 and dia_int == 3 and hora_int == 16):
                   name2= '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/DATALOGGER2/20190903/SonicData_2019-09-03_11-36-32.4545.dat'
                   data2_datalogger2 = readTob1.read(name2)
                   data2_datalogger2 = data2_datalogger2[:-1] #Remove last line of the file because if not there is a problem with date
                   data_datalogger2 = readTob1.read(name)
                   print(name)
                   print(data_datalogger2.shape[0])
                   print(name2)
                   print(data2_datalogger2.shape[0])
                   data_datalogger2 = data_datalogger2.append(data2_datalogger2)

                elif (mes_int == 9 and dia_int == 3 and hora_int == 17):
                   name3= '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/DATALOGGER2/20190903/SonicData_2019-09-03_11-36-32.4546.dat'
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
                   before_sync = data_datalogger2.iloc[0:163308] #data of 4th Sep from 13:00:00 UTC to 13:54:34 UTC before synchronization
                   after_sync = data_datalogger2.iloc[163308:] #data of 4th Sep from 13:54:01 UTC to 14:00:00 UTC after synchronization
                   data_datalogger2 = before_sync

                elif (mes_int == 9 and dia_int == 4 and hora_int == 15):
                    data_datalogger2 =after_sync
                    data7_datalogger2 = readTob1.read(name)
                    print(name)
                    data_datalogger2 = data_datalogger2.append(data7_datalogger2)

                elif (mes_int == 9 and dia_int == 7 and hora_int == 11):
                   data_datalogger2 = readTob1.read(name)
                   print(name)
                   print(data_datalogger2.shape[0])
                   data_datalogger2 = data_datalogger2.drop(data_datalogger2.index[16749:16950]) #Remove repeated timesteps

                elif (mes_int == 9 and dia_int == 9 and hora_int == 12):
                   data_datalogger2 = readTob1.read(name)
                   print(name)
                   print(data_datalogger2.shape[0])
                   data_datalogger2 = data_datalogger2.drop(data_datalogger2.index[71902:71928]) #Remove repeated timesteps

                elif (mes_int == 9 and dia_int == 13 and hora_int == 5):
                   data_datalogger2 = readTob1.read(name)
                   print(name)
                   print(data_datalogger2.shape[0])
                   data_datalogger2 = data_datalogger2.drop(data_datalogger2.index[146657:146658]) #Remove repeated timesteps

                elif (mes_int == 9 and dia_int == 16 and hora_int == 9):
                   data_datalogger2 = readTob1.read(name)
                   print(name)
                   print(data_datalogger2.shape[0])
                   data_datalogger2 = data_datalogger2.drop(data_datalogger2.index[101755:101756]) #Remove repeated timesteps

                elif (mes_int == 9 and dia_int == 16 and hora_int == 11):
                   data_datalogger2 = readTob1.read(name)
                   print(name)
                   print(data_datalogger2.shape[0])
                   data_datalogger2 = data_datalogger2.drop(data_datalogger2.index[126854:126880]) #Remove repeated timesteps

                elif (mes_int == 9 and dia_int == 18 and hora_int == 10):
                   data_datalogger2 = readTob1.read(name)
                   print(name)
                   print(data_datalogger2.shape[0])
                   data_datalogger2 = data_datalogger2.drop(data_datalogger2.index[101853:101954]) #Remove repeated timesteps

                elif (mes_int == 9 and dia_int == 21 and hora_int == 10):
                   data_datalogger2 = readTob1.read(name)
                   print(name)
                   print(data_datalogger2.shape[0])
                   data_datalogger2 = data_datalogger2.drop(data_datalogger2.index[116951:116977]) #Remove repeated timesteps

                elif (mes_int == 9 and dia_int == 23 and hora_int == 2):
                   data_datalogger2 = readTob1.read(name)
                   print(name)
                   print(data_datalogger2.shape[0])
                   data_datalogger2 = data_datalogger2.drop(data_datalogger2.index[146706:146707]) #Remove repeated timesteps

                elif (mes_int == 9 and dia_int == 24 and hora_int == 15):
                   data_datalogger2 = readTob1.read(name)
                   print(name)
                   print(data_datalogger2.shape[0])
                   data_datalogger2 = data_datalogger2.drop(data_datalogger2.index[12049:12050]) #Remove repeated timesteps

                elif (mes_int == 9 and dia_int == 25 and hora_int == 8):
                   data_datalogger2 = readTob1.read(name)
                   print(name)
                   print(data_datalogger2.shape[0])
                   data_datalogger2 = data_datalogger2.drop(data_datalogger2.index[158006:158157]) #Remove repeated timesteps

                elif (mes_int == 9 and dia_int == 26 and hora_int == 10):
                   data_datalogger2 = readTob1.read(name)
                   print(name)
                   print(data_datalogger2.shape[0])
                   data_datalogger2 = data_datalogger2.drop(data_datalogger2.index[26999:27000]) #Remove repeated timesteps

                elif (mes_int == 9 and dia_int == 28 and hora_int == 16):
                   data_datalogger2 = readTob1.read(name)
                   print(name)
                   print(data_datalogger2.shape[0])
                   data_datalogger2 = data_datalogger2.drop(data_datalogger2.index[27000:27001]) #Remove repeated timesteps

                elif (mes_int == 9 and dia_int == 29 and hora_int == 11):
                   data_datalogger2 = readTob1.read(name)
                   print(name)
                   print(data_datalogger2.shape[0])
                   data_datalogger2 = data_datalogger2.drop(data_datalogger2.index[183657:183733]) #Remove repeated timesteps

                else:
                    data_datalogger2 = readTob1.read(name)
                    print(name)

                data_datalogger2['Date'] = data_datalogger2['SECONDS']+(data_datalogger2['NANOSECONDS']/10**9) #sum of seconds and nanoseconds
                data_datalogger2['Date'] = pd.to_datetime((data_datalogger2['Date']*1000), unit='ms')+dt #Convert the column of seconds in date
                print(data_datalogger2.shape[0])
                data_datalogger2 = data_datalogger2.set_index('Date', inplace=False)  # setting column 'date' as index column
                data_datalogger2 = data_datalogger2.reindex(pd.date_range(start=data_datalogger2.index[0], end=data_datalogger2.index[-1],freq='20L'))  # Filling the gaps with NaN

                if (mes_int == 9 and dia_int == 2 and hora_int > 19) or (mes_int == 9 and dia_int == 3) or (mes_int == 9 and dia_int == 4 and hora_int < 15): #This is to adjust the data before 4th Sept 13:52:28 UTC and synchronize the timestamp with the compact
                    #After this time compact and datalogger were synchronized automatically by an ethernet cable
                    data_datalogger2.index=data_datalogger2.index-timedelta(seconds=34)

                if (mes_int == 9 and dia_int == 2) or (mes_int == 9 and dia_int == 3 and hora_int < 17): #Between 2nd Sept 20h and 3rd Sept 16:31h timestamp was in local time
                    data_datalogger2.index = data_datalogger2.index.tz_localize('Africa/Casablanca')
                    data_datalogger2.index = data_datalogger2.index.tz_convert('UTC')
                else: #From 3rd Sept 17UTC all the files have the timestamp in UTC
                    data_datalogger2.index = data_datalogger2.index.tz_localize('UTC')

                data_datalogger2.index = data_datalogger2.index - timedelta(seconds=0.02)  #This is because there is a delay of 0.02s between the CSAT3B measurement and the output of datalogger


                if x==1:
                    Ux_CSAT3B_aux = data_datalogger2[['Ux_CSAT3B_1','Ux_CSAT3B_2']]
                    Ux_CSAT3B = Ux_CSAT3B.append(Ux_CSAT3B_aux)

                elif x==2:
                    Uy_CSAT3B_aux = data_datalogger2[['Uy_CSAT3B_1','Uy_CSAT3B_2']]
                    Uy_CSAT3B = Uy_CSAT3B.append(Uy_CSAT3B_aux)

                elif x==3:
                    Uz_CSAT3B_aux = data_datalogger2[['Uz_CSAT3B_1','Uz_CSAT3B_2']]
                    Uz_CSAT3B = Uz_CSAT3B.append(Uz_CSAT3B_aux)

                elif x==4:
                    SonTemp_CSAT3B_aux = data_datalogger2[['SonTemp_CSAT3B_1','SonTemp_CSAT3B_2']]
                    SonTemp_CSAT3B = SonTemp_CSAT3B.append(SonTemp_CSAT3B_aux)

                elif x==5:
                    Diag_CSAT3B_aux = data_datalogger2[['Diag_CSAT3B_1','Diag_CSAT3B_2']]
                    Diag_CSAT3B = Diag_CSAT3B.append(Diag_CSAT3B_aux)

                #datalogger2 = datalogger2.append(data_datalogger2)


     # I have completed the gaps in the hourly files with nans but I want also to fill with nans the gaps between the different files starting 2nd sept at 00:00:00.00h until 1st october at 23:59:59.98h
    time_2 = pd.date_range('20190902 00:00:00.00', '20191001 23:59:59.98', tz='UTC', freq='20L')
    #time_2 = pd.date_range('20190902 17:59:26.00', '20191001 08:00:00.00', tz='UTC', freq='20L')
    if x==1:
        mydata = Ux_CSAT3B.reindex(pd.date_range(start=time_2[0], end=time_2[-1], freq='20L'))  # Filling the gaps with NaN
    elif x==2:
        mydata = Uy_CSAT3B.reindex(pd.date_range(start=time_2[0], end=time_2[-1], freq='20L'))  # Filling the gaps with NaN
    elif x==3:
        mydata = Uz_CSAT3B.reindex(pd.date_range(start=time_2[0], end=time_2[-1], freq='20L'))  # Filling the gaps with NaN
    elif x==4:
        mydata = SonTemp_CSAT3B.reindex(pd.date_range(start=time_2[0], end=time_2[-1], freq='20L'))  # Filling the gaps with NaN
    elif x==5:
        mydata = Diag_CSAT3B.reindex(pd.date_range(start=time_2[0], end=time_2[-1], freq='20L'))  # Filling the gaps with NaN
    #datalogger2 = datalogger2.reindex(pd.date_range(start=datalogger2.index[0], end=datalogger2.index[-1], freq='20L'))  #Filling the gaps with NaN

    return mydata

mydata = load_Tabla_2_sec()

Ux_CSAT3B_1,Ux_CSAT3B_2,Uy_CSAT3B_1,Uy_CSAT3B_2,Uz_CSAT3B_1,Uz_CSAT3B_2,SonTemp_CSAT3B_1,SonTemp_CSAT3B_2,Diag_CSAT3B_1,Diag_CSAT3B_2

Ux_CSAT3B_1,Ux_CSAT3B_2,Uy_CSAT3B_1,Uy_CSAT3B_2,Uz_CSAT3B_1,Uz_CSAT3B_2,SonTemp_CSAT3B_1,SonTemp_CSAT3B_2,Diag_CSAT3B_1,Diag_CSAT3B_2= load_Tabla_2_sec()
day_study_s = 18  #This means data should start be reading from 1st Sept. but later in the code there is a restriction to start from 2nd Sept at 18UTC
datalogger2b= load_Tabla_2_sec()



#Our datalogger has as a reference to the timestamp 1/1/1990 instead of 1970
dt = datetime(1990,1,1) - datetime(1970,1,1)
#datalogger2= readTob1.read('CR1000XSeries_datalogger2_SonicData_CSAT3B_2019_07_10_16_35_21.dat')
path_dat2='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/DATALOGGER2/20190902/'
name=path_dat2+'SonicData_20190902_2000.dat'
name2=path_dat2+'MonitorData_20190904_1400.dat'
name3=path_dat2+"Taula_logger_20190902_2000.dat"
#name=path_dat2+'SonicData_2019-09-03_11-36-32.4545.dat'
data_datalogger2 = readTob1.read(name)
data_datalogger2['Date'] = data_datalogger2['SECONDS'] + (data_datalogger2['NANOSECONDS'] / 10 ** 9)
data_datalogger2['Date'] = pd.to_datetime((data_datalogger2['Date'] * 1000), unit='ms') + dt
ids = data_datalogger2["Date"]
data_datalogger2[ids.isin(ids[ids.duplicated()])]

data_datalogger2 = data_datalogger2.set_index('Date', inplace=False)  # setting column 'date' as index column
data_datalogger2 = data_datalogger2.reindex(
    pd.date_range(start=data_datalogger2.index[0], end=data_datalogger2.index[-1],
                  freq='20L'))  # Filling the gaps with NaN

print(data_datalogger2.shape[0])



#Create a column with horizontal wind
datalogger2['wind_horizontal_1']=np.sqrt(datalogger2['Ux_CSAT3B_1']**2+datalogger2['Uy_CSAT3B_1']**2)
datalogger2['wind_horizontal_2']=np.sqrt(datalogger2['Ux_CSAT3B_2']**2+datalogger2['Uy_CSAT3B_2']**2)













datalogger2.shape
rows_nans=data_datalogger2[data_datalogger2.isnull().any(axis=1)]

path_dat2='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/original_files/datalogger2/20190914/'
name=path_dat2+'SonicData_20190914_1100.dat'
name2=path_dat2+'MonitorData_20190914_1100.dat'
name3=path_dat2+'Taula_logger_20190914_1100.dat'
datalogger2 = readTob1.read(name)
monitorData=readTob1.read(name2)
Taula_logger=readTob1.read(name3)

#list(datalogger2.columns)

#Create a column with the date in seconds (sum of SECONDS and NANOSECONDS columns)
datalogger2['Date'] = datalogger2['SECONDS']+(datalogger2['NANOSECONDS']/10**9)
monitorData['Date'] = monitorData['SECONDS']+(monitorData['NANOSECONDS']/10**9)
Taula_logger['Date'] = Taula_logger['SECONDS']+(Taula_logger['NANOSECONDS']/10**9)

#Create a column with horizontal wind
datalogger2['wind_horizontal_1']=np.sqrt(datalogger2['Ux_CSAT3B_1']**2+datalogger2['Uy_CSAT3B_1']**2)
datalogger2['wind_horizontal_2']=np.sqrt(datalogger2['Ux_CSAT3B_2']**2+datalogger2['Uy_CSAT3B_2']**2)


#change the name of the columns
#datalogger2.rename(columns={'SECONDS':'Date'},inplace=True)

#Convert date to date time object and add the 20 years of difference
datalogger2['Date'] = pd.to_datetime(datalogger2['Date'], unit='s')+dt
monitorData['Date'] = pd.to_datetime(monitorData['Date'], unit='s')+dt
Taula_logger['Date'] = pd.to_datetime(Taula_logger['Date'], unit='s')+dt

#Variables datalogger 2=SonicData
Date_sonic=datalogger2['Date']
###CSAT3B_1 1430 height:3m CPI connection
Ux_CSAT3B_1=datalogger2['Ux_CSAT3B_1']
Uy_CSAT3B_1=datalogger2['Uy_CSAT3B_1']
Uz_CSAT3B_1=datalogger2['Uz_CSAT3B_1']
SonTemp_CSAT3B_1=datalogger2['SonTemp_CSAT3B_1']
Diag_CSAT3B_1=datalogger2['Diag_CSAT3B_1']
wind_horizontal_1=datalogger2['wind_horizontal_1']

###CSAT3B_2 1180 height:1m SDM connection
Ux_CSAT3B_2=datalogger2['Ux_CSAT3B_2']
Uy_CSAT3B_2=datalogger2['Uy_CSAT3B_2']
Uz_CSAT3B_2=datalogger2['Uz_CSAT3B_2']
SonTemp_CSAT3B_2=datalogger2['SonTemp_CSAT3B_2']
Diag_CSAT3B_2=datalogger2['Diag_CSAT3B_2']
wind_horizontal_2=datalogger2['wind_horizontal_2']


#Variables Taula_logger
BattV_Avg=Taula_logger['BattV_Avg']
BattV_Min=Taula_logger['BattV_Min']
BattV_TMn=Taula_logger['BattV_TMn']
Logger_Temp_Avg=Taula_logger['Logger_Temp_Avg']
Logger_Temp_Max=Taula_logger['Logger_Temp_Max']
Logger_Temp_TMx=Taula_logger['Logger_Temp_TMx']
Date_Taula=Taula_logger['Date']


#Variables monitorData
BoardTemp_CSAT3B_1=monitorData['BoardTemp_CSAT3B_1']
BoardHumidity_CSAT3B_1=monitorData['BoardHumidity_CSAT3B_1']
InclinePitch_CSAT3B_1=monitorData['InclinePitch_CSAT3B_1']
InclineRoll_CSAT3B_1=monitorData['InclineRoll_CSAT3B_1']
BoardTemp_CSAT3B_2=monitorData['BoardTemp_CSAT3B_2']
BoardHumidity_CSAT3B_2=monitorData['BoardHumidity_CSAT3B_2']
InclinePitch_CSAT3B_2=monitorData['InclinePitch_CSAT3B_2']
InclineRoll_CSAT3B_2=monitorData['InclineRoll_CSAT3B_2']
Date_monitor=monitorData['Date']


#InclinePitch_CSAT3B_1
fig, ax1 = plt.subplots()
plt.plot(Date_monitor,InclinePitch_CSAT3B_1,label='CSAT3B_1')
plt.plot(Date_monitor,InclinePitch_CSAT3B_1,label='CSAT3B_2')
plt.legend(framealpha=1, frameon=True)
plt.ylabel('Inclinometer pitch (º)')
plt.xlabel('Time')
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='k', linestyle='--')
plt.xticks( rotation=25 )
hours = md.HourLocator(interval = 1)
dateFmt = md.DateFormatter('%d %b %H:%M')
ax1.xaxis.set_major_formatter(dateFmt)
ax1.xaxis.set_major_locator(hours)
xlocator = md.MinuteLocator(byminute=[0,15,30,45], interval = 1)
ax1.xaxis.set_minor_locator(xlocator)
plt.savefig('plot_08092019_7-8.png')


####WIND PLOT
###Heights: WS_1:0,4m; WS_2:0,8m; WS_3:2m; WS_4:5m; WS_5:10m
fig, ax1 = plt.subplots()
plt.plot(Date_sonic,wind_horizontal_1,label='Hor.wind at 3m')
plt.plot(Date_sonic,wind_horizontal_2,label='Hor.wind at 1m')
plt.legend(framealpha=1, frameon=True)
#plt.title('Info')
plt.ylabel('Wind (m/s)')
plt.xlabel('Time')
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='k', linestyle='--')
plt.xticks( rotation=25 )
hours = md.HourLocator(interval = 1)
dateFmt = md.DateFormatter('%d %b %H:%M')
ax1.xaxis.set_major_formatter(dateFmt)
ax1.xaxis.set_major_locator(hours)
xlocator = md.MinuteLocator(byminute=[0,15,30,45], interval = 1)
ax1.xaxis.set_minor_locator(xlocator)
ax2 = ax1.twinx()
mn, mx = ax1.get_ylim()
ax2.set_ylim(mn*3600/1000, mx*3600/1000)
ax2.set_ylabel('km/h')
plt.savefig('plot_10_11.png')


def plot_horwind(datalogger1):
    fig, ax3 = plt.subplots()

    ###CSAT3B_1 1430 height:3m CPI connection
    plt.scatter(datalogger1.index, datalogger1['wind_horizontal_1'], label='Hor. wind CSAT3B at 3m', marker='.')
    ###CSAT3B_2 1180 height:1m SDM connection
    plt.scatter(datalogger1.index, datalogger1['wind_horizontal_2'], label='Hor. wind CSAT3B at 1m', marker='.')

    plt.ylim(0, 30) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('Wind (m/s)',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(datalogger1.index[0], datalogger1.index[len(datalogger1.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    ax2 = ax3.twinx()
    mn, mx = ax3.get_ylim()
    ax2.set_ylim(mn * 3600 / 1000, mx * 3600 / 1000)
    ax2.set_yticks(np.linspace(mn, mx * 3600 / 1000, 7))
    ax2.set_ylabel('Wind (km/h)',fontsize=16)
    plt.tight_layout()
    fig.set_size_inches(16, 10)
    plt.savefig("/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/3dsonic_2_5.png")

#plt.plot(Date,BattV)