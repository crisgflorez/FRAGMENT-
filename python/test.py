#!/usr/bin/env python
import pandas as pd
from python_programs import readTob1
import pytz
import datetime
from datetime import datetime
from datetime import timedelta
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
import numpy as np
from calendar import monthrange
import math

# Whole campaign from 2/09/2019 18UTC to 1/10/2019 8UTC
# First we have to subtract 1h from the timestamp of files from 2nd Sept 2019 19h to 3rd Sept 2019 16:31h (local time) to convert to UTC
mes_study_s = 9  # 9=sept 10=oct s:start e:end
mes_study_e = 10
day_study_s = 1  # This means data should start be reading from 1st Sept. but later in the code there is a restriction to start from 2nd Sept at 18UTC
hour_study_s = 0
hour_study_e = 23


def load_Tabla_1_sec():
    # Our datalogger has as a reference to the timestamp 1/1/1990 instead of 1970
    dt = datetime(1990, 1, 1) - datetime(1970, 1, 1)  # This is to transform the timestamp of the binary file
    datalogger1 = pd.DataFrame()  # To create an empty data frame

    mes = "%02d" % (mes_study_s)
    mes_int = int(mes)
    end_day = 10

    # N_samples = []
    # names_files = []

    for i in range(day_study_s, (end_day + 1)):
        dia = "%02d" % (i)
        dia_int = int(dia)
        path_dia = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/DATALOGGER1/2019' + mes + dia

        # N = []
        # file = []
        print(path_dia)

        for j in range(hour_study_s, (hour_study_e + 1)):
            hora = "%02d" % (j)
            hora_int = int(hora)
            name = path_dia + '/Tabla_1_sec_2019' + mes + dia + '_' + hora + '00.dat'

            if (mes_int == 9 and dia_int == 8 and hora_int > 8):
                # Last file 1st Oct at 8UTC
                break
            elif (mes_int == 9 and dia_int == 2 and hora_int < 20):
                # Start from 2nd Sept from 19 local time (18UTC)
                continue
                # if (mes_int == 9 and dia_int == 3 and hora_int == 16) or (mes_int == 9 and dia_int == 3 and hora_int == 17) or (mes_int == 9 and dia_int == 4 and hora_int == 14) or (mes_int == 9 and dia_int == 5 and hora_int == 10):
                a = 1
            # else :
            #    print(name)

            elif (mes_int == 9 and dia_int == 3 and hora_int == 16):
                name2 = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/DATALOGGER1/20190903/Tabla_1_sec_20190903_1531.dat'
                data2_datalogger1 = readTob1.read(name2)
                print(name2)
                print(data2_datalogger1.shape[0])
                data_datalogger1 = readTob1.read(name)
                print(name)
                print(data_datalogger1.shape[0])
                data_datalogger1 = data_datalogger1.append(data2_datalogger1)
            elif (mes_int == 9 and dia_int == 3 and hora_int == 17):
                name3 = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/DATALOGGER1/20190903/Tabla_1_sec_2019-09-03_16-27-52.38125.dat'
                print(name3)
                data_datalogger1 = readTob1.read(name3)
                print(data_datalogger1.shape[0])
                print(name)
                data3_datalogger1 = readTob1.read(name)
                print(data3_datalogger1.shape[0])
                data_datalogger1 = data_datalogger1.append(data3_datalogger1)
            elif (mes_int == 9 and dia_int == 4 and hora_int == 14):
                name4 = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/DATALOGGER1/20190904/Tabla_1_sec_2019-09-04_16-27-52.38147.dat'  # data of 4th Sep from 13:00:01 UTC to 13:29:54 UTC
                data_datalogger1 = readTob1.read(name4)
                print(name4)
                print(data_datalogger1.shape[0])

                name5 = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/DATALOGGER1/20190904/Tabla_1_sec_2019-09-04_13-30-18.3700.dat'  # data of 4th Sep from 13:30:22 UTC to 13:41:52 UTC
                print(name5)
                data5_datalogger1 = readTob1.read(name5)
                print(data5_datalogger1.shape[0])
                data_datalogger1 = data_datalogger1.append(data5_datalogger1)

                data6_datalogger1 = readTob1.read(
                    name)  # Read the whole file '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/DATALOGGER1/20190904/Tabla_1_sec_20190904_1400.dat' but I split it into 2 pieces
                print(name)  # data of 4th Sep from 13:42:22 UTC to 14:00:00 UTC
                before_sync = data6_datalogger1.iloc[
                              0:639]  # data of 4th Sep from 13:42:22 UTC to 13:53:00 UTC before synchronization
                after_sync = data6_datalogger1.iloc[
                             639:]  # data of 4th Sep from 13:52:28 UTC to 14:00:00 UTC after synchronization
                data_datalogger1 = data_datalogger1.append(before_sync)

            elif (mes_int == 9 and dia_int == 4 and hora_int == 15):
                data_datalogger1 = after_sync
                data7_datalogger1 = readTob1.read(name)
                data_datalogger1 = data_datalogger1.append(data7_datalogger1)

            elif (mes_int == 9 and dia_int == 5 and hora_int == 10):
                name8 = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/DATALOGGER1/20190905/Tabla_1_sec_2019-09-05_13-42-18.46720.dat'  # data of 5th Sep from 09:00:01 UTC to 09:35:46 UTC
                print(name8)
                data_datalogger1 = readTob1.read(name8)
                print(data_datalogger1.shape[0])

                name9 = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/DATALOGGER1/20190905/Tabla_1_sec_2019-09-05_09-36-02.2910.dat'  # data of 5th Sep from 09:36:06 UTC to 09:37:45 UTC
                print(name9)
                data9_datalogger1 = readTob1.read(name9)
                print(data9_datalogger1.shape[0])
                data_datalogger1 = data_datalogger1.append(data9_datalogger1)

                data10_datalogger1 = readTob1.read(
                    name)  # Read the file '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/DATALOGGER1/20190905/Tabla_1_sec_20190905_1000.dat'
                print(name)  # data of 5th Sep from 09:38:02 UTC to 10:00:00 UTC
                print(data10_datalogger1.shape[0])
                data_datalogger1 = data_datalogger1.append(data10_datalogger1)

            else:
                data_datalogger1 = readTob1.read(name)
                print(name)

            data_datalogger1.rename(columns={'SECONDS': 'Date'}, inplace=True)  # change the name of the columns
            # print(len(data_datalogger1))

            # Convert date to date time object and add the 20 years of difference
            data_datalogger1['Date'] = pd.to_datetime(data_datalogger1['Date'], unit='s') + dt
            print(data_datalogger1.shape[0])

            # if (mes_int == 9 and dia_int > 5) or (mes_int == 9 and dia_int < 19) : #Prueba para comprobrar dimensiones de cada fichero Tabla_1_sec_ desde 6sept al 18 sept
            #    N=data_datalogger1.shape[0]
            #    file=name

            # N_samples.append(N)
            # names_files.append(file)

            data_datalogger1 = data_datalogger1.set_index('Date',
                                                          inplace=False)  # setting column 'date' as index column
            data_datalogger1 = data_datalogger1.reindex(
                pd.date_range(start=data_datalogger1.index[0], end=data_datalogger1.index[-1],
                              freq='1s'))  # Filling the gaps with NaN

            if (mes_int == 9 and dia_int == 2 and hora_int > 19) or (
                    mes_int == 9 and dia_int == 3 and hora_int < 17):  # Between 2nd Sept 20h and 3rd Sept 16:31h timestamp was in local time
                data_datalogger1.index = data_datalogger1.index.tz_localize('Africa/Casablanca')
                data_datalogger1.index = data_datalogger1.index.tz_convert('UTC')
            else:  # From 3rd Sept 17UTC all the files have the timestamp in UTC
                data_datalogger1.index = data_datalogger1.index.tz_localize('UTC')

            datalogger1 = datalogger1.append(data_datalogger1)

            if (
                    mes_int == 9 and dia_int == 4 and hora_int == 14):  # This is to adjust the data before 4th Sept 13:52:28 UTC and synchronize the timestamp with the compact
                # After this time compact and datalogger were synchronized automatically by an ethernet cable
                datalogger1.index = datalogger1.index - timedelta(seconds=33)

    # I have completed the gaps in the hourly files with nans but I want also to fill with nans also the hourly gaps
    datalogger1 = datalogger1.reindex(
        pd.date_range(start=datalogger1.index[0], end=datalogger1.index[-1], freq='1s'))  # Filling the gaps with NaN
    n_samples = {'name': names_files, 'N_samples': N_samples}
    n_samples = pd.DataFrame(n_samples)
    return n_samples, datalogger1


n_samples, datalogger1 = load_Tabla_1_sec()





#We explore the metadata (attributes) of the main variable in the netcdf file
#ncvar_metadata = f.variables[ncvar_name]
#for attr in ncvar_metadata.ncattrs():
#    print (attr + ': ' + str(ncvar_metadata.getncattr(attr)))


dataframe['smcv'] = np.where((dataframe['smcv'] == -9999), np.nan, dataframe['smcv'])

#To plot
def plot_pressure(datalogger1) :
    ####BP_mmbar inside datalogger1
    fig, ax1 = plt.subplots()
    plt.scatter(datalogger1.index, datalogger1['smcv'], label='rswin', marker='.',s=2)
    plt.rc('ytick', labelsize=13)
    plt.ylabel('Temperature analog sensor (ºC)',fontsize=16)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax1.set_xlim(datalogger1.index[0], datalogger1.index[len(datalogger1.index) - 1])
    ax1.xaxis.set_major_formatter(dateFmt)
    ax1.xaxis.set_major_locator(hours)
    ax1.xaxis.set_minor_locator(xlocator)
    plt.tight_layout()
    fig.set_size_inches(16, 10)


'''
for ncvar in self._nc_vars():

    if (ncvar == 'wspd008' or ncvar == 'wspd02' or ncvar == 'wspd05' or ncvar == 'wspd10' or ncvar == 'sdir008' or ncvar == 'sdir02' or ncvar == 'sdir05' or ncvar =='sdir10' or ncvar == 'tch01' or ncvar == 't02' or ncvar == 'tch02' or ncvar == 't04' or ncvar == 'tch04' or ncvar == 't08' or ncvar == 'tch08' or ncvar =='perv' or ncvar =='perh1' or ncvar =='perh2'):
        continue
    elif (ncvar == 't005' or ncvar == 'rh005'):
        outdir = os.path.join(self.out_dir, 'temp_rh')
        #outdir = os.path.join(self.out_dir, ncvar)
    elif (ncvar == 'rswin' or ncvar == 'rswout' or ncvar == 'trad' or ncvar =='rlwin' or ncvar == 'radout' ):
        outdir = os.path.join(self.out_dir, 'radiometer')
    elif (ncvar == 'prec'):
        outdir = os.path.join(self.out_dir, 'raingauge')
    elif (ncvar == 'p015'):
        outdir = os.path.join(self.out_dir, 'barometer')
    elif (ncvar == 'battan' or ncvar == 'tan' or ncvar == 'battlog' or ncvar == 'tlog'):
        outdir = os.path.join(self.out_dir, 'logger')
    elif (ncvar == 'wspd004' or ncvar == 'sdir004'):
        outdir = os.path.join(self.out_dir, '2dsonics')
    elif (ncvar == 't01' ):
        outdir = os.path.join(self.out_dir, 'rtd_temp')
    elif (ncvar == 'smcv' or ncvar == 'smch1' or ncvar == 'smch2'):
        outdir = os.path.join(self.out_dir, 'reflectometers')
'''
