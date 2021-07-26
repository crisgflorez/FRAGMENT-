#!/usr/bin/env python
import pandas as pd
import datetime
from datetime import datetime
import numpy as np
import h5py
import datetime
from datetime import datetime
from datetime import timedelta
from calendar import monthrange


def read_psd_promo_files_extracted(path,instrument,rang):
    """This function allows to read a .promo file containing the PSD of the fidas or the welas """
    #path containing the file
    #instrument= fidas or instrument=welas
    #For fidas there are two ranges (rang=0 or rang=1) whereas for welas there is only one (so in that case rang="")
    # rang=0 means 0.1-18 microns
    # rang=1 means 0.4-40 microns

    fidas1_promo = pd.read_csv(path, sep='\t', header=None, skiprows=[0], parse_dates={'Date': [0, 1]})
    #In this file Date and time refer to the begining time but we transform it to refer to the end time

    if instrument == 'fidas':
        if rang == 1: #range 0.4 to 40 microns
            diameters = fidas1_promo.iloc[0:3, 5:74]  # Range 0.4-40
            cols_1=list(range(1,5))
            cols_2=list(range(74,fidas1_promo.shape[1]))

        elif rang == 0:
            diameters = fidas1_promo.iloc[0:3, 5:83]  # Range 0.1-18
            cols_1=list(range(1,5))
            cols_2=list(range(83,fidas1_promo.shape[1]))

    elif instrument == 'welas':
        diameters = fidas1_promo.iloc[0:3, 5:77]
        cols_1 = list(range(1, 5))
        cols_2 = list(range(77, fidas1_promo.shape[1]))

    cols_drop = cols_1 + cols_2 #Columns to delete from the dataframe
    fidas1_promo = fidas1_promo.drop(fidas1_promo.columns[cols_drop].values,axis=1)  # Delete last columns containing accumulated sum of psd
    fidas1_promo = fidas1_promo[:-1]  # Delete last row of the daily file whose date 1/1/1904
    fidas1_promo = fidas1_promo[3:]  # Delete first row of the daily file whose timestamp is 12:00:00PM
    fidas1_promo.Date = pd.to_datetime(fidas1_promo.Date, infer_datetime_format=True)
    fidas1_promo.set_index('Date', inplace=True)  # set column 'date' to index
    fidas1_promo.index = fidas1_promo.index + timedelta(seconds=60)  # Add 1min= 60s in order to express the end time of the 1min interval

    n = diameters.shape[1]
    diameters.index = ['diam_min', 'diam_mean', 'diam_max']
    diameters.columns = [('Int_' + str(i)) for i in range(n)]
    fidas1_promo.columns = [('Int_' + str(i)) for i in range(n)]
    #We calculate the total amount of particles and we call it "Cn" (new column of dataframe Size_dist_values_PROMO)
    fidas1_promo['Cn'] = fidas1_promo.iloc[:, :].sum(axis=1)
    diameters_fidas1_promo = diameters.T

    return fidas1_promo, diameters_fidas1_promo




def read_PM_promo_files_extracted(path,instrument, PM_type):
    #instrument= fidas or instrument=welas
    #PM_type= ambient or PM_type= classic
    #According to PDAnalyze-Fidas software manual V0010413 PMxxx_ambient uses a size dependent and weighted conversion algorithm
    #from particle size and number to PM fraction. This conversion is based on many comparison measurements.
    #PMxxx_classic uses  a fixed density to convert particle size and number to PM fraction and it is the best option
    #if evaluating an aerosol that it is known

    fidas1_promo = pd.read_csv(path, sep='\t', header=0, skiprows=[0, 1, 2, 3], skipfooter=5)

    if instrument == 'fidas':
        fidas1_promo = pd.read_excel(path, header=0, skiprows=[0, 1, 2, 3], parse_dates=[['date end', 'time end']])
        fidas1_promo.rename(columns={'date end_time end': 'Date'},inplace=True)  # change the name of the columns
        cols_drop=list(range(1,4))
        fidas1_promo.drop(fidas1_promo.iloc[:, cols_drop], axis=1, inplace=True)  # Delete first three columns
        fidas1_promo = fidas1_promo[:-6] #Delete last row of the daily file whose timestamp is 11:59:00PM
        fidas1_promo.Date = fidas1_promo.Date.map(lambda x: x.replace('00:00:00', ''))
        fidas1_promo.Date = fidas1_promo.Date.apply(lambda x: datetime.strptime(x, '%Y-%m-%d %H:%M:%S'))
        fidas1_promo.set_index('Date', inplace=True)  # set column 'date' to index
        if PM_type == 'ambient':
            fidas1_promo.columns = ['PM1_ambient','PM2.5_ambient','PM4_ambient','PM10_ambient']
        if PM_type == 'classic':
            fidas1_promo.columns = ['PM1_classic','PM2.5_classic','PM4_classic','PM10_classic']

    if instrument == 'welas':
        fidas1_promo = pd.read_excel(path, header=0, skiprows=[0, 1, 2, 3], parse_dates=[['date end', 'time end']])
        fidas1_promo.rename(columns={'date end_time end': 'Date'},inplace=True)  # change the name of the columns
        cols_drop=list(range(1,4))
        fidas1_promo.drop(fidas1_promo.iloc[:, cols_drop], axis=1, inplace=True)  # Delete first three columns
        fidas1_promo = fidas1_promo[:-6] #Delete last row of the daily file whose timestamp is 11:59:00PM
        fidas1_promo.Date = fidas1_promo.Date.map(lambda x: x.replace('00:00:00', ''))
        fidas1_promo.Date = fidas1_promo.Date.apply(lambda x: datetime.strptime(x, '%Y-%m-%d %H:%M:%S'))
        fidas1_promo.set_index('Date', inplace=True)  # set column 'date' to index
        if PM_type == 'ambient':
            fidas1_promo.columns = ['PM1_ambient','PM2.5_ambient','PM4_ambient','PM10_ambient']
        if PM_type == 'classic':
            fidas1_promo.columns = ['PM1_classic','PM2.5_classic','PM4_classic','PM10_classic']

    return fidas1_promo

#path_welas_promo = '/home/Earth/cgonzal6/Documents/Cristina/tests_fidas/Data_exported_PDAnalyze/DATA_auto_7214_2021_04_22.txt'
#welas_promo, diameters_welas = read_psd_promo_files_extracted(path_welas_promo,"welas","")

#Range 0.1-18micras
#path_fidas_promo = '/home/Earth/cgonzal6/Documents/Cristina/tests_fidas/Data_exported_PDAnalyze/DATA_auto_10076_2021_04_22.txt'
#fidas_promo, diameters_fidas = read_psd_promo_files_extracted(path_fidas_promo,"fidas",0)

#Range 0.4-40micras
#path_fidas_promo = '/home/Earth/cgonzal6/Documents/Cristina/tests_fidas/Data_exported_PDAnalyze/DATA_auto_10076_2021_01_24_fidas2_exported.txt'
#fidas_promo, diameters_fidas = read_psd_promo_files_extracted(path_fidas_promo,"fidas",1)

#path_PM_fidas_promo = '/home/Earth/cgonzal6/Documents/Cristina/tests_fidas/Data_exported_PDAnalyze/DATA_auto_10076_2020_11_26_PMambient.txt'
#fidas_promo, diameters_fidas = read_psd_promo_files_extracted(path_PM_fidas_promo,"fidas",1)