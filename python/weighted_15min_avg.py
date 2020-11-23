#!/usr/bin/env python

#Libraries to import
import pandas as pd
import numpy as np
import netCDF4 as nc4
from netCDF4 import Dataset as nc
import matplotlib.pyplot as plt
import numpy.ma as ma
import datetime
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
from matplotlib.ticker import AutoMinorLocator
import numpy as np
import matplotlib.cm as cm
from scipy import stats
import math
from metpy.units import units
import metpy.calc
import time
from datetime import datetime, timedelta

def psd_avg15_all_files_fidas(name_files_psd_upper,psd_upper_dataframes):
    psd_upper_15min_avg_dataframes = list(range(len(name_files_psd_upper)))
    for idx, name_f in enumerate(name_files_psd_upper):
        psd_dataframe_test = psd_upper_dataframes[idx]
        ini_period = datetime((psd_dataframe_test.index[0]).year, (psd_dataframe_test.index[0]).month,
                              (psd_dataframe_test.index[0]).day, (psd_dataframe_test.index[0]).hour,
                              15 * ((psd_dataframe_test.index[0]).minute // 15))
        initial_period = ini_period + timedelta(minutes=15)

        en_period = datetime((psd_dataframe_test.index[-1]).year, (psd_dataframe_test.index[-1]).month,
                             (psd_dataframe_test.index[-1]).day, (psd_dataframe_test.index[-1]).hour,
                             15 * ((psd_dataframe_test.index[-1]).minute // 15))
        end_period = en_period + timedelta(seconds=119)
        psd_dataframe_test = psd_dataframe_test.loc[initial_period:end_period]

        initial_time = psd_dataframe_test.index[0]
        end_time = psd_dataframe_test.index[0] + timedelta(minutes=15)
        date_time_15min = pd.date_range(start=(initial_period + timedelta(minutes=15)), end=end_period, freq='15min')

        nb_intervals = len(date_time_15min)
        psd_15min_avg = pd.DataFrame()


        def weigthed_avg(dat):
            masked_data = np.ma.masked_array(dat, np.isnan(dat)) #We mask the nan data in order to not use these values to calculate the average
            len_data=len(dat)
            nb_nans=np.count_nonzero(np.isnan(dat))
            #print(len_data)
            #print(nb_nans)
            if nb_nans > (len_data/2): #If more than the half of the data are nans the average is nan
                result= np.nan
            else:
                result = np.ma.average(masked_data, weights=weights) #If any of the values are nans (less than the half of the data) we don't take them into account to calculate the weighted avg

            return result

        for i in range(nb_intervals):
            print(i)
            if initial_time.minute %2 == 0: #If the initial minute is even (par)
                subset = psd_dataframe_test[initial_time:(end_time+timedelta(minutes=1))]
                n_weight_120 = len(subset)-2
                weights_120=[120]*n_weight_120
                a = (subset.index[0]).timestamp()-(date_time_15min[i]-timedelta(minutes=15)).timestamp()
                b = 120-((subset.index[-1]).timestamp()-(date_time_15min[i]).timestamp())
                weights= [a]+weights_120+[b]
                print(subset)
                print(weights)
                avg15 = subset.apply(weigthed_avg, axis=0)
                avg15_df=pd.DataFrame([avg15])
                print(avg15)
            else:
                subset = psd_dataframe_test[initial_time:end_time]
                n_weight_120 = len(subset)-2
                weights_120=[120]*n_weight_120
                a = (subset.index[0]).timestamp()-(date_time_15min[i]-timedelta(minutes=15)).timestamp()
                b = 120-((subset.index[-1]).timestamp()-(date_time_15min[i]).timestamp())
                weights= [a]+weights_120+[b]
                print(subset)
                print(weights)
                avg15 = subset.apply(weigthed_avg, axis=0)
                avg15_df=pd.DataFrame([avg15])
                print(avg15)
            initial_time = subset.index[-1]
            end_time = end_time + timedelta(minutes=15)
            psd_15min_avg=psd_15min_avg.append(avg15_df)

        psd_15min_avg.index = date_time_15min
        psd_upper_15min_avg_dataframes[idx]=psd_15min_avg

    return psd_upper_15min_avg_dataframes


psd_upper_15min_avg_dataframes= psd_avg15_all_files_fidas(name_files_psd_upper,psd_upper_dataframes)
psd_lower_15min_avg_dataframes= psd_avg15_all_files_fidas(name_files_psd_lower,psd_lower_dataframes)

###This is to check that there are no NaNs in the files
for i in psd_lower_dataframes:
    rows_with_nan = [index for index, row in i.iterrows() if row.isnull().any()]
    print(rows_with_nan)

#In the files of fidas upper there are no NaNs in any of the file
#In the files of fidas lower there are nans in the 7th period (17/09/2019 00:03:12 -- 18/09/2019 09:27:12)
def prepare_data_netcdf(psd_upper_15min_avg_dataframes):
    psd_upper_avg15_20190903_111500 = pd.DataFrame()
    psd_upper_avg15_20190907_111500 = pd.DataFrame()

    for idx,i in enumerate(psd_upper_15min_avg_dataframes):
        if idx == 0 or idx ==1:
            psd_upper_avg15_20190903_111500 = psd_upper_avg15_20190903_111500.append(i)
        else:
            psd_upper_avg15_20190907_111500 = psd_upper_avg15_20190907_111500.append(i)

    psd_upper_avg15_20190907_111500 = psd_upper_avg15_20190907_111500[:-1] #We remove last timestamp 1/10/2019 8:30:00 to have the same ones than in fidas2down
    psd_upper_avg15_20190903_111500 = psd_upper_avg15_20190903_111500.reindex(pd.date_range(start=psd_upper_avg15_20190903_111500.index[0], end=psd_upper_avg15_20190903_111500.index[-1], freq='15min'))  # Filling the gaps with NaN
    psd_upper_avg15_20190907_111500 = psd_upper_avg15_20190907_111500.reindex(pd.date_range(start=psd_upper_avg15_20190907_111500.index[0], end=psd_upper_avg15_20190907_111500.index[-1], freq='15min'))  # Filling the gaps with NaN

    psd_upper_avg15_nc= [psd_upper_avg15_20190903_111500, psd_upper_avg15_20190907_111500]

    return psd_upper_avg15_nc




def prepare_data_netcdf(psd_lower_15min_avg_dataframes):
    psd_lower_avg15_20190903_111500 = pd.DataFrame()
    psd_lower_avg15_20190907_111500 = pd.DataFrame()

    for idx,i in enumerate(psd_lower_15min_avg_dataframes):
        if idx == 0 or idx ==1:
            psd_lower_avg15_20190903_111500 = psd_lower_avg15_20190903_111500.append(i)
        else:
            psd_lower_avg15_20190907_111500 = psd_lower_avg15_20190907_111500.append(i)

    psd_lower_avg15_20190903_111500 = psd_lower_avg15_20190903_111500.reindex(pd.date_range(start=psd_lower_avg15_20190903_111500.index[0], end=psd_lower_avg15_20190903_111500.index[-1], freq='15min'))  # Filling the gaps with NaN
    psd_lower_avg15_20190907_111500 = psd_lower_avg15_20190907_111500.reindex(pd.date_range(start=psd_lower_avg15_20190907_111500.index[0], end=psd_lower_avg15_20190907_111500.index[-1], freq='15min'))  # Filling the gaps with NaN

    psd_lower_avg15_nc = [psd_lower_avg15_20190903_111500, psd_lower_avg15_20190907_111500]

    return psd_lower_avg15_nc

##To check NaN
for i in psd_upper_avg15_nc:
    rows_with_nan = [index for index, row in i.iterrows() if row.isnull().any()]
    print(rows_with_nan)
    print(len(rows_with_nan))