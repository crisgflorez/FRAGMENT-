import pandas as pd
import numpy as np
import math
import matplotlib.pyplot as plt


path = '/home/Earth/cgonzal6/Documents/Cristina/iceland/SANTRI_PSDs/ICE21_20210901_PSDs.nc'

#### SALTATION FLUX ######
Q = pd.DataFrame()
Q_avg15min = pd.DataFrame()
dmean_1min = pd.DataFrame()
dmean_15min = pd.DataFrame()
for j in range(8,10):
    mes = "%02d" % (j)
    if j==8:
        day_ini=8
        day_fin=31
    else:
        day_ini=1
        day_fin=5
    for i in range(day_ini, day_fin+1):
        dia = "%02d" % (i)
        whole_path = path + mes+ dia + '_saltation_flux.nc'
        if i==28 and j==8:
            continue
        Q_daily, Q_avg15min_daily, dmean1min_daily, dmean_avg15min_daily = open_saltation_netcdf(whole_path)
        print(whole_path)
        Q = Q.append(Q_daily)
        Q_avg15min = Q_avg15min.append(Q_avg15min_daily)
        dmean_1min = dmean_1min.append(dmean1min_daily)
        dmean_15min = dmean_15min.append(dmean_avg15min_daily)

del Q_avg15min_daily