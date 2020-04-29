#!/usr/bin/env python
##Program to read and plot the files from FIDAS (minute data)
import pandas as pd
import datetime
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.ticker import AutoMinorLocator

### Load 2min PSD fidas data

fidasdown_data = pd.read_excel('/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/2min_data_fidas/FIDAS_down.xlsx',skiprows=[0,1,2,3,4,6,7])
fidasup_data = pd.read_excel('/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/2min_data_fidas/FIDAS_up.xlsx',skiprows=[0,1,2,3,4,6,7])

data6sept = fidas2_data[2117:2837]
DATETIM = pd.date_range('2019-09-06 00:00:00', '2019-09-06 23:58:00', freq='2min')
data6sept['DATETIM'] = DATETIM
data6sept['RatioPM10PM2.5'] = data6sept['PM10_ambient - #11']/data6sept['PM2.5_ambient - #11']
data6sept['RatioPM2.5PM1'] = data6sept['PM2.5_ambient - #11']/data6sept['PM1_ambient - #11']
data6sept['RatioPMtotPM10'] = data6sept['PMtotal_ambient - #11']/data6sept['PM10_ambient - #11']
data6sept.set_index('DATETIM', inplace=True)  # set column 'date' to index
numpy.max(data6sept['PMtotal_ambient - #11'])


~/Documents/Cristina/M_HAMID/python_program
