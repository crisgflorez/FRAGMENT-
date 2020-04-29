#!/usr/bin/env python
##Program to read and plot the files from FIDAS (minute data)
import pandas as pd
import datetime
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
import numpy as np

###FIDAS 1_UP
fidas1_data = pd.read_csv('/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/Fidas/pms_fidas1promo.txt', sep='\t',header=[4])
fidas1_data.set_index('date_time', inplace=True)  # set column 'date' to index
fidas1_data = fidas1_data.reindex(pd.date_range(start=fidas1_data.index[0], end=fidas1_data.index[-1], freq='1Min'))
#fidas1_data=fidas1_data.reset_index()
fig, ax1 = plt.subplots()
plt.plot(fidas1_data['PM10_ambient - #11'])