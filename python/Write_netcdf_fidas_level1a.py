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

###FIDAS 1_UP
fidas1_up= pd.read_excel('~/Documents/Cristina/M_HAMID/Data_fidas_extracted_pdanalyzer/FIDAS_UP/FIDAS_UP/FIDASup_32_Default.xlsx', header=0, skiprows=[1,2,3,4,5,6,7], parse_dates=[['date (begin of interval)','time (begin of interval)']])
#~/Documents/Cristina/M_HAMID/Data_fidas_extracted_pdanalyzer/FIDAS_UP/FIDAS_UP/FIDASup_32_Default.xlsx
#/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/DATA_MOROCCO/FIDAS1_UP/FIDASup_32_Default.xlsx
fidas1_up.rename(columns={'date (begin of interval)_time (begin of interval)': 'Date'}, inplace=True)  # change the name of the columns
fidas1_up = fidas1_up.drop(fidas1_up.columns[3:5], axis=1) #Delete the 3rd and 4th columns
fidas1_up.set_index('Date', inplace=True)  # set column 'date' to index


#1st period
mask = (fidas1_up.index.second == 23) | (fidas1_up.index.second == 24)
period_1=fidas1_up[mask]


#We split between even and odd minutes
is_even = fidas1_up.index.minute.astype(int) % 2 == 0  #Par
even = fidas1_up[is_even]
even.index= even.index.round('2min')
#We want to identify the repeated values to remove them
ids = even.index
even[ids.isin(ids[ids.duplicated()])] #With this I identified repeated values happened on 25/09/2019 at 10:14:00
ids.get_loc('2019-09-25 10:14:00') #to identify the position of the index
even = even.reset_index()
even = even.drop(2946)  # Remove repeated timesteps
even.set_index('Date', inplace=True)  # set column 'date' to index

even2 = even.reindex(pd.date_range(start=even.index[0], end=even.index[-1], freq='2min'))  # Filling the gaps with NaN
rep=even2[even2.isnull()]
idx = even2[even2.isnull().all(1)]
idx = even2.index[even2.isnull().all(1)]
idx.day
nans = even2[idx]

rep[rep.index.day.duplicated(keep=False)]
even2[even2.isnull()]
set(even2[even2.isnull()].index.day)

even2[even2.isnull()].index.day
df.engineID.duplicated(keep=False)
odd = fidas1_up[~is_even]


DATETIM = pd.date_range('2019-09-03 10:50', '2019-10-01 08:40', freq='2min')