
#!/usr/bin/env python
##Program to write psd_lower level2 15min avg

import pandas as pd
import datetime
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.ticker import AutoMinorLocator
import h5py
import datetime
from datetime import datetime
from datetime import timedelta
from calendar import monthrange
import numpy as np
import netCDF4 as nc4
from netCDF4 import Dataset as nc
from io import StringIO
import os.path
import glob
import pytz
import math
import numpy.ma as ma
import matplotlib.cm as cm
from scipy import stats
import math
from metpy.units import units
import metpy.calc
import time
from Open_netcdf_files import open_op_par_netcdf

op_par_dataframe=open_op_par_netcdf('/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1a/fidas1_upper/op_par_upper_20190905_100224.nc')
name_files_psd_lower = []
for name in glob.glob('/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1a/fidas1_upper/op_par*.nc'):
    name_files_psd_lower.append(name)

# Sort names alphabetically
name_files_psd_lower = sorted(name_files_psd_lower)

data = pd.DataFrame()
for idx, i in enumerate(name_files_psd_lower):
    path = i  # Path where it is the file
    op_dataframe = open_op_par_netcdf(path)
    op_dataframe = op_dataframe.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
    data=data.append(op_dataframe)

