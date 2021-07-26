#!/usr/bin/env python

import pandas as pd
import numpy as np
from io import StringIO
from datetime import datetime
import os.path
from glob import glob
import readTob1
import pytz
import datetime
from datetime import datetime
from datetime import timedelta
from calendar import monthrange
import math

# Our datalogger has as a reference to the timestamp 1/1/1990 instead of 1970
dt = datetime(1990, 1, 1) - datetime(1970, 1, 1)  # This is to transform the timestamp of the binary file

path_file = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/original_files/datalogger2/20190906/SonicData_20190906_1500.dat'
SonicData = readTob1.read(path_file)
SonicData.rename(columns={'SECONDS': 'Date'}, inplace=True)  # change the name of the columns
SonicData['Date'] = pd.to_datetime(SonicData['Date'], unit='s') + dt  # Convert date to date time object and add the 20 years of difference

path_file = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/original_files/datalogger2/20190906/Taula_logger_20190906_1500.dat'
Taulalogger= readTob1.read(path_file)
Taulalogger.rename(columns={'SECONDS': 'Date'}, inplace=True)  # change the name of the columns
Taulalogger['Date'] = pd.to_datetime(Taulalogger['Date'], unit='s') + dt  # Convert date to date time object and add the 20 years of difference

path_file = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/original_files/datalogger2/20190906/MonitorData_20190906_1500.dat'
MonitorData = readTob1.read(path_file)
MonitorData.rename(columns={'SECONDS': 'Date'}, inplace=True)  # change the name of the columns
MonitorData['Date'] = pd.to_datetime(MonitorData['Date'], unit='s') + dt  # Convert date to date time object and add the 20 years of difference
