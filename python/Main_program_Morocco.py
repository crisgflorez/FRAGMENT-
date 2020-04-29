#!/usr/bin/env python

import pandas as pd
import datetime
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
import numpy as np
from python_programs.Load_data_datalogger1 import *
from python_programs.plot_data_datalogger1 import *



# def read_data(path):
#     data=pd.read_csv(path)
#     return data
# data=load_Tabla_1_sec() #First time to load data from 1st datalogger and fill gaps with NaN
# data.to_csv("/scratch/Earth/cgonzal6/M'HAMID/datalogger1.csv") #First time to save data of the whole campaign in a csv file
# datalogger1=read_data("/scratch/Earth/cgonzal6/M'HAMID/datalogger1.csv") #Following times to work with the data

def main():
    datalogger1=load_Tabla_1_sec()  # First time to load data from 1st datalogger and fill gaps with NaN
    #daily_csv_sec(datalogger1)
    # data_windsonic_flag= muestras_windsonic()
    # plot_muestras_wind(data_windsonic_flag)
    #plot_windsonic(datalogger1)
    #plot_rain(datalogger1)
    #plot_pressure(datalogger1)
    #plot_radiometer(datalogger1)
    #plot_dataloggertemp_bat(datalogger1)
    #plot_temp_asp(datalogger1)
    #plot_temp_rh_wv(datalogger1)
    return datalogger1

if __name__ == '__main__':
    main()


