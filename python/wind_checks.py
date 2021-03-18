#!/usr/bin/env python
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
import matplotlib.cm as cm
from scipy import stats
import math
from sklearn.linear_model import LinearRegression
from Open_netcdf_files import open_datalogger_netcdf
from plots import plot_variables, type_plot, plot_twovariables, plot_two_general_variables
from Open_netcdf_files import open_friction_vel_netcdf, open_psd_level2_netcdf, open_datalogger_netcdf, open_any_netcdf
import matplotlib.cm as cm
from windrose import WindroseAxes, clean
from windrose import WindAxes
#from mywindrose import WindroseAxes
#from mywindrose import WindAxes
from wind_direction_mean_functions import wind_components, mean_sdir

wspd = open_datalogger_netcdf(path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/2dsonics/wspd.nc', Freq='1S', dat_nb=1)
wspd = wspd.replace(-9999, np.nan)
#wspd = wspd.loc['2019-09-02 18:00:00':'2019-10-01 08:00:00']
#We do a 15-min average
wspd_avg15min = wspd.resample('15min',label='right').mean() #from 00:00:00.00 to 00:14:59.98


sdir = open_datalogger_netcdf(path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/2dsonics/sdir.nc', Freq='1S', dat_nb=1)
sdir = sdir.replace(-9999, np.nan)
#sdir = sdir.loc['2019-09-02 18:00:00':'2019-10-01 08:00:00']

#We calculate the wind components for each height at 1s resolution
wind_comp_004=wind_components(wspd.wspd004,sdir.sdir004)
wind_comp_008=wind_components(wspd.wspd008,sdir.sdir008)
wind_comp_02=wind_components(wspd.wspd02,sdir.sdir02)
wind_comp_05=wind_components(wspd.wspd05,sdir.sdir05)
wind_comp_10=wind_components(wspd.wspd10,sdir.sdir10)

wind_comp = pd.concat([wind_comp_004,wind_comp_008,wind_comp_02,wind_comp_05,wind_comp_10], axis=1)
wind_comp.columns=['U_004','V_004','U_008','V_008','U_02','V_02','U_05','V_05','U_10','V_10']
del wind_comp_02, wind_comp_008, wind_comp_004, wind_comp_10, wind_comp_05
sdir_avg15min = mean_sdir(wind_comp) #We calculate 15min avg wind direction of 2 sonics


normal_val=wspd_avg15min.iloc[np.where((wspd_avg15min.wspd004<wspd_avg15min.wspd008) & (wspd_avg15min.wspd008<wspd_avg15min.wspd02) & (wspd_avg15min.wspd02<wspd_avg15min.wspd05) & (wspd_avg15min.wspd05<wspd_avg15min.wspd10))]
non_typ=wspd_avg15min.drop(normal_val.index)

caso1=wspd_avg15min.iloc[np.where((wspd_avg15min.wspd10>wspd_avg15min.wspd05) & (wspd_avg15min.wspd05>wspd_avg15min.wspd02) & (wspd_avg15min.wspd02>wspd_avg15min.wspd008) & (wspd_avg15min.wspd008>wspd_avg15min.wspd004))]
caso1_sdir=sdir_avg15min.loc[caso1.index]

caso2=wspd_avg15min.iloc[np.where((wspd_avg15min.wspd10>wspd_avg15min.wspd05) & (wspd_avg15min.wspd05>wspd_avg15min.wspd02) & (wspd_avg15min.wspd02>wspd_avg15min.wspd008) & (wspd_avg15min.wspd008<wspd_avg15min.wspd004))]
caso2_sdir=sdir_avg15min.loc[caso2.index]

caso3=wspd_avg15min.iloc[np.where((wspd_avg15min.wspd10>wspd_avg15min.wspd05) & (wspd_avg15min.wspd05>wspd_avg15min.wspd02) & (wspd_avg15min.wspd02<wspd_avg15min.wspd008) & (wspd_avg15min.wspd008>wspd_avg15min.wspd004))]
caso3_sdir=sdir_avg15min.loc[caso3.index]

caso4=wspd_avg15min.iloc[np.where((wspd_avg15min.wspd10>wspd_avg15min.wspd05) & (wspd_avg15min.wspd05<wspd_avg15min.wspd02) & (wspd_avg15min.wspd02>wspd_avg15min.wspd008) & (wspd_avg15min.wspd008>wspd_avg15min.wspd004))]
caso4_sdir=sdir_avg15min.loc[caso4.index]

caso5=wspd_avg15min.iloc[np.where((wspd_avg15min.wspd10<wspd_avg15min.wspd05) & (wspd_avg15min.wspd05>wspd_avg15min.wspd02) & (wspd_avg15min.wspd02>wspd_avg15min.wspd008) & (wspd_avg15min.wspd008>wspd_avg15min.wspd004))]
caso5_sdir=sdir_avg15min.loc[caso5.index]

caso6=wspd_avg15min.iloc[np.where((wspd_avg15min.wspd10<wspd_avg15min.wspd05) & (wspd_avg15min.wspd05<wspd_avg15min.wspd02) & (wspd_avg15min.wspd02<wspd_avg15min.wspd008) & (wspd_avg15min.wspd008<wspd_avg15min.wspd004))]
caso6_sdir=sdir_avg15min.loc[caso6.index]

caso7=wspd_avg15min.iloc[np.where((wspd_avg15min.wspd10<wspd_avg15min.wspd05) & (wspd_avg15min.wspd05>wspd_avg15min.wspd02) & (wspd_avg15min.wspd02>wspd_avg15min.wspd008) & (wspd_avg15min.wspd008<wspd_avg15min.wspd004))]
caso7_sdir=sdir_avg15min.loc[caso7.index]

caso8=wspd_avg15min.iloc[np.where((wspd_avg15min.wspd10<wspd_avg15min.wspd05) & (wspd_avg15min.wspd05>wspd_avg15min.wspd02) & (wspd_avg15min.wspd02<wspd_avg15min.wspd008) & (wspd_avg15min.wspd008>wspd_avg15min.wspd004))]
caso8_sdir=sdir_avg15min.loc[caso8.index]

caso9=wspd_avg15min.iloc[np.where((wspd_avg15min.wspd10<wspd_avg15min.wspd05) & (wspd_avg15min.wspd05<wspd_avg15min.wspd02) & (wspd_avg15min.wspd02>wspd_avg15min.wspd008) & (wspd_avg15min.wspd008>wspd_avg15min.wspd004))]
caso9_sdir=sdir_avg15min.loc[caso9.index]

caso10=wspd_avg15min.iloc[np.where((wspd_avg15min.wspd10>wspd_avg15min.wspd05) & (wspd_avg15min.wspd05<wspd_avg15min.wspd02) & (wspd_avg15min.wspd02<wspd_avg15min.wspd008) & (wspd_avg15min.wspd008<wspd_avg15min.wspd004))]
caso10_sdir=sdir_avg15min.loc[caso10.index]

caso11=wspd_avg15min.iloc[np.where((wspd_avg15min.wspd10>wspd_avg15min.wspd05) & (wspd_avg15min.wspd05<wspd_avg15min.wspd02) & (wspd_avg15min.wspd02<wspd_avg15min.wspd008) & (wspd_avg15min.wspd008>wspd_avg15min.wspd004))]
caso11_sdir=sdir_avg15min.loc[caso11.index]

caso12=wspd_avg15min.iloc[np.where((wspd_avg15min.wspd10>wspd_avg15min.wspd05) & (wspd_avg15min.wspd05>wspd_avg15min.wspd02) & (wspd_avg15min.wspd02<wspd_avg15min.wspd008) & (wspd_avg15min.wspd008<wspd_avg15min.wspd004))]
caso12_sdir=sdir_avg15min.loc[caso12.index]

caso13=wspd_avg15min.iloc[np.where((wspd_avg15min.wspd10>wspd_avg15min.wspd05) & (wspd_avg15min.wspd05<wspd_avg15min.wspd02) & (wspd_avg15min.wspd02>wspd_avg15min.wspd008) & (wspd_avg15min.wspd008<wspd_avg15min.wspd004))]
caso13_sdir=sdir_avg15min.loc[caso13.index]

caso14=wspd_avg15min.iloc[np.where((wspd_avg15min.wspd10<wspd_avg15min.wspd05) & (wspd_avg15min.wspd05<wspd_avg15min.wspd02) & (wspd_avg15min.wspd02<wspd_avg15min.wspd008) & (wspd_avg15min.wspd008>wspd_avg15min.wspd004))]
caso14_sdir=sdir_avg15min.loc[caso14.index]

caso15=wspd_avg15min.iloc[np.where((wspd_avg15min.wspd10<wspd_avg15min.wspd05) & (wspd_avg15min.wspd05<wspd_avg15min.wspd02) & (wspd_avg15min.wspd02>wspd_avg15min.wspd008) & (wspd_avg15min.wspd008<wspd_avg15min.wspd004))]
caso15_sdir=sdir_avg15min.loc[caso15.index]

caso16=wspd_avg15min.iloc[np.where((wspd_avg15min.wspd10<wspd_avg15min.wspd05) & (wspd_avg15min.wspd05>wspd_avg15min.wspd02) & (wspd_avg15min.wspd02<wspd_avg15min.wspd008) & (wspd_avg15min.wspd008<wspd_avg15min.wspd004))]
caso16_sdir=sdir_avg15min.loc[caso16.index]

numb=[None]*(16)
for i in range(16):
    n=i+1
    numb[i]=eval("caso" + str(n)).shape[0]
    print(i)



def plot_windrose(dataframe_wspd, dataframe_sdir, wspd_var, sdir_var,lab_height):
    new_labels = ["E", "N-E", "N", "N-W", "W", "S-W", "S", "S-E"]
    ax = WindroseAxes.from_ax(theta_labels=new_labels)
    ax.bar(np.array(dataframe_sdir[sdir_var]),np.array(dataframe_wspd[wspd_var]), bins=np.arange(0, 12, 1), normed=True, opening=0.8, edgecolor='white')
    ax.set_legend()
    plt.setp(ax.get_legend().get_texts(), fontsize='20')  # for legend text
    ax.set_title(lab_height, fontsize=20)

caso=eval("caso")
caso_sdir=eval("caso_sdir")
for i in range(len(caso.columns)):
    plot_windrose(caso, caso_sdir, caso2.columns[i], caso_sdir.columns[i], "Height: "+str(caso.columns[i][-3:])+ "m")



def plot_windrose_hist(dataframe_wspd, dataframe_sdir, wspd_var, sdir_var,lab_height):

    ax = WindroseAxes.from_ax(rmax=15) #This is for creating the axis of the wind rose rmax is the maximum frequency to represent in the windrose
    ax.bar(dataframe_sdir[sdir_var], dataframe_wspd[wspd_var],cmap=cm.OrRd, bins = np.array([0, 2, 4, 6, 8, 10, 12, 14, 16]),nsector=16,normed=True, opening=0.9, edgecolor='white') #This is to add the data to the axis
    #cmap is the colors to use in the wind rose. By default uses cm.OrRd
    #bins number of intervals of wind speed or vector with the intervals
    #nsector number of triangles in the wind rose
    #opening is the separation between the triangles 1 means without separation
    #normed= TRUE means displayed in percent
    ax.set_legend()
    ax.set_title(lab_height)
    #ax.box(datalogger1['WindDir_1'], datalogger1['WS_ms_1'], bins = np.array([0, 2, 4, 6, 8, 10, 12, 14, 16]))
    #ax.contourf(datalogger1['WindDir_1'], datalogger1['WS_ms_1'],cmap=cm.OrRd, bins = np.array([0, 2, 4, 6, 8, 10, 12, 14, 16]), normed=True)

    #Now we plot the histogram (frequency of each wind direction, for all wind speeds)
    table = ax._info['table'] #Resulting table from ax.bar each line represents a wind speed class and each column a wind direction class
    wd_freq = np.sum(table, axis=0)
    direction = ax._info['dir'] #List of wind directions used to compute the distribution by wind direction sector
    wind_sp= ax._info['bins'] #list of bins (limits) used for wind speeds

    fig1 = plt.figure()  # create a figure object
    ax2 = fig1.add_subplot(1, 1, 1)
    ax2.bar(np.arange(16), wd_freq, align='center', zorder=6)
    #ax2.yaxis.grid(color='gray',linestyle='dashed')
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.grid(b=True, which='major', color='k', linestyle='-',zorder=1)
    ax2.grid(b=True, which='minor', color='grey', linestyle='--', zorder=1)
    #ax2.grid(zorder=0)
    xlabels = ('N', '', 'NE', '', 'E', '', 'SE', '', 'S', '', 'SO', '', 'O', '', 'NO', '')
    xticks = np.arange(16)
    ax2.set_xticks(xticks)
    ax2.set_xticklabels(xlabels)
    return table

#In order to check the distribution of u,v,w and t from 3d sonics
# Plot
fig, axes = plt.subplots(1, 4, figsize=(10,2.5), dpi=100, sharex=True, sharey=True)
colors = ['tab:red', 'tab:blue', 'tab:green', 'tab:pink', 'tab:olive']

for i, (ax, cut) in enumerate(zip(axes.flatten(), df.cut.unique())):
    x = df.loc[df.cut==cut, 'depth']
    ax.hist(x, alpha=0.5, bins=100, density=True, stacked=True, label=str(cut), color=colors[i])
    ax.set_title(cut)

plt.suptitle('Probability Histogram of Diamond Depths', y=1.05, size=16)
ax.set_xlim(50, 70); ax.set_ylim(0, 1);
plt.tight_layout();


u01 = pd.DataFrame()
for i in range(len(sonics3d_filtered)):
    u01=pd.concat([u01,sonics3d_filtered[i].u01])