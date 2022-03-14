##Program to plot at the same time wind and particles/cm³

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
import matplotlib as mpl
import matplotlib.colors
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
from datetime import timedelta
import glob
from Open_netcdf_files import open_psd_level2_netcdf, open_datalogger_netcdf
from sklearn.linear_model import LinearRegression
from wind_direction_mean_functions import wind_components, wind_direction, mean_sdir
from numpy.ma import masked_array
dust_events_start_psd =['2019-09-04 12:00:00', '2019-09-06 12:00:00', '2019-09-17 18:00:00', '2019-09-19 12:00:00','2019-09-26 12:00:00','2019-09-29 12:00:00']
dust_events_end_psd =['2019-09-05 00:00:00', '2019-09-07 00:00:00', '2019-09-18 06:00:00', '2019-09-20 00:00:00','2019-09-27 00:00:00','2019-09-30 00:00:00']


interval_of_study_start_psd = dust_events_start_psd[1]
interval_of_study_end_psd = dust_events_end_psd[1]

date_time_s=(datetime.strptime(interval_of_study_start_psd, "%Y-%m-%d %H:%M:%S"))-timedelta(minutes=15) #15min in advance compared to the interval of psd
date_time_e=(datetime.strptime(interval_of_study_end_psd, "%Y-%m-%d %H:%M:%S"))-timedelta(seconds=1) #1s less compared to the interval of psd
interval_of_study_start = date_time_s.strftime("%Y-%m-%d %H:%M:%S")
interval_of_study_end =  date_time_e.strftime("%Y-%m-%d %H:%M:%S")

############## NETCDF FILES DATALOGGER 1 ################################
#We specify the frequency of the data (for instruments connected to datalogger 1 is always 1S) and the path where we have the netcdf files
Freq = '1S'
dat_nb=1 #dat_nb=1 for dataloger1 and dat_nb=2 for datalogger 2
path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1b/2dsonics/wspd.nc'  #Path where it is the wind speed file
wspd = open_datalogger_netcdf(path, Freq, dat_nb)
wspd = wspd.replace(-9999, np.nan) #This is to replace all the -9999 by nans

path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1b/2dsonics/sdir.nc'  #Path where it is the wind direction file
sdir = open_datalogger_netcdf(path, Freq, dat_nb)
sdir = sdir.replace(-9999, np.nan) #This is to replace all the -9999 by nans

path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1b/rtd_temp/t.nc'  #Path where it is the temperature file
t= open_datalogger_netcdf(path, Freq, dat_nb)
t = t.replace(-9999, np.nan) #This is to replace all the -9999 by nans

path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1b/temp_rh/t005.nc'  #Path where it is the temperature at 0,5m file
t005= open_datalogger_netcdf(path, Freq, dat_nb)
t005 = t005.replace(-9999, np.nan) #This is to replace all the -9999 by nans

path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1b/temp_rh/rh005.nc'  #Path where it is the relative humidity at 0.5m file
rh005 = open_datalogger_netcdf(path, Freq, dat_nb)
rh005 = rh005.replace(-9999, np.nan) #This is to replace all the -9999 by nans

path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1b/reflectometers/smch1.nc'  #Path where it is the smch1 file
smch1 = open_datalogger_netcdf(path, Freq, dat_nb)
smch1 = smch1.replace(-9999, np.nan) #This is to replace all the -9999 by nans

path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1b/reflectometers/smch2.nc'  #Path where it is the smch2 file
smch2 = open_datalogger_netcdf(path, Freq, dat_nb)
smch2 = smch2.replace(-9999, np.nan) #This is to replace all the -9999 by nans

path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1b/reflectometers/smcv.nc'  #Path where it is the smcv file
smcv = open_datalogger_netcdf(path, Freq, dat_nb)
smcv = smcv.replace(-9999, np.nan) #This is to replace all the -9999 by nans



################# TIME PERIODS FOR FILES FROM DATALOGGER 1 ######################
#We specify the dates to have the same timestamp than with the fidas data
wspd = wspd.loc[interval_of_study_start:interval_of_study_end]
sdir = sdir.loc[interval_of_study_start:interval_of_study_end]
t = t.loc[interval_of_study_start:interval_of_study_end]
t005 = t005.loc[interval_of_study_start:interval_of_study_end]
rh005 = rh005.loc[interval_of_study_start:interval_of_study_end]
smch1 = smch1.loc[interval_of_study_start:interval_of_study_end]
smch2 = smch2.loc[interval_of_study_start:interval_of_study_end]
smcv = smcv.loc[interval_of_study_start:interval_of_study_end]

################ 15 MIN AVG FOR FILES FROM DATALOGGER 1 #########################
#We do a 15-min average for wind speed, temperature, relative humidity and soil humidity
wspd_avg15min = wspd.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00
t_avg15min = t.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00
t005_avg15min = t005.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00
rh005_avg15min = rh005.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00
smch1_avg15min = smch1.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00
smch2_avg15min = smch2.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00
smcv_avg15min = smcv.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00

#We calculate the wind components for each height at 1s resolution
wind_comp_004=wind_components(wspd.wspd004,sdir.sdir004)
wind_comp_008=wind_components(wspd.wspd008,sdir.sdir008)
wind_comp_02=wind_components(wspd.wspd02,sdir.sdir02)
wind_comp_05=wind_components(wspd.wspd05,sdir.sdir05)
wind_comp_10=wind_components(wspd.wspd10,sdir.sdir10)
wind_comp = pd.concat([wind_comp_004,wind_comp_008,wind_comp_02,wind_comp_05,wind_comp_10], axis=1)
wind_comp.columns=['U_004','V_004','U_008','V_008','U_02','V_02','U_05','V_05','U_10','V_10']
del wind_comp_02, wind_comp_008, wind_comp_004, wind_comp_10, wind_comp_05

#We do a 15-min average for wind direction
sdir_avg15min = mean_sdir(wind_comp) #We calculate 15min avg wind direction of 2 sonics


############## NETCDF FILES FIDAS1_UPPER AND FIDAS2_LOWER ################################
#Specify the path of the file that you want to open
path_lower='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev2/fidas2_lower/psd_lower_15avg_20190903_111500.nc'
path_upper='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev2/fidas1_upper/psd_upper_15avg_20190903_111500.nc'

### We open all the netcdf files of the campaign and save each one in one element of a list (array of arrays)
psd_dataframe_upper, diameters = open_psd_level2_netcdf(path_upper)
psd_dataframe_upper = psd_dataframe_upper.replace(-9999, np.nan)
psd_dataframe_lower, diameters = open_psd_level2_netcdf(path_lower)
psd_dataframe_lower= psd_dataframe_lower.replace(-9999, np.nan)

#We select only our period of interest
psd_dataframe_upper = psd_dataframe_upper.loc[interval_of_study_start_psd:interval_of_study_end_psd]
psd_dataframe_lower = psd_dataframe_lower.loc[interval_of_study_start_psd:interval_of_study_end_psd]


###We calculate the ratio of P/cm³ between upper and lower fidas
Ratio_lower_upper= psd_dataframe_lower/psd_dataframe_upper

### We calculate the relative percentage of each size range
all_row_values = []
for idx1 in range(len(psd_dataframe_upper)):
    #print(idx1)
    row_values=[]
    for idx2 in range(psd_dataframe_upper.shape[1]):
        #print(idx2)
        value = 100*(psd_dataframe_upper.iloc[idx1,idx2]/(psd_dataframe_upper.iloc[idx1].sum()))
        row_values.append(value)
    #print(row_values)
    all_row_values.append(row_values)

psd_dataframe_upper_relative_N = pd.DataFrame(all_row_values)
psd_dataframe_upper_relative_N.index= psd_dataframe_upper.index


fig, ax1 = plt.subplots()
figure=ax1.imshow(psd_dataframe_upper_relative_N.T, origin='lower', aspect='auto')
fig.colorbar(figure, ax=ax1)


#We calculate to total particle number concentration from 0.1 to 27 micrometers
psd_dataframe_upper['Cn'] = psd_dataframe_upper.iloc[:,0:78].sum(axis=1)
psd_dataframe_lower['Cn'] = psd_dataframe_lower.iloc[:,0:78].sum(axis=1)

dlogd=[(math.log(diameters.diam_mean[idx+1]) - math.log(diameters.diam_mean[idx])) for idx in range(len(diameters)-1)]

### We calculate mass from dN (P/cm³) for each interval
rho = 2.5*pow(10, 12) #dust density=2.5g/cm³=2.5*10¹2 microgramos/m³
psd_dataframe_upper_mass= pd.DataFrame(index=psd_dataframe_upper.index)
for idx, i in enumerate(diameters.diam_mean):
    print(i, idx)
    psd_dataframe_upper_mass[idx] = (psd_dataframe_upper[idx]).apply(lambda x: x*1*pow(10, 6)*math.pi* rho * (1 / 6)*((i*pow(10, -6))**3))



PRUEBA=psd_dataframe_upper.iloc[0:4,72:78]

ax1.set_yscale('log')


# Only label every 20th value
ticks_to_use = PRUEBA.index
labels = [ i.strftime("%-H:%M") for i in ticks_to_use ]
ax.set_xticklabels(labels)
ax.set_xticks(ticks_to_use)

# Set format of labels (note year not excluded as requested)
labels = [ i.strftime("%-H:%M") for i in ticks_to_use ]

# Now set the ticks and labels
ax.set_xticks(ticks_to_use)
ax.set_xticklabels(labels)




########################################################################################################
# daily plot x==1; monthly plot x==2; hourly plot x==3
x = 2

# Select observations between two datetimes
#datalogger8=datalogger1.loc['2019-09-08 00:00:00':'2019-09-09 00:00:00']
if x == 1:
    hours = md.HourLocator(interval=2) #interval=2 means mark every two hours at 00min
    dateFmt = md.DateFormatter('%d%b %H:%M')
    xlocator = md.HourLocator(interval=1) #interval=1 means mark every hour

if x == 2:
    hours = md.DayLocator(interval=1) #mark every day at 00min
    dateFmt = md.DateFormatter('%d%b')
    xlocator = md.HourLocator(byhour=[12]) #Limits the datetimes to those whose hours are equal to 12

if x == 3:
    hours = md.MinuteLocator(interval=30)
    dateFmt = md.DateFormatter('%d%b %H:%M')
    xlocator = md.MinuteLocator(byminute=[0, 15, 30, 45], interval=1)
############################################################################################################

def ratio_PSD_lower_upper(Ratio_lower_upper):

    Ratio_lower_upper = Ratio_lower_upper.replace([np.inf], np.nan)
    fig, ax = plt.subplots()
    levels = [-20,-10,0,1,10,20,100,3000]

    # pick the desired colormap, sensible levels, and define a normalization
    # instance which takes data values and translates those into levels.
    cmap = plt.get_cmap('jet')
    norm = matplotlib.colors.BoundaryNorm(levels, ncolors=cmap.N, clip=True)

    cm=ax.pcolormesh(Ratio_lower_upper.index, diameters.diam_mean, Ratio_lower_upper.T, cmap=cmap, norm=norm,shading='nearest')
    fig.colorbar(cm, ax=ax)

    # create 7 boundaries between 0 and 0.6, to have 6 intervals
    boundaries = np.array([-20,-15,-10,5,1,5,10,20,30,50,100,300,500,1200,3000])
    # create list of 7(!) colors from colormap
    cmap_reds = plt.cm.get_cmap('Reds', len(boundaries))
    colors = list(cmap_reds(np.arange(len(boundaries))))
    # replace first color with white
    #colors[0] = "white"
    cmap = matplotlib.colors.ListedColormap(colors[:-1], "")
    # set over-color to last color of list
    cmap.set_over(colors[-1])
    cm= ax.pcolormesh(Ratio_lower_upper.index, diameters.diam_mean, Ratio_lower_upper.T, cmap=cmap, norm=mpl.colors.BoundaryNorm(boundaries, ncolors=len(boundaries) - 1, clip=False), shading='auto')
    plt.set_yscale('log')
    plt.colorbar(cm, extend="max")
    plt.show()




    xlist = Ratio_lower_upper.index
    ylist = diameters['diam_mean']
    X, Y = np.meshgrid(xlist, ylist)
    Z = Ratio_lower_upper.T
    fig, ax = plt.subplots(1, 1)
    cp = ax.contourf(X, Y, Z)
    ax.set_yscale('log')
    cb=fig.colorbar(cp)  # Add a colorbar to a plot
    cbar.mappable.set_clim(0, 1)
    ax.set_title('Filled Contours Plot')
    # ax.set_xlabel('x (cm)')
    ax.set_ylabel('y (cm)')
    plt.show()


    Ratio_lower_upper.to_numpy()
    [i for i in Ratio_lower_upper.index]
    [i for i in diameters.diam_mean]

    fig, ax = plt.subplots()

    im, cbar = heatmap(Ratio_lower_upper.to_numpy(), [i for i in Ratio_lower_upper.index], [i for i in diameters.diam_mean], ax=ax,
                       cmap="YlGn", cbarlabel="harvest [t/year]")

    v1 = -1 + 2 * np.random.rand(50, 150)
    v1a = masked_array(Ratio_lower_upper, Ratio_lower_upper > 1)
    v1b = masked_array(Ratio_lower_upper, Ratio_lower_upper <= 1)
    fig, ax = plt.subplots()
    pa = ax.imshow(v1a.T, cmap=cm.Reds,origin='lower', aspect='auto' )
    cba = plt.colorbar(pa, shrink=0.25)
    pb = ax.imshow(v1b.T, cmap=cm.winter,origin='lower', aspect='auto')
    cbb = plt.colorbar(pb, shrink=0.25)
    plt.xlabel('Day')
    plt.ylabel('Depth')
    cba.set_label('positive')
    cbb.set_label('negative')
    plt.show()

    seaborn.heatmap(F_diffusive_mass.iloc[:, :-1], cmap=cmap)
    def heatmap(data, row_labels, col_labels, ax=None,
                cbar_kw={}, cbarlabel="", **kwargs):
        """
        Create a heatmap from a numpy array and two lists of labels.

        Parameters
        ----------
        data
            A 2D numpy array of shape (N, M).
        row_labels
            A list or array of length N with the labels for the rows.
        col_labels
            A list or array of length M with the labels for the columns.
        ax
            A `matplotlib.axes.Axes` instance to which the heatmap is plotted.  If
            not provided, use current axes or create a new one.  Optional.
        cbar_kw
            A dictionary with arguments to `matplotlib.Figure.colorbar`.  Optional.
        cbarlabel
            The label for the colorbar.  Optional.
        **kwargs
            All other arguments are forwarded to `imshow`.
        """

        if not ax:
            ax = plt.gca()

        # Plot the heatmap
        im = ax.imshow(data, **kwargs)

        # Create colorbar
        cbar = ax.figure.colorbar(im, ax=ax, **cbar_kw)
        cbar.ax.set_ylabel(cbarlabel, rotation=-90, va="bottom")

        # We want to show all ticks...
        ax.set_xticks(np.arange(data.shape[1]))
        ax.set_yticks(np.arange(data.shape[0]))
        # ... and label them with the respective list entries.
        #ax.set_xticklabels(col_labels)
        #ax.set_yticklabels(row_labels)

        # Let the horizontal axes labeling appear on top.
        ax.tick_params(top=True, bottom=True,
                       labeltop=False, labelbottom=True)

        # Rotate the tick labels and set their alignment.
        plt.setp(ax.get_xticklabels(), rotation=-30, ha="right",
                 rotation_mode="anchor")

        # Turn spines off and create white grid.
        for edge, spine in ax.spines.items():
            spine.set_visible(False)

        ax.set_xticks(np.arange(data.shape[1] + 1) - .5, minor=True)
        ax.set_yticks(np.arange(data.shape[0] + 1) - .5, minor=True)
        ax.grid(which="minor", color="w", linestyle='-', linewidth=3)
        ax.tick_params(which="minor", bottom=False, left=False)

        return im, cbar

def plot_size_dist(psd_dataframe_upper):
    #fig, ax3 = plt.subplots()
    fig, (ax1) = plt.subplots(1, sharex=True,gridspec_kw={'hspace': 0.07})

    #Subplot total number particles
    ax1.plot(diameters['diam_mean'], psd_dataframe_upper.iloc[0,0:78], '.-', markersize=5, label='PSD', color='red')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax1.set_ylabel('P/cm³',fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())

fig, ax = plt.subplots()
ax.scatter(axis_x,diameters.diam_mean)
ax.yaxis.set_minor_locator(AutoMinorLocator())
ax.grid()
ax.set_yscale('log')


ax.imshow(psd_dataframe_upper.T.to_numpy())
ax.set_xlim(PRUEBA.index[0], PRUEBA.index[len(PRUEBA.index)-1])


def contour_nb_concent_per_size(psd):
    xlist = psd_dataframe_upper_relative_N.index
    ylist = diameters['diam_mean']
    X, Y = np.meshgrid(xlist, ylist)
    Z = psd_dataframe_upper_relative_N.T
    fig, ax = plt.subplots(1, 1)
    cp = ax.contourf(X, Y, Z)
    ax.set_yscale('log')
    fig.colorbar(cp)  # Add a colorbar to a plot
    ax.set_title('Filled Contours Plot')
    # ax.set_xlabel('x (cm)')
    ax.set_ylabel('y (cm)')
    plt.show()

    fig, ax = plt.subplots()
    plt.contour(psd_dataframe_upper.index, diameters['diam_mean'], (psd_dataframe_upper.T).iloc[0:78, :], 20, cmap='RdGy')
    plt.colorbar()
    ax.set_yscale('log')

def plot_total_nb_concent(psd_dataframe_upper, psd_dataframe_lower):
    #fig, ax3 = plt.subplots()
    fig, (ax1,ax2) = plt.subplots(2, sharex=True,gridspec_kw={'hspace': 0.07})

    #Subplot total number particles
    ax1.plot(psd_dataframe_upper.index, psd_dataframe_upper['Cn'], '.-', markersize=2, label='Total P/cm³ at 3.47m', color='red')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax1.set_ylabel('P/cm³',fontsize=16)
    ax1.set_ylim(bottom=0, top = 1200)
    plt.rc('ytick', labelsize=13)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xlim(psd_dataframe_upper.index[0], psd_dataframe_upper.index[len(psd_dataframe_upper.index)-1])
    ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

    #Subplot total number particles
    ax2.plot(psd_dataframe_lower.index, psd_dataframe_lower['Cn'], '.-', markersize=2, label='Total P/cm³ at 1.69m', color='blue')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    ax2.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax2.set_ylabel('P/cm³',fontsize=16)
    ax2.set_ylim(bottom=0, top = 1200)
    plt.rc('ytick', labelsize=13)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xlim(psd_dataframe_upper.index[0], psd_dataframe_upper.index[len(psd_dataframe_upper.index)-1])
    ax2.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax2.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax2.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

def plot_total_nb_concent_and_wind(psd_dataframe_upper, psd_dataframe_lower, wspd_avg15min, sdir_avg15min):
    #fig, ax3 = plt.subplots()
    fig, (ax1, ax2, ax4) = plt.subplots(3, sharex=True,gridspec_kw={'hspace': 0.07})

    #Subplot total number particles
    ax1.plot(psd_dataframe_upper.index, psd_dataframe_upper['Cn'], '.-', markersize=2, label='Total P/cm³ at 3.47m', color='red')
    #ax1.plot(psd_dataframe_lower.index, psd_dataframe_lower['Cn'], '.-', markersize=2, label='Total P/cm³ at 1.69m', color='blue')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax1.set_ylabel('P/cm³',fontsize=16)
    ax1.set_ylim(bottom=0, top = 1200)
    plt.rc('ytick', labelsize=13)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xlim(psd_dataframe_upper.index[0], psd_dataframe_upper.index[len(psd_dataframe_upper.index)-1])
    ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

    #Subplot wind speed
    ax2.plot(wspd_avg15min.index, wspd_avg15min['wspd004'], label='wspd at 0.4m', color=(252 / 255, 209 / 255, 197 / 255))
    ax2.plot(wspd_avg15min.index, wspd_avg15min['wspd008'], label='wspd at 0.8m', color=(112 / 255, 160 / 255, 205 / 255))
    ax2.plot(wspd_avg15min.index, wspd_avg15min['wspd02'], label='wspd at 2m', color=(178 / 255, 178 / 255, 178 / 255))
    ax2.plot(wspd_avg15min.index, wspd_avg15min['wspd05'], label='wspd at 5m', color=(128 / 255, 205 / 255, 193 / 255))
    ax2.plot(wspd_avg15min.index, wspd_avg15min['wspd10'], label='wspd at 10m', color=(153 / 255, 0 / 255, 2 / 255))
    ax2.set_ylabel('Wind (m/s)', fontsize=16)
    ax2.set_ylim(bottom=0, top = 15)
    #ax2.margins(0)
    leg = ax2.legend(framealpha=1, frameon=True, fontsize=12, markerscale=7, loc='best')
    leg_lines = leg.get_lines()
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    ax2.set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index)-1])
    ax2.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax2.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax2.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    ax3 = ax2.twinx()
    mn, mx = ax2.get_ylim()
    ax3.set_ylim(mn * 3600 / 1000, mx * 3600 / 1000)
    ax3.set_yticks(np.linspace(mn, mx * 3600 / 1000, 7))
    ax3.set_ylabel('Wind (km/h)', fontsize=16)

    #Subplot wind direction
    ax4.plot(sdir_avg15min.index, sdir_avg15min['sdir004'], label='sdir at 0.4m', color=(252 / 255, 209 / 255, 197 / 255))
    ax4.plot(sdir_avg15min.index, sdir_avg15min['sdir008'], label='sdir at 0.8m', color=(112 / 255, 160 / 255, 205 / 255))
    ax4.plot(sdir_avg15min.index, sdir_avg15min['sdir02'], label='sdir at 2m', color=(178 / 255, 178 / 255, 178 / 255))
    ax4.plot(sdir_avg15min.index, sdir_avg15min['sdir05'], label='sdir at 5m', color=(128 / 255, 205 / 255, 193 / 255))
    ax4.plot(sdir_avg15min.index, sdir_avg15min['sdir10'], label='sdir at 10m', color=(153 / 255, 0 / 255, 2 / 255))
    ax4.set_ylabel('Wind direction (º)', fontsize=16)
    ax4.set_ylim(bottom=0, top=360)
    #ax2.margins(0)
    leg = ax4.legend(framealpha=0.7, frameon=True, fontsize=12, markerscale=7, loc='best')
    leg_lines = leg.get_lines()
    ax4.set_yticks([0, 90, 180, 270, 360])
    ax4.grid(b=True, which='major', color='k', linestyle='-')
    ax4.grid(b=True, which='minor', color='grey', linestyle='--')
    ax4.set_xlim(sdir_avg15min.index[0], sdir_avg15min.index[len(sdir_avg15min.index)-1])
    ax4.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax4.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax4.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

def temp_rh_soil_humidity(t_avg15min, t005_avg15min, rh005_avg15min, smch1_avg15min, smch2_avg15min, smcv_avg15min):
    #fig, ax3 = plt.subplots()
    fig, (ax1, ax2, ax4) = plt.subplots(3, sharex=True,gridspec_kw={'hspace': 0.07})

    #Subplot air temperature
    ax1.plot(t_avg15min.index, t_avg15min['t01'], label='temp. at 1m', color=(252 / 255, 209 / 255, 197 / 255))
    ax1.plot(t_avg15min.index, t_avg15min['t02'], label='temp. at 2m', color=(178 / 255, 178 / 255, 178 / 255))
    ax1.plot(t_avg15min.index, t_avg15min['t04'], label='temp. at 4m', color=(128 / 255, 205 / 255, 193 / 255))
    ax1.plot(t_avg15min.index, t_avg15min['t08'], label='temp. at 8m', color=(153 / 255, 0 / 255, 2 / 255))
    ax1.set_ylabel('Temperature (º)', fontsize=16)
    ax1.set_ylim(bottom=10, top=45)
    #ax2.margins(0)
    leg = ax1.legend(framealpha=0.8, frameon=True, fontsize=12, markerscale=7, loc='best')
    leg_lines = leg.get_lines()
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    ax1.set_xlim(t_avg15min.index[0], t_avg15min.index[len(t_avg15min.index)-1])
    ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

    #Subplot temp and relative humidity at 0.5m
    ax3 = ax2.twinx()
    ax3.set_ylabel('RH (%)',fontsize=13)
    ax3.set_yticks(np.linspace(5,85,9))
    ax3.set_ylim(5, 85)
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    lns2=ax3.plot(rh005_avg15min.index, rh005_avg15min['rh005'], label='rel. hum. at 0.5m', color='blue')
    lns1=ax2.plot(t005_avg15min.index, t005_avg15min['t005'], label='temp. at 0.5m', color='red')
    lns=lns1+lns2
    labs=[l.get_label() for l in lns]
    ax2.legend(lns,labs,loc='upper right',fontsize=12, markerscale=4) #Legend
    ax2.set_ylabel('Temperature (º)',fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    ax2.set_yticks(np.linspace(15,55,9))
    ax2.set_ylim(15, 55)
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xlim(rh005_avg15min.index[0], rh005_avg15min.index[len(rh005_avg15min.index)-1])
    ax2.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax2.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax2.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

    #Subplot soil humidity
    ax4.plot(smch1_avg15min.index, smch1_avg15min['smch1'], label='VWC1', color=(252 / 255, 209 / 255, 197 / 255))
    ax4.plot(smch2_avg15min.index, smch2_avg15min['smch2'], label='VWC2', color=(128 / 255, 205 / 255, 193 / 255))
    ax4.plot(smcv_avg15min.index, smcv_avg15min['smcv'], label='VWC3', color=(153 / 255, 0 / 255, 2 / 255))
    ax4.set_ylabel('VWC (%)', fontsize=16)
    ax4.set_ylim(bottom=0, top=0.27)
    #ax2.margins(0)
    leg = ax4.legend(framealpha=1, frameon=True, fontsize=12, markerscale=7, loc='best')
    leg_lines = leg.get_lines()
    ax4.grid(b=True, which='major', color='k', linestyle='-')
    ax4.grid(b=True, which='minor', color='grey', linestyle='--')
    ax4.set_xlim(smch1_avg15min.index[0], smch1_avg15min.index[len(smch1_avg15min.index)-1])
    ax4.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax4.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax4.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

