from Open_netcdf_files import open_datalogger_netcdf
from filters1b_sonics3d import filters1b_sonics3d, declination_correction
from collections import OrderedDict
from sonics3d_axis_rotations import first_rotation, second_rotation
import pandas as pd
import numpy as np
import datetime
from datetime import datetime
from datetime import timedelta
import matplotlib.pyplot as plt
# fit a second degree polynomial to the economic data
from numpy import arange
from pandas import read_csv
from scipy.optimize import curve_fit
from matplotlib import pyplot
import matplotlib.dates as md
import matplotlib.ticker as mticker
import matplotlib.ticker as mtick
from windrose import WindroseAxes, clean
from windrose import WindAxes
from matplotlib.ticker import AutoMinorLocator
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr

Freq = '20L'
dat_nb = 2  # dat_nb=1 refers to datalogger1 and dat_nb=2 refers to datalogger2
path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/3dsonics/u.nc'  # Path where it is u file
u = open_datalogger_netcdf(path, Freq, dat_nb)
#u = u['2019-09-06 00:00:00':'2019-09-09 00:00:00']
u = u.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

# path = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/netcdf_files/v.nc'  # Path where it is v file
path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/3dsonics/v.nc'  # Path where it is v file
v = open_datalogger_netcdf(path, Freq, dat_nb)
#v = v['2019-09-06 00:00:00':'2019-09-09 00:00:00']
v = v.replace(-9999, np.nan)  # This is to replace all the -9999 by nans


sonics3d = pd.concat([u, v], axis=1)
sonics3d_avg15min = sonics3d.resample('15min').mean()

path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/3dsonics/w.nc'  # Path where it is u file
w = open_datalogger_netcdf(path, Freq, dat_nb)
#u = u['2019-09-06 00:00:00':'2019-09-09 00:00:00']
w = w.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

w_divided_u=w.w01/u.u01
w_divided_u_15=w_avg15.w01/u_avg15.u01


#We create a function to calculate horizontal wind speed from u and v
def hor_wspd(sonics3d,comp_u,comp_v):
    hor_wspd = np.sqrt((sonics3d[comp_u])**2+(sonics3d[comp_v])**2)
    return hor_wspd

def wind_direction(wind_comp_daily,comp_u,comp_v):
    wind_dir = (np.degrees(np.arctan2(wind_comp_daily[comp_u], wind_comp_daily[comp_v])))+ 180
    return wind_dir


def wind_direction_3dsonics(wind_comp_daily_comp_u, wind_comp_daily_comp_v):
    wind_dir = (np.degrees(np.arctan2(wind_comp_daily_comp_u, wind_comp_daily_comp_v)))+ 180
    return wind_dir

def mean_sdir_3dsonics(wind_comp_u, wind_comp_v):
    #For wind direction we CAN'T apply directly the mean because we are averaging angles. That's why we first calculate the average for each wind component and then we calculate the mean wind direction
    wind_comp_mean_u= wind_comp_u.resample('15min', label='right').mean()
    wind_comp_mean_v= wind_comp_v.resample('15min', label='right').mean()
    wind_dir_mean_01=wind_direction_3dsonics(wind_comp_mean_u.u01, wind_comp_mean_v.v01)
    wind_dir_mean_03=wind_direction_3dsonics(wind_comp_mean_u.u03, wind_comp_mean_v.v03)
    sdir_mean = pd.concat([wind_dir_mean_01,wind_dir_mean_03],axis=1)
    sdir_mean.columns = ['sdir01','sdir03']
    del wind_dir_mean_01, wind_dir_mean_03
    return sdir_mean

sdir_3d_avg15=mean_sdir_3dsonics(u,v)

wspd_hor_01 = hor_wspd(sonics3d_avg15min, 'u01', 'v01')
wspd_hor_03 = hor_wspd(sonics3d_avg15min, 'u03', 'v03')
sonics3d_wspd_avg15min = pd.concat([wspd_hor_01, wspd_hor_03], axis=1)
sonics3d_wspd_avg15min.columns = ['wspd_hor_01', 'wspd_hor_03']

sonics3d_wspd_avg15min['diff_3_1']=sonics3d_wspd_avg15min.wspd_hor_03-sonics3d_wspd_avg15min.wspd_hor_01

sdir_mean_01 = wind_direction(sonics3d_avg15min, 'u01', 'v01')
sdir_mean_03 = wind_direction(sonics3d_avg15min, 'u03', 'v03')
sdir_avg15min = pd.concat([sdir_avg15min, sdir_mean_01,sdir_mean_03], axis=1)


def plot_windrose(dataframe_wspd, dataframe_sdir, wspd_var, sdir_var,lab_height):
    new_labels = ["E", "N-E", "N", "N-W", "W", "S-W", "S", "S-E"]
    ax = WindroseAxes.from_ax(theta_labels=new_labels)
    ax.bar(np.array(dataframe_sdir[sdir_var]),np.array(dataframe_wspd[wspd_var]), bins=np.arange(-0.3, 0.4, 0.1), normed=True, opening=0.8, edgecolor='white')
    #bins=np.arange(0, 12, 1)
    ax.set_legend(title='(u*3m-u*1m)')
    plt.setp(ax.get_legend().get_texts(), fontsize='20')  # for legend text
    plt.setp(ax.get_legend().get_title(), fontsize='20')  # for legend text
    ax.set_title(lab_height, fontsize=20)
    plt.rc('ytick', labelsize=28)
    plt.rc('xtick', labelsize=28)

plot_windrose(friction_velocities, sdir_3d_avg15, 'diff_3_1', 'sdir01','1m')

friction_velocities = friction_velocities.dropna()
sdir_3d_avg15 = sdir_3d_avg15.loc[friction_velocities.index]

frict=friction_velocities.loc[friction_velocities.index[4*24*7]:friction_velocities.index[4*24*9]]
sdir_test=sdir_3d_avg15.loc[friction_velocities.index[4*24*7]:friction_velocities.index[4*24*9]]


profile3d_whole_day =sonics3d_sdir_avg15min.mean(axis=0)

sonics3d_sdir_avg15min_6_14=sonics3d_sdir_avg15min.loc['2019-09-06 06:00:00':'2019-09-06 14:00:00']
profile3d_6_14 =sonics3d_sdir_avg15min_6_14.mean(axis=0)

sonics3d_sdir_avg15min_14_20=sonics3d_sdir_avg15min.loc['2019-09-06 14:00:00':'2019-09-06 20:00:00']
profile3d_14_20 =sonics3d_sdir_avg15min_14_20.mean(axis=0)

wspd = open_datalogger_netcdf(path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/2dsonics/wspd.nc', Freq='1S', dat_nb=1)
wspd = wspd.replace(-9999, np.nan)
#wspd = wspd.loc['2019-09-06 00:00:00':'2019-09-09 00:00:00']
#We do a 15-min average
wspd_avg15min = wspd.resample('15min',label='right').mean() #from 00:00:00.00 to 00:14:59.98

profile2d_whole_day = wspd_avg15min.mean(axis=0)

wspd_avg15min_6_14=wspd_avg15min.loc['2019-09-06 06:00:00':'2019-09-06 14:00:00']
profile2d_6_14 =wspd_avg15min_6_14.mean(axis=0)

wspd_avg15min_14_20=wspd_avg15min.loc['2019-09-06 14:00:00':'2019-09-06 20:00:00']
profile2d_14_20 =wspd_avg15min_14_20.mean(axis=0)

sdir = open_datalogger_netcdf(path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/2dsonics/sdir.nc', Freq='1S', dat_nb=1)
sdir = sdir.replace(-9999, np.nan)
sdir = sdir.loc['2019-09-06 00:00:00':'2019-09-07 00:00:00']
#We do a 15-min average
heights_2d = ([0.4, 0.8, 2, 5, 10])
heights_3d = ([1, 3])

def wind_profile():
    ###Plot whole period
    fig, ax3 = plt.subplots()
    for i in wspd_avg15min.index[0:289]:
        # ax1=plt.subplot(4, 3, 2)
        plt.rc('ytick', labelsize=28)
        plt.rc('xtick', labelsize=28)
        #plt.plot(profile2d_above6, heights_2d, '.-',markersize=10, label='2d sonics 15-min time periods wspd > 6 m/s at 2m ')
        plt.plot(wspd_avg15min.loc[i], heights_2d, '.-', color ='blue', markersize=10)
        # Draw the plot with error bars
        #plt.errorbar(profile2d_above5, heights_2d, xerr = profile2d_above5_uncert, yerr=None, capsize=5)
        #plt.plot(profile3d_above6[6:8], heights_3d, '.-',markersize=10, label='3d sonics 15-min time periods wspd > 6 m/s at 2m ')
        plt.plot(sonics3d_wspd_avg15min.loc[i], heights_3d, '.-', color='orange',markersize=10)
        #plt.errorbar(profile3d_above5[6:8], heights_3d, xerr = profile3d_above5_uncert[6:8], yerr=None, capsize=5)
        plt.yscale('log')
        plt.xlim(0, 10)
        #plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=1)
        plt.rc('ytick', labelsize=13)
        #plt.title('15-min time periods when wspd > 6 m/s at 2m ')
        plt.xlabel('Wind (m/s)', fontsize=16)
        plt.ylabel('Z (m)', fontsize=16)
        plt.grid(b=True, which='major', color='k', linestyle='-')
        plt.grid(b=True, which='minor', color='grey', linestyle='--')
        plt.tight_layout()
        fig.set_size_inches(16, 10)

for i in wspd_avg15min.index:
    plt.plot(wspd_avg15min.loc[i],heights_2d,'.-', color ='blue', markersize=10, label='2d sonics')
    # Draw the plot with error bars
    #plt.errorbar(profile2d_above5, heights_2d, xerr = profile2d_above5_uncert, yerr=None, capsize=5)
    #plt.plot(profile3d_above6[6:8], heights_3d, '.-',markersize=10, label='3d sonics 15-min time periods wspd > 6 m/s at 2m ')
    #plt.plot(profile3d_whole_day, heights_3d, '.-', color='orange',markersize=10, label='3d sonics_whole_6sept')
    #plt.errorbar(profile3d_above5[6:8], heights_3d, xerr = profile3d_above5_uncert[6:8], yerr=None, capsize=5)
    plt.yscale('log')
    plt.xlim(0, 10)
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=1)
    plt.rc('ytick', labelsize=13)
    #plt.title('15-min time periods when wspd > 6 m/s at 2m ')
    plt.xlabel('Wind (m/s)', fontsize=16)
    plt.ylabel('Z (m)', fontsize=16)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.tight_layout()
    fig.set_size_inches(16, 10)


    #Plot 2 subperiods First: from 6 to 14h Second: from 14 to 20h.
    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    #plt.plot(profile2d_above6_6_14, heights_2d, '.-',markersize=10, label='2d sonics 15-min time periods wspd > 6 m/s at 2m (6-14h)')
    #plt.plot(profile2d_above6_14_20, heights_2d, '.-',markersize=10, label='2d sonics 15-min time periods wspd > 6 m/s at 2m (14-20h)')
    #plt.plot(profile3d_above6_6_14[6:8], heights_3d, '.-',markersize=10, label='3d sonics 15-min time periods wspd > 6 m/s at 2m (6-14h)')
    #plt.plot(profile3d_above6_14_20[6:8], heights_3d, '.-',markersize=10, label='3d sonics 15-min time periods wspd > 6 m/s at 2m (14-20h) ')
    plt.plot(profile2d_above5_6_14, heights_2d, '.-', color='blue', markersize=10, label='2d sonics 15-min time periods wspd > 5 m/s at 2m (6-14h)')
    plt.errorbar(profile2d_above5_6_14, heights_2d, xerr = profile2d_above5_6_14_uncert , yerr=None, color='blue', capsize=5)
    plt.plot(profile2d_above5_14_20, heights_2d, '.-', color= 'green', markersize=10, label='2d sonics 15-min time periods wspd > 5 m/s at 2m (14-20h)')
    plt.errorbar(profile2d_above5_14_20, heights_2d, xerr = profile2d_above5_14_20_uncert , yerr=None, color= 'green', capsize=5)
    plt.plot(profile3d_above5_6_14[6:8], heights_3d, '.-', color ='brown', markersize=10, label='3d sonics 15-min time periods wspd > 5 m/s at 2m (6-14h)')
    plt.errorbar(profile3d_above5_6_14[6:8], heights_3d, xerr = profile3d_above5_6_14_uncert[6:8] , yerr=None, color ='brown', capsize=5)
    plt.plot(profile3d_above5_14_20[6:8], heights_3d, '.-', color='pink', markersize=10, label='3d sonics 15-min time periods wspd > 5 m/s at 2m (14-20h) ')
    plt.errorbar(profile3d_above5_14_20[6:8], heights_3d, xerr = profile3d_above5_14_20_uncert[6:8] , yerr=None,color='pink', capsize=5)

    #plt.plot(profile2d, heights_2d, '.-',markersize=10, label='2d sonics 15-min time periods whole day')
    #plt.plot(profile3d[6:8], heights_3d, '.-',markersize=10, label='3d sonics 15-min time periods whole day')
    plt.xlim(0, 10)
    plt.yscale('log')
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=1)
    plt.rc('ytick', labelsize=13)
    #plt.title('15-min time periods when wspd > 6 m/s at 2m ')
    plt.xlabel('Wind (m/s)', fontsize=16)
    plt.ylabel('Z (m)', fontsize=16)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.tight_layout()
    fig.set_size_inches(16, 10)


# define the true objective function
def objective(x, a, b, c):
    return a * x + b * x ** 2 + c

y_pred_1m =[]
y_pred_3m =[]
for i in wspd_avg15min.index:
    # choose the input and output variables
    #plt.rc('ytick', labelsize=28)
    #plt.rc('xtick', labelsize=28)
    #plt.grid(b=True, which='major', color='k', linestyle='-')
    #plt.grid(b=True, which='minor', color='grey', linestyle='--')
    if wspd_avg15min.loc[i,:].isnull().sum() > 0:
        y_pred_1m.append(np.nan)
        y_pred_3m.append(np.nan)
    else:
        x, y = heights_2d, wspd_avg15min.loc[i,:]
        # curve fit
        popt, pcov = curve_fit(objective, x, y)
        # summarize the parameter values
        a, b, c = popt
        print('y = %.5f * x + %.5f * x^2 + %.5f' % (a, b, c))
        # plot input vs output
        pyplot.scatter(x, y)
        # define a sequence of inputs between the smallest and largest known inputs
        x_line = np.array([0.4,0.6,0.8,1,1.2,1.4,1.6,1.8,2,2.2,2.4,2.6,2.8,3,3.2,3.4,3.6,3.8,4,6,8,9,10])
        # calculate the output for the range
        y_line = objective(x_line, a, b, c)
        y_pred_1m.append(y_line[3])
        y_pred_3m.append(y_line[13])
        # create a line plot for the mapping function
        pyplot.plot(x_line, y_line, '--', color='red')
        plt.scatter(x_line[3],y_line[3],marker='^',color='black')
        plt.scatter(x_line[13],y_line[13],marker='^',color='black')
        plt.scatter(heights_3d,sonics3d_wspd_avg15min.loc[i], color='green', marker='^')
        plt.xlabel('Z(m)', fontsize=28)
        plt.ylabel('Wind speed (m/s)', fontsize=28)
        pyplot.show()

y_pred=pd.DataFrame({'1m':y_pred_1m, '3m':y_pred_3m})
y_pred.index=sonics3d_wspd_avg15min.index

y_pred['diff_1m']=sonics3d_wspd_avg15min.wspd_hor_01-y_pred['1m']
y_pred['diff_3m']=sonics3d_wspd_avg15min.wspd_hor_03-y_pred['3m']



plt.figure()
plt.plot(y_pred.index,y_pred['diff_3m'], color='blue', label='Diff_3m')
plt.plot(y_pred.index,y_pred['diff_1m'], color='red', label='Diff_1m')
dateFmt = md.DateFormatter('%d%b')
xlocator = md.HourLocator(byhour=[12])
hours = md.DayLocator(interval=1)  # mark every day at 00min
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.gca().set_xlim(y_pred.index[0], y_pred.index[len(y_pred.index) - 1])
plt.xticks(rotation=30)
plt.gca().xaxis.set_major_formatter(dateFmt)
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
plt.ylabel('Diff_y', fontsize=32)
plt.rc('ytick', labelsize=12)
plt.rc('xtick', labelsize=12)
plt.yticks(fontsize=16)
plt.xticks(fontsize=16)
plt.legend()






plt.plot(sonics3d_sdir_avg15min.wspd_hor_01, color='red', label='original_3dsonic_1m')
plt.plot(y_pred['1m'], color='blue', label='extrapolated_2dsonic_1m')
plt.plot(sonics3d_sdir_avg15min.wspd_hor_03, color='orange', label='original_3dsonic_3m')
plt.plot(y_pred['3m'], color='green', label='extrapolated_2dsonic_3m')
dateFmt = md.DateFormatter('%d%b')
xlocator = md.HourLocator(byhour=[12])
hours = md.DayLocator(interval=1)  # mark every day at 00min
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.gca().set_xlim(sonics3d_sdir_avg15min.index[0], sonics3d_sdir_avg15min.index[len(sonics3d_sdir_avg15min.index) - 1])
plt.xticks(rotation=30)
plt.gca().xaxis.set_major_formatter(dateFmt)
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
plt.ylabel('u (m/s)', fontsize=32)
plt.rc('ytick', labelsize=12)
plt.rc('xtick', labelsize=12)
plt.yticks(fontsize=16)
plt.xticks(fontsize=16)
plt.legend(framealpha=0.3, frameon=True, fontsize=28, markerscale=8)

def plot_correlation(dataframe_fidas1,dataframe_fidas2,name_var1,name_var2,label_var, units_var):
    #len_dataframe1=len(dataframe_fidas1)
    #len_dataframe2=len(dataframe_fidas2)
    #if (len_dataframe1!=len_dataframe2) & (len_dataframe1>len_dataframe2):
    #    dataframe_fidas1=dataframe_fidas1[0:len_dataframe2]
    #elif (len_dataframe1!=len_dataframe2) & (len_dataframe2>len_dataframe1):
    #    dataframe_fidas2 = dataframe_fidas2[0:len_dataframe1]

    dataframe_fidas1.loc[dataframe_fidas2.index[dataframe_fidas2[name_var2].isnull()]] = np.nan
    dataframe_fidas2.loc[dataframe_fidas1.index[dataframe_fidas1[name_var1].isnull()]] = np.nan

    if name_var1 != '':
        dataframe_fidas1 = dataframe_fidas1[name_var1]
        dataframe_fidas2 = dataframe_fidas2[name_var2]
    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    #plt.scatter(sdir_mean['sdir008'], sdir_mean['sdir01'], marker='.',s=5)
    #plt.scatter(sdir_mean['sdir008'], sdir_mean['sdir02'],  marker='.',s=5)
    #plt.scatter(sdir_mean['sdir01'], sdir_mean['sdir02'],  marker='.',s=5)
    #plt.scatter(sdir_mean['sdir01'], sdir_mean['sdir03'],  marker='.',s=5)

    plt.scatter(dataframe_fidas1, dataframe_fidas2, marker='.',s=5,label=label_var)
    #We delete nan values because if not we can't apply linear regression
    dataframe_fidas1 = dataframe_fidas1.dropna()
    dataframe_fidas2 = dataframe_fidas2.dropna()

    model = LinearRegression().fit(np.array(dataframe_fidas1).reshape((-1, 1)),
                                   dataframe_fidas2)
    intercept = model.intercept_  # intercept
    slope = (model.coef_).item()  # slope
    corr, _ = pearsonr(dataframe_fidas1, dataframe_fidas2)
    # plot regression line
    plt.plot(dataframe_fidas1, slope * dataframe_fidas1 + intercept, color='brown', linewidth=2)

    # regression equations
    plt.text(dataframe_fidas2.min(),dataframe_fidas2.max(), 'y={:.2f}*x+{:.2f}  R={:.2f}'.format(slope, intercept, corr), color='brown', fontweight='bold',
             size=28)
    #dataframe_fidas1[0], dataframe_fidas2[-1]
    #plt.ylim(0, 360)
    #plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=30)
    plt.rc('xtick', labelsize=30)
    plt.title('Correlation')
    plt.ylabel((label_var+'_EC_surf'+ units_var),fontsize=28)
    plt.xlabel((label_var+'_LW'+ units_var),fontsize=28)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.tight_layout()


plot_correlation(ust_law_2,friction_velocities,'u_star_law_2','u_star_surf','u*', '(m/s)')