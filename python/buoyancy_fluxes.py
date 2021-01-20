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
import numpy as np
import matplotlib.cm as cm
from scipy import stats
import math
from sklearn.linear_model import LinearRegression
from Open_netcdf_files import open_friction_vel_netcdf

rho = 1.2  # air density; constant?
cp = 1004  # [J kg-1 K-1] = [W s kg-1 K-1] = [m2 s-2 K-1]

#Open buoyancy fluxes netcdf files
path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev2/friction_vel/buoy_1m_new_filter.nc'
buoy_1m = open_friction_vel_netcdf(path)
#We replace -9999 values by nans
buoy_1m = buoy_1m.replace(-9999, np.nan)
w01T01 = buoy_1m/(rho*cp)
w01T01.columns = ['w01T01']

path2='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev2/friction_vel/buoy_3m_new_filter.nc'
buoy_3m = open_friction_vel_netcdf(path2)
buoy_3m = buoy_3m.replace(-9999, np.nan)
w03T03 = buoy_3m/(rho*cp)
w03T03.columns = ['w03T03']

#Open temperature file
t005 = open_datalogger_netcdf(path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1b/temp_rh/t005.nc', Freq='1S', dat_nb=1)
t005 = t005.replace(-9999, np.nan)
#We do a 15-min average
t005_avg15min = t005.resample('15min',label='right').mean() #from 00:00:00.00 to 00:14:59.98

#Open pressure file
p = open_datalogger_netcdf(path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1b/barometer/p015.nc', Freq='1S', dat_nb=1)
p = p.replace(-9999, np.nan)
#We do a 15-min average
p_avg15min = p.resample('15min',label='right').mean() #from 00:00:00.00 to 00:14:59.98

#Open relative humidity file
rh005 = open_datalogger_netcdf(path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1b/temp_rh/rh005.nc', Freq='1S', dat_nb=1)
rh005 = rh005.replace(-9999, np.nan)
#We do a 15-min average
rh005_avg15min = rh005.resample('15min',label='right').mean() #from 00:00:00.00 to 00:14:59.98

#We first calculate saturated vapour pressure using Teten formula (in this formula temperature in ºC)
e_w=list(range(len(t005_avg15min)))
for i in range(len(t005_avg15min)):
    e_w[i] = 6.1078*(10**((7.5*t005_avg15min.iloc[i,0])/(237.3+t005_avg15min.iloc[i,0]))) #units hPa

e_w=pd.DataFrame(e_w, columns=['e_w'])
e_w.index=t005_avg15min.index

#We calculate e (vapour pressure) through relative humidity and e_w  RH= e/e_w(Ts)
e=list(range(len(t005_avg15min)))
for i in range(len(t005_avg15min)):
    e[i] = (rh005_avg15min.iloc[i,0]/100)*e_w.iloc[i,0]

e=pd.DataFrame(e, columns=['e'])
e.index=t005_avg15min.index

#We determine r=mv/md=0.622*e/(p-e)
r=list(range(len(t005_avg15min)))
for i in range(len(t005_avg15min)):
    r[i] = 0.622*e.iloc[i,0]/(p_avg15min.iloc[i,0]-e.iloc[i,0])

r=pd.DataFrame(r, columns=['r'])
r.index=t005_avg15min.index

#We calculate q=r/1+r
q=list(range(len(t005_avg15min)))
for i in range(len(t005_avg15min)):
    q[i] = r.iloc[i,0]/(1+r.iloc[i,0])

q = pd.DataFrame(q, columns=['q'])
q.index=t005_avg15min.index

#We calculate specific R for moist air
R_m_air=list(range(len(t005_avg15min)))
R_d= 287.05 #Units [ J Kg⁻1 K⁻1]
for i in range(len(t005_avg15min)):
    R_m_air[i] = R_d*(1+0.608*q.iloc[i,0])

R_m_air=pd.DataFrame(R_m_air, columns=['R_m_air'])
R_m_air.index=t005_avg15min.index

#Air density rho_air = P/ (R_m_air * T)
rho_m_air=list(range(len(t005_avg15min)))
for i in range(len(t005_avg15min)):
    rho_m_air[i] = (p_avg15min.iloc[i,0]*100)/(R_m_air.iloc[i,0]*(t005_avg15min.iloc[i,0]+273.15))

rho_m_air = pd.DataFrame(rho_m_air, columns=['rho_m_air'])
rho_m_air.index=t005_avg15min.index


#We recalculate buoyancy fluxes with the new values of air density and assuming cp=1004 [J kg-1 K-1] = [W s kg-1 K-1] = [m2 s-2 K-1]
buoy_1m_recalculated = rho_m_air['rho_m_air']*cp*w01T01['w01T01']
buoy_1m_recalculated = pd.DataFrame(buoy_1m_recalculated, columns=['buoy_1m_rec'])
buoy_3m_recalculated = rho_m_air['rho_m_air']*cp*w03T03['w03T03']
buoy_3m_recalculated = pd.DataFrame(buoy_3m_recalculated, columns=['buoy_3m_rec'])

############## SELECT TYPE OF PLOT ################################
########################################################################################################
def type_plot(x):
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    if x == 1:
        hours = md.HourLocator(interval=2) #interval=2 means mark every two hours at 00min
        dateFmt = md.DateFormatter('%d%b %H:%M')
        xlocator = md.HourLocator(interval=1) #interval=1 means mark every hour

    if x == 2:
        hours = md.DayLocator(interval=2) #mark every day at 00min
        dateFmt = md.DateFormatter('%d%b')
        xlocator = md.HourLocator(byhour=[0]) #Limits the datetimes to those whose hours are equal to 12

    if x == 3:
        hours = md.MinuteLocator(interval=30)
        dateFmt = md.DateFormatter('%d%b %H:%M')
        xlocator = md.MinuteLocator(byminute=[0, 15, 30, 45], interval=1)
    return hours, dateFmt, xlocator
############################################################################################################

def plot_variables(dataframe1,dataframe2,name_var1,name_var2,units_var,x, path_folder,name_plot):
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    hours, dateFmt, xlocator = type_plot(x)
    fig, ax3 = plt.subplots()
    #plt.scatter(L01.index, L01, label='L at 1m', marker='.',s=2, color='red')
    #plt.scatter(L03.index, L03, label='L at 3m', marker='.',s=2, color='orange')
    plt.plot(dataframe1.index, dataframe1[name_var1], '.-', markersize=2, label=(name_var1), color='red')
    plt.plot(dataframe2.index, dataframe2[name_var2], '.-', markersize=2, label=(name_var2), color='blue')
    #plt.plot(dataframe1.index, dataframe3[name_var3], '.-', markersize=2, label=(name_var3), color='orange')
    #plt.plot(dataframe2.index, dataframe4[name_var4], '.-', markersize=2, label=(name_var4), color='purple')
    #plt.plot(dataframe.index, L03, '.-', markersize=2, label='L at 3m', color='orange')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=25, markerscale=4)
    plt.rc('ytick', labelsize=32)
    plt.rc('xtick', labelsize=20)
    # plt.title('Info')
    plt.ylabel((units_var),fontsize=30)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(dataframe1.index[0], dataframe1.index[len(dataframe1.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    #plt.tight_layout()
    fig.set_size_inches(16, 10)
    fig.savefig(path_folder + name_plot)

path_folder = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/surface_fluxes/'
plot_variables(buoy_1m,buoy_3m,'buoy_1m','buoy_3m','Buoy_flux [W m⁻2]',2, path_folder,'buoy_fluxes_ec_whole_campaign.png')
plot_variables(buoy_1m_recalculated,buoy_3m_recalculated,'buoy_1m_rec','buoy_3m_rec','Buoy_flux [W m⁻2]',2, path_folder,'buoy_fluxes_rec_ec_whole_campaign.png')
#plot_variables(buoy_1m,buoy_3m,buoy_1m_recalculated,buoy_3m_recalculated,'buoy_1m','buoy_3m','buoy_1m_rec','buoy_3m_rec','Buoy_flux [W m⁻2]',2, path_folder,'buoy_fluxes_orig&rec_ec_whole_campaign.png')

#Example specific day
buoy_1m_specific = buoy_1m['2019-09-06 00:00:00':'2019-09-08 00:00:00']
buoy_3m_specific = buoy_3m['2019-09-06 00:00:00':'2019-09-08 00:00:00']
buoy_1m_rec_specific = buoy_1m_recalculated['2019-09-06 00:00:00':'2019-09-08 00:00:00']
buoy_3m_rec_specific = buoy_3m_recalculated['2019-09-06 00:00:00':'2019-09-08 00:00:00']

plot_variables(buoy_1m_specific,buoy_3m_specific,'buoy_1m','buoy_3m','Buoy_flux [W m⁻2]',1, path_folder,'buoy_fluxes_ec_6_8_sept.png')
plot_variables(buoy_1m_rec_specific,buoy_3m_rec_specific,'buoy_1m_rec','buoy_3m_rec','Buoy_flux [W m⁻2]',1, path_folder,'buoy_fluxes_rec_ec_6_8_sept.png')
#plot_variables(buoy_1m_specific,buoy_3m_specific,buoy_1m_rec_specific,buoy_3m_rec_specific,'buoy_1m','buoy_3m','buoy_1m_rec','buoy_3m_rec','Buoy_flux [W m⁻2]',1, path_folder,'buoy_fluxes_orig&rec_ec_6_8_sept.png')