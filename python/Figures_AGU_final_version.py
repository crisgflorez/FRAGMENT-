##Figures for AGU's poster 2020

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
import matplotlib.dates as md
import matplotlib.ticker as mticker
import matplotlib.ticker as mtick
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
from Open_netcdf_files import open_psd_level2_netcdf, open_datalogger_netcdf, open_friction_vel_netcdf
from wind_direction_mean_functions import wind_components, wind_direction, mean_sdir
from numpy.ma import masked_array
from filters1b_sonics3d import filters1b_sonics3d
from collections import OrderedDict
from sonics3d_axis_rotations import first_rotation, second_rotation
from mpl_toolkits.axes_grid1.inset_locator import zoomed_inset_axes, mark_inset
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar


############## SELECT TYPE OF PLOT ################################
########################################################################################################
def type_plot(x):
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    if x == 1:
        hours = md.HourLocator(interval=2) #interval=2 means mark every two hours at 00min
        dateFmt = md.DateFormatter('%H:%M')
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



############## NETCDF FILES FIDAS1_UPPER AND FIDAS2_LOWER ################################
#Specify the path of the file that you want to open
path_lower= ['/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev2/fidas2_lower/psd_lower_15avg_20190903_111500.nc', '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev2/fidas2_lower/psd_lower_15avg_20190907_111500.nc']
path_upper= ['/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev2/fidas1_upper/psd_upper_15avg_20190903_111500.nc', '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev2/fidas1_upper/psd_upper_15avg_20190907_111500.nc']
psd_dataframe_upper = pd.DataFrame()
psd_dataframe_lower = pd.DataFrame()

#We open and combine both files (from 3rd to 7th Sept and from 7th Sept to 1st Oct)
for i in range(len(path_lower)):
    ### We open all the netcdf files of the campaign and save each one in one element of a list (array of arrays)
    psd_dataframe_upper_aux, diameters = open_psd_level2_netcdf(path_upper[i])
    psd_dataframe_lower_aux, diameters = open_psd_level2_netcdf(path_lower[i])
    psd_dataframe_upper = psd_dataframe_upper.append(psd_dataframe_upper_aux)
    psd_dataframe_lower = psd_dataframe_lower.append(psd_dataframe_lower_aux)

#We fill the gaps between files with nans
psd_dataframe_upper = psd_dataframe_upper.reindex(pd.date_range(start=psd_dataframe_upper.index[0], end=psd_dataframe_upper.index[-1], freq='15min'))
psd_dataframe_lower = psd_dataframe_lower.reindex(pd.date_range(start=psd_dataframe_lower.index[0], end=psd_dataframe_lower.index[-1], freq='15min'))

#We replace -9999 values by nans
psd_dataframe_upper = psd_dataframe_upper.replace(-9999, np.nan)
psd_dataframe_lower = psd_dataframe_lower.replace(-9999, np.nan)

### We calculate mass from dN (P/cm³) for each interval
rho = 2.5 * pow(10, 12)  # dust density=2.5g/cm³=2.5*10¹2 microgramos/m³
psd_dataframe_upper_mass = pd.DataFrame(index=psd_dataframe_upper.index)
for idx, i in enumerate(diameters.diam_mean):
    print(i, idx)
    psd_dataframe_upper_mass[idx] = (psd_dataframe_upper[idx]).apply(
        lambda x: x * 1 * pow(10, 6) * math.pi * rho * (1 / 6) * ((i * pow(10, -6)) ** 3))

psd_dataframe_lower_mass = pd.DataFrame(index=psd_dataframe_lower.index)
for idx, i in enumerate(diameters.diam_mean):
    print(i, idx)
    psd_dataframe_lower_mass[idx] = (psd_dataframe_lower[idx]).apply(
        lambda x: x * 1 * pow(10, 6) * math.pi * rho * (1 / 6) * ((i * pow(10, -6)) ** 3))


# We calculate total particle number concentration from 0.1 to 27 micrometers
psd_dataframe_upper['Cn'] = psd_dataframe_upper.iloc[:, 0:78].sum(axis=1)
psd_dataframe_lower['Cn'] = psd_dataframe_lower.iloc[:, 0:78].sum(axis=1)

# We calculate total mass concentration from 0.1 to 27 micrometers
psd_dataframe_upper_mass['Cn_mass'] = psd_dataframe_upper_mass.iloc[:, 0:78].sum(axis=1)
psd_dataframe_lower_mass['Cn_mass'] = psd_dataframe_lower_mass.iloc[:, 0:78].sum(axis=1)


def plot_total_nb_and_mass_concent_two_heights(psd_dataframe_upper, psd_dataframe_lower, psd_dataframe_upper_mass, psd_dataframe_lower_mass, x):
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    hours, dateFmt, xlocator = type_plot(x)
    label_name_fidas_lower_1stperiod = 'Particle concentration at 1.69 m'
    label_name_fidas_lower_2ndperiod = 'Particle concentration at 1.83 m'
    fig, (ax1,ax2) = plt.subplots(2, sharex=True,gridspec_kw={'hspace': 0.07})

    #Subplot total number particles
    ax1.plot(psd_dataframe_lower['2019-09-03 11:15:00':'2019-09-07 09:45:00'].index,
             psd_dataframe_lower['Cn'].loc['2019-09-03 11:15:00':'2019-09-07 09:45:00'],
             label=label_name_fidas_lower_1stperiod, color='red')
    ax1.plot(psd_dataframe_lower['2019-09-07 11:15:00':'2019-10-01 08:15:00'].index,
             psd_dataframe_lower['Cn'].loc['2019-09-07 11:15:00':'2019-10-01 08:15:00'],
             label=label_name_fidas_lower_2ndperiod, color='orange')
    ax1.plot(psd_dataframe_upper.index, psd_dataframe_upper['Cn'], '--', markersize=2,
             label='Particle concentration at 3.47 m', color='green')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    ax1.legend(framealpha=1, frameon=True, fontsize=18, markerscale=9, loc='best')
    ax1.set_ylabel(' Number conc. (m⁻³)',fontsize=18)
    #ax1.set_ylim(bottom=0, top = 1200)
    ax1.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xlim(psd_dataframe_upper.index[0], psd_dataframe_upper.index[len(psd_dataframe_upper.index)-1])
    ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

    #Subplot total mass concentration
    label_name_fidas_lower_1stperiod = 'Mass concentration at 1.69 m'
    label_name_fidas_lower_2ndperiod = 'Mass concentration at 1.83 m'
    ax2.plot(psd_dataframe_lower_mass['2019-09-03 11:15:00':'2019-09-07 09:45:00'].index, psd_dataframe_lower_mass['Cn_mass'].loc['2019-09-03 11:15:00':'2019-09-07 09:45:00'], label=label_name_fidas_lower_1stperiod, color='red')
    ax2.plot(psd_dataframe_lower_mass['2019-09-07 11:15:00':'2019-10-01 08:15:00'].index, psd_dataframe_lower_mass['Cn_mass'].loc['2019-09-07 11:15:00':'2019-10-01 08:15:00'], label=label_name_fidas_lower_2ndperiod, color='orange')
    ax2.plot(psd_dataframe_upper.index, psd_dataframe_upper_mass['Cn_mass'], '--', markersize=2, label='Mass concentration at 3.47 m', color='green')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    ax2.legend(framealpha=1, frameon=True, fontsize=18, markerscale=9, loc='best')
    ax2.set_ylabel('Mass conc. (μgm⁻³)',fontsize=18)
    ax2.set_ylim(bottom=0, top = 54000)
    ax2.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xlim(psd_dataframe_upper_mass.index[0], psd_dataframe_upper_mass.index[len(psd_dataframe_upper_mass.index)-1])
    ax2.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax2.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax2.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    name = '/total_nb_mass_concent_two_heights.png'
    fig.set_size_inches(22, 10)
    fig.savefig(path_folder + name)


############## NETCDF FILES FRICTION VELOCITY AND L AT 3M ################################
###We load friction velocity data
#Specify the path of the file that you want to open
path_u='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev2/friction_vel/u_star_3m.nc'
path_L_3m='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev2/friction_vel/L_3m_new_filter.nc'
path_L_1m='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev2/friction_vel/L_1m_new_filter.nc'
u_star_3m = open_friction_vel_netcdf(path_u)
L_3m = open_friction_vel_netcdf(path_L_3m)
L_1m = open_friction_vel_netcdf(path_L_1m)

#We select only the periods where we have fidas data
u_star_3m = u_star_3m.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]
L_3m = L_3m.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]
#We replace -9999 values by nans
u_star_3m = u_star_3m.replace(-9999, np.nan)
L_3m = L_3m.replace(-9999, np.nan)
L_1m = L_1m.replace(-9999, np.nan)

#zeta=z/L  We calculate stability parameter z/L taking into account L at 3m
#Upper fidas was placed at 3.47m
#Lower fidas was placed at 1.83m from 7th Sept 2019 at 10:15:00UTC==zeta_lower.index[380]
#Before lower fidas was placed at 1,69m

zeta_upper = 3.47/L_3m
zeta_lower = 1.83/L_3m

zeta_lower_first_period = 1.69/L_3m[zeta_lower.index[0]:zeta_lower.index[380]]
zeta_lower_first_period.columns = ['first_period']

zeta = pd.concat([zeta_upper,zeta_lower],axis=1)
zeta.columns = ['upper', 'lower']
zeta.lower[zeta_lower.index[0]:zeta_lower.index[380]] = zeta_lower_first_period.first_period


def stab_function(zeta, height):
    psi_m=[]

    for item in zeta[height]:
        if item>0:   #stable (L > 0)
            result= 4.7*item

        else:   # neutral (L -> infinity) and unstable (L < 0)  u=u*/k* [ln(z/z0)+psi_m]
            x=(1-(15*item))**(1/4)
            result=-2*np.log((1+x)/2)-np.log((1+x**2)/2)+2*(np.arctan(x))-np.pi/2  #Paulson 1970

        psi_m.append(result)
    return psi_m

stab_upper = pd.Series(stab_function(zeta, 'upper'), index=zeta.index)
stab_lower = pd.Series(stab_function(zeta, 'lower'), index=zeta.index)

kappa = 0.4
log_heights = [np.log(3.47/1.83)]*len(zeta)
log_heights = pd.DataFrame(log_heights)
log_heights.index = zeta.index
log_heights_first_period = [np.log(3.47/1.69)]*len(zeta[zeta_lower.index[0]:zeta_lower.index[380]])
log_heights[0][zeta_lower.index[0]:zeta_lower.index[380]] = log_heights_first_period

log_heights = pd.Series(log_heights[0], index=zeta.index)

denominator = log_heights - stab_upper + stab_lower
numerator = u_star_3m['u_star_3m'] * kappa
constant_term_each_time = numerator/denominator

diff_conc = psd_dataframe_lower - psd_dataframe_upper   #Difference between lower and upper concentrations diff_conc= concent at low level - concent. at high level
diff_conc = diff_conc * pow(10, 6)  #We express difference particle concentration in Particle/m³

dust_fluxes = pd.DataFrame()
for idx, i in enumerate(diff_conc.index):
    print(i, idx)
    result= (diff_conc.loc[i]).apply(lambda x: x * constant_term_each_time.loc[i])
    dust_fluxes = dust_fluxes.append(result)

### We calculate mass from dN (P/m³) for each interval
rho = 2.5 * pow(10, 12)  # dust density=2.5g/cm³=2.5*10¹2 microgramos/m³
dust_fluxes_mass = pd.DataFrame(index=dust_fluxes.index)
for idx, i in enumerate(diameters.diam_mean):
    print(i, idx)
    dust_fluxes_mass[idx] = (dust_fluxes[idx]).apply(
        lambda x: x * math.pi * rho * (1 / 6) * ((i * pow(10, -6)) ** 3))


# We calculate total flux particle number concentration from 0.1 to 27 micrometers
dust_fluxes['total'] = dust_fluxes.iloc[:, 0:78].sum(axis=1,min_count=1)
dust_fluxes_mass['total'] = dust_fluxes_mass.iloc[:, 0:78].sum(axis=1, min_count=1)
#friction_velocities.to_excel('/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/friction_velocities.xlsx', na_rep="nan")


def friction_vel_and_dust_fluxes(u_star_3m, dust_fluxes, dust_fluxes_mass, x):
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    hours, dateFmt, xlocator = type_plot(x)
    fig, (ax1, ax3) = plt.subplots(2, sharex=True,gridspec_kw={'hspace': 0.11})
    ###Plot friction velocity
    ax1.plot(u_star_3m.index, u_star_3m['u_star_3m'], color='blue', label='$u_{*}$')
    ax1.axhline(y=0.2, color='red', linestyle='--',label='$u_{*thr.}$')
    ax1.legend(framealpha=0.8, frameon=True, fontsize=18, markerscale=4, loc=2)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax1.set_ylabel('$u_{*}$(ms⁻¹)',fontsize=18)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax1.set_xlim(u_star_3m.index[0], u_star_3m.index[len(u_star_3m.index)-1])
    ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

    #Plot particle concentration dust flux
    #ax2.plot(dust_fluxes.index, dust_fluxes['total'], color='brown')
    #ax2.ticklabel_format(axis="y", style="sci")
    #ax2.yaxis.set_major_formatter(mtick.FormatStrFormatter('%.1e'))
    #ax2.ticklabel_format(axis='y', style='scientific')
    #ax2.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    #ax2.set_ylabel('Dust flux (m⁻²s⁻¹)',fontsize=18)
    #ax2.set_ylim(bottom=- 40 * pow(10, 5), top=2.3 * pow(10, 7))
    #ax2.set_ylim(bottom=bot, top=tp)
    #plt.rc('ytick', labelsize=16)
    #plt.rc('xtick', labelsize=16)
    #ax2.grid(b=True, which='major', color='k', linestyle='-')
    #ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    #plt.xticks(rotation=30)
    #ax2.yaxis.set_minor_locator(AutoMinorLocator())
    #ax2.set_xlim(dust_fluxes.index[0],
    #             dust_fluxes.index[len(dust_fluxes.index) - 1])
    #ax2.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    #ax2.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    #ax2.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    #extremes = np.where(dust_fluxes.total > 5.2 * pow(10, 7))
    #ys = dust_fluxes.total.iloc[extremes]
    #xs = dust_fluxes.total.index[extremes]
    # zip joins x and y coordinates in pairs
    #for x, y in zip(xs, ys):
    #    if y == ys[2]:
    #        continue
    #    label = "{:.1e}".format(y)
    #    print(label)
    #    y=2.2 * pow(10, 7)
    #    ax2.annotate(label,  # this is the text
    #                 (x, y),  # this is the point to label
    #                 textcoords="offset points",  # how to position the text
    #                 xytext=(0, 10),  # distance from text to points (x,y)
    #                 ha='center', fontsize=11)  # horizontal alignment can be left, right or center

    #plt.show()

    #Plot mass concentration dust flux
    ax3.plot(dust_fluxes_mass.index, dust_fluxes_mass['total'], color='brown')
    ax3.ticklabel_format(axis="y", style="sci")
    #ax2.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax3.set_ylabel('Dust flux (µgm⁻²s⁻¹)',fontsize=18)
    ax3.set_ylim(bottom=-1 * pow(10, 3), top=2.9 * pow(10, 3))
    #ax2.set_ylim(bottom=bot, top=tp)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.set_xlim(dust_fluxes.index[0],
                 dust_fluxes.index[len(dust_fluxes.index) - 1])
    ax3.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    extremes = np.where(dust_fluxes_mass.total > 2.9 * pow(10, 3))
    ys = dust_fluxes_mass.total.iloc[extremes]
    xs = dust_fluxes_mass.total.index[extremes]
    # zip joins x and y coordinates in pairs
    for x, y in zip(xs, ys):
        ha = 'center'
        if y == ys[2] or y == ys[4]:
            continue
        elif y == ys[3]:
            ha ='right'
        elif y == ys[5]:
            ha ='left'

        label = "{:.1e}".format(y)
        print(label)
        y = 2.8 * pow(10, 3)
        ax3.annotate(label,  # this is the text
                     (x, y),  # this is the point to label
                     textcoords="offset points",  # how to position the text
                     xytext=(0, 8),  # distance from text to points (x,y)
                     ha= ha, fontsize=11)  # horizontal alignment can be left, right or center

    plt.show()

    name = '/friction_velocity_and_dust_fluxes.png'
    fig.set_size_inches(22, 10)
    fig.savefig(path_folder + name)

def friction_vel_and_dust_fluxes_6thsept(u_star_3m, dust_fluxes, dust_fluxes_mass, x):
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    hours, dateFmt, xlocator = type_plot(x)

    fig, (ax1, ax2, ax3) = plt.subplots(3, sharex=True,gridspec_kw={'hspace': 0.11})
    ###Plot friction velocity
    ax1.plot(u_star_3m.index, u_star_3m['u_star_3m'], color='blue', label='$u_{*}$')
    ax1.axhline(y=0.2, color='red', linestyle='--',label='$u_{*thr.}$')
    ax1.legend(framealpha=0.8, frameon=True, fontsize=18, markerscale=4, loc=2)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax1.set_ylabel('$u_{*}$(ms⁻¹)',fontsize=18)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax1.set_xlim(u_star_3m.index[0], u_star_3m.index[len(u_star_3m.index)-1])
    ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

    #Plot particle concentration dust flux
    ax2.plot(dust_fluxes.index, dust_fluxes['total'], color='brown')
    ax2.ticklabel_format(axis="y", style="sci")
    #ax2.yaxis.set_major_formatter(mtick.FormatStrFormatter('%.1e'))
    #ax2.ticklabel_format(axis='y', style='scientific')
    #ax2.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax2.set_ylabel('Dust flux (m⁻²s⁻¹)',fontsize=18)
    #ax2.set_ylim(bottom=- 40 * pow(10, 5), top=2.3 * pow(10, 7))
    #ax2.set_ylim(bottom=bot, top=tp)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xlim(dust_fluxes.index[0],
                 dust_fluxes.index[len(dust_fluxes.index) - 1])
    ax2.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax2.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax2.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker


    #Plot mass concentration dust flux
    ax3.plot(dust_fluxes_mass.index, dust_fluxes_mass['total'], color='brown')
    ax3.ticklabel_format(axis="y", style="sci")
    #ax2.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax3.set_ylabel('Dust flux (µgm⁻²s⁻¹)',fontsize=18)
    #ax3.set_ylim(bottom=-1 * pow(10, 3), top=2.9 * pow(10, 3))
    #ax2.set_ylim(bottom=bot, top=tp)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.set_xlim(dust_fluxes.index[0],
                 dust_fluxes.index[len(dust_fluxes.index) - 1])
    ax3.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    name = '/friction_velocity_and_dust_fluxes_6thsept.png'
    fig.set_size_inches(22, 10)
    fig.savefig(path_folder + name)

#friction_vel_and_dust_fluxes_6thsept(u_star_3m_6thsept, dust_fluxes_6thsept, dust_fluxes_mass_6thsept, x=2)

def friction_vel_and_mass_concent_6thsept(u_star_3m, psd_dataframe_lower_mass,psd_dataframe_upper_mass, x):
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    hours, dateFmt, xlocator = type_plot(x)
    fig, (ax1, ax2) = plt.subplots(2, sharex=True,gridspec_kw={'hspace': 0.11})

    ###Plot friction velocity
    ax1.plot(u_star_3m.index, u_star_3m['u_star_3m'], color='blue', label='$u_{*}$')
    ax1.axhline(y=0.2, color='red', linestyle='--',label='$u_{*thr.}$')
    ax1.legend(framealpha=0.8, frameon=True, fontsize=18, markerscale=4, loc=2)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax1.set_ylabel('$u_{*}$(ms⁻¹)',fontsize=18)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax1.set_xlim(u_star_3m.index[0], u_star_3m.index[len(u_star_3m.index)-1])
    ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

    #Subplot total mass concentration
    label_name_fidas_lower_1stperiod = 'Mass concentration at 1.69 m'
    #label_name_fidas_lower_2ndperiod = 'Mass concentration at 1.83 m'
    ax2.plot(psd_dataframe_lower_mass.index, psd_dataframe_lower_mass['Cn_mass'], label=label_name_fidas_lower_1stperiod, color='red')
    ax2.plot(psd_dataframe_upper_mass.index, psd_dataframe_upper_mass['Cn_mass'], '--', markersize=2, label='Mass concentration at 3.47 m', color='green')

    #ax2.plot(psd_dataframe_lower_mass['2019-09-07 11:15:00':'2019-10-01 08:15:00'].index, psd_dataframe_lower_mass['Cn_mass'].loc['2019-09-07 11:15:00':'2019-10-01 08:15:00'], label=label_name_fidas_lower_2ndperiod, color='orange')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    ax2.legend(framealpha=1, frameon=True, fontsize=18, markerscale=9, loc='best')
    ax2.set_ylabel('Mass conc. (μgm⁻³)',fontsize=18)
    #ax2.set_ylim(bottom=0, top = 54000)
    ax2.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xlim(psd_dataframe_upper_mass.index[0], psd_dataframe_upper_mass.index[len(psd_dataframe_upper_mass.index)-1])
    ax2.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax2.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax2.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    name = '/friction_vel_mass_concent_6thsept.png'
    fig.set_size_inches(22, 10)
    fig.savefig(path_folder + name)


def friction_vel_and_dust_fluxes_not_finish(u_star_3m, psd_dataframe_upper, dust_fluxes):
    fig, (ax1, ax2, ax4) = plt.subplots(3, sharex=True,gridspec_kw={'hspace': 0.07})

    #plt.scatter(datalogger1.index, datalogger1['w01'], label='w01 at 1m', marker='.',s=2)
    ax1.plot(u_star_3m.index, u_star_3m['u_star_3m'], color='blue', label='$u_{*}$')
    ax1.axhline(y=0.2, color='red', linestyle='--',label='$u_{*threshold}$')
    ax1.legend(framealpha=1, frameon=True, fontsize=18, markerscale=4)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax1.set_ylabel('$u_{*}(ms⁻¹)$',fontsize=18)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax1.set_xlim(u_star_3m.index[0], u_star_3m.index[len(u_star_3m.index)-1])
    ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

    # Subplot total number particles flux
    ax3 = ax2.twinx()
    ax3.set_ylabel('(µgm⁻²s⁻¹)', fontsize=18)
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    #ax3.set_yticks(np.linspace(5,85,9))
    ax3.set_ylim(-2000, 13000)
    lns2=ax3.plot(dust_fluxes.index, dust_fluxes_mass['total'], '.-', markersize=2, label= 'Vertical dust flux (µgm⁻²s⁻¹)', color='green')
    lns1=ax2.plot(dust_fluxes.index, dust_fluxes['total'], label= 'Vertical dust flux (m⁻²s⁻¹)', color='brown')

    ax2.set_ylabel('Vertical dust flux (m⁻²s⁻¹)', fontsize=18)
    ax2.set_ylim(bottom= - 5*pow(10, 5), top=0.9*pow(10, 8))
    #ax2.set_ylim(bottom= - 2000, top=13000)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xlim(dust_fluxes.index[0],
                 dust_fluxes.index[len(dust_fluxes.index) - 1])
    ax2.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax2.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax2.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    lns=lns1+lns2
    labs=[l.get_label() for l in lns]
    ax2.legend(lns,labs,loc='upper right',fontsize=12, markerscale=4) #Legend

    # Subplot zoom in
    ax4.plot(dust_fluxes.index, dust_fluxes['total'], label='Vertical dust flux (m⁻²s⁻¹)', color='brown')
    # ax2.plot(dust_fluxes.index, dust_fluxes['total'], '.-', markersize=2, label= 'Vertical dust flux (µgm⁻²s⁻¹)', color='red')
    # ax1.scatter(dust_fluxes.index, dust_fluxes['tson03'], marker='.',s=2, label='tson01', color='red')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    ax4.legend(framealpha=1, frameon=True, fontsize=18, markerscale=4, loc='best')
    ax4.set_ylabel('Vertical dust flux (m⁻²s⁻¹)', fontsize=18)
    ax4.set_ylim(bottom=- 50 * pow(10, 5), top=80 * pow(10, 5))
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax4.grid(b=True, which='major', color='k', linestyle='-')
    ax4.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    ax4.yaxis.set_minor_locator(AutoMinorLocator())
    ax4.set_xlim(dust_fluxes.index[0],
                 dust_fluxes.index[len(dust_fluxes.index) - 1])
    ax4.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax4.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax4.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    name = '/friction_velocity_ec_whole_campaign.png'
    fig.set_size_inches(22, 10)
    fig.savefig(path_folder + name)


def plot_total_nb_mass_concent_two_heights_6thsept(psd_dataframe_upper, psd_dataframe_lower, psd_dataframe_upper_mass, psd_dataframe_lower_mass):

    label_name_fidas_lower_1stperiod = 'Particle concentration at 1.69 m'
    label_name_fidas_lower_2ndperiod = 'Particle concentration at 1.83 m'
    fig, (ax1,ax2) = plt.subplots(2, sharex=True,gridspec_kw={'hspace': 0.07})

    #Subplot total number particles
    ax1.plot(psd_dataframe_lower['2019-09-03 11:15:00':'2019-09-07 09:45:00'].index,
             psd_dataframe_lower['Cn'].loc['2019-09-03 11:15:00':'2019-09-07 09:45:00'],
             label=label_name_fidas_lower_1stperiod, color='red')
    ax1.plot(psd_dataframe_lower['2019-09-07 11:15:00':'2019-10-01 08:15:00'].index,
             psd_dataframe_lower['Cn'].loc['2019-09-07 11:15:00':'2019-10-01 08:15:00'],
             label=label_name_fidas_lower_2ndperiod, color='orange')
    ax1.plot(psd_dataframe_upper.index, psd_dataframe_upper['Cn'], '--', markersize=2,
             label='Particle concentration at 3.47 m', color='green')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    ax1.legend(framealpha=1, frameon=True, fontsize=18, markerscale=9, loc='best')
    ax1.set_ylabel('Number conc. (m⁻³)',fontsize=18)
    #ax1.set_ylim(bottom=0, top = 1200)
    ax1.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xlim(psd_dataframe_upper.index[0], psd_dataframe_upper.index[len(psd_dataframe_upper.index)-1])
    ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

    #Subplot total mass concentration
    label_name_fidas_lower_1stperiod = 'Mass concentration at 1.69 m'
    label_name_fidas_lower_2ndperiod = 'Mass concentration at 1.83 m'
    ax2.plot(psd_dataframe_lower_mass['2019-09-03 11:15:00':'2019-09-07 09:45:00'].index, psd_dataframe_lower_mass['Cn_mass'].loc['2019-09-03 11:15:00':'2019-09-07 09:45:00'], label=label_name_fidas_lower_1stperiod, color='red')
    ax2.plot(psd_dataframe_lower_mass['2019-09-07 11:15:00':'2019-10-01 08:15:00'].index, psd_dataframe_lower_mass['Cn_mass'].loc['2019-09-07 11:15:00':'2019-10-01 08:15:00'], label=label_name_fidas_lower_2ndperiod, color='orange')
    ax2.plot(psd_dataframe_upper.index, psd_dataframe_upper_mass['Cn_mass'], '--', markersize=2, label='Mass concentration at 3.47 m', color='green')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    ax2.legend(framealpha=1, frameon=True, fontsize=18, markerscale=9, loc='best')
    ax2.set_ylabel('Mass conc. (μgm⁻³)',fontsize=18)
    ax2.set_ylim(bottom=0, top = 54000)
    ax2.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xlim(psd_dataframe_upper_mass.index[0], psd_dataframe_upper_mass.index[len(psd_dataframe_upper_mass.index)-1])
    ax2.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax2.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax2.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    name = '/total_nb_mass_concent_two_heights_6thsept.png'
    fig.set_size_inches(22, 10)
    fig.savefig(path_folder + name)



##We select all the 15min of dust flux when friction velocity is above 0.2m/s and net dust fluxes are positive
u_star_above_threshold = u_star_3m[u_star_3m.u_star_3m > 0.2]
mask = (u_star_3m.u_star_3m > 0.2) & (dust_fluxes.total > 0)

#We convert particle concentrations to P/m³
psd_dataframe_upper = psd_dataframe_upper*pow(10, 6)
psd_dataframe_lower = psd_dataframe_lower*pow(10, 6)

def filtering_PSD(psd_dataframe_lower, psd_dataframe_lower_mass ):
    psd_dataframe_lower_above_threshold = psd_dataframe_lower[mask]
    psd_dataframe_lower_mass_above_threshold = psd_dataframe_lower_mass[mask]
    return(psd_dataframe_lower_above_threshold, psd_dataframe_lower_mass_above_threshold)

#We calculate dlogd
dlogd = [(math.log(diameters.diam_max[idx]* pow(10, -6)) - math.log(diameters.diam_min[idx]* pow(10, -6))) for idx in range(len(diameters))]

####Average -->Mean
def PSD_mean(dust_fluxes_above_threshold, dlogd):
    dust_fluxes_above_threshold_avg = dust_fluxes_above_threshold.iloc[:, 0:78].mean(axis=0)
    dust_fluxes_above_threshold_avg_dlogd = dust_fluxes_above_threshold_avg / dlogd
    dust_fluxes_above_threshold_avg_dlogd_norm = dust_fluxes_above_threshold_avg_dlogd/dust_fluxes_above_threshold_avg_dlogd.sum()
    return dust_fluxes_above_threshold_avg_dlogd, dust_fluxes_above_threshold_avg_dlogd_norm

###Median
def PSD_median(dust_fluxes_above_threshold, dlogd):
    dust_fluxes_above_threshold_median = dust_fluxes_above_threshold.iloc[:, 0:78].median(axis=0)
    dust_fluxes_above_threshold_median_dlogd = dust_fluxes_above_threshold_median / dlogd
    dust_fluxes_above_threshold_median_dlogd_norm = dust_fluxes_above_threshold_median_dlogd/dust_fluxes_above_threshold_median_dlogd.sum()
    return dust_fluxes_above_threshold_median_dlogd, dust_fluxes_above_threshold_median_dlogd_norm

###Percentile 10
def PSD_P10(dust_fluxes_above_threshold, dlogd):
    dust_fluxes_above_threshold_p10 = dust_fluxes_above_threshold.iloc[:, 0:78].quantile(0.1, axis=0)
    dust_fluxes_above_threshold_p10_dlogd = dust_fluxes_above_threshold_p10 / dlogd
    dust_fluxes_above_threshold_p10_dlogd_norm = dust_fluxes_above_threshold_p10_dlogd/dust_fluxes_above_threshold_p10_dlogd.sum()
    return dust_fluxes_above_threshold_p10_dlogd, dust_fluxes_above_threshold_p10_dlogd_norm

###Percentile 90
def PSD_P90(dust_fluxes_above_threshold, dlogd):
    dust_fluxes_above_threshold_p90 = dust_fluxes_above_threshold.iloc[:, 0:78].quantile(0.9, axis=0)
    dust_fluxes_above_threshold_p90_dlogd = dust_fluxes_above_threshold_p90 / dlogd
    dust_fluxes_above_threshold_p90_dlogd_norm = dust_fluxes_above_threshold_p90_dlogd/dust_fluxes_above_threshold_p90_dlogd.sum()
    return dust_fluxes_above_threshold_p90_dlogd, dust_fluxes_above_threshold_p90_dlogd_norm


#We apply the filtering criteria
psd_dataframe_upper_above_threshold, psd_dataframe_upper_mass_above_threshold = filtering_PSD(psd_dataframe_upper, psd_dataframe_upper_mass)
psd_dataframe_lower_above_threshold, psd_dataframe_lower_mass_above_threshold = filtering_PSD(psd_dataframe_lower, psd_dataframe_lower_mass)
dust_fluxes_above_threshold, dust_fluxes_mass_above_threshold = filtering_PSD(dust_fluxes, dust_fluxes_mass)

#Mean
psd_upper_above_threshold_avg_dlogd, psd_upper_above_threshold_avg_dlogd_norm = PSD_mean(psd_dataframe_upper_above_threshold, dlogd)
psd_lower_above_threshold_avg_dlogd, psd_lower_above_threshold_avg_dlogd_norm = PSD_mean(psd_dataframe_lower_above_threshold, dlogd)

psd_upper_mass_above_threshold_avg_dlogd, psd_upper_mass_above_threshold_avg_dlogd_norm = PSD_mean(psd_dataframe_upper_mass_above_threshold, dlogd)
psd_lower_mass_above_threshold_avg_dlogd, psd_lower_mass_above_threshold_avg_dlogd_norm = PSD_mean(psd_dataframe_lower_mass_above_threshold, dlogd)

dust_fluxes_above_threshold_avg_dlogd, dust_fluxes_above_threshold_avg_dlogd_norm = PSD_mean(dust_fluxes_above_threshold, dlogd)
dust_fluxes_mass_above_threshold_avg_dlogd, dust_fluxes_mass_above_threshold_avg_dlogd_norm = PSD_mean(dust_fluxes_mass_above_threshold, dlogd)

#Median
psd_upper_above_threshold_median_dlogd, psd_upper_above_threshold_median_dlogd_norm = PSD_median(psd_dataframe_upper_above_threshold, dlogd)
psd_lower_above_threshold_median_dlogd, psd_lower_above_threshold_median_dlogd_norm = PSD_median(psd_dataframe_lower_above_threshold, dlogd)

psd_upper_mass_above_threshold_median_dlogd, psd_upper_mass_above_threshold_median_dlogd_norm = PSD_median(psd_dataframe_upper_mass_above_threshold, dlogd)
psd_lower_mass_above_threshold_median_dlogd, psd_lower_mass_above_threshold_median_dlogd_norm = PSD_median(psd_dataframe_lower_mass_above_threshold, dlogd)

dust_fluxes_above_threshold_median_dlogd, dust_fluxes_above_threshold_median_dlogd_norm = PSD_median(dust_fluxes_above_threshold, dlogd)
dust_fluxes_mass_above_threshold_median_dlogd, dust_fluxes_mass_above_threshold_median_dlogd_norm = PSD_median(dust_fluxes_mass_above_threshold, dlogd)

#Percentile 10
psd_upper_above_threshold_p10_dlogd, psd_upper_above_threshold_p10_dlogd_norm = PSD_P10(psd_dataframe_upper_above_threshold, dlogd)
psd_lower_above_threshold_p10_dlogd, psd_lower_above_threshold_p10_dlogd_norm = PSD_P10(psd_dataframe_lower_above_threshold, dlogd)

psd_upper_mass_above_threshold_p10_dlogd, psd_upper_mass_above_threshold_p10_dlogd_norm = PSD_P10(psd_dataframe_upper_mass_above_threshold, dlogd)
psd_lower_mass_above_threshold_p10_dlogd, psd_lower_mass_above_threshold_p10_dlogd_norm = PSD_P10(psd_dataframe_lower_mass_above_threshold, dlogd)

dust_fluxes_above_threshold_p10_dlogd, dust_fluxes_above_threshold_p10_dlogd_norm = PSD_P10(dust_fluxes_above_threshold, dlogd)
dust_fluxes_mass_above_threshold_p10_dlogd, dust_fluxes_mass_above_threshold_p10_dlogd_norm = PSD_P10(dust_fluxes_mass_above_threshold, dlogd)

#Percentile 90
psd_upper_above_threshold_p90_dlogd, psd_upper_above_threshold_p90_dlogd_norm = PSD_P90(psd_dataframe_upper_above_threshold, dlogd)
psd_lower_above_threshold_p90_dlogd, psd_lower_above_threshold_p90_dlogd_norm = PSD_P90(psd_dataframe_lower_above_threshold, dlogd)

psd_upper_mass_above_threshold_p90_dlogd, psd_upper_mass_above_threshold_p90_dlogd_norm = PSD_P90(psd_dataframe_upper_mass_above_threshold, dlogd)
psd_lower_mass_above_threshold_p90_dlogd, psd_lower_mass_above_threshold_p90_dlogd_norm = PSD_P90(psd_dataframe_lower_mass_above_threshold, dlogd)

dust_fluxes_above_threshold_p90_dlogd, dust_fluxes_above_threshold_p90_dlogd_norm = PSD_P90(dust_fluxes_above_threshold, dlogd)
dust_fluxes_mass_above_threshold_p90_dlogd, dust_fluxes_mass_above_threshold_p90_dlogd_norm = PSD_P90(dust_fluxes_mass_above_threshold, dlogd)

###We focus on 6th September. That day we identified an event during the morning and another one during the afternoon
#average
psd_upper_above_threshold_avg_dlogd_morning, psd_upper_above_threshold_avg_dlogd_norm_morning = PSD_mean(psd_dataframe_upper_above_threshold['2019-09-06 08:00:00':'2019-09-06 12:00:00'], dlogd)
psd_lower_above_threshold_avg_dlogd_morning, psd_lower_above_threshold_avg_dlogd_norm_morning = PSD_mean(psd_dataframe_lower_above_threshold['2019-09-06 08:00:00':'2019-09-06 12:00:00'], dlogd)

psd_upper_mass_above_threshold_avg_dlogd_morning, psd_upper_mass_above_threshold_avg_dlogd_norm_morning = PSD_mean(psd_dataframe_upper_mass_above_threshold['2019-09-06 08:00:00':'2019-09-06 12:00:00'], dlogd)
psd_lower_mass_above_threshold_avg_dlogd_morning, psd_lower_mass_above_threshold_avg_dlogd_norm_morning = PSD_mean(psd_dataframe_lower_mass_above_threshold['2019-09-06 08:00:00':'2019-09-06 12:00:00'], dlogd)

dust_fluxes_above_threshold_avg_dlogd_morning, dust_fluxes_above_threshold_avg_dlogd_norm_morning = PSD_mean(dust_fluxes_above_threshold['2019-09-06 08:00:00':'2019-09-06 12:00:00'], dlogd)
dust_fluxes_mass_above_threshold_avg_dlogd_morning, dust_fluxes_mass_above_threshold_avg_dlogd_norm_morning = PSD_mean(dust_fluxes_mass_above_threshold['2019-09-06 08:00:00':'2019-09-06 12:00:00'], dlogd)



psd_upper_above_threshold_avg_dlogd_haboob, psd_upper_above_threshold_avg_dlogd_norm_haboob = PSD_mean(psd_dataframe_upper_above_threshold['2019-09-06 15:00:00':'2019-09-06 17:00:00'], dlogd)
psd_lower_above_threshold_avg_dlogd_haboob, psd_lower_above_threshold_avg_dlogd_norm_haboob = PSD_mean(psd_dataframe_lower_above_threshold['2019-09-06 15:00:00':'2019-09-06 17:00:00'], dlogd)

psd_upper_mass_above_threshold_avg_dlogd_haboob, psd_upper_mass_above_threshold_avg_dlogd_norm_haboob = PSD_mean(psd_dataframe_upper_mass_above_threshold['2019-09-06 15:00:00':'2019-09-06 17:00:00'], dlogd)
psd_lower_mass_above_threshold_avg_dlogd_haboob, psd_lower_mass_above_threshold_avg_dlogd_norm_haboob = PSD_mean(psd_dataframe_lower_mass_above_threshold['2019-09-06 15:00:00':'2019-09-06 17:00:00'], dlogd)

dust_fluxes_above_threshold_avg_dlogd_haboob, dust_fluxes_above_threshold_avg_dlogd_norm_haboob = PSD_mean(dust_fluxes_above_threshold['2019-09-06 15:00:00':'2019-09-06 17:00:00'], dlogd)
dust_fluxes_mass_above_threshold_avg_dlogd_haboob, dust_fluxes_mass_above_threshold_avg_dlogd_norm_haboob = PSD_mean(dust_fluxes_mass_above_threshold['2019-09-06 15:00:00':'2019-09-06 17:00:00'], dlogd)



#median
psd_upper_above_threshold_median_dlogd_morning, psd_upper_above_threshold_median_dlogd_norm_morning = PSD_median(psd_dataframe_upper_above_threshold['2019-09-06 08:00:00':'2019-09-06 12:00:00'], dlogd)
psd_lower_above_threshold_median_dlogd_morning, psd_lower_above_threshold_median_dlogd_norm_morning = PSD_median(psd_dataframe_lower_above_threshold['2019-09-06 08:00:00':'2019-09-06 12:00:00'], dlogd)

psd_upper_mass_above_threshold_median_dlogd_morning, psd_upper_mass_above_threshold_median_dlogd_norm_morning = PSD_median(psd_dataframe_upper_mass_above_threshold['2019-09-06 08:00:00':'2019-09-06 12:00:00'], dlogd)
psd_lower_mass_above_threshold_median_dlogd_morning, psd_lower_mass_above_threshold_median_dlogd_norm_morning = PSD_median(psd_dataframe_lower_mass_above_threshold['2019-09-06 08:00:00':'2019-09-06 12:00:00'], dlogd)

dust_fluxes_above_threshold_median_dlogd_morning, dust_fluxes_above_threshold_median_dlogd_norm_morning = PSD_median(dust_fluxes_above_threshold['2019-09-06 08:00:00':'2019-09-06 12:00:00'], dlogd)
dust_fluxes_mass_above_threshold_median_dlogd_morning, dust_fluxes_mass_above_threshold_median_dlogd_norm_morning = PSD_median(dust_fluxes_mass_above_threshold['2019-09-06 08:00:00':'2019-09-06 12:00:00'], dlogd)


psd_upper_above_threshold_median_dlogd_haboob, psd_upper_above_threshold_median_dlogd_norm_haboob = PSD_median(psd_dataframe_upper_above_threshold['2019-09-06 15:00:00':'2019-09-06 17:00:00'], dlogd)
psd_lower_above_threshold_median_dlogd_haboob, psd_lower_above_threshold_median_dlogd_norm_haboob = PSD_median(psd_dataframe_lower_above_threshold['2019-09-06 15:00:00':'2019-09-06 17:00:00'], dlogd)

psd_upper_mass_above_threshold_median_dlogd_haboob, psd_upper_mass_above_threshold_median_dlogd_norm_haboob = PSD_median(psd_dataframe_upper_mass_above_threshold['2019-09-06 15:00:00':'2019-09-06 17:00:00'], dlogd)
psd_lower_mass_above_threshold_median_dlogd_haboob, psd_lower_mass_above_threshold_median_dlogd_norm_haboob = PSD_median(psd_dataframe_lower_mass_above_threshold['2019-09-06 15:00:00':'2019-09-06 17:00:00'], dlogd)

dust_fluxes_above_threshold_median_dlogd_haboob, dust_fluxes_above_threshold_median_dlogd_norm_haboob = PSD_median(dust_fluxes_above_threshold['2019-09-06 15:00:00':'2019-09-06 17:00:00'], dlogd)
dust_fluxes_mass_above_threshold_median_dlogd_haboob, dust_fluxes_mass_above_threshold_median_dlogd_norm_haboob = PSD_median(dust_fluxes_mass_above_threshold['2019-09-06 15:00:00':'2019-09-06 17:00:00'], dlogd)


#percentile 10
psd_upper_above_threshold_p10_dlogd_morning, psd_upper_above_threshold_p10_dlogd_norm_morning = PSD_P10(psd_dataframe_upper_above_threshold['2019-09-06 08:00:00':'2019-09-06 12:00:00'], dlogd)
psd_lower_above_threshold_p10_dlogd_morning, psd_lower_above_threshold_p10_dlogd_norm_morning = PSD_P10(psd_dataframe_lower_above_threshold['2019-09-06 08:00:00':'2019-09-06 12:00:00'], dlogd)

psd_upper_mass_above_threshold_p10_dlogd_morning, psd_upper_mass_above_threshold_p10_dlogd_norm_morning = PSD_P10(psd_dataframe_upper_mass_above_threshold['2019-09-06 08:00:00':'2019-09-06 12:00:00'], dlogd)
psd_lower_mass_above_threshold_p10_dlogd_morning, psd_lower_mass_above_threshold_p10_dlogd_norm_morning = PSD_P10(psd_dataframe_lower_mass_above_threshold['2019-09-06 08:00:00':'2019-09-06 12:00:00'], dlogd)

psd_upper_above_threshold_p10_dlogd_haboob, psd_upper_above_threshold_p10_dlogd_norm_haboob = PSD_P10(psd_dataframe_upper_above_threshold['2019-09-06 15:00:00':'2019-09-06 17:00:00'], dlogd)
psd_lower_above_threshold_p10_dlogd_haboob, psd_lower_above_threshold_p10_dlogd_norm_haboob = PSD_P10(psd_dataframe_lower_above_threshold['2019-09-06 15:00:00':'2019-09-06 17:00:00'], dlogd)

psd_upper_mass_above_threshold_p10_dlogd_haboob, psd_upper_mass_above_threshold_p10_dlogd_norm_haboob = PSD_P10(psd_dataframe_upper_mass_above_threshold['2019-09-06 15:00:00':'2019-09-06 17:00:00'], dlogd)
psd_lower_mass_above_threshold_p10_dlogd_haboob, psd_lower_mass_above_threshold_p10_dlogd_norm_haboob = PSD_P10(psd_dataframe_lower_mass_above_threshold['2019-09-06 15:00:00':'2019-09-06 17:00:00'], dlogd)

#percentile 90
psd_upper_above_threshold_p90_dlogd_morning, psd_upper_above_threshold_p90_dlogd_norm_morning = PSD_P90(psd_dataframe_upper_above_threshold['2019-09-06 08:00:00':'2019-09-06 12:00:00'], dlogd)
psd_lower_above_threshold_p90_dlogd_morning, psd_lower_above_threshold_p90_dlogd_norm_morning = PSD_P90(psd_dataframe_lower_above_threshold['2019-09-06 08:00:00':'2019-09-06 12:00:00'], dlogd)

psd_upper_mass_above_threshold_p90_dlogd_morning, psd_upper_mass_above_threshold_p90_dlogd_norm_morning = PSD_P90(psd_dataframe_upper_mass_above_threshold['2019-09-06 08:00:00':'2019-09-06 12:00:00'], dlogd)
psd_lower_mass_above_threshold_p90_dlogd_morning, psd_lower_mass_above_threshold_p90_dlogd_norm_morning = PSD_P90(psd_dataframe_lower_mass_above_threshold['2019-09-06 08:00:00':'2019-09-06 12:00:00'], dlogd)

psd_upper_above_threshold_p90_dlogd_haboob, psd_upper_above_threshold_p90_dlogd_norm_haboob = PSD_P90(psd_dataframe_upper_above_threshold['2019-09-06 15:00:00':'2019-09-06 17:00:00'], dlogd)
psd_lower_above_threshold_p90_dlogd_haboob, psd_lower_above_threshold_p90_dlogd_norm_haboob = PSD_P90(psd_dataframe_lower_above_threshold['2019-09-06 15:00:00':'2019-09-06 17:00:00'], dlogd)

psd_upper_mass_above_threshold_p90_dlogd_haboob, psd_upper_mass_above_threshold_p90_dlogd_norm_haboob = PSD_P90(psd_dataframe_upper_mass_above_threshold['2019-09-06 15:00:00':'2019-09-06 17:00:00'], dlogd)
psd_lower_mass_above_threshold_p90_dlogd_haboob, psd_lower_mass_above_threshold_p90_dlogd_norm_haboob = PSD_P90(psd_dataframe_lower_mass_above_threshold['2019-09-06 15:00:00':'2019-09-06 17:00:00'], dlogd)



def plot_PSD_together_upper_lower():

    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,gridspec_kw={'hspace': 0.07})

    # Subplot particles
    ax1.plot(diameters.diam_mean,psd_upper_above_threshold_avg_dlogd, '.-', markersize=4, label= 'Mean upper fidas', color='red')
    ax1.plot(diameters.diam_mean,psd_upper_above_threshold_median_dlogd, '.-', markersize=4, label='Median upper fidas', color='green')
    ax1.plot(diameters.diam_mean,psd_upper_above_threshold_p10_dlogd, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    ax1.plot(diameters.diam_mean,psd_upper_above_threshold_p90_dlogd, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    ax1.plot(diameters.diam_mean, psd_lower_above_threshold_avg_dlogd, '*--', markersize=4, label='Mean lower fidas',color='darkred')
    ax1.plot(diameters.diam_mean, psd_lower_above_threshold_median_dlogd, '*--', markersize=4,label='Median lower fidas', color='darkgreen')
    ax1.plot(diameters.diam_mean, psd_lower_above_threshold_p10_dlogd, '*--', markersize=4,label='Percentile 10 lower fidas', color='darkblue')
    ax1.plot(diameters.diam_mean, psd_lower_above_threshold_p90_dlogd, '*--', markersize=4,label='Percentile 90 lower fidas', color='violet')

    #plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax1.set_ylabel('dN/dlogd (m⁻³)', fontsize=18)
    ax1.set_ylim(bottom=1* pow(10, 3), top=4* pow(10, 8))
    #ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=16)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')

    # Subplot particles
    ax2.plot(diameters.diam_mean,psd_upper_above_threshold_avg_dlogd_norm, '.-', markersize=4, label= 'Mean upper fidas', color='red')
    ax2.plot(diameters.diam_mean,psd_upper_above_threshold_median_dlogd_norm, '.-', markersize=4, label='Median upper fidas', color='green')
    ax2.plot(diameters.diam_mean,psd_upper_above_threshold_p10_dlogd_norm, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    ax2.plot(diameters.diam_mean,psd_upper_above_threshold_p90_dlogd_norm, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    ax2.plot(diameters.diam_mean, psd_lower_above_threshold_avg_dlogd_norm, '*--', markersize=4, label='Mean lower fidas',color='darkred')
    ax2.plot(diameters.diam_mean, psd_lower_above_threshold_median_dlogd_norm, '*--', markersize=4,label='Median lower fidas', color='darkgreen')
    ax2.plot(diameters.diam_mean, psd_lower_above_threshold_p10_dlogd_norm, '*--', markersize=4,label='Percentile 10 lower fidas', color='darkblue')
    ax2.plot(diameters.diam_mean, psd_lower_above_threshold_p90_dlogd_norm, '*--', markersize=4,label='Percentile 90 lower fidas', color='violet')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax2.set_ylabel('Norm. dN/dlogd', fontsize=18)
    ax2.set_ylim(bottom=1* pow(10, -5),top=0.2)
    # ax1.set_ylim(bottom=0, top = 13)
    #ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=16)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xscale('log')
    ax2.set_yscale('log')

    # Subplot mass
    ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_avg_dlogd, '.-', markersize=4, label= 'Mean upper fidas', color='red')
    ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_median_dlogd, '.-', markersize=4, label='Median upper fidas', color='green')
    ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_p10_dlogd, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_p90_dlogd, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_avg_dlogd, '*--', markersize=4, label='Mean lower fidas',color='darkred')
    ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_median_dlogd, '*--', markersize=4,label='Median lower fidas', color='darkgreen')
    ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p10_dlogd, '*--', markersize=4,label='Percentile 10 lower fidas', color='darkblue')
    ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p90_dlogd, '*--', markersize=4,label='Percentile 90 lower fidas', color='violet')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax3.set_ylabel('dM/dlogd (μgm⁻³)', fontsize=18)
    ax3.set_ylim(bottom=1* pow(10, -2), top=50* pow(10, 3))
    # ax1.set_ylim(bottom=0, top = 13)
    ax3.set_xlabel('Mean diameter (µm)', fontsize=18)
    plt.rc('ytick', labelsize=16)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.xaxis.set_minor_locator(AutoMinorLocator())
    ax3.set_xscale('log')
    ax3.set_yscale('log')
    ax3.tick_params(axis='x', labelsize=16)

    # Subplot mass
    ax4.plot(diameters.diam_mean, psd_upper_mass_above_threshold_avg_dlogd_norm, '.-', markersize=4,
             label='Mean upper fidas', color='red')
    ax4.plot(diameters.diam_mean, psd_upper_mass_above_threshold_median_dlogd_norm, '.-', markersize=4,
             label='Median upper fidas', color='green')
    ax4.plot(diameters.diam_mean, psd_upper_mass_above_threshold_p10_dlogd_norm, '.-', markersize=4,
             label='Percentile 10 upper fidas', color='blue')
    ax4.plot(diameters.diam_mean, psd_upper_mass_above_threshold_p90_dlogd_norm, '.-', markersize=4,
             label='Percentile 90 upper fidas', color='purple')

    ax4.plot(diameters.diam_mean, psd_lower_mass_above_threshold_avg_dlogd_norm, '*--', markersize=4,
             label='Mean lower fidas', color='darkred')
    ax4.plot(diameters.diam_mean, psd_lower_mass_above_threshold_median_dlogd_norm, '*--', markersize=4,
             label='Median lower fidas', color='darkgreen')
    ax4.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p10_dlogd_norm, '*--', markersize=4,
             label='Percentile 10 lower fidas', color='darkblue')
    ax4.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p90_dlogd_norm, '*--', markersize=4,
             label='Percentile 90 lower fidas', color='violet')

    # plt.ylim(-20, 40) #the maximum is around 27m/s
    ax4.legend(framealpha=1, frameon=True, fontsize=13, markerscale=2, loc='best')
    ax4.set_ylabel('Norm. dM/dlogd', fontsize=18)
    ax4.set_ylim(bottom=0.5* pow(10, -6), top=9* pow(10, -2))
    # ax1.set_ylim(bottom=0, top = 13)
    ax4.set_xlabel('Mean diameter (µm)', fontsize=18)
    plt.rc('ytick', labelsize=16)
    ax4.grid(b=True, which='major', color='k', linestyle='-')
    ax4.grid(b=True, which='minor', color='grey', linestyle='--')
    ax4.yaxis.set_minor_locator(AutoMinorLocator())
    ax4.set_xscale('log')
    ax4.set_yscale('log')
    ax4.tick_params(axis='x', labelsize=16)

    name = '/PSD_agrupation_upper_and_lower.png'
    fig2.set_size_inches(16, 10)
    fig2.savefig(path_folder + name)


def plot_PSD_together_upper_lower_6thsept_mean_median(diameters,psd_lower_above_threshold_avg_dlogd_morning,psd_lower_above_threshold_median_dlogd_morning,psd_lower_above_threshold_avg_dlogd_haboob, psd_lower_above_threshold_median_dlogd_haboob, psd_lower_above_threshold_avg_dlogd_norm_morning,psd_lower_above_threshold_median_dlogd_norm_morning,psd_lower_above_threshold_avg_dlogd_norm_haboob,psd_lower_above_threshold_median_dlogd_norm_haboob,psd_lower_mass_above_threshold_avg_dlogd_morning,psd_lower_mass_above_threshold_median_dlogd_morning,psd_lower_mass_above_threshold_avg_dlogd_haboob, psd_lower_mass_above_threshold_median_dlogd_haboob, psd_lower_mass_above_threshold_avg_dlogd_norm_morning,psd_lower_mass_above_threshold_median_dlogd_norm_morning,psd_lower_mass_above_threshold_avg_dlogd_norm_haboob,psd_lower_mass_above_threshold_median_dlogd_norm_haboob ):

    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,gridspec_kw={'hspace': 0.07})

    # Subplot particles
    #ax1.plot(diameters.diam_mean,psd_upper_above_threshold_avg_dlogd_morning, '.-', markersize=4, label= 'Mean upper fidas', color='red')
    #ax1.plot(diameters.diam_mean,psd_upper_above_threshold_median_dlogd_morning, '.-', markersize=4, label='Median upper fidas', color='green')
    #ax1.plot(diameters.diam_mean,psd_upper_above_threshold_p10_dlogd_morning, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    #ax1.plot(diameters.diam_mean,psd_upper_above_threshold_p90_dlogd_morning, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    ax1.plot(diameters.diam_mean, psd_lower_above_threshold_avg_dlogd_morning, '*--', markersize=4, label='Mean lower fidas',color='red')
    ax1.plot(diameters.diam_mean, psd_lower_above_threshold_median_dlogd_morning, '*--', markersize=4,label='Median lower fidas', color='green')
    #ax1.plot(diameters.diam_mean, psd_lower_above_threshold_p10_dlogd_morning, '*--', markersize=4,label='Percentile 10 lower fidas', color='blue')
    #ax1.plot(diameters.diam_mean, psd_lower_above_threshold_p90_dlogd_morning, '*--', markersize=4,label='Percentile 90 lower fidas', color='purple')

    #ax1.plot(diameters.diam_mean,psd_upper_above_threshold_avg_dlogd_haboob, '.-', markersize=4, label= 'Mean upper fidas', color='red')
    #ax1.plot(diameters.diam_mean,psd_upper_above_threshold_median_dlogd_haboob, '.-', markersize=4, label='Median upper fidas', color='green')
    #ax1.plot(diameters.diam_mean,psd_upper_above_threshold_p10_dlogd_haboob, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    #ax1.plot(diameters.diam_mean,psd_upper_above_threshold_p90_dlogd_haboob, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    ax1.plot(diameters.diam_mean, psd_lower_above_threshold_avg_dlogd_haboob, '.--', markersize=4, label='Mean lower fidas',color='darkred')
    ax1.plot(diameters.diam_mean, psd_lower_above_threshold_median_dlogd_haboob, '.--', markersize=4,label='Median lower fidas', color='olive')
    #ax1.plot(diameters.diam_mean, psd_lower_above_threshold_p10_dlogd_haboob, '*--', markersize=4,label='Percentile 10 lower fidas', color='darkblue')
    #ax1.plot(diameters.diam_mean, psd_lower_above_threshold_p90_dlogd_haboob, '*--', markersize=4,label='Percentile 90 lower fidas', color='violet')

    #plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax1.set_ylabel('dN/dlogd (m⁻³)', fontsize=18)
    ax1.set_ylim(bottom=1* pow(10, 3), top=4* pow(10, 8))
    #ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=16)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')

    # Subplot particles
    # Subplot particles
    #ax2.plot(diameters.diam_mean,psd_upper_above_threshold_avg_dlogd_norm_morning, '.-', markersize=4, label= 'Mean upper fidas', color='red')
    #ax2.plot(diameters.diam_mean,psd_upper_above_threshold_median_dlogd_norm_morning, '.-', markersize=4, label='Median upper fidas', color='green')
    #ax2.plot(diameters.diam_mean,psd_upper_above_threshold_p10_dlogd_norm_morning, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    #ax2.plot(diameters.diam_mean,psd_upper_above_threshold_p90_dlogd_norm_morning, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    ax2.plot(diameters.diam_mean, psd_lower_above_threshold_avg_dlogd_norm_morning, '*--', markersize=4, label='Mean lower fidas',color='red')
    ax2.plot(diameters.diam_mean, psd_lower_above_threshold_median_dlogd_norm_morning, '*--', markersize=4,label='Median lower fidas', color='green')
    #ax2.plot(diameters.diam_mean, psd_lower_above_threshold_p10_dlogd_norm_morning, '*--', markersize=4,label='Percentile 10 lower fidas', color='blue')
    #ax2.plot(diameters.diam_mean, psd_lower_above_threshold_p90_dlogd_norm_morning, '*--', markersize=4,label='Percentile 90 lower fidas', color='purple')

    #ax2.plot(diameters.diam_mean,psd_upper_above_threshold_avg_dlogd_norm_haboob, '.-', markersize=4, label= 'Mean upper fidas', color='red')
    #ax2.plot(diameters.diam_mean,psd_upper_above_threshold_median_dlogd_norm_haboob, '.-', markersize=4, label='Median upper fidas', color='green')
    #ax2.plot(diameters.diam_mean,psd_upper_above_threshold_p10_dlogd_norm_haboob, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    #ax2.plot(diameters.diam_mean,psd_upper_above_threshold_p90_dlogd_norm_haboob, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    ax2.plot(diameters.diam_mean, psd_lower_above_threshold_avg_dlogd_norm_haboob, '.--', markersize=4, label='Mean lower fidas',color='darkred')
    ax2.plot(diameters.diam_mean, psd_lower_above_threshold_median_dlogd_norm_haboob, '.--', markersize=4,label='Median lower fidas', color='olive')
    #ax2.plot(diameters.diam_mean, psd_lower_above_threshold_p10_dlogd_norm_haboob, '*--', markersize=4,label='Percentile 10 lower fidas', color='darkblue')
    #ax2.plot(diameters.diam_mean, psd_lower_above_threshold_p90_dlogd_norm_haboob, '*--', markersize=4,label='Percentile 90 lower fidas', color='violet')

    # plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax2.set_ylabel('Norm. dN/dlogd', fontsize=18)
    ax2.set_ylim(bottom=1* pow(10, -5),top=0.2)
    #ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=16)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xscale('log')
    ax2.set_yscale('log')

    # Subplot mass
    #ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_avg_dlogd_morning, '.-', markersize=4, label= 'Mean upper fidas', color='red')
    #ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_median_dlogd_morning, '.-', markersize=4, label='Median upper fidas', color='green')
    #ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_p10_dlogd_morning, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    #ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_p90_dlogd_morning, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_avg_dlogd_morning, '*--', markersize=4, label='Mean lower fidas (8-12h)',color='red')
    ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_median_dlogd_morning, '*--', markersize=4,label='Median lower fidas', color='green')
    #ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p10_dlogd_morning, '*--', markersize=4,label='Percentile 10 lower fidas', color='blue')
    #ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p90_dlogd_morning, '*--', markersize=4,label='Percentile 90 lower fidas', color='purple')

    #ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_avg_dlogd_haboob, '.-', markersize=4, label= 'Mean upper fidas', color='red')
    #ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_median_dlogd_haboob, '.-', markersize=4, label='Median upper fidas', color='green')
    #ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_p10_dlogd_haboob, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    #ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_p90_dlogd_haboob, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_avg_dlogd_haboob, '.--', markersize=4, label='Mean lower fidas (15-17h)',color='darkred')
    ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_median_dlogd_haboob, '.--', markersize=4,label='Median lower fidas', color='olive')
    #ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p10_dlogd_haboob, '*--', markersize=4,label='Percentile 10 lower fidas', color='darkblue')
    #ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p90_dlogd_haboob, '*--', markersize=4,label='Percentile 90 lower fidas', color='violet')


     # plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax3.set_ylabel('dM/dlogd (μgm⁻³)', fontsize=18)
    ax3.set_ylim(bottom=1* pow(10, -2), top=50* pow(10, 3))
    ax3.set_xlabel('Mean diameter (µm)', fontsize=18)
    plt.rc('ytick', labelsize=16)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.set_xscale('log')
    ax3.set_yscale('log')
    ax3.tick_params(axis='x', labelsize=16)

    # Subplot mass
    #ax4.plot(diameters.diam_mean,psd_upper_mass_above_threshold_avg_dlogd_norm_morning, '.-', markersize=4, label= 'Mean upper fidas', color='red')
    #ax4.plot(diameters.diam_mean,psd_upper_mass_above_threshold_median_dlogd_norm_morning, '.-', markersize=4, label='Median upper fidas', color='green')
    #ax4.plot(diameters.diam_mean,psd_upper_mass_above_threshold_p10_dlogd_norm_morning, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    #ax4.plot(diameters.diam_mean,psd_upper_mass_above_threshold_p90_dlogd_norm_morning, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    ax4.plot(diameters.diam_mean, psd_lower_mass_above_threshold_avg_dlogd_norm_morning, '*--', markersize=4, label='Mean lower fidas (8-12h)',color='red')
    ax4.plot(diameters.diam_mean, psd_lower_mass_above_threshold_median_dlogd_norm_morning, '*--', markersize=4,label='Median lower fidas (8-12h)', color='green')
    #ax4.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p10_dlogd_norm_morning, '*--', markersize=4,label='Percentile 10 lower fidas', color='blue')
    #ax4.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p90_dlogd_norm_morning, '*--', markersize=4,label='Percentile 90 lower fidas', color='purple')

    #ax4.plot(diameters.diam_mean,psd_upper_mass_above_threshold_avg_dlogd_norm_haboob, '.-', markersize=4, label= 'Mean upper fidas', color='red')
    #ax4.plot(diameters.diam_mean,psd_upper_mass_above_threshold_median_dlogd_norm_haboob, '.-', markersize=4, label='Median upper fidas', color='green')
    #ax4.plot(diameters.diam_mean,psd_upper_mass_above_threshold_p10_dlogd_norm_haboob, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    #ax4.plot(diameters.diam_mean,psd_upper_mass_above_threshold_p90_dlogd_norm_haboob, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    ax4.plot(diameters.diam_mean, psd_lower_mass_above_threshold_avg_dlogd_norm_haboob, '.--', markersize=4, label='Mean lower fidas (15-17h)',color='darkred')
    ax4.plot(diameters.diam_mean, psd_lower_mass_above_threshold_median_dlogd_norm_haboob, '.--', markersize=4,label='Median lower fidas (15-17h)', color='olive')
    #ax4.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p10_dlogd_norm_haboob, '*--', markersize=4,label='Percentile 10 lower fidas', color='darkblue')
    #ax4.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p90_dlogd_norm_haboob, '*--', markersize=4,label='Percentile 90 lower fidas', color='violet')

    # plt.ylim(-20, 40) #the maximum is around 27m/s
    ax4.legend(framealpha=1, frameon=True, fontsize=14, markerscale=2, loc='best')
    ax4.set_ylim(bottom=0.5* pow(10, -6), top=9* pow(10, -2))
    ax4.set_ylabel('Norm. dM/dlogd', fontsize=18)
    # ax1.set_ylim(bottom=0, top = 13)
    ax4.set_xlabel('Mean diameter (µm)', fontsize=18)
    plt.rc('ytick', labelsize=16)
    ax4.grid(b=True, which='major', color='k', linestyle='-')
    ax4.grid(b=True, which='minor', color='grey', linestyle='--')
    ax4.yaxis.set_minor_locator(AutoMinorLocator())
    ax4.set_xscale('log')
    ax4.set_yscale('log')
    ax4.tick_params(axis='x', labelsize=16)

    name = '/PSD_agrupation_lower_morning_haboob_mean_median.png'
    fig2.set_size_inches(16, 10)
    fig2.savefig(path_folder + name)


def plot_PSD_together_upper_lower_6thsept_p10_p90():

    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,gridspec_kw={'hspace': 0.07})

    # Subplot particles
    #ax1.plot(diameters.diam_mean,psd_upper_above_threshold_avg_dlogd_morning, '.-', markersize=4, label= 'Mean upper fidas', color='red')
    #ax1.plot(diameters.diam_mean,psd_upper_above_threshold_median_dlogd_morning, '.-', markersize=4, label='Median upper fidas', color='green')
    #ax1.plot(diameters.diam_mean,psd_upper_above_threshold_p10_dlogd_morning, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    #ax1.plot(diameters.diam_mean,psd_upper_above_threshold_p90_dlogd_morning, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    #ax1.plot(diameters.diam_mean, psd_lower_above_threshold_avg_dlogd_morning, '*--', markersize=4, label='Mean lower fidas',color='red')
    #ax1.plot(diameters.diam_mean, psd_lower_above_threshold_median_dlogd_morning, '*--', markersize=4,label='Median lower fidas', color='green')
    ax1.plot(diameters.diam_mean, psd_lower_above_threshold_p10_dlogd_morning, '*--', markersize=4,label='Percentile 10 lower fidas', color='blue')
    ax1.plot(diameters.diam_mean, psd_lower_above_threshold_p90_dlogd_morning, '*--', markersize=4,label='Percentile 90 lower fidas', color='purple')

    #ax1.plot(diameters.diam_mean,psd_upper_above_threshold_avg_dlogd_haboob, '.-', markersize=4, label= 'Mean upper fidas', color='red')
    #ax1.plot(diameters.diam_mean,psd_upper_above_threshold_median_dlogd_haboob, '.-', markersize=4, label='Median upper fidas', color='green')
    #ax1.plot(diameters.diam_mean,psd_upper_above_threshold_p10_dlogd_haboob, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    #ax1.plot(diameters.diam_mean,psd_upper_above_threshold_p90_dlogd_haboob, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    #ax1.plot(diameters.diam_mean, psd_lower_above_threshold_avg_dlogd_haboob, '.--', markersize=4, label='Mean lower fidas',color='darkred')
    #ax1.plot(diameters.diam_mean, psd_lower_above_threshold_median_dlogd_haboob, '.--', markersize=4,label='Median lower fidas', color='olive')
    ax1.plot(diameters.diam_mean, psd_lower_above_threshold_p10_dlogd_haboob, '.--', markersize=4,label='Percentile 10 lower fidas', color='darkblue')
    ax1.plot(diameters.diam_mean, psd_lower_above_threshold_p90_dlogd_haboob, '.--', markersize=4,label='Percentile 90 lower fidas', color='violet')

    #plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax1.set_ylabel('dN/dlogd (m⁻³)', fontsize=18)
    # ax1.set_ylim(bottom=0, top = 13)
    #ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=16)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')

    # Subplot particles
    # Subplot particles
    #ax2.plot(diameters.diam_mean,psd_upper_above_threshold_avg_dlogd_norm_morning, '.-', markersize=4, label= 'Mean upper fidas', color='red')
    #ax2.plot(diameters.diam_mean,psd_upper_above_threshold_median_dlogd_norm_morning, '.-', markersize=4, label='Median upper fidas', color='green')
    #ax2.plot(diameters.diam_mean,psd_upper_above_threshold_p10_dlogd_norm_morning, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    #ax2.plot(diameters.diam_mean,psd_upper_above_threshold_p90_dlogd_norm_morning, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    #ax2.plot(diameters.diam_mean, psd_lower_above_threshold_avg_dlogd_norm_morning, '*--', markersize=4, label='Mean lower fidas',color='red')
    #ax2.plot(diameters.diam_mean, psd_lower_above_threshold_median_dlogd_norm_morning, '*--', markersize=4,label='Median lower fidas', color='green')
    ax2.plot(diameters.diam_mean, psd_lower_above_threshold_p10_dlogd_norm_morning, '*--', markersize=4,label='Percentile 10 lower fidas', color='blue')
    ax2.plot(diameters.diam_mean, psd_lower_above_threshold_p90_dlogd_norm_morning, '*--', markersize=4,label='Percentile 90 lower fidas', color='purple')

    #ax2.plot(diameters.diam_mean,psd_upper_above_threshold_avg_dlogd_norm_haboob, '.-', markersize=4, label= 'Mean upper fidas', color='red')
    #ax2.plot(diameters.diam_mean,psd_upper_above_threshold_median_dlogd_norm_haboob, '.-', markersize=4, label='Median upper fidas', color='green')
    #ax2.plot(diameters.diam_mean,psd_upper_above_threshold_p10_dlogd_norm_haboob, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    #ax2.plot(diameters.diam_mean,psd_upper_above_threshold_p90_dlogd_norm_haboob, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    #ax2.plot(diameters.diam_mean, psd_lower_above_threshold_avg_dlogd_norm_haboob, '.--', markersize=4, label='Mean lower fidas',color='darkred')
    #ax2.plot(diameters.diam_mean, psd_lower_above_threshold_median_dlogd_norm_haboob, '.--', markersize=4,label='Median lower fidas', color='olive')
    ax2.plot(diameters.diam_mean, psd_lower_above_threshold_p10_dlogd_norm_haboob, '.--', markersize=4,label='Percentile 10 lower fidas', color='darkblue')
    ax2.plot(diameters.diam_mean, psd_lower_above_threshold_p90_dlogd_norm_haboob, '.--', markersize=4,label='Percentile 90 lower fidas', color='violet')

    # plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax2.set_ylabel('Norm. dN/dlogd', fontsize=18)
    # ax1.set_ylim(bottom=0, top = 13)
    #ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=16)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xscale('log')
    ax2.set_yscale('log')

    # Subplot mass
    #ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_avg_dlogd_morning, '.-', markersize=4, label= 'Mean upper fidas', color='red')
    #ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_median_dlogd_morning, '.-', markersize=4, label='Median upper fidas', color='green')
    #ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_p10_dlogd_morning, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    #ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_p90_dlogd_morning, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    #ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_avg_dlogd_morning, '*--', markersize=4, label='Mean lower fidas (8-12h)',color='red')
    #ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_median_dlogd_morning, '*--', markersize=4,label='Median lower fidas', color='green')
    ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p10_dlogd_morning, '*--', markersize=4,label='Percentile 10 lower fidas (8-12h)', color='blue')
    ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p90_dlogd_morning, '*--', markersize=4,label='Percentile 90 lower fidas (8-12h)', color='purple')

    #ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_avg_dlogd_haboob, '.-', markersize=4, label= 'Mean upper fidas', color='red')
    #ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_median_dlogd_haboob, '.-', markersize=4, label='Median upper fidas', color='green')
    #ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_p10_dlogd_haboob, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    #ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_p90_dlogd_haboob, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    #ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_avg_dlogd_haboob, '.--', markersize=4, label='Mean lower fidas (15-17h)',color='darkred')
    #ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_median_dlogd_haboob, '.--', markersize=4,label='Median lower fidas', color='olive')
    ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p10_dlogd_haboob, '.--', markersize=4,label='Percentile 10 lower fidas (15-17h)', color='darkblue')
    ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p90_dlogd_haboob, '.--', markersize=4,label='Percentile 90 lower fidas (15-17h)', color='violet')


     # plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax3.set_ylabel('dM/dlogd (μgm⁻³)', fontsize=18)
    # ax1.set_ylim(bottom=0, top = 13)
    ax3.set_xlabel('Mean diameter (µm)', fontsize=18)
    plt.rc('ytick', labelsize=16)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.set_xscale('log')
    ax3.set_yscale('log')
    ax3.tick_params(axis='x', labelsize=16)

    # Subplot mass
    #ax4.plot(diameters.diam_mean,psd_upper_mass_above_threshold_avg_dlogd_norm_morning, '.-', markersize=4, label= 'Mean upper fidas', color='red')
    #ax4.plot(diameters.diam_mean,psd_upper_mass_above_threshold_median_dlogd_norm_morning, '.-', markersize=4, label='Median upper fidas', color='green')
    #ax4.plot(diameters.diam_mean,psd_upper_mass_above_threshold_p10_dlogd_norm_morning, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    #ax4.plot(diameters.diam_mean,psd_upper_mass_above_threshold_p90_dlogd_norm_morning, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    #ax4.plot(diameters.diam_mean, psd_lower_mass_above_threshold_avg_dlogd_norm_morning, '*--', markersize=4, label='Mean lower fidas (8-12h)',color='red')
    #ax4.plot(diameters.diam_mean, psd_lower_mass_above_threshold_median_dlogd_norm_morning, '*--', markersize=4,label='Median lower fidas (8-12h)', color='green')
    ax4.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p10_dlogd_norm_morning, '*--', markersize=4,label='Percentile 10 lower fidas (8-12h)', color='blue')
    ax4.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p90_dlogd_norm_morning, '*--', markersize=4,label='Percentile 90 lower fidas (8-12h)', color='purple')

    #ax4.plot(diameters.diam_mean,psd_upper_mass_above_threshold_avg_dlogd_norm_haboob, '.-', markersize=4, label= 'Mean upper fidas', color='red')
    #ax4.plot(diameters.diam_mean,psd_upper_mass_above_threshold_median_dlogd_norm_haboob, '.-', markersize=4, label='Median upper fidas', color='green')
    #ax4.plot(diameters.diam_mean,psd_upper_mass_above_threshold_p10_dlogd_norm_haboob, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    #ax4.plot(diameters.diam_mean,psd_upper_mass_above_threshold_p90_dlogd_norm_haboob, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    #ax4.plot(diameters.diam_mean, psd_lower_mass_above_threshold_avg_dlogd_norm_haboob, '.--', markersize=4, label='Mean lower fidas (15-17h)',color='darkred')
    #ax4.plot(diameters.diam_mean, psd_lower_mass_above_threshold_median_dlogd_norm_haboob, '.--', markersize=4,label='Median lower fidas (15-17h)', color='olive')
    ax4.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p10_dlogd_norm_haboob, '.--', markersize=4,label='Percentile 10 lower fidas (15-17h)', color='darkblue')
    ax4.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p90_dlogd_norm_haboob, '.--', markersize=4,label='Percentile 90 lower fidas (15-17h)', color='violet')

    # plt.ylim(-20, 40) #the maximum is around 27m/s
    ax4.legend(framealpha=1, frameon=True, fontsize=12, markerscale=2, loc='best')
    ax4.set_ylabel('Norm. dM/dlogd', fontsize=18)
    # ax1.set_ylim(bottom=0, top = 13)
    ax4.set_xlabel('Mean diameter (µm)', fontsize=18)
    plt.rc('ytick', labelsize=16)
    ax4.grid(b=True, which='major', color='k', linestyle='-')
    ax4.grid(b=True, which='minor', color='grey', linestyle='--')
    ax4.yaxis.set_minor_locator(AutoMinorLocator())
    ax4.set_xscale('log')
    ax4.set_yscale('log')
    ax4.tick_params(axis='x', labelsize=16)

    name = '/PSD_agrupation_lower_morning_haboob_p10_p90.png'
    fig2.set_size_inches(16, 10)
    fig2.savefig(path_folder + name)

def plot_PSD_together_dust_fluxes(dust_fluxes_above_threshold_avg_dlogd,dust_fluxes_above_threshold_avg_dlogd_norm,dust_fluxes_mass_above_threshold_avg_dlogd, dust_fluxes_mass_above_threshold_avg_dlogd_norm):

    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,gridspec_kw={'hspace': 0.07})

    # Subplot particles
    ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd, '.-', markersize=4, label= 'Mean PSD of vertical dust flux', color='red')
    ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_median_dlogd, '.-', markersize=4, label='Median PSD of vertical dust flux', color='green')
    ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_p10_dlogd, '.-', markersize=4, label= 'Percentile 10 PSD of vertical dust flux', color='blue')
    ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_p90_dlogd, '.-', markersize=4, label= 'Percentile 90 PSD of vertical dust flux', color='purple')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax1.set_ylabel('dN/dlogd', fontsize=16)
    # ax1.set_ylim(bottom=0, top = 13)
    #ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')

    # Subplot particles
    ax2.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd_norm, '.-', markersize=4, label= 'Mean PSD of vertical dust flux', color='red')
    ax2.plot(diameters.diam_mean,dust_fluxes_above_threshold_median_dlogd_norm, '.-', markersize=4, label='Median PSD of vertical dust flux', color='green')
    ax2.plot(diameters.diam_mean,dust_fluxes_above_threshold_p10_dlogd_norm, '.-', markersize=4, label= 'Percentile 10 PSD of vertical dust flux', color='blue')
    ax2.plot(diameters.diam_mean,dust_fluxes_above_threshold_p90_dlogd_norm, '.-', markersize=4, label= 'Percentile 90 PSD of vertical dust flux', color='purple')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax2.set_ylabel('Norm. dN/dlogd', fontsize=16)
    # ax1.set_ylim(bottom=0, top = 13)
    #ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xscale('log')
    ax2.set_yscale('log')

    # Subplot mass
    ax3.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_avg_dlogd, '.-', markersize=4, label= 'Mean PSD of vertical dust flux', color='red')
    ax3.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_median_dlogd, '.-', markersize=4, label='Median PSD of vertical dust flux', color='green')
    ax3.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_p10_dlogd, '.-', markersize=4, label= 'Percentile 10 PSD of vertical dust flux', color='blue')
    ax3.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_p90_dlogd, '.-', markersize=4, label= 'Percentile 90 PSD of vertical dust flux', color='purple')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax3.set_ylabel('dM/dlogd', fontsize=16)
    # ax1.set_ylim(bottom=0, top = 13)
    ax3.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.set_xscale('log')
    ax3.set_yscale('log')

    # Subplot mass
    ax4.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_avg_dlogd_norm, '.-', markersize=4, label= 'Mean PSD of vertical dust flux', color='red')
    ax4.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_median_dlogd_norm, '.-', markersize=4, label='Median PSD of vertical dust flux', color='green')
    ax4.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_p10_dlogd_norm, '.-', markersize=4, label= 'Percentile 10 PSD of vertical dust flux', color='blue')
    ax4.plot(diameters.diam_mean,dust_fluxes_mass_above_threshold_p90_dlogd_norm, '.-', markersize=4, label= 'Percentile 90 PSD of vertical dust flux', color='purple')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    ax4.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax4.set_ylabel('Norm. dM/dlogd', fontsize=16)
    # ax1.set_ylim(bottom=0, top = 13)
    ax4.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax4.grid(b=True, which='major', color='k', linestyle='-')
    ax4.grid(b=True, which='minor', color='grey', linestyle='--')
    ax4.yaxis.set_minor_locator(AutoMinorLocator())
    ax4.set_xscale('log')
    ax4.set_yscale('log')

    name = '/PSD_dust_fluxes.png'
    fig2.set_size_inches(16, 10)
    fig2.savefig(path_folder + name)


####First plot of the poster "Total number and mass concentrations from fidas at two heights"
path_folder = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/AGU_2020'
plot_total_nb_and_mass_concent_two_heights(psd_dataframe_upper, psd_dataframe_lower, psd_dataframe_upper_mass, psd_dataframe_lower_mass, x=2)

####Second plot of the poster: Top (bottom) panel: Temporal variability of friction velocity (dust mass fluxes)
friction_vel_and_dust_fluxes(u_star_3m, dust_fluxes, dust_fluxes_mass, x=2)

####Third plot of the poster: Friction velocity and mass particle concent. in upper and lower fidas on 6th Sept 2019
friction_vel_and_mass_concent_6thsept(u_star_3m['2019-09-06 00:00:00':'2019-09-07 00:00:00'], psd_dataframe_lower_mass['2019-09-06 00:00:00':'2019-09-07 00:00:00'],psd_dataframe_upper_mass['2019-09-06 00:00:00':'2019-09-07 00:00:00'], x=1)

####Fourth plot of the poster: PSD for upper and lower fidas dN/dlogd, norm dN/dlogd, dM/dlogd, norm dM/dlogd
plot_PSD_together_upper_lower()

####Fifth plot of the poster: PSD for lower fidas dN/dlogd, norm dN/dlogd, dM/dlogd, norm dM/dlogd on 6th sept morning and afternoon
plot_PSD_together_upper_lower_6thsept_mean_median()


#plot_PSD_together_upper_lower_6thsept_mean_median(diameters,dust_fluxes_above_threshold_avg_dlogd_morning,dust_fluxes_above_threshold_median_dlogd_morning,dust_fluxes_above_threshold_avg_dlogd_haboob, dust_fluxes_above_threshold_median_dlogd_haboob, dust_fluxes_above_threshold_avg_dlogd_norm_morning,dust_fluxes_above_threshold_median_dlogd_norm_morning,dust_fluxes_above_threshold_avg_dlogd_norm_haboob,dust_fluxes_above_threshold_median_dlogd_norm_haboob,dust_fluxes_mass_above_threshold_avg_dlogd_morning,dust_fluxes_mass_above_threshold_median_dlogd_morning,dust_fluxes_mass_above_threshold_avg_dlogd_haboob, dust_fluxes_mass_above_threshold_median_dlogd_haboob, dust_fluxes_mass_above_threshold_avg_dlogd_norm_morning,dust_fluxes_mass_above_threshold_median_dlogd_norm_morning,dust_fluxes_mass_above_threshold_avg_dlogd_norm_haboob,dust_fluxes_mass_above_threshold_median_dlogd_norm_haboob )


#prueba=dust_fluxes[dust_fluxes.apply(lambda x: x>0).any(axis=1)]
#dust_fluxes[(dust_fluxes > 0).all(1)]


###We focus on 6th September
#psd_dataframe_upper_6thsept = psd_dataframe_upper['2019-09-06 00:00:00':'2019-09-07 00:00:00']
#psd_dataframe_lower_6thsept = psd_dataframe_lower['2019-09-06 00:00:00':'2019-09-07 00:00:00']
#psd_dataframe_upper_mass_6thsept = psd_dataframe_upper_mass['2019-09-06 00:00:00':'2019-09-07 00:00:00']
#psd_dataframe_lower_mass_6thsept = psd_dataframe_lower_mass['2019-09-06 00:00:00':'2019-09-07 00:00:00']

#plot_total_nb_mass_concent_two_heights_6thsept(psd_dataframe_upper_6thsept, psd_dataframe_lower_6thsept, psd_dataframe_upper_mass_6thsept, psd_dataframe_lower_mass_6thsept)