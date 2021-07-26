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
from Open_netcdf_files import open_datalogger_netcdf
from plots import plot_variables, type_plot, plot_twovariables, plot_two_general_variables
from Open_netcdf_files import open_friction_vel_netcdf, open_psd_level2_netcdf, open_datalogger_netcdf, open_any_netcdf
from windrose import WindroseAxes, clean
from windrose import WindAxes
from wind_direction_mean_functions import wind_components, mean_sdir



u_star_ec = open_friction_vel_netcdf(path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/u_star_ec.nc')
u_star_ec  = u_star_ec.replace(-9999, np.nan)

hfx_ec = open_friction_vel_netcdf(path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/hfx_ec.nc')
hfx_ec  = hfx_ec.replace(-9999, np.nan)

zeta_ec = open_friction_vel_netcdf(path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/zeta_ec.nc')
zeta_ec  = zeta_ec.replace(-9999, np.nan)


u_star_law = open_friction_vel_netcdf(path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/u_star_law.nc')
u_star_law = u_star_law.replace(-9999, np.nan)

hfx_law = open_friction_vel_netcdf(path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/hfx_law.nc')
hfx_law  = hfx_law.replace(-9999, np.nan)

zeta_law = open_friction_vel_netcdf(path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/zeta_law.nc')
zeta_law  = zeta_law.replace(-9999, np.nan)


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

    if x == 4:
        hours = md.HourLocator(interval=2)
        dateFmt = md.DateFormatter('%d/%m %H:%M')
        xlocator = md.HourLocator(interval=4)


    return hours, dateFmt, xlocator
############################################################################################################

def friction_vel_and_mass_concent_6thsept(u_star_ec,u_star_law,hfx_ec,hfx_law, zeta_ec,zeta_law, x,path_folder):
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    hours, dateFmt, xlocator = type_plot(x)
    fig, (ax1, ax2, ax3) = plt.subplots(3, sharex=True,gridspec_kw={'hspace': 0.11})

    ###Plot friction velocity
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax1.plot(u_star_ec.index, u_star_ec['u_star_3m_ec'], color='blue', label='$u_{*eddy.cov.1m}$')
    ax1.plot(u_star_ec.index, u_star_ec['u_star_1m_ec'], color='green', label='$u_{*eddy.cov.3m}$')
    ax1.plot(u_star_ec.index, u_star_law['u_star_law'], color='orange', label='$u_{*law}$')
    ax1.axhline(y=0.2, color='red', linestyle='--',label='$u_{*thr.}$')
    ax1.legend(framealpha=0.6, frameon=True, fontsize=18, markerscale=4, loc=1)
    ax1.set_ylabel('$u_{*}$(ms⁻¹)',fontsize=16)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)

    ax2.plot(hfx_ec.index, hfx_ec['hfx_3m_ec'], color='blue', label='$hfx_{eddy.cov.1m}$')
    ax2.plot(hfx_ec.index, hfx_ec['hfx_1m_ec'], color='green', label='$hfx_{eddy.cov.3m}$')
    ax2.plot(hfx_law.index, hfx_law['hfx_law'], color='orange', label='$hfx_{law}$')

    #ax2.plot(psd_dataframe_lower_mass['2019-09-07 11:15:00':'2019-10-01 08:15:00'].index, psd_dataframe_lower_mass['Cn_mass'].loc['2019-09-07 11:15:00':'2019-10-01 08:15:00'], label=label_name_fidas_lower_2ndperiod, color='orange')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    ax2.legend(framealpha=0.6, frameon=True, fontsize=18, markerscale=4, loc='best')
    ax2.set_ylabel('Sensible heat flux (Wm⁻2)',fontsize=16)
    #ax2.set_ylim(bottom=0, top = 54000)
    ax2.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xlim(hfx_ec.index[0], hfx_ec.index[len(hfx_ec.index)-1])
    ax2.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax2.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax2.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker


    ax3.plot(zeta_law.index, zeta_law['zeta_law'], color='orange', label='$z/L_{law}$')

    #ax2.plot(psd_dataframe_lower_mass['2019-09-07 11:15:00':'2019-10-01 08:15:00'].index, psd_dataframe_lower_mass['Cn_mass'].loc['2019-09-07 11:15:00':'2019-10-01 08:15:00'], label=label_name_fidas_lower_2ndperiod, color='orange')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    ax3.legend(framealpha=0.6, frameon=True, fontsize=18, markerscale=4, loc='best')
    ax3.set_ylabel('z/L',fontsize=16)
    #ax3.set_ylim(bottom=-10, top = 2)
    ax3.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.set_xlim(zeta_ec.index[0], zeta_ec.index[len(zeta_ec.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    name = '/friction_vel_whole_campaign.png'
    fig.set_size_inches(26, 10)
    fig.savefig(path_folder + name)


path_folder = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/EGU_2021/'
friction_vel_and_mass_concent_6thsept(u_star_ec,u_star_law,hfx_ec,hfx_law,zeta_ec,zeta_law, 2,path_folder)


def open_fidas_lev2():
    ############## NETCDF FILES FIDAS1_UPPER AND FIDAS2_LOWER ################################
    #Specify the path of the file that you want to open
    path_lower= ['/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190903_111500.nc', '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190907_111500.nc']
    path_upper= ['/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190903_111500.nc', '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190907_111500.nc']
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
    psd_dataframe_upper['Cn'] = psd_dataframe_upper.iloc[:, 0:78].sum(axis=1, min_count=5)
    psd_dataframe_lower['Cn'] = psd_dataframe_lower.iloc[:, 0:78].sum(axis=1, min_count=5)

    # We calculate total mass concentration from 0.1 to 27 micrometers
    psd_dataframe_upper_mass['Cn_mass'] = psd_dataframe_upper_mass.iloc[:, 0:78].sum(axis=1,min_count=5)
    psd_dataframe_lower_mass['Cn_mass'] = psd_dataframe_lower_mass.iloc[:, 0:78].sum(axis=1,min_count=5)

    return diameters, psd_dataframe_upper, psd_dataframe_upper_mass, psd_dataframe_lower, psd_dataframe_lower_mass

#We calculate hourly averages
def psd_avg(psd_dataframe_lower, psd_dataframe_lower_mass):
    psd_lower_avg60min = psd_dataframe_lower.resample('3600s', closed='right',label='right', base=0).mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
    psd_lower_avg120min = psd_dataframe_lower.resample('7200s', closed='right',label='right', base=0).mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
    psd_lower_mass_avg60min = psd_dataframe_lower_mass.resample('3600s', closed='right',label='right', base=0).mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
    psd_lower_mass_avg120min = psd_dataframe_lower_mass.resample('7200s', closed='right',label='right', base=0).mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
    return psd_lower_avg60min, psd_lower_avg120min, psd_lower_mass_avg60min, psd_lower_mass_avg120min



#We open fidas data
diameters, psd_dataframe_upper, psd_dataframe_upper_mass, psd_dataframe_lower, psd_dataframe_lower_mass = open_fidas_lev2()
psd_dataframe_upper = psd_dataframe_upper.loc['2019-09-06 00:00:00':'2019-09-07 00:00:00']
psd_dataframe_upper_mass = psd_dataframe_upper_mass.loc['2019-09-06 00:00:00':'2019-09-07 00:00:00']
psd_dataframe_lower = psd_dataframe_lower.loc['2019-09-06 00:00:00':'2019-09-07 00:00:00']
psd_dataframe_lower_mass = psd_dataframe_lower_mass.loc['2019-09-06 00:00:00':'2019-09-07 00:00:00']

psd_lower_avg60min, psd_lower_avg120min, psd_lower_mass_avg60min, psd_lower_mass_avg120min = psd_avg(psd_dataframe_lower, psd_dataframe_lower_mass)
psd_upper_avg60min, psd_upper_avg120min, psd_upper_mass_avg60min, psd_upper_mass_avg120min = psd_avg(psd_dataframe_upper, psd_dataframe_upper_mass)



def plot_total_nb_15min_ustar_hfx(dataframe_15min, dataframe_15min_mass, dataframe_1h,dataframe_1h_mass,dataframe_2h, dataframe_2h_mass,diameters,lab_15min,lab_1h,lab_2h,title, x,yaxis_log,rel_conc, path_folder, name_png):
    """This function allows to create a plot of the PSD during a time series"""
    # dataframe_15min, dataframe_1h and dataframe_2h must contain a column called "Cn" which is the total amount of particles (cm⁻3) in the whole range
    # dataframe_15min_mass, dataframe_1h_mass and dataframe_2h_mass must contain a column called "Cn_mass" which is the total amount of mass (microgr/m3) in the whole range
    # lab_15min, lab_1h, lab_2h : labels of the lines plotted in the figures
    # Title of the whole plot: example -> Fidas1 or Fidas2
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    # diameters dataframe with at least one column called "diam_mean"
    hours, dateFmt, xlocator = type_plot(x)

    #yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
    #rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes


    last_col=dataframe_15min.shape[1]-1

    fig, ((ax1, ax3, ax5, ax7)) = plt.subplots(nrows=4, ncols=1, sharex=True, sharey=False,gridspec_kw={'hspace': 0.3})
    #Subplot total number particles

    ax1.plot(dataframe_15min.index,
             dataframe_15min['Cn'], label=lab_15min,color='black', marker=".")
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.set_ylabel(' Number conc. 0.1-27 (cm⁻³)',fontsize=18)
    ax1.set_yscale('log')
    ax1.set_ylabel(' Number conc. \n 0.19-27µm (cm⁻³)',fontsize=13,weight='bold')
    #ax1.set_ylim(bottom=0, top = 1200)
    ax1.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    #ax1.yaxis.set_minor_locator(AutoMinorLocator())

    ax2 = ax1.twinx()
    CS = ax2.contourf(dataframe_15min.index, diameters.diam_mean, np.transpose(dataframe_15min.iloc[:, 0:last_col]),
                      cmap='jet', alpha=0.5)
    if yaxis_log == True:
        ax2.set_yscale('log')
    p2 = ax2.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.884, p2[2] - p2[0], 0.015])
    cbar=plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out',length=2,pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% Number conc. 0.19-27µm (% cm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('Number conc. 0.19-27µm (cm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    ax2.set_ylabel('$d_P (µm)$',fontsize=18)
    leg1=ax1.legend(frameon=False,fontsize=18, markerscale=2, loc=1)
    leg1.set_zorder(20)
    #ax2.add_artist(leg1)
    #leg1.remove()
    ax1.set_xlim(dataframe_15min.index[0], dataframe_15min.index[len(dataframe_15min.index)-1])
    ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    ax1.tick_params(axis='x',rotation=30)
    #Subplot mass concent 15min

    ax3.plot(dataframe_15min_mass.index,
             dataframe_15min_mass['Cn_mass'], label=lab_15min,color='black', marker=".")
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax3.set_ylabel('Mass conc. 0.1-27 (μgm⁻³)',fontsize=18)
    ax3.set_yscale('log')
    #ax1.set_ylim(bottom=0, top = 1200)
    ax3.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    #ax1.yaxis.set_minor_locator(AutoMinorLocator())

    ax4 = ax3.twinx()
    CS = ax4.contourf(dataframe_15min_mass.index, diameters.diam_mean, np.transpose(dataframe_15min_mass.iloc[:, 0:last_col]),
                      cmap='jet', alpha=0.5)
    if yaxis_log == True:
        ax4.set_yscale('log')
    p2 = ax4.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.681, p2[2] - p2[0], 0.015])
    cbar=plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out',length=2,pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% Mass conc. 0.19-27µm (% μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('Mass conc. 0.19-27µm (μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    ax4.set_ylabel('$d_P (µm)$',fontsize=18)
    leg1=ax3.legend(frameon=False,fontsize=18, markerscale=2, loc=1)
    leg1.set_zorder(20)
    ax3.set_ylabel(' Mass conc. \n 0.19-27µm (μgm⁻³)',fontsize=13,weight='bold')
    #fig.suptitle(title,fontsize=15, weight='bold')

    ###Plot friction velocity
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax5.plot(u_star_ec.index, u_star_ec['u_star_3m_ec'], color='blue', label='$u_{*eddy.cov.1m}$')
    ax5.plot(u_star_ec.index, u_star_ec['u_star_1m_ec'], color='green', label='$u_{*eddy.cov.3m}$')
    ax5.plot(u_star_ec.index, u_star_law['u_star_law'], color='orange', label='$u_{*law}$')
    ax5.legend(framealpha=0.6, frameon=True, fontsize=16, markerscale=4, loc=1)
    ax5.set_ylabel('$u_{*}$(ms⁻¹)',fontsize=13,weight='bold')
    ax5.grid(b=True, which='major', color='k', linestyle='-')
    ax5.grid(b=True, which='minor', color='grey', linestyle='--')
    ax5.yaxis.set_minor_locator(AutoMinorLocator())
    ax5.tick_params(axis='both', labelsize=18)
    ax7.plot(hfx_ec.index, hfx_ec['hfx_3m_ec'], color='blue', label='$hfx_{eddy.cov.1m}$')
    ax7.plot(hfx_ec.index, hfx_ec['hfx_1m_ec'], color='green', label='$hfx_{eddy.cov.3m}$')
    ax7.plot(hfx_law.index, hfx_law['hfx_law'], color='orange', label='$hfx_{law}$')

    #ax2.plot(psd_dataframe_lower_mass['2019-09-07 11:15:00':'2019-10-01 08:15:00'].index, psd_dataframe_lower_mass['Cn_mass'].loc['2019-09-07 11:15:00':'2019-10-01 08:15:00'], label=label_name_fidas_lower_2ndperiod, color='orange')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    ax7.legend(framealpha=0.6, frameon=True, fontsize=16, markerscale=4, loc='best')
    ax7.set_ylabel('Sensible heat \n flux (Wm⁻2)',fontsize=13,weight='bold')
    ax7.grid(b=True, which='major', color='k', linestyle='-')
    ax7.grid(b=True, which='minor', color='grey', linestyle='--')
    ax7.set_ylim(bottom=-50, top = 500)
    ax7.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax7.grid(b=True, which='major', color='k', linestyle='-')
    ax7.grid(b=True, which='minor', color='grey', linestyle='--')
    ax7.set_xlim(dataframe_15min.index[0], dataframe_15min.index[len(dataframe_15min.index)-1])
    ax7.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax7.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax7.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    ax7.tick_params(axis='x',rotation=30)

    fig.set_size_inches(26, 10)

plot_total_nb_15min_ustar_hfx(psd_dataframe_lower,psd_dataframe_lower_mass, psd_lower_avg60min,psd_lower_mass_avg60min,psd_lower_avg120min,psd_lower_mass_avg120min,diameters,'15min_avg','1h_avg','2h_avg','Fidas_lower',1,True,False,path_folder, 'fidas_lower_nb_mass_15min_1h_2h_6thsept_log_scale')
