import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.ticker import AutoMinorLocator
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr
import pandas as pd
import math
import datetime
from datetime import datetime
from datetime import timedelta
import netCDF4 as nc4
from netCDF4 import Dataset as nc
import numpy.ma as ma
import time

#We create a function to read the psd_ .nc netcdf file from level 2 (15min averages) and convert it into a dataframe
def open_psd_level2_netcdf(path):

    #Open netcdf file
    f = nc(path, "r", format="NETCDF4")

    #First examination of the netcdf file
    f.variables

    for ncvar_name in f.variables:
        # List of name, units and shape of the variables in the netcdf file
        print(ncvar_name, f.variables[ncvar_name].units, f.variables[ncvar_name].shape)


    #Saving the metadata of time
    time_metadata = f.variables['time']
    time_start = datetime.strptime(time_metadata.getncattr('units')[15:34],'%Y-%m-%d %H:%M:%S')

    #Accessing data from time, latitude, longitude and altitude
    time_var = ma.getdata(f.variables['time'][:])
    time_end = datetime.strptime(time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(time_start.timestamp()+time_var[-1])),'%Y-%m-%d %H:%M:%S')
    date_time = pd.date_range(time_start,time_end,  periods= time_var.shape[0], tz='UTC')
    latitude = ma.getdata(f.variables['latitude'][:])
    longitude = ma.getdata(f.variables['longitude'][:])
    altitude = ma.getdata(f.variables['altitude'][:])

    #We construct a dataframe with datetime and main variables of the netcdf file
    #Variables: psd_up, diam_min, diam_mean and diam_max
    diameters= pd.DataFrame()
    for idx, ncvar_name in enumerate(list(f.variables)[5:]):
        if ncvar_name=='psd_upper_15avg' or ncvar_name == 'psd_lower_15avg':
            ncvar_val = f.variables[ncvar_name][:]
            # Removing the mask
            ncvar_val = ma.getdata(ncvar_val)
            psd_dataframe=pd.DataFrame(ncvar_val)
            psd_dataframe.index = date_time # setting 'date' as index
        else:
            ncvar_val = f.variables[ncvar_name][:]
            diameters[ncvar_name]=ncvar_val

    #Close the netcdf file
    f.close()

    return psd_dataframe, diameters



##Let's open now a particle size distribution from level 2 (15min averages)
path_psd_lev2='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190903_111500.nc'
psd_dataframe_upper, diameters = open_psd_level2_netcdf(path_psd_lev2)

#We replace -9999 values by nans
psd_dataframe_upper = psd_dataframe_upper.replace(-9999, np.nan)

### We calculate mass from dN (P/cm³) for each interval
rho = 2.5 * pow(10, 12)  # dust density=2.5g/cm³=2.5*10¹2 microgramos/m³

#We convert particle concentrations to P/m³
psd_dataframe_upper_mass = pd.DataFrame(index=psd_dataframe_upper.index)
for idx, i in enumerate(diameters.diam_mean):
    print(i, idx)
    psd_dataframe_upper_mass[idx] = (psd_dataframe_upper[idx]).apply(
        lambda x: x * 1 * pow(10, 6) * math.pi * rho * (1 / 6) * ((i * pow(10, -6)) ** 3))

#We calculate dlogd
dlogd = [(math.log(diameters.diam_max[idx]* pow(10, -6)) - math.log(diameters.diam_min[idx]* pow(10, -6))) for idx in range(len(diameters))]

###We want to calculate the mean PSD for the time period of this file
####Average -->Mean
def PSD_mean(dust_fluxes_above_threshold, dlogd):
    dust_fluxes_above_threshold_avg = dust_fluxes_above_threshold.iloc[:, 0:78].mean(axis=0)
    dust_fluxes_above_threshold_avg_dlogd = dust_fluxes_above_threshold_avg / dlogd
    dust_fluxes_above_threshold_avg_dlogd_norm = dust_fluxes_above_threshold_avg_dlogd/dust_fluxes_above_threshold_avg_dlogd.sum()
    return dust_fluxes_above_threshold_avg_dlogd, dust_fluxes_above_threshold_avg_dlogd_norm

psd_fidas1_avg_dlogd, psd_fidas1_avg_dlogd_norm = PSD_mean(psd_dataframe_upper, dlogd)
psd_mass_fidas1_avg_dlogd, psd_mass_fidas1_avg_dlogd_norm = PSD_mean(psd_dataframe_upper_mass, dlogd)


def plot_PSD(psd_upper_above_threshold_avg_dlogd,psd_upper_above_threshold_avg_dlogd_norm,psd_upper_mass_above_threshold_avg_dlogd,psd_upper_mass_above_threshold_avg_dlogd_norm):

    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,gridspec_kw={'hspace': 0.07})

    # Subplot particles
    ax1.plot(diameters.diam_mean,psd_upper_above_threshold_avg_dlogd, '.-', markersize=4, label= 'Mean upper fidas', color='red')
    #ax1.plot(diameters.diam_mean,psd_upper_above_threshold_median_dlogd, '.-', markersize=4, label='Median upper fidas', color='green')
    #ax1.plot(diameters.diam_mean,psd_upper_above_threshold_p10_dlogd, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    #ax1.plot(diameters.diam_mean,psd_upper_above_threshold_p90_dlogd, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    #plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax1.set_ylabel('dN/dlogd (m⁻³)', fontsize=18)
    #ax1.set_ylim(bottom=1* pow(10, 3), top=4* pow(10, 8))
    #ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=16)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')

    # Subplot particles
    ax2.plot(diameters.diam_mean,psd_upper_above_threshold_avg_dlogd_norm, '.-', markersize=4, label= 'Mean upper fidas', color='red')
    #ax2.plot(diameters.diam_mean,psd_upper_above_threshold_median_dlogd_norm, '.-', markersize=4, label='Median upper fidas', color='green')
    #ax2.plot(diameters.diam_mean,psd_upper_above_threshold_p10_dlogd_norm, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    #ax2.plot(diameters.diam_mean,psd_upper_above_threshold_p90_dlogd_norm, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    # plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax2.set_ylabel('Norm. dN/dlogd', fontsize=18)
    #ax2.set_ylim(bottom=1* pow(10, -5),top=0.2)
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
    #ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_median_dlogd, '.-', markersize=4, label='Median upper fidas', color='green')
    #ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_p10_dlogd, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    #ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_p90_dlogd, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    # plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax3.set_ylabel('dM/dlogd (μgm⁻³)', fontsize=18)
    #ax3.set_ylim(bottom=1* pow(10, -2), top=50* pow(10, 3))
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

    # plt.ylim(-20, 40) #the maximum is around 27m/s
    ax4.legend(framealpha=1, frameon=True, fontsize=13, markerscale=2, loc='best')
    ax4.set_ylabel('Norm. dM/dlogd', fontsize=18)
    #ax4.set_ylim(bottom=0.5* pow(10, -6), top=9* pow(10, -2))
    # ax1.set_ylim(bottom=0, top = 13)
    ax4.set_xlabel('Mean diameter (µm)', fontsize=18)
    plt.rc('ytick', labelsize=16)
    ax4.grid(b=True, which='major', color='k', linestyle='-')
    ax4.grid(b=True, which='minor', color='grey', linestyle='--')
    ax4.yaxis.set_minor_locator(AutoMinorLocator())
    ax4.set_xscale('log')
    ax4.set_yscale('log')
    ax4.tick_params(axis='x', labelsize=16)

    fig2.set_size_inches(16, 10)


plot_PSD(psd_fidas1_avg_dlogd, psd_fidas1_avg_dlogd_norm,psd_mass_fidas1_avg_dlogd, psd_mass_fidas1_avg_dlogd_norm)
