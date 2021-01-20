#!/usr/bin/env python
##Program to read and plot the files from FIDAS (minute data)
import pandas as pd
import numpy as np
import datetime
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.ticker import AutoMinorLocator
from Open_netcdf_files import open_friction_vel_netcdf, open_psd_level2_netcdf, open_datalogger_netcdf, open_any_netcdf
import math

path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev2/dust_fluxes/dif_conc_nb_20190903_111500.nc'
dif_conc_nb, diameters = open_any_netcdf(path,'dif_conc_nb')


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

del psd_dataframe_upper_aux, psd_dataframe_lower_aux
#We fill the gaps between files with nans
psd_dataframe_upper = psd_dataframe_upper.reindex(pd.date_range(start=psd_dataframe_upper.index[0], end=psd_dataframe_upper.index[-1], freq='15min'))
psd_dataframe_lower = psd_dataframe_lower.reindex(pd.date_range(start=psd_dataframe_lower.index[0], end=psd_dataframe_lower.index[-1], freq='15min'))

#We replace -9999 values by nans
psd_dataframe_upper = psd_dataframe_upper.replace(-9999, np.nan)
psd_dataframe_lower = psd_dataframe_lower.replace(-9999, np.nan)


#Difference between upper and lower concentrations
dif_conc_nb = psd_dataframe_lower - psd_dataframe_upper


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

zeta=pd.concat([zeta_upper,zeta_lower],axis=1)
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

dust_fluxes = pd.DataFrame()
for idx, i in enumerate(diff_conc.index):
    print(i, idx)
    result= (diff_conc.loc[i]).apply(lambda x: x * constant_term_each_time.loc[i])
    dust_fluxes = dust_fluxes.append(result)

### We calculate mass from dN (P/cm³) for each interval
rho = 2.5 * pow(10, 12)  # dust density=2.5g/cm³=2.5*10¹2 microgramos/m³
dust_fluxes_mass = pd.DataFrame(index=dust_fluxes.index)
for idx, i in enumerate(diameters.diam_mean):
    print(i, idx)
    dust_fluxes_mass[idx] = (dust_fluxes[idx]).apply(
        lambda x: x * 1 * pow(10, 6) * math.pi * rho * (1 / 6) * ((i * pow(10, -6)) ** 3))


# We calculate total flux particle number concentration from 0.1 to 27 micrometers
dust_fluxes['total'] = dust_fluxes.iloc[:, 0:78].sum(axis=1,min_count=1)
dust_fluxes_mass['total'] = dust_fluxes_mass.iloc[:, 0:78].sum(axis=1, min_count=1)


##We select all the 15min of dust flux when friction velocity is above 0.2m/s
u_star_above_threshold = u_star_3m[u_star_3m.u_star_3m > 0.2]
dust_fluxes_above_threshold = dust_fluxes[u_star_3m.u_star_3m > 0.2]
dust_fluxes_mass_above_threshold = dust_fluxes_mass[u_star_3m.u_star_3m > 0.2]

dlogd = [(math.log(diameters.diam_max[idx]) - math.log(diameters.diam_min[idx])) for idx in range(len(diameters))]

####Average -->Mean
dust_fluxes_above_threshold_avg = dust_fluxes_above_threshold.iloc[:, 0:78].mean(axis=0)
dust_fluxes_above_threshold_avg_dlogd = dust_fluxes_above_threshold_avg / dlogd
dust_fluxes_above_threshold_avg_dlogd_norm = dust_fluxes_above_threshold_avg_dlogd/dust_fluxes_above_threshold_avg_dlogd.sum()


dust_fluxes_mass_above_threshold_avg = dust_fluxes_mass_above_threshold.iloc[:, 0:78].mean(axis=0)
dust_fluxes_mass_above_threshold_avg_dlogd = dust_fluxes_mass_above_threshold_avg / dlogd
dust_fluxes_mass_above_threshold_avg_dlogd_norm = dust_fluxes_mass_above_threshold_avg_dlogd/dust_fluxes_mass_above_threshold_avg_dlogd.sum()

###Median
dust_fluxes_above_threshold_median = dust_fluxes_above_threshold.iloc[:, 0:78].median(axis=0)
dust_fluxes_above_threshold_median_dlogd = dust_fluxes_above_threshold_median / dlogd
dust_fluxes_above_threshold_median_dlogd_norm = dust_fluxes_above_threshold_median_dlogd/dust_fluxes_above_threshold_median_dlogd.sum()

dust_fluxes_mass_above_threshold_median = dust_fluxes_mass_above_threshold.iloc[:, 0:78].median(axis=0)
dust_fluxes_mass_above_threshold_median_dlogd = dust_fluxes_mass_above_threshold_median / dlogd
dust_fluxes_mass_above_threshold_median_dlogd_norm = dust_fluxes_mass_above_threshold_median_dlogd/dust_fluxes_mass_above_threshold_median_dlogd.sum()

###Percentile 10
dust_fluxes_above_threshold_p10 = dust_fluxes_above_threshold.iloc[:, 0:78].quantile(0.1, axis=0)
dust_fluxes_above_threshold_p10_dlogd = dust_fluxes_above_threshold_p10 / dlogd
dust_fluxes_above_threshold_p10_dlogd_norm = dust_fluxes_above_threshold_p10_dlogd/dust_fluxes_above_threshold_p10_dlogd.sum()

dust_fluxes_mass_above_threshold_p10 = dust_fluxes_mass_above_threshold.iloc[:, 0:78].quantile(0.1, axis=0)
dust_fluxes_mass_above_threshold_p10_dlogd = dust_fluxes_mass_above_threshold_p10 / dlogd
dust_fluxes_mass_above_threshold_p10_dlogd_norm = dust_fluxes_mass_above_threshold_p10_dlogd/dust_fluxes_mass_above_threshold_p10_dlogd.sum()

###Percentile 90
dust_fluxes_above_threshold_p90 = dust_fluxes_above_threshold.iloc[:, 0:78].quantile(0.9, axis=0)
dust_fluxes_above_threshold_p90_dlogd = dust_fluxes_above_threshold_p90 / dlogd
dust_fluxes_above_threshold_p90_dlogd_norm = dust_fluxes_above_threshold_p90_dlogd/dust_fluxes_above_threshold_p90_dlogd.sum()

dust_fluxes_mass_above_threshold_p90 = dust_fluxes_mass_above_threshold.iloc[:, 0:78].quantile(0.9, axis=0)
dust_fluxes_mass_above_threshold_p90_dlogd = dust_fluxes_mass_above_threshold_p90 / dlogd
dust_fluxes_mass_above_threshold_p90_dlogd_norm = dust_fluxes_mass_above_threshold_p90_dlogd/dust_fluxes_mass_above_threshold_p90_dlogd.sum()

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

def plot_total_dust_fluxes(dust_fluxes, n_type):

    if n_type == 'mass':
        label_dust_flux = 'Vertical dust flux (µg/m³)'
        name = '/dust_flux_mass_whole_campaign.png'
        bot=-10
        tp=12500
    elif n_type == 'particles':
        label_dust_flux = 'Vertical dust flux (1/cm³)'
        name = '/dust_flux_particles_whole_campaign.png'
        bot=-5
        tp=100
    fig, ax1 = plt.subplots(1)
    # Subplot total number particles
    ax1.plot(dust_fluxes.index, dust_fluxes['total'], '.-', markersize=2, label= label_dust_flux, color='red')
    #ax1.scatter(dust_fluxes.index, dust_fluxes['tson03'], marker='.',s=2, label='tson01', color='red')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax1.set_ylabel(label_dust_flux, fontsize=16)
    ax1.set_ylim(bottom=bot, top=tp)
    plt.rc('ytick', labelsize=13)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xlim(dust_fluxes.index[0],
                 dust_fluxes.index[len(dust_fluxes.index) - 1])
    ax1.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    fig.set_size_inches(16, 10)
    fig.savefig(path_folder + name)

path_folder = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/AGU_2020/'

L=pd.concat([L_1m,L_3m], axis=1)
def plot_L(dust_fluxes):

    label_name_fidas_lower_1stperiod = 'Total μg/m³ at 1.69m'
    label_name_fidas_lower_2ndperiod = 'Total μg/m³ at 1.83m'
    fig, ax1 = plt.subplots(1)

    # Subplot total number particles
    ax1.scatter(dust_fluxes.index, dust_fluxes['L_1m'], marker='.',s=2,
             label='L01', color='green')
    ax1.scatter(dust_fluxes.index, dust_fluxes['L_3m'], marker='.',s=2,
             label='L03', color='red')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax1.set_ylabel('L(m)', fontsize=16)
    ax1.set_ylim(bottom=-100, top=100)
    plt.rc('ytick', labelsize=13)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xlim(dust_fluxes.index[0],
                 dust_fluxes.index[len(dust_fluxes.index) - 1])
    ax1.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    name = '/L_whole_campaign_new_filter.png'
    fig.set_size_inches(16, 10)
    fig.savefig(path_folder + name)

path_folder = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/AGU_2020/'


def plot_stab_par(dust_fluxes):

    fig, ax1 = plt.subplots(1)

    # Subplot total number particles
    ax1.plot(dust_fluxes.index, dust_fluxes['upper'],'.-',label='z/L_3m upper fidas', markersize=2,color='red')
    ax1.plot(dust_fluxes.index, dust_fluxes['lower'],'.-',label='z/L_3m lower fidas', markersize=2,color='green')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax1.set_ylabel('z/L', fontsize=16)
    ax1.set_ylim(bottom=-1, top=1)
    plt.rc('ytick', labelsize=13)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xlim(dust_fluxes.index[0],
                 dust_fluxes.index[len(dust_fluxes.index) - 1])
    ax1.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    name = '/z_divided_L_whole_campaign_new_filter.png'
    fig.set_size_inches(16, 10)
    fig.savefig(path_folder + name)

path_folder = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/AGU_2020/'



##################################################

######          PLOTS PSD                   ######

##################################################


def plot_promedio_concent_masa_dlogd_per_range(dust_fluxes_above_threshold_avg_dlogd,dust_fluxes_above_threshold_median_dlogd,dust_fluxes_above_threshold_p10_dlogd, dust_fluxes_above_threshold_p90_dlogd, n_type, log_scale):

    if n_type == 'particles':
        label_dust_flux ='Mean PSD of vertical dust flux'
        label_dust_flux_median = 'Median PSD of vertical dust flux'
        label_dust_flux_p10 = 'Percentile 10 PSD of vertical dust flux'
        label_dust_flux_p90 = 'Percentile 90 PSD of vertical dust flux'
        ylab='Norm. dN/dlogd'
        name = '/PSD_particles_norm_dlogd_axislog_onlyx.png'
        bot=-10
        tp=12500
    elif n_type == 'mass':
        label_dust_flux ='Mean PSD of vertical dust flux in mass'
        label_dust_flux_median = 'Median PSD of vertical dust flux in mass'
        label_dust_flux_p10 = 'Percentile 10 PSD of vertical dust flux in mass'
        label_dust_flux_p90 = 'Percentile 90 PSD of vertical dust flux in mass'
        ylab='Norm. dM/dlogd'
        name = '/PSD_mass_norm_dlogd_axislog_onlyx.png'
        bot=-5
        tp=100
    fig, ax1 = plt.subplots()

    # Subplot total number particles
    ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd, '.-', markersize=4, label=label_dust_flux, color='red')
    ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_median_dlogd, '.-', markersize=4, label=label_dust_flux_median, color='brown')
    ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_p10_dlogd, '.-', markersize=4, label=label_dust_flux_p10, color='blue')
    ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_p90_dlogd, '.-', markersize=4, label=label_dust_flux_p90, color='purple')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax1.set_ylabel(ylab, fontsize=16)
    # ax1.set_ylim(bottom=0, top = 13)
    ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    if log_scale == 'True':
        ax1.set_xscale('log')
        #ax1.set_yscale('log')

    fig.set_size_inches(16, 10)
    fig.savefig(path_folder + name)



plot_promedio_concent_masa_dlogd_per_range(dust_fluxes_above_threshold_avg_dlogd,dust_fluxes_above_threshold_median_dlogd,dust_fluxes_above_threshold_p10_dlogd, dust_fluxes_above_threshold_p90_dlogd, 'particles', 'True')
plot_promedio_concent_masa_dlogd_per_range(dust_fluxes_mass_above_threshold_avg_dlogd,dust_fluxes_mass_above_threshold_median_dlogd,dust_fluxes_mass_above_threshold_p10_dlogd, dust_fluxes_mass_above_threshold_p90_dlogd, 'mass', 'True')

plot_promedio_concent_masa_dlogd_per_range(dust_fluxes_above_threshold_avg_dlogd_norm,dust_fluxes_above_threshold_median_dlogd_norm,dust_fluxes_above_threshold_p10_dlogd_norm, dust_fluxes_above_threshold_p90_dlogd_norm, 'particles', 'False')
plot_promedio_concent_masa_dlogd_per_range(dust_fluxes_mass_above_threshold_avg_dlogd_norm,dust_fluxes_mass_above_threshold_median_dlogd_norm,dust_fluxes_mass_above_threshold_p10_dlogd_norm, dust_fluxes_mass_above_threshold_p90_dlogd_norm, 'mass', 'False')

plot_promedio_concent_masa_dlogd_per_range(dust_fluxes_above_threshold_avg_dlogd_norm,dust_fluxes_above_threshold_median_dlogd_norm,dust_fluxes_above_threshold_p10_dlogd_norm, dust_fluxes_above_threshold_p90_dlogd_norm, 'particles', 'True')
plot_promedio_concent_masa_dlogd_per_range(dust_fluxes_mass_above_threshold_avg_dlogd_norm,dust_fluxes_mass_above_threshold_median_dlogd_norm,dust_fluxes_mass_above_threshold_p10_dlogd_norm, dust_fluxes_mass_above_threshold_p90_dlogd_norm, 'mass', 'True')


def plot_PSD_together():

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
    #ax1.set_yscale('log')
    fig.set_size_inches(16, 10)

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
    #ax1.set_yscale('log')
    fig.set_size_inches(16, 10)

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
    #ax1.set_yscale('log')
    fig.set_size_inches(16, 10)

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
    #ax1.set_yscale('log')
    fig.set_size_inches(16, 10)

    name = '/PSD_agrupation.png'
    fig2.set_size_inches(16, 10)
    fig2.savefig(path_folder + name)




def plot_fluxes_together():

    fig2, ((ax1), (ax2)) = plt.subplots(nrows=2, ncols=1, sharex=True, sharey=False,gridspec_kw={'hspace': 0.07})


    # Subplot total number particles
    ax1.plot(dust_fluxes.index, dust_fluxes['total'], '.-', markersize=2, label= 'Vertical dust flux (1/cm³)', color='red')
    #ax1.scatter(dust_fluxes.index, dust_fluxes['tson03'], marker='.',s=2, label='tson01', color='red')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax1.set_ylabel('Vertical dust flux (1/cm³)', fontsize=16)
    bot = -5
    tp = 100
    #ax1.set_ylim(bottom=bot, top=tp)
    ax1.set_yscale('log')
    plt.rc('ytick', labelsize=13)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xlim(dust_fluxes.index[0],
                 dust_fluxes.index[len(dust_fluxes.index) - 1])
    ax1.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    # Subplot total number particles
    ax2.plot(dust_fluxes_mass.index, dust_fluxes_mass['total'], '.-', markersize=2, label= 'Vertical dust flux (µg/m³)', color='red')
    #ax1.scatter(dust_fluxes.index, dust_fluxes['tson03'], marker='.',s=2, label='tson01', color='red')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    ax2.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax2.set_ylabel('Vertical dust flux (µg/m³)', fontsize=16)
    bot = -10
    tp = 12500
    #ax2.set_ylim(bottom=bot, top=tp)
    ax2.set_yscale('log')
    plt.rc('ytick', labelsize=13)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xlim(dust_fluxes.index[0],
                 dust_fluxes.index[len(dust_fluxes.index) - 1])
    ax2.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax2.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax2.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    fig2.set_size_inches(16, 10)
    name = '/Dust_fluxes_agrupation_axislog.png'
    fig2.set_size_inches(16, 10)
    fig2.savefig(path_folder + name)




path_folder = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/AGU_2020/'













def plot_promedio_concent_masa_per_range(dust_fluxes_above_threshold_avg, n_type, log_scale):

    if n_type == 'particles':
        label_dust_flux ='Average PSD of vertical dust flux'
        ylab='dN (1/cm³)'
        name = '/PSD_particles.png'
        bot=-10
        tp=12500
    elif n_type == 'mass':
        label_dust_flux ='Average PSD of vertical dust flux in mass'
        ylab='dM (μg/m³)'
        name = '/PSD_mass.png'
        bot=-5
        tp=100
    fig, ax1 = plt.subplots()

    # Subplot total number particles
    ax1.plot(diameters.diam_mean,dust_fluxes_above_threshold_avg_dlogd, '.-', markersize=4, label=label_dust_flux, color='red')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax1.set_ylabel(ylab, fontsize=16)
    # ax1.set_ylim(bottom=0, top = 13)
    ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    if log_scale == 'True':
        ax1.set_xscale('log')
        ax1.set_yscale('log')

    fig.set_size_inches(16, 10)
    fig.savefig(path_folder + name)

plot_promedio_concent_masa_per_range(dust_fluxes_mass_above_threshold_avg, 'mass', 'False')



plot_promedio_concent_mass_dlogd_per_range(psd_upper_mass_dlogd, psd_lower_mass_dlogd)

psd_dataframe_upper_avg = psd_dataframe_upper.mean(axis=0)
psd_dataframe_lower_avg = psd_dataframe_lower.mean(axis=0)

psd_upper_dlogd = psd_dataframe_upper_avg / dlogd
psd_lower_dlogd = psd_dataframe_lower_avg / dlogd


def plot_promedio_concent_per_range(psd_dataframe_upper_avg, psd_dataframe_lower_avg):
    if nb_dust_event == 0 or nb_dust_event == 1:
        label_name_fidas_lower = 'PSD at at 1.69m'
    else:
        label_name_fidas_lower = 'PSD at at 1.83m'
    fig, ax1 = plt.subplots()

    # Subplot total number particles
    ax1.plot(diameters.diam_mean, psd_dataframe_upper_avg, '.-', markersize=4, label='PSD at 3.47m', color='red')
    ax1.plot(diameters.diam_mean, psd_dataframe_lower_avg, '.-', markersize=4, label=label_name_fidas_lower,
             color='blue')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax1.set_ylabel('P/cm³', fontsize=16)
    ax1.set_ylim(bottom=0, top=13)
    ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    fig.set_size_inches(16, 10)
    name = '/PSD_axisxlog.png'
    fig.savefig(path_folder + name)


plot_promedio_concent_per_range(psd_dataframe_upper_avg, psd_dataframe_lower_avg)


def plot_promedio_concent_dlogd_per_range(psd_upper_dlogd, psd_lower_dlogd):
    if nb_dust_event == 0 or nb_dust_event == 1:
        label_name_fidas_lower = 'PSD at at 1.69m'
    else:
        label_name_fidas_lower = 'PSD at at 1.83m'
    fig, ax1 = plt.subplots()

    # Subplot total number particles
    ax1.plot(diameters.diam_mean, psd_upper_dlogd, '.-', markersize=4, label='PSD at 3.47m', color='red')
    ax1.plot(diameters.diam_mean, psd_lower_dlogd, '.-', markersize=4, label=label_name_fidas_lower, color='blue')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax1.set_ylabel('dN/dlogd', fontsize=16)
    ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=13)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    fig.set_size_inches(16, 10)
    name = '/dN_dlogd.png'
    fig.savefig(path_folder + name)


plot_promedio_concent_dlogd_per_range(psd_upper_dlogd, psd_lower_dlogd)