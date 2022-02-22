from read_hdf5_fidas import read_hdf5_fidas, read_hdf5_promo
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.ticker import AutoMinorLocator
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr
import pandas as pd
import math
from datetime import datetime
from calculations_PSD import PSD_in_mass, PSD_mean
from plots_PSD import plot_total_nb_15min

rang = 1   # rang==1 means range 0.4-40 microns /// rang==0 means range 0.1-18 microns

#For the moment we use files from 11aug to 4 Sep
#The netcdf file will contain data from 11aug 17:20h to 4th  Sept 11h
#During this time Fidas1 was at upper level and fidas2 close to the ground

#We first need to check if there are repeated timesteps
#If any timestep is missing
#Check the operational and status parameters

####FIDAS 1_UPPER
def load_all_fidas1(mes_study_s,mes_study_e,day_study_s,end_day):
    psd_fidas1_hdf5 = pd.DataFrame()  # To create an empty data frame
    status_and_op_values_FIDAS1 =pd.DataFrame()
    meteo_values_fidas1_hdf5=pd.DataFrame()
    PM_values_fidas1_hdf5=pd.DataFrame()
    for k in range(mes_study_s, (mes_study_e + 1)):
        mes = "%02d" % (k)
        mes_int = int(mes)
        if k==9:
            day_study_s=1
            end_day=4

        for i in range(day_study_s, (end_day + 1)):
            if i==23 or i==25 or i==26 or i==27 or i==29 or i==30:
                #25 Aug there is no data due to the flooding
                #26 Aug there is no data due to the flooding
                continue
            dia = "%02d" % (i)
            dia_int = int(dia)
            path_dia = '/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/fidas1_upper/2021' + mes + dia
            print(path_dia)

            path_dia_fidas1_hdf5 = path_dia+'/'+dia+mes+'21_F1_UP.h5'
            status_and_op_values_FIDAS1_daily,meteo_values_fidas1_hdf5_daily, psd_fidas1_hdf5_daily, PM_values_fidas1_hdf5_daily, diameters_fidas1_hdf5 = read_hdf5_fidas(path_dia_fidas1_hdf5)
            psd_fidas1_hdf5 = psd_fidas1_hdf5.append(psd_fidas1_hdf5_daily)
            status_and_op_values_FIDAS1=status_and_op_values_FIDAS1.append(status_and_op_values_FIDAS1_daily)
            meteo_values_fidas1_hdf5=meteo_values_fidas1_hdf5.append(meteo_values_fidas1_hdf5_daily)
            PM_values_fidas1_hdf5=PM_values_fidas1_hdf5.append(PM_values_fidas1_hdf5_daily)

    return status_and_op_values_FIDAS1,meteo_values_fidas1_hdf5, psd_fidas1_hdf5, PM_values_fidas1_hdf5, diameters_fidas1_hdf5

status_and_op_values_FIDAS1,meteo_values_fidas1_hdf5, psd_fidas1_hdf5, PM_values_fidas1_hdf5, diameters_fidas1_hdf5 = load_all_fidas1(mes_study_s=8,mes_study_e=9,day_study_s=11,end_day=31)

#We remove last column because is the modus column and 1 means is in auto modus
status_without_mod=status_and_op_values_FIDAS1.copy()
status_without_mod=status_without_mod.iloc[:,:-1]
s=np.where(status_without_mod==1)

#We plot temperature and relative humidity to detect microfalls in the voltage
plt.figure()
plt.plot(meteo_values_fidas1_hdf5.Temperature)
dateFmt = md.DateFormatter('%d%b')
xlocator = md.DayLocator(interval=1)
hours = md.DayLocator(interval=2)  # mark every day at 00min
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.gca().set_xlim(meteo_values_fidas1_hdf5.index[0], meteo_values_fidas1_hdf5.index[len(meteo_values_fidas1_hdf5.index) - 1])
plt.xticks(rotation=30)
plt.gca().xaxis.set_major_formatter(dateFmt)
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
plt.ylabel('u*', fontsize=32)
plt.rc('ytick', labelsize=12)
plt.rc('xtick', labelsize=12)
plt.yticks(fontsize=16)
plt.xticks(fontsize=16)
plt.legend(framealpha=0.3, frameon=True, fontsize=28, markerscale=14)











#We do not use last column of psd_dataframe
psd_fidas1_hdf5 = psd_fidas1_hdf5.iloc[:, :-1]
#We convert PSD to mass
### Fidas 1 data HDF5 (1 value every second)
psd_mass_fidas1_hdf5 = PSD_in_mass(psd_fidas1_hdf5, diameters_fidas1_hdf5, 'log_mean')
psd_fidas1_hdf5 = psd_fidas1_hdf5 * pow(10, 6)  # we transform Particles/cm³ to Particles/m³

#We calculate the average of each min
psd_fidas1_avg1min_hdf5 = psd_fidas1_hdf5.resample('60s').mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
psd_fidas1_avg15min_hdf5 = psd_fidas1_hdf5.resample('900s').mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
psd_fidas1_avg15min_hdf5['Cn']=psd_fidas1_avg15min_hdf5.iloc[:, :-1].sum(min_count=1, axis=1)

psd_mass_fidas1_avg15min_hdf5 = psd_mass_fidas1_hdf5.resample('900s').mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
psd_mass_fidas1_avg15min_hdf5['Cn_mass']=psd_mass_fidas1_avg15min_hdf5.iloc[:, :-1].sum(min_count=1, axis=1)
path_folder = '/home/Earth/cgonzal6/Documents/Cristina//M_HAMID/graphs/Dust_fluxes_01072021/'

plot_total_nb_15min(psd_fidas1_avg15min_hdf5,psd_mass_fidas1_avg15min_hdf5, diameters_fidas1_hdf5, 'log_mean', '15min_avg',
                    'Fidas_upper', 2, True, False, path_folder,
                    'fidas_upper_nb_mass_15min_whole_campaign_log_scale')



psd_mass_fidas1_avg15min_hdf5 = psd_mass_fidas1_hdf5.resample('900s').mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!

dlogd = [(math.log(diameters_fidas1_hdf5.diam_max.iloc[idx] * pow(10, -6)) - math.log(diameters_fidas1_hdf5.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters_fidas1_hdf5))]


psd_dataframe_upper_nb_avg_dlogd, psd_dataframe_upper_nb_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(psd_fidas1_avg15min_hdf5, dlogd,
                                                                                   only_normalization=False,
                                                                                   last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)
psd_dataframe_upper_mass_avg_dlogd, psd_dataframe_upper_mass_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(psd_mass_fidas1_avg15min_hdf5, dlogd,
                                                                                       only_normalization=False,
                                                                                       last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)
mean_log_diam = (diameters_fidas1_hdf5.diam_max - diameters_fidas1_hdf5.diam_min) / (np.log(diameters_fidas1_hdf5.diam_max) - np.log(diameters_fidas1_hdf5.diam_min))
mean_log_diam_mor = (diameters.diam_max - diameters.diam_min) / (np.log(diameters.diam_max) - np.log(diameters.diam_min))


# We plot the PSD calculating averages, median and percentiles taking into account each bin
def plot_PSD_together_upper_lower_per_bin():
    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,
                                                  gridspec_kw={'hspace': 0.07})
    # mean_log_diam=diameters.diam_mean
    # Subplot particles
    ax1.plot(mean_log_diam, psd_dataframe_upper_nb_avg_dlogd, '.-', markersize=4, label='Mean upper fidas',
             color='red')
    ax1.plot(mean_log_diam_mor, psd_dataframe_upper_nb_avg_dlogd_mor, '.-', markersize=4, label='Mean upper fidas',
             color='blue')
    ax1.legend(loc='upper center',
               bbox_to_anchor=(1.1, 1.3), fontsize=14, fancybox=False, shadow=False, ncol=4)
    ax1.set_ylabel('dN/dlogd (# m⁻³)', fontsize=18, labelpad=-1)
    ax1.set_xlim(0.18, 43)
    # ax1.set_ylim(bottom=1 * pow(10, 3), top=4 * pow(10, 8))
    # ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=16)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')

    # Subplot particles
    ax2.plot(mean_log_diam, psd_dataframe_upper_nb_avg_dlogd_norm, '.-', markersize=4,
             label='Mean upper fidas', color='red')
    ax2.plot(mean_log_diam_mor, psd_dataframe_upper_nb_avg_dlogd_norm_mor, '.-', markersize=4,
             label='Mean upper fidas', color='blue')
    ax2.set_xlim(0.18, 43)
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax2.set_ylabel('Norm. dN/dlogd', fontsize=18, labelpad=-1)
    # ax2.set_ylim(bottom=1 * pow(10, -5), top=0.2)
    # ax1.set_ylim(bottom=0, top = 13)
    # ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=16)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xscale('log')
    ax2.set_yscale('log')

    # Subplot mass
    ax3.plot(mean_log_diam, psd_dataframe_upper_mass_avg_dlogd, '.-', markersize=4,
             label='Mean upper fidas', color='red')
    ax3.plot(mean_log_diam_mor, psd_dataframe_upper_mass_avg_dlogd_mor, '.-', markersize=4,
             label='Mean upper fidas', color='blue')
    ax3.set_xlim(0.18, 43)
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax3.set_ylabel('dM/dlogd (μgm⁻³)', fontsize=18, labelpad=-1)
    # ax3.set_ylim(bottom=1 * pow(10, -2), top=50 * pow(10, 3))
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
    ax4.plot(mean_log_diam, psd_dataframe_upper_mass_avg_dlogd_norm, '.-', markersize=4,
             label='Mean upper fidas', color='red')
    ax4.plot(mean_log_diam_mor, psd_dataframe_upper_mass_avg_dlogd_norm_mor, '.-', markersize=4,
             label='Mean upper fidas', color='blue')
    ax4.set_xlim(0.18, 43)
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax4.legend(framealpha=1, frameon=True, fontsize=13, markerscale=2, loc='best')
    ax4.set_ylabel('Norm. dM/dlogd', fontsize=18, labelpad=-1)
    # ax4.set_ylim(bottom=0.5 * pow(10, -6), top=9 * pow(10, -2))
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
    fig2.set_size_inches(13, 9)
    #fig2.savefig(path_folder + name)


plot_PSD_together_upper_lower_per_bin()