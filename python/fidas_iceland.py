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

#Function to transform PSD from particles to mass
def PSD_in_mass(psd_dataframe, diameters,nb_channels):
    #As input we put directly the whole dataframe size_dist_values_FIDAS1
    '''We calculate mass in micrograms/m³ from dN (P/cm³) for each interval'''
    #We cut our dataframe to remove Cn and Range (last columns of size_dist_values_FIDAS1)
    psd_dataframe = psd_dataframe.iloc[:, 0:nb_channels]
    rho = 2.5 * pow(10, 12)  # dust density=2.5g/cm³=2.5*10¹2 microgramos/m³
    psd_dataframe_mass = pd.DataFrame(index=psd_dataframe.index)
    for idx, i in enumerate(diameters.diam_mean):
        print(i, idx)
        psd_dataframe_mass[idx] = (psd_dataframe.iloc[:,idx]).apply(
            lambda x: x * 1 * pow(10, 6) * math.pi * rho * (1 / 6) * ((i * pow(10, -6)) ** 3))

    # We calculate total mass concentration in the selected range (0.18 to 18) or (0.4 to 40)
    psd_dataframe_mass['Cn_mass'] = psd_dataframe_mass.iloc[:, 0:nb_channels].sum(axis=1)
    return psd_dataframe_mass

#Function to calculate mean PSD
def PSD_mean(dust_fluxes_above_threshold, dlogd, nb_channels):
    dust_fluxes_above_threshold_avg = dust_fluxes_above_threshold.iloc[:, 0:nb_channels].mean(axis=0)
    dust_fluxes_above_threshold_avg_dlogd = dust_fluxes_above_threshold_avg / dlogd
    dust_fluxes_above_threshold_avg_dlogd_norm = dust_fluxes_above_threshold_avg_dlogd/dust_fluxes_above_threshold_avg_dlogd.sum()
    return dust_fluxes_above_threshold_avg_dlogd, dust_fluxes_above_threshold_avg_dlogd_norm


def plot_PSD_together_upper_lower(diameters_up, diameters_low, psd_upper_above_threshold_avg_dlogd, psd_lower_above_threshold_avg_dlogd,psd_upper_above_threshold_avg_dlogd_norm, psd_lower_above_threshold_avg_dlogd_norm,psd_upper_mass_above_threshold_avg_dlogd, psd_lower_mass_above_threshold_avg_dlogd,psd_upper_mass_above_threshold_avg_dlogd_norm, psd_lower_mass_above_threshold_avg_dlogd_norm,label_dat1,label_dat2, path_folder, name):

    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,gridspec_kw={'hspace': 0.1})

    # Subplot particles
    ax1.plot(diameters_up.diam_mean,psd_upper_above_threshold_avg_dlogd, '.-', markersize=4, label= label_dat1, color='red')
    #ax1.plot(diameters.diam_mean,psd_upper_above_threshold_median_dlogd, '.-', markersize=4, label='Median upper fidas', color='green')
    #ax1.plot(diameters.diam_mean,psd_upper_above_threshold_p10_dlogd, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    #ax1.plot(diameters.diam_mean,psd_upper_above_threshold_p90_dlogd, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    ax1.plot(diameters_low.diam_mean, psd_lower_above_threshold_avg_dlogd, '*--', markersize=4, label=label_dat2,color='darkred')
    #ax1.plot(diameters.diam_mean, psd_lower_above_threshold_median_dlogd, '*--', markersize=4,label='Median lower fidas', color='darkgreen')
    #ax1.plot(diameters.diam_mean, psd_lower_above_threshold_p10_dlogd, '*--', markersize=4,label='Percentile 10 lower fidas', color='darkblue')
    #ax1.plot(diameters.diam_mean, psd_lower_above_threshold_p90_dlogd, '*--', markersize=4,label='Percentile 90 lower fidas', color='violet')

    #plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax1.set_ylabel('dN/dlogd (cm⁻³)', fontsize=20)
    #ax1.set_ylim(bottom=1* pow(10, 3), top=4* pow(10, 8))
    #ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=12)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')

    # Subplot particles
    ax2.plot(diameters_up.diam_mean,psd_upper_above_threshold_avg_dlogd_norm, '.-', markersize=4, label= label_dat1, color='red')
    #ax2.plot(diameters.diam_mean,psd_upper_above_threshold_median_dlogd_norm, '.-', markersize=4, label='Median upper fidas', color='green')
    #ax2.plot(diameters.diam_mean,psd_upper_above_threshold_p10_dlogd_norm, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    #ax2.plot(diameters.diam_mean,psd_upper_above_threshold_p90_dlogd_norm, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    ax2.plot(diameters_low.diam_mean, psd_lower_above_threshold_avg_dlogd_norm, '*--', markersize=4, label=label_dat2,color='darkred')
    #ax2.plot(diameters.diam_mean, psd_lower_above_threshold_median_dlogd_norm, '*--', markersize=4,label='Median lower fidas', color='darkgreen')
    #ax2.plot(diameters.diam_mean, psd_lower_above_threshold_p10_dlogd_norm, '*--', markersize=4,label='Percentile 10 lower fidas', color='darkblue')
    #ax2.plot(diameters.diam_mean, psd_lower_above_threshold_p90_dlogd_norm, '*--', markersize=4,label='Percentile 90 lower fidas', color='violet')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax2.set_ylabel('Norm. dN/dlogd', fontsize=20)
    #ax2.set_ylim(bottom=1* pow(10, -5),top=0.2)
    # ax1.set_ylim(bottom=0, top = 13)
    #ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=12)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xscale('log')
    ax2.set_yscale('log')

    # Subplot mass
    ax3.plot(diameters_up.diam_mean,psd_upper_mass_above_threshold_avg_dlogd, '.-', markersize=4, label= label_dat1, color='red')
    #ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_median_dlogd, '.-', markersize=4, label='Median upper fidas', color='green')
    #ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_p10_dlogd, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    #ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_p90_dlogd, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    ax3.plot(diameters_low.diam_mean, psd_lower_mass_above_threshold_avg_dlogd, '*--', markersize=4, label=label_dat2,color='darkred')
    #ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_median_dlogd, '*--', markersize=4,label='Median lower fidas', color='darkgreen')
    #ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p10_dlogd, '*--', markersize=4,label='Percentile 10 lower fidas', color='darkblue')
    #ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p90_dlogd, '*--', markersize=4,label='Percentile 90 lower fidas', color='violet')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax3.set_ylabel('dM/dlogd (μgm⁻³)', fontsize=20)
    #ax3.set_ylim(bottom=1* pow(10, -2), top=50* pow(10, 3))
    # ax1.set_ylim(bottom=0, top = 13)
    ax3.set_xlabel('Mean diameter (µm)', fontsize=20)
    plt.rc('ytick', labelsize=12)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.xaxis.set_minor_locator(AutoMinorLocator())
    ax3.set_xscale('log')
    ax3.set_yscale('log')
    ax3.tick_params(axis='x', labelsize=16)

    # Subplot mass
    ax4.plot(diameters_up.diam_mean, psd_upper_mass_above_threshold_avg_dlogd_norm, '.-', markersize=4,
             label=label_dat1, color='red')
    #ax4.plot(diameters.diam_mean, psd_upper_mass_above_threshold_median_dlogd_norm, '.-', markersize=4,
    #         label='Median fidas 1', color='green')
    #ax4.plot(diameters.diam_mean, psd_upper_mass_above_threshold_p10_dlogd_norm, '.-', markersize=4,
    #         label='Percentile 10 fidas 1', color='blue')
    #ax4.plot(diameters.diam_mean, psd_upper_mass_above_threshold_p90_dlogd_norm, '.-', markersize=4,
    #         label='Percentile 90 fidas 1', color='purple')

    ax4.plot(diameters_low.diam_mean, psd_lower_mass_above_threshold_avg_dlogd_norm, '*--', markersize=4, label=label_dat2, color='darkred')
    #ax4.plot(diameters.diam_mean, psd_lower_mass_above_threshold_median_dlogd_norm, '*--', markersize=4,
    #         label='Median fidas 2', color='darkgreen')
    #ax4.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p10_dlogd_norm, '*--', markersize=4,
    #         label='Percentile 10 fidas 2', color='darkblue')
    #ax4.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p90_dlogd_norm, '*--', markersize=4,
    #         label='Percentile 90 fidas 2', color='violet')

    # plt.ylim(-20, 40) #the maximum is around 27m/s
    ax4.legend(framealpha=1, frameon=True, fontsize=13, markerscale=2, loc='best')
    ax4.set_ylabel('Norm. dM/dlogd', fontsize=20)
    #ax4.set_ylim(bottom=0.5* pow(10, -6), top=9* pow(10, -2))
    # ax1.set_ylim(bottom=0, top = 13)
    ax4.set_xlabel('Mean diameter (µm)', fontsize=20)
    plt.rc('ytick', labelsize=12)
    ax4.grid(b=True, which='major', color='k', linestyle='-')
    ax4.grid(b=True, which='minor', color='grey', linestyle='--')
    ax4.yaxis.set_minor_locator(AutoMinorLocator())
    ax4.set_xscale('log')
    ax4.set_yscale('log')
    ax4.tick_params(axis='x', labelsize=16)
    fig2.set_size_inches(16, 10)
    fig2.savefig(path_folder + name)



rang = 1   # rang==1 means range 0.4-40 microns /// rang==0 means range 0.1-18 microns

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
            if i==23 or i==25 or i==26 :
                #I don't know why hdf5 file from 23rd aug is not possible to open. However, if needed, .promo file is available for that day
                #25th and 26th flooding in the main site
                continue
            dia = "%02d" % (i)
            dia_int = int(dia)
            path_dia = '/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/original_files/fidas1_upper/2021' + mes + dia
            print(path_dia)

            path_dia_fidas1_hdf5 = path_dia+'/'+dia+mes+'21_F1_UP.h5'
            status_and_op_values_FIDAS1_daily,meteo_values_fidas1_hdf5_daily, psd_fidas1_hdf5_daily, PM_values_fidas1_hdf5_daily, diameters_fidas1_hdf5 = read_hdf5_fidas(path_dia_fidas1_hdf5)
            psd_fidas1_hdf5 = psd_fidas1_hdf5.append(psd_fidas1_hdf5_daily)
            status_and_op_values_FIDAS1=status_and_op_values_FIDAS1.append(status_and_op_values_FIDAS1_daily)
            meteo_values_fidas1_hdf5=meteo_values_fidas1_hdf5.append(meteo_values_fidas1_hdf5_daily)
            PM_values_fidas1_hdf5=PM_values_fidas1_hdf5.append(PM_values_fidas1_hdf5_daily)

    return status_and_op_values_FIDAS1,meteo_values_fidas1_hdf5, psd_fidas1_hdf5, PM_values_fidas1_hdf5, diameters_fidas1_hdf5

status_and_op_values_FIDAS1,meteo_values_fidas1_hdf5, psd_fidas1_hdf5, PM_values_fidas1_hdf5, diameters_fidas1_hdf5 = load_all_fidas1(mes_study_s=8,mes_study_e=9,day_study_s=11,end_day=31)

#psd_fidas1_hdf5.to_csv('/home/bscuser/Documents/Iceland_campaign/plots_fidas/psd_fidas1_hdf5.csv')

#We convert PSD to mass
### Fidas 1 data HDF5 (1 value every second)
psd_mass_fidas1_hdf5 = PSD_in_mass(psd_fidas1_hdf5, diameters_fidas1_hdf5, 78)


#We calculate the average of each min
psd_fidas1_avg1min_hdf5 = psd_fidas1_hdf5.resample('60s').mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
psd_fidas1_avg15min_hdf5 = psd_fidas1_hdf5.resample('900s').mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
psd_fidas1_avg1h_hdf5 = psd_fidas1_hdf5.resample('3600s').mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
psd_fidas1_avg2h_hdf5 = psd_fidas1_hdf5.resample('7200s').mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!

#psd_fidas1_avg1min_hdf5 = psd_fidas1_avg1min_hdf5.iloc[1:-1,:] #We remove first and last value to agree with .promo file

psd_mass_fidas1_avg1min_hdf5 = psd_mass_fidas1_hdf5.resample('60s').mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
psd_mass_fidas1_avg15min_hdf5 = psd_mass_fidas1_hdf5.resample('900s').mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!


psd_mass_fidas1_hdf5['sec']=psd_mass_fidas1_hdf5.index.second
psd_mass_fidas1_avg15min_mov_hdf5 = psd_mass_fidas1_hdf5.rolling(900).mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!

psd_mass_fidas1_avg1h_hdf5 = psd_mass_fidas1_hdf5.resample('3600s').mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
psd_mass_fidas1_avg2h_hdf5 = psd_mass_fidas1_hdf5.resample('7200s').mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
#psd_mass_fidas1_avg1min_hdf5 = psd_mass_fidas1_avg1min_hdf5.iloc[1:-1,:] #We remove first and last value to agree with .promo file

PM_values_fidas1_avg1min_hdf5 = PM_values_fidas1_hdf5.resample('60s').mean()  #TAKE CARE!!! In this case label='right' because for PM values timestamp is the end time
PM_values_fidas1_avg15min_hdf5 = PM_values_fidas1_hdf5.resample('900s').mean()  #TAKE CARE!!! In this case label='right' because for PM values timestamp is the end time

####FIDAS 2_LOWER
def load_all_fidas2(mes_study_s,mes_study_e,day_study_s,end_day):
    psd_fidas2_hdf5 = pd.DataFrame()  # To create an empty data frame
    status_and_op_values_FIDAS2 =pd.DataFrame()
    meteo_values_fidas2_hdf5=pd.DataFrame()
    PM_values_fidas2_hdf5=pd.DataFrame()
    for k in range(mes_study_s, (mes_study_e + 1)):
        mes = "%02d" % (k)
        mes_int = int(mes)
        if k==9:
            day_study_s=1
            end_day=4

        for i in range(day_study_s, (end_day + 1)):
            if i==23 or i==25 or i==26:
                #I don't know why hdf5 file from 23rd aug is not possible to open. However, if needed, .promo file is available for that day
                #25th and 26th flooding in the main site
                continue
            dia = "%02d" % (i)
            dia_int = int(dia)
            path_dia = '/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/original_files/fidas2_lower/2021' + mes + dia
            print(path_dia)

            path_dia_fidas2_hdf5 = path_dia+'/'+dia+mes+'21_F2_DOWN.h5'
            status_and_op_values_FIDAS2_daily,meteo_values_fidas2_hdf5_daily, psd_fidas2_hdf5_daily, PM_values_fidas2_hdf5_daily, diameters_fidas2_hdf5 = read_hdf5_fidas(path_dia_fidas2_hdf5)
            psd_fidas2_hdf5 = psd_fidas2_hdf5.append(psd_fidas2_hdf5_daily)
            status_and_op_values_FIDAS2=status_and_op_values_FIDAS2.append(status_and_op_values_FIDAS2_daily)
            meteo_values_fidas2_hdf5=meteo_values_fidas2_hdf5.append(meteo_values_fidas2_hdf5_daily)
            PM_values_fidas2_hdf5=PM_values_fidas2_hdf5.append(PM_values_fidas2_hdf5_daily)

    return status_and_op_values_FIDAS2,meteo_values_fidas2_hdf5, psd_fidas2_hdf5, PM_values_fidas2_hdf5, diameters_fidas2_hdf5

status_and_op_values_FIDAS2,meteo_values_fidas2_hdf5, psd_fidas2_hdf5, PM_values_fidas2_hdf5, diameters_fidas2_hdf5 = load_all_fidas2(mes_study_s=8,mes_study_e=9,day_study_s=11,end_day=31)

#psd_fidas2_hdf5.to_csv('/home/bscuser/Documents/Iceland_campaign/plots_fidas/psd_fidas2_hdf5.csv')
#diameters_fidas2_hdf5.to_csv('/home/bscuser/Documents/Iceland_campaign/plots_fidas/diameters_fidas_hdf5.csv')

path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/fidas1_upper/20210830/DATA_auto_10075_2021_08_30_exported_31052022.data.txt'
path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/fidas2_lower/20210829/DATA_auto_10076_2021_08_29.data_exported_3102022.txt'
path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/fidas2_lower/20210827/DATA_auto_10076_2021_08_27.data_exported_31052022.txt'
path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/fidas2_lower/20210823/DATA_auto_10076_2021_08_23.data_exported_31052022.txt'

def read_promo_files_extracted(path):
    fidas1_up = pd.read_csv(path,sep= "\t",skiprows=[0],parse_dates=[[' ', ' .1']])

    fidas1_up.rename(columns={' _ .1': 'Date'},
                     inplace=True)  # change the name of the columns
    fidas1_up = fidas1_up.drop(fidas1_up.columns[1:5], axis=1)  # Delete the 3rd and 4th columns
    fidas1_up = fidas1_up.drop(fidas1_up.columns[70:146],
                               axis=1)  # Delete last columns containing accumulated sum of psd
    fidas1_up.set_index('Date', inplace=True)  # set column 'date' to index

    # Dropping last n rows using drop
    fidas1_up=fidas1_up.iloc[2:-1,:]
    aux_date = pd.to_datetime(fidas1_up.index, format='%m/%d/%Y %I:%M:%S %p').strftime('%d/%m/%Y %I:%M:%S %p')
    fidas1_up.reset_index(drop=True, inplace=True)
    fidas1_up.index = pd.to_datetime(aux_date, format='%d/%m/%Y %I:%M:%S %p')

    return fidas1_up




#We convert PSD to mass
### Fidas 2 data HDF5 (1 value every second)
psd_mass_fidas2_hdf5 = PSD_in_mass(psd_fidas2_hdf5, diameters_fidas2_hdf5, 78)

#We calculate the average of each min
psd_fidas2_avg1min_hdf5 = psd_fidas2_hdf5.resample('60s').mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
psd_fidas2_avg15min_hdf5 = psd_fidas2_hdf5.resample('900s').mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
#psd_fidas2_avg1min_hdf5 = psd_fidas2_avg1min_hdf5.iloc[1:-1,:] #We remove first and last value to agree with .promo file

psd_mass_fidas2_avg1min_hdf5 = psd_mass_fidas2_hdf5.resample('60s').mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
psd_mass_fidas2_avg15min_hdf5 = psd_mass_fidas2_hdf5.resample('900s').mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
#psd_mass_fidas2_avg1min_hdf5 = psd_mass_fidas2_avg1min_hdf5.iloc[1:-1,:] #We remove first and last value to agree with .promo file

PM_values_fidas2_avg1min_hdf5 = PM_values_fidas2_hdf5.resample('60s').mean()  #TAKE CARE!!! In this case label='right' because for PM values timestamp is the end time
PM_values_fidas2_avg15min_hdf5 = PM_values_fidas2_hdf5.resample('900s').mean()  #TAKE CARE!!! In this case label='right' because for PM values timestamp is the end time

###Comparison between fidas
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


def plot_PM_values(dataframe1,dataframe2,name_var1,name_var2,units_var,x):
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    hours, dateFmt, xlocator = type_plot(x)
    fig, ax3 = plt.subplots()
    plt.scatter(dataframe1.index, (dataframe1[name_var1]), label=(name_var1), color='red')
    plt.scatter(dataframe2.index, dataframe2[name_var2],  label=(name_var2), color='blue')
    #plt.plot(dataframe1.index, (dataframe1[name_var1]), '.-', markersize=2, label=(name_var1), color='red')
    #plt.plot(dataframe2.index, dataframe2[name_var2], '.-', markersize=2, label=(name_var2), color='blue')
    #plt.plot(dataframe3.index, dataframe3[name_var3], '.-', markersize=2, label=(name_var3), color='pink')
    ax3.legend(framealpha=1, frameon=True, fontsize=13, markerscale=2, loc='best')
    ax3.set_ylabel((name_var1+units_var), fontsize=20)
    plt.rc('ytick', labelsize=16)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.tick_params(axis='x', labelsize=16)
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    #plt.tight_layout()

plot_PM_values(PM_values_fidas2_hdf5,PM_values_fidas1_hdf5,'PM10(movavg)','PM10(movavg)','microgr/m³',2)
plot_PM_values(PM_values_fidas2_hdf5,PM_values_fidas1_hdf5,'PM1 (movavg)','PM1 (movavg)','microgr/m³',2)
plot_PM_values(PM_values_fidas2_hdf5,PM_values_fidas1_hdf5,'PM4 (movavg)','PM4 (movavg)','microgr/m³',2)
plot_PM_values(PM_values_fidas2_hdf5,PM_values_fidas1_hdf5,'PM2.5 (movavg)','PM2.5 (movavg)','microgr/m³',2)

def plot_variables(dataframe1,dataframe2,name_var,units_var,x, lab_dat1, lab_dat2, path_folder,name_plot):
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    hours, dateFmt, xlocator = type_plot(x)
    fig, ax3 = plt.subplots()
    #plt.scatter(L01.index, L01, label='L at 1m', marker='.',s=2, color='red')
    #plt.scatter(L03.index, L03, label='L at 3m', marker='.',s=2, color='orange')
    plt.plot(dataframe1.index, dataframe1[name_var], '.-', markersize=2, label=(name_var+lab_dat1), color='red')
    plt.plot(dataframe2.index, dataframe2[name_var], '.-', markersize=2, label=(name_var+lab_dat2), color='blue')
    #plt.plot(dataframe.index, L03, '.-', markersize=2, label='L at 3m', color='orange')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=28, markerscale=4)
    plt.rc('ytick', labelsize=36)
    plt.rc('xtick', labelsize=36)
    # plt.title('Info')
    plt.ylabel((name_var + units_var),fontsize=32)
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

def plot_correlation(dataframe_fidas1,dataframe_fidas2,name_var,label_varx, label_vary, units_var,path_folder,name_plot):
    #len_dataframe1=len(dataframe_fidas1)
    #len_dataframe2=len(dataframe_fidas2)
    #if (len_dataframe1!=len_dataframe2) & (len_dataframe1>len_dataframe2):
    #    dataframe_fidas1=dataframe_fidas1[0:len_dataframe2]
    #elif (len_dataframe1!=len_dataframe2) & (len_dataframe2>len_dataframe1):
    #    dataframe_fidas2 = dataframe_fidas2[0:len_dataframe1]
    if name_var != '':
        dataframe_fidas1 = dataframe_fidas1[name_var]
        dataframe_fidas2 = dataframe_fidas2[name_var]
    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    #plt.scatter(sdir_mean['sdir008'], sdir_mean['sdir01'], marker='.',s=5)
    #plt.scatter(sdir_mean['sdir008'], sdir_mean['sdir02'],  marker='.',s=5)
    #plt.scatter(sdir_mean['sdir01'], sdir_mean['sdir02'],  marker='.',s=5)
    #plt.scatter(sdir_mean['sdir01'], sdir_mean['sdir03'],  marker='.',s=5)

    plt.scatter(dataframe_fidas1, dataframe_fidas2, marker='.',s=5)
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
             size=25)
    #dataframe_fidas1[0], dataframe_fidas2[-1]
    #plt.ylim(0, 360)
    #plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=32)
    plt.title('Correlation')
    plt.ylabel((label_vary + units_var),fontsize=32)
    plt.xlabel((label_varx + units_var),fontsize=32)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    #plt.tight_layout()
    fig.set_size_inches(16, 10)
    fig.savefig(path_folder + name_plot)

path_folder = '/home/bscuser/Documents/Iceland_campaign/plots_fidas/'
day_name = '13'
plot_variables(psd_fidas1_avg1min_hdf5,psd_fidas2_avg1min_hdf5,'Cn','(cm⁻3)',1, '_Fidas1_avg1min_hdf5', '_Fidas2_avg1min_hdf5',path_folder,'Cn_particles_hdf5_vs_hdf5_1min_avg_'+ day_name+'aug2021.png')
plot_variables(psd_mass_fidas1_avg1min_hdf5,psd_mass_fidas2_avg1min_hdf5,'Cn_mass','(µg/m³)',1, '_Fidas1_mass_avg1min_hdf5', '_Fidas2_mass_avg1min_hdf5',path_folder,'Cn_mass_hdf5_vs_hdf5_1min_avg_'+ day_name+'aug2021.png')

plot_variables(psd_fidas1_avg15min_hdf5,psd_fidas2_avg15min_hdf5,'Cn','(cm⁻3)',1, '_Fidas1_avg15min_hdf5', '_Fidas2_avg15min_hdf5',path_folder,'Cn_particles_hdf5_vs_hdf5_15min_avg_'+ day_name+'aug2021.png')
plot_variables(psd_mass_fidas1_avg15min_hdf5,psd_mass_fidas2_avg15min_hdf5,'Cn_mass','(µg/m³)',1, '_Fidas1_mass_avg15min_hdf5', '_Fidas2_mass_avg15min_hdf5',path_folder,'Cn_mass_hdf5_vs_hdf5_15min_avg_'+ day_name+'aug2021.png')


plot_correlation(psd_fidas1_avg1min_hdf5,psd_fidas2_avg1min_hdf5,'Cn','Cn_Fidas1_avg1min_hdf5','Cn_Fidas2_avg1min_hdf5','(cm⁻3)',path_folder,'Cn_particles_hdf5_vs_hdf5_corr_1min_avg_'+ day_name+'aug2021.png')
plot_correlation(psd_fidas1_avg15min_hdf5,psd_fidas2_avg15min_hdf5,'Cn','Cn_Fidas1_avg15min_hdf5','Cn_Fidas2_avg15min_hdf5','(cm⁻3)',path_folder,'Cn_particles_hdf5_vs_hdf5_corr_15min_avg_'+ day_name+'aug2021.png')

plot_correlation(psd_mass_fidas1_avg1min_hdf5,psd_mass_fidas2_avg1min_hdf5,'Cn_mass','Fidas1_mass_avg1min_hdf5','Fidas2_mass_avg1min_hdf5','(µg/m³)',path_folder,'Cn_mass_hdf5_vs_hdf5_corr_1min_avg_'+ day_name+'aug2021.png')
plot_correlation(psd_mass_fidas1_avg15min_hdf5,psd_mass_fidas2_avg15min_hdf5,'Cn_mass','Fidas1_mass_avg15min_hdf5','Fidas2_mass_avg15min_hdf5','(µg/m³)',path_folder,'Cn_mass_hdf5_vs_hdf5_corr_15min_avg_'+ day_name+'aug2021.png')


plot_variables(meteo_values_fidas1_hdf5,meteo_values_fidas2_hdf5,'Relative Humidity','(%)',1, '_Fidas1', '_Fidas2',path_folder,'RH_20_22_'+ day_name+'aug2021.png')
plot_variables(meteo_values_fidas1_hdf5,meteo_values_fidas2_hdf5,'Temperature','(ºC)',1, '_Fidas1', '_Fidas2',path_folder,'temp_20_22_'+ day_name+'aug2021.png')

plot_variables(PM_values_fidas1_hdf5,PM_values_fidas2_hdf5,'PM10(movavg)','(microg/m³)',1, '_Fidas1', '_Fidas2',path_folder,'PM10_20_22_'+ day_name+'aug2021.png')


#We calculate dlogd for hdf5 files
dlogd_fidas_hdf5 = [(math.log(diameters_fidas1_hdf5.diam_max[idx] * pow(10, -6)) - math.log(diameters_fidas1_hdf5.diam_min[idx]* pow(10, -6))) for idx in range(len(diameters_fidas1_hdf5))]

#We calculate mean PSD for hdf5 files
psd_fidas1_avg_dlogd_hdf5, psd_fidas1_avg_dlogd_norm_hdf5 = PSD_mean(psd_fidas1_hdf5, dlogd_fidas_hdf5, 78)
psd_mass_fidas1_avg_dlogd_hdf5, psd_mass_fidas1_avg_dlogd_norm_hdf5 = PSD_mean(psd_mass_fidas1_hdf5, dlogd_fidas_hdf5, 78)

psd_fidas2_avg_dlogd_hdf5, psd_fidas2_avg_dlogd_norm_hdf5 = PSD_mean(psd_fidas2_hdf5, dlogd_fidas_hdf5, 78)
psd_mass_fidas2_avg_dlogd_hdf5, psd_mass_fidas2_avg_dlogd_norm_hdf5 = PSD_mean(psd_mass_fidas2_hdf5, dlogd_fidas_hdf5, 78)


### PSD fidas 1 hdf5 vs fidas 2 hdf5
plot_PSD_together_upper_lower(diameters_fidas1_hdf5,diameters_fidas1_hdf5, psd_fidas1_avg_dlogd_hdf5, psd_fidas2_avg_dlogd_hdf5, psd_fidas1_avg_dlogd_norm_hdf5, psd_fidas2_avg_dlogd_norm_hdf5, psd_mass_fidas1_avg_dlogd_hdf5, psd_mass_fidas2_avg_dlogd_hdf5, psd_mass_fidas1_avg_dlogd_norm_hdf5, psd_mass_fidas2_avg_dlogd_norm_hdf5,'Fidas1_hdf5','Fidas2_hdf5', path_folder,'PSD_agrupation_fidas1_vs_fidas2_hdf5'+ day_name+'aug2021.png')





def plot_total_nb_15min1h2h(dataframe_15min, dataframe_15min_mass, dataframe_1h,dataframe_1h_mass,dataframe_2h, dataframe_2h_mass,diameters,lab_15min,lab_1h,lab_2h,title, x,yaxis_log,rel_conc, path_folder, name_png):
    """This function allows to create a plot of the PSD during a time series"""
    # dataframe_15min, dataframe_1h and dataframe_2h must contain a column called "Cn" which is the total amount of particles (cm⁻3) in the whole range
    # dataframe_15min_mass, dataframe_1h_mass and dataframe_2h_mass must contain a column called "Cn_mass" which is the total amount of mass (microgr/m3) in the whole range
    # lab_15min, lab_1h, lab_2h : labels of the lines plotted in the figures
    # Title of the whole plot: example -> Fidas1 or Fidas2
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    # diameters dataframe with at least one column called "diam_mean"
    # yaxis_log == True or ==False
    # rel_conc == True or ==False
    hours, dateFmt, xlocator = type_plot(x)

    #yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
    #rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes


    last_col=dataframe_15min.shape[1]-2

    fig, axs = plt.subplots(nrows=3, ncols=2, sharex='col', sharey=False,gridspec_kw={'hspace': 0.2, 'wspace':0.3})
    #Subplot total number particles
    ax1=axs[0,0]
    ax1.plot(dataframe_15min.index,
             dataframe_15min['Cn'], label=lab_15min,color='black', marker=".")
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.set_ylabel(' Number conc. 0.1-27 (cm⁻³)',fontsize=18)
    ax1.set_yscale('log')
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
        cbar.set_label('% Number conc. 0.4-40µm (% cm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('Number conc. 0.4-40µm (cm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    ax2.set_ylabel('$d_P (µm)$',fontsize=18)
    leg1=ax1.legend(frameon=False,fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    #ax2.add_artist(leg1)
    #leg1.remove()
    ax1.set_xlim(dataframe_15min.index[0], dataframe_15min.index[len(dataframe_15min.index)-1])
    ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker


    #Subplot mass concent 15min
    ax3=axs[0,1]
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
    ax_cbar1 = fig.add_axes([p2[0], 0.884, p2[2] - p2[0], 0.015])
    cbar=plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out',length=2,pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% Mass conc. 0.4-40µm (% μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('Mass conc. 0.4-40µm (μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    ax4.set_ylabel('$d_P (µm)$',fontsize=18)
    leg1=ax3.legend(frameon=False,fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax3.set_xlim(dataframe_15min_mass.index[0], dataframe_15min_mass.index[len(dataframe_15min_mass.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

    ax5=axs[1,0]
    ax5.plot(dataframe_1h.index,
             dataframe_1h['Cn'], label=lab_1h,color='black', marker=".")
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax5.set_ylabel(' Number conc. 0.1-27 (cm⁻³)',fontsize=18)
    ax5.set_yscale('log')
    #ax1.set_ylim(bottom=0, top = 1200)
    ax5.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax5.grid(b=True, which='major', color='k', linestyle='-')
    ax5.grid(b=True, which='minor', color='grey', linestyle='--')
    #ax1.yaxis.set_minor_locator(AutoMinorLocator())

    ax6 = ax5.twinx()
    CS = ax6.contourf(dataframe_1h.index, diameters.diam_mean, np.transpose(dataframe_1h.iloc[:, 0:last_col]),
                      cmap='jet', alpha=0.5)
    if yaxis_log == True:
        ax6.set_yscale('log')
    p2 = ax6.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.611, p2[2] - p2[0], 0.015])
    cbar=plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out',length=2,pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% Number conc. 0.4-40µm (% cm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('Number conc. 0.4-40µm (cm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    ax6.set_ylabel('$d_P (µm)$',fontsize=18)
    leg1=ax5.legend(frameon=False,fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax6.set_xlim(dataframe_1h.index[0], dataframe_1h.index[len(dataframe_1h.index)-1])
    ax6.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax6.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax6.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

    ax7=axs[1,1]
    ax7.plot(dataframe_1h_mass.index,
             dataframe_1h_mass['Cn_mass'], label=lab_1h,color='black', marker=".")
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax7.set_ylabel(' Mass conc. 0.1-27 (μgm⁻³)',fontsize=18)
    ax7.set_yscale('log')
    #ax1.set_ylim(bottom=0, top = 1200)
    ax7.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax7.grid(b=True, which='major', color='k', linestyle='-')
    ax7.grid(b=True, which='minor', color='grey', linestyle='--')
    #ax1.yaxis.set_minor_locator(AutoMinorLocator())

    ax8 = ax7.twinx()
    CS = ax8.contourf(dataframe_1h_mass.index, diameters.diam_mean, np.transpose(dataframe_1h_mass.iloc[:, 0:last_col]),
                      cmap='jet', alpha=0.5)
    if yaxis_log == True:
        ax8.set_yscale('log')
    p2 = ax8.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.611, p2[2] - p2[0], 0.015])
    cbar=plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out',length=2,pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% Mass conc. 0.4-40µm (% μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('Mass conc. 0.4-40µm (μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    ax8.set_ylabel('$d_P (µm)$',fontsize=18)
    leg1=ax7.legend(frameon=False,fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax7.set_xlim(dataframe_1h_mass.index[0], dataframe_1h_mass.index[len(dataframe_1h_mass.index)-1])
    ax7.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax7.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax7.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

    ax9=axs[2,0]
    ax9.plot(dataframe_2h.index,
             dataframe_2h['Cn'], label=lab_2h,color='black', marker=".")
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax9.set_ylabel(' Number conc. 0.1-27 (cm⁻³)',fontsize=18)
    ax9.set_yscale('log')
    #ax1.set_ylim(bottom=0, top = 1200)
    ax9.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax9.grid(b=True, which='major', color='k', linestyle='-')
    ax9.grid(b=True, which='minor', color='grey', linestyle='--')
    #ax1.yaxis.set_minor_locator(AutoMinorLocator())

    ax10 = ax9.twinx()
    CS = ax10.contourf(dataframe_2h.index, diameters.diam_mean, np.transpose(dataframe_2h.iloc[:, 0:last_col]),
                      cmap='jet', alpha=0.5)
    if yaxis_log == True:
        ax10.set_yscale('log')
    p2 = ax9.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.34, p2[2] - p2[0], 0.015])
    cbar=plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out',length=2,pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% Number conc. 0.4-40µm (% cm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('Number conc. 0.4-40µm (cm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    ax10.set_ylabel('$d_P (µm)$',fontsize=18)
    leg1=ax9.legend(frameon=False,fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax9.set_xlim(dataframe_2h.index[0], dataframe_2h.index[len(dataframe_2h.index)-1])
    ax9.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax9.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax9.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    ax9.tick_params(axis='x',rotation=30)

    ax11=axs[2,1]
    ax11.plot(dataframe_2h_mass.index,
             dataframe_2h_mass['Cn_mass'], label=lab_2h,color='black', marker=".")
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax11.set_ylabel(' Mass conc. 0.1-27 (μgm⁻³)',fontsize=18)
    ax11.set_yscale('log')
    #ax1.set_ylim(bottom=0, top = 1200)
    ax11.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax11.grid(b=True, which='major', color='k', linestyle='-')
    ax11.grid(b=True, which='minor', color='grey', linestyle='--')
    #ax1.yaxis.set_minor_locator(AutoMinorLocator())

    ax12 = ax11.twinx()
    CS = ax12.contourf(dataframe_2h_mass.index, diameters.diam_mean, np.transpose(dataframe_2h_mass.iloc[:, 0:last_col]),
                      cmap='jet', alpha=0.5)
    if yaxis_log == True:
        ax12.set_yscale('log')
    p2 = ax11.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.34, p2[2] - p2[0], 0.015])
    cbar=plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out',length=2,pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% Mass conc. 0.4-40µm (% μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('Mass conc. 0.4-40µm (μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    ax12.set_ylabel('$d_P (µm)$',fontsize=18)
    leg1=ax11.legend(frameon=False,fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax11.set_xlim(dataframe_2h_mass.index[0], dataframe_2h_mass.index[len(dataframe_2h_mass.index)-1])
    ax11.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax11.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax11.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    ax11.tick_params(axis='x',rotation=30)
    fig.set_size_inches(20, 10)
    fig.text(0.08, 0.5, ' Number conc. 0.4-40µm (cm⁻³)',fontsize=18,va='center', rotation='vertical',weight='bold')
    fig.text(0.52, 0.5, ' Mass conc. 0.4-40µm (μgm⁻³)',fontsize=18, va='center', rotation='vertical',weight='bold')
    fig.suptitle(title,fontsize=30, weight='bold')
    fig.savefig(path_folder + name_png)



plot_total_nb_15min1h2h(psd_fidas1_avg15min_hdf5, psd_mass_fidas1_avg15min_hdf5, psd_fidas1_avg1h_hdf5, psd_mass_fidas1_avg1h_hdf5, psd_fidas1_avg2h_hdf5,psd_mass_fidas1_avg2h_hdf5, diameters_fidas1_hdf5, '15min_avg', '1h_avg', '2h_avg', 'Fidas1', 1, True, False,path_folder, 'time_series_15min_1h_2h'+ day_name)

#PM10 avg15min
PM10_manual=psd_mass_fidas1_avg15min_hdf5.iloc[:, 0:44].sum(axis=1)


psd_mass_fidas1_avg15min_mov_hdf5['sec']=psd_mass_fidas1_avg15min_mov_hdf5.index.second
PM10_manual_moving_avg=psd_mass_fidas1_avg15min_mov_hdf5.iloc[:, 0:44].sum(axis=1)