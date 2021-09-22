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
from read_promo_files_extracted_from_PDAnalyze import read_psd_promo_files_extracted, read_PM_promo_files_extracted
rang = 1   # rang==1 means range 0.4-40 microns /// rang==0 means range 0.1-18 microns
path_dia_fidas1_hdf5 = '/ntfs/c/Documents and Settings/bscuser/Desktop/iceland_campaign/fidas1_upper/20210810/100821_F1_UP.h5'

#path_dia_fidas2_hdf5 = '/home/Earth/cgonzal6/Documents/Cristina/tests_fidas/post19nov2020/fidas2/hdf5/220421_F2_DOWN.h5'
#path_dia_welas_hdf5 = '/home/Earth/cgonzal6/Documents/Cristina/tests_fidas/post19nov2020/promo/hdf5/220421_PROMO.h5'

path_fidas1_promo = '/ntfs/c/Documents and Settings/bscuser/Desktop/iceland_campaign/fidas1_upper/20210810/DATA_auto_10075_2021_08_10_exported.txt'
#path_fidas2_promo = '/home/Earth/cgonzal6/Documents/Cristina/tests_fidas/Data_exported_PDAnalyze/DATA_auto_10076_2020_04_22_fidas2_exported.xlsx'
path_welas_promo = '/ntfs/c/Documents and Settings/bscuser/Desktop/iceland_campaign/welas1/20210810/DATA_auto_7214_2021_08_10_exported.xlsx.xls'

#path_fidas1_promo_PM_classic = '/home/Earth/cgonzal6/Documents/Cristina/tests_fidas/Data_exported_PDAnalyze/DATA_auto_10075_2021_02_06_fidas1_PM_classic_exported.xlsx'
path_fidas1_promo_PM_ambient = '/ntfs/c/Documents and Settings/bscuser/Desktop/iceland_campaign/fidas1_upper/20210810/DATA_auto_10075_2021_08_10_PM_values_ambient_exported.txt'
#path_fidas2_promo_PM_classic = '/home/Earth/cgonzal6/Documents/Cristina/tests_fidas/Data_exported_PDAnalyze/DATA_auto_10076_2021_02_06_fidas2_PM_classic_exported.xlsx'
#path_fidas2_promo_PM_ambient = '/home/Earth/cgonzal6/Documents/Cristina/tests_fidas/Data_exported_PDAnalyze/DATA_auto_10076_2020_01_30_fidas2_PM_ambient_exported.xlsx'

#path_welas_promo_PM_ambient = '/ntfs/c/Documents and Settings/bscuser/Desktop/iceland_campaign/welas1/20210810/DATA_auto_7214_2021_08_10_exported.data.txt'

path_folder = 'home/bscuser/Documents/Iceland_campaign/plots_fidas/'
day_name = '10'


fidas1_promo, diameters_fidas1_promo=read_psd_promo_files_extracted(path_fidas1_promo,'fidas',1)

fidas1_promo=fidas1_promo['2021-08-10 10:51:29':'2021-08-10 23:59:00']

welas1_promo, diameters_welas1_promo=read_psd_promo_files_extracted(path_welas_promo,'welas',1)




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
    ax1.set_ylabel('dN/dlogd (m⁻³)', fontsize=20)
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



def plot_PSD_together_promo_vs_hdf5(diameters_promo, diameters_hdf5, psd_upper_above_threshold_avg_dlogd, psd_lower_above_threshold_avg_dlogd,psd_upper_above_threshold_avg_dlogd_norm, psd_lower_above_threshold_avg_dlogd_norm,psd_upper_mass_above_threshold_avg_dlogd, psd_lower_mass_above_threshold_avg_dlogd,psd_upper_mass_above_threshold_avg_dlogd_norm, psd_lower_mass_above_threshold_avg_dlogd_norm,label_dat1,label_dat2, path_folder, name):

    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,gridspec_kw={'hspace': 0.07})

    # Subplot particles
    ax1.plot(diameters_promo.diam_mean,psd_upper_above_threshold_avg_dlogd, '.-', markersize=4, label= label_dat1, color='red')
    #ax1.plot(diameters.diam_mean,psd_upper_above_threshold_median_dlogd, '.-', markersize=4, label='Median upper fidas', color='green')
    #ax1.plot(diameters.diam_mean,psd_upper_above_threshold_p10_dlogd, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    #ax1.plot(diameters.diam_mean,psd_upper_above_threshold_p90_dlogd, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    ax1.plot(diameters_hdf5.diam_mean, psd_lower_above_threshold_avg_dlogd, '*--', markersize=4, label=label_dat2,color='darkred')
    #ax1.plot(diameters.diam_mean, psd_lower_above_threshold_median_dlogd, '*--', markersize=4,label='Median lower fidas', color='darkgreen')
    #ax1.plot(diameters.diam_mean, psd_lower_above_threshold_p10_dlogd, '*--', markersize=4,label='Percentile 10 lower fidas', color='darkblue')
    #ax1.plot(diameters.diam_mean, psd_lower_above_threshold_p90_dlogd, '*--', markersize=4,label='Percentile 90 lower fidas', color='violet')

    #plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax1.set_ylabel('dN/dlogd (m⁻³)', fontsize=20)
    #ax1.set_ylim(bottom=1* pow(10, 3), top=4* pow(10, 8))
    #ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=16)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')

    # Subplot particles
    ax2.plot(diameters_promo.diam_mean,psd_upper_above_threshold_avg_dlogd_norm, '.-', markersize=4, label= label_dat1, color='red')
    #ax2.plot(diameters.diam_mean,psd_upper_above_threshold_median_dlogd_norm, '.-', markersize=4, label='Median upper fidas', color='green')
    #ax2.plot(diameters.diam_mean,psd_upper_above_threshold_p10_dlogd_norm, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    #ax2.plot(diameters.diam_mean,psd_upper_above_threshold_p90_dlogd_norm, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    ax2.plot(diameters_hdf5.diam_mean, psd_lower_above_threshold_avg_dlogd_norm, '*--', markersize=4, label=label_dat2,color='darkred')
    #ax2.plot(diameters.diam_mean, psd_lower_above_threshold_median_dlogd_norm, '*--', markersize=4,label='Median lower fidas', color='darkgreen')
    #ax2.plot(diameters.diam_mean, psd_lower_above_threshold_p10_dlogd_norm, '*--', markersize=4,label='Percentile 10 lower fidas', color='darkblue')
    #ax2.plot(diameters.diam_mean, psd_lower_above_threshold_p90_dlogd_norm, '*--', markersize=4,label='Percentile 90 lower fidas', color='violet')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax2.set_ylabel('Norm. dN/dlogd', fontsize=20)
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
    ax3.plot(diameters_promo.diam_mean,psd_upper_mass_above_threshold_avg_dlogd, '.-', markersize=4, label= label_dat1, color='red')
    #ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_median_dlogd, '.-', markersize=4, label='Median upper fidas', color='green')
    #ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_p10_dlogd, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    #ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_p90_dlogd, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    ax3.plot(diameters_hdf5.diam_mean, psd_lower_mass_above_threshold_avg_dlogd, '*--', markersize=4, label=label_dat2,color='darkred')
    #ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_median_dlogd, '*--', markersize=4,label='Median lower fidas', color='darkgreen')
    #ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p10_dlogd, '*--', markersize=4,label='Percentile 10 lower fidas', color='darkblue')
    #ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p90_dlogd, '*--', markersize=4,label='Percentile 90 lower fidas', color='violet')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    #ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax3.set_ylabel('dM/dlogd (μgm⁻³)', fontsize=20)
    #ax3.set_ylim(bottom=1* pow(10, -2), top=50* pow(10, 3))
    # ax1.set_ylim(bottom=0, top = 13)
    ax3.set_xlabel('Mean diameter (µm)', fontsize=20)
    plt.rc('ytick', labelsize=16)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.xaxis.set_minor_locator(AutoMinorLocator())
    ax3.set_xscale('log')
    ax3.set_yscale('log')
    ax3.tick_params(axis='x', labelsize=16)

    # Subplot mass
    ax4.plot(diameters_promo.diam_mean, psd_upper_mass_above_threshold_avg_dlogd_norm, '.-', markersize=4,
             label=label_dat1, color='red')
    #ax4.plot(diameters.diam_mean, psd_upper_mass_above_threshold_median_dlogd_norm, '.-', markersize=4,
    #         label='Median fidas 1', color='green')
    #ax4.plot(diameters.diam_mean, psd_upper_mass_above_threshold_p10_dlogd_norm, '.-', markersize=4,
    #         label='Percentile 10 fidas 1', color='blue')
    #ax4.plot(diameters.diam_mean, psd_upper_mass_above_threshold_p90_dlogd_norm, '.-', markersize=4,
    #         label='Percentile 90 fidas 1', color='purple')

    ax4.plot(diameters_hdf5.diam_mean, psd_lower_mass_above_threshold_avg_dlogd_norm, '*--', markersize=4, label=label_dat2, color='darkred')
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
    plt.rc('ytick', labelsize=16)
    ax4.grid(b=True, which='major', color='k', linestyle='-')
    ax4.grid(b=True, which='minor', color='grey', linestyle='--')
    ax4.yaxis.set_minor_locator(AutoMinorLocator())
    ax4.set_xscale('log')
    ax4.set_yscale('log')
    ax4.tick_params(axis='x', labelsize=16)
    fig2.set_size_inches(16, 10)
    fig2.savefig(path_folder + name)





def plot_PSD_psd_avg_dlogd_upper_lower(diameters, psd_upper_above_threshold_avg_dlogd, psd_lower_above_threshold_avg_dlogd,path_folder,name):

    fig2, (ax1) = plt.subplots(nrows=1, ncols=1, sharex=True, sharey=False,gridspec_kw={'hspace': 0.07})

    # Subplot particles
    ax1.plot(diameters.diam_mean[0:len(psd_fidas1_avg_dlogd_ajusted)],psd_upper_above_threshold_avg_dlogd, '.-', markersize=4, label= 'Mean fidas 1', color='red')
    #ax1.plot(diameters.diam_mean,psd_upper_above_threshold_median_dlogd, '.-', markersize=4, label='Median upper fidas', color='green')
    #ax1.plot(diameters.diam_mean,psd_upper_above_threshold_p10_dlogd, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    #ax1.plot(diameters.diam_mean,psd_upper_above_threshold_p90_dlogd, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    ax1.plot(diameters.diam_mean[0:len(psd_fidas1_avg_dlogd_ajusted)], psd_lower_above_threshold_avg_dlogd, '*--', markersize=4, label='Mean fidas 2',color='darkred')
    #ax1.plot(diameters.diam_mean, psd_lower_above_threshold_median_dlogd, '*--', markersize=4,label='Median lower fidas', color='darkgreen')
    #ax1.plot(diameters.diam_mean, psd_lower_above_threshold_p10_dlogd, '*--', markersize=4,label='Percentile 10 lower fidas', color='darkblue')
    #ax1.plot(diameters.diam_mean, psd_lower_above_threshold_p90_dlogd, '*--', markersize=4,label='Percentile 90 lower fidas', color='violet')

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
    ax1.legend(framealpha=1, frameon=True, fontsize=13, markerscale=2, loc='best')
    ax1.set_xlabel('Mean diameter (µm)', fontsize=18)
    plt.rc('ytick', labelsize=16)
    ax1.tick_params(axis='x', labelsize=16)
    fig2.set_size_inches(16, 10)
    fig2.savefig(path_folder + name)

################### HDF5 FILES ##############################
### Fidas 1 data HDF5
status_and_op_values_fidas1_hdf5, meteo_values_fidas1_hdf5, psd_fidas1_hdf5, PM_values_fidas1_hdf5, diameters_fidas1_hdf5 = read_hdf5_fidas(path_dia_fidas1_hdf5)

#diameters_fidas1.to_excel('/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/data_processing_documentation/diameters_fidas_range1.xlsx', na_rep="nan")

### Fidas 2 data HDF5
status_and_op_values_fidas2_hdf5, meteo_values_fidas2_hdf5, psd_fidas2_hdf5, PM_values_fidas2_hdf5, diameters_fidas2_hdf5 = read_hdf5_fidas(path_dia_fidas2_hdf5)

### welas data HDF5
TCP_values_promo_hdf5, psd_welas_hdf5, diameters_welas_hdf5 = read_hdf5_promo(path_dia_welas_hdf5)

#We convert PSD to mass
### Fidas 1 data HDF5 (1 value every second)
psd_mass_fidas1_hdf5 = PSD_in_mass(psd_fidas1_hdf5, diameters_fidas1_hdf5, 78)
### Fidas 2 data HDF5 (1 value every second)
psd_mass_fidas2_hdf5 = PSD_in_mass(psd_fidas2_hdf5, diameters_fidas2_hdf5, 78)
### PROMO data HDF5 (1 value every second)
psd_mass_welas_hdf5 = PSD_in_mass(psd_welas_hdf5, diameters_welas_hdf5, 66)

#We calculate dlogd for hdf5 files
dlogd_fidas_hdf5 = [(math.log(diameters_fidas1_hdf5.diam_max[idx] * pow(10, -6)) - math.log(diameters_fidas1_hdf5.diam_min[idx]* pow(10, -6))) for idx in range(len(diameters_fidas1_hdf5))]
dlogd_welas_hdf5 = [(math.log(diameters_welas_hdf5.diam_max[idx] * pow(10, -6)) - math.log(diameters_welas_hdf5.diam_min[idx]* pow(10, -6))) for idx in range(len(diameters_welas_hdf5))]


#We calculate mean PSD for hdf5 files
psd_fidas1_avg_dlogd_hdf5, psd_fidas1_avg_dlogd_norm_hdf5 = PSD_mean(psd_fidas1_hdf5, dlogd_fidas_hdf5, 78)
psd_mass_fidas1_avg_dlogd_hdf5, psd_mass_fidas1_avg_dlogd_norm_hdf5 = PSD_mean(psd_mass_fidas1_hdf5, dlogd_fidas_hdf5, 78)

psd_fidas2_avg_dlogd_hdf5, psd_fidas2_avg_dlogd_norm_hdf5 = PSD_mean(psd_fidas2_hdf5, dlogd_fidas_hdf5, 78)
psd_mass_fidas2_avg_dlogd_hdf5, psd_mass_fidas2_avg_dlogd_norm_hdf5 = PSD_mean(psd_mass_fidas2_hdf5, dlogd_fidas_hdf5, 78)

psd_welas_avg_dlogd_hdf5, psd_welas_avg_dlogd_norm_hdf5 = PSD_mean(psd_welas_hdf5, dlogd_welas_hdf5, 57)
psd_mass_welas_avg_dlogd_hdf5, psd_mass_welas_avg_dlogd_norm_hdf5 = PSD_mean(psd_mass_welas_hdf5, dlogd_welas_hdf5, 57)

################### OPEN .PROMO FILES ##############################
#### These .promo files have been exported with PDAnalyze
###FIDAS 1_ promo data (1 value every 1min, mean 60s)
# First I extract the intervals of the size distribution from .promo file
def extract_diameters_promo_files(path, instrument, rang):
    #instrument= fidas or instrument=welas
    #For fidas there are two ranges, for welas only one
    fidas1_promo = pd.read_excel(path, header=0, skiprows=[1, 2, 3], parse_dates=[['date (begin of interval)', 'time (begin of interval)']])
    if instrument == 'fidas':
        if rang == 1:
            diameters = fidas1_promo.iloc[0:3, 5:74] #Range 0.4-40
        elif rang == 0:
            diameters = fidas1_promo.iloc[0:3, 5:83] #Range 0.1-18

    elif instrument == 'welas':
        diameters = fidas1_promo.iloc[0:3, 5:64]

    n = diameters.shape[1]
    del fidas1_promo
    diameters.index = ['diam_min', 'diam_mean', 'diam_max']
    diameters.columns = [('Int_' + str(i)) for i in range(n)]
    diameters_fidas1_promo = diameters.T

    return diameters_fidas1_promo


diameters_fidas1_promo = extract_diameters_promo_files(path_fidas1_promo,'fidas', rang)
diameters_welas_promo = extract_diameters_promo_files(path_welas_promo,'welas', '')

def read_promo_files_extracted(path,diameters,instrument,rang):
    #instrument= fidas or instrument=welas
    #For fidas there are two ranges, for welas only one
    if instrument == 'fidas':
        #range=0 means 0.1-18 microns
        #range=1 means 0.4-40 microns
        if rang == 1:  #range 0.4 to 40 microns
            fidas1_promo = pd.read_excel(path,
                                      header=0, skiprows=[1, 2, 3, 4, 5, 6, 7],
                                      parse_dates=[['date (begin of interval)', 'time (begin of interval)']])

            fidas1_promo.rename(columns={'date (begin of interval)_time (begin of interval)': 'Date'},
                             inplace=True)  # change the name of the columns
            cols_1=list(range(1,5))
            cols_2=list(range(74,149))
            cols_drop=cols_1+cols_2
            fidas1_promo.drop(fidas1_promo.iloc[:, cols_drop], axis=1, inplace=True)  # Delete last columns containing accumulated sum of psd
            fidas1_promo.set_index('Date', inplace=True)  # set column 'date' to index
            fidas1_promo.columns.values[0:69] = list(diameters.index)
            fidas1_promo = fidas1_promo[:-1] #Delete last row of the daily file whose timestamp is 11:59:00PM
            fidas1_promo = fidas1_promo[1:] #Delete first row of the daily file whose timestamp is 12:00:00PM
        if rang == 0:  #range 0.1 to 18 microns
            fidas1_promo = pd.read_excel(path,
                                      header=0, skiprows=[1, 2, 3, 4, 5, 6, 7],
                                      parse_dates=[['date (begin of interval)', 'time (begin of interval)']])

            fidas1_promo.rename(columns={'date (begin of interval)_time (begin of interval)': 'Date'},
                             inplace=True)  # change the name of the columns
            fidas1_promo = fidas1_promo.drop(fidas1_promo.columns[1:5], axis=1)  # Delete the 3rd and 4th columns
            fidas1_promo = fidas1_promo.drop(fidas1_promo.columns[79:162],
                                       axis=1)  # Delete last columns containing accumulated sum of psd
            fidas1_promo.set_index('Date', inplace=True)  # set column 'date' to index
            fidas1_promo.columns.values[0:78] = list(diameters.index)
            fidas1_promo = fidas1_promo.iloc[:, :-1]
            fidas1_promo = fidas1_promo[:-1] #Delete last row of the daily file whose timestamp is 11:59:00PM
            fidas1_promo = fidas1_promo[1:] #Delete first row of the daily file whose timestamp is 12:00:00PM
            #aux_date = pd.to_datetime(fidas1_promo.index, format='%Y-%m-%d %H:%M:%S').strftime('%Y-%d-%m %H:%M:%S')
            #fidas1_promo.index = pd.to_datetime(aux_date)
    elif instrument == 'welas':

        fidas1_promo = pd.read_excel(path,
                                     header=0, skiprows=[1, 2, 3, 4, 5, 6, 7],
                                     parse_dates=[['date (begin of interval)', 'time (begin of interval)']])
        fidas1_promo.rename(columns={'date (begin of interval)_time (begin of interval)': 'Date'},
                            inplace=True)  # change the name of the columns
        fidas1_promo = fidas1_promo.drop(fidas1_promo.columns[1:5], axis=1)  # Delete the 3rd and 4th columns
        fidas1_promo = fidas1_promo.drop(fidas1_promo.columns[60:151],
                                         axis=1)  # Delete last columns containing accumulated sum of psd
        fidas1_promo.set_index('Date', inplace=True)  # set column 'date' to index
        fidas1_promo.columns.values[0:59] = list(diameters.index)
        fidas1_promo = fidas1_promo[:-1]  # Delete last row of the daily file whose timestamp is 11:59:00PM
        fidas1_promo = fidas1_promo[1:]  # Delete first row of the daily file whose timestamp is 12:00:00PM

    return fidas1_promo


def read_promo_files_PM_extracted(path,instrument, PM_type):
    #instrument= fidas or instrument=welas
    #For fidas there are two ranges, for welas only one
    if instrument == 'fidas':
        fidas1_promo = pd.read_excel(path, header=0, skiprows=[0, 1, 2, 3], parse_dates=[['date end', 'time end']])
        fidas1_promo.rename(columns={'date end_time end': 'Date'},inplace=True)  # change the name of the columns
        cols_drop=list(range(1,4))
        fidas1_promo.drop(fidas1_promo.iloc[:, cols_drop], axis=1, inplace=True)  # Delete first three columns
        fidas1_promo = fidas1_promo[:-6] #Delete last row of the daily file whose timestamp is 11:59:00PM
        fidas1_promo.Date = fidas1_promo.Date.map(lambda x: x.replace('00:00:00', ''))
        fidas1_promo.Date = fidas1_promo.Date.apply(lambda x: datetime.strptime(x, '%Y-%m-%d %H:%M:%S'))
        fidas1_promo.set_index('Date', inplace=True)  # set column 'date' to index
        if PM_type == 'ambient':
            fidas1_promo.columns = ['PM1_ambient','PM2.5_ambient','PM4_ambient','PM10_ambient']
        if PM_type == 'classic':
            fidas1_promo.columns = ['PM1_classic','PM2.5_classic','PM4_classic','PM10_classic']

    if instrument == 'welas':
        fidas1_promo = pd.read_excel(path, header=0, skiprows=[0, 1, 2, 3], parse_dates=[['date end', 'time end']])
        fidas1_promo.rename(columns={'date end_time end': 'Date'},inplace=True)  # change the name of the columns
        cols_drop=list(range(1,4))
        fidas1_promo.drop(fidas1_promo.iloc[:, cols_drop], axis=1, inplace=True)  # Delete first three columns
        fidas1_promo = fidas1_promo[:-6] #Delete last row of the daily file whose timestamp is 11:59:00PM
        fidas1_promo.Date = fidas1_promo.Date.map(lambda x: x.replace('00:00:00', ''))
        fidas1_promo.Date = fidas1_promo.Date.apply(lambda x: datetime.strptime(x, '%Y-%m-%d %H:%M:%S'))
        fidas1_promo.set_index('Date', inplace=True)  # set column 'date' to index
        if PM_type == 'ambient':
            fidas1_promo.columns = ['PM1_ambient','PM2.5_ambient','PM4_ambient','PM10_ambient']
        if PM_type == 'classic':
            fidas1_promo.columns = ['PM1_classic','PM2.5_classic','PM4_classic','PM10_classic']

    return fidas1_promo

psd_fidas1_promo = read_promo_files_extracted(path_fidas1_promo,diameters_fidas1_promo,'fidas',rang)
nb_int_fidas = psd_fidas1_promo.shape[1]
psd_fidas1_promo['Cn'] = psd_fidas1_promo.iloc[:, 0:nb_int_fidas].sum(axis=1)


psd_fidas2_promo = read_promo_files_extracted(path_fidas2_promo,diameters_fidas1_promo,'fidas',rang)
psd_fidas2_promo['Cn'] = psd_fidas2_promo.iloc[:, 0:nb_int_fidas].sum(axis=1)


psd_welas_promo = read_promo_files_extracted(path_welas_promo,diameters_welas_promo,'welas','')
nb_int_welas = psd_welas_promo.shape[1]
psd_welas_promo['Cn'] = psd_welas_promo.iloc[:, 0:nb_int_welas].sum(axis=1)


PM_values_fidas1_promo_ambient =read_promo_files_PM_extracted(path_fidas1_promo_PM_ambient,'fidas', 'ambient')
PM_values_fidas1_promo_classic =read_promo_files_PM_extracted(path_fidas1_promo_PM_classic,'fidas', 'classic')
PM_values_fidas2_promo_ambient =read_promo_files_PM_extracted(path_fidas2_promo_PM_ambient,'fidas', 'ambient')
PM_values_fidas2_promo_classic =read_promo_files_PM_extracted(path_fidas2_promo_PM_classic,'fidas', 'classic')

PM_values_welas_promo_ambient =read_promo_files_PM_extracted(path_welas_promo_PM_ambient,'welas', 'ambient')

#We convert PSD to mass

psd_mass_fidas1_promo = PSD_in_mass(psd_fidas1_promo, diameters_fidas1_promo, nb_int_fidas)
psd_mass_fidas2_promo = PSD_in_mass(psd_fidas2_promo, diameters_fidas1_promo, nb_int_fidas)
psd_mass_welas_promo = PSD_in_mass(psd_welas_promo, diameters_welas_promo, nb_int_welas)

#We calculate dlogd for promo files
dlogd_fidas_promo = [(math.log(diameters_fidas1_promo.diam_max[idx] * pow(10, -6)) - math.log(diameters_fidas1_promo.diam_min[idx] * pow(10, -6))) for idx in range(len(diameters_fidas1_promo))]
dlogd_welas_promo = [(math.log(diameters_welas_promo.diam_max[idx] * pow(10, -6)) - math.log(diameters_welas_promo.diam_min[idx] * pow(10, -6))) for idx in range(len(diameters_welas_promo))]


#We calculate mean PSD for promo files
psd_fidas1_avg_dlogd_promo, psd_fidas1_avg_dlogd_norm_promo = PSD_mean(psd_fidas1_promo, dlogd_fidas_promo, nb_int_fidas)
psd_mass_fidas1_avg_dlogd_promo, psd_mass_fidas1_avg_dlogd_norm_promo = PSD_mean(psd_mass_fidas1_promo, dlogd_fidas_promo, nb_int_fidas)

psd_fidas2_avg_dlogd_promo, psd_fidas2_avg_dlogd_norm_promo = PSD_mean(psd_fidas2_promo, dlogd_fidas_promo, nb_int_fidas)
psd_mass_fidas2_avg_dlogd_promo, psd_mass_fidas2_avg_dlogd_norm_promo = PSD_mean(psd_mass_fidas2_promo, dlogd_fidas_promo, nb_int_fidas)

psd_welas_avg_dlogd_promo, psd_welas_avg_dlogd_norm_promo = PSD_mean(psd_welas_promo, dlogd_welas_promo, nb_int_welas)
psd_mass_welas_avg_dlogd_promo, psd_mass_welas_avg_dlogd_norm_promo = PSD_mean(psd_mass_welas_promo, dlogd_welas_promo, nb_int_welas)




#######################       AVERAGES TO COMPARE HDF5 AND PROMO FILES        ##############################
psd_fidas1_avg1min_hdf5 = psd_fidas1_hdf5.resample('60s', label='left', base=28).mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
psd_fidas1_avg1min_hdf5 = psd_fidas1_avg1min_hdf5.iloc[1:-1,:] #We remove first and last value to agree with .promo file

psd_mass_fidas1_avg1min_hdf5 = psd_mass_fidas1_hdf5.resample('60s', label='left', base=18).mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
psd_mass_fidas1_avg1min_hdf5 = psd_mass_fidas1_avg1min_hdf5.iloc[1:-1,:] #We remove first and last value to agree with .promo file


psd_fidas2_avg1min_hdf5 = psd_fidas2_hdf5.resample('60s', label='left', base=23).mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
psd_fidas2_avg1min_hdf5 = psd_fidas2_avg1min_hdf5.iloc[1:-1,:] #We remove first and last value to agree with .promo file

psd_mass_fidas2_avg1min_hdf5 = psd_mass_fidas2_hdf5.resample('60s', label='left', base=23).mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
psd_mass_fidas2_avg1min_hdf5 = psd_mass_fidas2_avg1min_hdf5.iloc[1:-1,:] #We remove first and last value to agree with .promo file


psd_welas_avg1min_hdf5 = psd_welas_hdf5.resample('60s', label='left', base=6).mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
psd_welas_avg1min_hdf5 = psd_welas_avg1min_hdf5.iloc[1:-1,:] #We remove first and last value to agree with .promo file

psd_mass_welas_avg1min_hdf5 = psd_mass_welas_hdf5.resample('60s', label='left', base=6).mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
psd_mass_welas_avg1min_hdf5 = psd_mass_welas_avg1min_hdf5.iloc[1:-1,:] #We remove first and last value to agree with .promo file

PM_values_fidas1_avg1min_hdf5 = PM_values_fidas1_hdf5.resample('60s', label='right', base=19).mean()  #TAKE CARE!!! In this case label='right' because for PM values timestamp is the end time
PM_values_fidas2_avg1min_hdf5 = PM_values_fidas2_hdf5.resample('60s', label='right', base=23).mean()  #TAKE CARE!!! In this case label='right' because for PM values timestamp is the end time

PM_values_fidas1_avg5min_promo = PM_values_fidas1_promo_ambient.resample('300s', label='right', base=19).mean()  #TAKE CARE!!! In this case label='right' because for PM values timestamp is the end time
PM_values_fidas2_avg5min_promo = PM_values_fidas2_promo_ambient.resample('300s', label='right', base=23).mean()  #TAKE CARE!!! In this case label='right' because for PM values timestamp is the end time


PM_values_fidas1_promo_ambient.PM1_ambient = pd.to_numeric(PM_values_fidas1_promo_ambient.PM1_ambient)
PM_values_fidas1_promo_ambient['PM2.5_ambient'] = pd.to_numeric(PM_values_fidas1_promo_ambient['PM2.5_ambient'])
PM_values_fidas1_promo_ambient['PM4_ambient'] = pd.to_numeric(PM_values_fidas1_promo_ambient['PM4_ambient'])
PM_values_fidas1_promo_ambient['PM10_ambient'] = pd.to_numeric(PM_values_fidas1_promo_ambient['PM10_ambient'])


def plot_PM_values(dataframe1,dataframe2,dataframe3,name_var1,name_var2,name_var3,units_var,x):
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    hours, dateFmt, xlocator = type_plot(x)
    fig, ax3 = plt.subplots()
    plt.plot(dataframe1.index, (dataframe1[name_var1]), '.-', markersize=2, label=(name_var1), color='red')
    plt.plot(dataframe2.index, dataframe2[name_var2], '.-', markersize=2, label=(name_var2), color='blue')
    plt.plot(dataframe3.index, dataframe3[name_var3], '.-', markersize=2, label=(name_var3), color='pink')
    ax3.legend(framealpha=1, frameon=True, fontsize=13, markerscale=2, loc='best')
    ax3.set_ylabel((name_var1+units_var), fontsize=20)
    plt.rc('ytick', labelsize=16)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.tick_params(axis='x', labelsize=16)

def plot_PM_values_ambient(dataframe1,dataframe2,dataframe3,name_var1,units_var,x):
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    hours, dateFmt, xlocator = type_plot(x)
    fig, ax3 = plt.subplots()
    plt.plot(dataframe1.index, (dataframe1[name_var1]), '.-', markersize=2, label=(name_var1+'_fidas1'), color='red')
    plt.plot(dataframe2.index, (dataframe2[name_var1]), '.-', markersize=2, label=(name_var1+'_fidas2'), color='blue')
    plt.plot(dataframe3.index, (dataframe3[name_var1]), '.-', markersize=2, label=(name_var1+'_welas'), color='grey')
    ax3.legend(framealpha=1, frameon=True, fontsize=13, markerscale=2, loc='best')
    ax3.set_ylabel((name_var1+units_var), fontsize=20)
    plt.rc('ytick', labelsize=16)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.tick_params(axis='x', labelsize=16)

plot_PM_values_ambient(PM_values_fidas1_promo_ambient,PM_values_fidas2_promo_ambient,PM_values_welas_promo_ambient,'PM1_ambient','µg/m³',1)
plot_PM_values_ambient(PM_values_fidas1_promo_ambient,PM_values_fidas2_promo_ambient,PM_values_welas_promo_ambient,'PM2.5_ambient','µg/m³',1)
plot_PM_values_ambient(PM_values_fidas1_promo_ambient,PM_values_fidas2_promo_ambient,PM_values_welas_promo_ambient,'PM4_ambient','µg/m³',1)
plot_PM_values_ambient(PM_values_fidas1_promo_ambient,PM_values_fidas2_promo_ambient,PM_values_welas_promo_ambient,'PM10_ambient','µg/m³',1)

plot_PM_values(PM_values_fidas1_avg1min_hdf5,PM_values_fidas1_promo_ambient,PM_values_fidas1_promo_classic,'PM1','PM1_ambient','PM1_classic','µg/m³',1)
plot_PM_values(PM_values_fidas1_avg1min_hdf5,PM_values_fidas1_promo_ambient,PM_values_fidas1_promo_classic,'PM2.5','PM2.5_ambient','PM2.5_classic','µg/m³',1)


#####Cn plots between fidas and between hdf5 and promo files in Particles/cm³
plot_variables(psd_fidas1_avg1min_hdf5,psd_fidas1_promo,'Cn','(cm⁻3)',1, '_Fidas1_avg1min_hdf5', '_Fidas1_promo',path_folder,'Cn_particles_fidas1_promo_vs_hdf5_'+ day_name+'feb2021.png')
plot_correlation(psd_fidas1_avg1min_hdf5,psd_fidas1_promo,'Cn','Cn_Fidas1_avg1min_hdf5','Cn_Fidas1_promo','(cm⁻3)',path_folder,'Cn_particles_fidas1_promo_vs_hdf5_corr_'+ day_name+'feb2021.png')

plot_variables(psd_fidas2_avg1min_hdf5,psd_fidas2_promo,'Cn','(cm⁻3)',1, '_Fidas2_avg1min_hdf5', '_Fidas2_promo',path_folder,'Cn_particles_fidas2_promo_vs_hdf5_'+ day_name+'feb2021.png')
plot_correlation(psd_fidas2_avg1min_hdf5,psd_fidas2_promo,'Cn','Cn_Fidas2_avg1min_hdf5','Cn_Fidas2_promo','(cm⁻3)',path_folder,'Cn_particles_fidas2_promo_vs_hdf5_corr_'+ day_name+'feb2021.png')

plot_variables(psd_fidas1_avg1min_hdf5,psd_fidas2_avg1min_hdf5,'Cn','(cm⁻3)',1, '_Fidas1_avg1min_hdf5', '_Fidas2_avg1min_hdf5',path_folder,'Cn_particles_hdf5_vs_hdf5_'+ day_name+'feb2021.png')
plot_correlation(psd_fidas1_avg1min_hdf5,psd_fidas2_avg1min_hdf5,'Cn','Cn_Fidas1_avg1min_hdf5','Cn_Fidas2_avg1min_hdf5','(cm⁻3)',path_folder,'Cn_particles_hdf5_vs_hdf5_corr_'+ day_name+'feb2021.png')

plot_variables(psd_fidas1_promo,psd_fidas2_promo,'Cn','(cm⁻3)',1, '_Fidas1_promo', '_Fidas2_promo',path_folder,'Cn_particles_promo_vs_promo_'+ day_name+'feb2021.png')
plot_correlation(psd_fidas1_promo,psd_fidas2_promo,'Cn','Cn_Fidas1_promo','Cn_Fidas2_promo','(cm⁻3)',path_folder,'Cn_particles_promo_vs_promo_corr_'+ day_name+'feb2021.png')

#####Cn plots between fidas and between hdf5 and promo files in microgram/m³
plot_variables(psd_mass_fidas1_avg1min_hdf5,psd_mass_fidas1_promo,'Cn_mass','(μgm⁻3)',1, '_Fidas1_avg1min_hdf5', '_Fidas1_promo',path_folder,'Cn_mass_fidas1_promo_vs_hdf5_'+ day_name+'feb2021.png')
plot_correlation(psd_mass_fidas1_avg1min_hdf5,psd_mass_fidas1_promo,'Cn_mass','Cn_Fidas1_avg1min_hdf5','Cn_Fidas1_promo','(μgm⁻3)',path_folder,'Cn_mass_fidas1_promo_vs_hdf5_corr_'+ day_name+'feb2021.png')

plot_variables(psd_mass_fidas2_avg1min_hdf5,psd_mass_fidas2_promo,'Cn_mass','(μgm⁻3)',1, '_Fidas2_avg1min_hdf5', '_Fidas2_promo',path_folder,'Cn_mass_fidas2_promo_vs_hdf5_'+ day_name+'feb2021.png')
plot_correlation(psd_mass_fidas2_avg1min_hdf5,psd_mass_fidas2_promo,'Cn_mass','Cn_Fidas2_avg1min_hdf5','Cn_Fidas2_promo','(μgm⁻3)',path_folder,'Cn_mass_fidas2_promo_vs_hdf5_corr_'+ day_name+'feb2021.png')

plot_variables(psd_mass_fidas1_avg1min_hdf5,psd_mass_fidas2_avg1min_hdf5,'Cn_mass','(μgm⁻3)',1, '_Fidas1_avg1min_hdf5', '_Fidas2_avg1min_hdf5',path_folder,'Cn_mass_hdf5_vs_hdf5_'+ day_name+'feb2021.png')
plot_correlation(psd_mass_fidas1_avg1min_hdf5,psd_mass_fidas2_avg1min_hdf5,'Cn_mass','Cn_Fidas1_avg1min_hdf5','Cn_Fidas2_avg1min_hdf5','(μgm⁻3)',path_folder,'Cn_mass_hdf5_vs_hdf5_corr_'+ day_name+'feb2021.png')

plot_variables(psd_mass_fidas1_promo,psd_mass_fidas2_promo,'Cn_mass','(μgm⁻3)',1, '_Fidas1_promo', '_Fidas2_promo',path_folder,'Cn_mass_promo_vs_promo_'+ day_name+'feb2021.png')
plot_correlation(psd_mass_fidas1_promo,psd_mass_fidas2_promo,'Cn_mass','Cn_Fidas1_promo','Cn_Fidas2_promo','(μgm⁻3)',path_folder,'Cn_mass_promo_vs_promo_corr_'+ day_name+'feb2021.png')

### PSD fidas 1 hdf5 vs fidas 2 hdf5
plot_PSD_together_upper_lower(diameters_fidas1_hdf5,diameters_fidas1_hdf5, psd_fidas1_avg_dlogd_hdf5, psd_fidas2_avg_dlogd_hdf5, psd_fidas1_avg_dlogd_norm_hdf5, psd_fidas2_avg_dlogd_norm_hdf5, psd_mass_fidas1_avg_dlogd_hdf5, psd_mass_fidas2_avg_dlogd_hdf5, psd_mass_fidas1_avg_dlogd_norm_hdf5, psd_mass_fidas2_avg_dlogd_norm_hdf5,'Fidas1_hdf5','Fidas2_hdf5', path_folder,'PSD_agrupation_fidas1_vs_fidas2_hdf5'+ day_name+'apr2021.png')
plot_PSD_together_upper_lower(diameters_fidas1_hdf5,diameters_fidas1_hdf5, psd_fidas1_avg_dlogd_hdf5, psd_fidas2_avg_dlogd_hdf5, psd_fidas1_avg_dlogd_norm_hdf5, psd_fidas2_avg_dlogd_norm_hdf5, psd_mass_fidas1_avg_dlogd_hdf5, psd_mass_fidas2_avg_dlogd_hdf5, psd_mass_fidas1_avg_dlogd_norm_hdf5, psd_mass_fidas2_avg_dlogd_norm_hdf5,'Fidas1_hdf5','Fidas2_hdf5', path_folder,'PSD_agrupation_fidas1_vs_fidas2_hdf5'+ day_name+'apr2021.png')

### PSD fidas 1 hdf5 vs welas hdf5
plot_PSD_together_upper_lower(diameters_fidas1_hdf5,diameters_welas_hdf5, psd_fidas1_avg_dlogd_hdf5, psd_welas_avg_dlogd_hdf5, psd_fidas1_avg_dlogd_norm_hdf5, psd_welas_avg_dlogd_norm_hdf5, psd_mass_fidas1_avg_dlogd_hdf5, psd_mass_welas_avg_dlogd_hdf5, psd_mass_fidas1_avg_dlogd_norm_hdf5, psd_mass_welas_avg_dlogd_norm_hdf5,'Fidas1_hdf5','welas_hdf5', path_folder,'PSD_agrupation_fidas1_vs_welas_hdf5'+ day_name+'apr2021.png')
plot_PSD_together_upper_lower(diameters_fidas1_hdf5,diameters_welas_hdf5, psd_fidas1_avg_dlogd_hdf5, psd_welas_avg_dlogd_hdf5, psd_fidas1_avg_dlogd_norm_hdf5, psd_welas_avg_dlogd_norm_hdf5, psd_mass_fidas1_avg_dlogd_hdf5, psd_mass_welas_avg_dlogd_hdf5, psd_mass_fidas1_avg_dlogd_norm_hdf5, psd_mass_welas_avg_dlogd_norm_hdf5,'Fidas1_hdf5','welas_hdf5', path_folder,'PSD_agrupation_fidas1_vs_welas_hdf5'+ day_name+'apr2021.png')

### PSD fidas 2 hdf5 vs welas hdf5
plot_PSD_together_upper_lower(diameters_fidas2_hdf5,diameters_welas_hdf5, psd_fidas2_avg_dlogd_hdf5, psd_welas_avg_dlogd_hdf5, psd_fidas2_avg_dlogd_norm_hdf5, psd_welas_avg_dlogd_norm_hdf5, psd_mass_fidas2_avg_dlogd_hdf5, psd_mass_welas_avg_dlogd_hdf5, psd_mass_fidas2_avg_dlogd_norm_hdf5, psd_mass_welas_avg_dlogd_norm_hdf5,'Fidas2_hdf5','welas_hdf5', path_folder,'PSD_agrupation_fidas2_vs_welas_hdf5'+ day_name+'apr2021.png')
plot_PSD_together_upper_lower(diameters_fidas2_hdf5,diameters_welas_hdf5, psd_fidas2_avg_dlogd_hdf5, psd_welas_avg_dlogd_hdf5, psd_fidas2_avg_dlogd_norm_hdf5, psd_welas_avg_dlogd_norm_hdf5, psd_mass_fidas2_avg_dlogd_hdf5, psd_mass_welas_avg_dlogd_hdf5, psd_mass_fidas2_avg_dlogd_norm_hdf5, psd_mass_welas_avg_dlogd_norm_hdf5,'Fidas2_hdf5','welas_hdf5', path_folder,'PSD_agrupation_fidas2_vs_welas_hdf5'+ day_name+'apr2021.png')



### PSD fidas 1 promo vs fidas 2 promo
plot_PSD_together_upper_lower(diameters_fidas1_promo,diameters_fidas1_promo, psd_fidas1_avg_dlogd_promo, psd_fidas2_avg_dlogd_promo, psd_fidas1_avg_dlogd_norm_promo, psd_fidas2_avg_dlogd_norm_promo, psd_mass_fidas1_avg_dlogd_promo, psd_mass_fidas2_avg_dlogd_promo, psd_mass_fidas1_avg_dlogd_norm_promo, psd_mass_fidas2_avg_dlogd_norm_promo,'Fidas1_promo','Fidas2_promo', path_folder,'PSD_agrupation_fidas1_vs_fidas2_promo'+ day_name+'apr2021.png')

### PSD fidas 1 promo vs fidas 1 hdf5
plot_PSD_together_promo_vs_hdf5(diameters_fidas1_promo,diameters_fidas1_hdf5, psd_fidas1_avg_dlogd_promo, psd_fidas1_avg_dlogd_hdf5, psd_fidas1_avg_dlogd_norm_promo, psd_fidas1_avg_dlogd_norm_hdf5, psd_mass_fidas1_avg_dlogd_promo, psd_mass_fidas1_avg_dlogd_hdf5, psd_mass_fidas1_avg_dlogd_norm_promo, psd_mass_fidas1_avg_dlogd_norm_hdf5,'Fidas1_promo','Fidas1_hdf5', path_folder,'PSD_agrupation_fidas1_promo_vs_fidas1_hdf5'+ day_name+'apr2021.png')

### PSD fidas 2 promo vs fidas 2 hdf5
plot_PSD_together_promo_vs_hdf5(diameters_fidas1_promo,diameters_fidas2_hdf5, psd_fidas2_avg_dlogd_promo, psd_fidas2_avg_dlogd_hdf5, psd_fidas2_avg_dlogd_norm_promo, psd_fidas2_avg_dlogd_norm_hdf5, psd_mass_fidas2_avg_dlogd_promo, psd_mass_fidas2_avg_dlogd_hdf5, psd_mass_fidas2_avg_dlogd_norm_promo, psd_mass_fidas2_avg_dlogd_norm_hdf5,'Fidas2_promo','Fidas2_hdf5', path_folder,'PSD_agrupation_fidas2_promo_vs_fidas2_hdf5'+ day_name+'apr2021.png')


### PSD fidas 1 promo vs welas promo
plot_PSD_together_upper_lower(diameters_fidas1_promo,diameters_welas_promo,psd_fidas1_avg_dlogd_promo, psd_welas_avg_dlogd_promo, psd_fidas1_avg_dlogd_norm_promo, psd_welas_avg_dlogd_norm_promo, psd_mass_fidas1_avg_dlogd_promo, psd_mass_welas_avg_dlogd_promo, psd_mass_fidas1_avg_dlogd_norm_promo, psd_mass_welas_avg_dlogd_norm_promo,'Fidas1_promo','Welas_promo', path_folder,'PSD_agrupation_fidas1_vs_welas_promo'+ day_name+'apr2021.png')

### PSD fidas 2 promo vs welas promo
plot_PSD_together_upper_lower(diameters_fidas1_promo,diameters_welas_promo,psd_fidas2_avg_dlogd_promo, psd_welas_avg_dlogd_promo, psd_fidas2_avg_dlogd_norm_promo, psd_welas_avg_dlogd_norm_promo, psd_mass_fidas2_avg_dlogd_promo, psd_mass_welas_avg_dlogd_promo, psd_mass_fidas2_avg_dlogd_norm_promo, psd_mass_welas_avg_dlogd_norm_promo,'Fidas2_promo','Welas_promo', path_folder,'PSD_agrupation_fidas2_vs_welas_promo'+ day_name+'apr2021.png')

### PSD welas promo vs welas hdf5
plot_PSD_together_promo_vs_hdf5(diameters_welas_promo,diameters_welas_hdf5, psd_welas_avg_dlogd_promo, psd_welas_avg_dlogd_hdf5, psd_welas_avg_dlogd_norm_promo, psd_welas_avg_dlogd_norm_hdf5, psd_mass_welas_avg_dlogd_promo, psd_mass_welas_avg_dlogd_hdf5, psd_mass_welas_avg_dlogd_norm_promo, psd_mass_welas_avg_dlogd_norm_hdf5,'Welas_promo','Welas_hdf5', path_folder,'PSD_agrupation_welas_promo_vs_welas_hdf5'+ day_name+'apr2021.png')



##We calculate averages
psd_fidas1_avg1min = psd_fidas1.resample('1min', label='left').mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
prueba_avg1min = prueba.resample('60s', label='left', base=41).mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!

psd_fidas1_avg1min = psd_fidas1_avg1min[:-1] #Delete last row to agree with .promo files. There last timestamp is 11:58:00


psd_fidas1_avg15min = psd_fidas1.resample('15min', label='right').mean()
psd_mass_fidas1_avg15min = psd_mass_fidas1.resample('15min', label='right').mean()

psd_fidas2_avg15min = psd_fidas2.resample('15min', label='right').mean()
psd_mass_fidas2_avg15min = psd_mass_fidas2.resample('15min', label='right').mean()



plot_variables(meteo_values_fidas1,meteo_values_fidas2,'Temperature','(ºC)',1,path_folder,'temperature_'+ day_name+'nov2020.png')
plot_variables(meteo_values_fidas1,meteo_values_fidas2,'Air Pressure','(hPa)',1, path_folder,'air_pressure_'+ day_name+'nov2020.png')
plot_variables(meteo_values_fidas1,meteo_values_fidas2,'Relative Humidity','(%)',1, path_folder, 'RH_'+ day_name+'nov2020.png')
plot_variables(PM_values_fidas1_hdf5,PM_values_fidas2_hdf5,'PM1 (movavg)','(μgm⁻³)',1,'PM1(movavg)_fidas1','PM1(movavg)_fidas2',path_folder,'PM1movavg_'+ day_name+'feb2021.png')
plot_variables(PM_values_fidas1_hdf5,PM_values_fidas2_hdf5,'PM2.5 (movavg)','(μgm⁻³)',1,'PM2.5(movavg)_fidas1','PM2.5(movavg)_fidas2', path_folder,'PM2_5movavg_'+ day_name+'feb2021.png')
plot_variables(PM_values_fidas1_hdf5,PM_values_fidas2_hdf5,'PM4 (movavg)','(μgm⁻³)',1, 'PM4(movavg)_fidas1','PM4(movavg)_fidas2',path_folder,'PM4movavg_'+ day_name+'feb2021.png')
plot_variables(PM_values_fidas1_hdf5,PM_values_fidas2_hdf5,'PM10(movavg)','(μgm⁻³)',1, 'PM10(movavg)_fidas1','PM10(movavg)_fidas2',path_folder, 'PM10movavg_'+ day_name+'feb2021.png')
plot_variables(psd_fidas1,psd_fidas2,'Cn','(cm⁻³)',1, path_folder, 'Total_cn_particles_'+ day_name+'nov2020.png')
plot_variables(psd_mass_fidas1,psd_mass_fidas2,'Cn_mass','(μgm⁻³)',1, path_folder, 'Total_cn_mass_'+ day_name+'nov2020.png')

plot_correlation(meteo_values_fidas1,meteo_values_fidas2,'Temperature','Temperature','(ºC)',path_folder,'temperature_corr_'+ day_name+'nov2020.png')
plot_correlation(meteo_values_fidas1,meteo_values_fidas2,'Relative Humidity','Relative Humidity','(%)',path_folder,'air_pressure_corr_'+ day_name+'nov2020.png')
plot_correlation(PM_values_fidas1,PM_values_fidas2,'PM1 (movavg)','PM1 (movavg)','(μgm⁻³)',path_folder,'PM1movavg_corr_'+ day_name+'nov2020.png')
plot_correlation(PM_values_fidas1,PM_values_fidas2,'PM2.5 (movavg)','PM2.5 (movavg)','(μgm⁻³)',path_folder,'PM2_5movavg_corr_'+ day_name+'nov2020.png')
plot_correlation(PM_values_fidas1,PM_values_fidas2,'PM4 (movavg)','PM4 (movavg)','(μgm⁻³)',path_folder,'PM4movavg_corr_'+ day_name+'nov2020.png')
plot_correlation(PM_values_fidas1,PM_values_fidas2,'PM10(movavg)','PM10(movavg)','(μgm⁻³)',path_folder,'PM10movavg_corr_'+ day_name+'nov2020.png')
plot_correlation(psd_fidas1,psd_fidas2,'Cn','Cn','(cm⁻³)',path_folder, 'Total_cn_particles_corr_'+ day_name+'nov2020.png')
plot_correlation(psd_mass_fidas1,psd_mass_fidas2,'Cn_mass','Cn_mass','(μgm⁻³)',path_folder, 'Total_cn_mass_corr_'+ day_name+'nov2020.png')
plot_correlation(psd_fidas1_avg15min,psd_fidas2_avg15min,'Cn','Cn','(cm⁻³)',path_folder, 'Total_cn_particles_15min_avg_corr_'+ day_name+'nov2020.png')
plot_correlation(psd_mass_fidas1_avg15min,psd_mass_fidas2_avg15min,'Cn_mass','Cn_mass','(μgm⁻³)',path_folder, 'Total_cn_mass_15min_avg_corr_'+ day_name+'nov2020.png')

plot_correlation(PM_values_fidas1,PM_values_fidas2,'PM1','PM1','(μgm⁻³)',path_folder,'PM1_corr_'+ day_name+'nov2020.png')
plot_correlation(PM_values_fidas1,PM_values_fidas2,'PM2.5','PM2.5','(μgm⁻³)',path_folder,'PM2_5_corr_'+ day_name+'nov2020.png')
plot_correlation(PM_values_fidas1,PM_values_fidas2,'PM10','PM10','(μgm⁻³)',path_folder,'PM10_corr_'+ day_name+'nov2020.png')


plot_PSD_together_upper_lower(diameters_fidas1,psd_fidas1_avg_dlogd, psd_fidas2_avg_dlogd, psd_fidas1_avg_dlogd_norm, psd_fidas2_avg_dlogd_norm, psd_mass_fidas1_avg_dlogd, psd_mass_fidas2_avg_dlogd, psd_mass_fidas1_avg_dlogd_norm, psd_mass_fidas2_avg_dlogd_norm, path_folder,'PSD_agrupation_fidas1_and_fidas2_'+ day_name+'nov2020.png')
plot_correlation(psd_fidas1_avg_dlogd, psd_fidas2_avg_dlogd,'','psd_avg_dlogd','',path_folder,'psd_avg_dlogd_corr_'+ day_name+'nov2020.png')

psd_fidas2_avg_dlogd_ajusted = psd_fidas2_avg_dlogd[4:]
psd_fidas1_avg_dlogd_ajusted = psd_fidas1_avg_dlogd[0:len(psd_fidas2_avg_dlogd_ajusted)]
psd_fidas1_avg_dlogd_ajusted[61:65]=np.nan
plot_correlation(psd_fidas1_avg_dlogd_ajusted, psd_fidas2_avg_dlogd_ajusted,'','psd_avg_dlogd','',path_folder,'psd_avg_dlogd_ajusted_corr_'+ day_name+'nov2020.png')

plot_PSD_psd_avg_dlogd_upper_lower(diameters_fidas1, psd_fidas1_avg_dlogd_ajusted, psd_fidas2_avg_dlogd_ajusted,path_folder,'psd_avg_dlogd_ajusted_'+ day_name+'nov2020.png')






plot_PSD_together_upper_lower(diameters,psd_fidas1_promo_avg_dlogd, psd_fidas2_promo_avg_dlogd, psd_fidas1_promo_avg_dlogd_norm, psd_fidas2_promo_avg_dlogd_norm, psd_mass_fidas1_promo_avg_dlogd, psd_mass_fidas2_promo_avg_dlogd, psd_mass_fidas1_promo_avg_dlogd_norm, psd_mass_fidas2_promo_avg_dlogd_norm, path_folder,'PSD_agrupation_fidas1_and_fidas2_promo_'+ day_name+'nov2020.png')





prueba_avg1min = prueba.resample('60s', label='left', base=41).mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!

plot_variables(fidas1_promo,fidas2_promo,'Cn','(m⁻3)',1,path_folder,'Total_cn_particles_promo_file_'+ day_name+'nov2020.png')
plot_variables(fidas1_promo,psd_fidas1_avg1min,'Cn','(m⁻3)',1,path_folder,'Total_cn_particles_promo_hdf5_files_'+ day_name+'nov2020.png')

plot_correlation(fidas1_promo,psd_fidas1_avg1min,'Cn','(m⁻3)',path_folder,'cn_corr_hdf5_promo_fidas1'+ day_name+'nov2020.png')