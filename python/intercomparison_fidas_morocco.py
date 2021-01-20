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
import datetime
from datetime import datetime
from datetime import timedelta
from Open_netcdf_files import open_psd_level2_netcdf

path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev2/fidas2_lower/psd_lower_15avg_20190903_111500.nc'
psd_dataframe_upper_aux, diameters = open_psd_level2_netcdf(path)
del psd_dataframe_upper_aux


####We read .promo data that have been exported with PDAnalyze PMalternative values (recalibrated data)

# First I extract the intervals of the size distribution from .promo file
#fidas1_up = pd.read_excel('/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/Data_fidas_extracted_pdanalyzer/FIDAS_UP/FIDAS_UP/FIDAS1_Sinc.xlsx',
#                          header=0, skiprows=[1, 2, 3],
#                          parse_dates=[['date (begin of interval)', 'time (begin of interval)']])
#diameters = fidas1_up.iloc[0:3, 5:83]
#del fidas1_up
#diameters.index = ['d_min', 'd_cent', 'd_max']
#diameters.columns = [('Int_' + str(i)) for i in range(78)]

def read_promo_files_extracted(path):
    fidas1_up = pd.read_excel(path,
                              header=0, skiprows=range(1,69),
                              parse_dates=[['date (begin of interval)', 'time (begin of interval)']])

    fidas1_up.rename(columns={'date (begin of interval)_time (begin of interval)': 'Date'},
                     inplace=True)  # change the name of the columns
    fidas1_up = fidas1_up.drop(fidas1_up.columns[1:5], axis=1)  # Delete the 3rd and 4th columns
    fidas1_up = fidas1_up.drop(fidas1_up.columns[79:162],
                               axis=1)  # Delete last columns containing accumulated sum of psd
    fidas1_up.set_index('Date', inplace=True)  # set column 'date' to index
    fidas1_up = fidas1_up.iloc[:,:-1]
    aux_date = pd.to_datetime(fidas1_up.index, format='%Y-%m-%d %H:%M:%S').strftime('%Y-%d-%m %H:%M:%S')
    fidas1_up.index = pd.to_datetime(aux_date)
    #fidas1_up.columns.values[2:80] = list(diameters.columns)
    return fidas1_up

path_fidas1_promo = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/Data_fidas_extracted_pdanalyzer/FIDAS_UP/FIDAS_UP/FIDAS1_Sinc.xlsx'
fidas1_up = read_promo_files_extracted(path_fidas1_promo)
fidas1_up['Cn'] = fidas1_up.iloc[:, 2:70].sum(axis=1)
fidas1_up.index = fidas1_up.index - timedelta(seconds=2)  # Substract 2s
fidas1_up = fidas1_up['2019-10-01 17:00:00':'2019-10-02 07:58:00']

path_fidas2_promo = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/Data_fidas_extracted_pdanalyzer/FIDAS_DOWN/FIDAS_DOWN/FIDAS2_Sinc.xlsx'
fidas2_down = read_promo_files_extracted(path_fidas2_promo)
fidas2_down['Cn'] = fidas2_down.iloc[:, 2:70].sum(axis=1)
fidas2_down.index = fidas2_down.index + timedelta(seconds=55)  # Add 55s
fidas2_down = fidas2_down['2019-10-01 17:02:00':'2019-10-02 08:00:00']



def PSD_in_mass(psd_dataframe, diameters):
    #As input we put directly the whole dataframe size_dist_values_FIDAS1
    '''We calculate mass in micrograms/m³ from dN (P/cm³) for each interval'''
    #We cut our dataframe to remove Cn and Range (last columns of size_dist_values_FIDAS1)
    psd_dataframe = psd_dataframe.iloc[:,0:78]
    rho = 2.5 * pow(10, 12)  # dust density=2.5g/cm³=2.5*10¹2 microgramos/m³
    print('here')
    psd_dataframe_mass = pd.DataFrame(index=psd_dataframe.index)
    print('there')
    for idx, i in enumerate(diameters.diam_mean):
        print(i, idx)
        psd_dataframe_mass[idx] = (psd_dataframe.iloc[:,idx]).apply(
            lambda x: x * 1 * pow(10, 6) * math.pi * rho * (1 / 6) * ((i * pow(10, -6)) ** 3))

    # We calculate total mass concentration in the selected range (0.18 to 18) or (0.4 to 40)
    psd_dataframe_mass['Cn_mass'] = psd_dataframe_mass.iloc[:, 0:78].sum(axis=1)
    return psd_dataframe_mass


psd_mass_fidas1 = PSD_in_mass(fidas1_up, diameters)
psd_mass_fidas2 = PSD_in_mass(fidas2_down, diameters)

#We calculate dlogd
dlogd = [(math.log(diameters.diam_max[idx]* pow(10, -6)) - math.log(diameters.diam_min[idx]* pow(10, -6))) for idx in range(len(diameters))]

####Average -->Mean
def PSD_mean(dust_fluxes_above_threshold, dlogd):
    dust_fluxes_above_threshold_avg = dust_fluxes_above_threshold.iloc[:, 0:78].mean(axis=0)
    dust_fluxes_above_threshold_avg_dlogd = dust_fluxes_above_threshold_avg / dlogd
    dust_fluxes_above_threshold_avg_dlogd_norm = dust_fluxes_above_threshold_avg_dlogd/dust_fluxes_above_threshold_avg_dlogd.sum()
    return dust_fluxes_above_threshold_avg_dlogd, dust_fluxes_above_threshold_avg_dlogd_norm

psd_fidas1_avg_dlogd, psd_fidas1_avg_dlogd_norm = PSD_mean(fidas1_up, dlogd)
psd_mass_fidas1_avg_dlogd, psd_mass_fidas1_avg_dlogd_norm = PSD_mean(psd_mass_fidas1, dlogd)

psd_fidas2_avg_dlogd, psd_fidas2_avg_dlogd_norm = PSD_mean(fidas2_down, dlogd)
psd_mass_fidas2_avg_dlogd, psd_mass_fidas2_avg_dlogd_norm = PSD_mean(psd_mass_fidas2, dlogd)

###Comparison between fidas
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

def plot_variables(dataframe1,dataframe2,name_var,units_var,x, path_folder,name_plot):
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    hours, dateFmt, xlocator = type_plot(x)
    fig, ax3 = plt.subplots()
    #plt.scatter(L01.index, L01, label='L at 1m', marker='.',s=2, color='red')
    #plt.scatter(L03.index, L03, label='L at 3m', marker='.',s=2, color='orange')
    plt.plot(dataframe1.index, dataframe1[name_var], '.-', markersize=2, label=(name_var+'_Fidas1'), color='red')
    plt.plot(dataframe2.index, dataframe2[name_var], '.-', markersize=2, label=(name_var+'_Fidas2'), color='blue')
    #plt.plot(dataframe.index, L03, '.-', markersize=2, label='L at 3m', color='orange')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=16, markerscale=4)
    plt.rc('ytick', labelsize=16)
    # plt.title('Info')
    plt.ylabel((name_var + units_var),fontsize=18)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(dataframe1.index[0], dataframe1.index[len(dataframe1.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    plt.tight_layout()
    fig.set_size_inches(16, 10)
    fig.savefig(path_folder + name_plot)

def plot_correlation(dataframe_fidas1,dataframe_fidas2,name_var,label_var, units_var,path_folder,name_plot):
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
             size=12)
    #dataframe_fidas1[0], dataframe_fidas2[-1]
    #plt.ylim(0, 360)
    #plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=16)
    plt.title('Correlation')
    plt.ylabel((label_var+'_Fidas2'+ units_var),fontsize=18)
    plt.xlabel((label_var+'_Fidas1'+ units_var),fontsize=18)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.tight_layout()
    fig.set_size_inches(16, 10)
    fig.savefig(path_folder + name_plot)


def plot_PSD_together_upper_lower(diameters, psd_upper_above_threshold_avg_dlogd, psd_lower_above_threshold_avg_dlogd,psd_upper_above_threshold_avg_dlogd_norm, psd_lower_above_threshold_avg_dlogd_norm,psd_upper_mass_above_threshold_avg_dlogd, psd_lower_mass_above_threshold_avg_dlogd,psd_upper_mass_above_threshold_avg_dlogd_norm, psd_lower_mass_above_threshold_avg_dlogd_norm, path_folder, name):

    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,gridspec_kw={'hspace': 0.07})

    # Subplot particles
    ax1.plot(diameters.diam_mean,psd_upper_above_threshold_avg_dlogd, '.-', markersize=4, label= 'Mean upper fidas', color='red')
    #ax1.plot(diameters.diam_mean,psd_upper_above_threshold_median_dlogd, '.-', markersize=4, label='Median upper fidas', color='green')
    #ax1.plot(diameters.diam_mean,psd_upper_above_threshold_p10_dlogd, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    #ax1.plot(diameters.diam_mean,psd_upper_above_threshold_p90_dlogd, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    ax1.plot(diameters.diam_mean, psd_lower_above_threshold_avg_dlogd, '*--', markersize=4, label='Mean lower fidas',color='darkred')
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

    # Subplot particles
    ax2.plot(diameters.diam_mean,psd_upper_above_threshold_avg_dlogd_norm, '.-', markersize=4, label= 'Mean upper fidas', color='red')
    #ax2.plot(diameters.diam_mean,psd_upper_above_threshold_median_dlogd_norm, '.-', markersize=4, label='Median upper fidas', color='green')
    #ax2.plot(diameters.diam_mean,psd_upper_above_threshold_p10_dlogd_norm, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    #ax2.plot(diameters.diam_mean,psd_upper_above_threshold_p90_dlogd_norm, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    ax2.plot(diameters.diam_mean, psd_lower_above_threshold_avg_dlogd_norm, '*--', markersize=4, label='Mean lower fidas',color='darkred')
    #ax2.plot(diameters.diam_mean, psd_lower_above_threshold_median_dlogd_norm, '*--', markersize=4,label='Median lower fidas', color='darkgreen')
    #ax2.plot(diameters.diam_mean, psd_lower_above_threshold_p10_dlogd_norm, '*--', markersize=4,label='Percentile 10 lower fidas', color='darkblue')
    #ax2.plot(diameters.diam_mean, psd_lower_above_threshold_p90_dlogd_norm, '*--', markersize=4,label='Percentile 90 lower fidas', color='violet')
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

    ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_avg_dlogd, '*--', markersize=4, label='Mean lower fidas',color='darkred')
    #ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_median_dlogd, '*--', markersize=4,label='Median lower fidas', color='darkgreen')
    #ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p10_dlogd, '*--', markersize=4,label='Percentile 10 lower fidas', color='darkblue')
    #ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p90_dlogd, '*--', markersize=4,label='Percentile 90 lower fidas', color='violet')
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
             label='Mean fidas 1', color='red')
    #ax4.plot(diameters.diam_mean, psd_upper_mass_above_threshold_median_dlogd_norm, '.-', markersize=4,
    #         label='Median fidas 1', color='green')
    #ax4.plot(diameters.diam_mean, psd_upper_mass_above_threshold_p10_dlogd_norm, '.-', markersize=4,
    #         label='Percentile 10 fidas 1', color='blue')
    #ax4.plot(diameters.diam_mean, psd_upper_mass_above_threshold_p90_dlogd_norm, '.-', markersize=4,
    #         label='Percentile 90 fidas 1', color='purple')

    ax4.plot(diameters.diam_mean, psd_lower_mass_above_threshold_avg_dlogd_norm, '*--', markersize=4, label='Mean fidas 2', color='darkred')
    #ax4.plot(diameters.diam_mean, psd_lower_mass_above_threshold_median_dlogd_norm, '*--', markersize=4,
    #         label='Median fidas 2', color='darkgreen')
    #ax4.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p10_dlogd_norm, '*--', markersize=4,
    #         label='Percentile 10 fidas 2', color='darkblue')
    #ax4.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p90_dlogd_norm, '*--', markersize=4,
    #         label='Percentile 90 fidas 2', color='violet')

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
    fig2.savefig(path_folder + name)


path_folder = '/home/Earth/cgonzal6/Documents/Cristina/testTCA/fidas_comparation/1oct2019/'
day_name= '1'
plot_variables(fidas1_up,fidas2_down,'Cn','(cm⁻³)',1, path_folder, 'Total_cn_particles_'+ day_name+'oct2019.png')
plot_variables(psd_mass_fidas1,psd_mass_fidas2,'Cn_mass','(μgm⁻³)',1, path_folder, 'Total_cn_mass_'+ day_name+'oct2019.png')

plot_correlation(fidas1_up,fidas2_down,'Cn','Cn','(cm⁻³)',path_folder, 'Total_cn_particles_15min_avg_corr_'+ day_name+'oct2019.png')
plot_correlation(psd_mass_fidas1,psd_mass_fidas2,'Cn_mass','Cn_mass','(μgm⁻³)',path_folder, 'Total_cn_mass_15min_avg_corr_'+ day_name+'oct2019.png')

plot_PSD_together_upper_lower(diameters,psd_fidas1_avg_dlogd, psd_fidas2_avg_dlogd, psd_fidas1_avg_dlogd_norm, psd_fidas2_avg_dlogd_norm, psd_mass_fidas1_avg_dlogd, psd_mass_fidas2_avg_dlogd, psd_mass_fidas1_avg_dlogd_norm, psd_mass_fidas2_avg_dlogd_norm, path_folder,'PSD_agrupation_fidas1_and_fidas2_'+ day_name+'nov2020.png')
