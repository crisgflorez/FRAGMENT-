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
from plots_PSD import plot_total_nb_15min1h2h, plot_PSD_together_upper_lower
from calculations_PSD import PSD_in_mass, PSD_mean


##Fidas1 2min
path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1a/fidas1_upper/psd_fidas1_20191001_000350.nc'
psd_fidas1_2min, diameters = open_psd_level2_netcdf(path)
#psd_fidas1_2min = psd_fidas1_2min*pow(10, 6) #We convert particle concentrations to P/m³ because original files are in P/cm³
#We remove data before 10UTC because fidas were not at the same height
psd_fidas1_2min=psd_fidas1_2min.loc['2019-10-01 09:58:00':'2019-10-02 08:00:00']
psd_fidas1_2min['Cn'] = psd_fidas1_2min.iloc[:, 0:(psd_fidas1_2min.shape[1])].sum(axis=1)
psd_fidas1_2min_mass = PSD_in_mass(psd_fidas1_2min, diameters,type_mean_diam='log_mean') #in microgramos/m³
#We remove 2 peaks at 15:36h on 1/10/2019 and at 08:00:12h on 2/10/2019
#psd_fidas1_2min.iloc[-1]=np.nan
#psd_fidas1_2min_mass.iloc[-1]=np.nan
#psd_fidas1_2min.iloc[167]=np.nan  #Timestep 15:36 1/10/2019
#psd_fidas1_2min_mass.iloc[167]=np.nan

psd_fidas1_2min_10UTC = psd_fidas1_2min['2019-10-01 10:00:00':'2019-10-02 07:58:00'] #07:58
psd_fidas1_2min_10UTC_mass = psd_fidas1_2min_mass['2019-10-01 10:00:00':'2019-10-02 07:58:00'] #07:58
psd_fidas1_2min_17UTC = psd_fidas1_2min['2019-10-01 17:00:00':'2019-10-02 07:58:00'] #07:58
psd_fidas1_2min_17UTC_mass = psd_fidas1_2min_mass['2019-10-01 17:00:00':'2019-10-02 07:58:00'] #07:58
psd_fidas1_2min_13UTC = psd_fidas1_2min['2019-10-01 13:00:00':'2019-10-01 16:58:00'] #07:58
psd_fidas1_2min_13UTC_mass = psd_fidas1_2min_mass['2019-10-01 13:00:00':'2019-10-01 16:58:00'] #07:58

##Fidas1 15min avg
path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_fidas1_15avg_20191001_003000_filtered.nc'
psd_fidas1_avg15, diameters = open_psd_level2_netcdf(path)
#psd_fidas1_avg15 = psd_fidas1_avg15*pow(10, 6) #We convert particle concentrations to P/m³ because original files are in P/cm³
psd_fidas1_avg15['Cn'] = psd_fidas1_avg15.iloc[:, 0:(psd_fidas1_avg15.shape[1])].sum(axis=1)
psd_fidas1_avg15_mass = PSD_in_mass(psd_fidas1_avg15, diameters)
psd_fidas1_avg15_10UTC = psd_fidas1_avg15['2019-10-01 10:00:00':'2019-10-02 08:00:00']
psd_fidas1_avg15_10UTC_mass = psd_fidas1_avg15_mass['2019-10-01 10:00:00':'2019-10-02 08:00:00']
psd_fidas1_avg15_17UTC = psd_fidas1_avg15['2019-10-01 17:00:00':'2019-10-02 08:00:00']
psd_fidas1_avg15_17UTC_mass = psd_fidas1_avg15_mass['2019-10-01 17:00:00':'2019-10-02 08:00:00']
psd_fidas1_avg15_13UTC = psd_fidas1_avg15['2019-10-01 13:00:00':'2019-10-01 17:00:00']
psd_fidas1_avg15_13UTC_mass = psd_fidas1_avg15_mass['2019-10-01 13:00:00':'2019-10-01 17:00:00']

##Fidas1 30min avg
path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_fidas1_30avg_20191001_010000.nc'
psd_fidas1_avg30, diameters = open_psd_level2_netcdf(path)
#psd_fidas1_avg30 = psd_fidas1_avg30*pow(10, 6) #We convert particle concentrations to P/m³ because original files are in P/cm³
psd_fidas1_avg30['Cn'] = psd_fidas1_avg30.iloc[:, 0:(psd_fidas1_avg30.shape[1])].sum(axis=1)
psd_fidas1_avg30_mass = PSD_in_mass(psd_fidas1_avg30, diameters)
psd_fidas1_avg30_10UTC = psd_fidas1_avg30['2019-10-01 10:00:00':'2019-10-02 08:00:00']
psd_fidas1_avg30_10UTC_mass = psd_fidas1_avg30_mass['2019-10-01 10:00:00':'2019-10-02 08:00:00']
psd_fidas1_avg30_17UTC = psd_fidas1_avg30['2019-10-01 17:00:00':'2019-10-02 08:00:00']
psd_fidas1_avg30_17UTC_mass = psd_fidas1_avg30_mass['2019-10-01 17:00:00':'2019-10-02 08:00:00']
psd_fidas1_avg30_13UTC = psd_fidas1_avg30['2019-10-01 13:00:00':'2019-10-01 17:00:00']
psd_fidas1_avg30_13UTC_mass = psd_fidas1_avg30_mass['2019-10-01 13:00:00':'2019-10-01 17:00:00']

##Fidas2 2min
path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1a/fidas2_lower/psd_fidas2_20191001_000412.nc'
psd_fidas2_2min, diameters = open_psd_level2_netcdf(path)
#psd_fidas2_2min = psd_fidas2_2min*pow(10, 6) #We convert particle concentrations to P/m³ because original files are in P/cm³
#We remove data before 10UTC because fidas were not at the same height
psd_fidas2_2min=psd_fidas2_2min.loc['2019-10-01 10:00:00':'2019-10-02 08:01:00']
psd_fidas2_2min['Cn'] = psd_fidas2_2min.iloc[:, 0:(psd_fidas2_2min.shape[1])].sum(axis=1)
psd_fidas2_2min_mass = PSD_in_mass(psd_fidas2_2min, diameters,type_mean_diam='log_mean')
#We remove 2 peaks at 15:36h on 1/10/2019 and at 08:0:12h on 2/10/2019
#psd_fidas2_2min.iloc[-1]=np.nan
#psd_fidas2_2min_mass.iloc[-1]=np.nan
#psd_fidas2_2min.iloc[167]=np.nan
#psd_fidas2_2min_mass.iloc[167]=np.nan

psd_fidas2_2min_10UTC = psd_fidas2_2min['2019-10-01 10:02:00':'2019-10-02 08:00:00'] #17:02
psd_fidas2_2min_10UTC_mass = psd_fidas2_2min_mass['2019-10-01 10:02:00':'2019-10-02 08:00:00'] #17:02
psd_fidas2_2min_17UTC = psd_fidas2_2min['2019-10-01 17:02:00':'2019-10-02 08:00:00'] #17:02
psd_fidas2_2min_17UTC_mass = psd_fidas2_2min_mass['2019-10-01 17:02:00':'2019-10-02 08:00:00'] #17:02
psd_fidas2_2min_13UTC = psd_fidas2_2min['2019-10-01 13:02:00':'2019-10-01 17:00:00'] #17:02
psd_fidas2_2min_13UTC_mass = psd_fidas2_2min_mass['2019-10-01 13:02:00':'2019-10-01 17:00:00'] #17:02

##Fidas2 15min avg
path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_fidas2_15avg_20191001_003000_filtered.nc'
psd_fidas2_avg15, diameters = open_psd_level2_netcdf(path)
#psd_fidas2_avg15 = psd_fidas2_avg15*pow(10, 6) #We convert particle concentrations to P/m³ because original files are in P/cm³
psd_fidas2_avg15['Cn'] = psd_fidas2_avg15.iloc[:, 0:(psd_fidas2_avg15.shape[1])].sum(axis=1)
psd_fidas2_avg15_mass = PSD_in_mass(psd_fidas2_avg15, diameters)
psd_fidas2_avg15_10UTC = psd_fidas2_avg15['2019-10-01 10:00:00':'2019-10-02 08:00:00']
psd_fidas2_avg15_10UTC_mass = psd_fidas2_avg15_mass['2019-10-01 10:00:00':'2019-10-02 08:00:00']
psd_fidas2_avg15_17UTC = psd_fidas2_avg15['2019-10-01 17:00:00':'2019-10-02 08:00:00']
psd_fidas2_avg15_17UTC_mass = psd_fidas2_avg15_mass['2019-10-01 17:00:00':'2019-10-02 08:00:00']
psd_fidas2_avg15_13UTC = psd_fidas2_avg15['2019-10-01 13:00:00':'2019-10-01 17:00:00']
psd_fidas2_avg15_13UTC_mass = psd_fidas2_avg15_mass['2019-10-01 13:00:00':'2019-10-01 17:00:00']

##Fidas2 30min avg
path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_fidas2_30avg_20191001_010000.nc'
psd_fidas2_avg30, diameters = open_psd_level2_netcdf(path)
#psd_fidas2_avg30 = psd_fidas2_avg30*pow(10, 6) #We convert particle concentrations to P/m³ because original files are in P/cm³
psd_fidas2_avg30['Cn'] = psd_fidas2_avg30.iloc[:, 0:(psd_fidas2_avg30.shape[1])].sum(axis=1)
psd_fidas2_avg30_mass = PSD_in_mass(psd_fidas2_avg30, diameters)
psd_fidas2_avg30_10UTC = psd_fidas2_avg30['2019-10-01 10:00:00':'2019-10-02 08:00:00']
psd_fidas2_avg30_10UTC_mass = psd_fidas2_avg30_mass['2019-10-01 10:00:00':'2019-10-02 08:00:00']
psd_fidas2_avg30_17UTC = psd_fidas2_avg30['2019-10-01 17:00:00':'2019-10-02 08:00:00']
psd_fidas2_avg30_17UTC_mass = psd_fidas2_avg30_mass['2019-10-01 17:00:00':'2019-10-02 08:00:00']
psd_fidas2_avg30_13UTC = psd_fidas2_avg30['2019-10-01 13:00:00':'2019-10-01 17:00:00']
psd_fidas2_avg30_13UTC_mass = psd_fidas2_avg30_mass['2019-10-01 13:00:00':'2019-10-01 17:00:00']



####We read .promo data that have been exported with PDAnalyze PMalternative values (recalibrated data)

# First I extract the intervals of the size distribution from .promo file
#fidas1_up = pd.read_excel('/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/Data_fidas_extracted_pdanalyzer/FIDAS_UP/FIDAS_UP/FIDAS1_Sinc.xlsx',
#                          header=0, skiprows=[1, 2, 3],
#                          parse_dates=[['date (begin of interval)', 'time (begin of interval)']])
#diameters = fidas1_up.iloc[0:3, 5:83]
#del fidas1_up
#diameters.index = ['d_min', 'd_cent', 'd_max']
#diameters.columns = [('Int_' + str(i)) for i in range(78)]


#def read_promo_files_extracted(path):
#    fidas1_up = pd.read_excel(path,
#                              header=0, skiprows=range(1,69),
#                              parse_dates=[['date (begin of interval)', 'time (begin of interval)']])

#    fidas1_up.rename(columns={'date (begin of interval)_time (begin of interval)': 'Date'},
#                     inplace=True)  # change the name of the columns
#    fidas1_up = fidas1_up.drop(fidas1_up.columns[1:5], axis=1)  # Delete the 3rd and 4th columns
#    fidas1_up = fidas1_up.drop(fidas1_up.columns[79:162],
#                               axis=1)  # Delete last columns containing accumulated sum of psd
#    fidas1_up.set_index('Date', inplace=True)  # set column 'date' to index
#    fidas1_up = fidas1_up.iloc[:,:-1]
    # Dropping last n rows using drop
#    fidas1_up.drop(fidas1_up.tail(1).index,inplace=True)
#    aux_date = pd.to_datetime(fidas1_up.index, format='%Y-%m-%d %H:%M:%S').strftime('%Y-%d-%m %H:%M:%S')
#    fidas1_up.reset_index(drop=True, inplace=True)
#    fidas1_up.index= pd.to_datetime(aux_date,format='%Y-%m-%d %H:%M:%S')
    #fidas1_up.columns.values[2:80] = list(diameters.columns)
#    return fidas1_up


#path_fidas1_promo = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/Data_fidas_extracted_pdanalyzer/FIDAS_UP/FIDAS_UP/FIDAS1_Sinc.xlsx'
#fidas1_up = read_promo_files_extracted(path_fidas1_promo)
#fidas1_up['Cn'] = fidas1_up.iloc[:, 0:78].sum(axis=1)
#fidas1_up.index = fidas1_up.index - timedelta(seconds=2)  # Substract 2s
#fidas1_up = fidas1_up['2019-10-01 17:00:00':'2019-10-02 07:58:00']

#path_fidas2_promo = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/Data_fidas_extracted_pdanalyzer/FIDAS_DOWN/FIDAS_DOWN/FIDAS2_Sinc.xlsx'
#fidas2_down = read_promo_files_extracted(path_fidas2_promo)
#fidas2_down['Cn'] = fidas2_down.iloc[:, 0:78].sum(axis=1)
#fidas2_down.index = fidas2_down.index + timedelta(seconds=55)  # Add 55s
#fidas2_down = fidas2_down['2019-10-01 17:02:00':'2019-10-02 08:00:00']


#We calculate dlogd
dlogd = [(math.log(diameters.diam_max[idx]* pow(10, -6)) - math.log(diameters.diam_min[idx]* pow(10, -6))) for idx in range(len(diameters))]

#We calculate the mean of PSD in terms of particle number and mass and normalized
psd_fidas1_avg15_10UTC_dlogd, psd_fidas1_avg15_10UTC_dlogd_norm = PSD_mean(psd_fidas1_avg15_10UTC, dlogd,specific_timestep=False)
psd_fidas1_mass_avg15_10UTC_dlogd, psd_fidas1_mass_avg15_10UTC_dlogd_norm = PSD_mean(psd_fidas1_avg15_10UTC_mass, dlogd,specific_timestep=False)

psd_fidas2_avg15_10UTC_dlogd, psd_fidas2_avg15_10UTC_dlogd_norm = PSD_mean(psd_fidas2_avg15_10UTC, dlogd,specific_timestep=False)
psd_fidas2_mass_avg15_10UTC_dlogd, psd_fidas2_mass_avg15_10UTC_dlogd_norm = PSD_mean(psd_fidas2_avg15_10UTC_mass, dlogd,specific_timestep=False)

#We calculate the mean of PSD in terms of particle number and mass and normalized for whole period filtered
psd_fidas1_avg15_dlogd, psd_fidas1_avg15_dlogd_norm = PSD_mean(psd_fidas1_avg15.iloc[:,:-1], dlogd,specific_timestep=False)
psd_fidas1_mass_avg15_dlogd, psd_fidas1_mass_avg15_dlogd_norm = PSD_mean(psd_fidas1_avg15_mass.iloc[:,:-1], dlogd,specific_timestep=False)

psd_fidas2_avg15_dlogd, psd_fidas2_avg15_dlogd_norm = PSD_mean(psd_fidas2_avg15.iloc[:,:-1], dlogd,specific_timestep=False)
psd_fidas2_mass_avg15_dlogd, psd_fidas2_mass_avg15_dlogd_norm = PSD_mean(psd_fidas2_avg15_mass.iloc[:,:-1], dlogd,specific_timestep=False)




#Specific timestep
psd_fidas1_2min_dlogd, psd_fidas1_2min_dlogd_norm = PSD_mean(psd_fidas1_2min.iloc[-2][:-1], dlogd,specific_timestep=True)
psd_fidas1_2min_dlogd_mass, psd_fidas1_2min_dlogd_norm_mass = PSD_mean(psd_fidas1_2min_mass.iloc[-2][:-1], dlogd,specific_timestep=True)
psd_fidas2_2min_dlogd, psd_fidas2_2min_dlogd_norm = PSD_mean(psd_fidas2_2min.iloc[-2][:-1], dlogd,specific_timestep=True)
psd_fidas2_2min_dlogd_mass, psd_fidas2_2min_dlogd_norm_mass = PSD_mean(psd_fidas2_2min_mass.iloc[-2][:-1], dlogd,specific_timestep=True)

psd_fidas1_2min_dlogd, psd_fidas1_2min_dlogd_norm = PSD_mean(psd_fidas1_2min.iloc[30*14][:-1], dlogd,specific_timestep=True)
psd_fidas1_2min_dlogd_mass, psd_fidas1_2min_dlogd_norm_mass = PSD_mean(psd_fidas1_2min_mass.iloc[30*14][:-1], dlogd,specific_timestep=True)
psd_fidas2_2min_dlogd, psd_fidas2_2min_dlogd_norm = PSD_mean(psd_fidas2_2min.iloc[30*14][:-1], dlogd,specific_timestep=True)
psd_fidas2_2min_dlogd_mass, psd_fidas2_2min_dlogd_norm_mass = PSD_mean(psd_fidas2_2min_mass.iloc[30*14][:-1], dlogd,specific_timestep=True)

psd_fidas1_2min_dlogd, psd_fidas1_2min_dlogd_norm = PSD_mean(psd_fidas1_2min.iloc[30*14+46][:-1], dlogd,specific_timestep=True)
psd_fidas1_2min_dlogd_mass, psd_fidas1_2min_dlogd_norm_mass = PSD_mean(psd_fidas1_2min_mass.iloc[30*14+46][:-1], dlogd,specific_timestep=True)
psd_fidas2_2min_dlogd, psd_fidas2_2min_dlogd_norm = PSD_mean(psd_fidas2_2min.iloc[30*14+46][:-1], dlogd,specific_timestep=True)
psd_fidas2_2min_dlogd_mass, psd_fidas2_2min_dlogd_norm_mass = PSD_mean(psd_fidas2_2min_mass.iloc[30*14+46][:-1], dlogd,specific_timestep=True)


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
    plt.plot(dataframe1.index, dataframe1[name_var], '.-', markersize=4, label=(name_var+'_Fidas1'), color='red')
    plt.plot(dataframe2.index, dataframe2[name_var], '.-', markersize=4, label=(name_var+'_Fidas2'), color='blue')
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


path_folder = '/home/Earth/cgonzal6/Documents/Cristina/tests_fidas/fidas_comparation_plots/1oct2019/'
day_name= '1'
plot_variables(psd_fidas1_2min,psd_fidas2_2min,'Cn','(cm⁻³)',1, path_folder, 'Total_cn_particles_'+ day_name+'oct2019.png')
plot_variables(psd_fidas1_2min_mass,psd_fidas2_2min_mass,'Cn_mass','(μgm⁻³)',1, path_folder, 'Total_cn_mass_'+ day_name+'oct2019.png')

plot_correlation(fidas1_up,fidas2_down,'Cn','Cn','(cm⁻³)',path_folder, 'Total_cn_particles_15min_avg_corr_'+ day_name+'oct2019.png')
plot_correlation(psd_mass_fidas1,psd_mass_fidas2,'Cn_mass','Cn_mass','(μgm⁻³)',path_folder, 'Total_cn_mass_15min_avg_corr_'+ day_name+'oct2019.png')

plot_PSD_together_upper_lower(diameters,psd_fidas1_avg15_10UTC_dlogd, psd_fidas2_avg15_10UTC_dlogd, psd_fidas1_avg15_10UTC_dlogd_norm, psd_fidas2_avg15_10UTC_dlogd_norm, psd_fidas1_mass_avg15_10UTC_dlogd, psd_fidas2_mass_avg15_10UTC_dlogd, psd_fidas1_mass_avg15_10UTC_dlogd_norm, psd_fidas2_mass_avg15_10UTC_dlogd_norm, path_folder,'PSD_agrupation_fidas1_and_fidas2_'+ day_name+'oct2019.png')

#Specific timestep
plot_PSD_together_upper_lower(diameters,psd_fidas1_2min_dlogd, psd_fidas2_2min_dlogd, psd_fidas1_2min_dlogd_norm, psd_fidas2_2min_dlogd_norm, psd_fidas1_2min_dlogd, psd_fidas2_2min_dlogd, psd_fidas1_2min_dlogd_norm_mass, psd_fidas2_2min_dlogd_norm_mass, path_folder,'PSD_agrupation_fidas1_and_fidas2_'+ day_name+'1oct2019_0800.png')
plot_PSD_together_upper_lower(diameters,psd_fidas1_2min_dlogd, psd_fidas2_2min_dlogd, psd_fidas1_2min_dlogd_norm, psd_fidas2_2min_dlogd_norm, psd_fidas1_2min_dlogd, psd_fidas2_2min_dlogd, psd_fidas1_2min_dlogd_norm_mass, psd_fidas2_2min_dlogd_norm_mass, path_folder,'PSD_agrupation_fidas1_and_fidas2_'+ day_name+'1oct2019_1404.png')
plot_PSD_together_upper_lower(diameters,psd_fidas1_2min_dlogd, psd_fidas2_2min_dlogd, psd_fidas1_2min_dlogd_norm, psd_fidas2_2min_dlogd_norm, psd_fidas1_2min_dlogd, psd_fidas2_2min_dlogd, psd_fidas1_2min_dlogd_norm_mass, psd_fidas2_2min_dlogd_norm_mass, path_folder,'PSD_agrupation_fidas1_and_fidas2_'+ day_name+'1oct2019_1536.png')

plot_PSD_together_upper_lower(diameters,psd_fidas1_avg15_dlogd, psd_fidas2_avg15_dlogd, psd_fidas1_avg15_dlogd_norm, psd_fidas2_avg15_dlogd_norm, psd_fidas1_mass_avg15_dlogd, psd_fidas2_mass_avg15_dlogd, psd_fidas1_mass_avg15_dlogd_norm, psd_fidas2_mass_avg15_dlogd_norm, path_folder,'PSD_agrupation_fidas1_and_fidas2_'+ day_name+'1oct2019_avg15.png')


path_folder = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/nb_particles/'
plot_total_nb_15min1h2h(psd_fidas1_2min_10UTC,psd_fidas1_2min_10UTC_mass, psd_fidas1_avg15_10UTC ,psd_fidas1_avg15_10UTC_mass,psd_fidas1_avg30_10UTC,psd_fidas1_avg30_10UTC_mass,diameters,'2min_avg','15min_avg','30min_avg','Fidas_1',2,True,False, path_folder, 'fidas1_nb_mass_2min_15min_30min_sinc_period_log_scale')
plot_total_nb_15min1h2h(psd_fidas2_2min_10UTC,psd_fidas2_2min_10UTC_mass, psd_fidas2_avg15_10UTC ,psd_fidas2_avg15_10UTC_mass,psd_fidas2_avg30_10UTC,psd_fidas2_avg30_10UTC_mass,diameters,'2min_avg','15min_avg','30min_avg','Fidas_2',2,True,False, path_folder, 'fidas2_nb_mass_2min_15min_30min_sinc_period_log_scale')




def coef_pearson_between_fidas(fidas1_up,fidas2_down):
    coef_pearson = []
    for i in fidas1_up.columns[9:]:

        dataframe_fidas1 = fidas1_up[i]
        dataframe_fidas2 = fidas2_down[i]

        # We delete nan values because if not we can't apply linear regression
        dataframe_fidas1 = dataframe_fidas1.dropna()
        dataframe_fidas2 = dataframe_fidas2.dropna()

        model = LinearRegression().fit(np.array(dataframe_fidas1).reshape((-1, 1)),
                                       dataframe_fidas2)
        intercept = model.intercept_  # intercept
        slope = (model.coef_).item()  # slope
        corr, _ = pearsonr(dataframe_fidas1, dataframe_fidas2)
        coef_pearson.append(corr)
    return coef_pearson

coef_pearson_2min_10UTC=coef_pearson_between_fidas(psd_fidas1_2min_10UTC,psd_fidas2_2min_10UTC)
coef_pearson_15min_10UTC=coef_pearson_between_fidas(psd_fidas1_avg15_10UTC,psd_fidas2_avg15_10UTC)
coef_pearson_30min_10UTC=coef_pearson_between_fidas(psd_fidas1_avg30_10UTC,psd_fidas2_avg30_10UTC)

coef_pearson_2min_17UTC=coef_pearson_between_fidas(psd_fidas1_2min_17UTC,psd_fidas2_2min_17UTC)
coef_pearson_15min_17UTC=coef_pearson_between_fidas(psd_fidas1_avg15_17UTC,psd_fidas2_avg15_17UTC)
coef_pearson_30min_17UTC=coef_pearson_between_fidas(psd_fidas1_avg30_17UTC,psd_fidas2_avg30_17UTC)

coef_pearson_2min_13UTC=coef_pearson_between_fidas(psd_fidas1_2min_13UTC,psd_fidas2_2min_13UTC)
coef_pearson_15min_13UTC=coef_pearson_between_fidas(psd_fidas1_avg15_13UTC,psd_fidas2_avg15_13UTC)
coef_pearson_30min_13UTC=coef_pearson_between_fidas(psd_fidas1_avg30_13UTC,psd_fidas2_avg30_13UTC)

plt.figure()
plt.plot(coef_pearson_15min_10UTC,label='15min avg 1/10/2019 10UTC- 2/10/2019 8UTC', color='magenta')
plt.plot(coef_pearson_15min_17UTC, label='15min 1/10/2019 17UTC- 2/10/2019 8UTC', color='red')
plt.plot(coef_pearson_15min_13UTC, label='15min 1/10/2019 13UTC- 1/10/2019 17UTC', color='orange')
plt.plot(coef_pearson_30min_10UTC,label='30min avg 1/10/2019 10UTC- 2/10/2019 8UTC', color='blue')
plt.plot(coef_pearson_30min_17UTC,label='30min 1/10/2019 17UTC- 2/10/2019 8UTC', color='green')
plt.plot(coef_pearson_30min_13UTC,label='30min 1/10/2019 13UTC- 1/10/2019 17UTC', color='cyan')
plt.plot(coef_pearson_2min_10UTC,label='2min 1/10/2019 10UTC- 2/10/2019 8UTC', color='black')
plt.plot(coef_pearson_2min_17UTC,label='2min 1/10/2019 17UTC- 2/10/2019 8UTC', color='grey')
plt.plot(coef_pearson_2min_13UTC,label='2min 1/10/2019 13UTC- 1/10/2019 17UTC', color='yellow')

plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.gca().yaxis.set_minor_locator(AutoMinorLocator())
plt.gca().xaxis.set_minor_locator(AutoMinorLocator())
plt.ylabel('Correlation', fontsize=32)
plt.xlabel('Fidas_bin', fontsize=32)
plt.rc('ytick', labelsize=12)
plt.rc('xtick', labelsize=12)
plt.yticks(fontsize=16)
plt.xticks(fontsize=16)
leg = plt.legend(fontsize=18)
# get the lines and texts inside legend box
leg_lines = leg.get_lines()
plt.setp(leg_lines, linewidth=4)

plt.figure()
plt.plot(psd_fidas2_2min.index, psd_fidas2_2min.iloc[:,77])




###N1=lambda*N2
#We calculate lambda for 30min avg for all timesteps and then we calculate the mean
def labda(psd_fidas1_avg30,psd_fidas2_avg30):
    labda=pd.DataFrame()
    j=0
    for i in psd_fidas1_avg30.columns:
        print(i)
        labda[j]=np.array(psd_fidas1_avg30.loc[:,i])/np.array(psd_fidas2_avg30.loc[:,i])
        j=j+1

    labda.index=psd_fidas1_avg30.index
    #labda.replace(np.inf, np.nan, inplace=True)
    return labda

labda_30min_10UTC=(labda(psd_fidas1_avg30_10UTC,psd_fidas2_avg30_10UTC)) #.mean(skipna=True, axis=0)
labda_15min_10UTC=(labda(psd_fidas1_avg15_10UTC,psd_fidas2_avg15_10UTC)) #.mean(skipna=True, axis=0)
labda_2min_10UTC=(labda(psd_fidas1_2min_10UTC,psd_fidas2_2min_10UTC)) #.mean(skipna=True, axis=0)

labda_30min_17UTC=(labda(psd_fidas1_avg30_17UTC,psd_fidas2_avg30_17UTC)) #.mean(skipna=True, axis=0)
labda_15min_17UTC=(labda(psd_fidas1_avg15_17UTC,psd_fidas2_avg15_17UTC)) #.mean(skipna=True, axis=0)
labda_2min_17UTC=(labda(psd_fidas1_2min_17UTC,psd_fidas2_2min_17UTC)) #.mean(skipna=True, axis=0)

labda_30min_13UTC=(labda(psd_fidas1_avg30_13UTC,psd_fidas2_avg30_13UTC)) #.mean(skipna=True, axis=0)
labda_15min_13UTC=(labda(psd_fidas1_avg15_13UTC,psd_fidas2_avg15_13UTC)) #.mean(skipna=True, axis=0)
labda_2min_13UTC=(labda(psd_fidas1_2min_13UTC,psd_fidas2_2min_13UTC)) #.mean(skipna=True, axis=0)

plt.figure()
plt.scatter(labda_2min_10UTC.iloc[:,11],psd_fidas2_2min_10UTC.iloc[:,11],label='2min 1/10/2019 10UTC- 2/10/2019 8UTC', color='black')
# We delete nan values because if not we can't apply linear regression
model = LinearRegression().fit(np.array(labda_2min_10UTC.iloc[:,11].dropna()).reshape((-1, 1)),
                               psd_fidas2_2min_10UTC.iloc[:,11].dropna())
intercept = model.intercept_  # intercept
slope = (model.coef_).item()  # slope
# plot regression line
plt.plot(np.array(labda_2min_10UTC.iloc[:,11].dropna()), slope * np.array(labda_2min_10UTC.iloc[:,11].dropna()) + intercept, color='black', linewidth=2)

plt.scatter(labda_15min_10UTC.iloc[:,11],psd_fidas2_avg15_10UTC.iloc[:,11]*7.5,label='15min 1/10/2019 10UTC- 2/10/2019 8UTC', color='magenta')
# We delete nan values because if not we can't apply linear regression
model = LinearRegression().fit(np.array(labda_15min_10UTC.iloc[:,11].dropna()).reshape((-1, 1)),
                               ((psd_fidas2_avg15_10UTC.iloc[:,11])*7.5).dropna())
intercept = model.intercept_  # intercept
slope = (model.coef_).item()  # slope
# plot regression line
plt.plot(np.array(labda_15min_10UTC.iloc[:,11].dropna()), slope * np.array(labda_15min_10UTC.iloc[:,11].dropna()) + intercept, color='magenta', linewidth=2)

plt.scatter(labda_30min_10UTC.iloc[:,11],psd_fidas2_avg30_10UTC.iloc[:,11]*15,label='30min 1/10/2019 10UTC- 2/10/2019 8UTC', color='blue')
# We delete nan values because if not we can't apply linear regression
model = LinearRegression().fit(np.array(labda_30min_10UTC.iloc[:,11].dropna()).reshape((-1, 1)),
                               ((psd_fidas2_avg30_10UTC.iloc[:,11])*15).dropna())
intercept = model.intercept_  # intercept
slope = (model.coef_).item()  # slope
# plot regression line
plt.plot(np.array(labda_30min_10UTC.iloc[:,11].dropna()), slope * np.array(labda_30min_10UTC.iloc[:,11].dropna()) + intercept, color='blue', linewidth=2)

plt.gca().yaxis.set_minor_locator(AutoMinorLocator())
plt.gca().xaxis.set_minor_locator(AutoMinorLocator())
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.ylabel('Cn_fidas2', fontsize=32)
plt.xlabel('Lambda', fontsize=32)
plt.legend(fontsize=12)
plt.tight_layout()
plt.xlim(0.25,2.1)
plt.ylim(0,45)


plt.figure()
plt.scatter(labda_2min_17UTC.iloc[:,11],psd_fidas2_2min_17UTC.iloc[:,11],label='2min 1/10/2019 17UTC- 2/10/2019 8UTC', color='black')
# We delete nan values because if not we can't apply linear regression
model = LinearRegression().fit(np.array(labda_2min_17UTC.iloc[:,11].dropna()).reshape((-1, 1)),
                               psd_fidas2_2min_17UTC.iloc[:,11].dropna())
intercept = model.intercept_  # intercept
slope = (model.coef_).item()  # slope
# plot regression line
plt.plot(np.array(labda_2min_17UTC.iloc[:,11].dropna()), slope * np.array(labda_2min_17UTC.iloc[:,11].dropna()) + intercept, color='black', linewidth=2)

plt.scatter(labda_15min_17UTC.iloc[:,11],psd_fidas2_avg15_17UTC.iloc[:,11]*7.5,label='15min 1/10/2019 17UTC- 2/10/2019 8UTC', color='magenta')
# We delete nan values because if not we can't apply linear regression
model = LinearRegression().fit(np.array(labda_15min_17UTC.iloc[:,11].dropna()).reshape((-1, 1)),
                               ((psd_fidas2_avg15_17UTC.iloc[:,11])*7.5).dropna())
intercept = model.intercept_  # intercept
slope = (model.coef_).item()  # slope
# plot regression line
plt.plot(np.array(labda_15min_17UTC.iloc[:,11].dropna()), slope * np.array(labda_15min_17UTC.iloc[:,11].dropna()) + intercept, color='magenta', linewidth=2)

plt.scatter(labda_30min_17UTC.iloc[:,11],psd_fidas2_avg30_17UTC.iloc[:,11]*15,label='30min 1/10/2019 17UTC- 2/10/2019 8UTC', color='blue')
model = LinearRegression().fit(np.array(labda_30min_17UTC.iloc[:,11].dropna()).reshape((-1, 1)),
                               ((psd_fidas2_avg30_17UTC.iloc[:,11])*15).dropna())
intercept = model.intercept_  # intercept
slope = (model.coef_).item()  # slope
# plot regression line
plt.plot(np.array(labda_30min_17UTC.iloc[:,11].dropna()), slope * np.array(labda_30min_17UTC.iloc[:,11].dropna()) + intercept, color='blue', linewidth=2)



plt.gca().yaxis.set_minor_locator(AutoMinorLocator())
plt.gca().xaxis.set_minor_locator(AutoMinorLocator())
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.ylabel('Cn_fidas2', fontsize=32)
plt.xlabel('Lambda', fontsize=32)
plt.legend(fontsize=12)
plt.tight_layout()
plt.xlim(0.25,2.1)
plt.ylim(0,45)

plt.figure()
plt.scatter(labda_2min_13UTC.iloc[:,11],psd_fidas2_2min_13UTC.iloc[:,11],label='2min 1/10/2019 13UTC- 1/10/2019 17UTC', color='black')
# We delete nan values because if not we can't apply linear regression
model = LinearRegression().fit(np.array(labda_2min_13UTC.iloc[:,11].dropna()).reshape((-1, 1)),
                               psd_fidas2_2min_13UTC.iloc[:,11].dropna())
intercept = model.intercept_  # intercept
slope = (model.coef_).item()  # slope
# plot regression line
plt.plot(np.array(labda_2min_13UTC.iloc[:,11].dropna()), slope * np.array(labda_2min_13UTC.iloc[:,11].dropna()) + intercept, color='black', linewidth=2)

plt.scatter(labda_15min_13UTC.iloc[:,11],psd_fidas2_avg15_13UTC.iloc[:,11]*7.5,label='15min 1/10/2019 13UTC- 1/10/2019 17UTC', color='magenta')
model = LinearRegression().fit(np.array(labda_15min_13UTC.iloc[:,11].dropna()).reshape((-1, 1)),
                               ((psd_fidas2_avg15_13UTC.iloc[:,11])*7.5).dropna())
intercept = model.intercept_  # intercept
slope = (model.coef_).item()  # slope
# plot regression line
plt.plot(np.array(labda_15min_13UTC.iloc[:,11].dropna()), slope * np.array(labda_15min_13UTC.iloc[:,11].dropna()) + intercept, color='magenta', linewidth=2)

plt.scatter(labda_30min_13UTC.iloc[:,11],psd_fidas2_avg30_13UTC.iloc[:,11]*15,label='30min 1/10/2019 13UTC- 1/10/2019 17UTC', color='blue')
model = LinearRegression().fit(np.array(labda_30min_13UTC.iloc[:,11].dropna()).reshape((-1, 1)),
                               ((psd_fidas2_avg30_13UTC.iloc[:,11])*15).dropna())
intercept = model.intercept_  # intercept
slope = (model.coef_).item()  # slope
# plot regression line
plt.plot(np.array(labda_30min_13UTC.iloc[:,11].dropna()), slope * np.array(labda_30min_13UTC.iloc[:,11].dropna()) + intercept, color='blue', linewidth=2)


plt.gca().yaxis.set_minor_locator(AutoMinorLocator())
plt.gca().xaxis.set_minor_locator(AutoMinorLocator())
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.ylabel('Cn_fidas2', fontsize=32)
plt.xlabel('Lambda', fontsize=32)
plt.legend(fontsize=12)
plt.tight_layout()
plt.xlim(0.25,2.1)
plt.ylim(0,45)


#######
plt.figure()
plt.scatter(labda_2min_10UTC.iloc[:,i],psd_fidas2_2min_10UTC_mass.iloc[:,i],label='2min 1/10/2019 10UTC- 2/10/2019 8UTC', color='black')
# We delete nan values because if not we can't apply linear regression
model = LinearRegression().fit(np.array(labda_2min_10UTC.iloc[:,i].dropna()).reshape((-1, 1)),
                               psd_fidas2_2min_10UTC_mass.iloc[:,i].dropna())
intercept = model.intercept_  # intercept
slope = (model.coef_).item()  # slope
# plot regression line
plt.plot(np.array(labda_2min_10UTC.iloc[:,i].dropna()), slope * np.array(labda_2min_10UTC.iloc[:,i].dropna()) + intercept, color='black', linewidth=2)

plt.scatter(labda_15min_10UTC.iloc[:,i],psd_fidas2_avg15_10UTC_mass.iloc[:,i]*7.5,label='15min 1/10/2019 10UTC- 2/10/2019 8UTC', color='magenta')
# We delete nan values because if not we can't apply linear regression
model = LinearRegression().fit(np.array(labda_15min_10UTC.iloc[:,i].dropna()).reshape((-1, 1)),
                               ((psd_fidas2_avg15_10UTC_mass.iloc[:,i])*7.5).dropna())
intercept = model.intercept_  # intercept
slope = (model.coef_).item()  # slope
# plot regression line
plt.plot(np.array(labda_15min_10UTC.iloc[:,i].dropna()), slope * np.array(labda_15min_10UTC.iloc[:,i].dropna()) + intercept, color='magenta', linewidth=2)

plt.scatter(labda_30min_10UTC.iloc[:,i],psd_fidas2_avg30_10UTC_mass.iloc[:,i]*15,label='30min 1/10/2019 10UTC- 2/10/2019 8UTC', color='blue')
# We delete nan values because if not we can't apply linear regression
model = LinearRegression().fit(np.array(labda_30min_10UTC.iloc[:,i].dropna()).reshape((-1, 1)),
                               ((psd_fidas2_avg30_10UTC_mass.iloc[:,i])*15).dropna())
intercept = model.intercept_  # intercept
slope = (model.coef_).item()  # slope
# plot regression line
plt.plot(np.array(labda_30min_10UTC.iloc[:,i].dropna()), slope * np.array(labda_30min_10UTC.iloc[:,i].dropna()) + intercept, color='blue', linewidth=2)

plt.gca().yaxis.set_minor_locator(AutoMinorLocator())
plt.gca().xaxis.set_minor_locator(AutoMinorLocator())
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.ylabel('Cn_fidas2(microg/m³)', fontsize=32)
plt.xlabel('Lambda', fontsize=32)
plt.legend(fontsize=12)
plt.tight_layout()
plt.xlim(0.25,2.1)
plt.ylim(0,0.7)


plt.figure()
plt.scatter(labda_2min_17UTC.iloc[:,i],psd_fidas2_2min_17UTC_mass.iloc[:,i],label='2min 1/10/2019 17UTC- 2/10/2019 8UTC', color='black')
# We delete nan values because if not we can't apply linear regression
model = LinearRegression().fit(np.array(labda_2min_17UTC.iloc[:,i].dropna()).reshape((-1, 1)),
                               psd_fidas2_2min_17UTC_mass.iloc[:,i].dropna())
intercept = model.intercept_  # intercept
slope = (model.coef_).item()  # slope
# plot regression line
plt.plot(np.array(labda_2min_17UTC.iloc[:,i].dropna()), slope * np.array(labda_2min_17UTC.iloc[:,i].dropna()) + intercept, color='black', linewidth=2)

plt.scatter(labda_15min_17UTC.iloc[:,i],psd_fidas2_avg15_17UTC_mass.iloc[:,i]*7.5,label='15min 1/10/2019 17UTC- 2/10/2019 8UTC', color='magenta')
# We delete nan values because if not we can't apply linear regression
model = LinearRegression().fit(np.array(labda_15min_17UTC.iloc[:,i].dropna()).reshape((-1, 1)),
                               ((psd_fidas2_avg15_17UTC_mass.iloc[:,i])*7.5).dropna())
intercept = model.intercept_  # intercept
slope = (model.coef_).item()  # slope
# plot regression line
plt.plot(np.array(labda_15min_17UTC.iloc[:,i].dropna()), slope * np.array(labda_15min_17UTC.iloc[:,i].dropna()) + intercept, color='magenta', linewidth=2)

plt.scatter(labda_30min_17UTC.iloc[:,i],psd_fidas2_avg30_17UTC_mass.iloc[:,i]*15,label='30min 1/10/2019 17UTC- 2/10/2019 8UTC', color='blue')
model = LinearRegression().fit(np.array(labda_30min_17UTC.iloc[:,i].dropna()).reshape((-1, 1)),
                               ((psd_fidas2_avg30_17UTC_mass.iloc[:,i])*15).dropna())
intercept = model.intercept_  # intercept
slope = (model.coef_).item()  # slope
# plot regression line
plt.plot(np.array(labda_30min_17UTC.iloc[:,i].dropna()), slope * np.array(labda_30min_17UTC.iloc[:,i].dropna()) + intercept, color='blue', linewidth=2)



plt.gca().yaxis.set_minor_locator(AutoMinorLocator())
plt.gca().xaxis.set_minor_locator(AutoMinorLocator())
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.ylabel('Cn_fidas2(microg/m³)', fontsize=32)
plt.xlabel('Lambda', fontsize=32)
plt.legend(fontsize=12)
plt.tight_layout()
plt.xlim(0.25,2.1)
plt.ylim(0,0.7)

plt.figure()
plt.scatter(labda_2min_13UTC.iloc[:,i],psd_fidas2_2min_13UTC_mass.iloc[:,11],label='2min 1/10/2019 13UTC- 1/10/2019 17UTC', color='black')
# We delete nan values because if not we can't apply linear regression
model = LinearRegression().fit(np.array(labda_2min_13UTC.iloc[:,11].dropna()).reshape((-1, 1)),
                               psd_fidas2_2min_13UTC_mass.iloc[:,11].dropna())
intercept = model.intercept_  # intercept
slope = (model.coef_).item()  # slope
# plot regression line
plt.plot(np.array(labda_2min_13UTC.iloc[:,11].dropna()), slope * np.array(labda_2min_13UTC.iloc[:,11].dropna()) + intercept, color='black', linewidth=2)

plt.scatter(labda_15min_13UTC.iloc[:,11],psd_fidas2_avg15_13UTC_mass.iloc[:,11]*7.5,label='15min 1/10/2019 13UTC- 1/10/2019 17UTC', color='magenta')
model = LinearRegression().fit(np.array(labda_15min_13UTC.iloc[:,11].dropna()).reshape((-1, 1)),
                               ((psd_fidas2_avg15_13UTC_mass.iloc[:,11])*7.5).dropna())
intercept = model.intercept_  # intercept
slope = (model.coef_).item()  # slope
# plot regression line
plt.plot(np.array(labda_15min_13UTC.iloc[:,11].dropna()), slope * np.array(labda_15min_13UTC.iloc[:,11].dropna()) + intercept, color='magenta', linewidth=2)

plt.scatter(labda_30min_13UTC.iloc[:,11],psd_fidas2_avg30_13UTC_mass.iloc[:,11]*15,label='30min 1/10/2019 13UTC- 1/10/2019 17UTC', color='blue')
model = LinearRegression().fit(np.array(labda_30min_13UTC.iloc[:,11].dropna()).reshape((-1, 1)),
                               ((psd_fidas2_avg30_13UTC_mass.iloc[:,11])*15).dropna())
intercept = model.intercept_  # intercept
slope = (model.coef_).item()  # slope
# plot regression line
plt.plot(np.array(labda_30min_13UTC.iloc[:,11].dropna()), slope * np.array(labda_30min_13UTC.iloc[:,11].dropna()) + intercept, color='blue', linewidth=2)


plt.gca().yaxis.set_minor_locator(AutoMinorLocator())
plt.gca().xaxis.set_minor_locator(AutoMinorLocator())
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.ylabel('Cn_fidas2(microg/m³)', fontsize=32)
plt.xlabel('Lambda', fontsize=32)
plt.legend(fontsize=12)
plt.tight_layout()
plt.xlim(0.25,2.1)
plt.ylim(0,0.7)




plt.figure()
plt.plot(labda_15min_10UTC.index,labda_15min_10UTC,label='15min avg 1/10/2019 10UTC- 2/10/2019 8UTC', color='magenta')
plt.plot(labda_15min_17UTC.index,labda_15min_17UTC, label='15min 1/10/2019 17UTC- 2/10/2019 8UTC', color='red')
plt.plot(labda_15min_13UTC.index,labda_15min_13UTC, label='15min 1/10/2019 13UTC- 1/10/2019 17UTC', color='orange')
plt.plot(labda_30min_10UTC.index,labda_30min_10UTC,label='30min avg 1/10/2019 10UTC- 2/10/2019 8UTC', color='blue')
plt.plot(labda_30min_17UTC.index,labda_30min_17UTC,label='30min 1/10/2019 17UTC- 2/10/2019 8UTC', color='green')
plt.plot(labda_30min_13UTC.index,labda_30min_13UTC,label='30min 1/10/2019 13UTC- 1/10/2019 17UTC', color='cyan')
plt.plot(labda_2min_10UTC.index, labda_2min_10UTC,label='2min 1/10/2019 10UTC- 2/10/2019 8UTC', color='black')
plt.plot(labda_2min_17UTC.index,labda_2min_17UTC,label='2min 1/10/2019 17UTC- 2/10/2019 8UTC', color='grey')
plt.plot(labda_2min_13UTC.index,labda_2min_13UTC,label='2min 1/10/2019 13UTC- 1/10/2019 17UTC', color='yellow')





###Crel=(c1-c2)/c1
#We calculate Crel for 30min avg for all timesteps and then we calculate the mean
def crel(psd_fidas1_avg30,psd_fidas2_avg30):
    crela=pd.DataFrame()
    for i in psd_fidas1_avg30.columns[9:69]:
        crela[i]=(np.array(psd_fidas1_avg30.iloc[:,i])-np.array(psd_fidas2_avg30.iloc[:,i]))/(np.array(psd_fidas1_avg30.iloc[:,i]))

    crela.index=psd_fidas1_avg30.index
    #labda.replace(np.inf, np.nan, inplace=True)
    return crela

crel_30min = (crel(psd_fidas1_avg30, psd_fidas2_avg30)).mean(skipna=True, axis=0)
crel_15min=(crel(psd_fidas1_avg15,psd_fidas2_avg15)).mean(skipna=True, axis=0)
plt.figure()
plt.plot(crel_30min,label='30min avg 1/10/2019 10UTC- 2/10/2019 8UTC', color='blue')
plt.plot(crel_15min,label='15min avg 1/10/2019 10UTC- 2/10/2019 8UTC', color='magenta')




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
    plt.ylabel((i+'_Fidas2'),fontsize=18)
    plt.xlabel((i+'_Fidas1'),fontsize=18)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.tight_layout()
    fig.set_size_inches(16, 10)

