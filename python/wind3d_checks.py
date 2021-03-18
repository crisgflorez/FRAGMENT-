from Open_netcdf_files import open_datalogger_netcdf
#from filters1b_sonics3d import filters1b_sonics3d
from collections import OrderedDict
import pandas as pd
import numpy as np
import datetime
from datetime import datetime
from datetime import timedelta
#from wind_direction_mean_functions import wind_components, wind_direction, mean_sdir, hor_wspd
import matplotlib.pyplot as plt
import matplotlib.dates as md
import itertools
from itertools import groupby
from operator import itemgetter
import seaborn as sns
from matplotlib.ticker import AutoMinorLocator

path_folder = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/3D_sonics/'
Freq = '20L'
dat_nb = 2  # dat_nb=1 refers to datalogger1 and dat_nb=2 refers to datalogger2

path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/3dsonics/u.nc'  # Path where it is u file
u = open_datalogger_netcdf(path, Freq, dat_nb)
#u = u['2019-09-06 00:00:00':'2019-09-07 00:00:00']
u = u.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
#plt.plot(u.index, u['u01'], '.-', markersize=2, label='u01_original', color='red')
#plt.plot(u.index, u['u03'], '.-', markersize=2, label='u03_original', color='blue')
#plt.ylim(-40,40)
#plt.ylabel('u (m/s)', fontsize=20)
#plt.tick_params(axis='both', size=20)
#u.describe(include='all')
#boxplot = u.boxplot(column=['u01','u03'])
#boxplot.set_ylabel('(m/s)', fontsize=18)
#boxplot.tick_params(axis='both', size=18)

#Tests with percerntiles to filter the data
#Q1 = u.quantile(0.25)
#Q3 = u.quantile(0.75)
#IQR = Q3 - Q1
#u.quantile([.95,.05,.97,.03,.98,.02,.99,.01])

#nb_tot_u_ori=u.shape[0]
#percent_nan_u01=100*u['u01'].isna().sum()/u.shape[0]
#percent_nan_u03=100*u['u03'].isna().sum()/u.shape[0]

#u_filtered_P99P1=u.copy()
#u_filtered_P99P1.u01[((u.u01 < u.quantile(.01).iloc[0]) | (u.u01 > u.quantile(.99).iloc[0]))]=np.nan
#u_filtered_P99P1.u03[((u.u03 < u.quantile(.01).iloc[1]) | (u.u03 > u.quantile(.99).iloc[1]))]=np.nan

#u_filtered_RIQ=u.copy()
#u_filtered_RIQ.u01[((u.u01 < (Q1[0] - 1.5 * IQR[0])) |(u.u01 > (Q3[0] + 1.5 * IQR[0])))]=np.nan
#u_filtered_RIQ.u03[((u.u03 < (Q1[1] - 1.5 * IQR[1])) |(u.u03 > (Q3[1] + 1.5 * IQR[1])))]=np.nan

#plt.plot(u_filtered_P99P1.index, u_filtered_P99P1['u01'], '.-', markersize=2, label='u01_filtered_P99P1', color='red')
#plt.plot(u_filtered_P99P1.index, u_filtered_P99P1['u03'], '.-', markersize=2, label='u03_filtered_P99P1', color='blue')
#plt.ylabel('u (m/s)', fontsize=20)
#plt.tick_params(axis='both', size=20)

path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/3dsonics/v.nc'  # Path where it is v file
v = open_datalogger_netcdf(path, Freq, dat_nb)
#v = v['2019-09-06 00:00:00':'2019-09-07 00:00:00']
v = v.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
#plt.plot(v.index, v['v01'], '.-', markersize=2, label='v01_original', color='red')
#plt.plot(v.index, v['v03'], '.-', markersize=2, label='v03_original', color='blue')
#plt.ylim(-40,40)
#plt.ylabel('v (m/s)', fontsize=20)
#v.describe(include='all')
#boxplot = v.boxplot(column=['v01','v03'])
#boxplot.set_ylabel('(m/s)', fontsize=18)
#boxplot.tick_params(axis='both', size=18)

path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/3dsonics/w.nc'  # Path where it is w file
w = open_datalogger_netcdf(path, Freq, dat_nb)
w = w.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
#plt.plot(w.index, w['w01'], '.-', markersize=2, label='w01_original', color='red')
#plt.plot(w.index, w['w03'], '.-', markersize=2, label='w03_original', color='blue')
#plt.ylabel('w (m/s)', fontsize=20)
#plt.ylim(-7.5,7.5)
#w.describe(include='all')
#boxplot = w.boxplot(column=['w01','w03'])
#boxplot.set_ylabel('(m/s)', fontsize=18)
#boxplot.tick_params(axis='both', size=18)

path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/3dsonics/tson.nc'  # Path where it is the sonic temperature file
tson = open_datalogger_netcdf(path, Freq, dat_nb)
tson = tson.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
#plt.plot(tson.index, tson['tson01'], '.-', markersize=2, label='tson01_original', color='red')
#plt.plot(tson.index, tson['tson03'], '.-', markersize=2, label='tson03_original', color='blue')
##plt.ylabel('tson (ºC)', fontsize=20)
#tson.describe(include='all')
#boxplot = tson.boxplot(column=['tson01','tson03'])
#boxplot.set_ylabel('(ºC)', fontsize=18)
#boxplot.tick_params(axis='both', size=18)

#We look for the timestamps when all the variables are nan, first at 3m and then at 1m
#timestamp_nan=[]
#timestamp_nan.append((u[u['u03'].isna()].index).difference(u[u['u01'].isna()].index))
#timestamp_nan.append((u[u['u01'].isna()].index).difference(u[u['u03'].isna()].index))
#We save timestamps in which at one level the value was a nan but not in the other height
#all_nan_timestamps=timestamp_nan[0].append(timestamp_nan[1])
#del timestamp_nan

#We put a nan in u01, v01, w01 and tson01 when at 3m there was a nan
#u.loc[all_nan_timestamps]=np.nan
#v.loc[all_nan_timestamps]=np.nan
#w.loc[all_nan_timestamps]=np.nan
#tson.loc[all_nan_timestamps]=np.nan



#path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/3dsonics/diag.nc'  # Path where it is the sonic temperature file
#diag = open_datalogger_netcdf(path, Freq, dat_nb)
#diag = diag.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
#diag = diag['2019-09-06 00:00:00':'2019-09-07 00:00:00']
#plt.plot(diag.index, diag.diag03, color='blue')
#plt.yticks(fontsize=16)
#plt.xticks(fontsize=16)
#plt.ylabel('diag', fontsize=20)
#plt.grid()
#plt.minorticks_on()

#Percentage of flagged values
#per_flag_val_=100*((u.u01.iloc[np.where((diag.diag01!=0) )]).dropna()).shape[0]/u.shape[0]

plt.plot(u.index,u.u03, color='red')
plt.ylim(-40,40)
#We look for the timestamps when there are flags
all_flag_timestamps=(((diag.diag03.iloc[np.where((diag.diag03!=0) )]).dropna()).index).union(((diag.diag01.iloc[np.where((diag.diag01!=0) )]).dropna()).index)
all_flag_timestamps=(set(all_flag_timestamps))


del diag
u.loc[all_flag_timestamps] = np.nan
v.loc[all_flag_timestamps] = np.nan
w.loc[all_flag_timestamps] = np.nan
tson.loc[all_flag_timestamps] = np.nan



plt.plot(u.index,u.u03, color='blue')


plt.plot(u.index,u.u01, color='red')
plt.plot(u_filt, u_filt.u01, color ='blue')


v.loc[all_flag_timestamps]=np.nan
w.loc[all_flag_timestamps]=np.nan

u['diag03']=diag.diag03
groups = u.groupby('diag03')
for name, group in groups:
    plt.plot(group.index, group.u03, marker='.', linestyle='', markersize=2, label=name)

plt.ylim(-40,40)
plt.legend(title='diag03',markerscale=9, fontsize=20)

plt.plot(u.index[np.where(u.diag01==0)],u.diag01.iloc[np.where(u.diag01==0)])


per_nan_u01=100*(u['u01'].isna().sum())/(u.shape[0])
per_nan_u03=100*(u['u03'].isna().sum())/(u.shape[0])
u['diag01']=diag.diag01
u['diag03']=diag.diag03
per_nan_diag01=100*(diag['diag01'].isna().sum())/(diag.shape[0])
per_nan_diag03=100*(diag['diag03'].isna().sum())/(diag.shape[0])
per_nan_v01=100*(v['v01'].isna().sum())/(v.shape[0])
per_nan_v03=100*(v['v03'].isna().sum())/(v.shape[0])
per_nan_w01=100*(w['w01'].isna().sum())/(w.shape[0])
per_nan_w03=100*(w['w03'].isna().sum())/(w.shape[0])
per_nan_tson01=100*(tson['tson01'].isna().sum())/(tson.shape[0])
per_nan_tson03=100*(tson['tson03'].isna().sum())/(tson.shape[0])
timestamp_nan_diag01 = diag['diag01'].isna()
timestamp_nan_diag03 = diag['diag03'].isna()
timestamp_nan_u01 = u['u01'].isna()
timestamp_nan_u03 = u['u03'].isna()




diag_nan = diag.diag01[timestamp_nan_diag01]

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

def plot_variables(dataframe1,name_var1,ylabe,x, path_folder,name_plot):
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    hours, dateFmt, xlocator = type_plot(x)
    fig, ax3 = plt.subplots()
    #plt.scatter(L01.index, L01, label='L at 1m', marker='.',s=2, color='red')
    #plt.scatter(L03.index, L03, label='L at 3m', marker='.',s=2, color='orange')
    plt.plot(dataframe1.index, dataframe1[name_var1], '.-', markersize=2, label=(name_var1), color='red')
    #plt.plot(dataframe1.index, dataframe1[name_var2], '.-', markersize=2, label=(name_var2), color='blue')
    #plt.plot(dataframe.index, L03, '.-', markersize=2, label='L at 3m', color='orange')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    #plt.legend(framealpha=1, frameon=True, fontsize=28, markerscale=4)
    #plt.rc('ytick', labelsize=36)
    #plt.rc('xtick', labelsize=36)
    # plt.title('Info')
    plt.ylabel(ylabe,fontsize=32)
    #plt.xlabel('Time')
    #plt.grid(b=True, which='major', color='k', linestyle='-')
    #plt.grid(b=True, which='minor', color='grey', linestyle='--')
    #ax3.yaxis.set_minor_locator(AutoMinorLocator())
    #plt.xticks(rotation=30)
    #ax3.set_xlim(dataframe1.index[0], dataframe1.index[len(dataframe1.index)-1])
    #ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    #ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    #ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    #plt.tight_layout()
    #fig.set_size_inches(16, 10)
    #fig.savefig(path_folder + name_plot)




nb_tot_w_ori=w.shape[0]
percent_nan_w01=100*w['w01'].isna().sum()/w.shape[0]
percent_nan_w03=100*w['w03'].isna().sum()/w.shape[0]

Q1 = w.quantile(0.25)
Q3 = w.quantile(0.75)
IQR = Q3 - Q1
print(IQR)
percent_extremes_w01=100*(w.w01[((w.w01 < (Q1[0] - 1.5 * IQR[0])) |(w.w01 > (Q3[0] + 1.5 * IQR[0])))].shape[0])/w.shape[0]
percent_abovp95_w01=100*(w.w01[((w.w01 < (w.w01.quantile([.05]))) |(w.w01 > w.w01.quantile([.95])))].shape[0]/w.shape[0]
w.quantile(['.95'])
w_filtered=w.copy()
w_filtered.w01[((w.w01 < (Q1[0] - 1.5 * IQR[0])) |(w.w01 > (Q3[0] + 1.5 * IQR[0])))]=np.nan
plt.plot(w.index, w['w01'], '.-', markersize=2, label='w01_filtered', color='red')


path_folder = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/3D_sonics/'
plot_variables(tson,'tson01','tson03','tson(ºC)',2, path_folder,'tson_original_whole_campaign.png')
fig4, ax4 = plt.subplots()
ax4.set_title('Hide Outlier Points')
ax4.boxplot(tson, showfliers=False)
tson.quantile([.95, .97, .98])


Q1 = w.quantile(0.25)
Q3 = w.quantile(0.75)
IQR = Q3 - Q1
print(IQR)

plot_variables(w,'w01','w03','w (m/s)',2, path_folder,'w_original_whole_campaign.png')

def open_sonics3d_lev1a():
    ############## NETCDF FILES DATALOGGER 2 ################################
    # We specify the frequency of the data (for 3dsonics is '20L' #every 0.02 seconds) and the path where we have the netcdf files
    Freq = '20L'
    dat_nb = 2  # dat_nb=1 refers to datalogger1 and dat_nb=2 refers to datalogger2
    #path = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/netcdf_files/tson.nc'  # Path where it is the sonic temperature file
    path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1a/3dsonics/tson.nc'  # Path where it is the sonic temperature file
    tson = open_datalogger_netcdf(path, Freq, dat_nb)
    #tson = tson['2019-09-06 00:00:00':'2019-09-07 00:00:00']
    tson = tson.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
    #sonics3d_tson01_mean = tson.tson01.mean()
    #sonics3d_tson03_mean = tson.tson03.mean()

    #path = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/netcdf_files/u.nc'  # Path where it is u file
    path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1a/3dsonics/u.nc'  # Path where it is u file
    u = open_datalogger_netcdf(path, Freq, dat_nb)
    #u = u['2019-09-06 00:00:00':'2019-09-07 00:00:00']
    u = u.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

    #path = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/netcdf_files/v.nc'  # Path where it is v file
    path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1a/3dsonics/v.nc'  # Path where it is v file
    v = open_datalogger_netcdf(path, Freq, dat_nb)
    #v = v['2019-09-06 00:00:00':'2019-09-07 00:00:00']
    v = v.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

    #path = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/netcdf_files/w.nc'  # Path where it is w file
    path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1a/3dsonics/w.nc'  # Path where it is w file
    w = open_datalogger_netcdf(path, Freq, dat_nb)
    #w = w['2019-09-06 00:00:00':'2019-09-07 00:00:00']
    w = w.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

    days_campaign = list(OrderedDict.fromkeys(list(u.index.day)))
    initial_time = u.index[0]
    end_time = initial_time + timedelta(days=1) - timedelta(seconds=0.02)
    sonics3d = list(range(len(days_campaign)))
    for i in range(len(days_campaign)):
        print(i)
        print(initial_time)
        print(end_time)
        sonics3d[i] = pd.concat(
            [u[initial_time:end_time], v[initial_time:end_time], w[initial_time:end_time],
             tson[initial_time:end_time]],
            axis=1)
        initial_time = end_time + timedelta(seconds=0.02)
        end_time = end_time + timedelta(days=1)

    del u, v, w, tson
    return sonics3d, days_campaign

sonics3d, days_campaign = open_sonics3d_lev1a()
del sonics3d, sonics3d_tson03_mean, sonics3d_tson01_mean



def filter_sonics3d_lev1b(sonics3d, sonics3d_tson01_mean, sonics3d_tson03_mean, days_campaign):
    sonics3d_filtered = list(range(len(days_campaign)))
    for i in range(len(days_campaign)):
        print(i)
        sonics3d_filtered[i] = filters1b_sonics3d(sonics3d[i], sonics3d_tson01_mean, sonics3d_tson03_mean)

    return sonics3d_filtered


def filters1b_sonics3d(sonics3d,sonics3d_tson01_mean,sonics3d_tson03_mean, declination):
    """Here we change the components of the wind and apply correction for declination"""
    #If y=1 means we delete the extreme values if not y=0
    y=0

    #v component of CSAT3B is in reality u component of the wind
    #u component of CSAT3B is in reality -v component of the wind
    sonics3d.columns = ['v01', 'v03', 'u01', 'u03', 'w01', 'w03','tson01', 'tson03']

    #According to general convention positive v wind is from the south. So we need to change the sign of v
    sonics3d['v01'] = -sonics3d['v01']
    sonics3d['v03'] = -sonics3d['v03']

    if declination == True:
        # We calculate the wind direction from u and v components of 3d sonics 50hz
        sdir_01 = wind_direction(sonics3d, 'u01', 'v01')
        wspd_hor_01 = hor_wspd(sonics3d, 'u01', 'v01')
        sdir_03 = wind_direction(sonics3d, 'u03', 'v03')
        wspd_hor_03 = hor_wspd(sonics3d, 'u03', 'v03')
        sonics3d_sdir = pd.concat([sdir_01, wspd_hor_01, sdir_03, wspd_hor_03], axis=1)
        sonics3d_sdir.columns = ['sdir01', 'wspd_hor_01', 'sdir03', 'wspd_hor_03']
        del sdir_01, wspd_hor_01, sdir_03, wspd_hor_03

        # Coordinates of meteorological tower in Morocco Latitude: 29,82511ºN Longitude: 5.87356ºW .
        ### Declination correction using IGRF (1590-2024) for 01/09/2019 = 1.09° W  changing by  0.14° E per year
        ### Declination ºE is considered as positive, means that the magnetic north is on the right of the true north. True north= 360º - declination
        ### Declination ºW is considered as negative, means that the magnetic north is on the left of the true north. True north= 0º + declination
        ### We want to have our wind direction data referred to true north. So, true north must be 0ºN. We apply the declination correction using IGFR (1590-2024),
        ### Our 1.09º is 0º in the true north system, 2.09º is 1.09º in the true north system ... Wind direction corrected = (our wind direction - 1.09º)
        ### if wind direction corrected is < 0 we add 360º
        sonics3d_sdir['sdir01'] = sonics3d_sdir['sdir01'] - 1.09
        sonics3d_sdir['sdir01'] = np.where((sonics3d_sdir['sdir01'] < 0), (sonics3d_sdir['sdir01'] + 360), sonics3d_sdir['sdir01'])
        sonics3d_sdir['sdir03'] = sonics3d_sdir['sdir03'] - 1.09
        sonics3d_sdir['sdir03'] = np.where((sonics3d_sdir['sdir03'] < 0), (sonics3d_sdir['sdir03'] + 360), sonics3d_sdir['sdir03'])


        # We recalculate the wind components after declination correction
        wind_comp_01= wind_components(sonics3d_sdir.wspd_hor_01, sonics3d_sdir.sdir01)
        sonics3d['v01'] = wind_comp_01['V']
        sonics3d['u01'] = wind_comp_01['U']
        wind_comp_03= wind_components(sonics3d_sdir.wspd_hor_03, sonics3d_sdir.sdir03)
        sonics3d['v03'] = wind_comp_03['V']
        sonics3d['u03'] = wind_comp_03['U']
        del wind_comp_01, wind_comp_03

    return sonics3d


sonics3d, days_campaign = open_sonics3d_lev1a()
sonics3d_filtered = filter_sonics3d_lev1b(sonics3d, sonics3d_tson01_mean, sonics3d_tson03_mean, days_campaign, False)
del sonics3d, sonics3d_tson03_mean, sonics3d_tson01_mean

sonics3d_filtered_original = sonics3d_filtered[0].copy(deep=True)

time_window=5 #5min time window, also called L
initial_time = sonics3d_filtered[0].index[0]
end_time = initial_time + timedelta(minutes=time_window)

subset = (sonics3d_filtered[0].u01[initial_time: end_time]).copy(deep=True)
index_total_spikes=[]
index_total_no_spikes=[]

for i in range(len(sonics3d_filtered[0])-len(subset)):
    mean_subset = subset.mean(skipna=True) #We calculate the mean of the elements inside L (the time window)
    #print(mean_subset)
    std_subset = subset.std(skipna=True, ddof=0) #We calculate the standard deviation of the elements inside L
    #print(std_subset)

    index_possible_spike=[]
    for i, idx in enumerate(subset.index): #We loop all the elements inside L interval
        if (subset[i]>(mean_subset+std_subset*3.5)) or (subset[i]<(mean_subset-std_subset*3.5)):
            print('possible spike'+str(idx))
            index_possible_spike.append(i)

    if len(index_possible_spike)>0: #We perform the following calculations only if there are some possible spikes
        index_consecutive = []
        count_consecutive = []
        for k, g in groupby(enumerate(index_possible_spike), lambda x: x[0] - x[1]):
            group = (map(itemgetter(1), g))
            group = list(map(int, group))
            #print(group)
            index_consecutive.append(group) #indexes of potential spikes based on whether they are consecutive
            count_consecutive.append(len(group)) #number of consecutive indexes in each group


        index_no4consec =[idx for idx, x in enumerate(count_consecutive) if x < 4 ] #these cases are considered as spikes because there are less than 3 consecutive values
        if len(index_no4consec)>0: #In case there are spikes, we record them
            spikes_dates=[]
            for ind in index_no4consec:
                index_spike= index_consecutive[ind]
                subset.iloc[index_spike] = np.nan
                spikes_dates.append(subset.index[index_spike])

            spikes_dates = list(itertools.chain(*spikes_dates))
            index_total_spikes.append(spikes_dates)

            subset = subset.interpolate(method='linear')
            sonics3d_filtered[0].u01.loc[spikes_dates]=subset.loc[spikes_dates]
            print(spikes_dates)

        index_4consec =[idx for idx, x in enumerate(count_consecutive) if x > 3 ] #It is 4 because when 4 or more consecutive points are detected, they are not considered spikes and are not replaced
        if len(index_4consec)>0: #In case there are 4 or more consecutive values considered as a possible spikes, we record them
            no_spikes_dates=[]
            for ind in index_4consec:
                index_no_spike= index_consecutive[ind]
                no_spikes_dates.append(subset.index[index_no_spike])

            no_spikes_dates = list(itertools.chain(*no_spikes_dates))
            index_total_no_spikes.append(no_spikes_dates)

    initial_time = initial_time + timedelta(seconds=0.02)
    end_time = end_time + timedelta(seconds=0.02)
    subset = (sonics3d_filtered[0].u01[initial_time: end_time]).copy(deep=True)
    print(initial_time)






time_window=20 #5min time window, also called L
init_time = sonics3d_filtered[0].index[0]
endi_time = init_time + timedelta(minutes=time_window)


plt.plot(sonics3d_filtered_original.loc[init_time:endi_time].index, sonics3d_filtered_original.loc[init_time:endi_time].u01, color='blue')
plt.plot(sonics3d_filtered[0].loc[init_time:endi_time].index, sonics3d_filtered[0].loc[init_time:endi_time].u01, color='red')
plt.ylabel('u01')

if
values_no_spikes=
subset_test.loc[indices] = np.nan


    ranges.append((group[0], group[-1]))

    indices = subset.index[np.where((subset.u01>(mean_subset.u01+std_subset.u01*3.5)) | (subset.u01<(mean_subset.u01-std_subset.u01*3.5)))]




for i in range(len(sonics3d_filtered[0])):
    subset = sonics3d_filtered[0][initial_time: end_time]
    mean_subset = subset.mean(skipna=True)
    print(mean_subset)
    std_subset = subset.std(skipna=True, ddof=0)
    print(std_subset)

    indices = subset.index[np.where((subset.u01>(mean_subset.u01+std_subset.u01*3.5)) | (subset.u01<(mean_subset.u01-std_subset.u01*3.5)))]
    print(indices)
    subset.loc[indices] = np.nan

    initial_time = initial_time + timedelta(seconds=0.02)
    end_time = initial_time + timedelta(seconds=0.02)



subset_test=subset.copy()
subset_test.loc[indices] = np.nan



subset_test = subset_test.interpolate(method='linear')

time_dif=[]
for i in range(len(indices)-1):
    time_dif.append(indices[i+1]-indices[i])





plt.plot(subset.index, subset.u01)
plt.hlines(mean_subset.u01,subset.index[0], subset.index[-1])
plt.hlines((mean_subset.u01+std_subset.u01*3.5),subset.index[0], subset.index[-1])
plt.hlines((mean_subset.u01-std_subset.u01*3.5),subset.index[0], subset.index[-1])
for i in subset.index:
    subset.loc[i]




plt.plot(sonics3d_filtered[0].index, sonics3d_filtered[0].u01)





v01 = pd.DataFrame()
v03 = pd.DataFrame()
for i in range(len(sonics3d_filtered)):
    v03=pd.concat([v03,sonics3d_filtered[i].v03])
    #u03=pd.concat([u03,sonics3d_filtered[i].u03])
v03.columns=['v03']

plt.plot(tson.index, tson.tson01)
dateFmt = md.DateFormatter('%d%b')
xlocator = md.HourLocator(byhour=[12])
hours = md.DayLocator(interval=1)  # mark every day at 00min
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.gca().set_xlim(v03.index[0], v01.index[len(v03.index) - 1])
plt.xticks(rotation=30)
plt.gca().xaxis.set_major_formatter(dateFmt)
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
plt.ylabel('tson', fontsize=32)
plt.rc('ytick', labelsize=12)
plt.rc('xtick', labelsize=12)

