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

#x = 1 #This means opening data from datalogger 1. Time resolution = 1s
#x = 2 #This means opening data from datalogger 2. Time resolution = 0.02 s (50Hz)

def data_choice():
    if x==1:
        Freq='1S' #every second
        # Open netcdf file from datalogger 1
        # List of instruments connected to datalogger 1: rtd_temp, barometer, logger, radiometer, raingauge, temp_RH, 2dsonics, reflectometers
        instrument = '/2dsonics/'
        # List of variables: t, p015, battan, tan, battlog, tlog, rswin, rswout, trad, rlwin, radout, prec, t005, rh005,  wspd, sdir,  smcv, smch1, smch2,
        lev = '/lev1b'
        path = "/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized" + lev + instrument + nc_name + '.nc'

    else:
        Freq='20L' #every 0.02 seconds
        # Open netcdf file from datalogger 2
        # List of instruments connected to datalogger 2: 3dsonics
        instrument = '/3dsonics/'
        # List of variables: u, v, w, tson, diag
        lev = '/lev1a'
        path = "/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized" + lev + instrument + nc_name + '.nc'
    return path, Freq



def open_ntcdf():

    #Open netcdf file
    f = nc(path, "r", format="NETCDF4")

    #First examination of the netcdf file
    f.variables

    for ncvar_name in f.variables:
        # List of name, units and shape of the variables in the netcdf file
        print(ncvar_name, f.variables[ncvar_name].units, f.variables[ncvar_name].shape)


    #Saving the metadata of time
    time_metadata = f.variables['time']
    if x==1:
        time_start = time_metadata.getncattr('units')[14:34]
    else:
        time_start = time_metadata.getncattr('units')[26:48]

    #Accessing data from time, latitude, longitude and altitude
    time = ma.getdata(f.variables['time'][:])
    date_time = pd.date_range(time_start, periods= time.shape[0], tz='UTC', freq=Freq) #this is for datalogger2  time resolution = 0.02s
    latitude = ma.getdata(f.variables['latitude'][:])
    longitude = ma.getdata(f.variables['longitude'][:])
    altitude = ma.getdata(f.variables['altitude'][:])

    #We construct a dataframe with datetime and main variables of the netcdf file
    dataframe=pd.DataFrame()
    dataframe['date_time']=date_time

    for idx, ncvar_name in enumerate(list(f.variables)[5:]):
        ncvar = f.variables[ncvar_name][:]
        # Removing the mask
        ncvar = ma.getdata(ncvar)
        dataframe[ncvar_name]=ncvar

    dataframe = dataframe.set_index('date_time', inplace=False)  # setting column 'date' as index column
    #Close the netcdf file
    f.close()

    return dataframe

x=2
nc_name='tson'
path, Freq = data_choice()
tson = open_ntcdf()
nc_name='u'
path, Freq = data_choice()
u = open_ntcdf()
nc_name='v'
path, Freq = data_choice()
v = open_ntcdf()
nc_name='w'
path, Freq = data_choice()
w = open_ntcdf()
sonics3d_original = pd.concat([u, v, w, tson], axis=1)
sonics3d_original = sonics3d_original.replace(-9999, np.nan) #dataframe 3d sonics
del u,v,w,tson

#We create a function to calculate the components of wind from wind speed and wind direction
def wind_components(wspd,sdir):
    wind_comp = pd.DataFrame()
    #wspd an sdir are dataframes
    seno =np.sin(np.radians(sdir))
    coseno =np.cos(np.radians(sdir))
    wind_comp['U']=-wspd*seno
    wind_comp['V']=-wspd*coseno
    return wind_comp

#We create a function to calculate the wind direction from components u and v
def wind_direction(wind_comp_daily,comp_u,comp_v):
    wind_dir = (np.degrees(np.arctan2(wind_comp_daily[comp_u], wind_comp_daily[comp_v])))+ 180
    return wind_dir

#We create a function to perform the wind direction 15min mean
def mean_sdir(wind_comp):
    #For wind direction we CAN'T apply directly the mean because we are averaging angles. That's why we first calculate the average for each wind component and then we calculate the mean wind direction
    wind_comp_mean= wind_comp.resample('15min').mean()
    wind_dir_mean_004= wind_direction(wind_comp_mean,'U_004','V_004')
    wind_dir_mean_008= wind_direction(wind_comp_mean,'U_008','V_008')
    wind_dir_mean_02= wind_direction(wind_comp_mean,'U_02','V_02')
    wind_dir_mean_05= wind_direction(wind_comp_mean,'U_05','V_05')
    wind_dir_mean_10= wind_direction(wind_comp_mean,'U_10','V_10')
    sdir_mean = pd.concat([wind_dir_mean_004,wind_dir_mean_008,wind_dir_mean_02,wind_dir_mean_05,wind_dir_mean_10],axis=1)
    sdir_mean.columns = ['sdir004','sdir008','sdir02','sdir05','sdir10']
    return sdir_mean

#We create a function to calculate horizontal wind speed from u and v
def hor_wspd(sonics3d,comp_u,comp_v):
    hor_wspd = np.sqrt((sonics3d[comp_u])**2+(sonics3d[comp_v])**2)
    return hor_wspd

def filters1b_sonics3d(sonics3d):
    #If y=1 means we delete the extreme values if not y=0
    y=1

    #v component of CSAT3B is in reality u component of the wind
    #u component of CSAT3B is in reality v component of the wind
    sonics3d.columns = ['v01', 'v03', 'u01', 'u03', 'w01', 'w03','tson01', 'tson03']

    #According to general convention positive v wind is from the south. So we need to change the sign of v
    sonics3d['v01'] = -sonics3d['v01']
    sonics3d['v03'] = -sonics3d['v03']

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

    '''
    # We recalculate the wind components after declination correction in two steps because of memory issues
    sonics3d_sdir_part1 = sonics3d_sdir.loc['2019-09-02 00:00:00':'2019-09-16 23:59:59']
    wind_comp_01_part1 = wind_components(sonics3d_sdir_part1.wspd_hor_01, sonics3d_sdir_part1.sdir01)
    sonics3d_sdir_part2 = sonics3d_sdir.loc['2019-09-17 00:00:00':'2019-10-01 23:59:59']
    wind_comp_01_part2 = wind_components(sonics3d_sdir_part2.wspd_hor_01, sonics3d_sdir_part2.sdir01)
    wind_comp_01=wind_comp_01_part1.append(wind_comp_01_part2)
    sonics3d['v01'] = wind_comp_01['V']
    sonics3d['u01'] = wind_comp_01['U']
    del wind_comp_01, wind_comp_01_part1 ,wind_comp_01_part2

    wind_comp_03_part1 = wind_components(sonics3d_sdir_part1.wspd_hor_03, sonics3d_sdir_part1.sdir03)
    wind_comp_03_part2 = wind_components(sonics3d_sdir_part2.wspd_hor_03, sonics3d_sdir_part2.sdir03)
    wind_comp_03=wind_comp_03_part1.append(wind_comp_03_part2)
    sonics3d['v03'] = wind_comp_03['V']
    sonics3d['u03'] = wind_comp_03['U']
    del wind_comp_03, sonics3d_sdir, wind_comp_03_part1 ,wind_comp_03_part2
    '''
    wind_comp_01= wind_components(sonics3d_sdir.wspd_hor_01, sonics3d_sdir.sdir01)
    sonics3d['v01'] = wind_comp_01['V']
    sonics3d['u01'] = wind_comp_01['U']
    wind_comp_03= wind_components(sonics3d_sdir.wspd_hor_03, sonics3d_sdir.sdir03)
    sonics3d['v03'] = wind_comp_03['V']
    sonics3d['u03'] = wind_comp_03['U']

    sonics3d['tson01_rest'] = sonics3d['tson01'] - sonics3d.tson01.mean()
    sonics3d['tson03_rest'] = sonics3d['tson03'] - sonics3d.tson03.mean()
    if (y==1):
        ###Limits for u,v and w
        sonics3d['w01'] = np.where(((sonics3d['w01'] < -7.5) | (sonics3d['w01'] > 7.5)), np.nan, sonics3d['w01'])
        sonics3d['w03'] = np.where(((sonics3d['w03'] < -7.5) | (sonics3d['w03'] > 7.5)), np.nan, sonics3d['w03'])

        sonics3d['u01'] = np.where(((sonics3d['u01'] < -40) | (sonics3d['u01'] > 40)), np.nan, sonics3d['u01'])
        sonics3d['u03'] = np.where(((sonics3d['u03'] < -40) | (sonics3d['u03'] > 40)), np.nan, sonics3d['u03'])

        sonics3d['v01'] = np.where(((sonics3d['v01'] < -40) | (sonics3d['v01'] > 40)), np.nan, sonics3d['v01'])
        sonics3d['v03'] = np.where(((sonics3d['v03'] < -40) | (sonics3d['v03'] > 40)), np.nan, sonics3d['v03'])

        sonics3d['tson01'] = np.where(((sonics3d['tson01_rest'] >20) | (sonics3d['tson01_rest'] <-20)), np.nan, sonics3d['tson01'])
        sonics3d['tson03'] = np.where(((sonics3d['tson03_rest'] > 20) | (sonics3d['tson03_rest'] < -20)), np.nan,sonics3d['tson03'])

    return sonics3d


dust_events_start_psd =['2019-09-04 18:00:00', '2019-09-06 15:00:00', '2019-09-17 19:00:00', '2019-09-19 16:00:00','2019-09-26 15:00:00','2019-09-29 16:00:00']
dust_events_end_psd =['2019-09-04 23:00:00', '2019-09-06 17:00:00', '2019-09-18 04:00:00', '2019-09-19 20:00:00','2019-09-26 18:00:00','2019-09-29 19:00:00']

interval_of_study_start_psd = dust_events_start_psd[nb_dust_event]
interval_of_study_end_psd = dust_events_end_psd[nb_dust_event]

date_time_s = (datetime.strptime(interval_of_study_start_psd, "%Y-%m-%d %H:%M:%S")) - timedelta(
    minutes=15)  # 15min in advance compared to the interval of psd
date_time_e = (datetime.strptime(interval_of_study_end_psd, "%Y-%m-%d %H:%M:%S")) - timedelta(
    seconds=1)  # 1s less compared to the interval of psd
interval_of_study_start = date_time_s.strftime("%Y-%m-%d %H:%M:%S")
interval_of_study_end = date_time_e.strftime("%Y-%m-%d %H:%M:%S")

for nb_dust_event in range(1):#range(len(dust_events_start_psd)):

    sonics3d = sonics3d_original.loc[interval_of_study_start:interval_of_study_end]

    sonics3d =filters1b_sonics3d(sonics3d)

    #We calculate the horizontal wind from u and v components
    sonics3d['wspd01']=np.sqrt(sonics3d['u01']**2+sonics3d['v01']**2)
    sonics3d['wspd03']=np.sqrt(sonics3d['u03']**2+sonics3d['v03']**2)

    #We do a 15-min average
    sonics3d_avg15min = sonics3d.resample('15min', label='right').mean() #from 00:00:00.00 to 00:14:59.98 we assign 00:15:00

    def first_rotation(sonics3d_avg15min, sonics3d):
        sonics3d_first_rotation = pd.DataFrame()

        theta_1m = np.arctan2(sonics3d_avg15min.v01, sonics3d_avg15min.u01)
        theta_1m.loc[theta_1m.index[-1]+1] = np.nan #We need to add a nan in the last timestep to later propagate the theta_1m until the last value
        theta_1m = theta_1m.resample('20L').pad() #pad method: propagate last valid observation forward to next valid
        theta_1m = theta_1m[:-1]
        theta_3m = np.arctan2(sonics3d_avg15min.v03, sonics3d_avg15min.u03)
        theta_3m.loc[theta_3m.index[-1]+1] = np.nan #We need to add a nan in the last timestep to later propagate the theta_1m until the last value
        theta_3m = theta_3m.resample('20L').pad()
        theta_3m = theta_3m[:-1]

        sonics3d_first_rotation['u01'] = sonics3d.u01*np.cos(theta_1m)+sonics3d.v01*np.sin(theta_1m)
        sonics3d_first_rotation['v01'] = -sonics3d.u01*np.sin(theta_1m)+sonics3d.v01*np.cos(theta_1m)
        sonics3d_first_rotation['w01'] = sonics3d.w01

        sonics3d_first_rotation['u03'] = sonics3d.u03*np.cos(theta_3m)+sonics3d.v03*np.sin(theta_3m)
        sonics3d_first_rotation['v03'] = -sonics3d.u03*np.sin(theta_3m)+sonics3d.v03*np.cos(theta_3m)
        sonics3d_first_rotation['w03'] = sonics3d.w03
        return sonics3d_first_rotation

    def second_rotation(sonics3d_avg15min, sonics3d_first_rotation, sonics3d_first_rotation_avg15min):
        sonics3d_second_rotation = pd.DataFrame()

        phi_1m = np.arctan2(sonics3d_avg15min.w01, sonics3d_first_rotation_avg15min.u01)
        phi_1m.loc[phi_1m.index[-1]+1]=np.nan #We need to add a nan in the last timestep to later propagate the theta_1m until the last value
        phi_1m = phi_1m.resample('20L').pad()  # pad method: propagate last valid observation forward to next valid
        phi_1m = phi_1m[:-1]
        phi_3m = np.arctan2(sonics3d_avg15min.w03, sonics3d_first_rotation_avg15min.u03)
        phi_3m.loc[phi_3m.index[-1] + 1] = np.nan  # We need to add a nan in the last timestep to later propagate the theta_1m until the last value
        phi_3m = phi_3m.resample('20L').pad()
        phi_3m = phi_3m[:-1]

        sonics3d_second_rotation['u01'] = sonics3d_first_rotation.u01*np.cos(phi_1m)+sonics3d_first_rotation.w01*np.sin(phi_1m)
        sonics3d_second_rotation['v01'] = sonics3d_first_rotation.v01
        sonics3d_second_rotation['w01'] = -sonics3d_first_rotation.u01*np.sin(phi_1m)+sonics3d_first_rotation.w01*np.cos(phi_1m)

        sonics3d_second_rotation['u03'] = sonics3d_first_rotation.u03*np.cos(phi_3m)+sonics3d_first_rotation.w03*np.sin(phi_3m)
        sonics3d_second_rotation['v03'] = sonics3d_first_rotation.v03
        sonics3d_second_rotation['w03'] = -sonics3d_first_rotation.u03*np.sin(phi_3m)+sonics3d_first_rotation.w03*np.cos(phi_3m)
        return sonics3d_second_rotation


    sonics3d_first_rotation = first_rotation()
    sonics3d_first_rotation_avg15min = sonics3d_first_rotation.resample('15min', label='right').mean()  # from 00:00:00.00 to 00:14:59.98
    sonics3d_second_rotation = second_rotation()
    sonics3d_second_rotation_avg15min = sonics3d_second_rotation.resample('15min', label='right').mean()  # from 00:00:00.00 to 00:14:59.98
    sonics3d_second_rotation['tson01'] = sonics3d['tson01']
    sonics3d_second_rotation['tson03'] = sonics3d['tson01']


x=1
nc_name = 'wspd'
path, Freq = data_choice()
wspd = open_ntcdf()
wspd = wspd.replace(-9999, np.nan)
nc_name = 'sdir'
path, Freq = data_choice()
sdir = open_ntcdf()
sdir = sdir.replace(-9999, np.nan)

sdir = sdir.loc['2019-09-17 00:00:00':'2019-09-19 23:59:59']
wspd = wspd.loc['2019-09-17 00:00:00':'2019-09-19 23:59:59']

#We do a 15-min average
wspd_avg15min = wspd.resample('15min').mean() #from 00:00:00.00 to 00:14:59.98
#We add in the same dataframe the 2d and 3d sonics
wspd_avg15min = pd.concat([wspd_avg15min,sonics3d_avg15min.wspd01,sonics3d_avg15min.wspd03], axis=1)


#We calculate the wind components for each height at 1s resolution
wind_comp_004=wind_components(wspd.wspd004,sdir.sdir004)
wind_comp_008=wind_components(wspd.wspd008,sdir.sdir008)
wind_comp_02=wind_components(wspd.wspd02,sdir.sdir02)
wind_comp_05=wind_components(wspd.wspd05,sdir.sdir05)
wind_comp_10=wind_components(wspd.wspd10,sdir.sdir10)

wind_comp = pd.concat([wind_comp_004,wind_comp_008,wind_comp_02,wind_comp_05,wind_comp_10], axis=1)
wind_comp.columns=['U_004','V_004','U_008','V_008','U_02','V_02','U_05','V_05','U_10','V_10']
del wind_comp_02, wind_comp_008, wind_comp_004, wind_comp_10, wind_comp_05
sdir_avg15min = mean_sdir(wind_comp) #We calculate 15min avg wind direction of 2 sonics


#We calculate the 15min average wind direction with 3d sonics
sdir_mean_01 = wind_direction(sonics3d_avg15min, 'u01', 'v01')
sdir_mean_03 = wind_direction(sonics3d_avg15min, 'u03', 'v03')
sdir_avg15min = pd.concat([sdir_avg15min, sdir_mean_01,sdir_mean_03], axis=1)
sdir_avg15min.columns = ['sdir004','sdir008', 'sdir02','sdir05','sdir10','sdir01','sdir03']
del sdir_mean_03, sdir_mean_01, wind_comp

################################### EDDY COVARIANCE METHOD TO CALCULATE FRICTION VELOCITY##########################################
#function cov of python calculate the covariance by dividing per n-1 instead of n
#when there is a nan automatically cov deletes that pair of data
#min_periods=30000 makes that the covariance is only calculated when there are at least 10min of data. If this not happen then it is written a nan
u01w01 = sonics3d_second_rotation.groupby(pd.Grouper(freq='15Min')).apply(lambda x: x['u01'].cov(x['w01'],min_periods=30000))
u03w03 = sonics3d_second_rotation.groupby(pd.Grouper(freq='15Min')).apply(lambda x: x['u03'].cov(x['w03'],min_periods=30000))
friction_velocity_1m= (abs(u01w01))**(1/2)
friction_velocity_3m= (abs(u03w03))**(1/2)

#Linear extrapolation to calculate friction velocity at surface
#u*(z=1)=a*1+u*0
#u*(z=3)=a*3+u*0
#u*0=u(z=1)-a   u*0=u(Z=3)-3a  -->  a= [u(z=3) - u(z=1)]/2
a = (friction_velocity_3m - friction_velocity_1m)/2
friction_velocity_surface=friction_velocity_1m-a
#friction_velocity_3m_surface=friction_velocity_3m-3*a

########################### L CALCULATION FROM EDDY COVARIANCE ##############################
w01T01 = sonics3d_second_rotation.groupby(pd.Grouper(freq='15Min')).apply(lambda x: x['tson01'].cov(x['w01'],min_periods=30000))
w03T03 = sonics3d_second_rotation.groupby(pd.Grouper(freq='15Min')).apply(lambda x: x['tson03'].cov(x['w03'],min_periods=30000))
g=9.8
k=0.4
L01=-(sonics3d_avg15min.tson01*(friction_velocity_1m)**3)/(k*g*w01T01)
L03=-(sonics3d_avg15min.tson03*(friction_velocity_3m)**3)/(k*g*w03T03)

#stability=z/L  We calculate stability parameter z/L taking into account L at 3m
stability=pd.DataFrame()
stability['0.4m']= 0.4/L03
stability['0.8m']= 0.8/L03
stability['2m']= 2/L03
stability['5m']= 5/L03
stability['10m']= 10/L03

########## LAW OF THE WALL  METHOD TO CALCULATE FRICTION VELOCITY ##########################################
#Stull, 1988
#To estimate the mean wind speed <U> as a function of height. z. above the ground, we
#speculate that the following variables are relevant: surface stress (represented by the friction velocity. u*),
# and surface roughness (represented by the aerodynamic roughness length, zo)'
#Upon applying Buckingham Pi Theory:
#<U> = (u * / k) * [ln(z / z0) - psi_m(z/L)]
#<U> = (u*/k)*[ln(z)-psi_m(z/L)]-(u*/k)*lnz0=A*[ln(z)-psi_m(z/L)]+B
#u*=k*A
#z0=exp(-B/A)
#where psi_m
# for z/L>0 is -4.7*z/L
# for z/L<0 is 2*np.log((1+x)/2)+np.log((1+x**2)/2)-2*(np.arctan(x))+np.pi/2 where x=(1-(15z/L))1/4  #Paulson, 1970

def stab_function(stability, height):
    psi_m=[]

    for item in stability[height]:
        if item>0:   #stable (L > 0)
            result= -4.7*item

        else:   # neutral (L -> infinity) and unstable (L < 0)  u=u*/k* [ln(z/z0)-psi_m]
            x=(1-(15*item))**(1/4)
            result=2*np.log((1+x)/2)+np.log((1+x**2)/2)-2*(np.arctan(x))+np.pi/2  #Paulson 1970

        psi_m.append(result)
    return psi_m

psi_m=pd.DataFrame()
psi_m['0.4m']= stab_function(stability, '0.4m')
psi_m['0.8m']=stab_function(stability, '0.8m')
psi_m['2m']=stab_function(stability, '2m')
psi_m['5m']=stab_function(stability, '5m')
psi_m['10m']=stab_function(stability, '10m')
psi_m.index= friction_velocity_1m.index

heights=[0.4, 0.8, 2, 5, 10]
log_heights=np.log(heights)
#Phi=lnz - psi_m
phi=pd.DataFrame()
phi['0.4m']= log_heights[0]-psi_m['0.4m']
phi['0.8m']= log_heights[1]-psi_m['0.8m']
phi['2m']= log_heights[2]-psi_m['2m']
phi['5m']= log_heights[3]-psi_m['5m']
phi['10m']= log_heights[4]-psi_m['10m']

def friction_vel_law_wall(phi, wspd_avg15min):
    friction_vel_law=[]
    z0=[]
    ##<U> = (u * / k) * [ln(z / z0) - psi_m]
    for i in range(len(phi)):
        if i==138:
            u_star=np.nan
            z_length=np.nan
            friction_vel_law.append(u_star)
            z0.append(z_length)
        else:
            x = np.array(phi.iloc[i, ]).reshape((-1, 1))
            y = wspd_avg15min.iloc[i,0:5]
            model = LinearRegression().fit(x, y)
            intercept=model.intercept_  # intercept
            slope= (model.coef_).item()  # slope
            k=0.4 #Von karman constant
            u_star=k*slope
            z_length=np.exp(-intercept/slope)
            friction_vel_law.append(u_star)
            z0.append(z_length)
    return friction_vel_law, z0

friction_vel_law, z0 = friction_vel_law_wall(phi, wspd_avg15min)
friction_vel_law= pd.Series(friction_vel_law)
friction_vel_law.index= friction_velocity_1m.index

friction_velocity_ECandLW=pd.concat([friction_velocity_1m, friction_velocity_3m,friction_velocity_surface,friction_vel_law], axis=1)
friction_velocity_ECandLW.columns=['u*_1m','u*_3m','u*_surf','u*_LW']




profile3d=sonics3d_avg15min.mean(axis=0)

#sonics2d = wspd.loc['2019-09-06 00:00:00':'2019-09-06 23:59:59']
#sonics2d=sonics2d.replace(-9999, np.nan)  #dataframe 2dsonics
#sonics2d_2s=sonics2d.asfreq(freq='2S') #we remove repeated values. Frequency every 2seconds
#sonics2d_avg15min = sonics2d.resample('15min').mean()
profile2d=sonics2d_avg15min.mean(axis=0)


#We calculate bar errors sqrt(random uncertainty²+accuracy²)
sonics2d_std15min = sonics2d.resample('15min').std()  #Standard deviation n-1
sonics2d_count15min = sonics2d.resample('15min').count() #Count the non nan values
sonics2d_tstudent15min = sonics2d_count15min.applymap(lambda x: (stats.t.ppf(0.95, x-1)/math.sqrt(x))) #tstudent n-1
sonics2d_uncert_ale15min = sonics2d_std15min*sonics2d_tstudent15min #random uncertainty
sonics2d_uncert15min = ((sonics2d_uncert_ale15min)**2+(0.01)**2)
sonics2d_uncert15min =sonics2d_uncert15min**(1/2) #total uncertainty

sonics3d_std15min = sonics3d.resample('15min').std()  #Standard deviation n-1
sonics3d_count15min = sonics3d.resample('15min').count() #Count the non nan values
sonics3d_tstudent15min = sonics3d_count15min.applymap(lambda x: (stats.t.ppf(0.95, x-1)/math.sqrt(x))) #tstudent n-1
sonics3d_uncert_ale15min = sonics3d_std15min*sonics3d_tstudent15min #random uncertainty
sonics3d_uncert15min = ((sonics3d_uncert_ale15min)**2+(0.00001)**2)
sonics3d_uncert15min =sonics3d_uncert15min**(1/2) #total uncertainty

del sonics2d_tstudent15min, sonics2d_uncert_ale15min
#We select the 15-min periods with wind above 6m/s at 2m height
#sonic2d_avg_above6=sonics2d_avg15min[sonics2d_avg15min['wspd02'] > 6]
#sonic2d_avg_above6_6_14 = sonic2d_avg_above6.loc['2019-09-06 06:00:00':'2019-09-06 14:00:00']
#sonic2d_avg_above6_14_20 = sonic2d_avg_above6.loc['2019-09-06 14:00:00':'2019-09-06 20:00:00']
#profile2d_above6 = sonic2d_avg_above6.mean(axis=0)
#profile2d_above6_6_14 = sonic2d_avg_above6_6_14.mean(axis=0)
#profile2d_above6_14_20 = sonic2d_avg_above6_14_20.mean(axis=0)

#sonic3d_avg_above6=sonics3d_avg15min[sonics2d_avg15min['wspd02'] > 6]
#sonic3d_avg_above6_6_14 = sonic3d_avg_above6.loc['2019-09-06 06:00:00':'2019-09-06 14:00:00']
#sonic3d_avg_above6_14_20 = sonic3d_avg_above6.loc['2019-09-06 14:00:00':'2019-09-06 20:00:00']
#profile3d_above6 = sonic3d_avg_above6.mean(axis=0)
#profile3d_above6_6_14 = sonic3d_avg_above6_6_14.mean(axis=0)
#profile3d_above6_14_20 = sonic3d_avg_above6_14_20.mean(axis=0)

#We select the 15-min periods with wind above 5m/s at 2m height
sonic2d_avg_above5 = sonics2d_avg15min[sonics2d_avg15min['wspd02'] > 5]
sonics2d_uncert15min_above5 = sonics2d_uncert15min[sonics2d_avg15min['wspd02'] > 5]
sonic2d_avg_above5_6_14 = sonic2d_avg_above5.loc['2019-09-06 06:00:00':'2019-09-06 14:00:00']
sonic2d_uncert_above5_6_14 = sonics2d_uncert15min_above5.loc['2019-09-06 06:00:00':'2019-09-06 14:00:00']
sonic2d_avg_above5_14_20 = sonic2d_avg_above5.loc['2019-09-06 14:00:00':'2019-09-06 20:00:00']
sonic2d_uncert_above5_14_20 = sonics2d_uncert15min_above5.loc['2019-09-06 14:00:00':'2019-09-06 20:00:00']
profile2d_above5 = sonic2d_avg_above5.mean(axis=0)
profile2d_above5_uncert = sonics2d_uncert15min_above5.mean(axis=0)
profile2d_above5_6_14 = sonic2d_avg_above5_6_14.mean(axis=0)
profile2d_above5_6_14_uncert = sonic2d_uncert_above5_6_14.mean(axis=0)
profile2d_above5_14_20 = sonic2d_avg_above5_14_20.mean(axis=0)
profile2d_above5_14_20_uncert = sonic2d_uncert_above5_14_20.mean(axis=0)

sonic3d_avg_above5=sonics3d_avg15min[sonics2d_avg15min['wspd02'] > 5]
sonics3d_uncert15min_above5 = sonics3d_uncert15min[sonics2d_avg15min['wspd02'] > 5]
sonic3d_avg_above5_6_14 = sonic3d_avg_above5.loc['2019-09-06 06:00:00':'2019-09-06 14:00:00']
sonic3d_uncert_above5_6_14 = sonics3d_uncert15min_above5.loc['2019-09-06 06:00:00':'2019-09-06 14:00:00']
sonic3d_avg_above5_14_20 = sonic3d_avg_above5.loc['2019-09-06 14:00:00':'2019-09-06 20:00:00']
sonic3d_uncert_above5_14_20 = sonics3d_uncert15min_above5.loc['2019-09-06 14:00:00':'2019-09-06 20:00:00']
profile3d_above5 = sonic3d_avg_above5.mean(axis=0)
profile3d_above5_uncert = sonics3d_uncert15min_above5.mean(axis=0)
profile3d_above5_6_14 = sonic3d_avg_above5_6_14.mean(axis=0)
profile3d_above5_6_14_uncert = sonic3d_uncert_above5_6_14.mean(axis=0)
profile3d_above5_14_20 = sonic3d_avg_above5_14_20.mean(axis=0)
profile3d_above5_14_20_uncert = sonic3d_uncert_above5_14_20.mean(axis=0)
heights_2d= [0.4, 0.8, 2, 5, 10]
heights_3d=[1, 3]

def wind_profile():
    ###Plot whole period
    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    #plt.plot(profile2d_above6, heights_2d, '.-',markersize=10, label='2d sonics 15-min time periods wspd > 6 m/s at 2m ')
    plt.plot(profile2d_above5, heights_2d, '.-', color ='blue', markersize=10, label='2d sonics 15-min time periods wspd > 5 m/s at 2m ')
    # Draw the plot with error bars
    plt.errorbar(profile2d_above5, heights_2d, xerr = profile2d_above5_uncert, yerr=None, capsize=5)
    #plt.plot(profile3d_above6[6:8], heights_3d, '.-',markersize=10, label='3d sonics 15-min time periods wspd > 6 m/s at 2m ')
    plt.plot(profile3d_above5[6:8], heights_3d, '.-', color='orange',markersize=10, label='3d sonics 15-min time periods wspd > 5 m/s at 2m ')
    plt.errorbar(profile3d_above5[6:8], heights_3d, xerr = profile3d_above5_uncert[6:8], yerr=None, capsize=5)
    plt.yscale('log')
    plt.xlim(0, 10)
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=1)
    plt.rc('ytick', labelsize=13)
    #plt.title('15-min time periods when wspd > 6 m/s at 2m ')
    plt.xlabel('Wind (m/s)', fontsize=16)
    plt.ylabel('Z (m)', fontsize=16)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.tight_layout()
    fig.set_size_inches(16, 10)


    #Plot 2 subperiods First: from 6 to 14h Second: from 14 to 20h.
    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    #plt.plot(profile2d_above6_6_14, heights_2d, '.-',markersize=10, label='2d sonics 15-min time periods wspd > 6 m/s at 2m (6-14h)')
    #plt.plot(profile2d_above6_14_20, heights_2d, '.-',markersize=10, label='2d sonics 15-min time periods wspd > 6 m/s at 2m (14-20h)')
    #plt.plot(profile3d_above6_6_14[6:8], heights_3d, '.-',markersize=10, label='3d sonics 15-min time periods wspd > 6 m/s at 2m (6-14h)')
    #plt.plot(profile3d_above6_14_20[6:8], heights_3d, '.-',markersize=10, label='3d sonics 15-min time periods wspd > 6 m/s at 2m (14-20h) ')
    plt.plot(profile2d_above5_6_14, heights_2d, '.-', color='blue', markersize=10, label='2d sonics 15-min time periods wspd > 5 m/s at 2m (6-14h)')
    plt.errorbar(profile2d_above5_6_14, heights_2d, xerr = profile2d_above5_6_14_uncert , yerr=None, color='blue', capsize=5)
    plt.plot(profile2d_above5_14_20, heights_2d, '.-', color= 'green', markersize=10, label='2d sonics 15-min time periods wspd > 5 m/s at 2m (14-20h)')
    plt.errorbar(profile2d_above5_14_20, heights_2d, xerr = profile2d_above5_14_20_uncert , yerr=None, color= 'green', capsize=5)
    plt.plot(profile3d_above5_6_14[6:8], heights_3d, '.-', color ='brown', markersize=10, label='3d sonics 15-min time periods wspd > 5 m/s at 2m (6-14h)')
    plt.errorbar(profile3d_above5_6_14[6:8], heights_3d, xerr = profile3d_above5_6_14_uncert[6:8] , yerr=None, color ='brown', capsize=5)
    plt.plot(profile3d_above5_14_20[6:8], heights_3d, '.-', color='pink', markersize=10, label='3d sonics 15-min time periods wspd > 5 m/s at 2m (14-20h) ')
    plt.errorbar(profile3d_above5_14_20[6:8], heights_3d, xerr = profile3d_above5_14_20_uncert[6:8] , yerr=None,color='pink', capsize=5)

    #plt.plot(profile2d, heights_2d, '.-',markersize=10, label='2d sonics 15-min time periods whole day')
    #plt.plot(profile3d[6:8], heights_3d, '.-',markersize=10, label='3d sonics 15-min time periods whole day')
    plt.xlim(0, 10)
    plt.yscale('log')
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=1)
    plt.rc('ytick', labelsize=13)
    #plt.title('15-min time periods when wspd > 6 m/s at 2m ')
    plt.xlabel('Wind (m/s)', fontsize=16)
    plt.ylabel('Z (m)', fontsize=16)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.tight_layout()
    fig.set_size_inches(16, 10)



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

def plot_fluxesandL():
    ####Obukhov length
    ###Heights: 1m and 3m
    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    #plt.scatter(L01.index, L01, label='L at 1m', marker='.',s=2, color='red')
    #plt.scatter(L03.index, L03, label='L at 3m', marker='.',s=2, color='orange')
    plt.plot(L01.index, L01, '.-', markersize=2, label='L at 1m', color='red')
    plt.plot(L03.index, L03, '.-', markersize=2, label='L at 3m', color='orange')
    plt.plot(L03.index, (L03+L01)/2, '.-', markersize=2, label='L average', color='blue')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('Obukhov length (L)',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(sonics3d.index[0], sonics3d.index[len(sonics3d.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    plt.tight_layout()
    fig.set_size_inches(16, 10)

    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    #plt.scatter(friction_velocity_1m.index, friction_velocity_1m, label='u* at 1m', marker='.',s=2, color='red')
    #plt.scatter(friction_velocity_3m.index, friction_velocity_3m, label='u* at 3m', marker='.',s=2, color='orange')
    plt.plot(friction_velocity_1m.index, friction_velocity_1m, '.-', markersize=2, label='u* at 1m', color='red')
    plt.plot(friction_velocity_3m.index, friction_velocity_3m, '.-', markersize=2, label='u* at 3m', color='orange')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('Friction velocity (m/s)',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(sonics3d.index[0], sonics3d.index[len(sonics3d.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    plt.tight_layout()
    fig.set_size_inches(16, 10)

    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    #plt.scatter(w01T01.index, w01T01, label='Heat flux at 1m', marker='.',s=2, color='red')
    #plt.scatter(w03T03.index, w03T03, label='Heat flux at 3m', marker='.',s=2, color='orange')
    plt.plot(w01T01.index, w01T01, '.-', markersize=2, label='Heat flux at 1m', color='red')
    plt.plot(w03T03.index, w03T03, '.-', markersize=2, label='Heat flux at 3m', color='orange')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('Heat flux (mK/s)',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(sonics3d.index[0], sonics3d.index[len(sonics3d.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    plt.tight_layout()
    fig.set_size_inches(16, 10)

    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    #plt.scatter(w01T01.index, w01T01, label='Heat flux at 1m', marker='.',s=2, color='red')
    #plt.scatter(w03T03.index, w03T03, label='Heat flux at 3m', marker='.',s=2, color='orange')
    plt.plot(stability01.index, stability01, '.-', markersize=2, label='z/L at 1m', color='red')
    plt.plot(stability01.index, 1/((L01+L03)/2), '.-', markersize=2, label='z/Lmean at 1m', color='blue')
    plt.plot(stability03.index, stability03, '.-', markersize=2, label='z/L at 3m', color='orange')
    plt.plot(stability01.index, 3/((L01+L03)/2), '.-', markersize=2, label='z/Lmean at 3m', color='purple')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('z/L',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(sonics3d.index[0], sonics3d.index[len(sonics3d.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    plt.tight_layout()
    fig.set_size_inches(16, 10)


def plot_3dsonic_50hz(sonics3d):
    ####3dsonic --> W component
    ###Heights: 1m and 3m
    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    plt.scatter(sonics3d.index, sonics3d['v01'], label='v01 at 1m', marker='.',s=2)
    plt.scatter(sonics3d.index, sonics3d['v03'], label='v03 at 3m', marker='.',s=2)
    #plt.plot(sonics3d.index, sonics3d['u01'], '.-', markersize=2, label='u01 at 1m')
    #plt.plot(sonics3d.index, sonics3d['u03'], '.-', markersize=2, label='u03 at 3m')
    plt.ylim(-20, 40) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('Wind (m/s)',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(sonics3d.index[0], sonics3d.index[len(sonics3d.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    ax2 = ax3.twinx()
    mn, mx = ax3.get_ylim()
    ax2.set_ylim(mn * 3600 / 1000, mx * 3600 / 1000)
    ax2.set_yticks(np.linspace(mn, mx * 3600 / 1000, 7))
    ax2.set_ylabel('Wind (km/h)',fontsize=16)
    #plt.tight_layout()
    #fig.set_size_inches(16, 10)

def plot_3dsonic(sonics3d_avg15min,sonics3d_first_rotation_avg15min, sonics3d_second_rotation_avg15min):
    ####3dsonic --> W component
    ###Heights: 1m and 3m
    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    #plt.scatter(datalogger1.index, datalogger1['w01'], label='w01 at 1m', marker='.',s=2)
    plt.plot(sonics3d_avg15min.index, sonics3d_avg15min['w01'], '.-', markersize=2, label='15-min avg w01 at 1m')
    #plt.scatter(datalogger1.index, datalogger1['w03'], label='w03 at 3m', marker='.',s=2)
    plt.plot(sonics3d_avg15min.index, sonics3d_avg15min['w03'], '.-', markersize=2, label='15-min avg w03 at 3m')
    plt.plot(sonics3d_second_rotation_avg15min.index, sonics3d_second_rotation_avg15min['w01'], '.-', markersize=2, label='Second rotation 15-min avg w01 at 1m')
    plt.plot(sonics3d_second_rotation_avg15min.index, sonics3d_second_rotation_avg15min['w03'], '.-', markersize=2, label='Second rotation 15-min avg w03 at 3m')
    #plt.ylim(-10, 10) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('Wind (m/s)',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(sonics3d_avg15min.index[0], sonics3d_avg15min.index[len(sonics3d_avg15min.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    ax2 = ax3.twinx()
    mn, mx = ax3.get_ylim()
    ax2.set_ylim(mn * 3600 / 1000, mx * 3600 / 1000)
    ax2.set_yticks(np.linspace(mn, mx * 3600 / 1000, 7))
    ax2.set_ylabel('Wind (km/h)',fontsize=16)
    plt.tight_layout()
    fig.set_size_inches(16, 10)

    ####3dsonic --> U component
    ###Heights: 1m and 3m
    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    plt.plot(sonics3d_avg15min.index, sonics3d_avg15min['u01'], '.-', markersize=2, label='15-min avg u01 at 1m')
    plt.plot(sonics3d_avg15min.index, sonics3d_avg15min['u03'], '.-', markersize=2, label='15-min avg u03 at 3m')
    plt.plot(sonics3d_first_rotation_avg15min.index, sonics3d_first_rotation_avg15min['u01'], '.-', markersize=2,label='First rotation 15-min avg u01 at 1m')
    plt.plot(sonics3d_first_rotation_avg15min.index, sonics3d_first_rotation_avg15min['u03'], '.-', markersize=2,label='First rotation 15-min avg u03 at 3m')
    plt.plot(sonics3d_second_rotation_avg15min.index, sonics3d_second_rotation_avg15min['u01'], '.-', markersize=2,label='Second rotation 15-min avg u01 at 1m')
    plt.plot(sonics3d_second_rotation_avg15min.index, sonics3d_second_rotation_avg15min['u03'], '.-', markersize=2,label='Second rotation 15-min avg u03 at 3m')

    #plt.scatter(datalogger1.index, datalogger1['u01'], label='u01 at 1m', marker='.',s=2)
    #plt.scatter(datalogger1.index, datalogger1['u03'], label='u03 at 3m', marker='.',s=2)
    plt.ylim(-20, 40) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('Wind (m/s)',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(sonics3d_avg15min.index[0], sonics3d_avg15min.index[len(sonics3d_avg15min.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    ax2 = ax3.twinx()
    mn, mx = ax3.get_ylim()
    ax2.set_ylim(mn * 3600 / 1000, mx * 3600 / 1000)
    ax2.set_yticks(np.linspace(mn, mx * 3600 / 1000, 7))
    ax2.set_ylabel('Wind (km/h)',fontsize=16)
    plt.tight_layout()
    fig.set_size_inches(16, 10)

    ####3dsonic --> V component
    ###Heights: 1m and 3m
    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    plt.plot(sonics3d_avg15min.index, sonics3d_avg15min['v01'], '.-', markersize=2, label='15-min avg v01 at 1m')
    plt.plot(sonics3d_avg15min.index, sonics3d_avg15min['v03'], '.-', markersize=2, label='15-min avg v03 at 3m')
    plt.plot(sonics3d_first_rotation_avg15min.index, sonics3d_first_rotation_avg15min['v01'], '.-', markersize=2,label='First rotation 15-min avg v01 at 1m')
    plt.plot(sonics3d_first_rotation_avg15min.index, sonics3d_first_rotation_avg15min['v03'], '.-', markersize=2,label='First rotation 15-min avg v03 at 3m')
    #plt.scatter(datalogger1.index, datalogger1['v01'], label='v01 at 1m', marker='.',s=2)
    #plt.scatter(datalogger1.index, datalogger1['v03'], label='v03 at 3m', marker='.',s=2)
    plt.ylim(-20, 40) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('Wind (m/s)',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(sonics3d_avg15min.index[0], sonics3d_avg15min.index[len(sonics3d_avg15min.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    ax2 = ax3.twinx()
    mn, mx = ax3.get_ylim()
    ax2.set_ylim(mn * 3600 / 1000, mx * 3600 / 1000)
    ax2.set_yticks(np.linspace(mn, mx * 3600 / 1000, 7))
    ax2.set_ylabel('Wind (km/h)',fontsize=16)
    plt.tight_layout()
    fig.set_size_inches(16, 10)

def plot_sdir(sdir_mean):
    ####3dsonic --> W component
    ###Heights: 1m and 3m
    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    plt.plot(sdir_mean.index, sdir_mean['sdir004'], '.-', color=(252/255, 209/255, 197/255),markersize=2, label='15-min avg sdir at 0.04 m (2d)')
    plt.plot(sdir_mean.index, sdir_mean['sdir008'], '.-', color=(112/255, 160/255, 205/255),markersize=2, label='15-min avg sdir at 0.08 m (2d)')
    plt.plot(sdir_mean.index, sdir_mean['sdir01'], '.-', color=(196/255, 121/255, 0/255),markersize=2, label='15-min avg sdir at 1 m (3d)')
    plt.plot(sdir_mean.index, sdir_mean['sdir02'], '.-', color=(178/255, 178/255, 178/255),markersize=2, label='15-min avg sdir at 2 m (2d)')
    plt.plot(sdir_mean.index, sdir_mean['sdir03'], '.-', color=(0/255, 52/255, 102/255),markersize=2, label='15-min avg sdir at 3 m (3d)')
    plt.plot(sdir_mean.index, sdir_mean['sdir05'], '.-', color=(128/255, 205/255, 193/255),markersize=2, label='15-min avg sdir at 5 m (2d)')
    plt.plot(sdir_mean.index, sdir_mean['sdir10'], '.-', color=(153/255, 0/255, 2/255),markersize=2, label='15-min avg sdir at 10 m (2d)')
    #plt.scatter(datalogger1.index, datalogger1['w03'], label='w03 at 3m', marker='.',s=2)
    #plt.scatter(sdir_mean.index, sdir_mean['sdir008'], label='15-min avg sdir at 0.08 m', marker='.',s=2)
    #plt.scatter(sdir_mean.index, sdir_mean['sdir01'], label='15-min avg sdir at 1 m', marker='.',s=2)
    #plt.scatter(sdir_mean.index, sdir_mean['sdir02'], label='15-min avg sdir at 2 m', marker='.',s=2)
    #plt.scatter(sdir_mean.index, sdir_mean['sdir03'], label='15-min avg sdir at 3 m', marker='.',s=2)
    plt.ylim(0, 360)
    leg=plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=7)
    leg_lines = leg.get_lines()
    plt.setp(leg_lines, linewidth=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('Wind direction (º)',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(sdir_mean.index[0], sdir_mean.index[len(sdir_mean.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    plt.tight_layout()
    fig.set_size_inches(16, 10)

def plot_sdir_correlation(sdir_mean):
    ####3dsonic --> W component
    ###Heights: 1m and 3m
    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    #plt.scatter(sdir_mean['sdir008'], sdir_mean['sdir01'], marker='.',s=5)
    #plt.scatter(sdir_mean['sdir008'], sdir_mean['sdir02'],  marker='.',s=5)
    #plt.scatter(sdir_mean['sdir01'], sdir_mean['sdir02'],  marker='.',s=5)
    #plt.scatter(sdir_mean['sdir01'], sdir_mean['sdir03'],  marker='.',s=5)
    plt.scatter(sdir_mean['sdir02'], sdir_mean['sdir03'],  marker='.',s=5)
    #plt.ylim(0, 360)
    #plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    plt.title('Relation between sdir02 and sdir03')
    plt.ylabel('sdir02 (º)',fontsize=16)
    plt.xlabel('sdir03 (º)',fontsize=16)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.tight_layout()
    #fig.set_size_inches(16, 10)

def plot_friction_velocity(friction_velocity_ECandLW):

    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    #plt.scatter(datalogger1.index, datalogger1['w01'], label='w01 at 1m', marker='.',s=2)
    plt.plot(friction_velocity_ECandLW.index, friction_velocity_ECandLW['u*_1m'], '.-', markersize=2, color='red', label='u*_1m')
    plt.plot(friction_velocity_ECandLW.index, friction_velocity_ECandLW['u*_3m'], '.-', markersize=2, color='orange',label='u*_3m')
    plt.plot(friction_velocity_ECandLW.index, friction_velocity_ECandLW['u*_surf'], '.-', markersize=2,color='blue', label='u*_surf')
    plt.plot(friction_velocity_ECandLW.index, friction_velocity_ECandLW['u*_LW'], '.-', markersize=2, color='magenta',label='u*_LW')
    #plt.plot(friction_velocity_EC.index, friction_velocity_EC['u*_3m_surf'], '.-', markersize=2, label='u*_3m_surf')
    #plt.ylim(-10, 10) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('Friction velocity (m/s)',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(sonics3d_avg15min.index[0], sonics3d_avg15min.index[len(sonics3d_avg15min.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    ax2 = ax3.twinx()
    mn, mx = ax3.get_ylim()
    ax2.set_ylim(mn * 3600 / 1000, mx * 3600 / 1000)
    ax2.set_yticks(np.linspace(mn, mx * 3600 / 1000, 7))
    ax2.set_ylabel('Friction velocity (km/h)',fontsize=16)
    plt.tight_layout()
    fig.set_size_inches(16, 10)

def plot_friction_velocity_ec_law(u_ec,u_law):

    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    #plt.scatter(datalogger1.index, datalogger1['w01'], label='w01 at 1m', marker='.',s=2)
    plt.plot(u_ec.index, u_ec, '.-', markersize=2, color='red', label='u*_eddy_cov')
    plt.plot(u_law.index, u_law, '.-', markersize=2, color='blue',label='u*_law_wall')
    #plt.plot(friction_velocity_EC.index, friction_velocity_EC['u*_3m_surf'], '.-', markersize=2, label='u*_3m_surf')
    #plt.ylim(-10, 10) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('Friction velocity (m/s)',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(u_ec.index[0], u_ec.index[len(u_ec.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    plt.tight_layout()
    fig.set_size_inches(16, 10)


u_star_nan=u_star_3m
u_star_nan.iloc[indices]=np.nan
indices = list(np.where(u_star_3m.isna()[0]))
ind=u_star_3m.index[np.where(np.isnan(u_star_3m))[0]]


def plot_correlation(dataframe_fidas1,dataframe_fidas2,name_var,label_varx, label_vary, units_var,path_folder,name_plot):
    #len_dataframe1=len(dataframe_fidas1)
    #len_dataframe2=len(dataframe_fidas2)
    #if (len_dataframe1!=len_dataframe2) & (len_dataframe1>len_dataframe2):
    #    dataframe_fidas1=dataframe_fidas1[0:len_dataframe2]
    #elif (len_dataframe1!=len_dataframe2) & (len_dataframe2>len_dataframe1):
    #    dataframe_fidas2 = dataframe_fidas2[0:len_dataframe1]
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


def plot_psi_m(psi_m):

    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    #plt.scatter(datalogger1.index, datalogger1['w01'], label='w01 at 1m', marker='.',s=2)
    plt.plot(psi_m.index, psi_m['0.4m'], '.-', markersize=2, color=(252/255, 209/255, 197/255), label='psi_m at 0.4m')
    plt.plot(psi_m.index, psi_m['0.8m'], '.-', markersize=2, color=(112/255, 160/255, 205/255),label='psi_m at 0.8m')
    plt.plot(psi_m.index, psi_m['2m'], '.-', markersize=2,color=(178/255, 178/255, 178/255), label='psi_m at 2m')
    plt.plot(psi_m.index, psi_m['5m'], '.-', markersize=2, color=(128/255, 205/255, 193/255),label='psi_m at 5m')
    plt.plot(psi_m.index, psi_m['10m'], '.-', markersize=2, color=(153/255, 0/255, 2/255),label='psi_m at 10m')
    #plt.plot(friction_velocity_EC.index, friction_velocity_EC['u*_3m_surf'], '.-', markersize=2, label='u*_3m_surf')
    #plt.ylim(-10, 10) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('Psi_m',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(sonics3d_avg15min.index[0], sonics3d_avg15min.index[len(sonics3d_avg15min.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    plt.tight_layout()
    fig.set_size_inches(16, 10)

def plot_stability(stability):

    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    #plt.scatter(datalogger1.index, datalogger1['w01'], label='w01 at 1m', marker='.',s=2)
    plt.plot(stability.index, stability['0.4m'], '.-', markersize=2, color=(252/255, 209/255, 197/255), label='z/L03 at 0.4m')
    plt.plot(stability.index, stability['0.8m'], '.-', markersize=2, color=(112/255, 160/255, 205/255),label='z/L03 at 0.8m')
    plt.plot(stability.index, stability['2m'], '.-', markersize=2,color=(178/255, 178/255, 178/255), label='z/L03 at 2m')
    plt.plot(stability.index, stability['5m'], '.-', markersize=2, color=(128/255, 205/255, 193/255),label='z/L03 at 5m')
    plt.plot(stability.index, stability['10m'], '.-', markersize=2, color=(153/255, 0/255, 2/255),label='z/L03 at 10m')
    #plt.plot(friction_velocity_EC.index, friction_velocity_EC['u*_3m_surf'], '.-', markersize=2, label='u*_3m_surf')
    plt.ylim(-0.5, 1) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('z/L',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(stability.index[0], stability.index[len(stability.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    plt.tight_layout()
    #fig.set_size_inches(16, 10)

def plot_3dsonic(datalogger1):
    ####3dsonic --> V component
    ###Heights: 1m and 3m
    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    plt.scatter(datalogger1.index, datalogger1['wspd_1'], label='wspd at 1m', marker='.',s=2)
    plt.scatter(datalogger1.index, datalogger1['wspd_3'], label='wspd at 3m', marker='.',s=2)
    plt.ylim(0, 30) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('Wind (m/s)',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(datalogger1.index[0], datalogger1.index[len(datalogger1.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    ax2 = ax3.twinx()
    mn, mx = ax3.get_ylim()
    ax2.set_ylim(mn * 3600 / 1000, mx * 3600 / 1000)
    ax2.set_yticks(np.linspace(mn, mx * 3600 / 1000, 7))
    ax2.set_ylabel('Wind (km/h)',fontsize=16)
    plt.tight_layout()
    fig.set_size_inches(16, 10)

def plot_windsonic(datalogger1):
    ####WINDSONICS
    ###Heights: WS_1:0,4m; WS_2:0,8m; WS_3:2m; WS_4:5m; WS_5:10m
    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    plt.plot(datalogger1.index, datalogger1['wspd004'], label='wspd (2d) at 0.4m', color=(252/255, 209/255, 197/255))
    plt.plot(datalogger1.index, datalogger1['wspd008'], label='wspd (2d) at 0.8m', color=(112/255, 160/255, 205/255))
    #plt.plot(datalogger1.index, datalogger1['wspd01'], label='wspd (3d) at 1m', color=(196/255, 121/255, 0/255))
    plt.plot(datalogger1.index, datalogger1['wspd02'], label='wspd (2d) at 2m', color=(178/255, 178/255, 178/255))
    #plt.plot(datalogger1.index, datalogger1['wspd03'], label='wspd (3d) at 3m', color=(0/255, 52/255, 102/255))
    plt.plot(datalogger1.index, datalogger1['wspd05'], label='wspd (2d) at 5m', color=(128/255, 205/255, 193/255))
    plt.plot(datalogger1.index, datalogger1['wspd10'], label='wspd (2d) at 10m', color=(153/255, 0/255, 2/255))
    d = datalogger1.index.values
    #ax3.fill_between(d, 5, 14,facecolor='green', alpha=0.2,)
    #plt.scatter(datalogger1.index, datalogger1['wspd004'], label='WS_1 at 0.4m', marker='.',s=2)
    #plt.scatter(datalogger1.index, datalogger1['wspd008'], label='WS_2 at 0.8m', marker='.',s=2)
    #plt.scatter(datalogger1.index, datalogger1['wspd02'], label='WS_3 at 2m', marker='.',s=2)
    #plt.scatter(datalogger1.index, datalogger1['wspd05'], label='WS_4 at 5m', marker='.',s=2)
    #plt.scatter(datalogger1.index, datalogger1['wspd10'], label='WS_5 at 10m', marker='.',s=2)
    plt.ylim(0, 14) #the maximum is around 27m/s
    leg=plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=7)
    leg_lines = leg.get_lines()
    plt.setp(leg_lines, linewidth=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('Wind (m/s)',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(datalogger1.index[0], datalogger1.index[len(datalogger1.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    ax2 = ax3.twinx()
    mn, mx = ax3.get_ylim()
    ax2.set_ylim(mn * 3600 / 1000, mx * 3600 / 1000)
    ax2.set_yticks(np.linspace(mn, mx * 3600 / 1000, 7))
    ax2.set_ylabel('Wind (km/h)',fontsize=16)
    plt.tight_layout()
    fig.set_size_inches(16, 10)

