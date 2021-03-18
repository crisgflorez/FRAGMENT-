import pandas as pd
import numpy as np



#We create a function to calculate the components of wind from wind speed and wind direction
def wind_components(wspd,sdir):
    wind_comp = pd.DataFrame()
    #wspd an sdir are dataframes
    seno =np.sin(np.radians(sdir))
    coseno =np.cos(np.radians(sdir))
    wind_comp['U']=-wspd*seno
    wind_comp['V']=-wspd*coseno
    del seno, coseno
    return wind_comp

#We create a function to calculate the wind direction from components u and v
def wind_direction(wind_comp_daily,comp_u,comp_v):
    wind_dir = (np.degrees(np.arctan2(wind_comp_daily[comp_u], wind_comp_daily[comp_v])))+ 180
    return wind_dir

#We create a function to perform the wind direction 15min mean LABEL RIGHT this means 11:15:00 is the mean from 11:00:00 to 11:14:59h
def mean_sdir(wind_comp):
    #For wind direction we CAN'T apply directly the mean because we are averaging angles. That's why we first calculate the average for each wind component and then we calculate the mean wind direction
    wind_comp_mean= wind_comp.resample('15min', label='right').mean()
    wind_dir_mean_004= wind_direction(wind_comp_mean,'U_004','V_004')
    wind_dir_mean_008= wind_direction(wind_comp_mean,'U_008','V_008')
    wind_dir_mean_02= wind_direction(wind_comp_mean,'U_02','V_02')
    wind_dir_mean_05= wind_direction(wind_comp_mean,'U_05','V_05')
    wind_dir_mean_10= wind_direction(wind_comp_mean,'U_10','V_10')
    sdir_mean = pd.concat([wind_dir_mean_004,wind_dir_mean_008,wind_dir_mean_02,wind_dir_mean_05,wind_dir_mean_10],axis=1)
    sdir_mean.columns = ['sdir004','sdir008','sdir02','sdir05','sdir10']
    del wind_dir_mean_004, wind_dir_mean_008, wind_dir_mean_02, wind_dir_mean_05, wind_dir_mean_10
    return sdir_mean

#We create a function to calculate horizontal wind speed from u and v
def hor_wspd(sonics3d,comp_u,comp_v):
    hor_wspd = np.sqrt((sonics3d[comp_u])**2+(sonics3d[comp_v])**2)
    return hor_wspd


def wind_direction_3dsonics(wind_comp_daily_comp_u, wind_comp_daily_comp_v):
    wind_dir = (np.degrees(np.arctan2(wind_comp_daily_comp_u, wind_comp_daily_comp_v)))+ 180
    return wind_dir

#We create a function to perform the wind direction 15min mean LABEL RIGHT this means 11:15:00 is the mean from 11:00:00 to 11:14:59h
def mean_sdir_3dsonics(wind_comp_u, wind_comp_v):
    #For wind direction we CAN'T apply directly the mean because we are averaging angles. That's why we first calculate the average for each wind component and then we calculate the mean wind direction
    wind_comp_mean_u= wind_comp_u.resample('15min', label='right').mean()
    wind_comp_mean_v= wind_comp_v.resample('15min', label='right').mean()
    wind_dir_mean_01=wind_direction_3dsonics(wind_comp_mean_u.u01, wind_comp_mean_v.v01)
    wind_dir_mean_03=wind_direction_3dsonics(wind_comp_mean_u.u03, wind_comp_mean_v.v03)
    sdir_mean = pd.concat([wind_dir_mean_01,wind_dir_mean_03],axis=1)
    sdir_mean.columns = ['sdir01','sdir03']
    del wind_dir_mean_01, wind_dir_mean_03
    return sdir_mean


