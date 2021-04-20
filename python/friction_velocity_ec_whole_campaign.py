from Open_netcdf_files import open_datalogger_netcdf
from filters1b_sonics3d import filters1b_sonics3d, declination_correction
from collections import OrderedDict
from sonics3d_axis_rotations import first_rotation, second_rotation
import pandas as pd
import numpy as np
import datetime
from datetime import datetime
from datetime import timedelta
import matplotlib.pyplot as plt
# fit a second degree polynomial to the economic data
from numpy import arange
from pandas import read_csv
from scipy.optimize import curve_fit
from matplotlib import pyplot
import matplotlib.dates as md
import matplotlib.ticker as mticker
import matplotlib.ticker as mtick

def friction_vel_calc():

    def open_sonics3d():
        '''We open lev1b netcdf files, that is, wind components without flagged spikes'''
        ############## NETCDF FILES DATALOGGER 2 ################################
        # We specify the frequency of the data (for 3dsonics is '20L' #every 0.02 seconds) and the path where we have the netcdf files
        Freq = '20L'
        dat_nb = 2  # dat_nb=1 refers to datalogger1 and dat_nb=2 refers to datalogger2
        #path = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/netcdf_files/tson.nc'  # Path where it is the sonic temperature file
        path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/3dsonics/tson.nc'  # Path where it is the sonic temperature file
        tson = open_datalogger_netcdf(path, Freq, dat_nb)
        #tson = tson['2019-09-06 00:00:00':'2019-09-07 00:00:00']
        tson = tson.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
        #sonics3d_tson01_mean = tson.tson01.mean()
        #sonics3d_tson03_mean = tson.tson03.mean()

        #path = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/netcdf_files/u.nc'  # Path where it is u file
        path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/3dsonics/u.nc'  # Path where it is u file
        u = open_datalogger_netcdf(path, Freq, dat_nb)
        #u = u['2019-09-06 00:00:00':'2019-09-09 00:00:00']
        u = u.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

        #path = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/netcdf_files/v.nc'  # Path where it is v file
        path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/3dsonics/v.nc'  # Path where it is v file
        v = open_datalogger_netcdf(path, Freq, dat_nb)
        #v = v['2019-09-06 00:00:00':'2019-09-07 00:00:00']
        v = v.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

        #path = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/netcdf_files/w.nc'  # Path where it is w file
        path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/3dsonics/w.nc'  # Path where it is w file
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
    def sonics3d_declination_correction(sonics3d, days_campaign):
        sonics3d_corrected = list(range(len(days_campaign)))
        for i in range(len(days_campaign)):
            print(i)
            sonics3d_corrected[i] = declination_correction(sonics3d[i])

        return sonics3d_corrected

    def rotations_sonics3d(sonics3d_filtered, days_campaign):
        sonics3d_avg15min = list(range(len(days_campaign)))
        sonics3d_first_rotation = list(range(len(days_campaign)))
        sonics3d_first_rotation_avg15min = list(range(len(days_campaign)))
        sonics3d_second_rotation = list(range(len(days_campaign)))

        for i in range(len(days_campaign)):
            # We do a 15-min average
            sonics3d_avg15min[i] = sonics3d_filtered[i].resample('15min',
                                                                 label='right').mean()  # from 00:00:00.00 to 00:14:59.98 we assign 00:15:00

        for i in range(len(days_campaign)):
            # We apply a first horizontal rotation so that u represents the horizontal component along the mean wind direction x and v the horizontal component along the transverse direction y
            sonics3d_first_rotation[i] = first_rotation(sonics3d_avg15min[i], sonics3d_filtered[i])
            sonics3d_first_rotation_avg15min[i] = sonics3d_first_rotation[i].resample('15min',
                                                                                      label='right').mean()  # from 00:00:00.00 to 00:14:59.98
            # We apply a second rotation around y axis so as the mean vertical veocity is zero
            sonics3d_second_rotation[i] = second_rotation(sonics3d_avg15min[i], sonics3d_first_rotation[i],
                                                          sonics3d_first_rotation_avg15min[i])
            sonics3d_second_rotation[i]['tson01'] = sonics3d_filtered[i]['tson01']
            sonics3d_second_rotation[i]['tson03'] = sonics3d_filtered[i]['tson03']

        del sonics3d_first_rotation, sonics3d_first_rotation_avg15min
        return sonics3d_second_rotation, sonics3d_avg15min

    def friction_vel_ec(sonics3d_second_rotation, days_campaign, sonics3d_avg15min):
        u01w01 = list(range(len(days_campaign)))
        u03w03 = list(range(len(days_campaign)))
        uw = pd.DataFrame()
        v01w01 = list(range(len(days_campaign)))
        v03w03 = list(range(len(days_campaign)))
        vw = pd.DataFrame()
        w01T01 = list(range(len(days_campaign)))
        w03T03 = list(range(len(days_campaign)))
        wT = pd.DataFrame()
        friction_velocity_1m = list(range(len(days_campaign)))
        friction_velocity_3m = list(range(len(days_campaign)))
        friction_velocity_surface = list(range(len(days_campaign)))
        friction_velocities = pd.DataFrame()
        L_1m = list(range(len(days_campaign)))
        L_3m = list(range(len(days_campaign)))
        L_total = pd.DataFrame()
        buoy_flux01 = list(range(len(days_campaign)))
        buoy_flux03 = list(range(len(days_campaign)))
        buoyancy_fluxes = pd.DataFrame()

        for i in range(len(days_campaign)):  #We calculate friction velocity to each day (for memory issues it is not possible to do everything in the same loop)

            ################################### EDDY COVARIANCE METHOD TO CALCULATE FRICTION VELOCITY##########################################
            # function cov of python calculate the covariance by dividing per n-1 instead of n
            # when there is a nan automatically cov deletes that pair of data
            # min_periods=30000 makes that the covariance is only calculated when there are at least 10min of data. If this not happen then it is written a nan
            u01w01[i] = sonics3d_second_rotation[i].groupby(pd.Grouper(freq='15Min', closed='left', label='right')).apply(
                lambda x: x['u01'].cov(x['w01'], min_periods=30000))
            v01w01[i] = sonics3d_second_rotation[i].groupby(pd.Grouper(freq='15Min', closed='left', label='right')).apply(
                lambda x: x['v01'].cov(x['w01'], min_periods=30000))
            u03w03[i] = sonics3d_second_rotation[i].groupby(pd.Grouper(freq='15Min', closed='left', label='right')).apply(
                lambda x: x['u03'].cov(x['w03'], min_periods=30000))
            v03w03[i] = sonics3d_second_rotation[i].groupby(pd.Grouper(freq='15Min', closed='left', label='right')).apply(
                lambda x: x['v03'].cov(x['w03'], min_periods=30000))
            u_star_1m = ((abs(u01w01[i])) ** (2) + (abs(v01w01[i])) ** (2))**(1 / 4)
            u_star_3m = ((abs(u03w03[i])) ** (2) + (abs(v03w03[i])) ** (2))**(1 / 4)
            #u_star_1m = (abs(u01w01)) ** (1 / 2)
            #u_star_3m = (abs(u03w03)) ** (1 / 2)

            # Linear extrapolation to calculate friction velocity at surface
            # u*(z=1)=a*1+u*0
            # u*(z=3)=a*3+u*0
            # u*0=u(z=1)-a   u*0=u(Z=3)-3a  -->  a= [u(z=3) - u(z=1)]/2
            a = (u_star_3m - u_star_1m) / 2
            friction_velocity_1m[i] = u_star_1m.to_frame(name='u_star_1m')
            friction_velocity_3m[i] = u_star_3m.to_frame(name='u_star_3m')
            u_star = (u_star_1m - a).to_frame(name='u_star_surf')
            friction_velocity_surface[i] = u_star
            # friction_velocity_3m_surface=friction_velocity_3m-3*a

            ########################### L CALCULATION FROM EDDY COVARIANCE ##############################
            w01T01[i] = sonics3d_second_rotation[i].groupby(pd.Grouper(freq='15Min', closed='left', label='right')).apply(
                lambda x: x['tson01'].cov(x['w01'], min_periods=30000))
            w03T03[i] = sonics3d_second_rotation[i].groupby(pd.Grouper(freq='15Min', closed='left', label='right')).apply(
                lambda x: x['tson03'].cov(x['w03'], min_periods=30000))
            g = 9.8
            k = 0.4
            rho = 1.2  # air density; constant?
            cp = 1004  # [J kg-1 K-1] = [W s kg-1 K-1] = [m2 s-2 K-1]
            L_1m[i] = (-(sonics3d_avg15min[i].tson01 * (u_star_1m) ** 3) / (k * g * w01T01[i])).to_frame(name='L_1m')
            L_3m[i] = (-(sonics3d_avg15min[i].tson03 * (u_star_3m) ** 3) / (k * g * w03T03[i])).to_frame(name='L_3m')
            buoy_flux01[i] = (rho * cp * w01T01[i]).to_frame(name='buoy_01')
            buoy_flux03[i] = (rho * cp * w03T03[i]).to_frame(name='buoy_03')

        print('first step done')
        for i in range(len(days_campaign)):

            uw = uw.append(pd.concat([u01w01[i], u03w03[i]], axis=1, keys=['u01w01', 'u03w03']))
            vw = vw.append(pd.concat([v01w01[i], v03w03[i]], axis=1, keys=['v01w01', 'v03w03']))
            wT = wT.append(pd.concat([w01T01[i], w03T03[i]], axis=1, keys=['w01T01', 'w03T03']))

            friction_velocities = friction_velocities.append(pd.concat(
                [friction_velocity_surface[i], friction_velocity_1m[i], friction_velocity_3m[i]], axis=1))

            buoyancy_fluxes = buoyancy_fluxes.append(pd.concat([buoy_flux01[i], buoy_flux03[i]], axis=1))

            L_total = L_total.append(pd.concat([L_1m[i],L_3m[i]],axis=1))


        print('second step done')

        del friction_velocity_1m, friction_velocity_3m, friction_velocity_surface, L_1m, L_3m, buoy_flux01, buoy_flux03, u01w01, u03w03, v01w01, v03w03, w01T01, w03T03
        return friction_velocities, L_total, buoyancy_fluxes, uw, vw, wT

    sonics3d,days_campaign = open_sonics3d()
    sonics3d_corrected = sonics3d_declination_correction(sonics3d, days_campaign)
    del sonics3d
    print('filters applied')
    sonics3d_second_rotation, sonics3d_avg15min = rotations_sonics3d(sonics3d_corrected, days_campaign)
    del sonics3d_corrected
    print('rotations done')
    friction_velocities, L_total, buoyancy_fluxes, uw, vw, wT = friction_vel_ec(sonics3d_second_rotation, days_campaign, sonics3d_avg15min )
    print('friction velocities and L calculated')
    del sonics3d_second_rotation, sonics3d_avg15min

    return friction_velocities, L_total, buoyancy_fluxes, uw, vw, wT

friction_velocities, L_total, buoyancy_fluxes, uw, vw, wT = friction_vel_calc()



friction_velocities.to_pickle("~/Documents/Cristina/M_HAMID/friction_velocities.pkl")
L_total.to_pickle("~/Documents/Cristina/M_HAMID/L_total.pkl")
buoyancy_fluxes.to_pickle("~/Documents/Cristina/M_HAMID/buoyancy_fluxes.pkl")
uw.to_pickle("~/Documents/Cristina/M_HAMID/uw.pkl")
vw.to_pickle("~/Documents/Cristina/M_HAMID/vw.pkl")
wT.to_pickle("~/Documents/Cristina/M_HAMID/wT.pkl")

L_total = pd.read_pickle("~/Documents/Cristina/M_HAMID/L_total.pkl")
buoyancy_fluxes = pd.read_pickle("~/Documents/Cristina/M_HAMID/buoyancy_fluxes.pkl")
uw =pd.read_pickle("~/Documents/Cristina/M_HAMID/uw.pkl")
vw =pd.read_pickle("~/Documents/Cristina/M_HAMID/vw.pkl")
wT =pd.read_pickle("~/Documents/Cristina/M_HAMID/wT.pkl")
ust_law_2 =pd.read_pickle("~/Documents/Cristina/M_HAMID/ust_law_2.pkl")
z0_law_2 =pd.read_pickle("~/Documents/Cristina/M_HAMID/z0_law_2.pkl")
ust_law_1 =pd.read_pickle("~/Documents/Cristina/M_HAMID/ust_law_1.pkl")
z0_law_1 =pd.read_pickle("~/Documents/Cristina/M_HAMID/z0_law_1.pkl")
friction_velocities =pd.read_pickle("~/Documents/Cristina/M_HAMID/friction_velocities.pkl")

friction_velocities['diff_3_1']=friction_velocities.u_star_3m-friction_velocities.u_star_1m
vw['diff_3_1']=vw.v03w03-vw.v01w01
uw['diff_3_1']=uw.u03w03-uw.u01w01
wT['diff_3_1']=wT.w03T03-wT.w01T01

Freq = '20L'
dat_nb = 2  # dat_nb=1 refers to datalogger1 and dat_nb=2 refers to datalogger2
path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/3dsonics/u.nc'  # Path where it is u file
u = open_datalogger_netcdf(path, Freq, dat_nb)
#u = u['2019-09-06 00:00:00':'2019-09-09 00:00:00']
u = u.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

# path = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/netcdf_files/v.nc'  # Path where it is v file
path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/3dsonics/v.nc'  # Path where it is v file
v = open_datalogger_netcdf(path, Freq, dat_nb)
#v = v['2019-09-06 00:00:00':'2019-09-09 00:00:00']
v = v.replace(-9999, np.nan)  # This is to replace all the -9999 by nans


def wind_direction_3dsonics(wind_comp_daily_comp_u, wind_comp_daily_comp_v):
    wind_dir = (np.degrees(np.arctan2(wind_comp_daily_comp_u, wind_comp_daily_comp_v)))+ 180
    return wind_dir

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

sdir_3d_avg15=mean_sdir_3dsonics(u,v)
sdir_3d_avg15['diff_3_1']=sdir_3d_avg15.sdir03-sdir_3d_avg15.sdir01

def plot_windrose(dataframe_wspd, dataframe_sdir, wspd_var, sdir_var,lab_height):
    new_labels = ["E", "N-E", "N", "N-W", "W", "S-W", "S", "S-E"]
    ax = WindroseAxes.from_ax(theta_labels=new_labels)
    ax.bar(np.array(dataframe_sdir[sdir_var]),np.array(dataframe_wspd[wspd_var]), bins=[-0.4,-0.3,-0.2,-0.1,0,0.1,0.2,0.3,0.4], normed=True, opening=0.8, edgecolor='white')
    #bins=np.arange(0, 12, 1)
    ax.set_legend()
    plt.setp(ax.get_legend().get_texts(), fontsize='20')  # for legend text
    ax.set_title(lab_height, fontsize=20)
    plt.rc('both', labelsize=12)

plot_windrose(friction_velocities, sdir_3d_avg15, 'diff_3_1', 'sdir01','1m')

z_L=pd.DataFrame(pd.concat([(1/(L_total.L_1m)),(3/(L_total.L_3m))],axis=1))
z_L_positive=pd.DataFrame(z_L.iloc[np.where(z_L.L_1m>0)])
wT_positive=wT.loc[z_L_positive.index]

plt.plot(friction_velocities.index, friction_velocities.u_star_1m, label='EC_method_1m', color='red')
plt.plot(friction_velocities.index, friction_velocities.u_star_3m, label='EC_method_3m', color='orange')
plt.plot(friction_velocities.index, friction_velocities.u_star_surf,label='EC_method_surf', color='blue')

plt.plot(buoyancy_fluxes.index, -buoyancy_fluxes.buoy_01, label='EC_method_1m', color='red')
plt.plot(buoyancy_fluxes.index, -buoyancy_fluxes.buoy_03, label='EC_method_3m', color='orange')
plt.plot(friction_velocities.index, friction_velocities.u_star_3m, label='EC_method_3m', color='orange')
plt.plot(friction_velocities.index, friction_velocities.u_star_surf,label='EC_method_surf', color='blue')

def plot_vars(dataframe,var1,var2,lab_var):
    plt.figure()
    plt.plot(dataframe.index, (dataframe[var1]), label='EC_method_1m', color='red')
    plt.plot(dataframe.index, (dataframe[var2]), label='EC_method_3m', color='orange')
    dateFmt = md.DateFormatter('%d%b')
    xlocator = md.HourLocator(byhour=[12])
    hours = md.DayLocator(interval=1)  # mark every day at 00min
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.gca().set_xlim(dataframe.index[0], dataframe.index[len(dataframe.index) - 1])
    plt.xticks(rotation=30)
    plt.gca().xaxis.set_major_formatter(dateFmt)
    plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    plt.ylabel(lab_var, fontsize=32)
    plt.rc('ytick', labelsize=12)
    plt.rc('xtick', labelsize=12)
    plt.yticks(fontsize=16)
    plt.xticks(fontsize=16)
    plt.legend()

plot_vars(L_total,'L_1m','L_3m','L')
plot_vars(uw,'u01w01','u03w03','u\'w\'')
plot_vars(vw,'v01w01','v03w03','v\'w\'')
plot_vars(wT,'w01T01','w03T03','w\'T\'')
plot_vars(friction_velocities,'u_star_1m','u_star_3m','u*')

plt.gca().set_xlim(uw.index[0], uw.index[24*4*3])
plot_vars(L_total,'L_1m','L_3m','z/L')


from scipy.io import savemat
u01_dict={"u01":np.array(u.u01)}
savemat("u01.mat", u01_dict)
u03_dict={"u03":np.array(u.u03)}
savemat("u03.mat", u03_dict)