#!/usr/bin/env python
#program updated on 7th sept 2022
import pandas as pd
import numpy as np
import datetime
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
from calculations_PSD import flux_uncert_wd_u_star_avg_with_norm,flux_uncert_wd_u_star_avg_norm,flux_uncert_wd_u_star_avg2,flux_total_uncert_wd_u_star_avg,flux_uncert_syst_wd_u_star_avg,flux_uncert_wd_u_star_avg,variable_classified_per_interval_ustar,dM_dlogd_kok2011,dN_dlogd_kok2011,flux_u_star_or_zeta_avg,psd_classified_per_interval_ustar,psd_u_star_or_zeta_avg,variable_classified_per_wd_per_interval_ustar,flux_wd_u_star_or_zeta_avg,psd_per_wind_direction_per_u_star_or_zeta,psd_wd_u_star_or_zeta_avg,psd_classified_per_wd,PSD_in_mass, PSD_mean,PSD_median,PSD_P10,PSD_P90, PSD_in_volume,vol_weighted_diameter,nb_weighted_diameter,variable_classified_per_wd
from Open_netcdf_files import open_saltation_netcdf,open_psd_netcdf,open_psd_level2_netcdf, open_friction_vel_netcdf, open_datalogger_netcdf, open_any_netcdf
from collections import OrderedDict
from plots_PSD import plot_PSD_together_upper_lower,plot_PSD_together_dust_fluxes,plot_total_dust_flux_nb_per_bin, plot_total_dust_flux_mass_per_bin, plot_total_dust_flux_nb, plot_total_dust_flux_mass, plot_comparison_total_dust_flux_nb
from matplotlib.pyplot import cm
import math
from plots_PSD import plot_mean_PSD_ustar_int,plot_total_nb_15min1h2h,plot_total_nb_15min
from matplotlib.ticker import AutoMinorLocator
from wind_direction_mean_functions import wind_components, wind_direction, mean_sdir
from plots_PSD import type_plot
from matplotlib.ticker import AutoMinorLocator
import copy
from scipy.integrate import quad
import matplotlib as mpl
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr
from matplotlib.colors import LogNorm
from windrose_adapted import WindroseAxes, clean
from windrose_adapted import WindAxes
import statsmodels.formula.api as smf
import statsmodels.api as sm
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
import matplotlib.ticker as mticker
from Dust_flux_calculations_Iceland import calculations_dust_fluxes_iceland
from matplotlib import ticker, cm
from glob import glob

path_folder = '/home/Earth/cgonzal6/Documents/Cristina/iceland/Graphs/'
common_path = '/esarchive/scratch/cgonzal6'

# We specify the frequency of the data (for instruments connected to datalogger 1 is always 1S) and the path where we have the netcdf files
Freq = '1S'
dat_nb = 1  # dat_nb=1 refers to datalogger1 and dat_nb=2 refers to datalogger2
###PRESSURE###
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/barometer/p015.nc'
p = open_datalogger_netcdf(path, Freq='1S', dat_nb=1)
p = p.replace(-9999, np.nan)

######## TEMPERATURE ##########
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/rtd_temp/t.nc'  # Path where it is the temperature file
t = open_datalogger_netcdf(path, Freq, dat_nb)
t = t.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

######## TEMPERATURE 0.5m ##########
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/temp_rh/t005.nc'  # Path where it is the temperature at 0,5m file
t005 = open_datalogger_netcdf(path, Freq, dat_nb)
t005 = t005.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

######## RELATIVE HUMIDITY 0.5m ##########
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/temp_rh/rh005.nc'  # Path where it is the relative humidity at 0.5m file
rh005 = open_datalogger_netcdf(path, Freq, dat_nb)
rh005 = rh005.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

##### WIND SPEED ######
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/2dsonics/wspd.nc'  # Path where it is the wind speed file
wspd = open_datalogger_netcdf(path, Freq, dat_nb)
wspd = wspd.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
##### WIND DIRECTION ######
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/2dsonics/sdir.nc'  # Path where it is the wind direction file
sdir = open_datalogger_netcdf(path, Freq, dat_nb)
sdir = sdir.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
##### SOIL HUMIDITY1######
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/reflectometers/smch1.nc'  # Path where it is the smch1 file
smch1 = open_datalogger_netcdf(path, Freq, dat_nb)
smch1 = smch1.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
##### SOIL HUMIDITY2######
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/reflectometers/smch2.nc'  # Path where it is the smch2 file
smch2 = open_datalogger_netcdf(path, Freq, dat_nb)
smch2 = smch2.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
##### SOIL HUMIDITY3######
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/reflectometers/smcv.nc'  # Path where it is the smcv file
smcv = open_datalogger_netcdf(path, Freq, dat_nb)
smcv = smcv.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
################ 15 MIN AVG FOR FILES FROM DATALOGGER 1 #########################
# We do a 15-min average for wind speed
wspd_avg15min = wspd.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
smch1_avg15min = smch1.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
smch2_avg15min = smch2.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
smcv_avg15min = smcv.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
# We calculate the wind components for each height at 1s resolution
wind_comp_004 = wind_components(wspd.wspd004, sdir.sdir004)
wind_comp_008 = wind_components(wspd.wspd008, sdir.sdir008)
wind_comp_02 = wind_components(wspd.wspd02, sdir.sdir02)
wind_comp_05 = wind_components(wspd.wspd05, sdir.sdir05)
wind_comp_10 = wind_components(wspd.wspd10, sdir.sdir10)
wind_comp = pd.concat([wind_comp_004, wind_comp_008, wind_comp_02, wind_comp_05, wind_comp_10], axis=1)
wind_comp.columns = ['U_004', 'V_004', 'U_008', 'V_008', 'U_02', 'V_02', 'U_05', 'V_05', 'U_10', 'V_10']
del wind_comp_02, wind_comp_008, wind_comp_004, wind_comp_10, wind_comp_05

# We do a 15-min average
t_avg15min = t.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
t005_avg15min = t005.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
p_avg15min = p.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
rh005_avg15min = rh005.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
sdir_avg15min = mean_sdir(wind_comp)  # We calculate 15min avg wind direction of 2 sonics

##### FRICTION VELOCITY #######
path_u = common_path + '/FRAGMENT_ICELAND/data_organized/lev2/friction_vel/u_star_law_3dsonics.nc'
u_star_law = open_friction_vel_netcdf(path_u)
u_star_law = u_star_law.replace(-9999, np.nan)
##### ROUGHNESS LENGTH #######
path_z0 = common_path + '/FRAGMENT_ICELAND/data_organized/lev2/friction_vel/z0_law_3dsonics.nc'
z0_law = open_friction_vel_netcdf(path_z0)
z0_law = z0_law.replace(-9999, np.nan)
##### HEAT FLUX #######
path_hfx = common_path + '/FRAGMENT_ICELAND/data_organized/lev2/friction_vel/hfx_law_3dsonics.nc'
hfx_law = open_friction_vel_netcdf(path_hfx)
hfx_law = hfx_law.replace(-9999, np.nan)
#### Z/l=ZETA ####
path_zeta_law = common_path + '/FRAGMENT_ICELAND/data_organized/lev2/friction_vel/zeta_law_3dsonics.nc'
zeta_law = open_friction_vel_netcdf(path_zeta_law)
zeta_law = zeta_law.replace(-9999, np.nan)
#### L ####
path_L_law = common_path + '/FRAGMENT_ICELAND/data_organized/lev2/friction_vel/L_law_3dsonics.nc'
L_law = open_friction_vel_netcdf(path_L_law)
L_law = L_law.replace(-9999, np.nan)


path = common_path + '/FRAGMENT_ICELAND/data_organized/lev2/santris/ICE21_2021'
#### SALTATION FLUX ######
Q = pd.DataFrame()
Q_avg15min = pd.DataFrame()
dmean_1min = pd.DataFrame()
dmean_15min = pd.DataFrame()
for j in range(8,10):
    mes = "%02d" % (j)
    if j==8:
        day_ini=8
        day_fin=31
    else:
        day_ini=1
        day_fin=5
    for i in range(day_ini, day_fin+1):
        dia = "%02d" % (i)
        whole_path = path + mes+ dia + '_saltation_flux.nc'
        if i==28 and j==8:
            continue
        Q_daily, Q_avg15min_daily, dmean1min_daily, dmean_avg15min_daily = open_saltation_netcdf(whole_path)
        print(whole_path)
        Q = Q.append(Q_daily)
        Q_avg15min = Q_avg15min.append(Q_avg15min_daily)
        dmean_1min = dmean_1min.append(dmean1min_daily)
        dmean_15min = dmean_15min.append(dmean_avg15min_daily)


###Fidas 1_ upper level2 Iceland
path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev2/fidas1_upper/psd_upper_15avg_20210811_173000.nc'
psd_dataframe_upper_15avg_iceland, diameters_fidas_iceland=open_psd_netcdf(path)
psd_dataframe_upper_15avg_iceland= psd_dataframe_upper_15avg_iceland.replace(-9999, np.nan)
psd_dataframe_upper_15avg_iceland['Cn'] = psd_dataframe_upper_15avg_iceland.iloc[:, 0:(psd_dataframe_upper_15avg_iceland.shape[1])].sum(axis=1, min_count=1)

###Fidas 2_ lower level2 Iceland
path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev2/fidas2_lower/psd_lower_15avg_20210811_173000.nc'
psd_dataframe_lower_15avg_iceland, diameters_fidas_iceland=open_psd_netcdf(path)
psd_dataframe_lower_15avg_iceland= psd_dataframe_lower_15avg_iceland.replace(-9999, np.nan)
psd_dataframe_lower_15avg_iceland['Cn'] = psd_dataframe_lower_15avg_iceland.iloc[:, 0:(psd_dataframe_lower_15avg_iceland.shape[1])].sum(axis=1, min_count=1)

diameters_fidas_iceland['diam_mean']=np.sqrt(diameters_fidas_iceland.diam_min*diameters_fidas_iceland.diam_max)

method='original_diameters' #can be also 'Yue' or 'Jeronimo' or 'original_diameters
#dust_shape can be 'sphere' or shape='ellipsoid'
dust_shape='sphere'
ref_ind=3
correction_fidasU=False #We correct fidas upper according to lambdas
# We load diffusive fluxes
VDDP1,cte_uncert,F_diffusive_nb_without_heavy_correction, F_diffusive_mass_without_heavy_correction, diameters,deposition_flux_mass_dry_dep,deposition_flux_nb_dry_dep=calculations_dust_fluxes_iceland(correction_fidasU,method,dust_shape,ref_ind,diameters_fidas_iceland,psd_dataframe_upper_15avg_iceland,psd_dataframe_lower_15avg_iceland,u_star_law,L_law,z0_law)

#We do not correct the heavy particle
F_diffusive_nb=F_diffusive_nb_without_heavy_correction
F_diffusive_mass=F_diffusive_mass_without_heavy_correction
F_diffusive_nb['Cn'] = F_diffusive_nb.iloc[:, 0:(F_diffusive_nb.shape[1])].sum(axis=1, min_count=1)
F_diffusive_mass['Cn_mass'] = F_diffusive_mass.iloc[:, 0:(F_diffusive_mass.shape[1])].sum(axis=1, min_count=1)

# We transform psd from number to mass in micrograms/m³
psd_dataframe_upper_15avg_iceland_mass = PSD_in_mass(psd_dataframe_upper_15avg_iceland, diameters_fidas_iceland, 'log_mean')
psd_dataframe_upper_15avg_iceland = psd_dataframe_upper_15avg_iceland * pow(10, 6)  # we transform Particles/cm³ to Particles/m³

# We transform psd from number to mass in micrograms/m³
psd_dataframe_lower_15avg_iceland_mass = PSD_in_mass(psd_dataframe_lower_15avg_iceland, diameters_fidas_iceland, 'log_mean')
psd_dataframe_lower_15avg_iceland = psd_dataframe_lower_15avg_iceland * pow(10, 6)  # we transform Particles/cm³ to Particles/m³


#We load the data of the smps
files_smps=(glob("/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/original_files/smps/2021_*"))
files_smps=sorted(files_smps) #We just need to open the last file that contains the data from the whole campaign
data_smps = pd.read_csv(files_smps[-1], sep=",", skiprows=[0, 1, 2, 3, 4, 5, 6, 7],parse_dates=[2])
data_smps.set_index('Date Time', inplace=True)
data_smps.index = data_smps.index.tz_localize('UTC')

#We filter the data in which the status is Filling reservoir
data_smps[data_smps.Status!='No errors']=np.nan
#data_smps=data_smps.reindex(pd.date_range(start=data_smps.index[0], end=data_smps.index[-1], freq='1min'))  # Filling the gaps with NaN
data_smps=data_smps.iloc[:,2:15]
diameters_smps = pd.DataFrame({"diam_mean":[eval(i) for i in data_smps.columns]})
diameters_smps=diameters_smps/1000 #We transform nanometers to micrometers
def diam_smps(diameters_smps):
    diameters_smps=copy.deepcopy(diameters_smps)
    dmin=10/1000
    dmax=420/1000
    channels_dec=8
    channels=13
    delta=(dmax/dmin)**(1/((np.log10(dmax/dmin)*channels_dec)))

    diam_min=[]
    diam_max=[]
    for i in range(len(diameters_smps)):
        diam_min.append(dmin)
        dmax=(dmin*delta)
        dmin=(dmin*delta)
        diam_max.append(dmax)

    diameters_smps['diam_min']=diam_min
    diameters_smps['diam_max']=diam_max
    return diameters_smps
diameters_smps=diam_smps(diameters_smps)
cols=[0,1,2,3,4,5,6,7,8,9,10,11,12]
data_smps.set_axis(cols, axis=1,inplace=True)
points=data_smps.resample('15min', label='right').count()>=10
data_smps_15avg=data_smps.resample('15min', label='right').mean()
data_smps_15avg=data_smps_15avg[points]
data_smps_15avg['Cn'] = data_smps_15avg.iloc[:, 0:(data_smps_15avg.shape[1])].sum(axis=1, min_count=1)
# We transform psd from number to mass in micrograms/m³
data_smps_mass_15avg = PSD_in_mass(data_smps_15avg, diameters_smps, '')
data_smps_15avg = data_smps_15avg * pow(10, 6)  # we transform Particles/cm³ to Particles/m³
dlogd_smps = [(math.log(diameters_smps.diam_max.iloc[idx] * pow(10, -6)) - math.log(
    diameters_smps.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters_smps))]

################# TIME PERIODS FOR FILES FROM DATALOGGER 1 ######################
# We specify the dates to have the same timestamp in all the measurements
# interval_of_study_start = '2019-09-03 11:15:00'
interval_of_study_start = '2021-08-11 17:30:00'
# interval_of_study_end = '2019-09-29 23:45:00'
interval_of_study_end = '2021-09-04 11:00:00'
smch1_avg15min = smch1_avg15min.loc[interval_of_study_start:interval_of_study_end]
smch2_avg15min = smch2_avg15min.loc[interval_of_study_start:interval_of_study_end]
smcv_avg15min = smcv_avg15min.loc[interval_of_study_start:interval_of_study_end]
# smch1_avg15min.iloc[u_star_law.u_star_law.isna().nonzero()[0], :] = np.nan
# smch2_avg15min.iloc[u_star_law.u_star_law.isna().nonzero()[0], :] = np.nan
# u_star_law.iloc[smch1_avg15min.smch1.isna().nonzero()[0], :] = np.nan
t_avg15min = t_avg15min.loc[interval_of_study_start:interval_of_study_end]
p_avg15min = p_avg15min.loc[interval_of_study_start:interval_of_study_end]
t005_avg15min = t005_avg15min.loc[interval_of_study_start:interval_of_study_end]
rh005_avg15min = rh005_avg15min.loc[interval_of_study_start:interval_of_study_end]
wspd_avg15min = wspd_avg15min.loc[interval_of_study_start:interval_of_study_end]
sdir_avg15min = sdir_avg15min.loc[interval_of_study_start:interval_of_study_end]
u_star_law = u_star_law.loc[interval_of_study_start:interval_of_study_end]
L_law = L_law.loc[interval_of_study_start:interval_of_study_end]
z0_law = z0_law.loc[interval_of_study_start:interval_of_study_end]
hfx_law = hfx_law.loc[interval_of_study_start:interval_of_study_end]
zeta_law = zeta_law.loc[interval_of_study_start:interval_of_study_end]
Q_avg15min = Q_avg15min.loc[interval_of_study_start:interval_of_study_end]
# We have less values of Q because data finish on 29sept at 23:45h so we add nans until 1oct 8h
Q_avg15min = Q_avg15min.reindex(
    pd.date_range(start=u_star_law.index[0], end=u_star_law.index[-1],
                  freq='900s'))  # Filling the gaps with NaN
psd_dataframe_upper_15avg_iceland= psd_dataframe_upper_15avg_iceland.loc[interval_of_study_start:interval_of_study_end]
psd_dataframe_upper_15avg_iceland_mass = psd_dataframe_upper_15avg_iceland_mass.loc[interval_of_study_start:interval_of_study_end]
psd_dataframe_lower_15avg_iceland = psd_dataframe_lower_15avg_iceland.loc[interval_of_study_start:interval_of_study_end]
psd_dataframe_lower_15avg_iceland_mass = psd_dataframe_lower_15avg_iceland_mass.loc[interval_of_study_start:interval_of_study_end]
F_diffusive_nb = F_diffusive_nb.loc[interval_of_study_start:interval_of_study_end]
F_diffusive_mass = F_diffusive_mass.loc[interval_of_study_start:interval_of_study_end]
sandblasting_eff = pd.DataFrame((F_diffusive_mass.Cn_mass / 10 ** (9)) / (Q_avg15min.Q_santri4_bf))
sandblasting_eff.iloc[(np.where(sandblasting_eff < 0))[0]] = np.nan


###We aggregate by two or three the intervals once the PSD has been transformed to mass
def aggregation_intervals(psd_dataframe_upper, psd_dataframe_lower, F_diffusive_nb,deposition_flux_nb_dry_dep,
                          diameters, nb_group_int, last_col):
    psd_dataframe_upper_aggregate = pd.DataFrame()
    psd_dataframe_lower_aggregate = pd.DataFrame()
    F_diffusive_nb_aggregate = pd.DataFrame()
    deposition_flux_nb_dry_dep_aggregate = pd.DataFrame()
    diameters_aggregate_min = []
    diameters_aggregate_max = []
    if last_col == True:
        psd_dataframe_upper = psd_dataframe_upper.iloc[:, :-1]  # To not use last column that contains Cn
        psd_dataframe_lower = psd_dataframe_lower.iloc[:, :-1]
        F_diffusive_nb = F_diffusive_nb.iloc[:, :-1]
        deposition_flux_nb_dry_dep = deposition_flux_nb_dry_dep.iloc[:, :-1]
    for idx, i in enumerate(range(0, psd_dataframe_upper.shape[1], nb_group_int)):
        psd_dataframe_upper_aggregate[idx] = (psd_dataframe_upper.iloc[:, i:i + nb_group_int]).sum(axis=1, min_count=1)
        psd_dataframe_lower_aggregate[idx] = (psd_dataframe_lower.iloc[:, i:i + nb_group_int]).sum(axis=1, min_count=1)
        F_diffusive_nb_aggregate[idx] = (F_diffusive_nb.iloc[:, i:i + nb_group_int]).sum(axis=1, min_count=1)
        deposition_flux_nb_dry_dep_aggregate[idx] = (deposition_flux_nb_dry_dep.iloc[:, i:i + nb_group_int]).sum(axis=1,
                                                                                                                 min_count=1)
        diameters_aggregate_min.append(diameters.diam_min[i])
        if nb_group_int == 4 and i == 60:
            diameters_aggregate_max.append(diameters.diam_max[i + nb_group_int - 2])
        else:
            diameters_aggregate_max.append(diameters.diam_max[i + nb_group_int - 1])

    diameters = pd.DataFrame({'diam_min': diameters_aggregate_min, 'diam_max': diameters_aggregate_max})
    # We calculate mean_diameter for each interval
    # diameters['diam_mean'] = diameters.diam_min + ((diameters.diam_max - diameters.diam_min) / 2)
    diameters['diam_mean'] = np.sqrt(diameters.diam_min * diameters.diam_max)

    return psd_dataframe_upper_aggregate, psd_dataframe_lower_aggregate, F_diffusive_nb_aggregate,deposition_flux_nb_dry_dep_aggregate, diameters

psd_dataframe_upper_aggregate, psd_dataframe_lower_aggregate, F_diffusive_nb_aggregate,deposition_flux_nb_dry_dep_aggregate, diameters_aggreg = aggregation_intervals(
    psd_dataframe_upper_15avg_iceland,
    psd_dataframe_lower_15avg_iceland, F_diffusive_nb,deposition_flux_nb_dry_dep, diameters_fidas_iceland, nb_group_int=5, last_col=True)
psd_dataframe_upper_mass_aggregate, psd_dataframe_lower_mass_aggregate, F_diffusive_mass_aggregate,deposition_flux_mass_dry_dep_aggregate, diameters_aggreg = aggregation_intervals(
    psd_dataframe_upper_15avg_iceland_mass,
    psd_dataframe_lower_15avg_iceland_mass, F_diffusive_mass, deposition_flux_mass_dry_dep,diameters_fidas_iceland, nb_group_int=5, last_col=True)

F_diffusive_nb_aggregate['Cn'] = F_diffusive_nb_aggregate.iloc[:, 0:(F_diffusive_nb_aggregate.shape[1])].sum(axis=1, min_count=1)
F_diffusive_mass_aggregate['Cn_mass'] = F_diffusive_mass_aggregate.iloc[:, 0:(F_diffusive_mass_aggregate.shape[1])].sum(axis=1, min_count=1)

# We create new sectors of wind direction only two directions
limits_sectors = [((sdir_avg15min.sdir02 >= 330) & (sdir_avg15min.sdir02 <= 360)) |
                  ((sdir_avg15min.sdir02 >= 0) & (sdir_avg15min.sdir02 < 150)),
                  ((sdir_avg15min.sdir02 >= 150) & (sdir_avg15min.sdir02 < 330))]
limits_sectors_labels = [
    '((sdir_avg15min.sdir02 >= 330) & (sdir_avg15min.sdir02 <= 360))|((sdir_avg15min.sdir02 >= 0) & (sdir_avg15min.sdir02 < 150))',
    '((sdir_avg15min.sdir02 >= 150) & (sdir_avg15min.sdir02 < 330))']


#limits_sectors = [((sdir_avg15min.sdir02 >= 180) & (sdir_avg15min.sdir02 <270)),
#                  ((sdir_avg15min.sdir02 >= 270) & (sdir_avg15min.sdir02 < 360))]
#limits_sectors_labels = [
#    '((sdir_avg15min.sdir02 >= 180) & (sdir_avg15min.sdir02 < 270))',
#    '((sdir_avg15min.sdir02 >= 270) & (sdir_avg15min.sdir02 < 360))']

lower_limit_PSD_bin=1
upper_limit_PSD_bin=11
upper_limit_PSD=True

if lower_limit_PSD_bin==1:
    dlogd = [(math.log(diameters_aggreg.diam_max.iloc[idx] * pow(10, -6)) - math.log(
        diameters_aggreg.diam_min.iloc[idx] * pow(10, -6)))
             for idx in range(len(diameters_aggreg))]
else:
    dlogd = [(math.log(diameters_fidas_iceland.diam_max.iloc[idx] * pow(10, -6)) - math.log(diameters_fidas_iceland.diam_min.iloc[idx] * pow(10, -6)))
             for idx in range(len(diameters_fidas_iceland))]




def plot_fig01(t_avg15min, t005_avg15min, rh005_avg15min, wspd_avg15min, sdir_avg15min, lab_15min, x, path_folder):
    # dataframe_15min, dataframe_1h and dataframe_2h must contain a column called "Cn" which is the total amount of particles (cm⁻3) in the whole range
    # dataframe_15min_mass, dataframe_1h_mass and dataframe_2h_mass must contain a column called "Cn_mass" which is the total amount of mass (microgr/m3) in the whole range
    # lab_15min, lab_1h, lab_2h : labels of the lines plotted in the figures
    # Title of the whole plot: example -> Fidas1 or Fidas2
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    # diameters is a dataframe containing 3 columns called "diam_min", "diam_mean" and "diam_max"
    # type_mean_diam=='mean' or type_mean_diam=='log_mean'
    # If we choose mean this means we use the intermediate value between the two ends of each size interval
    # if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    # yaxis_log == True or ==False
    # rel_conc == True or ==False
    # type_mean_diam=='mean' or type_mean_diam=='log_mean'
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    hours, dateFmt, xlocator = type_plot(x)
    plt.rc('ytick', labelsize=18)
    plt.rc('xtick', labelsize=18)
    # yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
    # rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes

    gs_top = plt.GridSpec(5, 1, hspace=0.07)
    gs_base = plt.GridSpec(7, 1, hspace=0.26)
    fig = plt.figure()
    ax_top = fig.add_subplot(gs_top[0, :])  # Need to create the first one to share...
    other_axes_top = [fig.add_subplot(gs_top[i, :], sharex=ax_top) for i in range(1, 5)]
    top_axes = [ax_top] + other_axes_top


    # Hide shared x-tick labels
    for ax in top_axes[:-1]:
        plt.setp(ax.get_xticklabels(), visible=False)

    ax7 = top_axes[0]
    # Subplot air temperature
    ax7.plot(t_avg15min.index, t_avg15min['t01'], label='1m', color='#CD3700')  # color=[0,0.83,1]
    ax7.plot(t_avg15min.index, t_avg15min['t02'], label='2m', color='#EEC900')  # color=[0.67, 1,0.3]
    ax7.plot(t_avg15min.index, t_avg15min['t04'], label='4m', color='#87CEFF')  # color=[1,0.7,0]
    ax7.plot(t_avg15min.index, t_avg15min['t08'], label='8m', color='#3A5FCD')  # color=[0.5,0,0]
    # colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']

    # ax7.set_ylabel('Temperature (º)', fontsize=14)
    ax7.set_ylim(bottom=0, top=30)
    # ax2.margins(0)
    leg = ax7.legend(framealpha=0.8, frameon=True, borderpad=0.07, fontsize=18, markerscale=10, loc='best', ncol=4)
    leg_lines = leg.get_lines()
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    ax7.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax7.grid(b=True, which='major', color='k', linestyle='-')
    ax7.grid(b=True, which='minor', color='grey', linestyle='--')
    ax7.set_xlim(t_avg15min.index[0], t_avg15min.index[len(t_avg15min.index) - 1])
    ax7.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax7.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax7.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    #for index_lines in u_star_law[u_star_law.u_star_law > 0.15].index:
    #    ax7.axvline(x=index_lines, color='grey', alpha=0.2)

    ax8 = top_axes[1]
    # Subplot temp and relative humidity at 0.5m
    ax9 = ax8.twinx()
    ax9.set_ylabel('RH (%)', fontsize=18)
    ax9.set_yticks(np.linspace(40, 100, 7))
    ax9.set_ylim(40, 100)
    ax9.yaxis.set_minor_locator(AutoMinorLocator(2))
    lns2 = ax9.plot(rh005_avg15min.index, rh005_avg15min['rh005'], label='RH 0.5m', color='#008B00')
    lns1 = ax8.plot(t005_avg15min.index, t005_avg15min['t005'], label='Temp. 0.5m', color='#8B0000')
    lns = lns1 + lns2
    labs = [l.get_label() for l in lns]
    leg = ax8.legend(lns, labs, loc='upper right', borderpad=0.07, fontsize=18, markerscale=10, ncol=2)  # Legend
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    # ax8.set_ylabel('Temperature (º)',fontsize=14)
    plt.rc('ytick', labelsize=13)
    ax8.grid(b=True, which='major', color='k', linestyle='-')
    ax8.grid(b=True, which='minor', color='grey', linestyle='--')
    ax8.set_yticks(np.linspace(0, 30, 7))
    ax8.set_ylim(0, 30)
    ax8.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax8.set_xlim(rh005_avg15min.index[0], rh005_avg15min.index[len(rh005_avg15min.index) - 1])
    ax8.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax8.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax8.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    #for index_lines in u_star_law[u_star_law.u_star_law > 0.15].index:
    #    ax8.axvline(x=index_lines, color='grey', alpha=0.2)
    # fig, (ax5, ax6, ax7, ax8,ax9,ax1,ax3) = plt.subplots(7, sharex=True,gridspec_kw={'height_ratios': [1, 1,1,1,1,0.8,0.8],'hspace': 0.09})

    ax9 = top_axes[2]
    # Subplot air temperature
    ax9.plot(p_avg15min.index, p_avg15min['p015'], label='1.5m', color='#8B0000')  # color=[0,0.83,1]
    # colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']

    # ax7.set_ylabel('Temperature (º)', fontsize=14)
    # ax9.set_ylim(bottom=15, top=45)
    # ax2.margins(0)
    leg = ax9.legend(framealpha=0.8, frameon=True, borderpad=0.07, fontsize=18, markerscale=10, loc='best', ncol=4)
    leg_lines = leg.get_lines()
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    ax9.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax9.grid(b=True, which='major', color='k', linestyle='-')
    ax9.grid(b=True, which='minor', color='grey', linestyle='--')
    ax9.set_xlim(p_avg15min.index[0], p_avg15min.index[len(p_avg15min.index) - 1])
    ax9.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax9.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax9.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    #for index_lines in u_star_law[u_star_law.u_star_law > 0.15].index:
    #    ax9.axvline(x=index_lines, color='grey', alpha=0.2)

    ax5 = top_axes[3]
    # Subplot wind speed
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd004'], label='0.4m', color='#8B0000')
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd008'], label='0.8m', color='#EE6A50')
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd02'], label='2m', color='#EEC900')
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd05'], label='5m', color='#63B8FF')
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd10'], label='10m', color='#00008B')
    # colors: (252 / 255, 209 / 255, 197 / 255), (112 / 255, 160 / 255, 205 / 255), (178 / 255, 178 / 255, 178 / 255), (128 / 255, 205 / 255, 193 / 255),(153 / 255, 0 / 255, 2 / 255)
    # colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']

    # ax5.set_ylabel('Wind (m/s)', fontsize=18)
    ax5.set_ylim(bottom=0, top=20)
    # ax2.margins(0)
    leg = ax5.legend(framealpha=0.5, frameon=True, borderpad=0.07, fontsize=18, markerscale=10, loc='best', ncol=5)
    leg_lines = leg.get_lines()
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    ax5.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax5.grid(b=True, which='major', color='k', linestyle='-')
    ax5.grid(b=True, which='minor', color='grey', linestyle='--')
    ax5.set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index) - 1])
    ax5.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax5.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax5.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    #for index_lines in u_star_law[u_star_law.u_star_law > 0.15].index:
    #    ax5.axvline(x=index_lines, color='grey', alpha=0.2)

    # ax6 = ax5.twinx()
    # mn, mx = ax5.get_ylim()
    # ax6.set_ylim(mn * 3600 / 1000, mx * 3600 / 1000)
    # ax6.set_yticks(np.linspace(mn, mx * 3600 / 1000, 7))
    # ax6.set_ylabel('Wind (km/h)', fontsize=16)

    # Subplot wind direction
    ax6 = top_axes[4]
    #for index_lines in sdir_avg15min.sdir02[u_star_law.u_star_law > 0.15]:
    #    ax6.axhline(y=index_lines, color='grey', alpha=0.05)
    ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir004'], label='Wind dir. 0.4m', color='#8B0000', s=0.5)
    ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir008'], label='Wind dir. 0.8m', color='#EE6A50', s=0.5)
    ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir02'], label='Wind dir. 2m', color='#EEC900', s=0.5)
    ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir05'], label='Wind dir. 5m', color='#63B8FF', s=0.5)
    ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir10'], label='Wind dir. 10m', color='#00008B', s=0.5)
    # ax6.set_ylabel('Wind Dir. (º)', fontsize=18)
    ax6.set_ylim(bottom=0, top=360)
    ax6.yaxis.set_major_locator(mticker.FixedLocator([0, 90, 180, 270, 360]))
    ax6.yaxis.set_minor_locator(AutoMinorLocator(2))
    # ax6.yaxis.set_minor_locator(mticker.FixedLocator([45,135,225,315]))
    # ax6.legend(bbox_to_anchor=(0.984, 0.236),handletextpad=0.04,framealpha=0.5, frameon=False, fontsize=12, markerscale=7, loc='best', ncol=1)
    ax6.grid(b=True, which='major', color='k', linestyle='-')
    ax6.grid(b=True, which='minor', color='grey', linestyle='--')
    ax6.set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index) - 1])
    ax6.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax6.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax6.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    ax6.tick_params(axis='x', labelsize=18)
    for index, label in enumerate(ax6.xaxis.get_ticklabels()):
        if index % 2 != 0:
            label.set_visible(False)
    fig.text(0.085, 0.76, 'Temperature (°C)', fontsize=17, rotation=90)
    fig.text(0.080, 0.88, '(a)', fontsize=17)
    fig.text(0.085, 0.615, 'Temperature (°C)', fontsize=17, rotation=90)
    fig.text(0.080, 0.72, '(b)', fontsize=17)
    fig.text(0.085, 0.47, 'Pressure (hPa)', fontsize=17, rotation=90)
    fig.text(0.080, 0.565, '(c)', fontsize=17)
    fig.text(0.085, 0.31, 'Wind (ms⁻¹)', fontsize=17, rotation=90)
    fig.text(0.080, 0.41, '(d)', fontsize=17)
    fig.text(0.085, 0.15, 'Wind Dir. (°)', fontsize=17, rotation=90)
    fig.text(0.080, 0.25, '(e)', fontsize=17)

    fig.tight_layout()
    fig.set_size_inches(21, 23)
    name = '/fig01_iceland_meteo.png'
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=150)



plot_fig01(t_avg15min, t005_avg15min, rh005_avg15min, wspd_avg15min, sdir_avg15min, '15min_avg', 2, path_folder)


def plot_fig01_extended(u_star_law, t_avg15min, t005_avg15min, rh005_avg15min, wspd_avg15min, sdir_avg15min, dataframe_15min,
               dataframe_15min_mass, diameters, type_mean_diam, lab_15min, x, yaxis_log, rel_conc, path_folder):
    # dataframe_15min, dataframe_1h and dataframe_2h must contain a column called "Cn" which is the total amount of particles (cm⁻3) in the whole range
    # dataframe_15min_mass, dataframe_1h_mass and dataframe_2h_mass must contain a column called "Cn_mass" which is the total amount of mass (microgr/m3) in the whole range
    # lab_15min, lab_1h, lab_2h : labels of the lines plotted in the figures
    # Title of the whole plot: example -> Fidas1 or Fidas2
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    # diameters is a dataframe containing 3 columns called "diam_min", "diam_mean" and "diam_max"
    # type_mean_diam=='mean' or type_mean_diam=='log_mean'
    # If we choose mean this means we use the intermediate value between the two ends of each size interval
    # if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    # yaxis_log == True or ==False
    # rel_conc == True or ==False
    # type_mean_diam=='mean' or type_mean_diam=='log_mean'
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    hours, dateFmt, xlocator = type_plot(x)
    plt.rc('ytick', labelsize=18)
    plt.rc('xtick', labelsize=18)
    # yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
    # rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes
    mean_log_diam = np.sqrt(diameters.diam_min * diameters.diam_max)
    if type_mean_diam == 'log_mean':
        diameters.diam_mean = mean_log_diam

    last_col = dataframe_15min.shape[1] - 1

    gs_top = plt.GridSpec(7, 1, hspace=0.07)
    gs_base = plt.GridSpec(7, 1, hspace=0.26)
    fig = plt.figure()
    ax_top = fig.add_subplot(gs_top[0, :])  # Need to create the first one to share...
    other_axes_top = [fig.add_subplot(gs_top[i, :], sharex=ax_top) for i in range(1, 5)]
    top_axes = [ax_top] + other_axes_top

    ax_bo = fig.add_subplot(gs_base[5, :])  # Need to create the first one to share...
    other_axes_bo = [fig.add_subplot(gs_base[i, :], sharex=ax_bo) for i in range(6, 7)]
    bottom_axes = [ax_bo] + other_axes_bo

    # Hide shared x-tick labels
    for ax in top_axes:
        plt.setp(ax.get_xticklabels(), visible=False)
    for ax in bottom_axes[:-1]:
        plt.setp(ax.get_xticklabels(), visible=False)

    ax7 = top_axes[0]
    # Subplot air temperature
    ax7.plot(t_avg15min.index, t_avg15min['t01'], label='1m', color='#CD3700')  # color=[0,0.83,1]
    ax7.plot(t_avg15min.index, t_avg15min['t02'], label='2m', color='#EEC900')  # color=[0.67, 1,0.3]
    ax7.plot(t_avg15min.index, t_avg15min['t04'], label='4m', color='#87CEFF')  # color=[1,0.7,0]
    ax7.plot(t_avg15min.index, t_avg15min['t08'], label='8m', color='#3A5FCD')  # color=[0.5,0,0]
    # colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']

    # ax7.set_ylabel('Temperature (º)', fontsize=14)
    ax7.set_ylim(bottom=0, top=30)
    # ax2.margins(0)
    leg = ax7.legend(framealpha=0.8, frameon=True, borderpad=0.07, fontsize=18, markerscale=10, loc='best', ncol=4)
    leg_lines = leg.get_lines()
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    ax7.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax7.grid(b=True, which='major', color='k', linestyle='-')
    ax7.grid(b=True, which='minor', color='grey', linestyle='--')
    ax7.set_xlim(t_avg15min.index[0], t_avg15min.index[len(t_avg15min.index) - 1])
    ax7.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax7.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax7.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    for index_lines in u_star_law[u_star_law.u_star_law > 0.15].index:
        ax7.axvline(x=index_lines, color='grey', alpha=0.2)

    ax8 = top_axes[1]
    # Subplot temp and relative humidity at 0.5m
    ax9 = ax8.twinx()
    ax9.set_ylabel('RH (%)', fontsize=18)
    ax9.set_yticks(np.linspace(40, 100, 7))
    ax9.set_ylim(40, 100)
    ax9.yaxis.set_minor_locator(AutoMinorLocator(2))
    lns2 = ax9.plot(rh005_avg15min.index, rh005_avg15min['rh005'], label='RH 0.5m', color='#008B00')
    lns1 = ax8.plot(t005_avg15min.index, t005_avg15min['t005'], label='Temp. 0.5m', color='#8B0000')
    lns = lns1 + lns2
    labs = [l.get_label() for l in lns]
    leg = ax8.legend(lns, labs, loc='upper right', borderpad=0.07, fontsize=18, markerscale=10, ncol=2)  # Legend
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    # ax8.set_ylabel('Temperature (º)',fontsize=14)
    plt.rc('ytick', labelsize=13)
    ax8.grid(b=True, which='major', color='k', linestyle='-')
    ax8.grid(b=True, which='minor', color='grey', linestyle='--')
    ax8.set_yticks(np.linspace(0, 30, 7))
    ax8.set_ylim(0, 30)
    ax8.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax8.set_xlim(rh005_avg15min.index[0], rh005_avg15min.index[len(rh005_avg15min.index) - 1])
    ax8.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax8.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax8.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    for index_lines in u_star_law[u_star_law.u_star_law > 0.15].index:
        ax8.axvline(x=index_lines, color='grey', alpha=0.2)
    # fig, (ax5, ax6, ax7, ax8,ax9,ax1,ax3) = plt.subplots(7, sharex=True,gridspec_kw={'height_ratios': [1, 1,1,1,1,0.8,0.8],'hspace': 0.09})

    ax9 = top_axes[2]
    # Subplot air temperature
    ax9.plot(p_avg15min.index, p_avg15min['p015'], label='1.5m', color='#8B0000')  # color=[0,0.83,1]
    # colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']

    # ax7.set_ylabel('Temperature (º)', fontsize=14)
    # ax9.set_ylim(bottom=15, top=45)
    # ax2.margins(0)
    leg = ax9.legend(framealpha=0.8, frameon=True, borderpad=0.07, fontsize=18, markerscale=10, loc='best', ncol=4)
    leg_lines = leg.get_lines()
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    ax9.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax9.grid(b=True, which='major', color='k', linestyle='-')
    ax9.grid(b=True, which='minor', color='grey', linestyle='--')
    ax9.set_xlim(p_avg15min.index[0], p_avg15min.index[len(p_avg15min.index) - 1])
    ax9.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax9.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax9.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    for index_lines in u_star_law[u_star_law.u_star_law > 0.15].index:
        ax9.axvline(x=index_lines, color='grey', alpha=0.2)

    ax5 = top_axes[3]
    # Subplot wind speed
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd004'], label='0.4m', color='#8B0000')
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd008'], label='0.8m', color='#EE6A50')
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd02'], label='2m', color='#EEC900')
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd05'], label='5m', color='#63B8FF')
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd10'], label='10m', color='#00008B')
    # colors: (252 / 255, 209 / 255, 197 / 255), (112 / 255, 160 / 255, 205 / 255), (178 / 255, 178 / 255, 178 / 255), (128 / 255, 205 / 255, 193 / 255),(153 / 255, 0 / 255, 2 / 255)
    # colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']

    # ax5.set_ylabel('Wind (m/s)', fontsize=18)
    ax5.set_ylim(bottom=0, top=20)
    # ax2.margins(0)
    leg = ax5.legend(framealpha=0.5, frameon=True, borderpad=0.07, fontsize=18, markerscale=10, loc='best', ncol=5)
    leg_lines = leg.get_lines()
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    ax5.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax5.grid(b=True, which='major', color='k', linestyle='-')
    ax5.grid(b=True, which='minor', color='grey', linestyle='--')
    ax5.set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index) - 1])
    ax5.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax5.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax5.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    for index_lines in u_star_law[u_star_law.u_star_law > 0.15].index:
        ax5.axvline(x=index_lines, color='grey', alpha=0.2)

    # ax6 = ax5.twinx()
    # mn, mx = ax5.get_ylim()
    # ax6.set_ylim(mn * 3600 / 1000, mx * 3600 / 1000)
    # ax6.set_yticks(np.linspace(mn, mx * 3600 / 1000, 7))
    # ax6.set_ylabel('Wind (km/h)', fontsize=16)

    # Subplot wind direction
    ax6 = top_axes[4]
    for index_lines in sdir_avg15min.sdir02[u_star_law.u_star_law > 0.15]:
        ax6.axhline(y=index_lines, color='grey', alpha=0.05)
    ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir004'], label='Wind dir. 0.4m', color='#8B0000', s=0.5)
    ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir008'], label='Wind dir. 0.8m', color='#EE6A50', s=0.5)
    ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir02'], label='Wind dir. 2m', color='#EEC900', s=0.5)
    ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir05'], label='Wind dir. 5m', color='#63B8FF', s=0.5)
    ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir10'], label='Wind dir. 10m', color='#00008B', s=0.5)
    # ax6.set_ylabel('Wind Dir. (º)', fontsize=18)
    ax6.set_ylim(bottom=0, top=360)
    ax6.yaxis.set_major_locator(mticker.FixedLocator([0, 90, 180, 270, 360]))
    ax6.yaxis.set_minor_locator(AutoMinorLocator(2))
    # ax6.yaxis.set_minor_locator(mticker.FixedLocator([45,135,225,315]))
    # ax6.legend(bbox_to_anchor=(0.984, 0.236),handletextpad=0.04,framealpha=0.5, frameon=False, fontsize=12, markerscale=7, loc='best', ncol=1)
    ax6.grid(b=True, which='major', color='k', linestyle='-')
    ax6.grid(b=True, which='minor', color='grey', linestyle='--')
    ax6.set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index) - 1])
    ax6.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax6.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax6.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    ax6.tick_params(axis='x', labelsize=18)

    # Subplot total number particles
    ax1 = bottom_axes[0]
    ax1.plot(dataframe_15min.index,
             dataframe_15min['Cn'], label=lab_15min, color='black')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax1.set_ylabel(' Number conc.(# m⁻³)', fontsize=18)
    # ax1.set_ylabel(' Number conc. 0.20-17.78µm (# m⁻³)',fontsize=18)
    ax1.set_yscale('log')
    # ax1.set_ylim(bottom=0, top = 1200)
    ax1.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=18)
    plt.rc('xtick', labelsize=18)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    # ax1.yaxis.set_minor_locator(AutoMinorLocator())

    colors_new_cmap = ['#00008B', '#104E8B', '#436EEE', '#63B8FF', '#76EEC6', '#EEC900', '#CD8162', '#8B5A00',
                       '#8B2323']
    b = []
    for i in colors_new_cmap:
        b.append(mpl.colors.to_hex(i))

    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        'Custom cmap', b, 8)

    ax2 = ax1.twinx()
    CS = ax2.contourf(dataframe_15min.index, diameters.diam_mean, np.transpose(dataframe_15min.iloc[:, 0:last_col]),
                      locator=ticker.LogLocator(), cmap=cmap, alpha=0.5)
    if yaxis_log == True:
        ax2.set_yscale('log')
    p2 = ax2.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.3147, p2[2] - p2[0], 0.006])
    cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out', length=1, pad=-0.02, labelsize=14)
    cbar.solids.set(alpha=0.8)
    if rel_conc == True:
        cbar.set_label('% Nb. concent. per bin between 0.39-42.17µm (%)', fontsize=12, labelpad=-11, y=0.8)
    else:
        cbar.set_label('Nb. concent. per bin between 0.39-42.17µm (# m⁻³)', fontsize=12, labelpad=-11, y=0.8)
    ax2.set_ylabel('$\mathregular{D_i}$ (μm)', fontsize=18)
    ax2.set_ylim(diameters.diam_mean.min(), diameters.diam_mean.max())
    leg1 = ax1.legend(frameon=False, fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax1.set_zorder(ax2.get_zorder() + 1)
    ax1.patch.set_visible(False)
    # ax2.add_artist(leg1)
    # leg1.remove()
    ax1.set_xlim(dataframe_15min.index[0], dataframe_15min.index[len(dataframe_15min.index) - 1])
    # ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    # Subplot mass concent 15min
    ax3 = bottom_axes[1]
    ax3.plot(dataframe_15min_mass.index,
             dataframe_15min_mass['Cn_mass'], label=lab_15min, color='black')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax3.set_ylabel(' Mass conc.(μgm⁻³)', fontsize=18)
    ax3.set_yscale('log')
    # ax1.set_ylim(bottom=0, top = 1200)
    ax3.tick_params(axis='both', labelsize=18)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    # ax1.yaxis.set_minor_locator(AutoMinorLocator())

    # 8B7500
    colors_new_cmap = ['#00008B', '#104E8B', '#436EEE', '#63B8FF', '#76EEC6', '#EEC900', '#CD8162', '#8B7500',
                       '#8B5A00', '#8B2323']
    b = []
    for i in colors_new_cmap:
        b.append(mpl.colors.to_hex(i))

    cmap2 = mpl.colors.LinearSegmentedColormap.from_list(
        'Custom cmap', b, 9)
    ax4 = ax3.twinx()
    CS = ax4.contourf(dataframe_15min_mass.index, diameters.diam_mean,
                      np.transpose(dataframe_15min_mass.iloc[:, 0:last_col]),
                      locator=ticker.LogLocator(), cmap=cmap2, alpha=0.5)
    if yaxis_log == True:
        ax4.set_yscale('log')
    p2 = ax4.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.201, p2[2] - p2[0], 0.006])
    cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out', length=1, pad=-0.02, labelsize=14)
    cbar.solids.set(alpha=0.8)
    if rel_conc == True:
        cbar.set_label('% Mass concent. per bin between 0.39-42.17µm (%)', fontsize=12, labelpad=-11, y=0.8)
    else:
        cbar.set_label('Mass concent. per bin between 0.39-42.17µm (μgm⁻³)', fontsize=12, labelpad=-11, y=0.8)
    ax4.set_ylabel('$\mathregular{D_i}$ (μm)', fontsize=17)
    ax4.set_ylim(diameters.diam_mean.min(), diameters.diam_mean.max())
    leg1 = ax3.legend(frameon=False, fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax3.set_zorder(ax4.get_zorder() + 1)
    ax3.patch.set_visible(False)
    ax3.set_xlim(dataframe_15min_mass.index[0], dataframe_15min_mass.index[len(dataframe_15min_mass.index) - 1])
    ax3.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    for index, label in enumerate(ax3.xaxis.get_ticklabels()):
        if index % 2 != 0:
            label.set_visible(False)

    fig.text(0.086, 0.788, 'Temperature (°C)', fontsize=17, rotation=90)
    fig.text(0.07, 0.88, '(a)', fontsize=17)
    fig.text(0.086, 0.676, 'Temperature (°C)', fontsize=17, rotation=90)
    fig.text(0.07, 0.769, '(b)', fontsize=17)
    fig.text(0.086, 0.573, 'Pressure (hPa)', fontsize=17, rotation=90)
    fig.text(0.07, 0.658, '(c)', fontsize=17)
    fig.text(0.086, 0.469, 'Wind (ms⁻¹)', fontsize=17, rotation=90)
    fig.text(0.07, 0.547, '(d)', fontsize=17)
    fig.text(0.086, 0.350, 'Wind Dir. (°)', fontsize=17, rotation=90)
    fig.text(0.07, 0.438, '(e)', fontsize=17)
    fig.text(0.086, 0.217, ' C$_{l}^n$ (# m⁻³)', fontsize=17, rotation=90)
    fig.text(0.07, 0.32, '(f)', fontsize=17)
    fig.text(0.086, 0.097, ' C$_{l}^m$ (μgm⁻³)', fontsize=17, rotation=90)
    fig.text(0.07, 0.20, '(g)', fontsize=17)
    fig.tight_layout()
    fig.set_size_inches(21, 23)
    name = '/fig01_extended_iceland.png'
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=150)


plot_fig01_extended(u_star_law, t_avg15min, t005_avg15min, rh005_avg15min, wspd_avg15min, sdir_avg15min, psd_dataframe_lower_15avg_iceland,
           psd_dataframe_lower_15avg_iceland_mass, diameters_fidas_iceland, 'log_mean', '15min_avg', 2, True, False, path_folder)


def psd_relative(psd_dataframe_lower, psd_dataframe_lower_mass):
    # psd_dataframe_lower must contain a column called "Cn" with the total amount of particles
    # psd_dataframe_lower_mass must contain a column called "Cn_mass" with the total amount of particles
    psd_dataframe_lower_relative = []
    for idx, i in enumerate(psd_dataframe_lower.index):
        print(i, idx)
        psd_dataframe_lower_relative.append(((psd_dataframe_lower.loc[i]).iloc[0:-1]).apply(
            lambda x: x * 100 / (psd_dataframe_lower.Cn.iloc[idx])))

    psd_dataframe_lower_relative = pd.DataFrame(psd_dataframe_lower_relative)
    # We add a column with the total number of Cn for each timestep
    psd_dataframe_lower_relative['Cn'] = psd_dataframe_lower.Cn

    psd_dataframe_lower_mass_relative = []
    for idx, i in enumerate(psd_dataframe_lower_mass.index):
        print(i, idx)
        psd_dataframe_lower_mass_relative.append(((psd_dataframe_lower_mass.loc[i]).iloc[0:-1]).apply(
            lambda x: x * 100 / (psd_dataframe_lower_mass.Cn_mass.iloc[idx])))

    psd_dataframe_lower_mass_relative = pd.DataFrame(psd_dataframe_lower_mass_relative)
    # We add a column with the total number of Cn for each timestep
    psd_dataframe_lower_mass_relative['Cn_mass'] = psd_dataframe_lower_mass.Cn_mass

    return psd_dataframe_lower_relative, psd_dataframe_lower_mass_relative

def plot_total_nb_15min(dataframe_15min, dataframe_15min_mass, diameters, type_mean_diam, lab_15min, title, x,
                        yaxis_log, rel_conc, path_folder, name_png):
    """This function allows to create a plot of the PSD during a time series"""
    # dataframe_15min, dataframe_1h and dataframe_2h must contain a column called "Cn" which is the total amount of particles (cm⁻3) in the whole range
    # dataframe_15min_mass, dataframe_1h_mass and dataframe_2h_mass must contain a column called "Cn_mass" which is the total amount of mass (microgr/m3) in the whole range
    # lab_15min, lab_1h, lab_2h : labels of the lines plotted in the figures
    # Title of the whole plot: example -> Fidas1 or Fidas2
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    # diameters is a dataframe containing 3 columns called "diam_min", "diam_mean" and "diam_max"
    # type_mean_diam=='mean' or type_mean_diam=='log_mean'
    # If we choose mean this means we use the intermediate value between the two ends of each size interval
    # if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    # yaxis_log == True or ==False
    # rel_conc == True or ==False
    # type_mean_diam=='mean' or type_mean_diam=='log_mean'
    hours, dateFmt, xlocator = type_plot(x)

    # yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
    # rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes


    if type_mean_diam == 'log_mean':
        mean_log_diam = np.sqrt(diameters.diam_min * diameters.diam_max)
        diameters.diam_mean = mean_log_diam

    last_col = dataframe_15min.shape[1] - 1

    fig, ((ax1, ax3)) = plt.subplots(nrows=2, ncols=1, sharex='col', sharey=False,
                                     gridspec_kw={'hspace': 0.2, 'wspace': 0.3})
    # Subplot total number particles
    ax1.plot(dataframe_15min.index,
             dataframe_15min['Cn'], label=lab_15min, color='black')
    # ax1.scatter(dataframe_15min.index,
    # dataframe_15min['Cn'], color='black')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    ax1.set_ylabel('C$_{l}^n$ (# m⁻³)', fontsize=18)
    # ax1.set_ylabel(' Number conc. 0.20-17.78µm (# m⁻³)',fontsize=18)
    if yaxis_log == True:
        ax1.set_yscale('log')
    # ax1.set_ylim(bottom=10, top = 10**9)
    ax1.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    # ax1.yaxis.set_minor_locator(AutoMinorLocator())
    # n = np.linspace(1, 8, 8)
    # levels=np.power(10,n)
    colors_new_cmap = ['#00008B', '#104E8B', '#436EEE', '#63B8FF', '#76EEC6', '#EEC900', '#CD8162', '#8B5A00',
                       '#8B2323']
    b = []
    for i in colors_new_cmap:
        b.append(mpl.colors.to_hex(i))

    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        'Custom cmap', b, 8)
    ax2 = ax1.twinx()
    CS = ax2.contourf(dataframe_15min.index, diameters.diam_mean,
                      np.transpose(dataframe_15min.iloc[:, 0:last_col]),
                      locator=ticker.LogLocator(), cmap=cmap, alpha=0.5)
    if yaxis_log == True:
        ax2.set_yscale('log')
    p2 = ax2.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.884, p2[2] - p2[0], 0.018])
    cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out', length=2, pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% Nb. concent. per bin between 0.39-42.17µm (%)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('Nb. concent. per bin between 0.39-42.17µm (# m⁻³)', fontsize=13, labelpad=-10, y=0.8)
        # cbar.set_label('Number conc. 0.39-42µm (# m⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    ax2.set_ylabel('$\mathregular{D_i}$ (μm)', fontsize=18)
    ax2.set_ylim(diameters.diam_mean.min(), diameters.diam_mean.max())
    leg1 = ax1.legend(frameon=False, fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax1.set_zorder(ax2.get_zorder() + 1)
    ax1.patch.set_visible(False)

    # ax2.add_artist(leg1)
    # leg1.remove()
    ax1.set_xlim(dataframe_15min.index[0], dataframe_15min.index[len(dataframe_15min.index) - 1])
    # ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    # Subplot mass concent 15min
    ax3.plot(dataframe_15min_mass.index,
             dataframe_15min_mass['Cn_mass'], label=lab_15min, color='black')
    # ax3.scatter(dataframe_15min_mass.index,
    # dataframe_15min_mass['Cn_mass'], color='black')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    ax3.set_ylabel('C$_{l}^m$ (μgm⁻³)', fontsize=18)
    if yaxis_log == True:
        ax3.set_yscale('log')
    # ax3.set_ylim(bottom=10**-4, top = 7*10**5)
    ax3.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    # ax1.yaxis.set_minor_locator(AutoMinorLocator())
    # n = np.linspace(-4, 5, 10)
    # levels=np.power(10,n)
    ax4 = ax3.twinx()
    CS = ax4.contourf(dataframe_15min_mass.index, diameters.diam_mean,
                      np.transpose(dataframe_15min_mass.iloc[:, 0:last_col]),
                      locator=ticker.LogLocator(), cmap=cmap, alpha=0.5)
    if yaxis_log == True:
        ax4.set_yscale('log')
    p2 = ax4.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.465, p2[2] - p2[0], 0.018])
    cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out', length=2, pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% Mass concent. per bin between 0.39-42.17µm (%)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('Mass concent. per bin between 0.39-42.17µm (μgm⁻³)', fontsize=13, labelpad=-10, y=0.8)
        # cbar.set_label('Mass conc. 0.39-42µm (μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    ax4.set_ylabel('$\mathregular{D_i}$ (μm)', fontsize=18)
    ax4.set_ylim(diameters.diam_mean.min(), diameters.diam_mean.max())
    leg1 = ax3.legend(frameon=False, fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax3.set_zorder(ax4.get_zorder() + 1)
    ax3.patch.set_visible(False)
    ax3.set_xlim(dataframe_15min_mass.index[0], dataframe_15min_mass.index[len(dataframe_15min_mass.index) - 1])
    ax3.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    if x == 2:
        for index, label in enumerate(ax3.xaxis.get_ticklabels()):
            if index % 2 != 0:
                label.set_visible(False)
    # ax3.tick_params(axis='x',rotation=30)
    fig.set_size_inches(20, 10)
    # fig.text(0.08, 0.5, ' Number conc. 0.20-17.78µm (# m⁻³)',fontsize=18,va='center', rotation='vertical',weight='bold')
    # fig.text(0.52, 0.5, ' Mass conc. 0.20-17.78µm (μgm⁻³)',fontsize=18, va='center', rotation='vertical',weight='bold')
    fig.suptitle(title, fontsize=25)
    fig.savefig(path_folder + name_png)


#plot_fig01appendix(diameters_fidas_iceland, path_folder)
# Relative number and mass lower fidas
psd_dataframe_lower_rel, psd_dataframe_lower_mass_rel = psd_relative(psd_dataframe_lower_15avg_iceland,
                                                                     psd_dataframe_lower_15avg_iceland_mass)
plot_total_nb_15min(psd_dataframe_lower_rel, psd_dataframe_lower_mass_rel, diameters, 'log_mean', '15min_avg',
                    'FidasL concentrations', 2, True, True, path_folder,
                    'fig01_appendix_relative_terms')

###SMPS
# Relative number and mass lower fidas
data_smps_rel, data_smps_mass_rel = psd_relative(data_smps_15avg,data_smps_mass_15avg)
plot_total_nb_15min(data_smps_rel, data_smps_mass_rel, diameters_smps, '', '15min_avg',
                    'SMPs concentrations', 2, True, True, path_folder,
                    'fig01_appendix_relative_terms_smps_15min')
plot_total_nb_15min(data_smps_15avg, data_smps_mass_15avg, diameters_smps, '', '15min_avg',
                    'SMPs concentrations', 2, True, False, path_folder,
                    'fig01_appendix_absolute_terms_smps_15min')

def plot_windrose_appendix(dataframe_wsp, dataframe_sdi, bins, wspd_var, sdir_var, lab_height, lab_title_legend,
                           path_folder, name):
    dataframe_wspd = copy.deepcopy(dataframe_wsp)
    dataframe_sdir = copy.deepcopy(dataframe_sdi)

    dataframe_wspd.iloc[dataframe_sdir[sdir_var].isna().nonzero()[0], :] = np.nan
    dataframe_sdir.iloc[dataframe_wspd[wspd_var].isna().nonzero()[0], :] = np.nan

    dataframe_sdir = dataframe_sdir[sdir_var].dropna()
    dataframe_wspd = dataframe_wspd[wspd_var].dropna()

    new_labels = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]
    ax = WindroseAxes.from_ax(theta_labels=new_labels)
    ax.radii_angle = 157.5
    colors_new_cmap = ['#CD919E', '#8B2323', '#8B5A00', '#CD8162', '#EEC900', '#66CDAA', '#00008B',
                       '#EE1289']
    #colors_new_cmap = ['#CD919E', '#8B2323', '#8B5A00', '#CD8162', '#EEC900', '#66CDAA', '#EEEE00', '#00008B',
    #                   '#EE1289']
    # colors_new_cmap = ['#1874CD', '#00008B', '#EEEE00', '#66CDAA', '#EEC900', '#CD8162', '#8B5A00',
    #                   '#8B2323', '#CD919E']
    if bins != 0:
        bins = bins
    else:
        bins = len(colors_new_cmap)
    ax.bar(np.array(dataframe_sdir), np.array(dataframe_wspd), nsector=16, normed=True, opening=0.95
           , colors=colors_new_cmap, bins=bins)  # edgecolor='white'
    ax.set_legend(title=lab_title_legend, loc=4, decimal_places=2)
    ax.tick_params('both', labelsize=20)
    plt.setp(ax.get_legend().get_texts(), fontsize='20')  # for legend text
    plt.setp(ax.get_legend().get_title(), fontsize='20')  # for legend title
    ax.set_title(lab_height, fontsize=24)
    # plt.gca().tight_layout()
    # plt.gca().set_size_inches(18, 12)
    # plt.savefig(path_folder + name, bbox_inches='tight', dpi=300)


plot_windrose_appendix(wspd_avg15min, sdir_avg15min, [0, 2.5, 5, 7.5, 10, 12.5, 15, 17.5], 'wspd02',
                           'sdir02', 'Wind direction 2 m', 'Wind speed (ms⁻¹)', path_folder,
                           'wind_rose_iceland2m.png')
plot_windrose_appendix(u_star_law, sdir_avg15min, [0, 0.1, 0.2, 0.3, 0.4,0.5,0.6,0.7], 'u_star_law',
                       'sdir02', 'Wind direction 2 m', 'Friction velocity (ms⁻¹)', path_folder,
                       'wind_rose_friction_vel.png')
plot_windrose_appendix(zeta_law, sdir_avg15min, [-3,-1, -0.5,-0.1, 0,0.1, 0.5,1], 'zeta_law',
                       'sdir02', 'Wind direction 2 m', 'z/L', path_folder,
                       'wind_rose_z_L.png')


def plot_fig03(u_star_law, zeta_law, Q_avg15min, dataframe_15mi, dataframe_15min_mas,
               sandblasting_eff, diameters, type_mean_diam, lab_15min, x, yaxis_log, rel_conc, path_folder):
    # dataframe_15min, dataframe_1h and dataframe_2h must contain a column called "Cn" which is the total amount of particles (cm⁻3) in the whole range
    # dataframe_15min_mass, dataframe_1h_mass and dataframe_2h_mass must contain a column called "Cn_mass" which is the total amount of mass (microgr/m3) in the whole range
    # lab_15min, lab_1h, lab_2h : labels of the lines plotted in the figures
    # Title of the whole plot: example -> Fidas1 or Fidas2
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    # diameters is a dataframe containing 3 columns called "diam_min", "diam_mean" and "diam_max"
    # type_mean_diam=='mean' or type_mean_diam=='log_mean'
    # If we choose mean this means we use the intermediate value between the two ends of each size interval
    # if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    # yaxis_log == True or ==False
    # rel_conc == True or ==False
    # type_mean_diam=='mean' or type_mean_diam=='log_mean'
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    hours, dateFmt, xlocator = type_plot(x)
    plt.rc('ytick', labelsize=18)
    plt.rc('xtick', labelsize=18)
    # yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
    # rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes
    mean_log_diam = np.sqrt(diameters.diam_min * diameters.diam_max)
    if type_mean_diam == 'log_mean':
        diameters.diam_mean = mean_log_diam

    last_col = dataframe_15mi.shape[1] - 1

    gs_top = plt.GridSpec(5, 1, hspace=0.07)
    gs_base = plt.GridSpec(5, 1, top=0.87, hspace=0.2)
    fig = plt.figure()
    ax_top = fig.add_subplot(gs_top[0, :])  # Need to create the first one to share...
    other_axes_top = [fig.add_subplot(gs_top[i, :], sharex=ax_top) for i in range(1, 3)]
    top_axes = [ax_top] + other_axes_top

    ax_bo = fig.add_subplot(gs_base[3, :])  # Need to create the first one to share...
    other_axes_bo = [fig.add_subplot(gs_base[i, :], sharex=ax_bo) for i in range(4, 5)]
    bottom_axes = [ax_bo] + other_axes_bo

    # Hide shared x-tick labels
    for ax in top_axes[:]:
        plt.setp(ax.get_xticklabels(), visible=False)
    for ax in bottom_axes[:-1]:
        plt.setp(ax.get_xticklabels(), visible=False)

    # Subplot friction velocity
    ax7 = top_axes[0]
    ax7.plot(u_star_law.index, u_star_law['u_star_law'], color="black")
    ax7.scatter(u_star_law.index, u_star_law['u_star_law'], s=2, color='black')
    # ax7.set_ylabel('u* (ms⁻¹)', fontsize=18)
    ax7.set_ylim(bottom=0, top=1)
    ax7.yaxis.set_minor_locator(AutoMinorLocator())
    ax7.grid(b=True, which='major', color='k', linestyle='-')
    ax7.grid(b=True, which='minor', color='grey', linestyle='--')
    ax7.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index) - 1])
    ax7.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax7.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax7.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    ax7.tick_params(axis='x', labelsize=18)
    for index_lines in u_star_law[u_star_law.u_star_law > 0.15].index:
        ax7.axvline(x=index_lines, color='grey', alpha=0.2)

    # Subplot zeta
    ax8 = top_axes[1]
    ax8.plot(zeta_law.index, zeta_law['zeta_law'], color="black")
    ax8.scatter(zeta_law.index, zeta_law['zeta_law'], s=2, color='black')
    # ax8.set_ylabel('z/L', fontsize=18)
    ax8.set_ylim(bottom=-3, top=2)
    ax8.yaxis.set_minor_locator(AutoMinorLocator())
    ax8.grid(b=True, which='major', color='k', linestyle='-')
    ax8.grid(b=True, which='minor', color='grey', linestyle='--')
    ax8.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index) - 1])
    ax8.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax8.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax8.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    ax8.tick_params(axis='x', labelsize=18)
    for index_lines in u_star_law[u_star_law.u_star_law > 0.15].index:
        ax8.axvline(x=index_lines, color='grey', alpha=0.2)

    # Subplot Q
    ax9 = top_axes[2]
    # ax9.plot(Q_avg15min.index, Q_avg15min.Q_santri5_bb, label='Santri5_bb', color=[0,0,0.5])
    # ax9.plot(Q_avg15min.index, Q_avg15min.Q_santri5_bf, label='Santri5_bf', color=[0.67, 1,0.3])
    # ax9.plot(Q_avg15min.index, Q_avg15min.Q_santri4_bb, label='Santri4_bb', color=[1,0.7,0]) #color=[0.5,0,0]
    ax9.plot(Q_avg15min.index, Q_avg15min.Q_santri4_bf * 1000, label='Santri4_bf', color='black')
    ax9.scatter(Q_avg15min.index, Q_avg15min.Q_santri4_bf * 1000, s=2, color='black')
    # ax9.set_ylabel('Saltation flux (kgm⁻¹s⁻¹)', fontsize=18)
    # ax1.set_ylim(bottom=0, top = 360)
    ax9.grid(b=True, which='major', color='k', linestyle='-')
    ax9.grid(b=True, which='minor', color='grey', linestyle='--')
    ax9.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index) - 1])
    ax9.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax9.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax9.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    ax9.tick_params(axis='x', labelsize=18)
    ax9.set_yscale('log')
    # ax9.yaxis.set_minor_locator(AutoMinorLocator())
    ax9.tick_params(axis='y', which='minor')
    for index_lines in u_star_law[u_star_law.u_star_law > 0.15].index:
        ax9.axvline(x=index_lines, color='grey', alpha=0.2)
    ax9.legend(framealpha=0.5, frameon=True, fontsize=18, markerscale=7, loc='best', ncol=4)

    # Subplot total number particles of diffusive flux
    dataframe_15min = copy.deepcopy(dataframe_15mi)
    dataframe_15min_mass = copy.deepcopy(dataframe_15min_mas)

    # We put nans in all the negative bins
    dataframe_15min[dataframe_15min < 0] = np.nan
    dataframe_15min_mass[dataframe_15min_mass < 0] = np.nan

    ax1 = bottom_axes[0]
    ax1.plot(dataframe_15min.index,
             dataframe_15min['Cn'], label=lab_15min, color='black')
    ax1.scatter(dataframe_15min.index,
                dataframe_15min['Cn'], s=2, color='black')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax1.set_ylabel(' Number conc.(# m⁻³)', fontsize=18)
    # ax1.set_ylabel(' Number conc. 0.20-17.78µm (# m⁻³)',fontsize=18)
    # ax1.set_yscale('log')
    # ax1.set_ylim(bottom=0, top = 1200)
    ax1.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=18)
    plt.rc('xtick', labelsize=18)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.set_yscale('log')
    # ax1.yaxis.set_minor_locator(AutoMinorLocator())
    # a = np.linspace(-800000, 2800000, 9)
    # a = np.linspace(-650000, 2600000, 6)

    colors_new_cmap = ['#00008B', '#104E8B', '#436EEE', '#63B8FF', '#76EEC6', '#EEC900', '#CD8162', '#8B5A00',
                       '#8B2323']
    b = []
    for i in colors_new_cmap:
        b.append(mpl.colors.to_hex(i))

    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        'Custom cmap', b, 8)

    ax2 = ax1.twinx()
    CS = ax2.contourf(dataframe_15min.index, diameters.diam_mean, np.transpose(dataframe_15min.iloc[:, 0:last_col]),
                      locator=ticker.LogLocator(), cmap=cmap, alpha=0.5)
    if yaxis_log == True:
        ax2.set_yscale('log')

    p2 = ax2.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0] + 0.115, 0.402, p2[2] - p2[0] - 0.115, 0.006])
    cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    cbar.solids.set(alpha=0.7)
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out', length=2, pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% $\mathregular{F_n}$ per bin between 0.39-42.17µm (# m⁻²s⁻¹)', fontsize=13, labelpad=-10,
                       y=0.8)
    else:
        cbar.set_label('$\mathregular{F_n}$ per bin between 0.39-42.17µm (# m⁻²s⁻¹)', fontsize=13, labelpad=-10, y=0.8)
    ax2.set_ylabel('$\mathregular{D_i}$ (μm)', fontsize=18)
    ax2.set_ylim(diameters.diam_mean.min(), diameters.diam_mean.max())
    leg1 = ax1.legend(frameon=False, fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax1.set_zorder(ax2.get_zorder() + 1)
    ax1.patch.set_visible(False)
    # ax1.set_yscale('log')
    # ax1.set_ylim(10**(-4),8*10**7)
    # ax2.add_artist(leg1)
    # leg1.remove()
    ax1.set_xlim(dataframe_15min.index[0], dataframe_15min.index[len(dataframe_15min.index) - 1])
    # ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    # dataframe_15min_masked=dataframe_15min.mask(dataframe_15min==0)
    # cm = ax2.pcolormesh(dataframe_15min.index, diameters.diam_mean, (dataframe_15min_masked.iloc[:, 0:last_col]).T, cmap=cmap,
    #                   norm=((dataframe_15min_masked.min()).min(),
    #                                (dataframe_15min_masked.max()).max()), shading='nearest')
    # cm = plt.pcolormesh(dataframe_15min.index, diameters.diam_mean, (dataframe_15min_masked.iloc[:, 0:last_col]).T,
    #                    cmap=cmap,
    #                    norm=LogNorm(10 ** 0, 10 ** 8, 9), shading='nearest')
    # cb = fig.colorbar(cm, ax=ax2)

    # Subplot mass concent 15min
    ax3 = bottom_axes[1]
    ax3.plot(dataframe_15min_mass.index,
             dataframe_15min_mass['Cn_mass'], label=lab_15min, color='black')
    ax3.scatter(dataframe_15min_mass.index,
                dataframe_15min_mass['Cn_mass'], s=2, color='black')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax3.set_ylabel(' Mass conc.(μgm⁻³)', fontsize=18)
    # ax3.set_yscale('log')
    # ax1.set_ylim(bottom=0, top = 1200)
    ax3.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=18)
    plt.rc('xtick', labelsize=18)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    # ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    ax4 = ax3.twinx()
    # a = np.linspace(-50, 350, 9)
    # colors_new_cmap = ["blue", "gold","lime", "green", "darkorange", "red", "brown", "grey"]
    # colors_new_cmap = ['#0000CD','#FFF68F','#66CDAA', '#EEEE00','#EEC900', '#CD8162', '#8B5A00',
    #                   '#8B2323','#CD919E']

    colors_new_cmap = ['#00008B', '#104E8B', '#436EEE', '#63B8FF', '#76EEC6', '#EEC900', '#CD8162', '#8B5A00',
                       '#8B2323']
    b = []
    for i in colors_new_cmap:
        b.append(mpl.colors.to_hex(i))

    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        'Custom cmap', b, 8)

    CS = ax4.contourf(dataframe_15min_mass.index, diameters.diam_mean,
                      np.transpose(dataframe_15min_mass.iloc[:, 0:last_col]),
                      locator=ticker.LogLocator(), cmap=cmap, alpha=0.5)
    ax3.set_yscale('log')
    if yaxis_log == True:
        ax4.set_yscale('log')
    p2 = ax4.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0] + 0.115, 0.245, p2[2] - p2[0] - 0.115, 0.006])
    cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    cbar.solids.set(alpha=0.7)
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out', length=2, pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% $\mathregular{F_m}$ per bin between 0.39-42.17µm (μgm⁻²s⁻¹)', fontsize=13, labelpad=-10,
                       y=0.8)
    else:
        cbar.set_label('$\mathregular{F_m}$ per bin between 0.39-42.17µm (μgm⁻²s⁻¹)', fontsize=13, labelpad=-10, y=0.8)
    ax4.set_ylabel('$\mathregular{D_i}$ (μm)', fontsize=18)
    ax4.set_ylim(diameters.diam_mean.min(), diameters.diam_mean.max())
    leg1 = ax3.legend(frameon=False, fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax3.set_zorder(ax4.get_zorder() + 1)
    ax3.patch.set_visible(False)
    # ax3.set_yscale('log')
    # ax3.set_ylim(10**(-5),5000)
    ax3.set_xlim(dataframe_15min_mass.index[0], dataframe_15min_mass.index[len(dataframe_15min_mass.index) - 1])
    ax3.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    for index, label in enumerate(ax3.xaxis.get_ticklabels()):
        if index % 2 != 0:
            label.set_visible(False)
    ax3.tick_params(axis='x', labelsize=18)

    fig.text(0.078, 0.79, 'u$_{*}$ (ms⁻¹)', fontsize=18, rotation=90)
    fig.text(0.065, 0.88, '(a)', fontsize=18)
    fig.text(0.065, 0.72, '(b)', fontsize=18)
    fig.text(0.078, 0.643, 'z/L', fontsize=18, rotation=90)
    fig.text(0.065, 0.57, '(c)', fontsize=18)
    fig.text(0.078, 0.47, 'Q (gm⁻¹s⁻¹)', fontsize=18, rotation=90)
    fig.text(0.065, 0.40, '(d)', fontsize=18)
    fig.text(0.078, 0.295, '$\mathregular{F_n}$ (# m⁻²s⁻¹)', fontsize=18, rotation=90)
    fig.text(0.065, 0.24, '(e)', fontsize=18)
    fig.text(0.078, 0.13, '$\mathregular{F_m}$ (μgm⁻²s⁻¹)', fontsize=18, rotation=90)
    fig.tight_layout()
    fig.set_size_inches(21, 23)  # 29.7
    name = '/fig03.png'
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=300)


plot_fig03(u_star_law, zeta_law, Q_avg15min, F_diffusive_nb_aggregate,
               F_diffusive_mass_aggregate, sandblasting_eff, diameters_aggreg, 'log_mean',
               '15min_avg', 2, True, False, path_folder)

def plot_fig03_modified(u_star_law, zeta_law, z0_law, hfx_law, sdir_avg15min, x, path_folder):
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    # diameters is a dataframe containing 3 columns called "diam_min", "diam_mean" and "diam_max"
    # type_mean_diam=='mean' or type_mean_diam=='log_mean'
    # If we choose mean this means we use the intermediate value between the two ends of each size interval
    # if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    # yaxis_log == True or ==False
    # rel_conc == True or ==False
    # type_mean_diam=='mean' or type_mean_diam=='log_mean'
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    hours, dateFmt, xlocator = type_plot(x)
    plt.rc('ytick', labelsize=18)
    plt.rc('xtick', labelsize=18)
    # yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
    # rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes

    gs_top = plt.GridSpec(5, 1, hspace=0.07)
    gs_base = plt.GridSpec(5, 1, top=0.87, hspace=0.2)
    fig = plt.figure()
    ax_top = fig.add_subplot(gs_top[0, :])  # Need to create the first one to share...
    other_axes_top = [fig.add_subplot(gs_top[i, :], sharex=ax_top) for i in range(1, 5)]
    top_axes = [ax_top] + other_axes_top

    # Hide shared x-tick labels
    for ax in top_axes[:-1]:
        plt.setp(ax.get_xticklabels(), visible=False)

    # Subplot friction velocity
    ax7 = top_axes[0]
    ax7.plot(u_star_law.index, u_star_law['u_star_law'], color="black")
    ax7.scatter(u_star_law.index, u_star_law['u_star_law'], s=2, color='black')
    # ax7.set_ylabel('u* (ms⁻¹)', fontsize=18)
    ax7.set_ylim(bottom=0, top=1)
    ax7.yaxis.set_minor_locator(AutoMinorLocator())
    ax7.grid(b=True, which='major', color='k', linestyle='-')
    ax7.grid(b=True, which='minor', color='grey', linestyle='--')
    ax7.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index) - 1])
    ax7.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax7.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax7.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    ax7.tick_params(axis='x', labelsize=18)
    for index_lines in u_star_law[u_star_law.u_star_law > 0.2].index:
        ax7.axvline(x=index_lines, color='grey', alpha=0.2)

    # Subplot zeta
    ax8 = top_axes[1]
    ax8.plot(zeta_law.index, zeta_law['zeta_law'], color="black")
    ax8.scatter(zeta_law.index, zeta_law['zeta_law'], s=2, color='black')
    # ax8.set_ylabel('z/L', fontsize=18)
    ax8.set_ylim(bottom=-1.5, top=2.1)
    ax8.yaxis.set_minor_locator(AutoMinorLocator())
    ax8.grid(b=True, which='major', color='k', linestyle='-')
    ax8.grid(b=True, which='minor', color='grey', linestyle='--')
    ax8.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index) - 1])
    ax8.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax8.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax8.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    ax8.tick_params(axis='x', labelsize=18)
    for index_lines in u_star_law[u_star_law.u_star_law > 0.2].index:
        ax8.axvline(x=index_lines, color='grey', alpha=0.2)

    # Subplot z0
    ax9 = top_axes[2]
    ax9.plot(z0_law.index, z0_law['z0_law'], color="black")
    ax9.scatter(z0_law.index, z0_law['z0_law'], s=2, color='black')
    # ax9.set_ylabel('z/L', fontsize=18)
    # ax9.set_ylim(bottom=-3, top=2)
    ax9.set_yscale('log')
    ax9.yaxis.set_minor_locator(AutoMinorLocator())
    ax9.grid(b=True, which='major', color='k', linestyle='-')
    ax9.grid(b=True, which='minor', color='grey', linestyle='--')
    ax9.set_xlim(z0_law.index[0], z0_law.index[len(z0_law.index) - 1])
    ax9.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax9.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax9.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    ax9.tick_params(axis='x', labelsize=18)
    for index_lines in u_star_law[u_star_law.u_star_law > 0.2].index:
        ax9.axvline(x=index_lines, color='grey', alpha=0.2)

    # Subplot hfx
    ax1 = top_axes[3]
    ax1.plot(hfx_law.index, hfx_law['hfx_law'], color="black")
    ax1.scatter(hfx_law.index, hfx_law['hfx_law'], s=2, color='black')
    # 9x81set_ylabel('z/L', fontsize=18)
    # ax1.set_ylim(bottom=-3, top=2)
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.set_xlim(hfx_law.index[0], hfx_law.index[len(hfx_law.index) - 1])
    ax1.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    ax1.tick_params(axis='x', labelsize=18)
    for index_lines in u_star_law[u_star_law.u_star_law > 0.2].index:
        ax1.axvline(x=index_lines, color='grey', alpha=0.2)

    # Subplot wind direction
    ax6 = top_axes[4]
    for index_lines in sdir_avg15min.sdir02[u_star_law.u_star_law > 0.2]:
        ax6.axhline(y=index_lines, color='grey', alpha=0.05)
    ax6.plot(sdir_avg15min.index, sdir_avg15min['sdir02'], color="black")
    ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir02'], label='Wind dir. 2m', color='black', s=0.5)
    # ax6.set_ylabel('Wind Dir. (º)', fontsize=18)
    ax6.set_ylim(bottom=0, top=360)
    ax6.yaxis.set_major_locator(mticker.FixedLocator([0, 90, 180, 270, 360]))
    ax6.yaxis.set_minor_locator(AutoMinorLocator(2))
    # ax6.yaxis.set_minor_locator(mticker.FixedLocator([45,135,225,315]))
    # ax6.legend(bbox_to_anchor=(0.984, 0.236),handletextpad=0.04,framealpha=0.5, frameon=False, fontsize=12, markerscale=7, loc='best', ncol=1)
    ax6.grid(b=True, which='major', color='k', linestyle='-')
    ax6.grid(b=True, which='minor', color='grey', linestyle='--')
    ax6.set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index) - 1])
    ax6.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax6.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax6.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    ax6.tick_params(axis='x', labelsize=18)
    for index, label in enumerate(ax6.xaxis.get_ticklabels()):
        if index % 2 != 0:
            label.set_visible(False)
    ax6.tick_params(axis='x', labelsize=18)

    fig.text(0.07, 0.79, 'u$_{*}$ (ms⁻¹)', fontsize=18, rotation=90)
    fig.text(0.065, 0.88, '(a)', fontsize=18)
    fig.text(0.065, 0.72, '(b)', fontsize=18)
    fig.text(0.07, 0.643, 'z/L', fontsize=18, rotation=90)
    fig.text(0.065, 0.57, '(c)', fontsize=18)
    fig.text(0.07, 0.47, 'z$_{0}$ (m)', fontsize=18, rotation=90)
    fig.text(0.065, 0.40, '(d)', fontsize=18)
    fig.text(0.07, 0.295, 'Heat flux (W m⁻²)', fontsize=18, rotation=90)
    fig.text(0.065, 0.24, '(e)', fontsize=18)
    fig.text(0.07, 0.13, 'Wind direction (º)', fontsize=18, rotation=90)
    fig.tight_layout()
    fig.set_size_inches(21, 23)  # 29.7
    name = '/fig03_modified.png'
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=300)


plot_fig03_modified(u_star_law, zeta_law, z0_law, hfx_law, sdir_avg15min, 2, path_folder)


def plot_fig05(u_star_la, z0_la, Q_avg15min, sdir_avg15min):
    z0_law = copy.deepcopy(z0_la)
    u_star_law = copy.deepcopy(u_star_la)
    z0_law.z0_law.iloc[Q_avg15min.Q_santri4_bf.isna().to_numpy().nonzero()[0]] = np.nan
    u_star_law.u_star_law.iloc[Q_avg15min.Q_santri4_bf.isna().to_numpy().nonzero()[0]] = np.nan

    # We filter values of u*<0.15
    z0_law.z0_law[u_star_law.u_star_law < 0.15] = np.nan
    u_star_law.u_star_law[u_star_law.u_star_law < 0.15] = np.nan

    z0_law_haboob6 = z0_law.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
    sdir_avg15min_haboob6 = sdir_avg15min.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
    z0_law_haboob4 = z0_law.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
    sdir_avg15min_haboob4 = sdir_avg15min.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
    u_star_law_haboob6 = u_star_law.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
    u_star_law_haboob4 = u_star_law.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']

    z0_law2 = copy.deepcopy(z0_law)
    u_star_law2 = copy.deepcopy(u_star_law)
    # u_star_law.u_star_law[z0_law.z0_law < 10**(-6)]=np.nan
    plt.rc('ytick', labelsize=15)
    plt.rc('xtick', labelsize=15)
    a = np.linspace(0, 360, 9)
    colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']

    # colors_new_cmap = ['#984ea3','cyan', 'lightseagreen', '#dede00', 'pink', '#e41a1c', 'maroon', '#999999']
    # colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
    #              'black']

    # colors_new_cmap = ['indigo','blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'black']
    # colors_new_cmap = ["maroon", "red", "orange", "yellow",
    #                   "chartreuse", "deepskyblue",
    #                   "blueviolet", "fuchsia"]
    b = []
    for i in colors_new_cmap:
        b.append(mpl.colors.to_hex(i))

    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        'Custom cmap', b, len(a) - 1)

    norm = mpl.colors.BoundaryNorm(a, len(a) - 1)

    fig, ax1 = plt.subplots()
    # spec = plt.GridSpec(ncols=2, nrows=2, height_ratios=[1, 1], width_ratios=[0.5, 0.5], left=0.1,
    #                    right=0.95, top=0.98, bottom=0.03, hspace=0.05,
    #                    wspace=0.18)  # 6 columns evenly divides both 2 & 3

    # ax1 = fig.add_subplot(spec[0:2, 0])  # row 0 with axes spanning 2 cols on evens
    # ax2 = fig.add_subplot(spec[0, 1])
    # ax3 = fig.add_subplot(spec[1, 1])
    # plt.setp(ax2.get_xticklabels(), visible=False)
    sc = ax1.scatter(u_star_law.u_star_law, z0_law.z0_law, c=sdir_avg15min.sdir02, cmap=cmap, norm=norm, s=26,
                     edgecolors='none')
    sc = ax1.scatter(u_star_law_haboob4.u_star_law, z0_law_haboob4.z0_law, c=sdir_avg15min_haboob4.sdir02, cmap=cmap,
                     norm=norm, marker='s', s=29,
                     edgecolors='black', label='Haboob 04/09')
    sc = ax1.scatter(u_star_law_haboob6.u_star_law, z0_law_haboob6.z0_law, c=sdir_avg15min_haboob6.sdir02, cmap=cmap,
                     norm=norm, marker="^", s=41,
                     edgecolors='black', label='Haboob 06/09')
    ax1.set_yscale('log')
    # ax1.set_xscale('log')
    ax1.set_xlim(0.1, 0.7)
    # ax1.set_ylim(10 ** -7, 10 ** -2)
    ax1.set_ylim(10 ** -7, 10 ** -1)
    ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.minorticks_on()
    ax1.set_axisbelow(True)
    legend_elements = [Line2D([0], [0], linestyle='None', marker='s', color='black', label='Haboob 04/09',
                              markerfacecolor='white', markersize=8),
                       Line2D([0], [0], linestyle='None', marker='^', color='black', label='Haboob 06/09',
                              markerfacecolor='white', markersize=8)]
    ax1.legend(handles=legend_elements)
    # Adding the colorbar
    cbaxes = fig.add_axes([0.12, 1.02, 0.83, 0.01])
    axcb = fig.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
    axcb.ax.tick_params(labelsize=15)
    axcb.solids.set(alpha=1)
    # axcb.mappable.set_clim(-6,2)
    axcb.set_label('Wind direction 2m (°)', fontsize=17, labelpad=-49)

    # We delete nan values because if not we can't apply linear regression
    u_star_law.iloc[z0_law.z0_law.isna().to_numpy().nonzero()[0], :] = np.nan
    z0_law.iloc[u_star_law.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    u_star_law = u_star_law.u_star_law.dropna()
    z0_law = z0_law.z0_law.dropna()

    # Fit y = B*x, no intercept
    res1 = sm.OLS(endog=z0_law, exog=u_star_law ** (2)).fit()
    slope = res1.params[0]

    print(res1.summary())
    # model = LinearRegression(fit_intercept=False).fit(np.array(u_star_law ** (2)).reshape((-1, 1)),
    #                                                  z0_law)
    # intercept = model.intercept_  # intercept
    # slope = (model.coef_).item()  # slope
    x = np.linspace(u_star_law.min(), u_star_law.max(), 1000000)
    ax1.scatter(x, x ** (2) * slope, color='grey', s=1, alpha=0.6, zorder=0)
    # ax1.plot(np.log10(Q_avg15min),fit[1]*np.log10(Q_avg15min)+fit[0], color='brown', linewidth=2)
    print(slope)
    # print(intercept)
    # regression equations
    ax1.text(0.28, 0.13, 'z$_{{0}}$=(%.2e/g)u$_*^2$, R$^2$=%.2f  ' % (slope * 9.81, res1.rsquared),
             transform=ax1.transAxes,
             color='grey',
             size=16, bbox=dict(facecolor='white', edgecolor='none'))
    ax1.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    ax1.set_ylabel('z$_{0}$ (m)', fontsize=17)
    ax1.minorticks_on()

    # sc = ax2.scatter(u_star_law2.loc[(sdir_avg15min.sdir02 >= 225) & (sdir_avg15min.sdir02 <= 270)].u_star_law,
    #                 z0_law2.loc[(sdir_avg15min.sdir02 >= 225) & (sdir_avg15min.sdir02 <= 270)].z0_law, s=20,
    #                 color='#00EEEE', edgecolors='none')
    # ax2.set_yscale('log')
    # ax1.set_xscale('log')
    # ax2.set_xlim(0.1, 0.6)
    # ax2.set_ylim(10 ** -7, 10 ** -2)
    # ax2.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    # ax2.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    # ax2.yaxis.grid(which='major', color='black', linestyle='dashed')
    # ax2.xaxis.grid(which='major', color='black', linestyle='dashed')
    # ax2.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=15)
    # ax2.set_ylabel('z$_{0}$ (m)', fontsize=17)
    # ax2.minorticks_on()
    # ax2.set_axisbelow(True)
    # We delete nan values because if not we can't apply linear regression
    # We remove the diffusive_flux values in which total net diffusive flux in mass is negative
    u_star_law3 = copy.deepcopy(u_star_law2)
    z0_law3 = copy.deepcopy(z0_law2)
    u_star_law3 = u_star_law3.loc[(sdir_avg15min.sdir02 >= 225) & (sdir_avg15min.sdir02 <= 270)]
    z0_law3 = z0_law3.loc[(sdir_avg15min.sdir02 >= 225) & (sdir_avg15min.sdir02 <= 270)]
    u_star_law3.iloc[z0_law3.z0_law.isna().to_numpy().nonzero()[0], :] = np.nan
    z0_law3.iloc[u_star_law3.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    u_star_law3 = u_star_law3.u_star_law.dropna()
    z0_law3 = z0_law3.z0_law.dropna()
    res1 = sm.OLS(endog=z0_law3, exog=u_star_law3 ** (2)).fit()
    slope = res1.params[0]
    print(res1.summary())
    # fit = np.polyfit(np.log(u_star_law3), np.log(z0_law3), 1)
    x = np.linspace(u_star_law3.min(), u_star_law3.max(), 1000000)

    # model = LinearRegression(fit_intercept=False).fit(np.array(u_star_law3 ** (2)).reshape((-1, 1)),
    #                                                  z0_law3)
    # intercept = model.intercept_  # intercept
    # slope = (model.coef_).item()  # slope
    ax1.scatter(x, x ** (2) * slope, color='#00EEEE', s=1, alpha=0.6, zorder=0)
    # ax1.plot(np.log10(Q_avg15min),fit[1]*np.log10(Q_avg15min)+fit[0], color='brown', linewidth=2)
    print(slope)
    # print(intercept)
    # regression equations
    ax1.text(0.28, 0.08,
             'z$_{{0}}$=(%.2e/g)u$_*^2$ for wind dir. (225-270)°, R$^2$=%.2f' % (slope * 9.81, res1.rsquared),
             transform=ax1.transAxes,
             color='#00EEEE',
             size=16, bbox=dict(facecolor='white', edgecolor='none'))

    # sc = ax3.scatter(u_star_law2.loc[(sdir_avg15min.sdir02 >= 45) & (sdir_avg15min.sdir02 <= 90)].u_star_law,
    #                 z0_law2.loc[(sdir_avg15min.sdir02 >= 45) & (sdir_avg15min.sdir02 <= 90)].z0_law, s=20,
    #                 color='#EE6A50',
    #                 edgecolors='none')
    # ax3.set_yscale('log')
    # ax1.set_xscale('log')
    # ax3.set_xlim(0.1, 0.6)
    # ax3.set_ylim(10 ** -7, 10 ** -2)
    # ax3.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    # ax3.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    # ax3.yaxis.grid(which='major', color='black', linestyle='dashed')
    # ax3.xaxis.grid(which='major', color='black', linestyle='dashed')
    # ax3.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    # ax3.set_ylabel('z$_{0}$ (m)', fontsize=17)
    # ax3.minorticks_on()
    # ax3.set_axisbelow(True)
    # We delete nan values because if not we can't apply linear regression
    # We remove the diffusive_flux values in which total net diffusive flux in mass is negative
    u_star_law4 = copy.deepcopy(u_star_law2)
    z0_law4 = copy.deepcopy(z0_law2)
    u_star_law4 = u_star_law4.loc[(sdir_avg15min.sdir02 >= 45) & (sdir_avg15min.sdir02 <= 90)]
    z0_law4 = z0_law4.loc[(sdir_avg15min.sdir02 >= 45) & (sdir_avg15min.sdir02 <= 90)]
    u_star_law4.iloc[z0_law4.z0_law.isna().to_numpy().nonzero()[0], :] = np.nan
    z0_law4.iloc[u_star_law4.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    u_star_law4 = u_star_law4.u_star_law.dropna()
    z0_law4 = z0_law4.z0_law.dropna()
    res1 = sm.OLS(endog=z0_law4, exog=u_star_law4 ** (2)).fit()
    slope = res1.params[0]
    print(res1.summary())
    # fit = np.polyfit(np.log(u_star_law4), np.log(z0_law4), 1)
    x = np.linspace(u_star_law4.min(), u_star_law4.max(), 1000000)
    ax1.scatter(x, x ** (2) * slope, color='#EE6A50', s=1, alpha=0.6, zorder=0)
    ax1.text(0.28, 0.03, 'z$_{{0}}$=(%.2e/g)u$_*^2$ for wind dir. (45-90)°, R$^2$=%.2f' % (slope * 9.81, res1.rsquared),
             transform=ax1.transAxes,
             color='#EE6A50',
             size=16, bbox=dict(facecolor='white', edgecolor='none'))
    # ax1.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE6A50', s=1, alpha=0.6, zorder=0)
    # ax1.plot(np.log10(Q_avg15min),fit[1]*np.log10(Q_avg15min)+fit[0], color='brown', linewidth=2)
    # print(fit)
    # regression equations
    # ax1.text(0.9,0.7, 'z$_{{0}}$=(%.2e/g)u$_*^{%.2f}$' % ((np.exp(fit[1]) * 9.81), fit[0]),
    #         transform=ax1.transAxes,
    #         color='#EE6A50',
    #         size=15,bbox=dict(facecolor='white', edgecolor='none'))
    # model = LinearRegression(fit_intercept=False).fit(np.array(u_star_law4 ** (2)).reshape((-1, 1)),
    #                                                  z0_law4)
    # intercept = model.intercept_  # intercept
    # slope = (model.coef_).item()  # slope
    # ax3.scatter(x, x ** (2) * slope, color='grey', s=1, alpha=0.6, zorder=0)
    # ax1.plot(np.log10(Q_avg15min),fit[1]*np.log10(Q_avg15min)+fit[0], color='brown', linewidth=2)
    # print(slope)
    # print(intercept)
    # regression equations
    # ax3.text(1.20, 0.39, 'z$_{{0}}$=(%.2e/g)u$_*^2$' % (slope * 9.81), transform=ax1.transAxes,
    #         color='grey',
    #         size=15,bbox=dict(facecolor='white', edgecolor='none'))

    # fig.text(0.03, 0.962, 'a)', fontsize=18, fontweight='bold')
    # fig.text(0.5, 0.962, 'b)', fontsize=18, fontweight='bold')
    # fig.text(0.5, 0.48, 'c)', fontsize=18, fontweight='bold')

    fig.set_size_inches(10, 10)
    fig.tight_layout()
    name = '/u_star_vs_z0_sdir_usingQ_highlihth_haboobs_filtering_u_star_below015.png'
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=300)



plot_fig05(u_star_law, z0_law, Q_avg15min, sdir_avg15min)


def plot_fig04(u_star_la, sdir_avg15mi, F_diffusive_n, F_diffusive_mas, Q_avg15mi, sandblasting_ef,
               lower_limit_PSD_bin, upper_limit_PSD_bin, common_vals, select_wind_dir, dir_w, name, path_folder):
    # This figure has to be done with the integrated resolution of the bins (4 by 4)
    # select_wind_dir==True means we want to make the plot considering only one wind direction
    # dir_w=='mhamid'means we consider only wind direction coming from M'hamid'
    # common_vals==True means we consider exactly the same values of F and Q

    F_diffusive_mass = copy.deepcopy(F_diffusive_mas)
    F_diffusive_nb = copy.deepcopy(F_diffusive_n)
    # We remove the diffusive_flux values in which total net diffusive flux in mass and number is negative
    F_diffusive_mass.iloc[(np.where(F_diffusive_nb.Cn < 0))[0]] = np.nan
    F_diffusive_mass.iloc[(np.where(F_diffusive_mass.Cn_mass < 0))[0]] = np.nan
    sdir_avg15min = copy.deepcopy(sdir_avg15mi)
    Q_avg15min = copy.deepcopy(Q_avg15mi)
    u_star_law = copy.deepcopy(u_star_la)
    sandblasting_eff = copy.deepcopy(sandblasting_ef)

    # We also select only the timesteps in which all the bins above the first integrated bin an below the 11th bin
    F_diffusive_nb.loc[
        F_diffusive_mass[
            (F_diffusive_mass.iloc[:, lower_limit_PSD_bin:upper_limit_PSD_bin] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass.loc[
        F_diffusive_nb[
            (F_diffusive_nb.iloc[:, lower_limit_PSD_bin:upper_limit_PSD_bin] <= 0).any(axis=1)].index] = np.nan
    # we filter the rest of the negative values
    F_diffusive_nb.loc[
        F_diffusive_nb[
            (F_diffusive_nb.iloc[:, lower_limit_PSD_bin:upper_limit_PSD_bin] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass.loc[
        F_diffusive_mass[
            (F_diffusive_mass.iloc[:, lower_limit_PSD_bin:upper_limit_PSD_bin] <= 0).any(axis=1)].index] = np.nan

    F_diffusive_nb.iloc[:, 0:lower_limit_PSD_bin] = np.nan
    F_diffusive_mass.iloc[:, 0:lower_limit_PSD_bin] = np.nan

    F_diffusive_nb.iloc[:, upper_limit_PSD_bin:] = np.nan
    F_diffusive_mass.iloc[:, upper_limit_PSD_bin:] = np.nan

    F_diffusive_nb['Cn'] = F_diffusive_nb.iloc[:, 0:(F_diffusive_nb.shape[1])].sum(axis=1, min_count=1)
    F_diffusive_mass['Cn_mass'] = F_diffusive_mass.iloc[:, 0:(F_diffusive_mass.shape[1])].sum(axis=1, min_count=1)

    sandblasting_eff = pd.DataFrame((F_diffusive_mass.Cn_mass / 10 ** (9)) / (Q_avg15min.Q_santri4_bf))
    sandblasting_eff.iloc[(np.where(sandblasting_eff < 0))[0]] = np.nan

    if common_vals == True:
        # We remove the diffusive_flux values in which saltation flux is nan
        F_diffusive_mass.iloc[Q_avg15min.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
        Q_avg15min.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
        sandblasting_eff.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan

    #F_diffusive_mass_haboob6 = F_diffusive_mass.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
    #Q_avg15min_haboob6 = Q_avg15min.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
    #sandblasting_eff_haboob6 = sandblasting_eff.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
    #sdir_avg15min_haboob6 = sdir_avg15min.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
    #F_diffusive_mass_haboob4 = F_diffusive_mass.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
    #Q_avg15min_haboob4 = Q_avg15min.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
    #sandblasting_eff_haboob4 = sandblasting_eff.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
    #sdir_avg15min_haboob4 = sdir_avg15min.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
    #u_star_law_haboob6 = u_star_law.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
    #u_star_law_haboob4 = u_star_law.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']

    if select_wind_dir == True:
        if dir_w == 'mhamid':
            F_diffusive_mass.loc[(sdir_avg15min.sdir02 < 45) | (sdir_avg15min.sdir02 > 90)] = np.nan
            u_star_law.loc[(sdir_avg15min.sdir02 < 45) | (sdir_avg15min.sdir02 > 90)] = np.nan
            Q_avg15min.loc[(sdir_avg15min.sdir02 < 45) | (sdir_avg15min.sdir02 > 90)] = np.nan
            sandblasting_eff.loc[(sdir_avg15min.sdir02 < 45) | (sdir_avg15min.sdir02 > 90)] = np.nan
            sdir_avg15min.loc[(sdir_avg15min.sdir02 < 45) | (sdir_avg15min.sdir02 > 90)] = np.nan
        else:
            F_diffusive_mass.loc[(sdir_avg15min.sdir02 < 225) | (sdir_avg15min.sdir02 > 270)] = np.nan
            u_star_law.loc[(sdir_avg15min.sdir02 < 225) | (sdir_avg15min.sdir02 > 270)] = np.nan
            Q_avg15min.loc[(sdir_avg15min.sdir02 < 225) | (sdir_avg15min.sdir02 > 270)] = np.nan
            sandblasting_eff.loc[(sdir_avg15min.sdir02 < 225) | (sdir_avg15min.sdir02 > 270)] = np.nan
            sdir_avg15min.loc[(sdir_avg15min.sdir02 < 225) | (sdir_avg15min.sdir02 > 270)] = np.nan

    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=False, sharey=False,
                                                  gridspec_kw={'hspace': 0.19})
    # We plot diffusive flux in microg/m²s versus u_star_law
    plt.rc('ytick', labelsize=15)
    plt.rc('xtick', labelsize=15)

    a = np.linspace(0, 360, 9)
    colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']

    b = []
    for i in colors_new_cmap:
        b.append(mpl.colors.to_hex(i))

    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        'Custom cmap', b, len(a) - 1)

    norm = mpl.colors.BoundaryNorm(a, len(a) - 1)

    ax1.minorticks_on()
    ax1.set_axisbelow(True)
    # sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=zeta_law.zeta_law, cmap=cmap, marker="*",
    #                 s=21, norm=norm, alpha=1, edgecolors='none')
    sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=sdir_avg15min.sdir02, cmap=cmap, norm=norm,
                     marker="*",
                     s=27, alpha=1, edgecolors='none', zorder=10)
    #sc = ax1.scatter(u_star_law_haboob4.u_star_law, F_diffusive_mass_haboob4.Cn_mass,
    #                 c=sdir_avg15min_haboob4.sdir02, cmap=cmap, norm=norm, marker='s', s=27,
    #                 edgecolors='dimgrey', label='Haboob 04/09')
    #sc = ax1.scatter(u_star_law_haboob6.u_star_law, F_diffusive_mass_haboob6.Cn_mass,
    #                 c=sdir_avg15min_haboob6.sdir02, cmap=cmap, norm=norm, marker="^", s=39,
    #                 edgecolors='dimgrey', label='Haboob 06/09')

    #legend_elements = [Line2D([0], [0], linestyle='None', marker='s', color='dimgrey', label='Haboob 04/09',
    #                          markerfacecolor='white', markersize=8),
    #                   Line2D([0], [0], linestyle='None', marker='^', color='dimgrey', label='Haboob 06/09',
    #                          markerfacecolor='white', markersize=8)]
    #ax1.legend(handles=legend_elements, loc=4)

    # sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=zeta_law.zeta_law, cmap=cmap, norm=norm,marker="*",
    #                 s=21,alpha=1, edgecolors='none',zorder=10)
    # We delete nan values because if not we can't apply linear regression
    # We remove the diffusive_flux values in which total net diffusive flux in mass is negative
    F_diffusive_mass2 = copy.deepcopy(F_diffusive_mass)
    u_star_law2 = copy.deepcopy(u_star_law)
    F_diffusive_mass2.iloc[u_star_law2.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    u_star_law2.iloc[F_diffusive_mass2.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
    F_diffusive_mass2 = F_diffusive_mass2.Cn_mass.dropna()
    u_star_law2 = u_star_law2.u_star_law.dropna()

    # We focus for u*>0.1
    u_star_law2[u_star_law2 < 0.1] = np.nan
    F_diffusive_mass2[u_star_law2.isna().to_numpy().nonzero()[0]] = np.nan
    F_diffusive_mass2 = F_diffusive_mass2.dropna()
    u_star_law2 = u_star_law2.dropna()
    fit = np.polyfit(np.log(u_star_law2), np.log(F_diffusive_mass2), 1)
    x = np.linspace(u_star_law2.min(), u_star_law2.max(), 1000000)
    ax1.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#7EC0EE', s=0.6, alpha=0.6, zorder=0)
    print('F vs u* for u*>0.1m/s')
    print(fit)
    x_1 = sm.add_constant(np.log(u_star_law2))
    res1 = sm.OLS(endog=np.log(F_diffusive_mass2), exog=x_1).fit()
    slope = res1.params[0]
    print(res1.summary())
    ax1.text(0.011, 0.95,
             'F=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.1ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=ax1.transAxes,
             color='#7EC0EE',
             size=12, bbox=dict(facecolor='white', edgecolor='none'),
             weight='bold')  # 0.011, 0.88 'F$_{{d}}$=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.1ms⁻¹'

    # We focus for u*>0.2
    u_star_law2[u_star_law2 < 0.2] = np.nan
    F_diffusive_mass2[u_star_law2.isna().to_numpy().nonzero()[0]] = np.nan
    F_diffusive_mass2 = F_diffusive_mass2.dropna()
    u_star_law2 = u_star_law2.dropna()
    fit = np.polyfit(np.log(u_star_law2), np.log(F_diffusive_mass2), 1)
    x = np.linspace(u_star_law2.min(), u_star_law2.max(), 1000000)
    ax1.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
    print('F vs u* for u*>0.2m/s')
    print(fit)
    x_1 = sm.add_constant(np.log(u_star_law2))
    res1 = sm.OLS(endog=np.log(F_diffusive_mass2), exog=x_1).fit()
    print(res1.summary())
    ax1.text(0.011, 0.88,
             'F=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=ax1.transAxes,
             color='#EE9A00',
             size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 0.011, 0.81,

    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.set_ylabel('Diffusive flux (μgm⁻²s⁻¹)', fontsize=17)
    ax1.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    ax1.set_ylim(2 * 10 ** (0), 1 * 10 ** 6)
    # ax1.set_ylim(8 * 10 ** (-4), 1 * 10 ** 4)
    ax1.set_xlim(0.1, 1)
    ax1.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax1.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax1.set_axisbelow(True)
    ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')

    # We plot saltation flux in g/ms versus u_star_law. Data are in kg but for representation we use g so we multiply by 1000
    ax2.minorticks_on()
    sc = ax2.scatter(u_star_law.u_star_law, Q_avg15min.Q_santri4_bf * 1000, c=sdir_avg15min.sdir02, cmap=cmap,
                     marker="*",
                     s=27, norm=norm, alpha=1, edgecolors='none')
    #sc = ax2.scatter(u_star_law_haboob4.u_star_law, Q_avg15min_haboob4.Q_santri4_bf * 1000,
    #                 c=sdir_avg15min_haboob4.sdir02,
    #                 cmap=cmap, norm=norm, marker='s', s=27,
    #                 edgecolors='dimgrey', label='Haboob 04/09')
    #sc = ax2.scatter(u_star_law_haboob6.u_star_law, Q_avg15min_haboob6.Q_santri4_bf * 1000,
    #                 c=sdir_avg15min_haboob6.sdir02,
    #                 cmap=cmap, norm=norm, marker="^", s=39,
    #                 edgecolors='dimgrey', label='Haboob 06/09')

    #legend_elements = [Line2D([0], [0], linestyle='None', marker='s', color='dimgrey', label='Haboob 04/09',
    #                          markerfacecolor='white', markersize=8),
    #                   Line2D([0], [0], linestyle='None', marker='^', color='dimgrey', label='Haboob 06/09',
    #                          markerfacecolor='white', markersize=8)]
    #ax2.legend(handles=legend_elements, loc=4)

    Q_avg15min2 = copy.deepcopy(Q_avg15min)
    u_star_law4 = copy.deepcopy(u_star_law)
    Q_avg15min2.iloc[u_star_law4.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    u_star_law4.iloc[Q_avg15min2.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
    Q_avg15min2 = Q_avg15min2.Q_santri4_bf.dropna()
    u_star_law4 = u_star_law4.u_star_law.dropna()

    # We focus for u*>0.1
    u_star_law4[u_star_law4 < 0.1] = np.nan
    Q_avg15min2[u_star_law4.isna().to_numpy().nonzero()[0]] = np.nan
    Q_avg15min2 = Q_avg15min2.dropna()
    u_star_law4 = u_star_law4.dropna()
    fit = np.polyfit(np.log(u_star_law4), np.log(Q_avg15min2 * 1000), 1)
    x = np.linspace(u_star_law4.min(), u_star_law4.max(), 1000000)
    ax2.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#7EC0EE', s=0.6, alpha=0.6, zorder=0)
    print('Q vs u* for u*>0.1')
    print(fit)
    x_1 = sm.add_constant(np.log(u_star_law4))
    res1 = sm.OLS(endog=np.log(Q_avg15min2 * 1000), exog=x_1).fit()
    print(res1.summary())
    ax2.text(1.211, 0.95,
             'Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.1ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=ax1.transAxes,
             color='#7EC0EE',
             size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, 0.88

    # We focus for u*>0.2
    u_star_law4[u_star_law4 < 0.2] = np.nan
    Q_avg15min2[u_star_law4.isna().to_numpy().nonzero()[0]] = np.nan
    Q_avg15min2 = Q_avg15min2.dropna()
    u_star_law4 = u_star_law4.dropna()
    fit = np.polyfit(np.log(u_star_law4), np.log(Q_avg15min2 * 1000), 1)
    x = np.linspace(u_star_law4.min(), u_star_law4.max(), 1000000)
    ax2.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
    print('Q vs u* for u*>0.2')
    print(fit)
    x_1 = sm.add_constant(np.log(u_star_law4))
    res1 = sm.OLS(endog=np.log(Q_avg15min2 * 1000), exog=x_1).fit()
    print(res1.summary())
    ax2.text(1.211, 0.88,
             'Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=ax1.transAxes,
             color='#EE9A00',
             size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, 0.81

    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_ylabel('Saltation flux (gm⁻¹s⁻¹)', fontsize=17)
    ax2.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    ax2.set_ylim(1 * 10 ** (-1), 10 ** 4)
    # ax2.set_ylim(1 * 10 ** (-5), 10 ** 0)
    ax2.set_xlim(0.1, 1)
    ax2.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax2.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax2.set_axisbelow(True)
    ax2.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax2.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax2.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax2.xaxis.grid(which='minor', color='gray', linestyle='dashed')

    sc = ax3.scatter(u_star_law.u_star_law, sandblasting_eff, c=sdir_avg15min.sdir02, cmap=cmap, marker="*", s=27,
                     norm=norm, alpha=1, edgecolors='none')
    #sc = ax3.scatter(u_star_law_haboob4.u_star_law, sandblasting_eff_haboob4, c=sdir_avg15min_haboob4.sdir02,
    #                 cmap=cmap, norm=norm, marker='s', s=27,
    #                 edgecolors='dimgrey', label='Haboob 04/09')
    #sc = ax3.scatter(u_star_law_haboob6.u_star_law, sandblasting_eff_haboob6, c=sdir_avg15min_haboob6.sdir02,
    #                 cmap=cmap, norm=norm, marker="^", s=39,
    #                 edgecolors='dimgrey', label='Haboob 06/09')

    #legend_elements = [Line2D([0], [0], linestyle='None', marker='s', color='dimgrey', label='Haboob 04/09',
    #                          markerfacecolor='white', markersize=8),
    #                   Line2D([0], [0], linestyle='None', marker='^', color='dimgrey', label='Haboob 06/09',
    #                          markerfacecolor='white', markersize=8)]
    #ax3.legend(handles=legend_elements, loc=4)
    sandblasting_eff2 = copy.deepcopy(sandblasting_eff)
    u_star_law5 = copy.deepcopy(u_star_law)
    sandblasting_eff2.iloc[u_star_law5.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    u_star_law5.iloc[sandblasting_eff2[0].isna().to_numpy().nonzero()[0], :] = np.nan
    sandblasting_eff2 = sandblasting_eff2[0].dropna()
    u_star_law5 = u_star_law5.u_star_law.dropna()

    # We focus for u*>0.1
    u_star_law5[u_star_law5 < 0.1] = np.nan
    sandblasting_eff2[u_star_law5.isna().to_numpy().nonzero()[0]] = np.nan
    sandblasting_eff2 = sandblasting_eff2.dropna()
    u_star_law5 = u_star_law5.dropna()
    fit = np.polyfit(np.log(u_star_law5), np.log(sandblasting_eff2), 1)
    x = np.linspace(u_star_law5.min(), u_star_law5.max(), 1000000)
    ax3.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#7EC0EE', s=0.6, alpha=0.6, zorder=0)
    print('F/Q vs u* for u*>0.1m/s')
    print(fit)
    x_1 = sm.add_constant(np.log(u_star_law5))
    res1 = sm.OLS(endog=np.log(sandblasting_eff2), exog=x_1).fit()
    print(res1.summary())
    ax3.text(0.011, -0.237,
             'F/Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.1ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=ax1.transAxes,
             color='#7EC0EE',
             size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 0.011, -0.307

    # We focus for u*>0.2
    u_star_law5[u_star_law5 < 0.2] = np.nan
    sandblasting_eff2[u_star_law5.isna().to_numpy().nonzero()[0]] = np.nan
    sandblasting_eff2 = sandblasting_eff2.dropna()
    u_star_law5 = u_star_law5.dropna()
    fit = np.polyfit(np.log(u_star_law5), np.log(sandblasting_eff2), 1)
    x = np.linspace(u_star_law5.min(), u_star_law5.max(), 1000000)
    ax3.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
    print('F/Q vs u* for u*>0.2m/s')
    print(fit)
    x_1 = sm.add_constant(np.log(u_star_law5))
    res1 = sm.OLS(endog=np.log(sandblasting_eff2), exog=x_1).fit()
    print(res1.summary())
    ax3.text(0.011, -0.307,
             'F/Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=ax1.transAxes,
             color='#EE9A00',
             size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 0.011, -0.377
    ax3.set_xscale('log')
    ax3.set_yscale('log')
    ax3.set_ylim(10 ** (-6), 5 * 10 ** (-1))
    ax3.set_xlim(0.1, 1)
    ax3.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax3.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax3.set_ylabel('F/Q (m⁻¹)', fontsize=17)
    ax3.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    ax3.set_axisbelow(True)
    ax3.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax3.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax3.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax3.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax3.minorticks_on()

    sc = ax4.scatter(Q_avg15min.Q_santri4_bf * 1000, sandblasting_eff, c=sdir_avg15min.sdir02, cmap=cmap, marker="*",
                     s=27,
                     norm=norm, alpha=1, edgecolors='none')  # s=18 and alpha=0.2 //alpha=0.3 and marker='o'
    #sc = ax4.scatter(Q_avg15min_haboob4.Q_santri4_bf * 1000, sandblasting_eff_haboob4, c=sdir_avg15min_haboob4.sdir02,
    #                 cmap=cmap, norm=norm, marker='s', s=27,
    #                 edgecolors='dimgrey', label='Haboob 04/09')
    #sc = ax4.scatter(Q_avg15min_haboob6.Q_santri4_bf * 1000, sandblasting_eff_haboob6, c=sdir_avg15min_haboob6.sdir02,
    #                 cmap=cmap, norm=norm, marker="^", s=39,
    #                 edgecolors='dimgrey', label='Haboob 06/09')

    #legend_elements = [Line2D([0], [0], linestyle='None', marker='s', color='dimgrey', label='Haboob 04/09',
    #                          markerfacecolor='white', markersize=8),
    #                   Line2D([0], [0], linestyle='None', marker='^', color='dimgrey', label='Haboob 06/09',
    #                          markerfacecolor='white', markersize=8)]
    #ax4.legend(handles=legend_elements, loc=4)
    sandblasting_eff3 = copy.deepcopy(sandblasting_eff)
    Q_avg15min3 = copy.deepcopy(Q_avg15min)
    sandblasting_eff3.iloc[Q_avg15min3.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
    Q_avg15min3.iloc[sandblasting_eff3[0].isna().to_numpy().nonzero()[0], :] = np.nan
    sandblasting_eff3 = sandblasting_eff3[0].dropna()
    Q_avg15min3 = Q_avg15min3.Q_santri4_bf.dropna()

    # We focus for u*>0.1
    sandblasting_eff4 = copy.deepcopy(sandblasting_eff)
    Q_avg15min4 = copy.deepcopy(Q_avg15min)
    sandblasting_eff4.iloc[Q_avg15min4.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
    Q_avg15min4.iloc[sandblasting_eff4[0].isna().to_numpy().nonzero()[0], :] = np.nan
    sandblasting_eff4[u_star_law.u_star_law < 0.1] = np.nan
    Q_avg15min4[u_star_law.u_star_law < 0.1] = np.nan

    sandblasting_eff4 = sandblasting_eff4[0].dropna()
    Q_avg15min4 = Q_avg15min4.Q_santri4_bf.dropna()

    fit = np.polyfit(np.log(Q_avg15min4 * 1000), np.log(sandblasting_eff4), 1)
    print('F/Q vs Q for u*>0.1m/s')
    print(fit)
    x_1 = sm.add_constant(np.log(Q_avg15min4 * 1000))
    res1 = sm.OLS(endog=np.log(sandblasting_eff4), exog=x_1).fit()
    print(res1.summary())
    x = np.linspace(Q_avg15min4.min() * 1000, Q_avg15min4.max() * 1000, 1000000)
    ax4.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#7EC0EE', s=0.6, alpha=0.6, zorder=0)
    # regression equations
    ax4.text(1.211, -0.240,
             'F/Q=(%.2e)Q$^{%.2f}$ for u$_{*}$>0.1ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=ax1.transAxes,
             color='#7EC0EE',
             size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, -0.310

    # We focus for u*>0.2
    sandblasting_eff5 = copy.deepcopy(sandblasting_eff)
    Q_avg15min5 = copy.deepcopy(Q_avg15min)
    sandblasting_eff5.iloc[Q_avg15min5.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
    Q_avg15min5.iloc[sandblasting_eff5[0].isna().to_numpy().nonzero()[0], :] = np.nan
    sandblasting_eff5[u_star_law.u_star_law < 0.2] = np.nan
    Q_avg15min5[u_star_law.u_star_law < 0.2] = np.nan

    sandblasting_eff5 = sandblasting_eff5[0].dropna()
    Q_avg15min5 = Q_avg15min5.Q_santri4_bf.dropna()

    fit = np.polyfit(np.log(Q_avg15min5 * 1000), np.log(sandblasting_eff5), 1)
    print('F/Q vs Q for u*>0.2m/s')
    print(fit)
    x_1 = sm.add_constant(np.log(Q_avg15min5 * 1000))
    res1 = sm.OLS(endog=np.log(sandblasting_eff5), exog=x_1).fit()
    print(res1.summary())
    x = np.linspace(Q_avg15min5.min() * 1000, Q_avg15min5.max() * 1000, 1000000)
    ax4.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
    # regression equations
    ax4.text(1.211, -0.310,
             'F/Q=(%.2e)Q$^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=ax1.transAxes,
             color='#EE9A00',
             size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, -0.380

    ax4.set_xscale('log')
    ax4.set_yscale('log')
    ax4.set_ylim(10 ** (-6), 5 * 10 ** (-1))
    # ax4.set_xlim(10 ** (-7), 10 ** (0))
    ax4.set_xlim(10 ** (-1), 10 ** (3))
    ax4.set_ylabel('F/Q (m⁻¹)', fontsize=17)
    ax4.set_xlabel('Q (gm⁻¹s⁻¹)', fontsize=17)
    ax4.set_axisbelow(True)
    ax4.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax4.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax4.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax4.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax4.minorticks_on()

    # Adding the colorbar
    cbaxes = fig2.add_axes([0.13, 0.92, 0.765, 0.01])
    axcb = fig2.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
    axcb.ax.tick_params(labelsize=12)
    axcb.solids.set(alpha=1)
    # axcb.mappable.set_clim(-6,2)
    axcb.set_label('Wind direction 2m (°)', fontsize=17, labelpad=-44)
    fig2.text(0.07, 0.865, '(a)', fontsize=18)
    fig2.text(0.49, 0.865, '(b)', fontsize=18)
    fig2.text(0.07, 0.465, '(c)', fontsize=18)
    fig2.text(0.49, 0.465, '(d)', fontsize=18)
    fig2.tight_layout()
    fig2.set_size_inches(18, 12)
    fig2.savefig(path_folder + '/' + name, bbox_inches='tight', dpi=600)



plt.rc('ytick', labelsize=15)
plt.rc('xtick', labelsize=15)
plot_fig04(u_star_law, sdir_avg15min, F_diffusive_nb_aggregate, F_diffusive_mass_aggregate, Q_avg15min, sandblasting_eff,
           lower_limit_PSD_bin,upper_limit_PSD_bin, True, False, '',
           'fig04.png',
           path_folder)


def mean_fidas(u_star_law, psd_dataframe_lowe, psd_dataframe_lower_mas, F_diffusive_n, F_diffusive_mas,data_smp,sdir_avg15mi,
               limits_sector, dlogd, type_val_flux, lower_limit_PSD_bin, upper_limit_PSD_bin, same_val_as_flux,same_val_Fidas_and_smps,
               cut_10microns, mean_norm_as_flux):
    # psd_dataframe_lower includes a column called 'Cn'
    # psd_dataframe_lower_mass includes a column called 'Cn_mass'

    # haboob on 6th Sept
    # 6/9 16:00h u*=0.59
    # 6/9 16:15h u*=0.49
    # 6/9 16:30h u*=0.424
    # 26/9 15:15h u*=0.426
    # In order to isolate the PSD of the haboob we change artificially the u* of 6/9 16:30h
    # but this does not have an effect on the other figures
    u_star_la = copy.deepcopy(u_star_law)
    limits_sectors=copy.deepcopy(limits_sector)
    sdir_avg15min=copy.deepcopy(sdir_avg15mi)
    # We create intervals of friction velocity
    u_star_la['intervals'] = pd.cut(u_star_la.u_star_law,
                                    bins=[0, 0.1,0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.92]).astype(str)

    psd_dataframe_lower = copy.deepcopy(psd_dataframe_lowe)
    psd_dataframe_lower_mass = copy.deepcopy(psd_dataframe_lower_mas)
    data_smps=copy.deepcopy(data_smp)

    F_diffusive_nb = copy.deepcopy(F_diffusive_n)
    F_diffusive_mass = copy.deepcopy(F_diffusive_mas)

    def timestamps_friction_vel_intervals(u_star_law):
        index_0_005 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.0, 0.1]')[0], 0].index
        index_005_01 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.1, 0.2]')[0], 0].index
        index_01_015 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.2, 0.3]')[0], 0].index
        index_015_02 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.3, 0.4]')[0], 0].index
        index_020_025 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.4, 0.5]')[0], 0].index
        index_025_030 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.5, 0.6]')[0], 0].index
        index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.6, 0.7]')[0], 0].index
        index_035_043 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.7, 0.92]')[0], 0].index

        # We join in a list of list all the timesteps
        indexes_timestamps = []
        indexes_timestamps.append([index_0_005])
        indexes_timestamps.append([index_005_01])
        indexes_timestamps.append([index_01_015])
        indexes_timestamps.append([index_015_02])
        indexes_timestamps.append([index_020_025])
        indexes_timestamps.append([index_025_030])
        indexes_timestamps.append([index_030_035])
        indexes_timestamps.append([index_035_043])
        return indexes_timestamps

    if type_val_flux == 'all_bins_positive':
        # We want to keep only the PSD which contains positive values in the whole PSD starting from 0.43 microns
        # from 0.42170 microns (first interval) not grouping
        # Due to the integration of intervals sometimes the vertical flux in number is positive but in mass is negative
        # as mass is porpotional to radius³
        # for this reason we filter these values:
        F_diffusive_nb.loc[
            F_diffusive_mass[(F_diffusive_mass.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
        F_diffusive_mass.loc[
            F_diffusive_nb[(F_diffusive_nb.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
        # we filter the rest of the negative values
        F_diffusive_nb.loc[
            F_diffusive_nb[(F_diffusive_nb.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
        F_diffusive_mass.loc[
            F_diffusive_mass[(F_diffusive_mass.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan

    if same_val_as_flux == True:
        # We remove the psd values in which we do not have a value of diffusive flux
        psd_dataframe_lower.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
        psd_dataframe_lower_mass.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0], :] = np.nan

    if same_val_Fidas_and_smps == True:
        # this is because for smps we have a shorter period of measurements than for fidas
        data_smps=data_smps[data_smps.index.isin(psd_dataframe_lower.index)]
        u_star_la = u_star_la.loc[
                    data_smps.index[0]:data_smps.index[-1]]
        sdir_avg15min = sdir_avg15min.loc[
                        data_smps.index[0]:data_smps.index[-1]]
        for i in range(len(limits_sectors)):
            limits_sectors[i] = limits_sectors[i].loc[
                                data_smps.index[0]:data_smps.index[-1]]
        psd_dataframe_lower=psd_dataframe_lower.loc[data_smps.index[0]:data_smps.index[-1]]
        psd_dataframe_lower_mass = psd_dataframe_lower_mass.loc[data_smps.index[0]:data_smps.index[-1]]
        indexes_timestamps = timestamps_friction_vel_intervals(u_star_la)
        psd_dataframe_lower.iloc[data_smps.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
        psd_dataframe_lower_mass.iloc[data_smps.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
    else:
        indexes_timestamps = timestamps_friction_vel_intervals(u_star_la)
    # Lower fidas per wind direction whole distribution without cutting anything below or upper
    # whole campaign except haboobs
    psd_dataframe_lower_wd, psd_dataframe_lower_wd_dlogd, psd_dataframe_lower_wd_dlogd_norm, psd_dataframe_lower_mass_wd, psd_dataframe_lower_mass_wd_dlogd, psd_dataframe_lower_mass_wd_dlogd_norm = psd_classified_per_wd(
        psd_dataframe_lower, psd_dataframe_lower_mass, sdir_avg15min, limits_sectors, dlogd, '', '',
        only_normalization=True, last_col=True, lower_limit_PSD=False, upper_limit_PSD=False)

    # Lower fidas per wind direction and per u_star
    # First we separate data according to wind direction and u_star
    # whole campaign
    psd_dataframe_lower_wd_u_star, psd_dataframe_lower_mass_wd_u_star = psd_per_wind_direction_per_u_star_or_zeta(
        psd_dataframe_lower_wd, psd_dataframe_lower_mass_wd, indexes_timestamps, limits_sectors)

    if mean_norm_as_flux == False:
        # This means we first normalize each PSD per timestamp and then we do the mean
        # We normalize with the finner mode and without it
        # Mean PSD per wind direction and per u_star
        if cut_10microns == False:
            # Whole campaign
            psd_dataframe_lower_wd_u_star_avg_dlogd, psd_dataframe_lower_wd_u_star_avg_dlogd_norm, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_wd_u_star_avg_dlogd, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd = psd_wd_u_star_or_zeta_avg(
                psd_dataframe_lower_wd_u_star, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps,
                upper_limit_PSD=False)
            psd_dataframe_lower_mass_wd_u_star_avg_dlogd, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd = psd_wd_u_star_or_zeta_avg(
                psd_dataframe_lower_mass_wd_u_star, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps,
                upper_limit_PSD=False)
        else:  # We want to cut in 10 microns for the normalization
            # Then we calculate the mean per wind direction and u_star normalizing without finner mode and cutting in 10microns
            # Whole campaign
            psd_dataframe_lower_wd_u_star_avg_dlogd, psd_dataframe_lower_wd_u_star_avg_dlogd_norm, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_wd_u_star_avg_dlogd, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd = psd_wd_u_star_or_zeta_avg(
                psd_dataframe_lower_wd_u_star, dlogd, lower_limit_PSD_bin, upper_limit_PSD_bin, limits_sectors,
                indexes_timestamps,
                upper_limit_PSD=True)
            psd_dataframe_lower_mass_wd_u_star_avg_dlogd, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd = psd_wd_u_star_or_zeta_avg(
                psd_dataframe_lower_mass_wd_u_star, dlogd, lower_limit_PSD_bin, upper_limit_PSD_bin, limits_sectors,
                indexes_timestamps,
                upper_limit_PSD=True)
    else:  # We do the mean with positive and negative values and normalize later
        # this part is not complete but I don't use it
        psd_dataframe_lower_wd_u_star_avg_dlogd, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_wd_u_star_avg_dlogd, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd = flux_wd_u_star_or_zeta_avg(
            psd_dataframe_lower_wd_u_star, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps, 'all',
            only_normalization=False, last_col=True, lower_limit_PSD=True, upper_limit_PSD=False)
        psd_dataframe_lower_mass_wd_u_star_avg_dlogd, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd = flux_wd_u_star_or_zeta_avg(
            psd_dataframe_lower_mass_wd_u_star, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps,
            'all', only_normalization=False, last_col=True, lower_limit_PSD=True, upper_limit_PSD=False)

    return u_star_la, psd_dataframe_lower_wd_u_star,psd_dataframe_lower_mass_wd_u_star, psd_dataframe_lower_wd_u_star_avg_dlogd, se_psd_dataframe_lower_wd_u_star_avg_dlogd, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd, psd_dataframe_lower_mass_wd_u_star_avg_dlogd, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim,se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim,nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd


# Mean Lower Fidas per wd per u_star. For normalization we normalize first each timestep and then we calculate the normalized mean
# We remove the anthropogenic mode in the normalization
# u_star_law_modified,psd_dataframe_lower_wd_u_star, psd_dataframe_lower_mass_wd_u_star,psd_dataframe_lower_wd_u_star_avg_dlogd, se_psd_dataframe_lower_wd_u_star_avg_dlogd, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd, psd_dataframe_lower_mass_wd_u_star_avg_dlogd, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd=mean_fidas(
#    u_star_law,psd_dataframe_lower, psd_dataframe_lower_mass,F_diffusive_nb,F_diffusive_mass,sdir_avg15min,limits_sectors, dlogd,'',lower_limit_PSD_bin,upper_limit_PSD_bin,same_val_as_flux=False,cut_10microns=False,mean_norm_as_flux=False)
u_star_la, psd_dataframe_lower_wd_u_star,psd_dataframe_lower_mass_wd_u_star, psd_dataframe_lower_wd_u_star_avg_dlogd, se_psd_dataframe_lower_wd_u_star_avg_dlogd, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd, psd_dataframe_lower_mass_wd_u_star_avg_dlogd, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim,se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim,nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd= mean_fidas(
    u_star_law, psd_dataframe_lower_15avg_iceland, psd_dataframe_lower_15avg_iceland_mass, F_diffusive_nb, F_diffusive_mass,data_smps_15avg, sdir_avg15min,
    limits_sectors, dlogd, '', 0, '', same_val_as_flux=False,same_val_Fidas_and_smps = True, cut_10microns=False,
    mean_norm_as_flux=False)

u_star_la, psd_data_smps_wd_u_star,psd_data_smps_mass_wd_u_star, psd_data_smps_wd_u_star_avg_dlogd, se_psd_data_smps_wd_u_star_avg_dlogd, psd_data_smps_wd_u_star_avg_dlogd_norm_lim, se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_data_smps_wd_u_star_avg_dlogd, psd_data_smps_mass_wd_u_star_avg_dlogd, se_psd_data_smps_mass_wd_u_star_avg_dlogd, psd_data_smps_mass_wd_u_star_avg_dlogd_norm_lim,se_psd_data_smps_mass_wd_u_star_avg_dlogd_norm_lim,nb_samples_psd_data_smps_mass_wd_u_star_avg_dlogd= mean_fidas(
    u_star_law, data_smps_15avg, data_smps_mass_15avg, F_diffusive_nb, F_diffusive_mass,psd_dataframe_lower_15avg_iceland, sdir_avg15min,
    limits_sectors, dlogd_smps, '', 0, '', same_val_as_flux=False,same_val_Fidas_and_smps = True, cut_10microns=False,
    mean_norm_as_flux=False)

def mean_diff_flux(correction_fidasU, F_diffusive_n, F_diffusive_mas, lower_limit_PSD_bin,upper_limit_PSD_bin,upper_limit_PSD,limits_sectors,
                   u_star_law, type_val, norm_as_fidas):
    # if norm_as_fidas=True we select only the PSD in which all the bins from 0.421 microns are positive
    # also, for normalization we normalize first each PSD and then we calculate the mean

    # if norm_as_fidas=False we normalize the mean of the PSD. We have two methods, one using positive and neg values
    # or only using positive values in each bin for the mean

    # type_val can be 'all' or 'positive'
    # type_val=all means we use positive and neg values for the mean
    # type_val=positive means we use only positive values for the mean

    # haboob on 6th Sept
    # 6/9 16:00h u*=0.59
    # 6/9 16:15h u*=0.49
    # 6/9 16:30h u*=0.424
    # 26/9 15:15h u*=0.426
    # In order to isolate the PSD of the haboob we change artificially the u* of 6/9 16:30h
    # but this does not have an effect on the other figures
    u_star_la = copy.deepcopy(u_star_law)

    # We create intervals of friction velocity
    u_star_la['intervals'] = pd.cut(u_star_la.u_star_law,
                                    bins=[0, 0.1,0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.92]).astype(str)

    def timestamps_friction_vel_intervals(u_star_law):
        index_0_005 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.0, 0.1]')[0], 0].index
        index_005_01 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.1, 0.2]')[0], 0].index
        index_01_015 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.2, 0.3]')[0], 0].index
        index_015_02 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.3, 0.4]')[0], 0].index
        index_020_025 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.4, 0.5]')[0], 0].index
        index_025_030 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.5, 0.6]')[0], 0].index
        index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.6, 0.7]')[0], 0].index
        index_035_043 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.7, 0.92]')[0], 0].index

        # We join in a list of list all the timesteps
        indexes_timestamps = []
        indexes_timestamps.append([index_0_005])
        indexes_timestamps.append([index_005_01])
        indexes_timestamps.append([index_01_015])
        indexes_timestamps.append([index_015_02])
        indexes_timestamps.append([index_020_025])
        indexes_timestamps.append([index_025_030])
        indexes_timestamps.append([index_030_035])
        indexes_timestamps.append([index_035_043])
        return indexes_timestamps

    indexes_timestamps = timestamps_friction_vel_intervals(u_star_la)

    F_diffusive_nb = copy.deepcopy(F_diffusive_n)
    F_diffusive_mass = copy.deepcopy(F_diffusive_mas)
    F_diffusive_wd_u_star_dlogd1, F_diffusive_dlogd_norm1, s_e_dlogd1, s_e_dlogd_norm1, nb_samples_used = PSD_mean(
        F_diffusive_nb, dlogd, '', '', only_normalization=True, last_col=True,
        lower_limit_PSD=False, upper_limit_PSD=False)
    F_diffusive_mass_wd_u_star_dlogd1, F_diffusive_mass_dlogd_norm1, s_e_dlogd1, s_e_dlogd_norm1, nb_samples_used = PSD_mean(
        F_diffusive_mass, dlogd, '', '', only_normalization=True, last_col=True,
        lower_limit_PSD=False, upper_limit_PSD=False)

    if norm_as_fidas == True:
        # Diffusive flux per wind direction
        # We want to keep only the PSD which contains positive values in the whole PSD starting from 0.43 microns
        # from 0.42170 microns (first interval) not grouping
        # Due to the integration of intervals sometimes the vertical flux in number is positive but in mass is negative
        # as mass is porpotional to radius³
        # for this reason we filter these values:
        F_diffusive_nb.loc[
            F_diffusive_mass[(F_diffusive_mass.iloc[:, lower_limit_PSD_bin:upper_limit_PSD_bin] <= 0).any(axis=1)].index] = np.nan
        F_diffusive_mass.loc[
            F_diffusive_nb[(F_diffusive_nb.iloc[:, lower_limit_PSD_bin:upper_limit_PSD_bin] <= 0).any(axis=1)].index] = np.nan
        # we filter the rest of the negative values
        F_diffusive_nb.loc[
            F_diffusive_nb[(F_diffusive_nb.iloc[:, lower_limit_PSD_bin:upper_limit_PSD_bin] <= 0).any(axis=1)].index] = np.nan
        F_diffusive_mass.loc[
            F_diffusive_mass[(F_diffusive_mass.iloc[:, lower_limit_PSD_bin:upper_limit_PSD_bin] <= 0).any(axis=1)].index] = np.nan

    # whole campaign
    F_diffusive_nb_wd, F_diffusive_nb_wd_dlogd, F_diffusive_nb_wd_dlogd_norm, F_diffusive_mass_wd, F_diffusive_mass_wd_dlogd, F_diffusive_mass_wd_dlogd_norm = psd_classified_per_wd(
        F_diffusive_nb, F_diffusive_mass, sdir_avg15min, limits_sectors, dlogd, '', '', only_normalization=True,
        last_col=True, lower_limit_PSD=False, upper_limit_PSD=False)

    ######## F_diffusive per wind direction and per u_star ###########
    # First we separate data according to wind direction and u_star
    # whole campaign
    F_diffusive_nb_wd_u_star, F_diffusive_mass_wd_u_star = psd_per_wind_direction_per_u_star_or_zeta(F_diffusive_nb_wd,
                                                                                                     F_diffusive_mass_wd,
                                                                                                     indexes_timestamps,
                                                                                                     limits_sectors)

    # F_diffusive_dlogd per wind direction and per u_star
    # F_diffusive_nb_wd_u_star_dlogd, F_diffusive_mass_wd_u_star_dlogd = psd_per_wind_direction_per_u_star_or_zeta(
    #    F_diffusive_nb_wd_dlogd, F_diffusive_mass_wd_dlogd, indexes_timestamps, limits_sectors)

    if norm_as_fidas == False:
        # We calculate the mean PSD of diffusive flux per wd and u_star taking into account all values in each bin
        F_diffusive_nb_wd_u_star_avg_dlogd, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_nb_wd_u_star_avg_dlogd, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd = flux_wd_u_star_or_zeta_avg(
            F_diffusive_nb_wd_u_star, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps, type_val,
            only_normalization=False, last_col=True, lower_limit_PSD=True, upper_limit_PSD=False)
        F_diffusive_mass_wd_u_star_avg_dlogd, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_mass_wd_u_star_avg_dlogd, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd = flux_wd_u_star_or_zeta_avg(
            F_diffusive_mass_wd_u_star, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps, type_val,
            only_normalization=False, last_col=True, lower_limit_PSD=True, upper_limit_PSD=False)
    else:

        # We first normalize each PSD per timestamp and then we do the mean and calculate the mean normalized PSD
        # Then we calculate the mean per wind direction and u_star normalizing with the finner mode and without it
        # but first we delete all the PSD in which the total amount of particles is negative
        # def filter_neg_val(F_diffusive_nb_wd_u_star):
        #    for i in range(len(F_diffusive_nb_wd_u_star)):
        #        for j in range(len(F_diffusive_nb_wd_u_star[i])):
        #            F_diffusive_nb_wd_u_star[i][j][F_diffusive_nb_wd_u_star[i][j].Cn < 0]=np.nan
        #    return F_diffusive_nb_wd_u_star

        # F_diffusive_nb_wd_u_star=filter_neg_val(F_diffusive_nb_wd_u_star)
        # whole campaign
        F_diffusive_nb_wd_u_star_avg_dlogd, F_diffusive_nb_wd_u_star_avg_dlogd_norm, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_nb_wd_u_star_avg_dlogd, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd = psd_wd_u_star_or_zeta_avg(
            F_diffusive_nb_wd_u_star, dlogd, lower_limit_PSD_bin, upper_limit_PSD_bin, limits_sectors, indexes_timestamps,
            upper_limit_PSD=upper_limit_PSD)
        F_diffusive_mass_wd_u_star_avg_dlogd, F_diffusive_mass_wd_u_star_avg_dlogd_norm, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_mass_wd_u_star_avg_dlogd, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd = psd_wd_u_star_or_zeta_avg(
            F_diffusive_mass_wd_u_star, dlogd, lower_limit_PSD_bin, upper_limit_PSD_bin, limits_sectors, indexes_timestamps,
            upper_limit_PSD=upper_limit_PSD)
        # flux_random_uncert_nb_wd_u_star_avg_dlogd, flux_random_uncert_mass_wd_u_star_avg_dlogd,flux_random_uncert_nb_wd_u_star_avg_dlogd_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_norm, nb_samples_unc = flux_uncert_wd_u_star_avg(
        #    flux_random_uncert_nb_wd_u_star,flux_random_uncert_mass_wd_u_star, limits_sectors, indexes_timestamps,dlogd)
        # flux_random_uncert_nb_wd_u_star_avg_dlogd, flux_random_uncert_mass_wd_u_star_avg_dlogd,nb_samples_unc = flux_uncert_wd_u_star_avg2(
        #    flux_random_uncert_nb_wd_u_star,flux_random_uncert_mass_wd_u_star, limits_sectors, indexes_timestamps,dlogd)
        # flux_random_uncert_nb_wd_u_star_avg_dlogd_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_norm=flux_uncert_wd_u_star_avg_norm(flux_random_uncert_nb_wd_u_star_avg_dlogd,flux_random_uncert_mass_wd_u_star_avg_dlogd,F_diffusive_nb_wd_u_star_avg_dlogd,F_diffusive_mass_wd_u_star_avg_dlogd,F_diffusive_nb_wd_u_star_avg_dlogd_norm,F_diffusive_mass_wd_u_star_avg_dlogd_norm)

    return u_star_la,F_diffusive_nb_wd_u_star, F_diffusive_mass_wd_u_star, F_diffusive_nb_wd_u_star_avg_dlogd, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_nb_wd_u_star_avg_dlogd, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim,nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd, F_diffusive_mass_wd_u_star_avg_dlogd, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_mass_wd_u_star_avg_dlogd, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd

u_star_la,F_diffusive_nb_wd_u_star, F_diffusive_mass_wd_u_star, F_diffusive_nb_wd_u_star_avg_dlogd, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_nb_wd_u_star_avg_dlogd, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd, F_diffusive_mass_wd_u_star_avg_dlogd, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_mass_wd_u_star_avg_dlogd, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd = mean_diff_flux(
    correction_fidasU, F_diffusive_nb_aggregate, F_diffusive_mass_aggregate, lower_limit_PSD_bin,upper_limit_PSD_bin,upper_limit_PSD,limits_sectors, u_star_law,
    type_val='', norm_as_fidas=True)

# F_diffusive_nb_wd_u_star, F_diffusive_mass_wd_u_star,F_diffusive_nb_wd_u_star_avg_dlogd, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_nb_wd_u_star_avg_dlogd, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd, F_diffusive_mass_wd_u_star_avg_dlogd, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_mass_wd_u_star_avg_dlogd, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd=mean_diff_flux(F_diffusive_nb,F_diffusive_mass,limits_sectors,u_star_law, type_val='',norm_as_fidas=True)
# F_diffusive_nb_wd_u_star_avg_dlogd_all, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_all, se_F_diffusive_nb_wd_u_star_avg_dlogd_all, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_all, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_all, F_diffusive_mass_wd_u_star_avg_dlogd_all, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_all, se_F_diffusive_mass_wd_u_star_avg_dlogd_all, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_all, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_all=mean_diff_flux(F_diffusive_nb,F_diffusive_mass,limits_sectors, u_star_law,type_val='all',norm_as_fidas=False)
# F_diffusive_nb_wd_u_star_avg_dlogd_pos, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_pos, se_F_diffusive_nb_wd_u_star_avg_dlogd_pos, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_pos, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_pos, F_diffusive_mass_wd_u_star_avg_dlogd_pos, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_pos, se_F_diffusive_mass_wd_u_star_avg_dlogd_pos, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_pos, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_pos=mean_diff_flux(F_diffusive_nb,F_diffusive_mass,limits_sectors, u_star_law,type_val='positive',norm_as_fidas=False)


plt.rc('ytick', labelsize=20)
plt.rc('xtick', labelsize=20)


def plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm(title, lab_var_top, lab_var_bottom,
                                                                        psd_dataframe_lower_wd_u_star_avg_dlog,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlog,
                                                                        psd_data_smps_wd_u_star_avg_dlog,
                                                                        se_psd_data_smps_wd_u_star_avg_dlog,
                                                                        psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
                                                                        psd_data_smps_wd_u_star_avg_dlogd_norm_lim,
                                                                        se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim,
                                                                        nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd,
                                                                        nb_samples_psd_data_smps_wd_u_star_avg_dlogd,
                                                                        lower_limit_PSD_bin, upper_limit_PSD_bin,
                                                                        diameters,diameters_smps, u_star_law, type_mean_diam,
                                                                        type_events, path_folder, name):
    # title can be 'Upper fidas', 'Lower fidas' or 'Diffusive flux'
    # type_mean_diam=='mean' or type_mean_diam=='log_mean'
    # If we choose mean this means we use the intermediate value between the two ends of each size interval
    # if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    mean_log_diam = np.sqrt(diameters.diam_min * diameters.diam_max)
    # mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
    #            np.log(diameters.diam_max) - np.log(diameters.diam_min))
    # lab='dN/dlogd (# m⁻³)' or 'Norm. dN/dlogd' or 'dM/dlogd (μgm⁻³)' or 'Norm. dM/dlogd'
    # type_events can be 'haboobs' or 'regular' or 'all'
    psd_dataframe_lower_wd_u_star_avg_dlogd = copy.deepcopy(psd_dataframe_lower_wd_u_star_avg_dlog)
    se_psd_dataframe_lower_wd_u_star_avg_dlogd = copy.deepcopy(se_psd_dataframe_lower_wd_u_star_avg_dlog)
    psd_data_smps_wd_u_star_avg_dlogd = copy.deepcopy(psd_data_smps_wd_u_star_avg_dlog)
    se_psd_data_smps_wd_u_star_avg_dlogd = copy.deepcopy(se_psd_data_smps_wd_u_star_avg_dlog)

    if lower_limit_PSD_bin == True:
        t = 3
        r=11

    # if lab_var_top == 'dN/dlogd (# m⁻²s⁻¹)' or lab_var_top == 'dM/dlogd (μgm⁻²s⁻¹)':
    for s in range(len(psd_dataframe_lower_wd_u_star_avg_dlogd)):
        psd_dataframe_lower_wd_u_star_avg_dlogd[s].iloc[:, 0:t] = np.nan
        se_psd_dataframe_lower_wd_u_star_avg_dlogd[s].iloc[:, 0:t] = np.nan
        psd_data_smps_wd_u_star_avg_dlogd[s].iloc[:, r:] = np.nan
        se_psd_data_smps_wd_u_star_avg_dlogd[s].iloc[:, r:] = np.nan

    if title == 'FidasL concentrations' or title == 'FidasU concentrations':
        labels_u_star_intervals = np.sort(u_star_law.intervals.unique())
        labels_u_star_intervals = labels_u_star_intervals[0:-1]
    else:
        # For Diffusive flux we only plot from friction vel >0.2m/s
        labels_u_star_intervals = np.sort(u_star_law.intervals.unique())
        labels_u_star_intervals = labels_u_star_intervals[0:-1]

    if lab_var_top == 'dN/dln$\mathregular{D_i}$ (# m⁻³)':
        # y_top0 = 0.46
        y_top0 = 0.464
        y_bottom0 = 0.31
        # y_bottom0 = 0.33
        x_left0 = 0.317
        x_right0 = 0.474
        x_left1 = 0.74
        x_right1 = 0.897
        colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
                      'black']
        # marks=["-v","-D","-8","-s","-p","-^","-*","-d","-h","->"]
        ymin_top = 10 ** 1
        ymax_top = 9 * 10 ** 8
    elif lab_var_top == 'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)' or lab_var_top == 'd|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)':
        if title == 'Dry deposition flux':
            y_top0 = 0.464
            # y_bottom0 = 0.30
            y_bottom0 = 0.31
            x_left0 = 0.158  # 0.295
            x_right0 = 0.327  # 0.474
            x_left1 = 0.581  # 0.718
            x_right1 = 0.750  # 0.897
            ymax_top = 2 * 10 ** 8
        else:
            y_top0 = 0.464
            # y_bottom0 = 0.30
            y_bottom0 = 0.31
            x_left0 = 0.295
            x_right0 = 0.474
            x_left1 = 0.718
            x_right1 = 0.897
            ymax_top = 6 * 10 ** 7
        ymin_top = 10 ** 3
        colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
                      'black']
        # ,'darkslategrey','black'
        # marks = ["-s","-p", "-^", "-*", "-d","-h", "->"]

    elif lab_var_top == 'dM/dln$\mathregular{D_i}$ (μgm⁻³)':
        y_top0 = 0.464
        y_bottom0 = 0.31
        x_left0 = 0.16
        x_right0 = 0.35
        x_left1 = 0.584
        x_right1 = 0.774
        ymin_top = 5 * 10 ** (-5)
        ymax_top = 5 * 10 ** (4)
        colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
                      'black']
        # marks=["-v","-D","-8","-s","-p","-^","-*","-d","-h","->"]
    elif lab_var_top == 'd$\mathregular{F_m}$/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)' or lab_var_top == 'd|$\mathregular{F_{dep.m.}}$|/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)':
        if title == 'Dry deposition flux':
            y_top0 = 0.462
            y_bottom0 = 0.26
            x_left0 = 0.16
            x_right0 = 0.35
            x_left1 = 0.584
            x_right1 = 0.774
            ymin_top = 5 * 10 ** (-5)
            ymax_top = 1 * 10 ** (4)
        else:
            y_top0 = 0.462
            y_bottom0 = 0.26
            x_left0 = 0.16
            x_right0 = 0.35
            x_left1 = 0.584
            x_right1 = 0.774
            ymin_top = 10 ** (-3)
            ymax_top = 1 * 10 ** (4)

        colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
                      'black']
        # ,'darkslategrey','black'
        # marks = ["-s","-p", "-^", "-*", "-d","-h", "->"]
    if lab_var_bottom == 'Norm. dN/dln$\mathregular{D_i}$' and (
            title == 'FidasU concentrations' or title == 'FidasL concentrations'):
        ymin_bottom = 5 * 10 ** (-4)
        ymax_bottom = 2
    elif lab_var_bottom == 'Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$' and title == 'Diffusive flux':
        ymin_bottom = 5 * 10 ** (-4)
        ymax_bottom = 0.88
    elif lab_var_bottom == 'Norm. d|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$' and title == 'Dry deposition flux':
        ymin_bottom = 10 ** (-2)
        ymax_bottom = 1.1
    elif lab_var_bottom == 'Norm. dM/dln$\mathregular{D_i}$' and (
            title == 'FidasU concentrations' or title == 'FidasL concentrations') and (upper_limit_PSD_bin == 27):
        ymin_bottom = 6 * 10 ** (-4)
        ymax_bottom = 1.05  # 0.75
    elif lab_var_bottom == 'Norm. dM/dln$\mathregular{D_i}$' and (
            title == 'FidasU concentrations' or title == 'FidasL concentrations'):
        ymin_bottom = 1 * 10 ** (-5)
        ymax_bottom = 1.4
    elif lab_var_bottom == 'Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$' and title == 'Diffusive flux':
        ymin_bottom = 1 * 10 ** (-4)
        ymax_bottom = 1.25
    elif lab_var_bottom == 'Norm. d|$\mathregular{F_{dep.m.}}$|/dln$\mathregular{D_i}$' and title == 'Dry deposition flux':
        ymin_bottom = 10 ** (-6)
        ymax_bottom = 1.6

    # titles_subplots = ['Wind Dir.: (≥330º - ≤360º) & (≥0º - <150º)','Wind Dir.: (≥150º - <330º) ',]
    titles_subplots = ['Eastern wind direction sector', 'Western wind direction sector', ]

    gs_top = plt.GridSpec(3, 2, hspace=0.07, height_ratios=[1.5, 0.1, 1.5])
    fig = plt.figure()
    all_axes = []
    for i in range(0, 3):
        if i == 1:
            continue
        else:
            axe0 = fig.add_subplot(gs_top[i, 0])
            axe1 = fig.add_subplot(gs_top[i, 1])

        all_axes = all_axes + [axe0] + [axe1]

    gs_extra1 = plt.GridSpec(1, 1, top=y_top0, bottom=y_bottom0, left=x_left0, right=x_right0)
    gs_extra2 = plt.GridSpec(1, 1, top=y_top0, bottom=y_bottom0, left=x_left1, right=x_right1)

    extra_axes = []
    extra1 = fig.add_subplot(gs_extra1[0, 0])
    extra2 = fig.add_subplot(gs_extra2[0, 0])

    extra_axes = [extra1, extra2]

    # Top subplots
    for i in range(1, -1, -1):
        if i == 1:
            ax1 = all_axes[0]
        else:
            ax1 = all_axes[1]
        for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd[i].shape[0]):
            if title == 'Dry deposition flux':
                if j == 0 or j == 1 or j == 2:
                    continue
                else:
                    ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], label='data',
                             markersize=10, color=colors_lab[j - 3])
                    if (title == 'Diffusive flux' and (
                            type_events == 'regular' or type_events == 'all')) or title == 'Dry deposition flux':
                        ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                                         psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] +
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], alpha=0.3,
                                         facecolor=colors_lab[j - 3])
                        ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                                         psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                                         where=((psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] -
                                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :]) > 0),
                                         alpha=0.3,
                                         facecolor=colors_lab[j - 3])
                        # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] -
                        #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                        #                 psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] +
                        #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], alpha=0.3,
                        #                 facecolor=colors_lab[j-3])
                        print(i)
                        print(j)
                        print(psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] -
                              se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :])

            if title == 'FidasU concentrations' or title == 'FidasL concentrations' or title == 'Diffusive flux':
                ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                         markersize=10, color=colors_lab[j], label='data')
                ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] +
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], alpha=0.3,
                                 facecolor=colors_lab[j])
                ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :]) > 0), alpha=0.3,
                                 facecolor=colors_lab[j])
                handles, labels = ax1.get_legend_handles_labels()
                ax1.plot(diameters_smps.diam_mean, psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :],
                         markersize=10, color=colors_lab[j])
                ax1.fill_between(diameters_smps.diam_mean, psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :],
                                 psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :] +
                                 se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :], alpha=0.3,
                                 facecolor=colors_lab[j])
                ax1.fill_between(diameters_smps.diam_mean, psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :],
                                 psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :] -
                                 se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :],
                                 where=((psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :] -
                                         se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :]) > 0), alpha=0.3,
                                 facecolor=colors_lab[j])
                # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] - se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] + se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], alpha=0.3, facecolor=colors_lab[j])
        labs_int = []
        for s, ind in enumerate(labels_u_star_intervals):
            if title == 'Dry deposition flux':
                labs_int.append(labels_u_star_intervals[s] + ',' + str(
                    nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[s + 3, 0]))
            else:
                labs_int.append(labels_u_star_intervals[s] + ',' + str(
                    nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[s, 0]))
        labs_int_reg = labs_int
        if lab_var_top == 'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)' or lab_var_top == 'dN/dln$\mathregular{D_i}$ (# m⁻³)' or lab_var_top == 'd|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)':
            if title == 'Dry deposition flux':
                loc_legend1 = 2
                loc_legend2 = 6
                box1 = (0.005, 0.845)
                box2 = (0.005, 0.915)
            else:
                loc_legend1 = 'lower left'
                loc_legend2 = 3
                box1 = (0.05, 0.3)
                box2 = (0.02, 0.02)
        else:
            if title == 'Dry deposition flux':
                loc_legend1 = 4
                loc_legend2 = 2
                box1 = (0.999, 0.01)
                box2 = (0.005, 0.999)
            else:
                loc_legend1 = 'upper left'
                loc_legend2 = 4
                box1 = (0.05, 0.3,0.7,0.7)
                box2 = (0.99, 0.3)
        legend1 = ax1.legend(handles,labs_int_reg,
                             title='                 Regular events \n Friction velocity (ms⁻¹), nb samples',
                             title_fontsize=17, framealpha=1, frameon=True, fontsize=16, markerscale=1,
                             handletextpad=0.05, columnspacing=0.3, loc=loc_legend1, bbox_to_anchor=box1, ncol=2)

        # ax1.axvline(x=mean_log_diam[t], color='darkred',linestyle='dashed',linewidth=4, zorder=0)
        ax1.axvline(x=mean_log_diam[0], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
        ax1.set_ylabel(lab_var_top, fontsize=22)
        ax1.set_ylim(ymin_top, ymax_top)
        ax1.set_xlim(0.01, 43)
        plt.rc('ytick', labelsize=20)
        plt.rc('xtick', labelsize=20)
        ax1.grid(b=True, which='major', color='k', linestyle='-')
        ax1.grid(b=True, which='minor', color='grey', linestyle='--')
        ax1.yaxis.set_minor_locator(AutoMinorLocator())
        ax1.set_xscale('log')
        ax1.set_yscale('log')
        # ax1.title.set_text(titles_subplots[i])
        ax1.set_title(titles_subplots[i], fontsize=22)
        ax1.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=22)

    # Bottom subplots
    for i in range(3, 1, -1):
        if i == 3:
            ax1 = all_axes[2]
        else:
            ax1 = all_axes[3]
        for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2][i].shape[0]):
            if title == 'Dry deposition flux':
                if j == 0 or j == 1 or j == 2:
                    continue
                else:
                    ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                             markersize=10, color=colors_lab[j - 3])
                    if (title == 'Diffusive flux' and (
                            type_events == 'regular' or type_events == 'all')) or title == 'Dry deposition flux':
                        ax1.fill_between(diameters.diam_mean,
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] +
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                                         alpha=0.3, facecolor=colors_lab[j - 3])
                        ax1.fill_between(diameters.diam_mean,
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                                         where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] -
                                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j,
                                                 :]) > 0),
                                         alpha=0.3, facecolor=colors_lab[j - 3])
                        # ax1.fill_between(diameters.diam_mean,
                        #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] -
                        #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                        #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] +
                        #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                        #                 alpha=0.3, facecolor=colors_lab[j-3])

            if title == 'FidasU concentrations' or title == 'FidasL concentrations' or title == 'Diffusive flux':
                ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                         markersize=10, color=colors_lab[j])
                ax1.fill_between(diameters.diam_mean,
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] +
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :], alpha=0.3,
                                 facecolor=colors_lab[j])
                ax1.fill_between(diameters.diam_mean,
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :], where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j,:] -se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j,:]) > 0),alpha=0.3, facecolor=colors_lab[j])
                ax1.plot(diameters_smps.diam_mean, psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                         markersize=10, color=colors_lab[j])
                ax1.fill_between(diameters_smps.diam_mean,
                                 psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                                 psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] +
                                 se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :], alpha=0.3,
                                 facecolor=colors_lab[j])
                ax1.fill_between(diameters_smps.diam_mean,
                                 psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                                 psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] -
                                 se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :], where=((psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j,:] -se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j,:]) > 0),alpha=0.3, facecolor=colors_lab[j])
                # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :] - se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :], psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :] + se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :], alpha=0.3, facecolor=colors_lab[j])
        ax1.set_ylabel(lab_var_bottom, fontsize=22)
        ax1.set_ylim(ymin_bottom, ymax_bottom)
        ax1.set_xlim(0.01, 43)
        plt.rc('ytick', labelsize=20)
        plt.rc('xtick', labelsize=20)
        ax1.grid(b=True, which='major', color='k', linestyle='-')
        ax1.grid(b=True, which='minor', color='grey', linestyle='--')
        ax1.yaxis.set_minor_locator(AutoMinorLocator())
        ax1.set_xscale('log')
        # ax1.set_yscale('log')
        ax1.set_title(titles_subplots[i - 2], fontsize=22)

        ax1.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=22)
        # ax1.legend(labs_int, title='Friction velocity (m/s), nb samples',title_fontsize=16,framealpha=1, frameon=True, fontsize=16, markerscale=4,
        #               handletextpad=0.1,loc='lower left', ncol=2)

    # Extra subplots
    for i in range(1, -1, -1):
        if i == 1:
            ax1 = extra_axes[0]
        else:
            ax1 = extra_axes[1]
        for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].shape[0]):
            if title == 'Dry deposition flux':
                if j == 0 or j == 1 or j == 2:
                    continue
                else:
                    ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                             markersize=4, color=colors_lab[j - 3])
                    if (title == 'Diffusive flux' and (
                            type_events == 'regular' or type_events == 'all')) or title == 'Dry deposition flux':
                        ax1.fill_between(diameters.diam_mean,
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] +
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                         alpha=0.3, facecolor=colors_lab[j - 3])
                        ax1.fill_between(diameters.diam_mean,
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                         where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j,
                                                 :]) > 0),
                                         alpha=0.3, facecolor=colors_lab[j - 3])

                        # ax1.fill_between(diameters.diam_mean,
                        #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                        #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                        #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] +
                        #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                        #                 alpha=0.3, facecolor=colors_lab[j-3])
            if title == 'FidasU concentrations' or title == 'FidasL concentrations' or title == 'Diffusive flux':
                ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                         markersize=4, color=colors_lab[j])
                ax1.fill_between(diameters.diam_mean,
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] +
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                 alpha=0.3, facecolor=colors_lab[j])
                ax1.fill_between(diameters.diam_mean,
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :]) > 0),
                                 alpha=0.3, facecolor=colors_lab[j])
                ax1.plot(diameters_smps.diam_mean, psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                         markersize=4, color=colors_lab[j])
                ax1.fill_between(diameters_smps.diam_mean,
                                 psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                 psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] +
                                 se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                 alpha=0.3, facecolor=colors_lab[j])
                ax1.fill_between(diameters_smps.diam_mean,
                                 psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                 psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                                 se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                 where=((psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                                         se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :]) > 0),
                                 alpha=0.3, facecolor=colors_lab[j])
                # ax1.fill_between(diameters.diam_mean,
                #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] +
                #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                #                 alpha=0.3, facecolor=colors_lab[j])
       # ax1.set_ylabel(lab_var_bottom, fontsize=20)
        ax1.set_ylim(ymin_bottom, ymax_bottom)
        ax1.set_xlim(0.01, 43)
        plt.rc('ytick', labelsize=20)
        plt.rc('xtick', labelsize=20)
        ax1.grid(b=True, which='major', color='k', linestyle='-')
        ax1.grid(b=True, which='minor', color='grey', linestyle='--')
        ax1.yaxis.set_minor_locator(AutoMinorLocator())
        ax1.set_xscale('log')
        ax1.set_yscale('log')

    fig.text(0.09, 0.89, '(a)', fontsize=22)
    fig.text(0.51, 0.89, '(b)', fontsize=22)
    fig.text(0.09, 0.48, '(c)', fontsize=22)
    fig.text(0.51, 0.48, '(d)', fontsize=22)
    fig.suptitle(title, fontsize=26, y=0.92)
    fig.tight_layout()
    fig.set_size_inches(21, 29.7)
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=200)


plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('FidasL concentrations',
                                                                    'dN/dln$\mathregular{D_i}$ (# m⁻³)',
                                                                    'Norm. dN/dln$\mathregular{D_i}$',
                                                                    psd_dataframe_lower_wd_u_star_avg_dlogd,
                                                                    se_psd_dataframe_lower_wd_u_star_avg_dlogd,
                                                                    psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
                                                                    se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
                                                                    nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd,
                                                                    0, 0,
                                                                    diameters,
                                                                    u_star_la, 'log_mean', 'all',
                                                                    path_folder,
                                                                    'fig06_haboobs_PSD_dN_dNnorm_lower_fidas_two_wind_dir_whole_campaign_from4thsept_without_integrating.png')


plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('FidasL concentrations',
                                                                    'dN/dln$\mathregular{D_i}$ (# m⁻³)',
                                                                    'Norm. dN/dln$\mathregular{D_i}$',
                                                                    psd_data_smps_wd_u_star_avg_dlogd,
                                                                    se_psd_data_smps_wd_u_star_avg_dlogd,
                                                                    psd_data_smps_wd_u_star_avg_dlogd_norm_lim,
                                                                    se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim,
                                                                    nb_samples_psd_data_smps_wd_u_star_avg_dlogd,
                                                                    0, 0,
                                                                    diameters_smps,
                                                                    u_star_la, 'log_mean', 'all',
                                                                    path_folder,
                                                                    'fig06_smps.png')

plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('FidasL concentrations',
                                                                    'dN/dln$\mathregular{D_i}$ (# m⁻³)',
                                                                    'Norm. dN/dln$\mathregular{D_i}$',
                                                                    psd_dataframe_lower_wd_u_star_avg_dlogd,
                                                                    se_psd_dataframe_lower_wd_u_star_avg_dlogd,
                                                                    psd_data_smps_wd_u_star_avg_dlogd,
                                                                    se_psd_data_smps_wd_u_star_avg_dlogd,
                                                                    psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
                                                                    se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
                                                                    psd_data_smps_wd_u_star_avg_dlogd_norm_lim,
                                                                    se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim,
                                                                    nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd,
                                                                    nb_samples_psd_data_smps_wd_u_star_avg_dlogd,
                                                                    True, 0,
                                                                    diameters,diameters_smps,
                                                                    u_star_la, 'log_mean', 'all',
                                                                    path_folder,
                                                                    'fig06_smps_plus_fidas.png')



plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('FidasL concentrations',
                                                                    'dM/dln$\mathregular{D_i}$ (μgm⁻³)',
                                                                    'Norm. dM/dln$\mathregular{D_i}$',
                                                                    psd_dataframe_lower_mass_wd_u_star_avg_dlogd,
                                                                    se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd,
                                                                    psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim,
                                                                    se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim,
                                                                    nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd,
                                                                    0, 0, diameters,
                                                                    u_star_la, 'log_mean', 'all',
                                                                    path_folder,
                                                                    'fig07_haboobs_PSD_dM_dMnorm_lower_fidas_two_wind_dir_whole_campaign_from4thsept_without_integrating.png')

plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('FidasL concentrations',
                                                                    'dM/dln$\mathregular{D_i}$ (μgm⁻³)',
                                                                    'Norm. dM/dln$\mathregular{D_i}$',
                                                                    psd_dataframe_lower_mass_wd_u_star_avg_dlogd,
                                                                    se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd,
                                                                    psd_data_smps_mass_wd_u_star_avg_dlogd,
                                                                    se_psd_data_smps_mass_wd_u_star_avg_dlogd,
                                                                    psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim,
                                                                    se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim,
                                                                    psd_data_smps_mass_wd_u_star_avg_dlogd_norm_lim,
                                                                    se_psd_data_smps_mass_wd_u_star_avg_dlogd_norm_lim,
                                                                    nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd,
                                                                    nb_samples_psd_data_smps_mass_wd_u_star_avg_dlogd,
                                                                    True, 0, diameters,diameters_smps,
                                                                    u_star_la, 'log_mean', 'all',
                                                                    path_folder,
                                                                    'fig07_smps_plus_fidas.png')



plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Diffusive flux',
                                                                    'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)',
                                                                    'Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$',
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd,
                                                                    se_F_diffusive_nb_wd_u_star_avg_dlogd,
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim,
                                                                    se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim,
                                                                    nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd,
                                                                    0,0, diameters,
                                                                    u_star_la, 'log_mean', 'all',
                                                                    path_folder,
                                                                    'fig08_only_positive_vals.png')

plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Diffusive flux',
                                                                    'd$\mathregular{F_m}$/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)',
                                                                    'Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$',
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd,
                                                                    se_F_diffusive_mass_wd_u_star_avg_dlogd,
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim,
                                                                    se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim,
                                                                    nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd,
                                                                    lower_limit_PSD_bin, upper_limit_PSD_bin, diameters_aggreg,
                                                                    u_star_la, 'log_mean', 'all',
                                                                    path_folder,
                                                                    'fig09_only_positive_vals.png')

plt.rc('ytick', labelsize=20)
plt.rc('xtick', labelsize=20)


def mean_dry_dep_flux(F_diffusive_n, F_diffusive_mas, deposition_flux_nb_dry_de, deposition_flux_mass_dry_de,
                      limits_sectors, u_star_law, type_val, norm_as_fidas):
    # if norm_as_fidas=True we select only the PSD in which all the bins from 0.421 microns are positive
    # also, for normalization we normalize first each PSD and then we calculate the mean

    # if norm_as_fidas=False we normalize the mean of the PSD. We have two methods, one using positive and neg values
    # or only using positive values in each bin for the mean

    # type_val can be 'all' or 'positive'
    # type_val=all means we use positive and neg values for the mean
    # type_val=positive means we use only positive values for the mean

    u_star_la = copy.deepcopy(u_star_law)
    u_star_la = copy.deepcopy(u_star_law)

    # We create intervals of friction velocity
    u_star_la['intervals'] = pd.cut(u_star_la.u_star_law,
                                    bins=[0, 0.1,0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.92]).astype(str)

    def timestamps_friction_vel_intervals(u_star_law):
        index_0_005 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.0, 0.1]')[0], 0].index
        index_005_01 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.1, 0.2]')[0], 0].index
        index_01_015 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.2, 0.3]')[0], 0].index
        index_015_02 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.3, 0.4]')[0], 0].index
        index_020_025 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.4, 0.5]')[0], 0].index
        index_025_030 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.5, 0.6]')[0], 0].index
        index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.6, 0.7]')[0], 0].index
        index_035_043 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.7, 0.92]')[0], 0].index

        # We join in a list of list all the timesteps
        indexes_timestamps = []
        indexes_timestamps.append([index_0_005])
        indexes_timestamps.append([index_005_01])
        indexes_timestamps.append([index_01_015])
        indexes_timestamps.append([index_015_02])
        indexes_timestamps.append([index_020_025])
        indexes_timestamps.append([index_025_030])
        indexes_timestamps.append([index_030_035])
        indexes_timestamps.append([index_035_043])
        return indexes_timestamps

    F_diffusive_nb = copy.deepcopy(F_diffusive_n)
    F_diffusive_mass = copy.deepcopy(F_diffusive_mas)

    deposition_flux_nb_dry_dep = copy.deepcopy(deposition_flux_nb_dry_de)
    deposition_flux_mass_dry_dep = copy.deepcopy(deposition_flux_mass_dry_de)

    if norm_as_fidas == True:
        # Diffusive flux per wind direction
        # We want to keep only the PSD which contains positive values in the whole PSD starting from 0.43 microns
        # from 0.42170 microns (first interval) not grouping
        # Due to the integration of intervals sometimes the vertical flux in number is positive but in mass is negative
        # as mass is porpotional to radius³
        # for this reason we filter these values:
        F_diffusive_nb.loc[
            F_diffusive_mass[(F_diffusive_mass.iloc[:, lower_limit_PSD_bin:upper_limit_PSD_bin] <= 0).any(axis=1)].index] = np.nan
        F_diffusive_mass.loc[
            F_diffusive_nb[(F_diffusive_nb.iloc[:, lower_limit_PSD_bin:upper_limit_PSD_bin] <= 0).any(axis=1)].index] = np.nan
        # we filter the rest of the negative values
        F_diffusive_nb.loc[
            F_diffusive_nb[(F_diffusive_nb.iloc[:, lower_limit_PSD_bin:upper_limit_PSD_bin] <= 0).any(axis=1)].index] = np.nan
        F_diffusive_mass.loc[
            F_diffusive_mass[(F_diffusive_mass.iloc[:, lower_limit_PSD_bin:upper_limit_PSD_bin] <= 0).any(axis=1)].index] = np.nan

        # We filter the same values than in F_diffusive_nb and F_diffusive_mass
        deposition_flux_nb_dry_dep.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
        deposition_flux_mass_dry_dep.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0], :] = np.nan

    # whole campaign
    deposition_flux_nb_dry_dep_wd, deposition_flux_nb_dry_dep_wd_dlogd, deposition_flux_nb_dry_dep_wd_dlogd_norm, deposition_flux_mass_dry_dep_wd, deposition_flux_mass_dry_dep_wd_dlogd, deposition_flux_mass_dry_dep_wd_dlogd_norm = psd_classified_per_wd(
        deposition_flux_nb_dry_dep, deposition_flux_mass_dry_dep, sdir_avg15min, limits_sectors, dlogd, '', '',
        only_normalization=True, last_col=True, lower_limit_PSD=False, upper_limit_PSD=False)
    # We remove the finner mode to normalize the PSD
    deposition_flux_nb_dry_dep_wd, deposition_flux_nb_dry_dep_wd_dlogd_lim, deposition_flux_nb_dry_dep_wd_dlogd_norm_lim, deposition_flux_mass_dry_dep_wd, deposition_flux_mass_dry_dep_wd_dlogd_lim, deposition_flux_mass_dry_dep_wd_dlogd_norm_lim = psd_classified_per_wd(
        deposition_flux_nb_dry_dep, deposition_flux_mass_dry_dep, sdir_avg15min, limits_sectors, dlogd,
        lower_limit_PSD_bin, '', only_normalization=True, last_col=True, lower_limit_PSD=True, upper_limit_PSD=False)


    ######## Dry_dep_flux per wind direction and per u_star ###########
    # First we separate data according to wind direction and u_star
    # whole campaign
    deposition_flux_nb_dry_dep_wd_u_star, deposition_flux_mass_dry_dep_wd_u_star = psd_per_wind_direction_per_u_star_or_zeta(
        deposition_flux_nb_dry_dep_wd, deposition_flux_mass_dry_dep_wd, indexes_timestamps, limits_sectors)

    # F_diffusive_dlogd per wind direction and per u_star
    # whole campaign
    deposition_flux_nb_dry_dep_wd_u_star_dlogd, deposition_flux_mass_dry_dep_wd_u_star_dlogd = psd_per_wind_direction_per_u_star_or_zeta(
        deposition_flux_nb_dry_dep_wd_dlogd, deposition_flux_mass_dry_dep_wd_dlogd, indexes_timestamps, limits_sectors)

    if norm_as_fidas == False:
        # this part is not complete but I don't use it
        # We calculate the mean PSD of dry deposition flux per wd and u_star taking into account all values in each bin
        deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd, deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim, se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd, se_deposition_flux_nb_dry_dep_u_star_avg_dlogd_norm_lim, nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd = flux_wd_u_star_or_zeta_avg(
            deposition_flux_nb_dry_dep_wd_u_star, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps,
            type_val, only_normalization=False, last_col=True, lower_limit_PSD=True, upper_limit_PSD=False)
        deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd, deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim, se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd, se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim, nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd = flux_wd_u_star_or_zeta_avg(
            deposition_flux_mass_dry_dep_wd_u_star, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps,
            type_val, only_normalization=False, last_col=True, lower_limit_PSD=True, upper_limit_PSD=False)
    else:

        # We first normalize each PSD per timestamp and then we do the mean and calculate the mean normalized PSD
        # Then we calculate the mean per wind direction and u_star normalizing with the finner mode and without it
        # but first we delete all the PSD in which the total amount of particles is negative
        # def filter_neg_val(F_diffusive_nb_wd_u_star):
        #    for i in range(len(F_diffusive_nb_wd_u_star)):
        #        for j in range(len(F_diffusive_nb_wd_u_star[i])):
        #            F_diffusive_nb_wd_u_star[i][j][F_diffusive_nb_wd_u_star[i][j].Cn < 0]=np.nan
        #    return F_diffusive_nb_wd_u_star

        # F_diffusive_nb_wd_u_star=filter_neg_val(F_diffusive_nb_wd_u_star)
        # whole campaign
        deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd, deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm, deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim, se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd, se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm, se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim, nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd = psd_wd_u_star_or_zeta_avg(
            deposition_flux_nb_dry_dep_wd_u_star, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps,
            upper_limit_PSD=False)
        deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd, deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm, deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim, se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd, se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm, se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim, nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd = psd_wd_u_star_or_zeta_avg(
            deposition_flux_mass_dry_dep_wd_u_star, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps,
            upper_limit_PSD=False)

    return u_star_la, deposition_flux_nb_dry_dep_wd_u_star, deposition_flux_mass_dry_dep_wd_u_star, deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd,deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim, se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd, se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim,nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd,deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd, deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim, se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd, se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim, nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd


u_star_la, deposition_flux_nb_dry_dep_wd_u_star, deposition_flux_mass_dry_dep_wd_u_star,deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd, deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim, se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd, se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim, nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd, deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd, deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim, se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd, se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim,  nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd = mean_dry_dep_flux(
    F_diffusive_nb, F_diffusive_mass, deposition_flux_nb_dry_dep, deposition_flux_mass_dry_dep, limits_sectors,
    u_star_law, type_val='', norm_as_fidas=True)

if figdry_dep == True:
    plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Dry deposition flux',
                                                                        'd|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)',
                                                                        'Norm. d|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$',
                                                                        deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd,
                                                                        deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4,
                                                                        deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6,
                                                                        se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd,
                                                                        se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4,
                                                                        se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6,
                                                                        deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim,
                                                                        deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim_4,
                                                                        deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim_6,
                                                                        se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim,
                                                                        se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim_4,
                                                                        se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim_6,
                                                                        nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd,
                                                                        nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4,
                                                                        nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6,
                                                                        lower_limit_PSD_bin, upper_limit_PSD_bin,
                                                                        diameters,
                                                                        u_star_law, 'log_mean', 'all',
                                                                        path_folder,
                                                                        'dN_dry_dep_flux_with_direct_z0.png')

    plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Dry deposition flux',
                                                                        'd|$\mathregular{F_{dep.m.}}$|/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)',
                                                                        'Norm. d|$\mathregular{F_{dep.m.}}$|/dln$\mathregular{D_i}$',
                                                                        deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd,
                                                                        deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4,
                                                                        deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6,
                                                                        se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd,
                                                                        se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4,
                                                                        se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6,
                                                                        deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim,
                                                                        deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim_4,
                                                                        deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim_6,
                                                                        se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim,
                                                                        se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim_4,
                                                                        se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim_6,
                                                                        nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd,
                                                                        nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4,
                                                                        nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6,
                                                                        lower_limit_PSD_bin, upper_limit_PSD_bin,
                                                                        diameters,
                                                                        u_star_la, 'log_mean', 'all',
                                                                        path_folder,
                                                                        'dM_dry_dep_flux_with_direct_z0.png')
smps