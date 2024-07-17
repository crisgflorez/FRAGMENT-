#We isolate each event during the campaign in Iceland
#!/usr/bin/env python
#program updated on 7th sept 2022
import pandas as pd
import numpy as np
import datetime
from datetime import datetime
import matplotlib.colors as colors
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
from Open_netcdf_files import open_netcdf_sylv,open_netcdf_psd_soil,open_psd_netcdf,open_saltation_netcdf,open_psd_level2_netcdf, open_friction_vel_netcdf, open_datalogger_netcdf, open_any_netcdf
from collections import OrderedDict
from calculations_PSD import flux_uncert_wd_u_star_avg_with_norm,flux_uncert_wd_u_star_avg_norm,flux_uncert_wd_u_star_avg2,flux_total_uncert_wd_u_star_avg,flux_uncert_syst_wd_u_star_avg,flux_uncert_wd_u_star_avg,variable_classified_per_interval_ustar,dM_dlogd_kok2011,dN_dlogd_kok2011,flux_u_star_or_zeta_avg,psd_classified_per_interval_ustar,psd_u_star_or_zeta_avg,variable_classified_per_wd_per_interval_ustar,flux_wd_u_star_or_zeta_avg,psd_per_wind_direction_per_u_star_or_zeta,psd_wd_u_star_or_zeta_avg,psd_classified_per_wd,PSD_in_mass, PSD_mean,PSD_median,PSD_P10,PSD_P90, PSD_in_volume,vol_weighted_diameter,nb_weighted_diameter,variable_classified_per_wd
from plots_PSD import plot_PSD_together_upper_lower,plot_PSD_together_dust_fluxes,plot_total_dust_flux_nb_per_bin, plot_total_dust_flux_mass_per_bin, plot_total_dust_flux_nb, plot_total_dust_flux_mass, plot_comparison_total_dust_flux_nb
from matplotlib.pyplot import cm
from scipy.optimize import curve_fit
import math
from plots_PSD import plot_mean_PSD_ustar_int,plot_total_nb_15min1h2h,plot_total_nb_15min
from matplotlib.ticker import AutoMinorLocator
from wind_direction_mean_functions import wind_components, wind_direction, mean_sdir
from plots_PSD import type_plot
from matplotlib import ticker, cm
import matplotlib.ticker as mticker
import matplotlib.ticker as mtick
from Dust_flux_calculations_final_v3 import calculations_dust_fluxes
from Dust_flux_calculations_Iceland import calculations_dust_fluxes_iceland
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
from lamda_for_uncertainty import lamda_and_random_dev_calc
from matplotlib.ticker import FormatStrFormatter
from glob import glob
from plots import plot_total_nb_15min
from matplotlib.font_manager import FontProperties

path_folder = '/home/Earth/cgonzal6/Documents/Cristina/iceland/new_graphs/'


###We aggregate by two or three the intervals once the PSD has been transformed to mass
##this code is adapted to be used both for Morocco and Iceland
def aggregation_intervals(psd_dataframe_upper, psd_dataframe_lower, F_diffusive_nb, deposition_flux_nb_dry_dep,
                          diameters, nb_group_int, last_col,tot,campaign):
    #campaign can be "Morocco" or "Iceland"
    #nb_group_int: is the number of bins grouped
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
        print(idx, i, psd_dataframe_upper.shape[1], nb_group_int)
        psd_dataframe_upper_aggregate[idx] = (psd_dataframe_upper.iloc[:, i:i + nb_group_int]).sum(axis=1, min_count=1)
        psd_dataframe_lower_aggregate[idx] = (psd_dataframe_lower.iloc[:, i:i + nb_group_int]).sum(axis=1, min_count=1)
        F_diffusive_nb_aggregate[idx] = (F_diffusive_nb.iloc[:, i:i + nb_group_int]).sum(axis=1, min_count=1)
        deposition_flux_nb_dry_dep_aggregate[idx] = (deposition_flux_nb_dry_dep.iloc[:, i:i + nb_group_int]).sum(axis=1,
                                                                                                                 min_count=1)
        diameters_aggregate_min.append(diameters.diam_min[i])
        if nb_group_int == 4 and i == 60:
            if campaign=='Morocco':
                diameters_aggregate_max.append(diameters.diam_max[i + nb_group_int - 2])
            else:
                diameters_aggregate_max.append(diameters.diam_max[len(diameters) - 1])
        else:
            diameters_aggregate_max.append(diameters.diam_max[i + nb_group_int - 1])

    diameters_aggregate = pd.DataFrame({'diam_min': diameters_aggregate_min, 'diam_max': diameters_aggregate_max})
    # We calculate mean_diameter for each interval
    # diameters['diam_mean'] = diameters.diam_min + ((diameters.diam_max - diameters.diam_min) / 2)
    diameters_aggregate['diam_mean'] = np.sqrt(diameters_aggregate.diam_min * diameters_aggregate.diam_max)
    psd_dataframe_upper_aggregate[tot] = psd_dataframe_upper_aggregate.iloc[:,
                                         0:(psd_dataframe_upper_aggregate.shape[1])].sum(axis=1, min_count=1)
    psd_dataframe_lower_aggregate[tot] = psd_dataframe_lower_aggregate.iloc[:,
                                         0:(psd_dataframe_lower_aggregate.shape[1])].sum(axis=1, min_count=1)
    F_diffusive_nb_aggregate[tot] = F_diffusive_nb_aggregate.iloc[:, 0:(F_diffusive_nb_aggregate.shape[1])].sum(axis=1,
                                                                                                                min_count=1)
    deposition_flux_nb_dry_dep_aggregate[tot] = deposition_flux_nb_dry_dep_aggregate.iloc[:,
                                                0:(deposition_flux_nb_dry_dep_aggregate.shape[1])].sum(axis=1,
                                                                                                       min_count=1)
    return psd_dataframe_upper_aggregate, psd_dataframe_lower_aggregate, F_diffusive_nb_aggregate, deposition_flux_nb_dry_dep_aggregate, diameters_aggregate


################### DATA FROM ICELAND ################################
# Specify the path of the file that you want to open
common_path = '/esarchive/scratch/cgonzal6'
# We specify the frequency of the data (for instruments connected to datalogger 1 is always 1S) and the path where we have the netcdf files
Freq = '1S'
dat_nb = 1  # dat_nb=1 refers to datalogger1 and dat_nb=2 refers to datalogger2
#Friction velocity from Iceland
path_u = common_path + '/FRAGMENT_ICELAND/data_organized/lev2/friction_vel/u_star_law_3dsonics.nc'
u_star_law_iceland = open_friction_vel_netcdf(path_u)
u_star_law_iceland = u_star_law_iceland.replace(-9999, np.nan)
#z0 from Iceland
path_z0 = common_path + '/FRAGMENT_ICELAND/data_organized/lev2/friction_vel/z0_law_3dsonics.nc'
z0_law_iceland = open_friction_vel_netcdf(path_z0)
z0_law_iceland = z0_law_iceland.replace(-9999, np.nan)
#L from Iceland
path_L_law = common_path + '/FRAGMENT_ICELAND/data_organized/lev2/friction_vel/L_law_3dsonics.nc'
L_law_iceland = open_friction_vel_netcdf(path_L_law)
L_law_iceland = L_law_iceland.replace(-9999, np.nan)

#Wind speed from Iceland
Freq = '1S'
dat_nb = 1  # dat_nb=1 refers to datalogger1 and dat_nb=2 refers to datalogger2
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/2dsonics/wspd.nc'  # Path where it is the wind speed file
wspd_iceland = open_datalogger_netcdf(path, Freq, dat_nb)
wspd_iceland = wspd_iceland.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
#Wind direction from Iceland
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/2dsonics/sdir.nc'  # Path where it is the wind direction file
sdir_iceland = open_datalogger_netcdf(path, Freq, dat_nb)
sdir_iceland = sdir_iceland.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
# We calculate the wind components for each height at 1s resolution
wind_comp_004 = wind_components(wspd_iceland.wspd004, sdir_iceland.sdir004)
wind_comp_008 = wind_components(wspd_iceland.wspd008, sdir_iceland.sdir008)
wind_comp_02 = wind_components(wspd_iceland.wspd02, sdir_iceland.sdir02)
wind_comp_05 = wind_components(wspd_iceland.wspd05, sdir_iceland.sdir05)
wind_comp_10 = wind_components(wspd_iceland.wspd10, sdir_iceland.sdir10)
wind_comp = pd.concat([wind_comp_004, wind_comp_008, wind_comp_02, wind_comp_05, wind_comp_10], axis=1)
wind_comp.columns = ['U_004', 'V_004', 'U_008', 'V_008', 'U_02', 'V_02', 'U_05', 'V_05', 'U_10', 'V_10']
del wind_comp_02, wind_comp_008, wind_comp_004, wind_comp_10, wind_comp_05
sdir_avg15min_iceland = mean_sdir(wind_comp)  # We calculate 15min avg wind direction of 2 sonics
###PRESSURE###
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/barometer/p015.nc'
p = open_datalogger_netcdf(path, Freq='1S', dat_nb=1)
p = p.replace(-9999, np.nan)
######## TEMPERATURE ##########
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/rtd_temp/t.nc'  # Path where it is the temperature file
t = open_datalogger_netcdf(path, Freq, dat_nb)
t = t.replace(-9999, np.nan)  # This is to replace all the -9999 by nan
######## RELATIVE HUMIDITY 0.5m ##########
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/temp_rh/rh005.nc'  # Path where it is the relative humidity at 0.5m file
rh005 = open_datalogger_netcdf(path, Freq, dat_nb)
rh005 = rh005.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
######## PRECIPITATION ##########
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/raingauge/prec.nc'  # Path where it is the relative humidity at 0.5m file
prec = open_datalogger_netcdf(path, Freq, dat_nb)
prec = prec.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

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
#I only consider the 15min averages in which there are at least 10 samples
data_smps_15avg=data_smps_15avg[points]
data_smps_15avg['Cn'] = data_smps_15avg.iloc[:, 0:(data_smps_15avg.shape[1])].sum(axis=1, min_count=1)
# We transform psd from number to mass in micrograms/m³
data_smps_mass_15avg = PSD_in_mass(data_smps_15avg, diameters_smps, '')
data_smps_15avg = data_smps_15avg * pow(10, 6)  # we transform Particles/cm³ to Particles/m³
dlogd_smps = [(math.log(diameters_smps.diam_max.iloc[idx] * pow(10, -6)) - math.log(
    diameters_smps.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters_smps))]

#Open file of Sylvain
#File before the flooding
path = '/home/Earth/cgonzal6/Documents/Cristina/iceland/datos_sylvain_islandia/stage_2023/ICELAND_20210810-000000_20210824-233000_15min.nc'
data_sylv_bf = open_netcdf_sylv(path)
# Iterate through the dictionary and replace -9999 with np.nan in each DataFrame
for df_name, df in data_sylv_bf.items():
    data_sylv_bf[df_name] = df.replace(-999, np.nan)

#File after the flooding
path = '/home/Earth/cgonzal6/Documents/Cristina/iceland/datos_sylvain_islandia/stage_2023/ICELAND_20210825-000000_20210905-233000_15min.nc'
data_sylv_af = open_netcdf_sylv(path)
# Iterate through the dictionary and replace -9999 with np.nan in each DataFrame
for df_name, df in data_sylv_af.items():
    data_sylv_af[df_name] = df.replace(-999, np.nan)

#We want to compare the differences of concentration between the closest fidas and welas
data_sylv_bf['dust_2_0m'][data_sylv_bf['dust_2_0m'] < 0] = np.nan
data_sylv_af['dust_1_7m'][data_sylv_af['dust_1_7m'] < 0] = np.nan

welas1_7=data_sylv_bf['dust_2_0m'].append(data_sylv_af['dust_1_7m'])
welas1_7=welas1_7.reindex(pd.date_range(start=welas1_7.index[0], end=welas1_7.index[-1],
                                                        freq='15min'))

welas1_7['Cn'] = welas1_7.iloc[:, 0:(welas1_7.shape[1])].sum(axis=1,min_count=1)
welas1_7.index=welas1_7.index.tz_localize('UTC')

# We extract the 3dsonic data from Sylvain's files. We combine both files in one
wspd3dsonic_1 = data_sylv_bf['u_sonic_1_0m'].append(data_sylv_af['u_sonic_0_7m'])
wspd3dsonic_2 = data_sylv_bf['u_sonic_2_0m'].append(data_sylv_af['u_sonic_1_7m'])
wspd3dsonic_3 = data_sylv_bf['u_sonic_3_0m'].append(data_sylv_af['u_sonic_2_7m'])
wspd3dsonic_4 = data_sylv_bf['u_sonic_4_0m'].append(data_sylv_af['u_sonic_3_7m'])


common_path = '/esarchive/scratch/cgonzal6'
path_upper = common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190903_111500.nc'
psd_dataframe_upper_aux, diameters_morocco = open_psd_level2_netcdf(path_upper)
del psd_dataframe_upper_aux
diameters_morocco['diam_mean']=np.sqrt(diameters_morocco.diam_min*diameters_morocco.diam_max)
diameters_welas=diameters_morocco.iloc[9:64,:]
diameters_welas=diameters_welas.reset_index(drop=True)
dlogd_welas = [(math.log(diameters_welas.diam_max.iloc[idx] * pow(10, -6)) - math.log(
    diameters_welas.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters_welas))]

#welas1_7 = welas1_7 / pow(10, 6)  # we transform Particles/m³ to Particles/cm³
#to use PSD_in_mass we have to introduce the data in particles/cm³ and welas are in particles/m³
welas1_7_mass = PSD_in_mass(welas1_7/ pow(10, 6), diameters_welas, 'log_mean')



################ 15 MIN AVG FOR FILES FROM DATALOGGER 1 #########################
# We do a 15-min average
smch1_avg15min = smch1.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
smch2_avg15min = smch2.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
smcv_avg15min = smcv.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
t_avg15min = t.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
p_avg15min = p.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
rh005_avg15min = rh005.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
wspd_avg15min = wspd_iceland.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00

#Fidas data from Iceland
limit_int=True #we remove part of the intervals in the PSD

###Fidas 1_ upper level2 Iceland
path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev2/fidas1_upper/psd_upper_15avg_20210811_173000.nc'
psd_dataframe_upper_15avg_iceland, diameters_fidas_iceland=open_psd_netcdf(path)
psd_dataframe_upper_15avg_iceland= psd_dataframe_upper_15avg_iceland.replace(-9999, np.nan)

###Fidas 2_ lower level2 Iceland
path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev2/fidas2_lower/psd_lower_15avg_20210811_173000.nc'
psd_dataframe_lower_15avg_iceland, diameters_fidas_iceland=open_psd_netcdf(path)
psd_dataframe_lower_15avg_iceland= psd_dataframe_lower_15avg_iceland.replace(-9999, np.nan)

diameters_fidas_iceland['diam_mean']=np.sqrt(diameters_fidas_iceland.diam_min*diameters_fidas_iceland.diam_max)

##For some applications we want to limit the size intervals
# 0.48 to 42.16microns. Fidas is not efficient below 0.48 microns
if limit_int == True:
    psd_dataframe_upper_15avg_iceland = psd_dataframe_upper_15avg_iceland.iloc[:, 3:]
    psd_dataframe_upper_15avg_iceland = psd_dataframe_upper_15avg_iceland.T.reset_index(drop=True).T
    psd_dataframe_lower_15avg_iceland = psd_dataframe_lower_15avg_iceland.iloc[:, 3:]
    psd_dataframe_lower_15avg_iceland = psd_dataframe_lower_15avg_iceland.T.reset_index(drop=True).T
    diameters_fidas_iceland = diameters_fidas_iceland[3:].reset_index(drop=True)

# We calculate the total number of particles
psd_dataframe_upper_15avg_iceland['Cn'] = psd_dataframe_upper_15avg_iceland.iloc[:, 0:(psd_dataframe_upper_15avg_iceland.shape[1])].sum(axis=1, min_count=1)
psd_dataframe_lower_15avg_iceland['Cn'] = psd_dataframe_lower_15avg_iceland.iloc[:, 0:(psd_dataframe_lower_15avg_iceland.shape[1])].sum(axis=1, min_count=1)

method='original_diameters' #can be also 'Yue' or 'Jeronimo' or 'original_diameters
#dust_shape can be 'sphere' or shape='ellipsoid'
dust_shape='ellipsoid'
ref_ind=3
correction_fidasU=False #We correct fidas upper according to lambdas
# We load diffusive fluxes
VDDP1,cte_uncert,F_diffusive_nb_without_heavy_correction_ice, F_diffusive_mass_without_heavy_correction_ice, diameters_ice,deposition_flux_mass_dry_dep_ice,deposition_flux_nb_dry_dep_ice=calculations_dust_fluxes_iceland(correction_fidasU,method,dust_shape,ref_ind,diameters_fidas_iceland,psd_dataframe_upper_15avg_iceland,psd_dataframe_lower_15avg_iceland,u_star_law_iceland,L_law_iceland,z0_law_iceland)

#We do not correct the heavy particle
F_diffusive_nb_iceland=F_diffusive_nb_without_heavy_correction_ice
F_diffusive_mass_iceland=F_diffusive_mass_without_heavy_correction_ice
F_diffusive_nb_iceland['Cn'] = F_diffusive_nb_iceland.iloc[:, 0:(F_diffusive_nb_iceland.shape[1])].sum(axis=1, min_count=1)
F_diffusive_mass_iceland['Cn_mass'] = F_diffusive_mass_iceland.iloc[:, 0:(F_diffusive_mass_iceland.shape[1])].sum(axis=1, min_count=1)

# We transform psd from number to mass in micrograms/m³
psd_dataframe_upper_15avg_iceland_mass = PSD_in_mass(psd_dataframe_upper_15avg_iceland, diameters_fidas_iceland, 'log_mean')
psd_dataframe_upper_15avg_iceland = psd_dataframe_upper_15avg_iceland * pow(10, 6)  # we transform Particles/cm³ to Particles/m³

# We transform psd from number to mass in micrograms/m³
psd_dataframe_lower_15avg_iceland_mass = PSD_in_mass(psd_dataframe_lower_15avg_iceland, diameters_fidas_iceland, 'log_mean')
psd_dataframe_lower_15avg_iceland = psd_dataframe_lower_15avg_iceland * pow(10, 6)  # we transform Particles/cm³ to Particles/m³


interval_of_study_start = '2021-08-11 17:30:00'
interval_of_study_end = '2021-09-04 11:00:00'
u_star_law_iceland = u_star_law_iceland.loc[interval_of_study_start:interval_of_study_end]
z0_law_iceland = z0_law_iceland.loc[interval_of_study_start:interval_of_study_end]
psd_dataframe_upper_15avg_iceland= psd_dataframe_upper_15avg_iceland.loc[interval_of_study_start:interval_of_study_end]
psd_dataframe_upper_15avg_iceland_mass = psd_dataframe_upper_15avg_iceland_mass.loc[interval_of_study_start:interval_of_study_end]
psd_dataframe_lower_15avg_iceland = psd_dataframe_lower_15avg_iceland.loc[interval_of_study_start:interval_of_study_end]
psd_dataframe_lower_15avg_iceland_mass = psd_dataframe_lower_15avg_iceland_mass.loc[interval_of_study_start:interval_of_study_end]
sdir_avg15min_iceland = sdir_avg15min_iceland.loc[interval_of_study_start:interval_of_study_end]
F_diffusive_nb_iceland = F_diffusive_nb_iceland.loc[interval_of_study_start:interval_of_study_end]
F_diffusive_mass_iceland = F_diffusive_mass_iceland.loc[interval_of_study_start:interval_of_study_end]

Q_avg15min = Q_avg15min.loc[interval_of_study_start:interval_of_study_end]
dmean_15min = dmean_15min.loc[interval_of_study_start:interval_of_study_end]
#We replace the nans (this is when the instrument had energy but there was no saltation) by zero
#Q_avg15min = Q_avg15min.fillna(0)
#dmean_15min =dmean_15min.fillna(0)

#Sometimes the santris had not energy (solar panels were not enough)
#We add nans to these timestamps
# We have less values of Q because data finish on 29sept at 23:45h so we add nans until 1oct 8h
Q_avg15min = Q_avg15min.reindex(
    pd.date_range(start=u_star_law_iceland.index[0], end=u_star_law_iceland.index[-1],
                  freq='900s'))  # Filling the gaps with NaN
dmean_15min = dmean_15min.reindex(
    pd.date_range(start=u_star_law_iceland.index[0], end=u_star_law_iceland.index[-1],
                  freq='900s'))  # Filling the gaps with NaN
smch1_avg15min = smch1_avg15min.loc[interval_of_study_start:interval_of_study_end]
smch2_avg15min = smch2_avg15min.loc[interval_of_study_start:interval_of_study_end]
smcv_avg15min = smcv_avg15min.loc[interval_of_study_start:interval_of_study_end]
wspd_avg15min = wspd_avg15min.loc[interval_of_study_start:interval_of_study_end]
t_avg15min = t_avg15min.loc[interval_of_study_start:interval_of_study_end]
p_avg15min = p_avg15min.loc[interval_of_study_start:interval_of_study_end]
prec = prec.loc[interval_of_study_start:interval_of_study_end]
rh005_avg15min = rh005_avg15min.loc[interval_of_study_start:interval_of_study_end]

#sandblasting_eff = pd.DataFrame((F_diffusive_mass_iceland.Cn_mass / 10 ** (9)) / (Q_avg15min.Q_santri4_bf))
#sandblasting_eff.iloc[(np.where(sandblasting_eff < 0))[0]] = np.nan

#For Iceland we have 62 efficient bins (0.48-42.16 microns)
###We aggregate by four the intervals once the PSD has been transformed to mass
psd_dataframe_upper_aggregate_iceland, psd_dataframe_lower_aggregate_iceland, F_diffusive_nb_aggregate_iceland,deposition_flux_nb_dry_dep_aggregate_iceland, diameters_aggreg_iceland = aggregation_intervals(
    psd_dataframe_upper_15avg_iceland,
    psd_dataframe_lower_15avg_iceland, F_diffusive_nb_iceland,deposition_flux_nb_dry_dep_ice, diameters_fidas_iceland, nb_group_int=4, last_col=True,tot='Cn',campaign='Iceland')
psd_dataframe_upper_mass_aggregate_iceland, psd_dataframe_lower_mass_aggregate_iceland, F_diffusive_mass_aggregate_iceland,deposition_flux_mass_dry_dep_aggregate_iceland, diameters_aggreg_iceland = aggregation_intervals(
    psd_dataframe_upper_15avg_iceland_mass,
    psd_dataframe_lower_15avg_iceland_mass, F_diffusive_mass_iceland, deposition_flux_mass_dry_dep_ice,diameters_fidas_iceland, nb_group_int=4, last_col=True,tot='Cn_mass',campaign='Iceland')


dlogd_iceland = [(math.log(diameters_fidas_iceland.diam_max.iloc[idx] * pow(10, -6)) - math.log(
    diameters_fidas_iceland.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters_fidas_iceland))]
dlogd_iceland_integ = [(math.log(diameters_aggreg_iceland.diam_max.iloc[idx] * pow(10, -6)) - math.log(
    diameters_aggreg_iceland.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters_aggreg_iceland))]

# We remove the diffusive_flux values in which total net diffusive flux in mass and number is negative
F_diffusive_mass_aggregate_iceland.iloc[(np.where(F_diffusive_nb_aggregate_iceland.Cn < 0))[0]] = np.nan
F_diffusive_nb_aggregate_iceland.iloc[(np.where(F_diffusive_mass_aggregate_iceland.Cn_mass < 0))[0]] = np.nan
F_diffusive_mass_aggregate_iceland.iloc[(np.where(F_diffusive_mass_aggregate_iceland.Cn_mass < 0))[0]] = np.nan
F_diffusive_nb_aggregate_iceland.iloc[(np.where(F_diffusive_nb_aggregate_iceland.Cn < 0))[0]] = np.nan

# We also select only the timesteps in which all the bins above the anthropogenic mode are positive
# 1:14 means from diam_min=0.65microns to diam_max=27.38microns
F_diffusive_nb_aggregate_iceland.loc[
    F_diffusive_mass_aggregate_iceland[(F_diffusive_mass_aggregate_iceland.iloc[:, 1:14] <= 0).any(axis=1)].index] = np.nan
F_diffusive_mass_aggregate_iceland.loc[
    F_diffusive_nb_aggregate_iceland[(F_diffusive_nb_aggregate_iceland.iloc[:, 1:14] <= 0).any(axis=1)].index] = np.nan
# we filter the rest of the negative values
F_diffusive_nb_aggregate_iceland.loc[
    F_diffusive_nb_aggregate_iceland[(F_diffusive_nb_aggregate_iceland.iloc[:, 1:14] <= 0).any(axis=1)].index] = np.nan
F_diffusive_mass_aggregate_iceland.loc[
    F_diffusive_mass_aggregate_iceland[(F_diffusive_mass_aggregate_iceland.iloc[:, 1:14] <= 0).any(axis=1)].index] = np.nan

# We recalculate the total nb and mass of particles removing the first 2 bins in integrated size bin
# So cn and cn_mass are the total amount of particles from 0.65microns to 27.38 microns in integrated size bin
F_diffusive_nb_aggregate_iceland.Cn = F_diffusive_nb_aggregate_iceland.iloc[:, 1:14].sum(axis=1, min_count=1)
F_diffusive_mass_aggregate_iceland.Cn_mass = F_diffusive_mass_aggregate_iceland.iloc[:, 1:14].sum(axis=1, min_count=1)

dust_events_start=['2021-08-12 16:45:00','2021-08-14 13:00:00','2021-08-15 17:00:00','2021-08-24 09:30:00','2021-08-29 16:15:00','2021-08-30 10:30:00','2021-08-31 09:45:00','2021-09-01 08:30:00','2021-09-03 10:45:00']
dust_events_end=['2021-08-12 18:15:00','2021-08-14 18:00:00','2021-08-15 19:45:00','2021-08-24 12:00:00','2021-08-29 17:45:00','2021-08-30 19:15:00','2021-08-31 18:30:00','2021-09-01 19:45:00','2021-09-03 19:30:00']

PSDs_peaks=['2021-08-12 17:30:00','2021-08-14 13:30:00','2021-08-14 14:45:00','2021-08-14 18:00:00','2021-08-15 17:45:00','2021-08-15 18:45:00','2021-08-15 19:00:00','2021-08-24 12:00:00','2021-08-30 17:30:00','2021-08-30 18:15:00','2021-08-30 19:15:00','2021-08-31 16:00:00','2021-09-01 08:45:00','2021-09-01 09:30:00','2021-09-01 13:00:00','2021-09-01 14:45:00','2021-09-01 17:45:00','2021-09-03 13:45:00','2021-09-03 14:00:00','2021-09-03 19:30:00']
PSDs_2peaks=['2021-08-12 18:00:00','2021-08-24 11:45:00','2021-09-01 08:30:00','2021-09-01 19:15:00','2021-09-01 19:45:00','2021-09-03 13:30:00','2021-09-03 17:30:00','2021-09-03 17:45:00']
PSDs_fine=['2021-08-14 13:00:00','2021-08-15 19:45:00','2021-08-29 16:15:00','2021-08-29 17:45:00','2021-08-30 10:30:00','2021-08-30 11:15:00','2021-08-30 11:30:00','2021-08-31 16:15:00','2021-09-01 10:15:00','2021-09-01 10:30:00','2021-09-01 14:30:00','2021-09-01 17:30:00']

#We remove the PSDs that show strange peaks
for i,ind in enumerate(PSDs_peaks):
    F_diffusive_nb_aggregate_iceland.loc[ind]=np.nan
    F_diffusive_mass_aggregate_iceland.loc[ind]=np.nan
for i,ind in enumerate(PSDs_2peaks):
    F_diffusive_nb_aggregate_iceland.loc[ind]=np.nan
    F_diffusive_mass_aggregate_iceland.loc[ind]=np.nan
for i,ind in enumerate(PSDs_fine):
    F_diffusive_nb_aggregate_iceland.loc[ind]=np.nan
    F_diffusive_mass_aggregate_iceland.loc[ind]=np.nan

#We create the wind rose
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
    colors_new_cmap = ['lightgrey','indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown']
    # colors_new_cmap = ['#CD919E','#8B2323','#8B5A00','#CD8162','#EEC900','#66CDAA','#EEEE00','#00008B','#EE1289']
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
    plt.setp(ax.get_legend().get_texts(), fontsize='16')  # for legend text
    plt.setp(ax.get_legend().get_title(), fontsize='16')  # for legend title
    ax.set_title(lab_height, fontsize=24)
    # plt.gca().tight_layout()
    # plt.gca().set_size_inches(18, 12)
    plt.savefig(path_folder + name, bbox_inches='tight', dpi=300)


def plot_time_series_F_Q(z0_law,u_star_law,wspd_avg15min,sdir_avg15min,smch1_avg15min,smch2_avg15min,smcv_avg15min,dmean_15min,diameters,F_diffusive_nb,F_diffusive_mass,Q_avg15min, lab_15min,x,yaxis_log,rel_conc,path_folder,name):
    # dataframe_15min for Fidas must contain a column called "Cn_mass" which is the total amount of particles (cm⁻3) in the whole range
    # dataframe_15min_mass for welas must contain a column called "Cn_mass" which is the total amount of mass (microgr/m3) in the whole range
    # dataframe_smps for smps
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

    # Indixes where F_diffusive_mass.Cn_mass is not nan
    valid_indices =F_diffusive_mass[F_diffusive_mass['Cn_mass'].notna()].index

    # Indixes where there is F_diffusive_mass.Cn_mass but not Q
    valid_indices2 =Q_avg15min[Q_avg15min['Q_santri4_bf'].isna()].index

    hours, dateFmt, xlocator = type_plot(x)
    plt.rc('ytick', labelsize=25)
    plt.rc('xtick', labelsize=25)
    # yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
    # rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes

    last_col = F_diffusive_nb.shape[1] - 1
    gs_top = plt.GridSpec(5, 1, hspace=0.07)
    gs_base = plt.GridSpec(5, 1, top=0.87, hspace=0.2)
    fig = plt.figure()
    ax_top = fig.add_subplot(gs_top[0, :])  # Need to create the first one to share...
    other_axes_top = [fig.add_subplot(gs_top[i, :], sharex=ax_top) for i in range(1, 4)]
    top_axes = [ax_top] + other_axes_top

    ax_bo = fig.add_subplot(gs_base[4, :])  # Need to create the first one to share...

    # Hide shared x-tick labels
    for ax in top_axes[:]:
        plt.setp(ax.get_xticklabels(), visible=False)

    ax6=top_axes[0]
    for index_lines in valid_indices:
        ax6.axvline(x=index_lines, color='grey', alpha=0.2)
    #ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir004'], label='Wind dir. 0.4m', color='#8B0000',s=0.5)
    #ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir008'], label='Wind dir. 0.8m', color='#EE6A50',s=0.5)
    ax5 = ax6.twinx()
    ax5.set_ylim(bottom=0, top = 360)
    ax5.yaxis.set_major_locator(mticker.FixedLocator([0,90,180,270,360]))
    ax5.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax6.scatter(wspd_avg15min.index, wspd_avg15min['wspd02'], label='Wind speed 2m', color='orange',s=4)
    lns2=ax6.plot(wspd_avg15min.index, wspd_avg15min['wspd02'], label='Wind speed 2m', color='orange',lw=2)
    ax5.scatter(sdir_avg15min.index, sdir_avg15min['sdir02'], label='Wind dir. 2m', color='black',s=4)
    lns1=ax5.plot(sdir_avg15min.index, sdir_avg15min['sdir02'], label='Wind dir. 2m', color='black',lw=2)
    lns = lns1 + lns2
    labs = [l.get_label() for l in lns]
    leg = ax5.legend(lns, labs, loc='upper right', borderpad=0.07, fontsize=24, markerscale=10, ncol=2)  # Legend

    ax6.set_ylim(bottom=0, top = 20)
    ax6.yaxis.set_minor_locator(AutoMinorLocator(2))
    #ax6.yaxis.set_minor_locator(mticker.FixedLocator([45,135,225,315]))
    #ax6.legend(bbox_to_anchor=(0.984, 0.236),handletextpad=0.04,framealpha=0.5, frameon=False, fontsize=12, markerscale=7, loc='best', ncol=1)
    ax6.grid(b=True, which='major', color='k', linestyle='-')
    ax6.grid(b=True, which='minor', color='grey', linestyle='--')
    ax6.set_xlim(sdir_avg15min.index[0], sdir_avg15min.index[len(sdir_avg15min.index)-1])
    ax6.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax6.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax6.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    ax6.tick_params(axis='x', labelsize=25)

    ax7 = top_axes[1]
    for index_lines in valid_indices:
        ax7.axvline(x=index_lines, color='grey', alpha=0.2)
    ax3 = ax7.twinx()
    ax3.set_yscale('log')
    ax3.set_ylim(bottom=10**(-8), top = 6*10**(-2))
    ax7.scatter(u_star_law.index, u_star_law['u_star_law'], label='u$_{*}$ (ms⁻¹)', s=4, color='orange')
    lns2=ax7.plot(u_star_law.index, u_star_law['u_star_law'], label='u$_{*}$ (ms⁻¹)', color="orange",lw=2)

    ax3.scatter(z0_law.index, z0_law['z0_law'], label='z$_{0}$ (m)', color='black',s=4)
    lns1=ax3.plot(z0_law.index, z0_law['z0_law'], label='z$_{0}$ (m)', color='black',lw=2)
    lns = lns1 + lns2
    labs = [l.get_label() for l in lns]
    leg = ax3.legend(lns, labs, loc='upper right', borderpad=0.07, fontsize=24, markerscale=10, ncol=2)  # Legend

    ax7.set_ylim(bottom=0, top=0.8)
    ax7.set_yticks(np.linspace(0, 0.8, 5))
    ax7.yaxis.set_minor_locator(AutoMinorLocator())
    ax7.grid(b=True, which='major', color='k', linestyle='-')
    ax7.grid(b=True, which='minor', color='grey', linestyle='--')
    ax7.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index) - 1])
    ax7.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax7.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax7.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    ax7.tick_params(axis='x', labelsize=25)

    ax11 = top_axes[2]
    for index_lines in valid_indices:
        ax11.axvline(x=index_lines, color='grey', alpha=0.2)
    ax11.plot(smch1_avg15min.index, smch1_avg15min['smch1'], label='VWC1', color='orange',lw=2)
    ax11.plot(smch2_avg15min.index, smch2_avg15min['smch2'], label='VWC2', color='blue',lw=2)
    ax11.plot(smcv_avg15min.index, smcv_avg15min['smcv'], label='VWC3', color='green',lw=2)
    #ax11.set_ylabel('VWC (%)', fontsize=14)
    ax11.set_ylim(bottom=0, top=0.45)
    # ax2.margins(0)
    #leg = ax11.legend(framealpha=0.5, frameon=True, fontsize=12, markerscale=7, loc='best', ncol=3)
    leg = ax11.legend(loc='upper right', borderpad=0.07, fontsize=24, markerscale=10, ncol=3)  # Legend
    #leg_lines = leg.get_lines()
    ax11.grid(b=True, which='major', color='k', linestyle='-')
    ax11.grid(b=True, which='minor', color='grey', linestyle='--')
    ax11.set_xlim(smch1_avg15min.index[0], smch1_avg15min.index[len(smch1_avg15min.index) - 1])
    ax11.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax11.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax11.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    ax9=top_axes[3]
    for index_lines in valid_indices:
        ax9.axvline(x=index_lines, color='grey', alpha=0.2)
    ax8 = ax9.twinx()
    ax8.set_ylabel('Mean diam. (µm)', fontsize=25)
    ax8.set_yticks(np.linspace(0, 400, 5))
    ax8.set_ylim(0, 400)
    ax8.yaxis.set_minor_locator(AutoMinorLocator(2))
    lns2 = ax9.plot(Q_avg15min.index, Q_avg15min.Q_santri4_bf * 1000, label='Q Santri4_bf', color='black',lw=2)
    ax9.scatter(Q_avg15min.index, Q_avg15min.Q_santri4_bf * 1000, s=4, color='black')
    lns1 = ax8.plot(dmean_15min.index, dmean_15min['dmean_Q_santri4'], label='Mean diam.', color='#8B0000',lw=2)
    lns = lns1 + lns2
    labs = [l.get_label() for l in lns]
    leg = ax8.legend(lns, labs, loc='upper right', borderpad=0.07, fontsize=24, markerscale=10, ncol=2)  # Legend

    ax9.grid(b=True, which='major', color='k', linestyle='-')
    ax9.grid(b=True, which='minor', color='grey', linestyle='--')
    ax9.set_xlim(Q_avg15min.index[0], Q_avg15min.index[len(Q_avg15min.index) - 1])
    ax9.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax9.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax9.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    ax9.tick_params(axis='x', labelsize=25)
    ax9.set_yscale('log')
    ax9.set_ylim(2*10**(-1),2*10**3)
    # ax9.yaxis.set_minor_locator(AutoMinorLocator())
    ax9.tick_params(axis='y', which='minor')

    ax1 = ax_bo
    ax1.plot(F_diffusive_nb.index,
             F_diffusive_nb['Cn'], label=lab_15min, color='black', zorder=1,lw=2)
    ax1.scatter(F_diffusive_nb.index,
                F_diffusive_nb['Cn'], s=60, color='black')
    ax1.scatter(valid_indices2,F_diffusive_nb.loc[valid_indices2]['Cn'],marker='*',s=100,color='red', zorder=2)
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax1.set_ylabel(' Number conc.(# m⁻³)', fontsize=18)
    # ax1.set_ylabel(' Number conc. 0.20-17.78µm (# m⁻³)',fontsize=18)
    # ax1.set_yscale('log')
    ax1.set_ylim(1 * 10 ** (4), 1 * 10 ** 8)
    ax1.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=25)
    plt.rc('xtick', labelsize=25)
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
    CS = ax2.contourf(F_diffusive_nb.index, diameters.diam_mean, np.transpose(F_diffusive_nb.iloc[:, 0:last_col]),
                      locator=ticker.LogLocator(), cmap=cmap, alpha=0.5)
    ax2.set_yscale('log')

    p2 = ax2.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.242, p2[2] - p2[0] , 0.011])
    cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    cbar.solids.set(alpha=0.7)
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out', length=2, pad=0, labelsize=18)
    if rel_conc == True:
        cbar.set_label('% $\mathregular{F_n}$ per bin between 0.65-27.38µm (# m⁻²s⁻¹)', fontsize=18, labelpad=-17,
                       y=0.8)
    else:
        cbar.set_label('$\mathregular{F_n}$ per bin between 0.65-27.38µm (# m⁻²s⁻¹)', fontsize=18, labelpad=-17, y=0.8)
    ax2.set_ylabel('$\mathregular{D_i}$ (μm)', fontsize=25)
    ax2.tick_params(axis='both', length=8, labelsize=25)
    ax2.tick_params(axis='both', which='minor', length=5, labelsize=25)
    ax2.set_ylim(0.74, diameters.diam_mean.max())
    leg1 = ax1.legend(frameon=False, fontsize=24, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax1.set_zorder(ax2.get_zorder() + 1)
    ax1.patch.set_visible(False)
    ax1.tick_params(axis='y', labelsize=25)
    # ax1.set_yscale('log')
    # ax1.set_ylim(10**(-4),8*10**7)
    # ax2.add_artist(leg1)
    # leg1.remove()
    ax1.set_xlim(F_diffusive_nb.index[0], F_diffusive_nb.index[len(F_diffusive_nb.index) - 1])
    ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    ax1.set_xlabel(str(F_diffusive_nb[0].index[0].date()),fontsize=25)
    for index, label in enumerate(ax1.xaxis.get_ticklabels()):
        if index % 2 != 0:
            label.set_visible(False)

    fig.text(0.065,0.75,'Wind speed (ms⁻¹)', fontsize=25,rotation=90)
    fig.text(0.06, 0.88, '(a)', fontsize=25)
    fig.text(0.065, 0.62, 'u$_{*}$ (ms⁻¹)', fontsize=25, rotation=90)
    fig.text(0.06, 0.726, '(b)', fontsize=25)
    fig.text(0.065, 0.47, 'VWC (%)', fontsize=25, rotation=90)
    fig.text(0.065, 0.31, 'Q (gm⁻¹s⁻¹)', fontsize=25, rotation=90)
    fig.text(0.06, 0.568, '(c)', fontsize=25)
    fig.text(0.065, 0.15, '$\mathregular{F_n}$ (# m⁻²s⁻¹)', fontsize=25, rotation=90)
    fig.text(0.06, 0.408, '(d)', fontsize=25)
    fig.text(0.06, 0.256, '(e)', fontsize=25)

    fig.tight_layout()
    # fig.set_size_inches(21,23)
    fig.set_size_inches(24, 28)
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=150)


def figfluxes_vs_u_star_iceland(u_star_la, color_variable_name,color_variable,F_diffusive_nb_ori, F_diffusive_n,F_diffusive_mass_ori, F_diffusive_mas, Q_avg15mi,dmean_15mi,
               common_vals, common_size_with_morocco, dir_w, name,name2,name3,name4,name5,name6, path_folder):
    # This figure has to be done with the integrated resolution of the bins (4 by 4)
    # select_wind_dir==True means we want to make the plot considering only one wind direction
    # dir_w=='mhamid'means we consider only wind direction coming from M'hamid'
    # common_vals==True means we consider exactly the same values of F and Q
    #F_diffusive_nb_ori and F_diffusive_mass_ori in original size bin resolution
    #F_diffusive_n and F_diffusive_mas in integrated size bin resolution
    #I use the integration of bins 4 by 4 but then in order to select the same size range as in Morocco
    #I recalculate the total amount of particles using the original size bin because in Morocco the last integrated bin had 3 bins instead of 4
    #if common_size_with_morocco==True this means we use the total amount of particles from 0.86 microns to 19.11microns
    #if common_size_with_morocco==False this means we use the total amount of particles from 0.86 microns to 27.38microns


    F_diffusive_mass_orig = copy.deepcopy(F_diffusive_mass_ori)
    F_diffusive_nb_orig = copy.deepcopy(F_diffusive_nb_ori)
    F_diffusive_mass = copy.deepcopy(F_diffusive_mas)
    F_diffusive_nb = copy.deepcopy(F_diffusive_n)
    dmean_15min = copy.deepcopy(dmean_15mi)

    color_variable = copy.deepcopy(color_variable)
    Q_avg15min = copy.deepcopy(Q_avg15mi)
    u_star_law = copy.deepcopy(u_star_la)

    # So cn and cn_mass are the total amount of particles from 0.65microns to 19.10 microns in original size bin to match Moroccan results
    F_diffusive_nb_orig.Cn = F_diffusive_nb_orig.iloc[:, 4:51].sum(axis=1, min_count=1)
    F_diffusive_mass_orig.Cn_mass = F_diffusive_mass_orig.iloc[:, 4:51].sum(axis=1, min_count=1)

    # Join the dataframes on the index
    #I want to identify the periods where there was F but not Q
    merged_df = F_diffusive_mass.join(Q_avg15min, how='inner')
    filtered_df = merged_df[(merged_df['Cn_mass'].notna()) & (merged_df['Q_santri4_bf'].isna())]
    # Extract the timestamps
    timestamps_vector = filtered_df.index
    F_withoutQ=copy.deepcopy(F_diffusive_mass_orig)
    #We first remove timestamps in which F is not positive in our criteria
    F_withoutQ.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan


    if common_vals == True:
        #common vals refers to coincident measurements between F and Q
        # We remove the diffusive_flux values in which saltation flux is nan
        # Be careful because sometimes we do not have a value of Q but we have a value of the diameter of the saltator
        #This is because Martina considered fluxes only if fit had r^2 > 0.5
        dmean_15min.iloc[Q_avg15min.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
        F_diffusive_mass.iloc[Q_avg15min.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
        Q_avg15min.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
        dmean_15min.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
        #We remove the periods in which I have determined that there is not F with the criteria of above 0.65microns and below 27.38microns
        #and also when there is no saltation
        F_diffusive_nb_orig.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
        F_diffusive_mass_orig.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan

    if common_size_with_morocco == True:
        F_diffusive_nb.Cn=F_diffusive_nb_orig.Cn
        F_diffusive_mass.Cn_mass=F_diffusive_mass_orig.Cn_mass

    sandblasting_eff = pd.DataFrame((F_diffusive_mass.Cn_mass / 10 ** (9)) / (Q_avg15min.Q_santri4_bf))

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
    ax1.scatter(u_star_law.loc[timestamps_vector].u_star_law,F_withoutQ.loc[timestamps_vector].Cn_mass,s=50,color='blue')
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.set_ylabel('Diffusive flux (μgm⁻²s⁻¹)', fontsize=17)
    ax1.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    ax1.set_ylim(2 * 10 ** (0), 2 * 10 ** 4)
    # ax1.set_ylim(8 * 10 ** (-4), 1 * 10 ** 4)
    ax1.set_xlim(0.1, 0.8)
    ax1.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax1.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax1.set_axisbelow(True)
    ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')

    if color_variable_name=='Wind direction 2m (°)':
        sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=color_variable.sdir02, cmap=cmap, norm=norm,
                         marker="*",
                         s=50, alpha=1, edgecolors='none', zorder=33)
    elif color_variable_name=='Saltation flux (gm⁻¹s⁻¹)':
        sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=color_variable.Q_santri4_bf*1000, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=33,vmin=0, vmax=135)
    elif color_variable_name=='Mean diameter of saltator (µm)':
        sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=color_variable.dmean_Q_santri4, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=33,vmin=115, vmax=295)
    # sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=zeta_law.zeta_law, cmap=cmap, norm=norm,marker="*",
    #                 s=21,alpha=1, edgecolors='none',zorder=10)
    # We delete nan values because if not we can't apply linear regression
    # We remove the diffusive_flux values in which total net diffusive flux in mass is negative
    F_diffusive_mass2 = copy.deepcopy(F_diffusive_mass)
    u_star_law2 = copy.deepcopy(u_star_law)
    F_diffusive_mass2.iloc[u_star_law2.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    u_star_law2.iloc[F_diffusive_mass2.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
    F_diffusive_mass2 = F_diffusive_mass2.Cn_mass.dropna()

    Q_avg15min2 = copy.deepcopy(Q_avg15min)
    Q_avg15min2.iloc[u_star_law2.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    Q_avg15min2 = Q_avg15min2.Q_santri4_bf.dropna()
    u_star_law2 = u_star_law2.u_star_law.dropna()

    # We focus for u*>0.16
    # We focus for u*>0.3
    #u_star_law2[u_star_law2 < 0.3] = np.nan
    #u_star_law2[Q_avg15min2*1000 < 20] = np.nan
    F_diffusive_mass2[u_star_law2.isna().to_numpy().nonzero()[0]] = np.nan
    F_diffusive_mass2 = F_diffusive_mass2.dropna()
    u_star_law2 = u_star_law2.dropna()
    fit = np.polyfit(np.log(u_star_law2), np.log(F_diffusive_mass2), 1)
    x = np.linspace(u_star_law2.min(), u_star_law2.max(), 1000000)
    ax1.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
    #print('F vs u* for u*>0.16m/s')
    print(fit)
    x_1 = sm.add_constant(np.log(u_star_law2))
    res1 = sm.OLS(endog=np.log(F_diffusive_mass2), exog=x_1).fit()
    slope = res1.params[0]
    print(res1.summary())
    ax1.text(0.011, 0.935,
             'F=(%.2e)u$_*^{%.2f}$ for all u$_{*}$, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=ax1.transAxes,
             color='black',
             size=17, bbox=dict(facecolor='white', edgecolor='none'),
             weight='bold')  # 0.011, 0.88 'F$_{{d}}$=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.1ms⁻¹'
    #F=(%.2e)u$_*^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f
    #'F=(%.2e)u$_*^{%.2f}$ for Q>20g/(ms), R$^2$=%.2f'
    # We focus for u*>0.2
    # u_star_law2[u_star_law2 < 0.2] = np.nan
    # F_diffusive_mass2[u_star_law2.isna().to_numpy().nonzero()[0]] = np.nan
    # F_diffusive_mass2 = F_diffusive_mass2.dropna()
    # u_star_law2 = u_star_law2.dropna()
    # fit = np.polyfit(np.log(u_star_law2), np.log(F_diffusive_mass2), 1)
    # x = np.linspace(u_star_law2.min(), u_star_law2.max(), 1000000)
    # ax1.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
    # print('F vs u* for u*>0.2m/s')
    # print(fit)
    # x_1 = sm.add_constant(np.log(u_star_law2))
    # res1 = sm.OLS(endog=np.log(F_diffusive_mass2), exog=x_1).fit()
    # print(res1.summary())
    # ax1.text(0.011, 0.88,
    #          'F=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
    #          transform=ax1.transAxes,
    #          color='#EE9A00',
    #          size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 0.011, 0.81,

    # We plot saltation flux in g/ms versus u_star_law. Data are in kg but for representation we use g so we multiply by 1000
    ax2.minorticks_on()
    if color_variable_name=='Wind direction 2m (°)':
        sc = ax2.scatter(u_star_law.u_star_law, Q_avg15min.Q_santri4_bf * 1000, c=color_variable.sdir02, cmap=cmap, norm=norm,
                         marker="*",
                         s=50, alpha=1, edgecolors='none', zorder=33)
    elif color_variable_name=='Saltation flux (gm⁻¹s⁻¹)':
        sc = ax2.scatter(u_star_law.u_star_law, Q_avg15min.Q_santri4_bf * 1000, c=color_variable.Q_santri4_bf*1000, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=33,vmin=0, vmax=135)
    elif color_variable_name=='Mean diameter of saltator (µm)':
        sc = ax2.scatter(u_star_law.u_star_law, Q_avg15min.Q_santri4_bf * 1000, c=color_variable.dmean_Q_santri4, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5,zorder=33,vmin=115, vmax=295)

    Q_avg15min2 = copy.deepcopy(Q_avg15min)
    u_star_law4 = copy.deepcopy(u_star_law)
    Q_avg15min2.iloc[u_star_law4.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    u_star_law4.iloc[Q_avg15min2.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
    Q_avg15min2 = Q_avg15min2.Q_santri4_bf.dropna()
    u_star_law4 = u_star_law4.u_star_law.dropna()


    # We focus for u*>0.16
    # We focus for u*>0.3
    # u_star_law2[u_star_law2 < 0.3] = np.nan
    #u_star_law4[Q_avg15min2 * 1000 < 20] = np.nan
    # We focus for u*>0.16
    #u_star_law4[u_star_law4 < 0.3] = np.nan
    Q_avg15min2[u_star_law4.isna().to_numpy().nonzero()[0]] = np.nan
    Q_avg15min2 = Q_avg15min2.dropna()
    u_star_law4 = u_star_law4.dropna()
    fit = np.polyfit(np.log(u_star_law4), np.log(Q_avg15min2 * 1000), 1)
    x = np.linspace(u_star_law4.min(), u_star_law4.max(), 1000000)
    ax2.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
    #print('Q vs u* for u*>0.16')
    print(fit)
    x_1 = sm.add_constant(np.log(u_star_law4))
    res1 = sm.OLS(endog=np.log(Q_avg15min2 * 1000), exog=x_1).fit()
    print(res1.summary())
    ax2.text(1.211, 0.935,
             'Q=(%.2e)u$_*^{%.2f}$ for all u$_{*}$, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=ax1.transAxes,
             color='black',
             size=17, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, 0.88
    #'Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f'
    # # We focus for u*>0.2
    # u_star_law4[u_star_law4 < 0.2] = np.nan
    # Q_avg15min2[u_star_law4.isna().to_numpy().nonzero()[0]] = np.nan
    # Q_avg15min2 = Q_avg15min2.dropna()
    # u_star_law4 = u_star_law4.dropna()
    # fit = np.polyfit(np.log(u_star_law4), np.log(Q_avg15min2*1000), 1)
    # x = np.linspace(u_star_law4.min(), u_star_law4.max(), 1000000)
    # ax2.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
    # print('Q vs u* for u*>0.2')
    # print(fit)
    # x_1 = sm.add_constant(np.log(u_star_law4))
    # res1 = sm.OLS(endog=np.log(Q_avg15min2*1000), exog=x_1).fit()
    # print(res1.summary())
    # ax2.text(1.211, 0.88,
    #          'Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
    #          transform=ax1.transAxes,
    #          color='#EE9A00',
    #          size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, 0.81

    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_ylabel('Saltation flux (gm⁻¹s⁻¹)', fontsize=17)
    ax2.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    ax2.set_ylim(1 * 10 ** (-2), 10 ** 3)
    # ax2.set_ylim(1 * 10 ** (-5), 10 ** 0)
    ax2.set_xlim(0.1, 0.8)
    ax2.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax2.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax2.set_axisbelow(True)
    ax2.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax2.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax2.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax2.xaxis.grid(which='minor', color='gray', linestyle='dashed')

    if color_variable_name=='Wind direction 2m (°)':
        sc = ax3.scatter(u_star_law.u_star_law, sandblasting_eff, c=color_variable.sdir02, cmap=cmap, norm=norm,
                         marker="*",
                         s=50, alpha=1, edgecolors='none', zorder=33)
    elif color_variable_name=='Saltation flux (gm⁻¹s⁻¹)':
        sc = ax3.scatter(u_star_law.u_star_law, sandblasting_eff, c=color_variable.Q_santri4_bf*1000, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=33,vmin=0, vmax=135)
    elif color_variable_name=='Mean diameter of saltator (µm)':
        sc = ax3.scatter(u_star_law.u_star_law, sandblasting_eff, c=color_variable.dmean_Q_santri4, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=33,vmin=115, vmax=295)
    sandblasting_eff2 = copy.deepcopy(sandblasting_eff)
    u_star_law5 = copy.deepcopy(u_star_law)
    sandblasting_eff2.iloc[u_star_law5.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    u_star_law5.iloc[sandblasting_eff2[0].isna().to_numpy().nonzero()[0], :] = np.nan
    sandblasting_eff2 = sandblasting_eff2[0].dropna()

    Q_avg15min2 = copy.deepcopy(Q_avg15min)
    Q_avg15min2.iloc[u_star_law5.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    Q_avg15min2 = Q_avg15min2.Q_santri4_bf.dropna()
    u_star_law5 = u_star_law5.u_star_law.dropna()

    # We focus for u*>0.16
    # We focus for u*>0.3
    # u_star_law2[u_star_law2 < 0.3] = np.nan
    #u_star_law5[Q_avg15min2 * 1000 < 20] = np.nan
    # We focus for u*>0.16
    #u_star_law5[u_star_law5 < 0.3] = np.nan
    sandblasting_eff2[u_star_law5.isna().to_numpy().nonzero()[0]] = np.nan
    sandblasting_eff2 = sandblasting_eff2.dropna()
    u_star_law5 = u_star_law5.dropna()
    fit = np.polyfit(np.log(u_star_law5), np.log(sandblasting_eff2), 1)
    x = np.linspace(u_star_law5.min(), u_star_law5.max(), 1000000)
    ax3.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
    #print('F/Q vs u* for u*>0.16m/s')
    print(fit)
    x_1 = sm.add_constant(np.log(u_star_law5))
    res1 = sm.OLS(endog=np.log(sandblasting_eff2), exog=x_1).fit()
    print(res1.summary())
    ax3.text(0.011, -0.25,
             'F/Q=(%.2e)u$_*^{%.2f}$ for all u$_{*}$, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=ax1.transAxes,
             color='black',
             size=17, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 0.011, -0.307
    #'F/Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f'
    # # We focus for u*>0.2
    # u_star_law5[u_star_law5 < 0.2] = np.nan
    # sandblasting_eff2[u_star_law5.isna().to_numpy().nonzero()[0]] = np.nan
    # sandblasting_eff2 = sandblasting_eff2.dropna()
    # u_star_law5 = u_star_law5.dropna()
    # fit = np.polyfit(np.log(u_star_law5), np.log(sandblasting_eff2), 1)
    # x = np.linspace(u_star_law5.min(), u_star_law5.max(), 1000000)
    # ax3.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
    # print('F/Q vs u* for u*>0.2m/s')
    # print(fit)
    # x_1 = sm.add_constant(np.log(u_star_law5))
    # res1 = sm.OLS(endog=np.log(sandblasting_eff2), exog=x_1).fit()
    # print(res1.summary())
    # ax3.text(0.011, -0.307,
    #          'F/Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
    #          transform=ax1.transAxes,
    #          color='#EE9A00',
    #          size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 0.011, -0.377
    ax3.set_xscale('log')
    ax3.set_yscale('log')
    ax3.set_ylim(10 ** (-6), 5 * 10 ** (-3))
    ax3.set_xlim(0.1, 0.8)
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

    if color_variable_name=='Wind direction 2m (°)':
        sc = ax4.scatter(Q_avg15min.Q_santri4_bf * 1000, sandblasting_eff, c=color_variable.sdir02, cmap=cmap, norm=norm,
                         marker="*",
                         s=50, alpha=1, edgecolors='none', zorder=33)
    elif color_variable_name=='Saltation flux (gm⁻¹s⁻¹)':
        sc = ax4.scatter(Q_avg15min.Q_santri4_bf * 1000, sandblasting_eff, c=color_variable.Q_santri4_bf*1000, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=33,vmin=0, vmax=135)
    elif color_variable_name=='Mean diameter of saltator (µm)':
        sc = ax4.scatter(Q_avg15min.Q_santri4_bf * 1000, sandblasting_eff, c=color_variable.dmean_Q_santri4, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=33,vmin=115, vmax=295)

    sandblasting_eff3 = copy.deepcopy(sandblasting_eff)
    Q_avg15min3 = copy.deepcopy(Q_avg15min)
    sandblasting_eff3.iloc[Q_avg15min3.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
    Q_avg15min3.iloc[sandblasting_eff3[0].isna().to_numpy().nonzero()[0], :] = np.nan
    sandblasting_eff3 = sandblasting_eff3[0].dropna()
    Q_avg15min3 = Q_avg15min3.Q_santri4_bf.dropna()

    # We focus for u*>0.16
    sandblasting_eff4 = copy.deepcopy(sandblasting_eff)
    Q_avg15min4 = copy.deepcopy(Q_avg15min)
    sandblasting_eff4.iloc[Q_avg15min4.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
    Q_avg15min4.iloc[sandblasting_eff4[0].isna().to_numpy().nonzero()[0], :] = np.nan
    #sandblasting_eff4[u_star_law.u_star_law < 0.3] = np.nan
    #Q_avg15min4[u_star_law.u_star_law < 0.3] = np.nan

    #sandblasting_eff4[Q_avg15min4.Q_santri4_bf * 1000 < 20] = np.nan
    #Q_avg15min4[Q_avg15min4.Q_santri4_bf * 1000 < 20] = np.nan


    sandblasting_eff4 = sandblasting_eff4[0].dropna()
    Q_avg15min4 = Q_avg15min4.Q_santri4_bf.dropna()

    fit = np.polyfit(np.log(Q_avg15min4 * 1000), np.log(sandblasting_eff4), 1)
    #print('F/Q vs Q for u*>0.16m/s')
    print(fit)
    x_1 = sm.add_constant(np.log(Q_avg15min4 * 1000))
    res1 = sm.OLS(endog=np.log(sandblasting_eff4), exog=x_1).fit()
    print(res1.summary())
    x = np.linspace(Q_avg15min4.min() * 1000, Q_avg15min4.max() * 1000, 1000000)
    ax4.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
    # regression equations
    ax4.text(1.211, -0.256,
             'F/Q=(%.2e)Q$^{%.2f}$ for Q>20g/(ms), R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=ax1.transAxes,
             color='black',
             size=17, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, -0.310
    # 'F/Q=(%.2e)Q$^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f'
    # # We focus for u*>0.2
    # sandblasting_eff5 = copy.deepcopy(sandblasting_eff)
    # Q_avg15min5 = copy.deepcopy(Q_avg15min)
    # sandblasting_eff5.iloc[Q_avg15min5.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
    # Q_avg15min5.iloc[sandblasting_eff5[0].isna().to_numpy().nonzero()[0], :] = np.nan
    # sandblasting_eff5[u_star_law.u_star_law < 0.2] = np.nan
    # Q_avg15min5[u_star_law.u_star_law < 0.2] = np.nan
    #
    # sandblasting_eff5 = sandblasting_eff5[0].dropna()
    # Q_avg15min5 = Q_avg15min5.Q_santri4_bf.dropna()
    #
    # fit = np.polyfit(np.log(Q_avg15min5*1000), np.log(sandblasting_eff5), 1)
    # print('F/Q vs Q for u*>0.2m/s')
    # print(fit)
    # x_1 = sm.add_constant(np.log(Q_avg15min5*1000))
    # res1 = sm.OLS(endog=np.log(sandblasting_eff5), exog=x_1).fit()
    # print(res1.summary())
    # x = np.linspace(Q_avg15min5.min()*1000, Q_avg15min5.max()*1000, 1000000)
    # ax4.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
    # # regression equations
    # ax4.text(1.211, -0.310,
    #          'F/Q=(%.2e)Q$^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
    #          transform=ax1.transAxes,
    #          color='#EE9A00',
    #          size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, -0.380

    ax4.set_xscale('log')
    ax4.set_yscale('log')
    ax4.set_ylim(10 ** (-6), 5 * 10 ** (-3))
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
    if color_variable_name=='Wind direction 2m (°)':
        axcb = fig2.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
    elif color_variable_name == 'Saltation flux (gm⁻¹s⁻¹)':
        axcb = fig2.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(0,135)  # For Q between 0 and 135 and for dmean between 115-295
    elif color_variable_name == 'Mean diameter of saltator (µm)':
        axcb = fig2.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(115,295)  # For Q between 0 and 135 and for dmean between 115-295
    axcb.ax.tick_params(labelsize=12)
    axcb.solids.set(alpha=1)
    # axcb.mappable.set_clim(-6,2)
    axcb.set_label(color_variable_name, fontsize=17, labelpad=-44)
    fig2.text(0.07, 0.865, '(a)', fontsize=18)
    fig2.text(0.49, 0.865, '(b)', fontsize=18)
    fig2.text(0.07, 0.465, '(c)', fontsize=18)
    fig2.text(0.49, 0.465, '(d)', fontsize=18)
    fig2.tight_layout()
    fig2.set_size_inches(18, 12)
    fig2.savefig(path_folder + '/' + name, bbox_inches='tight', dpi=600)

    fig3, ax1 = plt.subplots(nrows=1, ncols=1, sharex=False, sharey=False,
                                                  gridspec_kw={'hspace': 0.19})
    # We plot diffusive flux in microg/m²s versus u_star_law
    plt.rc('ytick', labelsize=15)
    plt.rc('xtick', labelsize=15)

    ax1.minorticks_on()
    ax1.set_axisbelow(True)
    if color_variable_name=='Wind direction 2m (°)':
        sc = ax1.scatter(u_star_law.u_star_law, dmean_15min.dmean_Q_santri4, c=color_variable.sdir02, cmap=cmap, norm=norm,
                         marker="*",
                         s=90, alpha=1, edgecolors='none', zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Wind direction 2m (°)', fontsize=17, labelpad=-44)
    elif color_variable_name=='Saltation flux (gm⁻¹s⁻¹)':
        sc = ax1.scatter(u_star_law.u_star_law, dmean_15min.dmean_Q_santri4, c=color_variable.Q_santri4_bf*1000, cmap='hot_r',
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33,vmin=0, vmax=135)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(0, 135)  # For Q between 0 and 135 and for dmean between 115-295
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Saltation flux (gm⁻¹s⁻¹)', fontsize=17, labelpad=-44)
    elif color_variable_name=='Mean diameter of saltator (µm)':
        sc = ax1.scatter(u_star_law.u_star_law, dmean_15min.dmean_Q_santri4,
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33,vmin=115, vmax=295)

    ax1.set_xscale('log')
    #ax1.set_yscale('log')
    ax1.set_ylabel('Mean diam saltation flux (μm)', fontsize=17)
    ax1.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    #ax1.set_ylim(2 * 10 ** (0), 2 * 10 ** 4)
    # ax1.set_ylim(8 * 10 ** (-4), 1 * 10 ** 4)
    ax1.set_xlim(0.1, 0.7)
    ax1.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax1.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax1.set_axisbelow(True)
    ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    fig3.tight_layout()
    fig3.set_size_inches(16, 10)
    fig3.savefig(path_folder + '/' + name2, bbox_inches='tight', dpi=600)

    fig3, ax1 = plt.subplots(nrows=1, ncols=1, sharex=False, sharey=False,
                             gridspec_kw={'hspace': 0.19})
    # We plot diffusive flux in microg/m²s versus u_star_law
    plt.rc('ytick', labelsize=15)
    plt.rc('xtick', labelsize=15)

    ax1.minorticks_on()
    ax1.set_axisbelow(True)
    if color_variable_name == 'Wind direction 2m (°)':
        sc = ax1.scatter(u_star_law.u_star_law, dmean_15min.dmean_Q_santri4, c=color_variable.sdir02, cmap=cmap,
                         norm=norm,
                         marker="*",
                         s=90, alpha=1, edgecolors='none', zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Wind direction 2m (°)', fontsize=17, labelpad=-44)
    elif color_variable_name == 'Saltation flux (gm⁻¹s⁻¹)':
        sc = ax1.scatter(u_star_law.u_star_law, dmean_15min.dmean_Q_santri4, c=color_variable.Q_santri4_bf * 1000,
                         cmap='hot_r',
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33,vmin=0, vmax=135)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(0, 135)  # For Q between 0 and 135 and for dmean between 115-295
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Saltation flux (gm⁻¹s⁻¹)', fontsize=17, labelpad=-44)
    elif color_variable_name == 'Mean diameter of saltator (µm)':
        sc = ax1.scatter(u_star_law.u_star_law, dmean_15min.dmean_Q_santri4,
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33,vmin=115, vmax=295)
    ax1.set_xscale('log')
    #ax1.set_yscale('log')
    ax1.set_ylabel('Mean diam saltation flux (μm)', fontsize=17)
    ax1.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    #ax1.set_ylim(2 * 10 ** (0), 2 * 10 ** 4)
    # ax1.set_ylim(8 * 10 ** (-4), 1 * 10 ** 4)
    ax1.set_xlim(0.1, 0.7)
    ax1.set_ylim(115,295)
    ax1.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax1.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax1.set_axisbelow(True)
    ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    fig3.tight_layout()
    fig3.set_size_inches(16, 10)
    fig3.savefig(path_folder + '/' + name2, bbox_inches='tight', dpi=600)

    fig3, ax1 = plt.subplots(nrows=1, ncols=1, sharex=False, sharey=False,
                             gridspec_kw={'hspace': 0.19})
    # We plot diffusive flux in microg/m²s versus u_star_law
    plt.rc('ytick', labelsize=15)
    plt.rc('xtick', labelsize=15)

    ax1.minorticks_on()
    ax1.set_axisbelow(True)
    if color_variable_name == 'Wind direction 2m (°)':
        sc = ax1.scatter(Q_avg15min.Q_santri4_bf*1000, F_diffusive_mass.Cn_mass, c=color_variable.sdir02, cmap=cmap,
                         norm=norm,
                         marker="*",
                         s=90, alpha=1, edgecolors='none', zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Wind direction 2m (°)', fontsize=17, labelpad=-44)
    elif color_variable_name == 'Saltation flux (gm⁻¹s⁻¹)':
        sc = ax1.scatter(Q_avg15min.Q_santri4_bf*1000, F_diffusive_mass.Cn_mass,c=u_star_law.u_star_law,cmap='hot_r',
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33,vmin=0, vmax=135)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(0,0.7)  # For Q between 0 and 135 and for dmean between 115-295
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('u$_{*}$ (ms⁻¹)', fontsize=17, labelpad=-44)
    elif color_variable_name == 'Mean diameter of saltator (µm)':
        sc = ax1.scatter(Q_avg15min.Q_santri4_bf*1000, F_diffusive_mass.Cn_mass, c=color_variable.dmean_Q_santri4,
                         cmap='hot_r',
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33,vmin=115, vmax=295)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(115, 295)  # For Q between 0 and 135 and for dmean between 115-295
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Mean diam of saltator (μm)', fontsize=17, labelpad=-44)

    ax1.set_xscale('log')
    ax1.set_yscale('log')
    #ax1.set_yscale('log')
    ax1.set_ylabel('Diffusive flux (μgm⁻²s⁻¹)', fontsize=17)
    ax1.set_xlabel('Saltation flux (gm⁻¹s⁻¹)', fontsize=17)
    ax1.set_ylim(2 * 10 ** (0), 2 * 10 ** 4)
    ax1.set_xlim(1 * 10 ** (-2), 1 * 10 ** 3)
    #ax1.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    #ax1.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax1.set_axisbelow(True)
    ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    fig3.tight_layout()
    fig3.set_size_inches(16, 10)
    fig3.savefig(path_folder + '/' + name3, bbox_inches='tight', dpi=600)

    fig3, ax1 = plt.subplots(nrows=1, ncols=1, sharex=False, sharey=False,
                             gridspec_kw={'hspace': 0.19})
    # We plot diffusive flux in microg/m²s versus u_star_law
    plt.rc('ytick', labelsize=15)
    plt.rc('xtick', labelsize=15)

    ax1.minorticks_on()
    ax1.set_axisbelow(True)
    if color_variable_name == 'Wind direction 2m (°)':
        sc = ax1.scatter(dmean_15min.dmean_Q_santri4,sandblasting_eff, c=color_variable.sdir02, cmap=cmap,
                         norm=norm,
                         marker="*",
                         s=90, alpha=1, edgecolors='none', zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Wind direction 2m (°)', fontsize=17, labelpad=-44)
    elif color_variable_name == 'Saltation flux (gm⁻¹s⁻¹)':
        sc = ax1.scatter(dmean_15min.dmean_Q_santri4,sandblasting_eff,c=color_variable.Q_santri4_bf*1000,cmap='hot_r',
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33,vmin=0, vmax=135)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(0,135)  # For Q between 0 and 135 and for dmean between 115-295
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Saltation flux (gm⁻¹s⁻¹)', fontsize=17, labelpad=-44)
    elif color_variable_name == 'Mean diameter of saltator (µm)':
        sc = ax1.scatter(dmean_15min.dmean_Q_santri4,sandblasting_eff, c=u_star_law.u_star_law,
                         cmap='hot_r',
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33,vmin=115, vmax=295)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(0,0.7)  # For Q between 0 and 135 and for dmean between 115-295
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('u$_{*}$ (ms⁻¹)', fontsize=17, labelpad=-44)

    ax1.set_yscale('log')
    #ax1.set_yscale('log')
    ax1.set_ylim(10 ** (-6), 5 * 10 ** (-3))
    ax1.set_ylabel('F/Q (m⁻¹)', fontsize=17)
    ax1.set_xlabel('Mean diameter of saltator (µm)', fontsize=17)
    ax1.set_xlim(115,295)
    #ax1.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    #ax1.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax1.set_axisbelow(True)
    ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    fig3.tight_layout()
    fig3.set_size_inches(16, 10)
    fig3.savefig(path_folder + '/' + name4, bbox_inches='tight', dpi=600)

    fig3, ax1 = plt.subplots(nrows=1, ncols=1, sharex=False, sharey=False,
                             gridspec_kw={'hspace': 0.19})
    # We plot diffusive flux in microg/m²s versus u_star_law
    plt.rc('ytick', labelsize=15)
    plt.rc('xtick', labelsize=15)

    ax1.minorticks_on()
    ax1.set_axisbelow(True)
    if color_variable_name == 'Wind direction 2m (°)':
        sc = ax1.scatter(dmean_15min.dmean_Q_santri4,Q_avg15min.Q_santri4_bf*1000, c=color_variable.sdir02, cmap=cmap,
                         norm=norm,
                         marker="*",
                         s=90, alpha=1, edgecolors='none', zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Wind direction 2m (°)', fontsize=17, labelpad=-44)
    elif color_variable_name == 'Saltation flux (gm⁻¹s⁻¹)':
        sc = ax1.scatter(dmean_15min.dmean_Q_santri4,Q_avg15min.Q_santri4_bf*1000,
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33,vmin=0, vmax=135)
    elif color_variable_name == 'Mean diameter of saltator (µm)':
        sc = ax1.scatter(dmean_15min.dmean_Q_santri4,Q_avg15min.Q_santri4_bf*1000, c=u_star_law.u_star_law,
                         cmap='hot_r',
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33,vmin=115, vmax=295)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(0,0.7)  # For Q between 0 and 135 and for dmean between 115-295
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('u$_{*}$ (ms⁻¹)', fontsize=17, labelpad=-44)

    ax1.set_yscale('log')
    #ax1.set_yscale('log')
    ax1.set_ylim(10 ** (-2), 1 * 10 ** (3))
    ax1.set_ylabel('Saltation flux (gm⁻¹s⁻¹)', fontsize=17)
    ax1.set_xlabel('Mean diameter of saltator (µm)', fontsize=17)
    ax1.set_xlim(115,295)
    #ax1.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    #ax1.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax1.set_axisbelow(True)
    ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    fig3.tight_layout()
    fig3.set_size_inches(18, 12)
    fig3.savefig(path_folder + '/' + name5, bbox_inches='tight', dpi=600)

    fig3, ax1 = plt.subplots(nrows=1, ncols=1, sharex=False, sharey=False,
                             gridspec_kw={'hspace': 0.19})
    # We plot diffusive flux in microg/m²s versus u_star_law
    plt.rc('ytick', labelsize=15)
    plt.rc('xtick', labelsize=15)

    ax1.minorticks_on()
    ax1.set_axisbelow(True)
    if color_variable_name == 'Wind direction 2m (°)':
        sc = ax1.scatter(dmean_15min.dmean_Q_santri4,F_diffusive_mass.Cn_mass, c=color_variable.sdir02, cmap=cmap,
                         norm=norm,
                         marker="*",
                         s=90, alpha=1, edgecolors='none', zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Wind direction 2m (°)', fontsize=17, labelpad=-44)
    elif color_variable_name == 'Saltation flux (gm⁻¹s⁻¹)':
        sc = ax1.scatter(dmean_15min.dmean_Q_santri4,F_diffusive_mass.Cn_mass,c=color_variable.Q_santri4_bf*1000,
                         cmap='hot_r',
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33,vmin=0, vmax=135)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(0,135)  # For Q between 0 and 135 and for dmean between 115-295
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Saltation flux (gm⁻¹s⁻¹)', fontsize=17, labelpad=-44)
    elif color_variable_name == 'Mean diameter of saltator (µm)':
        sc = ax1.scatter(dmean_15min.dmean_Q_santri4,F_diffusive_mass.Cn_mass, c=u_star_law.u_star_law,
                         cmap='hot_r',
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(0,0.7)  # For Q between 0 and 135 and for dmean between 115-295
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('u$_{*}$ (ms⁻¹)', fontsize=17, labelpad=-44)

    ax1.set_yscale('log')
    #ax1.set_yscale('log')
    ax1.set_ylabel('Diffusive flux (μgm⁻²s⁻¹)', fontsize=17)
    ax1.set_ylim(2 * 10 ** (0), 2 * 10 ** 4)
    ax1.set_xlabel('Mean diameter of saltator (µm)', fontsize=17)
    ax1.set_xlim(115,295)
    #ax1.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    #ax1.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax1.set_axisbelow(True)
    ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    fig3.tight_layout()
    fig3.set_size_inches(16, 10)
    fig3.savefig(path_folder + '/' + name6, bbox_inches='tight', dpi=600)



def plot_PSD_per_day(m,u_star_law,psd_dataframe_lower_wd_u_star_avg_dlog,
                                                                        psd_dataframe_lower_wd_u_star_avg_dlog_mass,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlog,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlog_mass,
                                                                        psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
                                                                        psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass,
                                                                        nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd,
                                                                        nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_mass,
                                                                        diameters,
                                                                        path_folder, type_plot,name):
    # type_plot can be '15min': we plot all the 15min PSDs or
    # 'event': we plot the mean of PSD per u* interval
    # 'u_star': we plot the mean PSD of each event for a specific u* interval
    # m refers to the day of dust event or the interval of u*

    mean_log_diam = np.sqrt(diameters.diam_min * diameters.diam_max)
    # mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
    #            np.log(diameters.diam_max) - np.log(diameters.diam_min))
    # lab='dN/dlogd (# m⁻³)' or 'Norm. dN/dlogd' or 'dM/dlogd (μgm⁻³)' or 'Norm. dM/dlogd'
    # in this case psd_dataframe_lower_wd_u_star_avg_dlogd represents the PSDs from direct entrainment
    # psd_dataframe_lower_wd_u_star_avg_dlogd_4 represents the PSDs from mixture of saltation and direct entrainment
    # psd_dataframe_lower_wd_u_star_avg_dlogd_6 represents the PSDs from ONLY saltation

    psd_dataframe_lower_wd_u_star_avg_dlogd = copy.deepcopy(psd_dataframe_lower_wd_u_star_avg_dlog)
    se_psd_dataframe_lower_wd_u_star_avg_dlogd = copy.deepcopy(se_psd_dataframe_lower_wd_u_star_avg_dlog)
    psd_dataframe_lower_wd_u_star_avg_dlogd_mass = copy.deepcopy(psd_dataframe_lower_wd_u_star_avg_dlog_mass)
    se_psd_dataframe_lower_wd_u_star_avg_dlogd_mass = copy.deepcopy(se_psd_dataframe_lower_wd_u_star_avg_dlog_mass)

    psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim = copy.deepcopy(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim)
    se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim = copy.deepcopy(se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim)
    psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass = copy.deepcopy(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass)
    se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass = copy.deepcopy(se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass)

    # if lab_var_top == 'dN/dlogd (# m⁻²s⁻¹)' or lab_var_top == 'dM/dlogd (μgm⁻²s⁻¹)':

    psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[:, 0:1] = np.nan
    psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[:, 0:1] = np.nan
    #se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[:, 0:1] = np.nan
    psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[:, 14:] = np.nan
    psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[:, 14:] = np.nan
    #se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[:, 14:] = np.nan

    psd_dataframe_lower_wd_u_star_avg_dlogd_mass.iloc[:, 0:1] = np.nan
    psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[:, 0:1] = np.nan
    #se_psd_dataframe_lower_wd_u_star_avg_dlogd_mass.iloc[:, 0:1] = np.nan
    psd_dataframe_lower_wd_u_star_avg_dlogd_mass.iloc[:, 14:] = np.nan
    psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[:, 14:] = np.nan
    #se_psd_dataframe_lower_wd_u_star_avg_dlogd_mass.iloc[:, 14:] = np.nan

    dust_events_start = ['2021-08-12 16:45:00', '2021-08-14 13:00:00', '2021-08-15 17:00:00', '2021-08-24 09:30:00',
                         '2021-08-29 16:15:00', '2021-08-30 10:30:00', '2021-08-31 09:45:00', '2021-09-01 08:30:00',
                         '2021-09-03 10:45:00']
    dust_events_end = ['2021-08-12 18:15:00', '2021-08-14 18:00:00', '2021-08-15 19:45:00', '2021-08-24 12:00:00',
                       '2021-08-29 17:45:00', '2021-08-30 19:15:00', '2021-08-31 18:30:00', '2021-09-01 19:45:00',
                       '2021-09-03 19:30:00']

    # Define the function to get the color based on the u_star value
    def get_color(u_star_value):
        if 0 <= u_star_value < 0.15:
            return 'lightgrey'
        elif 0.15 <= u_star_value < 0.2:
            return 'indigo'
        elif 0.2 <= u_star_value < 0.25:
            return 'blue'
        elif 0.25 <= u_star_value < 0.3:
            return 'cyan'
        elif 0.3 <= u_star_value < 0.4:
            return 'lightseagreen'
        elif 0.4 <= u_star_value < 0.5:
            return 'gold'
        elif 0.5 <= u_star_value < 0.6:
            return 'darkorange'
        elif 0.6 <= u_star_value < 0.7:
            return 'red'
        elif 0.7 <= u_star_value <= 0.8:
            return 'brown'
        else:
            return 'black'  # default color if u_star is out of the expected range

    colors_lab = ['lightgrey','indigo','blue','cyan', 'lightseagreen', 'gold', 'darkorange','red','brown','black']
    labels_u_star_intervals= ['(0, 0.15]', '(0.15, 0.2]', '(0.2, 0.25]', '(0.25, 0.3]','(0.3, 0.4]','(0.4, 0.5]','(0.5, 0.6]','(0.6, 0.7]','(0.7, 0.8]']
    lines_sty=['dashdot', 'dashed', 'solid', 'dotted', 'dashdot', 'dashed', 'solid', 'dotted', (0, (1, 0.4))]
    colors_event=['blue', 'blue', 'blue', 'blue', 'darkorange', 'darkorange', 'darkorange', 'darkorange', 'darkorange', 'darkorange']

    y_top0_nb = 0.44
    # y_bottom0 = 0.30
    y_bottom0_nb = 0.322
    x_left0_nb = 0.329
    x_right0_nb = 0.461
    x_left1_nb = 0.767
    x_right1_nb = 0.899
    ymax_top_nb = 1 * 10 ** 8
    ymin_top_nb = 1 * 10 ** 2

    y_top0_mass = 0.44
    y_bottom0_mass = 0.24
    x_left0_mass = 0.18
    x_right0_mass = 0.340
    x_left1_mass = 0.619
    x_right1_mass = 0.769
    ymin_top_mass = 1 * 10 ** (-4)
    ymax_top_mass = 1 * 10 ** (5)

    ymin_bottom_nb_norm = 1 * 10 ** (-5)
    ymax_bottom_nb_norm = 0.9
    ymin_bottom_mass_norm = 1 * 10 ** (-5)
    ymax_bottom_mass_norm = 1.7

    gs_top = plt.GridSpec(3, 2, hspace=0.06, wspace=0.3, height_ratios=[1.3, 0.3, 1.3])
    fig = plt.figure()
    all_axes = []
    for i in range(0, 3):
        if i == 1:
            continue
        else:
            axe0 = fig.add_subplot(gs_top[i, 0])
            axe1 = fig.add_subplot(gs_top[i, 1])

        all_axes = all_axes + [axe0] + [axe1]

    gs_extra1 = plt.GridSpec(1, 1, top=y_top0_nb, bottom=y_bottom0_nb, left=x_left0_nb, right=x_right0_nb)
    gs_extra2 = plt.GridSpec(1, 1, top=y_top0_mass, bottom=y_bottom0_mass, left=x_left1_mass, right=x_right1_mass)

    extra_axes = []
    extra1 = fig.add_subplot(gs_extra1[0, 0])
    extra2 = fig.add_subplot(gs_extra2[0, 0])

    extra_axes = [extra1, extra2]

    # Top subplots
    ax1 = all_axes[0]  # left panel PSD in number
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd.shape[0]):
        if type_plot=='15min':
            # Get the color based on u_star value
            u_star_value = u_star_law.u_star_law[j]
            line_color = get_color(u_star_value)
            line_sty='solid'
        elif type_plot=='event':
            line_color=colors_lab[j]
            line_sty = 'solid'
        else:
            line_color = colors_event[j]
            line_sty = lines_sty[j]
        ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :],
                 markersize=17, color=line_color, label='data',linestyle=line_sty,lw=2,markeredgecolor='black',zorder=3)
        ax1.scatter(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :],marker='s',s=1,
                 color=line_color,
                 zorder=3)

        if type_plot == '15min':
            if j <13:
                ax1.text(diameters.diam_mean.iloc[1+j],
                         psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 1+j],
                         str(psd_dataframe_lower_wd_u_star_avg_dlogd.index[j].strftime('%H:%M') + 'h'),
                         fontsize=10, color=line_color)
            else:
                ax1.text(diameters.diam_mean.iloc[13],
                         psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 13],
                         str(psd_dataframe_lower_wd_u_star_avg_dlogd.index[j].strftime('%H:%M') + 'h'),
                         fontsize=10, color=line_color)
        else:
             ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :],
                              psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :] +
                              se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :], alpha=0.3,
                              facecolor=line_color)
             ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :],
                              psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :] -
                              se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :],
                              where=((psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :] -
                                      se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :]) > 0), alpha=0.3,
                              facecolor=line_color)

    if type_plot == '15min':
        handles, labels = ax1.get_legend_handles_labels()
        labs_int_reg = []
        for s, ind in enumerate(labels_u_star_intervals):
            labs_int_reg.append('u$_{*}$(ms⁻¹)∈' + labels_u_star_intervals[s])
        l1 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='lightgrey', lw=4)
        l2 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='indigo', lw=4)
        l3 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='blue', lw=4)
        l4 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='cyan', lw=4)
        l5 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='lightseagreen', lw=4)
        l6 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='gold', lw=4)
        l7 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='darkorange', lw=4)
        l8 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='red', lw=4)
        l9 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='brown', lw=4)

        leg = ax1.legend([l1, l2, l3, l4, l5, l6, l7, l8, l9], labs_int_reg, loc='lower left',
                         bbox_to_anchor=(-0.03, -0.33), ncol=5, fontsize=12,
                         columnspacing=0.4, handlelength=2, frameon=False)
    elif type_plot == 'event':
        handles, labels = ax1.get_legend_handles_labels()
        labs_int = []
        for s, ind in enumerate(labels_u_star_intervals):
            labs_int.append(labels_u_star_intervals[s] + ',' + str(int(
                nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[s, 0])))
        labs_int_reg = labs_int
        leg = ax1.legend(handles, labs_int_reg, title='u$_{*}$ (ms⁻¹), Nb. samples', loc='lower left',
                         bbox_to_anchor=(-0.01, -0.341), ncol=5, fontsize=12,
                         columnspacing=5, handlelength=2,labelspacing=0.4, frameon=False)
        leg.get_title().set_fontsize('14')  # legend 'Title' fontsize
    else:
        handles, labels = ax1.get_legend_handles_labels()
        labs_int_reg = []
        for s, ind in enumerate(dust_events_start):
            labs_int_reg.append(ind[8:10]+'/'+ ind[5:7] + ', '+ str(int(
                nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[s, 0])))
        leg = ax1.legend(handles, labs_int_reg, title='Day, Nb. samples', loc='lower left',
                         bbox_to_anchor=(-0.01, -0.341), ncol=5, fontsize=12,title_fontsize=14,
                         columnspacing=2.5, handlelength=6,handletextpad=0.5, labelspacing=0.4, frameon=False)
    leg_lines = leg.get_lines()
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)

    # if title=='Diffusive flux':
    # ax1.axvline(x=diameters.diam_mean[2], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
    ax1.set_ylim(ymin_top_nb, ymax_top_nb)
    ax1.set_ylabel('d$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)', fontsize=25)

    ax2 = all_axes[1]  # right panel PSD in mass
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_mass.shape[0]):
        if type_plot=='15min':
            # Get the color based on u_star value
            u_star_value = u_star_law.u_star_law[j]
            line_color = get_color(u_star_value)
            line_sty='solid'
        elif type_plot=='event':
            line_color=colors_lab[j]
            line_sty = 'solid'
        else:
            line_color = colors_event[j]
            line_sty = lines_sty[j]

        ax2.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_mass.iloc[j, :],
                 markersize=17, color=line_color, label='data',linestyle=line_sty,lw=2,markeredgecolor='black',zorder=3)
        ax2.scatter(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_mass.iloc[j, :],
                    marker='s', s=1,
                    color=line_color,
                    zorder=3)
        if type_plot == '15min':
            if j <13:
                ax2.text(diameters.diam_mean.iloc[1+j],
                             psd_dataframe_lower_wd_u_star_avg_dlogd_mass.iloc[j, 1+j],
                             str(psd_dataframe_lower_wd_u_star_avg_dlogd_mass.index[j].strftime('%H:%M') + 'h'),
                             fontsize=10, color=line_color)
            else:  # si j es impar
                ax2.text(diameters.diam_mean.iloc[13],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_mass.iloc[j, 13],
                         str(psd_dataframe_lower_wd_u_star_avg_dlogd_mass.index[j].strftime('%H:%M') + 'h'),
                         fontsize=10, color=line_color)
        else:
             ax2.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_mass.iloc[j, :],
                              psd_dataframe_lower_wd_u_star_avg_dlogd_mass.iloc[j, :] +
                              se_psd_dataframe_lower_wd_u_star_avg_dlogd_mass.iloc[j, :], alpha=0.3,
                              facecolor=line_color)
             ax2.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_mass.iloc[j, :],
                              psd_dataframe_lower_wd_u_star_avg_dlogd_mass.iloc[j, :] -
                              se_psd_dataframe_lower_wd_u_star_avg_dlogd_mass.iloc[j, :],
                              where=((psd_dataframe_lower_wd_u_star_avg_dlogd_mass.iloc[j, :] -
                                      se_psd_dataframe_lower_wd_u_star_avg_dlogd_mass.iloc[j, :]) > 0), alpha=0.3,
                              facecolor=line_color)
    # if title=='Diffusive flux':
    # ax2.axvline(x=diameters_smps.diam_mean[2], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
    # ax2.axvline(x=diameters_smps.diam_mean[13], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
    ax2.set_ylim(ymin_top_mass, ymax_top_mass)
    ax2.set_ylabel('d$\mathregular{F_m}$/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)', fontsize=25)

   # Bottom subplots
    ax3 = all_axes[2]  # left panel PSD in number
    ax5 = extra_axes[0]
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.shape[0]):
        if type_plot=='15min':
            # Get the color based on u_star value
            u_star_value = u_star_law.u_star_law[j]
            line_color = get_color(u_star_value)
            line_sty='solid'
        elif type_plot=='event':
            line_color=colors_lab[j]
            line_sty = 'solid'
        else:
            line_color = colors_event[j]
            line_sty = lines_sty[j]

        ax3.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
                 markersize=17, color=line_color, label='data', linestyle=line_sty, lw=2,markeredgecolor='black',zorder=3)
        ax3.scatter(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],marker='s',s=1,
                 color=line_color,
                 zorder=3)
        ax5.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
                 markersize=17, color=line_color, label='data', linestyle=line_sty, lw=2,markeredgecolor='black',zorder=3)
        ax5.scatter(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],marker='s',s=1,
                 color=line_color,
                 zorder=3)
        if type_plot == 'event':
            ax3.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
                             psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :] +
                             se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :], alpha=0.3,
                             facecolor=line_color)
            ax3.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
                             psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :] -
                             se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
                             where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :] -
                                     se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :]) > 0), alpha=0.3,
                             facecolor=line_color)
            ax5.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
                             psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :] +
                             se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :], alpha=0.3,
                             facecolor=line_color)
            ax5.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
                             psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :] -
                             se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
                             where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :] -
                                     se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :]) > 0), alpha=0.3,
                             facecolor=line_color)
    ax3.axvline(x=diameters.diam_mean[1], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
    ax3.axvline(x=diameters.diam_mean[11], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
    ax3.set_ylim(ymin_bottom_nb_norm, ymax_bottom_nb_norm)
    ax5.set_ylim(ymin_bottom_nb_norm, ymax_bottom_nb_norm)
    ax3.set_ylabel('Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$', fontsize=25)

    ax4 = all_axes[3]  # right panel PSD in mass
    ax6 = extra_axes[1] #extra subplot
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.shape[0]):
        if type_plot=='15min':
            # Get the color based on u_star value
            u_star_value = u_star_law.u_star_law[j]
            line_color = get_color(u_star_value)
            line_sty='solid'
        elif type_plot=='event':
            line_color=colors_lab[j]
            line_sty = 'solid'
        else:
            line_color = colors_event[j]
            line_sty = lines_sty[j]

        ax4.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :],
                 markersize=17, color=line_color, label='data', linestyle=line_sty, lw=2,markeredgecolor='black',zorder=3)
        ax4.scatter(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :],marker='s',s=1,
                 color=line_color,
                 zorder=3)
        ax6.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :],
                 markersize=17, color=line_color, label='data', linestyle=line_sty, lw=2,markeredgecolor='black',zorder=3)
        ax6.scatter(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :],marker='s',s=1,
                 color=line_color,
                 zorder=3)
        if type_plot == 'event':
            ax4.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :],
                             psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :] +
                             se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :], alpha=0.3,
                             facecolor=line_color)
            ax4.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :],
                             psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :] -
                             se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :],
                             where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :] -
                                     se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :]) > 0), alpha=0.3,
                             facecolor=line_color)
            ax6.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :],
                             psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :] +
                             se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :], alpha=0.3,
                             facecolor=line_color)
            ax6.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :],
                             psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :] -
                             se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :],
                             where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :] -
                                     se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :]) > 0), alpha=0.3,
                             facecolor=line_color)

    ax4.axvline(x=diameters.diam_mean[1], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
    ax4.axvline(x=diameters.diam_mean[11], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
    ax4.set_ylim(ymin_bottom_mass_norm, ymax_bottom_mass_norm)
    ax6.set_ylim(ymin_bottom_mass_norm, ymax_bottom_mass_norm)
    ax4.set_ylabel('Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$', fontsize=25)

    for s, ax in enumerate(all_axes):
        if s < 2:
            ax.set_xscale('log')
            ax.set_yscale('log')
        else:
            ax.set_xscale('log')
            ax.yaxis.set_minor_locator(AutoMinorLocator())
        ax.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=25)
        ax.set_xlim(0.18, 43)  # (0.01,43)
        plt.rc('ytick', labelsize=21)
        plt.rc('xtick', labelsize=21)
        ax.grid(b=True, which='major', color='k', linestyle='-')
        ax.grid(b=True, which='minor', color='grey', linestyle='--')

    for s, ax10 in enumerate(extra_axes):
        ax10.set_xlim(0.18, 43)  # (0.01,43)
        plt.rc('ytick', labelsize=21)
        plt.rc('xtick', labelsize=21)
        ax10.set_xscale('log')
        ax10.set_yscale('log')
        y_minor = mticker.LogLocator(base=10.0, subs=np.arange(1.0, 10.0) * 0.1, numticks=10)
        ax10.yaxis.set_minor_locator(y_minor)
        ax10.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax10.xaxis.set_minor_locator(y_minor)
        ax10.xaxis.set_minor_formatter(mticker.NullFormatter())
        log_locator_major = mticker.LogLocator(base=10.0, numticks=2)
        ax10.yaxis.set_major_locator(log_locator_major)
        # Set major locator for x-axis with base 10
        ax10.xaxis.set_major_locator(mticker.LogLocator(base=10.0))
        ax10.grid(b=True, which='major', color='k', linestyle='-')
        ax10.grid(b=True, which='minor', color='grey', linestyle='--')
        ax10.axvline(x=diameters.diam_mean[1], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        ax10.axvline(x=diameters.diam_mean[11], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        # ax1.title.set_text(titles_subplots[i])

    fig.text(0.074, 0.90, '(a)', fontsize=26)
    fig.text(0.515, 0.89, '(b)', fontsize=26)
    fig.text(0.074, 0.427, '(c)', fontsize=26)
    fig.text(0.515, 0.427, '(d)', fontsize=26)
    if type_plot=='15min' or type_plot=='event':
        fig.suptitle('Diffusive flux 2021'+str(dust_events_start[m][5:7])+str(dust_events_start[m][8:10])+'_'+str(dust_events_start[m][11:13])+str(dust_events_start[m][14:16])+'_'+str(dust_events_end[m][11:13])+str(dust_events_end[m][14:16]+'h'), fontsize=29, y=0.95)
    else:
        fig.suptitle('u$_{*}$(ms⁻¹)∈' + labels_u_star_intervals[m], fontsize=29, y=0.95)
    fig.tight_layout()
    fig.set_size_inches(14, 13)
    if type_plot=='u_star':
        fig.savefig(path_folder + name +'_'+ labels_u_star_intervals[m]+'.png', bbox_inches='tight', dpi=200)
    else:
        fig.savefig(path_folder + name, bbox_inches='tight', dpi=200)


def mean_diff_flux_per_u_star(dlogd, F_diffusive_n, F_diffusive_mas,u_star_law, lower_limit_PSD_bin,upper_limit_PSD_bin,
                   ):
    #This function allows to calculate the mean PSD of lower and upper fidas and diffusive flux for different intervals of friction velocity
    # AND for two different wind direction sectors
    #originally I created different ranges of u* for iceland and morocco but now they are the same. This can be modified
    # if norm_as_fidas=True we select only the PSD in which all the bins from 0.421 microns until bin 13: 20.53-27.38 are positive
    # also, for normalization we normalize first each PSD and then we calculate the mean
    u_star_la = copy.deepcopy(u_star_law)

    # We create intervals of friction velocity
    u_star_la['intervals'] = pd.cut(u_star_la.u_star_law,
                                    bins=[0,0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]).astype(str)

    def timestamps_friction_vel_intervals(u_star_law):
        index_0_001 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.0, 0.15]')[0], 0].index
        index_0_005 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.15, 0.2]')[0], 0].index
        index_005_01 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.2, 0.25]')[0], 0].index
        index_01_015 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.25, 0.3]')[0], 0].index
        index_015_02 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.3, 0.4]')[0], 0].index
        index_020_025 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.4, 0.5]')[0], 0].index
        index_025_030 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.5, 0.6]')[0], 0].index
        index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.6, 0.7]')[0], 0].index
        index_035_043 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.7, 0.8]')[0], 0].index

        # We join in a list of list all the timesteps
        indexes_timestamps = []
        indexes_timestamps.append([index_0_001])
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

    # DIFFUSIVE FLUX
    # We merge all the wind directions and separate per friction velocity
    F_diffusive_nb_u_star, F_diffusive_mass_u_star = psd_classified_per_interval_ustar(F_diffusive_nb, F_diffusive_mass,
                                                                                       indexes_timestamps)

    # Mean PSD per u_star normalizing first each timestamp
    F_diffusive_nb_u_star_avg_dlogd, F_diffusive_nb_u_star_avg_dlogd_norm, F_diffusive_nb_u_star_avg_dlogd_norm_lim, se_F_diffusive_nb_u_star_avg_dlogd, se_F_diffusive_nb_u_star_avg_dlogd_norm, se_F_diffusive_nb_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_nb_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
        F_diffusive_nb_u_star, dlogd, lower_limit_PSD_bin,upper_limit_PSD_bin, indexes_timestamps,
        upper_limit_PSD=True)

    F_diffusive_mass_u_star_avg_dlogd, F_diffusive_mass_u_star_avg_dlogd_norm, F_diffusive_mass_u_star_avg_dlogd_norm_lim, se_F_diffusive_mass_u_star_avg_dlogd, se_F_diffusive_mass_u_star_avg_dlogd_norm, se_F_diffusive_mass_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_mass_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
        F_diffusive_mass_u_star, dlogd, lower_limit_PSD_bin,upper_limit_PSD_bin, indexes_timestamps,
        upper_limit_PSD=True)

    return u_star_la,F_diffusive_nb_u_star_avg_dlogd,F_diffusive_mass_u_star_avg_dlogd, F_diffusive_nb_u_star_avg_dlogd_norm_lim,F_diffusive_mass_u_star_avg_dlogd_norm_lim,se_F_diffusive_nb_u_star_avg_dlogd,se_F_diffusive_mass_u_star_avg_dlogd,se_F_diffusive_nb_u_star_avg_dlogd_norm_lim,se_F_diffusive_mass_u_star_avg_dlogd_norm_lim,nb_samples_F_diffusive_nb_u_star_avg_dlogd,nb_samples_F_diffusive_mass_u_star_avg_dlogd

#List of events, each event contains different u* intervals
F_diffusive_nb_u_star_avg_dlogd_per_event = list(range(len(dust_events_start)))
F_diffusive_mass_u_star_avg_dlogd_per_event = list(range(len(dust_events_start)))
se_F_diffusive_nb_u_star_avg_dlogd_per_event = list(range(len(dust_events_start)))
se_F_diffusive_mass_u_star_avg_dlogd_per_event = list(range(len(dust_events_start)))
F_diffusive_nb_u_star_avg_dlogd_norm_lim_per_event= list(range(len(dust_events_start)))
F_diffusive_mass_u_star_avg_dlogd_norm_lim_per_event= list(range(len(dust_events_start)))
se_F_diffusive_nb_u_star_avg_dlogd_norm_lim_per_event= list(range(len(dust_events_start)))
se_F_diffusive_mass_u_star_avg_dlogd_norm_lim_per_event= list(range(len(dust_events_start)))
nb_samples_F_diffusive_nb_u_star_avg_dlogd_per_event= list(range(len(dust_events_start)))
nb_samples_F_diffusive_mass_u_star_avg_dlogd_per_event= list(range(len(dust_events_start)))

#List of u* intervals. Each u* interval contain values for each event
F_diffusive_nb_u_star_avg_dlogd_per_u_star_per_event = [pd.DataFrame() for _ in range(9)]
F_diffusive_mass_u_star_avg_dlogd_per_u_star_per_event = [pd.DataFrame() for _ in range(9)]
se_F_diffusive_nb_u_star_avg_dlogd_per_u_star_per_event = [pd.DataFrame() for _ in range(9)]
se_F_diffusive_mass_u_star_avg_dlogd_per_u_star_per_event = [pd.DataFrame() for _ in range(9)]
nb_samples_F_diffusive_nb_u_star_avg_dlogd_per_u_star_per_event = [pd.DataFrame() for _ in range(9)]
nb_samples_F_diffusive_mass_u_star_avg_dlogd_per_u_star_per_event = [pd.DataFrame() for _ in range(9)]

F_diffusive_nb_u_star_avg_dlogd_norm_lim_per_u_star_per_event = [pd.DataFrame() for _ in range(9)]
F_diffusive_mass_u_star_avg_dlogd_norm_lim_per_u_star_per_event = [pd.DataFrame() for _ in range(9)]
se_F_diffusive_nb_u_star_avg_dlogd_norm_lim_per_u_star_per_event = [pd.DataFrame() for _ in range(9)]
se_F_diffusive_mass_u_star_avg_dlogd_norm_lim_per_u_star_per_event = [pd.DataFrame() for _ in range(9)]

for i,ind in enumerate(dust_events_start):
    plot_windrose_appendix(u_star_law_iceland.loc[dust_events_start[i]:dust_events_end[i]], sdir_avg15min_iceland.loc[dust_events_start[i]:dust_events_end[i]], [0,0.15,0.2,0.25,0.3,0.4,0.5,0.6,0.7], 'u_star_law',
                       'sdir02', 'Wind direction 2 m \n'+str(dust_events_start[i])+'-'+str(dust_events_end[i][11:]), 'Friction velocity (ms⁻¹)', path_folder,
                       'wind_rose_friction_vel_2021'+str(dust_events_start[i][5:7])+str(dust_events_start[i][8:10])+'_'+str(dust_events_start[i][11:13])+str(dust_events_start[i][14:16])+'_'+str(dust_events_end[i][11:13])+str(dust_events_end[i][14:16])+'.png')

    plot_time_series_F_Q(z0_law_iceland.loc[dust_events_start[i]:dust_events_end[i]],u_star_law_iceland.loc[dust_events_start[i]:dust_events_end[i]],wspd_avg15min.loc[dust_events_start[i]:dust_events_end[i]],sdir_avg15min_iceland.loc[dust_events_start[i]:dust_events_end[i]],smch1_avg15min.loc[dust_events_start[i]:dust_events_end[i]],smch2_avg15min.loc[dust_events_start[i]:dust_events_end[i]],smcv_avg15min.loc[dust_events_start[i]:dust_events_end[i]],dmean_15min.loc[dust_events_start[i]:dust_events_end[i]],diameters_aggreg_iceland,F_diffusive_nb_aggregate_iceland.loc[dust_events_start[i]:dust_events_end[i]],F_diffusive_mass_aggregate_iceland.loc[dust_events_start[i]:dust_events_end[i]],Q_avg15min.loc[dust_events_start[i]:dust_events_end[i]], '15min_avg',3,True, False, path_folder,'fig_time_series_2021'+str(dust_events_start[i][5:7])+str(dust_events_start[i][8:10])+'_'+str(dust_events_start[i][11:13])+str(dust_events_start[i][14:16])+'_'+str(dust_events_end[i][11:13])+str(dust_events_end[i][14:16])+'.png')

    figfluxes_vs_u_star_iceland(u_star_law_iceland.loc[dust_events_start[i]:dust_events_end[i]],'Saltation flux (gm⁻¹s⁻¹)', Q_avg15min.loc[dust_events_start[i]:dust_events_end[i]], F_diffusive_nb_iceland.loc[dust_events_start[i]:dust_events_end[i]], F_diffusive_nb_aggregate_iceland.loc[dust_events_start[i]:dust_events_end[i]],
               F_diffusive_mass_iceland.loc[dust_events_start[i]:dust_events_end[i]], F_diffusive_mass_aggregate_iceland.loc[dust_events_start[i]:dust_events_end[i]], Q_avg15min.loc[dust_events_start[i]:dust_events_end[i]], dmean_15min.loc[dust_events_start[i]:dust_events_end[i]],
               True, True, '',
               'figfluxes_against_u_star065to19_iceland_by_Q_for_Q_above20_2021'+str(dust_events_start[i][5:7])+str(dust_events_start[i][8:10])+'_'+str(dust_events_start[i][11:13])+str(dust_events_start[i][14:16])+'_'+str(dust_events_end[i][11:13])+str(dust_events_end[i][14:16])+'.png', 'dmean_against_u_star_iceland_by_Q_2021'+str(dust_events_start[i][5:7])+str(dust_events_start[i][8:10])+'_'+str(dust_events_start[i][11:13])+str(dust_events_start[i][14:16])+'_'+str(dust_events_end[i][11:13])+str(dust_events_end[i][14:16])+'.png','F_against_Q_iceland_per_u_star_2021'+str(dust_events_start[i][5:7])+str(dust_events_start[i][8:10])+'_'+str(dust_events_start[i][11:13])+str(dust_events_start[i][14:16])+'_'+str(dust_events_end[i][11:13])+str(dust_events_end[i][14:16])+'.png',
                            'sandblasting_against_mean_diam_salt_iceland_by_Q_2021'+str(dust_events_start[i][5:7])+str(dust_events_start[i][8:10])+'_'+str(dust_events_start[i][11:13])+str(dust_events_start[i][14:16])+'_'+str(dust_events_end[i][11:13])+str(dust_events_end[i][14:16])+'.png',
                            'Q_against_mean_diam_salt_iceland_2021'+str(dust_events_start[i][5:7])+str(dust_events_start[i][8:10])+'_'+str(dust_events_start[i][11:13])+str(dust_events_start[i][14:16])+'_'+str(dust_events_end[i][11:13])+str(dust_events_end[i][14:16])+'.png', 'F_against_mean_diam_salt_iceland_by_Q_2021'+str(dust_events_start[i][5:7])+str(dust_events_start[i][8:10])+'_'+str(dust_events_start[i][11:13])+str(dust_events_start[i][14:16])+'_'+str(dust_events_end[i][11:13])+str(dust_events_end[i][14:16])+'.png',
               path_folder)

    #PSDs for each dust event (15min time resolution)
    F_diffusive_nb_dlogd, F_diffusive_nb_dlogd_norm, F_diffusive_nb_estandar_error_dlogd, F_diffusive_nb_estandar_error_dlogd_norm, F_diffusive_nb_nb_samples_used = PSD_mean(
        F_diffusive_nb_aggregate_iceland.loc[dust_events_start[i]:dust_events_end[i]], dlogd_iceland_integ, lower_limit_PSD_bin=1, upper_limit_PSD_bin=12,
        only_normalization=True, last_col=True, lower_limit_PSD=True, upper_limit_PSD=True)
    F_diffusive_mass_dlogd, F_diffusive_mass_dlogd_norm, F_diffusive_mass_estandar_error_dlogd, F_diffusive_mass_estandar_error_dlogd_norm, F_diffusive_mass_nb_samples_used = PSD_mean(
        F_diffusive_mass_aggregate_iceland.loc[dust_events_start[i]:dust_events_end[i]], dlogd_iceland_integ, lower_limit_PSD_bin=1, upper_limit_PSD_bin=12,
        only_normalization=True, last_col=True, lower_limit_PSD=True, upper_limit_PSD=True)


    plot_PSD_per_day(i,u_star_law_iceland.loc[dust_events_start[i]:dust_events_end[i]],F_diffusive_nb_dlogd,
                                                               F_diffusive_mass_dlogd,
                                                               F_diffusive_nb_estandar_error_dlogd,
                                                               F_diffusive_mass_estandar_error_dlogd,
                                                               F_diffusive_nb_dlogd_norm,
                                                               F_diffusive_mass_dlogd_norm,
                                                               F_diffusive_nb_estandar_error_dlogd_norm,
                                                               F_diffusive_mass_estandar_error_dlogd_norm,
                                                               F_diffusive_nb_nb_samples_used,
                                                               F_diffusive_mass_nb_samples_used,
                                                               diameters_aggreg_iceland,
                                                               path_folder,'15min',
                                                               'fig_PSDs__2021'+str(dust_events_start[i][5:7])+str(dust_events_start[i][8:10])+'_'+str(dust_events_start[i][11:13])+str(dust_events_start[i][14:16])+'_'+str(dust_events_end[i][11:13])+str(dust_events_end[i][14:16])+'.png')

    #####Mean diffusive flux PSD per event and u*
    u_star_la, F_diffusive_nb_u_star_avg_dlogd, F_diffusive_mass_u_star_avg_dlogd, F_diffusive_nb_u_star_avg_dlogd_norm_lim, F_diffusive_mass_u_star_avg_dlogd_norm_lim, se_F_diffusive_nb_u_star_avg_dlogd, se_F_diffusive_mass_u_star_avg_dlogd, se_F_diffusive_nb_u_star_avg_dlogd_norm_lim, se_F_diffusive_mass_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_nb_u_star_avg_dlogd, nb_samples_F_diffusive_mass_u_star_avg_dlogd=mean_diff_flux_per_u_star(
        dlogd_iceland_integ, F_diffusive_nb_aggregate_iceland.loc[dust_events_start[i]:dust_events_end[i]], F_diffusive_mass_aggregate_iceland.loc[dust_events_start[i]:dust_events_end[i]],u_star_law_iceland.loc[dust_events_start[i]:dust_events_end[i]], lower_limit_PSD_bin=1,upper_limit_PSD_bin=12
                   )
    plot_PSD_per_day(i,u_star_law_iceland.loc[dust_events_start[i]:dust_events_end[i]],F_diffusive_nb_u_star_avg_dlogd,
                                                               F_diffusive_mass_u_star_avg_dlogd,
                                                               se_F_diffusive_nb_u_star_avg_dlogd,
                                                               se_F_diffusive_mass_u_star_avg_dlogd,
                                                               F_diffusive_nb_u_star_avg_dlogd_norm_lim,
                                                               F_diffusive_mass_u_star_avg_dlogd_norm_lim,
                                                               se_F_diffusive_nb_u_star_avg_dlogd_norm_lim,
                                                               se_F_diffusive_mass_u_star_avg_dlogd_norm_lim,
                                                               nb_samples_F_diffusive_nb_u_star_avg_dlogd,
                                                               nb_samples_F_diffusive_mass_u_star_avg_dlogd,
                                                               diameters_aggreg_iceland,
                                                               path_folder,'event',
                                                               'fig_PSDs_mean_2021'+str(dust_events_start[i][5:7])+str(dust_events_start[i][8:10])+'_'+str(dust_events_start[i][11:13])+str(dust_events_start[i][14:16])+'_'+str(dust_events_end[i][11:13])+str(dust_events_end[i][14:16])+'.png')

    #We save all the results from each event for the different u* intervals
    F_diffusive_nb_u_star_avg_dlogd_per_event[i]=F_diffusive_nb_u_star_avg_dlogd
    se_F_diffusive_nb_u_star_avg_dlogd_per_event[i]=se_F_diffusive_nb_u_star_avg_dlogd
    F_diffusive_mass_u_star_avg_dlogd_per_event[i]=F_diffusive_mass_u_star_avg_dlogd
    se_F_diffusive_mass_u_star_avg_dlogd_per_event[i]=se_F_diffusive_mass_u_star_avg_dlogd
    nb_samples_F_diffusive_nb_u_star_avg_dlogd_per_event[i] = nb_samples_F_diffusive_nb_u_star_avg_dlogd

    F_diffusive_nb_u_star_avg_dlogd_norm_lim_per_event[i]= F_diffusive_nb_u_star_avg_dlogd_norm_lim
    se_F_diffusive_nb_u_star_avg_dlogd_norm_lim_per_event[i]=se_F_diffusive_nb_u_star_avg_dlogd_norm_lim
    F_diffusive_mass_u_star_avg_dlogd_norm_lim_per_event[i]= F_diffusive_mass_u_star_avg_dlogd_norm_lim
    se_F_diffusive_mass_u_star_avg_dlogd_norm_lim_per_event[i]= se_F_diffusive_mass_u_star_avg_dlogd_norm_lim
    nb_samples_F_diffusive_mass_u_star_avg_dlogd_per_event[i]=nb_samples_F_diffusive_mass_u_star_avg_dlogd

    #We save all the results from each u* interval
    for j in range(len(F_diffusive_nb_u_star_avg_dlogd)):
        F_diffusive_nb_u_star_avg_dlogd_per_u_star_per_event[j]=F_diffusive_nb_u_star_avg_dlogd_per_u_star_per_event[j].append(F_diffusive_nb_u_star_avg_dlogd.iloc[j,:])
        F_diffusive_nb_u_star_avg_dlogd_norm_lim_per_u_star_per_event[j] = F_diffusive_nb_u_star_avg_dlogd_norm_lim_per_u_star_per_event[j].append(F_diffusive_nb_u_star_avg_dlogd_norm_lim.iloc[j, :])
        F_diffusive_mass_u_star_avg_dlogd_per_u_star_per_event[j] = F_diffusive_mass_u_star_avg_dlogd_per_u_star_per_event[j].append(F_diffusive_mass_u_star_avg_dlogd.iloc[j, :])
        F_diffusive_mass_u_star_avg_dlogd_norm_lim_per_u_star_per_event[j] = F_diffusive_mass_u_star_avg_dlogd_norm_lim_per_u_star_per_event[j].append(F_diffusive_mass_u_star_avg_dlogd_norm_lim.iloc[j, :])

        se_F_diffusive_nb_u_star_avg_dlogd_per_u_star_per_event[j]=se_F_diffusive_nb_u_star_avg_dlogd_per_u_star_per_event[j].append(se_F_diffusive_nb_u_star_avg_dlogd.iloc[j,:])
        se_F_diffusive_nb_u_star_avg_dlogd_norm_lim_per_u_star_per_event[j] = se_F_diffusive_nb_u_star_avg_dlogd_norm_lim_per_u_star_per_event[j].append(se_F_diffusive_nb_u_star_avg_dlogd_norm_lim.iloc[j, :])
        se_F_diffusive_mass_u_star_avg_dlogd_per_u_star_per_event[j] = se_F_diffusive_mass_u_star_avg_dlogd_per_u_star_per_event[j].append(se_F_diffusive_mass_u_star_avg_dlogd.iloc[j, :])
        se_F_diffusive_mass_u_star_avg_dlogd_norm_lim_per_u_star_per_event[j] = se_F_diffusive_mass_u_star_avg_dlogd_norm_lim_per_u_star_per_event[j].append(se_F_diffusive_mass_u_star_avg_dlogd_norm_lim.iloc[j, :])

        nb_samples_F_diffusive_nb_u_star_avg_dlogd_per_u_star_per_event[j]=nb_samples_F_diffusive_nb_u_star_avg_dlogd_per_u_star_per_event[j].append(nb_samples_F_diffusive_nb_u_star_avg_dlogd.iloc[j, :])
        nb_samples_F_diffusive_mass_u_star_avg_dlogd_per_u_star_per_event[j]=nb_samples_F_diffusive_mass_u_star_avg_dlogd_per_u_star_per_event[j].append(nb_samples_F_diffusive_mass_u_star_avg_dlogd.iloc[j, :])

#We do the plots for each friction velocity interval
for i in range(9):
    plot_PSD_per_day(i,u_star_law_iceland,F_diffusive_nb_u_star_avg_dlogd_per_u_star_per_event[i],
                                                               F_diffusive_mass_u_star_avg_dlogd_per_u_star_per_event[i],
                                                               se_F_diffusive_nb_u_star_avg_dlogd_per_u_star_per_event[i],
                                                               se_F_diffusive_mass_u_star_avg_dlogd_per_u_star_per_event[i],
                                                               F_diffusive_nb_u_star_avg_dlogd_norm_lim_per_u_star_per_event[i],
                                                               F_diffusive_mass_u_star_avg_dlogd_norm_lim_per_u_star_per_event[i],
                                                               se_F_diffusive_nb_u_star_avg_dlogd_norm_lim_per_u_star_per_event[i],
                                                               se_F_diffusive_mass_u_star_avg_dlogd_norm_lim_per_u_star_per_event[i],
                                                               nb_samples_F_diffusive_nb_u_star_avg_dlogd_per_u_star_per_event[i],
                                                               nb_samples_F_diffusive_mass_u_star_avg_dlogd_per_u_star_per_event[i],
                                                               diameters_aggreg_iceland,
                                                               path_folder,'u_star',
                                                               'fig_PSDs_mean')