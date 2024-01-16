#!/usr/bin/env python
#program updated on 7th sept 2022
import pandas as pd
import numpy as np
import datetime
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
from Open_netcdf_files import open_psd_netcdf,open_saltation_netcdf,open_psd_level2_netcdf, open_friction_vel_netcdf, open_datalogger_netcdf, open_any_netcdf
from collections import OrderedDict
from calculations_PSD import flux_uncert_wd_u_star_avg_with_norm,flux_uncert_wd_u_star_avg_norm,flux_uncert_wd_u_star_avg2,flux_total_uncert_wd_u_star_avg,flux_uncert_syst_wd_u_star_avg,flux_uncert_wd_u_star_avg,variable_classified_per_interval_ustar,dM_dlogd_kok2011,dN_dlogd_kok2011,flux_u_star_or_zeta_avg,psd_classified_per_interval_ustar,psd_u_star_or_zeta_avg,variable_classified_per_wd_per_interval_ustar,flux_wd_u_star_or_zeta_avg,psd_per_wind_direction_per_u_star_or_zeta,psd_wd_u_star_or_zeta_avg,psd_classified_per_wd,PSD_in_mass, PSD_mean,PSD_median,PSD_P10,PSD_P90, PSD_in_volume,vol_weighted_diameter,nb_weighted_diameter,variable_classified_per_wd
from plots_PSD import plot_PSD_together_upper_lower,plot_PSD_together_dust_fluxes,plot_total_dust_flux_nb_per_bin, plot_total_dust_flux_mass_per_bin, plot_total_dust_flux_nb, plot_total_dust_flux_mass, plot_comparison_total_dust_flux_nb
from matplotlib.pyplot import cm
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


fig02=False
path_folder = '/home/Earth/cgonzal6/Documents/Cristina/iceland/new_graphs/'
# Specify the path of the file that you want to open
common_path = '/esarchive/scratch/cgonzal6'

###We aggregate by two, three or four the intervals once the PSD has been transformed to mass
def aggregation_intervals(psd_dataframe_upper, psd_dataframe_lower, F_diffusive_nb,deposition_flux_nb_dry_dep,
                          diameters, nb_group_int, last_col,tot):
    #tot can be 'Cn' or 'Cn_mass'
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
            diameters_aggregate_max.append(diameters.diam_max[len(diameters)-1])
        else:
            diameters_aggregate_max.append(diameters.diam_max[i + nb_group_int - 1])

    diameters = pd.DataFrame({'diam_min': diameters_aggregate_min, 'diam_max': diameters_aggregate_max})
    # We calculate mean_diameter for each interval
    # diameters['diam_mean'] = diameters.diam_min + ((diameters.diam_max - diameters.diam_min) / 2)
    diameters['diam_mean'] = np.sqrt(diameters.diam_min * diameters.diam_max)
    psd_dataframe_upper_aggregate[tot]=psd_dataframe_upper_aggregate.iloc[:, 0:(psd_dataframe_upper_aggregate.shape[1])].sum(axis=1, min_count=1)
    psd_dataframe_lower_aggregate[tot]=psd_dataframe_lower_aggregate.iloc[:, 0:(psd_dataframe_lower_aggregate.shape[1])].sum(axis=1, min_count=1)
    F_diffusive_nb_aggregate[tot]=F_diffusive_nb_aggregate.iloc[:, 0:(F_diffusive_nb_aggregate.shape[1])].sum(axis=1, min_count=1)
    deposition_flux_nb_dry_dep_aggregate[tot] = deposition_flux_nb_dry_dep_aggregate.iloc[:,0:(deposition_flux_nb_dry_dep_aggregate.shape[1])].sum(axis=1, min_count=1)
    return psd_dataframe_upper_aggregate, psd_dataframe_lower_aggregate, F_diffusive_nb_aggregate,deposition_flux_nb_dry_dep_aggregate, diameters


################### DATA FROM ICELAND ################################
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
wspd = open_datalogger_netcdf(path, Freq, dat_nb)
wspd = wspd.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
#Wind direction from Iceland
path = common_path + '/FRAGMENT_ICELAND/data_organized/lev1b/2dsonics/sdir.nc'  # Path where it is the wind direction file
sdir = open_datalogger_netcdf(path, Freq, dat_nb)
sdir = sdir.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
# We calculate the wind components for each height at 1s resolution
wind_comp_004 = wind_components(wspd.wspd004, sdir.sdir004)
wind_comp_008 = wind_components(wspd.wspd008, sdir.sdir008)
wind_comp_02 = wind_components(wspd.wspd02, sdir.sdir02)
wind_comp_05 = wind_components(wspd.wspd05, sdir.sdir05)
wind_comp_10 = wind_components(wspd.wspd10, sdir.sdir10)
wind_comp = pd.concat([wind_comp_004, wind_comp_008, wind_comp_02, wind_comp_05, wind_comp_10], axis=1)
wind_comp.columns = ['U_004', 'V_004', 'U_008', 'V_008', 'U_02', 'V_02', 'U_05', 'V_05', 'U_10', 'V_10']
del wind_comp_02, wind_comp_008, wind_comp_004, wind_comp_10, wind_comp_05,wspd
sdir_avg15min_iceland = mean_sdir(wind_comp)  # We calculate 15min avg wind direction of 2 sonics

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


#interval_of_study_start = '2021-08-11 17:30:00'
#interval_of_study_end = '2021-09-04 11:00:00'
interval_of_study_start = '2021-08-12 00:00:00'
interval_of_study_end = '2021-08-13 00:00:00'
u_star_law_iceland = u_star_law_iceland.loc[interval_of_study_start:interval_of_study_end]
psd_dataframe_upper_15avg_iceland= psd_dataframe_upper_15avg_iceland.loc[interval_of_study_start:interval_of_study_end]
psd_dataframe_upper_15avg_iceland_mass = psd_dataframe_upper_15avg_iceland_mass.loc[interval_of_study_start:interval_of_study_end]
psd_dataframe_lower_15avg_iceland = psd_dataframe_lower_15avg_iceland.loc[interval_of_study_start:interval_of_study_end]
psd_dataframe_lower_15avg_iceland_mass = psd_dataframe_lower_15avg_iceland_mass.loc[interval_of_study_start:interval_of_study_end]
sdir_avg15min_iceland = sdir_avg15min_iceland.loc[interval_of_study_start:interval_of_study_end]
F_diffusive_nb_iceland = F_diffusive_nb_iceland.loc[interval_of_study_start:interval_of_study_end]
F_diffusive_mass_iceland = F_diffusive_mass_iceland.loc[interval_of_study_start:interval_of_study_end]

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

# We create new sectors of wind direction only two directions
limits_sectors_iceland = [((sdir_avg15min_iceland.sdir02 >= 330) & (sdir_avg15min_iceland.sdir02 <= 360)) |
                  ((sdir_avg15min_iceland.sdir02 >= 0) & (sdir_avg15min_iceland.sdir02 < 150)),
                  ((sdir_avg15min_iceland.sdir02 >= 150) & (sdir_avg15min_iceland.sdir02 < 330))]
limits_sectors_labels = [
    '((sdir_avg15min.sdir02 >= 330) & (sdir_avg15min.sdir02 <= 360))|((sdir_avg15min.sdir02 >= 0) & (sdir_avg15min.sdir02 < 150))',
    '((sdir_avg15min.sdir02 >= 150) & (sdir_avg15min.sdir02 < 330))']


# To represent the mass of the FidasL and the diffusive flux we use integrated bins
#For Morocco we have 63 bins (0.2-19.10 microns) but only 60 are efficient (0.25-19.10microns)
#For Iceland we have 62 efficient bins (0.48-42.16 microns)
###We aggregate by two, three or four the intervals once the PSD has been transformed to mass

psd_dataframe_upper_aggregate_iceland, psd_dataframe_lower_aggregate_iceland, F_diffusive_nb_aggregate_iceland,deposition_flux_nb_dry_dep_aggregate_iceland, diameters_aggreg_iceland = aggregation_intervals(
    psd_dataframe_upper_15avg_iceland,
    psd_dataframe_lower_15avg_iceland, F_diffusive_nb_iceland,deposition_flux_nb_dry_dep_ice, diameters_fidas_iceland, nb_group_int=4, last_col=True,tot='Cn')
psd_dataframe_upper_mass_aggregate_iceland, psd_dataframe_lower_mass_aggregate_iceland, F_diffusive_mass_aggregate_iceland,deposition_flux_mass_dry_dep_aggregate_iceland, diameters_aggreg_iceland = aggregation_intervals(
    psd_dataframe_upper_15avg_iceland_mass,
    psd_dataframe_lower_15avg_iceland_mass, F_diffusive_mass_iceland, deposition_flux_mass_dry_dep_ice,diameters_fidas_iceland, nb_group_int=4, last_col=True,tot='Cn_mass')


dlogd_iceland = [(math.log(diameters_fidas_iceland.diam_max.iloc[idx] * pow(10, -6)) - math.log(
    diameters_fidas_iceland.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters_fidas_iceland))]
dlogd_iceland_integ = [(math.log(diameters_aggreg_iceland.diam_max.iloc[idx] * pow(10, -6)) - math.log(
    diameters_aggreg_iceland.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters_aggreg_iceland))]
# limits with original size bins
lower_limit_PSD_bin_original_ice = 10 #we want to limit the PSD below (e.g. avoid the anthropogenic mode) 10: 1-1.07
upper_limit_PSD_bin_original_ice = 51
# limits with integrated size bins
lower_limit_PSD_bin_integ_ice = 2 #we want to limit the PSD below (e.g. avoid the anthropogenic mode) 10: 0.42-0.45
upper_limit_PSD_bin_integ_ice = 12 #we want to limit the PSD upper (e.g. cut in 10 microns) 54: 10-10.74


def mean_diff_flux_iceland(dlogd, sdir_avg15min, F_diffusive_n, F_diffusive_mas, lower_limit_PSD_bin,upper_limit_PSD_bin,upper_limit_PSD,rang,limits_sectors,
                   u_star_law, norm_as_fidas):
    #This function allows to calculate the mean PSD of lower and upper fidas and diffusive flux for different intervals of friction velocity
    # AND for two different wind direction sectors
    #I created different ranges of u* for iceland and morocco but this can be modified
    # if norm_as_fidas=True we select only the PSD in which all the bins from 0.421 microns until bin 13: 20.53-27.38 are positive
    # also, for normalization we normalize first each PSD and then we calculate the mean
    u_star_la = copy.deepcopy(u_star_law)

    # We create intervals of friction velocity
    if rang=="iceland":
        u_star_la['intervals'] = pd.cut(u_star_la.u_star_law,
                                        bins=[0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.7, 0.8]).astype(str)
    else:
        u_star_la['intervals'] = pd.cut(u_star_la.u_star_law,
                                        bins=[0, 0.1, 0.2, 0.25, 0.3, 0.35, 0.43, 0.6, 0.92]).astype(str)

    def timestamps_friction_vel_intervals(u_star_law,range):
        #range can be "morocco" or "iceland"
        if rang=='iceland':
            index_0_005 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.1, 0.2]')[0], 0].index
            index_005_01 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.2, 0.3]')[0], 0].index
            index_01_015 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.3, 0.4]')[0], 0].index
            index_015_02 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.4, 0.5]')[0], 0].index
            index_020_025 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.5, 0.55]')[0], 0].index
            index_025_030 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.55, 0.6]')[0], 0].index
            index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.6, 0.7]')[0], 0].index
            index_035_043 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.7, 0.8]')[0], 0].index
        else:
            index_0_005 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.0, 0.1]')[0], 0].index
            index_005_01 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.1, 0.2]')[0], 0].index
            index_01_015 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.2, 0.25]')[0], 0].index
            index_015_02 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.25, 0.3]')[0], 0].index
            index_020_025 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.3, 0.35]')[0], 0].index
            index_025_030 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.35, 0.43]')[0], 0].index
            index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.43, 0.6]')[0], 0].index
            index_035_043 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.6, 0.92]')[0], 0].index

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

    indexes_timestamps = timestamps_friction_vel_intervals(u_star_la,rang)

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
        # We want to keep only the PSD which contains positive values in the whole PSD starting from 0.86 microns
        # from bin 2: 0.86-1.15 until bin 13: 20.53-27.38
        F_diffusive_nb.loc[
            F_diffusive_mass[(F_diffusive_mass.iloc[:, 2:14] <= 0).any(axis=1)].index] = np.nan
        F_diffusive_mass.loc[
            F_diffusive_nb[(F_diffusive_nb.iloc[:, 2:14] <= 0).any(axis=1)].index] = np.nan
        # we filter the rest of the negative values
        F_diffusive_nb.loc[
            F_diffusive_nb[(F_diffusive_nb.iloc[:, 2:14] <= 0).any(axis=1)].index] = np.nan
        F_diffusive_mass.loc[
            F_diffusive_mass[(F_diffusive_mass.iloc[:, 2:14] <= 0).any(axis=1)].index] = np.nan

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

#Mean diffusive flux in integrated size bin resolution. Normalization whole size range in Iceland removing the anthropogenic mode (0.86-42 microns)
u_star_la_ice,F_diffusive_nb_wd_u_star_iceland, F_diffusive_mass_wd_u_star_iceland, F_diffusive_nb_wd_u_star_avg_dlogd_iceland, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland, se_F_diffusive_nb_wd_u_star_avg_dlogd_iceland, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_iceland, F_diffusive_mass_wd_u_star_avg_dlogd_iceland, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland, se_F_diffusive_mass_wd_u_star_avg_dlogd_iceland, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_iceland = mean_diff_flux_iceland(
    dlogd_iceland_integ,sdir_avg15min_iceland, F_diffusive_nb_aggregate_iceland, F_diffusive_mass_aggregate_iceland, lower_limit_PSD_bin=2,upper_limit_PSD_bin=14,upper_limit_PSD=True,rang='iceland',limits_sectors=limits_sectors_iceland, u_star_law=u_star_law_iceland,
    norm_as_fidas=True)

def plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm_iceland(title, lab_var_top, lab_var_bottom,
                                                                        range_friction_velocity,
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
                                                                        diameters,diameters_smps, u_star_law, plot_smps,
                                                                        type_events, path_folder, name):
    # title can be 'Upper fidas', 'Lower fidas' or 'Diffusive flux'
    # If we choose mean this means we use the intermediate value between the two ends of each size interval
    # if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    mean_log_diam = np.sqrt(diameters.diam_min * diameters.diam_max)
    # mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
    #            np.log(diameters.diam_max) - np.log(diameters.diam_min))
    # lab='dN/dlogd (# m⁻³)' or 'Norm. dN/dlogd' or 'dM/dlogd (μgm⁻³)' or 'Norm. dM/dlogd'
    # type_events can be 'haboobs' or 'regular' or 'all'
    psd_dataframe_lower_wd_u_star_avg_dlogd = copy.deepcopy(psd_dataframe_lower_wd_u_star_avg_dlog)
    se_psd_dataframe_lower_wd_u_star_avg_dlogd = copy.deepcopy(se_psd_dataframe_lower_wd_u_star_avg_dlog)
    if plot_smps==True:
        psd_data_smps_wd_u_star_avg_dlogd = copy.deepcopy(psd_data_smps_wd_u_star_avg_dlog)
        se_psd_data_smps_wd_u_star_avg_dlogd = copy.deepcopy(se_psd_data_smps_wd_u_star_avg_dlog)

    if plot_smps == True:
        #t = 3
        r=11

    # if lab_var_top == 'dN/dlogd (# m⁻²s⁻¹)' or lab_var_top == 'dM/dlogd (μgm⁻²s⁻¹)':
    for s in range(len(psd_dataframe_lower_wd_u_star_avg_dlogd)):
        #psd_dataframe_lower_wd_u_star_avg_dlogd[s].iloc[:, 0:t] = np.nan
        #se_psd_dataframe_lower_wd_u_star_avg_dlogd[s].iloc[:, 0:t] = np.nan
        if plot_smps == True:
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
        x_left0 = 0.347
        x_right0 = 0.474
        x_left1 = 0.77
        x_right1 = 0.897
        if range_friction_velocity=='iceland':
            colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
                          'black']
        else:
            colors_lab = ['indigo', 'blue', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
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
            x_left0 = 0.36
            x_right0 = 0.474
            x_left1 = 0.783
            x_right1 = 0.897
            ymax_top = 6 * 10 ** 7
        ymin_top = 10 ** 3
        if range_friction_velocity=='iceland':
            colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
                          'black']
        else:
            colors_lab = ['indigo', 'blue', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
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
        ymin_top = 2 * 10 ** (-2)
        ymax_top = 5 * 10 ** (4)
        if range_friction_velocity=='iceland':
            colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
                          'black']
        else:
            colors_lab = ['indigo', 'blue', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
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

        if range_friction_velocity=='iceland':
            colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
                          'black']
        else:
            colors_lab = ['indigo', 'blue', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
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
        ymax_bottom = 0.9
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
                if plot_smps == True:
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
                ncol = 2
            else:
                loc_legend1 = 'lower left'
                loc_legend2 = 3
                box1 = (0.05, 0.1)
                box2 = (0.02, 0.02)
                ncol = 2
        else:
            if title == 'Dry deposition flux':
                loc_legend1 = 4
                loc_legend2 = 2
                box1 = (0.999, 0.01)
                box2 = (0.005, 0.999)
                ncol=2
            else:
                loc_legend1 = 'lower left'
                loc_legend2 = 4
                box1 = (0.01, 0.005)
                box2 = (0.99, 0.3)
                ncol=3
        legend1 = ax1.legend(handles,labs_int_reg,
                             title=' Friction velocity (ms⁻¹), nb samples',
                             title_fontsize=17, framealpha=1, frameon=True, fontsize=16, markerscale=1,
                             handletextpad=0.05, columnspacing=0.3, loc=loc_legend1, bbox_to_anchor=box1, ncol=ncol)

        # ax1.axvline(x=mean_log_diam[t], color='darkred',linestyle='dashed',linewidth=4, zorder=0)
        ax1.axvline(x=mean_log_diam[lower_limit_PSD_bin], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
        ax1.set_ylabel(lab_var_top, fontsize=22)
        ax1.set_ylim(ymin_top, ymax_top)
        if plot_smps == True:
            ax1.set_xlim(0.01, 43) #(0.01,43)
        else:
            ax1.set_xlim(0.18, 43)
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
                if plot_smps == True:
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
        if plot_smps == True:
            ax1.set_xlim(0.01, 43) #(0.01,43)
        else:
            ax1.set_xlim(0.18, 43)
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
                if plot_smps == True:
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

        if plot_smps == True:
            ax1.set_xlim(0.01, 43) #(0.01,43)
        else:
            ax1.set_xlim(0.18, 43)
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


plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm_iceland('Diffusive flux',
                                                                    'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)',
                                                                    'Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$',
                                                                    'iceland',
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_iceland,
                                                                    se_F_diffusive_nb_wd_u_star_avg_dlogd_iceland,
                                                                    "",
                                                                    "",
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland,
                                                                    se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland,
                                                                    "",
                                                                    "",
                                                                    nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_iceland,
                                                                    "",
                                                                    lower_limit_PSD_bin_integ_ice, 0,
                                                                    diameters_aggreg_iceland,"",
                                                                    u_star_la_ice, False, 'all',
                                                                    path_folder,
                                                                    'diff_flux_Iceland_dN_12aug.png')

plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm_iceland('Diffusive flux',
                                                                    'd$\mathregular{F_m}$/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)',
                                                                    'Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$',
                                                                    'iceland',
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd_iceland,
                                                                    se_F_diffusive_mass_wd_u_star_avg_dlogd_iceland,
                                                                    "",
                                                                    "",
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland,
                                                                    se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland,
                                                                    "",
                                                                    "",
                                                                    nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_iceland,
                                                                    "",
                                                                    lower_limit_PSD_bin_integ_ice, 0,
                                                                    diameters_aggreg_iceland,"",
                                                                    u_star_la_ice, False, 'all',
                                                                    path_folder,
                                                                    'diff_flux_Iceland_dM_12aug.png')