#!/usr/bin/env python

#Libraries to import
import pandas as pd
import numpy as np
import numpy.ma as ma
import datetime
from datetime import datetime
import numpy as np
from scipy import stats
import math
from metpy.units import units
import metpy.calc
import time
from datetime import timedelta
from numpy.ma import masked_array
import copy
from scipy.integrate import quad

def PSD_in_mass(psd_dataframe, diameters,type_mean_diam):
    '''We calculate mass in micrograms/m³ from dN (P/cm³) for each interval'''
    #As input we put directly the whole dataframe size_dist_values_FIDAS1: psd_dataframe
    #psd_dataframe must contain a column called "Cn" with the total amount of particles
    #diameters is a dataframe containing 3 columns called "diam_min", "diam_mean" and "diam_max"
    #type_mean_diam=='mean' or type_mean_diam=='log_mean'
    #If we choose mean this means we use the intermediate value between the two ends of each size interval
    #if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    if type_mean_diam=='log_mean':
        mean_log_diam=np.sqrt(diameters.diam_min*diameters.diam_max)
        #mean_log_diam = (diameters.diam_max - diameters.diam_min) / (np.log(diameters.diam_max) - np.log(diameters.diam_min))
    else:
        mean_log_diam=diameters #for sylvain data diameters represent directly sqrt(diam_max*diam_min)
        diameters['diam_mean'] = diameters

    #We cut our dataframe to remove Cn(last column of size_dist_values_FIDAS1)
    last_col=psd_dataframe.shape[1]-1
    psd_dataframe = psd_dataframe.iloc[:,0:last_col]
    rho = 2.5 * pow(10, 12)  # dust density=2.5g/cm³=2.5*10¹2 microgramos/m³
    psd_dataframe_mass = pd.DataFrame()
    #psd_dataframe_mass = pd.DataFrame(index=psd_dataframe.index)
    for idx, i in enumerate(diameters.diam_mean):
        print(i, idx)
        if type_mean_diam =='log_mean':
            i= mean_log_diam.iloc[idx]

        psd_dataframe_mass[idx] = (psd_dataframe.iloc[:,idx]).apply(
            lambda x: x * 1 *pow(10, 6)*math.pi * rho * (1 / 6) * ((i * pow(10, -6)) ** 3))

    # We calculate total mass concentration in the selected range (0.18 to 18) or (0.4 to 40)
    psd_dataframe_mass['Cn_mass'] = psd_dataframe_mass.iloc[:, 0:last_col].sum(axis=1,min_count=1)
    return psd_dataframe_mass

def PSD_in_volume(psd_dataframe, diameters,type_mean_diam):
    '''We calculate volume from dN (P/cm³) for each interval'''
    #As input we put directly the whole dataframe size_dist_values_FIDAS1: psd_dataframe
    #psd_dataframe must contain a column called "Cn" with the total amount of particles
    #diameters is a dataframe containing 3 columns called "diam_min", "diam_mean" and "diam_max"
    #type_mean_diam=='mean' or type_mean_diam=='log_mean'
    #If we choose mean this means we use the intermediate value between the two ends of each size interval
    #if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
                np.log(diameters.diam_max) - np.log(diameters.diam_min))

    #We cut our dataframe to remove Cn(last column of size_dist_values_FIDAS1)
    last_col=psd_dataframe.shape[1]-1
    psd_dataframe = psd_dataframe.iloc[:,0:last_col]
    psd_dataframe_vol = pd.DataFrame()
    for idx, i in enumerate(diameters.diam_mean):
        print(i, idx)
        if type_mean_diam =='log_mean':
            i= mean_log_diam.iloc[idx]

        psd_dataframe_vol[idx] = (psd_dataframe.iloc[:,idx]).apply(
            lambda x: x * 1 *pow(10, 6)*math.pi * (1 / 6) * ((i * pow(10, -6)) ** 3))

    # We calculate total volume in the selected range
    psd_dataframe_vol['Cn_vol'] = psd_dataframe_vol.iloc[:, 0:last_col].sum(axis=1,min_count=1)
    return psd_dataframe_vol

def vol_weighted_diameter(psd_dataframe_vol,diameters,type_mean_diam):
    #As input we put directly the whole dataframe size_dist_values_FIDAS1: psd_dataframe_vol
    #psd_dataframe must contain a column called "Cn_vol" with the total amount of particles
    #diameters is a dataframe containing 3 columns called "diam_min", "diam_mean" and "diam_max"
    #type_mean_diam=='mean' or type_mean_diam=='log_mean'
    #If we choose mean this means we use the intermediate value between the two ends of each size interval
    #if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    #mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
    #            np.log(diameters.diam_max) - np.log(diameters.diam_min))
    mean_log_diam = np.sqrt(diameters.diam_min * diameters.diam_max)

    #We cut our dataframe to remove Cn(last column of size_dist_values_FIDAS1)
    last_col=psd_dataframe_vol.shape[1]-1
    total_vol=psd_dataframe_vol.Cn_vol #Vtotal
    psd_dataframe_vol = psd_dataframe_vol.iloc[:,0:last_col]
    vol_bin = pd.DataFrame() #vol_bin=diameter_bin*volume_specific_bin=D*V(D)
    for idx, i in enumerate(diameters.diam_mean):
        print(i, idx)
        if type_mean_diam =='log_mean':
            i= mean_log_diam.iloc[idx]

        vol_bin[idx] = (psd_dataframe_vol.iloc[:,idx]).apply(lambda x: x * (i * pow(10, -6)))
    vol_weighted_diameter=(vol_bin.sum(axis=1))/total_vol #sum_over_all_bins(D*V(D)/Vtotal)
    return vol_weighted_diameter

def nb_weighted_diameter(psd_dataframe,diameters,type_mean_diam):
    '''We calculate nb_weighted_diameter from dN (P/cm³) for each interval'''
    #As input we put directly the whole dataframe size_dist_values_FIDAS1: psd_dataframe
    #psd_dataframe must contain a column called "Cn_vol" with the total amount of particles
    #diameters is a dataframe containing 3 columns called "diam_min", "diam_mean" and "diam_max"
    #type_mean_diam=='mean' or type_mean_diam=='log_mean'
    #If we choose mean this means we use the intermediate value between the two ends of each size interval
    #if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    #mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
    #            np.log(diameters.diam_max) - np.log(diameters.diam_min))
    mean_log_diam = np.sqrt(diameters.diam_min * diameters.diam_max)

    #We cut our dataframe to remove Cn(last column of size_dist_values_FIDAS1)
    last_col=psd_dataframe.shape[1]-1
    total_nb=(psd_dataframe.Cn)*pow(10, 6) #Ntotal in P/m³
    psd_dataframe = psd_dataframe.iloc[:,0:last_col]
    nb_bin = pd.DataFrame() #nb_bin=diameter_bin*nb_specific_bin=D*N(D)
    for idx, i in enumerate(diameters.diam_mean):
        print(i, idx)
        if type_mean_diam =='log_mean':
            i= mean_log_diam.iloc[idx]

        nb_bin[idx] = (psd_dataframe.iloc[:,idx]).apply(lambda x: x * 1 *pow(10, 6)* (i * pow(10, -6)))
        #We multiply by pow(10, 6) to transform from (P/cm³) to (P/m³)
    nb_weighted_diameter=(nb_bin.sum(axis=1))/total_nb # sum_over_all_bins(D*N(D)/Ntotal)
    return nb_weighted_diameter

def aggregation_intervals_one_var(psd_dataframe_upper,diameters,nb_group_int,last_col):
    psd_dataframe_upper_aggregate = pd.DataFrame()
    diameters_aggregate_min = []
    diameters_aggregate_max = []
    if last_col==True:
        psd_dataframe_upper=psd_dataframe_upper.iloc[:,:-1] #To not use last column that contains Cn
    for idx, i in enumerate(range(0, psd_dataframe_upper.shape[1], nb_group_int)):
        print(idx,i, psd_dataframe_upper.shape[1], nb_group_int)
        psd_dataframe_upper_aggregate[idx] = (psd_dataframe_upper.iloc[:, i:i + nb_group_int]).sum(axis=1,min_count=1)
        diameters_aggregate_min.append(diameters.diam_min[i])
        if nb_group_int==4 and i==60:
            diameters_aggregate_max.append(diameters.diam_max[i + nb_group_int - 2])
        else:
            diameters_aggregate_max.append(diameters.diam_max[i + nb_group_int-1])

    diameters = pd.DataFrame({'diam_min': diameters_aggregate_min, 'diam_max': diameters_aggregate_max})
    # We calculate mean_diameter for each interval
    #diameters['diam_mean'] = diameters.diam_min + ((diameters.diam_max - diameters.diam_min) / 2)
    diameters['diam_mean']=np.sqrt(diameters.diam_min*diameters.diam_max)
    return psd_dataframe_upper_aggregate

def psd_classified_per_wd(psd_dataframe_upper,psd_dataframe_upper_mass,sdir_avg15min,limits_sectors,dlogd,lower_limit_PSD_bin,upper_limit_PSD_bin,only_normalization,last_col,lower_limit_PSD,upper_limit_PSD):
    #limits_sectors to specify the wind directions in each cluster
    #Example: limits_sectors= [((sdir_avg15min.sdir02 > 200) & (sdir_avg15min.sdir02 < 300)),((sdir_avg15min.sdir02 > 200) & (sdir_avg15min.sdir02 < 300))]
    psd_dataframe_upper_wd = list(range(len(limits_sectors)))
    psd_dataframe_upper_wd_dlogd = list(range(len(limits_sectors)))
    psd_dataframe_upper_wd_dlogd_norm = list(range(len(limits_sectors)))
    psd_dataframe_upper_mass_wd = list(range(len(limits_sectors)))
    psd_dataframe_upper_mass_wd_dlogd = list(range(len(limits_sectors)))
    psd_dataframe_upper_mass_wd_dlogd_norm = list(range(len(limits_sectors)))
    timesteps_limits_sectors = list(range(len(limits_sectors)))
    for i in range(len(limits_sectors)):
        timesteps_limits_sectors[i]= sdir_avg15min.sdir02[limits_sectors[i]].index
    for i in range(len(limits_sectors)):
        psd_dataframe_upper_wd[i]=psd_dataframe_upper.loc[timesteps_limits_sectors[i]]
        psd_dataframe_upper_wd_dlogd[i], psd_dataframe_upper_wd_dlogd_norm[i], estandar_error_dlogd, estandar_error_dlogd_norm,nb_samples=PSD_mean(psd_dataframe_upper.loc[timesteps_limits_sectors[i]], dlogd,lower_limit_PSD_bin,upper_limit_PSD_bin,only_normalization,last_col,lower_limit_PSD,upper_limit_PSD)
        psd_dataframe_upper_mass_wd[i]=psd_dataframe_upper_mass.loc[timesteps_limits_sectors[i]]
        psd_dataframe_upper_mass_wd_dlogd[i], psd_dataframe_upper_mass_wd_dlogd_norm[i], estandar_error_dlogd, estandar_error_dlogd_norm,nb_samples = PSD_mean(psd_dataframe_upper_mass.loc[timesteps_limits_sectors[i]], dlogd,lower_limit_PSD_bin,upper_limit_PSD_bin,only_normalization, last_col,lower_limit_PSD,upper_limit_PSD)

    return psd_dataframe_upper_wd,psd_dataframe_upper_wd_dlogd, psd_dataframe_upper_wd_dlogd_norm,psd_dataframe_upper_mass_wd,psd_dataframe_upper_mass_wd_dlogd, psd_dataframe_upper_mass_wd_dlogd_norm

def flux_classified_per_wd(psd_dataframe_upper_mass,sdir_avg15min,limits_wind_sectors):
    #limits_sectors to specify the wind directions in each cluster
    #Example: limits_sectors= [((sdir_avg15min.sdir02 > 200) & (sdir_avg15min.sdir02 < 300)),((sdir_avg15min.sdir02 > 200) & (sdir_avg15min.sdir02 < 300))]
    psd_dataframe_upper_mass_wd = list(range(len(limits_wind_sectors)))
    timesteps_limits_sectors = list(range(len(limits_wind_sectors)))
    for i in range(len(limits_wind_sectors)):
        timesteps_limits_sectors[i]= sdir_avg15min.sdir02[limits_wind_sectors[i]].index
    for i in range(len(limits_wind_sectors)):
        psd_dataframe_upper_mass_wd[i]=psd_dataframe_upper_mass.loc[timesteps_limits_sectors[i]]

    return psd_dataframe_upper_mass_wd


def variable_classified_per_wd(u_star,sdir_avg15min,limits_sectors):
    #limits_sectors to specify the wind directions in each cluster
    #Example: limits_sectors= [((sdir_avg15min.sdir02 > 200) & (sdir_avg15min.sdir02 < 300)),((sdir_avg15min.sdir02 > 200) & (sdir_avg15min.sdir02 < 300))]
    timesteps_limits_sectors = list(range(len(limits_sectors)))
    u_star_wd = list(range(len(limits_sectors)))
    for i in range(len(limits_sectors)):
        timesteps_limits_sectors[i]= sdir_avg15min.sdir02[limits_sectors[i]].index
    for i in range(len(limits_sectors)):
        u_star_wd[i]=u_star.loc[timesteps_limits_sectors[i]]

    return u_star_wd

def variable_classified_per_interval_ustar(u_star,indexes_timestamps):
    #index_timestamp contains the timestamps of the friction velocity values within a specific interval
    u_star_u_star = list(range(len(indexes_timestamps)))
    for i in range(len(indexes_timestamps)):
        if u_star.index.isin(indexes_timestamps[i][0]).sum()==0:
            if len(u_star.shape)>1:
                u_star_u_star[i]= pd.DataFrame(np.zeros([1, u_star.shape[1]]) * np.nan)
            else:
                u_star_u_star[i] = pd.Series(np.nan)
        else:
            common_timestamps = indexes_timestamps[i][0][indexes_timestamps[i][0].isin(u_star.index)]
            u_star_u_star[i]=u_star.loc[common_timestamps]
    return u_star_u_star

def variable_classified_per_wd_per_interval_ustar(u_star_wd,limits_sectors,indexes_timestamps):
    u_star_wd_u_star = []
    for i in range(len(limits_sectors)):
        u_star_wd_u_star_int= variable_classified_per_interval_ustar(u_star_wd[i],indexes_timestamps)
        u_star_wd_u_star.append(u_star_wd_u_star_int)
    return u_star_wd_u_star

def mean_variable_classified_per_wd_per_interval_ustar(u_star_wd_u_star,limits_sectors,indexes_timestamps):
    mean_u_star_wd_u_star = list(range(len(limits_sectors)))
    #limits sectors represent the two wind direction sectors
    #indexes_timestamps the different friction velocity intervals
    for i in range(len(limits_sectors)):
        mean_u_star_wd_u_star_all = []
        for j in range(len(indexes_timestamps)):
            mean_u_star_wd_u_star_int= u_star_wd_u_star[i][j].mean()
            mean_u_star_wd_u_star_all.append(mean_u_star_wd_u_star_int)
        mean_u_star_wd_u_star[i] = pd.DataFrame(mean_u_star_wd_u_star_all)
    return mean_u_star_wd_u_star

def psd_per_wind_direction_per_u_star_or_zeta(psd_dataframe_upper_wd, psd_dataframe_upper_mass_wd,
                                              indexes_timestamps, limits_sectors):
    '''We separate the PSD associated at each wind interval and in each friction velocity range or zeta range'''
    # limits_sectors: number of wind sectors
    # indexes_timestamps: timesteps within each friction velocity interval or zeta
    psd_dataframe_upper_wd_u_star = []
    psd_dataframe_upper_mass_wd_u_star = []
    for i in range(len(limits_sectors)):
        psd_dataframe_upper_int_u_star, psd_dataframe_upper_mass_int_u_star = psd_classified_per_interval_ustar(
            psd_dataframe_upper_wd[i], psd_dataframe_upper_mass_wd[i], indexes_timestamps)
        psd_dataframe_upper_wd_u_star.append(psd_dataframe_upper_int_u_star)
        psd_dataframe_upper_mass_wd_u_star.append(psd_dataframe_upper_mass_int_u_star)
    return psd_dataframe_upper_wd_u_star, psd_dataframe_upper_mass_wd_u_star


def psd_per_wind_direction_per_u_star_per_zeta(psd_dataframe_upper_wd_u_star, psd_dataframe_upper_mass_wd_u_star,
                                              indexes_timestamps_zeta, limits_wind_sectors,indexes_timestamps_u_star):
    '''We separate the PSD associated at each wind interval and in each friction velocity range or zeta range'''
    # limits_sectors: number of wind sectors
    # indexes_timestamps_zeta: timesteps within each zeta interval
    # indexes_timestamps_u_star: timesteps within each friction velocity interval
    psd_dataframe_upper_wd_u_star_zeta = []
    psd_dataframe_upper_mass_wd_u_star_zeta = []
    for i in range(len(limits_wind_sectors)):
        psd_dataframe_upper_wd_u_star_int= []
        psd_dataframe_upper_mass_wd_u_star_int= []
        for j in range(len(indexes_timestamps_u_star)):
            psd_dataframe_upper_int_u_star, psd_dataframe_upper_mass_int_u_star = psd_classified_per_interval_ustar(
                psd_dataframe_upper_wd_u_star[i][j], psd_dataframe_upper_mass_wd_u_star[i][j], indexes_timestamps_zeta)
            psd_dataframe_upper_wd_u_star_int.append(psd_dataframe_upper_int_u_star)
            psd_dataframe_upper_mass_wd_u_star_int.append(psd_dataframe_upper_mass_int_u_star)
        psd_dataframe_upper_wd_u_star_zeta.append(psd_dataframe_upper_wd_u_star_int)
        psd_dataframe_upper_mass_wd_u_star_zeta.append(psd_dataframe_upper_mass_wd_u_star_int)
    return psd_dataframe_upper_wd_u_star_zeta, psd_dataframe_upper_mass_wd_u_star_zeta

def psd_classified_per_interval_ustar(psd_dataframe_lower_200_300,psd_dataframe_lower_mass_200_300,indexes_timestamps):
    #index_timestamp contains the timestamps of the friction velocity values within a specific interval
    psd_dataframe_lower_200_300_u_star = list(range(len(indexes_timestamps)))
    psd_dataframe_lower_mass_200_300_u_star = list(range(len(indexes_timestamps)))

    for i in range(len(indexes_timestamps)):
        print(i)
        if psd_dataframe_lower_200_300.index.isin(indexes_timestamps[i][0]).sum()==0:
            psd_dataframe_lower_200_300_u_star[i]= pd.DataFrame(np.zeros([1, psd_dataframe_lower_200_300.shape[1]]) * np.nan)
            psd_dataframe_lower_mass_200_300_u_star[i] = pd.DataFrame(np.zeros([1, psd_dataframe_lower_mass_200_300.shape[1]]) * np.nan)
        else:
            common_timestamps=indexes_timestamps[i][0][indexes_timestamps[i][0].isin(psd_dataframe_lower_200_300.index)]
            psd_dataframe_lower_200_300_u_star[i]=psd_dataframe_lower_200_300.loc[common_timestamps]
            psd_dataframe_lower_mass_200_300_u_star[i]=psd_dataframe_lower_mass_200_300.loc[common_timestamps]

    return psd_dataframe_lower_200_300_u_star,psd_dataframe_lower_mass_200_300_u_star

def psd_u_star_or_zeta_avg(psd_dataframe_upper_u_sta, dlogd, lower_limit_PSD_bin,upper_limit_PSD_bin, indexes_timestamps,upper_limit_PSD):
    '''We calculate the mean PSD associated at each wind interval and in each friction velocity range or zeta range'''
    #type_val can be 'positive','negative','all' this is to select in diffusive flux the type of values with which we want to calculate the mean
    # limits_sectors: number of wind sectors
    # indexes_timestamps_zeta: timesteps within each zeta interval
    # indexes_timestamps_u_star: timesteps within each friction velocity interval
    psd_dataframe_upper_u_star=copy.deepcopy(psd_dataframe_upper_u_sta)

    psd_dataframe_upper_u_star_avg_dlogd= []
    psd_dataframe_upper_u_star_avg_dlogd_norm = []
    psd_dataframe_upper_u_star_avg_dlogd_norm_lim = []
    standard_error_u_star_avg_dlogd = []
    standard_error_u_star_avg_dlogd_norm = []
    standard_error_u_star_avg_dlogd_norm_lim = []
    nb_samples = []

    for j in range(len(indexes_timestamps)):

        psd_dataframe_upper_u_star_avg_dlogd1, psd_dataframe_upper_u_star_avg_dlogd_norm1,standard_error_dlogd1,standard_error_dlogd_norm1,nb_samples_used = PSD_mean(
            psd_dataframe_upper_u_star[j], dlogd,'', '',only_normalization=False, last_col=True,
            lower_limit_PSD=False,upper_limit_PSD=False)
        psd_dataframe_upper_u_star_avg_dlogd1_lim, psd_dataframe_upper_u_star_avg_dlogd_norm1_lim,standard_error_dlogd1_lim,standard_error_dlogd_norm1_lim,nb_samples_used = PSD_mean(
            psd_dataframe_upper_u_star[j], dlogd,lower_limit_PSD_bin,upper_limit_PSD_bin, only_normalization=False, last_col=True, lower_limit_PSD=True,upper_limit_PSD=upper_limit_PSD)

        psd_dataframe_upper_u_star_avg_dlogd.append(psd_dataframe_upper_u_star_avg_dlogd1)
        psd_dataframe_upper_u_star_avg_dlogd_norm.append(psd_dataframe_upper_u_star_avg_dlogd_norm1)
        psd_dataframe_upper_u_star_avg_dlogd_norm_lim.append(
            psd_dataframe_upper_u_star_avg_dlogd_norm1_lim)
        nb_samples.append(
            nb_samples_used)
        standard_error_u_star_avg_dlogd.append(standard_error_dlogd1)
        standard_error_u_star_avg_dlogd_norm.append(standard_error_dlogd_norm1)
        standard_error_u_star_avg_dlogd_norm_lim.append(
            standard_error_dlogd_norm1_lim)

    psd_dataframe_upper_u_star_avg_dlogd= pd.DataFrame(psd_dataframe_upper_u_star_avg_dlogd)
    psd_dataframe_upper_u_star_avg_dlogd_norm = pd.DataFrame(
        psd_dataframe_upper_u_star_avg_dlogd_norm)
    psd_dataframe_upper_u_star_avg_dlogd_norm_lim = pd.DataFrame(
        psd_dataframe_upper_u_star_avg_dlogd_norm_lim)
    nb_samples=pd.DataFrame(nb_samples)

    standard_error_u_star_avg_dlogd = pd.DataFrame(standard_error_u_star_avg_dlogd)
    standard_error_u_star_avg_dlogd_norm= pd.DataFrame(
        standard_error_u_star_avg_dlogd_norm)
    standard_error_u_star_avg_dlogd_norm_lim = pd.DataFrame(
        standard_error_u_star_avg_dlogd_norm_lim)

    return psd_dataframe_upper_u_star_avg_dlogd, psd_dataframe_upper_u_star_avg_dlogd_norm, psd_dataframe_upper_u_star_avg_dlogd_norm_lim,standard_error_u_star_avg_dlogd,standard_error_u_star_avg_dlogd_norm,standard_error_u_star_avg_dlogd_norm_lim,nb_samples


def psd_wd_u_star_or_zeta_avg(psd_dataframe_upper_wd_u_sta, dlogd, lower_limit_PSD_bin,upper_limit_PSD_bin,limits_sectors, indexes_timestamps,upper_limit_PSD):
    '''We calculate the mean PSD associated at each wind interval and in each friction velocity range or zeta range'''
    #type_val can be 'positive','negative','all' this is to select in diffusive flux the type of values with which we want to calculate the mean
    # limits_sectors: number of wind sectors
    # indexes_timestamps_zeta: timesteps within each zeta interval
    # indexes_timestamps_u_star: timesteps within each friction velocity interval
    psd_dataframe_upper_wd_u_star=copy.deepcopy(psd_dataframe_upper_wd_u_sta)

    psd_dataframe_upper_wd_u_star_avg_dlogd = list(range(len(limits_sectors)))
    psd_dataframe_upper_wd_u_star_avg_dlogd_norm = list(range(len(limits_sectors)))
    psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim = list(range(len(limits_sectors)))
    standard_error_wd_u_star_avg_dlogd = list(range(len(limits_sectors)))
    standard_error_wd_u_star_avg_dlogd_norm = list(range(len(limits_sectors)))
    standard_error_wd_u_star_avg_dlogd_norm_lim = list(range(len(limits_sectors)))
    nb_samples = list(range(len(limits_sectors)))

    for i in range(len(limits_sectors)):
        psd_dataframe_upper_wd_u_star_avg_dlogd_int = []
        psd_dataframe_upper_wd_u_star_avg_dlogd_norm_int = []
        psd_dataframe_upper_wd_u_star_avg_dlogd_norm_int_lim = []
        standard_error_wd_u_star_avg_dlogd_int = []
        standard_error_wd_u_star_avg_dlogd_norm_int = []
        standard_error_wd_u_star_avg_dlogd_norm_int_lim = []
        nb_samples_int = []

        for j in range(len(indexes_timestamps)):
            psd_dataframe_upper_wd_u_star_avg_dlogd1, psd_dataframe_upper_wd_u_star_avg_dlogd_norm1,standard_error_dlogd1,standard_error_dlogd_norm1,nb_samples_used = PSD_mean(
                psd_dataframe_upper_wd_u_star[i][j], dlogd,'', '',only_normalization=False, last_col=True,
                lower_limit_PSD=False,upper_limit_PSD=False)
            psd_dataframe_upper_wd_u_star_avg_dlogd1_lim, psd_dataframe_upper_wd_u_star_avg_dlogd_norm1_lim,standard_error_dlogd1_lim,standard_error_dlogd_norm1_lim,nb_samples_used = PSD_mean(
                psd_dataframe_upper_wd_u_star[i][j], dlogd,lower_limit_PSD_bin,upper_limit_PSD_bin, only_normalization=False, last_col=True, lower_limit_PSD=True,upper_limit_PSD=upper_limit_PSD)

            psd_dataframe_upper_wd_u_star_avg_dlogd_int.append(psd_dataframe_upper_wd_u_star_avg_dlogd1)
            psd_dataframe_upper_wd_u_star_avg_dlogd_norm_int.append(psd_dataframe_upper_wd_u_star_avg_dlogd_norm1)
            psd_dataframe_upper_wd_u_star_avg_dlogd_norm_int_lim.append(
                psd_dataframe_upper_wd_u_star_avg_dlogd_norm1_lim)
            nb_samples_int.append(
                nb_samples_used)

            standard_error_wd_u_star_avg_dlogd_int.append(standard_error_dlogd1)
            standard_error_wd_u_star_avg_dlogd_norm_int.append(standard_error_dlogd_norm1)
            standard_error_wd_u_star_avg_dlogd_norm_int_lim.append(
                standard_error_dlogd_norm1_lim)

        psd_dataframe_upper_wd_u_star_avg_dlogd[i] = pd.DataFrame(psd_dataframe_upper_wd_u_star_avg_dlogd_int)
        psd_dataframe_upper_wd_u_star_avg_dlogd_norm[i] = pd.DataFrame(
            psd_dataframe_upper_wd_u_star_avg_dlogd_norm_int)
        psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim[i] = pd.DataFrame(
            psd_dataframe_upper_wd_u_star_avg_dlogd_norm_int_lim)
        nb_samples[i]=pd.DataFrame(nb_samples_int)
        standard_error_wd_u_star_avg_dlogd[i] = pd.DataFrame(standard_error_wd_u_star_avg_dlogd_int)
        standard_error_wd_u_star_avg_dlogd_norm[i] = pd.DataFrame(
            standard_error_wd_u_star_avg_dlogd_norm_int)
        standard_error_wd_u_star_avg_dlogd_norm_lim[i] = pd.DataFrame(
            standard_error_wd_u_star_avg_dlogd_norm_int_lim)

    return psd_dataframe_upper_wd_u_star_avg_dlogd, psd_dataframe_upper_wd_u_star_avg_dlogd_norm, psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim,standard_error_wd_u_star_avg_dlogd,standard_error_wd_u_star_avg_dlogd_norm,standard_error_wd_u_star_avg_dlogd_norm_lim,nb_samples


def flux_uncert_wd_u_star_avg(flux_random_uncert_nb_wd_u_sta,flux_random_uncert_mass_wd_u_sta, limits_sectors, indexes_timestamps,dlogd):
    '''We calculate the mean random uncert. for each interval of friction vel and wind direction sector '''
    # limits_sectors: number of wind sectors
    # indexes_timestamps_u_star: timesteps within each friction velocity interval
    flux_random_uncert_nb_wd_u_star=copy.deepcopy(flux_random_uncert_nb_wd_u_sta)
    flux_random_uncert_mass_wd_u_star=copy.deepcopy(flux_random_uncert_mass_wd_u_sta)

    flux_random_uncert_nb_wd_u_star_avg = list(range(len(limits_sectors)))
    flux_random_uncert_mass_wd_u_star_avg = list(range(len(limits_sectors)))
    flux_random_uncert_nb_wd_u_star_avg_norm = list(range(len(limits_sectors)))
    flux_random_uncert_mass_wd_u_star_avg_norm = list(range(len(limits_sectors)))
    nb_samples = list(range(len(limits_sectors)))

    for i in range(len(limits_sectors)):
        flux_random_uncert_nb_wd_u_star_avg_int = []
        flux_random_uncert_mass_wd_u_star_avg_int = []
        flux_random_uncert_nb_wd_u_star_avg_int_norm = []
        flux_random_uncert_mass_wd_u_star_avg_int_norm = []
        nb_samples_int = []

        for j in range(len(indexes_timestamps)):
            tot_sum_nb = (flux_random_uncert_nb_wd_u_star[i][j]).sum(axis=1)
            uncert_random_norm_each_timestep_nb = pd.DataFrame()
            tot_sum_mass = (flux_random_uncert_mass_wd_u_star[i][j]).sum(axis=1)
            uncert_random_norm_each_timestep_mass = pd.DataFrame()
            for k in flux_random_uncert_nb_wd_u_star[i][j].columns:
                uncert_random_norm_each_timestep_nb[k] = (flux_random_uncert_nb_wd_u_star[i][j][k]) / tot_sum_nb
                uncert_random_norm_each_timestep_mass[k] = (flux_random_uncert_mass_wd_u_star[i][j][k]) / tot_sum_mass

            uncert_cuadrado=(flux_random_uncert_nb_wd_u_star[i][j])**2
            uncert_cuadrado_sum=uncert_cuadrado.sum()
            uncert_cuadrado_sum_sqrt=np.sqrt(uncert_cuadrado_sum)
            uncert_cuadrado_sum_sqrt_dividedN=(uncert_cuadrado_sum_sqrt/uncert_cuadrado[5].count())/dlogd
            flux_random_uncert_nb_wd_u_star_avg_int.append(uncert_cuadrado_sum_sqrt_dividedN)

            uncert_cuadrado_norm=(uncert_random_norm_each_timestep_nb)**2
            uncert_cuadrado_sum_norm=uncert_cuadrado_norm.sum()
            uncert_cuadrado_sum_sqrt_norm=np.sqrt(uncert_cuadrado_sum_norm)
            uncert_cuadrado_sum_sqrt_dividedN_norm=(uncert_cuadrado_sum_sqrt_norm/uncert_cuadrado_norm[5].count())/dlogd
            flux_random_uncert_nb_wd_u_star_avg_int_norm.append(uncert_cuadrado_sum_sqrt_dividedN_norm)

            uncert_cuadrado2 = (flux_random_uncert_mass_wd_u_star[i][j]) ** 2
            uncert_cuadrado_sum2 = uncert_cuadrado2.sum()
            uncert_cuadrado_sum_sqrt2 = np.sqrt(uncert_cuadrado_sum2)
            uncert_cuadrado_sum_sqrt_dividedN2 = (uncert_cuadrado_sum_sqrt2 / uncert_cuadrado2[5].count())/dlogd
            flux_random_uncert_mass_wd_u_star_avg_int.append(uncert_cuadrado_sum_sqrt_dividedN2)

            uncert_cuadrado2_norm = (uncert_random_norm_each_timestep_mass) ** 2
            uncert_cuadrado_sum2_norm = uncert_cuadrado2_norm.sum()
            uncert_cuadrado_sum_sqrt2_norm = np.sqrt(uncert_cuadrado_sum2_norm)
            uncert_cuadrado_sum_sqrt_dividedN2_norm = (uncert_cuadrado_sum_sqrt2_norm / uncert_cuadrado2_norm[5].count())/dlogd
            flux_random_uncert_mass_wd_u_star_avg_int_norm.append(uncert_cuadrado_sum_sqrt_dividedN2_norm)

            nb_samples_int.append(uncert_cuadrado2[5].count())

        flux_random_uncert_nb_wd_u_star_avg[i] = pd.DataFrame(flux_random_uncert_nb_wd_u_star_avg_int)
        flux_random_uncert_mass_wd_u_star_avg[i] = pd.DataFrame(flux_random_uncert_mass_wd_u_star_avg_int)
        flux_random_uncert_nb_wd_u_star_avg_norm[i] = pd.DataFrame(flux_random_uncert_nb_wd_u_star_avg_int_norm)
        flux_random_uncert_mass_wd_u_star_avg_norm[i] = pd.DataFrame(flux_random_uncert_mass_wd_u_star_avg_int_norm)

        nb_samples[i]=pd.DataFrame(nb_samples_int)

    return flux_random_uncert_nb_wd_u_star_avg,flux_random_uncert_mass_wd_u_star_avg,flux_random_uncert_nb_wd_u_star_avg_norm,flux_random_uncert_mass_wd_u_star_avg_norm,nb_samples


def flux_uncert_wd_u_star_avg_with_norm(flux_random_uncert_nb_wd_u_sta,flux_random_uncert_nb_norm_wd_u_sta,flux_random_uncert_mass_wd_u_sta,flux_random_uncert_mass_norm_wd_u_sta, limits_sectors, indexes_timestamps,dlogd):
    '''We calculate the mean random uncert. for each interval of friction vel and wind direction sector '''
    # limits_sectors: number of wind sectors
    # indexes_timestamps_u_star: timesteps within each friction velocity interval
    flux_random_uncert_nb_wd_u_star=copy.deepcopy(flux_random_uncert_nb_wd_u_sta)
    flux_random_uncert_mass_wd_u_star=copy.deepcopy(flux_random_uncert_mass_wd_u_sta)
    flux_random_uncert_nb_norm_wd_u_star=copy.deepcopy(flux_random_uncert_nb_norm_wd_u_sta)
    flux_random_uncert_mass_norm_wd_u_star=copy.deepcopy(flux_random_uncert_mass_norm_wd_u_sta)

    flux_random_uncert_nb_wd_u_star_avg = list(range(len(limits_sectors)))
    flux_random_uncert_mass_wd_u_star_avg = list(range(len(limits_sectors)))
    flux_random_uncert_nb_norm_wd_u_star_avg = list(range(len(limits_sectors)))
    flux_random_uncert_mass_norm_wd_u_star_avg = list(range(len(limits_sectors)))
    nb_samples = list(range(len(limits_sectors)))

    for i in range(len(limits_sectors)):
        flux_random_uncert_nb_wd_u_star_avg_int = []
        flux_random_uncert_mass_wd_u_star_avg_int = []
        flux_random_uncert_nb_wd_u_star_avg_int_norm = []
        flux_random_uncert_mass_wd_u_star_avg_int_norm = []
        nb_samples_int = []

        for j in range(len(indexes_timestamps)):
            uncert_cuadrado=(flux_random_uncert_nb_wd_u_star[i][j])**2
            uncert_cuadrado_sum=uncert_cuadrado.sum()
            uncert_cuadrado_sum_sqrt=np.sqrt(uncert_cuadrado_sum)
            uncert_cuadrado_sum_sqrt_dividedN=(uncert_cuadrado_sum_sqrt/uncert_cuadrado[5].count())/dlogd
            flux_random_uncert_nb_wd_u_star_avg_int.append(uncert_cuadrado_sum_sqrt_dividedN)

            uncert_cuadrado_norm=(flux_random_uncert_nb_norm_wd_u_star[i][j])**2
            uncert_cuadrado_sum_norm=uncert_cuadrado_norm.sum()
            uncert_cuadrado_sum_sqrt_norm=np.sqrt(uncert_cuadrado_sum_norm)
            uncert_cuadrado_sum_sqrt_dividedN_norm=(uncert_cuadrado_sum_sqrt_norm/uncert_cuadrado_norm[5].count()) #in the normalization it is already divided by dlogd in previous steps
            flux_random_uncert_nb_wd_u_star_avg_int_norm.append(uncert_cuadrado_sum_sqrt_dividedN_norm)

            uncert_cuadrado2 = (flux_random_uncert_mass_wd_u_star[i][j]) ** 2
            uncert_cuadrado_sum2 = uncert_cuadrado2.sum()
            uncert_cuadrado_sum_sqrt2 = np.sqrt(uncert_cuadrado_sum2)
            uncert_cuadrado_sum_sqrt_dividedN2 = (uncert_cuadrado_sum_sqrt2 / uncert_cuadrado2[5].count())/dlogd
            flux_random_uncert_mass_wd_u_star_avg_int.append(uncert_cuadrado_sum_sqrt_dividedN2)

            uncert_cuadrado2_norm = (flux_random_uncert_mass_norm_wd_u_star[i][j]) ** 2
            uncert_cuadrado_sum2_norm = uncert_cuadrado2_norm.sum()
            uncert_cuadrado_sum_sqrt2_norm = np.sqrt(uncert_cuadrado_sum2_norm)
            uncert_cuadrado_sum_sqrt_dividedN2_norm = (uncert_cuadrado_sum_sqrt2_norm / uncert_cuadrado2_norm[5].count()) #in the normalization it is already divided by dlogd in previous steps
            flux_random_uncert_mass_wd_u_star_avg_int_norm.append(uncert_cuadrado_sum_sqrt_dividedN2_norm)

            nb_samples_int.append(uncert_cuadrado2[5].count())

        flux_random_uncert_nb_wd_u_star_avg[i] = pd.DataFrame(flux_random_uncert_nb_wd_u_star_avg_int)
        flux_random_uncert_mass_wd_u_star_avg[i] = pd.DataFrame(flux_random_uncert_mass_wd_u_star_avg_int)
        flux_random_uncert_nb_norm_wd_u_star_avg[i] = pd.DataFrame(flux_random_uncert_nb_wd_u_star_avg_int_norm)
        flux_random_uncert_mass_norm_wd_u_star_avg[i] = pd.DataFrame(flux_random_uncert_mass_wd_u_star_avg_int_norm)

        nb_samples[i]=pd.DataFrame(nb_samples_int)

    return flux_random_uncert_nb_wd_u_star_avg,flux_random_uncert_mass_wd_u_star_avg,flux_random_uncert_nb_norm_wd_u_star_avg,flux_random_uncert_mass_norm_wd_u_star_avg,nb_samples


def flux_uncert_wd_u_star_avg2(flux_random_uncert_nb_wd_u_sta,flux_random_uncert_mass_wd_u_sta, limits_sectors, indexes_timestamps,dlogd):
    '''We calculate the mean random uncert. for each interval of friction vel and wind direction sector '''
    # limits_sectors: number of wind sectors
    # indexes_timestamps_u_star: timesteps within each friction velocity interval
    flux_random_uncert_nb_wd_u_star=copy.deepcopy(flux_random_uncert_nb_wd_u_sta)
    flux_random_uncert_mass_wd_u_star=copy.deepcopy(flux_random_uncert_mass_wd_u_sta)

    flux_random_uncert_nb_wd_u_star_avg = list(range(len(limits_sectors)))
    flux_random_uncert_mass_wd_u_star_avg = list(range(len(limits_sectors)))
    nb_samples = list(range(len(limits_sectors)))

    for i in range(len(limits_sectors)):
        flux_random_uncert_nb_wd_u_star_avg_int = []
        flux_random_uncert_mass_wd_u_star_avg_int = []
        nb_samples_int = []

        for j in range(len(indexes_timestamps)):
            uncert_cuadrado=(flux_random_uncert_nb_wd_u_star[i][j])**2
            uncert_cuadrado_sum=uncert_cuadrado.sum()
            uncert_cuadrado_sum_sqrt=np.sqrt(uncert_cuadrado_sum)
            uncert_cuadrado_sum_sqrt_dividedN=(uncert_cuadrado_sum_sqrt/uncert_cuadrado[5].count())/dlogd
            flux_random_uncert_nb_wd_u_star_avg_int.append(uncert_cuadrado_sum_sqrt_dividedN)

            uncert_cuadrado2 = (flux_random_uncert_mass_wd_u_star[i][j]) ** 2
            uncert_cuadrado_sum2 = uncert_cuadrado2.sum()
            uncert_cuadrado_sum_sqrt2 = np.sqrt(uncert_cuadrado_sum2)
            uncert_cuadrado_sum_sqrt_dividedN2 = (uncert_cuadrado_sum_sqrt2 / uncert_cuadrado2[5].count())/dlogd
            flux_random_uncert_mass_wd_u_star_avg_int.append(uncert_cuadrado_sum_sqrt_dividedN2)

            nb_samples_int.append(uncert_cuadrado2[5].count())

        flux_random_uncert_nb_wd_u_star_avg[i] = pd.DataFrame(flux_random_uncert_nb_wd_u_star_avg_int)
        flux_random_uncert_mass_wd_u_star_avg[i] = pd.DataFrame(flux_random_uncert_mass_wd_u_star_avg_int)

        nb_samples[i]=pd.DataFrame(nb_samples_int)

    return flux_random_uncert_nb_wd_u_star_avg,flux_random_uncert_mass_wd_u_star_avg,nb_samples


def flux_uncert_wd_u_star_avg_norm(flux_random_uncert_nb_wd_u_star_avg_dlog,flux_random_uncert_mass_wd_u_star_avg_dlog,F_diffusive_nb_wd_u_star_avg_dlog,F_diffusive_mass_wd_u_star_avg_dlog,F_diffusive_nb_wd_u_star_avg_dlogd_nor,F_diffusive_mass_wd_u_star_avg_dlogd_nor):
    '''We calculate the mean random uncert. for each interval of friction vel and wind direction sector '''
    # limits_sectors: number of wind sectors
    # indexes_timestamps_u_star: timesteps within each friction velocity interval
    flux_random_uncert_nb_wd_u_star_avg_dlogd=copy.deepcopy(flux_random_uncert_nb_wd_u_star_avg_dlog)
    flux_random_uncert_mass_wd_u_star_avg_dlogd=copy.deepcopy(flux_random_uncert_mass_wd_u_star_avg_dlog)
    F_diffusive_nb_wd_u_star_avg_dlogd=copy.deepcopy(F_diffusive_nb_wd_u_star_avg_dlog)
    F_diffusive_mass_wd_u_star_avg_dlogd=copy.deepcopy(F_diffusive_mass_wd_u_star_avg_dlog)
    F_diffusive_nb_wd_u_star_avg_dlogd_norm=copy.deepcopy(F_diffusive_nb_wd_u_star_avg_dlogd_nor)
    F_diffusive_mass_wd_u_star_avg_dlogd_norm=copy.deepcopy(F_diffusive_mass_wd_u_star_avg_dlogd_nor)

    flux_random_uncert_nb_wd_u_star_avg_dlogd_norm = list(range(len(flux_random_uncert_nb_wd_u_star_avg_dlogd)))
    flux_random_uncert_mass_wd_u_star_avg_dlogd_norm = list(range(len(flux_random_uncert_nb_wd_u_star_avg_dlogd)))

    for i in range(len(flux_random_uncert_nb_wd_u_star_avg_dlogd)):
        flux_random_uncert_nb_wd_u_star_avg_dlogd_norm[i]=(flux_random_uncert_nb_wd_u_star_avg_dlogd[i]/F_diffusive_nb_wd_u_star_avg_dlogd[i])*(F_diffusive_nb_wd_u_star_avg_dlogd_norm[i])
        flux_random_uncert_mass_wd_u_star_avg_dlogd_norm[i]=(flux_random_uncert_mass_wd_u_star_avg_dlogd[i]/F_diffusive_mass_wd_u_star_avg_dlogd[i])*(F_diffusive_mass_wd_u_star_avg_dlogd_norm[i])

    return flux_random_uncert_nb_wd_u_star_avg_dlogd_norm,flux_random_uncert_mass_wd_u_star_avg_dlogd_norm



def flux_uncert_syst_wd_u_star_avg(flux_syst_uncert_nb_wd_u_sta,flux_syst_uncert_mass_wd_u_sta, limits_sectors, indexes_timestamps,dlogd):
    '''We calculate the mean systematic uncert. for each interval of friction vel and wind direction sector '''
    # limits_sectors: number of wind sectors
    # indexes_timestamps_u_star: timesteps within each friction velocity interval
    flux_syst_uncert_nb_wd_u_star=copy.deepcopy(flux_syst_uncert_nb_wd_u_sta)
    flux_syst_uncert_mass_wd_u_star=copy.deepcopy(flux_syst_uncert_mass_wd_u_sta)

    flux_syst_uncert_nb_wd_u_star_avg = list(range(len(limits_sectors)))
    flux_syst_uncert_mass_wd_u_star_avg = list(range(len(limits_sectors)))
    flux_syst_uncert_nb_wd_u_star_avg_norm = list(range(len(limits_sectors)))
    flux_syst_uncert_mass_wd_u_star_avg_norm = list(range(len(limits_sectors)))
    nb_samples = list(range(len(limits_sectors)))

    for i in range(len(limits_sectors)):
        flux_syst_uncert_nb_wd_u_star_avg_int = []
        flux_syst_uncert_mass_wd_u_star_avg_int = []
        flux_syst_uncert_nb_wd_u_star_avg_int_norm = []
        flux_syst_uncert_mass_wd_u_star_avg_int_norm = []
        nb_samples_int = []

        for j in range(len(indexes_timestamps)):
            tot_sum_nb = (flux_syst_uncert_nb_wd_u_star[i][j]).sum(axis=1)
            uncert_syst_norm_each_timestep_nb = pd.DataFrame()
            tot_sum_mass = (flux_syst_uncert_mass_wd_u_star[i][j]).sum(axis=1)
            uncert_syst_norm_each_timestep_mass = pd.DataFrame()
            for k in flux_syst_uncert_nb_wd_u_star[i][j].columns:
                uncert_syst_norm_each_timestep_nb[k] = (flux_syst_uncert_nb_wd_u_star[i][j][k]) / tot_sum_nb
                uncert_syst_norm_each_timestep_mass[k] = (flux_syst_uncert_mass_wd_u_star[i][j][k]) / tot_sum_mass

            uncert_sum=(flux_syst_uncert_nb_wd_u_star[i][j]).sum()
            uncert_sum_dividedN=(uncert_sum/flux_syst_uncert_nb_wd_u_star[i][j][5].count())/dlogd
            flux_syst_uncert_nb_wd_u_star_avg_int.append(uncert_sum_dividedN)
            uncert_sum_norm=(uncert_syst_norm_each_timestep_nb).sum()
            uncert_sum_dividedN_norm=(uncert_sum_norm/flux_syst_uncert_nb_wd_u_star[i][j][5].count())/dlogd
            flux_syst_uncert_nb_wd_u_star_avg_int_norm.append(uncert_sum_dividedN_norm)

            uncert_sum2=(flux_syst_uncert_mass_wd_u_star[i][j]).sum()
            uncert_sum_dividedN2=(uncert_sum2/flux_syst_uncert_mass_wd_u_star[i][j][5].count())/dlogd
            flux_syst_uncert_mass_wd_u_star_avg_int.append(uncert_sum_dividedN2)
            uncert_sum_norm2=(uncert_syst_norm_each_timestep_mass).sum()
            uncert_sum_dividedN_norm2=(uncert_sum_norm2/flux_syst_uncert_mass_wd_u_star[i][j][5].count())/dlogd
            flux_syst_uncert_mass_wd_u_star_avg_int_norm.append(uncert_sum_dividedN_norm2)
            nb_samples_int.append(flux_syst_uncert_nb_wd_u_star[i][j][5].count())

        flux_syst_uncert_nb_wd_u_star_avg[i] = pd.DataFrame(flux_syst_uncert_nb_wd_u_star_avg_int)
        flux_syst_uncert_mass_wd_u_star_avg[i] = pd.DataFrame(flux_syst_uncert_mass_wd_u_star_avg_int)
        flux_syst_uncert_nb_wd_u_star_avg_norm[i] = pd.DataFrame(flux_syst_uncert_nb_wd_u_star_avg_int_norm)
        flux_syst_uncert_mass_wd_u_star_avg_norm[i] = pd.DataFrame(flux_syst_uncert_mass_wd_u_star_avg_int_norm)
        nb_samples[i]=pd.DataFrame(nb_samples_int)

    return flux_syst_uncert_nb_wd_u_star_avg,flux_syst_uncert_mass_wd_u_star_avg,flux_syst_uncert_nb_wd_u_star_avg_norm,flux_syst_uncert_mass_wd_u_star_avg_norm,nb_samples

def flux_total_uncert_wd_u_star_avg(flux_syst_uncert_nb_wd_u_star_av,flux_random_uncert_nb_wd_u_star_av,flux_syst_uncert_nb_wd_u_star_avg_nor,flux_random_uncert_nb_wd_u_star_avg_nor,flux_syst_uncert_mass_wd_u_star_av,flux_random_uncert_mass_wd_u_star_av,flux_syst_uncert_mass_wd_u_star_avg_nor,flux_random_uncert_mass_wd_u_star_avg_nor):
    '''We calculate the combination of two uncertainties as np.sqrt (uncert1^2+uncert2^2)'''
    # limits_sectors: number of wind sectors
    # indexes_timestamps_u_star: timesteps within each friction velocity interval
    flux_syst_uncert_nb_wd_u_star_avg=copy.deepcopy(flux_syst_uncert_nb_wd_u_star_av)
    flux_random_uncert_nb_wd_u_star_avg=copy.deepcopy(flux_random_uncert_nb_wd_u_star_av)
    flux_syst_uncert_nb_wd_u_star_avg_norm=copy.deepcopy(flux_syst_uncert_nb_wd_u_star_avg_nor)
    flux_random_uncert_nb_wd_u_star_avg_norm=copy.deepcopy(flux_random_uncert_nb_wd_u_star_avg_nor)

    flux_syst_uncert_mass_wd_u_star_avg = copy.deepcopy(flux_syst_uncert_mass_wd_u_star_av)
    flux_random_uncert_mass_wd_u_star_avg = copy.deepcopy(flux_random_uncert_mass_wd_u_star_av)
    flux_syst_uncert_mass_wd_u_star_avg_norm = copy.deepcopy(flux_syst_uncert_mass_wd_u_star_avg_nor)
    flux_random_uncert_mass_wd_u_star_avg_norm = copy.deepcopy(flux_random_uncert_mass_wd_u_star_avg_nor)

    total_uncert_nb = list(range(len(flux_syst_uncert_nb_wd_u_star_avg)))
    total_uncert_nb_norm = list(range(len(flux_syst_uncert_nb_wd_u_star_avg)))
    total_uncert_mass = list(range(len(flux_syst_uncert_mass_wd_u_star_avg)))
    total_uncert_mass_norm = list(range(len(flux_syst_uncert_mass_wd_u_star_avg)))

    for i in range(len(flux_syst_uncert_nb_wd_u_star_avg)):
        total_uncert_nb[i]=np.sqrt((flux_syst_uncert_nb_wd_u_star_avg[i]**2).add(flux_random_uncert_nb_wd_u_star_avg[i]**2, fill_value=0))
        total_uncert_nb_norm[i] = np.sqrt((flux_syst_uncert_nb_wd_u_star_avg_norm[i]**2).add(flux_random_uncert_nb_wd_u_star_avg_norm[i]**2, fill_value=0))
        total_uncert_mass[i]=np.sqrt((flux_syst_uncert_mass_wd_u_star_avg[i]**2).add(flux_random_uncert_mass_wd_u_star_avg[i]**2, fill_value=0))
        total_uncert_mass_norm[i] = np.sqrt((flux_syst_uncert_mass_wd_u_star_avg_norm[i]**2).add(flux_random_uncert_mass_wd_u_star_avg_norm[i]**2, fill_value=0))

    return total_uncert_nb,total_uncert_nb_norm,total_uncert_mass,total_uncert_mass_norm


def all_flux_avg(F_diffusive_n, dlogd, lower_limit_PSD_bin,upper_limit_PSD_bin,type_val,
                              only_normalization, last_col,lower_limit_PSD,upper_limit_PSD):

    #type_val can be 'positive','negative','all' this is to select in diffusive flux the type of values with which we want to calculate the mean
    F_diffusive_nb=copy.deepcopy(F_diffusive_n)

    F_diffusive_nb_avg_dlogd = list(range(len(limits_sectors)))
    se_F_diffusive_nb__avg_dlogd = list(range(len(limits_sectors)))
    F_diffusive_nb_avg_dlogd_norm_lim = list(range(len(limits_sectors)))
    se_F_diffusive_nb_avg_dlogd_norm_lim = list(range(len(limits_sectors)))
    nb_samples=list(range(len(limits_sectors)))
    for j in range(len(F_diffusive_nb)):
        if type_val == 'positive':
            F_diffusive_nb[i][j] = F_diffusive_nb_wd_u_star[i][j][F_diffusive_nb_wd_u_star[i][j] > 0]
        elif type_val == 'negative':
            F_diffusive_nb_wd_u_star[i][j] = F_diffusive_nb_wd_u_star[i][j][F_diffusive_nb_wd_u_star[i][j] < 0]

    for i in range(len(limits_sectors)):
        F_diffusive_nb_wd_u_star_avg_dlogd_int = []
        se_F_diffusive_nb_wd_u_star_avg_dlogd_int = []
        nb_samples_used_int=[]

        for j in range(len(F_diffusive_nb)):
            if type_val=='positive':
                F_diffusive_nb_wd_u_star[i][j]=F_diffusive_nb_wd_u_star[i][j][F_diffusive_nb_wd_u_star[i][j]>0]
            elif type_val=='negative':
                F_diffusive_nb_wd_u_star[i][j] = F_diffusive_nb_wd_u_star[i][j][F_diffusive_nb_wd_u_star[i][j]<0]

            F_diffusive_nb_wd_u_star_avg_dlogd1, F_diffusive_nb_wd_u_star_avg_dlogd_norm1,estandar_error_dlogd,estandar_error_dlogd_norm,nb_samples_used = PSD_mean(
                F_diffusive_nb_wd_u_star[i][j], dlogd,'','', only_normalization=False, last_col=True,
                lower_limit_PSD=False,upper_limit_PSD=False)
            F_diffusive_nb_wd_u_star_avg_dlogd_int.append(F_diffusive_nb_wd_u_star_avg_dlogd1)
            se_F_diffusive_nb_wd_u_star_avg_dlogd_int.append(estandar_error_dlogd)
            nb_samples_used_int.append(nb_samples_used)


        F_diffusive_nb_wd_u_star_avg_dlogd[i] = pd.DataFrame(F_diffusive_nb_wd_u_star_avg_dlogd_int)
        se_F_diffusive_nb_wd_u_star_avg_dlogd[i] = pd.DataFrame(se_F_diffusive_nb_wd_u_star_avg_dlogd_int)

        F_diffusive_nb_wd_u_star_avg_dlogd_for_norm = copy.deepcopy(F_diffusive_nb_wd_u_star_avg_dlogd[i])

        if lower_limit_PSD == True:
            # Sometimes we want to calculate the PSD mormalized without taking into account the finner mode
            # We consider finner mode until bin7 included diam_min=0.33 and diam_max=0.36 microns
            F_diffusive_nb_wd_u_star_avg_dlogd_for_norm.iloc[:, 0:lower_limit_PSD_bin] = np.nan

        if upper_limit_PSD == True:
            # Sometimes we want to calculate the PSD normalized until certain size
            F_diffusive_nb_wd_u_star_avg_dlogd_for_norm.iloc[:, upper_limit_PSD_bin:] = np.nan

        tot_sum = F_diffusive_nb_wd_u_star_avg_dlogd_for_norm.sum(axis=1)
        F_diffusive_nb_wd_u_star_avg_norm_each_int_u_star = pd.DataFrame()
        for l in F_diffusive_nb_wd_u_star_avg_dlogd_for_norm.columns:
            F_diffusive_nb_wd_u_star_avg_norm_each_int_u_star[l] = (F_diffusive_nb_wd_u_star_avg_dlogd_for_norm[l] / tot_sum)

        F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim[i] = F_diffusive_nb_wd_u_star_avg_norm_each_int_u_star / dlogd
        prueba=copy.deepcopy(F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim[i])
        prueba.iloc[:,:]=np.nan
        se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim[i] = prueba
        nb_samples[i]=pd.DataFrame(nb_samples_used_int)

    return F_diffusive_nb_wd_u_star_avg_dlogd, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim,se_F_diffusive_nb_wd_u_star_avg_dlogd,se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim,nb_samples


def flux_u_star_or_zeta_avg(F_diffusive_nb_u_sta, dlogd, lower_limit_PSD_bin,upper_limit_PSD_bin,indexes_timestamps,type_val,
                              lower_limit_PSD,upper_limit_PSD):
    '''We calculate the mean PSD associated at each wind interval and in each friction velocity range or zeta range'''
    #type_val can be 'positive','negative','all' this is to select in diffusive flux the type of values with which we want to calculate the mean
    F_diffusive_nb_u_star=copy.deepcopy(F_diffusive_nb_u_sta)

    F_diffusive_nb_u_star_avg_dlogd = []
    se_F_diffusive_nb_u_star_avg_dlogd = []
    nb_samples=[]

    for j in range(len(indexes_timestamps)):
        if type_val=='positive':
            F_diffusive_nb_u_star[j]=F_diffusive_nb_u_star[j][F_diffusive_nb_u_star[j]>0]
        elif type_val=='negative':
            F_diffusive_nb_u_star[j] = F_diffusive_nb_u_star[j][F_diffusive_nb_u_star[j]<0]

        F_diffusive_nb_u_star_avg_dlogd1, F_diffusive_nb_u_star_avg_dlogd_norm1,estandar_error_dlogd,estandar_error_dlogd_norm,nb_samples_used = PSD_mean(
            F_diffusive_nb_u_star[j], dlogd,'','', only_normalization=False, last_col=True,
            lower_limit_PSD=False,upper_limit_PSD=False)
        F_diffusive_nb_u_star_avg_dlogd.append(F_diffusive_nb_u_star_avg_dlogd1)
        se_F_diffusive_nb_u_star_avg_dlogd.append(estandar_error_dlogd)
        nb_samples.append(nb_samples_used)


    F_diffusive_nb_u_star_avg_dlogd = pd.DataFrame(F_diffusive_nb_u_star_avg_dlogd)
    se_F_diffusive_nb_u_star_avg_dlogd= pd.DataFrame(se_F_diffusive_nb_u_star_avg_dlogd)
    nb_samples=pd.DataFrame(nb_samples)
    F_diffusive_nb_u_star_avg_dlogd_for_norm = copy.deepcopy(F_diffusive_nb_u_star_avg_dlogd)

    if lower_limit_PSD == True:
        # Sometimes we want to calculate the PSD mormalized without taking into account the finner mode
        # We consider finner mode until bin7 included diam_min=0.33 and diam_max=0.36 microns
        F_diffusive_nb_u_star_avg_dlogd_for_norm.iloc[:, 0:lower_limit_PSD_bin] = np.nan

    if upper_limit_PSD == True:
        # Sometimes we want to calculate the PSD normalized until certain size
        F_diffusive_nb_u_star_avg_dlogd_for_norm.iloc[:, upper_limit_PSD_bin:] = np.nan

    tot_sum = F_diffusive_nb_u_star_avg_dlogd_for_norm.sum(axis=1)
    F_diffusive_nb_u_star_avg_norm_each_int_u_star = pd.DataFrame()
    for l in F_diffusive_nb_u_star_avg_dlogd_for_norm.columns:
        F_diffusive_nb_u_star_avg_norm_each_int_u_star[l] = (F_diffusive_nb_u_star_avg_dlogd_for_norm[l] / tot_sum)

    F_diffusive_nb_u_star_avg_dlogd_norm_lim = F_diffusive_nb_u_star_avg_norm_each_int_u_star / dlogd
    prueba=copy.deepcopy(F_diffusive_nb_u_star_avg_dlogd_norm_lim)
    prueba.iloc[:,:]=np.nan
    se_F_diffusive_nb_u_star_avg_dlogd_norm_lim = prueba

    return F_diffusive_nb_u_star_avg_dlogd, F_diffusive_nb_u_star_avg_dlogd_norm_lim,se_F_diffusive_nb_u_star_avg_dlogd,se_F_diffusive_nb_u_star_avg_dlogd_norm_lim,nb_samples


def flux_wd_u_star_or_zeta_avg(F_diffusive_nb_wd_u_sta, dlogd, lower_limit_PSD_bin,upper_limit_PSD_bin,limits_sectors, indexes_timestamps,type_val,
                              only_normalization, last_col,lower_limit_PSD,upper_limit_PSD):
    '''We calculate the mean PSD associated at each wind interval and in each friction velocity range or zeta range'''
    #type_val can be 'positive','negative','all' this is to select in diffusive flux the type of values with which we want to calculate the mean
    F_diffusive_nb_wd_u_star=copy.deepcopy(F_diffusive_nb_wd_u_sta)

    F_diffusive_nb_wd_u_star_avg_dlogd = list(range(len(limits_sectors)))
    se_F_diffusive_nb_wd_u_star_avg_dlogd = list(range(len(limits_sectors)))
    F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim = list(range(len(limits_sectors)))
    se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim = list(range(len(limits_sectors)))
    nb_samples=list(range(len(limits_sectors)))

    for i in range(len(limits_sectors)):
        F_diffusive_nb_wd_u_star_avg_dlogd_int = []
        se_F_diffusive_nb_wd_u_star_avg_dlogd_int = []
        nb_samples_used_int=[]

        for j in range(len(indexes_timestamps)):
            if type_val=='positive':
                F_diffusive_nb_wd_u_star[i][j]=F_diffusive_nb_wd_u_star[i][j][F_diffusive_nb_wd_u_star[i][j]>0]
            elif type_val=='negative':
                F_diffusive_nb_wd_u_star[i][j] = F_diffusive_nb_wd_u_star[i][j][F_diffusive_nb_wd_u_star[i][j]<0]

            F_diffusive_nb_wd_u_star_avg_dlogd1, F_diffusive_nb_wd_u_star_avg_dlogd_norm1,estandar_error_dlogd,estandar_error_dlogd_norm,nb_samples_used = PSD_mean(
                F_diffusive_nb_wd_u_star[i][j], dlogd,'','', only_normalization=False, last_col=True,
                lower_limit_PSD=False,upper_limit_PSD=False)
            F_diffusive_nb_wd_u_star_avg_dlogd_int.append(F_diffusive_nb_wd_u_star_avg_dlogd1)
            se_F_diffusive_nb_wd_u_star_avg_dlogd_int.append(estandar_error_dlogd)
            nb_samples_used_int.append(nb_samples_used)


        F_diffusive_nb_wd_u_star_avg_dlogd[i] = pd.DataFrame(F_diffusive_nb_wd_u_star_avg_dlogd_int)
        se_F_diffusive_nb_wd_u_star_avg_dlogd[i] = pd.DataFrame(se_F_diffusive_nb_wd_u_star_avg_dlogd_int)

        F_diffusive_nb_wd_u_star_avg_dlogd_for_norm = copy.deepcopy(F_diffusive_nb_wd_u_star_avg_dlogd[i])

        if lower_limit_PSD == True:
            # Sometimes we want to calculate the PSD mormalized without taking into account the finner mode
            # We consider finner mode until bin7 included diam_min=0.33 and diam_max=0.36 microns
            F_diffusive_nb_wd_u_star_avg_dlogd_for_norm.iloc[:, 0:lower_limit_PSD_bin] = np.nan

        if upper_limit_PSD == True:
            # Sometimes we want to calculate the PSD normalized until certain size
            F_diffusive_nb_wd_u_star_avg_dlogd_for_norm.iloc[:, upper_limit_PSD_bin:] = np.nan

        tot_sum = F_diffusive_nb_wd_u_star_avg_dlogd_for_norm.sum(axis=1)
        F_diffusive_nb_wd_u_star_avg_norm_each_int_u_star = pd.DataFrame()
        for l in F_diffusive_nb_wd_u_star_avg_dlogd_for_norm.columns:
            F_diffusive_nb_wd_u_star_avg_norm_each_int_u_star[l] = (F_diffusive_nb_wd_u_star_avg_dlogd_for_norm[l] / tot_sum)

        F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim[i] = F_diffusive_nb_wd_u_star_avg_norm_each_int_u_star / dlogd
        se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim[i]=(F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim[i]*(se_F_diffusive_nb_wd_u_star_avg_dlogd[i]*100/F_diffusive_nb_wd_u_star_avg_dlogd[i]))/100
        nb_samples[i]=pd.DataFrame(nb_samples_used_int)

    return F_diffusive_nb_wd_u_star_avg_dlogd, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim,se_F_diffusive_nb_wd_u_star_avg_dlogd,se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim,nb_samples


def psd_wd_u_star_zeta_avg(psd_dataframe_upper_wd_u_star_zet, dlogd, lower_limit_PSD_bin,upper_limit_PSD_bin,limits_wind_sectors, indexes_timestamps_u_star,indexes_timestamps_zeta,upper_limit_PSD):
    '''We calculate the mean PSD associated at each wind interval and in each friction velocity range or zeta range'''
    #type_val can be 'positive','negative','all' this is to select in diffusive flux the type of values with which we want to calculate the mean
    psd_dataframe_upper_wd_u_star_zeta=copy.deepcopy(psd_dataframe_upper_wd_u_star_zet)

    psd_dataframe_upper_wd_u_star_zeta_avg_dlogd = list(range(len(limits_wind_sectors)))
    psd_dataframe_upper_wd_u_star_zeta_avg_dlogd_norm = list(range(len(limits_wind_sectors)))
    psd_dataframe_upper_wd_u_star_zeta_avg_dlogd_norm_lim = list(range(len(limits_wind_sectors)))
    standard_error_wd_u_star_zeta_avg_dlogd = list(range(len(limits_wind_sectors)))
    standard_error_wd_u_star_zeta_avg_dlogd_norm = list(range(len(limits_wind_sectors)))
    standard_error_wd_u_star_zeta_avg_dlogd_norm_lim = list(range(len(limits_wind_sectors)))
    nb_samples=list(range(len(limits_wind_sectors)))

    for i in range(len(limits_wind_sectors)):
        psd_dataframe_upper_wd_u_star_zeta_avg_dlogd_int = list(range(len(indexes_timestamps_u_star)))
        psd_dataframe_upper_wd_u_star_zeta_avg_dlogd_norm_int = list(range(len(indexes_timestamps_u_star)))
        psd_dataframe_upper_wd_u_star_zeta_avg_dlogd_norm_int_lim = list(range(len(indexes_timestamps_u_star)))
        standard_error_wd_u_star_zeta_avg_dlogd_int = list(range(len(indexes_timestamps_u_star)))
        standard_error_wd_u_star_zeta_avg_dlogd_norm_int = list(range(len(indexes_timestamps_u_star)))
        standard_error_wd_u_star_zeta_avg_dlogd_norm_int_lim = list(range(len(indexes_timestamps_u_star)))
        nb_samples_int=list(range(len(indexes_timestamps_u_star)))

        for j in range(len(indexes_timestamps_u_star)):
            psd_dataframe_upper_wd_u_star_zeta_avg_dlogd_int_zeta = []
            psd_dataframe_upper_wd_u_star_zeta_norm_avg_dlogd_int_zeta = []
            psd_dataframe_upper_wd_u_star_zeta_norm_lim_avg_dlogd_int_zeta = []
            standard_error_wd_u_star_zeta_avg_dlogd_int_zeta = []
            standard_error_wd_u_star_zeta_norm_avg_dlogd_int_zeta = []
            standard_error_wd_u_star_zeta_norm_lim_avg_dlogd_int_zeta = []
            nb_samples_int_zeta=[]
            for k in range(len(indexes_timestamps_zeta)):
                psd_dataframe_upper_wd_u_star_zeta_avg_dlogd1, psd_dataframe_upper_wd_u_star_zeta_avg_dlogd_norm1,standard_error_wd_u_star_zeta_avg_dlogd1,standard_error_wd_u_star_zeta_avg_dlogd_norm1,nb_samples_used = PSD_mean(
                    psd_dataframe_upper_wd_u_star_zeta[i][j][k], dlogd,'','', only_normalization=False, last_col=True,
                    lower_limit_PSD=False,upper_limit_PSD=False)
                psd_dataframe_upper_wd_u_star_zeta_avg_dlogd1_lim, psd_dataframe_upper_wd_u_star_zeta_avg_dlogd_norm1_lim,estandar_error,standard_error_wd_u_star_zeta_avg_dlogd_norm1_lim,nb_samples_used = PSD_mean(
                    psd_dataframe_upper_wd_u_star_zeta[i][j][k], dlogd,lower_limit_PSD_bin,upper_limit_PSD_bin, only_normalization=False, last_col=True, lower_limit_PSD=True,upper_limit_PSD=upper_limit_PSD)

                psd_dataframe_upper_wd_u_star_zeta_avg_dlogd_int_zeta.append(psd_dataframe_upper_wd_u_star_zeta_avg_dlogd1)
                psd_dataframe_upper_wd_u_star_zeta_norm_avg_dlogd_int_zeta.append(psd_dataframe_upper_wd_u_star_zeta_avg_dlogd_norm1)
                psd_dataframe_upper_wd_u_star_zeta_norm_lim_avg_dlogd_int_zeta.append(psd_dataframe_upper_wd_u_star_zeta_avg_dlogd_norm1_lim)
                standard_error_wd_u_star_zeta_avg_dlogd_int_zeta.append(standard_error_wd_u_star_zeta_avg_dlogd1)
                standard_error_wd_u_star_zeta_norm_avg_dlogd_int_zeta.append(standard_error_wd_u_star_zeta_avg_dlogd_norm1)
                standard_error_wd_u_star_zeta_norm_lim_avg_dlogd_int_zeta.append(standard_error_wd_u_star_zeta_avg_dlogd_norm1_lim)
                nb_samples_int_zeta.append(nb_samples_used)
            psd_dataframe_upper_wd_u_star_zeta_avg_dlogd_int[j] = pd.DataFrame(psd_dataframe_upper_wd_u_star_zeta_avg_dlogd_int_zeta)
            psd_dataframe_upper_wd_u_star_zeta_avg_dlogd_norm_int[j] = pd.DataFrame(
                psd_dataframe_upper_wd_u_star_zeta_norm_avg_dlogd_int_zeta)
            psd_dataframe_upper_wd_u_star_zeta_avg_dlogd_norm_int_lim[j] = pd.DataFrame(
                psd_dataframe_upper_wd_u_star_zeta_norm_lim_avg_dlogd_int_zeta)
            standard_error_wd_u_star_zeta_avg_dlogd_int[j] = pd.DataFrame(standard_error_wd_u_star_zeta_avg_dlogd_int_zeta)
            standard_error_wd_u_star_zeta_avg_dlogd_norm_int[j] = pd.DataFrame(
                standard_error_wd_u_star_zeta_norm_avg_dlogd_int_zeta)
            standard_error_wd_u_star_zeta_avg_dlogd_norm_int_lim[j] = pd.DataFrame(
                standard_error_wd_u_star_zeta_norm_lim_avg_dlogd_int_zeta)
            nb_samples_int[j]=pd.Dataframe(nb_samples_int_zeta)

        psd_dataframe_upper_wd_u_star_zeta_avg_dlogd[i]=psd_dataframe_upper_wd_u_star_zeta_avg_dlogd_int
        psd_dataframe_upper_wd_u_star_zeta_avg_dlogd_norm[i]=psd_dataframe_upper_wd_u_star_zeta_avg_dlogd_norm_int
        psd_dataframe_upper_wd_u_star_zeta_avg_dlogd_norm_lim[i]=psd_dataframe_upper_wd_u_star_zeta_avg_dlogd_norm_int_lim
        standard_error_wd_u_star_zeta_avg_dlogd[i]=standard_error_wd_u_star_zeta_avg_dlogd_int
        standard_error_wd_u_star_zeta_avg_dlogd_norm[i]=standard_error_wd_u_star_zeta_avg_dlogd_norm_int
        standard_error_wd_u_star_zeta_avg_dlogd_norm_lim[i]=standard_error_wd_u_star_zeta_avg_dlogd_norm_int_lim
        nb_samples[i]=nb_samples_int

    return psd_dataframe_upper_wd_u_star_zeta_avg_dlogd, psd_dataframe_upper_wd_u_star_zeta_avg_dlogd_norm, psd_dataframe_upper_wd_u_star_zeta_avg_dlogd_norm_lim,standard_error_wd_u_star_zeta_avg_dlogd,standard_error_wd_u_star_zeta_avg_dlogd_norm,standard_error_wd_u_star_zeta_avg_dlogd_norm_lim,nb_samples


def flux_wd_u_star_zeta_avg(F_diffusive_nb_wd_u_star_zet,dlogd,limit_PSD_bin,indexes_timestamps_zeta, limits_wind_sectors,
                            indexes_timestamps_u_star,type_val):

    F_diffusive_nb_wd_u_star_zeta=copy.deepcopy(F_diffusive_nb_wd_u_star_zet)

    F_diffusive_nb_wd_u_star_zeta_avg_dlogd = list(range(len(limits_wind_sectors)))
    F_diffusive_nb_wd_u_star_zeta_avg_dlogd_norm_lim = list(range(len(limits_wind_sectors)))
    nb_samples=list(range(len(limits_wind_sectors)))
    for i in range(len(limits_wind_sectors)):
        F_diffusive_nb_wd_u_star_zeta_avg_dlogd_int_u_star=list(range(len(indexes_timestamps_u_star)))
        F_diffusive_nb_wd_u_star_zeta_avg_dlogd_norm_lim_int_u_star=list(range(len(indexes_timestamps_u_star)))
        nb_samples_int_u_star=list(range(len(indexes_timestamps_u_star)))
        for j in range(len(indexes_timestamps_u_star)):
            F_diffusive_nb_wd_u_star_zeta_avg_dlogd_int_zeta = []
            nb_samples_int_zeta = []
            for k in range(len(indexes_timestamps_zeta)):
                if type_val=='positive':
                    F_diffusive_nb_wd_u_star_zeta[i][j][k]=F_diffusive_nb_wd_u_star_zeta[i][j][k][F_diffusive_nb_wd_u_star_zeta[i][j][k]>0]
                elif type_val=='negative':
                    F_diffusive_nb_wd_u_star_zeta[i][j][k] = F_diffusive_nb_wd_u_star_zeta[i][j][k][F_diffusive_nb_wd_u_star_zeta[i][j][k]<0]

                F_diffusive_nb_wd_u_star_avg_dlogd1, F_diffusive_nb_wd_u_star_avg_dlogd_norm1,estandar_error_dlogd,estandar_error_dlogd_norm, nb_samples_used = PSD_mean(
                    F_diffusive_nb_wd_u_star_zeta[i][j][k], dlogd,'','', only_normalization=False, last_col=True,
                    lower_limit_PSD=False,upper_limit_PSD=False)
                F_diffusive_nb_wd_u_star_zeta_avg_dlogd_int_zeta.append(F_diffusive_nb_wd_u_star_avg_dlogd1)
                nb_samples_int_zeta.append(nb_samples_used)

            F_diffusive_nb_wd_u_star_zeta_avg_dlogd_int_u_star[j]=pd.DataFrame(F_diffusive_nb_wd_u_star_zeta_avg_dlogd_int_zeta)
            nb_samples_int_u_star[j]=pd.Dataframe(nb_samples_int_zeta)
            F_diffusive_nb_wd_u_star_zeta_avg_dlogd_for_norm = copy.deepcopy(F_diffusive_nb_wd_u_star_zeta_avg_dlogd_int_u_star[j])
            F_diffusive_nb_wd_u_star_zeta_avg_dlogd_for_norm.iloc[:, 0:limit_PSD_bin] = np.nan

            tot_sum = F_diffusive_nb_wd_u_star_zeta_avg_dlogd_for_norm.sum(axis=1)
            F_diffusive_nb_wd_u_star_zeta_avg_norm_each_int_u_star = pd.DataFrame()
            for l in F_diffusive_nb_wd_u_star_zeta_avg_dlogd_for_norm.columns:
                F_diffusive_nb_wd_u_star_zeta_avg_norm_each_int_u_star[l] = (F_diffusive_nb_wd_u_star_zeta_avg_dlogd_for_norm[l] / tot_sum)

            F_diffusive_nb_wd_u_star_zeta_avg_dlogd_norm_lim_int_u_star[j] = F_diffusive_nb_wd_u_star_zeta_avg_norm_each_int_u_star / dlogd


        F_diffusive_nb_wd_u_star_zeta_avg_dlogd[i]=F_diffusive_nb_wd_u_star_zeta_avg_dlogd_int_u_star
        F_diffusive_nb_wd_u_star_zeta_avg_dlogd_norm_lim[i]=F_diffusive_nb_wd_u_star_zeta_avg_dlogd_norm_lim_int_u_star
        nb_samples[i]=nb_samples_int_u_star

    return F_diffusive_nb_wd_u_star_zeta_avg_dlogd, F_diffusive_nb_wd_u_star_zeta_avg_dlogd_norm_lim, nb_samples


def PSD_mean(dust_fluxes_above_threshold, dlogd,lower_limit_PSD_bin,upper_limit_PSD_bin,only_normalization,last_col,lower_limit_PSD,upper_limit_PSD):
    '''Average -->Mean of the PSD divided by dlogd and normalized'''
    #only_normalization=True means we select the PSD of a specific timestep or several timesteps and in that case we only want to calculate their normalized PSD
    #only_normalization=False means we first calculate the mean of some PSD of different timesteps and then we normalize
    #lower_limit_PSD_bin: number of the bin from which we want to normalize the PSD (this is to avoid the finner mode)
    #Examples lower_limit_PSD_bin= 8 We start normalizing from the interval 0.36-0.39 micras (included)
    #lower_limit_PSD_bin=9 We start normalizing from the interval 0.39-0.42 micras (included)
    #lower_limit_PSD_bin=10 We start normalizing from the interval 0.42-0.45 micras (included)
    #lower_limit_PSD_bin=11 We start normalizing from the interval 0.45-0.48 micras (included)
    #lower_limit_PSD_bin=12 We start normalizing from the interval 0.48-0.52 micras (included)

    #Examples upper_limit_PSD_bin= 54 We cut for the normalization size intervals above certain value
    #upper_limit_PSD_bin=54 We stop normalizing from the interval 9.30572-10 micras micras (last included)
    #lower_limit_PSD_bin=55 We start normalizing from the interval 10-10.74 micras (last included)

    ######TAKE CARE!!!! We remove the last column because it contains the total amount 'Cn' or 'Cn_mass'

    #In order to do not modify the original dataframe we work in a copy of this dataframe
    dust_fluxes_above_threshold=dust_fluxes_above_threshold.copy()

    if len(dust_fluxes_above_threshold.shape)>1: #dataframe with several PSD
        if last_col == True:
            i=dust_fluxes_above_threshold.shape[1]-1
        else:
            i=dust_fluxes_above_threshold.shape[1]
        dust_fluxes_above_threshold = dust_fluxes_above_threshold.iloc[:, 0:i]
        # We use the dust_fluxes_above_threshold to make the normalization specifying the lower and upper limits and be sure we cut the
        # bins we don't want to use for the normalization
        # but we then extend the normalization for the whole size range
        dust_fluxes_above_threshold_complete = dust_fluxes_above_threshold.copy()
        if lower_limit_PSD == True:
            # Sometimes we want to calculate the PSD normalized without taking into account the finner mode
            dust_fluxes_above_threshold.iloc[:, 0:lower_limit_PSD_bin] = np.nan
        if upper_limit_PSD == True:
            # Sometimes we want to calculate the PSD normalized until certain size
            dust_fluxes_above_threshold.iloc[:, upper_limit_PSD_bin:] = np.nan

    else: ##only one PSD
        if last_col == True:
            i=dust_fluxes_above_threshold.shape[0]-1
        else:
            i=dust_fluxes_above_threshold.shape[0]
        dust_fluxes_above_threshold = dust_fluxes_above_threshold.iloc[0:i]
        # We use the dust_fluxes_above_threshold to make the normalization specifying the lower and upper limits and be sure we cut the
        # bins we don't want to use for the normalization
        # but we then extend the normalization for the whole size range
        dust_fluxes_above_threshold_complete = dust_fluxes_above_threshold.copy()
        if lower_limit_PSD == True:
            # Sometimes we want to calculate the PSD mormalized without taking into account the finner mode
            # We consider finner mode until bin7 included diam_min=0.33 and diam_max=0.36 microns
            dust_fluxes_above_threshold.iloc[0:lower_limit_PSD_bin] = np.nan
        if upper_limit_PSD == True:
            # Sometimes we want to calculate the PSD normalized until certain size
            dust_fluxes_above_threshold.iloc[upper_limit_PSD_bin:] = np.nan

    if only_normalization==False:
        #Before doing the mean of all timesteps we normalize each timestep
        tot_sum = dust_fluxes_above_threshold.sum(axis=1)
        dust_fluxes_above_threshold_norm_each_timestep=pd.DataFrame()
        for j in dust_fluxes_above_threshold.columns:
            dust_fluxes_above_threshold_norm_each_timestep[j] = (dust_fluxes_above_threshold_complete[j] / tot_sum)
        dust_fluxes_above_threshold_avg = dust_fluxes_above_threshold_complete.mean(axis=0)
        dust_fluxes_above_threshold_avg_norm = dust_fluxes_above_threshold_norm_each_timestep.mean(axis=0)
        s=round(dust_fluxes_above_threshold.shape[1] / 2) #this is to select a column in which count the number of non nan values
        estandar_error = (dust_fluxes_above_threshold_complete.std(axis=0))/math.sqrt((dust_fluxes_above_threshold_complete.iloc[:,s]).count()) #std is dividing by N-1 by default take care because if you use np.std is divided N by default
        estandar_error_norm = (dust_fluxes_above_threshold_norm_each_timestep.std(axis=0)) / math.sqrt((
            dust_fluxes_above_threshold_norm_each_timestep.iloc[:,
            s]).count()) # std is dividing by N-1 by default take care because if you use np.std is divided N by default
        #I chose 20 arbitrary because is in the middle of the PSD and will not be affected by cuts in the normalization
        nb_samples_used=(dust_fluxes_above_threshold_complete.iloc[:,s]).count()

        dust_fluxes_above_threshold_avg_dlogd = dust_fluxes_above_threshold_avg / dlogd
        estandar_error_dlogd = estandar_error/ dlogd
        estandar_error_dlogd_norm = estandar_error_norm / dlogd
        dust_fluxes_above_threshold_avg_dlogd_norm = dust_fluxes_above_threshold_avg_norm / dlogd
    else:
        #We only want to normalize not doing the mean
        dust_fluxes_above_threshold_avg_dlogd = dust_fluxes_above_threshold_complete / dlogd
        estandar_error_dlogd=np.nan
        estandar_error_dlogd_norm=np.nan
        nb_samples_used=np.nan
        if dust_fluxes_above_threshold.shape[0]==i: #Only one PSD
            dust_fluxes_above_threshold_avg_dlogd_norm = (dust_fluxes_above_threshold_complete/dust_fluxes_above_threshold.sum())/dlogd
        else: #there are different PSDs
            dust_fluxes_above_threshold_avg_dlogd_norm = pd.DataFrame()
            avg_sum = dust_fluxes_above_threshold.sum(axis=1)
            for j in dust_fluxes_above_threshold_avg_dlogd.columns:
                dust_fluxes_above_threshold_avg_dlogd_norm[j] = (dust_fluxes_above_threshold_complete[j]/avg_sum)/dlogd[j]

    return dust_fluxes_above_threshold_avg_dlogd, dust_fluxes_above_threshold_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm,nb_samples_used

def PSD_mean_sylv(dust_fluxes_above_threshold, dlogd,lower_limit_PSD_bin,upper_limit_PSD_bin,only_normalization,last_col,lower_limit_PSD,upper_limit_PSD):
    '''Average -->Mean of the PSD divided by dlogd and normalized'''
    #only_normalization=True means we select the PSD of a specific timestep or several timesteps and in that case we only want to calculate their normalized PSD
    #only_normalization=False means we first calculate the mean of some PSD of different timesteps and then we normalize
    #lower_limit_PSD_bin: number of the bin from which we want to normalize the PSD (this is to avoid the finner mode)
    #Examples lower_limit_PSD_bin= 8 We start normalizing from the interval 0.36-0.39 micras (included)
    #lower_limit_PSD_bin=9 We start normalizing from the interval 0.39-0.42 micras (included)
    #lower_limit_PSD_bin=10 We start normalizing from the interval 0.42-0.45 micras (included)
    #lower_limit_PSD_bin=11 We start normalizing from the interval 0.45-0.48 micras (included)
    #lower_limit_PSD_bin=12 We start normalizing from the interval 0.48-0.52 micras (included)

    #Examples upper_limit_PSD_bin= 54 We cut for the normalization size intervals above certain value
    #upper_limit_PSD_bin=54 We stop normalizing from the interval 9.30572-10 micras micras (last included)
    #lower_limit_PSD_bin=55 We start normalizing from the interval 10-10.74 micras (last included)

    ######TAKE CARE!!!! We remove the last column because it contains the total amount 'Cn' or 'Cn_mass'

    #In order to do not modify the original dataframe we work in a copy of this dataframe
    dust_fluxes_above_threshold=dust_fluxes_above_threshold.copy()

    if len(dust_fluxes_above_threshold.shape)>1: #dataframe with several PSD
        if last_col == True:
            i=dust_fluxes_above_threshold.shape[1]-1
        else:
            i=dust_fluxes_above_threshold.shape[1]
        dust_fluxes_above_threshold = dust_fluxes_above_threshold.iloc[:, 0:i]
        if lower_limit_PSD == True:
            # Sometimes we want to calculate the PSD normalized without taking into account the finner mode
            dust_fluxes_above_threshold.iloc[:, 0:lower_limit_PSD_bin] = np.nan
        if upper_limit_PSD == True:
            # Sometimes we want to calculate the PSD normalized until certain size
            dust_fluxes_above_threshold.iloc[:, upper_limit_PSD_bin:] = np.nan

    else: ##only one PSD
        if last_col == True:
            i=dust_fluxes_above_threshold.shape[0]-1
        else:
            i=dust_fluxes_above_threshold.shape[0]
        dust_fluxes_above_threshold = dust_fluxes_above_threshold.iloc[0:i]
        if lower_limit_PSD == True:
            # Sometimes we want to calculate the PSD mormalized without taking into account the finner mode
            # We consider finner mode until bin7 included diam_min=0.33 and diam_max=0.36 microns
            dust_fluxes_above_threshold.iloc[0:lower_limit_PSD_bin] = np.nan
        if upper_limit_PSD == True:
            # Sometimes we want to calculate the PSD normalized until certain size
            dust_fluxes_above_threshold.iloc[upper_limit_PSD_bin:] = np.nan

    if only_normalization==False:
        #Before doing the mean of all timesteps we normalize each timestep
        tot_sum = dust_fluxes_above_threshold.sum(axis=1)
        dust_fluxes_above_threshold_norm_each_timestep=pd.DataFrame()
        for i in dust_fluxes_above_threshold.columns:
            dust_fluxes_above_threshold_norm_each_timestep[i] = (dust_fluxes_above_threshold[i] / tot_sum)
        dust_fluxes_above_threshold_avg = dust_fluxes_above_threshold.mean(axis=0)
        dust_fluxes_above_threshold_avg_norm=dust_fluxes_above_threshold.mean(axis=0)/(dust_fluxes_above_threshold.mean(axis=0)).sum()
        s=round(dust_fluxes_above_threshold.shape[1] / 2) #this is to select a column in which count the number of non nan values
        estandar_error = (dust_fluxes_above_threshold.std(axis=0))/math.sqrt((dust_fluxes_above_threshold.iloc[:,s]).count()) #std is dividing by N-1 by default take care because if you use np.std is divided N by default
        estandar_error_norm = (dust_fluxes_above_threshold_norm_each_timestep.std(axis=0)) / math.sqrt((
            dust_fluxes_above_threshold_norm_each_timestep.iloc[:,
            s]).count()) # std is dividing by N-1 by default take care because if you use np.std is divided N by default
        #I chose 20 arbitrary because is in the middle of the PSD and will not be affected by cuts in the normalization
        nb_samples_used=(dust_fluxes_above_threshold.iloc[:,s]).count()

        dust_fluxes_above_threshold_avg_dlogd = dust_fluxes_above_threshold_avg / dlogd
        estandar_error_dlogd = estandar_error/ dlogd
        estandar_error_dlogd_norm = estandar_error_norm / dlogd
        dust_fluxes_above_threshold_avg_dlogd_norm = dust_fluxes_above_threshold_avg_norm / dlogd
    else:
        #We only want to normalize not doing the mean
        dust_fluxes_above_threshold_avg_dlogd = dust_fluxes_above_threshold / dlogd
        estandar_error_dlogd=np.nan
        estandar_error_dlogd_norm=np.nan
        nb_samples_used=np.nan
        if dust_fluxes_above_threshold.shape[0]==i:
            dust_fluxes_above_threshold_avg_dlogd_norm = (dust_fluxes_above_threshold/dust_fluxes_above_threshold.sum())/dlogd
        else:
            dust_fluxes_above_threshold_avg_dlogd_norm = pd.DataFrame()
            avg_sum = dust_fluxes_above_threshold.sum(axis=1)
            for i in dust_fluxes_above_threshold_avg_dlogd.columns:
                dust_fluxes_above_threshold_avg_dlogd_norm[i] = (dust_fluxes_above_threshold[i]/avg_sum)/dlogd[i]
    return dust_fluxes_above_threshold_avg_dlogd, dust_fluxes_above_threshold_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm,nb_samples_used


###Median
def PSD_median(dust_fluxes_above_threshold, dlogd,last_col=True):
    #last_col=True means dust_fluxes_above_threshold dataframe contains a last column calle 'Cn' or 'Cn_mass' with total amounts
    #last_col=False there is not column called 'Cn' or 'Cn_mass'
    if last_col == True:
        i=dust_fluxes_above_threshold.shape[1]-1
    else:
        i=dust_fluxes_above_threshold.shape[1]
    dust_fluxes_above_threshold_median = dust_fluxes_above_threshold.iloc[:,0:i].median(axis=0)
    dust_fluxes_above_threshold_median_dlogd = dust_fluxes_above_threshold_median / dlogd
    dust_fluxes_above_threshold_median_dlogd_norm = (dust_fluxes_above_threshold_median/dust_fluxes_above_threshold_median.sum())/dlogd
    return dust_fluxes_above_threshold_median_dlogd, dust_fluxes_above_threshold_median_dlogd_norm

###Percentile 10
def PSD_P10(dust_fluxes_above_threshold, dlogd,last_col=True):
    #last_col=True means dust_fluxes_above_threshold dataframe contains a last column calle 'Cn' or 'Cn_mass' with total amounts
    #last_col=False there is not column called 'Cn' or 'Cn_mass'
    if last_col == True:
        i=dust_fluxes_above_threshold.shape[1]-1
    else:
        i=dust_fluxes_above_threshold.shape[1]
    dust_fluxes_above_threshold_p10 = dust_fluxes_above_threshold.iloc[:, 0:i].quantile(0.1, axis=0)
    dust_fluxes_above_threshold_p10_dlogd = dust_fluxes_above_threshold_p10 / dlogd
    dust_fluxes_above_threshold_p10_dlogd_norm = (dust_fluxes_above_threshold_p10/dust_fluxes_above_threshold_p10.sum())/dlogd
    return dust_fluxes_above_threshold_p10_dlogd, dust_fluxes_above_threshold_p10_dlogd_norm

###Percentile 90
def PSD_P90(dust_fluxes_above_threshold, dlogd,last_col=True):
    #last_col=True means dust_fluxes_above_threshold dataframe contains a last column calle 'Cn' or 'Cn_mass' with total amounts
    #last_col=False there is not column called 'Cn' or 'Cn_mass'
    if last_col == True:
        i=dust_fluxes_above_threshold.shape[1]-1
    else:
        i=dust_fluxes_above_threshold.shape[1]
    dust_fluxes_above_threshold_p90 = dust_fluxes_above_threshold.iloc[:, 0:i].quantile(0.9, axis=0)
    dust_fluxes_above_threshold_p90_dlogd = dust_fluxes_above_threshold_p90 / dlogd
    dust_fluxes_above_threshold_p90_dlogd_norm = (dust_fluxes_above_threshold_p90/dust_fluxes_above_threshold_p90.sum())/dlogd
    return dust_fluxes_above_threshold_p90_dlogd, dust_fluxes_above_threshold_p90_dlogd_norm

def dN_dlogd_kok2011(x):

    equation=(1 / (2 * x ** 3)) * (1 + math.erf(math.log(x / 3.4) / (math.sqrt(2) * math.log(3)))) * (math.exp(-(x / 12) ** 3))
    return equation

def dM_dlogd_kok2011(x):

    equation=(1/2) * (1 + math.erf(math.log(x / 3.4) / (math.sqrt(2) * math.log(3)))) * (math.exp(-(x / 12) ** 3))
    return equation
