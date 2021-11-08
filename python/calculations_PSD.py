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


def PSD_in_mass(psd_dataframe, diameters,type_mean_diam):
    '''We calculate mass in micrograms/m³ from dN (P/cm³) for each interval'''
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
    mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
                np.log(diameters.diam_max) - np.log(diameters.diam_min))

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
    mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
                np.log(diameters.diam_max) - np.log(diameters.diam_min))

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



def PSD_mean(dust_fluxes_above_threshold, dlogd,only_normalization,last_col,limit_PSD):
    '''Average -->Mean of the PSD divided by dlogd and normalized'''
    #only_normalization=True means we select the PSD of a specific timestep or several timesteps and in that case we only want to calculate their normalized PSD
    #only_normalization=False means we first calculate the mean of some PSD of different timesteps and then we normalize
    ######TAKE CARE!!!! We remove the last column because it contains the total amount 'Cn' or 'Cn_mass'

    #In order to do not modify the original dataframe we work in a copy of this dataframe
    dust_fluxes_above_threshold=dust_fluxes_above_threshold.copy()

    if len(dust_fluxes_above_threshold.shape)>1:
        if last_col == True:
            i=dust_fluxes_above_threshold.shape[1]-1
        else:
            i=dust_fluxes_above_threshold.shape[1]
        dust_fluxes_above_threshold = dust_fluxes_above_threshold.iloc[:, 0:i]
        if limit_PSD == True:
            # Sometimes we want to calculate the PSD normalized without taking into account the finner mode
            # We consider finner mode until bin7 included diam_min=0.33 and diam_max=0.36 microns
            dust_fluxes_above_threshold.iloc[:, 0:8] = np.nan
    else:
        if last_col == True:
            i=dust_fluxes_above_threshold.shape[0]-1
        else:
            i=dust_fluxes_above_threshold.shape[0]
        dust_fluxes_above_threshold = dust_fluxes_above_threshold.iloc[0:i]
        if limit_PSD == True:
            # Sometimes we want to calculate the PSD mormalized without taking into account the finner mode
            # We consider finner mode until bin7 included diam_min=0.33 and diam_max=0.36 microns
            dust_fluxes_above_threshold.iloc[0:8] = np.nan

    if only_normalization==False:
        dust_fluxes_above_threshold_avg = dust_fluxes_above_threshold.mean(axis=0)
        dust_fluxes_above_threshold_avg_dlogd = dust_fluxes_above_threshold_avg / dlogd
        dust_fluxes_above_threshold_avg_dlogd_norm = dust_fluxes_above_threshold_avg_dlogd / dust_fluxes_above_threshold_avg_dlogd.sum()
    else:
        dust_fluxes_above_threshold_avg_dlogd = dust_fluxes_above_threshold / dlogd
        if dust_fluxes_above_threshold.shape[0]==i:
            dust_fluxes_above_threshold_avg_dlogd_norm = dust_fluxes_above_threshold_avg_dlogd/dust_fluxes_above_threshold_avg_dlogd.sum()
        else:
            dust_fluxes_above_threshold_avg_dlogd_norm = pd.DataFrame()
            for i in dust_fluxes_above_threshold_avg_dlogd.columns:
                avg_dlogd_sum = dust_fluxes_above_threshold_avg_dlogd.sum(axis=1)
                dust_fluxes_above_threshold_avg_dlogd_norm[i] = dust_fluxes_above_threshold_avg_dlogd[i]/avg_dlogd_sum
    return dust_fluxes_above_threshold_avg_dlogd, dust_fluxes_above_threshold_avg_dlogd_norm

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
    dust_fluxes_above_threshold_median_dlogd_norm = dust_fluxes_above_threshold_median_dlogd/dust_fluxes_above_threshold_median_dlogd.sum()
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
    dust_fluxes_above_threshold_p10_dlogd_norm = dust_fluxes_above_threshold_p10_dlogd/dust_fluxes_above_threshold_p10_dlogd.sum()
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
    dust_fluxes_above_threshold_p90_dlogd_norm = dust_fluxes_above_threshold_p90_dlogd/dust_fluxes_above_threshold_p90_dlogd.sum()
    return dust_fluxes_above_threshold_p90_dlogd, dust_fluxes_above_threshold_p90_dlogd_norm

