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
    psd_dataframe_mass = pd.DataFrame(index=psd_dataframe.index)
    for idx, i in enumerate(diameters.diam_mean):
        print(i, idx)
        if type_mean_diam =='log_mean':
            i= mean_log_diam[idx]

        psd_dataframe_mass[idx] = (psd_dataframe.iloc[:,idx]).apply(
            lambda x: x * 1 *pow(10, 6)*math.pi * rho * (1 / 6) * ((i * pow(10, -6)) ** 3))

    # We calculate total mass concentration in the selected range (0.18 to 18) or (0.4 to 40)
    psd_dataframe_mass['Cn_mass'] = psd_dataframe_mass.iloc[:, 0:last_col].sum(axis=1)
    return psd_dataframe_mass

def PSD_mean(dust_fluxes_above_threshold, dlogd,specific_timestep):
    '''Average -->Mean of the PSD divided by dlogd and normalized'''
    #specific_timestep=True means we select the PSD of a specific timestep
    #specific_timestep=False means we calculate the mean of some timesteps
    if specific_timestep==False:
        dust_fluxes_above_threshold_avg = dust_fluxes_above_threshold.iloc[:, 0:(dust_fluxes_above_threshold.shape[1])].mean(axis=0)
        dust_fluxes_above_threshold_avg_dlogd = dust_fluxes_above_threshold_avg / dlogd
    else:
        dust_fluxes_above_threshold_avg_dlogd = dust_fluxes_above_threshold / dlogd

    dust_fluxes_above_threshold_avg_dlogd_norm = dust_fluxes_above_threshold_avg_dlogd/dust_fluxes_above_threshold_avg_dlogd.sum()
    return dust_fluxes_above_threshold_avg_dlogd, dust_fluxes_above_threshold_avg_dlogd_norm