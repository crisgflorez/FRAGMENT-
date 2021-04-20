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


def PSD_in_mass(psd_dataframe, diameters):
    #As input we put directly the whole dataframe size_dist_values_FIDAS1
    '''We calculate mass in micrograms/m³ from dN (P/m³) for each interval'''
    #psd_dataframe must contain a column called "Cn" with the total amount of particles

    #We cut our dataframe to remove Cn(last column of size_dist_values_FIDAS1)
    last_col=psd_dataframe.shape[1]-1
    psd_dataframe = psd_dataframe.iloc[:,0:last_col]
    rho = 2.5 * pow(10, 12)  # dust density=2.5g/cm³=2.5*10¹2 microgramos/m³
    print('here')
    psd_dataframe_mass = pd.DataFrame(index=psd_dataframe.index)
    print('there')
    for idx, i in enumerate(diameters.diam_mean):
        print(i, idx)
        psd_dataframe_mass[idx] = (psd_dataframe.iloc[:,idx]).apply(
            lambda x: x * 1 *pow(10, 6)*math.pi * rho * (1 / 6) * ((i * pow(10, -6)) ** 3))

    # We calculate total mass concentration in the selected range (0.18 to 18) or (0.4 to 40)
    psd_dataframe_mass['Cn_mass'] = psd_dataframe_mass.iloc[:, 0:last_col].sum(axis=1)
    return psd_dataframe_mass

def PSD_mean(dust_fluxes_above_threshold, dlogd):
    '''Average -->Mean of the PSD divided by dlogd and normalized'''
    dust_fluxes_above_threshold_avg = dust_fluxes_above_threshold.iloc[:, 0:(dust_fluxes_above_threshold.shape[1])].mean(axis=0)
    dust_fluxes_above_threshold_avg_dlogd = dust_fluxes_above_threshold_avg / dlogd
    dust_fluxes_above_threshold_avg_dlogd_norm = dust_fluxes_above_threshold_avg_dlogd/dust_fluxes_above_threshold_avg_dlogd.sum()
    return dust_fluxes_above_threshold_avg_dlogd, dust_fluxes_above_threshold_avg_dlogd_norm