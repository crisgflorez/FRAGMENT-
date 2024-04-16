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

path_folder = '/home/Earth/cgonzal6/Documents/Cristina/iceland/new_graphs/'
#Fig1: map of the location
#Fig2: time series: temperature, RH, u*, wind direction, concent. Fidas, Welas and SMPS Iceland
#Fig3: PSDs Fidas, Welas and SMPS Iceland
#Fig4: PSDs flux Fidas in number Morocco and Iceland
#Fig5: PSDs flux Fidas in mass Morocco and Iceland
#Fig6: Norm. PSDs flux Fidas with BFT from Kok2011, BFT using soil PSD and soil PSDs
fig2_time_series=False
fig3_concent_PSDs=False
fig4_nb_flux=False
fig5_mass_flux=False
fig6_BFT=False
fig_soil_psds=False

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


####################################We load first the data from the Moroccan campaign########################################################################################
# Specify the path of the file that you want to open
common_path = '/esarchive/scratch/cgonzal6'
# We specify the frequency of the data (for instruments connected to datalogger 1 is always 1S) and the path where we have the netcdf files
Freq = '1S'
dat_nb = 1  # dat_nb=1 refers to datalogger1 and dat_nb=2 refers to datalogger2
##### WIND SPEED ######
path = common_path + '/FRAGMENT_MOROCCO/data_organized/lev1b/2dsonics/wspd.nc'  # Path where it is the wind speed file
wspd = open_datalogger_netcdf(path, Freq, dat_nb)
wspd = wspd.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
##### WIND DIRECTION ######
path = common_path + '/FRAGMENT_MOROCCO/data_organized/lev1b/2dsonics/sdir.nc'  # Path where it is the wind direction file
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
del wind_comp_02, wind_comp_008, wind_comp_004, wind_comp_10, wind_comp_05

# We do a 15-min average
sdir_avg15min = mean_sdir(wind_comp)  # We calculate 15min avg wind direction of 2 sonics

##### FRICTION VELOCITY FROM LAW OF THE WALL METHOD#######
# File used for the first version of the paper sent to the journal
path_u = common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/u_star_law.nc'
u_star_law = open_friction_vel_netcdf(path_u)
u_star_law = u_star_law.replace(-9999, np.nan)
# We open netcdf files of PSD from fidas1_upper and fidas2_lower
# PSD are in particles/cm³
# Specify the path of the file that you want to open
path_lower = [common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190903_111500.nc',
              common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190907_111500.nc']
path_upper = [
    common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190903_111500.nc',
    common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190907_111500.nc']
psd_dataframe_upper = pd.DataFrame()
psd_dataframe_lower = pd.DataFrame()

# We open and combine both files (from 3rd to 7th Sept and from 7th Sept to 1st Oct)
for i in range(len(path_lower)):
    ### We open all the netcdf files of the campaign and save each one in one element of a list (array of arrays)
    psd_dataframe_upper_aux, diameters = open_psd_level2_netcdf(path_upper[i])
    psd_dataframe_lower_aux, diameters = open_psd_level2_netcdf(path_lower[i])
    psd_dataframe_upper = psd_dataframe_upper.append(psd_dataframe_upper_aux)
    psd_dataframe_lower = psd_dataframe_lower.append(psd_dataframe_lower_aux)

del psd_dataframe_upper_aux, psd_dataframe_lower_aux
# We fill the gaps between files with nans
psd_dataframe_upper = psd_dataframe_upper.reindex(
    pd.date_range(start=psd_dataframe_upper.index[0], end=psd_dataframe_upper.index[-1], freq='15min'))
psd_dataframe_lower = psd_dataframe_lower.reindex(
    pd.date_range(start=psd_dataframe_lower.index[0], end=psd_dataframe_lower.index[-1], freq='15min'))

# We replace -9999 values by nans
psd_dataframe_upper = psd_dataframe_upper.replace(-9999, np.nan)
psd_dataframe_lower = psd_dataframe_lower.replace(-9999, np.nan)

# We want the sqrt(dmin*dmax) as diam_mean
diameters['diam_mean'] = np.sqrt(diameters.diam_min * diameters.diam_max)

##For some applications we want to limit the size intervals
# 0.2 to 17.78microns (if  grouping of 2 intervals)
# 0.2 to 19.10microns (if grouping of 3 or 4 intervals or without grouping)
# 10 represents the interval (0.21-0.22) microns
# 73 represents the last interval included is (17.78-19.10) microns
psd_dataframe_upper = psd_dataframe_upper.iloc[:, 10:73]
psd_dataframe_upper = psd_dataframe_upper.T.reset_index(drop=True).T
psd_dataframe_lower = psd_dataframe_lower.iloc[:, 10:73]
psd_dataframe_lower = psd_dataframe_lower.T.reset_index(drop=True).T
diameters = diameters[10:73].reset_index(drop=True)

################# TIME PERIODS FOR FILES FROM DATALOGGER 1 ######################
# We specify the dates to have the same timestamp in all the measurements
# interval_of_study_start = '2019-09-03 11:15:00'
interval_of_study_start = '2019-09-04 00:00:00'
# interval_of_study_end = '2019-09-29 23:45:00'
interval_of_study_end = '2019-10-01 08:00:00'
psd_dataframe_upper = psd_dataframe_upper.loc[interval_of_study_start:interval_of_study_end]
psd_dataframe_lower = psd_dataframe_lower.loc[interval_of_study_start:interval_of_study_end]
sdir_avg15min = sdir_avg15min.loc[interval_of_study_start:interval_of_study_end]
u_star_law = u_star_law.loc[interval_of_study_start:interval_of_study_end]

# We load diffusive fluxes
nb_group_int = 4
# upper_limit_bin=73 if we want to group later by 3 or 4 contiguous bins or without grouping
# when we group by 4 last bin contains 3 original bins instead of 4 due to the total amount of bins
# upper_llimit_bin=72 if we want to group later by 2 contiguous bins
local=False #if local=True I work at home, if local=False paths from BSC
correction_fidasU=True #We correct fidas upper according to lambdas
correction_heavy_1m, cte_uncert, Z0S1, VDDP2_zhang2001, VDDP2_zhang_tuned, F_diffusive_nb, F_diffusive_mass, F_diffusive_nb_without_heavy_correction, F_diffusive_mass_without_heavy_correction, deposition_flux_nb, deposition_flux_mass, a_upper_inst_F, b_upper_inst_F, c_upper_inst_F, C_r_nb_upper_inst_F, C_r_upper_inst_F, F_c_nb, F_c_mass, emitted_flux_nb, emitted_flux_mass, dust_flux_nb_inst_F, dust_flux_mass_inst_F, diameters_fluxes = calculations_dust_fluxes(
    "", correction_fidasU, local, diameters, psd_dataframe_upper, psd_dataframe_lower, method=1, z0_type='instant',
    model='kind', lower_limit_PSD_bin=10, upper_limit_PSD_bin=73, limit_int=True, heavy_corr=False,
    aggreg_int=False, corrected_val=False, friction_vel='law', only_pos_val=False, new_test=False)
# This just to be able to extract VDDP1
dif_percent_conc_nb_pos, dif_percent_conc_nb_neg, correction_heavy, cte_uncert, Z0S12, psd_intermediate_nb2, psd_intermediate_mass2, terminal_vel_avg15min2, VDDP1_sylv, F_diffusive_nb2, F_diffusive_mass2, F_diffusive_nb_without_heavy_correction2, F_diffusive_mass_without_heavy_correction2, deposition_flux_nb2, deposition_flux_mass2, F_c_nb2, F_c_mass2, deposition_flux_nb_dry_dep, deposition_flux_mass_dry_dep, dust_flux_nb_dd2, dust_flux_mass_dd2, diameters2 = calculations_dust_fluxes(
    "", correction_fidasU, local, diameters, psd_dataframe_upper, psd_dataframe_lower, method=2, z0_type='', model='',
    lower_limit_PSD_bin=10, upper_limit_PSD_bin=73,
    limit_int=True, heavy_corr=False, aggreg_int=False, corrected_val=False, friction_vel='law', only_pos_val=False,
    new_test=False)

# For the first paper we use F_diffusive without correction for heavy particle
# For shortening the name I impose the following:
F_diffusive_nb = F_diffusive_nb_without_heavy_correction
F_diffusive_mass = F_diffusive_mass_without_heavy_correction

# We transform psd from number to mass in micrograms/m³
psd_dataframe_upper['Cn'] = psd_dataframe_upper.iloc[:, 0:(psd_dataframe_upper.shape[1])].sum(axis=1, min_count=1)
psd_dataframe_upper_mass = PSD_in_mass(psd_dataframe_upper, diameters, 'log_mean')
psd_dataframe_upper = psd_dataframe_upper * pow(10, 6)  # we transform Particles/cm³ to Particles/m³

psd_dataframe_lower['Cn'] = psd_dataframe_lower.iloc[:, 0:(psd_dataframe_lower.shape[1])].sum(axis=1, min_count=1)
psd_dataframe_lower_mass = PSD_in_mass(psd_dataframe_lower, diameters, 'log_mean')
psd_dataframe_lower = psd_dataframe_lower * pow(10, 6)  # we transform Particles/cm³ to Particles/m³

psd_dataframe_upper_aggregate_mor, psd_dataframe_lower_aggregate_mor, F_diffusive_nb_aggregate_mor,deposition_flux_nb_dry_dep_aggregate_mor, diameters_aggreg_mor = aggregation_intervals(
    psd_dataframe_upper,
    psd_dataframe_lower, F_diffusive_nb,deposition_flux_nb_dry_dep, diameters, nb_group_int, last_col=True,tot='Cn',campaign='Morocco')
psd_dataframe_upper_mass_aggregate_mor, psd_dataframe_lower_mass_aggregate_mor, F_diffusive_mass_aggregate_mor,deposition_flux_mass_dry_dep_aggregate_mor, diameters_aggreg_mor = aggregation_intervals(
    psd_dataframe_upper_mass,
    psd_dataframe_lower_mass, F_diffusive_mass, deposition_flux_mass_dry_dep,diameters, nb_group_int, last_col=True,tot='Cn_mass',campaign='Morocco')

del diameters2
#Bellow 0.25microns the fidas is not efficient. For this reason we delete those values
#in original size bin resolution this means bellow the fourth original bin
# First bin used is (0.255-0.274)microns
t = 3
psd_dataframe_upper.iloc[:, 0:t] = np.nan
psd_dataframe_upper_mass.iloc[:, 0:t] = np.nan
psd_dataframe_lower.iloc[:, 0:t] = np.nan
psd_dataframe_lower_mass.iloc[:, 0:t] = np.nan
#in original size bin resolution this means bellow the second integrated bin
t = 1
psd_dataframe_upper_aggregate_mor.iloc[:, 0:t] = np.nan
psd_dataframe_upper_mass_aggregate_mor.iloc[:, 0:t] = np.nan
psd_dataframe_lower_aggregate_mor.iloc[:, 0:t] = np.nan
psd_dataframe_lower_mass_aggregate_mor.iloc[:, 0:t] = np.nan

# We need to recalculate Cn and Cn_mass because we have deleted the values of bins below 0.26 microns
# In case we integrate intervals we need to calculate Cn and Cn_mass
psd_dataframe_upper['Cn'] = psd_dataframe_upper.iloc[:, 0:(psd_dataframe_upper.shape[1]) - 1].sum(axis=1, min_count=1)
psd_dataframe_upper_mass['Cn_mass'] = psd_dataframe_upper_mass.iloc[:, 0:(psd_dataframe_upper_mass.shape[1]) - 1].sum(
    axis=1, min_count=1)
psd_dataframe_lower['Cn'] = psd_dataframe_lower.iloc[:, 0:(psd_dataframe_lower.shape[1]) - 1].sum(axis=1, min_count=1)
psd_dataframe_lower_mass['Cn_mass'] = psd_dataframe_lower_mass.iloc[:, 0:(psd_dataframe_lower_mass.shape[1]) - 1].sum(
    axis=1, min_count=1)

psd_dataframe_upper_aggregate_mor['Cn'] = psd_dataframe_upper_aggregate_mor.iloc[:, 0:(psd_dataframe_upper_aggregate_mor.shape[1])].sum(axis=1, min_count=1)
psd_dataframe_upper_mass_aggregate_mor['Cn_mass'] = psd_dataframe_upper_mass_aggregate_mor.iloc[:, 0:(psd_dataframe_upper_mass_aggregate_mor.shape[1])].sum(
    axis=1, min_count=1)
psd_dataframe_lower_aggregate_mor['Cn'] = psd_dataframe_lower_aggregate_mor.iloc[:, 0:(psd_dataframe_lower_aggregate_mor.shape[1])].sum(axis=1, min_count=1)
psd_dataframe_lower_mass_aggregate_mor['Cn_mass'] = psd_dataframe_lower_mass_aggregate_mor.iloc[:, 0:(psd_dataframe_lower_mass_aggregate_mor.shape[1])].sum(
    axis=1, min_count=1)
F_diffusive_nb_aggregate_mor['Cn'] = F_diffusive_nb_aggregate_mor.iloc[:, 0:(F_diffusive_nb_aggregate_mor.shape[1])].sum(axis=1, min_count=1)
F_diffusive_mass_aggregate_mor['Cn_mass'] = F_diffusive_mass_aggregate_mor.iloc[:, 0:(F_diffusive_mass_aggregate_mor.shape[1])].sum(axis=1, min_count=1)

# We create new sectors of wind direction only two directions
limits_sectors = [((sdir_avg15min.sdir02 >= 330) & (sdir_avg15min.sdir02 <= 360)) |
                  ((sdir_avg15min.sdir02 >= 0) & (sdir_avg15min.sdir02 < 150)),
                  ((sdir_avg15min.sdir02 >= 150) & (sdir_avg15min.sdir02 < 330))]
limits_sectors_labels = [
    '((sdir_avg15min.sdir02 >= 330) & (sdir_avg15min.sdir02 <= 360))|((sdir_avg15min.sdir02 >= 0) & (sdir_avg15min.sdir02 < 150))',
    '((sdir_avg15min.sdir02 >= 150) & (sdir_avg15min.sdir02 < 330))']

dlogd_morocco = [(math.log(diameters.diam_max.iloc[idx] * pow(10, -6)) - math.log(diameters.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters))]
dlogd_morocco_integ = [(math.log(diameters_aggreg_mor.diam_max.iloc[idx] * pow(10, -6)) - math.log(diameters_aggreg_mor.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters_aggreg_mor))]

# limits with original size bins
lower_limit_PSD_bin_original_mor = 22 #22 refers we start the normalization at 1microns (diam_min)
upper_limit_PSD_bin_original_mor = 63 #63 refers we finish the normalization at 19.10microns.
# In original size bin resolution we do not have the problem of having different number of bins aggrupated in the last integrated bin using the moroccan and icelandic campaigns
# limits with integrated size bins
#we want to limit the PSD below or above a certain bin for the normalization
lower_limit_PSD_bin_integ_mor = 4 #5 refers we start the normalization at 0.86microns (diam min) #4 refers to 0.65microns (diam_min)
upper_limit_PSD_bin_integ_mor = 15 #15 refers we finish the normalization at 15.3992microns (diam max).
# This is the maximum common diameter integrted between morocco and iceland because in morocco we group the last 3 bins and in iceland the last 2 bins


def PSD_morocco_lower_upper_fidas_diff_flux_peru_star(psd_dataframe_lowe, psd_dataframe_lower_mas,
                                                         psd_dataframe_uppe, psd_dataframe_upper_mas, F_diffusive_n,
                                                         F_diffusive_mas, u_star_law, dlogd_morocco,dlogd_morocco_integ,
                                                         type_val_flux, type_val_fidas,rang):
    #This function allows to calculate the mean PSD of lower and upper fidas and diffusive flux for different intervals of friction velocity
    #originally I created different ranges of u* for iceland and morocco but now they are the same. This can be modified
    #type_val_flux == 'only_positive' we impose all the bins above the anthropogenic mode in integrated size bin resolution must be positive
    #type_val_fidas == 'only_as_flux' if we want to use the same data for fidas concent and diffusive flux

    #For this figure we will select only the regular events
    #We will avoid the timetamps corresponding to haboobs
    u_star_la = copy.deepcopy(u_star_law)
    u_star_la.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00'] = np.nan
    u_star_la.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] = np.nan

    psd_dataframe_lower = copy.deepcopy(psd_dataframe_lowe)
    psd_dataframe_lower_mass = copy.deepcopy(psd_dataframe_lower_mas)

    psd_dataframe_upper = copy.deepcopy(psd_dataframe_uppe)
    psd_dataframe_upper_mass = copy.deepcopy(psd_dataframe_upper_mas)

    F_diffusive_nb = copy.deepcopy(F_diffusive_n)
    F_diffusive_mass = copy.deepcopy(F_diffusive_mas)

    psd_dataframe_lower.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00'] = np.nan
    psd_dataframe_lower.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] = np.nan

    psd_dataframe_lower_mass.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00'] = np.nan
    psd_dataframe_lower_mass.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] = np.nan

    F_diffusive_mass.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00'] = np.nan
    F_diffusive_mass.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] = np.nan

    F_diffusive_nb.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00'] = np.nan
    F_diffusive_nb.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] = np.nan

    # We create intervals of friction velocity
    if rang=="iceland":
        u_star_la['intervals'] = pd.cut(u_star_la.u_star_law,
                                        bins=[0.2, 0.3, 0.35, 0.45, 0.55, 0.6, 0.7, 0.8, 0.9]).astype(str)
    else:
        u_star_la['intervals'] = pd.cut(u_star_la.u_star_law,
                                        bins=[0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]).astype(str)

    def timestamps_friction_vel_intervals(u_star_law,range):
        #range can be "morocco" or "iceland"
        if rang=='iceland':
            index_0_005 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.2, 0.3]')[0], 0].index
            index_005_01 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.3, 0.35]')[0], 0].index
            index_01_015 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.35, 0.45]')[0], 0].index
            index_015_02 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.45, 0.55]')[0], 0].index
            index_020_025 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.55, 0.6]')[0], 0].index
            index_025_030 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.6, 0.7]')[0], 0].index
            index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.7, 0.8]')[0], 0].index
            index_035_043 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.8, 0.9]')[0], 0].index
        else:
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

    if type_val_flux == 'only_positive':
        # Diffusive flux per wind direction
        # We want to keep only the PSD which contains positive values in the whole PSD starting from 0.42 microns (mean_diam) integrated bin
        # 0.36 microns (min_diam)
        # Due to the integration of intervals sometimes the vertical flux in number is positive but in mass is negative
        # as mass is porpotional to radius³
        # for this reason we filter these values:
        F_diffusive_nb.loc[
            F_diffusive_mass[(F_diffusive_mass.iloc[:, 2:] <= 0).any(axis=1)].index] = np.nan
        F_diffusive_mass.loc[
            F_diffusive_nb[(F_diffusive_nb.iloc[:, 2:] <= 0).any(axis=1)].index] = np.nan
        # we filter the rest of the negative values
        F_diffusive_nb.loc[
            F_diffusive_nb[(F_diffusive_nb.iloc[:, 2:] <= 0).any(axis=1)].index] = np.nan
        F_diffusive_mass.loc[
            F_diffusive_mass[(F_diffusive_mass.iloc[:, 2:] <= 0).any(axis=1)].index] = np.nan

    if type_val_fidas == 'only_as_flux':
        # We want to use the same data for fidas concent and diffusive flux
        # We remove the psd values in which we do not have a value of diffusive flux
        psd_dataframe_lower.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
        psd_dataframe_lower_mass.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0], :] = np.nan

        psd_dataframe_upper.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
        psd_dataframe_upper_mass.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0], :] = np.nan

    # LOWER FIDAS
    # We merge all the wind directions and separate per friction velocity
    psd_dataframe_lower_u_star, psd_dataframe_lower_mass_u_star = psd_classified_per_interval_ustar(psd_dataframe_lower,
                                                                                                    psd_dataframe_lower_mass,
                                                                                                    indexes_timestamps)
    # Mean PSD per u_star
    # normally we represent the nb concentration in original size bin resolution for this reason we normalize between 22 and 63
    # and mass concentration and diffusive flux in integrated size bins for this reason we normalize between 4 and 15
    psd_dataframe_lower_u_star_avg_dlogd, psd_dataframe_lower_u_star_avg_dlogd_norm, psd_dataframe_lower_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_u_star_avg_dlogd, se_psd_dataframe_lower_u_star_avg_dlogd_norm, se_psd_dataframe_lower_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_u_star = psd_u_star_or_zeta_avg(
        psd_dataframe_lower_u_star, dlogd_morocco, 22, 63, indexes_timestamps,
        upper_limit_PSD=True)

    psd_dataframe_lower_mass_u_star_avg_dlogd, psd_dataframe_lower_mass_u_star_avg_dlogd_norm, psd_dataframe_lower_mass_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_mass_u_star_avg_dlogd, se_psd_dataframe_lower_mass_u_star_avg_dlogd_norm, se_psd_dataframe_lower_mass_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_mass_u_star = psd_u_star_or_zeta_avg(
        psd_dataframe_lower_mass_u_star, dlogd_morocco_integ, 4, 15, indexes_timestamps,
        upper_limit_PSD=True)

    # UPPER FIDAS
    # We merge all the wind directions and separate per friction velocity
    psd_dataframe_upper_u_star, psd_dataframe_upper_mass_u_star = psd_classified_per_interval_ustar(psd_dataframe_upper,
                                                                                                    psd_dataframe_upper_mass,
                                                                                                    indexes_timestamps)
    # Mean PSD per u_star
    psd_dataframe_upper_u_star_avg_dlogd, psd_dataframe_upper_u_star_avg_dlogd_norm, psd_dataframe_upper_u_star_avg_dlogd_norm_lim, se_psd_dataframe_upper_u_star_avg_dlogd, se_psd_dataframe_upper_u_star_avg_dlogd_norm, se_psd_dataframe_upper_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_upper_u_star = psd_u_star_or_zeta_avg(
        psd_dataframe_upper_u_star, dlogd_morocco, 22, 63, indexes_timestamps,
        upper_limit_PSD=True) #By default it limits the lower limit if you introduce a bin number

    psd_dataframe_upper_mass_u_star_avg_dlogd, psd_dataframe_upper_mass_u_star_avg_dlogd_norm, psd_dataframe_upper_mass_u_star_avg_dlogd_norm_lim, se_psd_dataframe_upper_mass_u_star_avg_dlogd, se_psd_dataframe_upper_mass_u_star_avg_dlogd_norm, se_psd_dataframe_upper_mass_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_upper_mass_u_star = psd_u_star_or_zeta_avg(
        psd_dataframe_upper_mass_u_star, dlogd_morocco_integ, 4, 15, indexes_timestamps,
        upper_limit_PSD=True)

    # DIFFUSIVE FLUX
    # We merge all the wind directions and separate per friction velocity
    F_diffusive_nb_u_star, F_diffusive_mass_u_star = psd_classified_per_interval_ustar(F_diffusive_nb, F_diffusive_mass,
                                                                                       indexes_timestamps)

    # Mean PSD per u_star normalizing first each timestamp
    F_diffusive_nb_u_star_avg_dlogd, F_diffusive_nb_u_star_avg_dlogd_norm, F_diffusive_nb_u_star_avg_dlogd_norm_lim, se_F_diffusive_nb_u_star_avg_dlogd, se_F_diffusive_nb_u_star_avg_dlogd_norm, se_F_diffusive_nb_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_nb_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
        F_diffusive_nb_u_star, dlogd_morocco_integ, 4, 15, indexes_timestamps,
        upper_limit_PSD=True)

    F_diffusive_mass_u_star_avg_dlogd, F_diffusive_mass_u_star_avg_dlogd_norm, F_diffusive_mass_u_star_avg_dlogd_norm_lim, se_F_diffusive_mass_u_star_avg_dlogd, se_F_diffusive_mass_u_star_avg_dlogd_norm, se_F_diffusive_mass_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_mass_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
        F_diffusive_mass_u_star, dlogd_morocco_integ, 4, 15, indexes_timestamps,
        upper_limit_PSD=True)

    return psd_dataframe_lower_u_star_avg_dlogd, psd_dataframe_lower_u_star_avg_dlogd_norm, psd_dataframe_lower_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_u_star_avg_dlogd, se_psd_dataframe_lower_u_star_avg_dlogd_norm, se_psd_dataframe_lower_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_u_star,    psd_dataframe_lower_mass_u_star_avg_dlogd, psd_dataframe_lower_mass_u_star_avg_dlogd_norm, psd_dataframe_lower_mass_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_mass_u_star_avg_dlogd, se_psd_dataframe_lower_mass_u_star_avg_dlogd_norm, se_psd_dataframe_lower_mass_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_mass_u_star,    psd_dataframe_upper_u_star_avg_dlogd, psd_dataframe_upper_u_star_avg_dlogd_norm, psd_dataframe_upper_u_star_avg_dlogd_norm_lim, se_psd_dataframe_upper_u_star_avg_dlogd, se_psd_dataframe_upper_u_star_avg_dlogd_norm, se_psd_dataframe_upper_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_upper_u_star,    psd_dataframe_upper_mass_u_star_avg_dlogd, psd_dataframe_upper_mass_u_star_avg_dlogd_norm, psd_dataframe_upper_mass_u_star_avg_dlogd_norm_lim, se_psd_dataframe_upper_mass_u_star_avg_dlogd, se_psd_dataframe_upper_mass_u_star_avg_dlogd_norm, se_psd_dataframe_upper_mass_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_upper_mass_u_star,    F_diffusive_nb_u_star_avg_dlogd, F_diffusive_nb_u_star_avg_dlogd_norm, F_diffusive_nb_u_star_avg_dlogd_norm_lim, se_F_diffusive_nb_u_star_avg_dlogd, se_F_diffusive_nb_u_star_avg_dlogd_norm, se_F_diffusive_nb_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_nb_u_star_avg_dlogd,    F_diffusive_mass_u_star_avg_dlogd, F_diffusive_mass_u_star_avg_dlogd_norm, F_diffusive_mass_u_star_avg_dlogd_norm_lim, se_F_diffusive_mass_u_star_avg_dlogd, se_F_diffusive_mass_u_star_avg_dlogd_norm, se_F_diffusive_mass_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_mass_u_star_avg_dlogd

#normally we represent the nb concentration in original size bin resolution
#and mass concentration and diffusive flux in integrated size bins
#we calculate the mean PSD of lower fidas, upper fidas for different u* intervals during the whole campaign
#We ONLY calculate the mean PSD of diffusive flux during erosion conditions
psd_dataframe_lower_u_star_avg_dlogd, psd_dataframe_lower_u_star_avg_dlogd_norm, psd_dataframe_lower_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_u_star_avg_dlogd, se_psd_dataframe_lower_u_star_avg_dlogd_norm, se_psd_dataframe_lower_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_u_star,    psd_dataframe_lower_mass_u_star_avg_dlogd, psd_dataframe_lower_mass_u_star_avg_dlogd_norm, psd_dataframe_lower_mass_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_mass_u_star_avg_dlogd, se_psd_dataframe_lower_mass_u_star_avg_dlogd_norm, se_psd_dataframe_lower_mass_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_mass_u_star,    psd_dataframe_upper_u_star_avg_dlogd, psd_dataframe_upper_u_star_avg_dlogd_norm, psd_dataframe_upper_u_star_avg_dlogd_norm_lim, se_psd_dataframe_upper_u_star_avg_dlogd, se_psd_dataframe_upper_u_star_avg_dlogd_norm, se_psd_dataframe_upper_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_upper_u_star,    psd_dataframe_upper_mass_u_star_avg_dlogd, psd_dataframe_upper_mass_u_star_avg_dlogd_norm, psd_dataframe_upper_mass_u_star_avg_dlogd_norm_lim, se_psd_dataframe_upper_mass_u_star_avg_dlogd, se_psd_dataframe_upper_mass_u_star_avg_dlogd_norm, se_psd_dataframe_upper_mass_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_upper_mass_u_star,    F_diffusive_nb_u_star_avg_dlogd, F_diffusive_nb_u_star_avg_dlogd_norm, F_diffusive_nb_u_star_avg_dlogd_norm_lim, se_F_diffusive_nb_u_star_avg_dlogd, se_F_diffusive_nb_u_star_avg_dlogd_norm, se_F_diffusive_nb_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_nb_u_star_avg_dlogd,    F_diffusive_mass_u_star_avg_dlogd, F_diffusive_mass_u_star_avg_dlogd_norm, F_diffusive_mass_u_star_avg_dlogd_norm_lim, se_F_diffusive_mass_u_star_avg_dlogd, se_F_diffusive_mass_u_star_avg_dlogd_norm, se_F_diffusive_mass_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_mass_u_star_avg_dlogd=PSD_morocco_lower_upper_fidas_diff_flux_peru_star(
    psd_dataframe_lower, psd_dataframe_lower_mass_aggregate_mor,
     psd_dataframe_upper, psd_dataframe_upper_mass_aggregate_mor, F_diffusive_nb_aggregate_mor,
     F_diffusive_mass_aggregate_mor, u_star_law, dlogd_morocco,dlogd_morocco_integ,
      'only_positive', '',rang='morocco')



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
# We have less values of Q because data finish on 29sept at 23:45h so we add nans until 1oct 8h
Q_avg15min = Q_avg15min.reindex(
    pd.date_range(start=u_star_law_iceland.index[0], end=u_star_law_iceland.index[-1],
                  freq='900s'))  # Filling the gaps with NaN
smch1_avg15min = smch1_avg15min.loc[interval_of_study_start:interval_of_study_end]
smch2_avg15min = smch2_avg15min.loc[interval_of_study_start:interval_of_study_end]
smcv_avg15min = smcv_avg15min.loc[interval_of_study_start:interval_of_study_end]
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


def plot_time_series(u_star_law, t_avg15min, prec, rh005_avg15min, sdir_avg15min, dataframe_15mi,
               dataframe_15min_mas,dataframe_smps, diameters_fidas,diameters_welas,diameters_smps, lab_15min, x, yaxis_log, rel_conc, path_folder):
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
    # We are interested in the common size range between welas and fidas
    #For Fidas this means from the first bin until bin 42 (9.30-10)microns
    #For welas this means from the bin 13 (0.487-0.523)microns until the last one
    dataframe_15min=copy.deepcopy(dataframe_15mi)
    dataframe_15min=dataframe_15min.iloc[:, 0:42]
    dataframe_15min_mass=copy.deepcopy(dataframe_15min_mas)
    dataframe_15min_mass=dataframe_15min_mass.iloc[:, 13:-1]

    dataframe_15min['Cn_mass'] = dataframe_15min.sum(axis=1, min_count=1)
    dataframe_15min_mass['Cn_mass'] = dataframe_15min_mass.sum(axis=1, min_count=1)

    hours, dateFmt, xlocator = type_plot(x)
    plt.rc('ytick', labelsize=25)
    plt.rc('xtick', labelsize=25)
    # yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
    # rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes

    last_col_fidas = dataframe_15min.shape[1] - 1
    last_col_welas = dataframe_15min_mass.shape[1] - 1
    last_col_smps = dataframe_smps.shape[1] - 1
    gs_top = plt.GridSpec(7, 1, hspace=0.07)
    #gs_base = plt.GridSpec(7, 1, hspace=0.26)
    gs_base = plt.GridSpec(7, 1, hspace=0.26, height_ratios=[1, 1, 1, 1.2, 1, 1, 1])

    fig = plt.figure()
    ax_top = fig.add_subplot(gs_top[0, :])  # Need to create the first one to share...
    other_axes_top = [fig.add_subplot(gs_top[i, :], sharex=ax_top) for i in range(1, 4)]
    top_axes = [ax_top] + other_axes_top

    ax_bo = fig.add_subplot(gs_base[4, :])  # Need to create the first one to share...
    other_axes_bo = [fig.add_subplot(gs_base[i, :], sharex=ax_bo) for i in range(5, 7)]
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
    ax7.set_ylim(bottom=0, top=25)
    # ax2.margins(0)
    leg = ax7.legend(framealpha=0.8, frameon=True, borderpad=0.07, fontsize=24, markerscale=10, loc='best', ncol=4)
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

    ax8 = top_axes[1]
    # Subplot temp and relative humidity at 0.5m
    ax9 = ax8.twinx()
    ax9.set_ylabel('RH (%)', fontsize=25)
    ax9.set_yticks(np.linspace(30, 100, 8))
    ax9.set_ylim(30, 100)
    ax9.yaxis.set_minor_locator(AutoMinorLocator(2))
    lns2 = ax9.plot(rh005_avg15min.index, rh005_avg15min['rh005'], label='RH 0.5m', color='#008B00')
    lns1 = ax8.plot(prec.index, prec['prec'], label='Prec. 1m', color='#8B0000')
    lns = lns1 + lns2
    labs = [l.get_label() for l in lns]
    leg = ax8.legend(lns, labs, loc='lower right', borderpad=0.07, fontsize=24, markerscale=10, ncol=2)  # Legend
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    # ax8.set_ylabel('Temperature (º)',fontsize=14)
    plt.rc('ytick', labelsize=13)
    ax8.grid(b=True, which='major', color='k', linestyle='-')
    ax8.grid(b=True, which='minor', color='grey', linestyle='--')
    #ax8.set_yticks(np.linspace(15, 55, 5))
    #ax8.set_ylim(15, 55)
    ax8.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax8.set_xlim(rh005_avg15min.index[0], rh005_avg15min.index[len(rh005_avg15min.index) - 1])
    ax8.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax8.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax8.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    ax6 = top_axes[2]
    # Subplot air temperature
    ax6.plot(u_star_law.index, u_star_law['u_star_law'], color='black')  # color=[0,0.83,1]
    # colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']
    ax6.set_ylim(bottom=0, top=0.8)
    # ax7.set_ylabel('Temperature (º)', fontsize=14)
    # ax9.set_ylim(bottom=15, top=45)
    # ax2.margins(0)
    ax6.grid(b=True, which='major', color='k', linestyle='-')
    ax6.grid(b=True, which='minor', color='grey', linestyle='--')
    ax6.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index) - 1])
    ax6.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax6.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax6.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    ax5 = top_axes[3]
    # Subplot wind direction
    #ax5.plot(sdir_avg15min.index, sdir_avg15min['sdir004'], label='0.4m', color='#8B0000')
    #ax5.plot(sdir_avg15min.index, sdir_avg15min['sdir008'], label='0.8m', color='#EE6A50')
    ax5.plot(sdir_avg15min.index, sdir_avg15min['sdir02'], label='2m', color='black') ##EEC900
    #ax5.plot(sdir_avg15min.index, sdir_avg15min['sdir05'], label='5m', color='#63B8FF')
    #ax5.plot(sdir_avg15min.index, sdir_avg15min['sdir10'], label='10m', color='#00008B')
    # colors: (252 / 255, 209 / 255, 197 / 255), (112 / 255, 160 / 255, 205 / 255), (178 / 255, 178 / 255, 178 / 255), (128 / 255, 205 / 255, 193 / 255),(153 / 255, 0 / 255, 2 / 255)
    # colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']

    # ax5.set_ylabel('Wind (m/s)', fontsize=18)
    ax5.set_ylim(bottom=0, top=360)
    ax5.set_yticks(np.linspace(0, 360, 5))
    # ax2.margins(0)
    leg = ax5.legend(framealpha=0.5, frameon=True, borderpad=0.07, fontsize=24, markerscale=10, loc='lower right', ncol=5)
    leg_lines = leg.get_lines()
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    ax5.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax5.grid(b=True, which='major', color='k', linestyle='-')
    ax5.grid(b=True, which='minor', color='grey', linestyle='--')
    ax5.set_xlim(sdir_avg15min.index[0], sdir_avg15min.index[len(sdir_avg15min.index) - 1])
    ax5.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax5.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax5.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    # ax6 = ax5.twinx()
    # mn, mx = ax5.get_ylim()
    # ax6.set_ylim(mn * 3600 / 1000, mx * 3600 / 1000)
    # ax6.set_yticks(np.linspace(mn, mx * 3600 / 1000, 7))
    # ax6.set_ylabel('Wind (km/h)', fontsize=16)

    # Subplot smps
    ax10 = bottom_axes[0]
    ax10.plot(dataframe_smps.index,
             dataframe_smps['Cn_mass'], label=lab_15min, color='black')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax1.set_ylabel(' Number conc.(# m⁻³)', fontsize=18)
    # ax1.set_ylabel(' Number conc. 0.20-17.78µm (# m⁻³)',fontsize=18)
    ax10.set_yscale('log')
    # ax1.set_ylim(bottom=0, top = 1200)
    ax10.tick_params(axis='both', labelsize=25)
    plt.rc('ytick', labelsize=18)
    plt.rc('xtick', labelsize=18)
    ax10.grid(b=True, which='major', color='k', linestyle='-')
    ax10.grid(b=True, which='minor', color='grey', linestyle='--')
    # ax1.yaxis.set_minor_locator(AutoMinorLocator())

    colors_new_cmap = ['#00008B', '#104E8B', '#436EEE', '#63B8FF', '#76EEC6', '#EEC900', '#CD8162', '#8B5A00',
                       '#8B2323']
    b = []
    for i in colors_new_cmap:
        b.append(mpl.colors.to_hex(i))

    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        'Custom cmap', b, 9)

    ax11 = ax10.twinx()
    CS = ax11.contourf(dataframe_smps.index, diameters_smps.diam_mean, np.transpose(dataframe_smps.iloc[:, 0:last_col_smps]),
                      locator=ticker.LogLocator(), cmap=cmap, alpha=0.5)
    if yaxis_log == True:
        ax11.set_yscale('log')
    p2 = ax11.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.420, p2[2] - p2[0], 0.008])
    cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out', length=1.1, pad=-0.02, labelsize=20)
    cbar.solids.set(alpha=0.8)
    if rel_conc == True:
        cbar.set_label('% Mass concent. per bin between 0.01-0.42µm (%)', fontsize=18, labelpad=-15, y=0.8)
    else:
        cbar.set_label('Mass concent. per bin between 0.01-0.42µm (μgm⁻³)', fontsize=18, labelpad=-15, y=0.8)
    ax11.set_ylabel('$\mathregular{D_i}$ (μm)', fontsize=25)
    ax11.tick_params(axis='both', length=8, labelsize=25)
    ax11.tick_params(axis='both', which='minor', length=5, labelsize=25)
    ax11.set_ylim(0.011, diameters_smps.diam_mean.max())
    leg1 = ax10.legend(frameon=False, fontsize=24, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax10.set_zorder(ax11.get_zorder() + 1)
    ax10.patch.set_visible(False)
    # ax2.add_artist(leg1)
    # leg1.remove()
    ax10.set_xlim(dataframe_15min.index[0], dataframe_15min.index[len(dataframe_15min.index) - 1])
    # ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax10.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax10.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    # Subplot total number particles
    ax1 = bottom_axes[1]
    ax1.plot(dataframe_15min.index,
             dataframe_15min['Cn_mass'], label=lab_15min, color='black')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax1.set_ylabel(' Number conc.(# m⁻³)', f6ntsize=18)
    # ax1.set_ylabel(' Number conc. 0.20-17.78µm (# m⁻³)',fontsize=18)
    ax1.set_yscale('log')
    ax1.set_ylim(bottom=5*10**(-4), top = 10**6)
    ax1.tick_params(axis='both', labelsize=25)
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
        'Custom cmap', b, 6)

    ax2 = ax1.twinx()
    levels=[1e-6,1e-4,1e-2, 1, 1e2,1e4,1e6] # Adjust ticks as needed
    CS = ax2.contourf(dataframe_15min.index, diameters_fidas.iloc[0:42,].diam_mean, np.transpose(dataframe_15min.iloc[:, 0:last_col_fidas]),
                      levels=levels,locator=ticker.LogLocator(), cmap=cmap, alpha=0.5)
    if yaxis_log == True:
        ax2.set_yscale('log')
    p2 = ax2.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.309, p2[2] - p2[0], 0.008])
    cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out', length=1.1, pad=-0.02, labelsize=20)
    cbar.solids.set(alpha=0.8)
    if rel_conc == True:
        cbar.set_label('% Mass concent. per bin between 0.49-10µm (%)', fontsize=18, labelpad=-15, y=0.8)
    else:
        cbar.set_label('Mass concent. per bin between 0.49-10µm (μgm⁻³)', fontsize=18, labelpad=-15, y=0.8)
    ax2.set_ylabel('$\mathregular{D_i}$ (μm)', fontsize=25)
    ax2.tick_params(axis='both', length=8, labelsize=25)
    ax2.tick_params(axis='both', which='minor', length=5, labelsize=25)
    ax2.set_ylim(0.48, 10.01)
    leg1 = ax1.legend(frameon=False, fontsize=24, markerscale=2, loc='best')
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
    ax3 = bottom_axes[2]
    ax3.plot(dataframe_15min_mass.index,
             dataframe_15min_mass['Cn_mass'], label=lab_15min, color='black')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax3.set_ylabel(' Mass conc.(μgm⁻³)', fontsize=18)
    ax3.set_yscale('log')
    ax3.set_ylim(bottom=5*10**(-4), top = 10**6)
    ax3.tick_params(axis='both', labelsize=25)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    # ax1.yaxis.set_minor_locator(AutoMinorLocator())


    ax4 = ax3.twinx()
    levels=[1e-6,1e-4,1e-2, 1, 1e2,1e4,1e6] # Adjust ticks as needed
    CS = ax4.contourf(dataframe_15min_mass.index, diameters_welas.iloc[13:].diam_mean,
                      np.transpose(dataframe_15min_mass.iloc[:, 0:last_col_welas]),levels=levels,
                      locator=ticker.LogLocator(), cmap=cmap, alpha=0.5)
    if yaxis_log == True:
        ax4.set_yscale('log')
    p2 = ax4.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.198, p2[2] - p2[0], 0.008])
    cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out', length=1.1, pad=-0.02, labelsize=20)
    cbar.solids.set(alpha=0.8)
    if rel_conc == True:
        cbar.set_label('% Mass concent. per bin between 0.49-10µm (%)', fontsize=18, labelpad=-15, y=0.8)
    else:
        cbar.set_label('Mass concent. per bin between 0.49-10µm (μgm⁻³)', fontsize=18, labelpad=-15, y=0.8)
    ax4.set_ylabel('$\mathregular{D_i}$ (μm)', fontsize=25)
    ax4.set_ylim(0.48, 10.01)
    ax4.tick_params(axis='both', length=8, labelsize=25)
    ax4.tick_params(axis='both', which='minor', length=5, labelsize=25)
    leg1 = ax3.legend(frameon=False, fontsize=24, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax3.set_zorder(ax4.get_zorder() + 1)
    ax3.patch.set_visible(False)
    ax3.set_xlim(dataframe_15min.index[0], dataframe_15min.index[len(dataframe_15min.index) - 1])
    ax3.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    for index, label in enumerate(ax3.xaxis.get_ticklabels()):
        if index % 2 != 0:
            label.set_visible(False)

    fig.text(0.065, 0.782, 'Temperature (°C)', fontsize=25, rotation=90)
    fig.text(0.06, 0.88, '(a)', fontsize=25)
    fig.text(0.065, 0.69, 'Rain (mm)', fontsize=25, rotation=90)
    fig.text(0.06, 0.766, '(b)', fontsize=25)
    fig.text(0.065, 0.580, 'u$_{*}$ (ms⁻¹)', fontsize=25, rotation=90)
    fig.text(0.06, 0.658, '(c)', fontsize=25)
    fig.text(0.065, 0.468, 'Wind Dir. (°)', fontsize=25, rotation=90)
    fig.text(0.06, 0.547, '(d)', fontsize=25)
    fig.text(0.065, 0.343, 'C$_{SMPS}^m$ (μgm⁻³)', fontsize=25, rotation=90)
    fig.text(0.06, 0.429, '(e)', fontsize=25)
    fig.text(0.065, 0.227, ' C$_{Fidas}^m$ (μgm⁻³)', fontsize=25, rotation=90)
    fig.text(0.06, 0.315, '(f)', fontsize=25)
    fig.text(0.065, 0.113, ' C$_{Welas}^m$ (μgm⁻³)', fontsize=25, rotation=90)
    fig.text(0.06, 0.203, '(g)', fontsize=25)
    fig.tight_layout()
    # fig.set_size_inches(21,23)
    fig.set_size_inches(24, 31)
    name = '/fig02_time_series.png'
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=150)


if fig2_time_series == True:
    plot_time_series(u_star_law_iceland, t_avg15min, prec, rh005_avg15min, sdir_avg15min_iceland, psd_dataframe_lower_15avg_iceland_mass,
               welas1_7_mass,data_smps_mass_15avg, diameters_fidas_iceland,diameters_welas,diameters_smps,  '15min_avg', 2, True, False, path_folder)

# We create new sectors of wind direction only two directions
limits_sectors_iceland = [((sdir_avg15min_iceland.sdir02 >= 330) & (sdir_avg15min_iceland.sdir02 <= 360)) |
                  ((sdir_avg15min_iceland.sdir02 >= 0) & (sdir_avg15min_iceland.sdir02 < 150)),
                  ((sdir_avg15min_iceland.sdir02 >= 150) & (sdir_avg15min_iceland.sdir02 < 330))]
limits_sectors_labels = [
    '((sdir_avg15min.sdir02 >= 330) & (sdir_avg15min.sdir02 <= 360))|((sdir_avg15min.sdir02 >= 0) & (sdir_avg15min.sdir02 < 150))',
    '((sdir_avg15min.sdir02 >= 150) & (sdir_avg15min.sdir02 < 330))']


dlogd_iceland = [(math.log(diameters_fidas_iceland.diam_max.iloc[idx] * pow(10, -6)) - math.log(
    diameters_fidas_iceland.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters_fidas_iceland))]
dlogd_iceland_integ = [(math.log(diameters_aggreg_iceland.diam_max.iloc[idx] * pow(10, -6)) - math.log(
    diameters_aggreg_iceland.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters_aggreg_iceland))]
# limits with original size bins
lower_limit_PSD_bin_original_ice = 10 #10 refers we start the normalization at 1microns (diam_min)
upper_limit_PSD_bin_original_ice = 51#51 refers we finish the normalization at 19.10microns.
# limits with integrated size bins
lower_limit_PSD_bin_integ_ice = 1 #2 refers we start the normalization at 0.86microns (diam min) #1 refers to start at 0.65 (diam_min)
upper_limit_PSD_bin_integ_ice = 12 #12 refers we finish the normalization at 15.3992microns (diam max).
# This is the maximum common diameter integrted between morocco and iceland because in morocco we group the last 3 bins and in iceland the last 2 bins


def mean_diff_flux_iceland(dlogd, sdir_avg15min, F_diffusive_n, F_diffusive_mas, lower_limit_PSD_bin,upper_limit_PSD_bin,upper_limit_PSD,rang,limits_sectors,
                   u_star_law):
    #This function allows to calculate the mean PSD of lower and upper fidas and diffusive flux for different intervals of friction velocity
    # AND for two different wind direction sectors
    #originally I created different ranges of u* for iceland and morocco but now they are the same. This can be modified
    # if norm_as_fidas=True we select only the PSD in which all the bins from 0.421 microns until bin 13: 20.53-27.38 are positive
    # also, for normalization we normalize first each PSD and then we calculate the mean
    u_star_la = copy.deepcopy(u_star_law)

    # We create intervals of friction velocity
    if rang=="iceland":
        u_star_la['intervals'] = pd.cut(u_star_la.u_star_law,
                                        bins=[0.2, 0.3, 0.35, 0.45, 0.55, 0.6, 0.7, 0.8, 0.9]).astype(str)
    else:
        u_star_la['intervals'] = pd.cut(u_star_la.u_star_law,
                                        bins=[0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]).astype(str)

    def timestamps_friction_vel_intervals(u_star_law,rang):
        #range can be "morocco" or "iceland"
        if rang=='iceland':
            index_0_005 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.2, 0.3]')[0], 0].index
            index_005_01 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.3, 0.35]')[0], 0].index
            index_01_015 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.35, 0.45]')[0], 0].index
            index_015_02 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.45, 0.55]')[0], 0].index
            index_020_025 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.55, 0.6]')[0], 0].index
            index_025_030 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.6, 0.7]')[0], 0].index
            index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.7, 0.8]')[0], 0].index
            index_035_043 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.8, 0.9]')[0], 0].index
        else:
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


    # Diffusive flux per wind direction
    # We want to keep only the PSD which contains positive values in the whole PSD starting from 0.65 microns
    # from bin 2: 0.86-1.15 until bin 13: 20.53-27.38 .iloc[:,2:14]
    # from bin 0: 0.487-0.64940 until bin 15: 36.5174-42.16970 .iloc[:,0:16]
    # from bin 1: 0.65-0.87 until bin 13: 20.53-27.38 .iloc[:,1:14]
    F_diffusive_nb.loc[
        F_diffusive_mass[(F_diffusive_mass.iloc[:,1:14] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass.loc[
        F_diffusive_nb[(F_diffusive_nb.iloc[:,1:14] <= 0).any(axis=1)].index] = np.nan
    # we filter the rest of the negative values
    F_diffusive_nb.loc[
        F_diffusive_nb[(F_diffusive_nb.iloc[:,1:14] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass.loc[
        F_diffusive_mass[(F_diffusive_mass.iloc[:,1:14] <= 0).any(axis=1)].index] = np.nan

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

    # We first normalize each PSD per timestamp and then we do the mean and calculate the mean normalized PSD
    # Then we calculate the mean per wind direction and u_star normalizing with the finner mode and without it
    # but first we delete all the PSD in which the total amount of particles is negative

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

#####Mean diffusive flux in integrated size bin resolution.  Normalization in common with Iceland size range from 0.64microns to 15.39 microns
u_star_la_ice,F_diffusive_nb_wd_u_star_iceland_com, F_diffusive_mass_wd_u_star_iceland_com, F_diffusive_nb_wd_u_star_avg_dlogd_iceland_com, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com, se_F_diffusive_nb_wd_u_star_avg_dlogd_iceland_com, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_iceland_com, F_diffusive_mass_wd_u_star_avg_dlogd_iceland_com, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com, se_F_diffusive_mass_wd_u_star_avg_dlogd_iceland_com, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_iceland_com = mean_diff_flux_iceland(
    dlogd_iceland_integ,sdir_avg15min_iceland, F_diffusive_nb_aggregate_iceland, F_diffusive_mass_aggregate_iceland, lower_limit_PSD_bin=1,upper_limit_PSD_bin=12,upper_limit_PSD=True,rang='morocco',limits_sectors=limits_sectors_iceland, u_star_law=u_star_law_iceland)

#We want now to calculate the mean PSDs for concentrations from fidas, welas and smps
def mean_psds_iceland(u_star_law, welas1,psd_dataframe_lowe, psd_dataframe_lower_mas, data_smp,sdir_avg15mi,
               limits_sector, dlogd, type_val_flux, lower_limit_PSD_bin, upper_limit_PSD_bin,rang, same_val_as_flux,same_val_Fidas_and_smps_and_welas,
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
    if rang=="iceland":
        u_star_la['intervals'] = pd.cut(u_star_la.u_star_law,
                                        bins=[0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]).astype(str)
    else:
        u_star_la['intervals'] = pd.cut(u_star_la.u_star_law,
                                        bins=[0.2, 0.3, 0.35, 0.45, 0.55, 0.6, 0.7, 0.8, 0.9]).astype(str)

    psd_dataframe_lower = copy.deepcopy(psd_dataframe_lowe)
    psd_dataframe_lower_mass = copy.deepcopy(psd_dataframe_lower_mas)
    data_smps=copy.deepcopy(data_smp)
    welas = copy.deepcopy(welas1)
    #F_diffusive_nb = copy.deepcopy(F_diffusive_n)
    #F_diffusive_mass = copy.deepcopy(F_diffusive_mas)
    def timestamps_friction_vel_intervals(u_star_law,rang):
        #range can be "morocco" or "iceland"
        if rang=='iceland':
            index_0_005 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.15, 0.2]')[0], 0].index
            index_005_01 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.2, 0.25]')[0], 0].index
            index_01_015 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.25, 0.3]')[0], 0].index
            index_015_02 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.3, 0.4]')[0], 0].index
            index_020_025 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.4, 0.5]')[0], 0].index
            index_025_030 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.5, 0.6]')[0], 0].index
            index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.6, 0.7]')[0], 0].index
            index_035_043 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.7, 0.8]')[0], 0].index
        else:
            index_0_005 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.2, 0.3]')[0], 0].index
            index_005_01 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.3, 0.35]')[0], 0].index
            index_01_015 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.35, 0.45]')[0], 0].index
            index_015_02 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.45, 0.55]')[0], 0].index
            index_020_025 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.55, 0.6]')[0], 0].index
            index_025_030 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.6, 0.7]')[0], 0].index
            index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.7, 0.8]')[0], 0].index
            index_035_043 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.8, 0.9]')[0], 0].index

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

    #if type_val_flux == 'all_bins_positive':
        # We want to keep only the PSD which contains positive values in the whole PSD starting from 0.43 microns
        # from 0.42170 microns (first interval) not grouping
        # Due to the integration of intervals sometimes the vertical flux in number is positive but in mass is negative
        # as mass is porpotional to radius³
        # for this reason we filter these values:
    #    F_diffusive_nb.loc[
    #        F_diffusive_mass[(F_diffusive_mass.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
    #    F_diffusive_mass.loc[
    #        F_diffusive_nb[(F_diffusive_nb.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
        # we filter the rest of the negative values
    #    F_diffusive_nb.loc[
    #        F_diffusive_nb[(F_diffusive_nb.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
    #    F_diffusive_mass.loc[
    #        F_diffusive_mass[(F_diffusive_mass.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan

    #if same_val_as_flux == True:
        # We remove the psd values in which we do not have a value of diffusive flux
    #    psd_dataframe_lower.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
    #    psd_dataframe_lower_mass.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0], :] = np.nan

    if same_val_Fidas_and_smps_and_welas == True:
        # this is because for smps we have a shorter period of measurements than for fidas and welas has also some gaps
        #data_smps=data_smps[data_smps.index.isin(psd_dataframe_lower.index)]

        latest_starting_dataframe = max([data_smps.index[0], psd_dataframe_lower.index[0], welas.index[0]])
        first_ending_dataframe = min([data_smps.index[-1], psd_dataframe_lower.index[-1], welas.index[-1]])
        u_star_la = u_star_la.loc[
                    latest_starting_dataframe: first_ending_dataframe]
        sdir_avg15min = sdir_avg15min.loc[
                    latest_starting_dataframe: first_ending_dataframe]
        welas = welas.loc[
                    latest_starting_dataframe: first_ending_dataframe]
        data_smps = data_smps.loc[
                    latest_starting_dataframe: first_ending_dataframe]
        for i in range(len(limits_sectors)):
            limits_sectors[i] = limits_sectors[i].loc[
                    latest_starting_dataframe: first_ending_dataframe]
        psd_dataframe_lower=psd_dataframe_lower.loc[
                    latest_starting_dataframe: first_ending_dataframe]
        psd_dataframe_lower_mass = psd_dataframe_lower_mass.loc[
                    latest_starting_dataframe: first_ending_dataframe]
        indexes_timestamps = timestamps_friction_vel_intervals(u_star_la,rang)
        psd_dataframe_lower.iloc[data_smps.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
        psd_dataframe_lower_mass.iloc[data_smps.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
        welas.iloc[psd_dataframe_lower.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
        psd_dataframe_lower.iloc[welas.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
        psd_dataframe_lower_mass.iloc[welas.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
        data_smps.iloc[welas.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
        u_star_la.iloc[welas.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
        u_star_la['intervals'].replace({np.nan: 'nan'}, inplace=True)
    else:
        indexes_timestamps = timestamps_friction_vel_intervals(u_star_la,rang)
    # Lower fidas per wind direction whole distribution without cutting anything below or upper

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

###We aggregate by two or three the intervals once the PSD has been transformed to mass
def aggregation_intervals_smps_welas_fidas(data_smps_15av, data_smps_mass_15av,diameters_smps,welas1_,welas1_7_mas,diameters_welas,psd_dataframe_lower_15avg_icelan,psd_dataframe_lower_15avg_iceland_mas,diameters_fidas_iceland,nb_group_int,last_col):
    data_smps_15avg= copy.deepcopy(data_smps_15av)
    data_smps_mass_15avg= copy.deepcopy(data_smps_mass_15av)
    welas1_7= copy.deepcopy(welas1_)
    welas1_7_mass= copy.deepcopy(welas1_7_mas)
    psd_dataframe_lower_15avg_iceland= copy.deepcopy(psd_dataframe_lower_15avg_icelan)
    psd_dataframe_lower_15avg_iceland_mass= copy.deepcopy(psd_dataframe_lower_15avg_iceland_mas)

    data_smps_15avg_agg= pd.DataFrame()
    data_smps_mass_15avg_agg= pd.DataFrame()
    welas1_7_agg= pd.DataFrame()
    welas1_7_mass_agg= pd.DataFrame()
    psd_dataframe_lower_15avg_iceland_agg= pd.DataFrame()
    psd_dataframe_lower_15avg_iceland_mass_agg= pd.DataFrame()

    diameters_aggregate_min_smps = []
    diameters_aggregate_max_smps = []
    diameters_aggregate_min_welas = []
    diameters_aggregate_max_welas = []
    diameters_aggregate_min_fidas = []
    diameters_aggregate_max_fidas= []

    if last_col == True:
        data_smps_15avg = data_smps_15avg.iloc[:, :-1]  # To not use last column that contains Cn
        data_smps_mass_15avg = data_smps_mass_15avg.iloc[:, :-1]  # To not use last column that contains Cn
        welas1_7 = welas1_7.iloc[:, :-1]  # To not use last column that contains Cn
        welas1_7_mass = welas1_7_mass.iloc[:, :-1]  # To not use last column that contains Cn
        psd_dataframe_lower_15avg_iceland = psd_dataframe_lower_15avg_iceland.iloc[:, :-1]  # To not use last column that contains Cn
        psd_dataframe_lower_15avg_iceland_mass = psd_dataframe_lower_15avg_iceland_mass.iloc[:, :-1]  # To not use last column that contains Cn

    for idx, i in enumerate(range(0, data_smps_15avg.shape[1], nb_group_int)):
        data_smps_15avg_agg[idx] = (data_smps_15avg.iloc[:, i:i + nb_group_int]).sum(axis=1, min_count=1)
        data_smps_mass_15avg_agg[idx] = (data_smps_mass_15avg.iloc[:, i:i + nb_group_int]).sum(axis=1, min_count=1)
        diameters_aggregate_min_smps.append(diameters_smps.diam_min[i])
        if idx == len(range(0, data_smps_15avg.shape[1], nb_group_int)) - 1:
            diameters_aggregate_max_smps.append(diameters_smps.diam_max.iloc[-1])
        else:
            diameters_aggregate_max_smps.append(diameters_smps.diam_max[i + nb_group_int - 1])
    for idx, i in enumerate(range(0, welas1_7.shape[1], nb_group_int)):
        welas1_7_agg[idx] = (welas1_7.iloc[:, i:i + nb_group_int]).sum(axis=1, min_count=1)
        welas1_7_mass_agg[idx] = (welas1_7_mass.iloc[:, i:i + nb_group_int]).sum(axis=1, min_count=1)
        diameters_aggregate_min_welas.append(diameters_welas.diam_min[i])
        if idx == len(range(0, welas1_7.shape[1], nb_group_int)) - 1:
            diameters_aggregate_max_welas.append(diameters_welas.diam_max.iloc[-1])
        else:
            diameters_aggregate_max_welas.append(diameters_welas.diam_max[i + nb_group_int - 1])
    for idx, i in enumerate(range(0, psd_dataframe_lower_15avg_iceland.shape[1], nb_group_int)):
        psd_dataframe_lower_15avg_iceland_agg[idx] = (psd_dataframe_lower_15avg_iceland.iloc[:, i:i + nb_group_int]).sum(axis=1, min_count=1)
        psd_dataframe_lower_15avg_iceland_mass_agg[idx] = (psd_dataframe_lower_15avg_iceland_mass.iloc[:, i:i + nb_group_int]).sum(axis=1, min_count=1)
        diameters_aggregate_min_fidas.append(diameters_fidas_iceland.diam_min[i])
        if idx == len(range(0, psd_dataframe_lower_15avg_iceland.shape[1], nb_group_int)) - 1:
            diameters_aggregate_max_fidas.append(diameters_fidas_iceland.diam_max.iloc[-1])
        else:
            diameters_aggregate_max_fidas.append(diameters_fidas_iceland.diam_max[i + nb_group_int - 1])

    diameters_aggregate_smps= pd.DataFrame({'diam_min': diameters_aggregate_min_smps, 'diam_max': diameters_aggregate_max_smps})
    diameters_aggregate_welas= pd.DataFrame({'diam_min': diameters_aggregate_min_welas, 'diam_max': diameters_aggregate_max_welas})
    diameters_aggregate_fidas= pd.DataFrame({'diam_min': diameters_aggregate_min_fidas, 'diam_max': diameters_aggregate_max_fidas})

    # We calculate mean_diameter for each interval
    # diameters['diam_mean'] = diameters.diam_min + ((diameters.diam_max - diameters.diam_min) / 2)
    diameters_aggregate_smps['diam_mean'] = np.sqrt(diameters_aggregate_smps.diam_min * diameters_aggregate_smps.diam_max)
    diameters_aggregate_welas['diam_mean'] = np.sqrt(diameters_aggregate_welas.diam_min * diameters_aggregate_welas.diam_max)
    diameters_aggregate_fidas['diam_mean'] = np.sqrt(diameters_aggregate_fidas.diam_min * diameters_aggregate_fidas.diam_max)

    data_smps_15avg_agg['Cn']=data_smps_15avg_agg.sum(axis=1, min_count=1)
    data_smps_mass_15avg_agg['Cn_mass']= data_smps_mass_15avg_agg.sum(axis=1, min_count=1)
    welas1_7_agg['Cn']= welas1_7_agg.sum(axis=1, min_count=1)
    welas1_7_mass_agg['Cn_mass']= welas1_7_mass_agg.sum(axis=1, min_count=1)
    psd_dataframe_lower_15avg_iceland_agg['Cn']= psd_dataframe_lower_15avg_iceland_agg.sum(axis=1, min_count=1)
    psd_dataframe_lower_15avg_iceland_mass_agg['Cn_mass']= psd_dataframe_lower_15avg_iceland_mass_agg.sum(axis=1, min_count=1)

    return data_smps_15avg_agg, data_smps_mass_15avg_agg,welas1_7_agg,welas1_7_mass_agg,psd_dataframe_lower_15avg_iceland_agg,psd_dataframe_lower_15avg_iceland_mass_agg,diameters_aggregate_smps,diameters_aggregate_welas,diameters_aggregate_fidas

data_smps_15avg_agg, data_smps_mass_15avg_agg,welas1_7_agg,welas1_7_mass_agg,psd_dataframe_lower_15avg_iceland_agg,psd_dataframe_lower_15avg_iceland_mass_agg,diameters_aggregate_smps,diameters_aggregate_welas,diameters_aggregate_fidas=aggregation_intervals_smps_welas_fidas(data_smps_15avg, data_smps_mass_15avg,diameters_smps,welas1_7,welas1_7_mass,diameters_welas,psd_dataframe_lower_15avg_iceland,psd_dataframe_lower_15avg_iceland_mass,diameters_fidas_iceland,nb_group_int=4,last_col=True)
dlogd_smps_agg = [(math.log(diameters_aggregate_smps.diam_max.iloc[idx] * pow(10, -6)) - math.log(
    diameters_aggregate_smps.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters_aggregate_smps))]
dlogd_welas_agg = [(math.log(diameters_aggregate_welas.diam_max.iloc[idx] * pow(10, -6)) - math.log(
    diameters_aggregate_welas.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters_aggregate_welas))]
dlogd_fidas_agg = [(math.log(diameters_aggregate_fidas.diam_max.iloc[idx] * pow(10, -6)) - math.log(
    diameters_aggregate_fidas.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters_aggregate_fidas))]

#################################FOR FIGURE ABOUT SMPS AND FIDAS in integrated size bin resolution ###################################
#Now we select only the samples from SMPS when there was SMPS data and fidas data at the same time
#We calculate the mean for each friction velocity interval
# u_star_la_smps, psd_data_smps_wd_u_star,psd_data_smps_mass_wd_u_star, psd_data_smps_wd_u_star_avg_dlogd, se_psd_data_smps_wd_u_star_avg_dlogd, psd_data_smps_wd_u_star_avg_dlogd_norm_lim, se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_data_smps_wd_u_star_avg_dlogd, psd_data_smps_mass_wd_u_star_avg_dlogd, se_psd_data_smps_mass_wd_u_star_avg_dlogd, psd_data_smps_mass_wd_u_star_avg_dlogd_norm_lim,se_psd_data_smps_mass_wd_u_star_avg_dlogd_norm_lim,nb_samples_psd_data_smps_mass_wd_u_star_avg_dlogd= mean_psds_iceland(
#     u_star_law_iceland, welas1_7_agg,data_smps_15avg_agg, data_smps_mass_15avg_agg, psd_dataframe_lower_15avg_iceland_agg, sdir_avg15min_iceland,
#     limits_sectors_iceland, dlogd_smps_agg, '', 0, '', rang="iceland",same_val_as_flux=False,same_val_Fidas_and_smps_and_welas = True, cut_10microns=False,
#     mean_norm_as_flux=False)
# #Now we select only the samples from FidasL when there was SMPS data and fidas data at the same time
# #We calculate the mean for each friction velocity interval
# u_star_la_fidas_smps, psd_dataframe_lower_wd_u_star,psd_dataframe_lower_mass_wd_u_star, psd_dataframe_lower_wd_u_star_avg_dlogd_smps, se_psd_dataframe_lower_wd_u_star_avg_dlogd_smps, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_smps, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_smps, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_smps, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_smps, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_smps, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_smps,se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_smps,nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_smps= mean_psds_iceland(
#     u_star_law_iceland, welas1_7_agg,psd_dataframe_lower_15avg_iceland_agg, psd_dataframe_lower_15avg_iceland_mass_agg,data_smps_15avg_agg, sdir_avg15min_iceland,
#     limits_sectors_iceland, dlogd_fidas_agg, '', 0, '',rang="iceland", same_val_as_flux=False,same_val_Fidas_and_smps_and_welas = True, cut_10microns=False,
#     mean_norm_as_flux=False)
# #Now we select only the samples from Welas at lowest level when there was SMPS data and fidas data at the same time
# #We calculate the mean for each friction velocity interval
# u_star_la_welas_fidas_smps, psd_welas_wd_u_star,psd_welas_mass_wd_u_star, psd_welas_wd_u_star_avg_dlogd_smps, se_psd_welas_wd_u_star_avg_dlogd_smps, psd_welas_wd_u_star_avg_dlogd_norm_lim_smps, se_psd_welas_wd_u_star_avg_dlogd_norm_lim_smps, nb_samples_psd_welas_wd_u_star_avg_dlogd_smps, psd_welas_mass_wd_u_star_avg_dlogd_smps, se_psd_welas_mass_wd_u_star_avg_dlogd_smps, psd_welas_mass_wd_u_star_avg_dlogd_norm_lim_smps,se_psd_welas_mass_wd_u_star_avg_dlogd_norm_lim_smps,nb_samples_psd_welas_mass_wd_u_star_avg_dlogd_smps= mean_psds_iceland(
#     u_star_law_iceland,psd_dataframe_lower_15avg_iceland_agg, welas1_7_agg,welas1_7_mass_agg,data_smps_15avg_agg, sdir_avg15min_iceland,
#     limits_sectors_iceland, dlogd_welas_agg, '', 0, '',rang="iceland", same_val_as_flux=False,same_val_Fidas_and_smps_and_welas = True, cut_10microns=False,
#     mean_norm_as_flux=False)
#########################################################################################################

#################################FOR FIGURE ABOUT SMPS AND FIDAS in original size bin resolution ###################################
#Now we select only the samples from SMPS when there was SMPS data and fidas data at the same time
#We calculate the mean for each friction velocity interval
u_star_la_smps, psd_data_smps_wd_u_star,psd_data_smps_mass_wd_u_star, psd_data_smps_wd_u_star_avg_dlogd, se_psd_data_smps_wd_u_star_avg_dlogd, psd_data_smps_wd_u_star_avg_dlogd_norm_lim, se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_data_smps_wd_u_star_avg_dlogd, psd_data_smps_mass_wd_u_star_avg_dlogd, se_psd_data_smps_mass_wd_u_star_avg_dlogd, psd_data_smps_mass_wd_u_star_avg_dlogd_norm_lim,se_psd_data_smps_mass_wd_u_star_avg_dlogd_norm_lim,nb_samples_psd_data_smps_mass_wd_u_star_avg_dlogd= mean_psds_iceland(
    u_star_law_iceland, welas1_7,data_smps_15avg, data_smps_mass_15avg, psd_dataframe_lower_15avg_iceland, sdir_avg15min_iceland,
    limits_sectors_iceland, dlogd_smps, '', 0, '', rang="iceland",same_val_as_flux=False,same_val_Fidas_and_smps_and_welas = True, cut_10microns=False,
    mean_norm_as_flux=False)
#Now we select only the samples from FidasL when there was SMPS data and fidas data at the same time
#We calculate the mean for each friction velocity interval
u_star_la_fidas_smps, psd_dataframe_lower_wd_u_star,psd_dataframe_lower_mass_wd_u_star, psd_dataframe_lower_wd_u_star_avg_dlogd_smps, se_psd_dataframe_lower_wd_u_star_avg_dlogd_smps, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_smps, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_smps, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_smps, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_smps, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_smps, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_smps,se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_smps,nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_smps= mean_psds_iceland(
    u_star_law_iceland, welas1_7,psd_dataframe_lower_15avg_iceland, psd_dataframe_lower_15avg_iceland_mass,data_smps_15avg, sdir_avg15min_iceland,
    limits_sectors_iceland, dlogd_iceland, '', 0, '',rang="iceland", same_val_as_flux=False,same_val_Fidas_and_smps_and_welas = True, cut_10microns=False,
    mean_norm_as_flux=False)
#Now we select only the samples from Welas at lowest level when there was SMPS data and fidas data at the same time
#We calculate the mean for each friction velocity interval
u_star_la_welas_fidas_smps, psd_welas_wd_u_star,psd_welas_mass_wd_u_star, psd_welas_wd_u_star_avg_dlogd_smps, se_psd_welas_wd_u_star_avg_dlogd_smps, psd_welas_wd_u_star_avg_dlogd_norm_lim_smps, se_psd_welas_wd_u_star_avg_dlogd_norm_lim_smps, nb_samples_psd_welas_wd_u_star_avg_dlogd_smps, psd_welas_mass_wd_u_star_avg_dlogd_smps, se_psd_welas_mass_wd_u_star_avg_dlogd_smps, psd_welas_mass_wd_u_star_avg_dlogd_norm_lim_smps,se_psd_welas_mass_wd_u_star_avg_dlogd_norm_lim_smps,nb_samples_psd_welas_mass_wd_u_star_avg_dlogd_smps= mean_psds_iceland(
    u_star_law_iceland,psd_dataframe_lower_15avg_iceland, welas1_7,welas1_7_mass,data_smps_15avg, sdir_avg15min_iceland,
    limits_sectors_iceland, dlogd_welas, '', 0, '',rang="iceland", same_val_as_flux=False,same_val_Fidas_and_smps_and_welas = True, cut_10microns=False,
    mean_norm_as_flux=False)
#########################################################################################################



def plot_fidas_smps_welas_western_nb_mass(psd_welas_wd_u_star_avg_dlog,se_psd_welas_wd_u_star_avg_dlog,
                                    psd_dataframe_lower_wd_u_star_avg_dlog,se_psd_dataframe_lower_wd_u_star_avg_dlog,
                                    psd_data_smps_wd_u_star_avg_dlog,
                                    se_psd_data_smps_wd_u_star_avg_dlog,
                                    psd_welas_mass_wd_u_star_avg_dlog, se_psd_welas_mass_wd_u_star_avg_dlog,
                                    psd_dataframe_lower_mass_wd_u_star_avg_dlog, se_psd_dataframe_lower_mass_wd_u_star_avg_dlog,
                                    psd_data_smps_mass_wd_u_star_avg_dlog,
                                    se_psd_data_smps_mass_wd_u_star_avg_dlog,
                                    nb_samples_welas_wd_u_star_avg_dlogd,
                                    nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd,
                                    nb_samples_psd_data_smps_wd_u_star_avg_dlogd,
                                    nb_samples_welas_mass_wd_u_star_avg_dlogd,
                                    nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd,
                                    nb_samples_psd_data_smps_mass_wd_u_star_avg_dlogd,
                                    diameters_welas,diameters,diameters_smps, u_star_law, path_folder, name):

    psd_welas_wd_u_star_avg_dlogd = copy.deepcopy(psd_welas_wd_u_star_avg_dlog)
    se_psd_welas_wd_u_star_avg_dlogd = copy.deepcopy(se_psd_welas_wd_u_star_avg_dlog)
    psd_dataframe_lower_wd_u_star_avg_dlogd = copy.deepcopy(psd_dataframe_lower_wd_u_star_avg_dlog)
    se_psd_dataframe_lower_wd_u_star_avg_dlogd = copy.deepcopy(se_psd_dataframe_lower_wd_u_star_avg_dlog)
    psd_data_smps_wd_u_star_avg_dlogd = copy.deepcopy(psd_data_smps_wd_u_star_avg_dlog)
    se_psd_data_smps_wd_u_star_avg_dlogd = copy.deepcopy(se_psd_data_smps_wd_u_star_avg_dlog)

    psd_welas_mass_wd_u_star_avg_dlogd = copy.deepcopy(psd_welas_mass_wd_u_star_avg_dlog)
    se_psd_welas_mass_wd_u_star_avg_dlogd = copy.deepcopy(se_psd_welas_mass_wd_u_star_avg_dlog)
    psd_dataframe_lower_mass_wd_u_star_avg_dlogd = copy.deepcopy(psd_dataframe_lower_mass_wd_u_star_avg_dlog)
    se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd = copy.deepcopy(se_psd_dataframe_lower_mass_wd_u_star_avg_dlog)
    psd_data_smps_mass_wd_u_star_avg_dlogd = copy.deepcopy(psd_data_smps_mass_wd_u_star_avg_dlog)
    se_psd_data_smps_mass_wd_u_star_avg_dlogd = copy.deepcopy(se_psd_data_smps_mass_wd_u_star_avg_dlog)

    r=11
    #r=3
    psd_data_smps_wd_u_star_avg_dlogd[1].iloc[:, r:] = np.nan
    se_psd_data_smps_wd_u_star_avg_dlogd[1].iloc[:, r:] = np.nan

    psd_data_smps_mass_wd_u_star_avg_dlogd[1].iloc[:, r:] = np.nan
    se_psd_data_smps_mass_wd_u_star_avg_dlogd[1].iloc[:, r:] = np.nan

    n=3
    #n=1
    psd_welas_wd_u_star_avg_dlogd[1].iloc[:, 0:n] = np.nan
    se_psd_welas_wd_u_star_avg_dlogd[1].iloc[:, 0:n] = np.nan

    psd_welas_mass_wd_u_star_avg_dlogd[1].iloc[:, 0:n] = np.nan
    se_psd_welas_mass_wd_u_star_avg_dlogd[1].iloc[:, 0:n] = np.nan

    labels_u_star_intervals = np.sort(u_star_law.intervals.unique())
    labels_u_star_intervals = labels_u_star_intervals[0:-1]


    lab_var_left = 'dN/dln$\mathregular{D_i}$ (# m⁻³)'
    colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
                  'black']
    lab_var_right=  'dM/dln$\mathregular{D_i}$ (μgm⁻³)'

    fig, ((ax1, ax2)) = plt.subplots(1, 2)
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd[1].shape[0]):
        #plot welas in nb
        ax1.plot(diameters_welas.diam_mean, psd_welas_wd_u_star_avg_dlogd[1].iloc[j, :],linestyle='dotted',linewidth=3,
         markersize=14, color=colors_lab[j])
        ax1.fill_between(diameters_welas.diam_mean, psd_welas_wd_u_star_avg_dlogd[1].iloc[j, :],
                 psd_welas_wd_u_star_avg_dlogd[1].iloc[j, :] +
                 se_psd_welas_wd_u_star_avg_dlogd[1].iloc[j, :], alpha=0.3,
                 facecolor=colors_lab[j])
        ax1.fill_between(diameters_welas.diam_mean, psd_welas_wd_u_star_avg_dlogd[1].iloc[j, :],
                 psd_welas_wd_u_star_avg_dlogd[1].iloc[j, :] -
                 se_psd_welas_wd_u_star_avg_dlogd[1].iloc[j, :],
                 where=((psd_welas_wd_u_star_avg_dlogd[1].iloc[j, :] -
                         se_psd_welas_wd_u_star_avg_dlogd[1].iloc[j, :]) > 0), alpha=0.3,
                 facecolor=colors_lab[j])
        #plot fidas in nb
        ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[1].iloc[j, :],linewidth=3,
         markersize=14, color=colors_lab[j], label='data')
        ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[1].iloc[j, :],
                 psd_dataframe_lower_wd_u_star_avg_dlogd[1].iloc[j, :] +
                 se_psd_dataframe_lower_wd_u_star_avg_dlogd[1].iloc[j, :], alpha=0.3,
                 facecolor=colors_lab[j])
        ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[1].iloc[j, :],
                 psd_dataframe_lower_wd_u_star_avg_dlogd[1].iloc[j, :] -
                 se_psd_dataframe_lower_wd_u_star_avg_dlogd[1].iloc[j, :],
                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd[1].iloc[j, :] -
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd[1].iloc[j, :]) > 0), alpha=0.3,
                 facecolor=colors_lab[j])
        handles, labels = ax1.get_legend_handles_labels()
        # plot smps in nb
        ax1.plot(diameters_smps.diam_mean, psd_data_smps_wd_u_star_avg_dlogd[1].iloc[j, :],linewidth=3,
             markersize=14, color=colors_lab[j])
        ax1.fill_between(diameters_smps.diam_mean, psd_data_smps_wd_u_star_avg_dlogd[1].iloc[j, :],
                     psd_data_smps_wd_u_star_avg_dlogd[1].iloc[j, :] +
                     se_psd_data_smps_wd_u_star_avg_dlogd[1].iloc[j, :], alpha=0.3,
                     facecolor=colors_lab[j])
        ax1.fill_between(diameters_smps.diam_mean, psd_data_smps_wd_u_star_avg_dlogd[1].iloc[j, :],
                     psd_data_smps_wd_u_star_avg_dlogd[1].iloc[j, :] -
                     se_psd_data_smps_wd_u_star_avg_dlogd[1].iloc[j, :],
                     where=((psd_data_smps_wd_u_star_avg_dlogd[1].iloc[j, :] -
                             se_psd_data_smps_wd_u_star_avg_dlogd[1].iloc[j, :]) > 0), alpha=0.3,
                     facecolor=colors_lab[j])
    # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] - se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] + se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], alpha=0.3, facecolor=colors_lab[j])
    labs_int = []
    for s, ind in enumerate(labels_u_star_intervals):
        labs_int.append(labels_u_star_intervals[s] + ',' + str(
            nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd[1].iloc[s, 0]))
    labs_int_reg = labs_int
    loc_legend1 = 'lower left'
    box1 = (0.05, 0.1)
    ncol = 2
    legend1 = ax1.legend(handles, labs_int_reg,
                 title=' Friction velocity (ms⁻¹), nb samples',
                 title_fontsize=17, framealpha=1, frameon=True, fontsize=16, markerscale=1,
                 handletextpad=0.05, columnspacing=0.3, loc=loc_legend1, bbox_to_anchor=box1, ncol=ncol)

    # ax1.axvline(x=mean_log_diam[t], color='darkred',linestyle='dashed',linewidth=4, zorder=0)
    #ax1.axvline(x=mean_log_diam[lower_limit_PSD_bin], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
    ax1.set_ylabel(lab_var_left, fontsize=22)
    #ax1.set_ylim(ymin_top, ymax_top)
    ax1.set_ylim(10**2, 1*10**9)
    ax1.set_xlim(0.01, 43)  # (0.01,43)
    plt.rc('ytick', labelsize=20)
    plt.rc('xtick', labelsize=20)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    # ax1.title.set_text(titles_subplots[i])
    #ax1.set_title(titles_subplots[i], fontsize=22)
    ax1.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=22)

    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd[1].shape[0]):
        #plot welas in mass
        ax2.plot(diameters_welas.diam_mean, psd_welas_mass_wd_u_star_avg_dlogd[1].iloc[j, :],linestyle='dotted',linewidth=3,
         markersize=14, color=colors_lab[j])
        ax2.fill_between(diameters_welas.diam_mean, psd_welas_mass_wd_u_star_avg_dlogd[1].iloc[j, :],
                 psd_welas_mass_wd_u_star_avg_dlogd[1].iloc[j, :] +
                 se_psd_welas_mass_wd_u_star_avg_dlogd[1].iloc[j, :], alpha=0.3,
                 facecolor=colors_lab[j])
        ax2.fill_between(diameters_welas.diam_mean, psd_welas_mass_wd_u_star_avg_dlogd[1].iloc[j, :],
                 psd_welas_mass_wd_u_star_avg_dlogd[1].iloc[j, :] -
                 se_psd_welas_mass_wd_u_star_avg_dlogd[1].iloc[j, :],
                 where=((psd_welas_mass_wd_u_star_avg_dlogd[1].iloc[j, :] -
                         se_psd_welas_mass_wd_u_star_avg_dlogd[1].iloc[j, :]) > 0), alpha=0.3,
                 facecolor=colors_lab[j])
        #plot fidas in mass
        ax2.plot(diameters.diam_mean, psd_dataframe_lower_mass_wd_u_star_avg_dlogd[1].iloc[j, :],linewidth=3,
         markersize=14, color=colors_lab[j], label='data')
        ax2.fill_between(diameters.diam_mean, psd_dataframe_lower_mass_wd_u_star_avg_dlogd[1].iloc[j, :],
                 psd_dataframe_lower_mass_wd_u_star_avg_dlogd[1].iloc[j, :] +
                 se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd[1].iloc[j, :], alpha=0.3,
                 facecolor=colors_lab[j])
        ax2.fill_between(diameters.diam_mean, psd_dataframe_lower_mass_wd_u_star_avg_dlogd[1].iloc[j, :],
                 psd_dataframe_lower_mass_wd_u_star_avg_dlogd[1].iloc[j, :] -
                 se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd[1].iloc[j, :],
                 where=((psd_dataframe_lower_mass_wd_u_star_avg_dlogd[1].iloc[j, :] -
                         se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd[1].iloc[j, :]) > 0), alpha=0.3,
                 facecolor=colors_lab[j])
        handles, labels = ax2.get_legend_handles_labels()
        # plot smps in mass
        ax2.plot(diameters_smps.diam_mean, psd_data_smps_mass_wd_u_star_avg_dlogd[1].iloc[j, :],linewidth=3,
             markersize=14, color=colors_lab[j])
        ax2.fill_between(diameters_smps.diam_mean, psd_data_smps_mass_wd_u_star_avg_dlogd[1].iloc[j, :],
                     psd_data_smps_mass_wd_u_star_avg_dlogd[1].iloc[j, :] +
                     se_psd_data_smps_mass_wd_u_star_avg_dlogd[1].iloc[j, :], alpha=0.3,
                     facecolor=colors_lab[j])
        ax2.fill_between(diameters_smps.diam_mean, psd_data_smps_mass_wd_u_star_avg_dlogd[1].iloc[j, :],
                     psd_data_smps_mass_wd_u_star_avg_dlogd[1].iloc[j, :] -
                     se_psd_data_smps_mass_wd_u_star_avg_dlogd[1].iloc[j, :],
                     where=((psd_data_smps_mass_wd_u_star_avg_dlogd[1].iloc[j, :] -
                             se_psd_data_smps_mass_wd_u_star_avg_dlogd[1].iloc[j, :]) > 0), alpha=0.3,
                     facecolor=colors_lab[j])
    # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] - se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] + se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], alpha=0.3, facecolor=colors_lab[j])
    labs_int = []
    for s, ind in enumerate(labels_u_star_intervals):
        labs_int.append(labels_u_star_intervals[s] + ',' + str(
            nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd[1].iloc[s, 0]))
    labs_int_reg = labs_int
    loc_legend1 = 'lower right'
    box1 = (0.92, 0.1)
    ncol = 2
    legend1 = ax2.legend(handles, labs_int_reg,
                 title=' Friction velocity (ms⁻¹), nb samples',
                 title_fontsize=17, framealpha=1, frameon=True, fontsize=16, markerscale=1,
                 handletextpad=0.05, columnspacing=0.3, loc=loc_legend1, bbox_to_anchor=box1, ncol=ncol)

    # ax1.axvline(x=mean_log_diam[t], color='darkred',linestyle='dashed',linewidth=4, zorder=0)
    #ax1.axvline(x=mean_log_diam[lower_limit_PSD_bin], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
    ax2.set_ylabel(lab_var_right, fontsize=22)
    ax2.set_ylim(10**-6, 2*10**4)
    ax2.set_xlim(0.01, 43)  # (0.01,43)
    plt.rc('ytick', labelsize=20)
    plt.rc('xtick', labelsize=20)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    # ax1.title.set_text(titles_subplots[i])
    #ax1.set_title(titles_subplots[i], fontsize=22)
    ax2.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=22)

    fig.text(0.05, 0.89, '(a)', fontsize=22)
    fig.text(0.50, 0.89, '(b)', fontsize=22)
    fig.text(0.17, 0.67, 'SMPS', fontsize=22,weight="bold")
    fig.text(0.28, 0.82, 'Welas', fontsize=22, weight="bold")
    fig.text(0.40, 0.78, 'FidasL', fontsize=22,weight="bold")
    fig.text(0.56, 0.49, 'SMPS', fontsize=22,weight="bold")
    fig.text(0.66, 0.7, 'Welas', fontsize=22,weight="bold")
    fig.text(0.72, 0.82, 'FidasL', fontsize=22,weight="bold")
    fig.tight_layout()
    fig.set_size_inches(20, 10)
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=200)

if fig3_concent_PSDs==True:
    plot_fidas_smps_welas_western_nb_mass(psd_welas_wd_u_star_avg_dlogd_smps, se_psd_welas_wd_u_star_avg_dlogd_smps,
                                    psd_dataframe_lower_wd_u_star_avg_dlogd_smps, se_psd_dataframe_lower_wd_u_star_avg_dlogd_smps,
                                    psd_data_smps_wd_u_star_avg_dlogd,
                                    se_psd_data_smps_wd_u_star_avg_dlogd,
                                    psd_welas_mass_wd_u_star_avg_dlogd_smps,
                                    se_psd_welas_mass_wd_u_star_avg_dlogd_smps,
                                    psd_dataframe_lower_mass_wd_u_star_avg_dlogd_smps,
                                    se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_smps,
                                    psd_data_smps_mass_wd_u_star_avg_dlogd,
                                    se_psd_data_smps_mass_wd_u_star_avg_dlogd,
                                    nb_samples_psd_welas_wd_u_star_avg_dlogd_smps,
                                    nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_smps,
                                    nb_samples_psd_data_smps_wd_u_star_avg_dlogd,
                                    nb_samples_psd_welas_mass_wd_u_star_avg_dlogd_smps,
                                    nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_smps,
                                    nb_samples_psd_data_smps_mass_wd_u_star_avg_dlogd,
                                    diameters_welas,diameters_fidas_iceland, diameters_smps, u_star_la_smps, path_folder, 'fig3_Fidas&SMPS&welas_new_u_star_intervals_original_sizes.png')


###plot comparison morocco and iceland
def plot_comparison_morocco_iceland(title, lab_var_top, lab_var_bottom,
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
                                    diameters, diameters_smps, u_star_law,
                                    path_folder, name):
    # title can be 'Upper fidas', 'Lower fidas' or 'Diffusive flux'
    # mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
    #            np.log(diameters.diam_max) - np.log(diameters.diam_min))
    # lab='dN/dlogd (# m⁻³)' or 'Norm. dN/dlogd' or 'dM/dlogd (μgm⁻³)' or 'Norm. dM/dlogd'
    # type_events can be 'haboobs' or 'regular' or 'all'
    plt.rc('ytick', labelsize=21)
    plt.rc('xtick', labelsize=21)

    labels_u_star_intervals = np.sort(u_star_law.intervals.unique())
    labels_u_star_intervals = labels_u_star_intervals[0:-1]
    colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
                  'black']
    if lab_var_top == 'dN/dln$\mathregular{D_i}$ (# m⁻³)':
        # y_top0 = 0.46
        y_top0 = 0.464
        y_bottom0 = 0.31
        # y_bottom0 = 0.33
        x_left0 = 0.347
        x_right0 = 0.474
        x_left1 = 0.77
        x_right1 = 0.897
        # marks=["-v","-D","-8","-s","-p","-^","-*","-d","-h","->"]
        ymin_top = 10 ** 1
        ymax_top = 3 * 10 ** 8
    elif lab_var_top == 'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)' or lab_var_top == 'd|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)':
        y_top0 = 0.453
        # y_bottom0 = 0.30
        y_bottom0 = 0.322
        x_left0 = 0.329
        x_right0 = 0.461
        x_left1 = 0.767
        x_right1 = 0.899
        ymax_top = 2 * 10 ** 7
        ymin_top = 1 * 10 ** 1

    elif lab_var_top == 'dM/dln$\mathregular{D_i}$ (μgm⁻³)':
        y_top0 = 0.464
        y_bottom0 = 0.31
        x_left0 = 0.17
        x_right0 = 0.34
        x_left1 = 0.594
        x_right1 = 0.764
        ymin_top = 8 * 10 ** (-3)
        ymax_top = 3 * 10 ** (4)
        # marks=["-v","-D","-8","-s","-p","-^","-*","-d","-h","->"]
    elif lab_var_top == 'd$\mathregular{F_m}$/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)' or lab_var_top == 'd|$\mathregular{F_{dep.m.}}$|/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)':
        y_top0 = 0.45
        y_bottom0 = 0.24
        x_left0 = 0.18
        x_right0 = 0.340
        x_left1 = 0.619
        x_right1 = 0.769
        ymin_top = 8 * 10 ** (-7)
        ymax_top = 8 * 10 ** (3)

    if lab_var_bottom == 'Norm. dN/dln$\mathregular{D_i}$' and (
            title == 'FidasU concentrations' or title == 'FidasL concentrations'):
        ymin_bottom = 1 * 10 ** (-3)
        ymax_bottom = 1.75
    elif lab_var_bottom == 'Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$' and title == 'Diffusive flux':
        ymin_bottom = 1 * 10 ** (-4)
        ymax_bottom = 0.9
    elif lab_var_bottom == 'Norm. d|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$' and title == 'Dry deposition flux':
        ymin_bottom = 10 ** (-2)
        ymax_bottom = 1.1
    elif lab_var_bottom == 'Norm. dM/dln$\mathregular{D_i}$' and (
            title == 'FidasU concentrations' or title == 'FidasL concentrations'):
        ymin_bottom = 3 * 10 ** (-3)
        ymax_bottom = 1.2
    elif lab_var_bottom == 'Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$' and title == 'Diffusive flux':
        ymin_bottom = 1 * 10 ** (-4)
        ymax_bottom = 1.7
    elif lab_var_bottom == 'Norm. d|$\mathregular{F_{dep.m.}}$|/dln$\mathregular{D_i}$' and title == 'Dry deposition flux':
        ymin_bottom = 10 ** (-6)
        ymax_bottom = 1.6

    # titles_subplots = ['Wind Dir.: (≥330º - ≤360º) & (≥0º - <150º)','Wind Dir.: (≥150º - <330º) ',]
    titles_subplots = ['Morocco', 'Iceland']

    gs_top = plt.GridSpec(3, 2, hspace=0.06, wspace=0.3, height_ratios=[1.3, 0.2, 1.3])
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
    ax1 = all_axes[0]  # left panel Morocco
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd.shape[0]):
        ax1.plot(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                 markersize=17, color=colors_lab[j], label='data')
        ax1.fill_between(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:] +
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:], alpha=0.3,
                         facecolor=colors_lab[j])
        ax1.fill_between(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:] -
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                         where=((psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:]) > 0), alpha=0.3,
                         facecolor=colors_lab[j])
    handles, labels = ax1.get_legend_handles_labels()
    labs_int = []
    for s, ind in enumerate(labels_u_star_intervals):
        labs_int.append(labels_u_star_intervals[s] + ',' + str(
            nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[s, 0]))
    labs_int_reg = labs_int
    if lab_var_top == 'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)' or lab_var_top == 'dN/dln$\mathregular{D_i}$ (# m⁻³)' or lab_var_top == 'd|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)':
        loc_legend1 = 'lower left'
        loc_legend2 = 3
        box1 = (0.0008, 0.0008)
        box2 = (0.02, 0.02)
        ncol = 2
    else:
        loc_legend1 = 'lower right'
        loc_legend2 = 4
        box1 = (1, 0.0008)
        box2 = (0.99, 0.3)
        ncol = 2
    legend1 = ax1.legend(handles, labs_int_reg,
                         title='u$_{*}$ (ms⁻¹), Nb. samples',
                         title_fontsize=17, framealpha=1, frameon=True, fontsize=17, markerscale=1,
                         handlelength=1, handletextpad=0.1, columnspacing=0.3, borderaxespad=0.05, loc=loc_legend1,
                         bbox_to_anchor=box1, ncol=ncol)
    leg_lines = legend1.get_lines()
    # change the line width for the legend
    for line in legend1.get_lines():
        line.set_linewidth(4.0)
    # if title=='Diffusive flux':
    # ax1.axvline(x=diameters.diam_mean[2], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)

    ax2 = all_axes[1]  # right panel Iceland
    i = 1  # This is to only plot the wind sector from western
    for j in range(psd_data_smps_wd_u_star_avg_dlogd[1].shape[0]):
        ax2.plot(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                 markersize=17, color=colors_lab[j], label='data')
        ax2.fill_between(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2] +
                         se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2], alpha=0.3,
                         facecolor=colors_lab[j])
        ax2.fill_between(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2] -
                         se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                         where=((psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2] -
                                 se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2]) > 0), alpha=0.3,
                         facecolor=colors_lab[j])
    handles2, labels2 = ax2.get_legend_handles_labels()

    labs_int = []
    for s, ind in enumerate(labels_u_star_intervals):
        labs_int.append(labels_u_star_intervals[s] + ',' + str(
            nb_samples_psd_data_smps_wd_u_star_avg_dlogd[1].iloc[s, 0]))
    labs_int_reg = labs_int
    print(labs_int_reg)
    if lab_var_top == 'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)' or lab_var_top == 'dN/dln$\mathregular{D_i}$ (# m⁻³)' or lab_var_top == 'd|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)':
        loc_legend1 = 'lower left'
        loc_legend2 = 3
        box1 = (0.0008, 0.0008)
        box2 = (0.02, 0.02)
        ncol = 2
    else:
        loc_legend1 = 'lower right'
        loc_legend2 = 4
        box1 = (1, 0.0008)
        box2 = (0.99, 0.3)
        ncol = 2
    legend2 = ax2.legend(handles2, labs_int_reg,
                         title='u$_{*}$ (ms⁻¹), Nb. samples',
                         title_fontsize=17, framealpha=1, frameon=True, fontsize=17, markerscale=1,
                         handlelength=1, handletextpad=0.1, columnspacing=0.3, borderaxespad=0.05, loc=loc_legend1,
                         bbox_to_anchor=box1, ncol=ncol)
    leg_lines = legend2.get_lines()
    # change the line width for the legend
    for line in legend2.get_lines():
        line.set_linewidth(4.0)
    # if title=='Diffusive flux':
    # ax2.axvline(x=diameters_smps.diam_mean[2], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
    # ax2.axvline(x=diameters_smps.diam_mean[13], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)

    # Bottom subplots
    ax3 = all_axes[2]  # left panel Morocco
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.shape[0]):
        ax3.plot(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:],
                 markersize=17, color=colors_lab[j])
        ax3.fill_between(diameters.diam_mean.iloc[2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:] +
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:], alpha=0.3,
                         facecolor=colors_lab[j])
        ax3.fill_between(diameters.diam_mean.iloc[2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:] -
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:], where=((
                                                                                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[
                                                                                                         j,
                                                                                                         2:] -
                                                                                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[
                                                                                                         j,
                                                                                                         2:]) > 0),
                         alpha=0.3, facecolor=colors_lab[j])
    if title == 'Diffusive flux':
        ax3.axvline(x=diameters.diam_mean[4], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        ax3.axvline(x=diameters.diam_mean[14], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
    i = 1
    ax4 = all_axes[3]  # Right panel Iceland
    for j in range(psd_data_smps_wd_u_star_avg_dlogd_norm_lim[1].shape[0]):
        ax4.plot(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2],
                 markersize=14, color=colors_lab[j])
        ax4.fill_between(diameters_smps.diam_mean.iloc[1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2] +
                         se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2], alpha=0.3,
                         facecolor=colors_lab[j])
        ax4.fill_between(diameters_smps.diam_mean.iloc[1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2] -
                         se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2], where=((
                                                                                                        psd_data_smps_wd_u_star_avg_dlogd_norm_lim[
                                                                                                            i].iloc[
                                                                                                        j, 1:-2] -
                                                                                                        se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[
                                                                                                            i].iloc[
                                                                                                        j, 1:-2]) > 0),
                         alpha=0.3, facecolor=colors_lab[j])
    for s, ax in enumerate(all_axes):
        if s < 2:
            ax.set_ylim(ymin_top, ymax_top)
            ax.set_title(titles_subplots[s], fontsize=25)
            ax.set_ylabel(lab_var_top, fontsize=25)
            ax.set_xscale('log')
            ax.set_yscale('log')
        else:
            ax.set_ylim(ymin_bottom, ymax_bottom)
            ax.set_ylabel(lab_var_bottom, fontsize=25)
            ax.set_xscale('log')
            ax.yaxis.set_minor_locator(AutoMinorLocator())
        ax.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=25)
        ax.set_xlim(0.18, 43)  # (0.01,43)
        plt.rc('ytick', labelsize=21)
        plt.rc('xtick', labelsize=21)
        ax.grid(b=True, which='major', color='k', linestyle='-')
        ax.grid(b=True, which='minor', color='grey', linestyle='--')
        # ax1.title.set_text(titles_subplots[i])
        # ax1.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=22)
    if title == 'Diffusive flux':
        ax4.axvline(x=diameters_smps.diam_mean[1], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        ax4.axvline(x=diameters_smps.diam_mean[11], color='darkred', linestyle='dashed', linewidth=4, zorder=0)

    # Extra subplots
    ax5 = extra_axes[0]
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.shape[0]):
        ax5.plot(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:],
                 markersize=17, color=colors_lab[j])
        ax5.fill_between(diameters.diam_mean.iloc[2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:] +
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:], alpha=0.3,
                         facecolor=colors_lab[j])
        ax5.fill_between(diameters.diam_mean.iloc[2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:] -
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:], where=((
                                                                                                                   psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[
                                                                                                                   j,
                                                                                                                   2:] -
                                                                                                                   se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[
                                                                                                                   j,
                                                                                                                   2:]) > 0),
                         alpha=0.3, facecolor=colors_lab[j])

    ax6 = extra_axes[1] #Right panel Iceland
    for j in range(psd_data_smps_wd_u_star_avg_dlogd_norm_lim[1].shape[0]):
        ax6.plot(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2],
                 markersize=17, color=colors_lab[j])
        ax6.fill_between(diameters_smps.diam_mean.iloc[1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2] +
                         se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2], alpha=0.3,
                         facecolor=colors_lab[j])
        ax6.fill_between(diameters_smps.diam_mean.iloc[1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2] -
                         se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2], where=((
                                                                                                             psd_data_smps_wd_u_star_avg_dlogd_norm_lim[
                                                                                                                 i].iloc[
                                                                                                             j, 1:-2] -
                                                                                                             se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[
                                                                                                                 i].iloc[
                                                                                                             j, 1:-2]) > 0),
                         alpha=0.3, facecolor=colors_lab[j])
        ax6.grid(b=True, which='major', color='k', linestyle='-')
    for s, ax10 in enumerate(extra_axes):
        ax10.set_ylim(ymin_bottom, ymax_bottom)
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
        ax10.axvline(x=diameters_smps.diam_mean[1], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        ax10.axvline(x=diameters_smps.diam_mean[11], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        # ax1.title.set_text(titles_subplots[i])

    fig.text(0.074, 0.89, '(a)', fontsize=26)
    fig.text(0.515, 0.89, '(b)', fontsize=26)
    fig.text(0.074, 0.472, '(c)', fontsize=26)
    fig.text(0.515, 0.472, '(d)', fontsize=26)
    if title == 'Diffusive flux' and lab_var_top == 'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)':
        title = 'Number diffusive flux'
    elif title == 'Diffusive flux' and lab_var_top == 'd$\mathregular{F_m}$/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)':
        title = 'Mass diffusive flux'
    fig.suptitle(title, fontsize=29, y=0.95)
    fig.tight_layout()
    fig.set_size_inches(14, 13)
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=200)


if fig4_nb_flux == True:
    plot_comparison_morocco_iceland('Diffusive flux',
                                    'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)',
                                    'Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$',
                                    F_diffusive_nb_u_star_avg_dlogd,
                                    se_F_diffusive_nb_u_star_avg_dlogd,
                                    F_diffusive_nb_wd_u_star_avg_dlogd_iceland_com,
                                    se_F_diffusive_nb_wd_u_star_avg_dlogd_iceland_com,
                                    F_diffusive_nb_u_star_avg_dlogd_norm_lim,
                                    se_F_diffusive_nb_u_star_avg_dlogd_norm_lim,
                                    F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com,
                                    se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com,
                                    nb_samples_F_diffusive_nb_u_star_avg_dlogd,
                                    nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_iceland_com,
                                    diameters_aggreg_mor, diameters_aggreg_iceland, u_star_la_ice,
                                    path_folder,
                                    'fig4_Fn_Morocco_Iceland_integrated_resolution_everything_pos_065_27_extended_norm')
if fig5_mass_flux == True:
    plot_comparison_morocco_iceland('Diffusive flux',
                                    'd$\mathregular{F_m}$/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)',
                                    'Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$',
                                    F_diffusive_mass_u_star_avg_dlogd,
                                    se_F_diffusive_mass_u_star_avg_dlogd,
                                    F_diffusive_mass_wd_u_star_avg_dlogd_iceland_com,
                                    se_F_diffusive_mass_wd_u_star_avg_dlogd_iceland_com,
                                    F_diffusive_mass_u_star_avg_dlogd_norm_lim,
                                    se_F_diffusive_mass_u_star_avg_dlogd_norm_lim,
                                    F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com,
                                    se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com,
                                    nb_samples_F_diffusive_mass_u_star_avg_dlogd,
                                    nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_iceland_com,
                                    diameters_aggreg_mor, diameters_aggreg_iceland, u_star_la_ice,
                                    path_folder,
                                    'fig5_Fm_Morocco_Iceland_integrated_resolution_everything_pos_065_27_extended_norm')

#We introduce now the soil PSDs
#We load the data from Morocco
path_file='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/soil_psds/paved_sed_vol_fract.nc'
paved_sed_vol_fract, diameters=open_netcdf_psd_soil(path_file)
path_file='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/soil_psds/crust_vol_fract.nc'
crust_vol_fract, diameters=open_netcdf_psd_soil(path_file)
#We load the data from Iceland
path_file='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev2/soil_psds/surf_vol_fract.nc'
surf_vol_fract, diameters=open_netcdf_psd_soil(path_file)
path_file='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev2/soil_psds/ripple_vol_fract.nc'
ripple_vol_fract, diameters=open_netcdf_psd_soil(path_file)


#Focus on the common sizes with Fidas
#Bin 33 (0.89-1.002)microns
#Bin 30 (0.632-0.70)microns
#Bin 58 (14.158-15.886)microns
min_bin_soil=30
max_bin_soil=58

#Volume
crust_wet_renorm_mean=(crust_vol_fract['mean_crust_vol_frac_wet']/100)/((crust_vol_fract['mean_crust_vol_frac_wet']/100).iloc[min_bin_soil:max_bin_soil]).sum()[0]
crust_dry_renorm_mean=(crust_vol_fract['mean_crust_vol_frac_dry']/100)/((crust_vol_fract['mean_crust_vol_frac_dry']/100).iloc[min_bin_soil:max_bin_soil]).sum()[0]
crust_wet_renorm_median=(crust_vol_fract['median_crust_vol_frac_wet']/100)/((crust_vol_fract['median_crust_vol_frac_wet']/100).iloc[min_bin_soil:max_bin_soil]).sum()[0]
crust_dry_renorm_median=(crust_vol_fract['median_crust_vol_frac_dry']/100)/((crust_vol_fract['median_crust_vol_frac_dry']/100).iloc[min_bin_soil:max_bin_soil]).sum()[0]

ripple_wet_renorm_mean=(ripple_vol_fract['mean_ripple_vol_frac_wet']/100)/((ripple_vol_fract['mean_ripple_vol_frac_wet']/100).iloc[min_bin_soil:max_bin_soil]).sum()[0]
ripple_dry_renorm_mean=(ripple_vol_fract['mean_ripple_vol_frac_dry']/100)/((ripple_vol_fract['mean_ripple_vol_frac_dry']/100).iloc[min_bin_soil:max_bin_soil]).sum()[0]
ripple_wet_renorm_median=(ripple_vol_fract['median_ripple_vol_frac_wet']/100)/((ripple_vol_fract['median_ripple_vol_frac_wet']/100).iloc[min_bin_soil:max_bin_soil]).sum()[0]
ripple_dry_renorm_median=(ripple_vol_fract['median_ripple_vol_frac_dry']/100)/((ripple_vol_fract['median_ripple_vol_frac_dry']/100).iloc[min_bin_soil:max_bin_soil]).sum()[0]

paved_sed_wet_renorm_mean=(paved_sed_vol_fract['mean_paved_sed_vol_frac_wet']/100)/((paved_sed_vol_fract['mean_paved_sed_vol_frac_wet']/100).iloc[min_bin_soil:max_bin_soil]).sum()[0]
paved_sed_dry_renorm_mean=(paved_sed_vol_fract['mean_paved_sed_vol_frac_dry']/100)/((paved_sed_vol_fract['mean_paved_sed_vol_frac_dry']/100).iloc[min_bin_soil:max_bin_soil]).sum()[0]
paved_sed_wet_renorm_median=(paved_sed_vol_fract['median_paved_sed_vol_frac_wet']/100)/((paved_sed_vol_fract['median_paved_sed_vol_frac_wet']/100).iloc[min_bin_soil:max_bin_soil]).sum()[0]
paved_sed_dry_renorm_median=(paved_sed_vol_fract['median_paved_sed_vol_frac_dry']/100)/((paved_sed_vol_fract['median_paved_sed_vol_frac_dry']/100).iloc[min_bin_soil:max_bin_soil]).sum()[0]

surf_wet_renorm_mean=(surf_vol_fract['mean_surf_vol_frac_wet']/100)/((surf_vol_fract['mean_surf_vol_frac_wet']/100).iloc[min_bin_soil:max_bin_soil]).sum()[0]
surf_dry_renorm_mean=(surf_vol_fract['mean_surf_vol_frac_dry']/100)/((surf_vol_fract['mean_surf_vol_frac_dry']/100).iloc[min_bin_soil:max_bin_soil]).sum()[0]
surf_wet_renorm_median=(surf_vol_fract['median_surf_vol_frac_wet']/100)/((surf_vol_fract['median_surf_vol_frac_wet']/100).iloc[min_bin_soil:max_bin_soil]).sum()[0]
surf_dry_renorm_median=(surf_vol_fract['median_surf_vol_frac_dry']/100)/((surf_vol_fract['median_surf_vol_frac_dry']/100).iloc[min_bin_soil:max_bin_soil]).sum()[0]


dlnd = [(math.log(diameters.diam_max.iloc[idx] * pow(10, -6)) - math.log(diameters.diam_min.iloc[idx] * pow(10, -6))) for idx in range(len(diameters))]
crust_wet_renorm_mean_dlnd=(crust_wet_renorm_mean)[0]/dlnd
crust_dry_renorm_mean_dlnd=(crust_dry_renorm_mean)[0]/dlnd
ripple_wet_renorm_mean_dlnd=(ripple_wet_renorm_mean)[0]/dlnd
ripple_dry_renorm_mean_dlnd=(ripple_dry_renorm_mean)[0]/dlnd
paved_sed_wet_renorm_mean_dlnd=(paved_sed_wet_renorm_mean)[0]/dlnd
paved_sed_dry_renorm_mean_dlnd=(paved_sed_dry_renorm_mean)[0]/dlnd
surf_wet_renorm_mean_dlnd=(surf_wet_renorm_mean)[0]/dlnd
surf_dry_renorm_mean_dlnd=(surf_dry_renorm_mean)[0]/dlnd


surf_dry_mean_nb = (surf_vol_fract['mean_surf_vol_frac_dry'][0]/100)* 6 / (math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3))
surf_dry_renorm_mean_nb_fraction=surf_dry_mean_nb/(surf_dry_mean_nb.iloc[min_bin_soil:max_bin_soil].sum())
surf_dry_renorm_mean_dlnd_nb=surf_dry_renorm_mean_nb_fraction/dlnd
surf_wet_mean_nb = (surf_vol_fract['mean_surf_vol_frac_wet'][0]/100)* 6 / (math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3))
surf_wet_renorm_mean_nb_fraction=surf_wet_mean_nb/(surf_wet_mean_nb.iloc[min_bin_soil:max_bin_soil].sum())
surf_wet_renorm_mean_dlnd_nb=surf_wet_renorm_mean_nb_fraction/dlnd

paved_sed_dry_mean_nb = (paved_sed_vol_fract['mean_paved_sed_vol_frac_dry'][0]/100) * 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3))
paved_sed_dry_renorm_mean_nb_fraction=paved_sed_dry_mean_nb/(paved_sed_dry_mean_nb.iloc[min_bin_soil:max_bin_soil].sum())
paved_sed_dry_renorm_mean_dlnd_nb=paved_sed_dry_renorm_mean_nb_fraction/dlnd
paved_sed_wet_mean_nb = (paved_sed_vol_fract['mean_paved_sed_vol_frac_wet'][0]/100) * 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3))
paved_sed_wet_renorm_mean_nb_fraction=paved_sed_wet_mean_nb/(paved_sed_wet_mean_nb.iloc[min_bin_soil:max_bin_soil].sum())
paved_sed_wet_renorm_mean_dlnd_nb=paved_sed_wet_renorm_mean_nb_fraction/dlnd


if fig_soil_psds==True:
    #Plots in volume
    #Whole range Morocco
    fig=plt.figure()
    plt.plot(diameters.diam_mean, ((crust_vol_fract['mean_crust_vol_frac_wet'][0])/100)/dlnd,label='Mean crust wet',color='green',linestyle='dashed')
    plt.plot(diameters.diam_mean, ((crust_vol_fract['mean_crust_vol_frac_dry'][0])/100)/dlnd,label='Mean crust dry',color='green',linestyle='solid')
    plt.plot(diameters.diam_mean, ((paved_sed_vol_fract['mean_paved_sed_vol_frac_wet'][0])/100)/dlnd,label='Mean paved sediment wet',color='orange',linestyle='dashed')
    plt.plot(diameters.diam_mean, ((paved_sed_vol_fract['mean_paved_sed_vol_frac_dry'][0])/100)/dlnd,label='Mean paved sediment dry',color='orange',linestyle='solid')

    plt.xlabel('Mean diameter, $\mathregular{D_i}$ (µm)',size=14)
    plt.ylabel('dV/dln$\mathregular{D_i}$',size=14)
    plt.gca().minorticks_on()
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
    plt.xscale('log')
    plt.legend(ncol=2,loc='upper left')
    plt.ylim(0,0.6)
    fig.savefig(path_folder + 'fig_supp_soilPSD_morocco_vol.png', bbox_inches='tight', dpi=200)

    #Common range with Fidas Morocco
    fig=plt.figure()
    plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], crust_wet_renorm_mean_dlnd[min_bin_soil:max_bin_soil],label='Mean crust wet',color='green',linestyle='dashed')
    plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], crust_dry_renorm_mean_dlnd[min_bin_soil:max_bin_soil],label='Mean crust dry',color='green',linestyle='solid')
    plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], paved_sed_wet_renorm_mean_dlnd[min_bin_soil:max_bin_soil],label='Mean paved sediment wet',color='orange',linestyle='dashed')
    plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], paved_sed_dry_renorm_mean_dlnd[min_bin_soil:max_bin_soil],label='Mean paved sediment dry',color='orange',linestyle='solid')

    plt.xlabel('Mean diameter, $\mathregular{D_i}$ (µm)',size=14)
    plt.ylabel('dV/dln$\mathregular{D_i}$',size=14)
    plt.gca().minorticks_on()
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
    plt.xscale('log')
    plt.legend(ncol=2,loc='lower right')
    fig.savefig(path_folder + 'fig_supp_soilPSD_morocco_vol_cutted.png', bbox_inches='tight', dpi=200)

    #Whole range Iceland
    fig=plt.figure()
    plt.plot(diameters.diam_mean, ((surf_vol_fract['mean_surf_vol_frac_wet'][0])/100)/dlnd,label='Mean top of sediment wet',color='green',linestyle='dashed')
    plt.plot(diameters.diam_mean, ((surf_vol_fract['mean_surf_vol_frac_dry'][0])/100)/dlnd,label='Mean top of sediment dry',color='green',linestyle='solid')
    plt.xlabel('Mean diameter, $\mathregular{D_i}$ (µm)',size=14)
    plt.ylabel('dV/dln$\mathregular{D_i}$',size=14)
    plt.gca().minorticks_on()
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
    plt.xscale('log')
    plt.legend(ncol=2,loc='upper left')
    plt.ylim(0,0.6)
    fig.savefig(path_folder + 'fig_supp_soilPSD_iceland_vol.png', bbox_inches='tight', dpi=200)

    #Common range with Fidas Iceland
    fig=plt.figure()
    plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], surf_wet_renorm_mean_dlnd[min_bin_soil:max_bin_soil],label='Mean top of sediment wet',color='green',linestyle='dashed')
    plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], surf_dry_renorm_mean_dlnd[min_bin_soil:max_bin_soil],label='Mean top of sediment dry',color='green',linestyle='solid')

    plt.xlabel('Mean diameter, $\mathregular{D_i}$ (µm)',size=14)
    plt.ylabel('dV/dln$\mathregular{D_i}$',size=14)
    plt.gca().minorticks_on()
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
    plt.xscale('log')
    plt.legend(loc='upper right')
    fig.savefig(path_folder + 'fig_supp_soilPSD_iceland_vol_cutted.png', bbox_inches='tight', dpi=200)


    #Plots in number
    #Whole range Morocco
    fig=plt.figure()
    plt.plot(diameters.diam_mean, (((crust_vol_fract['mean_crust_vol_frac_wet'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3)))/((crust_vol_fract['mean_crust_vol_frac_wet'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3))).sum())/dlnd,label='Mean crust wet',color='green',linestyle='dashed')
    plt.plot(diameters.diam_mean, (((crust_vol_fract['mean_crust_vol_frac_dry'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3)))/((crust_vol_fract['mean_crust_vol_frac_dry'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3))).sum())/dlnd,label='Mean crust dry',color='green',linestyle='solid')

    plt.plot(diameters.diam_mean, (((paved_sed_vol_fract['mean_paved_sed_vol_frac_wet'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3)))/((paved_sed_vol_fract['mean_paved_sed_vol_frac_wet'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3))).sum())/dlnd,label='Mean paved sediment wet',color='orange',linestyle='dashed')
    plt.plot(diameters.diam_mean, (((paved_sed_vol_fract['mean_paved_sed_vol_frac_dry'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3)))/((paved_sed_vol_fract['mean_paved_sed_vol_frac_dry'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3))).sum())/dlnd,label='Mean paved sediment dry',color='orange',linestyle='solid')
    plt.xlabel('Mean diameter, $\mathregular{D_i}$ (µm)',size=14)
    plt.ylabel('dN/dln$\mathregular{D_i}$',size=14)
    plt.gca().minorticks_on()
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
    plt.xscale('log')
    plt.legend(loc='upper right')
    plt.ylim(0,1.5)
    fig.savefig(path_folder + 'fig_supp_soilPSD_morocco_nb.png', bbox_inches='tight', dpi=200)

    #Whole range Iceland
    fig=plt.figure()
    plt.plot(diameters.diam_mean, (((surf_vol_fract['mean_surf_vol_frac_wet'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3)))/((surf_vol_fract['mean_surf_vol_frac_wet'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3))).sum())/dlnd,label='Mean top of sediment wet',color='green',linestyle='dashed')
    plt.plot(diameters.diam_mean, (((surf_vol_fract['mean_surf_vol_frac_dry'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3)))/((surf_vol_fract['mean_surf_vol_frac_dry'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3))).sum())/dlnd,label='Mean top of sediment dry',color='green',linestyle='solid')

    plt.xlabel('Mean diameter, $\mathregular{D_i}$ (µm)',size=14)
    plt.ylabel('dN/dln$\mathregular{D_i}$',size=14)
    plt.gca().minorticks_on()
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
    plt.xscale('log')
    plt.legend(loc='upper right')
    plt.ylim(0,1.5)
    fig.savefig(path_folder + 'fig_supp_soilPSD_iceland_nb.png', bbox_inches='tight', dpi=200)

    #Common range with Fidas Morocco
    fig=plt.figure()
    plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], paved_sed_wet_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil],label='Mean paved sediment wet',color='green',linestyle='dashed')
    plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], paved_sed_dry_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil],label='Mean paved sediment dry',color='green',linestyle='solid')

    plt.xlabel('Mean diameter, $\mathregular{D_i}$ (µm)',size=14)
    plt.ylabel('dN/dln$\mathregular{D_i}$',size=14)
    plt.gca().minorticks_on()
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
    plt.xscale('log')
    plt.legend(loc='upper right')
    plt.ylim(0,2.6)
    fig.savefig(path_folder + 'fig_supp_soilPSD_morocco_nb_cutted.png', bbox_inches='tight', dpi=200)

    #Common range with Fidas Iceland
    fig=plt.figure()
    plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], surf_wet_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil],label='Mean top of sediment wet',color='green',linestyle='dashed')
    plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], surf_dry_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil],label='Mean top of sediment dry',color='green',linestyle='solid')

    plt.xlabel('Mean diameter, $\mathregular{D_i}$ (µm)',size=14)
    plt.ylabel('dN/dln$\mathregular{D_i}$',size=14)
    plt.gca().minorticks_on()
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
    plt.xscale('log')
    plt.legend(loc='upper right')
    plt.ylim(0,2.6)
    fig.savefig(path_folder + 'fig_supp_soilPSD_iceland_nb_cutted.png', bbox_inches='tight', dpi=200)



#We apply the BFT
dD=diameters.diam_max-diameters.diam_min
lamda=14
#We consider the whole size range of the fully disturbed soil PSD
#Morocco
#We determine the accumulated volume fraction
vol_frac_tot_morocco=[]
for i,idx in enumerate(paved_sed_vol_fract['mean_paved_sed_vol_frac_wet'][0]):
    vol_frac=((paved_sed_vol_fract['mean_paved_sed_vol_frac_wet'][0]/100).iloc[0:(i+1)]).sum()
    vol_frac_tot_morocco.append(vol_frac)
other_terms_dN_morocco= diameters['diam_mean'].apply(lambda x: (math.exp(-(x/lamda)**3))/x**2)
other_terms_dV_morocco= diameters['diam_mean'].apply(lambda x: x*(math.exp(-(x/lamda)**3)))

other_terms_dN_dDmorocco= diameters['diam_mean'].apply(lambda x: (math.exp(-(x/lamda)**3))/x**3)
other_terms_dV_dDmorocco= diameters['diam_mean'].apply(lambda x: (math.exp(-(x/lamda)**3)))

dN_dlnD_morocco=(vol_frac_tot_morocco*other_terms_dN_morocco)/(vol_frac_tot_morocco*other_terms_dN_dDmorocco*dD).sum()
dV_dlnD_morocco=(vol_frac_tot_morocco*other_terms_dV_morocco)/(vol_frac_tot_morocco*other_terms_dV_dDmorocco*dD).sum()


#Iceland
vol_frac_tot_iceland=[]
for i,idx in enumerate(surf_vol_fract['mean_surf_vol_frac_wet'][0]):
    vol_frac=((surf_vol_fract['mean_surf_vol_frac_wet'][0]/100).iloc[0:(i+1)]).sum()
    vol_frac_tot_iceland.append(vol_frac)
other_terms_dN_iceland= diameters['diam_mean'].apply(lambda x: (math.exp(-(x/lamda)**3))/x**2)
other_terms_dV_iceland= diameters['diam_mean'].apply(lambda x: x*(math.exp(-(x/lamda)**3)))

other_terms_dN_dDiceland= diameters['diam_mean'].apply(lambda x: (math.exp(-(x/lamda)**3))/x**3)
other_terms_dV_dDiceland= diameters['diam_mean'].apply(lambda x: (math.exp(-(x/lamda)**3)))


dN_dlnD_iceland=(vol_frac_tot_iceland*other_terms_dN_iceland)/(vol_frac_tot_iceland*other_terms_dN_dDiceland*dD).sum()
dV_dlnD_iceland=(vol_frac_tot_iceland*other_terms_dV_iceland)/(vol_frac_tot_iceland*other_terms_dV_dDiceland*dD).sum()


#Focus on the common sizes with Fidas
#Bin 33 (0.89-1.002)microns
#Bin 30 (0.632-0.70)microns
#Bin 58 (14.158-15.886)microns
min_bin_soil=30
max_bin_soil=58
#We focus on the range 0.65 to 17.82microns
#We renormalize in this range
dN_dlnD_renorm_morocco=dN_dlnD_morocco.iloc[min_bin_soil:max_bin_soil]/(dN_dlnD_morocco.iloc[min_bin_soil:max_bin_soil]*dD[min_bin_soil:max_bin_soil]/diameters.diam_mean[min_bin_soil:max_bin_soil]).sum()
dV_dlnD_renorm_morocco=dV_dlnD_morocco.iloc[min_bin_soil:max_bin_soil]/(dV_dlnD_morocco.iloc[min_bin_soil:max_bin_soil]*dD[min_bin_soil:max_bin_soil]/diameters.diam_mean[min_bin_soil:max_bin_soil]).sum()
dN_dlnD_renorm_iceland=dN_dlnD_iceland.iloc[min_bin_soil:max_bin_soil]/(dN_dlnD_iceland.iloc[min_bin_soil:max_bin_soil]*dD[min_bin_soil:max_bin_soil]/diameters.diam_mean[min_bin_soil:max_bin_soil]).sum()
dV_dlnD_renorm_iceland=dV_dlnD_iceland.iloc[min_bin_soil:max_bin_soil]/(dV_dlnD_iceland.iloc[min_bin_soil:max_bin_soil]*dD[min_bin_soil:max_bin_soil]/diameters.diam_mean[min_bin_soil:max_bin_soil]).sum()

###plot comparison morocco and iceland + soil PSDs
###plot comparison morocco and iceland

###plot comparison morocco and iceland + soil PSDs
###plot comparison morocco and iceland
def plot_comparison_morocco_iceland_fig6(title, lab_var_top, lab_var_bottom,
                                    dN_dlnD_renorm_morocco,dN_dlnD_renorm_iceland,
                                    paved_sed_wet_renorm_mean_dlnd_nb,paved_sed_dry_renorm_mean_dlnd_nb,
                                    surf_wet_renorm_mean_dlnd_nb,surf_dry_renorm_mean_dlnd_nb,
                                    dV_dlnD_renorm_morocco, dV_dlnD_renorm_iceland, paved_sed_wet_renorm_mean_dlnd,
                                    paved_sed_dry_renorm_mean_dlnd,
                                    surf_wet_renorm_mean_dlnd, surf_dry_renorm_mean_dlnd,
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
                                    diameters,diameters_smps,diameterss, u_star_law,
                                    path_folder, name):
    # title can be 'Upper fidas', 'Lower fidas' or 'Diffusive flux'
    # mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
    #            np.log(diameters.diam_max) - np.log(diameters.diam_min))
    # lab='dN/dlogd (# m⁻³)' or 'Norm. dN/dlogd' or 'dM/dlogd (μgm⁻³)' or 'Norm. dM/dlogd'
    # type_events can be 'haboobs' or 'regular' or 'all'
    plt.rc('ytick', labelsize=21)
    plt.rc('xtick', labelsize=21)

    labels_u_star_intervals = np.sort(u_star_law.intervals.unique())
    labels_u_star_intervals = labels_u_star_intervals[0:-1]
    colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
                  'black']

    if lab_var_top == 'Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$' and title == 'Diffusive flux':
        ymin_top = 1 * 10 ** (-4)
        ymax_top = 0.9
        y_top0_2 = 0.453+0.428
        # y_bottom0 = 0.30
        y_bottom0_2 = 0.322+0.428
        x_left0_2 = 0.329
        x_right0_2 = 0.461
        x_left1_2 = 0.767
        x_right1_2 = 0.899
    if lab_var_bottom == 'Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$' and title == 'Diffusive flux':
        ymin_bottom = 1 * 10 ** (-4)
        ymax_bottom = 1.7
        y_top0 = 0.44
        y_bottom0 = 0.24
        x_left0 = 0.18
        x_right0 = 0.340
        x_left1 = 0.619
        x_right1 = 0.769

    # titles_subplots = ['Wind Dir.: (≥330º - ≤360º) & (≥0º - <150º)','Wind Dir.: (≥150º - <330º) ',]
    titles_subplots = ['Morocco','Iceland' ]

    gs_top = plt.GridSpec(3, 2, hspace=0.06,wspace=0.3, height_ratios=[1.3, 0.3, 1.3])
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

    gs_extra1_u = plt.GridSpec(1, 1, top=y_top0_2, bottom=y_bottom0_2, left=x_left0_2, right=x_right0_2)
    gs_extra2_u = plt.GridSpec(1, 1, top=y_top0_2, bottom=y_bottom0_2, left=x_left1_2, right=x_right1_2)
    extra_axes_u = []
    extra1_u = fig.add_subplot(gs_extra1_u[0, 0])
    extra2_u = fig.add_subplot(gs_extra2_u[0, 0])

    extra_axes_u = [extra1_u, extra2_u]

    extra_axes = []
    extra1 = fig.add_subplot(gs_extra1[0, 0])
    extra2 = fig.add_subplot(gs_extra2[0, 0])

    extra_axes = [extra1, extra2]

    # Top subplots
    ax1 = all_axes[0] #left panel Morocco
    ax1.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_morocco, '-', color='black', lw=4)
    ax1.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_morocco, '--', color='lime', lw=4, label='BFT λ=12')
    ax1.plot(diameterss.diam_mean[26:59], paved_sed_wet_renorm_mean_dlnd_nb[26:59], linestyle='dotted',
             color='black', lw=3, label='FDPSD')
    ax1.plot(diameterss.diam_mean[26:59], paved_sed_dry_renorm_mean_dlnd_nb[26:59],
             color='black', lw=3, label='MDPSD')
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd.shape[0]):
        ax1.plot(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                 markersize=17, color=colors_lab[j], label='data')
        ax1.fill_between(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:] +
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:], alpha=0.3,
                         facecolor=colors_lab[j])
        ax1.fill_between(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:] -
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                         where=((psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:]) > 0), alpha=0.3,
                         facecolor=colors_lab[j])
    #if title=='Diffusive flux':
        #ax1.axvline(x=diameters.diam_mean[2], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
    handles, labels = ax1.get_legend_handles_labels()
    labs_int = []
    for s, ind in enumerate(labels_u_star_intervals):
        labs_int.append('u$_{*}$(ms⁻¹)∈'+labels_u_star_intervals[s])
    labs_int_reg = labels[0:3]+labs_int
    l1 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='black', lw=5)
    l2 = Line2D([0, 1], [0.5, 0.5], linestyle="dashed", color='lime', lw=5)
    l2.set_dashes([2, 1])
    leg = ax1.legend([(l1,l2),handles[1],handles[2],handles[3],handles[4],handles[5],handles[6],handles[7],handles[8],handles[9],handles[10]], labs_int_reg,loc='lower left', bbox_to_anchor=(-0.10, -0.33), ncol=6,fontsize=12, columnspacing=0.4,handlelength=1,frameon=False)
    leg_lines = leg.get_lines()
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    ax2 = all_axes[1] #right panel Iceland
    i=1 #This is to only plot the wind sector from western
    for j in range(psd_data_smps_wd_u_star_avg_dlogd[1].shape[0]):
        ax2.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_iceland, '-',color='black',lw=4)
        ax2.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_iceland, '--',color='lime',lw=4)
        ax2.plot(diameterss.diam_mean[31:62], surf_wet_renorm_mean_dlnd_nb[31:62],linestyle='dotted',
                 color='black',lw=3)
        ax2.plot(diameterss.diam_mean[31:62], surf_dry_renorm_mean_dlnd_nb[31:62],
                 color='black',lw=3)
        ax2.plot(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                 markersize=17, color=colors_lab[j], label='data')
        ax2.fill_between(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2] +
                         se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2], alpha=0.3,
                         facecolor=colors_lab[j])
        ax2.fill_between(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2] -
                         se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                         where=((psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2] -
                                 se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2]) > 0), alpha=0.3,
                         facecolor=colors_lab[j])
    #if title=='Diffusive flux':
        #ax2.axvline(x=diameters_smps.diam_mean[2], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
        #ax2.axvline(x=diameters_smps.diam_mean[13], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
    # Extra subplots top plots
    ax7 = extra_axes_u[0]
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd.shape[0]):
        ax7.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_morocco, '-',color='black',lw=4)
        ax7.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_morocco, '--',color='lime',lw=4)
        ax7.plot(diameterss.diam_mean[26:59], paved_sed_wet_renorm_mean_dlnd_nb[26:59],linestyle='dotted',
                 color='black',lw=3)
        ax7.plot(diameterss.diam_mean[26:59], paved_sed_dry_renorm_mean_dlnd_nb[26:59],
                 color='black',lw=3)
        ax7.plot(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                 markersize=17, color=colors_lab[j], label='data')
        ax7.fill_between(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:] +
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:], alpha=0.3,
                         facecolor=colors_lab[j])
        ax7.fill_between(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:] -
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                         where=((psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:]) > 0), alpha=0.3,
                         facecolor=colors_lab[j])

    ax8 = extra_axes_u[1] #Right panel Iceland
    for j in range(psd_data_smps_wd_u_star_avg_dlogd[1].shape[0]):
        ax8.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_iceland, '-',color='black',lw=4)
        ax8.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_iceland, '--',color='lime',lw=4)
        ax8.plot(diameterss.diam_mean[31:62], surf_wet_renorm_mean_dlnd_nb[31:62],linestyle='dotted',
                 color='black',lw=3)
        ax8.plot(diameterss.diam_mean[31:62], surf_dry_renorm_mean_dlnd_nb[31:62],
                 color='black',lw=3)
        ax8.plot(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                 markersize=17, color=colors_lab[j], label='data')
        ax8.fill_between(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2] +
                         se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2], alpha=0.3,
                         facecolor=colors_lab[j])
        ax8.fill_between(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2] -
                         se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                         where=((psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2] -
                                 se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2]) > 0), alpha=0.3,
                         facecolor=colors_lab[j])
    for s, ax11 in enumerate(extra_axes_u):
        ax11.set_ylim(ymin_top, ymax_top)
        ax11.set_xlim(0.18, 43)  # (0.01,43)
        plt.rc('ytick', labelsize=21)
        plt.rc('xtick', labelsize=21)
        ax11.set_xscale('log')
        ax11.set_yscale('log')
        y_minor = mticker.LogLocator(base=10.0, subs=np.arange(1.0, 10.0) * 0.1, numticks=10)
        ax11.yaxis.set_minor_locator(y_minor)
        ax11.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax11.xaxis.set_minor_locator(y_minor)
        ax11.xaxis.set_minor_formatter(mticker.NullFormatter())
        log_locator_major = mticker.LogLocator(base=10.0, numticks=2)
        ax11.yaxis.set_major_locator(log_locator_major)
        # Set major locator for x-axis with base 10
        ax11.xaxis.set_major_locator(mticker.LogLocator(base=10.0))
        ax11.grid(b=True, which='major', color='k', linestyle='-')
        ax11.grid(b=True, which='minor', color='grey', linestyle='--')
        ax11.axvline(x=diameters_smps.diam_mean[1], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        ax11.axvline(x=diameters_smps.diam_mean[11], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        # ax1.title.set_text(titles_subplots[i])
# Bottom subplots
    ax3 = all_axes[2]  #left panel Morocco
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.shape[0]):
        ax3.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_morocco, '-',color='black',lw=4)
        ax3.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_morocco, '--',color='lime',lw=4)
        ax3.plot(diameterss.diam_mean[26:59], paved_sed_wet_renorm_mean_dlnd[26:59],linestyle='dotted',
                 color='black',lw=3)
        ax3.plot(diameterss.diam_mean[26:59], paved_sed_dry_renorm_mean_dlnd[26:59],
                 color='black',lw=3)
        ax3.plot(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:],
                 markersize=17, color=colors_lab[j])
        ax3.fill_between(diameters.diam_mean.iloc[2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:] +
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:], alpha=0.3,
                         facecolor=colors_lab[j])
        ax3.fill_between(diameters.diam_mean.iloc[2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:] -
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:], where=((
                                                                                                                   psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[
                                                                                                                   j,
                                                                                                                   2:] -
                                                                                                                   se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[
                                                                                                                   j,
                                                                                                                   2:]) > 0),
                         alpha=0.3, facecolor=colors_lab[j])
    if title=='Diffusive flux':
        ax3.axvline(x=diameters.diam_mean[4], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        ax3.axvline(x=diameters.diam_mean[14], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
    i=1
    ax4 = all_axes[3] #Right panel Iceland
    for j in range(psd_data_smps_wd_u_star_avg_dlogd_norm_lim[1].shape[0]):
        ax4.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_iceland, '-',color='black',lw=4)
        ax4.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_iceland, '--',color='lime',lw=4)
        ax4.plot(diameterss.diam_mean[31:62], surf_wet_renorm_mean_dlnd[31:62],linestyle='dotted',
                 color='black',lw=3)
        ax4.plot(diameterss.diam_mean[31:62], surf_dry_renorm_mean_dlnd[31:62],
                 color='black',lw=3)
        ax4.plot(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2],
                 markersize=14, color=colors_lab[j])
        ax4.fill_between(diameters_smps.diam_mean.iloc[1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2] +
                         se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2], alpha=0.3,
                         facecolor=colors_lab[j])
        ax4.fill_between(diameters_smps.diam_mean.iloc[1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2] -
                         se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2], where=((
                                                                                                             psd_data_smps_wd_u_star_avg_dlogd_norm_lim[
                                                                                                                 i].iloc[
                                                                                                             j, 1:-2] -
                                                                                                             se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[
                                                                                                                 i].iloc[
                                                                                                             j, 1:-2]) > 0),
                         alpha=0.3, facecolor=colors_lab[j])
    for s,ax in enumerate(all_axes):
        if s<2:
            ax.set_ylim(ymin_top, ymax_top)
            ax.set_title(titles_subplots[s], fontsize=25)
            ax.set_ylabel(lab_var_top, fontsize=25)
            ax.set_xscale('log')
        else:
            ax.set_ylim(ymin_bottom, ymax_bottom)
            ax.set_ylabel(lab_var_bottom, fontsize=25)
            ax.set_xscale('log')
            ax.yaxis.set_minor_locator(AutoMinorLocator())
        ax.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=25)
        ax.set_xlim(0.18, 43) #(0.01,43)
        plt.rc('ytick', labelsize=21)
        plt.rc('xtick', labelsize=21)
        ax.grid(b=True, which='major', color='k', linestyle='-')
        ax.grid(b=True, which='minor', color='grey', linestyle='--')
        # ax1.title.set_text(titles_subplots[i])
        #ax1.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=22)
    if title=='Diffusive flux':
        ax4.axvline(x=diameters_smps.diam_mean[1], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        ax4.axvline(x=diameters_smps.diam_mean[11], color='darkred', linestyle='dashed', linewidth=4, zorder=0)

    # Extra subplots
    ax5 = extra_axes[0]
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.shape[0]):
        ax5.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_morocco, '-',color='black',lw=4)
        ax5.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_morocco, '--',color='lime',lw=4)
        ax5.plot(diameterss.diam_mean[26:59], paved_sed_wet_renorm_mean_dlnd[26:59],linestyle='dotted',
                 color='black',lw=3)
        ax5.plot(diameterss.diam_mean[26:59], paved_sed_dry_renorm_mean_dlnd[26:59],
                 color='black',lw=3)
        ax5.plot(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:],
                 markersize=17, color=colors_lab[j])
        ax5.fill_between(diameters.diam_mean.iloc[2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:] +
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:], alpha=0.3,
                         facecolor=colors_lab[j])
        ax5.fill_between(diameters.diam_mean.iloc[2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:] -
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:], where=((
                                                                                                                   psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[
                                                                                                                   j,
                                                                                                                   2:] -
                                                                                                                   se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[
                                                                                                                   j,
                                                                                                                   2:]) > 0),
                         alpha=0.3, facecolor=colors_lab[j])

    ax6 = extra_axes[1] #Right panel Iceland
    for j in range(psd_data_smps_wd_u_star_avg_dlogd_norm_lim[1].shape[0]):
        ax6.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_iceland, '-',color='black',lw=4)
        ax6.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_iceland, '--',color='lime',lw=4)
        ax6.plot(diameterss.diam_mean[31:62], surf_wet_renorm_mean_dlnd[31:62],linestyle='dotted',
                 color='black',lw=3)
        ax6.plot(diameterss.diam_mean[31:62], surf_dry_renorm_mean_dlnd[31:62],
                 color='black',lw=3)
        ax6.plot(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2],
                 markersize=17, color=colors_lab[j])
        ax6.fill_between(diameters_smps.diam_mean.iloc[1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2] +
                         se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2], alpha=0.3,
                         facecolor=colors_lab[j])
        ax6.fill_between(diameters_smps.diam_mean.iloc[1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2] -
                         se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2], where=((
                                                                                                             psd_data_smps_wd_u_star_avg_dlogd_norm_lim[
                                                                                                                 i].iloc[
                                                                                                             j, 1:-2] -
                                                                                                             se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[
                                                                                                                 i].iloc[
                                                                                                             j, 1:-2]) > 0),
                         alpha=0.3, facecolor=colors_lab[j])
        ax6.grid(b=True, which='major', color='k', linestyle='-')
    for s, ax10 in enumerate(extra_axes):
        ax10.set_ylim(ymin_bottom, ymax_bottom)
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
        ax10.axvline(x=diameters_smps.diam_mean[1], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        ax10.axvline(x=diameters_smps.diam_mean[11], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        # ax1.title.set_text(titles_subplots[i])


    fig.text(0.074, 0.89, '(a)', fontsize=26)
    fig.text(0.515, 0.89, '(b)', fontsize=26)
    fig.text(0.074, 0.427, '(c)', fontsize=26)
    fig.text(0.515, 0.427, '(d)', fontsize=26)
    fig.tight_layout()
    fig.set_size_inches(14, 13)
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=200)

if fig6_BFT==True:
    plot_comparison_morocco_iceland_fig6('Diffusive flux',
                                         'Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$',
                                         'Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$', dN_dlnD_renorm_morocco,
                                         dN_dlnD_renorm_iceland, paved_sed_wet_renorm_mean_dlnd_nb,
                                         paved_sed_dry_renorm_mean_dlnd_nb,
                                         surf_wet_renorm_mean_dlnd_nb, surf_dry_renorm_mean_dlnd_nb,
                                         dV_dlnD_renorm_morocco, dV_dlnD_renorm_iceland, paved_sed_wet_renorm_mean_dlnd,
                                         paved_sed_dry_renorm_mean_dlnd,
                                         surf_wet_renorm_mean_dlnd, surf_dry_renorm_mean_dlnd,
                                         F_diffusive_nb_u_star_avg_dlogd_norm_lim,
                                         se_F_diffusive_nb_u_star_avg_dlogd_norm_lim,
                                         F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com,
                                         se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com,
                                         F_diffusive_mass_u_star_avg_dlogd_norm_lim,
                                         se_F_diffusive_mass_u_star_avg_dlogd_norm_lim,
                                         F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com,
                                         se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com,
                                         nb_samples_F_diffusive_mass_u_star_avg_dlogd,
                                         nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_iceland_com,
                                         diameters_aggreg_mor, diameters_aggreg_iceland, diameters, u_star_la_ice,
                                         path_folder,
                                         'fig6_lamda12_Fn_Fm_Morocco_Iceland_integrated_resolution_with_soils_and_BFT')

#Now we want to test the sensibility of lambda
lamda_tot=[0.1,0.8,2,3,5,10,12,20,50,100]
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
y_top0 = 0.447
y_bottom0 = 0.24
x_left0 = 0.18
x_right0 = 0.340
x_left1 = 0.619
x_right1 = 0.769
y_top0_2 = 0.453 + 0.428
y_bottom0_2 = 0.322 + 0.325
x_left0_2 = 0.329
x_right0_2 = 0.461
x_left1_2 = 0.767
x_right1_2 = 0.899
gs_top = plt.GridSpec(3, 2, hspace=0.06, wspace=0.3, height_ratios=[1.3, 0.26, 1.3])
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

gs_extra1_u = plt.GridSpec(1, 1, top=y_top0_2, bottom=y_bottom0_2, left=x_left0_2, right=x_right0_2)
gs_extra2_u = plt.GridSpec(1, 1, top=y_top0_2, bottom=y_bottom0_2, left=x_left1_2, right=x_right1_2)
extra_axes_u = []
extra1_u = fig.add_subplot(gs_extra1_u[0, 0])
extra2_u = fig.add_subplot(gs_extra2_u[0, 0])

extra_axes_u = [extra1_u, extra2_u]

extra_axes = []
extra1 = fig.add_subplot(gs_extra1[0, 0])
extra2 = fig.add_subplot(gs_extra2[0, 0])

extra_axes = [extra1, extra2]
lab_var_top = 'Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$'
ymin_top = 1 * 10 ** (-3)
ymax_top = 3

lab_var_bottom = 'Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$'
ymin_bottom = 1 * 10 ** (-3)
ymax_bottom = 3
titles_subplots = ['Morocco', 'Iceland']
for p,lamda in enumerate(lamda_tot):
    # Morocco
    # We determine the accumulated volume fraction
    vol_frac_tot_morocco = []
    for i, idx in enumerate(paved_sed_vol_fract['mean_paved_sed_vol_frac_wet'][0]):
        vol_frac = ((paved_sed_vol_fract['mean_paved_sed_vol_frac_wet'][0] / 100).iloc[0:(i + 1)]).sum()
        vol_frac_tot_morocco.append(vol_frac)
    other_terms_dN_morocco = diameters['diam_mean'].apply(lambda x: (math.exp(-(x / lamda) ** 3)) / x ** 2)
    other_terms_dV_morocco = diameters['diam_mean'].apply(lambda x: x * (math.exp(-(x / lamda) ** 3)))

    other_terms_dN_dDmorocco = diameters['diam_mean'].apply(lambda x: (math.exp(-(x / lamda) ** 3)) / x ** 3)
    other_terms_dV_dDmorocco = diameters['diam_mean'].apply(lambda x: (math.exp(-(x / lamda) ** 3)))

    dN_dlnD_morocco = (vol_frac_tot_morocco * other_terms_dN_morocco) / (
                vol_frac_tot_morocco * other_terms_dN_dDmorocco * dD).sum()
    dV_dlnD_morocco = (vol_frac_tot_morocco * other_terms_dV_morocco) / (
                vol_frac_tot_morocco * other_terms_dV_dDmorocco * dD).sum()

    #Iceland
    vol_frac_tot_iceland=[]
    for i,idx in enumerate(surf_vol_fract['mean_surf_vol_frac_wet'][0]):
        vol_frac=((surf_vol_fract['mean_surf_vol_frac_wet'][0]/100).iloc[0:(i+1)]).sum()
        vol_frac_tot_iceland.append(vol_frac)
    other_terms_dN_iceland= diameters['diam_mean'].apply(lambda x: (math.exp(-(x/lamda)**3))/x**2)
    other_terms_dV_iceland= diameters['diam_mean'].apply(lambda x: x*(math.exp(-(x/lamda)**3)))

    other_terms_dN_dDiceland= diameters['diam_mean'].apply(lambda x: (math.exp(-(x/lamda)**3))/x**3)
    other_terms_dV_dDiceland= diameters['diam_mean'].apply(lambda x: (math.exp(-(x/lamda)**3)))


    dN_dlnD_iceland=(vol_frac_tot_iceland*other_terms_dN_iceland)/(vol_frac_tot_iceland*other_terms_dN_dDiceland*dD).sum()
    dV_dlnD_iceland=(vol_frac_tot_iceland*other_terms_dV_iceland)/(vol_frac_tot_iceland*other_terms_dV_dDiceland*dD).sum()

    min_bin_soil = 30
    max_bin_soil = 58
    # We focus on the range 0.65 to 17.82microns
    # We renormalize in this range
    dN_dlnD_renorm_morocco = dN_dlnD_morocco.iloc[min_bin_soil:max_bin_soil] / (
                dN_dlnD_morocco.iloc[min_bin_soil:max_bin_soil] * dD[min_bin_soil:max_bin_soil] / diameters.diam_mean[
                                                                                                  min_bin_soil:max_bin_soil]).sum()
    dV_dlnD_renorm_morocco = dV_dlnD_morocco.iloc[min_bin_soil:max_bin_soil] / (
                dV_dlnD_morocco.iloc[min_bin_soil:max_bin_soil] * dD[min_bin_soil:max_bin_soil] / diameters.diam_mean[
                                                                                                  min_bin_soil:max_bin_soil]).sum()
    dN_dlnD_renorm_iceland = dN_dlnD_iceland.iloc[min_bin_soil:max_bin_soil] / (
                dN_dlnD_iceland.iloc[min_bin_soil:max_bin_soil] * dD[min_bin_soil:max_bin_soil] / diameters.diam_mean[
                                                                                                  min_bin_soil:max_bin_soil]).sum()
    dV_dlnD_renorm_iceland = dV_dlnD_iceland.iloc[min_bin_soil:max_bin_soil] / (
                dV_dlnD_iceland.iloc[min_bin_soil:max_bin_soil] * dD[min_bin_soil:max_bin_soil] / diameters.diam_mean[
                                                                                                  min_bin_soil:max_bin_soil]).sum()

    # Top subplots
    ax1 = all_axes[0] #left panel Morocco
    ax1.plot(diameters.diam_mean[30:58], dN_dlnD_renorm_morocco, '-',color=colors[p], label='$\lambda$='+str(lamda), lw=4)

    ax2 = all_axes[1] #right panel Iceland
    i=1 #This is to only plot the wind sector from western
    ax2.plot(diameters.diam_mean[30:58], dN_dlnD_renorm_iceland, '-',color=colors[p], label='lambda='+str(lamda), lw=4)

    # Extra subplots top plots
    ax7 = extra_axes_u[0]
    ax7.plot(diameters.diam_mean[30:58], dN_dlnD_renorm_morocco, '-',color=colors[p], label='lambda='+str(lamda), lw=4)

    ax8 = extra_axes_u[1] #Right panel Iceland
    ax8.plot(diameters.diam_mean[30:58], dN_dlnD_renorm_iceland, '-',color=colors[p], label='lambda='+str(lamda), lw=4)

    for s, ax11 in enumerate(extra_axes_u):
        ax11.set_ylim(ymin_top, ymax_top)
        ax11.set_xlim(0.18, 43)  # (0.01,43)
        plt.rc('ytick', labelsize=21)
        plt.rc('xtick', labelsize=21)
        ax11.set_xscale('log')
        ax11.set_yscale('log')
        y_minor = mticker.LogLocator(base=10.0, subs=np.arange(1.0, 10.0) * 0.1, numticks=10)
        ax11.yaxis.set_minor_locator(y_minor)
        ax11.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax11.xaxis.set_minor_locator(y_minor)
        ax11.xaxis.set_minor_formatter(mticker.NullFormatter())
        log_locator_major = mticker.LogLocator(base=10.0, numticks=2)
        ax11.yaxis.set_major_locator(log_locator_major)
        # Set major locator for x-axis with base 10
        ax11.xaxis.set_major_locator(mticker.LogLocator(base=10.0))
        ax11.grid(b=True, which='major', color='k', linestyle='-')
        ax11.grid(b=True, which='minor', color='grey', linestyle='--')
        # ax1.title.set_text(titles_subplots[i])
# Bottom subplots
    ax3 = all_axes[2]  #left panel Morocco
    ax3.plot(diameters.diam_mean[30:58], dV_dlnD_renorm_morocco, '-',color=colors[p], label='lambda='+str(lamda), lw=4)
    i=1
    ax4 = all_axes[3] #Right panel Iceland
    ax4.plot(diameters.diam_mean[30:58], dV_dlnD_renorm_iceland, '-',color=colors[p], label='lambda='+str(lamda), lw=4)
    for s,ax in enumerate(all_axes):
        if s<2:
            ax.set_ylim(ymin_top, ymax_top)
            ax.set_title(titles_subplots[s], fontsize=25)
            ax.set_ylabel(lab_var_top, fontsize=25)
            ax.set_xscale('log')
        else:
            ax.set_ylim(ymin_bottom, ymax_bottom)
            ax.set_ylabel(lab_var_bottom, fontsize=25)
            ax.set_xscale('log')
            ax.yaxis.set_minor_locator(AutoMinorLocator())
        ax.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=25)
        ax.set_xlim(0.18, 43) #(0.01,43)
        plt.rc('ytick', labelsize=21)
        plt.rc('xtick', labelsize=21)
        ax.grid(b=True, which='major', color='k', linestyle='-')
        ax.grid(b=True, which='minor', color='grey', linestyle='--')

    # Extra subplots
    ax5 = extra_axes[0]
    ax5.plot(diameters.diam_mean[30:58], dV_dlnD_renorm_morocco, '-',color=colors[p], label='lambda='+str(lamda), lw=4)

    ax6 = extra_axes[1] #Right panel Iceland
    ax6.plot(diameters.diam_mean[30:58], dV_dlnD_renorm_iceland,'-',color=colors[p], label='lambda='+str(lamda), lw=4)

    for s, ax10 in enumerate(extra_axes):
        ax10.set_ylim(ymin_bottom, ymax_bottom)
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

    legend = ax1.legend(loc='lower left', bbox_to_anchor=(-0.03, -0.27), ncol=10,fontsize=14, columnspacing=0.9,handlelength=1.3,frameon=False)

    fig.text(0.05, 0.87, '(a)', fontsize=26)
    fig.text(0.485, 0.87, '(b)', fontsize=26)
    fig.text(0.05, 0.436, '(c)', fontsize=26)
    fig.text(0.485, 0.436, '(d)', fontsize=26)
    fig.tight_layout()
    fig.set_size_inches(14, 13)
fig.savefig(path_folder + 'Fig7_lambdas_test.png', bbox_inches='tight', dpi=200)


#Now we want to compare the results of BFT using Kok 2011 with BFT using the fully dispersed PSD of soil
# number distribution dN/dlnD
integraldN = quad(dN_dlogd_kok2011, 0.64938, 15.39927)
integraldM = quad(dM_dlogd_kok2011, 0.64938, 15.39927)


def Norm_dN_dlogd_kok2011(x):
    equation = (1 / (2 * integraldN[0] * x ** 2)) * (1 + math.erf(math.log(x / 3.4) / (math.sqrt(2) * math.log(3)))) * (
        math.exp(-(x / 12) ** 3))
    return equation


def Norm_dM_dlogd_kok2011(x):
    equation = (x / (2 * integraldM[0])) * (1 + math.erf(math.log(x / 3.4) / (math.sqrt(2) * math.log(3)))) * (
        math.exp(-(x / 12) ** 3))
    return equation


DN_kok = pd.DataFrame(list(map(Norm_dN_dlogd_kok2011, np.arange( 0.64938, 15.39927, 0.01))))
DM_kok = pd.DataFrame(list(map(Norm_dM_dlogd_kok2011, np.arange( 0.64938, 15.39927, 0.01))))
diam_kok = np.arange( 0.64938, 15.39927, 0.01)



#Now we want to test the sensibility of lambda
lamda_tot=[12]
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
y_top0 = 0.447
y_bottom0 = 0.24
x_left0 = 0.18
x_right0 = 0.340
x_left1 = 0.619
x_right1 = 0.769
y_top0_2 = 0.453 + 0.428
y_bottom0_2 = 0.322 + 0.325
x_left0_2 = 0.329
x_right0_2 = 0.461
x_left1_2 = 0.767
x_right1_2 = 0.899
gs_top = plt.GridSpec(3, 2, hspace=0.06, wspace=0.3, height_ratios=[1.3, 0.26, 1.3])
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

gs_extra1_u = plt.GridSpec(1, 1, top=y_top0_2, bottom=y_bottom0_2, left=x_left0_2, right=x_right0_2)
gs_extra2_u = plt.GridSpec(1, 1, top=y_top0_2, bottom=y_bottom0_2, left=x_left1_2, right=x_right1_2)
extra_axes_u = []
extra1_u = fig.add_subplot(gs_extra1_u[0, 0])
extra2_u = fig.add_subplot(gs_extra2_u[0, 0])

extra_axes_u = [extra1_u, extra2_u]

extra_axes = []
extra1 = fig.add_subplot(gs_extra1[0, 0])
extra2 = fig.add_subplot(gs_extra2[0, 0])

extra_axes = [extra1, extra2]
lab_var_top = 'Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$'
ymin_top = 1 * 10 ** (-3)
ymax_top = 3

lab_var_bottom = 'Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$'
ymin_bottom = 1 * 10 ** (-3)
ymax_bottom = 3
titles_subplots = ['Morocco', 'Iceland']
for p,lamda in enumerate(lamda_tot):
    # Morocco
    # We determine the accumulated volume fraction
    vol_frac_tot_morocco = []
    for i, idx in enumerate(paved_sed_vol_fract['mean_paved_sed_vol_frac_wet'][0]):
        vol_frac = ((paved_sed_vol_fract['mean_paved_sed_vol_frac_wet'][0] / 100).iloc[0:(i + 1)]).sum()
        vol_frac_tot_morocco.append(vol_frac)
    other_terms_dN_morocco = diameters['diam_mean'].apply(lambda x: (math.exp(-(x / lamda) ** 3)) / x ** 2)
    other_terms_dV_morocco = diameters['diam_mean'].apply(lambda x: x * (math.exp(-(x / lamda) ** 3)))

    other_terms_dN_dDmorocco = diameters['diam_mean'].apply(lambda x: (math.exp(-(x / lamda) ** 3)) / x ** 3)
    other_terms_dV_dDmorocco = diameters['diam_mean'].apply(lambda x: (math.exp(-(x / lamda) ** 3)))

    dN_dlnD_morocco = (vol_frac_tot_morocco * other_terms_dN_morocco) / (
                vol_frac_tot_morocco * other_terms_dN_dDmorocco * dD).sum()
    dV_dlnD_morocco = (vol_frac_tot_morocco * other_terms_dV_morocco) / (
                vol_frac_tot_morocco * other_terms_dV_dDmorocco * dD).sum()

    #Iceland
    vol_frac_tot_iceland=[]
    for i,idx in enumerate(surf_vol_fract['mean_surf_vol_frac_wet'][0]):
        vol_frac=((surf_vol_fract['mean_surf_vol_frac_wet'][0]/100).iloc[0:(i+1)]).sum()
        vol_frac_tot_iceland.append(vol_frac)
    other_terms_dN_iceland= diameters['diam_mean'].apply(lambda x: (math.exp(-(x/lamda)**3))/x**2)
    other_terms_dV_iceland= diameters['diam_mean'].apply(lambda x: x*(math.exp(-(x/lamda)**3)))

    other_terms_dN_dDiceland= diameters['diam_mean'].apply(lambda x: (math.exp(-(x/lamda)**3))/x**3)
    other_terms_dV_dDiceland= diameters['diam_mean'].apply(lambda x: (math.exp(-(x/lamda)**3)))


    dN_dlnD_iceland=(vol_frac_tot_iceland*other_terms_dN_iceland)/(vol_frac_tot_iceland*other_terms_dN_dDiceland*dD).sum()
    dV_dlnD_iceland=(vol_frac_tot_iceland*other_terms_dV_iceland)/(vol_frac_tot_iceland*other_terms_dV_dDiceland*dD).sum()

    min_bin_soil = 30
    max_bin_soil = 58
    # We focus on the range 0.65 to 17.82microns
    # We renormalize in this range
    dN_dlnD_renorm_morocco = dN_dlnD_morocco.iloc[min_bin_soil:max_bin_soil] / (
                dN_dlnD_morocco.iloc[min_bin_soil:max_bin_soil] * dD[min_bin_soil:max_bin_soil] / diameters.diam_mean[
                                                                                                  min_bin_soil:max_bin_soil]).sum()
    dV_dlnD_renorm_morocco = dV_dlnD_morocco.iloc[min_bin_soil:max_bin_soil] / (
                dV_dlnD_morocco.iloc[min_bin_soil:max_bin_soil] * dD[min_bin_soil:max_bin_soil] / diameters.diam_mean[
                                                                                                  min_bin_soil:max_bin_soil]).sum()
    dN_dlnD_renorm_iceland = dN_dlnD_iceland.iloc[min_bin_soil:max_bin_soil] / (
                dN_dlnD_iceland.iloc[min_bin_soil:max_bin_soil] * dD[min_bin_soil:max_bin_soil] / diameters.diam_mean[
                                                                                                  min_bin_soil:max_bin_soil]).sum()
    dV_dlnD_renorm_iceland = dV_dlnD_iceland.iloc[min_bin_soil:max_bin_soil] / (
                dV_dlnD_iceland.iloc[min_bin_soil:max_bin_soil] * dD[min_bin_soil:max_bin_soil] / diameters.diam_mean[
                                                                                                  min_bin_soil:max_bin_soil]).sum()

    # Top subplots
    ax1 = all_axes[0] #left panel Morocco
    ax1.plot(diameters.diam_mean[30:58], dN_dlnD_renorm_morocco, '-',color=colors[p], label='$\lambda$='+str(lamda), lw=4)
    ax1.plot(diam_kok, DN_kok[0], '--', markersize=2,
            label='Kok, 2011', color='magenta', zorder=5)
    ax2 = all_axes[1] #right panel Iceland
    i=1 #This is to only plot the wind sector from western
    ax2.plot(diameters.diam_mean[30:58], dN_dlnD_renorm_iceland, '-',color=colors[p], label='lambda='+str(lamda), lw=4)
    ax2.plot(diam_kok, DN_kok[0], '--', markersize=2,
            label='Kok, 2011', color='magenta', zorder=5)
    # Extra subplots top plots
    ax7 = extra_axes_u[0]
    ax7.plot(diameters.diam_mean[30:58], dN_dlnD_renorm_morocco, '-',color=colors[p], label='lambda='+str(lamda), lw=4)
    ax7.plot(diam_kok, DN_kok[0], '--', markersize=2,
            label='Kok, 2011', color='magenta', zorder=5)
    ax8 = extra_axes_u[1] #Right panel Iceland
    ax8.plot(diameters.diam_mean[30:58], dN_dlnD_renorm_iceland, '-',color=colors[p], label='lambda='+str(lamda), lw=4)
    ax8.plot(diam_kok, DN_kok[0], '--', markersize=2,
            label='Kok, 2011', color='magenta', zorder=5)
    for s, ax11 in enumerate(extra_axes_u):
        ax11.set_ylim(ymin_top, ymax_top)
        ax11.set_xlim(0.18, 43)  # (0.01,43)
        plt.rc('ytick', labelsize=21)
        plt.rc('xtick', labelsize=21)
        ax11.set_xscale('log')
        ax11.set_yscale('log')
        y_minor = mticker.LogLocator(base=10.0, subs=np.arange(1.0, 10.0) * 0.1, numticks=10)
        ax11.yaxis.set_minor_locator(y_minor)
        ax11.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax11.xaxis.set_minor_locator(y_minor)
        ax11.xaxis.set_minor_formatter(mticker.NullFormatter())
        log_locator_major = mticker.LogLocator(base=10.0, numticks=2)
        ax11.yaxis.set_major_locator(log_locator_major)
        # Set major locator for x-axis with base 10
        ax11.xaxis.set_major_locator(mticker.LogLocator(base=10.0))
        ax11.grid(b=True, which='major', color='k', linestyle='-')
        ax11.grid(b=True, which='minor', color='grey', linestyle='--')
        # ax1.title.set_text(titles_subplots[i])
# Bottom subplots
    ax3 = all_axes[2]  #left panel Morocco
    ax3.plot(diameters.diam_mean[30:58], dV_dlnD_renorm_morocco, '-',color=colors[p], label='lambda='+str(lamda), lw=4)
    ax3.plot(diam_kok, DM_kok[0], '--', markersize=2,
            label='Kok, 2011', color='magenta', zorder=5)
    i=1
    ax4 = all_axes[3] #Right panel Iceland
    ax4.plot(diameters.diam_mean[30:58], dV_dlnD_renorm_iceland, '-',color=colors[p], label='lambda='+str(lamda), lw=4)
    ax4.plot(diam_kok, DM_kok[0], '--', markersize=2,
            label='Kok, 2011', color='magenta', zorder=5)
    for s,ax in enumerate(all_axes):
        if s<2:
            ax.set_ylim(ymin_top, ymax_top)
            ax.set_title(titles_subplots[s], fontsize=25)
            ax.set_ylabel(lab_var_top, fontsize=25)
            ax.set_xscale('log')
        else:
            ax.set_ylim(ymin_bottom, ymax_bottom)
            ax.set_ylabel(lab_var_bottom, fontsize=25)
            ax.set_xscale('log')
            ax.yaxis.set_minor_locator(AutoMinorLocator())
        ax.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=25)
        ax.set_xlim(0.18, 43) #(0.01,43)
        plt.rc('ytick', labelsize=21)
        plt.rc('xtick', labelsize=21)
        ax.grid(b=True, which='major', color='k', linestyle='-')
        ax.grid(b=True, which='minor', color='grey', linestyle='--')

    # Extra subplots
    ax5 = extra_axes[0]
    ax5.plot(diameters.diam_mean[30:58], dV_dlnD_renorm_morocco, '-',color=colors[p], label='lambda='+str(lamda), lw=4)
    ax5.plot(diam_kok, DM_kok[0], '--', markersize=2,
            label='Kok, 2011', color='magenta', zorder=5)
    ax6 = extra_axes[1] #Right panel Iceland
    ax6.plot(diameters.diam_mean[30:58], dV_dlnD_renorm_iceland,'-',color=colors[p], label='lambda='+str(lamda), lw=4)
    ax6.plot(diam_kok, DM_kok[0], '--', markersize=2,
            label='Kok, 2011', color='magenta', zorder=5)
    for s, ax10 in enumerate(extra_axes):
        ax10.set_ylim(ymin_bottom, ymax_bottom)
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

    legend = ax1.legend(loc='lower left', bbox_to_anchor=(-0.03, -0.27), ncol=10,fontsize=14, columnspacing=0.9,handlelength=1.3,frameon=False)

    fig.text(0.05, 0.87, '(a)', fontsize=26)
    fig.text(0.485, 0.87, '(b)', fontsize=26)
    fig.text(0.05, 0.436, '(c)', fontsize=26)
    fig.text(0.485, 0.436, '(d)', fontsize=26)
    fig.tight_layout()
    fig.set_size_inches(14, 13)
fig.savefig(path_folder + 'Fig8_BFT_kok2011_vs_fullydist.png', bbox_inches='tight', dpi=200)
