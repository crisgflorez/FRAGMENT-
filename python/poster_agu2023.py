#!/usr/bin/env python
#program updated on 7th sept 2022
import pandas as pd
import numpy as np
import datetime
from datetime import datetime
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
plot_poster_figs=False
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
# In case we integrate intervals we need to calculate Cn and Cn_mass otherwise it is already calculated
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
                                        bins=[0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]).astype(str)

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
            index_0_005 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.1, 0.2]')[0], 0].index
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
psd_dataframe_lower_u_star_avg_dlogd, psd_dataframe_lower_u_star_avg_dlogd_norm, psd_dataframe_lower_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_u_star_avg_dlogd, se_psd_dataframe_lower_u_star_avg_dlogd_norm, se_psd_dataframe_lower_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_u_star,    psd_dataframe_lower_mass_u_star_avg_dlogd, psd_dataframe_lower_mass_u_star_avg_dlogd_norm, psd_dataframe_lower_mass_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_mass_u_star_avg_dlogd, se_psd_dataframe_lower_mass_u_star_avg_dlogd_norm, se_psd_dataframe_lower_mass_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_mass_u_star,    psd_dataframe_upper_u_star_avg_dlogd, psd_dataframe_upper_u_star_avg_dlogd_norm, psd_dataframe_upper_u_star_avg_dlogd_norm_lim, se_psd_dataframe_upper_u_star_avg_dlogd, se_psd_dataframe_upper_u_star_avg_dlogd_norm, se_psd_dataframe_upper_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_upper_u_star,    psd_dataframe_upper_mass_u_star_avg_dlogd, psd_dataframe_upper_mass_u_star_avg_dlogd_norm, psd_dataframe_upper_mass_u_star_avg_dlogd_norm_lim, se_psd_dataframe_upper_mass_u_star_avg_dlogd, se_psd_dataframe_upper_mass_u_star_avg_dlogd_norm, se_psd_dataframe_upper_mass_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_upper_mass_u_star,    F_diffusive_nb_u_star_avg_dlogd, F_diffusive_nb_u_star_avg_dlogd_norm, F_diffusive_nb_u_star_avg_dlogd_norm_lim, se_F_diffusive_nb_u_star_avg_dlogd, se_F_diffusive_nb_u_star_avg_dlogd_norm, se_F_diffusive_nb_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_nb_u_star_avg_dlogd,    F_diffusive_mass_u_star_avg_dlogd, F_diffusive_mass_u_star_avg_dlogd_norm, F_diffusive_mass_u_star_avg_dlogd_norm_lim, se_F_diffusive_mass_u_star_avg_dlogd, se_F_diffusive_mass_u_star_avg_dlogd_norm, se_F_diffusive_mass_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_mass_u_star_avg_dlogd=PSD_morocco_lower_upper_fidas_diff_flux_peru_star(
    psd_dataframe_lower, psd_dataframe_lower_mass_aggregate_mor,
     psd_dataframe_upper, psd_dataframe_upper_mass_aggregate_mor, F_diffusive_nb_aggregate_mor,
     F_diffusive_mass_aggregate_mor, u_star_law, dlogd_morocco,dlogd_morocco_integ,
      'only_positive', '',rang='morocco')


def plot_u_star_concent_morocco(u_star_law, sdir_avg15min, dataframe_15mi,F_diffusive_nb_aggre,F_diffusive_mass_aggre,
                        diameters, lab_15min, x, yaxis_log, rel_conc, path_folder):
    #dataframe_15min is for concent lower fidas

    dataframe_15min=copy.deepcopy(dataframe_15mi)
    F_diffusive_nb_aggreg = copy.deepcopy(F_diffusive_nb_aggre)
    F_diffusive_mass_aggreg= copy.deepcopy(F_diffusive_mass_aggre)
    F_diffusive_nb_aggreg.loc[
        F_diffusive_mass_aggreg[(F_diffusive_mass_aggreg.iloc[:, 2:] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass_aggreg.loc[
        F_diffusive_nb_aggreg[(F_diffusive_nb_aggreg.iloc[:, 2:] <= 0).any(axis=1)].index] = np.nan
    # we filter the rest of the negative values
    F_diffusive_nb_aggreg.loc[
        F_diffusive_nb_aggreg[(F_diffusive_nb_aggreg.iloc[:, 2:] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass_aggreg.loc[
        F_diffusive_mass_aggreg[(F_diffusive_mass_aggreg.iloc[:, 2:] <= 0).any(axis=1)].index] = np.nan

    # Create an auxiliary variable indicating NaN values in 'Cn' when there is nan we assign a 1 and when it is not nan we assign a zero
    F_diffusive_nb_aggreg['Cn_is_nan'] = pd.isna(F_diffusive_nb_aggreg['Cn']).astype(int)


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
    plt.rc('ytick', labelsize=20)
    plt.rc('xtick', labelsize=20)
    # yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
    # rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes


    last_col = dataframe_15min.shape[1] - 1

    gs_top = plt.GridSpec(2, 1, hspace=0.30)
    gs_base = plt.GridSpec(2, 1, hspace=0.26)
    fig = plt.figure()
    ax_top = fig.add_subplot(gs_top[0, :])  # Need to create the first one to share...
    other_axes_top = [fig.add_subplot(gs_top[i, :], sharex=ax_top) for i in range(1, 2)]
    top_axes = [ax_top] + other_axes_top

    # Hide shared x-tick labels
    for ax in top_axes[:-1]:
        plt.setp(ax.get_xticklabels(), visible=False)

    # Subplot wind direction
    ax5 = top_axes[0]
    ax5.plot(u_star_law.index, u_star_law.u_star_law, color='black')
    for index_lines in (F_diffusive_nb_aggreg[F_diffusive_nb_aggreg['Cn_is_nan']<1]).index:
        ax5.axvline(x=index_lines, color='grey', alpha=0.2)
    #ax5.set_yticks(np.linspace(0, 0.8))
    leg = ax5.legend(framealpha=0.8, frameon=True, borderpad=0.07, fontsize=21, markerscale=10, loc='best', ncol=4)
    leg_lines = leg.get_lines()
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    ax5.set_ylim(bottom=0, top=0.8)
    ax5.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax5.grid(b=True, which='major', color='k', linestyle='-')
    ax5.grid(b=True, which='minor', color='grey', linestyle='--')
    ax5.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index) - 1])
    ax5.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax5.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax5.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    # Subplot total number particles
    ax1 = top_axes[1]
    ax1.plot(dataframe_15min.index,
             dataframe_15min.iloc[:, 12:-1].sum(axis=1, min_count=1), label=lab_15min, color='black') #We perform the sum of number particles between 0.49 and 19.11 microns
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax1.set_ylabel(' Number conc.(# m⁻³)', fontsize=18)
    # ax1.set_ylabel(' Number conc. 0.20-17.78µm (# m⁻³)',fontsize=18)
    ax1.set_yscale('log')
    ax1.set_ylim(bottom=4*10**3, top = 2*10**9)
    ax1.tick_params(axis='both', labelsize=21)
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
    CS = ax2.contourf(dataframe_15min.index, diameters.diam_mean[12:], np.transpose(dataframe_15min.iloc[:, 12:last_col]),
                      locator=ticker.LogLocator(), cmap=cmap, alpha=0.5)
    if yaxis_log == True:
        ax2.set_yscale('log')
    p2 = ax2.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.45, p2[2] - p2[0], 0.035])
    cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out', length=1, pad=-0.02, labelsize=21)
    cbar.solids.set(alpha=0.8)
    if rel_conc == True:
        cbar.set_label('% FidasL nb. concent. per bin between 0.49-19.11µm (%)', fontsize=21, labelpad=-17, y=0.8)
    else:
        cbar.set_label('FidasL nb. concent. per bin between 0.49-19.11µm (# m⁻³)', fontsize=21, labelpad=-17, y=0.8)
    ax2.set_ylabel('$\mathregular{D_i}$ (μm)', fontsize=23)
    ax2.tick_params(axis='both', length=8, labelsize=21)
    ax2.tick_params(axis='both', which='minor', length=5, labelsize=22)
    ax2.set_ylim(0.49, 18.5)
    leg1 = ax1.legend(frameon=False, fontsize=21, markerscale=2, loc=4)
    leg1.set_zorder(20)
    ax1.set_zorder(ax2.get_zorder() + 1)
    ax1.patch.set_visible(False)
    # ax2.add_artist(leg1)
    # leg1.remove()
    ax1.set_xlim(dataframe_15min.index[0], dataframe_15min.index[len(dataframe_15min.index) - 1])
    ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    for index, label in enumerate(ax1.xaxis.get_ticklabels()):
        if index % 2 != 0:
            label.set_visible(False)
    fig.suptitle('Moroccan campaign (Year 2019)', fontsize=28,y=0.94)
    fig.text(0.08, 0.59, 'u$_{*}$ (ms⁻¹)', fontsize=23, rotation=90)
    fig.text(0.08, 0.87, '(a)', fontsize=23)
    fig.text(0.08, 0.14, ' C$_{l}^n$ (# m⁻³)', fontsize=23, rotation=90)
    fig.text(0.08, 0.45, '(b)', fontsize=23)
    fig.tight_layout()
    # fig.set_size_inches(21,23)
    fig.set_size_inches(28, 7)
    name = '/fig1_poster_agu23.png'
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=150)

if plot_poster_figs==True:
    plot_u_star_concent_morocco(u_star_law, sdir_avg15min, psd_dataframe_lower,
               F_diffusive_nb_aggregate_mor,F_diffusive_mass_aggregate_mor, diameters, '15min_avg', 2, True, False, path_folder)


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


def plot_u_star_concent_iceland(u_star_law, sdir_avg15min, dataframe_15mi,F_diffusive_nb_aggre,F_diffusive_mass_aggre,
                        diameters, lab_15min, x, yaxis_log, rel_conc, path_folder):
    #dataframe_15min is for concent lower fidas

    dataframe_15min=copy.deepcopy(dataframe_15mi)
    #This is different than in Morocco
    # We are interested now only in the PSDs containing only positive values from the second integrated bin until the penultime
    F_diffusive_nb_pos = copy.deepcopy(F_diffusive_nb_aggre)
    F_diffusive_mass_pos = copy.deepcopy(F_diffusive_mass_aggre)
    F_diffusive_nb_pos.loc[
        F_diffusive_mass_pos[(F_diffusive_mass_pos.iloc[:, 2:14] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass_pos.loc[
        F_diffusive_nb_pos[(F_diffusive_nb_pos.iloc[:, 2:14] <= 0).any(axis=1)].index] = np.nan
    # we filter the rest of the negative values
    F_diffusive_nb_pos.loc[
        F_diffusive_nb_pos[(F_diffusive_nb_pos.iloc[:, 2:14] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass_pos.loc[
        F_diffusive_mass_pos[(F_diffusive_mass_pos.iloc[:, 2:14] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_nb_pos['Cn'] = F_diffusive_nb_pos.iloc[:, 2:14].sum(axis=1, min_count=1)
    F_diffusive_mass_pos['Cn_mass'] = F_diffusive_mass_pos.iloc[:, 2:14].sum(axis=1, min_count=1)

    # Create an auxiliary variable indicating NaN values in 'Cn' when there is nan we assign a 1 and when it is not nan we assign a zero
    F_diffusive_nb_pos['Cn_is_nan'] = pd.isna(F_diffusive_nb_pos['Cn']).astype(int)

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
    plt.rc('ytick', labelsize=20)
    plt.rc('xtick', labelsize=20)
    # yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
    # rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes


    last_col = dataframe_15min.shape[1] - 1

    gs_top = plt.GridSpec(2, 1, hspace=0.30)
    gs_base = plt.GridSpec(2, 1, hspace=0.26)
    fig = plt.figure()
    ax_top = fig.add_subplot(gs_top[0, :])  # Need to create the first one to share...
    other_axes_top = [fig.add_subplot(gs_top[i, :], sharex=ax_top) for i in range(1, 2)]
    top_axes = [ax_top] + other_axes_top

    # Hide shared x-tick labels
    for ax in top_axes[:-1]:
        plt.setp(ax.get_xticklabels(), visible=False)

    # Subplot wind direction
    ax5 = top_axes[0]
    ax5.plot(u_star_law.index, u_star_law.u_star_law, color='black')
    for index_lines in (F_diffusive_nb_pos[F_diffusive_nb_pos['Cn_is_nan']<1]).index:
        ax5.axvline(x=index_lines, color='grey', alpha=0.2)
    #ax5.set_yticks(np.linspace(0, 0.8))
    leg = ax5.legend(framealpha=0.8, frameon=True, borderpad=0.07, fontsize=21, markerscale=10, loc='best', ncol=4)
    leg_lines = leg.get_lines()
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    ax5.set_ylim(bottom=0, top=0.8)
    ax5.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax5.grid(b=True, which='major', color='k', linestyle='-')
    ax5.grid(b=True, which='minor', color='grey', linestyle='--')
    ax5.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index) - 1])
    ax5.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax5.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax5.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    # Subplot total number particles
    ax1 = top_axes[1]
    ax1.plot(dataframe_15min.index,
             dataframe_15min.iloc[:, 0:51].sum(axis=1, min_count=1), label=lab_15min, color='black')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax1.set_ylabel(' Number conc.(# m⁻³)', fontsize=18)
    # ax1.set_ylabel(' Number conc. 0.20-17.78µm (# m⁻³)',fontsize=18)
    ax1.set_yscale('log')
    ax1.set_ylim(bottom=4*10**3, top = 2*10**9)
    ax1.tick_params(axis='both', labelsize=21)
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
    CS = ax2.contourf(dataframe_15min.index, diameters.diam_mean[:51], np.transpose(dataframe_15min.iloc[:, 0:51]),
                      locator=ticker.LogLocator(), cmap=cmap, alpha=0.5)
    if yaxis_log == True:
        ax2.set_yscale('log')
    p2 = ax2.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.45, p2[2] - p2[0], 0.035])
    cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out', length=1, pad=-0.02, labelsize=21)
    cbar.solids.set(alpha=0.8)
    if rel_conc == True:
        cbar.set_label('% FidasL nb. concent. per bin between 0.49-19.11µm (%)', fontsize=21, labelpad=-17, y=0.8)
    else:
        cbar.set_label('FidasL nb. concent. per bin between 0.49-19.11µm (# m⁻³)', fontsize=21, labelpad=-17, y=0.8)
    ax2.set_ylabel('$\mathregular{D_i}$ (μm)', fontsize=23)
    ax2.tick_params(axis='both', length=8, labelsize=21)
    ax2.tick_params(axis='both', which='minor', length=5, labelsize=20)
    ax2.set_ylim(0.49, 18.5)
    leg1 = ax1.legend(frameon=False, fontsize=21, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax1.set_zorder(ax2.get_zorder() + 1)
    ax1.patch.set_visible(False)
    # ax2.add_artist(leg1)
    # leg1.remove()
    ax1.set_xlim(dataframe_15min.index[0], dataframe_15min.index[len(dataframe_15min.index) - 1])
    ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    for index, label in enumerate(ax1.xaxis.get_ticklabels()):
        if index % 2 != 0:
            label.set_visible(False)
    fig.suptitle('Icelandic campaign (Year 2021)',fontsize=28,y=0.94)
    fig.text(0.08, 0.59, 'u$_{*}$ (ms⁻¹)', fontsize=23, rotation=90)
    fig.text(0.08, 0.87, '(c)', fontsize=23)
    fig.text(0.08, 0.14, ' C$_{l}^n$ (# m⁻³)', fontsize=23, rotation=90)
    fig.text(0.08, 0.45, '(d)', fontsize=23)
    fig.tight_layout()
    # fig.set_size_inches(21,23)
    fig.set_size_inches(28, 7)
    name = '/fig1b_poster_agu23.png'
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=150)

if plot_poster_figs==True:
    plot_u_star_concent_iceland(u_star_law_iceland, sdir_avg15min_iceland, psd_dataframe_lower_15avg_iceland,
               F_diffusive_nb_aggregate_iceland,F_diffusive_mass_aggregate_iceland, diameters_fidas_iceland, '15min_avg', 2, True, False, path_folder)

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
                                        bins=[0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]).astype(str)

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
            index_0_005 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.1, 0.2]')[0], 0].index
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
                                    diameters,diameters_smps, u_star_law,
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
        ymin_top = 1*10 ** 1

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
        ymin_top = 8*10 ** (-7)
        ymax_top = 8 * 10 ** (3)

    if lab_var_bottom == 'Norm. dN/dln$\mathregular{D_i}$' and (
            title == 'FidasU concentrations' or title == 'FidasL concentrations'):
        ymin_bottom = 1 * 10 ** (-3)
        ymax_bottom = 1.75
    elif lab_var_bottom == 'Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$' and title == 'Diffusive flux':
        ymin_bottom = 1 * 10 ** (-2)
        ymax_bottom = 0.88
    elif lab_var_bottom == 'Norm. d|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$' and title == 'Dry deposition flux':
        ymin_bottom = 10 ** (-2)
        ymax_bottom = 1.1
    elif lab_var_bottom == 'Norm. dM/dln$\mathregular{D_i}$' and (
            title == 'FidasU concentrations' or title == 'FidasL concentrations'):
        ymin_bottom = 3 * 10 ** (-3)
        ymax_bottom = 1.2
    elif lab_var_bottom == 'Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$' and title == 'Diffusive flux':
        ymin_bottom = 9 * 10 ** (-4)
        ymax_bottom = 1.5
    elif lab_var_bottom == 'Norm. d|$\mathregular{F_{dep.m.}}$|/dln$\mathregular{D_i}$' and title == 'Dry deposition flux':
        ymin_bottom = 10 ** (-6)
        ymax_bottom = 1.6

    # titles_subplots = ['Wind Dir.: (≥330º - ≤360º) & (≥0º - <150º)','Wind Dir.: (≥150º - <330º) ',]
    titles_subplots = ['Morocco','Iceland' ]

    gs_top = plt.GridSpec(3, 2, hspace=0.06,wspace=0.3, height_ratios=[1.3, 0.2, 1.3])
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
    ax1 = all_axes[0] #left panel Morocco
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
        ncol=2
    legend1 = ax1.legend(handles,labs_int_reg,
                         title='u$_{*}$ (ms⁻¹), Nb. samples',
                         title_fontsize=17, framealpha=1, frameon=True, fontsize=17, markerscale=1,
                         handlelength=1,handletextpad=0.1, columnspacing=0.3,borderaxespad=0.05, loc=loc_legend1, bbox_to_anchor=box1, ncol=ncol)
    leg_lines = legend1.get_lines()
    # change the line width for the legend
    for line in legend1.get_lines():
        line.set_linewidth(4.0)
    #if title=='Diffusive flux':
        #ax1.axvline(x=diameters.diam_mean[2], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)

    ax2 = all_axes[1] #right panel Iceland
    i=1 #This is to only plot the wind sector from western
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
        ncol=2
    legend2 = ax2.legend(handles2,labs_int_reg,
                         title='u$_{*}$ (ms⁻¹), Nb. samples',
                         title_fontsize=17, framealpha=1, frameon=True, fontsize=17, markerscale=1,
                         handlelength=1,handletextpad=0.1, columnspacing=0.3,borderaxespad=0.05, loc=loc_legend1, bbox_to_anchor=box1, ncol=ncol)
    leg_lines = legend2.get_lines()
    # change the line width for the legend
    for line in legend2.get_lines():
        line.set_linewidth(4.0)
    #if title=='Diffusive flux':
        #ax2.axvline(x=diameters_smps.diam_mean[2], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
        #ax2.axvline(x=diameters_smps.diam_mean[13], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)

# Bottom subplots
    ax3 = all_axes[2]  #left panel Morocco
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
    if title=='Diffusive flux':
        ax3.axvline(x=diameters.diam_mean[4], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        ax3.axvline(x=diameters.diam_mean[14], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
    i=1
    ax4 = all_axes[3] #Right panel Iceland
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
    for s,ax in enumerate(all_axes):
        if s<2:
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
    for s, ax10 in enumerate(extra_axes):
        ax10.set_ylim(ymin_bottom, ymax_bottom)
        ax10.set_xlim(0.18, 43)  # (0.01,43)
        plt.rc('ytick', labelsize=21)
        plt.rc('xtick', labelsize=21)
        ax10.grid(b=True, which='major', color='k', linestyle='-')
        ax10.grid(b=True, which='minor', color='grey', linestyle='--')
        ax10.set_xscale('log')
        ax10.set_yscale('log')
        ax10.grid(b=True, which='major', color='k', linestyle='-')
        ax10.grid(b=True, which='minor', color='grey', linestyle='--')

        # ax1.title.set_text(titles_subplots[i])


    fig.text(0.074, 0.89, '(a)', fontsize=26)
    fig.text(0.515, 0.89, '(b)', fontsize=26)
    fig.text(0.074, 0.472, '(c)', fontsize=26)
    fig.text(0.515, 0.472, '(d)', fontsize=26)
    if title=='Diffusive flux' and lab_var_top == 'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)':
        title='Number diffusive flux'
    elif title=='Diffusive flux' and lab_var_top == 'd$\mathregular{F_m}$/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)':
        title='Mass diffusive flux'
    fig.suptitle(title, fontsize=29, y=0.95)
    fig.tight_layout()
    fig.set_size_inches(14, 13)
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=200)


if plot_poster_figs==True:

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
                                    diameters_aggreg_mor,diameters_aggreg_iceland, u_star_la_ice,
                                    path_folder, 'Fn_Morocco_Iceland_integrated_resolution_everything_pos_065_27_extended_norm')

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
                                    diameters_aggreg_mor,diameters_aggreg_iceland, u_star_la_ice,
                                    path_folder, 'Fm_Morocco_Iceland_integrated_resolution_everything_pos_065_27_extended_norm')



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
                                        bins=[0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]).astype(str)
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
            index_0_005 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.1, 0.2]')[0], 0].index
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
##this code is adapted to be used both for Morocco and Iceland
def aggregation_intervals(data_smps_15av, data_smps_mass_15av,diameters_smps,welas1_,welas1_7_mas,diameters_welas,psd_dataframe_lower_15avg_icelan,psd_dataframe_lower_15avg_iceland_mas,diameters_fidas_iceland,nb_group_int,last_col):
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

data_smps_15avg_agg, data_smps_mass_15avg_agg,welas1_7_agg,welas1_7_mass_agg,psd_dataframe_lower_15avg_iceland_agg,psd_dataframe_lower_15avg_iceland_mass_agg,diameters_aggregate_smps,diameters_aggregate_welas,diameters_aggregate_fidas=aggregation_intervals(data_smps_15avg, data_smps_mass_15avg,diameters_smps,welas1_7,welas1_7_mass,diameters_welas,psd_dataframe_lower_15avg_iceland,psd_dataframe_lower_15avg_iceland_mass,diameters_fidas_iceland,nb_group_int=4,last_col=True)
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
                                diameters_welas,diameters_fidas_iceland, diameters_smps, u_star_la_smps, path_folder, 'Fidas&SMPS&welas_new_u_star_intervals_original_sizes.png')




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
    plt.figure()
    plt.plot(diameters.diam_mean, ((crust_vol_fract['mean_crust_vol_frac_wet'][0])/100)/dlnd,label='Mean crust wet',color='green',linestyle='dashed')
    plt.plot(diameters.diam_mean, ((crust_vol_fract['mean_crust_vol_frac_dry'][0])/100)/dlnd,label='Mean crust dry',color='green',linestyle='solid')
    plt.plot(diameters.diam_mean, ((paved_sed_vol_fract['mean_paved_sed_vol_frac_wet'][0])/100)/dlnd,label='Mean paved sediment wet',color='orange',linestyle='dashed')
    plt.plot(diameters.diam_mean, ((paved_sed_vol_fract['mean_paved_sed_vol_frac_dry'][0])/100)/dlnd,label='Mean paved sediment dry',color='orange',linestyle='solid')

    plt.xlabel('Mean diameter (µm)',size=14)
    plt.ylabel('dV/dlnd',size=14)
    plt.gca().minorticks_on()
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
    plt.xscale('log')
    plt.legend(ncol=2,loc='upper left')
    plt.ylim(0,0.6)

    #Common range with Fidas Morocco
    plt.figure()
    plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], crust_wet_renorm_mean_dlnd[min_bin_soil:max_bin_soil],label='Mean crust wet',color='green',linestyle='dashed')
    plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], crust_dry_renorm_mean_dlnd[min_bin_soil:max_bin_soil],label='Mean crust dry',color='green',linestyle='solid')
    plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], paved_sed_wet_renorm_mean_dlnd[min_bin_soil:max_bin_soil],label='Mean paved sediment wet',color='orange',linestyle='dashed')
    plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], paved_sed_dry_renorm_mean_dlnd[min_bin_soil:max_bin_soil],label='Mean paved sediment dry',color='orange',linestyle='solid')

    plt.xlabel('Mean diameter (µm)',size=14)
    plt.ylabel('dV/dlnd',size=14)
    plt.gca().minorticks_on()
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
    plt.xscale('log')
    plt.legend(ncol=2,loc='lower right')

    #Whole range Iceland
    plt.figure()
    plt.plot(diameters.diam_mean, ((surf_vol_fract['mean_surf_vol_frac_wet'][0])/100)/dlnd,label='Mean top of sediment wet',color='green',linestyle='dashed')
    plt.plot(diameters.diam_mean, ((surf_vol_fract['mean_surf_vol_frac_dry'][0])/100)/dlnd,label='Mean top of sediment dry',color='green',linestyle='solid')
    plt.xlabel('Mean diameter (µm)',size=14)
    plt.ylabel('dV/dlnd',size=14)
    plt.gca().minorticks_on()
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
    plt.xscale('log')
    plt.legend(ncol=2,loc='upper left')
    plt.ylim(0,0.6)

    #Common range with Fidas Iceland
    plt.figure()
    plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], surf_wet_renorm_mean_dlnd[min_bin_soil:max_bin_soil],label='Mean top of sediment wet',color='green',linestyle='dashed')
    plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], surf_dry_renorm_mean_dlnd[min_bin_soil:max_bin_soil],label='Mean top of sediment dry',color='green',linestyle='solid')

    plt.xlabel('Mean diameter (µm)',size=14)
    plt.ylabel('dV/dlnd',size=14)
    plt.gca().minorticks_on()
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
    plt.xscale('log')
    plt.legend(loc='upper right')



    #Plots in number
    #Whole range Morocco
    plt.figure()
    plt.plot(diameters.diam_mean, (((crust_vol_fract['mean_crust_vol_frac_wet'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3)))/((crust_vol_fract['mean_crust_vol_frac_wet'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3))).sum())/dlnd,label='Mean crust wet',color='green',linestyle='dashed')
    plt.plot(diameters.diam_mean, (((crust_vol_fract['mean_crust_vol_frac_dry'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3)))/((crust_vol_fract['mean_crust_vol_frac_dry'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3))).sum())/dlnd,label='Mean crust dry',color='green',linestyle='solid')

    plt.plot(diameters.diam_mean, (((paved_sed_vol_fract['mean_paved_sed_vol_frac_wet'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3)))/((paved_sed_vol_fract['mean_paved_sed_vol_frac_wet'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3))).sum())/dlnd,label='Mean paved sediment wet',color='orange',linestyle='dashed')
    plt.plot(diameters.diam_mean, (((paved_sed_vol_fract['mean_paved_sed_vol_frac_dry'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3)))/((paved_sed_vol_fract['mean_paved_sed_vol_frac_dry'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3))).sum())/dlnd,label='Mean paved sediment dry',color='orange',linestyle='solid')

    plt.xlabel('Mean diameter (µm)',size=14)
    plt.ylabel('dN/dlnd',size=14)
    plt.gca().minorticks_on()
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
    plt.xscale('log')
    plt.legend(loc='upper right')
    plt.ylim(0,1.5)

    #Whole range Iceland
    plt.figure()
    plt.plot(diameters.diam_mean, (((surf_vol_fract['mean_surf_vol_frac_wet'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3)))/((surf_vol_fract['mean_surf_vol_frac_wet'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3))).sum())/dlnd,label='Mean top of sediment wet',color='green',linestyle='dashed')
    plt.plot(diameters.diam_mean, (((surf_vol_fract['mean_surf_vol_frac_dry'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3)))/((surf_vol_fract['mean_surf_vol_frac_dry'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3))).sum())/dlnd,label='Mean top of sediment dry',color='green',linestyle='solid')

    plt.xlabel('Mean diameter (µm)',size=14)
    plt.ylabel('dN/dlnd',size=14)
    plt.gca().minorticks_on()
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
    plt.xscale('log')
    plt.legend(loc='upper right')
    plt.ylim(0,1.5)

    #Common range with Fidas Morocco
    plt.figure()
    plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], paved_sed_wet_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil],label='Mean paved sediment wet',color='green',linestyle='dashed')
    plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], paved_sed_dry_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil],label='Mean paved sediment dry',color='green',linestyle='solid')

    plt.xlabel('Mean diameter (µm)',size=14)
    plt.ylabel('dN/dlnd',size=14)
    plt.gca().minorticks_on()
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
    plt.xscale('log')
    plt.legend(loc='upper right')
    plt.ylim(0,2.6)

    #Common range with Fidas Iceland
    plt.figure()
    plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], surf_wet_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil],label='Mean top of sediment wet',color='green',linestyle='dashed')
    plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], surf_dry_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil],label='Mean top of sediment dry',color='green',linestyle='solid')

    plt.xlabel('Mean diameter (µm)',size=14)
    plt.ylabel('dN/dlnd',size=14)
    plt.gca().minorticks_on()
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
    plt.xscale('log')
    plt.legend(loc='upper right')
    plt.ylim(0,2.6)



#We apply the BFT
dD=diameters.diam_max-diameters.diam_min
lamda=30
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
def plot_comparison_morocco_iceland(title, lab_var_top, lab_var_bottom,
                                    dN_dlnD_renorm_morocco,dN_dlnD_renorm_iceland,
                                    paved_sed_wet_renorm_mean_dlnd_nb,paved_sed_dry_renorm_mean_dlnd_nb,
                                    surf_wet_renorm_mean_dlnd_nb,surf_dry_renorm_mean_dlnd_nb,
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
        ymin_top = 1*10 ** 1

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
        ymin_top = 8*10 ** (-7)
        ymax_top = 8 * 10 ** (3)

    if lab_var_bottom == 'Norm. dN/dln$\mathregular{D_i}$' and (
            title == 'FidasU concentrations' or title == 'FidasL concentrations'):
        ymin_bottom = 1 * 10 ** (-3)
        ymax_bottom = 1.75
    elif lab_var_bottom == 'Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$' and title == 'Diffusive flux':
        ymin_bottom = 1 * 10 ** (-4)
        ymax_bottom = 1.2
    elif lab_var_bottom == 'Norm. d|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$' and title == 'Dry deposition flux':
        ymin_bottom = 10 ** (-2)
        ymax_bottom = 1.1
    elif lab_var_bottom == 'Norm. dM/dln$\mathregular{D_i}$' and (
            title == 'FidasU concentrations' or title == 'FidasL concentrations'):
        ymin_bottom = 3 * 10 ** (-3)
        ymax_bottom = 1.2
    elif lab_var_bottom == 'Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$' and title == 'Diffusive flux':
        ymin_bottom = 1 * 10 ** (-4)
        ymax_bottom = 1.5
    elif lab_var_bottom == 'Norm. d|$\mathregular{F_{dep.m.}}$|/dln$\mathregular{D_i}$' and title == 'Dry deposition flux':
        ymin_bottom = 10 ** (-6)
        ymax_bottom = 1.6

    # titles_subplots = ['Wind Dir.: (≥330º - ≤360º) & (≥0º - <150º)','Wind Dir.: (≥150º - <330º) ',]
    titles_subplots = ['Morocco','Iceland' ]

    gs_top = plt.GridSpec(3, 2, hspace=0.06,wspace=0.3, height_ratios=[1.3, 0.2, 1.3])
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
    ax1 = all_axes[0] #left panel Morocco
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
        ncol=2
    legend1 = ax1.legend(handles,labs_int_reg,
                         title='u$_{*}$ (ms⁻¹), Nb. samples',
                         title_fontsize=17, framealpha=1, frameon=True, fontsize=17, markerscale=1,
                         handlelength=1,handletextpad=0.1, columnspacing=0.3,borderaxespad=0.05, loc=loc_legend1, bbox_to_anchor=box1, ncol=ncol)
    leg_lines = legend1.get_lines()
    # change the line width for the legend
    for line in legend1.get_lines():
        line.set_linewidth(4.0)
    #if title=='Diffusive flux':
        #ax1.axvline(x=diameters.diam_mean[2], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)

    ax2 = all_axes[1] #right panel Iceland
    i=1 #This is to only plot the wind sector from western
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
        ncol=2
    legend2 = ax2.legend(handles2,labs_int_reg,
                         title='u$_{*}$ (ms⁻¹), Nb. samples',
                         title_fontsize=17, framealpha=1, frameon=True, fontsize=17, markerscale=1,
                         handlelength=1,handletextpad=0.1, columnspacing=0.3,borderaxespad=0.05, loc=loc_legend1, bbox_to_anchor=box1, ncol=ncol)
    leg_lines = legend2.get_lines()
    # change the line width for the legend
    for line in legend2.get_lines():
        line.set_linewidth(4.0)
    #if title=='Diffusive flux':
        #ax2.axvline(x=diameters_smps.diam_mean[2], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
        #ax2.axvline(x=diameters_smps.diam_mean[13], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)

# Bottom subplots
    ax3 = all_axes[2]  #left panel Morocco
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.shape[0]):
        ax3.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_morocco, '-',color='black',lw=4)
        ax3.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_morocco, '--',color='lime',lw=4)
        ax3.plot(diameterss.diam_mean[26:59], paved_sed_wet_renorm_mean_dlnd_nb[26:59],linestyle='dotted',
                 color='black',lw=3)
        ax3.plot(diameterss.diam_mean[26:59], paved_sed_dry_renorm_mean_dlnd_nb[26:59],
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
        ax4.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_iceland, '-',color='black',lw=4)
        ax4.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_iceland, '--',color='lime',lw=4)
        ax4.plot(diameterss.diam_mean[31:62], surf_wet_renorm_mean_dlnd_nb[31:62],linestyle='dotted',
                 color='black',lw=3)
        ax4.plot(diameterss.diam_mean[31:62], surf_dry_renorm_mean_dlnd_nb[31:62],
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
            ax.set_yscale('log')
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
        ax5.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_morocco, '-',color='black',lw=4)
        ax5.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_morocco, '--',color='lime',lw=4)
        ax5.plot(diameterss.diam_mean[26:59], paved_sed_wet_renorm_mean_dlnd_nb[26:59],linestyle='dotted',
                 color='black',lw=3)
        ax5.plot(diameterss.diam_mean[26:59], paved_sed_dry_renorm_mean_dlnd_nb[26:59],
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
        ax6.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_iceland, '-',color='black',lw=4)
        ax6.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_iceland, '--',color='lime',lw=4)
        ax6.plot(diameterss.diam_mean[31:62], surf_wet_renorm_mean_dlnd_nb[31:62],linestyle='dotted',
                 color='black',lw=3)
        ax6.plot(diameterss.diam_mean[31:62], surf_dry_renorm_mean_dlnd_nb[31:62],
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
    fig.text(0.074, 0.472, '(c)', fontsize=26)
    fig.text(0.515, 0.472, '(d)', fontsize=26)
    if title=='Diffusive flux' and lab_var_top == 'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)':
        title='Number diffusive flux'
    elif title=='Diffusive flux' and lab_var_top == 'd$\mathregular{F_m}$/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)':
        title='Mass diffusive flux'
    fig.suptitle(title, fontsize=29, y=0.95)
    fig.tight_layout()
    fig.set_size_inches(14, 13)
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=200)

plot_comparison_morocco_iceland('Diffusive flux',
                                'd$\mathregular{F_m}$/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)',
                                'Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$',dV_dlnD_renorm_morocco,dV_dlnD_renorm_iceland,paved_sed_wet_renorm_mean_dlnd,paved_sed_dry_renorm_mean_dlnd,
                                    surf_wet_renorm_mean_dlnd,surf_dry_renorm_mean_dlnd,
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
                                diameters_aggreg_mor,diameters_aggreg_iceland,diameters, u_star_la_ice,
                                path_folder, 'Fm_Morocco_Iceland_integrated_resolution_with_soils_and_BFT_26032024')

plot_comparison_morocco_iceland('Diffusive flux',
                                    'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)',
                                    'Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$',dN_dlnD_renorm_morocco,dN_dlnD_renorm_iceland,paved_sed_wet_renorm_mean_dlnd_nb,paved_sed_dry_renorm_mean_dlnd_nb,
                                    surf_wet_renorm_mean_dlnd_nb,surf_dry_renorm_mean_dlnd_nb,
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
                                diameters_aggreg_mor,diameters_aggreg_iceland,diameters, u_star_la_ice,
                                path_folder, 'Fn_Morocco_Iceland_integrated_resolution_with_soils_and_BFT_26032024')




#Test
plt.figure()
colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
              'black']
for j in range(F_diffusive_nb_u_star_avg_dlogd_norm_lim.shape[0]):
    plt.gca().plot(diameters.diam_mean[30:58], dN_dlnD_renorm_morocco, '-', color='black', lw=4)
    plt.gca().plot(diameters.diam_mean[30:58], dN_dlnD_renorm_morocco, '--', color='lime', lw=4)
    plt.gca().plot(diameters.diam_mean[26:59], paved_sed_wet_renorm_mean_dlnd_nb[26:59], linestyle='dotted',
             color='black', lw=3)
    plt.gca().plot(diameters.diam_mean[26:59], paved_sed_dry_renorm_mean_dlnd_nb[26:59],
             color='black', lw=3)
    plt.gca().plot(diameters_aggreg_mor.diam_mean.iloc[2:], F_diffusive_nb_u_star_avg_dlogd_norm_lim.iloc[j, 2:],
             markersize=17, color=colors_lab[j])
y_minor = mticker.LogLocator(base=10.0, subs=np.arange(1.0, 10.0) * 0.1, numticks=10)
plt.gca().yaxis.set_minor_locator(y_minor)
plt.gca().yaxis.set_minor_formatter(mticker.NullFormatter())
plt.gca().xaxis.set_minor_locator(y_minor)
plt.gca().xaxis.set_minor_formatter(mticker.NullFormatter())
log_locator_major = mticker.LogLocator(base=10.0, numticks=2)
plt.gca().yaxis.set_major_locator(log_locator_major)
# Set major locator for x-axis with base 10
plt.gca().xaxis.set_major_locator(mticker.LogLocator(base=10.0))
plt.gca().grid(b=True, which='major', color='k', linestyle='-')
plt.gca().grid(b=True, which='minor', color='grey', linestyle='--')
plt.xscale('log')
plt.yscale('log')
plt.xlabel('Mean diameter',fontsize=18)
plt.ylabel('Norm. dN/dlnD',fontsize=18)

plt.figure()
colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
              'black']
for j in range(F_diffusive_mass_u_star_avg_dlogd_norm_lim.shape[0]):
    plt.gca().plot(diameters.diam_mean[30:58], dV_dlnD_renorm_morocco, '-', color='black', lw=4)
    plt.gca().plot(diameters.diam_mean[30:58], dV_dlnD_renorm_morocco, '--', color='lime', lw=4)
    plt.gca().plot(diameters.diam_mean[26:59], paved_sed_wet_renorm_mean_dlnd[26:59], linestyle='dotted',
             color='black', lw=3)
    plt.gca().plot(diameters.diam_mean[26:59], paved_sed_dry_renorm_mean_dlnd[26:59],
             color='black', lw=3)
    plt.gca().plot(diameters_aggreg_mor.diam_mean.iloc[2:], F_diffusive_mass_u_star_avg_dlogd_norm_lim.iloc[j, 2:],
             markersize=17, color=colors_lab[j])

y_minor = mticker.LogLocator(base=10.0, subs=np.arange(1.0, 10.0) * 0.1, numticks=10)
plt.gca().yaxis.set_minor_locator(y_minor)
plt.gca().yaxis.set_minor_formatter(mticker.NullFormatter())
plt.gca().xaxis.set_minor_locator(y_minor)
plt.gca().xaxis.set_minor_formatter(mticker.NullFormatter())
log_locator_major = mticker.LogLocator(base=10.0, numticks=2)
plt.gca().yaxis.set_major_locator(log_locator_major)
# Set major locator for x-axis with base 10
plt.gca().xaxis.set_major_locator(mticker.LogLocator(base=10.0))
plt.gca().grid(b=True, which='major', color='k', linestyle='-')
plt.gca().grid(b=True, which='minor', color='grey', linestyle='--')
plt.xscale('log')
plt.yscale('log')
plt.xlabel('Mean diameter',fontsize=18)
plt.ylabel('Norm. dV/dlnD',fontsize=18)

plt.figure()
for j in range(F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].shape[0]):
    plt.gca().plot(diameters.diam_mean[30:58], dN_dlnD_renorm_iceland, '-', color='black', lw=4)
    plt.gca().plot(diameters.diam_mean[30:58], dN_dlnD_renorm_iceland, '--', color='lime', lw=4)
    plt.gca().plot(diameters.diam_mean[31:62], surf_wet_renorm_mean_dlnd_nb[31:62], linestyle='dotted',
             color='black', lw=3)
    plt.gca().plot(diameters.diam_mean[31:62], surf_dry_renorm_mean_dlnd_nb[31:62],
             color='black', lw=3)
    plt.gca().plot(diameters_aggreg_iceland.diam_mean.iloc[1:-2], F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[j, 1:-2],
             markersize=17, color=colors_lab[j])
y_minor = mticker.LogLocator(base=10.0, subs=np.arange(1.0, 10.0) * 0.1, numticks=10)
plt.gca().yaxis.set_minor_locator(y_minor)
plt.gca().yaxis.set_minor_formatter(mticker.NullFormatter())
plt.gca().xaxis.set_minor_locator(y_minor)
plt.gca().xaxis.set_minor_formatter(mticker.NullFormatter())
log_locator_major = mticker.LogLocator(base=10.0, numticks=2)
plt.gca().yaxis.set_major_locator(log_locator_major)
# Set major locator for x-axis with base 10
plt.gca().xaxis.set_major_locator(mticker.LogLocator(base=10.0))
plt.gca().grid(b=True, which='major', color='k', linestyle='-')
plt.gca().grid(b=True, which='minor', color='grey', linestyle='--')
plt.xscale('log')
plt.yscale('log')
plt.xlabel('Mean diameter',fontsize=18)
plt.ylabel('Norm. dN/dlnD',fontsize=18)

plt.figure()
for j in range(F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].shape[0]):
    plt.gca().plot(diameters.diam_mean[30:58], dV_dlnD_renorm_iceland, '-', color='black', lw=4)
    plt.gca().plot(diameters.diam_mean[30:58], dV_dlnD_renorm_iceland, '--', color='lime', lw=4)
    plt.gca().plot(diameters.diam_mean[31:62], surf_wet_renorm_mean_dlnd[31:62], linestyle='dotted',
             color='black', lw=3)
    plt.gca().plot(diameters.diam_mean[31:62], surf_dry_renorm_mean_dlnd[31:62],
             color='black', lw=3)
    plt.gca().plot(diameters_aggreg_iceland.diam_mean.iloc[1:-2], F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[j, 1:-2],
             markersize=17, color=colors_lab[j])
y_minor = mticker.LogLocator(base=10.0, subs=np.arange(1.0, 10.0) * 0.1, numticks=10)
plt.gca().yaxis.set_minor_locator(y_minor)
plt.gca().yaxis.set_minor_formatter(mticker.NullFormatter())
plt.gca().xaxis.set_minor_locator(y_minor)
plt.gca().xaxis.set_minor_formatter(mticker.NullFormatter())
log_locator_major = mticker.LogLocator(base=10.0, numticks=2)
plt.gca().yaxis.set_major_locator(log_locator_major)
# Set major locator for x-axis with base 10
plt.gca().xaxis.set_major_locator(mticker.LogLocator(base=10.0))
plt.gca().grid(b=True, which='major', color='k', linestyle='-')
plt.gca().grid(b=True, which='minor', color='grey', linestyle='--')
plt.xscale('log')
plt.yscale('log')
plt.xlabel('Mean diameter',fontsize=18)
plt.ylabel('Norm. dV/dlnD',fontsize=18)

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
