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
from scipy.stats import norm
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
plot_figfluxes_vs_u_star_iceland=False
plot_figfluxes_vs_u_star_morocco=False
tests=False
new_plot_time_series=False
plot_direct_saltation=False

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

path = common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/santris/MOR19_201909'
#### SALTATION FLUX ######
Q_mor = pd.DataFrame()
Q_avg15min_mor = pd.DataFrame()
dmean_1min_mor = pd.DataFrame()
dmean_15min_mor = pd.DataFrame()
for i in range(1, 30):
    dia = "%02d" % (i)
    whole_path = path + dia + '_saltation_flux.nc'
    Q_daily, Q_avg15min_daily, dmean1min_daily, dmean_avg15min_daily = open_saltation_netcdf(whole_path)
    print(whole_path)
    Q_mor = Q_mor.append(Q_daily)
    Q_avg15min_mor = Q_avg15min_mor.append(Q_avg15min_daily)
    dmean_1min_mor = dmean_1min_mor.append(dmean1min_daily)
    dmean_15min_mor = dmean_15min_mor.append(dmean_avg15min_daily)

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
Q_avg15min_mor = Q_avg15min_mor.loc[interval_of_study_start:interval_of_study_end]
dmean_15min_mor = dmean_15min_mor.loc[interval_of_study_start:interval_of_study_end]
# We have less values of Q because data finish on 29sept at 23:45h so we add nans until 1oct 8h
Q_avg15min_mor = Q_avg15min_mor.reindex(
    pd.date_range(start=u_star_law.index[0], end=u_star_law.index[-1],
                  freq='900s'))  # Filling the gaps with NaN
dmean_15min_mor = dmean_15min_mor.reindex(
    pd.date_range(start=u_star_law.index[0], end=u_star_law.index[-1],
                  freq='900s'))  # Filling the gaps with NaN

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
del wind_comp_02, wind_comp_008, wind_comp_004, wind_comp_10, wind_comp_05,wspd_iceland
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
    # We remove the diffusive_flux values in which total net diffusive flux in mass and number is negative
    F_diffusive_mass.iloc[(np.where(F_diffusive_nb.Cn < 0))[0]] = np.nan
    F_diffusive_nb.iloc[(np.where(F_diffusive_mass.Cn_mass < 0))[0]] = np.nan
    F_diffusive_mass.iloc[(np.where(F_diffusive_mass.Cn_mass < 0))[0]] = np.nan
    F_diffusive_nb.iloc[(np.where(F_diffusive_nb.Cn < 0))[0]] = np.nan
    color_variable = copy.deepcopy(color_variable)
    Q_avg15min = copy.deepcopy(Q_avg15mi)
    u_star_law = copy.deepcopy(u_star_la)

    # We also select only the timesteps in which all the bins above the anthropogenic mode are positive
    # 1:14 means from diam_min=0.65microns to diam_max=27.38microns
    F_diffusive_nb.loc[
        F_diffusive_mass[(F_diffusive_mass.iloc[:, 1:14] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass.loc[
        F_diffusive_nb[(F_diffusive_nb.iloc[:, 1:14] <= 0).any(axis=1)].index] = np.nan
    # we filter the rest of the negative values
    F_diffusive_nb.loc[
        F_diffusive_nb[(F_diffusive_nb.iloc[:, 1:14] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass.loc[
        F_diffusive_mass[(F_diffusive_mass.iloc[:, 1:14] <= 0).any(axis=1)].index] = np.nan

    # We recalculate the total nb and mass of particles removing the first 2 bins in integrated size bin
    # So cn and cn_mass are the total amount of particles from 0.65microns to 27.38 microns in integrated size bin
    F_diffusive_nb.Cn = F_diffusive_nb.iloc[:, 1:14].sum(axis=1, min_count=1)
    F_diffusive_mass.Cn_mass = F_diffusive_mass.iloc[:, 1:14].sum(axis=1, min_count=1)

    # So cn and cn_mass are the total amount of particles from 0.65microns to 19.10 microns in original size bin to match Moroccan results
    F_diffusive_nb_orig.Cn = F_diffusive_nb_orig.iloc[:, 4:51].sum(axis=1, min_count=1)
    F_diffusive_mass_orig.Cn_mass = F_diffusive_mass_orig.iloc[:, 4:51].sum(axis=1, min_count=1)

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
    if color_variable_name=='Wind direction 2m (°)':
        sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=color_variable.sdir02, cmap=cmap, norm=norm,
                         marker="*",
                         s=50, alpha=1, edgecolors='none', zorder=33)
    elif color_variable_name=='Saltation flux (gm⁻¹s⁻¹)':
        sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=color_variable.Q_santri4_bf*1000, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
    elif color_variable_name=='Mean diameter of saltator (µm)':
        sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=color_variable.dmean_Q_santri4, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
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
    u_star_law2[Q_avg15min2*1000 < 20] = np.nan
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
             'F=(%.2e)u$_*^{%.2f}$ for Q>20g/(ms), R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=ax1.transAxes,
             color='black',
             size=17, bbox=dict(facecolor='white', edgecolor='none'),
             weight='bold')  # 0.011, 0.88 'F$_{{d}}$=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.1ms⁻¹'
    #F=(%.2e)u$_*^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f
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

    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.set_ylabel('Diffusive flux (μgm⁻²s⁻¹)', fontsize=17)
    ax1.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    ax1.set_ylim(2 * 10 ** (0), 2 * 10 ** 4)
    # ax1.set_ylim(8 * 10 ** (-4), 1 * 10 ** 4)
    ax1.set_xlim(0.1, 0.7)
    ax1.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax1.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax1.set_axisbelow(True)
    ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')

    # We plot saltation flux in g/ms versus u_star_law. Data are in kg but for representation we use g so we multiply by 1000
    ax2.minorticks_on()
    if color_variable_name=='Wind direction 2m (°)':
        sc = ax2.scatter(u_star_law.u_star_law, Q_avg15min.Q_santri4_bf * 1000, c=color_variable.sdir02, cmap=cmap, norm=norm,
                         marker="*",
                         s=50, alpha=1, edgecolors='none', zorder=33)
    elif color_variable_name=='Saltation flux (gm⁻¹s⁻¹)':
        sc = ax2.scatter(u_star_law.u_star_law, Q_avg15min.Q_santri4_bf * 1000, c=color_variable.Q_santri4_bf*1000, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
    elif color_variable_name=='Mean diameter of saltator (µm)':
        sc = ax2.scatter(u_star_law.u_star_law, Q_avg15min.Q_santri4_bf * 1000, c=color_variable.dmean_Q_santri4, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5,zorder=33)

    Q_avg15min2 = copy.deepcopy(Q_avg15min)
    u_star_law4 = copy.deepcopy(u_star_law)
    Q_avg15min2.iloc[u_star_law4.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    u_star_law4.iloc[Q_avg15min2.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
    Q_avg15min2 = Q_avg15min2.Q_santri4_bf.dropna()
    u_star_law4 = u_star_law4.u_star_law.dropna()


    # We focus for u*>0.16
    # We focus for u*>0.3
    # u_star_law2[u_star_law2 < 0.3] = np.nan
    u_star_law4[Q_avg15min2 * 1000 < 20] = np.nan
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
             'Q=(%.2e)u$_*^{%.2f}$ for Q>20g/(ms), R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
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
    ax2.set_xlim(0.1, 0.7)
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
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
    elif color_variable_name=='Mean diameter of saltator (µm)':
        sc = ax3.scatter(u_star_law.u_star_law, sandblasting_eff, c=color_variable.dmean_Q_santri4, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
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
    u_star_law5[Q_avg15min2 * 1000 < 20] = np.nan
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
             'F/Q=(%.2e)u$_*^{%.2f}$ for Q>20g/(ms), R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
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
    ax3.set_xlim(0.1, 0.7)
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
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
    elif color_variable_name=='Mean diameter of saltator (µm)':
        sc = ax4.scatter(Q_avg15min.Q_santri4_bf * 1000, sandblasting_eff, c=color_variable.dmean_Q_santri4, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)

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

    sandblasting_eff4[Q_avg15min4.Q_santri4_bf * 1000 < 20] = np.nan
    Q_avg15min4[Q_avg15min4.Q_santri4_bf * 1000 < 20] = np.nan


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
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(0, 135)  # For Q between 0 and 135 and for dmean between 115-295
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Saltation flux (gm⁻¹s⁻¹)', fontsize=17, labelpad=-44)
    elif color_variable_name=='Mean diameter of saltator (µm)':
        sc = ax1.scatter(u_star_law.u_star_law, dmean_15min.dmean_Q_santri4,
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)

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
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(0, 135)  # For Q between 0 and 135 and for dmean between 115-295
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Saltation flux (gm⁻¹s⁻¹)', fontsize=17, labelpad=-44)
    elif color_variable_name == 'Mean diameter of saltator (µm)':
        sc = ax1.scatter(u_star_law.u_star_law, dmean_15min.dmean_Q_santri4,
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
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
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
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
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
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
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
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
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
    elif color_variable_name == 'Mean diameter of saltator (µm)':
        sc = ax1.scatter(dmean_15min.dmean_Q_santri4,Q_avg15min.Q_santri4_bf*1000, c=u_star_law.u_star_law,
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
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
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



if plot_figfluxes_vs_u_star_iceland == True:
    plt.rc('ytick', labelsize=15)
    plt.rc('xtick', labelsize=15)
    figfluxes_vs_u_star_iceland(u_star_law_iceland,'Wind direction 2m (°)', sdir_avg15min_iceland, F_diffusive_nb_iceland, F_diffusive_nb_aggregate_iceland,
               F_diffusive_mass_iceland, F_diffusive_mass_aggregate_iceland, Q_avg15min, dmean_15min,
               True, True, '',
               'figfluxes_against_u_star065to19_iceland_by_wind_direction_for_Q_above20.png', 'dmean_against_u_star_iceland_by_wind_direction.png',                            'F_against_Q_iceland_by_wind_direction.png',
                            'sandblasting_against_mean_diam_salt_iceland_by_wind_direction.png',
                            'Q_against_mean_diam_salt_iceland_by_wind_direction.png',
                            'F_against_mean_diam_salt_iceland_by_wind_direction.png',
               path_folder)
    figfluxes_vs_u_star_iceland(u_star_law_iceland,'Saltation flux (gm⁻¹s⁻¹)', Q_avg15min, F_diffusive_nb_iceland, F_diffusive_nb_aggregate_iceland,
               F_diffusive_mass_iceland, F_diffusive_mass_aggregate_iceland, Q_avg15min, dmean_15min,
               True, True, '',
               'figfluxes_against_u_star065to19_iceland_by_Q_for_Q_above20.png', 'dmean_against_u_star_iceland_by_Q.png','F_against_Q_iceland_per_u_star.png',
                            'sandblasting_against_mean_diam_salt_iceland_by_Q.png',
                            'Q_against_mean_diam_salt_iceland.png', 'F_against_mean_diam_salt_iceland_by_Q.png',
               path_folder)
    figfluxes_vs_u_star_iceland(u_star_law_iceland,'Mean diameter of saltator (µm)', dmean_15min, F_diffusive_nb_iceland, F_diffusive_nb_aggregate_iceland,
               F_diffusive_mass_iceland, F_diffusive_mass_aggregate_iceland, Q_avg15min, dmean_15min,
               True, True, '',
               'figfluxes_against_u_star065to19_iceland_by_mean_diam_saltator_for_Q_above20.png', 'dmean_against_u_star_iceland.png','F_against_Q_iceland_by_mean_diam_saltator.png',
                            'sandblasting_against_mean_diam_salt_iceland_by_u_star.png',
                            'Q_against_mean_diam_salt_iceland_by_u_star.png',
                            'F_against_mean_diam_salt_iceland_by_u_star.png',
               path_folder)

#morocco
def figfluxes_vs_u_star_morocco(u_star_la, color_variable_name,color_variable, F_diffusive_n, F_diffusive_mas, Q_avg15mi, dmean_15mi,
               lower_limit_PSD_bin, common_vals, name, name2,name3,name4,name5,name6, path_folder):
    # This figure has to be done with the integrated resolution of the bins (4 by 4)
    # select_wind_dir==True means we want to make the plot considering only one wind direction
    # dir_w=='mhamid'means we consider only wind direction coming from M'hamid'
    # common_vals==True means we consider exactly the same values of F and Q
    F_diffusive_mass = copy.deepcopy(F_diffusive_mas)
    F_diffusive_nb = copy.deepcopy(F_diffusive_n)
    # We remove the diffusive_flux values in which total net diffusive flux in mass and number is negative
    F_diffusive_mass.iloc[(np.where(F_diffusive_nb.Cn < 0))[0]] = np.nan
    F_diffusive_nb.iloc[(np.where(F_diffusive_mass.Cn_mass < 0))[0]] = np.nan
    F_diffusive_mass.iloc[(np.where(F_diffusive_mass.Cn_mass < 0))[0]] = np.nan
    F_diffusive_nb.iloc[(np.where(F_diffusive_nb.Cn < 0))[0]] = np.nan
    color_variable = copy.deepcopy(color_variable)
    Q_avg15min = copy.deepcopy(Q_avg15mi)
    u_star_law = copy.deepcopy(u_star_la)
    dmean_15min = copy.deepcopy(dmean_15mi)
    # We also select only the timesteps in which all the bins above the anthropogenic mode are positive
    F_diffusive_nb.loc[
        F_diffusive_mass[(F_diffusive_mass.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass.loc[
        F_diffusive_nb[(F_diffusive_nb.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
    # we filter the rest of the negative values
    F_diffusive_nb.loc[
        F_diffusive_nb[(F_diffusive_nb.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass.loc[
        F_diffusive_mass[(F_diffusive_mass.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan

    # We recalculate the total nb and mass of particles from 0.65microns to 19.11 microns
    F_diffusive_nb.Cn = F_diffusive_nb.iloc[:, 4:-1].sum(axis=1, min_count=1)
    F_diffusive_mass.Cn_mass = F_diffusive_mass.iloc[:, 4:-1].sum(axis=1, min_count=1)
    if common_vals == True:
        # We remove the diffusive_flux values in which saltation flux is nan
        dmean_15min.iloc[Q_avg15min.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
        F_diffusive_mass.iloc[Q_avg15min.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
        Q_avg15min.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
        dmean_15min.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
        color_variable.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
    sandblasting_eff = pd.DataFrame((F_diffusive_mass.Cn_mass / 10 ** (9)) / (Q_avg15min.Q_santri4_bf))

    F_diffusive_mass_haboob6 = F_diffusive_mass.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
    Q_avg15min_haboob6 = Q_avg15min.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
    sandblasting_eff_haboob6 = sandblasting_eff.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
    color_variable_haboob6 = color_variable.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
    F_diffusive_mass_haboob4 = F_diffusive_mass.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
    Q_avg15min_haboob4 = Q_avg15min.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
    sandblasting_eff_haboob4 = sandblasting_eff.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
    color_variable_haboob4 = color_variable.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
    u_star_law_haboob6 = u_star_law.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
    u_star_law_haboob4 = u_star_law.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
    # if select_wind_dir == True:
    #     if dir_w == 'mhamid':
    #         F_diffusive_mass.loc[(sdir_avg15min.sdir02 < 45) | (sdir_avg15min.sdir02 > 90)] = np.nan
    #         u_star_law.loc[(sdir_avg15min.sdir02 < 45) | (sdir_avg15min.sdir02 > 90)] = np.nan
    #         Q_avg15min.loc[(sdir_avg15min.sdir02 < 45) | (sdir_avg15min.sdir02 > 90)] = np.nan
    #         sandblasting_eff.loc[(sdir_avg15min.sdir02 < 45) | (sdir_avg15min.sdir02 > 90)] = np.nan
    #         sdir_avg15min.loc[(sdir_avg15min.sdir02 < 45) | (sdir_avg15min.sdir02 > 90)] = np.nan
    #     else:
    #         F_diffusive_mass.loc[(sdir_avg15min.sdir02 < 225) | (sdir_avg15min.sdir02 > 270)] = np.nan
    #         u_star_law.loc[(sdir_avg15min.sdir02 < 225) | (sdir_avg15min.sdir02 > 270)] = np.nan
    #         Q_avg15min.loc[(sdir_avg15min.sdir02 < 225) | (sdir_avg15min.sdir02 > 270)] = np.nan
    #         sandblasting_eff.loc[(sdir_avg15min.sdir02 < 225) | (sdir_avg15min.sdir02 > 270)] = np.nan
    #         sdir_avg15min.loc[(sdir_avg15min.sdir02 < 225) | (sdir_avg15min.sdir02 > 270)] = np.nan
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
    if color_variable_name=='Wind direction 2m (°)':
        sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=color_variable.sdir02, cmap=cmap, norm=norm,
                         marker="*",
                         s=50, alpha=1, edgecolors='none', zorder=1)
        sc = ax1.scatter(u_star_law_haboob4.u_star_law, F_diffusive_mass_haboob4.Cn_mass,
                         c=color_variable_haboob4.sdir02, cmap=cmap, norm=norm, marker='s', s=40,
                         edgecolors='dimgrey', label='Haboob 04/09',zorder=2)
        sc = ax1.scatter(u_star_law_haboob6.u_star_law, F_diffusive_mass_haboob6.Cn_mass,
                         c=color_variable_haboob6.sdir02, cmap=cmap, norm=norm, marker="^", s=49,
                         edgecolors='dimgrey', label='Haboob 06/09',zorder=2)

    elif color_variable_name=='Saltation flux (gm⁻¹s⁻¹)':
        sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=color_variable.Q_santri4_bf*1000, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=1,vmin=0, vmax=135)
        sc = ax1.scatter(u_star_law_haboob4.u_star_law, F_diffusive_mass_haboob4.Cn_mass,
                         c=color_variable_haboob4.Q_santri4_bf*1000, cmap='hot_r', marker='s', s=40,
                         edgecolors='dimgrey', label='Haboob 04/09',zorder=2,vmin=0, vmax=135)
        sc = ax1.scatter(u_star_law_haboob6.u_star_law, F_diffusive_mass_haboob6.Cn_mass,
                         c=color_variable_haboob6.Q_santri4_bf*1000, cmap='hot_r', marker="^", s=99,
                         edgecolors='dimgrey', label='Haboob 06/09',zorder=2,vmin=0, vmax=135)
    elif color_variable_name=='Mean diameter of saltator (µm)':
        sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=color_variable.dmean_Q_santri4, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=1,vmin=115, vmax=295)
        sc = ax1.scatter(u_star_law_haboob4.u_star_law, F_diffusive_mass_haboob4.Cn_mass,
                         c=color_variable_haboob4.dmean_Q_santri4, cmap='hot_r', marker='s', s=40,
                         edgecolors='dimgrey', label='Haboob 04/09',zorder=2,vmin=115, vmax=295)
        sc = ax1.scatter(u_star_law_haboob6.u_star_law, F_diffusive_mass_haboob6.Cn_mass,
                         c=color_variable_haboob6.dmean_Q_santri4, cmap='hot_r', marker="^", s=99,
                         edgecolors='dimgrey', label='Haboob 06/09',zorder=2,vmin=115, vmax=295)

    legend_elements = [Line2D([0], [0], linestyle='None', marker='s', color='dimgrey', label='Haboob 04/09',
                              markerfacecolor='white', markersize=8),
                       Line2D([0], [0], linestyle='None', marker='^', color='dimgrey', label='Haboob 06/09',
                              markerfacecolor='white', markersize=8)]
    ax1.legend(handles=legend_elements, loc=4, fontsize=15)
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
    #u_star_law2[u_star_law2 < 0.16] = np.nan
    u_star_law2[Q_avg15min2 * 1000 < 20] = np.nan

    F_diffusive_mass2[u_star_law2.isna().to_numpy().nonzero()[0]] = np.nan
    F_diffusive_mass2 = F_diffusive_mass2.dropna()
    u_star_law2 = u_star_law2.dropna()
    fit = np.polyfit(np.log(u_star_law2), np.log(F_diffusive_mass2), 1)
    x = np.linspace(u_star_law2.min(), u_star_law2.max(), 1000000)
    ax1.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
    print('F vs u* for u*>0.16m/s')
    print(fit)
    x_1 = sm.add_constant(np.log(u_star_law2))
    res1 = sm.OLS(endog=np.log(F_diffusive_mass2), exog=x_1).fit()
    slope = res1.params[0]
    print(res1.summary())
    ax1.text(0.011, 0.935,
             'F=(%.2e)u$_*^{%.2f}$ for Q>20g/(ms), R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=ax1.transAxes,
             color='black',
             size=17, bbox=dict(facecolor='white', edgecolor='none'),
             weight='bold')  # 0.011, 0.88 'F$_{{d}}$=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.1ms⁻¹'
    #'F=(%.2e)u$_*^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f'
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
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.set_ylabel('Diffusive flux (μgm⁻²s⁻¹)', fontsize=17)
    ax1.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    ax1.set_ylim(2 * 10 ** (0), 2 * 10 ** 4)
    # ax1.set_ylim(8 * 10 ** (-4), 1 * 10 ** 4)
    ax1.set_xlim(0.1, 0.7)
    ax1.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax1.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax1.set_axisbelow(True)
    ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    # We plot saltation flux in g/ms versus u_star_law. Data are in kg but for representation we use g so we multiply by 1000
    ax2.minorticks_on()
    if color_variable_name=='Wind direction 2m (°)':
        sc = ax2.scatter(u_star_law.u_star_law, Q_avg15min.Q_santri4_bf * 1000, c=color_variable.sdir02, cmap=cmap, norm=norm,
                         marker="*",
                         s=50, alpha=1, edgecolors='none', zorder=1)
        sc = ax2.scatter(u_star_law_haboob4.u_star_law, Q_avg15min_haboob4.Q_santri4_bf * 1000,
                         c=color_variable_haboob4.sdir02,
                         cmap=cmap, norm=norm, marker='s', s=40,
                         edgecolors='dimgrey', label='Haboob 04/09',zorder=2)
        sc = ax2.scatter(u_star_law_haboob6.u_star_law, Q_avg15min_haboob6.Q_santri4_bf * 1000,
                         c=color_variable_haboob6.sdir02,
                         cmap=cmap, norm=norm, marker="^", s=49,
                         edgecolors='dimgrey', label='Haboob 06/09',zorder=2)
    elif color_variable_name=='Saltation flux (gm⁻¹s⁻¹)':
        sc = ax2.scatter(u_star_law.u_star_law, Q_avg15min.Q_santri4_bf * 1000, c=color_variable.Q_santri4_bf*1000, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=1,vmin=0, vmax=135)
        sc = ax2.scatter(u_star_law_haboob4.u_star_law, Q_avg15min_haboob4.Q_santri4_bf * 1000,
                         c=color_variable_haboob4.Q_santri4_bf*1000, cmap='hot_r', marker='s', s=40,
                         edgecolors='dimgrey', label='Haboob 04/09',zorder=2,vmin=0, vmax=135)
        sc = ax2.scatter(u_star_law_haboob6.u_star_law, Q_avg15min_haboob6.Q_santri4_bf * 1000,
                         c=color_variable_haboob6.Q_santri4_bf*1000, cmap='hot_r', marker="^", s=99,
                         edgecolors='dimgrey', label='Haboob 06/09',zorder=2,vmin=0, vmax=135)
    elif color_variable_name=='Mean diameter of saltator (µm)':
        sc = ax2.scatter(u_star_law.u_star_law, Q_avg15min.Q_santri4_bf * 1000, c=color_variable.dmean_Q_santri4, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5,zorder=1,vmin=115, vmax=295)
        sc = ax2.scatter(u_star_law_haboob4.u_star_law, Q_avg15min_haboob4.Q_santri4_bf * 1000,
                         c=color_variable_haboob4.dmean_Q_santri4, cmap='hot_r', marker='s', s=40,
                         edgecolors='dimgrey', label='Haboob 04/09',zorder=2,vmin=115, vmax=295)
        sc = ax2.scatter(u_star_law_haboob6.u_star_law, Q_avg15min_haboob6.Q_santri4_bf * 1000,
                         c=color_variable_haboob6.dmean_Q_santri4, cmap='hot_r', marker="^", s=99,
                         edgecolors='dimgrey', label='Haboob 06/09',zorder=2,vmin=115, vmax=295)

    legend_elements = [Line2D([0], [0], linestyle='None', marker='s', color='dimgrey', label='Haboob 04/09',
                              markerfacecolor='white', markersize=8),
                       Line2D([0], [0], linestyle='None', marker='^', color='dimgrey', label='Haboob 06/09',
                              markerfacecolor='white', markersize=8)]
    ax2.legend(handles=legend_elements, loc=4, fontsize=15)
    Q_avg15min2 = copy.deepcopy(Q_avg15min)
    u_star_law4 = copy.deepcopy(u_star_law)
    Q_avg15min2.iloc[u_star_law4.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    u_star_law4.iloc[Q_avg15min2.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
    Q_avg15min2 = Q_avg15min2.Q_santri4_bf.dropna()
    u_star_law4 = u_star_law4.u_star_law.dropna()
    # We focus for u*>0.16
    #u_star_law4[u_star_law4 < 0.16] = np.nan
    # We focus for Q>20g/(ms)
    u_star_law4[Q_avg15min2 * 1000 < 20] = np.nan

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
             'Q=(%.2e)u$_*^{%.2f}$ for Q>20g/(ms), R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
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
    ax2.set_xlim(0.1, 0.7)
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
                         s=50, alpha=1, edgecolors='none', zorder=1)
        sc = ax3.scatter(u_star_law_haboob4.u_star_law, sandblasting_eff_haboob4,
                         c=color_variable_haboob4.sdir02,
                         cmap=cmap, norm=norm, marker='s', s=40,
                         edgecolors='dimgrey', label='Haboob 04/09',zorder=2)
        sc = ax3.scatter(u_star_law_haboob6.u_star_law, sandblasting_eff_haboob6,
                         c=color_variable_haboob6.sdir02,
                         cmap=cmap, norm=norm, marker="^", s=49,
                         edgecolors='dimgrey', label='Haboob 06/09',zorder=2)
    elif color_variable_name=='Saltation flux (gm⁻¹s⁻¹)':
        sc = ax3.scatter(u_star_law.u_star_law, sandblasting_eff, c=color_variable.Q_santri4_bf*1000, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=1,vmin=0, vmax=135)
        sc = ax3.scatter(u_star_law_haboob4.u_star_law, sandblasting_eff_haboob4,
                         c=color_variable_haboob4.Q_santri4_bf*1000,
                         cmap='hot_r', marker='s', s=40,
                         edgecolors='dimgrey', label='Haboob 04/09',zorder=2,vmin=0, vmax=135)
        sc = ax3.scatter(u_star_law_haboob6.u_star_law, sandblasting_eff_haboob6,
                         c=color_variable_haboob6.Q_santri4_bf*1000,
                         cmap='hot_r', marker="^", s=99,
                         edgecolors='dimgrey', label='Haboob 06/09',zorder=2,vmin=0, vmax=135)
    elif color_variable_name=='Mean diameter of saltator (µm)':
        sc = ax3.scatter(u_star_law.u_star_law, sandblasting_eff, c=color_variable.dmean_Q_santri4, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=1,vmin=115, vmax=295)
        sc = ax3.scatter(u_star_law_haboob4.u_star_law, sandblasting_eff_haboob4,
                         c=color_variable_haboob4.dmean_Q_santri4,
                         cmap='hot_r', marker='s', s=40,
                         edgecolors='dimgrey', label='Haboob 04/09',zorder=2,vmin=115, vmax=295)
        sc = ax3.scatter(u_star_law_haboob6.u_star_law, sandblasting_eff_haboob6,
                         c=color_variable_haboob6.dmean_Q_santri4,
                         cmap='hot_r', marker="^", s=99,
                         edgecolors='dimgrey', label='Haboob 06/09',zorder=2,vmin=115, vmax=295)
    legend_elements = [Line2D([0], [0], linestyle='None', marker='s', color='dimgrey', label='Haboob 04/09',
                              markerfacecolor='white', markersize=8),
                       Line2D([0], [0], linestyle='None', marker='^', color='dimgrey', label='Haboob 06/09',
                              markerfacecolor='white', markersize=8)]
    ax3.legend(handles=legend_elements, loc=4, fontsize=15)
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
    # u_star_law2[u_star_law2 < 0.16] = np.nan
    u_star_law5[Q_avg15min2 * 1000 < 20] = np.nan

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
             'F/Q=(%.2e)u$_*^{%.2f}$ for Q>20g/(ms), R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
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
    ax3.set_xlim(0.1, 0.7)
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
                         s=50, alpha=1, edgecolors='none', zorder=1)
        sc = ax4.scatter(Q_avg15min_haboob4.Q_santri4_bf * 1000, sandblasting_eff_haboob4,
                         c=color_variable_haboob4.sdir02,
                         cmap=cmap, norm=norm, marker='s', s=40,
                         edgecolors='dimgrey', label='Haboob 04/09',zorder=2)
        sc = ax4.scatter(Q_avg15min_haboob6.Q_santri4_bf * 1000, sandblasting_eff_haboob6,
                         c=color_variable_haboob6.sdir02,
                         cmap=cmap, norm=norm, marker="^", s=49,
                         edgecolors='dimgrey', label='Haboob 06/09',zorder=2)
    elif color_variable_name=='Saltation flux (gm⁻¹s⁻¹)':
        sc = ax4.scatter(Q_avg15min.Q_santri4_bf * 1000, sandblasting_eff, c=color_variable.Q_santri4_bf*1000, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=1,vmin=0, vmax=135)
        sc = ax4.scatter(Q_avg15min_haboob4.Q_santri4_bf * 1000, sandblasting_eff_haboob4,
                         c=color_variable_haboob4.Q_santri4_bf*1000,
                         cmap='hot_r', marker='s', s=40,
                         edgecolors='dimgrey', label='Haboob 04/09',zorder=2,vmin=0, vmax=135)
        sc = ax4.scatter(Q_avg15min_haboob6.Q_santri4_bf * 1000, sandblasting_eff_haboob6,
                         c=color_variable_haboob6.Q_santri4_bf*1000,
                         cmap='hot_r', marker="^", s=99,
                         edgecolors='dimgrey', label='Haboob 06/09',zorder=2,vmin=0, vmax=135)
    elif color_variable_name=='Mean diameter of saltator (µm)':
        sc = ax4.scatter(Q_avg15min.Q_santri4_bf * 1000, sandblasting_eff, c=color_variable.dmean_Q_santri4, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=1,vmin=115, vmax=295)
        sc = ax4.scatter(Q_avg15min_haboob4.Q_santri4_bf * 1000, sandblasting_eff_haboob4,
                         c=color_variable_haboob4.dmean_Q_santri4,
                         cmap='hot_r', marker='s', s=40,
                         edgecolors='dimgrey', label='Haboob 04/09',zorder=2,vmin=115, vmax=295)
        sc = ax4.scatter(Q_avg15min_haboob6.Q_santri4_bf * 1000, sandblasting_eff_haboob6,
                         c=color_variable_haboob6.dmean_Q_santri4,
                         cmap='hot_r', marker="^", s=99,
                         edgecolors='dimgrey', label='Haboob 06/09',zorder=2,vmin=115, vmax=295)
    legend_elements = [Line2D([0], [0], linestyle='None', marker='s', color='dimgrey', label='Haboob 04/09',
                              markerfacecolor='white', markersize=8),
                       Line2D([0], [0], linestyle='None', marker='^', color='dimgrey', label='Haboob 06/09',
                              markerfacecolor='white', markersize=8)]
    ax4.legend(handles=legend_elements, loc=4, fontsize=15)

    sandblasting_eff4 = copy.deepcopy(sandblasting_eff)
    Q_avg15min4 = copy.deepcopy(Q_avg15min)
    sandblasting_eff4.iloc[Q_avg15min4.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
    Q_avg15min4.iloc[sandblasting_eff4[0].isna().to_numpy().nonzero()[0], :] = np.nan

    # We focus for u*>0.16
    sandblasting_eff4[Q_avg15min4.Q_santri4_bf * 1000 < 20] = np.nan
    Q_avg15min4[Q_avg15min4.Q_santri4_bf * 1000 < 20] = np.nan

    #sandblasting_eff4[u_star_law.u_star_law < 0.16] = np.nan
    #Q_avg15min4[u_star_law.u_star_law < 0.16] = np.nan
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
             'F/Q=(%.2e)Q$^{%.2f}$ for u$_{*}$>0.16m/s, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=ax1.transAxes,
             color='black',
             size=17, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, -0.310
    #'F/Q=(%.2e)Q$^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f'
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
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(0, 135)  # For Q between 0 and 135 and for dmean between 115-295
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Saltation flux (gm⁻¹s⁻¹)', fontsize=17, labelpad=-44)
    elif color_variable_name == 'Mean diameter of saltator (µm)':
        sc = ax1.scatter(u_star_law.u_star_law, dmean_15min.dmean_Q_santri4,
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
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
    fig3.set_size_inches(18, 12)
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
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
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
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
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
    fig3.set_size_inches(18, 12)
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
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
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
    fig3.set_size_inches(18, 12)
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
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
    elif color_variable_name == 'Mean diameter of saltator (µm)':
        sc = ax1.scatter(dmean_15min.dmean_Q_santri4,Q_avg15min.Q_santri4_bf*1000, c=u_star_law.u_star_law,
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
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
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
    fig3.set_size_inches(18, 12)
    fig3.savefig(path_folder + '/' + name6, bbox_inches='tight', dpi=600)

if plot_figfluxes_vs_u_star_morocco == True:
    plt.rc('ytick', labelsize=15)
    plt.rc('xtick', labelsize=15)
    figfluxes_vs_u_star_morocco(u_star_law,'Wind direction 2m (°)', sdir_avg15min,  F_diffusive_nb_aggregate_mor, F_diffusive_mass_aggregate_mor, Q_avg15min_mor, dmean_15min_mor,
               2,True,
               'figfluxes_against_u_star065to19_morocco_by_wind_direction_for_Q_above20.png', 'dmean_against_u_star_morocco_by_wind_direction.png','F_against_Q_morocco_by_wind_direction.png','sandblasting_against_mean_diam_salt_morocco_by_wind_direction.png','Q_against_mean_diam_salt_morocco_by_wind_direction.png','F_against_mean_diam_salt_morocco_by_wind_direction.png',
               path_folder)
    figfluxes_vs_u_star_morocco(u_star_law,'Saltation flux (gm⁻¹s⁻¹)', Q_avg15min_mor,  F_diffusive_nb_aggregate_mor, F_diffusive_mass_aggregate_mor, Q_avg15min_mor, dmean_15min_mor,
               2,True,
               'figfluxes_against_u_star065to19_morocco_by_Q_for_Q_above20.png', 'dmean_against_u_star_morocco_by_Q.png','F_against_Q_morocco_per_u_star.png','sandblasting_against_mean_diam_salt_morocco_by_Q.png','Q_against_mean_diam_salt_morocco.png','F_against_mean_diam_salt_morocco_by_Q.png',
               path_folder)
    figfluxes_vs_u_star_morocco(u_star_law,'Mean diameter of saltator (µm)', dmean_15min_mor,  F_diffusive_nb_aggregate_mor, F_diffusive_mass_aggregate_mor, Q_avg15min_mor, dmean_15min_mor,
               2,True,
               'figfluxes_against_u_star065to19_morocco_by_mean_diam_saltator_for_Q_above20.png', 'dmean_against_u_star_morocco.png','F_against_Q_morocco_by_mean_diam_saltator.png','sandblasting_against_mean_diam_salt_morocco_by_u_star.png','Q_against_mean_diam_salt_morocco_by_u_star.png','F_against_mean_diam_salt_morocco_by_u_star.png',
               path_folder)
    plt.close('all')


def plot_time_series_F_Q(u_star_law,sdir_avg15min,dmean_15min,diameters,F_diffusive_nb,F_diffusive_mass,Q_avg15min, lab_15min,x,yaxis_log,rel_conc,path_folder):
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
    F_diffusive_mass=copy.deepcopy(F_diffusive_mass)
    F_diffusive_nb = copy.deepcopy(F_diffusive_nb)

    # We remove the diffusive_flux values in which total net diffusive flux in mass and number is negative
    F_diffusive_mass.iloc[(np.where(F_diffusive_nb.Cn < 0))[0]] = np.nan
    F_diffusive_nb.iloc[(np.where(F_diffusive_mass.Cn_mass < 0))[0]] = np.nan
    F_diffusive_mass.iloc[(np.where(F_diffusive_mass.Cn_mass < 0))[0]] = np.nan
    F_diffusive_nb.iloc[(np.where(F_diffusive_nb.Cn < 0))[0]] = np.nan

    # We also select only the timesteps in which all the bins above the anthropogenic mode are positive
    # 1:14 means from diam_min=0.65microns to diam_max=27.38microns
    F_diffusive_nb.loc[
        F_diffusive_mass[(F_diffusive_mass.iloc[:, 1:14] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass.loc[
        F_diffusive_nb[(F_diffusive_nb.iloc[:, 1:14] <= 0).any(axis=1)].index] = np.nan
    # we filter the rest of the negative values
    F_diffusive_nb.loc[
        F_diffusive_nb[(F_diffusive_nb.iloc[:, 1:14] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass.loc[
        F_diffusive_mass[(F_diffusive_mass.iloc[:, 1:14] <= 0).any(axis=1)].index] = np.nan

    # We recalculate the total nb and mass of particles removing the first bin in integrated size bin
    # and the last two
    # So cn and cn_mass are the total amount of particles from 0.65microns to 27.38 microns
    F_diffusive_nb.Cn = F_diffusive_nb.iloc[:, 1:14].sum(axis=1, min_count=1)
    F_diffusive_mass.Cn_mass = F_diffusive_mass.iloc[:, 1:14].sum(axis=1, min_count=1)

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
    gs_top = plt.GridSpec(4, 1, hspace=0.07)
    gs_base = plt.GridSpec(4, 1, top=0.87, hspace=0.2)
    fig = plt.figure()
    ax_top = fig.add_subplot(gs_top[0, :])  # Need to create the first one to share...
    other_axes_top = [fig.add_subplot(gs_top[i, :], sharex=ax_top) for i in range(1, 3)]
    top_axes = [ax_top] + other_axes_top

    ax_bo = fig.add_subplot(gs_base[3, :])  # Need to create the first one to share...

    # Hide shared x-tick labels
    for ax in top_axes[:]:
        plt.setp(ax.get_xticklabels(), visible=False)

    ax6=top_axes[0]
    for index_lines in valid_indices:
        ax6.axvline(x=index_lines, color='grey', alpha=0.2)
    #ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir004'], label='Wind dir. 0.4m', color='#8B0000',s=0.5)
    #ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir008'], label='Wind dir. 0.8m', color='#EE6A50',s=0.5)
    ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir02'], label='Wind dir. 2m', color='black',s=2)
    ax6.plot(sdir_avg15min.index, sdir_avg15min['sdir02'], label='Wind dir. 2m', color='black')
    #ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir05'], label='Wind dir. 5m', color='#63B8FF',s=0.5)
    #ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir10'], label='Wind dir. 10m', color='#00008B',s=0.5)
    #ax6.set_ylabel('Wind Dir. (º)', fontsize=18)
    ax6.set_ylim(bottom=0, top = 360)
    ax6.yaxis.set_major_locator(mticker.FixedLocator([0,90,180,270,360]))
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
    ax7.plot(u_star_law.index, u_star_law['u_star_law'], color="black")
    ax7.scatter(u_star_law.index, u_star_law['u_star_law'], s=2, color='black')
    # ax7.set_ylabel('u* (ms⁻¹)', fontsize=18)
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

    ax9=top_axes[2]
    for index_lines in valid_indices:
        ax9.axvline(x=index_lines, color='grey', alpha=0.2)
    ax8 = ax9.twinx()
    ax8.set_ylabel('Mean diam. (µm)', fontsize=25)
    ax8.set_yticks(np.linspace(0, 400, 5))
    ax8.set_ylim(0, 400)
    ax8.yaxis.set_minor_locator(AutoMinorLocator(2))
    lns2 = ax9.plot(Q_avg15min.index, Q_avg15min.Q_santri4_bf * 1000, label='Q Santri4_bf', color='black')
    ax9.scatter(Q_avg15min.index, Q_avg15min.Q_santri4_bf * 1000, s=2, color='black')
    lns1 = ax8.plot(dmean_15min.index, dmean_15min['dmean_Q_santri4'], label='Mean diam.', color='#8B0000')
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
             F_diffusive_nb['Cn'], label=lab_15min, color='black', zorder=1)
    ax1.scatter(F_diffusive_nb.index,
                F_diffusive_nb['Cn'], s=2, color='black')
    ax1.scatter(valid_indices2,F_diffusive_nb.loc[valid_indices2]['Cn'],marker='*',s=30,color='red', zorder=2)
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax1.set_ylabel(' Number conc.(# m⁻³)', fontsize=18)
    # ax1.set_ylabel(' Number conc. 0.20-17.78µm (# m⁻³)',fontsize=18)
    # ax1.set_yscale('log')
    # ax1.set_ylim(bottom=0, top = 1200)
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
    ax_cbar1 = fig.add_axes([p2[0], 0.278, p2[2] - p2[0] , 0.011])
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

    for index, label in enumerate(ax1.xaxis.get_ticklabels()):
        if index % 2 != 0:
            label.set_visible(False)

    fig.text(0.065,0.75,'Wind Dir. (°)', fontsize=25,rotation=90)
    fig.text(0.06, 0.88, '(a)', fontsize=25)
    fig.text(0.065, 0.58, 'u$_{*}$ (ms⁻¹)', fontsize=25, rotation=90)
    fig.text(0.06, 0.69, '(b)', fontsize=25)
    fig.text(0.065, 0.38, 'Q (gm⁻¹s⁻¹)', fontsize=25, rotation=90)
    fig.text(0.06, 0.5, '(c)', fontsize=25)
    fig.text(0.065, 0.17, '$\mathregular{F_n}$ (# m⁻²s⁻¹)', fontsize=25, rotation=90)
    fig.text(0.06, 0.294, '(d)', fontsize=25)

    fig.tight_layout()
    # fig.set_size_inches(21,23)
    fig.set_size_inches(24, 28)
    name = '/fig_time_series_wind_dir_u_star_F_Q.png'
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=150)

if new_plot_time_series==True:
    plot_time_series_F_Q(u_star_law_iceland,sdir_avg15min_iceland,dmean_15min,diameters_aggreg_iceland,F_diffusive_nb_aggregate_iceland,F_diffusive_mass_aggregate_iceland,Q_avg15min, '15min_avg',2,True, False, path_folder)

if tests==True:
    plt.figure()
    plt.rc('ytick', labelsize=17)
    plt.rc('xtick', labelsize=17)
    plt.scatter(u_star_law_iceland.u_star_law,F_diffusive_mass.Cn_mass)
    # Perform left join to align timestamps and propagate NaN values
    aligned_data = pd.merge(F_diffusive_mass, u_star_law_iceland, left_index=True, right_index=True, how='left')

    # Ensure NaN values are propagated
    aligned_data['Cn_mass'] = aligned_data['Cn_mass'].where(~aligned_data['u_star_law'].isna())
    aligned_data['u_star_law'] = aligned_data['u_star_law'].where(~aligned_data['Cn_mass'].isna())

    u_star_law2 = aligned_data.u_star_law.dropna()
    F_diffusive_mass2 = aligned_data.Cn_mass.dropna()
    fit = np.polyfit(np.log(u_star_law2), np.log(F_diffusive_mass2), 1)
    x = np.linspace(u_star_law2.min(), u_star_law2.max(), 1000000)
    plt.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
    x_1 = sm.add_constant(np.log(u_star_law2))
    res1 = sm.OLS(endog=np.log(F_diffusive_mass2), exog=x_1).fit()
    plt.text(0.011, 0.935,
             'F=(%.2e)u$_*^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=plt.gca().transAxes,
             color='black',
             size=17, bbox=dict(facecolor='white', edgecolor='none'),
             weight='bold')  # 0.011, 0.88 'F$_{{d}}$=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.1ms⁻¹'

    plt.grid()
    plt.xlim(0.1,0.8)
    plt.ylim(10**0,3*10**4)
    plt.yscale('log')
    plt.xscale('log')
    plt.xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    plt.ylabel('Diffusive flux (μgm⁻²s⁻¹)', fontsize=17)

    #15min values in which there is F but not Q and we think that santris were running well
    time_stamps_F_not_Q=['2021-08-12 16:45:00+00:00','2021-08-12 17:15:00+00:00','2021-08-12 17:30:00+00:00','2021-08-12 17:45:00+00:00','2021-08-15 18:15:00+00:00','2021-08-15 18:45:00+00:00','2021-08-31 09:45:00+00:00','2021-08-31 10:00:00+00:00','2021-08-31 10:15:00+00:00','2021-08-31 10:30:00+00:00','2021-08-31 10:45:00+00:00','2021-09-03 11:45:00+00:00','2021-09-03 19:30:00+00:00']
    time_stamps_F_not_Q=pd.to_datetime(time_stamps_F_not_Q)
    # Extract unique dates
    grouped_dates = pd.Series(time_stamps_F_not_Q.date).unique()
    # Assign a color to each date
    #colors = plt.cm.viridis(np.linspace(0, 1, len(grouped_dates)))
    colors=['red','magenta','purple','orange']
    # Plot points for each date separately
    for i, date in enumerate(grouped_dates):
        # Filter data for the current date
        mask = (time_stamps_F_not_Q.date == date)
        current_date = time_stamps_F_not_Q[mask]

        # Get corresponding data points
        u_star_data = u_star_law_iceland.loc[current_date].u_star_law
        Cn_data = F_diffusive_mass.loc[current_date].Cn_mass

        # Plot scatter plot for the current date with a unique color
        plt.scatter(u_star_data, Cn_data, color=colors[i], label=str(date))

    plt.legend(title='Date',loc='lower right')


    #Now I do the adjustment considering only the points where there is F and Q at the same time
    #This means that I remove the data from time_stamps_F_not_Q
    u_star_law2.loc[time_stamps_F_not_Q]=np.nan
    F_diffusive_mass2.loc[time_stamps_F_not_Q]=np.nan
    plt.figure()
    plt.scatter(u_star_law2,F_diffusive_mass2,c=Q_avg15min.Q_santri4_bf)
    u_star_law2 = u_star_law2.dropna()
    F_diffusive_mass2 = F_diffusive_mass2.dropna()
    fit = np.polyfit(np.log(u_star_law2), np.log(F_diffusive_mass2), 1)
    x = np.linspace(u_star_law2.min(), u_star_law2.max(), 1000000)
    plt.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
    x_1 = sm.add_constant(np.log(u_star_law2))
    res1 = sm.OLS(endog=np.log(F_diffusive_mass2), exog=x_1).fit()
    plt.text(0.011, 0.935,
             'F=(%.2e)u$_*^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=plt.gca().transAxes,
             color='black',
             size=17, bbox=dict(facecolor='white', edgecolor='none'),
             weight='bold')  # 0.011, 0.88 'F$_{{d}}$=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.1ms⁻¹'

    plt.grid()
    plt.xlim(0.1,0.8)
    plt.ylim(10**0,3*10**4)
    plt.yscale('log')
    plt.xscale('log')
    plt.xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    plt.ylabel('Diffusive flux (μgm⁻²s⁻¹)', fontsize=17)

    u_star_law_iceland.iloc[Q_avg15min.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
    F_diffusive_mass.iloc[u_star_law_iceland.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan

    plt.figure()
    plt.rc('ytick', labelsize=17)
    plt.rc('xtick', labelsize=17)
    scatter=plt.scatter(u_star_law_iceland.u_star_law,F_diffusive_mass.Cn_mass,c=Q_avg15min.Q_santri4_bf)
    # Add colorbar
    cbar = plt.colorbar(scatter)
    cbar.set_label('Q_santri4_bf', fontsize=17)
    plt.grid()
    plt.xlim(0.1,0.8)
    plt.ylim(10**0,3*10**4)
    plt.yscale('log')
    plt.xscale('log')
    plt.xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    plt.ylabel('Diffusive flux (μgm⁻²s⁻¹)', fontsize=17)


    dmean_15min.loc[u_star_law_iceland.iloc[u_star_law_iceland.u_star_law.isna().nonzero()].index] = np.nan
    dmean_15min.loc[F_diffusive_mass.iloc[F_diffusive_mass.Cn_mass.isna().nonzero()].index] = np.nan
    dmean_15min.loc[Q_avg15min.iloc[Q_avg15min.Q_santri4_bf.isna().nonzero()].index] = np.nan

    plt.figure()
    plt.rc('ytick', labelsize=17)
    plt.rc('xtick', labelsize=17)
    scatter=plt.scatter(u_star_law_iceland.u_star_law,F_diffusive_mass.Cn_mass,c=dmean_15min.dmean_Q_santri4,cmap='hot_r', edgecolor='black')
    # Add colorbar
    cbar = plt.colorbar(scatter)
    cbar.set_label('dmean Q_santri4_bf (μm)', fontsize=17)
    plt.grid()
    plt.xlim(0.1,0.8)
    plt.ylim(10**0,3*10**4)
    plt.yscale('log')
    plt.xscale('log')
    plt.gca().xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    plt.gca().xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    plt.gca().set_axisbelow(True)
    plt.xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    plt.ylabel('Diffusive flux (μgm⁻²s⁻¹)', fontsize=17)
    plt.gca().yaxis.grid(which='major', color='black', linestyle='dashed')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='dashed')
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    scatter.set_clim(115,295) #For Q between 0 and 135 and for dmean between 115-295

    #We plot the adjustment for Q<20
    plt.figure()
    scatter=plt.scatter(u_star_law_iceland[(Q_avg15min.Q_santri4_bf)*1000<20].u_star_law,F_diffusive_mass[(Q_avg15min.Q_santri4_bf)*1000<20].Cn_mass,c=dmean_15min[(Q_avg15min.Q_santri4_bf)*1000<20].dmean_Q_santri4,cmap='hot_r', edgecolor='black')
    u_star_law3 = aligned_data[(Q_avg15min.Q_santri4_bf)*1000<20].u_star_law.dropna()
    F_diffusive_mass3 = aligned_data[(Q_avg15min.Q_santri4_bf)*1000<20].Cn_mass.dropna()
    fit = np.polyfit(np.log(u_star_law3), np.log(F_diffusive_mass3), 1)
    x = np.linspace(u_star_law3.min(), u_star_law3.max(), 1000000)
    plt.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
    x_1 = sm.add_constant(np.log(u_star_law3))
    res1 = sm.OLS(endog=np.log(F_diffusive_mass3), exog=x_1).fit()
    plt.text(0.011, 0.935,
             'F=(%.2e)u$_*^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=plt.gca().transAxes,
             color='black',
             size=17, bbox=dict(facecolor='white', edgecolor='none'),
             weight='bold')  # 0.011, 0.88 'F$_{{d}}$=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.1ms⁻¹'
    # Add colorbar
    cbar = plt.colorbar(scatter)
    cbar.set_label('dmean Q_santri4_bf (μm)', fontsize=17)
    plt.grid()
    plt.xlim(0.1,0.8)
    plt.ylim(10**0,3*10**4)
    plt.yscale('log')
    plt.xscale('log')
    plt.gca().xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    plt.gca().xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    plt.gca().set_axisbelow(True)
    plt.xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    plt.ylabel('Diffusive flux (μgm⁻²s⁻¹)', fontsize=17)
    plt.gca().yaxis.grid(which='major', color='black', linestyle='dashed')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='dashed')
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    scatter.set_clim(115,295) #For Q between 0 and 135 and for dmean between 115-295

    #We plot the adjustment for points in which there was F but not Q
    plt.figure()
    scatter=plt.scatter(u_star_law_iceland.loc[time_stamps_F_not_Q].u_star_law,F_diffusive_mass.loc[time_stamps_F_not_Q].Cn_mass, edgecolor='black')
    fit = np.polyfit(np.log(u_star_law_iceland.loc[time_stamps_F_not_Q].u_star_law), np.log(F_diffusive_mass.loc[time_stamps_F_not_Q].Cn_mass), 1)
    x = np.linspace(u_star_law_iceland.loc[time_stamps_F_not_Q].u_star_law.min(), u_star_law_iceland.loc[time_stamps_F_not_Q].u_star_law.max(), 1000000)
    plt.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
    x_1 = sm.add_constant(np.log(u_star_law_iceland.loc[time_stamps_F_not_Q].u_star_law))
    res1 = sm.OLS(endog=np.log(F_diffusive_mass.loc[time_stamps_F_not_Q].Cn_mass), exog=x_1).fit()
    plt.text(0.011, 0.935,
             'F=(%.2e)u$_*^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=plt.gca().transAxes,
             color='black',
             size=17, bbox=dict(facecolor='white', edgecolor='none'),
             weight='bold')  # 0.011, 0.88 'F$_{{d}}$=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.1ms⁻¹'
    plt.grid()
    plt.xlim(0.1,0.8)
    plt.ylim(10**0,3*10**4)
    plt.yscale('log')
    plt.xscale('log')
    plt.gca().xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    plt.gca().xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    plt.gca().set_axisbelow(True)
    plt.xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    plt.ylabel('Diffusive flux (μgm⁻²s⁻¹)', fontsize=17)
    plt.gca().yaxis.grid(which='major', color='black', linestyle='dashed')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='dashed')
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')

    # Convert to DataFrame
    df_time_stamps_F_not_Q = pd.DataFrame({'timestamp': time_stamps_F_not_Q})

    # Get unique days
    unique_days = df_time_stamps_F_not_Q['timestamp'].dt.date.unique()

    # Define unique colors for each day
    colors = plt.cm.tab10.colors[:len(unique_days)]  # Use tab10 colormap for a set of distinct colors

    # Create a dictionary mapping each day to a color
    day_to_color = {day: color for day, color in zip(unique_days, colors)}

    # Plotting
    plt.figure()
    for timestamp in time_stamps_F_not_Q:
        day = timestamp.date()
        color = day_to_color[day]
        flux = F_diffusive_nb.loc[timestamp].iloc[0]/dlogd_iceland_integ[0]
        diam = diameters_aggreg_iceland.diam_mean.iloc[0]
        diam2 = diameters_aggreg_iceland.diam_mean.iloc[-1]
        flux2 = F_diffusive_nb.loc[timestamp].iloc[-2]/dlogd_iceland_integ[-1]
        if pd.isnull(flux) or flux == 0 or flux<0:
            flux = F_diffusive_nb.loc[timestamp].iloc[1]/dlogd_iceland_integ[1]
            diam=diameters_aggreg_iceland.diam_mean.iloc[1]
        if pd.isnull(flux2) or flux2 == 0 or flux2 < 0:
            flux2 = F_diffusive_nb.loc[timestamp].iloc[-4]/dlogd_iceland_integ[-3]
            diam2 = diameters_aggreg_iceland.diam_mean.iloc[-3]
        plt.plot(diameters_aggreg_iceland.diam_mean, F_diffusive_nb.loc[timestamp][0:-1]/dlogd_iceland_integ, color=color, alpha=0.6)  # Adjust alpha if needed
        plt.text(diam, flux, str(timestamp.strftime('%H:%M')+'h'), fontsize=14, color=color)
        # Add text for u_star_law_iceland.u_star_law
        plt.text(diam2, flux2, 'u*='+f"{u_star_law_iceland.u_star_law.loc[timestamp]:.2f}", fontsize=14, color=color, ha='left', va='center')

    # Log scale for both axes
    plt.yscale('log')
    plt.xscale('log')

    # Labels and grids
    plt.ylabel('d$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)', fontsize=25)
    plt.xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=25)
    plt.gca().yaxis.grid(which='major', color='black', linestyle='dashed')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='dashed')
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')

    # Create legend entries
    legend_entries = []
    for day, color in day_to_color.items():
        legend_entries.append(plt.Line2D([0], [0], color=color, lw=2, label=day))

    # Legend
    plt.legend(handles=legend_entries, title='Dates', fontsize=18)



    # Plotting
    # Define mapping from interval values to colors
    interval_to_color = {
        '(0.0, 0.15]': 'grey',
        '(0.15, 0.2]': 'indigo',
        '(0.2, 0.25]': 'blue',
        '(0.25, 0.3]': 'cyan',
        '(0.3, 0.4]': 'lightseagreen',
        '(0.4, 0.5]': 'gold',
        '(0.5, 0.6]': 'darkorange',
        '(0.6, 0.7]': 'red',
        '(0.7, 0.8]': 'brown',
        'nan': 'grey'  # Handle NaN values
    }
    # Create custom legend handles
    legend_handles = []
    for interval, color in interval_to_color.items():
        legend_handles.append(Line2D([0], [0], color=color, lw=2, label=interval))

    plt.figure()
    for i, timestamp in enumerate(F_diffusive_nb.index):
        interval = u_star_la.loc[timestamp].intervals
        color = interval_to_color.get(interval, 'grey')  # Assign grey color for NaN values
        plt.plot(diameters_aggreg_iceland.diam_mean, F_diffusive_nb.loc[timestamp][0:-1] / dlogd_iceland_integ, color=color, alpha=0.6)

    # Log scale for both axes
    plt.yscale('log')
    plt.xscale('log')
    plt.ylim(10**-4,3*10**4) #plt.ylim(10**1,8*10**7)
    # Labels and grids
    plt.ylabel('d$\mathregular{F_m}$/dln$\mathregular{D_i}$ (μg m⁻²s⁻¹)', fontsize=25)
    plt.xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=25)
    plt.gca().yaxis.grid(which='major', color='black', linestyle='dashed')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='dashed')
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    # Add custom legend
    plt.legend(handles=legend_handles, title='Intervals', fontsize=12)

    u_star_la=copy.deepcopy(u_star_law_iceland)
    u_star_la['intervals'] = pd.cut(u_star_la.u_star_law,
                                    bins=[0,0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]).astype(str)
    plt.figure()
    for i, timestamp in enumerate(F_diffusive_nb.index):
        if u_star_la.loc[timestamp].intervals=='(0.7, 0.8]':
            plt.plot(diameters_aggreg_iceland.diam_mean, F_diffusive_nb.loc[timestamp][0:-1] / dlogd_iceland_integ, color='brown', alpha=0.6)
    # Log scale for both axes
    plt.yscale('log')
    plt.xscale('log')
    plt.ylim(10**1,8*10**7)
    plt.title('u*=(0.7, 0.8] m/s')
    # Labels and grids
    plt.ylabel('d$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)', fontsize=25)
    plt.xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=25)
    plt.gca().yaxis.grid(which='major', color='black', linestyle='dashed')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='dashed')
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')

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
    # up tp 14 means the last bin is 20.54-27.38 microns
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


def mean_diff_flux_iceland_saltation_direct_entrain(dlogd, sdir_avg15min, Q_avg15min,F_diffusive_n, F_diffusive_mas, lower_limit_PSD_bin,upper_limit_PSD_bin,upper_limit_PSD,
                   u_star_law):
    #This function allows to calculate the mean PSD of diffusive flux when there is simultaneously F and Q
    # for different intervals of friction velocity
    # AND for two different wind direction sectors

    #We also calculate the mean PSD of diffusive flux when there is only F
    #for different intervals of friction velocity

    # also, for normalization we normalize first each PSD and then we calculate the mean
    #15min values in which there is F but not Q and we think that santris were running well
    time_stamps_F_not_Q=['2021-08-12 16:45:00+00:00','2021-08-12 17:15:00+00:00','2021-08-12 17:30:00+00:00','2021-08-12 17:45:00+00:00','2021-08-15 18:15:00+00:00','2021-08-15 18:45:00+00:00','2021-08-31 09:45:00+00:00','2021-08-31 10:00:00+00:00','2021-08-31 10:15:00+00:00','2021-08-31 10:30:00+00:00','2021-08-31 10:45:00+00:00','2021-09-03 11:45:00+00:00','2021-09-03 19:30:00+00:00']
    time_stamps_F_not_Q=pd.to_datetime(time_stamps_F_not_Q)

    u_star_la = copy.deepcopy(u_star_law)
    u_star_la_only_F = copy.deepcopy(u_star_law)

    # We create 4 intervals of friction velocity for periods with F and Q
    u_star_la['intervals'] = pd.cut(u_star_la.u_star_law,
                                        bins=[0,0.3,0.4,0.5,0.8]).astype(str)

    index_0_03 = u_star_la.iloc[np.where(u_star_la.intervals == '(0.0, 0.3]')[0], 0].index
    index_03_04 = u_star_la.iloc[np.where(u_star_la.intervals == '(0.3, 0.4]')[0], 0].index
    index_04_05 = u_star_la.iloc[np.where(u_star_la.intervals == '(0.4, 0.5]')[0], 0].index
    index_05_08 = u_star_la.iloc[np.where(u_star_la.intervals == '(0.5, 0.8]')[0], 0].index
    # We join in a list of list all the timesteps
    indexes_timestamps = []
    indexes_timestamps.append([index_0_03])
    indexes_timestamps.append([index_03_04])
    indexes_timestamps.append([index_04_05])
    indexes_timestamps.append([index_05_08])

    # We create 3 intervals of friction velocity for periods with only F
    u_star_la_only_F['intervals'] = pd.cut(u_star_la_only_F.u_star_law,
                                        bins=[0,0.19,0.45,0.8]).astype(str)

    index_0_019 = u_star_la_only_F.iloc[np.where(u_star_la_only_F.intervals == '(0.0, 0.19]')[0], 0].index
    index_019_045 = u_star_la_only_F.iloc[np.where(u_star_la_only_F.intervals == '(0.19, 0.45]')[0], 0].index
    index_045_08 = u_star_la_only_F.iloc[np.where(u_star_la_only_F.intervals == '(0.45, 0.8]')[0], 0].index
    # We join in a list of list all the timesteps
    indexes_timestamps_only_F = []
    indexes_timestamps_only_F.append([index_0_019])
    indexes_timestamps_only_F.append([index_019_045])
    indexes_timestamps_only_F.append([index_045_08])

    F_diffusive_nb = copy.deepcopy(F_diffusive_n)
    F_diffusive_mass = copy.deepcopy(F_diffusive_mas)
    Q_avg15min=copy.deepcopy(Q_avg15min)

    # Diffusive flux per wind direction
    # We remove the diffusive_flux values in which total net diffusive flux in mass and number is negative
    F_diffusive_mass.iloc[(np.where(F_diffusive_nb.Cn < 0))[0]] = np.nan
    F_diffusive_nb.iloc[(np.where(F_diffusive_mass.Cn_mass < 0))[0]] = np.nan
    F_diffusive_mass.iloc[(np.where(F_diffusive_mass.Cn_mass < 0))[0]] = np.nan
    F_diffusive_nb.iloc[(np.where(F_diffusive_nb.Cn < 0))[0]] = np.nan
    # We want to keep only the PSD which contains positive values in the whole PSD starting from 0.65 microns
    # from bin 2: 0.86-1.15 until bin 13: 20.53-27.38 .iloc[:,2:14]
    # from bin 0: 0.487-0.64940 until bin 15: 36.5174-42.16970 .iloc[:,0:16]
    # from bin 1: 0.65-0.87 until bin 13: 20.53-27.38 .iloc[:,1:14]
    # up tp 14 means the last bin is 20.54-27.38 microns
    F_diffusive_nb.loc[
        F_diffusive_mass[(F_diffusive_mass.iloc[:,1:14] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass.loc[
        F_diffusive_nb[(F_diffusive_nb.iloc[:,1:14] <= 0).any(axis=1)].index] = np.nan
    # we filter the rest of the negative values
    F_diffusive_nb.loc[
        F_diffusive_nb[(F_diffusive_nb.iloc[:,1:14] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass.loc[
        F_diffusive_mass[(F_diffusive_mass.iloc[:,1:14] <= 0).any(axis=1)].index] = np.nan

    #We isolate the PSDs when there was only F and no Q
    F_diffusive_nb_only_F=F_diffusive_nb.loc[time_stamps_F_not_Q]
    F_diffusive_mass_only_F = F_diffusive_mass.loc[time_stamps_F_not_Q]

    #Also we want to keep only the values in which there is F and Q at the same time
    # We remove the diffusive_flux values in which saltation flux is nan
    # Be careful because sometimes we do not have a value of Q but we have a value of the diameter of the saltator
    # This is because Martina considered fluxes only if fit had r^2 > 0.5
    F_diffusive_mass.iloc[Q_avg15min.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
    Q_avg15min.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan

    # we classify the PSDs per value of Q
    # I have reutilized part of the code
    #here wd means by Q
    limits_sectors = [(Q_avg15min.Q_santri4_bf*1000 <20),(Q_avg15min.Q_santri4_bf*1000 >=20)]
    F_diffusive_nb_wd, F_diffusive_nb_wd_dlogd, F_diffusive_nb_wd_dlogd_norm, F_diffusive_mass_wd, F_diffusive_mass_wd_dlogd, F_diffusive_mass_wd_dlogd_norm = psd_classified_per_wd(
        F_diffusive_nb, F_diffusive_mass, sdir_avg15min, limits_sectors, dlogd, '', '', only_normalization=True,
        last_col=True, lower_limit_PSD=False, upper_limit_PSD=False)

    ######## F_diffusive per Q and per u_star ###########
    # First we separate data according to Q and u_star
    # whole campaign
    F_diffusive_nb_wd_u_star, F_diffusive_mass_wd_u_star = psd_per_wind_direction_per_u_star_or_zeta(F_diffusive_nb_wd,
                                                                                                     F_diffusive_mass_wd,
                                                                                                     indexes_timestamps,
                                                                                                     limits_sectors)

    F_diffusive_nb_only_F_u_star, F_diffusive_mass_only_F_u_star = psd_classified_per_interval_ustar(F_diffusive_nb_only_F,F_diffusive_mass_only_F,indexes_timestamps_only_F)

    # We first normalize each PSD per timestamp and then we do the mean and calculate the mean normalized PSD
    # whole campaign
    F_diffusive_nb_wd_u_star_avg_dlogd, F_diffusive_nb_wd_u_star_avg_dlogd_norm, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_nb_wd_u_star_avg_dlogd, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd = psd_wd_u_star_or_zeta_avg(
        F_diffusive_nb_wd_u_star, dlogd, lower_limit_PSD_bin, upper_limit_PSD_bin, limits_sectors, indexes_timestamps,
        upper_limit_PSD=upper_limit_PSD)
    F_diffusive_mass_wd_u_star_avg_dlogd, F_diffusive_mass_wd_u_star_avg_dlogd_norm, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_mass_wd_u_star_avg_dlogd, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd = psd_wd_u_star_or_zeta_avg(
        F_diffusive_mass_wd_u_star, dlogd, lower_limit_PSD_bin, upper_limit_PSD_bin, limits_sectors, indexes_timestamps,
        upper_limit_PSD=upper_limit_PSD)

    F_diffusive_nb_u_star_avg_dlogd, F_diffusive_nb_u_star_avg_dlogd_norm, F_diffusive_nb_u_star_avg_dlogd_norm_lim, se_F_diffusive_nb_u_star_avg_dlogd, se_F_diffusive_nb_u_star_avg_dlogd_norm, se_F_diffusive_nb_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_nb_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
        F_diffusive_nb_only_F_u_star, dlogd, lower_limit_PSD_bin, upper_limit_PSD_bin, indexes_timestamps_only_F,upper_limit_PSD=upper_limit_PSD)

    F_diffusive_mass_u_star_avg_dlogd, F_diffusive_mass_u_star_avg_dlogd_norm, F_diffusive_mass_u_star_avg_dlogd_norm_lim, se_F_diffusive_mass_u_star_avg_dlogd, se_F_diffusive_mass_u_star_avg_dlogd_norm, se_F_diffusive_mass_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_mass_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
        F_diffusive_mass_only_F_u_star, dlogd, lower_limit_PSD_bin, upper_limit_PSD_bin, indexes_timestamps_only_F,upper_limit_PSD=upper_limit_PSD)


    return u_star_la,F_diffusive_nb_wd_u_star, F_diffusive_mass_wd_u_star, F_diffusive_nb_wd_u_star_avg_dlogd, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_nb_wd_u_star_avg_dlogd, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim,nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd, F_diffusive_mass_wd_u_star_avg_dlogd, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_mass_wd_u_star_avg_dlogd, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd,F_diffusive_nb_u_star_avg_dlogd, F_diffusive_nb_u_star_avg_dlogd_norm, F_diffusive_nb_u_star_avg_dlogd_norm_lim, se_F_diffusive_nb_u_star_avg_dlogd, se_F_diffusive_nb_u_star_avg_dlogd_norm, se_F_diffusive_nb_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_nb_u_star_avg_dlogd,F_diffusive_mass_u_star_avg_dlogd, F_diffusive_mass_u_star_avg_dlogd_norm, F_diffusive_mass_u_star_avg_dlogd_norm_lim, se_F_diffusive_mass_u_star_avg_dlogd, se_F_diffusive_mass_u_star_avg_dlogd_norm, se_F_diffusive_mass_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_mass_u_star_avg_dlogd


#I calculate the mean PSDs per Q interval (above or below 20g/(ms) and per friction velocity
u_star_la_ice,F_diffusive_nb_Q_u_star_iceland, F_diffusive_mass_Q_u_star_iceland, F_diffusive_nb_Q_u_star_avg_dlogd_iceland, F_diffusive_nb_Q_u_star_avg_dlogd_norm_lim_iceland, se_F_diffusive_nb_Q_u_star_avg_dlogd_iceland, se_F_diffusive_nb_Q_u_star_avg_dlogd_norm_lim_iceland, nb_samples_F_diffusive_nb_Q_u_star_avg_dlogd_iceland, F_diffusive_mass_Q_u_star_avg_dlogd_iceland, F_diffusive_mass_Q_u_star_avg_dlogd_norm_lim_iceland, se_F_diffusive_mass_Q_u_star_avg_dlogd_iceland, se_F_diffusive_mass_Q_u_star_avg_dlogd_norm_lim_iceland, nb_samples_F_diffusive_mass_Q_u_star_avg_dlogd_iceland, F_diffusive_nb_only_F_u_star_avg_dlogd, F_diffusive_nb_only_F_u_star_avg_dlogd_norm, F_diffusive_nb_only_F_u_star_avg_dlogd_norm_lim, se_F_diffusive_nb_only_F_u_star_avg_dlogd, se_F_diffusive_nb_only_F_u_star_avg_dlogd_norm, se_F_diffusive_nb_only_F_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_nb_only_F_u_star_avg_dlogd, F_diffusive_mass_only_F_u_star_avg_dlogd, F_diffusive_mass_only_F_u_star_avg_dlogd_norm, F_diffusive_mass_only_F_u_star_avg_dlogd_norm_lim, se_F_diffusive_mass_only_F_u_star_avg_dlogd, se_F_diffusive_mass_only_F_u_star_avg_dlogd_norm, se_F_diffusive_mass_only_F_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_mass_only_F_u_star_avg_dlogd = mean_diff_flux_iceland_saltation_direct_entrain(
    dlogd_iceland_integ,sdir_avg15min_iceland,Q_avg15min, F_diffusive_nb_aggregate_iceland, F_diffusive_mass_aggregate_iceland, lower_limit_PSD_bin=1,upper_limit_PSD_bin=12,upper_limit_PSD=True, u_star_law=u_star_law_iceland)

plt.rc('ytick', labelsize=20)
plt.rc('xtick', labelsize=20)


def plot_mean_PSD_per_interval_u_star_direct_entrain_saltation(psd_dataframe_lower_wd_u_star_avg_dlog,
                                                                        psd_dataframe_lower_wd_u_star_avg_dlog_4,
                                                                        psd_dataframe_lower_wd_u_star_avg_dlog_mass,
                                                                        psd_dataframe_lower_wd_u_star_avg_dlog_4_mass,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlog,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlog_4,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlog_mass,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlog_4_mass,
                                                                        psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
                                                                        psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4,
                                                                        psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass,
                                                                        psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass,
                                                                        nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd,
                                                                        nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4,
                                                                        nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_mass,
                                                                        nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4_mass,
                                                                        diameters,
                                                                        path_folder, name):
    # title can be 'Upper fidas', 'Lower fidas' or 'Diffusive flux'
    # type_mean_diam=='mean' or type_mean_diam=='log_mean'
    # If we choose mean this means we use the intermediate value between the two ends of each size interval
    # if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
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

    psd_dataframe_lower_wd_u_star_avg_dlogd_4 = copy.deepcopy(psd_dataframe_lower_wd_u_star_avg_dlog_4)
    se_psd_dataframe_lower_wd_u_star_avg_dlogd_4 = copy.deepcopy(se_psd_dataframe_lower_wd_u_star_avg_dlog_4)
    psd_dataframe_lower_wd_u_star_avg_dlogd_4_mass = copy.deepcopy(psd_dataframe_lower_wd_u_star_avg_dlog_4_mass)
    se_psd_dataframe_lower_wd_u_star_avg_dlogd_4_mass = copy.deepcopy(se_psd_dataframe_lower_wd_u_star_avg_dlog_4_mass)

    # if lab_var_top == 'dN/dlogd (# m⁻²s⁻¹)' or lab_var_top == 'dM/dlogd (μgm⁻²s⁻¹)':
    for s in range(len(psd_dataframe_lower_wd_u_star_avg_dlogd_4)):

        psd_dataframe_lower_wd_u_star_avg_dlogd_4[s].iloc[:, 0:1] = np.nan
        se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[s].iloc[:, 0:1] = np.nan
        psd_dataframe_lower_wd_u_star_avg_dlogd_4[s].iloc[:, 14:] = np.nan
        se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[s].iloc[:, 14:] = np.nan
        psd_dataframe_lower_wd_u_star_avg_dlogd_4_mass[s].iloc[:, 0:1] = np.nan
        se_psd_dataframe_lower_wd_u_star_avg_dlogd_4_mass[s].iloc[:, 0:1] = np.nan
        psd_dataframe_lower_wd_u_star_avg_dlogd_4_mass[s].iloc[:, 14:] = np.nan
        se_psd_dataframe_lower_wd_u_star_avg_dlogd_4_mass[s].iloc[:, 14:] = np.nan

    psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[:, 0:1] = np.nan
    se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[:, 0:1] = np.nan
    psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[:, 14:] = np.nan
    se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[:, 14:] = np.nan

    psd_dataframe_lower_wd_u_star_avg_dlogd_mass.iloc[:, 0:1] = np.nan
    se_psd_dataframe_lower_wd_u_star_avg_dlogd_mass.iloc[:, 0:1] = np.nan
    psd_dataframe_lower_wd_u_star_avg_dlogd_mass.iloc[:, 14:] = np.nan
    se_psd_dataframe_lower_wd_u_star_avg_dlogd_mass.iloc[:, 14:] = np.nan

    labels_u_star_intervals_with_Q = ['(0, 0.3]', '(0.3, 0.4]', '(0.4, 0.5]', '(0.5, 0.8]']
    labels_u_star_intervals_without_Q = ['(0, 0.19]', '(0.19, 0.45]', '(0.45, 0.8]']

    colors_lab = ['cyan', 'lightseagreen', 'gold', 'darkorange']

    y_top0_nb = 0.453
    # y_bottom0 = 0.30
    y_bottom0_nb = 0.322
    x_left0_nb = 0.329
    x_right0_nb = 0.461
    x_left1_nb = 0.767
    x_right1_nb = 0.899
    ymax_top_nb = 2 * 10 ** 7
    ymin_top_nb = 1 * 10 ** 1

    y_top0_mass = 0.45
    y_bottom0_mass = 0.24
    x_left0_mass = 0.18
    x_right0_mass = 0.340
    x_left1_mass = 0.619
    x_right1_mass = 0.769
    ymin_top_mass = 8 * 10 ** (-7)
    ymax_top_mass = 8 * 10 ** (3)

    ymin_bottom_nb_norm = 1 * 10 ** (-5)
    ymax_bottom_nb_norm = 0.9
    ymin_bottom_mass_norm = 1 * 10 ** (-5)
    ymax_bottom_mass_norm = 1.7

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

    gs_extra1 = plt.GridSpec(1, 1, top=y_top0_nb, bottom=y_bottom0_nb, left=x_left0_nb, right=x_right0_nb)
    gs_extra2 = plt.GridSpec(1, 1, top=y_top0_mass, bottom=y_bottom0_mass, left=x_left1_mass, right=x_right1_mass)

    extra_axes = []
    extra1 = fig.add_subplot(gs_extra1[0, 0])
    extra2 = fig.add_subplot(gs_extra2[0, 0])

    extra_axes = [extra1, extra2]

    # Top subplots
    ax1 = all_axes[0]  # left panel PSD in number
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd.shape[0]):
        ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :],
                 markersize=17, color=colors_lab[j], label='data',linestyle='dotted',lw=2,markeredgecolor='black',zorder=3)
        ax1.scatter(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :],marker='s',s=1,
                 color=colors_lab[j], edgecolors='black',
                 zorder=3)
       #ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :],
       #                  psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :] +
       #                  se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :], alpha=0.3,
       #                  facecolor=colors_lab[j])
       #ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :],
       #                  psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :] -
       #                  se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :],
       #                  where=((psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :] -
       #                          se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :]) > 0), alpha=0.3,
       #                  facecolor=colors_lab[j])
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].shape[0]):
        if j == 3:
            continue
        else:
            ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[j, :], linestyle='dashed', color=colors_lab[j], label='data',lw=4,zorder=1)
            #ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[j, :],
            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[j, :] +
            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[j, :], alpha=0.3,
            #                 facecolor=colos[j])
            #ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[j, :],
            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[j, :] -
            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[j, :],
            #                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[j, :] -
            #                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[j, :]) > 0), alpha=0.3,
            #                 facecolor=colos[j])
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].shape[0]):
        if j == 0:
            continue
        else:
            ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].iloc[j, :], linestyle='solid', color=colors_lab[j], label='data',lw=3,zorder=2)
            #ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].iloc[j, :],
            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].iloc[j, :] +
            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].iloc[j, :], alpha=0.3,
            #                 facecolor=colos[j])
            #ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].iloc[j, :],
            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].iloc[j, :] -
            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].iloc[j, :],
            #                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].iloc[j, :] -
            #                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].iloc[j, :]) > 0), alpha=0.3,
            #                 facecolor=colos[j])
    handles, labels = ax1.get_legend_handles_labels()
    labs_int = []
    for s, ind in enumerate(labels_u_star_intervals_without_Q):
        labs_int.append(labels_u_star_intervals_without_Q[s] + ',' + str(
            nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[s, 0]))
    for s, ind in enumerate(labels_u_star_intervals_with_Q[:-1]):
        labs_int.append(labels_u_star_intervals_with_Q[s] + ',' + str(
            nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[s, 0]))
    for s, ind in enumerate(labels_u_star_intervals_with_Q[1:]):
        labs_int.append(labels_u_star_intervals_with_Q[1:][s] + ',' + str(
            nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4[1][1:].iloc[s, 0]))

    labs_int_reg = labs_int
    loc_legend1 = 'lower left'
    loc_legend2 = 3
    box1 = (0.0008, 0.0008)
    box2 = (0.02, 0.02)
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
    ax1.set_ylim(ymin_top_nb, ymax_top_nb)
    ax1.set_ylabel('d$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)', fontsize=25)


    ax2 = all_axes[1]  # right panel PSD in mass
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_mass.shape[0]):
        ax2.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_mass.iloc[j, :],
                 markersize=17, color=colors_lab[j], label='data',linestyle='dotted',lw=2,markeredgecolor='black',zorder=3)
        ax2.scatter(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_mass.iloc[j, :],
                    marker='s', s=1,
                    color=colors_lab[j], edgecolors='black',
                    zorder=3)
       #ax2.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :],
       #                  psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :] +
       #                  se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :], alpha=0.3,
       #                  facecolor=colors_lab[j])
       #ax2.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :],
       #                  psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :] -
       #                  se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :],
       #                  where=((psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :] -
       #                          se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :]) > 0), alpha=0.3,
       #                  facecolor=colors_lab[j])
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_4_mass[0].shape[0]):
        if j == 3:
            continue
        else:
            ax2.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4_mass[0].iloc[j, :], linestyle='dashed', color=colors_lab[j], label='data',lw=4,zorder=1)
            #ax2.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[j, :],
            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[j, :] +
            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[j, :], alpha=0.3,
            #                 facecolor=colos[j])
            #ax2.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[j, :],
            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[j, :] -
            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[j, :],
            #                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[j, :] -
            #                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[j, :]) > 0), alpha=0.3,
            #                 facecolor=colos[j])
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_4_mass[1].shape[0]):
        if j == 0:
            continue
        else:
            ax2.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4_mass[1].iloc[j, :], linestyle='solid', color=colors_lab[j], label='data',lw=3,zorder=2)
            #ax2.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].iloc[j, :],
            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].iloc[j, :] +
            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].iloc[j, :], alpha=0.3,
            #                 facecolor=colos[j])
            #ax2.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].iloc[j, :],
            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].iloc[j, :] -
            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].iloc[j, :],
            #                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].iloc[j, :] -
            #                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].iloc[j, :]) > 0), alpha=0.3,
            #                 facecolor=colos[j])
    handles2, labels2 = ax2.get_legend_handles_labels()
    labs_int = []
    for s, ind in enumerate(labels_u_star_intervals_without_Q):
        labs_int.append(labels_u_star_intervals_without_Q[s] + ',' + str(
            nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[s, 0]))
    for s, ind in enumerate(labels_u_star_intervals_with_Q[:-1]):
        labs_int.append(labels_u_star_intervals_with_Q[s] + ',' + str(
            nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[s, 0]))
    for s, ind in enumerate(labels_u_star_intervals_with_Q[1:]):
        labs_int.append(labels_u_star_intervals_with_Q[1:][s] + ',' + str(
            nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4[1][1:].iloc[s, 0]))

    labs_int_reg = labs_int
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
    ax2.set_ylim(ymin_top_mass, ymax_top_mass)
    ax2.set_ylabel('d$\mathregular{F_m}$/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)', fontsize=25)

   # Bottom subplots
    ax3 = all_axes[2]  # left panel PSD in number
    ax5 = extra_axes[0]
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.shape[0]):
        ax3.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
                 markersize=17, color=colors_lab[j], label='data', linestyle='dotted', lw=2,markeredgecolor='black',zorder=3)
        ax3.scatter(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],marker='s',s=1,
                 color=colors_lab[j], edgecolors='black',
                 zorder=3)
        ax5.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
                 markersize=17, color=colors_lab[j], label='data', linestyle='dotted', lw=2,markeredgecolor='black',zorder=3)
        ax5.scatter(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],marker='s',s=1,
                 color=colors_lab[j], edgecolors='black',
                 zorder=3)
    # ax3.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
    #                  psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :] +
    #                  se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :], alpha=0.3,
    #                  facecolor=colors_lab[j])
    # ax3.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
    #                  psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :] -
    #                  se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
    #                  where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :] -
    #                          se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :]) > 0), alpha=0.3,
    #                  facecolor=colors_lab[j])
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[0].shape[0]):
        if j == 3:
            continue
        else:
            ax3.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[0].iloc[j, :], linestyle='dashed', color=colors_lab[j], label='data', lw=4,zorder=1)
            ax5.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[0].iloc[j, :],linestyle='dashed', color=colors_lab[j], label='data', lw=4,zorder=1)
            # ax3.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[0].iloc[j, :],
            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[0].iloc[j, :] +
            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[0].iloc[j, :], alpha=0.3,
            #                 facecolor=colos[j])
            # ax3.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[0].iloc[j, :],
            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[0].iloc[j, :] -
            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[0].iloc[j, :],
            #                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[0].iloc[j, :] -
            #                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[0].iloc[j, :]) > 0), alpha=0.3,
            #                 facecolor=colos[j])
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[1].shape[0]):
        if j == 0:
            continue
        else:
            ax3.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[1].iloc[j, :], linestyle='solid', color=colors_lab[j], label='data', lw=4,zorder=2)
            ax5.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[1].iloc[j, :],linestyle='solid',color=colors_lab[j], label='data', lw=4,zorder=2)
            # ax3.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[1].iloc[j, :],
            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[1].iloc[j, :] +
            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[1].iloc[j, :], alpha=0.3,
            #                 facecolor=colos[j])
            # ax3.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[1].iloc[j, :],
            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[1].iloc[j, :] -
            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[1].iloc[j, :],
            #                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[1].iloc[j, :] -
            #                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[1].iloc[j, :]) > 0), alpha=0.3,
            #                 facecolor=colos[j])
    ax3.axvline(x=diameters.diam_mean[1], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
    ax3.axvline(x=diameters.diam_mean[11], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
    ax3.set_ylim(ymin_bottom_nb_norm, ymax_bottom_nb_norm)
    ax5.set_ylim(ymin_bottom_nb_norm, ymax_bottom_nb_norm)
    ax3.set_ylabel('Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$', fontsize=25)

    ax4 = all_axes[3]  # right panel PSD in mass
    ax6 = extra_axes[1] #extra subplot
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.shape[0]):
        ax4.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :],
                 markersize=17, color=colors_lab[j], label='data', linestyle='dotted', lw=2,markeredgecolor='black',zorder=3)
        ax4.scatter(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :],marker='s',s=1,
                 color=colors_lab[j], edgecolors='black',
                 zorder=3)
        ax6.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :],
                 markersize=17, color=colors_lab[j], label='data', linestyle='dotted', lw=2,markeredgecolor='black',zorder=3)
        ax6.scatter(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :],marker='s',s=1,
                 color=colors_lab[j], edgecolors='black',
                 zorder=3)
    # ax4.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :],
    #                  psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :] +
    #                  se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :], alpha=0.3,
    #                  facecolor=colors_lab[j])
    # ax4.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :],
    #                  psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :] -
    #                  se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :],
    #                  where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :] -
    #                          se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :]) > 0), alpha=0.3,
    #                  facecolor=colors_lab[j])
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[0].shape[0]):
        if j == 3:
            continue
        else:
            ax4.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[0].iloc[j, :], linestyle='dashed', color=colors_lab[j], label='data', lw=4,zorder=1)
            ax6.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[0].iloc[j, :], linestyle='dashed', color=colors_lab[j], label='data', lw=4,zorder=1)
            # ax4.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[0].iloc[j, :],
            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[0].iloc[j, :] +
            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[0].iloc[j, :], alpha=0.3,
            #                 facecolor=colos[j])
            # ax4.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[0].iloc[j, :],
            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[0].iloc[j, :] -
            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[0].iloc[j, :],
            #                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[0].iloc[j, :] -
            #                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[0].iloc[j, :]) > 0), alpha=0.3,
            #                 facecolor=colos[j])
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[1].shape[0]):
        if j == 0:
            continue
        else:
            ax4.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[1].iloc[j, :], linestyle='solid', color=colors_lab[j], label='data', lw=3,zorder=2)
            ax6.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[1].iloc[j, :], linestyle='solid', color=colors_lab[j], label='data', lw=3,zorder=2)
            # ax4.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[1].iloc[j, :],
            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[1].iloc[j, :] +
            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[1].iloc[j, :], alpha=0.3,
            #                 facecolor=colos[j])
            # ax4.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[1].iloc[j, :],
            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[1].iloc[j, :] -
            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[1].iloc[j, :],
            #                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[1].iloc[j, :] -
            #                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[1].iloc[j, :]) > 0), alpha=0.3,
            #                 facecolor=colos[j])
    ax4.axvline(x=diameters.diam_mean[1], color='darkred', linestyle='dashed', linewidth=2, zorder=0)
    ax4.axvline(x=diameters.diam_mean[11], color='darkred', linestyle='dashed', linewidth=2, zorder=0)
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

    fig.text(0.074, 0.89, '(a)', fontsize=26)
    fig.text(0.515, 0.89, '(b)', fontsize=26)
    fig.text(0.074, 0.472, '(c)', fontsize=26)
    fig.text(0.515, 0.472, '(d)', fontsize=26)
    fig.suptitle('Diffusive flux in Iceland', fontsize=29, y=0.95)
    fig.tight_layout()
    fig.set_size_inches(14, 13)
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=200)



if plot_direct_saltation==True:
    plot_mean_PSD_per_interval_u_star_direct_entrain_saltation(F_diffusive_nb_only_F_u_star_avg_dlogd,
                                                                            F_diffusive_nb_Q_u_star_avg_dlogd_iceland,
                                                                            F_diffusive_mass_only_F_u_star_avg_dlogd,
                                                                            F_diffusive_mass_Q_u_star_avg_dlogd_iceland,
                                                                            se_F_diffusive_nb_only_F_u_star_avg_dlogd,
                                                                            se_F_diffusive_nb_Q_u_star_avg_dlogd_iceland,
                                                                            se_F_diffusive_mass_only_F_u_star_avg_dlogd,
                                                                            se_F_diffusive_mass_Q_u_star_avg_dlogd_iceland,
                                                                            F_diffusive_nb_only_F_u_star_avg_dlogd_norm_lim,
                                                                            F_diffusive_nb_Q_u_star_avg_dlogd_norm_lim_iceland,
                                                                            F_diffusive_mass_only_F_u_star_avg_dlogd_norm_lim,
                                                                            F_diffusive_mass_Q_u_star_avg_dlogd_norm_lim_iceland,
                                                                            se_F_diffusive_nb_only_F_u_star_avg_dlogd_norm_lim,
                                                                            se_F_diffusive_nb_Q_u_star_avg_dlogd_norm_lim_iceland,
                                                                            se_F_diffusive_mass_only_F_u_star_avg_dlogd_norm_lim,
                                                                            se_F_diffusive_mass_Q_u_star_avg_dlogd_norm_lim_iceland,
                                                                            nb_samples_F_diffusive_nb_only_F_u_star_avg_dlogd,
                                                                            nb_samples_F_diffusive_nb_Q_u_star_avg_dlogd_iceland,
                                                                            nb_samples_F_diffusive_mass_only_F_u_star_avg_dlogd,
                                                                            nb_samples_F_diffusive_mass_Q_u_star_avg_dlogd_iceland,
                                                                            diameters_aggreg_iceland,
                                                                            path_folder, 'fig_PSDs_nb_mass_saltation_direct_test6.png')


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

#We transform the results to number
#We divide the fraction of volume by pi*d³/6 to convert it to number
#But to convert to fraction of number we need to divide by the total number of particles. this is what we do for the plot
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
    #plt.plot(diameters.diam_mean, ((crust_vol_fract['mean_crust_vol_frac_wet'][0])/100)/dlnd,label='Mean crust wet',color='green',linestyle='dashed')
    #plt.plot(diameters.diam_mean, ((crust_vol_fract['mean_crust_vol_frac_dry'][0])/100)/dlnd,label='Mean crust dry',color='green',linestyle='solid')
    plt.plot(diameters.diam_mean, ((paved_sed_vol_fract['mean_paved_sed_vol_frac_wet'][0])/100)/dlnd,label='Mean paved sediment wet',color='black',linestyle='dashed',lw=3)
    plt.plot(diameters.diam_mean, ((paved_sed_vol_fract['mean_paved_sed_vol_frac_dry'][0])/100)/dlnd,label='Mean paved sediment dry',color='black',linestyle='solid',lw=3)

    plt.xlabel('Mean diameter, $\mathregular{D_i}$ (µm)',size=20)
    plt.ylabel('Norm. dV/dln$\mathregular{D_i}$',size=20)
    plt.gca().minorticks_on()
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
    plt.xscale('log')
    plt.legend(ncol=1,loc='upper left',fontsize=16)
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
    # Normal distribution
    def normal_distribution(x, mu, sigma):
        return (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-(x - mu) ** 2 / (2 * sigma ** 2))
    # Define the log-normal probability density function (PDF)
    def log_normal(x, mu, sigma, scale):
        return (1 / (x * sigma * np.sqrt(2 * np.pi))) * np.exp(-((np.log(x) - mu) ** 2) / (2 * sigma ** 2)) * scale
    # Define the bimodal log-normal function
    def bimodal_log_normal(x, mu1_fixed, sigma1, scale1, mu2, sigma2, scale2):
        return log_normal(x, mu1_fixed, sigma1, scale1) + log_normal(x, mu2, sigma2, scale2)
    # Define the trimodal log-normal function
    def trimodal_log_normal(x, mu1_fixed, sigma1, scale1, mu2, sigma2, scale2, mu3, sigma3, scale3):
        return (log_normal(x, mu1_fixed, sigma1, scale1) +
                log_normal(x, mu2, sigma2, scale2) +
                log_normal(x, mu3, sigma3, scale3))

    # Define the data
    # Fully dispersed PSD
    x = diameters.diam_mean
    y_wet = ((surf_vol_fract['mean_surf_vol_frac_wet'][0]) / 100)/dlnd
    # Minimally dispersed PSD
    y_dry = ((surf_vol_fract['mean_surf_vol_frac_dry'][0]) / 100)/dlnd

    # # Perform the curve fitting to a normal for fully dispersed PSD
    popt, pcov = curve_fit(normal_distribution, x, y_wet, p0=[20, 2])

    # Perform the curve fitting to a log normal for fully dispersed PSD
    popt_wet_one, pcov_wet_one = curve_fit(log_normal, x, y_wet, p0=[0, 1, 1])  # Initial guess for parameters: mu=0, sigma=1, scale=1

    # Perform the curve fitting to a log normal for minimally dispersed PSD
    popt_dry_one, pcov_dry_one = curve_fit(log_normal, x, y_dry, p0=[0, 1, 1])  # Initial guess for parameters: mu=0, sigma=1, scale=1

    # Generate points for the fitted norm curve for fully dispersed PSD
    y_fit_wet_norm = normal_distribution(x, *popt)
    # Generate points for the fitted log normal curve for fully dispersed PSD
    y_fit_wet_one = log_normal(x, *popt_wet_one)
    # Generate points for the fitted log normal curve for minimally dispersed PSD
    y_fit_dry_one = log_normal(x, *popt_dry_one)


    # Perform the curve fitting to a log normal bimodal fixing the mean of one of the modes
    # Fixed mu for the finer mode
    # For wet we use np.log(1)
    # For dry we use np.log(0.9)
    mu1_fixed_wet = np.log(1)
    mu1_fixed_dry = np.log(0.9)
    # Initial guess for the other parameters: [sigma1, scale1, mu2, sigma2, scale2]
    initial_guess = [0.5, 1, np.log(20), 1, 1]

    # For fully dispersed PSD
    popt_wet_bi, pcov_wet_bi = curve_fit(lambda x, sigma1, scale1, mu2, sigma2, scale2:
                                   bimodal_log_normal(x, mu1_fixed_wet, sigma1, scale1, mu2, sigma2, scale2),
                                   x, y_wet, p0=initial_guess)
    # Generate points for the fitted bimodal curve
    y_fit_wet_bi = bimodal_log_normal(x, mu1_fixed_wet, *popt_wet_bi)

    # For minimally dispersed PSD
    popt_dry_bi, pcov_dry_bi = curve_fit(lambda x, sigma1, scale1, mu2, sigma2, scale2:
                                   bimodal_log_normal(x, mu1_fixed_dry, sigma1, scale1, mu2, sigma2, scale2),
                                   x, y_dry, p0=initial_guess)

    # Generate points for the fitted bimodal curve
    y_fit_dry_bi = bimodal_log_normal(x, mu1_fixed_dry, *popt_dry_bi)


    # Perform the curve fitting to a log normal trimodal fixing the mean of one of the modes
    # Initial guess for the other parameters: [sigma1, scale1, mu2, sigma2, scale2, mu3, sigma3, scale3]
    initial_guess = [0.5, 1, np.log(2), 0.5, 1, np.log(20), 1, 1]
    # For fully dispersed PSD
    popt_wet_tri, pcov_wet_tri = curve_fit(lambda x, sigma1, scale1, mu2, sigma2, scale2, mu3, sigma3, scale3:
                                   trimodal_log_normal(x, mu1_fixed_wet, sigma1, scale1, mu2, sigma2, scale2, mu3, sigma3,
                                                       scale3),
                                   x, y_wet, p0=initial_guess)
    # Extract the fitted parameters
    sigma1, scale1, mu2, sigma2, scale2, mu3, sigma3, scale3 = popt_wet_tri
    # Generate points
    y_fit_wet_tri = trimodal_log_normal(x, mu1_fixed_wet, sigma1, scale1, mu2, sigma2, scale2, mu3, sigma3, scale3)
    # For minimally dispersed PSD
    popt_dry_tri, pcov_dry_tri = curve_fit(lambda x, sigma1, scale1, mu2, sigma2, scale2, mu3, sigma3, scale3:
                                   trimodal_log_normal(x, mu1_fixed_dry, sigma1, scale1, mu2, sigma2, scale2, mu3, sigma3,
                                                       scale3),
                                   x, y_dry, p0=initial_guess)
    # Extract the fitted parameters
    sigma1, scale1, mu2, sigma2, scale2, mu3, sigma3, scale3 = popt_dry_tri
    # Generate points
    y_fit_dry_tri = trimodal_log_normal(x, mu1_fixed_dry, sigma1, scale1, mu2, sigma2, scale2, mu3, sigma3, scale3)

    #Plots
    #plt.rc('ytick', labelsize=21)
    #plt.rc('xtick', labelsize=21)
    #1 Mean top of sediment wet and dry
    #2 Mean top of sediment wet + fit wet1 mode+ fit wet2modes+ fit wet3 modes
    #3 Mean top of sediment dry + fit dry1 mode+ fit dry2modes+ fit dry3 modes
    #4 Mean top of sediment dry + fit dry2 modes+ mode1+mode2
    #5 Mean top of sediment dry + fit dry3 modes+ mode1+mode2+mode3
    #6 Mean top of sediment wet + fit wet2 modes+ mode1+mode2
    #7 Mean top of sediment wet + fit wet3 modes+ mode1+mode2+mode3
    fig = plt.figure()
    plt.plot(diameters.diam_mean, ((surf_vol_fract['mean_surf_vol_frac_wet'][0]) / 100) / dlnd,
             label='Mean top of sediment wet', color='black', linestyle='dashed', lw=5)
    # plt.plot(diameters.diam_mean, ((surf_vol_fract['mean_surf_vol_frac_dry'][0])/100)/dlnd,label='Mean top of sediment dry',color='black',linestyle='solid',lw=3)
    # plt.plot(x, y_fit_wet_one, color='red',linestyle='dashed', label='Log-normal fit wet PSD 1 mode $\mu_1$='+str("{:.2f}".format(np.exp(popt_wet_one[0]))),lw=2)
    # plt.plot(x, y_fit_wet_bi, color='maroon', linestyle='dashed', label='Log-normal fit wet PSD 2 modes $\mu_1$='+ str(np.exp(mu1_fixed))+' $\mu_2$='+str("{:.2f}".format(np.exp(popt_wet_bi[2]))),lw=3)
    plt.plot(x, y_fit_wet_tri, color='orange', linestyle='dashed', label='Log-normal fit wet PSD 3 modes', lw=3)
    plt.plot(x, log_normal(x, mu1_fixed_wet, popt_wet_tri[0], popt_wet_tri[1]),
             label='Mode 1 $\mu_1$=ln(' + str(np.exp(mu1_fixed_wet)) + '), $\sigma_1$=' + str(
                 "{:.2f}".format(popt_wet_tri[0])) + ', $\\mathrm{scale}_{1}$=' + str(
                 "{:.2f}".format(popt_wet_tri[1])) + ', $\\mathrm{mode}_{1}$=' + str(
                 "{:.2f}".format(np.exp(mu1_fixed_wet) * np.exp(-(popt_wet_tri[0]) ** 2))),
             color='blue', lw=2)
    plt.plot(x, log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]),
             label='Mode 2 $\mu_2$=ln(' + str("{:.2f}".format(np.exp(popt_wet_tri[2]))) + '), $\sigma_2$=' + str(
                 "{:.2f}".format(popt_wet_tri[3])) + ', $\\mathrm{scale}_{2}$=' + str(
                 "{:.2f}".format(popt_wet_tri[4])) + ', $\\mathrm{mode}_{2}$=' + str(
                 "{:.2f}".format(np.exp(popt_wet_tri[2]) * np.exp(-(popt_wet_tri[3]) ** 2))),
             color='violet', lw=2)
    plt.plot(x, log_normal(x, popt_wet_tri[5], popt_wet_tri[6], popt_wet_tri[7]),
             label='Mode 3 $\mu_3$=ln(' + str("{:.2f}".format(np.exp(popt_wet_tri[5]))) + '), $\sigma_3$=' + str(
                 "{:.2f}".format(popt_wet_tri[6])) + ', $\\mathrm{scale}_{3}$=' + str(
                 "{:.2f}".format(popt_wet_tri[7])) + ', $\\mathrm{mode}_{3}$=' + str(
                 "{:.2f}".format(np.exp(popt_wet_tri[5]) * np.exp(-(popt_wet_tri[6]) ** 2))),
             color='limegreen', lw=2)
    # plt.plot(x, y_fit_dry, color='red',linestyle='solid', label='Log-normal fit dry PSD')
    plt.xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', size=20)
    plt.ylabel('Norm. dV/dln$\mathregular{D_i}$', size=20)  # dV/dln$\mathregular{D_i}$
    plt.gca().minorticks_on()
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
    plt.xscale('log')
    plt.legend(ncol=1, loc='upper left', fontsize=16)
    plt.ylim(0, 0.65)
    fig.set_size_inches(10.5, 10)  # (16, 10)
    fig.savefig(path_folder + 'fig_supp_soilPSD_iceland_vol_dlnd_log_adjust.png', bbox_inches='tight', dpi=200)

    #We transform the results of the fit in volume to number
    #Fully disturbed
    y_fit_nb_wet_one = (y_fit_wet_one*dlnd) * 6 / (
                math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3))
    y_fit_nb_wet_bi = (y_fit_wet_bi*dlnd) * 6 / (
                math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3))
    y_fit_nb_wet_tri = (y_fit_wet_tri*dlnd) * 6 / (
                math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3))
    y_fit_nb_wet_one_fraction = y_fit_nb_wet_one / y_fit_nb_wet_one.sum()
    y_fit_nb_wet_bi_fraction = y_fit_nb_wet_bi / y_fit_nb_wet_bi.sum()
    y_fit_nb_wet_tri_fraction = y_fit_nb_wet_tri / y_fit_nb_wet_tri.sum()
    y_fit_nb_wet_one_dlnd = y_fit_nb_wet_one_fraction / dlnd
    y_fit_nb_wet_bi_dlnd = y_fit_nb_wet_bi_fraction / dlnd
    y_fit_nb_wet_tri_dlnd = y_fit_nb_wet_tri_fraction / dlnd

    #We also transform the three modes of the tri modal log normal fit wet to number
    y_fit_nb_wet_tri_dlnd_mode1=(((log_normal(x, mu1_fixed_wet, popt_wet_tri[0], popt_wet_tri[1])*dlnd) * 6 / (
                math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3)))/(((log_normal(x, mu1_fixed_wet, popt_wet_tri[0], popt_wet_tri[1])*dlnd) * 6 / (
                math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3))).sum()))/dlnd
    y_fit_nb_wet_tri_dlnd_mode2=(((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])*dlnd) * 6 / (
                math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3)))/((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])*dlnd) * 6 / (
                math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3))).sum())/dlnd
    y_fit_nb_wet_tri_dlnd_mode3=(((log_normal(x, popt_wet_tri[5], popt_wet_tri[6], popt_wet_tri[7])*dlnd) * 6 / (
                math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3)))/((log_normal(x, popt_wet_tri[5], popt_wet_tri[6], popt_wet_tri[7])*dlnd) * 6 / (
                math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3))).sum())/dlnd

    #we focus on the common size range
    y_fit_nb_wet_one_dlnd_renorm=(y_fit_nb_wet_one / y_fit_nb_wet_one[min_bin_soil:max_bin_soil].sum())/dlnd
    y_fit_nb_wet_bi_dlnd_renorm = (y_fit_nb_wet_bi / y_fit_nb_wet_bi[min_bin_soil:max_bin_soil].sum())/ dlnd
    y_fit_nb_wet_tri_dlnd_renorm = (y_fit_nb_wet_tri / y_fit_nb_wet_tri[min_bin_soil:max_bin_soil].sum())/ dlnd

    y_fit_nb_wet_tri_dlnd_mode1_renorm =(((log_normal(x, mu1_fixed_wet, popt_wet_tri[0], popt_wet_tri[1])*dlnd) * 6 / (
                math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3)))/(((log_normal(x, mu1_fixed_wet, popt_wet_tri[0], popt_wet_tri[1])*dlnd) * 6 / (
                math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum()))/dlnd
    y_fit_nb_wet_tri_dlnd_mode2_renorm =(((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])*dlnd) * 6 / (
                math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3)))/(((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])*dlnd) * 6 / (
                math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum()))/dlnd
    y_fit_nb_wet_tri_dlnd_mode3_renorm =(((log_normal(x, popt_wet_tri[5], popt_wet_tri[6], popt_wet_tri[7])*dlnd) * 6 / (
                math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3)))/(((log_normal(x, popt_wet_tri[5], popt_wet_tri[6], popt_wet_tri[7])*dlnd) * 6 / (
                math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum()))/dlnd

    #Minimally disturbed
    y_fit_nb_dry_one = (y_fit_dry_one*dlnd) * 6 / (
                math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3))
    y_fit_nb_dry_bi = (y_fit_dry_bi*dlnd) * 6 / (
                math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3))
    y_fit_nb_dry_tri = (y_fit_dry_tri*dlnd) * 6 / (
                math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3))
    y_fit_nb_dry_one_fraction = y_fit_nb_dry_one / y_fit_nb_dry_one.sum()
    y_fit_nb_dry_bi_fraction = y_fit_nb_dry_bi / y_fit_nb_dry_bi.sum()
    y_fit_nb_dry_tri_fraction = y_fit_nb_dry_tri / y_fit_nb_dry_tri.sum()
    y_fit_nb_dry_one_dlnd = y_fit_nb_dry_one_fraction / dlnd
    y_fit_nb_dry_bi_dlnd = y_fit_nb_dry_bi_fraction / dlnd
    y_fit_nb_dry_tri_dlnd = y_fit_nb_dry_tri_fraction / dlnd

    #We also transform the three modes of the tri modal log normal fit dry to number
    y_fit_nb_dry_tri_dlnd_mode1=(((log_normal(x, mu1_fixed_dry, popt_dry_tri[0], popt_dry_tri[1])*dlnd) * 6 / (
                math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3)))/(((log_normal(x, mu1_fixed_dry, popt_dry_tri[0], popt_dry_tri[1])*dlnd) * 6 / (
                math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3))).sum()))/dlnd
    y_fit_nb_dry_tri_dlnd_mode2=(((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])*dlnd) * 6 / (
                math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3)))/((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])*dlnd) * 6 / (
                math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3))).sum())/dlnd
    y_fit_nb_dry_tri_dlnd_mode3=(((log_normal(x, popt_dry_tri[5], popt_dry_tri[6], popt_dry_tri[7])*dlnd) * 6 / (
                math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3)))/((log_normal(x, popt_dry_tri[5], popt_dry_tri[6], popt_dry_tri[7])*dlnd) * 6 / (
                math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3))).sum())/dlnd

    #we focus on the common size range
    y_fit_nb_dry_one_dlnd_renorm=(y_fit_nb_dry_one / y_fit_nb_dry_one[min_bin_soil:max_bin_soil].sum())/dlnd
    y_fit_nb_dry_bi_dlnd_renorm = (y_fit_nb_dry_bi / y_fit_nb_dry_bi[min_bin_soil:max_bin_soil].sum()) / dlnd
    y_fit_nb_dry_tri_dlnd_renorm = (y_fit_nb_dry_tri / y_fit_nb_dry_tri[min_bin_soil:max_bin_soil].sum()) / dlnd

    y_fit_nb_dry_tri_dlnd_mode1_renorm =(((log_normal(x, mu1_fixed_dry, popt_dry_tri[0], popt_dry_tri[1])*dlnd) * 6 / (
                math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3)))/(((log_normal(x, mu1_fixed_dry, popt_dry_tri[0], popt_dry_tri[1])*dlnd) * 6 / (
                math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum()))/dlnd
    y_fit_nb_dry_tri_dlnd_mode2_renorm =(((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])*dlnd) * 6 / (
                math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3)))/(((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])*dlnd) * 6 / (
                math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum()))/dlnd
    y_fit_nb_dry_tri_dlnd_mode3_renorm =(((log_normal(x, popt_dry_tri[5], popt_dry_tri[6], popt_dry_tri[7])*dlnd) * 6 / (
                math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3)))/(((log_normal(x, popt_dry_tri[5], popt_dry_tri[6], popt_dry_tri[7])*dlnd) * 6 / (
                math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum()))/dlnd

    # common size range for volume
    y_fit_wet_one_dlnd_renorm=(y_fit_wet_one/(y_fit_wet_one[min_bin_soil:max_bin_soil].sum()))/dlnd
    y_fit_wet_bi_dlnd_renorm =(y_fit_wet_bi/(y_fit_wet_bi[min_bin_soil:max_bin_soil].sum()))/dlnd
    y_fit_wet_tri_dlnd_renorm =(y_fit_wet_tri/(y_fit_wet_tri[min_bin_soil:max_bin_soil].sum()))/dlnd
    y_fit_wet_tri_dlnd_mode1_renorm =((log_normal(x, mu1_fixed_wet, popt_wet_tri[0], popt_wet_tri[1]))/(log_normal(x, mu1_fixed_wet, popt_wet_tri[0], popt_wet_tri[1]))[min_bin_soil:max_bin_soil].sum())/dlnd
    y_fit_wet_tri_dlnd_mode2_renorm =((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]))/(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]))[min_bin_soil:max_bin_soil].sum())/dlnd
    y_fit_wet_tri_dlnd_mode3_renorm =((log_normal(x, popt_wet_tri[5], popt_wet_tri[6], popt_wet_tri[7]))/(log_normal(x, popt_wet_tri[5], popt_wet_tri[6], popt_wet_tri[7]))[min_bin_soil:max_bin_soil].sum())/dlnd

    y_fit_dry_one_dlnd_renorm=(y_fit_dry_one/(y_fit_dry_one[min_bin_soil:max_bin_soil].sum()))/dlnd
    y_fit_dry_bi_dlnd_renorm =(y_fit_dry_bi/(y_fit_dry_bi[min_bin_soil:max_bin_soil].sum()))/dlnd
    y_fit_dry_tri_dlnd_renorm =(y_fit_dry_tri/(y_fit_dry_tri[min_bin_soil:max_bin_soil].sum()))/dlnd
    y_fit_dry_tri_dlnd_mode1_renorm =((log_normal(x, mu1_fixed_dry, popt_dry_tri[0], popt_dry_tri[1]))/(log_normal(x, mu1_fixed_dry, popt_dry_tri[0], popt_dry_tri[1]))[min_bin_soil:max_bin_soil].sum())/dlnd
    y_fit_dry_tri_dlnd_mode2_renorm =((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]))/(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]))[min_bin_soil:max_bin_soil].sum())/dlnd
    y_fit_dry_tri_dlnd_mode3_renorm =((log_normal(x, popt_dry_tri[5], popt_dry_tri[6], popt_dry_tri[7]))/(log_normal(x, popt_dry_tri[5], popt_dry_tri[6], popt_dry_tri[7]))[min_bin_soil:max_bin_soil].sum())/dlnd

    fig=plt.figure()
    plt.plot(diameters.diam_mean, ((surf_vol_fract['mean_surf_vol_frac_wet'][0])/100)/dlnd,label='Mean top of sediment wet',color='black',linestyle='dashed',lw=3)
    plt.plot(diameters.diam_mean, ((surf_vol_fract['mean_surf_vol_frac_dry'][0])/100)/dlnd,label='Mean top of sediment dry',color='black',linestyle='solid',lw=3)
    plt.plot(x, y_fit_wet_one, color='red',linestyle='dashed', label='Log-normal fit wet PSD')
    plt.plot(x, y_fit_dry_one, color='red',linestyle='solid', label='Log-normal fit dry PSD')
    plt.xlabel('Mean diameter, $\mathregular{D_i}$ (µm)',size=20)
    plt.ylabel('Norm. dV/dln$\mathregular{D_i}$',size=20) #dV/dln$\mathregular{D_i}$
    plt.gca().minorticks_on()
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
    plt.xscale('log')
    plt.legend(ncol=1,loc='upper left',fontsize=16)
    plt.ylim(0,0.6)
    #plt.rc('ytick', labelsize=21)
    #plt.rc('xtick', labelsize=21)
    fig.set_size_inches(16, 10)
    fig.savefig(path_folder + 'fig_supp_soilPSD_iceland_vol_dlnd_log_adjust.png', bbox_inches='tight', dpi=200)

    #Common range with Fidas Iceland
    fig=plt.figure()
    plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], surf_wet_renorm_mean_dlnd[min_bin_soil:max_bin_soil],label='Mean top of sediment wet',color='black',linestyle='dashed',lw=5)
    #plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], surf_dry_renorm_mean_dlnd[min_bin_soil:max_bin_soil],label='Mean top of sediment dry',color='black',linestyle='solid',lw=5)

    #plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], surf_wet_renorm_mean_fit_dlnd[min_bin_soil:max_bin_soil],label='Log-normal fit wet PSD',color='red',linestyle='dashed')
    #plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], surf_dry_renorm_mean_fit_dlnd[min_bin_soil:max_bin_soil],label='Log-normal fit dry PSD',color='red',linestyle='solid')

    #plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], y_fit_wet_one_dlnd_renorm[min_bin_soil:max_bin_soil],
    #         label='Log-normal fit 1 mode wet PSD', color='red', linestyle='dashed',lw=3)
    #plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], y_fit_wet_bi_dlnd_renorm[min_bin_soil:max_bin_soil],
    #         label='Log-normal fit 2 modes wet PSD', color='maroon', linestyle='dashed',lw=3)
    plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], y_fit_wet_tri_dlnd_renorm[min_bin_soil:max_bin_soil],
             label='Log-normal fit 3 modes wet PSD', color='orange', linestyle='dashed',lw=3)

    #plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], y_fit_dry_one_dlnd_renorm[min_bin_soil:max_bin_soil],
    #         label='Log-normal fit 1 mode dry PSD', color='red', linestyle='solid',lw=3)
    #plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], y_fit_dry_bi_dlnd_renorm[min_bin_soil:max_bin_soil],
    #         label='Log-normal fit 2 modes dry PSD', color='maroon', linestyle='solid',lw=3)
    #plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], y_fit_dry_tri_dlnd_renorm[min_bin_soil:max_bin_soil],
    #         label='Log-normal fit 3 modes dry PSD', color='orange', linestyle='solid',lw=3)
    plt.plot(x[min_bin_soil:max_bin_soil], y_fit_wet_tri_dlnd_mode1_renorm[min_bin_soil:max_bin_soil],
             label='Mode 1',
             color='blue', lw=2)
    plt.plot(x[min_bin_soil:max_bin_soil], y_fit_wet_tri_dlnd_mode2_renorm[min_bin_soil:max_bin_soil],
             label='Mode 2',
             color='violet', lw=2)
    plt.plot(x[min_bin_soil:max_bin_soil], y_fit_wet_tri_dlnd_mode3_renorm[min_bin_soil:max_bin_soil],
             label='Mode 3',
             color='limegreen', lw=2)

    plt.xlabel('Mean diameter, $\mathregular{D_i}$ (µm)',size=14)
    plt.ylabel('Norm. dV/dln$\mathregular{D_i}$',size=14) #dV/dln$\mathregular{D_i}$
    plt.gca().minorticks_on()
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
    plt.xscale('log')
    plt.legend(loc='upper left',fontsize=16)
    fig.set_size_inches(16, 10)
    plt.xlim(0.4, 40)
    plt.ylim(0, 1.70)
    fig.set_size_inches(10.5, 10)
    fig.savefig(path_folder + 'fig_supp_soilPSD_iceland_vol_dlnd_cutted_log_adjust.png', bbox_inches='tight', dpi=200)


    #Plots in number
    #Whole range Morocco
    fig=plt.figure()
    plt.plot(diameters.diam_mean, (((crust_vol_fract['mean_crust_vol_frac_wet'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3)))/((crust_vol_fract['mean_crust_vol_frac_wet'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3))).sum())/dlnd,label='Mean crust wet',color='green',linestyle='dashed')
    plt.plot(diameters.diam_mean, (((crust_vol_fract['mean_crust_vol_frac_dry'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3)))/((crust_vol_fract['mean_crust_vol_frac_dry'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3))).sum())/dlnd,label='Mean crust dry',color='green',linestyle='solid')

    plt.plot(diameters.diam_mean, (((paved_sed_vol_fract['mean_paved_sed_vol_frac_wet'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3)))/((paved_sed_vol_fract['mean_paved_sed_vol_frac_wet'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3))).sum())/dlnd,label='Mean paved sediment wet',color='black',linestyle='dashed',lw=3)
    plt.plot(diameters.diam_mean, (((paved_sed_vol_fract['mean_paved_sed_vol_frac_dry'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3)))/((paved_sed_vol_fract['mean_paved_sed_vol_frac_dry'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3))).sum())/dlnd,label='Mean paved sediment dry',color='black',linestyle='solid',lw=3)
    plt.xlabel('Mean diameter, $\mathregular{D_i}$ (µm)',size=20)
    plt.ylabel('Norm. dN/dln$\mathregular{D_i}$',size=20)
    plt.gca().minorticks_on()
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
    plt.xscale('log')
    plt.legend(loc='upper right',fontsize=16)
    plt.ylim(0,1.5)
    fig.savefig(path_folder + 'fig_supp_soilPSD_morocco_nb.png', bbox_inches='tight', dpi=200)

    #Whole range Iceland
    fig=plt.figure()
    plt.plot(diameters.diam_mean, (((surf_vol_fract['mean_surf_vol_frac_wet'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3)))/((surf_vol_fract['mean_surf_vol_frac_wet'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3))).sum())/dlnd,label='Mean top of sediment wet',color='black',linestyle='dashed',lw=5)
    #plt.plot(diameters.diam_mean, (((surf_vol_fract['mean_surf_vol_frac_dry'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3)))/((surf_vol_fract['mean_surf_vol_frac_dry'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3))).sum())/dlnd,label='Mean top of sediment dry',color='black',linestyle='solid',lw=3)
    #plt.plot(x, y_fit_nb_wet_one_dlnd, color='red',linestyle='dashed', label='Log-normal fit 1 mode wet PSD')
    #plt.plot(x, y_fit_nb_dry_one_dlnd, color='red',linestyle='solid', label='Log-normal fit 1 mode dry PSD')
    #plt.plot(x, y_fit_nb_wet_bi_dlnd, color='maroon',linestyle='dashed', label='Log-normal fit 2 modes wet PSD')
    #plt.plot(x, y_fit_nb_dry_bi_dlnd, color='maroon',linestyle='solid', label='Log-normal fit 2 modes dry PSD')
    plt.plot(x, y_fit_nb_wet_tri_dlnd, color='orange',linestyle='dashed', label='Log-normal fit wet 3 modes PSD',lw=3)
    plt.plot(x, y_fit_nb_wet_tri_dlnd_mode1,
             label='Mode 1',
             color='blue', lw=2)
    plt.plot(x, y_fit_nb_wet_tri_dlnd_mode2,
             label='Mode 2',
             color='violet', lw=2)
    plt.plot(x, y_fit_nb_wet_tri_dlnd_mode3,
             label='Mode 3',
             color='limegreen', lw=2)
    #plt.plot(x, y_fit_nb_dry_tri_dlnd, color='orange',linestyle='solid', label='Log-normal fit 3 modes dry PSD')
    plt.xlabel('Mean diameter, $\mathregular{D_i}$ (µm)',size=20)
    plt.ylabel('Norm. dN/dln$\mathregular{D_i}$',size=20)
    plt.gca().minorticks_on()
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
    plt.xscale('log')
    plt.legend(loc='upper right',fontsize=16)
    plt.ylim(0,1.5)
    fig.savefig(path_folder + 'fig_supp_soilPSD_iceland_nb_dlnd_log_adjust.png', bbox_inches='tight', dpi=200)

    #Common range with Fidas Morocco
    fig=plt.figure()
    plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], paved_sed_wet_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil],label='Mean paved sediment wet',color='black',linestyle='dashed',lw=5)
    plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], paved_sed_dry_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil],label='Mean paved sediment dry',color='black',linestyle='solid',lw=5)

    plt.xlabel('Mean diameter, $\mathregular{D_i}$ (µm)',size=20)
    plt.ylabel('Norm. dN/dln$\mathregular{D_i}$',size=20)
    plt.gca().minorticks_on()
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
    plt.xscale('log')
    plt.legend(loc='upper right',fontsize=16)
    plt.ylim(0,2.6)
    fig.savefig(path_folder + 'fig_supp_soilPSD_morocco_nb_dlnd_cutted_log_adjust.png', bbox_inches='tight', dpi=200)

    #Common range with Fidas Iceland
    fig=plt.figure()
    plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], surf_wet_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil],label='Mean top of sediment wet',color='black',linestyle='dashed',lw=5)
    #plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], surf_dry_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil],label='Mean top of sediment dry',color='black',linestyle='solid',lw=5)
    #plt.plot(x[min_bin_soil:max_bin_soil], y_fit_nb_wet_one_dlnd_renorm[min_bin_soil:max_bin_soil], color='red',linestyle='dashed', label='Log-normal fit 1 mode wet PSD')
    #plt.plot(x[min_bin_soil:max_bin_soil], y_fit_nb_dry_one_dlnd_renorm[min_bin_soil:max_bin_soil], color='red',linestyle='solid', label='Log-normal fit 1 mode dry PSD')
    #plt.plot(x[min_bin_soil:max_bin_soil], y_fit_nb_wet_bi_dlnd_renorm[min_bin_soil:max_bin_soil], color='maroon',linestyle='dashed', label='Log-normal fit 2 modes wet PSD')
    #plt.plot(x[min_bin_soil:max_bin_soil], y_fit_nb_dry_bi_dlnd_renorm[min_bin_soil:max_bin_soil], color='maroon',linestyle='solid', label='Log-normal fit 2 modes dry PSD')
    plt.plot(x[min_bin_soil:max_bin_soil], y_fit_nb_wet_tri_dlnd_renorm[min_bin_soil:max_bin_soil], color='orange',linestyle='dashed', label='Log-normal fit 3 modes wet PSD')
    #plt.plot(x[min_bin_soil:max_bin_soil], y_fit_nb_dry_tri_dlnd_renorm[min_bin_soil:max_bin_soil], color='orange',linestyle='solid', label='Log-normal fit 3 modes dry PSD')
    plt.plot(x[min_bin_soil:max_bin_soil], y_fit_nb_wet_tri_dlnd_mode1_renorm[min_bin_soil:max_bin_soil],
             label='Mode 1',
             color='blue', lw=2)
    plt.plot(x[min_bin_soil:max_bin_soil], y_fit_nb_wet_tri_dlnd_mode2_renorm[min_bin_soil:max_bin_soil],
             label='Mode 2',
             color='violet', lw=2)
    plt.plot(x[min_bin_soil:max_bin_soil], y_fit_nb_wet_tri_dlnd_mode3_renorm[min_bin_soil:max_bin_soil],
             label='Mode 3',
             color='limegreen', lw=2)
    plt.xlabel('Mean diameter, $\mathregular{D_i}$ (µm)',size=20)
    plt.ylabel('Norm. dN/dln$\mathregular{D_i}$',size=20)
    plt.gca().minorticks_on()
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
    plt.xscale('log')
    plt.legend(loc='upper right',fontsize=16)
    plt.ylim(0,2.6)
    plt.xlim(0.4, 40)
    fig.set_size_inches(10.5, 10)
    fig.savefig(path_folder + 'fig_supp_soilPSD_iceland_nb_cutted.png', bbox_inches='tight', dpi=200)



#We apply the BFT
dD=diameters.diam_max-diameters.diam_min
lamda=12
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
y_fit_re=((y_fit_wet_one*dlnd)/(y_fit_wet_one*dlnd).sum())
vol_frac_tot_iceland=[]
vol_frac_tot_iceland_fit=[]
for i,idx in enumerate(surf_vol_fract['mean_surf_vol_frac_wet'][0]):
    vol_frac=((surf_vol_fract['mean_surf_vol_frac_wet'][0]/100).iloc[0:(i+1)]).sum()
    vol_frac_tot_iceland.append(vol_frac)
    vol_frac_fit=((y_fit_re).iloc[0:(i+1)]).sum()
    vol_frac_tot_iceland_fit.append(vol_frac_fit)
other_terms_dN_iceland= diameters['diam_mean'].apply(lambda x: (math.exp(-(x/lamda)**3))/x**2)
other_terms_dV_iceland= diameters['diam_mean'].apply(lambda x: x*(math.exp(-(x/lamda)**3)))

other_terms_dN_dDiceland= diameters['diam_mean'].apply(lambda x: (math.exp(-(x/lamda)**3))/x**3)
other_terms_dV_dDiceland= diameters['diam_mean'].apply(lambda x: (math.exp(-(x/lamda)**3)))


dN_dlnD_iceland=(vol_frac_tot_iceland*other_terms_dN_iceland)/(vol_frac_tot_iceland*other_terms_dN_dDiceland*dD).sum()
dV_dlnD_iceland=(vol_frac_tot_iceland*other_terms_dV_iceland)/(vol_frac_tot_iceland*other_terms_dV_dDiceland*dD).sum()

dN_dlnD_iceland_fit=(vol_frac_tot_iceland_fit*other_terms_dN_iceland)/(vol_frac_tot_iceland_fit*other_terms_dN_dDiceland*dD).sum()
dV_dlnD_iceland_fit=(vol_frac_tot_iceland_fit*other_terms_dV_iceland)/(vol_frac_tot_iceland_fit*other_terms_dV_dDiceland*dD).sum()


#Focus on the common sizes with Fidas
#Bin 33 (0.89-1.002)microns in soil
#Bin 30 (0.632-0.70)microns in soil
#Bin 58 (14.158-15.886)microns in soil
min_bin_soil=30
max_bin_soil=58
#We focus on the range 0.65 to 15.40microns (fidas)
#We renormalize in this range
dN_dlnD_renorm_morocco=dN_dlnD_morocco.iloc[min_bin_soil:max_bin_soil]/(dN_dlnD_morocco.iloc[min_bin_soil:max_bin_soil]*dD[min_bin_soil:max_bin_soil]/diameters.diam_mean[min_bin_soil:max_bin_soil]).sum()
dV_dlnD_renorm_morocco=dV_dlnD_morocco.iloc[min_bin_soil:max_bin_soil]/(dV_dlnD_morocco.iloc[min_bin_soil:max_bin_soil]*dD[min_bin_soil:max_bin_soil]/diameters.diam_mean[min_bin_soil:max_bin_soil]).sum()
dN_dlnD_renorm_iceland=dN_dlnD_iceland.iloc[min_bin_soil:max_bin_soil]/(dN_dlnD_iceland.iloc[min_bin_soil:max_bin_soil]*dD[min_bin_soil:max_bin_soil]/diameters.diam_mean[min_bin_soil:max_bin_soil]).sum()
dV_dlnD_renorm_iceland=dV_dlnD_iceland.iloc[min_bin_soil:max_bin_soil]/(dV_dlnD_iceland.iloc[min_bin_soil:max_bin_soil]*dD[min_bin_soil:max_bin_soil]/diameters.diam_mean[min_bin_soil:max_bin_soil]).sum()

dN_dlnD_renorm_iceland_fit=dN_dlnD_iceland_fit.iloc[min_bin_soil:max_bin_soil]/(dN_dlnD_iceland_fit.iloc[min_bin_soil:max_bin_soil]*dD[min_bin_soil:max_bin_soil]/diameters.diam_mean[min_bin_soil:max_bin_soil]).sum()
dV_dlnD_renorm_iceland_fit=dV_dlnD_iceland_fit.iloc[min_bin_soil:max_bin_soil]/(dV_dlnD_iceland_fit.iloc[min_bin_soil:max_bin_soil]*dD[min_bin_soil:max_bin_soil]/diameters.diam_mean[min_bin_soil:max_bin_soil]).sum()

###plot comparison morocco and iceland + soil PSDs
###plot comparison morocco and iceland

###plot comparison morocco and iceland + soil PSDs
###plot comparison morocco and iceland

###plot comparison morocco and iceland + soil PSDs
###plot comparison morocco and iceland
def plot_comparison_morocco_iceland_fig6(title, lab_var_top, lab_var_bottom,
                                         surf_wet_renorm_mean_fit_dlnd, y_fit_nb_dlnd_renorm,
                                         dN_dlnD_renorm_morocco, dN_dlnD_renorm_iceland,
                                         paved_sed_wet_renorm_mean_dlnd_nb, paved_sed_dry_renorm_mean_dlnd_nb,
                                         surf_wet_renorm_mean_dlnd_nb, surf_dry_renorm_mean_dlnd_nb,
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
                                         diameters, diameters_smps, diameterss, u_star_law,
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
        ymax_top = 1.1
        y_top0_2 = 0.453 + 0.428
        # y_bottom0 = 0.30
        y_bottom0_2 = 0.322 + 0.428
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
    titles_subplots = ['Morocco', 'Iceland']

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
    ax1 = all_axes[0]  # left panel Morocco
    ax1.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_morocco, '-', color='black', lw=4)
    ax1.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_morocco, '--', color='lime', lw=4)
    ax1.plot(diameterss.diam_mean[26:59], paved_sed_wet_renorm_mean_dlnd_nb[26:59], linestyle='dotted',
             color='black', lw=3)
    ax1.plot(diameterss.diam_mean[26:59], paved_sed_dry_renorm_mean_dlnd_nb[26:59],
             color='black', lw=3)
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd.shape[0]):
        ax1.plot(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                 markersize=17, color=colors_lab[j])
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
    # if title=='Diffusive flux':
    # ax1.axvline(x=diameters.diam_mean[2], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)

    ax2 = all_axes[1]  # right panel Iceland
    i = 1  # This is to only plot the wind sector from western
    ax2.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_iceland, '-', color='black', lw=4)
    ax2.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_iceland, '--', color='lime', lw=4, label='BFT λ=12')
    ax2.plot(diameterss.diam_mean[30:62], surf_wet_renorm_mean_dlnd_nb[30:62], linestyle='dotted',
             color='black', lw=3, label='FDPSD')
    ax2.plot(diameterss.diam_mean[30:62], y_fit_nb_dlnd_renorm[30:62], color='black', linestyle='dashed', lw=3,
             label='FDPSD Log-fit')

    ax2.plot(diameterss.diam_mean[30:62], surf_dry_renorm_mean_dlnd_nb[30:62],
             color='black', lw=3, label='MDPSD')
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
    # if title=='Diffusive flux':
    # ax2.axvline(x=diameters_smps.diam_mean[2], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
    # ax2.axvline(x=diameters_smps.diam_mean[13], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
    handles, labels = ax2.get_legend_handles_labels()
    labs_int = []
    for s, ind in enumerate(labels_u_star_intervals):
        labs_int.append('u$_{*}$(ms⁻¹)∈' + labels_u_star_intervals[s])
    labs_int_reg = labels[0:4] + labs_int
    l1 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='black', lw=5)
    l2 = Line2D([0, 1], [0.5, 0.5], linestyle="dashed", color='lime', lw=4)
    l3 = Line2D([0, 1], [0.5, 0.5], linestyle="dashed", color='black', lw=3)
    l2.set_dashes([2, 1])
    l3.set_dashes([2.5, 0.7])
    leg = ax1.legend(
        [(l1, l2), handles[1], l3, handles[3], handles[4], handles[5], handles[6], handles[7], handles[8], handles[9],
         handles[10], handles[11]], labs_int_reg, loc='lower left', bbox_to_anchor=(-0.20, -0.33), ncol=6, fontsize=12,
        columnspacing=0.4, handlelength=2, frameon=False)
    leg_lines = leg.get_lines()
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)

    # Extra subplots top plots
    ax7 = extra_axes_u[0]
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd.shape[0]):
        ax7.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_morocco, '-', color='black', lw=4)
        ax7.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_morocco, '--', color='lime', lw=4)
        ax7.plot(diameterss.diam_mean[26:59], paved_sed_wet_renorm_mean_dlnd_nb[26:59], linestyle='dotted',
                 color='black', lw=3)
        ax7.plot(diameterss.diam_mean[26:59], paved_sed_dry_renorm_mean_dlnd_nb[26:59],
                 color='black', lw=3)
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

    ax8 = extra_axes_u[1]  # Right panel Iceland
    for j in range(psd_data_smps_wd_u_star_avg_dlogd[1].shape[0]):
        ax8.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_iceland, '-', color='black', lw=4)
        ax8.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_iceland, '--', color='lime', lw=4)
        ax8.plot(diameterss.diam_mean[30:62], surf_wet_renorm_mean_dlnd_nb[30:62], linestyle='dotted',
                 color='black', lw=3)
        ax8.plot(diameterss.diam_mean[30:62], y_fit_nb_dlnd_renorm[30:62], color='black', linestyle='dashed',
                 label='FDPSD Log-fit', lw=3)

        ax8.plot(diameterss.diam_mean[30:62], surf_dry_renorm_mean_dlnd_nb[30:62],
                 color='black', lw=3)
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
    ax3 = all_axes[2]  # left panel Morocco
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.shape[0]):
        ax3.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_morocco, '-', color='black', lw=4)
        ax3.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_morocco, '--', color='lime', lw=4)
        ax3.plot(diameterss.diam_mean[26:59], paved_sed_wet_renorm_mean_dlnd[26:59], linestyle='dotted',
                 color='black', lw=3)
        ax3.plot(diameterss.diam_mean[26:59], paved_sed_dry_renorm_mean_dlnd[26:59],
                 color='black', lw=3)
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
        ax4.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_iceland, '-', color='black', lw=4)
        ax4.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_iceland, '--', color='lime', lw=4)
        ax4.plot(diameterss.diam_mean[30:62], surf_wet_renorm_mean_dlnd[30:62], linestyle='dotted',
                 color='black', lw=3)
        ax4.plot(diameterss.diam_mean[30:62],
                 surf_wet_renorm_mean_fit_dlnd[30:62], color='black', linestyle='dashed', label='FDPSD Log-fit', lw=3)

        ax4.plot(diameterss.diam_mean[30:62], surf_dry_renorm_mean_dlnd[30:62],
                 color='black', lw=3)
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
        ax5.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_morocco, '-', color='black', lw=4)
        ax5.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_morocco, '--', color='lime', lw=4)
        ax5.plot(diameterss.diam_mean[26:59], paved_sed_wet_renorm_mean_dlnd[26:59], linestyle='dotted',
                 color='black', lw=3)
        ax5.plot(diameterss.diam_mean[26:59], paved_sed_dry_renorm_mean_dlnd[26:59],
                 color='black', lw=3)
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

    ax6 = extra_axes[1]  # Right panel Iceland
    for j in range(psd_data_smps_wd_u_star_avg_dlogd_norm_lim[1].shape[0]):
        ax6.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_iceland, '-', color='black', lw=4)
        ax6.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_iceland, '--', color='lime', lw=4)
        ax6.plot(diameterss.diam_mean[30:62], surf_wet_renorm_mean_dlnd[30:62], linestyle='dotted',
                 color='black', lw=3)
        ax6.plot(diameterss.diam_mean[30:62],
                 surf_wet_renorm_mean_fit_dlnd[30:62], color='black', linestyle='dashed', label='FDPSD Log-fit', lw=3)

        ax6.plot(diameterss.diam_mean[30:62], surf_dry_renorm_mean_dlnd[30:62],
                 color='black', lw=3)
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
                                         'Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$', y_fit_wet_one_dlnd_renorm,y_fit_nb_wet_one_dlnd_renorm,dN_dlnD_renorm_morocco,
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
                                         'fig6_lamda12_Fn_Fm_Morocco_Iceland_integrated_resolution_with_soils_and_BFT_and_log_fit')

    plot_comparison_morocco_iceland_fig6('Diffusive flux',
                                         'Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$',
                                         'Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$', y_fit_wet_one_dlnd_renorm,y_fit_nb_wet_one_dlnd_renorm,
                                         dN_dlnD_renorm_morocco,
                                         dN_dlnD_renorm_iceland_fit, paved_sed_wet_renorm_mean_dlnd_nb,
                                         paved_sed_dry_renorm_mean_dlnd_nb,
                                         surf_wet_renorm_mean_dlnd_nb, surf_dry_renorm_mean_dlnd_nb,
                                         dV_dlnD_renorm_morocco, dV_dlnD_renorm_iceland_fit, paved_sed_wet_renorm_mean_dlnd,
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
                                         'fig6_lamda12_Fn_Fm_Morocco_Iceland_integrated_resolution_with_soils_and_BFT_fitted_and_log_fit')

###plot comparison morocco and iceland
def plot_comparison_morocco_iceland_figtest(title, lab_var_top, lab_var_bottom,
                                         surf_wet_renorm_mean_fit_dlnd, y_fit_nb_wet_one_dlnd_renorm,y_fit_wet_one_dlnd_renorm,y_fit_nb_dry_one_dlnd_renorm,y_fit_dry_one_dlnd_renorm,
                                         dN_dlnD_renorm_morocco, dN_dlnD_renorm_iceland,dN_dlnD_renorm_iceland_fit,
                                         paved_sed_wet_renorm_mean_dlnd_nb, paved_sed_dry_renorm_mean_dlnd_nb,
                                         surf_wet_renorm_mean_dlnd_nb, surf_dry_renorm_mean_dlnd_nb,
                                         dV_dlnD_renorm_morocco, dV_dlnD_renorm_iceland,dV_dlnD_renorm_iceland_fit, paved_sed_wet_renorm_mean_dlnd,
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
                                         diameters, diameters_smps, diameterss, u_star_law,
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
        ymax_top = 1.1
        y_top0_2 = 0.453 + 0.428
        # y_bottom0 = 0.30
        y_bottom0_2 = 0.322 + 0.428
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
    titles_subplots = ['Morocco', 'Iceland']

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
    ax1 = all_axes[0]  # left panel Morocco
    ax1.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_morocco, '-', color='black', lw=4)
    ax1.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_morocco, '--', color='lime', lw=4)
    ax1.plot(diameterss.diam_mean[26:59], paved_sed_wet_renorm_mean_dlnd_nb[26:59], linestyle='dotted',
             color='black', lw=3)
    ax1.plot(diameterss.diam_mean[26:59], paved_sed_dry_renorm_mean_dlnd_nb[26:59],
             color='black', lw=3)
    for j in [2,6]:
        ax1.plot(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                 markersize=17, color=colors_lab[j])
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
    # if title=='Diffusive flux':
    # ax1.axvline(x=diameters.diam_mean[2], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)

    ax2 = all_axes[1]  # right panel Iceland
    i = 1  # This is to only plot the wind sector from western
    ax2.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_iceland, '-', color='black', lw=4)
    ax2.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_iceland, '--', color='lime', lw=4, label='BFT λ=12')
    ax2.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_iceland_fit, '-', color='black', lw=4)
    ax2.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_iceland_fit, '--', color='yellow', lw=4, label='BFT fitted wet λ=12')
    ax2.plot(diameterss.diam_mean[30:62], surf_wet_renorm_mean_dlnd_nb[30:62], linestyle='dotted',
             color='black', lw=3, label='FDPSD')
    ax2.plot(diameterss.diam_mean[30:62], y_fit_nb_wet_one_dlnd_renorm[30:62], color='magenta', linestyle='dotted', lw=3,
             label='FDPSD Log-fit 1 mode')

    ax2.plot(diameterss.diam_mean[30:62], surf_dry_renorm_mean_dlnd_nb[30:62],
             color='black', lw=3, label='MDPSD')
    ax2.plot(diameterss.diam_mean[30:62], y_fit_nb_dry_one_dlnd_renorm[30:62], color='magenta',lw=3,
             label='MDPSD Log-fit 1 mode')
    for j in [2,6]:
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
    # if title=='Diffusive flux':
    # ax2.axvline(x=diameters_smps.diam_mean[2], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
    # ax2.axvline(x=diameters_smps.diam_mean[13], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
    handles, labels = ax2.get_legend_handles_labels()
    labs_int = []
    for s, ind in enumerate(labels_u_star_intervals):
        labs_int.append('u$_{*}$(ms⁻¹)∈' + labels_u_star_intervals[s])
    labs_int_reg = labels[0:4] + labs_int
    l1 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='black', lw=5)
    l2 = Line2D([0, 1], [0.5, 0.5], linestyle="dashed", color='lime', lw=4)
    l3 = Line2D([0, 1], [0.5, 0.5], linestyle="dashed", color='black', lw=3)
    l2.set_dashes([2, 1])
    l3.set_dashes([2.5, 0.7])
    #leg = ax1.legend(
    #    [(l1, l2), handles[1], l3, handles[3], handles[4], handles[5], handles[6], handles[7], handles[8], handles[9],
    #     handles[10], handles[11]], labs_int_reg, loc='lower left', bbox_to_anchor=(-0.20, -0.33), ncol=6, fontsize=12,
    #    columnspacing=0.4, handlelength=2, frameon=False)
    #leg_lines = leg.get_lines()
    # change the line width for the legend
    #for line in leg.get_lines():
    #    line.set_linewidth(4.0)

    # Extra subplots top plots
    ax7 = extra_axes_u[0]
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd.shape[0]):
        ax7.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_morocco, '-', color='black', lw=4)
        ax7.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_morocco, '--', color='lime', lw=4)
        ax7.plot(diameterss.diam_mean[26:59], paved_sed_wet_renorm_mean_dlnd_nb[26:59], linestyle='dotted',
                 color='black', lw=3)
        ax7.plot(diameterss.diam_mean[26:59], paved_sed_dry_renorm_mean_dlnd_nb[26:59],
                 color='black', lw=3)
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

    ax8 = extra_axes_u[1]  # Right panel Iceland
    for j in [2,6]:
        ax8.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_iceland, '-', color='black', lw=4)
        ax8.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_iceland, '--', color='lime', lw=4, label='BFT λ=12')
        ax8.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_iceland_fit, '-', color='black', lw=4)
        ax8.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_iceland_fit, '--', color='yellow', lw=4,
                 label='BFT fitted wet λ=12')
        ax8.plot(diameterss.diam_mean[30:62], surf_wet_renorm_mean_dlnd_nb[30:62], linestyle='dotted',
                 color='black', lw=3, label='FDPSD')
        ax8.plot(diameterss.diam_mean[30:62], y_fit_nb_wet_one_dlnd_renorm[30:62], color='magenta', linestyle='dotted',
                 lw=3,
                 label='FDPSD Log-fit 1 mode')

        ax8.plot(diameterss.diam_mean[30:62], surf_dry_renorm_mean_dlnd_nb[30:62],
                 color='black', lw=3, label='MDPSD')
        ax8.plot(diameterss.diam_mean[30:62], y_fit_nb_dry_one_dlnd_renorm[30:62], color='magenta', lw=3,
                 label='MDPSD Log-fit 1 mode')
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
    ax3 = all_axes[2]  # left panel Morocco
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.shape[0]):
        ax3.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_morocco, '-', color='black', lw=4)
        ax3.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_morocco, '--', color='lime', lw=4)
        ax3.plot(diameterss.diam_mean[26:59], paved_sed_wet_renorm_mean_dlnd[26:59], linestyle='dotted',
                 color='black', lw=3)
        ax3.plot(diameterss.diam_mean[26:59], paved_sed_dry_renorm_mean_dlnd[26:59],
                 color='black', lw=3)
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
    for j in [2,6]:
        ax4.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_iceland, '-', color='black', lw=4)
        ax4.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_iceland, '--', color='lime', lw=4)
        ax4.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_iceland_fit, '-', color='black', lw=4)
        ax4.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_iceland_fit, '--', color='yellow', lw=4)

        ax4.plot(diameterss.diam_mean[30:62], surf_wet_renorm_mean_dlnd[30:62], linestyle='dotted',
                 color='black', lw=3, label='FDPSD')
        ax4.plot(diameterss.diam_mean[30:62], y_fit_wet_one_dlnd_renorm[30:62], color='magenta', linestyle='dotted',
                 lw=3,
                 label='FDPSD Log-fit 1 mode')

        ax4.plot(diameterss.diam_mean[30:62], surf_dry_renorm_mean_dlnd[30:62],
                 color='black', lw=3, label='MDPSD')
        ax4.plot(diameterss.diam_mean[30:62], y_fit_dry_one_dlnd_renorm[30:62], color='magenta', lw=3,
                 label='MDPSD Log-fit 1 mode')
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
        ax5.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_morocco, '-', color='black', lw=4)
        ax5.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_morocco, '--', color='lime', lw=4)
        ax5.plot(diameterss.diam_mean[26:59], paved_sed_wet_renorm_mean_dlnd[26:59], linestyle='dotted',
                 color='black', lw=3)
        ax5.plot(diameterss.diam_mean[26:59], paved_sed_dry_renorm_mean_dlnd[26:59],
                 color='black', lw=3)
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

    ax6 = extra_axes[1]  # Right panel Iceland
    for j in range(psd_data_smps_wd_u_star_avg_dlogd_norm_lim[1].shape[0]):
        ax6.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_iceland, '-', color='black', lw=4)
        ax6.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_iceland, '--', color='lime', lw=4)
        ax6.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_iceland_fit, '-', color='black', lw=4)
        ax6.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_iceland_fit, '--', color='yellow', lw=4)

        ax6.plot(diameterss.diam_mean[30:62], surf_wet_renorm_mean_dlnd[30:62], linestyle='dotted',
                 color='black', lw=3, label='FDPSD')
        ax6.plot(diameterss.diam_mean[30:62], y_fit_wet_one_dlnd_renorm[30:62], color='magenta', linestyle='dotted',
                 lw=3,
                 label='FDPSD Log-fit 1 mode')

        ax6.plot(diameterss.diam_mean[30:62], surf_dry_renorm_mean_dlnd[30:62],
                 color='black', lw=3, label='MDPSD')
        ax6.plot(diameterss.diam_mean[30:62], y_fit_dry_one_dlnd_renorm[30:62], color='magenta', lw=3,
                 label='MDPSD Log-fit 1 mode')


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


plot_comparison_morocco_iceland_figtest('Diffusive flux',
                                     'Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$',
                                     'Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$', y_fit_wet_one_dlnd_renorm,y_fit_nb_wet_one_dlnd_renorm,dN_dlnD_renorm_morocco,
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
                                     'fig6_lamda12_Fn_Fm_Morocco_Iceland_integrated_resolution_with_soils_and_BFT_and_log_fit')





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
