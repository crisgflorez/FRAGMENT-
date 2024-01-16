#!/usr/bin/env python
#program updated on 7th sept 2022
import pandas as pd
import numpy as np
import datetime
from datetime import datetime
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import matplotlib.dates as md
import matplotlib.ticker as mticker
from Open_netcdf_files import open_any_netcdf,open_saltation_netcdf,open_psd_level2_netcdf, open_friction_vel_netcdf, open_datalogger_netcdf, open_any_netcdf
from collections import OrderedDict
from calculations_PSD import aggregation_intervals_one_var,mean_variable_classified_per_wd_per_interval_ustar,flux_uncert_wd_u_star_avg_with_norm,flux_uncert_wd_u_star_avg_norm,flux_uncert_wd_u_star_avg2,flux_total_uncert_wd_u_star_avg,flux_uncert_syst_wd_u_star_avg,flux_uncert_wd_u_star_avg,variable_classified_per_interval_ustar,dM_dlogd_kok2011,dN_dlogd_kok2011,flux_u_star_or_zeta_avg,psd_classified_per_interval_ustar,psd_u_star_or_zeta_avg,variable_classified_per_wd_per_interval_ustar,flux_wd_u_star_or_zeta_avg,psd_per_wind_direction_per_u_star_or_zeta,psd_wd_u_star_or_zeta_avg,psd_classified_per_wd,PSD_in_mass, PSD_mean,PSD_median,PSD_P10,PSD_P90, PSD_in_volume,vol_weighted_diameter,nb_weighted_diameter,variable_classified_per_wd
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
from Dust_flux_calculations_final_v3 import calculations_dust_fluxes,correction_heavy_particles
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
from scipy.optimize import curve_fit
from scipy.optimize import differential_evolution
import warnings
import matplotlib.patheffects as pe
########################################################################################
########################################################################################
common_path = '/esarchive/scratch/cgonzal6'
path_lower=common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190904_000000_integrated_bins.nc'
psd_dataframe_lower, diameters = open_psd_level2_netcdf(path_lower)
# We replace -9999 values by nans
psd_dataframe_lower = psd_dataframe_lower.replace(-9999, np.nan)
plt.figure()
plt.plot(psd_dataframe_lower.iloc[:, 1:(psd_dataframe_lower.shape[1])].sum(axis=1,min_count=1))
plt.yscale('log')


path_upper=common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190904_000000_integrated_bins.nc'
psd_dataframe_upper, diameters = open_psd_level2_netcdf(path_upper)
# We replace -9999 values by nans
psd_dataframe_upper = psd_dataframe_upper.replace(-9999, np.nan)
plt.figure()
plt.plot(psd_dataframe_upper.iloc[:, 1:(psd_dataframe_upper.shape[1])].sum(axis=1,min_count=1))
plt.yscale('log')


path_upper=common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/dust_fluxes/diff_flux_nb_15avg_20190904_000000_integrated_bins.nc'
diff_flux, diameters = open_psd_level2_netcdf(path_upper)
diff_flux= diff_flux.replace(-9999, np.nan)

path_upper=common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/dust_fluxes/diff_flux_nb_15avg_20190904_000000_integrated_bins_test.nc'
diff_flux_test, diameters = open_psd_level2_netcdf(path_upper)
# We replace -9999 values by nans
diff_flux_test = diff_flux_test.replace(-9999, np.nan)

path_upper=common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/santris/q_15avg.nc'
Q_santri4_bf = open_any_netcdf(path_upper, 'q_15avg')
# We replace -9999 values by nans
Q_santri4_bf= Q_santri4_bf.replace(-9999, np.nan)



plt.figure()
plt.plot(diff_flux.iloc[:, 1:(diff_flux.shape[1])].sum(axis=1,min_count=1))
plt.plot(diff_flux_test.iloc[:, 1:(diff_flux_test.shape[1])].sum(axis=1,min_count=1))
plt.yscale('log')



# Write each dataframe to a different worksheet.
diams.to_excel("optical_diameters_integrated_size_bins.xlsx")
diameters.to_excel("geometric_diameters_integrated_size_bins.xlsx")


common_path = '/esarchive/scratch/cgonzal6'
path = common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/santris/MOR19_201909'
#### SALTATION FLUX ######
Q = pd.DataFrame()
Q_avg15min = pd.DataFrame()
dmean_1min = pd.DataFrame()
dmean_15min = pd.DataFrame()
for i in range(1, 30):
    dia = "%02d" % (i)
    whole_path = path + dia + '_saltation_flux.nc'
    Q_daily, Q_avg15min_daily, dmean1min_daily, dmean_avg15min_daily = open_saltation_netcdf(whole_path)
    print(whole_path)
    Q = Q.append(Q_daily)
    Q_avg15min = Q_avg15min.append(Q_avg15min_daily)
    dmean_1min = dmean_1min.append(dmean1min_daily)
    dmean_15min = dmean_15min.append(dmean_avg15min_daily)

interval_of_study_start = '2019-09-04 00:00:00'
#interval_of_study_end = '2019-09-29 23:45:00'
interval_of_study_end = '2019-10-01 08:00:00'
Q_avg15min = Q_avg15min.loc[interval_of_study_start:interval_of_study_end]
#We have less values of Q because data finish on 29sept at 23:45h so we add nans until 1oct 8h
Q_avg15min = Q_avg15min.reindex(
    pd.date_range(start=u_star_law.index[0], end=u_star_law.index[-1],
                  freq='900s'))  # Filling the gaps with NaN

f = nc(path, "r", format="NETCDF4")