#!/usr/bin/env python
#program updated on 7th sept 2022
import pandas as pd
import numpy as np
import datetime
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
from Open_netcdf_files import open_saltation_netcdf,open_psd_level2_netcdf, open_friction_vel_netcdf, open_datalogger_netcdf, open_any_netcdf
from collections import OrderedDict
from calculations_PSD import mean_variable_classified_per_wd_per_interval_ustar,flux_uncert_wd_u_star_avg_with_norm,flux_uncert_wd_u_star_avg_norm,flux_uncert_wd_u_star_avg2,flux_total_uncert_wd_u_star_avg,flux_uncert_syst_wd_u_star_avg,flux_uncert_wd_u_star_avg,variable_classified_per_interval_ustar,dM_dlogd_kok2011,dN_dlogd_kok2011,flux_u_star_or_zeta_avg,psd_classified_per_interval_ustar,psd_u_star_or_zeta_avg,variable_classified_per_wd_per_interval_ustar,flux_wd_u_star_or_zeta_avg,psd_per_wind_direction_per_u_star_or_zeta,psd_wd_u_star_or_zeta_avg,psd_classified_per_wd,PSD_in_mass, PSD_mean,PSD_median,PSD_P10,PSD_P90, PSD_in_volume,vol_weighted_diameter,nb_weighted_diameter,variable_classified_per_wd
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

########################################################################################
########################################################################################

#We plot the figures that we want each time
#fig01: Map of the region, setup
#fig02: Time series meteo+dust concent. fidas. Original bin resolution.
fig02=False
#fig03: Time series dynamical parameters+fluxes+F/Q. F in integrated resolution of bins.
fig03=False
#fig05: u* vs z0 taking into account wind direction
fig05=False
#fig04: F vs u*, Q vs u*, F/Q vs u*, F/Q vs Q taking into account wind direction. Integrated resolution of bins
fig04=False #Also include the appendix figs for wind sectors 45-90 and 225-270º.
#fig06 and fig07: PSD of lower fidas
fig06=False #in number. Original resolution of bins. #Also include the appendix figs for upper fidas
fig07=False #in mass. Integrated resolution of bins. #Also include the appendix figs for upper fidas
#fig08 and fig09: PSD of diff flux
fig0809=True #number and mass.  Integrated resolution of bins
#fig10: Ratio dry deposition/diffusive flux
fig_ratio_dry_dep_diff=False
#fig 11: Comparison PSD fluxes, fidas and Kok
fig11=False  #comparison with kok.Integrated resolution of bins.
fig12=False  #comparison with Meng. Integrated resolution of bins.

#Appendix figs
figdry_dep=False #deposition flux in number and mass.Integrated resolution of bins
fig_soil_PSD=False #soil PSDs
fig01appendix=False  #Time series of lower fidas concentrations in relative terms. Original bin resolution.
dry_dep_vel=False #dry deposition velocity
fig_windrose=False #Windrose whole campaign in terms of u*

corrected_val=False #We use or not the intercomparison period of fidas to correct the data
limit_int=True #we remove part of the intervals in the PSD

if fig12==True:
    method='Jeronimo' #can be also 'Yue' or 'Jeronimo' or 'original_diameters
else:
    method='original_diameters' #can be also 'Yue' or 'Jeronimo' or 'original_diameters

#dust_shape can be 'sphere' or shape='ellipsoid'
dust_shape='ellipsoid'
ref_ind=3
local=False #if local=True I work at home, if local=False paths from BSC
correction_fidasU=True #We correct fidas upper according to lambdas
sigma_by_mass=True #The uncertainty of the flux varies according the concentration

##For fig07, 08, 09 and 10 we want to reduce the number of intervals, aggregation by 4 the intervals
if fig02==True or fig06==True or fig01appendix==True or dry_dep_vel==True:
    aggreg_int=False
    nb_group_int=0
    lower_limit_PSD_bin = 10 #we want to limit the PSD below (e.g. avoid the anthropogenic mode) 10: 0.42-0.45
    upper_limit_PSD_bin = 54 #we want to limit the PSD upper (e.g. cut in 10 microns) 54: 10-10.74
    # if aggreg_int==False --> lower_limit_bin=10 and upper_limit_bin=54 .There will be 62 intervals
    # if aggreg_int=True and nb_group_int=2 --> lower_limit_bin=5 and upper_limit_bin=27 .There will be 31 intervals
    # if aggreg_int=True and nb_group_int=3 --> lower_limit_bin=3 and upper_limit_bin=18 .There will be 20 intervals
    # if aggreg_int=True and nb_group_int=4 --> lower_limit_bin=2 and upper_limit_bin=18 .There will be 16 intervals
    #2: 0.36-0.48  13:8.659-11.547
else:
    aggreg_int=True
    nb_group_int=4
    if nb_group_int==3:
        lower_limit_PSD_bin = 3 #we want to limit the PSD below (e.g. avoid the anthropogenic mode)
        upper_limit_PSD_bin = 18 #we want to limit the PSD upper (e.g. cut in 10 microns)
    else:
        lower_limit_PSD_bin = 2 #we want to limit the PSD below (e.g. avoid the anthropogenic mode)
        upper_limit_PSD_bin = 13 #we want to limit the PSD upper (e.g. cut in 10 microns)



#First step I run the code in the integrated size bin resolution to know the timestamps I need to select (the ones used for the diffusive flux)
########################################################################
if local == True:
    path_folder = '/home/cgonzal6/Documents/graphs_paper1/'
    common_path = '/home/cgonzal6/Documents'
else:
    path_folder = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/Figures_paper1/final_figs_20221011/'
    common_path = '/esarchive/scratch/cgonzal6'
# We specify the frequency of the data (for instruments connected to datalogger 1 is always 1S) and the path where we have the netcdf files
Freq = '1S'
dat_nb = 1  # dat_nb=1 refers to datalogger1 and dat_nb=2 refers to datalogger2
###PRESSURE###
path = common_path + '/FRAGMENT_MOROCCO/data_organized/lev1b/barometer/p015.nc'
p = open_datalogger_netcdf(path, Freq='1S', dat_nb=1)
p = p.replace(-9999, np.nan)

######## TEMPERATURE ##########
path = common_path + '/FRAGMENT_MOROCCO/data_organized/lev1b/rtd_temp/t.nc'  # Path where it is the temperature file
t = open_datalogger_netcdf(path, Freq, dat_nb)
t = t.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

######## TEMPERATURE 0.5m ##########
path = common_path + '/FRAGMENT_MOROCCO/data_organized/lev1b/temp_rh/t005.nc'  # Path where it is the temperature at 0,5m file
t005 = open_datalogger_netcdf(path, Freq, dat_nb)
t005 = t005.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

######## RELATIVE HUMIDITY 0.5m ##########
path = common_path + '/FRAGMENT_MOROCCO/data_organized/lev1b/temp_rh/rh005.nc'  # Path where it is the relative humidity at 0.5m file
rh005 = open_datalogger_netcdf(path, Freq, dat_nb)
rh005 = rh005.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

##### WIND SPEED ######
path = common_path + '/FRAGMENT_MOROCCO/data_organized/lev1b/2dsonics/wspd.nc'  # Path where it is the wind speed file
wspd = open_datalogger_netcdf(path, Freq, dat_nb)
wspd = wspd.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
##### WIND DIRECTION ######
path = common_path + '/FRAGMENT_MOROCCO/data_organized/lev1b/2dsonics/sdir.nc'  # Path where it is the wind direction file
sdir = open_datalogger_netcdf(path, Freq, dat_nb)
sdir = sdir.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
##### SOIL HUMIDITY1######
path = common_path + '/FRAGMENT_MOROCCO/data_organized/lev1b/reflectometers/smch1.nc'  # Path where it is the smch1 file
smch1 = open_datalogger_netcdf(path, Freq, dat_nb)
smch1 = smch1.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
##### SOIL HUMIDITY2######
path = common_path + '/FRAGMENT_MOROCCO/data_organized/lev1b/reflectometers/smch2.nc'  # Path where it is the smch2 file
smch2 = open_datalogger_netcdf(path, Freq, dat_nb)
smch2 = smch2.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
##### SOIL HUMIDITY3######
path = common_path + '/FRAGMENT_MOROCCO/data_organized/lev1b/reflectometers/smcv.nc'  # Path where it is the smcv file
smcv = open_datalogger_netcdf(path, Freq, dat_nb)
smcv = smcv.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
################ 15 MIN AVG FOR FILES FROM DATALOGGER 1 #########################
# We do a 15-min average for wind speed
wspd_avg15min = wspd.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
smch1_avg15min = smch1.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
smch2_avg15min = smch2.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
smcv_avg15min = smcv.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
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
t_avg15min = t.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
t005_avg15min = t005.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
p_avg15min = p.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
rh005_avg15min = rh005.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
sdir_avg15min = mean_sdir(wind_comp)  # We calculate 15min avg wind direction of 2 sonics

##### FRICTION VELOCITY #######
path_u = common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/u_star_law.nc'
u_star_law = open_friction_vel_netcdf(path_u)
u_star_law = u_star_law.replace(-9999, np.nan)
##### ROUGHNESS LENGTH #######
path_z0 = common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/z0_law.nc'
z0_law = (open_friction_vel_netcdf(path_z0))
z0_law = z0_law.replace(-9999, np.nan)
##### HEAT FLUX #######
path_hfx = common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/hfx_law.nc'
hfx_law = (open_friction_vel_netcdf(path_hfx))
hfx_law = hfx_law.replace(-9999, np.nan)
#### Z/l=ZETA ####
path_zeta_law = common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/zeta_law.nc'
zeta_law = open_friction_vel_netcdf(path_zeta_law)
zeta_law = zeta_law.replace(-9999, np.nan)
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

# We open netcdf files of PSD from fidas1_upper and fidas2_lower
# PSD are in particles/cm³
# Specify the path of the file that you want to open
if corrected_val == True:
    path_lower = [
        common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190903_111500_corrected.nc',
        common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190907_111500_corrected.nc']
else:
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


# Sometimes we want to use different diameters than those measured by the fidas
def load_diameters(method, dust_shape, i):
    # method can be 'Yue' or 'Jeronimo'
    # shape='sphere' or shape='ellipsoid' in case of Yue
    # i represent different refraction indexes
    # i=0 original diameters of fidas
    # i=1 corrected diameters with k=0.001i
    # i=2 corrected diameters with k=0.0015i
    # i=3 corrected diameters with k=0.002i
    # i=4 corrected diameters with k=0.0025i
    # i=5 corrected diameters with k=0.003i

    # shape='spheroids in case of Jeronimo
    # for Jerónimo refractive index 1.49 k=0.00015i

    if method == 'Yue':
        if dust_shape == 'sphere':
            diam_file = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/data_processing_documentation/fidas_diameters_correction_sphere.txt'
        else:  # this means assuming ellipsoids
            diam_file = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/data_processing_documentation/fidas_diameters_correction_ellipsoid.txt'

        new_diam_file = pd.read_csv(diam_file, sep=' ', header=None)  # necessary for Yue file
        new_diam_file = new_diam_file.iloc[:, :-1]

        if dust_shape == 'ellipsoid' and i == 3:
            # When transforming the diameters sometimes the maximum diameter is higher than min diameter
            # for this reason we use a linear regrssion to calculate valid corrected diameters
            # model = LinearRegression().fit(np.log(np.array(new_diam_file.iloc[:,0])).reshape((-1, 1)),
            #                                                  np.log(np.array(new_diam_file.iloc[:,i])))
            # intercept = model.intercept_  # intercept
            # slope = (model.coef_).item()  # slope
            # corr, _ = pearsonr(new_diam_file.iloc[:, 0], new_diam_file.iloc[:, i])
            # print(corr)
            plt.figure()
            plt.plot((new_diam_file.iloc[:, 0]), (new_diam_file.iloc[:, i]), color='red')
            # adjustment to polynom of 2nd degree in the range <0.45316 microns
            z = np.polyfit((new_diam_file.iloc[0:18, 0]), (new_diam_file.iloc[0:18, i]), 2)
            plt.plot((new_diam_file.iloc[0:18, 0]),
                     z[0] * (new_diam_file.iloc[0:18, 0]) ** 2 + z[1] * (new_diam_file.iloc[0:18, 0]) + z[2],
                     color='blue')
            new_values1 = np.array(
                z[0] * (new_diam_file.iloc[0:18, 0]) ** 2 + z[1] * (new_diam_file.iloc[0:18, 0]) + z[2])
            # r
            correlation = np.corrcoef((new_diam_file.iloc[:, 0]), (new_diam_file.iloc[:, i]))[0, 1]
            # r-squared
            r_squared = correlation ** 2
            print(r_squared)
            # adjustment to polynom of 2nd degree in the range <1 microns
            # z = np.polyfit((new_diam_file.iloc[0:23, 0]), (new_diam_file.iloc[0:23, i]), 2)
            # plt.plot((new_diam_file.iloc[0:23, 0]),
            #         z[0] * (new_diam_file.iloc[0:23, 0]) ** 2 + z[1] * (new_diam_file.iloc[0:23, 0]) + z[2])
            # new_values1=np.array(z[0] * (new_diam_file.iloc[0:23, 0]) ** 2 + z[1] * (new_diam_file.iloc[0:23, 0]) + z[2])
            # adjustment to polynom of 6th degree in the range 1 to 10 microns
            # z = np.polyfit((new_diam_file.iloc[22:55, 0]), (new_diam_file.iloc[22:55, i]), 6)
            # plt.plot((new_diam_file.iloc[22:55, 0]),
            #         z[0] * (new_diam_file.iloc[22:55, 0]) ** 6 + z[1] * (new_diam_file.iloc[22:55, 0]) ** 5 + z[2] * (
            #             new_diam_file.iloc[22:55, 0]) ** 4 + z[3] * (new_diam_file.iloc[22:55, 0]) ** 3 + z[4] * (
            #             new_diam_file.iloc[22:55, 0]) ** 2 + z[5] * (new_diam_file.iloc[22:55, 0]) + z[6])
            # new_values2=np.array(z[0] * (new_diam_file.iloc[22:55, 0]) ** 6 + z[1] * (new_diam_file.iloc[22:55, 0]) ** 5 + z[2] * (
            #             new_diam_file.iloc[22:55, 0]) ** 4 + z[3] * (new_diam_file.iloc[22:55, 0]) ** 3 + z[4] * (
            #             new_diam_file.iloc[22:55, 0]) ** 2 + z[5] * (new_diam_file.iloc[22:55, 0]) + z[6])
            # adjustment to polynom of 2nd degree in the range >0.45316 microns and <10 microns
            z = np.polyfit((new_diam_file.iloc[17:56, 0]), (new_diam_file.iloc[17:56, i]), 2)
            plt.plot((new_diam_file.iloc[17:56, 0]),
                     z[0] * (new_diam_file.iloc[17:56, 0]) ** 2 + z[1] * (new_diam_file.iloc[17:56, 0]) + z[2],
                     color='orange')
            new_values2 = np.array(
                z[0] * (new_diam_file.iloc[17:56, 0]) ** 2 + z[1] * (new_diam_file.iloc[17:56, 0]) + z[2])
            # r
            correlation = np.corrcoef((new_diam_file.iloc[17:56, 0]), (new_diam_file.iloc[17:56, i]))[0, 1]
            # r-squared
            r_squared = correlation ** 2
            print(r_squared)

            # adjustment to polynom of 2nd degree in the range >10 microns
            z = np.polyfit((new_diam_file.iloc[55:, 0]), (new_diam_file.iloc[55:, i]), 2)
            plt.plot((new_diam_file.iloc[55:, 0]),
                     z[0] * (new_diam_file.iloc[55:, 0]) ** 2 + z[1] * (new_diam_file.iloc[55:, 0]) + z[2])
            new_values3 = np.array(
                z[0] * (new_diam_file.iloc[55:, 0]) ** 2 + z[1] * (new_diam_file.iloc[55:, 0]) + z[2])
            # r
            correlation = np.corrcoef((new_diam_file.iloc[55:, 0]), (new_diam_file.iloc[55:, i]))[0, 1]
            # r-squared
            r_squared = correlation ** 2
            print(r_squared)

            new_diameters_mean_04 = (new_values1[-1] + new_values2[0]) / 2
            new_diameters_mean_10 = (new_values2[-1] + new_values3[0]) / 2

            diameters_after_fit = np.array(new_values1)
            diameters_after_fit[-1] = new_diameters_mean_04
            new_values2 = np.delete(new_values2, 0)
            diameters_after_fit = np.append(diameters_after_fit, new_values2)
            diameters_after_fit[-1] = new_diameters_mean_10
            new_values3 = np.delete(new_values3, 0)
            diameters_after_fit = np.append(diameters_after_fit, new_values3)

            plt.plot(new_diam_file.iloc[:, 0], diameters_after_fit, color='cyan')
            # plt.scatter(np.log(new_diam_file.iloc[:,0]),np.log(new_diam_file.iloc[:,i]))
            plt.xlabel('D_before')
            plt.ylabel('D_after Yue')
            plt.yscale('log')
            plt.xscale('log')
            plt.ylim(0.1, 30)
            plt.grid()
            # plot regression line
            # plt.plot(Q_avg15min, slope * Q_avg15min + intercept, color='brown', linewidth=2)
            # x = np.linspace(new_diam_file.iloc[:, 0].min(), new_diam_file.iloc[:, 0].max(), 1000000)
            # plt.scatter(np.log(x), slope * np.log(x) + intercept, color='grey', s=1, alpha=0.6, zorder=0)
            # plt.text(0.0001, 3, 'log(D$_{{after Yue})}$=(%.2e)*log(D$_{{before})}$+ %.2e' % (slope, intercept),
            #         color='grey',
            #         size=15)
            # new_diams=np.exp(slope * np.log(new_diam_file.iloc[:,0]) + intercept)

            diameters = pd.DataFrame(
                {'diam_min': (diameters_after_fit[:-1]), 'diam_max': (diameters_after_fit[1:])})
            diameters['diam_mean'] = np.sqrt(diameters.diam_min * diameters.diam_max)
        else:
            diameters = pd.DataFrame(
                {'diam_min': np.array(new_diam_file.iloc[:-1, i]), 'diam_max': np.array(new_diam_file.iloc[1:, i])})
            diameters['diam_mean'] = np.sqrt(diameters.diam_min * diameters.diam_max)
    else:  # Applying Jeronimo's transformations
        diam_file = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/data_processing_documentation/diameter_spheroids_fix_arAR146HWR045ref149_00015_jeronimo.txt'
        # diam_file = '/home/cgonzal6/Documents/FRAGMENT_MOROCCO/diameter_spheroids_fix_arAR146HWR045ref149_00015_jeronimo.txt'
        new_diam_file = pd.read_csv(diam_file, sep='\t', header=None)
        plt.figure()
        plt.plot(new_diam_file.iloc[10:74, 0], new_diam_file.iloc[10:74, 0], '-', markersize=0.5,
                 label='y=x', color='black')
        plt.plot(new_diam_file.iloc[10:74, 0], new_diam_file.iloc[10:74, 1], '-o', markersize=0.5,
                 label='Optical diam. vs geom. diam.', color='red')
        plt.grid()
        minor_locator = AutoMinorLocator(2)
        plt.gca().xaxis.set_minor_locator(minor_locator)
        plt.gca().yaxis.set_minor_locator(minor_locator)
        plt.grid(which='minor')
        plt.xlabel('Default optical diameter from Fidas (µm)', fontsize=14)
        plt.ylabel('Dust geometric diameter (µm)', fontsize=14)
        plt.legend()
        plt.title('Linear scale', fontsize=14)
        # Tri-axial ellipsoid diameters with ref.ind. 1.49 k=0.0015i (µm)
        plt.figure()
        plt.plot(new_diam_file.iloc[10:74, 0], new_diam_file.iloc[10:74, 0], '-', markersize=0.5,
                 label='y=x', color='black')
        plt.plot(new_diam_file.iloc[10:74, 0], new_diam_file.iloc[10:74, 1], '-o', markersize=0.5,
                 label='Optical diam. vs geom. diam.', color='red')
        plt.grid()
        plt.grid(which='minor')
        plt.xlabel('Default optical diameter from Fidas (µm)', fontsize=14)
        plt.ylabel('Dust geometric diameter (µm)', fontsize=14)
        plt.yscale('log')
        plt.xscale('log')
        plt.legend()
        plt.title('Log. scale', fontsize=14)
        diameters = pd.DataFrame(
            {'diam_min': np.array(new_diam_file.iloc[:-1, 1]), 'diam_max': np.array(new_diam_file.iloc[1:, 1])})
        diameters['diam_mean'] = np.sqrt(diameters.diam_min * diameters.diam_max)

    return diameters


if method == 'Yue' or method == 'Jeronimo':
    diameters_after_conversion = load_diameters(method, dust_shape, ref_ind)
    if method == 'Yue':
        diameters.diam_min[10:74] = np.array(diameters_after_conversion.diam_min)
        diameters.diam_max[10:74] = np.array(diameters_after_conversion.diam_max)
        diameters.diam_mean[10:74] = np.array(diameters_after_conversion.diam_mean)
    if method == 'Jeronimo':
        diameters.diam_min[0:-1] = np.array(diameters_after_conversion.diam_min)
        diameters.diam_max[0:-1] = np.array(diameters_after_conversion.diam_max)
        diameters.diam_mean[0:-1] = np.array(diameters_after_conversion.diam_mean)

##For some applications we want to limit the size intervals
# 0.2 to 17.78microns (if  grouping of 2 intervals)
# 0.2 to 19.10microns (if grouping of 3 or 4 intervals or without grouping)
if ((limit_int == True) and (aggreg_int == True) and (nb_group_int == 2)):  # this is to group two contiguous intervals
    psd_dataframe_upper = psd_dataframe_upper.iloc[:, 10:72]
    psd_dataframe_upper = psd_dataframe_upper.T.reset_index(drop=True).T
    psd_dataframe_lower = psd_dataframe_lower.iloc[:, 10:72]
    psd_dataframe_lower = psd_dataframe_lower.T.reset_index(drop=True).T
    diameters = diameters[10:72].reset_index(drop=True)
elif (limit_int == True and aggreg_int == False) or (
        (limit_int == True) and (aggreg_int == True) and (nb_group_int == 4)) or (
        (limit_int == True) and (aggreg_int == True) and (nb_group_int == 3)):
    psd_dataframe_upper = psd_dataframe_upper.iloc[:, 10:73]
    psd_dataframe_upper = psd_dataframe_upper.T.reset_index(drop=True).T
    psd_dataframe_lower = psd_dataframe_lower.iloc[:, 10:73]
    psd_dataframe_lower = psd_dataframe_lower.T.reset_index(drop=True).T
    diameters = diameters[10:73].reset_index(drop=True)


###We aggregate by two or three the intervals once the PSD has been transformed to mass
def aggregation_intervals(psd_dataframe_upper, psd_dataframe_lower, F_diffusive_nb, deposition_flux_nb_dry_dep,
                          diameters, nb_group_int, last_col):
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
            diameters_aggregate_max.append(diameters.diam_max[i + nb_group_int - 2])
        else:
            diameters_aggregate_max.append(diameters.diam_max[i + nb_group_int - 1])

    diameters = pd.DataFrame({'diam_min': diameters_aggregate_min, 'diam_max': diameters_aggregate_max})
    # We calculate mean_diameter for each interval
    # diameters['diam_mean'] = diameters.diam_min + ((diameters.diam_max - diameters.diam_min) / 2)
    diameters['diam_mean'] = np.sqrt(diameters.diam_min * diameters.diam_max)
    return psd_dataframe_upper_aggregate, psd_dataframe_lower_aggregate, F_diffusive_nb_aggregate, deposition_flux_nb_dry_dep_aggregate, diameters


################# TIME PERIODS FOR FILES FROM DATALOGGER 1 ######################
# We specify the dates to have the same timestamp in all the measurements
# interval_of_study_start = '2019-09-03 11:15:00'
interval_of_study_start = '2019-09-04 00:00:00'
# interval_of_study_end = '2019-09-29 23:45:00'
interval_of_study_end = '2019-10-01 08:00:00'
psd_dataframe_upper = psd_dataframe_upper.loc[interval_of_study_start:interval_of_study_end]
psd_dataframe_lower = psd_dataframe_lower.loc[interval_of_study_start:interval_of_study_end]

# We load diffusive fluxes
# upper_limit_bin=73 if we want to group later by 3 or 4 contiguous bins or without grouping
# when we group by 4 last bin contains 3 original bins instead of 4 due to the total amount of bins
# upper_llimit_bin=72 if we want to group later by 2 contiguous bins
correction_heavy_1m, cte_uncert, Z0S1, VDDP2, F_diffusive_nb, F_diffusive_mass, F_diffusive_nb_without_heavy_correction, F_diffusive_mass_without_heavy_correction, deposition_flux_nb, deposition_flux_mass, a_upper_inst_F, b_upper_inst_F, c_upper_inst_F, C_r_nb_upper_inst_F, C_r_upper_inst_F, F_c_nb, F_c_mass, surf_deposition_flux_nb_upper_inst_F, surf_deposition_flux_mass_upper_inst_F, dust_flux_nb_inst_F, dust_flux_mass_inst_F, diameters_fluxes = calculations_dust_fluxes(
    correction_fidasU, local, method, dust_shape, ref_ind, diameters, psd_dataframe_upper, psd_dataframe_lower,
    method=1, z0_type='instant', model='Freire', lower_limit_PSD_bin=10, upper_limit_PSD_bin=73, limit_int=True,
    heavy_corr=False,
    aggreg_int=False, corrected_val=False, friction_vel='law', only_pos_val=False,new_test=False)

# This just to be able to extract VDDP1
correction_heavy, cte_uncert, Z0S12, psd_intermediate_nb2, psd_intermediate_mass2, terminal_vel_avg15min2, VDDP1, F_diffusive_nb2, F_diffusive_mass2, F_diffusive_nb_without_heavy_correction2, F_diffusive_mass_without_heavy_correction2, deposition_flux_nb2, deposition_flux_mass2, F_c_nb2, F_c_mass2, deposition_flux_nb_dry_dep, deposition_flux_mass_dry_dep, dust_flux_nb_dd2, dust_flux_mass_dd2, diameters2 = calculations_dust_fluxes(
    correction_fidasU, local, method, dust_shape, ref_ind, diameters, psd_dataframe_upper, psd_dataframe_lower,
    method=2, z0_type='', model='', lower_limit_PSD_bin=10, upper_limit_PSD_bin=73,
    limit_int=True, heavy_corr=False, aggreg_int=False, corrected_val=False, friction_vel='law', only_pos_val=False,new_test=False)

F_diffusive_nb = F_diffusive_nb_without_heavy_correction
F_diffusive_mass = F_diffusive_mass_without_heavy_correction

# In the code is define as negative but we are interested in absolute values
deposition_flux_nb_dry_dep = -deposition_flux_nb_dry_dep
deposition_flux_mass_dry_dep = -deposition_flux_mass_dry_dep

# We transform psd from number to mass in micrograms/m³
psd_dataframe_upper['Cn'] = psd_dataframe_upper.iloc[:, 0:(psd_dataframe_upper.shape[1])].sum(axis=1, min_count=1)
psd_dataframe_upper_mass = PSD_in_mass(psd_dataframe_upper, diameters, 'log_mean')
psd_dataframe_upper = psd_dataframe_upper * pow(10, 6)  # we transform Particles/cm³ to Particles/m³

psd_dataframe_lower['Cn'] = psd_dataframe_lower.iloc[:, 0:(psd_dataframe_lower.shape[1])].sum(axis=1, min_count=1)
psd_dataframe_lower_mass = PSD_in_mass(psd_dataframe_lower, diameters, 'log_mean')
psd_dataframe_lower = psd_dataframe_lower * pow(10, 6)  # we transform Particles/cm³ to Particles/m³

# this is to do in original resolution. We correct the systematic error of FidasU with lambdas in original resolution
if fig06 == True:
    lambdas_nb, lambdas_mass, std_random_dev_nb, std_random_dev_mass, a_nb, b_nb, a_mass, b_mass = lamda_and_random_dev_calc(
        local,
        limit_lambda=False,
        aggreg_int=False)
    psd_dataframe_upper_corrected = psd_dataframe_upper.iloc[:, :-1] * lambdas_nb
    psd_dataframe_upper_mass_corrected = psd_dataframe_upper_mass.iloc[:, :-1] * lambdas_mass
    psd_dataframe_upper_corrected['Cn'] = psd_dataframe_upper_corrected.iloc[:,
                                          0:(psd_dataframe_upper_corrected.shape[1])].sum(axis=1,
                                                                                          min_count=1)
    psd_dataframe_upper_mass_corrected['Cn_mass'] = psd_dataframe_upper_mass_corrected.iloc[:,
                                                    0:(psd_dataframe_upper_mass_corrected.shape[1])].sum(axis=1,
                                                                                                         min_count=1)

    psd_dataframe_upper = psd_dataframe_upper_corrected
    psd_dataframe_upper_mass = psd_dataframe_upper_mass_corrected

if aggreg_int == True and fig07 == True:
    # In fig07 we represent FidasU corrected in integrated size bin resolution, calcualted as the original lambdas multiplied by the fidasU concentr. and then integrating the size bins
    lambdas_nb, lambdas_mass, std_random_dev_nb, std_random_dev_mass, a_nb, b_nb, a_mass, b_mass = lamda_and_random_dev_calc(
        local,
        limit_lambda=False,
        aggreg_int=False)
    psd_dataframe_upper_corrected = psd_dataframe_upper.iloc[:, :-1] * lambdas_nb
    psd_dataframe_upper_mass_corrected = psd_dataframe_upper_mass.iloc[:, :-1] * lambdas_mass
    psd_dataframe_upper_corrected['Cn'] = psd_dataframe_upper_corrected.iloc[:,
                                          0:(psd_dataframe_upper_corrected.shape[1])].sum(axis=1,
                                                                                          min_count=1)
    psd_dataframe_upper_mass_corrected['Cn_mass'] = psd_dataframe_upper_mass_corrected.iloc[:,
                                                    0:(psd_dataframe_upper_mass_corrected.shape[1])].sum(axis=1,
                                                                                                         min_count=1)
    psd_dataframe_upper, psd_dataframe_lower, F_diffusive_nb, deposition_flux_nb_dry_dep, diameters_nb = aggregation_intervals(
        psd_dataframe_upper_corrected,
        psd_dataframe_lower, F_diffusive_nb, deposition_flux_nb_dry_dep, diameters, nb_group_int, last_col=True)
    psd_dataframe_upper_mass, psd_dataframe_lower_mass, F_diffusive_mass, deposition_flux_mass_dry_dep, diameters = aggregation_intervals(
        psd_dataframe_upper_mass_corrected,
        psd_dataframe_lower_mass, F_diffusive_mass, deposition_flux_mass_dry_dep, diameters, nb_group_int,
        last_col=True)
    # In case we integrate intervals we need to calculate Cn and Cn_mass otherwise it is already calculated
    psd_dataframe_upper['Cn'] = psd_dataframe_upper.iloc[:, 0:(psd_dataframe_upper.shape[1])].sum(axis=1, min_count=1)
    psd_dataframe_upper_mass['Cn_mass'] = psd_dataframe_upper_mass.iloc[:, 0:(psd_dataframe_upper_mass.shape[1])].sum(
        axis=1, min_count=1)
    psd_dataframe_lower['Cn'] = psd_dataframe_lower.iloc[:, 0:(psd_dataframe_lower.shape[1])].sum(axis=1, min_count=1)
    psd_dataframe_lower_mass['Cn_mass'] = psd_dataframe_lower_mass.iloc[:, 0:(psd_dataframe_lower_mass.shape[1])].sum(
        axis=1, min_count=1)
    F_diffusive_nb['Cn'] = F_diffusive_nb.iloc[:, 0:(F_diffusive_nb.shape[1])].sum(axis=1, min_count=1)
    F_diffusive_mass['Cn_mass'] = F_diffusive_mass.iloc[:, 0:(F_diffusive_mass.shape[1])].sum(axis=1, min_count=1)
    deposition_flux_nb_dry_dep['Cn'] = deposition_flux_nb_dry_dep.iloc[:, 0:(F_diffusive_mass.shape[1])].sum(axis=1,
                                                                                                             min_count=1)
    deposition_flux_mass_dry_dep['Cn_mass'] = deposition_flux_mass_dry_dep.iloc[:, 0:(F_diffusive_mass.shape[1])].sum(
        axis=1, min_count=1)
elif aggreg_int == True:
    # In fig08 and fig09 the uncertainty is propagated using FidasU corrected in integrated size bin resolution, calcualted as the integrated lambdas multiplied by the integrated fidasU concentr.
    # For this reason we obtain the psd_dataframe_upper in integrated size bin resolution (without correcting the lambdas)
    # We will apply the lambdas later when calculating the uncertainty
    psd_dataframe_upper, psd_dataframe_lower, F_diffusive_nb, deposition_flux_nb_dry_dep, diameters_nb = aggregation_intervals(
        psd_dataframe_upper,
        psd_dataframe_lower, F_diffusive_nb, deposition_flux_nb_dry_dep, diameters, nb_group_int, last_col=True)
    psd_dataframe_upper_mass, psd_dataframe_lower_mass, F_diffusive_mass, deposition_flux_mass_dry_dep, diameters = aggregation_intervals(
        psd_dataframe_upper_mass,
        psd_dataframe_lower_mass, F_diffusive_mass, deposition_flux_mass_dry_dep, diameters, nb_group_int,
        last_col=True)
    # In case we integrate intervals we need to calculate Cn and Cn_mass otherwise it is already calculated
    psd_dataframe_upper['Cn'] = psd_dataframe_upper.iloc[:, 0:(psd_dataframe_upper.shape[1])].sum(axis=1, min_count=1)
    psd_dataframe_upper_mass['Cn_mass'] = psd_dataframe_upper_mass.iloc[:, 0:(psd_dataframe_upper_mass.shape[1])].sum(
        axis=1, min_count=1)
    psd_dataframe_lower['Cn'] = psd_dataframe_lower.iloc[:, 0:(psd_dataframe_lower.shape[1])].sum(axis=1, min_count=1)
    psd_dataframe_lower_mass['Cn_mass'] = psd_dataframe_lower_mass.iloc[:, 0:(psd_dataframe_lower_mass.shape[1])].sum(
        axis=1, min_count=1)
    F_diffusive_nb['Cn'] = F_diffusive_nb.iloc[:, 0:(F_diffusive_nb.shape[1])].sum(axis=1, min_count=1)
    F_diffusive_mass['Cn_mass'] = F_diffusive_mass.iloc[:, 0:(F_diffusive_mass.shape[1])].sum(axis=1, min_count=1)
    deposition_flux_nb_dry_dep['Cn'] = deposition_flux_nb_dry_dep.iloc[:, 0:(F_diffusive_mass.shape[1])].sum(axis=1,
                                                                                                             min_count=1)
    deposition_flux_mass_dry_dep['Cn_mass'] = deposition_flux_mass_dry_dep.iloc[:, 0:(F_diffusive_mass.shape[1])].sum(
        axis=1, min_count=1)

if lower_limit_PSD_bin == 10:
    t = 3
elif (lower_limit_PSD_bin == 5):
    t = 2
elif (lower_limit_PSD_bin == 3) or (lower_limit_PSD_bin == 2):
    t = 1

psd_dataframe_upper.iloc[:, 0:t] = np.nan
psd_dataframe_upper_mass.iloc[:, 0:t] = np.nan
psd_dataframe_lower.iloc[:, 0:t] = np.nan
psd_dataframe_lower_mass.iloc[:, 0:t] = np.nan
F_diffusive_nb.iloc[:, 0:t] = np.nan
F_diffusive_mass.iloc[:, 0:t] = np.nan
deposition_flux_nb_dry_dep.iloc[:, 0:t] = np.nan
deposition_flux_mass_dry_dep.iloc[:, 0:t] = np.nan

# We need to recalculate Cn and Cn_mass because we have deleted the values of bins below 0.26 microns
# In case we integrate intervals we need to calculate Cn and Cn_mass otherwise it is already calculated
psd_dataframe_upper['Cn'] = psd_dataframe_upper.iloc[:, 0:(psd_dataframe_upper.shape[1]) - 1].sum(axis=1, min_count=1)
psd_dataframe_upper_mass['Cn_mass'] = psd_dataframe_upper_mass.iloc[:, 0:(psd_dataframe_upper_mass.shape[1]) - 1].sum(
    axis=1, min_count=1)
psd_dataframe_lower['Cn'] = psd_dataframe_lower.iloc[:, 0:(psd_dataframe_lower.shape[1]) - 1].sum(axis=1, min_count=1)
psd_dataframe_lower_mass['Cn_mass'] = psd_dataframe_lower_mass.iloc[:, 0:(psd_dataframe_lower_mass.shape[1]) - 1].sum(
    axis=1, min_count=1)
F_diffusive_nb['Cn'] = F_diffusive_nb.iloc[:, 0:(F_diffusive_nb.shape[1]) - 1].sum(axis=1, min_count=1)
F_diffusive_mass['Cn_mass'] = F_diffusive_mass.iloc[:, 0:(F_diffusive_mass.shape[1]) - 1].sum(axis=1, min_count=1)

################# TIME PERIODS FOR FILES FROM DATALOGGER 1 ######################
# We specify the dates to have the same timestamp in all the measurements
# interval_of_study_start = '2019-09-03 11:15:00'
interval_of_study_start = '2019-09-04 00:00:00'
# interval_of_study_end = '2019-09-29 23:45:00'
interval_of_study_end = '2019-10-01 08:00:00'
smch1_avg15min = smch1_avg15min.loc[interval_of_study_start:interval_of_study_end]
smch2_avg15min = smch2_avg15min.loc[interval_of_study_start:interval_of_study_end]
smcv_avg15min = smcv_avg15min.loc[interval_of_study_start:interval_of_study_end]
# smch1_avg15min.iloc[u_star_law.u_star_law.isna().nonzero()[0], :] = np.nan
# smch2_avg15min.iloc[u_star_law.u_star_law.isna().nonzero()[0], :] = np.nan
# u_star_law.iloc[smch1_avg15min.smch1.isna().nonzero()[0], :] = np.nan
t_avg15min = t_avg15min.loc[interval_of_study_start:interval_of_study_end]
p_avg15min = p_avg15min.loc[interval_of_study_start:interval_of_study_end]
t005_avg15min = t005_avg15min.loc[interval_of_study_start:interval_of_study_end]
rh005_avg15min = rh005_avg15min.loc[interval_of_study_start:interval_of_study_end]
wspd_avg15min = wspd_avg15min.loc[interval_of_study_start:interval_of_study_end]
sdir_avg15min = sdir_avg15min.loc[interval_of_study_start:interval_of_study_end]
u_star_law = u_star_law.loc[interval_of_study_start:interval_of_study_end]
z0_law = z0_law.loc[interval_of_study_start:interval_of_study_end]
hfx_law = hfx_law.loc[interval_of_study_start:interval_of_study_end]
zeta_law = zeta_law.loc[interval_of_study_start:interval_of_study_end]
Q_avg15min = Q_avg15min.loc[interval_of_study_start:interval_of_study_end]
# We have less values of Q because data finish on 29sept at 23:45h so we add nans until 1oct 8h
Q_avg15min = Q_avg15min.reindex(
    pd.date_range(start=u_star_law.index[0], end=u_star_law.index[-1],
                  freq='900s'))  # Filling the gaps with NaN
psd_dataframe_upper_mass = psd_dataframe_upper_mass.loc[interval_of_study_start:interval_of_study_end]
psd_dataframe_lower_mass = psd_dataframe_lower_mass.loc[interval_of_study_start:interval_of_study_end]
F_diffusive_nb = F_diffusive_nb.loc[interval_of_study_start:interval_of_study_end]
F_diffusive_mass = F_diffusive_mass.loc[interval_of_study_start:interval_of_study_end]
# F_diffusive_nb_without_heavy_correction =F_diffusive_nb_without_heavy_correction.loc[interval_of_study_start:interval_of_study_end]
# F_diffusive_mass_without_heavy_correction = F_diffusive_mass_without_heavy_correction.loc[interval_of_study_start:interval_of_study_end]
sandblasting_eff = pd.DataFrame((F_diffusive_mass.Cn_mass / 10 ** (9)) / (Q_avg15min.Q_santri4_bf))
sandblasting_eff.iloc[(np.where(sandblasting_eff < 0))[0]] = np.nan

dlogd = [(math.log(diameters.diam_max.iloc[idx] * pow(10, -6)) - math.log(diameters.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters))]

# We create new sectors of wind direction only two directions
limits_sectors = [((sdir_avg15min.sdir02 >= 330) & (sdir_avg15min.sdir02 <= 360)) |
                  ((sdir_avg15min.sdir02 >= 0) & (sdir_avg15min.sdir02 < 150)),
                  ((sdir_avg15min.sdir02 >= 150) & (sdir_avg15min.sdir02 < 330))]
limits_sectors_labels = [
    '((sdir_avg15min.sdir02 >= 330) & (sdir_avg15min.sdir02 <= 360))|((sdir_avg15min.sdir02 >= 0) & (sdir_avg15min.sdir02 < 150))',
    '((sdir_avg15min.sdir02 >= 150) & (sdir_avg15min.sdir02 < 330))']

if fig0809 == True or fig_ratio_dry_dep_diff == True:
    if correction_fidasU == True:
        # We first correct the systematic deviation of the upper fidas and only propagate the random uncertainty
        # this is for calculating the parameter of correction during the intercomparison period
        lambdas_nb, lambdas_mass, std_random_dev_nb, std_random_dev_mass, a_nb, b_nb, a_mass, b_mass = lamda_and_random_dev_calc(
            local, limit_lambda=False, aggreg_int=True)

        psd_dataframe_upper_corrected = psd_dataframe_upper.iloc[:, :-1] * lambdas_nb
        psd_dataframe_upper_mass_corrected = psd_dataframe_upper_mass.iloc[:, :-1] * lambdas_mass

        if sigma_by_mass == True:
            # one_sigma_upper_corrected=a_nb*psd_dataframe_upper_corrected*psd_dataframe_upper_corrected**b_nb #Here we account only for 1 sigma
            one_sigma_upper_corrected = a_nb * psd_dataframe_upper_corrected * psd_dataframe_upper_corrected ** b_nb  # to account for 95% uncertainty we have to use 2 times sigma
            rho = 2.5 * pow(10, 12)  # dust density=2.5g/cm³=2.5*10¹2 microgramos/m³
            one_sigma_upper_mass_corrected = pd.DataFrame()
            for idx, i in enumerate(diameters.diam_mean):
                one_sigma_upper_mass_corrected[idx] = (one_sigma_upper_corrected.iloc[:, idx]).apply(
                    lambda x: x * math.pi * rho * (1 / 6) * ((i * pow(10, -6)) ** 3))
        else:
            one_sigma_upper_corrected = 1 * np.array(
                std_random_dev_nb) * psd_dataframe_upper_corrected  # to account for 95% uncertainty we have to use 2 times sigma
            one_sigma_upper_mass_corrected = 1 * np.array(
                std_random_dev_mass) * psd_dataframe_upper_mass_corrected  # to account for 95% uncertainty we have to use 2 times sigma

        flux_uncert_nb = [cte_uncert.iloc[:, 0:one_sigma_upper_corrected.shape[1]] * one_sigma_upper_corrected]
        flux_uncert_mass = [
            cte_uncert.iloc[:, 0:one_sigma_upper_mass_corrected.shape[1]] * one_sigma_upper_mass_corrected]
    else:
        lambdas_nb, lambdas_mass, std_random_dev_nb, std_random_dev_mass = lamda_and_random_dev_calc(local,
                                                                                                     limit_lambda=False,
                                                                                                     aggreg_int=True)
        sigma_syst_concent_nb = 0.95 * abs(1 - np.array(lambdas_nb)) * psd_dataframe_upper.iloc[:, :-1]
        sigma_syst_concent_mass = 0.95 * abs(1 - np.array(lambdas_mass)) * psd_dataframe_upper_mass.iloc[:, :-1]

        sigma_syst_nb = cte_uncert.iloc[:, 0:sigma_syst_concent_nb.shape[1]] * sigma_syst_concent_nb
        sigma_syst_mass = cte_uncert.iloc[:, 0:sigma_syst_concent_mass.shape[1]] * sigma_syst_concent_mass

        one_sigma_upper = 1 * np.array(
            std_random_dev_nb) * psd_dataframe_upper.iloc[:,
                                 :-1]  # to account for 95% uncertainty we have to use 2 times sigma
        one_sigma_upper_mass = 1 * np.array(
            std_random_dev_mass) * psd_dataframe_upper_mass.iloc[:,
                                   :-1]  # to account for 95% uncertainty we have to use 2 times sigma

        sigma_rand_nb = cte_uncert.iloc[:, 0:one_sigma_upper.shape[1]] * one_sigma_upper
        sigma_rand_mass = cte_uncert.iloc[:, 0:one_sigma_upper_mass.shape[1]] * one_sigma_upper_mass

        flux_uncert_nb = [sigma_rand_nb, sigma_syst_nb]
        flux_uncert_mass = [sigma_rand_mass, sigma_syst_mass]


def mean_diff_flux(correction_heavy_1,correction_fidasU,dlogd,lower_limit_PSD_bin,flux_uncer,flux_uncert_mas,F_diffusive_n,F_diffusive_mas,limits_sectors, u_star_law,type_val,norm_as_fidas):

    #if norm_as_fidas=True we select only the PSD in which all the bins from 0.421 microns are positive
    # also, for normalization we normalize first each PSD and then we calculate the mean

    #if norm_as_fidas=False we normalize the mean of the PSD. We have two methods, one using positive and neg values
    # or only using positive values in each bin for the mean

    #type_val can be 'all' or 'positive'
    #type_val=all means we use positive and neg values for the mean
    #type_val=positive means we use only positive values for the mean

    #haboob on 6th Sept
    #6/9 16:00h u*=0.59
    #6/9 16:15h u*=0.49
    #6/9 16:30h u*=0.424
    #26/9 15:15h u*=0.426
    #In order to isolate the PSD of the haboob we change artificially the u* of 6/9 16:30h
    #but this does not have an effect on the other figures
    u_star_la = copy.deepcopy(u_star_law)
    u_star_la.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00'] = np.nan
    u_star_la.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] = np.nan

    u_star_law_haboob6sept= copy.deepcopy(u_star_law)
    u_star_law_haboob6sept.loc['2019-09-04 00:00:00+00:00':'2019-09-06 15:30:00+00:00'] = np.nan
    u_star_law_haboob6sept.loc['2019-09-06 18:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    u_star_law_haboob4sept = copy.deepcopy(u_star_law)
    u_star_law_haboob4sept.loc['2019-09-04 00:00:00+00:00':'2019-09-04 19:00:00+00:00'] = np.nan
    u_star_law_haboob4sept.loc['2019-09-04 22:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan


    #We create intervals of friction velocity
    u_star_la['intervals'] = pd.cut(u_star_la.u_star_law,
                                     bins=[0, 0.05, 0.1, 0.15, 0.20, 0.25, 0.30, 0.35, 0.43]).astype(str)
    u_star_law_haboob6sept['intervals'] = pd.cut(u_star_law_haboob6sept.u_star_law,
                                     bins=[0.30, 0.35, 0.43, 0.60]).astype(str)
    u_star_law_haboob4sept['intervals'] = pd.cut(u_star_law_haboob4sept.u_star_law,
                                     bins=[0.20, 0.2728, 0.31,0.35]).astype(str)

    def timestamps_friction_vel_intervals(u_star_law):
        index_0_005 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.0, 0.05]')[0], 0].index
        index_005_01 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.05, 0.1]')[0], 0].index
        index_01_015 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.1, 0.15]')[0], 0].index
        index_015_02 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.15, 0.2]')[0], 0].index
        index_020_025 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.2, 0.25]')[0], 0].index
        index_025_030 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.25, 0.3]')[0], 0].index
        index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.3, 0.35]')[0], 0].index
        index_035_043 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.35, 0.43]')[0], 0].index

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

    indexes_timestamps = timestamps_friction_vel_intervals(u_star_la)

    def timestamps_friction_vel_intervalshaboob6sept(u_star_law):
        index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.3, 0.35]')[0], 0].index
        index_035_043 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.35, 0.43]')[0], 0].index
        index_043_060 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.43, 0.6]')[0], 0].index
        # We join in a list of list all the timesteps
        indexes_timestamps = []
        indexes_timestamps.append([index_030_035])
        indexes_timestamps.append([index_035_043])
        indexes_timestamps.append([index_043_060])
        return indexes_timestamps

    indexes_timestamps6sept = timestamps_friction_vel_intervalshaboob6sept(u_star_law_haboob6sept)

    def timestamps_friction_vel_intervalshaboob4sept(u_star_law):
        index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.2, 0.273]')[0], 0].index
        index_035_043 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.273, 0.31]')[0], 0].index
        index_043_060 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.31, 0.35]')[0], 0].index
        # We join in a list of list all the timesteps
        indexes_timestamps = []
        indexes_timestamps.append([index_030_035])
        indexes_timestamps.append([index_035_043])
        indexes_timestamps.append([index_043_060])
        return indexes_timestamps

    indexes_timestamps4sept = timestamps_friction_vel_intervalshaboob4sept(u_star_law_haboob4sept)

    F_diffusive_nb = copy.deepcopy(F_diffusive_n)
    F_diffusive_mass = copy.deepcopy(F_diffusive_mas)
    flux_uncert = copy.deepcopy(flux_uncer)
    correction_heavy_1m=copy.deepcopy(correction_heavy_1)
    flux_random_uncert=flux_uncert[0]
    flux_uncert_mass = copy.deepcopy(flux_uncert_mas)
    flux_random_uncert_mass=flux_uncert_mass[0]

    percent_uncert=flux_random_uncert/F_diffusive_nb.iloc[:,:-1]
    percent_uncert_mass = flux_random_uncert_mass / F_diffusive_mass.iloc[:,:-1]
    F_diffusive_wd_u_star_dlogd1, F_diffusive_dlogd_norm1, s_e_dlogd1, s_e_dlogd_norm1, nb_samples_used = PSD_mean(
        F_diffusive_nb, dlogd, '', '', only_normalization=True, last_col=True,
        lower_limit_PSD=False, upper_limit_PSD=False)
    F_diffusive_mass_wd_u_star_dlogd1, F_diffusive_mass_dlogd_norm1, s_e_dlogd1, s_e_dlogd_norm1, nb_samples_used = PSD_mean(
        F_diffusive_mass, dlogd, '', '', only_normalization=True, last_col=True,
        lower_limit_PSD=False, upper_limit_PSD=False)
    flux_random_uncert_norm=percent_uncert*F_diffusive_dlogd_norm1
    flux_random_uncert_mass_norm = percent_uncert_mass * F_diffusive_mass_dlogd_norm1

    if norm_as_fidas==True:
        # Diffusive flux per wind direction
        #We want to keep only the PSD which contains positive values in the whole PSD starting from 0.43 microns
        #from 0.42170 microns (first interval) not grouping
        #Due to the integration of intervals sometimes the vertical flux in number is positive but in mass is negative
        #as mass is porpotional to radius³
        #for this reason we filter these values:
        F_diffusive_nb.loc[F_diffusive_mass[(F_diffusive_mass.iloc[:,lower_limit_PSD_bin:] <= 0).any(axis=1)].index]=np.nan
        F_diffusive_mass.loc[F_diffusive_nb[(F_diffusive_nb.iloc[:,lower_limit_PSD_bin:] <= 0).any(axis=1)].index]=np.nan
        #we filter the rest of the negative values
        F_diffusive_nb.loc[F_diffusive_nb[(F_diffusive_nb.iloc[:,lower_limit_PSD_bin:] <= 0).any(axis=1)].index]=np.nan
        F_diffusive_mass.loc[F_diffusive_mass[(F_diffusive_mass.iloc[:,lower_limit_PSD_bin:] <= 0).any(axis=1)].index]=np.nan

    flux_random_uncert.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0],:] = np.nan
    flux_random_uncert_mass.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
    flux_random_uncert_norm.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0],:] = np.nan
    flux_random_uncert_mass_norm.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
    correction_heavy_1m.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
    u_star_la.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
    u_star_law_haboob4sept.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
    u_star_law_haboob6sept.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0], :] = np.nan

    F_diffusive_nb_haboob6sept = copy.deepcopy(F_diffusive_nb)
    F_diffusive_nb_haboob6sept.loc['2019-09-04 00:00:00+00:00':'2019-09-06 15:30:00+00:00']=np.nan
    F_diffusive_nb_haboob6sept.loc['2019-09-06 18:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    flux_random_uncert_nb_haboob6sept = copy.deepcopy(flux_random_uncert)
    flux_random_uncert_nb_haboob6sept.loc['2019-09-04 00:00:00+00:00':'2019-09-06 15:30:00+00:00']=np.nan
    flux_random_uncert_nb_haboob6sept.loc['2019-09-06 18:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    flux_random_uncert_nb_norm_haboob6sept = copy.deepcopy(flux_random_uncert_norm)
    flux_random_uncert_nb_norm_haboob6sept.loc['2019-09-04 00:00:00+00:00':'2019-09-06 15:30:00+00:00']=np.nan
    flux_random_uncert_nb_norm_haboob6sept.loc['2019-09-06 18:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    F_diffusive_nb_haboob4sept= copy.deepcopy(F_diffusive_nb)
    F_diffusive_nb_haboob4sept.loc['2019-09-04 00:00:00+00:00':'2019-09-04 19:00:00+00:00'] = np.nan
    F_diffusive_nb_haboob4sept.loc['2019-09-04 22:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    flux_random_uncert_nb_haboob4sept= copy.deepcopy(flux_random_uncert)
    flux_random_uncert_nb_haboob4sept.loc['2019-09-04 00:00:00+00:00':'2019-09-04 19:00:00+00:00'] = np.nan
    flux_random_uncert_nb_haboob4sept.loc['2019-09-04 22:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    flux_random_uncert_nb_norm_haboob4sept= copy.deepcopy(flux_random_uncert_norm)
    flux_random_uncert_nb_norm_haboob4sept.loc['2019-09-04 00:00:00+00:00':'2019-09-04 19:00:00+00:00'] = np.nan
    flux_random_uncert_nb_norm_haboob4sept.loc['2019-09-04 22:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    F_diffusive_nb.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']=np.nan
    F_diffusive_nb.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] =np.nan
    flux_random_uncert.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']=np.nan
    flux_random_uncert.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] =np.nan
    flux_random_uncert_norm.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']=np.nan
    flux_random_uncert_norm.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] =np.nan

    F_diffusive_mass_haboob6sept = copy.deepcopy(F_diffusive_mass)
    F_diffusive_mass_haboob6sept.loc['2019-09-04 00:00:00+00:00':'2019-09-06 15:30:00+00:00']=np.nan
    F_diffusive_mass_haboob6sept.loc['2019-09-06 18:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    flux_random_uncert_mass_haboob6sept = copy.deepcopy(flux_random_uncert_mass)
    flux_random_uncert_mass_haboob6sept.loc['2019-09-04 00:00:00+00:00':'2019-09-06 15:30:00+00:00']=np.nan
    flux_random_uncert_mass_haboob6sept.loc['2019-09-06 18:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    flux_random_uncert_mass_norm_haboob6sept = copy.deepcopy(flux_random_uncert_mass_norm)
    flux_random_uncert_mass_norm_haboob6sept.loc['2019-09-04 00:00:00+00:00':'2019-09-06 15:30:00+00:00']=np.nan
    flux_random_uncert_mass_norm_haboob6sept.loc['2019-09-06 18:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan


    F_diffusive_mass_haboob4sept= copy.deepcopy(F_diffusive_mass)
    F_diffusive_mass_haboob4sept.loc['2019-09-04 00:00:00+00:00':'2019-09-04 19:00:00+00:00'] = np.nan
    F_diffusive_mass_haboob4sept.loc['2019-09-04 22:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    flux_random_uncert_mass_haboob4sept= copy.deepcopy(flux_random_uncert_mass)
    flux_random_uncert_mass_haboob4sept.loc['2019-09-04 00:00:00+00:00':'2019-09-04 19:00:00+00:00'] = np.nan
    flux_random_uncert_mass_haboob4sept.loc['2019-09-04 22:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    flux_random_uncert_mass_norm_haboob4sept= copy.deepcopy(flux_random_uncert_mass_norm)
    flux_random_uncert_mass_norm_haboob4sept.loc['2019-09-04 00:00:00+00:00':'2019-09-04 19:00:00+00:00'] = np.nan
    flux_random_uncert_mass_norm_haboob4sept.loc['2019-09-04 22:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    F_diffusive_mass.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']=np.nan
    F_diffusive_mass.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] =np.nan
    flux_random_uncert_mass.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']=np.nan
    flux_random_uncert_mass.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] =np.nan
    flux_random_uncert_mass_norm.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']=np.nan
    flux_random_uncert_mass_norm.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] =np.nan

    if correction_fidasU==False:
        flux_syst_uncert = flux_uncert[1]
        flux_syst_uncert_mass = flux_uncert_mass[1]
        flux_syst_uncert.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
        flux_syst_uncert_mass.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0], :] = np.nan

        flux_syst_uncert_nb_haboob6sept = copy.deepcopy(flux_syst_uncert)
        flux_syst_uncert_nb_haboob6sept.loc['2019-09-04 00:00:00+00:00':'2019-09-06 15:30:00+00:00'] = np.nan
        flux_syst_uncert_nb_haboob6sept.loc['2019-09-06 18:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

        flux_syst_uncert_nb_haboob4sept = copy.deepcopy(flux_syst_uncert)
        flux_syst_uncert_nb_haboob4sept.loc['2019-09-04 00:00:00+00:00':'2019-09-04 19:00:00+00:00'] = np.nan
        flux_syst_uncert_nb_haboob4sept.loc['2019-09-04 22:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

        flux_syst_uncert.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00'] = np.nan
        flux_syst_uncert.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] = np.nan

        flux_syst_uncert_mass_haboob6sept = copy.deepcopy(flux_syst_uncert_mass)
        flux_syst_uncert_mass_haboob6sept.loc['2019-09-04 00:00:00+00:00':'2019-09-06 15:30:00+00:00'] = np.nan
        flux_syst_uncert_mass_haboob6sept.loc['2019-09-06 18:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

        flux_syst_uncert_mass_haboob4sept = copy.deepcopy(flux_syst_uncert_mass)
        flux_syst_uncert_mass_haboob4sept.loc['2019-09-04 00:00:00+00:00':'2019-09-04 19:00:00+00:00'] = np.nan
        flux_syst_uncert_mass_haboob4sept.loc['2019-09-04 22:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

        flux_syst_uncert_mass.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00'] = np.nan
        flux_syst_uncert_mass.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] = np.nan

    #whole campaign
    F_diffusive_nb_wd, F_diffusive_nb_wd_dlogd, F_diffusive_nb_wd_dlogd_norm, F_diffusive_mass_wd, F_diffusive_mass_wd_dlogd, F_diffusive_mass_wd_dlogd_norm = psd_classified_per_wd(F_diffusive_nb, F_diffusive_mass, sdir_avg15min, limits_sectors, dlogd, '','', only_normalization=True,last_col=True,lower_limit_PSD=False,upper_limit_PSD=False)
    flux_random_uncert_nb_wd=variable_classified_per_wd(flux_random_uncert, sdir_avg15min, limits_sectors)
    flux_random_uncert_mass_wd=variable_classified_per_wd(flux_random_uncert_mass, sdir_avg15min, limits_sectors)
    flux_random_uncert_nb_norm_wd=variable_classified_per_wd(flux_random_uncert_norm, sdir_avg15min, limits_sectors)
    flux_random_uncert_mass_norm_wd=variable_classified_per_wd(flux_random_uncert_mass_norm, sdir_avg15min, limits_sectors)

    #haboob 4th sept
    F_diffusive_nb_wd_4, F_diffusive_nb_wd_dlogd_4, F_diffusive_nb_wd_dlogd_norm_4, F_diffusive_mass_wd_4, F_diffusive_mass_wd_dlogd_4, F_diffusive_mass_wd_dlogd_norm_4 = psd_classified_per_wd(
        F_diffusive_nb_haboob4sept, F_diffusive_mass_haboob4sept, sdir_avg15min, limits_sectors, dlogd, '', '', only_normalization=True,
        last_col=True, lower_limit_PSD=False, upper_limit_PSD=False)
    flux_random_uncert_nb_wd_4=variable_classified_per_wd(flux_random_uncert_nb_haboob4sept, sdir_avg15min, limits_sectors)
    flux_random_uncert_mass_wd_4=variable_classified_per_wd(flux_random_uncert_mass_haboob4sept, sdir_avg15min, limits_sectors)
    flux_random_uncert_nb_norm_wd_4=variable_classified_per_wd(flux_random_uncert_nb_norm_haboob4sept, sdir_avg15min, limits_sectors)
    flux_random_uncert_mass_norm_wd_4=variable_classified_per_wd(flux_random_uncert_mass_norm_haboob4sept, sdir_avg15min, limits_sectors)

    #haboob 6th sept
    F_diffusive_nb_wd_6, F_diffusive_nb_wd_dlogd_6, F_diffusive_nb_wd_dlogd_norm_6, F_diffusive_mass_wd_6, F_diffusive_mass_wd_dlogd_6, F_diffusive_mass_wd_dlogd_norm_6 = psd_classified_per_wd(
        F_diffusive_nb_haboob6sept, F_diffusive_mass_haboob6sept, sdir_avg15min, limits_sectors, dlogd, '', '', only_normalization=True,
        last_col=True, lower_limit_PSD=False, upper_limit_PSD=False)
    flux_random_uncert_nb_wd_6=variable_classified_per_wd(flux_random_uncert_nb_haboob6sept, sdir_avg15min, limits_sectors)
    flux_random_uncert_mass_wd_6=variable_classified_per_wd(flux_random_uncert_mass_haboob6sept, sdir_avg15min, limits_sectors)
    flux_random_uncert_nb_norm_wd_6=variable_classified_per_wd(flux_random_uncert_nb_norm_haboob6sept, sdir_avg15min, limits_sectors)
    flux_random_uncert_mass_norm_wd_6=variable_classified_per_wd(flux_random_uncert_mass_norm_haboob6sept, sdir_avg15min, limits_sectors)

    if correction_fidasU==False:
        flux_syst_uncert_nb_wd = variable_classified_per_wd(flux_syst_uncert, sdir_avg15min, limits_sectors)
        flux_syst_uncert_mass_wd = variable_classified_per_wd(flux_syst_uncert_mass, sdir_avg15min,
                                                                limits_sectors)
        flux_syst_uncert_nb_wd_4 = variable_classified_per_wd(flux_syst_uncert_nb_haboob4sept, sdir_avg15min,
                                                                limits_sectors)
        flux_syst_uncert_mass_wd_4 = variable_classified_per_wd(flux_syst_uncert_mass_haboob4sept,
                                                                  sdir_avg15min, limits_sectors)
        flux_syst_uncert_nb_wd_6=variable_classified_per_wd(flux_syst_uncert_nb_haboob6sept, sdir_avg15min, limits_sectors)
        flux_syst_uncert_mass_wd_6=variable_classified_per_wd(flux_syst_uncert_mass_haboob6sept, sdir_avg15min, limits_sectors)

    #We remove the finner mode to normalize the PSD
    #F_diffusive_nb_wd, F_diffusive_nb_wd_dlogd_lim, F_diffusive_nb_wd_dlogd_norm_lim, F_diffusive_mass_wd, F_diffusive_mass_wd_dlogd_lim, F_diffusive_mass_wd_dlogd_norm_lim=psd_classified_per_wd(F_diffusive_nb,F_diffusive_mass,sdir_avg15min,limits_sectors,dlogd,lower_limit_PSD_bin,'',only_normalization=True,last_col=True,lower_limit_PSD=True,upper_limit_PSD=False)

    # We remove the finner mode and cut in 10 microns to normalize the PSD
    #F_diffusive_nb_wd, F_diffusive_nb_wd_dlogd_lim, F_diffusive_nb_wd_dlogd_norm_lim, F_diffusive_mass_wd, F_diffusive_mass_wd_dlogd_lim, F_diffusive_mass_wd_dlogd_norm_lim=psd_classified_per_wd(F_diffusive_nb,F_diffusive_mass,sdir_avg15min,limits_sectors,dlogd,lower_limit_PSD_bin,upper_limit_PSD_bin,only_normalization=True,last_col=True,lower_limit_PSD=True,upper_limit_PSD=True)


    ######## F_diffusive per wind direction and per u_star ###########
    #First we separate data according to wind direction and u_star
    #whole campaign
    F_diffusive_nb_wd_u_star, F_diffusive_mass_wd_u_star = psd_per_wind_direction_per_u_star_or_zeta(F_diffusive_nb_wd, F_diffusive_mass_wd, indexes_timestamps, limits_sectors)
    flux_random_uncert_nb_wd_u_star=variable_classified_per_wd_per_interval_ustar(flux_random_uncert_nb_wd, limits_sectors, indexes_timestamps)
    flux_random_uncert_mass_wd_u_star=variable_classified_per_wd_per_interval_ustar(flux_random_uncert_mass_wd, limits_sectors, indexes_timestamps)
    flux_random_uncert_nb_norm_wd_u_star=variable_classified_per_wd_per_interval_ustar(flux_random_uncert_nb_norm_wd, limits_sectors, indexes_timestamps)
    flux_random_uncert_mass_norm_wd_u_star=variable_classified_per_wd_per_interval_ustar(flux_random_uncert_mass_norm_wd, limits_sectors, indexes_timestamps)

    #haboob 4th sept
    F_diffusive_nb_wd_u_star_4, F_diffusive_mass_wd_u_star_4 = psd_per_wind_direction_per_u_star_or_zeta(F_diffusive_nb_wd_4, F_diffusive_mass_wd_4, indexes_timestamps4sept, limits_sectors)
    flux_random_uncert_nb_wd_u_star_4=variable_classified_per_wd_per_interval_ustar(flux_random_uncert_nb_wd_4, limits_sectors, indexes_timestamps4sept)
    flux_random_uncert_mass_wd_u_star_4=variable_classified_per_wd_per_interval_ustar(flux_random_uncert_mass_wd_4, limits_sectors, indexes_timestamps4sept)
    flux_random_uncert_nb_norm_wd_u_star_4=variable_classified_per_wd_per_interval_ustar(flux_random_uncert_nb_norm_wd_4, limits_sectors, indexes_timestamps4sept)
    flux_random_uncert_mass_norm_wd_u_star_4=variable_classified_per_wd_per_interval_ustar(flux_random_uncert_mass_norm_wd_4, limits_sectors, indexes_timestamps4sept)

    #haboob 6th sept
    F_diffusive_nb_wd_u_star_6, F_diffusive_mass_wd_u_star_6 = psd_per_wind_direction_per_u_star_or_zeta(F_diffusive_nb_wd_6, F_diffusive_mass_wd_6, indexes_timestamps6sept, limits_sectors)
    flux_random_uncert_nb_wd_u_star_6=variable_classified_per_wd_per_interval_ustar(flux_random_uncert_nb_wd_6, limits_sectors, indexes_timestamps6sept)
    flux_random_uncert_mass_wd_u_star_6=variable_classified_per_wd_per_interval_ustar(flux_random_uncert_mass_wd_6, limits_sectors, indexes_timestamps6sept)
    flux_random_uncert_nb_norm_wd_u_star_6=variable_classified_per_wd_per_interval_ustar(flux_random_uncert_nb_norm_wd_6, limits_sectors, indexes_timestamps6sept)
    flux_random_uncert_mass_norm_wd_u_star_6=variable_classified_per_wd_per_interval_ustar(flux_random_uncert_mass_norm_wd_6, limits_sectors, indexes_timestamps6sept)

    # F_diffusive_dlogd per wind direction and per u_star
    #F_diffusive_nb_wd_u_star_dlogd, F_diffusive_mass_wd_u_star_dlogd = psd_per_wind_direction_per_u_star_or_zeta(
    #    F_diffusive_nb_wd_dlogd, F_diffusive_mass_wd_dlogd, indexes_timestamps, limits_sectors)
    if correction_fidasU==False:
        flux_syst_uncert_nb_wd_u_star = variable_classified_per_wd_per_interval_ustar(flux_syst_uncert_nb_wd,
                                                                                        limits_sectors,
                                                                                        indexes_timestamps)
        flux_syst_uncert_mass_wd_u_star = variable_classified_per_wd_per_interval_ustar(
            flux_syst_uncert_mass_wd, limits_sectors, indexes_timestamps)

        flux_syst_uncert_nb_wd_u_star_4 = variable_classified_per_wd_per_interval_ustar(
            flux_syst_uncert_nb_wd_4, limits_sectors, indexes_timestamps4sept)
        flux_syst_uncert_mass_wd_u_star_4 = variable_classified_per_wd_per_interval_ustar(
            flux_syst_uncert_mass_wd_4, limits_sectors, indexes_timestamps4sept)

        flux_syst_uncert_nb_wd_u_star_6=variable_classified_per_wd_per_interval_ustar(flux_syst_uncert_nb_wd_6, limits_sectors, indexes_timestamps6sept)
        flux_syst_uncert_mass_wd_u_star_6=variable_classified_per_wd_per_interval_ustar(flux_syst_uncert_mass_wd_6, limits_sectors, indexes_timestamps6sept)

    if norm_as_fidas==False:
        # We calculate the mean PSD of diffusive flux per wd and u_star taking into account all values in each bin
        F_diffusive_nb_wd_u_star_avg_dlogd, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim,se_F_diffusive_nb_wd_u_star_avg_dlogd,se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim,nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd = flux_wd_u_star_or_zeta_avg(
            F_diffusive_nb_wd_u_star, dlogd, lower_limit_PSD_bin,'', limits_sectors, indexes_timestamps, type_val, only_normalization=False,last_col=True,lower_limit_PSD=True,upper_limit_PSD=False)
        F_diffusive_mass_wd_u_star_avg_dlogd, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim,se_F_diffusive_mass_wd_u_star_avg_dlogd,se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim,nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd = flux_wd_u_star_or_zeta_avg(
            F_diffusive_mass_wd_u_star, dlogd, lower_limit_PSD_bin,'', limits_sectors, indexes_timestamps, type_val, only_normalization=False,last_col=True,lower_limit_PSD=True,upper_limit_PSD=False)
    else:

        # We first normalize each PSD per timestamp and then we do the mean and calculate the mean normalized PSD
        #Then we calculate the mean per wind direction and u_star normalizing with the finner mode and without it
        #but first we delete all the PSD in which the total amount of particles is negative
        #def filter_neg_val(F_diffusive_nb_wd_u_star):
        #    for i in range(len(F_diffusive_nb_wd_u_star)):
        #        for j in range(len(F_diffusive_nb_wd_u_star[i])):
        #            F_diffusive_nb_wd_u_star[i][j][F_diffusive_nb_wd_u_star[i][j].Cn < 0]=np.nan
        #    return F_diffusive_nb_wd_u_star

        #F_diffusive_nb_wd_u_star=filter_neg_val(F_diffusive_nb_wd_u_star)
        #whole campaign
        F_diffusive_nb_wd_u_star_avg_dlogd,F_diffusive_nb_wd_u_star_avg_dlogd_norm,F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim,se_F_diffusive_nb_wd_u_star_avg_dlogd,se_F_diffusive_nb_wd_u_star_avg_dlogd_norm,se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim,nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd=psd_wd_u_star_or_zeta_avg(F_diffusive_nb_wd_u_star,dlogd,lower_limit_PSD_bin,'',limits_sectors,indexes_timestamps,upper_limit_PSD=False)
        F_diffusive_mass_wd_u_star_avg_dlogd,F_diffusive_mass_wd_u_star_avg_dlogd_norm,F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim,se_F_diffusive_mass_wd_u_star_avg_dlogd,se_F_diffusive_mass_wd_u_star_avg_dlogd_norm,se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim,nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd=psd_wd_u_star_or_zeta_avg(F_diffusive_mass_wd_u_star,dlogd,lower_limit_PSD_bin,'',limits_sectors,indexes_timestamps,upper_limit_PSD=False)
        #flux_random_uncert_nb_wd_u_star_avg_dlogd, flux_random_uncert_mass_wd_u_star_avg_dlogd,flux_random_uncert_nb_wd_u_star_avg_dlogd_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_norm, nb_samples_unc = flux_uncert_wd_u_star_avg(
        #    flux_random_uncert_nb_wd_u_star,flux_random_uncert_mass_wd_u_star, limits_sectors, indexes_timestamps,dlogd)
        #flux_random_uncert_nb_wd_u_star_avg_dlogd, flux_random_uncert_mass_wd_u_star_avg_dlogd,nb_samples_unc = flux_uncert_wd_u_star_avg2(
        #    flux_random_uncert_nb_wd_u_star,flux_random_uncert_mass_wd_u_star, limits_sectors, indexes_timestamps,dlogd)
        #flux_random_uncert_nb_wd_u_star_avg_dlogd_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_norm=flux_uncert_wd_u_star_avg_norm(flux_random_uncert_nb_wd_u_star_avg_dlogd,flux_random_uncert_mass_wd_u_star_avg_dlogd,F_diffusive_nb_wd_u_star_avg_dlogd,F_diffusive_mass_wd_u_star_avg_dlogd,F_diffusive_nb_wd_u_star_avg_dlogd_norm,F_diffusive_mass_wd_u_star_avg_dlogd_norm)
        flux_random_uncert_nb_wd_u_star_avg_dlogd, flux_random_uncert_mass_wd_u_star_avg_dlogd,flux_random_uncert_nb_wd_u_star_avg_dlogd_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_norm, nb_samples_unc=flux_uncert_wd_u_star_avg_with_norm(
            flux_random_uncert_nb_wd_u_star, flux_random_uncert_nb_norm_wd_u_star,
                                            flux_random_uncert_mass_wd_u_star, flux_random_uncert_mass_norm_wd_u_star,
                                            limits_sectors, indexes_timestamps, dlogd)

        #haboob 4th sept
        F_diffusive_nb_wd_u_star_avg_dlogd_4, F_diffusive_nb_wd_u_star_avg_dlogd_norm_4, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4, se_F_diffusive_nb_wd_u_star_avg_dlogd_4, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_4, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_4 = psd_wd_u_star_or_zeta_avg(
            F_diffusive_nb_wd_u_star_4, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps4sept,
            upper_limit_PSD=False)
        F_diffusive_mass_wd_u_star_avg_dlogd_4, F_diffusive_mass_wd_u_star_avg_dlogd_norm_4, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4, se_F_diffusive_mass_wd_u_star_avg_dlogd_4, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_4, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_4 = psd_wd_u_star_or_zeta_avg(
            F_diffusive_mass_wd_u_star_4, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps4sept,
            upper_limit_PSD=False)
        #flux_random_uncert_nb_wd_u_star_avg_dlogd_4, flux_random_uncert_mass_wd_u_star_avg_dlogd_4,flux_random_uncert_nb_wd_u_star_avg_dlogd_4_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_4_norm, nb_samples_4 = flux_uncert_wd_u_star_avg(
        #    flux_random_uncert_nb_wd_u_star_4,flux_random_uncert_mass_wd_u_star_4, limits_sectors, indexes_timestamps4sept,dlogd)
        #flux_random_uncert_nb_wd_u_star_avg_dlogd_4, flux_random_uncert_mass_wd_u_star_avg_dlogd_4, nb_samples_4 = flux_uncert_wd_u_star_avg2(
        #    flux_random_uncert_nb_wd_u_star_4,flux_random_uncert_mass_wd_u_star_4, limits_sectors, indexes_timestamps4sept,dlogd)
        #flux_random_uncert_nb_wd_u_star_avg_dlogd_4_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_4_norm=flux_uncert_wd_u_star_avg_norm(flux_random_uncert_nb_wd_u_star_avg_dlogd_4,flux_random_uncert_mass_wd_u_star_avg_dlogd_4,F_diffusive_nb_wd_u_star_avg_dlogd_4,F_diffusive_mass_wd_u_star_avg_dlogd_4,F_diffusive_nb_wd_u_star_avg_dlogd_norm_4,F_diffusive_mass_wd_u_star_avg_dlogd_norm_4)
        flux_random_uncert_nb_wd_u_star_avg_dlogd_4, flux_random_uncert_mass_wd_u_star_avg_dlogd_4, flux_random_uncert_nb_wd_u_star_avg_dlogd_4_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_4_norm, nb_samples_4 = flux_uncert_wd_u_star_avg_with_norm(
            flux_random_uncert_nb_wd_u_star_4,flux_random_uncert_nb_norm_wd_u_star_4,flux_random_uncert_mass_wd_u_star_4,flux_random_uncert_mass_norm_wd_u_star_4, limits_sectors, indexes_timestamps4sept,dlogd)


        #haboob 6th sept
        F_diffusive_nb_wd_u_star_avg_dlogd_6, F_diffusive_nb_wd_u_star_avg_dlogd_norm_6, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6, se_F_diffusive_nb_wd_u_star_avg_dlogd_6, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_6, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_6 = psd_wd_u_star_or_zeta_avg(
            F_diffusive_nb_wd_u_star_6, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps6sept,
            upper_limit_PSD=False)
        F_diffusive_mass_wd_u_star_avg_dlogd_6, F_diffusive_mass_wd_u_star_avg_dlogd_norm_6, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6, se_F_diffusive_mass_wd_u_star_avg_dlogd_6, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_6, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_6 = psd_wd_u_star_or_zeta_avg(
            F_diffusive_mass_wd_u_star_6, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps6sept,
            upper_limit_PSD=False)
        #flux_random_uncert_nb_wd_u_star_avg_dlogd_6, flux_random_uncert_mass_wd_u_star_avg_dlogd_6,flux_random_uncert_nb_wd_u_star_avg_dlogd_6_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_6_norm, nb_samples_6 = flux_uncert_wd_u_star_avg(
        #    flux_random_uncert_nb_wd_u_star_6,flux_random_uncert_mass_wd_u_star_6, limits_sectors, indexes_timestamps6sept,dlogd)

        #flux_random_uncert_nb_wd_u_star_avg_dlogd_6, flux_random_uncert_mass_wd_u_star_avg_dlogd_6,nb_samples_6 = flux_uncert_wd_u_star_avg2(
        #    flux_random_uncert_nb_wd_u_star_6,flux_random_uncert_mass_wd_u_star_6, limits_sectors, indexes_timestamps6sept,dlogd)

        #flux_random_uncert_nb_wd_u_star_avg_dlogd_6_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_6_norm=flux_uncert_wd_u_star_avg_norm(flux_random_uncert_nb_wd_u_star_avg_dlogd_6,flux_random_uncert_mass_wd_u_star_avg_dlogd_6,F_diffusive_nb_wd_u_star_avg_dlogd_6,F_diffusive_mass_wd_u_star_avg_dlogd_6,F_diffusive_nb_wd_u_star_avg_dlogd_norm_6,F_diffusive_mass_wd_u_star_avg_dlogd_norm_6)
        flux_random_uncert_nb_wd_u_star_avg_dlogd_6, flux_random_uncert_mass_wd_u_star_avg_dlogd_6, flux_random_uncert_nb_wd_u_star_avg_dlogd_6_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_6_norm, nb_samples_6 = flux_uncert_wd_u_star_avg_with_norm(
            flux_random_uncert_nb_wd_u_star_6,flux_random_uncert_nb_norm_wd_u_star_6,flux_random_uncert_mass_wd_u_star_6,flux_random_uncert_mass_norm_wd_u_star_6, limits_sectors, indexes_timestamps6sept,dlogd)


        total_error_nb, total_error_nb_norm, total_error_mass, total_error_mass_norm = flux_total_uncert_wd_u_star_avg(
            flux_random_uncert_nb_wd_u_star_avg_dlogd, se_F_diffusive_nb_wd_u_star_avg_dlogd, flux_random_uncert_nb_wd_u_star_avg_dlogd_norm,
            se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, flux_random_uncert_mass_wd_u_star_avg_dlogd,
            se_F_diffusive_mass_wd_u_star_avg_dlogd, flux_random_uncert_mass_wd_u_star_avg_dlogd_norm,
            se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim)
        total_error_nb_4, total_error_nb_norm_4, total_error_mass_4, total_error_mass_norm_4 = flux_total_uncert_wd_u_star_avg(
            flux_random_uncert_nb_wd_u_star_avg_dlogd_4, se_F_diffusive_nb_wd_u_star_avg_dlogd_4, flux_random_uncert_nb_wd_u_star_avg_dlogd_4_norm,
            se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4, flux_random_uncert_mass_wd_u_star_avg_dlogd_4,
            se_F_diffusive_mass_wd_u_star_avg_dlogd_4, flux_random_uncert_mass_wd_u_star_avg_dlogd_4_norm,
            se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4)
        total_error_nb_6, total_error_nb_norm_6, total_error_mass_6, total_error_mass_norm_6 = flux_total_uncert_wd_u_star_avg(
            flux_random_uncert_nb_wd_u_star_avg_dlogd_6, se_F_diffusive_nb_wd_u_star_avg_dlogd_6, flux_random_uncert_nb_wd_u_star_avg_dlogd_6_norm,
            se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6, flux_random_uncert_mass_wd_u_star_avg_dlogd_6,
            se_F_diffusive_mass_wd_u_star_avg_dlogd_6, flux_random_uncert_mass_wd_u_star_avg_dlogd_6_norm,
            se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6)

        if correction_fidasU==False:
            flux_syst_uncert_nb_wd_u_star_avg_dlogd, flux_syst_uncert_mass_wd_u_star_avg_dlogd,flux_syst_uncert_nb_wd_u_star_avg_dlogd_norm, flux_syst_uncert_mass_wd_u_star_avg_dlogd_norm, nb_samples_unc = flux_uncert_syst_wd_u_star_avg(
                flux_syst_uncert_nb_wd_u_star, flux_syst_uncert_mass_wd_u_star, limits_sectors,
                indexes_timestamps,dlogd)
            flux_syst_uncert_nb_wd_u_star_avg_dlogd_4, flux_syst_uncert_mass_wd_u_star_avg_dlogd_4,flux_syst_uncert_nb_wd_u_star_avg_dlogd_4_norm, flux_syst_uncert_mass_wd_u_star_avg_dlogd_4_norm, nb_samples_4 = flux_uncert_syst_wd_u_star_avg(
                flux_syst_uncert_nb_wd_u_star_4,flux_syst_uncert_mass_wd_u_star_4, limits_sectors, indexes_timestamps4sept,dlogd)
            flux_syst_uncert_nb_wd_u_star_avg_dlogd_6, flux_syst_uncert_mass_wd_u_star_avg_dlogd_6,flux_syst_uncert_nb_wd_u_star_avg_dlogd_6_norm, flux_syst_uncert_mass_wd_u_star_avg_dlogd_6_norm, nb_samples_6 = flux_uncert_wd_u_star_avg(
                flux_syst_uncert_nb_wd_u_star_6, flux_syst_uncert_mass_wd_u_star_6, limits_sectors,
                indexes_timestamps6sept,dlogd)
            total_uncert_nb,total_uncert_nb_norm,total_uncert_mass,total_uncert_mass_norm=flux_total_uncert_wd_u_star_avg(flux_syst_uncert_nb_wd_u_star_avg_dlogd,flux_random_uncert_nb_wd_u_star_avg_dlogd,flux_syst_uncert_nb_wd_u_star_avg_dlogd_norm,flux_random_uncert_nb_wd_u_star_avg_dlogd_norm,flux_syst_uncert_mass_wd_u_star_avg_dlogd,flux_random_uncert_mass_wd_u_star_avg_dlogd,flux_syst_uncert_mass_wd_u_star_avg_dlogd_norm,flux_random_uncert_mass_wd_u_star_avg_dlogd_norm)
            total_uncert_nb_4, total_uncert_nb_norm_4, total_uncert_mass_4, total_uncert_mass_norm_4 = flux_total_uncert_wd_u_star_avg(
                flux_syst_uncert_nb_wd_u_star_avg_dlogd_4, flux_random_uncert_nb_wd_u_star_avg_dlogd_4,
                flux_syst_uncert_nb_wd_u_star_avg_dlogd_4_norm, flux_random_uncert_nb_wd_u_star_avg_dlogd_4_norm,
                flux_syst_uncert_mass_wd_u_star_avg_dlogd_4, flux_random_uncert_mass_wd_u_star_avg_dlogd_4,
                flux_syst_uncert_mass_wd_u_star_avg_dlogd_4_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_4_norm)
            total_uncert_nb_6, total_uncert_nb_norm_6, total_uncert_mass_6, total_uncert_mass_norm_6 = flux_total_uncert_wd_u_star_avg(
                flux_syst_uncert_nb_wd_u_star_avg_dlogd_6, flux_random_uncert_nb_wd_u_star_avg_dlogd_6,
                flux_syst_uncert_nb_wd_u_star_avg_dlogd_6_norm, flux_random_uncert_nb_wd_u_star_avg_dlogd_6_norm,
                flux_syst_uncert_mass_wd_u_star_avg_dlogd_6, flux_random_uncert_mass_wd_u_star_avg_dlogd_6,
                flux_syst_uncert_mass_wd_u_star_avg_dlogd_6_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_6_norm)

            total_error_nb,total_error_nb_norm,total_error_mass,total_error_mass_norm=flux_total_uncert_wd_u_star_avg(total_uncert_nb,se_F_diffusive_nb_wd_u_star_avg_dlogd,total_uncert_nb_norm,se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim,total_uncert_mass,se_F_diffusive_mass_wd_u_star_avg_dlogd,total_uncert_mass_norm,se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim)
            total_error_nb_4,total_error_nb_norm_4,total_error_mass_4,total_error_mass_norm_4=flux_total_uncert_wd_u_star_avg(total_uncert_nb_4,se_F_diffusive_nb_wd_u_star_avg_dlogd_4,total_uncert_nb_norm_4,se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4,total_uncert_mass_4,se_F_diffusive_mass_wd_u_star_avg_dlogd_4,total_uncert_mass_norm_4,se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4)
            total_error_nb_6, total_error_nb_norm_6, total_error_mass_6, total_error_mass_norm_6 = flux_total_uncert_wd_u_star_avg(
                total_uncert_nb_6, se_F_diffusive_nb_wd_u_star_avg_dlogd_6, total_uncert_nb_norm_6,
                se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6, total_uncert_mass_6,
                se_F_diffusive_mass_wd_u_star_avg_dlogd_6, total_uncert_mass_norm_6,
                se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6)


    return u_star_la,u_star_law_haboob4sept,u_star_law_haboob6sept,correction_heavy_1m,nb_samples_unc,total_error_nb,total_error_nb_norm,total_error_mass,total_error_mass_norm,total_error_nb_4,total_error_nb_norm_4,total_error_mass_4,total_error_mass_norm_4,total_error_nb_6, total_error_nb_norm_6, total_error_mass_6, total_error_mass_norm_6 ,F_diffusive_nb_wd_u_star,F_diffusive_nb_wd_u_star_4,F_diffusive_nb_wd_u_star_6, F_diffusive_mass_wd_u_star,F_diffusive_mass_wd_u_star_4,F_diffusive_mass_wd_u_star_6,F_diffusive_nb_wd_u_star_avg_dlogd,F_diffusive_nb_wd_u_star_avg_dlogd_4,F_diffusive_nb_wd_u_star_avg_dlogd_6, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim,F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4,F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6,se_F_diffusive_nb_wd_u_star_avg_dlogd,se_F_diffusive_nb_wd_u_star_avg_dlogd_4,se_F_diffusive_nb_wd_u_star_avg_dlogd_6,se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim,se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4,se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6,nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd,nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_4,nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_6,F_diffusive_mass_wd_u_star_avg_dlogd,F_diffusive_mass_wd_u_star_avg_dlogd_4,F_diffusive_mass_wd_u_star_avg_dlogd_6, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim,F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4,F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6,se_F_diffusive_mass_wd_u_star_avg_dlogd,se_F_diffusive_mass_wd_u_star_avg_dlogd_4,se_F_diffusive_mass_wd_u_star_avg_dlogd_6,se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim,se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4,se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6,nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd,nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_4,nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_6,flux_random_uncert_nb_wd_u_star_avg_dlogd, flux_random_uncert_mass_wd_u_star_avg_dlogd,flux_random_uncert_nb_wd_u_star_avg_dlogd_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_norm,flux_random_uncert_nb_wd_u_star_avg_dlogd_4, flux_random_uncert_mass_wd_u_star_avg_dlogd_4, flux_random_uncert_nb_wd_u_star_avg_dlogd_4_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_4_norm,flux_random_uncert_nb_wd_u_star_avg_dlogd_6, flux_random_uncert_mass_wd_u_star_avg_dlogd_6, flux_random_uncert_nb_wd_u_star_avg_dlogd_6_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_6_norm

u_star_la_diff_flux,u_star_law_haboob4sept_diff_flux,u_star_law_haboob6sept_diff_flux,correction_heavy_1m,nb_samples_unc, total_error_nb, total_error_nb_norm, total_error_mass, total_error_mass_norm, total_error_nb_4, total_error_nb_norm_4, total_error_mass_4, total_error_mass_norm_4, total_error_nb_6, total_error_nb_norm_6, total_error_mass_6, total_error_mass_norm_6, F_diffusive_nb_wd_u_star, F_diffusive_nb_wd_u_star_4, F_diffusive_nb_wd_u_star_6, F_diffusive_mass_wd_u_star, F_diffusive_mass_wd_u_star_4, F_diffusive_mass_wd_u_star_6, F_diffusive_nb_wd_u_star_avg_dlogd, F_diffusive_nb_wd_u_star_avg_dlogd_4, F_diffusive_nb_wd_u_star_avg_dlogd_6, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6, se_F_diffusive_nb_wd_u_star_avg_dlogd, se_F_diffusive_nb_wd_u_star_avg_dlogd_4, se_F_diffusive_nb_wd_u_star_avg_dlogd_6, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_4, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_6, F_diffusive_mass_wd_u_star_avg_dlogd, F_diffusive_mass_wd_u_star_avg_dlogd_4, F_diffusive_mass_wd_u_star_avg_dlogd_6, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6, se_F_diffusive_mass_wd_u_star_avg_dlogd, se_F_diffusive_mass_wd_u_star_avg_dlogd_4, se_F_diffusive_mass_wd_u_star_avg_dlogd_6, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_4, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_6,flux_random_uncert_nb_wd_u_star_avg_dlogd, flux_random_uncert_mass_wd_u_star_avg_dlogd,flux_random_uncert_nb_wd_u_star_avg_dlogd_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_norm,flux_random_uncert_nb_wd_u_star_avg_dlogd_4, flux_random_uncert_mass_wd_u_star_avg_dlogd_4, flux_random_uncert_nb_wd_u_star_avg_dlogd_4_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_4_norm,flux_random_uncert_nb_wd_u_star_avg_dlogd_6, flux_random_uncert_mass_wd_u_star_avg_dlogd_6, flux_random_uncert_nb_wd_u_star_avg_dlogd_6_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_6_norm=mean_diff_flux(
    correction_heavy_1m,correction_fidasU,dlogd,lower_limit_PSD_bin,flux_uncert_nb,flux_uncert_mass,F_diffusive_nb,F_diffusive_mass,limits_sectors,u_star_law, type_val='',norm_as_fidas=True)
#F_diffusive_nb_wd_u_star, F_diffusive_mass_wd_u_star,F_diffusive_nb_wd_u_star_avg_dlogd, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_nb_wd_u_star_avg_dlogd, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd, F_diffusive_mass_wd_u_star_avg_dlogd, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_mass_wd_u_star_avg_dlogd, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd=mean_diff_flux(F_diffusive_nb,F_diffusive_mass,limits_sectors,u_star_law, type_val='',norm_as_fidas=True)

####################################################################


#STEP 2 I rerun the code but this time in the original size bin resolution only for the timestamps of step 1

fig06=True #in number. Original resolution of bins. #Also include the appendix figs for upper fidas
lower_limit_PSD_bin = 10  # we want to limit the PSD below (e.g. avoid the anthropogenic mode) 10: 0.42-0.45
upper_limit_PSD_bin = 54  # we want to limit the PSD upper (e.g. cut in 10 microns) 54: 10-10.74

if corrected_val == True:
    path_lower = [
        common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190903_111500_corrected.nc',
        common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190907_111500_corrected.nc']
else:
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

psd_dataframe_upper = psd_dataframe_upper.iloc[:, 10:73]
psd_dataframe_upper = psd_dataframe_upper.T.reset_index(drop=True).T
psd_dataframe_lower = psd_dataframe_lower.iloc[:, 10:73]
psd_dataframe_lower = psd_dataframe_lower.T.reset_index(drop=True).T
diameters = diameters[10:73].reset_index(drop=True)

# We want the sqrt(dmin*dmax) as diam_mean
diameters['diam_mean'] = np.sqrt(diameters.diam_min * diameters.diam_max)
interval_of_study_start = '2019-09-04 00:00:00'
# interval_of_study_end = '2019-09-29 23:45:00'
interval_of_study_end = '2019-10-01 08:00:00'
psd_dataframe_upper = psd_dataframe_upper.loc[interval_of_study_start:interval_of_study_end]
psd_dataframe_lower = psd_dataframe_lower.loc[interval_of_study_start:interval_of_study_end]

# We transform psd from number to mass in micrograms/m³
psd_dataframe_upper['Cn'] = psd_dataframe_upper.iloc[:, 0:(psd_dataframe_upper.shape[1])].sum(axis=1, min_count=1)
psd_dataframe_upper_mass = PSD_in_mass(psd_dataframe_upper, diameters, 'log_mean')
psd_dataframe_upper = psd_dataframe_upper * pow(10, 6)  # we transform Particles/cm³ to Particles/m³

psd_dataframe_lower['Cn'] = psd_dataframe_lower.iloc[:, 0:(psd_dataframe_lower.shape[1])].sum(axis=1, min_count=1)
psd_dataframe_lower_mass = PSD_in_mass(psd_dataframe_lower, diameters, 'log_mean')
psd_dataframe_lower = psd_dataframe_lower * pow(10, 6)  # we transform Particles/cm³ to Particles/m³

if fig06 == True:
    lambdas_nb, lambdas_mass, std_random_dev_nb, std_random_dev_mass, a_nb, b_nb, a_mass, b_mass = lamda_and_random_dev_calc(
        local,
        limit_lambda=False,
        aggreg_int=False)
    psd_dataframe_upper_corrected = psd_dataframe_upper.iloc[:, :-1] * lambdas_nb
    psd_dataframe_upper_mass_corrected = psd_dataframe_upper_mass.iloc[:, :-1] * lambdas_mass
    psd_dataframe_upper_corrected['Cn'] = psd_dataframe_upper_corrected.iloc[:,
                                          0:(psd_dataframe_upper_corrected.shape[1])].sum(axis=1,
                                                                                          min_count=1)
    psd_dataframe_upper_mass_corrected['Cn_mass'] = psd_dataframe_upper_mass_corrected.iloc[:,
                                                    0:(psd_dataframe_upper_mass_corrected.shape[1])].sum(axis=1,
                                                                                                         min_count=1)

    psd_dataframe_upper = psd_dataframe_upper_corrected
    psd_dataframe_upper_mass = psd_dataframe_upper_mass_corrected

if lower_limit_PSD_bin == 10:
    t = 3
elif (lower_limit_PSD_bin == 5):
    t = 2
elif (lower_limit_PSD_bin == 3) or (lower_limit_PSD_bin == 2):
    t = 1

psd_dataframe_upper.iloc[:, 0:t] = np.nan
psd_dataframe_upper_mass.iloc[:, 0:t] = np.nan
psd_dataframe_lower.iloc[:, 0:t] = np.nan
psd_dataframe_lower_mass.iloc[:, 0:t] = np.nan

#We need to recalculate Cn and Cn_mass because we have deleted the values of bins below 0.26 microns
#In case we integrate intervals we need to calculate Cn and Cn_mass otherwise it is already calculated
psd_dataframe_upper['Cn'] = psd_dataframe_upper.iloc[:, 0:(psd_dataframe_upper.shape[1])-1].sum(axis=1,min_count=1)
psd_dataframe_upper_mass['Cn_mass'] = psd_dataframe_upper_mass.iloc[:, 0:(psd_dataframe_upper_mass.shape[1])-1].sum(axis=1, min_count=1)
psd_dataframe_lower['Cn'] = psd_dataframe_lower.iloc[:, 0:(psd_dataframe_lower.shape[1])-1].sum(axis=1,min_count=1)
psd_dataframe_lower_mass['Cn_mass'] = psd_dataframe_lower_mass.iloc[:, 0:(psd_dataframe_lower_mass.shape[1])-1].sum(axis=1,min_count=1)

# New test for answer to Shao and Kok
psd_dataframe_lower.iloc[u_star_la_diff_flux.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
psd_dataframe_upper.iloc[u_star_la_diff_flux.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan

dlogd = [(math.log(diameters.diam_max.iloc[idx] * pow(10, -6)) - math.log(diameters.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters))]
def mean_fidas(u_star_law,psd_dataframe_lowe, psd_dataframe_lower_mas,F_diffusive_n,F_diffusive_mas,sdir_avg15min,limits_sectors, dlogd,type_val_flux,lower_limit_PSD_bin,upper_limit_PSD_bin,same_val_as_flux,cut_10microns,mean_norm_as_flux):
    #psd_dataframe_lower includes a column called 'Cn'
    #psd_dataframe_lower_mass includes a column called 'Cn_mass'

    #haboob on 6th Sept
    #6/9 16:00h u*=0.59
    #6/9 16:15h u*=0.49
    #6/9 16:30h u*=0.424
    #26/9 15:15h u*=0.426
    #In order to isolate the PSD of the haboob we change artificially the u* of 6/9 16:30h
    #but this does not have an effect on the other figures
    u_star_la= copy.deepcopy(u_star_law)
    u_star_la.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']=np.nan
    u_star_la.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] =np.nan

    u_star_law_haboob6sept= copy.deepcopy(u_star_law)
    u_star_law_haboob6sept.loc['2019-09-04 00:00:00+00:00':'2019-09-06 15:30:00+00:00']=np.nan
    u_star_law_haboob6sept.loc['2019-09-06 18:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    u_star_law_haboob4sept = copy.deepcopy(u_star_law)
    u_star_law_haboob4sept.loc['2019-09-04 00:00:00+00:00':'2019-09-04 19:00:00+00:00'] = np.nan
    u_star_law_haboob4sept.loc['2019-09-04 22:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan


    #We create intervals of friction velocity
    u_star_la['intervals'] = pd.cut(u_star_la.u_star_law,
                                     bins=[0, 0.05, 0.1, 0.15, 0.20, 0.25, 0.30, 0.35, 0.43]).astype(str)
    u_star_law_haboob6sept['intervals'] = pd.cut(u_star_law_haboob6sept.u_star_law,
                                     bins=[0.30, 0.35, 0.43, 0.60]).astype(str)
    u_star_law_haboob4sept['intervals'] = pd.cut(u_star_law_haboob4sept.u_star_law,
                                     bins=[0.20, 0.2728, 0.31,0.35]).astype(str)

    def timestamps_friction_vel_intervals(u_star_law):
        index_0_005 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.0, 0.05]')[0], 0].index
        index_005_01 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.05, 0.1]')[0], 0].index
        index_01_015 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.1, 0.15]')[0], 0].index
        index_015_02 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.15, 0.2]')[0], 0].index
        index_020_025 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.2, 0.25]')[0], 0].index
        index_025_030 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.25, 0.3]')[0], 0].index
        index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.3, 0.35]')[0], 0].index
        index_035_043 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.35, 0.43]')[0], 0].index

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

    indexes_timestamps = timestamps_friction_vel_intervals(u_star_la)

    def timestamps_friction_vel_intervalshaboob6sept(u_star_law):
        index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.3, 0.35]')[0], 0].index
        index_035_043 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.35, 0.43]')[0], 0].index
        index_043_060 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.43, 0.6]')[0], 0].index
        # We join in a list of list all the timesteps
        indexes_timestamps = []
        indexes_timestamps.append([index_030_035])
        indexes_timestamps.append([index_035_043])
        indexes_timestamps.append([index_043_060])
        return indexes_timestamps

    indexes_timestamps6sept = timestamps_friction_vel_intervalshaboob6sept(u_star_law_haboob6sept)

    def timestamps_friction_vel_intervalshaboob4sept(u_star_law):
        index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.2, 0.273]')[0], 0].index
        index_035_043 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.273, 0.31]')[0], 0].index
        index_043_060 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.31, 0.35]')[0], 0].index
        # We join in a list of list all the timesteps
        indexes_timestamps = []
        indexes_timestamps.append([index_030_035])
        indexes_timestamps.append([index_035_043])
        indexes_timestamps.append([index_043_060])
        return indexes_timestamps

    indexes_timestamps4sept = timestamps_friction_vel_intervalshaboob4sept(u_star_law_haboob4sept)

    psd_dataframe_lower = copy.deepcopy(psd_dataframe_lowe)
    psd_dataframe_lower_mass = copy.deepcopy(psd_dataframe_lower_mas)

    F_diffusive_nb = copy.deepcopy(F_diffusive_n)
    F_diffusive_mass = copy.deepcopy(F_diffusive_mas)


    if type_val_flux=='all_bins_positive':
        # We want to keep only the PSD which contains positive values in the whole PSD starting from 0.43 microns
        # from 0.42170 microns (first interval) not grouping
        # Due to the integration of intervals sometimes the vertical flux in number is positive but in mass is negative
        # as mass is porpotional to radius³
        # for this reason we filter these values:
        F_diffusive_nb.loc[
            F_diffusive_mass[(F_diffusive_mass.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
        F_diffusive_mass.loc[
            F_diffusive_nb[(F_diffusive_nb.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
        # we filter the rest of the negative values
        F_diffusive_nb.loc[
            F_diffusive_nb[(F_diffusive_nb.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
        F_diffusive_mass.loc[
            F_diffusive_mass[(F_diffusive_mass.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan

    if same_val_as_flux==True:
        # We remove the psd values in which we do not have a value of diffusive flux
        psd_dataframe_lower.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0],:] = np.nan
        psd_dataframe_lower_mass.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0],:] = np.nan

    #We separate the PSDs of the haboobs and regular PSDs
    psd_dataframe_lower_haboob6sept = copy.deepcopy(psd_dataframe_lower)
    psd_dataframe_lower_haboob6sept.loc['2019-09-04 00:00:00+00:00':'2019-09-06 15:30:00+00:00']=np.nan
    psd_dataframe_lower_haboob6sept.loc['2019-09-06 18:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    psd_dataframe_lower_haboob4sept= copy.deepcopy(psd_dataframe_lower)
    psd_dataframe_lower_haboob4sept.loc['2019-09-04 00:00:00+00:00':'2019-09-04 19:00:00+00:00'] = np.nan
    psd_dataframe_lower_haboob4sept.loc['2019-09-04 22:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    psd_dataframe_lower.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']=np.nan
    psd_dataframe_lower.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] =np.nan

    psd_dataframe_lower_mass_haboob6sept = copy.deepcopy(psd_dataframe_lower_mass)
    psd_dataframe_lower_mass_haboob6sept.loc['2019-09-04 00:00:00+00:00':'2019-09-06 15:30:00+00:00']=np.nan
    psd_dataframe_lower_mass_haboob6sept.loc['2019-09-06 18:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    psd_dataframe_lower_mass_haboob4sept= copy.deepcopy(psd_dataframe_lower_mass)
    psd_dataframe_lower_mass_haboob4sept.loc['2019-09-04 00:00:00+00:00':'2019-09-04 19:00:00+00:00'] = np.nan
    psd_dataframe_lower_mass_haboob4sept.loc['2019-09-04 22:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    psd_dataframe_lower_mass.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']=np.nan
    psd_dataframe_lower_mass.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] =np.nan


    # Lower fidas per wind direction whole distribution without cutting anything below or upper
    #whole campaign except haboobs
    psd_dataframe_lower_wd, psd_dataframe_lower_wd_dlogd, psd_dataframe_lower_wd_dlogd_norm, psd_dataframe_lower_mass_wd, psd_dataframe_lower_mass_wd_dlogd, psd_dataframe_lower_mass_wd_dlogd_norm = psd_classified_per_wd(
        psd_dataframe_lower, psd_dataframe_lower_mass, sdir_avg15min, limits_sectors, dlogd, '', '',
        only_normalization=True, last_col=True, lower_limit_PSD=False, upper_limit_PSD=False)
    #haboob 4 sept
    psd_dataframe_lower_wd_4, psd_dataframe_lower_wd_dlogd_4, psd_dataframe_lower_wd_dlogd_norm_4, psd_dataframe_lower_mass_wd_4, psd_dataframe_lower_mass_wd_dlogd_4, psd_dataframe_lower_mass_wd_dlogd_norm_4 = psd_classified_per_wd(
        psd_dataframe_lower_haboob4sept, psd_dataframe_lower_mass_haboob4sept, sdir_avg15min, limits_sectors, dlogd, '', '',
        only_normalization=True, last_col=True, lower_limit_PSD=False, upper_limit_PSD=False)
    #haboob 6 sept
    psd_dataframe_lower_wd_6, psd_dataframe_lower_wd_dlogd_6, psd_dataframe_lower_wd_dlogd_norm_6, psd_dataframe_lower_mass_wd_6, psd_dataframe_lower_mass_wd_dlogd_6, psd_dataframe_lower_mass_wd_dlogd_norm_6 = psd_classified_per_wd(
        psd_dataframe_lower_haboob6sept, psd_dataframe_lower_mass_haboob6sept, sdir_avg15min, limits_sectors, dlogd, '', '',
        only_normalization=True, last_col=True, lower_limit_PSD=False, upper_limit_PSD=False)


    # Lower fidas per wind direction and per u_star
    # First we separate data according to wind direction and u_star
    # whole campaign
    psd_dataframe_lower_wd_u_star, psd_dataframe_lower_mass_wd_u_star = psd_per_wind_direction_per_u_star_or_zeta(
        psd_dataframe_lower_wd, psd_dataframe_lower_mass_wd, indexes_timestamps, limits_sectors)

    # haboob 4 sept
    psd_dataframe_lower_wd_u_star_4, psd_dataframe_lower_mass_wd_u_star_4 = psd_per_wind_direction_per_u_star_or_zeta(
        psd_dataframe_lower_wd_4, psd_dataframe_lower_mass_wd_4, indexes_timestamps4sept, limits_sectors)

    # haboob 6 sept
    psd_dataframe_lower_wd_u_star_6, psd_dataframe_lower_mass_wd_u_star_6 = psd_per_wind_direction_per_u_star_or_zeta(
        psd_dataframe_lower_wd_6, psd_dataframe_lower_mass_wd_6, indexes_timestamps6sept, limits_sectors)

    if mean_norm_as_flux==False:
        #This means we first normalize each PSD per timestamp and then we do the mean
        # We normalize with the finner mode and without it
        # Mean PSD per wind direction and per u_star
        if cut_10microns == False:
            #Whole campaign
            psd_dataframe_lower_wd_u_star_avg_dlogd, psd_dataframe_lower_wd_u_star_avg_dlogd_norm, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_wd_u_star_avg_dlogd, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd = psd_wd_u_star_or_zeta_avg(
                psd_dataframe_lower_wd_u_star, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps,
                upper_limit_PSD=False)
            psd_dataframe_lower_mass_wd_u_star_avg_dlogd, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd = psd_wd_u_star_or_zeta_avg(
                psd_dataframe_lower_mass_wd_u_star, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps,
                upper_limit_PSD=False)
            #haboob 4sept
            psd_dataframe_lower_wd_u_star_avg_dlogd_4, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_4, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4, se_psd_dataframe_lower_wd_u_star_avg_dlogd_4, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_4, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4 = psd_wd_u_star_or_zeta_avg(
                psd_dataframe_lower_wd_u_star_4, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps4sept,
                upper_limit_PSD=False)
            psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_4, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_4, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4 = psd_wd_u_star_or_zeta_avg(
                psd_dataframe_lower_mass_wd_u_star_4, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps4sept,
                upper_limit_PSD=False)
            #haboob 6sept
            psd_dataframe_lower_wd_u_star_avg_dlogd_6, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_6, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6, se_psd_dataframe_lower_wd_u_star_avg_dlogd_6, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_6, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_6 = psd_wd_u_star_or_zeta_avg(
                psd_dataframe_lower_wd_u_star_6, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps6sept,
                upper_limit_PSD=False)
            psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_6, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_6, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6 = psd_wd_u_star_or_zeta_avg(
                psd_dataframe_lower_mass_wd_u_star_6, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps6sept,
                upper_limit_PSD=False)
        else: #We want to cut in 10 microns for the normalization
            # Then we calculate the mean per wind direction and u_star normalizing without finner mode and cutting in 10microns
            # Whole campaign
            psd_dataframe_lower_wd_u_star_avg_dlogd,psd_dataframe_lower_wd_u_star_avg_dlogd_norm,psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,se_psd_dataframe_lower_wd_u_star_avg_dlogd,se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm,se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd=psd_wd_u_star_or_zeta_avg(
                psd_dataframe_lower_wd_u_star,dlogd,lower_limit_PSD_bin,upper_limit_PSD_bin,limits_sectors,indexes_timestamps,
                upper_limit_PSD=True)
            psd_dataframe_lower_mass_wd_u_star_avg_dlogd, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd = psd_wd_u_star_or_zeta_avg(
              psd_dataframe_lower_mass_wd_u_star, dlogd, lower_limit_PSD_bin, upper_limit_PSD_bin, limits_sectors, indexes_timestamps,
                upper_limit_PSD=True)
            #haboob 4sept
            psd_dataframe_lower_wd_u_star_avg_dlogd_4,psd_dataframe_lower_wd_u_star_avg_dlogd_norm_4,psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4,se_psd_dataframe_lower_wd_u_star_avg_dlogd_4,se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_4,se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4,nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4=psd_wd_u_star_or_zeta_avg(
                psd_dataframe_lower_wd_u_star_4,dlogd,lower_limit_PSD_bin,upper_limit_PSD_bin,limits_sectors,indexes_timestamps4sept,
                upper_limit_PSD=True)
            psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_4, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_4, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4 = psd_wd_u_star_or_zeta_avg(
              psd_dataframe_lower_mass_wd_u_star_4, dlogd, lower_limit_PSD_bin, upper_limit_PSD_bin, limits_sectors, indexes_timestamps4sept,
                upper_limit_PSD=True)
            #haboob 6sept
            psd_dataframe_lower_wd_u_star_avg_dlogd_6,psd_dataframe_lower_wd_u_star_avg_dlogd_norm_6,psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6,se_psd_dataframe_lower_wd_u_star_avg_dlogd_6,se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_6,se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6,nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_6=psd_wd_u_star_or_zeta_avg(
                psd_dataframe_lower_wd_u_star_6,dlogd,lower_limit_PSD_bin,upper_limit_PSD_bin,limits_sectors,indexes_timestamps6sept,
                upper_limit_PSD=True)
            psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_6, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_6, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6 = psd_wd_u_star_or_zeta_avg(
              psd_dataframe_lower_mass_wd_u_star_6, dlogd, lower_limit_PSD_bin, upper_limit_PSD_bin, limits_sectors, indexes_timestamps6sept,
                upper_limit_PSD=True)
    else: # We do the mean with positive and negative values and normalize later
        #this part is not complete but I don't use it
        psd_dataframe_lower_wd_u_star_avg_dlogd, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,se_psd_dataframe_lower_wd_u_star_avg_dlogd,se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd = flux_wd_u_star_or_zeta_avg(
            psd_dataframe_lower_wd_u_star, dlogd, lower_limit_PSD_bin,'', limits_sectors, indexes_timestamps, 'all', only_normalization=False,last_col=True,lower_limit_PSD=True,upper_limit_PSD=False)
        psd_dataframe_lower_mass_wd_u_star_avg_dlogd, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim,se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd,se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim,nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd = flux_wd_u_star_or_zeta_avg(
            psd_dataframe_lower_mass_wd_u_star, dlogd, lower_limit_PSD_bin,'', limits_sectors, indexes_timestamps, 'all', only_normalization=False,last_col=True,lower_limit_PSD=True,upper_limit_PSD=False)

    return u_star_la,u_star_law_haboob4sept,u_star_law_haboob6sept,psd_dataframe_lower_wd_u_star,psd_dataframe_lower_wd_u_star_4,psd_dataframe_lower_wd_u_star_6, psd_dataframe_lower_mass_wd_u_star,psd_dataframe_lower_mass_wd_u_star_4,psd_dataframe_lower_mass_wd_u_star_6,psd_dataframe_lower_wd_u_star_avg_dlogd,psd_dataframe_lower_wd_u_star_avg_dlogd_4,psd_dataframe_lower_wd_u_star_avg_dlogd_6,se_psd_dataframe_lower_wd_u_star_avg_dlogd,se_psd_dataframe_lower_wd_u_star_avg_dlogd_4,se_psd_dataframe_lower_wd_u_star_avg_dlogd_6,psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4,psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6,se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4,se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6,nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd,nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4,nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_6,psd_dataframe_lower_mass_wd_u_star_avg_dlogd,psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4,psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6,se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd,se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4,se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6,psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim,psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4,psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6,se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim,se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4,se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6,nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd,nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4,nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6

#Mean Lower Fidas per wd per u_star. For normalization we normalize first each timestep and then we calculate the normalized mean
#We remove the anthropogenic mode in the normalization
#u_star_law_modified,psd_dataframe_lower_wd_u_star, psd_dataframe_lower_mass_wd_u_star,psd_dataframe_lower_wd_u_star_avg_dlogd, se_psd_dataframe_lower_wd_u_star_avg_dlogd, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd, psd_dataframe_lower_mass_wd_u_star_avg_dlogd, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd=mean_fidas(
#    u_star_law,psd_dataframe_lower, psd_dataframe_lower_mass,F_diffusive_nb,F_diffusive_mass,sdir_avg15min,limits_sectors, dlogd,'',lower_limit_PSD_bin,upper_limit_PSD_bin,same_val_as_flux=False,cut_10microns=False,mean_norm_as_flux=False)
u_star_la, u_star_law_haboob4sept, u_star_law_haboob6sept, psd_dataframe_lower_wd_u_star, psd_dataframe_lower_wd_u_star_4, psd_dataframe_lower_wd_u_star_6, psd_dataframe_lower_mass_wd_u_star, psd_dataframe_lower_mass_wd_u_star_4, psd_dataframe_lower_mass_wd_u_star_6, psd_dataframe_lower_wd_u_star_avg_dlogd, psd_dataframe_lower_wd_u_star_avg_dlogd_4, psd_dataframe_lower_wd_u_star_avg_dlogd_6, se_psd_dataframe_lower_wd_u_star_avg_dlogd, se_psd_dataframe_lower_wd_u_star_avg_dlogd_4, se_psd_dataframe_lower_wd_u_star_avg_dlogd_6, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_6, psd_dataframe_lower_mass_wd_u_star_avg_dlogd, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6=mean_fidas(
   u_star_law,psd_dataframe_lower, psd_dataframe_lower_mass,F_diffusive_nb,F_diffusive_mass,sdir_avg15min,limits_sectors, dlogd,'',lower_limit_PSD_bin,upper_limit_PSD_bin,same_val_as_flux=False,cut_10microns=False,mean_norm_as_flux=False)

# We do the same but for upper fidas correcting the systematic error
u_star_la, u_star_law_haboob4sept, u_star_law_haboob6sept, psd_dataframe_upper_wd_u_star, psd_dataframe_upper_wd_u_star_4, psd_dataframe_upper_wd_u_star_6, psd_dataframe_upper_mass_wd_u_star, psd_dataframe_upper_mass_wd_u_star_4, psd_dataframe_upper_mass_wd_u_star_6, psd_dataframe_upper_wd_u_star_avg_dlogd, psd_dataframe_upper_wd_u_star_avg_dlogd_4, psd_dataframe_upper_wd_u_star_avg_dlogd_6, se_psd_dataframe_upper_wd_u_star_avg_dlogd, se_psd_dataframe_upper_wd_u_star_avg_dlogd_4, se_psd_dataframe_upper_wd_u_star_avg_dlogd_6, psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim, psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim_4, psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim_6, se_psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim_4, se_psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_psd_dataframe_upper_wd_u_star_avg_dlogd, nb_samples_psd_dataframe_upper_wd_u_star_avg_dlogd_4, nb_samples_psd_dataframe_upper_wd_u_star_avg_dlogd_6, psd_dataframe_upper_mass_wd_u_star_avg_dlogd, psd_dataframe_upper_mass_wd_u_star_avg_dlogd_4, psd_dataframe_upper_mass_wd_u_star_avg_dlogd_6, se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd, se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_4, se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_6, psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim, psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim_4, psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim_6, se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim_4, se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_psd_dataframe_upper_mass_wd_u_star_avg_dlogd, nb_samples_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_4, nb_samples_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_6 = mean_fidas(
    u_star_law, psd_dataframe_upper, psd_dataframe_upper_mass, F_diffusive_nb, F_diffusive_mass, sdir_avg15min,
    limits_sectors, dlogd, '', lower_limit_PSD_bin, upper_limit_PSD_bin, same_val_as_flux=False, cut_10microns=False,
    mean_norm_as_flux=False)


60000/(60000-x)=1.2
x=-(60000/1.3-60000)

x/(x-10000)=1.2
x=1.2x-1.2*10000
x=1.2*10000/(1.2-1)

x=-(60000/1.3-60000)
1.2
1.3
1.4
1.5
1.6
1.7
1.8
1.9
2

x=1

u_star_la_diff_flux['wspd02']=wspd_avg15min.wspd02
u_star_la_diff_flux.iloc[u_star_la_diff_flux.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
mean_u_per_u_star=u_star_la_diff_flux.groupby('intervals').mean().iloc[:,1]


def calculate_mean_wind_per_friction_vel_wind_dir_dust_event_type(wspd_avg15mi, u_star_la_diff_flu, u_star_law,
                                                                  sdir_avg15min, limits_sectors):
    # We also want to obtain the mean wind speed at 2m for the different friction velocity intervals and wind directions and haboob and regular events
    # Mean wind for each friction velocity interval at 2m and per wind direction sector:
    # We also want to obtain the mean wind speed at 2m for the different friction velocity intervals and wind directions and haboob and regular events
    # Mean wind for each friction velocity interval at 2m and per wind direction sector:
    u_star_la_diff_flux = copy.deepcopy(u_star_la_diff_flu)
    u = copy.deepcopy(wspd_avg15mi)
    u.iloc[u_star_la_diff_flux.u_star_law.isna().to_numpy().nonzero()[0],
    :] = np.nan  # We only select the timestamps when there is diffusive flux
    u = u.wspd02  # We only select the wind at 2m
    u.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00'] = np.nan
    u.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] = np.nan
    u_haboob6sept = copy.deepcopy(wspd_avg15mi)
    u_haboob6sept = u_haboob6sept.wspd02
    # We want to isolate the timestamps of the haboob in which the diffusive flux was completely positive
    # I do it manually I checked and we have a positive diff flux in all bins
    # from 6/09/2019 15:30:00 until 18:15:00 both included
    u_haboob6sept.loc['2019-09-04 00:00:00+00:00':'2019-09-06 15:30:00+00:00'] = np.nan
    u_haboob6sept.loc['2019-09-06 18:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan
    u_haboob4sept = copy.deepcopy(wspd_avg15mi)
    # We want to isolate the timestamps of the haboob in which the diffusive flux was completely positive
    # I do it manually I checked and we have a positive diff flux in all bins
    # from 4/09/2019 19:15:00 until 22:15:00 both included
    u_haboob4sept = u_haboob4sept.wspd02
    u_haboob4sept.loc['2019-09-04 00:00:00+00:00':'2019-09-04 19:00:00+00:00'] = np.nan
    u_haboob4sept.loc['2019-09-04 22:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    u_star_la = copy.deepcopy(u_star_law)
    u_star_la.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00'] = np.nan
    u_star_la.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] = np.nan

    u_star_law_haboob6sept = copy.deepcopy(u_star_law)
    u_star_law_haboob6sept.loc['2019-09-04 00:00:00+00:00':'2019-09-06 15:30:00+00:00'] = np.nan
    u_star_law_haboob6sept.loc['2019-09-06 18:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    u_star_law_haboob4sept = copy.deepcopy(u_star_law)
    u_star_law_haboob4sept.loc['2019-09-04 00:00:00+00:00':'2019-09-04 19:00:00+00:00'] = np.nan
    u_star_law_haboob4sept.loc['2019-09-04 22:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    # We create intervals of friction velocity
    u_star_la['intervals'] = pd.cut(u_star_la.u_star_law,
                                    bins=[0, 0.05, 0.1, 0.15, 0.20, 0.25, 0.30, 0.35, 0.43]).astype(str)
    u_star_law_haboob6sept['intervals'] = pd.cut(u_star_law_haboob6sept.u_star_law,
                                                 bins=[0.30, 0.35, 0.43, 0.60]).astype(str)
    u_star_law_haboob4sept['intervals'] = pd.cut(u_star_law_haboob4sept.u_star_law,
                                                 bins=[0.20, 0.2728, 0.31, 0.35]).astype(str)

    def timestamps_friction_vel_intervals(u_star_law):
        index_0_005 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.0, 0.05]')[0], 0].index
        index_005_01 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.05, 0.1]')[0], 0].index
        index_01_015 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.1, 0.15]')[0], 0].index
        index_015_02 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.15, 0.2]')[0], 0].index
        index_020_025 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.2, 0.25]')[0], 0].index
        index_025_030 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.25, 0.3]')[0], 0].index
        index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.3, 0.35]')[0], 0].index
        index_035_043 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.35, 0.43]')[0], 0].index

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

    indexes_timestamps = timestamps_friction_vel_intervals(u_star_la)

    def timestamps_friction_vel_intervalshaboob6sept(u_star_law):
        index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.3, 0.35]')[0], 0].index
        index_035_043 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.35, 0.43]')[0], 0].index
        index_043_060 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.43, 0.6]')[0], 0].index
        # We join in a list of list all the timesteps
        indexes_timestamps = []
        indexes_timestamps.append([index_030_035])
        indexes_timestamps.append([index_035_043])
        indexes_timestamps.append([index_043_060])
        return indexes_timestamps

    indexes_timestamps6sept = timestamps_friction_vel_intervalshaboob6sept(u_star_law_haboob6sept)

    def timestamps_friction_vel_intervalshaboob4sept(u_star_law):
        index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.2, 0.273]')[0], 0].index
        index_035_043 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.273, 0.31]')[0], 0].index
        index_043_060 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.31, 0.35]')[0], 0].index
        # We join in a list of list all the timesteps
        indexes_timestamps = []
        indexes_timestamps.append([index_030_035])
        indexes_timestamps.append([index_035_043])
        indexes_timestamps.append([index_043_060])
        return indexes_timestamps

    indexes_timestamps4sept = timestamps_friction_vel_intervalshaboob4sept(u_star_law_haboob4sept)

    u_wd = variable_classified_per_wd(u, sdir_avg15min, limits_sectors)
    u_wd_u_star = variable_classified_per_wd_per_interval_ustar(u_wd, limits_sectors, indexes_timestamps)
    mean_u_wd_u_star = mean_variable_classified_per_wd_per_interval_ustar(u_wd_u_star, limits_sectors,
                                                                          indexes_timestamps)

    u_haboob6sept_wd = variable_classified_per_wd(u_haboob6sept, sdir_avg15min, limits_sectors)
    u_haboob6sept_wd_u_star = variable_classified_per_wd_per_interval_ustar(u_haboob6sept_wd, limits_sectors,
                                                                            indexes_timestamps6sept)
    mean_u_haboob6sept_wd_u_star = mean_variable_classified_per_wd_per_interval_ustar(u_haboob6sept_wd_u_star,
                                                                                      limits_sectors,
                                                                                      indexes_timestamps6sept)

    u_haboob4sept_wd = variable_classified_per_wd(u_haboob4sept, sdir_avg15min, limits_sectors)
    u_haboob4sept_wd_u_star = variable_classified_per_wd_per_interval_ustar(u_haboob4sept_wd, limits_sectors,
                                                                            indexes_timestamps4sept)
    mean_u_haboob4sept_wd_u_star = mean_variable_classified_per_wd_per_interval_ustar(u_haboob4sept_wd_u_star,
                                                                                      limits_sectors,
                                                                                      indexes_timestamps4sept)

    return mean_u_wd_u_star, mean_u_haboob6sept_wd_u_star, mean_u_haboob4sept_wd_u_star


mean_u_wd_u_star, mean_u_haboob6sept_wd_u_star, mean_u_haboob4sept_wd_u_star = calculate_mean_wind_per_friction_vel_wind_dir_dust_event_type(
    wspd_avg15min, u_star_la_diff_flux, u_star_law, sdir_avg15min, limits_sectors)

#Right now I have the mean concentrations of the upper and lower fidas for the timestamps when I have diffusive flux
dlogd = [(math.log(diameters.diam_max.iloc[idx] * pow(10, -6)) - math.log(diameters.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters))]
xwest = 100000  # fetch length in the western wind direction
xeast = 10000  # tetch length in the eastern wind direction
cLwest_minus_cLeast = dlogd * (psd_dataframe_lower_wd_u_star_avg_dlogd[1] - psd_dataframe_lower_wd_u_star_avg_dlogd[0])
dCL_dx = cLwest_minus_cLeast / (xwest - xeast)
cUwest_minus_cUeast = dlogd * (psd_dataframe_upper_wd_u_star_avg_dlogd[1] - psd_dataframe_upper_wd_u_star_avg_dlogd[0])
dCU_dx = cUwest_minus_cUeast / (xwest - xeast)

if x==1:
#Option 1
# New mean concent. of lower fidas in the western direction when the fetch starts for each friction velocity interval
    #cL_new = psd_dataframe_lower_wd_u_star_avg_dlogd[1] * dlogd - (dCL_dx * xwest)
    #cU_new = psd_dataframe_upper_wd_u_star_avg_dlogd[1] * dlogd - (dCU_dx * xwest)
    difL=(dCL_dx * xwest)/4.3
    difU=(dCU_dx * xwest)/4.3
    difL_tot=pd.DataFrame()
    difU_tot=pd.DataFrame()
    for i in range(len(mean_u_wd_u_star[1])):
        difL_tot[i] = np.array(mean_u_wd_u_star[1].iloc[i]) * difL.iloc[i, :]
        difU_tot[i] = np.array(mean_u_wd_u_star[1].iloc[i]) * difU.iloc[i, :]
    difL_tot=difL_tot.T
    difU_tot=difU_tot.T
    cL_new = psd_dataframe_lower_wd_u_star_avg_dlogd[1] * dlogd - difL_tot
    cU_new = psd_dataframe_upper_wd_u_star_avg_dlogd[1] * dlogd - difU_tot

if x==2:
#Option 2
# New mean concent. of lower fidas in the eastern direction when the fetch starts for each friction velocity interval
    #cL_new = psd_dataframe_lower_wd_u_star_avg_dlogd[0] * dlogd - (dCL_dx * xeast)
    #cU_new = psd_dataframe_upper_wd_u_star_avg_dlogd[0] * dlogd - (dCU_dx * xeast)
    difL=(dCL_dx * xeast)/4.3
    difU=(dCU_dx * xeast)/4.3
    difL_tot=pd.DataFrame()
    difU_tot=pd.DataFrame()
    for i in range(len(mean_u_wd_u_star[1])):
        difL_tot[i] = np.array(mean_u_wd_u_star[1].iloc[i]) * difL.iloc[i, :]
        difU_tot[i] = np.array(mean_u_wd_u_star[1].iloc[i]) * difU.iloc[i, :]
    difL_tot=difL_tot.T
    difU_tot=difU_tot.T
    cL_new = psd_dataframe_lower_wd_u_star_avg_dlogd[1] * dlogd - difL_tot
    cU_new = psd_dataframe_upper_wd_u_star_avg_dlogd[1] * dlogd - difU_tot

# We normalize the cL_new and cU_new in number
cL_new_avg_dlogd, cL_new_avg_dlogd_norm, estandar_error_cL_new_dlogd, estandar_error_cL_new_dlogd_norm, nb_samples_used_cL_new_ = PSD_mean(
    cL_new, dlogd, 10, '', True, False, True, False)
cU_new_avg_dlogd, cU_new_avg_dlogd_norm, estandar_error_cU_new_dlogd, estandar_error_cU_new_dlogd_norm, nb_samples_used_cU_new_ = PSD_mean(
    cU_new, dlogd, 10, '', True, False, True, False)

# We transform psd from number to mass in micrograms/m³
cL_new = cL_new / pow(10, 6)  # we transform Particles/m³ to Particles/cm³ to make the transformation to mass
cL_new['Cn'] = cL_new.iloc[:, 0:(cL_new.shape[1])].sum(axis=1, min_count=1)
cL_new_mass = PSD_in_mass(cL_new, diameters, 'log_mean')
cL_new = cL_new * pow(10, 6)  # we transform Particles/cm³ to Particles/m³

cU_new = cU_new / pow(10, 6)  # we transform Particles/m³ to Particles/cm³ to make the transformation to mass
cU_new['Cn'] = cU_new.iloc[:, 0:(cU_new.shape[1])].sum(axis=1, min_count=1)
cU_new_mass = PSD_in_mass(cU_new, diameters, 'log_mean')
cU_new = cU_new * pow(10, 6)  # we transform Particles/cm³ to Particles/m³

# We normalize the cL_new and cU_new in mass
cL_new_mass_avg_dlogd, cL_new_mass_avg_dlogd_norm, estandar_error_cL_new_mass_dlogd, estandar_error_cL_new_mass_dlogd_norm, nb_samples_used_cL_new_mass_ = PSD_mean(
    cL_new_mass, dlogd, 10, '', True, True, True, False)
cU_new_mass_avg_dlogd, cU_new_mass_avg_dlogd_norm, estandar_error_cU_new_mass_dlogd, estandar_error_cU_new_mass_dlogd_norm, nb_samples_used_cU_new_mass_ = PSD_mean(
    cU_new_mass, dlogd, 10, '', True, True, True, False)

if x==1:
#Option 1
# We calculate Fdiff ~ CLwest - CUwest in number
    cLwest_minus_cUwest = psd_dataframe_lower_wd_u_star_avg_dlogd[1] - psd_dataframe_upper_wd_u_star_avg_dlogd[1]

if x==2:
#Option 2
# We calculate Fdiff ~ CLeast - CUeast in number
    cLwest_minus_cUwest = psd_dataframe_lower_wd_u_star_avg_dlogd[0] - psd_dataframe_upper_wd_u_star_avg_dlogd[0]


# We calculate Fdiff ~ CLwest - CUwest in mass
cLwest_minus_cUwest = cLwest_minus_cUwest * dlogd
cLwest_minus_cUwest['Cn'] = cLwest_minus_cUwest.iloc[:, 0:(cLwest_minus_cUwest.shape[1])].sum(axis=1, min_count=1)
cLwest_minus_cUwest = cLwest_minus_cUwest / pow(10,
                                                6)  # we transform Particles/m³ to Particles/cm³ to make the transformation to mass
cLwest_minus_cUwest_mass = PSD_in_mass(cLwest_minus_cUwest, diameters, 'log_mean')
cLwest_minus_cUwest = cLwest_minus_cUwest * pow(10, 6)  # we transform Particles/cm³ to Particles/m³


###We aggregate by two or three the intervals once the PSD has been transformed to mass
def aggregation_intervals_special(psd_dataframe_upper, psd_dataframe_lower, diameters, nb_group_int, last_col):
    psd_dataframe_upper_aggregate = pd.DataFrame()
    psd_dataframe_lower_aggregate = pd.DataFrame()
    diameters_aggregate_min = []
    diameters_aggregate_max = []
    if last_col == True:
        psd_dataframe_upper = psd_dataframe_upper.iloc[:, :-1]  # To not use last column that contains Cn
        psd_dataframe_lower = psd_dataframe_lower.iloc[:, :-1]
    for idx, i in enumerate(range(0, psd_dataframe_upper.shape[1], nb_group_int)):
        psd_dataframe_upper_aggregate[idx] = (psd_dataframe_upper.iloc[:, i:i + nb_group_int]).sum(axis=1, min_count=1)
        psd_dataframe_lower_aggregate[idx] = (psd_dataframe_lower.iloc[:, i:i + nb_group_int]).sum(axis=1, min_count=1)
        diameters_aggregate_min.append(diameters.diam_min[i])
        if nb_group_int == 4 and i == 60:
            diameters_aggregate_max.append(diameters.diam_max[i + nb_group_int - 2])
        else:
            diameters_aggregate_max.append(diameters.diam_max[i + nb_group_int - 1])

    diameters = pd.DataFrame({'diam_min': diameters_aggregate_min, 'diam_max': diameters_aggregate_max})
    # We calculate mean_diameter for each interval
    # diameters['diam_mean'] = diameters.diam_min + ((diameters.diam_max - diameters.diam_min) / 2)
    diameters['diam_mean'] = np.sqrt(diameters.diam_min * diameters.diam_max)
    return psd_dataframe_upper_aggregate, psd_dataframe_lower_aggregate, diameters


cLwest_minus_cUwest, cLwest_minus_cUwest_mass, diameters_aggreg = aggregation_intervals_special(cLwest_minus_cUwest,
                                                                                                cLwest_minus_cUwest_mass,
                                                                                                diameters,
                                                                                                nb_group_int=4,
                                                                                                last_col=True)
dlogd = [(math.log(diameters_aggreg.diam_max.iloc[idx] * pow(10, -6)) - math.log(
    diameters_aggreg.diam_min.iloc[idx] * pow(10, -6))) for idx in range(len(diameters_aggreg))]
cLwest_minus_cUwest['Cn'] = cLwest_minus_cUwest.iloc[:, 0:(cLwest_minus_cUwest.shape[1])].sum(axis=1, min_count=1)
cLwest_minus_cUwest_mass['Cn_mass'] = cLwest_minus_cUwest_mass.iloc[:, 0:(cLwest_minus_cUwest_mass.shape[1])].sum(
    axis=1, min_count=1)

cLwest_minus_cUwest_mass_dlogd = cLwest_minus_cUwest_mass.iloc[:, :-1] / dlogd
cLwest_minus_cUwest_dlogd = cLwest_minus_cUwest.iloc[:, :-1] / dlogd

# We normalize
cLwest_minus_cUwest_avg_dlogd, cLwest_minus_cUwest_avg_dlogd_norm, estandar_error_cLwest_minus_cUwest_dlogd, estandar_error_cLwest_minus_cUwest_dlogd_norm, nb_samples_used_cLwest_minus_cUwest_ = PSD_mean(
    cLwest_minus_cUwest, dlogd, 2, '', True, True, True, False)
cLwest_minus_cUwest_mass_avg_dlogd, cLwest_minus_cUwest_mass_avg_dlogd_norm, estandar_error_cLwest_minus_cUwest_mass_dlogd, estandar_error_cLwest_minus_cUwest_mass_dlogd_norm, nb_samples_used_cLwest_minus_cUwest_mass_ = PSD_mean(
    cLwest_minus_cUwest_mass, dlogd, 2, '', True, True, True, False)

# We calculate Fdiff_new~  CLnew_west - CUnew_west
cLnew_minus_cUnew = (cL_new.iloc[:, :-1] - cU_new.iloc[:, :-1])
cLnew_minus_cUnew['Cn'] = cLnew_minus_cUnew.iloc[:, 0:(cLnew_minus_cUnew.shape[1])].sum(axis=1, min_count=1)
cLnew_minus_cUnew = cLnew_minus_cUnew / pow(10,
                                            6)  # we transform Particles/m³ to Particles/cm³ to make the transformation to mass
cLnew_minus_cUnew_mass = PSD_in_mass(cLnew_minus_cUnew, diameters, 'log_mean')
cLnew_minus_cUnew = cLnew_minus_cUnew * pow(10, 6)  # we transform Particles/cm³ to Particles/m³

# We integrate the size bins
cLnew_minus_cUnew, cLnew_minus_cUnew_mass, diameters_aggreg = aggregation_intervals_special(cLnew_minus_cUnew,
                                                                                            cLnew_minus_cUnew_mass,
                                                                                            diameters, nb_group_int=4,
                                                                                            last_col=True)
cLnew_minus_cUnew['Cn'] = cLnew_minus_cUnew.iloc[:, 0:(cLnew_minus_cUnew.shape[1])].sum(axis=1, min_count=1)
cLnew_minus_cUnew_mass['Cn_mass'] = cLnew_minus_cUnew_mass.iloc[:, 0:(cLnew_minus_cUnew_mass.shape[1])].sum(axis=1,
                                                                                                            min_count=1)

cLnew_minus_cUnew_mass_dlogd = cLnew_minus_cUnew_mass.iloc[:, :-1] / dlogd
cLnew_minus_cUnew_dlogd = cLnew_minus_cUnew.iloc[:, :-1] / dlogd

# We normalize
cLnew_minus_cUnew_avg_dlogd, cLnew_minus_cUnew_avg_dlogd_norm, estandar_error_cLnew_minus_cUnew_dlogd, estandar_error_cLnew_minus_cUnew_dlogd_norm, nb_samples_used_cLnew_minus_cUnew = PSD_mean(
    cLnew_minus_cUnew, dlogd, 2, '', True, True, True, False)
cLnew_minus_cUnew_mass_avg_dlogd, cLnew_minus_cUnew_mass_avg_dlogd_norm, estandar_error_cLnew_minus_cUnew_mass_dlogd, estandar_error_cLnew_minus_cUnew_mass_dlogd_norm, nb_samples_used_cLnew_minus_cUnew_mass = PSD_mean(
    cLnew_minus_cUnew_mass, dlogd, 2, '', True, True, True, False)

colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey', 'black']

fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2)
fig.suptitle('xwest=100km xeast=10km')
for i in range(len(dCU_dx)):
    ax1.plot(diameters_aggreg.diam_mean, cLnew_minus_cUnew_dlogd.iloc[i, :], '-*', color=colors_lab[i],
             label='Friction velocity interval' + str(i))
ax1.set_xlabel('Mean diameter')
if x==1:
    ax1.set_ylabel('(cL_new_west - cU_new_west)/dlogd (#/m³)')  #'(cL_new_west - cU_new_west)/dlogd (#/m³)'
else:
    ax1.set_ylabel('(cL_new_east - cU_new_east)/dlogd (#/m³)')  #'(cL_new_west - cU_new_west)/dlogd (#/m³)'

ax1.set_xscale('log')
ax1.set_yscale('log')
ax1.set_ylim(10 ** 4, 6 * 10 ** 7)
ax1.grid(b=True, which='major', color='k', linestyle='-')
ax1.grid(b=True, which='minor', color='grey', linestyle='--')
ax1.legend()

for i in range(len(dCU_dx)):
    ax2.plot(diameters_aggreg.diam_mean, cLwest_minus_cUwest_dlogd.iloc[i, :], '-*', color=colors_lab[i],
             label='Friction velocity interval' + str(i))
ax2.set_xlabel('Mean diameter')
if x==1:
    ax2.set_ylabel('(cL_west - cU_west)/dlogd (#/m³)')  # '(cL_west - cU_west)/dlogd (#/m³)'
else:
    ax2.set_ylabel('(cL_east - cU_east)/dlogd (#/m³)') #'(cL_west - cU_west)/dlogd (#/m³)'
ax2.set_xscale('log')
ax2.set_yscale('log')
ax2.set_ylim(10 ** 4, 6 * 10 ** 7)
ax2.grid(b=True, which='major', color='k', linestyle='-')
ax2.grid(b=True, which='minor', color='grey', linestyle='--')
ax2.legend()

for i in range(len(dCU_dx)):
    if i < 3:
        continue
    ax3.plot(diameters_aggreg.diam_mean, cLnew_minus_cUnew_avg_dlogd_norm.iloc[i, :], '-*', color=colors_lab[i],
             label='Friction velocity interval' + str(i))
ax3.grid()
ax3.set_xlabel('Mean diameter')
if x==1:
    ax3.set_ylabel('Norm. (cL_new_west - cU_new_west)/dlogd in nb') #'Norm. (cL_new_west - cU_new_west)/dlogd in nb'
else:
    ax3.set_ylabel('Norm. (cL_new_east - cU_new_east)/dlogd in nb') #'Norm. (cL_new_west - cU_new_west)/dlogd in nb'
ax3.set_xscale('log')
# ax3.set_yscale('log')
ax3.set_ylim(10 ** -5, 0.7)
ax3.grid(b=True, which='major', color='k', linestyle='-')
ax3.grid(b=True, which='minor', color='grey', linestyle='--')
ax3.legend()

for i in range(len(dCU_dx)):
    if i < 3:
        continue
    ax4.plot(diameters_aggreg.diam_mean, cLwest_minus_cUwest_avg_dlogd_norm.iloc[i, :], '-*', color=colors_lab[i],
             label='Friction velocity interval' + str(i))
ax4.grid()
ax4.set_xlabel('Mean diameter')
if x==1:
    ax4.set_ylabel('Norm. (cL_west - cU_west)/dlogd in nb')  # 'Norm. (cL_west - cU_west)/dlogd in nb'
else:
    ax4.set_ylabel('Norm. (cL_east - cU_east)/dlogd in nb') #'Norm. (cL_west - cU_west)/dlogd in nb'
ax4.set_xscale('log')
# ax4.set_yscale('log')
ax4.set_ylim(10 ** -5, 0.7)
ax4.grid(b=True, which='major', color='k', linestyle='-')
ax4.grid(b=True, which='minor', color='grey', linestyle='--')
ax4.legend()

fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2)
fig.suptitle('xwest=100km xeast=10km')
for i in range(len(dCU_dx)):
    ax1.plot(diameters_aggreg.diam_mean, cLnew_minus_cUnew_mass_dlogd.iloc[i, :], '-*', color=colors_lab[i],
             label='Friction velocity interval' + str(i))
ax1.set_xlabel('Mean diameter')
if x==1:
    ax1.set_ylabel('(cL_new_west - cU_new_west)/dlogd (μg/m³)')  # '(cL_new_west - cU_new_west)/dlogd (μg/m³)'
else:
    ax1.set_ylabel('(cL_new_east - cU_new_east)/dlogd (μg/m³)') #'(cL_new_west - cU_new_west)/dlogd (μg/m³)'
ax1.set_xscale('log')
ax1.set_yscale('log')
ax1.set_ylim(10 ** -3, 5 * 10 ** 3)
ax1.grid(b=True, which='major', color='k', linestyle='-')
ax1.grid(b=True, which='minor', color='grey', linestyle='--')
ax1.legend()

for i in range(len(dCU_dx)):
    ax2.plot(diameters_aggreg.diam_mean, cLwest_minus_cUwest_mass_dlogd.iloc[i, :], '-*', color=colors_lab[i],
             label='Friction velocity interval' + str(i))
ax2.set_xlabel('Mean diameter')
if x==1:
    ax2.set_ylabel('(cL_west - cU_west)/dlogd (μg/m³)')  # '(cL_west - cU_west)/dlogd (μg/m³)'
else:
    ax2.set_ylabel('(cL_east - cU_east)/dlogd (μg/m³)') #'(cL_west - cU_west)/dlogd (μg/m³)'
ax2.set_xscale('log')
ax2.set_yscale('log')
ax2.set_ylim(10 ** -3, 5 * 10 ** 3)
ax2.grid(b=True, which='major', color='k', linestyle='-')
ax2.grid(b=True, which='minor', color='grey', linestyle='--')
ax2.legend()

for i in range(len(dCU_dx)):
    if i < 3:
        continue
    ax3.plot(diameters_aggreg.diam_mean, cLnew_minus_cUnew_mass_avg_dlogd_norm.iloc[i, :], '-*', color=colors_lab[i],
             label='Friction velocity interval' + str(i))
ax3.grid()
ax3.set_xlabel('Mean diameter')
if x==1:
    ax3.set_ylabel(
        'Norm. (cL_new_west - cU_new_west)/dlogd in mass')  # 'Norm. (cL_new_west - cU_new_west)/dlogd in mass'
else:
    ax3.set_ylabel('Norm. (cL_new_east - cU_new_east)/dlogd in mass') #'Norm. (cL_new_west - cU_new_west)/dlogd in mass'
ax3.set_xscale('log')
# ax3.set_yscale('log')
ax3.set_ylim(10 ** -5, 1.2)
ax3.grid(b=True, which='major', color='k', linestyle='-')
ax3.grid(b=True, which='minor', color='grey', linestyle='--')
ax3.legend()

for i in range(len(dCU_dx)):
    if i < 3:
        continue
    ax4.plot(diameters_aggreg.diam_mean, cLwest_minus_cUwest_mass_avg_dlogd_norm.iloc[i, :], '-*', color=colors_lab[i],
             label='Friction velocity interval' + str(i))
ax4.grid()
ax4.set_xlabel('Mean diameter')
if x==1:
    ax4.set_ylabel('Norm. (cL_west - cU_west)/dlogd in mass') #'Norm. (cL_west - cU_west)/dlogd in mass'
else:
    ax4.set_ylabel('Norm. (cL_east - cU_east)/dlogd in mass')  # 'Norm. (cL_west - cU_west)/dlogd in mass'
ax4.set_xscale('log')
# ax4.set_yscale('log')
ax4.set_ylim(10 ** -5, 1.2)
ax4.grid(b=True, which='major', color='k', linestyle='-')
ax4.grid(b=True, which='minor', color='grey', linestyle='--')
ax4.legend()
