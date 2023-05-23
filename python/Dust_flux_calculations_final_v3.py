#!/usr/bin/env python
import pandas as pd
import numpy as np
import datetime
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
import numpy as np
from Open_netcdf_files import open_psd_level2_netcdf, open_friction_vel_netcdf, open_datalogger_netcdf, open_any_netcdf
from collections import OrderedDict
from calculations_PSD import PSD_in_mass, PSD_mean, PSD_median, PSD_P10, PSD_P90, psd_classified_per_wd
from matplotlib.pyplot import cm
import math
from wind_direction_mean_functions import wind_components, mean_sdir
#from windrose import WindroseAxes, clean
#from windrose import WindAxes
import matplotlib.ticker as mticker
from matplotlib.ticker import AutoMinorLocator
from lamda_for_uncertainty import lamda_and_random_dev_calc
import copy
########################################################################################
########################################################################################

##For some applications we want to limit the interval to 0.20 to 17.78microns
# limit_int=True

##For some applications we want to reduce the number of intervals, aggregation by two intervals
# aggreg_int=False

##For some applications we want to use the original PSD of fidas 2 instead of the corrected values by intercomparison
# corrected_val=False

##We can use friction velocity from eddy covariance method or from law of the wall
# friction_vel='law' or 'ec'

#upper_limit_PSD_bin=73
#lower_limit_PSD_bin = 10

#method==1 means following Shao's notes which is:
# first Fc=Fdiff+Fdep(z1)=cte where z1 is the intermediate level between the two fidas
# second Femission+Fdep(z0)=Fdiff+Fdep(z1)
#Femission=Fdiff+Fdep(z1)-Fdepp(z0)=Fdiff-vs*c(z1)+c(z0)*(vs+1/Rb) where vs is the settling velocity and Rb resistance due to brownian motion

#method=2 means assuming an anology with resistances in serie
#Fdiff+Fdep(z1)=Femiss+Fdep(z0)
#Femiss=Fdiff+Fdep(z1)-F(dep(z0)=Fdiff-vs*c(z1)-c(z1)*(vs+1/(Ra+Rb+Ra*Rb*vs)) where Ra is the aerodynamic resistance

#only_pos_val = True means we only calculate emission flux when diff flux are completely positive from 0.42 micras
#method_diam='original_diameters'
#dust_shape='spheroids'
#ref_ind=3
#method=2
#z0_type=''
#model=''
#lower_limit_PSD_bin=10
#upper_limit_PSD_bin=73
#limit_int=True
#aggreg_int=False
#corrected_val=False
#friction_vel='law'
#only_pos_val=False
#heavy_corr=False
#local=True

def correction_heavy_particles(u_star_law_test,diameters):

    #u_star_law_test is only to identify the timestamps used for calculating the diffusive flux
    interval_of_study_start = '2019-09-04 00:00:00'
    interval_of_study_end = '2019-10-01 08:00:00'
    common_path = '/esarchive/scratch/cgonzal6'

    Freq = '20L'
    dat_nb = 2  # dat_nb=1 refers to datalogger1 and dat_nb=2 refers to datalogger2
    path = common_path+'/FRAGMENT_MOROCCO/data_organized/lev1b/3dsonics/w.nc'  # Path where it is w file
    w = open_datalogger_netcdf(path, Freq, dat_nb)
    w = w.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

    days_campaign = list(OrderedDict.fromkeys(list(w.index.day)))
    # function cov of python calculate the covariance by dividing per n-1 instead of n
    # when there is a nan automatically cov deletes that pair of data
    # min_periods=30000 makes that the covariance is only calculated when there are at least 10min of data. If this not happen then it is written a nan
    # we want to calculate the variance that it is the same as calculating the covariance of the same variable
    w01w01 = w.groupby(pd.Grouper(freq='15Min', closed='left', label='right')).apply(
        lambda x: x['w01'].cov(x['w01'], min_periods=30000))
    w01w01 = w01w01.loc[interval_of_study_start:interval_of_study_end]
    # w03w03 = w.groupby(pd.Grouper(freq='15Min', closed='left', label='right')).apply(
    #    lambda x: x['w03'].cov(x['w03'], min_periods=30000))
    #w03w03 = w03w03.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]

    del w

    # if fig12==False:
    #     path = common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/terminal_vel/terminal_vel_cunninghan_correction.nc'
    # else:
    #     path = common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/terminal_vel/terminal_vel_cunninghan_correction_mean_diam_modified_using_diameters_ellipsoids.nc'
    # terminal_vel = open_any_netcdf(path, 'terminal_vel')
    # terminal_vel = terminal_vel.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
    # terminal_vel = terminal_vel.iloc[:, 10:73]
    # terminal_vel = terminal_vel.T.reset_index(drop=True).T

    #We calculate the terminal velocity.
    #In esarchive we have already two files that could be directly used but to avoid mistakes when using the transformed diameters we calculate it here
    #these files are: '/FRAGMENT_MOROCCO/data_organized/lev2/terminal_vel/terminal_vel_cunninghan_correction_mean_diam_modified.nc'
    #'/FRAGMENT_MOROCCO/data_organized/lev2/terminal_vel/terminal_vel_cunninghan_correction_mean_diam_modified_using_diameters_ellipsoids.nc'
    # Open air density file
    rho_air = open_datalogger_netcdf(
        path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/air_density/rho.nc', Freq='1S',
        dat_nb=1)
    # Constants
    viscosity = 1.45 * 10 ** (-5)  # kinematic viscosity in m²/s
    rho_dust = 2500  # dust density=2500 kg/m³
    rho_air = rho_air.replace(-9999, np.nan)
    density_ratio = (rho_dust - rho_air.rho005) / rho_air.rho005  # particle-to-air density ratio defined as rho_dust/rho_air in kg/m³

    gravity = 9.8  # in m/s²

    mean_log_diam =np.sqrt(diameters.diam_min * diameters.diam_max)

    # As we use the 1second resolution of air_density, we have 1s density ratios and there are 78 size intervals
    # So terminal velocity is a matrix of timestamps x 78

    FREEMP = 0.065*10**(-6)  # free mean path length in m

    terminal_vel = pd.DataFrame()
    for idx, i in enumerate(mean_log_diam):
        print(i, idx)
        # CUNNINGHAN CORRECTION
        CC = 1 + ((2 * FREEMP / (i* 10 ** (-6))) * (1.257 + 0.4 * math.exp(-0.55 * i* 10 ** (-6) / FREEMP)))
        print(CC)
        terminal_vel[idx] = (CC*density_ratio * gravity * ((i * 10 ** (-6)) ** 2)) / (18 * viscosity)
    terminal_vel_avg15min = terminal_vel.resample('15min', label='right').mean()  # from 00:00:00.00 to 00:14:59.98
    terminal_vel_avg15min = terminal_vel_avg15min.loc[interval_of_study_start:interval_of_study_end]
    correction_heavy_1m = pd.DataFrame(index=terminal_vel_avg15min.index)
    # correction_heavy_3m = pd.DataFrame(index=w03w03.index)
    # correction_heavy_1m_cte = pd.DataFrame(index=w01w01.index)

    # We will calculate the correcting term using the variance of vertical wind at 1m
    for idx, i in enumerate(range((terminal_vel_avg15min).shape[1])):
        print(i, idx)
        correction_heavy_1m[idx] = (1 + ((terminal_vel_avg15min.iloc[:, idx]) ** 2 / (w01w01))) ** (-1 / 2)
        # correction_heavy_1m_cte[idx] = (1+((np.array(terminal_vel_cte[idx]))**2/(w01w01)))**(-1/2)
        # correction_heavy_3m[idx] = (1+((terminal_vel_avg15min[idx])**2/(w03w03)))**(-1/2)

    #We select only the timestamps used for the diffusive flux
    correction_heavy_1m.iloc[u_star_law_test.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    correction_heavy_1m_mean = correction_heavy_1m.mean(skipna=True, axis=0)
    correction_heavy_1m_std = correction_heavy_1m.std(skipna=True, axis=0)
    return correction_heavy_1m_mean,correction_heavy_1m_std


def calculations_dust_fluxes(u_star_law_test,correction_fidasU,local,diameter,psd_dataframe_uppe,psd_dataframe_lowe,method,z0_type, model,lower_limit_PSD_bin,upper_limit_PSD_bin,limit_int,heavy_corr, aggreg_int, corrected_val, friction_vel,only_pos_val,new_test):
    #u_star_law_test is the u* only for the timestamps used for the diffusive flux
    # This variable is useful when we want to apply the correction for heavy particles
    # because for this correction we apply a mean per size bin only for the timestamps of the diffusive flux
    if local==True:
        common_path = '/home/cgonzal6/Documents'
    else:
        common_path = '/esarchive/scratch/cgonzal6'

    psd_dataframe_upper=copy.deepcopy(psd_dataframe_uppe)
    psd_dataframe_lower=copy.deepcopy(psd_dataframe_lowe)
    if psd_dataframe_lower.columns[-1]=='Cn':
        psd_dataframe_upper=psd_dataframe_upper.iloc[:,:-1]
        psd_dataframe_lower = psd_dataframe_lower.iloc[:, :-1]
    diameters=copy.deepcopy(diameter)
    diameters['diam_mean'] = np.sqrt(diameters.diam_min * diameters.diam_max)
    # STEP 1: ESTIMATE DIFFUSIVE FLUX
    # correction_heavy= (1+(bheta² * w_t² / (sigma_w)²)⁻(1/2)
    # dif_conc_mass = concen_lower-concen_upper in micrograms/m³
    # F_diffusive=Correction_heavy_part* u_star * k_von_karman*  (dif_conc_nb) / (ln(z_upper/z_lower)-psi_m(z_upper/ L)+psi_m (z_lower/L)

    # We start calculating the term dif_conc_mass
    # We open netcdf files of PSD from fidas1_upper and fidas2_lower
    # PSD are in particles/cm³
    # Specify the path of the file that you want to open
    # if corrected_val == True:
    #     path_lower = [
    #         common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190903_111500_corrected.nc',
    #         common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190907_111500_corrected.nc']
    # else:
    #     path_lower = [
    #         common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190903_111500.nc',
    #         common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190907_111500.nc']
    #
    # path_upper = [
    #     common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190903_111500.nc',
    #     common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190907_111500.nc']
    # psd_dataframe_upper = pd.DataFrame()
    # psd_dataframe_lower = pd.DataFrame()
    #
    # # We open and combine both files (from 3rd to 7th Sept and from 7th Sept to 1st Oct)
    # for i in range(len(path_lower)):
    #     ### We open all the netcdf files of the campaign and save each one in one element of a list (array of arrays)
    #     psd_dataframe_upper_aux, diameters = open_psd_level2_netcdf(path_upper[i])
    #     psd_dataframe_lower_aux, diameters = open_psd_level2_netcdf(path_lower[i])
    #     psd_dataframe_upper = psd_dataframe_upper.append(psd_dataframe_upper_aux)
    #     psd_dataframe_lower = psd_dataframe_lower.append(psd_dataframe_lower_aux)
    #
    # del psd_dataframe_upper_aux, psd_dataframe_lower_aux
    # # We fill the gaps between files with nans
    # psd_dataframe_upper = psd_dataframe_upper.reindex(
    #     pd.date_range(start=psd_dataframe_upper.index[0], end=psd_dataframe_upper.index[-1], freq='15min'))
    # psd_dataframe_lower = psd_dataframe_lower.reindex(
    #     pd.date_range(start=psd_dataframe_lower.index[0], end=psd_dataframe_lower.index[-1], freq='15min'))
    #
    # # We replace -9999 values by nans
    # psd_dataframe_upper = psd_dataframe_upper.replace(-9999, np.nan)
    # psd_dataframe_lower = psd_dataframe_lower.replace(-9999, np.nan)
    #
    # #We want the sqrt(dmin*dmax) as diam_mean
    # diameters['diam_mean'] = np.sqrt(diameters.diam_min * diameters.diam_max)
    #
    # #We focus on the following period
    # interval_of_study_start = '2019-09-04 00:00:00'
    # interval_of_study_end = '2019-10-01 08:00:00'
    # psd_dataframe_upper = psd_dataframe_upper.loc[interval_of_study_start:interval_of_study_end]
    # psd_dataframe_lower = psd_dataframe_lower.loc[interval_of_study_start:interval_of_study_end]

    # if aggreg_int == True:
    #     path = common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/terminal_vel/terminal_vel_aggregated_intervals.nc'
    #     terminal_vel = open_any_netcdf(path, 'terminal_vel')
    #     terminal_vel = terminal_vel.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
    # else: # We read netcdf file for terminal velocity with cunninghan's correction
    #     if fig12==False:
    #         path = common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/terminal_vel/terminal_vel_cunninghan_correction_mean_diam_modified.nc'
    #     else:
    #         path = common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/terminal_vel/terminal_vel_cunninghan_correction_mean_diam_modified_using_diameters_ellipsoids.nc'
    #
    #     terminal_vel = open_any_netcdf(path, 'terminal_vel')
    #     terminal_vel = terminal_vel.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

    #We calculate the terminal velocity.
    #In esarchive we have already two files that could be directly used but to avoid mistakes when using the transformed diameters we calculate it here
    #these files are: '/FRAGMENT_MOROCCO/data_organized/lev2/terminal_vel/terminal_vel_cunninghan_correction_mean_diam_modified.nc'
    #'/FRAGMENT_MOROCCO/data_organized/lev2/terminal_vel/terminal_vel_cunninghan_correction_mean_diam_modified_using_diameters_ellipsoids.nc'
    # Open air density file
    rho_air = open_datalogger_netcdf(
        path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/air_density/rho.nc', Freq='1S',
        dat_nb=1)
    # Constants
    viscosity = 1.45 * 10 ** (-5)  # kinematic viscosity in m²/s
    rho_dust = 2500  # dust density=2500 kg/m³
    rho_air = rho_air.replace(-9999, np.nan)
    density_ratio = (rho_dust - rho_air.rho005) / rho_air.rho005  # particle-to-air density ratio defined as rho_dust/rho_air in kg/m³

    gravity = 9.8  # in m/s²

    mean_log_diam =np.sqrt(diameters.diam_min * diameters.diam_max)

    # As we use the 1second resolution of air_density, we have 1s density ratios and there are 78 size intervals
    # So terminal velocity is a matrix of timestamps x 78

    FREEMP = 0.065*10**(-6)  # free mean path length in m

    terminal_vel = pd.DataFrame()
    for idx, i in enumerate(mean_log_diam):
        print(i, idx)
        # CUNNINGHAN CORRECTION
        CC = 1 + ((2 * FREEMP / (i* 10 ** (-6))) * (1.257 + 0.4 * math.exp(-0.55 * i* 10 ** (-6) / FREEMP)))
        print(CC)
        terminal_vel[idx] = (CC*density_ratio * gravity * ((i * 10 ** (-6)) ** 2)) / (18 * viscosity)

    # #Sometimes we want to use different diameters than those measured by the fidas
    # def load_diameters(method,dust_shape,i):
    #     #method can be 'Yue' or 'Jeronimo'
    #     # shape='sphere' or shape='ellipsoid' in case of Yue
    #     # i represent different refraction indexes
    #     # i=0 original diameters of fidas
    #     # i=1 corrected diameters with k=0.001i
    #     # i=2 corrected diameters with k=0.0015i
    #     # i=3 corrected diameters with k=0.002i
    #     # i=4 corrected diameters with k=0.0025i
    #     # i=5 corrected diameters with k=0.003i
    #
    #     # shape='spheroids in case of Jeronimo
    #     # for Jerónimo refractive index 1.49 k=0.00015i
    #
    #     if method=='Yue':
    #         if dust_shape=='sphere':
    #             diam_file = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/data_processing_documentation/fidas_diameters_correction_sphere.txt'
    #         else: #this means assuming ellipsoids
    #             diam_file = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/data_processing_documentation/fidas_diameters_correction_ellipsoid.txt'
    #
    #         new_diam_file=pd.read_csv(diam_file,sep=' ',header=None) #necessary for Yue file
    #         new_diam_file = new_diam_file.iloc[:, :-1]
    #
    #         if dust_shape == 'ellipsoid' and i == 3:
    #             # When transforming the diameters sometimes the maximum diameter is higher than min diameter
    #             # for this reason we use a linear regrssion to calculate valid corrected diameters
    #             # model = LinearRegression().fit(np.log(np.array(new_diam_file.iloc[:,0])).reshape((-1, 1)),
    #             #                                                  np.log(np.array(new_diam_file.iloc[:,i])))
    #             # intercept = model.intercept_  # intercept
    #             # slope = (model.coef_).item()  # slope
    #             # corr, _ = pearsonr(new_diam_file.iloc[:, 0], new_diam_file.iloc[:, i])
    #             # print(corr)
    #             plt.figure()
    #             plt.plot((new_diam_file.iloc[:, 0]), (new_diam_file.iloc[:, i]), color='red')
    #             # adjustment to polynom of 2nd degree in the range <0.45316 microns
    #             z = np.polyfit((new_diam_file.iloc[0:18, 0]), (new_diam_file.iloc[0:18, i]), 2)
    #             plt.plot((new_diam_file.iloc[0:18, 0]),
    #                      z[0] * (new_diam_file.iloc[0:18, 0]) ** 2 + z[1] * (new_diam_file.iloc[0:18, 0]) + z[2],
    #                      color='blue')
    #             new_values1 = np.array(
    #                 z[0] * (new_diam_file.iloc[0:18, 0]) ** 2 + z[1] * (new_diam_file.iloc[0:18, 0]) + z[2])
    #             # r
    #             correlation = np.corrcoef((new_diam_file.iloc[:, 0]), (new_diam_file.iloc[:, i]))[0, 1]
    #             # r-squared
    #             r_squared = correlation ** 2
    #             print(r_squared)
    #             # adjustment to polynom of 2nd degree in the range <1 microns
    #             # z = np.polyfit((new_diam_file.iloc[0:23, 0]), (new_diam_file.iloc[0:23, i]), 2)
    #             # plt.plot((new_diam_file.iloc[0:23, 0]),
    #             #         z[0] * (new_diam_file.iloc[0:23, 0]) ** 2 + z[1] * (new_diam_file.iloc[0:23, 0]) + z[2])
    #             # new_values1=np.array(z[0] * (new_diam_file.iloc[0:23, 0]) ** 2 + z[1] * (new_diam_file.iloc[0:23, 0]) + z[2])
    #             # adjustment to polynom of 6th degree in the range 1 to 10 microns
    #             # z = np.polyfit((new_diam_file.iloc[22:55, 0]), (new_diam_file.iloc[22:55, i]), 6)
    #             # plt.plot((new_diam_file.iloc[22:55, 0]),
    #             #         z[0] * (new_diam_file.iloc[22:55, 0]) ** 6 + z[1] * (new_diam_file.iloc[22:55, 0]) ** 5 + z[2] * (
    #             #             new_diam_file.iloc[22:55, 0]) ** 4 + z[3] * (new_diam_file.iloc[22:55, 0]) ** 3 + z[4] * (
    #             #             new_diam_file.iloc[22:55, 0]) ** 2 + z[5] * (new_diam_file.iloc[22:55, 0]) + z[6])
    #             # new_values2=np.array(z[0] * (new_diam_file.iloc[22:55, 0]) ** 6 + z[1] * (new_diam_file.iloc[22:55, 0]) ** 5 + z[2] * (
    #             #             new_diam_file.iloc[22:55, 0]) ** 4 + z[3] * (new_diam_file.iloc[22:55, 0]) ** 3 + z[4] * (
    #             #             new_diam_file.iloc[22:55, 0]) ** 2 + z[5] * (new_diam_file.iloc[22:55, 0]) + z[6])
    #             # adjustment to polynom of 2nd degree in the range >0.45316 microns and <10 microns
    #             z = np.polyfit((new_diam_file.iloc[17:56, 0]), (new_diam_file.iloc[17:56, i]), 2)
    #             plt.plot((new_diam_file.iloc[17:56, 0]),
    #                      z[0] * (new_diam_file.iloc[17:56, 0]) ** 2 + z[1] * (new_diam_file.iloc[17:56, 0]) + z[2],
    #                      color='orange')
    #             new_values2 = np.array(
    #                 z[0] * (new_diam_file.iloc[17:56, 0]) ** 2 + z[1] * (new_diam_file.iloc[17:56, 0]) + z[2])
    #             # r
    #             correlation = np.corrcoef((new_diam_file.iloc[17:56, 0]), (new_diam_file.iloc[17:56, i]))[0, 1]
    #             # r-squared
    #             r_squared = correlation ** 2
    #             print(r_squared)
    #
    #             # adjustment to polynom of 2nd degree in the range >10 microns
    #             z = np.polyfit((new_diam_file.iloc[55:, 0]), (new_diam_file.iloc[55:, i]), 2)
    #             plt.plot((new_diam_file.iloc[55:, 0]),
    #                      z[0] * (new_diam_file.iloc[55:, 0]) ** 2 + z[1] * (new_diam_file.iloc[55:, 0]) + z[2])
    #             new_values3 = np.array(
    #                 z[0] * (new_diam_file.iloc[55:, 0]) ** 2 + z[1] * (new_diam_file.iloc[55:, 0]) + z[2])
    #             # r
    #             correlation = np.corrcoef((new_diam_file.iloc[55:, 0]), (new_diam_file.iloc[55:, i]))[0, 1]
    #             # r-squared
    #             r_squared = correlation ** 2
    #             print(r_squared)
    #
    #             new_diameters_mean_04 = (new_values1[-1] + new_values2[0]) / 2
    #             new_diameters_mean_10 = (new_values2[-1] + new_values3[0]) / 2
    #
    #             diameters_after_fit = np.array(new_values1)
    #             diameters_after_fit[-1] = new_diameters_mean_04
    #             new_values2 = np.delete(new_values2, 0)
    #             diameters_after_fit = np.append(diameters_after_fit, new_values2)
    #             diameters_after_fit[-1] = new_diameters_mean_10
    #             new_values3 = np.delete(new_values3, 0)
    #             diameters_after_fit = np.append(diameters_after_fit, new_values3)
    #
    #             plt.plot(new_diam_file.iloc[:, 0], diameters_after_fit, color='cyan')
    #             # plt.scatter(np.log(new_diam_file.iloc[:,0]),np.log(new_diam_file.iloc[:,i]))
    #             plt.xlabel('D_before')
    #             plt.ylabel('D_after Yue')
    #             plt.yscale('log')
    #             plt.xscale('log')
    #             plt.ylim(0.1, 30)
    #             plt.grid()
    #             # plot regression line
    #             # plt.plot(Q_avg15min, slope * Q_avg15min + intercept, color='brown', linewidth=2)
    #             # x = np.linspace(new_diam_file.iloc[:, 0].min(), new_diam_file.iloc[:, 0].max(), 1000000)
    #             # plt.scatter(np.log(x), slope * np.log(x) + intercept, color='grey', s=1, alpha=0.6, zorder=0)
    #             # plt.text(0.0001, 3, 'log(D$_{{after Yue})}$=(%.2e)*log(D$_{{before})}$+ %.2e' % (slope, intercept),
    #             #         color='grey',
    #             #         size=15)
    #             # new_diams=np.exp(slope * np.log(new_diam_file.iloc[:,0]) + intercept)
    #
    #             diameters = pd.DataFrame(
    #                 {'diam_min': (diameters_after_fit[:-1]), 'diam_max': (diameters_after_fit[1:])})
    #             diameters['diam_mean'] = np.sqrt(diameters.diam_min * diameters.diam_max)
    #         else:
    #             diameters = pd.DataFrame(
    #                 {'diam_min': np.array(new_diam_file.iloc[:-1, i]), 'diam_max': np.array(new_diam_file.iloc[1:, i])})
    #             diameters['diam_mean'] = np.sqrt(diameters.diam_min * diameters.diam_max)
    #     else: #Applying Jeronimo's transformations
    #         diam_file = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/data_processing_documentation/diameter_spheroids_fix_arAR146HWR045ref149_00015_jeronimo.txt'
    #         #diam_file = '/home/cgonzal6/Documents/FRAGMENT_MOROCCO/diameter_spheroids_fix_arAR146HWR045ref149_00015_jeronimo.txt'
    #         new_diam_file = pd.read_csv(diam_file, sep='\t', header=None)
    #         diameters = pd.DataFrame(
    #             {'diam_min': np.array(new_diam_file.iloc[:-1, 1]), 'diam_max': np.array(new_diam_file.iloc[1:, 1])})
    #         diameters['diam_mean'] = np.sqrt(diameters.diam_min * diameters.diam_max)
    #
    #     return diameters
    #
    # if method_diam=='Yue' or method_diam=='Jeronimo':
    #     diameters_after_conversion=load_diameters(method_diam,dust_shape,ref_ind)
    #     if method_diam=='Yue':
    #         diameters.diam_min[10:74] = np.array(diameters_after_conversion.diam_min)
    #         diameters.diam_max[10:74] = np.array(diameters_after_conversion.diam_max)
    #         diameters.diam_mean[10:74] = np.array(diameters_after_conversion.diam_mean)
    #     if method_diam=='Jeronimo':
    #         diameters.diam_min[0:-1] = np.array(diameters_after_conversion.diam_min)
    #         diameters.diam_max[0:-1] = np.array(diameters_after_conversion.diam_max)
    #         diameters.diam_mean[0:-1] = np.array(diameters_after_conversion.diam_mean)
    #
    # ##For some applications we want to limit the interval to 0.20 to 17.78microns or 19.10microns
    # #upper_limit_bin=73 if we want to group later by 3 contiguous bins
    # #upper_llimit_bin=72 if we want to group ñater by 2 contiguous bins  or without grouping
    # if limit_int == True:
    #     psd_dataframe_upper = psd_dataframe_upper.iloc[:, 10:upper_limit_PSD_bin]
    #     psd_dataframe_upper = psd_dataframe_upper.T.reset_index(drop=True).T
    #     psd_dataframe_lower = psd_dataframe_lower.iloc[:, 10:upper_limit_PSD_bin]
    #     psd_dataframe_lower = psd_dataframe_lower.T.reset_index(drop=True).T
    #     diameters = diameters[10:upper_limit_PSD_bin].reset_index(drop=True)
    # if aggreg_int == True:
    #     terminal_vel = terminal_vel.iloc[:, 5:36]
    #     terminal_vel = terminal_vel.T.reset_index(drop=True).T
    # else:
    #     terminal_vel = terminal_vel.iloc[:, 10:upper_limit_PSD_bin]
    #     terminal_vel = terminal_vel.T.reset_index(drop=True).T

    ###We aggregate by two the intervals
    def aggregation_intervals(psd_dataframe_upper, psd_dataframe_lower, diameters):
        psd_dataframe_upper_aggregate = pd.DataFrame()
        psd_dataframe_lower_aggregate = pd.DataFrame()
        diameters_aggregate_min = []
        diameters_aggregate_max = []
        for idx, i in enumerate(range(0, psd_dataframe_upper.shape[1], 2)):
            psd_dataframe_upper_aggregate[idx] = (psd_dataframe_upper.iloc[:, i:i + 2]).sum(axis=1, min_count=2)
            psd_dataframe_lower_aggregate[idx] = (psd_dataframe_lower.iloc[:, i:i + 2]).sum(axis=1, min_count=2)
            diameters_aggregate_min.append(diameters.iloc[i, 0])
            diameters_aggregate_max.append(diameters.iloc[i + 1, 2])

        diameters = pd.DataFrame({'diam_min': diameters_aggregate_min, 'diam_max': diameters_aggregate_max})
        # We calculate mean_diameter for each interval
        diameters['diam_mean'] = diameters.diam_min + ((diameters.diam_max - diameters.diam_min) / 2)
        return psd_dataframe_upper_aggregate, psd_dataframe_lower_aggregate, diameters

    if aggreg_int == True:
        psd_dataframe_upper, psd_dataframe_lower, diameters = aggregation_intervals(psd_dataframe_upper,
                                                                                    psd_dataframe_lower, diameters)

    if correction_fidasU==True:
        # this is for calculating the parameter of correction during the intercomparison period
        lambdas_nb, lambdas_mass, std_random_dev_nb, std_random_dev_mass,a_nb,b_nb,a_mass,b_mass = lamda_and_random_dev_calc(local,
                                                                                                     limit_lambda=False,
                                                                                                     aggreg_int=False)
        psd_dataframe_upper=psd_dataframe_upper*lambdas_nb

    # We calculate the difference between lower and upper concentrations
    dif_conc_nb = psd_dataframe_lower - psd_dataframe_upper
    dif_percent_conc_nb_pos=dif_conc_nb[dif_conc_nb>0]*100/(psd_dataframe_lower)
    dif_percent_conc_nb_neg=abs(dif_conc_nb[dif_conc_nb<0])*100/(psd_dataframe_upper)


    # We transfor the concentrations to micrograms/m³ because original files are in particles/cm³
    dif_conc_nb['Cn'] = dif_conc_nb.iloc[:, 0:(dif_conc_nb.shape[1])].sum(axis=1,min_count=1)
    dif_conc_mass = PSD_in_mass(dif_conc_nb, diameters, 'log_mean')

    # Then we calculate the term correction_heavy
    # We do a 15-min average
    terminal_vel_avg15min = terminal_vel.resample('15min', label='right').mean()  # from 00:00:00.00 to 00:14:59.98
    terminal_vel_avg15min = terminal_vel_avg15min.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]


    # We calculate mean_log_diameter for each interval
    #mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
    #            np.log(diameters.diam_max) - np.log(diameters.diam_min))
    mean_log_diam = np.sqrt(diameters.diam_min * diameters.diam_max)

    if heavy_corr==True:
        # Freq = '20L'
        # dat_nb = 2  # dat_nb=1 refers to datalogger1 and dat_nb=2 refers to datalogger2
        # path = common_path+'/FRAGMENT_MOROCCO/data_organized/lev1b/3dsonics/w.nc'  # Path where it is w file
        # w = open_datalogger_netcdf(path, Freq, dat_nb)
        # w = w.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
        #
        # days_campaign = list(OrderedDict.fromkeys(list(w.index.day)))
        # # function cov of python calculate the covariance by dividing per n-1 instead of n
        # # when there is a nan automatically cov deletes that pair of data
        # # min_periods=30000 makes that the covariance is only calculated when there are at least 10min of data. If this not happen then it is written a nan
        # # we want to calculate the variance that it is the same as calculating the covariance of the same variable
        # w01w01 = w.groupby(pd.Grouper(freq='15Min', closed='left', label='right')).apply(
        #     lambda x: x['w01'].cov(x['w01'], min_periods=30000))
        # w01w01 = w01w01.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]
        # # w03w03 = w.groupby(pd.Grouper(freq='15Min', closed='left', label='right')).apply(
        # #    lambda x: x['w03'].cov(x['w03'], min_periods=30000))
        # #w03w03 = w03w03.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]
        #
        # del w
        # correction_heavy_1m = pd.DataFrame(index=terminal_vel_avg15min.index)
        # # correction_heavy_3m = pd.DataFrame(index=w03w03.index)
        # # correction_heavy_1m_cte = pd.DataFrame(index=w01w01.index)
        #
        # # We will calculate the correcting term using the variance of vertical wind at 1m
        # for idx, i in enumerate(mean_log_diam):
        #     print(i, idx)
        #     correction_heavy_1m[idx] = (1 + ((terminal_vel_avg15min.iloc[:, idx]) ** 2 / (w01w01))) ** (-1 / 2)
        #     # correction_heavy_1m_cte[idx] = (1+((np.array(terminal_vel_cte[idx]))**2/(w01w01)))**(-1/2)
        #     # correction_heavy_3m[idx] = (1+((terminal_vel_avg15min[idx])**2/(w03w03)))**(-1/2)
        correction_heavy_1m,correction_heavy_1m_std=correction_heavy_particles(u_star_law_test,diameters) #mean correction taking into account the timestamps of diffusive flux
    else:
        correction_heavy_1m = pd.DataFrame(index=terminal_vel_avg15min.index)
        # correction_heavy_3m = pd.DataFrame(index=w03w03.index)
        # correction_heavy_1m_cte = pd.DataFrame(index=w01w01.index)

        # We will calculate the correcting term using the variance of vertical wind at 1m
        for idx, i in enumerate(mean_log_diam):
            print(i, idx)
            correction_heavy_1m[idx] = (terminal_vel_avg15min.iloc[:, idx]/(terminal_vel_avg15min.iloc[:, idx]) )
        #added on 23feb2023 to be consistent with the if before
        correction_heavy_1m = correction_heavy_1m.mean(skipna=True, axis=0)

    # correction_heavy_1m_mean= correction_heavy_1m.mean(skipna=True, axis=0)
    # correction_heavy_3m_mean= correction_heavy_3m.mean(skipna=True, axis=0)
    # correction_heavy_1m_cte_mean=correction_heavy_1m_cte.mean(skipna=True, axis=0)

    ###We load friction velocity data, L and z0
    # Specify the path of the file that you want to open
    if friction_vel == 'law':
        path_u = common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/u_star_law.nc'
        #path_u = common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/u_star_law_old_stab_funct.nc'
    else:
        path_u = common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/u_star_1m_ec.nc'

    path_L = common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/L_law.nc'
    #path_L = common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/L_law_old_stab_funct.nc'
    path_z0 = common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/z0_law.nc'
    #path_z0 = common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/z0_old_stab_funct.nc'


    u_star_law = open_friction_vel_netcdf(path_u)
    u_star_law = u_star_law.rename(columns={'u_star_1m_ec': 'u_star_law'})
    L_law = (open_friction_vel_netcdf(path_L))
    z0_law = (open_friction_vel_netcdf(path_z0))

    # We select only the periods where we have fidas data
    u_star_law = u_star_law.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]
    L_law = L_law.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]
    z0_law = z0_law.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]
    # correction_heavy_1m = correction_heavy_1m.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]

    # We replace -9999 values by nans
    u_star_law = u_star_law.replace(-9999, np.nan)
    L_law = L_law.replace(-9999, np.nan)
    z0_law = z0_law.replace(-9999, np.nan)

    # zeta=z/L
    # Upper fidas was placed at 3.47m
    # Lower fidas was placed at 1.83m from 7th Sept 2019 at 10:15:00UTC==zeta_lower.index[380] Take care! This is only true if we start the measurements on 2019-09-03 11:15:00
    # Before lower fidas was placed at 1,69m

    z = pd.DataFrame({'upper': [3.47] * L_law.shape[0], 'lower': [1.83] * L_law.shape[0]}, index=L_law.index)
    #z.lower[z.index[0]:z.index[380]] = 1.69
    z.lower.loc['2019-09-04 00:00:00':'2019-09-07 10:15:00'] = 1.69

    def psi_m_and_psi_h(z, L, z0, sim_type):
        # sim_type= Similarity function type  sim_type == 'Businger' or sim_type== 'Högstrom'
        zeta = z / L
        zeta0 = z0 / L

        if zeta > 0:  # stable conditions(L > 0)
            if sim_type == 'Businger':
                #first version of paper
                #psi_m = -4.7 * zeta  # Following Businger (1971)
                #psi_h = 0.26 * np.log(z / z0) - 4.7 * zeta
                #updating stability functions
                psi_m = -4.7 * (zeta - zeta0)  # Following Businger (1971)
                psi_h = 0.26 * np.log(z / z0) - 4.7 * (zeta - zeta0)
            if sim_type == 'Högstrom':
                # first version of paper
                #psi_m = -6 * zeta  # Following Businger+Högström(1988)
                #psi_h = 0.05 * np.log(z / z0) - 7.8 * zeta
                # updating stability functions
                psi_m = -6 * (zeta - zeta0)  # Following Businger+Högström(1988)
                psi_h = 0.05 * np.log(z / z0) - 7.8 * (zeta - zeta0)

        else:  # neutral (L -> infinity) and unstable (L < 0)  u=u*/k* [ln(z/z0)-psi_m] We apply Benoit(1977) expressions
            if sim_type == 'Businger':
                sigma = (1 - (15 * zeta)) ** (1 / 4)
                sigma0 = (1 - (15 * zeta0)) ** (1 / 4)
                psi_m = -np.log(
                    ((sigma0 ** 2 + 1) * ((sigma0 + 1) ** 2)) / ((sigma ** 2 + 1) * ((sigma + 1) ** 2))) - 2 * (
                                    np.arctan(sigma) - np.arctan(sigma0))
                lambd = (1 - (9 * zeta)) ** (1 / 2)
                lambda0 = (1 - (9 * zeta0)) ** (1 / 2)
                psi_h = 0.26 * np.log(z / z0) - 1.48 * np.log((lambda0 + 1) / (lambd + 1))

            if sim_type == 'Högstrom':
                sigma = (1 - (19.3 * zeta)) ** (1 / 4)
                sigma0 = (1 - (19.3 * zeta0)) ** (1 / 4)
                psi_m = -np.log(
                    ((sigma0 ** 2 + 1) * ((sigma0 + 1) ** 2)) / ((sigma ** 2 + 1) * ((sigma + 1) ** 2))) - 2 * (
                                    np.arctan(sigma) - np.arctan(sigma0))
                lambd = (1 - (11.6 * zeta)) ** (1 / 2)
                lambda0 = (1 - (11.6 * zeta0)) ** (1 / 2)
                psi_h = 0.05 * np.log(z / z0) - 1.9 * np.log((lambda0 + 1) / (lambd + 1))

        return psi_m, psi_h

    psi_m_total_upper = []
    psi_m_total_lower = []
    psi_h_total_upper = []
    psi_h_total_lower = []
    for i in L_law.index:
        print(i)
        psi_m_upper, psi_h_upper = psi_m_and_psi_h(z.upper.loc[i], L_law.L_law.loc[i], z0_law.z0_law.loc[i], 'Högstrom')
        psi_m_lower, psi_h_lower = psi_m_and_psi_h(z.lower.loc[i], L_law.L_law.loc[i], z0_law.z0_law.loc[i], 'Högstrom')
        psi_m_total_upper.append(psi_m_upper)
        psi_m_total_lower.append(psi_m_lower)
        psi_h_total_upper.append(psi_h_upper)
        psi_h_total_lower.append(psi_h_lower)

    psi_m_total = pd.DataFrame({'upper': psi_m_total_upper, 'lower': psi_m_total_lower}, index=z.index)
    psi_h_total = pd.DataFrame({'upper': psi_h_total_upper, 'lower': psi_h_total_lower}, index=z.index)

    kappa = 0.4

    log_heights = pd.DataFrame({'log_heights': [np.log(3.47 / 1.83)] * L_law.shape[0]}, index=L_law.index)
    #log_heights.log_heights[log_heights.index[0]:log_heights.index[380]] = np.log(3.47 / 1.69)
    log_heights.log_heights.loc['2019-09-04 00:00:00':'2019-09-07 10:15:00'] = np.log(3.47 / 1.69)

    dif_conc_mass.drop(['Cn_mass'], axis=1, inplace=True)
    dif_conc_nb.drop(['Cn'], axis=1, inplace=True)
    F_diffusive_mass = pd.DataFrame()
    F_diffusive_nb = pd.DataFrame()
    F_diffusive_mass_without_heavy_correction = pd.DataFrame()
    F_diffusive_nb_without_heavy_correction = pd.DataFrame()
    cte_uncert = pd.DataFrame()

    #Instead of using the correction of heavy particles for each timestep and bin we calculate a mean for each bin during the whole campaign
    ###############################################
    #correction_heavy_1m=correction_heavy_1m.mean()
    ###############################################
    # We finally estimate the diffusive flux
    for idx, i in enumerate(diameters.diam_mean):
        print(idx, i)
        # dif_conc_mass is in micrograms/m³
        # dif_conc_nb is in particles/cm³ so we multiply by *pow(10, 6) in order to have it in particles/m³
        #F_diffusive_mass[idx] = (correction_heavy_1m.iloc[:, idx] * u_star_law.u_star_law * kappa * dif_conc_mass.iloc[
        #                                                                                            :, idx]) / (
        #                                    log_heights.log_heights - psi_m_total.upper + psi_m_total.lower)
        F_diffusive_mass[idx] = (correction_heavy_1m.iloc[idx] * u_star_law.u_star_law * kappa * dif_conc_mass.iloc[
                                                                                                    :, idx]) / (
                                            log_heights.log_heights - psi_m_total.upper + psi_m_total.lower)
        #F_diffusive_nb[idx] = (correction_heavy_1m.iloc[:, idx] * u_star_law.u_star_law * kappa * 1 * pow(10,
        #                                                                                                  6) * dif_conc_nb.iloc[
        #                                                                                                       :,
        #                                                                                                       idx]) / (
        #                                  log_heights.log_heights - psi_m_total.upper + psi_m_total.lower)
        F_diffusive_nb[idx] = (correction_heavy_1m.iloc[idx] * u_star_law.u_star_law * kappa * 1 * pow(10,
                                                                                                          6) * dif_conc_nb.iloc[
                                                                                                               :,
                                                                                                               idx]) / (
                                          log_heights.log_heights - psi_m_total.upper + psi_m_total.lower)
        F_diffusive_mass_without_heavy_correction[idx] = (u_star_law.u_star_law * kappa * dif_conc_mass.iloc[:,
                                                                                          idx]) / (
                                                                     log_heights.log_heights - psi_m_total.upper + psi_m_total.lower)
        F_diffusive_nb_without_heavy_correction[idx] = (u_star_law.u_star_law * kappa * 1 * pow(10,
                                                                                                6) * dif_conc_nb.iloc[:,
                                                                                                     idx]) / (
                                                                   log_heights.log_heights - psi_m_total.upper + psi_m_total.lower)
        cte_uncert[idx] = (u_star_law.u_star_law * kappa) / (log_heights.log_heights - psi_m_total.upper + psi_m_total.lower)


    if only_pos_val==True:
        #We want to calculate fluxes only when the whole PSD is positive from 0.43 microns
        # Diffusive flux per wind direction
        # We want to keep only the PSD which contains positive values in the whole PSD starting from 0.43 microns
        # from 0.42170 microns (first interval) not grouping
        # Due to the integration of intervals sometimes the vertical flux in number is positive but in mass is negative
        # as mass is porpotional to radius³
        # for this reason we filter these values:
        F_diffusive_nb.loc[
            F_diffusive_mass[(F_diffusive_mass.iloc[:, lower_limit_PSD_bin:] < 0).any(axis=1)].index] = np.nan
        F_diffusive_mass.loc[
            F_diffusive_nb[(F_diffusive_nb.iloc[:, lower_limit_PSD_bin:] < 0).any(axis=1)].index] = np.nan
        # we filter the rest of the negative values
        F_diffusive_nb.loc[
            F_diffusive_nb[(F_diffusive_nb.iloc[:, lower_limit_PSD_bin:] < 0).any(axis=1)].index] = np.nan
        F_diffusive_mass.loc[
            F_diffusive_mass[(F_diffusive_mass.iloc[:, lower_limit_PSD_bin:] < 0).any(axis=1)].index] = np.nan

        # We remove the psd values in which we do not have a value of diffusive flux
        F_diffusive_nb_without_heavy_correction.iloc[F_diffusive_nb[20].isna().nonzero()[0], :] = np.nan
        F_diffusive_mass_without_heavy_correction.iloc[F_diffusive_nb[20].isna().nonzero()[0], :] = np.nan

    # STEP 2: ESTIMATE DEPOSITION FLUX FOR LEVEL Z1
    # level z1 is the intermediate level between upper and lower concentrations
    height_intermediate = pd.DataFrame({'height_int': [(3.47 - 1.83)/2+1.83] * L_law.shape[0]}, index=L_law.index) #2.65m
    #height_intermediate.height_int[height_intermediate.index[0]:height_intermediate.index[380]] = (3.47 - 1.69)/2+1.69 #2.58m
    height_intermediate.height_int.loc['2019-09-04 00:00:00':'2019-09-07 10:15:00'] = (3.47 - 1.69)/2+1.69 #2.58m

    # mean between upper and lower concentration in Particles/cm³
    psd_intermediate = (psd_dataframe_upper + psd_dataframe_lower) / 2
    psd_intermediate = psd_intermediate.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]

    # We transfor the concentrations to micrograms/m³ because original files are in particles/cm³
    psd_intermediate['Cn'] = psd_intermediate.iloc[:, 0:(psd_intermediate.shape[1])].sum(axis=1)
    psd_intermediate_mass = PSD_in_mass(psd_intermediate, diameters, 'log_mean')  # in micrograms/m³
    psd_intermediate_mass.drop(['Cn_mass'], axis=1, inplace=True)
    psd_intermediate = psd_intermediate * pow(10, 6)  # we transform Particles/cm³ to Particles/m³
    psd_intermediate.drop(['Cn'], axis=1, inplace=True)

    # We estimate first dust concentration using Fidas_upper data but we need first to transform into micrograms/m³
    psd_dataframe_upper['Cn'] = psd_dataframe_upper.iloc[:, 0:(psd_dataframe_upper.shape[1])].sum(axis=1)
    psd_dataframe_upper_mass = PSD_in_mass(psd_dataframe_upper, diameters, 'log_mean')
    psd_dataframe_upper_mass.drop(['Cn_mass'], axis=1, inplace=True)
    psd_dataframe_upper.drop(['Cn'], axis=1, inplace=True)

    psd_dataframe_lower['Cn'] = psd_dataframe_lower.iloc[:, 0:(psd_dataframe_lower.shape[1])].sum(axis=1)
    psd_dataframe_lower_mass = PSD_in_mass(psd_dataframe_lower, diameters, 'log_mean')
    psd_dataframe_lower_mass.drop(['Cn_mass'], axis=1, inplace=True)
    psd_dataframe_lower.drop(['Cn'], axis=1, inplace=True)

    psd_dataframe_upper = psd_dataframe_upper * pow(10, 6)  # we transform Particles/cm³ to Particles/m³
    psd_dataframe_lower = psd_dataframe_lower * pow(10, 6)  # we transform Particles/cm³ to Particles/m³

    deposition_flux_mass = -psd_intermediate_mass.iloc[:, :] * terminal_vel_avg15min.iloc[:, :]
    deposition_flux_nb = -psd_intermediate.iloc[:, :] * terminal_vel_avg15min.iloc[:, :]

    # We remove the psd values in which we do not have a value of diffusive flux
    deposition_flux_nb.iloc[F_diffusive_nb[20].isna().to_numpy().nonzero()[0], :] = np.nan
    deposition_flux_mass.iloc[F_diffusive_nb[20].isna().to_numpy().nonzero()[0], :] = np.nan

    #We calculate the cunninghan correction  (Zhang et al., 2001)
    FREEMP = 0.065 * 10 ** (-6)  # free mean path length in m
    CC = []
    for idx, i in enumerate(mean_log_diam):
        #print(i, idx)
        # CUNNINGHAN CORRECTION
        Cu= 1 + ((2 * FREEMP / (i * 10 ** (-6))) * (1.257 + 0.4 * math.exp(-0.55 * i * 10 ** (-6) / FREEMP)))
        #print(CC)
        CC.append(Cu)

    CC=pd.DataFrame(CC)

    #We calculate dry deposition velocity as in Fernandes et al. 2019
    G = 9.808 #gravity
    USTART = 0.15  # (m/s) threshold friction velocity
    GAMMA1 = 0.577216 #Eulers constant
    viscosity_cin = 1.45 * 10 ** (-5)  # kinematic viscosity in m²/s
    BCONS = 1.3806504 * 10**(-23)  # !<-- boltzmann (J/K = kg*m≤/s≤/K)
    PI = 3.14159265
    rho_dust = 2500  # dust density=2500 kg/m³
    R=0.0009
    AIN=15 #cte for EIN calculation. In Zhang 2014 for sand is 1.
    #R=(135*10**(-6)) #0.0015  #characteristic radius of collectors diam_saltator=133microns radius=6.65*10⁻⁵m
    Freq = '1S'
    dat_nb = 1  #dat_nb=1 refers to datalogger1 and dat_nb=2 refers to datalogger2
    ######## TEMPERATURE ##########
    path=common_path+'/FRAGMENT_MOROCCO/data_organized/lev1b/rtd_temp/t.nc'  #Path where it is the temperature file
    t= open_datalogger_netcdf(path, Freq, dat_nb)
    t = t.replace(-9999, np.nan) #This is to replace all the -9999 by nans
    t_avg15min = t.resample('15min', label='right').mean()  # from 00:00:00.00 to 00:14:59.98
    # We select only the periods where we have fidas data
    t_avg15min = t_avg15min.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]
    rho_air = open_datalogger_netcdf(
        path=common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/air_density/rho.nc', Freq='1S',
        dat_nb=1)
    rho_air = rho_air.replace(-9999, np.nan)
    rho_air_avg15min = rho_air.resample('15min', label='right').mean()  # from 00:00:00.00 to 00:14:59.98
    rho_air_avg15min = rho_air_avg15min.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]

    # RA1: Aerodynamic resistence following formula in Fernandes et al. 2019
    HS1 = 0.3969 * (u_star_law.u_star_law ** 2) / (2 * G)  # average height of the saltation layer (raupach 1991)
    R1 = (USTART ** 2) / (u_star_law.u_star_law ** 2)

    #Z0S1 = ((HS1 * math.exp(-GAMMA1)) ** (1 - np.sqrt(R1))) * z0_law.z0_law ** np.sqrt(R1)  # Raupach 1991
    Z0S1 = z0_law.z0_law #In our case saltation is already taken into account that's why we do not use Raupach 1991

    #RA1 = np.log(height_intermediate.height_int / Z0S1) / (0.4 * u_star_law.u_star_law)
    #RA1 = np.log(Z0S1 / Z0S1) / (0.4 * u_star_law.u_star_law)

    # RA1: Aerodynamic resistence following formula in Zhang et al. 2001
    #RA1 = (np.log(height_intermediate.height_int / z0_law.z0_law)-psi_h_total.lower) / (0.4 * u_star_law.u_star_law)
    #RA1 = 0.45*(np.log(height_intermediate.height_int / z0_law.z0_law) - psi_h_total.lower) / (0.4 * u_star_law.u_star_law)
    #New test multiplying by 0.45 and turbulent schmidt number
    # SCT=pd.DataFrame()
    # for idx, i in enumerate(mean_log_diam):
    #     SCT[idx] = (terminal_vel_avg15min[idx]**2)/ u_star_law.u_star_law**2
    # SCT=(SCT+1)**(1/2)
    RA1_sylv = (np.log(height_intermediate.height_int / z0_law.z0_law)) / (0.4 * u_star_law.u_star_law)
    RA1_zhang2001 = (np.log(height_intermediate.height_int / z0_law.z0_law) - psi_h_total.lower) / (
                0.4 * u_star_law.u_star_law)
    RA1_zhang_tuned = 0.02 * (np.log(height_intermediate.height_int / z0_law.z0_law) - psi_h_total.lower) / (
                0.4 * u_star_law.u_star_law)
    #RA1=pd.DataFrame()
    # for idx, i in enumerate(mean_log_diam):
    #     RA1[idx] = SCT[idx] * RA1_new
    # RA1: Aerodynamic resistence following formula in Fernandes et al. 2019 + stability
    RA1_combine = (np.log(height_intermediate.height_int / Z0S1)-psi_h_total.lower) / (0.4 * u_star_law.u_star_law)

    # CALCULATION OF SCHMIDT NUMBER AS FUNCTION OF PARTICLE SIZE
    SCHD=pd.DataFrame()
    for idx, i in enumerate(mean_log_diam):
        SCHD[idx] = viscosity_cin / (np.array(CC.iloc[idx]) * BCONS * (t_avg15min.t01+273.15) / (3 * PI * viscosity_cin * i * 10 ** (-6)*rho_air_avg15min.rho005))

    # COLLECTION EFIFICIENCY FROM IMPACTION
    STKN1=pd.DataFrame() #Stokes number for vegetated surface
    for idx, i in enumerate(mean_log_diam):
        #for smooth surface
        #STKN1[idx] = terminal_vel_avg15min[idx] * u_star_law.u_star_law ** 2 / (viscosity_cin * G)
        #for rough surface
        STKN1[idx] = terminal_vel_avg15min[idx] * u_star_law.u_star_law / (R * G)
    STKN2=pd.DataFrame() #Stokes number for smooth surface
    for idx, i in enumerate(mean_log_diam):
        #for smooth surface
        STKN2[idx] = terminal_vel_avg15min[idx] * u_star_law.u_star_law ** 2 / (viscosity_cin * G)

    RB1=pd.DataFrame()
    for idx, i in enumerate(mean_log_diam):
        RB1[idx] = (u_star_law.u_star_law * (SCHD[idx] ** (-2/3) + 10 ** (-3 / STKN2[idx]))) ** (-1)

    # We also apply Zhang et al 2001
    GAMMA2 = 0.54
    ALPHA_zhang2001 = 50
    ALPHA_zhang_tuned = 0.6  # 50

    # COLLECTION EFFICIENCY FROM BROWNIAN DIFFUSION
    EB=SCHD**(-GAMMA2)
    # COLLECTION EFIFICIENCY FROM IMPACTION
    EIM_zhang2001 = (STKN2 / (ALPHA_zhang2001 + STKN2)) ** 2
    EIM_zhang_tuned = (STKN1 / (ALPHA_zhang_tuned + STKN1)) ** 2
    # COLLECTION EFFICIENCY BY INTERCEPTION
    #EIN = 0  # in Bare surface there is no interception
    # COLLECTION EFFICIENCY BY INTERCEPTION
    #EIN=pd.DataFrame(((mean_log_diam* pow(10, -6) / R) ** 2) / 2).T
    #EIN=EIN.append([EIN] * (len(EIM)-1), ignore_index=True)
    #EIN.index=EIM.index
    EIN_zhang_tuned=pd.DataFrame()
    for idx, i in enumerate(mean_log_diam):
        EIN_zhang_tuned[idx] = AIN*u_star_law.u_star_law * (10**(-STKN1[idx]))*2*i* pow(10, -6)/R
    EIN_zhang2001=0

    # STEP 3: F_c= F_diffusive_mass + deposition_flux_mass
    F_c_mass = F_diffusive_mass + deposition_flux_mass
    F_c_nb = F_diffusive_nb + deposition_flux_nb

    if method==2: #Using resistance analogy
        VDDP1_sylv=pd.DataFrame()
        VDDP2_zhang2001=pd.DataFrame()
        VDDP2_zhang_tuned = pd.DataFrame()
        VRb=pd.DataFrame()
        VRaRb=pd.DataFrame()
        for idx, i in enumerate(mean_log_diam):
            #Using Zhang 2001 formulation
            VDDP2_zhang2001[idx] = terminal_vel_avg15min[idx]+1 / (RA1_zhang2001 + (1 / (3 * u_star_law.u_star_law * (EB[idx] + EIM_zhang2001[idx]))))
            #Using Zhang 2001 formulation
            VDDP2_zhang_tuned[idx] = terminal_vel_avg15min[idx]+1 / (RA1_zhang_tuned + (1 / (3 * u_star_law.u_star_law * (EB[idx] + EIM_zhang_tuned[idx]+ EIN_zhang_tuned[idx]))))
            #Using Sylvain formulation
            VDDP1_sylv[idx] = terminal_vel_avg15min[idx] + (1 / (RA1_sylv + RB1[idx] + RA1_sylv * RB1[idx] * terminal_vel_avg15min[idx]))
            VRb[idx]=1/RB1[idx]
            VRaRb[idx] = (1 / (RA1_sylv + RB1[idx] + RA1_sylv * RB1[idx] * terminal_vel_avg15min[idx]))

        #deposition_flux_mass_dry_dep = -psd_intermediate_mass.iloc[:, :] * VDDP2_zhang2001.iloc[:, :]
        #deposition_flux_nb_dry_dep = -psd_intermediate.iloc[:, :] * VDDP2_zhang2001.iloc[:, :]
        #deposition_flux_mass_dry_dep = -psd_intermediate_mass.iloc[:, :] * VDDP1_sylv.iloc[:, :]
        #deposition_flux_nb_dry_dep = -psd_intermediate.iloc[:, :] * VDDP1_sylv.iloc[:, :]
        deposition_flux_mass_dry_dep = -psd_intermediate_mass.iloc[:, :] * VDDP2_zhang_tuned.iloc[:, :]
        deposition_flux_nb_dry_dep = -psd_intermediate.iloc[:, :] * VDDP2_zhang_tuned.iloc[:, :]
        #deposition_flux_mass_dry_dep = -psd_dataframe_lower_mass.iloc[:, :] * VDDP2_zhang_tuned.iloc[:, :]
        #deposition_flux_nb_dry_dep = -psd_dataframe_lower.iloc[:, :] * VDDP2_zhang_tuned.iloc[:, :]

        # We remove the psd values in which we do not have a value of diffusive flux

        #TAKE CARE!!! DISCOMMENT THESE TWO LINES IF YOU APPLY CORRECTION FOR HEAVY PARTICLES
        #deposition_flux_nb_dry_dep.iloc[F_diffusive_nb[20].isna().nonzero()[0], :] = np.nan
        #deposition_flux_mass_dry_dep.iloc[F_diffusive_nb[20].isna().nonzero()[0], :] = np.nan

        # STEP 4: ESTIMATE SURFACE DUST FLUX (emission flux)
        #dust_flux_mass = F_c_mass - deposition_flux_mass_dry_dep
        #dust_flux_nb = F_c_nb - deposition_flux_nb_dry_dep
        dust_flux_mass = F_diffusive_mass +psd_intermediate_mass.iloc[:, :]*VRb
        dust_flux_nb = F_diffusive_nb+psd_intermediate.iloc[:, :]*VRb

        if new_test==True:
            del deposition_flux_mass_dry_dep,deposition_flux_nb_dry_dep
            # Test 13feb2023
            #deposition_flux_mass_dry_dep = -psd_intermediate_mass.iloc[:, :] * VDDP1.iloc[:, :] + (
            #            psd_intermediate_mass.iloc[:, :] * terminal_vel_avg15min.iloc[:, :])
            #deposition_flux_nb_dry_dep = -psd_intermediate.iloc[:, :] * VDDP1.iloc[:, :] + (
            #            psd_intermediate.iloc[:, :] * terminal_vel_avg15min.iloc[:, :])
            # Test 14feb2023
            deposition_flux_mass_dry_dep = -psd_intermediate_mass.iloc[:, :] * terminal_vel_avg15min.iloc[:, :]
            deposition_flux_nb_dry_dep = -psd_intermediate.iloc[:, :] * terminal_vel_avg15min.iloc[:, :]
            #Test 13feb2023 we consider Fdiffusive_nb_without_heavy_correction as if it was F_emission
            #F_emission+Fdep_surf=F_diff+F_depz1
            #F_emission=F_diff+c1*(vset+1/(Ra+Rb+RaRbvset))-vset*c1=F_diff+c1/(Ra+Rb+RaRbvset)
            #F_diffusive_nb_without_heavy_correction=F_diffusive_nb_without_heavy_correction-deposition_flux_nb_dry_dep
            #F_diffusive_mass_without_heavy_correction=F_diffusive_mass_without_heavy_correction-deposition_flux_mass_dry_dep


        deposition_flux_mass_dry_dep['Cn_mass'] = deposition_flux_mass_dry_dep.iloc[:,
                                                  0:(deposition_flux_mass_dry_dep.shape[1])].sum(min_count=1,
                                                                                                 axis=1)
        deposition_flux_nb_dry_dep['Cn'] = deposition_flux_nb_dry_dep.iloc[:,
                                           0:(deposition_flux_nb_dry_dep.shape[1])].sum(min_count=1, axis=1)

    if method==1: #following shao's notes
        # STEP 4: ESTIMATE SURFACE DUST CONCENTRATION
        # Cr = ((C(z) + F_c/w_t)/((7*z)/(z0))**(-w_t / k*u_star)) - F_c/w_t
        # Cr=(a/b) - c
        # We first calculate the term b=((7*z)/(z0))**(-w_t / k*u_star))
        # b=t**y=t**(-terminal_vel_avg15min/x)


        # we filter friction velocities below 0.2m/s
        #u_star_law = u_star_law.mask(u_star_law < 0.2)

        # We filter z0<10⁻6m
        # z0_law.iloc[(np.where(z0_law.z0_law < 10 ** (-6)))[0], 0] = np.nan


        def calculate_a_b_c_cr(z, z0_law,Z0S1,L_law, terminal_vel_avg15min, psd_dataframe_upper_mass, F_c_mass,
                               psd_dataframe_upper, F_c_nb, z0_type, model):
            # z0_type can be 'instant'--> Instant value or 'mean'-->Mean value of the whole campaign
            # model used for the concentration profile of dust. It can be 'kind' or 'Freire' or 'Shao'
            # Kind(1992) model is valid for neutral stability.However, significant transport may occur under unstable conditions
            # Freire et al(2016) takes into account atmosphere stability
            # Shao notes is the same as Kind but adding the correction for heavy particles in K diffusivity
            # psd_dataframe_upper is in Particles/m³ (already transformated from particles/cm³)
            von_karman = 0.4  # Von karman constant
            x = von_karman * u_star_law.u_star_law

            b = pd.DataFrame()
            if z0_type == 'instant':
                t = (z) / (Z0S1)
                #t = (7*z) / (Z0S1)
                #t = (z) / (7*Z0S1)
            if z0_type == 'mean':
                t = (z) / (Z0S1.mean())
                #t = (7*z) / (Z0S1.mean())
                #t = (z) / (7*Z0S1.mean())
            t = pd.concat([t] * (len(diameters)), axis=1, ignore_index=True)
            y = pd.DataFrame()

            if model == 'kind':
                for i in terminal_vel_avg15min.columns:
                    y[i] = -terminal_vel_avg15min[i] / x

                b = t ** y

            if model == 'Freire':
                for i in terminal_vel_avg15min.columns:
                    y[i] = -(terminal_vel_avg15min[i] * correction_heavy_1m[i]) / x  # 1 value per bin and per timestep

                zeta = z / L_law.L_law
                phi_c = pd.DataFrame(columns=['phi_c'])
                for i in L_law.index:
                    if zeta[i] < 0:  # Unstable conditions
                        phi_c.loc[i] = 2 * np.log((1 + (1 - 16 * zeta[i]) ** (1 / 2)) / (
                                    1 + (1 - ((16 * z0_law.z0_law[i]) / (7 * L_law.L_law[i]))) ** (1 / 2)))
                    if zeta[i] > 0:  # Stable conditions
                        phi_c.loc[i] = (-5 * zeta[i]) + (5 * z0_law.z0_law[i]) / (7 * L_law.L_law[i])
                    if zeta[i] == 0:
                        phi_c.loc[i] = 0
                exp_term = pd.DataFrame()
                for i in y.columns:
                    exp_term[i] = np.exp(-y[i] * phi_c.phi_c)
                b = (t ** y) * exp_term

            if model == 'shao':
                for i in terminal_vel_avg15min.columns:
                    y[i] = -(terminal_vel_avg15min[i] * correction_heavy_1m[i]) / x  # 1 value per bin and per timestep

                b = t ** y

            c = F_c_mass / terminal_vel_avg15min
            c_nb = F_c_nb / terminal_vel_avg15min
            a = psd_dataframe_upper_mass + c
            a_nb = psd_dataframe_upper + c_nb
            C_r = (a / b) - c
            C_r_nb = (a_nb / b) - c_nb
            C_r['Cn_mass'] = C_r.iloc[:, 0:(C_r.shape[1])].sum(min_count=1, axis=1)
            a['Cn_mass'] = a.iloc[:, 0:(a.shape[1])].sum(min_count=1, axis=1)
            b['Cn_mass'] = b.iloc[:, 0:(b.shape[1])].sum(min_count=1, axis=1)
            c['Cn_mass'] = c.iloc[:, 0:(c.shape[1])].sum(min_count=1, axis=1)
            C_r_nb['Cn'] = C_r_nb.iloc[:, 0:(C_r_nb.shape[1])].sum(min_count=1, axis=1)
            a_nb['Cn'] = a_nb.iloc[:, 0:(a_nb.shape[1])].sum(min_count=1, axis=1)
            c_nb['Cn'] = c_nb.iloc[:, 0:(c_nb.shape[1])].sum(min_count=1, axis=1)
            return a, b, c, C_r, a_nb, c_nb, C_r_nb

        a_upper, b_upper, c_upper, C_r_upper, a_nb_upper, c_nb_upper, C_r_nb_upper = calculate_a_b_c_cr(
            z.upper, z0_law,Z0S1, L_law, terminal_vel_avg15min, psd_dataframe_upper_mass, F_c_mass, psd_dataframe_upper, F_c_nb,
            z0_type=z0_type, model=model)

        # a_upper_mean_K,b_upper_mean_K,c_upper_mean_K,C_r_upper_mean_K,a_nb_upper_mean_K,c_nb_upper_mean_K,C_r_nb_upper_mean_K=calculate_a_b_c_cr(z.upper,z0_law,L_law,terminal_vel_avg15min,psd_dataframe_upper_mass,F_c_mass,psd_dataframe_upper,F_c_nb,z0_type='mean',model='kind')
        # a_upper_inst_K,b_upper_inst_K,c_upper_inst_K,C_r_upper_inst_K,a_nb_upper_inst_K,c_nb_upper_inst_K,C_r_nb_upper_inst_K=calculate_a_b_c_cr(z.upper,z0_law,L_law,terminal_vel_avg15min,psd_dataframe_upper_mass,F_c_mass,psd_dataframe_upper,F_c_nb,z0_type='instant',model='kind')

        # a_lower_mean_K,b_lower_mean_K,c_lower_mean_K,C_r_lower_mean_K,a_nb_lower_mean_K,c_nb_lower_mean_K,C_r_nb_lower_mean_K=calculate_a_b_c_cr(z.lower,z0_law,L_law,terminal_vel_avg15min,psd_dataframe_lower_mass,F_c_mass,psd_dataframe_upper,F_c_nb,z0_type='mean',model='kind')
        # a_lower_inst_K,b_lower_inst_K,c_lower_inst_K,C_r_lower_inst_K,a_nb_lower_inst_K,c_nb_lower_inst_K,C_r_nb_lower_inst_K=calculate_a_b_c_cr(z.lower,z0_law,L_law,terminal_vel_avg15min,psd_dataframe_lower_mass,F_c_mass,psd_dataframe_upper,F_c_nb,z0_type='instant',model='kind')

        # a_upper_mean_S,b_upper_mean_S,c_upper_mean_S,C_r_upper_mean_S,a_nb_upper_mean_S,c_nb_upper_mean_S,C_r_nb_upper_mean_S=calculate_a_b_c_cr(z.upper,z0_law,L_law,terminal_vel_avg15min,psd_dataframe_upper_mass,F_c_mass,psd_dataframe_upper,F_c_nb,z0_type='mean',model='shao')
        # a_upper_inst_S,b_upper_inst_S,c_upper_inst_S,C_r_upper_inst_S,a_nb_upper_inst_S,c_nb_upper_inst_S,C_r_nb_upper_inst_S=calculate_a_b_c_cr(z.upper,z0_law,L_law,terminal_vel_avg15min,psd_dataframe_upper_mass,F_c_mass,psd_dataframe_upper,F_c_nb,z0_type='instant',model='shao')

        # a_lower_mean_S,b_lower_mean_S,c_lower_mean_S,C_r_lower_mean_S,a_nb_lower_mean_S,c_nb_lower_mean_S,C_r_nb_lower_mean_S=calculate_a_b_c_cr(z.lower,z0_law,L_law,terminal_vel_avg15min,psd_dataframe_lower_mass,F_c_mass,psd_dataframe_upper,F_c_nb,z0_type='mean',model='shao')
        # a_lower_inst_S,b_lower_inst_S,c_lower_inst_S,C_r_lower_inst_S,a_nb_lower_inst_S,c_nb_lower_inst_S,C_r_nb_lower_inst_S=calculate_a_b_c_cr(z.lower,z0_law,L_law,terminal_vel_avg15min,psd_dataframe_lower_mass,F_c_mass,psd_dataframe_upper,F_c_nb,z0_type='instant',model='shao')

        # STEP 4: ESTIMATE SURFACE DUST DEPOSITION
        # We filter C_r values in which total amount taking into account all the bins is negative
        # C_r_upper_inst.iloc[(np.where(C_r_upper_inst.Cn_mass < 0))[0]]
        # C_r_nb_upper_inst.iloc[(np.where(C_r_nb_upper_inst.Cn < 0))[0]]

        C_r_upper.drop(['Cn_mass'], axis=1, inplace=True)
        C_r_nb_upper.drop(['Cn'], axis=1, inplace=True)

        VDDP1_sylv=pd.DataFrame()
        VDDP2_zhang2001=pd.DataFrame()
        VDDP2_zhang_tuned = pd.DataFrame()
        for idx, i in enumerate(mean_log_diam):
            #Using Zhang 2001 formulation
            VDDP2_zhang2001[idx] = terminal_vel_avg15min[idx]+1 / (RA1_zhang2001 + (1 / (3 * u_star_law.u_star_law * (EB[idx] + EIM_zhang2001[idx]))))
            #Using Zhang 2001 formulation
            VDDP2_zhang_tuned[idx] = terminal_vel_avg15min[idx]+1 / (RA1_zhang_tuned + (1 / (3 * u_star_law.u_star_law * (EB[idx] + EIM_zhang_tuned[idx]+ EIN_zhang_tuned[idx]))))
            #Using Sylvain formulation
            VDDP1_sylv[idx] = terminal_vel_avg15min[idx] + (1 / (RA1_sylv + RB1[idx] + RA1_sylv * RB1[idx] * terminal_vel_avg15min[idx]))

            #Using Sylvain formulation
            #VDDP2[idx] = terminal_vel_avg15min[idx] + (1 / (RA1 + RB1[idx] + RA1 * RB1[idx] * terminal_vel_avg15min[idx]))
            #dry deposition velocity only taking into account Rb
            #VDDP2[idx] = terminal_vel_avg15min[idx] + (1 / RB1[idx])

        #surf_deposition_flux_mass_upper= -C_r_upper * VDDP2
        #surf_deposition_flux_nb_upper = -C_r_nb_upper * VDDP2

        #surf_deposition_flux_mass_upper= -C_r_upper * terminal_vel_avg15min
        #surf_deposition_flux_nb_upper = -C_r_nb_upper * terminal_vel_avg15min

        #Test 28/02/2023
        #surf_deposition_flux_mass_upper= F_diffusive_mass+(C_r_upper * VDDP2)+deposition_flux_mass
        #surf_deposition_flux_nb_upper = F_diffusive_nb+(C_r_nb_upper * VDDP2)+deposition_flux_nb
        #We test Fdiff+vdrydep*cint-vset*cint=Fdiff+vset*cint+ cint/Rb-vset*cint=Fdiff+ cint*(1/Rb) where Ra=0

        # Emitted flux calculated using the dry deposition velocity from tuned Zhang
        #surf_deposition_flux_mass_upper= F_diffusive_mass+(psd_dataframe_lower_mass * VDDP2_zhang_tuned)+deposition_flux_mass
        #surf_deposition_flux_nb_upper = F_diffusive_nb+(psd_dataframe_lower* VDDP2_zhang_tuned)+deposition_flux_nb
        surf_deposition_flux_mass_upper= F_diffusive_mass+(psd_intermediate_mass * VDDP2_zhang_tuned)+deposition_flux_mass
        surf_deposition_flux_nb_upper = F_diffusive_nb+(psd_intermediate* VDDP2_zhang_tuned)+deposition_flux_nb

        #Emitted flux calculated using the dry deposition velocity from Zhang 2001
        #surf_deposition_flux_mass_upper= F_diffusive_mass+(psd_intermediate_mass * VDDP2_zhang2001)+deposition_flux_mass
        #surf_deposition_flux_nb_upper = F_diffusive_nb+(psd_intermediate* VDDP2_zhang2001)+deposition_flux_nb

        #Emitted flux calculated using the dry deposition velocity from Sylvain
        #surf_deposition_flux_mass_upper= F_diffusive_mass+(psd_intermediate_mass * VDDP1_sylv)+deposition_flux_mass
        #surf_deposition_flux_nb_upper = F_diffusive_nb+(psd_intermediate* VDDP1_sylv)+deposition_flux_nb


        # STEP 5: ESTIMATE SURFACE DUST FLUX
        dust_flux_mass = F_c_mass - surf_deposition_flux_mass_upper
        dust_flux_nb = F_c_nb - surf_deposition_flux_nb_upper

        surf_deposition_flux_mass_upper['Cn_mass'] = surf_deposition_flux_mass_upper.iloc[:,
                                                     0:(surf_deposition_flux_mass_upper.shape[1])].sum(min_count=1,
                                                                                                       axis=1)
        surf_deposition_flux_nb_upper['Cn'] = surf_deposition_flux_nb_upper.iloc[:,
                                              0:(surf_deposition_flux_nb_upper.shape[1])].sum(min_count=1, axis=1)
        C_r_upper['Cn_mass'] = C_r_upper.iloc[:, 0:(C_r_upper.shape[1])].sum(min_count=1, axis=1)
        C_r_nb_upper['Cn'] = C_r_nb_upper.iloc[:, 0:(C_r_nb_upper.shape[1])].sum(min_count=1, axis=1)

    # Calculate Cn and Cn_mass in all the fluxes
    F_diffusive_nb['Cn'] = F_diffusive_nb.sum(min_count=1, axis=1)
    F_diffusive_nb_without_heavy_correction['Cn'] = F_diffusive_nb_without_heavy_correction.sum(min_count=1, axis=1)

    F_diffusive_mass['Cn_mass'] = F_diffusive_mass.sum(min_count=1, axis=1)
    F_diffusive_mass_without_heavy_correction['Cn_mass'] = F_diffusive_mass_without_heavy_correction.sum(min_count=1,
                                                                                                         axis=1)

    deposition_flux_mass['Cn_mass'] = deposition_flux_mass.iloc[:, 0:(deposition_flux_mass.shape[1])].sum(min_count=1,
                                                                                                          axis=1)
    deposition_flux_nb['Cn'] = deposition_flux_nb.iloc[:, 0:(deposition_flux_nb.shape[1])].sum(min_count=1, axis=1)


    F_c_nb['Cn'] = F_c_nb.iloc[:, 0:(F_c_nb.shape[1])].sum(min_count=1, axis=1)
    F_c_mass['Cn_mass'] = F_c_mass.iloc[:, 0:(F_c_mass.shape[1])].sum(min_count=1, axis=1)


    dust_flux_mass['Cn_mass'] = dust_flux_mass.iloc[:, 0:(dust_flux_mass.shape[1])].sum(min_count=1, axis=1)
    dust_flux_nb['Cn'] = dust_flux_nb.iloc[:, 0:(dust_flux_nb.shape[1])].sum(min_count=1, axis=1)

    psd_intermediate['Cn'] = psd_intermediate.iloc[:, 0:(psd_intermediate.shape[1])].sum(min_count=1,axis=1)
    psd_intermediate_mass['Cn_mass'] = psd_intermediate_mass.iloc[:, 0:(psd_intermediate_mass.shape[1])].sum(min_count=1,axis=1)

    # We remove all values in which surf dust flux in number or in mass are negative
    # dust_flux_nb.iloc[(np.where(dust_flux_mass.Cn_mass < 0))[0]]=np.nan
    # dust_flux_mass.iloc[(np.where(dust_flux_nb.Cn < 0))[0]]=np.nan
    # dust_flux_mass.iloc[(np.where(dust_flux_mass.Cn_mass < 0))[0]]=np.nan
    # dust_flux_nb.iloc[(np.where(dust_flux_nb.Cn < 0))[0]]=np.nan

    if method==2:
        return dif_percent_conc_nb_pos,dif_percent_conc_nb_neg,correction_heavy_1m,cte_uncert,Z0S1,psd_intermediate,psd_intermediate_mass,terminal_vel_avg15min,VDDP1_sylv, F_diffusive_nb, F_diffusive_mass, F_diffusive_nb_without_heavy_correction, F_diffusive_mass_without_heavy_correction, deposition_flux_nb, deposition_flux_mass, F_c_nb, F_c_mass, deposition_flux_nb_dry_dep,deposition_flux_mass_dry_dep, dust_flux_nb, dust_flux_mass, diameters
    else:
        return correction_heavy_1m,cte_uncert,Z0S1,VDDP2_zhang2001,VDDP2_zhang_tuned,F_diffusive_nb, F_diffusive_mass, F_diffusive_nb_without_heavy_correction, F_diffusive_mass_without_heavy_correction, deposition_flux_nb, deposition_flux_mass, a_upper, b_upper, c_upper, C_r_nb_upper,C_r_upper, F_c_nb, F_c_mass, surf_deposition_flux_nb_upper, surf_deposition_flux_mass_upper, dust_flux_nb, dust_flux_mass, diameters


