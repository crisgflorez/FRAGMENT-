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
from plots import plot_total_nb_15min
########################################################################################
########################################################################################


def calculations_dust_fluxes_iceland(correction_fidasU,method_diam,dust_shape,ref_ind,diameter,psd_dataframe_uppe,psd_dataframe_lowe,u_star_la,L_la,z0_la):
    z0_law = copy.deepcopy(z0_la)
    u_star_law = copy.deepcopy(u_star_la)
    L_law = copy.deepcopy(L_la)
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

    #Sometimes we want to use different diameters than those measured by the fidas
    def load_diameters(method,dust_shape,i):
        #method can be 'Yue' or 'Jeronimo'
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

        if method=='Yue':
            if dust_shape=='sphere':
                diam_file = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/data_processing_documentation/fidas_diameters_correction_sphere.txt'
            else: #this means assuming ellipsoids
                diam_file = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/data_processing_documentation/fidas_diameters_correction_ellipsoid.txt'

            new_diam_file=pd.read_csv(diam_file,sep=' ',header=None) #necessary for Yue file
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
        else: #Applying Jeronimo's transformations
            diam_file = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/data_processing_documentation/diameter_spheroids_fix_arAR146HWR045ref149_00015_jeronimo.txt'
            #diam_file = '/home/cgonzal6/Documents/FRAGMENT_MOROCCO/diameter_spheroids_fix_arAR146HWR045ref149_00015_jeronimo.txt'
            new_diam_file = pd.read_csv(diam_file, sep='\t', header=None)
            diameters = pd.DataFrame(
                {'diam_min': np.array(new_diam_file.iloc[:-1, 1]), 'diam_max': np.array(new_diam_file.iloc[1:, 1])})
            diameters['diam_mean'] = np.sqrt(diameters.diam_min * diameters.diam_max)

        return diameters

    if method_diam=='Yue' or method_diam=='Jeronimo':
        diameters_after_conversion=load_diameters(method_diam,dust_shape,ref_ind)
        if method_diam=='Yue':
            diameters.diam_min[10:74] = np.array(diameters_after_conversion.diam_min)
            diameters.diam_max[10:74] = np.array(diameters_after_conversion.diam_max)
            diameters.diam_mean[10:74] = np.array(diameters_after_conversion.diam_mean)
        if method_diam=='Jeronimo':
            diameters.diam_min[0:-1] = np.array(diameters_after_conversion.diam_min)
            diameters.diam_max[0:-1] = np.array(diameters_after_conversion.diam_max)
            diameters.diam_mean[0:-1] = np.array(diameters_after_conversion.diam_mean)

    if correction_fidasU==True:
        # this is for calculating the parameter of correction during the intercomparison period
        lambdas_nb, lambdas_mass, std_random_dev_nb, std_random_dev_mass,a_nb,b_nb,a_mass,b_mass = lamda_and_random_dev_calc(local,
                                                                                                     limit_lambda=False,
                                                                                                     aggreg_int=False)
        psd_dataframe_upper=psd_dataframe_upper*lambdas_nb

    # We calculate the difference between lower and upper concentrations
    dif_conc_nb = psd_dataframe_lower - psd_dataframe_upper

    # We transfor the concentrations to micrograms/m³ because original files are in particles/cm³
    dif_conc_nb['Cn'] = dif_conc_nb.iloc[:, 0:(dif_conc_nb.shape[1])].sum(axis=1)
    dif_conc_mass = PSD_in_mass(dif_conc_nb, diameters, 'log_mean')
    # we transform Particles/cm³ to Particles/m³
    dif_conc_nb = dif_conc_nb * pow(10,6)
    #In case I want to plot the dif_conc_nb and mass time series
    #path_folder='/home/Earth/cgonzal6/Documents/Cristina/iceland/new_graphs/'
    #plot_total_nb_15min(dif_conc_nb, dif_conc_mass, diameters, 'log_mean', '15min_avg',
    #                    'FidasL-FidasU','FidasL-FidasU (#m⁻³)','FidasL-FidasU (μgm⁻³)', 2, False, False, path_folder,
    #                    'time_series_diff_FidasL_FidasU_linear')

    # We select only the periods where we have fidas data
    u_star_law = u_star_law.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]
    L_law = L_law.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]
    z0_law = z0_law.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]

    # zeta=z/L
    # Upper fidas was placed at 3.47m
    # Lower fidas was placed at 2m


    z = pd.DataFrame({'upper': [3.47] * L_law.shape[0], 'lower': [2] * L_law.shape[0]}, index=L_law.index)

    def psi_m_and_psi_h(z, L, z0, sim_type):
        # sim_type= Similarity function type  sim_type == 'Businger' or sim_type== 'Högstrom'
        zeta = z / L
        zeta0 = z0 / L

        if zeta > 0:  # stable conditions(L > 0)
            if sim_type == 'Businger':
                #first version of paper González-Flórez et al. 2023
                #psi_m = -4.7 * zeta  # Following Businger (1971)
                #psi_h = 0.26 * np.log(z / z0) - 4.7 * zeta
                #updating stability functions
                psi_m = -4.7 * (zeta - zeta0)  # Following Businger (1971)
                psi_h = 0.26 * np.log(z / z0) - 4.7 * (zeta - zeta0)
            if sim_type == 'Högstrom':
                # first version of paper González-Flórez et al. 2023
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

    log_heights = pd.DataFrame({'log_heights': [np.log(3.47 / 2)] * L_law.shape[0]}, index=L_law.index)

    dif_conc_mass.drop(['Cn_mass'], axis=1, inplace=True)
    dif_conc_nb.drop(['Cn'], axis=1, inplace=True)

    F_diffusive_mass_without_heavy_correction = pd.DataFrame()
    F_diffusive_nb_without_heavy_correction = pd.DataFrame()
    cte_uncert = pd.DataFrame()

    # We finally estimate the diffusive flux
    for idx, i in enumerate(diameters.diam_mean):
        print(idx, i)
        # dif_conc_mass is in micrograms/m³
        # dif_conc_nb is already in particles/m³ !!!this is a difference from Morocco

        F_diffusive_mass_without_heavy_correction[idx] = (u_star_law.u_star_law * kappa * dif_conc_mass.iloc[:,
                                                                                          idx]) / (
                                                                     log_heights.log_heights - psi_m_total.upper + psi_m_total.lower)
        F_diffusive_nb_without_heavy_correction[idx] = (u_star_law.u_star_law * kappa * dif_conc_nb.iloc[:,
                                                                                                     idx]) / (
                                                                   log_heights.log_heights - psi_m_total.upper + psi_m_total.lower)
        cte_uncert[idx] = (u_star_law.u_star_law * kappa) / (log_heights.log_heights - psi_m_total.upper + psi_m_total.lower)

    # level z1 is the intermediate level between upper and lower concentrations
    height_intermediate = pd.DataFrame({'height_int': [(3.47 - 2)/2+2] * L_law.shape[0]}, index=L_law.index) #2.735m

    # mean between upper and lower concentration in Particles/cm³
    psd_intermediate = (psd_dataframe_upper + psd_dataframe_lower) / 2
    psd_intermediate = psd_intermediate.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]

    # We transfor the concentrations to micrograms/m³ because original files are in particles/cm³
    psd_intermediate['Cn'] = psd_intermediate.iloc[:, 0:(psd_intermediate.shape[1])].sum(axis=1)
    psd_intermediate_mass = PSD_in_mass(psd_intermediate, diameters, 'log_mean')  # in micrograms/m³
    psd_intermediate_mass.drop(['Cn_mass'], axis=1, inplace=True)
    psd_intermediate = psd_intermediate * pow(10, 6)  # we transform Particles/cm³ to Particles/m³
    psd_intermediate.drop(['Cn'], axis=1, inplace=True)

    #We calculate the cunninghan correction  (Zhang et al., 2001)
    FREEMP = 0.065 * 10 ** (-6)  # free mean path length in m
    CC = []
    for idx, i in enumerate(diameters.diam_mean):
        #print(i, idx)
        # CUNNINGHAN CORRECTION
        Cu= 1 + ((2 * FREEMP / (i * 10 ** (-6))) * (1.257 + 0.4 * math.exp(-0.55 * i * 10 ** (-6) / FREEMP)))
        #print(CC)
        CC.append(Cu)

    CC=pd.DataFrame(CC)
    #We calculate dry deposition velocity as in Fernandes et al. 2019
    common_path='/esarchive/scratch/cgonzal6/'
    path = common_path+'FRAGMENT_ICELAND/data_organized/lev2/terminal_vel/terminal_vel_cunninghan_correction.nc'
    terminal_vel = open_any_netcdf(path, 'terminal_vel')
    terminal_vel = terminal_vel.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
    G = 9.808 #gravity
    USTART = 0.2  # (m/s) threshold friction velocity
    #GAMMA1 = 0.577216 #Eulers constant
    GAMMA2 = 0.66 #Emerson et al. 2020 PNAS
    viscosity_cin = 1.45 * 10 ** (-5)  # kinematic viscosity in m²/s
    BCONS = 1.3806504 * 10**(-23)  # !<-- boltzmann (J/K = kg*m≤/s≤/K)
    PI = 3.14159265
    rho_dust = 2500  # dust density=2500 kg/m³
    Freq = '1S'
    dat_nb = 1  #dat_nb=1 refers to datalogger1 and dat_nb=2 refers to datalogger2
    ######## TEMPERATURE ##########
    path=common_path+'/FRAGMENT_ICELAND/data_organized/lev1b/rtd_temp/t.nc'  #Path where it is the temperature file
    t= open_datalogger_netcdf(path, Freq, dat_nb)
    t = t.replace(-9999, np.nan) #This is to replace all the -9999 by nans
    t_avg15min = t.resample('15min', label='right').mean()  # from 00:00:00.00 to 00:14:59.98
    # We select only the periods where we have fidas data
    t_avg15min = t_avg15min.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]
    rho_air = open_datalogger_netcdf(
        path=common_path+'/FRAGMENT_ICELAND/data_organized/lev2/air_density/rho.nc', Freq='1S',
        dat_nb=1)
    rho_air = rho_air.replace(-9999, np.nan)
    rho_air_avg15min = rho_air.resample('15min', label='right').mean()  # from 00:00:00.00 to 00:14:59.98
    rho_air_avg15min = rho_air_avg15min.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]
    path = common_path + '/FRAGMENT_ICELAND/data_organized/lev2/terminal_vel/terminal_vel_cunninghan_correction.nc'
    terminal_vel = open_any_netcdf(path, 'terminal_vel')
    terminal_vel = terminal_vel.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
    # We do a 15-min average
    terminal_vel_avg15min = terminal_vel.resample('15min', label='right').mean()  # from 00:00:00.00 to 00:14:59.98
    terminal_vel_avg15min = terminal_vel_avg15min.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]

    # RA1: Aerodynamic resistence following formula in Fernandes et al. 2019
    Z0S1 = z0_law.z0_law #In our case saltation is already taken into account that's why we do not use Raupach 1991
    RA1 = np.log(height_intermediate.height_int / Z0S1) / (0.4 * u_star_law.u_star_law)

    # CALCULATION OF SCHMIDT NUMBER AS FUNCTION OF PARTICLE SIZE
    SCHD=pd.DataFrame()
    for idx, i in enumerate(diameters.diam_mean):
        SCHD[idx] = viscosity_cin / (np.array(CC.iloc[idx]) * BCONS * (t_avg15min.t01+273.15) / (3 * PI * viscosity_cin * i * 10 ** (-6)*rho_air_avg15min.rho005))

    # COLLECTION EFIFICIENCY FROM IMPACTION
    STKN1=pd.DataFrame()
    for idx, i in enumerate(diameters.diam_mean):
        STKN1[idx] = terminal_vel_avg15min[idx] * u_star_law.u_star_law ** 2 / (viscosity_cin * G)

    RB1=pd.DataFrame()
    for idx, i in enumerate(diameters.diam_mean):
        RB1[idx] = (u_star_law.u_star_law * (SCHD[idx] ** (-GAMMA2) + 10 ** (-3 / STKN1[idx]))) ** (-1)

        VDDP1=pd.DataFrame()
        VRb=pd.DataFrame()
        VRaRb=pd.DataFrame()
    for idx, i in enumerate(diameters.diam_mean):
        #dry deposition velocity
        VDDP1[idx] = terminal_vel_avg15min[idx] + (1 / (RA1 + RB1[idx] + RA1 * RB1[idx] * terminal_vel_avg15min[idx]))
        VRb[idx]=1/RB1[idx]

    deposition_flux_mass_dry_dep = -psd_intermediate_mass.iloc[:, :] * VDDP1.iloc[:, :]
    deposition_flux_nb_dry_dep = -psd_intermediate.iloc[:, :] * VDDP1.iloc[:, :]

    deposition_flux_mass_dry_dep['Cn_mass'] = deposition_flux_mass_dry_dep.iloc[:,
                                              0:(deposition_flux_mass_dry_dep.shape[1])].sum(min_count=1,
                                                                                             axis=1)
    deposition_flux_nb_dry_dep['Cn'] = deposition_flux_nb_dry_dep.iloc[:,
                                       0:(deposition_flux_nb_dry_dep.shape[1])].sum(min_count=1, axis=1)

    return VDDP1,cte_uncert,F_diffusive_nb_without_heavy_correction, F_diffusive_mass_without_heavy_correction, diameters,deposition_flux_mass_dry_dep,deposition_flux_nb_dry_dep


