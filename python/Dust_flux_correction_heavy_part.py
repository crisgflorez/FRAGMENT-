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
from plots_PSD import plot_PSD_diffusive_flux_u_star_per_bin, plot_PSD_diffusive_flux, \
    plot_PSD_together_specific_mean_timesteps, plot_PSD_together_specific_timesteps, plot_PSD_together_upper_lower, \
    plot_PSD_together_dust_fluxes, plot_total_dust_flux_nb_per_bin, plot_total_dust_flux_mass_per_bin, \
    plot_total_dust_flux_nb, plot_total_dust_flux_mass, plot_comparison_total_dust_flux_nb
from matplotlib.pyplot import cm
import math
from wind_direction_mean_functions import wind_components, mean_sdir
from windrose import WindroseAxes, clean
from windrose import WindAxes
import matplotlib.ticker as mticker
from matplotlib.ticker import AutoMinorLocator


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

def calculations_dust_fluxes(limit_int, aggreg_int, corrected_val, friction_vel):
    # STEP 1: ESTIMATE DIFFUSIVE FLUX
    # correction_heavy= (1+(bheta² * w_t² / (sigma_w)²)⁻(1/2)
    # dif_conc_mass = concen_lower-concen_upper in micrograms/m³
    # F_diffusive=Correction_heavy_part* u_star * k_von_karman*  (dif_conc_nb) / (ln(z_upper/z_lower)-psi_m(z_upper/ L)+psi_m (z_lower/L)

    # We start calculating the term dif_conc_mass
    # We open netcdf files of PSD from fidas1_upper and fidas2_lower
    # PSD are in particles/cm³
    # Specify the path of the file that you want to open
    if corrected_val == True:
        path_lower = [
            '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190903_111500_corrected.nc',
            '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190907_111500_corrected.nc']
    else:
        path_lower = [
            '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190903_111500.nc',
            '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190907_111500.nc']

    path_upper = [
        '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190903_111500.nc',
        '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190907_111500.nc']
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

    if aggreg_int == True:
        path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/terminal_vel/terminal_vel_aggregated_intervals.nc'
        terminal_vel = open_any_netcdf(path, 'terminal_vel')
        terminal_vel = terminal_vel.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
    else:
        path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/terminal_vel/terminal_vel.nc'
        terminal_vel = open_any_netcdf(path, 'terminal_vel')
        terminal_vel = terminal_vel.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

    ##For some applications we want to limit the interval to 0.20 to 17.78microns
    if limit_int == True:
        psd_dataframe_upper = psd_dataframe_upper.iloc[:, 10:72]
        psd_dataframe_upper = psd_dataframe_upper.T.reset_index(drop=True).T
        psd_dataframe_lower = psd_dataframe_lower.iloc[:, 10:72]
        psd_dataframe_lower = psd_dataframe_lower.T.reset_index(drop=True).T
        diameters = diameters[10:72].reset_index(drop=True)
        if aggreg_int == True:
            terminal_vel = terminal_vel.iloc[:, 5:36]
            terminal_vel = terminal_vel.T.reset_index(drop=True).T
        else:
            terminal_vel = terminal_vel.iloc[:, 10:72]
            terminal_vel = terminal_vel.T.reset_index(drop=True).T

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
        path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/terminal_vel/terminal_vel__aggregated_intervals.nc'
    else:  # We read netcdf file for terminal velocity
        path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/terminal_vel/terminal_vel.nc'

    # We calculate the difference between lower and upper concentrations
    dif_conc_nb = psd_dataframe_lower - psd_dataframe_upper

    # We transfor the concentrations to micrograms/m³ because original files are in particles/cm³
    dif_conc_nb['Cn'] = dif_conc_nb.iloc[:, 0:(dif_conc_nb.shape[1])].sum(axis=1)
    dif_conc_mass = PSD_in_mass(dif_conc_nb, diameters, 'log_mean')

    # Then we calculate the term correction_heavy
    # We do a 15-min average
    terminal_vel_avg15min = terminal_vel.resample('15min', label='right').mean()  # from 00:00:00.00 to 00:14:59.98
    terminal_vel_avg15min = terminal_vel_avg15min.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]

    # We calculate mean_log_diameter for each interval
    mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
                np.log(diameters.diam_max) - np.log(diameters.diam_min))

    Freq = '20L'
    dat_nb = 2  # dat_nb=1 refers to datalogger1 and dat_nb=2 refers to datalogger2
    path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/3dsonics/w.nc'  # Path where it is w file
    w = open_datalogger_netcdf(path, Freq, dat_nb)
    w = w.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

    days_campaign = list(OrderedDict.fromkeys(list(w.index.day)))
    # function cov of python calculate the covariance by dividing per n-1 instead of n
    # when there is a nan automatically cov deletes that pair of data
    # min_periods=30000 makes that the covariance is only calculated when there are at least 10min of data. If this not happen then it is written a nan
    # we want to calculate the variance that it is the same as calculating the covariance of the same variable
    w01w01 = w.groupby(pd.Grouper(freq='15Min', closed='left', label='right')).apply(
        lambda x: x['w01'].cov(x['w01'], min_periods=30000))
    w01w01 = w01w01.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]
    # w03w03 = w.groupby(pd.Grouper(freq='15Min', closed='left', label='right')).apply(
    #    lambda x: x['w03'].cov(x['w03'], min_periods=30000))

    correction_heavy_1m = pd.DataFrame(index=w01w01.index)
    # correction_heavy_3m = pd.DataFrame(index=w03w03.index)
    # correction_heavy_1m_cte = pd.DataFrame(index=w01w01.index)

    # We will calculate the correcting term using the variance of vertical wind at 1m
    for idx, i in enumerate(mean_log_diam):
        print(i, idx)
        correction_heavy_1m[idx] = (1 + ((terminal_vel_avg15min.iloc[:, idx]) ** 2 / (w01w01))) ** (-1 / 2)
        # correction_heavy_1m_cte[idx] = (1+((np.array(terminal_vel_cte[idx]))**2/(w01w01)))**(-1/2)
        # correction_heavy_3m[idx] = (1+((terminal_vel_avg15min[idx])**2/(w03w03)))**(-1/2)

    # correction_heavy_1m_mean= correction_heavy_1m.mean(skipna=True, axis=0)
    # correction_heavy_3m_mean= correction_heavy_3m.mean(skipna=True, axis=0)
    # correction_heavy_1m_cte_mean=correction_heavy_1m_cte.mean(skipna=True, axis=0)

    ###We load friction velocity data, L and z0
    # Specify the path of the file that you want to open
    if friction_vel == 'law':
        path_u = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/u_star_law.nc'
    else:
        path_u = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/u_star_1m_ec.nc'

    path_L = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/L_law.nc'
    path_z0 = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/z0_law.nc'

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
    # Lower fidas was placed at 1.83m from 7th Sept 2019 at 10:15:00UTC==zeta_lower.index[380]
    # Before lower fidas was placed at 1,69m

    z = pd.DataFrame({'upper': [3.47] * L_law.shape[0], 'lower': [1.83] * L_law.shape[0]}, index=L_law.index)
    z.lower[z.index[0]:z.index[380]] = 1.69

    def psi_m_and_psi_h(z, L, z0, sim_type):
        # sim_type= Similarity function type  sim_type == 'Businger' or sim_type== 'Högstrom'
        zeta = z / L
        zeta0 = z0 / L

        if zeta > 0:  # stable conditions(L > 0)
            if sim_type == 'Businger':
                psi_m = -4.7 * zeta  # Following Businger (1971)
                psi_h = 0.26 * np.log(z / z0) - 4.7 * zeta
            if sim_type == 'Högstrom':
                psi_m = -6 * zeta  # Following Businger+Högström(1988)
                psi_h = 0.05 * np.log(z / z0) - 7.8 * zeta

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
    for i in L_law.index:
        print(i)
        psi_m_upper, psi_h_upper = psi_m_and_psi_h(z.upper.loc[i], L_law.L_law.loc[i], z0_law.z0_law.loc[i], 'Högstrom')
        psi_m_lower, psi_h_lower = psi_m_and_psi_h(z.lower.loc[i], L_law.L_law.loc[i], z0_law.z0_law.loc[i], 'Högstrom')
        psi_m_total_upper.append(psi_m_upper)
        psi_m_total_lower.append(psi_m_lower)

    psi_m_total = pd.DataFrame({'upper': psi_m_total_upper, 'lower': psi_m_total_lower}, index=z.index)

    kappa = 0.4

    log_heights = pd.DataFrame({'log_heights': [np.log(3.47 / 1.83)] * L_law.shape[0]}, index=L_law.index)
    log_heights.log_heights[log_heights.index[0]:log_heights.index[380]] = np.log(3.47 / 1.69)

    dif_conc_mass.drop(['Cn_mass'], axis=1, inplace=True)
    dif_conc_nb.drop(['Cn'], axis=1, inplace=True)
    F_diffusive_mass = pd.DataFrame()
    F_diffusive_nb = pd.DataFrame()
    F_diffusive_mass_without_heavy_correction = pd.DataFrame()
    F_diffusive_nb_without_heavy_correction = pd.DataFrame()

    # We finally estimate the diffusive flux
    for idx, i in enumerate(diameters.diam_mean):
        print(idx, i)
        # dif_conc_mass is in micrograms/m³
        # dif_conc_nb is in particles/cm³ so we multiply by *pow(10, 6) in order to have it in particles/m³
        F_diffusive_mass[idx] = (correction_heavy_1m.iloc[:, idx] * u_star_law.u_star_law * kappa * dif_conc_mass.iloc[
                                                                                                    :, idx]) / (
                                            log_heights.log_heights - psi_m_total.upper + psi_m_total.lower)
        F_diffusive_nb[idx] = (correction_heavy_1m.iloc[:, idx] * u_star_law.u_star_law * kappa * 1 * pow(10,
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

    # STEP 2: ESTIMATE DEPOSITION FLUX FOR LEVEL Z
    # level z is the intermediate level between upper and lower concentrations
    # mean between upper and lower concentration in Particles/cm³
    psd_intermediate = (psd_dataframe_upper + psd_dataframe_lower) / 2
    psd_intermediate = psd_intermediate.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]

    # We transfor the concentrations to micrograms/m³ because original files are in particles/cm³
    psd_intermediate['Cn'] = psd_intermediate.iloc[:, 0:(psd_intermediate.shape[1])].sum(axis=1)
    psd_intermediate_mass = PSD_in_mass(psd_intermediate, diameters, 'log_mean')  # in micrograms/m³
    psd_intermediate_mass.drop(['Cn_mass'], axis=1, inplace=True)
    psd_intermediate = psd_intermediate * pow(10, 6)  # we transform Particles/cm³ to Particles/m³
    psd_intermediate.drop(['Cn'], axis=1, inplace=True)

    deposition_flux_mass = -psd_intermediate_mass.iloc[:, :] * terminal_vel_avg15min.iloc[:, :]
    deposition_flux_nb = -psd_intermediate.iloc[:, :] * terminal_vel_avg15min.iloc[:, :]

    # STEP 3: F_c= F_diffusive_mass + deposition_flux_mass
    F_c_mass = F_diffusive_mass + deposition_flux_mass
    F_c_nb = F_diffusive_nb + deposition_flux_nb

    # STEP 4: ESTIMATE SURFACE DUST CONCENTRATION
    # Cr = ((C(z) + F_c/w_t)/((7*z)/(z0))**(-w_t / k*u_star)) - F_c/w_t
    # Cr=(a/b) - c
    # We first calculate the term b=((7*z)/(z0))**(-w_t / k*u_star))
    # b=t**y=t**(-terminal_vel_avg15min/x)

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

    # we filter friction velocities below 0.2m/s
    u_star_law = u_star_law.mask(u_star_law < 0.2)

    # We filter z0<10⁻6m
    # z0_law.iloc[(np.where(z0_law.z0_law < 10 ** (-6)))[0], 0] = np.nan

    von_karman = 0.4  # Von karman constant
    x = von_karman * u_star_law.u_star_law

    def calculate_a_b_c_cr(z, z0_law, L_law, terminal_vel_avg15min, psd_dataframe_upper_mass, F_c_mass,
                           psd_dataframe_upper, F_c_nb, z0_type, model):
        # z0_type can be 'instant'--> Instant value or 'mean'-->Mean value of the whole campaign
        # model used for the concentration profile of dust. It can be 'kind' or 'Freire'
        # Kind(1992) model is valid for neutral stability.However, significant transport may occur under unstable conditions
        # Freire et al(2016) takes into account atmosphere stability
        # psd_dataframe_upper is in Particles/m³ (already transformated from particles/cm³)

        b = pd.DataFrame()
        if z0_type == 'instant':
            t = (7 * z) / (z0_law.z0_law)
        if z0_type == 'mean':
            t = (7 * z) / (z0_law.z0_law.mean())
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

    a_upper_mean, b_upper_mean, c_upper_mean, C_r_upper_mean, a_nb_upper_mean, c_nb_upper_mean, C_r_nb_upper_mean = calculate_a_b_c_cr(
        z.upper, z0_law, L_law, terminal_vel_avg15min, psd_dataframe_upper_mass, F_c_mass, psd_dataframe_upper, F_c_nb,
        z0_type='mean', model='Freire')
    a_upper_inst, b_upper_inst, c_upper_inst, C_r_upper_inst, a_nb_upper_inst, c_nb_upper_inst, C_r_nb_upper_inst = calculate_a_b_c_cr(
        z.upper, z0_law, L_law, terminal_vel_avg15min, psd_dataframe_upper_mass, F_c_mass, psd_dataframe_upper, F_c_nb,
        z0_type='instant', model='Freire')

    # a_upper_inst_F,b_upper_inst_F,c_upper_inst_F,C_r_upper_inst_F,a_nb_upper_inst_F,c_nb_upper_inst_F,C_r_nb_upper_inst_F=calculate_a_b_c_cr(z.upper,z0_law,L_law,terminal_vel_avg15min,psd_dataframe_upper_mass,F_c_mass,psd_dataframe_upper,F_c_nb,z0_type='instant',model='Freire')

    a_lower_mean, b_lower_mean, c_lower_mean, C_r_lower_mean, a_nb_lower_mean, c_nb_lower_mean, C_r_nb_lower_mean = calculate_a_b_c_cr(
        z.lower, z0_law, L_law, terminal_vel_avg15min, psd_dataframe_lower_mass, F_c_mass, psd_dataframe_upper, F_c_nb,
        z0_type='mean', model='Freire')
    a_lower_inst, b_lower_inst, c_lower_inst, C_r_lower_inst, a_nb_lower_inst, c_nb_lower_inst, C_r_nb_lower_inst = calculate_a_b_c_cr(
        z.lower, z0_law, L_law, terminal_vel_avg15min, psd_dataframe_lower_mass, F_c_mass, psd_dataframe_upper, F_c_nb,
        z0_type='instant', model='Freire')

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

    C_r_upper_inst.drop(['Cn_mass'], axis=1, inplace=True)
    C_r_nb_upper_inst.drop(['Cn'], axis=1, inplace=True)

    surf_deposition_flux_mass_upper_inst = -C_r_upper_inst * terminal_vel_avg15min
    surf_deposition_flux_nb_upper_inst = -C_r_nb_upper_inst * terminal_vel_avg15min

    # STEP 5: ESTIMATE SURFACE DUST FLUX
    dust_flux_mass = F_c_mass - surf_deposition_flux_mass_upper_inst
    dust_flux_nb = F_c_nb - surf_deposition_flux_nb_upper_inst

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
    surf_deposition_flux_mass_upper_inst['Cn_mass'] = surf_deposition_flux_mass_upper_inst.iloc[:,
                                                      0:(surf_deposition_flux_mass_upper_inst.shape[1])].sum(
        min_count=1, axis=1)
    surf_deposition_flux_nb_upper_inst['Cn'] = surf_deposition_flux_nb_upper_inst.iloc[:,
                                               0:(surf_deposition_flux_nb_upper_inst.shape[1])].sum(min_count=1, axis=1)
    dust_flux_mass['Cn_mass'] = dust_flux_mass.iloc[:, 0:(dust_flux_mass.shape[1])].sum(min_count=1, axis=1)
    dust_flux_nb['Cn'] = dust_flux_nb.iloc[:, 0:(dust_flux_nb.shape[1])].sum(min_count=1, axis=1)
    C_r_upper_inst['Cn_mass'] = C_r_upper_inst.iloc[:, 0:(C_r_upper_inst.shape[1])].sum(min_count=1, axis=1)
    C_r_nb_upper_inst['Cn'] = C_r_nb_upper_inst.iloc[:, 0:(C_r_nb_upper_inst.shape[1])].sum(min_count=1, axis=1)

    # We remove all values in which surf dust flux in number or in mass are negative
    # dust_flux_nb.iloc[(np.where(dust_flux_mass.Cn_mass < 0))[0]]=np.nan
    # dust_flux_mass.iloc[(np.where(dust_flux_nb.Cn < 0))[0]]=np.nan
    # dust_flux_mass.iloc[(np.where(dust_flux_mass.Cn_mass < 0))[0]]=np.nan
    # dust_flux_nb.iloc[(np.where(dust_flux_nb.Cn < 0))[0]]=np.nan

    # We remove values of the diffusive flux when there is no emission
    # F_diffusive_nb.iloc[pd.isnull(dust_flux_nb.Cn).nonzero()[0]]=np.nan
    # F_diffusive_mass.iloc[pd.isnull(dust_flux_nb.Cn).nonzero()[0]]=np.nan

    # We remove the dust_flux values in which total diffusive flux is negative
    # dust_flux_nb.iloc[(np.where(F_diffusive_nb.Cn < 0))[0]]=np.nan
    # dust_flux_mass.iloc[(np.where(F_diffusive_nb.Cn < 0))[0]]=np.nan
    # dust_flux_nb.iloc[(np.where(F_diffusive_mass.Cn_mass < 0))[0]]=np.nan
    # dust_flux_mass.iloc[(np.where(F_diffusive_mass.Cn_mass < 0))[0]]=np.nan

    # We remove the diffusive_flux values in which total diffusive flux in number or mass is negative
    # F_diffusive_nb.iloc[(np.where(F_diffusive_mass.Cn_mass < 0))[0]]=np.nan
    # F_diffusive_mass.iloc[(np.where(F_diffusive_nb.Cn < 0))[0]]=np.nan
    # F_diffusive_nb.iloc[(np.where(F_diffusive_nb.Cn < 0))[0]]=np.nan
    # F_diffusive_mass.iloc[(np.where(F_diffusive_mass.Cn_mass < 0))[0]]=np.nan

    # We remove values of deposition fluxes in which we do not have values for F_diffusive and surf. dust flux
    # deposition_flux_nb.iloc[np.where(np.isnan(dust_flux_mass.Cn_mass))] = np.nan
    # deposition_flux_mass.iloc[np.where(np.isnan(dust_flux_mass.Cn_mass))] = np.nan
    # surf_deposition_flux_nb_upper_inst.iloc[np.where(np.isnan(dust_flux_mass.Cn_mass))] = np.nan
    # surf_deposition_flux_mass_upper_inst.iloc[np.where(np.isnan(dust_flux_mass.Cn_mass))] = np.nan

    # We remove values of diffusive flux without correction for diffusivity cte in which we do not have values for F_diffusive and surf. dust flux
    # F_diffusive_nb_without_heavy_correction.iloc[np.where(np.isnan(dust_flux_mass.Cn_mass))] = np.nan
    # F_diffusive_mass_without_heavy_correction.iloc[np.where(np.isnan(dust_flux_mass.Cn_mass))] = np.nan

    # We remove values of F_c_flux in which we do not have values for F_diffusive and surf. dust flux
    # F_c_nb.iloc[np.where(np.isnan(dust_flux_mass.Cn_mass))] = np.nan
    # F_c_mass.iloc[np.where(np.isnan(dust_flux_mass.Cn_mass))] = np.nan

    # surf_deposition_flux_mass_upper_inst.drop(['Cn_mass'], axis=1, inplace=True)
    return psd_dataframe_lower, psd_dataframe_lower_mass, psd_dataframe_upper, psd_dataframe_upper_mass, F_diffusive_nb, F_diffusive_mass, F_diffusive_nb_without_heavy_correction, F_diffusive_mass_without_heavy_correction, deposition_flux_nb, deposition_flux_mass, a_upper_inst, b_upper_inst, c_upper_inst, C_r_nb_upper_inst, C_r_nb_upper_mean, C_r_nb_lower_inst, C_r_nb_lower_mean, C_r_upper_inst, C_r_upper_mean, C_r_lower_inst, C_r_lower_mean, F_c_nb, F_c_mass, surf_deposition_flux_nb_upper_inst, surf_deposition_flux_mass_upper_inst, dust_flux_nb, dust_flux_mass, diameters, u_star_law


# F_diffusive_nb_c,F_diffusive_mass_c,deposition_flux_mass_c,C_r_upper_inst_c,C_r_upper_mean_c,C_r_lower_inst_c,C_r_lower_mean_c,F_c_mass_c,surf_deposition_flux_mass_upper_inst_c,dust_flux_mass_c,diameters,u_star_1m_ec=calculations_dust_fluxes(limit_int=True,aggreg_int=False,corrected_val=False,friction_vel='ec')
# u_star_1m_ec = u_star_1m_ec.rename(columns={'u_star_law':'u_star_1m_ec'})
# u_star_1m_ec.iloc[np.where(np.isnan(dust_flux_mass_c.Cn_mass))]=np.nan

psd_dataframe_lower, psd_dataframe_lower_mass, psd_dataframe_upper, psd_dataframe_upper_mass, F_diffusive_nb, F_diffusive_mass, F_diffusive_nb_without_heavy_correction, F_diffusive_mass_without_heavy_correction, deposition_flux_nb, deposition_flux_mass, a_upper_inst, b_upper_inst, c_upper_inst, C_r_nb_upper_inst, C_r_nb_upper_mean, C_r_nb_lower_inst, C_r_nb_lower_mean, C_r_upper_inst, C_r_upper_mean, C_r_lower_inst, C_r_lower_mean, F_c_nb, F_c_mass, surf_deposition_flux_nb_upper_inst, surf_deposition_flux_mass_upper_inst, dust_flux_nb, dust_flux_mass, diameters, u_star_law = calculations_dust_fluxes(
    limit_int=True, aggreg_int=False, corrected_val=False, friction_vel='law')

# We filter in fluxes the values when friction velocities were below 0.2m/s
F_diffusive_nb.iloc[np.where(np.isnan(u_star_law.u_star_law))] = np.nan
F_diffusive_mass.iloc[np.where(np.isnan(u_star_law.u_star_law))] = np.nan
F_diffusive_nb_without_heavy_correction.iloc[np.where(np.isnan(u_star_law.u_star_law))] = np.nan
F_diffusive_mass_without_heavy_correction.iloc[np.where(np.isnan(u_star_law.u_star_law))] = np.nan
deposition_flux_nb.iloc[np.where(np.isnan(u_star_law.u_star_law))] = np.nan
deposition_flux_mass.iloc[np.where(np.isnan(u_star_law.u_star_law))] = np.nan
surf_deposition_flux_nb_upper_inst.iloc[np.where(np.isnan(u_star_law.u_star_law))] = np.nan
surf_deposition_flux_mass_upper_inst.iloc[np.where(np.isnan(u_star_law.u_star_law))] = np.nan

# We do not use the negative values in F_diffusive
F_diffusive_nb[F_diffusive_nb < 0] = np.nan
F_diffusive_mass[F_diffusive_mass < 0] = np.nan

# We load wind speed (wspd)
wspd = open_datalogger_netcdf(
    path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/2dsonics/wspd.nc', Freq='1S', dat_nb=1)
wspd = wspd.replace(-9999, np.nan)
# We do a 15-min average
wspd_avg15min = wspd.resample('15min', label='right').mean()  # from 00:00:00.00 to 00:14:59.98

# We load wind direction (sdir)
sdir = open_datalogger_netcdf(
    path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/2dsonics/sdir.nc', Freq='1S', dat_nb=1)
sdir = sdir.replace(-9999, np.nan)

# We calculate the wind components for each height at 1s resolution because we want 15min average of wind direction
wind_comp_004 = wind_components(wspd.wspd004, sdir.sdir004)
wind_comp_008 = wind_components(wspd.wspd008, sdir.sdir008)
wind_comp_02 = wind_components(wspd.wspd02, sdir.sdir02)
wind_comp_05 = wind_components(wspd.wspd05, sdir.sdir05)
wind_comp_10 = wind_components(wspd.wspd10, sdir.sdir10)

wind_comp = pd.concat([wind_comp_004, wind_comp_008, wind_comp_02, wind_comp_05, wind_comp_10], axis=1)
wind_comp.columns = ['U_004', 'V_004', 'U_008', 'V_008', 'U_02', 'V_02', 'U_05', 'V_05', 'U_10', 'V_10']
del wind_comp_02, wind_comp_008, wind_comp_004, wind_comp_10, wind_comp_05
sdir_avg15min = mean_sdir(wind_comp)  # We calculate 15min avg wind direction of 2 sonics

wspd_avg15min = wspd_avg15min.loc[F_diffusive_nb.index[0]:F_diffusive_nb.index[-1]]
sdir_avg15min = sdir_avg15min.loc[F_diffusive_nb.index[0]:F_diffusive_nb.index[-1]]

sdir_avg15min.iloc[np.where(np.isnan(u_star_law.u_star_law))] = np.nan
wspd_avg15min.iloc[np.where(np.isnan(u_star_law.u_star_law))] = np.nan

# We remove friction velocity values when the net diffusive flux is negative
u_star_law.iloc[np.where(np.isnan(F_diffusive_nb.Cn))] = np.nan

# We calculate dlogd
dlogd = [(math.log(diameters.diam_max.iloc[idx] * pow(10, -6)) - math.log(diameters.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters))]

limits_sectors = [((sdir_avg15min.sdir02 >= 50) & (sdir_avg15min.sdir02 < 100)),
                  ((sdir_avg15min.sdir02 >= 100) & (sdir_avg15min.sdir02 < 150)),
                  ((sdir_avg15min.sdir02 >= 150) & (sdir_avg15min.sdir02 < 300)),
                  ((sdir_avg15min.sdir02 >= 300) & (sdir_avg15min.sdir02 <= 360)) | (
                              (sdir_avg15min.sdir02 >= 0) & (sdir_avg15min.sdir02 < 50))]
psd_dataframe_upper_wd, psd_dataframe_upper_mass_wd = psd_classified_per_wd(psd_dataframe_upper,
                                                                            psd_dataframe_upper_mass, sdir_avg15min,
                                                                            limits_sectors)

# u_star_law['intervals']=pd.cut(u_star_law.u_star_law, bins=[0.20,0.25,0.30,0.35,0.40,0.45,0.5,0.55,0.6]).astype(str)

u_star_law['intervals'] = pd.cut(u_star_law.u_star_law,
                                 bins=[0, 0.05, 0.1, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 1]).astype(str)
index_0_005 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.0, 0.05]')[0], 0].index
index_005_01 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.05, 0.1]')[0], 0].index
index_01_015 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.1, 0.15]')[0], 0].index
index_015_02 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.15, 0.2]')[0], 0].index
index_020_025 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.2, 0.25]')[0], 0].index
index_025_030 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.25, 0.3]')[0], 0].index
index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.3, 0.35]')[0], 0].index
index_035_040 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.35, 0.4]')[0], 0].index
index_040_1 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.4, 1]')[0], 0].index
# index_045_050=u_star_law.iloc[np.where(u_star_law.intervals=='(0.45, 0.5]')[0],0].index
# index_050_055=u_star_law.iloc[np.where(u_star_law.intervals=='(0.5, 0.55]')[0],0].index
# index_055_060=u_star_law.iloc[np.where(u_star_law.intervals=='(0.55, 0.6]')[0],0].index

# We join in a list of list all the timesteps
indexes_timestamps = []
indexes_timestamps.append([index_0_005])
indexes_timestamps.append([index_005_01])
indexes_timestamps.append([index_01_015])
indexes_timestamps.append([index_015_02])
indexes_timestamps.append([index_020_025])
indexes_timestamps.append([index_025_030])
indexes_timestamps.append([index_030_035])
indexes_timestamps.append([index_035_040])
indexes_timestamps.append([index_040_1])


def flux_classified_per_index_ustar(psd_dataframe_lower_200_300, psd_dataframe_lower_mass_200_300, indexes_timestamps):
    # index_timestamp contains the timestamps of the friction velocity values within a specific interval
    psd_dataframe_lower_200_300_020_025 = psd_dataframe_lower_200_300.loc[indexes_timestamps[0][0]]
    psd_dataframe_lower_mass_200_300_020_025 = psd_dataframe_lower_mass_200_300.loc[indexes_timestamps[0][0]]

    psd_dataframe_lower_200_300_025_030 = psd_dataframe_lower_200_300.loc[indexes_timestamps[1][0]]
    psd_dataframe_lower_mass_200_300_025_030 = psd_dataframe_lower_mass_200_300.loc[indexes_timestamps[1][0]]

    psd_dataframe_lower_200_300_030_035 = psd_dataframe_lower_200_300.loc[indexes_timestamps[2][0]]
    psd_dataframe_lower_mass_200_300_030_035 = psd_dataframe_lower_mass_200_300.loc[indexes_timestamps[2][0]]

    psd_dataframe_lower_200_300_035_040 = psd_dataframe_lower_200_300.loc[indexes_timestamps[3][0]]
    psd_dataframe_lower_mass_200_300_035_040 = psd_dataframe_lower_mass_200_300.loc[indexes_timestamps[3][0]]

    # psd_dataframe_lower_200_300_040_045=np.nan
    # psd_dataframe_lower_mass_200_300_040_045=np.nan
    # psd_dataframe_lower_200_300_040_045=psd_dataframe_lower_200_300.loc[indexes_timestamps[4][0]]
    # psd_dataframe_lower_mass_200_300_040_045=psd_dataframe_lower_mass_200_300.loc[indexes_timestamps[4][0]]

    return psd_dataframe_lower_200_300_020_025, psd_dataframe_lower_mass_200_300_020_025, psd_dataframe_lower_200_300_025_030, psd_dataframe_lower_mass_200_300_025_030, psd_dataframe_lower_200_300_030_035, psd_dataframe_lower_mass_200_300_030_035, psd_dataframe_lower_200_300_035_040, psd_dataframe_lower_mass_200_300_035_040


# We remove psd values in which friction velocity is nan
psd_dataframe_upper_mass.iloc[np.where(np.isnan(u_star_law.u_star_law))] = np.nan
psd_dataframe_lower_mass.iloc[np.where(np.isnan(u_star_law.u_star_law))] = np.nan
psd_dataframe_upper.iloc[np.where(np.isnan(u_star_law.u_star_law))] = np.nan
psd_dataframe_lower.iloc[np.where(np.isnan(u_star_law.u_star_law))] = np.nan

# We identify PSD when sdir02 is between 200 and 300º
psd_dataframe_upper_200_300, psd_dataframe_upper_mass_200_300 = psd_classified_per_wd(psd_dataframe_upper,
                                                                                      psd_dataframe_upper_mass,
                                                                                      condition_filter=((
                                                                                                                    sdir_avg15min.sdir02 > 200) & (
                                                                                                                    sdir_avg15min.sdir02 < 300)))
psd_dataframe_lower_200_300, psd_dataframe_lower_mass_200_300 = psd_classified_per_wd(psd_dataframe_lower,
                                                                                      psd_dataframe_lower_mass,
                                                                                      condition_filter=((
                                                                                                                    sdir_avg15min.sdir02 > 200) & (
                                                                                                                    sdir_avg15min.sdir02 < 300)))
F_diffusive_nb_200_300, F_diffusive_mass_200_300 = psd_classified_per_wd(F_diffusive_nb, F_diffusive_mass,
                                                                         condition_filter=(
                                                                                     (sdir_avg15min.sdir02 > 200) & (
                                                                                         sdir_avg15min.sdir02 < 300)))

F_diffusive_nb_200_300_020_025, F_diffusive_mass_200_300_020_025, F_diffusive_nb_200_300_025_030, F_diffusive_mass_200_300_025_030, F_diffusive_nb_200_300_030_035, F_diffusive_mass_200_300_030_035, F_diffusive_nb_200_300_035_040, F_diffusive_mass_200_300_035_040 = flux_classified_per_index_ustar(
    F_diffusive_nb_200_300, F_diffusive_mass_200_300, indexes_timestamps)

u_star_200_300 = u_star_law.iloc[np.where((sdir_avg15min.sdir02 > 200) & (sdir_avg15min.sdir02 < 300))]

# We group values according to their friction velocity
psd_dataframe_lower_200_300_020_025, psd_dataframe_lower_mass_200_300_020_025, psd_dataframe_lower_200_300_025_030, psd_dataframe_lower_mass_200_300_025_030, psd_dataframe_lower_200_300_030_035, psd_dataframe_lower_mass_200_300_030_035, psd_dataframe_lower_200_300_035_040, psd_dataframe_lower_mass_200_300_035_040, psd_dataframe_lower_200_300_040_045, psd_dataframe_lower_mass_200_300_040_045, psd_dataframe_upper_200_300_020_025, psd_dataframe_upper_mass_200_300_020_025, psd_dataframe_upper_200_300_025_030, psd_dataframe_upper_mass_200_300_025_030, psd_dataframe_upper_200_300_030_035, psd_dataframe_upper_mass_200_300_030_035, psd_dataframe_upper_200_300_035_040, psd_dataframe_upper_mass_200_300_035_040, psd_dataframe_upper_200_300_040_045, psd_dataframe_upper_mass_200_300_040_045 = psd_classified_per_index_ustar(
    psd_dataframe_lower_200_300, psd_dataframe_lower_mass_200_300, psd_dataframe_upper_200_300,
    psd_dataframe_upper_mass_200_300, indexes_timestamps)

# We identify PSD when sdir02 is between 50 and 150º
psd_dataframe_upper_50_150, psd_dataframe_upper_mass_50_150 = psd_classified_per_wd(psd_dataframe_upper,
                                                                                    psd_dataframe_upper_mass,
                                                                                    condition_filter=((
                                                                                                                  sdir_avg15min.sdir02 > 50) & (
                                                                                                                  sdir_avg15min.sdir02 < 150)))
psd_dataframe_lower_50_150, psd_dataframe_lower_mass_50_150 = psd_classified_per_wd(psd_dataframe_lower,
                                                                                    psd_dataframe_lower_mass,
                                                                                    condition_filter=((
                                                                                                                  sdir_avg15min.sdir02 > 50) & (
                                                                                                                  sdir_avg15min.sdir02 < 150)))

F_diffusive_nb_50_150, F_diffusive_mass_50_150 = psd_classified_per_wd(F_diffusive_nb, F_diffusive_mass,
                                                                       condition_filter=((sdir_avg15min.sdir02 > 50) & (
                                                                                   sdir_avg15min.sdir02 < 150)))
F_diffusive_nb_50_150_020_025, F_diffusive_mass_50_150_020_025, F_diffusive_nb_50_150_025_030, F_diffusive_mass_50_150_025_030, F_diffusive_nb_50_150_030_035, F_diffusive_mass_50_150_030_035, F_diffusive_nb_50_150_035_040, F_diffusive_mass_50_150_035_040 = flux_classified_per_index_ustar(
    F_diffusive_nb_50_150, F_diffusive_mass_50_150, indexes_timestamps)

u_star_50_150 = u_star_law.iloc[np.where((sdir_avg15min.sdir02 > 50) & (sdir_avg15min.sdir02 < 150))]

# We group values according to their friction velocity
psd_dataframe_lower_50_150_020_025, psd_dataframe_lower_mass_50_150_020_025, psd_dataframe_lower_50_150_025_030, psd_dataframe_lower_mass_50_150_025_030, psd_dataframe_lower_50_150_030_035, psd_dataframe_lower_mass_50_150_030_035, psd_dataframe_lower_50_150_035_040, psd_dataframe_lower_mass_50_150_035_040, psd_dataframe_lower_50_150_040_045, psd_dataframe_lower_mass_50_150_040_045, psd_dataframe_upper_50_150_020_025, psd_dataframe_upper_mass_50_150_020_025, psd_dataframe_upper_50_150_025_030, psd_dataframe_upper_mass_50_150_025_030, psd_dataframe_upper_50_150_030_035, psd_dataframe_upper_mass_50_150_030_035, psd_dataframe_upper_50_150_035_040, psd_dataframe_upper_mass_50_150_035_040, psd_dataframe_upper_50_150_040_045, psd_dataframe_upper_mass_50_150_040_045 = psd_classified_per_index_ustar(
    psd_dataframe_lower_50_150, psd_dataframe_lower_mass_50_150, psd_dataframe_upper_50_150,
    psd_dataframe_upper_mass_50_150, indexes_timestamps)

F_diffusive_nb_avg_dlogd, F_diffusive_nb_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(F_diffusive_nb,dlogd,only_normalization=True,last_col=True,limit_PSD=False)
F_diffusive_mass_avg_dlogd, F_diffusive_mass_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(F_diffusive_mass, dlogd, only_normalization=True,last_col=True,limit_PSD=False)

F_diffusive_nb_200_300_avg_dlogd, F_diffusive_nb_200_300_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(F_diffusive_nb_200_300, dlogd, True,
                                                                                   last_col=True)
F_diffusive_mass_200_300_avg_dlogd, F_diffusive_mass_200_300_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(F_diffusive_mass_200_300, dlogd,
                                                                                       True, last_col=True)

F_diffusive_nb_200_300_020_025_avg_dlogd, F_diffusive_nb_200_300_020_025_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    F_diffusive_nb_200_300_020_025, dlogd, False, last_col=True)
F_diffusive_mass_200_300_020_025_avg_dlogd, F_diffusive_mass_200_300_020_025_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    F_diffusive_mass_200_300_020_025, dlogd, False, last_col=True)

F_diffusive_nb_200_300_025_030_avg_dlogd, F_diffusive_nb_200_300_025_030_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    F_diffusive_nb_200_300_025_030, dlogd, False, last_col=True)
F_diffusive_mass_200_300_025_030_avg_dlogd, F_diffusive_mass_200_300_025_030_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    F_diffusive_mass_200_300_025_030, dlogd, False, last_col=True)

F_diffusive_nb_200_300_030_035_avg_dlogd, F_diffusive_nb_200_300_030_035_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    F_diffusive_nb_200_300_030_035, dlogd, False, last_col=True)
F_diffusive_mass_200_300_030_035_avg_dlogd, F_diffusive_mass_200_300_030_035_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    F_diffusive_mass_200_300_030_035, dlogd, False, last_col=True)

F_diffusive_nb_200_300_035_040_avg_dlogd, F_diffusive_nb_200_300_035_040_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    F_diffusive_nb_200_300_035_040, dlogd, False, last_col=True)
F_diffusive_mass_200_300_035_040_avg_dlogd, F_diffusive_mass_200_300_035_040_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    F_diffusive_mass_200_300_035_040, dlogd, False, last_col=True)

F_diffusive_nb_50_150_avg_dlogd, F_diffusive_nb_50_150_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(F_diffusive_nb_50_150, dlogd, True,
                                                                                 last_col=True)
F_diffusive_mass_50_150_avg_dlogd, F_diffusive_mass_50_150_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(F_diffusive_mass_50_150, dlogd,
                                                                                     True, last_col=True)

F_diffusive_nb_50_150_020_025_avg_dlogd, F_diffusive_nb_50_150_020_025_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    F_diffusive_nb_50_150_020_025, dlogd, False, last_col=True)
F_diffusive_mass_50_150_020_025_avg_dlogd, F_diffusive_mass_50_150_020_025_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    F_diffusive_mass_50_150_020_025, dlogd, False, last_col=True)

F_diffusive_nb_50_150_025_030_avg_dlogd, F_diffusive_nb_50_150_025_030_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    F_diffusive_nb_50_150_025_030, dlogd, False, last_col=True)
F_diffusive_mass_50_150_025_030_avg_dlogd, F_diffusive_mass_50_150_025_030_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    F_diffusive_mass_50_150_025_030, dlogd, False, last_col=True)

F_diffusive_nb_50_150_030_035_avg_dlogd, F_diffusive_nb_50_150_030_035_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    F_diffusive_nb_50_150_030_035, dlogd, False, last_col=True)
F_diffusive_mass_50_150_030_035_avg_dlogd, F_diffusive_mass_50_150_030_035_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    F_diffusive_mass_50_150_030_035, dlogd, False, last_col=True)

F_diffusive_nb_50_150_035_040_avg_dlogd, F_diffusive_nb_50_150_035_040_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    F_diffusive_nb_50_150_035_040, dlogd, False, last_col=True)
F_diffusive_mass_50_150_035_040_avg_dlogd, F_diffusive_mass_50_150_035_040_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    F_diffusive_mass_50_150_035_040, dlogd, False, last_col=True)

F_diffusive_nb_50_150_020_avg_dlogd, F_diffusive_nb_50_150_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(F_diffusive_nb_50_150, dlogd, True,
                                                                                     last_col=True)
F_diffusive_mass_50_150_avg_dlogd, F_diffusive_mass_50_150_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(F_diffusive_mass_50_150, dlogd,
                                                                                     True, last_col=True)

psd_dataframe_upper_mass_200_300_avg_dlogd, psd_dataframe_upper_mass_200_300_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_upper_mass_200_300, dlogd, True, last_col=False)
psd_dataframe_upper_200_300_avg_dlogd, psd_dataframe_upper_200_300_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_upper_200_300, dlogd, True, last_col=False)
psd_dataframe_upper_mass_50_150_avg_dlogd, psd_dataframe_upper_mass_50_150_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_upper_mass_50_150, dlogd, True, last_col=False)
psd_dataframe_upper_50_150_avg_dlogd, psd_dataframe_upper_50_150_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(psd_dataframe_upper_50_150,
                                                                                           dlogd, True, last_col=False)

psd_dataframe_upper_mass_200_300_020_025_avg_dlogd, psd_dataframe_upper_mass_200_300_020_025_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_upper_mass_200_300_020_025, dlogd, False, last_col=False)
psd_dataframe_upper_200_300_020_025_avg_dlogd, psd_dataframe_upper_200_300_020_025_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_upper_200_300_020_025, dlogd, False, last_col=False)
psd_dataframe_upper_mass_50_150_020_025_avg_dlogd, psd_dataframe_upper_mass_50_150_020_025_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_upper_mass_50_150_020_025, dlogd, False, last_col=False)
psd_dataframe_upper_50_150_020_025_avg_dlogd, psd_dataframe_upper_50_150_020_025_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_upper_50_150_020_025, dlogd, False, last_col=False)

psd_dataframe_upper_mass_200_300_025_030_avg_dlogd, psd_dataframe_upper_mass_200_300_025_030_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_upper_mass_200_300_025_030, dlogd, False, last_col=False)
psd_dataframe_upper_200_300_025_030_avg_dlogd, psd_dataframe_upper_200_300_025_030_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_upper_200_300_025_030, dlogd, False, last_col=False)
psd_dataframe_upper_mass_50_150_025_030_avg_dlogd, psd_dataframe_upper_mass_50_150_025_030_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_upper_mass_50_150_025_030, dlogd, False, last_col=False)
psd_dataframe_upper_50_150_025_030_avg_dlogd, psd_dataframe_upper_50_150_025_030_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_upper_50_150_025_030, dlogd, False, last_col=False)

psd_dataframe_upper_mass_200_300_030_035_avg_dlogd, psd_dataframe_upper_mass_200_300_030_035_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_upper_mass_200_300_030_035, dlogd, False, last_col=False)
psd_dataframe_upper_200_300_030_035_avg_dlogd, psd_dataframe_upper_200_300_030_035_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_upper_200_300_030_035, dlogd, False, last_col=False)
psd_dataframe_upper_mass_50_150_030_035_avg_dlogd, psd_dataframe_upper_mass_50_150_030_035_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_upper_mass_50_150_030_035, dlogd, False, last_col=False)
psd_dataframe_upper_50_150_030_035_avg_dlogd, psd_dataframe_upper_50_150_030_035_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_upper_50_150_030_035, dlogd, False, last_col=False)

psd_dataframe_upper_mass_200_300_035_040_avg_dlogd, psd_dataframe_upper_mass_200_300_035_040_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_upper_mass_200_300_035_040, dlogd, False, last_col=False)
psd_dataframe_upper_200_300_035_040_avg_dlogd, psd_dataframe_upper_200_300_035_040_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_upper_200_300_035_040, dlogd, False, last_col=False)
psd_dataframe_upper_mass_50_150_035_040_avg_dlogd, psd_dataframe_upper_mass_50_150_035_040_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_upper_mass_50_150_035_040, dlogd, False, last_col=False)
psd_dataframe_upper_50_150_035_040_avg_dlogd, psd_dataframe_upper_50_150_035_040_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_upper_50_150_035_040, dlogd, False, last_col=False)

psd_dataframe_upper_mass_200_300_040_045_avg_dlogd, psd_dataframe_upper_mass_200_300_040_045_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_upper_mass_200_300_040_045, dlogd, False, last_col=False)
psd_dataframe_upper_200_300_040_045_avg_dlogd, psd_dataframe_upper_200_300_040_045_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_upper_200_300_040_045, dlogd, False, last_col=False)
psd_dataframe_upper_mass_50_150_040_045_avg_dlogd, psd_dataframe_upper_mass_50_150_040_045_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_upper_mass_50_150_040_045, dlogd, False, last_col=False)
psd_dataframe_upper_50_150_040_045_avg_dlogd, psd_dataframe_upper_50_150_040_045_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_upper_50_150_040_045, dlogd, False, last_col=False)

psd_dataframe_lower_mass_200_300_avg_dlogd, psd_dataframe_lower_mass_200_300_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_lower_mass_200_300, dlogd, True, last_col=False)
psd_dataframe_lower_200_300_avg_dlogd, psd_dataframe_lower_200_300_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_lower_200_300, dlogd, True, last_col=False)
psd_dataframe_lower_mass_50_150_avg_dlogd, psd_dataframe_lower_mass_50_150_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_lower_mass_50_150, dlogd, True, last_col=False)
psd_dataframe_lower_50_150_avg_dlogd, psd_dataframe_lower_50_150_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(psd_dataframe_lower_50_150,
                                                                                           dlogd, True, last_col=False)

psd_dataframe_lower_mass_200_300_020_025_avg_dlogd, psd_dataframe_lower_mass_200_300_020_025_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_lower_mass_200_300_020_025, dlogd, False, last_col=False)
psd_dataframe_lower_200_300_020_025_avg_dlogd, psd_dataframe_lower_200_300_020_025_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_lower_200_300_020_025, dlogd, False, last_col=False)
psd_dataframe_lower_mass_50_150_020_025_avg_dlogd, psd_dataframe_lower_mass_50_150_020_025_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_lower_mass_50_150_020_025, dlogd, False, last_col=False)
psd_dataframe_lower_50_150_020_025_avg_dlogd, psd_dataframe_lower_50_150_020_025_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_lower_50_150_020_025, dlogd, False, last_col=False)

psd_dataframe_lower_mass_200_300_025_030_avg_dlogd, psd_dataframe_lower_mass_200_300_025_030_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_lower_mass_200_300_025_030, dlogd, False, last_col=False)
psd_dataframe_lower_200_300_025_030_avg_dlogd, psd_dataframe_lower_200_300_025_030_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_lower_200_300_025_030, dlogd, False, last_col=False)
psd_dataframe_lower_mass_50_150_025_030_avg_dlogd, psd_dataframe_lower_mass_50_150_025_030_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_lower_mass_50_150_025_030, dlogd, False, last_col=False)
psd_dataframe_lower_50_150_025_030_avg_dlogd, psd_dataframe_lower_50_150_025_030_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_lower_50_150_025_030, dlogd, False, last_col=False)

psd_dataframe_lower_mass_200_300_030_035_avg_dlogd, psd_dataframe_lower_mass_200_300_030_035_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_lower_mass_200_300_030_035, dlogd, False, last_col=False)
psd_dataframe_lower_200_300_030_035_avg_dlogd, psd_dataframe_lower_200_300_030_035_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_lower_200_300_030_035, dlogd, False, last_col=False)
psd_dataframe_lower_mass_50_150_030_035_avg_dlogd, psd_dataframe_lower_mass_50_150_030_035_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_lower_mass_50_150_030_035, dlogd, False, last_col=False)
psd_dataframe_lower_50_150_030_035_avg_dlogd, psd_dataframe_lower_50_150_030_035_avg_dlogd_norm ,estandar_error_dlogd,estandar_error_dlogd_norm= PSD_mean(
    psd_dataframe_lower_50_150_030_035, dlogd, False, last_col=False)

psd_dataframe_lower_mass_200_300_035_040_avg_dlogd, psd_dataframe_lower_mass_200_300_035_040_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_lower_mass_200_300_035_040, dlogd, False, last_col=False)
psd_dataframe_lower_200_300_035_040_avg_dlogd, psd_dataframe_lower_200_300_035_040_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_lower_200_300_035_040, dlogd, False, last_col=False)
psd_dataframe_lower_mass_50_150_035_040_avg_dlogd, psd_dataframe_lower_mass_50_150_035_040_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_lower_mass_50_150_035_040, dlogd, False, last_col=False)
psd_dataframe_lower_50_150_035_040_avg_dlogd, psd_dataframe_lower_50_150_035_040_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_lower_50_150_035_040, dlogd, False, last_col=False)

psd_dataframe_lower_mass_200_300_040_045_avg_dlogd, psd_dataframe_lower_mass_200_300_040_045_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_lower_mass_200_300_040_045, dlogd, False, last_col=False)
psd_dataframe_lower_200_300_040_045_avg_dlogd, psd_dataframe_lower_200_300_040_045_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_lower_200_300_040_045, dlogd, False, last_col=False)
psd_dataframe_lower_mass_50_150_040_045_avg_dlogd, psd_dataframe_lower_mass_50_150_040_045_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_lower_mass_50_150_040_045, dlogd, False, last_col=False)
psd_dataframe_lower_50_150_040_045_avg_dlogd, psd_dataframe_lower_50_150_040_045_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_lower_50_150_040_045, dlogd, False, last_col=False)

path_folder = '/home/Earth/cgonzal6/Documents/Cristina//M_HAMID/graphs/Dust_fluxes_01072021/'

plot_PSD_diffusive_flux_u_star_per_bin('F_diffusive, net diff flux>0, u*>0.2, Wind.dir. (200-300)º',
                                       F_diffusive_nb_200_300_020_025_avg_dlogd,
                                       F_diffusive_nb_200_300_025_030_avg_dlogd,
                                       F_diffusive_nb_200_300_030_035_avg_dlogd,
                                       F_diffusive_nb_200_300_035_040_avg_dlogd,
                                       F_diffusive_mass_200_300_020_025_avg_dlogd,
                                       F_diffusive_mass_200_300_025_030_avg_dlogd,
                                       F_diffusive_mass_200_300_030_035_avg_dlogd,
                                       F_diffusive_mass_200_300_035_040_avg_dlogd, diameters, 'log_mean', path_folder,
                                       'F_diff_per_int_wd200_300')
plot_PSD_diffusive_flux_u_star_per_bin('F_diffusive, net diff flux>0, u*>0.2, Wind.dir. (50-150)º',
                                       F_diffusive_nb_50_150_020_025_avg_dlogd, F_diffusive_nb_50_150_025_030_avg_dlogd,
                                       F_diffusive_nb_50_150_030_035_avg_dlogd, F_diffusive_nb_50_150_035_040_avg_dlogd,
                                       F_diffusive_mass_50_150_020_025_avg_dlogd,
                                       F_diffusive_mass_50_150_025_030_avg_dlogd,
                                       F_diffusive_mass_50_150_030_035_avg_dlogd,
                                       F_diffusive_mass_50_150_035_040_avg_dlogd, diameters, 'log_mean', path_folder,
                                       'F_diff_per_int_wd50_150')

plot_PSD_fidas_bins_ustar('Fidas_upper, net diff flux>0, u*>0.2, Wind.dir. (200-300)º',
                          psd_dataframe_upper_200_300_020_025_avg_dlogd, psd_dataframe_upper_200_300_025_030_avg_dlogd,
                          psd_dataframe_upper_200_300_030_035_avg_dlogd, psd_dataframe_upper_200_300_035_040_avg_dlogd,
                          psd_dataframe_upper_200_300_020_025_avg_dlogd_norm,
                          psd_dataframe_upper_200_300_025_030_avg_dlogd_norm,
                          psd_dataframe_upper_200_300_030_035_avg_dlogd_norm,
                          psd_dataframe_upper_200_300_035_040_avg_dlogd_norm,
                          psd_dataframe_upper_mass_200_300_020_025_avg_dlogd,
                          psd_dataframe_upper_mass_200_300_025_030_avg_dlogd,
                          psd_dataframe_upper_mass_200_300_030_035_avg_dlogd,
                          psd_dataframe_upper_mass_200_300_035_040_avg_dlogd,
                          psd_dataframe_upper_mass_200_300_020_025_avg_dlogd_norm,
                          psd_dataframe_upper_mass_200_300_025_030_avg_dlogd_norm,
                          psd_dataframe_upper_mass_200_300_030_035_avg_dlogd_norm,
                          psd_dataframe_upper_mass_200_300_035_040_avg_dlogd_norm, diameters, path_folder,
                          'Fidas_upp_per_int_wd200_300')
plot_PSD_fidas_bins_ustar('Fidas_lower, net diff flux>0, u*>0.2, Wind.dir. (200-300)º',
                          psd_dataframe_lower_200_300_020_025_avg_dlogd, psd_dataframe_lower_200_300_025_030_avg_dlogd,
                          psd_dataframe_lower_200_300_030_035_avg_dlogd, psd_dataframe_lower_200_300_035_040_avg_dlogd,
                          psd_dataframe_lower_200_300_020_025_avg_dlogd_norm,
                          psd_dataframe_lower_200_300_025_030_avg_dlogd_norm,
                          psd_dataframe_lower_200_300_030_035_avg_dlogd_norm,
                          psd_dataframe_lower_200_300_035_040_avg_dlogd_norm,
                          psd_dataframe_lower_mass_200_300_020_025_avg_dlogd,
                          psd_dataframe_lower_mass_200_300_025_030_avg_dlogd,
                          psd_dataframe_lower_mass_200_300_030_035_avg_dlogd,
                          psd_dataframe_lower_mass_200_300_035_040_avg_dlogd,
                          psd_dataframe_lower_mass_200_300_020_025_avg_dlogd_norm,
                          psd_dataframe_lower_mass_200_300_025_030_avg_dlogd_norm,
                          psd_dataframe_lower_mass_200_300_030_035_avg_dlogd_norm,
                          psd_dataframe_lower_mass_200_300_035_040_avg_dlogd_norm, diameters, path_folder,
                          'Fidas_low_per_int_wd200_300')

# plot_PSD_fidas_bins_ustar('Fidas_upper, net diff flux>0, u*>0.2, Wind.dir. (200-300)º',psd_dataframe_upper_200_300_020_025_avg_dlogd,psd_dataframe_upper_200_300_025_030_avg_dlogd,psd_dataframe_upper_200_300_030_035_avg_dlogd,psd_dataframe_upper_200_300_035_040_avg_dlogd,psd_dataframe_upper_200_300_040_045_avg_dlogd,psd_dataframe_upper_200_300_020_025_avg_dlogd_norm,psd_dataframe_upper_200_300_025_030_avg_dlogd_norm,psd_dataframe_upper_200_300_030_035_avg_dlogd_norm,psd_dataframe_upper_200_300_035_040_avg_dlogd_norm,psd_dataframe_upper_200_300_040_045_avg_dlogd_norm,psd_dataframe_upper_mass_200_300_020_025_avg_dlogd,psd_dataframe_upper_mass_200_300_025_030_avg_dlogd,psd_dataframe_upper_mass_200_300_030_035_avg_dlogd,psd_dataframe_upper_mass_200_300_035_040_avg_dlogd,psd_dataframe_upper_mass_200_300_040_045_avg_dlogd,psd_dataframe_upper_mass_200_300_020_025_avg_dlogd_norm,psd_dataframe_upper_mass_200_300_025_030_avg_dlogd_norm,psd_dataframe_upper_mass_200_300_030_035_avg_dlogd_norm,psd_dataframe_upper_mass_200_300_035_040_avg_dlogd_norm,psd_dataframe_upper_mass_200_300_040_045_avg_dlogd_norm,diameters,path_folder,'Fidas_upp_per_int_wd200_300')
plot_PSD_fidas_bins_ustar('Fidas_upper, net diff flux>0, u*>0.2, Wind.dir. (50-150)º',
                          psd_dataframe_upper_50_150_020_025_avg_dlogd, psd_dataframe_upper_50_150_025_030_avg_dlogd,
                          psd_dataframe_upper_50_150_030_035_avg_dlogd, psd_dataframe_upper_50_150_035_040_avg_dlogd,
                          psd_dataframe_upper_50_150_040_045_avg_dlogd,
                          psd_dataframe_upper_50_150_020_025_avg_dlogd_norm,
                          psd_dataframe_upper_50_150_025_030_avg_dlogd_norm,
                          psd_dataframe_upper_50_150_030_035_avg_dlogd_norm,
                          psd_dataframe_upper_50_150_035_040_avg_dlogd_norm,
                          psd_dataframe_upper_50_150_040_045_avg_dlogd_norm,
                          psd_dataframe_upper_mass_50_150_020_025_avg_dlogd,
                          psd_dataframe_upper_mass_50_150_025_030_avg_dlogd,
                          psd_dataframe_upper_mass_50_150_030_035_avg_dlogd,
                          psd_dataframe_upper_mass_50_150_035_040_avg_dlogd,
                          psd_dataframe_upper_mass_50_150_040_045_avg_dlogd,
                          psd_dataframe_upper_mass_50_150_020_025_avg_dlogd_norm,
                          psd_dataframe_upper_mass_50_150_025_030_avg_dlogd_norm,
                          psd_dataframe_upper_mass_50_150_030_035_avg_dlogd_norm,
                          psd_dataframe_upper_mass_50_150_035_040_avg_dlogd_norm,
                          psd_dataframe_upper_mass_50_150_040_045_avg_dlogd_norm, diameters, path_folder,
                          'Fidas_upp_per_int_wd50_150')
plot_PSD_fidas_bins_ustar('Fidas_lower, net diff flux>0, u*>0.2, Wind.dir. (50-150)º',
                          psd_dataframe_lower_50_150_020_025_avg_dlogd, psd_dataframe_lower_50_150_025_030_avg_dlogd,
                          psd_dataframe_lower_50_150_030_035_avg_dlogd, psd_dataframe_lower_50_150_035_040_avg_dlogd,
                          psd_dataframe_lower_50_150_040_045_avg_dlogd,
                          psd_dataframe_lower_50_150_020_025_avg_dlogd_norm,
                          psd_dataframe_lower_50_150_025_030_avg_dlogd_norm,
                          psd_dataframe_lower_50_150_030_035_avg_dlogd_norm,
                          psd_dataframe_lower_50_150_035_040_avg_dlogd_norm,
                          psd_dataframe_lower_50_150_040_045_avg_dlogd_norm,
                          psd_dataframe_lower_mass_50_150_020_025_avg_dlogd,
                          psd_dataframe_lower_mass_50_150_025_030_avg_dlogd,
                          psd_dataframe_lower_mass_50_150_030_035_avg_dlogd,
                          psd_dataframe_lower_mass_50_150_035_040_avg_dlogd,
                          psd_dataframe_lower_mass_50_150_040_045_avg_dlogd,
                          psd_dataframe_lower_mass_50_150_020_025_avg_dlogd_norm,
                          psd_dataframe_lower_mass_50_150_025_030_avg_dlogd_norm,
                          psd_dataframe_lower_mass_50_150_030_035_avg_dlogd_norm,
                          psd_dataframe_lower_mass_50_150_035_040_avg_dlogd_norm,
                          psd_dataframe_lower_mass_50_150_040_045_avg_dlogd_norm, diameters, path_folder,
                          'Fidas_low_per_int_wd50_150')

plot_PSD_diffusive_flux('F_diffusive, all u* and Wind.dir.', u_star_law.dropna(), F_diffusive_nb_avg_dlogd.dropna(),
                        F_diffusive_mass_avg_dlogd.dropna(), diameters, 'log_mean', path_folder, 'F_diff_PSD')

plot_PSD_diffusive_flux('F_diffusive, net diff flux >0, u*>0.2, Wind.dir. (200-300)º', u_star_200_300.dropna(),
                        F_diffusive_nb_200_300_avg_dlogd.dropna(), F_diffusive_mass_200_300_avg_dlogd.dropna(),
                        diameters, 'log_mean', path_folder, 'F_diff_PSD_wd200_300')
plot_PSD_diffusive_flux('F_diffusive, net diff flux >0, u*>0.2, Wind.dir. (50-150)º', u_star_50_150.dropna(),
                        F_diffusive_nb_50_150_avg_dlogd.dropna(), F_diffusive_mass_50_150_avg_dlogd.dropna(), diameters,
                        'log_mean', path_folder, 'F_diff_PSD_wd50_150')

psd_dataframe_upper_mass_avg_dlogd, psd_dataframe_upper_mass_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(psd_dataframe_upper_mass, dlogd,
                                                                                       True, last_col=False)
psd_dataframe_upper_avg_dlogd, psd_dataframe_upper_avg_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(psd_dataframe_upper, dlogd, True,
                                                                             last_col=False)

psd_dataframe_upper_mass_200_300_avg_dlogd_m, psd_dataframe_upper_mass_200_300_avg_dlogd_norm_m,estandar_error_dlogd,estandar_error_dlogd_norm = PSD_mean(
    psd_dataframe_upper_mass_200_300, dlogd, False, last_col=False)
psd_dataframe_upper_200_300_avg_dlogd_m, psd_dataframe_upper_200_300_avg_dlogd_norm_m = PSD_mean(
    psd_dataframe_upper_200_300, dlogd, False, last_col=False)
psd_dataframe_upper_mass_50_150_avg_dlogd_m, psd_dataframe_upper_mass_50_150_avg_dlogd_norm_m = PSD_mean(
    psd_dataframe_upper_mass_50_150, dlogd, False, last_col=False)
psd_dataframe_upper_50_150_avg_dlogd_m, psd_dataframe_upper_50_150_avg_dlogd_norm_m = PSD_mean(
    psd_dataframe_upper_50_150, dlogd, False, last_col=False)

psd_dataframe_lower_mass_avg_dlogd, psd_dataframe_lower_mass_avg_dlogd_norm = PSD_mean(psd_dataframe_lower_mass, dlogd,
                                                                                       True, last_col=False)
psd_dataframe_lower_avg_dlogd, psd_dataframe_lower_avg_dlogd_norm = PSD_mean(psd_dataframe_lower, dlogd, True,
                                                                             last_col=False)
# u_star_law.iloc[np.where(np.isnan(psd_dataframe_lower.iloc[:,0]))] = np.nan


psd_dataframe_lower_mass_200_300_avg_dlogd_m, psd_dataframe_lower_mass_200_300_avg_dlogd_norm_m = PSD_mean(
    psd_dataframe_lower_mass_200_300, dlogd, False, last_col=False)
psd_dataframe_lower_200_300_avg_dlogd_m, psd_dataframe_lower_200_300_avg_dlogd_norm_m = PSD_mean(
    psd_dataframe_lower_200_300, dlogd, False, last_col=False)
psd_dataframe_lower_mass_50_150_avg_dlogd_m, psd_dataframe_lower_mass_50_150_avg_dlogd_norm_m = PSD_mean(
    psd_dataframe_lower_mass_50_150, dlogd, False, last_col=False)
psd_dataframe_lower_50_150_avg_dlogd_m, psd_dataframe_lower_50_150_avg_dlogd_norm_m = PSD_mean(
    psd_dataframe_lower_50_150, dlogd, False, last_col=False)

F_diffusive_mass_avg_dlogd, F_diffusive_mass_avg_dlogd_norm = PSD_mean(F_diffusive_mass, dlogd, True, last_col=True)
F_diffusive_nb_avg_dlogd, F_diffusive_nb_avg_dlogd_norm = PSD_mean(F_diffusive_nb, dlogd, True, last_col=True)

###PLOTS OF PSD
path_folder = '/home/Earth/cgonzal6/Documents/Cristina//M_HAMID/graphs/Dust_fluxes_01072021/'
plot_PSD_together_specific_timesteps('Fidas_upper, u*>0.2, Wind.dir. (200-300)º', u_star_200_300,
                                     psd_dataframe_upper_200_300_avg_dlogd, psd_dataframe_upper_200_300_avg_dlogd_norm,
                                     psd_dataframe_upper_mass_200_300_avg_dlogd,
                                     psd_dataframe_upper_mass_200_300_avg_dlogd_norm, diameters, 'log_mean',
                                     path_folder, 'Upper_fidas_wd_200_300')
plot_PSD_together_specific_timesteps('Fidas_upper, u*>0.2, Wind.dir. (50-150)º', u_star_50_150,
                                     psd_dataframe_upper_50_150_avg_dlogd, psd_dataframe_upper_50_150_avg_dlogd_norm,
                                     psd_dataframe_upper_mass_50_150_avg_dlogd,
                                     psd_dataframe_upper_mass_50_150_avg_dlogd_norm, diameters, 'log_mean', path_folder,
                                     'Upper_fidas_wd_50_150')

plot_PSD_together_specific_timesteps('Fidas_lower, u*>0.2, Wind.dir. (200-300)º', u_star_200_300,
                                     psd_dataframe_lower_200_300_avg_dlogd, psd_dataframe_lower_200_300_avg_dlogd_norm,
                                     psd_dataframe_lower_mass_200_300_avg_dlogd,
                                     psd_dataframe_lower_mass_200_300_avg_dlogd_norm, diameters, 'log_mean',
                                     path_folder, 'Lower_fidas_wd_200_300')
plot_PSD_together_specific_timesteps('Fidas_lower, u*>0.2, Wind.dir. (50-150)º', u_star_50_150,
                                     psd_dataframe_lower_50_150_avg_dlogd, psd_dataframe_lower_50_150_avg_dlogd_norm,
                                     psd_dataframe_lower_mass_50_150_avg_dlogd,
                                     psd_dataframe_lower_mass_50_150_avg_dlogd_norm, diameters, 'log_mean', path_folder,
                                     'Lower_fidas_wd_50_150')

plot_PSD_together_specific_timesteps('Fidas_upper, u*>0.2, All Wind.dir.', u_star_law.dropna(),
                                     psd_dataframe_upper_avg_dlogd.dropna(),
                                     psd_dataframe_upper_avg_dlogd_norm.dropna(),
                                     psd_dataframe_upper_mass_avg_dlogd.dropna(),
                                     psd_dataframe_upper_mass_avg_dlogd_norm.dropna(), diameters, 'log_mean',
                                     path_folder, 'Upper_fidas_all_wd')
plot_PSD_together_specific_timesteps('Fidas_lower, u*>0.2, All Wind.dir.', u_star_law.dropna(),
                                     psd_dataframe_lower_avg_dlogd.dropna(),
                                     psd_dataframe_lower_avg_dlogd_norm.dropna(),
                                     psd_dataframe_lower_mass_avg_dlogd.dropna(),
                                     psd_dataframe_lower_mass_avg_dlogd_norm.dropna(), diameters, 'log_mean',
                                     path_folder, 'Lower_fidas_all_wd')

plot_PSD_together_specific_mean_timesteps('Fidas_upper, u*>0.2', psd_dataframe_upper_200_300_avg_dlogd_m,
                                          psd_dataframe_upper_200_300_avg_dlogd_norm_m,
                                          psd_dataframe_upper_mass_200_300_avg_dlogd_m,
                                          psd_dataframe_upper_mass_200_300_avg_dlogd_norm_m,
                                          psd_dataframe_upper_50_150_avg_dlogd_m,
                                          psd_dataframe_upper_50_150_avg_dlogd_norm_m,
                                          psd_dataframe_upper_mass_50_150_avg_dlogd_m,
                                          psd_dataframe_upper_mass_50_150_avg_dlogd_norm_m, diameters, 'log_mean',
                                          path_folder, 'Upper_fidas_wd_200_300_mean')

plot_PSD_diffusive_flux('F_diffusive', u_star_law.dropna(), F_diffusive_nb_avg_dlogd.dropna(),
                        F_diffusive_mass_avg_dlogd.dropna(), diameters, 'log_mean', path_folder, 'F_diff_PSD')

# We calculate the total number particle concentrations
psd_dataframe_lower['Cn_0.2_1'] = psd_dataframe_lower.iloc[:, 0:22].sum(axis=1)
psd_dataframe_lower_mass['Cn_mass_0.2_1'] = psd_dataframe_lower_mass.iloc[:, 0:22].sum(axis=1)
psd_dataframe_upper['Cn_0.2_1'] = psd_dataframe_upper.iloc[:, 0:22].sum(axis=1)
psd_dataframe_upper_mass['Cn_mass_0.2_1'] = psd_dataframe_upper_mass.iloc[:, 0:22].sum(axis=1)

psd_dataframe_lower['Cn_0.2_2.5'] = psd_dataframe_lower.iloc[:, 0:35].sum(axis=1)
psd_dataframe_lower_mass['Cn_mass_0.2_2.5'] = psd_dataframe_lower_mass.iloc[:, 0:35].sum(axis=1)
psd_dataframe_upper['Cn_0.2_2.5'] = psd_dataframe_upper.iloc[:, 0:35].sum(axis=1)
psd_dataframe_upper_mass['Cn_mass_0.2_2.5'] = psd_dataframe_upper_mass.iloc[:, 0:35].sum(axis=1)

psd_dataframe_lower['Cn_0.2_10'] = psd_dataframe_lower.iloc[:, 0:54].sum(axis=1)
psd_dataframe_lower_mass['Cn_mass_0.2_10'] = psd_dataframe_lower_mass.iloc[:, 0:54].sum(axis=1)
psd_dataframe_upper['Cn_0.2_10'] = psd_dataframe_upper.iloc[:, 0:54].sum(axis=1)
psd_dataframe_upper_mass['Cn_mass_0.2_10'] = psd_dataframe_upper_mass.iloc[:, 0:54].sum(axis=1)

psd_dataframe_lower['Ratio_2.5_1'] = psd_dataframe_lower['Cn_0.2_2.5'] / psd_dataframe_lower['Cn_0.2_1']
psd_dataframe_lower_mass['Ratio_2.5_1'] = psd_dataframe_lower_mass['Cn_mass_0.2_2.5'] / psd_dataframe_lower_mass[
    'Cn_mass_0.2_1']
psd_dataframe_upper['Ratio_2.5_1'] = psd_dataframe_upper['Cn_0.2_2.5'] / psd_dataframe_upper['Cn_0.2_1']
psd_dataframe_upper_mass['Ratio_2.5_1'] = psd_dataframe_upper_mass['Cn_mass_0.2_2.5'] / psd_dataframe_upper_mass[
    'Cn_mass_0.2_1']

psd_dataframe_lower['Ratio_10_2.5'] = psd_dataframe_lower['Cn_0.2_10'] / psd_dataframe_lower['Cn_0.2_2.5']
psd_dataframe_lower_mass['Ratio_10_2.5'] = psd_dataframe_lower_mass['Cn_mass_0.2_10'] / psd_dataframe_lower_mass[
    'Cn_mass_0.2_2.5']
psd_dataframe_upper['Ratio_10_2.5'] = psd_dataframe_upper['Cn_0.2_10'] / psd_dataframe_upper['Cn_0.2_2.5']
psd_dataframe_upper_mass['Ratio_10_2.5'] = psd_dataframe_upper_mass['Cn_mass_0.2_10'] / psd_dataframe_upper_mass[
    'Cn_mass_0.2_2.5']

psd_dataframe_lower['Ratio_tot_10'] = psd_dataframe_lower['Cn'] / psd_dataframe_lower['Cn_0.2_10']
psd_dataframe_lower_mass['Ratio_tot_10'] = psd_dataframe_lower_mass['Cn_mass'] / psd_dataframe_lower_mass[
    'Cn_mass_0.2_10']
psd_dataframe_upper['Ratio_tot_10'] = psd_dataframe_upper['Cn'] / psd_dataframe_upper['Cn_0.2_10']
psd_dataframe_upper_mass['Ratio_tot_10'] = psd_dataframe_upper_mass['Cn_mass'] / psd_dataframe_upper_mass[
    'Cn_mass_0.2_10']


def PM_ratios_F_diff_u_star_above02():
    fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, sharex=True, gridspec_kw={'hspace': 0.09})

    # Subplot PM2.5/PM1 fidas upper
    sc = ax1.scatter(sdir_avg15min.index, sdir_avg15min.sdir02, c=psd_dataframe_upper_mass['Ratio_2.5_1'], cmap='jet',
                     marker='.', s=25, label='Fidas_upper')
    cbar = plt.colorbar(sc, ax=ax1)
    cbar.set_label('PM2.5/PM1', fontsize=15, labelpad=-50, rotation=270)
    # ax1.set_ylabel('Wind direction (º)', fontsize=14)
    ax1.legend(framealpha=0.8, frameon=False, fontsize=12, markerscale=0, loc='best')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    ax1.set_xlim(psd_dataframe_upper_mass.index[0],
                 psd_dataframe_upper_mass.index[len(psd_dataframe_upper_mass.index) - 1])
    dateFmt = md.DateFormatter('%d%b')
    xlocator = md.DayLocator(interval=1)
    hours = md.DayLocator(interval=2)  # mark every day at 00min
    ax1.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    # Subplot PM2.5/PM1 fidas lower
    sc = ax2.scatter(sdir_avg15min.index, sdir_avg15min.sdir02, c=psd_dataframe_lower_mass['Ratio_2.5_1'], cmap='jet',
                     marker='.', s=25, label='Fidas_lower')
    cbar = plt.colorbar(sc, ax=ax2)
    cbar.set_label('PM2.5/PM1', fontsize=15, labelpad=-50, rotation=270)
    # ax2.set_ylabel('Wind direction (º)', fontsize=14)
    ax2.legend(framealpha=0.8, frameon=False, fontsize=12, markerscale=0, loc='best')
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    ax2.set_xlim(psd_dataframe_upper_mass.index[0],
                 psd_dataframe_upper_mass.index[len(psd_dataframe_upper_mass.index) - 1])
    dateFmt = md.DateFormatter('%d%b')
    xlocator = md.DayLocator(interval=1)
    hours = md.DayLocator(interval=2)  # mark every day at 00min
    ax2.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax2.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax2.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    # Subplot PM10/PM2.5 fidas upper
    sc = ax3.scatter(sdir_avg15min.index, sdir_avg15min.sdir02, c=psd_dataframe_upper_mass['Ratio_10_2.5'], cmap='jet',
                     marker='.', s=25, label='Fidas_upper')
    cbar = plt.colorbar(sc, ax=ax3)
    cbar.set_label('PM10/PM2.5', fontsize=15, labelpad=-50, rotation=270)
    # ax3.set_ylabel('Wind direction (º)', fontsize=14)
    ax3.legend(framealpha=0.8, frameon=False, fontsize=12, markerscale=0, loc='best')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    ax3.set_xlim(psd_dataframe_upper_mass.index[0],
                 psd_dataframe_upper_mass.index[len(psd_dataframe_upper_mass.index) - 1])
    dateFmt = md.DateFormatter('%d%b')
    xlocator = md.DayLocator(interval=1)
    hours = md.DayLocator(interval=2)  # mark every day at 00min
    ax3.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    # Subplot PM10/PM2.5 fidas lower
    sc = ax4.scatter(sdir_avg15min.index, sdir_avg15min.sdir02, c=psd_dataframe_lower_mass['Ratio_10_2.5'], cmap='jet',
                     marker='.', s=25, label='Fidas_lower')
    cbar = plt.colorbar(sc, ax=ax4)
    cbar.set_label('PM10/PM2.5', fontsize=15, labelpad=-50, rotation=270)
    # ax4.set_ylabel('Wind direction (º)', fontsize=14)
    ax4.legend(framealpha=0.8, frameon=False, fontsize=12, markerscale=0, loc='best')
    ax4.yaxis.set_minor_locator(AutoMinorLocator())
    ax4.grid(b=True, which='major', color='k', linestyle='-')
    ax4.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.xticks(rotation=30)
    ax4.set_xlim(psd_dataframe_upper_mass.index[0],
                 psd_dataframe_upper_mass.index[len(psd_dataframe_upper_mass.index) - 1])
    dateFmt = md.DateFormatter('%d%b')
    xlocator = md.DayLocator(interval=1)
    hours = md.DayLocator(interval=2)  # mark every day at 00min
    ax4.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax4.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax4.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    fig.set_size_inches(20, 10)
    fig.text(0.08, 0.5, ' Wind direction (º)', fontsize=18, va='center', rotation='vertical')


plt.figure()
sc = plt.scatter(sdir_avg15min.index, sdir_avg15min.sdir02, c=wspd_avg15min.wspd02, cmap='jet', marker='.', s=12)
cbar = plt.colorbar(sc)
cbar.set_label('Wind speed (m/s)', fontsize=25, labelpad=-50, rotation=270)
dateFmt = md.DateFormatter('%d%b')
xlocator = md.DayLocator(interval=1)
hours = md.DayLocator(interval=2)  # mark every day at 00min
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.gca().set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index) - 1])
plt.xticks(rotation=30)
plt.gca().xaxis.set_major_formatter(dateFmt)
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
plt.ylabel('Wind direction (º)', fontsize=25)
plt.rc('ytick', labelsize=12)
plt.rc('xtick', labelsize=12)
plt.yticks(fontsize=16)
plt.xticks(fontsize=16)

fig2 = plt.figure()
plt.grid()
plt.ylabel('Wind direction (º)', fontsize=20)
plt.xlabel('u* (m/s)', fontsize=20)
sc = plt.scatter(u_star_law.u_star_law, sdir_avg15min.sdir02, c=psd_dataframe_lower_mass['Ratio_1_2.5'], cmap='jet',
                 marker='.', s=60)
cbar = plt.colorbar(sc)
# sc.set_clim(vmin=7.5, vmax=21) #Ratio_1_2.5
sc.set_clim(vmin=6, vmax=18)  # Ratio_10 2.5
cbar.set_label('Ratio PM2.5/PM1', fontsize=20, labelpad=-70, rotation=270)
plt.title('Fidas_lower', fontsize=20)
fig2.set_size_inches(10, 8)

fig2 = plt.figure()
plt.grid()
plt.ylabel('F_diffusive (µg/(m²s))', fontsize=20)
plt.xlabel('u* (m/s)', fontsize=20)
sc = plt.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=smch1_avg15min.smch1, cmap='jet', marker='.', s=60)
cbar = plt.colorbar(sc)
# sc.set_clim(vmin=7.5, vmax=21) #Ratio_1_2.5
# sc.set_clim(vmin=6, vmax=18) #Ratio_10 2.5
cbar.set_label('VWC1(%)', fontsize=20, labelpad=-70, rotation=270)
# plt.title('Fidas_lower',fontsize=20)
fig2.set_size_inches(10, 8)


def plot_windrose(dataframe_wspd, dataframe_sdir, wspd_var, sdir_var, lab_height):
    new_labels = ["E", "N-E", "N", "N-W", "W", "S-W", "S", "S-E"]
    ax = WindroseAxes.from_ax(theta_labels=new_labels)
    ax.bar(np.array(dataframe_sdir[sdir_var]), np.array(dataframe_wspd[wspd_var]), bins=np.arange(0, 12, 1),
           normed=True, opening=0.8, edgecolor='white')
    # bins=np.arange(0, 12, 1)
    # np.arange(0, 1900,250)
    ax.set_legend(title='Wind speed (m/s)', loc='upper left')
    plt.setp(ax.get_legend().get_texts(), fontsize='20')  # for legend text
    plt.setp(ax.get_legend().get_title(), fontsize='20')  # for legend text
    ax.set_title(lab_height, fontsize=20)
    plt.rc('ytick', labelsize=28)
    plt.rc('xtick', labelsize=28)


plot_windrose(wspd_avg15min, sdir_avg15min, 'wspd02', 'sdir02', '2m')
plot_windrose(F_diffusive_mass, sdir_avg15min, 'Cn_mass', 'sdir02', '2m')

# Now we focus on the PSD
# We calculate dlogd
dlogd = [(math.log(diameters.diam_max.iloc[idx] * pow(10, -6)) - math.log(diameters.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters))]


# For analysing the PSD we skip the negative values in each bin

# We count for the amount of positive values in each column
def nb_pos_val(F_diffusive_nb, last_col):
    nb_positive_val = []
    if last_col == True:
        F_diffusive_nb = F_diffusive_nb.iloc[:, 0:(F_diffusive_nb.shape[1] - 1)]

    for i in F_diffusive_nb.columns:
        nb_positive_val.append((F_diffusive_nb.iloc[:, i] > 0).sum())
    return nb_positive_val


F_diffusive_nb_pos_val = nb_pos_val(F_diffusive_nb, last_col=True)
F_diffusive_mass_pos_val = nb_pos_val(F_diffusive_mass, last_col=True)
F_diffusive_nb_without_heavy_correction_pos_val = nb_pos_val(F_diffusive_nb_without_heavy_correction, last_col=True)
F_diffusive_mass_without_heavy_correction_pos_val = nb_pos_val(F_diffusive_mass_without_heavy_correction, last_col=True)
F_c_nb_pos_val = nb_pos_val(F_c_nb, last_col=True)
F_c_mass_pos_val = nb_pos_val(F_c_mass, last_col=True)
dust_flux_nb_pos_val = nb_pos_val(dust_flux_nb, last_col=True)
dust_flux_mass_pos_val = nb_pos_val(dust_flux_mass, last_col=True)

Total_positive = pd.DataFrame(
    {'F_diff_nb': F_diffusive_nb_pos_val, 'F_diff_mass': F_diffusive_mass_pos_val, 'F_c_nb': F_c_nb_pos_val,
     'F_c_mass': F_c_mass_pos_val, 'dust_flux_nb': dust_flux_nb_pos_val, 'dust_flux_mass': dust_flux_mass_pos_val})

F_diffusive_nb[F_diffusive_nb < 0] = np.nan
F_diffusive_mass[F_diffusive_mass < 0] = np.nan
F_diffusive_nb_without_heavy_correction[F_diffusive_nb_without_heavy_correction < 0] = np.nan
F_diffusive_mass_without_heavy_correction[F_diffusive_mass_without_heavy_correction < 0] = np.nan
F_c_nb[F_c_nb < 0] = np.nan
F_c_mass[F_c_mass < 0] = np.nan
dust_flux_nb[dust_flux_nb < 0] = np.nan
dust_flux_mass[dust_flux_mass < 0] = np.nan

# In order to represent the deposition we represent in terms of absolute terms
# That's why we multiply by -1 because all the values are negative
deposition_flux_nb = deposition_flux_nb * (-1)
deposition_flux_mass = deposition_flux_mass * (-1)
# We skip the values in which F_diffusive was negative
deposition_flux_nb.iloc[np.where(np.isnan(dust_flux_mass.Cn_mass))] = np.nan
deposition_flux_mass.iloc[np.where(np.isnan(dust_flux_mass.Cn_mass))] = np.nan

# Surface
surf_deposition_flux_nb_upper_inst = surf_deposition_flux_nb_upper_inst * (-1)
surf_deposition_flux_mass_upper_inst = surf_deposition_flux_mass_upper_inst * (-1)
# We skip the values in which F_diffusive was negative
surf_deposition_flux_nb_upper_inst.iloc[np.where(np.isnan(dust_flux_mass.Cn_mass))] = np.nan
surf_deposition_flux_mass_upper_inst.iloc[np.where(np.isnan(dust_flux_mass.Cn_mass))] = np.nan

# We calculate the mean of all PSD when there is emission. We do it per bin (mean of all timesteps in each bin)
# Diffusive flux with correction for heavy particles
F_diffusive_nb_avg_dlogd, F_diffusive_nb_avg_dlogd_norm = PSD_mean(F_diffusive_nb, dlogd, specific_timestep=False,
                                                                   last_col=True)
F_diffusive_mass_avg_dlogd, F_diffusive_mass_avg_dlogd_norm = PSD_mean(F_diffusive_mass, dlogd, specific_timestep=False,
                                                                       last_col=True)
# Diffusive flux without correction for heavy particles
F_diffusive_nb_without_heavy_correction_avg_dlogd, F_diffusive_nb_without_heavy_correction_avg_dlogd_norm = PSD_mean(
    F_diffusive_nb_without_heavy_correction, dlogd, specific_timestep=False, last_col=True)
F_diffusive_mass_without_heavy_correction_avg_dlogd, F_diffusive_mass_without_heavy_correction_avg_dlogd_norm = PSD_mean(
    F_diffusive_mass_without_heavy_correction, dlogd, specific_timestep=False, last_col=True)
# F_c flux
F_c_nb_avg_dlogd, F_c_nb_avg_dlogd_norm = PSD_mean(F_c_nb, dlogd, specific_timestep=False, last_col=True)
F_c_mass_avg_dlogd, F_c_mass_avg_dlogd_norm = PSD_mean(F_c_mass, dlogd, specific_timestep=False, last_col=True)
# Deposition flux at intermediate level between two fidas
deposition_flux_nb_avg_dlogd, deposition_flux_nb_avg_dlogd_norm = PSD_mean(deposition_flux_nb, dlogd,
                                                                           specific_timestep=False, last_col=True)
deposition_flux_mass_avg_dlogd, deposition_flux_mass_avg_dlogd_norm = PSD_mean(deposition_flux_mass, dlogd,
                                                                               specific_timestep=False, last_col=True)
# Deposition flux at surface
surf_deposition_flux_nb_upper_inst_avg_dlogd, surf_deposition_flux_nb_upper_inst_avg_dlogd_norm = PSD_mean(
    surf_deposition_flux_nb_upper_inst, dlogd, specific_timestep=False, last_col=True)
surf_deposition_flux_mass_upper_inst_avg_dlogd, surf_deposition_flux_mass_upper_inst_avg_dlogd_norm = PSD_mean(
    surf_deposition_flux_mass_upper_inst, dlogd, specific_timestep=False, last_col=True)
# surf dust flux
dust_flux_nb_avg_dlogd, dust_flux_nb_avg_dlogd_norm = PSD_mean(dust_flux_nb, dlogd, specific_timestep=False,
                                                               last_col=True)
dust_flux_mass_avg_dlogd, dust_flux_mass_avg_dlogd_norm = PSD_mean(dust_flux_mass, dlogd, specific_timestep=False,
                                                                   last_col=True)

# We calculate the median of all PSD when there is emission. We do it per bin (median of all timesteps in each bin)
# Diffusive flux with correction for heavy particles
F_diffusive_nb_median_dlogd, F_diffusive_nb_median_dlogd_norm = PSD_median(F_diffusive_nb, dlogd, last_col=True)
F_diffusive_mass_median_dlogd, F_diffusive_mass_median_dlogd_norm = PSD_median(F_diffusive_mass, dlogd, last_col=True)
# Diffusive flux without correction for heavy particles
F_diffusive_nb_without_heavy_correction_median_dlogd, F_diffusive_nb_without_heavy_correction_median_dlogd_norm = PSD_median(
    F_diffusive_nb_without_heavy_correction, dlogd, last_col=True)
F_diffusive_mass_without_heavy_correction_median_dlogd, F_diffusive_mass_without_heavy_correction_median_dlogd_norm = PSD_median(
    F_diffusive_mass_without_heavy_correction, dlogd, last_col=True)
# F_c flux
F_c_nb_median_dlogd, F_c_nb_median_dlogd_norm = PSD_median(F_c_nb, dlogd, last_col=True)
F_c_mass_median_dlogd, F_c_mass_median_dlogd_norm = PSD_median(F_c_mass, dlogd, last_col=True)
# Deposition flux at intermediate level between two fidas
deposition_flux_nb_median_dlogd, deposition_flux_nb_median_dlogd_norm = PSD_median(deposition_flux_nb, dlogd,
                                                                                   last_col=True)
deposition_flux_mass_median_dlogd, deposition_flux_mass_median_dlogd_norm = PSD_median(deposition_flux_mass, dlogd,
                                                                                       last_col=True)
# Deposition flux at surface
surf_deposition_flux_nb_upper_inst_median_dlogd, surf_deposition_flux_nb_upper_inst_median_dlogd_norm = PSD_median(
    surf_deposition_flux_nb_upper_inst, dlogd, last_col=True)
surf_deposition_flux_mass_upper_inst_median_dlogd, surf_deposition_flux_mass_upper_inst_median_dlogd_norm = PSD_median(
    surf_deposition_flux_mass_upper_inst, dlogd, last_col=True)
# surf dust flux
dust_flux_nb_median_dlogd, dust_flux_nb_median_dlogd_norm = PSD_median(dust_flux_nb, dlogd, last_col=True)
dust_flux_mass_median_dlogd, dust_flux_mass_median_dlogd_norm = PSD_median(dust_flux_mass, dlogd, last_col=True)

# We calculate the percentile 10 of all PSD when there is emission. We do it per bin (median of all timesteps in each bin)
# Diffusive flux with correction for heavy particles
F_diffusive_nb_p10_dlogd, F_diffusive_nb_p10_dlogd_norm = PSD_P10(F_diffusive_nb, dlogd, last_col=True)
F_diffusive_mass_p10_dlogd, F_diffusive_mass_p10_dlogd_norm = PSD_P10(F_diffusive_mass, dlogd, last_col=True)
# Diffusive flux without correction for heavy particles
F_diffusive_nb_without_heavy_correction_p10_dlogd, F_diffusive_nb_without_heavy_correction_p10_dlogd_norm = PSD_P10(
    F_diffusive_nb_without_heavy_correction, dlogd, last_col=True)
F_diffusive_mass_without_heavy_correction_p10_dlogd, F_diffusive_mass_without_heavy_correction_p10_dlogd_norm = PSD_P10(
    F_diffusive_mass_without_heavy_correction, dlogd, last_col=True)
# F_c flux
F_c_nb_p10_dlogd, F_c_nb_p10_dlogd_norm = PSD_P10(F_c_nb, dlogd, last_col=True)
F_c_mass_p10_dlogd, F_c_mass_p10_dlogd_norm = PSD_P10(F_c_mass, dlogd, last_col=True)
# Deposition flux at intermediate level between two fidas
deposition_flux_nb_p10_dlogd, deposition_flux_nb_p10_dlogd_norm = PSD_P10(deposition_flux_nb, dlogd, last_col=True)
deposition_flux_mass_p10_dlogd, deposition_flux_mass_p10_dlogd_norm = PSD_P10(deposition_flux_mass, dlogd,
                                                                              last_col=True)
# Deposition flux at surface
surf_deposition_flux_nb_upper_inst_p10_dlogd, surf_deposition_flux_nb_upper_inst_p10_dlogd_norm = PSD_P10(
    surf_deposition_flux_nb_upper_inst, dlogd, last_col=True)
surf_deposition_flux_mass_upper_inst_p10_dlogd, surf_deposition_flux_mass_upper_inst_p10_dlogd_norm = PSD_P10(
    surf_deposition_flux_mass_upper_inst, dlogd, last_col=True)
# surf dust flux
dust_flux_nb_p10_dlogd, dust_flux_nb_p10_dlogd_norm = PSD_P10(dust_flux_nb, dlogd, last_col=True)
dust_flux_mass_p10_dlogd, dust_flux_mass_p10_dlogd_norm = PSD_P10(dust_flux_mass, dlogd, last_col=True)

# We calculate the percentile 90 of all PSD when there is emission. We do it per bin (median of all timesteps in each bin)
# Diffusive flux with correction for heavy particles
F_diffusive_nb_p90_dlogd, F_diffusive_nb_p90_dlogd_norm = PSD_P90(F_diffusive_nb, dlogd, last_col=True)
F_diffusive_mass_p90_dlogd, F_diffusive_mass_p90_dlogd_norm = PSD_P90(F_diffusive_mass, dlogd, last_col=True)
# Diffusive flux without correction for heavy particles
F_diffusive_nb_without_heavy_correction_p90_dlogd, F_diffusive_nb_without_heavy_correction_p90_dlogd_norm = PSD_P90(
    F_diffusive_nb_without_heavy_correction, dlogd, last_col=True)
F_diffusive_mass_without_heavy_correction_p90_dlogd, F_diffusive_mass_without_heavy_correction_p90_dlogd_norm = PSD_P90(
    F_diffusive_mass_without_heavy_correction, dlogd, last_col=True)
# F_c flux
F_c_nb_p90_dlogd, F_c_nb_p90_dlogd_norm = PSD_P90(F_c_nb, dlogd, last_col=True)
F_c_mass_p90_dlogd, F_c_mass_p90_dlogd_norm = PSD_P90(F_c_mass, dlogd, last_col=True)
# Deposition flux at intermediate level between two fidas
deposition_flux_nb_p90_dlogd, deposition_flux_nb_p90_dlogd_norm = PSD_P90(deposition_flux_nb, dlogd, last_col=True)
deposition_flux_mass_p90_dlogd, deposition_flux_mass_p90_dlogd_norm = PSD_P90(deposition_flux_mass, dlogd,
                                                                              last_col=True)
# Deposition flux at surface
surf_deposition_flux_nb_upper_inst_p90_dlogd, surf_deposition_flux_nb_upper_inst_p90_dlogd_norm = PSD_P90(
    surf_deposition_flux_nb_upper_inst, dlogd, last_col=True)
surf_deposition_flux_mass_upper_inst_p90_dlogd, surf_deposition_flux_mass_upper_inst_p90_dlogd_norm = PSD_P90(
    surf_deposition_flux_mass_upper_inst, dlogd, last_col=True)
# surf dust flux
dust_flux_nb_p90_dlogd, dust_flux_nb_p90_dlogd_norm = PSD_P90(dust_flux_nb, dlogd, last_col=True)
dust_flux_mass_p90_dlogd, dust_flux_mass_p90_dlogd_norm = PSD_P90(dust_flux_mass, dlogd, last_col=True)

###PLOTS OF PSD
path_folder = '/home/Earth/cgonzal6/Documents/Cristina//M_HAMID/graphs/Dust_fluxes_01072021/'
# We plot the PSD
plot_PSD_together_dust_fluxes('F_diffusive_law', F_diffusive_nb_avg_dlogd, F_diffusive_nb_median_dlogd,
                              F_diffusive_nb_p10_dlogd, F_diffusive_nb_p90_dlogd, F_diffusive_nb_avg_dlogd_norm,
                              F_diffusive_nb_median_dlogd_norm, F_diffusive_nb_p10_dlogd_norm,
                              F_diffusive_nb_p90_dlogd_norm, F_diffusive_mass_avg_dlogd, F_diffusive_mass_median_dlogd,
                              F_diffusive_mass_p10_dlogd, F_diffusive_mass_p90_dlogd, F_diffusive_mass_avg_dlogd_norm,
                              F_diffusive_mass_median_dlogd_norm, F_diffusive_mass_p10_dlogd_norm,
                              F_diffusive_mass_p90_dlogd_norm, diameters, path_folder, 'PSD_F_diff_law')
plot_PSD_together_dust_fluxes('F_c_law', F_c_nb_avg_dlogd, F_c_nb_median_dlogd, F_c_nb_p10_dlogd, F_c_nb_p90_dlogd,
                              F_c_nb_avg_dlogd_norm, F_c_nb_median_dlogd_norm, F_c_nb_p10_dlogd_norm,
                              F_c_nb_p90_dlogd_norm, F_c_mass_avg_dlogd, F_c_mass_median_dlogd, F_c_mass_p10_dlogd,
                              F_c_mass_p90_dlogd, F_c_mass_avg_dlogd_norm, F_c_mass_median_dlogd_norm,
                              F_c_mass_p10_dlogd_norm, F_c_mass_p90_dlogd_norm, diameters, path_folder, 'PSD_F_c_law')
plot_PSD_together_dust_fluxes('Deposition_flux_law', deposition_flux_nb_avg_dlogd, deposition_flux_nb_median_dlogd,
                              deposition_flux_nb_p10_dlogd, deposition_flux_nb_p90_dlogd,
                              deposition_flux_nb_avg_dlogd_norm, deposition_flux_nb_median_dlogd_norm,
                              deposition_flux_nb_p10_dlogd_norm, deposition_flux_nb_p90_dlogd_norm,
                              deposition_flux_mass_avg_dlogd, deposition_flux_mass_median_dlogd,
                              deposition_flux_mass_p10_dlogd, deposition_flux_mass_p90_dlogd,
                              deposition_flux_mass_avg_dlogd_norm, deposition_flux_mass_median_dlogd_norm,
                              deposition_flux_mass_p10_dlogd_norm, deposition_flux_mass_p90_dlogd_norm, diameters,
                              path_folder, 'PSD_deposition_flux_law')
plot_PSD_together_dust_fluxes('Surf_Deposition_flux_law', surf_deposition_flux_nb_upper_inst_avg_dlogd,
                              surf_deposition_flux_nb_upper_inst_median_dlogd,
                              surf_deposition_flux_nb_upper_inst_p10_dlogd,
                              surf_deposition_flux_nb_upper_inst_p90_dlogd,
                              surf_deposition_flux_nb_upper_inst_avg_dlogd_norm,
                              surf_deposition_flux_nb_upper_inst_median_dlogd_norm,
                              surf_deposition_flux_nb_upper_inst_p10_dlogd_norm,
                              surf_deposition_flux_nb_upper_inst_p90_dlogd_norm,
                              surf_deposition_flux_mass_upper_inst_avg_dlogd,
                              surf_deposition_flux_mass_upper_inst_median_dlogd,
                              surf_deposition_flux_mass_upper_inst_p10_dlogd,
                              surf_deposition_flux_mass_upper_inst_p90_dlogd,
                              surf_deposition_flux_mass_upper_inst_avg_dlogd_norm,
                              surf_deposition_flux_mass_upper_inst_median_dlogd_norm,
                              surf_deposition_flux_mass_upper_inst_p10_dlogd_norm,
                              surf_deposition_flux_mass_upper_inst_p90_dlogd_norm, diameters, path_folder,
                              'PSD_surf_deposition_flux_law')
plot_PSD_together_dust_fluxes('Dust_flux_law', dust_flux_nb_avg_dlogd, dust_flux_nb_median_dlogd,
                              dust_flux_nb_p10_dlogd, dust_flux_nb_p90_dlogd, dust_flux_nb_avg_dlogd_norm,
                              dust_flux_nb_median_dlogd_norm, dust_flux_nb_p10_dlogd_norm, dust_flux_nb_p90_dlogd_norm,
                              dust_flux_mass_avg_dlogd, dust_flux_mass_median_dlogd, dust_flux_mass_p10_dlogd,
                              dust_flux_mass_p90_dlogd, dust_flux_mass_avg_dlogd_norm, dust_flux_mass_median_dlogd_norm,
                              dust_flux_mass_p10_dlogd_norm, dust_flux_mass_p90_dlogd_norm, diameters, path_folder,
                              'PSD_dust_flux_law')

# We plot the diffusive flux
days_campaign = list(OrderedDict.fromkeys(list(F_diffusive_mass.index.day)))
plt.figure()
color = iter(cm.tab20c(np.linspace(0, 1, len(days_campaign))))
for i in days_campaign:
    if (dust_flux_mass[dust_flux_mass.index.day == i].Cn_mass.isnull().values.all()) == True:
        continue
    print(i)
    c = next(color)
    # plt.scatter(u_star_1m_ec[u_star_1m_ec.index.day == i],F_diffusive_mass_c[F_diffusive_mass_c.index.day == i].Cn_mass,label=str(i)+'sept')
    plt.scatter(u_star_law[u_star_law.index.day == i], dust_flux_mass[dust_flux_mass.index.day == i].Cn_mass,
                label=str(i) + 'sept', c=c)

plt.legend(ncol=3, fontsize=15)
plt.xlabel('Friction velocity (m/s)', fontsize=20)
plt.ylabel('Dust flux (µg/(m²s))', fontsize=20)
plt.rc('ytick', labelsize=20)
plt.rc('xtick', labelsize=20)
plt.grid()

plot_comparison_total_dust_flux_nb(F_diffusive_nb_corrected, F_diffusive_nb_notcorrected, 'Cn', 'Fidas2_corrected',
                                   'Fidas2_original', 'Diffusive flux (#/(m²s))', 2, path_folder,
                                   'Compar_diffus_flux_nb_corrected_vs_notcorrected')
plot_comparison_total_dust_flux_nb(F_diffusive_mass_corrected, F_diffusive_mass_notcorrected, 'Cn_mass',
                                   'Fidas2_corrected', 'Fidas2_original', 'Diffusive flux (µg/(m²s))', 2, path_folder,
                                   'Compar_diffus_flux_mass_corrected_vs_notcorrected')

plot_comparison_total_dust_flux_nb(F_c_mass_c, F_c_mass, 'Cn_mass', 'Fidas2_corrected', 'Fidas2_original',
                                   'F_c (µg/(m²s))', 2, path_folder, 'Compar_F_c_flux_mass_corrected_vs_notcorrected')

plot_comparison_total_dust_flux_nb(C_r_upper_inst_c, C_r_upper_inst, 'Cn_mass', 'Fidas2_corrected', 'Fidas2_original',
                                   'C_r (µg/m³)', 2, path_folder, 'Compar_C_r_corrected_vs_notcorrected')

plot_comparison_total_dust_flux_nb(surf_deposition_flux_mass_upper_inst_c, surf_deposition_flux_mass_upper_inst,
                                   'Cn_mass', 'Fidas2_corrected', 'Fidas2_original', 'Surf. dep. flux (µg/(m²s))', 2,
                                   path_folder, 'Compar_surf_dep_corrected_vs_notcorrected')

plot_comparison_total_dust_flux_nb(dust_flux_mass_c, dust_flux_mass, 'Cn_mass', 'Fidas2_corrected', 'Fidas2_original',
                                   'Surf. dust. flux (µg/(m²s))', 2, path_folder,
                                   'Compar_surf_dust_flux_corrected_vs_notcorrected')

# We plot the diffusive dust flux in number (particles/(m²s)) without heavy particle correction --> Per bin
plot_total_dust_flux_nb_per_bin(F_diffusive_nb_without_heavy_correction, diameters, 'log_mean', '15min_avg',
                                'Diffusive flux', 2, True, False, path_folder,
                                'Diffusive_flux_nb_without_heavy_correction.jpg')
# We plot the diffusive dust flux in number (particles/(m²s)) applying heavy particle correction --> Per bin
plot_total_dust_flux_nb_per_bin(F_diffusive_nb, diameters, 'log_mean', '15min_avg', 'Diffusive flux', 2, True, False,
                                path_folder, 'Diffusive_flux_nb.jpg')

# We plot the diffusive dust flux in mass (micrograms/(m²s)) without heavy particle correction --> Per bin
plot_total_dust_flux_mass_per_bin(F_diffusive_mass_without_heavy_correction, diameters, 'log_mean', '15min_avg',
                                  'Diffusive flux', 2, True, False, path_folder,
                                  'Diffusive_flux_mass_without_heavy_correction.jpg')
# We plot the diffusive dust flux in mass (micrograms/(m²s)) applying heavy particle correction --> Per bin
plot_total_dust_flux_mass_per_bin(F_diffusive_mass, diameters, 'log_mean', '15min_avg', 'Diffusive flux', 2, True,
                                  False, path_folder, 'Diffusive_flux_mass.jpg')

# We plot the diffusive dust flux in mass (micrograms/(m²s)) applying heavy particle correction --> Total
plot_total_dust_flux_mass(F_diffusive_mass, diameters, 'log_mean', '15min_avg', 'Diffusive flux', 2, True, False,
                          path_folder, 'Diffusive_flux_mass_tot.jpg')
# We plot the diffusive dust flux in number (particles/(m²s)) applying heavy particle correction --> Total
plot_total_dust_flux_nb(F_diffusive_nb, diameters, 'log_mean', '15min_avg', 'Diffusive flux', 2, True, False,
                        path_folder, 'Diffusive_flux_nb.jpg')

# We plot deposition dust_flux_ mass per bin
plot_total_dust_flux_mass_per_bin(deposition_flux_mass, diameters, 'log_mean', '15min_avg', 'Deposition flux mass', 2,
                                  True, False, path_folder, 'Deposition_flux_mass.jpg')

# We plot F_c dust flux mass per bin
plot_total_dust_flux_mass_per_bin(F_c_mass, diameters, 'log_mean', '15min_avg', 'F_c flux mass', 2, True, False,
                                  path_folder, 'F_c_flux_mass.jpg')

# We plot C_r calculated through upper fidas
plot_total_dust_flux_mass_per_bin(C_r_upper_inst, diameters, 'log_mean', '15min_avg', 'F_c flux mass', 2, True, False,
                                  path_folder, 'Cr_upper_inst_ust01_020_17.jpg')
plot_total_dust_flux_mass_per_bin(C_r_lower_inst, diameters, 'log_mean', '15min_avg', 'F_c flux mass', 2, True, False,
                                  path_folder, 'Cr_lower_inst_ust01_020_17.jpg')

plot_total_dust_flux_mass_per_bin(surf_deposition_flux_mass_upper_inst, diameters, 'log_mean', '15min_avg',
                                  'Surf. dep. flux mass', 2, True, False, path_folder, 's_dep_flux_upper.jpg')

plot_total_dust_flux_mass_per_bin(dust_flux_mass, diameters, 'log_mean', '15min_avg', 'Surf. dust flux mass', 2, True,
                                  False, path_folder, 'dust_flux_upper.jpg')

###Analysis with meteorological variables


# We estimate surface dust flux only when total surface dust concentration was positive
C_r_upper_inst['Cn_mass'] = C_r_upper_inst.iloc[:, 0:(C_r_upper_inst.shape[1])].sum(min_count=1, axis=1)
plot_total_dust_flux_mass_per_bin(C_r_upper_inst, diameters, 'log_mean', '15min_avg', 'F_c flux mass', 2, True, False,
                                  path_folder, 'Cr_upper_inst_ust01_020_17.jpg')

C_r_upper_inst.where(C_r_upper_inst.Cn_mass > 0, other=np.nan, inplace=True)
plot_total_dust_flux_mass_per_bin(C_r_upper_inst, diameters, 'log_mean', '15min_avg', 'F_c flux mass', 2, True, False,
                                  path_folder, 'Cr_upper_inst_ust01_020_17.jpg')

C_r_upper_inst.drop(['Cn_mass'], axis=1, inplace=True)
del surf_deposition_flux_mass_upper_inst

surf_deposition_flux_mass_upper_inst = -C_r_upper_inst * terminal_vel_avg15min
surf_deposition_flux_mass_upper_inst['Cn_mass'] = surf_deposition_flux_mass_upper_inst.iloc[:,
                                                  0:(surf_deposition_flux_mass_upper_inst.shape[1])].sum(axis=1)
plot_total_dust_flux_mass_per_bin(surf_deposition_flux_mass_upper_inst, diameters, 'log_mean', '15min_avg',
                                  'Surf. dep. flux mass', 2, True, False, path_folder, 's_dep_flux_upper.jpg')

surf_deposition_flux_mass_upper_inst.drop(['Cn_mass'], axis=1, inplace=True)
dust_flux_mass = F_c_mass - surf_deposition_flux_mass_upper_inst
dust_flux_mass['Cn_mass'] = dust_flux_mass.iloc[:, 0:(dust_flux_mass.shape[1])].sum(axis=1)
plot_total_dust_flux_mass_per_bin(dust_flux_mass, diameters, 'log_mean', '15min_avg', 'Surf. dust flux mass', 2, True,
                                  False, path_folder, 'dust_flux_upper.jpg')

# Plot PSD according to friction velocity
psd_dataframe_upper_ust_01 = psd_dataframe_upper.iloc[:, np.where(u_star_law.u_star_law < 0.1)]


def plot_PSD_together_upper_lower(diameters_up, diameters_low, psd_upper_above_threshold_avg_dlogd,
                                  psd_lower_above_threshold_avg_dlogd, psd_upper_above_threshold_avg_dlogd_norm,
                                  psd_lower_above_threshold_avg_dlogd_norm, psd_upper_mass_above_threshold_avg_dlogd,
                                  psd_lower_mass_above_threshold_avg_dlogd,
                                  psd_upper_mass_above_threshold_avg_dlogd_norm,
                                  psd_lower_mass_above_threshold_avg_dlogd_norm, label_dat1, label_dat2, path_folder,
                                  name):
    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,
                                                  gridspec_kw={'hspace': 0.1})

    # Subplot particles
    ax1.plot(diameters_up.diam_mean, psd_upper_above_threshold_avg_dlogd, '.-', markersize=4, label=label_dat1,
             color='red')
    # ax1.plot(diameters.diam_mean,psd_upper_above_threshold_median_dlogd, '.-', markersize=4, label='Median upper fidas', color='green')
    # ax1.plot(diameters.diam_mean,psd_upper_above_threshold_p10_dlogd, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    # ax1.plot(diameters.diam_mean,psd_upper_above_threshold_p90_dlogd, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    ax1.plot(diameters_low.diam_mean, psd_lower_above_threshold_avg_dlogd, '*--', markersize=4, label=label_dat2,
             color='darkred')
    # ax1.plot(diameters.diam_mean, psd_lower_above_threshold_median_dlogd, '*--', markersize=4,label='Median lower fidas', color='darkgreen')
    # ax1.plot(diameters.diam_mean, psd_lower_above_threshold_p10_dlogd, '*--', markersize=4,label='Percentile 10 lower fidas', color='darkblue')
    # ax1.plot(diameters.diam_mean, psd_lower_above_threshold_p90_dlogd, '*--', markersize=4,label='Percentile 90 lower fidas', color='violet')

    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax1.set_ylabel('dN/dlogd (m⁻³)', fontsize=20)
    # ax1.set_ylim(bottom=1* pow(10, 3), top=4* pow(10, 8))
    # ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=12)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')

    # Subplot particles
    ax2.plot(diameters_up.diam_mean, psd_upper_above_threshold_avg_dlogd_norm, '.-', markersize=4, label=label_dat1,
             color='red')
    # ax2.plot(diameters.diam_mean,psd_upper_above_threshold_median_dlogd_norm, '.-', markersize=4, label='Median upper fidas', color='green')
    # ax2.plot(diameters.diam_mean,psd_upper_above_threshold_p10_dlogd_norm, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    # ax2.plot(diameters.diam_mean,psd_upper_above_threshold_p90_dlogd_norm, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    ax2.plot(diameters_low.diam_mean, psd_lower_above_threshold_avg_dlogd_norm, '*--', markersize=4, label=label_dat2,
             color='darkred')
    # ax2.plot(diameters.diam_mean, psd_lower_above_threshold_median_dlogd_norm, '*--', markersize=4,label='Median lower fidas', color='darkgreen')
    # ax2.plot(diameters.diam_mean, psd_lower_above_threshold_p10_dlogd_norm, '*--', markersize=4,label='Percentile 10 lower fidas', color='darkblue')
    # ax2.plot(diameters.diam_mean, psd_lower_above_threshold_p90_dlogd_norm, '*--', markersize=4,label='Percentile 90 lower fidas', color='violet')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax2.set_ylabel('Norm. dN/dlogd', fontsize=20)
    # ax2.set_ylim(bottom=1* pow(10, -5),top=0.2)
    # ax1.set_ylim(bottom=0, top = 13)
    # ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=12)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xscale('log')
    ax2.set_yscale('log')

    # Subplot mass
    ax3.plot(diameters_up.diam_mean, psd_upper_mass_above_threshold_avg_dlogd, '.-', markersize=4, label=label_dat1,
             color='red')
    # ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_median_dlogd, '.-', markersize=4, label='Median upper fidas', color='green')
    # ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_p10_dlogd, '.-', markersize=4, label= 'Percentile 10 upper fidas', color='blue')
    # ax3.plot(diameters.diam_mean,psd_upper_mass_above_threshold_p90_dlogd, '.-', markersize=4, label= 'Percentile 90 upper fidas', color='purple')

    ax3.plot(diameters_low.diam_mean, psd_lower_mass_above_threshold_avg_dlogd, '*--', markersize=4, label=label_dat2,
             color='darkred')
    # ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_median_dlogd, '*--', markersize=4,label='Median lower fidas', color='darkgreen')
    # ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p10_dlogd, '*--', markersize=4,label='Percentile 10 lower fidas', color='darkblue')
    # ax3.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p90_dlogd, '*--', markersize=4,label='Percentile 90 lower fidas', color='violet')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax3.set_ylabel('dM/dlogd (μgm⁻³)', fontsize=20)
    # ax3.set_ylim(bottom=1* pow(10, -2), top=50* pow(10, 3))
    # ax1.set_ylim(bottom=0, top = 13)
    ax3.set_xlabel('Mean diameter (µm)', fontsize=20)
    plt.rc('ytick', labelsize=12)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.xaxis.set_minor_locator(AutoMinorLocator())
    ax3.set_xscale('log')
    ax3.set_yscale('log')
    ax3.tick_params(axis='x', labelsize=16)

    # Subplot mass
    ax4.plot(diameters_up.diam_mean, psd_upper_mass_above_threshold_avg_dlogd_norm, '.-', markersize=4,
             label=label_dat1, color='red')
    # ax4.plot(diameters.diam_mean, psd_upper_mass_above_threshold_median_dlogd_norm, '.-', markersize=4,
    #         label='Median fidas 1', color='green')
    # ax4.plot(diameters.diam_mean, psd_upper_mass_above_threshold_p10_dlogd_norm, '.-', markersize=4,
    #         label='Percentile 10 fidas 1', color='blue')
    # ax4.plot(diameters.diam_mean, psd_upper_mass_above_threshold_p90_dlogd_norm, '.-', markersize=4,
    #         label='Percentile 90 fidas 1', color='purple')

    ax4.plot(diameters_low.diam_mean, psd_lower_mass_above_threshold_avg_dlogd_norm, '*--', markersize=4,
             label=label_dat2, color='darkred')
    # ax4.plot(diameters.diam_mean, psd_lower_mass_above_threshold_median_dlogd_norm, '*--', markersize=4,
    #         label='Median fidas 2', color='darkgreen')
    # ax4.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p10_dlogd_norm, '*--', markersize=4,
    #         label='Percentile 10 fidas 2', color='darkblue')
    # ax4.plot(diameters.diam_mean, psd_lower_mass_above_threshold_p90_dlogd_norm, '*--', markersize=4,
    #         label='Percentile 90 fidas 2', color='violet')

    # plt.ylim(-20, 40) #the maximum is around 27m/s
    ax4.legend(framealpha=1, frameon=True, fontsize=13, markerscale=2, loc='best')
    ax4.set_ylabel('Norm. dM/dlogd', fontsize=20)
    # ax4.set_ylim(bottom=0.5* pow(10, -6), top=9* pow(10, -2))
    # ax1.set_ylim(bottom=0, top = 13)
    ax4.set_xlabel('Mean diameter (µm)', fontsize=20)
    plt.rc('ytick', labelsize=12)
    ax4.grid(b=True, which='major', color='k', linestyle='-')
    ax4.grid(b=True, which='minor', color='grey', linestyle='--')
    ax4.yaxis.set_minor_locator(AutoMinorLocator())
    ax4.set_xscale('log')
    ax4.set_yscale('log')
    ax4.tick_params(axis='x', labelsize=16)
    fig2.set_size_inches(16, 10)
    fig2.savefig(path_folder + name)


# We calculate dlogd for hdf5 files
dlogd_fidas_hdf5 = [(math.log(diameters_fidas1_hdf5.diam_max[idx] * pow(10, -6)) - math.log(
    diameters_fidas1_hdf5.diam_min[idx] * pow(10, -6))) for idx in range(len(diameters_fidas1_hdf5))]
dlogd_welas_hdf5 = [(math.log(diameters_welas_hdf5.diam_max[idx] * pow(10, -6)) - math.log(
    diameters_welas_hdf5.diam_min[idx] * pow(10, -6))) for idx in range(len(diameters_welas_hdf5))]

# We calculate mean PSD for hdf5 files
psd_fidas1_avg_dlogd_hdf5, psd_fidas1_avg_dlogd_norm_hdf5 = PSD_mean(dust_fluxes_above_threshold, dlogd, False)
psd_mass_fidas1_avg_dlogd_hdf5, psd_mass_fidas1_avg_dlogd_norm_hdf5 = PSD_mean(psd_mass_fidas1_hdf5, dlogd_fidas_hdf5,
                                                                               78)

psd_fidas2_avg_dlogd_hdf5, psd_fidas2_avg_dlogd_norm_hdf5 = PSD_mean(psd_fidas2_hdf5, dlogd_fidas_hdf5, 78)
psd_mass_fidas2_avg_dlogd_hdf5, psd_mass_fidas2_avg_dlogd_norm_hdf5 = PSD_mean(psd_mass_fidas2_hdf5, dlogd_fidas_hdf5,
                                                                               78)

plot_PSD_together_upper_lower(diameters, psd_fidas1_promo_avg_dlogd, psd_fidas2_promo_avg_dlogd,
                              psd_fidas1_promo_avg_dlogd_norm, psd_fidas2_promo_avg_dlogd_norm,
                              psd_mass_fidas1_promo_avg_dlogd, psd_mass_fidas2_promo_avg_dlogd,
                              psd_mass_fidas1_promo_avg_dlogd_norm, psd_mass_fidas2_promo_avg_dlogd_norm, path_folder,
                              'PSD_agrupation_fidas1_and_fidas2_promo_' + day_name + 'nov2020.png')

###Other things
######We first calculate terminal velocity for each diameter#######
# Constants
viscosity = 1.45 * 10 ** (-5)  # kinematic viscosity in m²/s
rho_dust = 2500  # dust density=2500 kg/m³
rho_air = 1.2  # air density=1.2 kg/m³
# rho_air = open_datalogger_netcdf(path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/air_density/rho.nc', Freq='1S', dat_nb=1)
# rho_air = rho_air.replace(-9999, np.nan)
density_ratio = (rho_dust - rho_air) / rho_air  # particle-to-air density ratio defined as rho_dust/rho_air in kg/m³

gravity = 9.8  # in m/s²
# We read the diameters of the fidas
path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_fidas1_15avg_20191001_101500_filtered.nc'
psd_fidas1_avg15, diameters = open_psd_level2_netcdf(path)
del psd_fidas1_avg15
# We calculate mean_log_diameter for each interval
mean_log_diam = (diameters.diam_max - diameters.diam_min) / (np.log(diameters.diam_max) - np.log(diameters.diam_min))

# As we use the 1second resolution of air_density, we have 1s density ratios and there are 78 size intervals
# So terminal velocity is a matrix of timestamps x 78
# terminal_vel_dataframe = pd.DataFrame()
# for idx, i in enumerate(mean_log_diam):
#    print(i, idx)
#    terminal_vel_dataframe[idx] = (density_ratio.rho005 * gravity * ((i * 10 ** (-6)) ** 2)) / (18 * viscosity)

# assuming air_density constant
terminal_vel_cte = (density_ratio * gravity * ((mean_log_diam * 10 ** (-6)) ** 2)) / (18 * viscosity)
terminal_vel_cte = pd.DataFrame(terminal_vel_cte).T

# terminal_vel_mean= terminal_vel_dataframe.mean(skipna=True, axis=0)
plt.figure()
plt.plot(mean_log_diam, terminal_vel_mean)
plt.yscale("log")
plt.xscale("log")
plt.xlabel("Mean_log_diam (µm)", fontsize=16)
plt.ylabel("Terminal velocity (m/s)", fontsize=16)
dateFmt = md.DateFormatter('%d%b')
xlocator = md.HourLocator(byhour=[12])
hours = md.DayLocator(interval=1)  # mark every day at 00min
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.gca().set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index) - 1])
plt.gca().xaxis.set_major_formatter(dateFmt)
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

plt.figure()
plt.plot(w01w01, color='red', label='w01w01')
plt.plot(w03w03, color='blue', label='w03w03')
plt.legend()
plt.ylabel('w variance (m²/s²)', fontsize=16)

plt.figure()
plt.plot(mean_log_diam, correction_heavy_1m_mean, color='red', label='1m')
plt.plot(mean_log_diam, correction_heavy_1m_cte_mean, color='green', label='1m_density=cte')
plt.plot(mean_log_diam, correction_heavy_3m_mean, color='blue', label='3m')
plt.legend()
plt.ylabel('Mean heavy particle correction', fontsize=16)
plt.xlabel("Mean_log_diam (µm)", fontsize=16)

u_star_law.loc['2019-09-03 16:45:00'] = np.nan
u_star_law.loc['2019-09-03 18:00:00'] = np.nan
u_star_law.loc['2019-09-03 18:15:00'] = np.nan
u_star_law.loc['2019-09-03 18:45:00'] = np.nan
u_star_law.loc['2019-09-03 18:30:00'] = np.nan
u_star_law.loc['2019-09-03 19:00:00'] = np.nan
u_star_law.loc['2019-09-03 19:15:00'] = np.nan
u_star_law.loc['2019-09-06 16:30:00'] = np.nan
u_star_law.loc['2019-09-26 15:15:00'] = np.nan

# We cut our dataframe to remove Cn(last column of size_dist_values_FIDAS1)
last_col = F_diffusive_mass.shape[1] - 1
F_diffusive_mass_or = F_diffusive_mass.iloc[:, 0:last_col]
positive = F_diffusive_mass_or[(F_diffusive_mass_or[F_diffusive_mass_or.columns] >= 0).all(axis=1)]
positive['Cn_mass'] = positive.iloc[:, 0:last_col].sum(axis=1, min_count=1)

last_col = F_diffusive_nb.shape[1] - 1
F_diffusive_nb_or = F_diffusive_nb.iloc[:, 0:last_col]
positive_nb = F_diffusive_nb_or[(F_diffusive_nb_or[F_diffusive_nb_or.columns] >= 0).all(axis=1)]
positive_nb['Cn'] = positive_nb.iloc[:, 0:last_col].sum(axis=1, min_count=1)

plt.figure()
plt.plot(F_diffusive_mass.index, F_diffusive_mass.Cn_mass, label='F_diff_Cn_mass', color='cyan', marker='.',
         markersize=6, linewidth=0.5)
plt.scatter(positive.index, positive.Cn_mass, label='Positive_F_diff_Cn_mass', color='red', s=6, zorder=8)
dateFmt = md.DateFormatter('%d%b')
xlocator = md.DayLocator(interval=1)
hours = md.DayLocator(interval=2)  # mark every day at 00min
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.gca().set_xlim(F_diffusive_mass.index[0], F_diffusive_mass.index[len(F_diffusive_mass.index) - 1])
plt.gca().tick_params(axis='x', labelsize=18)
plt.gca().yaxis.set_minor_locator(AutoMinorLocator())
plt.gca().xaxis.set_major_formatter(dateFmt)
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
plt.ylabel('F_diffusive flux (µg/(m²s))', fontsize=18)
plt.rc('ytick', labelsize=12)
plt.rc('xtick', labelsize=12)
plt.yticks(fontsize=16)
plt.xticks(fontsize=16)
# plt.legend(framealpha=0.3, frameon=True, fontsize=18, markerscale=14,ncol=3)
