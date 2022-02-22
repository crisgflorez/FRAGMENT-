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

def calculations_dust_fluxes(upper_limit_bin,limit_int, aggreg_int, corrected_val, friction_vel):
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

    ##For some applications we want to limit the interval to 0.20 to 17.78microns or 19.10microns
    #upper_limit_bin=73 if we want to group later by 3 contiguous bins
    #upper_llimit_bin=72 if we want to group ñater by 2 contiguous bins  or without grouping
    if limit_int == True:
        psd_dataframe_upper = psd_dataframe_upper.iloc[:, 10:upper_limit_bin]
        psd_dataframe_upper = psd_dataframe_upper.T.reset_index(drop=True).T
        psd_dataframe_lower = psd_dataframe_lower.iloc[:, 10:upper_limit_bin]
        psd_dataframe_lower = psd_dataframe_lower.T.reset_index(drop=True).T
        diameters = diameters[10:upper_limit_bin].reset_index(drop=True)
        if aggreg_int == True:
            terminal_vel = terminal_vel.iloc[:, 5:36]
            terminal_vel = terminal_vel.T.reset_index(drop=True).T
        else:
            terminal_vel = terminal_vel.iloc[:, 10:upper_limit_bin]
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
