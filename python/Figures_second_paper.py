from Dust_flux_calculations_final import calculations_dust_fluxes
from plots_PSD import plot_total_nb_15min
from Open_netcdf_files import open_saltation_netcdf,open_psd_level2_netcdf, open_friction_vel_netcdf, open_datalogger_netcdf, open_any_netcdf
import numpy as np
import pandas as pd
import math
from calculations_PSD import dM_dlogd_kok2011,dN_dlogd_kok2011,flux_u_star_or_zeta_avg,psd_classified_per_interval_ustar,psd_u_star_or_zeta_avg,variable_classified_per_wd_per_interval_ustar,flux_wd_u_star_or_zeta_avg,psd_per_wind_direction_per_u_star_or_zeta,psd_wd_u_star_or_zeta_avg,psd_classified_per_wd,PSD_in_mass, PSD_mean,PSD_median,PSD_P10,PSD_P90, PSD_in_volume,vol_weighted_diameter,nb_weighted_diameter,variable_classified_per_wd
from matplotlib.ticker import AutoMinorLocator
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
from plots_PSD import type_plot
from matplotlib import ticker, cm
import matplotlib.ticker as mtick
from matplotlib.ticker import AutoMinorLocator
import copy


aggreg_int = False #True
only_pos_val=False #True
method='Jeronimo'
dust_shape='spheroids'
ref_ind=3

#For method=1 (#following shao's notes)there are several options:
#z0_type can be 'instant' or 'mean'
#model can be 'Freire', 'kind' or 'shao'
Z0S1,VDDP2,F_diffusive_nb, F_diffusive_mass, F_diffusive_nb_without_heavy_correction, F_diffusive_mass_without_heavy_correction, deposition_flux_nb, deposition_flux_mass, a_upper_inst_F, b_upper_inst_F, c_upper_inst_F, C_r_nb_upper_inst_F,C_r_upper_inst_F, F_c_nb, F_c_mass, surf_deposition_flux_nb_upper_inst_F, surf_deposition_flux_mass_upper_inst_F, dust_flux_nb_inst_F, dust_flux_mass_inst_F, diameters=calculations_dust_fluxes(
    method=1,z0_type='instant', model='Freire',lower_limit_PSD_bin=10,upper_limit_PSD_bin=73,limit_int=True, aggreg_int=False, corrected_val=False, friction_vel='law',only_pos_val=False)

Z0S1,VDDP2,F_diffusive_nb, F_diffusive_mass, F_diffusive_nb_without_heavy_correction, F_diffusive_mass_without_heavy_correction, deposition_flux_nb, deposition_flux_mass, a_upper_inst_K, b_upper_inst_K, c_upper_inst_K, C_r_nb_upper_inst_K,C_r_upper_inst_K, F_c_nb, F_c_mass, surf_deposition_flux_nb_upper_inst_K, surf_deposition_flux_mass_upper_inst_K, dust_flux_nb_inst_K, dust_flux_mass_inst_K, diameters=calculations_dust_fluxes(
    method=1,z0_type='instant', model='kind',lower_limit_PSD_bin=10,upper_limit_PSD_bin=73,limit_int=True, aggreg_int=False, corrected_val=False, friction_vel='law',only_pos_val=False)

Z0S1,VDDP2,F_diffusive_nb, F_diffusive_mass, F_diffusive_nb_without_heavy_correction, F_diffusive_mass_without_heavy_correction, deposition_flux_nb, deposition_flux_mass, a_upper_inst_S, b_upper_inst_S, c_upper_inst_S, C_r_nb_upper_inst_S,C_r_upper_inst_S, F_c_nb, F_c_mass, surf_deposition_flux_nb_upper_inst_S, surf_deposition_flux_mass_upper_inst_S, dust_flux_nb_inst_S, dust_flux_mass_inst_S, diameters=calculations_dust_fluxes(
    method=1,z0_type='instant', model='shao',lower_limit_PSD_bin=10,upper_limit_PSD_bin=73,limit_int=True, aggreg_int=False, corrected_val=False, friction_vel='law',only_pos_val=False)

#For method=2 (analogy with resistances)
Z0S1,psd_intermediate_nb,psd_intermediate_mass,terminal_vel_avg15min,VDDP1,F_diffusive_nb, F_diffusive_mass, F_diffusive_nb_without_heavy_correction, F_diffusive_mass_without_heavy_correction, deposition_flux_nb, deposition_flux_mass, F_c_nb, F_c_mass, deposition_flux_nb_dry_dep,deposition_flux_mass_dry_dep, dust_flux_nb_dd, dust_flux_mass_dd, diameters=calculations_dust_fluxes(
    method,dust_shape,ref_ind,method=2,z0_type='', model='',lower_limit_PSD_bin=10,upper_limit_PSD_bin=73,limit_int=True, aggreg_int=False, corrected_val=False, friction_vel='law',only_pos_val=False)


#We integrate by 4 intervals
###We aggregate by two, three or four the intervals once the PSD has been transformed to mass
def aggregation_intervals(F_diffusive_nb,F_diffusive_mass, diameters, nb_group_int, last_col):
    F_diffusive_nb_aggregate = pd.DataFrame()
    F_diffusive_mass_aggregate = pd.DataFrame()
    diameters_aggregate_min = []
    diameters_aggregate_max = []

    if last_col == True:
        F_diffusive_nb = F_diffusive_nb.iloc[:, :-1]  # To not use last column that contains Cn
        F_diffusive_mass = F_diffusive_mass.iloc[:, :-1]  # To not use last column that contains Cn
    for idx, i in enumerate(range(0, F_diffusive_nb.shape[1], nb_group_int)):
        F_diffusive_nb_aggregate[idx] = (F_diffusive_nb.iloc[:, i:i + nb_group_int]).sum(axis=1,skipna=False)
        F_diffusive_mass_aggregate[idx] = (F_diffusive_mass.iloc[:, i:i + nb_group_int]).sum(axis=1,skipna=False)
        diameters_aggregate_min.append(diameters.iloc[i, 0])
        if nb_group_int == 4 and i == 60:
            diameters_aggregate_max.append(diameters.iloc[i + nb_group_int - 2, 2])
        else:
            diameters_aggregate_max.append(diameters.iloc[i + nb_group_int - 1, 2])

    F_diffusive_nb_aggregate['Cn'] = F_diffusive_nb_aggregate.iloc[:, 0:(F_diffusive_nb_aggregate.shape[1])].sum(axis=1, min_count=1)
    F_diffusive_mass_aggregate['Cn_mass'] = F_diffusive_mass_aggregate.iloc[:, 0:(F_diffusive_mass_aggregate.shape[1])].sum(axis=1, min_count=1)

    diameters = pd.DataFrame({'diam_min': diameters_aggregate_min, 'diam_max': diameters_aggregate_max})
    # We calculate mean_diameter for each interval
    diameters['diam_mean'] = diameters.diam_min + ((diameters.diam_max - diameters.diam_min) / 2)
    return F_diffusive_nb_aggregate,F_diffusive_mass_aggregate,diameters

if aggreg_int == True:
    F_diffusive_nb,F_diffusive_mass, diameters_int = aggregation_intervals(F_diffusive_nb,F_diffusive_mass,diameters,nb_group_int=4,last_col=True)
    F_diffusive_nb_without_heavy_correction,F_diffusive_mass_without_heavy_correction, diameters_int = aggregation_intervals(F_diffusive_nb_without_heavy_correction,F_diffusive_mass_without_heavy_correction,diameters,nb_group_int=4,last_col=True)
    deposition_flux_nb,deposition_flux_mass, diameters_int = aggregation_intervals(deposition_flux_nb,deposition_flux_mass,diameters,nb_group_int=4,last_col=True)
    F_c_nb,F_c_mass, diameters_int = aggregation_intervals(F_c_nb,F_c_mass,diameters,nb_group_int=4,last_col=True)
    surf_deposition_flux_nb_upper_inst_F,surf_deposition_flux_mass_upper_inst_F, diameters_int = aggregation_intervals(surf_deposition_flux_nb_upper_inst_F,surf_deposition_flux_mass_upper_inst_F,diameters,nb_group_int=4,last_col=True)
    surf_deposition_flux_nb_upper_inst_K,surf_deposition_flux_mass_upper_inst_K, diameters_int = aggregation_intervals(surf_deposition_flux_nb_upper_inst_K,surf_deposition_flux_mass_upper_inst_K,diameters,nb_group_int=4,last_col=True)
    surf_deposition_flux_nb_upper_inst_S,surf_deposition_flux_mass_upper_inst_S, diameters_int = aggregation_intervals(surf_deposition_flux_nb_upper_inst_S,surf_deposition_flux_mass_upper_inst_S,diameters,nb_group_int=4,last_col=True)
    deposition_flux_nb_dry_dep,deposition_flux_mass_dry_dep,diameters_int=aggregation_intervals(deposition_flux_nb_dry_dep,deposition_flux_mass_dry_dep,diameters,nb_group_int=4,last_col=True)
    dust_flux_nb_dd,dust_flux_mass_dd,diameters_int=aggregation_intervals(dust_flux_nb_dd,dust_flux_mass_dd,diameters,nb_group_int=4,last_col=True)
    dust_flux_nb_inst_F,dust_flux_mass_inst_F,diameters_int=aggregation_intervals(dust_flux_nb_inst_F,dust_flux_mass_inst_F,diameters,nb_group_int=4,last_col=True)
    dust_flux_nb_inst_K,dust_flux_mass_inst_K,diameters_int=aggregation_intervals(dust_flux_nb_inst_K,dust_flux_mass_inst_K,diameters,nb_group_int=4,last_col=True)
    dust_flux_nb_inst_S,dust_flux_mass_inst_S,diameters_int=aggregation_intervals(dust_flux_nb_inst_S,dust_flux_mass_inst_S,diameters,nb_group_int=4,last_col=True)
    C_r_nb_upper_inst_F,C_r_upper_inst_F,diameters_int=aggregation_intervals(C_r_nb_upper_inst_F,C_r_upper_inst_F,diameters,nb_group_int=4,last_col=True)
    C_r_nb_upper_inst_K,C_r_upper_inst_K,diameters_int=aggregation_intervals(C_r_nb_upper_inst_K,C_r_upper_inst_K,diameters,nb_group_int=4,last_col=True)
    C_r_nb_upper_inst_S,C_r_upper_inst_S,diameters_int=aggregation_intervals(C_r_nb_upper_inst_S,C_r_upper_inst_S,diameters,nb_group_int=4,last_col=True)
    psd_intermediate_nb,psd_intermediate_mass,diameters_int=aggregation_intervals(psd_intermediate_nb,psd_intermediate_mass,diameters,nb_group_int=4,last_col=True)

lower_limit_PSD_bin = 2

if only_pos_val == True:
    # We want to calculate fluxes only when the whole PSD is positive from 0.43 microns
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

    F_diffusive_nb_without_heavy_correction.loc[
        F_diffusive_mass_without_heavy_correction[
            (F_diffusive_mass_without_heavy_correction.iloc[:, lower_limit_PSD_bin:] < 0).any(axis=1)].index] = np.nan
    F_diffusive_mass_without_heavy_correction.loc[
        F_diffusive_nb_without_heavy_correction[
            (F_diffusive_nb_without_heavy_correction.iloc[:, lower_limit_PSD_bin:] < 0).any(axis=1)].index] = np.nan
    # we filter the rest of the negative values
    F_diffusive_nb_without_heavy_correction.loc[
        F_diffusive_nb_without_heavy_correction[
            (F_diffusive_nb_without_heavy_correction.iloc[:, lower_limit_PSD_bin:] < 0).any(axis=1)].index] = np.nan
    F_diffusive_mass_without_heavy_correction.loc[
        F_diffusive_mass_without_heavy_correction[
            (F_diffusive_mass_without_heavy_correction.iloc[:, lower_limit_PSD_bin:] < 0).any(axis=1)].index] = np.nan

    # We remove the psd values in which we do not have a value of diffusive flux
    # F_diffusive_nb_without_heavy_correction.iloc[F_diffusive_nb[10].isna().nonzero()[0], :] = np.nan
    # F_diffusive_mass_without_heavy_correction.iloc[F_diffusive_nb[10].isna().nonzero()[0], :] = np.nan
    deposition_flux_nb.iloc[F_diffusive_nb[10].isna().nonzero()[0], :] = np.nan
    deposition_flux_mass.iloc[F_diffusive_nb[10].isna().nonzero()[0], :] = np.nan
    deposition_flux_nb_dry_dep.iloc[F_diffusive_nb[10].isna().nonzero()[0], :] = np.nan
    deposition_flux_mass_dry_dep.iloc[F_diffusive_nb[10].isna().nonzero()[0], :] = np.nan
    F_c_nb.iloc[F_diffusive_nb[10].isna().nonzero()[0], :] = np.nan
    F_c_mass.iloc[F_diffusive_nb[10].isna().nonzero()[0], :] = np.nan
    surf_deposition_flux_nb_upper_inst_F.iloc[F_diffusive_nb[10].isna().nonzero()[0], :] = np.nan
    surf_deposition_flux_mass_upper_inst_F.iloc[F_diffusive_nb[10].isna().nonzero()[0], :] = np.nan
    surf_deposition_flux_nb_upper_inst_K.iloc[F_diffusive_nb[10].isna().nonzero()[0], :] = np.nan
    surf_deposition_flux_mass_upper_inst_K.iloc[F_diffusive_nb[10].isna().nonzero()[0], :] = np.nan
    surf_deposition_flux_nb_upper_inst_S.iloc[F_diffusive_nb[10].isna().nonzero()[0], :] = np.nan
    surf_deposition_flux_mass_upper_inst_S.iloc[F_diffusive_nb[10].isna().nonzero()[0], :] = np.nan
    dust_flux_nb_dd.iloc[F_diffusive_nb[10].isna().nonzero()[0], :] = np.nan
    dust_flux_mass_dd.iloc[F_diffusive_nb[10].isna().nonzero()[0], :] = np.nan
    dust_flux_nb_inst_F.iloc[F_diffusive_nb[10].isna().nonzero()[0], :] = np.nan
    dust_flux_mass_inst_F.iloc[F_diffusive_nb[10].isna().nonzero()[0], :] = np.nan
    dust_flux_nb_inst_K.iloc[F_diffusive_nb[10].isna().nonzero()[0], :] = np.nan
    dust_flux_mass_inst_K.iloc[F_diffusive_nb[10].isna().nonzero()[0], :] = np.nan
    dust_flux_nb_inst_S.iloc[F_diffusive_nb[10].isna().nonzero()[0], :] = np.nan
    dust_flux_mass_inst_S.iloc[F_diffusive_nb[10].isna().nonzero()[0], :] = np.nan
    C_r_nb_upper_inst_F.iloc[F_diffusive_nb[10].isna().nonzero()[0], :] = np.nan
    C_r_upper_inst_F.iloc[F_diffusive_nb[10].isna().nonzero()[0], :] = np.nan
    C_r_nb_upper_inst_K.iloc[F_diffusive_nb[10].isna().nonzero()[0], :] = np.nan
    C_r_upper_inst_K.iloc[F_diffusive_nb[10].isna().nonzero()[0], :] = np.nan
    C_r_nb_upper_inst_S.iloc[F_diffusive_nb[10].isna().nonzero()[0], :] = np.nan
    C_r_upper_inst_S.iloc[F_diffusive_nb[10].isna().nonzero()[0], :] = np.nan
    psd_intermediate_nb.iloc[F_diffusive_nb[10].isna().nonzero()[0], :] = np.nan
    psd_intermediate_mass.iloc[F_diffusive_nb[10].isna().nonzero()[0], :] = np.nan
    # We also remove the values in which F_c is negative
    # we filter the negative values of F_c
    F_c_nb.loc[
        F_c_nb[(F_c_nb.iloc[:, lower_limit_PSD_bin:] < 0).any(axis=1)].index] = np.nan
    F_c_mass.loc[
        F_c_mass[(F_c_mass.iloc[:, lower_limit_PSD_bin:] < 0).any(axis=1)].index] = np.nan

    C_r_nb_upper_inst_F.iloc[F_c_nb[10].isna().nonzero()[0], :] = np.nan
    C_r_upper_inst_F.iloc[F_c_nb[10].isna().nonzero()[0], :] = np.nan
    C_r_nb_upper_inst_K.iloc[F_c_nb[10].isna().nonzero()[0], :] = np.nan
    C_r_upper_inst_K.iloc[F_c_nb[10].isna().nonzero()[0], :] = np.nan
    C_r_nb_upper_inst_S.iloc[F_c_nb[10].isna().nonzero()[0], :] = np.nan
    C_r_upper_inst_S.iloc[F_c_nb[10].isna().nonzero()[0], :] = np.nan
    deposition_flux_nb_dry_dep.iloc[F_c_nb[10].isna().nonzero()[0], :] = np.nan
    deposition_flux_mass_dry_dep.iloc[F_c_nb[10].isna().nonzero()[0], :] = np.nan
    surf_deposition_flux_nb_upper_inst_F.iloc[F_c_nb[10].isna().nonzero()[0], :] = np.nan
    surf_deposition_flux_mass_upper_inst_F.iloc[F_c_nb[10].isna().nonzero()[0], :] = np.nan
    dust_flux_nb_dd.iloc[F_c_nb[10].isna().nonzero()[0], :] = np.nan
    dust_flux_mass_dd.iloc[F_c_nb[10].isna().nonzero()[0], :] = np.nan
    dust_flux_nb_inst_F.iloc[F_c_nb[10].isna().nonzero()[0], :] = np.nan
    dust_flux_mass_inst_F.iloc[F_c_nb[10].isna().nonzero()[0], :] = np.nan
    psd_intermediate_nb.iloc[F_c_nb[10].isna().nonzero()[0], :] = np.nan
    psd_intermediate_mass.iloc[F_c_nb[10].isna().nonzero()[0], :] = np.nan

path_folder = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/Figures_paper2/'
##### ROUGHNESS LENGTH #######
path_z0 = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/z0_law.nc'
z0_law = (open_friction_vel_netcdf(path_z0))
z0_law = z0_law.replace(-9999, np.nan)
interval_of_study_start = '2019-09-04 00:00:00'
interval_of_study_end = '2019-10-01 08:00:00'
z0_law = z0_law.loc[interval_of_study_start:interval_of_study_end]
z0_law.iloc[F_diffusive_nb[10].isna().nonzero()[0], :] = np.nan
z0_law.iloc[F_c_nb[10].isna().nonzero()[0], :] = np.nan

Z0S1[z0_law[z0_law.z0_law.isna()].index]= np.nan


plot_total_nb_15min(F_diffusive_nb, F_diffusive_mass, diameters_int, 'log', '15min_avg',
                    'Diffusive flux with heavy particle correction', 2, False,
                    False, path_folder, 'F_diffusive_with_heavy_particle_correction_timeseries')

plot_total_nb_15min(F_diffusive_nb_without_heavy_correction, F_diffusive_mass_without_heavy_correction, diameters_int,
                    'log', '15min_avg', 'Diffusive flux without heavy particle correction', 2, False,
                    False, path_folder, 'F_diffusive_without_heavy_particle_correction_timeseries')

plot_total_nb_15min(deposition_flux_nb, deposition_flux_mass, diameters_int, 'log', '15min_avg', 'Deposition flux at z1', 2,
                    False,
                    False, path_folder, 'deposition_flux_timeseries')

plot_total_nb_15min(F_c_nb, F_c_mass, diameters_int, 'log', '15min_avg', 'F_c=Fdiff+Fdep at z1', 2,
                    False,
                    False, path_folder, 'F_c_timeseries')

plot_total_nb_15min(C_r_nb_upper_inst_F, C_r_upper_inst_F, diameters_int, 'log', '15min_avg', 'Surface concentration using Freire', 2,
                    False,
                    False, path_folder, 'surf_concent_Freire_timeseries')


plot_total_nb_15min(surf_deposition_flux_nb_upper_inst_F, surf_deposition_flux_mass_upper_inst_F, diameters_int, 'log', '15min_avg', 'Surface deposition flux', 2,
                    False,
                    False, path_folder, 'surf_deposition_flux_Freire_timeseries')

plot_total_nb_15min(C_r_nb_upper_inst_K, C_r_upper_inst_K, diameters_int, 'log', '15min_avg', 'Surface concentration using Kind', 2,
                    False,
                    False, path_folder, 'surf_concent_Kind_timeseries')

plot_total_nb_15min(C_r_nb_upper_inst_S, C_r_upper_inst_S, diameters_int, 'log', '15min_avg', 'Surface concentration using Shao', 2,
                    False,
                    False, path_folder, 'surf_concent_shao_timeseries')

plot_total_nb_15min(deposition_flux_nb_dry_dep, deposition_flux_mass_dry_dep, diameters_int, 'log', '15min_avg',
                    'dry deposition flux ', 2, False,
                    False, path_folder, 'dry_deposition_flux_timeseries')

plot_total_nb_15min(dust_flux_nb_inst_F, dust_flux_mass_inst_F, diameters_int, 'log', '15min_avg',
                    'Dust emission flux following Shao and implementing Freire ', 2, False,
                    False, path_folder, 'dust_emission_shao_freire_timeseries')

plot_total_nb_15min(dust_flux_nb_dd, dust_flux_mass_dd, diameters_int, 'log', '15min_avg',
                    'Dust emission flux with resistance anology ', 2, False,
                    False, path_folder, 'dust_emission_dry_dep_timeseries')

##### FRICTION VELOCITY #######
path_u = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/u_star_law.nc'
u_star_law = open_friction_vel_netcdf(path_u)
u_star_law = u_star_law.replace(-9999, np.nan)

interval_of_study_start = '2019-09-04 00:00:00'
interval_of_study_end = '2019-10-01 08:00:00'
u_star_law = u_star_law.loc[interval_of_study_start:interval_of_study_end]

# We create intervals of friction velocity
u_star_law['intervals'] = pd.cut(u_star_law.u_star_law,
                                 bins=[0, 0.05, 0.1, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.60]).astype(str)

u_star_law['colors'] = np.nan
u_star_law.colors[u_star_law.intervals == '(0.0, 0.05]'] = 'purple'
u_star_law.colors[u_star_law.intervals == '(0.05, 0.1]'] = 'blue'
u_star_law.colors[u_star_law.intervals == '(0.1, 0.15]'] = 'cyan'
u_star_law.colors[u_star_law.intervals == '(0.15, 0.2]'] = 'green'
u_star_law.colors[u_star_law.intervals == '(0.2, 0.25]'] = 'yellow'
u_star_law.colors[u_star_law.intervals == '(0.25, 0.3]'] = 'orange'
u_star_law.colors[u_star_law.intervals == '(0.3, 0.35]'] = 'red'
u_star_law.colors[u_star_law.intervals == '(0.35, 0.4]'] = 'brown'
u_star_law.colors[u_star_law.intervals == '(0.4, 0.6]'] = 'grey'


def timestamps_friction_vel_intervals(u_star_law):
    index_0_005 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.0, 0.05]')[0], 0].index
    index_005_01 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.05, 0.1]')[0], 0].index
    index_01_015 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.1, 0.15]')[0], 0].index
    index_015_02 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.15, 0.2]')[0], 0].index
    index_020_025 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.2, 0.25]')[0], 0].index
    index_025_030 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.25, 0.3]')[0], 0].index
    index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.3, 0.35]')[0], 0].index
    index_035_040 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.35, 0.4]')[0], 0].index
    index_040_060 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.4, 0.6]')[0], 0].index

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
    indexes_timestamps.append([index_040_060])
    return indexes_timestamps


indexes_timestamps = timestamps_friction_vel_intervals(u_star_law)
dlogd = [(math.log(diameters_int.diam_max.iloc[idx] * pow(10, -6)) - math.log(diameters_int.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters_int))]

# DIFFUSIVE FLUX with heavy particle correction
# We merge all the wind directions and separate per friction velocity
#we remove the values in which F_c has negative bins
F_diffusive_nb.iloc[F_c_nb[10].isna().nonzero()[0], :] = np.nan
F_diffusive_mass.iloc[F_c_nb[10].isna().nonzero()[0], :] = np.nan

F_diffusive_nb_u_star, F_diffusive_mass_u_star = psd_classified_per_interval_ustar(F_diffusive_nb, F_diffusive_mass,
                                                                                   indexes_timestamps)

F_diffusive_nb_u_star_avg_dlogd, F_diffusive_nb_u_star_avg_dlogd_norm, F_diffusive_nb_u_star_avg_dlogd_norm_lim, se_F_diffusive_nb_u_star_avg_dlogd, se_F_diffusive_nb_u_star_avg_dlogd_norm, se_F_diffusive_nb_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_nb_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
    F_diffusive_nb_u_star, dlogd, lower_limit_PSD_bin, '', indexes_timestamps,
    upper_limit_PSD=False)

F_diffusive_mass_u_star_avg_dlogd, F_diffusive_mass_u_star_avg_dlogd_norm, F_diffusive_mass_u_star_avg_dlogd_norm_lim, se_F_diffusive_mass_u_star_avg_dlogd, se_F_diffusive_mass_u_star_avg_dlogd_norm, se_F_diffusive_mass_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_mass_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
    F_diffusive_mass_u_star, dlogd, lower_limit_PSD_bin, '', indexes_timestamps,
    upper_limit_PSD=False)

# DIFFUSIVE FLUX without heavy particle correction
# We merge all the wind directions and separate per friction velocity
F_diffusive_nb_without_heavy_correction.iloc[F_c_nb[10].isna().nonzero()[0], :] = np.nan
F_diffusive_mass_without_heavy_correction.iloc[F_c_nb[10].isna().nonzero()[0], :] = np.nan

F_diffusive_nb_without_heavy_correction_u_star, F_diffusive_mass_without_heavy_correction_u_star = psd_classified_per_interval_ustar(
    F_diffusive_nb_without_heavy_correction, F_diffusive_mass_without_heavy_correction,
    indexes_timestamps)

F_diffusive_nb_without_heavy_correction_u_star_avg_dlogd, F_diffusive_nb_without_heavy_correction_u_star_avg_dlogd_norm, F_diffusive_nb_without_heavy_correction_u_star_avg_dlogd_norm_lim, se_F_diffusive_nb_without_heavy_correction_u_star_avg_dlogd, se_F_diffusive_nb_without_heavy_correction_u_star_avg_dlogd_norm, se_F_diffusive_nb_without_heavy_correction_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_nb_without_heavy_correction_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
    F_diffusive_nb_without_heavy_correction_u_star, dlogd, lower_limit_PSD_bin, '', indexes_timestamps,
    upper_limit_PSD=False)

F_diffusive_mass_without_heavy_correction_u_star_avg_dlogd, F_diffusive_mass_without_heavy_correction_u_star_avg_dlogd_norm, F_diffusive_mass_without_heavy_correction_u_star_avg_dlogd_norm_lim, se_F_diffusive_mass_without_heavy_correction_u_star_avg_dlogd, se_F_diffusive_mass_without_heavy_correction_u_star_avg_dlogd_norm, se_F_diffusive_mass_without_heavy_correction_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_mass_without_heavy_correction_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
    F_diffusive_mass_without_heavy_correction_u_star, dlogd,lower_limit_PSD_bin, '', indexes_timestamps,
    upper_limit_PSD=False)

#We only normalize dividing by dlogd
F_diffusive_nb_without_heavy_correction_u_star_dlogd, F_diffusive_nb_without_heavy_correction_u_star_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm,nb_samples_used=PSD_mean(F_diffusive_nb_without_heavy_correction_u_star[8], dlogd,lower_limit_PSD_bin=2,upper_limit_PSD_bin=13,only_normalization=True,last_col=True,lower_limit_PSD=False,upper_limit_PSD=False)
F_diffusive_mass_without_heavy_correction_u_star_dlogd, F_diffusive_mass_without_heavy_correction_u_star_dlogd_norm,estandar_error_dlogd,estandar_error_dlogd_norm,nb_samples_used=PSD_mean(F_diffusive_mass_without_heavy_correction_u_star[8], dlogd,lower_limit_PSD_bin=2,upper_limit_PSD_bin=13,only_normalization=True,last_col=True,lower_limit_PSD=False,upper_limit_PSD=False)



# DEPOSITION FLUX HEIGHT Z1
# We merge all the wind directions and separate per friction velocity
deposition_flux_nb_u_star, deposition_flux_mass_u_star = psd_classified_per_interval_ustar(
    -deposition_flux_nb, -deposition_flux_mass,
    indexes_timestamps)

deposition_flux_nb_u_star_avg_dlogd, deposition_flux_nb_u_star_avg_dlogd_norm, deposition_flux_nb_u_star_avg_dlogd_norm_lim, se_deposition_flux_nb_u_star_avg_dlogd, se_deposition_flux_nb_u_star_avg_dlogd_norm, se_deposition_flux_nb_u_star_avg_dlogd_norm_lim, nb_samples_deposition_flux_nb_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
    deposition_flux_nb_u_star, dlogd, lower_limit_PSD_bin, '', indexes_timestamps,
    upper_limit_PSD=False)

deposition_flux_mass_u_star_avg_dlogd, deposition_flux_mass_u_star_avg_dlogd_norm, deposition_flux_mass_u_star_avg_dlogd_norm_lim, se_deposition_flux_mass_u_star_avg_dlogd, se_deposition_flux_mass_u_star_avg_dlogd_norm, se_deposition_flux_mass_u_star_avg_dlogd_norm_lim, nb_samples_deposition_flux_mass_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
    deposition_flux_mass_u_star, dlogd, lower_limit_PSD_bin, '', indexes_timestamps,
    upper_limit_PSD=False)

# DEPOSITION FLUX dry deposition
# We merge all the wind directions and separate per friction velocity
deposition_flux_nb_dry_dep_u_star, deposition_flux_mass_dry_dep_u_star = psd_classified_per_interval_ustar(
    -deposition_flux_nb_dry_dep, -deposition_flux_mass_dry_dep,
    indexes_timestamps)

deposition_flux_nb_dry_dep_u_star_avg_dlogd, deposition_flux_nb_dry_dep_u_star_avg_dlogd_norm, deposition_flux_nb_dry_dep_u_star_avg_dlogd_norm_lim, se_deposition_flux_nb_dry_dep_u_star_avg_dlogd, se_deposition_flux_nb_dry_dep_u_star_avg_dlogd_norm, se_deposition_flux_nb_dry_dep_u_star_avg_dlogd_norm_lim, nb_samples_deposition_flux_nb_dry_dep_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
    deposition_flux_nb_dry_dep_u_star, dlogd, lower_limit_PSD_bin, '', indexes_timestamps,
    upper_limit_PSD=False)

deposition_flux_mass_dry_dep_u_star_avg_dlogd, deposition_flux_mass_dry_dep_u_star_avg_dlogd_norm, deposition_flux_mass_dry_dep_u_star_avg_dlogd_norm_lim, se_deposition_flux_mass_dry_dep_u_star_avg_dlogd, se_deposition_flux_mass_dry_dep_u_star_avg_dlogd_norm, se_deposition_flux_mass_dry_dep_u_star_avg_dlogd_norm_lim, nb_samples_deposition_flux_mass_dry_dep_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
    deposition_flux_mass_dry_dep_u_star, dlogd, lower_limit_PSD_bin, '', indexes_timestamps,
    upper_limit_PSD=False)

# Fc(z1)= Fdiff(z1)+Fdep(z1)
# We merge all the wind directions and separate per friction velocity
F_c_nb_u_star, F_c_mass_u_star = psd_classified_per_interval_ustar(
    F_c_nb, F_c_mass,
    indexes_timestamps)

F_c_nb_u_star_avg_dlogd, F_c_nb_u_star_avg_dlogd_norm, F_c_nb_u_star_avg_dlogd_norm_lim, se_F_c_nb_u_star_avg_dlogd, se_F_c_nb_u_star_avg_dlogd_norm, se_F_c_nb_u_star_avg_dlogd_norm_lim, nb_samples_F_c_nb_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
    F_c_nb_u_star, dlogd, lower_limit_PSD_bin, '', indexes_timestamps,
    upper_limit_PSD=False)

F_c_mass_u_star_avg_dlogd, F_c_mass_u_star_avg_dlogd_norm, F_c_mass_u_star_avg_dlogd_norm_lim, se_F_c_mass_u_star_avg_dlogd, se_F_c_mass_u_star_avg_dlogd_norm, se_F_c_mass_u_star_avg_dlogd_norm_lim, nb_samples_F_c_mass_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
    F_c_mass_u_star, dlogd, lower_limit_PSD_bin, '', indexes_timestamps,
    upper_limit_PSD=False)


# SURFACE DEPOSITION FLUX HEIGHT ZR=Z0/7 using Freire
# We merge all the wind directions and separate per friction velocity
surf_deposition_flux_nb_upper_inst_F_u_star, surf_deposition_flux_mass_upper_inst_F_u_star = psd_classified_per_interval_ustar(
    -surf_deposition_flux_nb_upper_inst_F, -surf_deposition_flux_mass_upper_inst_F,
    indexes_timestamps)

surf_deposition_flux_nb_upper_inst_F_u_star_avg_dlogd, surf_deposition_flux_nb_upper_inst_F_u_star_avg_dlogd_norm, surf_deposition_flux_nb_upper_inst_F_u_star_avg_dlogd_norm_lim, se_surf_deposition_flux_nb_upper_inst_F_u_star_avg_dlogd, se_surf_deposition_flux_nb_upper_inst_F_u_star_avg_dlogd_norm, se_surf_deposition_flux_nb_upper_inst_F_u_star_avg_dlogd_norm_lim, nb_samples_surf_deposition_flux_nb_upper_inst_F_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
    surf_deposition_flux_nb_upper_inst_F_u_star, dlogd, lower_limit_PSD_bin, '', indexes_timestamps,
    upper_limit_PSD=False)

surf_deposition_flux_mass_upper_inst_F_u_star_avg_dlogd, surf_deposition_flux_mass_upper_inst_F_u_star_avg_dlogd_norm, surf_deposition_flux_mass_upper_inst_F_u_star_avg_dlogd_norm_lim, se_surf_deposition_flux_mass_upper_inst_F_u_star_avg_dlogd, se_surf_deposition_flux_mass_upper_inst_F_u_star_avg_dlogd_norm, se_surf_deposition_flux_mass_upper_inst_F_u_star_avg_dlogd_norm_lim, nb_samples_surf_deposition_flux_mass_upper_inst_F_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
    surf_deposition_flux_mass_upper_inst_F_u_star, dlogd, lower_limit_PSD_bin, '', indexes_timestamps,
    upper_limit_PSD=False)

# Surface concent. using Freire
# We merge all the wind directions and separate per friction velocity
C_r_nb_upper_inst_F_u_star, C_r_upper_inst_F_u_star = psd_classified_per_interval_ustar(
    C_r_nb_upper_inst_F, C_r_upper_inst_F,
    indexes_timestamps)

C_r_nb_upper_inst_F_u_star_avg_dlogd, C_r_nb_upper_inst_F_u_star_avg_dlogd_norm, C_r_nb_upper_inst_F_u_star_avg_dlogd_norm_lim, se_C_r_nb_upper_inst_F_u_star_avg_dlogd, se_C_r_nb_upper_inst_F_u_star_avg_dlogd_norm, se_C_r_nb_upper_inst_F_u_star_avg_dlogd_norm_lim, nb_samples_C_r_nb_upper_inst_F_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
    C_r_nb_upper_inst_F_u_star, dlogd, lower_limit_PSD_bin, '', indexes_timestamps,
    upper_limit_PSD=False)

C_r_upper_inst_F_u_star_avg_dlogd, C_r_upper_inst_F_u_star_avg_dlogd_norm, C_r_upper_inst_F_u_star_avg_dlogd_norm_lim, se_C_r_upper_inst_F_u_star_avg_dlogd, se_C_r_upper_inst_F_u_star_avg_dlogd_norm, se_C_r_upper_inst_F_u_star_avg_dlogd_norm_lim, nb_samples_C_r_upper_inst_F_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
    C_r_upper_inst_F_u_star, dlogd, lower_limit_PSD_bin, '', indexes_timestamps,
    upper_limit_PSD=False)


# Surface concent. using Kind
# We merge all the wind directions and separate per friction velocity
C_r_nb_upper_inst_K_u_star, C_r_upper_inst_K_u_star = psd_classified_per_interval_ustar(
    C_r_nb_upper_inst_K, C_r_upper_inst_K,
    indexes_timestamps)

C_r_nb_upper_inst_K_u_star_avg_dlogd, C_r_nb_upper_inst_K_u_star_avg_dlogd_norm, C_r_nb_upper_inst_K_u_star_avg_dlogd_norm_lim, se_C_r_nb_upper_inst_K_u_star_avg_dlogd, se_C_r_nb_upper_inst_K_u_star_avg_dlogd_norm, se_C_r_nb_upper_inst_K_u_star_avg_dlogd_norm_lim, nb_samples_C_r_nb_upper_inst_K_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
    C_r_nb_upper_inst_K_u_star, dlogd, lower_limit_PSD_bin, '', indexes_timestamps,
    upper_limit_PSD=False)

C_r_upper_inst_K_u_star_avg_dlogd, C_r_upper_inst_K_u_star_avg_dlogd_norm, C_r_upper_inst_K_u_star_avg_dlogd_norm_lim, se_C_r_upper_inst_K_u_star_avg_dlogd, se_C_r_upper_inst_K_u_star_avg_dlogd_norm, se_C_r_upper_inst_K_u_star_avg_dlogd_norm_lim, nb_samples_C_r_upper_inst_K_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
    C_r_upper_inst_K_u_star, dlogd, lower_limit_PSD_bin, '', indexes_timestamps,
    upper_limit_PSD=False)

# Surface concent. using Shao
# We merge all the wind directions and separate per friction velocity
C_r_nb_upper_inst_S_u_star, C_r_upper_inst_S_u_star = psd_classified_per_interval_ustar(
    C_r_nb_upper_inst_S, C_r_upper_inst_S,
    indexes_timestamps)

C_r_nb_upper_inst_S_u_star_avg_dlogd, C_r_nb_upper_inst_S_u_star_avg_dlogd_norm, C_r_nb_upper_inst_S_u_star_avg_dlogd_norm_lim, se_C_r_nb_upper_inst_S_u_star_avg_dlogd, se_C_r_nb_upper_inst_S_u_star_avg_dlogd_norm, se_C_r_nb_upper_inst_S_u_star_avg_dlogd_norm_lim, nb_samples_C_r_nb_upper_inst_S_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
    C_r_nb_upper_inst_S_u_star, dlogd, lower_limit_PSD_bin, '', indexes_timestamps,
    upper_limit_PSD=False)

C_r_upper_inst_S_u_star_avg_dlogd, C_r_upper_inst_S_u_star_avg_dlogd_norm, C_r_upper_inst_S_u_star_avg_dlogd_norm_lim, se_C_r_upper_inst_S_u_star_avg_dlogd, se_C_r_upper_inst_S_u_star_avg_dlogd_norm, se_C_r_upper_inst_S_u_star_avg_dlogd_norm_lim, nb_samples_C_r_upper_inst_S_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
    C_r_upper_inst_S_u_star, dlogd, lower_limit_PSD_bin, '', indexes_timestamps,
    upper_limit_PSD=False)

# Concent. at intermediate level
# We merge all the wind directions and separate per friction velocity
psd_intermediate_nb_u_star, psd_intermediate_mass_u_star = psd_classified_per_interval_ustar(
    psd_intermediate_nb, psd_intermediate_mass,
    indexes_timestamps)

psd_intermediate_nb_u_star_avg_dlogd, psd_intermediate_nb_u_star_avg_dlogd_norm, psd_intermediate_nb_u_star_avg_dlogd_norm_lim, se_psd_intermediate_nb_u_star_avg_dlogd, se_psd_intermediate_nb_u_star_avg_dlogd_norm, se_psd_intermediate_nb_u_star_avg_dlogd_norm_lim, nb_samples_psd_intermediate_nb_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
    psd_intermediate_nb_u_star, dlogd, lower_limit_PSD_bin, '', indexes_timestamps,
    upper_limit_PSD=False)

psd_intermediate_mass_u_star_avg_dlogd, psd_intermediate_mass_u_star_avg_dlogd_norm, psd_intermediate_mass_u_star_avg_dlogd_norm_lim, se_psd_intermediate_mass_u_star_avg_dlogd, se_psd_intermediate_mass_u_star_avg_dlogd_norm, se_psd_intermediate_mass_u_star_avg_dlogd_norm_lim, nb_samples_psd_intermediate_mass_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
    psd_intermediate_mass_u_star, dlogd, lower_limit_PSD_bin, '', indexes_timestamps,
    upper_limit_PSD=False)

# SURFACE DEPOSITION FLUX HEIGHT ZR=Z0/7 using Kind
# We merge all the wind directions and separate per friction velocity
surf_deposition_flux_nb_upper_inst_K_u_star, surf_deposition_flux_mass_upper_inst_K_u_star = psd_classified_per_interval_ustar(
    surf_deposition_flux_nb_upper_inst_K, surf_deposition_flux_mass_upper_inst_K,
    indexes_timestamps)

surf_deposition_flux_nb_upper_inst_K_u_star_avg_dlogd, surf_deposition_flux_nb_upper_inst_K_u_star_avg_dlogd_norm, surf_deposition_flux_nb_upper_inst_K_u_star_avg_dlogd_norm_lim, se_surf_deposition_flux_nb_upper_inst_K_u_star_avg_dlogd, se_surf_deposition_flux_nb_upper_inst_K_u_star_avg_dlogd_norm, se_surf_deposition_flux_nb_upper_inst_K_u_star_avg_dlogd_norm_lim, nb_samples_surf_deposition_flux_nb_upper_inst_K_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
    surf_deposition_flux_nb_upper_inst_K_u_star, dlogd, lower_limit_PSD_bin, '', indexes_timestamps,
    upper_limit_PSD=False)

surf_deposition_flux_mass_upper_inst_K_u_star_avg_dlogd, surf_deposition_flux_mass_upper_inst_K_u_star_avg_dlogd_norm, surf_deposition_flux_mass_upper_inst_K_u_star_avg_dlogd_norm_lim, se_surf_deposition_flux_mass_upper_inst_K_u_star_avg_dlogd, se_surf_deposition_flux_mass_upper_inst_K_u_star_avg_dlogd_norm, se_surf_deposition_flux_mass_upper_inst_K_u_star_avg_dlogd_norm_lim, nb_samples_surf_deposition_flux_mass_upper_inst_K_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
    surf_deposition_flux_mass_upper_inst_K_u_star, dlogd, lower_limit_PSD_bin, '', indexes_timestamps,
    upper_limit_PSD=False)

# SURFACE DEPOSITION FLUX HEIGHT ZR=Z0/7 using Shao
# We merge all the wind directions and separate per friction velocity
surf_deposition_flux_nb_upper_inst_S_u_star, surf_deposition_flux_mass_upper_inst_S_u_star = psd_classified_per_interval_ustar(
    surf_deposition_flux_nb_upper_inst_S, surf_deposition_flux_mass_upper_inst_S,
    indexes_timestamps)

surf_deposition_flux_nb_upper_inst_S_u_star_avg_dlogd, surf_deposition_flux_nb_upper_inst_S_u_star_avg_dlogd_norm, surf_deposition_flux_nb_upper_inst_S_u_star_avg_dlogd_norm_lim, se_surf_deposition_flux_nb_upper_inst_S_u_star_avg_dlogd, se_surf_deposition_flux_nb_upper_inst_S_u_star_avg_dlogd_norm, se_surf_deposition_flux_nb_upper_inst_S_u_star_avg_dlogd_norm_lim, nb_samples_surf_deposition_flux_nb_upper_inst_S_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
    surf_deposition_flux_nb_upper_inst_S_u_star, dlogd, lower_limit_PSD_bin, '', indexes_timestamps,
    upper_limit_PSD=False)

surf_deposition_flux_mass_upper_inst_S_u_star_avg_dlogd, surf_deposition_flux_mass_upper_inst_S_u_star_avg_dlogd_norm, surf_deposition_flux_mass_upper_inst_S_u_star_avg_dlogd_norm_lim, se_surf_deposition_flux_mass_upper_inst_S_u_star_avg_dlogd, se_surf_deposition_flux_mass_upper_inst_S_u_star_avg_dlogd_norm, se_surf_deposition_flux_mass_upper_inst_S_u_star_avg_dlogd_norm_lim, nb_samples_surf_deposition_flux_mass_upper_inst_S_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
    surf_deposition_flux_mass_upper_inst_S_u_star, dlogd, lower_limit_PSD_bin, '', indexes_timestamps,
    upper_limit_PSD=False)


# dust emission flux
# We merge all the wind directions and separate per friction velocity
dust_flux_nb_dd_u_star, dust_flux_mass_dd_u_star_u_star = psd_classified_per_interval_ustar(
    dust_flux_nb_dd, dust_flux_mass_dd,
    indexes_timestamps)

dust_flux_nb_dd_u_star_avg_dlogd, dust_flux_nb_dd_u_star_avg_dlogd_norm, dust_flux_nb_dd_u_star_avg_dlogd_norm_lim, se_dust_flux_nb_dd_u_star_avg_dlogd, se_dust_flux_nb_dd_u_star_avg_dlogd_norm, se_dust_flux_nb_dd_u_star_avg_dlogd_norm_lim, nb_samples_dust_flux_nb_dd_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
    dust_flux_nb_dd_u_star, dlogd, lower_limit_PSD_bin, '', indexes_timestamps,
    upper_limit_PSD=False)

dust_flux_mass_dd_u_star_avg_dlogd, dust_flux_mass_dd_u_star_avg_dlogd_norm, dust_flux_mass_dd_u_star_avg_dlogd_norm_lim, se_dust_flux_mass_dd_u_star_avg_dlogd, se_dust_flux_mass_dd_u_star_avg_dlogd_norm, se_dust_flux_mass_dd_u_star_avg_dlogd_norm_lim, nb_samples_dust_flux_mass_dd_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
    dust_flux_mass_dd_u_star_u_star, dlogd, lower_limit_PSD_bin, '', indexes_timestamps,
    upper_limit_PSD=False)

# dust emission flux from method 1 using Freire
# We merge all the wind directions and separate per friction velocity
dust_flux_nb_inst_F_u_star, dust_flux_mass_inst_F_u_star = psd_classified_per_interval_ustar(
    dust_flux_nb_inst_F, dust_flux_mass_inst_F,
    indexes_timestamps)

dust_flux_nb_inst_F_u_star_avg_dlogd, dust_flux_nb_inst_F_u_star_avg_dlogd_norm, dust_flux_nb_inst_F_u_star_avg_dlogd_norm_lim, se_dust_flux_nb_inst_F_u_star_avg_dlogd, se_dust_flux_nb_inst_F_u_star_avg_dlogd_norm, se_dust_flux_nb_inst_F_u_star_avg_dlogd_norm_lim, nb_samples_dust_flux_nb_inst_F_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
    dust_flux_nb_inst_F_u_star, dlogd, lower_limit_PSD_bin, '', indexes_timestamps,
    upper_limit_PSD=False)

dust_flux_mass_inst_F_u_star_avg_dlogd, dust_flux_mass_inst_F_u_star_avg_dlogd_norm, dust_flux_mass_inst_F_u_star_avg_dlogd_norm_lim, se_dust_flux_mass_inst_F_u_star_avg_dlogd, se_dust_flux_mass_inst_F_u_star_avg_dlogd_norm, se_dust_flux_mass_inst_F_u_star_avg_dlogd_norm_lim, nb_samples_dust_flux_mass_inst_F_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
    dust_flux_mass_inst_F_u_star, dlogd, lower_limit_PSD_bin, '', indexes_timestamps,
    upper_limit_PSD=False)

# dust emission flux from method 1 using Kind
# We merge all the wind directions and separate per friction velocity
dust_flux_nb_inst_K_u_star, dust_flux_mass_inst_K_u_star = psd_classified_per_interval_ustar(
    dust_flux_nb_inst_K, dust_flux_mass_inst_K,
    indexes_timestamps)

dust_flux_nb_inst_K_u_star_avg_dlogd, dust_flux_nb_inst_K_u_star_avg_dlogd_norm, dust_flux_nb_inst_K_u_star_avg_dlogd_norm_lim, se_dust_flux_nb_inst_K_u_star_avg_dlogd, se_dust_flux_nb_inst_K_u_star_avg_dlogd_norm, se_dust_flux_nb_inst_K_u_star_avg_dlogd_norm_lim, nb_samples_dust_flux_nb_inst_K_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
    dust_flux_nb_inst_K_u_star, dlogd, lower_limit_PSD_bin, '', indexes_timestamps,
    upper_limit_PSD=False)

dust_flux_mass_inst_K_u_star_avg_dlogd, dust_flux_mass_inst_K_u_star_avg_dlogd_norm, dust_flux_mass_inst_K_u_star_avg_dlogd_norm_lim, se_dust_flux_mass_inst_K_u_star_avg_dlogd, se_dust_flux_mass_inst_K_u_star_avg_dlogd_norm, se_dust_flux_mass_inst_K_u_star_avg_dlogd_norm_lim, nb_samples_dust_flux_mass_inst_K_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
    dust_flux_mass_inst_K_u_star, dlogd, lower_limit_PSD_bin, '', indexes_timestamps,
    upper_limit_PSD=False)

# dust emission flux from method 1 using Shao
# We merge all the wind directions and separate per friction velocity
dust_flux_nb_inst_S_u_star, dust_flux_mass_inst_S_u_star = psd_classified_per_interval_ustar(
    dust_flux_nb_inst_S, dust_flux_mass_inst_S,
    indexes_timestamps)

dust_flux_nb_inst_S_u_star_avg_dlogd, dust_flux_nb_inst_S_u_star_avg_dlogd_norm, dust_flux_nb_inst_S_u_star_avg_dlogd_norm_lim, se_dust_flux_nb_inst_S_u_star_avg_dlogd, se_dust_flux_nb_inst_S_u_star_avg_dlogd_norm, se_dust_flux_nb_inst_S_u_star_avg_dlogd_norm_lim, nb_samples_dust_flux_nb_inst_S_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
    dust_flux_nb_inst_S_u_star, dlogd, lower_limit_PSD_bin, '', indexes_timestamps,
    upper_limit_PSD=False)

dust_flux_mass_inst_S_u_star_avg_dlogd, dust_flux_mass_inst_S_u_star_avg_dlogd_norm, dust_flux_mass_inst_S_u_star_avg_dlogd_norm_lim, se_dust_flux_mass_inst_S_u_star_avg_dlogd, se_dust_flux_mass_inst_S_u_star_avg_dlogd_norm, se_dust_flux_mass_inst_S_u_star_avg_dlogd_norm_lim, nb_samples_dust_flux_mass_inst_S_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
    dust_flux_mass_inst_S_u_star, dlogd, lower_limit_PSD_bin, '', indexes_timestamps,
    upper_limit_PSD=False)


def plot_mean_PSD_per_interval_u_star_norm_no_norm(title,
                                                   psd_dataframe_lower_wd_u_star_avg_dlog,
                                                   se_psd_dataframe_lower_wd_u_star_avg_dlog,
                                                   psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
                                                   se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
                                                   nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd,
                                                   psd_dataframe_lower_mass_wd_u_star_avg_dlog,
                                                   se_psd_dataframe_lower_mass_wd_u_star_avg_dlog,
                                                   psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim,
                                                   se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim,
                                                   nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd,
                                                   lower_limit_PSD_bin,
                                                   diameters, u_star_law, type_mean_diam,
                                                   path_folder, name):
    # title can be 'Upper fidas', 'Lower fidas' or 'Diffusive flux'
    # type_mean_diam=='mean' or type_mean_diam=='log_mean'
    # If we choose mean this means we use the intermediate value between the two ends of each size interval
    # if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
            np.log(diameters.diam_max) - np.log(diameters.diam_min))

    # lab='dN/dlogd (# m⁻³)' or 'Norm. dN/dlogd' or 'dM/dlogd (μgm⁻³)' or 'Norm. dM/dlogd'
    plt.rc('ytick', labelsize=20)
    plt.rc('xtick', labelsize=20)
    psd_dataframe_lower_wd_u_star_avg_dlogd = copy.deepcopy(psd_dataframe_lower_wd_u_star_avg_dlog)
    se_psd_dataframe_lower_wd_u_star_avg_dlogd = copy.deepcopy(se_psd_dataframe_lower_wd_u_star_avg_dlog)
    psd_dataframe_lower_mass_wd_u_star_avg_dlogd = copy.deepcopy(psd_dataframe_lower_mass_wd_u_star_avg_dlog)
    se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd = copy.deepcopy(se_psd_dataframe_lower_mass_wd_u_star_avg_dlog)

    if lower_limit_PSD_bin == 10:
        t = 3
    elif (lower_limit_PSD_bin == 5):
        t = 2
    elif (lower_limit_PSD_bin == 3) or (lower_limit_PSD_bin == 2):
        t = 1

    psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[:, 0:t] = np.nan
    se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[:, 0:t] = np.nan
    psd_dataframe_lower_mass_wd_u_star_avg_dlogd.iloc[:, 0:t] = np.nan
    se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd.iloc[:, 0:t] = np.nan

    labels_u_star_intervals = np.sort(u_star_law.intervals.unique())
    labels_u_star_intervals = labels_u_star_intervals[0:-1]
    colors_lab = ['purple', 'blue', 'cyan', 'green', 'yellow', 'orange', 'red', 'brown', 'grey']

    if title=='Dust emission flux using dry deposition vel.' or title=='Dust emission flux following Shao notes using Freire approach' or title=='Diffusive flux with heavy particle correction' or title=='Diffusive flux without heavy particle correction' or title=='F_c at z1':
        y_top0 = 0.464
        y_bottom0 = 0.31
        x_left0 = 0.295
        x_right0 = 0.474
        x_left1 = 0.592
        x_right1 = 0.771

        ymin_top_nb = 5*10**3
        ymax_top_nb = 10 ** 7
        ymin_top_mass = 10 ** (-3)
        ymax_top_mass = 3 * 10 ** (5)
        ymin_bottom_nb = 8 * 10 ** (-4)
        ymax_bottom_nb = 0.85
        ymin_bottom_mass = 1 * 10 ** (-6)
        ymax_bottom_mass = 2.2
        label_nb='dN/dlogd (# m⁻²s⁻¹)'
        label_mass='dM/dlogd (μgm⁻²s⁻¹)'
    elif title=='Surface concent. Freire' or title=='Dust concent. at intermediate level' or title=='Surface concent. Kind' or title=='Surface concent. Shao':
        y_top0 = 0.464
        y_bottom0 = 0.31
        x_left0 = 0.295
        x_right0 = 0.474
        x_left1 = 0.592
        x_right1 = 0.771

        ymin_top_nb = 10**4
        ymax_top_nb = 10**10
        ymin_top_mass = 10 ** (-1)
        ymax_top_mass = 1 * 10 ** (7)
        ymin_bottom_nb = 8 * 10 ** (-4)
        ymax_bottom_nb = 0.85
        ymin_bottom_mass = 1 * 10 ** (-6)
        ymax_bottom_mass = 1.8
        label_nb='dN/dlogd (# m⁻³)'
        label_mass='dM/dlogd (μgm⁻³)'
    elif title=='- Deposition flux at z1':
        y_top0 = 0.464
        y_bottom0 = 0.305
        x_left0 = 0.159
        x_right0 = 0.30
        x_left1 = 0.592
        x_right1 = 0.733

        ymin_top_nb = 10**2
        ymax_top_nb = 10**5
        ymin_top_mass = 10 ** (-5)
        ymax_top_mass = 1 * 10 ** (3)
        ymin_bottom_nb = 1 * 10 ** (-2)
        ymax_bottom_nb = 0.6
        ymin_bottom_mass = 1 * 10 ** (-6)
        ymax_bottom_mass = 2
        label_nb='dN/dlogd (# m⁻²s⁻¹)'
        label_mass='dM/dlogd (μgm⁻²s⁻¹)'
    elif title=='- Surface dust deposition flux' or title=='- Dry deposition flux':
        y_top0 = 0.464
        y_bottom0 = 0.305
        x_left0 = 0.159
        x_right0 = 0.30
        x_left1 = 0.592
        x_right1 = 0.733

        ymin_top_nb = 10**2
        ymax_top_nb = 7*10**7
        ymin_top_mass = 10 ** (-5)
        ymax_top_mass = 3 * 10 ** (5)
        ymin_bottom_nb = 1 * 10 ** (-4)
        ymax_bottom_nb = 2
        ymin_bottom_mass = 1 * 10 ** (-9)
        ymax_bottom_mass = 2.8
        label_nb='dN/dlogd (# m⁻²s⁻¹)'
        label_mass='dM/dlogd (μgm⁻²s⁻¹)'

    if type_mean_diam == 'log_mean':
        diameters.diam_mean = mean_log_diam

    gs_top = plt.GridSpec(3, 2,hspace=0.07, height_ratios=[1.5,0.1,1.5])
    fig= plt.figure()
    all_axes=[]
    for i in range(0, 3):
        if i==1:
            continue
        else:
            axe0=fig.add_subplot(gs_top[i, 0])
            axe1=fig.add_subplot(gs_top[i, 1])

        all_axes =all_axes+ [axe0] + [axe1]

    gs_extra1 = plt.GridSpec(1, 1, top=y_top0,bottom=y_bottom0, left=x_left0,right=x_right0)
    gs_extra2 = plt.GridSpec(1, 1, top=y_top0,bottom=y_bottom0, left=x_left1,right=x_right1)

    extra_axes = []
    extra1=fig.add_subplot(gs_extra1[0, 0])
    extra2=fig.add_subplot(gs_extra2[0, 0])

    extra_axes = [extra1,extra2]

    # Top subplots
    for i in range(0, 2):
        ax1 = all_axes[i]
        if i==0:
            for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd.shape[0]):
                ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :], '.-',
                         markersize=7, color=colors_lab[j])
                ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :] +
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :], alpha=0.3,
                                 facecolor=colors_lab[j])
            ax1.set_ylim(ymin_top_nb, ymax_top_nb)
            ax1.set_ylabel(label_nb, fontsize=22)

        elif i==1:
            for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd.shape[0]):
                ax1.plot(diameters.diam_mean, psd_dataframe_lower_mass_wd_u_star_avg_dlogd.iloc[j, :], '.-',
                         markersize=7, color=colors_lab[j])
                ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_mass_wd_u_star_avg_dlogd.iloc[j, :] -
                                 se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd.iloc[j, :],
                                 psd_dataframe_lower_mass_wd_u_star_avg_dlogd.iloc[j, :] +
                                 se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd.iloc[j, :], alpha=0.3,
                                 facecolor=colors_lab[j])
            labs_int = []
            for s, ind in enumerate(labels_u_star_intervals):
                labs_int.append(labels_u_star_intervals[s] + ' , ' + str(
                    nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd.iloc[s, 0]))
            ax1.legend(labs_int, title='Friction velocity (ms⁻¹), nb samples', title_fontsize=16, framealpha=1,
                       frameon=True, fontsize=18, markerscale=1,
                       handletextpad=0.1, columnspacing=0.7, loc='best', ncol=2)
            ax1.set_ylim(ymin_top_mass, ymax_top_mass)
            ax1.set_ylabel(label_mass, fontsize=22)

        ax1.axvline(x=mean_log_diam[t], color='darkred', linestyle='dashed', linewidth=4)
        ax1.axvline(x=mean_log_diam[lower_limit_PSD_bin], color='darkblue', linestyle='dashed', linewidth=4)
        ax1.set_xlim(0.18, 19.2)
        ax1.grid(b=True, which='major', color='k', linestyle='-')
        ax1.grid(b=True, which='minor', color='grey', linestyle='--')
        ax1.yaxis.set_minor_locator(AutoMinorLocator())
        ax1.set_xscale('log')
        ax1.set_yscale('log')
        ax1.set_xlabel('Mean diameter (µm)', fontsize=22)

    # Bottom subplots
    for i in range(2,4):
        ax1 = all_axes[i]
        if i==2:
            for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.shape[0]):
                ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
                         '.-',
                         markersize=7, color=colors_lab[j])
                ax1.fill_between(diameters.diam_mean,
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :] +
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :], alpha=0.3,
                                 facecolor=colors_lab[j])
            ax1.set_ylim(ymin_bottom_nb, ymax_bottom_nb)
            ax1.set_ylabel('Norm. dN/dlogd', fontsize=22)
        elif i==3:
            for j in range(psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim.shape[0]):
                ax1.plot(diameters.diam_mean, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
                         '.-',
                         markersize=7, color=colors_lab[j])
                ax1.fill_between(diameters.diam_mean,
                                 psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim.iloc[j, :] -
                                 se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
                                 psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim.iloc[j, :] +
                                 se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim.iloc[j, :], alpha=0.3,
                                 facecolor=colors_lab[j])
            ax1.set_ylabel('Norm. dM/dlogd', fontsize=22)
            ax1.set_ylim(ymin_bottom_mass, ymax_bottom_mass)
        ax1.set_xlim(0.18, 19.2)
        ax1.grid(b=True, which='major', color='k', linestyle='-')
        ax1.grid(b=True, which='minor', color='grey', linestyle='--')
        ax1.yaxis.set_minor_locator(AutoMinorLocator())
        ax1.set_xscale('log')
        ax1.set_xlabel('Mean diameter (µm)', fontsize=22)


    # Extra subplots
    for i in range(0, 2):
        ax1 = extra_axes[i]
        if i==0:
            for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.shape[0]):
                ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
                         '.-',
                         markersize=7, color=colors_lab[j])
                ax1.fill_between(diameters.diam_mean,
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :] +
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
                                 alpha=0.3, facecolor=colors_lab[j])
            ax1.set_ylim(ymin_bottom_nb, ymax_bottom_nb)
        elif i==1:
            for j in range(psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim.shape[0]):
                ax1.plot(diameters.diam_mean, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
                         '.-',
                         markersize=7, color=colors_lab[j])
                ax1.fill_between(diameters.diam_mean,
                                 psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim.iloc[j, :] -
                                 se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
                                 psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim.iloc[j, :] +
                                 se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
                                 alpha=0.3, facecolor=colors_lab[j])
            ax1.set_ylim(ymin_bottom_mass, ymax_bottom_mass)
        # ax1.set_ylabel(lab_var_bottom, fontsize=20)
        ax1.set_xlim(0.18, 19.2)
        plt.rc('ytick', labelsize=20)
        plt.rc('xtick', labelsize=20)
        ax1.grid(b=True, which='major', color='k', linestyle='-')
        ax1.grid(b=True, which='minor', color='grey', linestyle='--')
        ax1.yaxis.set_minor_locator(AutoMinorLocator())
        ax1.set_xscale('log')
        ax1.set_yscale('log')

    fig.text(0.09, 0.89, 'a)', fontsize=22)
    fig.text(0.09, 0.48, 'b)', fontsize=22)
    fig.suptitle(title, fontsize=26, y=0.92)
    fig.tight_layout()
    fig.set_size_inches(21,29.7)
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=200)



plot_mean_PSD_per_interval_u_star_norm_no_norm('Diffusive flux with heavy particle correction',
                                               F_diffusive_nb_u_star_avg_dlogd,
                                               se_F_diffusive_nb_u_star_avg_dlogd,
                                               F_diffusive_nb_u_star_avg_dlogd_norm_lim,
                                               se_F_diffusive_nb_u_star_avg_dlogd_norm_lim,
                                               nb_samples_F_diffusive_nb_u_star_avg_dlogd,
                                               F_diffusive_mass_u_star_avg_dlogd,
                                               se_F_diffusive_mass_u_star_avg_dlogd,
                                               F_diffusive_mass_u_star_avg_dlogd_norm_lim,
                                               se_F_diffusive_mass_u_star_avg_dlogd_norm_lim,
                                               nb_samples_F_diffusive_mass_u_star_avg_dlogd,
                                               lower_limit_PSD_bin,
                                               diameters_int,
                                               u_star_law, 'log_mean',
                                               path_folder,
                                               'PSD_diff_flux_with_corr_from4thsept_integration4int_02_19_as_fidas_filtering_all_neg_val_from042.png')

plot_mean_PSD_per_interval_u_star_norm_no_norm('Diffusive flux without heavy particle correction',
                                               F_diffusive_nb_without_heavy_correction_u_star_avg_dlogd,
                                               se_F_diffusive_nb_without_heavy_correction_u_star_avg_dlogd,
                                               F_diffusive_nb_without_heavy_correction_u_star_avg_dlogd_norm_lim,
                                               se_F_diffusive_nb_without_heavy_correction_u_star_avg_dlogd_norm_lim,
                                               nb_samples_F_diffusive_nb_without_heavy_correction_u_star_avg_dlogd,
                                               F_diffusive_mass_without_heavy_correction_u_star_avg_dlogd,
                                               se_F_diffusive_mass_without_heavy_correction_u_star_avg_dlogd,
                                               F_diffusive_mass_without_heavy_correction_u_star_avg_dlogd_norm_lim,
                                               se_F_diffusive_mass_without_heavy_correction_u_star_avg_dlogd_norm_lim,
                                               nb_samples_F_diffusive_mass_without_heavy_correction_u_star_avg_dlogd,
                                               lower_limit_PSD_bin,
                                               diameters_int,
                                               u_star_law, 'log_mean',
                                               path_folder,
                                               'PSD_diff_flux_without_corr_from4thsept_integration4int_02_19_as_fidas_filtering_all_neg_val_from042.png')

plot_mean_PSD_per_interval_u_star_norm_no_norm('- Deposition flux at z1',
                                               deposition_flux_nb_u_star_avg_dlogd,
                                               se_deposition_flux_nb_u_star_avg_dlogd,
                                               deposition_flux_nb_u_star_avg_dlogd_norm_lim,
                                               se_deposition_flux_nb_u_star_avg_dlogd_norm_lim,
                                               nb_samples_deposition_flux_nb_u_star_avg_dlogd,
                                               deposition_flux_mass_u_star_avg_dlogd,
                                               se_deposition_flux_mass_u_star_avg_dlogd,
                                               deposition_flux_mass_u_star_avg_dlogd_norm_lim,
                                               se_deposition_flux_mass_u_star_avg_dlogd_norm_lim,
                                               nb_samples_deposition_flux_mass_u_star_avg_dlogd,
                                               lower_limit_PSD_bin,
                                               diameters_int,
                                               u_star_law, 'log_mean',
                                               path_folder,
                                               'PSD_deposition_flux_from4thsept_integration4int_02_19_as_fidas_filtering_all_neg_val_from042.png')

plot_mean_PSD_per_interval_u_star_norm_no_norm('F_c at z1',
                                               F_c_nb_u_star_avg_dlogd,
                                               se_F_c_nb_u_star_avg_dlogd,
                                               F_c_nb_u_star_avg_dlogd_norm_lim,
                                               se_F_c_nb_u_star_avg_dlogd_norm_lim,
                                               nb_samples_F_c_nb_u_star_avg_dlogd,
                                               F_c_mass_u_star_avg_dlogd,
                                               se_F_c_mass_u_star_avg_dlogd,
                                               F_c_mass_u_star_avg_dlogd_norm_lim,
                                               se_F_c_mass_u_star_avg_dlogd_norm_lim,
                                               nb_samples_F_c_mass_u_star_avg_dlogd,
                                               lower_limit_PSD_bin,
                                               diameters_int,
                                               u_star_law, 'log_mean',
                                               path_folder,
                                               'PSD_F_c_from4thsept_integration4int_02_19_as_fidas_filtering_all_neg_val_from042.png')

plot_mean_PSD_per_interval_u_star_norm_no_norm('Surface concent. Freire',
                                               C_r_nb_upper_inst_F_u_star_avg_dlogd,
                                               se_C_r_nb_upper_inst_F_u_star_avg_dlogd,
                                               C_r_nb_upper_inst_F_u_star_avg_dlogd_norm_lim,
                                               se_C_r_nb_upper_inst_F_u_star_avg_dlogd_norm_lim,
                                               nb_samples_C_r_nb_upper_inst_F_u_star_avg_dlogd,
                                               C_r_upper_inst_F_u_star_avg_dlogd,
                                               se_C_r_upper_inst_F_u_star_avg_dlogd,
                                               C_r_upper_inst_F_u_star_avg_dlogd_norm_lim,
                                               se_C_r_upper_inst_F_u_star_avg_dlogd_norm_lim,
                                               nb_samples_C_r_upper_inst_F_u_star_avg_dlogd,
                                               lower_limit_PSD_bin,
                                               diameters_int,
                                               u_star_law, 'log_mean',
                                               path_folder,
                                               'PSD_surf_concent_Freire_from4thsept_integration4int_02_19_as_fidas_filtering_all_neg_val_from042.png')

plot_mean_PSD_per_interval_u_star_norm_no_norm('Surface concent. Kind',
                                               C_r_nb_upper_inst_K_u_star_avg_dlogd,
                                               se_C_r_nb_upper_inst_K_u_star_avg_dlogd,
                                               C_r_nb_upper_inst_K_u_star_avg_dlogd_norm_lim,
                                               se_C_r_nb_upper_inst_K_u_star_avg_dlogd_norm_lim,
                                               nb_samples_C_r_nb_upper_inst_K_u_star_avg_dlogd,
                                               C_r_upper_inst_K_u_star_avg_dlogd,
                                               se_C_r_upper_inst_K_u_star_avg_dlogd,
                                               C_r_upper_inst_K_u_star_avg_dlogd_norm_lim,
                                               se_C_r_upper_inst_K_u_star_avg_dlogd_norm_lim,
                                               nb_samples_C_r_upper_inst_K_u_star_avg_dlogd,
                                               lower_limit_PSD_bin,
                                               diameters_int,
                                               u_star_law, 'log_mean',
                                               path_folder,
                                               'PSD_surf_concent_kind_from4thsept_integration4int_02_19_as_fidas_filtering_all_neg_val_from042.png')

plot_mean_PSD_per_interval_u_star_norm_no_norm('Surface concent. Shao',
                                               C_r_nb_upper_inst_S_u_star_avg_dlogd,
                                               se_C_r_nb_upper_inst_S_u_star_avg_dlogd,
                                               C_r_nb_upper_inst_S_u_star_avg_dlogd_norm_lim,
                                               se_C_r_nb_upper_inst_S_u_star_avg_dlogd_norm_lim,
                                               nb_samples_C_r_nb_upper_inst_S_u_star_avg_dlogd,
                                               C_r_upper_inst_S_u_star_avg_dlogd,
                                               se_C_r_upper_inst_S_u_star_avg_dlogd,
                                               C_r_upper_inst_S_u_star_avg_dlogd_norm_lim,
                                               se_C_r_upper_inst_S_u_star_avg_dlogd_norm_lim,
                                               nb_samples_C_r_upper_inst_S_u_star_avg_dlogd,
                                               lower_limit_PSD_bin,
                                               diameters_int,
                                               u_star_law, 'log_mean',
                                               path_folder,
                                               'PSD_surf_concent_shao_from4thsept_integration4int_02_19_as_fidas_filtering_all_neg_val_from042.png')




plot_mean_PSD_per_interval_u_star_norm_no_norm('- Surface dust deposition flux',
                                               surf_deposition_flux_nb_upper_inst_F_u_star_avg_dlogd,
                                               se_surf_deposition_flux_nb_upper_inst_F_u_star_avg_dlogd,
                                               surf_deposition_flux_nb_upper_inst_F_u_star_avg_dlogd_norm_lim,
                                               se_surf_deposition_flux_nb_upper_inst_F_u_star_avg_dlogd_norm_lim,
                                               nb_samples_surf_deposition_flux_nb_upper_inst_F_u_star_avg_dlogd,
                                               surf_deposition_flux_mass_upper_inst_F_u_star_avg_dlogd,
                                               se_surf_deposition_flux_mass_upper_inst_F_u_star_avg_dlogd,
                                               surf_deposition_flux_mass_upper_inst_F_u_star_avg_dlogd_norm_lim,
                                               se_surf_deposition_flux_mass_upper_inst_F_u_star_avg_dlogd_norm_lim,
                                               nb_samples_surf_deposition_flux_mass_upper_inst_F_u_star_avg_dlogd,
                                               lower_limit_PSD_bin,
                                               diameters_int,
                                               u_star_law, 'log_mean',
                                               path_folder,
                                               'PSD_surf_dust_deposition_from4thsept_integration4int_02_19_as_fidas_filtering_all_neg_val_from042.png')

plot_mean_PSD_per_interval_u_star_norm_no_norm('- Dry deposition flux',
                                               deposition_flux_nb_dry_dep_u_star_avg_dlogd,
                                               se_deposition_flux_nb_dry_dep_u_star_avg_dlogd,
                                               deposition_flux_nb_dry_dep_u_star_avg_dlogd_norm_lim,
                                               se_deposition_flux_nb_dry_dep_u_star_avg_dlogd_norm_lim,
                                               nb_samples_deposition_flux_nb_dry_dep_u_star_avg_dlogd,
                                               deposition_flux_mass_dry_dep_u_star_avg_dlogd,
                                               se_deposition_flux_mass_dry_dep_u_star_avg_dlogd,
                                               deposition_flux_mass_dry_dep_u_star_avg_dlogd_norm_lim,
                                               se_deposition_flux_mass_dry_dep_u_star_avg_dlogd_norm_lim,
                                               nb_samples_deposition_flux_mass_dry_dep_u_star_avg_dlogd,
                                               lower_limit_PSD_bin,
                                               diameters_int,
                                               u_star_law, 'log_mean',
                                               path_folder,
                                               'PSD_dry_deposition_from4thsept_integration4int_02_19_as_fidas_filtering_all_neg_val_from042.png')


plot_mean_PSD_per_interval_u_star_norm_no_norm('Dust emission flux using dry deposition vel.',
                                               dust_flux_nb_dd_u_star_avg_dlogd,
                                               se_dust_flux_nb_dd_u_star_avg_dlogd,
                                               dust_flux_nb_dd_u_star_avg_dlogd_norm_lim,
                                               se_dust_flux_nb_dd_u_star_avg_dlogd_norm_lim,
                                               nb_samples_dust_flux_nb_dd_u_star_avg_dlogd,
                                               dust_flux_mass_dd_u_star_avg_dlogd,
                                               se_dust_flux_mass_dd_u_star_avg_dlogd,
                                               dust_flux_mass_dd_u_star_avg_dlogd_norm_lim,
                                               se_dust_flux_mass_dd_u_star_avg_dlogd_norm_lim,
                                               nb_samples_dust_flux_mass_dd_u_star_avg_dlogd,
                                               lower_limit_PSD_bin,
                                               diameters_int,
                                               u_star_law, 'log_mean',
                                               path_folder,
                                               'PSD_dust_emission_flux_dd_from4thsept_integration4int_02_19_as_fidas_filtering_all_neg_val_from042.png')


plot_mean_PSD_per_interval_u_star_norm_no_norm('Dust emission flux following Shao notes using Freire approach',
                                               dust_flux_nb_inst_F_u_star_avg_dlogd,
                                               se_dust_flux_nb_inst_F_u_star_avg_dlogd,
                                               dust_flux_nb_inst_F_u_star_avg_dlogd_norm_lim,
                                               se_dust_flux_nb_inst_F_u_star_avg_dlogd_norm_lim,
                                               nb_samples_dust_flux_nb_inst_F_u_star_avg_dlogd,
                                               dust_flux_mass_inst_F_u_star_avg_dlogd,
                                               se_dust_flux_mass_inst_F_u_star_avg_dlogd,
                                               dust_flux_mass_inst_F_u_star_avg_dlogd_norm_lim,
                                               se_dust_flux_mass_inst_F_u_star_avg_dlogd_norm_lim,
                                               nb_samples_dust_flux_mass_inst_F_u_star_avg_dlogd,
                                               lower_limit_PSD_bin,
                                               diameters_int,
                                               u_star_law, 'log_mean',
                                               path_folder,
                                               'PSD_dust_emission_flux_inst_F_from4thsept_integration4int_02_19_as_fidas_filtering_all_neg_val_from042.png')


plot_mean_PSD_per_interval_u_star_norm_no_norm('Dust concent. at intermediate level',
                                               psd_intermediate_nb_u_star_avg_dlogd,
                                               se_psd_intermediate_nb_u_star_avg_dlogd,
                                               psd_intermediate_nb_u_star_avg_dlogd_norm_lim,
                                               se_psd_intermediate_nb_u_star_avg_dlogd_norm_lim,
                                               nb_samples_psd_intermediate_nb_u_star_avg_dlogd,
                                               psd_intermediate_mass_u_star_avg_dlogd,
                                               se_psd_intermediate_mass_u_star_avg_dlogd,
                                               psd_intermediate_mass_u_star_avg_dlogd_norm_lim,
                                               se_psd_intermediate_mass_u_star_avg_dlogd_norm_lim,
                                               nb_samples_psd_intermediate_mass_u_star_avg_dlogd,
                                               lower_limit_PSD_bin,
                                               diameters_int,
                                               u_star_law, 'log_mean',
                                               path_folder,
                                               'PSD_concent_inter_level_from4thsept_integration4int_02_19_as_fidas_filtering_all_neg_val_from042.png')




terminal_vel_avg15min_u_star=variable_classified_per_interval_ustar(terminal_vel_avg15min,indexes_timestamps)

mean_term_vel=[]
for i in range(len(terminal_vel_avg15min_u_star)):
    mean_term=terminal_vel_avg15min_u_star[i].mean(axis=0)
    mean_term_vel.append(mean_term)


VDDP1_u_star=variable_classified_per_interval_ustar(VDDP1,indexes_timestamps)

mean_VDDP1=[]
for i in range(len(VDDP1_u_star)):
    mean_VDDP1_vel=VDDP1_u_star[i].mean(axis=0)
    mean_VDDP1.append(mean_VDDP1_vel)

TEST2=pd.DataFrame(mean_VDDP1)