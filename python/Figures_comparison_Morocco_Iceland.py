#!/usr/bin/env python
#program updated on 7th sept 2022
import pandas as pd
import numpy as np
import datetime
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
from Open_netcdf_files import open_psd_netcdf,open_saltation_netcdf,open_psd_level2_netcdf, open_friction_vel_netcdf, open_datalogger_netcdf, open_any_netcdf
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


fig02=False
path_folder = '/home/Earth/cgonzal6/Documents/Cristina/iceland/new_graphs/'
# Specify the path of the file that you want to open
common_path = '/esarchive/scratch/cgonzal6'

flux_welas = pd.read_csv('/home/Earth/cgonzal6/Documents/Cristina/iceland/datos_sylvain_islandia/stage_2023/Wdust_FG_01092021.dat',skiprows=[0,1,2,3,4,5,6,7,8,9],header=None, sep='\s+')
# Define a dictionary to map old column names to new column names
# Define a list of column names
new_column_names = ["time (h)", "wdust_FG_fine_2-3m", "wdust_FG_fine_2-4m", "wdust_FG_fine_3-4m",
                "wdust_FG_mid_2-3m", "wdust_FG_mid_2-4m", "wdust_FG_mid_3-4m",
                "wdust_FG_coarse_2-3m", "wdust_FG_coarse_2-4m", "wdust_FG_coarse_3-4m"]
# Assign the new column names to the DataFrame
flux_welas.columns = new_column_names
flux_welas= flux_welas.replace(-99900000, np.nan)
###We aggregate by two, three or four the intervals once the PSD has been transformed to mass
def aggregation_intervals(psd_dataframe_upper, psd_dataframe_lower, F_diffusive_nb,deposition_flux_nb_dry_dep,
                          diameters, nb_group_int, last_col,tot):
    #tot can be 'Cn' or 'Cn_mass'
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
            diameters_aggregate_max.append(diameters.diam_max[len(diameters)-1])
        else:
            diameters_aggregate_max.append(diameters.diam_max[i + nb_group_int - 1])

    diameters = pd.DataFrame({'diam_min': diameters_aggregate_min, 'diam_max': diameters_aggregate_max})
    # We calculate mean_diameter for each interval
    # diameters['diam_mean'] = diameters.diam_min + ((diameters.diam_max - diameters.diam_min) / 2)
    diameters['diam_mean'] = np.sqrt(diameters.diam_min * diameters.diam_max)
    psd_dataframe_upper_aggregate[tot]=psd_dataframe_upper_aggregate.iloc[:, 0:(psd_dataframe_upper_aggregate.shape[1])].sum(axis=1, min_count=1)
    psd_dataframe_lower_aggregate[tot]=psd_dataframe_lower_aggregate.iloc[:, 0:(psd_dataframe_lower_aggregate.shape[1])].sum(axis=1, min_count=1)
    F_diffusive_nb_aggregate[tot]=F_diffusive_nb_aggregate.iloc[:, 0:(F_diffusive_nb_aggregate.shape[1])].sum(axis=1, min_count=1)
    deposition_flux_nb_dry_dep_aggregate[tot] = deposition_flux_nb_dry_dep_aggregate.iloc[:,0:(deposition_flux_nb_dry_dep_aggregate.shape[1])].sum(axis=1, min_count=1)
    return psd_dataframe_upper_aggregate, psd_dataframe_lower_aggregate, F_diffusive_nb_aggregate,deposition_flux_nb_dry_dep_aggregate, diameters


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

#plot_total_nb_15min(F_diffusive_nb_iceland, F_diffusive_mass_iceland, diameters_fidas_iceland, 'log_mean', '15min_avg',
#                    'Diffusive flux','Diffusive flux (#m⁻²s⁻¹)','Diffusive flux (μgm⁻²s⁻¹)', 2, False, False, path_folder,
#                    'time_series_diff_FidasL_FidasU_linear')

flux_welas.index=(F_diffusive_nb_iceland.loc['2021-09-01 00:15:00':'2021-09-02 00:00:00']).index
def plot_fig01( F_diffusive_nb_iceland,flux_welas, x,name, path_folder):
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    hours, dateFmt, xlocator = type_plot(x)
    plt.rc('ytick', labelsize=18)
    plt.rc('xtick', labelsize=18)
    # yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
    # rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes

    gs_top = plt.GridSpec(3, 1, hspace=0.07)
    fig = plt.figure()
    ax_top = fig.add_subplot(gs_top[0, :])  # Need to create the first one to share...
    other_axes_top = [fig.add_subplot(gs_top[i, :], sharex=ax_top) for i in range(1, 3)]
    top_axes = [ax_top] + other_axes_top


    # Hide shared x-tick labels
    for ax in top_axes[:-1]:
        plt.setp(ax.get_xticklabels(), visible=False)

    ax7 = top_axes[0]
    # Subplot air temperature
    ax7.plot(F_diffusive_nb_iceland.iloc[:,0:13].sum(axis=1),label='(0.39-1)μm')  # color=[0,0.83,1]
    ax7.plot(flux_welas['wdust_FG_fine_3-4m'], label='Welas 3-4m (0.39-1)μm')  # color=[0,0.83,1]

    # colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']

    # ax7.set_ylabel('Temperature (º)', fontsize=14)

    # ax2.margins(0)
    leg = ax7.legend(framealpha=0.8, frameon=True, borderpad=0.07, fontsize=18, markerscale=10, loc='best', ncol=4)
    leg_lines = leg.get_lines()
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    ax7.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax7.grid(b=True, which='major', color='k', linestyle='-')
    ax7.grid(b=True, which='minor', color='grey', linestyle='--')
    ax7.set_xlim(F_diffusive_nb_iceland.index[0], F_diffusive_nb_iceland.index[len(F_diffusive_nb_iceland.index) - 1])
    ax7.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax7.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax7.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    #for index_lines in u_star_law[u_star_law.u_star_law > 0.15].index:
    #    ax7.axvline(x=index_lines, color='grey', alpha=0.2)

    ax8 = top_axes[1]
    ax8.plot(F_diffusive_nb_iceland.iloc[:,17:29].sum(axis=1),label='(1.33-3.16)μm')  # color=[0,0.83,1]
    ax8.plot(flux_welas['wdust_FG_mid_3-4m'], label='Welas 3-4m(1.33-3.16)μm')  # color=[0,0.83,1]

    ax8.grid(b=True, which='major', color='k', linestyle='-')
    ax8.grid(b=True, which='minor', color='grey', linestyle='--')
    ax8.yaxis.set_minor_locator(AutoMinorLocator(2))
    leg = ax8.legend(framealpha=0.8, frameon=True, borderpad=0.07, fontsize=18, markerscale=10, loc='best', ncol=4)
    ax8.set_xlim(F_diffusive_nb_iceland.index[0], F_diffusive_nb_iceland.index[len(F_diffusive_nb_iceland.index) - 1])
    ax8.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax8.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax8.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    #for index_lines in u_star_law[u_star_law.u_star_law > 0.15].index:
    #    ax8.axvline(x=index_lines, color='grey', alpha=0.2)
    # fig, (ax5, ax6, ax7, ax8,ax9,ax1,ax3) = plt.subplots(7, sharex=True,gridspec_kw={'height_ratios': [1, 1,1,1,1,0.8,0.8],'hspace': 0.09})

    ax9 = top_axes[2]
    # Subplot air temperature
    ax9.plot(F_diffusive_nb_iceland.iloc[:,33:44].sum(axis=1),label='(4.22-9.30)μm')  # color=[0,0.83,1]
    ax9.plot(flux_welas['wdust_FG_coarse_3-4m'], label='Welas 3-4m(4.22-9.30)μm')  # color=[0,0.83,1]

    # colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']

    # ax7.set_ylabel('Temperature (º)', fontsize=14)
    # ax9.set_ylim(bottom=15, top=45)
    # ax2.margins(0)
    leg = ax9.legend(framealpha=0.8, frameon=True, borderpad=0.07, fontsize=18, markerscale=10, loc='best', ncol=4)
    leg_lines = leg.get_lines()
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    ax9.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax9.grid(b=True, which='major', color='k', linestyle='-')
    ax9.grid(b=True, which='minor', color='grey', linestyle='--')
    ax9.set_xlim(F_diffusive_nb_iceland.index[0], F_diffusive_nb_iceland.index[len(F_diffusive_nb_iceland.index) - 1])
    ax9.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax9.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax9.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    ax9.tick_params(axis='x', labelsize=18)
    for index, label in enumerate(ax9.xaxis.get_ticklabels()):
        if index % 2 != 0:
            label.set_visible(False)
    fig.text(0.085, 0.65, 'Diffusive flux (#m⁻²s⁻¹)', fontsize=14, rotation=90)
    fig.text(0.080, 0.9, '(a)', fontsize=14)
    fig.text(0.085, 0.37, 'Diffusive flux (#m⁻²s⁻¹)', fontsize=14, rotation=90)
    fig.text(0.080, 0.62, '(b)', fontsize=14)
    fig.text(0.085, 0.1, 'Diffusive flux (#m⁻²s⁻¹)', fontsize=14, rotation=90)
    fig.text(0.080, 0.35, '(c)', fontsize=14)

    fig.tight_layout()
    fig.set_size_inches(20, 10)
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=150)

#plot_fig01( F_diffusive_nb_iceland, 2,'/diff_flux_time_series_some_bins.png', path_folder)
#plot_fig01( F_diffusive_nb_iceland.loc['2021-08-31 00:00:00':'2021-09-01 00:00:00'], 1,'/diff_flux_time_series_some_bins_31aug.png', path_folder)
#plot_fig01( F_diffusive_nb_iceland.loc['2021-09-01 00:00:00':'2021-09-02 00:00:00'], 1,'/diff_flux_time_series_some_bins_1sep.png', path_folder)
#plot_fig01( F_diffusive_nb_iceland.loc['2021-09-03 00:00:00':'2021-09-04 00:00:00'], 1,'/diff_flux_time_series_some_bins_3sep.png', path_folder)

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
data_smps_15avg=data_smps_15avg[points]
data_smps_15avg['Cn'] = data_smps_15avg.iloc[:, 0:(data_smps_15avg.shape[1])].sum(axis=1, min_count=1)
# We transform psd from number to mass in micrograms/m³
data_smps_mass_15avg = PSD_in_mass(data_smps_15avg, diameters_smps, '')
data_smps_15avg = data_smps_15avg * pow(10, 6)  # we transform Particles/cm³ to Particles/m³
dlogd_smps = [(math.log(diameters_smps.diam_max.iloc[idx] * pow(10, -6)) - math.log(
    diameters_smps.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters_smps))]

# We create new sectors of wind direction only two directions
limits_sectors_iceland = [((sdir_avg15min_iceland.sdir02 >= 330) & (sdir_avg15min_iceland.sdir02 <= 360)) |
                  ((sdir_avg15min_iceland.sdir02 >= 0) & (sdir_avg15min_iceland.sdir02 < 150)),
                  ((sdir_avg15min_iceland.sdir02 >= 150) & (sdir_avg15min_iceland.sdir02 < 330))]
limits_sectors_labels = [
    '((sdir_avg15min.sdir02 >= 330) & (sdir_avg15min.sdir02 <= 360))|((sdir_avg15min.sdir02 >= 0) & (sdir_avg15min.sdir02 < 150))',
    '((sdir_avg15min.sdir02 >= 150) & (sdir_avg15min.sdir02 < 330))']


# To represent the mass of the FidasL and the diffusive flux we use integrated bins
#For Morocco we have 63 bins (0.2-19.10 microns) but only 60 are efficient (0.25-19.10microns)
#For Iceland we have 62 efficient bins (0.48-42.16 microns)
###We aggregate by two, three or four the intervals once the PSD has been transformed to mass

psd_dataframe_upper_aggregate_iceland, psd_dataframe_lower_aggregate_iceland, F_diffusive_nb_aggregate_iceland,deposition_flux_nb_dry_dep_aggregate_iceland, diameters_aggreg_iceland = aggregation_intervals(
    psd_dataframe_upper_15avg_iceland,
    psd_dataframe_lower_15avg_iceland, F_diffusive_nb_iceland,deposition_flux_nb_dry_dep_ice, diameters_fidas_iceland, nb_group_int=4, last_col=True,tot='Cn')
psd_dataframe_upper_mass_aggregate_iceland, psd_dataframe_lower_mass_aggregate_iceland, F_diffusive_mass_aggregate_iceland,deposition_flux_mass_dry_dep_aggregate_iceland, diameters_aggreg_iceland = aggregation_intervals(
    psd_dataframe_upper_15avg_iceland_mass,
    psd_dataframe_lower_15avg_iceland_mass, F_diffusive_mass_iceland, deposition_flux_mass_dry_dep_ice,diameters_fidas_iceland, nb_group_int=4, last_col=True,tot='Cn_mass')

plot_total_nb_15min(F_diffusive_nb_aggregate_iceland, F_diffusive_mass_aggregate_iceland, diameters_aggreg_iceland, 'log_mean', '15min_avg',
                    'Diffusive flux','Diffusive flux (#m⁻²s⁻¹)','Diffusive flux (μgm⁻²s⁻¹)', 2, False, False, path_folder,
                    'time_series_diff_FidasL_FidasU_aggregated')

#We are interested now only in the PSDs containing only positive values from the second integrated bin until the penultime
F_diffusive_nb_pos = copy.deepcopy(F_diffusive_nb_aggregate_iceland)
F_diffusive_mass_pos = copy.deepcopy(F_diffusive_mass_aggregate_iceland)
F_diffusive_nb_pos.loc[
    F_diffusive_mass_pos[(F_diffusive_mass_pos.iloc[:, 2:14] <= 0).any(axis=1)].index] = np.nan
F_diffusive_mass_pos.loc[
    F_diffusive_nb_pos[(F_diffusive_nb_pos.iloc[:, 2:14] <= 0).any(axis=1)].index] = np.nan
# we filter the rest of the negative values
F_diffusive_nb_pos.loc[
    F_diffusive_nb_pos[(F_diffusive_nb_pos.iloc[:, 2:14] <= 0).any(axis=1)].index] = np.nan
F_diffusive_mass_pos.loc[
    F_diffusive_mass_pos[(F_diffusive_mass_pos.iloc[:, 2:14] <= 0).any(axis=1)].index] = np.nan
F_diffusive_nb_pos['Cn']=F_diffusive_nb_pos.iloc[:, 2:14].sum(axis=1, min_count=1)
F_diffusive_mass_pos['Cn_mass']=F_diffusive_mass_pos.iloc[:, 2:14].sum(axis=1, min_count=1)

u_st=copy.deepcopy(u_star_law_iceland)
z0=copy.deepcopy(z0_law_iceland)
u_st.iloc[F_diffusive_nb_pos.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
z0.iloc[F_diffusive_nb_pos.Cn.isna().to_numpy().nonzero()[0], :] = np.nan

a = np.linspace(0, 360, 9)
colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']
b = []
for i in colors_new_cmap:
    b.append(mpl.colors.to_hex(i))
cmap = mpl.colors.LinearSegmentedColormap.from_list(
    'Custom cmap', b, len(a) - 1)
norm = mpl.colors.BoundaryNorm(a, len(a) - 1)
fig, ax1 = plt.subplots()
fig2, ax2 = plt.subplots()
sc = ax1.scatter(u_star_law_iceland.u_star_law,F_diffusive_nb_pos.Cn, c=sdir_avg15min_iceland.sdir02, cmap=cmap, norm=norm, s=26,
                 edgecolors='none')
sc2 = ax2.scatter(u_st.u_star_law,z0.z0_law, c=sdir_avg15min_iceland.sdir02, cmap=cmap, norm=norm, s=26,
                 edgecolors='none')
ax1.set_yscale('log')
# ax1.set_xscale('log')
ax1.set_xlim(0.1, 0.8)
# ax1.set_ylim(10 ** -7, 10 ** -2)
ax1.set_ylim(10 ** 4, 10 ** 8)
ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')
ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
ax1.minorticks_on()
ax1.set_axisbelow(True)
# Adding the colorbar
cbaxes = fig.add_axes([0.14, 0.93, 0.75, 0.01])
axcb = fig.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
axcb.ax.tick_params(labelsize=15)
axcb.solids.set(alpha=1)
# axcb.mappable.set_clim(-6,2)
axcb.set_label('Wind direction 2m (°)', fontsize=17, labelpad=-49)
ax1.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
ax1.set_ylabel('Diffusive flux (#m⁻²s⁻¹)', fontsize=17)
ax2.set_yscale('log')
ax2.set_xlim(0.1, 0.8)
ax2.set_ylim(10**(-8), 10**(-1))
ax2.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
ax2.set_ylabel('z$_{0}$ (m)', fontsize=17)
ax2.yaxis.grid(which='minor', color='gray', linestyle='dashed')
ax2.xaxis.grid(which='minor', color='gray', linestyle='dashed')
ax2.yaxis.grid(which='major', color='black', linestyle='dashed')
ax2.xaxis.grid(which='major', color='black', linestyle='dashed')
ax2.minorticks_on()
ax2.set_axisbelow(True)
cbaxes = fig2.add_axes([0.14, 0.93, 0.75, 0.01])
axcb = fig2.colorbar(sc2, cax=cbaxes, ticks=a, orientation='horizontal')
axcb.ax.tick_params(labelsize=15)
axcb.solids.set(alpha=1)
# axcb.mappable.set_clim(-6,2)
axcb.set_label('Wind direction 2m (°)', fontsize=17, labelpad=-49)


fig, ax1 = plt.subplots()
fig2, ax2 = plt.subplots()
u_st=copy.deepcopy(u_star_law_iceland)
z0=copy.deepcopy(z0_law_iceland)
unique_dates = F_diffusive_nb_pos.index.to_series().apply(lambda x: f"{x.day:02d}-{x.month:02d}").unique()
for date_str in unique_dates:
    day, month = map(int, date_str.split('-'))
    # Filter data for the current day
    # Filter data for the current day and month
    current_day_data = F_diffusive_nb_pos.loc[
        (F_diffusive_nb_pos.index.day == day) & (F_diffusive_nb_pos.index.month == month)
    ]
    u_st_day_data = u_st.loc[
        (F_diffusive_nb_pos.index.day == day) & (F_diffusive_nb_pos.index.month == month)
    ]
    z0_day_data = z0.loc[
        (F_diffusive_nb_pos.index.day == day) & (F_diffusive_nb_pos.index.month == month)
    ]
    # Check if there is valid data for the current day
    if not current_day_data['Cn'].isna().all():
        # Filter u_star_law data for the current day based on the common timestamps
        u_st_day_data.iloc[current_day_data.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
        z0_day_data.iloc[current_day_data.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
        # Plot scatter only if there is non-NaN data for the day
        sc = ax1.scatter(u_st_day_data, current_day_data['Cn'], label=str(day)+'/'+str(month))
        sc = ax2.scatter(u_st_day_data, z0_day_data.z0_law, label=str(day) + '/' + str(month))
ax1.set_yscale('log')
# ax1.set_xscale('log')
ax1.set_xlim(0.1, 0.8)
# ax1.set_ylim(10 ** -7, 10 ** -2)
ax1.set_ylim(10 ** 4, 10 ** 8)
ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')
ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
ax1.minorticks_on()
ax1.set_axisbelow(True)
ax1.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
ax1.set_ylabel('Diffusive flux (#m⁻²s⁻¹)', fontsize=17)
ax1.legend()
ax2.set_yscale('log')
ax2.set_xlim(0.1, 0.8)
ax2.set_ylim(10**(-8), 10**(-1))
ax2.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
ax2.set_ylabel('z$_{0}$ (m)', fontsize=17)
ax2.legend()
ax2.yaxis.grid(which='minor', color='gray', linestyle='dashed')
ax2.xaxis.grid(which='minor', color='gray', linestyle='dashed')
ax2.yaxis.grid(which='major', color='black', linestyle='dashed')
ax2.xaxis.grid(which='major', color='black', linestyle='dashed')
ax2.minorticks_on()
ax2.set_axisbelow(True)


dlogd_iceland = [(math.log(diameters_fidas_iceland.diam_max.iloc[idx] * pow(10, -6)) - math.log(
    diameters_fidas_iceland.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters_fidas_iceland))]
dlogd_iceland_integ = [(math.log(diameters_aggreg_iceland.diam_max.iloc[idx] * pow(10, -6)) - math.log(
    diameters_aggreg_iceland.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters_aggreg_iceland))]
# limits with original size bins
lower_limit_PSD_bin_original_ice = 10 #we want to limit the PSD below (e.g. avoid the anthropogenic mode) 10: 1-1.07
upper_limit_PSD_bin_original_ice = 51
# limits with integrated size bins
lower_limit_PSD_bin_integ_ice = 2 #we want to limit the PSD below (e.g. avoid the anthropogenic mode) 10: 0.42-0.45
upper_limit_PSD_bin_integ_ice = 12 #we want to limit the PSD upper (e.g. cut in 10 microns) 54: 10-10.74


def plot_fig02(u_star_law,sdir_avg15min, dataframe_smps_15mi, dataframe_15min,
               F_diffusive_n,F_diffusive_mas, diameters_smps,diameters_orig,diameters_integ, lab_15min, x, yaxis_log, rel_conc, path_folder):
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


    #We plot only the values of the diffusive flux where all the PSDs are positive above the first two integrated bins and
    #below the last two
    F_diffusive_nb=copy.deepcopy(F_diffusive_n)
    F_diffusive_mass = copy.deepcopy(F_diffusive_mas)
    dataframe_smps_15min = copy.deepcopy(dataframe_smps_15mi)
    dataframe_smps_15min.iloc[:, 11:] = np.nan
    dataframe_smps_15min['Cn'] = dataframe_smps_15min.iloc[:, 0:11].sum(axis=1, min_count=1)
    F_diffusive_nb.loc[
        F_diffusive_mass[(F_diffusive_mass.iloc[:, 2:14] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass.loc[
        F_diffusive_nb[(F_diffusive_nb.iloc[:, 2:14] <= 0).any(axis=1)].index] = np.nan
    # we filter the rest of the negative values
    F_diffusive_nb.loc[
        F_diffusive_nb[(F_diffusive_nb.iloc[:, 2:14] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass.loc[
        F_diffusive_mass[(F_diffusive_mass.iloc[:, 2:14] <= 0).any(axis=1)].index] = np.nan


    hours, dateFmt, xlocator = type_plot(x)
    plt.rc('ytick', labelsize=18)
    plt.rc('xtick', labelsize=18)
    # yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
    # rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes

    last_col = dataframe_15min.shape[1] - 1

    gs_top = plt.GridSpec(5, 1, hspace=0.07)
    gs_base = plt.GridSpec(5, 1, hspace=0.26)
    fig = plt.figure()
    ax_top = fig.add_subplot(gs_top[0, :])  # Need to create the first one to share...
    other_axes_top = [fig.add_subplot(gs_top[i, :], sharex=ax_top) for i in range(1, 2)]
    top_axes = [ax_top] + other_axes_top

    ax_bo = fig.add_subplot(gs_base[2, :])  # Need to create the first one to share...
    other_axes_bo = [fig.add_subplot(gs_base[i, :], sharex=ax_bo) for i in range(3, 5)]
    bottom_axes = [ax_bo] + other_axes_bo

    # Hide shared x-tick labels
    for ax in top_axes:
        plt.setp(ax.get_xticklabels(), visible=False)
    for ax in bottom_axes[:-1]:
        plt.setp(ax.get_xticklabels(), visible=False)

    # Subplot friction velocity
    ax7 = top_axes[0]
    ax7.plot(u_star_law.index, u_star_law['u_star_law'], color="black")
    ax7.scatter(u_star_law.index, u_star_law['u_star_law'], s=2, color='black')
    # ax7.set_ylabel('u* (ms⁻¹)', fontsize=18)
    ax7.set_ylim(bottom=0, top=1)
    ax7.yaxis.set_minor_locator(AutoMinorLocator())
    ax7.grid(b=True, which='major', color='k', linestyle='-')
    ax7.grid(b=True, which='minor', color='grey', linestyle='--')
    ax7.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index) - 1])
    ax7.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax7.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax7.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    ax7.tick_params(axis='x', labelsize=18)
    for index_lines in u_star_law[u_star_law.u_star_law > 0.2].index:
        ax7.axvline(x=index_lines, color='grey', alpha=0.2)

    # ax6 = ax5.twinx()
    # mn, mx = ax5.get_ylim()
    # ax6.set_ylim(mn * 3600 / 1000, mx * 3600 / 1000)
    # ax6.set_yticks(np.linspace(mn, mx * 3600 / 1000, 7))
    # ax6.set_ylabel('Wind (km/h)', fontsize=16)

    # Subplot wind direction
    ax6 = top_axes[1]
    for index_lines in sdir_avg15min.sdir02[u_star_law.u_star_law > 0.2]:
        ax6.axhline(y=index_lines, color='grey', alpha=0.05)
    ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir004'], label='Wind dir. 0.4m', color='#8B0000', s=0.5)
    ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir008'], label='Wind dir. 0.8m', color='#EE6A50', s=0.5)
    ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir02'], label='Wind dir. 2m', color='#EEC900', s=0.5)
    ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir05'], label='Wind dir. 5m', color='#63B8FF', s=0.5)
    ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir10'], label='Wind dir. 10m', color='#00008B', s=0.5)
    # ax6.set_ylabel('Wind Dir. (º)', fontsize=18)
    ax6.set_ylim(bottom=0, top=360)
    ax6.yaxis.set_major_locator(mticker.FixedLocator([0, 90, 180, 270, 360]))
    ax6.yaxis.set_minor_locator(AutoMinorLocator(2))
    # ax6.yaxis.set_minor_locator(mticker.FixedLocator([45,135,225,315]))
    # ax6.legend(bbox_to_anchor=(0.984, 0.236),handletextpad=0.04,framealpha=0.5, frameon=False, fontsize=12, markerscale=7, loc='best', ncol=1)
    ax6.grid(b=True, which='major', color='k', linestyle='-')
    ax6.grid(b=True, which='minor', color='grey', linestyle='--')
    ax6.set_xlim(sdir_avg15min.index[0], sdir_avg15min.index[len(sdir_avg15min.index) - 1])
    ax6.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax6.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax6.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    ax6.tick_params(axis='x', labelsize=18)

    # Subplot total number particles from SMPS
    ax1 = bottom_axes[0]
    ax1.plot(dataframe_smps_15min.index,
             dataframe_smps_15min['Cn'], label=lab_15min, color='black')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax1.set_ylabel(' Number conc.(# m⁻³)', fontsize=18)
    # ax1.set_ylabel(' Number conc. 0.20-17.78µm (# m⁻³)',fontsize=18)
    ax1.set_yscale('log')
    # ax1.set_ylim(bottom=0, top = 1200)
    ax1.tick_params(axis='both', labelsize=18)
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
    CS = ax2.contourf(dataframe_smps_15min.index, diameters_smps.diam_mean, np.transpose(dataframe_smps_15min.iloc[:, 0:(dataframe_smps_15min.shape[1] - 1)]),
                      locator=ticker.LogLocator(), cmap=cmap, alpha=0.5)
    if yaxis_log == True:
        ax2.set_yscale('log')
    p2 = ax2.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.56, p2[2] - p2[0], 0.006])
    cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out', length=1, pad=-0.02, labelsize=14)
    cbar.solids.set(alpha=0.8)
    if rel_conc == True:
        cbar.set_label('% Nb. concent. per bin between 0.01-24µm (%)', fontsize=12, labelpad=-11, y=0.8)
    else:
        cbar.set_label('SMPS nb. concent. per bin between 0.01-24µm (# m⁻³)', fontsize=12, labelpad=-11, y=0.8)
    ax2.set_ylabel('$\mathregular{D_i}$ (μm)', fontsize=18)
    ax2.set_ylim(0.01150, diameters_smps.diam_mean[10])
    leg1 = ax1.legend(frameon=False, fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax1.set_zorder(ax2.get_zorder() + 1)
    ax1.patch.set_visible(False)
    # ax2.add_artist(leg1)
    # leg1.remove()
    ax1.set_xlim(dataframe_smps_15min.index[0], dataframe_smps_15min.index[len(dataframe_smps_15min.index) - 1])
    # ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    # Subplot total number particles
    ax3 = bottom_axes[1]
    ax3.plot(dataframe_15min.index,
             dataframe_15min['Cn'], label=lab_15min, color='black')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax1.set_ylabel(' Number conc.(# m⁻³)', fontsize=18)
    # ax1.set_ylabel(' Number conc. 0.20-17.78µm (# m⁻³)',fontsize=18)
    ax3.set_yscale('log')
    # ax1.set_ylim(bottom=0, top = 1200)
    ax3.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=18)
    plt.rc('xtick', labelsize=18)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    # ax1.yaxis.set_minor_locator(AutoMinorLocator())

    colors_new_cmap = ['#00008B', '#104E8B', '#436EEE', '#63B8FF', '#76EEC6', '#EEC900', '#CD8162', '#8B5A00',
                       '#8B2323']
    b = []
    for i in colors_new_cmap:
        b.append(mpl.colors.to_hex(i))

    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        'Custom cmap', b, 8)

    ax4 = ax3.twinx()
    CS = ax4.contourf(dataframe_15min.index, diameters_orig.diam_mean, np.transpose(dataframe_15min.iloc[:, 0:last_col]),
                      locator=ticker.LogLocator(), cmap=cmap, alpha=0.5)
    if yaxis_log == True:
        ax4.set_yscale('log')
    p2 = ax4.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.40, p2[2] - p2[0], 0.006])
    cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out', length=1, pad=-0.02, labelsize=14)
    cbar.solids.set(alpha=0.8)
    if rel_conc == True:
        cbar.set_label('% Nb. concent. per bin between 0.49-42.17µm (%)', fontsize=12, labelpad=-11, y=0.8)
    else:
        cbar.set_label('FidasL nb. concent. per bin between 0.49-42.17µm (# m⁻³)', fontsize=12, labelpad=-11, y=0.8)
    ax4.set_ylabel('$\mathregular{D_i}$ (μm)', fontsize=18)
    ax4.set_ylim(diameters_orig.diam_mean.min(), diameters_orig.diam_mean.max())
    leg1 = ax3.legend(frameon=False, fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax3.set_zorder(ax2.get_zorder() + 1)
    ax3.patch.set_visible(False)
    # ax2.add_artist(leg1)
    # leg1.remove()
    ax3.set_xlim(dataframe_15min.index[0], dataframe_15min.index[len(dataframe_15min.index) - 1])
    # ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    ax5 = bottom_axes[2]
    ax5.plot(F_diffusive_nb.index,
             F_diffusive_nb['Cn'], label=lab_15min, color='black')
    ax5.scatter(F_diffusive_nb.index,
                F_diffusive_nb['Cn'], s=2, color='black')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax1.set_ylabel(' Number conc.(# m⁻³)', fontsize=18)
    # ax1.set_ylabel(' Number conc. 0.20-17.78µm (# m⁻³)',fontsize=18)
    # ax1.set_yscale('log')
    # ax1.set_ylim(bottom=0, top = 1200)
    ax5.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=18)
    plt.rc('xtick', labelsize=18)
    ax5.grid(b=True, which='major', color='k', linestyle='-')
    ax5.grid(b=True, which='minor', color='grey', linestyle='--')
    ax5.set_yscale('log')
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

    ax6 = ax5.twinx()
    CS = ax6.contourf(F_diffusive_nb.index, diameters_integ.diam_mean, np.transpose(F_diffusive_nb.iloc[:, 0:(F_diffusive_nb.shape[1] - 1)]),
                      locator=ticker.LogLocator(), cmap=cmap, alpha=0.5)
    if yaxis_log == True:
        ax6.set_yscale('log')

    p2 = ax6.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0]+0.15 , 0.239, p2[2] - p2[0]-0.15, 0.006])
    cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    cbar.solids.set(alpha=0.7)
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out', length=2, pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% $\mathregular{F_n}$ per bin between 0.49-42.17µm (# m⁻²s⁻¹)', fontsize=13, labelpad=-10,
                       y=0.8)
    else:
        cbar.set_label('FidasL $\mathregular{F_n}$ per bin between 0.49-42.17µm (# m⁻²s⁻¹)', fontsize=13, labelpad=-10, y=0.8)
    ax6.set_ylabel('$\mathregular{D_i}$ (μm)', fontsize=18)
    ax6.set_ylim(diameters_integ.diam_mean.min(), diameters_integ.diam_mean.max())
    leg1 = ax5.legend(frameon=False, fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax5.set_zorder(ax2.get_zorder() + 1)
    ax5.patch.set_visible(False)
    # ax1.set_yscale('log')
    # ax1.set_ylim(10**(-4),8*10**7)
    # ax2.add_artist(leg1)
    # leg1.remove()
    ax5.set_xlim(F_diffusive_nb.index[0], F_diffusive_nb.index[len(F_diffusive_nb.index) - 1])
    ax5.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax5.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax5.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    for index, label in enumerate(ax5.xaxis.get_ticklabels()):
        if index % 2 != 0:
            label.set_visible(False)

    fig.text(0.086, 0.78, 'u$_{*}$ (ms⁻¹)', fontsize=17, rotation=90)
    fig.text(0.07, 0.88, '(a)', fontsize=17)
    fig.text(0.086, 0.62, 'Wind Dir. (°)', fontsize=17, rotation=90)
    fig.text(0.07, 0.72, '(b)', fontsize=17)
    fig.text(0.086, 0.469, 'C$_{SMPS}^n$ (# m⁻³)', fontsize=17, rotation=90)
    fig.text(0.07, 0.557, '(c)', fontsize=17)
    fig.text(0.086, 0.317, 'C$_{FidasL}^n$ (# m⁻³)', fontsize=17, rotation=90)
    fig.text(0.07, 0.40, '(d)', fontsize=17)
    fig.text(0.086, 0.145, '$\mathregular{F_n}$ (# m⁻²s⁻¹)', fontsize=17, rotation=90)
    fig.text(0.07, 0.24, '(e)', fontsize=17)
    fig.tight_layout()
    fig.set_size_inches(21, 23)
    name = '/fig01_timeseries_iceland.png'
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=150)

if fig02==True:
    plot_fig02(u_star_law_iceland,sdir_avg15min_iceland, data_smps_15avg, psd_dataframe_lower_15avg_iceland,
                F_diffusive_nb_aggregate_iceland,F_diffusive_mass_aggregate_iceland, diameters_smps,diameters_fidas_iceland,diameters_aggreg_iceland, '15min_avg', 2, True, False, path_folder)

plt.rc('ytick', labelsize=20)
plt.rc('xtick', labelsize=20)

def mean_fidas_iceland(u_star_law, psd_dataframe_lowe, psd_dataframe_lower_mas, data_smp,sdir_avg15mi,
               limits_sector, dlogd, type_val_flux, lower_limit_PSD_bin, upper_limit_PSD_bin,rang, same_val_as_flux,same_val_Fidas_and_smps,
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
                                        bins=[0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.92]).astype(str)
    else:
        u_star_la['intervals'] = pd.cut(u_star_la.u_star_law,
                                        bins=[0, 0.1, 0.2, 0.25, 0.3, 0.35, 0.43, 0.6, 0.92]).astype(str)

    psd_dataframe_lower = copy.deepcopy(psd_dataframe_lowe)
    psd_dataframe_lower_mass = copy.deepcopy(psd_dataframe_lower_mas)
    data_smps=copy.deepcopy(data_smp)

    #F_diffusive_nb = copy.deepcopy(F_diffusive_n)
    #F_diffusive_mass = copy.deepcopy(F_diffusive_mas)

    def timestamps_friction_vel_intervals(u_star_law,range):
        #range can be "morocco" or "iceland"
        if rang=='iceland':
            index_0_005 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.0, 0.1]')[0], 0].index
            index_005_01 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.1, 0.2]')[0], 0].index
            index_01_015 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.2, 0.3]')[0], 0].index
            index_015_02 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.3, 0.4]')[0], 0].index
            index_020_025 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.4, 0.5]')[0], 0].index
            index_025_030 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.5, 0.6]')[0], 0].index
            index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.6, 0.7]')[0], 0].index
            index_035_043 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.7, 0.92]')[0], 0].index
        else:
            index_0_005 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.0, 0.1]')[0], 0].index
            index_005_01 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.1, 0.2]')[0], 0].index
            index_01_015 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.2, 0.25]')[0], 0].index
            index_015_02 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.25, 0.3]')[0], 0].index
            index_020_025 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.3, 0.35]')[0], 0].index
            index_025_030 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.35, 0.43]')[0], 0].index
            index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.43, 0.6]')[0], 0].index
            index_035_043 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.6, 0.92]')[0], 0].index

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

    if same_val_Fidas_and_smps == True:
        # this is because for smps we have a shorter period of measurements than for fidas
        data_smps=data_smps[data_smps.index.isin(psd_dataframe_lower.index)]
        u_star_la = u_star_la.loc[
                    data_smps.index[0]:data_smps.index[-1]]
        sdir_avg15min = sdir_avg15min.loc[
                        data_smps.index[0]:data_smps.index[-1]]
        for i in range(len(limits_sectors)):
            limits_sectors[i] = limits_sectors[i].loc[
                                data_smps.index[0]:data_smps.index[-1]]
        psd_dataframe_lower=psd_dataframe_lower.loc[data_smps.index[0]:data_smps.index[-1]]
        psd_dataframe_lower_mass = psd_dataframe_lower_mass.loc[data_smps.index[0]:data_smps.index[-1]]
        indexes_timestamps = timestamps_friction_vel_intervals(u_star_la,rang)
        psd_dataframe_lower.iloc[data_smps.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
        psd_dataframe_lower_mass.iloc[data_smps.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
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


# Mean Lower Fidas per wd per u_star. For normalization we normalize first each timestep and then we calculate the normalized mean
# We remove the anthropogenic mode in the normalization
# u_star_law_modified,psd_dataframe_lower_wd_u_star, psd_dataframe_lower_mass_wd_u_star,psd_dataframe_lower_wd_u_star_avg_dlogd, se_psd_dataframe_lower_wd_u_star_avg_dlogd, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd, psd_dataframe_lower_mass_wd_u_star_avg_dlogd, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd=mean_fidas(
#    u_star_law,psd_dataframe_lower, psd_dataframe_lower_mass,F_diffusive_nb,F_diffusive_mass,sdir_avg15min,limits_sectors, dlogd,'',lower_limit_PSD_bin,upper_limit_PSD_bin,same_val_as_flux=False,cut_10microns=False,mean_norm_as_flux=False)

#################################FOR FIGURE ABOUT SMPS AND FIDAS ###################################
#Now we select only the samples from SMPS when there was SMPS data and fidas data at the same time
#We calculate the mean for each friction velocity interval
u_star_la_smps, psd_data_smps_wd_u_star,psd_data_smps_mass_wd_u_star, psd_data_smps_wd_u_star_avg_dlogd, se_psd_data_smps_wd_u_star_avg_dlogd, psd_data_smps_wd_u_star_avg_dlogd_norm_lim, se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_data_smps_wd_u_star_avg_dlogd, psd_data_smps_mass_wd_u_star_avg_dlogd, se_psd_data_smps_mass_wd_u_star_avg_dlogd, psd_data_smps_mass_wd_u_star_avg_dlogd_norm_lim,se_psd_data_smps_mass_wd_u_star_avg_dlogd_norm_lim,nb_samples_psd_data_smps_mass_wd_u_star_avg_dlogd= mean_fidas_iceland(
    u_star_law_iceland, data_smps_15avg, data_smps_mass_15avg, psd_dataframe_lower_15avg_iceland, sdir_avg15min_iceland,
    limits_sectors_iceland, dlogd_smps, '', 0, '', rang="morocco",same_val_as_flux=False,same_val_Fidas_and_smps = True, cut_10microns=False,
    mean_norm_as_flux=False)
#Now we select only the samples from FidasL when there was SMPS data and fidas data at the same time
#We calculate the mean for each friction velocity interval
u_star_la_fidas_smps, psd_dataframe_lower_wd_u_star,psd_dataframe_lower_mass_wd_u_star, psd_dataframe_lower_wd_u_star_avg_dlogd_smps, se_psd_dataframe_lower_wd_u_star_avg_dlogd_smps, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_smps, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_smps, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_smps, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_smps, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_smps, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_smps,se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_smps,nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_smps= mean_fidas_iceland(
    u_star_law_iceland, psd_dataframe_lower_15avg_iceland, psd_dataframe_lower_15avg_iceland_mass,data_smps_15avg, sdir_avg15min_iceland,
    limits_sectors_iceland, dlogd_iceland, '', 0, '',rang="morocco", same_val_as_flux=False,same_val_Fidas_and_smps = True, cut_10microns=False,
    mean_norm_as_flux=False)
#########################################################################################################


#################################FOR FIGURE ABOUT COMPARISON MOROCCO AND ICELAND ###################################
#Fidas mean in original size bin resolution
u_star_la_iceland, psd_dataframe_lower_wd_u_star_iceland,psd_dataframe_lower_mass_wd_u_star_iceland, psd_dataframe_lower_wd_u_star_avg_dlogd_iceland, se_psd_dataframe_lower_wd_u_star_avg_dlogd_iceland, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_iceland, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_iceland, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_iceland, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_iceland, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_iceland, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_iceland,se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_iceland,nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_iceland= mean_fidas_iceland(
    u_star_law_iceland, psd_dataframe_lower_15avg_iceland, psd_dataframe_lower_15avg_iceland_mass, data_smps_15avg, sdir_avg15min_iceland,
    limits_sectors_iceland, dlogd_iceland, '', lower_limit_PSD_bin_original_ice, upper_limit_PSD_bin_original_ice,rang="morocco", same_val_as_flux=False,same_val_Fidas_and_smps = False, cut_10microns=False,
    mean_norm_as_flux=False)

#Fidas mean in original size bin resolution. Normalization in common with Morocco
u_star_la_iceland, psd_dataframe_lower_wd_u_star_iceland_com,psd_dataframe_lower_mass_wd_u_star_iceland_com, psd_dataframe_lower_wd_u_star_avg_dlogd_iceland_com, se_psd_dataframe_lower_wd_u_star_avg_dlogd_iceland_com, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_iceland_com, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_iceland_com, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_iceland_com, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_iceland_com, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_iceland_com, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com,se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com,nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_iceland_com= mean_fidas_iceland(
    u_star_law_iceland, psd_dataframe_lower_15avg_iceland, psd_dataframe_lower_15avg_iceland_mass, data_smps_15avg, sdir_avg15min_iceland,
    limits_sectors_iceland, dlogd_iceland, '', lower_limit_PSD_bin=10, upper_limit_PSD_bin=51,rang="morocco", same_val_as_flux=False,same_val_Fidas_and_smps = False, cut_10microns=True,
    mean_norm_as_flux=False)

#Fidas mean in integrated size bin resolution
u_star_la_iceland, psd_dataframe_lower_wd_u_star_iceland_integ,psd_dataframe_lower_mass_wd_u_star_iceland_integ, psd_dataframe_lower_wd_u_star_avg_dlogd_iceland_integ, se_psd_dataframe_lower_wd_u_star_avg_dlogd_iceland_integ, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_iceland_integ, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_iceland_integ, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_iceland_integ, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_iceland_integ, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_iceland_integ, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_iceland_integ,se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_iceland_integ,nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_iceland_integ= mean_fidas_iceland(
    u_star_law_iceland, psd_dataframe_lower_aggregate_iceland, psd_dataframe_lower_mass_aggregate_iceland, data_smps_15avg, sdir_avg15min_iceland,
    limits_sectors_iceland, dlogd_iceland_integ, '', lower_limit_PSD_bin_integ_ice, upper_limit_PSD_bin_integ_ice,rang="morocco", same_val_as_flux=False,same_val_Fidas_and_smps = False, cut_10microns=False,
    mean_norm_as_flux=False)

#Fidas mean in integrated size bin resolution. Normalization in common with Morocco.
u_star_la_iceland, psd_dataframe_lower_wd_u_star_iceland_integ_com,psd_dataframe_lower_mass_wd_u_star_iceland_integ_com, psd_dataframe_lower_wd_u_star_avg_dlogd_iceland_integ_com, se_psd_dataframe_lower_wd_u_star_avg_dlogd_iceland_integ_com, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_iceland_integ_com, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_iceland_integ_com, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_iceland_integ_com, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_iceland_integ_com, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_iceland_integ_com, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_iceland_integ_com,se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_iceland_integ_com,nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_iceland_integ_com= mean_fidas_iceland(
    u_star_law_iceland, psd_dataframe_lower_aggregate_iceland, psd_dataframe_lower_mass_aggregate_iceland, data_smps_15avg, sdir_avg15min_iceland,
    limits_sectors_iceland, dlogd_iceland_integ, '', lower_limit_PSD_bin=2, upper_limit_PSD_bin=12,rang="morocco", same_val_as_flux=False,same_val_Fidas_and_smps = False, cut_10microns=True,
    mean_norm_as_flux=False)

#########################################################################################################


def plot_fidas_smps_western_nb_mass(psd_dataframe_lower_wd_u_star_avg_dlog,se_psd_dataframe_lower_wd_u_star_avg_dlog,
                                    psd_data_smps_wd_u_star_avg_dlog,
                                    se_psd_data_smps_wd_u_star_avg_dlog,
                                    psd_dataframe_lower_mass_wd_u_star_avg_dlog, se_psd_dataframe_lower_mass_wd_u_star_avg_dlog,
                                    psd_data_smps_mass_wd_u_star_avg_dlog,
                                    se_psd_data_smps_mass_wd_u_star_avg_dlog,
                                    nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd,
                                    nb_samples_psd_data_smps_wd_u_star_avg_dlogd,
                                    nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd,
                                    nb_samples_psd_data_smps_mass_wd_u_star_avg_dlogd,
                                    diameters,diameters_smps, u_star_law, path_folder, name):
    # title can be 'Upper fidas', 'Lower fidas' or 'Diffusive flux'
    # If we choose mean this means we use the intermediate value between the two ends of each size interval
    # if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    mean_log_diam = np.sqrt(diameters.diam_min * diameters.diam_max)
    # mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
    #            np.log(diameters.diam_max) - np.log(diameters.diam_min))
    # lab='dN/dlogd (# m⁻³)' or 'Norm. dN/dlogd' or 'dM/dlogd (μgm⁻³)' or 'Norm. dM/dlogd'
    # type_events can be 'haboobs' or 'regular' or 'all'
    psd_dataframe_lower_wd_u_star_avg_dlogd = copy.deepcopy(psd_dataframe_lower_wd_u_star_avg_dlog)
    se_psd_dataframe_lower_wd_u_star_avg_dlogd = copy.deepcopy(se_psd_dataframe_lower_wd_u_star_avg_dlog)
    psd_data_smps_wd_u_star_avg_dlogd = copy.deepcopy(psd_data_smps_wd_u_star_avg_dlog)
    se_psd_data_smps_wd_u_star_avg_dlogd = copy.deepcopy(se_psd_data_smps_wd_u_star_avg_dlog)

    psd_dataframe_lower_mass_wd_u_star_avg_dlogd = copy.deepcopy(psd_dataframe_lower_mass_wd_u_star_avg_dlog)
    se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd = copy.deepcopy(se_psd_dataframe_lower_mass_wd_u_star_avg_dlog)
    psd_data_smps_mass_wd_u_star_avg_dlogd = copy.deepcopy(psd_data_smps_mass_wd_u_star_avg_dlog)
    se_psd_data_smps_mass_wd_u_star_avg_dlogd = copy.deepcopy(se_psd_data_smps_mass_wd_u_star_avg_dlog)

    r=11
    psd_data_smps_wd_u_star_avg_dlogd[1].iloc[:, r:] = np.nan
    se_psd_data_smps_wd_u_star_avg_dlogd[1].iloc[:, r:] = np.nan

    psd_data_smps_mass_wd_u_star_avg_dlogd[1].iloc[:, r:] = np.nan
    se_psd_data_smps_mass_wd_u_star_avg_dlogd[1].iloc[:, r:] = np.nan

    labels_u_star_intervals = np.sort(u_star_law.intervals.unique())
    labels_u_star_intervals = labels_u_star_intervals[0:-1]


    lab_var_left = 'dN/dln$\mathregular{D_i}$ (# m⁻³)'
    colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
                  'black']
    lab_var_right=  'dM/dln$\mathregular{D_i}$ (μgm⁻³)'

    fig, ((ax1, ax2)) = plt.subplots(1, 2)
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd[1].shape[0]):
        #plot fidas in nb
        ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[1].iloc[j, :],
         markersize=10, color=colors_lab[j], label='data')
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
        ax1.plot(diameters_smps.diam_mean, psd_data_smps_wd_u_star_avg_dlogd[1].iloc[j, :],
             markersize=10, color=colors_lab[j])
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
        #plot fidas in nb
        ax2.plot(diameters.diam_mean, psd_dataframe_lower_mass_wd_u_star_avg_dlogd[1].iloc[j, :],
         markersize=10, color=colors_lab[j], label='data')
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
        # plot smps in nb
        ax2.plot(diameters_smps.diam_mean, psd_data_smps_mass_wd_u_star_avg_dlogd[1].iloc[j, :],
             markersize=10, color=colors_lab[j])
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
    #ax1.set_ylim(ymin_top, ymax_top)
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
    fig.text(0.17, 0.60, 'SMPS', fontsize=22,weight="bold")
    fig.text(0.37, 0.82, 'FidasL', fontsize=22,weight="bold")
    fig.text(0.57, 0.49, 'SMPS', fontsize=22,weight="bold")
    fig.text(0.72, 0.82, 'FidasL', fontsize=22,weight="bold")
    fig.tight_layout()
    fig.set_size_inches(20, 10)
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=200)



plot_fidas_smps_western_nb_mass(psd_dataframe_lower_wd_u_star_avg_dlogd_smps, se_psd_dataframe_lower_wd_u_star_avg_dlogd_smps,
                                psd_data_smps_wd_u_star_avg_dlogd,
                                se_psd_data_smps_wd_u_star_avg_dlogd,
                                psd_dataframe_lower_mass_wd_u_star_avg_dlogd_smps,
                                se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_smps,
                                psd_data_smps_mass_wd_u_star_avg_dlogd,
                                se_psd_data_smps_mass_wd_u_star_avg_dlogd,
                                nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_smps,
                                nb_samples_psd_data_smps_wd_u_star_avg_dlogd,
                                nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_smps,
                                nb_samples_psd_data_smps_mass_wd_u_star_avg_dlogd,
                                diameters_fidas_iceland, diameters_smps, u_star_la_smps, path_folder, 'Fidas&SMPS.png')


def mean_diff_flux_iceland(dlogd, sdir_avg15min, F_diffusive_n, F_diffusive_mas, lower_limit_PSD_bin,upper_limit_PSD_bin,upper_limit_PSD,rang,limits_sectors,
                   u_star_law, norm_as_fidas):
    # if norm_as_fidas=True we select only the PSD in which all the bins from 0.421 microns are positive
    # also, for normalization we normalize first each PSD and then we calculate the mean

    # In order to isolate the PSD of the haboob we change artificially the u* of 6/9 16:30h
    # but this does not have an effect on the other figures
    u_star_la = copy.deepcopy(u_star_law)

    # We create intervals of friction velocity
    if rang=="iceland":
        u_star_la['intervals'] = pd.cut(u_star_la.u_star_law,
                                        bins=[0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.92]).astype(str)
    else:
        u_star_la['intervals'] = pd.cut(u_star_la.u_star_law,
                                        bins=[0, 0.1, 0.2, 0.25, 0.3, 0.35, 0.43, 0.6, 0.92]).astype(str)

    def timestamps_friction_vel_intervals(u_star_law,range):
        #range can be "morocco" or "iceland"
        if rang=='iceland':
            index_0_005 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.0, 0.1]')[0], 0].index
            index_005_01 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.1, 0.2]')[0], 0].index
            index_01_015 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.2, 0.3]')[0], 0].index
            index_015_02 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.3, 0.4]')[0], 0].index
            index_020_025 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.4, 0.5]')[0], 0].index
            index_025_030 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.5, 0.6]')[0], 0].index
            index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.6, 0.7]')[0], 0].index
            index_035_043 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.7, 0.92]')[0], 0].index
        else:
            index_0_005 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.0, 0.1]')[0], 0].index
            index_005_01 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.1, 0.2]')[0], 0].index
            index_01_015 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.2, 0.25]')[0], 0].index
            index_015_02 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.25, 0.3]')[0], 0].index
            index_020_025 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.3, 0.35]')[0], 0].index
            index_025_030 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.35, 0.43]')[0], 0].index
            index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.43, 0.6]')[0], 0].index
            index_035_043 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.6, 0.92]')[0], 0].index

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

    if norm_as_fidas == True:
        # Diffusive flux per wind direction
        # We want to keep only the PSD which contains positive values in the whole PSD starting from 0.86 microns
        # from bin 2: 0.86-1.15 until bin 13: 20.53-27.38
        F_diffusive_nb.loc[
            F_diffusive_mass[(F_diffusive_mass.iloc[:, 2:14] <= 0).any(axis=1)].index] = np.nan
        F_diffusive_mass.loc[
            F_diffusive_nb[(F_diffusive_nb.iloc[:, 2:14] <= 0).any(axis=1)].index] = np.nan
        # we filter the rest of the negative values
        F_diffusive_nb.loc[
            F_diffusive_nb[(F_diffusive_nb.iloc[:, 2:14] <= 0).any(axis=1)].index] = np.nan
        F_diffusive_mass.loc[
            F_diffusive_mass[(F_diffusive_mass.iloc[:, 2:14] <= 0).any(axis=1)].index] = np.nan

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
    # F_diffusive_dlogd per wind direction and per u_star
    # F_diffusive_nb_wd_u_star_dlogd, F_diffusive_mass_wd_u_star_dlogd = psd_per_wind_direction_per_u_star_or_zeta(
    #    F_diffusive_nb_wd_dlogd, F_diffusive_mass_wd_dlogd, indexes_timestamps, limits_sectors)

    if norm_as_fidas == False:
        # We calculate the mean PSD of diffusive flux per wd and u_star taking into account all values in each bin
        F_diffusive_nb_wd_u_star_avg_dlogd, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_nb_wd_u_star_avg_dlogd, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd = flux_wd_u_star_or_zeta_avg(
            F_diffusive_nb_wd_u_star, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps, type_val,
            only_normalization=False, last_col=True, lower_limit_PSD=True, upper_limit_PSD=False)
        F_diffusive_mass_wd_u_star_avg_dlogd, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_mass_wd_u_star_avg_dlogd, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd = flux_wd_u_star_or_zeta_avg(
            F_diffusive_mass_wd_u_star, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps, type_val,
            only_normalization=False, last_col=True, lower_limit_PSD=True, upper_limit_PSD=False)
    else:

        # We first normalize each PSD per timestamp and then we do the mean and calculate the mean normalized PSD
        # Then we calculate the mean per wind direction and u_star normalizing with the finner mode and without it
        # but first we delete all the PSD in which the total amount of particles is negative
        # def filter_neg_val(F_diffusive_nb_wd_u_star):
        #    for i in range(len(F_diffusive_nb_wd_u_star)):
        #        for j in range(len(F_diffusive_nb_wd_u_star[i])):
        #            F_diffusive_nb_wd_u_star[i][j][F_diffusive_nb_wd_u_star[i][j].Cn < 0]=np.nan
        #    return F_diffusive_nb_wd_u_star

        # F_diffusive_nb_wd_u_star=filter_neg_val(F_diffusive_nb_wd_u_star)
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

#Mean diffusive flux in integrated size bin resolution. Normalization whole size range in Iceland removing the anthropogenic mode (0.86-42 microns)
u_star_la_ice,F_diffusive_nb_wd_u_star_iceland, F_diffusive_mass_wd_u_star_iceland, F_diffusive_nb_wd_u_star_avg_dlogd_iceland, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland, se_F_diffusive_nb_wd_u_star_avg_dlogd_iceland, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_iceland, F_diffusive_mass_wd_u_star_avg_dlogd_iceland, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland, se_F_diffusive_mass_wd_u_star_avg_dlogd_iceland, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_iceland = mean_diff_flux_iceland(
    dlogd_iceland_integ,sdir_avg15min_iceland, F_diffusive_nb_aggregate_iceland, F_diffusive_mass_aggregate_iceland, lower_limit_PSD_bin=2,upper_limit_PSD_bin=14,upper_limit_PSD=True,rang='iceland',limits_sectors=limits_sectors_iceland, u_star_law=u_star_law_iceland,
    norm_as_fidas=True)
#####Mean diffusive flux in integrated size bin resolution.  Normalization in common with Iceland size range
u_star_la_ice,F_diffusive_nb_wd_u_star_iceland_com, F_diffusive_mass_wd_u_star_iceland_com, F_diffusive_nb_wd_u_star_avg_dlogd_iceland_com, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com, se_F_diffusive_nb_wd_u_star_avg_dlogd_iceland_com, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_iceland_com, F_diffusive_mass_wd_u_star_avg_dlogd_iceland_com, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com, se_F_diffusive_mass_wd_u_star_avg_dlogd_iceland_com, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_iceland_com = mean_diff_flux_iceland(
    dlogd_iceland_integ,sdir_avg15min_iceland, F_diffusive_nb_aggregate_iceland, F_diffusive_mass_aggregate_iceland, lower_limit_PSD_bin=2,upper_limit_PSD_bin=12,upper_limit_PSD=True,rang='morocco',limits_sectors=limits_sectors_iceland, u_star_law=u_star_law_iceland,
    norm_as_fidas=True)


def plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm_iceland(title, lab_var_top, lab_var_bottom,
                                                                        range_friction_velocity,
                                                                        psd_dataframe_lower_wd_u_star_avg_dlog,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlog,
                                                                        psd_data_smps_wd_u_star_avg_dlog,
                                                                        se_psd_data_smps_wd_u_star_avg_dlog,
                                                                        psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
                                                                        psd_data_smps_wd_u_star_avg_dlogd_norm_lim,
                                                                        se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim,
                                                                        nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd,
                                                                        nb_samples_psd_data_smps_wd_u_star_avg_dlogd,
                                                                        lower_limit_PSD_bin, upper_limit_PSD_bin,
                                                                        diameters,diameters_smps, u_star_law, plot_smps,
                                                                        type_events, path_folder, name):
    # title can be 'Upper fidas', 'Lower fidas' or 'Diffusive flux'
    # If we choose mean this means we use the intermediate value between the two ends of each size interval
    # if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    mean_log_diam = np.sqrt(diameters.diam_min * diameters.diam_max)
    # mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
    #            np.log(diameters.diam_max) - np.log(diameters.diam_min))
    # lab='dN/dlogd (# m⁻³)' or 'Norm. dN/dlogd' or 'dM/dlogd (μgm⁻³)' or 'Norm. dM/dlogd'
    # type_events can be 'haboobs' or 'regular' or 'all'
    psd_dataframe_lower_wd_u_star_avg_dlogd = copy.deepcopy(psd_dataframe_lower_wd_u_star_avg_dlog)
    se_psd_dataframe_lower_wd_u_star_avg_dlogd = copy.deepcopy(se_psd_dataframe_lower_wd_u_star_avg_dlog)
    if plot_smps==True:
        psd_data_smps_wd_u_star_avg_dlogd = copy.deepcopy(psd_data_smps_wd_u_star_avg_dlog)
        se_psd_data_smps_wd_u_star_avg_dlogd = copy.deepcopy(se_psd_data_smps_wd_u_star_avg_dlog)

    if plot_smps == True:
        #t = 3
        r=11

    # if lab_var_top == 'dN/dlogd (# m⁻²s⁻¹)' or lab_var_top == 'dM/dlogd (μgm⁻²s⁻¹)':
    for s in range(len(psd_dataframe_lower_wd_u_star_avg_dlogd)):
        #psd_dataframe_lower_wd_u_star_avg_dlogd[s].iloc[:, 0:t] = np.nan
        #se_psd_dataframe_lower_wd_u_star_avg_dlogd[s].iloc[:, 0:t] = np.nan
        if plot_smps == True:
            psd_data_smps_wd_u_star_avg_dlogd[s].iloc[:, r:] = np.nan
            se_psd_data_smps_wd_u_star_avg_dlogd[s].iloc[:, r:] = np.nan

    if title == 'FidasL concentrations' or title == 'FidasU concentrations':
        labels_u_star_intervals = np.sort(u_star_law.intervals.unique())
        labels_u_star_intervals = labels_u_star_intervals[0:-1]
    else:
        # For Diffusive flux we only plot from friction vel >0.2m/s
        labels_u_star_intervals = np.sort(u_star_law.intervals.unique())
        labels_u_star_intervals = labels_u_star_intervals[0:-1]

    if lab_var_top == 'dN/dln$\mathregular{D_i}$ (# m⁻³)':
        # y_top0 = 0.46
        y_top0 = 0.464
        y_bottom0 = 0.31
        # y_bottom0 = 0.33
        x_left0 = 0.347
        x_right0 = 0.474
        x_left1 = 0.77
        x_right1 = 0.897
        if range_friction_velocity=='iceland':
            colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
                          'black']
        else:
            colors_lab = ['indigo', 'blue', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
                          'black']
        # marks=["-v","-D","-8","-s","-p","-^","-*","-d","-h","->"]
        ymin_top = 10 ** 1
        ymax_top = 9 * 10 ** 8
    elif lab_var_top == 'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)' or lab_var_top == 'd|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)':
        if title == 'Dry deposition flux':
            y_top0 = 0.464
            # y_bottom0 = 0.30
            y_bottom0 = 0.31
            x_left0 = 0.158  # 0.295
            x_right0 = 0.327  # 0.474
            x_left1 = 0.581  # 0.718
            x_right1 = 0.750  # 0.897
            ymax_top = 2 * 10 ** 8
        else:
            y_top0 = 0.464
            # y_bottom0 = 0.30
            y_bottom0 = 0.31
            x_left0 = 0.36
            x_right0 = 0.474
            x_left1 = 0.783
            x_right1 = 0.897
            ymax_top = 6 * 10 ** 7
        ymin_top = 10 ** 3
        if range_friction_velocity=='iceland':
            colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
                          'black']
        else:
            colors_lab = ['indigo', 'blue', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
                          'black']
        # ,'darkslategrey','black'
        # marks = ["-s","-p", "-^", "-*", "-d","-h", "->"]

    elif lab_var_top == 'dM/dln$\mathregular{D_i}$ (μgm⁻³)':
        y_top0 = 0.464
        y_bottom0 = 0.31
        x_left0 = 0.16
        x_right0 = 0.35
        x_left1 = 0.584
        x_right1 = 0.774
        ymin_top = 2 * 10 ** (-2)
        ymax_top = 5 * 10 ** (4)
        if range_friction_velocity=='iceland':
            colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
                          'black']
        else:
            colors_lab = ['indigo', 'blue', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
                          'black']
        # marks=["-v","-D","-8","-s","-p","-^","-*","-d","-h","->"]
    elif lab_var_top == 'd$\mathregular{F_m}$/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)' or lab_var_top == 'd|$\mathregular{F_{dep.m.}}$|/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)':
        if title == 'Dry deposition flux':
            y_top0 = 0.462
            y_bottom0 = 0.26
            x_left0 = 0.16
            x_right0 = 0.35
            x_left1 = 0.584
            x_right1 = 0.774
            ymin_top = 5 * 10 ** (-5)
            ymax_top = 1 * 10 ** (4)
        else:
            y_top0 = 0.462
            y_bottom0 = 0.26
            x_left0 = 0.16
            x_right0 = 0.35
            x_left1 = 0.584
            x_right1 = 0.774
            ymin_top = 10 ** (-3)
            ymax_top = 1 * 10 ** (4)

        if range_friction_velocity=='iceland':
            colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
                          'black']
        else:
            colors_lab = ['indigo', 'blue', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
                          'black']
        # ,'darkslategrey','black'
        # marks = ["-s","-p", "-^", "-*", "-d","-h", "->"]
    if lab_var_bottom == 'Norm. dN/dln$\mathregular{D_i}$' and (
            title == 'FidasU concentrations' or title == 'FidasL concentrations'):
        ymin_bottom = 5 * 10 ** (-4)
        ymax_bottom = 2
    elif lab_var_bottom == 'Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$' and title == 'Diffusive flux':
        ymin_bottom = 5 * 10 ** (-4)
        ymax_bottom = 0.88
    elif lab_var_bottom == 'Norm. d|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$' and title == 'Dry deposition flux':
        ymin_bottom = 10 ** (-2)
        ymax_bottom = 1.1
    elif lab_var_bottom == 'Norm. dM/dln$\mathregular{D_i}$' and (
            title == 'FidasU concentrations' or title == 'FidasL concentrations') and (upper_limit_PSD_bin == 27):
        ymin_bottom = 6 * 10 ** (-4)
        ymax_bottom = 1.05  # 0.75
    elif lab_var_bottom == 'Norm. dM/dln$\mathregular{D_i}$' and (
            title == 'FidasU concentrations' or title == 'FidasL concentrations'):
        ymin_bottom = 1 * 10 ** (-5)
        ymax_bottom = 0.9
    elif lab_var_bottom == 'Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$' and title == 'Diffusive flux':
        ymin_bottom = 1 * 10 ** (-4)
        ymax_bottom = 1.25
    elif lab_var_bottom == 'Norm. d|$\mathregular{F_{dep.m.}}$|/dln$\mathregular{D_i}$' and title == 'Dry deposition flux':
        ymin_bottom = 10 ** (-6)
        ymax_bottom = 1.6

    # titles_subplots = ['Wind Dir.: (≥330º - ≤360º) & (≥0º - <150º)','Wind Dir.: (≥150º - <330º) ',]
    titles_subplots = ['Eastern wind direction sector', 'Western wind direction sector', ]

    gs_top = plt.GridSpec(3, 2, hspace=0.07, height_ratios=[1.5, 0.1, 1.5])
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
    for i in range(1, -1, -1):
        if i == 1:
            ax1 = all_axes[0]
        else:
            ax1 = all_axes[1]
        for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd[i].shape[0]):
            if title == 'Dry deposition flux':
                if j == 0 or j == 1 or j == 2:
                    continue
                else:
                    ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], label='data',
                             markersize=10, color=colors_lab[j - 3])
                    if (title == 'Diffusive flux' and (
                            type_events == 'regular' or type_events == 'all')) or title == 'Dry deposition flux':
                        ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                                         psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] +
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], alpha=0.3,
                                         facecolor=colors_lab[j - 3])
                        ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                                         psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                                         where=((psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] -
                                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :]) > 0),
                                         alpha=0.3,
                                         facecolor=colors_lab[j - 3])
                        # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] -
                        #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                        #                 psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] +
                        #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], alpha=0.3,
                        #                 facecolor=colors_lab[j-3])
                        print(i)
                        print(j)
                        print(psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] -
                              se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :])

            if title == 'FidasU concentrations' or title == 'FidasL concentrations' or title == 'Diffusive flux':
                ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                         markersize=10, color=colors_lab[j], label='data')
                ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] +
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], alpha=0.3,
                                 facecolor=colors_lab[j])
                ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :]) > 0), alpha=0.3,
                                 facecolor=colors_lab[j])
                handles, labels = ax1.get_legend_handles_labels()
                if plot_smps == True:
                    ax1.plot(diameters_smps.diam_mean, psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :],
                             markersize=10, color=colors_lab[j])
                    ax1.fill_between(diameters_smps.diam_mean, psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :],
                                     psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :] +
                                     se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :], alpha=0.3,
                                     facecolor=colors_lab[j])
                    ax1.fill_between(diameters_smps.diam_mean, psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :],
                                     psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :] -
                                     se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :],
                                     where=((psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :] -
                                             se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :]) > 0), alpha=0.3,
                                     facecolor=colors_lab[j])
                # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] - se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] + se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], alpha=0.3, facecolor=colors_lab[j])
        labs_int = []
        for s, ind in enumerate(labels_u_star_intervals):
            if title == 'Dry deposition flux':
                labs_int.append(labels_u_star_intervals[s] + ',' + str(
                    nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[s + 3, 0]))
            else:
                labs_int.append(labels_u_star_intervals[s] + ',' + str(
                    nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[s, 0]))
        labs_int_reg = labs_int
        if lab_var_top == 'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)' or lab_var_top == 'dN/dln$\mathregular{D_i}$ (# m⁻³)' or lab_var_top == 'd|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)':
            if title == 'Dry deposition flux':
                loc_legend1 = 2
                loc_legend2 = 6
                box1 = (0.005, 0.845)
                box2 = (0.005, 0.915)
                ncol = 2
            else:
                loc_legend1 = 'lower left'
                loc_legend2 = 3
                box1 = (0.05, 0.1)
                box2 = (0.02, 0.02)
                ncol = 2
        else:
            if title == 'Dry deposition flux':
                loc_legend1 = 4
                loc_legend2 = 2
                box1 = (0.999, 0.01)
                box2 = (0.005, 0.999)
                ncol=2
            else:
                loc_legend1 = 'lower left'
                loc_legend2 = 4
                box1 = (0.01, 0.005)
                box2 = (0.99, 0.3)
                ncol=3
        legend1 = ax1.legend(handles,labs_int_reg,
                             title=' Friction velocity (ms⁻¹), nb samples',
                             title_fontsize=17, framealpha=1, frameon=True, fontsize=16, markerscale=1,
                             handletextpad=0.05, columnspacing=0.3, loc=loc_legend1, bbox_to_anchor=box1, ncol=ncol)

        # ax1.axvline(x=mean_log_diam[t], color='darkred',linestyle='dashed',linewidth=4, zorder=0)
        ax1.axvline(x=mean_log_diam[lower_limit_PSD_bin], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
        ax1.set_ylabel(lab_var_top, fontsize=22)
        ax1.set_ylim(ymin_top, ymax_top)
        if plot_smps == True:
            ax1.set_xlim(0.01, 43) #(0.01,43)
        else:
            ax1.set_xlim(0.18, 43)
        plt.rc('ytick', labelsize=20)
        plt.rc('xtick', labelsize=20)
        ax1.grid(b=True, which='major', color='k', linestyle='-')
        ax1.grid(b=True, which='minor', color='grey', linestyle='--')
        ax1.yaxis.set_minor_locator(AutoMinorLocator())
        ax1.set_xscale('log')
        ax1.set_yscale('log')
        # ax1.title.set_text(titles_subplots[i])
        ax1.set_title(titles_subplots[i], fontsize=22)
        ax1.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=22)

    # Bottom subplots
    for i in range(3, 1, -1):
        if i == 3:
            ax1 = all_axes[2]
        else:
            ax1 = all_axes[3]
        for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2][i].shape[0]):
            if title == 'Dry deposition flux':
                if j == 0 or j == 1 or j == 2:
                    continue
                else:
                    ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                             markersize=10, color=colors_lab[j - 3])
                    if (title == 'Diffusive flux' and (
                            type_events == 'regular' or type_events == 'all')) or title == 'Dry deposition flux':
                        ax1.fill_between(diameters.diam_mean,
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] +
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                                         alpha=0.3, facecolor=colors_lab[j - 3])
                        ax1.fill_between(diameters.diam_mean,
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                                         where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] -
                                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j,
                                                 :]) > 0),
                                         alpha=0.3, facecolor=colors_lab[j - 3])
                        # ax1.fill_between(diameters.diam_mean,
                        #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] -
                        #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                        #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] +
                        #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                        #                 alpha=0.3, facecolor=colors_lab[j-3])

            if title == 'FidasU concentrations' or title == 'FidasL concentrations' or title == 'Diffusive flux':
                ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                         markersize=10, color=colors_lab[j])
                ax1.fill_between(diameters.diam_mean,
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] +
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :], alpha=0.3,
                                 facecolor=colors_lab[j])
                ax1.fill_between(diameters.diam_mean,
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :], where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j,:] -se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j,:]) > 0),alpha=0.3, facecolor=colors_lab[j])
                if plot_smps == True:
                    ax1.plot(diameters_smps.diam_mean, psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                             markersize=10, color=colors_lab[j])
                    ax1.fill_between(diameters_smps.diam_mean,
                                     psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                                     psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] +
                                     se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :], alpha=0.3,
                                     facecolor=colors_lab[j])
                    ax1.fill_between(diameters_smps.diam_mean,
                                     psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                                     psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] -
                                     se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :], where=((psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j,:] -se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j,:]) > 0),alpha=0.3, facecolor=colors_lab[j])
                # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :] - se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :], psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :] + se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :], alpha=0.3, facecolor=colors_lab[j])
        ax1.set_ylabel(lab_var_bottom, fontsize=22)
        ax1.set_ylim(ymin_bottom, ymax_bottom)
        if plot_smps == True:
            ax1.set_xlim(0.01, 43) #(0.01,43)
        else:
            ax1.set_xlim(0.18, 43)
        plt.rc('ytick', labelsize=20)
        plt.rc('xtick', labelsize=20)
        ax1.grid(b=True, which='major', color='k', linestyle='-')
        ax1.grid(b=True, which='minor', color='grey', linestyle='--')
        ax1.yaxis.set_minor_locator(AutoMinorLocator())
        ax1.set_xscale('log')
        # ax1.set_yscale('log')
        ax1.set_title(titles_subplots[i - 2], fontsize=22)

        ax1.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=22)
        # ax1.legend(labs_int, title='Friction velocity (m/s), nb samples',title_fontsize=16,framealpha=1, frameon=True, fontsize=16, markerscale=4,
        #               handletextpad=0.1,loc='lower left', ncol=2)

    # Extra subplots
    for i in range(1, -1, -1):
        if i == 1:
            ax1 = extra_axes[0]
        else:
            ax1 = extra_axes[1]
        for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].shape[0]):
            if title == 'Dry deposition flux':
                if j == 0 or j == 1 or j == 2:
                    continue
                else:
                    ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                             markersize=4, color=colors_lab[j - 3])
                    if (title == 'Diffusive flux' and (
                            type_events == 'regular' or type_events == 'all')) or title == 'Dry deposition flux':
                        ax1.fill_between(diameters.diam_mean,
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] +
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                         alpha=0.3, facecolor=colors_lab[j - 3])
                        ax1.fill_between(diameters.diam_mean,
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                         where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j,
                                                 :]) > 0),
                                         alpha=0.3, facecolor=colors_lab[j - 3])

                        # ax1.fill_between(diameters.diam_mean,
                        #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                        #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                        #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] +
                        #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                        #                 alpha=0.3, facecolor=colors_lab[j-3])
            if title == 'FidasU concentrations' or title == 'FidasL concentrations' or title == 'Diffusive flux':
                ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                         markersize=4, color=colors_lab[j])
                ax1.fill_between(diameters.diam_mean,
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] +
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                 alpha=0.3, facecolor=colors_lab[j])
                ax1.fill_between(diameters.diam_mean,
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :]) > 0),
                                 alpha=0.3, facecolor=colors_lab[j])
                if plot_smps == True:
                    ax1.plot(diameters_smps.diam_mean, psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                             markersize=4, color=colors_lab[j])
                    ax1.fill_between(diameters_smps.diam_mean,
                                     psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                     psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] +
                                     se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                     alpha=0.3, facecolor=colors_lab[j])
                    ax1.fill_between(diameters_smps.diam_mean,
                                     psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                     psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                                     se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                     where=((psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                                             se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :]) > 0),
                                     alpha=0.3, facecolor=colors_lab[j])
                # ax1.fill_between(diameters.diam_mean,
                #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] +
                #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                #                 alpha=0.3, facecolor=colors_lab[j])
       # ax1.set_ylabel(lab_var_bottom, fontsize=20)
        ax1.set_ylim(ymin_bottom, ymax_bottom)

        if plot_smps == True:
            ax1.set_xlim(0.01, 43) #(0.01,43)
        else:
            ax1.set_xlim(0.18, 43)
        plt.rc('ytick', labelsize=20)
        plt.rc('xtick', labelsize=20)
        ax1.grid(b=True, which='major', color='k', linestyle='-')
        ax1.grid(b=True, which='minor', color='grey', linestyle='--')
        ax1.yaxis.set_minor_locator(AutoMinorLocator())
        ax1.set_xscale('log')
        ax1.set_yscale('log')

    fig.text(0.09, 0.89, '(a)', fontsize=22)
    fig.text(0.51, 0.89, '(b)', fontsize=22)
    fig.text(0.09, 0.48, '(c)', fontsize=22)
    fig.text(0.51, 0.48, '(d)', fontsize=22)
    fig.suptitle(title, fontsize=26, y=0.92)
    fig.tight_layout()
    fig.set_size_inches(21, 29.7)
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=200)


plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm_iceland('FidasL concentrations',
                                                                    'dN/dln$\mathregular{D_i}$ (# m⁻³)',
                                                                    'Norm. dN/dln$\mathregular{D_i}$',
                                                                    'iceland',
                                                                    psd_dataframe_lower_wd_u_star_avg_dlogd_iceland,
                                                                    se_psd_dataframe_lower_wd_u_star_avg_dlogd_iceland,
                                                                    "",
                                                                    "",
                                                                    psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_iceland,
                                                                    se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_iceland,
                                                                    "",
                                                                    "",
                                                                    nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_iceland,
                                                                    "",
                                                                    lower_limit_PSD_bin_original_ice, 0,
                                                                    diameters_fidas_iceland,"",
                                                                    u_star_la_iceland, False, 'all',
                                                                    path_folder,
                                                                    'FidasL_Iceland_dN.png')


plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm_iceland('FidasL concentrations',
                                                                    'dN/dln$\mathregular{D_i}$ (# m⁻³)',
                                                                    'Norm. dN/dln$\mathregular{D_i}$',
                                                                    'morocco',
                                                                    psd_dataframe_lower_wd_u_star_avg_dlogd_iceland,
                                                                    se_psd_dataframe_lower_wd_u_star_avg_dlogd_iceland,
                                                                    "",
                                                                    "",
                                                                    psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_iceland,
                                                                    se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_iceland,
                                                                    "",
                                                                    "",
                                                                    nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_iceland,
                                                                    "",
                                                                    lower_limit_PSD_bin_original_ice, 0,
                                                                    diameters_fidas_iceland,"",
                                                                    u_star_la_iceland, False, 'all',
                                                                    path_folder,
                                                                    'FidasL_Iceland_dN_u*intervals_as_morocco.png')


plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm_iceland('FidasL concentrations',
                                                                    'dM/dln$\mathregular{D_i}$ (μgm⁻³)',
                                                                    'Norm. dM/dln$\mathregular{D_i}$',
                                                                    'iceland',
                                                                    psd_dataframe_lower_mass_wd_u_star_avg_dlogd_iceland,
                                                                    se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_iceland,
                                                                    "",
                                                                    "",
                                                                    psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_iceland,
                                                                    se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_iceland,
                                                                    "",
                                                                    "",
                                                                    nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_iceland,
                                                                    "",
                                                                    lower_limit_PSD_bin_original_ice, 0, diameters_fidas_iceland,"",
                                                                    u_star_la_iceland, False, 'all',
                                                                    path_folder,
                                                                    'FidasL_Iceland_dM_original_resolution.png')

plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm_iceland('FidasL concentrations',
                                                                    'dM/dln$\mathregular{D_i}$ (μgm⁻³)',
                                                                    'Norm. dM/dln$\mathregular{D_i}$',
                                                                    'iceland',
                                                                    psd_dataframe_lower_mass_wd_u_star_avg_dlogd_iceland_integ,
                                                                    se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_iceland_integ,
                                                                    "",
                                                                    "",
                                                                    psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_iceland_integ,
                                                                    se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_iceland_integ,
                                                                    "",
                                                                    "",
                                                                    nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_iceland_integ,
                                                                    "",
                                                                    lower_limit_PSD_bin_integ_ice, 0, diameters_aggreg_iceland,"",
                                                                    u_star_la_iceland, False, 'all',
                                                                    path_folder,
                                                                    'FidasL_Iceland_dM_integrated_resolution.png')

plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm_iceland('FidasL concentrations',
                                                                    'dM/dln$\mathregular{D_i}$ (μgm⁻³)',
                                                                    'Norm. dM/dln$\mathregular{D_i}$',
                                                                    'morocco',
                                                                    psd_dataframe_lower_mass_wd_u_star_avg_dlogd_iceland_integ,
                                                                    se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_iceland_integ,
                                                                    "",
                                                                    "",
                                                                    psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_iceland_integ,
                                                                    se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_iceland_integ,
                                                                    "",
                                                                    "",
                                                                    nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_iceland_integ,
                                                                    "",
                                                                    lower_limit_PSD_bin_integ_ice, 0, diameters_aggreg_iceland,"",
                                                                    u_star_la_iceland, False, 'all',
                                                                    path_folder,
                                                                    'FidasL_Iceland_dM_integrated_resolution_u*intervals_as_morocco.png')

plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm_iceland('Diffusive flux',
                                                                    'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)',
                                                                    'Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$',
                                                                    'iceland',
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_iceland,
                                                                    se_F_diffusive_nb_wd_u_star_avg_dlogd_iceland,
                                                                    "",
                                                                    "",
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland,
                                                                    se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland,
                                                                    "",
                                                                    "",
                                                                    nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_iceland,
                                                                    "",
                                                                    lower_limit_PSD_bin_integ_ice, 0,
                                                                    diameters_aggreg_iceland,"",
                                                                    u_star_la_ice, False, 'all',
                                                                    path_folder,
                                                                    'diff_flux_Iceland_dN.png')

plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm_iceland('Diffusive flux',
                                                                    'd$\mathregular{F_m}$/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)',
                                                                    'Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$',
                                                                    'iceland',
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd_iceland,
                                                                    se_F_diffusive_mass_wd_u_star_avg_dlogd_iceland,
                                                                    "",
                                                                    "",
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland,
                                                                    se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland,
                                                                    "",
                                                                    "",
                                                                    nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_iceland,
                                                                    "",
                                                                    lower_limit_PSD_bin_integ_ice, 0,
                                                                    diameters_aggreg_iceland,"",
                                                                    u_star_la_ice, False, 'all',
                                                                    path_folder,
                                                                    'diff_flux_Iceland_dM.png')


#####Comparison between Iceland and Morocco
# Common range in the integrated size bin: 0.48-15.39 microns
#In the following function psd_dataframe_lower_wd_u_star_avg_dlog corresponds to fidas data from Morocco
# and psd_data_smps_wd_u_star_avg_dlog to fidas data from Iceland (although the name is wrong!!!! I have reused part of a previous function)
def morocco_vs_iceland_PSDs_for_different_u_star(title, lab_var_top, lab_var_bottom,
                                                                        psd_dataframe_lower_wd_u_star_avg_dlog,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlog,
                                                                        psd_data_smps_wd_u_star_avg_dlog,
                                                                        se_psd_data_smps_wd_u_star_avg_dlog,
                                                                        psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
                                                                        psd_data_smps_wd_u_star_avg_dlogd_norm_lim,
                                                                        se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim,
                                                                        nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd,
                                                                        nb_samples_psd_data_smps_wd_u_star_avg_dlogd,
                                                                        diameters,diameters_smps, u_star_law,
                                                                        type_events, path_folder, name):
    # title can be 'Upper fidas', 'Lower fidas' or 'Diffusive flux'
    # If we choose mean this means we use the intermediate value between the two ends of each size interval
    # if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    mean_log_diam = np.sqrt(diameters.diam_min * diameters.diam_max)
    # mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
    #            np.log(diameters.diam_max) - np.log(diameters.diam_min))
    # lab='dN/dlogd (# m⁻³)' or 'Norm. dN/dlogd' or 'dM/dlogd (μgm⁻³)' or 'Norm. dM/dlogd'
    # type_events can be 'haboobs' or 'regular' or 'all'
    psd_dataframe_lower_wd_u_star_avg_dlogd = copy.deepcopy(psd_dataframe_lower_wd_u_star_avg_dlog)
    se_psd_dataframe_lower_wd_u_star_avg_dlogd = copy.deepcopy(se_psd_dataframe_lower_wd_u_star_avg_dlog)
    psd_data_smps_wd_u_star_avg_dlogd = copy.deepcopy(psd_data_smps_wd_u_star_avg_dlog)
    se_psd_data_smps_wd_u_star_avg_dlogd = copy.deepcopy(se_psd_data_smps_wd_u_star_avg_dlog)

    psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim=copy.deepcopy(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim)
    se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim=copy.deepcopy(se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim)
    psd_data_smps_wd_u_star_avg_dlogd_norm_lim=copy.deepcopy(psd_data_smps_wd_u_star_avg_dlogd_norm_lim)
    se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim=copy.deepcopy(se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim)

    nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd=copy.deepcopy(nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd)
    nb_samples_psd_data_smps_wd_u_star_avg_dlogd=copy.deepcopy(nb_samples_psd_data_smps_wd_u_star_avg_dlogd)

    #For comparing Iceland and Morocco I only select the common ranges in u*
    # this means: [0.2-0.25], [0.25-0.3]. [0.3-0.35], [0.35-0.43] m/s
    # In Fidas data from Morocco this means rows [4:8]. Also in Morocco data we have to remove the first bins in which it is not efficient
    # In Fidas data from Iceland this means rows [2:6]. In Iceland data these values are already removed.
    if psd_dataframe_lower_wd_u_star_avg_dlogd[0].shape[1]>60: #this means when we use the original size bin resolution
        t=3
    else: #when we use the integrated size bin resolution
        t=1

    for m in range(len(psd_dataframe_lower_wd_u_star_avg_dlogd)):
        psd_dataframe_lower_wd_u_star_avg_dlogd[m] = psd_dataframe_lower_wd_u_star_avg_dlogd[m].iloc[4:8,:]
        psd_dataframe_lower_wd_u_star_avg_dlogd[m].iloc[:, 0:t] = np.nan
        se_psd_dataframe_lower_wd_u_star_avg_dlogd[m] = se_psd_dataframe_lower_wd_u_star_avg_dlogd[m].iloc[4:8, :]
        se_psd_dataframe_lower_wd_u_star_avg_dlogd[m].iloc[:, 0:t] = np.nan
        psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[m]= psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[m].iloc[4:8, :]
        se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[m] = se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[m].iloc[4:8, :]
        nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd[m] = nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd[m].iloc[4:8, :]

        psd_data_smps_wd_u_star_avg_dlogd[m] = psd_data_smps_wd_u_star_avg_dlogd[m].iloc[2:6, :]
        se_psd_data_smps_wd_u_star_avg_dlogd[m] = se_psd_data_smps_wd_u_star_avg_dlogd[m].iloc[2:6, :]
        psd_data_smps_wd_u_star_avg_dlogd_norm_lim[m] = psd_data_smps_wd_u_star_avg_dlogd_norm_lim[m].iloc[2:6, :]
        se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[m] = se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[m].iloc[2:6, :]
        nb_samples_psd_data_smps_wd_u_star_avg_dlogd[m] = nb_samples_psd_data_smps_wd_u_star_avg_dlogd[m].iloc[2:6, :]

    labels_u_star_intervals = np.sort(u_star_la.intervals.unique())[4:8] #For comparing Iceland and Morocco I only select the common ranges in u*

    if lab_var_top == 'dN/dln$\mathregular{D_i}$ (# m⁻³)':
        # y_top0 = 0.46
        y_top0 = 0.464
        y_bottom0 = 0.31
        # y_bottom0 = 0.33
        x_left0 = 0.347
        x_right0 = 0.474
        x_left1 = 0.77
        x_right1 = 0.897
        colors_lab = ['gold', 'darkorange', 'red', 'brown']
        # marks=["-v","-D","-8","-s","-p","-^","-*","-d","-h","->"]
        ymin_top = 10 ** 1
        ymax_top = 9 * 10 ** 8
    elif lab_var_top == 'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)' or lab_var_top == 'd|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)':
        if title == 'Dry deposition flux':
            y_top0 = 0.464
            # y_bottom0 = 0.30
            y_bottom0 = 0.31
            x_left0 = 0.158  # 0.295
            x_right0 = 0.327  # 0.474
            x_left1 = 0.581  # 0.718
            x_right1 = 0.750  # 0.897
            ymax_top = 2 * 10 ** 8
        else:
            y_top0 = 0.464
            # y_bottom0 = 0.30
            y_bottom0 = 0.31
            x_left0 = 0.35
            x_right0 = 0.474
            x_left1 = 0.773
            x_right1 = 0.897
            ymax_top = 6 * 10 ** 7
        ymin_top = 10 ** 3
        colors_lab = ['gold', 'darkorange', 'red', 'brown']
        # ,'darkslategrey','black'
        # marks = ["-s","-p", "-^", "-*", "-d","-h", "->"]

    elif lab_var_top == 'dM/dln$\mathregular{D_i}$ (μgm⁻³)':
        y_top0 = 0.464
        y_bottom0 = 0.31
        x_left0 = 0.16
        x_right0 = 0.35
        x_left1 = 0.584
        x_right1 = 0.774
        ymin_top = 2 * 10 ** (-2)
        ymax_top = 5 * 10 ** (4)
        colors_lab = ['gold', 'darkorange', 'red', 'brown']
        # marks=["-v","-D","-8","-s","-p","-^","-*","-d","-h","->"]
    elif lab_var_top == 'd$\mathregular{F_m}$/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)' or lab_var_top == 'd|$\mathregular{F_{dep.m.}}$|/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)':
        if title == 'Dry deposition flux':
            y_top0 = 0.462
            y_bottom0 = 0.26
            x_left0 = 0.16
            x_right0 = 0.35
            x_left1 = 0.584
            x_right1 = 0.774
            ymin_top = 5 * 10 ** (-5)
            ymax_top = 1 * 10 ** (4)
        else:
            y_top0 = 0.462
            y_bottom0 = 0.26
            x_left0 = 0.16
            x_right0 = 0.32
            x_left1 = 0.584
            x_right1 = 0.744
            ymin_top = 10 ** (-3)
            ymax_top = 1 * 10 ** (4)

        colors_lab = ['gold', 'darkorange', 'red', 'brown']
        # ,'darkslategrey','black'
        # marks = ["-s","-p", "-^", "-*", "-d","-h", "->"]
    if lab_var_bottom == 'Norm. dN/dln$\mathregular{D_i}$' and (
            title == 'FidasU concentrations' or title == 'FidasL concentrations'):
        ymin_bottom = 5 * 10 ** (-4)
        ymax_bottom = 2
    elif lab_var_bottom == 'Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$' and title == 'Diffusive flux':
        ymin_bottom = 5 * 10 ** (-4)
        ymax_bottom = 0.88
    elif lab_var_bottom == 'Norm. d|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$' and title == 'Dry deposition flux':
        ymin_bottom = 10 ** (-2)
        ymax_bottom = 1.1
    elif lab_var_bottom == 'Norm. dM/dln$\mathregular{D_i}$' and (
            title == 'FidasU concentrations' or title == 'FidasL concentrations'):
        ymin_bottom = 1 * 10 ** (-5)
        ymax_bottom = 1.3#0.9
    elif lab_var_bottom == 'Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$' and title == 'Diffusive flux':
        ymin_bottom = 1 * 10 ** (-4)
        ymax_bottom = 1.5
    elif lab_var_bottom == 'Norm. d|$\mathregular{F_{dep.m.}}$|/dln$\mathregular{D_i}$' and title == 'Dry deposition flux':
        ymin_bottom = 10 ** (-6)
        ymax_bottom = 1.6

    # titles_subplots = ['Wind Dir.: (≥330º - ≤360º) & (≥0º - <150º)','Wind Dir.: (≥150º - <330º) ',]
    titles_subplots = ['Eastern wind direction sector', 'Western wind direction sector', ]

    gs_top = plt.GridSpec(3, 2, hspace=0.07, height_ratios=[1.5, 0.1, 1.5])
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
    for i in range(1, -1, -1):
        if i == 1:
            ax1 = all_axes[0]
        else:
            ax1 = all_axes[1]
        for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd[i].shape[0]):
            if title == 'Dry deposition flux':
                if j == 0 or j == 1 or j == 2:
                    continue
                else:
                    ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], label='data',
                             markersize=10, color=colors_lab[j - 3])
                    if (title == 'Diffusive flux' and (
                            type_events == 'regular' or type_events == 'all')) or title == 'Dry deposition flux':
                        ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                                         psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] +
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], alpha=0.3,
                                         facecolor=colors_lab[j - 3])
                        ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                                         psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                                         where=((psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] -
                                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :]) > 0),
                                         alpha=0.3,
                                         facecolor=colors_lab[j - 3])
            if title == 'FidasU concentrations' or title == 'FidasL concentrations' or title == 'Diffusive flux':
                ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],'-s',
                         markersize=10, color=colors_lab[j], label='data')
                ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] +
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], alpha=0.3,
                                 facecolor=colors_lab[j])
                ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :]) > 0), alpha=0.3,
                                 facecolor=colors_lab[j])

        labs_int = []
        for s, ind in enumerate(labels_u_star_intervals):
            if title == 'Dry deposition flux':
                labs_int.append(labels_u_star_intervals[s] + ',' + str(
                    nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[s + 3, 0]))
            else:
                labs_int.append(labels_u_star_intervals[s] + ',' + str(
                    nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[s, 0]))
        labs_int_reg = labs_int

        for j in range(psd_data_smps_wd_u_star_avg_dlogd[i].shape[0]):
            ax1.plot(diameters_smps.diam_mean, psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :],'-^',
                     markersize=10, color=colors_lab[j], label='data')
            ax1.fill_between(diameters_smps.diam_mean, psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :],
                             psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :] +
                             se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :], alpha=0.3,
                             facecolor=colors_lab[j])
            ax1.fill_between(diameters_smps.diam_mean, psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :],
                             psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :] -
                             se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :],
                             where=((psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :] -
                                     se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :]) > 0), alpha=0.3,
                             facecolor=colors_lab[j])
                # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] - se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] + se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], alpha=0.3, facecolor=colors_lab[j])
        handles, labels = ax1.get_legend_handles_labels()
        handles = handles[-4:]
        print(handles)
        labs_int = []
        for s, ind in enumerate(labels_u_star_intervals):
            if title == 'Dry deposition flux':
                labs_int.append(labels_u_star_intervals[s] + ',' + str(
                    nb_samples_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[s + 3, 0]))
            else:
                labs_int.append(labels_u_star_intervals[s] + ',' + str(
                    nb_samples_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[s, 0]))


        if lab_var_top == 'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)' or lab_var_top == 'dN/dln$\mathregular{D_i}$ (# m⁻³)' or lab_var_top == 'd|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)':
            if title == 'Dry deposition flux':
                loc_legend1 = 2
                loc_legend2 = 6
                box1 = (0.005, 0.845)
                box2 = (0.005, 0.915)
                ncol = 2
            else:
                loc_legend1 = 'lower left'
                loc_legend2 = 'lower left'
                box1 = (0.01, 0.05)
                box2 = (0.01, 0.2)
                ncol = 2
        else:
            if title == 'Dry deposition flux':
                loc_legend1 = 4
                loc_legend2 = 2
                box1 = (0.999, 0.01)
                box2 = (0.005, 0.999)
                ncol=2
            else:
                loc_legend1 = 'lower right'
                loc_legend2 = 'lower right'
                box1 = (0.1, 0.05)
                box2 = (0.1, 0.22)
                ncol=3
        legend1 = ax1.legend(labs_int_reg,
                             title='               Moroccan campaign \n Friction velocity (ms⁻¹), nb samples',
                             title_fontsize=17, framealpha=1, frameon=True, fontsize=16, markerscale=1,
                             handletextpad=0.05, columnspacing=0.3, loc=loc_legend1, bbox_to_anchor=box1, ncol=2)
        legend2 = ax1.legend(handles, labs_int,
                             title='               Icelandic campaign \n Friction velocity (ms⁻¹), nb samples',
                             title_fontsize=17, framealpha=1, frameon=True, fontsize=16, markerscale=1,
                             handletextpad=0.05, columnspacing=0.3, loc=loc_legend2, bbox_to_anchor=box2, ncol=2)
        ax1.add_artist(legend1)

        # ax1.axvline(x=mean_log_diam[t], color='darkred',linestyle='dashed',linewidth=4, zorder=0)
        #ax1.axvline(x=mean_log_diam[lower_limit_PSD_bin], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
        ax1.set_ylabel(lab_var_top, fontsize=22)
        ax1.set_ylim(ymin_top, ymax_top)
        ax1.set_xlim(0.18, 43)
        plt.rc('ytick', labelsize=20)
        plt.rc('xtick', labelsize=20)
        ax1.grid(b=True, which='major', color='k', linestyle='-')
        ax1.grid(b=True, which='minor', color='grey', linestyle='--')
        ax1.yaxis.set_minor_locator(AutoMinorLocator())
        ax1.set_xscale('log')
        ax1.set_yscale('log')
        # ax1.title.set_text(titles_subplots[i])
        ax1.set_title(titles_subplots[i], fontsize=22)
        ax1.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=22)

    # Bottom subplots
    for i in range(3, 1, -1):
        if i == 3:
            ax1 = all_axes[2]
        else:
            ax1 = all_axes[3]
        for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2][i].shape[0]):
            if title == 'Dry deposition flux':
                if j == 0 or j == 1 or j == 2:
                    continue
                else:
                    ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                             markersize=10, color=colors_lab[j - 3])
                    if (title == 'Diffusive flux' and (
                            type_events == 'regular' or type_events == 'all')) or title == 'Dry deposition flux':
                        ax1.fill_between(diameters.diam_mean,
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] +
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                                         alpha=0.3, facecolor=colors_lab[j - 3])
                        ax1.fill_between(diameters.diam_mean,
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                                         where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] -
                                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j,
                                                 :]) > 0),
                                         alpha=0.3, facecolor=colors_lab[j - 3])
                        # ax1.fill_between(diameters.diam_mean,
                        #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] -
                        #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                        #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] +
                        #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                        #                 alpha=0.3, facecolor=colors_lab[j-3])

            if title == 'FidasU concentrations' or title == 'FidasL concentrations' or title == 'Diffusive flux':
                ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                         '-s',markersize=10, color=colors_lab[j])
                ax1.fill_between(diameters.diam_mean,
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] +
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :], alpha=0.3,
                                 facecolor=colors_lab[j])
                ax1.fill_between(diameters.diam_mean,
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :], where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j,:] -se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j,:]) > 0),alpha=0.3, facecolor=colors_lab[j])
                ax1.plot(diameters_smps.diam_mean, psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                         '-^',markersize=10, color=colors_lab[j])
                ax1.fill_between(diameters_smps.diam_mean,
                                 psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                                 psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] +
                                 se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :], alpha=0.3,
                                 facecolor=colors_lab[j])
                ax1.fill_between(diameters_smps.diam_mean,
                                 psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                                 psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] -
                                 se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :], where=((psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j,:] -se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j,:]) > 0),alpha=0.3, facecolor=colors_lab[j])
                # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :] - se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :], psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :] + se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :], alpha=0.3, facecolor=colors_lab[j])
        ax1.set_ylabel(lab_var_bottom, fontsize=22)
        ax1.set_ylim(ymin_bottom, ymax_bottom)
        ax1.set_xlim(0.18, 43)
        plt.rc('ytick', labelsize=20)
        plt.rc('xtick', labelsize=20)
        ax1.grid(b=True, which='major', color='k', linestyle='-')
        ax1.grid(b=True, which='minor', color='grey', linestyle='--')
        ax1.yaxis.set_minor_locator(AutoMinorLocator())
        ax1.set_xscale('log')
        # ax1.set_yscale('log')
        ax1.set_title(titles_subplots[i - 2], fontsize=22)

        ax1.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=22)
        # ax1.legend(labs_int, title='Friction velocity (m/s), nb samples',title_fontsize=16,framealpha=1, frameon=True, fontsize=16, markerscale=4,
        #               handletextpad=0.1,loc='lower left', ncol=2)

    # Extra subplots
    for i in range(1, -1, -1):
        if i == 1:
            ax1 = extra_axes[0]
        else:
            ax1 = extra_axes[1]
        for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].shape[0]):
            if title == 'Dry deposition flux':
                if j == 0 or j == 1 or j == 2:
                    continue
                else:
                    ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                             markersize=4, color=colors_lab[j - 3])
                    if (title == 'Diffusive flux' and (
                            type_events == 'regular' or type_events == 'all')) or title == 'Dry deposition flux':
                        ax1.fill_between(diameters.diam_mean,
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] +
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                         alpha=0.3, facecolor=colors_lab[j - 3])
                        ax1.fill_between(diameters.diam_mean,
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                         where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j,
                                                 :]) > 0),
                                         alpha=0.3, facecolor=colors_lab[j - 3])

                        # ax1.fill_between(diameters.diam_mean,
                        #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                        #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                        #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] +
                        #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                        #                 alpha=0.3, facecolor=colors_lab[j-3])
            if title == 'FidasU concentrations' or title == 'FidasL concentrations' or title == 'Diffusive flux':
                ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                         '-s',markersize=4, color=colors_lab[j])
                ax1.fill_between(diameters.diam_mean,
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] +
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                 alpha=0.3, facecolor=colors_lab[j])
                ax1.fill_between(diameters.diam_mean,
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :]) > 0),
                                 alpha=0.3, facecolor=colors_lab[j])
                ax1.plot(diameters_smps.diam_mean, psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                         '-^',markersize=4, color=colors_lab[j])
                ax1.fill_between(diameters_smps.diam_mean,
                                 psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                 psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] +
                                 se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                 alpha=0.3, facecolor=colors_lab[j])
                ax1.fill_between(diameters_smps.diam_mean,
                                 psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                 psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                                 se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                 where=((psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                                         se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :]) > 0),
                                 alpha=0.3, facecolor=colors_lab[j])
                # ax1.fill_between(diameters.diam_mean,
                #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] +
                #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                #                 alpha=0.3, facecolor=colors_lab[j])
       # ax1.set_ylabel(lab_var_bottom, fontsize=20)
        ax1.set_ylim(ymin_bottom, ymax_bottom)
        ax1.set_xlim(0.18, 43)
        plt.rc('ytick', labelsize=20)
        plt.rc('xtick', labelsize=20)
        ax1.grid(b=True, which='major', color='k', linestyle='-')
        ax1.grid(b=True, which='minor', color='grey', linestyle='--')
        ax1.yaxis.set_minor_locator(AutoMinorLocator())
        ax1.set_xscale('log')
        ax1.set_yscale('log')

    fig.text(0.09, 0.89, '(a)', fontsize=22)
    fig.text(0.51, 0.89, '(b)', fontsize=22)
    fig.text(0.09, 0.48, '(c)', fontsize=22)
    fig.text(0.51, 0.48, '(d)', fontsize=22)
    fig.suptitle(title, fontsize=26, y=0.92)
    fig.tight_layout()
    fig.set_size_inches(21, 29.7)
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=200)



morocco_vs_iceland_PSDs_for_different_u_star('FidasL concentrations',
                                             'dN/dln$\mathregular{D_i}$ (# m⁻³)',
                                             'Norm. dN/dln$\mathregular{D_i}$',
                                             psd_dataframe_lower_wd_u_star_avg_dlogd,
                                             se_psd_dataframe_lower_wd_u_star_avg_dlogd,
                                             psd_dataframe_lower_wd_u_star_avg_dlogd_iceland,
                                             se_psd_dataframe_lower_wd_u_star_avg_dlogd_iceland,
                                             psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_com,
                                             se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_com,
                                             psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_iceland_com,
                                             se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_iceland_com,
                                             nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_com,
                                             nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_iceland_com,
                                             diameters,diameters_fidas_iceland, u_star_la,
                                             'all', path_folder,'Comparison_morocco_iceland_dN_original_size_resolution.png')

morocco_vs_iceland_PSDs_for_different_u_star('FidasL concentrations',
                                             'dM/dln$\mathregular{D_i}$ (μgm⁻³)',
                                             'Norm. dM/dln$\mathregular{D_i}$',
                                             psd_dataframe_lower_mass_wd_u_star_avg_dlogd_integ,
                                             se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_integ,
                                             psd_dataframe_lower_mass_wd_u_star_avg_dlogd_iceland_integ,
                                             se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_iceland_integ,
                                             psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_integ_com,
                                             se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_integ_com,
                                             psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_iceland_integ_com,
                                             se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_iceland_integ_com,
                                             nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_integ_com,
                                             nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_iceland_integ_com,
                                             diameters_aggreg_mor,diameters_aggreg_iceland, u_star_la,
                                             'all', path_folder,'Comparison_morocco_iceland_dM_integrated_size_resolution.png')

morocco_vs_iceland_PSDs_for_different_u_star('Diffusive flux',
                                             'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)',
                                             'Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$',
                                             F_diffusive_nb_wd_u_star_avg_dlogd,
                                             se_F_diffusive_nb_wd_u_star_avg_dlogd,
                                             F_diffusive_nb_wd_u_star_avg_dlogd_iceland,
                                             se_F_diffusive_nb_wd_u_star_avg_dlogd_iceland,
                                             F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_com,
                                             se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_com,
                                             F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com,
                                             se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com,
                                             nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_com,
                                             nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_iceland_com,
                                             diameters_aggreg_mor,diameters_aggreg_iceland, u_star_la,
                                             'all', path_folder,'Comparison_morocco_iceland_diff_flux_dN.png')

morocco_vs_iceland_PSDs_for_different_u_star('Diffusive flux',
                                             'd$\mathregular{F_m}$/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)',
                                             'Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$',
                                             F_diffusive_mass_wd_u_star_avg_dlogd,
                                             se_F_diffusive_mass_wd_u_star_avg_dlogd,
                                             F_diffusive_mass_wd_u_star_avg_dlogd_iceland,
                                             se_F_diffusive_mass_wd_u_star_avg_dlogd_iceland,
                                             F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_com,
                                             se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_com,
                                             F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com,
                                             se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com,
                                             nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_com,
                                             nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_iceland_com,
                                             diameters_aggreg_mor,diameters_aggreg_iceland, u_star_la,
                                             'all', path_folder,'Comparison_morocco_iceland_diff_flux_dM.png')





####### DATA FROM MOROCCO ##########################
#Friction velocity from Morocco
path_u = common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/u_star_law.nc'
u_star_law = open_friction_vel_netcdf(path_u)
u_star_law = u_star_law.replace(-9999, np.nan)
#z0 from Morocco
path_z0 = common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/z0_law.nc'
z0_law = (open_friction_vel_netcdf(path_z0))
z0_law = z0_law.replace(-9999, np.nan)
#Wind speed from Morocco
Freq = '1S'
dat_nb = 1  # dat_nb=1 refers to datalogger1 and dat_nb=2 refers to datalogger2
path = common_path + '/FRAGMENT_MOROCCO/data_organized/lev1b/2dsonics/wspd.nc'  # Path where it is the wind speed file
wspd = open_datalogger_netcdf(path, Freq, dat_nb)
wspd = wspd.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
#Wind direction from Morocco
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
del wind_comp_02, wind_comp_008, wind_comp_004, wind_comp_10, wind_comp_05,wspd
sdir_avg15min = mean_sdir(wind_comp)  # We calculate 15min avg wind direction of 2 sonics

#Fidas data from Morocco
corrected_val=False #We use or not the intercomparison period of fidas to correct the data
limit_int=True #we remove part of the intervals in the PSD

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

# We load diffusive fluxes
method='original_diameters' #can be also 'Yue' or 'Jeronimo' or 'original_diameters
#dust_shape can be 'sphere' or shape='ellipsoid'
dust_shape='ellipsoid'
ref_ind=3
local=False #if local=True I work at home, if local=False paths from BSC
correction_fidasU=True #We correct fidas upper according to lambdas
# upper_limit_bin=73 if we want to group later by 3 or 4 contiguous bins or without grouping
# when we group by 4 last bin contains 3 original bins instead of 4 due to the total amount of bins
# upper_llimit_bin=72 if we want to group later by 2 contiguous bins

correction_heavy_1m, cte_uncert, Z0S1, VDDP2, F_diffusive_nb, F_diffusive_mass, F_diffusive_nb_without_heavy_correction, F_diffusive_mass_without_heavy_correction, deposition_flux_nb, deposition_flux_mass, a_upper_inst_F, b_upper_inst_F, c_upper_inst_F, C_r_nb_upper_inst_F, C_r_upper_inst_F, F_c_nb, F_c_mass, surf_deposition_flux_nb_upper_inst_F, surf_deposition_flux_mass_upper_inst_F, dust_flux_nb_inst_F, dust_flux_mass_inst_F, diameters_fluxes = calculations_dust_fluxes(
    correction_fidasU, local, method, dust_shape, ref_ind, diameters, psd_dataframe_upper, psd_dataframe_lower,
    method=1, z0_type='instant', model='Freire', lower_limit_PSD_bin=10, upper_limit_PSD_bin=73, limit_int=True,
    heavy_corr=False,
    aggreg_int=False, corrected_val=False, friction_vel='law', only_pos_val=False)

# This just to be able to extract VDDP1 and dry deposition flux
correction_heavy, cte_uncert, Z0S12, psd_intermediate_nb2, psd_intermediate_mass2, terminal_vel_avg15min2, VDDP1, F_diffusive_nb2, F_diffusive_mass2, F_diffusive_nb_without_heavy_correction2, F_diffusive_mass_without_heavy_correction2, deposition_flux_nb2, deposition_flux_mass2, F_c_nb2, F_c_mass2, deposition_flux_nb_dry_dep, deposition_flux_mass_dry_dep, dust_flux_nb_dd2, dust_flux_mass_dd2, diameters2 = calculations_dust_fluxes(
    correction_fidasU, local, method, dust_shape, ref_ind, diameters, psd_dataframe_upper, psd_dataframe_lower,
    method=2, z0_type='', model='', lower_limit_PSD_bin=10, upper_limit_PSD_bin=73,
    limit_int=True, heavy_corr=False, aggreg_int=False, corrected_val=False, friction_vel='law', only_pos_val=False)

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

u_star_law = u_star_law.loc[interval_of_study_start:interval_of_study_end]
sdir_avg15min = sdir_avg15min.loc[interval_of_study_start:interval_of_study_end]
F_diffusive_nb = F_diffusive_nb.loc[interval_of_study_start:interval_of_study_end]
F_diffusive_mass = F_diffusive_mass.loc[interval_of_study_start:interval_of_study_end]

# We create new sectors of wind direction only two directions
limits_sectors = [((sdir_avg15min.sdir02 >= 330) & (sdir_avg15min.sdir02 <= 360)) |
                  ((sdir_avg15min.sdir02 >= 0) & (sdir_avg15min.sdir02 < 150)),
                  ((sdir_avg15min.sdir02 >= 150) & (sdir_avg15min.sdir02 < 330))]
limits_sectors_labels = [
    '((sdir_avg15min.sdir02 >= 330) & (sdir_avg15min.sdir02 <= 360))|((sdir_avg15min.sdir02 >= 0) & (sdir_avg15min.sdir02 < 150))',
    '((sdir_avg15min.sdir02 >= 150) & (sdir_avg15min.sdir02 < 330))']

psd_dataframe_upper_aggregate_mor, psd_dataframe_lower_aggregate_mor, F_diffusive_nb_aggregate_mor,deposition_flux_nb_dry_dep_aggregate_mor, diameters_aggreg_mor = aggregation_intervals(
    psd_dataframe_upper,
    psd_dataframe_lower, F_diffusive_nb,deposition_flux_nb_dry_dep, diameters, nb_group_int=4, last_col=True, tot='Cn')
psd_dataframe_upper_mass_aggregate_mor, psd_dataframe_lower_mass_aggregate_mor, F_diffusive_mass_aggregate_mor,deposition_flux_mass_dry_dep_aggregate_mor, diameters_aggreg_mor = aggregation_intervals(
    psd_dataframe_upper_mass,
    psd_dataframe_lower_mass, F_diffusive_mass, deposition_flux_mass_dry_dep,diameters, nb_group_int=4, last_col=True,tot='Cn_mass')

# In fig08 and fig09 (flux PSD) the uncertainty is propagated using FidasU corrected in integrated size bin resolution (previous steo), calcualted as the integrated lambdas multiplied by the integrated fidasU concentr.
# For this reason we obtain the psd_dataframe_upper in integrated size bin resolution (without correcting the lambdas)
# We will apply the lambdas later when calculating the uncertainty
#We calculate the uncertainty in the flux taking into account that it reduces as the number of particles increases

if correction_fidasU == True:
    # We first correct the systematic deviation of the upper fidas and only propagate the random uncertainty
    # this is for calculating the parameter of correction during the intercomparison period
    lambdas_nb, lambdas_mass, std_random_dev_nb, std_random_dev_mass, a_nb, b_nb, a_mass, b_mass = lamda_and_random_dev_calc(
        local, limit_lambda=False, aggreg_int=True)

    psd_dataframe_upper_aggregate_mor_corrected = psd_dataframe_upper_aggregate_mor.iloc[:, :-1] * lambdas_nb
    psd_dataframe_upper_mass_aggregate_mor_corrected = psd_dataframe_upper_mass_aggregate_mor.iloc[:, :-1] * lambdas_mass

    one_sigma_upper_corrected = a_nb * psd_dataframe_upper_aggregate_mor_corrected * psd_dataframe_upper_aggregate_mor_corrected ** b_nb
    rho = 2.5 * pow(10, 12)  # dust density=2.5g/cm³=2.5*10¹2 microgramos/m³
    one_sigma_upper_mass_corrected = pd.DataFrame()
    for idx, i in enumerate(diameters_aggreg_mor.diam_mean):
        one_sigma_upper_mass_corrected[idx] = (one_sigma_upper_corrected.iloc[:, idx]).apply(
            lambda x: x * math.pi * rho * (1 / 6) * ((i * pow(10, -6)) ** 3))

    flux_uncert_nb = [cte_uncert.iloc[:, 0:one_sigma_upper_corrected.shape[1]] * one_sigma_upper_corrected]
    flux_uncert_mass = [
        cte_uncert.iloc[:, 0:one_sigma_upper_mass_corrected.shape[1]] * one_sigma_upper_mass_corrected]

dlogd_morocco = [(math.log(diameters.diam_max.iloc[idx] * pow(10, -6)) - math.log(diameters.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters))]
dlogd_morocco_integ = [(math.log(diameters_aggreg_mor.diam_max.iloc[idx] * pow(10, -6)) - math.log(diameters_aggreg_mor.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters_aggreg_mor))]

# limits with original size bins
lower_limit_PSD_bin_original_mor = 22 #we want to limit the PSD below (e.g. avoid the anthropogenic mode) 10: 0.42-0.45
upper_limit_PSD_bin_original_mor = 63
# limits with integrated size bins
lower_limit_PSD_bin_integ_mor = 5 #we want to limit the PSD below (e.g. avoid the anthropogenic mode) 10: 0.42-0.45
upper_limit_PSD_bin_integ_mor = 15


def PSD_morocco_lower_upper_fidas_diff_flux_peru_star(psd_dataframe_lowe, psd_dataframe_lower_mas,
                                                         psd_dataframe_uppe, psd_dataframe_upper_mas, F_diffusive_n,
                                                         F_diffusive_mas, u_star_law, dlogd_morocco,dlogd_morocco_integ,
                                                         type_val_flux, type_val_fidas,rang):

    plt.rc('ytick', labelsize=13)
    plt.rc('xtick', labelsize=13)

    #For this figure we will select only the regular events
    #We will avoid the timetamps corresponding to haboobs
    u_star_la = copy.deepcopy(u_star_law)
    u_star_la.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00'] = np.nan
    u_star_la.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] = np.nan

    # Final figure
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
                                        bins=[0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.92]).astype(str)
    else:
        u_star_la['intervals'] = pd.cut(u_star_la.u_star_law,
                                        bins=[0, 0.1, 0.2, 0.25, 0.3, 0.35, 0.43, 0.6, 0.92]).astype(str)

    def timestamps_friction_vel_intervals(u_star_law,range):
        #range can be "morocco" or "iceland"
        if rang=='iceland':
            index_0_005 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.0, 0.1]')[0], 0].index
            index_005_01 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.1, 0.2]')[0], 0].index
            index_01_015 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.2, 0.3]')[0], 0].index
            index_015_02 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.3, 0.4]')[0], 0].index
            index_020_025 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.4, 0.5]')[0], 0].index
            index_025_030 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.5, 0.6]')[0], 0].index
            index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.6, 0.7]')[0], 0].index
            index_035_043 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.7, 0.92]')[0], 0].index
        else:
            index_0_005 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.0, 0.1]')[0], 0].index
            index_005_01 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.1, 0.2]')[0], 0].index
            index_01_015 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.2, 0.25]')[0], 0].index
            index_015_02 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.25, 0.3]')[0], 0].index
            index_020_025 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.3, 0.35]')[0], 0].index
            index_025_030 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.35, 0.43]')[0], 0].index
            index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.43, 0.6]')[0], 0].index
            index_035_043 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.6, 0.92]')[0], 0].index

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
        # We want to keep only the PSD which contains positive values in the whole PSD starting from 0.43 microns (mean_diam)
        # from 0.42170 microns (first interval) not grouping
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
        upper_limit_PSD=False)

    psd_dataframe_lower_mass_u_star_avg_dlogd, psd_dataframe_lower_mass_u_star_avg_dlogd_norm, psd_dataframe_lower_mass_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_mass_u_star_avg_dlogd, se_psd_dataframe_lower_mass_u_star_avg_dlogd_norm, se_psd_dataframe_lower_mass_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_mass_u_star = psd_u_star_or_zeta_avg(
        psd_dataframe_lower_mass_u_star, dlogd_morocco_integ, 5, 15, indexes_timestamps,
        upper_limit_PSD=True)

    # UPPER FIDAS
    # We merge all the wind directions and separate per friction velocity
    psd_dataframe_upper_u_star, psd_dataframe_upper_mass_u_star = psd_classified_per_interval_ustar(psd_dataframe_upper,
                                                                                                    psd_dataframe_upper_mass,
                                                                                                    indexes_timestamps)
    # Mean PSD per u_star
    psd_dataframe_upper_u_star_avg_dlogd, psd_dataframe_upper_u_star_avg_dlogd_norm, psd_dataframe_upper_u_star_avg_dlogd_norm_lim, se_psd_dataframe_upper_u_star_avg_dlogd, se_psd_dataframe_upper_u_star_avg_dlogd_norm, se_psd_dataframe_upper_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_upper_u_star = psd_u_star_or_zeta_avg(
        psd_dataframe_upper_u_star, dlogd_morocco, 22, 63, indexes_timestamps,
        upper_limit_PSD=False)

    psd_dataframe_upper_mass_u_star_avg_dlogd, psd_dataframe_upper_mass_u_star_avg_dlogd_norm, psd_dataframe_upper_mass_u_star_avg_dlogd_norm_lim, se_psd_dataframe_upper_mass_u_star_avg_dlogd, se_psd_dataframe_upper_mass_u_star_avg_dlogd_norm, se_psd_dataframe_upper_mass_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_upper_mass_u_star = psd_u_star_or_zeta_avg(
        psd_dataframe_upper_mass_u_star, dlogd_morocco_integ, 5, 15, indexes_timestamps,
        upper_limit_PSD=True)

    # DIFFUSIVE FLUX
    # We merge all the wind directions and separate per friction velocity
    F_diffusive_nb_u_star, F_diffusive_mass_u_star = psd_classified_per_interval_ustar(F_diffusive_nb, F_diffusive_mass,
                                                                                       indexes_timestamps)

    # Mean PSD per u_star normalizing first each timestamp
    F_diffusive_nb_u_star_avg_dlogd, F_diffusive_nb_u_star_avg_dlogd_norm, F_diffusive_nb_u_star_avg_dlogd_norm_lim, se_F_diffusive_nb_u_star_avg_dlogd, se_F_diffusive_nb_u_star_avg_dlogd_norm, se_F_diffusive_nb_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_nb_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
        F_diffusive_nb_u_star, dlogd_morocco_integ, 5, 15, indexes_timestamps,
        upper_limit_PSD=True)

    F_diffusive_mass_u_star_avg_dlogd, F_diffusive_mass_u_star_avg_dlogd_norm, F_diffusive_mass_u_star_avg_dlogd_norm_lim, se_F_diffusive_mass_u_star_avg_dlogd, se_F_diffusive_mass_u_star_avg_dlogd_norm, se_F_diffusive_mass_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_mass_u_star_avg_dlogd = psd_u_star_or_zeta_avg(
        F_diffusive_mass_u_star, dlogd_morocco_integ, 5, 15, indexes_timestamps,
        upper_limit_PSD=True)

    return psd_dataframe_lower_u_star_avg_dlogd, psd_dataframe_lower_u_star_avg_dlogd_norm, psd_dataframe_lower_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_u_star_avg_dlogd, se_psd_dataframe_lower_u_star_avg_dlogd_norm, se_psd_dataframe_lower_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_u_star,    psd_dataframe_lower_mass_u_star_avg_dlogd, psd_dataframe_lower_mass_u_star_avg_dlogd_norm, psd_dataframe_lower_mass_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_mass_u_star_avg_dlogd, se_psd_dataframe_lower_mass_u_star_avg_dlogd_norm, se_psd_dataframe_lower_mass_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_mass_u_star,    psd_dataframe_upper_u_star_avg_dlogd, psd_dataframe_upper_u_star_avg_dlogd_norm, psd_dataframe_upper_u_star_avg_dlogd_norm_lim, se_psd_dataframe_upper_u_star_avg_dlogd, se_psd_dataframe_upper_u_star_avg_dlogd_norm, se_psd_dataframe_upper_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_upper_u_star,    psd_dataframe_upper_mass_u_star_avg_dlogd, psd_dataframe_upper_mass_u_star_avg_dlogd_norm, psd_dataframe_upper_mass_u_star_avg_dlogd_norm_lim, se_psd_dataframe_upper_mass_u_star_avg_dlogd, se_psd_dataframe_upper_mass_u_star_avg_dlogd_norm, se_psd_dataframe_upper_mass_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_upper_mass_u_star,    F_diffusive_nb_u_star_avg_dlogd, F_diffusive_nb_u_star_avg_dlogd_norm, F_diffusive_nb_u_star_avg_dlogd_norm_lim, se_F_diffusive_nb_u_star_avg_dlogd, se_F_diffusive_nb_u_star_avg_dlogd_norm, se_F_diffusive_nb_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_nb_u_star_avg_dlogd,    F_diffusive_mass_u_star_avg_dlogd, F_diffusive_mass_u_star_avg_dlogd_norm, F_diffusive_mass_u_star_avg_dlogd_norm_lim, se_F_diffusive_mass_u_star_avg_dlogd, se_F_diffusive_mass_u_star_avg_dlogd_norm, se_F_diffusive_mass_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_mass_u_star_avg_dlogd


psd_dataframe_lower_u_star_avg_dlogd, psd_dataframe_lower_u_star_avg_dlogd_norm, psd_dataframe_lower_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_u_star_avg_dlogd, se_psd_dataframe_lower_u_star_avg_dlogd_norm, se_psd_dataframe_lower_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_u_star,    psd_dataframe_lower_mass_u_star_avg_dlogd, psd_dataframe_lower_mass_u_star_avg_dlogd_norm, psd_dataframe_lower_mass_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_mass_u_star_avg_dlogd, se_psd_dataframe_lower_mass_u_star_avg_dlogd_norm, se_psd_dataframe_lower_mass_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_mass_u_star,    psd_dataframe_upper_u_star_avg_dlogd, psd_dataframe_upper_u_star_avg_dlogd_norm, psd_dataframe_upper_u_star_avg_dlogd_norm_lim, se_psd_dataframe_upper_u_star_avg_dlogd, se_psd_dataframe_upper_u_star_avg_dlogd_norm, se_psd_dataframe_upper_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_upper_u_star,    psd_dataframe_upper_mass_u_star_avg_dlogd, psd_dataframe_upper_mass_u_star_avg_dlogd_norm, psd_dataframe_upper_mass_u_star_avg_dlogd_norm_lim, se_psd_dataframe_upper_mass_u_star_avg_dlogd, se_psd_dataframe_upper_mass_u_star_avg_dlogd_norm, se_psd_dataframe_upper_mass_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_upper_mass_u_star,    F_diffusive_nb_u_star_avg_dlogd, F_diffusive_nb_u_star_avg_dlogd_norm, F_diffusive_nb_u_star_avg_dlogd_norm_lim, se_F_diffusive_nb_u_star_avg_dlogd, se_F_diffusive_nb_u_star_avg_dlogd_norm, se_F_diffusive_nb_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_nb_u_star_avg_dlogd,    F_diffusive_mass_u_star_avg_dlogd, F_diffusive_mass_u_star_avg_dlogd_norm, F_diffusive_mass_u_star_avg_dlogd_norm_lim, se_F_diffusive_mass_u_star_avg_dlogd, se_F_diffusive_mass_u_star_avg_dlogd_norm, se_F_diffusive_mass_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_mass_u_star_avg_dlogd=PSD_morocco_lower_upper_fidas_diff_flux_peru_star(
    psd_dataframe_lower, psd_dataframe_lower_mass_aggregate_mor,
     psd_dataframe_upper, psd_dataframe_upper_mass_aggregate_mor, F_diffusive_nb_aggregate_mor,
     F_diffusive_mass_aggregate_mor, u_star_law, dlogd_morocco,dlogd_morocco_integ,
      'only_positive', '',rang='morocco')


###plot comparison morocco and iceland
def plot_comparison_morocco_iceland(title, lab_var_top, lab_var_bottom,
                                    psd_dataframe_lower_wd_u_star_avg_dlog,
                                    se_psd_dataframe_lower_wd_u_star_avg_dlog,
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
    psd_dataframe_lower_wd_u_star_avg_dlogd = copy.deepcopy(psd_dataframe_lower_wd_u_star_avg_dlog)
    se_psd_dataframe_lower_wd_u_star_avg_dlogd = copy.deepcopy(se_psd_dataframe_lower_wd_u_star_avg_dlog)
    if title=='FidasL concentrations' or title== 'FidasU concentrations':
        if (psd_dataframe_lower_u_star_avg_dlogd).shape[1]>60:
            t = 3
        else:
            t=2
        # if lab_var_top == 'dN/dlogd (# m⁻²s⁻¹)' or lab_var_top == 'dM/dlogd (μgm⁻²s⁻¹)':
        for s in range(len(psd_dataframe_lower_wd_u_star_avg_dlogd)):
            psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[:, 0:t] = np.nan
            se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[:, 0:t] = np.nan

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
        y_top0 = 0.464
        # y_bottom0 = 0.30
        y_bottom0 = 0.35
        x_left0 = 0.34
        x_right0 = 0.474
        x_left1 = 0.763
        x_right1 = 0.897
        ymax_top = 2 * 10 ** 7
        ymin_top = 4*10 ** 2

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
        y_top0 = 0.462
        y_bottom0 = 0.26
        x_left0 = 0.17
        x_right0 = 0.32
        x_left1 = 0.594
        x_right1 = 0.744
        ymin_top = 1*10 ** (-4)
        ymax_top = 5 * 10 ** (3)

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
        ymin_bottom = 1 * 10 ** (-3)
        ymax_bottom = 1.5
    elif lab_var_bottom == 'Norm. d|$\mathregular{F_{dep.m.}}$|/dln$\mathregular{D_i}$' and title == 'Dry deposition flux':
        ymin_bottom = 10 ** (-6)
        ymax_bottom = 1.6

    # titles_subplots = ['Wind Dir.: (≥330º - ≤360º) & (≥0º - <150º)','Wind Dir.: (≥150º - <330º) ',]
    titles_subplots = ['Morocco','Iceland' ]

    gs_top = plt.GridSpec(3, 2, hspace=0.07, height_ratios=[1.5, 0.1, 1.5])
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
        if title == 'Diffusive flux':
            if j==0 or j==1:
                continue
        ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :],
                 markersize=10, color=colors_lab[j], label='data')
        ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :],
                         psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :] +
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :], alpha=0.3,
                         facecolor=colors_lab[j])
        ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :],
                         psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :] -
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :],
                         where=((psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :]) > 0), alpha=0.3,
                         facecolor=colors_lab[j])
    handles, labels = ax1.get_legend_handles_labels()
    labs_int = []
    if title=='Diffusive flux':
        for s, ind in enumerate(labels_u_star_intervals):
            if s<2:
                continue
            labs_int.append(labels_u_star_intervals[s] + ',' + str(
                nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[s, 0]))
    else:
        for s, ind in enumerate(labels_u_star_intervals):
            labs_int.append(labels_u_star_intervals[s] + ',' + str(
                nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[s, 0]))
    labs_int_reg = labs_int
    if lab_var_top == 'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)' or lab_var_top == 'dN/dln$\mathregular{D_i}$ (# m⁻³)' or lab_var_top == 'd|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)':
        loc_legend1 = 'lower left'
        loc_legend2 = 3
        box1 = (0.05, 0.1)
        box2 = (0.02, 0.02)
        ncol = 2
    else:
        loc_legend1 = 'lower left'
        loc_legend2 = 4
        box1 = (0.01, 0.005)
        box2 = (0.99, 0.3)
        ncol=2
    legend1 = ax1.legend(handles,labs_int_reg,
                         title=' Friction velocity (ms⁻¹), nb samples',
                         title_fontsize=21, framealpha=1, frameon=True, fontsize=20, markerscale=1,
                         handletextpad=0.05, columnspacing=0.3, loc=loc_legend1, bbox_to_anchor=box1, ncol=ncol)
    if title=='Diffusive flux':
        ax1.axvline(x=diameters.diam_mean[2], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)

    ax2 = all_axes[1] #right panel Iceland
    i=1
    for j in range(psd_data_smps_wd_u_star_avg_dlogd[1].shape[0]):
        if title == 'Diffusive flux':
            if j==0 or j==1:
                continue
        ax2.plot(diameters_smps.diam_mean, psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :],
                 markersize=10, color=colors_lab[j], label='data')
        ax2.fill_between(diameters_smps.diam_mean, psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :],
                         psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :] +
                         se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :], alpha=0.3,
                         facecolor=colors_lab[j])
        ax2.fill_between(diameters_smps.diam_mean, psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :],
                         psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :] -
                         se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :],
                         where=((psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :] -
                                 se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :]) > 0), alpha=0.3,
                         facecolor=colors_lab[j])
    handles2, labels2 = ax2.get_legend_handles_labels()

    labs_int = []
    if title=='Diffusive flux':
        for s, ind in enumerate(labels_u_star_intervals):
            if s<2:
                continue
            labs_int.append(labels_u_star_intervals[s] + ',' + str(
                nb_samples_psd_data_smps_wd_u_star_avg_dlogd[1].iloc[s, 0]))
    else:
        for s, ind in enumerate(labels_u_star_intervals):
            labs_int.append(labels_u_star_intervals[s] + ',' + str(
                nb_samples_psd_data_smps_wd_u_star_avg_dlogd[1].iloc[s, 0]))
    labs_int_reg = labs_int
    print(labs_int_reg)
    if lab_var_top == 'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)' or lab_var_top == 'dN/dln$\mathregular{D_i}$ (# m⁻³)' or lab_var_top == 'd|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)':
        loc_legend1 = 'lower left'
        loc_legend2 = 3
        box1 = (0.05, 0.1)
        box2 = (0.02, 0.02)
        ncol = 2
    else:
        loc_legend1 = 'lower left'
        loc_legend2 = 4
        box1 = (0.01, 0.005)
        box2 = (0.99, 0.3)
        ncol=2
    legend2 = ax2.legend(handles2,labs_int_reg,
                         title=' Friction velocity (ms⁻¹), nb samples',
                         title_fontsize=21, framealpha=1, frameon=True, fontsize=20, markerscale=1,
                         handletextpad=0.05, columnspacing=0.3, loc=loc_legend1, bbox_to_anchor=box1, ncol=ncol)
    if title=='Diffusive flux':
        ax2.axvline(x=diameters_smps.diam_mean[2], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
        ax2.axvline(x=diameters_smps.diam_mean[13], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)

# Bottom subplots
    ax3 = all_axes[2]  #left panel Morocco
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.shape[0]):
        if title == 'Diffusive flux':
            if j==0 or j==1:
                continue
        ax3.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
                 markersize=10, color=colors_lab[j])
        ax3.fill_between(diameters.diam_mean,
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :] +
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :], alpha=0.3,
                         facecolor=colors_lab[j])
        ax3.fill_between(diameters.diam_mean,
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :] -
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :], where=((
                                                                                                                   psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[
                                                                                                                   j,
                                                                                                                   :] -
                                                                                                                   se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[
                                                                                                                   j,
                                                                                                                   :]) > 0),
                         alpha=0.3, facecolor=colors_lab[j])
    if title=='Diffusive flux':
        ax3.axvline(x=diameters.diam_mean[5], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        ax3.axvline(x=diameters.diam_mean[14], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
    i=1
    ax4 = all_axes[3] #Right panel Iceland
    for j in range(psd_data_smps_wd_u_star_avg_dlogd_norm_lim[1].shape[0]):
        if title == 'Diffusive flux':
            if j==0 or j==1:
                continue
        ax4.plot(diameters_smps.diam_mean, psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                 markersize=10, color=colors_lab[j])
        ax4.fill_between(diameters_smps.diam_mean,
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] +
                         se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :], alpha=0.3,
                         facecolor=colors_lab[j])
        ax4.fill_between(diameters_smps.diam_mean,
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                         se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :], where=((
                                                                                                             psd_data_smps_wd_u_star_avg_dlogd_norm_lim[
                                                                                                                 i].iloc[
                                                                                                             j, :] -
                                                                                                             se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[
                                                                                                                 i].iloc[
                                                                                                             j, :]) > 0),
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
        plt.rc('ytick', labelsize=25)
        plt.rc('xtick', labelsize=25)
        ax.grid(b=True, which='major', color='k', linestyle='-')
        ax.grid(b=True, which='minor', color='grey', linestyle='--')
        # ax1.title.set_text(titles_subplots[i])
        #ax1.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=22)
    if title=='Diffusive flux':
        ax4.axvline(x=diameters_smps.diam_mean[2], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        ax4.axvline(x=diameters_smps.diam_mean[11], color='darkred', linestyle='dashed', linewidth=4, zorder=0)

    # Extra subplots
    ax5 = extra_axes[0]
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.shape[0]):
        if title == 'Diffusive flux':
            if j==0 or j==1:
                continue
        ax5.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
                 markersize=10, color=colors_lab[j])
        ax5.fill_between(diameters.diam_mean,
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :] +
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :], alpha=0.3,
                         facecolor=colors_lab[j])
        ax5.fill_between(diameters.diam_mean,
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :] -
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :], where=((
                                                                                                                   psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[
                                                                                                                   j,
                                                                                                                   :] -
                                                                                                                   se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[
                                                                                                                   j,
                                                                                                                   :]) > 0),
                         alpha=0.3, facecolor=colors_lab[j])

    ax6 = extra_axes[1] #Right panel Iceland
    for j in range(psd_data_smps_wd_u_star_avg_dlogd_norm_lim[1].shape[0]):
        if title == 'Diffusive flux':
            if j==0 or j==1:
                continue
        ax6.plot(diameters_smps.diam_mean, psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                 markersize=10, color=colors_lab[j])
        ax6.fill_between(diameters_smps.diam_mean,
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] +
                         se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :], alpha=0.3,
                         facecolor=colors_lab[j])
        ax6.fill_between(diameters_smps.diam_mean,
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                         se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :], where=((
                                                                                                             psd_data_smps_wd_u_star_avg_dlogd_norm_lim[
                                                                                                                 i].iloc[
                                                                                                             j, :] -
                                                                                                             se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[
                                                                                                                 i].iloc[
                                                                                                             j, :]) > 0),
                         alpha=0.3, facecolor=colors_lab[j])
    for s, ax10 in enumerate(extra_axes):
        ax10.set_ylim(ymin_bottom, ymax_bottom)
        ax10.set_xlim(0.18, 43)  # (0.01,43)
        plt.rc('ytick', labelsize=25)
        plt.rc('xtick', labelsize=25)
        ax10.grid(b=True, which='major', color='k', linestyle='-')
        ax10.grid(b=True, which='minor', color='grey', linestyle='--')
        ax10.set_xscale('log')
        ax10.set_yscale('log')
        ax10.grid(b=True, which='major', color='k', linestyle='-')
        ax10.grid(b=True, which='minor', color='grey', linestyle='--')

        # ax1.title.set_text(titles_subplots[i])


    fig.text(0.09, 0.89, '(a)', fontsize=26)
    fig.text(0.51, 0.89, '(b)', fontsize=26)
    fig.text(0.09, 0.48, '(c)', fontsize=26)
    fig.text(0.51, 0.48, '(d)', fontsize=26)
    fig.suptitle(title, fontsize=30, y=0.92)
    fig.tight_layout()
    fig.set_size_inches(21, 29.7)
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=200)


plot_comparison_morocco_iceland('FidasL concentrations',
                                'dN/dln$\mathregular{D_i}$ (# m⁻³)',
                                'Norm. dN/dln$\mathregular{D_i}$',
                                psd_dataframe_lower_u_star_avg_dlogd,
                                se_psd_dataframe_lower_u_star_avg_dlogd,
                                psd_dataframe_lower_wd_u_star_avg_dlogd_iceland_com,
                                se_psd_dataframe_lower_wd_u_star_avg_dlogd_iceland_com,
                                psd_dataframe_lower_u_star_avg_dlogd_norm_lim,
                                se_psd_dataframe_lower_u_star_avg_dlogd_norm_lim,
                                psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_iceland_com,
                                se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_iceland_com,
                                nb_samples_psd_dataframe_lower_u_star,
                                nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_iceland_com,
                                diameters,diameters_fidas_iceland, u_star_la_iceland,
                                path_folder, 'dN_Morocco_Iceland_original_resolution')

plot_comparison_morocco_iceland('FidasL concentrations',
                                'dM/dln$\mathregular{D_i}$ (μgm⁻³)',
                                'Norm. dM/dln$\mathregular{D_i}$',
                                psd_dataframe_lower_mass_u_star_avg_dlogd,
                                se_psd_dataframe_lower_mass_u_star_avg_dlogd,
                                psd_dataframe_lower_mass_wd_u_star_avg_dlogd_iceland_integ_com,
                                se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_iceland_integ_com,
                                psd_dataframe_lower_mass_u_star_avg_dlogd_norm_lim,
                                se_psd_dataframe_lower_mass_u_star_avg_dlogd_norm_lim,
                                psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_iceland_integ_com,
                                se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_iceland_integ_com,
                                nb_samples_psd_dataframe_lower_mass_u_star,
                                nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_iceland_com,
                                diameters_aggreg_mor,diameters_aggreg_iceland, u_star_la_iceland,
                                path_folder, 'dM_Morocco_Iceland_integrated_resolution')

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
                                diameters_aggreg_mor,diameters_aggreg_iceland, u_star_la_iceland,
                                path_folder, 'Fn_Morocco_Iceland_integrated_resolution')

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
                                diameters_aggreg_mor,diameters_aggreg_iceland, u_star_la_iceland,
                                path_folder, 'Fm_Morocco_Iceland_integrated_resolution')






def mean_fidas_morocco(u_star_law, psd_dataframe_lowe, psd_dataframe_lower_mas, sdir_avg15min,
               limits_sectors, dlogd, type_val_flux, lower_limit_PSD_bin, upper_limit_PSD_bin, same_val_as_flux,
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

    psd_dataframe_lower = copy.deepcopy(psd_dataframe_lowe)
    psd_dataframe_lower_mass = copy.deepcopy(psd_dataframe_lower_mas)

    #F_diffusive_nb = copy.deepcopy(F_diffusive_n)
    #F_diffusive_mass = copy.deepcopy(F_diffusive_mas)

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

    # We separate the PSDs of the haboobs and regular PSDs
    psd_dataframe_lower_haboob6sept = copy.deepcopy(psd_dataframe_lower)
    psd_dataframe_lower_haboob6sept.loc['2019-09-04 00:00:00+00:00':'2019-09-06 15:30:00+00:00'] = np.nan
    psd_dataframe_lower_haboob6sept.loc['2019-09-06 18:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    psd_dataframe_lower_haboob4sept = copy.deepcopy(psd_dataframe_lower)
    psd_dataframe_lower_haboob4sept.loc['2019-09-04 00:00:00+00:00':'2019-09-04 19:00:00+00:00'] = np.nan
    psd_dataframe_lower_haboob4sept.loc['2019-09-04 22:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    psd_dataframe_lower.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00'] = np.nan
    psd_dataframe_lower.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] = np.nan

    psd_dataframe_lower_mass_haboob6sept = copy.deepcopy(psd_dataframe_lower_mass)
    psd_dataframe_lower_mass_haboob6sept.loc['2019-09-04 00:00:00+00:00':'2019-09-06 15:30:00+00:00'] = np.nan
    psd_dataframe_lower_mass_haboob6sept.loc['2019-09-06 18:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    psd_dataframe_lower_mass_haboob4sept = copy.deepcopy(psd_dataframe_lower_mass)
    psd_dataframe_lower_mass_haboob4sept.loc['2019-09-04 00:00:00+00:00':'2019-09-04 19:00:00+00:00'] = np.nan
    psd_dataframe_lower_mass_haboob4sept.loc['2019-09-04 22:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    psd_dataframe_lower_mass.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00'] = np.nan
    psd_dataframe_lower_mass.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] = np.nan

    # Lower fidas per wind direction whole distribution without cutting anything below or upper
    # whole campaign except haboobs
    psd_dataframe_lower_wd, psd_dataframe_lower_wd_dlogd, psd_dataframe_lower_wd_dlogd_norm, psd_dataframe_lower_mass_wd, psd_dataframe_lower_mass_wd_dlogd, psd_dataframe_lower_mass_wd_dlogd_norm = psd_classified_per_wd(
        psd_dataframe_lower, psd_dataframe_lower_mass, sdir_avg15min, limits_sectors, dlogd, '', '',
        only_normalization=True, last_col=True, lower_limit_PSD=False, upper_limit_PSD=False)
    # haboob 4 sept
    psd_dataframe_lower_wd_4, psd_dataframe_lower_wd_dlogd_4, psd_dataframe_lower_wd_dlogd_norm_4, psd_dataframe_lower_mass_wd_4, psd_dataframe_lower_mass_wd_dlogd_4, psd_dataframe_lower_mass_wd_dlogd_norm_4 = psd_classified_per_wd(
        psd_dataframe_lower_haboob4sept, psd_dataframe_lower_mass_haboob4sept, sdir_avg15min, limits_sectors, dlogd, '',
        '',
        only_normalization=True, last_col=True, lower_limit_PSD=False, upper_limit_PSD=False)
    # haboob 6 sept
    psd_dataframe_lower_wd_6, psd_dataframe_lower_wd_dlogd_6, psd_dataframe_lower_wd_dlogd_norm_6, psd_dataframe_lower_mass_wd_6, psd_dataframe_lower_mass_wd_dlogd_6, psd_dataframe_lower_mass_wd_dlogd_norm_6 = psd_classified_per_wd(
        psd_dataframe_lower_haboob6sept, psd_dataframe_lower_mass_haboob6sept, sdir_avg15min, limits_sectors, dlogd, '',
        '',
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
            # haboob 4sept
            psd_dataframe_lower_wd_u_star_avg_dlogd_4, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_4, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4, se_psd_dataframe_lower_wd_u_star_avg_dlogd_4, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_4, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4 = psd_wd_u_star_or_zeta_avg(
                psd_dataframe_lower_wd_u_star_4, dlogd, lower_limit_PSD_bin, '', limits_sectors,
                indexes_timestamps4sept,
                upper_limit_PSD=False)
            psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_4, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_4, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4 = psd_wd_u_star_or_zeta_avg(
                psd_dataframe_lower_mass_wd_u_star_4, dlogd, lower_limit_PSD_bin, '', limits_sectors,
                indexes_timestamps4sept,
                upper_limit_PSD=False)
            # haboob 6sept
            psd_dataframe_lower_wd_u_star_avg_dlogd_6, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_6, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6, se_psd_dataframe_lower_wd_u_star_avg_dlogd_6, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_6, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_6 = psd_wd_u_star_or_zeta_avg(
                psd_dataframe_lower_wd_u_star_6, dlogd, lower_limit_PSD_bin, '', limits_sectors,
                indexes_timestamps6sept,
                upper_limit_PSD=False)
            psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_6, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_6, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6 = psd_wd_u_star_or_zeta_avg(
                psd_dataframe_lower_mass_wd_u_star_6, dlogd, lower_limit_PSD_bin, '', limits_sectors,
                indexes_timestamps6sept,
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
            # haboob 4sept
            psd_dataframe_lower_wd_u_star_avg_dlogd_4, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_4, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4, se_psd_dataframe_lower_wd_u_star_avg_dlogd_4, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_4, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4 = psd_wd_u_star_or_zeta_avg(
                psd_dataframe_lower_wd_u_star_4, dlogd, lower_limit_PSD_bin, upper_limit_PSD_bin, limits_sectors,
                indexes_timestamps4sept,
                upper_limit_PSD=True)
            psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_4, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_4, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4 = psd_wd_u_star_or_zeta_avg(
                psd_dataframe_lower_mass_wd_u_star_4, dlogd, lower_limit_PSD_bin, upper_limit_PSD_bin, limits_sectors,
                indexes_timestamps4sept,
                upper_limit_PSD=True)
            # haboob 6sept
            psd_dataframe_lower_wd_u_star_avg_dlogd_6, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_6, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6, se_psd_dataframe_lower_wd_u_star_avg_dlogd_6, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_6, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_6 = psd_wd_u_star_or_zeta_avg(
                psd_dataframe_lower_wd_u_star_6, dlogd, lower_limit_PSD_bin, upper_limit_PSD_bin, limits_sectors,
                indexes_timestamps6sept,
                upper_limit_PSD=True)
            psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_6, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_6, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6 = psd_wd_u_star_or_zeta_avg(
                psd_dataframe_lower_mass_wd_u_star_6, dlogd, lower_limit_PSD_bin, upper_limit_PSD_bin, limits_sectors,
                indexes_timestamps6sept,
                upper_limit_PSD=True)
    else:  # We do the mean with positive and negative values and normalize later
        # this part is not complete but I don't use it
        psd_dataframe_lower_wd_u_star_avg_dlogd, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_wd_u_star_avg_dlogd, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd = flux_wd_u_star_or_zeta_avg(
            psd_dataframe_lower_wd_u_star, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps, 'all',
            only_normalization=False, last_col=True, lower_limit_PSD=True, upper_limit_PSD=False)
        psd_dataframe_lower_mass_wd_u_star_avg_dlogd, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd = flux_wd_u_star_or_zeta_avg(
            psd_dataframe_lower_mass_wd_u_star, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps,
            'all', only_normalization=False, last_col=True, lower_limit_PSD=True, upper_limit_PSD=False)

    return u_star_la, u_star_law_haboob4sept, u_star_law_haboob6sept, psd_dataframe_lower_wd_u_star, psd_dataframe_lower_wd_u_star_4, psd_dataframe_lower_wd_u_star_6, psd_dataframe_lower_mass_wd_u_star, psd_dataframe_lower_mass_wd_u_star_4, psd_dataframe_lower_mass_wd_u_star_6, psd_dataframe_lower_wd_u_star_avg_dlogd, psd_dataframe_lower_wd_u_star_avg_dlogd_4, psd_dataframe_lower_wd_u_star_avg_dlogd_6, se_psd_dataframe_lower_wd_u_star_avg_dlogd, se_psd_dataframe_lower_wd_u_star_avg_dlogd_4, se_psd_dataframe_lower_wd_u_star_avg_dlogd_6, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_6, psd_dataframe_lower_mass_wd_u_star_avg_dlogd, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6


# Mean Lower Fidas per wd per u_star. For normalization we normalize first each timestep and then we calculate the normalized mean
# We remove the anthropogenic mode in the normalization
# u_star_law_modified,psd_dataframe_lower_wd_u_star, psd_dataframe_lower_mass_wd_u_star,psd_dataframe_lower_wd_u_star_avg_dlogd, se_psd_dataframe_lower_wd_u_star_avg_dlogd, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd, psd_dataframe_lower_mass_wd_u_star_avg_dlogd, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd=mean_fidas(
#    u_star_law,psd_dataframe_lower, psd_dataframe_lower_mass,F_diffusive_nb,F_diffusive_mass,sdir_avg15min,limits_sectors, dlogd,'',lower_limit_PSD_bin,upper_limit_PSD_bin,same_val_as_flux=False,cut_10microns=False,mean_norm_as_flux=False)

#####Mean in original size bin resolution. Normalization whole size range in Morocco removing the anthropogenic mode
u_star_la, u_star_law_haboob4sept, u_star_law_haboob6sept, psd_dataframe_lower_wd_u_star, psd_dataframe_lower_wd_u_star_4, psd_dataframe_lower_wd_u_star_6, psd_dataframe_lower_mass_wd_u_star, psd_dataframe_lower_mass_wd_u_star_4, psd_dataframe_lower_mass_wd_u_star_6, psd_dataframe_lower_wd_u_star_avg_dlogd, psd_dataframe_lower_wd_u_star_avg_dlogd_4, psd_dataframe_lower_wd_u_star_avg_dlogd_6, se_psd_dataframe_lower_wd_u_star_avg_dlogd, se_psd_dataframe_lower_wd_u_star_avg_dlogd_4, se_psd_dataframe_lower_wd_u_star_avg_dlogd_6, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_6, psd_dataframe_lower_mass_wd_u_star_avg_dlogd, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6 = mean_fidas_morocco(
    u_star_law, psd_dataframe_lower, psd_dataframe_lower_mass, sdir_avg15min,
    limits_sectors, dlogd_morocco, '', lower_limit_PSD_bin_original_mor, upper_limit_PSD_bin_original_mor, same_val_as_flux=False, cut_10microns=False,
    mean_norm_as_flux=False)

#####Mean in original size bin resolution. Normalization in common with Iceland size range
u_star_la, u_star_law_haboob4sept, u_star_law_haboob6sept, psd_dataframe_lower_wd_u_star_com, psd_dataframe_lower_wd_u_star_4_com, psd_dataframe_lower_wd_u_star_6_com, psd_dataframe_lower_mass_wd_u_star_com, psd_dataframe_lower_mass_wd_u_star_4_com, psd_dataframe_lower_mass_wd_u_star_6_com, psd_dataframe_lower_wd_u_star_avg_dlogd_com, psd_dataframe_lower_wd_u_star_avg_dlogd_4_com, psd_dataframe_lower_wd_u_star_avg_dlogd_6_com, se_psd_dataframe_lower_wd_u_star_avg_dlogd_com, se_psd_dataframe_lower_wd_u_star_avg_dlogd_4_com, se_psd_dataframe_lower_wd_u_star_avg_dlogd_6_com, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_com, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_com, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6_com, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_com, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_com, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6_com, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_com, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4_com, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_6_com, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_com, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4_com, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6_com, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_com, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4_com, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6_com, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_com, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4_com, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6_com, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_com, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4_com, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6_com, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_com, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4_com, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6_com = mean_fidas_morocco(
    u_star_law, psd_dataframe_lower, psd_dataframe_lower_mass, sdir_avg15min,
    limits_sectors, dlogd_morocco, '', lower_limit_PSD_bin=22, upper_limit_PSD_bin=63, same_val_as_flux=False, cut_10microns=True,
    mean_norm_as_flux=False)

#####Mean in integrated size bin resolution
u_star_la, u_star_law_haboob4sept, u_star_law_haboob6sept, psd_dataframe_lower_wd_u_star_integ, psd_dataframe_lower_wd_u_star_4_integ, psd_dataframe_lower_wd_u_star_6_integ, psd_dataframe_lower_mass_wd_u_star_integ, psd_dataframe_lower_mass_wd_u_star_4_integ, psd_dataframe_lower_mass_wd_u_star_6_integ, psd_dataframe_lower_wd_u_star_avg_dlogd_integ, psd_dataframe_lower_wd_u_star_avg_dlogd_4_integ, psd_dataframe_lower_wd_u_star_avg_dlogd_6_integ, se_psd_dataframe_lower_wd_u_star_avg_dlogd_integ, se_psd_dataframe_lower_wd_u_star_avg_dlogd_4_integ, se_psd_dataframe_lower_wd_u_star_avg_dlogd_6_integ, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_integ, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_integ, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6_integ, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_integ, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_integ, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6_integ, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_integ, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4_integ, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_6_integ, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_integ, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4_integ, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6_integ, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_integ, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4_integ, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6_integ, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_integ, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4_integ, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6_integ, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_integ, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4_integ, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6_integ, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_integ, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4_integ, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6_integ = mean_fidas_morocco(
    u_star_law, psd_dataframe_lower_aggregate_mor, psd_dataframe_lower_mass_aggregate_mor, sdir_avg15min,
    limits_sectors, dlogd_morocco_integ, '', lower_limit_PSD_bin_integ_mor, upper_limit_PSD_bin_integ_mor, same_val_as_flux=False, cut_10microns=False,
    mean_norm_as_flux=False)

#####Mean in integrated size bin resolution.  Normalization in common with Iceland size range
u_star_la, u_star_law_haboob4sept, u_star_law_haboob6sept, psd_dataframe_lower_wd_u_star_integ_com, psd_dataframe_lower_wd_u_star_4_integ_com, psd_dataframe_lower_wd_u_star_6_integ_com, psd_dataframe_lower_mass_wd_u_star_integ_com, psd_dataframe_lower_mass_wd_u_star_4_integ_com, psd_dataframe_lower_mass_wd_u_star_6_integ_com, psd_dataframe_lower_wd_u_star_avg_dlogd_integ_com, psd_dataframe_lower_wd_u_star_avg_dlogd_4_integ_com, psd_dataframe_lower_wd_u_star_avg_dlogd_6_integ_com, se_psd_dataframe_lower_wd_u_star_avg_dlogd_integ_com, se_psd_dataframe_lower_wd_u_star_avg_dlogd_4_integ_com, se_psd_dataframe_lower_wd_u_star_avg_dlogd_6_integ_com, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_integ_com, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_integ_com, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6_integ_com, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_integ_com, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_integ_com, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6_integ_com, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_integ_com, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4_integ_com, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_6_integ_com, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_integ_com, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4_integ_com, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6_integ_com, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_integ_com, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4_integ_com, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6_integ_com, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_integ_com, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4_integ_com, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6_integ_com, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_integ_com, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4_integ_com, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6_integ_com, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_integ_com, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4_integ_com, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6_integ_com = mean_fidas_morocco(
    u_star_law, psd_dataframe_lower_aggregate_mor, psd_dataframe_lower_mass_aggregate_mor, sdir_avg15min,
    limits_sectors, dlogd_morocco_integ, '', lower_limit_PSD_bin=5, upper_limit_PSD_bin=15, same_val_as_flux=False, cut_10microns=True,
    mean_norm_as_flux=False)


def mean_diff_flux(correction_fidasU,dlogd,sdir_avg15min,flux_uncer, flux_uncert_mas, F_diffusive_n, F_diffusive_mas, limits_sectors,
                   u_star_law,lower_limit_PSD_bin,upper_limit_PSD_bin,upper_limit_PSD, type_val, norm_as_fidas):
    #correction_fidasU = True  # if we correct fidas upper according to lambdas
    # if norm_as_fidas=True we select only the PSD in which all the bins from 0.421 microns are positive
    # also, for normalization we normalize first each PSD and then we calculate the mean

    # if norm_as_fidas=False we normalize the mean of the PSD. We have two methods, one using positive and neg values
    # or only using positive values in each bin for the mean

    # type_val can be 'all' or 'positive'
    # type_val=all means we use positive and neg values for the mean
    # type_val=positive means we use only positive values for the mean

    # haboob on 6th Sept
    # 6/9 16:00h u*=0.59
    # 6/9 16:15h u*=0.49
    # 6/9 16:30h u*=0.424
    # 26/9 15:15h u*=0.426
    # In order to isolate the PSD of the haboob we change artificially the u* of 6/9 16:30h
    # but this does not have an effect on the other figures
    u_star_la = copy.deepcopy(u_star_law)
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

    F_diffusive_nb = copy.deepcopy(F_diffusive_n)
    F_diffusive_mass = copy.deepcopy(F_diffusive_mas)
    flux_uncert = copy.deepcopy(flux_uncer)
    flux_random_uncert = flux_uncert[0]
    flux_uncert_mass = copy.deepcopy(flux_uncert_mas)
    flux_random_uncert_mass = flux_uncert_mass[0]

    percent_uncert = flux_random_uncert / F_diffusive_nb.iloc[:, :-1]
    percent_uncert_mass = flux_random_uncert_mass / F_diffusive_mass.iloc[:, :-1]
    F_diffusive_wd_u_star_dlogd1, F_diffusive_dlogd_norm1, s_e_dlogd1, s_e_dlogd_norm1, nb_samples_used = PSD_mean(
        F_diffusive_nb, dlogd, '', '', only_normalization=True, last_col=True,
        lower_limit_PSD=False, upper_limit_PSD=False)
    F_diffusive_mass_wd_u_star_dlogd1, F_diffusive_mass_dlogd_norm1, s_e_dlogd1, s_e_dlogd_norm1, nb_samples_used = PSD_mean(
        F_diffusive_mass, dlogd, '', '', only_normalization=True, last_col=True,
        lower_limit_PSD=False, upper_limit_PSD=False)
    flux_random_uncert_norm = percent_uncert * F_diffusive_dlogd_norm1
    flux_random_uncert_mass_norm = percent_uncert_mass * F_diffusive_mass_dlogd_norm1

    if norm_as_fidas == True:
        # Diffusive flux per wind direction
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

    flux_random_uncert.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
    flux_random_uncert_mass.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
    flux_random_uncert_norm.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
    flux_random_uncert_mass_norm.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0], :] = np.nan

    F_diffusive_nb_haboob6sept = copy.deepcopy(F_diffusive_nb)
    F_diffusive_nb_haboob6sept.loc['2019-09-04 00:00:00+00:00':'2019-09-06 15:30:00+00:00'] = np.nan
    F_diffusive_nb_haboob6sept.loc['2019-09-06 18:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    flux_random_uncert_nb_haboob6sept = copy.deepcopy(flux_random_uncert)
    flux_random_uncert_nb_haboob6sept.loc['2019-09-04 00:00:00+00:00':'2019-09-06 15:30:00+00:00'] = np.nan
    flux_random_uncert_nb_haboob6sept.loc['2019-09-06 18:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    flux_random_uncert_nb_norm_haboob6sept = copy.deepcopy(flux_random_uncert_norm)
    flux_random_uncert_nb_norm_haboob6sept.loc['2019-09-04 00:00:00+00:00':'2019-09-06 15:30:00+00:00'] = np.nan
    flux_random_uncert_nb_norm_haboob6sept.loc['2019-09-06 18:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    F_diffusive_nb_haboob4sept = copy.deepcopy(F_diffusive_nb)
    F_diffusive_nb_haboob4sept.loc['2019-09-04 00:00:00+00:00':'2019-09-04 19:00:00+00:00'] = np.nan
    F_diffusive_nb_haboob4sept.loc['2019-09-04 22:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    flux_random_uncert_nb_haboob4sept = copy.deepcopy(flux_random_uncert)
    flux_random_uncert_nb_haboob4sept.loc['2019-09-04 00:00:00+00:00':'2019-09-04 19:00:00+00:00'] = np.nan
    flux_random_uncert_nb_haboob4sept.loc['2019-09-04 22:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    flux_random_uncert_nb_norm_haboob4sept = copy.deepcopy(flux_random_uncert_norm)
    flux_random_uncert_nb_norm_haboob4sept.loc['2019-09-04 00:00:00+00:00':'2019-09-04 19:00:00+00:00'] = np.nan
    flux_random_uncert_nb_norm_haboob4sept.loc['2019-09-04 22:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    F_diffusive_nb.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00'] = np.nan
    F_diffusive_nb.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] = np.nan
    flux_random_uncert.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00'] = np.nan
    flux_random_uncert.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] = np.nan
    flux_random_uncert_norm.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00'] = np.nan
    flux_random_uncert_norm.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] = np.nan

    F_diffusive_mass_haboob6sept = copy.deepcopy(F_diffusive_mass)
    F_diffusive_mass_haboob6sept.loc['2019-09-04 00:00:00+00:00':'2019-09-06 15:30:00+00:00'] = np.nan
    F_diffusive_mass_haboob6sept.loc['2019-09-06 18:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    flux_random_uncert_mass_haboob6sept = copy.deepcopy(flux_random_uncert_mass)
    flux_random_uncert_mass_haboob6sept.loc['2019-09-04 00:00:00+00:00':'2019-09-06 15:30:00+00:00'] = np.nan
    flux_random_uncert_mass_haboob6sept.loc['2019-09-06 18:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    flux_random_uncert_mass_norm_haboob6sept = copy.deepcopy(flux_random_uncert_mass_norm)
    flux_random_uncert_mass_norm_haboob6sept.loc['2019-09-04 00:00:00+00:00':'2019-09-06 15:30:00+00:00'] = np.nan
    flux_random_uncert_mass_norm_haboob6sept.loc['2019-09-06 18:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    F_diffusive_mass_haboob4sept = copy.deepcopy(F_diffusive_mass)
    F_diffusive_mass_haboob4sept.loc['2019-09-04 00:00:00+00:00':'2019-09-04 19:00:00+00:00'] = np.nan
    F_diffusive_mass_haboob4sept.loc['2019-09-04 22:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    flux_random_uncert_mass_haboob4sept = copy.deepcopy(flux_random_uncert_mass)
    flux_random_uncert_mass_haboob4sept.loc['2019-09-04 00:00:00+00:00':'2019-09-04 19:00:00+00:00'] = np.nan
    flux_random_uncert_mass_haboob4sept.loc['2019-09-04 22:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    flux_random_uncert_mass_norm_haboob4sept = copy.deepcopy(flux_random_uncert_mass_norm)
    flux_random_uncert_mass_norm_haboob4sept.loc['2019-09-04 00:00:00+00:00':'2019-09-04 19:00:00+00:00'] = np.nan
    flux_random_uncert_mass_norm_haboob4sept.loc['2019-09-04 22:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    F_diffusive_mass.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00'] = np.nan
    F_diffusive_mass.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] = np.nan
    flux_random_uncert_mass.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00'] = np.nan
    flux_random_uncert_mass.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] = np.nan
    flux_random_uncert_mass_norm.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00'] = np.nan
    flux_random_uncert_mass_norm.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] = np.nan

    if correction_fidasU == False:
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

    # whole campaign
    F_diffusive_nb_wd, F_diffusive_nb_wd_dlogd, F_diffusive_nb_wd_dlogd_norm, F_diffusive_mass_wd, F_diffusive_mass_wd_dlogd, F_diffusive_mass_wd_dlogd_norm = psd_classified_per_wd(
        F_diffusive_nb, F_diffusive_mass, sdir_avg15min, limits_sectors, dlogd, '', '', only_normalization=True,
        last_col=True, lower_limit_PSD=False, upper_limit_PSD=False)
    flux_random_uncert_nb_wd = variable_classified_per_wd(flux_random_uncert, sdir_avg15min, limits_sectors)
    flux_random_uncert_mass_wd = variable_classified_per_wd(flux_random_uncert_mass, sdir_avg15min, limits_sectors)
    flux_random_uncert_nb_norm_wd = variable_classified_per_wd(flux_random_uncert_norm, sdir_avg15min, limits_sectors)
    flux_random_uncert_mass_norm_wd = variable_classified_per_wd(flux_random_uncert_mass_norm, sdir_avg15min,
                                                                 limits_sectors)

    # haboob 4th sept
    F_diffusive_nb_wd_4, F_diffusive_nb_wd_dlogd_4, F_diffusive_nb_wd_dlogd_norm_4, F_diffusive_mass_wd_4, F_diffusive_mass_wd_dlogd_4, F_diffusive_mass_wd_dlogd_norm_4 = psd_classified_per_wd(
        F_diffusive_nb_haboob4sept, F_diffusive_mass_haboob4sept, sdir_avg15min, limits_sectors, dlogd, '', '',
        only_normalization=True,
        last_col=True, lower_limit_PSD=False, upper_limit_PSD=False)
    flux_random_uncert_nb_wd_4 = variable_classified_per_wd(flux_random_uncert_nb_haboob4sept, sdir_avg15min,
                                                            limits_sectors)
    flux_random_uncert_mass_wd_4 = variable_classified_per_wd(flux_random_uncert_mass_haboob4sept, sdir_avg15min,
                                                              limits_sectors)
    flux_random_uncert_nb_norm_wd_4 = variable_classified_per_wd(flux_random_uncert_nb_norm_haboob4sept, sdir_avg15min,
                                                                 limits_sectors)
    flux_random_uncert_mass_norm_wd_4 = variable_classified_per_wd(flux_random_uncert_mass_norm_haboob4sept,
                                                                   sdir_avg15min, limits_sectors)

    # haboob 6th sept
    F_diffusive_nb_wd_6, F_diffusive_nb_wd_dlogd_6, F_diffusive_nb_wd_dlogd_norm_6, F_diffusive_mass_wd_6, F_diffusive_mass_wd_dlogd_6, F_diffusive_mass_wd_dlogd_norm_6 = psd_classified_per_wd(
        F_diffusive_nb_haboob6sept, F_diffusive_mass_haboob6sept, sdir_avg15min, limits_sectors, dlogd, '', '',
        only_normalization=True,
        last_col=True, lower_limit_PSD=False, upper_limit_PSD=False)
    flux_random_uncert_nb_wd_6 = variable_classified_per_wd(flux_random_uncert_nb_haboob6sept, sdir_avg15min,
                                                            limits_sectors)
    flux_random_uncert_mass_wd_6 = variable_classified_per_wd(flux_random_uncert_mass_haboob6sept, sdir_avg15min,
                                                              limits_sectors)
    flux_random_uncert_nb_norm_wd_6 = variable_classified_per_wd(flux_random_uncert_nb_norm_haboob6sept, sdir_avg15min,
                                                                 limits_sectors)
    flux_random_uncert_mass_norm_wd_6 = variable_classified_per_wd(flux_random_uncert_mass_norm_haboob6sept,
                                                                   sdir_avg15min, limits_sectors)

    if correction_fidasU == False:
        flux_syst_uncert_nb_wd = variable_classified_per_wd(flux_syst_uncert, sdir_avg15min, limits_sectors)
        flux_syst_uncert_mass_wd = variable_classified_per_wd(flux_syst_uncert_mass, sdir_avg15min,
                                                              limits_sectors)
        flux_syst_uncert_nb_wd_4 = variable_classified_per_wd(flux_syst_uncert_nb_haboob4sept, sdir_avg15min,
                                                              limits_sectors)
        flux_syst_uncert_mass_wd_4 = variable_classified_per_wd(flux_syst_uncert_mass_haboob4sept,
                                                                sdir_avg15min, limits_sectors)
        flux_syst_uncert_nb_wd_6 = variable_classified_per_wd(flux_syst_uncert_nb_haboob6sept, sdir_avg15min,
                                                              limits_sectors)
        flux_syst_uncert_mass_wd_6 = variable_classified_per_wd(flux_syst_uncert_mass_haboob6sept, sdir_avg15min,
                                                                limits_sectors)

    # We remove the finner mode to normalize the PSD
    # F_diffusive_nb_wd, F_diffusive_nb_wd_dlogd_lim, F_diffusive_nb_wd_dlogd_norm_lim, F_diffusive_mass_wd, F_diffusive_mass_wd_dlogd_lim, F_diffusive_mass_wd_dlogd_norm_lim=psd_classified_per_wd(F_diffusive_nb,F_diffusive_mass,sdir_avg15min,limits_sectors,dlogd,lower_limit_PSD_bin,'',only_normalization=True,last_col=True,lower_limit_PSD=True,upper_limit_PSD=False)

    # We remove the finner mode and cut in 10 microns to normalize the PSD
    # F_diffusive_nb_wd, F_diffusive_nb_wd_dlogd_lim, F_diffusive_nb_wd_dlogd_norm_lim, F_diffusive_mass_wd, F_diffusive_mass_wd_dlogd_lim, F_diffusive_mass_wd_dlogd_norm_lim=psd_classified_per_wd(F_diffusive_nb,F_diffusive_mass,sdir_avg15min,limits_sectors,dlogd,lower_limit_PSD_bin,upper_limit_PSD_bin,only_normalization=True,last_col=True,lower_limit_PSD=True,upper_limit_PSD=True)

    ######## F_diffusive per wind direction and per u_star ###########
    # First we separate data according to wind direction and u_star
    # whole campaign
    F_diffusive_nb_wd_u_star, F_diffusive_mass_wd_u_star = psd_per_wind_direction_per_u_star_or_zeta(F_diffusive_nb_wd,
                                                                                                     F_diffusive_mass_wd,
                                                                                                     indexes_timestamps,
                                                                                                     limits_sectors)
    flux_random_uncert_nb_wd_u_star = variable_classified_per_wd_per_interval_ustar(flux_random_uncert_nb_wd,
                                                                                    limits_sectors, indexes_timestamps)
    flux_random_uncert_mass_wd_u_star = variable_classified_per_wd_per_interval_ustar(flux_random_uncert_mass_wd,
                                                                                      limits_sectors,
                                                                                      indexes_timestamps)
    flux_random_uncert_nb_norm_wd_u_star = variable_classified_per_wd_per_interval_ustar(flux_random_uncert_nb_norm_wd,
                                                                                         limits_sectors,
                                                                                         indexes_timestamps)
    flux_random_uncert_mass_norm_wd_u_star = variable_classified_per_wd_per_interval_ustar(
        flux_random_uncert_mass_norm_wd, limits_sectors, indexes_timestamps)

    # haboob 4th sept
    F_diffusive_nb_wd_u_star_4, F_diffusive_mass_wd_u_star_4 = psd_per_wind_direction_per_u_star_or_zeta(
        F_diffusive_nb_wd_4, F_diffusive_mass_wd_4, indexes_timestamps4sept, limits_sectors)
    flux_random_uncert_nb_wd_u_star_4 = variable_classified_per_wd_per_interval_ustar(flux_random_uncert_nb_wd_4,
                                                                                      limits_sectors,
                                                                                      indexes_timestamps4sept)
    flux_random_uncert_mass_wd_u_star_4 = variable_classified_per_wd_per_interval_ustar(flux_random_uncert_mass_wd_4,
                                                                                        limits_sectors,
                                                                                        indexes_timestamps4sept)
    flux_random_uncert_nb_norm_wd_u_star_4 = variable_classified_per_wd_per_interval_ustar(
        flux_random_uncert_nb_norm_wd_4, limits_sectors, indexes_timestamps4sept)
    flux_random_uncert_mass_norm_wd_u_star_4 = variable_classified_per_wd_per_interval_ustar(
        flux_random_uncert_mass_norm_wd_4, limits_sectors, indexes_timestamps4sept)

    # haboob 6th sept
    F_diffusive_nb_wd_u_star_6, F_diffusive_mass_wd_u_star_6 = psd_per_wind_direction_per_u_star_or_zeta(
        F_diffusive_nb_wd_6, F_diffusive_mass_wd_6, indexes_timestamps6sept, limits_sectors)
    flux_random_uncert_nb_wd_u_star_6 = variable_classified_per_wd_per_interval_ustar(flux_random_uncert_nb_wd_6,
                                                                                      limits_sectors,
                                                                                      indexes_timestamps6sept)
    flux_random_uncert_mass_wd_u_star_6 = variable_classified_per_wd_per_interval_ustar(flux_random_uncert_mass_wd_6,
                                                                                        limits_sectors,
                                                                                        indexes_timestamps6sept)
    flux_random_uncert_nb_norm_wd_u_star_6 = variable_classified_per_wd_per_interval_ustar(
        flux_random_uncert_nb_norm_wd_6, limits_sectors, indexes_timestamps6sept)
    flux_random_uncert_mass_norm_wd_u_star_6 = variable_classified_per_wd_per_interval_ustar(
        flux_random_uncert_mass_norm_wd_6, limits_sectors, indexes_timestamps6sept)

    # F_diffusive_dlogd per wind direction and per u_star
    # F_diffusive_nb_wd_u_star_dlogd, F_diffusive_mass_wd_u_star_dlogd = psd_per_wind_direction_per_u_star_or_zeta(
    #    F_diffusive_nb_wd_dlogd, F_diffusive_mass_wd_dlogd, indexes_timestamps, limits_sectors)
    if correction_fidasU == False:
        flux_syst_uncert_nb_wd_u_star = variable_classified_per_wd_per_interval_ustar(flux_syst_uncert_nb_wd,
                                                                                      limits_sectors,
                                                                                      indexes_timestamps)
        flux_syst_uncert_mass_wd_u_star = variable_classified_per_wd_per_interval_ustar(
            flux_syst_uncert_mass_wd, limits_sectors, indexes_timestamps)

        flux_syst_uncert_nb_wd_u_star_4 = variable_classified_per_wd_per_interval_ustar(
            flux_syst_uncert_nb_wd_4, limits_sectors, indexes_timestamps4sept)
        flux_syst_uncert_mass_wd_u_star_4 = variable_classified_per_wd_per_interval_ustar(
            flux_syst_uncert_mass_wd_4, limits_sectors, indexes_timestamps4sept)

        flux_syst_uncert_nb_wd_u_star_6 = variable_classified_per_wd_per_interval_ustar(flux_syst_uncert_nb_wd_6,
                                                                                        limits_sectors,
                                                                                        indexes_timestamps6sept)
        flux_syst_uncert_mass_wd_u_star_6 = variable_classified_per_wd_per_interval_ustar(flux_syst_uncert_mass_wd_6,
                                                                                          limits_sectors,
                                                                                          indexes_timestamps6sept)

    if norm_as_fidas == False:
        # We calculate the mean PSD of diffusive flux per wd and u_star taking into account all values in each bin
        F_diffusive_nb_wd_u_star_avg_dlogd, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_nb_wd_u_star_avg_dlogd, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd = flux_wd_u_star_or_zeta_avg(
            F_diffusive_nb_wd_u_star, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps, type_val,
            only_normalization=False, last_col=True, lower_limit_PSD=True, upper_limit_PSD=False)
        F_diffusive_mass_wd_u_star_avg_dlogd, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_mass_wd_u_star_avg_dlogd, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd = flux_wd_u_star_or_zeta_avg(
            F_diffusive_mass_wd_u_star, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps, type_val,
            only_normalization=False, last_col=True, lower_limit_PSD=True, upper_limit_PSD=False)
    else:

        # We first normalize each PSD per timestamp and then we do the mean and calculate the mean normalized PSD
        # Then we calculate the mean per wind direction and u_star normalizing with the finner mode and without it
        # but first we delete all the PSD in which the total amount of particles is negative
        # def filter_neg_val(F_diffusive_nb_wd_u_star):
        #    for i in range(len(F_diffusive_nb_wd_u_star)):
        #        for j in range(len(F_diffusive_nb_wd_u_star[i])):
        #            F_diffusive_nb_wd_u_star[i][j][F_diffusive_nb_wd_u_star[i][j].Cn < 0]=np.nan
        #    return F_diffusive_nb_wd_u_star

        # F_diffusive_nb_wd_u_star=filter_neg_val(F_diffusive_nb_wd_u_star)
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
        flux_random_uncert_nb_wd_u_star_avg_dlogd, flux_random_uncert_mass_wd_u_star_avg_dlogd, flux_random_uncert_nb_wd_u_star_avg_dlogd_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_norm, nb_samples_unc = flux_uncert_wd_u_star_avg_with_norm(
            flux_random_uncert_nb_wd_u_star, flux_random_uncert_nb_norm_wd_u_star,
            flux_random_uncert_mass_wd_u_star, flux_random_uncert_mass_norm_wd_u_star,
            limits_sectors, indexes_timestamps, dlogd)

        # haboob 4th sept
        F_diffusive_nb_wd_u_star_avg_dlogd_4, F_diffusive_nb_wd_u_star_avg_dlogd_norm_4, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4, se_F_diffusive_nb_wd_u_star_avg_dlogd_4, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_4, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_4 = psd_wd_u_star_or_zeta_avg(
            F_diffusive_nb_wd_u_star_4, dlogd, lower_limit_PSD_bin, upper_limit_PSD_bin, limits_sectors, indexes_timestamps4sept,
            upper_limit_PSD=upper_limit_PSD)
        F_diffusive_mass_wd_u_star_avg_dlogd_4, F_diffusive_mass_wd_u_star_avg_dlogd_norm_4, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4, se_F_diffusive_mass_wd_u_star_avg_dlogd_4, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_4, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_4 = psd_wd_u_star_or_zeta_avg(
            F_diffusive_mass_wd_u_star_4, dlogd, lower_limit_PSD_bin, upper_limit_PSD_bin, limits_sectors, indexes_timestamps4sept,
            upper_limit_PSD=upper_limit_PSD)
        # flux_random_uncert_nb_wd_u_star_avg_dlogd_4, flux_random_uncert_mass_wd_u_star_avg_dlogd_4,flux_random_uncert_nb_wd_u_star_avg_dlogd_4_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_4_norm, nb_samples_4 = flux_uncert_wd_u_star_avg(
        #    flux_random_uncert_nb_wd_u_star_4,flux_random_uncert_mass_wd_u_star_4, limits_sectors, indexes_timestamps4sept,dlogd)
        # flux_random_uncert_nb_wd_u_star_avg_dlogd_4, flux_random_uncert_mass_wd_u_star_avg_dlogd_4, nb_samples_4 = flux_uncert_wd_u_star_avg2(
        #    flux_random_uncert_nb_wd_u_star_4,flux_random_uncert_mass_wd_u_star_4, limits_sectors, indexes_timestamps4sept,dlogd)
        # flux_random_uncert_nb_wd_u_star_avg_dlogd_4_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_4_norm=flux_uncert_wd_u_star_avg_norm(flux_random_uncert_nb_wd_u_star_avg_dlogd_4,flux_random_uncert_mass_wd_u_star_avg_dlogd_4,F_diffusive_nb_wd_u_star_avg_dlogd_4,F_diffusive_mass_wd_u_star_avg_dlogd_4,F_diffusive_nb_wd_u_star_avg_dlogd_norm_4,F_diffusive_mass_wd_u_star_avg_dlogd_norm_4)
        flux_random_uncert_nb_wd_u_star_avg_dlogd_4, flux_random_uncert_mass_wd_u_star_avg_dlogd_4, flux_random_uncert_nb_wd_u_star_avg_dlogd_4_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_4_norm, nb_samples_4 = flux_uncert_wd_u_star_avg_with_norm(
            flux_random_uncert_nb_wd_u_star_4, flux_random_uncert_nb_norm_wd_u_star_4,
            flux_random_uncert_mass_wd_u_star_4, flux_random_uncert_mass_norm_wd_u_star_4, limits_sectors,
            indexes_timestamps4sept, dlogd)

        # haboob 6th sept
        F_diffusive_nb_wd_u_star_avg_dlogd_6, F_diffusive_nb_wd_u_star_avg_dlogd_norm_6, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6, se_F_diffusive_nb_wd_u_star_avg_dlogd_6, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_6, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_6 = psd_wd_u_star_or_zeta_avg(
            F_diffusive_nb_wd_u_star_6, dlogd, lower_limit_PSD_bin, upper_limit_PSD_bin, limits_sectors, indexes_timestamps6sept,
            upper_limit_PSD=upper_limit_PSD)
        F_diffusive_mass_wd_u_star_avg_dlogd_6, F_diffusive_mass_wd_u_star_avg_dlogd_norm_6, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6, se_F_diffusive_mass_wd_u_star_avg_dlogd_6, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_6, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_6 = psd_wd_u_star_or_zeta_avg(
            F_diffusive_mass_wd_u_star_6, dlogd, lower_limit_PSD_bin, upper_limit_PSD_bin, limits_sectors, indexes_timestamps6sept,
            upper_limit_PSD=upper_limit_PSD)
        # flux_random_uncert_nb_wd_u_star_avg_dlogd_6, flux_random_uncert_mass_wd_u_star_avg_dlogd_6,flux_random_uncert_nb_wd_u_star_avg_dlogd_6_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_6_norm, nb_samples_6 = flux_uncert_wd_u_star_avg(
        #    flux_random_uncert_nb_wd_u_star_6,flux_random_uncert_mass_wd_u_star_6, limits_sectors, indexes_timestamps6sept,dlogd)

        # flux_random_uncert_nb_wd_u_star_avg_dlogd_6, flux_random_uncert_mass_wd_u_star_avg_dlogd_6,nb_samples_6 = flux_uncert_wd_u_star_avg2(
        #    flux_random_uncert_nb_wd_u_star_6,flux_random_uncert_mass_wd_u_star_6, limits_sectors, indexes_timestamps6sept,dlogd)

        # flux_random_uncert_nb_wd_u_star_avg_dlogd_6_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_6_norm=flux_uncert_wd_u_star_avg_norm(flux_random_uncert_nb_wd_u_star_avg_dlogd_6,flux_random_uncert_mass_wd_u_star_avg_dlogd_6,F_diffusive_nb_wd_u_star_avg_dlogd_6,F_diffusive_mass_wd_u_star_avg_dlogd_6,F_diffusive_nb_wd_u_star_avg_dlogd_norm_6,F_diffusive_mass_wd_u_star_avg_dlogd_norm_6)
        flux_random_uncert_nb_wd_u_star_avg_dlogd_6, flux_random_uncert_mass_wd_u_star_avg_dlogd_6, flux_random_uncert_nb_wd_u_star_avg_dlogd_6_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_6_norm, nb_samples_6 = flux_uncert_wd_u_star_avg_with_norm(
            flux_random_uncert_nb_wd_u_star_6, flux_random_uncert_nb_norm_wd_u_star_6,
            flux_random_uncert_mass_wd_u_star_6, flux_random_uncert_mass_norm_wd_u_star_6, limits_sectors,
            indexes_timestamps6sept, dlogd)

        total_error_nb, total_error_nb_norm, total_error_mass, total_error_mass_norm = flux_total_uncert_wd_u_star_avg(
            flux_random_uncert_nb_wd_u_star_avg_dlogd, se_F_diffusive_nb_wd_u_star_avg_dlogd,
            flux_random_uncert_nb_wd_u_star_avg_dlogd_norm,
            se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, flux_random_uncert_mass_wd_u_star_avg_dlogd,
            se_F_diffusive_mass_wd_u_star_avg_dlogd, flux_random_uncert_mass_wd_u_star_avg_dlogd_norm,
            se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim)
        total_error_nb_4, total_error_nb_norm_4, total_error_mass_4, total_error_mass_norm_4 = flux_total_uncert_wd_u_star_avg(
            flux_random_uncert_nb_wd_u_star_avg_dlogd_4, se_F_diffusive_nb_wd_u_star_avg_dlogd_4,
            flux_random_uncert_nb_wd_u_star_avg_dlogd_4_norm,
            se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4, flux_random_uncert_mass_wd_u_star_avg_dlogd_4,
            se_F_diffusive_mass_wd_u_star_avg_dlogd_4, flux_random_uncert_mass_wd_u_star_avg_dlogd_4_norm,
            se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4)
        total_error_nb_6, total_error_nb_norm_6, total_error_mass_6, total_error_mass_norm_6 = flux_total_uncert_wd_u_star_avg(
            flux_random_uncert_nb_wd_u_star_avg_dlogd_6, se_F_diffusive_nb_wd_u_star_avg_dlogd_6,
            flux_random_uncert_nb_wd_u_star_avg_dlogd_6_norm,
            se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6, flux_random_uncert_mass_wd_u_star_avg_dlogd_6,
            se_F_diffusive_mass_wd_u_star_avg_dlogd_6, flux_random_uncert_mass_wd_u_star_avg_dlogd_6_norm,
            se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6)

        if correction_fidasU == False:
            flux_syst_uncert_nb_wd_u_star_avg_dlogd, flux_syst_uncert_mass_wd_u_star_avg_dlogd, flux_syst_uncert_nb_wd_u_star_avg_dlogd_norm, flux_syst_uncert_mass_wd_u_star_avg_dlogd_norm, nb_samples_unc = flux_uncert_syst_wd_u_star_avg(
                flux_syst_uncert_nb_wd_u_star, flux_syst_uncert_mass_wd_u_star, limits_sectors,
                indexes_timestamps, dlogd)
            flux_syst_uncert_nb_wd_u_star_avg_dlogd_4, flux_syst_uncert_mass_wd_u_star_avg_dlogd_4, flux_syst_uncert_nb_wd_u_star_avg_dlogd_4_norm, flux_syst_uncert_mass_wd_u_star_avg_dlogd_4_norm, nb_samples_4 = flux_uncert_syst_wd_u_star_avg(
                flux_syst_uncert_nb_wd_u_star_4, flux_syst_uncert_mass_wd_u_star_4, limits_sectors,
                indexes_timestamps4sept, dlogd)
            flux_syst_uncert_nb_wd_u_star_avg_dlogd_6, flux_syst_uncert_mass_wd_u_star_avg_dlogd_6, flux_syst_uncert_nb_wd_u_star_avg_dlogd_6_norm, flux_syst_uncert_mass_wd_u_star_avg_dlogd_6_norm, nb_samples_6 = flux_uncert_wd_u_star_avg(
                flux_syst_uncert_nb_wd_u_star_6, flux_syst_uncert_mass_wd_u_star_6, limits_sectors,
                indexes_timestamps6sept, dlogd)
            total_uncert_nb, total_uncert_nb_norm, total_uncert_mass, total_uncert_mass_norm = flux_total_uncert_wd_u_star_avg(
                flux_syst_uncert_nb_wd_u_star_avg_dlogd, flux_random_uncert_nb_wd_u_star_avg_dlogd,
                flux_syst_uncert_nb_wd_u_star_avg_dlogd_norm, flux_random_uncert_nb_wd_u_star_avg_dlogd_norm,
                flux_syst_uncert_mass_wd_u_star_avg_dlogd, flux_random_uncert_mass_wd_u_star_avg_dlogd,
                flux_syst_uncert_mass_wd_u_star_avg_dlogd_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_norm)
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

            total_error_nb, total_error_nb_norm, total_error_mass, total_error_mass_norm = flux_total_uncert_wd_u_star_avg(
                total_uncert_nb, se_F_diffusive_nb_wd_u_star_avg_dlogd, total_uncert_nb_norm,
                se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, total_uncert_mass,
                se_F_diffusive_mass_wd_u_star_avg_dlogd, total_uncert_mass_norm,
                se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim)
            total_error_nb_4, total_error_nb_norm_4, total_error_mass_4, total_error_mass_norm_4 = flux_total_uncert_wd_u_star_avg(
                total_uncert_nb_4, se_F_diffusive_nb_wd_u_star_avg_dlogd_4, total_uncert_nb_norm_4,
                se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4, total_uncert_mass_4,
                se_F_diffusive_mass_wd_u_star_avg_dlogd_4, total_uncert_mass_norm_4,
                se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4)
            total_error_nb_6, total_error_nb_norm_6, total_error_mass_6, total_error_mass_norm_6 = flux_total_uncert_wd_u_star_avg(
                total_uncert_nb_6, se_F_diffusive_nb_wd_u_star_avg_dlogd_6, total_uncert_nb_norm_6,
                se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6, total_uncert_mass_6,
                se_F_diffusive_mass_wd_u_star_avg_dlogd_6, total_uncert_mass_norm_6,
                se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6)

    return nb_samples_unc, total_error_nb, total_error_nb_norm, total_error_mass, total_error_mass_norm, total_error_nb_4, total_error_nb_norm_4, total_error_mass_4, total_error_mass_norm_4, total_error_nb_6, total_error_nb_norm_6, total_error_mass_6, total_error_mass_norm_6, F_diffusive_nb_wd_u_star, F_diffusive_nb_wd_u_star_4, F_diffusive_nb_wd_u_star_6, F_diffusive_mass_wd_u_star, F_diffusive_mass_wd_u_star_4, F_diffusive_mass_wd_u_star_6, F_diffusive_nb_wd_u_star_avg_dlogd, F_diffusive_nb_wd_u_star_avg_dlogd_4, F_diffusive_nb_wd_u_star_avg_dlogd_6, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6, se_F_diffusive_nb_wd_u_star_avg_dlogd, se_F_diffusive_nb_wd_u_star_avg_dlogd_4, se_F_diffusive_nb_wd_u_star_avg_dlogd_6, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_4, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_6, F_diffusive_mass_wd_u_star_avg_dlogd, F_diffusive_mass_wd_u_star_avg_dlogd_4, F_diffusive_mass_wd_u_star_avg_dlogd_6, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6, se_F_diffusive_mass_wd_u_star_avg_dlogd, se_F_diffusive_mass_wd_u_star_avg_dlogd_4, se_F_diffusive_mass_wd_u_star_avg_dlogd_6, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_4, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_6, flux_random_uncert_nb_wd_u_star_avg_dlogd, flux_random_uncert_mass_wd_u_star_avg_dlogd, flux_random_uncert_nb_wd_u_star_avg_dlogd_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_norm, flux_random_uncert_nb_wd_u_star_avg_dlogd_4, flux_random_uncert_mass_wd_u_star_avg_dlogd_4, flux_random_uncert_nb_wd_u_star_avg_dlogd_4_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_4_norm, flux_random_uncert_nb_wd_u_star_avg_dlogd_6, flux_random_uncert_mass_wd_u_star_avg_dlogd_6, flux_random_uncert_nb_wd_u_star_avg_dlogd_6_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_6_norm

# Mean diffusive flux Morocco full range
nb_samples_unc, total_error_nb, total_error_nb_norm, total_error_mass, total_error_mass_norm, total_error_nb_4, total_error_nb_norm_4, total_error_mass_4, total_error_mass_norm_4, total_error_nb_6, total_error_nb_norm_6, total_error_mass_6, total_error_mass_norm_6, F_diffusive_nb_wd_u_star, F_diffusive_nb_wd_u_star_4, F_diffusive_nb_wd_u_star_6, F_diffusive_mass_wd_u_star, F_diffusive_mass_wd_u_star_4, F_diffusive_mass_wd_u_star_6, F_diffusive_nb_wd_u_star_avg_dlogd, F_diffusive_nb_wd_u_star_avg_dlogd_4, F_diffusive_nb_wd_u_star_avg_dlogd_6, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6, se_F_diffusive_nb_wd_u_star_avg_dlogd, se_F_diffusive_nb_wd_u_star_avg_dlogd_4, se_F_diffusive_nb_wd_u_star_avg_dlogd_6, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_4, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_6, F_diffusive_mass_wd_u_star_avg_dlogd, F_diffusive_mass_wd_u_star_avg_dlogd_4, F_diffusive_mass_wd_u_star_avg_dlogd_6, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6, se_F_diffusive_mass_wd_u_star_avg_dlogd, se_F_diffusive_mass_wd_u_star_avg_dlogd_4, se_F_diffusive_mass_wd_u_star_avg_dlogd_6, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_4, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_6, flux_random_uncert_nb_wd_u_star_avg_dlogd, flux_random_uncert_mass_wd_u_star_avg_dlogd, flux_random_uncert_nb_wd_u_star_avg_dlogd_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_norm, flux_random_uncert_nb_wd_u_star_avg_dlogd_4, flux_random_uncert_mass_wd_u_star_avg_dlogd_4, flux_random_uncert_nb_wd_u_star_avg_dlogd_4_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_4_norm, flux_random_uncert_nb_wd_u_star_avg_dlogd_6, flux_random_uncert_mass_wd_u_star_avg_dlogd_6, flux_random_uncert_nb_wd_u_star_avg_dlogd_6_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_6_norm = mean_diff_flux(
    correction_fidasU,dlogd_morocco_integ,sdir_avg15min, flux_uncert_nb, flux_uncert_mass, F_diffusive_nb_aggregate_mor, F_diffusive_mass_aggregate_mor, limits_sectors, u_star_law,
    lower_limit_PSD_bin=lower_limit_PSD_bin_integ_mor,upper_limit_PSD_bin='',upper_limit_PSD=False,type_val='', norm_as_fidas=True)
# Mean diffusive flux Morocco size range in common with Iceland
nb_samples_unc_com, total_error_nb_com, total_error_nb_norm_com, total_error_mass_com, total_error_mass_norm_com, total_error_nb_4_com, total_error_nb_norm_4_com, total_error_mass_4_com, total_error_mass_norm_4_com, total_error_nb_6_com, total_error_nb_norm_6_com, total_error_mass_6_com, total_error_mass_norm_6_com, F_diffusive_nb_wd_u_star_com, F_diffusive_nb_wd_u_star_4_com, F_diffusive_nb_wd_u_star_6_com, F_diffusive_mass_wd_u_star_com, F_diffusive_mass_wd_u_star_4_com, F_diffusive_mass_wd_u_star_6_com, F_diffusive_nb_wd_u_star_avg_dlogd_com, F_diffusive_nb_wd_u_star_avg_dlogd_4_com, F_diffusive_nb_wd_u_star_avg_dlogd_6_com, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_com, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4_com, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6_com, se_F_diffusive_nb_wd_u_star_avg_dlogd_com, se_F_diffusive_nb_wd_u_star_avg_dlogd_4_com, se_F_diffusive_nb_wd_u_star_avg_dlogd_6_com, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_com, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4_com, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6_com, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_com, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_4_com, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_6_com, F_diffusive_mass_wd_u_star_avg_dlogd_com, F_diffusive_mass_wd_u_star_avg_dlogd_4_com, F_diffusive_mass_wd_u_star_avg_dlogd_6_com, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_com, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4_com, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6_com, se_F_diffusive_mass_wd_u_star_avg_dlogd_com, se_F_diffusive_mass_wd_u_star_avg_dlogd_4_com, se_F_diffusive_mass_wd_u_star_avg_dlogd_6_com, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_com, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4_com, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6_com, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_com, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_4_com, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_6_com, flux_random_uncert_nb_wd_u_star_avg_dlogd_com, flux_random_uncert_mass_wd_u_star_avg_dlogd_com, flux_random_uncert_nb_wd_u_star_avg_dlogd_norm_com, flux_random_uncert_mass_wd_u_star_avg_dlogd_norm_com, flux_random_uncert_nb_wd_u_star_avg_dlogd_4_com, flux_random_uncert_mass_wd_u_star_avg_dlogd_4_com, flux_random_uncert_nb_wd_u_star_avg_dlogd_4_norm_com, flux_random_uncert_mass_wd_u_star_avg_dlogd_4_norm_com, flux_random_uncert_nb_wd_u_star_avg_dlogd_6_com, flux_random_uncert_mass_wd_u_star_avg_dlogd_6_com, flux_random_uncert_nb_wd_u_star_avg_dlogd_6_norm_com, flux_random_uncert_mass_wd_u_star_avg_dlogd_6_norm_com = mean_diff_flux(
    correction_fidasU,dlogd_morocco_integ,sdir_avg15min, flux_uncert_nb, flux_uncert_mass, F_diffusive_nb_aggregate_mor, F_diffusive_mass_aggregate_mor, limits_sectors, u_star_law,
    lower_limit_PSD_bin=5,upper_limit_PSD_bin=15,upper_limit_PSD=True,type_val='', norm_as_fidas=True)
#
# plt.rc('ytick', labelsize=20)
# plt.rc('xtick', labelsize=20)
#
#
# def plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm(title, lab_var_top, lab_var_bottom,
#                                                                         psd_dataframe_lower_wd_u_star_avg_dlog,
#                                                                         psd_dataframe_lower_wd_u_star_avg_dlog_4,
#                                                                         psd_dataframe_lower_wd_u_star_avg_dlog_6,
#                                                                         se_psd_dataframe_lower_wd_u_star_avg_dlog,
#                                                                         se_psd_dataframe_lower_wd_u_star_avg_dlog_4,
#                                                                         se_psd_dataframe_lower_wd_u_star_avg_dlog_6,
#                                                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
#                                                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4,
#                                                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6,
#                                                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
#                                                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4,
#                                                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6,
#                                                                         nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd,
#                                                                         nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4,
#                                                                         nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_6,
#                                                                         lower_limit_PSD_bin, upper_limit_PSD_bin,
#                                                                         diameters, u_star_law, type_mean_diam,
#                                                                         type_events, path_folder, name):
#     # title can be 'Upper fidas', 'Lower fidas' or 'Diffusive flux'
#     # type_mean_diam=='mean' or type_mean_diam=='log_mean'
#     # If we choose mean this means we use the intermediate value between the two ends of each size interval
#     # if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
#     mean_log_diam = np.sqrt(diameters.diam_min * diameters.diam_max)
#     # mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
#     #            np.log(diameters.diam_max) - np.log(diameters.diam_min))
#     # lab='dN/dlogd (# m⁻³)' or 'Norm. dN/dlogd' or 'dM/dlogd (μgm⁻³)' or 'Norm. dM/dlogd'
#     # type_events can be 'haboobs' or 'regular' or 'all'
#     psd_dataframe_lower_wd_u_star_avg_dlogd = copy.deepcopy(psd_dataframe_lower_wd_u_star_avg_dlog)
#     se_psd_dataframe_lower_wd_u_star_avg_dlogd = copy.deepcopy(se_psd_dataframe_lower_wd_u_star_avg_dlog)
#
#     psd_dataframe_lower_wd_u_star_avg_dlogd_4 = copy.deepcopy(psd_dataframe_lower_wd_u_star_avg_dlog_4)
#     se_psd_dataframe_lower_wd_u_star_avg_dlogd_4 = copy.deepcopy(se_psd_dataframe_lower_wd_u_star_avg_dlog_4)
#
#     psd_dataframe_lower_wd_u_star_avg_dlogd_6 = copy.deepcopy(psd_dataframe_lower_wd_u_star_avg_dlog_6)
#     se_psd_dataframe_lower_wd_u_star_avg_dlogd_6 = copy.deepcopy(se_psd_dataframe_lower_wd_u_star_avg_dlog_6)
#
#     if lower_limit_PSD_bin == 10: #for original size bin resolution the anthropogenic mode corresponds to the 10th bin
#         t = 3
#     elif (lower_limit_PSD_bin == 5):
#         t = 2
#     elif (lower_limit_PSD_bin == 3) or (lower_limit_PSD_bin == 2):
#         t = 1
#
#     # This is to remove the part of the PSD in which the fidas is not efficient:
#     for s in range(len(psd_dataframe_lower_wd_u_star_avg_dlogd)):
#         psd_dataframe_lower_wd_u_star_avg_dlogd[s].iloc[:, 0:t] = np.nan
#         se_psd_dataframe_lower_wd_u_star_avg_dlogd[s].iloc[:, 0:t] = np.nan
#
#         psd_dataframe_lower_wd_u_star_avg_dlogd_4[s].iloc[:, 0:t] = np.nan
#         se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[s].iloc[:, 0:t] = np.nan
#
#         psd_dataframe_lower_wd_u_star_avg_dlogd_6[s].iloc[:, 0:t] = np.nan
#         se_psd_dataframe_lower_wd_u_star_avg_dlogd_6[s].iloc[:, 0:t] = np.nan
#
#     if title == 'FidasL concentrations' or title == 'FidasU concentrations':
#         labels_u_star_intervals = np.sort(u_star_law.intervals.unique())
#         labels_u_star_intervals = labels_u_star_intervals[0:-1]
#     else:
#         # For Diffusive flux we only plot from friction vel >0.2m/s
#         labels_u_star_intervals = ['(0.15, 0.2]', '(0.2, 0.25]', '(0.25, 0.3]', '(0.3, 0.35]', '(0.35, 0.43]']
#
#     if lab_var_top == 'dN/dln$\mathregular{D_i}$ (# m⁻³)':
#         # y_top0 = 0.46
#         y_top0 = 0.464
#         y_bottom0 = 0.31
#         # y_bottom0 = 0.33
#         x_left0 = 0.295
#         x_right0 = 0.474
#         x_left1 = 0.718
#         x_right1 = 0.897
#         colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
#                       'black']
#         # marks=["-v","-D","-8","-s","-p","-^","-*","-d","-h","->"]
#         ymin_top = 10 ** 3
#         ymax_top = 6 * 10 ** 8
#     elif lab_var_top == 'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)' or lab_var_top == 'd|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)':
#         if title == 'Dry deposition flux':
#             y_top0 = 0.464
#             # y_bottom0 = 0.30
#             y_bottom0 = 0.31
#             x_left0 = 0.158  # 0.295
#             x_right0 = 0.327  # 0.474
#             x_left1 = 0.581  # 0.718
#             x_right1 = 0.750  # 0.897
#             ymax_top = 2 * 10 ** 8
#         else:
#             y_top0 = 0.464
#             # y_bottom0 = 0.30
#             y_bottom0 = 0.31
#             x_left0 = 0.295
#             x_right0 = 0.474
#             x_left1 = 0.718
#             x_right1 = 0.897
#             ymax_top = 6 * 10 ** 7
#         ymin_top = 10 ** 3
#         colors_lab = ['lightseagreen', 'gold', 'darkorange', 'red', 'brown']
#         # ,'darkslategrey','black'
#         # marks = ["-s","-p", "-^", "-*", "-d","-h", "->"]
#
#     elif lab_var_top == 'dM/dln$\mathregular{D_i}$ (μgm⁻³)':
#         y_top0 = 0.464
#         y_bottom0 = 0.26
#         x_left0 = 0.16
#         x_right0 = 0.32
#         x_left1 = 0.584
#         x_right1 = 0.744
#         ymin_top = 2 * 10 ** (-2)
#         ymax_top = 5 * 10 ** (4)
#         colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
#                       'black']
#         # marks=["-v","-D","-8","-s","-p","-^","-*","-d","-h","->"]
#     elif lab_var_top == 'd$\mathregular{F_m}$/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)' or lab_var_top == 'd|$\mathregular{F_{dep.m.}}$|/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)':
#         if title == 'Dry deposition flux':
#             y_top0 = 0.462
#             y_bottom0 = 0.26
#             x_left0 = 0.16
#             x_right0 = 0.35
#             x_left1 = 0.584
#             x_right1 = 0.774
#             ymin_top = 5 * 10 ** (-5)
#             ymax_top = 1 * 10 ** (4)
#         else:
#             y_top0 = 0.462
#             y_bottom0 = 0.26
#             x_left0 = 0.16
#             x_right0 = 0.35
#             x_left1 = 0.584
#             x_right1 = 0.774
#             ymin_top = 10 ** (-3)
#             ymax_top = 1 * 10 ** (4)
#
#         colors_lab = ['lightseagreen', 'gold', 'darkorange', 'red', 'brown']
#         # ,'darkslategrey','black'
#         # marks = ["-s","-p", "-^", "-*", "-d","-h", "->"]
#     if lab_var_bottom == 'Norm. dN/dln$\mathregular{D_i}$' and (
#             title == 'FidasU concentrations' or title == 'FidasL concentrations'):
#         ymin_bottom = 8 * 10 ** (-4)
#         ymax_bottom = 0.87
#     elif lab_var_bottom == 'Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$' and title == 'Diffusive flux':
#         ymin_bottom = 5 * 10 ** (-4)
#         ymax_bottom = 0.88
#     elif lab_var_bottom == 'Norm. d|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$' and title == 'Dry deposition flux':
#         ymin_bottom = 10 ** (-2)
#         ymax_bottom = 1.1
#     elif lab_var_bottom == 'Norm. dM/dln$\mathregular{D_i}$' and (
#             title == 'FidasU concentrations' or title == 'FidasL concentrations') and (upper_limit_PSD_bin == 27):
#         ymin_bottom = 6 * 10 ** (-4)
#         ymax_bottom = 1.05  # 0.75
#     elif lab_var_bottom == 'Norm. dM/dln$\mathregular{D_i}$' and (
#             title == 'FidasU concentrations' or title == 'FidasL concentrations'):
#         ymin_bottom = 5 * 10 ** (-4)
#         ymax_bottom = 0.90
#     elif lab_var_bottom == 'Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$' and title == 'Diffusive flux':
#         ymin_bottom = 1 * 10 ** (-4)
#         ymax_bottom = 1.25
#     elif lab_var_bottom == 'Norm. d|$\mathregular{F_{dep.m.}}$|/dln$\mathregular{D_i}$' and title == 'Dry deposition flux':
#         ymin_bottom = 10 ** (-6)
#         ymax_bottom = 1.6
#
#     # titles_subplots = ['Wind Dir.: (≥330º - ≤360º) & (≥0º - <150º)','Wind Dir.: (≥150º - <330º) ',]
#     titles_subplots = ['Eastern wind direction sector', 'Western wind direction sector', ]
#
#     gs_top = plt.GridSpec(3, 2, hspace=0.07, height_ratios=[1.5, 0.1, 1.5])
#     fig = plt.figure()
#     all_axes = []
#     for i in range(0, 3):
#         if i == 1:
#             continue
#         else:
#             axe0 = fig.add_subplot(gs_top[i, 0])
#             axe1 = fig.add_subplot(gs_top[i, 1])
#
#         all_axes = all_axes + [axe0] + [axe1]
#
#     gs_extra1 = plt.GridSpec(1, 1, top=y_top0, bottom=y_bottom0, left=x_left0, right=x_right0)
#     gs_extra2 = plt.GridSpec(1, 1, top=y_top0, bottom=y_bottom0, left=x_left1, right=x_right1)
#
#     extra_axes = []
#     extra1 = fig.add_subplot(gs_extra1[0, 0])
#     extra2 = fig.add_subplot(gs_extra2[0, 0])
#
#     extra_axes = [extra1, extra2]
#
#     # Top subplots
#     for i in range(1, -1, -1):
#         if i == 1:
#             ax1 = all_axes[0]
#         else:
#             ax1 = all_axes[1]
#         for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd[i].shape[0]):
#             if title == 'Diffusive flux' or title == 'Dry deposition flux':
#                 if j == 0 or j == 1 or j == 2:
#                     continue
#                 else:
#                     ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], label='data',
#                              markersize=10, color=colors_lab[j - 3])
#                     if (title == 'Diffusive flux' and (
#                             type_events == 'regular' or type_events == 'all')) or title == 'Dry deposition flux':
#                         ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
#                                          psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] +
#                                          se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], alpha=0.3,
#                                          facecolor=colors_lab[j - 3])
#                         ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
#                                          psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] -
#                                          se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
#                                          where=((psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] -
#                                                  se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :]) > 0),
#                                          alpha=0.3,
#                                          facecolor=colors_lab[j - 3])
#                         # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] -
#                         #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
#                         #                 psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] +
#                         #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], alpha=0.3,
#                         #                 facecolor=colors_lab[j-3])
#                         print(i)
#                         print(j)
#                         print(psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] -
#                               se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :])
#
#             if title == 'FidasU concentrations' or title == 'FidasL concentrations':
#                 ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
#                          markersize=10, color=colors_lab[j], label='data')
#                 ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
#                                  psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] +
#                                  se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], alpha=0.3,
#                                  facecolor=colors_lab[j])
#                 ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
#                                  psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] -
#                                  se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
#                                  where=((psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] -
#                                          se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :]) > 0), alpha=0.3,
#                                  facecolor=colors_lab[j])
#
#                 # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] - se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] + se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], alpha=0.3, facecolor=colors_lab[j])
#         labs_int = []
#         for s, ind in enumerate(labels_u_star_intervals):
#             if title == 'Diffusive flux' or title == 'Dry deposition flux':
#                 labs_int.append(labels_u_star_intervals[s] + ',' + str(
#                     nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[s + 3, 0]))
#             else:
#                 labs_int.append(labels_u_star_intervals[s] + ',' + str(
#                     nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[s, 0]))
#         labs_int_reg = labs_int
#
#         #####haboob 4 sept
#         # colos=['dodgerblue','blue','darkblue']
#         colos = ['silver', 'grey', 'black']
#         if (
#                 title == 'FidasU concentrations' or title == 'FidasL concentrations') and lab_var_top == 'dN/dln$\mathregular{D_i}$ (# m⁻³)':
#             marksi = 4
#         else:
#             marksi = 10
#         for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].shape[0]):
#             ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :], '-s',
#                      markersize=marksi, color=colos[j], label='data')
#             if (title == 'Diffusive flux' and (
#                     type_events == 'haboobs' or type_events == 'all')) or title == 'Dry deposition flux' or title == 'FidasU concentrations' or title == 'FidasL concentrations':
#                 ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :],
#                                  psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :] +
#                                  se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :], alpha=0.3,
#                                  facecolor=colos[j])
#                 ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :],
#                                  psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :] -
#                                  se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :],
#                                  where=((psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :] -
#                                          se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :]) > 0), alpha=0.3,
#                                  facecolor=colos[j])
#                 # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :] -
#                 #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :],
#                 #                 psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :] +
#                 #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :], alpha=0.3,
#                 #                 facecolor=colos[j])
#         # haboob 6th sept
#         # colos=['grey','darkgrey','black']
#         colos = ['silver', 'grey', 'black']
#         for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].shape[0]):
#             ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :], '-^',
#                      markersize=marksi, color=colos[j], label='data')
#             if (title == 'Diffusive flux' and (
#                     type_events == 'haboobs' or type_events == 'all')) or title == 'Dry deposition flux' or title == 'FidasU concentrations' or title == 'FidasL concentrations':
#                 ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :],
#                                  psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :] +
#                                  se_psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :], alpha=0.3,
#                                  facecolor=colos[j])
#                 ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :],
#                                  psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :] -
#                                  se_psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :],
#                                  where=((psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :] -
#                                          se_psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :]) > 0), alpha=0.3,
#                                  facecolor=colos[j])
#                 # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :] -
#                 #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :],
#                 #                 psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :] +
#                 #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :], alpha=0.3,
#                 #                 facecolor=colos[j])
#
#         labs_int = []
#         labs_hab = ['(0.20, 0.27]', '(0.27, 0.31]', '(0.31, 0.34]']
#         for s, ind in enumerate(labs_hab):
#             if i == 1:
#                 continue
#             else:
#                 labs_int.append(labs_hab[s] + ',' + str(
#                     nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[s, 0]) + str(', 04/09'))
#         if i == 1:
#             labs_hab = ['(0.31, 0.35]', '(0.35, 0.42]', '0.60']
#         else:
#             labs_hab = ['(0.31, 0.35]', '(0.35, 0.42]', '0.49']
#         for s, ind in enumerate(labs_hab):
#             labs_int.append(labs_hab[s] + ',' + str(
#                 nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[s, 0]) + str(', 06/09'))
#
#         handles, labels = ax1.get_legend_handles_labels()
#         print(handles)
#         if i == 1:
#             handles = handles[-3:]
#         else:
#             handles = handles[-6:]
#         if lab_var_top == 'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)' or lab_var_top == 'dN/dln$\mathregular{D_i}$ (# m⁻³)' or lab_var_top == 'd|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)':
#             if title == 'Dry deposition flux':
#                 loc_legend1 = 2
#                 loc_legend2 = 6
#                 box1 = (0.005, 0.845)
#                 box2 = (0.005, 0.915)
#             else:
#                 loc_legend1 = 6
#                 loc_legend2 = 3
#                 box1 = (0.05, 0.3)
#                 box2 = (0.02, 0.02)
#         else:
#             if title == 'Dry deposition flux':
#                 loc_legend1 = 4
#                 loc_legend2 = 2
#                 box1 = (0.999, 0.01)
#                 box2 = (0.005, 0.999)
#             else:
#                 loc_legend1 = 7
#                 loc_legend2 = 4
#                 box1 = (0.99, 0.27)
#                 box2 = (0.99, 0.01)
#         legend1 = ax1.legend(labs_int_reg,
#                              title='                 Regular events \n Friction velocity (ms⁻¹), nb samples',
#                              title_fontsize=17, framealpha=1, frameon=True, fontsize=16, markerscale=1,
#                              handletextpad=0.05, columnspacing=0.3, loc=loc_legend1, bbox_to_anchor=box1, ncol=2)
#         legend2 = ax1.legend(handles, labs_int,
#                              title='                       Haboobs \n Friction velocity (ms⁻¹), nb samples, date',
#                              title_fontsize=17, framealpha=1, frameon=True, fontsize=16, markerscale=1,
#                              handletextpad=0.05, columnspacing=0.3, loc=loc_legend2, bbox_to_anchor=box2, ncol=2)
#         ax1.add_artist(legend1)
#
#         # ax1.axvline(x=mean_log_diam[t], color='darkred',linestyle='dashed',linewidth=4, zorder=0)
#         ax1.axvline(x=mean_log_diam[lower_limit_PSD_bin], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
#         ax1.set_ylabel(lab_var_top, fontsize=22)
#         ax1.set_ylim(ymin_top, ymax_top)
#         ax1.set_xlim(0.18, 43) #(0.18,19.2)
#         plt.rc('ytick', labelsize=20)
#         plt.rc('xtick', labelsize=20)
#         ax1.grid(b=True, which='major', color='k', linestyle='-')
#         ax1.grid(b=True, which='minor', color='grey', linestyle='--')
#         ax1.yaxis.set_minor_locator(AutoMinorLocator())
#         ax1.set_xscale('log')
#         ax1.set_yscale('log')
#         # ax1.title.set_text(titles_subplots[i])
#         ax1.set_title(titles_subplots[i], fontsize=22)
#         ax1.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=22)
#
#     # Bottom subplots
#     for i in range(3, 1, -1):
#         if i == 3:
#             ax1 = all_axes[2]
#         else:
#             ax1 = all_axes[3]
#         for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2][i].shape[0]):
#             if title == 'Diffusive flux' or title == 'Dry deposition flux':
#                 if j == 0 or j == 1 or j == 2:
#                     continue
#                 else:
#                     ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
#                              markersize=10, color=colors_lab[j - 3])
#                     if (title == 'Diffusive flux' and (
#                             type_events == 'regular' or type_events == 'all')) or title == 'Dry deposition flux':
#                         ax1.fill_between(diameters.diam_mean,
#                                          psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
#                                          psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] +
#                                          se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
#                                          alpha=0.3, facecolor=colors_lab[j - 3])
#                         ax1.fill_between(diameters.diam_mean,
#                                          psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
#                                          psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] -
#                                          se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
#                                          where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] -
#                                                  se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j,
#                                                  :]) > 0),
#                                          alpha=0.3, facecolor=colors_lab[j - 3])
#                         # ax1.fill_between(diameters.diam_mean,
#                         #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] -
#                         #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
#                         #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] +
#                         #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
#                         #                 alpha=0.3, facecolor=colors_lab[j-3])
#
#             if title == 'FidasU concentrations' or title == 'FidasL concentrations':
#                 ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
#                          markersize=10, color=colors_lab[j])
#                 ax1.fill_between(diameters.diam_mean,
#                                  psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
#                                  psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] +
#                                  se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :], alpha=0.3,
#                                  facecolor=colors_lab[j])
#                 ax1.fill_between(diameters.diam_mean,
#                                  psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
#                                  psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] -
#                                  se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :], where=((
#                                                                                                                            psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[
#                                                                                                                                i - 2].iloc[
#                                                                                                                            j,
#                                                                                                                            :] -
#                                                                                                                            se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[
#                                                                                                                                i - 2].iloc[
#                                                                                                                            j,
#                                                                                                                            :]) > 0),
#                                  alpha=0.3, facecolor=colors_lab[j])
#
#                 # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :] - se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :], psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :] + se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :], alpha=0.3, facecolor=colors_lab[j])
#
#         #####haboob 4 sept
#         # colos=['dodgerblue','blue','darkblue']
#         # colos = ['black', 'black', 'black']
#         colos = ['silver', 'grey', 'black']
#         for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i - 2].shape[0]):
#             ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i - 2].iloc[j, :], '-s',
#                      markersize=marksi, color=colos[j])
#             if (title == 'Diffusive flux' and (
#                     type_events == 'haboobs' or type_events == 'all')) or title == 'Dry deposition flux' or title == 'FidasU concentrations' or title == 'FidasL concentrations':
#                 ax1.fill_between(diameters.diam_mean,
#                                  psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i - 2].iloc[j, :],
#                                  psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i - 2].iloc[j, :] +
#                                  se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i - 2].iloc[j, :], alpha=0.3,
#                                  facecolor=colos[j])
#                 ax1.fill_between(diameters.diam_mean,
#                                  psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i - 2].iloc[j, :],
#                                  psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i - 2].iloc[j, :] -
#                                  se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i - 2].iloc[j, :],
#                                  where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i - 2].iloc[j, :] -
#                                          se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i - 2].iloc[j, :]) > 0),
#                                  alpha=0.3,
#                                  facecolor=colos[j])
#                 # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i-2].iloc[j, :] -
#                 #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i-2].iloc[j, :],
#                 #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i-2].iloc[j, :] +
#                 #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i-2].iloc[j, :], alpha=0.3,
#                 #                 facecolor=colos[j])
#         # haboob 6th sept
#         colos = ['silver', 'grey', 'black']
#         # colos = ['black', 'black', 'black']
#         for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i - 2].shape[0]):
#             ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i - 2].iloc[j, :], '-^',
#                      markersize=marksi, color=colos[j])
#             if (title == 'Diffusive flux' and (
#                     type_events == 'haboobs' or type_events == 'all')) or title == 'Dry deposition flux' or title == 'FidasU concentrations' or title == 'FidasL concentrations':
#                 ax1.fill_between(diameters.diam_mean,
#                                  psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i - 2].iloc[j, :],
#                                  psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i - 2].iloc[j, :] +
#                                  se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i - 2].iloc[j, :], alpha=0.3,
#                                  facecolor=colos[j])
#                 ax1.fill_between(diameters.diam_mean,
#                                  psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i - 2].iloc[j, :],
#                                  psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i - 2].iloc[j, :] -
#                                  se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i - 2].iloc[j, :],
#                                  where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i - 2].iloc[j, :] -
#                                          se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i - 2].iloc[j, :]) > 0),
#                                  alpha=0.3,
#                                  facecolor=colos[j])
#                 # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i-2].iloc[j, :] -
#                 #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i-2].iloc[j, :],
#                 #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i-2].iloc[j, :] +
#                 #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i-2].iloc[j, :], alpha=0.3,
#                 #                 facecolor=colos[j])
#
#         ax1.set_ylabel(lab_var_bottom, fontsize=22)
#         ax1.set_ylim(ymin_bottom, ymax_bottom)
#         ax1.set_xlim(0.18, 43) #(0.18,19.2)
#         plt.rc('ytick', labelsize=20)
#         plt.rc('xtick', labelsize=20)
#         ax1.grid(b=True, which='major', color='k', linestyle='-')
#         ax1.grid(b=True, which='minor', color='grey', linestyle='--')
#         ax1.yaxis.set_minor_locator(AutoMinorLocator())
#         ax1.set_xscale('log')
#         # ax1.set_yscale('log')
#         ax1.set_title(titles_subplots[i - 2], fontsize=22)
#
#         ax1.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=22)
#         # ax1.legend(labs_int, title='Friction velocity (m/s), nb samples',title_fontsize=16,framealpha=1, frameon=True, fontsize=16, markerscale=4,
#         #               handletextpad=0.1,loc='lower left', ncol=2)
#
#     # Extra subplots
#     for i in range(1, -1, -1):
#         if i == 1:
#             ax1 = extra_axes[0]
#         else:
#             ax1 = extra_axes[1]
#         for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].shape[0]):
#             if title == 'Diffusive flux' or title == 'Dry deposition flux':
#                 if j == 0 or j == 1 or j == 2:
#                     continue
#                 else:
#                     ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
#                              markersize=4, color=colors_lab[j - 3])
#                     if (title == 'Diffusive flux' and (
#                             type_events == 'regular' or type_events == 'all')) or title == 'Dry deposition flux':
#                         ax1.fill_between(diameters.diam_mean,
#                                          psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
#                                          psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] +
#                                          se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
#                                          alpha=0.3, facecolor=colors_lab[j - 3])
#                         ax1.fill_between(diameters.diam_mean,
#                                          psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
#                                          psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
#                                          se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
#                                          where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
#                                                  se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j,
#                                                  :]) > 0),
#                                          alpha=0.3, facecolor=colors_lab[j - 3])
#
#                         # ax1.fill_between(diameters.diam_mean,
#                         #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
#                         #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
#                         #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] +
#                         #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
#                         #                 alpha=0.3, facecolor=colors_lab[j-3])
#             if title == 'FidasU concentrations' or title == 'FidasL concentrations':
#                 ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
#                          markersize=4, color=colors_lab[j])
#                 ax1.fill_between(diameters.diam_mean,
#                                  psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
#                                  psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] +
#                                  se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
#                                  alpha=0.3, facecolor=colors_lab[j])
#                 ax1.fill_between(diameters.diam_mean,
#                                  psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
#                                  psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
#                                  se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
#                                  where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
#                                          se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :]) > 0),
#                                  alpha=0.3, facecolor=colors_lab[j])
#                 # ax1.fill_between(diameters.diam_mean,
#                 #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
#                 #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
#                 #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] +
#                 #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
#                 #                 alpha=0.3, facecolor=colors_lab[j])
#         #####haboob 4 sept
#         # colos=['dodgerblue','blue','darkblue']
#         colos = ['silver', 'grey', 'black']
#         for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].shape[0]):
#             ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :], '-s',
#                      markersize=marksi, color=colos[j])
#             if (title == 'Diffusive flux' and (
#                     type_events == 'haboobs' or type_events == 'all')) or title == 'Dry deposition flux' or title == 'FidasU concentrations' or title == 'FidasL concentrations':
#                 ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :],
#                                  psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :] +
#                                  se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :], alpha=0.3,
#                                  facecolor=colos[j])
#                 ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :],
#                                  psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :] -
#                                  se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :],
#                                  where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :] -
#                                          se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :]) > 0),
#                                  alpha=0.3,
#                                  facecolor=colos[j])
#                 # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :] -
#                 #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :],
#                 #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :] +
#                 #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :], alpha=0.3,
#                 #                 facecolor=colos[j])
#         # haboob 6th sept
#         # colos=['grey','darkgrey','black']
#         colos = ['silver', 'grey', 'black']
#         for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].shape[0]):
#             ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :], '-^',
#                      markersize=marksi, color=colos[j])
#             if (title == 'Diffusive flux' and (
#                     type_events == 'haboobs' or type_events == 'all')) or title == 'Dry deposition flux' or title == 'FidasU concentrations' or title == 'FidasL concentrations':
#                 ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :],
#                                  psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :] +
#                                  se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :], alpha=0.3,
#                                  facecolor=colos[j])
#                 ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :],
#                                  psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :] -
#                                  se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :],
#                                  where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :] -
#                                          se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :]) > 0),
#                                  alpha=0.3,
#                                  facecolor=colos[j])
#                 # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :] -
#                 #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :],
#                 #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :] +
#                 #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :], alpha=0.3,
#                 #                 facecolor=colos[j])
#
#         # ax1.set_ylabel(lab_var_bottom, fontsize=20)
#         ax1.set_ylim(ymin_bottom, ymax_bottom)
#         ax1.set_xlim(0.18, 43) #(0.18,19.2)
#         plt.rc('ytick', labelsize=20)
#         plt.rc('xtick', labelsize=20)
#         ax1.grid(b=True, which='major', color='k', linestyle='-')
#         ax1.grid(b=True, which='minor', color='grey', linestyle='--')
#         ax1.yaxis.set_minor_locator(AutoMinorLocator())
#         ax1.set_xscale('log')
#         ax1.set_yscale('log')
#
#     fig.text(0.09, 0.89, '(a)', fontsize=22)
#     fig.text(0.51, 0.89, '(b)', fontsize=22)
#     fig.text(0.09, 0.48, '(c)', fontsize=22)
#     fig.text(0.51, 0.48, '(d)', fontsize=22)
#     fig.suptitle(title, fontsize=26, y=0.92)
#     fig.tight_layout()
#     fig.set_size_inches(21, 29.7)
#     fig.savefig(path_folder + name, bbox_inches='tight', dpi=200)
#
#
# plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('FidasL concentrations',
#                                                                     'dN/dln$\mathregular{D_i}$ (# m⁻³)',
#                                                                     'Norm. dN/dln$\mathregular{D_i}$',
#                                                                     psd_dataframe_lower_wd_u_star_avg_dlogd,
#                                                                     psd_dataframe_lower_wd_u_star_avg_dlogd_4,
#                                                                     psd_dataframe_lower_wd_u_star_avg_dlogd_6,
#                                                                     se_psd_dataframe_lower_wd_u_star_avg_dlogd,
#                                                                     se_psd_dataframe_lower_wd_u_star_avg_dlogd_4,
#                                                                     se_psd_dataframe_lower_wd_u_star_avg_dlogd_6,
#                                                                     psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
#                                                                     psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4,
#                                                                     psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6,
#                                                                     se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
#                                                                     se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4,
#                                                                     se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6,
#                                                                     nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd,
#                                                                     nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4,
#                                                                     nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_6,
#                                                                     lower_limit_PSD_bin_original_mor, upper_limit_PSD_bin_original_mor,
#                                                                     diameters,
#                                                                     u_star_la, 'log_mean', 'all',
#                                                                     path_folder,
#                                                                     'FidasL_Morocco_dN.png')
#
# plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('FidasL concentrations',
#                                                                     'dM/dln$\mathregular{D_i}$ (μgm⁻³)',
#                                                                     'Norm. dM/dln$\mathregular{D_i}$',
#                                                                     psd_dataframe_lower_mass_wd_u_star_avg_dlogd,
#                                                                     psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4,
#                                                                     psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6,
#                                                                     se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd,
#                                                                     se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4,
#                                                                     se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6,
#                                                                     psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim,
#                                                                     psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4,
#                                                                     psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6,
#                                                                     se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim,
#                                                                     se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4,
#                                                                     se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6,
#                                                                     nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd,
#                                                                     nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4,
#                                                                     nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6,
#                                                                     lower_limit_PSD_bin_original_mor, upper_limit_PSD_bin_original_mor, diameters,
#                                                                     u_star_la, 'log_mean', 'all',
#                                                                     path_folder,
#                                                                     'FidasL_Morocco_dM_original_resolution.png')
# plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('FidasL concentrations',
#                                                                     'dM/dln$\mathregular{D_i}$ (μgm⁻³)',
#                                                                     'Norm. dM/dln$\mathregular{D_i}$',
#                                                                     psd_dataframe_lower_mass_wd_u_star_avg_dlogd_integ,
#                                                                     psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4_integ,
#                                                                     psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6_integ,
#                                                                     se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_integ,
#                                                                     se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4_integ,
#                                                                     se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6_integ,
#                                                                     psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_integ,
#                                                                     psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4_integ,
#                                                                     psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6_integ,
#                                                                     se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_integ,
#                                                                     se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4_integ,
#                                                                     se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6_integ,
#                                                                     nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_integ,
#                                                                     nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4_integ,
#                                                                     nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6_integ,
#                                                                     lower_limit_PSD_bin_integ_mor, upper_limit_PSD_bin_integ_mor, diameters_aggreg_mor,
#                                                                     u_star_la, 'log_mean', 'all',
#                                                                     path_folder,
#                                                                     'FidasL_Morocco_dM_integrated_resolution.png')
#
# plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Diffusive flux',
#                                                                     'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)',
#                                                                     'Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$',
#                                                                     F_diffusive_nb_wd_u_star_avg_dlogd,
#                                                                     F_diffusive_nb_wd_u_star_avg_dlogd_4,
#                                                                     F_diffusive_nb_wd_u_star_avg_dlogd_6,
#                                                                     total_error_nb,
#                                                                     total_error_nb_4,
#                                                                     total_error_nb_6,
#                                                                     F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim,
#                                                                     F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4,
#                                                                     F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6,
#                                                                     total_error_nb_norm,
#                                                                     total_error_nb_norm_4,
#                                                                     total_error_nb_norm_6,
#                                                                     nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd,
#                                                                     nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_4,
#                                                                     nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_6,
#                                                                     lower_limit_PSD_bin_integ_mor, upper_limit_PSD_bin_integ_mor, diameters_aggreg_mor,
#                                                                     u_star_law, 'log_mean', 'regular',
#                                                                     path_folder,
#                                                                     'diff_flux_Morocco_dN_correcting_FidasU_raiz_rand_uncert2_plus_estand_error2_only_regular_events.png')
#
# plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Diffusive flux',
#                                                                     'd$\mathregular{F_m}$/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)',
#                                                                     'Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$',
#                                                                     F_diffusive_mass_wd_u_star_avg_dlogd,
#                                                                     F_diffusive_mass_wd_u_star_avg_dlogd_4,
#                                                                     F_diffusive_mass_wd_u_star_avg_dlogd_6,
#                                                                     total_error_mass,
#                                                                     total_error_mass_4,
#                                                                     total_error_mass_6,
#                                                                     F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim,
#                                                                     F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4,
#                                                                     F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6,
#                                                                     total_error_mass_norm,
#                                                                     total_error_mass_norm_4,
#                                                                     total_error_mass_norm_6,
#                                                                     nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd,
#                                                                     nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_4,
#                                                                     nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_6,
#                                                                     lower_limit_PSD_bin_integ_mor, upper_limit_PSD_bin_integ_mor, diameters_aggreg_mor,
#                                                                     u_star_law, 'log_mean', 'regular',
#                                                                     path_folder,
#                                                                     'diff_flux_Morocco_dM_correcting_FidasU_raiz_rand_uncert2_plus_estand_error2_only_regular_events.png')
#
