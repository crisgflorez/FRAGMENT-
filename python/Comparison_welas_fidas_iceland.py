#!/usr/bin/env python
#program updated on 7th sept 2022
import pandas as pd
import numpy as np
import datetime
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
from calculations_PSD import flux_uncert_wd_u_star_avg_with_norm,flux_uncert_wd_u_star_avg_norm,flux_uncert_wd_u_star_avg2,flux_total_uncert_wd_u_star_avg,flux_uncert_syst_wd_u_star_avg,flux_uncert_wd_u_star_avg,variable_classified_per_interval_ustar,dM_dlogd_kok2011,dN_dlogd_kok2011,flux_u_star_or_zeta_avg,psd_classified_per_interval_ustar,psd_u_star_or_zeta_avg,variable_classified_per_wd_per_interval_ustar,flux_wd_u_star_or_zeta_avg,psd_per_wind_direction_per_u_star_or_zeta,psd_wd_u_star_or_zeta_avg,psd_classified_per_wd,PSD_in_mass, PSD_mean,PSD_median,PSD_P10,PSD_P90, PSD_in_volume,vol_weighted_diameter,nb_weighted_diameter,variable_classified_per_wd
from Open_netcdf_files import open_netcdf_sylv,open_saltation_netcdf,open_psd_netcdf,open_psd_level2_netcdf, open_friction_vel_netcdf, open_datalogger_netcdf, open_any_netcdf
from collections import OrderedDict
from plots_PSD import plot_PSD_together_upper_lower,plot_PSD_together_dust_fluxes,plot_total_dust_flux_nb_per_bin, plot_total_dust_flux_mass_per_bin, plot_total_dust_flux_nb, plot_total_dust_flux_mass, plot_comparison_total_dust_flux_nb
from matplotlib.pyplot import cm
import math
from plots_PSD import plot_mean_PSD_ustar_int,plot_total_nb_15min1h2h,plot_total_nb_15min
from matplotlib.ticker import AutoMinorLocator
from wind_direction_mean_functions import wind_components, wind_direction, mean_sdir
from plots_PSD import type_plot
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
from matplotlib.ticker import FormatStrFormatter
import matplotlib.ticker as mticker
#from Dust_flux_calculations_Iceland import calculations_dust_fluxes
from matplotlib import ticker, cm
from glob import glob
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr

path_folder = '/home/Earth/cgonzal6/Documents/Cristina/iceland/new_graphs/'
common_path = '/esarchive/scratch/cgonzal6'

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
data_sylv_af['dust_1_7m'][data_sylv_af['dust_1_7m'] < 0] = np.nan
welas1_7=data_sylv_af['dust_1_7m']
welas1_7['Cn'] = welas1_7.iloc[:, 0:(welas1_7.shape[1])].sum(axis=1,min_count=1)

data_sylv_af['dust_3_7m'][data_sylv_af['dust_3_7m'] < 0] = np.nan
welas3_7=data_sylv_af['dust_3_7m']
welas3_7['Cn'] = welas1_7.iloc[:, 0:(welas3_7.shape[1])].sum(axis=1,min_count=1)
#welas1_7 = welas1_7 / pow(10, 6)  # we transform Particles/m³ to Particles/cm³
#diameters_welas=pd.DataFrame({'diam_mean':data_sylv_af['diameter'][0]})
common_path = '/esarchive/scratch/cgonzal6'
path_upper = common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190903_111500.nc'
psd_dataframe_upper_aux, diameters_morocco = open_psd_level2_netcdf(path_upper)
del psd_dataframe_upper_aux
diameters_morocco['diam_mean']=np.sqrt(diameters_morocco.diam_min*diameters_morocco.diam_max)
diameters_welas=diameters_morocco.iloc[9:64,:]
diameters_welas=diameters_welas.reset_index(drop=True)

###Fidas 1_ upper level2 Iceland
path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev2/fidas1_upper/psd_upper_15avg_20210811_173000.nc'
psd_dataframe_upper_15avg_iceland, diameters_fidas_iceland=open_psd_netcdf(path)
psd_dataframe_upper_15avg_iceland= psd_dataframe_upper_15avg_iceland.replace(-9999, np.nan)
psd_dataframe_upper_15avg_iceland['Cn'] = psd_dataframe_upper_15avg_iceland.iloc[:, 0:(psd_dataframe_upper_15avg_iceland.shape[1])].sum(axis=1, min_count=1)

###Fidas 2_ lower level2 Iceland
path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev2/fidas2_lower/psd_lower_15avg_20210811_173000.nc'
psd_dataframe_lower_15avg_iceland, diameters_fidas_iceland=open_psd_netcdf(path)
psd_dataframe_lower_15avg_iceland= psd_dataframe_lower_15avg_iceland.replace(-9999, np.nan)
psd_dataframe_lower_15avg_iceland['Cn'] = psd_dataframe_lower_15avg_iceland.iloc[:, 0:(psd_dataframe_lower_15avg_iceland.shape[1])].sum(axis=1, min_count=1)

#I select the period before or after the campaign
interval_of_study_start = '2021-08-25 00:15:00'
interval_of_study_end = '2021-09-04 11:00:00'
psd_dataframe_upper_15avg_iceland = psd_dataframe_upper_15avg_iceland.loc[interval_of_study_start:interval_of_study_end]
psd_dataframe_lower_15avg_iceland = psd_dataframe_lower_15avg_iceland.loc[interval_of_study_start:interval_of_study_end]
welas1_7=welas1_7.loc[interval_of_study_start:interval_of_study_end]
welas3_7=welas3_7.loc[interval_of_study_start:interval_of_study_end]

#Original data in #/cm³. We transfor them to micrograms/m³
psd_dataframe_upper_15avg_iceland_mass = PSD_in_mass(psd_dataframe_upper_15avg_iceland, diameters_fidas_iceland,type_mean_diam='log_mean') #in microgramos/m³
psd_dataframe_upper_15avg_iceland = psd_dataframe_upper_15avg_iceland * pow(10, 6)  # we transform Particles/cm³ to Particles/m³
psd_dataframe_lower_15avg_iceland_mass = PSD_in_mass(psd_dataframe_lower_15avg_iceland, diameters_fidas_iceland,type_mean_diam='log_mean') #in microgramos/m³
psd_dataframe_lower_15avg_iceland = psd_dataframe_lower_15avg_iceland * pow(10, 6)  # we transform Particles/cm³ to Particles/m³

def plot_fig01( F_diffusive_nb_iceland,flux_welas, lab_fidas, lab_welas,x,name, path_folder):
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
    ax7.plot(F_diffusive_nb_iceland.iloc[:,0:13].sum(axis=1, min_count=1),label=lab_fidas+' (0.39-1)μm')  # color=[0,0.83,1]
    ax7.plot(flux_welas.iloc[:,10:23].sum(axis=1, min_count=1), label=lab_welas+' (0.39-1)μm')  # color=[0,0.83,1]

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
    ax7.set_yscale('log')
    #for index_lines in u_star_law[u_star_law.u_star_law > 0.15].index:
    #    ax7.axvline(x=index_lines, color='grey', alpha=0.2)

    ax8 = top_axes[1]
    ax8.plot(F_diffusive_nb_iceland.iloc[:,13:26].sum(axis=1, min_count=1),label=lab_fidas+' (1-2.54)μm')  # color=[0,0.83,1]
    ax8.plot(flux_welas.iloc[:,23:36].sum(axis=1, min_count=1), label=lab_welas+' (1-2.54)μm')  # color=[0,0.83,1]

    ax8.grid(b=True, which='major', color='k', linestyle='-')
    ax8.grid(b=True, which='minor', color='grey', linestyle='--')
    ax8.yaxis.set_minor_locator(AutoMinorLocator(2))
    leg = ax8.legend(framealpha=0.8, frameon=True, borderpad=0.07, fontsize=18, markerscale=10, loc='best', ncol=4)
    ax8.set_xlim(F_diffusive_nb_iceland.index[0], F_diffusive_nb_iceland.index[len(F_diffusive_nb_iceland.index) - 1])
    ax8.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax8.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax8.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    ax8.set_yscale('log')
    #for index_lines in u_star_law[u_star_law.u_star_law > 0.15].index:
    #    ax8.axvline(x=index_lines, color='grey', alpha=0.2)
    # fig, (ax5, ax6, ax7, ax8,ax9,ax1,ax3) = plt.subplots(7, sharex=True,gridspec_kw={'height_ratios': [1, 1,1,1,1,0.8,0.8],'hspace': 0.09})

    ax9 = top_axes[2]
    # Subplot air temperature
    ax9.plot(F_diffusive_nb_iceland.iloc[:,26:45].sum(axis=1, min_count=1),label=lab_fidas+' (2.54-10)μm')  # color=[0,0.83,1]
    ax9.plot(flux_welas.iloc[:,36:55].sum(axis=1, min_count=1), label=lab_welas+' (2.54-10)μm')  # color=[0,0.83,1]
    ax9.set_yscale('log')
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
    fig.text(0.085, 0.65, 'N (#m⁻³)', fontsize=14, rotation=90)
    fig.text(0.080, 0.9, '(a)', fontsize=14)
    fig.text(0.085, 0.37, 'N (#m⁻³)', fontsize=14, rotation=90)
    fig.text(0.080, 0.62, '(b)', fontsize=14)
    fig.text(0.085, 0.1, 'N (#m⁻³)', fontsize=14, rotation=90)
    fig.text(0.080, 0.35, '(c)', fontsize=14)

    fig.tight_layout()
    fig.set_size_inches(20, 10)
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=150)

plot_fig01( psd_dataframe_lower_15avg_iceland,welas1_7,'Fidas lower','Welas 1.7m', 2,'/fidas_lower_welas_concent_time_series_some_bins_af_log.png', path_folder)

plot_fig01( psd_dataframe_upper_15avg_iceland,welas3_7,'Fidas upper','Welas 3.7m', 2,'/fidas_upper_welas_concent_time_series_some_bins_af_log.png', path_folder)