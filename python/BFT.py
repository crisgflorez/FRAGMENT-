#!/usr/bin/env python leg
#program updated on 7th sept 2022
import pandas as pd
import numpy as np
import datetime
from datetime import datetime
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import matplotlib.dates as md
import matplotlib.ticker as mticker
from Open_netcdf_files import open_netcdf_psd_soil,open_psd_netcdf,open_saltation_netcdf,open_psd_level2_netcdf, open_friction_vel_netcdf, open_datalogger_netcdf, open_any_netcdf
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
from scipy.optimize import curve_fit
from scipy.optimize import differential_evolution
import warnings
import matplotlib.patheffects as pe
#!/usr/bin/env python


#We introduce now the soil PSDs
#We load the data from Morocco
path_file='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/soil_psds/paved_sed_vol_fract.nc'
paved_sed_vol_fract, diameters=open_netcdf_psd_soil(path_file)
#We load the data from Iceland
path_file='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev2/soil_psds/surf_vol_fract.nc'
surf_vol_fract, diameters=open_netcdf_psd_soil(path_file)
dD=diameters.diam_max-diameters.diam_min
dlnd_soil = [(math.log(diameters.diam_max.iloc[idx] * pow(10, -6)) - math.log(
    diameters.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters))]


#We consider the whole size range of the fully disturbed soil PSD
#Morocco
#We determine the accumulated volume fraction
lamda=12
vol_frac_tot_morocco=[]
for i,idx in enumerate(paved_sed_vol_fract['mean_paved_sed_vol_frac_wet'][0]):
    vol_frac=((paved_sed_vol_fract['mean_paved_sed_vol_frac_wet'][0]/100).iloc[0:(i+1)]).sum()
    vol_frac_tot_morocco.append(vol_frac)
other_terms_dN_morocco= diameters['diam_mean'].apply(lambda x: (math.exp(-(x/lamda)**3))/x**2)
other_terms_dV_morocco= diameters['diam_mean'].apply(lambda x: x*(math.exp(-(x/lamda)**3)))

other_terms_dN_dDmorocco= diameters['diam_mean'].apply(lambda x: (math.exp(-(x/lamda)**3))/x**3)
other_terms_dV_dDmorocco= diameters['diam_mean'].apply(lambda x: (math.exp(-(x/lamda)**3)))


#dN_dlnD_morocco=(vol_frac_tot_morocco*other_terms_dN_morocco)/(vol_frac_tot_morocco*other_terms_dN_morocco*dlnd_soil).sum()
#dV_dlnD_morocco=(vol_frac_tot_morocco*other_terms_dV_morocco)/(vol_frac_tot_morocco*other_terms_dV_morocco*dlnd_soil).sum()
#Previous tests
#dN_dD_morocco=(vol_frac_tot_morocco*diameters['diam_mean'].apply(lambda x: (math.exp(-(x/12)**3))/x**3))/(vol_frac_tot_morocco*other_terms_dN_dDmorocco).sum()
#dV_dD_morocco=(vol_frac_tot_morocco*diameters['diam_mean'].apply(lambda x: (math.exp(-(x/12)**3))))/(vol_frac_tot_morocco*other_terms_dV_dDmorocco).sum()

dN_dlnD_morocco=(vol_frac_tot_morocco*other_terms_dN_morocco)/(vol_frac_tot_morocco*other_terms_dN_dDmorocco*dD).sum()
dV_dlnD_morocco=(vol_frac_tot_morocco*other_terms_dV_morocco)/(vol_frac_tot_morocco*other_terms_dV_dDmorocco*dD).sum()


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


plt.figure()
plt.plot(diameters.diam_mean,dV_dlnD_iceland,label='Iceland')
plt.plot(diameters.diam_mean,dV_dlnD_morocco,label='Morocco')
plt.xscale('log')
plt.ylabel('dV/dlnD')
plt.legend()

plt.figure()
plt.plot(diameters.diam_mean,dN_dlnD_iceland,label='Iceland')
plt.plot(diameters.diam_mean,dN_dlnD_morocco,label='Morocco')
plt.xscale('log')
plt.ylabel('dN/dlnD')
plt.legend()

#Focus on the common sizes with Fidas
#Bin 33 (0.89-1.002)microns
#Bin 30 (0.632-0.70)microns
#Bin 58 (14.158-15.886)microns
min_bin_soil=30
max_bin_soil=58
#We focus on the range 0.65 to 17.82microns
#We renormalize in this range
dN_dlnD_renorm_morocco=dN_dlnD_morocco.iloc[min_bin_soil:max_bin_soil]/(dN_dlnD_morocco.iloc[min_bin_soil:max_bin_soil]*dD[min_bin_soil:max_bin_soil]/diameters.diam_mean[min_bin_soil:max_bin_soil]).sum()
dV_dlnD_renorm_morocco=dV_dlnD_morocco.iloc[min_bin_soil:max_bin_soil]/(dV_dlnD_morocco.iloc[min_bin_soil:max_bin_soil]*dD[min_bin_soil:max_bin_soil]/diameters.diam_mean[min_bin_soil:max_bin_soil]).sum()
dN_dlnD_renorm_iceland=dN_dlnD_iceland.iloc[min_bin_soil:max_bin_soil]/(dN_dlnD_iceland.iloc[min_bin_soil:max_bin_soil]*dD[min_bin_soil:max_bin_soil]/diameters.diam_mean[min_bin_soil:max_bin_soil]).sum()
dV_dlnD_renorm_iceland=dV_dlnD_iceland.iloc[min_bin_soil:max_bin_soil]/(dV_dlnD_iceland.iloc[min_bin_soil:max_bin_soil]*dD[min_bin_soil:max_bin_soil]/diameters.diam_mean[min_bin_soil:max_bin_soil]).sum()


plt.figure()
plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil],dV_dlnD_renorm_iceland,label='Iceland')
plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil],dV_dlnD_renorm_morocco,label='Morocco')
plt.xscale('log')
plt.ylabel('dV/dlnD')
plt.grid()
plt.legend()

plt.figure()
plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil],dN_dlnD_renorm_iceland,label='Iceland')
plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil],dN_dlnD_renorm_morocco,label='Morocco')
plt.xscale('log')
plt.ylabel('dN/dlnD')
plt.legend()
plt.grid()

#I want to test if the previous results are exactly the same as if
# I normalize directly in the interest range
# This means summing the particles between 0.63 to 15.88microns and normalizing using this N
#THE RESULTS ARE IDENTICAL
#Morocco
#We determine the accumulated volume fraction
# vol_frac_tot_morocco=[]
# for i,idx in enumerate(paved_sed_vol_fract['mean_paved_sed_vol_frac_wet'][0]):
#     vol_frac=((paved_sed_vol_fract['mean_paved_sed_vol_frac_wet'][0]/100).iloc[0:(i+1)]).sum()
#     vol_frac_tot_morocco.append(vol_frac)
# other_terms_dN_morocco= diameters['diam_mean'].apply(lambda x: (math.exp(-(x/12)**3))/x**2)
# other_terms_dV_morocco= diameters['diam_mean'].apply(lambda x: x*(math.exp(-(x/12)**3)))
#
# other_terms_dN_dDmorocco= diameters['diam_mean'].apply(lambda x: (math.exp(-(x/12)**3))/x**3)
# other_terms_dV_dDmorocco= diameters['diam_mean'].apply(lambda x: (math.exp(-(x/12)**3)))
#
# TEST_dN_dlnD_morocco=(vol_frac_tot_morocco[min_bin_soil:max_bin_soil]*other_terms_dN_morocco[min_bin_soil:max_bin_soil])/(vol_frac_tot_morocco[min_bin_soil:max_bin_soil]*other_terms_dN_dDmorocco[min_bin_soil:max_bin_soil]*dD[min_bin_soil:max_bin_soil]).sum()
# TEST_dV_dlnD_morocco=(vol_frac_tot_morocco[min_bin_soil:max_bin_soil]*other_terms_dV_morocco[min_bin_soil:max_bin_soil])/(vol_frac_tot_morocco[min_bin_soil:max_bin_soil]*other_terms_dV_dDmorocco[min_bin_soil:max_bin_soil]*dD[min_bin_soil:max_bin_soil]).sum()
#
# plt.figure()
# plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil],TEST_dN_dlnD_morocco,label='test')
# plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil],dN_dlnD_renorm_morocco,label='Morocco')
# plt.xscale('log')
# plt.ylabel('dN/dlnD')
# plt.legend()
# plt.grid()

#Now we want to test the sensibility of lambda for Iceland
lamda_tot=[0.1,0.8,2,3,5,10,12,20,50,100,300]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
for lamda in lamda_tot:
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
    dN_dlnD_renorm_iceland = dN_dlnD_iceland.iloc[min_bin_soil:max_bin_soil] / (
                dN_dlnD_iceland.iloc[min_bin_soil:max_bin_soil] * dD[min_bin_soil:max_bin_soil] / diameters.diam_mean[
                                                                                                  min_bin_soil:max_bin_soil]).sum()
    dV_dlnD_renorm_iceland = dV_dlnD_iceland.iloc[min_bin_soil:max_bin_soil] / (
                dV_dlnD_iceland.iloc[min_bin_soil:max_bin_soil] * dD[min_bin_soil:max_bin_soil] / diameters.diam_mean[
                                                                                                  min_bin_soil:max_bin_soil]).sum()

    ax1.plot(diameters.diam_mean[30:58], dV_dlnD_renorm_iceland, '-', label='lambda='+str(lamda), lw=4)
    ax2.plot(diameters.diam_mean[30:58], dN_dlnD_renorm_iceland, '-', label='lambda='+str(lamda), lw=4)
    ax2.legend()
y_minor = mticker.LogLocator(base=10.0, subs=np.arange(1.0, 10.0) * 0.1, numticks=10)
ax1.yaxis.set_minor_locator(y_minor)
ax1.yaxis.set_minor_formatter(mticker.NullFormatter())
ax1.xaxis.set_minor_locator(y_minor)
ax1.xaxis.set_minor_formatter(mticker.NullFormatter())
log_locator_major = mticker.LogLocator(base=10.0, numticks=2)
ax1.yaxis.set_major_locator(log_locator_major)
# Set major locator for x-axis with base 10
ax1.xaxis.set_major_locator(mticker.LogLocator(base=10.0))
ax1.grid(b=True, which='major', color='k', linestyle='-')
ax1.grid(b=True, which='minor', color='grey', linestyle='--')
ax1.set_xscale('log')
ax1.set_yscale('log')
ax1.set_xlabel('Mean diameter',fontsize=18)
ax1.set_ylabel('Norm. dV/dlnD',fontsize=18)
ax1.legend()
ax2.yaxis.set_minor_locator(y_minor)
ax2.yaxis.set_minor_formatter(mticker.NullFormatter())
ax2.xaxis.set_minor_locator(y_minor)
ax2.xaxis.set_minor_formatter(mticker.NullFormatter())
ax2.yaxis.set_major_locator(log_locator_major)
# Set major locator for x-axis with base 10
ax2.xaxis.set_major_locator(mticker.LogLocator(base=10.0))
ax2.grid(b=True, which='major', color='k', linestyle='-')
ax2.grid(b=True, which='minor', color='grey', linestyle='--')
ax2.set_xscale('log')
ax2.set_yscale('log')
ax2.set_xlabel('Mean diameter',fontsize=18)
ax2.set_ylabel('Norm. dN/dlnD',fontsize=18)
ax2.legend()

##########################################################################
##########################################################################
##########################################################################
#OTHER TESTS
#New tests considering the volume fraction below 0.65microns
#Morocco


#Iceland
vol_frac_tot_iceland=[]
for i,idx in enumerate(surf_vol_fract['mean_surf_vol_frac_wet'][0]):
    vol_frac=((surf_vol_fract['mean_surf_vol_frac_wet'][0]/100).iloc[0:(i+1)]).sum()
    vol_frac_tot_iceland.append(vol_frac)

#We create a vol_frac starting in the bin (0.63-0.70)microns (included)
vol_frac_tot_re=vol_frac_tot_iceland[30:]
#Bin 33 (0.89-1.002)microns
#Bin 30 (0.632-0.70)microns
#Bin 58 (14.158-15.886)microns
min_bin_soil=30
max_bin_soil=58

other_terms_dN_iceland= diameters['diam_mean'].iloc[min_bin_soil:max_bin_soil].apply(lambda x: (math.exp(-(x/12)**3))/x**2)
other_terms_dV_iceland= diameters['diam_mean'].iloc[min_bin_soil:max_bin_soil].apply(lambda x: x*(math.exp(-(x/12)**3)))

other_terms_dN_dDiceland= diameters['diam_mean'].iloc[min_bin_soil:max_bin_soil].apply(lambda x: (math.exp(-(x/12)**3))/x**3)
other_terms_dV_dDiceland= diameters['diam_mean'].iloc[min_bin_soil:max_bin_soil].apply(lambda x: (math.exp(-(x/12)**3)))


dN_dlnD_iceland=(vol_frac_tot_iceland*other_terms_dN_iceland)/(vol_frac_tot_iceland*other_terms_dN_dDiceland*dD).sum()
dV_dlnD_iceland=(vol_frac_tot_iceland*other_terms_dV_iceland)/(vol_frac_tot_iceland*other_terms_dV_dDiceland*dD).sum()


dN_dlnD_renorm_morocco=dN_dlnD_morocco.iloc[min_bin_soil:max_bin_soil]/(dN_dlnD_morocco.iloc[min_bin_soil:max_bin_soil]*dlnd_soil[min_bin_soil:max_bin_soil]).sum()



dN_dlnD_renorm_morocco=dN_dlnD_morocco.iloc[min_bin_soil:max_bin_soil]/(dN_dlnD_morocco.iloc[min_bin_soil:max_bin_soil]/diameters.diam_mean[min_bin_soil:max_bin_soil]).sum()
dV_dlnD_renorm_morocco=dV_dlnD_morocco.iloc[min_bin_soil:max_bin_soil]/(dV_dlnD_morocco.iloc[min_bin_soil:max_bin_soil]/diameters.diam_mean[min_bin_soil:max_bin_soil]).sum()
dN_dlnD_renorm_iceland=dN_dlnD_iceland.iloc[min_bin_soil:max_bin_soil]/(dN_dlnD_iceland.iloc[min_bin_soil:max_bin_soil]/diameters.diam_mean[min_bin_soil:max_bin_soil]).sum()
dV_dlnD_renorm_iceland=dV_dlnD_iceland.iloc[min_bin_soil:max_bin_soil]/(dV_dlnD_iceland.iloc[min_bin_soil:max_bin_soil]/diameters.diam_mean[min_bin_soil:max_bin_soil]).sum()


#Test
#Morocco
vol_frac_renorm=paved_sed_vol_fract['mean_paved_sed_vol_frac_wet'][0].iloc[30:58]/(paved_sed_vol_fract['mean_paved_sed_vol_frac_wet'][0].iloc[30:58]).sum()
vol_frac_tot_morocco=[]
for i,idx in enumerate(vol_frac_renorm):
    vol_frac=(vol_frac_renorm.iloc[0:(i+1)]).sum()
    vol_frac_tot_morocco.append(vol_frac)
other_terms_dN_morocco= diameters['diam_mean'].iloc[30:58].apply(lambda x: (math.exp(-(x/12)**3))/x**2)
other_terms_dV_morocco= diameters['diam_mean'].iloc[30:58].apply(lambda x: x*(math.exp(-(x/12)**3)))

other_terms_dN_dDmorocco= diameters['diam_mean'].iloc[30:58].apply(lambda x: (math.exp(-(x/12)**3))/x**3)
other_terms_dV_dDmorocco= diameters['diam_mean'].iloc[30:58].apply(lambda x: (math.exp(-(x/12)**3)))


dN_dD_morocco=(vol_frac_tot_morocco*diameters['diam_mean'].iloc[30:58].apply(lambda x: (math.exp(-(x/12)**3))/x**3))/(vol_frac_tot_morocco*other_terms_dN_dDmorocco).sum()
dV_dD_morocco=(vol_frac_tot_morocco*diameters['diam_mean'].iloc[30:58].apply(lambda x: (math.exp(-(x/12)**3))))/(vol_frac_tot_morocco*other_terms_dV_dDmorocco).sum()

dN_dlnD_morocco=(vol_frac_tot_morocco*other_terms_dN_morocco)/(vol_frac_tot_morocco*other_terms_dN_dDmorocco*dD).sum()
dV_dlnD_morocco=(vol_frac_tot_morocco*other_terms_dV_morocco)/(vol_frac_tot_morocco*other_terms_dV_dDmorocco*dD).sum()

plt.figure()
plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil],dN_dlnD_renorm_morocco,label='Morocco method1')
plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil],dN_dlnD_morocco,label='Morocco method2')
plt.xscale('log')
plt.ylabel('dN/dlnD')
plt.legend()
plt.grid()