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
from Open_netcdf_files import open_saltation_netcdf,open_psd_level2_netcdf, open_friction_vel_netcdf, open_datalogger_netcdf, open_any_netcdf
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
from scipy.optimize import curve_fit
from scipy.optimize import differential_evolution
import warnings
import matplotlib.patheffects as pe

########################################################################################
########################################################################################

#We plot the figures that we want each time
name_fig08='fig08_Fdiff_plus_vdrydep_cint_pl_cint_vset_R0_0009_Ra_0_02_alpha_0_6_EIN_30.png'
name_fig09='fig09_Fdiff_plus_vdrydep_cint_pl_cint_vset_R0_0009_Ra_0_02_alpha_0_6_EIN30.png'
name_figdrydep_vel_tuned='R0_0001_Ra_0_08_alpha_0_6_AIN1.png'
R_collectors=str(0.0001)
Ra_mult=str(0.14)
AIN_mult=str(1)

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


if local==True:
    path_folder = '/home/cgonzal6/Documents/graphs_paper1/'
    common_path = '/home/cgonzal6/Documents'
else:
    path_folder = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/Figures_paper1/final_figs_20221011/'
    common_path = '/esarchive/scratch/cgonzal6'
#We specify the frequency of the data (for instruments connected to datalogger 1 is always 1S) and the path where we have the netcdf files
Freq = '1S'
dat_nb = 1  #dat_nb=1 refers to datalogger1 and dat_nb=2 refers to datalogger2
###PRESSURE###
path= common_path+'/FRAGMENT_MOROCCO/data_organized/lev1b/barometer/p015.nc'
p = open_datalogger_netcdf(path, Freq='1S', dat_nb=1)
p = p.replace(-9999, np.nan)

######## TEMPERATURE ##########
path=common_path+'/FRAGMENT_MOROCCO/data_organized/lev1b/rtd_temp/t.nc'  #Path where it is the temperature file
t= open_datalogger_netcdf(path, Freq, dat_nb)
t = t.replace(-9999, np.nan) #This is to replace all the -9999 by nans

######## TEMPERATURE 0.5m ##########
path=common_path+'/FRAGMENT_MOROCCO/data_organized/lev1b/temp_rh/t005.nc'  #Path where it is the temperature at 0,5m file
t005= open_datalogger_netcdf(path, Freq, dat_nb)
t005 = t005.replace(-9999, np.nan) #This is to replace all the -9999 by nans

######## RELATIVE HUMIDITY 0.5m ##########
path=common_path+'/FRAGMENT_MOROCCO/data_organized/lev1b/temp_rh/rh005.nc'  #Path where it is the relative humidity at 0.5m file
rh005 = open_datalogger_netcdf(path, Freq, dat_nb)
rh005 = rh005.replace(-9999, np.nan) #This is to replace all the -9999 by nans

##### WIND SPEED ######
path=common_path+'/FRAGMENT_MOROCCO/data_organized/lev1b/2dsonics/wspd.nc'  #Path where it is the wind speed file
wspd = open_datalogger_netcdf(path, Freq, dat_nb)
wspd = wspd.replace(-9999, np.nan) #This is to replace all the -9999 by nans
##### WIND DIRECTION ######
path=common_path+'/FRAGMENT_MOROCCO/data_organized/lev1b/2dsonics/sdir.nc'  #Path where it is the wind direction file
sdir = open_datalogger_netcdf(path, Freq, dat_nb)
sdir = sdir.replace(-9999, np.nan) #This is to replace all the -9999 by nans
##### SOIL HUMIDITY1######
path=common_path+'/FRAGMENT_MOROCCO/data_organized/lev1b/reflectometers/smch1.nc'  #Path where it is the smch1 file
smch1 = open_datalogger_netcdf(path, Freq, dat_nb)
smch1 = smch1.replace(-9999, np.nan) #This is to replace all the -9999 by nans
##### SOIL HUMIDITY2######
path=common_path+'/FRAGMENT_MOROCCO/data_organized/lev1b/reflectometers/smch2.nc'  #Path where it is the smch2 file
smch2 = open_datalogger_netcdf(path, Freq, dat_nb)
smch2 = smch2.replace(-9999, np.nan) #This is to replace all the -9999 by nans
##### SOIL HUMIDITY3######
path=common_path+'/FRAGMENT_MOROCCO/data_organized/lev1b/reflectometers/smcv.nc'  #Path where it is the smcv file
smcv = open_datalogger_netcdf(path, Freq, dat_nb)
smcv = smcv.replace(-9999, np.nan) #This is to replace all the -9999 by nans
################ 15 MIN AVG FOR FILES FROM DATALOGGER 1 #########################
#We do a 15-min average for wind speed
wspd_avg15min = wspd.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00
smch1_avg15min = smch1.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00
smch2_avg15min = smch2.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00
smcv_avg15min = smcv.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00
#We calculate the wind components for each height at 1s resolution
wind_comp_004=wind_components(wspd.wspd004,sdir.sdir004)
wind_comp_008=wind_components(wspd.wspd008,sdir.sdir008)
wind_comp_02=wind_components(wspd.wspd02,sdir.sdir02)
wind_comp_05=wind_components(wspd.wspd05,sdir.sdir05)
wind_comp_10=wind_components(wspd.wspd10,sdir.sdir10)
wind_comp = pd.concat([wind_comp_004,wind_comp_008,wind_comp_02,wind_comp_05,wind_comp_10], axis=1)
wind_comp.columns=['U_004','V_004','U_008','V_008','U_02','V_02','U_05','V_05','U_10','V_10']
del wind_comp_02, wind_comp_008, wind_comp_004, wind_comp_10, wind_comp_05

#We do a 15-min average
t_avg15min = t.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00
t005_avg15min = t005.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00
p_avg15min = p.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00
rh005_avg15min = rh005.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00
sdir_avg15min = mean_sdir(wind_comp) #We calculate 15min avg wind direction of 2 sonics

##### FRICTION VELOCITY #######
path_u = common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/u_star_law.nc'
u_star_law = open_friction_vel_netcdf(path_u)
u_star_law = u_star_law.replace(-9999, np.nan)
##### ROUGHNESS LENGTH #######
path_z0 = common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/z0_law.nc'
z0_law = (open_friction_vel_netcdf(path_z0))
z0_law = z0_law.replace(-9999, np.nan)
##### HEAT FLUX #######
path_hfx = common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/hfx_law.nc'
hfx_law = (open_friction_vel_netcdf(path_hfx))
hfx_law =hfx_law.replace(-9999, np.nan)
#### Z/l=ZETA ####
path_zeta_law = common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/zeta_law.nc'
zeta_law = open_friction_vel_netcdf(path_zeta_law)
zeta_law  = zeta_law.replace(-9999, np.nan)
path = common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/santris/MOR19_201909'
#### SALTATION FLUX ######
Q = pd.DataFrame()
Q_avg15min = pd.DataFrame()
dmean_1min=pd.DataFrame()
dmean_15min=pd.DataFrame()
for i in range(1, 30):
    dia = "%02d" % (i)
    whole_path = path + dia + '_saltation_flux.nc'
    Q_daily, Q_avg15min_daily,dmean1min_daily, dmean_avg15min_daily = open_saltation_netcdf(whole_path)
    print(whole_path)
    Q = Q.append(Q_daily)
    Q_avg15min = Q_avg15min.append(Q_avg15min_daily)
    dmean_1min = dmean_1min.append(dmean1min_daily)
    dmean_15min = dmean_15min.append(dmean_avg15min_daily)

#We open netcdf files of PSD from fidas1_upper and fidas2_lower
#PSD are in particles/cm³
#Specify the path of the file that you want to open
if corrected_val==True:
    path_lower = [
        common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190903_111500_corrected.nc',
        common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190907_111500_corrected.nc']
else:
    path_lower= [common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190903_111500.nc', common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190907_111500.nc']

path_upper = [
    common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190903_111500.nc',
    common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190907_111500.nc']
psd_dataframe_upper = pd.DataFrame()
psd_dataframe_lower = pd.DataFrame()

#We open and combine both files (from 3rd to 7th Sept and from 7th Sept to 1st Oct)
for i in range(len(path_lower)):
    ### We open all the netcdf files of the campaign and save each one in one element of a list (array of arrays)
    psd_dataframe_upper_aux, diameters = open_psd_level2_netcdf(path_upper[i])
    psd_dataframe_lower_aux, diameters = open_psd_level2_netcdf(path_lower[i])
    psd_dataframe_upper = psd_dataframe_upper.append(psd_dataframe_upper_aux)
    psd_dataframe_lower = psd_dataframe_lower.append(psd_dataframe_lower_aux)

del psd_dataframe_upper_aux, psd_dataframe_lower_aux
#We fill the gaps between files with nans
psd_dataframe_upper = psd_dataframe_upper.reindex(pd.date_range(start=psd_dataframe_upper.index[0], end=psd_dataframe_upper.index[-1], freq='15min'))
psd_dataframe_lower = psd_dataframe_lower.reindex(pd.date_range(start=psd_dataframe_lower.index[0], end=psd_dataframe_lower.index[-1], freq='15min'))

#We replace -9999 values by nans
psd_dataframe_upper = psd_dataframe_upper.replace(-9999, np.nan)
psd_dataframe_lower = psd_dataframe_lower.replace(-9999, np.nan)

#We want the sqrt(dmin*dmax) as diam_mean
diameters['diam_mean'] = np.sqrt(diameters.diam_min * diameters.diam_max)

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
        plt.figure()
        plt.plot(new_diam_file.iloc[10:74, 0], new_diam_file.iloc[10:74, 0], '-',markersize=0.5,
                 label='y=x',color='black')
        plt.plot(new_diam_file.iloc[10:74, 0],new_diam_file.iloc[10:74, 1],'-o',markersize=0.5,label='Optical diam. vs geom. diam.',color='red')
        plt.grid()
        minor_locator = AutoMinorLocator(2)
        plt.gca().xaxis.set_minor_locator(minor_locator)
        plt.gca().yaxis.set_minor_locator(minor_locator)
        plt.grid(which='minor')
        plt.xlabel('Default optical diameter from Fidas (µm)',fontsize=14)
        plt.ylabel('Dust geometric diameter (µm)',fontsize=14)
        plt.legend()
        plt.title('Linear scale',fontsize=14)
        #Tri-axial ellipsoid diameters with ref.ind. 1.49 k=0.0015i (µm)
        plt.figure()
        plt.plot(new_diam_file.iloc[10:74, 0], new_diam_file.iloc[10:74, 0], '-',markersize=0.5,
                 label='y=x', color='black')
        plt.plot(new_diam_file.iloc[10:74, 0], new_diam_file.iloc[10:74, 1],'-o',markersize=0.5,
                 label='Optical diam. vs geom. diam.', color='red')
        plt.grid()
        plt.grid(which='minor')
        plt.xlabel('Default optical diameter from Fidas (µm)',fontsize=14)
        plt.ylabel('Dust geometric diameter (µm)',fontsize=14)
        plt.yscale('log')
        plt.xscale('log')
        plt.legend()
        plt.title('Log. scale',fontsize=14)
        diameters = pd.DataFrame(
            {'diam_min': np.array(new_diam_file.iloc[:-1, 1]), 'diam_max': np.array(new_diam_file.iloc[1:, 1])})
        diameters['diam_mean'] = np.sqrt(diameters.diam_min * diameters.diam_max)

    return diameters

if method=='Yue' or method=='Jeronimo':
    diameters_after_conversion=load_diameters(method,dust_shape,ref_ind)
    if method=='Yue':
        diameters.diam_min[10:74] = np.array(diameters_after_conversion.diam_min)
        diameters.diam_max[10:74] = np.array(diameters_after_conversion.diam_max)
        diameters.diam_mean[10:74] = np.array(diameters_after_conversion.diam_mean)
    if method=='Jeronimo':
        diameters.diam_min[0:-1] = np.array(diameters_after_conversion.diam_min)
        diameters.diam_max[0:-1] = np.array(diameters_after_conversion.diam_max)
        diameters.diam_mean[0:-1] = np.array(diameters_after_conversion.diam_mean)

##For some applications we want to limit the size intervals
# 0.2 to 17.78microns (if  grouping of 2 intervals)
# 0.2 to 19.10microns (if grouping of 3 or 4 intervals or without grouping)
if ((limit_int == True) and (aggreg_int == True) and (nb_group_int==2)): #this is to group two contiguous intervals
    psd_dataframe_upper=psd_dataframe_upper.iloc[:,10:72]
    psd_dataframe_upper = psd_dataframe_upper.T.reset_index(drop=True).T
    psd_dataframe_lower=psd_dataframe_lower.iloc[:,10:72]
    psd_dataframe_lower = psd_dataframe_lower.T.reset_index(drop=True).T
    diameters = diameters[10:72].reset_index(drop=True)
elif (limit_int==True and aggreg_int==False) or ((limit_int == True) and (aggreg_int == True) and (nb_group_int==4))or((limit_int == True) and (aggreg_int == True) and (nb_group_int==3)):
    psd_dataframe_upper=psd_dataframe_upper.iloc[:,10:73]
    psd_dataframe_upper = psd_dataframe_upper.T.reset_index(drop=True).T
    psd_dataframe_lower=psd_dataframe_lower.iloc[:,10:73]
    psd_dataframe_lower = psd_dataframe_lower.T.reset_index(drop=True).T
    diameters = diameters[10:73].reset_index(drop=True)

###We aggregate by two or three the intervals once the PSD has been transformed to mass
def aggregation_intervals(psd_dataframe_upper, psd_dataframe_lower,F_diffusive_nb,deposition_flux_nb_dry_dep,diameters,nb_group_int,last_col):
    psd_dataframe_upper_aggregate = pd.DataFrame()
    psd_dataframe_lower_aggregate = pd.DataFrame()
    F_diffusive_nb_aggregate = pd.DataFrame()
    deposition_flux_nb_dry_dep_aggregate = pd.DataFrame()
    diameters_aggregate_min = []
    diameters_aggregate_max = []
    if last_col==True:
        psd_dataframe_upper=psd_dataframe_upper.iloc[:,:-1] #To not use last column that contains Cn
        psd_dataframe_lower=psd_dataframe_lower.iloc[:,:-1]
        F_diffusive_nb=F_diffusive_nb.iloc[:,:-1]
        deposition_flux_nb_dry_dep = deposition_flux_nb_dry_dep.iloc[:, :-1]
    for idx, i in enumerate(range(0, psd_dataframe_upper.shape[1], nb_group_int)):
        print(idx,i, psd_dataframe_upper.shape[1], nb_group_int)
        psd_dataframe_upper_aggregate[idx] = (psd_dataframe_upper.iloc[:, i:i + nb_group_int]).sum(axis=1,min_count=1)
        psd_dataframe_lower_aggregate[idx] = (psd_dataframe_lower.iloc[:, i:i + nb_group_int]).sum(axis=1,min_count=1)
        F_diffusive_nb_aggregate[idx] = (F_diffusive_nb.iloc[:, i:i + nb_group_int]).sum(axis=1,min_count=1)
        deposition_flux_nb_dry_dep_aggregate[idx] = (deposition_flux_nb_dry_dep.iloc[:, i:i + nb_group_int]).sum(axis=1,min_count=1)
        diameters_aggregate_min.append(diameters.diam_min[i])
        if nb_group_int==4 and i==60:
            diameters_aggregate_max.append(diameters.diam_max[i + nb_group_int - 2])
        else:
            diameters_aggregate_max.append(diameters.diam_max[i + nb_group_int-1])

    diameters = pd.DataFrame({'diam_min': diameters_aggregate_min, 'diam_max': diameters_aggregate_max})
    # We calculate mean_diameter for each interval
    #diameters['diam_mean'] = diameters.diam_min + ((diameters.diam_max - diameters.diam_min) / 2)
    diameters['diam_mean']=np.sqrt(diameters.diam_min*diameters.diam_max)
    return psd_dataframe_upper_aggregate, psd_dataframe_lower_aggregate,F_diffusive_nb_aggregate,deposition_flux_nb_dry_dep_aggregate,diameters

################# TIME PERIODS FOR FILES FROM DATALOGGER 1 ######################
#We specify the dates to have the same timestamp in all the measurements
#interval_of_study_start = '2019-09-03 11:15:00'
interval_of_study_start = '2019-09-04 00:00:00'
#interval_of_study_end = '2019-09-29 23:45:00'
interval_of_study_end = '2019-10-01 08:00:00'
psd_dataframe_upper = psd_dataframe_upper.loc[interval_of_study_start:interval_of_study_end]
psd_dataframe_lower = psd_dataframe_lower.loc[interval_of_study_start:interval_of_study_end]

# We load diffusive fluxes
#upper_limit_bin=73 if we want to group later by 3 or 4 contiguous bins or without grouping
#when we group by 4 last bin contains 3 original bins instead of 4 due to the total amount of bins
#upper_llimit_bin=72 if we want to group later by 2 contiguous bins
correction_heavy_1m,cte_uncert,Z0S1,VDDP2_zhang2001,VDDP2_zhang_tuned, F_diffusive_nb, F_diffusive_mass, F_diffusive_nb_without_heavy_correction, F_diffusive_mass_without_heavy_correction, deposition_flux_nb, deposition_flux_mass, a_upper_inst_F, b_upper_inst_F, c_upper_inst_F, C_r_nb_upper_inst_F, C_r_upper_inst_F, F_c_nb, F_c_mass, surf_deposition_flux_nb_upper_inst_F, surf_deposition_flux_mass_upper_inst_F, dust_flux_nb_inst_F, dust_flux_mass_inst_F, diameters_fluxes = calculations_dust_fluxes(
    "",correction_fidasU,local,method,dust_shape,ref_ind,diameters,psd_dataframe_upper,psd_dataframe_lower,method=1, z0_type='instant', model='kind', lower_limit_PSD_bin=10, upper_limit_PSD_bin=73, limit_int=True,heavy_corr=False,
    aggreg_int=False, corrected_val=False, friction_vel='law', only_pos_val=False,new_test=False)

#This just to be able to extract VDDP1
dif_percent_conc_nb_pos,dif_percent_conc_nb_neg,correction_heavy,cte_uncert,Z0S12, psd_intermediate_nb2, psd_intermediate_mass2, terminal_vel_avg15min2, VDDP1_sylv, F_diffusive_nb2, F_diffusive_mass2, F_diffusive_nb_without_heavy_correction2, F_diffusive_mass_without_heavy_correction2, deposition_flux_nb2, deposition_flux_mass2, F_c_nb2, F_c_mass2, deposition_flux_nb_dry_dep, deposition_flux_mass_dry_dep, dust_flux_nb_dd2, dust_flux_mass_dd2, diameters2 = calculations_dust_fluxes(
    "",correction_fidasU,local,method, dust_shape, ref_ind,diameters,psd_dataframe_upper,psd_dataframe_lower,method=2, z0_type='', model='', lower_limit_PSD_bin=10, upper_limit_PSD_bin=73,
    limit_int=True, heavy_corr=False,aggreg_int=False, corrected_val=False, friction_vel='law', only_pos_val=False,new_test=False)

#For a test 28/02/2023
F_diffusive_nb_orig = copy.deepcopy(F_diffusive_nb)
F_diffusive_mass_orig = copy.deepcopy(F_diffusive_mass)

#For the first paper we use F_diffusive without correction for heavy particle
#For shortening the name I impose the following:
F_diffusive_nb=F_diffusive_nb_without_heavy_correction
F_diffusive_mass=F_diffusive_mass_without_heavy_correction

#In the code is define as negative but we are interested in absolute values
deposition_flux_nb_dry_dep=-deposition_flux_nb_dry_dep
deposition_flux_mass_dry_dep=-deposition_flux_mass_dry_dep

#We transform psd from number to mass in micrograms/m³
psd_dataframe_upper['Cn'] = psd_dataframe_upper.iloc[:, 0:(psd_dataframe_upper.shape[1])].sum(axis=1,min_count=1)
psd_dataframe_upper_mass = PSD_in_mass(psd_dataframe_upper, diameters,'log_mean')
psd_dataframe_upper=psd_dataframe_upper*pow(10, 6)#we transform Particles/cm³ to Particles/m³

psd_dataframe_lower['Cn'] = psd_dataframe_lower.iloc[:, 0:(psd_dataframe_lower.shape[1])].sum(axis=1,min_count=1)
psd_dataframe_lower_mass = PSD_in_mass(psd_dataframe_lower, diameters,'log_mean')
psd_dataframe_lower=psd_dataframe_lower*pow(10, 6)#we transform Particles/cm³ to Particles/m³


#this is to do in original resolution. We correct the systematic error of FidasU with lambdas in original resolution
if fig06==True:
    lambdas_nb, lambdas_mass, std_random_dev_nb, std_random_dev_mass,a_nb,b_nb,a_mass,b_mass = lamda_and_random_dev_calc(local,
                                                                                                 limit_lambda=False,
                                                                                                 aggreg_int=False)
    psd_dataframe_upper_corrected = psd_dataframe_upper.iloc[:, :-1] * lambdas_nb
    psd_dataframe_upper_mass_corrected= psd_dataframe_upper_mass.iloc[:, :-1] * lambdas_mass
    psd_dataframe_upper_corrected['Cn'] = psd_dataframe_upper_corrected.iloc[:, 0:(psd_dataframe_upper_corrected.shape[1])].sum(axis=1,
                                                                                                  min_count=1)
    psd_dataframe_upper_mass_corrected['Cn_mass'] = psd_dataframe_upper_mass_corrected.iloc[:,
                                          0:(psd_dataframe_upper_mass_corrected.shape[1])].sum(axis=1, min_count=1)

    psd_dataframe_upper=psd_dataframe_upper_corrected
    psd_dataframe_upper_mass=psd_dataframe_upper_mass_corrected

if aggreg_int == True and fig07==True:
    #In fig07 we represent FidasU corrected in integrated size bin resolution, calcualted as the original lambdas multiplied by the fidasU concentr. and then integrating the size bins
    lambdas_nb, lambdas_mass, std_random_dev_nb, std_random_dev_mass,a_nb,b_nb,a_mass,b_mass = lamda_and_random_dev_calc(local,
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
    psd_dataframe_upper, psd_dataframe_lower,F_diffusive_nb,deposition_flux_nb_dry_dep, diameters_nb = aggregation_intervals(psd_dataframe_upper_corrected,
                                                                                psd_dataframe_lower,F_diffusive_nb,deposition_flux_nb_dry_dep, diameters,nb_group_int,last_col=True)
    psd_dataframe_upper_mass, psd_dataframe_lower_mass,F_diffusive_mass,deposition_flux_mass_dry_dep, diameters = aggregation_intervals(psd_dataframe_upper_mass_corrected,
                                                                                psd_dataframe_lower_mass, F_diffusive_mass,deposition_flux_mass_dry_dep,diameters,nb_group_int,last_col=True)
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
    #In fig08 and fig09 the uncertainty is propagated using FidasU corrected in integrated size bin resolution, calcualted as the integrated lambdas multiplied by the integrated fidasU concentr.
    #For this reason we obtain the psd_dataframe_upper in integrated size bin resolution (without correcting the lambdas)
    # We will apply the lambdas later when calculating the uncertainty
    psd_dataframe_upper, psd_dataframe_lower,F_diffusive_nb,deposition_flux_nb_dry_dep, diameters_nb = aggregation_intervals(psd_dataframe_upper,
                                                                                psd_dataframe_lower,F_diffusive_nb,deposition_flux_nb_dry_dep, diameters,nb_group_int,last_col=True)
    psd_dataframe_upper_mass, psd_dataframe_lower_mass,F_diffusive_mass,deposition_flux_mass_dry_dep, diameters = aggregation_intervals(psd_dataframe_upper_mass,
                                                                                psd_dataframe_lower_mass, F_diffusive_mass,deposition_flux_mass_dry_dep,diameters,nb_group_int,last_col=True)
    #In case we integrate intervals we need to calculate Cn and Cn_mass otherwise it is already calculated
    psd_dataframe_upper['Cn'] = psd_dataframe_upper.iloc[:, 0:(psd_dataframe_upper.shape[1])].sum(axis=1,min_count=1)
    psd_dataframe_upper_mass['Cn_mass'] = psd_dataframe_upper_mass.iloc[:, 0:(psd_dataframe_upper_mass.shape[1])].sum(axis=1, min_count=1)
    psd_dataframe_lower['Cn'] = psd_dataframe_lower.iloc[:, 0:(psd_dataframe_lower.shape[1])].sum(axis=1,min_count=1)
    psd_dataframe_lower_mass['Cn_mass'] = psd_dataframe_lower_mass.iloc[:, 0:(psd_dataframe_lower_mass.shape[1])].sum(axis=1,min_count=1)
    F_diffusive_nb['Cn'] = F_diffusive_nb.iloc[:, 0:(F_diffusive_nb.shape[1])].sum(axis=1,min_count=1)
    F_diffusive_mass['Cn_mass'] = F_diffusive_mass.iloc[:, 0:(F_diffusive_mass.shape[1])].sum(axis=1,min_count=1)
    deposition_flux_nb_dry_dep['Cn']=deposition_flux_nb_dry_dep.iloc[:, 0:(F_diffusive_mass.shape[1])].sum(axis=1,min_count=1)
    deposition_flux_mass_dry_dep['Cn_mass']=deposition_flux_mass_dry_dep.iloc[:, 0:(F_diffusive_mass.shape[1])].sum(axis=1,min_count=1)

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

#We need to recalculate Cn and Cn_mass because we have deleted the values of bins below 0.26 microns
#In case we integrate intervals we need to calculate Cn and Cn_mass otherwise it is already calculated
psd_dataframe_upper['Cn'] = psd_dataframe_upper.iloc[:, 0:(psd_dataframe_upper.shape[1])-1].sum(axis=1,min_count=1)
psd_dataframe_upper_mass['Cn_mass'] = psd_dataframe_upper_mass.iloc[:, 0:(psd_dataframe_upper_mass.shape[1])-1].sum(axis=1, min_count=1)
psd_dataframe_lower['Cn'] = psd_dataframe_lower.iloc[:, 0:(psd_dataframe_lower.shape[1])-1].sum(axis=1,min_count=1)
psd_dataframe_lower_mass['Cn_mass'] = psd_dataframe_lower_mass.iloc[:, 0:(psd_dataframe_lower_mass.shape[1])-1].sum(axis=1,min_count=1)
F_diffusive_nb['Cn'] = F_diffusive_nb.iloc[:, 0:(F_diffusive_nb.shape[1])-1].sum(axis=1,min_count=1)
F_diffusive_mass['Cn_mass'] = F_diffusive_mass.iloc[:, 0:(F_diffusive_mass.shape[1])-1].sum(axis=1,min_count=1)

################# TIME PERIODS FOR FILES FROM DATALOGGER 1 ######################
#We specify the dates to have the same timestamp in all the measurements
#interval_of_study_start = '2019-09-03 11:15:00'
interval_of_study_start = '2019-09-04 00:00:00'
#interval_of_study_end = '2019-09-29 23:45:00'
interval_of_study_end = '2019-10-01 08:00:00'
smch1_avg15min= smch1_avg15min.loc[interval_of_study_start:interval_of_study_end]
smch2_avg15min= smch2_avg15min.loc[interval_of_study_start:interval_of_study_end]
smcv_avg15min= smcv_avg15min.loc[interval_of_study_start:interval_of_study_end]
#smch1_avg15min.iloc[u_star_law.u_star_law.isna().nonzero()[0], :] = np.nan
#smch2_avg15min.iloc[u_star_law.u_star_law.isna().nonzero()[0], :] = np.nan
#u_star_law.iloc[smch1_avg15min.smch1.isna().nonzero()[0], :] = np.nan
t_avg15min= t_avg15min.loc[interval_of_study_start:interval_of_study_end]
p_avg15min = p_avg15min.loc[interval_of_study_start:interval_of_study_end]
t005_avg15min= t005_avg15min.loc[interval_of_study_start:interval_of_study_end]
rh005_avg15min= rh005_avg15min.loc[interval_of_study_start:interval_of_study_end]
wspd_avg15min= wspd_avg15min.loc[interval_of_study_start:interval_of_study_end]
sdir_avg15min = sdir_avg15min.loc[interval_of_study_start:interval_of_study_end]
u_star_law = u_star_law.loc[interval_of_study_start:interval_of_study_end]
z0_law = z0_law.loc[interval_of_study_start:interval_of_study_end]
hfx_law = hfx_law.loc[interval_of_study_start:interval_of_study_end]
zeta_law = zeta_law.loc[interval_of_study_start:interval_of_study_end]
Q_avg15min = Q_avg15min.loc[interval_of_study_start:interval_of_study_end]
#We have less values of Q because data finish on 29sept at 23:45h so we add nans until 1oct 8h
Q_avg15min = Q_avg15min.reindex(
    pd.date_range(start=u_star_law.index[0], end=u_star_law.index[-1],
                  freq='900s'))  # Filling the gaps with NaN
psd_dataframe_upper_mass = psd_dataframe_upper_mass.loc[interval_of_study_start:interval_of_study_end]
psd_dataframe_lower_mass = psd_dataframe_lower_mass.loc[interval_of_study_start:interval_of_study_end]
F_diffusive_nb = F_diffusive_nb.loc[interval_of_study_start:interval_of_study_end]
F_diffusive_mass = F_diffusive_mass.loc[interval_of_study_start:interval_of_study_end]
#F_diffusive_nb_without_heavy_correction =F_diffusive_nb_without_heavy_correction.loc[interval_of_study_start:interval_of_study_end]
#F_diffusive_mass_without_heavy_correction = F_diffusive_mass_without_heavy_correction.loc[interval_of_study_start:interval_of_study_end]
sandblasting_eff = pd.DataFrame((F_diffusive_mass.Cn_mass / 10 ** (9)) / (Q_avg15min.Q_santri4_bf))
sandblasting_eff.iloc[(np.where(sandblasting_eff < 0))[0]] = np.nan



dlogd = [(math.log(diameters.diam_max.iloc[idx] * pow(10, -6)) - math.log(diameters.diam_min.iloc[idx] * pow(10, -6))) for idx in range(len(diameters))]

#We create new sectors of wind direction only two directions
limits_sectors = [((sdir_avg15min.sdir02 >= 330) & (sdir_avg15min.sdir02 <= 360))|
                  ((sdir_avg15min.sdir02 >= 0) & (sdir_avg15min.sdir02 < 150)),
                             ((sdir_avg15min.sdir02 >= 150) & (sdir_avg15min.sdir02 < 330))]
limits_sectors_labels=['((sdir_avg15min.sdir02 >= 330) & (sdir_avg15min.sdir02 <= 360))|((sdir_avg15min.sdir02 >= 0) & (sdir_avg15min.sdir02 < 150))',
                  '((sdir_avg15min.sdir02 >= 150) & (sdir_avg15min.sdir02 < 330))']

if fig0809==True or fig_ratio_dry_dep_diff==True:
    if correction_fidasU==True:
        #We first correct the systematic deviation of the upper fidas and only propagate the random uncertainty
        #this is for calculating the parameter of correction during the intercomparison period
        lambdas_nb, lambdas_mass, std_random_dev_nb, std_random_dev_mass,a_nb,b_nb,a_mass,b_mass= lamda_and_random_dev_calc(local,limit_lambda=False,aggreg_int=True)

        psd_dataframe_upper_corrected=psd_dataframe_upper.iloc[:,:-1]*lambdas_nb
        psd_dataframe_upper_mass_corrected=psd_dataframe_upper_mass.iloc[:,:-1]*lambdas_mass

        if sigma_by_mass==True:
            #one_sigma_upper_corrected=a_nb*psd_dataframe_upper_corrected*psd_dataframe_upper_corrected**b_nb #Here we account only for 1 sigma
            one_sigma_upper_corrected=a_nb*psd_dataframe_upper_corrected*psd_dataframe_upper_corrected**b_nb #to account for 95% uncertainty we have to use 2 times sigma
            rho = 2.5 * pow(10, 12)  # dust density=2.5g/cm³=2.5*10¹2 microgramos/m³
            one_sigma_upper_mass_corrected = pd.DataFrame()
            for idx, i in enumerate(diameters.diam_mean):
                one_sigma_upper_mass_corrected[idx] = (one_sigma_upper_corrected.iloc[:, idx]).apply(
                    lambda x: x * math.pi * rho * (1 / 6) * ((i * pow(10, -6)) ** 3))
        else:
            one_sigma_upper_corrected=1*np.array(std_random_dev_nb)*psd_dataframe_upper_corrected #to account for 95% uncertainty we have to use 2 times sigma
            one_sigma_upper_mass_corrected = 1 * np.array(
                std_random_dev_mass) * psd_dataframe_upper_mass_corrected  # to account for 95% uncertainty we have to use 2 times sigma

        flux_uncert_nb=[cte_uncert.iloc[:,0:one_sigma_upper_corrected.shape[1]]*one_sigma_upper_corrected]
        flux_uncert_mass=[cte_uncert.iloc[:,0:one_sigma_upper_mass_corrected.shape[1]]*one_sigma_upper_mass_corrected]
    else:
        lambdas_nb, lambdas_mass, std_random_dev_nb, std_random_dev_mass = lamda_and_random_dev_calc(local,limit_lambda=False,aggreg_int=True)
        sigma_syst_concent_nb=0.95*abs(1 - np.array(lambdas_nb)) * psd_dataframe_upper.iloc[:,:-1]
        sigma_syst_concent_mass = 0.95 * abs(1 - np.array(lambdas_mass)) * psd_dataframe_upper_mass.iloc[:, :-1]

        sigma_syst_nb = cte_uncert.iloc[:,0:sigma_syst_concent_nb.shape[1]] * sigma_syst_concent_nb
        sigma_syst_mass = cte_uncert.iloc[:,0:sigma_syst_concent_mass.shape[1]] * sigma_syst_concent_mass

        one_sigma_upper = 1 * np.array(
            std_random_dev_nb) * psd_dataframe_upper.iloc[:,:-1]  # to account for 95% uncertainty we have to use 2 times sigma
        one_sigma_upper_mass = 1 * np.array(
            std_random_dev_mass) * psd_dataframe_upper_mass.iloc[:,:-1]  # to account for 95% uncertainty we have to use 2 times sigma

        sigma_rand_nb = cte_uncert.iloc[:, 0:one_sigma_upper.shape[1]] * one_sigma_upper
        sigma_rand_mass = cte_uncert.iloc[:,0:one_sigma_upper_mass.shape[1]] * one_sigma_upper_mass

        flux_uncert_nb =[sigma_rand_nb,sigma_syst_nb]
        flux_uncert_mass = [sigma_rand_mass,sigma_syst_mass]

#Test 07/03/2023 we calculate vdiff=-Fdiff/cint only for negative bins
psd_intermediate_nb_aggregate = aggregation_intervals_one_var(psd_intermediate_nb2,
                                                                               diameters_fluxes, nb_group_int,
                                                                               last_col=True)
vdiff=-F_diffusive_nb.iloc[:,:-1]/psd_intermediate_nb_aggregate

# We calculate the terminal velocity in integrated size bin resolution, using the mean of each 4 bins
# except the last one that are 3 bins
terminal_vel_avg15min_aggregate_sum = aggregation_intervals_one_var(terminal_vel_avg15min2,
                                                                    diameters_fluxes, nb_group_int,
                                                                    last_col=False)
terminal_vel_avg15min_aggregate = terminal_vel_avg15min_aggregate_sum.iloc[:, :-1] / 4
terminal_vel_avg15min_aggregate[15] = terminal_vel_avg15min_aggregate_sum.iloc[:, -1] / 3
#We only want to keep the values where vdiff=vdeposition is >0
vdiff=vdiff[vdiff > 0]
#We calculate vsett+vdiff
vd_aggregate = terminal_vel_avg15min_aggregate + vdiff

u_star_la = copy.deepcopy(u_star_law)
# We create intervals of friction velocity
u_star_la['intervals'] = pd.cut(u_star_la.u_star_law,
                                bins=[0, 0.05, 0.1, 0.15, 0.20, 0.25, 0.30, 0.35, 0.45, 0.55, 0.6]).astype(str)


def timestamps_friction_vel_intervals(u_star_law):
    index_0_005 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.0, 0.05]')[0], 0].index
    index_005_01 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.05, 0.1]')[0], 0].index
    index_01_015 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.1, 0.15]')[0], 0].index
    index_015_02 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.15, 0.2]')[0], 0].index
    index_020_025 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.2, 0.25]')[0], 0].index
    index_025_030 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.25, 0.3]')[0], 0].index
    index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.3, 0.35]')[0], 0].index
    index_035_045 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.35, 0.45]')[0], 0].index
    index_045_055 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.45, 0.55]')[0], 0].index
    index_050_060 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.55, 0.6]')[0], 0].index
    # We join in a list of list all the timesteps
    indexes_timestamps = []
    indexes_timestamps.append([index_0_005])
    indexes_timestamps.append([index_005_01])
    indexes_timestamps.append([index_01_015])
    indexes_timestamps.append([index_015_02])
    indexes_timestamps.append([index_020_025])
    indexes_timestamps.append([index_025_030])
    indexes_timestamps.append([index_030_035])
    indexes_timestamps.append([index_035_045])
    indexes_timestamps.append([index_045_055])
    indexes_timestamps.append([index_050_060])
    return indexes_timestamps


indexes_timestamps = timestamps_friction_vel_intervals(u_star_la)

vd_per_ustar = variable_classified_per_interval_ustar(vd_aggregate, indexes_timestamps)
vdiff_per_ustar = variable_classified_per_interval_ustar(vdiff, indexes_timestamps)
vd_sylv_per_ustar = variable_classified_per_interval_ustar(VDDP1_sylv, indexes_timestamps)
vd_zhang_per_ustar = variable_classified_per_interval_ustar(VDDP2_zhang2001, indexes_timestamps)
vd_zhang_tuned_per_ustar = variable_classified_per_interval_ustar(VDDP2_zhang_tuned, indexes_timestamps)
vdiff_sylv_per_ustar = variable_classified_per_interval_ustar(VDDP1_sylv - terminal_vel_avg15min2, indexes_timestamps)
vdiff_zhang_per_ustar = variable_classified_per_interval_ustar(VDDP2_zhang2001 - terminal_vel_avg15min2, indexes_timestamps)

vd_sylv_mean_per_u_star = []
vdiff_sylv_median_per_u_star = []
vd_zhang_mean_per_u_star = []
vd_zhang_tuned_mean_per_u_star = []
vdiff_zhang_median_per_u_star = []
vdiff_median_per_u_star = []

vd_sylv_median_per_u_star = []
vd_zhang_median_per_u_star = []
vd_zhang_tuned_median_per_u_star = []
vd_mean_per_u_star = []
vd_median_per_u_star = []
vd_max_per_u_star = []
vd_min_per_u_star = []
for i in range(len(vd_per_ustar)):
    vd_mean_per_u_star.append(vd_per_ustar[i].mean())
    vdiff_median_per_u_star.append(vdiff_per_ustar[i].median())
    vd_median_per_u_star.append(vd_per_ustar[i].median())
    vd_max_per_u_star.append(vd_per_ustar[i].max())
    vd_min_per_u_star.append(vd_per_ustar[i].min())
    vd_sylv_mean_per_u_star.append(vd_sylv_per_ustar[i].mean())
    vdiff_sylv_median_per_u_star.append(vdiff_sylv_per_ustar[i].median())
    vd_sylv_median_per_u_star.append(vd_sylv_per_ustar[i].median())
    vd_zhang_mean_per_u_star.append(vd_zhang_per_ustar[i].mean())
    vd_zhang_tuned_mean_per_u_star.append(vd_zhang_tuned_per_ustar[i].mean())
    vdiff_zhang_median_per_u_star.append(vdiff_zhang_per_ustar[i].median())
    vd_zhang_median_per_u_star.append(vd_zhang_per_ustar[i].median())
    vd_zhang_tuned_median_per_u_star.append(vd_zhang_tuned_per_ustar[i].median())
vd_mean_per_u_star = pd.DataFrame(vd_mean_per_u_star)
vdiff_median_per_u_star = pd.DataFrame(vdiff_median_per_u_star)
vd_median_per_u_star = pd.DataFrame(vd_median_per_u_star)
vd_max_per_u_star = pd.DataFrame(vd_max_per_u_star)
vd_min_per_u_star = pd.DataFrame(vd_min_per_u_star)
vd_sylv_mean_per_u_star = pd.DataFrame(vd_sylv_mean_per_u_star)
vdiff_sylv_median_per_u_star = pd.DataFrame(vdiff_sylv_median_per_u_star)
vd_zhang_mean_per_u_star = pd.DataFrame(vd_zhang_mean_per_u_star)
vd_zhang_tuned_mean_per_u_star = pd.DataFrame(vd_zhang_tuned_mean_per_u_star)
vdiff_zhang_median_per_u_star = pd.DataFrame(vdiff_zhang_median_per_u_star)
vd_sylv_median_per_u_star = pd.DataFrame(vd_sylv_median_per_u_star)
vd_zhang_median_per_u_star = pd.DataFrame(vd_zhang_median_per_u_star)
vd_zhang_tuned_median_per_u_star = pd.DataFrame(vd_zhang_tuned_median_per_u_star)

plt.close('all')
path_file = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/data_processing_documentation/lower.csv'
lower_un=pd.read_csv(path_file,header=None)
path_file = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/data_processing_documentation/upper.csv'
upper_un=pd.read_csv(path_file,header=None)
path_file = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/data_processing_documentation/mean1.csv'
mean1=pd.read_csv(path_file,header=None)
path_file = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/data_processing_documentation/mean2.csv'
mean2=pd.read_csv(path_file,header=None)
upper_un.loc[len(upper_un)] = [mean1.iloc[-1,0],0]
lower_un.loc[len(lower_un)] = [mean1.iloc[-1,0],0]

#Plot for creating the figure explaining the different parameters of the tune model
fig, ax = plt.subplots(1, 1)
colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown',
              'grey', 'black']
titles_subplots = ['Fernandes et al. (2019)', 'Zhang et al. (2001) ', 'Tuned formulation']
# plt.title('R='+R_collectors+', Ra*'+Ra_mult+', alpha=0.6, EIN*'+EIN_mult)
for i in range(len(vd_mean_per_u_star)):
    if i < 3:
        ax.scatter(np.sqrt(diameters.diam_min * diameters.diam_max), vd_median_per_u_star.iloc[i, :] ,
                    color=colors_lab[i], label='Data',s=82, marker='*',edgecolor='black',linewidth=0.42,zorder=10)
    ax.plot(np.sqrt(diameters_fluxes.diam_min * diameters_fluxes.diam_max),
             vd_zhang_tuned_median_per_u_star.iloc[i, :] ,
             color=colors_lab[i], label='Data',zorder=5)
labels_u_star_intervals = np.sort(u_star_la.intervals.unique())
labels_u_star_intervals = labels_u_star_intervals[0:-1]
ax.set_yscale('log')
ax.set_xscale('log')
ax.yaxis.grid(which='minor', color='gray', linestyle='dashed')
ax.xaxis.grid(which='minor', color='gray', linestyle='dashed')
ax.yaxis.grid(which='major', color='black', linestyle='dashed')
ax.xaxis.grid(which='major', color='black', linestyle='dashed')
ax.set_title('$\mathregular{d_{c}}$='+R_collectors+' m, $\mathregular{R_{a}}$· '+Ra_mult+', $\mathregular{A_{in}}$='+AIN_mult, fontsize=19)
ax.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=14)
ax.set_ylabel('$\mathregular{v_{dep} (ms⁻¹)}$', fontsize=14)
ax.set_ylim(1 * 10 ** -5, 10 ** 0)
ax.set_xlim(10 ** -2, 10 ** 2)
legend1=ax.legend(labels_u_star_intervals, title='Friction velocity (ms⁻¹)',loc=2)
ax.tick_params(labelsize=13)
#plt.title('R='+R_collectors+', Ra*'+Ra_mult+', alpha=0.6, EIN*'+EIN_mult)
ax.minorticks_on()
ax.set_axisbelow(True)
legend_elements = [Line2D([0], [0], linestyle='None', marker='*', color='black', label='This study',
                          markerfacecolor='white', markersize=12),Line2D([0], [0], linestyle='-', linewidth=1,color='black', label='Tuned model'
                    )]
ax.legend(handles=legend_elements, loc=4)
ax.add_artist(legend1)

fig.set_size_inches(7,5)
fig.savefig(path_folder + name_figdrydep_vel_tuned, bbox_inches='tight', dpi=200)


#Plot of dry dep velocity using different models
fig, axes = plt.subplots(1, 3)
colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown',
              'grey', 'black']
titles_subplots = ['Fernandes et al. (2019)', 'Zhang et al. (2001) ', 'Tuned formulation']
for j in range(3):
    axes[j].tick_params(labelsize=13)
    for i in range(len(vd_mean_per_u_star)):
        if i < 3:
            axes[j].scatter(np.sqrt(diameters.diam_min * diameters.diam_max), vd_median_per_u_star.iloc[i, :] ,
                        color=colors_lab[i], label='Data',s=82, marker='*',edgecolor='black',linewidth=0.42,zorder=10)
            # plt.errorbar(np.sqrt(diameters.diam_min * diameters.diam_max), vd_mean_per_u_star.iloc[i, :]*100, yerr=[vd_min_per_u_star.iloc[i,:]*100, vd_max_per_u_star.iloc[i,:]*100], color=colors_lab[i],fmt='o')
        axes[j].errorbar(mean1[0], mean1[1]/100, yerr=[mean1[1]/100 - lower_un[1]/100, upper_un[1]/100 - mean1[1]/100], fmt='s', color='magenta',ms=4,
                         capsize=2,zorder=7)
        axes[j].scatter(mean1.iloc[0:2, 0], mean2[1]/100, marker='s', s=18,color='magenta',zorder=7)
        # plt.plot(np.sqrt(diameters_fluxes.diam_min * diameters_fluxes.diam_max), vd_sylv_mean_per_u_star.iloc[i, :]*100,
        #         color=colors_lab[i], label='Data')
        if j==0:
            axes[j].plot(np.sqrt(diameters_fluxes.diam_min * diameters_fluxes.diam_max),
                 vd_sylv_median_per_u_star.iloc[i, :],
                 color=colors_lab[i], label='Data',zorder=5)
        elif j==1:
            axes[j].plot(np.sqrt(diameters_fluxes.diam_min * diameters_fluxes.diam_max),
                     vd_zhang_median_per_u_star.iloc[i, :],
                     color=colors_lab[i], label='Data',zorder=5)
        elif j==2:
            axes[j].plot(np.sqrt(diameters_fluxes.diam_min * diameters_fluxes.diam_max),
                     vd_zhang_tuned_median_per_u_star.iloc[i, :] ,
                     color=colors_lab[i], label='Data',zorder=5)
    labels_u_star_intervals = np.sort(u_star_la.intervals.unique())
    labels_u_star_intervals = labels_u_star_intervals[0:-1]
    # labs_int = []
    # for s, ind in enumerate(labels_u_star_intervals):
    #    labs_int.append(labels_u_star_intervals[s] + ', ' + str(
    #        VDDP1_per_ustar[s].iloc[:,0].count()) )

    axes[j].set_yscale('log')
    axes[j].set_xscale('log')
    axes[j].yaxis.grid(which='minor', color='gray', linestyle='dashed')
    axes[j].xaxis.grid(which='minor', color='gray', linestyle='dashed')
    axes[j].yaxis.grid(which='major', color='black', linestyle='dashed')
    axes[j].xaxis.grid(which='major', color='black', linestyle='dashed')
    axes[j].set_title(titles_subplots[j], fontsize=19)
    axes[j].set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=14)
    axes[j].set_ylabel('$\mathregular{v_{dep} (ms⁻¹)}$', fontsize=14)
    axes[j].set_ylim(1 * 10 ** -5, 10 ** 0)
    axes[j].set_xlim(10 ** -2, 10 ** 2)
    legend1=axes[j].legend(labels_u_star_intervals, title='Friction velocity (ms⁻¹)',loc=2)
    axes[j].tick_params(labelsize=13)
    #plt.title('R='+R_collectors+', Ra*'+Ra_mult+', alpha=0.6, EIN*'+EIN_mult)
    axes[j].minorticks_on()
    axes[j].set_axisbelow(True)
    legend_elements = [Line2D([0], [0], linestyle='None', marker='s', color='magenta',markerfacecolor='magenta', label='Bergametti et al. (2018)',
                              markersize=8),
                       Line2D([0], [0], linestyle='None', marker='*', color='black', label='This study',
                              markerfacecolor='white', markersize=12),Line2D([0], [0], linestyle='-', linewidth=1,color='black', label='Model'
                        )]
    axes[j].legend(handles=legend_elements, loc=4)
    axes[j].add_artist(legend1)

fig.set_size_inches(19,9)
fig.savefig(path_folder + 'fig_dry_dep_vel_new', bbox_inches='tight', dpi=200)


#Plot of dry dep velocity boxplot
plt.close('all')
colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown',
              'grey', 'black']
titles_subplots = ['u$_*$ ∈ [0.0-0.05]ms$^{-1}$', 'u$_*$ ∈ [0.05-0.1]ms$^{-1}$', 'u$_*$ ∈ [0.10-0.15]ms$^{-1}$']
fig, axes = plt.subplots(1, 3)
plt.tick_params(labelsize=13)
for i in range(len(vd_per_ustar)):
    axes[j].tick_params(labelsize=13)
    if i < 3:
        w = 0.1
        # props = dict(boxes="DarkGreen", whiskers="DarkOrange", medians="DarkBlue", caps="Gray")
        width = lambda p, w: 10 ** (np.log10(p) + w / 2.) - 10 ** (np.log10(p) - w / 2.)
        boxprops = dict(linestyle='-', linewidth=1, color=colors_lab[i])
        bp = (vd_per_ustar[i]).boxplot(showmeans=True, showfliers=False, positions=diameters.diam_mean,
                                             widths=width(diameters.diam_mean, w),
                                             return_type='dict', boxprops=boxprops, patch_artist=True,
                                             medianprops={'linestyle': '-', 'linewidth': 2},
                                             meanprops=dict(marker="o", markerfacecolor="darkgoldenrod",markeredgecolor="darkgoldenrod", markersize=4),
                                             ax=axes[i])
        axes[i].errorbar(mean1[0],mean1[1]/100, yerr=[mean1[1]/100-lower_un[1]/100,upper_un[1]/100-mean1[1]/100], fmt='s',color='magenta',capsize=2,zorder=2)
        axes[i].scatter(mean1.iloc[0:2,0],mean2[1]/100,marker='s',color='magenta',zorder=2,label='Bergametti et al. (2018)')
        axes[i].plot(np.sqrt(diameters_fluxes.diam_min * diameters_fluxes.diam_max),
                     vd_zhang_tuned_median_per_u_star.iloc[i, :],
                     color='pink', linewidth=6,zorder=9)
        axes[i].plot(np.sqrt(diameters_fluxes.diam_min * diameters_fluxes.diam_max),
                     vd_zhang_tuned_median_per_u_star.iloc[i, :] ,
                     color=colors_lab[i], label='Tuned formulation',linewidth=4,linestyle='dashdot', zorder=9,path_effects=[pe.Stroke(linewidth=6, foreground='pink'), pe.Normal()])
        axes[i].plot(np.sqrt(diameters_fluxes.diam_min * diameters_fluxes.diam_max),
                     vd_zhang_median_per_u_star.iloc[i, :] ,
                     color=colors_lab[i], label='Zhang et al. (2001)',linewidth=4, zorder=7,path_effects=[pe.Stroke(linewidth=6, foreground='pink'), pe.Normal()])
        axes[i].plot(np.sqrt(diameters_fluxes.diam_min * diameters_fluxes.diam_max),
                     vd_sylv_median_per_u_star.iloc[i, :] ,
                     color=colors_lab[i], label='Fernandes et al. (2019)',linewidth=5,linestyle='dotted',zorder=4, path_effects=[pe.Stroke(linewidth=6, foreground='pink'), pe.Normal()])
        axes[i].tick_params(axis='both', which='major', labelsize=13)
        #axes[i].scatter(mean1[0],mean2[1],marker='s',markersize=4)
        axes[i].legend(handlelength=7,loc=2)
        for item in bp['boxes']:
            item.set_facecolor(colors_lab[i])
            item.set_edgecolor('black')
        for item in bp['medians']:
            item.set_color('darkgoldenrod')
        axes[i].set_yscale('log')
        axes[i].set_ylabel('$\mathregular{v_{dep} (ms⁻¹)}$', fontsize=14)
        axes[i].set_xscale('log')
        axes[i].set_xlim(10 ** -2, 10 ** 2)
        axes[i].set_ylim(1 * 10 ** -5, 10 ** 0)
        axes[i].yaxis.grid(which='minor', color='gray', linestyle='dashed')
        axes[i].xaxis.grid(which='minor', color='gray', linestyle='dashed')
        axes[i].yaxis.grid(which='major', color='black', linestyle='dashed')
        axes[i].xaxis.grid(which='major', color='black', linestyle='dashed')

        # axes[i].yaxis.set_minor_locator(AutoMinorLocator())
        # ax1.title.set_text(titles_subplots[i])
        axes[i].set_title(titles_subplots[i], fontsize=19)
        axes[i].set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=14)
fig.set_size_inches(19,9)
fig.savefig(path_folder + 'fig_dry_dep_vel_boxplot', bbox_inches='tight', dpi=200)


F_diffusive_nb_test = copy.deepcopy(F_diffusive_nb)
F_diffusive_mass_test = copy.deepcopy(F_diffusive_mass)
u_star_law_test = copy.deepcopy(u_star_law)
z0_law_test = copy.deepcopy(z0_law)
F_diffusive_nb_test.loc[
    F_diffusive_mass_test[(F_diffusive_mass_test.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
F_diffusive_mass_test.loc[
    F_diffusive_nb_test[(F_diffusive_nb_test.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
# we filter the rest of the negative values
F_diffusive_nb_test.loc[
    F_diffusive_nb_test[(F_diffusive_nb_test.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
F_diffusive_mass_test.loc[
    F_diffusive_mass_test[(F_diffusive_mass_test.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
u_star_law_test.iloc[F_diffusive_nb_test.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
z0_law_test.iloc[F_diffusive_nb_test.Cn.isna().to_numpy().nonzero()[0], :] = np.nan

surf_deposition_flux_mass_upper_inst_F.iloc[F_diffusive_nb_test.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
surf_deposition_flux_nb_upper_inst_F.iloc[F_diffusive_nb_test.Cn.isna().to_numpy().nonzero()[0], :] = np.nan

# We remove two individual timestamps where the surface dust concentration have some negative values in some bins
# surf_deposition_flux_nb_upper_inst_F.loc['2019-09-19 19:30:00']=np.nan
# surf_deposition_flux_mass_upper_inst_F.loc['2019-09-19 19:30:00']=np.nan

# surf_deposition_flux_nb_upper_inst_F.loc['2019-09-29 02:00:00']=np.nan
# surf_deposition_flux_mass_upper_inst_F.loc['2019-09-29 02:00:00']=np.nan
surf_deposition_flux_nb_upper_inst_F_aggregate = aggregation_intervals_one_var(surf_deposition_flux_nb_upper_inst_F,
                                                                               diameters_fluxes, nb_group_int,
                                                                               last_col=True)
surf_deposition_flux_mass_upper_inst_F_aggregate = aggregation_intervals_one_var(surf_deposition_flux_mass_upper_inst_F,
                                                                                 diameters_fluxes, nb_group_int,
                                                                                 last_col=True)
surf_deposition_flux_nb_upper_inst_F_aggregate['Cn'] = surf_deposition_flux_nb_upper_inst_F_aggregate.iloc[:, 0:(
                                                                                                                surf_deposition_flux_nb_upper_inst_F_aggregate.shape[
                                                                                                                    1]) - 1].sum(
    axis=1, min_count=1)
surf_deposition_flux_mass_upper_inst_F_aggregate['Cn_mass'] = surf_deposition_flux_mass_upper_inst_F_aggregate.iloc[:,
                                                              0:(surf_deposition_flux_mass_upper_inst_F_aggregate.shape[
                                                                  1]) - 1].sum(axis=1, min_count=1)

plt.rc('ytick', labelsize=20)
plt.rc('xtick', labelsize=20)


def plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm(title, lab_var_top, lab_var_bottom,
                                                                        psd_dataframe_lower_wd_u_star_avg_dlog,
                                                                        psd_dataframe_lower_wd_u_star_avg_dlog_4,
                                                                        psd_dataframe_lower_wd_u_star_avg_dlog_6,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlog,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlog_4,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlog_6,
                                                                        psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
                                                                        psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4,
                                                                        psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6,
                                                                        nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd,
                                                                        nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4,
                                                                        nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_6,
                                                                        lower_limit_PSD_bin, upper_limit_PSD_bin,
                                                                        diameters, u_star_law, type_mean_diam,
                                                                        type_events, path_folder, name):
    # title can be 'Upper fidas', 'Lower fidas' or 'Diffusive flux'
    # type_mean_diam=='mean' or type_mean_diam=='log_mean'
    # If we choose mean this means we use the intermediate value between the two ends of each size interval
    # if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    mean_log_diam = np.sqrt(diameters.diam_min * diameters.diam_max)
    # mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
    #            np.log(diameters.diam_max) - np.log(diameters.diam_min))
    # lab='dN/dlogd (# m⁻³)' or 'Norm. dN/dlogd' or 'dM/dlogd (μgm⁻³)' or 'Norm. dM/dlogd'
    # type_events can be 'haboobs' or 'regular' or 'all'
    psd_dataframe_lower_wd_u_star_avg_dlogd = copy.deepcopy(psd_dataframe_lower_wd_u_star_avg_dlog)
    se_psd_dataframe_lower_wd_u_star_avg_dlogd = copy.deepcopy(se_psd_dataframe_lower_wd_u_star_avg_dlog)

    psd_dataframe_lower_wd_u_star_avg_dlogd_4 = copy.deepcopy(psd_dataframe_lower_wd_u_star_avg_dlog_4)
    se_psd_dataframe_lower_wd_u_star_avg_dlogd_4 = copy.deepcopy(se_psd_dataframe_lower_wd_u_star_avg_dlog_4)

    psd_dataframe_lower_wd_u_star_avg_dlogd_6 = copy.deepcopy(psd_dataframe_lower_wd_u_star_avg_dlog_6)
    se_psd_dataframe_lower_wd_u_star_avg_dlogd_6 = copy.deepcopy(se_psd_dataframe_lower_wd_u_star_avg_dlog_6)

    if lower_limit_PSD_bin == 10:
        t = 3
    elif (lower_limit_PSD_bin == 5):
        t = 2
    elif (lower_limit_PSD_bin == 3) or (lower_limit_PSD_bin == 2):
        t = 1

    # if lab_var_top == 'dN/dlogd (# m⁻²s⁻¹)' or lab_var_top == 'dM/dlogd (μgm⁻²s⁻¹)':
    for s in range(len(psd_dataframe_lower_wd_u_star_avg_dlogd)):
        psd_dataframe_lower_wd_u_star_avg_dlogd[s].iloc[:, 0:t] = np.nan
        se_psd_dataframe_lower_wd_u_star_avg_dlogd[s].iloc[:, 0:t] = np.nan

        psd_dataframe_lower_wd_u_star_avg_dlogd_4[s].iloc[:, 0:t] = np.nan
        se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[s].iloc[:, 0:t] = np.nan

        psd_dataframe_lower_wd_u_star_avg_dlogd_6[s].iloc[:, 0:t] = np.nan
        se_psd_dataframe_lower_wd_u_star_avg_dlogd_6[s].iloc[:, 0:t] = np.nan

    if title == 'FidasL concentrations' or title == 'FidasU concentrations':
        labels_u_star_intervals = np.sort(u_star_law.intervals.unique())
        labels_u_star_intervals = labels_u_star_intervals[0:-1]
    else:
        # For Diffusive flux we only plot from friction vel >0.2m/s
        labels_u_star_intervals = ['(0.15, 0.2]', '(0.2, 0.25]', '(0.25, 0.3]', '(0.3, 0.35]', '(0.35, 0.43]']

    if lab_var_top == 'dN/dln$\mathregular{D_i}$ (# m⁻³)':
        # y_top0 = 0.46
        y_top0 = 0.464
        y_bottom0 = 0.31
        # y_bottom0 = 0.33
        x_left0 = 0.295
        x_right0 = 0.474
        x_left1 = 0.718
        x_right1 = 0.897
        colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
                      'black']
        # marks=["-v","-D","-8","-s","-p","-^","-*","-d","-h","->"]
        ymin_top = 10 ** 3
        ymax_top = 6 * 10 ** 8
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
            x_left0 = 0.295
            x_right0 = 0.474
            x_left1 = 0.718
            x_right1 = 0.897
            ymax_top = 6 * 10 ** 7
        ymin_top = 10 ** 3
        colors_lab = ['lightseagreen', 'gold', 'darkorange', 'red', 'brown']
        # ,'darkslategrey','black'
        # marks = ["-s","-p", "-^", "-*", "-d","-h", "->"]

    elif lab_var_top == 'dM/dln$\mathregular{D_i}$ (μgm⁻³)':
        y_top0 = 0.464
        y_bottom0 = 0.26
        x_left0 = 0.16
        x_right0 = 0.35
        x_left1 = 0.584
        x_right1 = 0.774
        ymin_top = 2 * 10 ** (-2)
        ymax_top = 5 * 10 ** (4)
        colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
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

        colors_lab = ['lightseagreen', 'gold', 'darkorange', 'red', 'brown']
        # ,'darkslategrey','black'
        # marks = ["-s","-p", "-^", "-*", "-d","-h", "->"]
    if lab_var_bottom == 'Norm. dN/dln$\mathregular{D_i}$' and (
            title == 'FidasU concentrations' or title == 'FidasL concentrations'):
        ymin_bottom = 8 * 10 ** (-4)
        ymax_bottom = 0.87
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
        ymin_bottom = 5 * 10 ** (-4)
        ymax_bottom = 0.90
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
            if title == 'Diffusive flux' or title == 'Dry deposition flux':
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

            if title == 'FidasU concentrations' or title == 'FidasL concentrations':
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

                # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] - se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] + se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], alpha=0.3, facecolor=colors_lab[j])
        labs_int = []
        for s, ind in enumerate(labels_u_star_intervals):
            if title == 'Diffusive flux' or title == 'Dry deposition flux':
                labs_int.append(labels_u_star_intervals[s] + ',' + str(
                    nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[s + 3, 0]))
            else:
                labs_int.append(labels_u_star_intervals[s] + ',' + str(
                    nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[s, 0]))
        labs_int_reg = labs_int

        #####haboob 4 sept
        # colos=['dodgerblue','blue','darkblue']
        colos = ['silver', 'grey', 'black']
        if (
                title == 'FidasU concentrations' or title == 'FidasL concentrations') and lab_var_top == 'dN/dln$\mathregular{D_i}$ (# m⁻³)':
            marksi = 4
        else:
            marksi = 10
        for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].shape[0]):
            ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :], '-s',
                     markersize=marksi, color=colos[j], label='data')
            if (title == 'Diffusive flux' and (
                    type_events == 'haboobs' or type_events == 'all')) or title == 'Dry deposition flux' or title == 'FidasU concentrations' or title == 'FidasL concentrations':
                ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :] +
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :], alpha=0.3,
                                 facecolor=colos[j])
                ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :],
                                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :]) > 0), alpha=0.3,
                                 facecolor=colos[j])
                # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :] -
                #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :],
                #                 psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :] +
                #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :], alpha=0.3,
                #                 facecolor=colos[j])
        # haboob 6th sept
        # colos=['grey','darkgrey','black']
        colos = ['silver', 'grey', 'black']
        for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].shape[0]):
            ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :], '-^',
                     markersize=marksi, color=colos[j], label='data')
            if (title == 'Diffusive flux' and (
                    type_events == 'haboobs' or type_events == 'all')) or title == 'Dry deposition flux' or title == 'FidasU concentrations' or title == 'FidasL concentrations':
                ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :] +
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :], alpha=0.3,
                                 facecolor=colos[j])
                ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :],
                                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :]) > 0), alpha=0.3,
                                 facecolor=colos[j])
                # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :] -
                #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :],
                #                 psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :] +
                #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :], alpha=0.3,
                #                 facecolor=colos[j])

        labs_int = []
        labs_hab = ['(0.20, 0.27]', '(0.27, 0.31]', '(0.31, 0.34]']
        for s, ind in enumerate(labs_hab):
            if i == 1:
                continue
            else:
                labs_int.append(labs_hab[s] + ',' + str(
                    nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[s, 0]) + str(', 04/09'))
        if i == 1:
            labs_hab = ['(0.31, 0.35]', '(0.35, 0.42]', '0.60']
        else:
            labs_hab = ['(0.31, 0.35]', '(0.35, 0.42]', '0.49']
        for s, ind in enumerate(labs_hab):
            labs_int.append(labs_hab[s] + ',' + str(
                nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[s, 0]) + str(', 06/09'))

        handles, labels = ax1.get_legend_handles_labels()
        print(handles)
        if i == 1:
            handles = handles[-3:]
        else:
            handles = handles[-6:]
        if lab_var_top == 'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)' or lab_var_top == 'dN/dln$\mathregular{D_i}$ (# m⁻³)' or lab_var_top == 'd|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)':
            if title == 'Dry deposition flux':
                loc_legend1 = 2
                loc_legend2 = 6
                box1 = (0.005, 0.845)
                box2 = (0.005, 0.915)
            else:
                loc_legend1 = 6
                loc_legend2 = 3
                box1 = (0.05, 0.3)
                box2 = (0.02, 0.02)
        else:
            if title == 'Dry deposition flux':
                loc_legend1 = 4
                loc_legend2 = 2
                box1 = (0.999, 0.01)
                box2 = (0.005, 0.999)
            else:
                loc_legend1 = 7
                loc_legend2 = 4
                box1 = (0.99, 0.27)
                box2 = (0.99, 0.01)
        legend1 = ax1.legend(labs_int_reg,
                             title='                 Regular events \n Friction velocity (ms⁻¹), nb samples',
                             title_fontsize=17, framealpha=1, frameon=True, fontsize=16, markerscale=1,
                             handletextpad=0.05, columnspacing=0.3, loc=loc_legend1, bbox_to_anchor=box1, ncol=2)
        legend2 = ax1.legend(handles, labs_int,
                             title='                       Haboobs \n Friction velocity (ms⁻¹), nb samples, date',
                             title_fontsize=17, framealpha=1, frameon=True, fontsize=16, markerscale=1,
                             handletextpad=0.05, columnspacing=0.3, loc=loc_legend2, bbox_to_anchor=box2, ncol=2)
        ax1.add_artist(legend1)

        # ax1.axvline(x=mean_log_diam[t], color='darkred',linestyle='dashed',linewidth=4, zorder=0)
        ax1.axvline(x=mean_log_diam[lower_limit_PSD_bin], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
        ax1.set_ylabel(lab_var_top, fontsize=22)
        ax1.set_ylim(ymin_top, ymax_top)
        ax1.set_xlim(0.18, 19.2)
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
            if title == 'Diffusive flux' or title == 'Dry deposition flux':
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

            if title == 'FidasU concentrations' or title == 'FidasL concentrations':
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
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :], where=((
                                                                                                                           psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[
                                                                                                                               i - 2].iloc[
                                                                                                                           j,
                                                                                                                           :] -
                                                                                                                           se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[
                                                                                                                               i - 2].iloc[
                                                                                                                           j,
                                                                                                                           :]) > 0),
                                 alpha=0.3, facecolor=colors_lab[j])

                # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :] - se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :], psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :] + se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :], alpha=0.3, facecolor=colors_lab[j])

        #####haboob 4 sept
        # colos=['dodgerblue','blue','darkblue']
        # colos = ['black', 'black', 'black']
        colos = ['silver', 'grey', 'black']
        for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i - 2].shape[0]):
            ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i - 2].iloc[j, :], '-s',
                     markersize=marksi, color=colos[j])
            if (title == 'Diffusive flux' and (
                    type_events == 'haboobs' or type_events == 'all')) or title == 'Dry deposition flux' or title == 'FidasU concentrations' or title == 'FidasL concentrations':
                ax1.fill_between(diameters.diam_mean,
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i - 2].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i - 2].iloc[j, :] +
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i - 2].iloc[j, :], alpha=0.3,
                                 facecolor=colos[j])
                ax1.fill_between(diameters.diam_mean,
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i - 2].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i - 2].iloc[j, :] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i - 2].iloc[j, :],
                                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i - 2].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i - 2].iloc[j, :]) > 0),
                                 alpha=0.3,
                                 facecolor=colos[j])
                # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i-2].iloc[j, :] -
                #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i-2].iloc[j, :],
                #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i-2].iloc[j, :] +
                #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i-2].iloc[j, :], alpha=0.3,
                #                 facecolor=colos[j])
        # haboob 6th sept
        colos = ['silver', 'grey', 'black']
        # colos = ['black', 'black', 'black']
        for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i - 2].shape[0]):
            ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i - 2].iloc[j, :], '-^',
                     markersize=marksi, color=colos[j])
            if (title == 'Diffusive flux' and (
                    type_events == 'haboobs' or type_events == 'all')) or title == 'Dry deposition flux' or title == 'FidasU concentrations' or title == 'FidasL concentrations':
                ax1.fill_between(diameters.diam_mean,
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i - 2].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i - 2].iloc[j, :] +
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i - 2].iloc[j, :], alpha=0.3,
                                 facecolor=colos[j])
                ax1.fill_between(diameters.diam_mean,
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i - 2].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i - 2].iloc[j, :] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i - 2].iloc[j, :],
                                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i - 2].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i - 2].iloc[j, :]) > 0),
                                 alpha=0.3,
                                 facecolor=colos[j])
                # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i-2].iloc[j, :] -
                #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i-2].iloc[j, :],
                #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i-2].iloc[j, :] +
                #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i-2].iloc[j, :], alpha=0.3,
                #                 facecolor=colos[j])

        ax1.set_ylabel(lab_var_bottom, fontsize=22)
        ax1.set_ylim(ymin_bottom, ymax_bottom)
        ax1.set_xlim(0.18, 19.2)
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
            if title == 'Diffusive flux' or title == 'Dry deposition flux':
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
            if title == 'FidasU concentrations' or title == 'FidasL concentrations':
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
                # ax1.fill_between(diameters.diam_mean,
                #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] +
                #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                #                 alpha=0.3, facecolor=colors_lab[j])
        #####haboob 4 sept
        # colos=['dodgerblue','blue','darkblue']
        colos = ['silver', 'grey', 'black']
        for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].shape[0]):
            ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :], '-s',
                     markersize=marksi, color=colos[j])
            if (title == 'Diffusive flux' and (
                    type_events == 'haboobs' or type_events == 'all')) or title == 'Dry deposition flux' or title == 'FidasU concentrations' or title == 'FidasL concentrations':
                ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :] +
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :], alpha=0.3,
                                 facecolor=colos[j])
                ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :],
                                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :]) > 0),
                                 alpha=0.3,
                                 facecolor=colos[j])
                # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :] -
                #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :],
                #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :] +
                #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :], alpha=0.3,
                #                 facecolor=colos[j])
        # haboob 6th sept
        # colos=['grey','darkgrey','black']
        colos = ['silver', 'grey', 'black']
        for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].shape[0]):
            ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :], '-^',
                     markersize=marksi, color=colos[j])
            if (title == 'Diffusive flux' and (
                    type_events == 'haboobs' or type_events == 'all')) or title == 'Dry deposition flux' or title == 'FidasU concentrations' or title == 'FidasL concentrations':
                ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :] +
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :], alpha=0.3,
                                 facecolor=colos[j])
                ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :],
                                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :]) > 0),
                                 alpha=0.3,
                                 facecolor=colos[j])
                # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :] -
                #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :],
                #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :] +
                #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :], alpha=0.3,
                #                 facecolor=colos[j])

        # ax1.set_ylabel(lab_var_bottom, fontsize=20)
        ax1.set_ylim(ymin_bottom, ymax_bottom)
        ax1.set_xlim(0.18, 19.2)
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
    #correction_heavy_1m.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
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

#For test 28/02/2023 to calculate Fdiff+vdrydep*cint-vset*cint
u_star_la_diff_flux,u_star_law_haboob4sept_diff_flux,u_star_law_haboob6sept_diff_flux,correction_heavy_1m_after,nb_samples_unc, total_error_nb, total_error_nb_norm, total_error_mass, total_error_mass_norm, total_error_nb_4, total_error_nb_norm_4, total_error_mass_4, total_error_mass_norm_4, total_error_nb_6, total_error_nb_norm_6, total_error_mass_6, total_error_mass_norm_6, F_diffusive_nb_wd_u_star, F_diffusive_nb_wd_u_star_4, F_diffusive_nb_wd_u_star_6, F_diffusive_mass_wd_u_star, F_diffusive_mass_wd_u_star_4, F_diffusive_mass_wd_u_star_6, F_diffusive_nb_wd_u_star_avg_dlogd, F_diffusive_nb_wd_u_star_avg_dlogd_4, F_diffusive_nb_wd_u_star_avg_dlogd_6, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6, se_F_diffusive_nb_wd_u_star_avg_dlogd, se_F_diffusive_nb_wd_u_star_avg_dlogd_4, se_F_diffusive_nb_wd_u_star_avg_dlogd_6, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_4, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_6, F_diffusive_mass_wd_u_star_avg_dlogd, F_diffusive_mass_wd_u_star_avg_dlogd_4, F_diffusive_mass_wd_u_star_avg_dlogd_6, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6, se_F_diffusive_mass_wd_u_star_avg_dlogd, se_F_diffusive_mass_wd_u_star_avg_dlogd_4, se_F_diffusive_mass_wd_u_star_avg_dlogd_6, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_4, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_6,flux_random_uncert_nb_wd_u_star_avg_dlogd, flux_random_uncert_mass_wd_u_star_avg_dlogd,flux_random_uncert_nb_wd_u_star_avg_dlogd_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_norm,flux_random_uncert_nb_wd_u_star_avg_dlogd_4, flux_random_uncert_mass_wd_u_star_avg_dlogd_4, flux_random_uncert_nb_wd_u_star_avg_dlogd_4_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_4_norm,flux_random_uncert_nb_wd_u_star_avg_dlogd_6, flux_random_uncert_mass_wd_u_star_avg_dlogd_6, flux_random_uncert_nb_wd_u_star_avg_dlogd_6_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_6_norm=mean_diff_flux(
    correction_heavy_1m,correction_fidasU,dlogd,lower_limit_PSD_bin,flux_uncert_nb,flux_uncert_mass,surf_deposition_flux_nb_upper_inst_F_aggregate,surf_deposition_flux_mass_upper_inst_F_aggregate,limits_sectors,u_star_law, type_val='',norm_as_fidas=True)

plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Diffusive flux',
                                                                    'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)',
                                                                    'Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$',
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd,
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_4,
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_6,
                                                                    se_F_diffusive_nb_wd_u_star_avg_dlogd,
                                                                    se_F_diffusive_nb_wd_u_star_avg_dlogd_4,
                                                                    se_F_diffusive_nb_wd_u_star_avg_dlogd_6,
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim,
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4,
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6,
                                                                    se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim,
                                                                    se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4,
                                                                    se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6,
                                                                    nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd,
                                                                    nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_4,
                                                                    nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_6,
                                                                    lower_limit_PSD_bin, upper_limit_PSD_bin, diameters,
                                                                    u_star_law, 'log_mean', 'all',
                                                                    path_folder,
                                                                    name_fig08)

plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Diffusive flux',
                                                                    'd$\mathregular{F_m}$/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)',
                                                                    'Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$',
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd,
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd_4,
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd_6,
                                                                    se_F_diffusive_mass_wd_u_star_avg_dlogd,
                                                                    se_F_diffusive_mass_wd_u_star_avg_dlogd_4,
                                                                    se_F_diffusive_mass_wd_u_star_avg_dlogd_6,
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim,
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4,
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6,
                                                                    se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim,
                                                                    se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4,
                                                                    se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6,
                                                                    nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd,
                                                                    nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_4,
                                                                    nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_6,
                                                                    lower_limit_PSD_bin, upper_limit_PSD_bin, diameters,
                                                                    u_star_law, 'log_mean', 'all',
                                                                    path_folder,
                                                                    name_fig09)

