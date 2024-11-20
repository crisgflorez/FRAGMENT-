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
from Dust_flux_calculations_final_v3 import calculations_dust_fluxes,correction_heavy_particles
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
#fig01: Map of the region, setup
#fig02: Time series meteo+dust concent. fidas. Original bin resolution.
fig02=False
#fig03: Time series dynamical parameters+fluxes+F/Q. F in integrated resolution of bins.
fig03=False
#fig05: u* vs z0 taking into account wind direction
fig05=True
#fig04: F vs u*, Q vs u*, F/Q vs u*, F/Q vs Q taking into account wind direction. Integrated resolution of bins
fig04=False #Also include the appendix figs for wind sectors 45-90 and 225-270º.
#fig06 and fig07: PSD of lower fidas
fig06=False #in number. Original resolution of bins. #Also include the appendix figs for upper fidas
fig07=False#in mass. Integrated resolution of bins. #Also include the appendix figs for upper fidas
#fig08 and fig09: PSD of diff flux
fig0809=False#number and mass.  Integrated resolution of bins
fig_Fdiff_nb_mass_fraction=False #Fdiff nb and mass fraction (fig asked by Kok)
fig_u_star_eddy_law=False
fig_correction_heavy=False
fig_advection_term=False
if fig_advection_term==True:
    fig0809 = True
if fig_correction_heavy==True:
    fig0809 = True
if fig_Fdiff_nb_mass_fraction==True:
    fig0809 = True

#fig10: Ratio dry deposition/diffusive flux
fig_ratio_dry_dep_diff=False
#fig 11: Comparison PSD fluxes, fidas and Kok
fig11=False #comparison with kok.Integrated resolution of bins.
fig12=False #comparison with Meng. Integrated resolution of bins.
fig1314=True #Emission flux nb and mass. Integrated resolution of bins.

fig_Femitted_nb_mass_fraction=False #Femitted nb and mass fraction (fig asked by Kok)
if fig_Femitted_nb_mass_fraction==True:
    fig1314 = True

#figures to answer reviewers
R_collectors=str(0.0009)
Ra_mult=str(0.02)
AIN_mult=str(15)
fig15=False #Figure for supplement to show the tuning of the model
name_figdrydep_vel_tuned='R0_0009_Ra_0_02_alpha_0_6_AIN15.png'
fig16=False # Figure for main paper to show the dry deposition velocity through sylvain, zhang 2001 and tuned model
fig17=False # Figure for supplement with boxplot of dry deposition velocity measurements

#Appendix figs
figdry_dep=False #deposition flux in number and mass.Integrated resolution of bins
fig_soil_PSD=False #soil PSDs
fig01appendix=False  #Time series of lower fidas concentrations in relative terms. Original bin resolution.
dry_dep_vel=False #dry deposition velocity
fig_windrose=False #Windrose whole campaign in terms of u*
fig_threshold_u_star=False #Saltation flux versus wind shear stress to calculate threshold friction velocity

corrected_val=False #We use or not the intercomparison period of fidas to correct the data.
#In the paper I use the original psd data from lower and upper fidas in original resolution
#when calculating the flux I apply the correction to the FidasU according to the intercomparison period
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


def paper1_whole_code(local,nb_group_int,lower_limit_PSD_bin, upper_limit_PSD_bin,corrected_val,limit_int,aggreg_int, fig02,fig03,fig04,fig05,fig06,fig07,fig0809,fig10,fig01appendix,fig02appendix):
    #if local==True I work at home, if local==False, paths from BSC
    ############## NETCDF FILES DATALOGGER 1 ################################
    if local==True:
        path_folder = '/home/cgonzal6/Documents/graphs_paper1/'
        common_path = '/home/cgonzal6/Documents'
    else:
        path_folder = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/Figures_paper1/final_figs_20221011/revised_figs/'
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

    ##### FRICTION VELOCITY FROM LAW OF THE WALL METHOD#######
    #File used for the first version of the paper sent to the journal
    path_u = common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/u_star_law.nc'
    #File using old stability functions
    #path_u = common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/u_star_law_old_stab_funct.nc'
    u_star_law = open_friction_vel_netcdf(path_u)
    u_star_law = u_star_law.replace(-9999, np.nan)

    ##### FRICTION VELOCITY FROM EDDY COVARIANCE METHOD#######
    path_u = common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/u_star_ec.nc'
    u_star_ec = open_friction_vel_netcdf(path_u)
    u_star_ec = u_star_ec.replace(-9999, np.nan)

    ##### ROUGHNESS LENGTH #######
    #File used for the first version of the paper sent to the journal
    path_z0 = common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/z0_law.nc'
    #File using updated stability functions
    #path_z0 = common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/z0_law_old_stab_funct.nc'
    z0_law = (open_friction_vel_netcdf(path_z0))
    z0_law = z0_law.replace(-9999, np.nan)
    ##### HEAT FLUX #######
    #File used for the first version of the paper sent to the journal
    path_hfx = common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/hfx_law.nc'
    #File using updated stability functions
    #path_hfx = common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/hfx_law_old_stab_funct.nc'
    hfx_law = (open_friction_vel_netcdf(path_hfx))
    hfx_law =hfx_law.replace(-9999, np.nan)
    #### Z/l=ZETA ####
    #File used for the first version of the paper sent to the journal
    path_zeta_law = common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/zeta_law.nc'
    #File using updated stability functions
    #path_zeta_law = common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/zeta_law_old_stab_funct.nc'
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
            #new update on 5may2023 using the information from the paper of Agnesh
            #diam_file = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/data_processing_documentation/spheroids_fix_arARdistHWR0.61_refr1.49_0.0015_jeronimo.txt'
            #new_diam_file = pd.read_csv(diam_file, sep=',', header=None)
            #file used in the first version of the paper sent to the journal
            diam_file = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/data_processing_documentation/diameter_spheroids_fix_arAR146HWR045ref149_00015_jeronimo.txt'
            new_diam_file = pd.read_csv(diam_file, sep='\t', header=None)

            #other tests
            #diam_file = '/home/cgonzal6/Documents/FRAGMENT_MOROCCO/diameter_spheroids_fix_arAR146HWR045ref149_00015_jeronimo.txt'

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
            plt.ylim(0,25)
            plt.xlim(0,25)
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

    #Copy of the original diameters
    diameters_ori=copy.deepcopy(diameters)

    # We load diffusive fluxes
    #upper_limit_bin=73 if we want to group later by 3 or 4 contiguous bins or without grouping
    #when we group by 4 last bin contains 3 original bins instead of 4 due to the total amount of bins
    #upper_llimit_bin=72 if we want to group later by 2 contiguous bins
    correction_heavy_1m,cte_uncert,Z0S1,VDDP2_zhang2001,VDDP2_zhang_tuned, F_diffusive_nb, F_diffusive_mass, F_diffusive_nb_without_heavy_correction, F_diffusive_mass_without_heavy_correction, deposition_flux_nb, deposition_flux_mass, a_upper_inst_F, b_upper_inst_F, c_upper_inst_F, C_r_nb_upper_inst_F, C_r_upper_inst_F, F_c_nb, F_c_mass, emitted_flux_nb, emitted_flux_mass, dust_flux_nb_inst_F, dust_flux_mass_inst_F, diameters_fluxes = calculations_dust_fluxes(
        "",correction_fidasU,local,diameters,psd_dataframe_upper,psd_dataframe_lower,method=1, z0_type='instant', model='kind', lower_limit_PSD_bin=10, upper_limit_PSD_bin=73, limit_int=True,heavy_corr=False,
        aggreg_int=False, corrected_val=False, friction_vel='law', only_pos_val=False,new_test=False)

    #This just to be able to extract VDDP1
    dif_percent_conc_nb_pos,dif_percent_conc_nb_neg,correction_heavy,cte_uncert,Z0S12, psd_intermediate_nb2, psd_intermediate_mass2, terminal_vel_avg15min2, VDDP1_sylv, F_diffusive_nb2, F_diffusive_mass2, F_diffusive_nb_without_heavy_correction2, F_diffusive_mass_without_heavy_correction2, deposition_flux_nb2, deposition_flux_mass2, F_c_nb2, F_c_mass2, deposition_flux_nb_dry_dep, deposition_flux_mass_dry_dep, dust_flux_nb_dd2, dust_flux_mass_dd2, diameters2 = calculations_dust_fluxes(
        "",correction_fidasU,local,diameters,psd_dataframe_upper,psd_dataframe_lower,method=2, z0_type='', model='', lower_limit_PSD_bin=10, upper_limit_PSD_bin=73,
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
    u_star_ec = u_star_ec.loc[interval_of_study_start:interval_of_study_end]
    z0_law = z0_law.loc[interval_of_study_start:interval_of_study_end]
    hfx_law = hfx_law.loc[interval_of_study_start:interval_of_study_end]
    zeta_law = zeta_law.loc[interval_of_study_start:interval_of_study_end]
    Q_avg15min = Q_avg15min.loc[interval_of_study_start:interval_of_study_end]
    dmean_15min = dmean_15min.loc[interval_of_study_start:interval_of_study_end]
    #We have less values of Q because data finish on 29sept at 23:45h so we add nans until 1oct 8h
    Q_avg15min = Q_avg15min.reindex(
        pd.date_range(start=u_star_law.index[0], end=u_star_law.index[-1],
                      freq='900s'))  # Filling the gaps with NaN
    dmean_15min = dmean_15min.reindex(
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

    #This is to extract the timestamps that we use for diffusive flux figures (i.e. a positive net flux and all bins positive above the anthrropogenic mode)
    F_diffusive_nb_test = copy.deepcopy(F_diffusive_nb)
    F_diffusive_mass_test = copy.deepcopy(F_diffusive_mass)
    u_star_law_test = copy.deepcopy(u_star_law)
    F_diffusive_nb_test.loc[
        F_diffusive_mass_test[
            (F_diffusive_mass_test.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass_test.loc[
        F_diffusive_nb_test[
            (F_diffusive_nb_test.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
    # we filter the rest of the negative values
    F_diffusive_nb_test.loc[
        F_diffusive_nb_test[
            (F_diffusive_nb_test.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass_test.loc[
        F_diffusive_mass_test[
            (F_diffusive_mass_test.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
    u_star_law_test.iloc[F_diffusive_nb_test.Cn.isna().to_numpy().nonzero()[0], :] = np.nan

    if fig0809==True or fig_ratio_dry_dep_diff==True:
        if correction_fidasU==True:
            #We first correct the systematic deviation of the upper fidas and only propagate the random uncertainty
            #this is for calculating the parameter of correction during the intercomparison period
            lambdas_nb, lambdas_mass, std_random_dev_nb, std_random_dev_mass,a_nb,b_nb,a_mass,b_mass= lamda_and_random_dev_calc(local,limit_lambda=False,aggreg_int=True)

            psd_dataframe_upper_corrected=psd_dataframe_upper.iloc[:,:-1]*lambdas_nb
            psd_dataframe_upper_mass_corrected=psd_dataframe_upper_mass.iloc[:,:-1]*lambdas_mass

            if sigma_by_mass==True: #final version
                #one_sigma_upper_corrected=a_nb*psd_dataframe_upper_corrected*psd_dataframe_upper_corrected**b_nb #Here we account only for 1 sigma
                one_sigma_upper_corrected=a_nb*psd_dataframe_upper_corrected*psd_dataframe_upper_corrected**b_nb #to account for 95% uncertainty we have to use 2 times sigma
                rho = 2.5 * pow(10, 12)  # dust density=2.5g/cm³=2.5*10¹2 microgramos/m³
                one_sigma_upper_mass_corrected = pd.DataFrame()
                for idx, i in enumerate(diameters.diam_mean):
                    one_sigma_upper_mass_corrected[idx] = (one_sigma_upper_corrected.iloc[:, idx]).apply(
                        lambda x: x * math.pi * rho * (1 / 6) * ((i * pow(10, -6)) ** 3))
            else: #these are other tests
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

        # if fig_correction_heavy=T
        if fig_correction_heavy == True:
            correction_heavy_1m_mean,correction_heavy_1m_std = correction_heavy_particles(u_star_law_test, diameters_ori)

    if fig1314==True or fig11==True or fig12==True:
        if correction_fidasU==True:
            #We first correct the systematic deviation of the upper fidas and only propagate the random uncertainty
            #this is for calculating the parameter of correction during the intercomparison period
            lambdas_nb, lambdas_mass, std_random_dev_nb, std_random_dev_mass,a_nb,b_nb,a_mass,b_mass= lamda_and_random_dev_calc(local,limit_lambda=False,aggreg_int=True)

            psd_dataframe_upper_corrected=psd_dataframe_upper.iloc[:,:-1]*lambdas_nb
            psd_dataframe_upper_mass_corrected=psd_dataframe_upper_mass.iloc[:,:-1]*lambdas_mass

            #one_sigma_upper_corrected=a_nb*psd_dataframe_upper_corrected*psd_dataframe_upper_corrected**b_nb #Here we account only for 1 sigma
            one_sigma_upper_corrected=a_nb*psd_dataframe_upper_corrected*psd_dataframe_upper_corrected**b_nb #to account for 95% uncertainty we have to use 2 times sigma
            rho = 2.5 * pow(10, 12)  # dust density=2.5g/cm³=2.5*10¹2 microgramos/m³
            one_sigma_upper_mass_corrected = pd.DataFrame()
            for idx, i in enumerate(diameters.diam_mean):
                one_sigma_upper_mass_corrected[idx] = (one_sigma_upper_corrected.iloc[:, idx]).apply(
                    lambda x: x * math.pi * rho * (1 / 6) * ((i * pow(10, -6)) ** 3))


        #Test 07/03/2023 we calculate vdiff=-Fdiff/cint only for negative bins
        psd_intermediate_nb_aggregate = aggregation_intervals_one_var(psd_intermediate_nb2,
                                                                                       diameters_fluxes, nb_group_int,
                                                                                       last_col=True)
        vdiff=-F_diffusive_nb.iloc[:,:-1]/psd_intermediate_nb_aggregate

        # We calculate the terminal velocity and dry dep velocity from the tuned model in integrated size bin resolution, using the mean of each 4 bins
        # except the last one that are 3 bins
        terminal_vel_avg15min_aggregate_sum = aggregation_intervals_one_var(terminal_vel_avg15min2,
                                                                            diameters_fluxes, nb_group_int,
                                                                            last_col=False)
        terminal_vel_avg15min_aggregate = terminal_vel_avg15min_aggregate_sum.iloc[:, :-1] / 4
        terminal_vel_avg15min_aggregate[15] = terminal_vel_avg15min_aggregate_sum.iloc[:, -1] / 3
        VDDP2_zhang_tuned_aggregate_sum = aggregation_intervals_one_var(VDDP2_zhang_tuned,
                                                                            diameters_fluxes, nb_group_int,
                                                                            last_col=False)
        VDDP2_zhang_tuned_aggregate = VDDP2_zhang_tuned_aggregate_sum.iloc[:, :-1] / 4
        VDDP2_zhang_tuned_aggregate[15] = VDDP2_zhang_tuned_aggregate_sum.iloc[:, -1] / 3

        #Random uncertainty of emitted flux= random_uncert_upper_fidas*[(vdep-vset)/2+ (u_star*k/(ln(zu/zl)-psi_m(zu/L)+psi_m(zl/L))]
        flux_uncert_nb=[((VDDP2_zhang_tuned_aggregate-terminal_vel_avg15min_aggregate)/2)+cte_uncert.iloc[:,0:one_sigma_upper_corrected.shape[1]]*one_sigma_upper_corrected]
        flux_uncert_mass =[((VDDP2_zhang_tuned_aggregate-terminal_vel_avg15min_aggregate)/2)+cte_uncert.iloc[:,0:one_sigma_upper_mass_corrected.shape[1]]*one_sigma_upper_mass_corrected]

        #We only want to keep the values where vdiff=vdeposition is >0
        vdiff=vdiff[vdiff > 0]
        #We calculate vsett+vdiff
        vd_aggregate = terminal_vel_avg15min_aggregate + vdiff

        #We work with the original size bin resolution
        #dif_percent_conc_nb_all=dif_percent_conc_nb_neg.replace(np.nan, 0) + dif_percent_conc_nb_pos.replace(np.nan, 0)
        #F_diffusive_nb_orig[dif_percent_conc_nb_all>5]
        #vdiff_or=-F_diffusive_nb_orig.iloc[:,:-1]/psd_intermediate_nb2.iloc[:,:-1]
        #We only want to keep the values where vdiff=vdeposition is >0
        #vdiff_or=vdiff_or[vdiff_or > 0]
        #We only want to keep the values where diff between upper and lower concent is bigger than 5%.
        #vdiff_or=vdiff_or[dif_percent_conc_nb_neg > 5]
        #We calculate vsett+vdiff
        #vd=terminal_vel_avg15min2+vdiff_or

        #vd2=((terminal_vel_avg15min2[vdeposition_or > 0]) * 100).mean()+(vdeposition_or[vdeposition_or > 0] * 100).mean()

        #We plot for each bin vdiff versus u*
        # for i in range(len(vdiff_or.columns)):
        #         if i<6:
        #             f, ax = plt.subplots()
        #             plt.scatter(u_star_law.u_star_law.loc[vdiff_or.iloc[:, i][vdiff_or.iloc[:, i] > 0].index]*100
        #                         , vdiff_or.iloc[:, i][vdiff_or.iloc[:, i] > 0]*100,label='diam_mean='+str(round(diameters_fluxes.diam_mean[i],2))+'µm')
        #             plt.xlabel('u*(cm/s)',fontsize=14)
        #             plt.xlim(0,42)
        #             plt.ylim(0,55)
        #             plt.ylabel('vdiff(cm/s)')
        #             plt.grid()
        #             plt.legend()
        #             x_1 = sm.add_constant(
        #                 np.array(u_star_law.u_star_law.loc[vdiff_or.iloc[:, i][vdiff_or.iloc[:, i] > 0].index] * 100))
        #             res1 = sm.OLS(endog=np.array(vdiff_or.iloc[:, i][vdiff_or.iloc[:, i] > 0] * 100), exog=x_1).fit()
        #             slope = res1.params[0]
        #             print(res1.summary())
        #             x = np.linspace((u_star_law.u_star_law.loc[vdiff_or.iloc[:, i][vdiff_or.iloc[:, i] > 0].index]*100).min(), (u_star_law.u_star_law.loc[vdiff_or.iloc[:, i][vdiff_or.iloc[:, i] > 0].index]*100).max(), 1000000)
        #             plt.scatter(x, res1.params[1]*(x)+res1.params[0], color='#7EC0EE', s=0.6, alpha=0.6, zorder=0)
        #             plt.text(0, 1,
        #                      'vdiff=(%.2e)*u*+(%.3f), R$^2$=%.2f' % (res1.params[1], res1.params[0], res1.rsquared),
        #                      color='#7EC0EE',
        #                      size=12, bbox=dict(facecolor='white', edgecolor='none'),
        #                      weight='bold',transform = ax.transAxes)  # 0.011, 0.88 'F$_{{d}}$=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.1ms⁻¹'
        #
        # #We plot the mean vdiff per size bin
        # plt.figure
        # for i in range(vdiff.shape[1]):
        #     plt.scatter(diameters.diam_mean[i],(vdiff.iloc[:, i][vdiff.iloc[:, i] > 0]*100).mean(),color='blue')
        # plt.yscale('log')
        # plt.xscale('log')
        # plt.xlabel('Mean diameter (µm)',fontsize=14)
        # plt.ylabel('vdiff(cm/s)',fontsize=14)
        # plt.grid()
        # plt.ylim(10**-2,10**2)
        # plt.xlim(10**-2,10**2)
        #
        # #We plot the mean vdiff per size bin with standard deviation
        # plt.figure
        # for i in range(vdiff_or.shape[1]):
        #     plt.scatter(diameters_fluxes.diam_mean[i],(vd.iloc[:, i][vdiff_or.iloc[:, i] > 0]*100).mean(),color='blue')
        #     plt.plot([diameters_fluxes.diam_mean[i],diameters_fluxes.diam_mean[i]],[(vd.iloc[:, i][vdiff_or.iloc[:, i] > 0]*100).mean(),(vd.iloc[:, i][vdiff_or.iloc[:, i] > 0]*100).mean()+(vd.iloc[:, i][vdiff_or.iloc[:, i] > 0]*100).std()])
        #     plt.plot([diameters_fluxes.diam_mean[i], diameters_fluxes.diam_mean[i]],
        #              [(vd.iloc[:, i][vdiff_or.iloc[:, i] > 0] * 100).mean(),
        #               (vd.iloc[:, i][vdiff_or.iloc[:, i] > 0] * 100).mean() - (
        #                           vd.iloc[:, i][vdiff_or.iloc[:, i] > 0] * 100).std()])
        #
        # plt.yscale('log')
        # plt.xscale('log')
        # plt.xlabel('Mean diameter (µm)',fontsize=14)
        # plt.ylabel('vsett+vdiff(cm/s)',fontsize=14)
        # plt.grid()
        # plt.ylim(10**-2,10**2)
        # plt.xlim(10**-2,10**2)

        u_star_la=copy.deepcopy(u_star_law)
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
        vdiff_sylv_per_ustar = variable_classified_per_interval_ustar(VDDP1_sylv - terminal_vel_avg15min2,
                                                                      indexes_timestamps)
        vdiff_zhang_per_ustar = variable_classified_per_interval_ustar(VDDP2_zhang2001 - terminal_vel_avg15min2,
                                                                       indexes_timestamps)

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
        lower_un = pd.read_csv(path_file, header=None)
        path_file = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/data_processing_documentation/upper.csv'
        upper_un = pd.read_csv(path_file, header=None)
        path_file = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/data_processing_documentation/mean1.csv'
        mean1 = pd.read_csv(path_file, header=None)
        path_file = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/data_processing_documentation/mean2.csv'
        mean2 = pd.read_csv(path_file, header=None)
        upper_un.loc[len(upper_un)] = [mean1.iloc[-1, 0], 0]
        lower_un.loc[len(lower_un)] = [mean1.iloc[-1, 0], 0]

        # Plot for creating the figure explaining the different parameters of the tune model
        if fig15==True:
            fig, ax = plt.subplots(1, 1)
            colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown',
                          'grey', 'black']
            titles_subplots = ['Fernandes et al. (2019)', 'Zhang et al. (2001) ', 'Tuned formulation']
            # plt.title('R='+R_collectors+', Ra*'+Ra_mult+', alpha=0.6, EIN*'+EIN_mult)
            for i in range(len(vd_mean_per_u_star)):
                if i < 3:
                    ax.scatter(np.sqrt(diameters.diam_min * diameters.diam_max), vd_median_per_u_star.iloc[i, :],
                               color=colors_lab[i], label='Data', s=82, marker='*', edgecolor='black', linewidth=0.42,
                               zorder=10)
                ax.plot(np.sqrt(diameters_fluxes.diam_min * diameters_fluxes.diam_max),
                        vd_zhang_tuned_median_per_u_star.iloc[i, :],
                        color=colors_lab[i], label='Data', zorder=5)

            labels_u_star_intervals = np.sort(u_star_la.intervals.unique())
            labels_u_star_intervals = labels_u_star_intervals[0:-1]
            ax.set_yscale('log')
            ax.set_xscale('log')
            ax.yaxis.grid(which='minor', color='gray', linestyle='dashed')
            ax.xaxis.grid(which='minor', color='gray', linestyle='dashed')
            ax.yaxis.grid(which='major', color='black', linestyle='dashed')
            ax.xaxis.grid(which='major', color='black', linestyle='dashed')
            ax.set_title(
                '$\mathregular{d_{c}}$=' + R_collectors + ' m, $\mathregular{R_{a}}$· ' + Ra_mult + ', $\mathregular{A_{in}}$=' + AIN_mult,
                fontsize=19)
            ax.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=24)
            ax.set_ylabel('$\mathregular{v_{dep} (ms⁻¹)}$', fontsize=24)
            ax.set_ylim(1 * 10 ** -5, 10 ** 0)
            ax.set_xlim(10 ** -2, 10 ** 2)
            legend1 = ax.legend(labels_u_star_intervals, title='Friction velocity (ms⁻¹)', loc=2)
            ax.tick_params(labelsize=20)
            # plt.title('R='+R_collectors+', Ra*'+Ra_mult+', alpha=0.6, EIN*'+EIN_mult)
            ax.minorticks_on()
            ax.set_axisbelow(True)
            legend_elements = [Line2D([0], [0], linestyle='None', marker='*', color='black', label='This study',
                                      markerfacecolor='white', markersize=18),
                               Line2D([0], [0], linestyle='-', linewidth=2, color='black', label='Tuned model'
                                      )]
            ax.legend(handles=legend_elements, loc=4,framealpha=1)
            ax.add_artist(legend1)

            fig.set_size_inches(7, 5)
            fig.savefig(path_folder + name_figdrydep_vel_tuned, bbox_inches='tight', dpi=200)



        # Plot of dry dep velocity using different models
        if fig16==True:
            fig, axes = plt.subplots(1, 3)
            colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown',
                          'grey', 'black']
            titles_subplots = ['Fernandes et al. (2019)', 'Zhang et al. (2001) ', 'Tuned formulation']
            for j in range(3):
                axes[j].tick_params(labelsize=13)
                for i in range(len(vd_mean_per_u_star)):
                    if i < 3:
                        axes[j].scatter(np.sqrt(diameters.diam_min * diameters.diam_max), vd_median_per_u_star.iloc[i, :],
                                        color=colors_lab[i], label='Data', s=82, marker='*', edgecolor='black',
                                        linewidth=0.42, zorder=10)
                        # plt.errorbar(np.sqrt(diameters.diam_min * diameters.diam_max), vd_mean_per_u_star.iloc[i, :]*100, yerr=[vd_min_per_u_star.iloc[i,:]*100, vd_max_per_u_star.iloc[i,:]*100], color=colors_lab[i],fmt='o')
                    #axes[j].errorbar(mean1[0], mean1[1] / 100,
                    #                 yerr=[mean1[1] / 100 - lower_un[1] / 100, upper_un[1] / 100 - mean1[1] / 100], fmt='s',
                    #                 color='magenta', ms=4,
                    #                 capsize=2, zorder=7)
                    #axes[j].scatter(mean1.iloc[0:2, 0], mean2[1] / 100, marker='s', s=18, color='magenta', zorder=7)
                    # plt.plot(np.sqrt(diameters_fluxes.diam_min * diameters_fluxes.diam_max), vd_sylv_mean_per_u_star.iloc[i, :]*100,
                    #         color=colors_lab[i], label='Data')
                    if j == 0:
                        axes[j].plot(np.sqrt(diameters_fluxes.diam_min * diameters_fluxes.diam_max),
                                     vd_sylv_median_per_u_star.iloc[i, :],
                                     color=colors_lab[i], label='Data', zorder=5)
                    elif j == 1:
                        axes[j].plot(np.sqrt(diameters_fluxes.diam_min * diameters_fluxes.diam_max),
                                     vd_zhang_median_per_u_star.iloc[i, :],
                                     color=colors_lab[i], label='Data', zorder=5)
                    elif j == 2:
                        axes[j].plot(np.sqrt(diameters_fluxes.diam_min * diameters_fluxes.diam_max),
                                     vd_zhang_tuned_median_per_u_star.iloc[i, :],
                                     color=colors_lab[i], label='Data', zorder=5)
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
                axes[j].set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=20)
                axes[j].set_ylabel('$\mathregular{v_{dep} (ms⁻¹)}$', fontsize=20)
                axes[j].set_ylim(1 * 10 ** -5, 10 ** 0)
                #axes[j].set_xlim(10 ** -2, 10 ** 2)
                axes[j].set_xlim(10 ** -1, 30)
                legend1 = axes[j].legend(labels_u_star_intervals, title='Friction velocity (ms⁻¹)', loc=4) #loc=2
                axes[j].tick_params(labelsize=18)
                # plt.title('R='+R_collectors+', Ra*'+Ra_mult+', alpha=0.6, EIN*'+EIN_mult)
                axes[j].minorticks_on()
                axes[j].set_axisbelow(True)
                legend_elements = [
                    #Line2D([0], [0], linestyle='None', marker='s', color='magenta', markerfacecolor='magenta',
                     #      label='Bergametti et al. (2018)',
                     #      markersize=8),
                    Line2D([0], [0], linestyle='None', marker='*', color='black', label='This study',
                           markerfacecolor='white', markersize=12),
                    Line2D([0], [0], linestyle='-', linewidth=1, color='black', label='Model'
                           )]
                axes[j].legend(handles=legend_elements, loc=2)
                axes[j].add_artist(legend1)
            fig.text(0.08, 0.9, '(a)', fontsize=18)
            fig.text(0.354, 0.9, '(b)', fontsize=18)
            fig.text(0.626, 0.9, '(c)', fontsize=18)
            fig.set_size_inches(19, 9)
            fig.savefig(path_folder + 'fig_dry_dep_vel_new', bbox_inches='tight', dpi=200)

        if fig17==True:
            # Plot of dry dep velocity boxplot
            plt.close('all')
            colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown',
                          'grey', 'black']
            titles_subplots = ['u$_*$ ∈ [0.0-0.05]ms$^{-1}$', 'u$_*$ ∈ [0.05-0.10]ms$^{-1}$', 'u$_*$ ∈ [0.10-0.15]ms$^{-1}$']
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
                                                   meanprops=dict(marker="o", markerfacecolor="darkgoldenrod",
                                                                  markeredgecolor="darkgoldenrod", markersize=4),
                                                   ax=axes[i])
                    axes[i].errorbar(mean1[0], mean1[1] / 100,
                                     yerr=[mean1[1] / 100 - lower_un[1] / 100, upper_un[1] / 100 - mean1[1] / 100], fmt='s',
                                     color='magenta', capsize=2, zorder=2)
                    axes[i].scatter(mean1.iloc[0:2, 0], mean2[1] / 100, marker='s', color='magenta', zorder=2,
                                    label='Bergametti et al. (2018)')
                    axes[i].plot(np.sqrt(diameters_fluxes.diam_min * diameters_fluxes.diam_max),
                                 vd_zhang_tuned_median_per_u_star.iloc[i, :],
                                 color='pink', linewidth=6, zorder=9)
                    axes[i].plot(np.sqrt(diameters_fluxes.diam_min * diameters_fluxes.diam_max),
                                 vd_zhang_tuned_median_per_u_star.iloc[i, :],
                                 color=colors_lab[i], label='Tuned formulation', linewidth=4, linestyle='dashdot', zorder=9,
                                 path_effects=[pe.Stroke(linewidth=6, foreground='pink'), pe.Normal()])
                    axes[i].plot(np.sqrt(diameters_fluxes.diam_min * diameters_fluxes.diam_max),
                                 vd_zhang_median_per_u_star.iloc[i, :],
                                 color=colors_lab[i], label='Zhang et al. (2001)', linewidth=4, zorder=7,
                                 path_effects=[pe.Stroke(linewidth=6, foreground='pink'), pe.Normal()])
                    axes[i].plot(np.sqrt(diameters_fluxes.diam_min * diameters_fluxes.diam_max),
                                 vd_sylv_median_per_u_star.iloc[i, :],
                                 color=colors_lab[i], label='Fernandes et al. (2019)', linewidth=5, linestyle='dotted',
                                 zorder=4, path_effects=[pe.Stroke(linewidth=6, foreground='pink'), pe.Normal()])
                    axes[i].tick_params(axis='both', which='major', labelsize=13)
                    # axes[i].scatter(mean1[0],mean2[1],marker='s',markersize=4)
                    axes[i].legend(handlelength=7, loc=2)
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
            fig.text(0.08, 0.9, '(a)', fontsize=18)
            fig.text(0.354, 0.9, '(b)', fontsize=18)
            fig.text(0.626, 0.9, '(c)', fontsize=18)
            fig.set_size_inches(19, 9)
            fig.savefig(path_folder + 'fig_dry_dep_vel_boxplot', bbox_inches='tight', dpi=200)

        F_diffusive_nb_test = copy.deepcopy(F_diffusive_nb)
        F_diffusive_mass_test = copy.deepcopy(F_diffusive_mass)
        u_star_law_test = copy.deepcopy(u_star_law)
        z0_law_test = copy.deepcopy(z0_law)
        F_diffusive_nb_test.loc[
            F_diffusive_mass_test[
                (F_diffusive_mass_test.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
        F_diffusive_mass_test.loc[
            F_diffusive_nb_test[(F_diffusive_nb_test.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
        # we filter the rest of the negative values
        F_diffusive_nb_test.loc[
            F_diffusive_nb_test[(F_diffusive_nb_test.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
        F_diffusive_mass_test.loc[
            F_diffusive_mass_test[
                (F_diffusive_mass_test.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
        u_star_law_test.iloc[F_diffusive_nb_test.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
        z0_law_test.iloc[F_diffusive_nb_test.Cn.isna().to_numpy().nonzero()[0], :] = np.nan

        #We select the same samples than for diffusive flux
        emitted_flux_mass.iloc[F_diffusive_nb_test.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
        emitted_flux_nb.iloc[F_diffusive_nb_test.Cn.isna().to_numpy().nonzero()[0], :] = np.nan

        #We integrate the bins of the emitted flux
        emitted_flux_nb_aggregate = aggregation_intervals_one_var(
            emitted_flux_nb,
            diameters_fluxes, nb_group_int,
            last_col=True)
        emitted_flux_mass_aggregate = aggregation_intervals_one_var(
            emitted_flux_mass,
            diameters_fluxes, nb_group_int,
            last_col=True)
        emitted_flux_nb_aggregate['Cn'] = emitted_flux_nb_aggregate.iloc[:,0:(emitted_flux_nb_aggregate.shape[1]) - 1].sum(axis=1, min_count=1)
        emitted_flux_mass_aggregate['Cn_mass'] = emitted_flux_mass_aggregate.iloc[:,0:(emitted_flux_mass_aggregate.shape[1]) - 1].sum(axis=1, min_count=1)

        # fig = plt.figure()
        # colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown',
        #               'grey', 'black']
        # for i in range(len(vd_mean_per_u_star)):
        #     if i<5:
        #         plt.scatter(np.sqrt(diameters.diam_min * diameters.diam_max), vd_median_per_u_star.iloc[i, :]*100,
        #                  color=colors_lab[i], label='Data',marker='*')
        #         #plt.errorbar(np.sqrt(diameters.diam_min * diameters.diam_max), vd_mean_per_u_star.iloc[i, :]*100, yerr=[vd_min_per_u_star.iloc[i,:]*100, vd_max_per_u_star.iloc[i,:]*100], color=colors_lab[i],fmt='o')
        #
        #     #plt.plot(np.sqrt(diameters_fluxes.diam_min * diameters_fluxes.diam_max), vd_sylv_mean_per_u_star.iloc[i, :]*100,
        #     #         color=colors_lab[i], label='Data')
        #     plt.plot(np.sqrt(diameters_fluxes.diam_min * diameters_fluxes.diam_max), vd_zhang_median_per_u_star.iloc[i, :]*100,
        #              color=colors_lab[i], label='Data')
        # labels_u_star_intervals = np.sort(u_star_la.intervals.unique())
        # labels_u_star_intervals = labels_u_star_intervals[0:-1]
        # # labs_int = []
        # # for s, ind in enumerate(labels_u_star_intervals):
        # #    labs_int.append(labels_u_star_intervals[s] + ', ' + str(
        # #        VDDP1_per_ustar[s].iloc[:,0].count()) )
        #
        # plt.yscale('log')
        # plt.xscale('log')
        # plt.grid(which='both')
        # plt.xlabel('Mean diameter (µm)',fontsize=14)
        # plt.ylabel('vsett+vdiff(cm/s)',fontsize=14)
        # plt.ylim(1*10**-3,10**2)
        # plt.xlim(10**-2,10**2)
        # plt.legend(labels_u_star_intervals, title='Friction velocity (ms⁻¹)')
        # plt.gca().tick_params(labelsize=13)
        # fig.tight_layout()
        # fig.set_size_inches(8, 6)
        # fig.savefig(path_folder + name, bbox_inches='tight', dpi=200)
        #
        # #correction_factor_sylvain=vd_median_per_u_star.iloc[2,5]/vd_sylv_median_per_u_star.iloc[2,21]
        # #correction_factor_zhang = vd_median_per_u_star.iloc[2,5] / vd_zhang_median_per_u_star.iloc[2, 21]
        # correction_factor_sylvain=vdiff_median_per_u_star.iloc[1,-1]/vdiff_sylv_median_per_u_star.iloc[1,-1]
        # correction_factor_zhang = vdiff_median_per_u_star.iloc[1,-1]/vdiff_zhang_median_per_u_star.iloc[1,-1]
        #
        # vd_corr_sylv_per_ustar = variable_classified_per_interval_ustar(terminal_vel_avg15min2+correction_factor_sylvain*(VDDP1-terminal_vel_avg15min2), indexes_timestamps)
        # vd_corr_zhang_per_ustar = variable_classified_per_interval_ustar(terminal_vel_avg15min2+correction_factor_zhang*(VDDP2-terminal_vel_avg15min2), indexes_timestamps)
        # #vd_corr_sylv_per_ustar = variable_classified_per_interval_ustar(correction_factor_sylvain*(VDDP1), indexes_timestamps)
        # #vd_corr_zhang_per_ustar = variable_classified_per_interval_ustar(correction_factor_zhang*(VDDP2), indexes_timestamps)
        #
        # vd_corr_sylv_median_per_u_star = []
        # vd_corr_zhang_median_per_u_star = []
        # for i in range(len(vd_per_ustar)):
        #     vd_corr_sylv_median_per_u_star.append(vd_corr_sylv_per_ustar[i].median())
        #     vd_corr_zhang_median_per_u_star.append(vd_corr_zhang_per_ustar[i].median())
        #
        # vd_corr_sylv_median_per_u_star=pd.DataFrame(vd_corr_sylv_median_per_u_star)
        # vd_corr_zhang_median_per_u_star = pd.DataFrame(vd_corr_zhang_median_per_u_star)

    #
    # if fig0809==True :
    #     #I want to know the timestamps that I use for the diffusive flux
    #     F_diffusive_nb_test = copy.deepcopy(F_diffusive_nb)
    #     F_diffusive_mass_test = copy.deepcopy(F_diffusive_mass)
    #     u_star_law_test = copy.deepcopy(u_star_law)
    #     z0_law_test = copy.deepcopy(z0_law)
    #     F_diffusive_nb_test.loc[
    #         F_diffusive_mass_test[(F_diffusive_mass_test.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
    #     F_diffusive_mass_test.loc[F_diffusive_nb_test[(F_diffusive_nb_test.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
    #     # we filter the rest of the negative values
    #     F_diffusive_nb_test.loc[F_diffusive_nb_test[(F_diffusive_nb_test.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
    #     F_diffusive_mass_test.loc[
    #         F_diffusive_mass_test[(F_diffusive_mass_test.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
    #     u_star_law_test.iloc[F_diffusive_nb_test.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
    #     z0_law_test.iloc[F_diffusive_nb_test.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
    #
    #     F_diffusive_nb_orig.loc[
    #         F_diffusive_mass_orig[(F_diffusive_mass_orig.iloc[:, 10:] <= 0).any(axis=1)].index] = np.nan
    #     F_diffusive_mass_orig.loc[F_diffusive_nb_orig[(F_diffusive_nb_orig.iloc[:, 10:] <= 0).any(axis=1)].index] = np.nan
    #     # we filter the rest of the negative values
    #     F_diffusive_nb_orig.loc[F_diffusive_nb_orig[(F_diffusive_nb_orig.iloc[:, 10:] <= 0).any(axis=1)].index] = np.nan
    #     F_diffusive_mass_orig.loc[
    #         F_diffusive_mass_orig[(F_diffusive_mass_orig.iloc[:, 10:] <= 0).any(axis=1)].index] = np.nan


        # surf_deposition_flux_nb_upper_inst_F.iloc[F_diffusive_nb_orig.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
        # surf_deposition_flux_mass_upper_inst_F.iloc[F_diffusive_nb_orig.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
        #
        # surf_deposition_flux_mass_upper_inst_F.iloc[F_diffusive_nb_test.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
        # surf_deposition_flux_nb_upper_inst_F.iloc[F_diffusive_nb_test.Cn.isna().to_numpy().nonzero()[0], :] = np.nan

        #We remove two individual timestamps where the surface dust concentration have some negative values in some bins
        #surf_deposition_flux_nb_upper_inst_F.loc['2019-09-19 19:30:00']=np.nan
        #surf_deposition_flux_mass_upper_inst_F.loc['2019-09-19 19:30:00']=np.nan

        #surf_deposition_flux_nb_upper_inst_F.loc['2019-09-29 02:00:00']=np.nan
        #surf_deposition_flux_mass_upper_inst_F.loc['2019-09-29 02:00:00']=np.nan
        # surf_deposition_flux_nb_upper_inst_F_aggregate=aggregation_intervals_one_var(surf_deposition_flux_nb_upper_inst_F,diameters_fluxes,nb_group_int,last_col=True)
        # surf_deposition_flux_mass_upper_inst_F_aggregate=aggregation_intervals_one_var(surf_deposition_flux_mass_upper_inst_F,diameters_fluxes,nb_group_int,last_col=True)
        # surf_deposition_flux_nb_upper_inst_F_aggregate['Cn'] = surf_deposition_flux_nb_upper_inst_F_aggregate.iloc[:, 0:(surf_deposition_flux_nb_upper_inst_F_aggregate.shape[1])-1].sum(axis=1,min_count=1)
        # surf_deposition_flux_mass_upper_inst_F_aggregate['Cn_mass'] = surf_deposition_flux_mass_upper_inst_F_aggregate.iloc[:, 0:(surf_deposition_flux_mass_upper_inst_F_aggregate.shape[1])-1].sum(axis=1, min_count=1)

    def plot_correction_heavy(diameters_ori, correction_heavy_1m_mean, correction_heavy_1m_std):
        fig = plt.figure()
        plt.rc('ytick', labelsize=17)
        plt.rc('xtick', labelsize=17)
        plt.errorbar(diameters_ori.diam_mean, correction_heavy_1m_mean,
                     yerr=[correction_heavy_1m_std, correction_heavy_1m_std], fmt='o', capsize=2)
        plt.grid()
        plt.xlabel('Mean diameter (µm)', fontsize=17)
        plt.ylabel('Mean correction for heavy particles, C', fontsize=17)
        name = '/mean_heavy_correction.png'
        fig.set_size_inches(12, 10)
        fig.savefig(path_folder + name, bbox_inches='tight', dpi=300)
    if fig_correction_heavy==True:
        plot_correction_heavy(diameters_ori, correction_heavy_1m_mean, correction_heavy_1m_std)

    def plot_u_star_law_ec(u_star_ec,u_star_law):
        fig=plt.figure()
        plt.plot(u_star_ec.u_star_1m_ec, label='u$_{*}$ EC 1m', color='magenta')
        plt.plot(u_star_ec.u_star_3m_ec, label='u$_{*}$ EC 3m', color='grey')
        plt.plot(u_star_ec.u_star_surf_ec, label='u$_{*}$ EC surf.', color='orange')
        plt.plot(u_star_law.u_star_law,label='u$_{*}$ law-of-the-wall',color='blue')
        dateFmt = md.DateFormatter('%d%b')
        xlocator = md.HourLocator(byhour=[12])
        hours = md.DayLocator(interval=1)  # mark every day at 00min
        plt.grid(b=True, which='major', color='k', linestyle='-')
        plt.grid(b=True, which='minor', color='grey', linestyle='--')
        plt.gca().set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index) - 1])
        plt.gca().xaxis.set_major_formatter(dateFmt)
        plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
        plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
        plt.ylabel('u$_{*}$ (ms⁻¹)', fontsize=16)
        plt.legend(ncol=4,fontsize=16)
        for index, label in enumerate(plt.gca().xaxis.get_ticklabels()):
            if index %2 != 0:
                label.set_visible(False)
        name = '/u_star_EC_law.png'
        fig.set_size_inches(12,4)
        fig.savefig(path_folder + name, bbox_inches='tight', dpi=300)

    if fig_u_star_eddy_law==True:
        plot_u_star_law_ec(u_star_ec, u_star_law)

    def plot_soil_PSD():
        #For this paper I use the PSD of sample 26 for the sand dune
        #For the paved sediment is the median of all the random samples
        #Data for extra figure on PSDs
        path_file = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/data_soil_PSD_Adolfo/PSD_paper_Cristina.xlsx'
        #path_file = '/home/cgonzal6/Documents/FRAGMENT_MOROCCO/PSD_paper_Cristina.xlsx'
        PSDs = pd.read_excel(path_file)
        diams = list(PSDs.iloc[4:-1,0])
        diams_min = diams

        diams = list(PSDs.iloc[5:,0])
        diams_max = diams

        diameters_PSD = pd.DataFrame({'diam_min': diams_min, 'diam_max': diams_max})
        diameters_PSD['diam_mean'] = np.sqrt(diameters_PSD.diam_min * diameters_PSD.diam_max)

        dlogd_PSD = [(math.log10(diameters_PSD.diam_max.iloc[idx] * pow(10, -6)) - math.log10(
            diameters_PSD.diam_min.iloc[idx] * pow(10, -6)))
                 for idx in range(len(diameters_PSD))]

        sed_dry=PSDs.iloc[4:-1,1]
        sed_wet=PSDs.iloc[4:-1,4]
        pav_sed_dry=PSDs.iloc[4:-1,2]
        pav_sed_wet=PSDs.iloc[4:-1,5]
        dune_dry=PSDs.iloc[4:-1,3]
        dune_wet=PSDs.iloc[4:-1,6]

        fig=plt.figure()
        #plt.plot(diameters_PSD.diam_mean,sed_dry,label='Sediment (Min. disp. PSD)', color='#8B0000',linewidth=3)
        #plt.plot(diameters_PSD.diam_mean, sed_wet, label='Sediment (Fully disp. PSD)',color='#8B0000',linestyle='dashed',
        # linewidth=2)
        plt.plot(diameters_PSD.diam_mean, pav_sed_dry, label='Paved sediment (Min. disp. PSD)',color='orange',linewidth=3) ##EEC900
        plt.plot(diameters_PSD.diam_mean, pav_sed_wet, label='Paved sediment (Fully disp. PSD)',color='orange',linestyle='dashed',
         linewidth=2)
        plt.plot(diameters_PSD.diam_mean, dune_dry, label='Sand dune (Min. disp. PSD)',color='#00008B',linewidth=3)
        plt.plot(diameters_PSD.diam_mean, dune_wet, label='Sand dune (Fully disp. PSD)',color='#00008B',linestyle='dashed',
         linewidth=2)
        plt.xlabel('Mean diameter (µm)', fontsize=15)
        plt.ylabel('Norm. dV/dlogd', fontsize=15)
        plt.grid()
        plt.legend(fontsize=15)
        plt.xscale('log')
        fig.tight_layout()
        fig.set_size_inches(10, 8)
        plt.xticks(fontsize=14)
        plt.yticks(fontsize=14)
        name = '/soil_PSD_morocco.png'
        fig.savefig(path_folder + name, bbox_inches='tight', dpi=300)

    if fig_soil_PSD==True:
        plot_soil_PSD()

    def plot_fig02(u_star_law,t_avg15min,t005_avg15min,rh005_avg15min,wspd_avg15min,sdir_avg15min,dataframe_15min, dataframe_15min_mass,diameters,type_mean_diam,lab_15min,x,yaxis_log,rel_conc, path_folder):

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
        hours, dateFmt, xlocator = type_plot(x)
        plt.rc('ytick', labelsize=25)
        plt.rc('xtick', labelsize=25)
        # yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
        # rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes
        mean_log_diam=np.sqrt(diameters.diam_min*diameters.diam_max)
        if type_mean_diam == 'log_mean':
            diameters.diam_mean = mean_log_diam

        last_col = dataframe_15min.shape[1] - 1

        gs_top = plt.GridSpec(7, 1, hspace=0.07)
        gs_base = plt.GridSpec(7, 1, hspace=0.26)
        fig = plt.figure()
        ax_top = fig.add_subplot(gs_top[0, :])  # Need to create the first one to share...
        other_axes_top = [fig.add_subplot(gs_top[i, :], sharex=ax_top) for i in range(1, 5)]
        top_axes = [ax_top] + other_axes_top

        ax_bo = fig.add_subplot(gs_base[5, :])  # Need to create the first one to share...
        other_axes_bo = [fig.add_subplot(gs_base[i, :], sharex=ax_bo) for i in range(6, 7)]
        bottom_axes = [ax_bo] + other_axes_bo

        # Hide shared x-tick labels
        for ax in top_axes:
            plt.setp(ax.get_xticklabels(), visible=False)
        for ax in bottom_axes[:-1]:
            plt.setp(ax.get_xticklabels(), visible=False)

        ax7=top_axes[0]
        #Subplot air temperature
        ax7.plot(t_avg15min.index, t_avg15min['t01'], label='1m', color='#CD3700') #color=[0,0.83,1]
        ax7.plot(t_avg15min.index, t_avg15min['t02'], label='2m', color='#EEC900') #color=[0.67, 1,0.3]
        ax7.plot(t_avg15min.index, t_avg15min['t04'], label='4m', color='#87CEFF') #color=[1,0.7,0]
        ax7.plot(t_avg15min.index, t_avg15min['t08'], label='8m', color='#3A5FCD') #color=[0.5,0,0]
        #colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']

        #ax7.set_ylabel('Temperature (º)', fontsize=14)
        ax7.yaxis.set_ticks(np.arange(20,50, 10))
        ax7.set_ylim(bottom=15, top=45)
        #ax2.margins(0)
        leg = ax7.legend(framealpha=0.8, frameon=True, borderpad=0.07,fontsize=24, markerscale=10, loc='best', ncol=4)
        leg_lines = leg.get_lines()
        # change the line width for the legend
        for line in leg.get_lines():
            line.set_linewidth(4.0)
        ax7.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax7.grid(b=True, which='major', color='k', linestyle='-')
        ax7.grid(b=True, which='minor', color='grey', linestyle='--')
        ax7.set_xlim(t_avg15min.index[0], t_avg15min.index[len(t_avg15min.index)-1])
        ax7.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax7.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax7.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        for index_lines in u_star_law[u_star_law.u_star_law>0.16].index:
            ax7.axvline(x=index_lines, color='grey',alpha=0.2)

        ax8=top_axes[1]
        #Subplot temp and relative humidity at 0.5m
        ax9 = ax8.twinx()
        ax9.set_ylabel('RH (%)',fontsize=25)
        ax9.set_yticks(np.linspace(5,85,5))
        ax9.set_ylim(5, 85)
        ax9.yaxis.set_minor_locator(AutoMinorLocator(2))
        lns2=ax9.plot(rh005_avg15min.index, rh005_avg15min['rh005'], label='RH 0.5m', color='#008B00')
        lns1=ax8.plot(t005_avg15min.index, t005_avg15min['t005'], label='Temp. 0.5m', color='#8B0000')
        lns=lns1+lns2
        labs=[l.get_label() for l in lns]
        leg=ax8.legend(lns,labs,loc='upper right',borderpad=0.07,fontsize=24, markerscale=10, ncol=2) #Legend
        # change the line width for the legend
        for line in leg.get_lines():
            line.set_linewidth(4.0)
        #ax8.set_ylabel('Temperature (º)',fontsize=14)
        plt.rc('ytick', labelsize=13)
        ax8.grid(b=True, which='major', color='k', linestyle='-')
        ax8.grid(b=True, which='minor', color='grey', linestyle='--')
        ax8.set_yticks(np.linspace(15,55,5))
        ax8.set_ylim(15, 55)
        ax8.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax8.set_xlim(rh005_avg15min.index[0], rh005_avg15min.index[len(rh005_avg15min.index)-1])
        ax8.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax8.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax8.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        for index_lines in u_star_law[u_star_law.u_star_law>0.16].index:
            ax8.axvline(x=index_lines, color='grey',alpha=0.2)
        #fig, (ax5, ax6, ax7, ax8,ax9,ax1,ax3) = plt.subplots(7, sharex=True,gridspec_kw={'height_ratios': [1, 1,1,1,1,0.8,0.8],'hspace': 0.09})

        ax9=top_axes[2]
        #Subplot air temperature
        ax9.plot(p_avg15min.index, p_avg15min['p015'], label='1.5m', color='#8B0000') #color=[0,0.83,1]
        #colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']
        ax9.set_yticks(np.linspace(950,960,3))
        #ax7.set_ylabel('Temperature (º)', fontsize=14)
        #ax9.set_ylim(bottom=15, top=45)
        #ax2.margins(0)
        leg = ax9.legend(framealpha=0.8, frameon=True, borderpad=0.07,fontsize=24, markerscale=10, loc='best', ncol=4)
        leg_lines = leg.get_lines()
        # change the line width for the legend
        for line in leg.get_lines():
            line.set_linewidth(4.0)
        ax9.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax9.grid(b=True, which='major', color='k', linestyle='-')
        ax9.grid(b=True, which='minor', color='grey', linestyle='--')
        ax9.set_xlim(p_avg15min.index[0], p_avg15min.index[len(p_avg15min.index)-1])
        ax9.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax9.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax9.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        for index_lines in u_star_law[u_star_law.u_star_law>0.16].index:
            ax9.axvline(x=index_lines, color='grey',alpha=0.2)

        ax5=top_axes[3]
        #Subplot wind speed
        ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd004'], label='0.4m', color='#8B0000')
        ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd008'], label='0.8m', color='#EE6A50')
        ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd02'], label='2m', color='#EEC900')
        ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd05'], label='5m', color='#63B8FF')
        ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd10'], label='10m', color='#00008B')
        # colors: (252 / 255, 209 / 255, 197 / 255), (112 / 255, 160 / 255, 205 / 255), (178 / 255, 178 / 255, 178 / 255), (128 / 255, 205 / 255, 193 / 255),(153 / 255, 0 / 255, 2 / 255)
        #colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']

        #ax5.set_ylabel('Wind (m/s)', fontsize=18)
        ax5.set_ylim(bottom=0, top = 15)
        #ax2.margins(0)
        leg = ax5.legend(framealpha=0.5, frameon=True,borderpad=0.07, fontsize=24, markerscale=10, loc='best', ncol=5)
        leg_lines = leg.get_lines()
        ax5.set_yticks(np.linspace(0,15,4))
        # change the line width for the legend
        for line in leg.get_lines():
            line.set_linewidth(4.0)
        ax5.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax5.grid(b=True, which='major', color='k', linestyle='-')
        ax5.grid(b=True, which='minor', color='grey', linestyle='--')
        ax5.set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index)-1])
        ax5.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax5.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax5.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        for index_lines in u_star_law[u_star_law.u_star_law>0.16].index:
            ax5.axvline(x=index_lines, color='grey',alpha=0.2)

        #ax6 = ax5.twinx()
        #mn, mx = ax5.get_ylim()
        #ax6.set_ylim(mn * 3600 / 1000, mx * 3600 / 1000)
        #ax6.set_yticks(np.linspace(mn, mx * 3600 / 1000, 7))
        #ax6.set_ylabel('Wind (km/h)', fontsize=16)

        #Subplot wind direction
        ax6=top_axes[4]
        for index_lines in sdir_avg15min.sdir02[u_star_law.u_star_law>0.16]:
            ax6.axhline(y=index_lines, color='grey',alpha=0.05)
        ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir004'], label='Wind dir. 0.4m', color='#8B0000',s=0.5)
        ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir008'], label='Wind dir. 0.8m', color='#EE6A50',s=0.5)
        ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir02'], label='Wind dir. 2m', color='#EEC900',s=0.5)
        ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir05'], label='Wind dir. 5m', color='#63B8FF',s=0.5)
        ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir10'], label='Wind dir. 10m', color='#00008B',s=0.5)
        #ax6.set_ylabel('Wind Dir. (º)', fontsize=18)
        ax6.set_ylim(bottom=0, top = 360)
        ax6.yaxis.set_major_locator(mticker.FixedLocator([0,90,180,270,360]))
        ax6.yaxis.set_minor_locator(AutoMinorLocator(2))
        #ax6.yaxis.set_minor_locator(mticker.FixedLocator([45,135,225,315]))
        #ax6.legend(bbox_to_anchor=(0.984, 0.236),handletextpad=0.04,framealpha=0.5, frameon=False, fontsize=12, markerscale=7, loc='best', ncol=1)
        ax6.grid(b=True, which='major', color='k', linestyle='-')
        ax6.grid(b=True, which='minor', color='grey', linestyle='--')
        ax6.set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index)-1])
        ax6.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax6.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax6.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        ax6.tick_params(axis='x', labelsize=25)

        # Subplot total number particles
        ax1=bottom_axes[0]
        ax1.plot(dataframe_15min.index,
                 dataframe_15min['Cn'], label=lab_15min, color='black')
        # plt.ylim(-20, 40) #the maximum is around 27m/s
        #ax1.set_ylabel(' Number conc.(# m⁻³)', fontsize=18)
        # ax1.set_ylabel(' Number conc. 0.20-17.78µm (# m⁻³)',fontsize=18)
        ax1.set_yscale('log')
        # ax1.set_ylim(bottom=0, top = 1200)
        ax1.tick_params(axis='both', labelsize=25)
        plt.rc('ytick', labelsize=18)
        plt.rc('xtick', labelsize=18)
        ax1.grid(b=True, which='major', color='k', linestyle='-')
        ax1.grid(b=True, which='minor', color='grey', linestyle='--')
        # ax1.yaxis.set_minor_locator(AutoMinorLocator())

        colors_new_cmap = ['#00008B','#104E8B','#436EEE','#63B8FF','#76EEC6','#EEC900','#CD8162','#8B5A00', '#8B2323']
        b = []
        for i in colors_new_cmap:
            b.append(mpl.colors.to_hex(i))

        cmap = mpl.colors.LinearSegmentedColormap.from_list(
            'Custom cmap', b, 8)

        ax2 = ax1.twinx()
        CS = ax2.contourf(dataframe_15min.index, diameters.diam_mean, np.transpose(dataframe_15min.iloc[:, 0:last_col]),
                          locator=ticker.LogLocator(), cmap=cmap, alpha=0.5)
        if yaxis_log == True:
            ax2.set_yscale('log')
        p2 = ax2.get_position().get_points().flatten()
        ax_cbar1 = fig.add_axes([p2[0], 0.3147, p2[2] - p2[0], 0.008])
        cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
        ax_cbar1.xaxis.set_ticks_position("top")
        ax_cbar1.tick_params(direction='out', length=1, pad=-0.02, labelsize=16)
        cbar.solids.set(alpha=0.8)
        if rel_conc == True:
            cbar.set_label('% Nb. concent. per bin between 0.25-19.11µm (%)', fontsize=18, labelpad=-15, y=0.8)
        else:
            cbar.set_label('Nb. concent. per bin between 0.25-19.11µm (# m⁻³)', fontsize=18, labelpad=-15, y=0.8)
        ax2.set_ylabel('$\mathregular{D_i}$ (μm)', fontsize=25)
        ax2.tick_params(axis='both',length=8, labelsize=25)
        ax2.tick_params(axis='both',which='minor', length=5, labelsize=25)
        ax2.set_ylim(0.26417,diameters.diam_mean.max())
        leg1 = ax1.legend(frameon=False, fontsize=24, markerscale=2, loc='best')
        leg1.set_zorder(20)
        ax1.set_zorder(ax2.get_zorder() + 1)
        ax1.patch.set_visible(False)
        # ax2.add_artist(leg1)
        # leg1.remove()
        ax1.set_xlim(dataframe_15min.index[0], dataframe_15min.index[len(dataframe_15min.index) - 1])
        # ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax1.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
        ax1.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

        # Subplot mass concent 15min
        ax3=bottom_axes[1]
        ax3.plot(dataframe_15min_mass.index,
                 dataframe_15min_mass['Cn_mass'], label=lab_15min, color='black')
        # plt.ylim(-20, 40) #the maximum is around 27m/s
        #ax3.set_ylabel(' Mass conc.(μgm⁻³)', fontsize=18)
        ax3.set_yscale('log')
        # ax1.set_ylim(bottom=0, top = 1200)
        ax3.tick_params(axis='both', labelsize=25)
        ax3.grid(b=True, which='major', color='k', linestyle='-')
        ax3.grid(b=True, which='minor', color='grey', linestyle='--')
        # ax1.yaxis.set_minor_locator(AutoMinorLocator())

        # 8B7500
        colors_new_cmap = ['#00008B','#104E8B','#436EEE','#63B8FF','#76EEC6','#EEC900','#CD8162','#8B7500','#8B5A00', '#8B2323']
        b = []
        for i in colors_new_cmap:
            b.append(mpl.colors.to_hex(i))

        cmap2 = mpl.colors.LinearSegmentedColormap.from_list(
            'Custom cmap', b, 9)
        ax4 = ax3.twinx()
        CS = ax4.contourf(dataframe_15min_mass.index, diameters.diam_mean,
                          np.transpose(dataframe_15min_mass.iloc[:, 0:last_col]),
                          locator=ticker.LogLocator(), cmap=cmap2, alpha=0.5)
        if yaxis_log == True:
            ax4.set_yscale('log')
        p2 = ax4.get_position().get_points().flatten()
        ax_cbar1 = fig.add_axes([p2[0], 0.201, p2[2] - p2[0], 0.008])
        cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
        ax_cbar1.xaxis.set_ticks_position("top")
        ax_cbar1.tick_params(direction='out', length=1, pad=-0.02, labelsize=16)
        cbar.solids.set(alpha=0.8)
        if rel_conc == True:
            cbar.set_label('% Mass concent. per bin between 0.25-19.11µm (%)', fontsize=18, labelpad=-15, y=0.8)
        else:
            cbar.set_label('Mass concent. per bin between 0.25-19.11µm (μgm⁻³)', fontsize=18, labelpad=-15, y=0.8)
        ax4.set_ylabel('$\mathregular{D_i}$ (μm)', fontsize=25)
        ax4.set_ylim(0.26417,diameters.diam_mean.max())
        ax4.tick_params(axis='both',length=8, labelsize=25)
        ax4.tick_params(axis='both',which='minor', length=5, labelsize=25)
        leg1 = ax3.legend(frameon=False, fontsize=24, markerscale=2, loc='best')
        leg1.set_zorder(20)
        ax3.set_zorder(ax4.get_zorder() + 1)
        ax3.patch.set_visible(False)
        ax3.set_xlim(dataframe_15min_mass.index[0], dataframe_15min_mass.index[len(dataframe_15min_mass.index) - 1])
        ax3.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
        ax3.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
        ax3.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
        for index, label in enumerate(ax3.xaxis.get_ticklabels()):
            if index %2 != 0:
                label.set_visible(False)

        fig.text(0.081,0.783,'Temperature (°C)', fontsize=25, rotation=90)
        fig.text(0.07,0.88,'(a)', fontsize=25)
        fig.text(0.081,0.672,'Temperature (°C)', fontsize=25, rotation=90)
        fig.text(0.07,0.769,'(b)', fontsize=25)
        fig.text(0.081,0.573,'Pressure (hPa)', fontsize=25, rotation=90)
        fig.text(0.07,0.658,'(c)', fontsize=25)
        fig.text(0.081,0.469,'Wind (ms⁻¹)', fontsize=25, rotation=90)
        fig.text(0.07,0.547,'(d)', fontsize=25)
        fig.text(0.081,0.350,'Wind Dir. (°)', fontsize=25,rotation=90)
        fig.text(0.07,0.438,'(e)', fontsize=25)
        fig.text(0.081,0.245,' C$_{l}^n$ (# m⁻³)', fontsize=25,rotation=90)
        fig.text(0.07,0.32,'(f)', fontsize=25)
        fig.text(0.081,0.13,' C$_{l}^m$ (μgm⁻³)', fontsize=25,rotation=90)
        fig.text(0.07,0.20,'(g)', fontsize=25)
        fig.tight_layout()
        #fig.set_size_inches(21,23)
        fig.set_size_inches(24, 31)
        name ='/fig02_thesis.png'
        fig.savefig(path_folder+name,bbox_inches='tight',dpi=150)


    if fig02==True:
        plot_fig02(u_star_law,t_avg15min, t005_avg15min, rh005_avg15min, wspd_avg15min, sdir_avg15min, psd_dataframe_lower,
                               psd_dataframe_lower_mass, diameters, 'log_mean', '15min_avg', 2, True, False, path_folder)

    #statistics first figure
    #t=(t_avg15min.resample('D')['t02'].agg(['min', 'max'])).mean()
    #wind=(wspd_avg15min.resample('D')['wspd02'].agg(['min', 'max'])).mean()
    #dust_concent=psd_dataframe_lower.Cn.mean()
    #psd_dataframe_lower_mass.Cn_mass[psd_dataframe_lower_mass.Cn_mass > 10 ** 4].index.day


    def plot_fig01appendix(diameters,path_folder):
        def psd_relative(psd_dataframe_lower, psd_dataframe_lower_mass):
            # psd_dataframe_lower must contain a column called "Cn" with the total amount of particles
            # psd_dataframe_lower_mass must contain a column called "Cn_mass" with the total amount of particles
            psd_dataframe_lower_relative = []
            for idx, i in enumerate(psd_dataframe_lower.index):
                print(i, idx)
                psd_dataframe_lower_relative.append(((psd_dataframe_lower.loc[i]).iloc[0:-1]).apply(
                    lambda x: x * 100 / (psd_dataframe_lower.Cn.iloc[idx])))

            psd_dataframe_lower_relative = pd.DataFrame(psd_dataframe_lower_relative)
            #We add a column with the total number of Cn for each timestep
            psd_dataframe_lower_relative['Cn'] = psd_dataframe_lower.Cn

            psd_dataframe_lower_mass_relative = []
            for idx, i in enumerate(psd_dataframe_lower_mass.index):
                print(i, idx)
                psd_dataframe_lower_mass_relative.append(((psd_dataframe_lower_mass.loc[i]).iloc[0:-1]).apply(
                    lambda x: x * 100 / (psd_dataframe_lower_mass.Cn_mass.iloc[idx])))

            psd_dataframe_lower_mass_relative = pd.DataFrame(psd_dataframe_lower_mass_relative)
            #We add a column with the total number of Cn for each timestep
            psd_dataframe_lower_mass_relative['Cn_mass'] = psd_dataframe_lower_mass.Cn_mass

            return psd_dataframe_lower_relative, psd_dataframe_lower_mass_relative

        def plot_total_nb_15min(dataframe_15min, dataframe_15min_mass, diameters, type_mean_diam, lab_15min, title, x,
                                yaxis_log, rel_conc, path_folder, name_png):
            """This function allows to create a plot of the PSD during a time series"""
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
            hours, dateFmt, xlocator = type_plot(x)

            # yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
            # rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes
            mean_log_diam = np.sqrt(diameters.diam_min * diameters.diam_max)

            if type_mean_diam == 'log_mean':
                diameters.diam_mean = mean_log_diam

            last_col = dataframe_15min.shape[1] - 1

            fig, ((ax1, ax3)) = plt.subplots(nrows=2, ncols=1, sharex='col', sharey=False,
                                             gridspec_kw={'hspace': 0.2, 'wspace': 0.3})
            # Subplot total number particles
            ax1.plot(dataframe_15min.index,
                     dataframe_15min['Cn'], label=lab_15min, color='black')
            # ax1.scatter(dataframe_15min.index,
            # dataframe_15min['Cn'], color='black')
            # plt.ylim(-20, 40) #the maximum is around 27m/s
            ax1.set_ylabel('N$_{(0.25-19.11)µm}$ (# m⁻³)', fontsize=18)
            # ax1.set_ylabel(' Number conc. 0.20-17.78µm (# m⁻³)',fontsize=18)
            if yaxis_log == True:
                ax1.set_yscale('log')
            # ax1.set_ylim(bottom=10, top = 10**9)
            ax1.tick_params(axis='both', labelsize=18)
            plt.rc('ytick', labelsize=16)
            plt.rc('xtick', labelsize=16)
            ax1.grid(b=True, which='major', color='k', linestyle='-')
            ax1.grid(b=True, which='minor', color='grey', linestyle='--')
            # ax1.yaxis.set_minor_locator(AutoMinorLocator())
            # n = np.linspace(1, 8, 8)
            # levels=np.power(10,n)
            colors_new_cmap = ['#00008B', '#104E8B', '#436EEE', '#63B8FF', '#76EEC6', '#EEC900', '#CD8162', '#8B5A00',
                               '#8B2323']
            b = []
            for i in colors_new_cmap:
                b.append(mpl.colors.to_hex(i))

            cmap = mpl.colors.LinearSegmentedColormap.from_list(
                'Custom cmap', b, 8)
            ax2 = ax1.twinx()
            CS = ax2.contourf(dataframe_15min.index, diameters.diam_mean,
                              np.transpose(dataframe_15min.iloc[:, 0:last_col]),
                              locator=ticker.LogLocator(), cmap=cmap, alpha=0.5)
            if yaxis_log == True:
                ax2.set_yscale('log')
            p2 = ax2.get_position().get_points().flatten()
            ax_cbar1 = fig.add_axes([p2[0], 0.884, p2[2] - p2[0], 0.018])
            cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
            ax_cbar1.xaxis.set_ticks_position("top")
            ax_cbar1.tick_params(direction='out', length=2, pad=0, labelsize=14)
            if rel_conc == True:
                cbar.set_label('% Nb. concent. per bin between 0.25-19.11µm (%)', fontsize=13, labelpad=-10, y=0.8)
            else:
                cbar.set_label('Nb. concent. per bin between 0.25-19.11µm (# m⁻³)', fontsize=13, labelpad=-10, y=0.8)
                # cbar.set_label('Number conc. 0.39-42µm (# m⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
            ax2.set_ylabel('$\mathregular{D_i}$ (μm)', fontsize=18)
            ax2.set_ylim(0.26417, diameters.diam_mean.max())
            leg1 = ax1.legend(frameon=False, fontsize=18, markerscale=2, loc='best')
            leg1.set_zorder(20)
            ax1.set_zorder(ax2.get_zorder() + 1)
            ax1.patch.set_visible(False)

            # ax2.add_artist(leg1)
            # leg1.remove()
            ax1.set_xlim(dataframe_15min.index[0], dataframe_15min.index[len(dataframe_15min.index) - 1])
            # ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
            ax1.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
            ax1.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

            # Subplot mass concent 15min
            ax3.plot(dataframe_15min_mass.index,
                     dataframe_15min_mass['Cn_mass'], label=lab_15min, color='black')
            # ax3.scatter(dataframe_15min_mass.index,
            # dataframe_15min_mass['Cn_mass'], color='black')
            # plt.ylim(-20, 40) #the maximum is around 27m/s
            ax3.set_ylabel('M$_{(0.25-19.11)µm}$ (μgm⁻³)', fontsize=18)
            if yaxis_log == True:
                ax3.set_yscale('log')
            # ax3.set_ylim(bottom=10**-4, top = 7*10**5)
            ax3.tick_params(axis='both', labelsize=18)
            plt.rc('ytick', labelsize=16)
            plt.rc('xtick', labelsize=16)
            ax3.grid(b=True, which='major', color='k', linestyle='-')
            ax3.grid(b=True, which='minor', color='grey', linestyle='--')
            # ax1.yaxis.set_minor_locator(AutoMinorLocator())
            # n = np.linspace(-4, 5, 10)
            # levels=np.power(10,n)
            ax4 = ax3.twinx()
            CS = ax4.contourf(dataframe_15min_mass.index, diameters.diam_mean,
                              np.transpose(dataframe_15min_mass.iloc[:, 0:last_col]),
                              locator=ticker.LogLocator(), cmap=cmap, alpha=0.5)
            if yaxis_log == True:
                ax4.set_yscale('log')
            p2 = ax4.get_position().get_points().flatten()
            ax_cbar1 = fig.add_axes([p2[0], 0.465, p2[2] - p2[0], 0.018])
            cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
            ax_cbar1.xaxis.set_ticks_position("top")
            ax_cbar1.tick_params(direction='out', length=2, pad=0, labelsize=14)
            if rel_conc == True:
                cbar.set_label('% Mass concent. per bin between 0.25-19.11µm (%)', fontsize=13, labelpad=-10, y=0.8)
            else:
                cbar.set_label('Mass concent. per bin between 0.25-19.11µm (μgm⁻³)', fontsize=13, labelpad=-10, y=0.8)
                # cbar.set_label('Mass conc. 0.39-42µm (μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
            ax4.set_ylabel('$\mathregular{D_i}$ (μm)', fontsize=18)
            ax4.set_ylim(0.26417, diameters.diam_mean.max())
            leg1 = ax3.legend(frameon=False, fontsize=18, markerscale=2, loc='best')
            leg1.set_zorder(20)
            ax3.set_zorder(ax4.get_zorder() + 1)
            ax3.patch.set_visible(False)
            ax3.set_xlim(dataframe_15min_mass.index[0], dataframe_15min_mass.index[len(dataframe_15min_mass.index) - 1])
            ax3.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
            ax3.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
            ax3.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
            if x == 2:
                for index, label in enumerate(ax3.xaxis.get_ticklabels()):
                    if index % 2 != 0:
                        label.set_visible(False)
            # ax3.tick_params(axis='x',rotation=30)
            fig.set_size_inches(20, 10)
            # fig.text(0.08, 0.5, ' Number conc. 0.20-17.78µm (# m⁻³)',fontsize=18,va='center', rotation='vertical',weight='bold')
            # fig.text(0.52, 0.5, ' Mass conc. 0.20-17.78µm (μgm⁻³)',fontsize=18, va='center', rotation='vertical',weight='bold')
            fig.suptitle(title, fontsize=25)
            fig.savefig(path_folder + name_png)

        # Relative number and mass lower fidas
        psd_dataframe_lower_rel, psd_dataframe_lower_mass_rel = psd_relative(psd_dataframe_lower,psd_dataframe_lower_mass)
        plot_total_nb_15min(psd_dataframe_lower_rel, psd_dataframe_lower_mass_rel,diameters,'log_mean', '15min_avg',
                            'FidasL concentrations', 2, True, True, path_folder,
                            'fig01_appendix')

    if fig01appendix==True:
        plot_fig01appendix(diameters, path_folder)

    def plot_fig03(lower_limit_PSD_bin,u_star_law,zeta_law,Q_avg15min,dataframe_15mi,dataframe_15min_mas,sandblasting_eff,diameters,type_mean_diam,lab_15min,x,yaxis_log,rel_conc, path_folder):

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
        hours, dateFmt, xlocator = type_plot(x)
        plt.rc('ytick', labelsize=25)
        plt.rc('xtick', labelsize=25)
        # yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
        # rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes
        mean_log_diam=np.sqrt(diameters.diam_min*diameters.diam_max)
        if type_mean_diam == 'log_mean':
            diameters.diam_mean = mean_log_diam

        last_col = dataframe_15mi.shape[1] - 1

        gs_top = plt.GridSpec(5, 1, hspace=0.07)
        gs_base = plt.GridSpec(5, 1,top=0.87, hspace=0.2)
        fig = plt.figure()
        ax_top = fig.add_subplot(gs_top[0, :])  # Need to create the first one to share...
        other_axes_top = [fig.add_subplot(gs_top[i, :], sharex=ax_top) for i in range(1, 3)]
        top_axes = [ax_top]+other_axes_top

        ax_bo = fig.add_subplot(gs_base[3, :])  # Need to create the first one to share...
        other_axes_bo = [fig.add_subplot(gs_base[i, :], sharex=ax_bo) for i in range(4, 5)]
        bottom_axes = [ax_bo] + other_axes_bo

        # Hide shared x-tick labels
        for ax in top_axes[:]:
            plt.setp(ax.get_xticklabels(), visible=False)
        for ax in bottom_axes[:-1]:
            plt.setp(ax.get_xticklabels(), visible=False)

        #Subplot friction velocity
        ax7=top_axes[0]
        ax7.plot(u_star_law.index, u_star_law['u_star_law'], color="black")
        ax7.scatter(u_star_law.index, u_star_law['u_star_law'],s=2, color='black')
        #ax7.set_ylabel('u* (ms⁻¹)', fontsize=18)
        ax7.set_ylim(bottom=0, top = 0.65)
        ax7.set_yticks(np.linspace(0,0.6,4))
        ax7.yaxis.set_minor_locator(AutoMinorLocator())
        ax7.grid(b=True, which='major', color='k', linestyle='-')
        ax7.grid(b=True, which='minor', color='grey', linestyle='--')
        ax7.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index)-1])
        ax7.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax7.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax7.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        ax7.tick_params(axis='x', labelsize=25)
        for index_lines in u_star_law[u_star_law.u_star_law>0.16].index:
            ax7.axvline(x=index_lines, color='grey',alpha=0.2)

        #Subplot zeta
        ax8=top_axes[1]
        ax8.plot(zeta_law.index, zeta_law['zeta_law'], color="black")
        ax8.scatter(zeta_law.index, zeta_law['zeta_law'],s=2, color='black')
        #ax8.set_ylabel('z/L', fontsize=18)
        ax8.set_ylim(bottom=-6, top = 2)
        ax8.set_yticks(np.linspace(-6,2,5))
        ax8.yaxis.set_minor_locator(AutoMinorLocator())
        ax8.grid(b=True, which='major', color='k', linestyle='-')
        ax8.grid(b=True, which='minor', color='grey', linestyle='--')
        ax8.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index)-1])
        ax8.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax8.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax8.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        ax8.tick_params(axis='x', labelsize=25)
        for index_lines in u_star_law[u_star_law.u_star_law>0.16].index:
            ax8.axvline(x=index_lines, color='grey',alpha=0.2)

        #Subplot Q
        ax9=top_axes[2]
        #ax9.plot(Q_avg15min.index, Q_avg15min.Q_santri5_bb, label='Santri5_bb', color=[0,0,0.5])
        #ax9.plot(Q_avg15min.index, Q_avg15min.Q_santri5_bf, label='Santri5_bf', color=[0.67, 1,0.3])
        #ax9.plot(Q_avg15min.index, Q_avg15min.Q_santri4_bb, label='Santri4_bb', color=[1,0.7,0]) #color=[0.5,0,0]
        ax9.plot(Q_avg15min.index, Q_avg15min.Q_santri4_bf*1000, label='Santri4_bf',color='black')
        ax9.scatter(Q_avg15min.index, Q_avg15min.Q_santri4_bf*1000, s=2,color='black')
        #ax9.set_ylabel('Saltation flux (kgm⁻¹s⁻¹)', fontsize=18)
        #ax1.set_ylim(bottom=0, top = 360)
        ax9.grid(b=True, which='major', color='k', linestyle='-')
        ax9.grid(b=True, which='minor', color='grey', linestyle='--')
        ax9.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index)-1])
        ax9.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax9.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax9.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        ax9.tick_params(axis='x', labelsize=25)
        ax9.set_yscale('log')
        #ax9.yaxis.set_minor_locator(AutoMinorLocator())
        ax9.tick_params(axis='y', which='minor')
        for index_lines in u_star_law[u_star_law.u_star_law>0.16].index:
            ax9.axvline(x=index_lines, color='grey',alpha=0.2)
        ax9.legend(framealpha=0.5, frameon=True, fontsize=24, markerscale=7, loc='best', ncol=4)

        # Subplot total number particles of diffusive flux
        dataframe_15min=copy.deepcopy(dataframe_15mi)
        dataframe_15min_mass = copy.deepcopy(dataframe_15min_mas)

        #We put nans in all the negative bins
        dataframe_15min[dataframe_15min<0]=np.nan
        dataframe_15min_mass[dataframe_15min_mass<0]=np.nan

        ax1=bottom_axes[0]
        ax1.plot(dataframe_15min.index,
                 dataframe_15min['Cn'], label=lab_15min, color='black')
        ax1.scatter(dataframe_15min.index,
                 dataframe_15min['Cn'], s=2, color='black')
        # plt.ylim(-20, 40) #the maximum is around 27m/s
        #ax1.set_ylabel(' Number conc.(# m⁻³)', fontsize=18)
        # ax1.set_ylabel(' Number conc. 0.20-17.78µm (# m⁻³)',fontsize=18)
        #ax1.set_yscale('log')
        # ax1.set_ylim(bottom=0, top = 1200)
        ax1.tick_params(axis='both', labelsize=18)
        plt.rc('ytick', labelsize=25)
        plt.rc('xtick', labelsize=25)
        ax1.grid(b=True, which='major', color='k', linestyle='-')
        ax1.grid(b=True, which='minor', color='grey', linestyle='--')
        ax1.set_yscale('log')
        # ax1.yaxis.set_minor_locator(AutoMinorLocator())
        #a = np.linspace(-800000, 2800000, 9)
       # a = np.linspace(-650000, 2600000, 6)

        colors_new_cmap = ['#00008B','#104E8B','#436EEE','#63B8FF','#76EEC6','#EEC900','#CD8162','#8B5A00', '#8B2323']
        b = []
        for i in colors_new_cmap:
            b.append(mpl.colors.to_hex(i))

        cmap = mpl.colors.LinearSegmentedColormap.from_list(
            'Custom cmap', b, 8)

        ax2 = ax1.twinx()
        CS = ax2.contourf(dataframe_15min.index, diameters.diam_mean, np.transpose(dataframe_15min.iloc[:, 0:last_col]),
                          locator=ticker.LogLocator(), cmap=cmap, alpha=0.5)
        if yaxis_log == True:
            ax2.set_yscale('log')

        p2 = ax2.get_position().get_points().flatten()
        ax_cbar1 = fig.add_axes([p2[0]+0.115, 0.402, p2[2] - p2[0]-0.115, 0.009])
        cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
        cbar.solids.set(alpha=0.7)
        ax_cbar1.xaxis.set_ticks_position("top")
        ax_cbar1.tick_params(direction='out', length=2, pad=0, labelsize=18)
        if rel_conc == True:
            cbar.set_label('% $\mathregular{F_n}$ per bin between 0.27-19.11µm (# m⁻²s⁻¹)', fontsize=18, labelpad=-17, y=0.8)
        else:
            cbar.set_label('$\mathregular{F_n}$ per bin between 0.27-19.11µm (# m⁻²s⁻¹)', fontsize=18, labelpad=-17, y=0.8)
        ax2.set_ylabel('$\mathregular{D_i}$ (μm)', fontsize=25)
        ax2.tick_params(axis='both',length=8, labelsize=25)
        ax2.tick_params(axis='both',which='minor', length=5, labelsize=25)
        ax2.set_ylim(0.31623, diameters.diam_mean.max())
        leg1 = ax1.legend(frameon=False, fontsize=24, markerscale=2, loc='best')
        leg1.set_zorder(20)
        ax1.set_zorder(ax2.get_zorder() + 1)
        ax1.patch.set_visible(False)
        ax1.tick_params(axis='y', labelsize=25)
        #ax1.set_yscale('log')
        #ax1.set_ylim(10**(-4),8*10**7)
        # ax2.add_artist(leg1)
        # leg1.remove()
        ax1.set_xlim(dataframe_15min.index[0], dataframe_15min.index[len(dataframe_15min.index) - 1])
        # ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax1.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
        ax1.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

        #dataframe_15min_masked=dataframe_15min.mask(dataframe_15min==0)
        #cm = ax2.pcolormesh(dataframe_15min.index, diameters.diam_mean, (dataframe_15min_masked.iloc[:, 0:last_col]).T, cmap=cmap,
        #                   norm=((dataframe_15min_masked.min()).min(),
        #                                (dataframe_15min_masked.max()).max()), shading='nearest')
        #cm = plt.pcolormesh(dataframe_15min.index, diameters.diam_mean, (dataframe_15min_masked.iloc[:, 0:last_col]).T,
        #                    cmap=cmap,
        #                    norm=LogNorm(10 ** 0, 10 ** 8, 9), shading='nearest')
        #cb = fig.colorbar(cm, ax=ax2)

        # Subplot mass concent 15min
        ax3=bottom_axes[1]
        ax3.plot(dataframe_15min_mass.index,
                 dataframe_15min_mass['Cn_mass'], label=lab_15min, color='black')
        ax3.scatter(dataframe_15min_mass.index,
                 dataframe_15min_mass['Cn_mass'], s=2, color='black')
        # plt.ylim(-20, 40) #the maximum is around 27m/s
        #ax3.set_ylabel(' Mass conc.(μgm⁻³)', fontsize=18)
        #ax3.set_yscale('log')
        # ax1.set_ylim(bottom=0, top = 1200)
        ax3.tick_params(axis='both', labelsize=18)
        plt.rc('ytick', labelsize=18)
        plt.rc('xtick', labelsize=18)
        ax3.grid(b=True, which='major', color='k', linestyle='-')
        # ax1.yaxis.set_minor_locator(AutoMinorLocator())
        ax3.grid(b=True, which='minor', color='grey', linestyle='--')
        ax4 = ax3.twinx()
        #a = np.linspace(-50, 350, 9)
        #colors_new_cmap = ["blue", "gold","lime", "green", "darkorange", "red", "brown", "grey"]
        #colors_new_cmap = ['#0000CD','#FFF68F','#66CDAA', '#EEEE00','#EEC900', '#CD8162', '#8B5A00',
        #                   '#8B2323','#CD919E']

        colors_new_cmap = ['#00008B','#104E8B','#436EEE','#63B8FF','#76EEC6','#EEC900','#CD8162','#8B5A00', '#8B2323']
        b = []
        for i in colors_new_cmap:
            b.append(mpl.colors.to_hex(i))

        cmap = mpl.colors.LinearSegmentedColormap.from_list(
            'Custom cmap', b, 8)

        CS = ax4.contourf(dataframe_15min_mass.index, diameters.diam_mean, np.transpose(dataframe_15min_mass.iloc[:, 0:last_col]),
                          locator=ticker.LogLocator(), cmap=cmap, alpha=0.5)
        ax3.set_yscale('log')
        if yaxis_log == True:
            ax4.set_yscale('log')
        p2 = ax4.get_position().get_points().flatten()
        ax_cbar1 = fig.add_axes([p2[0]+0.115, 0.245, p2[2] - p2[0]-0.115, 0.009])
        cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
        cbar.solids.set(alpha=0.7)
        ax_cbar1.xaxis.set_ticks_position("top")
        ax_cbar1.tick_params(direction='out', length=2, pad=0, labelsize=18)
        if rel_conc == True:
            cbar.set_label('% $\mathregular{F_m}$ per bin between 0.27-19.11µm (μgm⁻²s⁻¹)', fontsize=18, labelpad=-17, y=0.8)
        else:
            cbar.set_label('$\mathregular{F_m}$ per bin between 0.27-19.11µm (μgm⁻²s⁻¹)', fontsize=18, labelpad=-17, y=0.8)
        ax4.set_ylabel('$\mathregular{D_i}$ (μm)', fontsize=25)
        ax4.set_ylim(0.31623, diameters.diam_mean.max())
        leg1 = ax3.legend(frameon=False, fontsize=24, markerscale=2, loc='best')
        leg1.set_zorder(20)
        ax3.set_zorder(ax4.get_zorder() + 1)
        ax3.patch.set_visible(False)
        #ax3.set_yscale('log')
        #ax3.set_ylim(10**(-5),5000)
        ax3.set_xlim(dataframe_15min_mass.index[0], dataframe_15min_mass.index[len(dataframe_15min_mass.index) - 1])
        ax3.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
        ax3.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
        ax3.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
        for index, label in enumerate(ax3.xaxis.get_ticklabels()):
            if index %2 != 0:
                label.set_visible(False)
        ax3.tick_params(axis='x', labelsize=25)
        ax3.tick_params(axis='y', labelsize=25)
        ax4.tick_params(axis='both',length=8, labelsize=25)
        ax4.tick_params(axis='both',which='minor', length=5, labelsize=25)

        fig.text(0.072,0.79,'u$_{*}$ (ms⁻¹)', fontsize=25, rotation=90)
        fig.text(0.065,0.88,'(a)', fontsize=25)
        fig.text(0.065,0.72,'(b)', fontsize=25)
        fig.text(0.072,0.643,'z/L', fontsize=25,rotation=90)
        fig.text(0.065,0.57,'(c)', fontsize=25)
        fig.text(0.072,0.47,'Q (gm⁻¹s⁻¹)', fontsize=25,rotation=90)
        fig.text(0.065,0.40,'(d)', fontsize=25)
        fig.text(0.072,0.295,'$\mathregular{F_n}$ (# m⁻²s⁻¹)', fontsize=25,rotation=90)
        fig.text(0.065,0.24,'(e)', fontsize=25)
        fig.text(0.072,0.13,'$\mathregular{F_m}$ (μgm⁻²s⁻¹)', fontsize=25,rotation=90)
        fig.tight_layout()
        #fig.set_size_inches(21,23) #29.7
        fig.set_size_inches(24,31) #29.7
        name ='/fig03_thesis.png'
        fig.savefig(path_folder+name,bbox_inches='tight',dpi=300)

    if fig03==True:
        plot_fig03(lower_limit_PSD_bin,u_star_law, zeta_law, Q_avg15min, F_diffusive_nb,
                                                        F_diffusive_mass, sandblasting_eff, diameters, 'log_mean',
                                                        '15min_avg', 2, True, False, path_folder)

    #(F_diffusive_nb.Cn[u_star_law.u_star_law > 0.16]).max()
    #(F_diffusive_nb.Cn[u_star_law.u_star_law > 0.16]).mean()
    #F_diffusive_nb.Cn[F_diffusive_nb.Cn == (F_diffusive_nb.Cn[u_star_law.u_star_law > 0.16]).max()].index

    def plot_fig05(u_star_la, z0_la, Q_avg15min, sdir_avg15min):
        z0_law = copy.deepcopy(z0_la)
        u_star_law = copy.deepcopy(u_star_la)
        z0_law.z0_law.iloc[Q_avg15min.Q_santri4_bf.isna().to_numpy().nonzero()[0]] = np.nan
        u_star_law.u_star_law.iloc[Q_avg15min.Q_santri4_bf.isna().to_numpy().nonzero()[0]] = np.nan

        #We filter values of u*<0.15
        z0_law.z0_law[u_star_law.u_star_law<0.16] = np.nan
        u_star_law.u_star_law[u_star_law.u_star_law < 0.16] = np.nan

        z0_law_haboob6=z0_law.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
        sdir_avg15min_haboob6=sdir_avg15min.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
        z0_law_haboob4=z0_law.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
        sdir_avg15min_haboob4=sdir_avg15min.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
        u_star_law_haboob6=u_star_law.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
        u_star_law_haboob4=u_star_law.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']

        z0_law2 = copy.deepcopy(z0_law)
        u_star_law2 = copy.deepcopy(u_star_law)
        # u_star_law.u_star_law[z0_law.z0_law < 10**(-6)]=np.nan
        plt.rc('ytick', labelsize=15)
        plt.rc('xtick', labelsize=15)
        a = np.linspace(0, 360, 9)
        colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']

        #colors_new_cmap = ['#984ea3','cyan', 'lightseagreen', '#dede00', 'pink', '#e41a1c', 'maroon', '#999999']
        #colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
        #              'black']

        #colors_new_cmap = ['indigo','blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'black']
        #colors_new_cmap = ["maroon", "red", "orange", "yellow",
        #                   "chartreuse", "deepskyblue",
        #                   "blueviolet", "fuchsia"]
        b = []
        for i in colors_new_cmap:
            b.append(mpl.colors.to_hex(i))

        cmap = mpl.colors.LinearSegmentedColormap.from_list(
            'Custom cmap', b, len(a) - 1)

        norm = mpl.colors.BoundaryNorm(a, len(a) - 1)

        fig, ax1 = plt.subplots()
        #spec = plt.GridSpec(ncols=2, nrows=2, height_ratios=[1, 1], width_ratios=[0.5, 0.5], left=0.1,
        #                    right=0.95, top=0.98, bottom=0.03, hspace=0.05,
        #                    wspace=0.18)  # 6 columns evenly divides both 2 & 3

        #ax1 = fig.add_subplot(spec[0:2, 0])  # row 0 with axes spanning 2 cols on evens
        #ax2 = fig.add_subplot(spec[0, 1])
        #ax3 = fig.add_subplot(spec[1, 1])
        #plt.setp(ax2.get_xticklabels(), visible=False)
        sc = ax1.scatter(u_star_law.u_star_law, z0_law.z0_law, c=sdir_avg15min.sdir02, cmap=cmap, norm=norm, s=26,
                         edgecolors='none')
        sc = ax1.scatter(u_star_law_haboob4.u_star_law, z0_law_haboob4.z0_law, c=sdir_avg15min_haboob4.sdir02, cmap=cmap, norm=norm,marker='s', s=29,
                         edgecolors='black',label='Haboob 04/09')
        sc = ax1.scatter(u_star_law_haboob6.u_star_law, z0_law_haboob6.z0_law, c=sdir_avg15min_haboob6.sdir02, cmap=cmap, norm=norm,marker="^", s=41,
                         edgecolors='black',label='Haboob 06/09')
        ax1.set_yscale('log')
        # ax1.set_xscale('log')
        ax1.set_xlim(0.1, 0.7)
        #ax1.set_ylim(10 ** -7, 10 ** -2)
        ax1.set_ylim(10 ** -7, 10 ** -1)
        ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
        ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')
        ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
        ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
        ax1.minorticks_on()
        ax1.set_axisbelow(True)
        legend_elements = [Line2D([0], [0], linestyle='None', marker='s', color='black', label='Haboob 04/09',
                                  markerfacecolor='white', markersize=8),
                           Line2D([0], [0], linestyle='None', marker='^', color='black', label='Haboob 06/09',
                                  markerfacecolor='white', markersize=8)]
        ax1.legend(handles=legend_elements)
        # Adding the colorbar
        cbaxes = fig.add_axes([0.14, 1.02, 0.81, 0.01])
        axcb = fig.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
        axcb.ax.tick_params(labelsize=15)
        axcb.solids.set(alpha=1)
        # axcb.mappable.set_clim(-6,2)
        axcb.set_label('Wind direction 2m (°)', fontsize=17, labelpad=-49)

        # We delete nan values because if not we can't apply linear regression
        u_star_law.iloc[z0_law.z0_law.isna().to_numpy().nonzero()[0], :] = np.nan
        z0_law.iloc[u_star_law.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
        u_star_law = u_star_law.u_star_law.dropna()
        z0_law = z0_law.z0_law.dropna()

        # Fit y = B*x, no intercept
        res1 = sm.OLS(endog=z0_law, exog=u_star_law ** (2)).fit()
        slope=res1.params[0]

        print(res1.summary())
        #model = LinearRegression(fit_intercept=False).fit(np.array(u_star_law ** (2)).reshape((-1, 1)),
        #                                                  z0_law)
        #intercept = model.intercept_  # intercept
        #slope = (model.coef_).item()  # slope
        x = np.linspace(u_star_law.min(), u_star_law.max(), 1000000)
        # ax1.scatter(x, x ** (2) * slope, color='grey', s=1, alpha=0.6, zorder=0)
        # # ax1.plot(np.log10(Q_avg15min),fit[1]*np.log10(Q_avg15min)+fit[0], color='brown', linewidth=2)
        # print(slope)
        # #print(intercept)
        # # regression equations
        # ax1.text(0.28, 0.13, 'z$_{{0}}$=(%.2e/g)u$_*^2$, R$^2$=%.2f  ' % (slope * 9.81, res1.rsquared), transform=ax1.transAxes,
        #          color='grey',
        #          size=16,bbox=dict(facecolor='white', edgecolor='none'))
        ax1.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
        ax1.set_ylabel('z$_{0}$ (m)', fontsize=17)
        ax1.minorticks_on()

        #sc = ax2.scatter(u_star_law2.loc[(sdir_avg15min.sdir02 >= 225) & (sdir_avg15min.sdir02 <= 270)].u_star_law,
        #                 z0_law2.loc[(sdir_avg15min.sdir02 >= 225) & (sdir_avg15min.sdir02 <= 270)].z0_law, s=20,
        #                 color='#00EEEE', edgecolors='none')
        #ax2.set_yscale('log')
        # ax1.set_xscale('log')
        #ax2.set_xlim(0.1, 0.6)
        #ax2.set_ylim(10 ** -7, 10 ** -2)
        #ax2.yaxis.grid(which='minor', color='gray', linestyle='dashed')
        #ax2.xaxis.grid(which='minor', color='gray', linestyle='dashed')
        #ax2.yaxis.grid(which='major', color='black', linestyle='dashed')
        #ax2.xaxis.grid(which='major', color='black', linestyle='dashed')
        # ax2.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=15)
        #ax2.set_ylabel('z$_{0}$ (m)', fontsize=17)
        #ax2.minorticks_on()
        #ax2.set_axisbelow(True)
        # We delete nan values because if not we can't apply linear regression
        # We remove the diffusive_flux values in which total net diffusive flux in mass is negative
        u_star_law3 = copy.deepcopy(u_star_law2)
        z0_law3 = copy.deepcopy(z0_law2)
        u_star_law3 = u_star_law3.loc[(sdir_avg15min.sdir02 >= 225) & (sdir_avg15min.sdir02 <= 270)]
        z0_law3 = z0_law3.loc[(sdir_avg15min.sdir02 >= 225) & (sdir_avg15min.sdir02 <= 270)]
        u_star_law3.iloc[z0_law3.z0_law.isna().to_numpy().nonzero()[0], :] = np.nan
        z0_law3.iloc[u_star_law3.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
        u_star_law3 = u_star_law3.u_star_law.dropna()
        z0_law3 = z0_law3.z0_law.dropna()
        res1 = sm.OLS(endog=z0_law3, exog=u_star_law3 ** (2)).fit()
        slope=res1.params[0]
        print(res1.summary())
        #fit = np.polyfit(np.log(u_star_law3), np.log(z0_law3), 1)
        x = np.linspace(u_star_law3.min(), u_star_law3.max(), 1000000)

        #model = LinearRegression(fit_intercept=False).fit(np.array(u_star_law3 ** (2)).reshape((-1, 1)),
        #                                                  z0_law3)
        #intercept = model.intercept_  # intercept
        #slope = (model.coef_).item()  # slope
        # ax1.scatter(x, x ** (2) * slope, color='#00EEEE', s=1, alpha=0.6, zorder=0)
        # # ax1.plot(np.log10(Q_avg15min),fit[1]*np.log10(Q_avg15min)+fit[0], color='brown', linewidth=2)
        # print(slope)
        # #print(intercept)
        # # regression equations
        # ax1.text(0.28, 0.08, 'z$_{{0}}$=(%.2e/g)u$_*^2$ for wind dir. (225-270)°, R$^2$=%.2f' % (slope * 9.81,res1.rsquared), transform=ax1.transAxes,
        #          color='#00EEEE',
        #          size=16,bbox=dict(facecolor='white', edgecolor='none'))

        #sc = ax3.scatter(u_star_law2.loc[(sdir_avg15min.sdir02 >= 45) & (sdir_avg15min.sdir02 <= 90)].u_star_law,
        #                 z0_law2.loc[(sdir_avg15min.sdir02 >= 45) & (sdir_avg15min.sdir02 <= 90)].z0_law, s=20,
        #                 color='#EE6A50',
        #                 edgecolors='none')
        #ax3.set_yscale('log')
        # ax1.set_xscale('log')
        #ax3.set_xlim(0.1, 0.6)
        #ax3.set_ylim(10 ** -7, 10 ** -2)
        #ax3.yaxis.grid(which='minor', color='gray', linestyle='dashed')
        #ax3.xaxis.grid(which='minor', color='gray', linestyle='dashed')
        #ax3.yaxis.grid(which='major', color='black', linestyle='dashed')
        #ax3.xaxis.grid(which='major', color='black', linestyle='dashed')
        #ax3.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
        #ax3.set_ylabel('z$_{0}$ (m)', fontsize=17)
        #ax3.minorticks_on()
        #ax3.set_axisbelow(True)
        # We delete nan values because if not we can't apply linear regression
        # We remove the diffusive_flux values in which total net diffusive flux in mass is negative
        u_star_law4 = copy.deepcopy(u_star_law2)
        z0_law4 = copy.deepcopy(z0_law2)
        u_star_law4 = u_star_law4.loc[(sdir_avg15min.sdir02 >= 45) & (sdir_avg15min.sdir02 <= 90)]
        z0_law4 = z0_law4.loc[(sdir_avg15min.sdir02 >= 45) & (sdir_avg15min.sdir02 <= 90)]
        u_star_law4.iloc[z0_law4.z0_law.isna().to_numpy().nonzero()[0], :] = np.nan
        z0_law4.iloc[u_star_law4.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
        u_star_law4 = u_star_law4.u_star_law.dropna()
        z0_law4 = z0_law4.z0_law.dropna()
        res1 = sm.OLS(endog=z0_law4, exog=u_star_law4 ** (2)).fit()
        slope=res1.params[0]
        print(res1.summary())
        #fit = np.polyfit(np.log(u_star_law4), np.log(z0_law4), 1)
        x = np.linspace(u_star_law4.min(), u_star_law4.max(), 1000000)
        # ax1.scatter(x, x ** (2) * slope, color='#EE6A50', s=1, alpha=0.6, zorder=0)
        # ax1.text(0.28, 0.03, 'z$_{{0}}$=(%.2e/g)u$_*^2$ for wind dir. (45-90)°, R$^2$=%.2f' % (slope * 9.81,res1.rsquared), transform=ax1.transAxes,
        #          color='#EE6A50',
        #          size=16,bbox=dict(facecolor='white', edgecolor='none'))
        #ax1.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE6A50', s=1, alpha=0.6, zorder=0)
        # ax1.plot(np.log10(Q_avg15min),fit[1]*np.log10(Q_avg15min)+fit[0], color='brown', linewidth=2)
        #print(fit)
        # regression equations
        #ax1.text(0.9,0.7, 'z$_{{0}}$=(%.2e/g)u$_*^{%.2f}$' % ((np.exp(fit[1]) * 9.81), fit[0]),
        #         transform=ax1.transAxes,
        #         color='#EE6A50',
        #         size=15,bbox=dict(facecolor='white', edgecolor='none'))
        #model = LinearRegression(fit_intercept=False).fit(np.array(u_star_law4 ** (2)).reshape((-1, 1)),
        #                                                  z0_law4)
        #intercept = model.intercept_  # intercept
        #slope = (model.coef_).item()  # slope
        #ax3.scatter(x, x ** (2) * slope, color='grey', s=1, alpha=0.6, zorder=0)
        # ax1.plot(np.log10(Q_avg15min),fit[1]*np.log10(Q_avg15min)+fit[0], color='brown', linewidth=2)
        #print(slope)
        #print(intercept)
        # regression equations
        #ax3.text(1.20, 0.39, 'z$_{{0}}$=(%.2e/g)u$_*^2$' % (slope * 9.81), transform=ax1.transAxes,
        #         color='grey',
        #         size=15,bbox=dict(facecolor='white', edgecolor='none'))

        #fig.text(0.03, 0.962, 'a)', fontsize=18, fontweight='bold')
        #fig.text(0.5, 0.962, 'b)', fontsize=18, fontweight='bold')
        #fig.text(0.5, 0.48, 'c)', fontsize=18, fontweight='bold')

        fig.set_size_inches(7,6)
        fig.tight_layout()
        name = '/u_star_vs_z0_sdir_usingQ_highlihth_haboobs_filtering_u_star_below016.png'
        fig.savefig(path_folder + name, bbox_inches='tight', dpi=300)

    if fig05 is True:
        plot_fig05(u_star_law, z0_law, Q_avg15min, sdir_avg15min)

    def plot_new_z0_vs_u_star(z0_la, u_star_la):
        z0_law = copy.deepcopy(z0_la)
        u_star_law = copy.deepcopy(u_star_la)
        z0_law.z0_law.iloc[Q_avg15min.Q_santri4_bf.isna().to_numpy().nonzero()[0]] = np.nan
        u_star_law.u_star_law.iloc[Q_avg15min.Q_santri4_bf.isna().to_numpy().nonzero()[0]] = np.nan

        # We filter values of u*<0.16
        z0_law.z0_law[u_star_law.u_star_law < 0.20] = np.nan
        u_star_law.u_star_law[u_star_law.u_star_law < 0.20] = np.nan

        z0_law_haboob6 = z0_law.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
        sdir_avg15min_haboob6 = sdir_avg15min.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
        z0_law_haboob4 = z0_law.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
        sdir_avg15min_haboob4 = sdir_avg15min.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
        u_star_law_haboob6 = u_star_law.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
        u_star_law_haboob4 = u_star_law.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
        g = 9.8

        # u_star_law.u_star_law[z0_law.z0_law < 10**(-6)]=np.nan
        plt.rc('ytick', labelsize=17)
        plt.rc('xtick', labelsize=17)
        a = np.linspace(0, 360, 9)
        colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']

        b = []
        for i in colors_new_cmap:
            b.append(mpl.colors.to_hex(i))

        cmap = mpl.colors.LinearSegmentedColormap.from_list(
            'Custom cmap', b, len(a) - 1)

        norm = mpl.colors.BoundaryNorm(a, len(a) - 1)

        fig, axes = plt.subplots(1, 2)
        sc = axes[0].scatter(u_star_law.u_star_law ** 2, g * z0_law.z0_law, c=sdir_avg15min.sdir02, cmap=cmap,
                             norm=norm,
                             s=38,
                             edgecolors='none')
        sc = axes[0].scatter(u_star_law_haboob4.u_star_law ** 2, g * z0_law_haboob4.z0_law,
                             c=sdir_avg15min_haboob4.sdir02,
                             cmap=cmap, norm=norm, marker='s', s=39,
                             edgecolors='black', label='Haboob 04/09')
        sc = axes[0].scatter(u_star_law_haboob6.u_star_law ** 2, g * z0_law_haboob6.z0_law,
                             c=sdir_avg15min_haboob6.sdir02,
                             cmap=cmap, norm=norm, marker="^", s=74,
                             edgecolors='black', label='Haboob 06/09')
        axes[0].set_yscale('log')
        axes[0].set_xscale('log')
        axes[0].set_xlim(0.01, 0.6)
        axes[0].yaxis.grid(which='minor', color='gray', linestyle='dashed')
        axes[0].xaxis.grid(which='minor', color='gray', linestyle='dashed')
        axes[0].yaxis.grid(which='major', color='black', linestyle='dashed')
        axes[0].xaxis.grid(which='major', color='black', linestyle='dashed')
        axes[0].minorticks_on()
        axes[0].set_axisbelow(True)
        legend_elements = [Line2D([0], [0], linestyle='None', marker='s', color='black', label='Haboob 04/09',
                                  markerfacecolor='white', markersize=8),
                           Line2D([0], [0], linestyle='None', marker='^', color='black', label='Haboob 06/09',
                                  markerfacecolor='white', markersize=8)]
        axes[0].legend(handles=legend_elements,fontsize=14 )
        # Adding the colorbar
        # cbaxes = fig.add_axes([0.12, 1.01, 0.83, 0.01])
        # axcb = fig.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
        # axcb.ax.tick_params(labelsize=15)
        # axcb.solids.set(alpha=1)
        # # axcb.mappable.set_clim(-6,2)
        # axcb.set_label('Wind direction 2m (°)', fontsize=17, labelpad=-49)

        # We delete nan values because if not we can't apply linear regression
        u_star_law.iloc[z0_law.z0_law.isna().to_numpy().nonzero()[0], :] = np.nan
        z0_law.iloc[u_star_law.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
        u_star_law2 = u_star_law.u_star_law.dropna()
        z0_law2 = z0_law.z0_law.dropna()

        # Fit y = B*x, no intercept
        res1 = sm.OLS(endog=z0_law2 * g, exog=u_star_law2 ** (2)).fit()
        slope = res1.params[0]

        print(res1.summary())
        # model = LinearRegression(fit_intercept=False).fit(np.array(u_star_law ** (2)).reshape((-1, 1)),
        #                                                  z0_law)
        # intercept = model.intercept_  # intercept
        # slope = (model.coef_).item()  # slope
        x = np.linspace((u_star_law2 ** 2).min(), (u_star_law2 ** 2).max(), 1000000)
        axes[0].scatter(x, x * slope, color='black', s=1, alpha=0.6, zorder=0)
        # ax1.plot(np.log10(Q_avg15min),fit[1]*np.log10(Q_avg15min)+fit[0], color='brown', linewidth=2)
        print(slope)
        # print(intercept)
        # regression equations
        axes[0].text(0.28, 0.10, 'z$_{{0}}$·g=(%.2e)u$_*^2$, R$^2$=%.2f  ' % (slope, res1.rsquared),
                     transform=axes[0].transAxes,
                     color='black',
                     size=16, bbox=dict(facecolor='white', edgecolor='none'))
        axes[0].set_xlabel('u$_{*}^{2}$ (m²s⁻²)', fontsize=17)
        axes[0].set_ylabel('z$_{0}$·g (m²s⁻²)', fontsize=17)
        axes[0].minorticks_on()

        # sc = ax2.scatter(u_star_law2.loc[(sdir_avg15min.sdir02 >= 225) & (sdir_avg15min.sdir02 <= 270)].u_star_law,
        #                 z0_law2.loc[(sdir_avg15min.sdir02 >= 225) & (sdir_avg15min.sdir02 <= 270)].z0_law, s=20,
        #                 color='#00EEEE', edgecolors='none')
        # ax2.set_yscale('log')
        # ax1.set_xscale('log')
        # ax2.set_xlim(0.1, 0.6)
        # ax2.set_ylim(10 ** -7, 10 ** -2)
        # ax2.yaxis.grid(which='minor', color='gray', linestyle='dashed')
        # ax2.xaxis.grid(which='minor', color='gray', linestyle='dashed')
        # ax2.yaxis.grid(which='major', color='black', linestyle='dashed')
        # ax2.xaxis.grid(which='major', color='black', linestyle='dashed')
        # ax2.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=15)
        # ax2.set_ylabel('z$_{0}$ (m)', fontsize=17)
        # ax2.minorticks_on()
        # ax2.set_axisbelow(True)
        # We delete nan values because if not we can't apply linear regression
        # We remove the diffusive_flux values in which total net diffusive flux in mass is negative
        u_star_law3 = copy.deepcopy(u_star_law)
        z0_law3 = copy.deepcopy(z0_law)
        u_star_law3 = u_star_law3.loc[(sdir_avg15min.sdir02 >= 225) & (sdir_avg15min.sdir02 <= 270)]
        z0_law3 = z0_law3.loc[(sdir_avg15min.sdir02 >= 225) & (sdir_avg15min.sdir02 <= 270)]
        u_star_law3.iloc[z0_law3.z0_law.isna().to_numpy().nonzero()[0], :] = np.nan
        z0_law3.iloc[u_star_law3.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
        u_star_law3 = u_star_law3.u_star_law.dropna()
        z0_law3 = z0_law3.z0_law.dropna()
        res1 = sm.OLS(endog=z0_law3 * g, exog=u_star_law3 ** (2)).fit()
        slope = res1.params[0]
        print(res1.summary())
        # fit = np.polyfit(np.log(u_star_law3), np.log(z0_law3), 1)
        x = np.linspace((u_star_law3 ** 2).min(), (u_star_law3 ** 2).max(), 1000000)

        # model = LinearRegression(fit_intercept=False).fit(np.array(u_star_law3 ** (2)).reshape((-1, 1)),
        #                                                  z0_law3)
        # intercept = model.intercept_  # intercept
        # slope = (model.coef_).item()  # slope
        axes[0].scatter(x, x * slope, color='#00EEEE', s=1, alpha=0.6, zorder=15)
        # ax1.plot(np.log10(Q_avg15min),fit[1]*np.log10(Q_avg15min)+fit[0], color='brown', linewidth=2)
        print(slope)
        # print(intercept)
        # regression equations
        axes[0].text(0.28, 0.06,
                     'z$_{{0}}·g$=(%.2e)u$_*^2$ for wind dir. (225-270)°, R$^2$=%.2f' % (slope, res1.rsquared),
                     transform=axes[0].transAxes,
                     color='#00EEEE',
                     size=16, bbox=dict(facecolor='white', edgecolor='none'))

        # sc = ax3.scatter(u_star_law2.loc[(sdir_avg15min.sdir02 >= 45) & (sdir_avg15min.sdir02 <= 90)].u_star_law,
        #                 z0_law2.loc[(sdir_avg15min.sdir02 >= 45) & (sdir_avg15min.sdir02 <= 90)].z0_law, s=20,
        #                 color='#EE6A50',
        #                 edgecolors='none')
        # ax3.set_yscale('log')
        # ax1.set_xscale('log')
        # ax3.set_xlim(0.1, 0.6)
        # ax3.set_ylim(10 ** -7, 10 ** -2)
        # ax3.yaxis.grid(which='minor', color='gray', linestyle='dashed')
        # ax3.xaxis.grid(which='minor', color='gray', linestyle='dashed')
        # ax3.yaxis.grid(which='major', color='black', linestyle='dashed')
        # ax3.xaxis.grid(which='major', color='black', linestyle='dashed')
        # ax3.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
        # ax3.set_ylabel('z$_{0}$ (m)', fontsize=17)
        # ax3.minorticks_on()
        # ax3.set_axisbelow(True)
        # We delete nan values because if not we can't apply linear regression
        # We remove the diffusive_flux values in which total net diffusive flux in mass is negative
        u_star_law4 = copy.deepcopy(u_star_law)
        z0_law4 = copy.deepcopy(z0_law)
        u_star_law4 = u_star_law4.loc[(sdir_avg15min.sdir02 >= 45) & (sdir_avg15min.sdir02 <= 90)]
        z0_law4 = z0_law4.loc[(sdir_avg15min.sdir02 >= 45) & (sdir_avg15min.sdir02 <= 90)]
        u_star_law4.iloc[z0_law4.z0_law.isna().to_numpy().nonzero()[0], :] = np.nan
        z0_law4.iloc[u_star_law4.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
        u_star_law4 = u_star_law4.u_star_law.dropna()
        z0_law4 = z0_law4.z0_law.dropna()
        res1 = sm.OLS(endog=z0_law4 * g, exog=u_star_law4 ** (2)).fit()
        slope = res1.params[0]
        print(res1.summary())
        # fit = np.polyfit(np.log(u_star_law4), np.log(z0_law4), 1)
        x = np.linspace((u_star_law4 ** 2).min(), (u_star_law4 ** 2).max(), 1000000)
        axes[0].scatter(x, x * slope, color='#EE6A50', s=1, alpha=0.6, zorder=0)
        axes[0].text(0.28, 0.02,
                     'z$_{{0}}·g$=(%.2e)u$_*^2$ for wind dir. (45-90)°, R$^2$=%.2f' % (slope, res1.rsquared),
                     transform=axes[0].transAxes,
                     color='#EE6A50',
                     size=16, bbox=dict(facecolor='white', edgecolor='none'))
        # ax1.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE6A50', s=1, alpha=0.6, zorder=0)
        # ax1.plot(np.log10(Q_avg15min),fit[1]*np.log10(Q_avg15min)+fit[0], color='brown', linewidth=2)
        # print(fit)
        # regression equations
        # ax1.text(0.9,0.7, 'z$_{{0}}$=(%.2e/g)u$_*^{%.2f}$' % ((np.exp(fit[1]) * 9.81), fit[0]),
        #         transform=ax1.transAxes,
        #         color='#EE6A50',
        #         size=15,bbox=dict(facecolor='white', edgecolor='none'))
        # model = LinearRegression(fit_intercept=False).fit(np.array(u_star_law4 ** (2)).reshape((-1, 1)),
        #                                                  z0_law4)
        # intercept = model.intercept_  # intercept
        # slope = (model.coef_).item()  # slope
        # ax3.scatter(x, x ** (2) * slope, color='grey', s=1, alpha=0.6, zorder=0)
        # ax1.plot(np.log10(Q_avg15min),fit[1]*np.log10(Q_avg15min)+fit[0], color='brown', linewidth=2)
        # print(slope)
        # print(intercept)
        # regression equations
        # ax3.text(1.20, 0.39, 'z$_{{0}}$=(%.2e/g)u$_*^2$' % (slope * 9.81), transform=ax1.transAxes,
        #         color='grey',
        #         size=15,bbox=dict(facecolor='white', edgecolor='none'))

        # fig.text(0.03, 0.962, 'a)', fontsize=18, fontweight='bold')
        # fig.text(0.5, 0.962, 'b)', fontsize=18, fontweight='bold')
        # fig.text(0.5, 0.48, 'c)', fontsize=18, fontweight='bold')
        axes[0].set_ylim(1 * 10 ** (-7), 3 * 10 ** (-1))
        # fig.set_size_inches(10,9)
        # fig.tight_layout()
        # name = '/u_star_vs_z0_multiplied_g_sdir_usingQ_highlihth_haboobs_filtering_u_star_below015.png'
        # fig.savefig(path_folder + name, bbox_inches='tight', dpi=300)

        z0_law = copy.deepcopy(z0_la)
        u_star_law = copy.deepcopy(u_star_la)
        z0_law.z0_law.iloc[Q_avg15min.Q_santri4_bf.isna().to_numpy().nonzero()[0]] = np.nan
        u_star_law.u_star_law.iloc[Q_avg15min.Q_santri4_bf.isna().to_numpy().nonzero()[0]] = np.nan

        # We filter values of u*<0.15
        z0_law.z0_law[u_star_law.u_star_law < 0.20] = np.nan
        u_star_law.u_star_law[u_star_law.u_star_law < 0.20] = np.nan

        # We filter values of z0<2*D50/30
        # D50=0.13mm=.00013
        D50 = 2 * 0.00013 / 30
        z0_law.z0_law[z0_law.z0_law < D50] = np.nan
        u_star_law.u_star_law[z0_law.z0_law < D50] = np.nan

        z0_law_haboob6 = z0_law.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
        sdir_avg15min_haboob6 = sdir_avg15min.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
        z0_law_haboob4 = z0_law.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
        sdir_avg15min_haboob4 = sdir_avg15min.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
        u_star_law_haboob6 = u_star_law.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
        u_star_law_haboob4 = u_star_law.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
        g = 9.8
        u_star_th = 0.16
        # u_star_law.u_star_law[z0_law.z0_law < 10**(-6)]=np.nan
        plt.rc('ytick', labelsize=15)
        plt.rc('xtick', labelsize=15)
        a = np.linspace(0, 360, 9)
        colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']

        # fig, ax1 = plt.subplots()

        sc = axes[1].scatter((u_star_law.u_star_law - u_star_th) ** 2, g * (z0_law.z0_law - D50),
                             c=sdir_avg15min.sdir02,
                             cmap=cmap, norm=norm, s=38,
                             edgecolors='none')
        sc = axes[1].scatter((u_star_law_haboob4.u_star_law - u_star_th) ** 2, g * (z0_law_haboob4.z0_law - D50),
                             c=sdir_avg15min_haboob4.sdir02, cmap=cmap, norm=norm, marker='s', s=39,
                             edgecolors='black', label='Haboob 04/09')
        sc = axes[1].scatter((u_star_law_haboob6.u_star_law - u_star_th) ** 2, g * (z0_law_haboob6.z0_law - D50),
                             c=sdir_avg15min_haboob6.sdir02, cmap=cmap, norm=norm, marker="^", s=74,
                             edgecolors='black', label='Haboob 06/09')
        axes[1].set_yscale('log')
        axes[1].set_xscale('log')
        axes[1].set_ylim(1 * 10 ** (-7), 3 * 10 ** (-1))
        axes[1].set_xlim(8 * 10 ** (-7), 3 * 10 ** (-1))
        axes[1].yaxis.grid(which='minor', color='gray', linestyle='dashed')
        axes[1].xaxis.grid(which='minor', color='gray', linestyle='dashed')
        axes[1].yaxis.grid(which='major', color='black', linestyle='dashed')
        axes[1].xaxis.grid(which='major', color='black', linestyle='dashed')
        axes[1].minorticks_on()
        axes[1].set_axisbelow(True)
        legend_elements = [Line2D([0], [0], linestyle='None', marker='s', color='black', label='Haboob 04/09',
                                  markerfacecolor='white', markersize=8),
                           Line2D([0], [0], linestyle='None', marker='^', color='black', label='Haboob 06/09',
                                  markerfacecolor='white', markersize=8)]
        axes[1].legend(handles=legend_elements,fontsize=14)
        # Adding the colorbar
        # cbaxes = fig.add_axes([0.12, 1.02, 0.83, 0.01])
        # axcb = fig.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
        # axcb.ax.tick_params(labelsize=15)
        # axcb.solids.set(alpha=1)
        # axcb.mappable.set_clim(-6,2)
        # axcb.set_label('Wind direction 2m (°)', fontsize=17, labelpad=-49)

        # We delete nan values because if not we can't apply linear regression
        u_star_law.iloc[z0_law.z0_law.isna().to_numpy().nonzero()[0], :] = np.nan
        z0_law.iloc[u_star_law.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
        u_star_law2 = u_star_law.u_star_law.dropna()
        z0_law2 = z0_law.z0_law.dropna()

        # Fit y = B*x, no intercept
        res1 = sm.OLS(endog=g * (z0_law2 - D50), exog=(u_star_law2 - u_star_th) ** 2).fit()
        slope = res1.params[0]

        print(res1.summary())
        x = np.linspace(((u_star_law2 - u_star_th) ** 2).min(), ((u_star_law2 - u_star_th) ** 2).max(), 1000000)
        axes[1].scatter(x, x * slope, color='black', s=1, alpha=0.6, zorder=0)
        # ax1.plot(np.log10(Q_avg15min),fit[1]*np.log10(Q_avg15min)+fit[0], color='brown', linewidth=2)
        print(slope)
        # print(intercept)
        # regression equations
        axes[1].text(0.008, 0.10,
                     '(z$_{0}-2D_{50}$/30)·g=(%.2e)(u$_*-u_{*th})^2$, R$^2$=%.2f  ' % (slope, res1.rsquared),
                     transform=axes[1].transAxes,
                     color='black',
                     size=16, bbox=dict(facecolor='white', edgecolor='none'))
        axes[1].set_xlabel('(u$_*-u_{*th})^2$ (m²s⁻²)', fontsize=17)
        axes[1].set_ylabel('(z$_{0}-2D_{50}$/30)·g (m²s⁻²)', fontsize=17)
        axes[1].minorticks_on()

        # We delete nan values because if not we can't apply linear regression
        # We remove the diffusive_flux values in which total net diffusive flux in mass is negative
        u_star_law3 = copy.deepcopy(u_star_law)
        z0_law3 = copy.deepcopy(z0_law)
        u_star_law3 = u_star_law3.loc[(sdir_avg15min.sdir02 >= 225) & (sdir_avg15min.sdir02 <= 270)]
        z0_law3 = z0_law3.loc[(sdir_avg15min.sdir02 >= 225) & (sdir_avg15min.sdir02 <= 270)]
        u_star_law3.iloc[z0_law3.z0_law.isna().to_numpy().nonzero()[0], :] = np.nan
        z0_law3.iloc[u_star_law3.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
        u_star_law3 = u_star_law3.u_star_law.dropna()
        z0_law3 = z0_law3.z0_law.dropna()
        res1 = sm.OLS(endog=g * (z0_law3 - D50), exog=(u_star_law3 - u_star_th) ** 2).fit()
        slope = res1.params[0]
        print(res1.summary())
        # fit = np.polyfit(np.log(u_star_law3), np.log(z0_law3), 1)
        x = np.linspace(((u_star_law3 - u_star_th) ** 2).min(), ((u_star_law3 - u_star_th) ** 2).max(), 1000000)
        axes[1].scatter(x, x * slope, color='#00EEEE', s=1, alpha=0.6, zorder=0)
        # ax1.plot(np.log10(Q_avg15min),fit[1]*np.log10(Q_avg15min)+fit[0], color='brown', linewidth=2)
        print(slope)
        # print(intercept)
        # regression equations
        axes[1].text(0.008, 0.06,
                     '(z$_{0}-2D_{50}$/30)·g=(%.2e)(u$_*-u_{*th})^2$ for wind dir. (225-270)°, R$^2$=%.2f' % (
                         slope, res1.rsquared), transform=axes[1].transAxes,
                     color='#00EEEE',
                     size=16, bbox=dict(facecolor='white', edgecolor='none'))
        # We delete nan values because if not we can't apply linear regression
        # We remove the diffusive_flux values in which total net diffusive flux in mass is negative
        u_star_law4 = copy.deepcopy(u_star_law)
        z0_law4 = copy.deepcopy(z0_law)
        u_star_law4 = u_star_law4.loc[(sdir_avg15min.sdir02 >= 45) & (sdir_avg15min.sdir02 <= 90)]
        z0_law4 = z0_law4.loc[(sdir_avg15min.sdir02 >= 45) & (sdir_avg15min.sdir02 <= 90)]
        u_star_law4.iloc[z0_law4.z0_law.isna().to_numpy().nonzero()[0], :] = np.nan
        z0_law4.iloc[u_star_law4.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
        u_star_law4 = u_star_law4.u_star_law.dropna()
        z0_law4 = z0_law4.z0_law.dropna()
        res1 = sm.OLS(endog=g * (z0_law4 - D50), exog=(u_star_law4 - u_star_th) ** 2).fit()
        slope = res1.params[0]
        print(res1.summary())
        # fit = np.polyfit(np.log(u_star_law4), np.log(z0_law4), 1)
        x = np.linspace(((u_star_law4 - u_star_th) ** 2).min(), ((u_star_law4 - u_star_th) ** 2).max(), 1000000)
        axes[1].scatter(x, x * slope, color='#EE6A50', s=1, alpha=0.6, zorder=0)
        axes[1].text(0.008, 0.02, '(z$_{0}-2D_{50}$/30)·g=(%.2e)(u$_*-u_{*th})^2$ for wind dir. (45-90)°, R$^2$=%.2f' % (
            slope, res1.rsquared), transform=axes[1].transAxes,
                     color='#EE6A50',
                     size=16, bbox=dict(facecolor='white', edgecolor='none'))
        # ax1.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE6A50', s=1, alpha=0.6, zorder=0)
        # ax1.plot(np.log10(Q_avg15min),fit[1]*np.log10(Q_avg15min)+fit[0], color='brown', linewidth=2)
        # print(fit)
        # regression equations
        # ax1.text(0.9,0.7, 'z$_{{0}}$=(%.2e/g)u$_*^{%.2f}$' % ((np.exp(fit[1]) * 9.81), fit[0]),
        #         transform=ax1.transAxes,
        #         color='#EE6A50',
        #         size=15,bbox=dict(facecolor='white', edgecolor='none'))
        # model = LinearRegression(fit_intercept=False).fit(np.array(u_star_law4 ** (2)).reshape((-1, 1)),
        #                                                  z0_law4)
        # intercept = model.intercept_  # intercept
        # slope = (model.coef_).item()  # slope
        # ax3.scatter(x, x ** (2) * slope, color='grey', s=1, alpha=0.6, zorder=0)
        # ax1.plot(np.log10(Q_avg15min),fit[1]*np.log10(Q_avg15min)+fit[0], color='brown', linewidth=2)
        # print(slope)
        # print(intercept)
        # regression equations
        # ax3.text(1.20, 0.39, 'z$_{{0}}$=(%.2e/g)u$_*^2$' % (slope * 9.81), transform=ax1.transAxes,
        #         color='grey',
        #         size=15,bbox=dict(facecolor='white', edgecolor='none'))

        # fig.text(0.03, 0.962, 'a)', fontsize=18, fontweight='bold')
        # fig.text(0.5, 0.962, 'b)', fontsize=18, fontweight='bold')
        # fig.text(0.5, 0.48, 'c)', fontsize=18, fontweight='bold')
        # Adding the colorbar
        cbaxes = fig.add_axes([0.05, 1.02, 0.9, 0.01])
        axcb = fig.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        # axcb.mappable.set_clim(-6,2)
        axcb.set_label('Wind direction 2m (°)', fontsize=17, labelpad=-44)
        fig.text(0.01, 0.97, '(a)', fontsize=18)
        fig.text(0.48, 0.97, '(b)', fontsize=18)
        fig.set_size_inches(21, 10)
        fig.tight_layout()
        name = '/u_star_vs_z0_including_sherman_filtering_u_star_below020.png'
        fig.savefig(path_folder + name, bbox_inches='tight', dpi=300)

    plot_new_z0_vs_u_star(z0_law, u_star_law)

    def plot_u_threshold(u_star_la, F_diffusive_n,F_diffusive_mas,Q_avg15mi):
        F_diffusive_mass = copy.deepcopy(F_diffusive_mas)
        F_diffusive_nb = copy.deepcopy(F_diffusive_n)
        # We remove the diffusive_flux values in which total net diffusive flux in mass and number is negative in integrated size bin resolution
        F_diffusive_mass.iloc[(np.where(F_diffusive_nb.Cn < 0))[0]] = np.nan
        F_diffusive_mass.iloc[(np.where(F_diffusive_mass.Cn_mass < 0))[0]] = np.nan
        u_star_law = copy.deepcopy(u_star_la)
        #We filter values of u*<0.1
        u_star_law.u_star_law[u_star_law.u_star_law < 0.1] = np.nan
        #We do the plots without haboobs
        # u_star_law.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']=np.nan
        # u_star_law.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] = np.nan
        # F_diffusive_mass.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']=np.nan
        # F_diffusive_mass.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']= np.nan

        # We also select only the timesteps in which all the bins above the anthropogenic mode are positive
        F_diffusive_nb.loc[
            F_diffusive_mass[(F_diffusive_mass.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
        F_diffusive_mass.loc[
            F_diffusive_nb[(F_diffusive_nb.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
        # we filter the rest of the negative values
        F_diffusive_nb.loc[
            F_diffusive_nb[(F_diffusive_nb.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
        F_diffusive_mass.loc[
            F_diffusive_mass[(F_diffusive_mass.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
        Q_avg15min = copy.deepcopy(Q_avg15mi)

        rho_air = open_datalogger_netcdf(
            path=common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/air_density/rho.nc', Freq='1S',
            dat_nb=1)
        rho_air = rho_air.replace(-9999, np.nan)
        rho_air_avg15min = rho_air.resample('15min', label='right').mean()  # from 00:00:00.00 to 00:14:59.98
        rho_air_avg15min = rho_air_avg15min.loc[u_star_law.index[0]:u_star_law.index[-1]]
        F_diffusive_mass.iloc[Q_avg15min.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
        Q_avg15min.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
        u_star_law.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
        rho_air_avg15min.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
        thau=(u_star_law.u_star_law**2*rho_air_avg15min.rho005)
        Q_avg15min.iloc[u_star_law.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
        thau[Q_avg15min.Q_santri4_bf.isna().to_numpy().nonzero()[0]] = np.nan


        xData = u_star_law.u_star_law.dropna()
        yData = Q_avg15min.Q_santri4_bf.dropna()

        def func(x, c, thau_it):
            return c*x*(x**2*rho_air_avg15min.rho005.mean()-thau_it)

        # # # function for genetic algorithm to minimize (sum of squared error)
        #  def sumOfSquaredError(parameterTuple):
        #      warnings.filterwarnings("ignore")  # do not print warnings by genetic algorithm
        #      val = func(xData, *parameterTuple)
        #      return np.sum((yData - val) ** 2.0)
        #
        #  def generate_Initial_Parameters():
        #      # min and max used for bounds
        #      maxX = max(xData)
        #      minX = min(xData)
        #      maxY = max(yData)
        #      minY = min(yData)
        #
        #      parameterBounds = []
        #      parameterBounds.append([minX, maxX])  # search bounds for a
        #      parameterBounds.append([minX, maxX])  # search bounds for b
        #
        # #     # "seed" the numpy random number generator for repeatable results
        #      result = differential_evolution(sumOfSquaredError, parameterBounds, seed=3)
        #      return result.x
        # #
        # # # generate initial parameter values
        #  geneticParameters = generate_Initial_Parameters()

        # curve fit the test data
        fittedParameters, pcov = curve_fit(func, xData, yData, method='lm')
        perr = np.sqrt(np.diag(pcov))
        print(perr)

        print('Parameters', fittedParameters)
        Q_avg15min_haboob6 = Q_avg15min.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
        sdir_avg15min_haboob6 = sdir_avg15min.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
        Q_avg15min_haboob4 = Q_avg15min.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
        sdir_avg15min_haboob4 = sdir_avg15min.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
        u_star_law_haboob6 = u_star_law.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
        u_star_law_haboob4 = u_star_law.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']

        fig2, ax2 = plt.subplots(nrows=1, ncols=1, sharex=False, sharey=False,
                                                      gridspec_kw={'hspace': 0.19})
        # We plot diffusive flux in microg/m²s versus u_star_law
        plt.rc('ytick', labelsize=15)
        plt.rc('xtick', labelsize=15)

        a = np.linspace(0, 360, 9)
        colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']

        b = []
        for i in colors_new_cmap:
            b.append(mpl.colors.to_hex(i))

        cmap = mpl.colors.LinearSegmentedColormap.from_list(
            'Custom cmap', b, len(a) - 1)

        norm = mpl.colors.BoundaryNorm(a, len(a) - 1)

        # We plot saltation flux in g/ms versus u_star_law. Data are in kg but for representation we use g so we multiply by 1000
        ax2.minorticks_on()
        ax2.yaxis.grid(which='major', color='black', linestyle='dashed')
        ax2.yaxis.grid(which='minor', color='gray', linestyle='dashed')
        ax2.xaxis.grid(which='major', color='black', linestyle='dashed')
        ax2.xaxis.grid(which='minor', color='gray', linestyle='dashed')
        sc = ax2.scatter(u_star_law.u_star_law**2*rho_air_avg15min.rho005, Q_avg15min.Q_santri4_bf, c=sdir_avg15min.sdir02, cmap=cmap, marker="*",
                         s=27, norm=norm, alpha=1, edgecolors='none',zorder=10)
        sc = ax2.scatter(u_star_law_haboob4.u_star_law**2*rho_air_avg15min.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'].rho005, Q_avg15min_haboob4.Q_santri4_bf, c=sdir_avg15min_haboob4.sdir02,
                         cmap=cmap, norm=norm, marker='s', s=27,
                         edgecolors='dimgrey', label='Haboob 04/09',zorder=10)
        sc = ax2.scatter(u_star_law_haboob6.u_star_law**2*rho_air_avg15min.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00'].rho005, Q_avg15min_haboob6.Q_santri4_bf, c=sdir_avg15min_haboob6.sdir02,
                         cmap=cmap, norm=norm, marker="^", s=39,
                         edgecolors='dimgrey', label='Haboob 06/09',zorder=10)

        legend_elements = [Line2D([0], [0], linestyle='None', marker='s', color='dimgrey', label='Haboob 04/09',
                                  markerfacecolor='white', markersize=8),
                           Line2D([0], [0], linestyle='None', marker='^', color='dimgrey', label='Haboob 06/09',
                                  markerfacecolor='white', markersize=8)]
        ax2.legend(handles=legend_elements, loc=4)

        #plt.scatter(u_star_law[u_star_law.u_star_law<0.1].u_star_law**2*rho_air_avg15min[u_star_law.u_star_law<0.1].rho005, Q_avg15min[u_star_law.u_star_law<0.1].Q_santri4_bf,color='red' )
        ax2.set_ylabel('Saltation flux (kgm⁻1s⁻1)',fontsize=14)
        ax2.set_xlabel('Wind shear stress (Pa)',fontsize=14)
        Q_avg15min2= Q_avg15min.Q_santri4_bf.dropna()
        thau2 = thau.dropna()
        x_1 = sm.add_constant(thau2)
        res1 = sm.OLS(endog=Q_avg15min2, exog=x_1).fit()
        slope = res1.params[0]

        print(res1.summary())
        print(np.sqrt(res1.mse_resid))
        print(np.sqrt(np.sum(res1.resid**2)/res1.df_resid))
        print(np.sqrt(res1.scale))
        #Standard error of the estimate
        print('Standard error of the estimate from linear regression')
        print(np.sqrt((((Q_avg15min.Q_santri4_bf.dropna())-(res1.params[0] * (thau2) + res1.params['const']))**2).sum()/Q_avg15min.Q_santri4_bf.dropna().count()))
        #Standard error of the estimate
        print('Standard error of the estimate from non linear regression')
        print(np.sqrt((((Q_avg15min.Q_santri4_bf.dropna())-(fittedParameters[0]*np.sqrt(thau2/rho_air_avg15min.rho005.mean())*(thau2-fittedParameters[1])))**2).sum()/Q_avg15min.Q_santri4_bf.dropna().count()))
        print(np.sqrt(((((Q_avg15min.Q_santri4_bf.dropna()) - func(xData, fittedParameters[0],
                                                             fittedParameters[1])) ** 2).sum()) / (
                    Q_avg15min.Q_santri4_bf.dropna().count())))

        x = np.linspace((thau2).min(), (thau2).max(), 1000000)
        ax2.scatter(x, res1.params[0]*(x)+res1.params['const'], color='green', s=0.6, alpha=0.6, zorder=12)
        ax2.scatter(x, fittedParameters[0]*np.sqrt(x/rho_air_avg15min.rho005.mean())*(x-fittedParameters[1]), color='magenta', s=0.6, alpha=0.6, zorder=12)
        ax2.text(0, 0.123,
                 'Q=C·u$_*·(\\tau-\\tau_{th}$)=(%.2e)·u$_*·(\\tau-%.3f),    u_{*th}$=%.2f ms$^{-1}$, SER=%.4f' % (
                     fittedParameters[0], fittedParameters[1],
                     np.sqrt(fittedParameters[1] / rho_air_avg15min.rho005.mean()),np.sqrt(((((Q_avg15min.Q_santri4_bf.dropna()) - func(xData, fittedParameters[0],
                                                             fittedParameters[1])) ** 2).sum()) / (
                    Q_avg15min.Q_santri4_bf.dropna().count()))),
                 color='magenta',
                 size=12, bbox=dict(facecolor='white', edgecolor='none'),
                 )  # 0.011, 0.88 'F$_{{d}}$=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.1ms⁻¹'
        print(np.sqrt(fittedParameters[1] / rho_air_avg15min.rho005.mean()))
        print(rho_air_avg15min.rho005.mean())
        ax2.text(0, 0.13,
                 'Q=C·($\\tau-\\tau_{th})=(%.2e)·(\\tau-%.3f),    u_{*th}$=%.2f ms$^{-1}$, SER=%.4f' % (
                     res1.params[0], (-res1.params['const'] / res1.params[0]),
                     np.sqrt((-res1.params['const'] / res1.params[0]) / rho_air_avg15min.rho005.mean()),np.sqrt(res1.scale)),
                 color='green',
                 size=12, bbox=dict(facecolor='white', edgecolor='none'),
                 )  # 0.011, 0.88 'F$_{{d}}$=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.1ms⁻¹'
        ax2.set_xlim(-0.01, 0.4)
        ax2.set_ylim(-0.005, 0.14)
        # Adding the colorbar
        cbaxes = fig2.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig2.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        # axcb.mappable.set_clim(-6,2)
        axcb.set_label('Wind direction 2m (°)', fontsize=17, labelpad=-44)


        # #adjustment for wind direction between 45 and 90º
        # u_star_law4 = copy.deepcopy(u_star_law)
        # Q_avg15min4 = copy.deepcopy(Q_avg15min)
        # rho_air_avg15min4=copy.deepcopy(rho_air_avg15min)
        # u_star_law4 = u_star_law4.loc[(sdir_avg15min.sdir02 >= 45) & (sdir_avg15min.sdir02 <= 90)]
        # Q_avg15min4 = Q_avg15min4.loc[(sdir_avg15min.sdir02 >= 45) & (sdir_avg15min.sdir02 <= 90)]
        # rho_air_avg15min4 = rho_air_avg15min4.loc[(sdir_avg15min.sdir02 >= 45) & (sdir_avg15min.sdir02 <= 90)]
        # thau4 = copy.deepcopy(thau)
        # thau4 = thau4.loc[(sdir_avg15min.sdir02 >= 45) & (sdir_avg15min.sdir02 <= 90)]
        #
        # xData = u_star_law4.u_star_law.dropna()
        # yData = Q_avg15min4.Q_santri4_bf.dropna()
        # # curve fit the test data non linear fit
        # fittedParameters, pcov = curve_fit(func, xData, yData, method='lm')
        # #linear fit
        # Q_avg15min4= Q_avg15min4.Q_santri4_bf.dropna()
        # thau4 = thau4.dropna()
        # x_1 = sm.add_constant(thau4)
        # res1 = sm.OLS(endog=Q_avg15min4, exog=x_1).fit()
        # slope = res1.params[0]
        # x = np.linspace((thau4).min(), (thau4).max(), 1000000)
        # ax2.scatter(x, res1.params[0]*(x)+res1.params['const'], marker='^',color='green', s=0.6, alpha=0.6, zorder=0)
        # ax2.scatter(x, fittedParameters[0]*np.sqrt(x/rho_air_avg15min4.rho005.mean())*(x-fittedParameters[1]),marker='^', color='magenta', s=0.6, alpha=0.6, zorder=0)
        # ax2.text(0, 0.09,
        #          'Q=C·u$_*·(\\tau-\\tau_{th}$)=(%.2e)·u$_*·(\\tau-%.3f) for 45-90º,    u_{*th}$=%.2f ms$^{-1}$' % (
        #              fittedParameters[0], fittedParameters[1],
        #              np.sqrt(fittedParameters[1] / rho_air_avg15min4.rho005.mean())),
        #          color='magenta',
        #          size=12, bbox=dict(facecolor='white', edgecolor='none'),
        #          )  # 0.011, 0.88 'F$_{{d}}$=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.1ms⁻¹'
        #
        # ax2.text(0, 0.10,
        #          'Q=C·($\\tau-\\tau_{th})=(%.2e)·(\\tau-%.3f) for 45-90º,    u_{*th}$=%.2f ms$^{-1}$' % (
        #              res1.params[0], (-res1.params['const'] / res1.params[0]),
        #              np.sqrt((-res1.params['const'] / res1.params[0]) / rho_air_avg15min4.rho005.mean())),
        #          color='green',
        #          size=12, bbox=dict(facecolor='white', edgecolor='none'),
        #          )  # 0.011, 0.88 'F$_{{d}}$=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.1ms⁻¹'
        # #adjustment for wind direction between 225 and 270º
        # u_star_law4 = copy.deepcopy(u_star_law)
        # Q_avg15min4 = copy.deepcopy(Q_avg15min)
        # rho_air_avg15min4=copy.deepcopy(rho_air_avg15min)
        # u_star_law4 = u_star_law4.loc[(sdir_avg15min.sdir02 >= 225) & (sdir_avg15min.sdir02 <= 270)]
        # Q_avg15min4 = Q_avg15min4.loc[(sdir_avg15min.sdir02 >= 225) & (sdir_avg15min.sdir02 <= 270)]
        # rho_air_avg15min4 = rho_air_avg15min4.loc[(sdir_avg15min.sdir02 >= 225) & (sdir_avg15min.sdir02 <= 270)]
        # thau4 = copy.deepcopy(thau)
        # thau4 = thau4.loc[(sdir_avg15min.sdir02 >= 225) & (sdir_avg15min.sdir02 <= 270)]
        #
        # xData = u_star_law4.u_star_law.dropna()
        # yData = Q_avg15min4.Q_santri4_bf.dropna()
        # # curve fit the test data non linear fit
        # fittedParameters, pcov = curve_fit(func, xData, yData, method='lm')
        # #linear fit
        # Q_avg15min4= Q_avg15min4.Q_santri4_bf.dropna()
        # thau4 = thau4.dropna()
        # x_1 = sm.add_constant(thau4)
        # res1 = sm.OLS(endog=Q_avg15min4, exog=x_1).fit()
        # slope = res1.params[0]
        # x = np.linspace((thau4).min(), (thau4).max(), 1000000)
        # ax2.scatter(x, res1.params[0]*(x)+res1.params['const'], marker='^',color='green', s=0.6, alpha=0.6, zorder=0)
        # ax2.scatter(x, fittedParameters[0]*np.sqrt(x/rho_air_avg15min4.rho005.mean())*(x-fittedParameters[1]),marker='^', color='magenta', s=0.6, alpha=0.6, zorder=0)
        # ax2.text(0, 0.07,
        #          'Q=C·u$_*·(\\tau-\\tau_{th}$)=(%.2e)·u$_*·(\\tau-%.3f) for 225-270º,    u_{*th}$=%.2f ms$^{-1}$' % (
        #              fittedParameters[0], fittedParameters[1],
        #              np.sqrt(fittedParameters[1] / rho_air_avg15min4.rho005.mean())),
        #          color='magenta',
        #          size=12, bbox=dict(facecolor='white', edgecolor='none'),
        #          )  # 0.011, 0.88 'F$_{{d}}$=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.1ms⁻¹'
        #
        # ax2.text(0, 0.08,
        #          'Q=C·($\\tau-\\tau_{th})=(%.2e)·(\\tau-%.3f) for 225-270º,    u_{*th}$=%.2f ms$^{-1}$' % (
        #              res1.params[0], (-res1.params['const'] / res1.params[0]),
        #              np.sqrt((-res1.params['const'] / res1.params[0]) / rho_air_avg15min4.rho005.mean())),
        #          color='green',
        #          size=12, bbox=dict(facecolor='white', edgecolor='none'),
        #          )  # 0.011, 0.88 'F$_{{d}}$=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.1ms⁻¹'
        # Q_avg15min3= Q_avg15min.Q_santri4_bf.dropna()
        # thau3 = (thau*u_star_law.u_star_law).dropna()
        # x_1 = sm.add_constant(thau3)
        # res1 = sm.OLS(endog=Q_avg15min3, exog=x_1).fit()
        # slope = res1.params[0]
        # print(res1.summary())
        # x = np.linspace((thau3).min(), (thau3).max(), 1000000)
        # plt.scatter(x, res1.params[0]*(x)+res1.params['const'], color='green', s=0.6, alpha=0.6, zorder=0)
        # plt.text(0, 0.11,
        #          'Q=C*u_star*thau-C*u_star*thau_it=(%.2e)*thau+(%.3f), R$^2$=%.2f, u*th=%.2f' % (res1.params[0], res1.params['const'], res1.rsquared,np.sqrt((-res1.params['const']/res1.params[0])/rho_air_avg15min.rho005.mean())),
        #          color='green',
        #          size=12, bbox=dict(facecolor='white', edgecolor='none'),
        #          weight='bold')  # 0.011, 0.88 'F$_{{d}}$=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.1ms⁻¹'


        # u_star_law4=copy.deepcopy(u_star_law)
        # u_star_law4[u_star_law4.u_star_law < 0.1]=np.nan
        # Q_avg15min4 = copy.deepcopy(Q_avg15min)
        # thau=(u_star_law4.u_star_law**2*rho_air_avg15min.rho005)
        # Q_avg15min4.iloc[u_star_law4.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
        # thau[Q_avg15min4.Q_santri4_bf.isna().to_numpy().nonzero()[0]] = np.nan
        # plt.figure()
        # plt.scatter(u_star_law4.u_star_law**2*rho_air_avg15min.rho005, Q_avg15min4.Q_santri4_bf )
        # Q_avg15min5= Q_avg15min4.Q_santri4_bf.dropna()
        # thau2 = thau.dropna()
        # x_1 = sm.add_constant(thau2)
        # res1 = sm.OLS(endog=Q_avg15min5, exog=x_1).fit()
        # slope = res1.params[0]
        # print(res1.summary())
        # x = np.linspace((thau2).min(), (thau2).max(), 1000000)
        # plt.scatter(x, res1.params[0]*(x)+res1.params['const'], color='#7EC0EE', s=0.6, alpha=0.6, zorder=0)
        #
        # Q_avg15min3= Q_avg15min.Q_santri4_bf.dropna()
        # thau3 = (thau*u_star_law.u_star_law).dropna()
        # x_1 = sm.add_constant(thau3)
        # res1 = sm.OLS(endog=Q_avg15min3, exog=x_1).fit()
        # slope = res1.params[0]
        # print(res1.summary())
        # x = np.linspace((thau3).min(), (thau3).max(), 1000000)
        # plt.scatter(x, res1.params[0]*(x)+res1.params['const'], color='red', s=0.6, alpha=0.6, zorder=0)
        fig2.tight_layout()
        fig2.set_size_inches(10, 8)
        fig2.savefig(path_folder + '/' + 'Q_vs_thau_with_haboobs_filtering_u_star_below01.png', bbox_inches='tight', dpi=600)

    if fig_threshold_u_star==True:
        plot_u_threshold(u_star_law, F_diffusive_nb, F_diffusive_mass, Q_avg15min)

    def plot_fig04(u_star_la, sdir_avg15mi, F_diffusive_n, F_diffusive_mas, Q_avg15mi, sandblasting_ef,
                   lower_limit_PSD_bin, common_vals, select_wind_dir, dir_w, name, path_folder):
        #This figure has to be done with the integrated resolution of the bins (4 by 4)
        # select_wind_dir==True means we want to make the plot considering only one wind direction
        # dir_w=='mhamid'means we consider only wind direction coming from M'hamid'
        # common_vals==True means we consider exactly the same values of F and Q

        F_diffusive_mass = copy.deepcopy(F_diffusive_mas)
        F_diffusive_nb = copy.deepcopy(F_diffusive_n)
        # We remove the diffusive_flux values in which total net diffusive flux in mass and number is negative
        F_diffusive_mass.iloc[(np.where(F_diffusive_nb.Cn < 0))[0]] = np.nan
        F_diffusive_nb.iloc[(np.where(F_diffusive_mass.Cn_mass < 0))[0]] = np.nan
        sdir_avg15min = copy.deepcopy(sdir_avg15mi)
        Q_avg15min = copy.deepcopy(Q_avg15mi)
        u_star_law = copy.deepcopy(u_star_la)
        sandblasting_eff = copy.deepcopy(sandblasting_ef)

        # We also select only the timesteps in which all the bins above the anthropogenic mode are positive
        F_diffusive_nb.loc[
            F_diffusive_mass[(F_diffusive_mass.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
        F_diffusive_mass.loc[
            F_diffusive_nb[(F_diffusive_nb.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
        # we filter the rest of the negative values
        F_diffusive_nb.loc[
            F_diffusive_nb[(F_diffusive_nb.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
        F_diffusive_mass.loc[
            F_diffusive_mass[(F_diffusive_mass.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan

        #We recalculate the total nb and mass of particles removing the first 2 bins in integrated size bin
        #So cn and cn_mass are the total amount of particles from 0.36microns to 19.11 microns
        F_diffusive_nb.Cn = F_diffusive_nb.iloc[:, 2:-1].sum(axis=1, min_count=1)
        F_diffusive_mass.Cn_mass = F_diffusive_mass.iloc[:, 2:-1].sum(axis=1, min_count=1)

        if common_vals == True:
            # We remove the diffusive_flux values in which saltation flux is nan
            F_diffusive_mass.iloc[Q_avg15min.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
            Q_avg15min.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
            sandblasting_eff.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan


        F_diffusive_mass_haboob6 = F_diffusive_mass.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
        Q_avg15min_haboob6 = Q_avg15min.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
        sandblasting_eff_haboob6 = sandblasting_eff.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
        sdir_avg15min_haboob6 = sdir_avg15min.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
        F_diffusive_mass_haboob4 = F_diffusive_mass.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
        Q_avg15min_haboob4 = Q_avg15min.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
        sandblasting_eff_haboob4 = sandblasting_eff.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
        sdir_avg15min_haboob4 = sdir_avg15min.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
        u_star_law_haboob6 = u_star_law.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
        u_star_law_haboob4 = u_star_law.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']

        if select_wind_dir == True:
            if dir_w == 'mhamid':
                F_diffusive_mass.loc[(sdir_avg15min.sdir02 < 45) | (sdir_avg15min.sdir02 > 90)] = np.nan
                u_star_law.loc[(sdir_avg15min.sdir02 < 45) | (sdir_avg15min.sdir02 > 90)] = np.nan
                Q_avg15min.loc[(sdir_avg15min.sdir02 < 45) | (sdir_avg15min.sdir02 > 90)] = np.nan
                sandblasting_eff.loc[(sdir_avg15min.sdir02 < 45) | (sdir_avg15min.sdir02 > 90)] = np.nan
                sdir_avg15min.loc[(sdir_avg15min.sdir02 < 45) | (sdir_avg15min.sdir02 > 90)] = np.nan
            else:
                F_diffusive_mass.loc[(sdir_avg15min.sdir02 < 225) | (sdir_avg15min.sdir02 > 270)] = np.nan
                u_star_law.loc[(sdir_avg15min.sdir02 < 225) | (sdir_avg15min.sdir02 > 270)] = np.nan
                Q_avg15min.loc[(sdir_avg15min.sdir02 < 225) | (sdir_avg15min.sdir02 > 270)] = np.nan
                sandblasting_eff.loc[(sdir_avg15min.sdir02 < 225) | (sdir_avg15min.sdir02 > 270)] = np.nan
                sdir_avg15min.loc[(sdir_avg15min.sdir02 < 225) | (sdir_avg15min.sdir02 > 270)] = np.nan

        fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=False, sharey=False,
                                                      gridspec_kw={'hspace': 0.19})
        # We plot diffusive flux in microg/m²s versus u_star_law
        plt.rc('ytick', labelsize=15)
        plt.rc('xtick', labelsize=15)

        a = np.linspace(0, 360, 9)
        colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']

        b = []
        for i in colors_new_cmap:
            b.append(mpl.colors.to_hex(i))

        cmap = mpl.colors.LinearSegmentedColormap.from_list(
            'Custom cmap', b, len(a) - 1)

        norm = mpl.colors.BoundaryNorm(a, len(a) - 1)

        ax1.minorticks_on()
        ax1.set_axisbelow(True)
        # sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=zeta_law.zeta_law, cmap=cmap, marker="*",
        #                 s=21, norm=norm, alpha=1, edgecolors='none')
        sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=sdir_avg15min.sdir02, cmap=cmap, norm=norm,
                         marker="*",
                         s=46, alpha=1, edgecolors='none', zorder=33)
        sc = ax1.scatter(u_star_law_haboob4.u_star_law, F_diffusive_mass_haboob4.Cn_mass,
                         c=sdir_avg15min_haboob4.sdir02, cmap=cmap, norm=norm, marker='s', s=33,
                         edgecolors='dimgrey', label='Haboob 04/09')
        sc = ax1.scatter(u_star_law_haboob6.u_star_law, F_diffusive_mass_haboob6.Cn_mass,
                         c=sdir_avg15min_haboob6.sdir02, cmap=cmap, norm=norm, marker="^", s=49,
                         edgecolors='dimgrey', label='Haboob 06/09')

        legend_elements = [Line2D([0], [0], linestyle='None', marker='s', color='dimgrey', label='Haboob 04/09',
                                  markerfacecolor='white', markersize=8),
                           Line2D([0], [0], linestyle='None', marker='^', color='dimgrey', label='Haboob 06/09',
                                  markerfacecolor='white', markersize=8)]
        ax1.legend(handles=legend_elements, loc=4,fontsize=15)

        # sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=zeta_law.zeta_law, cmap=cmap, norm=norm,marker="*",
        #                 s=21,alpha=1, edgecolors='none',zorder=10)
        # We delete nan values because if not we can't apply linear regression
        # We remove the diffusive_flux values in which total net diffusive flux in mass is negative
        F_diffusive_mass2 = copy.deepcopy(F_diffusive_mass)
        u_star_law2 = copy.deepcopy(u_star_law)
        F_diffusive_mass2.iloc[u_star_law2.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
        u_star_law2.iloc[F_diffusive_mass2.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
        F_diffusive_mass2 = F_diffusive_mass2.Cn_mass.dropna()
        u_star_law2 = u_star_law2.u_star_law.dropna()

        # We focus for u*>0.16
        u_star_law2[u_star_law2 < 0.16] = np.nan
        F_diffusive_mass2[u_star_law2.isna().to_numpy().nonzero()[0]] = np.nan
        F_diffusive_mass2 = F_diffusive_mass2.dropna()
        u_star_law2 = u_star_law2.dropna()
        fit = np.polyfit(np.log(u_star_law2), np.log(F_diffusive_mass2), 1)
        x = np.linspace(u_star_law2.min(), u_star_law2.max(), 1000000)
        ax1.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
        print('F vs u* for u*>0.16m/s')
        print(fit)
        x_1 = sm.add_constant(np.log(u_star_law2))
        res1 = sm.OLS(endog=np.log(F_diffusive_mass2), exog=x_1).fit()
        slope = res1.params[0]
        print(res1.summary())
        ax1.text(0.011, 0.935,
                 'F=(%.2e)u$_*^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
                 transform=ax1.transAxes,
                 color='black',
                 size=17, bbox=dict(facecolor='white', edgecolor='none'),
                 weight='bold')  # 0.011, 0.88 'F$_{{d}}$=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.1ms⁻¹'

        # We focus for u*>0.2
        # u_star_law2[u_star_law2 < 0.2] = np.nan
        # F_diffusive_mass2[u_star_law2.isna().to_numpy().nonzero()[0]] = np.nan
        # F_diffusive_mass2 = F_diffusive_mass2.dropna()
        # u_star_law2 = u_star_law2.dropna()
        # fit = np.polyfit(np.log(u_star_law2), np.log(F_diffusive_mass2), 1)
        # x = np.linspace(u_star_law2.min(), u_star_law2.max(), 1000000)
        # ax1.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
        # print('F vs u* for u*>0.2m/s')
        # print(fit)
        # x_1 = sm.add_constant(np.log(u_star_law2))
        # res1 = sm.OLS(endog=np.log(F_diffusive_mass2), exog=x_1).fit()
        # print(res1.summary())
        # ax1.text(0.011, 0.88,
        #          'F=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
        #          transform=ax1.transAxes,
        #          color='#EE9A00',
        #          size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 0.011, 0.81,

        ax1.set_xscale('log')
        ax1.set_yscale('log')
        ax1.set_ylabel('Diffusive flux (μgm⁻²s⁻¹)', fontsize=17)
        ax1.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
        ax1.set_ylim(2*10 ** (0), 2 * 10 ** 4)
        # ax1.set_ylim(8 * 10 ** (-4), 1 * 10 ** 4)
        ax1.set_xlim(0.1, 0.7)
        ax1.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        ax1.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
        ax1.set_axisbelow(True)
        ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
        ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
        ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
        ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')

        # We plot saltation flux in g/ms versus u_star_law. Data are in kg but for representation we use g so we multiply by 1000
        ax2.minorticks_on()
        sc = ax2.scatter(u_star_law.u_star_law, Q_avg15min.Q_santri4_bf*1000, c=sdir_avg15min.sdir02, cmap=cmap, marker="*",
                         s=46, norm=norm, alpha=1, edgecolors='none')
        sc = ax2.scatter(u_star_law_haboob4.u_star_law, Q_avg15min_haboob4.Q_santri4_bf*1000, c=sdir_avg15min_haboob4.sdir02,
                         cmap=cmap, norm=norm, marker='s', s=33,
                         edgecolors='dimgrey', label='Haboob 04/09')
        sc = ax2.scatter(u_star_law_haboob6.u_star_law, Q_avg15min_haboob6.Q_santri4_bf*1000, c=sdir_avg15min_haboob6.sdir02,
                         cmap=cmap, norm=norm, marker="^", s=49,
                         edgecolors='dimgrey', label='Haboob 06/09')

        legend_elements = [Line2D([0], [0], linestyle='None', marker='s', color='dimgrey', label='Haboob 04/09',
                                  markerfacecolor='white', markersize=8),
                           Line2D([0], [0], linestyle='None', marker='^', color='dimgrey', label='Haboob 06/09',
                                  markerfacecolor='white', markersize=8)]
        ax2.legend(handles=legend_elements, loc=4,fontsize=15)

        Q_avg15min2 = copy.deepcopy(Q_avg15min)
        u_star_law4 = copy.deepcopy(u_star_law)
        Q_avg15min2.iloc[u_star_law4.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
        u_star_law4.iloc[Q_avg15min2.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
        Q_avg15min2 = Q_avg15min2.Q_santri4_bf.dropna()
        u_star_law4 = u_star_law4.u_star_law.dropna()

        # We focus for u*>0.16
        u_star_law4[u_star_law4 < 0.16] = np.nan
        Q_avg15min2[u_star_law4.isna().to_numpy().nonzero()[0]] = np.nan
        Q_avg15min2 = Q_avg15min2.dropna()
        u_star_law4 = u_star_law4.dropna()
        fit = np.polyfit(np.log(u_star_law4), np.log(Q_avg15min2*1000), 1)
        x = np.linspace(u_star_law4.min(), u_star_law4.max(), 1000000)
        ax2.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
        print('Q vs u* for u*>0.16')
        print(fit)
        x_1 = sm.add_constant(np.log(u_star_law4))
        res1 = sm.OLS(endog=np.log(Q_avg15min2*1000), exog=x_1).fit()
        print(res1.summary())
        ax2.text(1.211, 0.935,
                 'Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
                 transform=ax1.transAxes,
                 color='black',
                 size=17, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, 0.88

        # # We focus for u*>0.2
        # u_star_law4[u_star_law4 < 0.2] = np.nan
        # Q_avg15min2[u_star_law4.isna().to_numpy().nonzero()[0]] = np.nan
        # Q_avg15min2 = Q_avg15min2.dropna()
        # u_star_law4 = u_star_law4.dropna()
        # fit = np.polyfit(np.log(u_star_law4), np.log(Q_avg15min2*1000), 1)
        # x = np.linspace(u_star_law4.min(), u_star_law4.max(), 1000000)
        # ax2.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
        # print('Q vs u* for u*>0.2')
        # print(fit)
        # x_1 = sm.add_constant(np.log(u_star_law4))
        # res1 = sm.OLS(endog=np.log(Q_avg15min2*1000), exog=x_1).fit()
        # print(res1.summary())
        # ax2.text(1.211, 0.88,
        #          'Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
        #          transform=ax1.transAxes,
        #          color='#EE9A00',
        #          size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, 0.81

        ax2.set_xscale('log')
        ax2.set_yscale('log')
        ax2.set_ylabel('Saltation flux (gm⁻¹s⁻¹)', fontsize=17)
        ax2.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
        ax2.set_ylim(1 * 10 ** (-1), 10 ** 3)
        # ax2.set_ylim(1 * 10 ** (-5), 10 ** 0)
        ax2.set_xlim(0.1, 0.7)
        ax2.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        ax2.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
        ax2.set_axisbelow(True)
        ax2.yaxis.grid(which='major', color='black', linestyle='dashed')
        ax2.yaxis.grid(which='minor', color='gray', linestyle='dashed')
        ax2.xaxis.grid(which='major', color='black', linestyle='dashed')
        ax2.xaxis.grid(which='minor', color='gray', linestyle='dashed')

        sc = ax3.scatter(u_star_law.u_star_law, sandblasting_eff, c=sdir_avg15min.sdir02, cmap=cmap, marker="*", s=46,
                         norm=norm, alpha=1, edgecolors='none')
        sc = ax3.scatter(u_star_law_haboob4.u_star_law, sandblasting_eff_haboob4, c=sdir_avg15min_haboob4.sdir02,
                         cmap=cmap, norm=norm, marker='s', s=33,
                         edgecolors='dimgrey', label='Haboob 04/09')
        sc = ax3.scatter(u_star_law_haboob6.u_star_law, sandblasting_eff_haboob6, c=sdir_avg15min_haboob6.sdir02,
                         cmap=cmap, norm=norm, marker="^", s=49,
                         edgecolors='dimgrey', label='Haboob 06/09')

        legend_elements = [Line2D([0], [0], linestyle='None', marker='s', color='dimgrey', label='Haboob 04/09',
                                  markerfacecolor='white', markersize=8),
                           Line2D([0], [0], linestyle='None', marker='^', color='dimgrey', label='Haboob 06/09',
                                  markerfacecolor='white', markersize=8)]
        ax3.legend(handles=legend_elements, loc=4,fontsize=15)
        sandblasting_eff2 = copy.deepcopy(sandblasting_eff)
        u_star_law5 = copy.deepcopy(u_star_law)
        sandblasting_eff2.iloc[u_star_law5.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
        u_star_law5.iloc[sandblasting_eff2[0].isna().to_numpy().nonzero()[0], :] = np.nan
        sandblasting_eff2 = sandblasting_eff2[0].dropna()
        u_star_law5 = u_star_law5.u_star_law.dropna()

        # We focus for u*>0.16
        u_star_law5[u_star_law5 < 0.16] = np.nan
        sandblasting_eff2[u_star_law5.isna().to_numpy().nonzero()[0]] = np.nan
        sandblasting_eff2 = sandblasting_eff2.dropna()
        u_star_law5 = u_star_law5.dropna()
        fit = np.polyfit(np.log(u_star_law5), np.log(sandblasting_eff2), 1)
        x = np.linspace(u_star_law5.min(), u_star_law5.max(), 1000000)
        ax3.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
        print('F/Q vs u* for u*>0.16m/s')
        print(fit)
        x_1 = sm.add_constant(np.log(u_star_law5))
        res1 = sm.OLS(endog=np.log(sandblasting_eff2), exog=x_1).fit()
        print(res1.summary())
        ax3.text(0.011, -0.25,
                 'F/Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
                 transform=ax1.transAxes,
                 color='black',
                 size=17, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 0.011, -0.307

        # # We focus for u*>0.2
        # u_star_law5[u_star_law5 < 0.2] = np.nan
        # sandblasting_eff2[u_star_law5.isna().to_numpy().nonzero()[0]] = np.nan
        # sandblasting_eff2 = sandblasting_eff2.dropna()
        # u_star_law5 = u_star_law5.dropna()
        # fit = np.polyfit(np.log(u_star_law5), np.log(sandblasting_eff2), 1)
        # x = np.linspace(u_star_law5.min(), u_star_law5.max(), 1000000)
        # ax3.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
        # print('F/Q vs u* for u*>0.2m/s')
        # print(fit)
        # x_1 = sm.add_constant(np.log(u_star_law5))
        # res1 = sm.OLS(endog=np.log(sandblasting_eff2), exog=x_1).fit()
        # print(res1.summary())
        # ax3.text(0.011, -0.307,
        #          'F/Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
        #          transform=ax1.transAxes,
        #          color='#EE9A00',
        #          size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 0.011, -0.377
        ax3.set_xscale('log')
        ax3.set_yscale('log')
        ax3.set_ylim(10 ** (-6), 5*10 ** (-3))
        ax3.set_xlim(0.1, 0.7)
        ax3.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        ax3.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
        ax3.set_ylabel('F/Q (m⁻¹)', fontsize=17)
        ax3.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
        ax3.set_axisbelow(True)
        ax3.yaxis.grid(which='major', color='black', linestyle='dashed')
        ax3.yaxis.grid(which='minor', color='gray', linestyle='dashed')
        ax3.xaxis.grid(which='major', color='black', linestyle='dashed')
        ax3.xaxis.grid(which='minor', color='gray', linestyle='dashed')
        ax3.minorticks_on()

        sc = ax4.scatter(Q_avg15min.Q_santri4_bf*1000, sandblasting_eff, c=sdir_avg15min.sdir02, cmap=cmap, marker="*", s=46,
                         norm=norm, alpha=1, edgecolors='none')  # s=18 and alpha=0.2 //alpha=0.3 and marker='o'
        sc = ax4.scatter(Q_avg15min_haboob4.Q_santri4_bf*1000, sandblasting_eff_haboob4, c=sdir_avg15min_haboob4.sdir02,
                         cmap=cmap, norm=norm, marker='s', s=33,
                         edgecolors='dimgrey', label='Haboob 04/09')
        sc = ax4.scatter(Q_avg15min_haboob6.Q_santri4_bf*1000, sandblasting_eff_haboob6, c=sdir_avg15min_haboob6.sdir02,
                         cmap=cmap, norm=norm, marker="^", s=49,
                         edgecolors='dimgrey', label='Haboob 06/09')

        legend_elements = [Line2D([0], [0], linestyle='None', marker='s', color='dimgrey', label='Haboob 04/09',
                                  markerfacecolor='white', markersize=8),
                           Line2D([0], [0], linestyle='None', marker='^', color='dimgrey', label='Haboob 06/09',
                                  markerfacecolor='white', markersize=8)]
        ax4.legend(handles=legend_elements, loc=4,fontsize=15)
        sandblasting_eff3 = copy.deepcopy(sandblasting_eff)
        Q_avg15min3 = copy.deepcopy(Q_avg15min)
        sandblasting_eff3.iloc[Q_avg15min3.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
        Q_avg15min3.iloc[sandblasting_eff3[0].isna().to_numpy().nonzero()[0], :] = np.nan
        sandblasting_eff3 = sandblasting_eff3[0].dropna()
        Q_avg15min3 = Q_avg15min3.Q_santri4_bf.dropna()

        # We focus for u*>0.16
        sandblasting_eff4 = copy.deepcopy(sandblasting_eff)
        Q_avg15min4 = copy.deepcopy(Q_avg15min)
        sandblasting_eff4.iloc[Q_avg15min4.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
        Q_avg15min4.iloc[sandblasting_eff4[0].isna().to_numpy().nonzero()[0], :] = np.nan
        sandblasting_eff4[u_star_law.u_star_law < 0.16] = np.nan
        Q_avg15min4[u_star_law.u_star_law < 0.16] = np.nan

        sandblasting_eff4 = sandblasting_eff4[0].dropna()
        Q_avg15min4 = Q_avg15min4.Q_santri4_bf.dropna()

        fit = np.polyfit(np.log(Q_avg15min4*1000), np.log(sandblasting_eff4), 1)
        print('F/Q vs Q for u*>0.16m/s')
        print(fit)
        x_1 = sm.add_constant(np.log(Q_avg15min4*1000))
        res1 = sm.OLS(endog=np.log(sandblasting_eff4), exog=x_1).fit()
        print(res1.summary())
        x = np.linspace(Q_avg15min4.min()*1000, Q_avg15min4.max()*1000, 1000000)
        ax4.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
        # regression equations
        ax4.text(1.211, -0.256,
                 'F/Q=(%.2e)Q$^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
                 transform=ax1.transAxes,
                 color='black',
                 size=17, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, -0.310

        # # We focus for u*>0.2
        # sandblasting_eff5 = copy.deepcopy(sandblasting_eff)
        # Q_avg15min5 = copy.deepcopy(Q_avg15min)
        # sandblasting_eff5.iloc[Q_avg15min5.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
        # Q_avg15min5.iloc[sandblasting_eff5[0].isna().to_numpy().nonzero()[0], :] = np.nan
        # sandblasting_eff5[u_star_law.u_star_law < 0.2] = np.nan
        # Q_avg15min5[u_star_law.u_star_law < 0.2] = np.nan
        #
        # sandblasting_eff5 = sandblasting_eff5[0].dropna()
        # Q_avg15min5 = Q_avg15min5.Q_santri4_bf.dropna()
        #
        # fit = np.polyfit(np.log(Q_avg15min5*1000), np.log(sandblasting_eff5), 1)
        # print('F/Q vs Q for u*>0.2m/s')
        # print(fit)
        # x_1 = sm.add_constant(np.log(Q_avg15min5*1000))
        # res1 = sm.OLS(endog=np.log(sandblasting_eff5), exog=x_1).fit()
        # print(res1.summary())
        # x = np.linspace(Q_avg15min5.min()*1000, Q_avg15min5.max()*1000, 1000000)
        # ax4.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
        # # regression equations
        # ax4.text(1.211, -0.310,
        #          'F/Q=(%.2e)Q$^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
        #          transform=ax1.transAxes,
        #          color='#EE9A00',
        #          size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, -0.380

        ax4.set_xscale('log')
        ax4.set_yscale('log')
        ax4.set_ylim(10 ** (-6), 5*10 ** (-3))
        # ax4.set_xlim(10 ** (-7), 10 ** (0))
        ax4.set_xlim(10 ** (-1), 10 ** (3))
        ax4.set_ylabel('F/Q (m⁻¹)', fontsize=17)
        ax4.set_xlabel('Q (gm⁻¹s⁻¹)', fontsize=17)
        ax4.set_axisbelow(True)
        ax4.yaxis.grid(which='major', color='black', linestyle='dashed')
        ax4.yaxis.grid(which='minor', color='gray', linestyle='dashed')
        ax4.xaxis.grid(which='major', color='black', linestyle='dashed')
        ax4.xaxis.grid(which='minor', color='gray', linestyle='dashed')
        ax4.minorticks_on()

        # Adding the colorbar
        cbaxes = fig2.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig2.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        # axcb.mappable.set_clim(-6,2)
        axcb.set_label('Wind direction 2m (°)', fontsize=17, labelpad=-44)
        fig2.text(0.07, 0.865, '(a)', fontsize=18)
        fig2.text(0.49, 0.865, '(b)', fontsize=18)
        fig2.text(0.07, 0.465, '(c)', fontsize=18)
        fig2.text(0.49, 0.465, '(d)', fontsize=18)
        fig2.tight_layout()
        fig2.set_size_inches(18, 12)
        fig2.savefig(path_folder + '/' + name, bbox_inches='tight', dpi=600)

    if fig04 == True:
        plt.rc('ytick', labelsize=15)
        plt.rc('xtick', labelsize=15)
        plot_fig04(u_star_law, sdir_avg15min, F_diffusive_nb, F_diffusive_mass, Q_avg15min, sandblasting_eff,
                   lower_limit_PSD_bin, True, False, '',
                   'fig04.png',
                   path_folder)
        #plot_fig05(u_star_law, sdir_avg15min, F_diffusive_nb, F_diffusive_mass, Q_avg15min, sandblasting_eff,
        #           lower_limit_PSD_bin, False, False, '',
        #           'diff_salt_sand_vs_fric_sdir_from4thsept_02_19_new_colorbar_final_new.png', path_folder)

        plot_fig04(u_star_law, sdir_avg15min, F_diffusive_nb, F_diffusive_mass, Q_avg15min, sandblasting_eff,
                   lower_limit_PSD_bin, True, True, 'mhamid',
                   'appendix_fig04_45_90.png',
                   path_folder)
        plot_fig04(u_star_law, sdir_avg15min, F_diffusive_nb, F_diffusive_mass, Q_avg15min, sandblasting_eff,
                   lower_limit_PSD_bin, True, True, 'desert',
                   'appendix_fig04_225_270.png',
                   path_folder)


    plt.rc('ytick', labelsize=20)
    plt.rc('xtick', labelsize=20)

    def plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm(title, lab_var_top,lab_var_bottom, psd_dataframe_lower_wd_u_star_avg_dlog,psd_dataframe_lower_wd_u_star_avg_dlog_4,psd_dataframe_lower_wd_u_star_avg_dlog_6,se_psd_dataframe_lower_wd_u_star_avg_dlog,se_psd_dataframe_lower_wd_u_star_avg_dlog_4,se_psd_dataframe_lower_wd_u_star_avg_dlog_6,
                                                                psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4,psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6,se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4,se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6,nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd,nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4,nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_6,lower_limit_PSD_bin,upper_limit_PSD_bin,diameters, u_star_law, type_mean_diam,
                                                                type_events,path_folder, name):
        #title can be 'Upper fidas', 'Lower fidas' or 'Diffusive flux'
        #type_mean_diam=='mean' or type_mean_diam=='log_mean'
        #If we choose mean this means we use the intermediate value between the two ends of each size interval
        #if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
        mean_log_diam = np.sqrt(diameters.diam_min * diameters.diam_max)
        #mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
        #            np.log(diameters.diam_max) - np.log(diameters.diam_min))
        # lab='dN/dlogd (# m⁻³)' or 'Norm. dN/dlogd' or 'dM/dlogd (μgm⁻³)' or 'Norm. dM/dlogd'
        #type_events can be 'haboobs' or 'regular' or 'all'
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

        #if lab_var_top == 'dN/dlogd (# m⁻²s⁻¹)' or lab_var_top == 'dM/dlogd (μgm⁻²s⁻¹)':
        for s in range(len(psd_dataframe_lower_wd_u_star_avg_dlogd)):
            psd_dataframe_lower_wd_u_star_avg_dlogd[s].iloc[:,0:t]=np.nan
            se_psd_dataframe_lower_wd_u_star_avg_dlogd[s].iloc[:,0:t]=np.nan

            psd_dataframe_lower_wd_u_star_avg_dlogd_4[s].iloc[:,0:t]=np.nan
            se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[s].iloc[:,0:t]=np.nan

            psd_dataframe_lower_wd_u_star_avg_dlogd_6[s].iloc[:,0:t]=np.nan
            se_psd_dataframe_lower_wd_u_star_avg_dlogd_6[s].iloc[:,0:t]=np.nan

        if title=='FidasL concentrations' or title=='FidasU concentrations':
            labels_u_star_intervals = np.sort(u_star_law.intervals.unique())
            labels_u_star_intervals = labels_u_star_intervals[0:-1]
        else:
            # For Diffusive flux we only plot from friction vel >0.2m/s
            labels_u_star_intervals = ['(0.15, 0.2]','(0.2, 0.25]', '(0.25, 0.3]', '(0.3, 0.35]', '(0.35, 0.43]']

        if lab_var_top == 'dN/dln$\mathregular{D_i}$ (# m⁻³)':
            #y_top0 = 0.46
            y_top0 = 0.464
            y_bottom0 = 0.31
            #y_bottom0 = 0.33
            x_left0 = 0.295
            x_right0 = 0.474
            x_left1 = 0.718
            x_right1 = 0.897
            colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey','black']
            #marks=["-v","-D","-8","-s","-p","-^","-*","-d","-h","->"]
            ymin_top = 10 ** 3
            ymax_top = 6 * 10 ** 8
        elif lab_var_top == 'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)' or lab_var_top == 'd$\mathregular{F_{emi.n.}}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)'or lab_var_top == 'd|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)' :
            if title=='Dry deposition flux':
                y_top0 = 0.464
                # y_bottom0 = 0.30
                y_bottom0 = 0.31
                x_left0 = 0.158  # 0.295
                x_right0 = 0.327  # 0.474
                x_left1 = 0.581  # 0.718
                x_right1 = 0.750  # 0.897
                ymax_top = 2*10 ** 8
            else:
                y_top0 = 0.464
                #y_bottom0 = 0.30
                y_bottom0 = 0.31
                x_left0 = 0.295
                x_right0 = 0.474
                x_left1 = 0.718
                x_right1 = 0.897
                ymax_top = 6 * 10 ** 7
            ymin_top = 10 ** 3
            colors_lab = ['lightseagreen', 'gold', 'darkorange', 'red', 'brown']
            #,'darkslategrey','black'
            #marks = ["-s","-p", "-^", "-*", "-d","-h", "->"]

        elif lab_var_top == 'dM/dln$\mathregular{D_i}$ (μgm⁻³)':
            y_top0 = 0.464
            y_bottom0 = 0.26
            x_left0 = 0.16
            x_right0 = 0.35
            x_left1 = 0.584
            x_right1 = 0.774
            ymin_top = 1*10 ** (-3)
            ymax_top = 1 * 10 ** (5)
            colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey','black']
            #marks=["-v","-D","-8","-s","-p","-^","-*","-d","-h","->"]
        elif lab_var_top == 'd$\mathregular{F_m}$/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)' or lab_var_top == 'd$\mathregular{F_{emi.m.}}$/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)' or lab_var_top == 'd|$\mathregular{F_{dep.m.}}$|/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)':
            if title=='Dry deposition flux':
                y_top0 = 0.462
                y_bottom0 = 0.26
                x_left0 = 0.16
                x_right0 = 0.35
                x_left1 = 0.584
                x_right1 = 0.774
                ymin_top = 5* 10 ** (-5)
                ymax_top = 1 * 10 ** (5)
            else:
                y_top0 = 0.462
                y_bottom0 = 0.26
                x_left0 = 0.16
                x_right0 = 0.35
                x_left1 = 0.584
                x_right1 = 0.774
                ymin_top = 10 ** (-3)
                ymax_top = 1 * 10 ** (5)

            colors_lab = ['lightseagreen', 'gold', 'darkorange', 'red', 'brown']
            #,'darkslategrey','black'
            #marks = ["-s","-p", "-^", "-*", "-d","-h", "->"]

        if title=='Concentrations at $z_{int}$':
            colors_lab = ['lightseagreen', 'gold', 'darkorange', 'red', 'brown']
        if lab_var_bottom == 'Norm. dN/dln$\mathregular{D_i}$' and (title == 'FidasU concentrations' or title == 'FidasL concentrations' or title=='Concentrations at $z_{int}$'):
                ymin_bottom = 8 * 10 ** (-4)
                ymax_bottom = 0.87
        elif (lab_var_bottom == 'Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$' and title == 'Diffusive flux') or (lab_var_bottom == 'Norm. d$\mathregular{F_{emi.n.}}$/dln$\mathregular{D_i}$' and title == 'Emitted flux'):
                ymin_bottom = 5 * 10 ** (-4)
                ymax_bottom = 0.88
        elif lab_var_bottom == 'Norm. d|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$' and title=='Dry deposition flux':
                ymin_bottom = 10 ** (-2)
                ymax_bottom = 1.1
        elif lab_var_bottom == 'Norm. dM/dln$\mathregular{D_i}$' and (title == 'FidasU concentrations' or title == 'FidasL concentrations' or title=='Concentrations at $z_{int}$') and (upper_limit_PSD_bin==27):
                ymin_bottom = 6 * 10 ** (-4)
                ymax_bottom = 1.05 #0.75
        elif lab_var_bottom == 'Norm. dM/dln$\mathregular{D_i}$' and (title == 'FidasU concentrations' or title == 'FidasL concentrations' or title=='Concentrations at $z_{int}$'):
                ymin_bottom = 5 * 10 ** (-4)
                ymax_bottom = 0.90
        elif (lab_var_bottom == 'Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$' and title == 'Diffusive flux') or (lab_var_bottom == 'Norm. d$\mathregular{F_{emi.m.}}$/dln$\mathregular{D_i}$' and title == 'Emitted flux'):
                ymin_bottom = 1 * 10 ** (-4)
                ymax_bottom = 1.25
        elif lab_var_bottom == 'Norm. d|$\mathregular{F_{dep.m.}}$|/dln$\mathregular{D_i}$' and title == 'Dry deposition flux':
                ymin_bottom = 10 ** (-6)
                ymax_bottom = 1.6

        #titles_subplots = ['Wind Dir.: (≥330º - ≤360º) & (≥0º - <150º)','Wind Dir.: (≥150º - <330º) ',]
        titles_subplots = ['Eastern wind direction sector', 'Western wind direction sector', ]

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
        for i in range(1,-1,-1):
            if i==1:
                ax1=all_axes[0]
            else:
                ax1 = all_axes[1]
            for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd[i].shape[0]):
                if title=='Diffusive flux' or title=='Emitted flux' or title=='Dry deposition flux' or title=='Concentrations at $z_{int}$':
                    if j==0 or j==1 or j==2 :
                        continue
                    else:
                        ax1.plot(diameters.diam_mean,psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j,:], label='data', markersize=10, color=colors_lab[j-3])
                        if ((title=='Diffusive flux' or title=='Emitted flux') and (type_events=='regular' or type_events=='all')) or title=='Dry deposition flux' or title=='Concentrations at $z_{int}$':
                            ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                                             psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] +
                                             se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], alpha=0.3,
                                             facecolor=colors_lab[j-3])
                            ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                                             psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] -
                                             se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],where=((psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] -
                                             se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :])>0), alpha=0.3,
                                             facecolor=colors_lab[j-3])
                            #ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] -
                            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                            #                 psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] +
                            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], alpha=0.3,
                            #                 facecolor=colors_lab[j-3])
                            print(i)
                            print(j)
                            print(psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] -
                                             se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :])

                if title == 'FidasU concentrations' or title =='FidasL concentrations':
                        ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                                 markersize=10, color=colors_lab[j],label='data')
                        ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                                         psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] +
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], alpha=0.3,
                                         facecolor=colors_lab[j])
                        ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                                         psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], where=((psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :])>0), alpha=0.3,
                                         facecolor=colors_lab[j])

                        #ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] - se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] + se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], alpha=0.3, facecolor=colors_lab[j])
            labs_int=[]
            for s, ind in enumerate(labels_u_star_intervals):
                if title == 'Diffusive flux' or title == 'Emitted flux'or title=='Dry deposition flux' or title=='Concentrations at $z_{int}$':
                    labs_int.append(labels_u_star_intervals[s] + ',' + str(
                            nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[s+3, 0]))
                else:
                    labs_int.append(labels_u_star_intervals[s] + ',' + str(
                        nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[s, 0]))
            labs_int_reg=labs_int

            #####haboob 4 sept
            #colos=['dodgerblue','blue','darkblue']
            colos = [ 'silver','grey', 'black']
            if (title == 'FidasU concentrations' or title =='FidasL concentrations') and lab_var_top == 'dN/dln$\mathregular{D_i}$ (# m⁻³)':
                marksi=4
            else:
                marksi = 10
            for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].shape[0]):
                ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :], '-s',
                         markersize=marksi, color=colos[j],label='data')
                if ((title == 'Diffusive flux' or title == 'Emitted flux' ) and (
                        type_events == 'haboobs' or type_events == 'all')) or title == 'Dry deposition flux' or title == 'FidasU concentrations' or title =='FidasL concentrations' or title=='Concentrations at $z_{int}$':
                    ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :],
                                     psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :] +
                                     se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :], alpha=0.3,
                                     facecolor=colos[j])
                    ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :],
                                     psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :] -
                                     se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :],where=((psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :] -
                                     se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :])>0),alpha=0.3,
                                     facecolor=colos[j])
                    #ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :] -
                    #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :],
                    #                 psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :] +
                    #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :], alpha=0.3,
                    #                 facecolor=colos[j])
            #haboob 6th sept
            #colos=['grey','darkgrey','black']
            colos = [ 'silver','grey', 'black']
            for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].shape[0]):
                ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :], '-^',
                         markersize=marksi, color=colos[j],label='data')
                if ((title == 'Diffusive flux' or title == 'Emitted flux') and (
                        type_events == 'haboobs' or type_events == 'all')) or title == 'Dry deposition flux' or title == 'FidasU concentrations' or title =='FidasL concentrations' or title=='Concentrations at $z_{int}$':
                    ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :],
                                     psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :] +
                                     se_psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :], alpha=0.3,
                                     facecolor=colos[j])
                    ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :],
                                     psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :] -
                                     se_psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :], where=((psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :] -
                                     se_psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :])>0),alpha=0.3,
                                     facecolor=colos[j])
                    #ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :] -
                    #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :],
                    #                 psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :] +
                    #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :], alpha=0.3,
                    #                 facecolor=colos[j])

            labs_int=[]
            labs_hab = ['(0.20, 0.27]', '(0.27, 0.31]', '(0.31, 0.34]']
            for s, ind in enumerate(labs_hab):
                if i==1:
                    continue
                else:
                    labs_int.append(labs_hab[s] + ',' + str(
                            nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[s, 0])+str(', 04/09'))
            if i == 1:
                labs_hab = ['(0.31, 0.35]', '(0.35, 0.42]', '0.60']
            else:
                labs_hab = ['(0.31, 0.35]', '(0.35, 0.42]', '0.49']
            for s, ind in enumerate(labs_hab):
                labs_int.append(labs_hab[s] + ',' + str(
                    nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[s, 0])+str(', 06/09'))

            handles, labels = ax1.get_legend_handles_labels()
            print(handles)
            if i==1:
                handles=handles[-3:]
            else:
                handles=handles[-6:]
            if lab_var_top == 'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)' or lab_var_top == 'd$\mathregular{F_{emi.n.}}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)' or lab_var_top == 'dN/dln$\mathregular{D_i}$ (# m⁻³)' or lab_var_top =='d|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)':
                if title=='Dry deposition flux':
                    loc_legend1 = 4
                    loc_legend2 = 6
                    box1 = (0.999, 0.01)
                    box2 = (0.005, 0.915)
                else:
                    loc_legend1=6
                    loc_legend2=3
                    box1=(0.05,0.25)
                    box2=(0.02,0.001)
            else:
                if title == 'Dry deposition flux':
                    loc_legend1 = 4
                    loc_legend2 = 2
                    box1 = (0.999, 0.01)
                    box2 = (0.005, 0.999)
                else:
                    loc_legend1=7
                    loc_legend2=4
                    box1=(0.99,0.27)
                    box2=(0.99,0.004)
            legend1=ax1.legend(labs_int_reg, title='                 Regular events \n Friction velocity (ms⁻¹), nb samples',title_fontsize=17,framealpha=1, frameon=True, fontsize=16, markerscale=1,
                           handletextpad=0.05,columnspacing=0.3,loc=loc_legend1, bbox_to_anchor=box1,ncol=2)
            legend2=ax1.legend(handles,labs_int, title='                       Haboobs \n Friction velocity (ms⁻¹), nb samples, date',title_fontsize=17,framealpha=1, frameon=True, fontsize=16, markerscale=1,
                           handletextpad=0.05,columnspacing=0.3,loc=loc_legend2, bbox_to_anchor=box2,ncol=2)
            ax1.add_artist(legend1)

            #ax1.axvline(x=mean_log_diam[t], color='darkred',linestyle='dashed',linewidth=4, zorder=0)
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
            #ax1.title.set_text(titles_subplots[i])
            ax1.set_title(titles_subplots[i],fontsize=22)
            ax1.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=22)

        # Bottom subplots
        for i in range(3,1,-1):
            if i==3:
                ax1=all_axes[2]
            else:
                ax1=all_axes[3]
            for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2][i].shape[0]):
                if title=='Diffusive flux' or title=='Emitted flux' or title=='Dry deposition flux' or title=='Concentrations at $z_{int}$':
                    if j==0 or j==1 or j==2 :
                        continue
                    else:
                        ax1.plot(diameters.diam_mean,psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j,:], markersize=10, color=colors_lab[j-3])
                        if ((title=='Diffusive flux' or title=='Emitted flux' or title=='Concentrations at $z_{int}$')and (type_events=='regular' or type_events=='all')) or title=='Dry deposition flux':
                            ax1.fill_between(diameters.diam_mean,
                                             psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                                             psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] +
                                             se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                                             alpha=0.3, facecolor=colors_lab[j-3])
                            ax1.fill_between(diameters.diam_mean,
                                             psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                                             psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] -
                                             se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] -
                                             se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :])>0),
                                             alpha=0.3, facecolor=colors_lab[j-3])
                            #ax1.fill_between(diameters.diam_mean,
                            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] -
                            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] +
                            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                            #                 alpha=0.3, facecolor=colors_lab[j-3])

                if title == 'FidasU concentrations' or title =='FidasL concentrations':
                    ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :],
                             markersize=10, color=colors_lab[j])
                    ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :] , psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :] + se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :], alpha=0.3, facecolor=colors_lab[j])
                    ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :] , psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :] - se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :],where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :] - se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :])>0), alpha=0.3, facecolor=colors_lab[j])

                    #ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :] - se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :], psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :] + se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :], alpha=0.3, facecolor=colors_lab[j])

            #####haboob 4 sept
            #colos=['dodgerblue','blue','darkblue']
            #colos = ['black', 'black', 'black']
            colos = [ 'silver','grey', 'black']
            for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i-2].shape[0]):
                ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i-2].iloc[j, :], '-s',
                         markersize=marksi, color=colos[j])
                if ((title == 'Diffusive flux' or title == 'Emitted flux' )and (
                        type_events == 'haboobs' or type_events == 'all')) or title == 'Dry deposition flux' or title == 'FidasU concentrations' or title =='FidasL concentrations' or title=='Concentrations at $z_{int}$':
                    ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i-2].iloc[j, :],
                                     psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i-2].iloc[j, :] +
                                     se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i-2].iloc[j, :], alpha=0.3,
                                     facecolor=colos[j])
                    ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i-2].iloc[j, :],
                                     psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i-2].iloc[j, :] -
                                     se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i-2].iloc[j, :],where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i-2].iloc[j, :] -
                                     se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i-2].iloc[j, :])>0), alpha=0.3,
                                     facecolor=colos[j])
                    #ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i-2].iloc[j, :] -
                    #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i-2].iloc[j, :],
                    #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i-2].iloc[j, :] +
                    #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i-2].iloc[j, :], alpha=0.3,
                    #                 facecolor=colos[j])
            #haboob 6th sept
            colos = [ 'silver','grey', 'black']
            #colos = ['black', 'black', 'black']
            for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i-2].shape[0]):
                ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i-2].iloc[j, :], '-^',
                         markersize=marksi, color=colos[j])
                if ((title == 'Diffusive flux' or title == 'Emitted flux') and (
                        type_events == 'haboobs' or type_events == 'all')) or title == 'Dry deposition flux' or title == 'FidasU concentrations' or title =='FidasL concentrations' or title=='Concentrations at $z_{int}$':
                    ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i-2].iloc[j, :],
                                     psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i-2].iloc[j, :] +
                                     se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i-2].iloc[j, :], alpha=0.3,
                                     facecolor=colos[j])
                    ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i-2].iloc[j, :],
                                     psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i-2].iloc[j, :] -
                                     se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i-2].iloc[j, :],where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i-2].iloc[j, :] -
                                     se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i-2].iloc[j, :])>0), alpha=0.3,
                                     facecolor=colos[j])
                    #ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i-2].iloc[j, :] -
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
            #ax1.set_yscale('log')
            ax1.set_title(titles_subplots[i-2], fontsize=22)

            ax1.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=22)
            #ax1.legend(labs_int, title='Friction velocity (m/s), nb samples',title_fontsize=16,framealpha=1, frameon=True, fontsize=16, markerscale=4,
            #               handletextpad=0.1,loc='lower left', ncol=2)

        # Extra subplots
        for i in range(1,-1,-1):
            if i==1:
                ax1=extra_axes[0]
            else:
                ax1 = extra_axes[1]
            for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].shape[0]):
                if title == 'Diffusive flux' or title == 'Emitted flux' or title=='Dry deposition flux' or title=='Concentrations at $z_{int}$':
                    if j == 0 or j == 1 or j == 2:
                        continue
                    else:
                        ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                  markersize=4, color=colors_lab[j-3])
                        if ((title=='Diffusive flux' or title=='Emitted flux' ) and (type_events=='regular' or type_events=='all')) or title=='Dry deposition flux' or title=='Concentrations at $z_{int}$':
                            ax1.fill_between(diameters.diam_mean,
                                             psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                             psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] +
                                             se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                             alpha=0.3, facecolor=colors_lab[j-3])
                            ax1.fill_between(diameters.diam_mean,
                                             psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                             psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                                             se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                                             se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :])>0),
                                             alpha=0.3, facecolor=colors_lab[j-3])

                            #ax1.fill_between(diameters.diam_mean,
                            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] +
                            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                            #                 alpha=0.3, facecolor=colors_lab[j-3])
                if title == 'FidasU concentrations' or title =='FidasL concentrations':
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
                                     se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                                     se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :])>0),
                                     alpha=0.3, facecolor=colors_lab[j])
                    #ax1.fill_between(diameters.diam_mean,
                    #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                    #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                    #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] +
                    #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                    #                 alpha=0.3, facecolor=colors_lab[j])
            #####haboob 4 sept
            #colos=['dodgerblue','blue','darkblue']
            colos = [ 'silver','grey', 'black']
            for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].shape[0]):
                ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :], '-s',
                         markersize=marksi, color=colos[j])
                if ((title == 'Diffusive flux' or title == 'Emitted flux') and (
                        type_events == 'haboobs' or type_events == 'all')) or title == 'Dry deposition flux' or title == 'FidasU concentrations' or title =='FidasL concentrations' or title=='Concentrations at $z_{int}$':
                    ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :],
                                     psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :] +
                                     se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :], alpha=0.3,
                                     facecolor=colos[j])
                    ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :],
                                     psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :] -
                                     se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :],where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :] -
                                     se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :])>0), alpha=0.3,
                                     facecolor=colos[j])
                    #ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :] -
                    #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :],
                    #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :] +
                    #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :], alpha=0.3,
                    #                 facecolor=colos[j])
            #haboob 6th sept
            #colos=['grey','darkgrey','black']
            colos = [ 'silver','grey', 'black']
            for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].shape[0]):
                ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :], '-^',
                         markersize=marksi, color=colos[j])
                if ((title == 'Diffusive flux' or title == 'Emitted flux') and (
                        type_events == 'haboobs' or type_events == 'all')) or title == 'Dry deposition flux' or title == 'FidasU concentrations' or title =='FidasL concentrations' or title=='Concentrations at $z_{int}$':
                    ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :],
                                     psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :] +
                                     se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :], alpha=0.3,
                                     facecolor=colos[j])
                    ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :],
                                     psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :] -
                                     se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :],where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :] -
                                     se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :])>0), alpha=0.3,
                                     facecolor=colos[j])
                    #ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :] -
                    #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :],
                    #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :] +
                    #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :], alpha=0.3,
                    #                 facecolor=colos[j])

            #ax1.set_ylabel(lab_var_bottom, fontsize=20)
            ax1.set_ylim(ymin_bottom, ymax_bottom)
            ax1.set_xlim(0.18, 19.2)
            plt.rc('ytick', labelsize=20)
            plt.rc('xtick', labelsize=20)
            ax1.grid(b=True, which='major', color='k', linestyle='-')
            ax1.grid(b=True, which='minor', color='grey', linestyle='--')
            ax1.yaxis.set_minor_locator(AutoMinorLocator())
            ax1.set_xscale('log')
            ax1.set_yscale('log')


        fig.text(0.09,0.89,'(a)', fontsize=22)
        fig.text(0.51, 0.89, '(b)', fontsize=22)
        fig.text(0.09,0.48,'(c)', fontsize=22)
        fig.text(0.51, 0.48, '(d)', fontsize=22)
        fig.suptitle(title, fontsize=26,y=0.92)
        fig.tight_layout()
        fig.set_size_inches(21,29.7)
        fig.savefig(path_folder+name,bbox_inches='tight',dpi=200)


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

    #We do the same but for upper fidas correcting the systematic error
    u_star_la, u_star_law_haboob4sept, u_star_law_haboob6sept, psd_dataframe_upper_wd_u_star, psd_dataframe_upper_wd_u_star_4, psd_dataframe_upper_wd_u_star_6, psd_dataframe_upper_mass_wd_u_star, psd_dataframe_upper_mass_wd_u_star_4, psd_dataframe_upper_mass_wd_u_star_6, psd_dataframe_upper_wd_u_star_avg_dlogd, psd_dataframe_upper_wd_u_star_avg_dlogd_4, psd_dataframe_upper_wd_u_star_avg_dlogd_6, se_psd_dataframe_upper_wd_u_star_avg_dlogd, se_psd_dataframe_upper_wd_u_star_avg_dlogd_4, se_psd_dataframe_upper_wd_u_star_avg_dlogd_6, psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim, psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim_4, psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim_6, se_psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim_4, se_psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_psd_dataframe_upper_wd_u_star_avg_dlogd, nb_samples_psd_dataframe_upper_wd_u_star_avg_dlogd_4, nb_samples_psd_dataframe_upper_wd_u_star_avg_dlogd_6, psd_dataframe_upper_mass_wd_u_star_avg_dlogd, psd_dataframe_upper_mass_wd_u_star_avg_dlogd_4, psd_dataframe_upper_mass_wd_u_star_avg_dlogd_6, se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd, se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_4, se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_6, psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim, psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim_4, psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim_6, se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim_4, se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_psd_dataframe_upper_mass_wd_u_star_avg_dlogd, nb_samples_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_4, nb_samples_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_6=mean_fidas(
       u_star_law,psd_dataframe_upper, psd_dataframe_upper_mass,F_diffusive_nb,F_diffusive_mass,sdir_avg15min,limits_sectors, dlogd,'',lower_limit_PSD_bin,upper_limit_PSD_bin,same_val_as_flux=False,cut_10microns=False,mean_norm_as_flux=False)

    ###We need the mean intermediate concentration between the two fidas when there was a positive diffusive flux
    if fig_advection_term==True:
        psd_intermediate_nb_aggregate = aggregation_intervals_one_var(psd_intermediate_nb2,
                                                                      diameters_fluxes, nb_group_int,
                                                                      last_col=True)
        psd_intermediate_mass_aggregate = aggregation_intervals_one_var(psd_intermediate_mass2,
                                                                        diameters_fluxes, nb_group_int,
                                                                        last_col=True)
        psd_intermediate_nb_aggregate.iloc[F_diffusive_nb_test.Cn.isna().to_numpy().nonzero()[0], :]=np.nan
        psd_intermediate_mass_aggregate.iloc[F_diffusive_nb_test.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
        wind_diff=copy.deepcopy(wspd_avg15min) #Wind during positive diffusive fluxes
        wind_diff.iloc[F_diffusive_nb_test.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
        mean_wind2m_diff=wind_diff.mean()[2]
        psd_intermediate_nb_aggregate['Cn'] = psd_intermediate_nb_aggregate.iloc[:, 0:(psd_intermediate_nb_aggregate.shape[1])].sum(axis=1,
                                                                                                      min_count=1)
        psd_intermediate_mass_aggregate['Cn_mass'] = psd_intermediate_mass_aggregate.iloc[:, 0:(psd_intermediate_mass_aggregate.shape[1])].sum(axis=1,
                                                                                                      min_count=1)


        u_star_la, u_star_law_haboob4sept, u_star_law_haboob6sept, psd_dataframe_lower_wd_u_star, psd_dataframe_intermediate_wd_u_star_4, psd_dataframe_intermediate_wd_u_star_6, psd_dataframe_intermediate_mass_wd_u_star, psd_dataframe_intermediate_mass_wd_u_star_4, psd_dataframe_intermediate_mass_wd_u_star_6, psd_dataframe_intermediate_wd_u_star_avg_dlogd, psd_dataframe_intermediate_wd_u_star_avg_dlogd_4, psd_dataframe_intermediate_wd_u_star_avg_dlogd_6, se_psd_dataframe_intermediate_wd_u_star_avg_dlogd, se_psd_dataframe_intermediate_wd_u_star_avg_dlogd_4, se_psd_dataframe_intermediate_wd_u_star_avg_dlogd_6, psd_dataframe_intermediate_wd_u_star_avg_dlogd_norm_lim, psd_dataframe_intermediate_wd_u_star_avg_dlogd_norm_lim_4, psd_dataframe_intermediate_wd_u_star_avg_dlogd_norm_lim_6, se_psd_dataframe_intermediate_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_intermediate_wd_u_star_avg_dlogd_norm_lim_4, se_psd_dataframe_intermediate_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_psd_dataframe_intermediate_wd_u_star_avg_dlogd, nb_samples_psd_dataframe_intermediate_wd_u_star_avg_dlogd_4, nb_samples_psd_dataframe_intermediate_wd_u_star_avg_dlogd_6, psd_dataframe_intermediate_mass_wd_u_star_avg_dlogd, psd_dataframe_intermediate_mass_wd_u_star_avg_dlogd_4, psd_dataframe_intermediate_mass_wd_u_star_avg_dlogd_6, se_psd_dataframe_intermediate_mass_wd_u_star_avg_dlogd, se_psd_dataframe_intermediate_mass_wd_u_star_avg_dlogd_4, se_psd_dataframe_intermediate_mass_wd_u_star_avg_dlogd_6, psd_dataframe_intermediate_mass_wd_u_star_avg_dlogd_norm_lim, psd_dataframe_intermediate_mass_wd_u_star_avg_dlogd_norm_lim_4, psd_dataframe_intermediate_mass_wd_u_star_avg_dlogd_norm_lim_6, se_psd_dataframe_intermediate_mass_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_intermediate_mass_wd_u_star_avg_dlogd_norm_lim_4, se_psd_dataframe_intermediate_mass_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_psd_dataframe_intermediate_mass_wd_u_star_avg_dlogd, nb_samples_psd_dataframe_intermediate_mass_wd_u_star_avg_dlogd_4, nb_samples_psd_dataframe_intermediate_mass_wd_u_star_avg_dlogd_6=mean_fidas(
           u_star_law,psd_intermediate_nb_aggregate,  psd_intermediate_mass_aggregate,F_diffusive_nb,F_diffusive_mass,sdir_avg15min,limits_sectors, dlogd,'',lower_limit_PSD_bin,upper_limit_PSD_bin,same_val_as_flux=False,cut_10microns=False,mean_norm_as_flux=False)


    #Mean Lower Fidas per wd per u_star using only the values in which flux is completely positive in all the bins
    #psd_dataframe_lower_wd_u_star_avg_dlogd, se_psd_dataframe_lower_wd_u_star_avg_dlogd, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd, psd_dataframe_lower_mass_wd_u_star_avg_dlogd, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd = mean_fidas(
    #    psd_dataframe_lower, psd_dataframe_lower_mass, F_diffusive_nb, F_diffusive_mass, sdir_avg15min,
    #    indexes_timestamps, limits_sectors, dlogd, 'all_bins_positive', lower_limit_PSD_bin, upper_limit_PSD_bin, same_val_as_flux=True,
    #    cut_10microns=False, mean_norm_as_flux=False)

    #Mean Lower Fidas per wd per u_star using only the values in which there is a value of the flux
    #psd_dataframe_lower_wd_u_star_avg_dlogd, se_psd_dataframe_lower_wd_u_star_avg_dlogd, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd, psd_dataframe_lower_mass_wd_u_star_avg_dlogd, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd = mean_fidas(
    #    psd_dataframe_lower, psd_dataframe_lower_mass, F_diffusive_nb, F_diffusive_mass, sdir_avg15min,
    #    indexes_timestamps, limits_sectors, dlogd, '', lower_limit_PSD_bin, upper_limit_PSD_bin, same_val_as_flux=True,
    #    cut_10microns=False, mean_norm_as_flux=False)


    #Mean upper Fidas per wd per u_star
    #psd_dataframe_upper_wd_u_star_avg_dlogd, se_psd_dataframe_upper_wd_u_star_avg_dlogd, psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_upper_wd_u_star_avg_dlogd, psd_dataframe_upper_mass_wd_u_star_avg_dlogd, se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd, psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_upper_mass_wd_u_star_avg_dlogd=mean_fidas(
    #    psd_dataframe_upper, psd_dataframe_upper_mass,F_diffusive_nb,F_diffusive_mass,sdir_avg15min,indexes_timestamps,limits_sectors, dlogd,'',lower_limit_PSD_bin,upper_limit_PSD_bin,same_val_as_flux=False,cut_10microns=False,mean_norm_as_flux=False)

    #Mean upper Fidas per wd per u_star using only the values in which flux is completely positive in all the bins
    #psd_dataframe_upper_wd_u_star_avg_dlogd, se_psd_dataframe_upper_wd_u_star_avg_dlogd, psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_upper_wd_u_star_avg_dlogd, psd_dataframe_upper_mass_wd_u_star_avg_dlogd, se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd, psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_upper_mass_wd_u_star_avg_dlogd = mean_fidas(
    #    psd_dataframe_upper, psd_dataframe_upper_mass, F_diffusive_nb, F_diffusive_mass, sdir_avg15min,
    #    indexes_timestamps, limits_sectors, dlogd, 'all_bins_positive', lower_limit_PSD_bin, upper_limit_PSD_bin, same_val_as_flux=True,
    #    cut_10microns=False, mean_norm_as_flux=False)

    #Mean upper Fidas per wd per u_star using only the values in which there is a value of the flux
    #psd_dataframe_upper_wd_u_star_avg_dlogd, se_psd_dataframe_upper_wd_u_star_avg_dlogd, psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_upper_wd_u_star_avg_dlogd, psd_dataframe_upper_mass_wd_u_star_avg_dlogd, se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd, psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_upper_mass_wd_u_star_avg_dlogd = mean_fidas(
    #    psd_dataframe_upper, psd_dataframe_upper_mass, F_diffusive_nb, F_diffusive_mass, sdir_avg15min,
    #    indexes_timestamps, limits_sectors, dlogd, '', lower_limit_PSD_bin, upper_limit_PSD_bin, same_val_as_flux=True,
    #    cut_10microns=False, mean_norm_as_flux=False)


    # Then we calculate the mean per wind direction and u_star normalizing without finner mode and cutting in 10microns
    # psd_dataframe_upper_wd_u_star_avg_dlogd,psd_dataframe_upper_wd_u_star_avg_dlogd_norm,psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim2,se_psd_dataframe_upper_wd_u_star_avg_dlogd,se_psd_dataframe_upper_wd_u_star_avg_dlogd_norm,se_psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim2,nb_samples_psd_dataframe_upper_wd_u_star_avg_dlogd=psd_wd_u_star_or_zeta_avg(psd_dataframe_upper_wd_u_star,dlogd,lower_limit_PSD_bin,upper_limit_PSD_bin,limits_sectors,indexes_timestamps,upper_limit_PSD=True)
    # psd_dataframe_upper_mass_wd_u_star_avg_dlogd,psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm,psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim2,se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd,se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm,se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim2,nb_samples_psd_dataframe_upper_mass_wd_u_star_avg_dlogd=psd_wd_u_star_or_zeta_avg(psd_dataframe_upper_mass_wd_u_star,dlogd,lower_limit_PSD_bin,upper_limit_PSD_bin,limits_sectors,indexes_timestamps,upper_limit_PSD=True)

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

    if fig0809==True:
        u_star_la_diff_flux,u_star_law_haboob4sept_diff_flux,u_star_law_haboob6sept_diff_flux,correction_heavy_1m_after,nb_samples_unc, total_error_nb, total_error_nb_norm, total_error_mass, total_error_mass_norm, total_error_nb_4, total_error_nb_norm_4, total_error_mass_4, total_error_mass_norm_4, total_error_nb_6, total_error_nb_norm_6, total_error_mass_6, total_error_mass_norm_6, F_diffusive_nb_wd_u_star, F_diffusive_nb_wd_u_star_4, F_diffusive_nb_wd_u_star_6, F_diffusive_mass_wd_u_star, F_diffusive_mass_wd_u_star_4, F_diffusive_mass_wd_u_star_6, F_diffusive_nb_wd_u_star_avg_dlogd, F_diffusive_nb_wd_u_star_avg_dlogd_4, F_diffusive_nb_wd_u_star_avg_dlogd_6, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6, se_F_diffusive_nb_wd_u_star_avg_dlogd, se_F_diffusive_nb_wd_u_star_avg_dlogd_4, se_F_diffusive_nb_wd_u_star_avg_dlogd_6, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_4, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_6, F_diffusive_mass_wd_u_star_avg_dlogd, F_diffusive_mass_wd_u_star_avg_dlogd_4, F_diffusive_mass_wd_u_star_avg_dlogd_6, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6, se_F_diffusive_mass_wd_u_star_avg_dlogd, se_F_diffusive_mass_wd_u_star_avg_dlogd_4, se_F_diffusive_mass_wd_u_star_avg_dlogd_6, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_4, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_6,flux_random_uncert_nb_wd_u_star_avg_dlogd, flux_random_uncert_mass_wd_u_star_avg_dlogd,flux_random_uncert_nb_wd_u_star_avg_dlogd_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_norm,flux_random_uncert_nb_wd_u_star_avg_dlogd_4, flux_random_uncert_mass_wd_u_star_avg_dlogd_4, flux_random_uncert_nb_wd_u_star_avg_dlogd_4_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_4_norm,flux_random_uncert_nb_wd_u_star_avg_dlogd_6, flux_random_uncert_mass_wd_u_star_avg_dlogd_6, flux_random_uncert_nb_wd_u_star_avg_dlogd_6_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_6_norm=mean_diff_flux(
            correction_heavy_1m,correction_fidasU,dlogd,lower_limit_PSD_bin,flux_uncert_nb,flux_uncert_mass,F_diffusive_nb,F_diffusive_mass,limits_sectors,u_star_law, type_val='',norm_as_fidas=True)
        #F_diffusive_nb_wd_u_star, F_diffusive_mass_wd_u_star,F_diffusive_nb_wd_u_star_avg_dlogd, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_nb_wd_u_star_avg_dlogd, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd, F_diffusive_mass_wd_u_star_avg_dlogd, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_mass_wd_u_star_avg_dlogd, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd=mean_diff_flux(F_diffusive_nb,F_diffusive_mass,limits_sectors,u_star_law, type_val='',norm_as_fidas=True)
        #F_diffusive_nb_wd_u_star_avg_dlogd_all, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_all, se_F_diffusive_nb_wd_u_star_avg_dlogd_all, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_all, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_all, F_diffusive_mass_wd_u_star_avg_dlogd_all, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_all, se_F_diffusive_mass_wd_u_star_avg_dlogd_all, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_all, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_all=mean_diff_flux(F_diffusive_nb,F_diffusive_mass,limits_sectors, u_star_law,type_val='all',norm_as_fidas=False)
        #F_diffusive_nb_wd_u_star_avg_dlogd_pos, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_pos, se_F_diffusive_nb_wd_u_star_avg_dlogd_pos, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_pos, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_pos, F_diffusive_mass_wd_u_star_avg_dlogd_pos, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_pos, se_F_diffusive_mass_wd_u_star_avg_dlogd_pos, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_pos, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_pos=mean_diff_flux(F_diffusive_nb,F_diffusive_mass,limits_sectors, u_star_law,type_val='positive',norm_as_fidas=False)

        #We want to know if norm. NB Fdiff for u* between 0.3-0.35 m/s is statistically higher than for u* between 0.15 and 0.2m/s
        # We perform an hypothesis contrast
        # we do not know the variance of the populations
        # and n1+n2 >30 so we use the estadistic z that follows a normal distribution
        #we perform it for western sector
        z=((F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim[1]*dlogd).iloc[-2, :]-(F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim[1]*dlogd).iloc[-5, :])/(np.sqrt(((se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim[1]*dlogd).iloc[-2, :])**2+((se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim[1]*dlogd).iloc[-5, :])**2))
        #we perform it for eastern sector
        z=((F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim[0]*dlogd).iloc[-2, :]-(F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim[0]*dlogd).iloc[-5, :])/(np.sqrt(((se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim[0]*dlogd).iloc[-2, :])**2+((se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim[0]*dlogd).iloc[-5, :])**2))

        #z=abs(F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim[1]*dlogd-F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim[0]*dlogd)/(np.sqrt((se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim[1]*dlogd)**2+(se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim[0]*dlogd)**2))


        #We want to know if nb Fdiff from western wind sector is statistically different from eastern sector
        # We perform an hypothesis contrast
        # we do not know the variance of the populations
        # and n1+n2 >30 so we use the estadistic z that follows a normal distribution
        z=(F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim[1]*dlogd-F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim[0]*dlogd)/(np.sqrt((se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim[1]*dlogd)**2+(se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim[0]*dlogd)**2))


        #We want to know if norm. MASS Fdiff for u* between 0.3-0.35 m/s is statistically higher than for u* between 0.15 and 0.2m/s
        # We perform an hypothesis contrast
        # we do not know the variance of the populations
        # and n1+n2 >30 so we use the estadistic z that follows a normal distribution
        #we perform it for western sector
        z=((F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim[1]*dlogd).iloc[-5, :]-(F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim[1]*dlogd).iloc[-2, :])/(np.sqrt(((se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim[1]*dlogd).iloc[-2, :])**2+((se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim[1]*dlogd).iloc[-5, :])**2))
        #we perform it for eastern sector
        z=((F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim[0]*dlogd).iloc[-5, :]-(F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim[0]*dlogd).iloc[-2, :])/(np.sqrt(((se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim[0]*dlogd).iloc[-2, :])**2+((se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim[0]*dlogd).iloc[-5, :])**2))


    if fig1314==True:
        # For test 28/02/2023 to calculate Fdiff+vdrydep*cint-vset*cint
        u_star_la_diff_flux, u_star_law_haboob4sept_diff_flux, u_star_law_haboob6sept_diff_flux, correction_heavy_1m_after, nb_samples_unc, total_error_nb, total_error_nb_norm, total_error_mass, total_error_mass_norm, total_error_nb_4, total_error_nb_norm_4, total_error_mass_4, total_error_mass_norm_4, total_error_nb_6, total_error_nb_norm_6, total_error_mass_6, total_error_mass_norm_6, F_diffusive_nb_wd_u_star, F_diffusive_nb_wd_u_star_4, F_diffusive_nb_wd_u_star_6, F_diffusive_mass_wd_u_star, F_diffusive_mass_wd_u_star_4, F_diffusive_mass_wd_u_star_6, F_diffusive_nb_wd_u_star_avg_dlogd, F_diffusive_nb_wd_u_star_avg_dlogd_4, F_diffusive_nb_wd_u_star_avg_dlogd_6, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6, se_F_diffusive_nb_wd_u_star_avg_dlogd, se_F_diffusive_nb_wd_u_star_avg_dlogd_4, se_F_diffusive_nb_wd_u_star_avg_dlogd_6, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_4, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_6, F_diffusive_mass_wd_u_star_avg_dlogd, F_diffusive_mass_wd_u_star_avg_dlogd_4, F_diffusive_mass_wd_u_star_avg_dlogd_6, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6, se_F_diffusive_mass_wd_u_star_avg_dlogd, se_F_diffusive_mass_wd_u_star_avg_dlogd_4, se_F_diffusive_mass_wd_u_star_avg_dlogd_6, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_4, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_6, flux_random_uncert_nb_wd_u_star_avg_dlogd, flux_random_uncert_mass_wd_u_star_avg_dlogd, flux_random_uncert_nb_wd_u_star_avg_dlogd_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_norm, flux_random_uncert_nb_wd_u_star_avg_dlogd_4, flux_random_uncert_mass_wd_u_star_avg_dlogd_4, flux_random_uncert_nb_wd_u_star_avg_dlogd_4_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_4_norm, flux_random_uncert_nb_wd_u_star_avg_dlogd_6, flux_random_uncert_mass_wd_u_star_avg_dlogd_6, flux_random_uncert_nb_wd_u_star_avg_dlogd_6_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_6_norm = mean_diff_flux(
            correction_heavy_1m, correction_fidasU, dlogd, lower_limit_PSD_bin, flux_uncert_nb, flux_uncert_mass,
            emitted_flux_nb_aggregate, emitted_flux_mass_aggregate,
            limits_sectors, u_star_law, type_val='', norm_as_fidas=True)

        #We want to know if norm. NB Fdiff for u* between 0.3-0.35 m/s is statistically higher than for u* between 0.15 and 0.2m/s
        # We perform an hypothesis contrast
        # we do not know the variance of the populations
        # and n1+n2 >30 so we use the estadistic z that follows a normal distribution
        #we perform it for western sector
        z=((F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim[1]*dlogd).iloc[-2, :]-(F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim[1]*dlogd).iloc[-5, :])/(np.sqrt(((se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim[1]*dlogd).iloc[-2, :])**2+((se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim[1]*dlogd).iloc[-5, :])**2))
        #we perform it for eastern sector
        z=((F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim[0]*dlogd).iloc[-2, :]-(F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim[0]*dlogd).iloc[-5, :])/(np.sqrt(((se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim[0]*dlogd).iloc[-2, :])**2+((se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim[0]*dlogd).iloc[-5, :])**2))

        #We want to know if norm. MASS Fdiff for u* between 0.3-0.35 m/s is statistically higher than for u* between 0.15 and 0.2m/s
        # We perform an hypothesis contrast
        # we do not know the variance of the populations
        # and n1+n2 >30 so we use the estadistic z that follows a normal distribution
        #we perform it for western sector
        z=((F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim[1]*dlogd).iloc[-5, :]-(F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim[1]*dlogd).iloc[-2, :])/(np.sqrt(((se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim[1]*dlogd).iloc[-2, :])**2+((se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim[1]*dlogd).iloc[-5, :])**2))
        #we perform it for eastern sector
        z=((F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim[0]*dlogd).iloc[-5, :]-(F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim[0]*dlogd).iloc[-2, :])/(np.sqrt(((se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim[0]*dlogd).iloc[-2, :])**2+((se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim[0]*dlogd).iloc[-5, :])**2))


    # To plot also upper concent.
    #u_star_la, u_star_law_haboob4sept, u_star_law_haboob6sept, psd_dataframe_upper_wd_u_star, psd_dataframe_upper_wd_u_star_4, psd_dataframe_upper_wd_u_star_6, psd_dataframe_upper_mass_wd_u_star, psd_dataframe_upper_mass_wd_u_star_4, psd_dataframe_upper_mass_wd_u_star_6, psd_dataframe_upper_wd_u_star_avg_dlogd, psd_dataframe_upper_wd_u_star_avg_dlogd_4, psd_dataframe_upper_wd_u_star_avg_dlogd_6, se_psd_dataframe_upper_wd_u_star_avg_dlogd, se_psd_dataframe_upper_wd_u_star_avg_dlogd_4, se_psd_dataframe_upper_wd_u_star_avg_dlogd_6, psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim, psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim_4, psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim_6, se_psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim_4, se_psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_psd_dataframe_upper_wd_u_star_avg_dlogd, nb_samples_psd_dataframe_upper_wd_u_star_avg_dlogd_4, nb_samples_psd_dataframe_upper_wd_u_star_avg_dlogd_6, psd_dataframe_upper_mass_wd_u_star_avg_dlogd, psd_dataframe_upper_mass_wd_u_star_avg_dlogd_4, psd_dataframe_upper_mass_wd_u_star_avg_dlogd_6, se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd, se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_4, se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_6, psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim, psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim_4, psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim_6, se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim_4, se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_psd_dataframe_upper_mass_wd_u_star_avg_dlogd, nb_samples_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_4, nb_samples_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_6 = mean_fidas(
    #    u_star_law, psd_dataframe_upper, psd_dataframe_upper_mass, F_diffusive_nb, F_diffusive_mass, sdir_avg15min,
    #    limits_sectors, dlogd, '', lower_limit_PSD_bin, upper_limit_PSD_bin, same_val_as_flux=False,
    #    cut_10microns=False, mean_norm_as_flux=False)

    # ####We calculate the mean wind speed associated to each friction velocity interval
    # wspd_avg15min['intervals'] = u_star_la_diff_flux['intervals']
    # mean_wspd_u_star=wspd_avg15min.groupby(['intervals'])['wspd02'].mean()
    # #We create a column with the fetch length
    # wspd_avg15min['fetch']=np.nan
    # wspd_avg15min.fetch[((sdir_avg15min.sdir02 >= 330) & (sdir_avg15min.sdir02 <= 360)) |
    #                     ((sdir_avg15min.sdir02 >= 0) & (sdir_avg15min.sdir02 < 150))]=10000
    # wspd_avg15min.fetch[((sdir_avg15min.sdir02 >= 150) & (sdir_avg15min.sdir02 < 330))]=60000
    #
    # labs_ustar=['(0.0, 0.05]', '(0.05, 0.1]', '(0.1, 0.15]', '(0.15, 0.2]',
    # '(0.2, 0.25]', '(0.25, 0.3]', '(0.3, 0.35]', '(0.35, 0.43]']
    # wspd_avg15min['mean_w02_u_star'] = np.nan
    # for i in labs_ustar:
    #     wspd_avg15min.mean_w02_u_star[wspd_avg15min['intervals'] ==i] = mean_wspd_u_star[i]
    #
    # #wspd_avg15min['iterations'] = ((((wspd_avg15min.fetch / wspd_avg15min.mean_w02_u_star)) / 60) / 15).round()
    #
    # #Test with 2 iterations everywhere
    # wspd_avg15min['iterations'] = 4
    # wspd_avg15min.iloc[wspd_avg15min.mean_w02_u_star.isna().to_numpy().nonzero()[0], -1] = np.nan
    # #We load the psd from the upper and lower fidas
    # path_lower= [common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190903_111500.nc',
    #              common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190907_111500.nc']
    # path_upper= [common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190903_111500.nc',
    #             common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190907_111500.nc']
    # psd_dataframe_upper_test = pd.DataFrame()
    # psd_dataframe_lower_test = pd.DataFrame()
    #
    # #We open and combine both files (from 3rd to 7th Sept and from 7th Sept to 1st Oct)
    # for i in range(len(path_lower)):
    #     ### We open all the netcdf files of the campaign and save each one in one element of a list (array of arrays)
    #     psd_dataframe_upper_aux, diameters_test = open_psd_level2_netcdf(path_upper[i])
    #     psd_dataframe_lower_aux, diameters_test = open_psd_level2_netcdf(path_lower[i])
    #     psd_dataframe_upper_test = psd_dataframe_upper_test.append(psd_dataframe_upper_aux)
    #     psd_dataframe_lower_test = psd_dataframe_lower_test.append(psd_dataframe_lower_aux)
    #
    # del psd_dataframe_upper_aux, psd_dataframe_lower_aux
    # #We fill the gaps between files with nans
    # psd_dataframe_upper_test = psd_dataframe_upper_test.reindex(pd.date_range(start=psd_dataframe_upper_test.index[0], end=psd_dataframe_upper_test.index[-1], freq='15min'))
    # psd_dataframe_lower_test = psd_dataframe_lower_test.reindex(pd.date_range(start=psd_dataframe_lower_test.index[0], end=psd_dataframe_lower_test.index[-1], freq='15min'))
    #
    # #We replace -9999 values by nans
    # psd_dataframe_upper_test = psd_dataframe_upper_test.replace(-9999, np.nan)
    # psd_dataframe_lower_test = psd_dataframe_lower_test.replace(-9999, np.nan)
    # #We want the sqrt(dmin*dmax) as diam_mean
    # diameters_test['diam_mean'] = np.sqrt(diameters_test.diam_min * diameters_test.diam_max)
    #
    # psd_dataframe_upper_test = psd_dataframe_upper_test.loc[interval_of_study_start:interval_of_study_end]
    # psd_dataframe_lower_test = psd_dataframe_lower_test.loc[interval_of_study_start:interval_of_study_end]
    #
    # psd_dataframe_upper_test = psd_dataframe_upper_test.iloc[:, 10:73]
    # psd_dataframe_upper_test = psd_dataframe_upper_test.T.reset_index(drop=True).T
    # psd_dataframe_lower_test = psd_dataframe_lower_test.iloc[:, 10:73]
    # psd_dataframe_lower_test = psd_dataframe_lower_test.T.reset_index(drop=True).T
    # diameters_test = diameters_test[10:73].reset_index(drop=True)
    #
    # #We correct the systematic deviation of the upper fidas using the intercomparison period
    # lambdas_nb, lambdas_mass, std_random_dev_nb, std_random_dev_mass, a_nb, b_nb, a_mass, b_mass = lamda_and_random_dev_calc(
    #     local,
    #     limit_lambda=False,
    #     aggreg_int=False)
    # psd_dataframe_upper_test_corrected = psd_dataframe_upper_test * lambdas_nb
    #
    # #We create an iterative procedure to correct the concentrations of the fidas removing the influence of the dry deposition
    # z = pd.DataFrame({'upper': [3.47] * psd_dataframe_upper_test_corrected.shape[0], 'lower': [1.83] * psd_dataframe_upper_test_corrected.shape[0]}, index=psd_dataframe_upper_test_corrected.index)
    # z.lower[z.index[0]:z.index[380]] = 1.69
    # dt=900 #Each timestamp is each 15min
    #
    # psd_dataframe_lower_test_orig=copy.deepcopy(psd_dataframe_lower_test)
    # psd_dataframe_upper_test_orig = copy.deepcopy(psd_dataframe_upper_test_corrected)
    # for i in range(len(psd_dataframe_lower_test)):
    #     #print(psd_dataframe_lower.index[i])
    #     if wspd_avg15min.iterations[i]>0:
    #         for j in range(int(wspd_avg15min.iterations[i])):
    #             print(wspd_avg15min.iterations[i],j)
    #             psd_dataframe_lower_test.iloc[i,:]=psd_dataframe_lower_test.iloc[i,:]+psd_dataframe_lower_test.iloc[i,:]*VDDP1.iloc[i,:]*dt/z.lower[i]
    #             psd_dataframe_upper_test_corrected.iloc[i, :] = psd_dataframe_upper_test_corrected.iloc[i, :] + psd_dataframe_upper_test_corrected.iloc[i,
    #                                                                             :] * VDDP1.iloc[i, :] * dt / z.upper[i]
    #     else:
    #         psd_dataframe_lower_test.iloc[i, :]=np.nan
    #         psd_dataframe_upper_test_corrected.iloc[i, :]=np.nan
    #
    # #We recalculate the diffusive flux with the new concentrations
    # correction_heavy_1m_rec,cte_uncert_rec,Z0S1_rec,VDDP2_rec, F_diffusive_nb_rec, F_diffusive_mass_rec, F_diffusive_nb_without_heavy_correction_rec, F_diffusive_mass_without_heavy_correction_rec, deposition_flux_nb_rec, deposition_flux_mass_rec, a_upper_inst_F_rec, b_upper_inst_F_rec, c_upper_inst_F_rec, C_r_nb_upper_inst_F_rec, C_r_upper_inst_F_rec, F_c_nb_rec, F_c_mass_rec, surf_deposition_flux_nb_upper_inst_F_rec, surf_deposition_flux_mass_upper_inst_F_rec, dust_flux_nb_inst_F_rec, dust_flux_mass_inst_F_rec, diameters_fluxes_rec = calculations_dust_fluxes(
    #     False,local,method,dust_shape,ref_ind,diameters_test,psd_dataframe_upper_test_corrected,psd_dataframe_lower_test,method=1, z0_type='instant', model='Freire', lower_limit_PSD_bin=10, upper_limit_PSD_bin=73, limit_int=True,heavy_corr=False,
    #     aggreg_int=False, corrected_val=False, friction_vel='law', only_pos_val=False)
    #
    # #For the first paper we use F_diffusive without correction for heavy particle
    # #For shortening the name I impose the following:
    # F_diffusive_nb_rec=F_diffusive_nb_without_heavy_correction_rec
    # F_diffusive_mass_rec=F_diffusive_mass_without_heavy_correction_rec
    #
    # #We transform psd from number to mass in micrograms/m³
    # psd_dataframe_upper_test_corrected['Cn'] = psd_dataframe_upper_test_corrected.iloc[:, 0:(psd_dataframe_upper_test_corrected.shape[1])].sum(axis=1,min_count=1)
    # psd_dataframe_upper_mass_test = PSD_in_mass(psd_dataframe_upper_test_corrected, diameters_test,'log_mean')
    # psd_dataframe_upper_test_corrected=psd_dataframe_upper_test_corrected*pow(10, 6)#we transform Particles/cm³ to Particles/m³
    #
    # psd_dataframe_lower_test['Cn'] = psd_dataframe_lower_test.iloc[:, 0:(psd_dataframe_lower_test.shape[1])].sum(axis=1,min_count=1)
    # psd_dataframe_lower_mass_test = PSD_in_mass(psd_dataframe_lower_test, diameters_test,'log_mean')
    # psd_dataframe_lower_test=psd_dataframe_lower_test*pow(10, 6)#we transform Particles/cm³ to Particles/m³
    #
    #
    # psd_dataframe_upper_test_corrected, psd_dataframe_lower_test, F_diffusive_nb_rec, deposition_flux_nb_rec, diameters_test_rec = aggregation_intervals(
    #     psd_dataframe_upper_test_corrected,
    #     psd_dataframe_lower_test, F_diffusive_nb_rec, deposition_flux_nb_rec, diameters_test, nb_group_int, last_col=True)
    # psd_dataframe_upper_mass_test, psd_dataframe_lower_mass_test, F_diffusive_mass_rec, deposition_flux_mass_rec, diameters_test_rec = aggregation_intervals(
    #     psd_dataframe_upper_mass_test,
    #     psd_dataframe_lower_mass_test, F_diffusive_mass_rec, deposition_flux_mass_rec, diameters_test, nb_group_int,
    #     last_col=True)
    #
    # t = 1
    # psd_dataframe_upper_test_corrected.iloc[:, 0:t] = np.nan
    # psd_dataframe_upper_mass_test.iloc[:, 0:t] = np.nan
    # psd_dataframe_lower_test.iloc[:, 0:t] = np.nan
    # psd_dataframe_lower_mass_test.iloc[:, 0:t] = np.nan
    # F_diffusive_nb_rec.iloc[:, 0:t] = np.nan
    # F_diffusive_mass_rec.iloc[:, 0:t] = np.nan
    #
    # # In case we integrate intervals we need to calculate Cn and Cn_mass otherwise it is already calculated
    # psd_dataframe_upper_test_corrected['Cn'] = psd_dataframe_upper_test_corrected.iloc[:, 0:(psd_dataframe_upper_test_corrected.shape[1])].sum(axis=1, min_count=1)
    # psd_dataframe_upper_mass_test['Cn_mass'] = psd_dataframe_upper_mass_test.iloc[:, 0:(psd_dataframe_upper_mass_test.shape[1])].sum(
    #     axis=1, min_count=1)
    # psd_dataframe_lower_test['Cn'] = psd_dataframe_lower_test.iloc[:, 0:(psd_dataframe_lower_test.shape[1])].sum(axis=1, min_count=1)
    # psd_dataframe_lower_mass_test['Cn_mass'] = psd_dataframe_lower_mass_test.iloc[:, 0:(psd_dataframe_lower_mass_test.shape[1])].sum(
    #     axis=1, min_count=1)
    # F_diffusive_nb_rec['Cn'] = F_diffusive_nb_rec.iloc[:, 0:(F_diffusive_nb_rec.shape[1])].sum(axis=1, min_count=1)
    # F_diffusive_mass_rec['Cn_mass'] = F_diffusive_mass_rec.iloc[:, 0:(F_diffusive_mass_rec.shape[1])].sum(axis=1, min_count=1)
    #
    # #We recalculate the diffusive flux per wind direction sector and friction velocity interval
    # u_star_la_diff_flux_rec, u_star_law_haboob4sept_diff_flux_rec, u_star_law_haboob6sept_diff_flux_rec, correction_heavy_1m_rec, nb_samples_unc_rec, total_error_nb_rec, total_error_nb_norm_rec, total_error_mass_rec, total_error_mass_norm_rec, total_error_nb_4_rec, total_error_nb_norm_4_rec, total_error_mass_4_rec, total_error_mass_norm_4_rec, total_error_nb_6_rec, total_error_nb_norm_6_rec, total_error_mass_6_rec, total_error_mass_norm_6_rec, F_diffusive_nb_wd_u_star_rec, F_diffusive_nb_wd_u_star_4_rec, F_diffusive_nb_wd_u_star_6_rec, F_diffusive_mass_wd_u_star_rec, F_diffusive_mass_wd_u_star_4_rec, F_diffusive_mass_wd_u_star_6_rec, F_diffusive_nb_wd_u_star_avg_dlogd_rec, F_diffusive_nb_wd_u_star_avg_dlogd_4_rec, F_diffusive_nb_wd_u_star_avg_dlogd_6_rec, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_rec, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4_rec, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6_rec, se_F_diffusive_nb_wd_u_star_avg_dlogd_rec, se_F_diffusive_nb_wd_u_star_avg_dlogd_4_rec, se_F_diffusive_nb_wd_u_star_avg_dlogd_6_rec, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_rec, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4_rec, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6_rec, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_rec, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_4_rec, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_6_rec, F_diffusive_mass_wd_u_star_avg_dlogd_rec, F_diffusive_mass_wd_u_star_avg_dlogd_4_rec, F_diffusive_mass_wd_u_star_avg_dlogd_6_rec, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_rec, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4_rec, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6_rec, se_F_diffusive_mass_wd_u_star_avg_dlogd_rec, se_F_diffusive_mass_wd_u_star_avg_dlogd_4_rec, se_F_diffusive_mass_wd_u_star_avg_dlogd_6_rec, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_rec, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4_rec, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6_rec, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_rec, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_4_rec, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_6_rec, flux_random_uncert_nb_wd_u_star_avg_dlogd_rec, flux_random_uncert_mass_wd_u_star_avg_dlogd_rec, flux_random_uncert_nb_wd_u_star_avg_dlogd_norm_rec, flux_random_uncert_mass_wd_u_star_avg_dlogd_norm_rec, flux_random_uncert_nb_wd_u_star_avg_dlogd_4_rec, flux_random_uncert_mass_wd_u_star_avg_dlogd_4_rec, flux_random_uncert_nb_wd_u_star_avg_dlogd_4_norm_rec, flux_random_uncert_mass_wd_u_star_avg_dlogd_4_norm_rec, flux_random_uncert_nb_wd_u_star_avg_dlogd_6_rec, flux_random_uncert_mass_wd_u_star_avg_dlogd_6_rec, flux_random_uncert_nb_wd_u_star_avg_dlogd_6_norm_rec, flux_random_uncert_mass_wd_u_star_avg_dlogd_6_norm_rec = mean_diff_flux(
    #     correction_heavy_1m, correction_fidasU, dlogd, lower_limit_PSD_bin, flux_uncert_nb, flux_uncert_mass,
    #     F_diffusive_nb_rec, F_diffusive_mass_rec, limits_sectors, u_star_law, type_val='', norm_as_fidas=True)

#########################################################################
    #Remember to comment for the final code
    #We want to test
    # Test 13feb2023 we consider Fdiffusive_nb_without_heavy_correction as if it was F_emission for that we recalculate the diffusive flux
    # F_emission+Fdep_surf=F_diff+F_depz1
    # F_emission=F_diff+c1*(vset+1/(Ra+Rb+RaRbvset))-vset*c1=F_diff+c1/(Ra+Rb+RaRbvset)
    #Specify the path of the file that you want to open
#     if corrected_val==True:
#         path_lower = [
#             common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190903_111500_corrected.nc',
#             common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190907_111500_corrected.nc']
#     else:
#         path_lower= [common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190903_111500.nc', common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190907_111500.nc']
#
#     path_upper = [
#         common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190903_111500.nc',
#         common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190907_111500.nc']
#     psd_dataframe_upper2 = pd.DataFrame()
#     psd_dataframe_lower2 = pd.DataFrame()
#
#     #We open and combine both files (from 3rd to 7th Sept and from 7th Sept to 1st Oct)
#     for i in range(len(path_lower)):
#         ### We open all the netcdf files of the campaign and save each one in one element of a list (array of arrays)
#         psd_dataframe_upper_aux, diameters_original = open_psd_level2_netcdf(path_upper[i])
#         psd_dataframe_lower_aux, diameters_original = open_psd_level2_netcdf(path_lower[i])
#         psd_dataframe_upper2 = psd_dataframe_upper2.append(psd_dataframe_upper_aux)
#         psd_dataframe_lower2 = psd_dataframe_lower2.append(psd_dataframe_lower_aux)
#
#     del psd_dataframe_upper_aux, psd_dataframe_lower_aux
#     #We fill the gaps between files with nans
#     psd_dataframe_upper2 = psd_dataframe_upper2.reindex(pd.date_range(start=psd_dataframe_upper2.index[0], end=psd_dataframe_upper2.index[-1], freq='15min'))
#     psd_dataframe_lower2 = psd_dataframe_lower2.reindex(pd.date_range(start=psd_dataframe_lower2.index[0], end=psd_dataframe_lower2.index[-1], freq='15min'))
#
#     #We replace -9999 values by nans
#     psd_dataframe_upper2 = psd_dataframe_upper2.replace(-9999, np.nan)
#     psd_dataframe_lower2 = psd_dataframe_lower2.replace(-9999, np.nan)
#
#     #We want the sqrt(dmin*dmax) as diam_mean
#     diameters_original['diam_mean'] = np.sqrt(diameters_original.diam_min * diameters_original.diam_max)
#     psd_dataframe_upper2 = psd_dataframe_upper2.iloc[:, 10:73]
#     psd_dataframe_upper2 = psd_dataframe_upper2.T.reset_index(drop=True).T
#     psd_dataframe_lower2 = psd_dataframe_lower2.iloc[:, 10:73]
#     psd_dataframe_lower2 = psd_dataframe_lower2.T.reset_index(drop=True).T
#     diameters_original = diameters_original[10:73].reset_index(drop=True)
#     interval_of_study_start = '2019-09-04 00:00:00'
#     interval_of_study_end = '2019-10-01 08:00:00'
#     psd_dataframe_upper2 = psd_dataframe_upper2.loc[interval_of_study_start:interval_of_study_end]
#     psd_dataframe_lower2 = psd_dataframe_lower2.loc[interval_of_study_start:interval_of_study_end]
#
#     correction_heavy,cte_uncert,Z0S12, psd_intermediate_nb2, psd_intermediate_mass2, terminal_vel_avg15min2, VDDP1, F_diffusive_nb2, F_diffusive_mass2, F_diffusive_nb_without_heavy_correction2, F_diffusive_mass_without_heavy_correction2, deposition_flux_nb2, deposition_flux_mass2, F_c_nb2, F_c_mass2, deposition_flux_nb_dry_dep, deposition_flux_mass_dry_dep, dust_flux_nb_dd2, dust_flux_mass_dd2, diameters2 = calculations_dust_fluxes(
#         correction_fidasU,local,method, dust_shape, ref_ind,diameters_original,psd_dataframe_upper2,psd_dataframe_lower2,method=2, z0_type='', model='', lower_limit_PSD_bin=10, upper_limit_PSD_bin=73,
#         limit_int=True, heavy_corr=False,aggreg_int=False, corrected_val=False, friction_vel='law', only_pos_val=False,new_test=True)
#     #We select only the timestamps we used for the diffusive flux, this means using the timestamps that do not have a nan in u_star_la_diff_flux
#     #except for the haboob values
#     #We assign a 2 of all timestamps from haboobs
#     u_star_la_diff_flux.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00'] = 2
#     u_star_la_diff_flux.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] = 2
#     F_diffusive_nb_without_heavy_correction2.iloc[u_star_la_diff_flux.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
#     F_diffusive_mass_without_heavy_correction2.iloc[u_star_la_diff_flux.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
#     #We transform psd from number to mass in micrograms/m³
#     psd_dataframe_upper2['Cn'] = psd_dataframe_upper2.iloc[:, 0:(psd_dataframe_upper2.shape[1])].sum(axis=1,min_count=1)
#     psd_dataframe_upper_mass2 = PSD_in_mass(psd_dataframe_upper2, diameters_original,'log_mean')
#     psd_dataframe_upper2=psd_dataframe_upper2*pow(10, 6)#we transform Particles/cm³ to Particles/m³
#
#     psd_dataframe_lower2['Cn'] = psd_dataframe_lower2.iloc[:, 0:(psd_dataframe_lower2.shape[1])].sum(axis=1,min_count=1)
#     psd_dataframe_lower_mass2 = PSD_in_mass(psd_dataframe_lower2, diameters_original,'log_mean')
#     psd_dataframe_lower2=psd_dataframe_lower2*pow(10, 6)#we transform Particles/cm³ to Particles/m³
#
#     #We integrate the bins and we remove the first inefficient bins
#     psd_dataframe_upper2, psd_dataframe_lower2, F_diffusive_nb_without_heavy_correction2, deposition_flux_nb2, diameters2 = aggregation_intervals(
#         psd_dataframe_upper2,
#         psd_dataframe_lower2, F_diffusive_nb_without_heavy_correction2, deposition_flux_nb_dry_dep, diameters_original, nb_group_int, last_col=True)
#
#     psd_dataframe_upper_mass2, psd_dataframe_lower_mass2, F_diffusive_mass_without_heavy_correction2, deposition_flux_mass2, diameters_2 = aggregation_intervals(
#         psd_dataframe_upper_mass2,
#         psd_dataframe_lower_mass2, F_diffusive_mass_without_heavy_correction2, deposition_flux_mass_dry_dep, diameters_original, nb_group_int, last_col=True)
#
#
#     t = 1
#     F_diffusive_nb_without_heavy_correction2.iloc[:, 0:t] = np.nan
#     F_diffusive_mass_without_heavy_correction2.iloc[:, 0:t] = np.nan
#
#     #We need to recalculate Cn and Cn_mass because we have deleted the values of bins below 0.26 microns
#     #In case we integrate intervals we need to calculate Cn and Cn_mass otherwise it is already calculated
#     F_diffusive_nb_without_heavy_correction2['Cn'] = F_diffusive_nb_without_heavy_correction2.iloc[:, 0:(F_diffusive_nb_without_heavy_correction2.shape[1])-1].sum(axis=1,min_count=1)
#     F_diffusive_mass_without_heavy_correction2['Cn_mass'] = F_diffusive_mass_without_heavy_correction2.iloc[:, 0:(F_diffusive_mass_without_heavy_correction2.shape[1])-1].sum(axis=1,min_count=1)
#
#     u_star_la_diff_flux, u_star_law_haboob4sept_diff_flux, u_star_law_haboob6sept_diff_flux, correction_heavy_1m_after2, nb_samples_unc, total_error_nb, total_error_nb_norm, total_error_mass, total_error_mass_norm, total_error_nb_4, total_error_nb_norm_4, total_error_mass_4, total_error_mass_norm_4, total_error_nb_6, total_error_nb_norm_6, total_error_mass_6, total_error_mass_norm_6, F_diffusive_nb_wd_u_star, F_diffusive_nb_wd_u_star_4, F_diffusive_nb_wd_u_star_6, F_diffusive_mass_wd_u_star, F_diffusive_mass_wd_u_star_4, F_diffusive_mass_wd_u_star_6, F_diffusive_nb_wd_u_star_avg_dlogd, F_diffusive_nb_wd_u_star_avg_dlogd_4, F_diffusive_nb_wd_u_star_avg_dlogd_6, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6, se_F_diffusive_nb_wd_u_star_avg_dlogd, se_F_diffusive_nb_wd_u_star_avg_dlogd_4, se_F_diffusive_nb_wd_u_star_avg_dlogd_6, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_4, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_6, F_diffusive_mass_wd_u_star_avg_dlogd, F_diffusive_mass_wd_u_star_avg_dlogd_4, F_diffusive_mass_wd_u_star_avg_dlogd_6, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6, se_F_diffusive_mass_wd_u_star_avg_dlogd, se_F_diffusive_mass_wd_u_star_avg_dlogd_4, se_F_diffusive_mass_wd_u_star_avg_dlogd_6, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_4, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_6, flux_random_uncert_nb_wd_u_star_avg_dlogd, flux_random_uncert_mass_wd_u_star_avg_dlogd, flux_random_uncert_nb_wd_u_star_avg_dlogd_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_norm, flux_random_uncert_nb_wd_u_star_avg_dlogd_4, flux_random_uncert_mass_wd_u_star_avg_dlogd_4, flux_random_uncert_nb_wd_u_star_avg_dlogd_4_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_4_norm, flux_random_uncert_nb_wd_u_star_avg_dlogd_6, flux_random_uncert_mass_wd_u_star_avg_dlogd_6, flux_random_uncert_nb_wd_u_star_avg_dlogd_6_norm, flux_random_uncert_mass_wd_u_star_avg_dlogd_6_norm = mean_diff_flux(
#         correction_heavy_1m, correction_fidasU, dlogd, lower_limit_PSD_bin, flux_uncert_nb, flux_uncert_mass,
#         F_diffusive_nb_without_heavy_correction2, F_diffusive_mass_without_heavy_correction2, limits_sectors, u_star_law, type_val='', norm_as_fidas=True)
# ##################################################################################
#

    #########################################################################
    # Remember to comment for the final code
    # We want to test
    # Test 15feb2023
    #We run the code and obtained the timestamps in which there was diffusive flux
    #Now we want to calculate dCL and dCU with the mean concentrations per friction velocity interval
    #but selecting only the timestamps we used for the diffusive flux
    # u_star_la, u_star_law_haboob4sept, u_star_law_haboob6sept, psd_dataframe_lower_wd_u_star, psd_dataframe_lower_wd_u_star_4, psd_dataframe_lower_wd_u_star_6, psd_dataframe_lower_mass_wd_u_star, psd_dataframe_lower_mass_wd_u_star_4, psd_dataframe_lower_mass_wd_u_star_6, psd_dataframe_lower_wd_u_star_avg_dlogd, psd_dataframe_lower_wd_u_star_avg_dlogd_4, psd_dataframe_lower_wd_u_star_avg_dlogd_6, se_psd_dataframe_lower_wd_u_star_avg_dlogd, se_psd_dataframe_lower_wd_u_star_avg_dlogd_4, se_psd_dataframe_lower_wd_u_star_avg_dlogd_6, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_6, psd_dataframe_lower_mass_wd_u_star_avg_dlogd, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6=mean_fidas(
    #    u_star_law,psd_dataframe_lower, psd_dataframe_lower_mass,F_diffusive_nb,F_diffusive_mass,sdir_avg15min,limits_sectors, dlogd,'all_bins_positive',lower_limit_PSD_bin,upper_limit_PSD_bin,same_val_as_flux=True,cut_10microns=False,mean_norm_as_flux=False)
    #
    # #We do the same but for upper fidas correcting the systematic error
    # u_star_la, u_star_law_haboob4sept, u_star_law_haboob6sept, psd_dataframe_upper_wd_u_star, psd_dataframe_upper_wd_u_star_4, psd_dataframe_upper_wd_u_star_6, psd_dataframe_upper_mass_wd_u_star, psd_dataframe_upper_mass_wd_u_star_4, psd_dataframe_upper_mass_wd_u_star_6, psd_dataframe_upper_wd_u_star_avg_dlogd, psd_dataframe_upper_wd_u_star_avg_dlogd_4, psd_dataframe_upper_wd_u_star_avg_dlogd_6, se_psd_dataframe_upper_wd_u_star_avg_dlogd, se_psd_dataframe_upper_wd_u_star_avg_dlogd_4, se_psd_dataframe_upper_wd_u_star_avg_dlogd_6, psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim, psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim_4, psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim_6, se_psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim_4, se_psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_psd_dataframe_upper_wd_u_star_avg_dlogd, nb_samples_psd_dataframe_upper_wd_u_star_avg_dlogd_4, nb_samples_psd_dataframe_upper_wd_u_star_avg_dlogd_6, psd_dataframe_upper_mass_wd_u_star_avg_dlogd, psd_dataframe_upper_mass_wd_u_star_avg_dlogd_4, psd_dataframe_upper_mass_wd_u_star_avg_dlogd_6, se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd, se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_4, se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_6, psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim, psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim_4, psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim_6, se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim_4, se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_psd_dataframe_upper_mass_wd_u_star_avg_dlogd, nb_samples_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_4, nb_samples_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_6=mean_fidas(
    #    u_star_law,psd_dataframe_upper, psd_dataframe_upper_mass,F_diffusive_nb,F_diffusive_mass,sdir_avg15min,limits_sectors, dlogd,'all_bins_positive',lower_limit_PSD_bin,upper_limit_PSD_bin,same_val_as_flux=True,cut_10microns=False,mean_norm_as_flux=False)
    #
    # cLwest_minus_cLeast = dlogd * (psd_dataframe_lower_wd_u_star_avg_dlogd[1] - psd_dataframe_lower_wd_u_star_avg_dlogd[0])
    # cUwest_minus_cUeast = dlogd * (psd_dataframe_upper_wd_u_star_avg_dlogd[1] - psd_dataframe_upper_wd_u_star_avg_dlogd[0])
    #
    # cLwest_minus_cLeast_mass = dlogd * (psd_dataframe_lower_mass_wd_u_star_avg_dlogd[1] - psd_dataframe_lower_mass_wd_u_star_avg_dlogd[0])
    # cUwest_minus_cUeast_mass = dlogd * (psd_dataframe_upper_mass_wd_u_star_avg_dlogd[1] - psd_dataframe_upper_mass_wd_u_star_avg_dlogd[0])
    #
    #
    # def calculate_mean_wind_per_friction_vel_wind_dir_dust_event_type(wspd_avg15mi,u_star_la_diff_flu,u_star_law,sdir_avg15min, limits_sectors):
    #     # We also want to obtain the mean wind speed at 2m for the different friction velocity intervals and wind directions and haboob and regular events
    #     # Mean wind for each friction velocity interval at 2m and per wind direction sector:
    #     # We also want to obtain the mean wind speed at 2m for the different friction velocity intervals and wind directions and haboob and regular events
    #     # Mean wind for each friction velocity interval at 2m and per wind direction sector:
    #     u_star_la_diff_flux=copy.deepcopy(u_star_la_diff_flu)
    #     u = copy.deepcopy(wspd_avg15mi)
    #     u.iloc[u_star_la_diff_flux.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan #We only select the timestamps when there is diffusive flux
    #     u = u.wspd02 #We only select the wind at 2m
    #     u.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00'] = np.nan
    #     u.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] = np.nan
    #     u_haboob6sept = copy.deepcopy(wspd_avg15mi)
    #     u_haboob6sept = u_haboob6sept.wspd02
    #     #We want to isolate the timestamps of the haboob in which the diffusive flux was completely positive
    #     #I do it manually I checked and we have a positive diff flux in all bins
    #     # from 6/09/2019 15:30:00 until 18:15:00 both included
    #     u_haboob6sept.loc['2019-09-04 00:00:00+00:00':'2019-09-06 15:30:00+00:00'] = np.nan
    #     u_haboob6sept.loc['2019-09-06 18:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan
    #     u_haboob4sept = copy.deepcopy(wspd_avg15mi)
    #     #We want to isolate the timestamps of the haboob in which the diffusive flux was completely positive
    #     #I do it manually I checked and we have a positive diff flux in all bins
    #     # from 4/09/2019 19:15:00 until 22:15:00 both included
    #     u_haboob4sept = u_haboob4sept.wspd02
    #     u_haboob4sept.loc['2019-09-04 00:00:00+00:00':'2019-09-04 19:00:00+00:00'] = np.nan
    #     u_haboob4sept.loc['2019-09-04 22:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan
    #
    #     u_star_la = copy.deepcopy(u_star_law)
    #     u_star_la.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00'] = np.nan
    #     u_star_la.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] = np.nan
    #
    #     u_star_law_haboob6sept = copy.deepcopy(u_star_law)
    #     u_star_law_haboob6sept.loc['2019-09-04 00:00:00+00:00':'2019-09-06 15:30:00+00:00'] = np.nan
    #     u_star_law_haboob6sept.loc['2019-09-06 18:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan
    #
    #     u_star_law_haboob4sept = copy.deepcopy(u_star_law)
    #     u_star_law_haboob4sept.loc['2019-09-04 00:00:00+00:00':'2019-09-04 19:00:00+00:00'] = np.nan
    #     u_star_law_haboob4sept.loc['2019-09-04 22:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan
    #
    #     # We create intervals of friction velocity
    #     u_star_la['intervals'] = pd.cut(u_star_la.u_star_law,
    #                                     bins=[0, 0.05, 0.1, 0.15, 0.20, 0.25, 0.30, 0.35, 0.43]).astype(str)
    #     u_star_law_haboob6sept['intervals'] = pd.cut(u_star_law_haboob6sept.u_star_law,
    #                                                  bins=[0.30, 0.35, 0.43, 0.60]).astype(str)
    #     u_star_law_haboob4sept['intervals'] = pd.cut(u_star_law_haboob4sept.u_star_law,
    #                                                  bins=[0.20, 0.2728, 0.31, 0.35]).astype(str)
    #
    #     def timestamps_friction_vel_intervals(u_star_law):
    #         index_0_005 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.0, 0.05]')[0], 0].index
    #         index_005_01 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.05, 0.1]')[0], 0].index
    #         index_01_015 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.1, 0.15]')[0], 0].index
    #         index_015_02 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.15, 0.2]')[0], 0].index
    #         index_020_025 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.2, 0.25]')[0], 0].index
    #         index_025_030 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.25, 0.3]')[0], 0].index
    #         index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.3, 0.35]')[0], 0].index
    #         index_035_043 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.35, 0.43]')[0], 0].index
    #
    #         # We join in a list of list all the timesteps
    #         indexes_timestamps = []
    #         indexes_timestamps.append([index_0_005])
    #         indexes_timestamps.append([index_005_01])
    #         indexes_timestamps.append([index_01_015])
    #         indexes_timestamps.append([index_015_02])
    #         indexes_timestamps.append([index_020_025])
    #         indexes_timestamps.append([index_025_030])
    #         indexes_timestamps.append([index_030_035])
    #         indexes_timestamps.append([index_035_043])
    #         return indexes_timestamps
    #
    #
    #     indexes_timestamps = timestamps_friction_vel_intervals(u_star_la)
    #
    #
    #     def timestamps_friction_vel_intervalshaboob6sept(u_star_law):
    #         index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.3, 0.35]')[0], 0].index
    #         index_035_043 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.35, 0.43]')[0], 0].index
    #         index_043_060 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.43, 0.6]')[0], 0].index
    #         # We join in a list of list all the timesteps
    #         indexes_timestamps = []
    #         indexes_timestamps.append([index_030_035])
    #         indexes_timestamps.append([index_035_043])
    #         indexes_timestamps.append([index_043_060])
    #         return indexes_timestamps
    #
    #
    #     indexes_timestamps6sept = timestamps_friction_vel_intervalshaboob6sept(u_star_law_haboob6sept)
    #
    #
    #     def timestamps_friction_vel_intervalshaboob4sept(u_star_law):
    #         index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.2, 0.273]')[0], 0].index
    #         index_035_043 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.273, 0.31]')[0], 0].index
    #         index_043_060 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.31, 0.35]')[0], 0].index
    #         # We join in a list of list all the timesteps
    #         indexes_timestamps = []
    #         indexes_timestamps.append([index_030_035])
    #         indexes_timestamps.append([index_035_043])
    #         indexes_timestamps.append([index_043_060])
    #         return indexes_timestamps
    #
    #
    #     indexes_timestamps4sept = timestamps_friction_vel_intervalshaboob4sept(u_star_law_haboob4sept)
    #
    #     u_wd = variable_classified_per_wd(u, sdir_avg15min, limits_sectors)
    #     u_wd_u_star = variable_classified_per_wd_per_interval_ustar(u_wd, limits_sectors, indexes_timestamps)
    #     mean_u_wd_u_star=mean_variable_classified_per_wd_per_interval_ustar(u_wd_u_star,limits_sectors,indexes_timestamps)
    #
    #     u_haboob6sept_wd = variable_classified_per_wd(u_haboob6sept, sdir_avg15min, limits_sectors)
    #     u_haboob6sept_wd_u_star = variable_classified_per_wd_per_interval_ustar(u_haboob6sept_wd, limits_sectors, indexes_timestamps6sept)
    #     mean_u_haboob6sept_wd_u_star=mean_variable_classified_per_wd_per_interval_ustar(u_haboob6sept_wd_u_star,limits_sectors,indexes_timestamps6sept)
    #
    #     u_haboob4sept_wd = variable_classified_per_wd(u_haboob4sept, sdir_avg15min, limits_sectors)
    #     u_haboob4sept_wd_u_star = variable_classified_per_wd_per_interval_ustar(u_haboob4sept_wd, limits_sectors, indexes_timestamps4sept)
    #     mean_u_haboob4sept_wd_u_star=mean_variable_classified_per_wd_per_interval_ustar(u_haboob4sept_wd_u_star,limits_sectors,indexes_timestamps4sept)
    #
    #     return mean_u_wd_u_star,mean_u_haboob6sept_wd_u_star,mean_u_haboob4sept_wd_u_star
    #
    # mean_u_wd_u_star,mean_u_haboob6sept_wd_u_star,mean_u_haboob4sept_wd_u_star=calculate_mean_wind_per_friction_vel_wind_dir_dust_event_type(wspd_avg15min,u_star_la_diff_flux,u_star_law,sdir_avg15min, limits_sectors)
    #
    # #Heights of the two fidas
    # z = pd.DataFrame({'upper': [3.47] * u_star_law.shape[0], 'lower': [1.83] * u_star_law.shape[0]}, index=u_star_law.index)
    # z.lower.loc['2019-09-04 00:00:00':'2019-09-07 10:15:00'] = 1.69
    #
    #
    # dx=5000
    # M = ((cLwest_minus_cLeast / dx) + (cUwest_minus_cUeast / dx)) * (3.47 - 1.83) / 2
    # M_mass = ((cLwest_minus_cLeast_mass / dx) + (cUwest_minus_cUeast_mass / dx)) * (3.47 - 1.83) / 2
    # N_per_wd = list(range(2))
    # N_mass_per_wd = list(range(2))
    # for j in range(len(N_per_wd)):
    #     N=pd.DataFrame()
    #     N_mass = pd.DataFrame()
    #     for i in range(len(M)):
    #         N[i]=np.array(mean_u_wd_u_star[j].iloc[i])*M.iloc[i,:]
    #         N_mass[i] = np.array(mean_u_wd_u_star[j].iloc[i]) * M_mass.iloc[i, :]
    #     N_per_wd[j]=N.T
    #     N_mass_per_wd[j] = N_mass.T
    #
    # #We calculate the difference between diffusive flux and advection
    # diff_flux_minus_adv_nb = list(range(2))
    # diff_flux_minus_adv_mass = list(range(2))
    # diff_flux_minus_adv_nb_avg_dlogd = list(range(2))
    # diff_flux_minus_adv_mass_avg_dlogd = list(range(2))
    # diff_flux_minus_adv_nb_avg_dlogd_norm=list(range(2))
    # diff_flux_minus_adv_mass_avg_dlogd_norm=list(range(2))
    # for i in range(len(N_per_wd)):
    #     diff_flux_minus_adv_nb[i]=(F_diffusive_nb_wd_u_star_avg_dlogd[i]- N_per_wd[i]/dlogd)*dlogd
    #     diff_flux_minus_adv_mass[i] = (F_diffusive_mass_wd_u_star_avg_dlogd[i] - N_mass_per_wd[i] / dlogd)*dlogd
    #     # We normalize diff_flux_minus_adv_nb and diff_flux_minus_adv_mass
    #     diff_flux_minus_adv_nb_avg_dlogd[i], diff_flux_minus_adv_nb_avg_dlogd_norm[i], estandar_error_diff_flux_minus_adv_nb_dlogd, estandar_error_diff_flux_minus_adv_nb_dlogd_norm, nb_samples_used_diff_flux_minus_adv_nb = PSD_mean(
    #         diff_flux_minus_adv_nb[i], dlogd, 2, '', True, False, True, False)
    #     diff_flux_minus_adv_mass_avg_dlogd[i], diff_flux_minus_adv_mass_avg_dlogd_norm[i], estandar_error_diff_flux_minus_adv_mass_dlogd, estandar_error_diff_flux_minus_adv_mass_dlogd_norm, nb_samples_used_diff_flux_minus_adv_mass = PSD_mean(
    #         diff_flux_minus_adv_mass[i], dlogd, 2, '', True, False, True, False)
    #
    #
    # colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
    #               'black']
    #
    # fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2)
    # fig.suptitle('dx=5000')
    # for i in range(len(diff_flux_minus_adv_nb_avg_dlogd[1])):
    #     if i<3:
    #         continue
    #     ax1.plot(diameters.diam_mean, diff_flux_minus_adv_nb_avg_dlogd[1].iloc[i, :], '-*', color=colors_lab[i],
    #              label='Friction velocity interval' + str(i))
    # ax1.set_xlabel('Mean diameter')
    # ax1.set_ylabel('(Fdiff-advection)/dlogd (#/m³)')  # '(cL_new_west - cU_new_west)/dlogd (#/m³)'
    # ax1.set_title('West direction sector')
    #
    # ax1.set_xscale('log')
    # #ax1.set_yscale('log')
    # ax1.set_ylim(-4*10**7, 2 * 10 ** 7)
    # ax1.grid(b=True, which='major', color='k', linestyle='-')
    # ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    # ax1.legend()
    #
    # for i in range(len(diff_flux_minus_adv_nb_avg_dlogd[0])):
    #     if i<3:
    #         continue
    #     ax2.plot(diameters.diam_mean, diff_flux_minus_adv_nb_avg_dlogd[0].iloc[i, :], '-*', color=colors_lab[i],
    #              label='Friction velocity interval' + str(i))
    # ax2.set_xlabel('Mean diameter')
    # ax2.set_ylabel('(Fdiff-advection)/dlogd (#/m³)')  # '(cL_new_west - cU_new_west)/dlogd (#/m³)'
    # ax2.set_title('East direction sector')
    # ax2.set_xscale('log')
    # #ax2.set_yscale('log')
    # ax2.set_ylim(-4*10**7, 2 * 10 ** 7)
    # ax2.grid(b=True, which='major', color='k', linestyle='-')
    # ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    # ax2.legend()
    #
    # for i in range(len(diff_flux_minus_adv_nb_avg_dlogd[0])):
    #     if i<3:
    #         continue
    #     ax3.plot(diameters.diam_mean, diff_flux_minus_adv_nb_avg_dlogd_norm[1].iloc[i, :], '-*', color=colors_lab[i],
    #              label='Friction velocity interval' + str(i))
    # ax3.grid()
    # ax3.set_xlabel('Mean diameter')
    # ax3.set_ylabel(
    #     'Norm. (Fdiff-advection)/dlogd in nb')  # 'Norm. (cL_new_west - cU_new_west)/dlogd in nb'
    # ax3.set_xscale('log')
    # # ax3.set_yscale('log')
    # ax3.set_ylim(0,0.9)
    # ax3.grid(b=True, which='major', color='k', linestyle='-')
    # ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    # #ax3.legend()
    #
    # for i in range(len(diff_flux_minus_adv_nb_avg_dlogd[0])):
    #     if i<3:
    #         continue
    #     ax4.plot(diameters.diam_mean, diff_flux_minus_adv_nb_avg_dlogd_norm[0].iloc[i, :], '-*', color=colors_lab[i],
    #              label='Friction velocity interval' + str(i))
    # ax4.grid()
    # ax4.set_xlabel('Mean diameter')
    # ax4.set_ylabel('Norm. (Fdiff-advection)/dlogd in nb')  # 'Norm. (cL_west - cU_west)/dlogd in nb'
    # ax4.set_xscale('log')
    # # ax4.set_yscale('log')
    # ax4.set_ylim(0,0.9)
    # ax4.grid(b=True, which='major', color='k', linestyle='-')
    # ax4.grid(b=True, which='minor', color='grey', linestyle='--')
    # #ax4.legend()
    #
    #
    #
    # fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2)
    # fig.suptitle('dx=5000')
    # for i in range(len(diff_flux_minus_adv_mass_avg_dlogd[1])):
    #     if i<3:
    #         continue
    #     ax1.plot(diameters.diam_mean, diff_flux_minus_adv_mass_avg_dlogd[1].iloc[i, :], '-*', color=colors_lab[i],
    #              label='Friction velocity interval' + str(i))
    # ax1.set_xlabel('Mean diameter')
    # ax1.set_ylabel('(Fdiff-advection)/dlogd (μg/m³)')  # '(cL_new_west - cU_new_west)/dlogd (#/m³)'
    # ax1.set_title('West direction sector')
    #
    # ax1.set_xscale('log')
    # #ax1.set_yscale('log')
    # ax1.set_ylim(-500, 700)
    # ax1.grid(b=True, which='major', color='k', linestyle='-')
    # ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    # ax1.legend()
    #
    # for i in range(len(diff_flux_minus_adv_mass_avg_dlogd[0])):
    #     if i<3:
    #         continue
    #     ax2.plot(diameters.diam_mean, diff_flux_minus_adv_mass_avg_dlogd[0].iloc[i, :], '-*', color=colors_lab[i],
    #              label='Friction velocity interval' + str(i))
    # ax2.set_xlabel('Mean diameter')
    # ax2.set_ylabel('(Fdiff-advection)/dlogd (#/m³)')  # '(cL_new_west - cU_new_west)/dlogd (#/m³)'
    # ax2.set_title('East direction sector')
    # ax2.set_xscale('log')
    # #ax2.set_yscale('log')
    # ax2.set_ylim(-500, 700)
    # ax2.grid(b=True, which='major', color='k', linestyle='-')
    # ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    # ax2.legend()
    #
    # for i in range(len(diff_flux_minus_adv_mass_avg_dlogd[0])):
    #     if i<3:
    #         continue
    #     ax3.plot(diameters.diam_mean, diff_flux_minus_adv_mass_avg_dlogd_norm[1].iloc[i, :], '-*', color=colors_lab[i],
    #              label='Friction velocity interval' + str(i))
    # ax3.grid()
    # ax3.set_xlabel('Mean diameter')
    # ax3.set_ylabel(
    #     'Norm. (Fdiff-advection)/dlogd in mass')  # 'Norm. (cL_new_west - cU_new_west)/dlogd in nb'
    # ax3.set_xscale('log')
    # # ax3.set_yscale('log')
    # ax3.set_ylim(0,1.2)
    # ax3.grid(b=True, which='major', color='k', linestyle='-')
    # ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    # #ax3.legend()
    #
    # for i in range(len(diff_flux_minus_adv_mass_avg_dlogd[0])):
    #     if i<3:
    #         continue
    #     ax4.plot(diameters.diam_mean, diff_flux_minus_adv_mass_avg_dlogd_norm[0].iloc[i, :], '-*', color=colors_lab[i],
    #              label='Friction velocity interval' + str(i))
    # ax4.grid()
    # ax4.set_xlabel('Mean diameter')
    # ax4.set_ylabel('Norm. (Fdiff-advection)/dlogd in nb')  # 'Norm. (cL_west - cU_west)/dlogd in nb'
    # ax4.set_xscale('log')
    # # ax4.set_yscale('log')
    # ax4.set_ylim(0,1.2)
    # ax4.grid(b=True, which='major', color='k', linestyle='-')
    # ax4.grid(b=True, which='minor', color='grey', linestyle='--')
    # #ax4.legend()
    #
    #
    #
    #
    # colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
    #               'black']
    #
    # fig, (ax1,ax2) = plt.subplots(1, 2)
    # fig.suptitle('dx=15')
    # for i in range(len(cUwest_minus_cUeast)):
    #     if i < 3:
    #         continue
    #     ax1.plot(diameters.diam_mean, N_per_wd[1].iloc[i, :]/(dlogd), '-*', color=colors_lab[i],
    #              label='Friction velocity interval' + str(i))
    #
    # ax1.set_xlabel('Mean diameter')
    # ax1.set_title('West wind direction sector')
    #
    # ax1.set_ylabel('(u*((dcL/dx + dcU/dx)/2)*(zU-zL))/dlogd')  # '(cL_new_west - cU_new_west)/dlogd (#/m³)'
    #
    # ax1.set_yscale('log')
    # ax1.set_xscale('log')
    #
    # ax1.set_ylim(10 ** 1, 1 * 10 ** 7)
    # ax1.grid(b=True, which='major', color='k', linestyle='-')
    # ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    # ax1.legend()
    #
    # for i in range(len(cUwest_minus_cUeast)):
    #     if i < 3:
    #         continue
    #     ax2.plot(diameters.diam_mean, N_per_wd[0].iloc[i, :]/(dlogd), '-*', color=colors_lab[i],
    #              label='Friction velocity interval' + str(i))
    #
    # ax2.set_xlabel('Mean diameter')
    # ax2.set_title('East wind direction sector')
    # ax2.set_ylabel('(u*((dcL/dx + dcU/dx)/2)*(zU-zL))/dlogd')  # '(cL_new_west - cU_new_west)/dlogd (#/m³)'
    #
    # ax2.set_yscale('log')
    # ax2.set_xscale('log')
    #
    # ax2.set_ylim(10 ** 1, 1 * 10 ** 7)
    # ax2.grid(b=True, which='major', color='k', linestyle='-')
    # ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    # ax2.legend()
    #
    #
    #
    # fig, (ax1,ax2) = plt.subplots(1, 2)
    # fig.suptitle('dx=15')
    # for i in range(len(cUwest_minus_cUeast)):
    #     if i < 3:
    #         continue
    #     ax1.plot(diameters.diam_mean, N_per_wd[1].iloc[i, :]/(dlogd*F_diffusive_nb_wd_u_star_avg_dlogd[1].iloc[i, :]), '-*', color=colors_lab[i],
    #              label='Friction velocity interval' + str(i))
    #
    # ax1.set_xlabel('Mean diameter')
    # ax1.set_title('West wind direction sector')
    #
    # ax1.set_ylabel('(u*((dcL/dx + dcU/dx)/2)*(zU-zL))/Fdiff')  # '(cL_new_west - cU_new_west)/dlogd (#/m³)'
    #
    # #ax1.set_yscale('log')
    # ax1.set_xscale('log')
    #
    # ax1.set_ylim(-3,3)
    # ax1.grid(b=True, which='major', color='k', linestyle='-')
    # ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    # ax1.legend()
    #
    # for i in range(len(cUwest_minus_cUeast)):
    #     if i < 3:
    #         continue
    #     ax2.plot(diameters.diam_mean, N_per_wd[0].iloc[i, :]/(dlogd*F_diffusive_nb_wd_u_star_avg_dlogd[0].iloc[i, :]), '-*', color=colors_lab[i],
    #              label='Friction velocity interval' + str(i))
    #
    # ax2.set_xlabel('Mean diameter')
    # ax2.set_title('East wind direction sector')
    # ax2.set_ylabel('(u*((dcL/dx + dcU/dx)/2)*(zU-zL))/Fdiff')  # '(cL_new_west - cU_new_west)/dlogd (#/m³)'
    #
    # #ax2.set_yscale('log')
    # ax2.set_xscale('log')
    #
    # ax2.set_ylim(-3,3)
    # ax2.grid(b=True, which='major', color='k', linestyle='-')
    # ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    # ax2.legend()
    #
    #
    #
    # def diff_flux_plus_advection(deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd,deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4,deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6,deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd,deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4,deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6,F_diffusive_nb_wd_u_star_avg_dlogd,F_diffusive_nb_wd_u_star_avg_dlogd_4,F_diffusive_nb_wd_u_star_avg_dlogd_6,
    #                                                            F_diffusive_mass_wd_u_star_avg_dlogd,F_diffusive_mass_wd_u_star_avg_dlogd_4,F_diffusive_mass_wd_u_star_avg_dlogd_6,nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd,nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4,nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6,nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd,nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4,nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6,lower_limit_PSD_bin,upper_limit_PSD_bin,diameters,
    #                                                             path_folder,ratio_minus,ratio_plus,total_emitted_flux,name):
    #
    #     #ratio_minus means we calculate dep flux / (diff flux - dep flux)
    #     # if ratio_minus==False we calculate dep flux/diff flux
    #
    #     deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd = copy.deepcopy(deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd)
    #     deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd = copy.deepcopy(deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd)
    #
    #     deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4 = copy.deepcopy(deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4)
    #     deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4 = copy.deepcopy(deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4)
    #
    #     deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6 = copy.deepcopy(deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6)
    #     deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6 = copy.deepcopy(deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6)
    #
    #     F_diffusive_nb_wd_u_star_avg_dlogd=copy.deepcopy(F_diffusive_nb_wd_u_star_avg_dlogd)
    #     F_diffusive_mass_wd_u_star_avg_dlogd=copy.deepcopy(F_diffusive_mass_wd_u_star_avg_dlogd)
    #
    #     F_diffusive_nb_wd_u_star_avg_dlogd_4=copy.deepcopy(F_diffusive_nb_wd_u_star_avg_dlogd_4)
    #     F_diffusive_mass_wd_u_star_avg_dlogd_4=copy.deepcopy(F_diffusive_mass_wd_u_star_avg_dlogd_4)
    #
    #     F_diffusive_nb_wd_u_star_avg_dlogd_6=copy.deepcopy(F_diffusive_nb_wd_u_star_avg_dlogd_6)
    #     F_diffusive_mass_wd_u_star_avg_dlogd_6=copy.deepcopy(F_diffusive_mass_wd_u_star_avg_dlogd_6)
    #
    #
    #     if lower_limit_PSD_bin == 10:
    #         t = 3
    #     elif (lower_limit_PSD_bin == 5):
    #         t = 2
    #     elif (lower_limit_PSD_bin == 3) or (lower_limit_PSD_bin == 2):
    #         t = 2
    #
    #     #if lab_var_top == 'dN/dlogd (# m⁻²s⁻¹)' or lab_var_top == 'dM/dlogd (μgm⁻²s⁻¹)':
    #
    #     for s in range(len(deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd)):
    #         deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd[s].iloc[:,0:t]=np.nan
    #         deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd[s].iloc[:,0:t]=np.nan
    #
    #         deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4[s].iloc[:,0:t]=np.nan
    #         deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4[s].iloc[:,0:t]=np.nan
    #
    #         deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6[s].iloc[:,0:t]=np.nan
    #         deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6[s].iloc[:,0:t]=np.nan
    #
    #         F_diffusive_nb_wd_u_star_avg_dlogd[s].iloc[:,0:t]=np.nan
    #         F_diffusive_mass_wd_u_star_avg_dlogd[s].iloc[:, 0:t] = np.nan
    #
    #         F_diffusive_nb_wd_u_star_avg_dlogd_4[s].iloc[:,0:t]=np.nan
    #         F_diffusive_mass_wd_u_star_avg_dlogd_4[s].iloc[:, 0:t] = np.nan
    #
    #         F_diffusive_nb_wd_u_star_avg_dlogd_6[s].iloc[:,0:t]=np.nan
    #         F_diffusive_mass_wd_u_star_avg_dlogd_6[s].iloc[:, 0:t] = np.nan
    #
    #
    #     # For Diffusive flux we only plot from friction vel >0.2m/s
    #     labels_u_star_intervals = ['(0.15, 0.2]','(0.2, 0.25]', '(0.25, 0.3]', '(0.3, 0.35]', '(0.35, 0.43]']
    #
    #     colors_lab = ['lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey','black']
    #     #marks=["-v","-D","-8","-s","-p","-^","-*","-d","-h","->"]
    #
    #     titles_subplots = ['Eastern wind direction sector', 'Western wind direction sector',]
    #
    #     gs_top = plt.GridSpec(3, 2,hspace=0.07, height_ratios=[1.5,0.1,1.5])
    #     fig= plt.figure()
    #     all_axes=[]
    #     for i in range(0, 2):
    #         if i==1:
    #             continue
    #         else:
    #             axe0=fig.add_subplot(gs_top[i, 0])
    #             axe1=fig.add_subplot(gs_top[i, 1])
    #
    #         all_axes =all_axes+ [axe0] + [axe1]
    #
    #     # Top subplots
    #     for i in range(1,-1,-1):
    #         if i==1:
    #             ax1=all_axes[0]
    #         else:
    #             ax1 = all_axes[1]
    #         for j in range(deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd[i].shape[0]):
    #             if j==0 or j==1 or j==2 :
    #                 continue
    #             else:
    #                 if ratio_minus==True:
    #                     ax1.plot(diameters.diam_mean, (deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd[i].iloc[j, :]/(F_diffusive_nb_wd_u_star_avg_dlogd[i].iloc[j, :]-deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd[i].iloc[j, :])), linewidth=4, label='data',
    #                              markersize=10, color=colors_lab[j - 3])
    #                 elif ratio_plus==True:
    #                     ax1.plot(diameters.diam_mean, (deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd[i].iloc[j, :]/(F_diffusive_nb_wd_u_star_avg_dlogd[i].iloc[j, :]+deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd[i].iloc[j, :])), linewidth=4, label='data',
    #                              markersize=10, color=colors_lab[j - 3])
    #                 elif total_emitted_flux==True:
    #                     ax1.plot(diameters.diam_mean, (F_diffusive_nb_wd_u_star_avg_dlogd[i].iloc[j, :]+deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd[i].iloc[j, :]), linewidth=4, label='data',
    #                              markersize=10, color=colors_lab[j - 3])
    #                 else:
    #                     ax1.plot(diameters.diam_mean,deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd[i].iloc[j,:]/F_diffusive_nb_wd_u_star_avg_dlogd[i].iloc[j,:],linewidth=4, label='data', markersize=10, color=colors_lab[j-3])
    #
    #         labs_int=[]
    #         for s, ind in enumerate(labels_u_star_intervals):
    #             labs_int.append(labels_u_star_intervals[s] + ',' + str(
    #                     nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd[i].iloc[s+3, 0]))
    #
    #         labs_int_reg=labs_int
    #
    #         #####haboob 4 sept
    #         #colos=['dodgerblue','blue','darkblue']
    #         colos = [ 'silver','grey', 'black']
    #         for j in range(deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4[i].shape[0]):
    #             if ratio_minus == True:
    #                 ax1.plot(diameters.diam_mean, (deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4[i].iloc[j, :] /
    #                          (F_diffusive_nb_wd_u_star_avg_dlogd_4[i].iloc[j, :]-deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4[i].iloc[j, :])), '-s',
    #                          markersize=10, color=colos[j], label='data')
    #             elif ratio_plus == True:
    #                 ax1.plot(diameters.diam_mean, (deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4[i].iloc[j, :] /
    #                          (F_diffusive_nb_wd_u_star_avg_dlogd_4[i].iloc[j, :]+deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4[i].iloc[j, :])), '-s',
    #                          markersize=10, color=colos[j], label='data')
    #             elif total_emitted_flux==True:
    #                 ax1.plot(diameters.diam_mean,
    #                          (F_diffusive_nb_wd_u_star_avg_dlogd_4[i].iloc[j, :]+deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4[i].iloc[j, :]), '-s',
    #                          markersize=10, color=colos[j], label='data')
    #             else:
    #                 ax1.plot(diameters.diam_mean, deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4[i].iloc[j,:]/F_diffusive_nb_wd_u_star_avg_dlogd_4[i].iloc[j,:], '-s',
    #                          markersize=10, color=colos[j],label='data')
    #
    #         #haboob 6th sept
    #         #colos=['grey','darkgrey','black']
    #         colos = [ 'silver','grey', 'black']
    #         for j in range(deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6[i].shape[0]):
    #             if ratio_minus == True:
    #                 ax1.plot(diameters.diam_mean, (deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6[i].iloc[j, :] /
    #                          (F_diffusive_nb_wd_u_star_avg_dlogd_6[i].iloc[j, :]-deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6[i].iloc[j, :])), '-^',
    #                          markersize=10, color=colos[j], label='data')
    #             elif ratio_plus == True:
    #                 ax1.plot(diameters.diam_mean, (deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6[i].iloc[j, :] /
    #                          (F_diffusive_nb_wd_u_star_avg_dlogd_6[i].iloc[j, :]+deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6[i].iloc[j, :])), '-^',
    #                          markersize=10, color=colos[j], label='data')
    #             elif total_emitted_flux==True:
    #                 ax1.plot(diameters.diam_mean,
    #                          (F_diffusive_nb_wd_u_star_avg_dlogd_6[i].iloc[j, :]+deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6[i].iloc[j, :]), '-^',
    #                          markersize=10, color=colos[j], label='data')
    #             else:
    #                 ax1.plot(diameters.diam_mean, deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6[i].iloc[j,:]/F_diffusive_nb_wd_u_star_avg_dlogd_6[i].iloc[j,:], '-^',
    #                          markersize=10, color=colos[j],label='data')
    #         labs_int=[]
    #         labs_hab = ['(0.20, 0.27]', '(0.27, 0.31]', '(0.31, 0.34]']
    #         for s, ind in enumerate(labs_hab):
    #             if i==1:
    #                 continue
    #             else:
    #                 labs_int.append(labs_hab[s] + ',' + str(
    #                         nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4[i].iloc[s, 0])+str(', 04/09'))
    #         if i == 1:
    #             labs_hab = ['(0.31, 0.35]', '(0.35, 0.42]', '0.60']
    #         else:
    #             labs_hab = ['(0.31, 0.35]', '(0.35, 0.42]', '0.49']
    #         for s, ind in enumerate(labs_hab):
    #             labs_int.append(labs_hab[s] + ',' + str(
    #                 nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6[i].iloc[s, 0])+str(', 06/09'))
    #
    #         handles, labels = ax1.get_legend_handles_labels()
    #         print(handles)
    #         if i==1:
    #             handles=handles[-3:]
    #         else:
    #             handles=handles[-6:]
    #
    #         if total_emitted_flux==False:
    #             loc_legend1 = 2
    #             loc_legend2 = 6
    #             box1 = (0.005, 0.845)
    #             box2 = (0.005, 0.915)
    #         else:
    #             loc_legend1 = 2
    #             loc_legend2 = 6
    #             box1 = (0.005, 0.2)
    #             box2 = (0.005, 0.26) #0.26 in nb #0.92 in mass
    #
    #
    #         legend1=ax1.legend(labs_int_reg, title='                 Regular events \n Friction velocity (ms⁻¹), nb samples',title_fontsize=17,framealpha=1, frameon=True, fontsize=16, markerscale=1,
    #                        handletextpad=0.05,columnspacing=0.3,loc=loc_legend1, bbox_to_anchor=box1,ncol=2)
    #         legend2=ax1.legend(handles,labs_int, title='                       Haboobs \n Friction velocity (ms⁻¹), nb samples, date',title_fontsize=17,framealpha=1, frameon=True, fontsize=16, markerscale=1,
    #                        handletextpad=0.05,columnspacing=0.3,loc=loc_legend2, bbox_to_anchor=box2,ncol=2)
    #         ax1.add_artist(legend1)
    #
    #         #ax1.axvline(x=mean_log_diam[t], color='darkred',linestyle='dashed',linewidth=4, zorder=0)
    #         ax1.axvline(x=diameters.diam_mean[lower_limit_PSD_bin], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
    #         ax1.set_xlim(0.18, 19.2)
    #         plt.rc('ytick', labelsize=20)
    #         plt.rc('xtick', labelsize=20)
    #         ax1.grid(b=True, which='major', color='k', linestyle='-')
    #         ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    #         ax1.yaxis.set_minor_locator(AutoMinorLocator())
    #         ax1.xaxis.set_minor_locator(AutoMinorLocator())
    #         ax1.set_xscale('log')
    #         if total_emitted_flux==False:
    #             if ratio_minus==True:
    #                 ax1.set_ylim(-5,5)
    #             else:
    #                 ax1.set_ylim(0,0.6)
    #         else:
    #             ax1.set_yscale('log')
    #             #ax1.set_ylim(10 ** -3, 1 * 10 ** 4)
    #             ax1.set_ylim(10**3, 6*10**7)
    #         #ax1.set_yscale('log')
    #         #ax1.title.set_text(titles_subplots[i])
    #         ax1.set_title(titles_subplots[i],fontsize=22)
    #         ax1.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=22)
    #         if ratio_minus==True:
    #             ax1.set_ylabel('$\mathregular{F_{dep.n.}}$/($\mathregular{F_n}$+$\mathregular{F_{dep.n.}}$)', fontsize=22)
    #         elif ratio_plus == True:
    #             ax1.set_ylabel('$\mathregular{F_{dep.n.}}$/($\mathregular{F_n}$+|$\mathregular{F_{dep.n.}}$|)',
    #                            fontsize=22)
    #         elif total_emitted_flux==True:
    #             #ax1.set_ylabel('$\mathregular{F_n}$+|$\mathregular{F_{dep.n.}}$|',
    #             #               fontsize=22)
    #             ax1.set_ylabel('$\mathregular{F_n}$+|c1/(Ra+Rb+RaRbvset)|',
    #                            fontsize=22)
    #         else:
    #             ax1.set_ylabel('|$\mathregular{F_{dep.n.}}$|/$\mathregular{F_n}$', fontsize=22)
    #
    #
    #     fig.text(0.09,0.89,'(a)', fontsize=22)
    #     fig.text(0.5,0.89,'(b)', fontsize=22)
    #     fig.tight_layout()
    #     fig.set_size_inches(23,29)
    #     fig.savefig(path_folder+name,bbox_inches='tight',dpi=200)


    ###############################################################################
    # #Test 23feb2023
    #
    # # STEP 2 I rerun the code but this time in the original size bin resolution only for the timestamps used for the diffusive flux
    #
    # lower_limit_PSD_bin = 10  # we want to limit the PSD below (e.g. avoid the anthropogenic mode) 10: 0.42-0.45
    # upper_limit_PSD_bin = 54  # we want to limit the PSD upper (e.g. cut in 10 microns) 54: 10-10.74
    #
    # if corrected_val == True:
    #     path_lower = [
    #         common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190903_111500_corrected.nc',
    #         common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190907_111500_corrected.nc']
    # else:
    #     path_lower = [
    #         common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190903_111500.nc',
    #         common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190907_111500.nc']
    #
    # path_upper = [
    #     common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190903_111500.nc',
    #     common_path + '/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190907_111500.nc']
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
    # psd_dataframe_upper = psd_dataframe_upper.iloc[:, 10:73]
    # psd_dataframe_upper = psd_dataframe_upper.T.reset_index(drop=True).T
    # psd_dataframe_lower = psd_dataframe_lower.iloc[:, 10:73]
    # psd_dataframe_lower = psd_dataframe_lower.T.reset_index(drop=True).T
    # diameters = diameters[10:73].reset_index(drop=True)
    #
    # # We want the sqrt(dmin*dmax) as diam_mean
    # diameters['diam_mean'] = np.sqrt(diameters.diam_min * diameters.diam_max)
    # interval_of_study_start = '2019-09-04 00:00:00'
    # # interval_of_study_end = '2019-09-29 23:45:00'
    # interval_of_study_end = '2019-10-01 08:00:00'
    # psd_dataframe_upper = psd_dataframe_upper.loc[interval_of_study_start:interval_of_study_end]
    # psd_dataframe_lower = psd_dataframe_lower.loc[interval_of_study_start:interval_of_study_end]
    #
    # # We transform psd from number to mass in micrograms/m³
    # psd_dataframe_upper['Cn'] = psd_dataframe_upper.iloc[:, 0:(psd_dataframe_upper.shape[1])].sum(axis=1, min_count=1)
    # psd_dataframe_upper_mass = PSD_in_mass(psd_dataframe_upper, diameters, 'log_mean')
    # psd_dataframe_upper = psd_dataframe_upper * pow(10, 6)  # we transform Particles/cm³ to Particles/m³
    #
    # psd_dataframe_lower['Cn'] = psd_dataframe_lower.iloc[:, 0:(psd_dataframe_lower.shape[1])].sum(axis=1, min_count=1)
    # psd_dataframe_lower_mass = PSD_in_mass(psd_dataframe_lower, diameters, 'log_mean')
    # psd_dataframe_lower = psd_dataframe_lower * pow(10, 6)  # we transform Particles/cm³ to Particles/m³
    #
    #
    # if lower_limit_PSD_bin == 10:
    #     t = 3
    # elif (lower_limit_PSD_bin == 5):
    #     t = 2
    # elif (lower_limit_PSD_bin == 3) or (lower_limit_PSD_bin == 2):
    #     t = 1
    #
    # psd_dataframe_upper.iloc[:, 0:t] = np.nan
    # psd_dataframe_upper_mass.iloc[:, 0:t] = np.nan
    # psd_dataframe_lower.iloc[:, 0:t] = np.nan
    # psd_dataframe_lower_mass.iloc[:, 0:t] = np.nan
    #
    # # We need to recalculate Cn and Cn_mass because we have deleted the values of bins below 0.26 microns
    # # In case we integrate intervals we need to calculate Cn and Cn_mass otherwise it is already calculated
    # psd_dataframe_upper['Cn'] = psd_dataframe_upper.iloc[:, 0:(psd_dataframe_upper.shape[1]) - 1].sum(axis=1,
    #                                                                                                   min_count=1)
    # psd_dataframe_upper_mass['Cn_mass'] = psd_dataframe_upper_mass.iloc[:,
    #                                       0:(psd_dataframe_upper_mass.shape[1]) - 1].sum(axis=1, min_count=1)
    # psd_dataframe_lower['Cn'] = psd_dataframe_lower.iloc[:, 0:(psd_dataframe_lower.shape[1]) - 1].sum(axis=1,
    #                                                                                                   min_count=1)
    # psd_dataframe_lower_mass['Cn_mass'] = psd_dataframe_lower_mass.iloc[:,
    #                                       0:(psd_dataframe_lower_mass.shape[1]) - 1].sum(axis=1, min_count=1)
    #
    # #We calculate surface dust concentrations
    # #From Freire method
    # correction_heavy_1m,cte_uncert,Z0S1,VDDP2, F_diffusive_nb, F_diffusive_mass, F_diffusive_nb_without_heavy_correction, F_diffusive_mass_without_heavy_correction, deposition_flux_nb, deposition_flux_mass, a_upper_inst_F, b_upper_inst_F, c_upper_inst_F, C_r_nb_upper_inst_F, C_r_upper_inst_F, F_c_nb, F_c_mass, surf_deposition_flux_nb_upper_inst_F, surf_deposition_flux_mass_upper_inst_F, dust_flux_nb_inst_F, dust_flux_mass_inst_F, diameters_fluxes = calculations_dust_fluxes(
    #     u_star_law_test,correction_fidasU,local,method,dust_shape,ref_ind,diameters,psd_dataframe_upper,psd_dataframe_lower,method=1, z0_type='instant', model='Freire', lower_limit_PSD_bin=10, upper_limit_PSD_bin=73, limit_int=True,heavy_corr=True,
    #     aggreg_int=False, corrected_val=False, friction_vel='law', only_pos_val=False,new_test=False)
    # #From Shao method= Kind+Carlos's correction
    # correction_heavy_1m,cte_uncert,Z0S1,VDDP2, F_diffusive_nb, F_diffusive_mass, F_diffusive_nb_without_heavy_correction, F_diffusive_mass_without_heavy_correction, deposition_flux_nb, deposition_flux_mass, a_upper_inst_S, b_upper_inst_S, c_upper_inst_S, C_r_nb_upper_inst_S, C_r_upper_inst_S, F_c_nb, F_c_mass, surf_deposition_flux_nb_upper_inst_S, surf_deposition_flux_mass_upper_inst_S, dust_flux_nb_inst_S, dust_flux_mass_inst_S, diameters_fluxes = calculations_dust_fluxes(
    #     u_star_law_test,correction_fidasU,local,method,dust_shape,ref_ind,diameters,psd_dataframe_upper,psd_dataframe_lower,method=1, z0_type='instant', model='shao', lower_limit_PSD_bin=10, upper_limit_PSD_bin=73, limit_int=True,heavy_corr=True,
    #     aggreg_int=False, corrected_val=False, friction_vel='law', only_pos_val=False,new_test=False)
    # #From Kind method
    # correction_heavy_1m,cte_uncert,Z0S1,VDDP2, F_diffusive_nb, F_diffusive_mass, F_diffusive_nb_without_heavy_correction, F_diffusive_mass_without_heavy_correction, deposition_flux_nb, deposition_flux_mass, a_upper_inst_K, b_upper_inst_K, c_upper_inst_K, C_r_nb_upper_inst_K, C_r_upper_inst_K, F_c_nb, F_c_mass, surf_deposition_flux_nb_upper_inst_K, surf_deposition_flux_mass_upper_inst_K, dust_flux_nb_inst_K, dust_flux_mass_inst_K, diameters_fluxes = calculations_dust_fluxes(
    #     u_star_law_test,correction_fidasU,local,method,dust_shape,ref_ind,diameters,psd_dataframe_upper,psd_dataframe_lower,method=1, z0_type='instant', model='kind', lower_limit_PSD_bin=10, upper_limit_PSD_bin=73, limit_int=True,heavy_corr=True,
    #     aggreg_int=False, corrected_val=False, friction_vel='law', only_pos_val=False,new_test=False)
    #
    # #We select only the same timestamps than for diffusive flux (when diffusive flux is positive in all integrated bins above the anthropogenic mode)
    # C_r_nb_upper_inst_F.iloc[u_star_law_test.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    # F_diffusive_nb.iloc[u_star_law_test.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    #
    # #We identify when surface dust concentration is positive in all the bins
    # W=copy.deepcopy(C_r_nb_upper_inst_F)
    # W[(W.iloc[:, 10:] < 0).any(axis=1)]=np.nan
    #
    # #We select surface dust concentration values when diffusive flux in original size bin is positive in all bins
    # C_r_nb_upper_inst_F[(F_diffusive_nb.iloc[:, 10:] < 0).any(axis=1)]=np.nan
    # #Removing values when Fdiff is negative we achieve positive values in all bins of surf. dust concent except on
    # #2019-09-19 19:30:00  and 2019-09-29 02:00:00
    # C_r_nb_upper_inst_F[(C_r_nb_upper_inst_F.iloc[:, 10:] < 0).any(axis=1)]=np.nan
    #
    # plt.figure()
    # for i in range(len(C_r_nb_upper_inst_F)):
    #     plt.plot(diameters_fluxes.diam_mean,C_r_nb_upper_inst_F.iloc[i,:-1])
    # plt.yscale('log')
    # plt.xscale('log')
    # plt.grid()
    # plt.ylabel('Surface dust concent (#/m³) using zref=z0/7', fontsize=12)
    # plt.xlabel('Mean diameter (microm)', fontsize=12)
    # plt.ylim(10**9,3*10**14)

    #flux_random_uncert.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
    #C_r_nb_upper_inst_F.iloc[u_star_law_test.u_star_law.isna().to_numpy().nonzero()[0], :]= np.nan


    #C_r_nb_upper_inst_F[(C_r_nb_upper_inst_F.iloc[:, 10:] > 0).all(axis=1)]
    #C_r_nb_upper_inst_K[(C_r_nb_upper_inst_K.iloc[:, 10:] < 0).any(axis=1)]
    #x[(x.iloc[:, 10:] >= 0).all(axis=1)] where x is Cr
    if fig06==True:
        plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('FidasL concentrations', 'dN/dln$\mathregular{D_i}$ (# m⁻³)',
                                                                            'Norm. dN/dln$\mathregular{D_i}$',
                                                                            psd_dataframe_lower_wd_u_star_avg_dlogd,
                                                                            psd_dataframe_lower_wd_u_star_avg_dlogd_4,
                                                                            psd_dataframe_lower_wd_u_star_avg_dlogd_6,
                                                                            se_psd_dataframe_lower_wd_u_star_avg_dlogd,
                                                                            se_psd_dataframe_lower_wd_u_star_avg_dlogd_4,
                                                                            se_psd_dataframe_lower_wd_u_star_avg_dlogd_6,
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
                                                                            diameters,
                                                                            u_star_la, 'log_mean','all',
                                                                            path_folder,
                                                                            'fig06_haboobs_PSD_dN_dNnorm_lower_fidas_two_wind_dir_whole_campaign_from4thsept_without_integrating_02_19.png')



        plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('FidasU concentrations', 'dN/dln$\mathregular{D_i}$ (# m⁻³)',
                                                                            'Norm. dN/dln$\mathregular{D_i}$',
                                                                            psd_dataframe_upper_wd_u_star_avg_dlogd,
                                                                            psd_dataframe_upper_wd_u_star_avg_dlogd_4,
                                                                            psd_dataframe_upper_wd_u_star_avg_dlogd_6,
                                                                            se_psd_dataframe_upper_wd_u_star_avg_dlogd,
                                                                            se_psd_dataframe_upper_wd_u_star_avg_dlogd_4,
                                                                            se_psd_dataframe_upper_wd_u_star_avg_dlogd_6,
                                                                            psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim,
                                                                            psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim_4,
                                                                            psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim_6,
                                                                            se_psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim,
                                                                            se_psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim_4,
                                                                            se_psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim_6,
                                                                            nb_samples_psd_dataframe_upper_wd_u_star_avg_dlogd,
                                                                            nb_samples_psd_dataframe_upper_wd_u_star_avg_dlogd_4,
                                                                            nb_samples_psd_dataframe_upper_wd_u_star_avg_dlogd_6,
                                                                            lower_limit_PSD_bin, upper_limit_PSD_bin,
                                                                            diameters,
                                                                            u_star_la, 'log_mean','all',
                                                                            path_folder,
                                                                            'fig06_FidasU_corrected.png')



    if fig07==True:
        plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('FidasL concentrations', 'dM/dln$\mathregular{D_i}$ (μgm⁻³)','Norm. dM/dln$\mathregular{D_i}$',
                                                                    psd_dataframe_lower_mass_wd_u_star_avg_dlogd,
                                                                    psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4,
                                                                    psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6,
                                                                    se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd,
                                                                    se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4,
                                                                    se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6,
                                                                    psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim,
                                                                    psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4,
                                                                    psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6,
                                                                    se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim,
                                                                    se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4,
                                                                    se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6,
                                                                    nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd,
                                                                    nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4,
                                                                    nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6,
                                                                    lower_limit_PSD_bin,upper_limit_PSD_bin,diameters,
                                                                    u_star_la, 'log_mean','all',
                                                                    path_folder, 'fig07_haboobs_PSD_dM_dMnorm_lower_fidas_two_wind_dir_whole_campaign_from4thsept_integrating4int_02_19.png')

        plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('FidasU concentrations', 'dM/dln$\mathregular{D_i}$ (μgm⁻³)','Norm. dM/dln$\mathregular{D_i}$',
                                                                    psd_dataframe_upper_mass_wd_u_star_avg_dlogd,
                                                                    psd_dataframe_upper_mass_wd_u_star_avg_dlogd_4,
                                                                    psd_dataframe_upper_mass_wd_u_star_avg_dlogd_6,
                                                                    se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd,
                                                                    se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_4,
                                                                    se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_6,
                                                                    psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim,
                                                                    psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim_4,
                                                                    psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim_6,
                                                                    se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim,
                                                                    se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim_4,
                                                                    se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim_6,
                                                                    nb_samples_psd_dataframe_upper_mass_wd_u_star_avg_dlogd,
                                                                    nb_samples_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_4,
                                                                    nb_samples_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_6,
                                                                    lower_limit_PSD_bin,upper_limit_PSD_bin,diameters,
                                                                    u_star_la, 'log_mean','all',
                                                                    path_folder, 'fig07_FidasU_corrected.png')

    if fig_advection_term==True:
        plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Concentrations at $z_{int}$', 'dN/dln$\mathregular{D_i}$ (# m⁻³)',
                                                                            'Norm. dN/dln$\mathregular{D_i}$',
                                                                            psd_dataframe_intermediate_wd_u_star_avg_dlogd,
                                                                            psd_dataframe_intermediate_wd_u_star_avg_dlogd_4,
                                                                            psd_dataframe_intermediate_wd_u_star_avg_dlogd_6,
                                                                            se_psd_dataframe_intermediate_wd_u_star_avg_dlogd,
                                                                            se_psd_dataframe_intermediate_wd_u_star_avg_dlogd_4,
                                                                            se_psd_dataframe_intermediate_wd_u_star_avg_dlogd_6,
                                                                            psd_dataframe_intermediate_wd_u_star_avg_dlogd_norm_lim,
                                                                            psd_dataframe_intermediate_wd_u_star_avg_dlogd_norm_lim_4,
                                                                            psd_dataframe_intermediate_wd_u_star_avg_dlogd_norm_lim_6,
                                                                            se_psd_dataframe_intermediate_wd_u_star_avg_dlogd_norm_lim,
                                                                            se_psd_dataframe_intermediate_wd_u_star_avg_dlogd_norm_lim_4,
                                                                            se_psd_dataframe_intermediate_wd_u_star_avg_dlogd_norm_lim_6,
                                                                            nb_samples_psd_dataframe_intermediate_wd_u_star_avg_dlogd,
                                                                            nb_samples_psd_dataframe_intermediate_wd_u_star_avg_dlogd_4,
                                                                            nb_samples_psd_dataframe_intermediate_wd_u_star_avg_dlogd_6,
                                                                            lower_limit_PSD_bin, upper_limit_PSD_bin,
                                                                            diameters,
                                                                            u_star_la, 'log_mean','all',
                                                                            path_folder,
                                                                            'fig_nb_concent_intermediate.png')
        plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Concentrations at $z_{int}$', 'dM/dln$\mathregular{D_i}$ (μgm⁻³)','Norm. dM/dln$\mathregular{D_i}$',
                                                                    psd_dataframe_intermediate_mass_wd_u_star_avg_dlogd,
                                                                    psd_dataframe_intermediate_mass_wd_u_star_avg_dlogd_4,
                                                                    psd_dataframe_intermediate_mass_wd_u_star_avg_dlogd_6,
                                                                    se_psd_dataframe_intermediate_mass_wd_u_star_avg_dlogd,
                                                                    se_psd_dataframe_intermediate_mass_wd_u_star_avg_dlogd_4,
                                                                    se_psd_dataframe_intermediate_mass_wd_u_star_avg_dlogd_6,
                                                                    psd_dataframe_intermediate_mass_wd_u_star_avg_dlogd_norm_lim,
                                                                    psd_dataframe_intermediate_mass_wd_u_star_avg_dlogd_norm_lim_4,
                                                                    psd_dataframe_intermediate_mass_wd_u_star_avg_dlogd_norm_lim_6,
                                                                    se_psd_dataframe_intermediate_mass_wd_u_star_avg_dlogd_norm_lim,
                                                                    se_psd_dataframe_intermediate_mass_wd_u_star_avg_dlogd_norm_lim_4,
                                                                    se_psd_dataframe_intermediate_mass_wd_u_star_avg_dlogd_norm_lim_6,
                                                                    nb_samples_psd_dataframe_intermediate_mass_wd_u_star_avg_dlogd,
                                                                    nb_samples_psd_dataframe_intermediate_mass_wd_u_star_avg_dlogd_4,
                                                                    nb_samples_psd_dataframe_intermediate_mass_wd_u_star_avg_dlogd_6,
                                                                    lower_limit_PSD_bin,upper_limit_PSD_bin,diameters,
                                                                    u_star_la, 'log_mean','all',
                                                                    path_folder, 'fig_mass_concent_intermediate.png')

        fig=plt.figure()
        colors_lab = ['lightseagreen', 'gold', 'darkorange', 'red', 'brown']
        labels_u_star_intervals = ['(0.15, 0.2]ms⁻¹', '(0.2, 0.25]ms⁻¹', '(0.25, 0.3]ms⁻¹', '(0.3, 0.35]ms⁻¹', '(0.35, 0.43]ms⁻¹']
        advection_term=[]
        for j in range(psd_dataframe_intermediate_mass_wd_u_star_avg_dlogd[1].shape[0]):
            if j == 0 or j == 1 or j == 2:
                continue
            else:
                plt.plot(diameters.diam_mean, 8.34*(psd_dataframe_intermediate_mass_wd_u_star_avg_dlogd[1].iloc[j, :]*dlogd-psd_dataframe_intermediate_mass_wd_u_star_avg_dlogd[0].iloc[j, :]*dlogd)/50000,
                         '-o',markersize=2,color=colors_lab[j - 3],label=labels_u_star_intervals[j - 3])
                advection_term.append(8.34 * (psd_dataframe_intermediate_mass_wd_u_star_avg_dlogd[1].iloc[j, :] * dlogd -
                                    psd_dataframe_intermediate_mass_wd_u_star_avg_dlogd[0].iloc[j, :] * dlogd) / 50000)
        plt.xscale('log')
        plt.ylabel(r'$\frac{<u_{2m}>(C_{w}-C_{e})}{(F_{w}-F_{e})}$ (μgm⁻³s⁻¹)', fontsize=22)
        plt.xlim(0.18, 19.2)
        plt.rc('ytick', labelsize=20)
        plt.rc('xtick', labelsize=20)
        plt.grid(b=True, which='major', color='k', linestyle='-')
        plt.grid(b=True, which='minor', color='grey', linestyle='--',axis='both')
        # ax1.title.set_text(titles_subplots[i])
        plt.xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=22)
        plt.legend()
        fig.set_size_inches(12, 8)
        fig.savefig(path_folder+'advection.png',bbox_inches='tight',dpi=200)

    if fig0809==True:
        plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Diffusive flux', 'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)','Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$',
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
                                                                    lower_limit_PSD_bin,upper_limit_PSD_bin,diameters,
                                                                    u_star_law, 'log_mean','all',
                                                                    path_folder, 'fig08_correcting_FidasU_estand_error_11102022.png')

        plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Diffusive flux', 'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)','Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$',
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd,
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_4,
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_6,
                                                                    total_error_nb,
                                                                    total_error_nb_4,
                                                                    total_error_nb_6,
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim,
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4,
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6,
                                                                    total_error_nb_norm,
                                                                    total_error_nb_norm_4,
                                                                    total_error_nb_norm_6,
                                                                    nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd,
                                                                    nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_4,
                                                                    nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_6,
                                                                    lower_limit_PSD_bin,upper_limit_PSD_bin,diameters,
                                                                    u_star_law, 'log_mean','all',
                                                                    path_folder, 'fig08_correcting_FidasU_raiz_rand_uncert2_plus_estand_error2_11102022.png')

        plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Diffusive flux', 'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)','Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$',
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd,
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_4,
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_6,
                                                                    total_error_nb,
                                                                    total_error_nb_4,
                                                                    total_error_nb_6,
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim,
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4,
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6,
                                                                    total_error_nb_norm,
                                                                    total_error_nb_norm_4,
                                                                    total_error_nb_norm_6,
                                                                    nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd,
                                                                    nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_4,
                                                                    nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_6,
                                                                    lower_limit_PSD_bin,upper_limit_PSD_bin,diameters,
                                                                    u_star_law, 'log_mean','regular',
                                                                    path_folder, 'fig08_correcting_FidasU_raiz_rand_uncert2_plus_estand_error2_only_regular_events.png')

        plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Diffusive flux', 'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)','Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$',
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd,
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_4,
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_6,
                                                                    total_error_nb,
                                                                    total_error_nb_4,
                                                                    total_error_nb_6,
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim,
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4,
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6,
                                                                    total_error_nb_norm,
                                                                    total_error_nb_norm_4,
                                                                    total_error_nb_norm_6,
                                                                    nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd,
                                                                    nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_4,
                                                                    nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_6,
                                                                    lower_limit_PSD_bin,upper_limit_PSD_bin,diameters,
                                                                    u_star_law, 'log_mean','haboobs',
                                                                    path_folder, 'fig08_correcting_FidasU_raiz_rand_uncert2_plus_estand_error2_only_haboobs_events.png')


        plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Diffusive flux', 'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)','Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$',
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd,
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_4,
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_6,
                                                                    flux_random_uncert_nb_wd_u_star_avg_dlogd,
                                                                    flux_random_uncert_nb_wd_u_star_avg_dlogd_4,
                                                                    flux_random_uncert_nb_wd_u_star_avg_dlogd_6,
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim,
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4,
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6,
                                                                    flux_random_uncert_nb_wd_u_star_avg_dlogd_norm,
                                                                    flux_random_uncert_nb_wd_u_star_avg_dlogd_4_norm,
                                                                    flux_random_uncert_nb_wd_u_star_avg_dlogd_6_norm,
                                                                    nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd,
                                                                    nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_4,
                                                                    nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_6,
                                                                    lower_limit_PSD_bin,upper_limit_PSD_bin,diameters,
                                                                    u_star_law, 'log_mean','all',
                                                                    path_folder, 'fig08_correcting_FidasU_random_uncert_11102022.png')


        # plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Diffusive flux', 'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)','Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$',
        #                                                             F_diffusive_nb_wd_u_star_avg_dlogd_rec,
        #                                                             F_diffusive_nb_wd_u_star_avg_dlogd_4_rec,
        #                                                             F_diffusive_nb_wd_u_star_avg_dlogd_6_rec,
        #                                                             se_F_diffusive_nb_wd_u_star_avg_dlogd_rec,
        #                                                             se_F_diffusive_nb_wd_u_star_avg_dlogd_4_rec,
        #                                                             se_F_diffusive_nb_wd_u_star_avg_dlogd_6_rec,
        #                                                             F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_rec,
        #                                                             F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4_rec,
        #                                                             F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6_rec,
        #                                                             se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_rec,
        #                                                             se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4_rec,
        #                                                             se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6_rec,
        #                                                             nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_rec,
        #                                                             nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_4_rec,
        #                                                             nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_6_rec,
        #                                                             lower_limit_PSD_bin,upper_limit_PSD_bin,diameters,
        #                                                             u_star_law, 'log_mean','all',
        #                                                             path_folder, 'fig08_recalculating_diff_flux_correcting_dry_dep.png')
        #


        plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Diffusive flux', 'd$\mathregular{F_m}$/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)','Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$',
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
                                                                    lower_limit_PSD_bin,upper_limit_PSD_bin,diameters,
                                                                    u_star_law, 'log_mean','all',
                                                                    path_folder, 'fig09_correcting_FidasU_estand_error_11102022.png')

        plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Diffusive flux', 'd$\mathregular{F_m}$/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)','Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$',
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd,
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd_4,
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd_6,
                                                                    flux_random_uncert_mass_wd_u_star_avg_dlogd,
                                                                    flux_random_uncert_mass_wd_u_star_avg_dlogd_4,
                                                                    flux_random_uncert_mass_wd_u_star_avg_dlogd_6,
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim,
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4,
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6,
                                                                    flux_random_uncert_mass_wd_u_star_avg_dlogd_norm,
                                                                    flux_random_uncert_mass_wd_u_star_avg_dlogd_4_norm,
                                                                    flux_random_uncert_mass_wd_u_star_avg_dlogd_6_norm,
                                                                    nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd,
                                                                    nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_4,
                                                                    nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_6,
                                                                    lower_limit_PSD_bin,upper_limit_PSD_bin,diameters,
                                                                    u_star_law, 'log_mean','all',
                                                                    path_folder, 'fig09_correcting_FidasU_random_uncert_11102022.png')


        plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Diffusive flux', 'd$\mathregular{F_m}$/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)','Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$',
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd,
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd_4,
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd_6,
                                                                    total_error_mass,
                                                                    total_error_mass_4,
                                                                    total_error_mass_6,
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim,
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4,
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6,
                                                                    total_error_mass_norm,
                                                                    total_error_mass_norm_4,
                                                                    total_error_mass_norm_6,
                                                                    nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd,
                                                                    nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_4,
                                                                    nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_6,
                                                                    lower_limit_PSD_bin,upper_limit_PSD_bin,diameters,
                                                                    u_star_law, 'log_mean','all',
                                                                    path_folder, 'fig09_correcting_FidasU_raiz_rand_uncert2_plus_estand_error2_11102022.png')

        plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Diffusive flux', 'd$\mathregular{F_m}$/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)','Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$',
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd,
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd_4,
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd_6,
                                                                    total_error_mass,
                                                                    total_error_mass_4,
                                                                    total_error_mass_6,
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim,
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4,
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6,
                                                                    total_error_mass_norm,
                                                                    total_error_mass_norm_4,
                                                                    total_error_mass_norm_6,
                                                                    nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd,
                                                                    nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_4,
                                                                    nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_6,
                                                                    lower_limit_PSD_bin,upper_limit_PSD_bin,diameters,
                                                                    u_star_law, 'log_mean','regular',
                                                                    path_folder, 'fig09_correcting_FidasU_raiz_rand_uncert2_plus_estand_error2_only_regular_events.png')

        plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Diffusive flux', 'd$\mathregular{F_m}$/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)','Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$',
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd,
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd_4,
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd_6,
                                                                    total_error_mass,
                                                                    total_error_mass_4,
                                                                    total_error_mass_6,
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim,
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4,
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6,
                                                                    total_error_mass_norm,
                                                                    total_error_mass_norm_4,
                                                                    total_error_mass_norm_6,
                                                                    nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd,
                                                                    nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_4,
                                                                    nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_6,
                                                                    lower_limit_PSD_bin,upper_limit_PSD_bin,diameters,
                                                                    u_star_law, 'log_mean','haboobs',
                                                                    path_folder, 'fig09_correcting_FidasU_raiz_rand_uncert2_plus_estand_error2_only_haboob_events.png')

        # plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Diffusive flux', 'd$\mathregular{F_m}$/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)','Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$',
        #                                                             F_diffusive_mass_wd_u_star_avg_dlogd_rec,
        #                                                             F_diffusive_mass_wd_u_star_avg_dlogd_4_rec,
        #                                                             F_diffusive_mass_wd_u_star_avg_dlogd_6_rec,
        #                                                             total_error_mass_rec,
        #                                                             total_error_mass_4_rec,
        #                                                             total_error_mass_6_rec,
        #                                                             F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_rec,
        #                                                             F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4_rec,
        #                                                             F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6_rec,
        #                                                             total_error_mass_norm_rec,
        #                                                             total_error_mass_norm_4_rec,
        #                                                             total_error_mass_norm_6_rec,
        #                                                             nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_rec,
        #                                                             nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_4_rec,
        #                                                             nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_6_rec,
        #                                                             lower_limit_PSD_bin,upper_limit_PSD_bin,diameters,
        #                                                             u_star_law, 'log_mean','regular',
        #                                                             path_folder, 'fig09_recalculating_diff_flux_correcting_dry_dep.png')
    if fig1314==True:
        plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Emitted flux',
                                                                    'd$\mathregular{F_{emi.n.}}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)',
                                                                    'Norm. d$\mathregular{F_{emi.n.}}$/dln$\mathregular{D_i}$',
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd,
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_4,
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_6,
                                                                    total_error_nb,
                                                                    total_error_nb_4,
                                                                    total_error_nb_6,
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim,
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4,
                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6,
                                                                    total_error_nb_norm,
                                                                    total_error_nb_norm_4,
                                                                    total_error_nb_norm_6,
                                                                    nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd,
                                                                    nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_4,
                                                                    nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_6,
                                                                    lower_limit_PSD_bin, upper_limit_PSD_bin,
                                                                    diameters,
                                                                    u_star_law, 'log_mean', 'regular',
                                                                    path_folder,
                                                                    'fig13_raiz_rand_uncert2_plus_estand_error2_only_regular_events.png')

        plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Emitted flux', 'd$\mathregular{F_{emi.m.}}$/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)','Norm. d$\mathregular{F_{emi.m.}}$/dln$\mathregular{D_i}$',
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd,
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd_4,
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd_6,
                                                                    total_error_mass,
                                                                    total_error_mass_4,
                                                                    total_error_mass_6,
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim,
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4,
                                                                    F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6,
                                                                    total_error_mass_norm,
                                                                    total_error_mass_norm_4,
                                                                    total_error_mass_norm_6,
                                                                    nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd,
                                                                    nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_4,
                                                                    nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_6,
                                                                    lower_limit_PSD_bin,upper_limit_PSD_bin,diameters,
                                                                    u_star_law, 'log_mean','regular',
                                                                    path_folder, 'fig14_raiz_rand_uncert2_plus_estand_error2_only_regular_events.png')

    #### Figure extra asked by Kok
    def concent_pm_wd(F_diffusive_nb_wd_u_star_avg_dlog,total_error_n,fig12):
        #fig12 is the figure with comparison with BFT using transformed diameters
        F_diffusive_nb_wd_u_star_avg_dlogd=copy.deepcopy(F_diffusive_nb_wd_u_star_avg_dlog)
        total_error_nb = copy.deepcopy(total_error_n)
        concent_pm_wd = list(range(len(F_diffusive_nb_wd_u_star_avg_dlogd)))
        incert_pm_wd = list(range(len(F_diffusive_nb_wd_u_star_avg_dlogd)))
        for i in range(len(F_diffusive_nb_wd_u_star_avg_dlogd)):
            concent_1 = []
            incert_1 = []
            concent_1_2_5 = []
            incert_1_2_5 = []
            concent_2_5_10 = []
            incert_2_5_10 = []
            concent_10 = []
            incert_10 = []
            for j in range(len(F_diffusive_nb_wd_u_star_avg_dlogd[0])):
                #PM1
                if fig12==True:
                    bin_concent_1_min=2
                    bin_concent_1_max=7
                    bin_concent_2_5_max=10
                    bin_concent_10_min=14
                    bin_concent_10_max=16
                else:
                    bin_concent_1_min=2
                    bin_concent_1_max=6
                    bin_concent_2_5_max=9
                    bin_concent_10_min=14
                    bin_concent_10_max=16
                concent_1.append(((F_diffusive_nb_wd_u_star_avg_dlogd[i].iloc[j, :] * dlogd)[bin_concent_1_min:bin_concent_1_max].sum())/(F_diffusive_nb_wd_u_star_avg_dlogd[i].iloc[j,:] * dlogd)[bin_concent_1_min:].sum())
                incert_1.append((np.sqrt(((total_error_nb[i].iloc[j, :] * dlogd)**2)[bin_concent_1_min:bin_concent_1_max].sum()))/(((F_diffusive_nb_wd_u_star_avg_dlogd[i].iloc[j, :] * dlogd)[bin_concent_1_min:]).sum()))
                #PM2.5
                concent_1_2_5.append(((F_diffusive_nb_wd_u_star_avg_dlogd[i].iloc[j, :] * dlogd)[bin_concent_1_max:bin_concent_2_5_max].sum())/(F_diffusive_nb_wd_u_star_avg_dlogd[i].iloc[j, :] * dlogd)[bin_concent_1_min:].sum())
                incert_1_2_5.append((np.sqrt(((total_error_nb[i].iloc[j, :] * dlogd)**2)[bin_concent_1_max:bin_concent_2_5_max].sum()))/(((F_diffusive_nb_wd_u_star_avg_dlogd[i].iloc[j, :] * dlogd)[bin_concent_1_min:]).sum()))
                #Entre 2.5 y 10
                concent_2_5_10.append(((F_diffusive_nb_wd_u_star_avg_dlogd[i].iloc[j, :] * dlogd)[bin_concent_2_5_max:bin_concent_10_min].sum())/(F_diffusive_nb_wd_u_star_avg_dlogd[i].iloc[j, :] * dlogd)[bin_concent_1_min:].sum())
                incert_2_5_10.append((np.sqrt(((total_error_nb[i].iloc[j, :] * dlogd)**2)[bin_concent_2_5_max:bin_concent_10_min].sum()))/(((F_diffusive_nb_wd_u_star_avg_dlogd[i].iloc[j, :] * dlogd)[bin_concent_1_min:]).sum()))
                #>10
                concent_10.append(((F_diffusive_nb_wd_u_star_avg_dlogd[i].iloc[j, :] * dlogd)[bin_concent_10_min:bin_concent_10_max].sum())/(F_diffusive_nb_wd_u_star_avg_dlogd[i].iloc[j, :] * dlogd)[bin_concent_1_min:].sum())
                incert_10.append((np.sqrt(((total_error_nb[i].iloc[j, :] * dlogd)**2)[bin_concent_10_min:bin_concent_10_max].sum()))/(((F_diffusive_nb_wd_u_star_avg_dlogd[i].iloc[j, :] * dlogd)[bin_concent_1_min:]).sum()))
            if len(F_diffusive_nb_wd_u_star_avg_dlogd[i])>5:
                for n in range(3):
                    concent_1[n]=np.nan
                    incert_1[n] = np.nan
                    concent_1_2_5[n]=np.nan
                    incert_1_2_5[n] = np.nan
                    concent_2_5_10[n]=np.nan
                    incert_2_5_10[n] = np.nan
                    concent_10[n]=np.nan
                    incert_10[n] = np.nan
            concent_pm_wd[i]=pd.DataFrame({'concent_042_1':concent_1,'concent_1_2_5':concent_1_2_5,'concent_2_5_10':concent_2_5_10,'concent_10':concent_10})
            incert_pm_wd[i]=pd.DataFrame({'incert_042_1':incert_1,'incert_1_2_5':incert_1_2_5,'incert_2_5_10':incert_2_5_10,'incert_10':incert_10})

        return concent_pm_wd, incert_pm_wd

    # For Diffusive flux we only plot from friction vel >0.2m/s
    def plot_extra_kok_pm_u_star(lab_y,concent_pm_wd_regular_events, concent_pm_wd_haboob_4, concent_pm_wd_haboob_6,
                                 concent_mass_pm_wd_regular_events, concent_mass_pm_wd_haboob_4,
                                 concent_mass_pm_wd_haboob_6, path, name):
        labels_u_star_intervals_west = ['', '(0.15, 0.2]', '(0.2, 0.25]', '(0.25, 0.3]', '(0.3, 0.35]', '(0.35, 0.43]',
                                        '0.60']
        labels_u_star_intervals_east = ['', '(0.15, 0.2]', '(0.2, 0.25]', '(0.25, 0.3]', '(0.3, 0.35]', '(0.35, 0.43]',
                                        '0.49']
        # labels_D = ['Reg. events D<2.5μm', 'Reg. events 2.5<D<10μm', 'Reg. events D>10μm']
        # labels_4 = ['Haboob 4/09 D<2.5μm', 'Haboob 4/09 2.5<D<10μm', 'Haboob 4/09 D>10μm']
        # labels_6 = ['Haboob 6/09 D<2.5μm', 'Haboob 6/09 2.5<D<10μm', 'Haboob 6/09 D>10μm']
        colors_D = ['darkgreen', 'Turquoise', 'DodgerBlue', 'indigo']
        colors_D_ed = ['darkgreen', 'darkcyan', 'blue', 'black']
        x = [0, 0, 0, 0, 1, 2, 3, 4]
        x_4_east = [1, 2, 3]
        x_6 = [3, 4, 5]
        titles_subplots = ['Eastern wind direction sector', 'Western wind direction sector', ]

        gs_top = plt.GridSpec(3, 2, hspace=0.07, height_ratios=[1.5, 0.25, 1.5])
        fig = plt.figure()
        all_axes = []
        for i in range(0, 3):
            if i == 1:
                continue
            else:
                axe0 = fig.add_subplot(gs_top[i, 0])
                axe1 = fig.add_subplot(gs_top[i, 1])

            all_axes = all_axes + [axe0] + [axe1]

        # Top subplots
        for i in range(1, -1, -1):
            if i == 1:
                ax1 = all_axes[0]
            else:
                ax1 = all_axes[1]
            for m, j in enumerate(concent_pm_wd_regular_events[i].columns):
                ax1.plot(x, concent_pm_wd_regular_events[i][j],
                         '*--', color=colors_D[m], markersize=10, markeredgecolor=colors_D_ed[m])
                ax1.fill_between(x, concent_pm_wd_regular_events[i][j],
                                 concent_pm_wd_regular_events[i][j] +
                                 incert_pm_wd_regular_events[i].iloc[:, m], alpha=0.3,
                                 facecolor=colors_D[m])
                ax1.fill_between(x, concent_pm_wd_regular_events[i][j],
                                 concent_pm_wd_regular_events[i][j] -
                                 incert_pm_wd_regular_events[i].iloc[:, m], alpha=0.3,
                                 facecolor=colors_D[m])
            for m, j in enumerate(concent_pm_wd_haboob_4[i].columns):
                ax1.plot(x_4_east, concent_pm_wd_haboob_4[i][j],
                         's--', color=colors_D[m], markersize=8, markeredgecolor=colors_D_ed[m])
                ax1.fill_between(x_4_east, concent_pm_wd_haboob_4[i][j],
                                 concent_pm_wd_haboob_4[i][j] +
                                 incert_pm_wd_haboob_4[i].iloc[:, m], alpha=0.3,
                                 facecolor=colors_D[m])
                ax1.fill_between(x_4_east, concent_pm_wd_haboob_4[i][j],
                                 concent_pm_wd_haboob_4[i][j] -
                                 incert_pm_wd_haboob_4[i].iloc[:, m], alpha=0.3,
                                 facecolor=colors_D[m])
            for m, j in enumerate(concent_pm_wd_haboob_6[i].columns):
                ax1.plot(x_6, concent_pm_wd_haboob_6[i][j],
                         '^--',
                         markersize=10, color=colors_D[m], markeredgecolor=colors_D_ed[m])
                ax1.fill_between(x_6, concent_pm_wd_haboob_6[i][j],
                                 concent_pm_wd_haboob_6[i][j] +
                                 incert_pm_wd_haboob_6[i].iloc[:, m], alpha=0.3,
                                 facecolor=colors_D[m])
                ax1.fill_between(x_6, concent_pm_wd_haboob_6[i][j],
                                 concent_pm_wd_haboob_6[i][j] -
                                 incert_pm_wd_haboob_6[i].iloc[:, m], alpha=0.3,
                                 facecolor=colors_D[m])
                if i == 1:
                    ax1.plot([x_6[0], x_6[2]], [concent_pm_wd_haboob_6[i][j][0], concent_pm_wd_haboob_6[i][j][2]],
                             '--', color=colors_D[m], markeredgecolor=colors_D_ed[m])
                    ax1.fill_between([x_6[0], x_6[2]],
                                     [concent_pm_wd_haboob_6[i][j][0], concent_pm_wd_haboob_6[i][j][2]],
                                     [concent_pm_wd_haboob_6[i][j][0] + incert_pm_wd_haboob_6[i].iloc[:, m][0],
                                      concent_pm_wd_haboob_6[i][j][2] + incert_pm_wd_haboob_6[i].iloc[:, m][2]],
                                     alpha=0.3,
                                     facecolor=colors_D[m])
                    ax1.fill_between([x_6[0], x_6[2]],
                                     [concent_pm_wd_haboob_6[i][j][0], concent_pm_wd_haboob_6[i][j][2]],
                                     [concent_pm_wd_haboob_6[i][j][0] - incert_pm_wd_haboob_6[i].iloc[:, m][0],
                                      concent_pm_wd_haboob_6[i][j][2] - incert_pm_wd_haboob_6[i].iloc[:, m][2]]
                                     , alpha=0.3,
                                     facecolor=colors_D[m])
            if i == 1:
                ax1.set_xticklabels(labels_u_star_intervals_west)
            else:
                ax1.set_xticklabels(labels_u_star_intervals_east)
            plt.rc('ytick', labelsize=11)
            plt.rc('xtick', labelsize=11)
            ax1.grid(b=True, which='major', color='k', linestyle='-')
            ax1.yaxis.set_minor_locator(AutoMinorLocator(2))
            ax1.grid(b=True, which='minor', color='grey', linestyle='--')
            ax1.set_title(titles_subplots[i], fontsize=18)
            ax1.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=14)
            ax1.set_ylabel(lab_y+' nb fraction per diam. range', fontsize=14)
            ax1.set_ylim(-0.04, 0.78)
            legend_elements = [Line2D([0], [0], linestyle='None', marker='s', color='dimgrey', label='Haboob 04/09',
                                      markerfacecolor='white', markersize=8),
                               Line2D([0], [0], linestyle='None', marker='^', color='dimgrey', label='Haboob 06/09',
                                      markerfacecolor='white', markersize=8),
                               Line2D([0], [0], linestyle='None', marker='*', color='dimgrey', label='Regular events',
                                      markerfacecolor='white', markersize=8)]
            ax1.legend(handles=legend_elements, loc=1)
            ax1.text(0, 0.55, '~ 0.37<D<1µm',
                     fontsize=14, color="darkgreen", weight='bold')
            ax1.text(0, 0.28, '~ 1<D<2.5µm',
                     fontsize=14, color="darkcyan", weight='bold')
            ax1.text(0, 0.12, '~ 2.5<D<10µm',
                     fontsize=14, color="blue", weight='bold')
            ax1.text(0, 0.03, '~ D>10µm',
                     fontsize=14, color="indigo", weight='bold')

        for i in range(1, -1, -1):
            if i == 1:
                ax1 = all_axes[2]
            else:
                ax1 = all_axes[3]
            for m, j in enumerate(concent_mass_pm_wd_regular_events[i].columns):
                ax1.plot(x, concent_mass_pm_wd_regular_events[i][j],
                         '*--', color=colors_D[m], markersize=10, markeredgecolor=colors_D_ed[m])
                ax1.fill_between(x, concent_mass_pm_wd_regular_events[i][j],
                                 concent_mass_pm_wd_regular_events[i][j] +
                                 incert_mass_pm_wd_regular_events[i].iloc[:, m], alpha=0.3,
                                 facecolor=colors_D[m])
                ax1.fill_between(x, concent_mass_pm_wd_regular_events[i][j],
                                 concent_mass_pm_wd_regular_events[i][j] -
                                 incert_mass_pm_wd_regular_events[i].iloc[:, m], alpha=0.3,
                                 facecolor=colors_D[m])

            for m, j in enumerate(concent_mass_pm_wd_haboob_4[i].columns):
                ax1.plot(x_4_east, concent_mass_pm_wd_haboob_4[i][j],
                         's--', color=colors_D[m], markersize=8, markeredgecolor=colors_D_ed[m])
                ax1.fill_between(x_4_east, concent_mass_pm_wd_haboob_4[i][j],
                                 concent_mass_pm_wd_haboob_4[i][j] +
                                 incert_mass_pm_wd_haboob_4[i].iloc[:, m], alpha=0.3,
                                 facecolor=colors_D[m])
                ax1.fill_between(x_4_east, concent_mass_pm_wd_haboob_4[i][j],
                                 concent_mass_pm_wd_haboob_4[i][j] -
                                 incert_mass_pm_wd_haboob_4[i].iloc[:, m], alpha=0.3,
                                 facecolor=colors_D[m])
            for m, j in enumerate(concent_mass_pm_wd_haboob_6[i].columns):
                ax1.plot(x_6, concent_mass_pm_wd_haboob_6[i][j],
                         '^--',
                         markersize=10, color=colors_D[m], markeredgecolor=colors_D_ed[m])
                ax1.fill_between(x_6, concent_mass_pm_wd_haboob_6[i][j],
                                 concent_mass_pm_wd_haboob_6[i][j] +
                                 incert_mass_pm_wd_haboob_6[i].iloc[:, m], alpha=0.3,
                                 facecolor=colors_D[m])
                ax1.fill_between(x_6, concent_mass_pm_wd_haboob_6[i][j],
                                 concent_mass_pm_wd_haboob_6[i][j] -
                                 incert_mass_pm_wd_haboob_6[i].iloc[:, m], alpha=0.3,
                                 facecolor=colors_D[m])
                if i == 1:
                    ax1.plot([x_6[0], x_6[2]],
                             [concent_mass_pm_wd_haboob_6[i][j][0], concent_mass_pm_wd_haboob_6[i][j][2]],
                             '--', color=colors_D[m], markeredgecolor=colors_D_ed[m])
                    ax1.fill_between([x_6[0], x_6[2]],
                                     [concent_mass_pm_wd_haboob_6[i][j][0], concent_mass_pm_wd_haboob_6[i][j][2]],
                                     [concent_mass_pm_wd_haboob_6[i][j][0] + incert_mass_pm_wd_haboob_6[i].iloc[:, m][
                                         0],
                                      concent_mass_pm_wd_haboob_6[i][j][2] + incert_mass_pm_wd_haboob_6[i].iloc[:, m][
                                          2]]
                                     , alpha=0.3,
                                     facecolor=colors_D[m])
                    ax1.fill_between([x_6[0], x_6[2]],
                                     [concent_mass_pm_wd_haboob_6[i][j][0], concent_mass_pm_wd_haboob_6[i][j][2]],
                                     [concent_mass_pm_wd_haboob_6[i][j][0] - incert_mass_pm_wd_haboob_6[i].iloc[:, m][
                                         0],
                                      concent_mass_pm_wd_haboob_6[i][j][2] - incert_mass_pm_wd_haboob_6[i].iloc[:, m][
                                          2]]
                                     , alpha=0.3,
                                     facecolor=colors_D[m])
            if i == 1:
                ax1.set_xticklabels(labels_u_star_intervals_west)
            else:
                ax1.set_xticklabels(labels_u_star_intervals_east)
            plt.rc('ytick', labelsize=11)
            plt.rc('xtick', labelsize=11)
            ax1.grid(b=True, which='major', color='k', linestyle='-')
            ax1.yaxis.set_minor_locator(AutoMinorLocator(2))
            ax1.grid(b=True, which='minor', color='grey', linestyle='--')
            ax1.set_title(titles_subplots[i], fontsize=18)
            ax1.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=14)
            ax1.set_ylabel(lab_y+' mass fraction per diam. range', fontsize=14)
            ax1.set_ylim(-0.1, 0.95)
            legend_elements = [Line2D([0], [0], linestyle='None', marker='s', color='dimgrey', label='Haboob 04/09',
                                      markerfacecolor='white', markersize=8),
                               Line2D([0], [0], linestyle='None', marker='^', color='dimgrey', label='Haboob 06/09',
                                      markerfacecolor='white', markersize=8),
                               Line2D([0], [0], linestyle='None', marker='*', color='dimgrey', label='Regular events',
                                      markerfacecolor='white', markersize=8)]
            ax1.legend(handles=legend_elements, loc=1)
            ax1.text(0, -0.07, '~ 0.37<D<1µm',
                     fontsize=14, color="darkgreen", weight='bold')
            ax1.text(0, 0.07, '~ 1<D<2.5µm',
                     fontsize=14, color="darkcyan", weight='bold')
            ax1.text(0, 0.66, '~ 2.5<D<10µm',
                     fontsize=14, color="blue", weight='bold')
            ax1.text(0, 0.3, '~ D>10µm',
                     fontsize=14, color="indigo", weight='bold')

        fig.text(0.09, 0.89, '(a)', fontsize=20)
        fig.text(0.5, 0.89, '(b)', fontsize=20)
        fig.text(0.09, 0.47, '(c)', fontsize=20)
        fig.text(0.5, 0.47, '(d)', fontsize=20)
        fig.tight_layout()
        fig.set_size_inches(15, 11)
        fig.savefig(path_folder + name, bbox_inches='tight', dpi=200)

    if fig_Fdiff_nb_mass_fraction == True:
        #Diff flux in number and mass
        concent_pm_wd_regular_events,incert_pm_wd_regular_events=concent_pm_wd(F_diffusive_nb_wd_u_star_avg_dlogd,total_error_nb,fig12)
        concent_pm_wd_haboob_4,incert_pm_wd_haboob_4 = concent_pm_wd(F_diffusive_nb_wd_u_star_avg_dlogd_4,total_error_nb_4,fig12)
        concent_pm_wd_haboob_6,incert_pm_wd_haboob_6 = concent_pm_wd(F_diffusive_nb_wd_u_star_avg_dlogd_6,total_error_nb_6,fig12)

        concent_mass_pm_wd_regular_events,incert_mass_pm_wd_regular_events=concent_pm_wd(F_diffusive_mass_wd_u_star_avg_dlogd,total_error_mass,fig12)
        concent_mass_pm_wd_haboob_4,incert_mass_pm_wd_haboob_4 = concent_pm_wd(F_diffusive_mass_wd_u_star_avg_dlogd_4,total_error_mass_4,fig12)
        concent_mass_pm_wd_haboob_6,incert_mass_pm_wd_haboob_6 = concent_pm_wd(F_diffusive_mass_wd_u_star_avg_dlogd_6,total_error_mass_6,fig12)

        #To calculate the estatistic significance
        #We use the standard error instead of the combination of estandard error and random uncertainty
        concent_pm_wd_regular_events_se,incert_pm_wd_regular_events_se=concent_pm_wd(F_diffusive_nb_wd_u_star_avg_dlogd,se_F_diffusive_nb_wd_u_star_avg_dlogd,fig12)

        concent_mass_pm_wd_regular_events_se,incert_mass_pm_wd_regular_events_se=concent_pm_wd(F_diffusive_mass_wd_u_star_avg_dlogd,se_F_diffusive_mass_wd_u_star_avg_dlogd,fig12)

        #We want to know if nb fraction for diameters below 1 micron when u* is between 0.15 and 0.20 m/s is statistically different to when u* is between 0.3 and 0.35 m/s
        # We perform an hypothesis contrast
        # we do not know the variance of the populations
        # and n1+n2 >30 so we use the estadistic z that follows a normal distribution
        #We do it first for western sector
        z = pd.DataFrame(np.array((concent_pm_wd_regular_events[1].iloc[-2,:]-concent_pm_wd_regular_events[1].iloc[-5,:])) / np.array(
            np.sqrt((incert_pm_wd_regular_events_se[1].iloc[-2,:]) ** 2 + (incert_pm_wd_regular_events_se[1].iloc[-5,:])** 2)))
        #We do it second for eastern sector
        z = pd.DataFrame(np.array((concent_pm_wd_regular_events[0].iloc[-2,:]-concent_pm_wd_regular_events[0].iloc[-5,:])) / np.array(
            np.sqrt((incert_pm_wd_regular_events_se[0].iloc[-2,:]) ** 2 + (incert_pm_wd_regular_events_se[0].iloc[-5,:])** 2)))


        #We want to know if submicron fraction from western wind sector is statistically different from eastern sector
        # We perform an hypothesis contrast
        # we do not know the variance of the populations
        # and n1+n2 >30 so we use the estadistic z that follows a normal distribution
        z = pd.DataFrame(np.array((concent_pm_wd_regular_events[1] - concent_pm_wd_regular_events[0])) / np.array(
            np.sqrt((incert_pm_wd_regular_events_se[1]) ** 2 + (incert_pm_wd_regular_events_se[0]) ** 2)))

        #We want to know if mass fraction for diameters above 10 microns when u* is between 0.15 and 0.20 m/s is statistically different to when u* is between 0.3 and 0.35 m/s
        # We perform an hypothesis contrast
        # we do not know the variance of the populations
        # and n1+n2 >30 so we use the estadistic z that follows a normal distribution
        #We do it first for western sector
        z = pd.DataFrame(np.array((concent_mass_pm_wd_regular_events[1].iloc[-5,:]-concent_mass_pm_wd_regular_events[1].iloc[-2,:])) / np.array(
            np.sqrt((incert_mass_pm_wd_regular_events_se[1].iloc[-2,:]) ** 2 + (incert_mass_pm_wd_regular_events_se[1].iloc[-5,:])** 2)))
        #We do it second for eastern sector
        z = pd.DataFrame(np.array((concent_mass_pm_wd_regular_events[0].iloc[-5,:]-concent_mass_pm_wd_regular_events[0].iloc[-2,:])) / np.array(
            np.sqrt((incert_mass_pm_wd_regular_events_se[0].iloc[-2,:]) ** 2 + (incert_mass_pm_wd_regular_events_se[0].iloc[-5,:])** 2)))


        #Data for the table
        #concent_mass_pm_wd_regular_events[0].mean()
        #concent_mass_pm_wd_regular_events[0].std()
        plot_extra_kok_pm_u_star('Diff. flux',concent_pm_wd_regular_events, concent_pm_wd_haboob_4, concent_pm_wd_haboob_6,
                                 concent_mass_pm_wd_regular_events, concent_mass_pm_wd_haboob_4,
                                 concent_mass_pm_wd_haboob_6,
                                 path, 'Fdiff_nb_mass_fraction_per_diam.png')

    if fig_Femitted_nb_mass_fraction == True:
        #Emitted flux in number and mass
        concent_pm_wd_regular_events,incert_pm_wd_regular_events=concent_pm_wd(F_diffusive_nb_wd_u_star_avg_dlogd,total_error_nb,fig12)
        concent_pm_wd_haboob_4,incert_pm_wd_haboob_4 = concent_pm_wd(F_diffusive_nb_wd_u_star_avg_dlogd_4,total_error_nb_4,fig12)
        concent_pm_wd_haboob_6,incert_pm_wd_haboob_6 = concent_pm_wd(F_diffusive_nb_wd_u_star_avg_dlogd_6,total_error_nb_6,fig12)

        concent_mass_pm_wd_regular_events,incert_mass_pm_wd_regular_events=concent_pm_wd(F_diffusive_mass_wd_u_star_avg_dlogd,total_error_mass,fig12)
        concent_mass_pm_wd_haboob_4,incert_mass_pm_wd_haboob_4 = concent_pm_wd(F_diffusive_mass_wd_u_star_avg_dlogd_4,total_error_mass_4,fig12)
        concent_mass_pm_wd_haboob_6,incert_mass_pm_wd_haboob_6 = concent_pm_wd(F_diffusive_mass_wd_u_star_avg_dlogd_6,total_error_mass_6,fig12)
        plot_extra_kok_pm_u_star('Emitt. flux',concent_pm_wd_regular_events, concent_pm_wd_haboob_4, concent_pm_wd_haboob_6,
                                 concent_mass_pm_wd_regular_events, concent_mass_pm_wd_haboob_4,
                                 concent_mass_pm_wd_haboob_6,
                                 path, 'Femitted_nb_mass_fraction_per_diam.png')

        #To calculate the estatistic significance
        #We use the standard error instead of the combination of estandard error and random uncertainty
        concent_pm_wd_regular_events_se,incert_pm_wd_regular_events_se=concent_pm_wd(F_diffusive_nb_wd_u_star_avg_dlogd,se_F_diffusive_nb_wd_u_star_avg_dlogd,fig12)

        concent_mass_pm_wd_regular_events_se,incert_mass_pm_wd_regular_events_se=concent_pm_wd(F_diffusive_mass_wd_u_star_avg_dlogd,se_F_diffusive_mass_wd_u_star_avg_dlogd,fig12)

        #We want to know if nb fraction for diameters below 1 micron when u* is between 0.15 and 0.20 m/s is statistically different to when u* is between 0.3 and 0.35 m/s
        # We perform an hypothesis contrast
        # we do not know the variance of the populations
        # and n1+n2 >30 so we use the estadistic z that follows a normal distribution
        #We do it first for western sector
        z = pd.DataFrame(np.array((concent_pm_wd_regular_events[1].iloc[-2,:]-concent_pm_wd_regular_events[1].iloc[-5,:])) / np.array(
            np.sqrt((incert_pm_wd_regular_events_se[1].iloc[-2,:]) ** 2 + (incert_pm_wd_regular_events_se[1].iloc[-5,:])** 2)))
        #We do it second for eastern sector
        z = pd.DataFrame(np.array((concent_pm_wd_regular_events[0].iloc[-2,:]-concent_pm_wd_regular_events[0].iloc[-5,:])) / np.array(
            np.sqrt((incert_pm_wd_regular_events_se[0].iloc[-2,:]) ** 2 + (incert_pm_wd_regular_events_se[0].iloc[-5,:])** 2)))

        #We want to know if mass fraction for diameters above 10 microns when u* is between 0.15 and 0.20 m/s is statistically different to when u* is between 0.3 and 0.35 m/s
        # We perform an hypothesis contrast
        # we do not know the variance of the populations
        # and n1+n2 >30 so we use the estadistic z that follows a normal distribution
        #We do it first for western sector
        z = pd.DataFrame(np.array((concent_mass_pm_wd_regular_events[1].iloc[-5,:]-concent_mass_pm_wd_regular_events[1].iloc[-2,:])) / np.array(
            np.sqrt((incert_mass_pm_wd_regular_events_se[1].iloc[-2,:]) ** 2 + (incert_mass_pm_wd_regular_events_se[1].iloc[-5,:])** 2)))
        #We do it second for eastern sector
        z = pd.DataFrame(np.array((concent_mass_pm_wd_regular_events[0].iloc[-5,:]-concent_mass_pm_wd_regular_events[0].iloc[-2,:])) / np.array(
            np.sqrt((incert_mass_pm_wd_regular_events_se[0].iloc[-2,:]) ** 2 + (incert_mass_pm_wd_regular_events_se[0].iloc[-5,:])** 2)))


    plt.rc('ytick', labelsize=20)
    plt.rc('xtick', labelsize=20)


    def mean_dry_dep_flux(F_diffusive_n,F_diffusive_mas,deposition_flux_nb_dry_de,deposition_flux_mass_dry_de,limits_sectors, u_star_law,type_val,norm_as_fidas):

        #if norm_as_fidas=True we select only the PSD in which all the bins from 0.421 microns are positive
        # also, for normalization we normalize first each PSD and then we calculate the mean

        #if norm_as_fidas=False we normalize the mean of the PSD. We have two methods, one using positive and neg values
        # or only using positive values in each bin for the mean

        #type_val can be 'all' or 'positive'
        #type_val=all means we use positive and neg values for the mean
        #type_val=positive means we use only positive values for the mean

        u_star_la = copy.deepcopy(u_star_law)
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

        F_diffusive_nb = copy.deepcopy(F_diffusive_n)
        F_diffusive_mass = copy.deepcopy(F_diffusive_mas)

        deposition_flux_nb_dry_dep = copy.deepcopy(deposition_flux_nb_dry_de)
        deposition_flux_mass_dry_dep = copy.deepcopy(deposition_flux_mass_dry_de)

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

            #We filter the same values than in F_diffusive_nb and F_diffusive_mass
            deposition_flux_nb_dry_dep.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0],:] = np.nan
            deposition_flux_mass_dry_dep.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0],:] = np.nan

        deposition_flux_nb_dry_dep_haboob6sept = copy.deepcopy(deposition_flux_nb_dry_dep)
        deposition_flux_nb_dry_dep_haboob6sept.loc['2019-09-04 00:00:00+00:00':'2019-09-06 15:30:00+00:00']=np.nan
        deposition_flux_nb_dry_dep_haboob6sept.loc['2019-09-06 18:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

        deposition_flux_nb_dry_dep_haboob4sept= copy.deepcopy(deposition_flux_nb_dry_dep)
        deposition_flux_nb_dry_dep_haboob4sept.loc['2019-09-04 00:00:00+00:00':'2019-09-04 19:00:00+00:00'] = np.nan
        deposition_flux_nb_dry_dep_haboob4sept.loc['2019-09-04 22:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

        deposition_flux_nb_dry_dep.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']=np.nan
        deposition_flux_nb_dry_dep.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] =np.nan

        deposition_flux_mass_dry_dep_haboob6sept = copy.deepcopy(deposition_flux_mass_dry_dep)
        deposition_flux_mass_dry_dep_haboob6sept.loc['2019-09-04 00:00:00+00:00':'2019-09-06 15:30:00+00:00']=np.nan
        deposition_flux_mass_dry_dep_haboob6sept.loc['2019-09-06 18:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

        deposition_flux_mass_dry_dep_haboob4sept= copy.deepcopy(deposition_flux_mass_dry_dep)
        deposition_flux_mass_dry_dep_haboob4sept.loc['2019-09-04 00:00:00+00:00':'2019-09-04 19:00:00+00:00'] = np.nan
        deposition_flux_mass_dry_dep_haboob4sept.loc['2019-09-04 22:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

        deposition_flux_mass_dry_dep.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']=np.nan
        deposition_flux_mass_dry_dep.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] =np.nan

        #whole campaign
        deposition_flux_nb_dry_dep_wd,deposition_flux_nb_dry_dep_wd_dlogd, deposition_flux_nb_dry_dep_wd_dlogd_norm, deposition_flux_mass_dry_dep_wd, deposition_flux_mass_dry_dep_wd_dlogd, deposition_flux_mass_dry_dep_wd_dlogd_norm = psd_classified_per_wd(deposition_flux_nb_dry_dep, deposition_flux_mass_dry_dep, sdir_avg15min, limits_sectors, dlogd, '','', only_normalization=True,last_col=True,lower_limit_PSD=False,upper_limit_PSD=False)
        #We remove the finner mode to normalize the PSD
        deposition_flux_nb_dry_dep_wd, deposition_flux_nb_dry_dep_wd_dlogd_lim, deposition_flux_nb_dry_dep_wd_dlogd_norm_lim, deposition_flux_mass_dry_dep_wd, deposition_flux_mass_dry_dep_wd_dlogd_lim, deposition_flux_mass_dry_dep_wd_dlogd_norm_lim=psd_classified_per_wd(deposition_flux_nb_dry_dep,deposition_flux_mass_dry_dep,sdir_avg15min,limits_sectors,dlogd,lower_limit_PSD_bin,'',only_normalization=True,last_col=True,lower_limit_PSD=True,upper_limit_PSD=False)

        #4th sept haboob
        deposition_flux_nb_dry_dep_wd_4, deposition_flux_nb_dry_dep_wd_dlogd_4, deposition_flux_nb_dry_dep_wd_dlogd_norm_4, deposition_flux_mass_dry_dep_wd_4, deposition_flux_mass_dry_dep_wd_dlogd_4, deposition_flux_mass_dry_dep_wd_dlogd_norm_4 = psd_classified_per_wd(
            deposition_flux_nb_dry_dep_haboob4sept, deposition_flux_mass_dry_dep_haboob4sept, sdir_avg15min, limits_sectors, dlogd, '', '',
            only_normalization=True, last_col=True, lower_limit_PSD=False, upper_limit_PSD=False)
        #We remove the finner mode to normalize the PSD
        deposition_flux_nb_dry_dep_wd_4, deposition_flux_nb_dry_dep_wd_dlogd_lim_4, deposition_flux_nb_dry_dep_wd_dlogd_norm_lim_4, deposition_flux_mass_dry_dep_wd_4, deposition_flux_mass_dry_dep_wd_dlogd_lim_4, deposition_flux_mass_dry_dep_wd_dlogd_norm_lim_4=psd_classified_per_wd(deposition_flux_nb_dry_dep_haboob4sept,deposition_flux_mass_dry_dep_haboob4sept,sdir_avg15min,limits_sectors,dlogd,lower_limit_PSD_bin,'',only_normalization=True,last_col=True,lower_limit_PSD=True,upper_limit_PSD=False)

        #6th sept haboob
        deposition_flux_nb_dry_dep_wd_6, deposition_flux_nb_dry_dep_wd_dlogd_6, deposition_flux_nb_dry_dep_wd_dlogd_norm_6, deposition_flux_mass_dry_dep_wd_6, deposition_flux_mass_dry_dep_wd_dlogd_6, deposition_flux_mass_dry_dep_wd_dlogd_norm_6 = psd_classified_per_wd(
            deposition_flux_nb_dry_dep_haboob6sept, deposition_flux_mass_dry_dep_haboob6sept, sdir_avg15min, limits_sectors, dlogd, '', '',
            only_normalization=True, last_col=True, lower_limit_PSD=False, upper_limit_PSD=False)
        #We remove the finner mode to normalize the PSD
        deposition_flux_nb_dry_dep_wd_6, deposition_flux_nb_dry_dep_wd_dlogd_lim_6, deposition_flux_nb_dry_dep_wd_dlogd_norm_lim_6, deposition_flux_mass_dry_dep_wd_6, deposition_flux_mass_dry_dep_wd_dlogd_lim_6, deposition_flux_mass_dry_dep_wd_dlogd_norm_lim_6=psd_classified_per_wd(deposition_flux_nb_dry_dep_haboob6sept,deposition_flux_mass_dry_dep_haboob6sept,sdir_avg15min,limits_sectors,dlogd,lower_limit_PSD_bin,'',only_normalization=True,last_col=True,lower_limit_PSD=True,upper_limit_PSD=False)

        ######## Dry_dep_flux per wind direction and per u_star ###########
        #First we separate data according to wind direction and u_star
        #whole campaign
        deposition_flux_nb_dry_dep_wd_u_star, deposition_flux_mass_dry_dep_wd_u_star = psd_per_wind_direction_per_u_star_or_zeta(deposition_flux_nb_dry_dep_wd, deposition_flux_mass_dry_dep_wd, indexes_timestamps, limits_sectors)
        #4th sept haboob
        deposition_flux_nb_dry_dep_wd_u_star_4, deposition_flux_mass_dry_dep_wd_u_star_4 = psd_per_wind_direction_per_u_star_or_zeta(deposition_flux_nb_dry_dep_wd_4, deposition_flux_mass_dry_dep_wd_4, indexes_timestamps4sept, limits_sectors)
        #6th sept haboob
        deposition_flux_nb_dry_dep_wd_u_star_6, deposition_flux_mass_dry_dep_wd_u_star_6 = psd_per_wind_direction_per_u_star_or_zeta(deposition_flux_nb_dry_dep_wd_6, deposition_flux_mass_dry_dep_wd_6, indexes_timestamps6sept, limits_sectors)

        # F_diffusive_dlogd per wind direction and per u_star
        #whole campaign
        deposition_flux_nb_dry_dep_wd_u_star_dlogd, deposition_flux_mass_dry_dep_wd_u_star_dlogd = psd_per_wind_direction_per_u_star_or_zeta(
            deposition_flux_nb_dry_dep_wd_dlogd, deposition_flux_mass_dry_dep_wd_dlogd, indexes_timestamps, limits_sectors)
        #haboob 4th sept
        deposition_flux_nb_dry_dep_wd_u_star_dlogd_4, deposition_flux_mass_dry_dep_wd_u_star_dlogd_4 = psd_per_wind_direction_per_u_star_or_zeta(
            deposition_flux_nb_dry_dep_wd_dlogd_4, deposition_flux_mass_dry_dep_wd_dlogd_4, indexes_timestamps4sept, limits_sectors)
        #haboob 6th sept
        deposition_flux_nb_dry_dep_wd_u_star_dlogd_6, deposition_flux_mass_dry_dep_wd_u_star_dlogd_6 = psd_per_wind_direction_per_u_star_or_zeta(
            deposition_flux_nb_dry_dep_wd_dlogd_6, deposition_flux_mass_dry_dep_wd_dlogd_6, indexes_timestamps6sept, limits_sectors)

        if norm_as_fidas==False:
            #this part is not complete but I don't use it
            # We calculate the mean PSD of dry deposition flux per wd and u_star taking into account all values in each bin
            deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd, deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim,se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd,se_deposition_flux_nb_dry_dep_u_star_avg_dlogd_norm_lim,nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd = flux_wd_u_star_or_zeta_avg(
                deposition_flux_nb_dry_dep_wd_u_star, dlogd, lower_limit_PSD_bin,'', limits_sectors, indexes_timestamps, type_val, only_normalization=False,last_col=True,lower_limit_PSD=True,upper_limit_PSD=False)
            deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd, deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim,se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd,se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim,nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd = flux_wd_u_star_or_zeta_avg(
                deposition_flux_mass_dry_dep_wd_u_star, dlogd, lower_limit_PSD_bin,'', limits_sectors, indexes_timestamps, type_val, only_normalization=False,last_col=True,lower_limit_PSD=True,upper_limit_PSD=False)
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
            deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd,deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm,deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim,se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd,se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm,se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim,nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd=psd_wd_u_star_or_zeta_avg(deposition_flux_nb_dry_dep_wd_u_star,dlogd,lower_limit_PSD_bin,'',limits_sectors,indexes_timestamps,upper_limit_PSD=False)
            deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd,deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm,deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim,se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd,se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm,se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim,nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd=psd_wd_u_star_or_zeta_avg(deposition_flux_mass_dry_dep_wd_u_star,dlogd,lower_limit_PSD_bin,'',limits_sectors,indexes_timestamps,upper_limit_PSD=False)
            #4th sept haboob
            deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4,deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_4,deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim_4,se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4,se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_4,se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim_4,nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4=psd_wd_u_star_or_zeta_avg(deposition_flux_nb_dry_dep_wd_u_star_4,dlogd,lower_limit_PSD_bin,'',limits_sectors,indexes_timestamps4sept,upper_limit_PSD=False)
            deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4,deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_4,deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim_4,se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4,se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_4,se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim_4,nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4=psd_wd_u_star_or_zeta_avg(deposition_flux_mass_dry_dep_wd_u_star_4,dlogd,lower_limit_PSD_bin,'',limits_sectors,indexes_timestamps4sept,upper_limit_PSD=False)
            #6th sept haboob
            deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6,deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_6,deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim_6,se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6,se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_6,se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim_6,nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6=psd_wd_u_star_or_zeta_avg(deposition_flux_nb_dry_dep_wd_u_star_6,dlogd,lower_limit_PSD_bin,'',limits_sectors,indexes_timestamps6sept,upper_limit_PSD=False)
            deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6,deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_6,deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim_6,se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6,se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_6,se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim_6,nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6=psd_wd_u_star_or_zeta_avg(deposition_flux_mass_dry_dep_wd_u_star_6,dlogd,lower_limit_PSD_bin,'',limits_sectors,indexes_timestamps6sept,upper_limit_PSD=False)

        return u_star_la,deposition_flux_nb_dry_dep_wd_u_star, deposition_flux_nb_dry_dep_wd_u_star_4,deposition_flux_nb_dry_dep_wd_u_star_6,deposition_flux_mass_dry_dep_wd_u_star,deposition_flux_mass_dry_dep_wd_u_star_4,deposition_flux_mass_dry_dep_wd_u_star_6,deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd,deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4,deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6, deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim,deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim_4,deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim_6,se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd,se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4,se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6,se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim,se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim_4,se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim_6,nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd,nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4,nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6,deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd,deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4,deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6, deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim,deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim_4,deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim_6,se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd,se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4,se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6,se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim,se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim_4,se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim_6,nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd,nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4,nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6

    u_star_la,deposition_flux_nb_dry_dep_wd_u_star, deposition_flux_nb_dry_dep_wd_u_star_4,deposition_flux_nb_dry_dep_wd_u_star_6,deposition_flux_mass_dry_dep_wd_u_star,deposition_flux_mass_dry_dep_wd_u_star_4,deposition_flux_mass_dry_dep_wd_u_star_6,deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd,deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4,deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6, deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim,deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim_4,deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim_6,se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd,se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4,se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6,se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim,se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim_4,se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim_6,nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd,nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4,nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6,deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd,deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4,deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6, deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim,deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim_4,deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim_6,se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd,se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4,se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6,se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim,se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim_4,se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim_6,nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd,nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4,nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6=mean_dry_dep_flux(F_diffusive_nb,F_diffusive_mass,deposition_flux_nb_dry_dep,deposition_flux_mass_dry_dep,limits_sectors,u_star_law, type_val='',norm_as_fidas=True)

    if figdry_dep==True:
        plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Dry deposition flux', 'd|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)','Norm. d|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$',
                                                                    deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd,
                                                                    deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4,
                                                                    deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6,
                                                                    se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd,
                                                                    se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4,
                                                                    se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6,
                                                                    deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim,
                                                                    deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim_4,
                                                                    deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim_6,
                                                                    se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim,
                                                                    se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim_4,
                                                                    se_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_norm_lim_6,
                                                                    nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd,
                                                                    nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4,
                                                                    nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6,
                                                                    lower_limit_PSD_bin,upper_limit_PSD_bin,diameters,
                                                                    u_star_law, 'log_mean','all',
                                                                    path_folder, 'dN_dry_dep_flux_using_tuning_modeling.png')


        plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Dry deposition flux', 'd|$\mathregular{F_{dep.m.}}$|/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)','Norm. d|$\mathregular{F_{dep.m.}}$|/dln$\mathregular{D_i}$',
                                                                    deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd,
                                                                    deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4,
                                                                    deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6,
                                                                    se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd,
                                                                    se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4,
                                                                    se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6,
                                                                    deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim,
                                                                    deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim_4,
                                                                    deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim_6,
                                                                    se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim,
                                                                    se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim_4,
                                                                    se_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_norm_lim_6,
                                                                    nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd,
                                                                    nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4,
                                                                    nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6,
                                                                    lower_limit_PSD_bin,upper_limit_PSD_bin,diameters,
                                                                    u_star_la, 'log_mean','all',
                                                                    path_folder, 'dM_dry_dep_flux_using_tuning_modeling.png')


    def ratio_dry_dep_diff(deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd,deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4,deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6,deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd,deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4,deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6,F_diffusive_nb_wd_u_star_avg_dlogd,F_diffusive_nb_wd_u_star_avg_dlogd_4,F_diffusive_nb_wd_u_star_avg_dlogd_6,
                                                               F_diffusive_mass_wd_u_star_avg_dlogd,F_diffusive_mass_wd_u_star_avg_dlogd_4,F_diffusive_mass_wd_u_star_avg_dlogd_6,nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd,nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4,nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6,nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd,nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4,nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6,lower_limit_PSD_bin,upper_limit_PSD_bin,diameters,
                                                                path_folder,ratio_minus,ratio_plus,total_emitted_flux,name):

        #ratio_minus means we calculate dep flux / (diff flux - dep flux)
        # if ratio_minus==False we calculate dep flux/diff flux

        deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd = copy.deepcopy(deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd)
        deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd = copy.deepcopy(deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd)

        deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4 = copy.deepcopy(deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4)
        deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4 = copy.deepcopy(deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4)

        deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6 = copy.deepcopy(deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6)
        deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6 = copy.deepcopy(deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6)

        F_diffusive_nb_wd_u_star_avg_dlogd=copy.deepcopy(F_diffusive_nb_wd_u_star_avg_dlogd)
        F_diffusive_mass_wd_u_star_avg_dlogd=copy.deepcopy(F_diffusive_mass_wd_u_star_avg_dlogd)

        F_diffusive_nb_wd_u_star_avg_dlogd_4=copy.deepcopy(F_diffusive_nb_wd_u_star_avg_dlogd_4)
        F_diffusive_mass_wd_u_star_avg_dlogd_4=copy.deepcopy(F_diffusive_mass_wd_u_star_avg_dlogd_4)

        F_diffusive_nb_wd_u_star_avg_dlogd_6=copy.deepcopy(F_diffusive_nb_wd_u_star_avg_dlogd_6)
        F_diffusive_mass_wd_u_star_avg_dlogd_6=copy.deepcopy(F_diffusive_mass_wd_u_star_avg_dlogd_6)


        if lower_limit_PSD_bin == 10:
            t = 3
        elif (lower_limit_PSD_bin == 5):
            t = 2
        elif (lower_limit_PSD_bin == 3) or (lower_limit_PSD_bin == 2):
            t = 2

        #if lab_var_top == 'dN/dlogd (# m⁻²s⁻¹)' or lab_var_top == 'dM/dlogd (μgm⁻²s⁻¹)':

        for s in range(len(deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd)):
            deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd[s].iloc[:,0:t]=np.nan
            deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd[s].iloc[:,0:t]=np.nan

            deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4[s].iloc[:,0:t]=np.nan
            deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4[s].iloc[:,0:t]=np.nan

            deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6[s].iloc[:,0:t]=np.nan
            deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6[s].iloc[:,0:t]=np.nan

            F_diffusive_nb_wd_u_star_avg_dlogd[s].iloc[:,0:t]=np.nan
            F_diffusive_mass_wd_u_star_avg_dlogd[s].iloc[:, 0:t] = np.nan

            F_diffusive_nb_wd_u_star_avg_dlogd_4[s].iloc[:,0:t]=np.nan
            F_diffusive_mass_wd_u_star_avg_dlogd_4[s].iloc[:, 0:t] = np.nan

            F_diffusive_nb_wd_u_star_avg_dlogd_6[s].iloc[:,0:t]=np.nan
            F_diffusive_mass_wd_u_star_avg_dlogd_6[s].iloc[:, 0:t] = np.nan


        # For Diffusive flux we only plot from friction vel >0.2m/s
        labels_u_star_intervals = ['(0.15, 0.2]','(0.2, 0.25]', '(0.25, 0.3]', '(0.3, 0.35]', '(0.35, 0.43]']

        colors_lab = ['lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey','black']
        #marks=["-v","-D","-8","-s","-p","-^","-*","-d","-h","->"]

        titles_subplots = ['Eastern wind direction sector', 'Western wind direction sector',]

        gs_top = plt.GridSpec(3, 2,hspace=0.07, height_ratios=[1.5,0.1,1.5])
        fig= plt.figure()
        all_axes=[]
        for i in range(0, 2):
            if i==1:
                continue
            else:
                axe0=fig.add_subplot(gs_top[i, 0])
                axe1=fig.add_subplot(gs_top[i, 1])

            all_axes =all_axes+ [axe0] + [axe1]

        # Top subplots
        for i in range(1,-1,-1):
            if i==1:
                ax1=all_axes[0]
            else:
                ax1 = all_axes[1]
            for j in range(deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd[i].shape[0]):
                if j==0 or j==1 or j==2 :
                    continue
                else:
                    if ratio_minus==True:
                        ax1.plot(diameters.diam_mean, (deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd[i].iloc[j, :]/(F_diffusive_nb_wd_u_star_avg_dlogd[i].iloc[j, :]-deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd[i].iloc[j, :])), linewidth=4, label='data',
                                 markersize=10, color=colors_lab[j - 3])
                    elif ratio_plus==True:
                        ax1.plot(diameters.diam_mean, (deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd[i].iloc[j, :]/(F_diffusive_nb_wd_u_star_avg_dlogd[i].iloc[j, :]+deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd[i].iloc[j, :])), linewidth=4, label='data',
                                 markersize=10, color=colors_lab[j - 3])
                    elif total_emitted_flux==True:
                        ax1.plot(diameters.diam_mean, (F_diffusive_nb_wd_u_star_avg_dlogd[i].iloc[j, :]+deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd[i].iloc[j, :]), linewidth=4, label='data',
                                 markersize=10, color=colors_lab[j - 3])
                    else:
                        ax1.plot(diameters.diam_mean,deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd[i].iloc[j,:]/F_diffusive_nb_wd_u_star_avg_dlogd[i].iloc[j,:],linewidth=4, label='data', markersize=10, color=colors_lab[j-3])

            labs_int=[]
            for s, ind in enumerate(labels_u_star_intervals):
                labs_int.append(labels_u_star_intervals[s] + ',' + str(
                        nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd[i].iloc[s+3, 0]))

            labs_int_reg=labs_int

            #####haboob 4 sept
            #colos=['dodgerblue','blue','darkblue']
            colos = [ 'silver','grey', 'black']
            for j in range(deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4[i].shape[0]):
                if ratio_minus == True:
                    ax1.plot(diameters.diam_mean, (deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4[i].iloc[j, :] /
                             (F_diffusive_nb_wd_u_star_avg_dlogd_4[i].iloc[j, :]-deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4[i].iloc[j, :])), '-s',
                             markersize=10, color=colos[j], label='data')
                elif ratio_plus == True:
                    ax1.plot(diameters.diam_mean, (deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4[i].iloc[j, :] /
                             (F_diffusive_nb_wd_u_star_avg_dlogd_4[i].iloc[j, :]+deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4[i].iloc[j, :])), '-s',
                             markersize=10, color=colos[j], label='data')
                elif total_emitted_flux==True:
                    ax1.plot(diameters.diam_mean,
                             (F_diffusive_nb_wd_u_star_avg_dlogd_4[i].iloc[j, :]+deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4[i].iloc[j, :]), '-s',
                             markersize=10, color=colos[j], label='data')
                else:
                    ax1.plot(diameters.diam_mean, deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4[i].iloc[j,:]/F_diffusive_nb_wd_u_star_avg_dlogd_4[i].iloc[j,:], '-s',
                             markersize=10, color=colos[j],label='data')

            #haboob 6th sept
            #colos=['grey','darkgrey','black']
            colos = [ 'silver','grey', 'black']
            for j in range(deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6[i].shape[0]):
                if ratio_minus == True:
                    ax1.plot(diameters.diam_mean, (deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6[i].iloc[j, :] /
                             (F_diffusive_nb_wd_u_star_avg_dlogd_6[i].iloc[j, :]-deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6[i].iloc[j, :])), '-^',
                             markersize=10, color=colos[j], label='data')
                elif ratio_plus == True:
                    ax1.plot(diameters.diam_mean, (deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6[i].iloc[j, :] /
                             (F_diffusive_nb_wd_u_star_avg_dlogd_6[i].iloc[j, :]+deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6[i].iloc[j, :])), '-^',
                             markersize=10, color=colos[j], label='data')
                elif total_emitted_flux==True:
                    ax1.plot(diameters.diam_mean,
                             (F_diffusive_nb_wd_u_star_avg_dlogd_6[i].iloc[j, :]+deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6[i].iloc[j, :]), '-^',
                             markersize=10, color=colos[j], label='data')
                else:
                    ax1.plot(diameters.diam_mean, deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6[i].iloc[j,:]/F_diffusive_nb_wd_u_star_avg_dlogd_6[i].iloc[j,:], '-^',
                             markersize=10, color=colos[j],label='data')
            labs_int=[]
            labs_hab = ['(0.20, 0.27]', '(0.27, 0.31]', '(0.31, 0.34]']
            for s, ind in enumerate(labs_hab):
                if i==1:
                    continue
                else:
                    labs_int.append(labs_hab[s] + ',' + str(
                            nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4[i].iloc[s, 0])+str(', 04/09'))
            if i == 1:
                labs_hab = ['(0.31, 0.35]', '(0.35, 0.42]', '0.60']
            else:
                labs_hab = ['(0.31, 0.35]', '(0.35, 0.42]', '0.49']
            for s, ind in enumerate(labs_hab):
                labs_int.append(labs_hab[s] + ',' + str(
                    nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6[i].iloc[s, 0])+str(', 06/09'))

            handles, labels = ax1.get_legend_handles_labels()
            print(handles)
            if i==1:
                handles=handles[-3:]
            else:
                handles=handles[-6:]

            if total_emitted_flux==False:
                loc_legend1 = 2
                loc_legend2 = 6
                box1 = (0.005, 0.845)
                box2 = (0.005, 0.915)
            else:
                loc_legend1 = 2
                loc_legend2 = 6
                box1 = (0.005, 0.2)
                box2 = (0.005, 0.26) #0.26 in nb #0.92 in mass


            legend1=ax1.legend(labs_int_reg, title='                 Regular events \n Friction velocity (ms⁻¹), nb samples',title_fontsize=17,framealpha=1, frameon=True, fontsize=16, markerscale=1,
                           handletextpad=0.05,columnspacing=0.3,loc=loc_legend1, bbox_to_anchor=box1,ncol=2)
            legend2=ax1.legend(handles,labs_int, title='                       Haboobs \n Friction velocity (ms⁻¹), nb samples, date',title_fontsize=17,framealpha=1, frameon=True, fontsize=16, markerscale=1,
                           handletextpad=0.05,columnspacing=0.3,loc=loc_legend2, bbox_to_anchor=box2,ncol=2)
            ax1.add_artist(legend1)

            #ax1.axvline(x=mean_log_diam[t], color='darkred',linestyle='dashed',linewidth=4, zorder=0)
            ax1.axvline(x=diameters.diam_mean[lower_limit_PSD_bin], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
            ax1.set_xlim(0.18, 19.2)
            plt.rc('ytick', labelsize=20)
            plt.rc('xtick', labelsize=20)
            ax1.grid(b=True, which='major', color='k', linestyle='-')
            ax1.grid(b=True, which='minor', color='grey', linestyle='--')
            ax1.yaxis.set_minor_locator(AutoMinorLocator())
            ax1.xaxis.set_minor_locator(AutoMinorLocator())
            ax1.set_xscale('log')
            if total_emitted_flux==False:
                if ratio_minus==True:
                    ax1.set_ylim(-5,5)
                else:
                    ax1.set_ylim(0,1)
            else:
                ax1.set_yscale('log')
                #ax1.set_ylim(10 ** -3, 1 * 10 ** 4)
                ax1.set_ylim(10**3, 6*10**7)
            #ax1.set_yscale('log')
            #ax1.title.set_text(titles_subplots[i])
            ax1.set_title(titles_subplots[i],fontsize=22)
            ax1.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=22)
            if ratio_minus==True:
                ax1.set_ylabel('$\mathregular{F_{dep.n.}}$/($\mathregular{F_n}$+$\mathregular{F_{dep.n.}}$)', fontsize=22)
            elif ratio_plus == True:
                ax1.set_ylabel('$\mathregular{F_{dep.n.}}$/($\mathregular{F_n}$+|$\mathregular{F_{dep.n.}}$|)',
                               fontsize=22)
            elif total_emitted_flux==True:
                #ax1.set_ylabel('$\mathregular{F_n}$+|$\mathregular{F_{dep.n.}}$|',
                #               fontsize=22)
                ax1.set_ylabel('$\mathregular{F_n}$+|c1/(Ra+Rb+RaRbvset)|',
                               fontsize=22)
            else:
                ax1.set_ylabel('|$\mathregular{F_{dep.n.}}$|/$\mathregular{F_{emi.n.}}$', fontsize=22)


        fig.text(0.09,0.89,'(a)', fontsize=22)
        fig.text(0.5,0.89,'(b)', fontsize=22)
        fig.tight_layout()
        fig.set_size_inches(23,29)
        fig.savefig(path_folder+name,bbox_inches='tight',dpi=200)

    if fig_ratio_dry_dep_diff==True:
        ratio_dry_dep_diff(deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd,
                           deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4,
                           deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6,
                           deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd,
                           deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4,
                           deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6, F_diffusive_nb_wd_u_star_avg_dlogd,
                           F_diffusive_nb_wd_u_star_avg_dlogd_4, F_diffusive_nb_wd_u_star_avg_dlogd_6,
                           F_diffusive_mass_wd_u_star_avg_dlogd, F_diffusive_mass_wd_u_star_avg_dlogd_4,
                           F_diffusive_mass_wd_u_star_avg_dlogd_6,
                           nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd,
                           nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4,
                           nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6,
                           nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd,
                           nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4,
                           nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6, lower_limit_PSD_bin,
                           upper_limit_PSD_bin, diameters,
                           path_folder, False,False,False,'ratio_dry_dep_emitted_flux.png')
        ratio_dry_dep_diff(deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd,
                           deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4,
                           deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6,
                           deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd,
                           deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4,
                           deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6, F_diffusive_nb_wd_u_star_avg_dlogd,
                           F_diffusive_nb_wd_u_star_avg_dlogd_4, F_diffusive_nb_wd_u_star_avg_dlogd_6,
                           F_diffusive_mass_wd_u_star_avg_dlogd, F_diffusive_mass_wd_u_star_avg_dlogd_4,
                           F_diffusive_mass_wd_u_star_avg_dlogd_6,
                           nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd,
                           nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4,
                           nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6,
                           nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd,
                           nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4,
                           nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6, lower_limit_PSD_bin,
                           upper_limit_PSD_bin, diameters,
                           path_folder, True,False,False,'ratio_dry_dep_diff_flux_minus_dep.png')
        ratio_dry_dep_diff(deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd,
                           deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4,
                           deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6,
                           deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd,
                           deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4,
                           deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6, F_diffusive_nb_wd_u_star_avg_dlogd,
                           F_diffusive_nb_wd_u_star_avg_dlogd_4, F_diffusive_nb_wd_u_star_avg_dlogd_6,
                           F_diffusive_mass_wd_u_star_avg_dlogd, F_diffusive_mass_wd_u_star_avg_dlogd_4,
                           F_diffusive_mass_wd_u_star_avg_dlogd_6,
                           nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd,
                           nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4,
                           nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6,
                           nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd,
                           nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4,
                           nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6, lower_limit_PSD_bin,
                           upper_limit_PSD_bin, diameters,
                           path_folder,False,True,False,'ratio_dry_dep_diff_flux_plus_dep_with_direct_z0.png')
        ratio_dry_dep_diff(deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd,
                           deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4,
                           deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6,
                           deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd,
                           deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4,
                           deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6, F_diffusive_nb_wd_u_star_avg_dlogd,
                           F_diffusive_nb_wd_u_star_avg_dlogd_4, F_diffusive_nb_wd_u_star_avg_dlogd_6,
                           F_diffusive_mass_wd_u_star_avg_dlogd, F_diffusive_mass_wd_u_star_avg_dlogd_4,
                           F_diffusive_mass_wd_u_star_avg_dlogd_6,
                           nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd,
                           nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4,
                           nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6,
                           nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd,
                           nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4,
                           nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6, lower_limit_PSD_bin,
                           upper_limit_PSD_bin, diameters,
                           path_folder,False,False,True,'dry_dep_plus_diff_flux_nb.png')
        ratio_dry_dep_diff(deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd,
                           deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4,
                           deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6,
                           deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd,
                           deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4,
                           deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6, F_diffusive_mass_wd_u_star_avg_dlogd, F_diffusive_mass_wd_u_star_avg_dlogd_4,
                           F_diffusive_mass_wd_u_star_avg_dlogd_6,
                           F_diffusive_mass_wd_u_star_avg_dlogd, F_diffusive_mass_wd_u_star_avg_dlogd_4,
                           F_diffusive_mass_wd_u_star_avg_dlogd_6,
                           nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd,
                           nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4,
                           nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6,
                           nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd,
                           nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4,
                           nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6, lower_limit_PSD_bin,
                           upper_limit_PSD_bin, diameters,
                           path_folder,False,False,True,'dry_dep_plus_diff_flux_mass.png')


    if fig_ratio_dry_dep_diff==True:
        ratio_dry_dep_diff(nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd, diameters,
                           deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd,
                           deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd, F_diffusive_nb_wd_u_star_avg_dlogd,
                           F_diffusive_mass_wd_u_star_avg_dlogd)


    def dry_dep_vel_per_ustar(u_star_law,VDDP1,path_folder,name):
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

        VDDP1_per_ustar=variable_classified_per_interval_ustar(VDDP1, indexes_timestamps)
        VDDP_mean_per_u_star=[]
        for i in range(len(VDDP1_per_ustar)):
            VDDP_mean_per_u_star.append(VDDP1_per_ustar[i].mean())

        VDDP_mean_per_u_star=pd.DataFrame(VDDP_mean_per_u_star)

        fig=plt.figure()
        colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown',
                      'grey', 'black']
        for i in range(len(VDDP_mean_per_u_star)):
            plt.plot(np.sqrt(diameters_fluxes.diam_min * diameters_fluxes.diam_max),VDDP_mean_per_u_star.iloc[i,:],color=colors_lab[i],label='Data')

        labels_u_star_intervals = np.sort(u_star_la.intervals.unique())
        labels_u_star_intervals = labels_u_star_intervals[0:-1]
        #labs_int = []
        #for s, ind in enumerate(labels_u_star_intervals):
        #    labs_int.append(labels_u_star_intervals[s] + ', ' + str(
        #        VDDP1_per_ustar[s].iloc[:,0].count()) )

        plt.yscale('log')
        plt.xscale('log')
        plt.grid(which='both')
        plt.xlabel('Mean diameter, $\mathregular{D_i}$ (µm)',fontsize=15)
        plt.ylabel('$\mathregular{v_{dep} (ms⁻¹)}$',fontsize=15)
        plt.legend(labels_u_star_intervals ,title='Friction velocity (ms⁻¹)')
        plt.gca().tick_params(labelsize=13)
        fig.tight_layout()
        fig.set_size_inches(8,6)
        fig.savefig(path_folder+name,bbox_inches='tight',dpi=200)

    if dry_dep_vel==True:
        dry_dep_vel_per_ustar(u_star_law, VDDP1,path_folder,'dry_dep_velocity_with_direct_z0.png')


    def comparison_PSD_lower_upper_fidas_diff_flux_peru_star(emitted_flux_nb_aggregat,emitted_flux_mass_aggregat,psd_dataframe_lowe,psd_dataframe_lower_mas,psd_dataframe_uppe,psd_dataframe_upper_mas,F_diffusive_n,F_diffusive_mas,u_star_law,dlogd, lower_limit_PSD_bin,upper_limit_PSD_bin,type_val_flux,type_val_fidas,path_folder,name,Meng):
        plt.rc('ytick', labelsize=13)
        plt.rc('xtick', labelsize=13)

        # For this figure we will select only two samples for representing the haboobs
        # the timestamps with the highest u*
        # 6/9 16:00h u*=0.59
        # 6/9 16:15h u*=0.49
        # We will avoid the other timetamps corresponding to haboobs
        u_star_la = copy.deepcopy(u_star_law)
        u_star_la.loc['2019-09-06 15:45:00+00:00':'2019-09-06 15:45:00+00:00'] =np.nan
        u_star_la.loc['2019-09-06 16:30:00+00:00':'2019-09-06 18:15:00+00:00'] =np.nan
        u_star_la.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] =np.nan

        #Final figure
        psd_dataframe_lower = copy.deepcopy(psd_dataframe_lowe)
        psd_dataframe_lower_mass = copy.deepcopy(psd_dataframe_lower_mas)

        psd_dataframe_upper = copy.deepcopy(psd_dataframe_uppe)
        psd_dataframe_upper_mass = copy.deepcopy(psd_dataframe_upper_mas)

        F_diffusive_nb = copy.deepcopy(F_diffusive_n)
        F_diffusive_mass = copy.deepcopy(F_diffusive_mas)

        emitted_flux_nb_aggregate=copy.deepcopy(emitted_flux_nb_aggregat)
        emitted_flux_mass_aggregate = copy.deepcopy(emitted_flux_mass_aggregat)

        psd_dataframe_lower.loc['2019-09-06 15:45:00+00:00':'2019-09-06 15:45:00+00:00'] =np.nan
        psd_dataframe_lower.loc['2019-09-06 16:30:00+00:00':'2019-09-06 18:15:00+00:00'] =np.nan
        psd_dataframe_lower.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] =np.nan

        psd_dataframe_lower_mass.loc['2019-09-06 15:45:00+00:00':'2019-09-06 15:45:00+00:00'] =np.nan
        psd_dataframe_lower_mass.loc['2019-09-06 16:30:00+00:00':'2019-09-06 18:15:00+00:00'] =np.nan
        psd_dataframe_lower_mass.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] =np.nan

        F_diffusive_mass.loc['2019-09-06 15:45:00+00:00':'2019-09-06 15:45:00+00:00'] =np.nan
        F_diffusive_mass.loc['2019-09-06 16:30:00+00:00':'2019-09-06 18:15:00+00:00'] =np.nan
        F_diffusive_mass.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] =np.nan

        F_diffusive_nb.loc['2019-09-06 15:45:00+00:00':'2019-09-06 15:45:00+00:00'] =np.nan
        F_diffusive_nb.loc['2019-09-06 16:30:00+00:00':'2019-09-06 18:15:00+00:00'] =np.nan
        F_diffusive_nb.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] =np.nan

        emitted_flux_mass_aggregate.loc['2019-09-06 15:45:00+00:00':'2019-09-06 15:45:00+00:00'] =np.nan
        emitted_flux_mass_aggregate.loc['2019-09-06 16:30:00+00:00':'2019-09-06 18:15:00+00:00'] =np.nan
        emitted_flux_mass_aggregate.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] =np.nan
        #
        emitted_flux_nb_aggregate.loc['2019-09-06 15:45:00+00:00':'2019-09-06 15:45:00+00:00'] =np.nan
        emitted_flux_nb_aggregate.loc['2019-09-06 16:30:00+00:00':'2019-09-06 18:15:00+00:00'] =np.nan
        emitted_flux_nb_aggregate.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] =np.nan

        # We create intervals of friction velocity
        u_star_la['intervals'] = pd.cut(u_star_la.u_star_law,
                                         bins=[0, 0.05, 0.1, 0.15, 0.20, 0.25, 0.30, 0.35, 0.43, 0.45, 0.5,0.6]).astype(str)

        def timestamps_friction_vel_intervals(u_star_law):
            index_0_005 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.0, 0.05]')[0], 0].index
            index_005_01 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.05, 0.1]')[0], 0].index
            index_01_015 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.1, 0.15]')[0], 0].index
            index_015_02 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.15, 0.2]')[0], 0].index
            index_020_025 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.2, 0.25]')[0], 0].index
            index_025_030 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.25, 0.3]')[0], 0].index
            index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.3, 0.35]')[0], 0].index
            index_035_043 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.35, 0.43]')[0], 0].index
            index_043_045 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.43, 0.45]')[0], 0].index
            index_045_050 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.45, 0.5]')[0], 0].index
            index_050_060 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.5, 0.6]')[0], 0].index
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
            indexes_timestamps.append([index_043_045])
            indexes_timestamps.append([index_045_050])
            indexes_timestamps.append([index_050_060])
            return indexes_timestamps

        indexes_timestamps = timestamps_friction_vel_intervals(u_star_la)

        if type_val_flux == 'only_positive':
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

        if type_val_fidas == 'only_as_flux':
            #We want to use the same data for fidas concent and diffusive flux
            # We remove the psd values in which we do not have a value of diffusive flux
            psd_dataframe_lower.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0],:] = np.nan
            psd_dataframe_lower_mass.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0],:] = np.nan

            psd_dataframe_upper.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0],:] = np.nan
            psd_dataframe_upper_mass.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0],:] = np.nan

            emitted_flux_nb_aggregate.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0],:] = np.nan
            emitted_flux_mass_aggregate.iloc[F_diffusive_nb.Cn.isna().to_numpy().nonzero()[0],:] = np.nan

        # LOWER FIDAS
        #We merge all the wind directions and separate per friction velocity
        psd_dataframe_lower_u_star,psd_dataframe_lower_mass_u_star=psd_classified_per_interval_ustar(psd_dataframe_lower, psd_dataframe_lower_mass, indexes_timestamps)
        #Mean PSD per u_star
        psd_dataframe_lower_u_star_avg_dlogd, psd_dataframe_lower_u_star_avg_dlogd_norm, psd_dataframe_lower_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_u_star_avg_dlogd, se_psd_dataframe_lower_u_star_avg_dlogd_norm, se_psd_dataframe_lower_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_u_star=psd_u_star_or_zeta_avg(
            psd_dataframe_lower_u_star, dlogd, lower_limit_PSD_bin,upper_limit_PSD_bin, indexes_timestamps,upper_limit_PSD=False)

        psd_dataframe_lower_mass_u_star_avg_dlogd, psd_dataframe_lower_mass_u_star_avg_dlogd_norm, psd_dataframe_lower_mass_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_mass_u_star_avg_dlogd, se_psd_dataframe_lower_mass_u_star_avg_dlogd_norm, se_psd_dataframe_lower_mass_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_mass_u_star=psd_u_star_or_zeta_avg(
            psd_dataframe_lower_mass_u_star, dlogd, lower_limit_PSD_bin,upper_limit_PSD_bin, indexes_timestamps,upper_limit_PSD=False)

        # UPPER FIDAS
        #We merge all the wind directions and separate per friction velocity
        psd_dataframe_upper_u_star,psd_dataframe_upper_mass_u_star=psd_classified_per_interval_ustar(psd_dataframe_upper, psd_dataframe_upper_mass, indexes_timestamps)
        #Mean PSD per u_star
        psd_dataframe_upper_u_star_avg_dlogd, psd_dataframe_upper_u_star_avg_dlogd_norm, psd_dataframe_upper_u_star_avg_dlogd_norm_lim, se_psd_dataframe_upper_u_star_avg_dlogd, se_psd_dataframe_upper_u_star_avg_dlogd_norm, se_psd_dataframe_upper_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_upper_u_star=psd_u_star_or_zeta_avg(
            psd_dataframe_upper_u_star, dlogd, lower_limit_PSD_bin,upper_limit_PSD_bin,indexes_timestamps,upper_limit_PSD=False)

        psd_dataframe_upper_mass_u_star_avg_dlogd, psd_dataframe_upper_mass_u_star_avg_dlogd_norm, psd_dataframe_upper_mass_u_star_avg_dlogd_norm_lim, se_psd_dataframe_upper_mass_u_star_avg_dlogd, se_psd_dataframe_upper_mass_u_star_avg_dlogd_norm, se_psd_dataframe_upper_mass_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_upper_mass_u_star=psd_u_star_or_zeta_avg(
            psd_dataframe_upper_mass_u_star, dlogd, lower_limit_PSD_bin,upper_limit_PSD_bin, indexes_timestamps,upper_limit_PSD=False)

        # DIFFUSIVE FLUX
        # We merge all the wind directions and separate per friction velocity
        F_diffusive_nb_u_star, F_diffusive_mass_u_star = psd_classified_per_interval_ustar(F_diffusive_nb,F_diffusive_mass,
                                                                                                        indexes_timestamps)
        #Mean PSD per u_star normalizing first each timestamp
        F_diffusive_nb_u_star_avg_dlogd, F_diffusive_nb_u_star_avg_dlogd_norm, F_diffusive_nb_u_star_avg_dlogd_norm_lim, se_F_diffusive_nb_u_star_avg_dlogd, se_F_diffusive_nb_u_star_avg_dlogd_norm, se_F_diffusive_nb_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_nb_u_star_avg_dlogd=psd_u_star_or_zeta_avg(
            F_diffusive_nb_u_star, dlogd, lower_limit_PSD_bin,upper_limit_PSD_bin,indexes_timestamps,upper_limit_PSD=False)

        F_diffusive_mass_u_star_avg_dlogd, F_diffusive_mass_u_star_avg_dlogd_norm, F_diffusive_mass_u_star_avg_dlogd_norm_lim, se_F_diffusive_mass_u_star_avg_dlogd, se_F_diffusive_mass_u_star_avg_dlogd_norm, se_F_diffusive_mass_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_mass_u_star_avg_dlogd=psd_u_star_or_zeta_avg(
            F_diffusive_mass_u_star, dlogd, lower_limit_PSD_bin,upper_limit_PSD_bin,indexes_timestamps,upper_limit_PSD=False)

        # We calculate the mean PSD of diffusive flux per wd and u_star taking into account all values in each bin
        # and we normalized the mean PSD
        # F_diffusive_nb_u_star_avg_dlogd_all, F_diffusive_nb_u_star_avg_dlogd_norm_lim_all,se_F_diffusive_nb_u_star_avg_dlogd_all,se_F_diffusive_nb_u_star_avg_dlogd_norm_lim_all,nb_samples_F_diffusive_nb_u_star_all=flux_u_star_or_zeta_avg(
        #     F_diffusive_nb_u_star, dlogd, lower_limit_PSD_bin,upper_limit_PSD_bin,indexes_timestamps,'all',lower_limit_PSD=True,upper_limit_PSD=False)
        #
        # F_diffusive_mass_u_star_avg_dlogd_all, F_diffusive_mass_u_star_avg_dlogd_norm_lim_all,se_F_diffusive_mass_u_star_avg_dlogd_all,se_F_diffusive_mass_u_star_avg_dlogd_norm_lim_all,nb_samples_F_diffusive_mass_u_star_all=flux_u_star_or_zeta_avg(
        #     F_diffusive_mass_u_star, dlogd, lower_limit_PSD_bin,upper_limit_PSD_bin,indexes_timestamps,'all',lower_limit_PSD=True,upper_limit_PSD=False)
        #
        #
        # # We calculate the mean PSD of diffusive flux per wd and u_star taking into account only positive values in each bin
        # # and we normalized the mean PSD
        # F_diffusive_nb_u_star_avg_dlogd_pos, F_diffusive_nb_u_star_avg_dlogd_norm_lim_pos,se_F_diffusive_nb_u_star_avg_dlogd_pos,se_F_diffusive_nb_u_star_avg_dlogd_norm_lim_pos,nb_samples_F_diffusive_nb_u_star_pos=flux_u_star_or_zeta_avg(
        #     F_diffusive_nb_u_star, dlogd, lower_limit_PSD_bin,upper_limit_PSD_bin,indexes_timestamps,'positive',lower_limit_PSD=True,upper_limit_PSD=False)
        #
        # F_diffusive_mass_u_star_avg_dlogd_pos, F_diffusive_mass_u_star_avg_dlogd_norm_lim_pos,se_F_diffusive_mass_u_star_avg_dlogd_pos,se_F_diffusive_mass_u_star_avg_dlogd_norm_lim_pos,nb_samples_F_diffusive_mass_u_star_pos=flux_u_star_or_zeta_avg(
        #     F_diffusive_mass_u_star, dlogd, lower_limit_PSD_bin,upper_limit_PSD_bin,indexes_timestamps,'positive',lower_limit_PSD=True,upper_limit_PSD=False)
        # EMITTED FLUX
        # We merge all the wind directions and separate per friction velocity
        emitted_flux_nb_u_star, emitted_flux_mass_u_star = psd_classified_per_interval_ustar(emitted_flux_nb_aggregate,emitted_flux_mass_aggregate,
                                                                                                        indexes_timestamps)
        #Mean PSD per u_star normalizing first each timestamp
        emitted_flux_nb_u_star_avg_dlogd, emitted_flux_nb_u_star_avg_dlogd_norm, emitted_flux_nb_u_star_avg_dlogd_norm_lim, se_emitted_flux_nb_u_star_avg_dlogd, se_emitted_flux_nb_u_star_avg_dlogd_norm, se_emitted_flux_nb_u_star_avg_dlogd_norm_lim, nb_samples_emitted_flux_nb_u_star_avg_dlogd=psd_u_star_or_zeta_avg(
            emitted_flux_nb_u_star, dlogd, lower_limit_PSD_bin,upper_limit_PSD_bin,indexes_timestamps,upper_limit_PSD=False)

        emitted_flux_mass_u_star_avg_dlogd, emitted_flux_mass_u_star_avg_dlogd_norm, emitted_flux_mass_u_star_avg_dlogd_norm_lim, se_emitted_flux_mass_u_star_avg_dlogd, se_emitted_flux_mass_u_star_avg_dlogd_norm, se_emitted_flux_mass_u_star_avg_dlogd_norm_lim, nb_samples_emitted_flux_mass_u_star_avg_dlogd=psd_u_star_or_zeta_avg(
            emitted_flux_mass_u_star, dlogd, lower_limit_PSD_bin,upper_limit_PSD_bin,indexes_timestamps,upper_limit_PSD=False)

        if Meng==True:
            # number distribution dN/dlnD
            #Data used in the first version of the paper
            integraldN = quad(dN_dlogd_kok2011, 0.37864, 21.24430)
            integraldM = quad(dM_dlogd_kok2011, 0.37864, 21.24430)
            #Data used using the new conversion
            #integraldN = quad(dN_dlogd_kok2011, 0.3808508436246593, 13.8022898248212886)
            #integraldM = quad(dM_dlogd_kok2011, 0.3808508436246593, 13.8022898248212886)
        else:
            # number distribution dN/dlnD
            integraldN = quad(dN_dlogd_kok2011, 0.36517, 19.10953)
            integraldM = quad(dM_dlogd_kok2011, 0.36517, 19.10953)

        def Norm_dN_dlogd_kok2011(x):

            equation = (1 / (2 *integraldN[0]* x ** 2)) * (1 + math.erf(math.log(x / 3.4) / (math.sqrt(2) * math.log(3)))) * (
                math.exp(-(x / 12) ** 3))
            return equation

        def Norm_dM_dlogd_kok2011(x):
            equation=(x / (2 *integraldM[0]))*(1 + math.erf(math.log(x / 3.4) / (math.sqrt(2) * math.log(3)))) * (
                     math.exp(-(x / 12) ** 3))
            return equation

        #DN_kok=pd.DataFrame(list(map(Norm_dN_dlogd_kok2011, np.arange(0.42170, 17.154, 0.01))))
        #DM_kok=pd.DataFrame(list(map(Norm_dM_dlogd_kok2011, np.arange(0.42170, 17.154, 0.01))))
        #diam_kok= np.arange(0.42170, 17.154, 0.01)
        if Meng==True:
            #Data used in the first version of the paper
            DN_kok=pd.DataFrame(list(map(Norm_dN_dlogd_kok2011, np.arange(0.37864, 21.24430, 0.01))))
            DM_kok=pd.DataFrame(list(map(Norm_dM_dlogd_kok2011, np.arange(0.37864, 21.24430, 0.01))))
            diam_kok= np.arange(0.37864, 21.24430, 0.01)
            #Data used using the new conversion
            #DN_kok=pd.DataFrame(list(map(Norm_dN_dlogd_kok2011, np.arange(0.3808508436246593, 13.8022898248212886, 0.01))))
            #DM_kok=pd.DataFrame(list(map(Norm_dM_dlogd_kok2011, np.arange(0.3808508436246593, 13.8022898248212886, 0.01))))
            #diam_kok= np.arange(0.3808508436246593, 13.8022898248212886, 0.01)
        else:
            DN_kok=pd.DataFrame(list(map(Norm_dN_dlogd_kok2011, np.arange(0.36517, 19.10953, 0.01))))
            DM_kok=pd.DataFrame(list(map(Norm_dM_dlogd_kok2011, np.arange(0.36517, 19.10953, 0.01))))
            diam_kok= np.arange(0.36517, 19.10953, 0.01)

        path_file = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/data_processing_documentation/Dust_mass_fractions_CustomizedBinEdges_BFT_supercoarse_100um.csv'
        Meng2021=pd.read_csv(path_file)

        # Data used in the first version of the paper
        #range of interest from 0.42 [32] until 19.10 [270] when considering original diameters
        #range of interest using Jeronimo's diameters from 0.38[28] in reality should be 0.378 until 21.2[293] in reality should be 21.244
        Meng2021=Meng2021.iloc[28:293, :]

        # Data used using the new conversion
        #range of interest from 0.42 [32] until 19.10 [270] when considering original diameters
        #range of interest using Jeronimo's diameters from 0.38[28] until 13.80[218] in reality should be 21.244
        #Meng2021=Meng2021.iloc[28:218, :]

        Meng2021['new_mass_fraction']=Meng2021['mass fraction']/Meng2021['mass fraction'].sum()

        dlogd_Meng = [(math.log(Meng2021['Bin upper boundary'].iloc[idx] * pow(10, -6)) - math.log(
            Meng2021['Bin lower boundary'].iloc[idx] * pow(10, -6))) for idx in range(len(Meng2021))]

        #Meng2021['new_mass_fraction_dlogd']=(Meng2021['mass fraction']/dlogd_Meng)/(Meng2021['mass fraction']/dlogd_Meng).sum()

        mean_log_diam_Meng = np.sqrt(Meng2021['Bin lower boundary'] * Meng2021['Bin upper boundary'] )

        Meng2021['number']=Meng2021['mass fraction']*Meng2021['mass fraction'].iloc[:].sum()*6/(math.pi*2.5 * pow(10, 12)* ((mean_log_diam_Meng * pow(10, -6)) ** 3))
        Meng2021['number_fraction']=(Meng2021['number'])/(Meng2021['number']).sum()

        def plot_concent_flux_per_ustar(Meng):
            plt.rc('ytick', labelsize=15)
            plt.rc('xtick', labelsize=15)
            fig = plt.figure()
            spec = plt.GridSpec(ncols=2, nrows=3, height_ratios=[1, 1,1], width_ratios=[0.5, 0.5], left=0.1,
                                right=0.95, top=0.98, bottom=0.1, hspace=0.1,
                                wspace=0.26)  # 6 columns evenly divides both 2 & 3
            all_axes = []
            for i in range(3):
                ax1 = fig.add_subplot(spec[i, 0])  # row 0 with axes spanning 2 cols on evens
                ax2 = fig.add_subplot(spec[i, 1])
                all_axes = all_axes + [ax1] + [ax2]

            gs_extra1 = plt.GridSpec(1, 1, top=0.875, bottom=0.725, left=0.135, right=0.31)
            gs_extra2 = plt.GridSpec(1, 1, top=0.875, bottom=0.725, left=0.77, right=0.945)
            gs_extra3 = plt.GridSpec(1, 1, top=0.575, bottom=0.425, left=0.135, right=0.31)
            gs_extra4 = plt.GridSpec(1, 1, top=0.575, bottom=0.425, left=0.77, right=0.945)
            gs_extra5 = plt.GridSpec(1, 1, top=0.27, bottom=0.12, left=0.135, right=0.31)
            gs_extra6 = plt.GridSpec(1, 1, top=0.27, bottom=0.12, left=0.77, right=0.945)
            extra1 = fig.add_subplot(gs_extra1[0, 0])
            extra2 = fig.add_subplot(gs_extra2[0, 0])
            extra3 = fig.add_subplot(gs_extra3[0, 0])
            extra4 = fig.add_subplot(gs_extra4[0, 0])
            extra5 = fig.add_subplot(gs_extra5[0, 0])
            extra6 = fig.add_subplot(gs_extra6[0, 0])

            extra_axes = [extra1, extra2, extra3, extra4,extra5,extra6]
            for i in range(6):
                plt.setp(all_axes[i].get_xticklabels(), visible=False)

            colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown',
                          'darkslategrey', 'grey', 'black']

            labels_u_star_intervals = np.sort(u_star_la.intervals.unique())
            labels_u_star_intervals = labels_u_star_intervals[0:8]
            labs_int = ['Kok, 2011']
            for s, ind in enumerate(labels_u_star_intervals[3:8]):
                labs_int.append(labels_u_star_intervals[s + 3] + ' ms⁻¹')
                #labs_int.append(labels_u_star_intervals[s + 4] + ' ms⁻¹ , nb= ' + str(
                #    nb_samples_F_diffusive_nb_u_star_avg_dlogd.iloc[s + 4, 0]))
            #colos = [ 'silver','grey', 'black']
            #labels_u_star_intervals = np.sort(u_star_la.intervals.unique())
            #labels_u_star_intervals = labels_u_star_intervals[0:-1]
            #labels_u_star_intervals=('(0.2, 0.25] ms⁻¹, '+ str(nb_samples_F_diffusive_nb_u_star_avg_dlogd.iloc[4, 0])+' samples')
            #labs_int = ['Kok, 2011']
            labs_int.append('0.49, haboob 6/9 16:15h')
            labs_int.append('0.60, haboob 6/9 16:00h')
            if Meng==True:
                labs_int.append('Meng, 2021')
            for i in range(6):
                ax = all_axes[i]
                ax2 = extra_axes[i]
                if i == 0 or i == 2 or i==4:
                    ax.plot(diam_kok, DN_kok[0], '--', markersize=2,
                            label='Kok, 2011', color='magenta', zorder=5)
                    ax2.plot(diam_kok, DN_kok[0], '--', markersize=2,
                             label='Kok, 2011', color='magenta', zorder=5)
                    if Meng == True:
                        ax.plot(np.sqrt(Meng2021['Bin lower boundary'] * Meng2021['Bin upper boundary']),
                                (Meng2021['number_fraction'] / dlogd_Meng), '--', markersize=2,
                                label='Meng, 2021', color='blue', zorder=7)
                        ax2.plot(np.sqrt(Meng2021['Bin lower boundary'] * Meng2021['Bin upper boundary']),
                                 (Meng2021['number_fraction'] / dlogd_Meng), '--', markersize=2,
                                 label='Meng, 2021', color='blue', zorder=7)

                else:
                    ax.plot(diam_kok, DM_kok[0], '--', markersize=2,
                            label='Kok, 2011', color='magenta', zorder=5)
                    ax2.plot(diam_kok, DM_kok[0], '--', markersize=2,
                             label='Kok, 2011', color='magenta', zorder=5)
                    if Meng==True:
                        ax.plot(np.sqrt(Meng2021['Bin lower boundary'] * Meng2021['Bin upper boundary']),
                                (Meng2021['new_mass_fraction'] / dlogd_Meng), '--', markersize=2,
                                label='Meng, 2021', color='blue', zorder=7)
                        ax2.plot(np.sqrt(Meng2021['Bin lower boundary'] * Meng2021['Bin upper boundary']),
                                 (Meng2021['new_mass_fraction'] / dlogd_Meng), '--', markersize=2,
                                 label='Meng, 2021', color='blue', zorder=7)

                if i==0:
                    variab=psd_dataframe_lower_u_star_avg_dlogd_norm_lim
                    laby='Norm. dN/dln$\mathregular{D_i}$'
                    tp=0.9
                    supt='FidasL concentrations'
                if i ==1:
                    variab=psd_dataframe_lower_mass_u_star_avg_dlogd_norm_lim
                    laby = 'Norm. dM/dln$\mathregular{D_i}$'
                    tp=1.2
                    supt = 'FidasL concentrations'
                if i==2:
                    variab=F_diffusive_nb_u_star_avg_dlogd_norm_lim
                    laby = 'Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$'
                    tp = 0.9
                    supt = 'Diffusive flux'
                if i==3:
                    variab=F_diffusive_mass_u_star_avg_dlogd_norm_lim
                    laby = 'Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$'
                    tp = 1.2
                    supt = 'Diffusive flux'
                if i == 4:
                    variab = emitted_flux_nb_u_star_avg_dlogd_norm_lim
                    laby = 'Norm. d$\mathregular{F_{emi.n}}$/dln$\mathregular{D_i}$'
                    tp = 0.9
                    supt = 'Estimated emitted flux'
                if i==5:
                    variab=emitted_flux_mass_u_star_avg_dlogd_norm_lim
                    laby = 'Norm. d$\mathregular{F_{emi.m.}}$/dln$\mathregular{D_i}$'
                    tp = 1.2
                    supt = 'Estimated emitted flux'

                for j in range(len(F_diffusive_nb_u_star_avg_dlogd_norm_lim)):
                    if (j!=3 and j!=4 and j!=5 and j!=6 and j!=7 and j!=9 and j!=10):
                        continue
                    if j==9 or j==10:
                        ax.plot(diameters.diam_mean, variab.loc[j, :],"-^",
                                markersize=7, color=colors_lab[j],zorder=3,label='Data')
                        ax2.plot(diameters.diam_mean, variab.loc[j, :],"-^",
                                markersize=5,color=colors_lab[j],zorder=3,label='Data')
                    else:
                        ax.plot(diameters.diam_mean, variab.loc[j, :],
                                linewidth=2,markersize=7,color=colors_lab[j],zorder=1,label='Data')
                        ax2.plot(diameters.diam_mean, variab.loc[j, :],
                                linewidth=2,markersize=5,color=colors_lab[j],zorder=1,label='Data')
                    ax.set_ylabel(laby, fontsize=16)
                    if i==4 or i==5:
                        ax.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=16, labelpad=3)
                    ax.set_ylim(bottom=1 * 10 ** -4, top=1.2)  # 5*10**-4, top=0.65
                    ax.set_xlim(0.18, 22)
                    # ax1.set_xlabel('Mean diameter', fontsize=16)
                    plt.rc('ytick', labelsize=13)
                    ax.grid(b=True, which='major', color='k', linestyle='-')
                    ax.grid(b=True, which='minor', color='lightgrey', linestyle='--')
                    ax.yaxis.set_minor_locator(AutoMinorLocator())
                    ax.set_xscale('log')
                    ax.set_yscale('log')
                    ax.set_title(supt,fontdict={'fontsize': 16, 'fontweight': 'medium'})

                    ax2.set_ylim(bottom=1 * 10 ** -4, top=tp)  # 5*10**-4, top=0.65
                    # ax1.set_xlabel('Mean diameter', fontsize=16)
                    plt.rc('ytick', labelsize=13)
                    ax2.set_xlim(0.18, 22)
                    ax2.grid(b=True, which='major', color='k', linestyle='-')
                    ax2.grid(b=True, which='minor', color='lightgrey', linestyle='--')
                    ax2.yaxis.set_minor_locator(AutoMinorLocator())
                    ax2.set_xscale('log')
                    handles, labels = ax.get_legend_handles_labels()
            if Meng==True:
                handles_org=[handles[0],handles[2],handles[3],handles[4],handles[5],handles[6],handles[7],handles[8],handles[1]]
                fig.legend(handles_org,labs_int, bbox_to_anchor=(0.125, -0.135, 0.8, 0.2), borderaxespad=0, ncol=5, fontsize=14,
                       handletextpad=0.2, columnspacing=0.8)
            else:
                fig.legend(labs_int, bbox_to_anchor=(0.04, -0.135, 0.8, 0.2), borderaxespad=0, ncol=4, fontsize=14,
                       handletextpad=0.2, columnspacing=0.8)

            #fig.legend(labs_int, bbox_to_anchor=(0.1, -0.148, 0.8, 0.2), borderaxespad=0, ncol=4,fontsize=14,handletextpad=0.2,columnspacing=0.8)
            fig.text(0.03, 0.98, '(a)', fontsize=18)
            fig.text(0.03, 0.67, '(c)', fontsize=18)
            fig.text(0.51, 0.98, '(b)', fontsize=18)
            fig.text(0.51, 0.67, '(d)', fontsize=18)
            fig.text(0.03, 0.37, '(e)', fontsize=18)
            fig.text(0.51, 0.37, '(f)', fontsize=18)
            fig.tight_layout()
            fig.set_size_inches(16, 14)
            fig.savefig(path_folder + name, dpi=600)

        plot_concent_flux_per_ustar(Meng)


    if fig11==True:
        comparison_PSD_lower_upper_fidas_diff_flux_peru_star(emitted_flux_nb_aggregate,emitted_flux_mass_aggregate,psd_dataframe_lower, psd_dataframe_lower_mass,
                                                             psd_dataframe_upper, psd_dataframe_upper_mass, F_diffusive_nb,
                                                             F_diffusive_mass, u_star_law, dlogd,
                                                             lower_limit_PSD_bin, upper_limit_PSD_bin, 'only_positive',
                                                             'only_as_flux',path_folder,'Fig11_with_emitted_flux',False)
    if fig12==True:
        comparison_PSD_lower_upper_fidas_diff_flux_peru_star(emitted_flux_nb_aggregate,emitted_flux_mass_aggregate,psd_dataframe_lower, psd_dataframe_lower_mass,
                                                             psd_dataframe_upper, psd_dataframe_upper_mass, F_diffusive_nb,
                                                             F_diffusive_mass, u_star_law, dlogd,
                                                             lower_limit_PSD_bin, upper_limit_PSD_bin, 'only_positive',
                                                             'only_as_flux',path_folder,'Fig12_with_emitted_flux',True)

    lambdasF2F1=pd.DataFrame([1.0020349087489777, 0.993703165501596, 1.0204146778803358, 0.9878719416009588, 0.9784748200909025,
     0.9617067753394206, 0.9784148741952664, 0.949316072549388, 0.9592794765186595, 0.9649835639486133,
     0.9510571628232484, 0.9290594871779416, 0.9595395559211213, 0.9657515495966733, 1.1042680723371803,
     1.1560657191885833])
    #We correct the Fidas1 concentrations using lambdasF2F1
    psd_dataframe_upper_corrected = pd.DataFrame()
    psd_dataframe_upper_mass_corrected = pd.DataFrame()
    for i in range(len(diameters)):
        psd_dataframe_upper_corrected[i]=psd_dataframe_upper.iloc[:,i]*np.array(lambdasF2F1.iloc[i])
        psd_dataframe_upper_mass_corrected[i] = psd_dataframe_upper_mass.iloc[:, i] * np.array(lambdasF2F1.iloc[i])

    diff_lower_upper_corr=psd_dataframe_lower.iloc[:,:-1]-psd_dataframe_upper_corrected
    diff_lower_upper_corr_mass = psd_dataframe_lower_mass.iloc[:,:-1] - psd_dataframe_upper_mass_corrected

    def plot_soil_PSD():

        #Data for extra figure on PSDs
        path_file = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/data_soil_PSD_Adolfo/PSD_paper_Cristina.xlsx'
        PSDs = pd.read_excel(path_file)
        diams = list(PSDs.iloc[4:-1,0])
        diams_min = diams

        diams = list(PSDs.iloc[5:,0])
        diams_max = diams

        diameters_PSD = pd.DataFrame({'diam_min': diams_min, 'diam_max': diams_max})
        diameters_PSD['diam_mean'] = np.sqrt(diameters_PSD.diam_min * diameters_PSD.diam_max)

        dlogd_PSD = [(math.log10(diameters_PSD.diam_max.iloc[idx] * pow(10, -6)) - math.log10(
            diameters_PSD.diam_min.iloc[idx] * pow(10, -6)))
                 for idx in range(len(diameters_PSD))]

        sed_dry=PSDs.iloc[4:-1,1]
        sed_wet=PSDs.iloc[4:-1,4]
        pav_sed_dry=PSDs.iloc[4:-1,2]
        pav_sed_wet=PSDs.iloc[4:-1,5]
        dune_dry=PSDs.iloc[4:-1,3]
        dune_wet=PSDs.iloc[4:-1,6]

        fig=plt.figure()
        #plt.plot(diameters_PSD.diam_mean,sed_dry,label='Sediment (Min. disp. PSD)', color='#8B0000',linewidth=3)
        #plt.plot(diameters_PSD.diam_mean, sed_wet, label='Sediment (Fully disp. PSD)',color='#8B0000',linestyle='dashed',
        # linewidth=2)
        plt.plot(diameters_PSD.diam_mean, pav_sed_dry, label='Paved sediment (Min. disp. PSD)',color='orange',linewidth=3) ##EEC900
        plt.plot(diameters_PSD.diam_mean, pav_sed_wet, label='Paved sediment (Fully disp. PSD)',color='orange',linestyle='dashed',
         linewidth=2)
        plt.plot(diameters_PSD.diam_mean, dune_dry, label='Sand dune (Min. disp. PSD)',color='#00008B',linewidth=3)
        plt.plot(diameters_PSD.diam_mean, dune_wet, label='Sand dune (Fully disp. PSD)',color='#00008B',linestyle='dashed',
         linewidth=2)
        plt.xlabel('Mean diameter (µm)', fontsize=15)
        plt.ylabel('Norm. dV/dlogd', fontsize=15)
        plt.grid()
        plt.legend(fontsize=15)
        plt.xscale('log')
        fig.tight_layout()
        fig.set_size_inches(10, 8)
        plt.xticks(fontsize=14)
        plt.yticks(fontsize=14)
        name = '/soil_PSD_morocco.png'
        fig.savefig(path_folder + name, bbox_inches='tight', dpi=300)

    if fig_soil_PSD==True:
        plot_soil_PSD()


    def plot_windrose_appendix(dataframe_wsp, dataframe_sdi, bins, wspd_var, sdir_var, lab_height, lab_title_legend,path_folder,name):
        dataframe_wspd = copy.deepcopy(dataframe_wsp)
        dataframe_sdir = copy.deepcopy(dataframe_sdi)

        dataframe_wspd.iloc[dataframe_sdir[sdir_var].isna().nonzero()[0], :] = np.nan
        dataframe_sdir.iloc[dataframe_wspd[wspd_var].isna().nonzero()[0], :] = np.nan

        dataframe_sdir = dataframe_sdir[sdir_var].dropna()
        dataframe_wspd = dataframe_wspd[wspd_var].dropna()

        new_labels = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]
        ax = WindroseAxes.from_ax(theta_labels=new_labels)
        ax.radii_angle = 157.5
        colors_new_cmap = ['#CD919E', '#8B2323', '#8B5A00', '#CD8162', '#EEC900', 'yellowgreen', 'steelblue', '#00008B',
                           '#EE1289']
        #colors_new_cmap = ['#CD919E','#8B2323','#8B5A00','#CD8162','#EEC900','#66CDAA','#EEEE00','#00008B','#EE1289']
        #colors_new_cmap = ['#1874CD', '#00008B', '#EEEE00', '#66CDAA', '#EEC900', '#CD8162', '#8B5A00',
        #                   '#8B2323', '#CD919E']
        if bins != 0:
            bins = bins
        else:
            bins = len(colors_new_cmap)
        ax.bar(np.array(dataframe_sdir), np.array(dataframe_wspd), nsector=16,normed=True, opening=0.95
            , colors=colors_new_cmap, bins=bins) #edgecolor='white'
        ax.set_legend(title=lab_title_legend, loc=4, decimal_places=2)
        ax.tick_params('both', labelsize=20)
        plt.setp(ax.get_legend().get_texts(), fontsize='20')  # for legend text
        plt.setp(ax.get_legend().get_title(), fontsize='20')  # for legend title
        ax.set_title(lab_height, fontsize=24)
        #plt.gca().tight_layout()
        #plt.gca().set_size_inches(18, 12)
        #plt.savefig(path_folder + name, bbox_inches='tight', dpi=300)

    if fig_windrose==True:
        plot_windrose_appendix(u_star_law, sdir_avg15min, [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.43], 'u_star_law',
                               'sdir02', 'Wind direction 2 m', 'Friction velocity (ms⁻¹)',path_folder,'wind_rose_friction_vel.png')


    def plot_fig01appendix(diameters,path_folder):
        def psd_relative(psd_dataframe_lower, psd_dataframe_lower_mass):
            # psd_dataframe_lower must contain a column called "Cn" with the total amount of particles
            # psd_dataframe_lower_mass must contain a column called "Cn_mass" with the total amount of particles
            psd_dataframe_lower_relative = []
            for idx, i in enumerate(psd_dataframe_lower.index):
                print(i, idx)
                psd_dataframe_lower_relative.append(((psd_dataframe_lower.loc[i]).iloc[0:-1]).apply(
                    lambda x: x * 100 / (psd_dataframe_lower.Cn.iloc[idx])))

            psd_dataframe_lower_relative = pd.DataFrame(psd_dataframe_lower_relative)
            #We add a column with the total number of Cn for each timestep
            psd_dataframe_lower_relative['Cn'] = psd_dataframe_lower.Cn

            psd_dataframe_lower_mass_relative = []
            for idx, i in enumerate(psd_dataframe_lower_mass.index):
                print(i, idx)
                psd_dataframe_lower_mass_relative.append(((psd_dataframe_lower_mass.loc[i]).iloc[0:-1]).apply(
                    lambda x: x * 100 / (psd_dataframe_lower_mass.Cn_mass.iloc[idx])))

            psd_dataframe_lower_mass_relative = pd.DataFrame(psd_dataframe_lower_mass_relative)
            #We add a column with the total number of Cn for each timestep
            psd_dataframe_lower_mass_relative['Cn_mass'] = psd_dataframe_lower_mass.Cn_mass

            return psd_dataframe_lower_relative, psd_dataframe_lower_mass_relative

        def plot_total_nb_15min(dataframe_15min, dataframe_15min_mass, diameters, type_mean_diam, lab_15min, title, x,
                                yaxis_log, rel_conc, path_folder, name_png):
            """This function allows to create a plot of the PSD during a time series"""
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
            hours, dateFmt, xlocator = type_plot(x)

            # yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
            # rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes
            mean_log_diam = np.sqrt(diameters.diam_min * diameters.diam_max)

            if type_mean_diam == 'log_mean':
                diameters.diam_mean = mean_log_diam

            last_col = dataframe_15min.shape[1] - 1

            fig, ((ax1, ax3)) = plt.subplots(nrows=2, ncols=1, sharex='col', sharey=False,
                                             gridspec_kw={'hspace': 0.2, 'wspace': 0.3})
            # Subplot total number particles
            ax1.plot(dataframe_15min.index,
                     dataframe_15min['Cn'], label=lab_15min, color='black')
            # ax1.scatter(dataframe_15min.index,
            # dataframe_15min['Cn'], color='black')
            # plt.ylim(-20, 40) #the maximum is around 27m/s
            ax1.set_ylabel(' Number conc.(# m⁻³)', fontsize=18)
            # ax1.set_ylabel(' Number conc. 0.20-17.78µm (# m⁻³)',fontsize=18)
            if yaxis_log == True:
                ax1.set_yscale('log')
            # ax1.set_ylim(bottom=10, top = 10**9)
            ax1.tick_params(axis='both', labelsize=18)
            plt.rc('ytick', labelsize=16)
            plt.rc('xtick', labelsize=16)
            ax1.grid(b=True, which='major', color='k', linestyle='-')
            ax1.grid(b=True, which='minor', color='grey', linestyle='--')
            # ax1.yaxis.set_minor_locator(AutoMinorLocator())
            # n = np.linspace(1, 8, 8)
            # levels=np.power(10,n)
            colors_new_cmap = ['#00008B', '#104E8B', '#436EEE', '#63B8FF', '#76EEC6', '#EEC900', '#CD8162', '#8B5A00',
                               '#8B2323']
            b = []
            for i in colors_new_cmap:
                b.append(mpl.colors.to_hex(i))

            cmap = mpl.colors.LinearSegmentedColormap.from_list(
                'Custom cmap', b, 8)
            ax2 = ax1.twinx()
            CS = ax2.contourf(dataframe_15min.index, diameters.diam_mean,
                              np.transpose(dataframe_15min.iloc[:, 0:last_col]),
                              locator=ticker.LogLocator(), cmap=cmap, alpha=0.5)
            if yaxis_log == True:
                ax2.set_yscale('log')
            p2 = ax2.get_position().get_points().flatten()
            ax_cbar1 = fig.add_axes([p2[0], 0.884, p2[2] - p2[0], 0.018])
            cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
            ax_cbar1.xaxis.set_ticks_position("top")
            ax_cbar1.tick_params(direction='out', length=2, pad=0, labelsize=14)
            if rel_conc == True:
                cbar.set_label('% Number conc. 0.25-19.11µm (% # m⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
            else:
                cbar.set_label('Number conc. 0.25-19.11µm (# m⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
                # cbar.set_label('Number conc. 0.39-42µm (# m⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
            ax2.set_ylabel('$d_P (µm)$', fontsize=18)
            ax2.set_ylim(0.26417, diameters.diam_mean.max())
            leg1 = ax1.legend(frameon=False, fontsize=18, markerscale=2, loc='best')
            leg1.set_zorder(20)
            ax1.set_zorder(ax2.get_zorder() + 1)
            ax1.patch.set_visible(False)

            # ax2.add_artist(leg1)
            # leg1.remove()
            ax1.set_xlim(dataframe_15min.index[0], dataframe_15min.index[len(dataframe_15min.index) - 1])
            # ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
            ax1.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
            ax1.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

            # Subplot mass concent 15min
            ax3.plot(dataframe_15min_mass.index,
                     dataframe_15min_mass['Cn_mass'], label=lab_15min, color='black')
            # ax3.scatter(dataframe_15min_mass.index,
            # dataframe_15min_mass['Cn_mass'], color='black')
            # plt.ylim(-20, 40) #the maximum is around 27m/s
            ax3.set_ylabel(' Mass conc.(μgm⁻³)', fontsize=18)
            if yaxis_log == True:
                ax3.set_yscale('log')
            # ax3.set_ylim(bottom=10**-4, top = 7*10**5)
            ax3.tick_params(axis='both', labelsize=18)
            plt.rc('ytick', labelsize=16)
            plt.rc('xtick', labelsize=16)
            ax3.grid(b=True, which='major', color='k', linestyle='-')
            ax3.grid(b=True, which='minor', color='grey', linestyle='--')
            # ax1.yaxis.set_minor_locator(AutoMinorLocator())
            # n = np.linspace(-4, 5, 10)
            # levels=np.power(10,n)
            ax4 = ax3.twinx()
            CS = ax4.contourf(dataframe_15min_mass.index, diameters.diam_mean,
                              np.transpose(dataframe_15min_mass.iloc[:, 0:last_col]),
                              locator=ticker.LogLocator(), cmap=cmap, alpha=0.5)
            if yaxis_log == True:
                ax4.set_yscale('log')
            p2 = ax4.get_position().get_points().flatten()
            ax_cbar1 = fig.add_axes([p2[0], 0.465, p2[2] - p2[0], 0.018])
            cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
            ax_cbar1.xaxis.set_ticks_position("top")
            ax_cbar1.tick_params(direction='out', length=2, pad=0, labelsize=14)
            if rel_conc == True:
                cbar.set_label('% Mass conc. 0.25-19.11µm (% μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
            else:
                cbar.set_label('Mass conc. 0.25-19.11µm (μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
                # cbar.set_label('Mass conc. 0.39-42µm (μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
            ax4.set_ylabel('$d_P (µm)$', fontsize=18)
            ax4.set_ylim(0.26417, diameters.diam_mean.max())
            leg1 = ax3.legend(frameon=False, fontsize=18, markerscale=2, loc='best')
            leg1.set_zorder(20)
            ax3.set_zorder(ax4.get_zorder() + 1)
            ax3.patch.set_visible(False)
            ax3.set_xlim(dataframe_15min_mass.index[0], dataframe_15min_mass.index[len(dataframe_15min_mass.index) - 1])
            ax3.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
            ax3.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
            ax3.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
            if x == 2:
                for index, label in enumerate(ax3.xaxis.get_ticklabels()):
                    if index % 2 != 0:
                        label.set_visible(False)
            # ax3.tick_params(axis='x',rotation=30)
            fig.set_size_inches(20, 10)
            # fig.text(0.08, 0.5, ' Number conc. 0.20-17.78µm (# m⁻³)',fontsize=18,va='center', rotation='vertical',weight='bold')
            # fig.text(0.52, 0.5, ' Mass conc. 0.20-17.78µm (μgm⁻³)',fontsize=18, va='center', rotation='vertical',weight='bold')
            fig.suptitle(title, fontsize=25)
            fig.savefig(path_folder + name_png)

        # Relative number and mass lower fidas
        psd_dataframe_lower_rel, psd_dataframe_lower_mass_rel = psd_relative(psd_dataframe_lower,psd_dataframe_lower_mass)
        plot_total_nb_15min(psd_dataframe_lower_rel, psd_dataframe_lower_mass_rel,diameters,'log_mean', '15min_avg',
                            'Lower fidas', 2, True, True, path_folder,
                            'fig01_appendix')

    if fig01appendix==True:
        plot_fig01appendix(diameters, path_folder)