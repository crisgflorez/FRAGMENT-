#!/usr/bin/env python
import pandas as pd
import numpy as np
import datetime
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
from Open_netcdf_files import open_saltation_netcdf,open_psd_level2_netcdf, open_friction_vel_netcdf, open_datalogger_netcdf, open_any_netcdf
from collections import OrderedDict
from calculations_PSD import variable_classified_per_interval_ustar,dM_dlogd_kok2011,dN_dlogd_kok2011,flux_u_star_or_zeta_avg,psd_classified_per_interval_ustar,psd_u_star_or_zeta_avg,variable_classified_per_wd_per_interval_ustar,flux_wd_u_star_or_zeta_avg,psd_per_wind_direction_per_u_star_or_zeta,psd_wd_u_star_or_zeta_avg,psd_classified_per_wd,PSD_in_mass, PSD_mean,PSD_median,PSD_P10,PSD_P90, PSD_in_volume,vol_weighted_diameter,nb_weighted_diameter,variable_classified_per_wd
from plots_PSD import plot_PSD_together_upper_lower,plot_PSD_together_dust_fluxes,plot_total_dust_flux_nb_per_bin, plot_total_dust_flux_mass_per_bin, plot_total_dust_flux_nb, plot_total_dust_flux_mass, plot_comparison_total_dust_flux_nb
from matplotlib.pyplot import cm
import math
from plots_PSD import plot_mean_PSD_ustar_int,plot_total_nb_15min1h2h,plot_total_nb_15min
from matplotlib.ticker import AutoMinorLocator
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
from wind_direction_mean_functions import wind_components, wind_direction, mean_sdir
from plots_PSD import type_plot
from matplotlib import ticker, cm
import matplotlib.ticker as mticker
import matplotlib.ticker as mtick
from Dust_flux_calculations_final_v2 import calculations_dust_fluxes
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
from matplotlib.ticker import AutoMinorLocator
import copy
from scipy.integrate import quad
import matplotlib as mpl
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr
from  matplotlib.colors import LogNorm
#from windrose_adapted import WindroseAxes, clean
#from windrose_adapted import WindAxes
import statsmodels.formula.api as smf
import statsmodels.api as sm
from matplotlib.lines import Line2D

########################################################################################
########################################################################################

#We plot the figures that we want each time
#take into account that fig03, fig04 and fig05 are done without integrating the PSD
#fig02: Time series meteo+dust concent. fidas
fig02=True
#fig03: Time series dynamical parameters+fluxes+F/Q. F in integrated resolution of bins.
fig03=False
#fig04: u* highligting F, F/Q and Q
fig04=False
#fig05: Tot fluxes vs u* taking into account z/L
fig05=True
#fig06 and fig06: PSD of lower fidas
fig06=False
fig07=False
#fig08 and fig09: PSD of diff flux
fig0809=False
#fig 10: Comparison PSD fluxes, fidas and Kok
fig10=False
#fig11 : u* vs z0
fig11=False
#fig12 : F vs Q
fig12=False
figdry_dep=False #deposition flux
fig_kinetic_turb=False
fig_ratio_dry_dep_diff=False
fig_soil_PSD=True
fig01appendix=False  #relative terms
fig02appendix=False  #PM values
dry_dep_vel=False #dry deposition velocity

corrected_val=False #We use or not the intercomparison period of fidas to correct the data
limit_int=True #we remove part of the intervals in the PSD

method='original_diameters' #can be also 'Yue' or 'Jeronimo' or 'original_diameters
#dust_shape can be 'sphere' or shape='ellipsoid'
dust_shape='ellipsoid'
ref_ind=3

##For fig07, 08, 09 and 10 we want to reduce the number of intervals, aggregation by 4 the intervals
if fig02==True or fig04==True or fig06==True or fig11==True or fig12==True or fig01appendix==True or fig02appendix==True:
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


def paper1_whole_code(nb_group_int,lower_limit_PSD_bin, upper_limit_PSD_bin,corrected_val,limit_int,aggreg_int, fig02,fig03,fig04,fig05,fig06,fig07,fig0809,fig10,fig01appendix,fig02appendix):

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

    ############## NETCDF FILES DATALOGGER 1 ################################
    path_folder = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/Figures_paper1/final_figs/until1oct/'
    #We specify the frequency of the data (for instruments connected to datalogger 1 is always 1S) and the path where we have the netcdf files
    Freq = '1S'
    dat_nb = 1  #dat_nb=1 refers to datalogger1 and dat_nb=2 refers to datalogger2
    ###PRESSURE###
    path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/barometer/p015.nc'
    p = open_datalogger_netcdf(path, Freq='1S', dat_nb=1)
    p = p.replace(-9999, np.nan)

    ######## TEMPERATURE ##########
    path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/rtd_temp/t.nc'  #Path where it is the temperature file
    t= open_datalogger_netcdf(path, Freq, dat_nb)
    t = t.replace(-9999, np.nan) #This is to replace all the -9999 by nans

    ######## TEMPERATURE 0.5m ##########
    path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/temp_rh/t005.nc'  #Path where it is the temperature at 0,5m file
    t005= open_datalogger_netcdf(path, Freq, dat_nb)
    t005 = t005.replace(-9999, np.nan) #This is to replace all the -9999 by nans

    ######## RELATIVE HUMIDITY 0.5m ##########
    path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/temp_rh/rh005.nc'  #Path where it is the relative humidity at 0.5m file
    rh005 = open_datalogger_netcdf(path, Freq, dat_nb)
    rh005 = rh005.replace(-9999, np.nan) #This is to replace all the -9999 by nans

    ##### WIND SPEED ######
    path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/2dsonics/wspd.nc'  #Path where it is the wind speed file
    wspd = open_datalogger_netcdf(path, Freq, dat_nb)
    wspd = wspd.replace(-9999, np.nan) #This is to replace all the -9999 by nans
    ##### WIND DIRECTION ######
    path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/2dsonics/sdir.nc'  #Path where it is the wind direction file
    sdir = open_datalogger_netcdf(path, Freq, dat_nb)
    sdir = sdir.replace(-9999, np.nan) #This is to replace all the -9999 by nans
    ##### SOIL HUMIDITY1######
    path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/reflectometers/smch1.nc'  #Path where it is the smch1 file
    smch1 = open_datalogger_netcdf(path, Freq, dat_nb)
    smch1 = smch1.replace(-9999, np.nan) #This is to replace all the -9999 by nans
    ##### SOIL HUMIDITY2######
    path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/reflectometers/smch2.nc'  #Path where it is the smch2 file
    smch2 = open_datalogger_netcdf(path, Freq, dat_nb)
    smch2 = smch2.replace(-9999, np.nan) #This is to replace all the -9999 by nans
    ##### SOIL HUMIDITY3######
    path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/reflectometers/smcv.nc'  #Path where it is the smcv file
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
    path_u = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/u_star_law.nc'
    u_star_law = open_friction_vel_netcdf(path_u)
    u_star_law = u_star_law.replace(-9999, np.nan)
    ##### ROUGHNESS LENGTH #######
    path_z0 = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/z0_law.nc'
    z0_law = (open_friction_vel_netcdf(path_z0))
    z0_law = z0_law.replace(-9999, np.nan)
    ##### HEAT FLUX #######
    path_hfx = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/hfx_law.nc'
    hfx_law = (open_friction_vel_netcdf(path_hfx))
    hfx_law =hfx_law.replace(-9999, np.nan)
    #### Z/l=ZETA ####
    path_zeta_law = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/zeta_law.nc'
    zeta_law = open_friction_vel_netcdf(path_zeta_law)
    zeta_law  = zeta_law.replace(-9999, np.nan)
    path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/santris/MOR19_201909'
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
            '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190903_111500_corrected.nc',
            '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190907_111500_corrected.nc']
    else:
        path_lower= ['/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190903_111500.nc', '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190907_111500.nc']

    path_upper = [
        '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190903_111500.nc',
        '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190907_111500.nc']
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

    #We transform psd from number to mass in micrograms/m³
    psd_dataframe_upper['Cn'] = psd_dataframe_upper.iloc[:, 0:(psd_dataframe_upper.shape[1])].sum(axis=1,min_count=1)
    psd_dataframe_upper_mass = PSD_in_mass(psd_dataframe_upper, diameters,'log_mean')
    psd_dataframe_upper=psd_dataframe_upper*pow(10, 6)#we transform Particles/cm³ to Particles/m³

    psd_dataframe_lower['Cn'] = psd_dataframe_lower.iloc[:, 0:(psd_dataframe_lower.shape[1])].sum(axis=1,min_count=1)
    psd_dataframe_lower_mass = PSD_in_mass(psd_dataframe_lower, diameters,'log_mean')
    psd_dataframe_lower=psd_dataframe_lower*pow(10, 6)#we transform Particles/cm³ to Particles/m³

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

    # We load diffusive fluxes
    #upper_limit_bin=73 if we want to group later by 3 or 4 contiguous bins or without grouping
    #when we group by 4 last bin contains 3 original bins instead of 4 due to the total amount of bins
    #upper_llimit_bin=72 if we want to group later by 2 contiguous bins
    Z0S1,VDDP2, F_diffusive_nb, F_diffusive_mass, F_diffusive_nb_without_heavy_correction, F_diffusive_mass_without_heavy_correction, deposition_flux_nb, deposition_flux_mass, a_upper_inst_F, b_upper_inst_F, c_upper_inst_F, C_r_nb_upper_inst_F, C_r_upper_inst_F, F_c_nb, F_c_mass, surf_deposition_flux_nb_upper_inst_F, surf_deposition_flux_mass_upper_inst_F, dust_flux_nb_inst_F, dust_flux_mass_inst_F, diameters_fluxes = calculations_dust_fluxes(
        method,dust_shape,ref_ind,method=1, z0_type='instant', model='Freire', lower_limit_PSD_bin=10, upper_limit_PSD_bin=73, limit_int=True,heavy_corr=False,
        aggreg_int=False, corrected_val=False, friction_vel='law', only_pos_val=False)


    #This just to be able to extract VDDP1
    Z0S12, psd_intermediate_nb2, psd_intermediate_mass2, terminal_vel_avg15min2, VDDP1, F_diffusive_nb2, F_diffusive_mass2, F_diffusive_nb_without_heavy_correction2, F_diffusive_mass_without_heavy_correction2, deposition_flux_nb2, deposition_flux_mass2, F_c_nb2, F_c_mass2, deposition_flux_nb_dry_dep, deposition_flux_mass_dry_dep, dust_flux_nb_dd2, dust_flux_mass_dd2, diameters2 = calculations_dust_fluxes(
        method, dust_shape, ref_ind, method=2, z0_type='', model='', lower_limit_PSD_bin=10, upper_limit_PSD_bin=73,
        limit_int=True, heavy_corr=False,aggreg_int=False, corrected_val=False, friction_vel='law', only_pos_val=False)

    #For the first paper we use F_diffusive without correction for heavy particle
    #For shortening the name I impose the following:
    F_diffusive_nb=F_diffusive_nb_without_heavy_correction
    F_diffusive_mass=F_diffusive_mass_without_heavy_correction

    #In the code is define as negative but we are interested in absolute values
    deposition_flux_nb_dry_dep=-deposition_flux_nb_dry_dep
    deposition_flux_mass_dry_dep=-deposition_flux_mass_dry_dep

    if aggreg_int == True:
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
    psd_dataframe_upper = psd_dataframe_upper.loc[interval_of_study_start:interval_of_study_end]
    psd_dataframe_upper_mass = psd_dataframe_upper_mass.loc[interval_of_study_start:interval_of_study_end]
    psd_dataframe_lower = psd_dataframe_lower.loc[interval_of_study_start:interval_of_study_end]
    psd_dataframe_lower_mass = psd_dataframe_lower_mass.loc[interval_of_study_start:interval_of_study_end]
    F_diffusive_nb = F_diffusive_nb.loc[interval_of_study_start:interval_of_study_end]
    F_diffusive_mass = F_diffusive_mass.loc[interval_of_study_start:interval_of_study_end]
    #F_diffusive_nb_without_heavy_correction =F_diffusive_nb_without_heavy_correction.loc[interval_of_study_start:interval_of_study_end]
    #F_diffusive_mass_without_heavy_correction = F_diffusive_mass_without_heavy_correction.loc[interval_of_study_start:interval_of_study_end]
    sandblasting_eff = pd.DataFrame((F_diffusive_mass.Cn_mass / 10 ** (9)) / (Q_avg15min.Q_santri4_bf))
    sandblasting_eff.iloc[(np.where(sandblasting_eff < 0))[0]] = np.nan



    #u_star_law['colors']=np.nan
    #u_star_law.colors[u_star_law.intervals == '(0.0, 0.05]']='purple'
    #u_star_law.colors[u_star_law.intervals == '(0.05, 0.1]']='blue'
    #u_star_law.colors[u_star_law.intervals == '(0.1, 0.15]']='cyan'
    #u_star_law.colors[u_star_law.intervals == '(0.15, 0.2]']='green'
    #u_star_law.colors[u_star_law.intervals == '(0.2, 0.25]']='yellow'
    #u_star_law.colors[u_star_law.intervals == '(0.25, 0.3]']='orange'
    #u_star_law.colors[u_star_law.intervals == '(0.3, 0.35]']='red'
    #u_star_law.colors[u_star_law.intervals == '(0.35, 0.43]']='brown'
    #u_star_law.colors[u_star_law.intervals == '(0.43, 0.45]']='lightgrey'
    #u_star_law.colors[u_star_law.intervals == '(0.45, 0.6]']='darkgrey'


    dlogd = [(math.log(diameters.diam_max.iloc[idx] * pow(10, -6)) - math.log(diameters.diam_min.iloc[idx] * pow(10, -6))) for idx in range(len(diameters))]

    #We create new sectors of wind direction only two directions
    limits_sectors = [((sdir_avg15min.sdir02 >= 330) & (sdir_avg15min.sdir02 <= 360))|
                      ((sdir_avg15min.sdir02 >= 0) & (sdir_avg15min.sdir02 < 150)),
                                 ((sdir_avg15min.sdir02 >= 150) & (sdir_avg15min.sdir02 < 330))]
    limits_sectors_labels=['((sdir_avg15min.sdir02 >= 330) & (sdir_avg15min.sdir02 <= 360))|((sdir_avg15min.sdir02 >= 0) & (sdir_avg15min.sdir02 < 150))',
                      '((sdir_avg15min.sdir02 >= 150) & (sdir_avg15min.sdir02 < 330))']


    if fig_kinetic_turb==True:
        Freq = '20L'
        dat_nb = 2  # dat_nb=1 refers to datalogger1 and dat_nb=2 refers to datalogger2
        path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1c/3dsonics/w.nc'  # Path where it is w file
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
        #w = w.loc[interval_of_study_start:interval_of_study_end]
        del w

        path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1c/3dsonics/u.nc'  # Path where it is w file
        u = open_datalogger_netcdf(path, Freq, dat_nb)
        u = u.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

        days_campaign = list(OrderedDict.fromkeys(list(u.index.day)))
        # function cov of python calculate the covariance by dividing per n-1 instead of n
        # when there is a nan automatically cov deletes that pair of data
        # min_periods=30000 makes that the covariance is only calculated when there are at least 10min of data. If this not happen then it is written a nan
        # we want to calculate the variance that it is the same as calculating the covariance of the same variable
        u01u01 = u.groupby(pd.Grouper(freq='15Min', closed='left', label='right')).apply(
            lambda x: x['u01'].cov(x['u01'], min_periods=30000))

        u01u01 = u01u01.loc[interval_of_study_start:interval_of_study_end]
        del u

        path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1c/3dsonics/v.nc'  # Path where it is w file
        v = open_datalogger_netcdf(path, Freq, dat_nb)
        v = v.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

        days_campaign = list(OrderedDict.fromkeys(list(v.index.day)))
        # function cov of python calculate the covariance by dividing per n-1 instead of n
        # when there is a nan automatically cov deletes that pair of data
        # min_periods=30000 makes that the covariance is only calculated when there are at least 10min of data. If this not happen then it is written a nan
        # we want to calculate the variance that it is the same as calculating the covariance of the same variable
        v01v01 = v.groupby(pd.Grouper(freq='15Min', closed='left', label='right')).apply(
            lambda x: x['v01'].cov(x['v01'], min_periods=30000))

        v01v01 = v01v01.loc[interval_of_study_start:interval_of_study_end]
        del v

        TKE=0.5*(u01u01+v01v01+w01w01)

        u_star_ec = open_friction_vel_netcdf(
            path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/u_star_ec.nc')
        u_star_ec = u_star_ec.replace(-9999, np.nan)
        u_star_ec = u_star_ec.loc[interval_of_study_start:interval_of_study_end]
        turb_indicator=TKE/(u_star_law.u_star_law**2)

        turb_indicator2=TKE/(u_star_ec.u_star_1m_ec**2)

        plt.figure()
        plt.plot(TKE)
        dateFmt = md.DateFormatter('%d%b')
        xlocator = md.DayLocator(interval=2)
        hours = md.DayLocator(interval=1)  # mark every day at 00min
        plt.grid(b=True, which='major', color='k', linestyle='-')
        plt.grid(b=True, which='minor', color='grey', linestyle='--')
        plt.gca().set_xlim(u01u01.index[0], u01u01.index[len(u01u01.index) - 1])
        plt.gca().xaxis.set_major_formatter(dateFmt)
        plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
        plt.gca().xaxis.set_minor_locator(xlocator)
        plt.ylabel('TKE(m²s⁻²)')

        plt.figure()
        plt.plot(turb_indicator)
        dateFmt = md.DateFormatter('%d%b')
        xlocator = md.DayLocator(interval=1)
        hours = md.DayLocator(interval=2)  # mark every day at 00min
        plt.grid(b=True, which='major', color='k', linestyle='-')
        plt.grid(b=True, which='minor', color='grey', linestyle='--')
        plt.gca().set_xlim(u01u01.index[0], u01u01.index[len(u01u01.index) - 1])
        plt.gca().xaxis.set_major_formatter(dateFmt)
        plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
        plt.gca().xaxis.set_minor_locator(xlocator)
        plt.ylabel('TKE/u*²')
        plt.ylim(0,1000)

        Q_divided_u_star3=Q_avg15min.Q_santri4_bf/(u_star_law.u_star_law)**3
        plt.figure()
        plt.plot(Q_divided_u_star3)
        dateFmt = md.DateFormatter('%d%b')
        xlocator = md.DayLocator(interval=1)
        hours = md.DayLocator(interval=2)  # mark every day at 00min
        plt.grid(b=True, which='major', color='k', linestyle='-')
        plt.grid(b=True, which='minor', color='grey', linestyle='--')
        plt.gca().set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index) - 1])
        plt.gca().xaxis.set_major_formatter(dateFmt)
        plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
        plt.gca().xaxis.set_minor_locator(xlocator)
        plt.ylabel('Q/u*³')
        plt.ylim(0,1000)

        #We try to isolate the directions of wind between 300-10º
    #We create new sectors of wind direction only two directions
    #limits_sectors = [((sdir_avg15min.sdir02 >= 300) & (sdir_avg15min.sdir02 <= 360))|
    #                  ((sdir_avg15min.sdir02 >= 0) & (sdir_avg15min.sdir02 < 10)),
    #                             ((sdir_avg15min.sdir02 >= 10) & (sdir_avg15min.sdir02 < 300))]
    #limits_sectors_labels=['((sdir_avg15min.sdir02 >= 300) & (sdir_avg15min.sdir02 <= 360))|((sdir_avg15min.sdir02 >= 0) & (sdir_avg15min.sdir02 < 10))',
    #                  '((sdir_avg15min.sdir02 >= 10) & (sdir_avg15min.sdir02 < 300))']


    #We try to isolate 3 wind sectors 10º-130º // 130º-250º // 250º-10º
    #We create new sectors of wind direction only two directions
    #limits_sectors = [((sdir_avg15min.sdir02 >= 250) & (sdir_avg15min.sdir02 <= 360))|
    #                  ((sdir_avg15min.sdir02 >= 0) & (sdir_avg15min.sdir02 < 10)),
    #                             ((sdir_avg15min.sdir02 >= 10) & (sdir_avg15min.sdir02 < 130))]
    #limits_sectors_labels=['((sdir_avg15min.sdir02 >= 250) & (sdir_avg15min.sdir02 <= 360))|((sdir_avg15min.sdir02 >= 0) & (sdir_avg15min.sdir02 < 10))',
    #                  '((sdir_avg15min.sdir02 >= 10) & (sdir_avg15min.sdir02 < 130))']

    #limits_sectors = [((sdir_avg15min.sdir02 >= 250) & (sdir_avg15min.sdir02 <= 360))|
    #                  ((sdir_avg15min.sdir02 >= 0) & (sdir_avg15min.sdir02 < 10)),
    #                             ((sdir_avg15min.sdir02 >= 130) & (sdir_avg15min.sdir02 < 250))]
    #limits_sectors_labels=['((sdir_avg15min.sdir02 >= 250) & (sdir_avg15min.sdir02 <= 360))|((sdir_avg15min.sdir02 >= 0) & (sdir_avg15min.sdir02 < 10))',
    #                  '((sdir_avg15min.sdir02 >= 130) & (sdir_avg15min.sdir02 < 10))']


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
        colors_new_cmap = ['#CD919E','#8B2323','#8B5A00','#CD8162','#EEC900','#66CDAA','#EEEE00','#00008B','#EE1289']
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

    plot_windrose_appendix(u_star_law, sdir_avg15min, [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.43], 'u_star_law',
                           'sdir02', 'Wind direction 2 m', 'Friction velocity (ms⁻¹)',path_folder,'wind_rose_friction_vel.png')

    def plot_fig11_28072022(u_star_la, z0_la, wspd_avg15min, sdir_avg15min):
        z0_law = copy.deepcopy(z0_la)
        u_star_law = copy.deepcopy(u_star_la)
        z0_law.z0_law[wspd_avg15min.wspd02 < 5] = np.nan
        z0_law.z0_law[u_star_law.u_star_law < 0.15] = np.nan
        u_star_law.u_star_law[wspd_avg15min.wspd02 < 5] = np.nan
        u_star_law.u_star_law[u_star_law.u_star_law < 0.15] = np.nan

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

        fig = plt.figure()
        spec = plt.GridSpec(ncols=2, nrows=2, height_ratios=[1, 1], width_ratios=[0.5, 0.5], left=0.1,
                            right=0.95, top=0.98, bottom=0.03, hspace=0.05,
                            wspace=0.18)  # 6 columns evenly divides both 2 & 3

        ax1 = fig.add_subplot(spec[0:2, 0])  # row 0 with axes spanning 2 cols on evens
        ax2 = fig.add_subplot(spec[0, 1])
        ax3 = fig.add_subplot(spec[1, 1])
        plt.setp(ax2.get_xticklabels(), visible=False)
        sc = ax1.scatter(u_star_law.u_star_law, z0_law.z0_law, c=sdir_avg15min.sdir02, cmap=cmap, norm=norm, s=20,
                         edgecolors='none')
        ax1.set_yscale('log')
        # ax1.set_xscale('log')
        ax1.set_xlim(0.1, 0.6)
        ax1.set_ylim(10 ** -7, 10 ** -2)
        ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
        ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')
        ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
        ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
        ax1.minorticks_on()
        ax1.set_axisbelow(True)
        # Adding the colorbar
        cbaxes = fig.add_axes([0.1, 1.02, 0.39, 0.01])
        axcb = fig.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
        axcb.ax.tick_params(labelsize=15)
        axcb.solids.set(alpha=1)
        # axcb.mappable.set_clim(-6,2)
        axcb.set_label('Wind direction 2m (°)', fontsize=15, labelpad=-49)

        # We delete nan values because if not we can't apply linear regression
        # We remove the diffusive_flux values in which total net diffusive flux in mass is negative
        u_star_law.iloc[z0_law.z0_law.isna().nonzero()[0], :] = np.nan
        z0_law.iloc[u_star_law.u_star_law.isna().nonzero()[0], :] = np.nan
        u_star_law = u_star_law.u_star_law.dropna()
        z0_law = z0_law.z0_law.dropna()
        fit = np.polyfit(np.log(u_star_law), np.log(z0_law), 1)
        x = np.linspace(u_star_law.min(), u_star_law.max(), 1000000)
        ax1.scatter(x, x ** fit[0] * np.exp(fit[1]), color='brown', s=1, alpha=0.6, zorder=0)
        # ax1.plot(np.log10(Q_avg15min),fit[1]*np.log10(Q_avg15min)+fit[0], color='brown', linewidth=2)
        print(fit)
        # regression equations
        ax1.text(0.011, 0.967, 'z$_{{0}}$=(%.2e/g)u$_*^{%.2f}$' % ((np.exp(fit[1]) * 9.81), fit[0]),
                 transform=ax1.transAxes,
                 color='brown',
                 size=15,bbox=dict(facecolor='white', edgecolor='none'))
        model = LinearRegression(fit_intercept=False).fit(np.array(u_star_law ** (2)).reshape((-1, 1)),
                                                          z0_law)
        intercept = model.intercept_  # intercept
        slope = (model.coef_).item()  # slope
        ax1.scatter(x, x ** (2) * slope, color='grey', s=1, alpha=0.6, zorder=0)
        # ax1.plot(np.log10(Q_avg15min),fit[1]*np.log10(Q_avg15min)+fit[0], color='brown', linewidth=2)
        print(slope)
        print(intercept)
        # regression equations
        ax1.text(0.011, 0.907, 'z$_{{0}}$=(%.2e/g)u$_*^2$' % (slope * 9.81), transform=ax1.transAxes,
                 color='grey',
                 size=15,bbox=dict(facecolor='white', edgecolor='none'))
        ax1.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
        ax1.set_ylabel('z$_{0}$ (m)', fontsize=17)
        ax1.minorticks_on()

        sc = ax2.scatter(u_star_law2.loc[(sdir_avg15min.sdir02 >= 225) & (sdir_avg15min.sdir02 <= 270)].u_star_law,
                         z0_law2.loc[(sdir_avg15min.sdir02 >= 225) & (sdir_avg15min.sdir02 <= 270)].z0_law, s=20,
                         color='#00EEEE', edgecolors='none')
        ax2.set_yscale('log')
        # ax1.set_xscale('log')
        ax2.set_xlim(0.1, 0.6)
        ax2.set_ylim(10 ** -7, 10 ** -2)
        ax2.yaxis.grid(which='minor', color='gray', linestyle='dashed')
        ax2.xaxis.grid(which='minor', color='gray', linestyle='dashed')
        ax2.yaxis.grid(which='major', color='black', linestyle='dashed')
        ax2.xaxis.grid(which='major', color='black', linestyle='dashed')
        # ax2.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=15)
        ax2.set_ylabel('z$_{0}$ (m)', fontsize=17)
        ax2.minorticks_on()
        ax2.set_axisbelow(True)
        # We delete nan values because if not we can't apply linear regression
        # We remove the diffusive_flux values in which total net diffusive flux in mass is negative
        u_star_law3 = u_star_law2.loc[(sdir_avg15min.sdir02 >= 225) & (sdir_avg15min.sdir02 <= 270)]
        z0_law3 = z0_law2.loc[(sdir_avg15min.sdir02 >= 225) & (sdir_avg15min.sdir02 <= 270)]
        u_star_law3.iloc[z0_law3.z0_law.isna().nonzero()[0], :] = np.nan
        z0_law3.iloc[u_star_law3.u_star_law.isna().nonzero()[0], :] = np.nan
        u_star_law3 = u_star_law3.u_star_law.dropna()
        z0_law3 = z0_law3.z0_law.dropna()
        fit = np.polyfit(np.log(u_star_law3), np.log(z0_law3), 1)
        x = np.linspace(u_star_law3.min(), u_star_law3.max(), 1000000)
        ax2.scatter(x, x ** fit[0] * np.exp(fit[1]), color='brown', s=1, alpha=0.6, zorder=0)
        # ax1.plot(np.log10(Q_avg15min),fit[1]*np.log10(Q_avg15min)+fit[0], color='brown', linewidth=2)
        print(fit)
        # regression equations
        ax2.text(1.20, 0.967, 'z$_{{0}}$=(%.2e/g)u$_*^{%.2f}$' % ((np.exp(fit[1]) * 9.81), fit[0]),
                 transform=ax1.transAxes,
                 color='brown',
                 size=15,bbox=dict(facecolor='white', edgecolor='none'))
        model = LinearRegression(fit_intercept=False).fit(np.array(u_star_law3 ** (2)).reshape((-1, 1)),
                                                          z0_law3)
        intercept = model.intercept_  # intercept
        slope = (model.coef_).item()  # slope
        ax2.scatter(x, x ** (2) * slope, color='grey', s=1, alpha=0.6, zorder=0)
        # ax1.plot(np.log10(Q_avg15min),fit[1]*np.log10(Q_avg15min)+fit[0], color='brown', linewidth=2)
        print(slope)
        print(intercept)
        # regression equations
        ax2.text(1.20, 0.907, 'z$_{{0}}$=(%.2e/g)u$_*^2$' % (slope * 9.81), transform=ax1.transAxes,
                 color='grey',
                 size=15,bbox=dict(facecolor='white', edgecolor='none'))

        sc = ax3.scatter(u_star_law2.loc[(sdir_avg15min.sdir02 >= 45) & (sdir_avg15min.sdir02 <= 90)].u_star_law,
                         z0_law2.loc[(sdir_avg15min.sdir02 >= 45) & (sdir_avg15min.sdir02 <= 90)].z0_law, s=20,
                         color='#EE6A50',
                         edgecolors='none')
        ax3.set_yscale('log')
        # ax1.set_xscale('log')
        ax3.set_xlim(0.1, 0.6)
        ax3.set_ylim(10 ** -7, 10 ** -2)
        ax3.yaxis.grid(which='minor', color='gray', linestyle='dashed')
        ax3.xaxis.grid(which='minor', color='gray', linestyle='dashed')
        ax3.yaxis.grid(which='major', color='black', linestyle='dashed')
        ax3.xaxis.grid(which='major', color='black', linestyle='dashed')
        ax3.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
        ax3.set_ylabel('z$_{0}$ (m)', fontsize=17)
        ax3.minorticks_on()
        ax3.set_axisbelow(True)
        # We delete nan values because if not we can't apply linear regression
        # We remove the diffusive_flux values in which total net diffusive flux in mass is negative
        u_star_law4 = u_star_law2.loc[(sdir_avg15min.sdir02 >= 45) & (sdir_avg15min.sdir02 <= 90)]
        z0_law4 = z0_law2.loc[(sdir_avg15min.sdir02 >= 45) & (sdir_avg15min.sdir02 <= 90)]
        u_star_law4.iloc[z0_law4.z0_law.isna().nonzero()[0], :] = np.nan
        z0_law4.iloc[u_star_law4.u_star_law.isna().nonzero()[0], :] = np.nan
        u_star_law4 = u_star_law4.u_star_law.dropna()
        z0_law4 = z0_law4.z0_law.dropna()
        fit = np.polyfit(np.log(u_star_law4), np.log(z0_law4), 1)
        x = np.linspace(u_star_law4.min(), u_star_law4.max(), 1000000)
        ax3.scatter(x, x ** fit[0] * np.exp(fit[1]), color='brown', s=1, alpha=0.6, zorder=0)
        # ax1.plot(np.log10(Q_avg15min),fit[1]*np.log10(Q_avg15min)+fit[0], color='brown', linewidth=2)
        print(fit)
        # regression equations
        ax3.text(1.20, 0.45, 'z$_{{0}}$=(%.2e/g)u$_*^{%.2f}$' % ((np.exp(fit[1]) * 9.81), fit[0]),
                 transform=ax1.transAxes,
                 color='brown',
                 size=15,bbox=dict(facecolor='white', edgecolor='none'))
        model = LinearRegression(fit_intercept=False).fit(np.array(u_star_law4 ** (2)).reshape((-1, 1)),
                                                          z0_law4)
        intercept = model.intercept_  # intercept
        slope = (model.coef_).item()  # slope
        ax3.scatter(x, x ** (2) * slope, color='grey', s=1, alpha=0.6, zorder=0)
        # ax1.plot(np.log10(Q_avg15min),fit[1]*np.log10(Q_avg15min)+fit[0], color='brown', linewidth=2)
        print(slope)
        print(intercept)
        # regression equations
        ax3.text(1.20, 0.39, 'z$_{{0}}$=(%.2e/g)u$_*^2$' % (slope * 9.81), transform=ax1.transAxes,
                 color='grey',
                 size=15,bbox=dict(facecolor='white', edgecolor='none'))

        fig.text(0.03, 0.962, 'a)', fontsize=18, fontweight='bold')
        fig.text(0.5, 0.962, 'b)', fontsize=18, fontweight='bold')
        fig.text(0.5, 0.48, 'c)', fontsize=18, fontweight='bold')
        fig.tight_layout()
        fig.set_size_inches(15, 8)
        name = '/u_star_vs_z0_sdir.png'
        fig.savefig(path_folder + name, bbox_inches='tight', dpi=300)

    def plot_fig11(u_star_la, z0_la, Q_avg15min, sdir_avg15min):
        z0_law = copy.deepcopy(z0_la)
        u_star_law = copy.deepcopy(u_star_la)
        z0_law.z0_law.iloc[Q_avg15min.Q_santri4_bf.isna().to_numpy().nonzero()[0]] = np.nan
        u_star_law.u_star_law.iloc[Q_avg15min.Q_santri4_bf.isna().to_numpy().nonzero()[0]] = np.nan

        #We filter values of u*<0.1
        z0_law.z0_law[u_star_law.u_star_law<0.15] = np.nan
        u_star_law.u_star_law[u_star_law.u_star_law < 0.15] = np.nan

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
        sc = ax1.scatter(u_star_law.u_star_law, z0_law.z0_law, c=sdir_avg15min.sdir02, cmap=cmap, norm=norm, s=24,
                         edgecolors='none')
        sc = ax1.scatter(u_star_law_haboob4.u_star_law, z0_law_haboob4.z0_law, c=sdir_avg15min_haboob4.sdir02, cmap=cmap, norm=norm,marker='s', s=27,
                         edgecolors='black',label='Haboob 04/09')
        sc = ax1.scatter(u_star_law_haboob6.u_star_law, z0_law_haboob6.z0_law, c=sdir_avg15min_haboob6.sdir02, cmap=cmap, norm=norm,marker="^", s=39,
                         edgecolors='black',label='Haboob 06/09')
        ax1.set_yscale('log')
        # ax1.set_xscale('log')
        ax1.set_xlim(0.1, 0.6)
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
        cbaxes = fig.add_axes([0.16, 1, 0.58, 0.01])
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
        #model = LinearRegression(fit_intercept=False).fit(np.array(u_star_law ** (2)).reshape((-1, 1)),
        #                                                  z0_law)
        #intercept = model.intercept_  # intercept
        #slope = (model.coef_).item()  # slope
        x = np.linspace(u_star_law.min(), u_star_law.max(), 1000000)
        ax1.scatter(x, x ** (2) * slope, color='grey', s=1, alpha=0.6, zorder=0)
        # ax1.plot(np.log10(Q_avg15min),fit[1]*np.log10(Q_avg15min)+fit[0], color='brown', linewidth=2)
        print(slope)
        #print(intercept)
        # regression equations
        ax1.text(0.3, 0.13, 'z$_{{0}}$=(%.2e/g)u$_*^2$ for u$_*$>0.15 ms⁻¹ ' % (slope * 9.81), transform=ax1.transAxes,
                 color='grey',
                 size=16,bbox=dict(facecolor='white', edgecolor='none'))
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
        ax1.scatter(x, x ** (2) * slope, color='#00EEEE', s=1, alpha=0.6, zorder=0)
        # ax1.plot(np.log10(Q_avg15min),fit[1]*np.log10(Q_avg15min)+fit[0], color='brown', linewidth=2)
        print(slope)
        #print(intercept)
        # regression equations
        ax1.text(0.3, 0.08, 'z$_{{0}}$=(%.2e/g)u$_*^2$ for wind dir. (225-270)°' % (slope * 9.81), transform=ax1.transAxes,
                 color='#00EEEE',
                 size=16,bbox=dict(facecolor='white', edgecolor='none'))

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
        #fit = np.polyfit(np.log(u_star_law4), np.log(z0_law4), 1)
        x = np.linspace(u_star_law4.min(), u_star_law4.max(), 1000000)
        ax1.scatter(x, x ** (2) * slope, color='#EE6A50', s=1, alpha=0.6, zorder=0)
        ax1.text(0.3, 0.03, 'z$_{{0}}$=(%.2e/g)u$_*^2$ for wind dir. (45-90)°' % (slope * 9.81), transform=ax1.transAxes,
                 color='#EE6A50',
                 size=16,bbox=dict(facecolor='white', edgecolor='none'))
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
        fig.tight_layout()
        fig.set_size_inches(12,10)
        name = '/u_star_vs_z0_sdir_usingQ_highlihth_haboobs_filtering_u_star_below015.png'
        fig.savefig(path_folder + name, bbox_inches='tight', dpi=300)

    if fig11 is True:
        plot_fig11(u_star_law, z0_law, Q_avg15min, sdir_avg15min)

    def plot_fig12(F_diffusive_mas, Q_avg15mi, u_star_la, sdir_avg15min, zeta_la):
        F_diffusive_mass = copy.deepcopy(F_diffusive_mas)
        Q_avg15min = copy.deepcopy(Q_avg15mi)
        u_star_law = copy.deepcopy(u_star_la)
        zeta_law = copy.deepcopy(zeta_la)
        F_diffusive_mass[F_diffusive_mass.Cn_mass < 0] = np.nan
        u_star_law.u_star_law[F_diffusive_mass.Cn_mass.isna().nonzero()[0]] = np.nan
        u_star_law.u_star_law[Q_avg15min.Q_santri4_bf.isna().nonzero()[0]] = np.nan
        zeta_law.zeta_law[F_diffusive_mass.Cn_mass.isna().nonzero()[0]] = np.nan
        zeta_law.zeta_law[Q_avg15min.Q_santri4_bf.isna().nonzero()[0]] = np.nan
        sdir_avg15min.sdir02[F_diffusive_mass.Cn_mass.isna().nonzero()[0]] = np.nan
        sdir_avg15min.sdir02[Q_avg15min.Q_santri4_bf.isna().nonzero()[0]] = np.nan
        plt.rc('ytick', labelsize=15)
        plt.rc('xtick', labelsize=15)

        fig, (ax2, ax3, ax1) = plt.subplots(nrows=1, ncols=3, figsize=(22, 10),
                                            gridspec_kw={'wspace': 0.22, 'hspace': 0.21},
                                            sharey=True)

        a = np.linspace(0, 360, 9)
        colors_new_cmap = ["maroon", "red", "orange", "yellow",
                           "chartreuse", "deepskyblue",
                           "blueviolet", "fuchsia"]
        b = []
        for i in colors_new_cmap:
            b.append(mpl.colors.to_hex(i))

        cmap = mpl.colors.LinearSegmentedColormap.from_list(
            'Custom cmap', b, len(a) - 1)

        norm = mpl.colors.BoundaryNorm(a, len(a) - 1)

        sc = ax2.scatter(Q_avg15min.Q_santri4_bf, F_diffusive_mass.Cn_mass, c=sdir_avg15min.sdir02, cmap=cmap,
                         norm=norm,
                         s=15)
        ax2.set_yscale('log')
        ax2.set_xscale('log')
        ax2.set_xlim(10 ** -7, 10 ** 0)
        ax2.set_ylim(10 ** -2, 10 ** 4)
        ax2.set_axisbelow(True)
        ax2.grid(b=True, which='major', color='k', linestyle='-')
        ax2.grid(b=True, which='minor', color='grey', linestyle='--')
        ax2.minorticks_on()
        ax2.set_xlabel('Q (kgm⁻¹s⁻¹)', fontsize=17)
        ax2.set_ylabel('Diffusive flux (μgm⁻²s⁻¹)', fontsize=17)
        ax2.minorticks_on()
        # Adding the colorbar
        cbaxes = fig.add_axes([0.3525, 0.11, 0.01, 0.77])
        axcb = fig.colorbar(sc, cax=cbaxes, ticks=a)
        axcb.ax.tick_params(labelsize=15)
        axcb.solids.set(alpha=1)
        # axcb.mappable.set_clim(-6,2)
        axcb.set_label('Wind direction 2m (º)', fontsize=15, labelpad=-49)

        a = np.array(
            [[-6, -1, -0.5, -0.25, -0.08, -0.04, -0.03, -0.02, -0.01, 0, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.25, 0.5,
              1,
              2]])
        # this is to change a color of a predefine colormap pallete
        cmap = plt.cm.tab20b
        # extracting all colors
        cmaplist = [cmap(i) for i in range(len(a[0]) - 1)]
        cmaplist[-1] = 'thistle'
        cmap = mpl.colors.LinearSegmentedColormap.from_list('Custom cmap', cmaplist, len(a[0]) - 1)

        norm = mpl.colors.BoundaryNorm(a[0], len(a[0]) - 1)

        sc = ax3.scatter(Q_avg15min.Q_santri4_bf, F_diffusive_mass.Cn_mass, c=zeta_law.zeta_law, cmap=cmap, norm=norm,
                         s=15)
        ax3.set_yscale('log')
        ax3.set_xscale('log')
        ax3.set_xlim(10 ** -7, 10 ** 0)
        ax3.set_ylim(10 ** -2, 10 ** 4)
        ax3.set_axisbelow(True)
        ax3.grid(b=True, which='major', color='k', linestyle='-')
        ax3.grid(b=True, which='minor', color='grey', linestyle='--')
        ax3.minorticks_on()
        ax3.set_xlabel('Q (kgm⁻¹s⁻¹)', fontsize=17)
        # ax3.set_ylabel('Diffusive flux (μgm⁻²s⁻¹)', fontsize=15)
        ax3.minorticks_on()
        # Adding the colorbar
        cbaxes = fig.add_axes([0.627, 0.11, 0.01, 0.77])
        axcb = fig.colorbar(sc, cax=cbaxes, ticks=a)
        axcb.ax.tick_params(labelsize=15)
        axcb.solids.set(alpha=1)
        # axcb.mappable.set_clim(-6,2)
        axcb.set_label('z/L', fontsize=15, labelpad=-68)

        a = np.array(
            [[0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.6]])
        colors_new_cmap = ['purple', 'blue', 'cyan', 'green', 'yellow', 'orange', 'red', 'brown', 'grey']
        b = []
        for i in colors_new_cmap:
            b.append(mpl.colors.to_hex(i))

        cmap = mpl.colors.LinearSegmentedColormap.from_list(
            'Custom cmap', b, len(a[0]) - 1)

        norm = mpl.colors.BoundaryNorm(a[0], len(a[0]) - 1)

        sc = ax1.scatter(Q_avg15min.Q_santri4_bf, F_diffusive_mass.Cn_mass, c=u_star_law.u_star_law, cmap=cmap,
                         norm=norm,
                         s=15)
        # We delete nan values because if not we can't apply linear regression
        # We remove the diffusive_flux values in which total net diffusive flux in mass is negative
        F_diffusive_mass.iloc[Q_avg15min.Q_santri4_bf.isna().nonzero()[0], :] = np.nan
        Q_avg15min.iloc[F_diffusive_mass.Cn_mass.isna().nonzero()[0], :] = np.nan
        F_diffusive_mass = F_diffusive_mass.Cn_mass.dropna()
        Q_avg15min = Q_avg15min.Q_santri4_bf.dropna()
        u_star_law = u_star_law.u_star_law.dropna()

        model = LinearRegression(fit_intercept=False).fit(np.array(Q_avg15min).reshape((-1, 1)),
                                                          F_diffusive_mass)
        intercept = model.intercept_  # intercept
        slope = (model.coef_).item()  # slope
        corr, _ = pearsonr(Q_avg15min, F_diffusive_mass)
        print(corr)
        # plot regression line
        # plt.plot(Q_avg15min, slope * Q_avg15min + intercept, color='brown', linewidth=2)
        x = np.linspace(Q_avg15min.min(), Q_avg15min.max(), 1000000)
        ax1.scatter(x, slope * x + intercept, color='grey', s=1, alpha=0.6, zorder=0)
        ax1.text(0.011, 0.92, 'F$_{{d}}$=(%.2e)*Q' % (slope), transform=ax1.transAxes,
                 color='grey',
                 size=15)

        model = LinearRegression().fit(np.array(np.log(u_star_law)).reshape((-1, 1)),
                                       (np.log(F_diffusive_mass) - np.log(Q_avg15min)))
        intercept = model.intercept_  # intercept
        slope = (model.coef_).item()  # slope
        corr, _ = pearsonr(Q_avg15min, F_diffusive_mass)
        print(corr)
        # plot regression line
        # plt.plot(Q_avg15min, slope * Q_avg15min + intercept, color='brown', linewidth=2)
        x = np.linspace(Q_avg15min.min(), Q_avg15min.max(), 1000000)
        # ax1.scatter(x, np.exp(intercept)* x/(u_star_law), color='red', s=1,alpha=0.6,zorder=0)
        ax1.text(0.011, 0.87, 'F$_{{d}}$=(%.2e)*u$_*^{%.2f}$*Q' % (np.exp(intercept), slope), transform=ax1.transAxes,
                 color='red',
                 size=15)
        print(np.exp(intercept), slope)

        fit = np.polyfit(np.log(Q_avg15min), np.log(F_diffusive_mass), 1)
        ax1.scatter(x, x ** fit[0] * np.exp(fit[1]), color='brown', s=1, alpha=0.6, zorder=0)
        # ax1.plot(np.log10(Q_avg15min),fit[1]*np.log10(Q_avg15min)+fit[0], color='brown', linewidth=2)
        print(fit)
        # regression equations
        ax1.text(0.011, 0.97, 'F$_{{d}}$=(%.2e)*Q$^{%.2f}$' % (np.exp(fit[1]), fit[0]), transform=ax1.transAxes,
                 color='brown',
                 size=15)
        # ax1.plot(np.log10(Q_avg15min),fit[1]*np.log10(Q_avg15min)+fit[0], color='brown', linewidth=2)

        # regression equations
        # plt.text(F_diffusive_mass.min(),F_diffusive_mass.max(),
        #         'y={:.2f}*x+{:.2f}  R={:.2f}'.format(slope, intercept, corr), color='brown', fontweight='bold',
        #         size=25)

        ax1.set_yscale('log')
        ax1.set_xscale('log')
        ax1.set_xlim(10 ** -7, 10 ** 0)
        ax1.set_ylim(10 ** -2, 10 ** 4)
        ax1.set_axisbelow(True)
        ax1.grid(b=True, which='major', color='k', linestyle='-')
        ax1.grid(b=True, which='minor', color='grey', linestyle='--')
        ax1.minorticks_on()
        ax1.set_xlabel('Q (kgm⁻¹s⁻¹)', fontsize=17)
        # ax1.set_ylabel('Diffusive flux (μgm⁻²s⁻¹)', fontsize=15)
        ax1.minorticks_on()
        # Adding the colorbar
        cbaxes = fig.add_axes([0.902, 0.11, 0.01, 0.77])
        axcb = fig.colorbar(sc, cax=cbaxes, ticks=a)
        axcb.ax.tick_params(labelsize=15)
        axcb.solids.set(alpha=1)
        # axcb.mappable.set_clim(-6,2)
        axcb.set_label('u$_{*}$ (ms⁻¹)', fontsize=15, labelpad=-54)
        fig.text(0.109, 0.915, 'a)', fontsize=18, fontweight='bold')
        fig.text(0.385, 0.915, 'b)', fontsize=18, fontweight='bold')
        fig.text(0.66, 0.915, 'c)', fontsize=18, fontweight='bold')
        fig.tight_layout()
        fig.set_size_inches(22, 10)
        name = '/FvsQ_u_star_sdir.png'
        fig.savefig(path_folder + name, bbox_inches='tight', dpi=300)

    if fig12 == True:
        plot_fig12(F_diffusive_mass, Q_avg15min, u_star_law, sdir_avg15min, zeta_law)

    def plot_fig13(F_diffusive_mas, u_star_la, zeta_law):
        F_diffusive_mass = copy.deepcopy(F_diffusive_mas)
        u_star_law = copy.deepcopy(u_star_la)
        F_diffusive_mass[F_diffusive_mass.Cn_mass < 0] = np.nan
        plt.rc('ytick', labelsize=15)
        plt.rc('xtick', labelsize=15)
        a = np.array(
            [[-6, -1, -0.5, -0.25, -0.08, -0.04, -0.03, -0.02, -0.01, 0, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.25, 0.5,
              1, 2]])
        # this is to change a color of a predefine colormap pallete
        cmap = plt.cm.tab20b
        # extracting all colors
        cmaplist = [cmap(i) for i in range(len(a[0]) - 1)]
        cmaplist[-1] = 'thistle'
        cmap = mpl.colors.LinearSegmentedColormap.from_list('Custom cmap', cmaplist, len(a[0]) - 1)
        norm = mpl.colors.BoundaryNorm(a[0], len(a[0]) - 1)
        fig, ax1 = plt.subplots()
        sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=zeta_law.zeta_law, cmap=cmap, norm=norm,
                         s=6,zorder=10)
        # We delete nan values because if not we can't apply linear regression
        # We remove the diffusive_flux values in which total net diffusive flux in mass is negative
        F_diffusive_mass.iloc[u_star_law.u_star_law.isna().nonzero()[0], :] = np.nan
        u_star_law.iloc[F_diffusive_mass.Cn_mass.isna().nonzero()[0], :] = np.nan
        F_diffusive_mass = F_diffusive_mass.Cn_mass.dropna()
        u_star_law = u_star_law.u_star_law.dropna()

        fit = np.polyfit(np.log(u_star_law), np.log(F_diffusive_mass), 1)
        x=np.linspace(u_star_law.min(), u_star_law.max(), 1000000)
        ax1.scatter(x, x ** fit[0] * np.exp(fit[1]), color='brown', s=1,alpha=0.6,zorder=0)
        # ax1.plot(np.log10(Q_avg15min),fit[1]*np.log10(Q_avg15min)+fit[0], color='brown', linewidth=2)
        print(fit)
        # regression equations
        ax1.text(0.011, 0.97, 'F$_{{diff}}$=(%.2e)u$_*^{%.2f}$' % (np.exp(fit[1]), fit[0]), transform=ax1.transAxes,
                 color='brown',
                 size=15)

        # We focus for u*>0.1
        u_star_law[u_star_law < 0.1] = np.nan
        F_diffusive_mass[u_star_law.isna().nonzero()[0]] = np.nan
        F_diffusive_mass = F_diffusive_mass.dropna()
        u_star_law = u_star_law.dropna()
        fit = np.polyfit(np.log(u_star_law), np.log(F_diffusive_mass), 1)
        x=np.linspace(u_star_law.min(), u_star_law.max(), 1000000)
        ax1.scatter(x, x ** fit[0] * np.exp(fit[1]), color='blue', s=1,alpha=0.6,zorder=0)
        print(fit)
        ax1.text(0.011, 0.92, 'F$_{{diff}}$=(%.2e)u$_*^{%.2f}$' % (np.exp(fit[1]), fit[0]), transform=ax1.transAxes,
                 color='blue',
                 size=15)

        # We focus for u*>0.2
        u_star_law[u_star_law < 0.2] = np.nan
        F_diffusive_mass[u_star_law.isna().nonzero()[0]] = np.nan
        F_diffusive_mass = F_diffusive_mass.dropna()
        u_star_law = u_star_law.dropna()
        fit = np.polyfit(np.log(u_star_law), np.log(F_diffusive_mass), 1)
        x=np.linspace(u_star_law.min(), u_star_law.max(), 1000000)
        ax1.scatter(x, x ** fit[0] * np.exp(fit[1]), color='orange', s=1,alpha=0.6,zorder=0)
        print(fit)
        ax1.text(0.011, 0.87, 'F$_{{diff}}$=(%.2e)u$_*^{%.2f}$' % (np.exp(fit[1]), fit[0]), transform=ax1.transAxes,
                 color='orange',
                 size=15)
        ax1.set_yscale('log')
        ax1.set_xscale('log')
        ax1.set_xlim(10 ** -2, 10 ** 0)
        ax1.set_ylim(10 ** -3, 10 ** 4)
        ax1.set_axisbelow(True)
        ax1.grid(b=True, which='major', color='k', linestyle='-')
        ax1.grid(b=True, which='minor', color='grey', linestyle='--')
        ax1.minorticks_on()
        ax1.set_xlabel('u* (ms⁻¹)', fontsize=15)
        ax1.set_ylabel('Diffusive flux (μgm⁻²s⁻¹)', fontsize=15)
        ax1.minorticks_on()
        # Adding the colorbar
        cbaxes = fig.add_axes([0.155, 0.98, 0.79, 0.01])
        axcb = fig.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        # axcb.mappable.set_clim(-6,2)
        axcb.set_label('z/L', fontsize=17, labelpad=-44)
        fig.tight_layout()
        fig.set_size_inches(12, 10)
        name = '/diff_u_star.png'
        fig.savefig(path_folder + name, bbox_inches='tight', dpi=300)

    if fig13 == True:
        plot_fig13(F_diffusive_mass, u_star_law, zeta_law)


    def plot_fig_egu(wspd_avg15min,sdir_avg15min,u_star_law,Q_avg15min,dataframe_15min_mass,diameters,type_mean_diam,lab_15min,x,yaxis_log,rel_conc,path_folder):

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
        plt.rc('ytick', labelsize=18)
        plt.rc('xtick', labelsize=18)
        # yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
        # rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes
        mean_log_diam=np.sqrt(diameters.diam_min*diameters.diam_max)
        last_col = dataframe_15min_mass.shape[1] - 1

        if type_mean_diam == 'log_mean':
            diameters.diam_mean = mean_log_diam

        gs_top = plt.GridSpec(5, 1, hspace=0.13)
        gs_base = plt.GridSpec(5, 1, hspace=0.28)
        fig = plt.figure()
        ax_top = fig.add_subplot(gs_top[0, :])  # Need to create the first one to share...
        other_axes_top = [fig.add_subplot(gs_top[i, :], sharex=ax_top) for i in range(1, 4)]
        top_axes = [ax_top] + other_axes_top

        ax_bo = fig.add_subplot(gs_base[4, :])  # Need to create the first one to share...
        bottom_axes = [ax_bo]


        # Hide shared x-tick labels
        for ax in top_axes:
            plt.setp(ax.get_xticklabels(), visible=False)


        ax5=top_axes[0]
        #Subplot wind speed
        ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd004'], label='0.4m', color=[0,0,0.5])
        ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd008'], label='0.8m', color=[0,0.83,1])
        ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd02'], label='2m', color=[0.67, 1,0.3])
        ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd05'], label='5m', color=[1,0.7,0])
        ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd10'], label='10m', color=[0.5,0,0])
        # colors: (252 / 255, 209 / 255, 197 / 255), (112 / 255, 160 / 255, 205 / 255), (178 / 255, 178 / 255, 178 / 255), (128 / 255, 205 / 255, 193 / 255),(153 / 255, 0 / 255, 2 / 255)
        #ax5.set_ylabel('Wind (m/s)', fontsize=18)
        ax5.set_ylim(bottom=0, top = 15)
        #ax2.margins(0)
        leg = ax5.legend(framealpha=0.5, frameon=True, fontsize=18, markerscale=7, loc='best', ncol=5)
        leg_lines = leg.get_lines()
        ax5.yaxis.set_minor_locator(AutoMinorLocator())
        ax5.grid(b=True, which='major', color='k', linestyle='-')
        ax5.grid(b=True, which='minor', color='grey', linestyle='--')
        ax5.set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index)-1])
        ax5.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax5.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax5.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        for index_lines in u_star_law[u_star_law.u_star_law>0.15].index:
            ax5.axvline(x=index_lines, color='grey',alpha=0.2)

        #ax6 = ax5.twinx()
        #mn, mx = ax5.get_ylim()
        #ax6.set_ylim(mn * 3600 / 1000, mx * 3600 / 1000)
        #ax6.set_yticks(np.linspace(mn, mx * 3600 / 1000, 7))
        #ax6.set_ylabel('Wind (km/h)', fontsize=16)


        # Subplot wind direction
        ax6 = top_axes[1]
        for index_lines in sdir_avg15min.sdir02[u_star_law.u_star_law > 0.15]:
            ax6.axhline(y=index_lines, color='grey', alpha=0.05)
        ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir004'], label='Wind dir. 0.4m', color=[0, 0, 0.5], s=0.5)
        ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir008'], label='Wind dir. 0.8m', color=[0, 0.83, 1],
                    s=0.5)
        ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir02'], label='Wind dir. 2m', color=[0.67, 1, 0.3], s=0.5)
        ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir05'], label='Wind dir. 5m', color=[1, 0.7, 0], s=0.5)
        ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir10'], label='Wind dir. 10m', color=[0.5, 0, 0], s=0.5)
        # ax6.set_ylabel('Wind Dir. (º)', fontsize=18)
        ax6.set_ylim(bottom=0, top=360)
        ax6.yaxis.set_minor_locator(AutoMinorLocator())
        # ax6.legend(bbox_to_anchor=(0.984, 0.236),handletextpad=0.04,framealpha=0.5, frameon=False, fontsize=12, markerscale=7, loc='best', ncol=1)
        ax6.grid(b=True, which='major', color='k', linestyle='-')
        ax6.grid(b=True, which='minor', color='grey', linestyle='--')
        ax6.set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index) - 1])
        ax6.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
        ax6.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
        ax6.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
        ax6.tick_params(axis='x', labelsize=18)


        #Subplot friction velocity
        ax7=top_axes[2]
        ax7.plot(u_star_law.index, u_star_law['u_star_law'], color="black")
        ax7.scatter(u_star_law.index, u_star_law['u_star_law'],s=2, color='black')
        #ax7.set_ylabel('u* (ms⁻¹)', fontsize=18)
        ax7.set_ylim(bottom=0, top = 0.65)
        ax7.yaxis.set_minor_locator(AutoMinorLocator())
        ax7.grid(b=True, which='major', color='k', linestyle='-')
        ax7.grid(b=True, which='minor', color='grey', linestyle='--')
        ax7.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index)-1])
        ax7.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax7.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax7.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        ax7.tick_params(axis='x', labelsize=18)
        for index_lines in u_star_law[u_star_law.u_star_law>0.15].index:
            ax7.axvline(x=index_lines, color='grey',alpha=0.2)


        #Subplot Q
        ax9=top_axes[3]
        #ax9.plot(Q_avg15min.index, Q_avg15min.Q_santri5_bb, label='Santri5_bb', color=[0,0,0.5])
        #ax9.plot(Q_avg15min.index, Q_avg15min.Q_santri5_bf, label='Santri5_bf', color=[0.67, 1,0.3])
        #ax9.plot(Q_avg15min.index, Q_avg15min.Q_santri4_bb, label='Santri4_bb', color=[1,0.7,0]) #color=[0.5,0,0]
        ax9.plot(Q_avg15min.index, Q_avg15min.Q_santri4_bf, label='Santri4_bf',color='black')
        ax9.scatter(Q_avg15min.index, Q_avg15min.Q_santri4_bf, s=2,color='black')
        #ax9.set_ylabel('Saltation flux (kgm⁻¹s⁻¹)', fontsize=18)
        #ax1.set_ylim(bottom=0, top = 360)
        ax9.grid(b=True, which='major', color='k', linestyle='-')
        ax9.grid(b=True, which='minor', color='grey', linestyle='--')
        ax9.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index)-1])
        ax9.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax9.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax9.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        ax9.tick_params(axis='x', labelsize=18)
        #ax9.set_yscale('log')
        #ax9.yaxis.set_minor_locator(AutoMinorLocator())
        ax9.tick_params(axis='y', which='minor')
        for index_lines in u_star_law[u_star_law.u_star_law>0.15].index:
            ax9.axvline(x=index_lines, color='grey',alpha=0.2)
        ax9.legend(framealpha=0.5, frameon=True, fontsize=18, markerscale=7, loc='best', ncol=4)

        # Subplot mass concent 15min
        ax3 = bottom_axes[0]
        ax3.plot(dataframe_15min_mass.index,
                 dataframe_15min_mass['Cn_mass'], label=lab_15min, color='black')
        ax3.scatter(dataframe_15min_mass.index,
                    dataframe_15min_mass['Cn_mass'], s=2, color='black')
        # plt.ylim(-20, 40) #the maximum is around 27m/s
        # ax3.set_ylabel(' Mass conc.(μgm⁻³)', fontsize=18)
        # ax3.set_yscale('log')
        # ax1.set_ylim(bottom=0, top = 1200)
        ax3.tick_params(axis='both', labelsize=18)
        plt.rc('ytick', labelsize=18)
        plt.rc('xtick', labelsize=18)
        ax3.grid(b=True, which='major', color='k', linestyle='-')
        # ax1.yaxis.set_minor_locator(AutoMinorLocator())
        ax3.grid(b=True, which='minor', color='grey', linestyle='--')
        ax4 = ax3.twinx()
        a = np.linspace(-50, 350, 9)
        colors_new_cmap = ["blue", "gold", "lime", "green", "darkorange", "red", "brown", "grey"]
        b = []
        for i in colors_new_cmap:
            b.append(mpl.colors.to_hex(i))

        cmap = mpl.colors.LinearSegmentedColormap.from_list(
            'Custom cmap', b, len(a) - 1)
        CS = ax4.contourf(dataframe_15min_mass.index, diameters.diam_mean,
                          np.transpose(dataframe_15min_mass.iloc[:, 0:last_col]),
                          cmap=cmap, ticks=a, alpha=0.5)
        if yaxis_log == True:
            ax4.set_yscale('log')
        p2 = ax4.get_position().get_points().flatten()
        ax_cbar1 = fig.add_axes([p2[0], 0.237, p2[2] - p2[0], 0.01])
        cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
        ax_cbar1.xaxis.set_ticks_position("top")
        ax_cbar1.tick_params(direction='out', length=1, pad=-1, labelsize=12)
        if rel_conc == True:
            cbar.set_label('% per bin between 0.2-19.1µm (μgm⁻²s⁻¹)', fontsize=13, labelpad=-8, y=0.8)
        else:
            cbar.set_label(' Per bin between 0.2-19.1µm (μgm⁻²s⁻¹)', fontsize=13, labelpad=-8, y=0.8)
        ax4.set_ylabel('$d_P (µm)$', fontsize=18)
        leg1 = ax3.legend(frameon=False, fontsize=18, markerscale=2, loc='best')
        leg1.set_zorder(20)
        ax3.set_xlim(dataframe_15min_mass.index[0], dataframe_15min_mass.index[len(dataframe_15min_mass.index) - 1])
        ax3.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
        ax3.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
        ax3.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

        for index, label in enumerate(ax3.xaxis.get_ticklabels()):
            if index %2 != 0:
                label.set_visible(False)
        ax3.tick_params(axis='x', labelsize=18)

        fig.text(0.06,0.78,' Wind \n(ms⁻¹)', fontsize=18, rotation=90)
        fig.text(0.04,0.88,'a)', fontsize=18,fontweight='bold')
        fig.text(0.06,0.6,'Wind Dir. \n    (º)', fontsize=18,rotation=90)
        fig.text(0.04,0.72,'b)', fontsize=18,fontweight='bold')
        fig.text(0.06,0.45,'   u* \n(ms⁻¹)', fontsize=18, rotation=90)
        fig.text(0.04,0.56,'c)', fontsize=18,fontweight='bold')
        fig.text(0.06,0.25,'        Q \n (kgm⁻¹s⁻¹)', fontsize=18,rotation=90)
        fig.text(0.04,0.40,'d)', fontsize=18,fontweight='bold')
        fig.text(0.06,0.09,'        F \n (μgm⁻²s⁻¹)', fontsize=18,rotation=90)
        fig.text(0.04,0.23,'e)', fontsize=18,fontweight='bold')

        fig.tight_layout()
        fig.set_size_inches(18,9)
        name ='/wind_u_star_Q_F.png'
        fig.savefig(path_folder+name,bbox_inches='tight',dpi=300)

    plot_fig_egu(wspd_avg15min, sdir_avg15min, u_star_law, Q_avg15min, F_diffusive_mass, diameters, 'log_mean', '15min_avg', 2, False, False, path_folder)


    def plot_fig_egu_final(sdir_avg15min,u_star_law,Q_avg15min,dataframe_15min_mass,diameters,type_mean_diam,lab_15min,x,yaxis_log,rel_conc,path_folder):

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
        plt.rc('ytick', labelsize=18)
        plt.rc('xtick', labelsize=18)
        # yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
        # rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes
        mean_log_diam=np.sqrt(diameters.diam_min*diameters.diam_max)
        last_col = dataframe_15min_mass.shape[1] - 1

        if type_mean_diam == 'log_mean':
            diameters.diam_mean = mean_log_diam

        gs_top = plt.GridSpec(4, 1, hspace=0.2)
        gs_base = plt.GridSpec(4, 1, hspace=0.4)
        fig = plt.figure()
        ax_top = fig.add_subplot(gs_top[0, :])  # Need to create the first one to share...
        other_axes_top = [fig.add_subplot(gs_top[i, :], sharex=ax_top) for i in range(1, 3)]
        top_axes = [ax_top] + other_axes_top

        ax_bo = fig.add_subplot(gs_base[3, :])  # Need to create the first one to share...
        bottom_axes = [ax_bo]


        # Hide shared x-tick labels
        for ax in top_axes:
            plt.setp(ax.get_xticklabels(), visible=False)


        #ax6 = ax5.twinx()
        #mn, mx = ax5.get_ylim()
        #ax6.set_ylim(mn * 3600 / 1000, mx * 3600 / 1000)
        #ax6.set_yticks(np.linspace(mn, mx * 3600 / 1000, 7))
        #ax6.set_ylabel('Wind (km/h)', fontsize=16)


        # Subplot wind direction
        ax6 = top_axes[0]
        for index_lines in sdir_avg15min.sdir02[u_star_law.u_star_law > 0.15]:
            ax6.axhline(y=index_lines, color='grey', alpha=0.05)
        ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir004'], label='Wind dir. 0.4m', color=[0, 0, 0.5], s=0.5)
        ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir008'], label='Wind dir. 0.8m', color=[0, 0.83, 1],
                    s=0.5)
        ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir02'], label='Wind dir. 2m', color=[0.67, 1, 0.3], s=0.5)
        ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir05'], label='Wind dir. 5m', color=[1, 0.7, 0], s=0.5)
        ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir10'], label='Wind dir. 10m', color=[0.5, 0, 0], s=0.5)
        # ax6.set_ylabel('Wind Dir. (º)', fontsize=18)
        ax6.set_ylim(bottom=0, top=360)
        ax6.yaxis.set_minor_locator(AutoMinorLocator())
        # ax6.legend(bbox_to_anchor=(0.984, 0.236),handletextpad=0.04,framealpha=0.5, frameon=False, fontsize=12, markerscale=7, loc='best', ncol=1)
        ax6.grid(b=True, which='major', color='k', linestyle='-')
        ax6.grid(b=True, which='minor', color='grey', linestyle='--')
        ax6.set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index) - 1])
        ax6.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
        ax6.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
        ax6.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
        ax6.tick_params(axis='x', labelsize=18)


        #Subplot friction velocity
        ax7=top_axes[1]
        ax7.plot(u_star_law.index, u_star_law['u_star_law'], color="black")
        ax7.scatter(u_star_law.index, u_star_law['u_star_law'],s=2, color='black')
        #ax7.set_ylabel('u* (ms⁻¹)', fontsize=18)
        ax7.set_ylim(bottom=0, top = 0.65)
        ax7.yaxis.set_minor_locator(AutoMinorLocator())
        ax7.grid(b=True, which='major', color='k', linestyle='-')
        ax7.grid(b=True, which='minor', color='grey', linestyle='--')
        ax7.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index)-1])
        ax7.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax7.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax7.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        ax7.tick_params(axis='x', labelsize=18)
        for index_lines in u_star_law[u_star_law.u_star_law>0.15].index:
            ax7.axvline(x=index_lines, color='grey',alpha=0.2)


        #Subplot Q
        ax9=top_axes[2]
        #ax9.plot(Q_avg15min.index, Q_avg15min.Q_santri5_bb, label='Santri5_bb', color=[0,0,0.5])
        #ax9.plot(Q_avg15min.index, Q_avg15min.Q_santri5_bf, label='Santri5_bf', color=[0.67, 1,0.3])
        #ax9.plot(Q_avg15min.index, Q_avg15min.Q_santri4_bb, label='Santri4_bb', color=[1,0.7,0]) #color=[0.5,0,0]
        ax9.plot(Q_avg15min.index, Q_avg15min.Q_santri4_bf, label='Santri4_bf',color='black')
        ax9.scatter(Q_avg15min.index, Q_avg15min.Q_santri4_bf, s=2,color='black')
        #ax9.set_ylabel('Saltation flux (kgm⁻¹s⁻¹)', fontsize=18)
        #ax1.set_ylim(bottom=0, top = 360)
        ax9.grid(b=True, which='major', color='k', linestyle='-')
        ax9.grid(b=True, which='minor', color='grey', linestyle='--')
        ax9.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index)-1])
        ax9.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax9.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax9.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        ax9.tick_params(axis='x', labelsize=18)
        #ax9.set_yscale('log')
        #ax9.yaxis.set_minor_locator(AutoMinorLocator())
        ax9.tick_params(axis='y', which='minor')
        for index_lines in u_star_law[u_star_law.u_star_law>0.15].index:
            ax9.axvline(x=index_lines, color='grey',alpha=0.2)
        ax9.legend(framealpha=0.5, frameon=True, fontsize=18, markerscale=7, loc='best', ncol=4)

        # Subplot mass concent 15min
        ax3 = bottom_axes[0]
        ax3.plot(dataframe_15min_mass.index,
                 dataframe_15min_mass['Cn_mass'], label=lab_15min, color='black')
        ax3.scatter(dataframe_15min_mass.index,
                    dataframe_15min_mass['Cn_mass'], s=2, color='black')
        # plt.ylim(-20, 40) #the maximum is around 27m/s
        # ax3.set_ylabel(' Mass conc.(μgm⁻³)', fontsize=18)
        # ax3.set_yscale('log')
        # ax1.set_ylim(bottom=0, top = 1200)
        ax3.tick_params(axis='both', labelsize=18)
        plt.rc('ytick', labelsize=18)
        plt.rc('xtick', labelsize=18)
        ax3.grid(b=True, which='major', color='k', linestyle='-')
        # ax1.yaxis.set_minor_locator(AutoMinorLocator())
        ax3.grid(b=True, which='minor', color='grey', linestyle='--')
        ax4 = ax3.twinx()
        a = np.linspace(-50, 350, 9)
        colors_new_cmap = ["blue", "gold", "lime", "green", "darkorange", "red", "brown", "grey"]
        b = []
        for i in colors_new_cmap:
            b.append(mpl.colors.to_hex(i))

        cmap = mpl.colors.LinearSegmentedColormap.from_list(
            'Custom cmap', b, len(a) - 1)
        CS = ax4.contourf(dataframe_15min_mass.index, diameters.diam_mean,
                          np.transpose(dataframe_15min_mass.iloc[:, 0:last_col]),
                          cmap=cmap, ticks=a, alpha=0.5)
        if yaxis_log == True:
            ax4.set_yscale('log')
        p2 = ax4.get_position().get_points().flatten()
        ax_cbar1 = fig.add_axes([p2[0], 0.28, p2[2] - p2[0], 0.017])
        cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
        ax_cbar1.xaxis.set_ticks_position("top")
        ax_cbar1.tick_params(direction='out', length=1, pad=-1, labelsize=12)
        if rel_conc == True:
            cbar.set_label('% per bin between 0.2-19.1µm (μgm⁻²s⁻¹)', fontsize=13, labelpad=-10, y=0.8)
        else:
            cbar.set_label(' Per bin between 0.2-19.1µm (μgm⁻²s⁻¹)', fontsize=13, labelpad=-10, y=0.8)
        ax4.set_ylabel('$d_P (µm)$', fontsize=18)
        leg1 = ax3.legend(frameon=False, fontsize=18, markerscale=2, loc='best')
        leg1.set_zorder(20)
        ax3.set_xlim(dataframe_15min_mass.index[0], dataframe_15min_mass.index[len(dataframe_15min_mass.index) - 1])
        ax3.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
        ax3.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
        ax3.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

        for index, label in enumerate(ax3.xaxis.get_ticklabels()):
            if index %2 != 0:
                label.set_visible(False)
        ax3.tick_params(axis='x', labelsize=18)

        #fig.text(0.06,0.78,' Wind \n(ms⁻¹)', fontsize=18, rotation=90)
        #fig.text(0.04,0.88,'a)', fontsize=18,fontweight='bold')
        fig.text(0.05,0.74,'Wind Dir. \n    (º)', fontsize=18,rotation=90)
        fig.text(0.03,0.87,'a)', fontsize=18,fontweight='bold')
        fig.text(0.05,0.56,'   u* \n(ms⁻¹)', fontsize=18, rotation=90)
        fig.text(0.03,0.67,'b)', fontsize=18,fontweight='bold')
        fig.text(0.05,0.31,'        Q \n (kgm⁻¹s⁻¹)', fontsize=18,rotation=90)
        fig.text(0.03,0.47,'c)', fontsize=18,fontweight='bold')
        fig.text(0.05,0.09,'        F \n (μgm⁻²s⁻¹)', fontsize=18,rotation=90)
        fig.text(0.03,0.25,'d)', fontsize=18,fontweight='bold')

        fig.tight_layout()
        fig.set_size_inches(18,9)
        name ='/wind_dir_u_star_Q_F.png'
        fig.savefig(path_folder+name,bbox_inches='tight',dpi=300)

    plot_fig_egu_final(sdir_avg15min, u_star_law, Q_avg15min, F_diffusive_mass, diameters, 'log_mean', '15min_avg', 2, False, False, path_folder)



    def plot_fig02_28072022(u_star_law,t_avg15min,t005_avg15min,rh005_avg15min,wspd_avg15min,sdir_avg15min,dataframe_15min, dataframe_15min_mass,diameters,type_mean_diam,lab_15min,x,yaxis_log,rel_conc, path_folder):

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
        plt.rc('ytick', labelsize=18)
        plt.rc('xtick', labelsize=18)
        # yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
        # rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes
        mean_log_diam=np.sqrt(diameters.diam_min*diameters.diam_max)
        if type_mean_diam == 'log_mean':
            diameters.diam_mean = mean_log_diam

        last_col = dataframe_15min.shape[1] - 1

        gs_top = plt.GridSpec(6, 1, hspace=0.07)
        gs_base = plt.GridSpec(6, 1, hspace=0.26)
        fig = plt.figure()
        ax_top = fig.add_subplot(gs_top[0, :])  # Need to create the first one to share...
        other_axes_top = [fig.add_subplot(gs_top[i, :], sharex=ax_top) for i in range(1, 4)]
        top_axes = [ax_top] + other_axes_top

        ax_bo = fig.add_subplot(gs_base[4, :])  # Need to create the first one to share...
        other_axes_bo = [fig.add_subplot(gs_base[i, :], sharex=ax_bo) for i in range(5, 6)]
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
        ax7.set_ylim(bottom=15, top=45)
        #ax2.margins(0)
        leg = ax7.legend(framealpha=0.8, frameon=True, fontsize=18, markerscale=10, loc='best', ncol=4)
        leg_lines = leg.get_lines()
        # change the line width for the legend
        for line in leg.get_lines():
            line.set_linewidth(4.0)
        ax7.yaxis.set_minor_locator(AutoMinorLocator())
        ax7.grid(b=True, which='major', color='k', linestyle='-')
        ax7.grid(b=True, which='minor', color='grey', linestyle='--')
        ax7.set_xlim(t_avg15min.index[0], t_avg15min.index[len(t_avg15min.index)-1])
        ax7.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax7.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax7.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        for index_lines in u_star_law[u_star_law.u_star_law>0.15].index:
            ax7.axvline(x=index_lines, color='grey',alpha=0.2)

        ax8=top_axes[1]
        #Subplot temp and relative humidity at 0.5m
        ax9 = ax8.twinx()
        ax9.set_ylabel('RH (%)',fontsize=18)
        ax9.set_yticks(np.linspace(5,85,9))
        ax9.set_ylim(5, 85)
        ax9.yaxis.set_minor_locator(AutoMinorLocator())
        lns2=ax9.plot(rh005_avg15min.index, rh005_avg15min['rh005'], label='RH 0.5m', color='#008B00')
        lns1=ax8.plot(t005_avg15min.index, t005_avg15min['t005'], label='Temp. 0.5m', color='#8B0000')
        lns=lns1+lns2
        labs=[l.get_label() for l in lns]
        leg=ax8.legend(lns,labs,loc='upper right',fontsize=18, markerscale=10, ncol=2) #Legend
        # change the line width for the legend
        for line in leg.get_lines():
            line.set_linewidth(4.0)
        #ax8.set_ylabel('Temperature (º)',fontsize=14)
        plt.rc('ytick', labelsize=13)
        ax8.grid(b=True, which='major', color='k', linestyle='-')
        ax8.grid(b=True, which='minor', color='grey', linestyle='--')
        ax8.set_yticks(np.linspace(15,55,9))
        ax8.set_ylim(15, 55)
        ax8.yaxis.set_minor_locator(AutoMinorLocator())
        ax8.set_xlim(rh005_avg15min.index[0], rh005_avg15min.index[len(rh005_avg15min.index)-1])
        ax8.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax8.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax8.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        for index_lines in u_star_law[u_star_law.u_star_law>0.15].index:
            ax8.axvline(x=index_lines, color='grey',alpha=0.2)
        #fig, (ax5, ax6, ax7, ax8,ax9,ax1,ax3) = plt.subplots(7, sharex=True,gridspec_kw={'height_ratios': [1, 1,1,1,1,0.8,0.8],'hspace': 0.09})
        ax5=top_axes[2]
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
        leg = ax5.legend(framealpha=0.5, frameon=True, fontsize=18, markerscale=10, loc='best', ncol=5)
        leg_lines = leg.get_lines()
        # change the line width for the legend
        for line in leg.get_lines():
            line.set_linewidth(4.0)
        ax5.yaxis.set_minor_locator(AutoMinorLocator())
        ax5.grid(b=True, which='major', color='k', linestyle='-')
        ax5.grid(b=True, which='minor', color='grey', linestyle='--')
        ax5.set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index)-1])
        ax5.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax5.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax5.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        for index_lines in u_star_law[u_star_law.u_star_law>0.15].index:
            ax5.axvline(x=index_lines, color='grey',alpha=0.2)

        #ax6 = ax5.twinx()
        #mn, mx = ax5.get_ylim()
        #ax6.set_ylim(mn * 3600 / 1000, mx * 3600 / 1000)
        #ax6.set_yticks(np.linspace(mn, mx * 3600 / 1000, 7))
        #ax6.set_ylabel('Wind (km/h)', fontsize=16)

        #Subplot wind direction
        ax6=top_axes[3]
        for index_lines in sdir_avg15min.sdir02[u_star_law.u_star_law>0.15]:
            ax6.axhline(y=index_lines, color='grey',alpha=0.05)
        ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir004'], label='Wind dir. 0.4m', color='#8B0000',s=0.5)
        ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir008'], label='Wind dir. 0.8m', color='#EE6A50',s=0.5)
        ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir02'], label='Wind dir. 2m', color='#EEC900',s=0.5)
        ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir05'], label='Wind dir. 5m', color='#63B8FF',s=0.5)
        ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir10'], label='Wind dir. 10m', color='#00008B',s=0.5)
        #ax6.set_ylabel('Wind Dir. (º)', fontsize=18)
        ax6.set_ylim(bottom=0, top = 360)
        ax6.yaxis.set_minor_locator(AutoMinorLocator())
        #ax6.legend(bbox_to_anchor=(0.984, 0.236),handletextpad=0.04,framealpha=0.5, frameon=False, fontsize=12, markerscale=7, loc='best', ncol=1)
        ax6.grid(b=True, which='major', color='k', linestyle='-')
        ax6.grid(b=True, which='minor', color='grey', linestyle='--')
        ax6.set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index)-1])
        ax6.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax6.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax6.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        ax6.tick_params(axis='x', labelsize=18)

        # Subplot total number particles
        ax1=bottom_axes[0]
        ax1.plot(dataframe_15min.index,
                 dataframe_15min['Cn'], label=lab_15min, color='black')
        # plt.ylim(-20, 40) #the maximum is around 27m/s
        #ax1.set_ylabel(' Number conc.(# m⁻³)', fontsize=18)
        # ax1.set_ylabel(' Number conc. 0.20-17.78µm (# m⁻³)',fontsize=18)
        ax1.set_yscale('log')
        # ax1.set_ylim(bottom=0, top = 1200)
        ax1.tick_params(axis='both', labelsize=18)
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
        ax_cbar1 = fig.add_axes([p2[0], 0.35, p2[2] - p2[0], 0.006])
        cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
        ax_cbar1.xaxis.set_ticks_position("top")
        ax_cbar1.tick_params(direction='out', length=2, pad=0, labelsize=14)
        cbar.solids.set(alpha=0.8)
        if rel_conc == True:
            cbar.set_label('% Number conc. 0.25-19.11µm (% # m⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
        else:
            cbar.set_label('Number conc. 0.25-19.11µm (# m⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
        ax2.set_ylabel('$d_P (µm)$', fontsize=18)
        ax2.set_ylim(0.26417,diameters.diam_mean.max())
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
        ax3=bottom_axes[1]
        ax3.plot(dataframe_15min_mass.index,
                 dataframe_15min_mass['Cn_mass'], label=lab_15min, color='black')
        # plt.ylim(-20, 40) #the maximum is around 27m/s
        #ax3.set_ylabel(' Mass conc.(μgm⁻³)', fontsize=18)
        ax3.set_yscale('log')
        # ax1.set_ylim(bottom=0, top = 1200)
        ax3.tick_params(axis='both', labelsize=18)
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
        ax_cbar1 = fig.add_axes([p2[0], 0.217, p2[2] - p2[0], 0.006])
        cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
        ax_cbar1.xaxis.set_ticks_position("top")
        ax_cbar1.tick_params(direction='out', length=2, pad=0, labelsize=14)
        cbar.solids.set(alpha=0.8)
        if rel_conc == True:
            cbar.set_label('% Mass conc. 0.25-19.1µm (% μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
        else:
            cbar.set_label('Mass conc. 0.25-19.1µm (μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
        ax4.set_ylabel('$d_P (µm)$', fontsize=18)
        ax4.set_ylim(0.26417,diameters.diam_mean.max())
        leg1 = ax3.legend(frameon=False, fontsize=18, markerscale=2, loc='best')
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

        fig.text(0.086,0.78,'Temperature (°C)', fontsize=18, rotation=90)
        fig.text(0.07,0.88,'a)', fontsize=18,fontweight='bold')
        fig.text(0.086,0.65,'Temperature (°C)', fontsize=18, rotation=90)
        fig.text(0.07,0.75,'b)', fontsize=18,fontweight='bold')
        fig.text(0.086,0.54,'Wind (ms⁻¹)', fontsize=18, rotation=90)
        fig.text(0.07,0.62,'c)', fontsize=18,fontweight='bold')
        fig.text(0.086,0.41,'Wind Dir. (°)', fontsize=18,rotation=90)
        fig.text(0.07,0.49,'d)', fontsize=18,fontweight='bold')
        fig.text(0.086,0.24,' Number conc. (# m⁻³)', fontsize=18,rotation=90)
        fig.text(0.07,0.36,'e)', fontsize=18,fontweight='bold')
        fig.text(0.086,0.12,' Mass conc. (μgm⁻³)', fontsize=18,rotation=90)
        fig.text(0.07,0.23,'f)', fontsize=18,fontweight='bold')
        fig.tight_layout()
        fig.set_size_inches(21,23)
        name ='/temp_rel_hum_wind_speed_dir_dust_from4thsept_02_19.png'
        fig.savefig(path_folder+name,bbox_inches='tight',dpi=150)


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
        plt.rc('ytick', labelsize=18)
        plt.rc('xtick', labelsize=18)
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
        ax7.set_ylim(bottom=15, top=45)
        #ax2.margins(0)
        leg = ax7.legend(framealpha=0.8, frameon=True, borderpad=0.07,fontsize=18, markerscale=10, loc='best', ncol=4)
        leg_lines = leg.get_lines()
        # change the line width for the legend
        for line in leg.get_lines():
            line.set_linewidth(4.0)
        ax7.yaxis.set_minor_locator(AutoMinorLocator())
        ax7.grid(b=True, which='major', color='k', linestyle='-')
        ax7.grid(b=True, which='minor', color='grey', linestyle='--')
        ax7.set_xlim(t_avg15min.index[0], t_avg15min.index[len(t_avg15min.index)-1])
        ax7.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax7.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax7.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        for index_lines in u_star_law[u_star_law.u_star_law>0.15].index:
            ax7.axvline(x=index_lines, color='grey',alpha=0.2)

        ax8=top_axes[1]
        #Subplot temp and relative humidity at 0.5m
        ax9 = ax8.twinx()
        ax9.set_ylabel('RH (%)',fontsize=18)
        ax9.set_yticks(np.linspace(5,85,9))
        ax9.set_ylim(5, 85)
        ax9.yaxis.set_minor_locator(AutoMinorLocator())
        lns2=ax9.plot(rh005_avg15min.index, rh005_avg15min['rh005'], label='RH 0.5m', color='#008B00')
        lns1=ax8.plot(t005_avg15min.index, t005_avg15min['t005'], label='Temp. 0.5m', color='#8B0000')
        lns=lns1+lns2
        labs=[l.get_label() for l in lns]
        leg=ax8.legend(lns,labs,loc='upper right',borderpad=0.07,fontsize=18, markerscale=10, ncol=2) #Legend
        # change the line width for the legend
        for line in leg.get_lines():
            line.set_linewidth(4.0)
        #ax8.set_ylabel('Temperature (º)',fontsize=14)
        plt.rc('ytick', labelsize=13)
        ax8.grid(b=True, which='major', color='k', linestyle='-')
        ax8.grid(b=True, which='minor', color='grey', linestyle='--')
        ax8.set_yticks(np.linspace(15,55,9))
        ax8.set_ylim(15, 55)
        ax8.yaxis.set_minor_locator(AutoMinorLocator())
        ax8.set_xlim(rh005_avg15min.index[0], rh005_avg15min.index[len(rh005_avg15min.index)-1])
        ax8.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax8.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax8.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        for index_lines in u_star_law[u_star_law.u_star_law>0.15].index:
            ax8.axvline(x=index_lines, color='grey',alpha=0.2)
        #fig, (ax5, ax6, ax7, ax8,ax9,ax1,ax3) = plt.subplots(7, sharex=True,gridspec_kw={'height_ratios': [1, 1,1,1,1,0.8,0.8],'hspace': 0.09})

        ax9=top_axes[2]
        #Subplot air temperature
        ax9.plot(p_avg15min.index, p_avg15min['p015'], label='1.5m', color='#8B0000') #color=[0,0.83,1]
        #colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']

        #ax7.set_ylabel('Temperature (º)', fontsize=14)
        #ax9.set_ylim(bottom=15, top=45)
        #ax2.margins(0)
        leg = ax9.legend(framealpha=0.8, frameon=True, borderpad=0.07,fontsize=18, markerscale=10, loc='best', ncol=4)
        leg_lines = leg.get_lines()
        # change the line width for the legend
        for line in leg.get_lines():
            line.set_linewidth(4.0)
        ax9.yaxis.set_minor_locator(AutoMinorLocator())
        ax9.grid(b=True, which='major', color='k', linestyle='-')
        ax9.grid(b=True, which='minor', color='grey', linestyle='--')
        ax9.set_xlim(p_avg15min.index[0], p_avg15min.index[len(p_avg15min.index)-1])
        ax9.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax9.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax9.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        for index_lines in u_star_law[u_star_law.u_star_law>0.15].index:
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
        leg = ax5.legend(framealpha=0.5, frameon=True,borderpad=0.07, fontsize=18, markerscale=10, loc='best', ncol=5)
        leg_lines = leg.get_lines()
        # change the line width for the legend
        for line in leg.get_lines():
            line.set_linewidth(4.0)
        ax5.yaxis.set_minor_locator(AutoMinorLocator())
        ax5.grid(b=True, which='major', color='k', linestyle='-')
        ax5.grid(b=True, which='minor', color='grey', linestyle='--')
        ax5.set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index)-1])
        ax5.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax5.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax5.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        for index_lines in u_star_law[u_star_law.u_star_law>0.15].index:
            ax5.axvline(x=index_lines, color='grey',alpha=0.2)

        #ax6 = ax5.twinx()
        #mn, mx = ax5.get_ylim()
        #ax6.set_ylim(mn * 3600 / 1000, mx * 3600 / 1000)
        #ax6.set_yticks(np.linspace(mn, mx * 3600 / 1000, 7))
        #ax6.set_ylabel('Wind (km/h)', fontsize=16)

        #Subplot wind direction
        ax6=top_axes[4]
        for index_lines in sdir_avg15min.sdir02[u_star_law.u_star_law>0.15]:
            ax6.axhline(y=index_lines, color='grey',alpha=0.05)
        ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir004'], label='Wind dir. 0.4m', color='#8B0000',s=0.5)
        ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir008'], label='Wind dir. 0.8m', color='#EE6A50',s=0.5)
        ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir02'], label='Wind dir. 2m', color='#EEC900',s=0.5)
        ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir05'], label='Wind dir. 5m', color='#63B8FF',s=0.5)
        ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir10'], label='Wind dir. 10m', color='#00008B',s=0.5)
        #ax6.set_ylabel('Wind Dir. (º)', fontsize=18)
        ax6.set_ylim(bottom=0, top = 360)
        ax6.yaxis.set_major_locator(mticker.FixedLocator([0,90,180,270,360]))
        ax6.yaxis.set_minor_locator(AutoMinorLocator())
        #ax6.yaxis.set_minor_locator(mticker.FixedLocator([45,135,225,315]))
        #ax6.legend(bbox_to_anchor=(0.984, 0.236),handletextpad=0.04,framealpha=0.5, frameon=False, fontsize=12, markerscale=7, loc='best', ncol=1)
        ax6.grid(b=True, which='major', color='k', linestyle='-')
        ax6.grid(b=True, which='minor', color='grey', linestyle='--')
        ax6.set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index)-1])
        ax6.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax6.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax6.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        ax6.tick_params(axis='x', labelsize=18)

        # Subplot total number particles
        ax1=bottom_axes[0]
        ax1.plot(dataframe_15min.index,
                 dataframe_15min['Cn'], label=lab_15min, color='black')
        # plt.ylim(-20, 40) #the maximum is around 27m/s
        #ax1.set_ylabel(' Number conc.(# m⁻³)', fontsize=18)
        # ax1.set_ylabel(' Number conc. 0.20-17.78µm (# m⁻³)',fontsize=18)
        ax1.set_yscale('log')
        # ax1.set_ylim(bottom=0, top = 1200)
        ax1.tick_params(axis='both', labelsize=18)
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
        ax_cbar1 = fig.add_axes([p2[0], 0.3147, p2[2] - p2[0], 0.006])
        cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
        ax_cbar1.xaxis.set_ticks_position("top")
        ax_cbar1.tick_params(direction='out', length=1, pad=-0.02, labelsize=14)
        cbar.solids.set(alpha=0.8)
        if rel_conc == True:
            cbar.set_label('% N$_{(0.25-19.11)µm}$ (%)', fontsize=12, labelpad=-12, y=0.8)
        else:
            cbar.set_label('N$_{(0.25-19.11)µm}$ (# m⁻³ µm)', fontsize=12, labelpad=-12, y=0.8)
        ax2.set_ylabel('$d_P (µm)$', fontsize=18)
        ax2.set_ylim(0.26417,diameters.diam_mean.max())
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
        ax3=bottom_axes[1]
        ax3.plot(dataframe_15min_mass.index,
                 dataframe_15min_mass['Cn_mass'], label=lab_15min, color='black')
        # plt.ylim(-20, 40) #the maximum is around 27m/s
        #ax3.set_ylabel(' Mass conc.(μgm⁻³)', fontsize=18)
        ax3.set_yscale('log')
        # ax1.set_ylim(bottom=0, top = 1200)
        ax3.tick_params(axis='both', labelsize=18)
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
        ax_cbar1 = fig.add_axes([p2[0], 0.201, p2[2] - p2[0], 0.006])
        cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
        ax_cbar1.xaxis.set_ticks_position("top")
        ax_cbar1.tick_params(direction='out', length=1, pad=-0.02, labelsize=14)
        cbar.solids.set(alpha=0.8)
        if rel_conc == True:
            cbar.set_label('% M$_{(0.25-19.11)µm}$ (%)', fontsize=12, labelpad=-12, y=0.8)
        else:
            cbar.set_label('M$_{(0.25-19.11)µm}$ (μgm⁻³ µm)', fontsize=12, labelpad=-12, y=0.8)
        ax4.set_ylabel('$d_P (µm)$', fontsize=17)
        ax4.set_ylim(0.26417,diameters.diam_mean.max())
        leg1 = ax3.legend(frameon=False, fontsize=18, markerscale=2, loc='best')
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

        fig.text(0.086,0.788,'Temperature (°C)', fontsize=17, rotation=90)
        fig.text(0.07,0.88,'a)', fontsize=17,fontweight='bold')
        fig.text(0.086,0.676,'Temperature (°C)', fontsize=17, rotation=90)
        fig.text(0.07,0.769,'b)', fontsize=17,fontweight='bold')
        fig.text(0.086,0.573,'Pressure (hPa)', fontsize=17, rotation=90)
        fig.text(0.07,0.658,'c)', fontsize=17,fontweight='bold')
        fig.text(0.086,0.469,'Wind (ms⁻¹)', fontsize=17, rotation=90)
        fig.text(0.07,0.547,'d)', fontsize=17,fontweight='bold')
        fig.text(0.086,0.350,'Wind Dir. (°)', fontsize=17,rotation=90)
        fig.text(0.07,0.438,'e)', fontsize=17,fontweight='bold')
        fig.text(0.086,0.22,' N$_{(0.25-19.11)µm}$ (# m⁻³)', fontsize=17,rotation=90)
        fig.text(0.07,0.32,'f)', fontsize=17,fontweight='bold')
        fig.text(0.086,0.10,' M$_{(0.25-19.11)µm}$ (μgm⁻³)', fontsize=17,rotation=90)
        fig.text(0.07,0.20,'g)', fontsize=17,fontweight='bold')
        fig.tight_layout()
        fig.set_size_inches(21,23)
        name ='/pres_temp_rel_hum_wind_speed_dir_dust_from4thsept_02_19.png'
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


    def plot_fig03_old(u_star_law,zeta_law,Q_avg15min,dataframe_15min,dataframe_15min_mass,sandblasting_eff,diameters,type_mean_diam,lab_15min,x,yaxis_log,rel_conc, path_folder):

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
        plt.rc('ytick', labelsize=18)
        plt.rc('xtick', labelsize=18)
        # yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
        # rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes
        mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
                    np.log(diameters.diam_max) - np.log(diameters.diam_min))
        if type_mean_diam == 'log_mean':
            diameters.diam_mean = mean_log_diam

        last_col = dataframe_15min.shape[1] - 1

        gs_top = plt.GridSpec(7, 1, hspace=0.07)
        gs_base = plt.GridSpec(7, 1,top=0.87, hspace=0.2)
        fig = plt.figure()
        ax_top = fig.add_subplot(gs_top[0, :])  # Need to create the first one to share...
        other_axes_top = [fig.add_subplot(gs_top[i, :], sharex=ax_top) for i in range(1, 4)]
        other_axes_top_last = [fig.add_subplot(gs_top[6, :], sharex=ax_top)]
        top_axes = [ax_top] + other_axes_top+other_axes_top_last

        ax_bo = fig.add_subplot(gs_base[4, :])  # Need to create the first one to share...
        other_axes_bo = [fig.add_subplot(gs_base[i, :], sharex=ax_bo) for i in range(5, 6)]
        bottom_axes = [ax_bo] + other_axes_bo

        # Hide shared x-tick labels
        for ax in top_axes[:-1]:
            plt.setp(ax.get_xticklabels(), visible=False)
        for ax in bottom_axes:
            plt.setp(ax.get_xticklabels(), visible=False)

        #Subplot friction velocity
        ax7=top_axes[0]
        ax7.plot(u_star_law.index, u_star_law['u_star_law'], color="black")
        ax7.scatter(u_star_law.index, u_star_law['u_star_law'],s=2, color='black')
        #ax7.set_ylabel('u* (ms⁻¹)', fontsize=18)
        ax7.set_ylim(bottom=0, top = 0.65)
        ax7.yaxis.set_minor_locator(AutoMinorLocator())
        ax7.grid(b=True, which='major', color='k', linestyle='-')
        ax7.grid(b=True, which='minor', color='grey', linestyle='--')
        ax7.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index)-1])
        ax7.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax7.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax7.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        ax7.tick_params(axis='x', labelsize=18)
        for index_lines in u_star_law[u_star_law.u_star_law>0.2].index:
            ax7.axvline(x=index_lines, color='grey',alpha=0.2)

        #Subplot z0
        ax10=top_axes[1]
        ax10.plot(z0_law.index, z0_law['z0_law'], color="black")
        ax10.scatter(z0_law.index, z0_law['z0_law'],s=2, color='black')
        #ax7.set_ylabel('u* (ms⁻¹)', fontsize=18)
        ax10.set_ylim(bottom=0, top = 0.063)
        ax10.yaxis.set_minor_locator(AutoMinorLocator())
        ax10.grid(b=True, which='major', color='k', linestyle='-')
        ax10.grid(b=True, which='minor', color='grey', linestyle='--')
        ax10.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index)-1])
        ax10.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax10.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax10.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        ax10.tick_params(axis='x', labelsize=18)
        for index_lines in u_star_law[u_star_law.u_star_law>0.2].index:
            ax10.axvline(x=index_lines, color='grey',alpha=0.2)

        #Subplot zeta
        ax8=top_axes[2]
        ax8.plot(zeta_law.index, zeta_law['zeta_law'], color="black")
        ax8.scatter(zeta_law.index, zeta_law['zeta_law'],s=2, color='black')
        #ax8.set_ylabel('z/L', fontsize=18)
        ax8.set_ylim(bottom=-6, top = 2)
        ax8.yaxis.set_minor_locator(AutoMinorLocator())
        ax8.grid(b=True, which='major', color='k', linestyle='-')
        ax8.grid(b=True, which='minor', color='grey', linestyle='--')
        ax8.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index)-1])
        ax8.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax8.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax8.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        ax8.tick_params(axis='x', labelsize=18)
        for index_lines in u_star_law[u_star_law.u_star_law>0.2].index:
            ax8.axvline(x=index_lines, color='grey',alpha=0.2)

        #Subplot Q
        ax9=top_axes[3]
        #ax9.plot(Q_avg15min.index, Q_avg15min.Q_santri5_bb, label='Santri5_bb', color=[0,0,0.5])
        #ax9.plot(Q_avg15min.index, Q_avg15min.Q_santri5_bf, label='Santri5_bf', color=[0.67, 1,0.3])
        #ax9.plot(Q_avg15min.index, Q_avg15min.Q_santri4_bb, label='Santri4_bb', color=[1,0.7,0]) #color=[0.5,0,0]
        ax9.plot(Q_avg15min.index, Q_avg15min.Q_santri4_bf, label='Santri4_bf',color='black')
        ax9.scatter(Q_avg15min.index, Q_avg15min.Q_santri4_bf, s=2,color='black')
        #ax9.set_ylabel('Saltation flux (kgm⁻¹s⁻¹)', fontsize=18)
        #ax1.set_ylim(bottom=0, top = 360)
        ax9.grid(b=True, which='major', color='k', linestyle='-')
        ax9.grid(b=True, which='minor', color='grey', linestyle='--')
        ax9.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index)-1])
        ax9.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax9.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax9.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        ax9.tick_params(axis='x', labelsize=18)
        #ax9.set_yscale('log')
        #ax9.yaxis.set_minor_locator(AutoMinorLocator())
        ax9.tick_params(axis='y', which='minor')
        for index_lines in u_star_law[u_star_law.u_star_law>0.2].index:
            ax9.axvline(x=index_lines, color='grey',alpha=0.2)
        ax9.legend(framealpha=0.5, frameon=True, fontsize=18, markerscale=7, loc='best', ncol=4)

        # Subplot total number particles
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
        plt.rc('ytick', labelsize=18)
        plt.rc('xtick', labelsize=18)
        ax1.grid(b=True, which='major', color='k', linestyle='-')
        ax1.grid(b=True, which='minor', color='grey', linestyle='--')
        # ax1.yaxis.set_minor_locator(AutoMinorLocator())
        a = np.linspace(-800000, 5600000, 9)
        colors_new_cmap = ["blue", "gold","lime", "green", "darkorange", "red", "brown", "grey"]
        b = []
        for i in colors_new_cmap:
            b.append(mpl.colors.to_hex(i))

        cmap = mpl.colors.LinearSegmentedColormap.from_list(
            'Custom cmap', b, len(a) - 1)
        ax2 = ax1.twinx()
        CS = ax2.contourf(dataframe_15min.index, diameters.diam_mean, np.transpose(dataframe_15min.iloc[:, 0:last_col]),
                        cmap=cmap,ticks=a, alpha=0.5)
        if yaxis_log == True:
            ax2.set_yscale('log')
        p2 = ax2.get_position().get_points().flatten()
        ax_cbar1 = fig.add_axes([p2[0]+0.025, 0.427, p2[2] - p2[0]-0.025, 0.006])
        cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
        ax_cbar1.xaxis.set_ticks_position("top")
        ax_cbar1.tick_params(direction='out', length=2, pad=0, labelsize=14)
        if rel_conc == True:
            cbar.set_label('% per bin between 0.2-19.1µm (# m⁻²s⁻¹)', fontsize=13, labelpad=-10, y=0.8)
        else:
            cbar.set_label(' Per bin between 0.2-19.1µm (# m⁻²s⁻¹)', fontsize=13, labelpad=-10, y=0.8)
        ax2.set_ylabel('$d_P (µm)$', fontsize=18)
        leg1 = ax1.legend(frameon=False, fontsize=18, markerscale=2, loc='best')
        leg1.set_zorder(20)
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
        a = np.linspace(-50, 350, 9)
        colors_new_cmap = ["blue", "gold","lime", "green", "darkorange", "red", "brown", "grey"]
        b = []
        for i in colors_new_cmap:
            b.append(mpl.colors.to_hex(i))

        cmap = mpl.colors.LinearSegmentedColormap.from_list(
            'Custom cmap', b, len(a) - 1)
        CS = ax4.contourf(dataframe_15min_mass.index, diameters.diam_mean,
                          np.transpose(dataframe_15min_mass.iloc[:, 0:last_col]),
                        cmap=cmap,ticks=a, alpha=0.5)
        if yaxis_log == True:
            ax4.set_yscale('log')
        p2 = ax4.get_position().get_points().flatten()
        ax_cbar1 = fig.add_axes([p2[0], 0.315, p2[2] - p2[0], 0.006])
        cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
        ax_cbar1.xaxis.set_ticks_position("top")
        ax_cbar1.tick_params(direction='out', length=2, pad=0, labelsize=14)
        if rel_conc == True:
            cbar.set_label('% per bin between 0.2-19.1µm (μgm⁻²s⁻¹)', fontsize=13, labelpad=-10, y=0.8)
        else:
            cbar.set_label(' Per bin between 0.2-19.1µm (μgm⁻²s⁻¹)', fontsize=13, labelpad=-10, y=0.8)
        ax4.set_ylabel('$d_P (µm)$', fontsize=18)
        leg1 = ax3.legend(frameon=False, fontsize=18, markerscale=2, loc='best')
        leg1.set_zorder(20)
        ax3.set_xlim(dataframe_15min_mass.index[0], dataframe_15min_mass.index[len(dataframe_15min_mass.index) - 1])
        ax3.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
        ax3.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
        ax3.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker


        #Subplot F/Q
        ax6=top_axes[4]
        ax6.plot(sandblasting_eff.index, sandblasting_eff[0], color="black")
        ax6.scatter(sandblasting_eff.index, sandblasting_eff[0], s=2,color="black")
        #ax8.set_ylabel('z/L', fontsize=18)
        #ax6.set_ylim(bottom=-6, top = 2)
        ax6.yaxis.set_minor_locator(AutoMinorLocator())
        ax6.grid(b=True, which='major', color='k', linestyle='-')
        ax6.grid(b=True, which='minor', color='grey', linestyle='--')
        ax6.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index)-1])
        ax6.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax6.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax6.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        for index, label in enumerate(ax6.xaxis.get_ticklabels()):
            if index %2 != 0:
                label.set_visible(False)
        ax6.tick_params(axis='x', labelsize=18)
        for index_lines in u_star_law[u_star_law.u_star_law>0.2].index:
            ax6.axvline(x=index_lines, color='grey',alpha=0.2)

        fig.text(0.07,0.81,'u* (ms⁻¹)', fontsize=18, rotation=90)
        fig.text(0.07,0.88,'a)', fontsize=18,fontweight='bold')
        fig.text(0.07,0.71,'z0 (m)', fontsize=18, rotation=90)
        fig.text(0.07,0.77,'b)', fontsize=18,fontweight='bold')
        fig.text(0.07,0.60,'z/L', fontsize=18,rotation=90)
        fig.text(0.07,0.66,'c)', fontsize=18,fontweight='bold')
        fig.text(0.07,0.44,'Saltation flux (kgm⁻¹s⁻¹)', fontsize=18,rotation=90)
        fig.text(0.07,0.55,'d)', fontsize=18,fontweight='bold')
        fig.text(0.07,0.333,' Diff. flux (# m⁻²s⁻¹)', fontsize=18,rotation=90)
        fig.text(0.07,0.424,'e)', fontsize=18,fontweight='bold')
        fig.text(0.07,0.223,' Diff. flux (μgm⁻²s⁻¹)', fontsize=18,rotation=90)
        fig.text(0.07,0.315,'f)', fontsize=18,fontweight='bold')
        fig.text(0.07,0.14,' F/Q (m⁻¹)', fontsize=18,rotation=90)
        fig.text(0.07,0.21,'g)', fontsize=18,fontweight='bold')
        fig.tight_layout()
        fig.set_size_inches(21,29.7)
        name ='/frict_vel_z0_zeta_salt_diff_sand_from4thsept_02_19.png'
        fig.savefig(path_folder+name,bbox_inches='tight',dpi=300)



    def plot_fig03_14072022(u_star_law,zeta_law,Q_avg15min,dataframe_15min,dataframe_15min_mass,sandblasting_eff,diameters,type_mean_diam,lab_15min,x,yaxis_log,rel_conc, path_folder):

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
        plt.rc('ytick', labelsize=18)
        plt.rc('xtick', labelsize=18)
        # yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
        # rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes
        mean_log_diam=np.sqrt(diameters.diam_min*diameters.diam_max)
        if type_mean_diam == 'log_mean':
            diameters.diam_mean = mean_log_diam

        last_col = dataframe_15min.shape[1] - 1

        gs_top = plt.GridSpec(6, 1, hspace=0.07)
        gs_base = plt.GridSpec(6, 1,top=0.87, hspace=0.2)
        fig = plt.figure()
        ax_top = fig.add_subplot(gs_top[0, :])  # Need to create the first one to share...
        other_axes_top = [fig.add_subplot(gs_top[i, :], sharex=ax_top) for i in range(1, 3)]
        other_axes_top_last = [fig.add_subplot(gs_top[5, :], sharex=ax_top)]
        top_axes = [ax_top] + other_axes_top+other_axes_top_last

        ax_bo = fig.add_subplot(gs_base[3, :])  # Need to create the first one to share...
        other_axes_bo = [fig.add_subplot(gs_base[i, :], sharex=ax_bo) for i in range(4, 5)]
        bottom_axes = [ax_bo] + other_axes_bo

        # Hide shared x-tick labels
        for ax in top_axes[:-1]:
            plt.setp(ax.get_xticklabels(), visible=False)
        for ax in bottom_axes:
            plt.setp(ax.get_xticklabels(), visible=False)

        #Subplot friction velocity
        ax7=top_axes[0]
        ax7.plot(u_star_law.index, u_star_law['u_star_law'], color="black")
        ax7.scatter(u_star_law.index, u_star_law['u_star_law'],s=2, color='black')
        #ax7.set_ylabel('u* (ms⁻¹)', fontsize=18)
        ax7.set_ylim(bottom=0, top = 0.65)
        ax7.yaxis.set_minor_locator(AutoMinorLocator())
        ax7.grid(b=True, which='major', color='k', linestyle='-')
        ax7.grid(b=True, which='minor', color='grey', linestyle='--')
        ax7.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index)-1])
        ax7.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax7.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax7.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        ax7.tick_params(axis='x', labelsize=18)
        for index_lines in u_star_law[u_star_law.u_star_law>0.15].index:
            ax7.axvline(x=index_lines, color='grey',alpha=0.2)

        #Subplot zeta
        ax8=top_axes[1]
        ax8.plot(zeta_law.index, zeta_law['zeta_law'], color="black")
        ax8.scatter(zeta_law.index, zeta_law['zeta_law'],s=2, color='black')
        #ax8.set_ylabel('z/L', fontsize=18)
        ax8.set_ylim(bottom=-6, top = 2)
        ax8.yaxis.set_minor_locator(AutoMinorLocator())
        ax8.grid(b=True, which='major', color='k', linestyle='-')
        ax8.grid(b=True, which='minor', color='grey', linestyle='--')
        ax8.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index)-1])
        ax8.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax8.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax8.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        ax8.tick_params(axis='x', labelsize=18)
        for index_lines in u_star_law[u_star_law.u_star_law>0.15].index:
            ax8.axvline(x=index_lines, color='grey',alpha=0.2)

        #Subplot Q
        ax9=top_axes[2]
        #ax9.plot(Q_avg15min.index, Q_avg15min.Q_santri5_bb, label='Santri5_bb', color=[0,0,0.5])
        #ax9.plot(Q_avg15min.index, Q_avg15min.Q_santri5_bf, label='Santri5_bf', color=[0.67, 1,0.3])
        #ax9.plot(Q_avg15min.index, Q_avg15min.Q_santri4_bb, label='Santri4_bb', color=[1,0.7,0]) #color=[0.5,0,0]
        ax9.plot(Q_avg15min.index, Q_avg15min.Q_santri4_bf, label='Santri4_bf',color='black')
        ax9.scatter(Q_avg15min.index, Q_avg15min.Q_santri4_bf, s=2,color='black')
        #ax9.set_ylabel('Saltation flux (kgm⁻¹s⁻¹)', fontsize=18)
        #ax1.set_ylim(bottom=0, top = 360)
        ax9.grid(b=True, which='major', color='k', linestyle='-')
        ax9.grid(b=True, which='minor', color='grey', linestyle='--')
        ax9.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index)-1])
        ax9.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax9.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax9.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        ax9.tick_params(axis='x', labelsize=18)
        #ax9.set_yscale('log')
        #ax9.yaxis.set_minor_locator(AutoMinorLocator())
        ax9.tick_params(axis='y', which='minor')
        for index_lines in u_star_law[u_star_law.u_star_law>0.15].index:
            ax9.axvline(x=index_lines, color='grey',alpha=0.2)
        ax9.legend(framealpha=0.5, frameon=True, fontsize=18, markerscale=7, loc='best', ncol=4)

        # Subplot total number particles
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
        plt.rc('ytick', labelsize=18)
        plt.rc('xtick', labelsize=18)
        ax1.grid(b=True, which='major', color='k', linestyle='-')
        ax1.grid(b=True, which='minor', color='grey', linestyle='--')
        # ax1.yaxis.set_minor_locator(AutoMinorLocator())
        a = np.linspace(-800000, 5600000, 9)

        colors_new_cmap = ['#0000CD','#FFF68F','#66CDAA', '#EEEE00','#EEC900', '#CD8162', '#8B5A00',
                           '#8B2323','#CD919E']
        #colors_new_cmap = ['#8B0000', , '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']

        #colors_new_cmap = ["blue", "gold","lime", "green", "darkorange", "red", "brown", "grey"]
        b = []
        for i in colors_new_cmap:
            b.append(mpl.colors.to_hex(i))

        cmap = mpl.colors.LinearSegmentedColormap.from_list(
            'Custom cmap', b, len(a) - 1)
        ax2 = ax1.twinx()
        CS = ax2.contourf(dataframe_15min.index, diameters.diam_mean, np.transpose(dataframe_15min.iloc[:, 0:last_col]),
                        cmap=cmap,ticks=a, alpha=0.85)
        if yaxis_log == True:
            ax2.set_yscale('log')
        p2 = ax2.get_position().get_points().flatten()
        ax_cbar1 = fig.add_axes([p2[0]+0.025, 0.4803, p2[2] - p2[0]-0.025, 0.006])
        cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
        cbar.solids.set(alpha=0.7)
        ax_cbar1.xaxis.set_ticks_position("top")
        ax_cbar1.tick_params(direction='out', length=2, pad=0, labelsize=14)
        if rel_conc == True:
            cbar.set_label('% per bin between 0.2-19.1µm (# m⁻²s⁻¹)', fontsize=13, labelpad=-10, y=0.8)
        else:
            cbar.set_label(' Per bin between 0.2-19.1µm (# m⁻²s⁻¹)', fontsize=13, labelpad=-10, y=0.8)
        ax2.set_ylabel('$d_P (µm)$', fontsize=18)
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
        a = np.linspace(-50, 350, 9)
        #colors_new_cmap = ["blue", "gold","lime", "green", "darkorange", "red", "brown", "grey"]
        colors_new_cmap = ['#0000CD','#FFF68F','#66CDAA', '#EEEE00','#EEC900', '#CD8162', '#8B5A00',
                           '#8B2323','#CD919E']
        b = []
        for i in colors_new_cmap:
            b.append(mpl.colors.to_hex(i))

        cmap = mpl.colors.LinearSegmentedColormap.from_list(
            'Custom cmap', b, len(a) - 1)
        CS = ax4.contourf(dataframe_15min_mass.index, diameters.diam_mean,
                          np.transpose(dataframe_15min_mass.iloc[:, 0:last_col]),
                        cmap=cmap,ticks=a, alpha=0.85)
        if yaxis_log == True:
            ax4.set_yscale('log')
        p2 = ax4.get_position().get_points().flatten()
        ax_cbar1 = fig.add_axes([p2[0], 0.35, p2[2] - p2[0], 0.006])
        cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
        cbar.solids.set(alpha=0.7)
        ax_cbar1.xaxis.set_ticks_position("top")
        ax_cbar1.tick_params(direction='out', length=2, pad=0, labelsize=14)
        if rel_conc == True:
            cbar.set_label('% per bin between 0.2-19.1µm (μgm⁻²s⁻¹)', fontsize=13, labelpad=-10, y=0.8)
        else:
            cbar.set_label(' Per bin between 0.2-19.1µm (μgm⁻²s⁻¹)', fontsize=13, labelpad=-10, y=0.8)
        ax4.set_ylabel('$d_P (µm)$', fontsize=18)
        leg1 = ax3.legend(frameon=False, fontsize=18, markerscale=2, loc='best')
        leg1.set_zorder(20)
        ax3.set_zorder(ax4.get_zorder() + 1)
        ax3.patch.set_visible(False)
        ax3.set_xlim(dataframe_15min_mass.index[0], dataframe_15min_mass.index[len(dataframe_15min_mass.index) - 1])
        ax3.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
        ax3.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
        ax3.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker


        #Subplot F/Q
        ax6=top_axes[3]
        ax6.plot(sandblasting_eff.index, sandblasting_eff[0], color="black")
        ax6.scatter(sandblasting_eff.index, sandblasting_eff[0], s=2,color="black")
        #ax8.set_ylabel('z/L', fontsize=18)
        #ax6.set_ylim(bottom=-6, top = 2)
        ax6.yaxis.set_minor_locator(AutoMinorLocator())
        ax6.grid(b=True, which='major', color='k', linestyle='-')
        ax6.grid(b=True, which='minor', color='grey', linestyle='--')
        ax6.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index)-1])
        ax6.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax6.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax6.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        for index, label in enumerate(ax6.xaxis.get_ticklabels()):
            if index %2 != 0:
                label.set_visible(False)
        ax6.tick_params(axis='x', labelsize=18)
        for index_lines in u_star_law[u_star_law.u_star_law>0.15].index:
            ax6.axvline(x=index_lines, color='grey',alpha=0.2)

        fig.text(0.065,0.80,'u$_{*}$ (ms⁻¹)', fontsize=18, rotation=90)
        fig.text(0.065,0.88,'a)', fontsize=18,fontweight='bold')
        fig.text(0.065,0.75,'b)', fontsize=18,fontweight='bold')
        fig.text(0.065,0.69,'z/L', fontsize=18,rotation=90)
        fig.text(0.065,0.62,'c)', fontsize=18,fontweight='bold')
        fig.text(0.065,0.51,'Saltation flux (kgm⁻¹s⁻¹)', fontsize=18,rotation=90)
        fig.text(0.065,0.482,'d)', fontsize=18,fontweight='bold')
        fig.text(0.065,0.38,' Diff. flux (# m⁻²s⁻¹)', fontsize=18,rotation=90)
        fig.text(0.065,0.35,'e)', fontsize=18,fontweight='bold')
        fig.text(0.065,0.25,' Diff. flux (μgm⁻²s⁻¹)', fontsize=18,rotation=90)
        fig.text(0.065,0.148,' F/Q (m⁻¹)', fontsize=18,rotation=90)
        fig.text(0.065,0.232,'f)', fontsize=18,fontweight='bold')
        fig.tight_layout()
        fig.set_size_inches(21,29.7)
        name ='/frict_vel_zeta_salt_diff_sand_from4thsept_02_19.png'
        fig.savefig(path_folder+name,bbox_inches='tight',dpi=300)


    def plot_fig03(u_star_law,zeta_law,Q_avg15min,dataframe_15min,dataframe_15min_mass,sandblasting_eff,diameters,type_mean_diam,lab_15min,x,yaxis_log,rel_conc, path_folder):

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
        plt.rc('ytick', labelsize=18)
        plt.rc('xtick', labelsize=18)
        # yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
        # rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes
        mean_log_diam=np.sqrt(diameters.diam_min*diameters.diam_max)
        if type_mean_diam == 'log_mean':
            diameters.diam_mean = mean_log_diam

        last_col = dataframe_15min.shape[1] - 1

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
        ax7.yaxis.set_minor_locator(AutoMinorLocator())
        ax7.grid(b=True, which='major', color='k', linestyle='-')
        ax7.grid(b=True, which='minor', color='grey', linestyle='--')
        ax7.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index)-1])
        ax7.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax7.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax7.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        ax7.tick_params(axis='x', labelsize=18)
        for index_lines in u_star_law[u_star_law.u_star_law>0.15].index:
            ax7.axvline(x=index_lines, color='grey',alpha=0.2)

        #Subplot zeta
        ax8=top_axes[1]
        ax8.plot(zeta_law.index, zeta_law['zeta_law'], color="black")
        ax8.scatter(zeta_law.index, zeta_law['zeta_law'],s=2, color='black')
        #ax8.set_ylabel('z/L', fontsize=18)
        ax8.set_ylim(bottom=-6, top = 2)
        ax8.yaxis.set_minor_locator(AutoMinorLocator())
        ax8.grid(b=True, which='major', color='k', linestyle='-')
        ax8.grid(b=True, which='minor', color='grey', linestyle='--')
        ax8.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index)-1])
        ax8.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax8.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax8.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        ax8.tick_params(axis='x', labelsize=18)
        for index_lines in u_star_law[u_star_law.u_star_law>0.15].index:
            ax8.axvline(x=index_lines, color='grey',alpha=0.2)

        #Subplot Q
        ax9=top_axes[2]
        #ax9.plot(Q_avg15min.index, Q_avg15min.Q_santri5_bb, label='Santri5_bb', color=[0,0,0.5])
        #ax9.plot(Q_avg15min.index, Q_avg15min.Q_santri5_bf, label='Santri5_bf', color=[0.67, 1,0.3])
        #ax9.plot(Q_avg15min.index, Q_avg15min.Q_santri4_bb, label='Santri4_bb', color=[1,0.7,0]) #color=[0.5,0,0]
        ax9.plot(Q_avg15min.index, Q_avg15min.Q_santri4_bf, label='Santri4_bf',color='black')
        ax9.scatter(Q_avg15min.index, Q_avg15min.Q_santri4_bf, s=2,color='black')
        #ax9.set_ylabel('Saltation flux (kgm⁻¹s⁻¹)', fontsize=18)
        #ax1.set_ylim(bottom=0, top = 360)
        ax9.grid(b=True, which='major', color='k', linestyle='-')
        ax9.grid(b=True, which='minor', color='grey', linestyle='--')
        ax9.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index)-1])
        ax9.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
        ax9.xaxis.set_major_locator(hours) #Set the locator of the major ticker
        ax9.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
        ax9.tick_params(axis='x', labelsize=18)
        ax9.set_yscale('log')
        #ax9.yaxis.set_minor_locator(AutoMinorLocator())
        ax9.tick_params(axis='y', which='minor')
        for index_lines in u_star_law[u_star_law.u_star_law>0.15].index:
            ax9.axvline(x=index_lines, color='grey',alpha=0.2)
        ax9.legend(framealpha=0.5, frameon=True, fontsize=18, markerscale=7, loc='best', ncol=4)

        # Subplot total number particles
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
        plt.rc('ytick', labelsize=18)
        plt.rc('xtick', labelsize=18)
        ax1.grid(b=True, which='major', color='k', linestyle='-')
        ax1.grid(b=True, which='minor', color='grey', linestyle='--')
        # ax1.yaxis.set_minor_locator(AutoMinorLocator())
        #a = np.linspace(-800000, 2800000, 9)
       # a = np.linspace(-650000, 2600000, 6)
        colors_new_cmap = ['#1874CD','#00008B','#EEEE00','#66CDAA','#EEC900', '#CD8162', '#8B5A00',
                           '#8B2323','#CD919E']
        #orig_colors_new_cmap = ['#0000CD','#FFF68F','#66CDAA', '#EEEE00','#EEC900', '#CD8162', '#8B5A00',
         #                  '#8B2323','#CD919E']
        #colors_new_cmap = ['#0000CD','#FFF68F','#66CDAA', '#EEC900',
        #                   '#8B2323']
        #colors_new_cmap = ['#0000CD','#FFF68F','#66CDAA', '#EEEE00','#EEC900', '#CD8162', '#8B5A00',
        #                   '#8B2323','#CD919E']
        #colors_new_cmap = ['#00008B','#0000FF','#EEEE00','#66CDAA','#EEC900', '#CD8162', '#8B5A00',
        #                   '#8B2323','#CD919E']
        #colors_new_cmap = ['#8B0000','#8B8989', '#00EEEE', '#3A5FCD', '#00008B']

        #colors_new_cmap = ["blue", "gold","lime", "green", "darkorange", "red", "brown", "grey"]
        #b = []
        #for i in colors_new_cmap:
        #    b.append(mpl.colors.to_hex(i))
        cmap = mpl.colors.LinearSegmentedColormap.from_list(
            'Custom cmap', colors_new_cmap, len(colors_new_cmap))
        #cmap = mpl.colors.LinearSegmentedColormap.from_list(
        #    'Custom cmap', b, len(a) - 1)
        #norm = mpl.colors.Normalize(vmin=a[0], vmax=a[-1])
        ax2 = ax1.twinx()
        CS = ax2.contourf(dataframe_15min.index, diameters.diam_mean, np.transpose(dataframe_15min.iloc[:, 0:last_col]),
                        cmap=cmap,alpha=0.85)
        if yaxis_log == True:
            ax2.set_yscale('log')
        p2 = ax2.get_position().get_points().flatten()
        ax_cbar1 = fig.add_axes([p2[0]+0.025, 0.402, p2[2] - p2[0]-0.025, 0.006])
        cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
        cbar.solids.set(alpha=0.7)
        ax_cbar1.xaxis.set_ticks_position("top")
        ax_cbar1.tick_params(direction='out', length=2, pad=0, labelsize=14)
        if rel_conc == True:
            cbar.set_label('% per bin between 0.25-19.11µm (# m⁻²s⁻¹)', fontsize=13, labelpad=-10, y=0.8)
        else:
            cbar.set_label(' Per bin between 0.25-19.11µm (# m⁻²s⁻¹)', fontsize=13, labelpad=-10, y=0.8)
        ax2.set_ylabel('$d_P (µm)$', fontsize=18)
        ax2.set_ylim(0.26417, diameters.diam_mean.max())
        leg1 = ax1.legend(frameon=False, fontsize=18, markerscale=2, loc='best')
        leg1.set_zorder(20)
        ax1.set_zorder(ax2.get_zorder() + 1)
        ax1.patch.set_visible(False)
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
        colors_new_cmap = ['#00008B','#EEEE00','#66CDAA','#EEC900', '#CD8162', '#8B5A00',
                           '#8B2323','#CD919E']


        cmap = mpl.colors.LinearSegmentedColormap.from_list(
            'Custom cmap', colors_new_cmap , len(colors_new_cmap ))
        CS = ax4.contourf(dataframe_15min_mass.index, diameters.diam_mean,
                          np.transpose(dataframe_15min_mass.iloc[:, 0:last_col]),
                        cmap=cmap,alpha=0.85)
        if yaxis_log == True:
            ax4.set_yscale('log')
        p2 = ax4.get_position().get_points().flatten()
        ax_cbar1 = fig.add_axes([p2[0], 0.245, p2[2] - p2[0], 0.006])
        cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
        cbar.solids.set(alpha=0.7)
        ax_cbar1.xaxis.set_ticks_position("top")
        ax_cbar1.tick_params(direction='out', length=2, pad=0, labelsize=14)
        if rel_conc == True:
            cbar.set_label('% per bin between 0.25-19.11µm (μgm⁻²s⁻¹)', fontsize=13, labelpad=-10, y=0.8)
        else:
            cbar.set_label(' Per bin between 0.25-19.11µm (μgm⁻²s⁻¹)', fontsize=13, labelpad=-10, y=0.8)
        ax4.set_ylabel('$d_P (µm)$', fontsize=18)
        ax4.set_ylim(0.26417,diameters.diam_mean.max())
        leg1 = ax3.legend(frameon=False, fontsize=18, markerscale=2, loc='best')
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
        ax3.tick_params(axis='x', labelsize=18)


        fig.text(0.078,0.79,'u$_{*}$ (ms⁻¹)', fontsize=18, rotation=90)
        fig.text(0.065,0.88,'a)', fontsize=18,fontweight='bold')
        fig.text(0.065,0.72,'b)', fontsize=18,fontweight='bold')
        fig.text(0.078,0.643,'z/L', fontsize=18,rotation=90)
        fig.text(0.065,0.57,'c)', fontsize=18,fontweight='bold')
        fig.text(0.078,0.435,'Saltation flux (kgm⁻¹s⁻¹)', fontsize=18,rotation=90)
        fig.text(0.065,0.40,'d)', fontsize=18,fontweight='bold')
        fig.text(0.078,0.285,' Diff. flux (# m⁻²s⁻¹)', fontsize=18,rotation=90)
        fig.text(0.065,0.24,'e)', fontsize=18,fontweight='bold')
        fig.text(0.078,0.12,' Diff. flux (μgm⁻²s⁻¹)', fontsize=18,rotation=90)
        fig.tight_layout()
        fig.set_size_inches(21,23) #29.7
        name ='/fig03_new_frict_vel_zeta_salt_diff_sand_from4thsept_02_19.png'
        fig.savefig(path_folder+name,bbox_inches='tight',dpi=300)

    if fig03==True:
        plot_fig03(u_star_law, zeta_law, Q_avg15min, F_diffusive_nb,
                                                        F_diffusive_mass, sandblasting_eff, diameters, 'log_mean',
                                                        '15min_avg', 2, True, False, path_folder)

    #statistics third figure
    #F_diffusive_nb.Cn[u_star_law.u_star_law>0.15].mean()
    #F_diffusive_mass.Cn_mass[u_star_law.u_star_law>0.15].mean()




    def plot_fig05(u_star_la,sdir_avg15mi,F_diffusive_n,F_diffusive_mas,Q_avg15mi,sandblasting_ef,lower_limit_PSD_bin,common_vals,select_wind_dir,dir_w,name,path_folder):
        #select_wind_dir==True means we want to make the plot considering only one wind direction
        #dir_w=='mhamid'means we consider only wind direction coming from M'hamid'
        #common_vals==True means we consider exactly the same values of F and Q
        
        F_diffusive_mass = copy.deepcopy(F_diffusive_mas)
        F_diffusive_nb = copy.deepcopy(F_diffusive_n)
        # We remove the diffusive_flux values in which total net diffusive flux in mass and number is negative
        F_diffusive_mass.iloc[(np.where(F_diffusive_nb.Cn < 0))[0]] = np.nan
        F_diffusive_mass.iloc[(np.where(F_diffusive_mass.Cn_mass < 0))[0]] = np.nan
        sdir_avg15min = copy.deepcopy(sdir_avg15mi)
        Q_avg15min = copy.deepcopy(Q_avg15mi)
        u_star_law = copy.deepcopy(u_star_la)
        sandblasting_eff = copy.deepcopy(sandblasting_ef)

        #We remove the points in which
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

        if common_vals==True:
            # We remove the diffusive_flux values in which saltation flux is nan
            F_diffusive_mass.iloc[Q_avg15min.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
            Q_avg15min.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
            sandblasting_eff.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan

        if select_wind_dir==False:
            F_diffusive_mass_haboob6=F_diffusive_mass.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
            Q_avg15min_haboob6 = Q_avg15min.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
            sandblasting_eff_haboob6 = sandblasting_eff.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
            sdir_avg15min_haboob6=sdir_avg15min.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
            F_diffusive_mass_haboob4=F_diffusive_mass.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
            Q_avg15min_haboob4 = Q_avg15min.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
            sandblasting_eff_haboob4 = sandblasting_eff.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
            sdir_avg15min_haboob4=sdir_avg15min.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
            u_star_law_haboob6=u_star_law.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
            u_star_law_haboob4=u_star_law.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']

        if select_wind_dir==True:
            if dir_w=='mhamid':
                F_diffusive_mass.loc[(sdir_avg15min.sdir02 < 45) | (sdir_avg15min.sdir02 > 90)] = np.nan
                u_star_law.loc[(sdir_avg15min.sdir02 < 45) | (sdir_avg15min.sdir02 > 90)] = np.nan
                Q_avg15min.loc[(sdir_avg15min.sdir02 < 45) | (sdir_avg15min.sdir02 > 90)] = np.nan
                sandblasting_eff.loc[(sdir_avg15min.sdir02 < 45) | (sdir_avg15min.sdir02 > 90)] = np.nan
                sdir_avg15min.loc[(sdir_avg15min.sdir02 < 45) | (sdir_avg15min.sdir02 > 90)] = np.nan
            else:
                F_diffusive_mass.loc[(sdir_avg15min.sdir02 < 225) | (sdir_avg15min.sdir02 > 270)] = np.nan
                u_star_law.loc[(sdir_avg15min.sdir02 < 225) | (sdir_avg15min.sdir02 > 270)]= np.nan
                Q_avg15min.loc[(sdir_avg15min.sdir02 < 225) | (sdir_avg15min.sdir02 > 270)] = np.nan
                sandblasting_eff.loc[(sdir_avg15min.sdir02 < 225) | (sdir_avg15min.sdir02 > 270)] = np.nan
                sdir_avg15min.loc[(sdir_avg15min.sdir02 < 225) | (sdir_avg15min.sdir02 > 270)]=np.nan


        fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=False, sharey=False,gridspec_kw={'hspace': 0.19})
        #We plot diffusive flux in microg/m²s versus u_star_law
        plt.rc('ytick', labelsize=15)
        plt.rc('xtick', labelsize=15)
        #a = np.array(
        #    [[-6, -1, -0.5,-0.25, -0.08, -0.04, -0.03, -0.02, -0.01, 0, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08,0.25, 0.5, 1, 2]])
        # defining the colormap
        #colors_new_cmap = ["dimgray", "rosybrown", "lightcoral", "brown", "sienna", "bisque", "orange", "gold",
        #                   "darkkhaki",
        #                   "olivedrab", "aquamarine", "steelblue", "blue",
        #                   "mediumpurple", "indigo", "violet", "magenta"]
        #colors_new_cmap = ["lightcoral", "red", "maroon", "chocolate", "darkorange", "orange", "gold", "olive","yellowgreen",
        #                   "chartreuse",
        #                   "darkgreen",  "deepskyblue", "blue",
        #                   "blueviolet", "fuchsia", "thistle"]
        #b = []
        #for i in colors_new_cmap:
        #    b.append(mpl.colors.to_hex(i))

        #cmap = mpl.colors.LinearSegmentedColormap.from_list(
         #   'Custom cmap', b, len(a[0]) - 1)

        # this is to change a color of a predefine colormap pallete
        #cmap = plt.cm.tab20b
        # extracting all colors
        #cmaplist = [cmap(i) for i in range(len(a[0]) - 1)]
        #cmaplist[-1] = 'thistle'
        #cmap = mpl.colors.LinearSegmentedColormap.from_list('Custom cmap', cmaplist, len(a[0]) - 1)

        #norm = mpl.colors.BoundaryNorm(a[0], len(a[0])-1)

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

        ax1.minorticks_on()
        ax1.set_axisbelow(True)
        #sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=zeta_law.zeta_law, cmap=cmap, marker="*",
        #                 s=21, norm=norm, alpha=1, edgecolors='none')
        sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=sdir_avg15min.sdir02, cmap=cmap, norm=norm,marker="*",
                         s=27,alpha=1, edgecolors='none',zorder=10)
        sc = ax1.scatter(u_star_law_haboob4.u_star_law, F_diffusive_mass_haboob4.Cn_mass, c=sdir_avg15min_haboob4.sdir02, cmap=cmap, norm=norm,marker='s', s=27,
                         edgecolors='black',label='Haboob 04/09')
        sc = ax1.scatter(u_star_law_haboob6.u_star_law, F_diffusive_mass_haboob6.Cn_mass, c=sdir_avg15min_haboob6.sdir02, cmap=cmap, norm=norm,marker="^", s=39,
                         edgecolors='black',label='Haboob 06/09')

        legend_elements = [Line2D([0], [0], linestyle='None', marker='s', color='black', label='Haboob 04/09',
                                  markerfacecolor='white', markersize=8),
                           Line2D([0], [0], linestyle='None', marker='^', color='black', label='Haboob 06/09',
                                  markerfacecolor='white', markersize=8)]
        ax1.legend(handles=legend_elements,loc=4)

        #sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=zeta_law.zeta_law, cmap=cmap, norm=norm,marker="*",
        #                 s=21,alpha=1, edgecolors='none',zorder=10)
        # We delete nan values because if not we can't apply linear regression
        # We remove the diffusive_flux values in which total net diffusive flux in mass is negative
        F_diffusive_mass2 = copy.deepcopy(F_diffusive_mass)
        u_star_law2= copy.deepcopy(u_star_law)
        F_diffusive_mass2.iloc[u_star_law2.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
        u_star_law2.iloc[F_diffusive_mass2.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
        F_diffusive_mass2 = F_diffusive_mass2.Cn_mass.dropna()
        u_star_law2 = u_star_law2.u_star_law.dropna()

        fit = np.polyfit(np.log(u_star_law2), np.log(F_diffusive_mass2), 1)
        x=np.linspace(u_star_law2.min(), u_star_law2.max(), 1000000)
        #ax1.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#006400', s=0.6,alpha=0.6,zorder=0)
        # ax1.plot(np.log10(Q_avg15min),fit[1]*np.log10(Q_avg15min)+fit[0], color='brown', linewidth=2)
        print('F vs u* for all u*')
        print(fit)
        x_1 = sm.add_constant(np.log(u_star_law2))
        res1 = sm.OLS(endog=np.log(F_diffusive_mass2), exog=x_1).fit()
        slope=res1.params[0]
        print(res1.summary())
        print(res1.rsquared)
        # regression equations
        #colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']

        #ax1.text(0.011, 0.95, 'F$_{{d}}$=(%.2e)u$_*^{%.2f}$ for all u$_{*}$ (ms⁻¹)' % (np.exp(fit[1]), fit[0]), transform=ax1.transAxes,
        #         color='#006400',
        #         size=12,bbox=dict(facecolor='white', edgecolor='none'),weight='bold')

        # We focus for u*<0.1
        #u_star_law3 = copy.deepcopy(u_star_law2)
        #F_diffusive_mass3 = copy.deepcopy(F_diffusive_mass2)
        #u_star_law3[u_star_law3 > 0.1] = np.nan
        #F_diffusive_mass3[u_star_law3.isna().nonzero()[0]] = np.nan
        #F_diffusive_mass3 = F_diffusive_mass3.dropna()
        #u_star_law3 = u_star_law3.dropna()
        #fit = np.polyfit(np.log(u_star_law3), np.log(F_diffusive_mass3), 1)
        #x=np.linspace(u_star_law3.min(), u_star_law3.max(), 1000000)
        #ax1.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#A020F0', s=0.6,alpha=0.6,zorder=0)
        #print(fit)
        #ax1.text(0.011, 0.74, 'F$_{{d}}$=(%.2e)u$_*^{%.2f}$ for u$_{*}$<0.1ms⁻¹' % (np.exp(fit[1]), fit[0]), transform=ax1.transAxes,
        #         color='#A020F0',
        #         size=12,bbox=dict(facecolor='white', edgecolor='none'),weight='bold')

        # We focus for u*>0.1
        u_star_law2[u_star_law2 < 0.1] = np.nan
        F_diffusive_mass2[u_star_law2.isna().to_numpy().nonzero()[0]] = np.nan
        F_diffusive_mass2 = F_diffusive_mass2.dropna()
        u_star_law2 = u_star_law2.dropna()
        fit = np.polyfit(np.log(u_star_law2), np.log(F_diffusive_mass2), 1)
        x=np.linspace(u_star_law2.min(), u_star_law2.max(), 1000000)
        ax1.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#7EC0EE', s=0.6,alpha=0.6,zorder=0)
        print('F vs u* for u*>0.1m/s')
        print(fit)
        x_1 = sm.add_constant(np.log(u_star_law2))
        res1 = sm.OLS(endog=np.log(F_diffusive_mass2), exog=x_1).fit()
        slope=res1.params[0]
        print(res1.summary())
        ax1.text(0.011, 0.95, 'F=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.1ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0],res1.rsquared), transform=ax1.transAxes,
                 color='#7EC0EE',
                 size=12,bbox=dict(facecolor='white', edgecolor='none'),weight='bold') #0.011, 0.88 'F$_{{d}}$=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.1ms⁻¹'

        # We focus for u*>0.2
        u_star_law2[u_star_law2 < 0.2] = np.nan
        F_diffusive_mass2[u_star_law2.isna().to_numpy().nonzero()[0]] = np.nan
        F_diffusive_mass2 = F_diffusive_mass2.dropna()
        u_star_law2 = u_star_law2.dropna()
        fit = np.polyfit(np.log(u_star_law2), np.log(F_diffusive_mass2), 1)
        x=np.linspace(u_star_law2.min(), u_star_law2.max(), 1000000)
        ax1.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6,alpha=0.6,zorder=0)
        print('F vs u* for u*>0.2m/s')
        print(fit)
        x_1 = sm.add_constant(np.log(u_star_law2))
        res1 = sm.OLS(endog=np.log(F_diffusive_mass2), exog=x_1).fit()
        print(res1.summary())
        ax1.text(0.011, 0.88, 'F=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0],res1.rsquared), transform=ax1.transAxes,
                 color='#EE9A00',
                 size=12,bbox=dict(facecolor='white', edgecolor='none'),weight='bold') #0.011, 0.81,

        ax1.set_xscale('log')
        ax1.set_yscale('log')
        ax1.set_ylabel('Diffusive flux (μgm⁻²s⁻¹)',fontsize=17)
        ax1.set_xlabel('u$_{*}$ (ms⁻¹)',fontsize=17)
        ax1.set_ylim(10 ** (-1), 1 * 10 ** 4)
        #ax1.set_ylim(8 * 10 ** (-4), 1 * 10 ** 4)
        ax1.set_xlim(0.01,1)
        ax1.set_axisbelow(True)
        ax1.yaxis.grid(which='major',color='black', linestyle='dashed')
        ax1.yaxis.grid(which='minor',color='gray', linestyle='dashed')
        ax1.xaxis.grid(which='major',color='black', linestyle='dashed')
        ax1.xaxis.grid(which='minor',color='gray', linestyle='dashed')

        #We plot diffusive flux in microg/m²s versus u_star_law
        ax2.minorticks_on()
        sc=ax2.scatter(u_star_law.u_star_law,Q_avg15min.Q_santri4_bf,c=sdir_avg15min.sdir02,cmap=cmap,marker="*",s=27,norm=norm,alpha=1,edgecolors='none')
        sc = ax2.scatter(u_star_law_haboob4.u_star_law, Q_avg15min_haboob4.Q_santri4_bf, c=sdir_avg15min_haboob4.sdir02, cmap=cmap, norm=norm,marker='s', s=27,
                         edgecolors='black',label='Haboob 04/09')
        sc = ax2.scatter(u_star_law_haboob6.u_star_law, Q_avg15min_haboob6.Q_santri4_bf, c=sdir_avg15min_haboob6.sdir02, cmap=cmap, norm=norm,marker="^", s=39,
                         edgecolors='black',label='Haboob 06/09')

        legend_elements = [Line2D([0], [0], linestyle='None', marker='s', color='black', label='Haboob 04/09',
                                  markerfacecolor='white', markersize=8),
                           Line2D([0], [0], linestyle='None', marker='^', color='black', label='Haboob 06/09',
                                  markerfacecolor='white', markersize=8)]
        ax2.legend(handles=legend_elements,loc=4)

        Q_avg15min2 = copy.deepcopy(Q_avg15min)
        u_star_law4= copy.deepcopy(u_star_law)
        Q_avg15min2.iloc[u_star_law4.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
        u_star_law4.iloc[Q_avg15min2.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
        Q_avg15min2 = Q_avg15min2.Q_santri4_bf.dropna()
        u_star_law4 = u_star_law4.u_star_law.dropna()

        fit = np.polyfit(np.log(u_star_law4), np.log(Q_avg15min2), 1)
        x=np.linspace(u_star_law4.min(), u_star_law4.max(), 1000000)
        #ax2.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#006400', s=0.6,alpha=0.6,zorder=0)
        print('Q vs u* for all u*')
        print(fit)
        x_1 = sm.add_constant(np.log(u_star_law4))
        res1 = sm.OLS(endog=np.log(Q_avg15min2), exog=x_1).fit()
        print(res1.summary())
        # regression equations
        #ax2.text(1.211, 0.95, 'Q=(%.2e)u$_*^{%.2f}$ for all u$_{*}$ (ms⁻¹)' % (np.exp(fit[1]), fit[0]), transform=ax1.transAxes,
        #         color='#006400',
        #         size=12,bbox=dict(facecolor='white', edgecolor='none'),weight='bold')

        # We focus for u*<0.1
        #u_star_law5 = copy.deepcopy(u_star_law4)
        #Q_avg15min3 = copy.deepcopy(Q_avg15min2)
        #u_star_law5[u_star_law5 > 0.1] = np.nan
        #Q_avg15min3[u_star_law5.isna().nonzero()[0]] = np.nan
        #Q_avg15min3 = Q_avg15min3.dropna()
        #u_star_law5 = u_star_law5.dropna()
        #fit = np.polyfit(np.log(u_star_law5), np.log(Q_avg15min3), 1)
        #x=np.linspace(u_star_law5.min(), u_star_law5.max(), 1000000)
        #ax2.scatter(x, x ** fit[0] * np.exp(fit[1]), color='magenta', s=0.6,alpha=0.6,zorder=0)
        #print(fit)
        #ax2.text(1.15, 0.74, 'Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$<0.1ms⁻¹' % (np.exp(fit[1]), fit[0]), transform=ax1.transAxes,
         #        color='magenta',
          #       size=16)

        # We focus for u*>0.1
        u_star_law4[u_star_law4 < 0.1] = np.nan
        Q_avg15min2[u_star_law4.isna().to_numpy().nonzero()[0]] = np.nan
        Q_avg15min2 = Q_avg15min2.dropna()
        u_star_law4 = u_star_law4.dropna()
        fit = np.polyfit(np.log(u_star_law4), np.log(Q_avg15min2), 1)
        x=np.linspace(u_star_law4.min(), u_star_law4.max(), 1000000)
        ax2.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#7EC0EE', s=0.6,alpha=0.6,zorder=0)
        print('Q vs u* for u*>0.1')
        print(fit)
        x_1 = sm.add_constant(np.log(u_star_law4))
        res1 = sm.OLS(endog=np.log(Q_avg15min2), exog=x_1).fit()
        print(res1.summary())
        ax2.text(1.211, 0.95 , 'Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.1ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0],res1.rsquared), transform=ax1.transAxes,
                 color='#7EC0EE',
                 size=12,bbox=dict(facecolor='white', edgecolor='none'),weight='bold') #1.211, 0.88

        # We focus for u*>0.2
        u_star_law4[u_star_law4 < 0.2] = np.nan
        Q_avg15min2[u_star_law4.isna().to_numpy().nonzero()[0]] = np.nan
        Q_avg15min2 = Q_avg15min2.dropna()
        u_star_law4 = u_star_law4.dropna()
        fit = np.polyfit(np.log(u_star_law4), np.log(Q_avg15min2), 1)
        x=np.linspace(u_star_law4.min(), u_star_law4.max(), 1000000)
        ax2.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6,alpha=0.6,zorder=0)
        print('Q vs u* for u*>0.2')
        print(fit)
        x_1 = sm.add_constant(np.log(u_star_law4))
        res1 = sm.OLS(endog=np.log(Q_avg15min2), exog=x_1).fit()
        print(res1.summary())
        ax2.text(1.211, 0.88, 'Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0],res1.rsquared), transform=ax1.transAxes,
                 color='#EE9A00',
                 size=12,bbox=dict(facecolor='white', edgecolor='none'),weight='bold') #1.211, 0.81

        ax2.set_xscale('log')
        ax2.set_yscale('log')
        ax2.set_ylabel('Saltation flux (kgm⁻¹s⁻¹)',fontsize=17)
        ax2.set_xlabel('u$_{*}$ (ms⁻¹)',fontsize=17)
        ax2.set_ylim(1 * 10 ** (-4), 10 ** 0)
        #ax2.set_ylim(1 * 10 ** (-5), 10 ** 0)
        ax2.set_xlim(0.01,1)
        ax2.set_axisbelow(True)
        ax2.yaxis.grid(which='major',color='black', linestyle='dashed')
        ax2.yaxis.grid(which='minor',color='gray', linestyle='dashed')
        ax2.xaxis.grid(which='major',color='black', linestyle='dashed')
        ax2.xaxis.grid(which='minor',color='gray', linestyle='dashed')


        sc = ax3.scatter(u_star_law.u_star_law, sandblasting_eff, c=sdir_avg15min.sdir02, cmap=cmap,marker="*",s=27,norm=norm,alpha=1,edgecolors='none')
        sc = ax3.scatter(u_star_law_haboob4.u_star_law,sandblasting_eff_haboob4, c=sdir_avg15min_haboob4.sdir02, cmap=cmap, norm=norm,marker='s', s=27,
                         edgecolors='black',label='Haboob 04/09')
        sc = ax3.scatter(u_star_law_haboob6.u_star_law, sandblasting_eff_haboob6, c=sdir_avg15min_haboob6.sdir02, cmap=cmap, norm=norm,marker="^", s=39,
                         edgecolors='black',label='Haboob 06/09')

        legend_elements = [Line2D([0], [0], linestyle='None', marker='s', color='black', label='Haboob 04/09',
                                  markerfacecolor='white', markersize=8),
                           Line2D([0], [0], linestyle='None', marker='^', color='black', label='Haboob 06/09',
                                  markerfacecolor='white', markersize=8)]
        ax3.legend(handles=legend_elements,loc=4)
        sandblasting_eff2 = copy.deepcopy(sandblasting_eff)
        u_star_law5 = copy.deepcopy(u_star_law)
        sandblasting_eff2.iloc[u_star_law5.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
        u_star_law5.iloc[sandblasting_eff2[0].isna().to_numpy().nonzero()[0], :] = np.nan
        sandblasting_eff2 = sandblasting_eff2[0].dropna()
        u_star_law5 = u_star_law5.u_star_law.dropna()

        fit = np.polyfit(np.log(u_star_law5), np.log(sandblasting_eff2), 1)
        x = np.linspace(u_star_law5.min(), u_star_law5.max(), 1000000)
        print('F/Q vs u* for all u*')
        print(fit)
        x_1 = sm.add_constant(np.log(u_star_law5))
        res1 = sm.OLS(endog=np.log(sandblasting_eff2), exog=x_1).fit()
        print(res1.summary())
        #ax3.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#006400', s=0.6, alpha=0.6, zorder=0)
        # regression equations
        #ax3.text(0.011, -0.237, 'F/Q=(%.2e)u$_*^{%.2f}$ for all u$_{*}$ (ms⁻¹)' % (np.exp(fit[1]), fit[0]),
        #         transform=ax1.transAxes,
        #         color='#006400',
        #         size=12,bbox=dict(facecolor='white', edgecolor='none'),weight='bold')

        # We focus for u*>0.1
        u_star_law5[u_star_law5 < 0.1] = np.nan
        sandblasting_eff2[u_star_law5.isna().to_numpy().nonzero()[0]] = np.nan
        sandblasting_eff2 = sandblasting_eff2.dropna()
        u_star_law5 = u_star_law5.dropna()
        fit = np.polyfit(np.log(u_star_law5), np.log(sandblasting_eff2), 1)
        x=np.linspace(u_star_law5.min(), u_star_law5.max(), 1000000)
        ax3.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#7EC0EE', s=0.6,alpha=0.6,zorder=0)
        print('F/Q vs u* for u*>0.1m/s')
        print(fit)
        x_1 = sm.add_constant(np.log(u_star_law5))
        res1 = sm.OLS(endog=np.log(sandblasting_eff2), exog=x_1).fit()
        print(res1.summary())
        ax3.text(0.011, -0.237, 'F/Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.1ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0],res1.rsquared), transform=ax1.transAxes,
                 color='#7EC0EE',
                 size=12,bbox=dict(facecolor='white', edgecolor='none'),weight='bold') # 0.011, -0.307

        # We focus for u*>0.2
        u_star_law5[u_star_law5 < 0.2] = np.nan
        sandblasting_eff2[u_star_law5.isna().to_numpy().nonzero()[0]] = np.nan
        sandblasting_eff2 = sandblasting_eff2.dropna()
        u_star_law5 = u_star_law5.dropna()
        fit = np.polyfit(np.log(u_star_law5), np.log(sandblasting_eff2), 1)
        x=np.linspace(u_star_law5.min(), u_star_law5.max(), 1000000)
        ax3.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6,alpha=0.6,zorder=0)
        print('F/Q vs u* for u*>0.2m/s')
        print(fit)
        x_1 = sm.add_constant(np.log(u_star_law5))
        res1 = sm.OLS(endog=np.log(sandblasting_eff2), exog=x_1).fit()
        print(res1.summary())
        ax3.text(0.011, -0.307, 'F/Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0],res1.rsquared), transform=ax1.transAxes,
                 color='#EE9A00',
                 size=12,bbox=dict(facecolor='white', edgecolor='none'),weight='bold')  #0.011, -0.377
        ax3.set_xscale('log')
        ax3.set_yscale('log')
        ax3.set_ylim(10 ** (-8), 10 ** (-2))
        ax3.set_xlim(0.01,1)
        ax3.set_ylabel('F/Q (m⁻¹)', fontsize=17)
        ax3.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
        ax3.set_axisbelow(True)
        ax3.yaxis.grid(which='major',color='black', linestyle='dashed')
        ax3.yaxis.grid(which='minor',color='gray', linestyle='dashed')
        ax3.xaxis.grid(which='major',color='black', linestyle='dashed')
        ax3.xaxis.grid(which='minor',color='gray', linestyle='dashed')
        ax3.minorticks_on()

        sc = ax4.scatter(Q_avg15min.Q_santri4_bf, sandblasting_eff , c=sdir_avg15min.sdir02, cmap=cmap,marker="*",s=27,norm=norm,alpha=1,edgecolors='none') #s=18 and alpha=0.2 //alpha=0.3 and marker='o'
        sc = ax4.scatter(Q_avg15min_haboob4.Q_santri4_bf,sandblasting_eff_haboob4, c=sdir_avg15min_haboob4.sdir02, cmap=cmap, norm=norm,marker='s', s=27,
                         edgecolors='black',label='Haboob 04/09')
        sc = ax4.scatter(Q_avg15min_haboob6.Q_santri4_bf, sandblasting_eff_haboob6, c=sdir_avg15min_haboob6.sdir02, cmap=cmap, norm=norm,marker="^", s=39,
                         edgecolors='black',label='Haboob 06/09')

        legend_elements = [Line2D([0], [0], linestyle='None', marker='s', color='black', label='Haboob 04/09',
                                  markerfacecolor='white', markersize=8),
                           Line2D([0], [0], linestyle='None', marker='^', color='black', label='Haboob 06/09',
                                  markerfacecolor='white', markersize=8)]
        ax4.legend(handles=legend_elements,loc=4)
        sandblasting_eff3 = copy.deepcopy(sandblasting_eff)
        Q_avg15min3 = copy.deepcopy(Q_avg15min)
        sandblasting_eff3.iloc[Q_avg15min3.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
        Q_avg15min3.iloc[sandblasting_eff3[0].isna().to_numpy().nonzero()[0], :] = np.nan
        sandblasting_eff3 = sandblasting_eff3[0].dropna()
        Q_avg15min3 = Q_avg15min3.Q_santri4_bf.dropna()

        fit = np.polyfit(np.log(Q_avg15min3), np.log(sandblasting_eff3), 1)
        print('F/Q vs Q for all u*')
        print(fit)
        x_1 = sm.add_constant(np.log(Q_avg15min3))
        res1 = sm.OLS(endog=np.log(sandblasting_eff3), exog=x_1).fit()
        print(res1.summary())
        x = np.linspace(Q_avg15min3.min(), Q_avg15min3.max(), 1000000)
        #ax4.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#006400', s=0.6, alpha=0.6, zorder=0)
        # regression equations
        #ax4.text(1.211, -0.240, 'F/Q=(%.2e)Q$^{%.2f}$ for all u$_{*}$ (ms⁻¹)' % (np.exp(fit[1]), fit[0]),
        #         transform=ax1.transAxes,
        #         color='#006400',
        #         size=12,bbox=dict(facecolor='white', edgecolor='none'),weight='bold')

        # We focus for u*>0.1
        sandblasting_eff4 = copy.deepcopy(sandblasting_eff)
        Q_avg15min4 = copy.deepcopy(Q_avg15min)
        sandblasting_eff4.iloc[Q_avg15min4.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
        Q_avg15min4.iloc[sandblasting_eff4[0].isna().to_numpy().nonzero()[0], :] = np.nan
        sandblasting_eff4[u_star_law.u_star_law<0.1] = np.nan
        Q_avg15min4[u_star_law.u_star_law < 0.1] = np.nan

        sandblasting_eff4 = sandblasting_eff4[0].dropna()
        Q_avg15min4 = Q_avg15min4.Q_santri4_bf.dropna()

        fit = np.polyfit(np.log(Q_avg15min4), np.log(sandblasting_eff4), 1)
        print('F/Q vs Q for u*>0.1m/s')
        print(fit)
        x_1 = sm.add_constant(np.log(Q_avg15min4))
        res1 = sm.OLS(endog=np.log(sandblasting_eff4), exog=x_1).fit()
        print(res1.summary())
        x = np.linspace(Q_avg15min4.min(), Q_avg15min4.max(), 1000000)
        ax4.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#7EC0EE', s=0.6, alpha=0.6, zorder=0)
        # regression equations
        ax4.text(1.211, -0.240, 'F/Q=(%.2e)Q$^{%.2f}$ for u$_{*}$>0.1ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0],res1.rsquared),
                 transform=ax1.transAxes,
                 color='#7EC0EE',
                 size=12,bbox=dict(facecolor='white', edgecolor='none'),weight='bold') #1.211, -0.310

        # We focus for u*>0.2
        sandblasting_eff5 = copy.deepcopy(sandblasting_eff)
        Q_avg15min5 = copy.deepcopy(Q_avg15min)
        sandblasting_eff5.iloc[Q_avg15min5.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
        Q_avg15min5.iloc[sandblasting_eff5[0].isna().to_numpy().nonzero()[0], :] = np.nan
        sandblasting_eff5[u_star_law.u_star_law < 0.2] = np.nan
        Q_avg15min5[u_star_law.u_star_law < 0.2] = np.nan

        sandblasting_eff5 = sandblasting_eff5[0].dropna()
        Q_avg15min5 = Q_avg15min5.Q_santri4_bf.dropna()

        fit = np.polyfit(np.log(Q_avg15min5), np.log(sandblasting_eff5), 1)
        print('F/Q vs Q for u*>0.2m/s')
        print(fit)
        x_1 = sm.add_constant(np.log(Q_avg15min5))
        res1 = sm.OLS(endog=np.log(sandblasting_eff5), exog=x_1).fit()
        print(res1.summary())
        x = np.linspace(Q_avg15min5.min(), Q_avg15min5.max(), 1000000)
        ax4.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
        # regression equations
        ax4.text(1.211, -0.310, 'F/Q=(%.2e)Q$^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0],res1.rsquared),
                 transform=ax1.transAxes,
                 color='#EE9A00',
                 size=12, bbox=dict(facecolor='white', edgecolor='none'),weight='bold') #1.211, -0.380

        ax4.set_xscale('log')
        ax4.set_yscale('log')
        ax4.set_ylim(10 ** (-8), 10 ** (-2))
        #ax4.set_xlim(10 ** (-7), 10 ** (0))
        ax4.set_xlim(10 ** (-4), 10 ** (0))
        ax4.set_ylabel('F/Q (m⁻¹)', fontsize=17)
        ax4.set_xlabel('Q (kgm⁻¹s⁻¹)', fontsize=17)
        ax4.set_axisbelow(True)
        ax4.yaxis.grid(which='major',color='black', linestyle='dashed')
        ax4.yaxis.grid(which='minor',color='gray', linestyle='dashed')
        ax4.xaxis.grid(which='major',color='black', linestyle='dashed')
        ax4.xaxis.grid(which='minor',color='gray', linestyle='dashed')
        ax4.minorticks_on()

        # Adding the colorbar
        cbaxes = fig2.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig2.colorbar(sc,cax=cbaxes, ticks=a,orientation = 'horizontal')
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        #axcb.mappable.set_clim(-6,2)
        axcb.set_label('Wind direction 2m (°)', fontsize=17, labelpad=-44)
        fig2.text(0.07,0.865,'a)', fontsize=18,fontweight='bold')
        fig2.text(0.49,0.865,'b)', fontsize=18,fontweight='bold')
        fig2.text(0.07,0.465,'c)', fontsize=18,fontweight='bold')
        fig2.text(0.49,0.465,'d)', fontsize=18,fontweight='bold')
        fig2.tight_layout()
        fig2.set_size_inches(18, 12)
        fig2.savefig(path_folder + '/'+ name, bbox_inches='tight',dpi=300)

        #plt.xlim(0.1,1)
        #x=np.arange(0.1,1,0.001)
        #y0=10**5*x**3
        #y1=10**5*x**4
        #y5=10**5*x**5
        #y2=10**4*x**3
        #y3=10**4*x**4
        #y4=5*10**4*x**4
        #y5=10**5*x**5
        #x1=np.arange(0.01,0.1,0.001)
        #y6=3*10**3*x1**3

        #plt.plot(x,y0,label='F~10⁵u*³')
        #plt.plot(x,y1,label='F~10⁵u*⁴')
        #plt.plot(x,y5,label='F~10⁵u*⁵')
        #plt.plot(x,y2,label='F~10⁴u*³')
        #plt.plot(x,y3,label='F~10⁴u*⁴')
        #plt.plot(x,y4,label='F~5*10⁴u*⁴')
        #plt.plot(x1,y6,label='F~3*10³u*³')
        #plt.legend(fontsize=18)
    if fig05==True:
        plot_fig05(u_star_law,sdir_avg15min,F_diffusive_nb,F_diffusive_mass,Q_avg15min,sandblasting_eff,lower_limit_PSD_bin,True,False,'','diff_salt_sand_vs_fric_sdir_from4thsept_02_19_commonF_Q_netFpositive_allbinspos_integrating4int.png',path_folder)
        plot_fig05(u_star_law, sdir_avg15min,F_diffusive_nb,F_diffusive_mass, Q_avg15min, sandblasting_eff,lower_limit_PSD_bin, False, False, '',
                   'diff_salt_sand_vs_fric_sdir_from4thsept_02_19_new_colorbar_final_new.png', path_folder)

        plot_fig05(u_star_law,sdir_avg15min,F_diffusive_nb,F_diffusive_mass,Q_avg15min,sandblasting_eff,lower_limit_PSD_bin,True,True,'mhamid','diff_salt_sand_vs_fric_sdir_from4thsept_02_19_new_colorbar_final_wind_45_90_common.png',path_folder)
        plot_fig05(u_star_law,sdir_avg15min,F_diffusive_nb,F_diffusive_mass,Q_avg15min,sandblasting_eff,lower_limit_PSD_bin,True,True,'desert','diff_salt_sand_vs_fric_sdir_from4thsept_02_19_new_colorbar_final_wind_225_270_common.png',path_folder)



    def plot_fig05_egu(u_star_law,zeta_law,F_diffusive_mas,Q_avg15min,sandblasting_eff,path_folder):
        F_diffusive_mass = copy.deepcopy(F_diffusive_mas)
        # We remove the diffusive_flux values in which total net diffusive flux in mass and number is negative
        F_diffusive_mass.iloc[(np.where(F_diffusive_nb.Cn < 0))[0]] = np.nan
        F_diffusive_mass.iloc[(np.where(F_diffusive_mass.Cn_mass < 0))[0]] = np.nan

        fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=False, sharey=False,gridspec_kw={'hspace': 0.19})
        #We plot diffusive flux in microg/m²s versus u_star_law
        plt.rc('ytick', labelsize=15)
        plt.rc('xtick', labelsize=15)
        a = np.array(
            [[-6, -1, -0.5,-0.25, -0.08, -0.04, -0.03, -0.02, -0.01, 0, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08,0.25, 0.5, 1, 2]])
        # defining the colormap
        #colors_new_cmap = ["dimgray", "rosybrown", "lightcoral", "brown", "sienna", "bisque", "orange", "gold",
        #                   "darkkhaki",
        #                   "olivedrab", "aquamarine", "steelblue", "blue",
        #                   "mediumpurple", "indigo", "violet", "magenta"]
        #colors_new_cmap = ["lightcoral", "red", "maroon", "chocolate", "darkorange", "orange", "gold", "olive","yellowgreen",
        #                   "chartreuse",
        #                   "darkgreen",  "deepskyblue", "blue",
        #                   "blueviolet", "fuchsia", "thistle"]
        #b = []
        #for i in colors_new_cmap:
        #    b.append(mpl.colors.to_hex(i))

        #cmap = mpl.colors.LinearSegmentedColormap.from_list(
         #   'Custom cmap', b, len(a[0]) - 1)

        # this is to change a color of a predefine colormap pallete
        cmap = plt.cm.tab20b
        # extracting all colors
        cmaplist = [cmap(i) for i in range(len(a[0]) - 1)]
        cmaplist[-1] = 'thistle'
        cmap = mpl.colors.LinearSegmentedColormap.from_list('Custom cmap', cmaplist, len(a[0]) - 1)

        norm = mpl.colors.BoundaryNorm(a[0], len(a[0])-1)
        ax1.minorticks_on()

        #sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=zeta_law.zeta_law, cmap=cmap, marker="*",
        #                 s=21, norm=norm, alpha=1, edgecolors='none')

        sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=zeta_law.zeta_law, cmap=cmap, norm=norm,marker="*",
                         s=21,alpha=1, edgecolors='none',zorder=10)
        # We delete nan values because if not we can't apply linear regression
        # We remove the diffusive_flux values in which total net diffusive flux in mass is negative
        F_diffusive_mass2 = copy.deepcopy(F_diffusive_mass)
        u_star_law2= copy.deepcopy(u_star_law)
        F_diffusive_mass2.iloc[u_star_law2.u_star_law.isna().nonzero()[0], :] = np.nan
        u_star_law2.iloc[F_diffusive_mass2.Cn_mass.isna().nonzero()[0], :] = np.nan
        F_diffusive_mass2 = F_diffusive_mass2.Cn_mass.dropna()
        u_star_law2 = u_star_law2.u_star_law.dropna()

        fit = np.polyfit(np.log(u_star_law2), np.log(F_diffusive_mass2), 1)
        x=np.linspace(u_star_law2.min(), u_star_law2.max(), 1000000)
        ax1.scatter(x, x ** fit[0] * np.exp(fit[1]), color='green', s=0.6,alpha=0.6,zorder=0)
        # ax1.plot(np.log10(Q_avg15min),fit[1]*np.log10(Q_avg15min)+fit[0], color='brown', linewidth=2)
        print(fit)
        # regression equations
        ax1.text(0.011, 0.9, 'F$_{{d}}$=(%.2e)u$_*^{%.2f}$' % (np.exp(fit[1]), fit[0]), transform=ax1.transAxes,
                 color='green',
                 size=20)


        ax1.set_xscale('log')
        ax1.set_yscale('log')
        ax1.set_ylabel('Diffusive flux (μgm⁻²s⁻¹)',fontsize=20)
        ax1.set_xlabel('u$_{*}$ (ms⁻¹)',fontsize=20)
        ax1.set_ylim(8 * 10 ** (-4), 1 * 10 ** 4)
        ax1.set_xlim(0.01,1)
        ax1.set_axisbelow(True)
        ax1.yaxis.grid(which='major',color='black', linestyle='dashed')
        ax1.yaxis.grid(which='minor',color='gray', linestyle='dashed')
        ax1.xaxis.grid(which='major',color='black', linestyle='dashed')
        ax1.xaxis.grid(which='minor',color='gray', linestyle='dashed')

        #We plot diffusive flux in microg/m²s versus u_star_law
        ax2.minorticks_on()
        sc=ax2.scatter(u_star_law.u_star_law,Q_avg15min.Q_santri4_bf,c=zeta_law.zeta_law,cmap=cmap,marker="*",s=21,norm=norm,alpha=1,edgecolors='none')

        Q_avg15min2 = copy.deepcopy(Q_avg15min)
        u_star_law4= copy.deepcopy(u_star_law)
        Q_avg15min2.iloc[u_star_law4.u_star_law.isna().nonzero()[0], :] = np.nan
        u_star_law4.iloc[Q_avg15min2.Q_santri4_bf.isna().nonzero()[0], :] = np.nan
        Q_avg15min2 = Q_avg15min2.Q_santri4_bf.dropna()
        u_star_law4 = u_star_law4.u_star_law.dropna()

        fit = np.polyfit(np.log(u_star_law4), np.log(Q_avg15min2), 1)
        x=np.linspace(u_star_law4.min(), u_star_law4.max(), 1000000)
        ax2.scatter(x, x ** fit[0] * np.exp(fit[1]), color='green', s=0.6,alpha=0.6,zorder=0)
        # regression equations
        ax2.text(1.23, 0.9, 'Q=(%.2e)u$_*^{%.2f}$' % (np.exp(fit[1]), fit[0]), transform=ax1.transAxes,
                 color='green',
                 size=20)

        ax2.set_xscale('log')
        ax2.set_yscale('log')
        ax2.set_ylabel('Saltation flux (kgm⁻¹s⁻¹)',fontsize=20)
        ax2.set_xlabel('u$_{*}$ (ms⁻¹)',fontsize=20)
        ax2.set_ylim(1 * 10 ** (-7), 10 ** 0)
        ax2.set_xlim(0.01,1)
        ax2.set_axisbelow(True)
        ax2.yaxis.grid(which='major',color='black', linestyle='dashed')
        ax2.yaxis.grid(which='minor',color='gray', linestyle='dashed')
        ax2.xaxis.grid(which='major',color='black', linestyle='dashed')
        ax2.xaxis.grid(which='minor',color='gray', linestyle='dashed')


        sc = ax3.scatter(u_star_law.u_star_law, sandblasting_eff, c=zeta_law.zeta_law, cmap=cmap,marker="*",s=21,norm=norm,alpha=1,edgecolors='none')
        ax3.set_xscale('log')
        ax3.set_yscale('log')
        ax3.set_ylim(10 ** (-8), 10 ** (-2))
        ax3.set_xlim(0.01,1)
        ax3.set_ylabel('F/Q (m⁻¹)', fontsize=20)
        ax3.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=20)
        ax3.set_axisbelow(True)
        ax3.yaxis.grid(which='major',color='black', linestyle='dashed')
        ax3.yaxis.grid(which='minor',color='gray', linestyle='dashed')
        ax3.xaxis.grid(which='major',color='black', linestyle='dashed')
        ax3.xaxis.grid(which='minor',color='gray', linestyle='dashed')
        ax3.minorticks_on()

        sc = plt.scatter(Q_avg15min.Q_santri4_bf, sandblasting_eff , c=zeta_law.zeta_law, cmap=cmap,marker="*",s=21,norm=norm,alpha=1,edgecolors='none') #s=18 and alpha=0.2 //alpha=0.3 and marker='o'
        ax4.set_xscale('log')
        ax4.set_yscale('log')
        ax4.set_ylim(10 ** (-8), 10 ** (-2))
        ax4.set_xlim(10 ** (-7), 10 ** (0))
        ax4.set_ylabel('F/Q (m⁻¹)', fontsize=20)
        ax4.set_xlabel('Q (kgm⁻¹s⁻¹)', fontsize=20)
        ax4.set_axisbelow(True)
        ax4.yaxis.grid(which='major',color='black', linestyle='dashed')
        ax4.yaxis.grid(which='minor',color='gray', linestyle='dashed')
        ax4.xaxis.grid(which='major',color='black', linestyle='dashed')
        ax4.xaxis.grid(which='minor',color='gray', linestyle='dashed')
        ax4.minorticks_on()

        # Adding the colorbar
        cbaxes = fig2.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig2.colorbar(sc,cax=cbaxes, ticks=a,orientation = 'horizontal')
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        #axcb.mappable.set_clim(-6,2)
        axcb.set_label('z/L', fontsize=17, labelpad=-44)
        fig2.text(0.07,0.865,'a)', fontsize=18,fontweight='bold')
        fig2.text(0.49,0.865,'b)', fontsize=18,fontweight='bold')
        fig2.text(0.07,0.465,'c)', fontsize=18,fontweight='bold')
        fig2.text(0.49,0.465,'d)', fontsize=18,fontweight='bold')
        fig2.tight_layout()
        fig2.set_size_inches(18, 12)
        name = '/egu_diff_salt_sand_vs_fric_zeta_from4thsept_02_19_new_colorbar_final.png'
        fig2.savefig(path_folder + name, bbox_inches='tight',dpi=600)

        #plt.xlim(0.1,1)
        #x=np.arange(0.1,1,0.001)
        #y0=10**5*x**3
        #y1=10**5*x**4
        #y5=10**5*x**5
        #y2=10**4*x**3
        #y3=10**4*x**4
        #y4=5*10**4*x**4
        #y5=10**5*x**5
        #x1=np.arange(0.01,0.1,0.001)
        #y6=3*10**3*x1**3

        #plt.plot(x,y0,label='F~10⁵u*³')
        #plt.plot(x,y1,label='F~10⁵u*⁴')
        #plt.plot(x,y5,label='F~10⁵u*⁵')
        #plt.plot(x,y2,label='F~10⁴u*³')
        #plt.plot(x,y3,label='F~10⁴u*⁴')
        #plt.plot(x,y4,label='F~5*10⁴u*⁴')
        #plt.plot(x1,y6,label='F~3*10³u*³')
        #plt.legend(fontsize=18)

    plot_fig05_egu(u_star_law,zeta_law,F_diffusive_mass,Q_avg15min,sandblasting_eff,path_folder)




    def plot_extra(u_star_law, sandblasting_eff,Q_avg15min,F_diffusive_mass, zeta_law):
        fig2, (ax2,ax3,ax1) = plt.subplots(nrows=3, ncols=1, sharex=True, sharey=False,
                                                      gridspec_kw={'hspace': 0.28})
        plt.rc('ytick', labelsize=15)
        plt.rc('xtick', labelsize=15)
        ax2.plot(Q_avg15min.Q_santri4_bf, color='lightgrey')
        ax2.scatter(Q_avg15min.index, Q_avg15min.Q_santri4_bf,s=3, color='magenta',zorder=7)
        sc=ax2.scatter(Q_avg15min.index, Q_avg15min.Q_santri4_bf, c=u_star_law.u_star_law, cmap='jet', s=5,zorder=10)
        dateFmt = md.DateFormatter('%d%b')
        xlocator = md.DayLocator(interval=1)
        hours = md.DayLocator(interval=2)  # mark every day at 00min
        ax2.grid(b=True, which='major', color='k', linestyle='-')
        ax2.grid(b=True, which='minor', color='grey', linestyle='--')
        ax2.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index) - 1])
        ax2.set_ylabel('u* (ms⁻¹)', fontsize=15)
        ax2.set_yscale('log')
        ax2.xaxis.set_major_formatter(dateFmt)
        ax2.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
        ax2.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
        # Adding the colorbar
        cbaxes = fig2.add_axes([0.15, 0.904, 0.72, 0.01])
        axcb = fig2.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.ax.tick_params(labelsize=12)
        axcb.set_label('Q', fontsize=15, labelpad=-44)

        ax3.plot(Q_avg15min.Q_santri4_bf, color='lightgrey')
        ax3.scatter(Q_avg15min.index, Q_avg15min.Q_santri4_bf,s=5, color='lightgrey')
        a = np.array(
            [[-6, -1, -0.5,-0.25, -0.08, -0.04, -0.03, -0.02, -0.01, 0, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08,0.25, 0.5, 1, 2]])
        # this is to change a color of a predefine colormap pallete
        cmap = plt.cm.tab20b
        # extracting all colors
        cmaplist = [cmap(i) for i in range(len(a[0]) - 1)]
        cmaplist[-1] = 'thistle'
        cmap = mpl.colors.LinearSegmentedColormap.from_list('Custom cmap', cmaplist, len(a[0]) - 1)

        norm = mpl.colors.BoundaryNorm(a[0], len(a[0])-1)
        sc=ax3.scatter(Q_avg15min.index, Q_avg15min.Q_santri4_bf, c=zeta_law.zeta_law, cmap=cmap,norm=norm, s=5,zorder=10)
        dateFmt = md.DateFormatter('%d%b')
        xlocator = md.DayLocator(interval=1)
        hours = md.DayLocator(interval=2)  # mark every day at 00min
        ax3.grid(b=True, which='major', color='k', linestyle='-')
        ax3.grid(b=True, which='minor', color='grey', linestyle='--')
        ax3.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index) - 1])
        ax3.set_ylabel('Q', fontsize=15)
        ax3.set_yscale('log')
        ax3.xaxis.set_major_formatter(dateFmt)
        ax3.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
        ax3.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
        # Adding the colorbar
        cbaxes = fig2.add_axes([0.15, 0.627, 0.72, 0.01])
        axcb = fig2.colorbar(sc, cax=cbaxes,ticks=a, orientation='horizontal')
        axcb.ax.tick_params(labelsize=12)
        axcb.set_label('z/L', fontsize=15, labelpad=-44)

        ax1.plot(zeta_law.zeta_law, color='black')
        ax1.scatter(zeta_law.index, zeta_law.zeta_law,s=5, color='black')
        #sc=ax1.scatter(u_star_law.index, u_star_law.u_star_law, c=Q_avg15min.Q_santri4_bf, cmap='jet', norm=mpl.colors.LogNorm(),s=5,zorder=10)
        dateFmt = md.DateFormatter('%d%b')
        xlocator = md.DayLocator(interval=1)
        hours = md.DayLocator(interval=2)  # mark every day at 00min
        ax1.grid(b=True, which='major', color='k', linestyle='-')
        ax1.grid(b=True, which='minor', color='grey', linestyle='--')
        ax1.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index) - 1])
        ax1.set_ylabel('z/L', fontsize=15)
        ax1.xaxis.set_major_formatter(dateFmt)
        ax1.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
        ax1.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
        fig2.tight_layout()
        fig2.set_size_inches(18, 12)
        name = '/extra_fig_saltation_stability.png'
        fig2.savefig(path_folder + name, bbox_inches='tight', dpi=600)


    def plot_fig04(u_star_law, sandblasting_eff,Q_avg15min,F_diffusive_mass):
        fig2, (ax2,ax3,ax1) = plt.subplots(nrows=3, ncols=1, sharex=True, sharey=False,
                                                      gridspec_kw={'hspace': 0.28})
        plt.rc('ytick', labelsize=15)
        plt.rc('xtick', labelsize=15)
        ax2.plot(u_star_law.u_star_law, color='lightgrey')
        ax2.scatter(u_star_law.index, u_star_law.u_star_law,s=5, color='lightgrey')
        sc=ax2.scatter(u_star_law.index, u_star_law.u_star_law, c=sandblasting_eff[0], cmap='jet', norm=mpl.colors.LogNorm(),s=5,zorder=10)
        dateFmt = md.DateFormatter('%d%b')
        xlocator = md.DayLocator(interval=1)
        hours = md.DayLocator(interval=2)  # mark every day at 00min
        ax2.grid(b=True, which='major', color='k', linestyle='-')
        ax2.grid(b=True, which='minor', color='grey', linestyle='--')
        ax2.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index) - 1])
        ax2.set_ylabel('u$_{*}$ (ms⁻¹)', fontsize=15)
        ax2.minorticks_on()
        ax2.xaxis.set_major_formatter(dateFmt)
        ax2.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
        ax2.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
        # Adding the colorbar
        cbaxes = fig2.add_axes([0.15, 0.904, 0.72, 0.01])
        axcb = fig2.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.ax.tick_params(labelsize=12)
        axcb.set_label('F/Q (m⁻¹)', fontsize=15, labelpad=-44)

        ax3.plot(u_star_law.u_star_law, color='lightgrey')
        ax3.scatter(u_star_law.index, u_star_law.u_star_law,s=5, color='lightgrey')
        sc=ax3.scatter(u_star_law.index, u_star_law.u_star_law, c=F_diffusive_mass.Cn_mass, cmap='jet', norm=mpl.colors.LogNorm(),s=5,zorder=10)
        dateFmt = md.DateFormatter('%d%b')
        xlocator = md.DayLocator(interval=1)
        hours = md.DayLocator(interval=2)  # mark every day at 00min
        ax3.grid(b=True, which='major', color='k', linestyle='-')
        ax3.grid(b=True, which='minor', color='grey', linestyle='--')
        ax3.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index) - 1])
        ax3.set_ylabel('u$_{*}$ (ms⁻¹)', fontsize=15)
        ax3.minorticks_on()
        ax3.xaxis.set_major_formatter(dateFmt)
        ax3.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
        ax3.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
        # Adding the colorbar
        cbaxes = fig2.add_axes([0.15, 0.627, 0.72, 0.01])
        axcb = fig2.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.ax.tick_params(labelsize=12)
        axcb.set_label('F (μgm⁻²s⁻¹)', fontsize=15, labelpad=-44)

        ax1.plot(u_star_law.u_star_law, color='lightgrey')
        ax1.scatter(u_star_law.index, u_star_law.u_star_law,s=5, color='lightgrey')
        sc=ax1.scatter(u_star_law.index, u_star_law.u_star_law, c=Q_avg15min.Q_santri4_bf, cmap='jet', norm=mpl.colors.LogNorm(),s=5,zorder=10)
        dateFmt = md.DateFormatter('%d%b')
        xlocator = md.DayLocator(interval=1)
        hours = md.DayLocator(interval=2)  # mark every day at 00min
        ax1.grid(b=True, which='major', color='k', linestyle='-')
        ax1.grid(b=True, which='minor', color='grey', linestyle='--')
        ax1.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index) - 1])
        ax1.set_ylabel('u$_{*}$ (ms⁻¹)', fontsize=15)
        ax1.minorticks_on()
        ax1.xaxis.set_major_formatter(dateFmt)
        ax1.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
        ax1.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
        # Adding the colorbar
        cbaxes = fig2.add_axes([0.15, 0.35, 0.72, 0.01])
        axcb = fig2.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.ax.tick_params(labelsize=12)
        axcb.set_label('Q (kgm⁻¹s⁻¹)', fontsize=15, labelpad=-44)
        fig2.text(0.07,0.9,'a)', fontsize=18,fontweight='bold')
        fig2.text(0.07,0.624,'b)', fontsize=18,fontweight='bold')
        fig2.text(0.07,0.345,'c)', fontsize=18,fontweight='bold')

        fig2.tight_layout()
        fig2.set_size_inches(18, 12)
        name = '/u_star_F_Q_FQ.png'
        fig2.savefig(path_folder + name, bbox_inches='tight', dpi=600)

    if fig04==True:
        plot_fig04(u_star_law, sandblasting_eff, Q_avg15min, F_diffusive_mass)



    def plot_fig02appendix(zeta_law, u_star_law, psd_dataframe_lower, psd_dataframe_lower_mass, psd_dataframe_upper,
                             psd_dataframe_upper_mass, path_folder):

        def calculations_PM(psd_dataframe_lowe,psd_dataframe_lower_mas):
            # We calculate the total number particle concentrations
            psd_dataframe_lower = copy.deepcopy(psd_dataframe_lowe)
            psd_dataframe_lower_mass=copy.deepcopy(psd_dataframe_lower_mas)

            #We want to remove the anthropogenic mode so we start in 0.42170microns to calculate the PM
            psd_dataframe_lower['Cn_0.2_1'] = psd_dataframe_lower.iloc[:, 10:22].sum(axis=1)
            psd_dataframe_lower_mass['Cn_mass_0.2_1'] = psd_dataframe_lower_mass.iloc[:, 10:22].sum(axis=1)

            psd_dataframe_lower['Cn_0.2_2.5'] = psd_dataframe_lower.iloc[:, 10:35].sum(axis=1)
            psd_dataframe_lower_mass['Cn_mass_0.2_2.5'] = psd_dataframe_lower_mass.iloc[:, 10:35].sum(axis=1)

            psd_dataframe_lower['Cn_0.2_10'] = psd_dataframe_lower.iloc[:, 10:54].sum(axis=1)
            psd_dataframe_lower_mass['Cn_mass_0.2_10'] = psd_dataframe_lower_mass.iloc[:, 10:54].sum(axis=1)

            psd_dataframe_lower['Ratio_2.5_1'] = psd_dataframe_lower['Cn_0.2_2.5'] / psd_dataframe_lower['Cn_0.2_1']
            psd_dataframe_lower_mass['Ratio_2.5_1'] = psd_dataframe_lower_mass['Cn_mass_0.2_2.5'] / psd_dataframe_lower_mass[
                'Cn_mass_0.2_1']

            psd_dataframe_lower['Ratio_10_2.5'] = psd_dataframe_lower['Cn_0.2_10'] / psd_dataframe_lower['Cn_0.2_2.5']
            psd_dataframe_lower_mass['Ratio_10_2.5'] = psd_dataframe_lower_mass['Cn_mass_0.2_10'] / psd_dataframe_lower_mass[
                'Cn_mass_0.2_2.5']

            psd_dataframe_lower['Ratio_tot_10'] = psd_dataframe_lower['Cn'] / psd_dataframe_lower['Cn_0.2_10']
            psd_dataframe_lower_mass['Ratio_tot_10'] = psd_dataframe_lower_mass['Cn_mass'] / psd_dataframe_lower_mass[
                'Cn_mass_0.2_10']
            return psd_dataframe_lower, psd_dataframe_lower_mass

        psd_dataframe_lower, psd_dataframe_lower_mass=calculations_PM(psd_dataframe_lower,psd_dataframe_lower_mass)
        psd_dataframe_upper, psd_dataframe_upper_mass=calculations_PM(psd_dataframe_upper,psd_dataframe_upper_mass)
        #F_diffusive_nb, F_diffusive_mass = calculations_PM(F_diffusive_nb, F_diffusive_mass)


        fig = plt.figure()
        spec = plt.GridSpec(ncols=8, nrows=5, height_ratios=[1, 0.12, 0.35, 0.35, 0.35],
                            width_ratios=[0.4, 0.4, 0.15, 0.4, 0.4, 0.15, 0.4, 0.4], wspace=0.01,
                            hspace=0.1)  # 6 columns evenly divides both 2 & 3
        all_axes = []
        for i in range(40):
            if i == 0:
                ax1 = fig.add_subplot(spec[i, 0:2])  # row 0 with axes spanning 2 cols on evens
                ax2 = fig.add_subplot(spec[i, 3:5])
                ax3 = fig.add_subplot(spec[i, 6:8])
            elif i == 17:
                ax1 = fig.add_subplot(spec[2, 0:7])  # row 0 with axes spanning 2 cols on evens
                ax2 = []
                ax3 = []
            elif i == 24:
                ax1 = fig.add_subplot(spec[3, 0:7])  # row 0 with axes spanning 2 cols on evens
                ax2 = []
                ax3 = []
            elif i == 31:
                ax1 = fig.add_subplot(spec[4, 0:7])  # row 0 with axes spanning 2 cols on evens
                ax2 = []
                ax3 = []
            else:
                continue
            all_axes = all_axes + [ax1] + [ax2] + [ax3]

            # Hide shared x-tick labels

        plt.setp(all_axes[3].get_xticklabels(), visible=False)
        plt.setp(all_axes[6].get_xticklabels(), visible=False)
        a = np.linspace(2.5, 22.5, 11)
        colors_new_cmap = ["salmon", "red", "maroon", "orange", "yellow",
                           "chartreuse", "deepskyblue",
                           "blueviolet", "fuchsia", "thistle"]
        b = []
        for i in colors_new_cmap:
            b.append(mpl.colors.to_hex(i))

        cmap = mpl.colors.LinearSegmentedColormap.from_list(
            'Custom cmap', b, len(a) - 1)

        norm = mpl.colors.BoundaryNorm(a, len(a) - 1)

        ax1 = all_axes[0]
        ax1.set_axisbelow(True)
        ax1.yaxis.grid(color='gray', linestyle='dashed')
        ax1.xaxis.grid(color='gray', linestyle='dashed')
        ax1.minorticks_on()
        sc = ax1.scatter(zeta_law.zeta_law, u_star_law.u_star_law, c=psd_dataframe_lower_mass['Ratio_2.5_1'], cmap=cmap,
                         norm=norm, s=10,
                         alpha=0.25, label='Lower Fidas')
        ax1.set_xlabel('z/L', fontsize=18)
        ax1.set_ylabel('u* (ms⁻¹)', fontsize=18)
        leg = ax1.legend(fontsize=20, handlelength=0, handletextpad=0, fancybox=False, frameon=True)
        for item in leg.legendHandles:
            item.set_visible(False)
        ax1.tick_params(axis='both', labelsize=18)
        cbaxes = fig.add_axes([0.127, 0.91, 0.22, 0.01])
        axcb = fig.colorbar(sc, cax=cbaxes, orientation='horizontal', ticks=a)
        axcb.solids.set(alpha=1)
        axcb.set_label('Ratio PM2.5/PM1', fontsize=15, labelpad=-44)
        axcb.ax.tick_params(labelsize=12)

        ax2 = all_axes[1]
        ax2.set_axisbelow(True)
        ax2.yaxis.grid(color='gray', linestyle='dashed')
        ax2.xaxis.grid(color='gray', linestyle='dashed')
        ax2.minorticks_on()
        sc = ax2.scatter(zeta_law.zeta_law, u_star_law.u_star_law, c=psd_dataframe_lower_mass['Ratio_10_2.5'], cmap=cmap,
                         norm=norm, s=10,
                         alpha=0.25, label='Lower Fidas')
        ax2.set_xlabel('z/L', fontsize=18)
        ax2.set_ylabel('u* (ms⁻¹)', fontsize=18)
        leg = ax2.legend(fontsize=20, handlelength=0, handletextpad=0, fancybox=False, frameon=True)
        for item in leg.legendHandles:
            item.set_visible(False)
        ax2.tick_params(axis='both', labelsize=18)
        cbaxes = fig.add_axes([0.401, 0.91, 0.22, 0.01])
        axcb = fig.colorbar(sc, cax=cbaxes, orientation='horizontal', ticks=a)
        axcb.solids.set(alpha=1)
        axcb.set_label('Ratio PM10/PM2.5', fontsize=15, labelpad=-44)
        axcb.ax.tick_params(labelsize=12)

        a = np.linspace(1, 4, 7)
        colors_new_cmap = ["maroon", "orange",
                           "chartreuse", "deepskyblue",
                           "blueviolet", "fuchsia"]
        b = []
        for i in colors_new_cmap:
            b.append(mpl.colors.to_hex(i))

        cmap = mpl.colors.LinearSegmentedColormap.from_list(
            'Custom cmap', b, len(a) - 1)

        norm = mpl.colors.BoundaryNorm(a, len(a) - 1)
        ax3 = all_axes[2]
        ax3.set_axisbelow(True)
        ax3.yaxis.grid(color='gray', linestyle='dashed')
        ax3.xaxis.grid(color='gray', linestyle='dashed')
        ax3.minorticks_on()
        sc = ax3.scatter(zeta_law.zeta_law, u_star_law.u_star_law, c=psd_dataframe_lower_mass['Ratio_tot_10'], cmap=cmap,
                         norm=norm, s=10,
                         alpha=0.25, label='Lower Fidas')
        ax3.set_xlabel('z/L', fontsize=18)
        ax3.set_ylabel('u* (ms⁻¹)', fontsize=18)
        leg = ax3.legend(fontsize=20, handlelength=0, handletextpad=0, fancybox=False, frameon=True)
        for item in leg.legendHandles:
            item.set_visible(False)
        ax3.tick_params(axis='both', labelsize=18)
        cbaxes = fig.add_axes([0.675, 0.91, 0.22, 0.01])
        axcb = fig.colorbar(sc, cax=cbaxes, orientation='horizontal', ticks=a)
        axcb.set_label('Ratio PMtot/PM10', fontsize=15, labelpad=-44)
        axcb.solids.set(alpha=1)
        axcb.ax.tick_params(labelsize=12)

        ax4 = all_axes[3]
        ax4.plot(psd_dataframe_lower_mass['Ratio_2.5_1'], color='orange', label='Lower Fidas')
        ax4.plot(psd_dataframe_upper_mass['Ratio_2.5_1'], color='black', label='Upper Fidas')
        ax4.tick_params(axis='both', labelsize=18)
        hours = md.DayLocator(interval=1)  # mark every day at 00min
        dateFmt = md.DateFormatter('%d%b')
        xlocator = md.HourLocator(byhour=[12])  # Limits the datetimes to those whose hours are equal to 12
        ax4.minorticks_on()
        ax4.set_ylim(2.5, 22)
        ax4.grid(b=True, which='major', color='k', linestyle='-')
        ax4.grid(b=True, which='minor', color='grey', linestyle='--')
        ax4.set_xlim(psd_dataframe_lower.index[0], psd_dataframe_lower.index[len(psd_dataframe_lower.index) - 1])
        ax4.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
        ax4.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
        ax4.legend(framealpha=0.3,frameon=True, fontsize=20, markerscale=14, ncol=2)
        for index_lines in u_star_law[u_star_law.colors.notnull()].index:
            ax4.axvline(x=index_lines, color=u_star_law.loc[index_lines].colors, alpha=0.1)

        ax5 = all_axes[6]
        ax5.plot(psd_dataframe_lower_mass['Ratio_10_2.5'], color='orange', label='Lower Fidas')
        ax5.plot(psd_dataframe_upper_mass['Ratio_10_2.5'], color='black', label='Upper Fidas')
        ax5.tick_params(axis='both', labelsize=18)
        hours = md.DayLocator(interval=1)  # mark every day at 00min
        dateFmt = md.DateFormatter('%d%b')
        xlocator = md.HourLocator(byhour=[12])  # Limits the datetimes to those whose hours are equal to 12
        ax5.minorticks_on()
        ax5.set_ylim(2.5, 22)
        ax5.grid(b=True, which='major', color='k', linestyle='-')
        ax5.grid(b=True, which='minor', color='grey', linestyle='--')
        ax5.set_xlim(psd_dataframe_lower.index[0], psd_dataframe_lower.index[len(psd_dataframe_lower.index) - 1])
        ax5.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
        ax5.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
        ax5.legend(framealpha=0.3,frameon=True, fontsize=20, markerscale=14, ncol=2)
        for index_lines in u_star_law[u_star_law.colors.notnull()].index:
            ax5.axvline(x=index_lines, color=u_star_law.loc[index_lines].colors, alpha=0.1)

        ax6 = all_axes[9]
        ax6.plot(psd_dataframe_lower_mass['Ratio_tot_10'], color='orange', label='Lower Fidas')
        ax6.plot(psd_dataframe_upper_mass['Ratio_tot_10'], color='black', label='Upper Fidas')
        ax6.tick_params(axis='both', labelsize=18)
        hours = md.DayLocator(interval=1)  # mark every day at 00min
        dateFmt = md.DateFormatter('%d%b')
        xlocator = md.HourLocator(byhour=[12])  # Limits the datetimes to those whose hours are equal to 12
        ax6.minorticks_on()
        ax6.grid(b=True, which='major', color='k', linestyle='-')
        ax6.grid(b=True, which='minor', color='grey', linestyle='--')
        ax6.set_xlim(psd_dataframe_lower.index[0], psd_dataframe_lower.index[len(psd_dataframe_lower.index) - 1])
        ax6.xaxis.set_major_formatter(dateFmt)
        ax6.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
        ax6.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
        ax6.legend(loc='upper left',framealpha=0.3,frameon=True, fontsize=20, markerscale=14, ncol=2)
        ax6.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
        ax6.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
        ax6.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
        ax6.set_ylim(1, 4.1)
        for index, label in enumerate(ax6.xaxis.get_ticklabels()):
            if index % 2 != 0:
                label.set_visible(False)
        for index_lines in u_star_law[u_star_law.colors.notnull()].index:
            ax6.axvline(x=index_lines, color=u_star_law.loc[index_lines].colors, alpha=0.1)

        a = np.linspace(0, 0.45, 10)
        colors_new_cmap = ["purple", "blue", "cyan", "green", "yellow", "orange", "red", "brown", "grey"]
        b = []
        for i in colors_new_cmap:
            b.append(mpl.colors.to_hex(i))

        cmap = mpl.colors.LinearSegmentedColormap.from_list(
            'Custom cmap', b, len(a) - 1)

        norm = mpl.colors.BoundaryNorm(a, len(a) - 1)
        cbaxes = fig.add_axes([0.80, 0.11, 0.01, 0.38])
        cb1 = mpl.colorbar.ColorbarBase(cbaxes, cmap=cmap, norm=norm, orientation='vertical', ticks=a)

        fig.text(0.08, 0.119, 'PMtot/PM10', fontsize=16, rotation=90)
        fig.text(0.08, 0.243, 'PM10/PM2.5', fontsize=16, rotation=90)
        fig.text(0.08, 0.376, 'PM2.5/PM1', fontsize=16, rotation=90)
        fig.text(0.86, 0.25, 'u* (m/s)', fontsize=16, rotation=270)
        fig.tight_layout()
        fig.set_size_inches(20, 12)
        name = '/RatiosPM_starting042_u_star_z_L.png'
        fig.savefig(path_folder + name, bbox_inches='tight', dpi=600)

    if fig02appendix==True:
        plot_fig02appendix(zeta_law, u_star_law, psd_dataframe_lower, psd_dataframe_lower_mass, psd_dataframe_upper,
                         psd_dataframe_upper_mass, path_folder)


    #There are some strange values of the PSD on 3rd September we remove them
    #psd_dataframe_lower.loc['2019-09-03 16:45:00']=np.nan
    #psd_dataframe_upper.loc['2019-09-03 16:45:00']=np.nan
    #F_diffusive_nb.loc['2019-09-03 16:45:00']=np.nan
    #psd_dataframe_lower_mass.loc['2019-09-03 16:45:00']=np.nan
    #psd_dataframe_upper_mass.loc['2019-09-03 16:45:00']=np.nan
    #F_diffusive_mass.loc['2019-09-03 16:45:00'] = np.nan
    #psd_dataframe_lower.loc['2019-09-03 18:00:00':'2019-09-03 19:15:00'] = np.nan
    #psd_dataframe_upper.loc['2019-09-03 18:00:00':'2019-09-03 19:15:00'] = np.nan
    #F_diffusive_nb.loc['2019-09-03 18:00:00':'2019-09-03 19:15:00'] = np.nan
    #psd_dataframe_lower_mass.loc['2019-09-03 18:00:00':'2019-09-03 19:15:00'] = np.nan
    #psd_dataframe_upper_mass.loc['2019-09-03 18:00:00':'2019-09-03 19:15:00'] = np.nan
    #F_diffusive_mass.loc['2019-09-03 18:00:00':'2019-09-03 19:15:00'] = np.nan

    plt.rc('ytick', labelsize=20)
    plt.rc('xtick', labelsize=20)

    def plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm(title, lab_var_top,lab_var_bottom, psd_dataframe_lower_wd_u_star_avg_dlog,psd_dataframe_lower_wd_u_star_avg_dlog_4,psd_dataframe_lower_wd_u_star_avg_dlog_6,se_psd_dataframe_lower_wd_u_star_avg_dlog,se_psd_dataframe_lower_wd_u_star_avg_dlog_4,se_psd_dataframe_lower_wd_u_star_avg_dlog_6,
                                                                psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4,psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6,se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4,se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6,nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd,nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4,nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_6,lower_limit_PSD_bin,upper_limit_PSD_bin,diameters, u_star_law, type_mean_diam,
                                                                path_folder, name):
        #title can be 'Upper fidas', 'Lower fidas' or 'Diffusive flux'
        #type_mean_diam=='mean' or type_mean_diam=='log_mean'
        #If we choose mean this means we use the intermediate value between the two ends of each size interval
        #if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
        mean_log_diam = np.sqrt(diameters.diam_min * diameters.diam_max)
        #mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
        #            np.log(diameters.diam_max) - np.log(diameters.diam_min))
        # lab='dN/dlogd (# m⁻³)' or 'Norm. dN/dlogd' or 'dM/dlogd (μgm⁻³)' or 'Norm. dM/dlogd'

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

        if title=='Lower fidas' or title=='Upper fidas':
            labels_u_star_intervals = np.sort(u_star_law.intervals.unique())
            labels_u_star_intervals = labels_u_star_intervals[0:-1]
        else:
            # For Diffusive flux we only plot from friction vel >0.2m/s
            labels_u_star_intervals = ['(0.15, 0.2]','(0.2, 0.25]', '(0.25, 0.3]', '(0.3, 0.35]', '(0.35, 0.43]']

        if lab_var_top == 'dN/dlogd (# m⁻³)':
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
        elif lab_var_top == 'dN/dlogd (# m⁻²s⁻¹)':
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

        elif lab_var_top == 'dM/dlogd (μgm⁻³)':
            y_top0 = 0.464
            y_bottom0 = 0.26
            x_left0 = 0.16
            x_right0 = 0.35
            x_left1 = 0.584
            x_right1 = 0.774
            ymin_top = 2*10 ** (-2)
            ymax_top = 5 * 10 ** (4)
            colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey','black']
            #marks=["-v","-D","-8","-s","-p","-^","-*","-d","-h","->"]
        elif lab_var_top == 'dM/dlogd (μgm⁻²s⁻¹)':
            if title=='Dry deposition flux':
                y_top0 = 0.462
                y_bottom0 = 0.26
                x_left0 = 0.16
                x_right0 = 0.35
                x_left1 = 0.584
                x_right1 = 0.774
                ymin_top = 5* 10 ** (-5)
                ymax_top = 1 * 10 ** (4)
            else:
                y_top0 = 0.462
                y_bottom0 = 0.26
                x_left0 = 0.16
                x_right0 = 0.35
                x_left1 = 0.584
                x_right1 = 0.774
                ymin_top = 10 ** (-3)
                ymax_top = 5 * 10 ** (3)

            colors_lab = ['lightseagreen', 'gold', 'darkorange', 'red', 'brown']
            #,'darkslategrey','black'
            #marks = ["-s","-p", "-^", "-*", "-d","-h", "->"]
        if lab_var_bottom == 'Norm. dN/dlogd':
            if title == 'Upper fidas' or title == 'Lower fidas':
                ymin_bottom = 8 * 10 ** (-4)
                ymax_bottom = 0.87
            if title == 'Diffusive flux':
                ymin_bottom = 8 * 10 ** (-4)
                ymax_bottom = 0.85
            if title=='Dry deposition flux':
                ymin_bottom = 10 ** (-2)
                ymax_bottom = 1.1
        elif lab_var_bottom == 'Norm. dM/dlogd':
            if (title == 'Upper fidas' or title == 'Lower fidas') and (upper_limit_PSD_bin==27):
                ymin_bottom = 6 * 10 ** (-4)
                ymax_bottom = 1.05 #0.75
            elif title == 'Upper fidas' or title == 'Lower fidas':
                ymin_bottom = 6 * 10 ** (-4)
                ymax_bottom = 0.90
            if title == 'Diffusive flux':
                ymin_bottom = 6 * 10 ** (-4)
                ymax_bottom = 1.15
            if title == 'Dry deposition flux':
                ymin_bottom = 10 ** (-6)
                ymax_bottom = 1.6

        titles_subplots = ['Wind Dir.: (≥330º - ≤360º) & (≥0º - <150º)','Wind Dir.: (≥150º - <330º) ',]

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
                if title=='Diffusive flux' or title=='Dry deposition flux':
                    if j==0 or j==1 or j==2 :
                        continue
                    else:
                        ax1.plot(diameters.diam_mean,psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j,:], label='data', markersize=10, color=colors_lab[j-3])
                        ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                                         psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] +
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], alpha=0.3,
                                         facecolor=colors_lab[j-3])

                if title == 'Upper fidas' or title =='Lower fidas':
                        ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                                 markersize=10, color=colors_lab[j],label='data')
                        ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] - se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] + se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], alpha=0.3, facecolor=colors_lab[j])
            labs_int=[]
            for s, ind in enumerate(labels_u_star_intervals):
                if title == 'Diffusive flux' or title=='Dry deposition flux':
                    labs_int.append(labels_u_star_intervals[s] + ',' + str(
                            nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[s+3, 0]))
                else:
                    labs_int.append(labels_u_star_intervals[s] + ',' + str(
                        nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[s, 0]))
            labs_int_reg=labs_int

            #####haboob 4 sept
            #colos=['dodgerblue','blue','darkblue']
            colos = [ 'silver','grey', 'black']
            for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].shape[0]):
                ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :], '-s',
                         markersize=10, color=colos[j],label='data')
                ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :] +
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :], alpha=0.3,
                                 facecolor=colos[j])
            #haboob 6th sept
            #colos=['grey','darkgrey','black']
            colos = [ 'silver','grey', 'black']
            for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].shape[0]):
                ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :], '-^',
                         markersize=10, color=colos[j],label='data')
                ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :] +
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :], alpha=0.3,
                                 facecolor=colos[j])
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
            if lab_var_top == 'dN/dlogd (# m⁻²s⁻¹)' or lab_var_top == 'dN/dlogd (# m⁻³)':
                if title=='Dry deposition flux':
                    loc_legend1 = 2
                    loc_legend2 = 6
                    box1 = (0.005, 0.845)
                    box2 = (0.005, 0.915)
                else:
                    loc_legend1=6
                    loc_legend2=3
                    box1=(0.05,0.3)
                    box2=(0.02,0.02)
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
                    box2=(0.99,0.01)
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
            ax1.set_xlabel('Mean diameter (µm)', fontsize=22)

        # Bottom subplots
        for i in range(3,1,-1):
            if i==3:
                ax1=all_axes[2]
            else:
                ax1=all_axes[3]
            for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2][i].shape[0]):
                if title=='Diffusive flux' or title=='Dry deposition flux':
                    if j==0 or j==1 or j==2 :
                        continue
                    else:
                        ax1.plot(diameters.diam_mean,psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j,:], markersize=10, color=colors_lab[j-3])
                        ax1.fill_between(diameters.diam_mean,
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] +
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                                         alpha=0.3, facecolor=colors_lab[j-3])

                if title == 'Upper fidas' or title =='Lower fidas':
                    ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :],
                             markersize=10, color=colors_lab[j])
                    ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :] - se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :], psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :] + se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :], alpha=0.3, facecolor=colors_lab[j])

            #####haboob 4 sept
            #colos=['dodgerblue','blue','darkblue']
            #colos = ['black', 'black', 'black']
            colos = [ 'silver','grey', 'black']
            for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i-2].shape[0]):
                ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i-2].iloc[j, :], '-s',
                         markersize=10, color=colos[j])
                ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i-2].iloc[j, :] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i-2].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i-2].iloc[j, :] +
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i-2].iloc[j, :], alpha=0.3,
                                 facecolor=colos[j])
            #haboob 6th sept
            colos = [ 'silver','grey', 'black']
            #colos = ['black', 'black', 'black']
            for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i-2].shape[0]):
                ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i-2].iloc[j, :], '-^',
                         markersize=10, color=colos[j])
                ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i-2].iloc[j, :] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i-2].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i-2].iloc[j, :] +
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i-2].iloc[j, :], alpha=0.3,
                                 facecolor=colos[j])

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

            ax1.set_xlabel('Mean diameter (µm)', fontsize=22)
            #ax1.legend(labs_int, title='Friction velocity (m/s), nb samples',title_fontsize=16,framealpha=1, frameon=True, fontsize=16, markerscale=4,
            #               handletextpad=0.1,loc='lower left', ncol=2)

        # Extra subplots
        for i in range(1,-1,-1):
            if i==1:
                ax1=extra_axes[0]
            else:
                ax1 = extra_axes[1]
            for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].shape[0]):
                if title == 'Diffusive flux' or title=='Dry deposition flux':
                    if j == 0 or j == 1 or j == 2:
                        continue
                    else:
                        ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                  markersize=4, color=colors_lab[j-3])
                        ax1.fill_between(diameters.diam_mean,
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] +
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                         alpha=0.3, facecolor=colors_lab[j-3])
                if title == 'Upper fidas' or title =='Lower fidas':
                    ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                             markersize=4, color=colors_lab[j])
                    ax1.fill_between(diameters.diam_mean,
                                     psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                                     se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                     psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] +
                                     se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                     alpha=0.3, facecolor=colors_lab[j])
            #####haboob 4 sept
            #colos=['dodgerblue','blue','darkblue']
            colos = [ 'silver','grey', 'black']
            for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].shape[0]):
                ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :], '-s',
                         markersize=10, color=colos[j])
                ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :] +
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :], alpha=0.3,
                                 facecolor=colos[j])
            #haboob 6th sept
            #colos=['grey','darkgrey','black']
            colos = [ 'silver','grey', 'black']
            for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].shape[0]):
                ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :], '-^',
                         markersize=10, color=colos[j])
                ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :] +
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :], alpha=0.3,
                                 facecolor=colos[j])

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


        fig.text(0.09,0.89,'a)', fontsize=22)
        fig.text(0.09,0.48,'b)', fontsize=22)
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

    def mean_diff_flux(F_diffusive_n,F_diffusive_mas,limits_sectors, u_star_law,type_val,norm_as_fidas):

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

        F_diffusive_nb_haboob6sept = copy.deepcopy(F_diffusive_nb)
        F_diffusive_nb_haboob6sept.loc['2019-09-04 00:00:00+00:00':'2019-09-06 15:30:00+00:00']=np.nan
        F_diffusive_nb_haboob6sept.loc['2019-09-06 18:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

        F_diffusive_nb_haboob4sept= copy.deepcopy(F_diffusive_nb)
        F_diffusive_nb_haboob4sept.loc['2019-09-04 00:00:00+00:00':'2019-09-04 19:00:00+00:00'] = np.nan
        F_diffusive_nb_haboob4sept.loc['2019-09-04 22:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

        F_diffusive_nb.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']=np.nan
        F_diffusive_nb.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] =np.nan

        F_diffusive_mass_haboob6sept = copy.deepcopy(F_diffusive_mass)
        F_diffusive_mass_haboob6sept.loc['2019-09-04 00:00:00+00:00':'2019-09-06 15:30:00+00:00']=np.nan
        F_diffusive_mass_haboob6sept.loc['2019-09-06 18:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

        F_diffusive_mass_haboob4sept= copy.deepcopy(F_diffusive_mass)
        F_diffusive_mass_haboob4sept.loc['2019-09-04 00:00:00+00:00':'2019-09-04 19:00:00+00:00'] = np.nan
        F_diffusive_mass_haboob4sept.loc['2019-09-04 22:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

        F_diffusive_mass.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']=np.nan
        F_diffusive_mass.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] =np.nan

        #whole campaign
        F_diffusive_nb_wd, F_diffusive_nb_wd_dlogd, F_diffusive_nb_wd_dlogd_norm, F_diffusive_mass_wd, F_diffusive_mass_wd_dlogd, F_diffusive_mass_wd_dlogd_norm = psd_classified_per_wd(F_diffusive_nb, F_diffusive_mass, sdir_avg15min, limits_sectors, dlogd, '','', only_normalization=True,last_col=True,lower_limit_PSD=False,upper_limit_PSD=False)
        #haboob 4th sept
        F_diffusive_nb_wd_4, F_diffusive_nb_wd_dlogd_4, F_diffusive_nb_wd_dlogd_norm_4, F_diffusive_mass_wd_4, F_diffusive_mass_wd_dlogd_4, F_diffusive_mass_wd_dlogd_norm_4 = psd_classified_per_wd(
            F_diffusive_nb_haboob4sept, F_diffusive_mass_haboob4sept, sdir_avg15min, limits_sectors, dlogd, '', '', only_normalization=True,
            last_col=True, lower_limit_PSD=False, upper_limit_PSD=False)
        #haboob 6th sept
        F_diffusive_nb_wd_6, F_diffusive_nb_wd_dlogd_6, F_diffusive_nb_wd_dlogd_norm_6, F_diffusive_mass_wd_6, F_diffusive_mass_wd_dlogd_6, F_diffusive_mass_wd_dlogd_norm_6 = psd_classified_per_wd(
            F_diffusive_nb_haboob6sept, F_diffusive_mass_haboob6sept, sdir_avg15min, limits_sectors, dlogd, '', '', only_normalization=True,
            last_col=True, lower_limit_PSD=False, upper_limit_PSD=False)

        #We remove the finner mode to normalize the PSD
        #F_diffusive_nb_wd, F_diffusive_nb_wd_dlogd_lim, F_diffusive_nb_wd_dlogd_norm_lim, F_diffusive_mass_wd, F_diffusive_mass_wd_dlogd_lim, F_diffusive_mass_wd_dlogd_norm_lim=psd_classified_per_wd(F_diffusive_nb,F_diffusive_mass,sdir_avg15min,limits_sectors,dlogd,lower_limit_PSD_bin,'',only_normalization=True,last_col=True,lower_limit_PSD=True,upper_limit_PSD=False)

        # We remove the finner mode and cut in 10 microns to normalize the PSD
        #F_diffusive_nb_wd, F_diffusive_nb_wd_dlogd_lim, F_diffusive_nb_wd_dlogd_norm_lim, F_diffusive_mass_wd, F_diffusive_mass_wd_dlogd_lim, F_diffusive_mass_wd_dlogd_norm_lim=psd_classified_per_wd(F_diffusive_nb,F_diffusive_mass,sdir_avg15min,limits_sectors,dlogd,lower_limit_PSD_bin,upper_limit_PSD_bin,only_normalization=True,last_col=True,lower_limit_PSD=True,upper_limit_PSD=True)


        ######## F_diffusive per wind direction and per u_star ###########
        #First we separate data according to wind direction and u_star
        #whole campaign
        F_diffusive_nb_wd_u_star, F_diffusive_mass_wd_u_star = psd_per_wind_direction_per_u_star_or_zeta(F_diffusive_nb_wd, F_diffusive_mass_wd, indexes_timestamps, limits_sectors)
        #haboob 4th sept
        F_diffusive_nb_wd_u_star_4, F_diffusive_mass_wd_u_star_4 = psd_per_wind_direction_per_u_star_or_zeta(F_diffusive_nb_wd_4, F_diffusive_mass_wd_4, indexes_timestamps4sept, limits_sectors)
        #haboob 6th sept
        F_diffusive_nb_wd_u_star_6, F_diffusive_mass_wd_u_star_6 = psd_per_wind_direction_per_u_star_or_zeta(F_diffusive_nb_wd_6, F_diffusive_mass_wd_6, indexes_timestamps6sept, limits_sectors)

        # F_diffusive_dlogd per wind direction and per u_star
        #F_diffusive_nb_wd_u_star_dlogd, F_diffusive_mass_wd_u_star_dlogd = psd_per_wind_direction_per_u_star_or_zeta(
        #    F_diffusive_nb_wd_dlogd, F_diffusive_mass_wd_dlogd, indexes_timestamps, limits_sectors)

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
            #haboob 4th sept
            F_diffusive_nb_wd_u_star_avg_dlogd_4, F_diffusive_nb_wd_u_star_avg_dlogd_norm_4, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4, se_F_diffusive_nb_wd_u_star_avg_dlogd_4, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_4, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_4 = psd_wd_u_star_or_zeta_avg(
                F_diffusive_nb_wd_u_star_4, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps4sept,
                upper_limit_PSD=False)
            F_diffusive_mass_wd_u_star_avg_dlogd_4, F_diffusive_mass_wd_u_star_avg_dlogd_norm_4, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4, se_F_diffusive_mass_wd_u_star_avg_dlogd_4, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_4, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_4 = psd_wd_u_star_or_zeta_avg(
                F_diffusive_mass_wd_u_star_4, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps4sept,
                upper_limit_PSD=False)
            #haboob 6th sept
            F_diffusive_nb_wd_u_star_avg_dlogd_6, F_diffusive_nb_wd_u_star_avg_dlogd_norm_6, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6, se_F_diffusive_nb_wd_u_star_avg_dlogd_6, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_6, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_6 = psd_wd_u_star_or_zeta_avg(
                F_diffusive_nb_wd_u_star_6, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps6sept,
                upper_limit_PSD=False)
            F_diffusive_mass_wd_u_star_avg_dlogd_6, F_diffusive_mass_wd_u_star_avg_dlogd_norm_6, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6, se_F_diffusive_mass_wd_u_star_avg_dlogd_6, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_6, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_6 = psd_wd_u_star_or_zeta_avg(
                F_diffusive_mass_wd_u_star_6, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps6sept,
                upper_limit_PSD=False)

        return F_diffusive_nb_wd_u_star,F_diffusive_nb_wd_u_star_4,F_diffusive_nb_wd_u_star_6, F_diffusive_mass_wd_u_star,F_diffusive_mass_wd_u_star_4,F_diffusive_mass_wd_u_star_6,F_diffusive_nb_wd_u_star_avg_dlogd,F_diffusive_nb_wd_u_star_avg_dlogd_4,F_diffusive_nb_wd_u_star_avg_dlogd_6, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim,F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4,F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6,se_F_diffusive_nb_wd_u_star_avg_dlogd,se_F_diffusive_nb_wd_u_star_avg_dlogd_4,se_F_diffusive_nb_wd_u_star_avg_dlogd_6,se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim,se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4,se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6,nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd,nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_4,nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_6,F_diffusive_mass_wd_u_star_avg_dlogd,F_diffusive_mass_wd_u_star_avg_dlogd_4,F_diffusive_mass_wd_u_star_avg_dlogd_6, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim,F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4,F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6,se_F_diffusive_mass_wd_u_star_avg_dlogd,se_F_diffusive_mass_wd_u_star_avg_dlogd_4,se_F_diffusive_mass_wd_u_star_avg_dlogd_6,se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim,se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4,se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6,nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd,nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_4,nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_6

    F_diffusive_nb_wd_u_star, F_diffusive_nb_wd_u_star_4, F_diffusive_nb_wd_u_star_6, F_diffusive_mass_wd_u_star, F_diffusive_mass_wd_u_star_4, F_diffusive_mass_wd_u_star_6, F_diffusive_nb_wd_u_star_avg_dlogd, F_diffusive_nb_wd_u_star_avg_dlogd_4, F_diffusive_nb_wd_u_star_avg_dlogd_6, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6, se_F_diffusive_nb_wd_u_star_avg_dlogd, se_F_diffusive_nb_wd_u_star_avg_dlogd_4, se_F_diffusive_nb_wd_u_star_avg_dlogd_6, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_4, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_4, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_6, F_diffusive_mass_wd_u_star_avg_dlogd, F_diffusive_mass_wd_u_star_avg_dlogd_4, F_diffusive_mass_wd_u_star_avg_dlogd_6, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6, se_F_diffusive_mass_wd_u_star_avg_dlogd, se_F_diffusive_mass_wd_u_star_avg_dlogd_4, se_F_diffusive_mass_wd_u_star_avg_dlogd_6, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_4, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_4, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_6=mean_diff_flux(F_diffusive_nb,F_diffusive_mass,limits_sectors,u_star_law, type_val='',norm_as_fidas=True)
    #F_diffusive_nb_wd_u_star, F_diffusive_mass_wd_u_star,F_diffusive_nb_wd_u_star_avg_dlogd, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_nb_wd_u_star_avg_dlogd, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd, F_diffusive_mass_wd_u_star_avg_dlogd, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, se_F_diffusive_mass_wd_u_star_avg_dlogd, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd=mean_diff_flux(F_diffusive_nb,F_diffusive_mass,limits_sectors,u_star_law, type_val='',norm_as_fidas=True)
    #F_diffusive_nb_wd_u_star_avg_dlogd_all, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_all, se_F_diffusive_nb_wd_u_star_avg_dlogd_all, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_all, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_all, F_diffusive_mass_wd_u_star_avg_dlogd_all, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_all, se_F_diffusive_mass_wd_u_star_avg_dlogd_all, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_all, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_all=mean_diff_flux(F_diffusive_nb,F_diffusive_mass,limits_sectors, u_star_law,type_val='all',norm_as_fidas=False)
    #F_diffusive_nb_wd_u_star_avg_dlogd_pos, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_pos, se_F_diffusive_nb_wd_u_star_avg_dlogd_pos, se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_pos, nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_pos, F_diffusive_mass_wd_u_star_avg_dlogd_pos, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_pos, se_F_diffusive_mass_wd_u_star_avg_dlogd_pos, se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_pos, nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_pos=mean_diff_flux(F_diffusive_nb,F_diffusive_mass,limits_sectors, u_star_law,type_val='positive',norm_as_fidas=False)


    if fig06==True:
        #Plot dN normalising without finner mode
        #plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Lower fidas', 'dN/dlogd (# m⁻³)','Norm. dN/dlogd',
        #                                                            psd_dataframe_lower_wd_u_star_avg_dlogd,se_psd_dataframe_lower_wd_u_star_avg_dlogd,psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
        #                                                            nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd, lower_limit_PSD_bin,upper_limit_PSD_bin,diameters,
        #                                                            u_star_law_modified, 'log_mean',
        #                                                            path_folder, 'PSD_dN_dNnorm_lower_fidas_two_wind_dir_whole_campaign_from4thsept_without_integrating_02_19.png')
        plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Lower fidas', 'dN/dlogd (# m⁻³)',
                                                                            'Norm. dN/dlogd',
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
                                                                            u_star_la, 'log_mean',
                                                                            path_folder,
                                                                            'fig08_haboobs_PSD_dN_dNnorm_lower_fidas_two_wind_dir_whole_campaign_from4thsept_without_integrating_02_19.png')

        #in recalculated.png plot the integration of bins was done after converting PSD of original resolution to mass
        #Plot dN normalising without finner mode and cutting at 10 micras
        #plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Lower fidas', 'dN/dlogd (# m⁻³)','Norm. dN/dlogd',
        #                                                            psd_dataframe_lower_wd_u_star_avg_dlogd,se_psd_dataframe_lower_wd_u_star_avg_dlogd,psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim2,se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim2,
        #                                                            nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd,lower_limit_PSD_bin,upper_limit_PSD_bin,diameters,
        #                                                            u_star_law, 'log_mean',
        #                                                            path_folder, 'PSD_dN_dNnorm_lower_fidas_two_wind_dir_cutting_above10micras_whole_campaign_remov3rdsept_group3int.png')
        #plot dN normalising normalizing as in F_diffusive
        #plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Lower fidas', 'dN/dlogd (# m⁻³)',
        #                                                                    'Norm. dN/dlogd',
        #                                                                    psd_dataframe_lower_wd_u_star_avg_dlogd_3,
        #                                                                    se_psd_dataframe_lower_wd_u_star_avg_dlogd_3,
        #                                                                    psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_3,
        #                                                                    se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_3,
        #                                                                    nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_3,
        #                                                                    lower_limit_PSD_bin, upper_limit_PSD_bin,
        #                                                                    diameters,
        #                                                                    u_star_law, 'log_mean',
        #                                                                    path_folder,
        #                                                                    'PSD_dN_dNnorm_lower_fidas_two_wind_dir_whole_campaign_remov3rdsept_group3int_recalculated_new_normalization.png')
    if fig07==True:
        #Plot dM normalising without finner mode
        #plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Lower fidas', 'dM/dlogd (μgm⁻³)','Norm. dM/dlogd',
        #                                                            psd_dataframe_lower_mass_wd_u_star_avg_dlogd,se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd,psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim,se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim,
        #                                                            nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd,lower_limit_PSD_bin,upper_limit_PSD_bin,diameters,
        #                                                            u_star_law_modified, 'log_mean',
        #                                                            path_folder, 'PSD_dM_dMnorm_lower_fidas_two_wind_dir_whole_campaign_from4thsept_integrating4int_02_19.png')

        plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Lower fidas', 'dM/dlogd (μgm⁻³)','Norm. dM/dlogd',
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
                                                                    u_star_la, 'log_mean',
                                                                    path_folder, 'fig09_haboobs_PSD_dM_dMnorm_lower_fidas_two_wind_dir_whole_campaign_from4thsept_integrating4int_02_19.png')




        #Plot dM normalising without finner mode and cutting at 10 micras
        #plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Lower fidas', 'dM/dlogd (μgm⁻³)','Norm. dM/dlogd',
        #                                                            psd_dataframe_lower_mass_wd_u_star_avg_dlogd,se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd,psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim2,se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim2,
        #                                                            nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd,lower_limit_PSD_bin,upper_limit_PSD_bin,diameters,
        #                                                            u_star_law, 'log_mean',
        #                                                            path_folder, 'PSD_dM_dMnorm_lower_fidas_two_wind_dir_cutting_above10micras_whole_campaign_remov3rdsept_group3int.png')
        #plot dM normalising normalizing as in F_diffusive
        #plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Lower fidas', 'dM/dlogd (μgm⁻³)',
        #                                                                    'Norm. dM/dlogd',
        #                                                                    psd_dataframe_lower_mass_wd_u_star_avg_dlogd_3,
        #                                                                    se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_3,
        #                                                                    psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_3,
        #                                                                    se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_3,
        #                                                                    nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_3,
        #                                                                    lower_limit_PSD_bin, upper_limit_PSD_bin,
        #                                                                    diameters,
        #                                                                    u_star_law, 'log_mean',
        #                                                                    path_folder,
        #                                                                    'PSD_dM_dMnorm_lower_fidas_two_wind_dir_whole_campaign_remov3rdsept_group3int_recalculated_new_normalization.png')

        #### Upper Fidas dN
        #plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Upper fidas', 'dN/dlogd (# m⁻³)','Norm. dN/dlogd',
        #                                                            psd_dataframe_upper_wd_u_star_avg_dlogd,se_psd_dataframe_upper_wd_u_star_avg_dlogd,psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim,se_psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim,
        #                                                            nb_samples_psd_dataframe_upper_wd_u_star_avg_dlogd, lower_limit_PSD_bin,upper_limit_PSD_bin,diameters,
        #                                                            u_star_law, 'log_mean',
        #                                                            path_folder, 'PSD_dN_dNnorm_upper_fidas_two_wind_dir_whole_campaign_from4thsept_integrating3int_02_19_when_value_diff_flux.png')


        #### Upper Fidas dM
        #plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Upper fidas', 'dM/dlogd (μgm⁻³)',
        #                                                                    'Norm. dM/dlogd',
        #                                                                    psd_dataframe_upper_mass_wd_u_star_avg_dlogd,
        #                                                                    se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd,
        #                                                                    psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim,
        #                                                                    se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim,
        #                                                                    nb_samples_psd_dataframe_upper_mass_wd_u_star_avg_dlogd,
        #                                                                    lower_limit_PSD_bin, upper_limit_PSD_bin,
        #                                                                    diameters,
        #                                                                    u_star_law, 'log_mean',
        #                                                                    path_folder,
        #                                                                    'PSD_dM_dMnorm_upper_fidas_two_wind_dir_whole_campaign_from4thsept_integrating3int_02_19_when_value_diff_flux.png')

    if fig0809==True:
        #plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Diffusive flux', 'dN/dlogd (# m⁻²s⁻¹)','Norm. dN/dlogd',
        #                                                            F_diffusive_nb_wd_u_star_avg_dlogd_all,se_F_diffusive_nb_wd_u_star_avg_dlogd_all,
        #                                                            F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_all,se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_all,
        #                                                            nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_all,lower_limit_PSD_bin,upper_limit_PSD_bin,diameters,
        #                                                            u_star_law, 'log_mean',
        #                                                            path_folder, 'PSD_dN_dNnorm_diff_flux_without_corr_two_wind_dir_from4thsept_integration3int_02_19_pos&negval_with_stand_err.png')

        #in the next plot nb samples represents the number of positive values used for calculating the mean that are in the bin number 15
        #In reality each bin has a different number of positive values
        #plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Diffusive flux', 'dN/dlogd (# m⁻²s⁻¹)',
        #                                                                    'Norm. dN/dlogd',
        #                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_pos,
        #                                                                    se_F_diffusive_nb_wd_u_star_avg_dlogd_pos,
        #                                                                    F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_pos,
        #                                                                    se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_pos,
        #                                                                    nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd_pos,
        #                                                                    lower_limit_PSD_bin, upper_limit_PSD_bin,
        #                                                                    diameters,
        #                                                                    u_star_law, 'log_mean',
        #                                                                    path_folder,
        #                                                                    'PSD_dN_dNnorm_diff_flux_without_corr_two_wind_dir_from4thsept_integration3int_02_19_only_pos_val_with_stand_err.png')

        #plot dN normalising first each step  and then doing the average
        #plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Diffusive flux', 'dN/dlogd (# m⁻²s⁻¹)','Norm. dN/dlogd',
        #                                                            F_diffusive_nb_wd_u_star_avg_dlogd,se_F_diffusive_nb_wd_u_star_avg_dlogd,
        #                                                            F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim,se_F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim,
        #                                                            nb_samples_F_diffusive_nb_wd_u_star_avg_dlogd,lower_limit_PSD_bin,upper_limit_PSD_bin,diameters,
        #                                                            u_star_law_modified, 'log_mean',
        #                                                            path_folder, 'PSD_dN_dNnorm_diff_flux_without_corr_two_wind_dir_from4thsept_integration4int_02_19_as_fidas_filtering_all_neg_val_from042.png')

        plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Diffusive flux', 'dN/dlogd (# m⁻²s⁻¹)','Norm. dN/dlogd',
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
                                                                    u_star_law, 'log_mean',
                                                                    path_folder, 'fig10_haboobs_PSD_dN_dNnorm_diff_flux_without_corr_two_wind_dir_from4thsept_integration4int_02_19_as_fidas_filtering_all_neg_val_from042.png')


        #plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Diffusive flux', 'dM/dlogd (μgm⁻²s⁻¹)','Norm. dM/dlogd',
        #                                                            F_diffusive_mass_wd_u_star_avg_dlogd_all,se_F_diffusive_mass_wd_u_star_avg_dlogd_all,
        #                                                            F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_all,se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_all,
        #                                                            nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_all,lower_limit_PSD_bin,upper_limit_PSD_bin,diameters,
        #                                                            u_star_law, 'log_mean',
        #                                                            path_folder, 'PSD_dM_dMnorm_diff_flux_without_corr_two_wind_dir_from4thsept_integration3int_02_19_pos&negval_with_stand_err.png')

        #plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Diffusive flux', 'dM/dlogd (μgm⁻²s⁻¹)','Norm. dM/dlogd',
        #                                                            F_diffusive_mass_wd_u_star_avg_dlogd_pos,se_F_diffusive_mass_wd_u_star_avg_dlogd_pos,
        #                                                            F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_pos,se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_pos,
        #                                                            nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_pos,lower_limit_PSD_bin,upper_limit_PSD_bin,diameters,
        #                                                            u_star_law, 'log_mean',
        #                                                            path_folder, 'PSD_dM_dMnorm_diff_flux_without_corr_two_wind_dir_from4thsept_integration3int_02_19_only_pos_val_with_stand_err.png')


        #plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Diffusive flux', 'dM/dlogd (μgm⁻²s⁻¹)','Norm. dM/dlogd',
        #                                                            F_diffusive_mass_wd_u_star_avg_dlogd,se_F_diffusive_mass_wd_u_star_avg_dlogd,
        #                                                            F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim,se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim,
        #                                                            nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd,lower_limit_PSD_bin,upper_limit_PSD_bin,diameters,
        #                                                            u_star_law_modified, 'log_mean',
        #                                                            path_folder, 'PSD_dM_dMnorm_diff_flux_without_corr_two_wind_dir_from4thsept_integration4int_02_19_as_fidas_filtering_all_neg_val_from042.png')

        plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Diffusive flux', 'dM/dlogd (μgm⁻²s⁻¹)','Norm. dM/dlogd',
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
                                                                    u_star_la, 'log_mean',
                                                                    path_folder, 'fig11_haboobs_PSD_dM_dMnorm_diff_flux_without_corr_two_wind_dir_from4thsept_integration4int_02_19_as_fidas_filtering_all_neg_val_from042.png')


    def comparison_PSD_lower_upper_fidas_diff_flux_peru_star(psd_dataframe_lowe,psd_dataframe_lower_mas,psd_dataframe_uppe,psd_dataframe_upper_mas,F_diffusive_n,F_diffusive_mas,u_star_law,dlogd, lower_limit_PSD_bin,upper_limit_PSD_bin,type_val_flux,type_val_fidas,path_folder,name,Meng):
        plt.rc('ytick', labelsize=13)
        plt.rc('xtick', labelsize=13)

        #haboob on 6th Sept
        #6/9 16:00h u*=0.59
        #6/9 16:15h u*=0.49
        #6/9 16:30h u*=0.424
        #26/9 15:15h u*=0.426
        #In order to isolate the PSD of the haboob we change artificially the u* of 6/9 16:30h
        #but this does not have an effect on the other figures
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
        F_diffusive_nb_u_star_avg_dlogd_all, F_diffusive_nb_u_star_avg_dlogd_norm_lim_all,se_F_diffusive_nb_u_star_avg_dlogd_all,se_F_diffusive_nb_u_star_avg_dlogd_norm_lim_all,nb_samples_F_diffusive_nb_u_star_all=flux_u_star_or_zeta_avg(
            F_diffusive_nb_u_star, dlogd, lower_limit_PSD_bin,upper_limit_PSD_bin,indexes_timestamps,'all',lower_limit_PSD=True,upper_limit_PSD=False)

        F_diffusive_mass_u_star_avg_dlogd_all, F_diffusive_mass_u_star_avg_dlogd_norm_lim_all,se_F_diffusive_mass_u_star_avg_dlogd_all,se_F_diffusive_mass_u_star_avg_dlogd_norm_lim_all,nb_samples_F_diffusive_mass_u_star_all=flux_u_star_or_zeta_avg(
            F_diffusive_mass_u_star, dlogd, lower_limit_PSD_bin,upper_limit_PSD_bin,indexes_timestamps,'all',lower_limit_PSD=True,upper_limit_PSD=False)


        # We calculate the mean PSD of diffusive flux per wd and u_star taking into account only positive values in each bin
        # and we normalized the mean PSD
        F_diffusive_nb_u_star_avg_dlogd_pos, F_diffusive_nb_u_star_avg_dlogd_norm_lim_pos,se_F_diffusive_nb_u_star_avg_dlogd_pos,se_F_diffusive_nb_u_star_avg_dlogd_norm_lim_pos,nb_samples_F_diffusive_nb_u_star_pos=flux_u_star_or_zeta_avg(
            F_diffusive_nb_u_star, dlogd, lower_limit_PSD_bin,upper_limit_PSD_bin,indexes_timestamps,'positive',lower_limit_PSD=True,upper_limit_PSD=False)

        F_diffusive_mass_u_star_avg_dlogd_pos, F_diffusive_mass_u_star_avg_dlogd_norm_lim_pos,se_F_diffusive_mass_u_star_avg_dlogd_pos,se_F_diffusive_mass_u_star_avg_dlogd_norm_lim_pos,nb_samples_F_diffusive_mass_u_star_pos=flux_u_star_or_zeta_avg(
            F_diffusive_mass_u_star, dlogd, lower_limit_PSD_bin,upper_limit_PSD_bin,indexes_timestamps,'positive',lower_limit_PSD=True,upper_limit_PSD=False)

        if Meng==True:
            # number distribution dN/dlnD
            integraldN = quad(dN_dlogd_kok2011, 0.37864, 21.24430)
            integraldM = quad(dM_dlogd_kok2011, 0.37864, 21.24430)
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
            DN_kok=pd.DataFrame(list(map(Norm_dN_dlogd_kok2011, np.arange(0.37864, 21.24430, 0.01))))
            DM_kok=pd.DataFrame(list(map(Norm_dM_dlogd_kok2011, np.arange(0.37864, 21.24430, 0.01))))
            diam_kok= np.arange(0.37864, 21.24430, 0.01)
        else:
            DN_kok=pd.DataFrame(list(map(Norm_dN_dlogd_kok2011, np.arange(0.36517, 19.10953, 0.01))))
            DM_kok=pd.DataFrame(list(map(Norm_dM_dlogd_kok2011, np.arange(0.36517, 19.10953, 0.01))))
            diam_kok= np.arange(0.36517, 19.10953, 0.01)

        path_file= '/home/cgonzal6/Documents/FRAGMENT_MOROCCO/Dust_mass_fractions_CustomizedBinEdges_BFT_supercoarse_100um.csv'
        Meng2021=pd.read_csv(path_file)

        #range of interest from 0.42 [32] until 19.10 [270] when considering original diameters
        #range of interest using Jeronimo's diameters from 0.38[28] in reality should be 0.378 until 21.2[293] in reality should be 21.244
        Meng2021=Meng2021.iloc[28:293, :]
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
            spec = plt.GridSpec(ncols=2, nrows=2, height_ratios=[1, 1], width_ratios=[0.5, 0.5], left=0.1,
                                right=0.95, top=0.98, bottom=0.1, hspace=0.1,
                                wspace=0.26)  # 6 columns evenly divides both 2 & 3
            all_axes = []
            for i in range(2):
                ax1 = fig.add_subplot(spec[i, 0])  # row 0 with axes spanning 2 cols on evens
                ax2 = fig.add_subplot(spec[i, 1])
                all_axes = all_axes + [ax1] + [ax2]

            gs_extra1 = plt.GridSpec(1, 1, top=0.78, bottom=0.58, left=0.135, right=0.31)
            gs_extra2 = plt.GridSpec(1, 1, top=0.78, bottom=0.58, left=0.77, right=0.945)
            gs_extra3 = plt.GridSpec(1, 1, top=0.32, bottom=0.12, left=0.135, right=0.31)
            gs_extra4 = plt.GridSpec(1, 1, top=0.32, bottom=0.12, left=0.77, right=0.945)
            extra1 = fig.add_subplot(gs_extra1[0, 0])
            extra2 = fig.add_subplot(gs_extra2[0, 0])
            extra3 = fig.add_subplot(gs_extra3[0, 0])
            extra4 = fig.add_subplot(gs_extra4[0, 0])

            extra_axes = [extra1, extra2, extra3, extra4]
            for i in range(2):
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
            for i in range(4):
                ax = all_axes[i]
                ax2 = extra_axes[i]
                if i == 0 or i == 2:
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
                    laby='Norm. dN/dlogd'
                    tp=0.9
                    supt='Lower Fidas'
                if i ==1:
                    variab=psd_dataframe_lower_mass_u_star_avg_dlogd_norm_lim
                    laby = 'Norm. dM/dlogd'
                    tp=0.8
                    supt = 'Lower Fidas'
                if i==2:
                    variab=F_diffusive_nb_u_star_avg_dlogd_norm_lim
                    laby = 'Norm. dN/dlogd'
                    tp = 0.9
                    supt = 'Diffusive flux'
                if i==3:
                    variab=F_diffusive_mass_u_star_avg_dlogd_norm_lim
                    laby = 'Norm. dM/dlogd'
                    tp = 1
                    supt = 'Diffusive flux'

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
                    if i==2 or i==3:
                        ax.set_xlabel('Mean diameter (µm)', fontsize=16, labelpad=3)
                    ax.set_ylim(bottom=5 * 10 ** -4, top=1.2)  # 5*10**-4, top=0.65
                    ax.set_xlim(0.18, 22)
                    # ax1.set_xlabel('Mean diameter', fontsize=16)
                    plt.rc('ytick', labelsize=13)
                    ax.grid(b=True, which='major', color='k', linestyle='-')
                    ax.grid(b=True, which='minor', color='lightgrey', linestyle='--')
                    ax.yaxis.set_minor_locator(AutoMinorLocator())
                    ax.set_xscale('log')
                    ax.set_yscale('log')
                    ax.set_title(supt,fontdict={'fontsize': 16, 'fontweight': 'medium'})

                    ax2.set_ylim(bottom=5 * 10 ** -4, top=tp)  # 5*10**-4, top=0.65
                    # ax1.set_xlabel('Mean diameter', fontsize=16)
                    plt.rc('ytick', labelsize=13)
                    ax2.set_xlim(0.18, 19.2)
                    ax2.grid(b=True, which='major', color='k', linestyle='-')
                    ax2.grid(b=True, which='minor', color='lightgrey', linestyle='--')
                    ax2.yaxis.set_minor_locator(AutoMinorLocator())
                    ax2.set_xscale('log')
                    handles, labels = ax.get_legend_handles_labels()
            if Meng==True:
                handles_org=[handles[0],handles[2],handles[3],handles[4],handles[5],handles[6],handles[7],handles[8],handles[1]]
                fig.legend(handles_org,labs_int, bbox_to_anchor=(0.125, -0.148, 0.8, 0.2), borderaxespad=0, ncol=5, fontsize=14,
                       handletextpad=0.2, columnspacing=0.8)
            else:
                fig.legend(labs_int, bbox_to_anchor=(0.04, -0.148, 0.8, 0.2), borderaxespad=0, ncol=4, fontsize=14,
                       handletextpad=0.2, columnspacing=0.8)

            #fig.legend(labs_int, bbox_to_anchor=(0.1, -0.148, 0.8, 0.2), borderaxespad=0, ncol=4,fontsize=14,handletextpad=0.2,columnspacing=0.8)
            fig.text(0.04, 0.97, 'a)', fontsize=22)
            fig.text(0.04, 0.51, 'b)', fontsize=22)
            fig.tight_layout()
            fig.set_size_inches(14, 14)
            fig.savefig(path_folder + name, dpi=600)

        plot_concent_flux_per_ustar(Meng)


    if fig10==True:
        comparison_PSD_lower_upper_fidas_diff_flux_peru_star(psd_dataframe_lower, psd_dataframe_lower_mass,
                                                             psd_dataframe_upper, psd_dataframe_upper_mass, F_diffusive_nb,
                                                             F_diffusive_mass, u_star_law, dlogd,
                                                             lower_limit_PSD_bin, upper_limit_PSD_bin, 'only_positive',
                                                             'only_as_flux',path_folder,'Fig12_04082022',False)
        comparison_PSD_lower_upper_fidas_diff_flux_peru_star(psd_dataframe_lower, psd_dataframe_lower_mass,
                                                             psd_dataframe_upper, psd_dataframe_upper_mass, F_diffusive_nb,
                                                             F_diffusive_mass, u_star_law, dlogd,
                                                             lower_limit_PSD_bin, upper_limit_PSD_bin, 'only_positive',
                                                             'only_as_flux',path_folder,'Fig13_04082022',True)


    psd_dataframe_lower_avg_dlogd, psd_dataframe_lower_avg_dlogd_norm, se_psd_dataframe_lower_avg_dlogd, se_psd_dataframe_lower_avg_dlogd_norm, nb_samples_psd_dataframe_lower_avg= PSD_mean(psd_dataframe_lower, dlogd,10,'',only_normalization=False,last_col=True,lower_limit_PSD=True,upper_limit_PSD=False)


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
        plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Dry deposition flux', 'dN/dlogd (# m⁻²s⁻¹)','Norm. dN/dlogd',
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
                                                                    u_star_law, 'log_mean',
                                                                    path_folder, 'dN_dry_dep_flux.png')


        plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('Dry deposition flux', 'dM/dlogd (μgm⁻²s⁻¹)','Norm. dM/dlogd',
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
                                                                    u_star_la, 'log_mean',
                                                                    path_folder, 'dM_dry_dep_flux.png')


    def ratio_dry_dep_diff(deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd,deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4,deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6,deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd,deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4,deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6,F_diffusive_nb_wd_u_star_avg_dlogd,F_diffusive_nb_wd_u_star_avg_dlogd_4,F_diffusive_nb_wd_u_star_avg_dlogd_6,
                                                               F_diffusive_mass_wd_u_star_avg_dlogd,F_diffusive_mass_wd_u_star_avg_dlogd_4,F_diffusive_mass_wd_u_star_avg_dlogd_6,nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd,nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4,nb_samples_deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_6,nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4,nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd,nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4,nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6,lower_limit_PSD_bin,upper_limit_PSD_bin,diameters,
                                                                path_folder,ratio_minus, name):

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
            t = 1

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

        titles_subplots = ['Wind Dir.: (≥330º - ≤360º) & (≥0º - <150º)','Wind Dir.: (≥150º - <330º) ',]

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
                    else:
                        ax1.plot(diameters.diam_mean,deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd[i].iloc[j,:]/F_diffusive_nb_wd_u_star_avg_dlogd[i].iloc[j,:],linewidth=4, label='data', markersize=10, color=colors_lab[j-3])

            labs_int=[]
            for s, ind in enumerate(labels_u_star_intervals):
                labs_int.append(labels_u_star_intervals[s] + ',' + str(
                        nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[s+3, 0]))

            labs_int_reg=labs_int

            #####haboob 4 sept
            #colos=['dodgerblue','blue','darkblue']
            colos = [ 'silver','grey', 'black']
            for j in range(deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4[i].shape[0]):
                if ratio_minus == True:
                    ax1.plot(diameters.diam_mean, (deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4[i].iloc[j, :] /
                             (F_diffusive_nb_wd_u_star_avg_dlogd_4[i].iloc[j, :]-deposition_flux_nb_dry_dep_wd_u_star_avg_dlogd_4[i].iloc[j, :])), '-s',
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
                labs_hab = ['(0.31, 0.35]', '(0.35, 0.42]', '0.59']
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

            loc_legend1 = 2
            loc_legend2 = 6
            box1 = (0.005, 0.845)
            box2 = (0.005, 0.915)


            legend1=ax1.legend(labs_int_reg, title='                 Regular events \n Friction velocity (ms⁻¹), nb samples',title_fontsize=17,framealpha=1, frameon=True, fontsize=16, markerscale=1,
                           handletextpad=0.05,columnspacing=0.3,loc=loc_legend1, bbox_to_anchor=box1,ncol=2)
            legend2=ax1.legend(handles,labs_int, title='                       Haboobs \n Friction velocity (ms⁻¹), nb samples, date',title_fontsize=17,framealpha=1, frameon=True, fontsize=16, markerscale=1,
                           handletextpad=0.05,columnspacing=0.3,loc=loc_legend2, bbox_to_anchor=box2,ncol=2)
            ax1.add_artist(legend1)

            #ax1.axvline(x=mean_log_diam[t], color='darkred',linestyle='dashed',linewidth=4, zorder=0)
            ax1.axvline(x=diameters.diam_mean[lower_limit_PSD_bin], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
            #ax1.set_ylim(ymin_top, ymax_top)
            ax1.set_xlim(0.18, 19.2)
            plt.rc('ytick', labelsize=20)
            plt.rc('xtick', labelsize=20)
            ax1.grid(b=True, which='major', color='k', linestyle='-')
            ax1.grid(b=True, which='minor', color='grey', linestyle='--')
            ax1.yaxis.set_minor_locator(AutoMinorLocator())
            ax1.set_xscale('log')
            #ax1.set_yscale('log')
            #ax1.title.set_text(titles_subplots[i])
            ax1.set_title(titles_subplots[i],fontsize=22)
            ax1.set_xlabel('Mean diameter (µm)', fontsize=22)
            if ratio_minus==True:
                ax1.set_ylabel('Dry dep. flux / (Diff. flux-Dry dep. flux)', fontsize=22)
            else:
                ax1.set_ylabel('Dry dep. flux / Diff. flux', fontsize=22)


        fig.text(0.09,0.89,'a)', fontsize=22)
        fig.text(0.5,0.89,'b)', fontsize=22)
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
                           nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4,
                           nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd,
                           nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4,
                           nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6, lower_limit_PSD_bin,
                           upper_limit_PSD_bin, diameters,
                           path_folder, False,'ratio_dry_dep_diff_flux.png')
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
                           nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4,
                           nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd,
                           nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_4,
                           nb_samples_deposition_flux_mass_dry_dep_wd_u_star_avg_dlogd_6, lower_limit_PSD_bin,
                           upper_limit_PSD_bin, diameters,
                           path_folder, True,'ratio_dry_dep_diff_flux_minus_dep.png')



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
        plt.xlabel('Mean diameter (µm)',fontsize=15)
        plt.ylabel('$v_{drydep}$',fontsize=15)
        plt.legend(labels_u_star_intervals ,title='Friction velocity (ms⁻¹)')
        plt.gca().tick_params(labelsize=13)
        fig.tight_layout()
        fig.set_size_inches(8,6)
        fig.savefig(path_folder+name,bbox_inches='tight',dpi=200)

    if dry_dep_vel==True:
        dry_dep_vel_per_ustar(u_star_law, VDDP1,path_folder,'dry_dep_velocity.png')


paper1_whole_code(nb_group_int,lower_limit_PSD_bin, upper_limit_PSD_bin,corrected_val,limit_int,aggreg_int, fig02,fig03,fig04,fig05,fig06,fig0708, fig09,fig01appendix,fig02appendix)
















def plot_together_mean_PSDs_per_ustar_int(DN_kok, DM_kok, diam_kok,
                                          F_diffusive_nb_u_star_avg_dlogd_norm_lim_all,
                                          F_diffusive_mass_u_star_avg_dlogd_norm_lim_all,
                                          psd_dataframe_lower_u_star_avg_dlogd_norm_lim,
                                          psd_dataframe_lower_mass_u_star_avg_dlogd_norm_lim,
                                          psd_dataframe_upper_u_star_avg_dlogd_norm_lim,
                                          psd_dataframe_upper_mass_u_star_avg_dlogd_norm_lim, labels_intervals,
                                          diameters, path_folder, name):
    fig = plt.figure()
    spec = plt.GridSpec(ncols=2, nrows=5, height_ratios=[1, 1, 1, 1, 1], width_ratios=[0.5, 0.5], left=0.1,
                        right=0.95, top=0.98, bottom=0.03, hspace=0.02,
                        wspace=0.26)  # 6 columns evenly divides both 2 & 3
    all_axes = []
    for i in range(5):
        ax1 = fig.add_subplot(spec[i, 0])  # row 0 with axes spanning 2 cols on evens
        ax2 = fig.add_subplot(spec[i, 1])
        all_axes = all_axes + [ax1] + [ax2]

    gs_extra1 = plt.GridSpec(1, 1, top=0.912, bottom=0.803, left=0.130, right=0.34)
    gs_extra2 = plt.GridSpec(1, 1, top=0.912, bottom=0.803, left=0.736, right=0.946)
    gs_extra3 = plt.GridSpec(1, 1, top=0.722, bottom=0.613, left=0.130, right=0.34)
    gs_extra4 = plt.GridSpec(1, 1, top=0.722, bottom=0.613, left=0.736, right=0.946)
    gs_extra5 = plt.GridSpec(1, 1, top=0.531, bottom=0.422, left=0.130, right=0.34)
    gs_extra6 = plt.GridSpec(1, 1, top=0.531, bottom=0.422, left=0.736, right=0.946)
    gs_extra7 = plt.GridSpec(1, 1, top=0.340, bottom=0.231, left=0.130, right=0.34)
    gs_extra8 = plt.GridSpec(1, 1, top=0.340, bottom=0.231, left=0.736, right=0.946)
    gs_extra9 = plt.GridSpec(1, 1, top=0.149, bottom=0.040, left=0.130, right=0.34)
    gs_extra10 = plt.GridSpec(1, 1, top=0.149, bottom=0.040, left=0.736, right=0.946)
    extra_axes = []
    extra1 = fig.add_subplot(gs_extra1[0, 0])
    extra2 = fig.add_subplot(gs_extra2[0, 0])
    extra3 = fig.add_subplot(gs_extra3[0, 0])
    extra4 = fig.add_subplot(gs_extra4[0, 0])
    extra5 = fig.add_subplot(gs_extra5[0, 0])
    extra6 = fig.add_subplot(gs_extra6[0, 0])
    extra7 = fig.add_subplot(gs_extra7[0, 0])
    extra8 = fig.add_subplot(gs_extra8[0, 0])
    extra9 = fig.add_subplot(gs_extra9[0, 0])
    extra10 = fig.add_subplot(gs_extra10[0, 0])
    extra_axes = [extra1, extra2, extra3, extra4, extra5, extra6, extra7, extra8, extra9, extra10]
    for i in range(4):
        plt.setp(all_axes[i].get_xticklabels(), visible=False)

    # Top subplots
    k = 4
    t = 3
    for idx, i in enumerate(all_axes):
        if idx % 2 == 0:
            ax = all_axes[idx]
            j = idx + k
            ax.plot(diam_kok, DN_kok, '.-', markersize=1,
                    label='Kok, 2011', color='grey')
            ax.plot(diameters.diam_mean, F_diffusive_nb_u_star_avg_dlogd_norm_lim_all.loc[j, :], '.-',
                    markersize=4,
                    label='Diff. flux', color='blue')
            ax.plot(diameters.diam_mean, psd_dataframe_lower_u_star_avg_dlogd_norm_lim.loc[j, :], '.-',
                    markersize=4,
                    label='Lower fidas', color='red')
            ax.plot(diameters.diam_mean, psd_dataframe_upper_u_star_avg_dlogd_norm_lim.loc[j, :], '.-',
                    markersize=4,
                    label='Upper fidas', color='gold')
            ax.set_ylabel('Norm. dN/dlogd', fontsize=16)
            ax.set_ylim(bottom=5 * 10 ** -4, top=1)  # 5*10**-4, top=0.65
            # ax1.set_xlabel('Mean diameter', fontsize=16)
            plt.rc('ytick', labelsize=13)
            ax.grid(b=True, which='major', color='k', linestyle='-')
            ax.grid(b=True, which='minor', color='lightgrey', linestyle='--')
            ax.yaxis.set_minor_locator(AutoMinorLocator())
            ax.set_xscale('log')
            ax.set_yscale('log')
            if idx == 0:
                ax.legend(bbox_to_anchor=(0, 0.903, 2.25, 0.2), loc="upper left",
                          mode="expand", borderaxespad=0, ncol=4)
            if idx == 8:
                ax.set_xlabel('Mean diameter (µm)', fontsize=16, labelpad=-2)
            # ax.set_title(labels_intervals[j-4], fontsize=20)
            ax = extra_axes[idx]
            ax.plot(diam_kok, DN_kok, '.-', markersize=1,
                    label='Kok', color='grey')
            ax.plot(diameters.diam_mean, F_diffusive_nb_u_star_avg_dlogd_norm_lim_all.loc[j, :], '.-',
                    markersize=4,
                    label='F_diffusive', color='blue')
            ax.plot(diameters.diam_mean, psd_dataframe_lower_u_star_avg_dlogd_norm_lim.loc[j, :], '.-',
                    markersize=4,
                    label='Lower fidas', color='red')
            ax.plot(diameters.diam_mean, psd_dataframe_upper_u_star_avg_dlogd_norm_lim.loc[j, :], '.-',
                    markersize=4,
                    label='Upper fidas', color='gold')
            ax.set_ylim(bottom=5 * 10 ** -4, top=0.65)
            # ax1.set_xlabel('Mean diameter', fontsize=16)
            plt.rc('ytick', labelsize=13)
            plt.rc('xtick', labelsize=13)
            ax.tick_params(axis='y', which='major', pad=-3)
            ax.tick_params(axis='x', which='major', pad=-2)
            ax.grid(b=True, which='major', color='k', linestyle='-')
            ax.grid(b=True, which='minor', color='lightgrey', linestyle='--')
            ax.yaxis.set_minor_locator(AutoMinorLocator())
            ax.set_xscale('log')
            k = k - 1
        if idx % 2 != 0:
            ax = all_axes[idx]
            j = idx + t
            ax.plot(diam_kok, DM_kok, '.-', markersize=1,
                    label='Kok', color='grey')
            ax.plot(diameters.diam_mean, F_diffusive_mass_u_star_avg_dlogd_norm_lim_all.loc[j, :], '.-',
                    markersize=4,
                    label='F_diffusive_all', color='blue')
            ax.plot(diameters.diam_mean, psd_dataframe_lower_mass_u_star_avg_dlogd_norm_lim.loc[j, :], '.-',
                    markersize=4,
                    label='Lower fidas', color='red')
            ax.plot(diameters.diam_mean, psd_dataframe_upper_mass_u_star_avg_dlogd_norm_lim.loc[j, :], '.-',
                    markersize=4,
                    label='Upper fidas', color='gold')
            ax.set_ylabel('Norm. dM/dlogd', fontsize=16)
            if idx == 9:
                ax.set_xlabel('Mean diameter (µm)', fontsize=16, labelpad=-2)
            ax.set_ylim(bottom=5 * 10 ** -4, top=1)  # 7*10**-4, top=1.1
            # ax1.set_xlabel('Mean diameter', fontsize=16)
            plt.rc('ytick', labelsize=13)
            plt.rc('xtick', labelsize=13)
            ax.grid(b=True, which='major', color='k', linestyle='-')
            ax.grid(b=True, which='minor', color='lightgrey', linestyle='--')
            ax.yaxis.set_minor_locator(AutoMinorLocator())
            ax.set_xscale('log')
            ax.set_yscale('log')
            # ax.set_title(labels_intervals[j-4], fontsize=20)
            ax = extra_axes[idx]
            ax.plot(diam_kok, DM_kok, '.-', markersize=1,
                    label='Kok', color='grey')
            ax.plot(diameters.diam_mean, F_diffusive_mass_u_star_avg_dlogd_norm_lim_all.loc[j, :], '.-',
                    markersize=4,
                    label='F_diffusive_all', color='blue')
            ax.plot(diameters.diam_mean, psd_dataframe_lower_mass_u_star_avg_dlogd_norm_lim.loc[j, :], '.-',
                    markersize=4,
                    label='Lower fidas', color='red')
            ax.plot(diameters.diam_mean, psd_dataframe_upper_mass_u_star_avg_dlogd_norm_lim.loc[j, :], '.-',
                    markersize=4,
                    label='Upper fidas', color='gold')
            ax.tick_params(axis='y', which='major', pad=-3)
            ax.tick_params(axis='x', which='major', pad=-2)
            # ax1.set_xlabel('Mean diameter', fontsize=16)
            plt.rc('ytick', labelsize=13)
            plt.rc('xtick', labelsize=13)
            ax.grid(b=True, which='major', color='k', linestyle='-')
            ax.grid(b=True, which='minor', color='lightgrey', linestyle='--')
            ax.yaxis.set_minor_locator(AutoMinorLocator())
            ax.set_xscale('log')
            ax.set_ylim(bottom=5 * 10 ** -4, top=0.9)
            t = t - 1

    fig.text(0.257, 0.967, 'u* ϵ ' + str(labels_intervals[0]) + ' m/s', fontsize=16)
    fig.text(0.585, 0.967, 'u* ϵ ' + str(labels_intervals[0]) + ' m/s', fontsize=16)
    fig.text(0.257, 0.777, 'u* ϵ ' + str(labels_intervals[1]) + ' m/s', fontsize=16)
    fig.text(0.585, 0.777, 'u* ϵ ' + str(labels_intervals[1]) + ' m/s', fontsize=16)
    fig.text(0.257, 0.586, 'u* ϵ ' + str(labels_intervals[2]) + ' m/s', fontsize=16)
    fig.text(0.585, 0.586, 'u* ϵ ' + str(labels_intervals[2]) + ' m/s', fontsize=16)
    fig.text(0.257, 0.395, 'u* ϵ ' + str(labels_intervals[3]) + ' m/s', fontsize=16)
    fig.text(0.585, 0.395, 'u* ϵ ' + str(labels_intervals[3]) + ' m/s', fontsize=16)
    fig.text(0.27, 0.204, 'u* ϵ ' + str(labels_intervals[4]) + ' m/s', fontsize=16)
    fig.text(0.585, 0.204, 'u* ϵ ' + str(labels_intervals[4]) + ' m/s', fontsize=16)
    fig.tight_layout()
    fig.set_size_inches(10, 18)
    fig.savefig(path_folder + name, dpi=600)

    # plot_together_mean_PSDs_per_ustar_int(DN_kok, DM_kok, diam_kok,
    #                                      F_diffusive_nb_u_star_avg_dlogd_norm_lim,
    #                                      F_diffusive_mass_u_star_avg_dlogd_norm_lim,
    #                                      psd_dataframe_lower_u_star_avg_dlogd_norm_lim,
    #                                      psd_dataframe_lower_mass_u_star_avg_dlogd_norm_lim,
    #                                      psd_dataframe_upper_u_star_avg_dlogd_norm_lim,
    #                                      psd_dataframe_upper_mass_u_star_avg_dlogd_norm_lim, labels_u_star_intervals,
    #                                      diameters, path_folder,name_png)

    #We study what happens with the PSD when u*>0.4
    #PSD in number with finner mode
    psd_dataframe_lower_dlogd, psd_dataframe_lower_dlogd_norm, se_psd_dataframe_lower_dlogd, se_psd_dataframe_lower_dlogd_norm, nb_samples_psd_dataframe_lower= PSD_mean(psd_dataframe_lower, dlogd,'','',only_normalization=True,last_col=True,lower_limit_PSD=False,upper_limit_PSD=False)
    #PSD in mass with finner mode
    psd_dataframe_lower_mass_dlogd, psd_dataframe_lower_mass_dlogd_norm, se_psd_dataframe_lower_mass_dlogd, se_psd_dataframe_lower_mass_dlogd_norm, nb_samples_psd_dataframe_lower_mass= PSD_mean(psd_dataframe_lower_mass, dlogd,'','',only_normalization=True,last_col=True,lower_limit_PSD=False,upper_limit_PSD=False)

    #PSD in mass without finner mode
    psd_dataframe_lower_dlogd_lim, psd_dataframe_lower_dlogd_norm_lim, se_psd_dataframe_lower_dlogd, se_psd_dataframe_lower_dlogd_norm_lim, nb_samples_psd_dataframe_lower= PSD_mean(psd_dataframe_lower, dlogd,10,'',only_normalization=True,last_col=True,lower_limit_PSD=True,upper_limit_PSD=False)
    #PSD in mass without finner mode
    psd_dataframe_lower_mass_dlogd_lim, psd_dataframe_lower_mass_dlogd_norm_lim, se_psd_dataframe_lower_mass_dlogd, se_psd_dataframe_lower_mass_dlogd_norm_lim, nb_samples_psd_dataframe_lower_mass= PSD_mean(psd_dataframe_lower_mass, dlogd,10,'',only_normalization=True,last_col=True,lower_limit_PSD=True,upper_limit_PSD=False)

    plot_specific_PSD('Lower Fidas', psd_dataframe_lower_dlogd[u_star_law.u_star_law>0.4], psd_dataframe_lower_dlogd_norm_lim[u_star_law.u_star_law>0.4],
                      psd_dataframe_lower_mass_dlogd[u_star_law.u_star_law>0.4], psd_dataframe_lower_mass_dlogd_norm_lim[u_star_law.u_star_law>0.4],
                      diameters, path_folder, 'PSD_u_star_above_04')

    def plot_mean_PSD_per_interval_u_star_all_wind_sectors_norm_no_norm(title, lab_var_top,lab_var_bottom, psd_dataframe_lower_wd_u_star_avg_dlogd,
                                                                psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,diameters, labels_u_star_intervals, type_mean_diam,
                                                                path_folder, name):
        #title can be 'Upper fidas', 'Lower fidas' or 'Diffusive flux'
        #type_mean_diam=='mean' or type_mean_diam=='log_mean'
        #If we choose mean this means we use the intermediate value between the two ends of each size interval
        #if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
        mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
                    np.log(diameters.diam_max) - np.log(diameters.diam_min))

        # lab='dN/dlogd (# m⁻³)' or 'Norm. dN/dlogd' or 'dM/dlogd (μgm⁻³)' or 'Norm. dM/dlogd'

        if lab_var_top == 'dN/dlogd (# m⁻³)':
            y_top0 = 0.464
            y_bottom0 = 0.385
            y_top1 = 0.28
            y_bottom1 = 0.21
            x_left0 = 0.31
            x_right0 = 0.47
            x_left1 = 0.734
            x_right1 = 0.894
            ymin_top = 10 ** 4
            ymax_top = 4 * 10 ** 8
            colors_lab = ['purple', 'blue', 'cyan', 'green', 'yellow', 'orange', 'red', 'brown', 'grey']

        elif lab_var_top == 'dN/dlogd (# m⁻²s⁻¹)':
            y_top0 = 0.464
            y_bottom0 = 0.385
            y_top1 = 0.28
            y_bottom1 = 0.21
            x_left0 = 0.31
            x_right0 = 0.47
            x_left1 = 0.734
            x_right1 = 0.894
            ymin_top = 10 ** 2
            ymax_top = 3 * 10 ** 7
            colors_lab = ['yellow', 'orange', 'red', 'brown', 'grey']

        elif lab_var_top == 'dM/dlogd (μgm⁻³)':
            y_top0 = 0.464
            y_bottom0 = 0.380
            y_top1 = 0.28
            y_bottom1 = 0.196
            x_left0 = 0.16
            x_right0 = 0.325
            x_left1 = 0.584
            x_right1 = 0.749
            ymin_top = 7 * 10 ** (-3)
            ymax_top = 3 * 10 ** (4)
            colors_lab = ['purple', 'blue', 'cyan', 'green', 'yellow', 'orange', 'red', 'brown', 'grey']

        elif lab_var_top == 'dM/dlogd (μgm⁻²s⁻¹)':
            y_top0 = 0.464
            y_bottom0 = 0.380
            y_top1 = 0.28
            y_bottom1 = 0.196
            x_left0 = 0.16
            x_right0 = 0.325
            x_left1 = 0.584
            x_right1 = 0.749
            ymin_top = 10 ** (-4)
            ymax_top = 10 ** (3)
            colors_lab = ['yellow', 'orange', 'red', 'brown', 'grey']

        if lab_var_bottom == 'Norm. dN/dlogd':
            if title == 'Upper fidas' or title == 'Lower fidas':
                ymin_bottom = 1 * 10 ** (-3)
                ymax_bottom = 0.95
            if title == 'Diffusive flux':
                ymin_bottom = 3 * 10 ** (-4)
                ymax_bottom = 2
        elif lab_var_bottom == 'Norm. dM/dlogd':
            if title == 'Upper fidas' or title == 'Lower fidas':
                ymin_bottom = 1 * 10 ** (-3)
                ymax_bottom = 0.85
            if title == 'Diffusive flux':
                ymin_bottom = 4 * 10 ** (-4)
                ymax_bottom = 2

        if type_mean_diam == 'log_mean':
            diameters.diam_mean = mean_log_diam

        titles_subplots = ['Wind Dir.: (≥50º - <100º)', 'Wind Dir.: (≥100º - <150º)', 'Wind Dir.: (≥150º - <300º)',
                           'Wind Dir.: (≥300º - <360º) & (≥0º - <50º)']

        gs_top = plt.GridSpec(5, 2,hspace=0.07, height_ratios=[1,1,0.2,1,1])
        fig= plt.figure()
        all_axes=[]
        for i in range(0, 5):
            if i==2:
                continue
            else:
                axe0=fig.add_subplot(gs_top[i, 0])
                axe1=fig.add_subplot(gs_top[i, 1])

            all_axes =all_axes+ [axe0] + [axe1]

        for ax in all_axes[0:2]:
            plt.setp(ax.get_xticklabels(), visible=False)

        for ax in all_axes[4:6]:
            plt.setp(ax.get_xticklabels(), visible=False)

        gs_extra1 = plt.GridSpec(1, 1, top=y_top0,bottom=y_bottom0, left=x_left0,right=x_right0)
        gs_extra2 = plt.GridSpec(1, 1, top=y_top0,bottom=y_bottom0, left=x_left1,right=x_right1)
        gs_extra3 = plt.GridSpec(1, 1, top=y_top1,bottom=y_bottom1, left=x_left0,right=x_right0)
        gs_extra4 = plt.GridSpec(1, 1, top=y_top1,bottom=y_bottom1, left=x_left1,right=x_right1)

        extra_axes = []
        extra1=fig.add_subplot(gs_extra1[0, 0])
        extra2=fig.add_subplot(gs_extra2[0, 0])
        extra3=fig.add_subplot(gs_extra3[0, 0])
        extra4=fig.add_subplot(gs_extra4[0, 0])
        extra_axes = [extra1,extra2,extra3,extra4]

        # Top subplots
        for i in range(0,4):
            ax1=all_axes[i]
            for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd[i].shape[0]):
                if title=='Diffusive flux':
                    if j==0 or j==1 or j==2 or j==3:
                        continue
                    else:
                        ax1.plot(diameters.diam_mean,psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j,:], '.-', markersize=4, color=colors_lab[j-4])
                if title == 'Upper fidas' or title =='Lower fidas':
                    ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], '.-',
                             markersize=4, color=colors_lab[j])

            ax1.axvline(x=mean_log_diam[3], color='darkred',linestyle='dashed',linewidth=4)
            ax1.axvline(x=mean_log_diam[10], color='darkblue', linestyle='dashed', linewidth=4)
            ax1.set_ylabel(lab_var_top, fontsize=20)
            ax1.set_ylim(ymin_top, ymax_top)
            ax1.set_xlim(0.18, 18)
            plt.rc('ytick', labelsize=18)
            plt.rc('xtick', labelsize=18)
            ax1.grid(b=True, which='major', color='k', linestyle='-')
            ax1.grid(b=True, which='minor', color='grey', linestyle='--')
            ax1.yaxis.set_minor_locator(AutoMinorLocator())
            ax1.set_xscale('log')
            ax1.set_yscale('log')
            ax1.title.set_text(titles_subplots[i])
            if i==3 or i==2:
                ax1.set_xlabel('Mean diameter', fontsize=20)
            if i==3:
                ax1.legend(labels_u_star_intervals, title='Friction velocity (m/s)',title_fontsize=16,framealpha=1, frameon=True, fontsize=16, markerscale=4,
                           handletextpad=0.1,loc='best', ncol=2)

        # Bottom subplots
        for i in range(4,8):
            ax1=all_axes[i]
            for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-4][i].shape[0]):
                if title=='Diffusive flux':
                    if j==0 or j==1 or j==2 or j==3:
                        continue
                    else:
                        ax1.plot(diameters.diam_mean,psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-4].iloc[j,:], '.-', markersize=4, color=colors_lab[j-4])
                if title == 'Upper fidas' or title =='Lower fidas':
                    ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-4].iloc[j, :], '.-',
                             markersize=4, color=colors_lab[j])


            ax1.set_ylabel(lab_var_bottom, fontsize=20)
            ax1.set_ylim(ymin_bottom, ymax_bottom)
            ax1.set_xlim(0.18, 18)
            plt.rc('ytick', labelsize=18)
            plt.rc('xtick', labelsize=18)
            ax1.grid(b=True, which='major', color='k', linestyle='-')
            ax1.grid(b=True, which='minor', color='grey', linestyle='--')
            ax1.yaxis.set_minor_locator(AutoMinorLocator())
            ax1.set_xscale('log')
            #ax1.set_yscale('log')
            ax1.title.set_text(titles_subplots[i-4])
            if i==6 or i==7:
                ax1.set_xlabel('Mean diameter', fontsize=20)

        # Extra subplots
        for i in range(0,4):
            ax1=extra_axes[i]
            for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].shape[0]):
                if title == 'Diffusive flux':
                    if j == 0 or j == 1 or j == 2 or j == 3:
                        continue
                    else:
                        ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 4].iloc[j, :],
                                 '.-', markersize=4, color=colors_lab[j-4])
                if title == 'Upper fidas' or title =='Lower fidas':
                    ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 4].iloc[j, :], '.-',
                             markersize=4, color=colors_lab[j])

            #ax1.set_ylabel(lab_var_bottom, fontsize=20)
            ax1.set_ylim(ymin_bottom, ymax_bottom)
            ax1.set_xlim(0.18, 18)
            plt.rc('ytick', labelsize=18)
            plt.rc('xtick', labelsize=18)
            ax1.grid(b=True, which='major', color='k', linestyle='-')
            ax1.grid(b=True, which='minor', color='grey', linestyle='--')
            ax1.yaxis.set_minor_locator(AutoMinorLocator())
            ax1.set_xscale('log')
            ax1.set_yscale('log')


        fig.text(0.09,0.89,'a)', fontsize=20)
        fig.text(0.09,0.48,'b)', fontsize=20)
        fig.suptitle(title, fontsize=26,y=0.92)
        fig.tight_layout()
        fig.set_size_inches(21,29.7)
        fig.savefig(path_folder+name,bbox_inches='tight')

    plot_mean_PSD_per_interval_u_star_all_wind_sectors_norm_no_norm('Lower fidas', 'dN/dlogd (# m⁻³)','Norm. dN/dlogd',
                                                                psd_dataframe_lower_wd_u_star_avg_dlogd, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,diameters,
                                                                labels_intervals, 'log_mean',
                                                                path_folder, 'PSD_dN_dNnorm_lower_fidas.png')


    plot_mean_PSD_per_interval_u_star_all_wind_sectors_norm_no_norm('Lower fidas', 'dM/dlogd (μgm⁻³)','Norm. dM/dlogd',
                                                                psd_dataframe_lower_mass_wd_u_star_avg_dlogd, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim,diameters,
                                                                labels_intervals, 'log_mean',
                                                                path_folder, 'PSD_dM_dMnorm_lower_fidas.png')

    plot_mean_PSD_per_interval_u_star_all_wind_sectors_norm_no_norm('Upper fidas', 'dN/dlogd (# m⁻³)','Norm. dN/dlogd',
                                                                psd_dataframe_upper_wd_u_star_avg_dlogd, psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim,diameters,
                                                                labels_intervals, 'log_mean',
                                                                path_folder, 'PSD_dN_dNnorm_upper_fidas.png')


    plot_mean_PSD_per_interval_u_star_all_wind_sectors_norm_no_norm('Upper fidas', 'dM/dlogd (μgm⁻³)','Norm. dM/dlogd',
                                                                psd_dataframe_upper_mass_wd_u_star_avg_dlogd, psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim,diameters,
                                                                labels_intervals, 'log_mean',
                                                                path_folder, 'PSD_dM_dMnorm_upper_fidas.png')

    #For Diffusive flux we only plot from friction vel >0.2m/s
    labels_intervals = ['(0.2, 0.25]', '(0.25, 0.3]', '(0.3, 0.35]', '(0.35, 0.4]', '(0.4, 1.0]']
    plot_mean_PSD_per_interval_u_star_all_wind_sectors_norm_no_norm('Diffusive flux', 'dN/dlogd (# m⁻²s⁻¹)','Norm. dN/dlogd',
                                                                F_diffusive_nb_wd_u_star_avg_dlogd_all, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_all,diameters,
                                                                labels_intervals, 'log_mean',
                                                                path_folder, 'PSD_dN_dNnorm_diff_flux_pos&negval.png')

    plot_mean_PSD_per_interval_u_star_all_wind_sectors_norm_no_norm('Diffusive flux', 'dM/dlogd (μgm⁻²s⁻¹)','Norm. dM/dlogd',
                                                                F_diffusive_mass_wd_u_star_avg_dlogd_all, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_all,diameters,
                                                                labels_intervals, 'log_mean',
                                                                path_folder, 'PSD_dM_dMnorm_diff_flux_pos&negval.png')

    plot_mean_PSD_per_interval_u_star_all_wind_sectors_norm_no_norm('Diffusive flux', 'dN/dlogd (# m⁻²s⁻¹)','Norm. dN/dlogd',
                                                                F_diffusive_nb_wd_u_star_avg_dlogd_pos, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_pos,diameters,
                                                                labels_intervals, 'log_mean',
                                                                path_folder, 'PSD_dN_dNnorm_diff_flux_posval.png')

    plot_mean_PSD_per_interval_u_star_all_wind_sectors_norm_no_norm('Diffusive flux', 'dM/dlogd (μgm⁻²s⁻¹)','Norm. dM/dlogd',
                                                                F_diffusive_mass_wd_u_star_avg_dlogd_pos, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_pos,diameters,
                                                                labels_intervals, 'log_mean',
                                                                path_folder, 'PSD_dM_dMnorm_diff_flux_posval.png')


    ggplot() + geom_line(data=dfn, aes(x=x, y=y), colour="blue", size=0.5) +
    coord_trans(xtrans="log10", ytrans="log10") +
    xlab("Dd (um)") + ylab("Normalized dNd/dlnDd") +
    scale_x_continuous(breaks=c(0.2, 1, 10, 20)) +  # ,limits=c(0.2,20)) +
    scale_y_continuous(breaks=c(0.0001, 0.001, 0.01, 0.1, 1)) +  # ,limits=c(0.0001,1)) +
    theme(axis.text.y = element_text(size=14)) +
    theme(axis.text.x = element_text(size=14)) +
    theme(axis.title.y = element_text(size=15)) +
    theme(axis.title.x = element_text(size=15)) +
    ggtitle("Kok emitted size distribution")


    dev.copy2pdf(file="number_distribution_kok_model_all.pdf")

    # volume distribution dV/dlnD

    integrand < - function(x)
    {(1 / 2) * (1 + erf(log(x / 3.4) / (sqrt(2) * log(3)))) * exp(-(x / 12) ^ 3)}
    results < - integrate(integrand, lower=0, upper=20)

    eqv < - function(x)
    {(x / (2 *as.numeric(results[1])))*(1 + erf(log(x / 3.4) / (sqrt(2) * log(3)))) * exp(-(x / 12) ^ 3)}
    trans_eqv = sapply(c(20:2000) / 100, eqv)

    dfv = data.frame(x=c(20:2000) / 100, y = trans_eqv)

    ggplot() + geom_line(data=dfv, aes(x=x, y=y), colour="blue", size=0.5) +
    coord_trans(xtrans="log10", ytrans="log10") +
    xlab("Dd (um)") + ylab("Normalized dVd/dlnDd") +
    scale_x_continuous(breaks=c(0.2, 1, 10, 20)) +  # ,limits=c(0.2,20)) +
    scale_y_continuous(breaks=c(0.0001, 0.001, 0.01, 0.1, 1)) +  # ,limits=c(0.0001,1)) +
    theme(axis.text.y = element_text(size=14)) +
    theme(axis.text.x = element_text(size=14)) +
    theme(axis.title.y = element_text(size=15)) +
    theme(axis.title.x = element_text(size=15)) +
    ggtitle("Kok emitted size distribution")


if cut_10microns == True:  # when we want to normalize the PSD removing the finner mode and until 10 microns
    # We remove the finner mode and cut in 10 microns to normalize the PSD
    psd_dataframe_lower_wd, psd_dataframe_lower_wd_dlogd_lim, psd_dataframe_lower_wd_dlogd_norm_lim, psd_dataframe_lower_mass_wd, psd_dataframe_lower_mass_wd_dlogd_lim, psd_dataframe_lower_mass_wd_dlogd_norm_lim = psd_classified_per_wd(
        psd_dataframe_lower, psd_dataframe_lower_mass, sdir_avg15min, limits_sectors, dlogd, lower_limit_PSD_bin,
        upper_limit_PSD_bin,
        only_normalization=True, last_col=True, lower_limit_PSD=True, upper_limit_PSD=True)

else:  # We only want to remove the finner mode to normalize the PSD
    psd_dataframe_lower_wd, psd_dataframe_lower_wd_dlogd_lim, psd_dataframe_lower_wd_dlogd_norm_lim, psd_dataframe_lower_mass_wd, psd_dataframe_lower_mass_wd_dlogd_lim, psd_dataframe_lower_mass_wd_dlogd_norm_lim = psd_classified_per_wd(
        psd_dataframe_lower, psd_dataframe_lower_mass, sdir_avg15min, limits_sectors, dlogd, lower_limit_PSD_bin, '',
        only_normalization=True, last_col=True, lower_limit_PSD=True, upper_limit_PSD=False)

    plt.figure()
    plt.plot(F_diffusive_mass_without_heavy_correction.Cn
    plt.scatter(Q_avg15min[Q_avg15min.Q_santri4_bf<10**(-5)].index,F_diffusive_mass_without_heavy_correction.loc[Q_avg15min[Q_avg15min.Q_santri4_bf<10**(-5)].index].Cn_mass,color='red')
    dateFmt = md.DateFormatter('%d%b')
    xlocator = md.HourLocator(byhour=[12])
    hours = md.DayLocator(interval=1)  # mark every day at 00min
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.gca().set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index) - 1])
    plt.ylabel('u*(m/s)')
    plt.gca().xaxis.set_major_formatter(dateFmt)
    plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker






    # Upper fidas per wind direction
    psd_dataframe_upper_wd, psd_dataframe_upper_wd_dlogd, psd_dataframe_upper_wd_dlogd_norm, psd_dataframe_upper_mass_wd, psd_dataframe_upper_mass_wd_dlogd, psd_dataframe_upper_mass_wd_dlogd_norm = psd_classified_per_wd(
        psd_dataframe_upper, psd_dataframe_upper_mass, sdir_avg15min, limits_sectors, dlogd, '', '',
        only_normalization=True, last_col=True, lower_limit_PSD=False, upper_limit_PSD=False)
    # We remove the finner mode to normalize the PSD
    psd_dataframe_upper_wd, psd_dataframe_upper_wd_dlogd_lim, psd_dataframe_upper_wd_dlogd_norm_lim, psd_dataframe_upper_mass_wd, psd_dataframe_upper_mass_wd_dlogd_lim, psd_dataframe_upper_mass_wd_dlogd_norm_lim = psd_classified_per_wd(
        psd_dataframe_upper, psd_dataframe_upper_mass, sdir_avg15min, limits_sectors, dlogd, lower_limit_PSD_bin, '',
        only_normalization=True, last_col=True, lower_limit_PSD=True, upper_limit_PSD=False)
    # We remove the finner mode and cut in 10 microns to normalize the PSD
    # psd_dataframe_upper_wd, psd_dataframe_upper_wd_dlogd_lim2, psd_dataframe_upper_wd_dlogd_norm_lim2, psd_dataframe_upper_mass_wd, psd_dataframe_upper_mass_wd_dlogd_lim2, psd_dataframe_upper_mass_wd_dlogd_norm_lim2=psd_classified_per_wd(psd_dataframe_upper,psd_dataframe_upper_mass,sdir_avg15min,limits_sectors,dlogd,lower_limit_PSD_bin,upper_limit_PSD_bin,only_normalization=True,last_col=True,lower_limit_PSD=True,upper_limit_PSD=True)
    # Upper fidas per wind direction and per u_star
    # First we separate data according to wind direction and u_star
    psd_dataframe_upper_wd_u_star, psd_dataframe_upper_mass_wd_u_star = psd_per_wind_direction_per_u_star_or_zeta(
        psd_dataframe_upper_wd, psd_dataframe_upper_mass_wd, indexes_timestamps, limits_sectors)
    # Mean PSD per wind direction and per u_star
    # Then we calculate the mean per wind direction and u_star normalizing with the finner mode and without it
    psd_dataframe_upper_wd_u_star_avg_dlogd, psd_dataframe_upper_wd_u_star_avg_dlogd_norm, psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_upper_wd_u_star_avg_dlogd, se_psd_dataframe_upper_wd_u_star_avg_dlogd_norm, se_psd_dataframe_upper_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_upper_wd_u_star_avg_dlogd = psd_wd_u_star_or_zeta_avg(
        psd_dataframe_upper_wd_u_star, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps,
        upper_limit_PSD=False)
    psd_dataframe_upper_mass_wd_u_star_avg_dlogd, psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm, psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd, se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm, se_psd_dataframe_upper_mass_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_upper_mass_wd_u_star_avg_dlogd = psd_wd_u_star_or_zeta_avg(
        psd_dataframe_upper_mass_wd_u_star, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps,
        upper_limit_PSD=False)
