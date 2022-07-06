#!/usr/bin/env python

import pandas as pd
import numpy as np
import netCDF4 as nc4
from netCDF4 import Dataset as nc
import matplotlib.pyplot as plt
import numpy.ma as ma
import datetime
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
from matplotlib.ticker import AutoMinorLocator
import numpy as np
import matplotlib.cm as cm
from scipy import stats
import math
from sklearn.linear_model import LinearRegression
from Open_netcdf_files import open_datalogger_netcdf
from plots import plot_variables, type_plot, plot_twovariables, plot_two_general_variables
from Open_netcdf_files import open_friction_vel_netcdf, open_psd_level2_netcdf, open_datalogger_netcdf, open_any_netcdf
from windrose import WindroseAxes, clean
from windrose import WindAxes
from wind_direction_mean_functions import wind_components, mean_sdir

#We load temperature (t)
t = open_datalogger_netcdf(path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/rtd_temp/t.nc', Freq='1S', dat_nb=1)
t = t.replace(-9999, np.nan)
#t = t.loc['2019-09-05 00:00:00':'2019-09-09 00:00:00']
#t = t.loc['2019-09-02 18:00:00':'2019-10-01 08:00:00']

#We do a 15-min average
t_avg15min = t.resample('15min',label='right').mean() #from 00:00:00.00 to 00:14:59.98

#We load air density (rho)
rho = open_datalogger_netcdf(path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/air_density/rho.nc', Freq='1S', dat_nb=1)
rho = rho.replace(-9999, np.nan)
#p = p.loc['2019-09-05 00:00:00':'2019-09-09 00:00:00']
#p = p.loc['2019-09-02 18:00:00':'2019-10-01 08:00:00']
#We do a 15-min average
rho_avg15min = rho.resample('15min',label='right').mean() #from 00:00:00.00 to 00:14:59.98

#We load pressure (p)
p = open_datalogger_netcdf(path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/barometer/p015.nc', Freq='1S', dat_nb=1)
p = p.replace(-9999, np.nan)
#p = p.loc['2019-09-05 00:00:00':'2019-09-09 00:00:00']
#p = p.loc['2019-09-02 18:00:00':'2019-10-01 08:00:00']
#We do a 15-min average
p_avg15min = p.resample('15min',label='right').mean() #from 00:00:00.00 to 00:14:59.98

#We load wind speed (wspd)
wspd = open_datalogger_netcdf(path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/2dsonics/wspd.nc', Freq='1S', dat_nb=1)
wspd = wspd.replace(-9999, np.nan)
#wspd = wspd.loc['2019-09-05 00:00:00':'2019-09-09 00:00:00']
#wspd = wspd.loc['2019-09-02 18:00:00':'2019-10-01 08:00:00']
#We do a 15-min average
wspd_avg15min = wspd.resample('15min',label='right').mean() #from 00:00:00.00 to 00:14:59.98

#We load wind direction (sdir)
sdir = open_datalogger_netcdf(path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/2dsonics/sdir.nc', Freq='1S', dat_nb=1)
sdir = sdir.replace(-9999, np.nan)
#sdir = sdir.loc['2019-09-05 00:00:00':'2019-09-09 00:00:00']
#sdir = sdir.loc['2019-09-02 18:00:00':'2019-10-01 08:00:00']

#We calculate the wind components for each height at 1s resolution
wind_comp_004=wind_components(wspd.wspd004,sdir.sdir004)
wind_comp_008=wind_components(wspd.wspd008,sdir.sdir008)
wind_comp_02=wind_components(wspd.wspd02,sdir.sdir02)
wind_comp_05=wind_components(wspd.wspd05,sdir.sdir05)
wind_comp_10=wind_components(wspd.wspd10,sdir.sdir10)

wind_comp = pd.concat([wind_comp_004,wind_comp_008,wind_comp_02,wind_comp_05,wind_comp_10], axis=1)
wind_comp.columns=['U_004','V_004','U_008','V_008','U_02','V_02','U_05','V_05','U_10','V_10']
del wind_comp_02, wind_comp_008, wind_comp_004, wind_comp_10, wind_comp_05
sdir_avg15min = mean_sdir(wind_comp) #We calculate 15min avg wind direction of 2 sonics


#We load long-wave out (radout)
radout = open_datalogger_netcdf(path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/radiometer/radout.nc', Freq='1S', dat_nb=1)
radout = radout.replace(-9999, np.nan)
#radout = radout.loc['2019-09-05 00:00:00':'2019-09-09 00:00:00']
#radout = radout.loc['2019-09-02 18:00:00':'2019-10-01 08:00:00']

#We calculate skin temperature from radiometer data
tground =(radout/(5.67*10**(-8)))**(1/4) #surface temperature [K] using radiometer equation from manual https://s.campbellsci.com/documents/us/manuals/nr01.pdf
tground = tground.rename(columns = {'radout':'Tsurf'})
tground_avg15min = tground.resample('15min',label='right').mean() #from 00:00:00.00 to 00:14:59.98


########## LAW OF THE WALL  METHOD TO CALCULATE FRICTION VELOCITY ##########################################
#Stull, 1988 pp361
#To estimate the mean wind speed <U> as a function of height. z. above the ground, we
#speculate that the following variables are relevant: surface stress (represented by the friction velocity. u*),
# and surface roughness (represented by the aerodynamic roughness length, zo)'
#Applying Buckingham Pi Theory:
#Arya pp 160; Kaimal and Finnigan pp16
#dU/dz = (u* / z k) * phi_m  [1]
#dtheta/dz = (theta* / z k) * phi_h  [2]
# where phi_m and phi_h are the universal or similarity functions for momentum and sensible heat fluxes
#Presently the universal functions derived from the kansas experiment of 1968 by Businger et al (1971) and later modified
#by Högström (1988) are widely used. Högström (1988) considered important criticisms of the kansas experiment (i.e: wind
#measurements (Wieringa, 1980) and has recalculated the von kárman constant from k=0.35 to the presently used value of 0.4

#According to Businger et al (1971) phi_m and phi_h(universal functions) are:
# Stable: for 0<z/L<1 --> phi_m = 1+4.7*z/L     phi_h=0,74 + 4,7z/L
# Unstable: for -2<z/L<0 --> phi_m = (1-15z/L)^(-1/4)  phi_h=0,74*(1-9z/L)⁻1/2

#Based on Businger et al (1971) phi_m and phi_h(universal functions) but recalculated for k=0.4 by Högström:
# Stable: for 0<z/L<1 --> phi_m = 1+6*z/L  phi_h=0,95 + 7,8z/L
# Unstable: for -2<z/L<0 --> phi_m = (1-19.3z/L)^(-1/4)   phi_h=0,95*(1-11,6z/L)⁻1/2

#Arya, pp.166; Foken pp48
# Integration of eqs [1] and [2] with respect to height yields the velocity and potential temp. profiles in the form:
# using the definition of the roughness length u(z0)=0 is:
# u(z)-u(z0)=u(z)=u*/k [lnz/z0 - psi_m(z/L)]
# theta(z)-theta(z0)= theta*/k* * [lnz/z0 - psi_h(z/L)]
#theta(z0) is the extrapolated temperature at z=z0

#where psi_m and psi_h are different similarity functions related to phi_m (similarity function for momentum flux) and phi_h (for sensible heat flux) as:
#psi_m(zeta)=integral[1-phi_m(zeta)]dzeta/zeta  limits of integral upper=z/L lower=zo/L
#psi_h(zeta)=integral[1-phi_h(zeta)]dzeta/zeta  limits of integral upper=z/L lower=zo/L
#For smooth and moderately rough surfaces zo/L is quite small and the lower limit of integration can essentially be replaced by zero


#<U> = (u * / k) * [ln(z / z0) - psi_m(z/L)]
#<U> = (u*/k)*[ln(z)-psi_m(z/L)]-(u*/k)*lnz0=A*[ln(z)-psi_m(z/L)]+B
#u*=k*A  where A is the slope
#z0=exp(-B/A)  where B is the intercept

# psi_m and psi_h based on Businger (1971):
# For stable conditions z/L>0 : psi_m = -4,7*z/L    psi_h = 0,26ln(z/z0)-4,7*z/L
# For unstable conditions z/L <=0 : psi_m = 2*np.log((1+x)/2)+np.log((1+x**2)/2)-2*(np.arctan(x))+np.pi/2 where x=(1-(15z/L))1/4  # Expression from Paulson, 1970
# psi_h=2*ln((1+y²)/2) where y = 0,74*(1-9z/L)^1/4

# psi_m and psi_h based on Businger (1971)+ Högström(1988) are:
# For stable conditions z/L>0 : psi_m = -6*z/L    psi_h = 0,05ln(z/z0)-7,8*z/L
# For unstable conditions z/L <=0 : psi_m = 2*np.log((1+x)/2)+np.log((1+x**2)/2)-2*(np.arctan(x))+np.pi/2 where x=(1-(19,3z/L))1/4  # Expression from Paulson, 1970
# psi_h=2*ln((1+y²)/2) where y = 0,95*(1-11,6z/L)^1/4
# Last equations for a given Richardson number corresponds with a more than one value of za/L. Nickerson and Smiley (1975) proposed a new expression but it had
# problem when z/L was very small. Benoît (1977) based on Businger (1971)corrected this issue:
# psi_m = -ln[(sigma0²+1)(sigma0+1)² / (sigma²+1)(sigma+1)²] - 2*[tan⁻1(sigma)-tan⁻1 (sigma0)]]
# where sigma=(1-15z/L)^(1/4)  sigma0=(1-15zo/L)^(1/4)  Businger (1971)
# where sigma=(1-19,3z/L)^(1/4)  sigma0=(1-19,3zo/L)^(1/4)  Businger (1971)+ Högström(1988)
# psi_h = 0,74/k * [ln(z/z0)+2*ln((lambda0+1)/(lambda+1))]
# where lambda=(1-9z/L)^(1/2)  lambda0=(1-9zo/L)^(1/4)  Businger (1971)
# psi_h = 0,95/k * [ln(z/z0)+2*ln((lambda0+1)/(lambda+1))]
# where lambda=(1-11,6z/L)^(1/2)  lambda0=(1-11,6zo/L)^(1/4)  Businger (1971)+ Högström(1988)



# This way for unstable conditions:
# U(z) = u*/k [ln(z/zo)+ln[(sigma²+1)(sigma0+1)² / (sigma²+1)(sigma+1)²] + 2*[tan⁻1(sigma)-tan⁻1 (sigma0)]]
# theta(z)-theta(z0)/theta*= y/k *[ln(z/z0)+2ln(lambda0+1/lambda + 1)]
#y=0.74 for Businger and y=0.95 for Högstrom
#To express equation above as: theta(z)-theta(z0)/theta* = 1/k *[ln(z/zo)-psi_h]
#psi_h=0.26*ln(z/zo)-1.48*ln(lambda0+1/lambda + 1) #Businger
#psi_h=0,05*ln(z/z0)-1.9*ln(lambda0+1/lambda + 1) #Högstrom


def psi_m_and_psi_h(z, L, z0,sim_type):
    # sim_type= Similarity function type  sim_type == 'Businger' or sim_type== 'Högstrom'
    zeta = z/L
    zeta0= z0/L

    if zeta>0:   #stable conditions(L > 0)
        if sim_type=='Businger':
            psi_m= -4.7*zeta #Following Businger (1971)
            psi_h = 0.26*np.log(z/z0) - 4.7*zeta
        if sim_type=='Högstrom':
            psi_m = -6*zeta  #Following Businger+Högström(1988)
            psi_h = 0.05*np.log(z/z0) - 7.8*zeta

    else:   # neutral (L -> infinity) and unstable (L < 0)  u=u*/k* [ln(z/z0)-psi_m] We apply Benoit(1977) expressions
        if sim_type=='Businger':
            sigma = (1-(15*zeta))**(1/4)
            sigma0 = (1-(15*zeta0))**(1/4)
            psi_m = -np.log(((sigma0**2+1)*((sigma0+1)**2))/((sigma**2+1)*((sigma+1)**2)))-2*(np.arctan(sigma)-np.arctan(sigma0))
            lambd = (1-(9*zeta))**(1/2)
            lambda0 = (1-(9*zeta0))**(1/2)
            psi_h = 0.26*np.log(z/z0)-1.48*np.log((lambda0+1)/(lambd + 1))

        if sim_type=='Högstrom':
            sigma = (1-(19.3*zeta))**(1/4)
            sigma0 = (1-(19.3*zeta0))**(1/4)
            psi_m = -np.log(((sigma0**2+1)*((sigma0+1)**2))/((sigma**2+1)*((sigma+1)**2)))-2*(np.arctan(sigma)-np.arctan(sigma0))
            lambd = (1 - (11.6 * zeta)) ** (1 / 2)
            lambda0 = (1 - (11.6 * zeta0)) ** (1 / 2)
            psi_h = 0.05* np.log(z / z0) - 1.9 * np.log((lambda0 + 1) / (lambd + 1))

    return psi_m, psi_h

#constants for wst calculation
#rho = 1.2                              # air density [kg/m³]; constant? --> I have calculated it with data from campaign so better to use that file
cp = 1004                            #[J kg-1 K-1] = [W s kg-1 K-1] = [m2 s-2 K-1]
heights_wind = [0.4, 0.8, 2, 5, 10]          #Heights for wind sensors
heights_temp = [1,2,4,8]                     #Heights for temp sensors
kappa = 0.4
Rd = 287  #universal gas constant for dry air, [J kg-1 K-1]
g = 9.81 #Gravity
zref = heights_temp[1]   #I chose 2m as reference height as we have both temp and wind data and we can compare with eddy cov method at 1 and 3m
tref = t_avg15min['t02']+273.15        #[K] temperature at reference height
theta = (tref)*(1000/p_avg15min['p015'])**(Rd/cp) #potential temperature at reference height
theta = pd.DataFrame(theta, columns=['theta'])
#plot_variables(theta,'theta','[K]',2,path_folder,'theta_avg_15min_whole_campaign.png')

#START ITERATIONS
# fit log wind profile assuming neutral conditions as a first guess; then correct for stability
ust = [None]*(wspd_avg15min.shape[0])
z0 = [None]*(wspd_avg15min.shape[0])
wth = [None]*(wspd_avg15min.shape[0])
wth_old = [None]*(wspd_avg15min.shape[0])
hfx = [None]*(wspd_avg15min.shape[0])
L = [None]*(wspd_avg15min.shape[0])
zeta_ref = [None]*(wspd_avg15min.shape[0])
psi_m = pd.DataFrame(index=wspd_avg15min.index, columns=['0.4','0.8','2','5','10'])
psi_h = pd.DataFrame(index=wspd_avg15min.index, columns=['0.4','0.8','2','5','10'])
Ch = pd.DataFrame(index=wspd_avg15min.index, columns=['Ch'])
aerres = pd.DataFrame(index=wspd_avg15min.index, columns=['aerres'])
ust_complete = [[] for _ in range(wspd_avg15min.shape[0])]
z0_complete = [[] for _ in range(wspd_avg15min.shape[0])]
zeta_ref_complete = [[] for _ in range(wspd_avg15min.shape[0])]
wth_control_group = [[] for _ in range(wspd_avg15min.shape[0])]

u_pred = [None]*(wspd_avg15min.shape[0])
dif_pred = [None]*(wspd_avg15min.shape[0])

for i in range(wspd_avg15min.shape[0]):
    print(i)
    ust[i] = 0.1 # first guess
    z0[i] = 0.01 # first guess
    ust_old = 9999
    z0_old = 9999
    wth[i] = 200 / (rho_avg15min.rho005[i] * cp)  # first guess
    uiterations = 0
    print(ust[i])
    ust_complete[i].append(ust[i])
    z0_complete[i].append(z0[i])

    while (abs(ust_old - ust[i]) > 0.01*abs(ust_old)) and (abs(z0_old - z0[i]) > 0.01*abs(z0_old)):
        print('first while')
        print(uiterations)
        if (wspd_avg15min.wspd10[i]>wspd_avg15min.wspd05[i]) and (wspd_avg15min.wspd05[i]>wspd_avg15min.wspd02[i]) and (wspd_avg15min.wspd02[i]>wspd_avg15min.wspd008[i]) and (wspd_avg15min.wspd008[i]>wspd_avg15min.wspd004[i])and (wspd_avg15min.wspd02[i]>1.11):
            if (uiterations >= 50):
                print('More than 50 iterations')
                break
            #if (abs(ust_old - ust[i]) > 0.01*abs(ust_old)) and (z0[i] < 1*10**(-4) or ust[i] < 0.1) and (uiterations >= 10):
            #    print('break now')
            #    break

            uiterations = uiterations + 1
            ust_old = ust[i]
            z0_old = z0[i]

            if (uiterations == 1):
                x = np.array(np.log(heights_wind)).reshape((-1, 1))
                y = wspd_avg15min.iloc[i, 0:5]
            else:
                x = np.array(np.log(heights_wind)-np.array(psi_m.iloc[i,0:5])).reshape((-1, 1))
                y = wspd_avg15min.iloc[i, 0:5]

            if np.count_nonzero(np.isnan(y)) == 0 and np.count_nonzero(np.isnan(x.astype(float))) == 0:
                model = LinearRegression().fit(x, y)
                intercept = model.intercept_  # intercept
                slope = (model.coef_).item()  # slope
                ust[i] = kappa * slope
                z0[i] = np.exp(-intercept / slope)
                u_pred[i] = slope * x.reshape((1,-1)) + intercept
                dif_pred[i] = (abs(100 - (u_pred[i] * 100 / np.array(y)))).mean()
            else:
                ust[i] = np.nan
                z0[i] = np.nan

            print(ust[i])
            print(z0[i])


            ust_complete[i].append(ust[i])
            z0_complete[i].append(z0[i])

            #Now we compute hfx (wth) and L using ust
            iterations = 0
            wth_old[i] = 9999
            wth_control = []
            wth_control.append(wth[i])
            while abs(wth_old[i]-wth[i]) > 0.01*abs(wth_old[i]):
                if (iterations >= 50):
                    print('More than 50 iterations')
                    break

                print('second while')
                iterations = iterations + 1
                wth_old[i] = wth[i]
                L[i] = (-theta['theta'][i]*ust[i]**3)/(kappa*g*wth[i])
                zeta_ref[i] = 2/L[i] #zeta_ref=z/L=2/L because we chose z_ref=2m
                sim_type = 'Högstrom' #Similarity function type it can be 'Businger' or 'Högstrom'
                psi_m['0.4'][i], psi_h['0.4'][i] = psi_m_and_psi_h(0.4, L[i], z0[i],sim_type)
                psi_m['0.8'][i], psi_h['0.8'][i] = psi_m_and_psi_h(0.8, L[i], z0[i],sim_type)
                psi_m['2'][i], psi_h['2'][i] = psi_m_and_psi_h(2, L[i], z0[i],sim_type)
                psi_m['5'][i], psi_h['5'][i] = psi_m_and_psi_h(5, L[i], z0[i],sim_type)
                psi_m['10'][i], psi_h['10'][i] = psi_m_and_psi_h(10, L[i], z0[i],sim_type)

                Ch['Ch'][i] = (kappa**2)/((np.log(zref/z0[i])-psi_m['2'][i])*(np.log(zref/z0[i])-psi_h['2'][i]))
                aerres['aerres'][i] = 1/(Ch['Ch'][i]*wspd_avg15min['wspd02'][i])
                wth[i] = (tground_avg15min['Tsurf'][i]-tref[i])/aerres['aerres'][i]
                wth_control.append(wth[i])
                print(iterations)
                print(wth[i])
                print(abs(wth_old[i]-wth[i]))
                print(0.01*abs(wth_old[i]))
                #if (L[i]>1 or L[i]<-0.2 ):
                #    print('L is >1 or <-0.2')
                #    break

            wth_control_group[i].append(wth_control)
            hfx[i] = rho_avg15min.rho005[i] * cp * wth_old[i] #We calculate sensible heat flux in [W m-2]
            #if wth[i] > 0:
            #    wst[i] = ((g / theta[i]) * wth[i] * pblh[i]) ** (1 / 3)  # [m s - 1]
            #else:
            #    wst[i] = -((g / theta[i]) * abs(wth[i]) * pblh[i]) ** (1 / 3)  # [m s - 1]
        else:
            ust[i] = np.nan
            z0[i] = np.nan
            wth_old[i] = np.nan
            hfx[i] = np.nan
            #wst[i] = np.nan
            #if wth[i] > 0 :
            #    wst[i] = ((g / theta[i]) * wth[i] * pblh[i])**(1/3)  #[m s - 1]
            #else:
            #    wst[i] = -((g / theta[i]) * abs(wth[i]) * pblh[i])**(1/3)  #[m s - 1]

#We convert the results to dataframes
ust=pd.DataFrame(ust)
ust.index=wspd_avg15min.index
ust.columns=['u_star_law']
z0=pd.DataFrame(z0)
z0.index=wspd_avg15min.index
z0.columns=['z0_law']
hfx=pd.DataFrame(hfx)
hfx.index=wspd_avg15min.index
hfx.columns=['hfx_law']
zeta_ref=pd.DataFrame(zeta_ref)
zeta_ref.index=wspd_avg15min.index
zeta_ref.columns=['2/L']
L=pd.DataFrame(L)
L.index=wspd_avg15min.index
L.columns=['L']



dif_pred =pd.DataFrame(dif_pred)
dif_pred.index=wspd_avg15min.index
dif_pred.columns=['diff']


###z/L>2 and <-10
hfx.loc[zeta_ref.iloc[np.where((zeta_ref<2) & (zeta_ref>-10))].index]

filter_zeta=zeta_ref.iloc[np.where((zeta_ref['2/L']<2) & (zeta_ref['2/L']>-10))].index
ust_filter_zeta = ust.loc[filter_zeta]
ust_filter_zeta = ust_filter_zeta.reindex(pd.date_range(start=wspd_avg15min.index[0], end=wspd_avg15min.index[-1],
                                                freq='15min'))  # Filling the gaps with NaN
hfx_filter_zeta = hfx.loc[filter_zeta]
hfx_filter_zeta = hfx_filter_zeta.reindex(pd.date_range(start=wspd_avg15min.index[0], end=wspd_avg15min.index[-1],
                                                freq='15min'))  # Filling the gaps with NaN
z0_filter_zeta = z0.loc[filter_zeta]
z0_filter_zeta = z0_filter_zeta.reindex(pd.date_range(start=wspd_avg15min.index[0], end=wspd_avg15min.index[-1],
                                                freq='15min'))  # Filling the gaps with NaN
###Difference between predicted wind and measurement > 10%
filter_dif = dif_pred.iloc[np.where((dif_pred['diff'] < 10))].index
ust_filter_dif = ust.loc[filter_dif]
ust_filter_dif = ust_filter_dif.reindex(pd.date_range(start=wspd_avg15min.index[0], end=wspd_avg15min.index[-1],
                                                freq='15min'))  # Filling the gaps with NaN
hfx_filter_dif = hfx.loc[filter_dif]
hfx_filter_dif = hfx_filter_dif.reindex(pd.date_range(start=wspd_avg15min.index[0], end=wspd_avg15min.index[-1],
                                                freq='15min'))  # Filling the gaps with NaN
z0_filter_dif = z0.loc[filter_dif]
z0_filter_dif = z0_filter_dif.reindex(pd.date_range(start=wspd_avg15min.index[0], end=wspd_avg15min.index[-1],
                                                freq='15min'))  # Filling the gaps with NaN

###Two filters: z/L>2 and <-10 + Difference between predicted wind and measurement > 10%

filter_zeta_dif = zeta_ref.iloc[np.where((zeta_ref['2/L']<2) & (zeta_ref['2/L']>-10) & (dif_pred['diff'] < 10))].index
ust_filter_zeta_dif = ust.loc[filter_zeta_dif]
ust_filter_zeta_dif = ust_filter_zeta_dif.reindex(pd.date_range(start=wspd_avg15min.index[0], end=wspd_avg15min.index[-1],
                                                freq='15min'))  # Filling the gaps with NaN
hfx_filter_zeta_dif = hfx.loc[filter_zeta_dif]
hfx_filter_zeta_dif = hfx_filter_zeta_dif.reindex(pd.date_range(start=wspd_avg15min.index[0], end=wspd_avg15min.index[-1],
                                                freq='15min'))  # Filling the gaps with NaN
z0_filter_zeta_dif = z0.loc[filter_zeta_dif]
z0_filter_zeta_dif = z0_filter_zeta_dif.reindex(pd.date_range(start=wspd_avg15min.index[0], end=wspd_avg15min.index[-1],
                                                freq='15min'))  # Filling the gaps with NaN

u_star_law = open_friction_vel_netcdf(path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/u_star_law.nc')
u_star_law  = u_star_law .replace(-9999, np.nan)

hfx_law = open_friction_vel_netcdf(path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/hfx_law.nc')
hfx_law  = hfx_law .replace(-9999, np.nan)

z0_law = open_friction_vel_netcdf(path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/z0_law.nc')
z0_law  = z0_law .replace(-9999, np.nan)

zeta_law = open_friction_vel_netcdf(path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/zeta_law.nc')
zeta_law  = zeta_law .replace(-9999, np.nan)

L_law = open_friction_vel_netcdf(path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/L_law.nc')
L_law  = L_law .replace(-9999, np.nan)


L_ec = open_friction_vel_netcdf(path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/L_ec.nc')
L_ec  = L_ec.replace(-9999, np.nan)

u_star_ec = open_friction_vel_netcdf(path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/u_star_ec.nc')
u_star_ec  = u_star_ec.replace(-9999, np.nan)

plt.figure()

plt.plot(hfx.index, hfx_filter_dif, label='Filtering wspd_pred > 10%', color='orange')
plt.plot(hfx_filter_zeta.index, hfx_filter_zeta, label='Filtering z/L>2 and z/L<-10', color='green')
plt.ylim(-100,700)
dateFmt = md.DateFormatter('%d%b')
xlocator = md.HourLocator(byhour=[12])
hours = md.DayLocator(interval=1)  # mark every day at 00min
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.gca().set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index) - 1])
#plt.xticks(rotation=30)
plt.gca().xaxis.set_major_formatter(dateFmt)
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
plt.ylabel('hfx', fontsize=15)
plt.rc('ytick', labelsize=10)
plt.rc('xtick', labelsize=10)
plt.yticks(fontsize=10)
plt.xticks(fontsize=10)
leg=plt.legend(framealpha=0.3, frameon=True, fontsize=28, markerscale=14)
leg_lines = leg.get_lines()
plt.setp(leg_lines, linewidth=8)

zeta_ref_special=wspd_avg15min.loc[heatf_copy.iloc[np.where(heatf_copy>500)].index]


ust.to_pickle("~/Documents/Cristina/M_HAMID/ust_law_2.pkl")
z0.to_pickle("~/Documents/Cristina/M_HAMID/z0_law_2.pkl")
ust.index=wspd_avg15min.index
ust.columns=['ust_ec']
indexes_ustbelow01=np.squeeze(np.where(ust.ust_ec<0.01))
for i in indexes_ustbelow01:
    plt.plot(ust_complete[i])
friction_velocities.to_pickle("~/Documents/Cristina/M_HAMID/friction_velocities.pkl")
plt.plot(wspd_avg15min.index, L, label='LW_method', color='magenta')
plt.plot(friction_velocities.index, L_1m_total.L_1m, label='EC_method_1m', color='red')
plt.plot(friction_velocities.index, L_3m_total.L_3m, label='EC_method_3m', color='orange')

plt.plot(wspd_avg15min.index, -hfx, label='LW_method', color='magenta')


###Test when there are too many iterations
for i in range(2745):
    plt.plot(ust_complete[i])

plt.ylabel('u*', fontsize=20)
plt.xlabel('Number of iterations')
plt.ylim(0,25)

plt.ylim(0,0.4)
plt.ylabel('z0')
plt.xlabel('Time')

plt.plot(wspd_avg15min.index, ust, label='LW_method', color='magenta')
dateFmt = md.DateFormatter('%d%b')
xlocator = md.HourLocator(byhour=[12])
hours = md.DayLocator(interval=1)  # mark every day at 00min
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.gca().set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index) - 1])
plt.xticks(rotation=30)
plt.gca().xaxis.set_major_formatter(dateFmt)
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
plt.ylabel('u*', fontsize=32)
plt.rc('ytick', labelsize=12)
plt.rc('xtick', labelsize=12)
plt.yticks(fontsize=16)
plt.xticks(fontsize=16)
plt.legend(framealpha=0.3, frameon=True, fontsize=28, markerscale=8)

###Wind profile and predicted wind when hfx>500 and diff<3%
wspd_special=wspd_avg15min.loc[heatf_copy.iloc[np.where(heatf_copy>500)].index]
u_pred_special=u_pred.loc[heatf_copy.iloc[np.where(heatf_copy>500)].index]

wdp_pred=[]
for i in np.array(u_pred_special.iloc[0,:])[0][0]:
    wdp_pred.append(i)
plt.figure()
plt.plot(wdp_pred)
plt.plot(wspd_special.iloc[0])


#Check the initial wind friction values assuming logarithmic profile
#wspd_avg15min.index[np.where(wspd_avg15min.wspd008<wspd_avg15min.wspd004 and wspd)]
heights_wind = [0.4, 0.8, 2, 5, 10]   #Heights for wind sensors
kappa=0.4
ust = [None]*(wspd_avg15min.shape[0])
z0 = [None]*(wspd_avg15min.shape[0])
u_pred = [None]*(wspd_avg15min.shape[0])
dif_pred = [None]*(wspd_avg15min.shape[0])
for i in range(wspd_avg15min.shape[0]):
    x = np.array(np.log(heights_wind)).reshape((-1, 1))
    y = wspd_avg15min.iloc[i, 0:5]

    if np.count_nonzero(np.isnan(y)) == 0 and np.count_nonzero(np.isnan(x.astype(float))) == 0:
        model = LinearRegression().fit(x, y)
        intercept = model.intercept_  # intercept
        slope = (model.coef_).item()  # slope
        ust[i] = kappa * slope
        z0[i] = np.exp(-intercept / slope)
        u_pred[i]=slope*np.array(heights_wind)+intercept
        dif_pred[i]=(abs(100 - (u_pred[i] * 100 / y))).mean()
    else:
        ust[i] = np.nan
        z0[i] = np.nan

ust=pd.DataFrame(ust, columns=['ust'])
ust.index=wspd_avg15min.index

neg_val=ust.iloc[np.where(ust.ust<0)] #Find negative friction velocity values

wspd_neg=wspd_avg15min.loc[neg_val.index] # Find wind speeds associated to these negative friction velocity values
con1= wspd_neg.iloc[np.where(wspd_neg.wspd004>wspd_neg.wspd008)]
con2 =wspd_neg.iloc[np.where(wspd_neg.wspd008>wspd_neg.wspd02)]
con3 =wspd_neg.iloc[np.where(wspd_neg.wspd02>wspd_neg.wspd05)]
con4 =wspd_neg.iloc[np.where(wspd_neg.wspd05>wspd_neg.wspd10)]


#Plot an example of wind profile
i=neg_val.index[2]
x = np.array(np.log(heights_wind)).reshape((-1, 1))
y = wspd_avg15min.loc[i]

plt.scatter(x,y)
# plot regression line
plt.plot(x, slope * x + intercept, color='brown', linewidth=2)
# regression equations
plt.text(y.min(), y.max(), 'y={:.2f}*x+{:.2f} '.format(slope, intercept),
         color='brown', fontweight='bold',
         size=15)
plt.xlabel('ln(z)')
plt.ylabel('wspd_avg15min (m/s)')


path_folder='/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/radiometer_surf_temp/'
plot_variables(tground_avg15min,'Tsurf','[ºC]',2,path_folder,'surf_temp_whole_campaign.png')

##Check all variables first
path_folder='/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/friction_velocity/iterative_procedure/'
plot_variables(p_avg15min,'p015','[hPa]',2,path_folder,'p_avg_15min_whole_campaign.png')
plot_variables(t_avg15min,'t02','[ºC]',2,path_folder,'t02_avg_15min_whole_campaign.png')
plot_variables(tground,'Tsurf','[K]',2,path_folder,'t_ground_avg_15min_whole_campaign.png')
plot_variables(wspd_avg15min,'wspd02','[m/s]',2,path_folder,'wspd02_avg_15min_whole_campaign.png')


#We first check the differences between psi_m and psi_h for a range of zeta=z/L values
heights = [0.2,0.4,2,5,10]
u_start = 0.1
kappa = 0.4
z0 = 0.1
u_tot_ins = []
for i in heights:
    x = (1 - (19.3*i/1))**(1/4)
    u = (u_start/kappa)*(np.log(i/z0)-2*np.log((1+x)/2)-np.log((1+x**2)/2)+2*(np.arctan(x))-(np.pi)/2)
    u_tot_ins.append(u)

#plt.plot(u_tot,heights)
#plt.plot(u_tot_ins,heights)
#plt.yscale('log')



zeta = np.linspace(-10,2,10000)
z = 2
L = z/zeta
z0 = 0.01
zeta0 = z0/L

def test_psi_m_and_psi_h(sim_type):
    psi_m_complete = []
    psi_h_complete = []
    for l in L:
        psi_m, psi_h = psi_m_and_psi_h(z, l, z0,sim_type)
        psi_m_complete.append(psi_m)
        psi_h_complete.append(psi_h)

    return psi_m_complete, psi_h_complete

psi_m_complete_hogstrom, psi_h_complete_hogstrom = test_psi_m_and_psi_h('Högstrom')
psi_m_complete_businger, psi_h_complete_businger = test_psi_m_and_psi_h('Businger')
dat= pd.DataFrame({'zeta':zeta, 'psi_m_hog': psi_m_complete_hogstrom, 'psi_h_hog': psi_h_complete_hogstrom, 'psi_m_bus': psi_m_complete_businger, 'psi_h_bus':psi_h_complete_businger})
path_folder='/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/friction_velocity/'
#plot_two_general_variables(dat,'zeta','psi_m_hog','psi_m_bus', 'psi_m',path_folder,-12,5,'psi_m_busvshogs.png')
#plot_two_general_variables(dat,'zeta','psi_h_hog','psi_h_bus', 'psi_h',path_folder,-12,5,'psi_h_busvshogs.png')




#Let's explore now the wind direction for each friction velocity value
ust=pd.DataFrame(ust, columns=['ust'])
ust.index=wspd_avg15min.index

z0=pd.DataFrame(z0, columns=['z0'])
z0.index=wspd_avg15min.index

index_ust_nan = ust['ust'].index[ust['ust'].apply(np.isnan)]
sdir_avg15min_without_nan = sdir_avg15min
sdir_avg15min_without_nan.loc[index_ust_nan] = np.nan
sdir_avg15min_without_nan = sdir_avg15min_without_nan.dropna()
ust_without_nans = ust.dropna()


index_z0_nan = z0['z0'].index[z0['z0'].apply(np.isnan)]
sdir_avg15min_without_nan = sdir_avg15min
sdir_avg15min_without_nan.loc[index_z0_nan] = np.nan
sdir_avg15min_without_nan = sdir_avg15min_without_nan.dropna()
z0_without_nans = z0.dropna()


def plot_windrose(dataframe_wspd, dataframe_sdir, wspd_var, sdir_var,lab_height):
    new_labels = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]
    ax = WindroseAxes.from_ax(theta_labels=new_labels)
    ax.bar(np.array(dataframe_sdir[sdir_var]),np.array(dataframe_wspd[wspd_var]), normed=True, opening=0.8, edgecolor='white')
    ax.set_legend(title=wspd_var,decimal_places=3)
    ax.tick_params('both', labelsize=30)
    plt.setp(ax.get_legend().get_texts(), fontsize='20')  # for legend text
    plt.setp(ax.get_legend().get_title(), fontsize='20')  # for legend title
    ax.set_title(lab_height, fontsize=30)

def hist_windrose(dataframe_wspd, dataframe_sdir, wspd_var, sdir_var, lab_height):
    ax = WindroseAxes.from_ax()
    ax.bar(np.array(dataframe_sdir[sdir_var]),np.array(dataframe_wspd[wspd_var]), normed=True, nsector=16)
    table = ax._info['table']
    wd_freq = np.sum(table, axis=0)
    direction = ax._info['dir']
    wd_freq = np.sum(table, axis=0)
    del ax.bar
    plt.bar(np.arange(16), wd_freq, align='center')
    xlabels = ('N', '', 'N-E', '', 'E', '', 'S-E', '', 'S', '', 'S-O', '', 'O', '', 'N-O', '')
    xticks = arange(16)
    gca().set_xticks(xticks)
    draw()
    gca().set_xticklabels(xlabels)
    draw()

plot_windrose(ust_without_nans, sdir_avg15min_without_nan, 'ust', 'sdir10','10 m')
plot_windrose(z0_without_nans, sdir_avg15min_without_nan, 'z0', 'sdir10','2 m')
hist_windrose(z0_without_nans, sdir_avg15min_without_nan, 'z0', 'sdir10','2 m')


def plot_psi_m(psi_m):

    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    #plt.scatter(datalogger1.index, datalogger1['w01'], label='w01 at 1m', marker='.',s=2)
    plt.plot(psi_m.index, psi_m['0.4'], '.-', markersize=2, color=(252/255, 209/255, 197/255), label='psi_m at 0.4m')
    plt.plot(psi_m.index, psi_m['0.8'], '.-', markersize=2, color=(112/255, 160/255, 205/255),label='psi_m at 0.8m')
    plt.plot(psi_m.index, psi_m['2'], '.-', markersize=2,color=(178/255, 178/255, 178/255), label='psi_m at 2m')
    plt.plot(psi_m.index, psi_m['5'], '.-', markersize=2, color=(128/255, 205/255, 193/255),label='psi_m at 5m')
    plt.plot(psi_m.index, psi_m['10'], '.-', markersize=2, color=(153/255, 0/255, 2/255),label='psi_m at 10m')
    #plt.plot(friction_velocity_EC.index, friction_velocity_EC['u*_3m_surf'], '.-', markersize=2, label='u*_3m_surf')
    #plt.ylim(-10, 10) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('Psi_m',fontsize=16)
    plt.ylim(-100,100)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    plt.tight_layout()
    fig.set_size_inches(16, 10)






plt.xlabel('Date')
plt.ylim(-0.2,1)


plt.plot(z0)
plt.ylim(-0.2,1)
plt.ylabel('z0')
plt.xlabel('Time')



gradient_method = pd.DataFrame({'ust': ust, 'z0': z0, 'L': L, 'hfx': hfx, 'wth': wth, 'theta':theta})
gradient_method.index = wspd_avg15min.index

path_folder='/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/friction_velocity/iterative_procedure/'
plot_variables(gradient_method,'ust','[m/s]',2,path_folder,'ust_law_wall_bus.png')
plot_variables(gradient_method,'L','',2,path_folder,'L_law_wall_bus.png')
plot_variables(gradient_method,'theta','[K]',2,path_folder,'theta_law_wall_hog.png')
path_folder='/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/surface_fluxes/'
plot_variables(gradient_method,'hfx','[W m⁻2]',2,path_folder,'hfx_law_wall_hog.png')
plot_variables(gradient_method,'wth','[W m⁻2]',2,path_folder,'wth_law_wall_hog.png')

gradient_method_17and19=gradient_method.loc['2019-09-10 00:00:00':'2019-09-12 00:00:00']


path_u='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev2/friction_vel/u_star_3m.nc'
path_L_3m='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev2/friction_vel/L_3m_new_filter.nc'
path_L_1m='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev2/friction_vel/L_1m_new_filter.nc'
u_star_3m = open_friction_vel_netcdf(path_u)
L_3m = open_friction_vel_netcdf(path_L_3m)
L_1m = open_friction_vel_netcdf(path_L_1m)
u_star_3m = u_star_3m.replace(-9999, np.nan)
u_star_3m_17and19=u_star_3m .loc['2019-09-10 00:00:00':'2019-09-12 00:00:00']
L_3m = L_3m.replace(-9999, np.nan)
L_1m = L_1m.replace(-9999, np.nan)

path_folder='/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/friction_velocity/'
plot_variables(u_star_3m,'u_star_3m','[m/s]',2,path_folder,'ust_ec.png')
plot_twovariables(gradient_method_17and19,u_star_3m_17and19,'ust','u_star_3m','[m/s]',2,path_folder,'ust_10_12_ec_law.png')


#stability=z/L  We calculate stability parameter z/L taking into account L at 3m
stability=pd.DataFrame()
stability['0.4m']= 0.4/L03
stability['0.8m']= 0.8/L03
stability['2m']= 2/L03
stability['5m']= 5/L03
stability['10m']= 10/L03
psi_m=pd.DataFrame()
psi_m['0.4m']= stab_function(stability, '0.4m')
psi_m['0.8m']=stab_function(stability, '0.8m')
psi_m['2m']=stab_function(stability, '2m')
psi_m['5m']=stab_function(stability, '5m')
psi_m['10m']=stab_function(stability, '10m')
psi_m.index= friction_velocity_1m.index

heights=[0.4, 0.8, 2, 5, 10]
log_heights=np.log(heights)
#Phi=lnz - psi_m
phi=pd.DataFrame()
phi['0.4m']= log_heights[0]-psi_m['0.4m']
phi['0.8m']= log_heights[1]-psi_m['0.8m']
phi['2m']= log_heights[2]-psi_m['2m']
phi['5m']= log_heights[3]-psi_m['5m']
phi['10m']= log_heights[4]-psi_m['10m']

def friction_vel_law_wall(phi, wspd_avg15min):
    friction_vel_law=[]
    z0=[]
    ##<U> = (u * / k) * [ln(z / z0) - psi_m]
    for i in range(len(phi)):
        if i==138:
            u_star=np.nan
            z_length=np.nan
            friction_vel_law.append(u_star)
            z0.append(z_length)
        else:
            x = np.array(phi.iloc[i, ]).reshape((-1, 1))
            y = wspd_avg15min.iloc[i,0:5]
            model = LinearRegression().fit(x, y)
            intercept=model.intercept_  # intercept
            slope= (model.coef_).item()  # slope
            k=0.4 #Von karman constant
            u_star=k*slope
            z_length=np.exp(-intercept/slope)
            friction_vel_law.append(u_star)
            z0.append(z_length)
    return friction_vel_law, z0

friction_vel_law, z0 = friction_vel_law_wall(phi, wspd_avg15min)
friction_vel_law= pd.Series(friction_vel_law)
friction_vel_law.index= friction_velocity_1m.index

