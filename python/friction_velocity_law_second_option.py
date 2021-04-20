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
#Stull, 1988
#To estimate the mean wind speed <U> as a function of height. z. above the ground, we
#speculate that the following variables are relevant: surface stress (represented by the friction velocity. u*),
# and surface roughness (represented by the aerodynamic roughness length, zo)'
#Applying Buckingham Pi Theory:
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


# Integration of eqs [1] and [2] with respect to height yields the velocity and potential temp. profiles in the form:
# using the definition of the roughness length u(z0)=0 is:
# u(z)-u(z0)=u(z)=u*/k [lnz/z0 - psi_m(z/L)]
# theta(z)-theta(z0)= theta*/k* * [lnz/z0 - psi_h(z/L)]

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
# psi_m = -ln[(sigma²+1)(sigma0+1)² / (sigma²+1)(sigma+1)²] - 2*[tan⁻1(sigma)-tan⁻1 (sigma0)]]
# where sigma=(1-15z/L)^(1/4)  sigma0=(1-15zo/L)^(1/4)  Businger (1971)
# where sigma=(1-19,3z/L)^(1/4)  sigma0=(1-19,3zo/L)^(1/4)  Businger (1971)+ Högström(1988)
# psi_h = 0,74/k * [ln(z/z0)+2*ln((lambda0-1)/(lambda+1))]
# where lambda=(1-9z/L)^(1/2)  lambda0=(1-9zo/L)^(1/4)  Businger (1971)
# psi_h = 0,95/k * [ln(z/z0)+2*ln((lambda0-1)/(lambda+1))]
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
rho = 1.2                              # air density [kg/m³]; constant? --> I have calculated it with data from campaign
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
ust_complete = [[] for _ in range(wspd_avg15min.shape[0])]
z0_complete = [[] for _ in range(wspd_avg15min.shape[0])]
zeta_ref_complete = [[] for _ in range(wspd_avg15min.shape[0])]
wth_control_group = [[] for _ in range(wspd_avg15min.shape[0])]
for i in range(wspd_avg15min.shape[0]):
    print(i)
    ust[i] = 0.1 # first guess
    z0[i] = 0.01 # first guess
    ust_old = 9999
    z0_old = 9999
    wth[i] = 200 / (rho * cp)  # first guess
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
            else:
                ust[i] = np.nan
                z0[i] = np.nan

            print(ust[i])
            print(z0[i])


            ust_complete[i].append(ust[i])
            z0_complete[i].append(z0[i])

            L[i] = L_total.L_3m[i]
            zeta_ref[i] = 2/L[i]
            sim_type = 'Högstrom' #Similarity function type it can be 'Businger' or 'Högstrom'
            psi_m['0.4'][i], psi_h['0.4'][i] = psi_m_and_psi_h(0.4, L[i], z0[i],sim_type)
            psi_m['0.8'][i], psi_h['0.8'][i] = psi_m_and_psi_h(0.8, L[i], z0[i],sim_type)
            psi_m['2'][i], psi_h['2'][i] = psi_m_and_psi_h(2, L[i], z0[i],sim_type)
            psi_m['5'][i], psi_h['5'][i] = psi_m_and_psi_h(5, L[i], z0[i],sim_type)
            psi_m['10'][i], psi_h['10'][i] = psi_m_and_psi_h(10, L[i], z0[i],sim_type)


            #hfx[i] = rho * cp * wth_old[i]

        else:
            ust[i] = np.nan
            z0[i] = np.nan



    hfx[i] = rho*cp*wth_old[i]

