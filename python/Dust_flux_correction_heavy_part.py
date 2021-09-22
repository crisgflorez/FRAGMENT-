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
from calculations_PSD import PSD_in_mass
from plots_PSD import plot_total_dust_flux_nb_per_bin, plot_total_dust_flux_mass_per_bin, plot_total_dust_flux_nb, plot_total_dust_flux_mass

######We first calculate terminal velocity for each diameter#######
#Constants
viscosity=1.45*10**(-5)  #kinematic viscosity in m²/s
rho_dust=2500  # dust density=2500 kg/m³
rho_air=1.2 #air density=1.2 kg/m³
#rho_air = open_datalogger_netcdf(path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/air_density/rho.nc', Freq='1S', dat_nb=1)
#rho_air = rho_air.replace(-9999, np.nan)
density_ratio= (rho_dust-rho_air)/rho_air  #particle-to-air density ratio defined as rho_dust/rho_air in kg/m³

gravity=9.8 #in m/s²
#We read the diameters of the fidas
path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_fidas1_15avg_20191001_101500_filtered.nc'
psd_fidas1_avg15, diameters = open_psd_level2_netcdf(path)
del psd_fidas1_avg15
#We calculate mean_log_diameter for each interval
mean_log_diam=(diameters.diam_max - diameters.diam_min)/(np.log(diameters.diam_max)-np.log(diameters.diam_min))

# As we use the 1second resolution of air_density, we have 1s density ratios and there are 78 size intervals
# So terminal velocity is a matrix of timestamps x 78
#terminal_vel_dataframe = pd.DataFrame()
#for idx, i in enumerate(mean_log_diam):
#    print(i, idx)
#    terminal_vel_dataframe[idx] = (density_ratio.rho005 * gravity * ((i * 10 ** (-6)) ** 2)) / (18 * viscosity)

#assuming air_density constant
terminal_vel_cte=(density_ratio*gravity*((mean_log_diam*10**(-6))**2))/(18*viscosity)
terminal_vel_cte=pd.DataFrame(terminal_vel_cte).T

#terminal_vel_mean= terminal_vel_dataframe.mean(skipna=True, axis=0)
plt.figure()
plt.plot(mean_log_diam, terminal_vel_mean)
plt.yscale("log")
plt.xscale("log")
plt.xlabel("Mean_log_diam (µm)", fontsize=16)
plt.ylabel("Terminal velocity (m/s)", fontsize=16)
dateFmt = md.DateFormatter('%d%b')
xlocator = md.HourLocator(byhour=[12])
hours = md.DayLocator(interval=1)  # mark every day at 00min
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.gca().set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index) - 1])
plt.gca().xaxis.set_major_formatter(dateFmt)
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

plt.figure()
plt.plot(w01w01, color='red', label='w01w01')
plt.plot(w03w03, color='blue', label='w03w03')
plt.legend()
plt.ylabel('w variance (m²/s²)', fontsize=16)



plt.figure()
plt.plot(mean_log_diam,correction_heavy_1m_mean, color='red', label='1m')
plt.plot(mean_log_diam,correction_heavy_1m_cte_mean, color='green', label='1m_density=cte')
plt.plot(mean_log_diam,correction_heavy_3m_mean, color='blue', label='3m')
plt.legend()
plt.ylabel('Mean heavy particle correction', fontsize=16)
plt.xlabel("Mean_log_diam (µm)", fontsize=16)



########################################################################################
########################################################################################
#STEP 1: ESTIMATE DIFFUSIVE FLUX
# correction_heavy= (1+(bheta² * w_t² / (sigma_w)²)⁻(1/2)
# dif_conc_mass = concen_lower-concen_upper in micrograms/m³
# F_diffusive=Correction_heavy_part* u_star * k_von_karman*  (dif_conc_nb) / (ln(z_upper/z_lower)-psi_m(z_upper/ L)+psi_m (z_lower/L)

#We start calculating the term dif_conc_mass
#We open netcdf files of PSD from fidas1_upper and fidas2_lower
#PSD are in particles/cm³
#Specify the path of the file that you want to open
path_lower= ['/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190903_111500_corrected.nc', '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190907_111500_corrected.nc']
path_upper= ['/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190903_111500.nc', '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190907_111500.nc']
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

#We calculate the difference between lower and upper concentrations
dif_conc_nb = psd_dataframe_lower - psd_dataframe_upper

#We transfor the concentrations to micrograms/m³ because original files are in particles/cm³
dif_conc_nb['Cn'] = dif_conc_nb .iloc[:, 0:(dif_conc_nb .shape[1])].sum(axis=1)
dif_conc_mass = PSD_in_mass(dif_conc_nb, diameters,'log_mean')

#Then we calculate the term correction_heavy
#We read netcdf file for terminal velocity
path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/terminal_vel/terminal_vel.nc'
terminal_vel = open_any_netcdf(path, 'terminal_vel')
terminal_vel = terminal_vel.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
#We do a 15-min average
terminal_vel_avg15min = terminal_vel.resample('15min',label='right').mean() #from 00:00:00.00 to 00:14:59.98
terminal_vel_avg15min = terminal_vel_avg15min.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]

#We read the diameters of the fidas
path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_fidas1_15avg_20191001_101500_filtered.nc'
psd_fidas1_avg15, diameters = open_psd_level2_netcdf(path)
del psd_fidas1_avg15
#We calculate mean_log_diameter for each interval
mean_log_diam=(diameters.diam_max - diameters.diam_min)/(np.log(diameters.diam_max)-np.log(diameters.diam_min))

Freq = '20L'
dat_nb = 2  # dat_nb=1 refers to datalogger1 and dat_nb=2 refers to datalogger2
path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/3dsonics/w.nc'  # Path where it is w file
w = open_datalogger_netcdf(path, Freq, dat_nb)
w = w.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

days_campaign = list(OrderedDict.fromkeys(list(w.index.day)))
# function cov of python calculate the covariance by dividing per n-1 instead of n
# when there is a nan automatically cov deletes that pair of data
# min_periods=30000 makes that the covariance is only calculated when there are at least 10min of data. If this not happen then it is written a nan
#we want to calculate the variance that it is the same as calculating the covariance of the same variable
w01w01 = w.groupby(pd.Grouper(freq='15Min', closed='left', label='right')).apply(
    lambda x: x['w01'].cov(x['w01'], min_periods=30000))
w01w01 = w01w01.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]
#w03w03 = w.groupby(pd.Grouper(freq='15Min', closed='left', label='right')).apply(
#    lambda x: x['w03'].cov(x['w03'], min_periods=30000))


correction_heavy_1m = pd.DataFrame(index=w01w01.index)
#correction_heavy_3m = pd.DataFrame(index=w03w03.index)
#correction_heavy_1m_cte = pd.DataFrame(index=w01w01.index)

#We will calculate the correcting term using the variance of vertical wind at 1m
for idx, i in enumerate(mean_log_diam):
    print(i, idx)
    correction_heavy_1m[idx] = (1+((terminal_vel_avg15min[idx])**2/(w01w01)))**(-1/2)
    #correction_heavy_1m_cte[idx] = (1+((np.array(terminal_vel_cte[idx]))**2/(w01w01)))**(-1/2)
    #correction_heavy_3m[idx] = (1+((terminal_vel_avg15min[idx])**2/(w03w03)))**(-1/2)

correction_heavy_1m_mean= correction_heavy_1m.mean(skipna=True, axis=0)
#correction_heavy_3m_mean= correction_heavy_3m.mean(skipna=True, axis=0)
#correction_heavy_1m_cte_mean=correction_heavy_1m_cte.mean(skipna=True, axis=0)

###We load friction velocity data, L and z0
#Specify the path of the file that you want to open
path_u='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/u_star_law.nc'
path_L='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/L_law.nc'
path_z0='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/z0_law.nc'

u_star_law = open_friction_vel_netcdf(path_u)
L_law = (open_friction_vel_netcdf(path_L))
z0_law = (open_friction_vel_netcdf(path_z0))

#We select only the periods where we have fidas data
u_star_law = u_star_law.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]
L_law = L_law.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]
z0_law = z0_law.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]
#correction_heavy_1m = correction_heavy_1m.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]

#We replace -9999 values by nans
u_star_law = u_star_law.replace(-9999, np.nan)
L_law = L_law.replace(-9999, np.nan)
z0_law = z0_law.replace(-9999, np.nan)

#zeta=z/L
#Upper fidas was placed at 3.47m
#Lower fidas was placed at 1.83m from 7th Sept 2019 at 10:15:00UTC==zeta_lower.index[380]
#Before lower fidas was placed at 1,69m

z=pd.DataFrame({'upper':[3.47]*L_law.shape[0], 'lower':[1.83]*L_law.shape[0]}, index=L_law.index)
z.lower[z.index[0]:z.index[380]] = 1.69

def psi_m_and_psi_h(z,L,z0,sim_type):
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

psi_m_total_upper=[]
psi_m_total_lower=[]
for i in L_law.index:
    print(i)
    psi_m_upper, psi_h_upper = psi_m_and_psi_h(z.upper.loc[i],L_law.L_law.loc[i],z0_law.z0_law.loc[i],'Högstrom')
    psi_m_lower, psi_h_lower = psi_m_and_psi_h(z.lower.loc[i],L_law.L_law.loc[i],z0_law.z0_law.loc[i],'Högstrom')
    psi_m_total_upper.append(psi_m_upper)
    psi_m_total_lower.append(psi_m_lower)

psi_m_total=pd.DataFrame({'upper':psi_m_total_upper, 'lower':psi_m_total_lower}, index=z.index)

kappa = 0.4

log_heights=pd.DataFrame({'log_heights':[np.log(3.47/1.83)]*L_law.shape[0]}, index=L_law.index)
log_heights.log_heights[log_heights.index[0]:log_heights.index[380]] = np.log(3.47/1.69)


dif_conc_mass.drop(['Cn_mass'],axis=1, inplace=True)
dif_conc_nb.drop(['Cn'],axis=1, inplace=True)
F_diffusive_mass=pd.DataFrame()
F_diffusive_nb=pd.DataFrame()
F_diffusive_mass_without_heavy_correction=pd.DataFrame()
F_diffusive_nb_without_heavy_correction=pd.DataFrame()

#We finally estimate the diffusive flux
for idx,i in enumerate(diameters.diam_mean):
    print(idx,i)
    F_diffusive_mass[idx]=(correction_heavy_1m.iloc[:,idx]*u_star_law.u_star_law*kappa*dif_conc_mass.iloc[:,idx])/(log_heights.log_heights-psi_m_total.upper+psi_m_total.lower)
    F_diffusive_nb[idx]=(correction_heavy_1m.iloc[:,idx]*u_star_law.u_star_law*kappa*1*pow(10, 6)*dif_conc_nb.iloc[:,idx])/(log_heights.log_heights-psi_m_total.upper+psi_m_total.lower)
    F_diffusive_mass_without_heavy_correction[idx]=(u_star_law.u_star_law*kappa*dif_conc_mass.iloc[:,idx])/(log_heights.log_heights-psi_m_total.upper+psi_m_total.lower)
    F_diffusive_nb_without_heavy_correction[idx]=(u_star_law.u_star_law*kappa*1*pow(10, 6)*dif_conc_nb.iloc[:,idx])/(log_heights.log_heights-psi_m_total.upper+psi_m_total.lower)

F_diffusive_nb['Cn']=F_diffusive_nb.sum(min_count=1,axis=1)
F_diffusive_nb_without_heavy_correction['Cn']=F_diffusive_nb_without_heavy_correction.sum(min_count=1,axis=1)

F_diffusive_mass['Cn_mass']=F_diffusive_mass.sum(min_count=1,axis=1)
F_diffusive_mass_without_heavy_correction['Cn_mass']=F_diffusive_mass_without_heavy_correction.sum(min_count=1,axis=1)

#We plot the diffusive flux
path_folder = '/home/Earth/cgonzal6/Documents/Cristina//M_HAMID/graphs/Dust_fluxes_01072021/'

#We plot the diffusive dust flux in number (particles/(m²s)) without heavy particle correction --> Per bin
plot_total_dust_flux_nb_per_bin(F_diffusive_nb_without_heavy_correction, diameters,'log_mean','15min_avg','Diffusive flux', 2,True,False, path_folder, 'Diffusive_flux_nb_without_heavy_correction.jpg')
#We plot the diffusive dust flux in number (particles/(m²s)) applying heavy particle correction --> Per bin
plot_total_dust_flux_nb_per_bin(F_diffusive_nb, diameters,'log_mean','15min_avg','Diffusive flux', 2,True,False, path_folder, 'Diffusive_flux_nb.jpg')

#We plot the diffusive dust flux in mass (micrograms/(m²s)) without heavy particle correction --> Per bin
plot_total_dust_flux_mass_per_bin(F_diffusive_mass_without_heavy_correction, diameters,'log_mean','15min_avg','Diffusive flux', 2,True,False, path_folder, 'Diffusive_flux_mass_without_heavy_correction.jpg')
#We plot the diffusive dust flux in mass (micrograms/(m²s)) applying heavy particle correction --> Per bin
plot_total_dust_flux_mass_per_bin(F_diffusive_mass, diameters,'log_mean','15min_avg','Diffusive flux', 2,True,False, path_folder, 'Diffusive_flux_mass.jpg')


#We plot the diffusive dust flux in mass (micrograms/(m²s)) applying heavy particle correction --> Total
plot_total_dust_flux_mass(F_diffusive_mass, diameters,'log_mean','15min_avg','Diffusive flux', 2,True,False, path_folder, 'Diffusive_flux_mass_tot.jpg')
#We plot the diffusive dust flux in number (particles/(m²s)) applying heavy particle correction --> Total
plot_total_dust_flux_nb(F_diffusive_nb, diameters,'log_mean','15min_avg','Diffusive flux', 2,True,False, path_folder, 'Diffusive_flux_nb.jpg')

#STEP 2: ESTIMATE DEPOSITION FLUX FOR LEVEL Z
#level z is the intermediate level between upper and lower concentrations
#mean between upper and lower concentration in Particles/cm³
psd_intermediate = (psd_dataframe_upper+psd_dataframe_lower)/2
psd_intermediate = psd_intermediate.loc[psd_dataframe_lower.index[0]:psd_dataframe_lower.index[-1]]

#We transfor the concentrations to micrograms/m³ because original files are in particles/cm³
psd_intermediate['Cn'] = psd_intermediate.iloc[:, 0:(psd_intermediate.shape[1])].sum(axis=1)
psd_intermediate_mass = PSD_in_mass(psd_intermediate, diameters,'log_mean')
psd_intermediate_mass.drop(['Cn_mass'],axis=1, inplace=True)

deposition_flux_mass=-psd_intermediate_mass*terminal_vel_avg15min
deposition_flux_mass['Cn_mass'] = deposition_flux_mass.iloc[:, 0:(deposition_flux_mass.shape[1])].sum(axis=1)
#We plot deposition dust_flux_ mass per bin
plot_total_dust_flux_mass_per_bin(deposition_flux_mass, diameters,'log_mean','15min_avg','Deposition flux mass', 2,True,False, path_folder, 'Deposition_flux_mass.jpg')

#STEP 3: F_c= F_diffusive_mass + deposition_flux_mass
F_c_mass = F_diffusive_mass+deposition_flux_mass
F_c_mass['Cn_mass'] = F_c_mass.iloc[:, 0:(F_c_mass.shape[1])].sum(min_count=1,axis=1)

#We plot F_c dust flux mass per bin
plot_total_dust_flux_mass_per_bin(F_c_mass, diameters,'log_mean','15min_avg','F_c flux mass', 2,True,False, path_folder, 'F_c_flux_mass.jpg')

#STEP 4: ESTIMATE SURFACE DUST CONCENTRATION
#Cr = ((C(z) + F_c/w_t)/((7*z)/(z0))**(-w_t / k*u_star)) - F_c/w_t
#Cr=(a/b) - c
#We first calculate the term b=((7*z)/(z0))**(-w_t / k*u_star))
#b=t**y=t**(-terminal_vel_avg15min/x)

#We estimate first dust concentration using Fidas_upper data but we need first to transform into micrograms/m³
psd_dataframe_upper['Cn'] = psd_dataframe_upper.iloc[:, 0:(psd_dataframe_upper.shape[1])].sum(axis=1)
psd_dataframe_upper_mass = PSD_in_mass(psd_dataframe_upper, diameters,'log_mean')

#we filter friction velocities below 0.1m/s
u_star_law=u_star_law.mask(u_star_law < 0.1)

von_karman = 0.4 #Von karman constant
x=von_karman*u_star_law.u_star_law
b=pd.DataFrame()
#t = (7 * z.upper) / (z0_law.z0_law)
t = (7 * z.upper) / (z0_law.z0_law.mean())
t = pd.concat([t] * (len(diameters)), axis=1, ignore_index=True)
y=pd.DataFrame()
for i in terminal_vel_avg15min.columns:
    y[i]=-terminal_vel_avg15min[i]/x

b=t**y
F_c_mass.drop(['Cn_mass'],axis=1, inplace=True)
c=F_c_mass/terminal_vel_avg15min
psd_dataframe_upper_mass.drop(['Cn_mass'],axis=1, inplace=True)
a=psd_dataframe_upper_mass+c
psd_dataframe_upper_mass['Cn_mass'] = psd_dataframe_upper_mass.iloc[:, 0:(psd_dataframe_upper_mass.shape[1])].sum(min_count=1,axis=1)
C_r=(a/b)-c
C_r['Cn_mass'] = C_r.iloc[:, 0:(C_r.shape[1])].sum(min_count=1,axis=1)
a['Cn_mass'] = a.iloc[:, 0:(a.shape[1])].sum(min_count=1,axis=1)
b['Cn_mass'] = b.iloc[:, 0:(b.shape[1])].sum(min_count=1,axis=1)
c['Cn_mass'] = c.iloc[:, 0:(c.shape[1])].sum(min_count=1,axis=1)

#We plot C_r calculated through upper fidas
plot_total_dust_flux_mass_per_bin(C_r, diameters,'log_mean','15min_avg','F_c flux mass', 2,True,False, path_folder, 'Cr_upper.jpg')


#We estimate first dust concentration using Fidas_upper data but we need first to transform into micrograms/m³
psd_dataframe_lower['Cn'] = psd_dataframe_lower.iloc[:, 0:(psd_dataframe_lower.shape[1])].sum(axis=1)
psd_dataframe_lower_mass = PSD_in_mass(psd_dataframe_lower, diameters,'log_mean')

#we filter friction velocities below 0.1m/s
u_star_law=u_star_law.mask(u_star_law < 0.1)

von_karman = 0.4 #Von karman constant
x=von_karman*u_star_law.u_star_law
b=pd.DataFrame()
#t = (7 * z.upper) / (z0_law.z0_law)
t_l = (7 * z.lower) / (z0_law.z0_law.mean())
t_l = pd.concat([t_l] * (len(diameters)), axis=1, ignore_index=True)
y=pd.DataFrame()
for i in terminal_vel_avg15min.columns:
    y[i]=-terminal_vel_avg15min[i]/x

b=t_l**y
F_c_mass.drop(['Cn_mass'],axis=1, inplace=True)
c=F_c_mass/terminal_vel_avg15min
psd_dataframe_upper_mass.drop(['Cn_mass'],axis=1, inplace=True)
a=psd_dataframe_upper_mass+c
psd_dataframe_upper_mass['Cn_mass'] = psd_dataframe_upper_mass.iloc[:, 0:(psd_dataframe_upper_mass.shape[1])].sum(min_count=1,axis=1)
C_r=(a/b)-c
C_r['Cn_mass'] = C_r.iloc[:, 0:(C_r.shape[1])].sum(min_count=1,axis=1)
a['Cn_mass'] = a.iloc[:, 0:(a.shape[1])].sum(min_count=1,axis=1)
b['Cn_mass'] = b.iloc[:, 0:(b.shape[1])].sum(min_count=1,axis=1)
c['Cn_mass'] = c.iloc[:, 0:(c.shape[1])].sum(min_count=1,axis=1)

#We plot C_r
plot_total_dust_flux_mass_per_bin(C_r, diameters,'log_mean','15min_avg','F_c flux mass', 2,True,False, path_folder, 'Cr_upper.jpg')
