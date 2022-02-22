#!/usr/bin/env python

#Libraries to import
import pandas as pd
import numpy as np
import netCDF4 as nc4
from netCDF4 import Dataset as nc
import matplotlib.pyplot as plt
import numpy.ma as ma
import datetime
from datetime import datetime
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
from matplotlib.ticker import AutoMinorLocator
import numpy as np
import matplotlib.cm as cm
from scipy import stats
import math
from metpy.units import units
import metpy.calc
import time
import glob
from Open_netcdf_files import open_saltation_netcdf,open_friction_vel_netcdf,open_datalogger_netcdf
from Dust_flux_calculations_final import calculations_dust_fluxes
from wind_direction_mean_functions import wind_components, mean_sdir
from calculations_PSD import psd_classified_per_wd,variable_classified_per_wd,flux_classified_per_wd
from plots_PSD import plot_total_flux_vs_u_star_all_wind_sectors

#We load fluxes
psd_dataframe_lower, psd_dataframe_lower_mass, psd_dataframe_upper, psd_dataframe_upper_mass, F_diffusive_nb, F_diffusive_mass, F_diffusive_nb_without_heavy_correction, F_diffusive_mass_without_heavy_correction, deposition_flux_nb, deposition_flux_mass, a_upper_inst, b_upper_inst, c_upper_inst, C_r_nb_upper_inst, C_r_nb_upper_mean, C_r_nb_lower_inst, C_r_nb_lower_mean, C_r_upper_inst, C_r_upper_mean, C_r_lower_inst, C_r_lower_mean, F_c_nb, F_c_mass, surf_deposition_flux_nb_upper_inst, surf_deposition_flux_mass_upper_inst, dust_flux_nb, dust_flux_mass, diameters, u_star_law = calculations_dust_fluxes(
    limit_int=True, aggreg_int=False, corrected_val=False, friction_vel='law')

# We load wind speed (wspd)
wspd = open_datalogger_netcdf(
    path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/2dsonics/wspd.nc', Freq='1S', dat_nb=1)
wspd = wspd.replace(-9999, np.nan)
# We do a 15-min average
wspd_avg15min = wspd.resample('15min', label='right').mean()  # from 00:00:00.00 to 00:14:59.98

# We load wind direction (sdir)
sdir = open_datalogger_netcdf(
    path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev1b/2dsonics/sdir.nc', Freq='1S', dat_nb=1)
sdir = sdir.replace(-9999, np.nan)

# We calculate the wind components for each height at 1s resolution because we want 15min average of wind direction
wind_comp_004 = wind_components(wspd.wspd004, sdir.sdir004)
wind_comp_008 = wind_components(wspd.wspd008, sdir.sdir008)
wind_comp_02 = wind_components(wspd.wspd02, sdir.sdir02)
wind_comp_05 = wind_components(wspd.wspd05, sdir.sdir05)
wind_comp_10 = wind_components(wspd.wspd10, sdir.sdir10)

wind_comp = pd.concat([wind_comp_004, wind_comp_008, wind_comp_02, wind_comp_05, wind_comp_10], axis=1)
wind_comp.columns = ['U_004', 'V_004', 'U_008', 'V_008', 'U_02', 'V_02', 'U_05', 'V_05', 'U_10', 'V_10']
del wind_comp_02, wind_comp_008, wind_comp_004, wind_comp_10, wind_comp_05
sdir_avg15min = mean_sdir(wind_comp)  # We calculate 15min avg wind direction of 2 sonics


path_u = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/u_star_law.nc'
u_star_law = open_friction_vel_netcdf(path_u)
u_star_law = u_star_law.replace(-9999, np.nan)

path_u = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/u_star_ec.nc'
u_star_ec = open_friction_vel_netcdf(path_u)
u_star_ec = u_star_ec.replace(-9999, np.nan)

###We load z/L data
path_zeta_law = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/zeta_law.nc'
zeta_law = open_friction_vel_netcdf(path_zeta_law)
zeta_law = zeta_law.replace(-9999, np.nan)

path='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/santris/MOR19_201909'
Q=pd.DataFrame()
Q_avg15min=pd.DataFrame()
for i in range(1,30):
    dia = "%02d" % (i)
    whole_path=path+dia+'_saltation_flux.nc'
    Q_daily, Q_avg15min_daily= open_saltation_netcdf(whole_path)
    Q=Q.append(Q_daily)
    Q_avg15min=Q_avg15min.append(Q_avg15min_daily)

# We remove the diffusive_flux values in which total net diffusive flux in mass or number is negative
F_diffusive_mass.iloc[(np.where(F_diffusive_mass.Cn_mass < 0))[0]]=np.nan
F_diffusive_nb.iloc[(np.where(F_diffusive_nb.Cn < 0))[0]]=np.nan

#F_diffusive_mass data start on 3/09/2019 11:15:00UTC
#u_star starts on 2/9/2019 00:15:00UTC
#Q_avg15min starts on 1/9/2019 15:00:00UTC
#We select the common periods
u_star_law = u_star_law.loc[F_diffusive_mass.index[0]:Q_avg15min.index[-1]]
u_star_ec = u_star_ec.loc[F_diffusive_mass.index[0]:Q_avg15min.index[-1]]
Q_avg15min = Q_avg15min.loc[u_star_law.index[0]:u_star_law.index[-1]]
F_diffusive_mass = F_diffusive_mass.loc[Q_avg15min.index[0]:Q_avg15min.index[-1]]
F_diffusive_nb = F_diffusive_nb.loc[Q_avg15min.index[0]:Q_avg15min.index[-1]]
zeta_law = zeta_law.loc[F_diffusive_mass.index[0]:Q_avg15min.index[-1]]
sdir_avg15min=sdir_avg15min.loc[u_star_law.index[0]:u_star_law.index[-1]]
wspd_avg15min=wspd_avg15min.loc[u_star_law.index[0]:u_star_law.index[-1]]

#We calculate sandblasting efficiency= F/Q
#Diffusive flux is in microg/m²s and Q is in kg/ms
sandblasting_eff=pd.DataFrame((F_diffusive_mass.Cn_mass/10**(9))/(Q_avg15min.Q_santri4_bf))

# We remove friction velocity values in which diffusive flux is nan
#u_star_law.iloc[np.where(np.isnan(F_diffusive_mass.Cn_mass))] = np.nan
#Q_avg15min.iloc[np.where(np.isnan(u_star_law.u_star_law))[0],:] = np.nan
#F_diffusive_mass.iloc[np.where(np.isnan(u_star_law.u_star_law))[0],:] = np.nan
#zeta_law.iloc[np.where(np.isnan(u_star_law.u_star_law))[0],:] = np.nan
#sdir_avg15min.iloc[np.where(np.isnan(u_star_law.u_star_law))] = np.nan
#wspd_avg15min.iloc[np.where(np.isnan(u_star_law.u_star_law))] = np.nan

path_folder = '/home/Earth/cgonzal6/Documents/Cristina//M_HAMID/graphs/Dust_fluxes_01072021/'
dlogd = [(math.log(diameters.diam_max.iloc[idx] * pow(10, -6)) - math.log(diameters.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters))]
#We define the wind sectors
limits_sectors = [((sdir_avg15min.sdir02 >= 50) & (sdir_avg15min.sdir02 < 100)),
                  ((sdir_avg15min.sdir02 >= 100) & (sdir_avg15min.sdir02 < 150)),
                  ((sdir_avg15min.sdir02 >= 150) & (sdir_avg15min.sdir02 < 300)),
                  ((sdir_avg15min.sdir02 >= 300) & (sdir_avg15min.sdir02 <= 360)) | (
                          (sdir_avg15min.sdir02 >= 0) & (sdir_avg15min.sdir02 < 50))]
limits_sectors_labels = ['(sdir_avg15min.sdir02 >= 50) & (sdir_avg15min.sdir02 < 100)',
                         '(sdir_avg15min.sdir02 >= 100) & (sdir_avg15min.sdir02 < 150)',
                         '(sdir_avg15min.sdir02 >= 150) & (sdir_avg15min.sdir02 < 300)',
                         '((sdir_avg15min.sdir02 >= 300) & (sdir_avg15min.sdir02 <= 360)) | ((sdir_avg15min.sdir02 >= 0) & (sdir_avg15min.sdir02 < 50))']

# Diffusive flux per wind direction
F_diffusive_nb_wd, F_diffusive_nb_wd_dlogd, F_diffusive_nb_wd_dlogd_norm, F_diffusive_mass_wd, F_diffusive_mass_wd_dlogd, F_diffusive_mass_wd_dlogd_norm = psd_classified_per_wd(
    F_diffusive_nb, F_diffusive_mass, sdir_avg15min, limits_sectors, dlogd, '', only_normalization=True, last_col=True,
    limit_PSD=False)

# Saltation flux per wind direction
Q_avg15min_wd=flux_classified_per_wd(Q_avg15min,sdir_avg15min,limits_sectors)

# Friction velocity per wind direction
u_star_wd = variable_classified_per_wd(u_star_law, sdir_avg15min, limits_sectors)
# Zeta_law per wind direction
zeta_law_wd = variable_classified_per_wd(zeta_law, sdir_avg15min, limits_sectors)
# Friction velocity per wind direction
sandblasting_eff_wd = variable_classified_per_wd(sandblasting_eff, sdir_avg15min, limits_sectors)


plot_total_flux_vs_u_star_all_wind_sectors('Total F_diffusive vs u*','Diffusive flux (μgm⁻²s⁻¹)',F_diffusive_mass_wd,u_star_wd,'u_star_wd',zeta_law_wd,diameters,'log_mean',path_folder,'tot_f_diff_mass_vs_u_star.png')
plot_total_flux_vs_u_star_all_wind_sectors('Total Saltation flux vs u*','Saltation flux (kg/ms)',Q_avg15min_wd,u_star_wd,'u_star_wd',zeta_law_wd,diameters,'log_mean',path_folder,'tot_Q_mass_vs_u_star.png')
plot_total_flux_vs_u_star_all_wind_sectors('F/Q vs u*','F/Q (m⁻¹)',sandblasting_eff_wd,u_star_wd,'u_star_wd',zeta_law_wd,diameters,'log_mean',path_folder,'F_Q_vs_u_star.png')
plot_total_flux_vs_u_star_all_wind_sectors('F/Q vs Q','F/Q (m⁻¹)',sandblasting_eff_wd,Q_avg15min_wd,'Q_avg15min_wd',zeta_law_wd,diameters,'log_mean',path_folder,'F_Q_vs_Q.png')

#We plot u_star_law vs z/L with diffusive flux in colorbar
plt.figure()
plt.grid()
a = np.array([[0.001,0.01,0.1,1.0,10,50,100,250,500,1000,1650]])
norm = matplotlib.colors.BoundaryNorm(a[0], len(a[0])-1)
sc=plt.scatter(zeta_law.zeta_law,u_star_law.u_star_law,c=F_diffusive_mass.Cn_mass,cmap='tab20c',norm=norm,marker='.', s=60)
cbar = plt.colorbar(sc,ticks=a,format='%.1e')
cbar.ax.set_ylabel('Diffusive flux (μgm⁻²s⁻¹)', rotation=270,fontsize=15,labelpad=20)
plt.xlabel('z/L',fontsize=15)
plt.ylabel('u* (m/s)',fontsize=15)
plt.ylim(0,0.7)
plt.xlim(-6,2)

#We plot u_star_law vs z/L with saltation flux in colorbar
plt.figure()
plt.grid()
a = np.array([[10**(-7),10**(-6),10**(-5),5*10**(-5),10**(-4),5*10**(-4),10**(-3),5*10**(-3),10**(-2),10**(-1),10**(0)]])
norm = matplotlib.colors.BoundaryNorm(a[0], len(a[0])-1)
sc=plt.scatter(zeta_law.zeta_law,u_star_law.u_star_law,c=Q_avg15min.Q_santri4_bf,cmap='tab20c',norm=norm,marker='.', s=60)
cbar = plt.colorbar(sc,ticks=a,format='%.1e')
cbar.ax.set_ylabel('Saltation flux (kgm⁻¹s⁻¹)', rotation=270,fontsize=15,labelpad=20)
plt.xlabel('z/L',fontsize=15)
plt.ylabel('u* (m/s)',fontsize=15)
plt.ylim(0,0.7)
plt.xlim(-6,2)

#We plot u_star_law vs z/L with F/Q in colorbar
plt.figure()
plt.grid()
a = np.array([[4*10**(-8),1*10**(-6),1*10**(-5),2.5*10**(-5),5*10**(-5),7.5*10**(-5),1*10**(-4),5*10**(-4),1*10**(-3),5*10**(-3),1*10**(-2)]])
norm = matplotlib.colors.BoundaryNorm(a[0], len(a[0])-1)
sc=plt.scatter(zeta_law.zeta_law,u_star_law.u_star_law,c=sandblasting_eff[0],cmap='tab20c',norm=norm,marker='.', s=60)
cbar = plt.colorbar(sc,ticks=a,format='%.1e')
cbar.ax.set_ylabel('F/Q (m⁻¹)', rotation=270,fontsize=15,labelpad=20)
plt.xlabel('z/L',fontsize=15)
plt.ylabel('u* (m/s)',fontsize=15)
plt.ylim(0,0.7)
plt.xlim(-6,2)

#We plot diffusive flux in microg/m²s versus u_star_law
plt.figure()
plt.grid()
a = np.array([[-6, -1, -0.5, -0.08, -0.04, -0.03, -0.02, -0.01, 0, 0.01, 0.02, 0.03, 0.04,0.06,0.08,0.5, 1, 2]])
norm = matplotlib.colors.BoundaryNorm(a[0], len(a[0])-1)
sc=plt.scatter(u_star_law.u_star_law,F_diffusive_mass.Cn_mass,c=zeta_law.zeta_law,cmap='tab20b',norm=norm)
cbar = plt.colorbar(sc,ticks=a)
cbar.ax.set_ylabel('z/L', rotation=270,fontsize=15,labelpad=20)
plt.yscale('log')
plt.xscale('log')
plt.ylabel('Diffusive flux (μgm⁻²s⁻¹)',fontsize=15)
plt.xlabel('u* (m/s)',fontsize=15)
plt.ylim(10**(-2),10**5)
plt.xlim(0.01,1)
#plt.xlim(0.1,1)

#We plot diffusive flux in microg/m²s versus u_star_ec1m
plt.figure()
plt.grid()
plt.scatter(u_star_ec.u_star_1m_ec,F_diffusive_mass.Cn_mass)
plt.yscale('log')
plt.xscale('log')
plt.ylabel('Diffusive flux (μgm⁻²s⁻¹)',fontsize=15)
plt.xlabel('u* (m/s)',fontsize=15)
plt.ylim(10**(-2),10**5)
plt.xlim(0.01,1)
#plt.xlim(0.1,1)


#We plot saltation flux in kg/ms versus u_star_law
plt.figure()
plt.grid()
plt.scatter(u_star_law.u_star_law,Q_avg15min.Q_santri4_bf)
plt.yscale('log')
plt.xscale('log')
plt.ylabel('Saltation flux (kgm⁻¹s⁻¹)',fontsize=15)
plt.xlabel('u* (m/s)',fontsize=15)
plt.ylim(10**(-6),10**(-1))
plt.xlim(0.01,1)
#plt.xlim(0.1,1)

#We plot saltation flux in kg/ms versus u_star_ec1m
plt.figure()
plt.grid()
plt.scatter(u_star_ec.u_star_1m_ec,Q_avg15min.Q_santri4_bf)
plt.yscale('log')
plt.xscale('log')
plt.ylabel('Saltation flux (kgm⁻¹s⁻¹)',fontsize=15)
plt.xlabel('u* (m/s)',fontsize=15)
plt.ylim(10**(-6),10**(-1))
plt.xlim(0.01,1)
#plt.xlim(0.1,1)

#We plot saltation flux in g/ms versus u_star_law
plt.figure()
plt.grid()
plt.scatter(u_star_law.u_star_law,Q_avg15min.Q_santri4_bf*1000)
plt.yscale('log')
plt.ylabel('Saltation flux (gm⁻¹s⁻¹)',fontsize=15)
plt.xlabel('u* (m/s)',fontsize=15)
plt.ylim(10**(-1),10**(2))
#plt.ylim(10**(-4),10**(3))
plt.xlim(0.25,0.6)
#plt.xlim(0,0.7)

#We plot F/Q in m⁻1 versus u_star_law
plt.figure()
plt.grid()
plt.scatter(u_star_law.u_star_law,sandblasting_eff)
plt.yscale('log')
plt.xscale('log')
plt.ylabel('F/Q (m⁻¹)',fontsize=15)
plt.xlabel('u* (m/s)',fontsize=15)
plt.ylim(10**(-5),10**(-1))
#plt.ylim(10**(-4),10**(3))
#plt.xlim(0.25,0.6)
plt.xlim(0.01,1)

#We plot diffusive flux in microg/m²s versus zeta_law
plt.figure()
plt.grid()
a = np.array([[0,0.1,0.15,0.20,0.25,0.3,0.35,0.4,0.45,0.50,0.55,0.6,0.65]])
norm = matplotlib.colors.BoundaryNorm(a[0], len(a[0])-1)
sc=plt.scatter(zeta_law.zeta_law,F_diffusive_mass.Cn_mass,c=u_star_law.u_star_law,cmap='Paired',norm=norm,marker='.', s=60)
cbar = plt.colorbar(sc,ticks=a)
cbar.ax.set_ylabel('u* (m/s)', rotation=270,fontsize=15,labelpad=20)
plt.yscale('log')
plt.ylabel('Diffusive flux (μgm⁻²s⁻¹)',fontsize=15)
plt.xlabel('z/L',fontsize=15)
plt.ylim(10**(-4),10**4)
plt.xlim(-6,2)
plt.yticks(fontsize=15)
plt.xticks(fontsize=15)

#We plot diffusive flux in microg/m²s versus zeta_law
plt.figure()
plt.grid()
a = np.array([[0,0.1,0.15,0.20,0.25,0.3,0.35,0.4,0.45,0.50,0.55,0.6,0.65]])
norm = matplotlib.colors.BoundaryNorm(a[0], len(a[0])-1)
sc=plt.scatter(zeta_law.zeta_law,F_diffusive_nb.Cn,c=u_star_law.u_star_law,cmap='Paired',norm=norm,marker='.', s=60)
cbar = plt.colorbar(sc,ticks=a)
cbar.ax.set_ylabel('u* (m/s)', rotation=270,fontsize=15,labelpad=20)
plt.yscale('log')
plt.ylabel('Diffusive flux (#m⁻²s⁻¹)',fontsize=15)
plt.xlabel('z/L',fontsize=15)
plt.ylim(10**(1),10**8)
plt.xlim(-6,2)
plt.yticks(fontsize=15)
plt.xticks(fontsize=15)

#We plot saltation flux in g/ms versus zeta_law
plt.figure()
plt.grid()
a = np.array([[0,0.1,0.15,0.20,0.25,0.3,0.35,0.4,0.45,0.50,0.55,0.6,0.65]])
norm = matplotlib.colors.BoundaryNorm(a[0], len(a[0])-1)
sc=plt.scatter(zeta_law.zeta_law,Q_avg15min.Q_santri4_bf,c=u_star_law.u_star_law,cmap='Paired',norm=norm,marker='.', s=60)
cbar = plt.colorbar(sc,ticks=a)
cbar.ax.set_ylabel('u* (m/s)', rotation=270,fontsize=15,labelpad=20)
plt.yscale('log')
plt.ylabel('Saltation flux (kgm⁻¹s⁻¹)',fontsize=15)
plt.xlabel('z/L',fontsize=15)
plt.xlim(-6,2)
plt.ylim(10**(-7),10**0)

#We plot F/Q versus zeta_law
plt.figure()
plt.grid()
a = np.array([[0,0.1,0.15,0.20,0.25,0.3,0.35,0.4,0.45,0.50,0.55,0.6,0.65]])
norm = matplotlib.colors.BoundaryNorm(a[0], len(a[0])-1)
sc=plt.scatter(zeta_law.zeta_law,sandblasting_eff,c=u_star_law.u_star_law,cmap='Paired',norm=norm,marker='.', s=60)
cbar = plt.colorbar(sc,ticks=a)
cbar.ax.set_ylabel('u* (m/s)', rotation=270,fontsize=15,labelpad=20)
plt.yscale('log')
plt.ylabel('F/Q',fontsize=15)
plt.xlabel('z/L',fontsize=15)
plt.ylim(10**(-8),10**(-1))
plt.xlim(-6,2)

#We plot F/Q versus Q with u_star in colorbar
plt.figure()
plt.grid()
a = np.array([[0.05,0.1,0.15,0.20,0.25,0.3,0.35,0.4,0.45,0.50,0.55]])
norm = matplotlib.colors.BoundaryNorm(a[0], len(a[0])-1)
sc=plt.scatter(Q_avg15min.Q_santri4_bf*1000,sandblasting_eff,c=u_star_law.u_star_law,cmap='Paired',norm=norm)
cbar = plt.colorbar(sc)
cbar.ax.set_ylabel('u* (m/s)', rotation=270,fontsize=15)
plt.yscale('log')
plt.xscale('log')
plt.ylabel('F/Q (m⁻¹)',fontsize=15)
plt.xlabel('Saltation flux (gm⁻¹s⁻¹)',fontsize=15)
plt.ylim(10**(-8),10**(-1))
plt.xlim(10**-3,10**2)

#We plot F/Q versus Q with z/L in colorbar
plt.figure()
plt.grid()
a = np.array([[-6, -1, -0.5, -0.08, -0.04, -0.03, -0.02, -0.01, 0, 0.01, 0.02, 0.03, 0.04,0.06,0.08,0.5, 1, 2]])
norm = matplotlib.colors.BoundaryNorm(a[0], len(a[0])-1)
sc=plt.scatter(Q_avg15min.Q_santri4_bf*1000,sandblasting_eff,c=zeta_law.zeta_law,cmap='tab20b',norm=norm)
cbar = plt.colorbar(sc,ticks=a)
cbar.ax.set_ylabel('z/L', rotation=270,fontsize=15,labelpad=20)
plt.yscale('log')
plt.xscale('log')
plt.ylabel('F/Q (m⁻¹)',fontsize=15)
plt.xlabel('Saltation flux (gm⁻¹s⁻¹)',fontsize=15)
plt.ylim(10**(-8),10**(-1))
plt.xlim(10**-3,10**2)




#We plot F/Q versus F
plt.figure()
plt.grid()
a = np.array([[0.05,0.1,0.15,0.20,0.25,0.3,0.35,0.4,0.45,0.50,0.55]])
norm = matplotlib.colors.BoundaryNorm(a[0], len(a[0])-1)
sc=plt.scatter(F_diffusive_mass.Cn_mass,sandblasting_eff,c=u_star_law.u_star_law,cmap='Paired',norm=norm)
cbar = plt.colorbar(sc)
cbar.ax.set_ylabel('u* (m/s)', rotation=270,fontsize=15)
plt.yscale('log')
plt.xscale('log')
plt.ylabel('F/Q (m⁻¹)',fontsize=15)
plt.xlabel('Diffusive flux (μgm⁻²s⁻¹)',fontsize=15)
plt.ylim(10**(-8),10**(-2))
plt.xlim(10**-2,10**4)








plt.figure()
x=np.arange(0.01, 1, 0.001)
x3=x**3
x4=x**4
x5=x**5
plt.plot(x,x3,label='F~u*³')
plt.plot(x,x4,label='F~u*⁴')
plt.plot(x,x5,label='F~u*⁵')
plt.legend()


plt.figure()
a = np.array([[-6,-2,-1,-0.06,-0.05,-0.04,-0.03,-0.02,-0.01,0,0.01,0.02,0.03,0.04,1,2]])
norm = matplotlib.colors.BoundaryNorm(a[0], len(a[0])-1)
sc = plt.scatter(u_star_law.u_star_law,Q_avg15min.Q_santri4_bf, c=zeta_law.zeta_law, cmap='Paired',norm=norm,
                 marker='.', s=60)

cbar = plt.colorbar(sc)
plt.yscale('log')
plt.ylim(10**(-5),1)
plt.xlim(0,1)
plt.ylabel('Saltation flux (kg/ms)',fontsize=15)
plt.xlabel('u* (m/s)',fontsize=15)
plt.grid()



plt.figure()
plt.plot(Q_avg15min.index,Q_avg15min.Q_santri4_bf,label='Santri4_bf')
plt.plot(Q_avg15min.index,Q_avg15min.Q_santri4_bb,label='Santri4_bb')
plt.plot(Q_avg15min.index,Q_avg15min.Q_santri5_bf,label='Santri5_bf')
plt.plot(Q_avg15min.index,Q_avg15min.Q_santri5_bb,label='Santri5_bb')
dateFmt = md.DateFormatter('%d%b')
xlocator = md.DayLocator(interval=1)
hours = md.DayLocator(interval=2)  # mark every day at 00min
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.gca().set_xlim(Q_avg15min.index[0], Q_avg15min.index[len(Q_avg15min.index) - 1])
plt.gca().tick_params(axis='x', labelsize=18)
plt.gca().yaxis.set_minor_locator(AutoMinorLocator())
plt.gca().xaxis.set_major_formatter(dateFmt)
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
plt.ylabel('Saltation flux (kgm⁻¹s⁻¹)', fontsize=15)
plt.rc('ytick', labelsize=12)
plt.rc('xtick', labelsize=12)
plt.yticks(fontsize=16)
plt.xticks(fontsize=16)
plt.legend()


plt.figure()
plt.plot(F_diffusive_mass.index,F_diffusive_mass.Cn_mass)
dateFmt = md.DateFormatter('%d%b')
xlocator = md.DayLocator(interval=1)
hours = md.DayLocator(interval=2)  # mark every day at 00min
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.gca().set_xlim(Q_avg15min.index[0], Q_avg15min.index[len(Q_avg15min.index) - 1])
plt.gca().tick_params(axis='x', labelsize=18)
plt.gca().yaxis.set_minor_locator(AutoMinorLocator())
plt.gca().xaxis.set_major_formatter(dateFmt)
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
plt.ylabel('Diffusive flux (μgm⁻¹s⁻¹)', fontsize=15)
plt.rc('ytick', labelsize=12)
plt.rc('xtick', labelsize=12)
plt.yticks(fontsize=16)
plt.xticks(fontsize=16)
plt.legend()


sandblasting_eff=(F_diffusive_mass.Cn_mass/10**(9))/(Q_avg15min.Q_santri4_bf)


plt.figure()
plt.plot(sandblasting_eff.index,sandblasting_eff)
dateFmt = md.DateFormatter('%d%b')
xlocator = md.DayLocator(interval=1)
hours = md.DayLocator(interval=2)  # mark every day at 00min
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.gca().set_xlim(Q_avg15min.index[0], Q_avg15min.index[len(Q_avg15min.index) - 1])
plt.gca().tick_params(axis='x', labelsize=18)
plt.gca().yaxis.set_minor_locator(AutoMinorLocator())
plt.gca().xaxis.set_major_formatter(dateFmt)
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
plt.ylabel('F/Q', fontsize=15)
plt.rc('ytick', labelsize=12)
plt.rc('xtick', labelsize=12)
plt.yticks(fontsize=16)
plt.xticks(fontsize=16)

plt.figure()
a = np.array([[-6,-2,-1,-0.06,-0.05,-0.04,-0.03,-0.02,-0.01,0,0.01,0.02,0.03,0.04,1,2]])
norm = matplotlib.colors.BoundaryNorm(a[0], len(a[0])-1)
sc=plt.scatter(u_star_law.u_star_law,sandblasting_eff,c=zeta_law.zeta_law, cmap='Paired',norm=norm,
                 marker='.', s=60)
cbar = plt.colorbar(sc)
plt.yscale('log')
plt.ylim(10**(-7),1)
plt.xlim(0,0.6)
plt.ylabel('Saltation flux (kg/ms)',fontsize=15)
plt.xlabel('u* (m/s)',fontsize=15)
plt.grid()

plt.figure()
plt.scatter(Q_avg15min.Q_santri4_bf,sandblasting_eff,c=zeta_law.zeta_law)
plt.yscale('log')
plt.ylim(10**(-8),10**(-2))
plt.ylabel('F/Q',fontsize=15)
plt.xlabel('Q(kgm⁻¹s⁻1)',fontsize=15)
plt.grid()

fig2 = plt.figure()
plt.grid()
plt.ylabel('Wind direction (º)', fontsize=20)
plt.xlabel('u* (m/s)', fontsize=20)
sc = plt.scatter(Q_avg15min.Q_santri4_bf, sandblasting_eff, c=zeta_law.zeta_law, cmap='Paired',
                 marker='.', s=60)
cbar = plt.colorbar(sc)
cbar.ax.set_ylabel('u* (m/s)', rotation=270)
plt.figure()
plt.scatter(Q_avg15min.Q_santri4_bf,sandblasting_eff*1000,c=zeta_law.zeta_law)
plt.xscale('log')
plt.ylim(10**(-8),10**(-2))
plt.ylabel('F/Q',fontsize=15)
plt.xlabel('Q(kgm⁻¹s⁻1)',fontsize=15)
plt.grid()

