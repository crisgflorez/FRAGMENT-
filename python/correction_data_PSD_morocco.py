import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.ticker import AutoMinorLocator
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr
import pandas as pd
import math
import datetime
from datetime import datetime
from datetime import timedelta
from Open_netcdf_files import open_psd_level2_netcdf, open_friction_vel_netcdf
from plots_PSD import plot_total_nb_15min1h2h, plot_PSD_together_upper_lower
from calculations_PSD import PSD_in_mass, PSD_mean

##Fidas1 15min calibration day
path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_fidas1_15avg_20191001_101500_filtered.nc'
psd_fidas1_avg15, diameters = open_psd_level2_netcdf(path)
psd_fidas1_avg15 = psd_fidas1_avg15.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
psd_fidas1_avg15['Cn'] = psd_fidas1_avg15.iloc[:, 0:(psd_fidas1_avg15.shape[1])].sum(axis=1)
psd_fidas1_avg15_mass = PSD_in_mass(psd_fidas1_avg15, diameters)

##Fidas2 15min avg calibration day
path = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_fidas2_15avg_20191001_101500_filtered.nc'
psd_fidas2_avg15, diameters = open_psd_level2_netcdf(path)
psd_fidas2_avg15 = psd_fidas2_avg15.replace(-9999, np.nan)  # This is to replace all the -9999 by nans
psd_fidas2_avg15['Cn'] = psd_fidas2_avg15.iloc[:, 0:(psd_fidas2_avg15.shape[1])].sum(axis=1)
psd_fidas2_avg15_mass = PSD_in_mass(psd_fidas2_avg15, diameters)

correlations=[]
lambdas=[]
for i in range(0,78):
    #plt.figure()
    #plt.scatter(psd_fidas2_avg15.iloc[:,i],psd_fidas1_avg15.iloc[:,i],label=diameters.diam_mean[i])
    # We delete nan values because if not we can't apply linear regression
    model = LinearRegression(fit_intercept=False).fit(np.array(psd_fidas2_avg15.iloc[:,i].dropna()).reshape((-1, 1)),
                                   np.array(psd_fidas1_avg15.iloc[:,i].dropna()))
    intercept = model.intercept_  # intercept
    slope = (model.coef_).item()  # slope
    lambdas.append(slope)
    corr, _ = pearsonr(psd_fidas2_avg15.iloc[:,i].dropna(), psd_fidas1_avg15.iloc[:,i].dropna())
    correlations.append(corr)
    # Predicted y using the model
    y_pred = model.predict(np.array(psd_fidas2_avg15.iloc[:,i].dropna()).reshape(-1, 1))
    mean_squared_error(np.array(psd_fidas1_avg15.iloc[:,i].dropna()), y_pred)
    # plot regression line
    #plt.plot(np.array(psd_fidas2_avg15.iloc[:,i].dropna()), slope * np.array(psd_fidas2_avg15.iloc[:,i].dropna()) + intercept, color='black', linewidth=2)
    #plt.text(np.array(psd_fidas2_avg15.iloc[:,i].min()),np.array(psd_fidas2_avg15.iloc[:,i].max()), 'y={:.2f}*x+{:.2f}  R={:.2f}'.format(slope, intercept, corr), color='brown', fontweight='bold',
    #         size=20)
    #plt.gca().yaxis.set_minor_locator(AutoMinorLocator())
    #plt.gca().xaxis.set_minor_locator(AutoMinorLocator())
    #plt.grid(b=True, which='major', color='k', linestyle='-')
    #plt.grid(b=True, which='minor', color='grey', linestyle='--')
    #plt.ylabel('Cn_fidas1', fontsize=32)
    #plt.xlabel('Cn_fidas2', fontsize=32)
    #plt.legend(fontsize=20, title='Mean_diam (μm)')
    #plt.loglog()
    #plt.tight_layout()
    #plt.xlim(0)
    #plt.ylim(0)


###lambda=N1(concent. Fidas1) / N2(concent. Fidas2)
#We calculate lambda for 15min avg for all timesteps and then we calculate the mean
def labda(psd_fidas1_avg15,psd_fidas2_avg15, type):
    #type=0 means lambda=Fidas2/Fidas1
    #type=1 means lambda=Fidas1/Fidas2

    labda=pd.DataFrame()
    j=0
    for i in psd_fidas1_avg15.columns:
        print(i)
        if type==0:
            labda[j]=np.array(psd_fidas2_avg15.loc[:,i])/np.array(psd_fidas1_avg15.loc[:,i])
        else:
            labda[j]=np.array(psd_fidas1_avg15.loc[:,i])/np.array(psd_fidas2_avg15.loc[:,i])
        j=j+1
    labda = labda.replace(0, np.nan)  # This is to replace all the 0 by nans
    labda = labda.replace(np.inf, np.nan)  # This is to replace all the inf by nans
    labda.index=psd_fidas1_avg15.index
    #labda.replace(np.inf, np.nan, inplace=True)
    return labda

labda_15min_fidas2_1=(labda(psd_fidas1_avg15,psd_fidas2_avg15, type=0)) #.mean(skipna=True, axis=0)
labda_15min_fidas2_1_mean=labda_15min_fidas2_1.mean(skipna=True, axis=0)
labda_15min_fidas2_1_std=labda_15min_fidas2_1.std(skipna=True, axis=0)

labda_15min_fidas1_2=(labda(psd_fidas1_avg15,psd_fidas2_avg15, type=1)) #.mean(skipna=True, axis=0)
labda_15min_fidas1_2_mean=labda_15min_fidas1_2.mean(skipna=True, axis=0)
labda_15min_fidas1_2_std=labda_15min_fidas1_2.std(skipna=True, axis=0)


lambdas_new=[np.nan if x==0 else x for x in lambdas]
labda_desv=labda_15min_fidas1_2.iloc[:,:-1]-lambdas_new
labda_desv_square=(labda_15min_fidas1_2.iloc[:,:-1]-lambdas_new)**2
labda_desv_std=np.sqrt((labda_desv_square.sum(min_count=1,axis=0))/(labda_desv_square.shape[0]-(labda_desv_square.isnull().sum(axis = 0))-1))

#labda_desv_std=labda_desv.std(skipna=True, axis=0)

##Fidas1 and Fidas2 15min whole campaign
#Specify the path of the file that you want to open
path_lower= ['/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190903_111500.nc', '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190907_111500.nc']
path_upper= ['/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190903_111500.nc', '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190907_111500.nc']
psd_fidas1_upper = pd.DataFrame()
psd_fidas2_lower = pd.DataFrame()

#We open and combine both files (from 3rd to 7th Sept and from 7th Sept to 1st Oct)
for i in range(len(path_lower)):
    ### We open all the netcdf files of the campaign and save each one in one element of a list (array of arrays)
    psd_fidas1_upper_aux, diameters = open_psd_level2_netcdf(path_upper[i])
    psd_fidas2_lower_aux, diameters = open_psd_level2_netcdf(path_lower[i])
    psd_fidas1_upper = psd_fidas1_upper.append(psd_fidas1_upper_aux)
    psd_fidas2_lower = psd_fidas2_lower.append(psd_fidas2_lower_aux)

del psd_fidas1_upper_aux, psd_fidas2_lower_aux
#We fill the gaps between files with nans
psd_fidas1_upper = psd_fidas1_upper.reindex(pd.date_range(start=psd_fidas1_upper.index[0], end=psd_fidas1_upper.index[-1], freq='15min'))
psd_fidas2_lower = psd_fidas2_lower.reindex(pd.date_range(start=psd_fidas2_lower.index[0], end=psd_fidas2_lower.index[-1], freq='15min'))


#We replace -9999 values by nans
psd_fidas1_upper = psd_fidas1_upper.replace(-9999, np.nan)
psd_fidas2_lower = psd_fidas2_lower.replace(-9999, np.nan)


#We recalculate fidas2. Fidas2_lower_recalculated=Fidas2_lower*lambda1_2
psd_fidas2_lower_corrected = pd.DataFrame(index=psd_fidas2_lower.index)
for idx, i in enumerate(lambdas_new):
    print(i, idx)
    psd_fidas2_lower_corrected[idx] = (psd_fidas2_lower.iloc[:, idx]).apply(
        lambda x: x * i)

psd_fidas1_upper['Cn'] = psd_fidas1_upper.iloc[:, 0:(psd_fidas1_upper.shape[1])].sum(axis=1)
psd_fidas2_lower['Cn'] = psd_fidas2_lower.iloc[:, 0:(psd_fidas2_lower.shape[1])].sum(axis=1)
psd_fidas2_lower_corrected['Cn'] = psd_fidas2_lower_corrected.iloc[:, 0:(psd_fidas2_lower_corrected.shape[1])].sum(axis=1)



#Difference between upper and lower concentrations
dif_conc_nb = psd_fidas2_lower_corrected - psd_fidas1_upper
dif_conc_nb_mass = PSD_in_mass(dif_conc_nb, diameters)
dif_conc_nb_original = psd_fidas2_lower - psd_fidas1_upper
dif_conc_nb_original.iloc[:,0:8]=np.nan
dif_conc_nb_original_mass = PSD_in_mass(dif_conc_nb_original, diameters)



#Assuming Fidas1_upper is correct Fidas2_lower_corrected=labda_15min_mean*Fidas2_lower
fig, ax1 = plt.subplots(1)
ax1.plot(dif_conc_nb_original.index,dif_conc_nb_original.Cn,'.-', markersize=6,label='Total Cn (Fidas2_lower-Fidas1_upper)', color='magenta')
ax1.plot(dif_conc_nb.index,dif_conc_nb.Cn,'.-', markersize=6,label='Total Cn (Fidas2_lower_corrected-Fidas1_upper)', color='blue')
ax1.yaxis.set_minor_locator(AutoMinorLocator())
ax1.xaxis.set_minor_locator(AutoMinorLocator())
plt.rc('ytick', labelsize=16)
plt.rc('xtick', labelsize=16)
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.xticks(rotation=30)
hours = md.DayLocator(interval=1)  # mark every day at 00min
dateFmt = md.DateFormatter('%d%b')
xlocator = md.HourLocator(byhour=[12])  # Limits the datetimes to those whose hours are equal to 12
ax1.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
ax1.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
ax1.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
#plt.xlabel('Diameter (μm)', fontsize=22)
#plt.ylim(0,4)
#plt.ylabel('Lambda [Fidas2/Fidas1]', fontsize=22)
ax1.set_ylabel('diff_Cn', fontsize=22)
ax1.legend(fontsize=16, loc=2)


def plot_total_diff_nb_before_after_correction(dataframe_15min, diameters,lab_15min,title, x,yaxis_log,rel_conc, path_folder, name_png):
    """This function allows to create a plot of the PSD during a time series"""
    # dataframe_15min, dataframe_1h and dataframe_2h must contain a column called "Cn" which is the total amount of particles (cm⁻3) in the whole range
    # dataframe_15min_mass, dataframe_1h_mass and dataframe_2h_mass must contain a column called "Cn_mass" which is the total amount of mass (microgr/m3) in the whole range
    # lab_15min, lab_1h, lab_2h : labels of the lines plotted in the figures
    # Title of the whole plot: example -> Fidas1 or Fidas2
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    # diameters dataframe with at least one column called "diam_mean"
    hours, dateFmt, xlocator = type_plot(x)

    #yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
    #rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes


    last_col=dataframe_15min.shape[1]-1
    fig, ax1= plt.subplots(nrows=1, ncols=1, sharex='col', sharey=False,gridspec_kw={'hspace': 0.2, 'wspace':0.3})
    #Subplot total number particles
    ax1.plot(dataframe_15min.index,
             dataframe_15min['Cn'], label=lab_15min,color='black', marker=".")
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    ax1.set_ylabel(' Cn(Fidas2-Fidas1)',fontsize=18)
    #ax1.set_yscale('log')
    #ax1.set_ylim(bottom=0, top = 1200)
    ax1.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    #ax1.yaxis.set_minor_locator(AutoMinorLocator())

    ax2 = ax1.twinx()
    CS = ax2.contourf(dataframe_15min.index, diameters.diam_mean, np.transpose(dataframe_15min.iloc[:, 0:last_col]),
                      cmap='Dark2', alpha=0.5)
    if yaxis_log == True:
        ax2.set_yscale('log')
    p2 = ax2.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.884, p2[2] - p2[0], 0.015])
    cbar=plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out',length=2,pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% Number conc. 0.19-27µm (% cm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('Number conc. 0.19-27µm (cm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    ax2.set_ylabel('$d_P (µm)$',fontsize=18)
    leg1=ax1.legend(frameon=False,fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    #ax2.add_artist(leg1)
    #leg1.remove()
    ax1.set_xlim(dataframe_15min.index[0], dataframe_15min.index[len(dataframe_15min.index)-1])
    ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

def plot_total_diff_mass_before_after_correction(dataframe_15min_mass, diameters, lab_15min, title,
                                                   x, yaxis_log, rel_conc, path_folder, name_png):

    last_col=dataframe_15min_mass.shape[1]-1
    fig, ax3= plt.subplots(nrows=1, ncols=1, sharex='col', sharey=False,gridspec_kw={'hspace': 0.2, 'wspace':0.3})
    #Subplot total number particles
    #Subplot mass concent 15min
    ax3.plot(dataframe_15min_mass.index,
             dataframe_15min_mass['Cn_mass'], label=lab_15min,color='black', marker=".")
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    ax3.set_ylabel('Cn_mass(Fidas2-Fidas1)',fontsize=18)
    #ax3.set_yscale('log')
    #ax1.set_ylim(bottom=0, top = 1200)
    ax3.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    #ax1.yaxis.set_minor_locator(AutoMinorLocator())

    ax4 = ax3.twinx()
    CS = ax4.contourf(dataframe_15min_mass.index, diameters.diam_mean, np.transpose(dataframe_15min_mass.iloc[:, 0:last_col]),
                      cmap='Dark2', alpha=0.5)
    if yaxis_log == True:
        ax4.set_yscale('log')
    p2 = ax4.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.884, p2[2] - p2[0], 0.015])
    cbar=plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out',length=2,pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% Mass conc. 0.19-27µm (% μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('Mass conc. 0.19-27µm (μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    ax4.set_ylabel('$d_P (µm)$',fontsize=18)
    leg1=ax3.legend(frameon=False,fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax3.set_xlim(dataframe_15min_mass.index[0], dataframe_15min_mass.index[len(dataframe_15min_mass.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    fig.set_size_inches(16, 10)
    #fig.savefig(path_folder + name)

path_folder = '/home/Earth/cgonzal6/Documents/Cristina//M_HAMID/graphs/nb_particles/'

plot_total_diff_nb_before_after_correction(dif_conc_nb, diameters,'15min_avg','Dif_Cn', 2,True,False, path_folder, 'dif_fidas2_fidas1_v2.jpg')

plot_total_diff_mass_before_after_correction(dif_conc_nb_mass, diameters, '15min_avg','Dif_Cn_mass', 2,True,False, path_folder, 'dif_fidas2_fidas1_mass_v2.jpg')





############## NETCDF FILES FRICTION VELOCITY, L, z0, fidas1 y fidas2 concentrations ################################

##Fidas1 and Fidas2 15min whole campaign
#Specify the path of the file that you want to open
path_lower= ['/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190903_111500_corrected.nc', '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190907_111500_corrected.nc']
path_upper= ['/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190903_111500.nc', '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190907_111500.nc']
psd_fidas1_upper = pd.DataFrame()
psd_fidas2_lower = pd.DataFrame()

#We open and combine both files (from 3rd to 7th Sept and from 7th Sept to 1st Oct)
for i in range(len(path_lower)):
    ### We open all the netcdf files of the campaign and save each one in one element of a list (array of arrays)
    psd_fidas1_upper_aux, diameters = open_psd_level2_netcdf(path_upper[i])
    psd_fidas2_lower_aux, diameters = open_psd_level2_netcdf(path_lower[i])
    psd_fidas1_upper = psd_fidas1_upper.append(psd_fidas1_upper_aux)
    psd_fidas2_lower = psd_fidas2_lower.append(psd_fidas2_lower_aux)

del psd_fidas1_upper_aux, psd_fidas2_lower_aux
#We fill the gaps between files with nans
psd_fidas1_upper = psd_fidas1_upper.reindex(pd.date_range(start=psd_fidas1_upper.index[0], end=psd_fidas1_upper.index[-1], freq='15min'))
psd_fidas2_lower = psd_fidas2_lower.reindex(pd.date_range(start=psd_fidas2_lower.index[0], end=psd_fidas2_lower.index[-1], freq='15min'))


#We replace -9999 values by nans
psd_fidas1_upper = psd_fidas1_upper.replace(-9999, np.nan)
psd_fidas2_lower = psd_fidas2_lower.replace(-9999, np.nan)

dif_conc_nb = psd_fidas2_lower - psd_fidas1_upper

###We load friction velocity data
#Specify the path of the file that you want to open
path_u='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/u_star_law.nc'
path_L='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/L_law.nc'
path_z0='/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/friction_vel/z0_law.nc'

u_star_law = open_friction_vel_netcdf(path_u)
L_law = (open_friction_vel_netcdf(path_L))
z0_law = (open_friction_vel_netcdf(path_z0))


#We select only the periods where we have fidas data
u_star_law = u_star_law.loc[psd_fidas2_lower.index[0]:psd_fidas2_lower.index[-1]]
L_law = L_law.loc[psd_fidas2_lower.index[0]:psd_fidas2_lower.index[-1]]
z0_law = z0_law.loc[psd_fidas2_lower.index[0]:psd_fidas2_lower.index[-1]]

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

flux=pd.DataFrame()
for idx,i in enumerate(diameters.diam_mean):
    print(idx,i)
    flux[idx]=(u_star_law.u_star_law*0.4*dif_conc_nb.iloc[:,idx])/(log_heights.log_heights-psi_m_total.upper+psi_m_total.lower)

flux_tot_timestep=flux.sum(axis=1)








denominator = log_heights - stab_upper + stab_lower
numerator = u_star_3m['u_star_3m'] * kappa
constant_term_each_time = numerator/denominator

diff_conc = psd_dataframe_lower - psd_dataframe_upper   #Difference between lower and upper concentrations diff_conc= concent at low level - concent. at high level

dust_fluxes = pd.DataFrame()
for idx, i in enumerate(diff_conc.index):
    print(i, idx)
    result= (diff_conc.loc[i]).apply(lambda x: x * constant_term_each_time.loc[i])
    dust_fluxes = dust_fluxes.append(result)




#Assuming Fidas1_upper is correct Fidas2_lower_corrected=labda_15min_mean*Fidas2_lower
plt.figure()
plt.plot(diameters.diam_mean,labda_15min_fidas2_1_mean[:-1],'.-', markersize=6,label='lambda = Fidas2/Fidas1 15min avg 1/10/2019 10UTC- 2/10/2019 8UTC', color='magenta')
plt.plot(diameters.diam_mean,labda_15min_fidas1_2_mean[:-1],'.-', markersize=6,label='lambda = Fidas1/Fidas2 15min avg 1/10/2019 10UTC- 2/10/2019 8UTC', color='blue')
plt.gca().yaxis.set_minor_locator(AutoMinorLocator())
plt.gca().xaxis.set_minor_locator(AutoMinorLocator())
plt.rc('ytick', labelsize=16)
plt.rc('xtick', labelsize=16)
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.xlabel('Diameter (μm)', fontsize=22)
#plt.ylim(0,4)
#plt.ylabel('Lambda [Fidas2/Fidas1]', fontsize=22)
plt.ylabel('Lambda', fontsize=22)
plt.legend(fontsize=16, loc=2)


#We recalculate fidas2. Fidas2_recalculated=Fidas2*lambda1_2
psd_fidas2_avg15_corrected = pd.DataFrame(index=psd_fidas2_avg15.index)
for idx, i in enumerate(labda_15min_fidas1_2_mean):
    print(i, idx)
    psd_fidas2_avg15_corrected[idx] = (psd_fidas2_avg15.iloc[:, idx]).apply(
        lambda x: x * i)
psd_fidas2_avg15_corrected.rename({78: 'Cn'}, axis='columns',inplace=True)


#We recalculate fidas1. Fidas1_recalculated=Fidas1*lambda2_1
psd_fidas1_avg15_corrected = pd.DataFrame(index=psd_fidas1_avg15.index)
for idx, i in enumerate(labda_15min_fidas2_1_mean):
    print(i, idx)
    psd_fidas1_avg15_corrected[idx] = (psd_fidas1_avg15.iloc[:, idx]).apply(
        lambda x: x * i)
psd_fidas1_avg15_corrected.rename({78: 'Cn'}, axis='columns',inplace=True)

labda_15min_fidas1_2_recalculated=(labda(psd_fidas1_avg15,psd_fidas2_avg15_corrected, type=0)) #.mean(skipna=True, axis=0)
labda_15min_fidas1_2_recalculated_mean=labda_15min_fidas1_2_recalculated.mean(skipna=True, axis=0)
labda_15min_fidas1_2_recalculated_std=labda_15min_fidas1_2_recalculated.std(skipna=True, axis=0)

labda_15min_fidas2_1_recalculated=(labda(psd_fidas2_avg15,psd_fidas1_avg15_corrected, type=0)) #.mean(skipna=True, axis=0)
labda_15min_fidas2_1_recalculated_mean=labda_15min_fidas2_1_recalculated.mean(skipna=True, axis=0)
labda_15min_fidas2_1_recalculated_std=labda_15min_fidas2_1_recalculated.std(skipna=True, axis=0)


#We correct the 15min data of the whole campaign
#Assuming Fidas1_upper is correct Fidas2_lower_corrected=labda_15min_mean*Fidas2_lower
def plot_time_series_lamda(labda_15min_fidas2_1, ini,en):
    plt.figure()
    for i in range(ini,en):
        plt.plot(labda_15min_fidas2_1.index,labda_15min_fidas2_1.iloc[:,i],'.-', markersize=6,label=diameters.diam_mean[i])

    hours = md.HourLocator(interval=2) #interval=2 means mark every two hours at 00min
    dateFmt = md.DateFormatter('%H:%M')
    xlocator = md.HourLocator(interval=1) #interval=1 means mark every hour
    plt.gca().set_xlim(labda_15min_fidas2_1.index[0], labda_15min_fidas2_1.index[len(labda_15min_fidas2_1.index)-1])
    plt.gca().xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    plt.gca().xaxis.set_major_locator(hours) #Set the locator of the major ticker
    plt.gca().xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    plt.xticks(rotation=30)
    #plt.gca().yaxis.set_minor_locator(AutoMinorLocator())
    #plt.gca().xaxis.set_minor_locator(AutoMinorLocator())
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    plt.ylabel('Lambda [Fidas2/Fidas1]', fontsize=22)
    #plt.ylabel('Lambda', fontsize=22)
    plt.legend(fontsize=16,title='Mean_diam(μm)',bbox_to_anchor=(0, 1,1,0.2), loc='upper left',ncol=7,handleheight=2.4, labelspacing=0.05)


plot_time_series_lamda(labda_15min_fidas2_1, 9,10)
plot_time_series_lamda(labda_15min_fidas2_1, 10,11)
plot_time_series_lamda(labda_15min_fidas2_1, 11,59)
plot_time_series_lamda(labda_15min_fidas2_1, 59,78)
plot_time_series_lamda(labda_15min_fidas2_1, 68,70)

plot_time_series_lamda(labda_15min_fidas2_1, 67,72)