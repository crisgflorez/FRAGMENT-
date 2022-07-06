from read_hdf5_fidas import read_hdf5_fidas, read_hdf5_promo
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.ticker import AutoMinorLocator
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr
import pandas as pd
import math
from datetime import datetime
from calculations_PSD import PSD_in_mass, PSD_mean
from plots_PSD import plot_total_nb_15min
import math
from datetime import datetime
from calculations_PSD import PSD_in_mass, PSD_mean
from plots_PSD import plot_total_nb_15min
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
from metpy.units import units
import metpy.calc
import time
import glob
import pandas as pd
import datetime
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.ticker import AutoMinorLocator
import h5py
import datetime
from datetime import datetime
from datetime import timedelta
from calendar import monthrange

rang = 1   # rang==1 means range 0.4-40 microns /// rang==0 means range 0.1-18 microns

####FIDAS 1_UPPER
def load_all_fidas1_and_fidas2(mes_study_s,mes_study_e,day_study_s,end_day):
    psd_fidas1_hdf5 = pd.DataFrame()  # To create an empty data frame
    psd_fidas2_hdf5 = pd.DataFrame()  # To create an empty data frame
    status_and_op_values_FIDAS1 =pd.DataFrame()
    status_and_op_values_FIDAS2 =pd.DataFrame()
    meteo_values_fidas1_hdf5=pd.DataFrame()
    meteo_values_fidas2_hdf5=pd.DataFrame()
    PM_values_fidas1_hdf5=pd.DataFrame()
    PM_values_fidas2_hdf5=pd.DataFrame()
    for k in range(mes_study_s, (mes_study_e + 1)):
        mes = "%02d" % (k)
        mes_int = int(mes)
        if k==8:
            end_day=31
        else:
            day_study_s=5
            end_day=5

        for i in range(day_study_s, (end_day + 1)):
            if i==23 or i==25 or i==26 or i==27 or i==29 or i==30:
                #25 Aug there is no data due to the flooding
                #26 Aug there is no data due to the flooding
                continue
            dia = "%02d" % (i)
            dia_int = int(dia)
            path_dia_fidas1 = '/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/original_files/fidas1_upper/2021' + mes + dia
            path_dia_fidas2 = '/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/original_files/fidas2_lower/2021' + mes + dia
            print(path_dia_fidas1)
            print(path_dia_fidas2)
            path_dia_fidas1_hdf5 = path_dia_fidas1+'/'+dia+mes+'21_F1_UP.h5'
            path_dia_fidas2_hdf5 = path_dia_fidas2+'/'+dia+mes+'21_F2_DOWN.h5'
            status_and_op_values_FIDAS1_daily,meteo_values_fidas1_hdf5_daily, psd_fidas1_hdf5_daily, PM_values_fidas1_hdf5_daily, diameters_fidas1_hdf5 = read_hdf5_fidas(path_dia_fidas1_hdf5)
            status_and_op_values_FIDAS2_daily, meteo_values_fidas2_hdf5_daily, psd_fidas2_hdf5_daily, PM_values_fidas2_hdf5_daily, diameters_fidas2_hdf5 = read_hdf5_fidas(
                path_dia_fidas2_hdf5)
            psd_fidas1_hdf5 = psd_fidas1_hdf5.append(psd_fidas1_hdf5_daily)
            psd_fidas2_hdf5 = psd_fidas2_hdf5.append(psd_fidas2_hdf5_daily)
            status_and_op_values_FIDAS1=status_and_op_values_FIDAS1.append(status_and_op_values_FIDAS1_daily)
            status_and_op_values_FIDAS2=status_and_op_values_FIDAS2.append(status_and_op_values_FIDAS2_daily)
            meteo_values_fidas1_hdf5=meteo_values_fidas1_hdf5.append(meteo_values_fidas1_hdf5_daily)
            meteo_values_fidas2_hdf5=meteo_values_fidas2_hdf5.append(meteo_values_fidas2_hdf5_daily)
            PM_values_fidas1_hdf5=PM_values_fidas1_hdf5.append(PM_values_fidas1_hdf5_daily)
            PM_values_fidas2_hdf5=PM_values_fidas2_hdf5.append(PM_values_fidas2_hdf5_daily)

    return status_and_op_values_FIDAS1,status_and_op_values_FIDAS2,meteo_values_fidas1_hdf5,meteo_values_fidas2_hdf5, psd_fidas1_hdf5,  psd_fidas2_hdf5,PM_values_fidas1_hdf5,PM_values_fidas2_hdf5, diameters_fidas1_hdf5,diameters_fidas2_hdf5

status_and_op_values_FIDAS1,status_and_op_values_FIDAS2,meteo_values_fidas1_hdf5,meteo_values_fidas2_hdf5, psd_fidas1_hdf5,psd_fidas2_hdf5, PM_values_fidas1_hdf5, PM_values_fidas2_hdf5,diameters_fidas1_hdf5,diameters_fidas2_hdf5 = load_all_fidas1_and_fidas2(mes_study_s=9,mes_study_e=9,day_study_s=4,end_day=5)

#We cut in bin 65 because is the last one covered by the fidas
diameters=diameters_fidas1_hdf5.iloc[0:65,:]

#there are 65 bins the rest contain not valid data
psd_fidas1_hdf5 = psd_fidas1_hdf5.iloc[:, 0:65]
psd_fidas1_hdf5['Cn']=psd_fidas1_hdf5.iloc[:, 0:65].sum(axis=1,min_count=1)
psd_fidas2_hdf5 = psd_fidas2_hdf5.iloc[:, 0:65]
psd_fidas2_hdf5['Cn']=psd_fidas2_hdf5.iloc[:, 0:65].sum(axis=1,min_count=1)

#values on 4th Sept from 19:09:49 to 19:45:15h are not valid in fidas 2 and some in fidas 1 in the morning
psd_fidas2_hdf5.loc['2021-09-04 19:09:49':'2021-09-04 19:45:15']=np.nan
psd_fidas1_hdf5.loc['2021-09-04 10:58:29':'2021-09-04 11:01:31']=np.nan


mes='09'
dia='05'
path = '/home/Earth/cgonzal6/Documents/Cristina/iceland/datos_sylvain_islandia/ICELAND_2021'+mes+dia+'_rawdata_sonic3D.nc'

#We create a function to read the psd_ .nc netcdf file lev1a and convert it into a dataframe
def open_sylvain_netcdf(path):

    #Open netcdf file
    f = nc(path, "r", format="NETCDF4")

    #First examination of the netcdf file
    f.variables

    for ncvar_name in f.variables:
        # List of name, units and shape of the variables in the netcdf file
        print(ncvar_name, f.variables[ncvar_name].units, f.variables[ncvar_name].shape)


    #Saving the metadata of time
    time_metadata_50hz = f.variables['time_series_50hz']
    time_start = datetime.strptime(time_metadata_50hz.getncattr('units')[14:34],'%d/%m/%Y %H:%M:%S')
    #Accessing data from time
    time_var = ma.getdata(f.variables['time_series_50hz'][:])
    time_end = datetime.strptime(time.strftime('%d/%m/%Y %H:%M:%S',time.localtime(time_start.timestamp()+time_var[-1])),'%d/%m/%Y %H:%M:%S')
    date_time_50hz = pd.date_range(time_start,time_end,  periods= time_var.shape[0], tz='UTC')

    time_metadata_1hz = f.variables['time_series_1hz']
    time_start = datetime.strptime(time_metadata_1hz.getncattr('units')[14:34],'%d/%m/%Y %H:%M:%S')
    #Accessing data from time
    time_var = ma.getdata(f.variables['time_series_1hz'][:])
    time_end = datetime.strptime(time.strftime('%d/%m/%Y %H:%M:%S',time.localtime(time_start.timestamp()+time_var[-1])),'%d/%m/%Y %H:%M:%S')
    date_time_1hz = pd.date_range(time_start,time_end,  periods= time_var.shape[0], tz='UTC')


    #We construct a dataframe with datetime and main variables of the netcdf file
    #Variables: psd_up, diam_min, diam_mean and diam_max
    sonics3d= pd.DataFrame()
    for idx, ncvar_name in enumerate(list(f.variables)[4:20]):
            ncvar_val = f.variables[ncvar_name][:]
            # Removing the mask
            ncvar_val = ma.getdata(ncvar_val)
            sonics3d[ncvar_name]=ncvar_val

    sonics3d.index = date_time_50hz # setting 'date' as index

    welas2_7= pd.DataFrame()
    for idx, ncvar_name in enumerate(list(f.variables)[20:34]):
            ncvar_val = f.variables[ncvar_name][:]
            # Removing the mask
            ncvar_val = ma.getdata(ncvar_val)
            welas2_7[ncvar_name]=ncvar_val
    welas2_7=  welas2_7.replace(-999, np.nan)  # This is to replace all the -9999 by nans
    welas2_7.index = date_time_1hz # setting 'date' as index
    welas2_7.columns = np.arange((welas2_7).shape[1])
    welas2_7['Cn']= welas2_7.iloc[:, 0:(welas2_7.shape[1])].sum(axis=1,min_count=1)

    welas3_7= pd.DataFrame()
    for idx, ncvar_name in enumerate(list(f.variables)[34:48]):
            ncvar_val = f.variables[ncvar_name][:]
            # Removing the mask
            ncvar_val = ma.getdata(ncvar_val)
            welas3_7[ncvar_name]=ncvar_val
    welas3_7 = welas3_7.replace(-999, np.nan)
    welas3_7.index = date_time_1hz # setting 'date' as index
    welas3_7.columns = np.arange((welas3_7).shape[1])
    welas3_7['Cn']= welas3_7.iloc[:, 0:(welas3_7.shape[1])].sum(axis=1,min_count=1)
    welas1_7= pd.DataFrame()
    for idx, ncvar_name in enumerate(list(f.variables)[48:62]):
            ncvar_val = f.variables[ncvar_name][:]
            # Removing the mask
            ncvar_val = ma.getdata(ncvar_val)
            welas1_7[ncvar_name]=ncvar_val
    welas1_7 = welas1_7.replace(-999, np.nan)
    welas1_7.index = date_time_1hz # setting 'date' as index
    welas1_7.columns = np.arange((welas1_7).shape[1])
    welas1_7['Cn']= welas1_7.iloc[:, 0:(welas1_7.shape[1])].sum(axis=1,min_count=1)
    diameters = pd.DataFrame(f.variables['diameter'][:])
    dlogd=pd.DataFrame(f.variables['Log10(delta_diameter)'][:])
    #Close the netcdf file
    f.close()

    return sonics3d,welas1_7,welas2_7,welas3_7,dlogd,diameters

sonics3d,welas1_7,welas2_7,welas3_7,dlogd_welas,diameters_welas=open_sylvain_netcdf(path)


#We convert PSD to mass
### Fidas 1 data HDF5 (1 value every second)
psd_fidas1_mass_hdf5 = PSD_in_mass(psd_fidas1_hdf5, diameters, 'log_mean')
psd_fidas1_hdf5 = psd_fidas1_hdf5 * pow(10, 6)  # we transform Particles/cm³ to Particles/m³
psd_fidas2_mass_hdf5 = PSD_in_mass(psd_fidas2_hdf5, diameters, 'log_mean')
psd_fidas2_hdf5 = psd_fidas2_hdf5 * pow(10, 6)  # we transform Particles/cm³ to Particles/m³

#values when we used the same inlet in both fidas
psd_fidas1_4sept=psd_fidas1_hdf5.loc['2021-09-04 11:00:00':'2021-09-05 09:15:00']
psd_fidas1_mass_4sept=psd_fidas1_mass_hdf5.loc['2021-09-04 11:00:00':'2021-09-05 09:15:00']
psd_fidas2_4sept=psd_fidas2_hdf5.loc['2021-09-04 11:00:00':'2021-09-05 09:15:00']
psd_fidas2_mass_4sept=psd_fidas2_mass_hdf5.loc['2021-09-04 11:00:00':'2021-09-05 09:15:00']
#values when we used the new inlet in fidas 1 and the old one in fidas 2
psd_fidas1_5sept=psd_fidas1_hdf5.loc['2021-09-05 09:15:00':'2021-09-05 22:32:59']
psd_fidas1_mass_5sept=psd_fidas1_mass_hdf5.loc['2021-09-05 09:15:00':'2021-09-05 22:32:59']
psd_fidas2_5sept=psd_fidas2_hdf5.loc['2021-09-05 09:15:00':'2021-09-05 22:32:59']
psd_fidas2_mass_5sept=psd_fidas2_mass_hdf5.loc['2021-09-05 09:15:00':'2021-09-05 22:32:59']

#Period of study
interval_of_study_start = '2021-09-05 10:00:00'
interval_of_study_end = '2021-09-05 18:00:00'

psd_fidas1_5sept=psd_fidas1_hdf5.loc[interval_of_study_start:interval_of_study_end]
psd_fidas1_mass_5sept=psd_fidas1_mass_hdf5.loc[interval_of_study_start:interval_of_study_end]
psd_fidas2_5sept=psd_fidas2_hdf5.loc[interval_of_study_start:interval_of_study_end]
psd_fidas2_mass_5sept=psd_fidas2_mass_hdf5.loc[interval_of_study_start:interval_of_study_end]


welas1_7=welas1_7.loc[interval_of_study_start:interval_of_study_end]
welas2_7=welas2_7.loc[interval_of_study_start:interval_of_study_end]
welas3_7=welas3_7.loc[interval_of_study_start:interval_of_study_end]

#Original data in #/cm³. We transfor them to micrograms/m³
welas1_7_mass=PSD_in_mass(welas1_7, diameters_welas,'')
welas1_7 = welas1_7 * pow(10, 6)  # we transform Particles/cm³ to Particles/m³
welas2_7_mass=PSD_in_mass(welas2_7, diameters_welas,'')
welas2_7 = welas2_7 * pow(10, 6)  # we transform Particles/cm³ to Particles/m³
welas3_7_mass=PSD_in_mass(welas3_7, diameters_welas,'')
welas3_7 = welas3_7 * pow(10, 6)  # we transform Particles/cm³ to Particles/m³

#We calculate the average of each min
psd_fidas1_avg1min_hdf5 = psd_fidas1_hdf5.resample('60s').mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
psd_fidas1_avg15min_hdf5 = psd_fidas1_hdf5.resample('900s').mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
psd_fidas1_avg15min_hdf5['Cn']=psd_fidas1_avg15min_hdf5.iloc[:, :-1].sum(min_count=1, axis=1)

psd_fidas2_avg1min_hdf5 = psd_fidas2_hdf5.resample('60s').mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
psd_fidas2_avg15min_hdf5 = psd_fidas2_hdf5.resample('900s').mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
psd_fidas2_avg15min_hdf5['Cn']=psd_fidas2_avg15min_hdf5.iloc[:, :-1].sum(min_count=1, axis=1)

psd_fidas1_mass_avg15min_hdf5 = psd_fidas1_mass_hdf5.resample('900s').mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
psd_fidas1_mass_avg15min_hdf5['Cn_mass']=psd_fidas1_mass_avg15min_hdf5.iloc[:, :-1].sum(min_count=1, axis=1)

psd_fidas2_mass_avg15min_hdf5 = psd_fidas2_mass_hdf5.resample('900s').mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
psd_fidas2_mass_avg15min_hdf5['Cn_mass']=psd_fidas2_mass_avg15min_hdf5.iloc[:, :-1].sum(min_count=1, axis=1)

welas1_7_mass_avg15min_hdf5 = welas1_7_mass.resample('900s').mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
welas1_7_mass_avg15min_hdf5['Cn_mass']=welas1_7_mass_avg15min_hdf5.iloc[:, :-1].sum(min_count=1, axis=1)
welas2_7_mass_avg15min_hdf5 = welas2_7_mass.resample('900s').mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
welas2_7_mass_avg15min_hdf5['Cn_mass']=welas2_7_mass_avg15min_hdf5.iloc[:, :-1].sum(min_count=1, axis=1)
welas3_7_mass_avg15min_hdf5 = welas3_7_mass.resample('900s').mean()  #TAKE CARE!!! In this case label='left' to agree with .promo files. This is not common in my scripts!
welas3_7_mass_avg15min_hdf5['Cn_mass']=welas3_7_mass_avg15min_hdf5.iloc[:, :-1].sum(min_count=1, axis=1)

path_folder = '/home/Earth/cgonzal6/Documents/Cristina/iceland/Graphs/'
plot_total_nb_15min(psd_fidas1_avg15min_hdf5,psd_fidas1_mass_avg15min_hdf5, diameters, 'log_mean', '15min_avg',
                    'Fidas1', 2, True, False, path_folder,
                    'fidas_upper_nb_mass_15min_4_5_sept_log_scale')

plot_total_nb_15min(psd_fidas2_avg15min_hdf5,psd_fidas2_mass_avg15min_hdf5, diameters, 'log_mean', '15min_avg',
                    'Fidas2', 2, True, False, path_folder,
                    'fidas_lower_nb_mass_15min_4_5_sept_log_scale')

plt.figure()
plt.plot(psd_fidas1_hdf5.Cn,label='Fidas1')
plt.plot(psd_fidas2_hdf5.Cn,label='Fidas2')
plt.legend()
plt.ylabel('Cn (# m⁻3)',fontsize=18)
dateFmt = md.DateFormatter('%H')
xlocator = md.HourLocator(interval=1)
hours = md.HourLocator(interval=2)  # mark every day at 00min
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.gca().set_xlim(psd_fidas1_hdf5.index[0], psd_fidas1_hdf5.index[len(psd_fidas1_hdf5.index) - 1])
plt.gca().xaxis.set_major_formatter(dateFmt)
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

plt.figure()
plt.plot(psd_fidas1_mass_hdf5.Cn_mass,label='Fidas1')
plt.plot(psd_fidas2_mass_hdf5.Cn_mass,label='Fidas2')
plt.plot(welas1_7_mass.Cn_mass,label='Welas 1.7m')
plt.plot(welas2_7_mass.Cn_mass,label='Welas 2.7m')
plt.plot(welas3_7_mass.Cn_mass,label='Welas 3.7m')
plt.legend()
plt.ylabel('Total mass (μgm⁻³)',fontsize=18)
dateFmt = md.DateFormatter('%H')
xlocator = md.HourLocator(interval=1)
hours = md.HourLocator(interval=2)  # mark every day at 00min
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.gca().set_xlim(psd_fidas1_hdf5.index[0], psd_fidas1_hdf5.index[len(psd_fidas1_hdf5.index) - 1])
plt.gca().xaxis.set_major_formatter(dateFmt)
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker


dlogd = [(math.log10(diameters.diam_max.iloc[idx] * pow(10, -6)) - math.log10(diameters.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters))]

##Mean of the period with the same inlet
psd_fidas1_4sept_avg_dlogd,psd_fidas1_4sept_avg_dlogd_norm,se_psd_fidas1_4sept_avg_dlogd,se_psd_fidas1_4sept_avg_dlogd_norm,nb_samples_fidas1_4sept=PSD_mean(
    psd_fidas1_4sept, dlogd,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_fidas2_4sept_avg_dlogd,psd_fidas2_4sept_avg_dlogd_norm,se_psd_fidas2_4sept_avg_dlogd,se_psd_fidas2_4sept_avg_dlogd_norm,nb_samples_fidas2_4sept=PSD_mean(
    psd_fidas2_4sept, dlogd,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_fidas1_mass_4sept_avg_dlogd,psd_fidas1_mass_4sept_avg_dlogd_norm,se_psd_fidas1_mass_4sept_avg_dlogd,se_psd_fidas1_mass_4sept_avg_dlogd_norm,nb_samples_fidas1_mass_4sept=PSD_mean(
    psd_fidas1_mass_4sept, dlogd,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_fidas2_mass_4sept_avg_dlogd,psd_fidas2_mass_4sept_avg_dlogd_norm,se_psd_fidas2_mass_4sept_avg_dlogd,se_psd_fidas2_mass_4sept_avg_dlogd_norm,nb_samples_fidas2_mass_4sept=PSD_mean(
    psd_fidas2_mass_4sept, dlogd,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)


##Mean of the period with different inlets plus welas
psd_fidas1_5sept_avg_dlogd,psd_fidas1_5sept_avg_dlogd_norm,se_psd_fidas1_5sept_avg_dlogd,se_psd_fidas1_5sept_avg_dlogd_norm,nb_samples_fidas1_5sept=PSD_mean(
    psd_fidas1_5sept, dlogd,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_fidas2_5sept_avg_dlogd,psd_fidas2_5sept_avg_dlogd_norm,se_psd_fidas2_5sept_avg_dlogd,se_psd_fidas2_5sept_avg_dlogd_norm,nb_samples_fidas2_5sept=PSD_mean(
    psd_fidas2_5sept, dlogd,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_fidas1_mass_5sept_avg_dlogd,psd_fidas1_mass_5sept_avg_dlogd_norm,se_psd_fidas1_mass_5sept_avg_dlogd,se_psd_fidas1_mass_5sept_avg_dlogd_norm,nb_samples_fidas1_mass_5sept=PSD_mean(
    psd_fidas1_mass_5sept, dlogd,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_fidas2_mass_5sept_avg_dlogd,psd_fidas2_mass_5sept_avg_dlogd_norm,se_psd_fidas2_mass_5sept_avg_dlogd,se_psd_fidas2_mass_5sept_avg_dlogd_norm,nb_samples_fidas2_mass_5sept=PSD_mean(
    psd_fidas2_mass_5sept, dlogd,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)


welas1_7_avg_dlogd,welas1_7_avg_dlogd_norm,se_welas1_7_avg_dlogd,se_welas1_7_avg_dlogd_norm,nb_samples_welas1_7=PSD_mean(
    welas1_7, dlogd_welas[0].tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

welas2_7_avg_dlogd,welas2_7_avg_dlogd_norm,se_welas2_7_avg_dlogd,se_welas2_7_avg_dlogd_norm,nb_samples_welas2_7=PSD_mean(
    welas2_7, dlogd_welas[0].tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

welas3_7_avg_dlogd,welas3_7_avg_dlogd_norm,se_welas3_7_avg_dlogd,se_welas3_7_avg_dlogd_norm,nb_samples_welas3_7=PSD_mean(
    welas3_7, dlogd_welas[0].tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

welas1_7_mass_avg_dlogd,welas1_7_mass_avg_dlogd_norm,se_welas1_7_mass_avg_dlogd,se_welas1_7_mass_avg_dlogd_norm,nb_samples_welas1_7_mass=PSD_mean(
    welas1_7_mass, dlogd_welas[0].tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

welas2_7_mass_avg_dlogd,welas2_7_mass_avg_dlogd_norm,se_welas2_7_mass_avg_dlogd,se_welas2_7_mass_avg_dlogd_norm,nb_samples_welas2_7=PSD_mean(
    welas2_7_mass, dlogd_welas[0].tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

welas3_7_mass_avg_dlogd,welas3_7_mass_avg_dlogd_norm,se_welas3_7_mass_avg_dlogd,se_welas3_7_mass_avg_dlogd_norm,nb_samples_welas3_7=PSD_mean(
    welas3_7_mass, dlogd_welas[0].tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)


# We plot the PSD calculating averages, median and percentiles taking into account each bin
def plot_PSD_together_upper_lower_per_bin(psd_fidas1_4sept_avg_dlogd,psd_fidas2_4sept_avg_dlogd,welas1_7_avg_dlogd,welas2_7_avg_dlogd,welas3_7_avg_dlogd,psd_fidas1_4sept_avg_dlogd_norm,psd_fidas2_4sept_avg_dlogd_norm,welas1_7_avg_dlogd_norm,welas2_7_avg_dlogd_norm,welas3_7_avg_dlogd_norm,psd_fidas1_mass_4sept_avg_dlogd,psd_fidas2_mass_4sept_avg_dlogd,welas1_7_mass_avg_dlogd,welas2_7_mass_avg_dlogd,welas3_7_mass_avg_dlogd,psd_fidas1_mass_4sept_avg_dlogd_norm,psd_fidas2_mass_4sept_avg_dlogd_norm,welas1_7_mass_avg_dlogd_norm,welas2_7_mass_avg_dlogd_norm,welas3_7_mass_avg_dlogd_norm,diameters,diameters_welas,label1,label2,label3,label4,label5,path_folder, name):
    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,
                                                  gridspec_kw={'hspace': 0.07})
    mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
                np.log(diameters.diam_max) - np.log(diameters.diam_min))

    # Subplot particles
    ax1.plot(mean_log_diam, psd_fidas1_4sept_avg_dlogd, '.-', markersize=4, label=label1,
             color='red')
    ax1.plot(mean_log_diam, psd_fidas2_4sept_avg_dlogd, '.-', markersize=4, label=label2,
             color='blue')
    ax1.plot(diameters_welas, welas1_7_avg_dlogd, '.-', markersize=4, label=label3,
             color='orange')
    ax1.plot(diameters_welas, welas2_7_avg_dlogd, '.-', markersize=4, label=label4,
             color='green')
    ax1.plot(diameters_welas, welas3_7_avg_dlogd, '.-', markersize=4, label=label5,
             color='yellow')
    ax1.legend(loc='upper center',
               bbox_to_anchor=(1.1, 1.3), fontsize=14, fancybox=False, shadow=False, ncol=4)
    ax1.set_ylabel('dN/dlogd (# m⁻³)', fontsize=18, labelpad=-1)
    ax1.set_xlim(0.18, 43)
    # ax1.set_ylim(bottom=1 * pow(10, 3), top=4 * pow(10, 8))
    # ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=16)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')

    # Subplot particles
    ax2.plot(mean_log_diam, psd_fidas1_4sept_avg_dlogd_norm, '.-', markersize=4,
             label=label1, color='red')
    ax2.plot(mean_log_diam, psd_fidas2_4sept_avg_dlogd_norm, '.-', markersize=4,
             label=label2, color='blue')
    ax2.plot(diameters_welas, welas1_7_avg_dlogd_norm, '.-', markersize=4, label=label3,
             color='orange')
    ax2.plot(diameters_welas, welas2_7_avg_dlogd_norm, '.-', markersize=4, label=label4,
             color='green')
    ax2.plot(diameters_welas, welas3_7_avg_dlogd_norm, '.-', markersize=4, label=label5,
             color='yellow')
    ax2.set_xlim(0.18, 43)
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax2.set_ylabel('Norm. dN/dlogd', fontsize=18, labelpad=-1)
    # ax2.set_ylim(bottom=1 * pow(10, -5), top=0.2)
    # ax1.set_ylim(bottom=0, top = 13)
    # ax1.set_xlabel('Mean diameter', fontsize=16)
    plt.rc('ytick', labelsize=16)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xscale('log')
    ax2.set_yscale('log')

    # Subplot mass
    ax3.plot(mean_log_diam, psd_fidas1_mass_4sept_avg_dlogd, '.-', markersize=4,
             label=label1, color='red')
    ax3.plot(mean_log_diam, psd_fidas2_mass_4sept_avg_dlogd, '.-', markersize=4,
             label=label2, color='blue')
    ax3.plot(diameters_welas, welas1_7_mass_avg_dlogd, '.-', markersize=4, label=label3,
             color='orange')
    ax3.plot(diameters_welas, welas2_7_mass_avg_dlogd, '.-', markersize=4, label=label4,
             color='green')
    ax3.plot(diameters_welas, welas3_7_mass_avg_dlogd, '.-', markersize=4, label=label5,
             color='yellow')
    ax3.set_xlim(0.18, 43)
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax1.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4, loc='best')
    ax3.set_ylabel('dM/dlogd (μgm⁻³)', fontsize=18, labelpad=-1)
    # ax3.set_ylim(bottom=1 * pow(10, -2), top=50 * pow(10, 3))
    # ax1.set_ylim(bottom=0, top = 13)
    ax3.set_xlabel('Mean diameter (µm)', fontsize=18)
    plt.rc('ytick', labelsize=16)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.xaxis.set_minor_locator(AutoMinorLocator())
    ax3.set_xscale('log')
    ax3.set_yscale('log')
    ax3.tick_params(axis='x', labelsize=16)

    # Subplot mass
    ax4.plot(mean_log_diam, psd_fidas1_mass_4sept_avg_dlogd_norm, '.-', markersize=4,
             label=label1, color='red')
    ax4.plot(mean_log_diam, psd_fidas2_mass_4sept_avg_dlogd_norm, '.-', markersize=4,
             label=label2, color='blue')
    ax4.plot(diameters_welas, welas1_7_mass_avg_dlogd_norm, '.-', markersize=4, label=label3,
             color='orange')
    ax4.plot(diameters_welas, welas2_7_mass_avg_dlogd_norm, '.-', markersize=4, label=label4,
          color='green')
    ax4.plot(diameters_welas, welas3_7_mass_avg_dlogd_norm, '.-', markersize=4, label=label5,
             color='yellow')
    ax4.set_xlim(0.18, 43)
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax4.legend(framealpha=1, frameon=True, fontsize=13, markerscale=2, loc='best')
    ax4.set_ylabel('Norm. dM/dlogd', fontsize=18, labelpad=-1)
    # ax4.set_ylim(bottom=0.5 * pow(10, -6), top=9 * pow(10, -2))
    # ax1.set_ylim(bottom=0, top = 13)
    ax4.set_xlabel('Mean diameter (µm)', fontsize=18)
    plt.rc('ytick', labelsize=16)
    ax4.grid(b=True, which='major', color='k', linestyle='-')
    ax4.grid(b=True, which='minor', color='grey', linestyle='--')
    ax4.yaxis.set_minor_locator(AutoMinorLocator())
    ax4.set_xscale('log')
    ax4.set_yscale('log')
    ax4.tick_params(axis='x', labelsize=16)

    fig2.set_size_inches(13, 9)
    fig2.savefig(path_folder + name)


plot_PSD_together_upper_lower_per_bin(psd_fidas1_4sept_avg_dlogd,psd_fidas2_4sept_avg_dlogd,psd_fidas1_4sept_avg_dlogd_norm,psd_fidas2_4sept_avg_dlogd_norm,psd_fidas1_mass_4sept_avg_dlogd,psd_fidas2_mass_4sept_avg_dlogd,psd_fidas1_mass_4sept_avg_dlogd_norm,psd_fidas2_mass_4sept_avg_dlogd_norm,diameters,'Fidas1 4th Sept','Fidas2 4th Sept',path_folder,'PSD_fidas1_vs_fidas2_same_inlet_4sept.png')

plot_PSD_together_upper_lower_per_bin(psd_fidas1_5sept_avg_dlogd,psd_fidas2_5sept_avg_dlogd,welas1_7_avg_dlogd,welas2_7_avg_dlogd,welas3_7_avg_dlogd,psd_fidas1_5sept_avg_dlogd_norm,psd_fidas2_5sept_avg_dlogd_norm,welas1_7_avg_dlogd_norm,welas2_7_avg_dlogd_norm,welas3_7_avg_dlogd_norm,psd_fidas1_mass_5sept_avg_dlogd,psd_fidas2_mass_5sept_avg_dlogd,welas1_7_mass_avg_dlogd,welas2_7_mass_avg_dlogd,welas3_7_mass_avg_dlogd,psd_fidas1_mass_5sept_avg_dlogd_norm,psd_fidas2_mass_5sept_avg_dlogd_norm,welas1_7_mass_avg_dlogd_norm,welas2_7_mass_avg_dlogd_norm,welas3_7_mass_avg_dlogd_norm,diameters,diameters_welas,'Fidas1 5th Sept 10-18h','Fidas2 5th Sept 10-18h','Welas1_7 5th Sept 10-18h','Welas2_7 5th Sept 10-18h','Welas3_7 5th Sept 10-18h',path_folder,'PSD_fidas1_vs_fidas2_welas_different_inlet_5sept.png')

