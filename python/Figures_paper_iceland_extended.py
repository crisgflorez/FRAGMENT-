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
from calculations_PSD import dM_dlogd_kok2011,dN_dlogd_kok2011,flux_u_star_or_zeta_avg,psd_classified_per_interval_ustar,psd_u_star_or_zeta_avg,variable_classified_per_wd_per_interval_ustar,flux_wd_u_star_or_zeta_avg,psd_per_wind_direction_per_u_star_or_zeta,psd_wd_u_star_or_zeta_avg,psd_classified_per_wd,PSD_in_mass, PSD_mean,PSD_median,PSD_P10,PSD_P90, PSD_in_volume,vol_weighted_diameter,nb_weighted_diameter,variable_classified_per_wd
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
from Dust_flux_calculations_final import calculations_dust_fluxes
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
from matplotlib.ticker import AutoMinorLocator
import copy
from scipy.integrate import quad
import matplotlib as mpl
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr
from Open_netcdf_files import open_psd_netcdf, open_op_par_netcdf
from calculations_PSD import PSD_mean
import os
from netCDF4 import Dataset as nc
from io import StringIO
from datetime import datetime
import os.path
from glob import glob
import readTob1
import pytz
import datetime
from datetime import datetime
from datetime import timedelta
from calendar import monthrange
import math
import struct
import os
import numpy.ma as ma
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
########################################################################################
########################################################################################

###Fidas 1_ upper level1b
#path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev1b/fidas1_upper/psd_upper_20210811_171600.nc'
#psd_dataframe_upper, diameters=open_psd_netcdf(path)
#psd_dataframe_upper= psd_dataframe_upper.replace(-9999, np.nan)

# We transform psd from number to mass in micrograms/m³
#psd_dataframe_upper['Cn'] = psd_dataframe_upper.iloc[:, 0:(psd_dataframe_upper.shape[1])].sum(axis=1, min_count=1)
#psd_dataframe_upper_mass = PSD_in_mass(psd_dataframe_upper, diameters, 'log_mean')
#psd_dataframe_upper = psd_dataframe_upper * pow(10, 6)  # we transform Particles/cm³ to Particles/m³

#path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev1b/fidas1_upper/meteo_upper_20210811_171600.nc'
#meteo_dataframe_upper=open_op_par_netcdf(path)
#meteo_dataframe_upper= meteo_dataframe_upper.replace(-9999, np.nan)

#path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev1b/fidas1_upper/op_par_upper_20210811_171600.nc'
#op_par_dataframe_upper=open_op_par_netcdf(path)
#op_par_dataframe_upper= op_par_dataframe_upper.replace(-9999, np.nan)

###Fidas 2_ lower level1b
#path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev1b/fidas2_lower/psd_lower_20210811_171600.nc'
#psd_dataframe_lower, diameters=open_psd_netcdf(path)
#psd_dataframe_lower= psd_dataframe_lower.replace(-9999, np.nan)


#psd_dataframe_lower['Cn'] = psd_dataframe_lower.iloc[:, 0:(psd_dataframe_lower.shape[1])].sum(axis=1, min_count=1)
#psd_dataframe_lower_mass = PSD_in_mass(psd_dataframe_lower, diameters, 'log_mean')
#psd_dataframe_lower = psd_dataframe_lower * pow(10, 6)  # we transform Particles/cm³ to Particles/m³

#path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev1b/fidas2_lower/meteo_lower_20210811_171600.nc'
#meteo_dataframe_lower=open_op_par_netcdf(path)
#meteo_dataframe_lower= meteo_dataframe_lower.replace(-9999, np.nan)

#path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev1b/fidas2_lower/op_par_lower_20210811_171600.nc'
#op_par_dataframe_lower=open_op_par_netcdf(path)
#op_par_dataframe_lower= op_par_dataframe_lower.replace(-9999, np.nan)


###Fidas 1_ upper level2
path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev2/fidas1_upper/psd_upper_15avg_20210811_173000.nc'
psd_dataframe_upper_15avg, diameters=open_psd_netcdf(path)
psd_dataframe_upper_15avg= psd_dataframe_upper_15avg.replace(-9999, np.nan)

psd_dataframe_upper_15avg['Cn'] = psd_dataframe_upper_15avg.iloc[:, 0:(psd_dataframe_upper_15avg.shape[1])].sum(axis=1, min_count=1)
psd_dataframe_upper_mass_15avg = PSD_in_mass(psd_dataframe_upper_15avg, diameters, 'log_mean')
psd_dataframe_upper_15avg = psd_dataframe_upper_15avg * pow(10, 6)  # we transform Particles/cm³ to Particles/m³

#path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev2/fidas1_upper/meteo_upper_15avg_20210811_173000.nc'
#meteo_dataframe_upper_15avg=open_op_par_netcdf(path)
#meteo_dataframe_upper_15avg= meteo_dataframe_upper_15avg.replace(-9999, np.nan)

#path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev2/fidas1_upper/op_par_upper_15avg_20210811_173000.nc'
#op_par_dataframe_upper_15avg=open_op_par_netcdf(path)
#op_par_dataframe_upper_15avg= op_par_dataframe_upper_15avg.replace(-9999, np.nan)


###Fidas 2_ lower level2
path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev2/fidas2_lower/psd_lower_15avg_20210811_173000.nc'
psd_dataframe_lower_15avg, diameters=open_psd_netcdf(path)
psd_dataframe_lower_15avg= psd_dataframe_lower_15avg.replace(-9999, np.nan)

psd_dataframe_lower_15avg['Cn'] = psd_dataframe_lower_15avg.iloc[:, 0:(psd_dataframe_lower_15avg.shape[1])].sum(axis=1, min_count=1)
psd_dataframe_lower_mass_15avg = PSD_in_mass(psd_dataframe_lower_15avg, diameters, 'log_mean')
psd_dataframe_lower_15avg = psd_dataframe_lower_15avg * pow(10, 6)  # we transform Particles/cm³ to Particles/m³

#path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev2/fidas2_lower/meteo_lower_15avg_20210811_173000.nc'
#meteo_dataframe_lower_15avg=open_op_par_netcdf(path)
#meteo_dataframe_lower_15avg= meteo_dataframe_lower_15avg.replace(-9999, np.nan)

#path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev2/fidas2_lower/op_par_lower_15avg_20210811_173000.nc'
#op_par_dataframe_lower_15avg=open_op_par_netcdf(path)
#op_par_dataframe_lower_15avg= op_par_dataframe_lower_15avg.replace(-9999, np.nan)

def load_all_welas_data():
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
        #sonics3d= pd.DataFrame()
        #for idx, ncvar_name in enumerate(list(f.variables)[4:20]):
        #        ncvar_val = f.variables[ncvar_name][:]
                # Removing the mask
        #        ncvar_val = ma.getdata(ncvar_val)
        #        sonics3d[ncvar_name]=ncvar_val

        #sonics3d.index = date_time_50hz # setting 'date' as index
        #heights=['u_1','v_1','w_1','t_1','u_2','v_2','w_2','t_2','u_3','v_3','w_3','t_3','u_4','v_4','w_4','t_4']
        #height_sonics3d = float((sonics3d.columns[0][8:11]).replace('_', '.'))
        #sonics3d.columns=heights

        welas2_7= pd.DataFrame()
        for idx, ncvar_name in enumerate(list(f.variables)[20:34]):
                ncvar_val = f.variables[ncvar_name][:]
                # Removing the mask
                ncvar_val = ma.getdata(ncvar_val)
                welas2_7[ncvar_name]=ncvar_val
        welas2_7=  welas2_7.replace(-999, np.nan)  # This is to replace all the -9999 by nans
        welas2_7.index = date_time_1hz # setting 'date' as index
        welas2_7['Cn']= welas2_7.iloc[:, 0:(welas2_7.shape[1])].sum(axis=1,min_count=1)
        bins = ['Bin' + str(n + 1) for n in range(14)]
        bins.append('Cn')
        height_welas2_7=float((welas2_7.columns[0][7:10]).replace('_','.'))
        welas2_7.columns=bins

        welas3_7= pd.DataFrame()
        for idx, ncvar_name in enumerate(list(f.variables)[34:48]):
                ncvar_val = f.variables[ncvar_name][:]
                # Removing the mask
                ncvar_val = ma.getdata(ncvar_val)
                welas3_7[ncvar_name]=ncvar_val
        welas3_7 = welas3_7.replace(-999, np.nan)
        welas3_7.index = date_time_1hz # setting 'date' as index
        welas3_7['Cn']= welas3_7.iloc[:, 0:(welas3_7.shape[1])].sum(axis=1,min_count=1)
        height_welas3_7=float((welas3_7.columns[0][7:10]).replace('_','.'))
        welas3_7.columns = bins

        welas1_7= pd.DataFrame()
        for idx, ncvar_name in enumerate(list(f.variables)[48:62]):
                ncvar_val = f.variables[ncvar_name][:]
                # Removing the mask
                ncvar_val = ma.getdata(ncvar_val)
                welas1_7[ncvar_name]=ncvar_val
        welas1_7 = welas1_7.replace(-999, np.nan)
        welas1_7.index = date_time_1hz # setting 'date' as index
        welas1_7['Cn']= welas1_7.iloc[:, 0:(welas1_7.shape[1])].sum(axis=1,min_count=1)
        height_welas1_7=float((welas1_7.columns[0][7:10]).replace('_','.'))
        welas1_7.columns = bins
        diameters = pd.DataFrame(f.variables['diameter'][:])
        dlogd=pd.DataFrame(f.variables['Log10(delta_diameter)'][:])
        #Close the netcdf file
        f.close()

        return welas1_7,height_welas1_7,welas2_7,height_welas2_7,welas3_7,height_welas3_7,dlogd,diameters

    #sonics3d_complete = pd.DataFrame()  # To create an empty data frame
    welas1_7_complete =pd.DataFrame()
    welas2_7_complete=pd.DataFrame()
    welas3_7_complete=pd.DataFrame()
    #height_sonics3d_complete=[]
    height_welas1_7_complete=[]
    height_welas2_7_complete = []
    height_welas3_7_complete = []

    path_dia = '/home/Earth/cgonzal6/Documents/Cristina/iceland/datos_sylvain_islandia/'
    print(path_dia)
    all_files=os.listdir(path_dia)
    all_files.sort()
    for name_file in all_files:
        if name_file.endswith(".nc"):
            welas1_7,height_welas1_7,welas2_7,height_welas2_7,welas3_7,height_welas3_7,dlogd,diameters=open_sylvain_netcdf(path_dia+name_file)
            #sonics3d_complete=sonics3d_complete.append(sonics3d)
            #height_sonics3d_complete = np.append(height_sonics3d_complete, np.array(height_sonics3d))
            welas1_7_complete=welas1_7_complete.append(welas1_7)
            height_welas1_7_complete=np.append(height_welas1_7_complete,np.array(height_welas1_7))
            welas2_7_complete=welas2_7_complete.append(welas2_7)
            height_welas2_7_complete=np.append(height_welas2_7_complete,np.array(height_welas2_7))
            welas3_7_complete=welas3_7_complete.append(welas3_7)
            height_welas3_7_complete=np.append(height_welas3_7_complete,np.array(height_welas3_7))
    #height_sonics3d_complete=pd.DataFrame(height_sonics3d_complete)
    #height_sonics3d_complete.index=height_sonics3d_complete.index
    #height_welas1_7_complete=pd.DataFrame(height_welas1_7_complete)
    #height_welas1_7_complete.index=welas1_7_complete.index
    #height_welas2_7_complete = pd.DataFrame(height_welas2_7_complete)
    #height_welas2_7_complete.index = welas2_7_complete.index
    #height_welas3_7_complete = pd.DataFrame(height_welas3_7_complete)
    #height_welas3_7_complete.index = welas3_7_complete.index

    return welas1_7_complete,height_welas1_7_complete,welas2_7_complete,height_welas2_7_complete,welas3_7_complete,height_welas3_7_complete,dlogd,diameters

welas1,height_welas1,welas2,height_welas2,welas3,height_welas3,dlogd_welas,diameters_welas=load_all_welas_data()


#Original data in #/cm³. We transfor them to micrograms/m³
welas1_mass=PSD_in_mass(welas1, diameters_welas,'')
welas1=welas1* pow(10, 6)  # we transform Particles/cm³ to Particles/m³
welas2_mass=PSD_in_mass(welas2, diameters_welas,'')
welas2=welas2* pow(10, 6)  # we transform Particles/cm³ to Particles/m³
welas3_mass=PSD_in_mass(welas3, diameters_welas,'')
welas3=welas3* pow(10, 6)  # we transform Particles/cm³ to Particles/m³

#We create the same columns than in diameters_fidas
diameters_welas['diam_min']=diameters_welas[0]/np.sqrt(10**dlogd_welas[0])
diameters_welas['diam_max']=(diameters_welas[0])**2/diameters_welas['diam_min']
diameters_welas=diameters_welas.iloc[:,1:]

#15min average
welas1_15avg=welas1.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00
welas2_15avg=welas2.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00
welas3_15avg=welas3.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00

welas1_mass_15avg=welas1_mass.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00
welas2_mass_15avg=welas2_mass.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00
welas3_mass_15avg=welas3_mass.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00


dlogd = [(math.log10(diameters.diam_max.iloc[idx] * pow(10, -6)) - math.log10(diameters.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters))]

##Mean PSD of the whole campaign
psd_fidas1_iceland_avg_dlogd,psd_fidas1_iceland_avg_dlogd_norm,se_psd_fidas1_iceland_avg_dlogd,se_psd_fidas1_iceland_avg_dlogd_norm,nb_samples_fidas1_iceland=PSD_mean(
    psd_dataframe_upper_15avg, dlogd,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_fidas2_iceland_avg_dlogd,psd_fidas2_iceland_avg_dlogd_norm,se_psd_fidas2_iceland_avg_dlogd,se_psd_fidas2_iceland_avg_dlogd_norm,nb_samples_fidas2_iceland=PSD_mean(
    psd_dataframe_lower_15avg, dlogd,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_welas1_iceland_avg_dlogd,psd_welas1_iceland_avg_dlogd_norm,se_psd_welas1_iceland_avg_dlogd,se_psd_welas1_iceland_avg_dlogd_norm,nb_samples_welas1_iceland=PSD_mean(
    welas1_15avg, dlogd_welas[0].values.tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_welas2_iceland_avg_dlogd,psd_welas2_iceland_avg_dlogd_norm,se_psd_welas2_iceland_avg_dlogd,se_psd_welas2_iceland_avg_dlogd_norm,nb_samples_welas2_iceland=PSD_mean(
    welas2_15avg, dlogd_welas[0].values.tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_welas3_iceland_avg_dlogd,psd_welas3_iceland_avg_dlogd_norm,se_psd_welas3_iceland_avg_dlogd,se_psd_welas3_iceland_avg_dlogd_norm,nb_samples_welas3_iceland=PSD_mean(
    welas3_15avg, dlogd_welas[0].values.tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)


psd_fidas1_mass_iceland_avg_dlogd,psd_fidas1_mass_iceland_avg_dlogd_norm,se_psd_fidas1_mass_iceland_avg_dlogd,se_psd_fidas1_mass_iceland_avg_dlogd_norm,nb_samples_fidas1_mass_iceland=PSD_mean(
    psd_dataframe_upper_mass_15avg, dlogd,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_fidas2_mass_iceland_avg_dlogd,psd_fidas2_mass_iceland_avg_dlogd_norm,se_psd_fidas2_mass_iceland_avg_dlogd,se_psd_fidas2_mass_iceland_avg_dlogd_norm,nb_samples_fidas2_mass_iceland=PSD_mean(
    psd_dataframe_lower_mass_15avg, dlogd,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_welas1_mass_iceland_avg_dlogd,psd_welas1_mass_iceland_avg_dlogd_norm,se_psd_welas1_mass_iceland_avg_dlogd,se_psd_welas1_mass_iceland_avg_dlogd_norm,nb_samples_welas1_mass_iceland=PSD_mean(
    welas1_mass_15avg, dlogd_welas[0].values.tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_welas2_mass_iceland_avg_dlogd,psd_welas2_mass_iceland_avg_dlogd_norm,se_psd_welas2_mass_iceland_avg_dlogd,se_psd_welas2_mass_iceland_avg_dlogd_norm,nb_samples_welas2_mass_iceland=PSD_mean(
    welas2_mass_15avg, dlogd_welas[0].values.tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_welas3_mass_iceland_avg_dlogd,psd_welas3_mass_iceland_avg_dlogd_norm,se_psd_welas3_mass_iceland_avg_dlogd,se_psd_welas3_mass_iceland_avg_dlogd_norm,nb_samples_welas3_mass_iceland=PSD_mean(
    welas3_mass_15avg, dlogd_welas[0].values.tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)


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

path_folder = '/home/Earth/cgonzal6/Documents/Cristina/iceland/Graphs/'
plot_PSD_together_upper_lower_per_bin(psd_fidas1_iceland_avg_dlogd, psd_fidas2_iceland_avg_dlogd,
                                      psd_fidas1_iceland_avg_dlogd_norm, psd_fidas2_iceland_avg_dlogd_norm,
                                      psd_fidas1_mass_iceland_avg_dlogd, psd_fidas2_mass_iceland_avg_dlogd,
                                      psd_fidas1_mass_iceland_avg_dlogd_norm, psd_fidas2_mass_iceland_avg_dlogd_norm,
                                      diameters, 'Fidas1 whole campaign Iceland', 'Fidas2 whole campaign Iceland', path_folder,
                                      'PSD_fidas1_vs_fidas2_iceland.png')

plot_PSD_together_upper_lower_per_bin(psd_fidas1_4sept_avg_dlogd,psd_fidas2_4sept_avg_dlogd,psd_fidas1_4sept_avg_dlogd_norm,psd_fidas2_4sept_avg_dlogd_norm,psd_fidas1_mass_4sept_avg_dlogd,psd_fidas2_mass_4sept_avg_dlogd,psd_fidas1_mass_4sept_avg_dlogd_norm,psd_fidas2_mass_4sept_avg_dlogd_norm,diameters,'Fidas1 4th Sept','Fidas2 4th Sept',path_folder,'PSD_fidas1_vs_fidas2_same_inlet_4sept.png')

plot_PSD_together_upper_lower_per_bin(psd_fidas1_iceland_avg_dlogd,psd_fidas2_iceland_avg_dlogd,psd_fidas1_iceland_avg_dlogd_norm,psd_fidas2_iceland_avg_dlogd_norm,psd_fidas1_mass_iceland_avg_dlogd,psd_fidas2_mass_iceland_avg_dlogd,psd_fidas1_mass_iceland_avg_dlogd_norm,psd_fidas2_mass_iceland_avg_dlogd_norm,diameters,'Fidas1 4th Sept','Fidas2 4th Sept',path_folder,'PSD_fidas1_vs_fidas2_same_inlet_4sept.png')

plot_PSD_together_upper_lower_per_bin(psd_fidas1_iceland_avg_dlogd,psd_fidas2_iceland_avg_dlogd,psd_welas1_iceland_avg_dlogd,psd_welas2_iceland_avg_dlogd,psd_welas3_iceland_avg_dlogd,psd_fidas1_iceland_avg_dlogd_norm,psd_fidas2_iceland_avg_dlogd_norm,psd_welas1_iceland_avg_dlogd_norm,psd_welas2_iceland_avg_dlogd_norm,psd_welas3_iceland_avg_dlogd_norm,psd_fidas1_mass_iceland_avg_dlogd,psd_fidas2_mass_iceland_avg_dlogd,psd_welas1_mass_iceland_avg_dlogd,psd_welas2_mass_iceland_avg_dlogd,psd_welas3_mass_iceland_avg_dlogd,psd_fidas1_mass_iceland_avg_dlogd_norm,psd_fidas2_mass_iceland_avg_dlogd_norm,psd_welas1_mass_iceland_avg_dlogd_norm,psd_welas2_mass_iceland_avg_dlogd_norm,psd_welas3_mass_iceland_avg_dlogd_norm,diameters,diameters_welas,'Fidas 1_upper','Fidas 2_lower','Welas 1','Welas 2','Welas 3',path_folder, 'PSD_iceland_comparison.png')






plt.figure()
plt.plot(op_par_dataframe_lower.flor_lower)
dateFmt = md.DateFormatter('%d%b')
xlocator = md.DayLocator(interval=2)
hours = md.DayLocator(interval=1)  # mark every day at 00min
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.gca().set_xlim(meteo_dataframe.index[0], meteo_dataframe.index[len(meteo_dataframe.index) - 1])
plt.ylabel('Cn (#/cm³)')
plt.title('Fidas 2_lower')
plt.gca().xaxis.set_major_formatter(dateFmt)
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)



welas1_7['Cn_0.2_1'] = welas1_7.iloc[:, 0:6].sum(axis=1,min_count=1)
welas1_7_mass['Cn_mass_0.2_1'] = welas1_7_mass.iloc[:, 0:6].sum(axis=1,min_count=1)
welas2_7['Cn_0.2_1'] = welas2_7.iloc[:, 0:6].sum(axis=1,min_count=1)
welas2_7_mass['Cn_mass_0.2_1'] = welas2_7_mass.iloc[:, 0:6].sum(axis=1,min_count=1)
welas3_7['Cn_0.2_1'] = welas3_7.iloc[:, 0:6].sum(axis=1,min_count=1)
welas3_7_mass['Cn_mass_0.2_1'] = welas3_7_mass.iloc[:, 0:6].sum(axis=1,min_count=1)

welas1_7['Cn_0.2_2.3'] = welas1_7.iloc[:, 0:9].sum(axis=1,min_count=1)
welas1_7_mass['Cn_mass_0.2_2.3'] = welas1_7_mass.iloc[:, 0:9].sum(axis=1,min_count=1)
welas2_7['Cn_0.2_2.3'] = welas2_7.iloc[:, 0:9].sum(axis=1,min_count=1)
welas2_7_mass['Cn_mass_0.2_2.3'] = welas2_7_mass.iloc[:, 0:9].sum(axis=1,min_count=1)
welas3_7['Cn_0.2_2.3'] = welas3_7.iloc[:, 0:9].sum(axis=1,min_count=1)
welas3_7_mass['Cn_mass_0.2_2.3'] = welas3_7_mass.iloc[:, 0:9].sum(axis=1,min_count=1)

welas1_7['Cn_0.2_8.9'] = welas1_7.Cn
welas1_7_mass['Cn_mass_0.2_8.9'] = welas1_7_mass.Cn_mass
welas2_7['Cn_0.2_8.9'] = welas2_7.Cn
welas2_7_mass['Cn_mass_0.2_8.9'] = welas2_7_mass.Cn_mass
welas3_7['Cn_0.2_8.9'] = welas3_7.Cn
welas3_7_mass['Cn_mass_0.2_8.9'] = welas3_7_mass.Cn_mass


smps