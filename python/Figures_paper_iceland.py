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
#Load welas data from Iceland
def load_all_welas_data(specific_file):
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
    if len(specific_file)!=0:
        name_file=specific_file
        welas1_7, height_welas1_7, welas2_7, height_welas2_7, welas3_7, height_welas3_7, dlogd, diameters = open_sylvain_netcdf(
            path_dia + name_file)
        welas1_7_complete = welas1_7_complete.append(welas1_7)
        height_welas1_7_complete= height_welas1_7_complete.append(height_welas1_7)
        welas2_7_complete = welas2_7_complete.append(welas2_7)
        height_welas2_7_complete = height_welas2_7_complete.append(height_welas2_7)
        welas3_7_complete = welas3_7_complete.append(welas3_7)
        height_welas3_7_complete = height_welas3_7_complete.append(height_welas3_7)
    else:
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

welas1,height_welas1,welas2,height_welas2,welas3,height_welas3,dlogd_welas_iceland,diameters_welas_iceland=load_all_welas_data(specific_file='')

#15min average
welas1_15avg_iceland=welas1.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00
welas2_15avg_iceland=welas2.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00
welas3_15avg_iceland=welas3.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00

del welas1,welas2,welas3

###Fidas 1_ upper level2
path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev2/fidas1_upper/psd_upper_15avg_20210811_173000.nc'
psd_dataframe_upper_15avg_iceland, diameters_fidas_iceland=open_psd_netcdf(path)
psd_dataframe_upper_15avg_iceland= psd_dataframe_upper_15avg_iceland.replace(-9999, np.nan)

psd_dataframe_upper_15avg_iceland['Cn'] = psd_dataframe_upper_15avg_iceland.iloc[:, 0:(psd_dataframe_upper_15avg_iceland.shape[1])].sum(axis=1, min_count=1)

###Fidas 2_ lower level2
path='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev2/fidas2_lower/psd_lower_15avg_20210811_173000.nc'
psd_dataframe_lower_15avg_iceland, diameters_fidas_iceland=open_psd_netcdf(path)
psd_dataframe_lower_15avg_iceland= psd_dataframe_lower_15avg_iceland.replace(-9999, np.nan)

psd_dataframe_lower_15avg_iceland['Cn'] = psd_dataframe_lower_15avg_iceland.iloc[:, 0:(psd_dataframe_lower_15avg_iceland.shape[1])].sum(axis=1, min_count=1)

#We change diam_mean because we want this to be sqrt(diam_min*diam_max)
diameters_fidas_iceland['diam_mean']=np.sqrt(diameters_fidas_iceland.diam_min*diameters_fidas_iceland.diam_max)
dlogd_fidas_iceland = [(math.log10(diameters_fidas_iceland.diam_max.iloc[idx] * pow(10, -6)) - math.log10(diameters_fidas_iceland.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters_fidas_iceland))]

#We select the common periods in which fidas and welas were working at the same time
welas1_15avg_iceland=welas1_15avg_iceland.loc[welas1_15avg_iceland.index[0]:psd_dataframe_lower_15avg_iceland.index[-1]]
welas2_15avg_iceland=welas2_15avg_iceland.loc[welas1_15avg_iceland.index[0]:welas1_15avg_iceland.index[-1]]
welas3_15avg_iceland=welas3_15avg_iceland.loc[welas1_15avg_iceland.index[0]:welas1_15avg_iceland.index[-1]]
psd_dataframe_lower_15avg_iceland=psd_dataframe_lower_15avg_iceland.loc[welas1_15avg_iceland.index[0]:welas1_15avg_iceland.index[-1]]
psd_dataframe_upper_15avg_iceland=psd_dataframe_upper_15avg_iceland.loc[welas1_15avg_iceland.index[0]:welas1_15avg_iceland.index[-1]]

psd_dataframe_upper_15avg_iceland.iloc[psd_dataframe_lower_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
psd_dataframe_lower_15avg_iceland.iloc[psd_dataframe_upper_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan

welas1_15avg_iceland.iloc[psd_dataframe_upper_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
welas2_15avg_iceland.iloc[psd_dataframe_upper_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
welas3_15avg_iceland.iloc[psd_dataframe_upper_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan

psd_dataframe_upper_15avg_iceland.iloc[welas1_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
psd_dataframe_lower_15avg_iceland.iloc[welas1_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
psd_dataframe_upper_15avg_iceland.iloc[welas2_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
psd_dataframe_lower_15avg_iceland.iloc[welas2_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
psd_dataframe_upper_15avg_iceland.iloc[welas3_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
psd_dataframe_lower_15avg_iceland.iloc[welas3_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan

welas1_15avg_iceland.iloc[welas2_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
welas1_15avg_iceland.iloc[welas3_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
welas2_15avg_iceland.iloc[welas1_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
welas2_15avg_iceland.iloc[welas3_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
welas3_15avg_iceland.iloc[welas2_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
welas3_15avg_iceland.iloc[welas1_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan

#We convert concentrations to mass
#Original data in #/cm³. We transfor them to micrograms/m³
welas1_mass_15avg_iceland=PSD_in_mass(welas1_15avg_iceland, diameters_welas_iceland,'')
welas1_15avg_iceland=welas1_15avg_iceland* pow(10, 6)  # we transform Particles/cm³ to Particles/m³
welas2_mass_15avg_iceland=PSD_in_mass(welas2_15avg_iceland, diameters_welas_iceland,'')
welas2_15avg_iceland=welas2_15avg_iceland* pow(10, 6)  # we transform Particles/cm³ to Particles/m³
welas3_mass_15avg_iceland=PSD_in_mass(welas3_15avg_iceland, diameters_welas_iceland,'')
welas3_15avg_iceland=welas3_15avg_iceland* pow(10, 6)  # we transform Particles/cm³ to Particles/m³
psd_dataframe_upper_mass_15avg_iceland = PSD_in_mass(psd_dataframe_upper_15avg_iceland, diameters_fidas_iceland, 'log_mean')
psd_dataframe_upper_15avg_iceland = psd_dataframe_upper_15avg_iceland * pow(10, 6)  # we transform Particles/cm³ to Particles/m³
psd_dataframe_lower_mass_15avg_iceland = PSD_in_mass(psd_dataframe_lower_15avg_iceland, diameters_fidas_iceland, 'log_mean')
psd_dataframe_lower_15avg_iceland = psd_dataframe_lower_15avg_iceland * pow(10, 6)  # we transform Particles/cm³ to Particles/m³

#We create the same columns than in diameters_fidas
diameters_welas_iceland['diam_min']=diameters_welas_iceland[0]/np.sqrt(10**dlogd_welas_iceland[0])
diameters_welas_iceland['diam_max']=(diameters_welas_iceland[0])**2/diameters_welas_iceland['diam_min']
diameters_welas_iceland=diameters_welas_iceland.iloc[:,1:]

##Mean PSD of the whole campaign
psd_fidas1_iceland_avg_dlogd,psd_fidas1_iceland_avg_dlogd_norm,se_psd_fidas1_iceland_avg_dlogd,se_psd_fidas1_iceland_avg_dlogd_norm,nb_samples_fidas1_iceland=PSD_mean(
    psd_dataframe_upper_15avg_iceland, dlogd_fidas_iceland,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_fidas2_iceland_avg_dlogd,psd_fidas2_iceland_avg_dlogd_norm,se_psd_fidas2_iceland_avg_dlogd,se_psd_fidas2_iceland_avg_dlogd_norm,nb_samples_fidas2_iceland=PSD_mean(
    psd_dataframe_lower_15avg_iceland, dlogd_fidas_iceland,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_welas1_iceland_avg_dlogd,psd_welas1_iceland_avg_dlogd_norm,se_psd_welas1_iceland_avg_dlogd,se_psd_welas1_iceland_avg_dlogd_norm,nb_samples_welas1_iceland=PSD_mean(
    welas1_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_welas2_iceland_avg_dlogd,psd_welas2_iceland_avg_dlogd_norm,se_psd_welas2_iceland_avg_dlogd,se_psd_welas2_iceland_avg_dlogd_norm,nb_samples_welas2_iceland=PSD_mean(
    welas2_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_welas3_iceland_avg_dlogd,psd_welas3_iceland_avg_dlogd_norm,se_psd_welas3_iceland_avg_dlogd,se_psd_welas3_iceland_avg_dlogd_norm,nb_samples_welas3_iceland=PSD_mean(
    welas3_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)


psd_fidas1_mass_iceland_avg_dlogd,psd_fidas1_mass_iceland_avg_dlogd_norm,se_psd_fidas1_mass_iceland_avg_dlogd,se_psd_fidas1_mass_iceland_avg_dlogd_norm,nb_samples_fidas1_mass_iceland=PSD_mean(
    psd_dataframe_upper_mass_15avg_iceland, dlogd_fidas_iceland,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_fidas2_mass_iceland_avg_dlogd,psd_fidas2_mass_iceland_avg_dlogd_norm,se_psd_fidas2_mass_iceland_avg_dlogd,se_psd_fidas2_mass_iceland_avg_dlogd_norm,nb_samples_fidas2_mass_iceland=PSD_mean(
    psd_dataframe_lower_mass_15avg_iceland, dlogd_fidas_iceland,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_welas1_mass_iceland_avg_dlogd,psd_welas1_mass_iceland_avg_dlogd_norm,se_psd_welas1_mass_iceland_avg_dlogd,se_psd_welas1_mass_iceland_avg_dlogd_norm,nb_samples_welas1_mass_iceland=PSD_mean(
    welas1_mass_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_welas2_mass_iceland_avg_dlogd,psd_welas2_mass_iceland_avg_dlogd_norm,se_psd_welas2_mass_iceland_avg_dlogd,se_psd_welas2_mass_iceland_avg_dlogd_norm,nb_samples_welas2_mass_iceland=PSD_mean(
    welas2_mass_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_welas3_mass_iceland_avg_dlogd,psd_welas3_mass_iceland_avg_dlogd_norm,se_psd_welas3_mass_iceland_avg_dlogd,se_psd_welas3_mass_iceland_avg_dlogd_norm,nb_samples_welas3_mass_iceland=PSD_mean(
    welas3_mass_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)


# We plot the PSD calculating averages, median and percentiles taking into account each bin
def plot_PSD_together_upper_lower_per_bin(psd_fidas1_4sept_avg_dlogd,psd_fidas2_4sept_avg_dlogd,welas1_7_avg_dlogd,welas2_7_avg_dlogd,welas3_7_avg_dlogd,psd_fidas1_4sept_avg_dlogd_norm,psd_fidas2_4sept_avg_dlogd_norm,welas1_7_avg_dlogd_norm,welas2_7_avg_dlogd_norm,welas3_7_avg_dlogd_norm,psd_fidas1_mass_4sept_avg_dlogd,psd_fidas2_mass_4sept_avg_dlogd,welas1_7_mass_avg_dlogd,welas2_7_mass_avg_dlogd,welas3_7_mass_avg_dlogd,psd_fidas1_mass_4sept_avg_dlogd_norm,psd_fidas2_mass_4sept_avg_dlogd_norm,welas1_7_mass_avg_dlogd_norm,welas2_7_mass_avg_dlogd_norm,welas3_7_mass_avg_dlogd_norm,diameters,diameters_welas,label1,label2,label3,label4,label5,path_folder, name):

    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,
                                                  gridspec_kw={'hspace': 0.07})

    # Subplot particles
    ax1.plot(diameters.diam_mean, psd_fidas1_4sept_avg_dlogd, '.-', markersize=4, label=label1,
             color='red')
    ax1.plot(diameters.diam_mean, psd_fidas2_4sept_avg_dlogd, '.-', markersize=4, label=label2,
             color='blue')
    ax1.plot(diameters_welas.diam_mean, welas1_7_avg_dlogd, '.-', markersize=4, label=label3,
             color='orange')
    if len(welas2_7_avg_dlogd)!=0:
        ax1.plot(diameters_welas.diam_mean, welas2_7_avg_dlogd, '.-', markersize=4, label=label4,
                 color='green')
        ax1.plot(diameters_welas.diam_mean, welas3_7_avg_dlogd, '.-', markersize=4, label=label5,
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
    ax2.plot(diameters.diam_mean, psd_fidas1_4sept_avg_dlogd_norm, '.-', markersize=4,
             label=label1, color='red')
    ax2.plot(diameters.diam_mean, psd_fidas2_4sept_avg_dlogd_norm, '.-', markersize=4,
             label=label2, color='blue')
    ax2.plot(diameters_welas.diam_mean, welas1_7_avg_dlogd_norm, '.-', markersize=4, label=label3,
             color='orange')
    if len(welas2_7_avg_dlogd)!=0:
        ax2.plot(diameters_welas.diam_mean, welas2_7_avg_dlogd_norm, '.-', markersize=4, label=label4,
                 color='green')
        ax2.plot(diameters_welas.diam_mean, welas3_7_avg_dlogd_norm, '.-', markersize=4, label=label5,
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
    ax3.plot(diameters.diam_mean, psd_fidas1_mass_4sept_avg_dlogd, '.-', markersize=4,
             label=label1, color='red')
    ax3.plot(diameters.diam_mean, psd_fidas2_mass_4sept_avg_dlogd, '.-', markersize=4,
             label=label2, color='blue')
    ax3.plot(diameters_welas.diam_mean, welas1_7_mass_avg_dlogd, '.-', markersize=4, label=label3,
             color='orange')
    if len(welas2_7_avg_dlogd)!=0:
        ax3.plot(diameters_welas.diam_mean, welas2_7_mass_avg_dlogd, '.-', markersize=4, label=label4,
                 color='green')
        ax3.plot(diameters_welas.diam_mean, welas3_7_mass_avg_dlogd, '.-', markersize=4, label=label5,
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
    ax4.plot(diameters.diam_mean, psd_fidas1_mass_4sept_avg_dlogd_norm, '.-', markersize=4,
             label=label1, color='red')
    ax4.plot(diameters.diam_mean, psd_fidas2_mass_4sept_avg_dlogd_norm, '.-', markersize=4,
             label=label2, color='blue')
    ax4.plot(diameters_welas.diam_mean, welas1_7_mass_avg_dlogd_norm, '.-', markersize=4, label=label3,
             color='orange')
    if len(welas2_7_avg_dlogd)!=0:
        ax4.plot(diameters_welas.diam_mean, welas2_7_mass_avg_dlogd_norm, '.-', markersize=4, label=label4,
              color='green')
        ax4.plot(diameters_welas.diam_mean, welas3_7_mass_avg_dlogd_norm, '.-', markersize=4, label=label5,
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
plot_PSD_together_upper_lower_per_bin(psd_fidas1_iceland_avg_dlogd,psd_fidas2_iceland_avg_dlogd,psd_welas1_iceland_avg_dlogd, psd_welas2_iceland_avg_dlogd,psd_welas3_iceland_avg_dlogd,psd_fidas1_iceland_avg_dlogd_norm,psd_fidas2_iceland_avg_dlogd_norm,psd_welas1_iceland_avg_dlogd_norm,psd_welas2_iceland_avg_dlogd_norm,psd_welas3_iceland_avg_dlogd_norm,psd_fidas1_mass_iceland_avg_dlogd,psd_fidas2_mass_iceland_avg_dlogd,psd_welas1_mass_iceland_avg_dlogd,psd_welas2_mass_iceland_avg_dlogd,psd_welas3_mass_iceland_avg_dlogd,psd_fidas1_mass_iceland_avg_dlogd_norm,psd_fidas2_mass_iceland_avg_dlogd_norm,psd_welas1_mass_iceland_avg_dlogd_norm,psd_welas2_mass_iceland_avg_dlogd_norm,psd_welas3_mass_iceland_avg_dlogd_norm,diameters_fidas_iceland,diameters_welas_iceland,'Fidas 1_upper','Fidas 2_lower','Welas 1','Welas 2','Welas 3',path_folder, 'PSD_iceland_comparison.png')

##Mean PSD of the whole campaign selecting the common size range
#diameters_welas common range: 0.36517 0.42170  0.48697 micrometer
                            #  8.65964 8.97687  9.30572 micrometer
#diameters_fidas common range: 0.39240 0.40679 0.42170 micrometer
                            #  8.65964 8.97687  9.30572 micrometer

psd_fidas1_iceland_avg_dlogd,psd_fidas1_iceland_avg_dlogd_norm,se_psd_fidas1_iceland_avg_dlogd,se_psd_fidas1_iceland_avg_dlogd_norm,nb_samples_fidas1_iceland=PSD_mean(
    psd_dataframe_upper_15avg_iceland, dlogd_fidas_iceland,'',44,only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=True)

psd_fidas2_iceland_avg_dlogd,psd_fidas2_iceland_avg_dlogd_norm,se_psd_fidas2_iceland_avg_dlogd,se_psd_fidas2_iceland_avg_dlogd_norm,nb_samples_fidas2_iceland=PSD_mean(
    psd_dataframe_lower_15avg_iceland, dlogd_fidas_iceland,'',44,only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=True)

psd_welas1_iceland_avg_dlogd,psd_welas1_iceland_avg_dlogd_norm,se_psd_welas1_iceland_avg_dlogd,se_psd_welas1_iceland_avg_dlogd_norm,nb_samples_welas1_iceland=PSD_mean(
    welas1_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),2,'',only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=False)

psd_welas2_iceland_avg_dlogd,psd_welas2_iceland_avg_dlogd_norm,se_psd_welas2_iceland_avg_dlogd,se_psd_welas2_iceland_avg_dlogd_norm,nb_samples_welas2_iceland=PSD_mean(
    welas2_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),2,'',only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=False)

psd_welas3_iceland_avg_dlogd,psd_welas3_iceland_avg_dlogd_norm,se_psd_welas3_iceland_avg_dlogd,se_psd_welas3_iceland_avg_dlogd_norm,nb_samples_welas3_iceland=PSD_mean(
    welas3_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),2,'',only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=False)


psd_fidas1_mass_iceland_avg_dlogd,psd_fidas1_mass_iceland_avg_dlogd_norm,se_psd_fidas1_mass_iceland_avg_dlogd,se_psd_fidas1_mass_iceland_avg_dlogd_norm,nb_samples_fidas1_mass_iceland=PSD_mean(
    psd_dataframe_upper_mass_15avg_iceland, dlogd_fidas_iceland,'',44,only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=True)

psd_fidas2_mass_iceland_avg_dlogd,psd_fidas2_mass_iceland_avg_dlogd_norm,se_psd_fidas2_mass_iceland_avg_dlogd,se_psd_fidas2_mass_iceland_avg_dlogd_norm,nb_samples_fidas2_mass_iceland=PSD_mean(
    psd_dataframe_lower_mass_15avg_iceland, dlogd_fidas_iceland,'',44,only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=True)

psd_welas1_mass_iceland_avg_dlogd,psd_welas1_mass_iceland_avg_dlogd_norm,se_psd_welas1_mass_iceland_avg_dlogd,se_psd_welas1_mass_iceland_avg_dlogd_norm,nb_samples_welas1_mass_iceland=PSD_mean(
    welas1_mass_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),2,'',only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=False)

psd_welas2_mass_iceland_avg_dlogd,psd_welas2_mass_iceland_avg_dlogd_norm,se_psd_welas2_mass_iceland_avg_dlogd,se_psd_welas2_mass_iceland_avg_dlogd_norm,nb_samples_welas2_mass_iceland=PSD_mean(
    welas2_mass_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),2,'',only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=False)

psd_welas3_mass_iceland_avg_dlogd,psd_welas3_mass_iceland_avg_dlogd_norm,se_psd_welas3_mass_iceland_avg_dlogd,se_psd_welas3_mass_iceland_avg_dlogd_norm,nb_samples_welas3_mass_iceland=PSD_mean(
    welas3_mass_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),2,'',only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=False)

plot_PSD_together_upper_lower_per_bin(psd_fidas1_iceland_avg_dlogd,psd_fidas2_iceland_avg_dlogd,psd_welas1_iceland_avg_dlogd,psd_welas2_iceland_avg_dlogd,psd_welas3_iceland_avg_dlogd,psd_fidas1_iceland_avg_dlogd_norm,psd_fidas2_iceland_avg_dlogd_norm,psd_welas1_iceland_avg_dlogd_norm,psd_welas2_iceland_avg_dlogd_norm,psd_welas3_iceland_avg_dlogd_norm,psd_fidas1_mass_iceland_avg_dlogd,psd_fidas2_mass_iceland_avg_dlogd,psd_welas1_mass_iceland_avg_dlogd,psd_welas2_mass_iceland_avg_dlogd,psd_welas3_mass_iceland_avg_dlogd,psd_fidas1_mass_iceland_avg_dlogd_norm,psd_fidas2_mass_iceland_avg_dlogd_norm,psd_welas1_mass_iceland_avg_dlogd_norm,psd_welas2_mass_iceland_avg_dlogd_norm,psd_welas3_mass_iceland_avg_dlogd_norm,diameters_fidas_iceland,diameters_welas_iceland,'Fidas 1_upper','Fidas 2_lower','Welas 1','Welas 2','Welas 3',path_folder, 'PSD_iceland_comparison_same_size_range.png')


######Morocco data
corrected_val = False
limit_int = True

if corrected_val == True:
    path_lower = [
        '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190903_111500_corrected.nc',
        '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190907_111500_corrected.nc']
else:
    path_lower = [
        '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190903_111500.nc',
        '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_lower_15avg_20190907_111500.nc']

path_upper = [
    '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190903_111500.nc',
    '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_upper_15avg_20190907_111500.nc']
psd_dataframe_upper_15avg_morocco = pd.DataFrame()
psd_dataframe_lower_15avg_morocco = pd.DataFrame()

# We open and combine both files (from 3rd to 7th Sept and from 7th Sept to 1st Oct)
for i in range(len(path_lower)):
    ### We open all the netcdf files of the campaign and save each one in one element of a list (array of arrays)
    psd_dataframe_upper_aux, diameters_fidas_morocco = open_psd_level2_netcdf(path_upper[i])
    psd_dataframe_lower_aux, diameters_fidas_morocco = open_psd_level2_netcdf(path_lower[i])
    psd_dataframe_upper_15avg_morocco = psd_dataframe_upper_15avg_morocco.append(psd_dataframe_upper_aux)
    psd_dataframe_lower_15avg_morocco = psd_dataframe_lower_15avg_morocco.append(psd_dataframe_lower_aux)

del psd_dataframe_upper_aux, psd_dataframe_lower_aux
# We fill the gaps between files with nans
psd_dataframe_upper_15avg_morocco = psd_dataframe_upper_15avg_morocco.reindex(
    pd.date_range(start=psd_dataframe_upper_15avg_morocco.index[0], end=psd_dataframe_upper_15avg_morocco.index[-1], freq='15min'))
psd_dataframe_lower_15avg_morocco = psd_dataframe_lower_15avg_morocco.reindex(
    pd.date_range(start=psd_dataframe_lower_15avg_morocco.index[0], end=psd_dataframe_lower_15avg_morocco.index[-1], freq='15min'))


psd_welas_avg15_morocco, diameters_welas_morocco=open_psd_level2_netcdf('/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/welas/psd_welas_15avg_20190903_110000.nc')


# We replace -9999 values by nans
psd_dataframe_upper_15avg_morocco = psd_dataframe_upper_15avg_morocco.replace(-9999, np.nan)
psd_dataframe_lower_15avg_morocco = psd_dataframe_lower_15avg_morocco.replace(-9999, np.nan)
psd_welas_avg15_morocco = psd_welas_avg15_morocco.replace(-9999, np.nan)



##For some applications we want to limit the interval to 0.20 to 17.78microns
if limit_int == True:
    psd_dataframe_upper_15avg_morocco = psd_dataframe_upper_15avg_morocco.iloc[:, 10:73]
    psd_dataframe_upper_15avg_morocco = psd_dataframe_upper_15avg_morocco.T.reset_index(drop=True).T
    psd_dataframe_lower_15avg_morocco = psd_dataframe_lower_15avg_morocco.iloc[:, 10:73]
    psd_dataframe_lower_15avg_morocco = psd_dataframe_lower_15avg_morocco.T.reset_index(drop=True).T
    diameters_fidas_morocco = diameters_fidas_morocco[10:73].reset_index(drop=True)
    psd_welas_avg15_morocco = psd_welas_avg15_morocco.iloc[:, 10:73]
    psd_welas_avg15_morocco = psd_welas_avg15_morocco.T.reset_index(drop=True).T
    diameters_welas_morocco = diameters_welas_morocco[10:73].reset_index(drop=True)

interval_of_study_start = '2019-09-03 11:15:00'
interval_of_study_end = '2019-09-29 23:45:00'

psd_dataframe_lower_15avg_morocco = psd_dataframe_lower_15avg_morocco.loc[interval_of_study_start:interval_of_study_end]
psd_dataframe_upper_15avg_morocco = psd_dataframe_upper_15avg_morocco.loc[interval_of_study_start:interval_of_study_end]
psd_welas_avg15_morocco = psd_welas_avg15_morocco.loc[interval_of_study_start:interval_of_study_end]

psd_dataframe_upper_15avg_morocco['Cn'] = psd_dataframe_upper_15avg_morocco.iloc[:, 0:(psd_dataframe_upper_15avg_morocco.shape[1])].sum(axis=1, min_count=1)
psd_dataframe_lower_15avg_morocco['Cn'] = psd_dataframe_lower_15avg_morocco.iloc[:, 0:(psd_dataframe_lower_15avg_morocco.shape[1])].sum(axis=1, min_count=1)
psd_welas_avg15_morocco['Cn'] = psd_welas_avg15_morocco.iloc[:, 0:(psd_welas_avg15_morocco.shape[1])].sum(axis=1, min_count=1)

#We select the common periods in which fidas and welas were working at the same time
psd_dataframe_upper_15avg_morocco.iloc[psd_dataframe_lower_15avg_morocco.Cn.isna().nonzero()[0], :] = np.nan
psd_dataframe_lower_15avg_morocco.iloc[psd_dataframe_upper_15avg_morocco.Cn.isna().nonzero()[0], :] = np.nan

psd_welas_avg15_morocco.iloc[psd_dataframe_upper_15avg_morocco.Cn.isna().nonzero()[0], :] = np.nan

psd_dataframe_upper_15avg_morocco.iloc[psd_welas_avg15_morocco.Cn.isna().nonzero()[0], :] = np.nan
psd_dataframe_lower_15avg_morocco.iloc[psd_welas_avg15_morocco.Cn.isna().nonzero()[0], :] = np.nan

# We transform psd from number to mass in micrograms/m³
psd_dataframe_upper_mass_15avg_morocco = PSD_in_mass(psd_dataframe_upper_15avg_morocco, diameters_fidas_morocco, 'log_mean')
psd_dataframe_upper_15avg_morocco = psd_dataframe_upper_15avg_morocco * pow(10, 6)  # we transform Particles/cm³ to Particles/m³

psd_dataframe_lower_mass_15avg_morocco = PSD_in_mass(psd_dataframe_lower_15avg_morocco, diameters_fidas_morocco, 'log_mean')
psd_dataframe_lower_15avg_morocco = psd_dataframe_lower_15avg_morocco * pow(10, 6)  # we transform Particles/cm³ to Particles/m³

psd_welas_mass_avg15_morocco = PSD_in_mass(psd_welas_avg15_morocco, diameters_welas_morocco, 'log_mean')
psd_welas_avg15_morocco = psd_welas_avg15_morocco* pow(10, 6)  # we transform Particles/cm³ to Particles/m³


dlogd_fidas_morocco = [(math.log10(diameters_fidas_morocco.diam_max.iloc[idx] * pow(10, -6)) - math.log10(diameters_fidas_morocco.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters_fidas_morocco))]

dlogd_welas_morocco = [(math.log10(diameters_welas_morocco.diam_max.iloc[idx] * pow(10, -6)) - math.log10(diameters_welas_morocco.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters_welas_morocco))]



##Mean PSD of the whole campaign
psd_fidas1_morocco_avg_dlogd,psd_fidas1_morocco_avg_dlogd_norm,se_psd_fidas1_morocco_avg_dlogd,se_psd_fidas1_morocco_avg_dlogd_norm,nb_samples_fidas1_iceland=PSD_mean(
    psd_dataframe_upper_15avg_morocco, dlogd_fidas_morocco,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_fidas2_morocco_avg_dlogd,psd_fidas2_morocco_avg_dlogd_norm,se_psd_fidas2_morocco_avg_dlogd,se_psd_fidas2_morocco_avg_dlogd_norm,nb_samples_fidas2_morocco=PSD_mean(
    psd_dataframe_lower_15avg_morocco, dlogd_fidas_morocco,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_welas_morocco_avg_dlogd,psd_welas_morocco_avg_dlogd_norm,se_psd_welas_morocco_avg_dlogd,se_psd_welas_morocco_avg_dlogd_norm,nb_samples_welas_morocco=PSD_mean(
    psd_welas_avg15_morocco, dlogd_welas_morocco,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_fidas1_mass_morocco_avg_dlogd,psd_fidas1_mass_morocco_avg_dlogd_norm,se_psd_fidas1_mass_morocco_avg_dlogd,se_psd_fidas1_mass_morocco_avg_dlogd_norm,nb_samples_fidas1_mass_morocco=PSD_mean(
    psd_dataframe_upper_mass_15avg_morocco, dlogd_fidas_morocco,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_fidas2_mass_morocco_avg_dlogd,psd_fidas2_mass_morocco_avg_dlogd_norm,se_psd_fidas2_mass_morocco_avg_dlogd,se_psd_fidas2_mass_morocco_avg_dlogd_norm,nb_samples_fidas2_mass_morocco=PSD_mean(
    psd_dataframe_lower_mass_15avg_morocco, dlogd_fidas_morocco,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_welas_mass_morocco_avg_dlogd,psd_welas_mass_morocco_avg_dlogd_norm,se_psd_welas_mass_morocco_avg_dlogd,se_psd_welas_mass_morocco_avg_dlogd_norm,nb_samples_welas_mass_morocco=PSD_mean(
    psd_welas_mass_avg15_morocco, dlogd_welas_morocco,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

plot_PSD_together_upper_lower_per_bin(psd_fidas1_morocco_avg_dlogd,psd_fidas2_morocco_avg_dlogd,psd_welas_morocco_avg_dlogd,'','',psd_fidas1_morocco_avg_dlogd_norm,psd_fidas2_morocco_avg_dlogd_norm,psd_welas_morocco_avg_dlogd_norm,'','',psd_fidas1_mass_morocco_avg_dlogd,psd_fidas2_mass_morocco_avg_dlogd,psd_welas_mass_morocco_avg_dlogd,'','',psd_fidas1_mass_morocco_avg_dlogd_norm,psd_fidas2_mass_morocco_avg_dlogd_norm,psd_welas_mass_morocco_avg_dlogd_norm,'','',diameters_fidas_morocco,diameters_welas_morocco,'Fidas 1_upper','Fidas 2_lower','Welas','','',path_folder, 'PSD_morocco_comparison.png')

##Mean PSD of the whole campaign selecting the common size range
#diameters_welas morocco common range: 0.20535 0.21301  0.22067 micrometer
                            #  15.3992   15.9737   16.548 micrometer  [60]
#diameters_fidas morocco common range: 0.20535 0.21301  0.22067 micrometer
                            #  15.3992   15.9737   16.548 micrometer [60]
##Mean PSD of the whole campaign
psd_fidas1_morocco_avg_dlogd,psd_fidas1_morocco_avg_dlogd_norm,se_psd_fidas1_morocco_avg_dlogd,se_psd_fidas1_morocco_avg_dlogd_norm,nb_samples_fidas1_iceland=PSD_mean(
    psd_dataframe_upper_15avg_morocco, dlogd_fidas_morocco,'',61,only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=True)

psd_fidas2_morocco_avg_dlogd,psd_fidas2_morocco_avg_dlogd_norm,se_psd_fidas2_morocco_avg_dlogd,se_psd_fidas2_morocco_avg_dlogd_norm,nb_samples_fidas2_morocco=PSD_mean(
    psd_dataframe_lower_15avg_morocco, dlogd_fidas_morocco,'',61,only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=True)

psd_welas_morocco_avg_dlogd,psd_welas_morocco_avg_dlogd_norm,se_psd_welas_morocco_avg_dlogd,se_psd_welas_morocco_avg_dlogd_norm,nb_samples_welas_morocco=PSD_mean(
    psd_welas_avg15_morocco, dlogd_welas_morocco,'',61,only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=True)

psd_fidas1_mass_morocco_avg_dlogd,psd_fidas1_mass_morocco_avg_dlogd_norm,se_psd_fidas1_mass_morocco_avg_dlogd,se_psd_fidas1_mass_morocco_avg_dlogd_norm,nb_samples_fidas1_mass_morocco=PSD_mean(
    psd_dataframe_upper_mass_15avg_morocco, dlogd_fidas_morocco,'',61,only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=True)

psd_fidas2_mass_morocco_avg_dlogd,psd_fidas2_mass_morocco_avg_dlogd_norm,se_psd_fidas2_mass_morocco_avg_dlogd,se_psd_fidas2_mass_morocco_avg_dlogd_norm,nb_samples_fidas2_mass_morocco=PSD_mean(
    psd_dataframe_lower_mass_15avg_morocco, dlogd_fidas_morocco,'',61,only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=True)

psd_welas_mass_morocco_avg_dlogd,psd_welas_mass_morocco_avg_dlogd_norm,se_psd_welas_mass_morocco_avg_dlogd,se_psd_welas_mass_morocco_avg_dlogd_norm,nb_samples_welas_mass_morocco=PSD_mean(
    psd_welas_mass_avg15_morocco, dlogd_welas_morocco,'',61,only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=True)

plot_PSD_together_upper_lower_per_bin(psd_fidas1_morocco_avg_dlogd,psd_fidas2_morocco_avg_dlogd,psd_welas_morocco_avg_dlogd,'','',psd_fidas1_morocco_avg_dlogd_norm,psd_fidas2_morocco_avg_dlogd_norm,psd_welas_morocco_avg_dlogd_norm,'','',psd_fidas1_mass_morocco_avg_dlogd,psd_fidas2_mass_morocco_avg_dlogd,psd_welas_mass_morocco_avg_dlogd,'','',psd_fidas1_mass_morocco_avg_dlogd_norm,psd_fidas2_mass_morocco_avg_dlogd_norm,psd_welas_mass_morocco_avg_dlogd_norm,'','',diameters_fidas_morocco,diameters_welas_morocco,'Fidas 1_upper','Fidas 2_lower','Welas','','',path_folder, 'PSD_morocco_comparison_same_size_range.png')

##Mean PSD of the whole campaign selecting the common size range
#diameters_welas morocco common range: 0.45316  0.4700  0.486 micrometer [11]
                            #  15.3992   15.9737   16.548 micrometer  [60]
#diameters_fidas morocco common range: 0.45316  0.4700  0.486 micrometer [11]
                            #  15.3992   15.9737   16.548 micrometer [60]
##Mean PSD of the whole campaign
psd_fidas1_morocco_avg_dlogd,psd_fidas1_morocco_avg_dlogd_norm,se_psd_fidas1_morocco_avg_dlogd,se_psd_fidas1_morocco_avg_dlogd_norm,nb_samples_fidas1_iceland=PSD_mean(
    psd_dataframe_upper_15avg_morocco, dlogd_fidas_morocco,11,61,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)

psd_fidas2_morocco_avg_dlogd,psd_fidas2_morocco_avg_dlogd_norm,se_psd_fidas2_morocco_avg_dlogd,se_psd_fidas2_morocco_avg_dlogd_norm,nb_samples_fidas2_morocco=PSD_mean(
    psd_dataframe_lower_15avg_morocco, dlogd_fidas_morocco,11,61,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)

psd_welas_morocco_avg_dlogd,psd_welas_morocco_avg_dlogd_norm,se_psd_welas_morocco_avg_dlogd,se_psd_welas_morocco_avg_dlogd_norm,nb_samples_welas_morocco=PSD_mean(
    psd_welas_avg15_morocco, dlogd_welas_morocco,11,61,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)

psd_fidas1_mass_morocco_avg_dlogd,psd_fidas1_mass_morocco_avg_dlogd_norm,se_psd_fidas1_mass_morocco_avg_dlogd,se_psd_fidas1_mass_morocco_avg_dlogd_norm,nb_samples_fidas1_mass_morocco=PSD_mean(
    psd_dataframe_upper_mass_15avg_morocco, dlogd_fidas_morocco,11,61,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)

psd_fidas2_mass_morocco_avg_dlogd,psd_fidas2_mass_morocco_avg_dlogd_norm,se_psd_fidas2_mass_morocco_avg_dlogd,se_psd_fidas2_mass_morocco_avg_dlogd_norm,nb_samples_fidas2_mass_morocco=PSD_mean(
    psd_dataframe_lower_mass_15avg_morocco, dlogd_fidas_morocco,11,61,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)

psd_welas_mass_morocco_avg_dlogd,psd_welas_mass_morocco_avg_dlogd_norm,se_psd_welas_mass_morocco_avg_dlogd,se_psd_welas_mass_morocco_avg_dlogd_norm,nb_samples_welas_mass_morocco=PSD_mean(
    psd_welas_mass_avg15_morocco, dlogd_welas_morocco,11,61,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)

plot_PSD_together_upper_lower_per_bin(psd_fidas1_morocco_avg_dlogd,psd_fidas2_morocco_avg_dlogd,psd_welas_morocco_avg_dlogd,'','',psd_fidas1_morocco_avg_dlogd_norm,psd_fidas2_morocco_avg_dlogd_norm,psd_welas_morocco_avg_dlogd_norm,'','',psd_fidas1_mass_morocco_avg_dlogd,psd_fidas2_mass_morocco_avg_dlogd,psd_welas_mass_morocco_avg_dlogd,'','',psd_fidas1_mass_morocco_avg_dlogd_norm,psd_fidas2_mass_morocco_avg_dlogd_norm,psd_welas_mass_morocco_avg_dlogd_norm,'','',diameters_fidas_morocco,diameters_welas_morocco,'Fidas 1_upper','Fidas 2_lower','Welas','','',path_folder, 'PSD_morocco_comparison_same_size_range_cutted.png')


######COMPARISON MOROCCO VS ICELAND###############
#diameters_welas morocco common range: 0.39  0.407  0.421  [9]
                            #  8.65   8.97  9.30 micrometer  [52]
                            #  8.05  8.35  8.65 micrometer [51]
#diameters_fidas morocco common range: 0.39  0.407  0.421  [9]
                            #  8.65   8.97  9.30 micrometer  [52]
                            #  8.05  8.35  8.65 micrometer [51]
##Mean PSD of the whole campaign Morocco
psd_fidas1_morocco_avg_dlogd,psd_fidas1_morocco_avg_dlogd_norm,se_psd_fidas1_morocco_avg_dlogd,se_psd_fidas1_morocco_avg_dlogd_norm,nb_samples_fidas1_iceland=PSD_mean(
    psd_dataframe_upper_15avg_morocco, dlogd_fidas_morocco,9,52,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)

psd_fidas2_morocco_avg_dlogd,psd_fidas2_morocco_avg_dlogd_norm,se_psd_fidas2_morocco_avg_dlogd,se_psd_fidas2_morocco_avg_dlogd_norm,nb_samples_fidas2_morocco=PSD_mean(
    psd_dataframe_lower_15avg_morocco, dlogd_fidas_morocco,9,52,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)

psd_welas_morocco_avg_dlogd,psd_welas_morocco_avg_dlogd_norm,se_psd_welas_morocco_avg_dlogd,se_psd_welas_morocco_avg_dlogd_norm,nb_samples_welas_morocco=PSD_mean(
    psd_welas_avg15_morocco, dlogd_welas_morocco,9,52,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)

psd_fidas1_mass_morocco_avg_dlogd,psd_fidas1_mass_morocco_avg_dlogd_norm,se_psd_fidas1_mass_morocco_avg_dlogd,se_psd_fidas1_mass_morocco_avg_dlogd_norm,nb_samples_fidas1_mass_morocco=PSD_mean(
    psd_dataframe_upper_mass_15avg_morocco, dlogd_fidas_morocco,9,52,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)

psd_fidas2_mass_morocco_avg_dlogd,psd_fidas2_mass_morocco_avg_dlogd_norm,se_psd_fidas2_mass_morocco_avg_dlogd,se_psd_fidas2_mass_morocco_avg_dlogd_norm,nb_samples_fidas2_mass_morocco=PSD_mean(
    psd_dataframe_lower_mass_15avg_morocco, dlogd_fidas_morocco,9,52,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)

psd_welas_mass_morocco_avg_dlogd,psd_welas_mass_morocco_avg_dlogd_norm,se_psd_welas_mass_morocco_avg_dlogd,se_psd_welas_mass_morocco_avg_dlogd_norm,nb_samples_welas_mass_morocco=PSD_mean(
    psd_welas_mass_avg15_morocco, dlogd_welas_morocco,9,52,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)


##Mean PSD of the whole campaign selecting the common size range
#diameters_welas common range: 0.36517 0.42170  0.48697 micrometer [2]
                            #  8.65964 8.97687  9.30572 micrometer
                            #  6.49   7.49    8.65 micrometer [12]
#diameters_fidas common range: 0.39240 0.40679 0.42170 micrometer [0]
                            #  8.65964 8.97687  9.30572 micrometer [43]
                            #  8.05  8.35  8.65 micrometer [42]

psd_fidas1_iceland_avg_dlogd,psd_fidas1_iceland_avg_dlogd_norm,se_psd_fidas1_iceland_avg_dlogd,se_psd_fidas1_iceland_avg_dlogd_norm,nb_samples_fidas1_iceland=PSD_mean(
    psd_dataframe_upper_15avg_iceland, dlogd_fidas_iceland,'',43,only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=True)

psd_fidas2_iceland_avg_dlogd,psd_fidas2_iceland_avg_dlogd_norm,se_psd_fidas2_iceland_avg_dlogd,se_psd_fidas2_iceland_avg_dlogd_norm,nb_samples_fidas2_iceland=PSD_mean(
    psd_dataframe_lower_15avg_iceland, dlogd_fidas_iceland,'',43,only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=True)

psd_welas1_iceland_avg_dlogd,psd_welas1_iceland_avg_dlogd_norm,se_psd_welas1_iceland_avg_dlogd,se_psd_welas1_iceland_avg_dlogd_norm,nb_samples_welas1_iceland=PSD_mean(
    welas1_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),2,13,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)

psd_welas2_iceland_avg_dlogd,psd_welas2_iceland_avg_dlogd_norm,se_psd_welas2_iceland_avg_dlogd,se_psd_welas2_iceland_avg_dlogd_norm,nb_samples_welas2_iceland=PSD_mean(
    welas2_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),2,13,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)

psd_welas3_iceland_avg_dlogd,psd_welas3_iceland_avg_dlogd_norm,se_psd_welas3_iceland_avg_dlogd,se_psd_welas3_iceland_avg_dlogd_norm,nb_samples_welas3_iceland=PSD_mean(
    welas3_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),2,13,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)


psd_fidas1_mass_iceland_avg_dlogd,psd_fidas1_mass_iceland_avg_dlogd_norm,se_psd_fidas1_mass_iceland_avg_dlogd,se_psd_fidas1_mass_iceland_avg_dlogd_norm,nb_samples_fidas1_mass_iceland=PSD_mean(
    psd_dataframe_upper_mass_15avg_iceland, dlogd_fidas_iceland,'',43,only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=True)

psd_fidas2_mass_iceland_avg_dlogd,psd_fidas2_mass_iceland_avg_dlogd_norm,se_psd_fidas2_mass_iceland_avg_dlogd,se_psd_fidas2_mass_iceland_avg_dlogd_norm,nb_samples_fidas2_mass_iceland=PSD_mean(
    psd_dataframe_lower_mass_15avg_iceland, dlogd_fidas_iceland,'',43,only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=True)

psd_welas1_mass_iceland_avg_dlogd,psd_welas1_mass_iceland_avg_dlogd_norm,se_psd_welas1_mass_iceland_avg_dlogd,se_psd_welas1_mass_iceland_avg_dlogd_norm,nb_samples_welas1_mass_iceland=PSD_mean(
    welas1_mass_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),2,13,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)

psd_welas2_mass_iceland_avg_dlogd,psd_welas2_mass_iceland_avg_dlogd_norm,se_psd_welas2_mass_iceland_avg_dlogd,se_psd_welas2_mass_iceland_avg_dlogd_norm,nb_samples_welas2_mass_iceland=PSD_mean(
    welas2_mass_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),2,13,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)

psd_welas3_mass_iceland_avg_dlogd,psd_welas3_mass_iceland_avg_dlogd_norm,se_psd_welas3_mass_iceland_avg_dlogd,se_psd_welas3_mass_iceland_avg_dlogd_norm,nb_samples_welas3_mass_iceland=PSD_mean(
    welas3_mass_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),2,13,only_normalization=False,last_col=True, lower_limit_PSD=True,upper_limit_PSD=True)


# We plot the PSD calculating averages, median and percentiles taking into account each bin
def plot_PSD_comparison_iceland_morocco(psd_fidas1_iceland_avg_dlogd,psd_fidas2_iceland_avg_dlogd,psd_fidas1_morocco_avg_dlogd,psd_fidas2_morocco_avg_dlogd,psd_welas1_iceland_avg_dlogd,psd_welas2_iceland_avg_dlogd,psd_welas3_iceland_avg_dlogd,psd_welas_morocco_avg_dlogd,psd_fidas1_iceland_avg_dlogd_norm,psd_fidas2_iceland_avg_dlogd_norm,psd_fidas1_morocco_avg_dlogd_norm,psd_fidas2_morocco_avg_dlogd_norm,psd_welas1_iceland_avg_dlogd_norm,psd_welas2_iceland_avg_dlogd_norm,psd_welas3_iceland_avg_dlogd_norm,psd_welas_morocco_avg_dlogd_norm,psd_fidas1_mass_iceland_avg_dlogd,psd_fidas2_mass_iceland_avg_dlogd,psd_fidas1_mass_morocco_avg_dlogd,psd_fidas2_mass_morocco_avg_dlogd,psd_welas1_mass_iceland_avg_dlogd,psd_welas2_mass_iceland_avg_dlogd,psd_welas3_mass_iceland_avg_dlogd,psd_welas_mass_morocco_avg_dlogd,psd_fidas1_mass_iceland_avg_dlogd_norm,psd_fidas2_mass_iceland_avg_dlogd_norm,psd_fidas1_mass_morocco_avg_dlogd_norm,psd_fidas2_mass_morocco_avg_dlogd_norm,psd_welas1_mass_iceland_avg_dlogd_norm,psd_welas2_mass_iceland_avg_dlogd_norm,psd_welas3_mass_iceland_avg_dlogd_norm,psd_welas_mass_morocco_avg_dlogd_norm,diameters_fidas_iceland,diameters_welas_iceland,diameters_fidas_morocco,diameters_welas_morocco,label1,label1_2,label2,label2_2,label3,label3_2,label4,label5,path_folder, name):

    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=False,
                                                  gridspec_kw={'hspace': 0.07})

    # Subplot particles
    ax1.plot(diameters_fidas_iceland.diam_mean, psd_fidas1_iceland_avg_dlogd, '.-', markersize=4, label=label1,
             color='red')
    ax1.plot(diameters_fidas_morocco.diam_mean, psd_fidas1_morocco_avg_dlogd, '*', markersize=4, label=label1_2,
             color='darkred')
    ax1.plot(diameters_fidas_iceland.diam_mean, psd_fidas2_iceland_avg_dlogd, '.-', markersize=4, label=label2,
             color='blue')
    ax1.plot(diameters_fidas_morocco.diam_mean, psd_fidas2_morocco_avg_dlogd, '*', markersize=4, label=label2_2,
             color='darkblue')
    ax1.plot(diameters_welas_iceland.diam_mean, psd_welas1_iceland_avg_dlogd, '.-', markersize=4, label=label3,
             color='orange')
    ax1.plot(diameters_welas_morocco.diam_mean, psd_welas_morocco_avg_dlogd, '*', markersize=4, label=label3_2,
             color='darkorange')
    ax1.plot(diameters_welas_iceland.diam_mean, psd_welas2_iceland_avg_dlogd, '.-', markersize=4, label=label4,
             color='green')
    ax1.plot(diameters_welas_iceland.diam_mean, psd_welas3_iceland_avg_dlogd, '.-', markersize=4, label=label5,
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
    ax2.plot(diameters_fidas_iceland.diam_mean, psd_fidas1_iceland_avg_dlogd_norm, '.-', markersize=4, label=label1,
             color='red')
    ax2.plot(diameters_fidas_morocco.diam_mean, psd_fidas1_morocco_avg_dlogd_norm, '*', markersize=4, label=label1_2,
             color='darkred')
    ax2.plot(diameters_fidas_iceland.diam_mean, psd_fidas2_iceland_avg_dlogd_norm, '.-', markersize=4, label=label2,
             color='blue')
    ax2.plot(diameters_fidas_morocco.diam_mean, psd_fidas2_morocco_avg_dlogd_norm, '*', markersize=4, label=label2_2,
             color='darkblue')
    ax2.plot(diameters_welas_iceland.diam_mean, psd_welas1_iceland_avg_dlogd_norm, '.-', markersize=4, label=label3,
             color='orange')
    ax2.plot(diameters_welas_morocco.diam_mean, psd_welas_morocco_avg_dlogd_norm, '*', markersize=4, label=label3_2,
             color='darkorange')
    ax2.plot(diameters_welas_iceland.diam_mean, psd_welas2_iceland_avg_dlogd_norm, '.-', markersize=4, label=label4,
             color='green')
    ax2.plot(diameters_welas_iceland.diam_mean, psd_welas3_iceland_avg_dlogd_norm, '.-', markersize=4, label=label5,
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
    ax3.plot(diameters_fidas_iceland.diam_mean, psd_fidas1_mass_iceland_avg_dlogd, '.-', markersize=4, label=label1,
             color='red')
    ax3.plot(diameters_fidas_morocco.diam_mean, psd_fidas1_mass_morocco_avg_dlogd, '*', markersize=4, label=label1_2,
             color='darkred')
    ax3.plot(diameters_fidas_iceland.diam_mean, psd_fidas2_mass_iceland_avg_dlogd, '.-', markersize=4, label=label2,
             color='blue')
    ax3.plot(diameters_fidas_morocco.diam_mean, psd_fidas2_mass_morocco_avg_dlogd, '*', markersize=4, label=label2_2,
             color='darkblue')
    ax3.plot(diameters_welas_iceland.diam_mean, psd_welas1_mass_iceland_avg_dlogd, '.-', markersize=4, label=label3,
             color='orange')
    ax3.plot(diameters_welas_morocco.diam_mean, psd_welas_mass_morocco_avg_dlogd, '*', markersize=4, label=label3_2,
             color='darkorange')
    ax3.plot(diameters_welas_iceland.diam_mean, psd_welas2_mass_iceland_avg_dlogd, '.-', markersize=4, label=label4,
             color='green')
    ax3.plot(diameters_welas_iceland.diam_mean, psd_welas3_mass_iceland_avg_dlogd, '.-', markersize=4, label=label5,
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
    ax4.plot(diameters_fidas_iceland.diam_mean, psd_fidas1_mass_iceland_avg_dlogd_norm, '.-', markersize=4, label=label1,
             color='red')
    ax4.plot(diameters_fidas_morocco.diam_mean, psd_fidas1_mass_morocco_avg_dlogd_norm, '*', markersize=4, label=label1_2,
             color='darkred')
    ax4.plot(diameters_fidas_iceland.diam_mean, psd_fidas2_mass_iceland_avg_dlogd_norm, '.-', markersize=4, label=label2,
             color='blue')
    ax4.plot(diameters_fidas_morocco.diam_mean, psd_fidas2_mass_morocco_avg_dlogd_norm, '*', markersize=4, label=label2_2,
             color='darkblue')
    ax4.plot(diameters_welas_iceland.diam_mean, psd_welas1_mass_iceland_avg_dlogd_norm, '.-', markersize=4, label=label3,
             color='orange')
    ax4.plot(diameters_welas_morocco.diam_mean, psd_welas_mass_morocco_avg_dlogd_norm, '*', markersize=4, label=label3_2,
             color='darkorange')
    ax4.plot(diameters_welas_iceland.diam_mean, psd_welas2_mass_iceland_avg_dlogd_norm, '.-', markersize=4, label=label4,
             color='green')
    ax4.plot(diameters_welas_iceland.diam_mean, psd_welas3_mass_iceland_avg_dlogd_norm, '.-', markersize=4, label=label5,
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
plot_PSD_comparison_iceland_morocco(psd_fidas1_iceland_avg_dlogd,psd_fidas2_iceland_avg_dlogd,psd_fidas1_morocco_avg_dlogd,psd_fidas2_morocco_avg_dlogd,psd_welas1_iceland_avg_dlogd,psd_welas2_iceland_avg_dlogd,psd_welas3_iceland_avg_dlogd,psd_welas_morocco_avg_dlogd,psd_fidas1_iceland_avg_dlogd_norm,psd_fidas2_iceland_avg_dlogd_norm,psd_fidas1_morocco_avg_dlogd_norm,psd_fidas2_morocco_avg_dlogd_norm,psd_welas1_iceland_avg_dlogd_norm,psd_welas2_iceland_avg_dlogd_norm,psd_welas3_iceland_avg_dlogd_norm,psd_welas_morocco_avg_dlogd_norm,psd_fidas1_mass_iceland_avg_dlogd,psd_fidas2_mass_iceland_avg_dlogd,psd_fidas1_mass_morocco_avg_dlogd,psd_fidas2_mass_morocco_avg_dlogd,psd_welas1_mass_iceland_avg_dlogd,psd_welas2_mass_iceland_avg_dlogd,psd_welas3_mass_iceland_avg_dlogd,psd_welas_mass_morocco_avg_dlogd,psd_fidas1_mass_iceland_avg_dlogd_norm,psd_fidas2_mass_iceland_avg_dlogd_norm,psd_fidas1_mass_morocco_avg_dlogd_norm,psd_fidas2_mass_morocco_avg_dlogd_norm,psd_welas1_mass_iceland_avg_dlogd_norm,psd_welas2_mass_iceland_avg_dlogd_norm,psd_welas3_mass_iceland_avg_dlogd_norm,psd_welas_mass_morocco_avg_dlogd_norm,diameters_fidas_iceland,diameters_welas_iceland,diameters_fidas_morocco,diameters_welas_morocco,'Fidas_upper_iceland','Fidas_upper_morocco','Fidas_lower_iceland','Fidas_lower_morocco','Welas1_iceland','Welas_morocco','Welas2_iceland','Welas3_iceland',path_folder, 'PSD_iceland_vs_morocco_same_ranges.png')



##Intercomparison 5th Sept
#Fidas2:old inlet
#Fidas1:new inlet

welas1,height_welas1,welas2,height_welas2,welas3,height_welas3,dlogd_welas_iceland,diameters_welas_iceland=load_all_welas_data(specific_file='ICELAND_20210903_rawdata_sonic3D.nc')
#15min average
welas1_15avg_iceland=welas1.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00
welas2_15avg_iceland=welas2.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00
welas3_15avg_iceland=welas3.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00

del welas1,welas2,welas3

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
            #day_study_s=5
            end_day=5

        for i in range(day_study_s, (end_day + 1)):
            if i==25 or i==26:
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

status_and_op_values_FIDAS1,status_and_op_values_FIDAS2,meteo_values_fidas1_hdf5,meteo_values_fidas2_hdf5, psd_fidas1_hdf5,psd_fidas2_hdf5, PM_values_fidas1_hdf5, PM_values_fidas2_hdf5,diameters_fidas_iceland,diameters_fidas_iceland = load_all_fidas1_and_fidas2(mes_study_s=9,mes_study_e=9,day_study_s=5,end_day=5)


#there are 65 bins the rest contain not valid data
psd_fidas1_hdf5 = psd_fidas1_hdf5.iloc[:, 0:65]
psd_fidas1_hdf5['Cn']=psd_fidas1_hdf5.iloc[:, 0:65].sum(axis=1,min_count=1)
psd_fidas2_hdf5 = psd_fidas2_hdf5.iloc[:, 0:65]
psd_fidas2_hdf5['Cn']=psd_fidas2_hdf5.iloc[:, 0:65].sum(axis=1,min_count=1)

#We cut in bin 65 because is the last one covered by the fidas
diameters_fidas_iceland=diameters_fidas_iceland.iloc[0:65,:]

#15min average
psd_dataframe_upper_15avg_iceland=psd_fidas1_hdf5.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00
psd_dataframe_lower_15avg_iceland=psd_fidas2_hdf5.resample('15min', label='right').mean() #from 11:00:00 to 11:14:59 we assign 11:15:00

del psd_fidas1_hdf5,psd_fidas2_hdf5


#We change diam_mean because we want this to be sqrt(diam_min*diam_max)
diameters_fidas_iceland['diam_mean']=np.sqrt(diameters_fidas_iceland.diam_min*diameters_fidas_iceland.diam_max)
dlogd_fidas_iceland = [(math.log10(diameters_fidas_iceland.diam_max.iloc[idx] * pow(10, -6)) - math.log10(diameters_fidas_iceland.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters_fidas_iceland))]

#We select the common periods in which fidas and welas were working at the same time
welas1_15avg_iceland=welas1_15avg_iceland.loc[welas1_15avg_iceland.index[0]:psd_dataframe_lower_15avg_iceland.index[-1]]
welas2_15avg_iceland=welas2_15avg_iceland.loc[welas1_15avg_iceland.index[0]:welas1_15avg_iceland.index[-1]]
welas3_15avg_iceland=welas3_15avg_iceland.loc[welas1_15avg_iceland.index[0]:welas1_15avg_iceland.index[-1]]
psd_dataframe_lower_15avg_iceland=psd_dataframe_lower_15avg_iceland.loc[welas1_15avg_iceland.index[0]:welas1_15avg_iceland.index[-1]]
psd_dataframe_upper_15avg_iceland=psd_dataframe_upper_15avg_iceland.loc[welas1_15avg_iceland.index[0]:welas1_15avg_iceland.index[-1]]

psd_dataframe_upper_15avg_iceland.iloc[psd_dataframe_lower_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
psd_dataframe_lower_15avg_iceland.iloc[psd_dataframe_upper_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan

welas1_15avg_iceland.iloc[psd_dataframe_upper_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
welas2_15avg_iceland.iloc[psd_dataframe_upper_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
welas3_15avg_iceland.iloc[psd_dataframe_upper_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan

psd_dataframe_upper_15avg_iceland.iloc[welas1_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
psd_dataframe_lower_15avg_iceland.iloc[welas1_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
psd_dataframe_upper_15avg_iceland.iloc[welas2_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
psd_dataframe_lower_15avg_iceland.iloc[welas2_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
psd_dataframe_upper_15avg_iceland.iloc[welas3_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
psd_dataframe_lower_15avg_iceland.iloc[welas3_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan

welas1_15avg_iceland.iloc[welas2_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
welas1_15avg_iceland.iloc[welas3_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
welas2_15avg_iceland.iloc[welas1_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
welas2_15avg_iceland.iloc[welas3_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
welas3_15avg_iceland.iloc[welas2_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan
welas3_15avg_iceland.iloc[welas1_15avg_iceland.Cn.isna().nonzero()[0], :] = np.nan

#We convert concentrations to mass
#Original data in #/cm³. We transfor them to micrograms/m³
welas1_mass_15avg_iceland=PSD_in_mass(welas1_15avg_iceland, diameters_welas_iceland,'')
welas1_15avg_iceland=welas1_15avg_iceland* pow(10, 6)  # we transform Particles/cm³ to Particles/m³
welas2_mass_15avg_iceland=PSD_in_mass(welas2_15avg_iceland, diameters_welas_iceland,'')
welas2_15avg_iceland=welas2_15avg_iceland* pow(10, 6)  # we transform Particles/cm³ to Particles/m³
welas3_mass_15avg_iceland=PSD_in_mass(welas3_15avg_iceland, diameters_welas_iceland,'')
welas3_15avg_iceland=welas3_15avg_iceland* pow(10, 6)  # we transform Particles/cm³ to Particles/m³
psd_dataframe_upper_mass_15avg_iceland = PSD_in_mass(psd_dataframe_upper_15avg_iceland, diameters_fidas_iceland, 'log_mean')
psd_dataframe_upper_15avg_iceland = psd_dataframe_upper_15avg_iceland * pow(10, 6)  # we transform Particles/cm³ to Particles/m³
psd_dataframe_lower_mass_15avg_iceland = PSD_in_mass(psd_dataframe_lower_15avg_iceland, diameters_fidas_iceland, 'log_mean')
psd_dataframe_lower_15avg_iceland = psd_dataframe_lower_15avg_iceland * pow(10, 6)  # we transform Particles/cm³ to Particles/m³

#We create the same columns than in diameters_fidas
diameters_welas_iceland['diam_min']=diameters_welas_iceland[0]/np.sqrt(10**dlogd_welas_iceland[0])
diameters_welas_iceland['diam_max']=(diameters_welas_iceland[0])**2/diameters_welas_iceland['diam_min']
diameters_welas_iceland=diameters_welas_iceland.iloc[:,1:]

##Mean PSD of the whole campaign
psd_fidas1_iceland_avg_dlogd,psd_fidas1_iceland_avg_dlogd_norm,se_psd_fidas1_iceland_avg_dlogd,se_psd_fidas1_iceland_avg_dlogd_norm,nb_samples_fidas1_iceland=PSD_mean(
    psd_dataframe_upper_15avg_iceland, dlogd_fidas_iceland,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_fidas2_iceland_avg_dlogd,psd_fidas2_iceland_avg_dlogd_norm,se_psd_fidas2_iceland_avg_dlogd,se_psd_fidas2_iceland_avg_dlogd_norm,nb_samples_fidas2_iceland=PSD_mean(
    psd_dataframe_lower_15avg_iceland, dlogd_fidas_iceland,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_welas1_iceland_avg_dlogd,psd_welas1_iceland_avg_dlogd_norm,se_psd_welas1_iceland_avg_dlogd,se_psd_welas1_iceland_avg_dlogd_norm,nb_samples_welas1_iceland=PSD_mean(
    welas1_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_welas2_iceland_avg_dlogd,psd_welas2_iceland_avg_dlogd_norm,se_psd_welas2_iceland_avg_dlogd,se_psd_welas2_iceland_avg_dlogd_norm,nb_samples_welas2_iceland=PSD_mean(
    welas2_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_welas3_iceland_avg_dlogd,psd_welas3_iceland_avg_dlogd_norm,se_psd_welas3_iceland_avg_dlogd,se_psd_welas3_iceland_avg_dlogd_norm,nb_samples_welas3_iceland=PSD_mean(
    welas3_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)


psd_fidas1_mass_iceland_avg_dlogd,psd_fidas1_mass_iceland_avg_dlogd_norm,se_psd_fidas1_mass_iceland_avg_dlogd,se_psd_fidas1_mass_iceland_avg_dlogd_norm,nb_samples_fidas1_mass_iceland=PSD_mean(
    psd_dataframe_upper_mass_15avg_iceland, dlogd_fidas_iceland,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_fidas2_mass_iceland_avg_dlogd,psd_fidas2_mass_iceland_avg_dlogd_norm,se_psd_fidas2_mass_iceland_avg_dlogd,se_psd_fidas2_mass_iceland_avg_dlogd_norm,nb_samples_fidas2_mass_iceland=PSD_mean(
    psd_dataframe_lower_mass_15avg_iceland, dlogd_fidas_iceland,'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_welas1_mass_iceland_avg_dlogd,psd_welas1_mass_iceland_avg_dlogd_norm,se_psd_welas1_mass_iceland_avg_dlogd,se_psd_welas1_mass_iceland_avg_dlogd_norm,nb_samples_welas1_mass_iceland=PSD_mean(
    welas1_mass_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_welas2_mass_iceland_avg_dlogd,psd_welas2_mass_iceland_avg_dlogd_norm,se_psd_welas2_mass_iceland_avg_dlogd,se_psd_welas2_mass_iceland_avg_dlogd_norm,nb_samples_welas2_mass_iceland=PSD_mean(
    welas2_mass_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

psd_welas3_mass_iceland_avg_dlogd,psd_welas3_mass_iceland_avg_dlogd_norm,se_psd_welas3_mass_iceland_avg_dlogd,se_psd_welas3_mass_iceland_avg_dlogd_norm,nb_samples_welas3_mass_iceland=PSD_mean(
    welas3_mass_15avg_iceland, dlogd_welas_iceland[0].values.tolist(),'','',only_normalization=False,last_col=True, lower_limit_PSD=False,upper_limit_PSD=False)

plot_PSD_together_upper_lower_per_bin(psd_fidas1_iceland_avg_dlogd,psd_fidas2_iceland_avg_dlogd,psd_welas1_iceland_avg_dlogd, psd_welas2_iceland_avg_dlogd,psd_welas3_iceland_avg_dlogd,psd_fidas1_iceland_avg_dlogd_norm,psd_fidas2_iceland_avg_dlogd_norm,psd_welas1_iceland_avg_dlogd_norm,psd_welas2_iceland_avg_dlogd_norm,psd_welas3_iceland_avg_dlogd_norm,psd_fidas1_mass_iceland_avg_dlogd,psd_fidas2_mass_iceland_avg_dlogd,psd_welas1_mass_iceland_avg_dlogd,psd_welas2_mass_iceland_avg_dlogd,psd_welas3_mass_iceland_avg_dlogd,psd_fidas1_mass_iceland_avg_dlogd_norm,psd_fidas2_mass_iceland_avg_dlogd_norm,psd_welas1_mass_iceland_avg_dlogd_norm,psd_welas2_mass_iceland_avg_dlogd_norm,psd_welas3_mass_iceland_avg_dlogd_norm,diameters_fidas_iceland,diameters_welas_iceland,'Fidas 1_upper','Fidas 2_lower','Welas 1','Welas 2','Welas 3',path_folder, 'PSD_iceland_comparison_5thsept.png')



###Open friction velocity files from Iceland (Sylvain)

def load_all_welas_data(specific_file):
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
        time_metadata = f.variables['time']
        time_start = datetime.strptime(time_metadata.getncattr('units')[8:34],'%d/%m/%Y %H:%M:%S')
        #Accessing data from time
        time_var = ma.getdata(f.variables['time'][:])
        date_time=[time_start + timedelta(seconds=int(time_var[i])) for i in range(len(time_var))]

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

        u_sonic_1_0m= pd.DataFrame()
        for idx, ncvar_name in enumerate(list(f.variables)[1:3]):
                ncvar_val = f.variables[ncvar_name][:]
                # Removing the mask
                ncvar_val = ma.getdata(ncvar_val)
                u_sonic_1_0m[ncvar_name]=ncvar_val
        u_sonic_1_0m= u_sonic_1_0m.replace(-999, np.nan)  # This is to replace all the -9999 by nans
        u_sonic_1_0m.index = date_time # setting 'date' as index
        height_1_0m=float((u_sonic_1_0m.columns[0][8:11]).replace('_','.'))

        u_sonic_2_0m= pd.DataFrame()
        for idx, ncvar_name in enumerate(list(f.variables)[3:5]):
                ncvar_val = f.variables[ncvar_name][:]
                # Removing the mask
                ncvar_val = ma.getdata(ncvar_val)
                u_sonic_2_0m[ncvar_name]=ncvar_val
        u_sonic_2_0m= u_sonic_2_0m.replace(-999, np.nan)  # This is to replace all the -9999 by nans
        u_sonic_2_0m.index = date_time # setting 'date' as index
        height_2_0m=float((u_sonic_2_0m.columns[0][8:11]).replace('_','.'))

        u_sonic_3_0m= pd.DataFrame()
        for idx, ncvar_name in enumerate(list(f.variables)[5:7]):
                ncvar_val = f.variables[ncvar_name][:]
                # Removing the mask
                ncvar_val = ma.getdata(ncvar_val)
                u_sonic_3_0m[ncvar_name]=ncvar_val
        u_sonic_3_0m= u_sonic_3_0m.replace(-999, np.nan)  # This is to replace all the -9999 by nans
        u_sonic_3_0m.index = date_time # setting 'date' as index
        height_3_0m=float((u_sonic_3_0m.columns[0][8:11]).replace('_','.'))

        u_sonic_4_0m= pd.DataFrame()
        for idx, ncvar_name in enumerate(list(f.variables)[7:9]):
                ncvar_val = f.variables[ncvar_name][:]
                # Removing the mask
                ncvar_val = ma.getdata(ncvar_val)
                u_sonic_4_0m[ncvar_name]=ncvar_val
        u_sonic_4_0m= u_sonic_4_0m.replace(-999, np.nan)  # This is to replace all the -9999 by nans
        u_sonic_4_0m.index = date_time # setting 'date' as index
        height_4_0m=float((u_sonic_4_0m.columns[0][8:11]).replace('_','.'))

        ustar0_EC= pd.DataFrame()
        for idx, ncvar_name in enumerate(list(f.variables)[9:10]):
                ncvar_val = f.variables[ncvar_name][:]
                # Removing the mask
                ncvar_val = ma.getdata(ncvar_val)
                ustar0_EC[ncvar_name]=ncvar_val
        ustar0_EC= ustar0_EC.replace(-999, np.nan)  # This is to replace all the -9999 by nans
        ustar0_EC.index = date_time # setting 'date' as index

        #Close the netcdf file
        f.close()

        return u_sonic_1_0m,height_1_0m,u_sonic_2_0m,height_2_0m,u_sonic_3_0m,height_3_0m,u_sonic_4_0m,height_4_0m,ustar0_EC

    #sonics3d_complete = pd.DataFrame()  # To create an empty data frame
    u_sonic_1_0m_complete =pd.DataFrame()
    u_sonic_2_0m_complete=pd.DataFrame()
    u_sonic_3_0m_complete=pd.DataFrame()
    u_sonic_4_0m_complete=pd.DataFrame()
    ustar0_EC_complete=pd.DataFrame()

    #height_sonics3d_complete=[]
    height_1_0m_complete=[]
    height_2_0m_complete = []
    height_3_0m_complete = []
    height_4_0m_complete = []

    path_dia = '/home/Earth/cgonzal6/Documents/Cristina/iceland/datos_sylvain_islandia/netcdf_friction_vel/'
    print(path_dia)
    if len(specific_file)!=0:
        name_file=specific_file
        u_sonic_1_0m,height_1_0m,u_sonic_2_0m,height_2_0m,u_sonic_3_0m,height_3_0m,u_sonic_4_0m,height_4_0m,ustar0_EC = open_sylvain_netcdf(
            path_dia + name_file)
        u_sonic_1_0m_complete = u_sonic_1_0m_complete.append(u_sonic_1_0m)
        u_sonic_2_0m_complete = u_sonic_2_0m_complete.append(u_sonic_2_0m)
        u_sonic_3_0m_complete = u_sonic_3_0m_complete.append(u_sonic_3_0m)
        u_sonic_4_0m_complete = u_sonic_4_0m_complete.append(u_sonic_4_0m)
    else:
        all_files=os.listdir(path_dia)
        all_files.sort()
        for name_file in all_files:
            if name_file.endswith(".nc"):
                u_sonic_1_0m,height_1_0m,u_sonic_2_0m,height_2_0m,u_sonic_3_0m,height_3_0m,u_sonic_4_0m,height_4_0m,ustar0_EC=open_sylvain_netcdf(path_dia+name_file)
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

welas1,height_welas1,welas2,height_welas2,welas3,height_welas3,dlogd_welas_iceland,diameters_welas_iceland=load_all_welas_data(specific_file='')
