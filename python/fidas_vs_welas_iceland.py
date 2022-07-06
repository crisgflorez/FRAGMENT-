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
    welas2_7['Cn']= welas2_7.iloc[:, 0:(welas2_7.shape[1])].sum(axis=1,min_count=1)

    welas3_7= pd.DataFrame()
    for idx, ncvar_name in enumerate(list(f.variables)[34:48]):
            ncvar_val = f.variables[ncvar_name][:]
            # Removing the mask
            ncvar_val = ma.getdata(ncvar_val)
            welas3_7[ncvar_name]=ncvar_val
    welas3_7 = welas2_7.replace(-999, np.nan)
    welas3_7.index = date_time_1hz # setting 'date' as index
    welas3_7['Cn']= welas3_7.iloc[:, 0:(welas3_7.shape[1])].sum(axis=1,min_count=1)
    welas1_7= pd.DataFrame()
    for idx, ncvar_name in enumerate(list(f.variables)[48:62]):
            ncvar_val = f.variables[ncvar_name][:]
            # Removing the mask
            ncvar_val = ma.getdata(ncvar_val)
            welas1_7[ncvar_name]=ncvar_val
    welas1_7 = welas2_7.replace(-999, np.nan)
    welas1_7.index = date_time_1hz # setting 'date' as index
    welas1_7['Cn']= welas1_7.iloc[:, 0:(welas1_7.shape[1])].sum(axis=1,min_count=1)
    diameters = pd.DataFrame(f.variables['diameter'][:])
    dlogd=pd.DataFrame(f.variables['Log10(delta_diameter)'][:])
    #Close the netcdf file
    f.close()

    return sonics3d,welas1_7,welas2_7,welas3_7,dlogd,diameters

sonics3d,welas1_7,welas2_7,welas3_7,dlogd,diameters=open_sylvain_netcdf(path)

#Original data in #/cm³. We transfor them to micrograms/m³
welas1_7_mass=PSD_in_mass(welas1_7, diameters,'')
welas2_7_mass=PSD_in_mass(welas2_7, diameters,'')
welas3_7_mass=PSD_in_mass(welas3_7, diameters,'')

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


#We calculate 15_min average
#welas1_7_mass = welas1_7_mass.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
#welas2_7_mass = welas2_7_mass.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00
#welas3_7_mass = welas3_7_mass.resample('15min', label='right').mean()  # from 11:00:00 to 11:14:59 we assign 11:15:00

#welas1_7_mass = welas1_7_mass.rolling(window=900).mean()
#welas2_7_mass = welas1_7_mass.rolling(window=900).mean()
#welas3_7_mass = welas1_7_mass.rolling(window=900).mean()

plt.figure()
plt.plot(welas1_7_mass['Cn_mass_0.2_1'],label='PM(0.2-1) microm Welas at 1.7m ')
plt.plot(welas2_7_mass['Cn_mass_0.2_1'],label='PM(0.2-1) microm Welas at 2.7m ')
plt.plot(welas3_7_mass['Cn_mass_0.2_1'],label='PM(0.2-1) microm Welas at 3.7m ')

plt.plot(welas1_7_mass['Cn_mass_0.2_2.3'],label='PM(0.2-2.3) microm Welas at 1.7m ')
plt.plot(welas2_7_mass['Cn_mass_0.2_2.3'],label='PM(0.2-2.3) microm Welas at 2.7m ')
plt.plot(welas3_7_mass['Cn_mass_0.2_2.3'],label='PM(0.2-2.3) microm Welas at 3.7m ')

plt.plot(welas1_7_mass['Cn_mass_0.2_8.9'],label='PM(0.2-8.9) microm Welas at 1.7m ')
plt.plot(welas2_7_mass['Cn_mass_0.2_8.9'],label='PM(0.2-8.9) microm Welas at 2.7m ')
plt.plot(welas3_7_mass['Cn_mass_0.2_8.9'],label='PM(0.2-8.9) microm Welas at 3.7m ')

plt.legend()
plt.grid()
plt.ylabel('PM (micro-g/m3)',fontsize=16)
plt.yscale('log')
dateFmt = md.DateFormatter('%d%b %Hh')
xlocator = md.HourLocator(interval=1)
hours = md.HourLocator(interval=2)  # mark every day at 00min
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.gca().set_xlim(welas3_7_mass.index[0], welas3_7_mass.index[len(welas3_7_mass.index) - 1])
plt.gca().xaxis.set_major_formatter(dateFmt)
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker


path_dia_fidas1 = '/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/fidas1_upper/2021' + '09' + '05'
path_dia_fidas2 = '/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/fidas2_lower/2021' + '09' + '05'
print(path_dia_fidas1)
print(path_dia_fidas2)
path_dia_fidas1_hdf5 = path_dia_fidas1 + '/' + '0509' + '21_F1_UP.h5'
path_dia_fidas2_hdf5 = path_dia_fidas2 + '/' + '0509' + '21_F2_DOWN.h5'

def read_hdf5_fidas(path_dia_fidas1):
    ###FIDAS 1_UP_ hdf5 data (1 value every second)
    #path_dia_fidas1 = '/home/Earth/cgonzal6/Documents/Cristina/testTCA/new_files/161120_F1_UP.h5'
    print(path_dia_fidas1)
    fidas1_object = h5py.File(path_dia_fidas1)  # Open the object h5 (my file)
    fidas1_object.visititems(lambda name,obj:print(name, obj)) #this is to explore the content of h5 file
    groups = list(fidas1_object.keys())   #list of groups contained in my file. In our case only ['FIDAS 1 UP']
    group_fidas1 = fidas1_object.get(groups[0]) #Access to the second hierarchy level through group key ['FIDAS 1 UP']
    datasets_names = list(group_fidas1.keys()) #List of the names of the datasets contained in ['FIDAS 1 UP']

    #Fidas 1: timestamp
    Timestamp_FIDAS1_1 = (group_fidas1['Timestamp'][0:116])
    Timestamp_FIDAS1_1 = Timestamp_FIDAS1_1.tolist()
    Timestamp_FIDAS1_1 = [Timestamp_FIDAS1_1[i].decode() for i in range(len(Timestamp_FIDAS1_1))]
    Timestamp_FIDAS1_1 = [datetime.strptime(Timestamp_FIDAS1_1[i], '%d/%m/%Y %H:%M:%S') for i in range(len(Timestamp_FIDAS1_1))]

    Timestamp_FIDAS1_2 = (group_fidas1['Timestamp'][168:]) #141
    Timestamp_FIDAS1_2 = Timestamp_FIDAS1_2.tolist()
    Timestamp_FIDAS1_2 = [Timestamp_FIDAS1_2[i].decode() for i in range(len(Timestamp_FIDAS1_2))]
    Timestamp_FIDAS1_2 = [datetime.strptime(Timestamp_FIDAS1_2[i], '%d/%m/%Y %H:%M:%S') for i in range(len(Timestamp_FIDAS1_2))]

    last_time=datetime.strptime((group_fidas1['Timestamp'][-1]).decode(), '%d/%m/%Y %H:%M:%S')

    #Fidas 1: status variables (0 or 1)
    status_and_op_datasets_FIDAS1=list(range(17))
    st_var = datasets_names[20:29]
    status_and_op_values_FIDAS1 = pd.DataFrame()

    for idx, value in enumerate(st_var):
        status_and_op_datasets_FIDAS1[idx]= group_fidas1.get(value)
        print("Dataset "+value+ " has the attributes"+ str(list(status_and_op_datasets_FIDAS1[idx].attrs.keys())))
        legend_st_datasets = status_and_op_datasets_FIDAS1[idx].attrs.get(list(status_and_op_datasets_FIDAS1[idx].attrs.keys())[0])
        print(legend_st_datasets)
        status_and_op_values_FIDAS1[value]=np.array(status_and_op_datasets_FIDAS1[idx])

    #Fidas 1: operating parameters (values of the status variables)
    indexes= [2,3,16,17,18,19]
    op_var = (np.array(datasets_names))[indexes]
    for idx, value in enumerate(op_var):
        status_and_op_datasets_FIDAS1[idx+9]= group_fidas1.get(value)
        print("Dataset "+value+ " has the attributes"+ str(list(status_and_op_datasets_FIDAS1[idx+9].attrs.keys())))
        units_op_datasets = status_and_op_datasets_FIDAS1[idx+9].attrs.get(list(status_and_op_datasets_FIDAS1[idx+9].attrs.keys())[0])
        print(units_op_datasets)
        status_and_op_values_FIDAS1[value]=np.array(group_fidas1[value])

    Timestamp_FIDAS1 = pd.date_range(end=last_time, periods=len(status_and_op_values_FIDAS1), freq='1S')
    status_and_op_values_FIDAS1.index=Timestamp_FIDAS1

    #Fidas 1: meteo variables
    indexes= [0,12,14]
    meteo_var = (np.array(datasets_names))[indexes]
    meteo_datasets_FIDAS1=list(range(3))
    meteo_values_FIDAS1=pd.DataFrame()

    for idx, value in enumerate(meteo_var):
        meteo_datasets_FIDAS1[idx]= group_fidas1.get(value)
        print("Dataset "+value+ " has the attributes"+ str(list(meteo_datasets_FIDAS1[idx].attrs.keys())))
        units_meteo_datasets = meteo_datasets_FIDAS1[idx].attrs.get(list(meteo_datasets_FIDAS1[idx].attrs.keys())[0])
        print(units_meteo_datasets)
        meteo_values_FIDAS1[value]=np.array(group_fidas1[value])

    meteo_values_FIDAS1.index=Timestamp_FIDAS1

    #Fidas 1: size distribution and Cn
    indexes= [13,1,11]
    size_dist_var = (np.array(datasets_names))[indexes]
    size_dist_datasets_FIDAS1=list(range(3))

    for idx, value in enumerate(size_dist_var):
        size_dist_datasets_FIDAS1[idx]= group_fidas1.get(value)
        print("Dataset "+value+ " has the attributes"+ str(list(size_dist_datasets_FIDAS1[idx].attrs.keys())))
        if value == "Range":
            print("Attribute legend in Range is: " + str(group_fidas1.get(value).attrs.get(list(group_fidas1.get(value).attrs.keys())[1])))
        else:
            leg_size_dist_datasets = size_dist_datasets_FIDAS1[idx].attrs.get(list(size_dist_datasets_FIDAS1[idx].attrs.keys())[0])
            print(leg_size_dist_datasets)

        if value == "Size Dist":
            size_dist_values_FIDAS1 = pd.DataFrame(np.array(group_fidas1[value]))
        else:
            size_dist_values_FIDAS1[value] = np.array(group_fidas1[value])

    size_dist_values_FIDAS1.index=Timestamp_FIDAS1


    #Fidas 1: Range intervals
    Range_FIDAS1_dataset= group_fidas1.get("Range")  #Access to a dataset called Range contained in group FIDAS 1 UP
    Attr_range_fidas1=list(Range_FIDAS1_dataset.attrs.keys()) #Name of the attributes contained in the dataset Range. In our case: intervals and legend
    Intervals_fidas1 = Range_FIDAS1_dataset.attrs.get(Attr_range_fidas1[0])

    if size_dist_values_FIDAS1.Range[0] == 0:  #If this value is 0 means we are in range 0.18-18// if values is 1 range 0.4-40
        rang = 0 #First row of Intervals_fidas1 --> Range 0.18-18
    else:
        rang = 1 #Second row of Intervals_fidas1 --> Range 0.4-40

    diameters_fidas1 = pd.DataFrame()
    diameters_fidas1['diam_min'] = Intervals_fidas1[rang, 0:78]
    diameters_fidas1['diam_mean'] = [((Intervals_fidas1[rang,idx+1]-Intervals_fidas1[rang,idx])/2+Intervals_fidas1[rang,idx]) for idx in range(len(diameters_fidas1))]
    diameters_fidas1['diam_max'] = Intervals_fidas1[rang, 1:79]

    if rang == 1:
        diameters_fidas1.iloc[65:78,] = np.nan

    #Fidas 1: PM values
    indexes= list(range(4,11))
    PM_var = (np.array(datasets_names))[indexes]
    PM_datasets_FIDAS1=list(range(9))
    PM_values_FIDAS1=pd.DataFrame()

    for idx, value in enumerate(PM_var):
        PM_datasets_FIDAS1[idx]= group_fidas1.get(value)
        print("Dataset "+value+ " has the attributes"+ str(list(PM_datasets_FIDAS1[idx].attrs.keys())))
        leg_PM_datasets = PM_datasets_FIDAS1[idx].attrs.get(list(PM_datasets_FIDAS1[idx].attrs.keys())[0])
        print(leg_PM_datasets)
        PM_values_FIDAS1[value]=np.array(group_fidas1[value])

    PM_values_FIDAS1.index=Timestamp_FIDAS1

    return last_time,status_and_op_values_FIDAS1,meteo_values_FIDAS1, size_dist_values_FIDAS1, PM_values_FIDAS1, diameters_fidas1


last_time,status_and_op_values_FIDAS1,meteo_values_FIDAS1, size_dist_values_FIDAS1, PM_values_FIDAS1, diameters_fidas1=read_hdf5_fidas(path_dia_fidas1_hdf5)
last_time,status_and_op_values_FIDAS1,meteo_values_FIDAS1, size_dist_values_FIDAS1, PM_values_FIDAS1, diameters_fidas1=read_hdf5_fidas(path_dia_fidas2_hdf5)


plt.figure()
plt.plot(PM_values_FIDAS1['PM10'],label='PM10 fidas1')
plt.plot(PM_values_FIDAS1['PM2.5'],label='PM2.5 fidas1')
plt.plot(PM_values_FIDAS1['PM1'],label='PM1 fidas1')
plt.legend()
plt.grid()
plt.ylabel('PM (micro-g/m3)',fontsize=16)
plt.yscale('log')
dateFmt = md.DateFormatter('%d%b %Hh')
xlocator = md.HourLocator(interval=1)
hours = md.HourLocator(interval=2)  # mark every day at 00min
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.gca().set_xlim(PM_values_FIDAS1.index[0], PM_values_FIDAS1.index[len(PM_values_FIDAS1.index) - 1])
plt.gca().xaxis.set_major_formatter(dateFmt)
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker


plt.figure()
plt.plot(PM_values_FIDAS1['PM10(movavg)'],label='PM10 15-min movavg fidas1')
plt.plot(PM_values_FIDAS1['PM2.5 (movavg)'],label='PM2.5 15-min movavg fidas1')
plt.plot(PM_values_FIDAS1['PM1 (movavg)'],label='PM1 15-min movavg fidas1')
plt.legend()
plt.grid()
plt.ylabel('PM (micro-g/m3)',fontsize=16)
plt.yscale('log')
dateFmt = md.DateFormatter('%d%b %Hh')
xlocator = md.HourLocator(interval=1)
hours = md.HourLocator(interval=2)  # mark every day at 00min
plt.grid(b=True, which='major', color='k', linestyle='-')
plt.grid(b=True, which='minor', color='grey', linestyle='--')
plt.gca().set_xlim(PM_values_FIDAS1.index[0], PM_values_FIDAS1.index[len(PM_values_FIDAS1.index) - 1])
plt.gca().xaxis.set_major_formatter(dateFmt)
plt.gca().xaxis.set_major_locator(hours)  # Set the locator of the major ticker
plt.gca().xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker