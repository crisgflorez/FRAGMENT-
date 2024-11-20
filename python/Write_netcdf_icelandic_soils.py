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
import numpy as np
import netCDF4 as nc4
from netCDF4 import Dataset as nc
from io import StringIO
import os.path
from glob import glob
import pytz
import math
from read_hdf5_fidas import read_hdf5_fidas, read_hdf5_promo
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr
import math
from datetime import datetime


#We create 3 netcdf files one containing data about the mean and median volume fraction of the top of the soil random samples collected in the main site in Iceland using dry and wet techniques
#another one containing data about the mean and median volume fraction but for the ripples (in this case there were only 4 samples while for the top of the sediment I used the random samples and there were much more, be aware of this because as you can see in the following plot the PSDs of these 4 samples are quite different and I have calculated the mean and median with them)
#and another one containing data about the mean and median volume fracion of the sediment random samples collected at the main site.
#original soil data are already divided by dlog10d=log10(dmax)-log10(dmin)
#Before dividing by dlog10d the sum of each row is 100
#After dividing by dlog10d the sum of each row is 2000

#Comments from Adolfo on the samples
#Samples 5, 7 and 8 are remote samples or from geologic register that can not be used
#Samples 22, 23 and 24 were taken from remote place and can not be asigned to any basin. So better, not to use them.
#Samples 20 and 21 are from Dyngjuvatn
#Samples 35 to 88 are random samples
#In the column Location there are some samples in which it appears a distance in Km. This refer to km from glacier.

#Nectdf files were created again on 19/07/2024 because Adolfo changed the classification of sample 3.
#This sample is now considered as a sediment sample instead of a ripple.

class soil_psds_level2(object):
    """ Class to format data from the campaigns in FRAGMENT """

    #magic method to initiate object
    def __init__(self):
        """ Initialize variables """

        #Directory where we want to save the netcdf files
        self.out_dir = '/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/lev2/'

        #File that contains the latitude, longitude and latitude of each instrument
        self.st_file = '/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_usb/instrument_location_main_site_iceland.xlsx'

        #Name of the variables of the class fidas1_up_level1a
        self.st_lons = 'Longitude(decimal_degrees)'
        self.st_lats = 'Latitude(decimal_degrees)'


        #Initialization of the value of each variable
        self.lon = None
        self.lat = None
        self.diam_min = None
        self.diam_mean = None
        self.diam_max = None
        self.mean_surf_vol_frac_dry = None
        self.mean_surf_vol_frac_wet = None
        self.median_surf_vol_frac_dry = None
        self.median_surf_vol_frac_wet = None
        self.mean_sed_vol_frac_dry = None
        self.mean_sed_vol_frac_wet = None
        self.median_sed_vol_frac_dry = None
        self.median_sed_vol_frac_wet = None
        self.mean_ripple_vol_frac_dry = None
        self.mean_ripple_vol_frac_wet = None
        self.median_ripple_vol_frac_dry = None
        self.median_ripple_vol_frac_wet = None

        self.station_name = 'Paradise'
        self.station = 1 #because there is only one station
        self.nb_size_intervals= None

        #For invalid values we put -9999
        self.fillval = -9999

        #Initial timestamp in each subperiod
        self.initial_datetime = None


    #we specify the dimensions of each netcdf file
    def _nc_dims(self):
        return {
            'station': self.station,
            'strlen': 80,
            'nb_size_intervals': self.nb_size_intervals,
        }


    # Here we define all the variables
    def _nc_vars(self):
        return {
            'mean_surf_vol_frac_dry': {
                'dims': ('nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': '%',
                    'instrument': 'Laser diffractometer with the Scirocco',
                    'long_name': "Mean volume fraction of top of sediment random samples taken in the main site during the FRAGMENT field campaign in Iceland in 2021 using the minimally dispersed technique",
                },
                'val': self.mean_surf_vol_frac_dry,
            },
            'mean_surf_vol_frac_wet': {
                'dims': ('nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': '%',
                    'instrument': 'Laser diffractometer with the Malvern Mastersizer 2000 Hydro G',
                    'long_name': "Mean volume fraction of top of sediment random samples taken in the main site during the FRAGMENT field campaign in Iceland in 2021 using the fully dispersed technique",
                },
                'val': self.mean_surf_vol_frac_wet,
            },
            'median_surf_vol_frac_dry': {
                'dims': ('nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': '%',
                    'instrument': 'Laser diffractometer with the Scirocco',
                    'long_name': "Median volume fraction of top of sediment random samples taken in the main site during the FRAGMENT field campaign in Iceland in 2021 using the minimally dispersed technique",
                },
                'val': self.median_surf_vol_frac_dry,
            },
            'median_surf_vol_frac_wet': {
                'dims': ('nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': '%',
                    'instrument': 'Laser diffractometer with the Malvern Mastersizer 2000 Hydro G',
                    'long_name': "Median volume fraction of top of sediment random samples taken in the main site during the FRAGMENT field campaign in Iceland in 2021 using the fully dispersed technique",
                },
                'val': self.median_surf_vol_frac_wet,
            },
            'mean_sed_vol_frac_dry': {
                'dims': ('nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': '%',
                    'instrument': 'Laser diffractometer with the Scirocco',
                    'long_name': "Mean volume fraction of sediment random samples taken in the main site during the FRAGMENT field campaign in Iceland in 2021 using the minimally dispersed technique",
                },
                'val': self.mean_sed_vol_frac_dry,
            },
            'mean_sed_vol_frac_wet': {
                'dims': ('nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': '%',
                    'instrument': 'Laser diffractometer with the Malvern Mastersizer 2000 Hydro G',
                    'long_name': "Mean volume fraction of sediment random samples taken in the main site during the FRAGMENT field campaign in Iceland in 2021 using the fully dispersed technique",
                },
                'val': self.mean_sed_vol_frac_wet,
            },
            'median_sed_vol_frac_dry': {
                'dims': ('nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': '%',
                    'instrument': 'Laser diffractometer with the Scirocco',
                    'long_name': "Median volume fraction of sediment random samples taken in the main site during the FRAGMENT field campaign in Iceland in 2021 using the minimally dispersed technique",
                },
                'val': self.median_sed_vol_frac_dry,
            },
            'median_sed_vol_frac_wet': {
                'dims': ('nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': '%',
                    'instrument': 'Laser diffractometer with the Malvern Mastersizer 2000 Hydro G',
                    'long_name': "Median volume fraction of sediment random samples taken in the main site during the FRAGMENT field campaign in Iceland in 2021 using the fully dispersed technique",
                },
                'val': self.median_sed_vol_frac_wet,
            },
            'mean_ripple_vol_frac_dry': {
                'dims': ('nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': '%',
                    'instrument': 'Laser diffractometer with the Scirocco',
                    'long_name': "Mean volume fraction of ripple samples taken in the main site during the FRAGMENT field campaign in Iceland in 2021 using the minimally dispersed technique",
                },
                'val': self.mean_ripple_vol_frac_dry,
            },
            'mean_ripple_vol_frac_wet': {
                'dims': ('nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': '%',
                    'instrument': 'Laser diffractometer with the Malvern Mastersizer 2000 Hydro G',
                    'long_name': "Mean volume fraction of ripple samples taken in the main site during the FRAGMENT field campaign in Iceland in 2021 using the fully dispersed technique",
                },
                'val': self.mean_ripple_vol_frac_wet,
            },
            'median_ripple_vol_frac_dry': {
                'dims': ('nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': '%',
                    'instrument': 'Laser diffractometer with the Scirocco',
                    'long_name': "Median volume fraction of ripple samples taken in the main site during the FRAGMENT field campaign in Iceland in 2021 using the minimally dispersed technique",
                },
                'val': self.median_ripple_vol_frac_dry,
            },
            'median_ripple_vol_frac_wet': {
                'dims': ('nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': '%',
                    'instrument': 'Laser diffractometer with the Malvern Mastersizer 2000 Hydro G',
                    'long_name': "Median volume fraction of ripple samples taken in the main site during the FRAGMENT field campaign in Iceland in 2021 using the fully dispersed technique",
                },
                'val': self.median_ripple_vol_frac_wet,
            },
        }

    # Here we define the variables associated to the location where measurements were taken (latitude, longitude, altitude and time)
    def _st_vars(self):
        return {
            'longitude': {
                'dims': ('station',),
                'dtype': 'f',
                'attrs': {
                    'standard_name': "longitude",
                    'units': "degrees_east",
                },
                'val': self.lon,
            },
            'latitude': {
                'dims': ('station',),
                'dtype': 'f',
                'attrs': {
                    'standard_name': "latitude",
                    'units': "degrees_north",
                },
                'val': self.lat,
            },

        }


    # Here we define a variable with the name of the place where the measurements were taken (El Bour)
    def _cm_vars(self):
        return {
            'station_name': {
                'dims': ('station', 'strlen'),
                'dtype': 'c',
                'attrs': {
                    'units': '-',
                    'long_name': "station name",
                },
                'val': self.station_name,
            },
        }

    # Here we define a variable with the name of the place where the measurements were taken (El Bour)
    def _diams_vars(self):
        return {
            'diam_min': {
                'dims': ('nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'µm',
                    'long_name': "lower limit (in terms of particle diameter) of the size interval",
                },
                'val': self.diam_min,
            },
            'diam_mean': {
                'dims': ('nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'µm',
                    'long_name': "mean value (in terms of particle diameter) of the size interval",
                },
                'val': self.diam_mean,
            },
            'diam_max': {
                'dims': ('nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': 'µm',
                    'long_name': "upper limit (in terms of particle diameter) of the size interval",
                },
                'val': self.diam_max,
            },
        }


    def write_subperiod_var(self, ncvar, outdir):
        #ncvar is defined inside the function write_netcdf example: psd_up
        #outdir is defined inside the function write_netcdf

        """ Write NetCDF4 zipped files according to standards """
        print('estoy en write_subperiod_var')
        nc_dims = self._nc_dims()
        nc_vars = self._nc_vars()
        cm_vars = self._cm_vars()
        cm_vars.update(self._st_vars())
        cm_vars.update(self._diams_vars())

        if (ncvar == 'mean_surf_vol_frac_dry'):
            # output file name
            fname = os.path.join(outdir, "%s.nc" % ('surf_vol_fract'))
        elif (ncvar == 'mean_sed_vol_frac_dry'):
            # output file name
            fname = os.path.join(outdir, "%s.nc" % ('sed_vol_fract'))
        elif (ncvar == 'mean_ripple_vol_frac_dry'):
            # output file name
            fname = os.path.join(outdir, "%s.nc" % ('ripple_vol_fract'))

        fout = nc(fname, 'w')
        print(fname)

        #First, we create the dimensions of our netcdf file using createDimension method.
        #These dimensions must agree with cm_vars[varname]['dims'] if not there will be a problem later
        for dim in nc_dims:
            print("Creating dimension '%s' with size '%s' ..." % (dim, nc_dims[dim]))
            fout.createDimension(dim, nc_dims[dim])

        global_attributes = {
            'source': "Measurements conducted during FRAGMENT/HiLDA field campaign in Iceland 2021; Data analyzed in the lab by Adolfo González Romero (adolfogonzalezromero@gmail.com) and processed by Cristina González Flórez (crisgf95@yahoo.es)",
        }

        # Add global attributes to the NetCDF file
        fout.setncatts(global_attributes)

        #Second, we create the variables of the netcdf file using createVariable method where we have to specify the name of the variable and the datatype
        # example: createVariable("time","f8",("time",))
        #zlib means compression
        #First we create cm_vars in netcdf file (station_name, longitude, latitude, altitude and time)
        for varname in cm_vars:
            print("Creating variable '%s' with dims '%s' ..." % (varname,
                                                                 cm_vars[varname]['dims']))
            if cm_vars[varname]['dtype'] == 'c':
                print("****", varname)
                #var = fout.createVariable(varname, cm_vars[varname]['dtype'], zlib=True)
                var = fout.createVariable(varname, cm_vars[varname]['dtype'],
                                          cm_vars[varname]['dims'], zlib=True)
                #set a bunch of netCDF dataset or group attributes at once using a python dictionary
                var.setncatts(cm_vars[varname]['attrs'])
                var[:] = \
                    nc4.stringtochar(np.array([cm_vars[varname]['val'].encode('ascii', 'ignore')]). \
                                     astype('S%s' % str(nc_dims['strlen'])))
            elif varname in self._st_vars() or varname in self._diams_vars():
                print("----", varname, cm_vars[varname]['val'], "----")
                var = fout.createVariable(varname, cm_vars[varname]['dtype'],
                                          cm_vars[varname]['dims'], zlib=True)
                var.setncatts(cm_vars[varname]['attrs'])
                var[:] = cm_vars[varname]['val']

        if (ncvar == 'mean_surf_vol_frac_dry'):
            surf_vars = list(nc_vars.keys())[0:4]
            for var_surf in surf_vars:
                # Now we record the desirable variable in the netcdf
                var = fout.createVariable(var_surf, nc_vars[var_surf]['dtype'], nc_vars[var_surf]['dims'],
                                          zlib=True, fill_value=self.fillval)
                # set a bunch of netCDF dataset  or group attributes at once using a python dictionary
                var.setncatts(nc_vars[var_surf]['attrs'])
                tmp = nc_vars[var_surf]['val']
                print("Setting variable %s (shape %s) with shape %s from tmp with shape %s" % \
                      (var_surf, var.shape, tmp[~tmp.mask].shape, tmp.shape))
                var[:] = tmp  # nc_vars[ncvar]['val']
            fout.close()
        elif (ncvar == 'mean_sed_vol_frac_dry'):
            sed_vars = list(nc_vars.keys())[4:8]
            for var_sed in sed_vars:
                # Now we record the desirable variable in the netcdf
                var = fout.createVariable(var_sed, nc_vars[var_sed]['dtype'], nc_vars[var_sed]['dims'],
                                          zlib=True, fill_value=self.fillval)
                # set a bunch of netCDF dataset  or group attributes at once using a python dictionary
                var.setncatts(nc_vars[var_sed]['attrs'])
                tmp = nc_vars[var_sed]['val']
                print("Setting variable %s (shape %s) with shape %s from tmp with shape %s" % \
                      (var_sed, var.shape, tmp[~tmp.mask].shape, tmp.shape))
                var[:] = tmp  # nc_vars[ncvar]['val']
            fout.close()
        elif (ncvar == 'mean_ripple_vol_frac_dry'): #this is to save all the meteo parameters in the same file
            ripple_vars = list(nc_vars.keys())[8:12]
            for var_ripple in ripple_vars:
                # Now we record the desirable variable in the netcdf
                var = fout.createVariable(var_ripple, nc_vars[var_ripple]['dtype'], nc_vars[var_ripple]['dims'],
                                          zlib=True, fill_value=self.fillval)
                # set a bunch of netCDF dataset  or group attributes at once using a python dictionary
                var.setncatts(nc_vars[var_ripple]['attrs'])
                tmp = nc_vars[var_ripple]['val']
                print("Setting variable %s (shape %s) with shape %s from tmp with shape %s" % \
                      (var_ripple, var.shape, tmp[~tmp.mask].shape, tmp.shape))
                var[:] = tmp  # nc_vars[ncvar]['val']
            fout.close()

    def retrieve_stations(self, ncvar, st_file=None):
        """ Read txt file and load coords """

        inp_file = st_file or self.st_file
        print("Station file:", inp_file)

        all_stations = pd.read_excel(inp_file)
        self.lon = all_stations.x[0]
        self.lat = all_stations.y[0]


    def write_netcdf(self):
        """ Write NetCDF4 zipped files according to department standards plus CF-1.6 """
        #We specify the path of the folder where we save the files
        outdir = os.path.join(self.out_dir, 'soil_psds')
        if not os.path.exists(outdir):
            os.makedirs(outdir)

        #Variables of the netcdf are specified at the beginning inside _nc_vars()
        #All the netcdf files are in: /esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1a and inside this folder we create one folder per instrument
        for ncvar in self._nc_vars():
            if (ncvar == 'mean_surf_vol_frac_wet' or ncvar == 'median_surf_vol_frac_dry' or ncvar == 'median_surf_vol_frac_wet' or ncvar == 'mean_sed_vol_frac_wet' or ncvar == 'median_sed_vol_frac_dry' or ncvar == 'median_sed_vol_frac_wet' or ncvar == 'mean_ripple_vol_frac_wet' or ncvar == 'median_ripple_vol_frac_dry' or ncvar == 'median_ripple_vol_frac_wet'):
                continue
            #ncvar are declared in _nc_vars
            self.retrieve_stations(ncvar,st_file=self.st_file)
            self.write_subperiod_var(ncvar, outdir)

    def load_soil_data(self):
        path = '/home/Earth/cgonzal6/Documents/Cristina/iceland/data_soil_PSD_Adolfo/PSD_dry_iceland.xlsx'
        data_soil_PSD_dry_dlogd_i = pd.read_excel(path)
        diams = list(data_soil_PSD_dry_dlogd_i.columns[5:])
        diams_min = diams

        diams = list(data_soil_PSD_dry_dlogd_i.columns[5:])
        diams_max = diams[1:]
        diams_max.insert(len(diams_max), 2000)

        diameterss = pd.DataFrame({'diam_min': diams_min, 'diam_max': diams_max})
        diameterss['diam_mean'] = np.sqrt(diameterss.diam_min * diameterss.diam_max)

        dlogd = [(math.log10(diameterss.diam_max.iloc[idx] * pow(10, -6)) - math.log10(
            diameterss.diam_min.iloc[idx] * pow(10, -6)))
                 for idx in range(len(diameterss))]

        labels_cols = ['Bin' + str(x) for x in range(len(diameterss))]
        data_soil_PSD_dry_dlogd_i.rename(columns=dict(zip(data_soil_PSD_dry_dlogd_i.columns[5:], labels_cols)),
                                         inplace=True)

        surf_dry_i = (data_soil_PSD_dry_dlogd_i[(data_soil_PSD_dry_dlogd_i.location == 'Random Samp.') & (
                    data_soil_PSD_dry_dlogd_i.type == 'Surface')]).iloc[:, 5:] * dlogd
        ripple_dry_i = (data_soil_PSD_dry_dlogd_i[(data_soil_PSD_dry_dlogd_i.location =='Main site ') & (data_soil_PSD_dry_dlogd_i.type =='Ripple')]).iloc[:,
               5:] * dlogd
        sed_dry_i = (data_soil_PSD_dry_dlogd_i[(data_soil_PSD_dry_dlogd_i.location == 'Random Samp.') & (
                    data_soil_PSD_dry_dlogd_i.type == 'Sediment')]).iloc[:, 5:] * dlogd

        path = '/home/Earth/cgonzal6/Documents/Cristina/iceland/data_soil_PSD_Adolfo/PSD_wet_iceland.xlsx'
        data_soil_PSD_wet_dlogd_i = pd.read_excel(path)
        diams = list(data_soil_PSD_wet_dlogd_i.columns[5:])
        diams_min = diams

        diams = list(data_soil_PSD_wet_dlogd_i.columns[5:])
        diams_max = diams[1:]
        diams_max.insert(len(diams_max), 2000)

        diameterss = pd.DataFrame({'diam_min': diams_min, 'diam_max': diams_max})
        diameterss['diam_mean'] = np.sqrt(diameterss.diam_min * diameterss.diam_max)

        dlogd = [(math.log10(diameterss.diam_max.iloc[idx] * pow(10, -6)) - math.log10(
            diameterss.diam_min.iloc[idx] * pow(10, -6)))
                 for idx in range(len(diameterss))]

        labels_cols = ['Bin' + str(x) for x in range(len(diameterss))]
        data_soil_PSD_wet_dlogd_i.rename(columns=dict(zip(data_soil_PSD_wet_dlogd_i.columns[5:], labels_cols)),
                                         inplace=True)

        surf_wet_i = (data_soil_PSD_wet_dlogd_i[(data_soil_PSD_wet_dlogd_i.location == 'Random Samp.') & (
                    data_soil_PSD_wet_dlogd_i.type == 'Surface')]).iloc[:, 5:] * dlogd
        ripple_wet_i = (data_soil_PSD_wet_dlogd_i[(data_soil_PSD_wet_dlogd_i.location =='Main site ') & (data_soil_PSD_wet_dlogd_i.type =='Ripple')]).iloc[:,
               5:] * dlogd
        sed_wet_i = (data_soil_PSD_wet_dlogd_i[(data_soil_PSD_wet_dlogd_i.location == 'Random Samp.') & (
                    data_soil_PSD_wet_dlogd_i.type == 'Sediment')]).iloc[:, 5:] * dlogd

        return diameterss,surf_dry_i,surf_wet_i,ripple_dry_i,ripple_wet_i,sed_dry_i,sed_wet_i

    def retrieve_soil_psds_level2data(self):
        """ This function calls the functions defined above, assign values to the netcdf variables and creating netcdf files """

        diameterss,surf_dry_i,surf_wet_i,ripple_dry_i,ripple_wet_i,sed_dry_i,sed_wet_i = self.load_soil_data()
        self.diam_min =(diameterss.diam_min).to_numpy()
        self.diam_mean = (diameterss.diam_mean).to_numpy()
        self.diam_max =(diameterss.diam_max).to_numpy()


        # plt.figure()
        # plt.plot(diameterss.diam_mean, surf_wet_i.mean(), label='Mean surface PSD fully dispersed', color='blue',
        #          linestyle='solid')
        # plt.plot(diameterss.diam_mean, surf_dry_i.mean(), label='Mean surface PSD minimally dispersed', color='orange',
        #          linestyle='solid')
        # plt.plot(diameterss.diam_mean, surf_wet_i.median(), label='Median surface PSD fully dispersed', color='blue',
        #          linestyle='dotted')
        # plt.plot(diameterss.diam_mean, surf_dry_i.median(), label='Median surface PSD minimally dispersed',
        #          color='orange', linestyle='dotted')
        # plt.plot(diameterss.diam_mean, ripple_wet_i.mean(), label='Mean ripple PSD fully dispersed', color='cyan',
        #          linestyle='solid')
        # plt.plot(diameterss.diam_mean, ripple_dry_i.mean(), label='Mean ripple PSD minimally dispersed', color='pink',
        #          linestyle='solid')
        # plt.plot(diameterss.diam_mean, ripple_wet_i.median(), label='Median ripple PSD fully dispersed', color='cyan',
        #          linestyle='dotted')
        # plt.plot(diameterss.diam_mean, ripple_dry_i.median(), label='Median ripple PSD minimally dispersed',
        #          color='pink', linestyle='dotted')
        # plt.xscale('log')
        # plt.grid()
        # plt.xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=20)
        # plt.ylabel('Volume fraction (%)', fontsize=20)
        # plt.legend()

        surf_dry_i_dry_mean = (((surf_dry_i.iloc[:,:].mean())/(surf_dry_i.iloc[:,:].mean()).sum())*100).to_numpy()
        surf_wet_i_wet_mean = (((surf_wet_i.iloc[:,:].mean())/(surf_wet_i.iloc[:,:].mean()).sum())*100).to_numpy()
        sed_dry_i_dry_mean = (((sed_dry_i.iloc[:,:].mean())/(sed_dry_i.iloc[:,:].mean()).sum())*100).to_numpy()
        sed_wet_i_wet_mean = (((sed_wet_i.iloc[:,:].mean())/(sed_wet_i.iloc[:,:].mean()).sum())*100).to_numpy()
        ripple_dry_i_dry_mean = (((ripple_dry_i.iloc[:,:].mean())/(ripple_dry_i.iloc[:,:].mean()).sum())*100).to_numpy()
        ripple_wet_i_wet_mean = (((ripple_wet_i.iloc[:,:].mean())/(ripple_wet_i.iloc[:,:].mean()).sum())*100).to_numpy()

        surf_dry_i_dry_median = (((surf_dry_i.iloc[:,:].median())/(surf_dry_i.iloc[:,:].median()).sum())*100).to_numpy()
        surf_wet_i_wet_median = (((surf_wet_i.iloc[:,:].median())/(surf_wet_i.iloc[:,:].median()).sum())*100).to_numpy()
        sed_dry_i_dry_median = (((sed_dry_i.iloc[:,:].median())/(sed_dry_i.iloc[:,:].median()).sum())*100).to_numpy()
        sed_wet_i_wet_median = (((sed_wet_i.iloc[:,:].median())/(sed_wet_i.iloc[:,:].median()).sum())*100).to_numpy()
        ripple_dry_i_dry_median = (((ripple_dry_i.iloc[:,:].median())/(ripple_dry_i.iloc[:,:].median()).sum())*100).to_numpy()
        ripple_wet_i_wet_median = (((ripple_wet_i.iloc[:,:].median())/(ripple_wet_i.iloc[:,:].median()).sum())*100).to_numpy()


        print("Setting variables ...")
        #We put a mask to differentiate nan values
        self.nb_size_intervals = surf_dry_i.shape[1]
        self.mean_surf_vol_frac_dry = np.ma.masked_where(np.isnan(surf_dry_i_dry_mean), surf_dry_i_dry_mean)
        self.mean_surf_vol_frac_wet = np.ma.masked_where(np.isnan(surf_wet_i_wet_mean), surf_wet_i_wet_mean)
        self.median_surf_vol_frac_dry = np.ma.masked_where(np.isnan(surf_dry_i_dry_median), surf_dry_i_dry_median)
        self.median_surf_vol_frac_wet = np.ma.masked_where(np.isnan(surf_wet_i_wet_median), surf_wet_i_wet_median)

        self.mean_sed_vol_frac_dry = np.ma.masked_where(np.isnan(sed_dry_i_dry_mean), sed_dry_i_dry_mean)
        self.mean_sed_vol_frac_wet = np.ma.masked_where(np.isnan(sed_wet_i_wet_mean), sed_wet_i_wet_mean)
        self.median_sed_vol_frac_dry = np.ma.masked_where(np.isnan(sed_dry_i_dry_median), sed_dry_i_dry_median)
        self.median_sed_vol_frac_wet = np.ma.masked_where(np.isnan(sed_wet_i_wet_median), sed_wet_i_wet_median)

        self.mean_ripple_vol_frac_dry = np.ma.masked_where(np.isnan(ripple_dry_i_dry_mean), ripple_dry_i_dry_mean)
        self.mean_ripple_vol_frac_wet = np.ma.masked_where(np.isnan(ripple_wet_i_wet_mean), ripple_wet_i_wet_mean)
        self.median_ripple_vol_frac_dry = np.ma.masked_where(np.isnan(ripple_dry_i_dry_median), ripple_dry_i_dry_median)
        self.median_ripple_vol_frac_wet = np.ma.masked_where(np.isnan(ripple_wet_i_wet_median), ripple_wet_i_wet_median)

        print(self.mean_surf_vol_frac_dry.shape)
        self.write_netcdf()

if __name__ == "__main__":
    x = soil_psds_level2()
    x.retrieve_soil_psds_level2data()

