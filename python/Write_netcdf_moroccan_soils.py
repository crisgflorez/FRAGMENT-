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


#We create 4 netcdf files one containing data about the mean and median volume fraction of the crusts samples collected at L'Bour using dry and wet techniques
#another one containing data about the mean and median volume fraction but for the paved sediment random samples collected at L'Bour using dry and wet techniques
#another one containing data about the mean and median volume fraction for the sand (dune) samples collected at L'Bour. In this case these samples are NOT RANDOM.
#another one containing data about the mean and median volume fraction but for the sediment random samples collected at L'Bour using dry and wet techniques
#NOTE: Adolfo told me that the random samples at L'Bour goes from sample 49 to 102
#There are other samples taken at L'Bour for example sample 18 or 19 but they are not random
#original soil data are already divided by dlog10d=log10(dmax)-log10(dmin)
#Before dividing by dlog10d the sum of each row is 100
#After dividing by dlog10d the sum of each row is 2000

class soil_psds_level2(object):
    """ Class to format data from the campaigns in FRAGMENT """

    #magic method to initiate object
    def __init__(self):
        """ Initialize variables """

        #Directory where we want to save the netcdf files
        self.out_dir = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_organized/lev2/'

        #File that contains the latitude, longitude and latitude of each instrument
        self.st_file = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/data_usb/GARMINS/Instrumentation_ElBour_2019_FRAGMENT.xlsx'

        #Name of the variables of the class fidas1_up_level1a
        self.st_lons = 'Longitude(decimal_degrees)'
        self.st_lats = 'Latitude(decimal_degrees)'


        #Initialization of the value of each variable
        self.lon = None
        self.lat = None
        self.diam_min = None
        self.diam_mean = None
        self.diam_max = None
        self.mean_paved_sed_vol_frac_dry = None
        self.mean_paved_sed_vol_frac_wet = None
        self.median_paved_sed_vol_frac_dry = None
        self.median_paved_sed_vol_frac_wet = None
        self.mean_sed_vol_frac_dry = None
        self.mean_sed_vol_frac_wet = None
        self.median_sed_vol_frac_dry = None
        self.median_sed_vol_frac_wet = None
        self.mean_crust_vol_frac_dry = None
        self.mean_crust_vol_frac_wet = None
        self.median_crust_vol_frac_dry = None
        self.median_crust_vol_frac_wet = None

        self.mean_sand_vol_frac_dry = None
        self.mean_sand_vol_frac_wet = None
        self.median_sand_vol_frac_dry = None
        self.median_sand_vol_frac_wet = None

        self.station_name = 'El_Bour'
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
            'mean_paved_sed_vol_frac_dry': {
                'dims': ('nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': '%',
                    'instrument': 'Laser diffractometer with the Scirocco',
                    'long_name': "Mean volume fraction of paved sediment random samples taken in the main site during the FRAGMENT field campaign in Morocco in 2019 using the minimally dispersed technique",
                },
                'val': self.mean_paved_sed_vol_frac_dry,
            },
            'mean_paved_sed_vol_frac_wet': {
                'dims': ('nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': '%',
                    'instrument': 'Laser diffractometer with the Malvern Mastersizer 2000 Hydro G',
                    'long_name': "Mean volume fraction of paved sediment random samples taken in the main site during the FRAGMENT field campaign in Morocco in 2019 using the fully dispersed technique",
                },
                'val': self.mean_paved_sed_vol_frac_wet,
            },
            'median_paved_sed_vol_frac_dry': {
                'dims': ('nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': '%',
                    'instrument': 'Laser diffractometer with the Scirocco',
                    'long_name': "Median volume fraction of paved sediment random samples taken in the main site during the FRAGMENT field campaign in Morocco in 2019 using the minimally dispersed technique",
                },
                'val': self.median_paved_sed_vol_frac_dry,
            },
            'median_paved_sed_vol_frac_wet': {
                'dims': ('nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': '%',
                    'instrument': 'Laser diffractometer with the Malvern Mastersizer 2000 Hydro G',
                    'long_name': "Median volume fraction of paved sediment random samples taken in the main site during the FRAGMENT field campaign in Morocco in 2019 using the fully dispersed technique",
                },
                'val': self.median_paved_sed_vol_frac_wet,
            },
            'mean_crust_vol_frac_dry': {
                'dims': ('nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': '%',
                    'instrument': 'Laser diffractometer with the Scirocco',
                    'long_name': "Mean volume fraction of crust samples taken in the main site during the FRAGMENT field campaign in Morocco in 2019 using the minimally dispersed technique",
                },
                'val': self.mean_crust_vol_frac_dry,
            },
            'mean_crust_vol_frac_wet': {
                'dims': ('nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': '%',
                    'instrument': 'Laser diffractometer with the Malvern Mastersizer 2000 Hydro G',
                    'long_name': "Mean volume fraction of crust samples taken in the main site during the FRAGMENT field campaign in Morocco in 2019 using the fully dispersed technique",
                },
                'val': self.mean_crust_vol_frac_wet,
            },
            'median_crust_vol_frac_dry': {
                'dims': ('nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': '%',
                    'instrument': 'Laser diffractometer with the Scirocco',
                    'long_name': "Median volume fraction of crust samples taken in the main site during the FRAGMENT field campaign in Morocco in 2019 using the minimally dispersed technique",
                },
                'val': self.median_crust_vol_frac_dry,
            },
            'median_crust_vol_frac_wet': {
                'dims': ('nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': '%',
                    'instrument': 'Laser diffractometer with the Malvern Mastersizer 2000 Hydro G',
                    'long_name': "Median volume fraction of crust samples taken in the main site during the FRAGMENT field campaign in Morocco in 2019 using the fully dispersed technique",
                },
                'val': self.median_crust_vol_frac_wet,
            },
            'mean_sand_vol_frac_dry': {
                'dims': ('nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': '%',
                    'instrument': 'Laser diffractometer with the Scirocco',
                    'long_name': "Mean volume fraction of sand dune samples taken in the main site during the FRAGMENT field campaign in Morocco in 2019 using the minimally dispersed technique",
                },
                'val': self.mean_sand_vol_frac_dry,
            },
            'mean_sand_vol_frac_wet': {
                'dims': ('nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': '%',
                    'instrument': 'Laser diffractometer with the Malvern Mastersizer 2000 Hydro G',
                    'long_name': "Mean volume fraction of sand dune samples taken in the main site during the FRAGMENT field campaign in Morocco in 2019 using the fully dispersed technique",
                },
                'val': self.mean_sand_vol_frac_wet,
            },
            'median_sand_vol_frac_dry': {
                'dims': ('nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': '%',
                    'instrument': 'Laser diffractometer with the Scirocco',
                    'long_name': "Median volume fraction of sand dune samples taken in the main site during the FRAGMENT field campaign in Morocco in 2019 using the minimally dispersed technique",
                },
                'val': self.median_sand_vol_frac_dry,
            },
            'median_sand_vol_frac_wet': {
                'dims': ('nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': '%',
                    'instrument': 'Laser diffractometer with the Malvern Mastersizer 2000 Hydro G',
                    'long_name': "Median volume fraction of sand dune samples taken in the main site during the FRAGMENT field campaign in Morocco in 2019 using the fully dispersed technique",
                },
                'val': self.median_sand_vol_frac_wet,
            },
            'mean_sed_vol_frac_dry': {
                'dims': ('nb_size_intervals'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': '%',
                    'instrument': 'Laser diffractometer with the Scirocco',
                    'long_name': "Mean volume fraction of sediment random samples taken in the main site during the FRAGMENT field campaign in Morocco in 2019 using the minimally dispersed technique",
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
                    'long_name': "Mean volume fraction of sediment random samples taken in the main site during the FRAGMENT field campaign in Morocco in 2019 using the fully dispersed technique",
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
                    'long_name': "Median volume fraction of sediment random samples taken in the main site during the FRAGMENT field campaign in Morocco in 2019 using the minimally dispersed technique",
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
                    'long_name': "Median volume fraction of sediment random samples taken in the main site during the FRAGMENT field campaign in Morocco in 2019 using the fully dispersed technique",
                },
                'val': self.median_sed_vol_frac_wet,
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

        if (ncvar == 'mean_paved_sed_vol_frac_dry'):
            # output file name
            fname = os.path.join(outdir, "%s.nc" % ('paved_sed_vol_fract'))
        elif (ncvar == 'mean_crust_vol_frac_dry'):
            # output file name
            fname = os.path.join(outdir, "%s.nc" % ('crust_vol_fract'))
        elif (ncvar == 'mean_sand_vol_frac_dry'):
            # output file name
            fname = os.path.join(outdir, "%s.nc" % ('sand_vol_fract'))
        elif (ncvar == 'mean_sed_vol_frac_dry'):
            # output file name
            fname = os.path.join(outdir, "%s.nc" % ('sed_vol_fract'))

        fout = nc(fname, 'w')
        print(fname)

        #First, we create the dimensions of our netcdf file using createDimension method.
        #These dimensions must agree with cm_vars[varname]['dims'] if not there will be a problem later
        for dim in nc_dims:
            print("Creating dimension '%s' with size '%s' ..." % (dim, nc_dims[dim]))
            fout.createDimension(dim, nc_dims[dim])

        global_attributes = {
            'source': "Measurements conducted during FRAGMENT field campaign in Morocco 2019; Data analyzed in the lab by Adolfo González Romero (adolfogonzalezromero@gmail.com) and netcdf files created by Cristina González Flórez (crisgf95@yahoo.es)",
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

        if (ncvar == 'mean_paved_sed_vol_frac_dry'): #this is to save all the meteo parameters in the same file
            paved_vars = list(nc_vars.keys())[0:4]
            for var_paved in paved_vars:
                # Now we record the desirable variable in the netcdf
                var = fout.createVariable(var_paved, nc_vars[var_paved]['dtype'], nc_vars[var_paved]['dims'],
                                          zlib=True, fill_value=self.fillval)
                # set a bunch of netCDF dataset  or group attributes at once using a python dictionary
                var.setncatts(nc_vars[var_paved]['attrs'])
                tmp = nc_vars[var_paved]['val']
                print("Setting variable %s (shape %s) with shape %s from tmp with shape %s" % \
                      (var_paved, var.shape, tmp[~tmp.mask].shape, tmp.shape))
                var[:] = tmp  # nc_vars[ncvar]['val']
            fout.close()

        elif (ncvar == 'mean_crust_vol_frac_dry'): #this is to save all the meteo parameters in the same file
            crust_vars = list(nc_vars.keys())[4:8]
            for var_crust in crust_vars:
                # Now we record the desirable variable in the netcdf
                var = fout.createVariable(var_crust, nc_vars[var_crust]['dtype'], nc_vars[var_crust]['dims'],
                                          zlib=True, fill_value=self.fillval)
                # set a bunch of netCDF dataset  or group attributes at once using a python dictionary
                var.setncatts(nc_vars[var_crust]['attrs'])
                tmp = nc_vars[var_crust]['val']
                print("Setting variable %s (shape %s) with shape %s from tmp with shape %s" % \
                      (var_crust, var.shape, tmp[~tmp.mask].shape, tmp.shape))
                var[:] = tmp  # nc_vars[ncvar]['val']
            fout.close()

        elif (ncvar == 'mean_sand_vol_frac_dry'): #this is to save all the meteo parameters in the same file
            sand_vars = list(nc_vars.keys())[8:12]
            for var_sand in sand_vars:
                # Now we record the desirable variable in the netcdf
                var = fout.createVariable(var_sand, nc_vars[var_sand]['dtype'], nc_vars[var_sand]['dims'],
                                          zlib=True, fill_value=self.fillval)
                # set a bunch of netCDF dataset  or group attributes at once using a python dictionary
                var.setncatts(nc_vars[var_sand]['attrs'])
                tmp = nc_vars[var_sand]['val']
                print("Setting variable %s (shape %s) with shape %s from tmp with shape %s" % \
                      (var_sand, var.shape, tmp[~tmp.mask].shape, tmp.shape))
                var[:] = tmp  # nc_vars[ncvar]['val']
            fout.close()
        elif (ncvar == 'mean_sed_vol_frac_dry'): #this is to save all the meteo parameters in the same file
            sed_vars = list(nc_vars.keys())[12:16]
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

    def retrieve_stations(self, ncvar, st_file=None):
        """ Read txt file and load coords """

        inp_file = st_file or self.st_file
        print("Station file:", inp_file)

        all_stations = pd.read_excel(inp_file)
        self.lon = all_stations.xcoord[12]
        self.lat = all_stations.ycoord[12]


    def write_netcdf(self):
        """ Write NetCDF4 zipped files according to department standards plus CF-1.6 """
        #We specify the path of the folder where we save the files
        outdir = os.path.join(self.out_dir, 'soil_psds')
        if not os.path.exists(outdir):
            os.makedirs(outdir)

        #Variables of the netcdf are specified at the beginning inside _nc_vars()
        #All the netcdf files are in: /esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES/lev1a and inside this folder we create one folder per instrument
        for ncvar in self._nc_vars():
            if (ncvar == 'mean_paved_sed_vol_frac_wet' or ncvar == 'median_paved_sed_vol_frac_dry' or ncvar == 'median_paved_sed_vol_frac_wet' or ncvar == 'mean_crust_vol_frac_wet' or ncvar == 'median_crust_vol_frac_dry' or ncvar == 'median_crust_vol_frac_wet'or ncvar == 'mean_sand_vol_frac_wet' or ncvar == 'median_sand_vol_frac_dry' or ncvar == 'median_sand_vol_frac_wet' or ncvar == 'mean_sed_vol_frac_wet' or ncvar == 'median_sed_vol_frac_dry' or ncvar == 'median_sed_vol_frac_wet'):
                continue
            #ncvar are declared in _nc_vars
            self.retrieve_stations(ncvar,st_file=self.st_file)
            self.write_subperiod_var(ncvar, outdir)

    def load_soil_data(self):
        path = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/data_soil_PSD_Adolfo/PSD_dry_morocco.xlsx'
        data_soil_PSD_dry_dlogd_m = pd.read_excel(path)
        diams = list(data_soil_PSD_dry_dlogd_m.columns[7:])
        diams_min = diams

        diams = list(data_soil_PSD_dry_dlogd_m.columns[7:])
        diams_max = diams[1:]
        diams_max.insert(len(diams_max), 2000)

        diameterss = pd.DataFrame({'diam_min': diams_min, 'diam_max': diams_max})
        diameterss['diam_mean'] = np.sqrt(diameterss.diam_min * diameterss.diam_max)

        dlogd = [(math.log10(diameterss.diam_max.iloc[idx] * pow(10, -6)) - math.log10(
            diameterss.diam_min.iloc[idx] * pow(10, -6)))
                 for idx in range(len(diameterss))]

        data_soil_PSD_dry_dlogd_m.drop(columns=['code', 'Unnamed: 6'], inplace=True)
        labels_cols = ['Bin' + str(x) for x in range(len(diameterss))]
        data_soil_PSD_dry_dlogd_m.rename(columns=dict(zip(data_soil_PSD_dry_dlogd_m.columns[5:], labels_cols)),
                                         inplace=True)

        crust_dry_m = (data_soil_PSD_dry_dlogd_m[
            (data_soil_PSD_dry_dlogd_m.location == "L'BOUR") & (data_soil_PSD_dry_dlogd_m.type == 'CRUST')]).iloc[:, 5:] * dlogd
        paved_sed_dry_m = (data_soil_PSD_dry_dlogd_m[
            (data_soil_PSD_dry_dlogd_m.location == "L'BOUR") & (data_soil_PSD_dry_dlogd_m.type == 'SED SURF') & (data_soil_PSD_dry_dlogd_m.Sample >48)]).iloc[:, 5:] * dlogd
        sed_dry_m = (data_soil_PSD_dry_dlogd_m[
            (data_soil_PSD_dry_dlogd_m.location == "L'BOUR") & (data_soil_PSD_dry_dlogd_m.type == 'SED') & (
                        data_soil_PSD_dry_dlogd_m.Sample > 48)]).iloc[:, 5:] * dlogd
        sand_dry_m = (data_soil_PSD_dry_dlogd_m[
            (data_soil_PSD_dry_dlogd_m.location == "L'BOUR") & (data_soil_PSD_dry_dlogd_m.type == 'SAND')]).iloc[:, 5:] * dlogd

        path = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/data_soil_PSD_Adolfo/PSD_wet_morocco.xlsx'
        data_soil_PSD_wet_dlogd_m = pd.read_excel(path)
        diams = list(data_soil_PSD_wet_dlogd_m.columns[7:])
        diams_min = diams

        diams = list(data_soil_PSD_wet_dlogd_m.columns[7:])
        diams_max = diams[1:]
        diams_max.insert(len(diams_max), 2000)

        diameterss = pd.DataFrame({'diam_min': diams_min, 'diam_max': diams_max})
        diameterss['diam_mean'] = np.sqrt(diameterss.diam_min * diameterss.diam_max)

        dlogd = [(math.log10(diameterss.diam_max.iloc[idx] * pow(10, -6)) - math.log10(
            diameterss.diam_min.iloc[idx] * pow(10, -6)))
                 for idx in range(len(diameterss))]

        data_soil_PSD_wet_dlogd_m.drop(columns=['code', 'Unnamed: 6'], inplace=True)
        labels_cols = ['Bin' + str(x) for x in range(len(diameterss))]
        data_soil_PSD_wet_dlogd_m.rename(columns=dict(zip(data_soil_PSD_wet_dlogd_m.columns[5:], labels_cols)),
                                         inplace=True)

        crust_wet_m = (data_soil_PSD_wet_dlogd_m[
            (data_soil_PSD_wet_dlogd_m.location == "L'BOUR") & (data_soil_PSD_wet_dlogd_m.type == 'CRUST')]).iloc[:, 5:] * dlogd
        paved_sed_wet_m = (data_soil_PSD_wet_dlogd_m[
            (data_soil_PSD_wet_dlogd_m.location == "L'BOUR") & (data_soil_PSD_wet_dlogd_m.type == 'SED SURF')& (data_soil_PSD_wet_dlogd_m.Sample >48)]).iloc[:, 5:] * dlogd
        sed_wet_m = (data_soil_PSD_wet_dlogd_m[
            (data_soil_PSD_wet_dlogd_m.location == "L'BOUR") & (data_soil_PSD_wet_dlogd_m.type == 'SED') & (
                        data_soil_PSD_wet_dlogd_m.Sample > 48)]).iloc[:, 5:] * dlogd
        sand_wet_m = (data_soil_PSD_wet_dlogd_m[
            (data_soil_PSD_wet_dlogd_m.location == "L'BOUR") & (data_soil_PSD_wet_dlogd_m.type == 'SAND')]).iloc[:, 5:] * dlogd

        return diameterss,paved_sed_dry_m,paved_sed_wet_m,crust_dry_m,crust_wet_m,sand_dry_m,sand_wet_m,sed_dry_m,sed_wet_m

    def retrieve_soil_psds_level2data(self):
        """ This function calls the functions defined above, assign values to the netcdf variables and creating netcdf files """

        diameterss,paved_sed_dry_m,paved_sed_wet_m,crust_dry_m,crust_wet_m,sand_dry_m,sand_wet_m,sed_dry_m,sed_wet_m = self.load_soil_data()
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

        paved_sed_dry_m_mean = (paved_sed_dry_m.iloc[:,:].mean())
        paved_sed_wet_m_mean = (paved_sed_wet_m.iloc[:,:].mean())
        sed_dry_m_mean = (sed_dry_m.iloc[:,:].mean())
        sed_wet_m_mean = (sed_wet_m.iloc[:,:].mean())
        crust_dry_m_mean = (crust_dry_m.iloc[:,:].mean())
        crust_wet_m_mean = (crust_wet_m.iloc[:,:].mean())
        sand_dry_m_mean = (sand_dry_m.iloc[:,:].mean())
        sand_wet_m_mean = (sand_wet_m.iloc[:,:].mean())

        paved_sed_dry_m_median = (paved_sed_dry_m.iloc[:,:].median())
        paved_sed_wet_m_median = (paved_sed_wet_m.iloc[:,:].median())
        sed_dry_m_median = (sed_dry_m.iloc[:,:].median())
        sed_wet_m_median = (sed_wet_m.iloc[:,:].median())
        crust_dry_m_median = (crust_dry_m.iloc[:,:].median())
        crust_wet_m_median = (crust_wet_m.iloc[:,:].median())
        sand_dry_m_median = (sand_dry_m.iloc[:,:].median())
        sand_wet_m_median = (sand_wet_m.iloc[:,:].median())

        #We renormalize the mean and median so the sum is 100
        paved_sed_dry_m_mean_renorm = ((paved_sed_dry_m_mean/paved_sed_dry_m_mean.sum())*100).to_numpy()
        paved_sed_wet_m_mean_renorm = ((paved_sed_wet_m_mean/paved_sed_wet_m_mean.sum())*100).to_numpy()
        sed_dry_m_mean_renorm = ((sed_dry_m_mean / sed_dry_m_mean.sum()) * 100).to_numpy()
        sed_wet_m_mean_renorm = ((sed_wet_m_mean / sed_wet_m_mean.sum()) * 100).to_numpy()
        crust_dry_m_mean_renorm = ((crust_dry_m_mean/crust_dry_m_mean.sum())*100).to_numpy()
        crust_wet_m_mean_renorm = ((crust_wet_m_mean/crust_wet_m_mean.sum())*100).to_numpy()
        sand_dry_m_mean_renorm = ((sand_dry_m_mean/sand_dry_m_mean.sum())*100).to_numpy()
        sand_wet_m_mean_renorm = ((sand_wet_m_mean/sand_wet_m_mean.sum())*100).to_numpy()

        paved_sed_dry_m_median_renorm = ((paved_sed_dry_m_median/paved_sed_dry_m_median.sum())*100).to_numpy()
        paved_sed_wet_m_median_renorm = ((paved_sed_wet_m_median/paved_sed_wet_m_median.sum())*100).to_numpy()
        sed_dry_m_median_renorm = ((sed_dry_m_median/sed_dry_m_median.sum())*100).to_numpy()
        sed_wet_m_median_renorm = ((sed_wet_m_median/sed_wet_m_median.sum())*100).to_numpy()
        crust_dry_m_median_renorm = ((crust_dry_m_median/crust_dry_m_median.sum())*100).to_numpy()
        crust_wet_m_median_renorm = ((crust_wet_m_median/crust_wet_m_median.sum())*100).to_numpy()
        sand_dry_m_median_renorm = ((sand_dry_m_median/sand_dry_m_median.sum())*100).to_numpy()
        sand_wet_m_median_renorm = ((sand_wet_m_median/sand_wet_m_median.sum())*100).to_numpy()

        print("Setting variables ...")
        #We put a mask to differentiate nan values
        self.nb_size_intervals = paved_sed_dry_m.shape[1]
        self.mean_paved_sed_vol_frac_dry = np.ma.masked_where(np.isnan(paved_sed_dry_m_mean_renorm), paved_sed_dry_m_mean_renorm)
        self.mean_paved_sed_vol_frac_wet = np.ma.masked_where(np.isnan(paved_sed_wet_m_mean_renorm), paved_sed_wet_m_mean_renorm)
        self.median_paved_sed_vol_frac_dry = np.ma.masked_where(np.isnan(paved_sed_dry_m_median_renorm), paved_sed_dry_m_median_renorm)
        self.median_paved_sed_vol_frac_wet = np.ma.masked_where(np.isnan(paved_sed_wet_m_median_renorm), paved_sed_wet_m_median_renorm)

        self.mean_sed_vol_frac_dry = np.ma.masked_where(np.isnan(sed_dry_m_mean_renorm), sed_dry_m_mean_renorm)
        self.mean_sed_vol_frac_wet = np.ma.masked_where(np.isnan(sed_wet_m_mean_renorm), sed_wet_m_mean_renorm)
        self.median_sed_vol_frac_dry = np.ma.masked_where(np.isnan(sed_dry_m_median_renorm), sed_dry_m_median_renorm)
        self.median_sed_vol_frac_wet = np.ma.masked_where(np.isnan(sed_wet_m_median_renorm), sed_wet_m_median_renorm)

        self.mean_sand_vol_frac_dry = np.ma.masked_where(np.isnan(sand_dry_m_mean_renorm),
                                                              sand_dry_m_mean_renorm)
        self.mean_sand_vol_frac_wet = np.ma.masked_where(np.isnan(sand_wet_m_mean_renorm),
                                                              sand_wet_m_mean_renorm)
        self.median_sand_vol_frac_dry = np.ma.masked_where(np.isnan(sand_dry_m_median_renorm),
                                                                sand_dry_m_median_renorm)
        self.median_sand_vol_frac_wet = np.ma.masked_where(np.isnan(sand_wet_m_median_renorm),
                                                                sand_wet_m_median_renorm)

        self.mean_crust_vol_frac_dry = np.ma.masked_where(np.isnan(crust_dry_m_mean_renorm), crust_dry_m_mean_renorm)
        self.mean_crust_vol_frac_wet = np.ma.masked_where(np.isnan(crust_wet_m_mean_renorm), crust_wet_m_mean_renorm)
        self.median_crust_vol_frac_dry = np.ma.masked_where(np.isnan(crust_dry_m_median_renorm), crust_dry_m_median_renorm)
        self.median_crust_vol_frac_wet = np.ma.masked_where(np.isnan(crust_wet_m_median_renorm), crust_wet_m_median_renorm)

        print(self.mean_paved_sed_vol_frac_dry.shape)
        self.write_netcdf()

if __name__ == "__main__":
    x = soil_psds_level2()
    x.retrieve_soil_psds_level2data()

