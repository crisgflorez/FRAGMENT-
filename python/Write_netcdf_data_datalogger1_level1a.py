import pandas as pd
import numpy as np
import netCDF4 as nc4
from netCDF4 import Dataset as nc
from io import StringIO
from datetime import datetime
import os.path
from glob import glob

    def __init__(self, curdate=None, frequency='3H'):
        """ Initialize variables """
        self.curdate = curdate or [(pd.datetime.now()-pd.Timedelta(days=1)).strftime("%Y%m%d")]
        self.inp_tpl = '/esarchive/obs/nasa-aeronet/directsun_v3-lev15/original_files/%s.html'
        self.frequency = frequency
        if self.frequency == '3H':
            self.out_dir = '/esarchive/obs/nasa-aeronet/directsun_v3-lev15/3hourly'
        elif self.frequency == '1H':
            self.out_dir = '/esarchive/obs/nasa-aeronet/directsun_v3-lev15/hourly'
        self.st_file = '/esarchive/obs/nasa-aeronet/directsun_v3-lev15/' + \
            'scripts/aeronet_locations_v3.txt'
        self.st_lons = 'Longitude(decimal_degrees)'
        self.st_lats = 'Latitude(decimal_degrees)'
        self.st_alts = 'Elevation(meters)'
        self.columns = ["AERONET_Site", "Date(dd:mm:yyyy)", "Time(hh:mm:ss)",
                        "AOD_440nm", "AOD_675nm", "AOD_870nm",
                        "440-870_Angstrom_Exponent"]
        self.dt_cols = ["Date(dd:mm:yyyy)", "Time(hh:mm:ss)"]
        self.aod_var = 'AOD_550nm'
        self.arm_var = '440-870_Angstrom_Exponent'
        self.station = None
        self.fillval = -9999.
        self.ae440_870aero = None
        self.od550aero = None
        self.lon = None
        self.lat = None
        self.alt = None
        self.time = None
        self.ndata = None
        self.station_name = None
        self.timesteps = pd.date_range('%s 00:00' % self.curdate[0],
                                       '%s 23:00' % self.curdate[-1],
                                       freq=self.frequency)
        self.base = -(float(self.frequency[:-1])/2)
        self.period = self.frequency[-1]
        self.loffset = "{}{}".format(abs(self.base), self.period)
        self.t_steps = len(self.timesteps)


    def _nc_dims(self):
        return {
            'time': None,
            'station': self.station,
            'strlen': 80,
        }


    def _nc_vars(self):
        return {
            'ae440-870aero': {
                'dims': ('time', 'station'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': '-',
                    'long_name': "angstrom exponent",
                },
                'val': self.ae440_870aero,
            },
            'od550aero': {
                'dims': ('time', 'station'),
                'dtype': 'f',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': '-',
                    'long_name': "aerosol optical depth at 550nm",
                },
                'val': self.od550aero,
            },
        }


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
            'altitude': {
                'dims': ('station',),
                'dtype': 'f',
                'attrs': {
                    'standard_name': "altitude",
                    'units': "meters",
                },
                'val': self.alt,
            },
            'time': {
                'dims': ('time',),
                'dtype': 'f',
                'attrs': {
                    'units': "hours since %s",
                },
                'val': self.time,
            },
        }


    def _cm_vars(self):
        return {
            'ndata': {
                'dims': ('time', 'station'),
                'dtype': 'i',
                'attrs': {
                    'missing_value': self.fillval,
                    'units': '-',
                    'long_name': "number of observations used to calculate the value",
                },
                'val': self.ndata,
            },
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


    def _var_calc(self, dataframe):
        """ AOD 550nm calculation """
        # validity filters
        # print(dataframe.columns)
        dataframe.loc[(dataframe['AOD_440nm'] < 0.) &
                      (dataframe['AOD_675nm'] < 0.) &
                      (dataframe['AOD_870nm'] < 0.) &
                      (dataframe[self.arm_var] < 0.)] = np.nan
        # drop row with nan or with aod < -0.001
#        dataframe = dataframe[dataframe>=-0.001].dropna()

        # retrieve AODs and AE
        aod_440 = dataframe['AOD_440nm']
        aod_675 = dataframe['AOD_675nm']
        aod_870 = dataframe['AOD_870nm']
        arm_440_870 = dataframe[self.arm_var]

        # calc AOD550nm
        dataframe[self.aod_var] = (1.0/3) * (
            aod_440*((440.0/550)**arm_440_870) +
            aod_675*((675.0/550)**arm_440_870) +
            aod_870*((870.0/550)**arm_440_870)
            )
        dataframe = dataframe[[self.aod_var, self.arm_var]].\
                resample(self.frequency,
                         base=self.base,
                         loffset=self.loffset).apply(['mean', 'count'])

        return dataframe.reindex(self.timesteps)


    def _ex_var_calc(self, dataframe, curdate=None):
        """ AOD 550nm calculation """
        curdate = curdate or self.curdate
        aod_440 = dataframe['AOD_440nm']['mean']
        aod_675 = dataframe['AOD_675nm']['mean']
        aod_870 = dataframe['AOD_870nm']['mean']
        #arm_440_870 = dataframe[self.arm_var]['mean']
        arm_440_870 = -np.log(aod_440/aod_870)/np.log(440./870.)
        dataframe[self.arm_var] = arm_440_870
        dataframe[self.aod_var] = 1.0/3 * (
            aod_440*((440.0/550)**arm_440_870) +
            aod_675*((675.0/550)**arm_440_870) +
            aod_870*((870.0/550)**arm_440_870)
            )
        return dataframe.reindex(self.timesteps)


    def write_monthly_var(self, mon, ncvar, outdir):
        """ Write NetCDF4 zipped files according to standards """

        nc_dims = self._nc_dims()
        nc_vars = self._nc_vars()
        cm_vars = self._cm_vars()
        cm_vars.update(self._st_vars())

        # set the first day of following month
        mon1 = (pd.datetime.strptime(mon, '%Y%m') + pd.Timedelta(days=31)).strftime('%Y%m')

        # monthly timesteps
        m_timesteps = pd.date_range(mon+'01', mon1+'01', freq=self.frequency)[:-1]

        # indices of the seletect month timesteps to apply to all variables
        # slices according data timesteps
        ts_slices = self.timesteps.slice_indexer(m_timesteps[0], m_timesteps[-1])
        # slices according monthly timesteps
        mts_slices = m_timesteps.slice_indexer(self.timesteps[0], self.timesteps[-1])

        # modify variables and attributes related to time
#        print("NCDIMS BEFORE ****", nc_dims, "****")
#        print("CMVARS BEFORE ****", cm_vars, "****")
#        print("NCVARS BEFORE ****", nc_vars[ncvar]['val'].shape, "****")

        nc_dims['time'] = m_timesteps.size
        cm_vars['time']['val'] = np.arange(nc_dims['time'])*float(self.frequency[:-1])
        cm_vars['time']['attrs']['units'] = cm_vars['time']['attrs']['units']\
                % m_timesteps[0].strftime('%Y-%m-%d %H:%M:%S')

        init_ndata = np.ma.masked_array(np.ones((nc_dims['time'], nc_dims['station']))*np.nan)
        init_ndata[mts_slices, :] = cm_vars['ndata']['val'][ts_slices, :]
        cm_vars['ndata']['val'] = np.ma.masked_where(np.isnan(init_ndata), init_ndata)

        init_ncvar = np.ma.masked_array(np.ones((nc_dims['time'], nc_dims['station']))*np.nan)
        init_ncvar[mts_slices, :] = nc_vars[ncvar]['val'][ts_slices, :]
        nc_vars[ncvar]['val'] = np.ma.masked_where(np.isnan(init_ncvar), init_ncvar)

#        print("NCDIMS AFTER  ****", nc_dims, "****")
#        print("CMVARS AFTER  ****", cm_vars, "****")
#        print("NCVARS AFTER  ****", nc_vars[ncvar]['val'].shape, "****")

        # output file name
        fname = os.path.join(outdir, "%s_%s.nc" % (ncvar, mon))

        # manage if dataset already exists
        if not os.path.exists(fname):
            # only if a new dataset is created we need to set dimensions
            # and variables
            fout = nc(fname, 'w')

            for dim in nc_dims:
                print("Creating dimension '%s' with size '%s' ..." % (dim, nc_dims[dim]))
                fout.createDimension(dim, nc_dims[dim])

            for varname in cm_vars:
                print("Creating variable '%s' with dims '%s' ..." % (varname,
                                                                     cm_vars[varname]['dims']))
                if cm_vars[varname]['dtype'] == 'c':
                    print("****", varname, cm_vars[varname]['val'].shape, "****")
                    var = fout.createVariable(varname, cm_vars[varname]['dtype'],
                                              cm_vars[varname]['dims'], zlib=True)
                    var.setncatts(cm_vars[varname]['attrs'])
                    var[:] = \
                        nc4.stringtochar(np.array([v.encode('ascii', 'ignore')
                                                   for v in cm_vars[varname]['val']]).\
                                                   astype('S%s' % str(nc_dims['strlen'])))
                elif varname in self._st_vars():
                    print("----", varname, cm_vars[varname]['val'].shape, "----")
                    var = fout.createVariable(varname, cm_vars[varname]['dtype'],
                                              cm_vars[varname]['dims'], zlib=True)
                    var.setncatts(cm_vars[varname]['attrs'])
                    var[:] = cm_vars[varname]['val']
                else:
                    print("++++", varname, cm_vars[varname]['val'].shape,
                          cm_vars[varname]['dims'], "++++")
                    var = fout.createVariable(varname, cm_vars[varname]['dtype'],
                                              cm_vars[varname]['dims'], zlib=True,
                                              fill_value=self.fillval)
                    var.setncatts(cm_vars[varname]['attrs'])
                    var[:] = cm_vars[varname]['val']
                    print("::::", var[:].shape, "::::")

            var = fout.createVariable(ncvar, nc_vars[ncvar]['dtype'], nc_vars[ncvar]['dims'],
                                      zlib=True, fill_value=self.fillval)
            var.setncatts(nc_vars[ncvar]['attrs'])
            tmp = nc_vars[ncvar]['val']
            print("Setting variable %s (shape %s) with shape %s from tmp with shape %s" % \
                (ncvar, var.shape, tmp[~tmp.mask].shape, tmp.shape))
            var[:] = tmp #nc_vars[ncvar]['val']
            fout.close()
        else:
            # if the dataset already exists we need only to get the needed
            # variable
            tmp = nc_vars[ncvar]['val']
            if tmp[~tmp.mask].shape[0] != 0:
                fout = nc(fname, 'r+')
                fout.set_auto_mask(True)
                if ncvar in fout.variables:
                    var = fout.variables[ncvar][:].copy()
                    var = np.ma.masked_where(np.isnan(var), var)
                    print("Updating variable %s (shape %s) with shape %s from tmp with shape %s" % \
                        (ncvar, var.shape, tmp[~tmp.mask].shape, tmp.shape))
                    print("BEFORE", var[:][~tmp.mask][:10])
                    var.mask[~tmp.mask] = False
                    var[~tmp.mask] = tmp[~tmp.mask]
                    fout.variables[ncvar][:] = var.copy()
                    print("AFTER", var[:][~tmp.mask][:10])
                else:
                    var = fout.createVariable(ncvar, nc_vars[ncvar]['dtype'], nc_vars[ncvar]['dims'],
                                              zlib=True, fill_value=self.fillval)
                    var.setncatts(nc_vars[ncvar]['attrs'])
                    tmp = nc_vars[ncvar]['val']
                    print("Setting variable %s (shape %s) with shape %s from tmp with shape %s" % \
                        (ncvar, var.shape, tmp[~tmp.mask].shape, tmp.shape))
                    var[:] = tmp #nc_vars[ncvar]['val']
                fout.close()
