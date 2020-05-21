import pandas as pd
import numpy as np
import netCDF4 as nc4
from netCDF4 import Dataset as nc
from io import StringIO
from datetime import datetime
import os.path
from glob import glob


class FormatAERONETv3(object):
    """ Class to format Aeronet Darksun v3 lev15 """

    def __init__(self, curdate=None, frequency='3H'):
        """ Initialize variables """
        self.curdate = curdate or [(pd.datetime.now()-pd.Timedelta(days=1)).strftime("%Y%m%d")]
        #if curdate == None:
        #    curdate = [(pd.datetime.now()-pd.Timedelta(days=1)).strftime("%Y%m%d")]
        self.inp_tpl = '/esarchive/obs/nasa-aeronet/directsun_v3-lev15/original_files/%s.html'
        self.frequency = frequency
        self.out_dir = '/esarchive/scratch/cgonzal6/FRAGMENT_MOROCCO/NETCDF_FILES'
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

        # datetime indices of the selected month in timesteps that covers the whole period
        # slices according data timesteps
        ts_slices = self.timesteps.slice_indexer(m_timesteps[0], m_timesteps[-1])
        # slices according monthly timesteps
        #indices en el mes seleccionado del punto inicio y final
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


    def write_netcdf(self, curdate=None):
        """ Write NetCDF4 zipped files according to department standards plus CF-1.6 """

        curdate = curdate or self.curdate
        #curdate is specified outside
        # FIXME print one file per period specified (hardcoded: monthly)
        if (len(curdate) == 1) or (curdate[0][:6] == curdate[-1][:6]):
            # dlist = [datetime.strptime(curdate[0], "%Y%m%d"),]
            mfiles = [curdate[0][:6],]
        else:
            mfiles = list(set([dat[:6] for dat in curdate]))
            # dlist = pd.date_range(curdate[0], curdate[-1], freq='M')
        # mfiles = sorted(list(set([m.strftime("%Y%m") for m in dlist])))
        print("CURDATE", curdate, "MFILES", mfiles)

        # print one file per var
        for ncvar in self._nc_vars():
            outdir = os.path.join(self.out_dir, ncvar)
            if not os.path.exists(outdir):
                os.makedirs(outdir)

            for mon in mfiles:
                #print(mon, ncvar, outdir)
                self.write_monthly_var(mon, ncvar, outdir)


    def retrieve_stations(self, st_file=None):
        """ Read txt file and load coords, to be called after the AERONET """

        inp_file = st_file or self.st_file
        print("Station file:", inp_file)

        all_stations = pd.read_csv(inp_file, skiprows=1, header=0, index_col=0)
        self.lon = all_stations[self.st_lons].values
        self.lat = all_stations[self.st_lats].values
        self.alt = all_stations[self.st_alts].values
        self.station_name = all_stations.index.values
        self.station = len(self.station_name)
        #print("BEFORE", self.station)


    def get_dataframe(self, infile):
        """ Use Pandas to read csvile and move to dataframes """
        dateparse = lambda d, t: pd.datetime.strptime("%s %s" % (d, t), '%d:%m:%Y %H:%M:%S')

        if not isinstance(infile, list):
            flist = glob(infile)
        else:
            flist = infile

        dataframe_list = []

        for fname in flist:
            print('File', fname)
            with open(fname) as htmlfile:
                csvdata = StringIO(''.join(htmlfile.readlines()[7:-1]).replace('<br>', ''))

            tdf = pd.read_csv(csvdata, engine='python', header=0,
                              usecols=self.columns,
                              index_col=False,
                              parse_dates={'datetime': self.dt_cols},
                              date_parser=dateparse).set_index('datetime')

            mval = -999.
            tdf.loc[(tdf["AOD_440nm"].astype(float) == mval) |
                    (tdf["AOD_675nm"].astype(float) == mval) |
                    (tdf["AOD_870nm"].astype(float) == mval)] = np.nan

            # df.loc[((tdf['Concentration']>=99.99)&
            # (tdf['Concentration']<=99.999999))|(tdf['Concentration']>=999)|
            # (tdf['Concentration']<0),'Concentration'] = np.nan
            # tdf["AERONET_Site"] = '_'.join(os.path.basename(fname).split('_')[-2:])[:-6]

            dataframe_list.append(tdf) #[tdf[self.station].isin(self.st_tzon.keys())])

        #self.columns = ["AERONET_Site"] + self.columns
        return pd.concat(dataframe_list)


    def retrieve_aeronet_data(self, curdate=None):
        """ Read html/csv files daily downloaded from AERONET website """

        curdate = curdate or self.curdate
        #years = [y for y in xrange(int(curdate[0][:4]),int(curdate[1][:4])+1)]
        infile = [self.inp_tpl % c for c in curdate] # (curdate)
        # print("Processing file", infile)

        dataframe = self.get_dataframe(infile)
        #dataframe.to_csv('test.csv')

        # group by station
        gdataframe = dataframe.groupby(self.columns[0])
        # set station name list
        #self.station_name = sorted(gdataframe.groups.keys())
        #self.station = len(self.station_name)
        self.retrieve_stations(st_file=self.st_file)
        #for year in years:
        print("AFTER", self.station)

        dims = (self.t_steps, self.station)
        print(dims)

        # create and initialize arrays (8 timesteps x X stations)
        od550aero = np.empty(dims)
        od550aero[:] = np.nan
        ae440_870aero = np.empty(dims)
        ae440_870aero[:] = np.nan
        ndata = np.empty(dims)
        ndata[:] = np.nan

        newg = None
        #print(self.station_name, gdataframe.groups)
        for st_name in self.station_name:
            try:
                oldg = gdataframe.get_group(st_name)
                #print('Station1', st_name)
            except: continue
            #print('Station', st_name)
            station_idx = self.station_name.tolist().index(st_name)
            # calculate mean +- 1.5 hours
            # print(oldg.columns)
            newg = self._var_calc(oldg[oldg.columns[1:]].copy())
            od550aero[:, station_idx] = newg[self.aod_var]['mean'].values
            ae440_870aero[:, station_idx] = newg[self.arm_var]['mean'].values
            ndata[:, station_idx] = newg[self.aod_var]['count'].values

        if newg is not None:
            # set variables
            print("Setting variables ...")
            self.od550aero = np.ma.masked_where(np.isnan(od550aero), od550aero)
            self.ae440_870aero = np.ma.masked_where(np.isnan(ae440_870aero), ae440_870aero)
            self.ndata = np.ma.masked_where(np.isnan(ndata), ndata)
            self.time = newg.index.hour

            print(self.od550aero[~self.od550aero.mask])

            self.write_netcdf()

'''
if __name__ == "__main__":
    import sys
    if len(sys.argv) > 4:
        print("Error. Usage: %s [YYYYMMDD] [YYYYMMDD] [FREQUENCY]")
        sys.exit(1)
    if len(sys.argv) == 2:
        current_date = [sys.argv[1],] #YYYYMMDD
        frequency = '3H'
    elif len(sys.argv) == 3:
        start_date = sys.argv[1]
        end_date = sys.argv[2]
        frequency = '3H'
        current_date = [i.strftime("%Y%m%d") for i in pd.date_range(start_date, end_date)]
    elif len(sys.argv) == 4:
        start_date = sys.argv[1]
        end_date = sys.argv[2]
        frequency = sys.argv[3]
        current_date = [i.strftime("%Y%m%d") for i in pd.date_range(start_date, end_date)]
    else:
        current_date = [(pd.datetime.now() - pd.Timedelta(days=d)).strftime("%Y%m%d") for d in sorted(range(8), reverse=True)]
    cl = FormatAERONETv3(current_date, frequency)
    print("Formatting for date %s ..." % cl.curdate)
    cl.retrieve_aeronet_data()
'''