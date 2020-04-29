import pandas as pd
import readTob1
import datetime
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
import numpy as np
import scipy
import math

# Our datalogger has as a reference to the timestamp 1/1/1990 instead of 1970
dt = datetime(1990, 1, 1) - datetime(1970, 1, 1)

data_datalogger1 = pd.DataFrame()
for i in range(4, 5):
    # i=14
    dia = "%02d" % (i)
    path_dia = '/esarchive/scratch/cgonzal6/FRAGMENT/DATA MOROCCO/DATALOGGER1/201909' + dia

    for j in range(0, 14):
        hora = "%02d" % (j)
        name = path_dia + '/Tabla_1_sec_201909' + dia + '_' + hora + '00.dat'
        datalogger1 = readTob1.read(name)
        # change the name of the columns
        datalogger1.rename(columns={'SECONDS': 'Date'}, inplace=True)

        # Convert date to date time object and add the 20 years of difference
        datalogger1['Date'] = pd.to_datetime(datalogger1['Date'], unit='s') + dt
        datalogger1.set_index('Date', inplace=True)  # set column 'date' to index
        datalogger1 = datalogger1.reindex(
            pd.date_range(start=datalogger1.index[0], end=datalogger1.index[-1], freq='1s'))

        data_datalogger1 = data_datalogger1.append(datalogger1)
        datalogger1 = data_datalogger1

    for j in range(15, 24):
        hora = "%02d" % (j)
        name = path_dia + '/Tabla_1_sec_201909' + dia + '_' + hora + '00.dat'
        datalogger1 = readTob1.read(name)
        # change the name of the columns
        datalogger1.rename(columns={'SECONDS': 'Date'}, inplace=True)

        # Convert date to date time object and add the 20 years of difference
        datalogger1['Date'] = pd.to_datetime(datalogger1['Date'], unit='s') + dt
        datalogger1.set_index('Date', inplace=True)  # set column 'date' to index
        datalogger1 = datalogger1.reindex(
            pd.date_range(start=datalogger1.index[0], end=datalogger1.index[-1], freq='1s'))

        data_datalogger1 = data_datalogger1.append(datalogger1)
        datalogger1 = data_datalogger1



# Find rows with NaN
nan_rows = datalogger1[datalogger1['AirTC'].isnull()]
WS_ms_1_error = np.where(((datalogger1['WS_ms_1'] < 0) | (datalogger1['WS_ms_1'] >= 500)), 0, datalogger1['WS_ms_1'])
datalogger1['WS_ms_2'] = np.where(((datalogger1['WS_ms_2'] < 0) | (datalogger1['WS_ms_2'] >= 500)), 0, datalogger1['WS_ms_2'])
datalogger1['WS_ms_3'] = np.where(((datalogger1['WS_ms_3'] < 0) | (datalogger1['WS_ms_3'] >= 500)), 0, datalogger1['WS_ms_3'])
datalogger1['WS_ms_4'] = np.where(((datalogger1['WS_ms_4'] < 0) | (datalogger1['WS_ms_4'] >= 500)), 0, datalogger1['WS_ms_4'])
datalogger1['WS_ms_5'] = np.where(((datalogger1['WS_ms_5'] < 0) | (datalogger1['WS_ms_5'] >= 500)), 0, datalogger1['WS_ms_5'])


# Find rows with negative temperatures
datalogger1['RTD_C_1'] = np.where(datalogger1['RTD_C_1'] < 0, 0, datalogger1['RTD_C_1'])
datalogger1['RTD_C_2'] = np.where(datalogger1['RTD_C_2'] < 0, 0, datalogger1['RTD_C_2'])
datalogger1['RTD_C_3'] = np.where(datalogger1['RTD_C_3'] < 0, 0, datalogger1['RTD_C_3'])
datalogger1['RTD_C_4'] = np.where(datalogger1['RTD_C_4'] < 0, 0, datalogger1['RTD_C_4'])
datalogger1['AirTC'] = np.where(datalogger1['AirTC'] < 0, 0, datalogger1['AirTC'])
datalogger1['SR01Up'] = np.where(((datalogger1['SR01Up'] < 0) | (datalogger1['SR01Up'] > 2000)), 0, datalogger1['SR01Up'])
datalogger1['SR01Dn'] = np.where(((datalogger1['SR01Dn'] < 0) |(datalogger1['SR01Dn'] > 2000)), 0, datalogger1['SR01Dn'])
datalogger1['IR01UpCo'] = np.where(((datalogger1['IR01UpCo'] < 0) | (datalogger1['IR01UpCo'] > 2000)), 0, datalogger1['IR01UpCo'])
datalogger1['IR01DnCo'] = np.where(((datalogger1['IR01DnCo'] < 0) | (datalogger1['IR01DnCo'] > 2000)), 0, datalogger1['IR01DnCo'])
datalogger1['NR01TK'] = np.where(((datalogger1['NR01TK'] < 0) | (datalogger1['NR01TK'] > 2000)), 0, datalogger1['NR01TK'])
datalogger1['WS_ms_1'] = np.where(((datalogger1['WS_ms_1'] < 0) | (datalogger1['WS_ms_1'] >= 500)), 0, datalogger1['WS_ms_1'])
datalogger1['WS_ms_2'] = np.where(((datalogger1['WS_ms_2'] < 0) | (datalogger1['WS_ms_2'] >= 500)), 0, datalogger1['WS_ms_2'])
datalogger1['WS_ms_3'] = np.where(((datalogger1['WS_ms_3'] < 0) | (datalogger1['WS_ms_3'] >= 500)), 0, datalogger1['WS_ms_3'])
datalogger1['WS_ms_4'] = np.where(((datalogger1['WS_ms_4'] < 0) | (datalogger1['WS_ms_4'] >= 500)), 0, datalogger1['WS_ms_4'])
datalogger1['WS_ms_5'] = np.where(((datalogger1['WS_ms_5'] < 0) | (datalogger1['WS_ms_5'] >= 500)), 0, datalogger1['WS_ms_5'])
datalogger1['VW_1'] = np.where(datalogger1['VW_1'] < 0, 0, datalogger1['VW_1'])
datalogger1['VW_2'] = np.where(datalogger1['VW_2'] < 0, 0, datalogger1['VW_2'])
datalogger1['VW_3'] = np.where(datalogger1['VW_3'] < 0, 0, datalogger1['VW_3'])

i=4
j=9
k=10
l=20

dia = "%02d" % (i)
mes = "%02d" % (j)
hora = "%02d" % (k)
minuto = "%02d" % (l)
fecha = '2019-' + mes +'-' + dia + ' ' + hora + ':' + minuto

u=datalogger1.loc[fecha].WS_ms_1
D=datalogger1.loc[fecha].WindDir_1


def windvec(u=scipy.array([]), \
            D=scipy.array([])):
    '''
    Function to calculate the wind vector from time series of wind
    speed and direction.

    Parameters:
        - u: array of wind speeds [m s-1].
        - D: array of wind directions [degrees from North].

    Returns:
        - uv: Vector wind speed [m s-1].
        - Dv: Vector wind direction [degrees from North].

    Examples
    --------

        >>> u = scipy.array([[ 3.],[7.5],[2.1]])
        >>> D = scipy.array([[340],[356],[2]])
        >>> windvec(u,D)
        (4.162354202836905, array([ 353.2118882]))
        >>> uv, Dv = windvec(u,D)
        >>> uv
        4.162354202836905
        >>> Dv
        array([ 353.2118882])

    '''

    # Test input array/value


    ve = 0.0  # define east component of wind speed
    vn = 0.0  # define north component of wind speed
    D = D * math.pi / 180.0  # convert wind direction degrees to radians
    for i in range(0, len(u)):
        ve = ve + u[i] * math.sin(D[i])  # calculate sum east speed components
        vn = vn + u[i] * math.cos(D[i])  # calculate sum north speed components
    ve = - ve / len(u)  # determine average east speed component
    vn = - vn / len(u)  # determine average north speed component
    uv = math.sqrt(ve * ve + vn * vn)  # calculate wind speed vector magnitude
    # Calculate wind speed vector direction
    vdir = scipy.arctan2(ve, vn)
    vdir = vdir * 180.0 / math.pi  # Convert radians to degrees
    if vdir < 180:
        Dv = vdir + 180.0
    else:
        if vdir > 180.0:
            Dv = vdir - 180
        else:
            Dv = vdir
    return uv, Dv  # uv in m/s, Dv in dgerees from North
