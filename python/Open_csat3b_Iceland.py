import pandas as pd
import numpy as np
import struct
import os
import datetime
from datetime import datetime
from datetime import timedelta
from datetime import datetime
path_file='/home/Earth/cgonzal6/Documents/Cristina/tests_fidas/TESTS_MAY2021/'
name_file='sonic2_20210527-120000_1622116800.dat'


f= open((path_file+name_file), "rb")
a=f.seek(0,os.SEEK_END)
nlines=int(a/(4*7)) #7 est le nombre de voies
f.seek(0,os.SEEK_SET)
data_raw=struct.unpack ("f" * int(7*nlines), f.read (4 * 7 * int(nlines)))

test = np.asarray(data_raw,dtype=np.float)
csat3b=pd.DataFrame(test.reshape(7,int(nlines),order='F').copy().transpose())
csat3b.columns=['Date','u','v','w','tson','flag','index']
csat3b['Date']=(csat3b['Date']/10000000000000000)+int(name_file[23:33])
csat3b['Date'] = pd.to_datetime((csat3b['Date']),unit='s')







f = open(path_file, "rb")

ints=np.fromfile(f, dtype="f", count=-1)

# number of lines in the file
nlines=np.shape(ints)[0]/7 # size / 7 columns

csat3b=pd.DataFrame(ints.reshape(7,int(nlines),order='F').copy().transpose())
csat3b.columns=['Date','u','v','w','tson','flag','index']
dt = datetime(2021, 5, )
csat3b['Date']=(csat3b['Date']/10000000000000000)+1622116800

csat3b['Date'] = pd.to_datetime(welas.iloc[:,0], unit='s') # Convert date to date time object
#4398
#10798

csat3b = csat3b.set_index('Date', inplace=False)  # setting column 'date' as index column
csat3b.index = csat3b.index.tz_localize('UTC')







path_file='/home/Earth/cgonzal6/Documents/Cristina/tests_fidas/TESTS_MAY2021/welas1_20210527-140500.dat'
ints=np.fromfile(path_file, dtype="f", count=-1)
# number of lines in the file
nlines=np.shape(ints)[0]/72 # size / 72 columns

dt = datetime(2021, 1, 1) - datetime(1970, 1, 1)  # This is to transform the timestamp of the binary file
welas=pd.DataFrame(ints.reshape(72,int(nlines),order='F').copy().transpose())
welas.iloc[:,0] = pd.to_datetime(welas.iloc[:,0]/10000000000000000,unit='s')+ dt
welas = welas.set_index(welas.columns[0], inplace=False)


