import pandas as pd
import numpy as np
import struct
import os
import datetime
from datetime import datetime
from datetime import timedelta
from datetime import datetime
path_file='/home/Earth/cgonzal6/Documents/Cristina/tests_fidas/TESTS_MAY2021/'
name_file='welas1_20210527-140500.dat'

f= open((path_file+name_file), "rb")
a=f.seek(0,os.SEEK_END)
nlines=int(a/(4*72))
f.seek(0,os.SEEK_SET)
data_raw=struct.unpack ("f" * int(72*nlines), f.read (4 * 72 * int(nlines)))

test = np.asarray(data_raw,dtype=np.float)
welas=pd.DataFrame(test.reshape(72,int(nlines),order='F').copy().transpose())
dt = datetime(2021, 5, 27,14,5)- datetime(1970, 1, 1,0,0)
welas.iloc[:,0]=(welas.iloc[:,0]/10000000000000000)
welas.iloc[:,0] = pd.to_datetime(welas.iloc[:,0], unit='s')+dt

Nintdecade = 32  #Number of intervals per decade of the Welas
dmin = 0.1 #Lower particle
diameter(micrometer)

dmax = 100.; % Higher
particle
diameter(micrometer)

Ndecade = floor(log10(dmax / dmin)); % Number
of
decades
between
dmin and dmax

Nint = Nintdecade * Ndecade; % number
of
intervals
between
dmin and dmax

delta = (dmax / dmin) ^ (1 / (Nint));

dpart(1) = dmin;

for s=2:Nint;

dpart(s) = dpart(1) * delta ^ (s - 1); % diameter
at
the
bin
border

end

dpart(Nint + 1) = dmax;

