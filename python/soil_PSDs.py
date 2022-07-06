import pandas as pd
import numpy as np
import math
import matplotlib.pyplot as plt

#this data are already divided by dlogd=log(dmax)-log(dmin)
#Before dividing by dlogd the sum of each row is 100
#After dividing by dlogd the sum of each row is 2000
#From sample number 49 all samples are random

path = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/data_soil_PSD_Adolfo/PSD_dry_morocco.xlsx'
data_soil_PSD_dry_dlogd_m=pd.read_excel(path)
diams=list(data_soil_PSD_dry_dlogd_m.columns[7:])
diams_min=diams

diams=list(data_soil_PSD_dry_dlogd_m.columns[7:])
diams_max=diams[1:]
diams_max.insert(len(diams_max),2000)

diameters=pd.DataFrame({'diam_min':diams_min,'diam_max':diams_max})
diameters['diam_mean']=np.sqrt(diameters.diam_min*diameters.diam_max)

dlogd = [(math.log10(diameters.diam_max.iloc[idx] * pow(10, -6)) - math.log10(diameters.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters))]

data_soil_PSD_dry_dlogd_m.drop(columns=['code','Unnamed: 6'],inplace=True)
labels_cols = ['Bin'+str(x) for x in range(len(diameters))]
data_soil_PSD_dry_dlogd_m.rename(columns=dict(zip(data_soil_PSD_dry_dlogd_m.columns[5:], labels_cols)), inplace=True)
data_soil_PSD_dry=data_soil_PSD_dry_dlogd_m.iloc[:,5:]*dlogd


crust_dry_m=(data_soil_PSD_dry_dlogd_m[(data_soil_PSD_dry_dlogd_m.location=="L'BOUR") & (data_soil_PSD_dry_dlogd_m.type=='CRUST') ])
sed_surf_dry_m=(data_soil_PSD_dry_dlogd_m[(data_soil_PSD_dry_dlogd_m.location=="L'BOUR") & (data_soil_PSD_dry_dlogd_m.type=='SED SURF') ])
sand_dry_m=(data_soil_PSD_dry_dlogd_m[(data_soil_PSD_dry_dlogd_m.location=="L'BOUR") & (data_soil_PSD_dry_dlogd_m.type=='SAND') ])
sed_dry_m=(data_soil_PSD_dry_dlogd_m[(data_soil_PSD_dry_dlogd_m.location=="L'BOUR") & (data_soil_PSD_dry_dlogd_m.type=='SED') ])

plt.figure()
for i in range(len(crust_dry_m)):
    if crust_dry_m.Sample.iloc[i]>=49:
        plt.plot(diameters.diam_mean, crust_dry_m.iloc[i,5:],'-o',label='Sample'+str(crust_dry_m.Sample.iloc[i]))
    else:
        plt.plot(diameters.diam_mean, crust_dry_m.iloc[i, 5:], '-d',label='Sample'+str(crust_dry_m.Sample.iloc[i]))
plt.title('Morocco Dry PSD Crust')
plt.xlabel('Mean diameter (µm)')
plt.ylabel('dV/dlogd')
plt.grid()
plt.legend(ncol=4)

plt.figure()
for i in range(len(sed_surf_dry_m)):
    if sed_surf_dry_m.Sample.iloc[i]>=49:
        plt.plot(diameters.diam_mean, sed_surf_dry_m.iloc[i,5:],'-o',label='Sample'+str(sed_surf_dry_m.Sample.iloc[i]))
    else:
        plt.plot(diameters.diam_mean, sed_surf_dry_m.iloc[i, 5:], '-d',label='Sample'+str(sed_surf_dry_m.Sample.iloc[i]))
plt.title('Morocco Dry PSD sed_surf')
plt.xlabel('Mean diameter (µm)')
plt.ylabel('dV/dlogd')
plt.grid()
plt.legend(ncol=4)

plt.figure()
for i in range(len(sand_dry_m)):
    if sand_dry_m.Sample.iloc[i]>=49:
        plt.plot(diameters.diam_mean, sand_dry_m.iloc[i,5:],'-o',label='Sample'+str(sand_dry_m.Sample.iloc[i]))
    else:
        plt.plot(diameters.diam_mean, sand_dry_m.iloc[i, 5:], '-d',label='Sample'+str(sand_dry_m.Sample.iloc[i]))
plt.title('Morocco Dry PSD sand')
plt.xlabel('Mean diameter (µm)')
plt.ylabel('dV/dlogd')
plt.grid()
plt.legend(ncol=4)


plt.figure()
for i in range(len(sed_dry_m)):
    if sed_dry_m.Sample.iloc[i]>=49:
        plt.plot(diameters.diam_mean, sed_dry_m.iloc[i,5:],'-o',label='Sample'+str(sed_dry_m.Sample.iloc[i]))
    else:
        plt.plot(diameters.diam_mean, sed_dry_m.iloc[i, 5:], '-d',label='Sample'+str(sed_dry_m.Sample.iloc[i]))
plt.title('Morocco Dry PSD sed')
plt.xlabel('Mean diameter (µm)')
plt.ylabel('dV/dlogd')
plt.grid()
plt.legend(ncol=4)

#this data are already divided by dlogd=log(dmax)-log(dmin)
#Before dividing by dlogd the sum of each row is 100
#After dividing by dlogd the sum of each row is 2000
#From sample number 49 all samples are random

path = '/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/data_soil_PSD_Adolfo/PSD_wet_morocco.xlsx'
data_soil_PSD_wet_dlogd_m=pd.read_excel(path)
diams=list(data_soil_PSD_wet_dlogd_m.columns[7:])
diams_min=diams

diams=list(data_soil_PSD_wet_dlogd_m.columns[7:])
diams_max=diams[1:]
diams_max.insert(len(diams_max),2000)

diameters=pd.DataFrame({'diam_min':diams_min,'diam_max':diams_max})
diameters['diam_mean']=np.sqrt(diameters.diam_min*diameters.diam_max)

dlogd = [(math.log10(diameters.diam_max.iloc[idx] * pow(10, -6)) - math.log10(diameters.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters))]

data_soil_PSD_wet_dlogd_m.drop(columns=['code','Unnamed: 6'],inplace=True)
labels_cols = ['Bin'+str(x) for x in range(len(diameters))]
data_soil_PSD_wet_dlogd_m.rename(columns=dict(zip(data_soil_PSD_wet_dlogd_m.columns[5:], labels_cols)), inplace=True)
data_soil_PSD_wet_m=data_soil_PSD_wet_dlogd_m.iloc[:,5:]*dlogd


crust_wet_m=(data_soil_PSD_wet_dlogd_m[(data_soil_PSD_wet_dlogd_m.location=="L'BOUR") & (data_soil_PSD_wet_dlogd_m.type=='CRUST') ])
sed_surf_wet_m=(data_soil_PSD_wet_dlogd_m[(data_soil_PSD_wet_dlogd_m.location=="L'BOUR") & (data_soil_PSD_wet_dlogd_m.type=='SED SURF') ])
sand_wet_m=(data_soil_PSD_wet_dlogd_m[(data_soil_PSD_wet_dlogd_m.location=="L'BOUR") & (data_soil_PSD_wet_dlogd_m.type=='SAND') ])
sed_wet_m=(data_soil_PSD_wet_dlogd_m[(data_soil_PSD_wet_dlogd_m.location=="L'BOUR") & (data_soil_PSD_wet_dlogd_m.type=='SED') ])

plt.figure()
for i in range(len(crust_wet_m)):
    if crust_wet_m.Sample.iloc[i]>=49:
        plt.plot(diameters.diam_mean, crust_wet_m.iloc[i,5:],'-o',label='Sample'+str(crust_wet_m.Sample.iloc[i]))
    else:
        plt.plot(diameters.diam_mean, crust_wet_m.iloc[i, 5:], '-d',label='Sample'+str(crust_wet_m.Sample.iloc[i]))
plt.title('Morocco Wet PSD Crust')
plt.xlabel('Mean diameter (µm)')
plt.ylabel('dV/dlogd')
plt.grid()
plt.legend(ncol=4)

plt.figure()
for i in range(len(sed_surf_wet_m)):
    if sed_surf_wet_m.Sample.iloc[i]>=49:
        plt.plot(diameters.diam_mean, sed_surf_wet_m.iloc[i,5:],'-o',label='Sample'+str(sed_surf_wet_m.Sample.iloc[i]))
    else:
        plt.plot(diameters.diam_mean, sed_surf_wet_m.iloc[i, 5:], '-d',label='Sample'+str(sed_surf_wet_m.Sample.iloc[i]))
plt.title('Morocco Wet PSD sed_surf')
plt.xlabel('Mean diameter (µm)')
plt.ylabel('dV/dlogd')
plt.grid()
plt.legend(ncol=4)

plt.figure()
for i in range(len(sand_wet_m)):
    if sand_wet_m.Sample.iloc[i]>=49:
        plt.plot(diameters.diam_mean, sand_wet_m.iloc[i,5:],'-o',label='Sample'+str(sand_wet_m.Sample.iloc[i]))
    else:
        plt.plot(diameters.diam_mean, sand_wet_m.iloc[i, 5:], '-d',label='Sample'+str(sand_wet_m.Sample.iloc[i]))
plt.title('Morocco Wet PSD sand')
plt.xlabel('Mean diameter (µm)')
plt.ylabel('dV/dlogd')
plt.grid()
plt.legend(ncol=4)


plt.figure()
for i in range(len(sed_wet_m)):
    if sed_wet_m.Sample.iloc[i]>=49:
        plt.plot(diameters.diam_mean, sed_wet_m.iloc[i,5:],'-o',label='Sample'+str(sed_wet_m.Sample.iloc[i]))
    else:
        plt.plot(diameters.diam_mean, sed_wet_m.iloc[i, 5:], '-d',label='Sample'+str(sed_wet_m.Sample.iloc[i]))
plt.title('Morocco Wet PSD sed')
plt.xlabel('Mean diameter (µm)')
plt.ylabel('dV/dlogd')
plt.grid()
plt.legend(ncol=4)



path = '/home/Earth/cgonzal6/Documents/Cristina/iceland/data_soil_PSD_Adolfo/PSD_dry_iceland.xlsx'
data_soil_PSD_dry_dlogd_i=pd.read_excel(path)
diams=list(data_soil_PSD_dry_dlogd_i.columns[5:])
diams_min=diams

diams=list(data_soil_PSD_dry_dlogd_i.columns[5:])
diams_max=diams[1:]
diams_max.insert(len(diams_max),2000)

diameters=pd.DataFrame({'diam_min':diams_min,'diam_max':diams_max})
diameters['diam_mean']=np.sqrt(diameters.diam_min*diameters.diam_max)

dlogd = [(math.log10(diameters.diam_max.iloc[idx] * pow(10, -6)) - math.log10(diameters.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters))]

labels_cols = ['Bin'+str(x) for x in range(len(diameters))]
data_soil_PSD_dry_dlogd_i.rename(columns=dict(zip(data_soil_PSD_dry_dlogd_i.columns[5:], labels_cols)), inplace=True)
data_soil_PSD_dry_i=data_soil_PSD_dry_dlogd_i.iloc[:,5:]*dlogd


surf_dry_i=(data_soil_PSD_dry_dlogd_i[((data_soil_PSD_dry_dlogd_i.location=='Main site ')|(data_soil_PSD_dry_dlogd_i.location=='Random Samp.')) & (data_soil_PSD_dry_dlogd_i.type=='Surface') ])
ripple_dry_i=(data_soil_PSD_dry_dlogd_i[((data_soil_PSD_dry_dlogd_i.location=='Main site ')|(data_soil_PSD_dry_dlogd_i.location=='Random Samp.')) & (data_soil_PSD_dry_dlogd_i.type=='Ripple') ])
paleo_crust_dry_i=(data_soil_PSD_dry_dlogd_i[((data_soil_PSD_dry_dlogd_i.location=='Main site ')|(data_soil_PSD_dry_dlogd_i.location=='Random Samp.')) & (data_soil_PSD_dry_dlogd_i.type=='Paleo Crust') ])
paleo_surf_dry_i=(data_soil_PSD_dry_dlogd_i[((data_soil_PSD_dry_dlogd_i.location=='Main site ')|(data_soil_PSD_dry_dlogd_i.location=='Random Samp.')) & (data_soil_PSD_dry_dlogd_i.type=='Paleo Surface') ])
sed_dry_i=(data_soil_PSD_dry_dlogd_i[((data_soil_PSD_dry_dlogd_i.location=='Main site ')|(data_soil_PSD_dry_dlogd_i.location=='Random Samp.')) & (data_soil_PSD_dry_dlogd_i.type=='Sediment') ])
sed_re_dry_i=(data_soil_PSD_dry_dlogd_i[((data_soil_PSD_dry_dlogd_i.location=='Main site ')|(data_soil_PSD_dry_dlogd_i.location=='Random Samp.')) & (data_soil_PSD_dry_dlogd_i.type=='Sediment reworked') ])

plt.figure()
for i in range(len(ripple_dry_i)):
    if ripple_dry_i.location.iloc[i]=='Random Samp.':
        plt.plot(diameters.diam_mean, ripple_dry_i.iloc[i,5:],'-o',label='Sample'+str(ripple_dry_i.Sample.iloc[i]))
    else:
        plt.plot(diameters.diam_mean, ripple_dry_i.iloc[i, 5:], '-d',label='Sample'+str(ripple_dry_i.Sample.iloc[i]))
plt.title('Iceland Dry PSD Ripple')
plt.xlabel('Mean diameter (µm)')
plt.ylabel('dV/dlogd')
plt.grid()
plt.legend(ncol=4)

plt.figure()
for i in range(len(surf_dry_i)):
    if surf_dry_i.location.iloc[i]=='Random Samp.':
        plt.plot(diameters.diam_mean, surf_dry_i.iloc[i,5:],'-o',label='Sample'+str(surf_dry_i.Sample.iloc[i]))
    else:
        plt.plot(diameters.diam_mean, surf_dry_i.iloc[i, 5:], '-d',label='Sample'+str(surf_dry_i.Sample.iloc[i]))
plt.title('Iceland Dry PSD Surface')
plt.xlabel('Mean diameter (µm)')
plt.ylabel('dV/dlogd')
plt.grid()
plt.legend(ncol=4)

plt.figure()
for i in range(len(sed_dry_i)):
    if sed_dry_i.location.iloc[i]=='Random Samp.':
        plt.plot(diameters.diam_mean, sed_dry_i.iloc[i,5:],'-o',label='Sample'+str(sed_dry_i.Sample.iloc[i]))
    else:
        plt.plot(diameters.diam_mean, sed_dry_i.iloc[i, 5:], '-d',label='Sample'+str(sed_dry_i.Sample.iloc[i]))
plt.title('Iceland Dry PSD Sediment')
plt.xlabel('Mean diameter (µm)')
plt.ylabel('dV/dlogd')
plt.grid()
plt.legend(ncol=4)


path = '/home/Earth/cgonzal6/Documents/Cristina/iceland/data_soil_PSD_Adolfo/PSD_wet_iceland.xlsx'
data_soil_PSD_wet_dlogd_i=pd.read_excel(path)
diams=list(data_soil_PSD_wet_dlogd_i.columns[5:])
diams_min=diams

diams=list(data_soil_PSD_wet_dlogd_i.columns[5:])
diams_max=diams[1:]
diams_max.insert(len(diams_max),2000)

diameters=pd.DataFrame({'diam_min':diams_min,'diam_max':diams_max})
diameters['diam_mean']=np.sqrt(diameters.diam_min*diameters.diam_max)

dlogd = [(math.log10(diameters.diam_max.iloc[idx] * pow(10, -6)) - math.log10(diameters.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameters))]

labels_cols = ['Bin'+str(x) for x in range(len(diameters))]
data_soil_PSD_wet_dlogd_i.rename(columns=dict(zip(data_soil_PSD_wet_dlogd_i.columns[5:], labels_cols)), inplace=True)
data_soil_PSD_wet_i=data_soil_PSD_wet_dlogd_i.iloc[:,5:]*dlogd


surf_wet_i=(data_soil_PSD_wet_dlogd_i[((data_soil_PSD_wet_dlogd_i.location=='Main site ')|(data_soil_PSD_wet_dlogd_i.location=='Random Samp.')) & (data_soil_PSD_wet_dlogd_i.type=='Surface') ])
ripple_wet_i=(data_soil_PSD_wet_dlogd_i[((data_soil_PSD_wet_dlogd_i.location=='Main site ')|(data_soil_PSD_wet_dlogd_i.location=='Random Samp.')) & (data_soil_PSD_wet_dlogd_i.type=='Ripple') ])
paleo_crust_wet_i=(data_soil_PSD_wet_dlogd_i[((data_soil_PSD_wet_dlogd_i.location=='Main site ')|(data_soil_PSD_wet_dlogd_i.location=='Random Samp.')) & (data_soil_PSD_wet_dlogd_i.type=='Paleo Crust') ])
paleo_surf_wet_i=(data_soil_PSD_wet_dlogd_i[((data_soil_PSD_wet_dlogd_i.location=='Main site ')|(data_soil_PSD_wet_dlogd_i.location=='Random Samp.')) & (data_soil_PSD_wet_dlogd_i.type=='Paleo Surface') ])
sed_wet_i=(data_soil_PSD_wet_dlogd_i[((data_soil_PSD_wet_dlogd_i.location=='Main site ')|(data_soil_PSD_wet_dlogd_i.location=='Random Samp.')) & (data_soil_PSD_wet_dlogd_i.type=='Sediment') ])
sed_re_wet_i=(data_soil_PSD_wet_dlogd_i[((data_soil_PSD_wet_dlogd_i.location=='Main site ')|(data_soil_PSD_wet_dlogd_i.location=='Random Samp.')) & (data_soil_PSD_wet_dlogd_i.type=='Sediment reworked') ])

plt.figure()
for i in range(len(ripple_wet_i)):
    if ripple_wet_i.location.iloc[i]=='Random Samp.':
        plt.plot(diameters.diam_mean, ripple_wet_i.iloc[i,5:],'-o',label='Sample'+str(ripple_wet_i.Sample.iloc[i]))
    else:
        plt.plot(diameters.diam_mean, ripple_wet_i.iloc[i, 5:], '-d',label='Sample'+str(ripple_wet_i.Sample.iloc[i]))
plt.title('Iceland Wet PSD Ripple')
plt.xlabel('Mean diameter (µm)')
plt.ylabel('dV/dlogd')
plt.grid()
plt.legend(ncol=4)

plt.figure()
for i in range(len(surf_wet_i)):
    if surf_wet_i.location.iloc[i]=='Random Samp.':
        plt.plot(diameters.diam_mean, surf_wet_i.iloc[i,5:],'-o',label='Sample'+str(surf_wet_i.Sample.iloc[i]))
    else:
        plt.plot(diameters.diam_mean, surf_wet_i.iloc[i, 5:], '-d',label='Sample'+str(surf_wet_i.Sample.iloc[i]))
plt.title('Iceland Wet PSD Surface')
plt.xlabel('Mean diameter (µm)')
plt.ylabel('dV/dlogd')
plt.grid()
plt.legend(ncol=4)

plt.figure()
for i in range(len(sed_wet_i)):
    if sed_wet_i.location.iloc[i]=='Random Samp.':
        plt.plot(diameters.diam_mean, sed_wet_i.iloc[i,5:],'-o',label='Sample'+str(sed_wet_i.Sample.iloc[i]))
    else:
        plt.plot(diameters.diam_mean, sed_wet_i.iloc[i, 5:], '-d',label='Sample'+str(sed_wet_i.Sample.iloc[i]))
plt.title('Iceland Wet PSD Sediment')
plt.xlabel('Mean diameter (µm)')
plt.ylabel('dV/dlogd')
plt.grid()
plt.legend(ncol=4)
