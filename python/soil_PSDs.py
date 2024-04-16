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

diameterss=pd.DataFrame({'diam_min':diams_min,'diam_max':diams_max})
diameterss['diam_mean']=np.sqrt(diameterss.diam_min*diameterss.diam_max)

dlogd = [(math.log10(diameterss.diam_max.iloc[idx] * pow(10, -6)) - math.log10(diameterss.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameterss))]

data_soil_PSD_dry_dlogd_m.drop(columns=['code','Unnamed: 6'],inplace=True)
labels_cols = ['Bin'+str(x) for x in range(len(diameterss))]
data_soil_PSD_dry_dlogd_m.rename(columns=dict(zip(data_soil_PSD_dry_dlogd_m.columns[5:], labels_cols)), inplace=True)
data_soil_PSD_dry=data_soil_PSD_dry_dlogd_m.iloc[:,5:]*dlogd


crust_dry_m=(data_soil_PSD_dry_dlogd_m[(data_soil_PSD_dry_dlogd_m.location=="L'BOUR") & (data_soil_PSD_dry_dlogd_m.type=='CRUST') ])
sed_surf_dry_m=(data_soil_PSD_dry_dlogd_m[(data_soil_PSD_dry_dlogd_m.location=="L'BOUR") & (data_soil_PSD_dry_dlogd_m.type=='SED SURF') ])
sand_dry_m=(data_soil_PSD_dry_dlogd_m[(data_soil_PSD_dry_dlogd_m.location=="L'BOUR") & (data_soil_PSD_dry_dlogd_m.type=='SAND') ])
sed_dry_m=(data_soil_PSD_dry_dlogd_m[(data_soil_PSD_dry_dlogd_m.location=="L'BOUR") & (data_soil_PSD_dry_dlogd_m.type=='SED') ])

plt.figure()
for i in range(len(crust_dry_m)):
    if crust_dry_m.Sample.iloc[i]>=49:
        plt.plot(diameterss.diam_mean, crust_dry_m.iloc[i,5:],'-o',label='Sample'+str(crust_dry_m.Sample.iloc[i]))
    else:
        plt.plot(diameterss.diam_mean, crust_dry_m.iloc[i, 5:], '-d',label='Sample'+str(crust_dry_m.Sample.iloc[i]))
plt.title('Morocco Dry PSD Crust',size=14)
plt.xlabel('Mean diameter (µm)',size=14)
plt.ylabel('dV/dlogd',size=14)
plt.gca().minorticks_on()
plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
plt.grid()
plt.xscale('log')
plt.legend(ncol=1)

plt.figure()
for i in range(len(sed_surf_dry_m)):
    if sed_surf_dry_m.Sample.iloc[i]>=49:
        plt.plot(diameterss.diam_mean, sed_surf_dry_m.iloc[i,5:],'-o',label='Sample'+str(sed_surf_dry_m.Sample.iloc[i]))
    else:
        plt.plot(diameterss.diam_mean, sed_surf_dry_m.iloc[i, 5:], '-d',label='Sample'+str(sed_surf_dry_m.Sample.iloc[i]))
plt.title('Morocco Dry PSD sed_surf',size=14)
plt.xlabel('Mean diameter (µm)',size=14)
plt.ylabel('dV/dlogd',size=14)
plt.gca().minorticks_on()
plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
plt.grid()
plt.xscale('log')
plt.legend(ncol=4)

plt.figure()
for i in range(len(sand_dry_m)):
    if sand_dry_m.Sample.iloc[i]>=49:
        plt.plot(diameterss.diam_mean, sand_dry_m.iloc[i,5:],'-o',label='Sample'+str(sand_dry_m.Sample.iloc[i]))
    else:
        plt.plot(diameterss.diam_mean, sand_dry_m.iloc[i, 5:], '-d',label='Sample'+str(sand_dry_m.Sample.iloc[i]))
plt.title('Morocco Dry PSD sand',size=14)
plt.xlabel('Mean diameter (µm)',size=14)
plt.ylabel('dV/dlogd',size=14)
plt.gca().minorticks_on()
plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
plt.grid()
plt.xscale('log')
plt.legend(ncol=4)


plt.figure()
for i in range(len(sed_dry_m)):
    if sed_dry_m.Sample.iloc[i]>=49:
        plt.plot(diameterss.diam_mean, sed_dry_m.iloc[i,5:],'-o',label='Sample'+str(sed_dry_m.Sample.iloc[i]))
    else:
        plt.plot(diameterss.diam_mean, sed_dry_m.iloc[i, 5:], '-d',label='Sample'+str(sed_dry_m.Sample.iloc[i]))
plt.title('Morocco Dry PSD sed',size=14)
plt.xlabel('Mean diameter (µm)',size=14)
plt.ylabel('dV/dlogd',size=14)
plt.gca().minorticks_on()
plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
plt.grid()
plt.xscale('log')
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

diameterss=pd.DataFrame({'diam_min':diams_min,'diam_max':diams_max})
diameterss['diam_mean']=np.sqrt(diameterss.diam_min*diameterss.diam_max)

dlogd = [(math.log10(diameterss.diam_max.iloc[idx] * pow(10, -6)) - math.log10(diameterss.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameterss))]

data_soil_PSD_wet_dlogd_m.drop(columns=['code','Unnamed: 6'],inplace=True)
labels_cols = ['Bin'+str(x) for x in range(len(diameterss))]
data_soil_PSD_wet_dlogd_m.rename(columns=dict(zip(data_soil_PSD_wet_dlogd_m.columns[5:], labels_cols)), inplace=True)
data_soil_PSD_wet_m=data_soil_PSD_wet_dlogd_m.iloc[:,5:]*dlogd


crust_wet_m=(data_soil_PSD_wet_dlogd_m[(data_soil_PSD_wet_dlogd_m.location=="L'BOUR") & (data_soil_PSD_wet_dlogd_m.type=='CRUST') ])
sed_surf_wet_m=(data_soil_PSD_wet_dlogd_m[(data_soil_PSD_wet_dlogd_m.location=="L'BOUR") & (data_soil_PSD_wet_dlogd_m.type=='SED SURF') ])
sand_wet_m=(data_soil_PSD_wet_dlogd_m[(data_soil_PSD_wet_dlogd_m.location=="L'BOUR") & (data_soil_PSD_wet_dlogd_m.type=='SAND') ])
sed_wet_m=(data_soil_PSD_wet_dlogd_m[(data_soil_PSD_wet_dlogd_m.location=="L'BOUR") & (data_soil_PSD_wet_dlogd_m.type=='SED') ])

plt.figure()
for i in range(len(crust_wet_m)):
    if crust_wet_m.Sample.iloc[i]>=49:
        plt.plot(diameterss.diam_mean, crust_wet_m.iloc[i,5:],'-o',label='Sample'+str(crust_wet_m.Sample.iloc[i]))
    else:
        plt.plot(diameterss.diam_mean, crust_wet_m.iloc[i, 5:], '-d',label='Sample'+str(crust_wet_m.Sample.iloc[i]))
plt.title('Morocco Wet PSD Crust',size=14)
plt.xlabel('Mean diameter (µm)',size=14)
plt.ylabel('dV/dlogd',size=14)
plt.gca().minorticks_on()
plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
plt.grid()
plt.xscale('log')
plt.legend(ncol=4)

plt.figure()
for i in range(len(sed_surf_wet_m)):
    if sed_surf_wet_m.Sample.iloc[i]>=49:
        plt.plot(diameterss.diam_mean, sed_surf_wet_m.iloc[i,5:],'-o',label='Sample'+str(sed_surf_wet_m.Sample.iloc[i]))
    else:
        plt.plot(diameterss.diam_mean, sed_surf_wet_m.iloc[i, 5:], '-d',label='Sample'+str(sed_surf_wet_m.Sample.iloc[i]))
plt.title('Morocco Wet PSD sed_surf',size=14)
plt.xlabel('Mean diameter (µm)',size=14)
plt.ylabel('dV/dlogd',size=14)
plt.gca().minorticks_on()
plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
plt.grid()
plt.xscale('log')
plt.legend(ncol=4)

plt.figure()
for i in range(len(sand_wet_m)):
    if sand_wet_m.Sample.iloc[i]>=49:
        plt.plot(diameterss.diam_mean, sand_wet_m.iloc[i,5:],'-o',label='Sample'+str(sand_wet_m.Sample.iloc[i]))
    else:
        plt.plot(diameterss.diam_mean, sand_wet_m.iloc[i, 5:], '-d',label='Sample'+str(sand_wet_m.Sample.iloc[i]))
plt.title('Morocco Wet PSD sand',size=14)
plt.xlabel('Mean diameter (µm)',size=14)
plt.ylabel('dV/dlogd',size=14)
plt.gca().minorticks_on()
plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
plt.xscale('log')
plt.legend(ncol=2)


plt.figure()
for i in range(len(sed_wet_m)):
    if sed_wet_m.Sample.iloc[i]>=49:
        plt.plot(diameterss.diam_mean, sed_wet_m.iloc[i,5:],'-o',label='Sample'+str(sed_wet_m.Sample.iloc[i]))
    else:
        plt.plot(diameterss.diam_mean, sed_wet_m.iloc[i, 5:], '-d',label='Sample'+str(sed_wet_m.Sample.iloc[i]))
plt.title('Morocco Wet PSD sed',size=14)
plt.xlabel('Mean diameter (µm)',size=14)
plt.ylabel('dV/dlogd',size=14)
plt.gca().minorticks_on()
plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
plt.grid()
plt.xscale('log')
plt.legend(ncol=4)

plt.figure()
plt.plot(diameterss.diam_mean, crust_wet_m.iloc[:,5:].mean(),label='Crust wet')
plt.plot(diameterss.diam_mean, crust_dry_m.iloc[:,5:].mean(),label='Crust dry')
plt.plot(diameterss.diam_mean, sand_wet_m.iloc[:,5:].mean(),label='Sand wet')
plt.plot(diameterss.diam_mean, sand_dry_m.iloc[:,5:].mean(),label='Sand dry')
plt.plot(diameterss.diam_mean, sed_wet_m.iloc[:,5:].mean(),label='Sed wet')
plt.plot(diameterss.diam_mean, sed_dry_m.iloc[:,5:].mean(),label='Sed dry')
plt.plot(diameterss.diam_mean, sed_surf_wet_m.iloc[:,5:].mean(),label='Sed surf wet')
plt.plot(diameterss.diam_mean, sed_surf_dry_m.iloc[:,5:].mean(),label='Sed surf dry')

plt.xlabel('Mean diameter (µm)',size=14)
plt.ylabel('dV/dlogd',size=14)
plt.gca().minorticks_on()
plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
plt.xscale('log')
plt.legend(ncol=4)

#Focus on the common sizes with Fidas
#Bin 33 (0.89-1.002)microns
#Bin 57 (14.158-15.886)microns

crust_wet_renorm=(crust_wet_m.iloc[:,5:]*dlogd/100).iloc[:,33:58]
crust_dry_renorm=(crust_dry_m.iloc[:,5:]*dlogd/100).iloc[:,33:58]
for index, divisor in enumerate(((crust_wet_m.iloc[:,5:]*dlogd/100).iloc[:,33:58]).sum(axis=1)):
    crust_wet_renorm.iloc[index] /= divisor
for index, divisor in enumerate(((crust_dry_m.iloc[:,5:]*dlogd/100).iloc[:,33:58]).sum(axis=1)):
    crust_dry_renorm.iloc[index] /= divisor

sed_surf_wet_renorm=(sed_surf_wet_m.iloc[:,5:]*dlogd/100).iloc[:,33:58]
sed_surf_dry_renorm=(sed_surf_dry_m.iloc[:,5:]*dlogd/100).iloc[:,33:58]
for index, divisor in enumerate(((sed_surf_wet_m.iloc[:,5:]*dlogd/100).iloc[:,33:58]).sum(axis=1)):
    sed_surf_wet_renorm.iloc[index] /= divisor
for index, divisor in enumerate(((sed_surf_dry_m.iloc[:,5:]*dlogd/100).iloc[:,33:58]).sum(axis=1)):
    sed_surf_dry_renorm.iloc[index] /= divisor

dlnd = [(math.log(diameterss.diam_max.iloc[idx] * pow(10, -6)) - math.log(diameterss.diam_min.iloc[idx] * pow(10, -6))) for idx in range(len(diameterss))]
crust_wet_renorm=(crust_wet_renorm.mean())/dlnd[33:58]
crust_dry_renorm=(crust_dry_renorm.mean())/dlnd[33:58]
sed_surf_wet_renorm=(sed_surf_wet_renorm.mean())/dlnd[33:58]
sed_surf_dry_renorm=(sed_surf_dry_renorm.mean())/dlnd[33:58]

path = '/home/Earth/cgonzal6/Documents/Cristina/iceland/data_soil_PSD_Adolfo/PSD_dry_iceland.xlsx'
data_soil_PSD_dry_dlogd_i=pd.read_excel(path)
diams=list(data_soil_PSD_dry_dlogd_i.columns[5:])
diams_min=diams

diams=list(data_soil_PSD_dry_dlogd_i.columns[5:])
diams_max=diams[1:]
diams_max.insert(len(diams_max),2000)

diameterss=pd.DataFrame({'diam_min':diams_min,'diam_max':diams_max})
diameterss['diam_mean']=np.sqrt(diameterss.diam_min*diameterss.diam_max)

dlogd = [(math.log10(diameterss.diam_max.iloc[idx] * pow(10, -6)) - math.log10(diameterss.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameterss))]

labels_cols = ['Bin'+str(x) for x in range(len(diameterss))]
data_soil_PSD_dry_dlogd_i.rename(columns=dict(zip(data_soil_PSD_dry_dlogd_i.columns[5:], labels_cols)), inplace=True)
data_soil_PSD_dry_i=data_soil_PSD_dry_dlogd_i.iloc[:,5:]*dlogd


surf_dry_i=(data_soil_PSD_dry_dlogd_i[(data_soil_PSD_dry_dlogd_i.location=='Random Samp.') & (data_soil_PSD_dry_dlogd_i.type=='Surface') ])
ripple_dry_i=(data_soil_PSD_dry_dlogd_i[((data_soil_PSD_dry_dlogd_i.location=='Main site ')|(data_soil_PSD_dry_dlogd_i.location=='Random Samp.')) & (data_soil_PSD_dry_dlogd_i.type=='Ripple') ])
paleo_crust_dry_i=(data_soil_PSD_dry_dlogd_i[((data_soil_PSD_dry_dlogd_i.location=='Main site ')|(data_soil_PSD_dry_dlogd_i.location=='Random Samp.')) & (data_soil_PSD_dry_dlogd_i.type=='Paleo Crust') ])
paleo_surf_dry_i=(data_soil_PSD_dry_dlogd_i[((data_soil_PSD_dry_dlogd_i.location=='Main site ')|(data_soil_PSD_dry_dlogd_i.location=='Random Samp.')) & (data_soil_PSD_dry_dlogd_i.type=='Paleo Surface') ])
sed_dry_i=(data_soil_PSD_dry_dlogd_i[((data_soil_PSD_dry_dlogd_i.location=='Main site ')|(data_soil_PSD_dry_dlogd_i.location=='Random Samp.')) & (data_soil_PSD_dry_dlogd_i.type=='Sediment') ])
sed_re_dry_i=(data_soil_PSD_dry_dlogd_i[((data_soil_PSD_dry_dlogd_i.location=='Main site ')|(data_soil_PSD_dry_dlogd_i.location=='Random Samp.')) & (data_soil_PSD_dry_dlogd_i.type=='Sediment reworked') ])

plt.figure()
for i in range(len(ripple_dry_i)):
    if ripple_dry_i.location.iloc[i]=='Random Samp.':
        plt.plot(diameterss.diam_mean, ripple_dry_i.iloc[i,5:],'-o',label='Sample'+str(ripple_dry_i.Sample.iloc[i]))
    else:
        plt.plot(diameterss.diam_mean, ripple_dry_i.iloc[i, 5:], '-d',label='Sample'+str(ripple_dry_i.Sample.iloc[i]))
plt.title('Iceland Dry PSD Ripple',size=14)
plt.xlabel('Mean diameter (µm)',size=14)
plt.ylabel('dV/dlogd',size=14)
plt.gca().minorticks_on()
plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')

plt.xscale('log')
plt.legend(ncol=4)

plt.figure()
for i in range(len(surf_dry_i)):
    if surf_dry_i.location.iloc[i]=='Random Samp.':
        plt.plot(diameterss.diam_mean, surf_dry_i.iloc[i,5:],'-o',label='Sample'+str(surf_dry_i.Sample.iloc[i]))
    else:
        plt.plot(diameterss.diam_mean, surf_dry_i.iloc[i, 5:], '-d',label='Sample'+str(surf_dry_i.Sample.iloc[i]))
plt.title('Iceland Dry PSD Surface',size=14)
plt.xlabel('Mean diameter (µm)',size=14)
plt.ylabel('dV/dlogd',size=14)
plt.gca().minorticks_on()
plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
plt.gca().minorticks_on()
plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
plt.grid()
plt.xscale('log')
plt.legend(ncol=4)

plt.figure()
for i in range(len(sed_dry_i)):
    if sed_dry_i.location.iloc[i]=='Random Samp.':
        plt.plot(diameterss.diam_mean, sed_dry_i.iloc[i,5:],'-o',label='Sample'+str(sed_dry_i.Sample.iloc[i]))
    else:
        plt.plot(diameterss.diam_mean, sed_dry_i.iloc[i, 5:], '-d',label='Sample'+str(sed_dry_i.Sample.iloc[i]))
plt.title('Iceland Dry PSD Sediment',size=14)
plt.xlabel('Mean diameter (µm)',size=14)
plt.ylabel('dV/dlogd',size=14)
plt.gca().minorticks_on()
plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
plt.grid()
plt.xscale('log')
plt.legend(ncol=4)



path = '/home/Earth/cgonzal6/Documents/Cristina/iceland/data_soil_PSD_Adolfo/PSD_wet_iceland.xlsx'
data_soil_PSD_wet_dlogd_i=pd.read_excel(path)
diams=list(data_soil_PSD_wet_dlogd_i.columns[5:])
diams_min=diams

diams=list(data_soil_PSD_wet_dlogd_i.columns[5:])
diams_max=diams[1:]
diams_max.insert(len(diams_max),2000)

diameterss=pd.DataFrame({'diam_min':diams_min,'diam_max':diams_max})
diameterss['diam_mean']=np.sqrt(diameterss.diam_min*diameterss.diam_max)

dlogd = [(math.log10(diameterss.diam_max.iloc[idx] * pow(10, -6)) - math.log10(diameterss.diam_min.iloc[idx] * pow(10, -6)))
         for idx in range(len(diameterss))]

labels_cols = ['Bin'+str(x) for x in range(len(diameterss))]
data_soil_PSD_wet_dlogd_i.rename(columns=dict(zip(data_soil_PSD_wet_dlogd_i.columns[5:], labels_cols)), inplace=True)
data_soil_PSD_wet_i=data_soil_PSD_wet_dlogd_i.iloc[:,5:]*dlogd


surf_wet_i=(data_soil_PSD_wet_dlogd_i[(data_soil_PSD_wet_dlogd_i.location=='Random Samp.') & (data_soil_PSD_wet_dlogd_i.type=='Surface') ])
ripple_wet_i=(data_soil_PSD_wet_dlogd_i[((data_soil_PSD_wet_dlogd_i.location=='Main site ')|(data_soil_PSD_wet_dlogd_i.location=='Random Samp.')) & (data_soil_PSD_wet_dlogd_i.type=='Ripple') ])
paleo_crust_wet_i=(data_soil_PSD_wet_dlogd_i[((data_soil_PSD_wet_dlogd_i.location=='Main site ')|(data_soil_PSD_wet_dlogd_i.location=='Random Samp.')) & (data_soil_PSD_wet_dlogd_i.type=='Paleo Crust') ])
paleo_surf_wet_i=(data_soil_PSD_wet_dlogd_i[((data_soil_PSD_wet_dlogd_i.location=='Main site ')|(data_soil_PSD_wet_dlogd_i.location=='Random Samp.')) & (data_soil_PSD_wet_dlogd_i.type=='Paleo Surface') ])
sed_wet_i=(data_soil_PSD_wet_dlogd_i[((data_soil_PSD_wet_dlogd_i.location=='Main site ')|(data_soil_PSD_wet_dlogd_i.location=='Random Samp.')) & (data_soil_PSD_wet_dlogd_i.type=='Sediment') ])
sed_re_wet_i=(data_soil_PSD_wet_dlogd_i[((data_soil_PSD_wet_dlogd_i.location=='Main site ')|(data_soil_PSD_wet_dlogd_i.location=='Random Samp.')) & (data_soil_PSD_wet_dlogd_i.type=='Sediment reworked') ])

plt.figure()
for i in range(len(ripple_wet_i)):
    if ripple_wet_i.location.iloc[i]=='Random Samp.':
        plt.plot(diameterss.diam_mean, ripple_wet_i.iloc[i,5:],'-o',label='Sample'+str(ripple_wet_i.Sample.iloc[i]))
    else:
        plt.plot(diameterss.diam_mean, ripple_wet_i.iloc[i, 5:], '-d',label='Sample'+str(ripple_wet_i.Sample.iloc[i]))
plt.title('Iceland Wet PSD Ripple',size=14)
plt.xlabel('Mean diameter (µm)',size=14)
plt.ylabel('dV/dlogd',size=14)
plt.gca().minorticks_on()
plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
plt.grid()
plt.xscale('log')
plt.legend(ncol=4)

plt.figure()
for i in range(len(surf_wet_i)):
    if surf_wet_i.location.iloc[i]=='Random Samp.':
        plt.plot(diameterss.diam_mean, surf_wet_i.iloc[i,5:],'-o',label='Sample'+str(surf_wet_i.Sample.iloc[i]))
    else:
        plt.plot(diameterss.diam_mean, surf_wet_i.iloc[i, 5:], '-d',label='Sample'+str(surf_wet_i.Sample.iloc[i]))
plt.title('Iceland Wet PSD Surface',size=14)
plt.xlabel('Mean diameter (µm)',size=14)
plt.ylabel('dV/dlogd',size=14)
plt.gca().minorticks_on()
plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
plt.grid()
plt.xscale('log')
plt.legend(ncol=4)


plt.figure()
for i in range(len(sed_wet_i)):
    if sed_wet_i.location.iloc[i]=='Random Samp.':
        plt.plot(diameterss.diam_mean, sed_wet_i.iloc[i,5:],'-o',label='Sample'+str(sed_wet_i.Sample.iloc[i]))
    else:
        plt.plot(diameterss.diam_mean, sed_wet_i.iloc[i, 5:], '-d',label='Sample'+str(sed_wet_i.Sample.iloc[i]))
plt.title('Iceland Wet PSD Sediment',size=14)
plt.xlabel('Mean diameter (µm)',size=14)
plt.ylabel('dV/dlogd',size=14)
plt.gca().minorticks_on()
plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
plt.grid()
plt.xscale('log')
plt.legend(ncol=4)



plt.figure()
plt.plot(diameterss.diam_mean, ripple_wet_i.iloc[:,5:].mean(),label='Ripple wet')
plt.plot(diameterss.diam_mean, ripple_dry_i.iloc[:,5:].mean(),label='Ripple dry')
plt.plot(diameterss.diam_mean, surf_wet_i.iloc[:,5:].mean(),label='Surface wet')
plt.plot(diameterss.diam_mean, surf_dry_i.iloc[:,5:].mean(),label='Surface dry')
plt.plot(diameterss.diam_mean, sed_wet_i.iloc[:,5:].mean(),label='Sed wet')
plt.plot(diameterss.diam_mean, sed_dry_i.iloc[:,5:].mean(),label='Sed dry')


plt.xlabel('Mean diameter (µm)',size=14)
plt.ylabel('dV/dlogd',size=14)
plt.gca().minorticks_on()
plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
plt.grid()
plt.xscale('log')
plt.legend(ncol=4)






plt.figure()
plt.plot(diameterss.diam_mean, surf_dry_i.iloc[:,5:].mean(), label='Minimally dispersed')
plt.plot(diameterss.diam_mean, surf_wet_i.iloc[:,5:].mean(), label='Fully dispersed')
plt.title('Icelandic top of sediment PSDs')
plt.xlabel('Mean diameter (µm)')
plt.ylabel('dV/dlogd')
plt.xscale('log')
plt.grid()
plt.legend(ncol=4)


#Plot of the mean PSD of top of sediment=Surface
plt.figure()
plt.plot(diameterss.diam_mean, surf_wet_i.iloc[:,5:].mean(),'-o',label='Mean wet PSD of top of sediment using random sampling+main site ')
plt.plot(diameterss.diam_mean, surf_dry_i.iloc[:,5:].mean(),'-o',label='Mean dry PSD of top of sediment using random sampling+main site ')
plt.plot(diameterss.diam_mean, surf_wet_i.iloc[6:,5:].mean(),'-o',label='Mean wet PSD of top of sediment using random sampling')
plt.plot(diameterss.diam_mean, surf_dry_i.iloc[6:,5:].mean(),'-o',label='Mean dry PSD of top of sediment using random sampling')
plt.gca().minorticks_on()
plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
plt.xscale('log')
plt.xlabel('Mean diameter (µm)', size=14)
plt.ylabel('dV/dlogd',size=14)
plt.legend(ncol=1,loc='upper left')

#Focus on the common sizes with Fidas
#Bin 33 (0.89-1.002)microns
#Bin 57 (14.158-15.886)microns

surf_wet_renorm=(surf_wet_i.iloc[:,5:]*dlogd/100).iloc[:,33:58]
surf_dry_renorm=(surf_dry_i.iloc[:,5:]*dlogd/100).iloc[:,33:58]
for index, divisor in enumerate(((surf_wet_i.iloc[:,5:]*dlogd/100).iloc[:,33:58]).sum(axis=1)):
    surf_wet_renorm.iloc[index] /= divisor
for index, divisor in enumerate(((surf_dry_i.iloc[:,5:]*dlogd/100).iloc[:,33:58]).sum(axis=1)):
    surf_dry_renorm.iloc[index] /= divisor

dlnd = [(math.log(diameterss.diam_max.iloc[idx] * pow(10, -6)) - math.log(diameterss.diam_min.iloc[idx] * pow(10, -6))) for idx in range(len(diameterss))]
surf_wet_renorm=(surf_wet_renorm.mean())/dlnd[33:58]
surf_dry_renorm=(surf_dry_renorm.mean())/dlnd[33:58]

plt.figure()
plt.plot(diameterss.diam_mean[33:58],surf_wet_renorm,label='Mean wet PSD of top of sediment using random sampling+main site ')
plt.plot(diameterss.diam_mean[33:58],surf_dry_renorm,label='Mean dry PSD of top of sediment using random sampling+main site ')
plt.gca().minorticks_on()
plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
plt.xscale('log')
plt.xlabel('Mean diameter (µm)', size=14)
plt.ylabel('dV/dlogd',size=14)
plt.legend(ncol=1,loc='upper left')

plt.figure()
plt.plot(diameterss.diam_mean, surf_wet_i.iloc[:,5:].mean(),'-o',label='Mean wet PSD of top of sediment using random sampling+main site ')
plt.plot(diameterss.diam_mean, surf_dry_i.iloc[:,5:].mean(),'-o',label='Mean dry PSD of top of sediment using random sampling+main site ')
plt.plot(diameterss.diam_mean, surf_wet_i.iloc[6:,5:].mean(),'-o',label='Mean wet PSD of top of sediment using random sampling')
plt.plot(diameterss.diam_mean, surf_dry_i.iloc[6:,5:].mean(),'-o',label='Mean dry PSD of top of sediment using random sampling')
plt.gca().minorticks_on()
plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
plt.xscale('log')
plt.xlabel('Mean diameter (µm)', size=14)
plt.ylabel('dV/dlogd',size=14)
plt.legend(ncol=1,loc='upper left')





new_dataframe=copy.deepcopy(surf_dry_i)
new_dataframe.iloc[6,5:]=surf_dry_i.iloc[6:,5:].mean()
new_dataframe.iloc[7,:]=data_soil_PSD_dry_dlogd_i.iloc[11,:]
new_dataframe.iloc[8,:]=data_soil_PSD_dry_dlogd_i.iloc[13,:]

plt.figure()
plt.plot(diameterss.diam_mean, new_dataframe.iloc[0:9,5:].mean(), label='Minimally dispersed')
plt.title('Icelandic top of sediment PSDs')
plt.xlabel('Mean diameter (µm)')
plt.ylabel('dV/dlogd')
plt.xscale('log')
plt.grid()
plt.legend(ncol=4)


###plot comparison morocco and iceland
def plot_comparison_morocco_iceland(title, lab_var_top, lab_var_bottom,diameterss,crust_dry_renorm,crust_wet_renorm,sed_surf_dry_renorm,sed_surf_wet_renorm,surf_dry_renorm,surf_wet_renorm,
                                    psd_dataframe_lower_wd_u_star_avg_dlog,
                                    se_psd_dataframe_lower_wd_u_star_avg_dlog,
                                    psd_data_smps_wd_u_star_avg_dlogd,
                                    se_psd_data_smps_wd_u_star_avg_dlogd,
                                    psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
                                    se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
                                    psd_data_smps_wd_u_star_avg_dlogd_norm_lim,
                                    se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim,
                                    nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd,
                                    nb_samples_psd_data_smps_wd_u_star_avg_dlogd,
                                    diameters,diameters_smps, u_star_law,
                                    path_folder, name):
    # title can be 'Upper fidas', 'Lower fidas' or 'Diffusive flux'
    # mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
    #            np.log(diameters.diam_max) - np.log(diameters.diam_min))
    # lab='dN/dlogd (# m⁻³)' or 'Norm. dN/dlogd' or 'dM/dlogd (μgm⁻³)' or 'Norm. dM/dlogd'
    # type_events can be 'haboobs' or 'regular' or 'all'
    plt.rc('ytick', labelsize=21)
    plt.rc('xtick', labelsize=21)
    psd_dataframe_lower_wd_u_star_avg_dlogd = copy.deepcopy(psd_dataframe_lower_wd_u_star_avg_dlog)
    se_psd_dataframe_lower_wd_u_star_avg_dlogd = copy.deepcopy(se_psd_dataframe_lower_wd_u_star_avg_dlog)
    if title=='FidasL concentrations' or title== 'FidasU concentrations':
        if (psd_dataframe_lower_u_star_avg_dlogd).shape[1]>60:
            t = 3
        else:
            t=2
        # if lab_var_top == 'dN/dlogd (# m⁻²s⁻¹)' or lab_var_top == 'dM/dlogd (μgm⁻²s⁻¹)':
        for s in range(len(psd_dataframe_lower_wd_u_star_avg_dlogd)):
            psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[:, 0:t] = np.nan
            se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[:, 0:t] = np.nan

    labels_u_star_intervals = np.sort(u_star_law.intervals.unique())
    labels_u_star_intervals = labels_u_star_intervals[0:-1]
    colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
                  'black']
    if lab_var_top == 'dN/dln$\mathregular{D_i}$ (# m⁻³)':
        # y_top0 = 0.46
        y_top0 = 0.464
        y_bottom0 = 0.31
        # y_bottom0 = 0.33
        x_left0 = 0.347
        x_right0 = 0.474
        x_left1 = 0.77
        x_right1 = 0.897
        # marks=["-v","-D","-8","-s","-p","-^","-*","-d","-h","->"]
        ymin_top = 10 ** 1
        ymax_top = 3 * 10 ** 8
    elif lab_var_top == 'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)' or lab_var_top == 'd|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)':
        y_top0 = 0.453
        # y_bottom0 = 0.30
        y_bottom0 = 0.322
        x_left0 = 0.329
        x_right0 = 0.461
        x_left1 = 0.767
        x_right1 = 0.899
        ymax_top = 2 * 10 ** 7
        ymin_top = 1*10 ** 2

    elif lab_var_top == 'dM/dln$\mathregular{D_i}$ (μgm⁻³)':
        y_top0 = 0.464
        y_bottom0 = 0.31
        x_left0 = 0.17
        x_right0 = 0.34
        x_left1 = 0.594
        x_right1 = 0.764
        ymin_top = 8 * 10 ** (-3)
        ymax_top = 3 * 10 ** (4)
        # marks=["-v","-D","-8","-s","-p","-^","-*","-d","-h","->"]
    elif lab_var_top == 'd$\mathregular{F_m}$/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)' or lab_var_top == 'd|$\mathregular{F_{dep.m.}}$|/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)':
        y_top0 = 0.45
        y_bottom0 = 0.24
        x_left0 = 0.18
        x_right0 = 0.340
        x_left1 = 0.619
        x_right1 = 0.769
        ymin_top = 8*10 ** (-7)
        ymax_top = 8 * 10 ** (3)

    if lab_var_bottom == 'Norm. dN/dln$\mathregular{D_i}$' and (
            title == 'FidasU concentrations' or title == 'FidasL concentrations'):
        ymin_bottom = 1 * 10 ** (-3)
        ymax_bottom = 1.75
    elif lab_var_bottom == 'Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$' and title == 'Diffusive flux':
        ymin_bottom = 1 * 10 ** (-2)
        ymax_bottom = 0.88
    elif lab_var_bottom == 'Norm. d|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$' and title == 'Dry deposition flux':
        ymin_bottom = 10 ** (-2)
        ymax_bottom = 1.1
    elif lab_var_bottom == 'Norm. dM/dln$\mathregular{D_i}$' and (
            title == 'FidasU concentrations' or title == 'FidasL concentrations'):
        ymin_bottom = 3 * 10 ** (-3)
        ymax_bottom = 1.2
    elif lab_var_bottom == 'Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$' and title == 'Diffusive flux':
        ymin_bottom = 9 * 10 ** (-4)
        ymax_bottom = 1.5
    elif lab_var_bottom == 'Norm. d|$\mathregular{F_{dep.m.}}$|/dln$\mathregular{D_i}$' and title == 'Dry deposition flux':
        ymin_bottom = 10 ** (-6)
        ymax_bottom = 1.6

    # titles_subplots = ['Wind Dir.: (≥330º - ≤360º) & (≥0º - <150º)','Wind Dir.: (≥150º - <330º) ',]
    titles_subplots = ['Morocco','Iceland' ]

    gs_top = plt.GridSpec(3, 2, hspace=0.06,wspace=0.3, height_ratios=[1.3, 0.2, 1.3])
    fig = plt.figure()
    all_axes = []
    for i in range(0, 3):
        if i == 1:
            continue
        else:
            axe0 = fig.add_subplot(gs_top[i, 0])
            axe1 = fig.add_subplot(gs_top[i, 1])

        all_axes = all_axes + [axe0] + [axe1]

    gs_extra1 = plt.GridSpec(1, 1, top=y_top0, bottom=y_bottom0, left=x_left0, right=x_right0)
    gs_extra2 = plt.GridSpec(1, 1, top=y_top0, bottom=y_bottom0, left=x_left1, right=x_right1)

    extra_axes = []
    extra1 = fig.add_subplot(gs_extra1[0, 0])
    extra2 = fig.add_subplot(gs_extra2[0, 0])

    extra_axes = [extra1, extra2]

    # Top subplots
    ax1 = all_axes[0] #left panel Morocco
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd.shape[0]):
        ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :],
                 markersize=17, color=colors_lab[j], label='data')
        ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :],
                         psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :] +
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :], alpha=0.3,
                         facecolor=colors_lab[j])
        ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :],
                         psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :] -
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :],
                         where=((psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :]) > 0), alpha=0.3,
                         facecolor=colors_lab[j])
    handles, labels = ax1.get_legend_handles_labels()
    labs_int = []
    for s, ind in enumerate(labels_u_star_intervals):
        labs_int.append(labels_u_star_intervals[s] + ',' + str(
            nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[s, 0]))
    labs_int_reg = labs_int
    if lab_var_top == 'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)' or lab_var_top == 'dN/dln$\mathregular{D_i}$ (# m⁻³)' or lab_var_top == 'd|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)':
        loc_legend1 = 'lower left'
        loc_legend2 = 3
        box1 = (0.0008, 0.0008)
        box2 = (0.02, 0.02)
        ncol = 2
    else:
        loc_legend1 = 'lower right'
        loc_legend2 = 4
        box1 = (1, 0.0008)
        box2 = (0.99, 0.3)
        ncol=2
    legend1 = ax1.legend(handles,labs_int_reg,
                         title='u$_{*}$ (ms⁻¹), Nb. samples',
                         title_fontsize=17, framealpha=1, frameon=True, fontsize=17, markerscale=1,
                         handlelength=1,handletextpad=0.1, columnspacing=0.3,borderaxespad=0.05, loc=loc_legend1, bbox_to_anchor=box1, ncol=ncol)
    leg_lines = legend1.get_lines()
    # change the line width for the legend
    for line in legend1.get_lines():
        line.set_linewidth(4.0)
    #if title=='Diffusive flux':
        #ax1.axvline(x=diameters.diam_mean[2], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)

    ax2 = all_axes[1] #right panel Iceland
    i=1 #This is to only plot the wind sector from western
    for j in range(psd_data_smps_wd_u_star_avg_dlogd[1].shape[0]):
        ax2.plot(diameters_smps.diam_mean, psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :],
                 markersize=17, color=colors_lab[j], label='data')
        ax2.fill_between(diameters_smps.diam_mean, psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :],
                         psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :] +
                         se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :], alpha=0.3,
                         facecolor=colors_lab[j])
        ax2.fill_between(diameters_smps.diam_mean, psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :],
                         psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :] -
                         se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :],
                         where=((psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :] -
                                 se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, :]) > 0), alpha=0.3,
                         facecolor=colors_lab[j])
    handles2, labels2 = ax2.get_legend_handles_labels()

    labs_int = []
    for s, ind in enumerate(labels_u_star_intervals):
        labs_int.append(labels_u_star_intervals[s] + ',' + str(
            nb_samples_psd_data_smps_wd_u_star_avg_dlogd[1].iloc[s, 0]))
    labs_int_reg = labs_int
    print(labs_int_reg)
    if lab_var_top == 'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)' or lab_var_top == 'dN/dln$\mathregular{D_i}$ (# m⁻³)' or lab_var_top == 'd|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)':
        loc_legend1 = 'lower left'
        loc_legend2 = 3
        box1 = (0.0008, 0.0008)
        box2 = (0.02, 0.02)
        ncol = 2
    else:
        loc_legend1 = 'lower right'
        loc_legend2 = 4
        box1 = (1, 0.0008)
        box2 = (0.99, 0.3)
        ncol=2
    legend2 = ax2.legend(handles2,labs_int_reg,
                         title='u$_{*}$ (ms⁻¹), Nb. samples',
                         title_fontsize=17, framealpha=1, frameon=True, fontsize=17, markerscale=1,
                         handlelength=1,handletextpad=0.1, columnspacing=0.3,borderaxespad=0.05, loc=loc_legend1, bbox_to_anchor=box1, ncol=ncol)
    leg_lines = legend2.get_lines()
    # change the line width for the legend
    for line in legend2.get_lines():
        line.set_linewidth(4.0)
    #if title=='Diffusive flux':
        #ax2.axvline(x=diameters_smps.diam_mean[2], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
        #ax2.axvline(x=diameters_smps.diam_mean[13], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)

# Bottom subplots
    ax3 = all_axes[2]  #left panel Morocco
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.shape[0]):
        ax3.plot(diameterss.diam_mean[33:58], crust_wet_renorm,
                 color='grey',linestyle='dotted',lw=3)
        ax3.plot(diameterss.diam_mean[33:58], crust_dry_renorm,
                 color='black',linestyle='dotted',lw=3)
        ax3.plot(diameterss.diam_mean[33:58], sed_surf_wet_renorm,
                 color='grey',lw=3)
        ax3.plot(diameterss.diam_mean[33:58], sed_surf_dry_renorm,
                 color='black',lw=3)

        ax3.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
                 markersize=17, color=colors_lab[j])
        ax3.fill_between(diameters.diam_mean,
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :] +
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :], alpha=0.3,
                         facecolor=colors_lab[j])
        ax3.fill_between(diameters.diam_mean,
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :] -
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :], where=((
                                                                                                                   psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[
                                                                                                                   j,
                                                                                                                   :] -
                                                                                                                   se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[
                                                                                                                   j,
                                                                                                                   :]) > 0),
                         alpha=0.3, facecolor=colors_lab[j])
    if title=='Diffusive flux':
        ax3.axvline(x=diameters.diam_mean[5], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        ax3.axvline(x=diameters.diam_mean[14], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
    i=1
    ax4 = all_axes[3] #Right panel Iceland
    for j in range(psd_data_smps_wd_u_star_avg_dlogd_norm_lim[1].shape[0]):
        ax4.plot(diameterss.diam_mean[33:58], surf_wet_renorm,
                 color='grey',lw=3)
        ax4.plot(diameterss.diam_mean[33:58], surf_dry_renorm,
                 color='black',lw=3)
        ax4.plot(diameters_smps.diam_mean, psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                 markersize=14, color=colors_lab[j])
        ax4.fill_between(diameters_smps.diam_mean,
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] +
                         se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :], alpha=0.3,
                         facecolor=colors_lab[j])
        ax4.fill_between(diameters_smps.diam_mean,
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                         se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :], where=((
                                                                                                             psd_data_smps_wd_u_star_avg_dlogd_norm_lim[
                                                                                                                 i].iloc[
                                                                                                             j, :] -
                                                                                                             se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[
                                                                                                                 i].iloc[
                                                                                                             j, :]) > 0),
                         alpha=0.3, facecolor=colors_lab[j])
    for s,ax in enumerate(all_axes):
        if s<2:
            ax.set_ylim(ymin_top, ymax_top)
            ax.set_title(titles_subplots[s], fontsize=25)
            ax.set_ylabel(lab_var_top, fontsize=25)
            ax.set_xscale('log')
            ax.set_yscale('log')
        else:
            ax.set_ylim(ymin_bottom, ymax_bottom)
            ax.set_ylabel(lab_var_bottom, fontsize=25)
            ax.set_xscale('log')
            ax.yaxis.set_minor_locator(AutoMinorLocator())
        ax.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=25)
        ax.set_xlim(0.18, 43) #(0.01,43)
        plt.rc('ytick', labelsize=21)
        plt.rc('xtick', labelsize=21)
        ax.grid(b=True, which='major', color='k', linestyle='-')
        ax.grid(b=True, which='minor', color='grey', linestyle='--')
        # ax1.title.set_text(titles_subplots[i])
        #ax1.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=22)
    if title=='Diffusive flux':
        ax4.axvline(x=diameters_smps.diam_mean[2], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        ax4.axvline(x=diameters_smps.diam_mean[11], color='darkred', linestyle='dashed', linewidth=4, zorder=0)

    # Extra subplots
    ax5 = extra_axes[0]
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.shape[0]):
        ax5.plot(diameterss.diam_mean[33:58], crust_wet_renorm,
                 color='grey',linestyle='dotted',lw=3)
        ax5.plot(diameterss.diam_mean[33:58], crust_dry_renorm,
                 color='black',linestyle='dotted',lw=3)
        ax5.plot(diameterss.diam_mean[33:58], sed_surf_wet_renorm,
                 color='grey',lw=3)
        ax5.plot(diameterss.diam_mean[33:58], sed_surf_dry_renorm,
                 color='black',lw=3)

        ax5.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
                 markersize=17, color=colors_lab[j])
        ax5.fill_between(diameters.diam_mean,
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :] +
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :], alpha=0.3,
                         facecolor=colors_lab[j])
        ax5.fill_between(diameters.diam_mean,
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :] -
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :], where=((
                                                                                                                   psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[
                                                                                                                   j,
                                                                                                                   :] -
                                                                                                                   se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[
                                                                                                                   j,
                                                                                                                   :]) > 0),
                         alpha=0.3, facecolor=colors_lab[j])

    ax6 = extra_axes[1] #Right panel Iceland
    for j in range(psd_data_smps_wd_u_star_avg_dlogd_norm_lim[1].shape[0]):
        ax6.plot(diameterss.diam_mean[33:58], surf_wet_renorm,
                 color='grey',lw=3)
        ax6.plot(diameterss.diam_mean[33:58], surf_dry_renorm,
                 color='black',lw=3)

        ax6.plot(diameters_smps.diam_mean, psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                 markersize=17, color=colors_lab[j])
        ax6.fill_between(diameters_smps.diam_mean,
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] +
                         se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :], alpha=0.3,
                         facecolor=colors_lab[j])
        ax6.fill_between(diameters_smps.diam_mean,
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                         se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :], where=((
                                                                                                             psd_data_smps_wd_u_star_avg_dlogd_norm_lim[
                                                                                                                 i].iloc[
                                                                                                             j, :] -
                                                                                                             se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[
                                                                                                                 i].iloc[
                                                                                                             j, :]) > 0),
                         alpha=0.3, facecolor=colors_lab[j])
    for s, ax10 in enumerate(extra_axes):
        ax10.set_ylim(ymin_bottom, ymax_bottom)
        ax10.set_xlim(0.18, 43)  # (0.01,43)
        plt.rc('ytick', labelsize=21)
        plt.rc('xtick', labelsize=21)
        ax10.grid(b=True, which='major', color='k', linestyle='-')
        ax10.grid(b=True, which='minor', color='grey', linestyle='--')
        ax10.set_xscale('log')
        ax10.set_yscale('log')
        ax10.grid(b=True, which='major', color='k', linestyle='-')
        ax10.grid(b=True, which='minor', color='grey', linestyle='--')

        # ax1.title.set_text(titles_subplots[i])


    fig.text(0.074, 0.89, '(a)', fontsize=26)
    fig.text(0.515, 0.89, '(b)', fontsize=26)
    fig.text(0.074, 0.472, '(c)', fontsize=26)
    fig.text(0.515, 0.472, '(d)', fontsize=26)
    if title=='Diffusive flux' and lab_var_top == 'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)':
        title='Number diffusive flux'
    elif title=='Diffusive flux' and lab_var_top == 'd$\mathregular{F_m}$/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)':
        title='Mass diffusive flux'
    fig.suptitle(title, fontsize=29, y=0.95)
    fig.tight_layout()
    fig.set_size_inches(14, 13)
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=200)


plot_comparison_morocco_iceland('Diffusive flux',
                                'd$\mathregular{F_m}$/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)',
                                'Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$',diameterss,crust_dry_renorm,crust_wet_renorm,sed_surf_dry_renorm,sed_surf_wet_renorm,surf_dry_renorm,surf_wet_renorm,
                                F_diffusive_mass_u_star_avg_dlogd,
                                se_F_diffusive_mass_u_star_avg_dlogd,
                                F_diffusive_mass_wd_u_star_avg_dlogd_iceland_com,
                                se_F_diffusive_mass_wd_u_star_avg_dlogd_iceland_com,
                                F_diffusive_mass_u_star_avg_dlogd_norm_lim,
                                se_F_diffusive_mass_u_star_avg_dlogd_norm_lim,
                                F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com,
                                se_F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com,
                                nb_samples_F_diffusive_mass_u_star_avg_dlogd,
                                nb_samples_F_diffusive_mass_wd_u_star_avg_dlogd_iceland_com,
                                diameters_aggreg_mor,diameters_aggreg_iceland, u_star_la_ice,
                                path_folder, 'Fm_Morocco_Iceland_integrated_resolution_with_soils')