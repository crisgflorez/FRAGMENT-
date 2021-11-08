#!/usr/bin/python

import os, sys
import numpy as np 
import pandas as pd
import re
import scipy
from scipy import optimize
import config
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
## Turn interactive plotting off
#plt.ioff()

def read_SANTRI(unit, date, rem, fname):
    ''' read raw data from original SANTRI file'''
    print('reading data from file')
    suffix = '.TXT'
    yymmdd = str(date - 20000000)
    mname = './SANTRI' + str(unit) + '/M' + yymmdd + suffix
    with open(mname, 'r') as file:
        lines_all = file.readlines()
        header = lines_all.pop(0)
        header = header[:-1]
        head = header.split(',')
        #print(head)
        #print(rem)
        for val in rem: 
            head.remove(val)
            
        lines_clean_tmp = [l.replace(',\n','') for l in lines_all]
        lines_clean = [l.replace('\n','') for l in lines_clean_tmp]
        del lines_clean_tmp
        lines = []
        for i,l in enumerate(lines_clean):
            lines.append(l.split(","))
           
        vardict = {'vars': head}
        np.save(fname, vardict)
    return lines, vardict

def fill_lines(data, fname):
    ''' make lines all have the same lengths by filling with zeros'''
    print('fill in lines')
    rlen = []
    [rlen.append(len(l)) for l in data]
    #print(rlen)
    if len(set(rlen)) > 2: 
        print('WATCH OUT: more than two different line lengths')
    
    fill_vec = [0]*(max(rlen)-min(rlen))
    [l.extend(fill_vec) for l in data[:] if len(l) < max(rlen)]
    np.savez_compressed(fname, datakey=data) 
    return data
        
def check_dt(data, cunit, fname, fnamet, fnameit):
    ''' check for missing time steps and fill if any '''
    datetimestr = [p1 + " " + p2 for p1,p2 in zip(list(data[:,1]),list(data[:,2]))]    
    dtime = pd.to_datetime(datetimestr)   
    dtime = np.array(dtime,dtype='datetime64[s]')
    dt = dtime[1:] - dtime[:-1]
    #icheck = [i for i,e in enumerate(dt) if e != np.timedelta64(1,'s')]   # returns all occurrences
    icheck = np.argmax(dt > np.timedelta64(1,'s'))  # returns only first occurrence
    while (icheck):
        print(icheck)
        missing = dtime[icheck] + np.timedelta64(1,'s') + np.arange(int(dt[icheck]/np.timedelta64(1,'s'))-1)
        mdate = [np.datetime_as_string(m)[:10] for m in missing]
        mdate = [c.replace('-', '/') for c in mdate]
        mdate = [c.replace('/0', '/') for c in mdate]   # for consistency with SANTRI time stamps
        mtime = [np.datetime_as_string(m)[11:20] for m in missing]
        fill_vec = ['nan']*(len(data[1])-3) 
        missing_arr = [ np.array([str(cunit), md, mt] + fill_vec) for md,mt in zip(mdate,mtime) ]
        #print(missing_arr)
        data = np.insert(data,icheck+1,missing_arr,axis = 0)
        #data.insert(icheck+1,missing_arr)      
        #print(data[icheck:icheck+3])
        icheck = np.argmax(dt[icheck+1:] > np.timedelta64(1,'s')) 
 
    np.savez_compressed(fname, datakey=data)
    del data 
    datain = np.load(fname, allow_pickle=True)
    data = datain['datakey'][()]    # do this for consistency (there are probably better ways)
    print("dimensions of data array: " + str(np.shape(data)))
    print("total time interval:      " +  str(sum(dt)))
    if (np.shape(data)[0] != sum(dt).astype(int)+1) : 
        print("Problem after filling missing time steps")
        sys.exit(1) 
    ## --- create minute-time array for later 
    dtime = pd.to_datetime(dtime)
    dtime_imin = []
    [dtime_imin.append(i) for i,t in enumerate(dtime) if t.second == 0]
    dtime_min = dtime[dtime_imin]
    dtint_min = int((dtime_min[-1] - dtime_min[0]).total_seconds()/60)
    #print(len(dtime_min))
    #print(dtint_min)
    if (len(dtime_min) != dtint_min+1) : 
        print("Problem with minute datetime array")
        sys.exit(1) 
        
    np.savez_compressed(fnamet, datakey=dtime_min)
    np.savez_compressed(fnameit, datakey=dtime_imin)
    del dtime_min
    del dtime_imin
    dtime_min = np.load(fnamet, allow_pickle=True)
    dtime_min = dtime_min['datakey'][()]       
    dtime_imin = np.load(fnameit, allow_pickle=True)
    dtime_imin = dtime_imin['datakey'][()]           
    return data, dtime_min, dtime_imin    

def assign_vars(data, vardict, fname):
    ''' assign line entries to variables in dictionary '''
    print('assign variables')
    var = dict()
    varlist = [x.strip() for x in vardict.get('vars')]
    val = []
    for i,v in enumerate(varlist): 
        var[v] = list(zip(*data))[i]

    return var  

    
if __name__ == '__main__':
    #main(sys.argv) 
# --- get raw data --- 
    fname_raw = config.fname_raw + str(config.unit) + "_" + str(config.date) + ".npz"
    fname_dict = config.fname_raw + str(config.unit) + "_vardict.npy"
    try:
        npdict = np.load(fname_dict, allow_pickle=True)
        print("Got " + fname_dict + " from file")
        vardict = npdict.item()
        dkey = np.load(fname_raw)
        print("Got " + fname_raw + " from file")        
        datanp = dkey['datakey'][()]
        data = list(datanp)
    except: 
        data, vardict = read_SANTRI(config.unit, config.date, config.rem, fname_dict)
        #print(data[3659])
        data = fill_lines(data, fname_raw)
        
## --- correct for missing time steps ---        
    fname_data = config.fname_raw + str(config.unit) + "_data_corr.npz"   
    fname_dtimem = config.fname_raw + str(config.unit) + "_dtime_min.npz"   
    fname_dtimemi = config.fname_raw + str(config.unit) + "_dtime_imin.npz"   
    try: 
        datain = np.load(fname_data, allow_pickle=True)
        print("Got " + fname_data + " from file")   
        data_corr = datain['datakey'][()]
        dtime_min = np.load(fname_dtimem, allow_pickle=True)
        dtime_min = dtime_min['datakey'][()]                   
        dtime_imin = np.load(fname_dtimemi, allow_pickle=True)
        dtime_imin = dtime_imin['datakey'][()]           
    except:
        data_corr, dtime_min, dtime_imin = check_dt(np.array(data), config.unit, fname_data, fname_dtimem, fname_dtimemi)
        
                
# --- split data into variables ---        
    fname_vars = config.fname_raw + str(config.unit) + "_vars.npz"        
    var = assign_vars(data_corr, vardict, fname_vars)
        
# --- get bin size 
    sensig = [key for key, value in var.items() if 'sensorsignal' in key.lower()]
    varbackup = var
    for sig in sensig:
        print(sig)
        bin_diam = np.zeros((7, len(var['Time(HH:MM:SS)'])))   # lower bin diameter limits [um]
        bin_avg  = np.zeros((6, len(var['Time(HH:MM:SS)'])))    # average bin diameter [um]
        for l in range(7): 
            bin_diam[l,:] = np.sqrt(4.*config.aperture*config.bin_levs[l]/np.array(var[sig]).astype('float')/config.pi)  
            bin_avg[l-1,:] = (bin_diam[l,:] - bin_diam[l-1,:])/(np.log(bin_diam[l,:]) - np.log(bin_diam[l-1,:]))            
            
        key = 'BinDiam' + sig[-1] 
        var[key] = bin_diam
        key = 'BinAvg' + sig[-1]         
        bin_avg = bin_avg[::-1,:]     # reverse array to sort from large to small to match saltation counts per bin (1 - largest, 7 - smallest)
        var[key] = bin_avg
        del bin_avg

    for sensor in ['A', 'B', 'C', 'D']: 
        print(sensor)
        
        regex = re.compile('bin[2-6]count_' + sensor.lower())
        bincounts = [key for key, value in var.items() if re.match(regex,key.lower()) ]
        print(bincounts)
        flux_den  = np.zeros((5, len(var['Time(HH:MM:SS)'])))   # leave out smallest and largest bin [kg m-2 s-1]
        bin_avg = var['BinAvg'+sensor]
        for l in range(5): 
            ibin = [bin for bin in bincounts if str(l+2) in bin ]
            print(l, ibin)
            flux_den[l,:] = np.array(var[ibin[0]]).astype('float')*2650.*config.pi/6.*((1.e-6*var['BinAvg' + sensor][l,:])**3.)/config.area
            indf = np.where(flux_den[l,:] > 5.)   # exclude values > 1 kg m-2 s-1
            indb = np.where(bin_avg[l,:] > config.xcut[l]) 
            print(l, indf, indb)
            bin_avg[l,np.concatenate((np.array(indb),np.array(indf)),1)] = float('NaN')
            flux_den[l,np.concatenate((np.array(indb),np.array(indf)),1)] = float('NaN')

        var['FluxDen' + sensor] = flux_den
        var['BinAvg'+sensor] = bin_avg
        flux_den_total = np.nansum(flux_den, axis=0)   # kg m-2 s-1 
        var['FluxDenTot' + sensor] = flux_den_total

     
    varcount = [key for key in list(var.keys())[4:] if 'count' in key.lower() ]
    #print(varcount)
    varnocount = (list(var.keys())[4:])
    for key in varcount: 
        varnocount.remove(key) 
    #print(varnocount)    
       
    for key in varcount: 
        val = np.zeros((len(dtime_min),1))
        for i,tmin in enumerate(dtime_min):
            val[i] = np.nansum(np.array(var[key][dtime_imin[i]-59:dtime_imin[i]+1]).astype('float'))
        var[key + '_min'] = val
        del val 

    for key in varnocount: 
        val = np.zeros((len(dtime_min),1))
        for i,tmin in enumerate(dtime_min):
            val[i] = np.nansum(np.array(var[key][dtime_imin[i]-59:dtime_imin[i]+1]).astype('float'))
            #if key == 'WindSpeed(ms)': 
                #get wind speed std and max
        var[key + '_min'] = val
        del val 
        
# Calculate flux 
    var['heightA'] = config.heightA
    var['heightB'] = config.heightB
    var['heightC'] = config.heightC
    var['heightD'] = config.heightD
    heights = list(set([config.heightA, config.heightB, config.heightC, config.heightD]))
    
    regex = re.compile('fluxdentot[a-z]_min')
    fluxden = [key for key in var.keys() if re.match(regex, key.lower()) ]
    for lower in fluxden: 
        for upper in fluxden: 
            Q = np.nan*np.zeros((1,len(dtime_min))) 
            coefs = np.nan*np.zeros((2,len(dtime_min)))
            key_id = lower[-5] + upper[-5]            
#            print(key_id)
#            print( var['height'+lower[-5]],  var['height'+upper[-5]] )             
            if ( var['height'+lower[-5]] < var['height'+upper[-5]] ):      
#               print( var['height'+lower[-5]],  var['height'+upper[-5]] ) 
               ind = np.where(var[upper] < var[lower])
               coefs[1,:] =  np.squeeze(np.log(var[lower])-np.log(var[upper]))/(var['height'+upper[-5]] - var['height'+lower[-5]])
               coefs[0,:] = np.squeeze(var[upper])/np.exp(-var['height'+upper[-5]]*coefs[1,:])
               Q = coefs[0,:]/coefs[1,:]/60.    # kg m-1 s-1
               var['Qcoefs_'+key_id] = coefs
               var['Q_'+key_id] = Q
               
          
    def func(z, a, b):
        return a*np.exp(-b*z)
    
    coefs_I = np.nan*np.zeros((2,len(dtime_min)))
    coefs_II = np.nan*np.zeros((2,len(dtime_min)))
    Q_I = np.nan*np.zeros((1,len(dtime_min)))     
    upper = 'FluxDenTotA_min'
    middle = 'FluxDenTotB_min'
    lower = ['FluxDenTotC_min', 'FluxDenTotD_min']
    for i, tmin in enumerate(dtime_min): 
       xdata = np.array(heights)
       ydata = np.concatenate([var[lower[0]][i], var[middle][i], var[upper][i]])
       if ( ydata[0] > ydata[1] ) and ( ydata[1] > ydata[2] ):
          try: 
              out = scipy.optimize.curve_fit(func, xdata, ydata) 
              coefs_I[:,i] = out[0] 
              del out 
          except RuntimeError: 
              print("Error: Curve fit I without result", i, tmin)
              coefs_I[:,i] = np.nan 
       else: 
          print("Flux profile not recognizable")
          coefs_I[:,i] = np.nan
       ydata = np.concatenate([var[lower[1]][i], var[middle][i], var[upper][i]])
       if ( ydata[0] > ydata[1] ) and ( ydata[1] > ydata[2] ):
          try: 
              out = scipy.optimize.curve_fit(func, xdata, ydata) 
              coefs_II[:,i] = out[0]
              del out  
          except RuntimeError: 
              print("Error: Curve fit II without result", i, tmin)
              coefs_II[:,i] = np.nan 
       else: 
          print("Flux profile not recognizable")
          coefs_II[:,i] = np.nan 
          
    Q_I = coefs_I[0,:]/coefs_I[1,:]/60.    # kg m-1 s-1
    Q_II = coefs_II[0,:]/coefs_II[1,:]/60.    # kg m-1 s-1

    var['Qcoefs_ABC'] = coefs_I
    var['Qcoefs_ABD'] = coefs_II
    var['Q_ABC'] = Q_I
    var['Q_ABD'] = Q_II

# PLOT DATA 
    f, (ax0, ax1) = plt.subplots(2,1, sharex='col')
    x = var['Time(HH:MM:SS)']
    x_min = dtime_min
#    plotvar = var['WindSpeed(ms)']
#    line[0], = plt.plot(x, plotvar, label='WindSpeed')
#    plotvar = var['WindSpeed(ms)_min']
#    line[1], = plt.plot(xmin, plotvar, label='WindSpeed_min')
#    plt.savefig('SANTRI_'+conf.unit+'_'+conf.date+'_windspeed.png')
    ax0.plot(x, var['WindSpeed(ms)'], linewidth=0.7)
    ax1.plot(x, var['V_Bat(V)'], linewidth=0.7)
  
#    ax0.set_title('WindSpeed(ms)', fontsize=8)
#    ax1.set_title('V_Bat(V)', fontsize=8)

    plt.xlabel('Date', fontsize=10)
    ax0.set_ylabel('WindSpeed(ms)', fontsize=10)
    ax1.set_ylabel('V_Bat(V)', fontsize=10)
 
    plt.savefig('SANTRI'+str(config.unit)+'_'+str(config.date)+'.png', dpi=300)

