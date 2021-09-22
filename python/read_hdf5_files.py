#!/usr/bin/env python
import pandas as pd
import datetime
from datetime import datetime
import numpy as np
import h5py
import datetime
from datetime import datetime
from datetime import timedelta
from calendar import monthrange

##Functions to read hdf5 files created in the compact
def read_hdf5_fidas(path_fidas_file):
    """This function allows to read a hdf5 file containing the data of the fidas """
    print(path_fidas_file)
    fidas_object = h5py.File(path_fidas_file)  # Open the object h5 (my file)
    fidas_object.visititems(lambda name,obj:print(name, obj)) #this is to explore the content of h5 file
    groups = list(fidas_object.keys())   #list of groups contained in my file. In our case only ['FIDAS 1 UP']
    group_fidas = fidas_object.get(groups[0]) #Access to the second hierarchy level through group key ['FIDAS 1 UP']
    datasets_names = list(group_fidas.keys()) #List of the names of the datasets contained in ['FIDAS 1 UP']

    #Fidas 1: timestamp
    timestamp_fidas = np.array(group_fidas['Timestamp'])
    timestamp_fidas = timestamp_fidas.tolist()
    timestamp_fidas = [timestamp_fidas[i].decode() for i in range(len(timestamp_fidas))]
    timestamp_fidas = [datetime.strptime(timestamp_fidas[i], '%d/%m/%Y %H:%M:%S') for i in range(len(timestamp_fidas))]

    #Fidas 1: status variables (0 or 1)
    status_and_op_datasets_fidas=list(range(17))
    st_var = datasets_names[20:29]
    status_and_op_values_fidas = pd.DataFrame()

    for idx, value in enumerate(st_var):
        status_and_op_datasets_fidas[idx]= group_fidas.get(value)
        print("Dataset "+value+ " has the attributes"+ str(list(status_and_op_datasets_fidas[idx].attrs.keys())))
        legend_st_datasets = status_and_op_datasets_fidas[idx].attrs.get(list(status_and_op_datasets_fidas[idx].attrs.keys())[0])
        print(legend_st_datasets)
        status_and_op_values_fidas[value]=np.array(status_and_op_datasets_fidas[idx])

    status_and_op_values_fidas.index=timestamp_fidas

    if len(np.where(status_and_op_values_fidas == 1)[0]) > 0:
        print('###########################################################################')
        print('############################### WARNING ###################################')
        print('Some status variables show non valid values')
        print(status_and_op_values_fidas.iloc[np.where(status_and_op_values_fidas == 1)])
        print('###########################################################################')
        print('###########################################################################')

    #Fidas 1: operating parameters (values of the status variables)
    indexes= [2,3,16,17,18,19]
    op_var = (np.array(datasets_names))[indexes]
    for idx, value in enumerate(op_var):
        status_and_op_datasets_fidas[idx+9]= group_fidas.get(value)
        print("Dataset "+value+ " has the attributes"+ str(list(status_and_op_datasets_fidas[idx+9].attrs.keys())))
        units_op_datasets = status_and_op_datasets_fidas[idx+9].attrs.get(list(status_and_op_datasets_fidas[idx+9].attrs.keys())[0])
        print(units_op_datasets)
        status_and_op_values_fidas[value]=np.array(group_fidas[value])

    status_and_op_values_fidas = status_and_op_values_fidas.reindex(pd.date_range(start=status_and_op_values_fidas.index[0], end=status_and_op_values_fidas.index[-1],
                                                    freq='1s'))  # Filling the gaps with NaN


    #Fidas 1: meteo variables
    indexes= [0,12,14]
    meteo_var = (np.array(datasets_names))[indexes]
    meteo_datasets_fidas=list(range(3))
    meteo_values_fidas=pd.DataFrame()

    for idx, value in enumerate(meteo_var):
        meteo_datasets_fidas[idx]= group_fidas.get(value)
        print("Dataset "+value+ " has the attributes"+ str(list(meteo_datasets_fidas[idx].attrs.keys())))
        units_meteo_datasets = meteo_datasets_fidas[idx].attrs.get(list(meteo_datasets_fidas[idx].attrs.keys())[0])
        print(units_meteo_datasets)
        meteo_values_fidas[value]=np.array(group_fidas[value])

    meteo_values_fidas.index=timestamp_fidas
    meteo_values_fidas = meteo_values_fidas.reindex(pd.date_range(start=meteo_values_fidas.index[0], end=meteo_values_fidas.index[-1],
                                                    freq='1s'))  # Filling the gaps with NaN

    #Fidas 1: size distribution and Cn
    indexes= [13,1,11]
    size_dist_var = (np.array(datasets_names))[indexes]
    size_dist_datasets_fidas=list(range(3))

    for idx, value in enumerate(size_dist_var):
        size_dist_datasets_fidas[idx]= group_fidas.get(value)
        print("Dataset "+value+ " has the attributes"+ str(list(size_dist_datasets_fidas[idx].attrs.keys())))
        if value == "Range":
            print("Attribute legend in Range is: " + str(group_fidas.get(value).attrs.get(list(group_fidas.get(value).attrs.keys())[1])))
        else:
            leg_size_dist_datasets = size_dist_datasets_fidas[idx].attrs.get(list(size_dist_datasets_fidas[idx].attrs.keys())[0])
            print(leg_size_dist_datasets)

        if value == "Size Dist":
            size_dist_values_fidas = pd.DataFrame(np.array(group_fidas[value]))
        else:
            size_dist_values_fidas[value] = np.array(group_fidas[value])

    size_dist_values_fidas.index=timestamp_fidas
    size_dist_values_fidas = size_dist_values_fidas.reindex(pd.date_range(start=size_dist_values_fidas.index[0], end=size_dist_values_fidas.index[-1],
                                                    freq='1s'))  # Filling the gaps with NaN

    #Fidas 1: Range intervals
    Range_fidas_dataset= group_fidas.get("Range")  #Access to a dataset called Range contained in group FIDAS 1 UP
    Attr_range_fidas=list(Range_fidas_dataset.attrs.keys()) #Name of the attributes contained in the dataset Range. In our case: intervals and legend
    Intervals_fidas = Range_fidas_dataset.attrs.get(Attr_range_fidas[0])

    if size_dist_values_fidas.Range[0] == 0:  #If this value is 0 means we are in range 0.18-18// if values is 1 range 0.4-40
        rang = 0 #First row of Intervals_fidas1 --> Range 0.18-18
    else:
        rang = 1 #Second row of Intervals_fidas1 --> Range 0.4-40

    diameters_fidas = pd.DataFrame()
    diameters_fidas['diam_min'] = Intervals_fidas[rang, 0:78]
    diameters_fidas['diam_mean'] = [((Intervals_fidas[rang,idx+1]-Intervals_fidas[rang,idx])/2+Intervals_fidas[rang,idx]) for idx in range(len(diameters_fidas))]
    diameters_fidas['diam_max'] = Intervals_fidas[rang, 1:79]

    if rang == 1:
        diameters_fidas.iloc[65:78,] = np.nan

    #Fidas 1: PM values
    indexes= list(range(4,11))
    PM_var = (np.array(datasets_names))[indexes]
    PM_datasets_fidas=list(range(9))
    PM_values_fidas=pd.DataFrame()

    for idx, value in enumerate(PM_var):
        PM_datasets_fidas[idx]= group_fidas.get(value)
        print("Dataset "+value+ " has the attributes"+ str(list(PM_datasets_fidas[idx].attrs.keys())))
        leg_PM_datasets = PM_datasets_fidas[idx].attrs.get(list(PM_datasets_fidas[idx].attrs.keys())[0])
        print(leg_PM_datasets)
        PM_values_fidas[value]=np.array(group_fidas[value])

    PM_values_fidas.index=timestamp_fidas
    PM_values_fidas = PM_values_fidas.reindex(pd.date_range(start=PM_values_fidas.index[0], end=PM_values_fidas.index[-1],
                                                    freq='1s'))  # Filling the gaps with NaN
    return status_and_op_values_fidas, meteo_values_fidas, size_dist_values_fidas, PM_values_fidas, diameters_fidas


def read_hdf5_welas(path_welas_file):
    """This function allows to read a hdf5 file containing the data of the welas """
    promo_object = h5py.File(path_welas_file)  # Open the object h5 (my file)
    promo_object.visititems(lambda name,obj:print(name, obj)) #this is to explore the content of h5 file
    groups = list(promo_object.keys())   #list of groups contained in my file.
    group_promo = promo_object.get(groups[0]) #Access to the second hierarchy level through group key
    datasets_names_promo = list(group_promo.keys()) #List of the names of the datasets contained

    #PROMO: timestamp
    timestamp_promo = np.array(group_promo['Timestamp'])
    timestamp_promo = timestamp_promo.tolist()
    timestamp_promo = [timestamp_promo[i].decode() for i in range(len(timestamp_promo))]
    timestamp_promo = [datetime.strptime(timestamp_promo[i], '%d/%m/%Y %H:%M:%S') for i in range(len(timestamp_promo))]

    #PROMO: TCP
    TCP_dataset_PROMO= group_promo.get("TCP")
    print("Dataset "+"TCP"+ " has the attributes"+ str(list(TCP_dataset_PROMO.attrs.keys())))
    Attr_TCP_datasets = TCP_dataset_PROMO.attrs.get(list(TCP_dataset_PROMO.attrs.keys())[0])
    print(Attr_TCP_datasets)
    TCP_values_PROMO = pd.DataFrame()
    TCP_values_PROMO["TCP"]=np.array(group_promo["TCP"])
    TCP_values_PROMO.index=timestamp_promo
    TCP_values_PROMO = TCP_values_PROMO.reindex(pd.date_range(start=TCP_values_PROMO.index[0], end=TCP_values_PROMO.index[-1],
                                                    freq='1s'))  # Filling the gaps with NaN
    #PROMO: Size Dist
    Size_dist_dataset_PROMO= group_promo.get("Size Dist")
    Attr_size_dist_PROMO = list(Size_dist_dataset_PROMO.attrs.keys())  # Name of the attributes contained in the dataset Size Dist. In our case: intervals and Units
    print("Dataset "+"Size Dist"+ " has the attributes"+ str(list(Size_dist_dataset_PROMO.attrs.keys())))
    print("Attribute "+Attr_size_dist_PROMO[1]+ " in Size Dist is"+ str(Size_dist_dataset_PROMO.attrs.get(list(Size_dist_dataset_PROMO.attrs.keys())[1])))

    Size_dist_values_PROMO=pd.DataFrame(np.array(group_promo["Size Dist"]))
    Size_dist_values_PROMO.index=timestamp_promo
    Size_dist_values_PROMO = Size_dist_values_PROMO.reindex(pd.date_range(start=Size_dist_values_PROMO.index[0], end=Size_dist_values_PROMO.index[-1],
                                                    freq='1s'))  # Filling the gaps with NaN

    #Welas reports particles between 0.29 to 17 micrometers (57 intervals). There are extra columns that we should delete
    Size_dist_values_PROMO = Size_dist_values_PROMO.drop(Size_dist_values_PROMO.columns[57:],
                                axis=1)  # Delete last columns containing accumulated sum of psd

    #We calculate the total amount of particles and we call it "Cn" (new column of dataframe Size_dist_values_PROMO)
    Size_dist_values_PROMO['Cn'] = Size_dist_values_PROMO.iloc[:, :].sum(axis=1)

    Intervals_promo = Size_dist_dataset_PROMO.attrs.get(Attr_size_dist_PROMO[0])
    diameters_promo = pd.DataFrame()
    diameters_promo['diam_min'] = Intervals_promo[0:57]
    diameters_promo['diam_mean'] = [((Intervals_promo[idx + 1] - Intervals_promo[idx]) / 2 + Intervals_promo[idx]) for idx in range(len(diameters_promo))]
    diameters_promo['diam_max'] = Intervals_promo[1:58]

    return TCP_values_PROMO, Size_dist_values_PROMO, diameters_promo

#path_fidas_file='/home/bscuser/Documents/Iceland_campaign/fidas1_upper/20210810/100821_F1_UP.h5'
#/home/Earth/cgonzal6/Documents/Cristina/tests_fidas/post19nov2020/fidas1/hdf5/
#status_and_op_values_fidas, meteo_values_fidas, size_dist_values_fidas, PM_values_fidas, diameters_fidas = read_hdf5_fidas(path_fidas_file)
#path_welas_file='/home/Earth/cgonzal6/Documents/Cristina/tests_fidas/post19nov2020/promo/hdf5/220421_PROMO.h5'
#TCP_values_PROMO, Size_dist_values_PROMO, diameters_promo=read_hdf5_welas(path_welas_file)