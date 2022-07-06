#!/usr/bin/env python
##Program to read and plot the files from FIDAS (minute data)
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

def read_hdf5_fidas(path_dia_fidas1):
    ###FIDAS 1_UP_ hdf5 data (1 value every second)
    #path_dia_fidas1 = '/home/Earth/cgonzal6/Documents/Cristina/testTCA/new_files/161120_F1_UP.h5'
    print(path_dia_fidas1)
    fidas1_object = h5py.File(path_dia_fidas1)  # Open the object h5 (my file)
    fidas1_object.visititems(lambda name,obj:print(name, obj)) #this is to explore the content of h5 file
    groups = list(fidas1_object.keys())   #list of groups contained in my file. In our case only ['FIDAS 1 UP']
    group_fidas1 = fidas1_object.get(groups[0]) #Access to the second hierarchy level through group key ['FIDAS 1 UP']
    datasets_names = list(group_fidas1.keys()) #List of the names of the datasets contained in ['FIDAS 1 UP']

    #Fidas 1: timestamp
    if path_dia_fidas1=='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/original_files/fidas1_upper/20210830/300821_F1_UP.h5' or path_dia_fidas1=='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/original_files/fidas2_lower/20210830/300821_F2_DOWN.h5':
        Timestamp1=(np.array(group_fidas1['Timestamp'][0:8217])).tolist()
        Timestamp1 =[Timestamp1[i].decode() for i in range(len(Timestamp1))]
        Timestamp1 = [datetime.strptime(Timestamp1[i], '%d/%m/%Y %H:%M:%S') for i in range(len(Timestamp1))]
        Timestamp1.append(datetime(2021, 8, 30, 16, 7, 57))
        Timestamp1.append(datetime(2021, 8, 30, 16, 7, 58))
        Timestamp1.append(datetime(2021, 8, 30, 16, 7, 59))
        Timestamp2=(np.array(group_fidas1['Timestamp'][8220:])).tolist()
        Timestamp2 =[Timestamp2[i].decode() for i in range(len(Timestamp2))]
        Timestamp2 = [datetime.strptime(Timestamp2[i], '%d/%m/%Y %H:%M:%S') for i in range(len(Timestamp2))]
        Timestamp_FIDAS1 = Timestamp1+Timestamp2
    elif path_dia_fidas1=='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/original_files/fidas1_upper/20210829/290821_F1_UP.h5' or path_dia_fidas1=='/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/original_files/fidas2_lower/20210829/290821_F2_DOWN.h5':
        Timestamp1 = (np.array(group_fidas1['Timestamp'][0:116])).tolist()
        Timestamp1 =[Timestamp1[i].decode() for i in range(len(Timestamp1))]
        Timestamp1 = [datetime.strptime(Timestamp1[i], '%d/%m/%Y %H:%M:%S') for i in range(len(Timestamp1))]
        Timestamp1_1=pd.date_range(start='29/08/2021 00:09:00', end='29/08/2021 00:09:24', freq='S')
        Timestamp1_1=Timestamp1_1.strftime('%d/%m/%Y %H:%M:%S')
        Timestamp1_1 = [datetime.strptime(Timestamp1_1[i], '%d/%m/%Y %H:%M:%S') for i in range(len(Timestamp1_1))]

        Timestamp2_1=pd.date_range(start='29/08/2021 00:18:09', end='29/08/2021 00:18:35', freq='S')
        Timestamp2_1=Timestamp2_1.strftime('%d/%m/%Y %H:%M:%S')
        Timestamp2_1 = [datetime.strptime(Timestamp2_1[i], '%d/%m/%Y %H:%M:%S') for i in range(len(Timestamp2_1))]
        Timestamp2=(np.array(group_fidas1['Timestamp'][168:])).tolist()
        Timestamp2 =[Timestamp2[i].decode() for i in range(len(Timestamp2))]
        Timestamp2 = [datetime.strptime(Timestamp2[i], '%d/%m/%Y %H:%M:%S') for i in range(len(Timestamp2))]

        Timestamp_FIDAS1 = Timestamp1 + Timestamp1_1+Timestamp2_1+Timestamp2
    elif path_dia_fidas1 == '/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/original_files/fidas1_upper/20210827/270821_F1_UP.h5' or path_dia_fidas1 == '/esarchive/scratch/cgonzal6/FRAGMENT_ICELAND/data_organized/original_files/fidas2_lower/20210827/270821_F2_DOWN.h5':
        Timestamp1 = (np.array(group_fidas1['Timestamp'][0:38650])).tolist()
        Timestamp1 =[Timestamp1[i].decode() for i in range(len(Timestamp1))]
        Timestamp1 = [datetime.strptime(Timestamp1[i], '%d/%m/%Y %H:%M:%S') for i in range(len(Timestamp1))]
        Timestamp1_1=pd.date_range(start='27/08/2021 22:40:00', end='27/08/2021 22:40:24', freq='S')
        Timestamp1_1=Timestamp1_1.strftime('%d/%m/%Y %H:%M:%S')
        Timestamp1_1 = [datetime.strptime(Timestamp1_1[i], '%d/%m/%Y %H:%M:%S') for i in range(len(Timestamp1_1))]

        Timestamp2_1=pd.date_range(start='27/08/2021 22:45:02', end='27/08/2021 22:45:50', freq='S')
        Timestamp2_1=Timestamp2_1.strftime('%d/%m/%Y %H:%M:%S')
        Timestamp2_1 = [datetime.strptime(Timestamp2_1[i], '%d/%m/%Y %H:%M:%S') for i in range(len(Timestamp2_1))]
        Timestamp2=(np.array(group_fidas1['Timestamp'][38724:])).tolist()
        Timestamp2 =[Timestamp2[i].decode() for i in range(len(Timestamp2))]
        Timestamp2 = [datetime.strptime(Timestamp2[i], '%d/%m/%Y %H:%M:%S') for i in range(len(Timestamp2))]
        Timestamp_FIDAS1 = Timestamp1 + Timestamp1_1+Timestamp2_1+Timestamp2
    else:
        Timestamp_FIDAS1 = np.array(group_fidas1['Timestamp'])
        Timestamp_FIDAS1 = Timestamp_FIDAS1.tolist()
        Timestamp_FIDAS1 = [Timestamp_FIDAS1[i].decode() for i in range(len(Timestamp_FIDAS1))]
        Timestamp_FIDAS1 = [datetime.strptime(Timestamp_FIDAS1[i], '%d/%m/%Y %H:%M:%S') for i in range(len(Timestamp_FIDAS1))]

    #Fidas 1: status variables (0 or 1)
    status_and_op_datasets_FIDAS1=list(range(17))
    st_var = datasets_names[20:29]
    status_and_op_values_FIDAS1 = pd.DataFrame()

    for idx, value in enumerate(st_var):
        status_and_op_datasets_FIDAS1[idx]= group_fidas1.get(value)
        print("Dataset "+value+ " has the attributes"+ str(list(status_and_op_datasets_FIDAS1[idx].attrs.keys())))
        legend_st_datasets = status_and_op_datasets_FIDAS1[idx].attrs.get(list(status_and_op_datasets_FIDAS1[idx].attrs.keys())[0])
        print(legend_st_datasets)
        status_and_op_values_FIDAS1[value]=np.array(status_and_op_datasets_FIDAS1[idx])

    #Fidas 1: operating parameters (values of the status variables)
    indexes= [2,3,16,17,18,19]
    op_var = (np.array(datasets_names))[indexes]
    for idx, value in enumerate(op_var):
        status_and_op_datasets_FIDAS1[idx+9]= group_fidas1.get(value)
        print("Dataset "+value+ " has the attributes"+ str(list(status_and_op_datasets_FIDAS1[idx+9].attrs.keys())))
        units_op_datasets = status_and_op_datasets_FIDAS1[idx+9].attrs.get(list(status_and_op_datasets_FIDAS1[idx+9].attrs.keys())[0])
        print(units_op_datasets)
        status_and_op_values_FIDAS1[value]=np.array(group_fidas1[value])

    status_and_op_values_FIDAS1.index=Timestamp_FIDAS1

    #Fidas 1: meteo variables
    indexes= [0,12,14]
    meteo_var = (np.array(datasets_names))[indexes]
    meteo_datasets_FIDAS1=list(range(3))
    meteo_values_FIDAS1=pd.DataFrame()

    for idx, value in enumerate(meteo_var):
        meteo_datasets_FIDAS1[idx]= group_fidas1.get(value)
        print("Dataset "+value+ " has the attributes"+ str(list(meteo_datasets_FIDAS1[idx].attrs.keys())))
        units_meteo_datasets = meteo_datasets_FIDAS1[idx].attrs.get(list(meteo_datasets_FIDAS1[idx].attrs.keys())[0])
        print(units_meteo_datasets)
        meteo_values_FIDAS1[value]=np.array(group_fidas1[value])

    meteo_values_FIDAS1.index=Timestamp_FIDAS1

    #Fidas 1: size distribution and Cn
    indexes= [13,1,11]
    size_dist_var = (np.array(datasets_names))[indexes]
    size_dist_datasets_FIDAS1=list(range(3))

    for idx, value in enumerate(size_dist_var):
        size_dist_datasets_FIDAS1[idx]= group_fidas1.get(value)
        print("Dataset "+value+ " has the attributes"+ str(list(size_dist_datasets_FIDAS1[idx].attrs.keys())))
        if value == "Range":
            print("Attribute legend in Range is: " + str(group_fidas1.get(value).attrs.get(list(group_fidas1.get(value).attrs.keys())[1])))
        else:
            leg_size_dist_datasets = size_dist_datasets_FIDAS1[idx].attrs.get(list(size_dist_datasets_FIDAS1[idx].attrs.keys())[0])
            print(leg_size_dist_datasets)

        if value == "Size Dist":
            size_dist_values_FIDAS1 = pd.DataFrame(np.array(group_fidas1[value]))
        else:
            size_dist_values_FIDAS1[value] = np.array(group_fidas1[value])

    size_dist_values_FIDAS1.index=Timestamp_FIDAS1


    #Fidas 1: Range intervals
    Range_FIDAS1_dataset= group_fidas1.get("Range")  #Access to a dataset called Range contained in group FIDAS 1 UP
    Attr_range_fidas1=list(Range_FIDAS1_dataset.attrs.keys()) #Name of the attributes contained in the dataset Range. In our case: intervals and legend
    Intervals_fidas1 = Range_FIDAS1_dataset.attrs.get(Attr_range_fidas1[0])

    if size_dist_values_FIDAS1.Range[0] == 0:  #If this value is 0 means we are in range 0.18-18// if values is 1 range 0.4-40
        rang = 0 #First row of Intervals_fidas1 --> Range 0.18-18
    else:
        rang = 1 #Second row of Intervals_fidas1 --> Range 0.4-40

    diameters_fidas1 = pd.DataFrame()
    diameters_fidas1['diam_min'] = Intervals_fidas1[rang, 0:78]
    diameters_fidas1['diam_mean'] = [((Intervals_fidas1[rang,idx+1]-Intervals_fidas1[rang,idx])/2+Intervals_fidas1[rang,idx]) for idx in range(len(diameters_fidas1))]
    diameters_fidas1['diam_max'] = Intervals_fidas1[rang, 1:79]

    if rang == 1:
        diameters_fidas1.iloc[65:78,] = np.nan

    #Fidas 1: PM values
    indexes= list(range(4,11))
    PM_var = (np.array(datasets_names))[indexes]
    PM_datasets_FIDAS1=list(range(9))
    PM_values_FIDAS1=pd.DataFrame()

    for idx, value in enumerate(PM_var):
        PM_datasets_FIDAS1[idx]= group_fidas1.get(value)
        print("Dataset "+value+ " has the attributes"+ str(list(PM_datasets_FIDAS1[idx].attrs.keys())))
        leg_PM_datasets = PM_datasets_FIDAS1[idx].attrs.get(list(PM_datasets_FIDAS1[idx].attrs.keys())[0])
        print(leg_PM_datasets)
        PM_values_FIDAS1[value]=np.array(group_fidas1[value])

    PM_values_FIDAS1.index=Timestamp_FIDAS1

    return status_and_op_values_FIDAS1,meteo_values_FIDAS1, size_dist_values_FIDAS1, PM_values_FIDAS1, diameters_fidas1

#status_and_op_values_FIDAS1, meteo_values_FIDAS1, size_dist_values_FIDAS1, PM_values_FIDAS1, Intervals_fidas1 = read_hdf5_fidas1_up('/home/Earth/cgonzal6/Documents/Cristina/testTCA/post19nov2020/fidas1/11/231120_F1_UP.h5')

####################################################
####################################################

def read_hdf5_fidas2_down(path_dia_fidas2):
    ###FIDAS 2_DOWN_ hdf5 data (1 value every second)
    #path_dia_fidas2 = '/home/Earth/cgonzal6/Documents/Cristina/testTCA/new_files/241120_F2_DOWN.h5'
    fidas2_object = h5py.File(path_dia_fidas2)  # Open the object h5 (my file)
    fidas2_object.visititems(lambda name,obj:print(name, obj)) #this is to explore the content of h5 file
    groups = list(fidas2_object.keys())   #list of groups contained in my file. In our case only ['FIDAS 2 DOWN']
    group_fidas2 = fidas2_object.get(groups[0]) #Access to the second hierarchy level through group key ['FIDAS 2 DOWN']
    datasets_names = list(group_fidas2.keys()) #List of the names of the datasets contained in ['FIDAS 2 DOWN']

    #Fidas 2: timestamp
    Timestamp_FIDAS2 = np.array(group_fidas2['Timestamp'])
    Timestamp_FIDAS2 = Timestamp_FIDAS2.tolist()
    Timestamp_FIDAS2 = [Timestamp_FIDAS2[i].decode() for i in range(len(Timestamp_FIDAS2))]
    Timestamp_FIDAS2 = [datetime.strptime(Timestamp_FIDAS2[i], '%d/%m/%Y %H:%M:%S') for i in range(len(Timestamp_FIDAS2))]

    #Fidas 2: status variables (0 or 1)
    status_and_op_datasets_FIDAS2=list(range(17))
    st_var = datasets_names[22:31]
    status_and_op_values_FIDAS2 = pd.DataFrame()

    for idx, value in enumerate(st_var):
        status_and_op_datasets_FIDAS2[idx]= group_fidas2.get(value)
        print("Dataset "+value+ " has the attributes"+ str(list(status_and_op_datasets_FIDAS2[idx].attrs.keys())))
        legend_st_datasets = status_and_op_datasets_FIDAS2[idx].attrs.get(list(status_and_op_datasets_FIDAS2[idx].attrs.keys())[0])
        print(legend_st_datasets)
        status_and_op_values_FIDAS2[value]=np.array(status_and_op_datasets_FIDAS2[idx])

    status_and_op_values_FIDAS2.index=Timestamp_FIDAS2

    #Fidas 2: operating parameters (values of the status variables)
    indexes= [2,3,18, 19, 20, 21, 31, 32]
    op_var = (np.array(datasets_names))[indexes]
    for idx, value in enumerate(op_var):
        status_and_op_datasets_FIDAS2[idx+9]= group_fidas2.get(value)
        print("Dataset "+value+ " has the attributes"+ str(list(status_and_op_datasets_FIDAS2[idx+9].attrs.keys())))
        units_op_datasets = status_and_op_datasets_FIDAS2[idx+9].attrs.get(list(status_and_op_datasets_FIDAS2[idx+9].attrs.keys())[0])
        print(units_op_datasets)
        status_and_op_values_FIDAS2[value]=np.array(group_fidas2[value])

    #Fidas 2: meteo variables
    indexes= [0,14,16]
    meteo_var = (np.array(datasets_names))[indexes]
    meteo_datasets_FIDAS2=list(range(3))
    meteo_values_FIDAS2=pd.DataFrame()

    for idx, value in enumerate(meteo_var):
        meteo_datasets_FIDAS2[idx]= group_fidas2.get(value)
        print("Dataset "+value+ " has the attributes"+ str(list(meteo_datasets_FIDAS2[idx].attrs.keys())))
        units_meteo_datasets = meteo_datasets_FIDAS2[idx].attrs.get(list(meteo_datasets_FIDAS2[idx].attrs.keys())[0])
        print(units_meteo_datasets)
        meteo_values_FIDAS2[value]=np.array(group_fidas2[value])

    meteo_values_FIDAS2.index=Timestamp_FIDAS2

    #Fidas 2: size distribution and Cn
    indexes= [15,1,13]
    size_dist_var = (np.array(datasets_names))[indexes]
    size_dist_datasets_FIDAS2=list(range(3))

    for idx, value in enumerate(size_dist_var):
        size_dist_datasets_FIDAS2[idx]= group_fidas2.get(value)
        print("Dataset "+value+ " has the attributes"+ str(list(size_dist_datasets_FIDAS2[idx].attrs.keys())))
        if value== "Range":
            print("Attribute legend in Range is: " + str(group_fidas2.get(value).attrs.get(list(group_fidas2.get(value).attrs.keys())[1])))
        else:
            leg_size_dist_datasets = size_dist_datasets_FIDAS2[idx].attrs.get(list(size_dist_datasets_FIDAS2[idx].attrs.keys())[0])
            print(leg_size_dist_datasets)

        if value=="Size Dist":
            size_dist_values_FIDAS2 = pd.DataFrame(np.array(group_fidas2[value]))
        else:
            size_dist_values_FIDAS2[value] = np.array(group_fidas2[value])

    size_dist_values_FIDAS2.index=Timestamp_FIDAS2


    #Fidas 2: Range intervals
    Range_FIDAS2_dataset= group_fidas2.get("Range")  #Access to a dataset called Range contained in group FIDAS 2 DOWN
    Attr_range_fidas2=list(Range_FIDAS2_dataset.attrs.keys()) #Name of the attributes contained in the dataset Range. In our case: intervals and legend
    Intervals_fidas2 = Range_FIDAS2_dataset.attrs.get(Attr_range_fidas2[0])
    diameters_range0=Intervals_fidas2[0,]
    diameters_range0_mean_val=[((diameters_range0[idx+1]-diameters_range0[idx])/2+diameters_range0[idx]) for idx in range(len(diameters_range0)-1)]
    diameters_range1=Intervals_fidas2[1,]
    diameters_range1_mean_val=[((diameters_range1[idx+1]-diameters_range1[idx])/2+diameters_range1[idx]) for idx in range(len(diameters_range1)-1)]

    #Fidas 2: PM values
    indexes= list(range(4,13))
    PM_var = (np.array(datasets_names))[indexes]
    PM_datasets_FIDAS2=list(range(9))
    PM_values_FIDAS2=pd.DataFrame()

    for idx, value in enumerate(PM_var):
        PM_datasets_FIDAS2[idx]= group_fidas2.get(value)
        print("Dataset "+value+ " has the attributes"+ str(list(PM_datasets_FIDAS2[idx].attrs.keys())))
        leg_PM_datasets = PM_datasets_FIDAS2[idx].attrs.get(list(PM_datasets_FIDAS2[idx].attrs.keys())[0])
        print(leg_PM_datasets)
        PM_values_FIDAS2[value]=np.array(group_fidas2[value])

    PM_values_FIDAS2.index=Timestamp_FIDAS2
    return status_and_op_values_FIDAS2, meteo_values_FIDAS2, size_dist_values_FIDAS2, PM_values_FIDAS2, Intervals_fidas2


#status_and_op_values_FIDAS2, meteo_values_FIDAS2, size_dist_values_FIDAS2, PM_values_FIDAS2, Intervals_fidas2 = read_hdf5_fidas2_down()



####################################################
####################################################

def read_hdf5_promo(path_dia_promo):
    ###PROMO hdf5 data (1 value every second)
    #path_dia_promo = '/home/Earth/cgonzal6/Documents/Cristina/testTCA/new_files/241120_PROMO.h5'
    promo_object = h5py.File(path_dia_promo)  # Open the object h5 (my file)
    promo_object.visititems(lambda name,obj:print(name, obj)) #this is to explore the content of h5 file
    groups = list(promo_object.keys())   #list of groups contained in my file. In our case only ['FIDAS 2 DOWN']
    group_promo = promo_object.get(groups[0]) #Access to the second hierarchy level through group key ['FIDAS 2 DOWN']
    datasets_names_promo = list(group_promo.keys()) #List of the names of the datasets contained in ['FIDAS 2 DOWN']

    #PROMO: timestamp
    Timestamp_PROMO = np.array(group_promo['Timestamp'])
    Timestamp_PROMO = Timestamp_PROMO.tolist()
    Timestamp_PROMO = [Timestamp_PROMO[i].decode() for i in range(len(Timestamp_PROMO))]
    Timestamp_PROMO = [datetime.strptime(Timestamp_PROMO[i], '%d/%m/%Y %H:%M:%S') for i in range(len(Timestamp_PROMO))]

    #PROMO: TCP
    TCP_dataset_PROMO= group_promo.get("TCP")
    print("Dataset "+"TCP"+ " has the attributes"+ str(list(TCP_dataset_PROMO.attrs.keys())))
    Attr_TCP_datasets = TCP_dataset_PROMO.attrs.get(list(TCP_dataset_PROMO.attrs.keys())[0])
    print(Attr_TCP_datasets)
    TCP_values_PROMO = pd.DataFrame()
    TCP_values_PROMO["TCP"]=np.array(group_promo["TCP"])
    TCP_values_PROMO.index=Timestamp_PROMO

    #PROMO: Size Dist
    Size_dist_dataset_PROMO= group_promo.get("Size Dist")
    Attr_size_dist_PROMO = list(Size_dist_dataset_PROMO.attrs.keys())  # Name of the attributes contained in the dataset Size Dist. In our case: intervals and Units
    print("Dataset "+"Size Dist"+ " has the attributes"+ str(list(Size_dist_dataset_PROMO.attrs.keys())))
    print("Attribute "+Attr_size_dist_PROMO[1]+ " in Size Dist is"+ str(Size_dist_dataset_PROMO.attrs.get(list(Size_dist_dataset_PROMO.attrs.keys())[1])))

    Size_dist_values_PROMO=pd.DataFrame(np.array(group_promo["Size Dist"]))
    Size_dist_values_PROMO.index=Timestamp_PROMO

    Intervals_promo = Size_dist_dataset_PROMO.attrs.get(Attr_size_dist_PROMO[0])
    diameters_promo = pd.DataFrame()
    diameters_promo['diam_min'] = Intervals_promo[0:57]
    diameters_promo['diam_mean'] = [((Intervals_promo[idx + 1] - Intervals_promo[idx]) / 2 + Intervals_promo[idx]) for idx in range(len(diameters_promo))]
    diameters_promo['diam_max'] = Intervals_promo[1:58]

    return TCP_values_PROMO, Size_dist_values_PROMO, diameters_promo

#TCP_values_PROMO, Size_dist_values_PROMO, Intervals_promo = read_hdf5_promo()


########################################################################################################
# daily plot x==1; monthly plot x==2; hourly plot x==3
x = 1

# Select observations between two datetimes
#datalogger8=datalogger1.loc['2019-09-08 00:00:00':'2019-09-09 00:00:00']
if x == 1:
    hours = md.HourLocator(interval=2) #interval=2 means mark every two hours at 00min
    dateFmt = md.DateFormatter('%d%b %H:%M')
    xlocator = md.HourLocator(interval=1) #interval=1 means mark every hour

if x == 2:
    hours = md.DayLocator(interval=1) #mark every day at 00min
    dateFmt = md.DateFormatter('%d%b')
    xlocator = md.HourLocator(byhour=[12]) #Limits the datetimes to those whose hours are equal to 12

if x == 3:
    hours = md.MinuteLocator(interval=30)
    dateFmt = md.DateFormatter('%d%b %H:%M')
    xlocator = md.MinuteLocator(byminute=[0, 15, 30, 45], interval=1)
############################################################################################################

def plot_variables(dataframe1,dataframe2,name_var):

    fig, ax3 = plt.subplots()
    #plt.scatter(L01.index, L01, label='L at 1m', marker='.',s=2, color='red')
    #plt.scatter(L03.index, L03, label='L at 3m', marker='.',s=2, color='orange')
    plt.plot(dataframe1.index, dataframe1[name_var], '.-', markersize=2, label=name_var, color='red')
    plt.plot(dataframe2.index, dataframe2[name_var], '.-', markersize=2, label=name_var, color='blue')
    #plt.plot(dataframe.index, L03, '.-', markersize=2, label='L at 3m', color='orange')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(dataframe1.index[0], dataframe1.index[len(dataframe1.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    plt.tight_layout()
    fig.set_size_inches(16, 10)


#PM_fidas1_hdf5_avg2min = PM_values_FIDAS1.resample('2min').mean() #from 00:00:00.00 to 00:14:59.98
#PM_fidas2_hdf5_avg2min = PM_values_FIDAS2.resample('2min').mean() #from 00:00:00.00 to 00:14:59.98
#PM_promo_hdf5_avg2min = PM_values_FIDAS2.resample('2min').mean() #from 00:00:00.00 to 00:14:59.98

def plot_PM_values_fidas1(PM_fidas1_hdf5):

    fig, ax3 = plt.subplots()
    #if (PM_fidas1_hdf5.equals(PM_fidas1_hdf5_avg1min)):
    #    PM_fidas1_hdf5 = PM_fidas1_hdf5.iloc[1:611]
    # ax1=plt.subplot(4, 3, 2)
    #plt.scatter(datalogger1.index, datalogger1['w01'], label='w01 at 1m', marker='.',s=2)
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM1'], label='PM1',marker='.', s=2, color='red')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM2,5'], marker='.',s=2, color='orange',label='PM2,5')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM4'],  marker='.',s=2, color='blue', label='PM4')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM10'],  marker='.',s=2, color='magenta',label='PM10')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PMtot'],  marker='.',s=2, color='grey',label='PMtot')
    plt.plot(PM_fidas1_hdf5.index, PM_fidas1_hdf5['PM1'], '.-', markersize=2, color='red', label='PM1_fidas1_hdf5_2minavg')
    plt.plot(PM_fidas1_hdf5.index, PM_fidas1_hdf5['PM2.5'], '.-', markersize=2, color='orange',label='PM2,5_fidas1_hdf5_2minavg')
    #plt.plot(PM_fidas1_hdf5.index, PM_fidas1_hdf5['PM?']*1000, '.-', markersize=2,color='blue', label='PM?_fidas1_hdf5_1min_avg*1000')
    plt.plot(PM_fidas1_hdf5.index, PM_fidas1_hdf5['PM10'], '.-', markersize=2, color='magenta',label='PM10_fidas1_hdf5_2minavg')
    plt.plot(PM_fidas1_hdf5.index, PM_fidas1_hdf5['PMtot'], '.-', markersize=2, color='grey',label='PMtot_fidas1_hdf5_2minavg')
    #plt.plot(friction_velocity_EC.index, friction_velocity_EC['u*_3m_surf'], '.-', markersize=2, label='u*_3m_surf')
    #plt.ylim(-10, 10) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('µg/m³',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(PM_fidas1_hdf5.index[0], PM_fidas1_hdf5.index[len(PM_fidas1_hdf5.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    plt.tight_layout()
    fig.set_size_inches(16, 10)

def plot_PM_movavg_values_fidas1(PM_fidas1_hdf5):

    fig, ax3 = plt.subplots()
    #if (PM_fidas1_hdf5.equals(PM_fidas1_hdf5_avg1min)):
    #    PM_fidas1_hdf5 = PM_fidas1_hdf5.iloc[1:611]
    # ax1=plt.subplot(4, 3, 2)
    #plt.scatter(datalogger1.index, datalogger1['w01'], label='w01 at 1m', marker='.',s=2)
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM1'], label='PM1',marker='.', s=2, color='red')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM2,5'], marker='.',s=2, color='orange',label='PM2,5')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM4'],  marker='.',s=2, color='blue', label='PM4')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM10'],  marker='.',s=2, color='magenta',label='PM10')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PMtot'],  marker='.',s=2, color='grey',label='PMtot')
    #Size_dist_values_PROMO[18]
    plt.plot(PM_fidas1_hdf5.index, PM_fidas1_hdf5[18], '.-', markersize=2, color='red',
             label='channel_18')

    #plt.plot(PM_fidas1_hdf5.index, PM_fidas1_hdf5['PM1 (movavg)'], '.-', markersize=2, color='red', label='PM1 (movavg)_fidas1_hdf5')
    #plt.plot(PM_fidas1_hdf5.index, PM_fidas1_hdf5['PM2.5 (movavg)'], '.-', markersize=2, color='orange',label='PM2.5 (movavg)_fidas1_hdf5')
    #plt.plot(PM_fidas1_hdf5.index, PM_fidas1_hdf5['PM?']*1000, '.-', markersize=2,color='blue', label='PM?_fidas1_hdf5_1min_avg*1000')
    #plt.plot(PM_fidas1_hdf5.index, PM_fidas1_hdf5['PM4 (movavg)'], '.-', markersize=2, color='blue',label='PM4 (movavg)_fidas1_hdf5')
    #plt.plot(PM_fidas1_hdf5.index, PM_fidas1_hdf5['PM10(movavg)'], '.-', markersize=2, color='magenta',label='PM10(movavg)_fidas1_hdf5')
    #plt.plot(PM_fidas1_hdf5.index, PM_fidas1_hdf5['PMtot (movavg)'], '.-', markersize=2, color='grey',label='PMtot (movavg)_fidas1_hdf5')
    #plt.plot(friction_velocity_EC.index, friction_velocity_EC['u*_3m_surf'], '.-', markersize=2, label='u*_3m_surf')
    #plt.ylim(-10, 10) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('µg/m³',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(PM_fidas1_hdf5.index[0], PM_fidas1_hdf5.index[len(PM_fidas1_hdf5.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    plt.tight_layout()
    fig.set_size_inches(16, 10)


def plot_PM_values_fidas2(PM_fidas2_hdf5):

    fig, ax3 = plt.subplots()
    #if (PM_fidas1_hdf5.equals(PM_fidas1_hdf5_avg1min)):
    #    PM_fidas1_hdf5 = PM_fidas1_hdf5.iloc[1:611]
    # ax1=plt.subplot(4, 3, 2)
    #plt.scatter(datalogger1.index, datalogger1['w01'], label='w01 at 1m', marker='.',s=2)
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM1'], label='PM1',marker='.', s=2, color='red')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM2,5'], marker='.',s=2, color='orange',label='PM2,5')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM4'],  marker='.',s=2, color='blue', label='PM4')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM10'],  marker='.',s=2, color='magenta',label='PM10')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PMtot'],  marker='.',s=2, color='grey',label='PMtot')
    plt.plot(PM_fidas2_hdf5.index, PM_fidas2_hdf5['PM1'], '.-', markersize=2, color='red', label='PM1_fidas2_hdf5')
    plt.plot(PM_fidas2_hdf5.index, PM_fidas2_hdf5['PM2.5'], '.-', markersize=2, color='orange',label='PM2,5_fidas2_hdf5')
    #plt.plot(PM_fidas1_hdf5.index, PM_fidas1_hdf5['PM?']*1000, '.-', markersize=2,color='blue', label='PM?_fidas1_hdf5_1min_avg*1000')
    plt.plot(PM_fidas2_hdf5.index, PM_fidas2_hdf5['PM10'], '.-', markersize=2, color='magenta',label='PM10_fidas2_hdf5')
    plt.plot(PM_fidas2_hdf5.index, PM_fidas2_hdf5['PMtot'], '.-', markersize=2, color='grey',label='PMtot_fidas2_hdf5')
    #plt.plot(friction_velocity_EC.index, friction_velocity_EC['u*_3m_surf'], '.-', markersize=2, label='u*_3m_surf')
    #plt.ylim(-10, 10) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('µg/m³',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(PM_fidas2_hdf5.index[0], PM_fidas2_hdf5.index[len(PM_fidas2_hdf5.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    plt.tight_layout()
    fig.set_size_inches(16, 10)

def plot_PM_movavg_values_fidas2(PM_fidas2_hdf5):

    fig, ax3 = plt.subplots()
    #if (PM_fidas1_hdf5.equals(PM_fidas1_hdf5_avg1min)):
    #    PM_fidas1_hdf5 = PM_fidas1_hdf5.iloc[1:611]
    # ax1=plt.subplot(4, 3, 2)
    #plt.scatter(datalogger1.index, datalogger1['w01'], label='w01 at 1m', marker='.',s=2)
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM1'], label='PM1',marker='.', s=2, color='red')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM2,5'], marker='.',s=2, color='orange',label='PM2,5')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM4'],  marker='.',s=2, color='blue', label='PM4')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PM10'],  marker='.',s=2, color='magenta',label='PM10')
    #plt.scatter(PM_fidas1.index, PM_fidas1['PMtot'],  marker='.',s=2, color='grey',label='PMtot')
    plt.plot(PM_fidas2_hdf5.index, PM_fidas2_hdf5['PM1 (movavg)'], '.-', markersize=2, color='red', label='PM1 (movavg)_fidas2_hdf5')
    plt.plot(PM_fidas2_hdf5.index, PM_fidas2_hdf5['PM2.5 (movavg)'], '.-', markersize=2, color='orange',label='PM2.5 (movavg)_fidas2_hdf5')
    #plt.plot(PM_fidas1_hdf5.index, PM_fidas1_hdf5['PM?']*1000, '.-', markersize=2,color='blue', label='PM?_fidas1_hdf5_1min_avg*1000')
    plt.plot(PM_fidas2_hdf5.index, PM_fidas2_hdf5['PM4 (movavg)'], '.-', markersize=2, color='blue',label='PM4 (movavg)_fidas2_hdf5')
    plt.plot(PM_fidas2_hdf5.index, PM_fidas2_hdf5['PM10(movavg)'], '.-', markersize=2, color='magenta',label='PM10(movavg)_fidas2_hdf5')
    plt.plot(PM_fidas2_hdf5.index, PM_fidas2_hdf5['PMtot (movavg)'], '.-', markersize=2, color='grey',label='PMtot (movavg)_fidas2_hdf5')
    #plt.plot(friction_velocity_EC.index, friction_velocity_EC['u*_3m_surf'], '.-', markersize=2, label='u*_3m_surf')
    #plt.ylim(-10, 10) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('µg/m³',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.xticks(rotation=30)
    ax3.set_xlim(PM_fidas2_hdf5.index[0], PM_fidas2_hdf5.index[len(PM_fidas2_hdf5.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    plt.tight_layout()
    fig.set_size_inches(16, 10)


#Size_dist_FIDAS1_avg = Size_dist_FIDAS1.mean()
def plot_size_dist(Size_dist_FIDAS1_avg,diameters_range0_mean_val):
    diameters_range0_mean_val=diameters_range0_mean_val[0:64]
    Size_dist_FIDAS1_avg=Size_dist_FIDAS1_avg[0:64]
    fig, ax3 = plt.subplots()
    #plt.scatter(L01.index, L01, label='L at 1m', marker='.',s=2, color='red')
    #plt.scatter(L03.index, L03, label='L at 3m', marker='.',s=2, color='orange')
    plt.plot(diameters_range0_mean_val, Size_dist_FIDAS1_avg, '.-', markersize=2, label='Size dist', color='red')
    #plt.plot(dataframe.index, L03, '.-', markersize=2, label='L at 3m', color='orange')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    ax3.set_xscale('log')
    plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    # plt.title('Info')
    plt.ylabel('',fontsize=16)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.tight_layout()
    fig.set_size_inches(16, 10)

def plot_correlation(dataframe_fidas1,dataframe_fidas2,varname):
    len_dataframe1=len(dataframe_fidas1)
    len_dataframe2=len(dataframe_fidas2)
    if (len_dataframe1!=len_dataframe2) & (len_dataframe1>len_dataframe2):
        dataframe_fidas1=dataframe_fidas1[0:len_dataframe2]
    elif (len_dataframe1!=len_dataframe2) & (len_dataframe2>len_dataframe1):
        dataframe_fidas2 = dataframe_fidas2[0:len_dataframe1]
    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    #plt.scatter(sdir_mean['sdir008'], sdir_mean['sdir01'], marker='.',s=5)
    #plt.scatter(sdir_mean['sdir008'], sdir_mean['sdir02'],  marker='.',s=5)
    #plt.scatter(sdir_mean['sdir01'], sdir_mean['sdir02'],  marker='.',s=5)
    #plt.scatter(sdir_mean['sdir01'], sdir_mean['sdir03'],  marker='.',s=5)
    plt.scatter(dataframe_fidas1[varname], dataframe_fidas2[varname],  marker='.',s=5,label=varname)
    #plt.ylim(0, 360)
    #plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=13)
    plt.title('Correlation')
    plt.ylabel('',fontsize=16)
    plt.xlabel('',fontsize=16)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    plt.tight_layout()
    #fig.set_size_inches(16, 10)
