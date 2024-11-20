import pandas as pd
import numpy as np
from wind_direction_mean_functions import wind_components, wind_direction, mean_sdir, hor_wspd

def declination_correction(sonics3d_original):

    # We calculate the wind direction from u and v components of 3d sonics 50hz
    sdir_01 = wind_direction(sonics3d_original, 'u01', 'v01')
    wspd_hor_01 = hor_wspd(sonics3d_original['u01'], sonics3d_original['v01']) #hor_wspd(sonics3d_original, 'u01', 'v01')
    sdir_03 = wind_direction(sonics3d_original, 'u03', 'v03')
    wspd_hor_03 = hor_wspd(sonics3d_original['u03'], sonics3d_original['v03'])
    sonics3d_sdir = pd.concat([sdir_01, wspd_hor_01, sdir_03, wspd_hor_03], axis=1)
    sonics3d_sdir.columns = ['sdir01', 'wspd_hor_01', 'sdir03', 'wspd_hor_03']
    del sdir_01, wspd_hor_01, sdir_03, wspd_hor_03

    # Coordinates of meteorological tower in Morocco Latitude: 29,82511ºN Longitude: 5.87356ºW .
    ### Declination correction using IGRF (1590-2024) for 01/09/2019 = 1.09° W  changing by  0.14° E per year
    ### Declination ºE is considered as positive, means that the magnetic north is on the right of the true north. True north= 360º - declination
    ### Declination ºW is considered as negative, means that the magnetic north is on the left of the true north. True north= 0º + declination
    ### We want to have our wind direction data referred to true north. So, true north must be 0ºN. We apply the declination correction using IGFR (1590-2024),
    ### Our 1.09º is 0º in the true north system, 2.09º is 1.09º in the true north system ... Wind direction corrected = (our wind direction - 1.09º)
    ### if wind direction corrected is < 0 we add 360º
    sonics3d_sdir['sdir01'] = sonics3d_sdir['sdir01'] - 1.09
    sonics3d_sdir['sdir01'] = np.where((sonics3d_sdir['sdir01'] < 0), (sonics3d_sdir['sdir01'] + 360), sonics3d_sdir['sdir01'])
    sonics3d_sdir['sdir03'] = sonics3d_sdir['sdir03'] - 1.09
    sonics3d_sdir['sdir03'] = np.where((sonics3d_sdir['sdir03'] < 0), (sonics3d_sdir['sdir03'] + 360), sonics3d_sdir['sdir03'])


    # We recalculate the wind components after declination correction
    wind_comp_01= wind_components(sonics3d_sdir.wspd_hor_01, sonics3d_sdir.sdir01)
    sonics3d = sonics3d_original.copy()
    sonics3d['v01'] = wind_comp_01['V']
    sonics3d['u01'] = wind_comp_01['U']
    wind_comp_03= wind_components(sonics3d_sdir.wspd_hor_03, sonics3d_sdir.sdir03)
    sonics3d['v03'] = wind_comp_03['V']
    sonics3d['u03'] = wind_comp_03['U']

    del wind_comp_01, wind_comp_03
    return sonics3d

def filters1b_sonics3d(sonics3d,sonics3d_tson01_mean,sonics3d_tson03_mean):
    #If y=1 means we delete the extreme values if not y=0
    y=0

    #v component of CSAT3B is in reality u component of the wind
    #u component of CSAT3B is in reality v component of the wind
    sonics3d.columns = ['v01', 'v03', 'u01', 'u03', 'w01', 'w03','tson01', 'tson03']

    #According to general convention positive v wind is from the south. So we need to change the sign of v
    sonics3d['v01'] = -sonics3d['v01']
    sonics3d['v03'] = -sonics3d['v03']

    # We calculate the wind direction from u and v components of 3d sonics 50hz
    sdir_01 = wind_direction(sonics3d, 'u01', 'v01')
    wspd_hor_01 = hor_wspd(sonics3d, 'u01', 'v01')
    sdir_03 = wind_direction(sonics3d, 'u03', 'v03')
    wspd_hor_03 = hor_wspd(sonics3d, 'u03', 'v03')
    sonics3d_sdir = pd.concat([sdir_01, wspd_hor_01, sdir_03, wspd_hor_03], axis=1)
    sonics3d_sdir.columns = ['sdir01', 'wspd_hor_01', 'sdir03', 'wspd_hor_03']
    del sdir_01, wspd_hor_01, sdir_03, wspd_hor_03

    # Coordinates of meteorological tower in Morocco Latitude: 29,82511ºN Longitude: 5.87356ºW .
    ### Declination correction using IGRF (1590-2024) for 01/09/2019 = 1.09° W  changing by  0.14° E per year
    ### Declination ºE is considered as positive, means that the magnetic north is on the right of the true north. True north= 360º - declination
    ### Declination ºW is considered as negative, means that the magnetic north is on the left of the true north. True north= 0º + declination
    ### We want to have our wind direction data referred to true north. So, true north must be 0ºN. We apply the declination correction using IGFR (1590-2024),
    ### Our 1.09º is 0º in the true north system, 2.09º is 1.09º in the true north system ... Wind direction corrected = (our wind direction - 1.09º)
    ### if wind direction corrected is < 0 we add 360º
    sonics3d_sdir['sdir01'] = sonics3d_sdir['sdir01'] - 1.09
    sonics3d_sdir['sdir01'] = np.where((sonics3d_sdir['sdir01'] < 0), (sonics3d_sdir['sdir01'] + 360), sonics3d_sdir['sdir01'])
    sonics3d_sdir['sdir03'] = sonics3d_sdir['sdir03'] - 1.09
    sonics3d_sdir['sdir03'] = np.where((sonics3d_sdir['sdir03'] < 0), (sonics3d_sdir['sdir03'] + 360), sonics3d_sdir['sdir03'])


    # We recalculate the wind components after declination correction
    wind_comp_01= wind_components(sonics3d_sdir.wspd_hor_01, sonics3d_sdir.sdir01)
    sonics3d['v01'] = wind_comp_01['V']
    sonics3d['u01'] = wind_comp_01['U']
    wind_comp_03= wind_components(sonics3d_sdir.wspd_hor_03, sonics3d_sdir.sdir03)
    sonics3d['v03'] = wind_comp_03['V']
    sonics3d['u03'] = wind_comp_03['U']

    del wind_comp_01, wind_comp_03

    # We calculate the difference between the instantaneous temperature value and the mean
    sonics3d['tson01_rest'] = sonics3d['tson01'] - sonics3d_tson01_mean
    sonics3d['tson03_rest'] = sonics3d['tson03'] - sonics3d_tson03_mean
    if (y==1):
        ###Limits for u,v and w
        sonics3d['w01'] = np.where(((sonics3d['w01'] < -7.5) | (sonics3d['w01'] > 7.5)), np.nan, sonics3d['w01'])
        sonics3d['w03'] = np.where(((sonics3d['w03'] < -7.5) | (sonics3d['w03'] > 7.5)), np.nan, sonics3d['w03'])

        sonics3d['u01'] = np.where(((sonics3d['u01'] < -40) | (sonics3d['u01'] > 40)), np.nan, sonics3d['u01'])
        sonics3d['u03'] = np.where(((sonics3d['u03'] < -40) | (sonics3d['u03'] > 40)), np.nan, sonics3d['u03'])

        sonics3d['v01'] = np.where(((sonics3d['v01'] < -40) | (sonics3d['v01'] > 40)), np.nan, sonics3d['v01'])
        sonics3d['v03'] = np.where(((sonics3d['v03'] < -40) | (sonics3d['v03'] > 40)), np.nan, sonics3d['v03'])

        ##This criteria says we put a nan when |Ts-Ts.mean.monthly| < 20ºC
        #sonics3d['tson01'] = np.where(((sonics3d['tson01_rest'] >20) | (sonics3d['tson01_rest'] <-20)), np.nan, sonics3d['tson01'])
        #sonics3d['tson03'] = np.where(((sonics3d['tson03_rest'] > 20) | (sonics3d['tson03_rest'] < -20)), np.nan,sonics3d['tson03'])

        #With this criteria we filter values above 60ºC and below 5ºC
        sonics3d['tson01'] = np.where(((sonics3d['tson01'] >60) | (sonics3d['tson01'] <5)), np.nan, sonics3d['tson01'])
        sonics3d['tson03'] = np.where(((sonics3d['tson03'] > 60) | (sonics3d['tson03'] < 5)), np.nan,sonics3d['tson03'])

    return sonics3d
