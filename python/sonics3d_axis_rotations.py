import pandas as pd
import numpy as np
from datetime import timedelta


def first_rotation(sonics3d_avg15min, sonics3d):
    sonics3d_first_rotation = pd.DataFrame()

    theta_1m = np.arctan2(sonics3d_avg15min.v01, sonics3d_avg15min.u01)
    theta_1m.loc[theta_1m.index[
                     -1] + 1] = np.nan  # We need to add a nan in the last timestep to later propagate the theta_1m until the last value
    theta_1m = theta_1m.resample('20L').pad()  # pad method: propagate last valid observation forward to next valid
    theta_1m = theta_1m[:-1]
    theta_1m.index = theta_1m.index - timedelta(minutes=15)
    theta_3m = np.arctan2(sonics3d_avg15min.v03, sonics3d_avg15min.u03)
    theta_3m.loc[theta_3m.index[
                     -1] + 1] = np.nan  # We need to add a nan in the last timestep to later propagate the theta_1m until the last value
    theta_3m = theta_3m.resample('20L').pad()
    theta_3m = theta_3m[:-1]
    theta_3m.index = theta_3m.index - timedelta(minutes=15)

    sonics3d_first_rotation['u01'] = sonics3d.u01 * np.cos(theta_1m) + sonics3d.v01 * np.sin(theta_1m)
    sonics3d_first_rotation['v01'] = -sonics3d.u01 * np.sin(theta_1m) + sonics3d.v01 * np.cos(theta_1m)
    sonics3d_first_rotation['w01'] = sonics3d.w01

    sonics3d_first_rotation['u03'] = sonics3d.u03 * np.cos(theta_3m) + sonics3d.v03 * np.sin(theta_3m)
    sonics3d_first_rotation['v03'] = -sonics3d.u03 * np.sin(theta_3m) + sonics3d.v03 * np.cos(theta_3m)
    sonics3d_first_rotation['w03'] = sonics3d.w03
    return sonics3d_first_rotation


def second_rotation(sonics3d_avg15min, sonics3d_first_rotation, sonics3d_first_rotation_avg15min):
    sonics3d_second_rotation = pd.DataFrame()

    phi_1m = np.arctan2(sonics3d_avg15min.w01, sonics3d_first_rotation_avg15min.u01)
    phi_1m.loc[phi_1m.index[
                   -1] + 1] = np.nan  # We need to add a nan in the last timestep to later propagate the theta_1m until the last value
    phi_1m = phi_1m.resample('20L').pad()  # pad method: propagate last valid observation forward to next valid
    phi_1m = phi_1m[:-1]
    phi_1m.index = phi_1m.index - timedelta(minutes=15)
    phi_3m = np.arctan2(sonics3d_avg15min.w03, sonics3d_first_rotation_avg15min.u03)
    phi_3m.loc[phi_3m.index[
                   -1] + 1] = np.nan  # We need to add a nan in the last timestep to later propagate the theta_1m until the last value
    phi_3m = phi_3m.resample('20L').pad()
    phi_3m = phi_3m[:-1]
    phi_3m.index = phi_3m.index - timedelta(minutes=15)
    sonics3d_second_rotation['u01'] = sonics3d_first_rotation.u01 * np.cos(
        phi_1m) + sonics3d_first_rotation.w01 * np.sin(phi_1m)
    sonics3d_second_rotation['v01'] = sonics3d_first_rotation.v01
    sonics3d_second_rotation['w01'] = -sonics3d_first_rotation.u01 * np.sin(
        phi_1m) + sonics3d_first_rotation.w01 * np.cos(phi_1m)

    sonics3d_second_rotation['u03'] = sonics3d_first_rotation.u03 * np.cos(
        phi_3m) + sonics3d_first_rotation.w03 * np.sin(phi_3m)
    sonics3d_second_rotation['v03'] = sonics3d_first_rotation.v03
    sonics3d_second_rotation['w03'] = -sonics3d_first_rotation.u03 * np.sin(
        phi_3m) + sonics3d_first_rotation.w03 * np.cos(phi_3m)
    return sonics3d_second_rotation