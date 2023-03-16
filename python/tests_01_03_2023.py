F_diffusive_nb_orig.loc[
    F_diffusive_mass_orig[(F_diffusive_mass_orig.iloc[:, 10:] <= 0).any(axis=1)].index] = np.nan
F_diffusive_mass_orig.loc[F_diffusive_nb_orig[(F_diffusive_nb_orig.iloc[:, 10:] <= 0).any(axis=1)].index] = np.nan
# we filter the rest of the negative values
F_diffusive_nb_orig.loc[F_diffusive_nb_orig[(F_diffusive_nb_orig.iloc[:, 10:] <= 0).any(axis=1)].index] = np.nan
F_diffusive_mass_orig.loc[
    F_diffusive_mass_orig[(F_diffusive_mass_orig.iloc[:, 10:] <= 0).any(axis=1)].index] = np.nan

C_r_nb_upper_inst_F.iloc[F_diffusive_nb_orig.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
C_r_upper_inst_F.iloc[F_diffusive_nb_orig.Cn.isna().to_numpy().nonzero()[0], :] = np.nan
#We remove the two strange timestamps
C_r_nb_upper_inst_F.loc['2019-09-29 02:00:00'] = np.nan
C_r_upper_inst_F.loc['2019-09-29 02:00:00'] = np.nan

#We integrate the bins
C_r_nb_upper_inst_F_aggregate=aggregation_intervals_one_var(C_r_nb_upper_inst_F,diameters_fluxes,nb_group_int,last_col=True)
C_r_upper_inst_F_aggregate=aggregation_intervals_one_var(C_r_upper_inst_F,diameters_fluxes,nb_group_int,last_col=True)
C_r_nb_upper_inst_F_aggregate['Cn'] = C_r_nb_upper_inst_F_aggregate.iloc[:, 0:(C_r_nb_upper_inst_F_aggregate.shape[1])-1].sum(axis=1,min_count=1)
C_r_upper_inst_F_aggregate['Cn_mass'] = C_r_upper_inst_F_aggregate.iloc[:, 0:(C_r_upper_inst_F_aggregate.shape[1])-1].sum(axis=1, min_count=1)


def mean_fidas(u_star_law, psd_dataframe_lowe, psd_dataframe_lower_mas, sdir_avg15min,
               limits_sectors, dlogd,lower_limit_PSD_bin, upper_limit_PSD_bin):
    # psd_dataframe_lower includes a column called 'Cn'
    # psd_dataframe_lower_mass includes a column called 'Cn_mass'

    # haboob on 6th Sept
    # 6/9 16:00h u*=0.59
    # 6/9 16:15h u*=0.49
    # 6/9 16:30h u*=0.424
    # 26/9 15:15h u*=0.426
    # In order to isolate the PSD of the haboob we change artificially the u* of 6/9 16:30h
    # but this does not have an effect on the other figures
    u_star_la = copy.deepcopy(u_star_law)
    u_star_la.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00'] = np.nan
    u_star_la.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] = np.nan

    u_star_law_haboob6sept = copy.deepcopy(u_star_law)
    u_star_law_haboob6sept.loc['2019-09-04 00:00:00+00:00':'2019-09-06 15:30:00+00:00'] = np.nan
    u_star_law_haboob6sept.loc['2019-09-06 18:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    u_star_law_haboob4sept = copy.deepcopy(u_star_law)
    u_star_law_haboob4sept.loc['2019-09-04 00:00:00+00:00':'2019-09-04 19:00:00+00:00'] = np.nan
    u_star_law_haboob4sept.loc['2019-09-04 22:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    # We create intervals of friction velocity
    u_star_la['intervals'] = pd.cut(u_star_la.u_star_law,
                                    bins=[0, 0.05, 0.1, 0.15, 0.20, 0.25, 0.30, 0.35, 0.43]).astype(str)
    u_star_law_haboob6sept['intervals'] = pd.cut(u_star_law_haboob6sept.u_star_law,
                                                 bins=[0.30, 0.35, 0.43, 0.60]).astype(str)
    u_star_law_haboob4sept['intervals'] = pd.cut(u_star_law_haboob4sept.u_star_law,
                                                 bins=[0.20, 0.2728, 0.31, 0.35]).astype(str)

    def timestamps_friction_vel_intervals(u_star_law):
        index_0_005 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.0, 0.05]')[0], 0].index
        index_005_01 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.05, 0.1]')[0], 0].index
        index_01_015 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.1, 0.15]')[0], 0].index
        index_015_02 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.15, 0.2]')[0], 0].index
        index_020_025 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.2, 0.25]')[0], 0].index
        index_025_030 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.25, 0.3]')[0], 0].index
        index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.3, 0.35]')[0], 0].index
        index_035_043 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.35, 0.43]')[0], 0].index

        # We join in a list of list all the timesteps
        indexes_timestamps = []
        indexes_timestamps.append([index_0_005])
        indexes_timestamps.append([index_005_01])
        indexes_timestamps.append([index_01_015])
        indexes_timestamps.append([index_015_02])
        indexes_timestamps.append([index_020_025])
        indexes_timestamps.append([index_025_030])
        indexes_timestamps.append([index_030_035])
        indexes_timestamps.append([index_035_043])
        return indexes_timestamps

    indexes_timestamps = timestamps_friction_vel_intervals(u_star_la)

    def timestamps_friction_vel_intervalshaboob6sept(u_star_law):
        index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.3, 0.35]')[0], 0].index
        index_035_043 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.35, 0.43]')[0], 0].index
        index_043_060 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.43, 0.6]')[0], 0].index
        # We join in a list of list all the timesteps
        indexes_timestamps = []
        indexes_timestamps.append([index_030_035])
        indexes_timestamps.append([index_035_043])
        indexes_timestamps.append([index_043_060])
        return indexes_timestamps

    indexes_timestamps6sept = timestamps_friction_vel_intervalshaboob6sept(u_star_law_haboob6sept)

    def timestamps_friction_vel_intervalshaboob4sept(u_star_law):
        index_030_035 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.2, 0.273]')[0], 0].index
        index_035_043 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.273, 0.31]')[0], 0].index
        index_043_060 = u_star_law.iloc[np.where(u_star_law.intervals == '(0.31, 0.35]')[0], 0].index
        # We join in a list of list all the timesteps
        indexes_timestamps = []
        indexes_timestamps.append([index_030_035])
        indexes_timestamps.append([index_035_043])
        indexes_timestamps.append([index_043_060])
        return indexes_timestamps

    indexes_timestamps4sept = timestamps_friction_vel_intervalshaboob4sept(u_star_law_haboob4sept)

    psd_dataframe_lower = copy.deepcopy(psd_dataframe_lowe)
    psd_dataframe_lower_mass = copy.deepcopy(psd_dataframe_lower_mas)

    # We separate the PSDs of the haboobs and regular PSDs
    psd_dataframe_lower_haboob6sept = copy.deepcopy(psd_dataframe_lower)
    psd_dataframe_lower_haboob6sept.loc['2019-09-04 00:00:00+00:00':'2019-09-06 15:30:00+00:00'] = np.nan
    psd_dataframe_lower_haboob6sept.loc['2019-09-06 18:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    psd_dataframe_lower_haboob4sept = copy.deepcopy(psd_dataframe_lower)
    psd_dataframe_lower_haboob4sept.loc['2019-09-04 00:00:00+00:00':'2019-09-04 19:00:00+00:00'] = np.nan
    psd_dataframe_lower_haboob4sept.loc['2019-09-04 22:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    psd_dataframe_lower.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00'] = np.nan
    psd_dataframe_lower.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] = np.nan

    psd_dataframe_lower_mass_haboob6sept = copy.deepcopy(psd_dataframe_lower_mass)
    psd_dataframe_lower_mass_haboob6sept.loc['2019-09-04 00:00:00+00:00':'2019-09-06 15:30:00+00:00'] = np.nan
    psd_dataframe_lower_mass_haboob6sept.loc['2019-09-06 18:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    psd_dataframe_lower_mass_haboob4sept = copy.deepcopy(psd_dataframe_lower_mass)
    psd_dataframe_lower_mass_haboob4sept.loc['2019-09-04 00:00:00+00:00':'2019-09-04 19:00:00+00:00'] = np.nan
    psd_dataframe_lower_mass_haboob4sept.loc['2019-09-04 22:30:00+00:00':'2019-10-01 08:00:00+00:00'] = np.nan

    psd_dataframe_lower_mass.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00'] = np.nan
    psd_dataframe_lower_mass.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00'] = np.nan

    # Lower fidas per wind direction whole distribution without cutting anything below or upper
    # whole campaign except haboobs
    psd_dataframe_lower_wd, psd_dataframe_lower_wd_dlogd, psd_dataframe_lower_wd_dlogd_norm, psd_dataframe_lower_mass_wd, psd_dataframe_lower_mass_wd_dlogd, psd_dataframe_lower_mass_wd_dlogd_norm = psd_classified_per_wd(
        psd_dataframe_lower, psd_dataframe_lower_mass, sdir_avg15min, limits_sectors, dlogd, '', '',
        only_normalization=True, last_col=True, lower_limit_PSD=False, upper_limit_PSD=False)
    # haboob 4 sept
    psd_dataframe_lower_wd_4, psd_dataframe_lower_wd_dlogd_4, psd_dataframe_lower_wd_dlogd_norm_4, psd_dataframe_lower_mass_wd_4, psd_dataframe_lower_mass_wd_dlogd_4, psd_dataframe_lower_mass_wd_dlogd_norm_4 = psd_classified_per_wd(
        psd_dataframe_lower_haboob4sept, psd_dataframe_lower_mass_haboob4sept, sdir_avg15min, limits_sectors, dlogd, '',
        '',
        only_normalization=True, last_col=True, lower_limit_PSD=False, upper_limit_PSD=False)
    # haboob 6 sept
    psd_dataframe_lower_wd_6, psd_dataframe_lower_wd_dlogd_6, psd_dataframe_lower_wd_dlogd_norm_6, psd_dataframe_lower_mass_wd_6, psd_dataframe_lower_mass_wd_dlogd_6, psd_dataframe_lower_mass_wd_dlogd_norm_6 = psd_classified_per_wd(
        psd_dataframe_lower_haboob6sept, psd_dataframe_lower_mass_haboob6sept, sdir_avg15min, limits_sectors, dlogd, '',
        '',
        only_normalization=True, last_col=True, lower_limit_PSD=False, upper_limit_PSD=False)

    # Lower fidas per wind direction and per u_star
    # First we separate data according to wind direction and u_star
    # whole campaign
    psd_dataframe_lower_wd_u_star, psd_dataframe_lower_mass_wd_u_star = psd_per_wind_direction_per_u_star_or_zeta(
        psd_dataframe_lower_wd, psd_dataframe_lower_mass_wd, indexes_timestamps, limits_sectors)

    # haboob 4 sept
    psd_dataframe_lower_wd_u_star_4, psd_dataframe_lower_mass_wd_u_star_4 = psd_per_wind_direction_per_u_star_or_zeta(
        psd_dataframe_lower_wd_4, psd_dataframe_lower_mass_wd_4, indexes_timestamps4sept, limits_sectors)

    # haboob 6 sept
    psd_dataframe_lower_wd_u_star_6, psd_dataframe_lower_mass_wd_u_star_6 = psd_per_wind_direction_per_u_star_or_zeta(
        psd_dataframe_lower_wd_6, psd_dataframe_lower_mass_wd_6, indexes_timestamps6sept, limits_sectors)

    # Then we calculate the mean per wind direction and u_star normalizing without finner mode and cutting in 10microns
    # Whole campaign
    # Whole campaign
    psd_dataframe_lower_wd_u_star_avg_dlogd, psd_dataframe_lower_wd_u_star_avg_dlogd_norm, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_wd_u_star_avg_dlogd, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd = psd_wd_u_star_or_zeta_avg(
        psd_dataframe_lower_wd_u_star, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps,
        upper_limit_PSD=False)
    psd_dataframe_lower_mass_wd_u_star_avg_dlogd, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd = psd_wd_u_star_or_zeta_avg(
        psd_dataframe_lower_mass_wd_u_star, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps,
        upper_limit_PSD=False)
    # haboob 4sept
    psd_dataframe_lower_wd_u_star_avg_dlogd_4, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_4, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4, se_psd_dataframe_lower_wd_u_star_avg_dlogd_4, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_4, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4 = psd_wd_u_star_or_zeta_avg(
        psd_dataframe_lower_wd_u_star_4, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps4sept,
        upper_limit_PSD=False)
    psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_4, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_4, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4 = psd_wd_u_star_or_zeta_avg(
        psd_dataframe_lower_mass_wd_u_star_4, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps4sept,
        upper_limit_PSD=False)
    # haboob 6sept
    psd_dataframe_lower_wd_u_star_avg_dlogd_6, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_6, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6, se_psd_dataframe_lower_wd_u_star_avg_dlogd_6, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_6, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_6 = psd_wd_u_star_or_zeta_avg(
        psd_dataframe_lower_wd_u_star_6, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps6sept,
        upper_limit_PSD=False)
    psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_6, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_6, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6 = psd_wd_u_star_or_zeta_avg(
        psd_dataframe_lower_mass_wd_u_star_6, dlogd, lower_limit_PSD_bin, '', limits_sectors, indexes_timestamps6sept,
        upper_limit_PSD=False)

    return u_star_la, u_star_law_haboob4sept, u_star_law_haboob6sept, psd_dataframe_lower_wd_u_star, psd_dataframe_lower_wd_u_star_4, psd_dataframe_lower_wd_u_star_6, psd_dataframe_lower_mass_wd_u_star, psd_dataframe_lower_mass_wd_u_star_4, psd_dataframe_lower_mass_wd_u_star_6, psd_dataframe_lower_wd_u_star_avg_dlogd, psd_dataframe_lower_wd_u_star_avg_dlogd_4, psd_dataframe_lower_wd_u_star_avg_dlogd_6, se_psd_dataframe_lower_wd_u_star_avg_dlogd, se_psd_dataframe_lower_wd_u_star_avg_dlogd_4, se_psd_dataframe_lower_wd_u_star_avg_dlogd_6, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_6, psd_dataframe_lower_mass_wd_u_star_avg_dlogd, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6

u_star_la, u_star_law_haboob4sept, u_star_law_haboob6sept, psd_dataframe_lower_wd_u_star, psd_dataframe_lower_wd_u_star_4, psd_dataframe_lower_wd_u_star_6, psd_dataframe_lower_mass_wd_u_star, psd_dataframe_lower_mass_wd_u_star_4, psd_dataframe_lower_mass_wd_u_star_6, psd_dataframe_lower_wd_u_star_avg_dlogd, psd_dataframe_lower_wd_u_star_avg_dlogd_4, psd_dataframe_lower_wd_u_star_avg_dlogd_6, se_psd_dataframe_lower_wd_u_star_avg_dlogd, se_psd_dataframe_lower_wd_u_star_avg_dlogd_4, se_psd_dataframe_lower_wd_u_star_avg_dlogd_6, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4, se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4, nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_6, psd_dataframe_lower_mass_wd_u_star_avg_dlogd, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4, psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4, se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4, nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6=mean_fidas(u_star_law, C_r_nb_upper_inst_F_aggregate, C_r_upper_inst_F_aggregate, sdir_avg15min,
               limits_sectors, dlogd,lower_limit_PSD_bin, upper_limit_PSD_bin)

plt.rc('ytick', labelsize=20)
plt.rc('xtick', labelsize=20)


def plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm(title, lab_var_top, lab_var_bottom,
                                                                        psd_dataframe_lower_wd_u_star_avg_dlog,
                                                                        psd_dataframe_lower_wd_u_star_avg_dlog_4,
                                                                        psd_dataframe_lower_wd_u_star_avg_dlog_6,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlog,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlog_4,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlog_6,
                                                                        psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
                                                                        psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4,
                                                                        psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6,
                                                                        nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd,
                                                                        nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4,
                                                                        nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_6,
                                                                        lower_limit_PSD_bin, upper_limit_PSD_bin,
                                                                        diameters, u_star_law, type_mean_diam,
                                                                        type_events, path_folder, name):
    # title can be 'Upper fidas', 'Lower fidas' or 'Diffusive flux'
    # type_mean_diam=='mean' or type_mean_diam=='log_mean'
    # If we choose mean this means we use the intermediate value between the two ends of each size interval
    # if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    mean_log_diam = np.sqrt(diameters.diam_min * diameters.diam_max)
    # mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
    #            np.log(diameters.diam_max) - np.log(diameters.diam_min))
    # lab='dN/dlogd (# m⁻³)' or 'Norm. dN/dlogd' or 'dM/dlogd (μgm⁻³)' or 'Norm. dM/dlogd'
    # type_events can be 'haboobs' or 'regular' or 'all'
    psd_dataframe_lower_wd_u_star_avg_dlogd = copy.deepcopy(psd_dataframe_lower_wd_u_star_avg_dlog)
    se_psd_dataframe_lower_wd_u_star_avg_dlogd = copy.deepcopy(se_psd_dataframe_lower_wd_u_star_avg_dlog)

    psd_dataframe_lower_wd_u_star_avg_dlogd_4 = copy.deepcopy(psd_dataframe_lower_wd_u_star_avg_dlog_4)
    se_psd_dataframe_lower_wd_u_star_avg_dlogd_4 = copy.deepcopy(se_psd_dataframe_lower_wd_u_star_avg_dlog_4)

    psd_dataframe_lower_wd_u_star_avg_dlogd_6 = copy.deepcopy(psd_dataframe_lower_wd_u_star_avg_dlog_6)
    se_psd_dataframe_lower_wd_u_star_avg_dlogd_6 = copy.deepcopy(se_psd_dataframe_lower_wd_u_star_avg_dlog_6)

    if lower_limit_PSD_bin == 10:
        t = 3
    elif (lower_limit_PSD_bin == 5):
        t = 2
    elif (lower_limit_PSD_bin == 3) or (lower_limit_PSD_bin == 2):
        t = 1

    # if lab_var_top == 'dN/dlogd (# m⁻²s⁻¹)' or lab_var_top == 'dM/dlogd (μgm⁻²s⁻¹)':
    for s in range(len(psd_dataframe_lower_wd_u_star_avg_dlogd)):
        psd_dataframe_lower_wd_u_star_avg_dlogd[s].iloc[:, 0:t] = np.nan
        se_psd_dataframe_lower_wd_u_star_avg_dlogd[s].iloc[:, 0:t] = np.nan

        psd_dataframe_lower_wd_u_star_avg_dlogd_4[s].iloc[:, 0:t] = np.nan
        se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[s].iloc[:, 0:t] = np.nan

        psd_dataframe_lower_wd_u_star_avg_dlogd_6[s].iloc[:, 0:t] = np.nan
        se_psd_dataframe_lower_wd_u_star_avg_dlogd_6[s].iloc[:, 0:t] = np.nan

    if title == 'FidasL concentrations' or title == 'FidasU concentrations':
        #labels_u_star_intervals = np.sort(u_star_law.intervals.unique())
        #labels_u_star_intervals = labels_u_star_intervals[0:-1]
        labels_u_star_intervals = ['(0.15, 0.2]', '(0.2, 0.25]', '(0.25, 0.3]', '(0.3, 0.35]', '(0.35, 0.43]']
    else:
        # For Diffusive flux we only plot from friction vel >0.2m/s
        labels_u_star_intervals = ['(0.15, 0.2]', '(0.2, 0.25]', '(0.25, 0.3]', '(0.3, 0.35]', '(0.35, 0.43]']

    if lab_var_top == 'dN/dln$\mathregular{D_i}$ (# m⁻³)':
        # y_top0 = 0.46
        y_top0 = 0.464
        y_bottom0 = 0.31
        # y_bottom0 = 0.33
        x_left0 = 0.295
        x_right0 = 0.474
        x_left1 = 0.718
        x_right1 = 0.897
        colors_lab = ['lightseagreen', 'gold', 'darkorange', 'red', 'brown']
        #colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
        #              'black']
        # marks=["-v","-D","-8","-s","-p","-^","-*","-d","-h","->"]
        ymin_top = 10 ** 3
        ymax_top = 5 * 10 ** 9
    elif lab_var_top == 'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)' or lab_var_top == 'd|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)':
        if title == 'Dry deposition flux':
            y_top0 = 0.464
            # y_bottom0 = 0.30
            y_bottom0 = 0.31
            x_left0 = 0.158  # 0.295
            x_right0 = 0.327  # 0.474
            x_left1 = 0.581  # 0.718
            x_right1 = 0.750  # 0.897
            ymax_top = 2 * 10 ** 8
        else:
            y_top0 = 0.464
            # y_bottom0 = 0.30
            y_bottom0 = 0.31
            x_left0 = 0.295
            x_right0 = 0.474
            x_left1 = 0.718
            x_right1 = 0.897
            ymax_top = 6 * 10 ** 7
        ymin_top = 10 ** 3
        colors_lab = ['lightseagreen', 'gold', 'darkorange', 'red', 'brown']
        # ,'darkslategrey','black'
        # marks = ["-s","-p", "-^", "-*", "-d","-h", "->"]

    elif lab_var_top == 'dM/dln$\mathregular{D_i}$ (μgm⁻³)':
        y_top0 = 0.464
        y_bottom0 = 0.26
        x_left0 = 0.16
        x_right0 = 0.35
        x_left1 = 0.584
        x_right1 = 0.774
        ymin_top = 2 * 10 ** (-2)
        ymax_top = 1 * 10 ** (6)
        colors_lab = ['lightseagreen', 'gold', 'darkorange', 'red', 'brown']
        #colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
        #              'black']
        # marks=["-v","-D","-8","-s","-p","-^","-*","-d","-h","->"]
    elif lab_var_top == 'd$\mathregular{F_m}$/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)' or lab_var_top == 'd|$\mathregular{F_{dep.m.}}$|/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)':
        if title == 'Dry deposition flux':
            y_top0 = 0.462
            y_bottom0 = 0.26
            x_left0 = 0.16
            x_right0 = 0.35
            x_left1 = 0.584
            x_right1 = 0.774
            ymin_top = 5 * 10 ** (-5)
            ymax_top = 1 * 10 ** (4)
        else:
            y_top0 = 0.462
            y_bottom0 = 0.26
            x_left0 = 0.16
            x_right0 = 0.35
            x_left1 = 0.584
            x_right1 = 0.774
            ymin_top = 10 ** (-3)
            ymax_top = 1 * 10 ** (4)

        colors_lab = ['lightseagreen', 'gold', 'darkorange', 'red', 'brown']
        # ,'darkslategrey','black'
        # marks = ["-s","-p", "-^", "-*", "-d","-h", "->"]
    if lab_var_bottom == 'Norm. dN/dln$\mathregular{D_i}$' and (
            title == 'FidasU concentrations' or title == 'FidasL concentrations'):
        ymin_bottom = 8 * 10 ** (-4)
        ymax_bottom = 0.87
    elif lab_var_bottom == 'Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$' and title == 'Diffusive flux':
        ymin_bottom = 5 * 10 ** (-4)
        ymax_bottom = 0.88
    elif lab_var_bottom == 'Norm. d|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$' and title == 'Dry deposition flux':
        ymin_bottom = 10 ** (-2)
        ymax_bottom = 1.1
    elif lab_var_bottom == 'Norm. dM/dln$\mathregular{D_i}$' and (
            title == 'FidasU concentrations' or title == 'FidasL concentrations') and (upper_limit_PSD_bin == 27):
        ymin_bottom = 6 * 10 ** (-4)
        ymax_bottom = 1.05  # 0.75
    elif lab_var_bottom == 'Norm. dM/dln$\mathregular{D_i}$' and (
            title == 'FidasU concentrations' or title == 'FidasL concentrations'):
        ymin_bottom = 5 * 10 ** (-5)
        ymax_bottom = 1.5
    elif lab_var_bottom == 'Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$' and title == 'Diffusive flux':
        ymin_bottom = 1 * 10 ** (-4)
        ymax_bottom = 1.25
    elif lab_var_bottom == 'Norm. d|$\mathregular{F_{dep.m.}}$|/dln$\mathregular{D_i}$' and title == 'Dry deposition flux':
        ymin_bottom = 10 ** (-6)
        ymax_bottom = 1.6

    # titles_subplots = ['Wind Dir.: (≥330º - ≤360º) & (≥0º - <150º)','Wind Dir.: (≥150º - <330º) ',]
    titles_subplots = ['Eastern wind direction sector', 'Western wind direction sector', ]

    gs_top = plt.GridSpec(3, 2, hspace=0.07, height_ratios=[1.5, 0.1, 1.5])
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
    for i in range(1, -1, -1):
        if i == 1:
            ax1 = all_axes[0]
        else:
            ax1 = all_axes[1]
        for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd[i].shape[0]):
            if title == 'Diffusive flux' or title == 'Dry deposition flux':
                if j == 0 or j == 1 or j == 2:
                    continue
                else:
                    ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], label='data',
                             markersize=10, color=colors_lab[j - 3])
                    if (title == 'Diffusive flux' and (
                            type_events == 'regular' or type_events == 'all')) or title == 'Dry deposition flux':
                        ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                                         psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] +
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], alpha=0.3,
                                         facecolor=colors_lab[j - 3])
                        ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                                         psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                                         where=((psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] -
                                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :]) > 0),
                                         alpha=0.3,
                                         facecolor=colors_lab[j - 3])
                        # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] -
                        #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                        #                 psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] +
                        #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], alpha=0.3,
                        #                 facecolor=colors_lab[j-3])
                        print(i)
                        print(j)
                        print(psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] -
                              se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :])

            if title == 'FidasU concentrations' or title == 'FidasL concentrations':
                if j == 0 or j == 1 or j == 2:
                    continue
                ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                         markersize=10, color=colors_lab[j - 3], label='data')
                ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] +
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], alpha=0.3,
                                 facecolor=colors_lab[j - 3])
                ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :],
                                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :]) > 0), alpha=0.3,
                                 facecolor=colors_lab[j - 3])

                # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] - se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] + se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], alpha=0.3, facecolor=colors_lab[j])
        labs_int = []
        for s, ind in enumerate(labels_u_star_intervals):
            if title == 'Diffusive flux' or title == 'Dry deposition flux' or title == 'FidasL concentrations' :
                labs_int.append(labels_u_star_intervals[s] + ',' + str(
                    nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[s + 3, 0]))

        labs_int_reg = labs_int

        #####haboob 4 sept
        # colos=['dodgerblue','blue','darkblue']
        colos = ['silver', 'grey', 'black']
        if (
                title == 'FidasU concentrations' or title == 'FidasL concentrations') and lab_var_top == 'dN/dln$\mathregular{D_i}$ (# m⁻³)':
            marksi = 4
        else:
            marksi = 10
        for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].shape[0]):
            ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :], '-s',
                     markersize=marksi, color=colos[j], label='data')
            if (title == 'Diffusive flux' and (
                    type_events == 'haboobs' or type_events == 'all')) or title == 'Dry deposition flux' or title == 'FidasU concentrations' or title == 'FidasL concentrations':
                ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :] +
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :], alpha=0.3,
                                 facecolor=colos[j])
                ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :],
                                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :]) > 0), alpha=0.3,
                                 facecolor=colos[j])
                # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :] -
                #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :],
                #                 psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :] +
                #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[j, :], alpha=0.3,
                #                 facecolor=colos[j])
        # haboob 6th sept
        # colos=['grey','darkgrey','black']
        colos = ['silver', 'grey', 'black']
        for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].shape[0]):
            ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :], '-^',
                     markersize=marksi, color=colos[j], label='data')
            if (title == 'Diffusive flux' and (
                    type_events == 'haboobs' or type_events == 'all')) or title == 'Dry deposition flux' or title == 'FidasU concentrations' or title == 'FidasL concentrations':
                ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :] +
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :], alpha=0.3,
                                 facecolor=colos[j])
                ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :],
                                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :]) > 0), alpha=0.3,
                                 facecolor=colos[j])
                # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :] -
                #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :],
                #                 psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :] +
                #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[j, :], alpha=0.3,
                #                 facecolor=colos[j])

        labs_int = []
        labs_hab = ['(0.20, 0.27]', '(0.27, 0.31]', '(0.31, 0.34]']
        for s, ind in enumerate(labs_hab):
            if i == 1:
                continue
            else:
                labs_int.append(labs_hab[s] + ',' + str(
                    nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4[i].iloc[s, 0]) + str(', 04/09'))
        if i == 1:
            labs_hab = ['(0.31, 0.35]', '(0.35, 0.42]', '0.60']
        else:
            labs_hab = ['(0.31, 0.35]', '(0.35, 0.42]', '0.49']
        for s, ind in enumerate(labs_hab):
            labs_int.append(labs_hab[s] + ',' + str(
                nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_6[i].iloc[s, 0]) + str(', 06/09'))

        handles, labels = ax1.get_legend_handles_labels()
        print(handles)
        if i == 1:
            handles = handles[-3:]
        else:
            handles = handles[-6:]
        if lab_var_top == 'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)' or lab_var_top == 'dN/dln$\mathregular{D_i}$ (# m⁻³)' or lab_var_top == 'd|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)':
            if title == 'Dry deposition flux':
                loc_legend1 = 2
                loc_legend2 = 6
                box1 = (0.005, 0.845)
                box2 = (0.005, 0.915)
            else:
                loc_legend1 = 6
                loc_legend2 = 3
                box1 = (0.05, 0.3)
                box2 = (0.02, 0.02)
        else:
            if title == 'Dry deposition flux':
                loc_legend1 = 4
                loc_legend2 = 2
                box1 = (0.999, 0.01)
                box2 = (0.005, 0.999)
            else:
                loc_legend1 = 7
                loc_legend2 = 4
                box1 = (0.99, 0.27)
                box2 = (0.99, 0.01)
        legend1 = ax1.legend(labs_int_reg,
                             title='                 Regular events \n Friction velocity (ms⁻¹), nb samples',
                             title_fontsize=17, framealpha=1, frameon=True, fontsize=16, markerscale=1,
                             handletextpad=0.05, columnspacing=0.3, loc=loc_legend1, bbox_to_anchor=box1, ncol=2)
        legend2 = ax1.legend(handles, labs_int,
                             title='                       Haboobs \n Friction velocity (ms⁻¹), nb samples, date',
                             title_fontsize=17, framealpha=1, frameon=True, fontsize=16, markerscale=1,
                             handletextpad=0.05, columnspacing=0.3, loc=loc_legend2, bbox_to_anchor=box2, ncol=2)
        ax1.add_artist(legend1)

        # ax1.axvline(x=mean_log_diam[t], color='darkred',linestyle='dashed',linewidth=4, zorder=0)
        ax1.axvline(x=mean_log_diam[lower_limit_PSD_bin], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
        ax1.set_ylabel(lab_var_top, fontsize=22)
        ax1.set_ylim(ymin_top, ymax_top)
        ax1.set_xlim(0.18, 19.2)
        plt.rc('ytick', labelsize=20)
        plt.rc('xtick', labelsize=20)
        ax1.grid(b=True, which='major', color='k', linestyle='-')
        ax1.grid(b=True, which='minor', color='grey', linestyle='--')
        ax1.yaxis.set_minor_locator(AutoMinorLocator())
        ax1.set_xscale('log')
        ax1.set_yscale('log')
        # ax1.title.set_text(titles_subplots[i])
        ax1.set_title(titles_subplots[i], fontsize=22)
        ax1.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=22)

    # Bottom subplots
    for i in range(3, 1, -1):
        if i == 3:
            ax1 = all_axes[2]
        else:
            ax1 = all_axes[3]
        for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2][i].shape[0]):
            if title == 'Diffusive flux' or title == 'Dry deposition flux':
                if j == 0 or j == 1 or j == 2:
                    continue
                else:
                    ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                             markersize=10, color=colors_lab[j - 3])
                    if (title == 'Diffusive flux' and (
                            type_events == 'regular' or type_events == 'all')) or title == 'Dry deposition flux':
                        ax1.fill_between(diameters.diam_mean,
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] +
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                                         alpha=0.3, facecolor=colors_lab[j - 3])
                        ax1.fill_between(diameters.diam_mean,
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                                         where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] -
                                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j,
                                                 :]) > 0),
                                         alpha=0.3, facecolor=colors_lab[j - 3])
                        # ax1.fill_between(diameters.diam_mean,
                        #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] -
                        #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                        #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] +
                        #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                        #                 alpha=0.3, facecolor=colors_lab[j-3])

            if title == 'FidasU concentrations' or title == 'FidasL concentrations':
                if j == 0 or j == 1 or j == 2:
                    continue
                ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                         markersize=10, color=colors_lab[j-3])
                ax1.fill_between(diameters.diam_mean,
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] +
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :], alpha=0.3,
                                 facecolor=colors_lab[j-3])
                ax1.fill_between(diameters.diam_mean,
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i - 2].iloc[j, :], where=((
                                                                                                                           psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[
                                                                                                                               i - 2].iloc[
                                                                                                                           j,
                                                                                                                           :] -
                                                                                                                           se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[
                                                                                                                               i - 2].iloc[
                                                                                                                           j,
                                                                                                                           :]) > 0),
                                 alpha=0.3, facecolor=colors_lab[j-3])

                # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :] - se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :], psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :] + se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i-2].iloc[j, :], alpha=0.3, facecolor=colors_lab[j])

        #####haboob 4 sept
        # colos=['dodgerblue','blue','darkblue']
        # colos = ['black', 'black', 'black']
        colos = ['silver', 'grey', 'black']
        for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i - 2].shape[0]):
            ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i - 2].iloc[j, :], '-s',
                     markersize=marksi, color=colos[j])
            if (title == 'Diffusive flux' and (
                    type_events == 'haboobs' or type_events == 'all')) or title == 'Dry deposition flux' or title == 'FidasU concentrations' or title == 'FidasL concentrations':
                ax1.fill_between(diameters.diam_mean,
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i - 2].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i - 2].iloc[j, :] +
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i - 2].iloc[j, :], alpha=0.3,
                                 facecolor=colos[j])
                ax1.fill_between(diameters.diam_mean,
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i - 2].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i - 2].iloc[j, :] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i - 2].iloc[j, :],
                                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i - 2].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i - 2].iloc[j, :]) > 0),
                                 alpha=0.3,
                                 facecolor=colos[j])
                # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i-2].iloc[j, :] -
                #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i-2].iloc[j, :],
                #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i-2].iloc[j, :] +
                #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i-2].iloc[j, :], alpha=0.3,
                #                 facecolor=colos[j])
        # haboob 6th sept
        colos = ['silver', 'grey', 'black']
        # colos = ['black', 'black', 'black']
        for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i - 2].shape[0]):
            ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i - 2].iloc[j, :], '-^',
                     markersize=marksi, color=colos[j])
            if (title == 'Diffusive flux' and (
                    type_events == 'haboobs' or type_events == 'all')) or title == 'Dry deposition flux' or title == 'FidasU concentrations' or title == 'FidasL concentrations':
                ax1.fill_between(diameters.diam_mean,
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i - 2].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i - 2].iloc[j, :] +
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i - 2].iloc[j, :], alpha=0.3,
                                 facecolor=colos[j])
                ax1.fill_between(diameters.diam_mean,
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i - 2].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i - 2].iloc[j, :] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i - 2].iloc[j, :],
                                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i - 2].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i - 2].iloc[j, :]) > 0),
                                 alpha=0.3,
                                 facecolor=colos[j])
                # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i-2].iloc[j, :] -
                #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i-2].iloc[j, :],
                #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i-2].iloc[j, :] +
                #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i-2].iloc[j, :], alpha=0.3,
                #                 facecolor=colos[j])

        ax1.set_ylabel(lab_var_bottom, fontsize=22)
        ax1.set_ylim(ymin_bottom, ymax_bottom)
        ax1.set_xlim(0.18, 19.2)
        plt.rc('ytick', labelsize=20)
        plt.rc('xtick', labelsize=20)
        ax1.grid(b=True, which='major', color='k', linestyle='-')
        ax1.grid(b=True, which='minor', color='grey', linestyle='--')
        ax1.yaxis.set_minor_locator(AutoMinorLocator())
        ax1.set_xscale('log')
        # ax1.set_yscale('log')
        ax1.set_title(titles_subplots[i - 2], fontsize=22)

        ax1.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=22)
        # ax1.legend(labs_int, title='Friction velocity (m/s), nb samples',title_fontsize=16,framealpha=1, frameon=True, fontsize=16, markerscale=4,
        #               handletextpad=0.1,loc='lower left', ncol=2)

    # Extra subplots
    for i in range(1, -1, -1):
        if i == 1:
            ax1 = extra_axes[0]
        else:
            ax1 = extra_axes[1]
        for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].shape[0]):
            if title == 'Diffusive flux' or title == 'Dry deposition flux':
                if j == 0 or j == 1 or j == 2:
                    continue
                else:
                    ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                             markersize=4, color=colors_lab[j - 3])
                    if (title == 'Diffusive flux' and (
                            type_events == 'regular' or type_events == 'all')) or title == 'Dry deposition flux':
                        ax1.fill_between(diameters.diam_mean,
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] +
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                         alpha=0.3, facecolor=colors_lab[j - 3])
                        ax1.fill_between(diameters.diam_mean,
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                         where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j,
                                                 :]) > 0),
                                         alpha=0.3, facecolor=colors_lab[j - 3])

                        # ax1.fill_between(diameters.diam_mean,
                        #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                        #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                        #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] +
                        #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                        #                 alpha=0.3, facecolor=colors_lab[j-3])
            if title == 'FidasU concentrations' or title == 'FidasL concentrations':
                if j == 0 or j == 1 or j == 2:
                    continue
                ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                         markersize=4, color=colors_lab[j-3])
                ax1.fill_between(diameters.diam_mean,
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] +
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                 alpha=0.3, facecolor=colors_lab[j-3])
                ax1.fill_between(diameters.diam_mean,
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :]) > 0),
                                 alpha=0.3, facecolor=colors_lab[j-3])
                # ax1.fill_between(diameters.diam_mean,
                #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] -
                #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :] +
                #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, :],
                #                 alpha=0.3, facecolor=colors_lab[j])
        #####haboob 4 sept
        # colos=['dodgerblue','blue','darkblue']
        colos = ['silver', 'grey', 'black']
        for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].shape[0]):
            ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :], '-s',
                     markersize=marksi, color=colos[j])
            if (title == 'Diffusive flux' and (
                    type_events == 'haboobs' or type_events == 'all')) or title == 'Dry deposition flux' or title == 'FidasU concentrations' or title == 'FidasL concentrations':
                ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :] +
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :], alpha=0.3,
                                 facecolor=colos[j])
                ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :],
                                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :]) > 0),
                                 alpha=0.3,
                                 facecolor=colos[j])
                # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :] -
                #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :],
                #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :] +
                #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[i].iloc[j, :], alpha=0.3,
                #                 facecolor=colos[j])
        # haboob 6th sept
        # colos=['grey','darkgrey','black']
        colos = ['silver', 'grey', 'black']
        for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].shape[0]):
            ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :], '-^',
                     markersize=marksi, color=colos[j])
            if (title == 'Diffusive flux' and (
                    type_events == 'haboobs' or type_events == 'all')) or title == 'Dry deposition flux' or title == 'FidasU concentrations' or title == 'FidasL concentrations':
                ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :] +
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :], alpha=0.3,
                                 facecolor=colos[j])
                ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :],
                                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :],
                                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :] -
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :]) > 0),
                                 alpha=0.3,
                                 facecolor=colos[j])
                # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :] -
                #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :],
                #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :] +
                #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6[i].iloc[j, :], alpha=0.3,
                #                 facecolor=colos[j])

        # ax1.set_ylabel(lab_var_bottom, fontsize=20)
        ax1.set_ylim(ymin_bottom, ymax_bottom)
        ax1.set_xlim(0.18, 19.2)
        plt.rc('ytick', labelsize=20)
        plt.rc('xtick', labelsize=20)
        ax1.grid(b=True, which='major', color='k', linestyle='-')
        ax1.grid(b=True, which='minor', color='grey', linestyle='--')
        ax1.yaxis.set_minor_locator(AutoMinorLocator())
        ax1.set_xscale('log')
        ax1.set_yscale('log')

    fig.text(0.09, 0.89, '(a)', fontsize=22)
    fig.text(0.51, 0.89, '(b)', fontsize=22)
    fig.text(0.09, 0.48, '(c)', fontsize=22)
    fig.text(0.51, 0.48, '(d)', fontsize=22)
    fig.suptitle('Surf. dust concentrations using Kind and zref=z0', fontsize=26, y=0.92)
    fig.tight_layout()
    fig.set_size_inches(21, 29.7)
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=200)


plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('FidasL concentrations',
                                                                    'dN/dln$\mathregular{D_i}$ (# m⁻³)',
                                                                    'Norm. dN/dln$\mathregular{D_i}$',
                                                                    psd_dataframe_lower_wd_u_star_avg_dlogd,
                                                                    psd_dataframe_lower_wd_u_star_avg_dlogd_4,
                                                                    psd_dataframe_lower_wd_u_star_avg_dlogd_6,
                                                                    se_psd_dataframe_lower_wd_u_star_avg_dlogd,
                                                                    se_psd_dataframe_lower_wd_u_star_avg_dlogd_4,
                                                                    se_psd_dataframe_lower_wd_u_star_avg_dlogd_6,
                                                                    psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
                                                                    psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4,
                                                                    psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6,
                                                                    se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
                                                                    se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4,
                                                                    se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_6,
                                                                    nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd,
                                                                    nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4,
                                                                    nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_6,
                                                                    lower_limit_PSD_bin, upper_limit_PSD_bin,
                                                                    diameters,
                                                                    u_star_la, 'log_mean', 'all',
                                                                    path_folder,
                                                                    'fig06_surf_concent_kind_z0.png')

plot_dir_mean_PSD_per_interval_u_star_two_wind_sectors_norm_no_norm('FidasL concentrations',
                                                                    'dM/dln$\mathregular{D_i}$ (μgm⁻³)',
                                                                    'Norm. dM/dln$\mathregular{D_i}$',
                                                                    psd_dataframe_lower_mass_wd_u_star_avg_dlogd,
                                                                    psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4,
                                                                    psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6,
                                                                    se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd,
                                                                    se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4,
                                                                    se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6,
                                                                    psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim,
                                                                    psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4,
                                                                    psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6,
                                                                    se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim,
                                                                    se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_4,
                                                                    se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_norm_lim_6,
                                                                    nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd,
                                                                    nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_4,
                                                                    nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd_6,
                                                                    lower_limit_PSD_bin, upper_limit_PSD_bin, diameters,
                                                                    u_star_la, 'log_mean', 'all',
                                                                    path_folder,
                                                                    'fig07_surf_concent_kind_z0.png')

