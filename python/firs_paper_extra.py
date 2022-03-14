######### Finally this figure was changed ##############
def wind_friction_vel_z0_zeta_saltation_dust_conc(wspd_avg15min, sdir_avg15min, u_star_law, zeta_law, Q_avg15min,
                                                  dataframe_15min, dataframe_15min_mass, diameters, type_mean_diam,
                                                  lab_15min, x, yaxis_log, rel_conc, path_folder):
    # dataframe_15min, dataframe_1h and dataframe_2h must contain a column called "Cn" which is the total amount of particles (cm⁻3) in the whole range
    # dataframe_15min_mass, dataframe_1h_mass and dataframe_2h_mass must contain a column called "Cn_mass" which is the total amount of mass (microgr/m3) in the whole range
    # lab_15min, lab_1h, lab_2h : labels of the lines plotted in the figures
    # Title of the whole plot: example -> Fidas1 or Fidas2
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    # diameters is a dataframe containing 3 columns called "diam_min", "diam_mean" and "diam_max"
    # type_mean_diam=='mean' or type_mean_diam=='log_mean'
    # If we choose mean this means we use the intermediate value between the two ends of each size interval
    # if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    # yaxis_log == True or ==False
    # rel_conc == True or ==False
    # type_mean_diam=='mean' or type_mean_diam=='log_mean'
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    hours, dateFmt, xlocator = type_plot(x)

    # yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
    # rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes
    mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
            np.log(diameters.diam_max) - np.log(diameters.diam_min))
    if type_mean_diam == 'log_mean':
        diameters.diam_mean = mean_log_diam

    last_col = dataframe_15min.shape[1] - 1

    gs_top = plt.GridSpec(7, 1, hspace=0.05)
    gs_base = plt.GridSpec(7, 1, hspace=0.30)
    fig = plt.figure()
    ax_top = fig.add_subplot(gs_top[0, :])  # Need to create the first one to share...
    other_axes_top = [fig.add_subplot(gs_top[i, :], sharex=ax_top) for i in range(1, 5)]
    top_axes = [ax_top] + other_axes_top

    ax_bo = fig.add_subplot(gs_base[5, :])  # Need to create the first one to share...
    other_axes_bo = [fig.add_subplot(gs_base[i, :], sharex=ax_bo) for i in range(6, 7)]
    bottom_axes = [ax_bo] + other_axes_bo

    # Hide shared x-tick labels
    for ax in top_axes:
        plt.setp(ax.get_xticklabels(), visible=False)
    for ax in bottom_axes[:-1]:
        plt.setp(ax.get_xticklabels(), visible=False)

    # fig, (ax5, ax6, ax7, ax8,ax9,ax1,ax3) = plt.subplots(7, sharex=True,gridspec_kw={'height_ratios': [1, 1,1,1,1,0.8,0.8],'hspace': 0.09})
    ax5 = top_axes[0]
    # Subplot wind speed
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd004'], label='0.4m', color=[0, 0, 0.5])
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd008'], label='0.8m', color=[0, 0.83, 1])
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd02'], label='2m', color=[0.67, 1, 0.3])
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd05'], label='5m', color=[1, 0.7, 0])
    ax5.plot(wspd_avg15min.index, wspd_avg15min['wspd10'], label='10m', color=[0.5, 0, 0])
    # colors: (252 / 255, 209 / 255, 197 / 255), (112 / 255, 160 / 255, 205 / 255), (178 / 255, 178 / 255, 178 / 255), (128 / 255, 205 / 255, 193 / 255),(153 / 255, 0 / 255, 2 / 255)
    # ax5.set_ylabel('Wind (m/s)', fontsize=18)
    ax5.set_ylim(bottom=0, top=15)
    # ax2.margins(0)
    leg = ax5.legend(framealpha=0.5, frameon=True, fontsize=18, markerscale=7, loc='best', ncol=5)
    leg_lines = leg.get_lines()
    ax5.yaxis.set_minor_locator(AutoMinorLocator())
    ax5.grid(b=True, which='major', color='k', linestyle='-')
    ax5.grid(b=True, which='minor', color='grey', linestyle='--')
    ax5.set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index) - 1])
    ax5.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax5.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax5.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    for index_lines in u_star_law[u_star_law.u_star_law > 0.2].index:
        ax5.axvline(x=index_lines, color='grey', alpha=0.2)

    # ax6 = ax5.twinx()
    # mn, mx = ax5.get_ylim()
    # ax6.set_ylim(mn * 3600 / 1000, mx * 3600 / 1000)
    # ax6.set_yticks(np.linspace(mn, mx * 3600 / 1000, 7))
    # ax6.set_ylabel('Wind (km/h)', fontsize=16)

    # Subplot wind direction
    ax6 = top_axes[1]
    ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir004'], label='Wind dir. 0.4m', color=[0, 0, 0.5], s=0.5)
    ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir008'], label='Wind dir. 0.8m', color=[0, 0.83, 1], s=0.5)
    ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir02'], label='Wind dir. 2m', color=[0.67, 1, 0.3], s=0.5)
    ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir05'], label='Wind dir. 5m', color=[1, 0.7, 0], s=0.5)
    ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir10'], label='Wind dir. 10m', color=[0.5, 0, 0], s=0.5)
    # ax6.set_ylabel('Wind Dir. (º)', fontsize=18)
    ax6.set_ylim(bottom=0, top=360)
    ax6.yaxis.set_minor_locator(AutoMinorLocator())
    # ax6.legend(bbox_to_anchor=(0.984, 0.236),handletextpad=0.04,framealpha=0.5, frameon=False, fontsize=12, markerscale=7, loc='best', ncol=1)
    ax6.grid(b=True, which='major', color='k', linestyle='-')
    ax6.grid(b=True, which='minor', color='grey', linestyle='--')
    ax6.set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index) - 1])
    ax6.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax6.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax6.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    ax6.tick_params(axis='x', labelsize=18)
    for index_lines in u_star_law[u_star_law.u_star_law > 0.2].index:
        ax6.axvline(x=index_lines, color='grey', alpha=0.2)

    # Subplot friction velocity
    ax7 = top_axes[2]
    ax7.plot(u_star_law.index, u_star_law['u_star_law'], color="black")
    # ax7.set_ylabel('u* (ms⁻¹)', fontsize=18)
    ax7.set_ylim(bottom=0, top=0.65)
    ax7.yaxis.set_minor_locator(AutoMinorLocator())
    ax7.grid(b=True, which='major', color='k', linestyle='-')
    ax7.grid(b=True, which='minor', color='grey', linestyle='--')
    ax7.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index) - 1])
    ax7.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax7.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax7.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    ax7.tick_params(axis='x', labelsize=18)
    for index_lines in u_star_law[u_star_law.u_star_law > 0.2].index:
        ax7.axvline(x=index_lines, color='grey', alpha=0.2)

    # Subplot zeta
    ax8 = top_axes[3]
    ax8.plot(zeta_law.index, zeta_law['zeta_law'], color="black")
    # ax8.set_ylabel('z/L', fontsize=18)
    ax8.set_ylim(bottom=-6, top=2)
    ax8.yaxis.set_minor_locator(AutoMinorLocator())
    ax8.grid(b=True, which='major', color='k', linestyle='-')
    ax8.grid(b=True, which='minor', color='grey', linestyle='--')
    ax8.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index) - 1])
    ax8.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax8.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax8.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    ax8.tick_params(axis='x', labelsize=18)
    for index_lines in u_star_law[u_star_law.u_star_law > 0.2].index:
        ax8.axvline(x=index_lines, color='grey', alpha=0.2)

    # Subplot Q
    ax9 = top_axes[4]
    ax9.plot(Q_avg15min.index, Q_avg15min.Q_santri5_bb, label='Santri5_bb', color=[0, 0, 0.5])
    ax9.plot(Q_avg15min.index, Q_avg15min.Q_santri5_bf, label='Santri5_bf', color=[0.67, 1, 0.3])
    ax9.plot(Q_avg15min.index, Q_avg15min.Q_santri4_bb, label='Santri4_bb', color=[1, 0.7, 0])
    ax9.plot(Q_avg15min.index, Q_avg15min.Q_santri4_bf, label='Santri4_bf', color=[0.5, 0, 0])
    # ax9.set_ylabel('Saltation flux (kgm⁻¹s⁻¹)', fontsize=18)
    # ax1.set_ylim(bottom=0, top = 360)
    ax9.grid(b=True, which='major', color='k', linestyle='-')
    ax9.grid(b=True, which='minor', color='grey', linestyle='--')
    ax9.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index) - 1])
    ax9.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax9.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax9.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    ax9.tick_params(axis='x', labelsize=18)
    ax9.set_yscale('log')
    # ax9.yaxis.set_minor_locator(AutoMinorLocator())
    ax9.tick_params(axis='y', which='minor')
    for index_lines in u_star_law[u_star_law.u_star_law > 0.2].index:
        ax9.axvline(x=index_lines, color='grey', alpha=0.2)
    ax9.legend(framealpha=0.5, frameon=True, fontsize=18, markerscale=7, loc='best', ncol=4)

    # Subplot total number particles
    ax1 = bottom_axes[0]
    ax1.plot(dataframe_15min.index,
             dataframe_15min['Cn'], label=lab_15min, color='black')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax1.set_ylabel(' Number conc.(# m⁻³)', fontsize=18)
    # ax1.set_ylabel(' Number conc. 0.20-17.78µm (# m⁻³)',fontsize=18)
    ax1.set_yscale('log')
    # ax1.set_ylim(bottom=0, top = 1200)
    ax1.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=18)
    plt.rc('xtick', labelsize=18)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    # ax1.yaxis.set_minor_locator(AutoMinorLocator())

    ax2 = ax1.twinx()
    CS = ax2.contourf(dataframe_15min.index, diameters.diam_mean, np.transpose(dataframe_15min.iloc[:, 0:last_col]),
                      locator=ticker.LogLocator(), cmap='jet', alpha=0.5)
    if yaxis_log == True:
        ax2.set_yscale('log')
    p2 = ax2.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.313, p2[2] - p2[0], 0.006])
    cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out', length=2, pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% Number conc. 0.20-17.78µm (% # m⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('Number conc. 0.20-17.78µm (# m⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    ax2.set_ylabel('$d_P (µm)$', fontsize=18)
    leg1 = ax1.legend(frameon=False, fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    # ax2.add_artist(leg1)
    # leg1.remove()
    ax1.set_xlim(dataframe_15min.index[0], dataframe_15min.index[len(dataframe_15min.index) - 1])
    # ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    # Subplot mass concent 15min
    ax3 = bottom_axes[1]
    ax3.plot(dataframe_15min_mass.index,
             dataframe_15min_mass['Cn_mass'], label=lab_15min, color='black')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax3.set_ylabel(' Mass conc.(μgm⁻³)', fontsize=18)
    ax3.set_yscale('log')
    # ax1.set_ylim(bottom=0, top = 1200)
    ax3.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=18)
    plt.rc('xtick', labelsize=18)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    # ax1.yaxis.set_minor_locator(AutoMinorLocator())

    ax4 = ax3.twinx()
    CS = ax4.contourf(dataframe_15min_mass.index, diameters.diam_mean,
                      np.transpose(dataframe_15min_mass.iloc[:, 0:last_col]),
                      locator=ticker.LogLocator(), cmap='jet', alpha=0.5)
    if yaxis_log == True:
        ax4.set_yscale('log')
    p2 = ax4.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.20, p2[2] - p2[0], 0.006])
    cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out', length=2, pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label('% Mass conc. 0.20-17.78µm (% μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label('Mass conc. 0.20-17.78µm (μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    ax4.set_ylabel('$d_P (µm)$', fontsize=18)
    leg1 = ax3.legend(frameon=False, fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax3.set_xlim(dataframe_15min_mass.index[0], dataframe_15min_mass.index[len(dataframe_15min_mass.index) - 1])
    ax3.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    fig.text(0.08, 0.81, 'Wind (ms⁻¹)', fontsize=18, rotation=90)
    fig.text(0.08, 0.69, 'Wind Dir. (º)', fontsize=18, rotation=90)
    fig.text(0.08, 0.59, 'u* (ms⁻¹)', fontsize=18, rotation=90)
    fig.text(0.08, 0.48, 'z/L', fontsize=18, rotation=90)
    fig.text(0.08, 0.335, 'Saltation flux (kgm⁻¹s⁻¹)', fontsize=18, rotation=90)
    fig.text(0.08, 0.225, ' Number conc. (# m⁻³)', fontsize=18, rotation=90)
    fig.text(0.08, 0.115, ' Mass conc. (μgm⁻³)', fontsize=18, rotation=90)
    fig.tight_layout()
    fig.set_size_inches(21, 29.7)
    name = '/wind_speed_dir_u*_zeta_salt_dust.png'
    fig.savefig(path_folder + name, bbox_inches='tight')

# wind_friction_vel_z0_zeta_saltation_dust_conc(wspd_avg15min, sdir_avg15min, u_star_law, zeta_law, Q_avg15min,
#                                                  psd_dataframe_lower, psd_dataframe_lower_mass, diameters,
#                                                  'log_mean', '15min_avg', 2, True, False, path_folder)


    #Finally the following is just a test, figure not included in the paper
    def F_diff_salt_flux_F_Q_vs_wind_Q(wspd_avg15min,F_diffusive_mas,F_diffusive_n,Q_avg15min,sandblasting_eff,path_folder):
        F_diffusive_mass = copy.deepcopy(F_diffusive_mas)
        F_diffusive_nb = copy.deepcopy(F_diffusive_n)
        # We remove the diffusive_flux values in which total net diffusive flux in mass or number is negative
        F_diffusive_mass.iloc[(np.where(F_diffusive_nb.Cn < 0))[0]] = np.nan
        F_diffusive_nb.iloc[(np.where(F_diffusive_mass.Cn_mass < 0))[0]] = np.nan
        F_diffusive_mass.iloc[(np.where(F_diffusive_mass.Cn_mass < 0))[0]] = np.nan
        F_diffusive_nb.iloc[(np.where(F_diffusive_nb.Cn < 0))[0]] = np.nan

        fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=False, sharey=False,gridspec_kw={'hspace': 0.19,'wspace': 0.22})
        #We plot diffusive flux in microg/m²s versus u_star_law

        ax1.grid()
        a = np.array([[-6, -1, -0.5, -0.08, -0.04, -0.03, -0.02, -0.01, 0, 0.01, 0.02, 0.03, 0.04,0.06,0.08,0.5, 1, 2]])
        norm = mpl.colors.BoundaryNorm(a[0], len(a[0])-1)
        sc=ax1.scatter(wspd_avg15min.wspd02,F_diffusive_mass.Cn_mass,c=zeta_law.zeta_law,cmap='tab20b',norm=norm,s=15,alpha=0.7)
        ax1.set_xscale('log')
        ax1.set_yscale('log')
        ax1.set_ylabel('Diffusive flux (μgm⁻²s⁻¹)',fontsize=15)
        ax1.set_xlabel('Wind (ms⁻¹)',fontsize=15)
        ax1.tick_params(axis='both', labelsize=15)
        ax1.set_ylim(8 * 10 ** (-4), 5 * 10 ** 3)
        ax1.set_xlim(0.2,11.5)

        #We plot diffusive flux in microg/m²s versus u_star_law
        ax2.grid()
        a = np.array([[-6, -1, -0.5, -0.08, -0.04, -0.03, -0.02, -0.01, 0, 0.01, 0.02, 0.03, 0.04,0.06,0.08,0.5, 1, 2]])
        norm = mpl.colors.BoundaryNorm(a[0], len(a[0])-1)
        sc=ax2.scatter(wspd_avg15min.wspd02,Q_avg15min.Q_santri4_bf,c=zeta_law.zeta_law,cmap='tab20b',norm=norm,s=15,alpha=0.7)
        ax2.set_xscale('log')
        ax2.set_yscale('log')
        ax2.set_ylabel('Saltation flux (kgm⁻¹s⁻¹)',fontsize=15)
        ax2.tick_params(axis='both', labelsize=15)
        ax2.set_xlabel('Wind (ms⁻¹)',fontsize=15)
        ax2.set_ylim(1 * 10 ** (-7), 10 ** 0)
        ax2.set_xlim(0.2,11.5)

        ax3.grid()
        a = np.array([[-6, -1, -0.5, -0.08, -0.04, -0.03, -0.02, -0.01, 0, 0.01, 0.02, 0.03, 0.04,0.06,0.08,0.5, 1, 2]])
        norm = mpl.colors.BoundaryNorm(a[0], len(a[0])-1)
        sc = ax3.scatter(wspd_avg15min.wspd02, sandblasting_eff, c=zeta_law.zeta_law, cmap='tab20b', norm=norm,
                         s=15,alpha=0.7)
        ax3.set_xscale('log')
        ax3.set_yscale('log')
        ax3.set_ylim(10 ** (-8), 10 ** (-2))
        ax3.set_xlim(0.2,11.5)
        ax3.set_ylabel('F/Q (m⁻¹)', fontsize=15)
        ax3.set_xlabel('Wind (ms⁻¹)', fontsize=15)
        ax3.tick_params(axis='both', labelsize=15)

        ax4.grid()
        sc = plt.scatter(Q_avg15min.Q_santri4_bf, sandblasting_eff , c=zeta_law.zeta_law, cmap='tab20b', norm=norm,
                         s=15,alpha=0.7)
        ax4.set_xscale('log')
        ax4.set_yscale('log')
        ax4.set_ylim(10 ** (-8), 10 ** (-2))
        ax4.set_xlim(10 ** (-7), 10 ** (0))
        ax4.set_ylabel('F/Q (m⁻¹)', fontsize=15)
        ax4.set_xlabel('Q(kgm⁻¹s⁻1)', fontsize=15)
        ax4.tick_params(axis='both', labelsize=15)

        # Adding the colorbar
        cbaxes = fig2.add_axes([0.15, 0.91, 0.72, 0.01])
        axcb = fig2.colorbar(sc,cax=cbaxes, orientation = 'horizontal')
        axcb.mappable.set_clim(-6,2)
        axcb.set_label('z/L', fontsize=15, labelpad=-42)
        axcb.ax.tick_params(labelsize=15)

        fig2.tight_layout()
        fig2.set_size_inches(12, 10)
        name = '/diff_salt_sand_vs_wind_zeta_from4thsept_02_19.png'
        fig2.savefig(path_folder + name, bbox_inches='tight', dpi=600)

    #F_diff_salt_flux_F_Q_vs_wind_Q(wspd_avg15min, F_diffusive_mass, F_diffusive_nb, Q_avg15min, sandblasting_eff,
    #                                 path_folder)
