hours, dateFmt, xlocator = type_plot(2)
fig, ax7 = plt.subplots()
ax7.plot(u_star_law.index, u_star_law['u_star_law'], color="black")
ax7.scatter(u_star_law.index, u_star_law['u_star_law'], s=2, color='black')
# ax7.set_ylabel('u* (ms⁻¹)', fontsize=18)
ax7.tick_params(axis='both', labelsize=20)
ax7.set_ylim(bottom=0, top=0.65)
ax7.yaxis.set_minor_locator(AutoMinorLocator())
ax7.grid(b=True, which='major', color='k', linestyle='-')
ax7.grid(b=True, which='minor', color='grey', linestyle='--')
ax7.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index) - 1])
ax7.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
ax7.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
ax7.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
ax7.tick_params(axis='x', labelsize=21)
for index_lines in u_star_law[u_star_law.u_star_law > 0.15].index:
    ax7.axvline(x=index_lines, color='grey', alpha=0.2)
ax7.set_ylabel('u$_{*}$ (ms⁻¹)', fontsize=24)
for index, label in enumerate(ax7.xaxis.get_ticklabels()):
    if index % 2 != 0:
        label.set_visible(False)

fig, ax6 = plt.subplots()
for index_lines in sdir_avg15min.sdir02[u_star_law.u_star_law > 0.15]:
    ax6.axhline(y=index_lines, color='grey', alpha=0.05)
ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir02'], label='Wind dir. 2m', color='#EEC900', s=0.5)
# ax6.set_ylabel('Wind Dir. (º)', fontsize=18)
ax6.set_ylim(bottom=0, top=360)
ax6.yaxis.set_major_locator(mticker.FixedLocator([0, 90, 180, 270, 360]))
ax6.yaxis.set_minor_locator(AutoMinorLocator(2))
# ax6.yaxis.set_minor_locator(mticker.FixedLocator([45,135,225,315]))
# ax6.legend(bbox_to_anchor=(0.984, 0.236),handletextpad=0.04,framealpha=0.5, frameon=False, fontsize=12, markerscale=7, loc='best', ncol=1)
ax6.grid(b=True, which='major', color='k', linestyle='-')
ax6.grid(b=True, which='minor', color='grey', linestyle='--')
ax6.set_xlim(wspd_avg15min.index[0], wspd_avg15min.index[len(wspd_avg15min.index) - 1])
ax6.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
ax6.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
ax6.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
ax6.tick_params(axis='x', labelsize=21)
ax6.set_ylabel('Wind Dir. (°)', fontsize=28)


def plot_windrose_appendix(dataframe_wsp, dataframe_sdi, bins, wspd_var, sdir_var, lab_height, lab_title_legend,
                            name):
    dataframe_wspd = copy.deepcopy(dataframe_wsp)
    dataframe_sdir = copy.deepcopy(dataframe_sdi)

    dataframe_wspd.iloc[dataframe_sdir[sdir_var].isna().nonzero()[0], :] = np.nan
    dataframe_sdir.iloc[dataframe_wspd[wspd_var].isna().nonzero()[0], :] = np.nan

    dataframe_sdir = dataframe_sdir[sdir_var].dropna()
    dataframe_wspd = dataframe_wspd[wspd_var].dropna()

    new_labels = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]
    ax = WindroseAxes.from_ax(theta_labels=new_labels)
    ax.radii_angle = 157.5
    colors_new_cmap = ['#CD919E', '#8B2323', '#8B5A00', '#CD8162', '#EEC900', 'yellowgreen', 'steelblue', '#00008B']
    #colors_new_cmap = ['#CD919E', '#8B2323', '#8B5A00', '#CD8162', '#EEC900', 'yellowgreen', 'steelblue', '#00008B',
    #                   '#EE1289']
    # colors_new_cmap = ['#CD919E','#8B2323','#8B5A00','#CD8162','#EEC900','#66CDAA','#EEEE00','#00008B','#EE1289']
    # colors_new_cmap = ['#1874CD', '#00008B', '#EEEE00', '#66CDAA', '#EEC900', '#CD8162', '#8B5A00',
    #                   '#8B2323', '#CD919E']
    if bins != 0:
        bins = bins
    else:
        bins = len(colors_new_cmap)
    ax.bar(np.array(dataframe_sdir), np.array(dataframe_wspd), nsector=16, normed=True, opening=0.95
           , colors=colors_new_cmap, bins=bins)  # edgecolor='white'
    ax.set_legend(title=lab_title_legend, loc=4, decimal_places=2)
    ax.tick_params('both', labelsize=20)
    plt.setp(ax.get_legend().get_texts(), fontsize='20')  # for legend text
    plt.setp(ax.get_legend().get_title(), fontsize='20')  # for legend title
    ax.set_title(lab_height, fontsize=24)
    # plt.gca().tight_layout()
    # plt.gca().set_size_inches(18, 12)
    # plt.savefig(path_folder + name, bbox_inches='tight', dpi=300)


if fig_windrose == True:
    plot_windrose_appendix(u_star_law, sdir_avg15min, [0, 0.1, 0.2, 0.25, 0.3, 0.35, 0.43,0.6], 'u_star_law',
                           'sdir02', 'Wind direction 2 m', 'Friction velocity (ms⁻¹)',
                           'wind_rose_friction_vel.png')
#[0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.43]
