############## SELECT TYPE OF PLOT ################################
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
from matplotlib.ticker import AutoMinorLocator
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr
import numpy as np
import matplotlib as mpl

########################################################################################################
def type_plot(x):
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    if x == 1:
        hours = md.HourLocator(interval=2) #interval=2 means mark every two hours at 00min
        dateFmt = md.DateFormatter('%d%b %H:%M')
        xlocator = md.HourLocator(interval=1) #interval=1 means mark every hour

    if x == 2:
        hours = md.DayLocator(interval=2) #mark every day at 00min
        dateFmt = md.DateFormatter('%d%b')
        xlocator = md.HourLocator(byhour=[0]) #Limits the datetimes to those whose hours are equal to 12

    if x == 3:
        hours = md.MinuteLocator(interval=30)
        dateFmt = md.DateFormatter('%d%b %H:%M')
        xlocator = md.MinuteLocator(byminute=[0, 15, 30, 45], interval=1)
    return hours, dateFmt, xlocator
############################################################################################################
def plot_total_nb_15min(dataframe_15min, dataframe_15min_mass, diameters, type_mean_diam, lab_15min, title,label_top,label_bottom, x,
                        yaxis_log, rel_conc, path_folder, name_png):
    """This function allows to create a plot of the PSD during a time series"""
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
    hours, dateFmt, xlocator = type_plot(x)

    # yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
    # rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes
    mean_log_diam = np.sqrt(diameters.diam_min * diameters.diam_max)

    if type_mean_diam == 'log_mean':
        diameters.diam_mean = mean_log_diam

    last_col = dataframe_15min.shape[1] - 1

    fig, ((ax1, ax3)) = plt.subplots(nrows=2, ncols=1, sharex='col', sharey=False,
                                     gridspec_kw={'hspace': 0.2, 'wspace': 0.3})
    # Subplot total number particles
    ax1.plot(dataframe_15min.index,
             dataframe_15min['Cn'], label=lab_15min, color='black')
    # ax1.scatter(dataframe_15min.index,
    # dataframe_15min['Cn'], color='black')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    ax1.set_ylabel(label_top, fontsize=18)
    # ax1.set_ylabel(' Number conc. 0.20-17.78µm (# m⁻³)',fontsize=18)
    if yaxis_log == True:
        ax1.set_yscale('log')
    # ax1.set_ylim(bottom=10, top = 10**9)
    ax1.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    # ax1.yaxis.set_minor_locator(AutoMinorLocator())
    # n = np.linspace(1, 8, 8)
    # levels=np.power(10,n)
    colors_new_cmap = ['#00008B', '#104E8B', 'yellow', 'orange', '#CD8162', '#8B5A00',
                       '#8B2323']
    #colors_new_cmap = ['#00008B', '#104E8B', '#436EEE', '#63B8FF', '#76EEC6', '#EEC900', '#CD8162', '#8B5A00',
   #                    '#8B2323']
    b = []
    for i in colors_new_cmap:
        b.append(mpl.colors.to_hex(i))

    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        'Custom cmap', b, 8)
    ax2 = ax1.twinx()
    CS = ax2.contourf(dataframe_15min.index, diameters.diam_mean,
                      np.transpose(dataframe_15min.iloc[:, 0:last_col]),
                       cmap=cmap, alpha=0.5)
    ax2.set_yscale('log')
    p2 = ax2.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.884, p2[2] - p2[0], 0.018])
    cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out', length=2, pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label(label_top+' per bin', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label(label_top+' per bin', fontsize=13, labelpad=-10, y=0.8)
        # cbar.set_label('Number conc. 0.39-42µm (# m⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    ax2.set_ylabel('$\mathregular{D_i}$ (μm)', fontsize=18)
    ax2.set_ylim(0.26417, diameters.diam_mean.max())
    leg1 = ax1.legend(frameon=False, fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax1.set_zorder(ax2.get_zorder() + 1)
    ax1.patch.set_visible(False)

    # ax2.add_artist(leg1)
    # leg1.remove()
    ax1.set_xlim(dataframe_15min.index[0], dataframe_15min.index[len(dataframe_15min.index) - 1])
    # ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    # Subplot mass concent 15min
    ax3.plot(dataframe_15min_mass.index,
             dataframe_15min_mass['Cn_mass'], label=lab_15min, color='black')
    # ax3.scatter(dataframe_15min_mass.index,
    # dataframe_15min_mass['Cn_mass'], color='black')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    ax3.set_ylabel(label_bottom, fontsize=18)
    if yaxis_log == True:
        ax3.set_yscale('log')
    # ax3.set_ylim(bottom=10**-4, top = 7*10**5)
    ax3.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    # ax1.yaxis.set_minor_locator(AutoMinorLocator())
    # n = np.linspace(-4, 5, 10)
    # levels=np.power(10,n)
    ax4 = ax3.twinx()
    colors_new_cmap = ['#00008B', '#104E8B', '#436EEE', 'yellow', 'orange', '#CD8162', '#8B5A00',
                        '#8B2323']

    b = []
    for i in colors_new_cmap:
        b.append(mpl.colors.to_hex(i))

    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        'Custom cmap', b, 8)
    CS = ax4.contourf(dataframe_15min_mass.index, diameters.diam_mean,
                      np.transpose(dataframe_15min_mass.iloc[:, 0:last_col]),
                       cmap=cmap, alpha=0.5)
    ax4.set_yscale('log')
    p2 = ax4.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.465, p2[2] - p2[0], 0.018])
    cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out', length=2, pad=0, labelsize=14)
    if rel_conc == True:
        cbar.set_label(label_bottom+' per bin', fontsize=13, labelpad=-10, y=0.8)
    else:
        cbar.set_label(label_bottom+' per bin', fontsize=13, labelpad=-10, y=0.8)
        # cbar.set_label('Mass conc. 0.39-42µm (μgm⁻³ µm)', fontsize=13, labelpad=-10, y=0.8)
    ax4.set_ylabel('$\mathregular{D_i}$ (μm)', fontsize=18)
    ax4.set_ylim(0.26417, diameters.diam_mean.max())
    leg1 = ax3.legend(frameon=False, fontsize=18, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax3.set_zorder(ax4.get_zorder() + 1)
    ax3.patch.set_visible(False)
    ax3.set_xlim(dataframe_15min_mass.index[0], dataframe_15min_mass.index[len(dataframe_15min_mass.index) - 1])
    ax3.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    if x == 2:
        for index, label in enumerate(ax3.xaxis.get_ticklabels()):
            if index % 2 != 0:
                label.set_visible(False)
    # ax3.tick_params(axis='x',rotation=30)
    fig.set_size_inches(20, 10)
    # fig.text(0.08, 0.5, ' Number conc. 0.20-17.78µm (# m⁻³)',fontsize=18,va='center', rotation='vertical',weight='bold')
    # fig.text(0.52, 0.5, ' Mass conc. 0.20-17.78µm (μgm⁻³)',fontsize=18, va='center', rotation='vertical',weight='bold')
    fig.suptitle(title, fontsize=25)
    fig.savefig(path_folder + name_png)

def plot_twovariables(dataframe1,dataframe2,name_var1,name_var2,units_var,x,path_folder,name_plot):
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    hours, dateFmt, xlocator = type_plot(x)
    fig, ax3 = plt.subplots()
    #plt.scatter(L01.index, L01, label='L at 1m', marker='.',s=2, color='red')
    #plt.scatter(L03.index, L03, label='L at 3m', marker='.',s=2, color='orange')
    plt.plot(dataframe1.index, dataframe1[name_var1], '.-', markersize=2, label=(name_var1), color='red')
    plt.plot(dataframe2.index, dataframe2[name_var2], '.-', markersize=2, label=(name_var2), color='blue')
    #plt.plot(dataframe.index, L03, '.-', markersize=2, label='L at 3m', color='orange')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=28, markerscale=4)
    # plt.title('Info')
    plt.ylabel((name_var1 + units_var),fontsize=32)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.tick_params(axis='both', labelsize=32)
    plt.xticks(rotation=30)
    ax3.set_xlim(dataframe1.index[0], dataframe1.index[len(dataframe1.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker

    #plt.tight_layout()
    fig.set_size_inches(16, 10)
    fig.savefig(path_folder + name_plot)

def plot_twovariables_series(series1,series2,name_var1,name_var2,label_axisy,x,path_folder,name_plot):
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    hours, dateFmt, xlocator = type_plot(x)
    fig, ax3 = plt.subplots()
    #plt.scatter(L01.index, L01, label='L at 1m', marker='.',s=2, color='red')
    #plt.scatter(L03.index, L03, label='L at 3m', marker='.',s=2, color='orange')
    plt.plot(series1.index, series1, '.-', markersize=2, label=(name_var1), color='red')
    plt.plot(series2.index, series2, '.-', markersize=2, label=(name_var2), color='blue')
    #plt.plot(dataframe.index, L03, '.-', markersize=2, label='L at 3m', color='orange')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    plt.legend(framealpha=0.4, frameon=True, fontsize=20, markerscale=4)
    # plt.title('Info')
    plt.ylabel(label_axisy,fontsize=18)
    ax3.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.set_xlim(series1.index[0], series1.index[len(series1.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    #plt.tight_layout()
    fig.set_size_inches(16, 10)
    ax3.set_ylim(0.25*10**-6,7*10**-6)
    for index, label in enumerate(ax3.xaxis.get_ticklabels()):
        if index % 2 != 0:
            label.set_visible(False)
    fig.savefig(path_folder + name_plot)

def plot_two_general_variables(dataframe1,name_var1,name_var2,name_var3, gen_var,path_folder,bot,top,name_plot):
    fig, ax3 = plt.subplots()
    #plt.scatter(L01.index, L01, label='L at 1m', marker='.',s=2, color='red')
    #plt.scatter(L03.index, L03, label='L at 3m', marker='.',s=2, color='orange')
    plt.plot(dataframe1[name_var1], dataframe1[name_var2], '.-', markersize=2, label=(name_var2), color='red')
    plt.plot(dataframe1[name_var1], dataframe1[name_var3], '.-', markersize=2, label=(name_var3), color='blue')
    #plt.plot(dataframe.index, L03, '.-', markersize=2, label='L at 3m', color='orange')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=28, markerscale=4)
    # plt.title('Info')
    plt.ylabel((gen_var),fontsize=32)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.set_ylim(bot,top)
    ax3.tick_params(axis='both', labelsize=32)
    plt.xticks(rotation=30)
    #plt.tight_layout()
    fig.set_size_inches(16, 10)
    fig.savefig(path_folder + name_plot)




def plot_variables(dataframe1,name_var,units_var,x,path_folder,name_plot):
    # daily plot x==1; monthly plot x==2; hourly plot x==3
    hours, dateFmt, xlocator = type_plot(x)
    fig, ax3 = plt.subplots()
    #plt.scatter(L01.index, L01, label='L at 1m', marker='.',s=2, color='red')
    #plt.scatter(L03.index, L03, label='L at 3m', marker='.',s=2, color='orange')
    plt.plot(dataframe1.index, dataframe1[name_var], '.-', markersize=2, label=(name_var), color='red')
    #plt.plot(dataframe2.index, dataframe2[name_var], '.-', markersize=2, label=(name_var+lab_dat2), color='blue')
    #plt.plot(dataframe.index, L03, '.-', markersize=2, label='L at 3m', color='orange')
    #plt.ylim(-20, 40) #the maximum is around 27m/s
    plt.legend(framealpha=1, frameon=True, fontsize=28, markerscale=4)
    # plt.title('Info')
    plt.ylabel((name_var + units_var),fontsize=32)
    #plt.xlabel('Time')
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    ax3.tick_params(axis='both', labelsize=32)
    plt.xticks(rotation=30)
    ax3.set_xlim(dataframe1.index[0], dataframe1.index[len(dataframe1.index)-1])
    ax3.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    #plt.tight_layout()
    fig.set_size_inches(16, 10)
    fig.savefig(path_folder + name_plot)

def plot_correlation(dataframe_fidas1,dataframe_fidas2,name_var,label_varx, label_vary, units_var,path_folder,name_plot):
    #len_dataframe1=len(dataframe_fidas1)
    #len_dataframe2=len(dataframe_fidas2)
    #if (len_dataframe1!=len_dataframe2) & (len_dataframe1>len_dataframe2):
    #    dataframe_fidas1=dataframe_fidas1[0:len_dataframe2]
    #elif (len_dataframe1!=len_dataframe2) & (len_dataframe2>len_dataframe1):
    #    dataframe_fidas2 = dataframe_fidas2[0:len_dataframe1]
    if name_var != '':
        dataframe_fidas1 = dataframe_fidas1[name_var]
        dataframe_fidas2 = dataframe_fidas2[name_var]
    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    #plt.scatter(sdir_mean['sdir008'], sdir_mean['sdir01'], marker='.',s=5)
    #plt.scatter(sdir_mean['sdir008'], sdir_mean['sdir02'],  marker='.',s=5)
    #plt.scatter(sdir_mean['sdir01'], sdir_mean['sdir02'],  marker='.',s=5)
    #plt.scatter(sdir_mean['sdir01'], sdir_mean['sdir03'],  marker='.',s=5)

    plt.scatter(dataframe_fidas1, dataframe_fidas2, marker='.',s=5)
    #We delete nan values because if not we can't apply linear regression
    dataframe_fidas1 = dataframe_fidas1.dropna()
    dataframe_fidas2 = dataframe_fidas2.dropna()

    model = LinearRegression().fit(np.array(dataframe_fidas1).reshape((-1, 1)),
                                   dataframe_fidas2)
    intercept = model.intercept_  # intercept
    slope = (model.coef_).item()  # slope
    corr, _ = pearsonr(dataframe_fidas1, dataframe_fidas2)
    # plot regression line
    plt.plot(dataframe_fidas1, slope * dataframe_fidas1 + intercept, color='brown', linewidth=2)

    # regression equations
    plt.text(dataframe_fidas2.min(),dataframe_fidas2.max(), 'y={:.2f}*x+{:.2f}  R={:.2f}'.format(slope, intercept, corr), color='brown', fontweight='bold',
             size=25)
    #dataframe_fidas1[0], dataframe_fidas2[-1]
    #plt.ylim(0, 360)
    #plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=32)
    plt.title('Correlation')
    plt.ylabel((label_vary + units_var),fontsize=32)
    plt.xlabel((label_varx + units_var),fontsize=32)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    #plt.tight_layout()
    fig.set_size_inches(16, 10)
    fig.savefig(path_folder + name_plot)

def plot_correlation_two_vars(var1,var2,label_varx, label_vary, path_folder,name_plot):

    fig, ax3 = plt.subplots()
    # ax1=plt.subplot(4, 3, 2)
    #plt.scatter(sdir_mean['sdir008'], sdir_mean['sdir01'], marker='.',s=5)
    #plt.scatter(sdir_mean['sdir008'], sdir_mean['sdir02'],  marker='.',s=5)
    #plt.scatter(sdir_mean['sdir01'], sdir_mean['sdir02'],  marker='.',s=5)
    #plt.scatter(sdir_mean['sdir01'], sdir_mean['sdir03'],  marker='.',s=5)

    plt.scatter(var1, var2, marker='.',s=20)
    plt.xlim(min(var1),max(var1))
    #We delete nan values because if not we can't apply linear regression
    var1 = var1.dropna()
    var2 = var2.dropna()

    model = LinearRegression().fit(np.array(var1).reshape((-1, 1)),
                                   var2)
    intercept = model.intercept_  # intercept
    slope = (model.coef_).item()  # slope
    corr, _ = pearsonr(var1, np.array(var2))
    # plot regression line
    plt.plot(var1, slope * var1 + intercept, color='brown', linewidth=2)

    # regression equations
    plt.text(var1.min(),var2.max(), 'y={:.2f}*x+{:.2f}  R={:.2f}'.format(slope, intercept, corr), color='brown', fontweight='bold',
             size=25)
    #dataframe_fidas1[0], dataframe_fidas2[-1]
    #plt.ylim(0, 360)
    #plt.legend(framealpha=1, frameon=True, fontsize=12, markerscale=4)
    plt.rc('ytick', labelsize=32)
    plt.title('Correlation')
    plt.ylabel((label_vary ),fontsize=32)
    plt.xlabel((label_varx ),fontsize=32)
    plt.grid(b=True, which='major', color='k', linestyle='-')
    plt.grid(b=True, which='minor', color='grey', linestyle='--')
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    #plt.tight_layout()
    fig.set_size_inches(16, 10)
    fig.savefig(path_folder + name_plot)