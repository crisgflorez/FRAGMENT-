#!/usr/bin/env python
import pandas as pd
import numpy as np
import datetime
from datetime import datetime
import matplotlib.colors as colors
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
from collections import OrderedDict
from matplotlib.pyplot import cm
from scipy.optimize import curve_fit
import math
from matplotlib.ticker import AutoMinorLocator
from matplotlib import ticker, cm
import matplotlib.ticker as mticker
import matplotlib.ticker as mtick
from matplotlib.ticker import AutoMinorLocator
import copy
from scipy.integrate import quad
import matplotlib as mpl
from scipy.stats import norm
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr
from matplotlib.colors import LogNorm
from windrose_adapted import WindroseAxes, clean
from windrose_adapted import WindAxes
import statsmodels.formula.api as smf
import statsmodels.api as sm
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
from glob import glob
from plots import plot_total_nb_15min
from matplotlib.ticker import ScalarFormatter, LogLocator, NullFormatter
import matplotlib.patheffects as pe
from matplotlib.patches import Rectangle, ConnectionPatch
import matplotlib.gridspec as gridspec
from plots_PSD import type_plot
fig_previous_tests_psds=False

#Plots for the paper or tests
def normal_distribution(x, mu, sigma):
    return (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-(x - mu) ** 2 / (2 * sigma ** 2))

# Define the log-normal probability density function (PDF)
def log_normal(x, mu, sigma, scale):
    return (1 / (x * sigma * np.sqrt(2 * np.pi))) * np.exp(-((np.log(x) - mu) ** 2) / (2 * sigma ** 2)) * scale

# Define the bimodal log-normal function
def bimodal_log_normal(x, mu1_fixed, sigma1, scale1, mu2, sigma2, scale2):
    return log_normal(x, mu1_fixed, sigma1, scale1) + log_normal(x, mu2, sigma2, scale2)

# Define the trimodal log-normal function
def trimodal_log_normal(x, mu1_fixed, sigma1, scale1, mu2, sigma2, scale2, mu3, sigma3, scale3):
    return (log_normal(x, mu1_fixed, sigma1, scale1) +
            log_normal(x, mu2, sigma2, scale2) +
            log_normal(x, mu3, sigma3, scale3))

def figfluxes_vs_u_star_iceland(u_star_la, color_variable_name,color_variable,F_diffusive_nb_ori, F_diffusive_n,F_diffusive_mass_ori, F_diffusive_mas, Q_avg15mi,dmean_15mi,
               common_vals, common_size_with_morocco, dir_w, name,name2,name3,name4,name5,name6, path_folder):
    # This figure has to be done with the integrated resolution of the bins (4 by 4)
    # select_wind_dir==True means we want to make the plot considering only one wind direction
    # dir_w=='mhamid'means we consider only wind direction coming from M'hamid'
    # common_vals==True means we consider exactly the same values of F and Q
    #F_diffusive_nb_ori and F_diffusive_mass_ori in original size bin resolution
    #F_diffusive_n and F_diffusive_mas in integrated size bin resolution
    #I use the integration of bins 4 by 4 but then in order to select the same size range as in Morocco
    #I recalculate the total amount of particles using the original size bin because in Morocco the last integrated bin had 3 bins instead of 4
    #if common_size_with_morocco==True this means we use the total amount of particles from 0.86 microns to 19.11microns
    #if common_size_with_morocco==False this means we use the total amount of particles from 0.86 microns to 27.38microns


    F_diffusive_mass_orig = copy.deepcopy(F_diffusive_mass_ori)
    F_diffusive_nb_orig = copy.deepcopy(F_diffusive_nb_ori)
    F_diffusive_mass = copy.deepcopy(F_diffusive_mas)
    F_diffusive_nb = copy.deepcopy(F_diffusive_n)
    dmean_15min = copy.deepcopy(dmean_15mi)
    # We remove the diffusive_flux values in which total net diffusive flux in mass and number is negative
    F_diffusive_mass.iloc[(np.where(F_diffusive_nb.Cn < 0))[0]] = np.nan
    F_diffusive_nb.iloc[(np.where(F_diffusive_mass.Cn_mass < 0))[0]] = np.nan
    F_diffusive_mass.iloc[(np.where(F_diffusive_mass.Cn_mass < 0))[0]] = np.nan
    F_diffusive_nb.iloc[(np.where(F_diffusive_nb.Cn < 0))[0]] = np.nan
    color_variable = copy.deepcopy(color_variable)
    Q_avg15min = copy.deepcopy(Q_avg15mi)
    u_star_law = copy.deepcopy(u_star_la)

    # We also select only the timesteps in which all the bins above the anthropogenic mode are positive
    # 1:14 means from diam_min=0.65microns to diam_max=27.38microns
    F_diffusive_nb.loc[
        F_diffusive_mass[(F_diffusive_mass.iloc[:, 1:14] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass.loc[
        F_diffusive_nb[(F_diffusive_nb.iloc[:, 1:14] <= 0).any(axis=1)].index] = np.nan
    # we filter the rest of the negative values
    F_diffusive_nb.loc[
        F_diffusive_nb[(F_diffusive_nb.iloc[:, 1:14] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass.loc[
        F_diffusive_mass[(F_diffusive_mass.iloc[:, 1:14] <= 0).any(axis=1)].index] = np.nan

    # We recalculate the total nb and mass of particles removing the first 2 bins in integrated size bin
    # So cn and cn_mass are the total amount of particles from 0.65microns to 27.38 microns in integrated size bin
    F_diffusive_nb.Cn = F_diffusive_nb.iloc[:, 1:14].sum(axis=1, min_count=1)
    F_diffusive_mass.Cn_mass = F_diffusive_mass.iloc[:, 1:14].sum(axis=1, min_count=1)

    # So cn and cn_mass are the total amount of particles from 0.65microns to 19.10 microns in original size bin to match Moroccan results
    F_diffusive_nb_orig.Cn = F_diffusive_nb_orig.iloc[:, 4:51].sum(axis=1, min_count=1)
    F_diffusive_mass_orig.Cn_mass = F_diffusive_mass_orig.iloc[:, 4:51].sum(axis=1, min_count=1)

    if common_vals == True:
        #common vals refers to coincident measurements between F and Q
        # We remove the diffusive_flux values in which saltation flux is nan
        # Be careful because sometimes we do not have a value of Q but we have a value of the diameter of the saltator
        #This is because Martina considered fluxes only if fit had r^2 > 0.5
        dmean_15min.iloc[Q_avg15min.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
        F_diffusive_mass.iloc[Q_avg15min.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
        Q_avg15min.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
        dmean_15min.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
        #We remove the periods in which I have determined that there is not F with the criteria of above 0.65microns and below 27.38microns
        F_diffusive_nb_orig.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
        F_diffusive_mass_orig.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan

    if common_size_with_morocco == True:
        F_diffusive_nb.Cn=F_diffusive_nb_orig.Cn
        F_diffusive_mass.Cn_mass=F_diffusive_mass_orig.Cn_mass

    sandblasting_eff = pd.DataFrame((F_diffusive_mass.Cn_mass / 10 ** (9)) / (Q_avg15min.Q_santri4_bf))

    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=False, sharey=False,
                                                  gridspec_kw={'hspace': 0.19})
    # We plot diffusive flux in microg/m²s versus u_star_law
    plt.rc('ytick', labelsize=15)
    plt.rc('xtick', labelsize=15)

    a = np.linspace(0, 360, 9)
    colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']

    b = []
    for i in colors_new_cmap:
        b.append(mpl.colors.to_hex(i))

    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        'Custom cmap', b, len(a) - 1)

    norm = mpl.colors.BoundaryNorm(a, len(a) - 1)

    ax1.minorticks_on()
    ax1.set_axisbelow(True)
    # sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=zeta_law.zeta_law, cmap=cmap, marker="*",
    #                 s=21, norm=norm, alpha=1, edgecolors='none')
    if color_variable_name=='Wind direction 2m (°)':
        sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=color_variable.sdir02, cmap=cmap, norm=norm,
                         marker="*",
                         s=50, alpha=1, edgecolors='none', zorder=33)
    elif color_variable_name=='Saltation flux (gm⁻¹s⁻¹)':
        sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=color_variable.Q_santri4_bf*1000, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
    elif color_variable_name=='Mean diameter of saltator (µm)':
        sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=color_variable.dmean_Q_santri4, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
    # sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=zeta_law.zeta_law, cmap=cmap, norm=norm,marker="*",
    #                 s=21,alpha=1, edgecolors='none',zorder=10)
    # We delete nan values because if not we can't apply linear regression
    # We remove the diffusive_flux values in which total net diffusive flux in mass is negative
    F_diffusive_mass2 = copy.deepcopy(F_diffusive_mass)
    u_star_law2 = copy.deepcopy(u_star_law)
    F_diffusive_mass2.iloc[u_star_law2.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    u_star_law2.iloc[F_diffusive_mass2.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
    F_diffusive_mass2 = F_diffusive_mass2.Cn_mass.dropna()

    Q_avg15min2 = copy.deepcopy(Q_avg15min)
    Q_avg15min2.iloc[u_star_law2.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    Q_avg15min2 = Q_avg15min2.Q_santri4_bf.dropna()
    u_star_law2 = u_star_law2.u_star_law.dropna()

    # We focus for u*>0.16
    # We focus for u*>0.3
    #u_star_law2[u_star_law2 < 0.3] = np.nan
    u_star_law2[Q_avg15min2*1000 < 20] = np.nan
    F_diffusive_mass2[u_star_law2.isna().to_numpy().nonzero()[0]] = np.nan
    F_diffusive_mass2 = F_diffusive_mass2.dropna()
    u_star_law2 = u_star_law2.dropna()
    fit = np.polyfit(np.log(u_star_law2), np.log(F_diffusive_mass2), 1)
    x = np.linspace(u_star_law2.min(), u_star_law2.max(), 1000000)
    ax1.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
    #print('F vs u* for u*>0.16m/s')
    print(fit)
    x_1 = sm.add_constant(np.log(u_star_law2))
    res1 = sm.OLS(endog=np.log(F_diffusive_mass2), exog=x_1).fit()
    slope = res1.params[0]
    print(res1.summary())
    ax1.text(0.011, 0.935,
             'F=(%.2e)u$_*^{%.2f}$ for Q>20g/(ms), R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=ax1.transAxes,
             color='black',
             size=17, bbox=dict(facecolor='white', edgecolor='none'),
             weight='bold')  # 0.011, 0.88 'F$_{{d}}$=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.1ms⁻¹'
    #F=(%.2e)u$_*^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f
    # We focus for u*>0.2
    # u_star_law2[u_star_law2 < 0.2] = np.nan
    # F_diffusive_mass2[u_star_law2.isna().to_numpy().nonzero()[0]] = np.nan
    # F_diffusive_mass2 = F_diffusive_mass2.dropna()
    # u_star_law2 = u_star_law2.dropna()
    # fit = np.polyfit(np.log(u_star_law2), np.log(F_diffusive_mass2), 1)
    # x = np.linspace(u_star_law2.min(), u_star_law2.max(), 1000000)
    # ax1.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
    # print('F vs u* for u*>0.2m/s')
    # print(fit)
    # x_1 = sm.add_constant(np.log(u_star_law2))
    # res1 = sm.OLS(endog=np.log(F_diffusive_mass2), exog=x_1).fit()
    # print(res1.summary())
    # ax1.text(0.011, 0.88,
    #          'F=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
    #          transform=ax1.transAxes,
    #          color='#EE9A00',
    #          size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 0.011, 0.81,

    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.set_ylabel('Diffusive flux (μgm⁻²s⁻¹)', fontsize=17)
    ax1.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    ax1.set_ylim(2 * 10 ** (0), 2 * 10 ** 4)
    # ax1.set_ylim(8 * 10 ** (-4), 1 * 10 ** 4)
    ax1.set_xlim(0.1, 0.7)
    ax1.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax1.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax1.set_axisbelow(True)
    ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')

    # We plot saltation flux in g/ms versus u_star_law. Data are in kg but for representation we use g so we multiply by 1000
    ax2.minorticks_on()
    if color_variable_name=='Wind direction 2m (°)':
        sc = ax2.scatter(u_star_law.u_star_law, Q_avg15min.Q_santri4_bf * 1000, c=color_variable.sdir02, cmap=cmap, norm=norm,
                         marker="*",
                         s=50, alpha=1, edgecolors='none', zorder=33)
    elif color_variable_name=='Saltation flux (gm⁻¹s⁻¹)':
        sc = ax2.scatter(u_star_law.u_star_law, Q_avg15min.Q_santri4_bf * 1000, c=color_variable.Q_santri4_bf*1000, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
    elif color_variable_name=='Mean diameter of saltator (µm)':
        sc = ax2.scatter(u_star_law.u_star_law, Q_avg15min.Q_santri4_bf * 1000, c=color_variable.dmean_Q_santri4, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5,zorder=33)

    Q_avg15min2 = copy.deepcopy(Q_avg15min)
    u_star_law4 = copy.deepcopy(u_star_law)
    Q_avg15min2.iloc[u_star_law4.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    u_star_law4.iloc[Q_avg15min2.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
    Q_avg15min2 = Q_avg15min2.Q_santri4_bf.dropna()
    u_star_law4 = u_star_law4.u_star_law.dropna()


    # We focus for u*>0.16
    # We focus for u*>0.3
    # u_star_law2[u_star_law2 < 0.3] = np.nan
    u_star_law4[Q_avg15min2 * 1000 < 20] = np.nan
    # We focus for u*>0.16
    #u_star_law4[u_star_law4 < 0.3] = np.nan
    Q_avg15min2[u_star_law4.isna().to_numpy().nonzero()[0]] = np.nan
    Q_avg15min2 = Q_avg15min2.dropna()
    u_star_law4 = u_star_law4.dropna()
    fit = np.polyfit(np.log(u_star_law4), np.log(Q_avg15min2 * 1000), 1)
    x = np.linspace(u_star_law4.min(), u_star_law4.max(), 1000000)
    ax2.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
    #print('Q vs u* for u*>0.16')
    print(fit)
    x_1 = sm.add_constant(np.log(u_star_law4))
    res1 = sm.OLS(endog=np.log(Q_avg15min2 * 1000), exog=x_1).fit()
    print(res1.summary())
    ax2.text(1.211, 0.935,
             'Q=(%.2e)u$_*^{%.2f}$ for Q>20g/(ms), R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=ax1.transAxes,
             color='black',
             size=17, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, 0.88
    #'Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f'
    # # We focus for u*>0.2
    # u_star_law4[u_star_law4 < 0.2] = np.nan
    # Q_avg15min2[u_star_law4.isna().to_numpy().nonzero()[0]] = np.nan
    # Q_avg15min2 = Q_avg15min2.dropna()
    # u_star_law4 = u_star_law4.dropna()
    # fit = np.polyfit(np.log(u_star_law4), np.log(Q_avg15min2*1000), 1)
    # x = np.linspace(u_star_law4.min(), u_star_law4.max(), 1000000)
    # ax2.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
    # print('Q vs u* for u*>0.2')
    # print(fit)
    # x_1 = sm.add_constant(np.log(u_star_law4))
    # res1 = sm.OLS(endog=np.log(Q_avg15min2*1000), exog=x_1).fit()
    # print(res1.summary())
    # ax2.text(1.211, 0.88,
    #          'Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
    #          transform=ax1.transAxes,
    #          color='#EE9A00',
    #          size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, 0.81

    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_ylabel('Saltation flux (gm⁻¹s⁻¹)', fontsize=17)
    ax2.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    ax2.set_ylim(1 * 10 ** (-2), 10 ** 3)
    # ax2.set_ylim(1 * 10 ** (-5), 10 ** 0)
    ax2.set_xlim(0.1, 0.7)
    ax2.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax2.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax2.set_axisbelow(True)
    ax2.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax2.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax2.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax2.xaxis.grid(which='minor', color='gray', linestyle='dashed')

    if color_variable_name=='Wind direction 2m (°)':
        sc = ax3.scatter(u_star_law.u_star_law, sandblasting_eff, c=color_variable.sdir02, cmap=cmap, norm=norm,
                         marker="*",
                         s=50, alpha=1, edgecolors='none', zorder=33)
    elif color_variable_name=='Saltation flux (gm⁻¹s⁻¹)':
        sc = ax3.scatter(u_star_law.u_star_law, sandblasting_eff, c=color_variable.Q_santri4_bf*1000, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
    elif color_variable_name=='Mean diameter of saltator (µm)':
        sc = ax3.scatter(u_star_law.u_star_law, sandblasting_eff, c=color_variable.dmean_Q_santri4, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
    sandblasting_eff2 = copy.deepcopy(sandblasting_eff)
    u_star_law5 = copy.deepcopy(u_star_law)
    sandblasting_eff2.iloc[u_star_law5.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    u_star_law5.iloc[sandblasting_eff2[0].isna().to_numpy().nonzero()[0], :] = np.nan
    sandblasting_eff2 = sandblasting_eff2[0].dropna()

    Q_avg15min2 = copy.deepcopy(Q_avg15min)
    Q_avg15min2.iloc[u_star_law5.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    Q_avg15min2 = Q_avg15min2.Q_santri4_bf.dropna()
    u_star_law5 = u_star_law5.u_star_law.dropna()

    # We focus for u*>0.16
    # We focus for u*>0.3
    # u_star_law2[u_star_law2 < 0.3] = np.nan
    u_star_law5[Q_avg15min2 * 1000 < 20] = np.nan
    # We focus for u*>0.16
    #u_star_law5[u_star_law5 < 0.3] = np.nan
    sandblasting_eff2[u_star_law5.isna().to_numpy().nonzero()[0]] = np.nan
    sandblasting_eff2 = sandblasting_eff2.dropna()
    u_star_law5 = u_star_law5.dropna()
    fit = np.polyfit(np.log(u_star_law5), np.log(sandblasting_eff2), 1)
    x = np.linspace(u_star_law5.min(), u_star_law5.max(), 1000000)
    ax3.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
    #print('F/Q vs u* for u*>0.16m/s')
    print(fit)
    x_1 = sm.add_constant(np.log(u_star_law5))
    res1 = sm.OLS(endog=np.log(sandblasting_eff2), exog=x_1).fit()
    print(res1.summary())
    ax3.text(0.011, -0.25,
             'F/Q=(%.2e)u$_*^{%.2f}$ for Q>20g/(ms), R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=ax1.transAxes,
             color='black',
             size=17, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 0.011, -0.307
    #'F/Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f'
    # # We focus for u*>0.2
    # u_star_law5[u_star_law5 < 0.2] = np.nan
    # sandblasting_eff2[u_star_law5.isna().to_numpy().nonzero()[0]] = np.nan
    # sandblasting_eff2 = sandblasting_eff2.dropna()
    # u_star_law5 = u_star_law5.dropna()
    # fit = np.polyfit(np.log(u_star_law5), np.log(sandblasting_eff2), 1)
    # x = np.linspace(u_star_law5.min(), u_star_law5.max(), 1000000)
    # ax3.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
    # print('F/Q vs u* for u*>0.2m/s')
    # print(fit)
    # x_1 = sm.add_constant(np.log(u_star_law5))
    # res1 = sm.OLS(endog=np.log(sandblasting_eff2), exog=x_1).fit()
    # print(res1.summary())
    # ax3.text(0.011, -0.307,
    #          'F/Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
    #          transform=ax1.transAxes,
    #          color='#EE9A00',
    #          size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 0.011, -0.377
    ax3.set_xscale('log')
    ax3.set_yscale('log')
    ax3.set_ylim(10 ** (-6), 5 * 10 ** (-3))
    ax3.set_xlim(0.1, 0.7)
    ax3.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax3.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax3.set_ylabel('F/Q (m⁻¹)', fontsize=17)
    ax3.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    ax3.set_axisbelow(True)
    ax3.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax3.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax3.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax3.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax3.minorticks_on()

    if color_variable_name=='Wind direction 2m (°)':
        sc = ax4.scatter(Q_avg15min.Q_santri4_bf * 1000, sandblasting_eff, c=color_variable.sdir02, cmap=cmap, norm=norm,
                         marker="*",
                         s=50, alpha=1, edgecolors='none', zorder=33)
    elif color_variable_name=='Saltation flux (gm⁻¹s⁻¹)':
        sc = ax4.scatter(Q_avg15min.Q_santri4_bf * 1000, sandblasting_eff, c=color_variable.Q_santri4_bf*1000, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
    elif color_variable_name=='Mean diameter of saltator (µm)':
        sc = ax4.scatter(Q_avg15min.Q_santri4_bf * 1000, sandblasting_eff, c=color_variable.dmean_Q_santri4, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)

    sandblasting_eff3 = copy.deepcopy(sandblasting_eff)
    Q_avg15min3 = copy.deepcopy(Q_avg15min)
    sandblasting_eff3.iloc[Q_avg15min3.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
    Q_avg15min3.iloc[sandblasting_eff3[0].isna().to_numpy().nonzero()[0], :] = np.nan
    sandblasting_eff3 = sandblasting_eff3[0].dropna()
    Q_avg15min3 = Q_avg15min3.Q_santri4_bf.dropna()

    # We focus for u*>0.16
    sandblasting_eff4 = copy.deepcopy(sandblasting_eff)
    Q_avg15min4 = copy.deepcopy(Q_avg15min)
    sandblasting_eff4.iloc[Q_avg15min4.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
    Q_avg15min4.iloc[sandblasting_eff4[0].isna().to_numpy().nonzero()[0], :] = np.nan
    #sandblasting_eff4[u_star_law.u_star_law < 0.3] = np.nan
    #Q_avg15min4[u_star_law.u_star_law < 0.3] = np.nan

    sandblasting_eff4[Q_avg15min4.Q_santri4_bf * 1000 < 20] = np.nan
    Q_avg15min4[Q_avg15min4.Q_santri4_bf * 1000 < 20] = np.nan


    sandblasting_eff4 = sandblasting_eff4[0].dropna()
    Q_avg15min4 = Q_avg15min4.Q_santri4_bf.dropna()

    fit = np.polyfit(np.log(Q_avg15min4 * 1000), np.log(sandblasting_eff4), 1)
    #print('F/Q vs Q for u*>0.16m/s')
    print(fit)
    x_1 = sm.add_constant(np.log(Q_avg15min4 * 1000))
    res1 = sm.OLS(endog=np.log(sandblasting_eff4), exog=x_1).fit()
    print(res1.summary())
    x = np.linspace(Q_avg15min4.min() * 1000, Q_avg15min4.max() * 1000, 1000000)
    ax4.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
    # regression equations
    ax4.text(1.211, -0.256,
             'F/Q=(%.2e)Q$^{%.2f}$ for Q>20g/(ms), R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=ax1.transAxes,
             color='black',
             size=17, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, -0.310
    # 'F/Q=(%.2e)Q$^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f'
    # # We focus for u*>0.2
    # sandblasting_eff5 = copy.deepcopy(sandblasting_eff)
    # Q_avg15min5 = copy.deepcopy(Q_avg15min)
    # sandblasting_eff5.iloc[Q_avg15min5.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
    # Q_avg15min5.iloc[sandblasting_eff5[0].isna().to_numpy().nonzero()[0], :] = np.nan
    # sandblasting_eff5[u_star_law.u_star_law < 0.2] = np.nan
    # Q_avg15min5[u_star_law.u_star_law < 0.2] = np.nan
    #
    # sandblasting_eff5 = sandblasting_eff5[0].dropna()
    # Q_avg15min5 = Q_avg15min5.Q_santri4_bf.dropna()
    #
    # fit = np.polyfit(np.log(Q_avg15min5*1000), np.log(sandblasting_eff5), 1)
    # print('F/Q vs Q for u*>0.2m/s')
    # print(fit)
    # x_1 = sm.add_constant(np.log(Q_avg15min5*1000))
    # res1 = sm.OLS(endog=np.log(sandblasting_eff5), exog=x_1).fit()
    # print(res1.summary())
    # x = np.linspace(Q_avg15min5.min()*1000, Q_avg15min5.max()*1000, 1000000)
    # ax4.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
    # # regression equations
    # ax4.text(1.211, -0.310,
    #          'F/Q=(%.2e)Q$^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
    #          transform=ax1.transAxes,
    #          color='#EE9A00',
    #          size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, -0.380

    ax4.set_xscale('log')
    ax4.set_yscale('log')
    ax4.set_ylim(10 ** (-6), 5 * 10 ** (-3))
    # ax4.set_xlim(10 ** (-7), 10 ** (0))
    ax4.set_xlim(10 ** (-1), 10 ** (3))
    ax4.set_ylabel('F/Q (m⁻¹)', fontsize=17)
    ax4.set_xlabel('Q (gm⁻¹s⁻¹)', fontsize=17)
    ax4.set_axisbelow(True)
    ax4.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax4.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax4.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax4.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax4.minorticks_on()

    # Adding the colorbar
    cbaxes = fig2.add_axes([0.13, 0.92, 0.765, 0.01])
    if color_variable_name=='Wind direction 2m (°)':
        axcb = fig2.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
    elif color_variable_name == 'Saltation flux (gm⁻¹s⁻¹)':
        axcb = fig2.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(0,135)  # For Q between 0 and 135 and for dmean between 115-295
    elif color_variable_name == 'Mean diameter of saltator (µm)':
        axcb = fig2.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(115,295)  # For Q between 0 and 135 and for dmean between 115-295
    axcb.ax.tick_params(labelsize=12)
    axcb.solids.set(alpha=1)
    # axcb.mappable.set_clim(-6,2)
    axcb.set_label(color_variable_name, fontsize=17, labelpad=-44)
    fig2.text(0.07, 0.865, '(a)', fontsize=18)
    fig2.text(0.49, 0.865, '(b)', fontsize=18)
    fig2.text(0.07, 0.465, '(c)', fontsize=18)
    fig2.text(0.49, 0.465, '(d)', fontsize=18)
    fig2.tight_layout()
    fig2.set_size_inches(18, 12)
    fig2.savefig(path_folder + '/' + name, bbox_inches='tight', dpi=600)

    fig3, ax1 = plt.subplots(nrows=1, ncols=1, sharex=False, sharey=False,
                                                  gridspec_kw={'hspace': 0.19})
    # We plot diffusive flux in microg/m²s versus u_star_law
    plt.rc('ytick', labelsize=15)
    plt.rc('xtick', labelsize=15)

    ax1.minorticks_on()
    ax1.set_axisbelow(True)
    if color_variable_name=='Wind direction 2m (°)':
        sc = ax1.scatter(u_star_law.u_star_law, dmean_15min.dmean_Q_santri4, c=color_variable.sdir02, cmap=cmap, norm=norm,
                         marker="*",
                         s=90, alpha=1, edgecolors='none', zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Wind direction 2m (°)', fontsize=17, labelpad=-44)
    elif color_variable_name=='Saltation flux (gm⁻¹s⁻¹)':
        sc = ax1.scatter(u_star_law.u_star_law, dmean_15min.dmean_Q_santri4, c=color_variable.Q_santri4_bf*1000, cmap='hot_r',
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(0, 135)  # For Q between 0 and 135 and for dmean between 115-295
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Saltation flux (gm⁻¹s⁻¹)', fontsize=17, labelpad=-44)
    elif color_variable_name=='Mean diameter of saltator (µm)':
        sc = ax1.scatter(u_star_law.u_star_law, dmean_15min.dmean_Q_santri4,
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)

    ax1.set_xscale('log')
    #ax1.set_yscale('log')
    ax1.set_ylabel('Mean diam saltation flux (μm)', fontsize=17)
    ax1.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    #ax1.set_ylim(2 * 10 ** (0), 2 * 10 ** 4)
    # ax1.set_ylim(8 * 10 ** (-4), 1 * 10 ** 4)
    ax1.set_xlim(0.1, 0.7)
    ax1.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax1.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax1.set_axisbelow(True)
    ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    fig3.tight_layout()
    fig3.set_size_inches(16, 10)
    fig3.savefig(path_folder + '/' + name2, bbox_inches='tight', dpi=600)

    fig3, ax1 = plt.subplots(nrows=1, ncols=1, sharex=False, sharey=False,
                             gridspec_kw={'hspace': 0.19})
    # We plot diffusive flux in microg/m²s versus u_star_law
    plt.rc('ytick', labelsize=15)
    plt.rc('xtick', labelsize=15)

    ax1.minorticks_on()
    ax1.set_axisbelow(True)
    if color_variable_name == 'Wind direction 2m (°)':
        sc = ax1.scatter(u_star_law.u_star_law, dmean_15min.dmean_Q_santri4, c=color_variable.sdir02, cmap=cmap,
                         norm=norm,
                         marker="*",
                         s=90, alpha=1, edgecolors='none', zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Wind direction 2m (°)', fontsize=17, labelpad=-44)
    elif color_variable_name == 'Saltation flux (gm⁻¹s⁻¹)':
        sc = ax1.scatter(u_star_law.u_star_law, dmean_15min.dmean_Q_santri4, c=color_variable.Q_santri4_bf * 1000,
                         cmap='hot_r',
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(0, 135)  # For Q between 0 and 135 and for dmean between 115-295
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Saltation flux (gm⁻¹s⁻¹)', fontsize=17, labelpad=-44)
    elif color_variable_name == 'Mean diameter of saltator (µm)':
        sc = ax1.scatter(u_star_law.u_star_law, dmean_15min.dmean_Q_santri4,
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
    ax1.set_xscale('log')
    #ax1.set_yscale('log')
    ax1.set_ylabel('Mean diam saltation flux (μm)', fontsize=17)
    ax1.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    #ax1.set_ylim(2 * 10 ** (0), 2 * 10 ** 4)
    # ax1.set_ylim(8 * 10 ** (-4), 1 * 10 ** 4)
    ax1.set_xlim(0.1, 0.7)
    ax1.set_ylim(115,295)
    ax1.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax1.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax1.set_axisbelow(True)
    ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    fig3.tight_layout()
    fig3.set_size_inches(16, 10)
    fig3.savefig(path_folder + '/' + name2, bbox_inches='tight', dpi=600)

    fig3, ax1 = plt.subplots(nrows=1, ncols=1, sharex=False, sharey=False,
                             gridspec_kw={'hspace': 0.19})
    # We plot diffusive flux in microg/m²s versus u_star_law
    plt.rc('ytick', labelsize=15)
    plt.rc('xtick', labelsize=15)

    ax1.minorticks_on()
    ax1.set_axisbelow(True)
    if color_variable_name == 'Wind direction 2m (°)':
        sc = ax1.scatter(Q_avg15min.Q_santri4_bf*1000, F_diffusive_mass.Cn_mass, c=color_variable.sdir02, cmap=cmap,
                         norm=norm,
                         marker="*",
                         s=90, alpha=1, edgecolors='none', zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Wind direction 2m (°)', fontsize=17, labelpad=-44)
    elif color_variable_name == 'Saltation flux (gm⁻¹s⁻¹)':
        sc = ax1.scatter(Q_avg15min.Q_santri4_bf*1000, F_diffusive_mass.Cn_mass,c=u_star_law.u_star_law,cmap='hot_r',
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(0,0.7)  # For Q between 0 and 135 and for dmean between 115-295
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('u$_{*}$ (ms⁻¹)', fontsize=17, labelpad=-44)
    elif color_variable_name == 'Mean diameter of saltator (µm)':
        sc = ax1.scatter(Q_avg15min.Q_santri4_bf*1000, F_diffusive_mass.Cn_mass, c=color_variable.dmean_Q_santri4,
                         cmap='hot_r',
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(115, 295)  # For Q between 0 and 135 and for dmean between 115-295
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Mean diam of saltator (μm)', fontsize=17, labelpad=-44)

    ax1.set_xscale('log')
    ax1.set_yscale('log')
    #ax1.set_yscale('log')
    ax1.set_ylabel('Diffusive flux (μgm⁻²s⁻¹)', fontsize=17)
    ax1.set_xlabel('Saltation flux (gm⁻¹s⁻¹)', fontsize=17)
    ax1.set_ylim(2 * 10 ** (0), 2 * 10 ** 4)
    ax1.set_xlim(1 * 10 ** (-2), 1 * 10 ** 3)
    #ax1.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    #ax1.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax1.set_axisbelow(True)
    ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    fig3.tight_layout()
    fig3.set_size_inches(16, 10)
    fig3.savefig(path_folder + '/' + name3, bbox_inches='tight', dpi=600)

    fig3, ax1 = plt.subplots(nrows=1, ncols=1, sharex=False, sharey=False,
                             gridspec_kw={'hspace': 0.19})
    # We plot diffusive flux in microg/m²s versus u_star_law
    plt.rc('ytick', labelsize=15)
    plt.rc('xtick', labelsize=15)

    ax1.minorticks_on()
    ax1.set_axisbelow(True)
    if color_variable_name == 'Wind direction 2m (°)':
        sc = ax1.scatter(dmean_15min.dmean_Q_santri4,sandblasting_eff, c=color_variable.sdir02, cmap=cmap,
                         norm=norm,
                         marker="*",
                         s=90, alpha=1, edgecolors='none', zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Wind direction 2m (°)', fontsize=17, labelpad=-44)
    elif color_variable_name == 'Saltation flux (gm⁻¹s⁻¹)':
        sc = ax1.scatter(dmean_15min.dmean_Q_santri4,sandblasting_eff,c=color_variable.Q_santri4_bf*1000,cmap='hot_r',
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(0,135)  # For Q between 0 and 135 and for dmean between 115-295
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Saltation flux (gm⁻¹s⁻¹)', fontsize=17, labelpad=-44)
    elif color_variable_name == 'Mean diameter of saltator (µm)':
        sc = ax1.scatter(dmean_15min.dmean_Q_santri4,sandblasting_eff, c=u_star_law.u_star_law,
                         cmap='hot_r',
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(0,0.7)  # For Q between 0 and 135 and for dmean between 115-295
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('u$_{*}$ (ms⁻¹)', fontsize=17, labelpad=-44)

    ax1.set_yscale('log')
    #ax1.set_yscale('log')
    ax1.set_ylim(10 ** (-6), 5 * 10 ** (-3))
    ax1.set_ylabel('F/Q (m⁻¹)', fontsize=17)
    ax1.set_xlabel('Mean diameter of saltator (µm)', fontsize=17)
    ax1.set_xlim(115,295)
    #ax1.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    #ax1.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax1.set_axisbelow(True)
    ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    fig3.tight_layout()
    fig3.set_size_inches(16, 10)
    fig3.savefig(path_folder + '/' + name4, bbox_inches='tight', dpi=600)

    fig3, ax1 = plt.subplots(nrows=1, ncols=1, sharex=False, sharey=False,
                             gridspec_kw={'hspace': 0.19})
    # We plot diffusive flux in microg/m²s versus u_star_law
    plt.rc('ytick', labelsize=15)
    plt.rc('xtick', labelsize=15)

    ax1.minorticks_on()
    ax1.set_axisbelow(True)
    if color_variable_name == 'Wind direction 2m (°)':
        sc = ax1.scatter(dmean_15min.dmean_Q_santri4,Q_avg15min.Q_santri4_bf*1000, c=color_variable.sdir02, cmap=cmap,
                         norm=norm,
                         marker="*",
                         s=90, alpha=1, edgecolors='none', zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Wind direction 2m (°)', fontsize=17, labelpad=-44)
    elif color_variable_name == 'Saltation flux (gm⁻¹s⁻¹)':
        sc = ax1.scatter(dmean_15min.dmean_Q_santri4,Q_avg15min.Q_santri4_bf*1000,
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
    elif color_variable_name == 'Mean diameter of saltator (µm)':
        sc = ax1.scatter(dmean_15min.dmean_Q_santri4,Q_avg15min.Q_santri4_bf*1000, c=u_star_law.u_star_law,
                         cmap='hot_r',
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(0,0.7)  # For Q between 0 and 135 and for dmean between 115-295
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('u$_{*}$ (ms⁻¹)', fontsize=17, labelpad=-44)

    ax1.set_yscale('log')
    #ax1.set_yscale('log')
    ax1.set_ylim(10 ** (-2), 1 * 10 ** (3))
    ax1.set_ylabel('Saltation flux (gm⁻¹s⁻¹)', fontsize=17)
    ax1.set_xlabel('Mean diameter of saltator (µm)', fontsize=17)
    ax1.set_xlim(115,295)
    #ax1.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    #ax1.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax1.set_axisbelow(True)
    ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    fig3.tight_layout()
    fig3.set_size_inches(18, 12)
    fig3.savefig(path_folder + '/' + name5, bbox_inches='tight', dpi=600)

    fig3, ax1 = plt.subplots(nrows=1, ncols=1, sharex=False, sharey=False,
                             gridspec_kw={'hspace': 0.19})
    # We plot diffusive flux in microg/m²s versus u_star_law
    plt.rc('ytick', labelsize=15)
    plt.rc('xtick', labelsize=15)

    ax1.minorticks_on()
    ax1.set_axisbelow(True)
    if color_variable_name == 'Wind direction 2m (°)':
        sc = ax1.scatter(dmean_15min.dmean_Q_santri4,F_diffusive_mass.Cn_mass, c=color_variable.sdir02, cmap=cmap,
                         norm=norm,
                         marker="*",
                         s=90, alpha=1, edgecolors='none', zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Wind direction 2m (°)', fontsize=17, labelpad=-44)
    elif color_variable_name == 'Saltation flux (gm⁻¹s⁻¹)':
        sc = ax1.scatter(dmean_15min.dmean_Q_santri4,F_diffusive_mass.Cn_mass,c=color_variable.Q_santri4_bf*1000,
                         cmap='hot_r',
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(0,135)  # For Q between 0 and 135 and for dmean between 115-295
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Saltation flux (gm⁻¹s⁻¹)', fontsize=17, labelpad=-44)
    elif color_variable_name == 'Mean diameter of saltator (µm)':
        sc = ax1.scatter(dmean_15min.dmean_Q_santri4,F_diffusive_mass.Cn_mass, c=u_star_law.u_star_law,
                         cmap='hot_r',
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(0,0.7)  # For Q between 0 and 135 and for dmean between 115-295
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('u$_{*}$ (ms⁻¹)', fontsize=17, labelpad=-44)

    ax1.set_yscale('log')
    #ax1.set_yscale('log')
    ax1.set_ylabel('Diffusive flux (μgm⁻²s⁻¹)', fontsize=17)
    ax1.set_ylim(2 * 10 ** (0), 2 * 10 ** 4)
    ax1.set_xlabel('Mean diameter of saltator (µm)', fontsize=17)
    ax1.set_xlim(115,295)
    #ax1.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    #ax1.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax1.set_axisbelow(True)
    ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    fig3.tight_layout()
    fig3.set_size_inches(16, 10)
    fig3.savefig(path_folder + '/' + name6, bbox_inches='tight', dpi=600)

def figfluxes_vs_u_star_morocco(u_star_la, color_variable_name,color_variable, F_diffusive_n, F_diffusive_mas, Q_avg15mi, dmean_15mi,
               lower_limit_PSD_bin, common_vals, name, name2,name3,name4,name5,name6, path_folder):
    # This figure has to be done with the integrated resolution of the bins (4 by 4)
    # select_wind_dir==True means we want to make the plot considering only one wind direction
    # dir_w=='mhamid'means we consider only wind direction coming from M'hamid'
    # common_vals==True means we consider exactly the same values of F and Q
    F_diffusive_mass = copy.deepcopy(F_diffusive_mas)
    F_diffusive_nb = copy.deepcopy(F_diffusive_n)
    # We remove the diffusive_flux values in which total net diffusive flux in mass and number is negative
    F_diffusive_mass.iloc[(np.where(F_diffusive_nb.Cn < 0))[0]] = np.nan
    F_diffusive_nb.iloc[(np.where(F_diffusive_mass.Cn_mass < 0))[0]] = np.nan
    F_diffusive_mass.iloc[(np.where(F_diffusive_mass.Cn_mass < 0))[0]] = np.nan
    F_diffusive_nb.iloc[(np.where(F_diffusive_nb.Cn < 0))[0]] = np.nan
    color_variable = copy.deepcopy(color_variable)
    Q_avg15min = copy.deepcopy(Q_avg15mi)
    u_star_law = copy.deepcopy(u_star_la)
    dmean_15min = copy.deepcopy(dmean_15mi)
    # We also select only the timesteps in which all the bins above the anthropogenic mode are positive
    F_diffusive_nb.loc[
        F_diffusive_mass[(F_diffusive_mass.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass.loc[
        F_diffusive_nb[(F_diffusive_nb.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
    # we filter the rest of the negative values
    F_diffusive_nb.loc[
        F_diffusive_nb[(F_diffusive_nb.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass.loc[
        F_diffusive_mass[(F_diffusive_mass.iloc[:, lower_limit_PSD_bin:] <= 0).any(axis=1)].index] = np.nan

    # We recalculate the total nb and mass of particles from 0.65microns to 19.11 microns
    F_diffusive_nb.Cn = F_diffusive_nb.iloc[:, 4:-1].sum(axis=1, min_count=1)
    F_diffusive_mass.Cn_mass = F_diffusive_mass.iloc[:, 4:-1].sum(axis=1, min_count=1)
    if common_vals == True:
        # We remove the diffusive_flux values in which saltation flux is nan
        dmean_15min.iloc[Q_avg15min.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
        F_diffusive_mass.iloc[Q_avg15min.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
        Q_avg15min.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
        dmean_15min.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
        color_variable.iloc[F_diffusive_mass.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
    sandblasting_eff = pd.DataFrame((F_diffusive_mass.Cn_mass / 10 ** (9)) / (Q_avg15min.Q_santri4_bf))

    F_diffusive_mass_haboob6 = F_diffusive_mass.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
    Q_avg15min_haboob6 = Q_avg15min.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
    sandblasting_eff_haboob6 = sandblasting_eff.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
    color_variable_haboob6 = color_variable.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
    F_diffusive_mass_haboob4 = F_diffusive_mass.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
    Q_avg15min_haboob4 = Q_avg15min.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
    sandblasting_eff_haboob4 = sandblasting_eff.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
    color_variable_haboob4 = color_variable.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
    u_star_law_haboob6 = u_star_law.loc['2019-09-06 15:45:00+00:00':'2019-09-06 18:15:00+00:00']
    u_star_law_haboob4 = u_star_law.loc['2019-09-04 19:15:00+00:00':'2019-09-04 22:15:00+00:00']
    # if select_wind_dir == True:
    #     if dir_w == 'mhamid':
    #         F_diffusive_mass.loc[(sdir_avg15min.sdir02 < 45) | (sdir_avg15min.sdir02 > 90)] = np.nan
    #         u_star_law.loc[(sdir_avg15min.sdir02 < 45) | (sdir_avg15min.sdir02 > 90)] = np.nan
    #         Q_avg15min.loc[(sdir_avg15min.sdir02 < 45) | (sdir_avg15min.sdir02 > 90)] = np.nan
    #         sandblasting_eff.loc[(sdir_avg15min.sdir02 < 45) | (sdir_avg15min.sdir02 > 90)] = np.nan
    #         sdir_avg15min.loc[(sdir_avg15min.sdir02 < 45) | (sdir_avg15min.sdir02 > 90)] = np.nan
    #     else:
    #         F_diffusive_mass.loc[(sdir_avg15min.sdir02 < 225) | (sdir_avg15min.sdir02 > 270)] = np.nan
    #         u_star_law.loc[(sdir_avg15min.sdir02 < 225) | (sdir_avg15min.sdir02 > 270)] = np.nan
    #         Q_avg15min.loc[(sdir_avg15min.sdir02 < 225) | (sdir_avg15min.sdir02 > 270)] = np.nan
    #         sandblasting_eff.loc[(sdir_avg15min.sdir02 < 225) | (sdir_avg15min.sdir02 > 270)] = np.nan
    #         sdir_avg15min.loc[(sdir_avg15min.sdir02 < 225) | (sdir_avg15min.sdir02 > 270)] = np.nan
    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, sharex=False, sharey=False,
                                                  gridspec_kw={'hspace': 0.19})
    # We plot diffusive flux in microg/m²s versus u_star_law
    plt.rc('ytick', labelsize=15)
    plt.rc('xtick', labelsize=15)
    a = np.linspace(0, 360, 9)
    colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']
    b = []
    for i in colors_new_cmap:
        b.append(mpl.colors.to_hex(i))
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        'Custom cmap', b, len(a) - 1)
    norm = mpl.colors.BoundaryNorm(a, len(a) - 1)
    ax1.minorticks_on()
    ax1.set_axisbelow(True)
    if color_variable_name=='Wind direction 2m (°)':
        sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=color_variable.sdir02, cmap=cmap, norm=norm,
                         marker="*",
                         s=50, alpha=1, edgecolors='none', zorder=1)
        sc = ax1.scatter(u_star_law_haboob4.u_star_law, F_diffusive_mass_haboob4.Cn_mass,
                         c=color_variable_haboob4.sdir02, cmap=cmap, norm=norm, marker='s', s=40,
                         edgecolors='dimgrey', label='Haboob 04/09',zorder=2)
        sc = ax1.scatter(u_star_law_haboob6.u_star_law, F_diffusive_mass_haboob6.Cn_mass,
                         c=color_variable_haboob6.sdir02, cmap=cmap, norm=norm, marker="^", s=49,
                         edgecolors='dimgrey', label='Haboob 06/09',zorder=2)

    elif color_variable_name=='Saltation flux (gm⁻¹s⁻¹)':
        sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=color_variable.Q_santri4_bf*1000, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=1,vmin=0, vmax=135)
        sc = ax1.scatter(u_star_law_haboob4.u_star_law, F_diffusive_mass_haboob4.Cn_mass,
                         c=color_variable_haboob4.Q_santri4_bf*1000, cmap='hot_r', marker='s', s=40,
                         edgecolors='dimgrey', label='Haboob 04/09',zorder=2,vmin=0, vmax=135)
        sc = ax1.scatter(u_star_law_haboob6.u_star_law, F_diffusive_mass_haboob6.Cn_mass,
                         c=color_variable_haboob6.Q_santri4_bf*1000, cmap='hot_r', marker="^", s=99,
                         edgecolors='dimgrey', label='Haboob 06/09',zorder=2,vmin=0, vmax=135)
    elif color_variable_name=='Mean diameter of saltator (µm)':
        sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=color_variable.dmean_Q_santri4, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=1,vmin=115, vmax=295)
        sc = ax1.scatter(u_star_law_haboob4.u_star_law, F_diffusive_mass_haboob4.Cn_mass,
                         c=color_variable_haboob4.dmean_Q_santri4, cmap='hot_r', marker='s', s=40,
                         edgecolors='dimgrey', label='Haboob 04/09',zorder=2,vmin=115, vmax=295)
        sc = ax1.scatter(u_star_law_haboob6.u_star_law, F_diffusive_mass_haboob6.Cn_mass,
                         c=color_variable_haboob6.dmean_Q_santri4, cmap='hot_r', marker="^", s=99,
                         edgecolors='dimgrey', label='Haboob 06/09',zorder=2,vmin=115, vmax=295)

    legend_elements = [Line2D([0], [0], linestyle='None', marker='s', color='dimgrey', label='Haboob 04/09',
                              markerfacecolor='white', markersize=8),
                       Line2D([0], [0], linestyle='None', marker='^', color='dimgrey', label='Haboob 06/09',
                              markerfacecolor='white', markersize=8)]
    ax1.legend(handles=legend_elements, loc=4, fontsize=15)
    # sc = ax1.scatter(u_star_law.u_star_law, F_diffusive_mass.Cn_mass, c=zeta_law.zeta_law, cmap=cmap, norm=norm,marker="*",
    #                 s=21,alpha=1, edgecolors='none',zorder=10)
    # We delete nan values because if not we can't apply linear regression
    # We remove the diffusive_flux values in which total net diffusive flux in mass is negative
    F_diffusive_mass2 = copy.deepcopy(F_diffusive_mass)
    u_star_law2 = copy.deepcopy(u_star_law)
    F_diffusive_mass2.iloc[u_star_law2.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    u_star_law2.iloc[F_diffusive_mass2.Cn_mass.isna().to_numpy().nonzero()[0], :] = np.nan
    F_diffusive_mass2 = F_diffusive_mass2.Cn_mass.dropna()

    Q_avg15min2 = copy.deepcopy(Q_avg15min)
    Q_avg15min2.iloc[u_star_law2.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    Q_avg15min2 = Q_avg15min2.Q_santri4_bf.dropna()
    u_star_law2 = u_star_law2.u_star_law.dropna()

    # We focus for u*>0.16
    #u_star_law2[u_star_law2 < 0.16] = np.nan
    u_star_law2[Q_avg15min2 * 1000 < 20] = np.nan

    F_diffusive_mass2[u_star_law2.isna().to_numpy().nonzero()[0]] = np.nan
    F_diffusive_mass2 = F_diffusive_mass2.dropna()
    u_star_law2 = u_star_law2.dropna()
    fit = np.polyfit(np.log(u_star_law2), np.log(F_diffusive_mass2), 1)
    x = np.linspace(u_star_law2.min(), u_star_law2.max(), 1000000)
    ax1.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
    print('F vs u* for u*>0.16m/s')
    print(fit)
    x_1 = sm.add_constant(np.log(u_star_law2))
    res1 = sm.OLS(endog=np.log(F_diffusive_mass2), exog=x_1).fit()
    slope = res1.params[0]
    print(res1.summary())
    ax1.text(0.011, 0.935,
             'F=(%.2e)u$_*^{%.2f}$ for Q>20g/(ms), R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=ax1.transAxes,
             color='black',
             size=17, bbox=dict(facecolor='white', edgecolor='none'),
             weight='bold')  # 0.011, 0.88 'F$_{{d}}$=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.1ms⁻¹'
    #'F=(%.2e)u$_*^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f'
    # We focus for u*>0.2
    # u_star_law2[u_star_law2 < 0.2] = np.nan
    # F_diffusive_mass2[u_star_law2.isna().to_numpy().nonzero()[0]] = np.nan
    # F_diffusive_mass2 = F_diffusive_mass2.dropna()
    # u_star_law2 = u_star_law2.dropna()
    # fit = np.polyfit(np.log(u_star_law2), np.log(F_diffusive_mass2), 1)
    # x = np.linspace(u_star_law2.min(), u_star_law2.max(), 1000000)
    # ax1.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
    # print('F vs u* for u*>0.2m/s')
    # print(fit)
    # x_1 = sm.add_constant(np.log(u_star_law2))
    # res1 = sm.OLS(endog=np.log(F_diffusive_mass2), exog=x_1).fit()
    # print(res1.summary())
    # ax1.text(0.011, 0.88,
    #          'F=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
    #          transform=ax1.transAxes,
    #          color='#EE9A00',
    #          size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 0.011, 0.81,
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.set_ylabel('Diffusive flux (μgm⁻²s⁻¹)', fontsize=17)
    ax1.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    ax1.set_ylim(2 * 10 ** (0), 2 * 10 ** 4)
    # ax1.set_ylim(8 * 10 ** (-4), 1 * 10 ** 4)
    ax1.set_xlim(0.1, 0.7)
    ax1.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax1.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax1.set_axisbelow(True)
    ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    # We plot saltation flux in g/ms versus u_star_law. Data are in kg but for representation we use g so we multiply by 1000
    ax2.minorticks_on()
    if color_variable_name=='Wind direction 2m (°)':
        sc = ax2.scatter(u_star_law.u_star_law, Q_avg15min.Q_santri4_bf * 1000, c=color_variable.sdir02, cmap=cmap, norm=norm,
                         marker="*",
                         s=50, alpha=1, edgecolors='none', zorder=1)
        sc = ax2.scatter(u_star_law_haboob4.u_star_law, Q_avg15min_haboob4.Q_santri4_bf * 1000,
                         c=color_variable_haboob4.sdir02,
                         cmap=cmap, norm=norm, marker='s', s=40,
                         edgecolors='dimgrey', label='Haboob 04/09',zorder=2)
        sc = ax2.scatter(u_star_law_haboob6.u_star_law, Q_avg15min_haboob6.Q_santri4_bf * 1000,
                         c=color_variable_haboob6.sdir02,
                         cmap=cmap, norm=norm, marker="^", s=49,
                         edgecolors='dimgrey', label='Haboob 06/09',zorder=2)
    elif color_variable_name=='Saltation flux (gm⁻¹s⁻¹)':
        sc = ax2.scatter(u_star_law.u_star_law, Q_avg15min.Q_santri4_bf * 1000, c=color_variable.Q_santri4_bf*1000, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=1,vmin=0, vmax=135)
        sc = ax2.scatter(u_star_law_haboob4.u_star_law, Q_avg15min_haboob4.Q_santri4_bf * 1000,
                         c=color_variable_haboob4.Q_santri4_bf*1000, cmap='hot_r', marker='s', s=40,
                         edgecolors='dimgrey', label='Haboob 04/09',zorder=2,vmin=0, vmax=135)
        sc = ax2.scatter(u_star_law_haboob6.u_star_law, Q_avg15min_haboob6.Q_santri4_bf * 1000,
                         c=color_variable_haboob6.Q_santri4_bf*1000, cmap='hot_r', marker="^", s=99,
                         edgecolors='dimgrey', label='Haboob 06/09',zorder=2,vmin=0, vmax=135)
    elif color_variable_name=='Mean diameter of saltator (µm)':
        sc = ax2.scatter(u_star_law.u_star_law, Q_avg15min.Q_santri4_bf * 1000, c=color_variable.dmean_Q_santri4, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5,zorder=1,vmin=115, vmax=295)
        sc = ax2.scatter(u_star_law_haboob4.u_star_law, Q_avg15min_haboob4.Q_santri4_bf * 1000,
                         c=color_variable_haboob4.dmean_Q_santri4, cmap='hot_r', marker='s', s=40,
                         edgecolors='dimgrey', label='Haboob 04/09',zorder=2,vmin=115, vmax=295)
        sc = ax2.scatter(u_star_law_haboob6.u_star_law, Q_avg15min_haboob6.Q_santri4_bf * 1000,
                         c=color_variable_haboob6.dmean_Q_santri4, cmap='hot_r', marker="^", s=99,
                         edgecolors='dimgrey', label='Haboob 06/09',zorder=2,vmin=115, vmax=295)

    legend_elements = [Line2D([0], [0], linestyle='None', marker='s', color='dimgrey', label='Haboob 04/09',
                              markerfacecolor='white', markersize=8),
                       Line2D([0], [0], linestyle='None', marker='^', color='dimgrey', label='Haboob 06/09',
                              markerfacecolor='white', markersize=8)]
    ax2.legend(handles=legend_elements, loc=4, fontsize=15)
    Q_avg15min2 = copy.deepcopy(Q_avg15min)
    u_star_law4 = copy.deepcopy(u_star_law)
    Q_avg15min2.iloc[u_star_law4.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    u_star_law4.iloc[Q_avg15min2.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
    Q_avg15min2 = Q_avg15min2.Q_santri4_bf.dropna()
    u_star_law4 = u_star_law4.u_star_law.dropna()
    # We focus for u*>0.16
    #u_star_law4[u_star_law4 < 0.16] = np.nan
    # We focus for Q>20g/(ms)
    u_star_law4[Q_avg15min2 * 1000 < 20] = np.nan

    Q_avg15min2[u_star_law4.isna().to_numpy().nonzero()[0]] = np.nan
    Q_avg15min2 = Q_avg15min2.dropna()
    u_star_law4 = u_star_law4.dropna()
    fit = np.polyfit(np.log(u_star_law4), np.log(Q_avg15min2 * 1000), 1)
    x = np.linspace(u_star_law4.min(), u_star_law4.max(), 1000000)
    ax2.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
    #print('Q vs u* for u*>0.16')
    print(fit)
    x_1 = sm.add_constant(np.log(u_star_law4))
    res1 = sm.OLS(endog=np.log(Q_avg15min2 * 1000), exog=x_1).fit()
    print(res1.summary())
    ax2.text(1.211, 0.935,
             'Q=(%.2e)u$_*^{%.2f}$ for Q>20g/(ms), R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=ax1.transAxes,
             color='black',
             size=17, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, 0.88
    #'Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f'
    # # We focus for u*>0.2
    # u_star_law4[u_star_law4 < 0.2] = np.nan
    # Q_avg15min2[u_star_law4.isna().to_numpy().nonzero()[0]] = np.nan
    # Q_avg15min2 = Q_avg15min2.dropna()
    # u_star_law4 = u_star_law4.dropna()
    # fit = np.polyfit(np.log(u_star_law4), np.log(Q_avg15min2*1000), 1)
    # x = np.linspace(u_star_law4.min(), u_star_law4.max(), 1000000)
    # ax2.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
    # print('Q vs u* for u*>0.2')
    # print(fit)
    # x_1 = sm.add_constant(np.log(u_star_law4))
    # res1 = sm.OLS(endog=np.log(Q_avg15min2*1000), exog=x_1).fit()
    # print(res1.summary())
    # ax2.text(1.211, 0.88,
    #          'Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
    #          transform=ax1.transAxes,
    #          color='#EE9A00',
    #          size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, 0.81
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_ylabel('Saltation flux (gm⁻¹s⁻¹)', fontsize=17)
    ax2.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    ax2.set_ylim(1 * 10 ** (-2), 10 ** 3)
    # ax2.set_ylim(1 * 10 ** (-5), 10 ** 0)
    ax2.set_xlim(0.1, 0.7)
    ax2.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax2.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax2.set_axisbelow(True)
    ax2.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax2.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax2.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax2.xaxis.grid(which='minor', color='gray', linestyle='dashed')

    if color_variable_name=='Wind direction 2m (°)':
        sc = ax3.scatter(u_star_law.u_star_law, sandblasting_eff, c=color_variable.sdir02, cmap=cmap, norm=norm,
                         marker="*",
                         s=50, alpha=1, edgecolors='none', zorder=1)
        sc = ax3.scatter(u_star_law_haboob4.u_star_law, sandblasting_eff_haboob4,
                         c=color_variable_haboob4.sdir02,
                         cmap=cmap, norm=norm, marker='s', s=40,
                         edgecolors='dimgrey', label='Haboob 04/09',zorder=2)
        sc = ax3.scatter(u_star_law_haboob6.u_star_law, sandblasting_eff_haboob6,
                         c=color_variable_haboob6.sdir02,
                         cmap=cmap, norm=norm, marker="^", s=49,
                         edgecolors='dimgrey', label='Haboob 06/09',zorder=2)
    elif color_variable_name=='Saltation flux (gm⁻¹s⁻¹)':
        sc = ax3.scatter(u_star_law.u_star_law, sandblasting_eff, c=color_variable.Q_santri4_bf*1000, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=1,vmin=0, vmax=135)
        sc = ax3.scatter(u_star_law_haboob4.u_star_law, sandblasting_eff_haboob4,
                         c=color_variable_haboob4.Q_santri4_bf*1000,
                         cmap='hot_r', marker='s', s=40,
                         edgecolors='dimgrey', label='Haboob 04/09',zorder=2,vmin=0, vmax=135)
        sc = ax3.scatter(u_star_law_haboob6.u_star_law, sandblasting_eff_haboob6,
                         c=color_variable_haboob6.Q_santri4_bf*1000,
                         cmap='hot_r', marker="^", s=99,
                         edgecolors='dimgrey', label='Haboob 06/09',zorder=2,vmin=0, vmax=135)
    elif color_variable_name=='Mean diameter of saltator (µm)':
        sc = ax3.scatter(u_star_law.u_star_law, sandblasting_eff, c=color_variable.dmean_Q_santri4, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=1,vmin=115, vmax=295)
        sc = ax3.scatter(u_star_law_haboob4.u_star_law, sandblasting_eff_haboob4,
                         c=color_variable_haboob4.dmean_Q_santri4,
                         cmap='hot_r', marker='s', s=40,
                         edgecolors='dimgrey', label='Haboob 04/09',zorder=2,vmin=115, vmax=295)
        sc = ax3.scatter(u_star_law_haboob6.u_star_law, sandblasting_eff_haboob6,
                         c=color_variable_haboob6.dmean_Q_santri4,
                         cmap='hot_r', marker="^", s=99,
                         edgecolors='dimgrey', label='Haboob 06/09',zorder=2,vmin=115, vmax=295)
    legend_elements = [Line2D([0], [0], linestyle='None', marker='s', color='dimgrey', label='Haboob 04/09',
                              markerfacecolor='white', markersize=8),
                       Line2D([0], [0], linestyle='None', marker='^', color='dimgrey', label='Haboob 06/09',
                              markerfacecolor='white', markersize=8)]
    ax3.legend(handles=legend_elements, loc=4, fontsize=15)
    sandblasting_eff2 = copy.deepcopy(sandblasting_eff)
    u_star_law5 = copy.deepcopy(u_star_law)
    sandblasting_eff2.iloc[u_star_law5.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    u_star_law5.iloc[sandblasting_eff2[0].isna().to_numpy().nonzero()[0], :] = np.nan
    sandblasting_eff2 = sandblasting_eff2[0].dropna()

    Q_avg15min2 = copy.deepcopy(Q_avg15min)
    Q_avg15min2.iloc[u_star_law5.u_star_law.isna().to_numpy().nonzero()[0], :] = np.nan
    Q_avg15min2 = Q_avg15min2.Q_santri4_bf.dropna()
    u_star_law5 = u_star_law5.u_star_law.dropna()

    # We focus for u*>0.16
    # We focus for u*>0.3
    # u_star_law2[u_star_law2 < 0.16] = np.nan
    u_star_law5[Q_avg15min2 * 1000 < 20] = np.nan

    sandblasting_eff2[u_star_law5.isna().to_numpy().nonzero()[0]] = np.nan
    sandblasting_eff2 = sandblasting_eff2.dropna()
    u_star_law5 = u_star_law5.dropna()
    fit = np.polyfit(np.log(u_star_law5), np.log(sandblasting_eff2), 1)
    x = np.linspace(u_star_law5.min(), u_star_law5.max(), 1000000)
    ax3.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
    #print('F/Q vs u* for u*>0.16m/s')
    print(fit)
    x_1 = sm.add_constant(np.log(u_star_law5))
    res1 = sm.OLS(endog=np.log(sandblasting_eff2), exog=x_1).fit()
    print(res1.summary())
    ax3.text(0.011, -0.25,
             'F/Q=(%.2e)u$_*^{%.2f}$ for Q>20g/(ms), R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=ax1.transAxes,
             color='black',
             size=17, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 0.011, -0.307
    #'F/Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f'
    # # We focus for u*>0.2
    # u_star_law5[u_star_law5 < 0.2] = np.nan
    # sandblasting_eff2[u_star_law5.isna().to_numpy().nonzero()[0]] = np.nan
    # sandblasting_eff2 = sandblasting_eff2.dropna()
    # u_star_law5 = u_star_law5.dropna()
    # fit = np.polyfit(np.log(u_star_law5), np.log(sandblasting_eff2), 1)
    # x = np.linspace(u_star_law5.min(), u_star_law5.max(), 1000000)
    # ax3.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
    # print('F/Q vs u* for u*>0.2m/s')
    # print(fit)
    # x_1 = sm.add_constant(np.log(u_star_law5))
    # res1 = sm.OLS(endog=np.log(sandblasting_eff2), exog=x_1).fit()
    # print(res1.summary())
    # ax3.text(0.011, -0.307,
    #          'F/Q=(%.2e)u$_*^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
    #          transform=ax1.transAxes,
    #          color='#EE9A00',
    #          size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 0.011, -0.377
    ax3.set_xscale('log')
    ax3.set_yscale('log')
    ax3.set_ylim(10 ** (-6), 5 * 10 ** (-3))
    ax3.set_xlim(0.1, 0.7)
    ax3.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax3.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax3.set_ylabel('F/Q (m⁻¹)', fontsize=17)
    ax3.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    ax3.set_axisbelow(True)
    ax3.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax3.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax3.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax3.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax3.minorticks_on()
    if color_variable_name=='Wind direction 2m (°)':
        sc = ax4.scatter(Q_avg15min.Q_santri4_bf * 1000, sandblasting_eff, c=color_variable.sdir02, cmap=cmap, norm=norm,
                         marker="*",
                         s=50, alpha=1, edgecolors='none', zorder=1)
        sc = ax4.scatter(Q_avg15min_haboob4.Q_santri4_bf * 1000, sandblasting_eff_haboob4,
                         c=color_variable_haboob4.sdir02,
                         cmap=cmap, norm=norm, marker='s', s=40,
                         edgecolors='dimgrey', label='Haboob 04/09',zorder=2)
        sc = ax4.scatter(Q_avg15min_haboob6.Q_santri4_bf * 1000, sandblasting_eff_haboob6,
                         c=color_variable_haboob6.sdir02,
                         cmap=cmap, norm=norm, marker="^", s=49,
                         edgecolors='dimgrey', label='Haboob 06/09',zorder=2)
    elif color_variable_name=='Saltation flux (gm⁻¹s⁻¹)':
        sc = ax4.scatter(Q_avg15min.Q_santri4_bf * 1000, sandblasting_eff, c=color_variable.Q_santri4_bf*1000, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=1,vmin=0, vmax=135)
        sc = ax4.scatter(Q_avg15min_haboob4.Q_santri4_bf * 1000, sandblasting_eff_haboob4,
                         c=color_variable_haboob4.Q_santri4_bf*1000,
                         cmap='hot_r', marker='s', s=40,
                         edgecolors='dimgrey', label='Haboob 04/09',zorder=2,vmin=0, vmax=135)
        sc = ax4.scatter(Q_avg15min_haboob6.Q_santri4_bf * 1000, sandblasting_eff_haboob6,
                         c=color_variable_haboob6.Q_santri4_bf*1000,
                         cmap='hot_r', marker="^", s=99,
                         edgecolors='dimgrey', label='Haboob 06/09',zorder=2,vmin=0, vmax=135)
    elif color_variable_name=='Mean diameter of saltator (µm)':
        sc = ax4.scatter(Q_avg15min.Q_santri4_bf * 1000, sandblasting_eff, c=color_variable.dmean_Q_santri4, cmap='hot_r',
                         s=50, alpha=1, edgecolors='black', linewidths=0.5, zorder=1,vmin=115, vmax=295)
        sc = ax4.scatter(Q_avg15min_haboob4.Q_santri4_bf * 1000, sandblasting_eff_haboob4,
                         c=color_variable_haboob4.dmean_Q_santri4,
                         cmap='hot_r', marker='s', s=40,
                         edgecolors='dimgrey', label='Haboob 04/09',zorder=2,vmin=115, vmax=295)
        sc = ax4.scatter(Q_avg15min_haboob6.Q_santri4_bf * 1000, sandblasting_eff_haboob6,
                         c=color_variable_haboob6.dmean_Q_santri4,
                         cmap='hot_r', marker="^", s=99,
                         edgecolors='dimgrey', label='Haboob 06/09',zorder=2,vmin=115, vmax=295)
    legend_elements = [Line2D([0], [0], linestyle='None', marker='s', color='dimgrey', label='Haboob 04/09',
                              markerfacecolor='white', markersize=8),
                       Line2D([0], [0], linestyle='None', marker='^', color='dimgrey', label='Haboob 06/09',
                              markerfacecolor='white', markersize=8)]
    ax4.legend(handles=legend_elements, loc=4, fontsize=15)

    sandblasting_eff4 = copy.deepcopy(sandblasting_eff)
    Q_avg15min4 = copy.deepcopy(Q_avg15min)
    sandblasting_eff4.iloc[Q_avg15min4.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
    Q_avg15min4.iloc[sandblasting_eff4[0].isna().to_numpy().nonzero()[0], :] = np.nan

    # We focus for u*>0.16
    sandblasting_eff4[Q_avg15min4.Q_santri4_bf * 1000 < 20] = np.nan
    Q_avg15min4[Q_avg15min4.Q_santri4_bf * 1000 < 20] = np.nan

    #sandblasting_eff4[u_star_law.u_star_law < 0.16] = np.nan
    #Q_avg15min4[u_star_law.u_star_law < 0.16] = np.nan
    sandblasting_eff4 = sandblasting_eff4[0].dropna()
    Q_avg15min4 = Q_avg15min4.Q_santri4_bf.dropna()
    fit = np.polyfit(np.log(Q_avg15min4 * 1000), np.log(sandblasting_eff4), 1)
    #print('F/Q vs Q for u*>0.16m/s')
    print(fit)
    x_1 = sm.add_constant(np.log(Q_avg15min4 * 1000))
    res1 = sm.OLS(endog=np.log(sandblasting_eff4), exog=x_1).fit()
    print(res1.summary())
    x = np.linspace(Q_avg15min4.min() * 1000, Q_avg15min4.max() * 1000, 1000000)
    ax4.scatter(x, x ** fit[0] * np.exp(fit[1]), color='black', s=0.6, alpha=0.6, zorder=0)
    # regression equations
    ax4.text(1.211, -0.256,
             'F/Q=(%.2e)Q$^{%.2f}$ for u$_{*}$>0.16m/s, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
             transform=ax1.transAxes,
             color='black',
             size=17, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, -0.310
    #'F/Q=(%.2e)Q$^{%.2f}$ for u$_{*}$>u$_{*th}$, R$^2$=%.2f'
    # # We focus for u*>0.2
    # sandblasting_eff5 = copy.deepcopy(sandblasting_eff)
    # Q_avg15min5 = copy.deepcopy(Q_avg15min)
    # sandblasting_eff5.iloc[Q_avg15min5.Q_santri4_bf.isna().to_numpy().nonzero()[0], :] = np.nan
    # Q_avg15min5.iloc[sandblasting_eff5[0].isna().to_numpy().nonzero()[0], :] = np.nan
    # sandblasting_eff5[u_star_law.u_star_law < 0.2] = np.nan
    # Q_avg15min5[u_star_law.u_star_law < 0.2] = np.nan
    #
    # sandblasting_eff5 = sandblasting_eff5[0].dropna()
    # Q_avg15min5 = Q_avg15min5.Q_santri4_bf.dropna()
    #
    # fit = np.polyfit(np.log(Q_avg15min5*1000), np.log(sandblasting_eff5), 1)
    # print('F/Q vs Q for u*>0.2m/s')
    # print(fit)
    # x_1 = sm.add_constant(np.log(Q_avg15min5*1000))
    # res1 = sm.OLS(endog=np.log(sandblasting_eff5), exog=x_1).fit()
    # print(res1.summary())
    # x = np.linspace(Q_avg15min5.min()*1000, Q_avg15min5.max()*1000, 1000000)
    # ax4.scatter(x, x ** fit[0] * np.exp(fit[1]), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
    # # regression equations
    # ax4.text(1.211, -0.310,
    #          'F/Q=(%.2e)Q$^{%.2f}$ for u$_{*}$>0.2ms⁻¹, R$^2$=%.2f' % (np.exp(fit[1]), fit[0], res1.rsquared),
    #          transform=ax1.transAxes,
    #          color='#EE9A00',
    #          size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, -0.380
    ax4.set_xscale('log')
    ax4.set_yscale('log')
    ax4.set_ylim(10 ** (-6), 5 * 10 ** (-3))
    # ax4.set_xlim(10 ** (-7), 10 ** (0))
    ax4.set_xlim(10 ** (-1), 10 ** (3))
    ax4.set_ylabel('F/Q (m⁻¹)', fontsize=17)
    ax4.set_xlabel('Q (gm⁻¹s⁻¹)', fontsize=17)
    ax4.set_axisbelow(True)
    ax4.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax4.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax4.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax4.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax4.minorticks_on()
    # Adding the colorbar
    cbaxes = fig2.add_axes([0.13, 0.92, 0.765, 0.01])
    if color_variable_name=='Wind direction 2m (°)':
        axcb = fig2.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
    elif color_variable_name == 'Saltation flux (gm⁻¹s⁻¹)':
        axcb = fig2.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(0,135)  # For Q between 0 and 135 and for dmean between 115-295
    elif color_variable_name == 'Mean diameter of saltator (µm)':
        axcb = fig2.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(115,295)  # For Q between 0 and 135 and for dmean between 115-295

    axcb.ax.tick_params(labelsize=12)
    axcb.solids.set(alpha=1)
    # axcb.mappable.set_clim(-6,2)
    axcb.set_label(color_variable_name, fontsize=17, labelpad=-44)
    fig2.text(0.07, 0.865, '(a)', fontsize=18)
    fig2.text(0.49, 0.865, '(b)', fontsize=18)
    fig2.text(0.07, 0.465, '(c)', fontsize=18)
    fig2.text(0.49, 0.465, '(d)', fontsize=18)
    fig2.tight_layout()
    fig2.set_size_inches(18, 12)
    fig2.savefig(path_folder + '/' + name, bbox_inches='tight', dpi=600)

    fig3, ax1 = plt.subplots(nrows=1, ncols=1, sharex=False, sharey=False,
                             gridspec_kw={'hspace': 0.19})
    # We plot diffusive flux in microg/m²s versus u_star_law
    plt.rc('ytick', labelsize=15)
    plt.rc('xtick', labelsize=15)

    ax1.minorticks_on()
    ax1.set_axisbelow(True)
    if color_variable_name == 'Wind direction 2m (°)':
        sc = ax1.scatter(u_star_law.u_star_law, dmean_15min.dmean_Q_santri4, c=color_variable.sdir02, cmap=cmap,
                         norm=norm,
                         marker="*",
                         s=90, alpha=1, edgecolors='none', zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Wind direction 2m (°)', fontsize=17, labelpad=-44)
    elif color_variable_name == 'Saltation flux (gm⁻¹s⁻¹)':
        sc = ax1.scatter(u_star_law.u_star_law, dmean_15min.dmean_Q_santri4, c=color_variable.Q_santri4_bf * 1000,
                         cmap='hot_r',
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(0, 135)  # For Q between 0 and 135 and for dmean between 115-295
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Saltation flux (gm⁻¹s⁻¹)', fontsize=17, labelpad=-44)
    elif color_variable_name == 'Mean diameter of saltator (µm)':
        sc = ax1.scatter(u_star_law.u_star_law, dmean_15min.dmean_Q_santri4,
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
    ax1.set_xscale('log')
    #ax1.set_yscale('log')
    ax1.set_ylabel('Mean diam saltation flux (μm)', fontsize=17)
    ax1.set_xlabel('u$_{*}$ (ms⁻¹)', fontsize=17)
    #ax1.set_ylim(2 * 10 ** (0), 2 * 10 ** 4)
    # ax1.set_ylim(8 * 10 ** (-4), 1 * 10 ** 4)
    ax1.set_xlim(0.1, 0.7)
    ax1.set_ylim(115,295)
    ax1.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax1.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax1.set_axisbelow(True)
    ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    fig3.tight_layout()
    fig3.set_size_inches(18, 12)
    fig3.savefig(path_folder + '/' + name2, bbox_inches='tight', dpi=600)

    fig3, ax1 = plt.subplots(nrows=1, ncols=1, sharex=False, sharey=False,
                             gridspec_kw={'hspace': 0.19})
    # We plot diffusive flux in microg/m²s versus u_star_law
    plt.rc('ytick', labelsize=15)
    plt.rc('xtick', labelsize=15)

    ax1.minorticks_on()
    ax1.set_axisbelow(True)
    if color_variable_name == 'Wind direction 2m (°)':
        sc = ax1.scatter(Q_avg15min.Q_santri4_bf*1000, F_diffusive_mass.Cn_mass, c=color_variable.sdir02, cmap=cmap,
                         norm=norm,
                         marker="*",
                         s=90, alpha=1, edgecolors='none', zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Wind direction 2m (°)', fontsize=17, labelpad=-44)
    elif color_variable_name == 'Saltation flux (gm⁻¹s⁻¹)':
        sc = ax1.scatter(Q_avg15min.Q_santri4_bf*1000, F_diffusive_mass.Cn_mass,c=u_star_law.u_star_law,cmap='hot_r',
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(0,0.7)  # For Q between 0 and 135 and for dmean between 115-295
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('u$_{*}$ (ms⁻¹)', fontsize=17, labelpad=-44)
    elif color_variable_name == 'Mean diameter of saltator (µm)':
        sc = ax1.scatter(Q_avg15min.Q_santri4_bf*1000, F_diffusive_mass.Cn_mass, c=color_variable.dmean_Q_santri4,
                         cmap='hot_r',
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(115, 295)  # For Q between 0 and 135 and for dmean between 115-295
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Mean diam of saltator (μm)', fontsize=17, labelpad=-44)

    ax1.set_xscale('log')
    ax1.set_yscale('log')
    #ax1.set_yscale('log')
    ax1.set_ylabel('Diffusive flux (μgm⁻²s⁻¹)', fontsize=17)
    ax1.set_xlabel('Saltation flux (gm⁻¹s⁻¹)', fontsize=17)
    ax1.set_ylim(2 * 10 ** (0), 2 * 10 ** 4)
    ax1.set_xlim(1 * 10 ** (-2), 1 * 10 ** 3)
    #ax1.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    #ax1.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax1.set_axisbelow(True)
    ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    fig3.tight_layout()
    fig3.set_size_inches(18, 12)
    fig3.savefig(path_folder + '/' + name3, bbox_inches='tight', dpi=600)

    fig3, ax1 = plt.subplots(nrows=1, ncols=1, sharex=False, sharey=False,
                             gridspec_kw={'hspace': 0.19})
    # We plot diffusive flux in microg/m²s versus u_star_law
    plt.rc('ytick', labelsize=15)
    plt.rc('xtick', labelsize=15)

    ax1.minorticks_on()
    ax1.set_axisbelow(True)
    if color_variable_name == 'Wind direction 2m (°)':
        sc = ax1.scatter(dmean_15min.dmean_Q_santri4,sandblasting_eff, c=color_variable.sdir02, cmap=cmap,
                         norm=norm,
                         marker="*",
                         s=90, alpha=1, edgecolors='none', zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Wind direction 2m (°)', fontsize=17, labelpad=-44)
    elif color_variable_name == 'Saltation flux (gm⁻¹s⁻¹)':
        sc = ax1.scatter(dmean_15min.dmean_Q_santri4,sandblasting_eff,c=color_variable.Q_santri4_bf*1000,cmap='hot_r',
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(0,135)  # For Q between 0 and 135 and for dmean between 115-295
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Saltation flux (gm⁻¹s⁻¹)', fontsize=17, labelpad=-44)
    elif color_variable_name == 'Mean diameter of saltator (µm)':
        sc = ax1.scatter(dmean_15min.dmean_Q_santri4,sandblasting_eff, c=u_star_law.u_star_law,
                         cmap='hot_r',
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(0,0.7)  # For Q between 0 and 135 and for dmean between 115-295
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('u$_{*}$ (ms⁻¹)', fontsize=17, labelpad=-44)

    ax1.set_yscale('log')
    #ax1.set_yscale('log')
    ax1.set_ylim(10 ** (-6), 5 * 10 ** (-3))
    ax1.set_ylabel('F/Q (m⁻¹)', fontsize=17)
    ax1.set_xlabel('Mean diameter of saltator (µm)', fontsize=17)
    ax1.set_xlim(115,295)
    #ax1.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    #ax1.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax1.set_axisbelow(True)
    ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    fig3.tight_layout()
    fig3.set_size_inches(18, 12)
    fig3.savefig(path_folder + '/' + name4, bbox_inches='tight', dpi=600)

    fig3, ax1 = plt.subplots(nrows=1, ncols=1, sharex=False, sharey=False,
                             gridspec_kw={'hspace': 0.19})
    # We plot diffusive flux in microg/m²s versus u_star_law
    plt.rc('ytick', labelsize=15)
    plt.rc('xtick', labelsize=15)

    ax1.minorticks_on()
    ax1.set_axisbelow(True)
    if color_variable_name == 'Wind direction 2m (°)':
        sc = ax1.scatter(dmean_15min.dmean_Q_santri4,Q_avg15min.Q_santri4_bf*1000, c=color_variable.sdir02, cmap=cmap,
                         norm=norm,
                         marker="*",
                         s=90, alpha=1, edgecolors='none', zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Wind direction 2m (°)', fontsize=17, labelpad=-44)
    elif color_variable_name == 'Saltation flux (gm⁻¹s⁻¹)':
        sc = ax1.scatter(dmean_15min.dmean_Q_santri4,Q_avg15min.Q_santri4_bf*1000,
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
    elif color_variable_name == 'Mean diameter of saltator (µm)':
        sc = ax1.scatter(dmean_15min.dmean_Q_santri4,Q_avg15min.Q_santri4_bf*1000, c=u_star_law.u_star_law,
                         cmap='hot_r',
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(0,0.7)  # For Q between 0 and 135 and for dmean between 115-295
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('u$_{*}$ (ms⁻¹)', fontsize=17, labelpad=-44)

    ax1.set_yscale('log')
    #ax1.set_yscale('log')
    ax1.set_ylim(10 ** (-2), 1 * 10 ** (3))
    ax1.set_ylabel('Saltation flux (gm⁻¹s⁻¹)', fontsize=17)
    ax1.set_xlabel('Mean diameter of saltator (µm)', fontsize=17)
    ax1.set_xlim(115,295)
    #ax1.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    #ax1.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax1.set_axisbelow(True)
    ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    fig3.tight_layout()
    fig3.set_size_inches(18, 12)
    fig3.savefig(path_folder + '/' + name5, bbox_inches='tight', dpi=600)

    fig3, ax1 = plt.subplots(nrows=1, ncols=1, sharex=False, sharey=False,
                             gridspec_kw={'hspace': 0.19})
    # We plot diffusive flux in microg/m²s versus u_star_law
    plt.rc('ytick', labelsize=15)
    plt.rc('xtick', labelsize=15)

    ax1.minorticks_on()
    ax1.set_axisbelow(True)
    if color_variable_name == 'Wind direction 2m (°)':
        sc = ax1.scatter(dmean_15min.dmean_Q_santri4,F_diffusive_mass.Cn_mass, c=color_variable.sdir02, cmap=cmap,
                         norm=norm,
                         marker="*",
                         s=90, alpha=1, edgecolors='none', zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, ticks=a, orientation='horizontal')
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Wind direction 2m (°)', fontsize=17, labelpad=-44)
    elif color_variable_name == 'Saltation flux (gm⁻¹s⁻¹)':
        sc = ax1.scatter(dmean_15min.dmean_Q_santri4,F_diffusive_mass.Cn_mass,c=color_variable.Q_santri4_bf*1000,
                         cmap='hot_r',
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(0,135)  # For Q between 0 and 135 and for dmean between 115-295
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('Saltation flux (gm⁻¹s⁻¹)', fontsize=17, labelpad=-44)
    elif color_variable_name == 'Mean diameter of saltator (µm)':
        sc = ax1.scatter(dmean_15min.dmean_Q_santri4,F_diffusive_mass.Cn_mass, c=u_star_law.u_star_law,
                         cmap='hot_r',
                         s=90, alpha=1, edgecolors='black', linewidths=0.5, zorder=33)
        # Adding the colorbar
        cbaxes = fig3.add_axes([0.13, 0.92, 0.765, 0.01])
        axcb = fig3.colorbar(sc, cax=cbaxes, orientation='horizontal')
        axcb.mappable.set_clim(0,0.7)  # For Q between 0 and 135 and for dmean between 115-295
        axcb.ax.tick_params(labelsize=12)
        axcb.solids.set(alpha=1)
        axcb.set_label('u$_{*}$ (ms⁻¹)', fontsize=17, labelpad=-44)

    ax1.set_yscale('log')
    #ax1.set_yscale('log')
    ax1.set_ylabel('Diffusive flux (μgm⁻²s⁻¹)', fontsize=17)
    ax1.set_ylim(2 * 10 ** (0), 2 * 10 ** 4)
    ax1.set_xlabel('Mean diameter of saltator (µm)', fontsize=17)
    ax1.set_xlim(115,295)
    #ax1.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    #ax1.xaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
    ax1.set_axisbelow(True)
    ax1.yaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax1.xaxis.grid(which='major', color='black', linestyle='dashed')
    ax1.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    fig3.tight_layout()
    fig3.set_size_inches(18, 12)
    fig3.savefig(path_folder + '/' + name6, bbox_inches='tight', dpi=600)


def plot_time_series_F_Q(u_star_law,sdir_avg15min,dmean_15min,diameters,F_diffusive_nb,F_diffusive_mass,Q_avg15min, lab_15min,x,yaxis_log,rel_conc,path_folder):
    # dataframe_15min for Fidas must contain a column called "Cn_mass" which is the total amount of particles (cm⁻3) in the whole range
    # dataframe_15min_mass for welas must contain a column called "Cn_mass" which is the total amount of mass (microgr/m3) in the whole range
    # dataframe_smps for smps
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
    F_diffusive_mass=copy.deepcopy(F_diffusive_mass)
    F_diffusive_nb = copy.deepcopy(F_diffusive_nb)

    # We remove the diffusive_flux values in which total net diffusive flux in mass and number is negative
    F_diffusive_mass.iloc[(np.where(F_diffusive_nb.Cn < 0))[0]] = np.nan
    F_diffusive_nb.iloc[(np.where(F_diffusive_mass.Cn_mass < 0))[0]] = np.nan
    F_diffusive_mass.iloc[(np.where(F_diffusive_mass.Cn_mass < 0))[0]] = np.nan
    F_diffusive_nb.iloc[(np.where(F_diffusive_nb.Cn < 0))[0]] = np.nan

    # We also select only the timesteps in which all the bins above the anthropogenic mode are positive
    # 1:14 means from diam_min=0.65microns to diam_max=27.38microns
    F_diffusive_nb.loc[
        F_diffusive_mass[(F_diffusive_mass.iloc[:, 1:14] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass.loc[
        F_diffusive_nb[(F_diffusive_nb.iloc[:, 1:14] <= 0).any(axis=1)].index] = np.nan
    # we filter the rest of the negative values
    F_diffusive_nb.loc[
        F_diffusive_nb[(F_diffusive_nb.iloc[:, 1:14] <= 0).any(axis=1)].index] = np.nan
    F_diffusive_mass.loc[
        F_diffusive_mass[(F_diffusive_mass.iloc[:, 1:14] <= 0).any(axis=1)].index] = np.nan

    # We recalculate the total nb and mass of particles removing the first bin in integrated size bin
    # and the last two
    # So cn and cn_mass are the total amount of particles from 0.65microns to 27.38 microns
    F_diffusive_nb.Cn = F_diffusive_nb.iloc[:, 1:14].sum(axis=1, min_count=1)
    F_diffusive_mass.Cn_mass = F_diffusive_mass.iloc[:, 1:14].sum(axis=1, min_count=1)

    # Indixes where F_diffusive_mass.Cn_mass is not nan
    valid_indices =F_diffusive_mass[F_diffusive_mass['Cn_mass'].notna()].index

    # Indixes where there is F_diffusive_mass.Cn_mass but not Q
    valid_indices2 =Q_avg15min[Q_avg15min['Q_santri4_bf'].isna()].index

    hours, dateFmt, xlocator = type_plot(x)
    plt.rc('ytick', labelsize=25)
    plt.rc('xtick', labelsize=25)
    # yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
    # rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes

    last_col = F_diffusive_nb.shape[1] - 1
    gs_top = plt.GridSpec(4, 1, hspace=0.07)
    gs_base = plt.GridSpec(4, 1, top=0.87, hspace=0.2)
    fig = plt.figure()
    ax_top = fig.add_subplot(gs_top[0, :])  # Need to create the first one to share...
    other_axes_top = [fig.add_subplot(gs_top[i, :], sharex=ax_top) for i in range(1, 3)]
    top_axes = [ax_top] + other_axes_top

    ax_bo = fig.add_subplot(gs_base[3, :])  # Need to create the first one to share...

    # Hide shared x-tick labels
    for ax in top_axes[:]:
        plt.setp(ax.get_xticklabels(), visible=False)

    ax6=top_axes[0]
    for index_lines in valid_indices:
        ax6.axvline(x=index_lines, color='grey', alpha=0.2)
    #ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir004'], label='Wind dir. 0.4m', color='#8B0000',s=0.5)
    #ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir008'], label='Wind dir. 0.8m', color='#EE6A50',s=0.5)
    ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir02'], label='Wind dir. 2m', color='black',s=2)
    ax6.plot(sdir_avg15min.index, sdir_avg15min['sdir02'], label='Wind dir. 2m', color='black')
    #ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir05'], label='Wind dir. 5m', color='#63B8FF',s=0.5)
    #ax6.scatter(sdir_avg15min.index, sdir_avg15min['sdir10'], label='Wind dir. 10m', color='#00008B',s=0.5)
    #ax6.set_ylabel('Wind Dir. (º)', fontsize=18)
    ax6.set_ylim(bottom=0, top = 360)
    ax6.yaxis.set_major_locator(mticker.FixedLocator([0,90,180,270,360]))
    ax6.yaxis.set_minor_locator(AutoMinorLocator(2))
    #ax6.yaxis.set_minor_locator(mticker.FixedLocator([45,135,225,315]))
    #ax6.legend(bbox_to_anchor=(0.984, 0.236),handletextpad=0.04,framealpha=0.5, frameon=False, fontsize=12, markerscale=7, loc='best', ncol=1)
    ax6.grid(b=True, which='major', color='k', linestyle='-')
    ax6.grid(b=True, which='minor', color='grey', linestyle='--')
    ax6.set_xlim(sdir_avg15min.index[0], sdir_avg15min.index[len(sdir_avg15min.index)-1])
    ax6.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax6.xaxis.set_major_locator(hours) #Set the locator of the major ticker
    ax6.xaxis.set_minor_locator(xlocator) #Set the locator of the minor ticker
    ax6.tick_params(axis='x', labelsize=25)

    ax7 = top_axes[1]
    for index_lines in valid_indices:
        ax7.axvline(x=index_lines, color='grey', alpha=0.2)
    ax7.plot(u_star_law.index, u_star_law['u_star_law'], color="black")
    ax7.scatter(u_star_law.index, u_star_law['u_star_law'], s=2, color='black')
    # ax7.set_ylabel('u* (ms⁻¹)', fontsize=18)
    ax7.set_ylim(bottom=0, top=0.8)
    ax7.set_yticks(np.linspace(0, 0.8, 5))
    ax7.yaxis.set_minor_locator(AutoMinorLocator())
    ax7.grid(b=True, which='major', color='k', linestyle='-')
    ax7.grid(b=True, which='minor', color='grey', linestyle='--')
    ax7.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index) - 1])
    ax7.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax7.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax7.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    ax7.tick_params(axis='x', labelsize=25)

    ax9=top_axes[2]
    for index_lines in valid_indices:
        ax9.axvline(x=index_lines, color='grey', alpha=0.2)
    ax8 = ax9.twinx()
    ax8.set_ylabel('Mean diam. (µm)', fontsize=25)
    ax8.set_yticks(np.linspace(0, 400, 5))
    ax8.set_ylim(0, 400)
    ax8.yaxis.set_minor_locator(AutoMinorLocator(2))
    lns2 = ax9.plot(Q_avg15min.index, Q_avg15min.Q_santri4_bf * 1000, label='Q Santri4_bf', color='black')
    ax9.scatter(Q_avg15min.index, Q_avg15min.Q_santri4_bf * 1000, s=2, color='black')
    lns1 = ax8.plot(dmean_15min.index, dmean_15min['dmean_Q_santri4'], label='Mean diam.', color='#8B0000')
    lns = lns1 + lns2
    labs = [l.get_label() for l in lns]
    leg = ax8.legend(lns, labs, loc='upper right', borderpad=0.07, fontsize=24, markerscale=10, ncol=2)  # Legend

    ax9.grid(b=True, which='major', color='k', linestyle='-')
    ax9.grid(b=True, which='minor', color='grey', linestyle='--')
    ax9.set_xlim(Q_avg15min.index[0], Q_avg15min.index[len(Q_avg15min.index) - 1])
    ax9.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax9.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax9.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    ax9.tick_params(axis='x', labelsize=25)
    ax9.set_yscale('log')
    ax9.set_ylim(2*10**(-1),2*10**3)
    # ax9.yaxis.set_minor_locator(AutoMinorLocator())
    ax9.tick_params(axis='y', which='minor')

    ax1 = ax_bo
    ax1.plot(F_diffusive_nb.index,
             F_diffusive_nb['Cn'], label=lab_15min, color='black', zorder=1)
    ax1.scatter(F_diffusive_nb.index,
                F_diffusive_nb['Cn'], s=2, color='black')
    ax1.scatter(valid_indices2,F_diffusive_nb.loc[valid_indices2]['Cn'],marker='*',s=30,color='red', zorder=2)
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax1.set_ylabel(' Number conc.(# m⁻³)', fontsize=18)
    # ax1.set_ylabel(' Number conc. 0.20-17.78µm (# m⁻³)',fontsize=18)
    # ax1.set_yscale('log')
    # ax1.set_ylim(bottom=0, top = 1200)
    ax1.tick_params(axis='both', labelsize=18)
    plt.rc('ytick', labelsize=25)
    plt.rc('xtick', labelsize=25)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.set_yscale('log')
    # ax1.yaxis.set_minor_locator(AutoMinorLocator())
    # a = np.linspace(-800000, 2800000, 9)
    # a = np.linspace(-650000, 2600000, 6)

    colors_new_cmap = ['#00008B', '#104E8B', '#436EEE', '#63B8FF', '#76EEC6', '#EEC900', '#CD8162', '#8B5A00',
                       '#8B2323']
    b = []
    for i in colors_new_cmap:
        b.append(mpl.colors.to_hex(i))

    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        'Custom cmap', b, 8)

    ax2 = ax1.twinx()
    CS = ax2.contourf(F_diffusive_nb.index, diameters.diam_mean, np.transpose(F_diffusive_nb.iloc[:, 0:last_col]),
                      locator=ticker.LogLocator(), cmap=cmap, alpha=0.5)
    ax2.set_yscale('log')

    p2 = ax2.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.278, p2[2] - p2[0] , 0.011])
    cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    cbar.solids.set(alpha=0.7)
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out', length=2, pad=0, labelsize=18)
    if rel_conc == True:
        cbar.set_label('% $\mathregular{F_n}$ per bin between 0.65-27.38µm (# m⁻²s⁻¹)', fontsize=18, labelpad=-17,
                       y=0.8)
    else:
        cbar.set_label('$\mathregular{F_n}$ per bin between 0.65-27.38µm (# m⁻²s⁻¹)', fontsize=18, labelpad=-17, y=0.8)
    ax2.set_ylabel('$\mathregular{D_i}$ (μm)', fontsize=25)
    ax2.tick_params(axis='both', length=8, labelsize=25)
    ax2.tick_params(axis='both', which='minor', length=5, labelsize=25)
    ax2.set_ylim(0.74, diameters.diam_mean.max())
    leg1 = ax1.legend(frameon=False, fontsize=24, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax1.set_zorder(ax2.get_zorder() + 1)
    ax1.patch.set_visible(False)
    ax1.tick_params(axis='y', labelsize=25)
    # ax1.set_yscale('log')
    # ax1.set_ylim(10**(-4),8*10**7)
    # ax2.add_artist(leg1)
    # leg1.remove()
    ax1.set_xlim(F_diffusive_nb.index[0], F_diffusive_nb.index[len(F_diffusive_nb.index) - 1])
    ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax1.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax1.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    for index, label in enumerate(ax1.xaxis.get_ticklabels()):
        if index % 2 != 0:
            label.set_visible(False)

    fig.text(0.065,0.75,'Wind Dir. (°)', fontsize=25,rotation=90)
    fig.text(0.06, 0.88, '(a)', fontsize=25)
    fig.text(0.065, 0.58, 'u$_{*}$ (ms⁻¹)', fontsize=25, rotation=90)
    fig.text(0.06, 0.69, '(b)', fontsize=25)
    fig.text(0.065, 0.38, 'Q (gm⁻¹s⁻¹)', fontsize=25, rotation=90)
    fig.text(0.06, 0.5, '(c)', fontsize=25)
    fig.text(0.065, 0.17, '$\mathregular{F_n}$ (# m⁻²s⁻¹)', fontsize=25, rotation=90)
    fig.text(0.06, 0.294, '(d)', fontsize=25)

    fig.tight_layout()
    # fig.set_size_inches(21,23)
    fig.set_size_inches(24, 28)
    name = '/fig_time_series_wind_dir_u_star_F_Q.png'
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=150)

def plot_time_series(cam_data,u_star_law, t_avg15min,smch1_avg15min, smch2_avg15min, smcv_avg15min,sdir_wspd3dsonic_2, dataframe_15mi,
               dataframe_15min_mas,dataframe_smps, diameters_fidas,diameters_welas,diameters_smps, lab_15min, x, yaxis_log, rel_conc, path_folder):
    # dataframe_15min for Fidas must contain a column called "Cn_mass" which is the total amount of particles (cm⁻3) in the whole range
    # dataframe_15min_mass for welas must contain a column called "Cn_mass" which is the total amount of mass (microgr/m3) in the whole range
    # dataframe_smps for smps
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
    # We are interested in the common size range between welas and fidas
    #For Fidas this means from the first bin until bin 42 (9.30-10)microns
    #For welas this means from the bin 13 (0.487-0.523)microns until the last one
    dataframe_15min=copy.deepcopy(dataframe_15mi)
    dataframe_15min=dataframe_15min.iloc[:, 0:42]
    dataframe_15min_mass=copy.deepcopy(dataframe_15min_mas)
    dataframe_15min_mass=dataframe_15min_mass.iloc[:, 13:-1]

    dataframe_15min['Cn_mass'] = dataframe_15min.sum(axis=1, min_count=1)
    dataframe_15min_mass['Cn_mass'] = dataframe_15min_mass.sum(axis=1, min_count=1)

    hours, dateFmt, xlocator = type_plot(x)
    plt.rc('ytick', labelsize=25)
    plt.rc('xtick', labelsize=25)
    # yaxis_log= True means we use a logarithmic scale for y axis if yaxis_log= False we use a lineal scale for y axis
    # rel_conc= True this plot will represent the PSD in terms of relative concentrations for each timestamp and we need to use the respective dataframes

    last_col_fidas = dataframe_15min.shape[1] - 1
    last_col_welas = dataframe_15min_mass.shape[1] - 1
    last_col_smps = dataframe_smps.shape[1] - 1
    gs_top = plt.GridSpec(7, 1, hspace=0.07)
    #gs_base = plt.GridSpec(7, 1, hspace=0.26)
    gs_base = plt.GridSpec(7, 1, hspace=0.26, height_ratios=[1, 1, 1, 1.2, 1, 1, 1])

    fig = plt.figure()
    ax_top = fig.add_subplot(gs_top[0, :])  # Need to create the first one to share...
    other_axes_top = [fig.add_subplot(gs_top[i, :], sharex=ax_top) for i in range(1, 4)]
    top_axes = [ax_top] + other_axes_top

    ax_bo = fig.add_subplot(gs_base[4, :])  # Need to create the first one to share...
    other_axes_bo = [fig.add_subplot(gs_base[i, :], sharex=ax_bo) for i in range(5, 7)]
    bottom_axes = [ax_bo] + other_axes_bo

    # Hide shared x-tick labels
    for ax in top_axes:
        plt.setp(ax.get_xticklabels(), visible=False)
    for ax in bottom_axes[:-1]:
        plt.setp(ax.get_xticklabels(), visible=False)

    ax7 = top_axes[0]
    # Subplot air temperature
    ax7.plot(t_avg15min.index, t_avg15min['t01'], label='1m', color='#CD3700')  # color=[0,0.83,1]
    ax7.plot(t_avg15min.index, t_avg15min['t02'], label='2m', color='#EEC900')  # color=[0.67, 1,0.3]
    ax7.plot(t_avg15min.index, t_avg15min['t04'], label='4m', color='#87CEFF')  # color=[1,0.7,0]
    ax7.plot(t_avg15min.index, t_avg15min['t08'], label='8m', color='#3A5FCD')  # color=[0.5,0,0]
    # colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']

    # ax7.set_ylabel('Temperature (º)', fontsize=14)
    ax7.set_ylim(bottom=2.5, top=22.5) #bottom=0 top=25
    # ax2.margins(0)
    leg = ax7.legend(framealpha=0.8, frameon=True, borderpad=0.07, fontsize=24, markerscale=10, loc='best', ncol=4)
    leg_lines = leg.get_lines()
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    ax7.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax7.grid(b=True, which='major', color='k', linestyle='-')
    ax7.grid(b=True, which='minor', color='grey', linestyle='--')
    ax7.set_xlim(t_avg15min.index[0], t_avg15min.index[len(t_avg15min.index) - 1])
    ax7.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax7.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax7.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    # Subplot soil humidity sensors
    ax8 = top_axes[1]
    for index_lines in cam_data[cam_data.Water==2].index:
        ax8.axvline(x=index_lines, color='dodgerblue', alpha=0.15,linewidth=2)
    for index_lines in cam_data[cam_data.Water==1].index:
        ax8.axvline(x=index_lines, color='paleturquoise', alpha=0.3,linewidth=2)
    for index_lines in cam_data[cam_data.Rain==2].index:
        ax8.axvline(x=index_lines, color='darkgreen', alpha=0.4,linewidth=2)
    ax8.plot(smch1_avg15min.loc[:'2021-08-28 00:00:00'].index, smch1_avg15min['smch1'].loc[:'2021-08-28 00:00:00'], label='VWC1', color='#8B0000',linewidth=3)
    ax8.plot(smch1_avg15min.loc['2021-08-28 00:00:00':].index, smch1_avg15min['smch1'].loc['2021-08-28 00:00:00':], color='#8B0000', linestyle=(0,(5,1)),linewidth=3)
    ax8.plot(smch2_avg15min.loc[:'2021-08-28 00:00:00'].index, smch2_avg15min['smch2'].loc[:'2021-08-28 00:00:00'], label='VWC2', color='#EE6A50',linewidth=3)
    ax8.plot(smch2_avg15min.loc['2021-08-28 00:00:00':].index, smch2_avg15min['smch2'].loc['2021-08-28 00:00:00':],
             color='#EE6A50', linestyle='dashed',linewidth=3)
    ax8.plot(smcv_avg15min.loc[:'2021-08-28 00:00:00'].index, smcv_avg15min['smcv'].loc[:'2021-08-28 00:00:00'], label='VWC3', color='goldenrod',linewidth=3)
    ax8.plot(smcv_avg15min.loc['2021-08-28 00:00:00':].index, smcv_avg15min['smcv'].loc['2021-08-28 00:00:00':], color='goldenrod', linestyle=(0,(5,1)),linewidth=3)
    # ax4.set_ylim(bottom=0, top=0.27)
    # ax2.margins(0)
    leg = ax8.legend(framealpha=1, frameon=True,borderpad=0.2, fontsize=24, markerscale=10, loc='upper left', ncol=3)
    leg_lines = leg.get_lines()
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    # Create custom legend handles for vertical lines
    legend_elements = [Line2D([0.5, 0.5], [0, 0.5], color='dodgerblue', linewidth=2, label='Flood on site'),
                       Line2D([0.5, 0.5], [0, 0.5], color='paleturquoise', linewidth=2, label='Flood in distance'),
                       Line2D([0.5, 0.5], [0, 0.5], color='darkgreen', linewidth=2, label='Rain on site')]
    leg2=ax8.legend(handles=legend_elements,framealpha=1, frameon=True,borderpad=0.2, fontsize=24, loc='upper right')
    for line in leg2.get_lines():
        line.set_linewidth(4.0)
    # Restore the first legend
    ax8.add_artist(leg)
    ax8.grid(b=True, which='major', color='k', linestyle='-')
    ax8.grid(b=True, which='minor', color='grey', linestyle='--')
    #ax1.tick_params(axis='both', which='minor', length=5, labelsize=22)
    ax8.set_xlim(smch1_avg15min.index[0], smch1_avg15min.index[len(smch1_avg15min.index) - 1])
    ax8.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax8.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax8.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    ax6 = top_axes[2]
    # Subplot friction velocity
    ax6.plot(u_star_law.index, u_star_law['u_star_law'], color='black')  # color=[0,0.83,1]
    # colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']
    ax6.set_ylim(bottom=0, top=0.8)
    # ax7.set_ylabel('Temperature (º)', fontsize=14)
    # ax9.set_ylim(bottom=15, top=45)
    # ax2.margins(0)
    ax6.grid(b=True, which='major', color='k', linestyle='-')
    ax6.grid(b=True, which='minor', color='grey', linestyle='--')
    ax6.set_xlim(u_star_law.index[0], u_star_law.index[len(u_star_law.index) - 1])
    ax6.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax6.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax6.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    ax5 = top_axes[3]
    # Subplot wind direction
    #ax5.plot(sdir_avg15min.index, sdir_avg15min['sdir004'], label='0.4m', color='#8B0000')
    #ax5.plot(sdir_avg15min.index, sdir_avg15min['sdir008'], label='0.8m', color='#EE6A50')
    ax5.plot(sdir_wspd3dsonic_2.index, sdir_wspd3dsonic_2[0], label='2m', color='black') ##EEC900
    #ax5.plot(sdir_avg15min.index, sdir_avg15min['sdir05'], label='5m', color='#63B8FF')
    #ax5.plot(sdir_avg15min.index, sdir_avg15min['sdir10'], label='10m', color='#00008B')
    # colors: (252 / 255, 209 / 255, 197 / 255), (112 / 255, 160 / 255, 205 / 255), (178 / 255, 178 / 255, 178 / 255), (128 / 255, 205 / 255, 193 / 255),(153 / 255, 0 / 255, 2 / 255)
    # colors_new_cmap = ['#8B0000', '#EE6A50', '#FFE7BA', '#EEC900', '#8B8989', '#00EEEE', '#3A5FCD', '#00008B']

    # ax5.set_ylabel('Wind (m/s)', fontsize=18)
    ax5.set_ylim(bottom=0, top=360)
    ax5.set_yticks(np.linspace(0, 360, 5))
    # ax2.margins(0)
    leg = ax5.legend(framealpha=0.5, frameon=True, borderpad=0.07, fontsize=24, markerscale=10, loc='lower right', ncol=5)
    leg_lines = leg.get_lines()
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    ax5.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax5.grid(b=True, which='major', color='k', linestyle='-')
    ax5.grid(b=True, which='minor', color='grey', linestyle='--')
    ax5.set_xlim(smch1_avg15min.index[0], smch1_avg15min.index[len(smch1_avg15min.index) - 1])
    ax5.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax5.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax5.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    # ax6 = ax5.twinx()
    # mn, mx = ax5.get_ylim()
    # ax6.set_ylim(mn * 3600 / 1000, mx * 3600 / 1000)
    # ax6.set_yticks(np.linspace(mn, mx * 3600 / 1000, 7))
    # ax6.set_ylabel('Wind (km/h)', fontsize=16)

    # Subplot smps
    ax10 = bottom_axes[0]
    ax10.plot(dataframe_smps.index,
             dataframe_smps['Cn_mass'], label=lab_15min, color='black')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax1.set_ylabel(' Number conc.(# m⁻³)', fontsize=18)
    # ax1.set_ylabel(' Number conc. 0.20-17.78µm (# m⁻³)',fontsize=18)
    ax10.set_yscale('log')
    # ax1.set_ylim(bottom=0, top = 1200)
    ax10.tick_params(axis='both', labelsize=25)
    plt.rc('ytick', labelsize=18)
    plt.rc('xtick', labelsize=18)
    ax10.grid(b=True, which='major', color='k', linestyle='-')
    ax10.grid(b=True, which='minor', color='grey', linestyle='--')
    # ax1.yaxis.set_minor_locator(AutoMinorLocator())

    colors_new_cmap = ['#00008B', '#104E8B', '#436EEE', '#63B8FF', '#76EEC6', '#EEC900', '#CD8162', '#8B5A00',
                       '#8B2323']
    b = []
    for i in colors_new_cmap:
        b.append(mpl.colors.to_hex(i))

    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        'Custom cmap', b, 9)

    ax11 = ax10.twinx()
    CS = ax11.contourf(dataframe_smps.index, diameters_smps.diam_mean, np.transpose(dataframe_smps.iloc[:, 0:last_col_smps]),
                      locator=ticker.LogLocator(), cmap=cmap, alpha=0.5)
    if yaxis_log == True:
        ax11.set_yscale('log')
    p2 = ax11.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.420, p2[2] - p2[0], 0.008])
    cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out', length=1.1, pad=-0.02, labelsize=20)
    cbar.solids.set(alpha=0.8)
    if rel_conc == True:
        cbar.set_label('% Mass concent. per bin between 0.01-0.42µm (%)', fontsize=18, labelpad=-15, y=0.8)
    else:
        cbar.set_label('Mass concent. per bin between 0.01-0.42µm (μgm⁻³)', fontsize=18, labelpad=-15, y=0.8)
    ax11.set_ylabel('$\mathregular{D_i}$ (μm)', fontsize=25)
    ax11.tick_params(axis='both', length=8, labelsize=25)
    ax11.tick_params(axis='both', which='minor', length=5, labelsize=25)
    ax11.set_ylim(0.011, diameters_smps.diam_mean.max())
    leg1 = ax10.legend(frameon=False, fontsize=24, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax10.set_zorder(ax11.get_zorder() + 1)
    ax10.patch.set_visible(False)
    # ax2.add_artist(leg1)
    # leg1.remove()
    ax10.set_xlim(dataframe_15min.index[0], dataframe_15min.index[len(dataframe_15min.index) - 1])
    # ax1.xaxis.set_major_formatter(dateFmt) #Set the formatter of the major ticker
    ax10.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax10.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker

    # Subplot total number particles
    ax1 = bottom_axes[1]
    ax1.plot(dataframe_15min.index,
             dataframe_15min['Cn_mass'], label=lab_15min, color='black')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax1.set_ylabel(' Number conc.(# m⁻³)', f6ntsize=18)
    # ax1.set_ylabel(' Number conc. 0.20-17.78µm (# m⁻³)',fontsize=18)
    ax1.set_yscale('log')
    ax1.set_ylim(bottom=5*10**(-4), top = 10**6)
    ax1.tick_params(axis='both', labelsize=25)
    plt.rc('ytick', labelsize=18)
    plt.rc('xtick', labelsize=18)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    # ax1.yaxis.set_minor_locator(AutoMinorLocator())

    colors_new_cmap = ['#00008B', '#104E8B', '#436EEE', '#63B8FF', '#76EEC6', '#EEC900', '#CD8162', '#8B5A00',
                       '#8B2323']
    b = []
    for i in colors_new_cmap:
        b.append(mpl.colors.to_hex(i))

    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        'Custom cmap', b, 6)

    ax2 = ax1.twinx()
    levels=[1e-6,1e-4,1e-2, 1, 1e2,1e4,1e6] # Adjust ticks as needed
    CS = ax2.contourf(dataframe_15min.index, diameters_fidas.iloc[0:42,].diam_mean, np.transpose(dataframe_15min.iloc[:, 0:last_col_fidas]),
                      levels=levels,locator=ticker.LogLocator(), cmap=cmap, alpha=0.5)
    if yaxis_log == True:
        ax2.set_yscale('log')
    p2 = ax2.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.309, p2[2] - p2[0], 0.008])
    cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out', length=1.1, pad=-0.02, labelsize=20)
    cbar.solids.set(alpha=0.8)
    if rel_conc == True:
        cbar.set_label('% Mass concent. per bin between 0.49-10µm (%)', fontsize=18, labelpad=-15, y=0.8)
    else:
        cbar.set_label('Mass concent. per bin between 0.49-10µm (μgm⁻³)', fontsize=18, labelpad=-15, y=0.8)
    ax2.set_ylabel('$\mathregular{D_i}$ (μm)', fontsize=25)
    ax2.tick_params(axis='both', length=8, labelsize=25)
    ax2.tick_params(axis='both', which='minor', length=5, labelsize=25)
    ax2.set_ylim(0.48, 10.01)
    leg1 = ax1.legend(frameon=False, fontsize=24, markerscale=2, loc='best')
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
    ax3 = bottom_axes[2]
    ax3.plot(dataframe_15min_mass.index,
             dataframe_15min_mass['Cn_mass'], label=lab_15min, color='black')
    # plt.ylim(-20, 40) #the maximum is around 27m/s
    # ax3.set_ylabel(' Mass conc.(μgm⁻³)', fontsize=18)
    ax3.set_yscale('log')
    ax3.set_ylim(bottom=5*10**(-4), top = 10**6)
    ax3.tick_params(axis='both', labelsize=25)
    ax3.grid(b=True, which='major', color='k', linestyle='-')
    ax3.grid(b=True, which='minor', color='grey', linestyle='--')
    # ax1.yaxis.set_minor_locator(AutoMinorLocator())


    ax4 = ax3.twinx()
    levels=[1e-6,1e-4,1e-2, 1, 1e2,1e4,1e6] # Adjust ticks as needed
    CS = ax4.contourf(dataframe_15min_mass.index, diameters_welas.iloc[13:].diam_mean,
                      np.transpose(dataframe_15min_mass.iloc[:, 0:last_col_welas]),levels=levels,
                      locator=ticker.LogLocator(), cmap=cmap, alpha=0.5)
    if yaxis_log == True:
        ax4.set_yscale('log')
    p2 = ax4.get_position().get_points().flatten()
    ax_cbar1 = fig.add_axes([p2[0], 0.198, p2[2] - p2[0], 0.008])
    cbar = plt.colorbar(CS, cax=ax_cbar1, orientation='horizontal')
    ax_cbar1.xaxis.set_ticks_position("top")
    ax_cbar1.tick_params(direction='out', length=1.1, pad=-0.02, labelsize=20)
    cbar.solids.set(alpha=0.8)
    if rel_conc == True:
        cbar.set_label('% Mass concent. per bin between 0.49-10µm (%)', fontsize=18, labelpad=-15, y=0.8)
    else:
        cbar.set_label('Mass concent. per bin between 0.49-10µm (μgm⁻³)', fontsize=18, labelpad=-15, y=0.8)
    ax4.set_ylabel('$\mathregular{D_i}$ (μm)', fontsize=25)
    ax4.set_ylim(0.48, 10.01)
    ax4.tick_params(axis='both', length=8, labelsize=25)
    ax4.tick_params(axis='both', which='minor', length=5, labelsize=25)
    leg1 = ax3.legend(frameon=False, fontsize=24, markerscale=2, loc='best')
    leg1.set_zorder(20)
    ax3.set_zorder(ax4.get_zorder() + 1)
    ax3.patch.set_visible(False)
    ax3.set_xlim(dataframe_15min.index[0], dataframe_15min.index[len(dataframe_15min.index) - 1])
    ax3.xaxis.set_major_formatter(dateFmt)  # Set the formatter of the major ticker
    ax3.xaxis.set_major_locator(hours)  # Set the locator of the major ticker
    ax3.xaxis.set_minor_locator(xlocator)  # Set the locator of the minor ticker
    for index, label in enumerate(ax3.xaxis.get_ticklabels()):
        if index % 2 != 0:
            label.set_visible(False)

    fig.text(0.065, 0.782, 'Temperature (°C)', fontsize=25, rotation=90)
    fig.text(0.06, 0.88, '(a)', fontsize=25)
    fig.text(0.065, 0.69, 'VWC (%)', fontsize=25, rotation=90)
    fig.text(0.06, 0.766, '(b)', fontsize=25)
    fig.text(0.065, 0.580, 'u$_{*}$ (ms⁻¹)', fontsize=25, rotation=90)
    fig.text(0.06, 0.658, '(c)', fontsize=25)
    fig.text(0.065, 0.468, 'Wind Dir. (°)', fontsize=25, rotation=90)
    fig.text(0.06, 0.547, '(d)', fontsize=25)
    fig.text(0.065, 0.343, 'C$_{SMPS}^m$ (μgm⁻³)', fontsize=25, rotation=90)
    fig.text(0.06, 0.429, '(e)', fontsize=25)
    fig.text(0.065, 0.227, ' C$_{Fidas}^m$ (μgm⁻³)', fontsize=25, rotation=90)
    fig.text(0.06, 0.315, '(f)', fontsize=25)
    fig.text(0.065, 0.113, ' C$_{Welas}^m$ (μgm⁻³)', fontsize=25, rotation=90)
    fig.text(0.06, 0.203, '(g)', fontsize=25)
    fig.tight_layout()
    # fig.set_size_inches(21,23)
    fig.set_size_inches(24, 31)
    name = '/fig02_time_series_modified.png'
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=150)



def plot_mean_PSD_per_interval_u_star_direct_entrain_saltation(psd_dataframe_lower_wd_u_star_avg_dlog,
                                                                        psd_dataframe_lower_wd_u_star_avg_dlog_4,
                                                                        psd_dataframe_lower_wd_u_star_avg_dlog_mass,
                                                                        psd_dataframe_lower_wd_u_star_avg_dlog_4_mass,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlog,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlog_4,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlog_mass,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlog_4_mass,
                                                                        psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
                                                                        psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4,
                                                                        psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass,
                                                                        psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass,
                                                                        se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass,
                                                                        nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd,
                                                                        nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4,
                                                                        nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_mass,
                                                                        nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4_mass,
                                                                        diameters,
                                                                        path_folder, name):
    # title can be 'Upper fidas', 'Lower fidas' or 'Diffusive flux'
    # type_mean_diam=='mean' or type_mean_diam=='log_mean'
    # If we choose mean this means we use the intermediate value between the two ends of each size interval
    # if we choose log_mean we calculate the logarithmic mean between the two ends of each size interval
    mean_log_diam = np.sqrt(diameters.diam_min * diameters.diam_max)
    # mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
    #            np.log(diameters.diam_max) - np.log(diameters.diam_min))
    # lab='dN/dlogd (# m⁻³)' or 'Norm. dN/dlogd' or 'dM/dlogd (μgm⁻³)' or 'Norm. dM/dlogd'
    # in this case psd_dataframe_lower_wd_u_star_avg_dlogd represents the PSDs from direct entrainment
    # psd_dataframe_lower_wd_u_star_avg_dlogd_4 represents the PSDs from mixture of saltation and direct entrainment
    # psd_dataframe_lower_wd_u_star_avg_dlogd_6 represents the PSDs from ONLY saltation

    psd_dataframe_lower_wd_u_star_avg_dlogd = copy.deepcopy(psd_dataframe_lower_wd_u_star_avg_dlog)
    se_psd_dataframe_lower_wd_u_star_avg_dlogd = copy.deepcopy(se_psd_dataframe_lower_wd_u_star_avg_dlog)
    psd_dataframe_lower_wd_u_star_avg_dlogd_mass = copy.deepcopy(psd_dataframe_lower_wd_u_star_avg_dlog_mass)
    se_psd_dataframe_lower_wd_u_star_avg_dlogd_mass = copy.deepcopy(se_psd_dataframe_lower_wd_u_star_avg_dlog_mass)

    psd_dataframe_lower_wd_u_star_avg_dlogd_4 = copy.deepcopy(psd_dataframe_lower_wd_u_star_avg_dlog_4)
    se_psd_dataframe_lower_wd_u_star_avg_dlogd_4 = copy.deepcopy(se_psd_dataframe_lower_wd_u_star_avg_dlog_4)
    psd_dataframe_lower_wd_u_star_avg_dlogd_4_mass = copy.deepcopy(psd_dataframe_lower_wd_u_star_avg_dlog_4_mass)
    se_psd_dataframe_lower_wd_u_star_avg_dlogd_4_mass = copy.deepcopy(se_psd_dataframe_lower_wd_u_star_avg_dlog_4_mass)

    # if lab_var_top == 'dN/dlogd (# m⁻²s⁻¹)' or lab_var_top == 'dM/dlogd (μgm⁻²s⁻¹)':
    for s in range(len(psd_dataframe_lower_wd_u_star_avg_dlogd_4)):

        psd_dataframe_lower_wd_u_star_avg_dlogd_4[s].iloc[:, 0:1] = np.nan
        se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[s].iloc[:, 0:1] = np.nan
        psd_dataframe_lower_wd_u_star_avg_dlogd_4[s].iloc[:, 14:] = np.nan
        se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[s].iloc[:, 14:] = np.nan
        psd_dataframe_lower_wd_u_star_avg_dlogd_4_mass[s].iloc[:, 0:1] = np.nan
        se_psd_dataframe_lower_wd_u_star_avg_dlogd_4_mass[s].iloc[:, 0:1] = np.nan
        psd_dataframe_lower_wd_u_star_avg_dlogd_4_mass[s].iloc[:, 14:] = np.nan
        se_psd_dataframe_lower_wd_u_star_avg_dlogd_4_mass[s].iloc[:, 14:] = np.nan

    psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[:, 0:1] = np.nan
    se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[:, 0:1] = np.nan
    psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[:, 14:] = np.nan
    se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[:, 14:] = np.nan

    psd_dataframe_lower_wd_u_star_avg_dlogd_mass.iloc[:, 0:1] = np.nan
    se_psd_dataframe_lower_wd_u_star_avg_dlogd_mass.iloc[:, 0:1] = np.nan
    psd_dataframe_lower_wd_u_star_avg_dlogd_mass.iloc[:, 14:] = np.nan
    se_psd_dataframe_lower_wd_u_star_avg_dlogd_mass.iloc[:, 14:] = np.nan

    labels_u_star_intervals_with_Q = ['(0, 0.3]', '(0.3, 0.4]', '(0.4, 0.5]', '(0.5, 0.8]']
    labels_u_star_intervals_without_Q = ['(0, 0.19]', '(0.19, 0.45]', '(0.45, 0.8]']

    colors_lab = ['cyan', 'lightseagreen', 'gold', 'darkorange']

    y_top0_nb = 0.453
    # y_bottom0 = 0.30
    y_bottom0_nb = 0.322
    x_left0_nb = 0.329
    x_right0_nb = 0.461
    x_left1_nb = 0.767
    x_right1_nb = 0.899
    ymax_top_nb = 2 * 10 ** 7
    ymin_top_nb = 1 * 10 ** 1

    y_top0_mass = 0.45
    y_bottom0_mass = 0.24
    x_left0_mass = 0.18
    x_right0_mass = 0.340
    x_left1_mass = 0.619
    x_right1_mass = 0.769
    ymin_top_mass = 8 * 10 ** (-7)
    ymax_top_mass = 8 * 10 ** (3)

    ymin_bottom_nb_norm = 1 * 10 ** (-5)
    ymax_bottom_nb_norm = 0.9
    ymin_bottom_mass_norm = 1 * 10 ** (-5)
    ymax_bottom_mass_norm = 1.7

    gs_top = plt.GridSpec(3, 2, hspace=0.06, wspace=0.3, height_ratios=[1.3, 0.2, 1.3])
    fig = plt.figure()
    all_axes = []
    for i in range(0, 3):
        if i == 1:
            continue
        else:
            axe0 = fig.add_subplot(gs_top[i, 0])
            axe1 = fig.add_subplot(gs_top[i, 1])

        all_axes = all_axes + [axe0] + [axe1]

    gs_extra1 = plt.GridSpec(1, 1, top=y_top0_nb, bottom=y_bottom0_nb, left=x_left0_nb, right=x_right0_nb)
    gs_extra2 = plt.GridSpec(1, 1, top=y_top0_mass, bottom=y_bottom0_mass, left=x_left1_mass, right=x_right1_mass)

    extra_axes = []
    extra1 = fig.add_subplot(gs_extra1[0, 0])
    extra2 = fig.add_subplot(gs_extra2[0, 0])

    extra_axes = [extra1, extra2]

    # Top subplots
    ax1 = all_axes[0]  # left panel PSD in number
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd.shape[0]):
        ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :],
                 markersize=17, color=colors_lab[j], label='data',linestyle='dotted',lw=2,markeredgecolor='black',zorder=3)
        ax1.scatter(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :],marker='s',s=1,
                 color=colors_lab[j], edgecolors='black',
                 zorder=3)
       #ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :],
       #                  psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :] +
       #                  se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :], alpha=0.3,
       #                  facecolor=colors_lab[j])
       #ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :],
       #                  psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :] -
       #                  se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :],
       #                  where=((psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :] -
       #                          se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :]) > 0), alpha=0.3,
       #                  facecolor=colors_lab[j])
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].shape[0]):
        if j == 3:
            continue
        else:
            ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[j, :], linestyle='dashed', color=colors_lab[j], label='data',lw=4,zorder=1)
            #ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[j, :],
            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[j, :] +
            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[j, :], alpha=0.3,
            #                 facecolor=colos[j])
            #ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[j, :],
            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[j, :] -
            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[j, :],
            #                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[j, :] -
            #                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[j, :]) > 0), alpha=0.3,
            #                 facecolor=colos[j])
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].shape[0]):
        if j == 0:
            continue
        else:
            ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].iloc[j, :], linestyle='solid', color=colors_lab[j], label='data',lw=3,zorder=2)
            #ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].iloc[j, :],
            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].iloc[j, :] +
            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].iloc[j, :], alpha=0.3,
            #                 facecolor=colos[j])
            #ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].iloc[j, :],
            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].iloc[j, :] -
            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].iloc[j, :],
            #                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].iloc[j, :] -
            #                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].iloc[j, :]) > 0), alpha=0.3,
            #                 facecolor=colos[j])
    handles, labels = ax1.get_legend_handles_labels()
    labs_int = []
    for s, ind in enumerate(labels_u_star_intervals_without_Q):
        labs_int.append(labels_u_star_intervals_without_Q[s] + ',' + str(
            nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[s, 0]))
    for s, ind in enumerate(labels_u_star_intervals_with_Q[:-1]):
        labs_int.append(labels_u_star_intervals_with_Q[s] + ',' + str(
            nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[s, 0]))
    for s, ind in enumerate(labels_u_star_intervals_with_Q[1:]):
        labs_int.append(labels_u_star_intervals_with_Q[1:][s] + ',' + str(
            nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4[1][1:].iloc[s, 0]))

    labs_int_reg = labs_int
    loc_legend1 = 'lower left'
    loc_legend2 = 3
    box1 = (0.0008, 0.0008)
    box2 = (0.02, 0.02)
    ncol = 2
    legend1 = ax1.legend(handles, labs_int_reg,
                         title='u$_{*}$ (ms⁻¹), Nb. samples',
                         title_fontsize=17, framealpha=1, frameon=True, fontsize=17, markerscale=1,
                         handlelength=1, handletextpad=0.1, columnspacing=0.3, borderaxespad=0.05, loc=loc_legend1,
                         bbox_to_anchor=box1, ncol=ncol)
    leg_lines = legend1.get_lines()
    # change the line width for the legend
    for line in legend1.get_lines():
        line.set_linewidth(4.0)
    # if title=='Diffusive flux':
    # ax1.axvline(x=diameters.diam_mean[2], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
    ax1.set_ylim(ymin_top_nb, ymax_top_nb)
    ax1.set_ylabel('d$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)', fontsize=25)


    ax2 = all_axes[1]  # right panel PSD in mass
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_mass.shape[0]):
        ax2.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_mass.iloc[j, :],
                 markersize=17, color=colors_lab[j], label='data',linestyle='dotted',lw=2,markeredgecolor='black',zorder=3)
        ax2.scatter(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_mass.iloc[j, :],
                    marker='s', s=1,
                    color=colors_lab[j], edgecolors='black',
                    zorder=3)
       #ax2.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :],
       #                  psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :] +
       #                  se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :], alpha=0.3,
       #                  facecolor=colors_lab[j])
       #ax2.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :],
       #                  psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :] -
       #                  se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :],
       #                  where=((psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :] -
       #                          se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, :]) > 0), alpha=0.3,
       #                  facecolor=colors_lab[j])
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_4_mass[0].shape[0]):
        if j == 3:
            continue
        else:
            ax2.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4_mass[0].iloc[j, :], linestyle='dashed', color=colors_lab[j], label='data',lw=4,zorder=1)
            #ax2.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[j, :],
            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[j, :] +
            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[j, :], alpha=0.3,
            #                 facecolor=colos[j])
            #ax2.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[j, :],
            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[j, :] -
            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[j, :],
            #                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[j, :] -
            #                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[j, :]) > 0), alpha=0.3,
            #                 facecolor=colos[j])
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_4_mass[1].shape[0]):
        if j == 0:
            continue
        else:
            ax2.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4_mass[1].iloc[j, :], linestyle='solid', color=colors_lab[j], label='data',lw=3,zorder=2)
            #ax2.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].iloc[j, :],
            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].iloc[j, :] +
            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].iloc[j, :], alpha=0.3,
            #                 facecolor=colos[j])
            #ax2.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].iloc[j, :],
            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].iloc[j, :] -
            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].iloc[j, :],
            #                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].iloc[j, :] -
            #                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_4[1].iloc[j, :]) > 0), alpha=0.3,
            #                 facecolor=colos[j])
    handles2, labels2 = ax2.get_legend_handles_labels()
    labs_int = []
    for s, ind in enumerate(labels_u_star_intervals_without_Q):
        labs_int.append(labels_u_star_intervals_without_Q[s] + ',' + str(
            nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[s, 0]))
    for s, ind in enumerate(labels_u_star_intervals_with_Q[:-1]):
        labs_int.append(labels_u_star_intervals_with_Q[s] + ',' + str(
            nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4[0].iloc[s, 0]))
    for s, ind in enumerate(labels_u_star_intervals_with_Q[1:]):
        labs_int.append(labels_u_star_intervals_with_Q[1:][s] + ',' + str(
            nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd_4[1][1:].iloc[s, 0]))

    labs_int_reg = labs_int
    loc_legend1 = 'lower right'
    loc_legend2 = 4
    box1 = (1, 0.0008)
    box2 = (0.99, 0.3)
    ncol = 2
    legend2 = ax2.legend(handles2, labs_int_reg,
                         title='u$_{*}$ (ms⁻¹), Nb. samples',
                         title_fontsize=17, framealpha=1, frameon=True, fontsize=17, markerscale=1,
                         handlelength=1, handletextpad=0.1, columnspacing=0.3, borderaxespad=0.05, loc=loc_legend1,
                         bbox_to_anchor=box1, ncol=ncol)
    leg_lines = legend2.get_lines()
    # change the line width for the legend
    for line in legend2.get_lines():
        line.set_linewidth(4.0)
    # if title=='Diffusive flux':
    # ax2.axvline(x=diameters_smps.diam_mean[2], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
    # ax2.axvline(x=diameters_smps.diam_mean[13], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
    ax2.set_ylim(ymin_top_mass, ymax_top_mass)
    ax2.set_ylabel('d$\mathregular{F_m}$/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)', fontsize=25)

   # Bottom subplots
    ax3 = all_axes[2]  # left panel PSD in number
    ax5 = extra_axes[0]
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.shape[0]):
        ax3.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
                 markersize=17, color=colors_lab[j], label='data', linestyle='dotted', lw=2,markeredgecolor='black',zorder=3)
        ax3.scatter(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],marker='s',s=1,
                 color=colors_lab[j], edgecolors='black',
                 zorder=3)
        ax5.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
                 markersize=17, color=colors_lab[j], label='data', linestyle='dotted', lw=2,markeredgecolor='black',zorder=3)
        ax5.scatter(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],marker='s',s=1,
                 color=colors_lab[j], edgecolors='black',
                 zorder=3)
    # ax3.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
    #                  psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :] +
    #                  se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :], alpha=0.3,
    #                  facecolor=colors_lab[j])
    # ax3.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
    #                  psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :] -
    #                  se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :],
    #                  where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :] -
    #                          se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, :]) > 0), alpha=0.3,
    #                  facecolor=colors_lab[j])
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[0].shape[0]):
        if j == 3:
            continue
        else:
            ax3.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[0].iloc[j, :], linestyle='dashed', color=colors_lab[j], label='data', lw=4,zorder=1)
            ax5.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[0].iloc[j, :],linestyle='dashed', color=colors_lab[j], label='data', lw=4,zorder=1)
            # ax3.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[0].iloc[j, :],
            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[0].iloc[j, :] +
            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[0].iloc[j, :], alpha=0.3,
            #                 facecolor=colos[j])
            # ax3.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[0].iloc[j, :],
            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[0].iloc[j, :] -
            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[0].iloc[j, :],
            #                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[0].iloc[j, :] -
            #                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[0].iloc[j, :]) > 0), alpha=0.3,
            #                 facecolor=colos[j])
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[1].shape[0]):
        if j == 0:
            continue
        else:
            ax3.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[1].iloc[j, :], linestyle='solid', color=colors_lab[j], label='data', lw=4,zorder=2)
            ax5.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[1].iloc[j, :],linestyle='solid',color=colors_lab[j], label='data', lw=4,zorder=2)
            # ax3.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[1].iloc[j, :],
            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[1].iloc[j, :] +
            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[1].iloc[j, :], alpha=0.3,
            #                 facecolor=colos[j])
            # ax3.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[1].iloc[j, :],
            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[1].iloc[j, :] -
            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[1].iloc[j, :],
            #                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[1].iloc[j, :] -
            #                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4[1].iloc[j, :]) > 0), alpha=0.3,
            #                 facecolor=colos[j])
    ax3.axvline(x=diameters.diam_mean[1], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
    ax3.axvline(x=diameters.diam_mean[11], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
    ax3.set_ylim(ymin_bottom_nb_norm, ymax_bottom_nb_norm)
    ax5.set_ylim(ymin_bottom_nb_norm, ymax_bottom_nb_norm)
    ax3.set_ylabel('Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$', fontsize=25)

    ax4 = all_axes[3]  # right panel PSD in mass
    ax6 = extra_axes[1] #extra subplot
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.shape[0]):
        ax4.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :],
                 markersize=17, color=colors_lab[j], label='data', linestyle='dotted', lw=2,markeredgecolor='black',zorder=3)
        ax4.scatter(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :],marker='s',s=1,
                 color=colors_lab[j], edgecolors='black',
                 zorder=3)
        ax6.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :],
                 markersize=17, color=colors_lab[j], label='data', linestyle='dotted', lw=2,markeredgecolor='black',zorder=3)
        ax6.scatter(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :],marker='s',s=1,
                 color=colors_lab[j], edgecolors='black',
                 zorder=3)
    # ax4.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :],
    #                  psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :] +
    #                  se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :], alpha=0.3,
    #                  facecolor=colors_lab[j])
    # ax4.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :],
    #                  psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :] -
    #                  se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :],
    #                  where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :] -
    #                          se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_mass.iloc[j, :]) > 0), alpha=0.3,
    #                  facecolor=colors_lab[j])
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[0].shape[0]):
        if j == 3:
            continue
        else:
            ax4.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[0].iloc[j, :], linestyle='dashed', color=colors_lab[j], label='data', lw=4,zorder=1)
            ax6.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[0].iloc[j, :], linestyle='dashed', color=colors_lab[j], label='data', lw=4,zorder=1)
            # ax4.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[0].iloc[j, :],
            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[0].iloc[j, :] +
            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[0].iloc[j, :], alpha=0.3,
            #                 facecolor=colos[j])
            # ax4.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[0].iloc[j, :],
            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[0].iloc[j, :] -
            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[0].iloc[j, :],
            #                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[0].iloc[j, :] -
            #                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[0].iloc[j, :]) > 0), alpha=0.3,
            #                 facecolor=colos[j])
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[1].shape[0]):
        if j == 0:
            continue
        else:
            ax4.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[1].iloc[j, :], linestyle='solid', color=colors_lab[j], label='data', lw=3,zorder=2)
            ax6.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[1].iloc[j, :], linestyle='solid', color=colors_lab[j], label='data', lw=3,zorder=2)
            # ax4.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[1].iloc[j, :],
            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[1].iloc[j, :] +
            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[1].iloc[j, :], alpha=0.3,
            #                 facecolor=colos[j])
            # ax4.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[1].iloc[j, :],
            #                 psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[1].iloc[j, :] -
            #                 se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[1].iloc[j, :],
            #                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[1].iloc[j, :] -
            #                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim_4_mass[1].iloc[j, :]) > 0), alpha=0.3,
            #                 facecolor=colos[j])
    ax4.axvline(x=diameters.diam_mean[1], color='darkred', linestyle='dashed', linewidth=2, zorder=0)
    ax4.axvline(x=diameters.diam_mean[11], color='darkred', linestyle='dashed', linewidth=2, zorder=0)
    ax4.set_ylim(ymin_bottom_mass_norm, ymax_bottom_mass_norm)
    ax6.set_ylim(ymin_bottom_mass_norm, ymax_bottom_mass_norm)
    ax4.set_ylabel('Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$', fontsize=25)

    for s, ax in enumerate(all_axes):
        if s < 2:
            ax.set_xscale('log')
            ax.set_yscale('log')
        else:
            ax.set_xscale('log')
            ax.yaxis.set_minor_locator(AutoMinorLocator())
        ax.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=25)
        ax.set_xlim(0.18, 43)  # (0.01,43)
        plt.rc('ytick', labelsize=21)
        plt.rc('xtick', labelsize=21)
        ax.grid(b=True, which='major', color='k', linestyle='-')
        ax.grid(b=True, which='minor', color='grey', linestyle='--')

    for s, ax10 in enumerate(extra_axes):
        ax10.set_xlim(0.18, 43)  # (0.01,43)
        plt.rc('ytick', labelsize=21)
        plt.rc('xtick', labelsize=21)
        ax10.set_xscale('log')
        ax10.set_yscale('log')
        y_minor = mticker.LogLocator(base=10.0, subs=np.arange(1.0, 10.0) * 0.1, numticks=10)
        ax10.yaxis.set_minor_locator(y_minor)
        ax10.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax10.xaxis.set_minor_locator(y_minor)
        ax10.xaxis.set_minor_formatter(mticker.NullFormatter())
        log_locator_major = mticker.LogLocator(base=10.0, numticks=2)
        ax10.yaxis.set_major_locator(log_locator_major)
        # Set major locator for x-axis with base 10
        ax10.xaxis.set_major_locator(mticker.LogLocator(base=10.0))
        ax10.grid(b=True, which='major', color='k', linestyle='-')
        ax10.grid(b=True, which='minor', color='grey', linestyle='--')
        ax10.axvline(x=diameters.diam_mean[1], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        ax10.axvline(x=diameters.diam_mean[11], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        # ax1.title.set_text(titles_subplots[i])

    fig.text(0.074, 0.89, '(a)', fontsize=26)
    fig.text(0.515, 0.89, '(b)', fontsize=26)
    fig.text(0.074, 0.472, '(c)', fontsize=26)
    fig.text(0.515, 0.472, '(d)', fontsize=26)
    fig.suptitle('Diffusive flux in Iceland', fontsize=29, y=0.95)
    fig.tight_layout()
    fig.set_size_inches(14, 13)
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=200)


def plot_fidas_smps_welas_western_nb_mass(psd_welas_wd_u_star_avg_dlog,se_psd_welas_wd_u_star_avg_dlog,
                                    psd_dataframe_lower_wd_u_star_avg_dlog,se_psd_dataframe_lower_wd_u_star_avg_dlog,
                                    psd_data_smps_wd_u_star_avg_dlog,
                                    se_psd_data_smps_wd_u_star_avg_dlog,
                                    psd_welas_mass_wd_u_star_avg_dlog, se_psd_welas_mass_wd_u_star_avg_dlog,
                                    psd_dataframe_lower_mass_wd_u_star_avg_dlog, se_psd_dataframe_lower_mass_wd_u_star_avg_dlog,
                                    psd_data_smps_mass_wd_u_star_avg_dlog,
                                    se_psd_data_smps_mass_wd_u_star_avg_dlog,
                                    nb_samples_welas_wd_u_star_avg_dlogd,
                                    nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd,
                                    nb_samples_psd_data_smps_wd_u_star_avg_dlogd,
                                    nb_samples_welas_mass_wd_u_star_avg_dlogd,
                                    nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd,
                                    nb_samples_psd_data_smps_mass_wd_u_star_avg_dlogd,
                                    diameters_welas,diameters,diameters_smps, u_star_law, path_folder, name):

    psd_welas_wd_u_star_avg_dlogd = copy.deepcopy(psd_welas_wd_u_star_avg_dlog)
    se_psd_welas_wd_u_star_avg_dlogd = copy.deepcopy(se_psd_welas_wd_u_star_avg_dlog)
    psd_dataframe_lower_wd_u_star_avg_dlogd = copy.deepcopy(psd_dataframe_lower_wd_u_star_avg_dlog)
    se_psd_dataframe_lower_wd_u_star_avg_dlogd = copy.deepcopy(se_psd_dataframe_lower_wd_u_star_avg_dlog)
    psd_data_smps_wd_u_star_avg_dlogd = copy.deepcopy(psd_data_smps_wd_u_star_avg_dlog)
    se_psd_data_smps_wd_u_star_avg_dlogd = copy.deepcopy(se_psd_data_smps_wd_u_star_avg_dlog)

    psd_welas_mass_wd_u_star_avg_dlogd = copy.deepcopy(psd_welas_mass_wd_u_star_avg_dlog)
    se_psd_welas_mass_wd_u_star_avg_dlogd = copy.deepcopy(se_psd_welas_mass_wd_u_star_avg_dlog)
    psd_dataframe_lower_mass_wd_u_star_avg_dlogd = copy.deepcopy(psd_dataframe_lower_mass_wd_u_star_avg_dlog)
    se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd = copy.deepcopy(se_psd_dataframe_lower_mass_wd_u_star_avg_dlog)
    psd_data_smps_mass_wd_u_star_avg_dlogd = copy.deepcopy(psd_data_smps_mass_wd_u_star_avg_dlog)
    se_psd_data_smps_mass_wd_u_star_avg_dlogd = copy.deepcopy(se_psd_data_smps_mass_wd_u_star_avg_dlog)

    r=11
    #r=3
    psd_data_smps_wd_u_star_avg_dlogd[1].iloc[:, r:] = np.nan
    se_psd_data_smps_wd_u_star_avg_dlogd[1].iloc[:, r:] = np.nan

    psd_data_smps_mass_wd_u_star_avg_dlogd[1].iloc[:, r:] = np.nan
    se_psd_data_smps_mass_wd_u_star_avg_dlogd[1].iloc[:, r:] = np.nan

    n=3
    #n=1
    psd_welas_wd_u_star_avg_dlogd[1].iloc[:, 0:n] = np.nan
    se_psd_welas_wd_u_star_avg_dlogd[1].iloc[:, 0:n] = np.nan

    psd_welas_mass_wd_u_star_avg_dlogd[1].iloc[:, 0:n] = np.nan
    se_psd_welas_mass_wd_u_star_avg_dlogd[1].iloc[:, 0:n] = np.nan

    labels_u_star_intervals = np.sort(u_star_law.intervals.unique())
    labels_u_star_intervals = labels_u_star_intervals[0:-1]


    lab_var_left = 'dN/dln$\mathregular{D_i}$ (# m⁻³)'
    colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
                  'black']
    lab_var_right=  'dM/dln$\mathregular{D_i}$ (μgm⁻³)'

    fig, ((ax1, ax2)) = plt.subplots(1, 2)
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd[1].shape[0]):
        #plot welas in nb
        ax1.plot(diameters_welas.diam_mean, psd_welas_wd_u_star_avg_dlogd[1].iloc[j, :],linestyle='dotted',linewidth=3,
         markersize=14, color=colors_lab[j])
        ax1.fill_between(diameters_welas.diam_mean, psd_welas_wd_u_star_avg_dlogd[1].iloc[j, :],
                 psd_welas_wd_u_star_avg_dlogd[1].iloc[j, :] +
                 se_psd_welas_wd_u_star_avg_dlogd[1].iloc[j, :], alpha=0.3,
                 facecolor=colors_lab[j])
        ax1.fill_between(diameters_welas.diam_mean, psd_welas_wd_u_star_avg_dlogd[1].iloc[j, :],
                 psd_welas_wd_u_star_avg_dlogd[1].iloc[j, :] -
                 se_psd_welas_wd_u_star_avg_dlogd[1].iloc[j, :],
                 where=((psd_welas_wd_u_star_avg_dlogd[1].iloc[j, :] -
                         se_psd_welas_wd_u_star_avg_dlogd[1].iloc[j, :]) > 0), alpha=0.3,
                 facecolor=colors_lab[j])
        #plot fidas in nb
        ax1.plot(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[1].iloc[j, :],linewidth=3,
         markersize=14, color=colors_lab[j], label='data')
        ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[1].iloc[j, :],
                 psd_dataframe_lower_wd_u_star_avg_dlogd[1].iloc[j, :] +
                 se_psd_dataframe_lower_wd_u_star_avg_dlogd[1].iloc[j, :], alpha=0.3,
                 facecolor=colors_lab[j])
        ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[1].iloc[j, :],
                 psd_dataframe_lower_wd_u_star_avg_dlogd[1].iloc[j, :] -
                 se_psd_dataframe_lower_wd_u_star_avg_dlogd[1].iloc[j, :],
                 where=((psd_dataframe_lower_wd_u_star_avg_dlogd[1].iloc[j, :] -
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd[1].iloc[j, :]) > 0), alpha=0.3,
                 facecolor=colors_lab[j])
        handles, labels = ax1.get_legend_handles_labels()
        # plot smps in nb
        ax1.plot(diameters_smps.diam_mean, psd_data_smps_wd_u_star_avg_dlogd[1].iloc[j, :],linewidth=3,
             markersize=14, color=colors_lab[j])
        ax1.fill_between(diameters_smps.diam_mean, psd_data_smps_wd_u_star_avg_dlogd[1].iloc[j, :],
                     psd_data_smps_wd_u_star_avg_dlogd[1].iloc[j, :] +
                     se_psd_data_smps_wd_u_star_avg_dlogd[1].iloc[j, :], alpha=0.3,
                     facecolor=colors_lab[j])
        ax1.fill_between(diameters_smps.diam_mean, psd_data_smps_wd_u_star_avg_dlogd[1].iloc[j, :],
                     psd_data_smps_wd_u_star_avg_dlogd[1].iloc[j, :] -
                     se_psd_data_smps_wd_u_star_avg_dlogd[1].iloc[j, :],
                     where=((psd_data_smps_wd_u_star_avg_dlogd[1].iloc[j, :] -
                             se_psd_data_smps_wd_u_star_avg_dlogd[1].iloc[j, :]) > 0), alpha=0.3,
                     facecolor=colors_lab[j])
    # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] - se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] + se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], alpha=0.3, facecolor=colors_lab[j])
    labs_int = []
    for s, ind in enumerate(labels_u_star_intervals):
        labs_int.append(labels_u_star_intervals[s] + ',' + str(
            nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd[1].iloc[s, 0]))
    labs_int_reg = labs_int
    loc_legend1 = 'lower left'
    box1 = (0.05, 0.1)
    ncol = 2
    legend1 = ax1.legend(handles, labs_int_reg,
                 title=' Friction velocity (ms⁻¹), nb samples',
                 title_fontsize=17, framealpha=1, frameon=True, fontsize=16, markerscale=1,
                 handletextpad=0.05, columnspacing=0.3, loc=loc_legend1, bbox_to_anchor=box1, ncol=ncol)

    # ax1.axvline(x=mean_log_diam[t], color='darkred',linestyle='dashed',linewidth=4, zorder=0)
    #ax1.axvline(x=mean_log_diam[lower_limit_PSD_bin], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
    ax1.set_ylabel(lab_var_left, fontsize=22)
    #ax1.set_ylim(ymin_top, ymax_top)
    ax1.set_ylim(10**2, 1*10**9)
    ax1.set_xlim(0.01, 43)  # (0.01,43)
    plt.rc('ytick', labelsize=20)
    plt.rc('xtick', labelsize=20)
    ax1.grid(b=True, which='major', color='k', linestyle='-')
    ax1.grid(b=True, which='minor', color='grey', linestyle='--')
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    # ax1.title.set_text(titles_subplots[i])
    #ax1.set_title(titles_subplots[i], fontsize=22)
    ax1.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=22)

    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd[1].shape[0]):
        #plot welas in mass
        ax2.plot(diameters_welas.diam_mean, psd_welas_mass_wd_u_star_avg_dlogd[1].iloc[j, :],linestyle='dotted',linewidth=3,
         markersize=14, color=colors_lab[j])
        ax2.fill_between(diameters_welas.diam_mean, psd_welas_mass_wd_u_star_avg_dlogd[1].iloc[j, :],
                 psd_welas_mass_wd_u_star_avg_dlogd[1].iloc[j, :] +
                 se_psd_welas_mass_wd_u_star_avg_dlogd[1].iloc[j, :], alpha=0.3,
                 facecolor=colors_lab[j])
        ax2.fill_between(diameters_welas.diam_mean, psd_welas_mass_wd_u_star_avg_dlogd[1].iloc[j, :],
                 psd_welas_mass_wd_u_star_avg_dlogd[1].iloc[j, :] -
                 se_psd_welas_mass_wd_u_star_avg_dlogd[1].iloc[j, :],
                 where=((psd_welas_mass_wd_u_star_avg_dlogd[1].iloc[j, :] -
                         se_psd_welas_mass_wd_u_star_avg_dlogd[1].iloc[j, :]) > 0), alpha=0.3,
                 facecolor=colors_lab[j])
        #plot fidas in mass
        ax2.plot(diameters.diam_mean, psd_dataframe_lower_mass_wd_u_star_avg_dlogd[1].iloc[j, :],linewidth=3,
         markersize=14, color=colors_lab[j], label='data')
        ax2.fill_between(diameters.diam_mean, psd_dataframe_lower_mass_wd_u_star_avg_dlogd[1].iloc[j, :],
                 psd_dataframe_lower_mass_wd_u_star_avg_dlogd[1].iloc[j, :] +
                 se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd[1].iloc[j, :], alpha=0.3,
                 facecolor=colors_lab[j])
        ax2.fill_between(diameters.diam_mean, psd_dataframe_lower_mass_wd_u_star_avg_dlogd[1].iloc[j, :],
                 psd_dataframe_lower_mass_wd_u_star_avg_dlogd[1].iloc[j, :] -
                 se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd[1].iloc[j, :],
                 where=((psd_dataframe_lower_mass_wd_u_star_avg_dlogd[1].iloc[j, :] -
                         se_psd_dataframe_lower_mass_wd_u_star_avg_dlogd[1].iloc[j, :]) > 0), alpha=0.3,
                 facecolor=colors_lab[j])
        handles, labels = ax2.get_legend_handles_labels()
        # plot smps in mass
        ax2.plot(diameters_smps.diam_mean, psd_data_smps_mass_wd_u_star_avg_dlogd[1].iloc[j, :],linewidth=3,
             markersize=14, color=colors_lab[j])
        ax2.fill_between(diameters_smps.diam_mean, psd_data_smps_mass_wd_u_star_avg_dlogd[1].iloc[j, :],
                     psd_data_smps_mass_wd_u_star_avg_dlogd[1].iloc[j, :] +
                     se_psd_data_smps_mass_wd_u_star_avg_dlogd[1].iloc[j, :], alpha=0.3,
                     facecolor=colors_lab[j])
        ax2.fill_between(diameters_smps.diam_mean, psd_data_smps_mass_wd_u_star_avg_dlogd[1].iloc[j, :],
                     psd_data_smps_mass_wd_u_star_avg_dlogd[1].iloc[j, :] -
                     se_psd_data_smps_mass_wd_u_star_avg_dlogd[1].iloc[j, :],
                     where=((psd_data_smps_mass_wd_u_star_avg_dlogd[1].iloc[j, :] -
                             se_psd_data_smps_mass_wd_u_star_avg_dlogd[1].iloc[j, :]) > 0), alpha=0.3,
                     facecolor=colors_lab[j])
    # ax1.fill_between(diameters.diam_mean, psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] - se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :] + se_psd_dataframe_lower_wd_u_star_avg_dlogd[i].iloc[j, :], alpha=0.3, facecolor=colors_lab[j])
    labs_int = []
    for s, ind in enumerate(labels_u_star_intervals):
        labs_int.append(labels_u_star_intervals[s] + ',' + str(
            nb_samples_psd_dataframe_lower_mass_wd_u_star_avg_dlogd[1].iloc[s, 0]))
    labs_int_reg = labs_int
    loc_legend1 = 'lower right'
    box1 = (0.92, 0.1)
    ncol = 2
    legend1 = ax2.legend(handles, labs_int_reg,
                 title=' Friction velocity (ms⁻¹), nb samples',
                 title_fontsize=17, framealpha=1, frameon=True, fontsize=16, markerscale=1,
                 handletextpad=0.05, columnspacing=0.3, loc=loc_legend1, bbox_to_anchor=box1, ncol=ncol)

    # ax1.axvline(x=mean_log_diam[t], color='darkred',linestyle='dashed',linewidth=4, zorder=0)
    #ax1.axvline(x=mean_log_diam[lower_limit_PSD_bin], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
    ax2.set_ylabel(lab_var_right, fontsize=22)
    ax2.set_ylim(10**-6, 2*10**4)
    ax2.set_xlim(0.01, 43)  # (0.01,43)
    plt.rc('ytick', labelsize=20)
    plt.rc('xtick', labelsize=20)
    ax2.grid(b=True, which='major', color='k', linestyle='-')
    ax2.grid(b=True, which='minor', color='grey', linestyle='--')
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    # ax1.title.set_text(titles_subplots[i])
    #ax1.set_title(titles_subplots[i], fontsize=22)
    ax2.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=22)

    fig.text(0.05, 0.89, '(a)', fontsize=22)
    fig.text(0.50, 0.89, '(b)', fontsize=22)
    fig.text(0.17, 0.67, 'SMPS', fontsize=22,weight="bold")
    fig.text(0.28, 0.82, 'Welas', fontsize=22, weight="bold")
    fig.text(0.40, 0.78, 'FidasL', fontsize=22,weight="bold")
    fig.text(0.56, 0.49, 'SMPS', fontsize=22,weight="bold")
    fig.text(0.66, 0.7, 'Welas', fontsize=22,weight="bold")
    fig.text(0.72, 0.82, 'FidasL', fontsize=22,weight="bold")
    fig.tight_layout()
    fig.set_size_inches(20, 10)
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=200)

###plot comparison morocco and iceland
def plot_comparison_morocco_iceland(title, lab_var_top, lab_var_bottom,
                                    psd_dataframe_lower_wd_u_star_avg_dlogd,
                                    se_psd_dataframe_lower_wd_u_star_avg_dlogd,
                                    psd_data_smps_wd_u_star_avg_dlogd,
                                    se_psd_data_smps_wd_u_star_avg_dlogd,
                                    psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
                                    se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
                                    psd_data_smps_wd_u_star_avg_dlogd_norm_lim,
                                    se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim,
                                    nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd,
                                    nb_samples_psd_data_smps_wd_u_star_avg_dlogd,
                                    diameters, diameters_smps, u_star_law,
                                    path_folder, name):
    # title can be 'Upper fidas', 'Lower fidas' or 'Diffusive flux'
    # mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
    #            np.log(diameters.diam_max) - np.log(diameters.diam_min))
    # lab='dN/dlogd (# m⁻³)' or 'Norm. dN/dlogd' or 'dM/dlogd (μgm⁻³)' or 'Norm. dM/dlogd'
    # type_events can be 'haboobs' or 'regular' or 'all'
    plt.rc('ytick', labelsize=21)
    plt.rc('xtick', labelsize=21)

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
        ymin_top = 1 * 10 ** 1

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
        ymin_top = 8 * 10 ** (-7)
        ymax_top = 8 * 10 ** (3)

    if lab_var_bottom == 'Norm. dN/dln$\mathregular{D_i}$' and (
            title == 'FidasU concentrations' or title == 'FidasL concentrations'):
        ymin_bottom = 1 * 10 ** (-3)
        ymax_bottom = 1.75
    elif lab_var_bottom == 'Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$' and title == 'Diffusive flux':
        ymin_bottom = 1 * 10 ** (-4)
        ymax_bottom = 0.9
    elif lab_var_bottom == 'Norm. d|$\mathregular{F_{dep.n.}}$|/dln$\mathregular{D_i}$' and title == 'Dry deposition flux':
        ymin_bottom = 10 ** (-2)
        ymax_bottom = 1.1
    elif lab_var_bottom == 'Norm. dM/dln$\mathregular{D_i}$' and (
            title == 'FidasU concentrations' or title == 'FidasL concentrations'):
        ymin_bottom = 3 * 10 ** (-3)
        ymax_bottom = 1.2
    elif lab_var_bottom == 'Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$' and title == 'Diffusive flux':
        ymin_bottom = 1 * 10 ** (-4)
        ymax_bottom = 1.7
    elif lab_var_bottom == 'Norm. d|$\mathregular{F_{dep.m.}}$|/dln$\mathregular{D_i}$' and title == 'Dry deposition flux':
        ymin_bottom = 10 ** (-6)
        ymax_bottom = 1.6

    # titles_subplots = ['Wind Dir.: (≥330º - ≤360º) & (≥0º - <150º)','Wind Dir.: (≥150º - <330º) ',]
    titles_subplots = ['Morocco', 'Iceland']

    gs_top = plt.GridSpec(3, 2, hspace=0.06, wspace=0.3, height_ratios=[1.3, 0.2, 1.3])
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
    ax1 = all_axes[0]  # left panel Morocco
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd.shape[0]):
        ax1.plot(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                 markersize=17, color=colors_lab[j], label='data')
        ax1.fill_between(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:] +
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:], alpha=0.3,
                         facecolor=colors_lab[j])
        ax1.fill_between(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:] -
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                         where=((psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:]) > 0), alpha=0.3,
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
        ncol = 2
    legend1 = ax1.legend(handles, labs_int_reg,
                         title='u$_{*}$ (ms⁻¹), Nb. samples',
                         title_fontsize=17, framealpha=1, frameon=True, fontsize=17, markerscale=1,
                         handlelength=1, handletextpad=0.1, columnspacing=0.3, borderaxespad=0.05, loc=loc_legend1,
                         bbox_to_anchor=box1, ncol=ncol)
    leg_lines = legend1.get_lines()
    # change the line width for the legend
    for line in legend1.get_lines():
        line.set_linewidth(4.0)
    # if title=='Diffusive flux':
    # ax1.axvline(x=diameters.diam_mean[2], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)

    ax2 = all_axes[1]  # right panel Iceland
    i = 1  # This is to only plot the wind sector from western
    for j in range(psd_data_smps_wd_u_star_avg_dlogd[1].shape[0]):
        ax2.plot(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                 markersize=17, color=colors_lab[j], label='data')
        ax2.fill_between(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2] +
                         se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2], alpha=0.3,
                         facecolor=colors_lab[j])
        ax2.fill_between(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2] -
                         se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                         where=((psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2] -
                                 se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2]) > 0), alpha=0.3,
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
        ncol = 2
    legend2 = ax2.legend(handles2, labs_int_reg,
                         title='u$_{*}$ (ms⁻¹), Nb. samples',
                         title_fontsize=17, framealpha=1, frameon=True, fontsize=17, markerscale=1,
                         handlelength=1, handletextpad=0.1, columnspacing=0.3, borderaxespad=0.05, loc=loc_legend1,
                         bbox_to_anchor=box1, ncol=ncol)
    leg_lines = legend2.get_lines()
    # change the line width for the legend
    for line in legend2.get_lines():
        line.set_linewidth(4.0)
    # if title=='Diffusive flux':
    # ax2.axvline(x=diameters_smps.diam_mean[2], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
    # ax2.axvline(x=diameters_smps.diam_mean[13], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)

    # Bottom subplots
    ax3 = all_axes[2]  # left panel Morocco
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.shape[0]):
        ax3.plot(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:],
                 markersize=17, color=colors_lab[j])
        ax3.fill_between(diameters.diam_mean.iloc[2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:] +
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:], alpha=0.3,
                         facecolor=colors_lab[j])
        ax3.fill_between(diameters.diam_mean.iloc[2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:] -
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:], where=((
                                                                                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[
                                                                                                         j,
                                                                                                         2:] -
                                                                                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[
                                                                                                         j,
                                                                                                         2:]) > 0),
                         alpha=0.3, facecolor=colors_lab[j])
    if title == 'Diffusive flux':
        ax3.axvline(x=diameters.diam_mean[4], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        ax3.axvline(x=diameters.diam_mean[14], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
    i = 1
    ax4 = all_axes[3]  # Right panel Iceland
    for j in range(psd_data_smps_wd_u_star_avg_dlogd_norm_lim[1].shape[0]):
        ax4.plot(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2],
                 markersize=14, color=colors_lab[j])
        ax4.fill_between(diameters_smps.diam_mean.iloc[1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2] +
                         se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2], alpha=0.3,
                         facecolor=colors_lab[j])
        ax4.fill_between(diameters_smps.diam_mean.iloc[1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2] -
                         se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2], where=((
                                                                                                        psd_data_smps_wd_u_star_avg_dlogd_norm_lim[
                                                                                                            i].iloc[
                                                                                                        j, 1:-2] -
                                                                                                        se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[
                                                                                                            i].iloc[
                                                                                                        j, 1:-2]) > 0),
                         alpha=0.3, facecolor=colors_lab[j])
    for s, ax in enumerate(all_axes):
        if s < 2:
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
        ax.set_xlim(0.18, 43)  # (0.01,43)
        plt.rc('ytick', labelsize=21)
        plt.rc('xtick', labelsize=21)
        ax.grid(b=True, which='major', color='k', linestyle='-')
        ax.grid(b=True, which='minor', color='grey', linestyle='--')
        # ax1.title.set_text(titles_subplots[i])
        # ax1.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=22)
    if title == 'Diffusive flux':
        ax4.axvline(x=diameters_smps.diam_mean[1], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        ax4.axvline(x=diameters_smps.diam_mean[11], color='darkred', linestyle='dashed', linewidth=4, zorder=0)

    # Extra subplots
    ax5 = extra_axes[0]
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.shape[0]):
        ax5.plot(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:],
                 markersize=17, color=colors_lab[j])
        ax5.fill_between(diameters.diam_mean.iloc[2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:] +
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:], alpha=0.3,
                         facecolor=colors_lab[j])
        ax5.fill_between(diameters.diam_mean.iloc[2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:] -
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:], where=((
                                                                                                                   psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[
                                                                                                                   j,
                                                                                                                   2:] -
                                                                                                                   se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[
                                                                                                                   j,
                                                                                                                   2:]) > 0),
                         alpha=0.3, facecolor=colors_lab[j])

    ax6 = extra_axes[1] #Right panel Iceland
    for j in range(psd_data_smps_wd_u_star_avg_dlogd_norm_lim[1].shape[0]):
        ax6.plot(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2],
                 markersize=17, color=colors_lab[j])
        ax6.fill_between(diameters_smps.diam_mean.iloc[1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2] +
                         se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2], alpha=0.3,
                         facecolor=colors_lab[j])
        ax6.fill_between(diameters_smps.diam_mean.iloc[1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2] -
                         se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2], where=((
                                                                                                             psd_data_smps_wd_u_star_avg_dlogd_norm_lim[
                                                                                                                 i].iloc[
                                                                                                             j, 1:-2] -
                                                                                                             se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[
                                                                                                                 i].iloc[
                                                                                                             j, 1:-2]) > 0),
                         alpha=0.3, facecolor=colors_lab[j])
        ax6.grid(b=True, which='major', color='k', linestyle='-')
    for s, ax10 in enumerate(extra_axes):
        ax10.set_ylim(ymin_bottom, ymax_bottom)
        ax10.set_xlim(0.18, 43)  # (0.01,43)
        plt.rc('ytick', labelsize=21)
        plt.rc('xtick', labelsize=21)
        ax10.set_xscale('log')
        ax10.set_yscale('log')
        y_minor = mticker.LogLocator(base=10.0, subs=np.arange(1.0, 10.0) * 0.1, numticks=10)
        ax10.yaxis.set_minor_locator(y_minor)
        ax10.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax10.xaxis.set_minor_locator(y_minor)
        ax10.xaxis.set_minor_formatter(mticker.NullFormatter())
        log_locator_major = mticker.LogLocator(base=10.0, numticks=2)
        ax10.yaxis.set_major_locator(log_locator_major)
        # Set major locator for x-axis with base 10
        ax10.xaxis.set_major_locator(mticker.LogLocator(base=10.0))
        ax10.grid(b=True, which='major', color='k', linestyle='-')
        ax10.grid(b=True, which='minor', color='grey', linestyle='--')
        ax10.axvline(x=diameters_smps.diam_mean[1], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        ax10.axvline(x=diameters_smps.diam_mean[11], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        # ax1.title.set_text(titles_subplots[i])

    fig.text(0.074, 0.89, '(a)', fontsize=26)
    fig.text(0.515, 0.89, '(b)', fontsize=26)
    fig.text(0.074, 0.472, '(c)', fontsize=26)
    fig.text(0.515, 0.472, '(d)', fontsize=26)
    if title == 'Diffusive flux' and lab_var_top == 'd$\mathregular{F_n}$/dln$\mathregular{D_i}$ (# m⁻²s⁻¹)':
        title = 'Number diffusive flux'
    elif title == 'Diffusive flux' and lab_var_top == 'd$\mathregular{F_m}$/dln$\mathregular{D_i}$ (μgm⁻²s⁻¹)':
        title = 'Mass diffusive flux'
    fig.suptitle(title, fontsize=29, y=0.95)
    fig.tight_layout()
    fig.set_size_inches(14, 13)
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=200)

# Helper function to set up the axes with grid and minor ticks
def setup_axis(ax):
    ax.xaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax.xaxis.grid(which='major', color='black', linestyle='solid')
    ax.yaxis.grid(which='minor', color='gray', linestyle='dashed')
    ax.yaxis.grid(which='major', color='black', linestyle='solid')
    ax.minorticks_on()


def plot_PSD_soil_Morocco_Iceland(diameters, surf_vol_fract, sed_vol_fract, ripple_vol_fract, surf_wet_mean_nb, surf_dry_mean_nb,
             sed_wet_mean_nb, sed_dry_mean_nb, ripple_wet_mean_nb, ripple_dry_mean_nb, paved_sed_vol_fract,
             sed_vol_fract_m, sand_vol_fract,paved_sed_wet_mean_nb,paved_sed_dry_mean_nb,
             sed_wet_mean_nb_m, sed_dry_mean_nb_m,sand_wet_mean_nb, sand_dry_mean_nb,dlnd,path_folder,name_file,type_plot_nb):
    plt.rc('ytick', labelsize=14)
    plt.rc('xtick', labelsize=14)
    #type_plot_nb can be 'whole_range', 'common_size' or 'intersection' it refers to how we want to represent the number soil PSD
    fig, axs = plt.subplots(2, 2, figsize=(15, 10))
    plt.subplots_adjust(hspace=0.3)  # Ajusta el espacio vertical entre subplots

    # Soil volume whole range
    # Soil volume whole range Iceland
    axs[0, 0].plot(diameters.diam_mean, ((surf_vol_fract['mean_surf_vol_frac_wet'][0]) / 100) / dlnd,
                   label='Mean wet PSD top of sed.', color='black', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    axs[0, 0].plot(diameters.diam_mean, ((surf_vol_fract['mean_surf_vol_frac_dry'][0]) / 100) / dlnd,
                   label='Mean dry PSD top of sed.', color='black', linestyle='solid', lw=4)
    axs[0, 0].plot(diameters.diam_mean, ((sed_vol_fract['mean_sed_vol_frac_wet'][0]) / 100) / dlnd,
                   label='Mean wet PSD sediment', color='#D55E00', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    axs[0, 0].plot(diameters.diam_mean, ((sed_vol_fract['mean_sed_vol_frac_dry'][0]) / 100) / dlnd,
                   label='Mean dry PSD sediment', color='#D55E00', linestyle='solid', lw=4)
    axs[0, 0].plot(diameters.diam_mean, ((ripple_vol_fract['mean_ripple_vol_frac_wet'][0]) / 100) / dlnd,
                   label='Mean wet PSD ripple', color='#0072B2', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    axs[0, 0].plot(diameters.diam_mean, ((ripple_vol_fract['mean_ripple_vol_frac_dry'][0]) / 100) / dlnd,
                   label='Mean dry PSD ripple', color='#0072B2', linestyle='solid', lw=4)
    axs[0, 0].set_xscale('log')
    setup_axis(axs[0, 0])
    axs[0, 0].set_ylim(0, 0.7)
    axs[0, 0].set_xlim(0.01,4000)
    axs[0, 0].set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
    axs[0, 0].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[0, 0].xaxis.set_minor_formatter(NullFormatter())
    axs[0, 0].set_xlabel('Mean diameter (µm)', fontsize=14)
    axs[0, 0].set_ylabel('Norm. dV/dlnD', fontsize=14)
    # We add a rectangle
    rect1 = Rectangle((10 ** -1, 0), 10 ** 0 - 10 ** -1, 0.05, linewidth=2, edgecolor='red', facecolor='none')
    axs[0, 0].add_patch(rect1)
    # Create a second axis
    ax5_pp = axs[0, 0].inset_axes([0.12, 0.52, 0.37, 0.44])  # Definir una posición para el segundo eje
    for spine in ax5_pp.spines.values():
        spine.set_edgecolor('red')
        spine.set_linewidth(2)
    ax5_pp.plot(diameters.diam_mean, ((surf_vol_fract['mean_surf_vol_frac_wet'][0]) / 100) / dlnd,
                label='Mean wet PSD top of sed.', color='black', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    ax5_pp.plot(diameters.diam_mean, ((surf_vol_fract['mean_surf_vol_frac_dry'][0]) / 100) / dlnd,
                label='Mean dry PSD top of sed.', color='black', linestyle='solid', lw=4)
    ax5_pp.plot(diameters.diam_mean, ((sed_vol_fract['mean_sed_vol_frac_wet'][0]) / 100) / dlnd,
                label='Mean wet PSD sediment', color='#D55E00', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    ax5_pp.plot(diameters.diam_mean, ((sed_vol_fract['mean_sed_vol_frac_dry'][0]) / 100) / dlnd,
                label='Mean dry PSD sediment', color='#D55E00', linestyle='solid', lw=4)
    ax5_pp.plot(diameters.diam_mean, ((ripple_vol_fract['mean_ripple_vol_frac_wet'][0]) / 100) / dlnd,
                label='Mean wet PSD ripple', color='#0072B2', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    ax5_pp.plot(diameters.diam_mean, ((ripple_vol_fract['mean_ripple_vol_frac_dry'][0]) / 100) / dlnd,
                label='Mean dry PSD ripple', color='#0072B2', linestyle='solid', lw=4)
    ax5_pp.set_xscale('log')
    setup_axis(ax5_pp)
    ax5_pp.set_ylim(0, 0.05)
    ax5_pp.set_xlim(0.01, 4000)
    ax5_pp.set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
    ax5_pp.set_xlim(10 ** -1, 10 ** 0)

    ax5_pp.xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    ax5_pp.xaxis.set_minor_formatter(NullFormatter())
    # Adjust y-axis label position for ax2_pp
    ax5_pp.tick_params(axis='y', which='both', pad=0.1)
    ax5_pp.tick_params(axis='x', which='both', pad=0.1)
    # Desactivate lines of minorticks
    # ax5_pp.grid(which='minor', axis='x', linestyle=':', linewidth=0)  # No dibujar la línea
    ax5_pp.grid(which='minor', axis='y', linestyle=':', linewidth=0)  # No dibujar la línea

    con1 = ConnectionPatch(xyA=(10 ** -1, 0.05), xyB=(0, 0), coordsA="data", coordsB="axes fraction",
                           axesA=axs[0, 0], axesB=ax5_pp, color="red", linewidth=2)
    axs[0, 0].add_artist(con1)
    con2 = ConnectionPatch(xyA=(10 ** 0, 0.05), xyB=(1, 0), coordsA="data", coordsB="axes fraction",
                           axesA=axs[0, 0], axesB=ax5_pp, color="red", linewidth=2)
    axs[0, 0].add_artist(con2)

    # Soil number whole range Iceland
    if type_plot_nb=='whole_range':
        axs[0, 1].plot(diameters.diam_mean, (surf_wet_mean_nb/surf_wet_mean_nb.sum())/dlnd,
                       label='Mean wet PSD top of sed.', color='black', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
        axs[0, 1].plot(diameters.diam_mean, (surf_dry_mean_nb/surf_dry_mean_nb.sum())/dlnd, label='Mean dry PSD top of sed.', color='black',
                                      linestyle='solid', lw=4)
        axs[0, 1].plot(diameters.diam_mean, (sed_wet_mean_nb/sed_wet_mean_nb.sum())/dlnd,
                                      label='Mean wet PSD sediment', color='#D55E00', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
        axs[0, 1].plot(diameters.diam_mean, (sed_dry_mean_nb/sed_dry_mean_nb.sum())/dlnd, label='Mean dry PSD sediment', color='#D55E00',
                                      linestyle='solid', lw=4)
        axs[0, 1].plot(diameters.diam_mean, (ripple_wet_mean_nb/ripple_wet_mean_nb.sum())/dlnd,
                                      label='Mean wet PSD ripple', color='#0072B2', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
        axs[0, 1].plot(diameters.diam_mean, (ripple_dry_mean_nb/ripple_dry_mean_nb.sum())/dlnd, label='Mean dry PSD ripple', color='#0072B2',
                                      linestyle='solid', lw=4)
    elif type_plot_nb=='common_size':
        axs[0, 1].plot(diameters.diam_mean[25:], ((surf_wet_mean_nb/(((surf_vol_fract['mean_surf_vol_frac_wet'][0]/100)* 6 / (math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3)))[25:].sum()))/dlnd)[25:],
                       label='Mean wet PSD top of sed.', color='black', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
        axs[0, 1].plot(diameters.diam_mean[25:], ((surf_dry_mean_nb / (((surf_vol_fract['mean_surf_vol_frac_dry'][
                                                                                 0] / 100) * 6 / (math.pi * (
                        (diameters.diam_mean * pow(10, -6)) ** 3)))[25:].sum())) / dlnd)[25:],
                           label='Mean dry PSD top of sed.', color='black',
                           linestyle='solid', lw=4)
        axs[0, 1].plot(diameters.diam_mean[25:], ((sed_wet_mean_nb / (((sed_vol_fract['mean_sed_vol_frac_wet'][
                                                                            0] / 100) * 6 / (math.pi * (
                    (diameters.diam_mean * pow(10, -6)) ** 3)))[25:].sum())) / dlnd)[25:],
                                      label='Mean wet PSD sediment', color='#D55E00', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
        axs[0, 1].plot(diameters.diam_mean[25:], ((sed_dry_mean_nb / (((sed_vol_fract['mean_sed_vol_frac_dry'][
                                                                            0] / 100) * 6 / (math.pi * (
                    (diameters.diam_mean * pow(10, -6)) ** 3)))[25:].sum())) / dlnd)[25:],
                                      label='Mean dry PSD sediment', color='#D55E00',linestyle='solid', lw=4)
        axs[0, 1].plot(diameters.diam_mean[52:], ((ripple_wet_mean_nb / (((ripple_vol_fract['mean_ripple_vol_frac_wet'][
                                                                               0] / 100) * 6 / (math.pi * (
                    (diameters.diam_mean * pow(10, -6)) ** 3)))[52:].sum())) / dlnd)[52:],
                       label='Mean wet PSD ripple', color='#0072B2', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)

        axs[0, 1].plot(diameters.diam_mean[52:], ((ripple_dry_mean_nb / (((ripple_vol_fract['mean_ripple_vol_frac_dry'][
                                                                               0] / 100) * 6 / (math.pi * (
                    (diameters.diam_mean * pow(10, -6)) ** 3)))[52:].sum())) / dlnd)[52:],
                       label='Mean dry PSD ripple', color='#0072B2', linestyle='solid', lw=4)
    elif type_plot_nb=='intersection':
        axs[0, 1].plot(diameters.diam_mean[27:], ((surf_wet_mean_nb/(((surf_vol_fract['mean_surf_vol_frac_wet'][0]/100)* 6 / (math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3)))[27:].sum()))/dlnd)[27:],
                       label='Mean wet PSD top of sed.', color='black', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
        axs[0, 1].plot(diameters.diam_mean[27:], ((surf_dry_mean_nb / (((surf_vol_fract['mean_surf_vol_frac_dry'][
                                                                             0] / 100) * 6 / (math.pi * (
                    (diameters.diam_mean * pow(10, -6)) ** 3)))[27:].sum())) / dlnd)[27:],
                       label='Mean dry PSD top of sed.', color='black',
                       linestyle='solid', lw=4)
        axs[0, 1].plot(diameters.diam_mean[26:], ((sed_wet_mean_nb/(((sed_vol_fract['mean_sed_vol_frac_wet'][0]/100)* 6 / (math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3)))[26:].sum()))/dlnd)[26:],
                       label='Mean wet PSD sediment', color='#D55E00', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
        axs[0, 1].plot(diameters.diam_mean[26:], ((sed_dry_mean_nb/(((sed_vol_fract['mean_sed_vol_frac_dry'][0]/100)* 6 / (math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3)))[26:].sum()))/dlnd)[26:],
                       label='Mean dry PSD sediment', color='#D55E00',linestyle='solid', lw=4)
        axs[0, 1].plot(diameters.diam_mean[52:], ((ripple_wet_mean_nb/(((ripple_vol_fract['mean_ripple_vol_frac_wet'][0]/100)* 6 / (math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3)))[52:].sum()))/dlnd)[52:],
                       label='Mean wet PSD ripple', color='#0072B2', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
        axs[0, 1].plot(diameters.diam_mean[52:], ((ripple_dry_mean_nb/(((ripple_vol_fract['mean_ripple_vol_frac_dry'][0]/100)* 6 / (math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3)))[52:].sum()))/dlnd)[52:],
                       label='Mean dry PSD ripple', color='#0072B2',linestyle='solid', lw=4)
    axs[0, 1].set_xscale('log')
    setup_axis(axs[0, 1])
    axs[0, 1].set_xlim(0.01, 4000)
    axs[0, 1].set_ylim(0, 1.75)
    axs[0, 1].set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
    axs[0, 1].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[0, 1].xaxis.set_minor_formatter(NullFormatter())
    axs[0, 1].set_xlabel('Mean diameter (µm)', fontsize=14)
    axs[0, 1].set_ylabel('Norm. dN/dlnD', fontsize=14)

    axs[0, 1].legend(loc='upper right', fontsize=10, columnspacing=2, handlelength=3, handletextpad=0.6,
                     labelspacing=0.4, bbox_to_anchor=(1.012, 1.019))
    # Soil volume whole range Morocco
    axs[1, 0].plot(diameters.diam_mean, ((paved_sed_vol_fract['mean_paved_sed_vol_frac_wet'][0]) / 100) / dlnd,
                   label='Mean wet PSD paved sed.', color='black', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    axs[1, 0].plot(diameters.diam_mean, ((paved_sed_vol_fract['mean_paved_sed_vol_frac_dry'][0]) / 100) / dlnd,
                   label='Mean dry PSD paved sed.', color='black', linestyle='solid', lw=4)
    axs[1, 0].plot(diameters.diam_mean, ((sed_vol_fract_m['mean_sed_vol_frac_wet'][0]) / 100) / dlnd,
                   label='Mean wet PSD sediment', color='#D55E00', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    axs[1, 0].plot(diameters.diam_mean, ((sed_vol_fract_m['mean_sed_vol_frac_dry'][0]) / 100) / dlnd,
                   label='Mean dry PSD sediment', color='#D55E00', linestyle='solid', lw=4)
    # axs[1,0].plot(diameters.diam_mean, ((crust_vol_fract['mean_crust_vol_frac_wet'][0])/100)/dlnd,label='Mean wet PSD crust', color='#D55E00', linestyle=(0,(3,1,1,1,1,1)), lw=4)
    # axs[1,0].plot(diameters.diam_mean, ((crust_vol_fract['mean_crust_vol_frac_dry'][0])/100)/dlnd,label='Mean dry PSD crust',color='#D55E00',linestyle='solid',lw=4)
    axs[1, 0].plot(diameters.diam_mean, ((sand_vol_fract['mean_sand_vol_frac_wet'][0]) / 100) / dlnd,
                   label='Mean wet PSD sand dune', color='#0072B2', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    axs[1, 0].plot(diameters.diam_mean, ((sand_vol_fract['mean_sand_vol_frac_dry'][0]) / 100) / dlnd,
                   label='Mean dry PSD sand dune', color='#0072B2', linestyle='solid', lw=4)
    axs[1, 0].set_xscale('log')
    setup_axis(axs[1, 0])
    axs[1, 0].set_ylim(0, 0.7)
    axs[1, 0].set_xlim(0.01, 4000)
    axs[1, 0].set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
    axs[1, 0].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[1, 0].xaxis.set_minor_formatter(NullFormatter())
    axs[1, 0].set_xlabel('Mean diameter (µm)', fontsize=14)
    axs[1, 0].set_ylabel('Norm. dV/dlnD', fontsize=14)
    # we add a rectangle
    rect2 = Rectangle((10 ** -1, 0), 10 ** 0 - 10 ** -1, 0.1, linewidth=2, edgecolor='red', facecolor='none')
    axs[1, 0].add_patch(rect2)
    # Create a second axis
    ax2_pp = axs[1, 0].inset_axes([0.12, 0.52, 0.37, 0.44])  # Definir una posición para el segundo eje
    for spine in ax2_pp.spines.values():
        spine.set_edgecolor('red')
        spine.set_linewidth(2)
    ax2_pp.plot(diameters.diam_mean, ((paved_sed_vol_fract['mean_paved_sed_vol_frac_wet'][0]) / 100) / dlnd,
                label='Mean wet PSD paved sed.', color='black', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    ax2_pp.plot(diameters.diam_mean, ((paved_sed_vol_fract['mean_paved_sed_vol_frac_dry'][0]) / 100) / dlnd,
                label='Mean dry PSD paved sed.', color='black', linestyle='solid', lw=4)
    ax2_pp.plot(diameters.diam_mean, ((sed_vol_fract_m['mean_sed_vol_frac_wet'][0]) / 100) / dlnd,
                label='Mean wet PSD sediment', color='#D55E00', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    ax2_pp.plot(diameters.diam_mean, ((sed_vol_fract_m['mean_sed_vol_frac_dry'][0]) / 100) / dlnd,
                label='Mean dry PSD sediment', color='#D55E00', linestyle='solid', lw=4)
    # axs[1,0].plot(diameters.diam_mean, ((crust_vol_fract['mean_crust_vol_frac_wet'][0])/100)/dlnd,label='Mean wet PSD crust', color='#D55E00', linestyle=(0,(3,1,1,1,1,1)), lw=4)
    # axs[1,0].plot(diameters.diam_mean, ((crust_vol_fract['mean_crust_vol_frac_dry'][0])/100)/dlnd,label='Mean dry PSD crust',color='#D55E00',linestyle='solid',lw=4)
    ax2_pp.plot(diameters.diam_mean, ((sand_vol_fract['mean_sand_vol_frac_wet'][0]) / 100) / dlnd,
                label='Mean wet PSD sand dune', color='#0072B2', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    ax2_pp.plot(diameters.diam_mean, ((sand_vol_fract['mean_sand_vol_frac_dry'][0]) / 100) / dlnd,
                label='Mean dry PSD sand dune', color='#0072B2', linestyle='solid', lw=4)
    ax2_pp.set_xscale('log')
    setup_axis(ax2_pp)
    ax2_pp.set_ylim(0, 0.1)
    ax2_pp.set_xlim(0.01, 4000)
    ax2_pp.set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
    ax2_pp.set_xlim(10 ** -1, 10 ** 0)

    ax2_pp.xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    ax2_pp.xaxis.set_minor_formatter(NullFormatter())
    # Adjust y-axis label position for ax2_pp
    ax2_pp.tick_params(axis='y', which='both', pad=0.1)
    ax2_pp.tick_params(axis='x', which='both', pad=0.1)
    # Desactivate lines of minorticks
    # ax2_pp.grid(which='minor', axis='x', linestyle=':', linewidth=0)  # No dibujar la línea
    ax2_pp.grid(which='minor', axis='y', linestyle=':', linewidth=0)  # No dibujar la línea

    # Coordinates of the rectangle corners
    rect_corner1 = (10 ** -1, 0.1)
    rect_corner2 = (10 ** 0, 0.1)

    # Get the lower left and lower right corners of the inset axis
    ll_corner_inset = ax2_pp.transAxes.transform((0, 0))
    lr_corner_inset = ax2_pp.transAxes.transform((1, 0))

    # Transform inset axis coordinates to data coordinates of the main axis
    ll_corner_inset_data = axs[1, 0].transData.inverted().transform(ll_corner_inset)
    lr_corner_inset_data = axs[1, 0].transData.inverted().transform(lr_corner_inset)

    # Draw lines
    axs[1, 0].annotate('', xy=ll_corner_inset_data, xytext=rect_corner1,
                       arrowprops=dict(arrowstyle='-', color='red', lw=2))
    axs[1, 0].annotate('', xy=lr_corner_inset_data, xytext=rect_corner2,
                       arrowprops=dict(arrowstyle='-', color='red', lw=2))

    # Soil number whole range Morocco
    if type_plot_nb=='whole_range':
        axs[1, 1].plot(diameters.diam_mean, (paved_sed_wet_mean_nb/paved_sed_wet_mean_nb.sum())/dlnd, label='Mean wet PSD paved sed.', color='black',
                       linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
        axs[1, 1].plot(diameters.diam_mean, (paved_sed_dry_mean_nb/paved_sed_dry_mean_nb.sum())/dlnd, label='Mean dry PSD paved sed.', color='black',
                       linestyle='solid', lw=4)
        axs[1, 1].plot(diameters.diam_mean, (sed_wet_mean_nb_m/sed_wet_mean_nb_m.sum())/dlnd, label='Mean wet PSD sediment', color='#D55E00',
                       linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
        axs[1, 1].plot(diameters.diam_mean, (sed_dry_mean_nb_m/sed_dry_mean_nb_m.sum())/dlnd, label='Mean dry PSD sediment', color='#D55E00',
                       linestyle='solid', lw=4)
        axs[1, 1].plot(diameters.diam_mean, (sand_wet_mean_nb/sand_wet_mean_nb.sum())/dlnd,
                       label='Mean wet PSD sand dune', color='#0072B2', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
        axs[1, 1].plot(diameters.diam_mean, (sand_dry_mean_nb/sand_dry_mean_nb.sum())/dlnd,
                       label='Mean dry PSD sand dune', color='#0072B2', linestyle='solid', lw=4)
    elif type_plot_nb=='common_size':
        axs[1, 1].plot(diameters.diam_mean[25:], ((paved_sed_wet_mean_nb / (((paved_sed_vol_fract[
                                                                                  'mean_paved_sed_vol_frac_wet'][
                                                                                  0] / 100) * 6 / (math.pi * (
                    (diameters.diam_mean * pow(10, -6)) ** 3)))[25:].sum())) / dlnd)[25:],
                       label='Mean wet PSD paved sed.', color='black',
                       linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
        axs[1, 1].plot(diameters.diam_mean[25:], ((paved_sed_dry_mean_nb / (((paved_sed_vol_fract[
                                                                                  'mean_paved_sed_vol_frac_dry'][
                                                                                  0] / 100) * 6 / (math.pi * (
                    (diameters.diam_mean * pow(10, -6)) ** 3)))[25:].sum())) / dlnd)[25:],
                       label='Mean dry PSD paved sed.', color='black',
                       linestyle='solid', lw=4)
        axs[1, 1].plot(diameters.diam_mean[25:], ((sed_wet_mean_nb_m / (((sed_vol_fract_m['mean_sed_vol_frac_wet'][
                                                                              0] / 100) * 6 / (math.pi * (
                    (diameters.diam_mean * pow(10, -6)) ** 3)))[25:].sum())) / dlnd)[25:],
                       label='Mean wet PSD sediment', color='#D55E00',
                       linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
        axs[1, 1].plot(diameters.diam_mean[25:], ((sed_dry_mean_nb_m / (((sed_vol_fract_m['mean_sed_vol_frac_dry'][
                                                                              0] / 100) * 6 / (math.pi * (
                    (diameters.diam_mean * pow(10, -6)) ** 3)))[25:].sum())) / dlnd)[25:],
                       label='Mean dry PSD sediment', color='#D55E00',
                       linestyle='solid', lw=4)
        axs[1, 1].plot(diameters.diam_mean[43:], ((sand_wet_mean_nb / (((sand_vol_fract['mean_sand_vol_frac_wet'][
                                                                             0] / 100) * 6 / (math.pi * (
                    (diameters.diam_mean * pow(10, -6)) ** 3)))[43:].sum())) / dlnd)[43:],
                       label='Mean wet PSD sand dune', color='#0072B2', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)

        axs[1, 1].plot(diameters.diam_mean[43:], ((sand_dry_mean_nb / (((sand_vol_fract['mean_sand_vol_frac_dry'][
                                                                             0] / 100) * 6 / (math.pi * (
                    (diameters.diam_mean * pow(10, -6)) ** 3)))[43:].sum())) / dlnd)[43:],
                       label='Mean dry PSD sand dune', color='#0072B2', linestyle='solid', lw=4)
    elif type_plot_nb=='intersection':
        axs[1, 1].plot(diameters.diam_mean[28:], ((paved_sed_wet_mean_nb/(((paved_sed_vol_fract['mean_paved_sed_vol_frac_wet'][0]/100)* 6 / (math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3)))[28:].sum()))/dlnd)[28:], label='Mean wet PSD paved sed.', color='black',
                       linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
        axs[1, 1].plot(diameters.diam_mean[28:], ((paved_sed_dry_mean_nb/(((paved_sed_vol_fract['mean_paved_sed_vol_frac_dry'][0]/100)* 6 / (math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3)))[28:].sum()))/dlnd)[28:], label='Mean dry PSD paved sed.', color='black',
                       linestyle='solid', lw=4)
        axs[1, 1].plot(diameters.diam_mean[27:], ((sed_wet_mean_nb_m/(((sed_vol_fract_m['mean_sed_vol_frac_wet'][0]/100)* 6 / (math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3)))[27:].sum()))/dlnd)[27:], label='Mean wet PSD sediment', color='#D55E00',
                       linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
        axs[1, 1].plot(diameters.diam_mean[27:], ((sed_dry_mean_nb_m/(((sed_vol_fract_m['mean_sed_vol_frac_dry'][0]/100)* 6 / (math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3)))[27:].sum()))/dlnd)[27:], label='Mean dry PSD sediment', color='#D55E00',
                       linestyle='solid', lw=4)
        # axs[1,0].plot(diameters.diam_mean, ((crust_vol_fract['mean_crust_vol_frac_wet'][0])/100)/dlnd,label='Mean wet PSD crust', color='#D55E00', linestyle=(0,(3,1,1,1,1,1)), lw=4)
        # axs[1,0].plot(diameters.diam_mean, ((crust_vol_fract['mean_crust_vol_frac_dry'][0])/100)/dlnd,label='Mean dry PSD crust',color='#D55E00',linestyle='solid',lw=4)
        axs[1, 1].plot(diameters.diam_mean[43:], ((sand_wet_mean_nb/(((sand_vol_fract['mean_sand_vol_frac_wet'][0]/100)* 6 / (math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3)))[43:].sum()))/dlnd)[43:],
                   label='Mean wet PSD sand dune', color='#0072B2', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
        axs[1, 1].plot(diameters.diam_mean[43:], ((sand_dry_mean_nb/(((sand_vol_fract['mean_sand_vol_frac_dry'][0]/100)* 6 / (math.pi * ((diameters.diam_mean * pow(10, -6)) ** 3)))[43:].sum()))/dlnd)[43:],
                   label='Mean dry PSD sand dune', color='#0072B2', linestyle='solid', lw=4)

    axs[1, 1].set_xscale('log')
    setup_axis(axs[1, 1])
    axs[1, 1].set_ylim(0, 1.75)
    axs[1, 1].set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
    axs[1, 1].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[1, 1].xaxis.set_minor_formatter(NullFormatter())
    axs[1, 1].set_xlabel('Mean diameter (µm)', fontsize=14)
    axs[1, 1].set_ylabel('Norm. dN/dlnD', fontsize=14)
    axs[1, 1].legend(loc='upper right', fontsize=10, columnspacing=2, handlelength=3, handletextpad=0.6,
                     labelspacing=0.4, bbox_to_anchor=(1.012, 1.02))
    fig.text(0.47, 0.91, 'Iceland', fontsize=22)
    fig.text(0.47, 0.47, 'Morocco', fontsize=22)
    axs[1, 1].set_xlim(0.01, 4000)
    fig.savefig(path_folder + name_file, bbox_inches='tight', dpi=200)


def plot_PSD_soil_Morocco_Iceland_only_volume(diameters, surf_vol_fract, sed_vol_fract, ripple_vol_fract,
            paved_sed_vol_fract,
             sed_vol_fract_m, sand_vol_fract,dlnd,path_folder,name_file):
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    fig, axs = plt.subplots(2, 1, figsize=(16, 14))
    plt.subplots_adjust(hspace=0.3)  # Ajusta el espacio vertical entre subplots

    # Soil volume whole range Iceland
    axs[0].plot(diameters.diam_mean, ((surf_vol_fract['mean_surf_vol_frac_wet'][0]) / 100) / dlnd,
                   label='Mean wet PSD top of sed.', color='black', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    axs[0].plot(diameters.diam_mean, ((surf_vol_fract['mean_surf_vol_frac_dry'][0]) / 100) / dlnd,
                   label='Mean dry PSD top of sed.', color='black', linestyle='solid', lw=4)
    axs[0].plot(diameters.diam_mean, ((sed_vol_fract['mean_sed_vol_frac_wet'][0]) / 100) / dlnd,
                   label='Mean wet PSD sediment', color='#D55E00', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    axs[0].plot(diameters.diam_mean, ((sed_vol_fract['mean_sed_vol_frac_dry'][0]) / 100) / dlnd,
                   label='Mean dry PSD sediment', color='#D55E00', linestyle='solid', lw=4)
    axs[0].plot(diameters.diam_mean, ((ripple_vol_fract['mean_ripple_vol_frac_wet'][0]) / 100) / dlnd,
                   label='Mean wet PSD ripple', color='#0072B2', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    axs[0].plot(diameters.diam_mean, ((ripple_vol_fract['mean_ripple_vol_frac_dry'][0]) / 100) / dlnd,
                   label='Mean dry PSD ripple', color='#0072B2', linestyle='solid', lw=4)
    axs[0].set_xscale('log')
    setup_axis(axs[0])
    axs[0].set_ylim(0, 0.7)
    axs[0].set_xlim(0.01,4000)
    axs[0].set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
    axs[0].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[0].xaxis.set_minor_formatter(NullFormatter())
    axs[0].set_xlabel('Mean diameter (µm)', fontsize=16)
    axs[0].set_ylabel('Norm. dV/dlnD', fontsize=16)
    axs[0].legend(loc='upper right', fontsize=11, columnspacing=2, handlelength=3, handletextpad=0.6,
                     labelspacing=0.4, bbox_to_anchor=(1, 1.01))

    # We add a rectangle
    rect1 = Rectangle((10 ** -1, 0), 10 ** 0 - 10 ** -1, 0.05, linewidth=2, edgecolor='red', facecolor='none')
    axs[0].add_patch(rect1)
    # Create a second axis
    ax5_pp = axs[0].inset_axes([0.08, 0.46, 0.43, 0.51])  # Definir una posición para el segundo eje
    for spine in ax5_pp.spines.values():
        spine.set_edgecolor('red')
        spine.set_linewidth(2)
    ax5_pp.plot(diameters.diam_mean, ((surf_vol_fract['mean_surf_vol_frac_wet'][0]) / 100) / dlnd,
                label='Mean wet PSD top of sed.', color='black', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    ax5_pp.plot(diameters.diam_mean, ((surf_vol_fract['mean_surf_vol_frac_dry'][0]) / 100) / dlnd,
                label='Mean dry PSD top of sed.', color='black', linestyle='solid', lw=4)
    ax5_pp.plot(diameters.diam_mean, ((sed_vol_fract['mean_sed_vol_frac_wet'][0]) / 100) / dlnd,
                label='Mean wet PSD sediment', color='#D55E00', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    ax5_pp.plot(diameters.diam_mean, ((sed_vol_fract['mean_sed_vol_frac_dry'][0]) / 100) / dlnd,
                label='Mean dry PSD sediment', color='#D55E00', linestyle='solid', lw=4)
    ax5_pp.plot(diameters.diam_mean, ((ripple_vol_fract['mean_ripple_vol_frac_wet'][0]) / 100) / dlnd,
                label='Mean wet PSD ripple', color='#0072B2', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    ax5_pp.plot(diameters.diam_mean, ((ripple_vol_fract['mean_ripple_vol_frac_dry'][0]) / 100) / dlnd,
                label='Mean dry PSD ripple', color='#0072B2', linestyle='solid', lw=4)
    ax5_pp.set_xscale('log')
    setup_axis(ax5_pp)
    ax5_pp.set_ylim(0, 0.05)
    ax5_pp.set_xlim(0.01, 4000)
    ax5_pp.set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
    ax5_pp.set_xlim(10 ** -1, 10 ** 0)

    ax5_pp.xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    ax5_pp.xaxis.set_minor_formatter(NullFormatter())
    # Adjust y-axis label position for ax2_pp
    ax5_pp.tick_params(axis='y', which='both', pad=0.1)
    ax5_pp.tick_params(axis='x', which='both', pad=0.1)
    # Desactivate lines of minorticks
    # ax5_pp.grid(which='minor', axis='x', linestyle=':', linewidth=0)  # No dibujar la línea
    ax5_pp.grid(which='minor', axis='y', linestyle=':', linewidth=0)  # No dibujar la línea

    con1 = ConnectionPatch(xyA=(10 ** -1, 0.05), xyB=(0, 0), coordsA="data", coordsB="axes fraction",
                           axesA=axs[0], axesB=ax5_pp, color="red", linewidth=2)
    axs[0].add_artist(con1)
    con2 = ConnectionPatch(xyA=(10 ** 0, 0.05), xyB=(1, 0), coordsA="data", coordsB="axes fraction",
                           axesA=axs[0], axesB=ax5_pp, color="red", linewidth=2)
    axs[0].add_artist(con2)

    # Soil volume whole range Morocco
    axs[1].plot(diameters.diam_mean, ((paved_sed_vol_fract['mean_paved_sed_vol_frac_wet'][0]) / 100) / dlnd,
                   label='Mean wet PSD paved sed.', color='black', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    axs[1].plot(diameters.diam_mean, ((paved_sed_vol_fract['mean_paved_sed_vol_frac_dry'][0]) / 100) / dlnd,
                   label='Mean dry PSD paved sed.', color='black', linestyle='solid', lw=4)
    axs[1].plot(diameters.diam_mean, ((sed_vol_fract_m['mean_sed_vol_frac_wet'][0]) / 100) / dlnd,
                   label='Mean wet PSD sediment', color='#D55E00', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    axs[1].plot(diameters.diam_mean, ((sed_vol_fract_m['mean_sed_vol_frac_dry'][0]) / 100) / dlnd,
                   label='Mean dry PSD sediment', color='#D55E00', linestyle='solid', lw=4)
    # axs[1,0].plot(diameters.diam_mean, ((crust_vol_fract['mean_crust_vol_frac_wet'][0])/100)/dlnd,label='Mean wet PSD crust', color='#D55E00', linestyle=(0,(3,1,1,1,1,1)), lw=4)
    # axs[1,0].plot(diameters.diam_mean, ((crust_vol_fract['mean_crust_vol_frac_dry'][0])/100)/dlnd,label='Mean dry PSD crust',color='#D55E00',linestyle='solid',lw=4)
    axs[1].plot(diameters.diam_mean, ((sand_vol_fract['mean_sand_vol_frac_wet'][0]) / 100) / dlnd,
                   label='Mean wet PSD sand dune', color='#0072B2', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    axs[1].plot(diameters.diam_mean, ((sand_vol_fract['mean_sand_vol_frac_dry'][0]) / 100) / dlnd,
                   label='Mean dry PSD sand dune', color='#0072B2', linestyle='solid', lw=4)
    axs[1].set_xscale('log')
    setup_axis(axs[1])
    axs[1].set_ylim(0, 0.7)
    axs[1].set_xlim(0.01, 4000)
    axs[1].set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
    axs[1].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[1].xaxis.set_minor_formatter(NullFormatter())
    axs[1].set_xlabel('Mean diameter (µm)', fontsize=16)
    axs[1].set_ylabel('Norm. dV/dlnD', fontsize=16)
    axs[1].legend(loc='upper right', fontsize=11, columnspacing=2, handlelength=3, handletextpad=0.6,
                     labelspacing=0.4, bbox_to_anchor=(1, 1.01))
    # we add a rectangle
    rect2 = Rectangle((10 ** -1, 0), 10 ** 0 - 10 ** -1, 0.1, linewidth=2, edgecolor='red', facecolor='none')
    axs[1].add_patch(rect2)
    # Create a second axis
    ax2_pp = axs[1].inset_axes([0.08, 0.46, 0.43, 0.51]) # Definir una posición para el segundo eje
    for spine in ax2_pp.spines.values():
        spine.set_edgecolor('red')
        spine.set_linewidth(2)
    ax2_pp.plot(diameters.diam_mean, ((paved_sed_vol_fract['mean_paved_sed_vol_frac_wet'][0]) / 100) / dlnd,
                label='Mean wet PSD paved sed.', color='black', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    ax2_pp.plot(diameters.diam_mean, ((paved_sed_vol_fract['mean_paved_sed_vol_frac_dry'][0]) / 100) / dlnd,
                label='Mean dry PSD paved sed.', color='black', linestyle='solid', lw=4)
    ax2_pp.plot(diameters.diam_mean, ((sed_vol_fract_m['mean_sed_vol_frac_wet'][0]) / 100) / dlnd,
                label='Mean wet PSD sediment', color='#D55E00', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    ax2_pp.plot(diameters.diam_mean, ((sed_vol_fract_m['mean_sed_vol_frac_dry'][0]) / 100) / dlnd,
                label='Mean dry PSD sediment', color='#D55E00', linestyle='solid', lw=4)
    # axs[1,0].plot(diameters.diam_mean, ((crust_vol_fract['mean_crust_vol_frac_wet'][0])/100)/dlnd,label='Mean wet PSD crust', color='#D55E00', linestyle=(0,(3,1,1,1,1,1)), lw=4)
    # axs[1,0].plot(diameters.diam_mean, ((crust_vol_fract['mean_crust_vol_frac_dry'][0])/100)/dlnd,label='Mean dry PSD crust',color='#D55E00',linestyle='solid',lw=4)
    ax2_pp.plot(diameters.diam_mean, ((sand_vol_fract['mean_sand_vol_frac_wet'][0]) / 100) / dlnd,
                label='Mean wet PSD sand dune', color='#0072B2', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    ax2_pp.plot(diameters.diam_mean, ((sand_vol_fract['mean_sand_vol_frac_dry'][0]) / 100) / dlnd,
                label='Mean dry PSD sand dune', color='#0072B2', linestyle='solid', lw=4)
    ax2_pp.set_xscale('log')
    setup_axis(ax2_pp)
    ax2_pp.set_ylim(0, 0.1)
    ax2_pp.set_xlim(0.01, 4000)
    ax2_pp.set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
    ax2_pp.set_xlim(10 ** -1, 10 ** 0)

    ax2_pp.xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    ax2_pp.xaxis.set_minor_formatter(NullFormatter())
    # Adjust y-axis label position for ax2_pp
    ax2_pp.tick_params(axis='y', which='both', pad=0.1)
    ax2_pp.tick_params(axis='x', which='both', pad=0.1)
    # Desactivate lines of minorticks
    # ax2_pp.grid(which='minor', axis='x', linestyle=':', linewidth=0)  # No dibujar la línea
    ax2_pp.grid(which='minor', axis='y', linestyle=':', linewidth=0)  # No dibujar la línea

    # Coordinates of the rectangle corners
    rect_corner1 = (10 ** -1, 0.1)
    rect_corner2 = (10 ** 0, 0.1)

    # Get the lower left and lower right corners of the inset axis
    ll_corner_inset = ax2_pp.transAxes.transform((0, 0))
    lr_corner_inset = ax2_pp.transAxes.transform((1, 0))

    # Transform inset axis coordinates to data coordinates of the main axis
    ll_corner_inset_data = axs[1].transData.inverted().transform(ll_corner_inset)
    lr_corner_inset_data = axs[1].transData.inverted().transform(lr_corner_inset)

    # Draw lines
    axs[1].annotate('', xy=ll_corner_inset_data, xytext=rect_corner1,
                       arrowprops=dict(arrowstyle='-', color='red', lw=2))
    axs[1].annotate('', xy=lr_corner_inset_data, xytext=rect_corner2,
                       arrowprops=dict(arrowstyle='-', color='red', lw=2))
    fig.text(0.47, 0.91, 'Iceland', fontsize=22)
    fig.text(0.47, 0.47, 'Morocco', fontsize=22)
    axs[1].set_xlim(0.01, 4000)
    fig.savefig(path_folder + name_file, bbox_inches='tight', dpi=200)

def plot_soil_psds_1mode2mode3modefit(x, surf_vol_fract, dlnd, popt_wet_one, y_fit_wet_one,
                  mu1_fixed_wet, popt_wet_bi, y_fit_wet_bi, popt_wet_tri, y_fit_wet_tri, surf_wet_mean_nb_dlnd,
                  y_fit_nb_wet_one_dlnd, y_fit_nb_wet_bi_dlnd, y_fit_nb_wet_bi_dlnd_mode1,
                  y_fit_nb_wet_bi_dlnd_mode2,
                  y_fit_nb_wet_tri_dlnd, y_fit_nb_wet_tri_dlnd_mode1, y_fit_nb_wet_tri_dlnd_mode2,
                  y_fit_nb_wet_tri_dlnd_mode3,
                  path_folder, name_file,wet_or_dry,morocco_iceland):
    #x are the diameters
    plt.rc('ytick', labelsize=12)
    plt.rc('xtick', labelsize=12)
    #wet_or_dry it can be 'wet' or 'dry'
    #morocco_iceland it can be 'morocco' or 'iceland'
    if wet_or_dry=='wet':
        line_type=(0, (3, 1, 1, 1, 1, 1))
    elif wet_or_dry=='dry':
        line_type='solid'
    if morocco_iceland=='iceland':
        var='mean_surf_vol_frac_'
    elif morocco_iceland=='morocco':
        var='mean_paved_sed_vol_frac_'
    fig, axs = plt.subplots(2, 3, figsize=(15, 10))
    # Soil volume whole range WET
    axs[0, 0].plot(x, ((surf_vol_fract[var+wet_or_dry][0]) / 100) / dlnd,
                   color='black', linestyle=line_type, lw=4)  # label='Mean wet PSD top of sediment'
    axs[0, 0].plot(x, log_normal(x, popt_wet_one[0], popt_wet_one[1], popt_wet_one[2]),
                   label='$\mu_1$=ln(' + str("{:.2f}".format(np.exp(popt_wet_one[0]))) + '),$\sigma_1$=' + str(
                       "{:.2f}".format(popt_wet_one[1])) + ',$\\mathrm{scale}_{1}$=' + str(
                       "{:.2f}".format(popt_wet_one[2])) + ',$\\mathrm{mode}_{1}$=' + str(
                       "{:.2f}".format(np.exp(popt_wet_one[0]) * np.exp(-(popt_wet_one[1]) ** 2))),
                   color='#90EE90', lw=2, zorder=2)  ##6A3D9A
    axs[0, 0].plot(x, y_fit_wet_one, color='#E69F00', linestyle=(0, (1, 1)), lw=4, zorder=4,
                   label='Log-normal 1-mode fit')  # label='Log-normal fit 3 modes'
    axs[0, 0].legend(fontsize=9, loc='upper left', handlelength=0.8, handletextpad=0.1)
    axs[0, 0].set_xscale('log')
    setup_axis(axs[0, 0])
    axs[0, 0].set_ylim(0, 0.7)
    axs[0, 0].set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
    axs[0, 0].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[0, 0].xaxis.set_minor_formatter(NullFormatter())
    axs[0, 0].set_xlabel('Mean diameter (µm)', fontsize=12)
    axs[0, 0].set_ylabel('Norm. dV/dlnD', fontsize=12)
    # 2modes fit
    axs[0, 1].plot(x, ((surf_vol_fract[var+wet_or_dry][0]) / 100) / dlnd,
                   color='black', linestyle=line_type, lw=4)  # label='Mean wet PSD top of sediment'
    axs[0, 1].plot(x, log_normal(x, mu1_fixed_wet, popt_wet_bi[0], popt_wet_bi[1]),
                   label='$\mu_1$=ln(' + str(np.exp(mu1_fixed_wet)) + '),$\sigma_1$=' + str(
                       "{:.2f}".format(popt_wet_bi[0])) + ',$\\mathrm{scale}_{1}$=' + str(
                       "{:.2f}".format(popt_wet_bi[1])) + ',$\\mathrm{mode}_{1}$=' + str(
                       "{:.2f}".format(np.exp(mu1_fixed_wet) * np.exp(-(popt_wet_bi[0]) ** 2))),
                   color='#AAA662', lw=2, zorder=2)  ##6A3D9A
    axs[0, 1].plot(x, log_normal(x, popt_wet_bi[2], popt_wet_bi[3], popt_wet_bi[4]),
                   label='$\mu_2$=ln(' + str("{:.2f}".format(np.exp(popt_wet_bi[2]))) + '),$\sigma_2$=' + str(
                       "{:.2f}".format(popt_wet_bi[3])) + ',$\\mathrm{scale}_{2}$=' + str(
                       "{:.2f}".format(popt_wet_bi[4])) + ',$\\mathrm{mode}_{2}$=' + str(
                       "{:.2f}".format(np.exp(popt_wet_bi[2]) * np.exp(-(popt_wet_bi[3]) ** 2))),
                   color='#A9561E', lw=2, zorder=2)  # CC79A7
    axs[0, 1].plot(x, y_fit_wet_bi, color='#E69F00', linestyle=(0, (1, 1)), lw=4, zorder=4,
                   label='Log-normal 2-mode fit')  # label='Log-normal fit 3 modes'
    axs[0, 1].legend(fontsize=9, loc='upper left', handlelength=0.8, handletextpad=0.1)
    axs[0, 1].set_xscale('log')
    setup_axis(axs[0, 1])
    axs[0, 1].set_ylim(0, 0.7)
    axs[0, 1].set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
    axs[0, 1].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[0, 1].xaxis.set_minor_formatter(NullFormatter())
    axs[0, 1].set_xlabel('Mean diameter (µm)', fontsize=12)

    # 3modes fit
    axs[0, 2].plot(x, ((surf_vol_fract[var+wet_or_dry][0]) / 100) / dlnd,
                   color='black', linestyle=line_type, lw=4,
                   zorder=2)  # label='Mean wet PSD top of sediment'
    axs[0, 2].plot(x, log_normal(x, mu1_fixed_wet, popt_wet_tri[0], popt_wet_tri[1]),
                   label='$\mu_1$=ln(' + str(np.exp(mu1_fixed_wet)) + '),$\sigma_1$=' + str(
                       "{:.2f}".format(popt_wet_tri[0])) + ',$\\mathrm{scale}_{1}$=' + str(
                       "{:.2f}".format(popt_wet_tri[1])) + ',$\\mathrm{mode}_{1}$=' + str(
                       "{:.2f}".format(np.exp(mu1_fixed_wet) * np.exp(-(popt_wet_tri[0]) ** 2))),
                   color='#1E90FF', lw=2, zorder=2)  ##6A3D9A
    if wet_or_dry=='wet' or (wet_or_dry=='dry' and morocco_iceland=='morocco') :
        axs[0, 2].plot(x, log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]),
                       label='$\mu_2$=ln(' + str("{:.2f}".format(np.exp(popt_wet_tri[2]))) + '),$\sigma_2$=' + str(
                           "{:.2f}".format(popt_wet_tri[3])) + ',$\\mathrm{scale}_{2}$=' + str(
                           "{:.2f}".format(popt_wet_tri[4])) + ',$\\mathrm{mode}_{2}$=' + str(
                           "{:.2f}".format(np.exp(popt_wet_tri[2]) * np.exp(-(popt_wet_tri[3]) ** 2))),
                       color='#213BA1', lw=2, zorder=2)  # CC79A7
        axs[0, 2].plot(x, log_normal(x, popt_wet_tri[5], popt_wet_tri[6], popt_wet_tri[7]),
                       label='$\mu_3$=ln(' + str("{:.2f}".format(np.exp(popt_wet_tri[5]))) + '), $\sigma_3$=' + str(
                           "{:.2f}".format(popt_wet_tri[6])) + ',$\\mathrm{scale}_{3}$=' + str(
                           "{:.2f}".format(popt_wet_tri[7])) + ',$\\mathrm{mode}_{3}$=' + str(
                           "{:.2f}".format(np.exp(popt_wet_tri[5]) * np.exp(-(popt_wet_tri[6]) ** 2))),
                       color='#AB18BE', lw=2, zorder=2)  # maroon
    elif wet_or_dry=='dry' and morocco_iceland=='iceland':
        axs[0, 2].plot(x, log_normal(x, popt_wet_tri[5], popt_wet_tri[6], popt_wet_tri[7]),
                       label='$\mu_2$=ln(' + str("{:.2f}".format(np.exp(popt_wet_tri[5]))) + '), $\sigma_2$=' + str(
                           "{:.2f}".format(popt_wet_tri[6])) + ',$\\mathrm{scale}_{2}$=' + str(
                           "{:.2f}".format(popt_wet_tri[7])) + ',$\\mathrm{mode}_{2}$=' + str(
                           "{:.2f}".format(np.exp(popt_wet_tri[5]) * np.exp(-(popt_wet_tri[6]) ** 2))),
                       color='#213BA1', lw=2, zorder=2)  # maroon
        axs[0, 2].plot(x, log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]),
                       label='$\mu_3$=ln(' + str("{:.2f}".format(np.exp(popt_wet_tri[2]))) + '),$\sigma_3$=' + str(
                           "{:.2f}".format(popt_wet_tri[3])) + ',$\\mathrm{scale}_{3}$=' + str(
                           "{:.2f}".format(popt_wet_tri[4])) + ',$\\mathrm{mode}_{3}$=' + str(
                           "{:.2f}".format(np.exp(popt_wet_tri[2]) * np.exp(-(popt_wet_tri[3]) ** 2))),
                       color='#AB18BE', lw=2, zorder=2)  # CC79A7
    axs[0, 2].plot(x, y_fit_wet_tri, color='#E69F00', linestyle=(0, (1, 1)), lw=4, zorder=4,
                   label='Log-normal 3-mode fit')  # label='Log-normal fit 3 modes'
    axs[0, 2].legend(fontsize=9, loc='upper left', handlelength=0.8, handletextpad=0.1)
    axs[0, 2].set_xscale('log')
    setup_axis(axs[0, 2])
    axs[0, 2].set_ylim(0, 0.7)
    axs[0, 2].set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
    axs[0, 2].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[0, 2].xaxis.set_minor_formatter(NullFormatter())
    axs[0, 2].set_xlabel('Mean diameter (µm)', fontsize=12)

    # Soil number whole range WET 1 mode
    axs[1, 0].plot(x, surf_wet_mean_nb_dlnd,
                   label='Mean wet PSD top of sediment', color='black', linestyle=line_type, lw=4)
    axs[1, 0].plot(x, y_fit_nb_wet_one_dlnd, color='#90EE90', label='Log-normal fit 1 mode', lw=2)
    axs[1, 0].plot(x, y_fit_nb_wet_one_dlnd, color='#E69F00', linestyle=(0, (1, 1)), label='Log-normal fit 1 mode',
                   lw=4, zorder=4)
    axs[1, 0].set_xscale('log')
    setup_axis(axs[1, 0])
    axs[1, 0].set_ylim(0, 1.6)
    axs[1, 0].set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
    axs[1, 0].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[1, 0].xaxis.set_minor_formatter(NullFormatter())
    axs[1, 0].set_xlabel('Mean diameter (µm)', fontsize=12)
    axs[1, 0].set_ylabel('Norm. dN/dlnD', fontsize=12)
    # 2modes
    axs[1, 1].plot(x, surf_wet_mean_nb_dlnd,
                   label='Mean wet PSD top of sediment', color='black', linestyle=line_type, lw=4)
    axs[1, 1].plot(x, y_fit_nb_wet_bi_dlnd, color='#E69F00', linestyle=(0, (1, 1)), label='Log-normal fit 3 modes',
                   lw=4, zorder=4)
    axs[1, 1].plot(x, y_fit_nb_wet_bi_dlnd_mode1,
                   label='Mode 1',
                   color='#AAA662', lw=2, zorder=2)
    axs[1, 1].plot(x, y_fit_nb_wet_bi_dlnd_mode2,
                   label='Mode 2',
                   color='#A9561E', lw=2, zorder=2)
    axs[1, 1].set_xscale('log')
    setup_axis(axs[1, 1])
    axs[1, 1].set_ylim(0, 1.6)
    axs[1, 1].set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
    axs[1, 1].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[1, 1].xaxis.set_minor_formatter(NullFormatter())
    axs[1, 1].set_xlabel('Mean diameter (µm)', fontsize=12)
    # 3modes
    axs[1, 2].plot(x, surf_wet_mean_nb_dlnd,
                   label='Mean wet PSD top of sediment', color='black', linestyle=line_type, lw=4,
                   zorder=1)
    axs[1, 2].plot(x, y_fit_nb_wet_tri_dlnd, color='#E69F00', linestyle=(0, (1, 1)), label='Log-normal fit 3 modes',
                   lw=4, zorder=4)
    axs[1, 2].plot(x, y_fit_nb_wet_tri_dlnd_mode1,
                   label='Mode 1',
                   color='#1E90FF', lw=2, zorder=2)
    if wet_or_dry=='wet' or (wet_or_dry=='dry' and morocco_iceland=='morocco') :
        axs[1, 2].plot(x, y_fit_nb_wet_tri_dlnd_mode2,
                       label='Mode 2',
                       color='#213BA1', lw=2, zorder=2)
        axs[1, 2].plot(x, y_fit_nb_wet_tri_dlnd_mode3,
                       label='Mode 3',
                       color='#AB18BE', lw=2, zorder=2)
    elif wet_or_dry=='dry':
        axs[1, 2].plot(x, y_fit_nb_wet_tri_dlnd_mode3,
                       label='Mode 2',
                       color='#213BA1', lw=2, zorder=2)
        axs[1, 2].plot(x, y_fit_nb_wet_tri_dlnd_mode2,
                       label='Mode 3',
                       color='#AB18BE', lw=2, zorder=2)
    axs[1, 2].set_xscale('log')
    setup_axis(axs[1, 2])
    axs[1, 2].set_ylim(0, 1.6)
    axs[1, 2].set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
    axs[1, 2].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[1, 2].xaxis.set_minor_formatter(NullFormatter())
    axs[1, 2].set_xlabel('Mean diameter (µm)', fontsize=12)
    if wet_or_dry=='dry':
        fig.text(0.47, 0.92, 'Dry PSDs', fontsize=20)
    elif wet_or_dry=='wet':
        fig.text(0.47, 0.92, 'Wet PSDs', fontsize=20)
    fig.text(0.2, 0.89, '1-mode fit', fontsize=16)
    fig.text(0.47, 0.89, "2-mode fit", fontsize=16)
    fig.text(0.745, 0.89, '3-mode fit', fontsize=16)
    fig.set_size_inches(16, 8)
    fig.savefig(path_folder + name_file, bbox_inches='tight', dpi=200)

#Plot only top of sediment wet and dry PSDs with 3mode fit and Fidas's PSDs
def plot_soil_psds_wet_dry_3modefit_and_fidas(
        x,diameters_aggreg_iceland, surf_vol_fract, y_fit_wet_tri, mu1_fixed_wet, popt_wet_tri, dlnd,
        y_fit_wet_tri_dlnd_renorm, y_fit_wet_tri_dlnd_mode1_renorm, y_fit_wet_tri_dlnd_mode2_renorm,
        y_fit_wet_tri_dlnd_mode3_renorm, surf_wet_renorm_mean_dlnd, y_fit_dry_tri,
        mu1_fixed_dry, popt_dry_tri, surf_dry_renorm_mean_dlnd,
        F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com, min_bin_soil, max_bin_soil,
        y_fit_dry_tri_dlnd_renorm, y_fit_dry_tri_dlnd_mode1_renorm, y_fit_dry_tri_dlnd_mode2_renorm,
        y_fit_dry_tri_dlnd_mode3_renorm, surf_wet_mean_nb_dlnd, y_fit_nb_wet_tri_dlnd, y_fit_nb_wet_tri_dlnd_mode1,
        y_fit_nb_wet_tri_dlnd_mode2, y_fit_nb_wet_tri_dlnd_mode3, surf_dry_mean_nb_dlnd, y_fit_nb_dry_tri_dlnd,
        y_fit_nb_dry_tri_dlnd_mode1, y_fit_nb_dry_tri_dlnd_mode2, y_fit_nb_dry_tri_dlnd_mode3,
        surf_wet_renorm_mean_dlnd_nb, surf_dry_renorm_mean_dlnd_nb,
        F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com, y_fit_nb_wet_tri_dlnd_renorm,
        y_fit_nb_wet_tri_dlnd_mode1_renorm, y_fit_nb_wet_tri_dlnd_mode2_renorm, y_fit_nb_wet_tri_dlnd_mode3_renorm,
        y_fit_nb_dry_tri_dlnd_renorm,
        y_fit_nb_dry_tri_dlnd_mode1_renorm, y_fit_nb_dry_tri_dlnd_mode2_renorm, y_fit_nb_dry_tri_dlnd_mode3_renorm, path_folder,name_file,morocco_iceland):
    #morocco_iceland can be 'morocco' or 'iceland'
    if morocco_iceland=='iceland':
        var='mean_surf_vol_frac_'
    elif morocco_iceland=='morocco':
        var='mean_paved_sed_vol_frac_'
    plt.rc('ytick', labelsize=12)
    plt.rc('xtick', labelsize=12)
    fig, axs = plt.subplots(2, 4, figsize=(15, 10))
    #Soil volume whole range WET
    axs[0,0].plot(x, ((surf_vol_fract[var+'wet'][0]) / 100) / dlnd,
                  color='black', linestyle=(0,(3,1,1,1,1,1)), lw=4) #label='Mean wet PSD top of sediment'
    axs[0,0].plot(x, y_fit_wet_tri, color='#E69F00', linestyle=(0,(1,1)), lw=4) #label='Log-normal fit 3 modes'
    axs[0,0].plot(x, log_normal(x, mu1_fixed_wet, popt_wet_tri[0], popt_wet_tri[1]),
             label='$\mu_1$=ln(' + str(np.exp(mu1_fixed_wet)) + '),$\sigma_1$=' + str(
                 "{:.2f}".format(popt_wet_tri[0])) + ',$\\mathrm{scale}_{1}$=' + str(
                 "{:.2f}".format(popt_wet_tri[1])) + ',$\\mathrm{mode}_{1}$=' + str(
                 "{:.2f}".format(np.exp(mu1_fixed_wet) * np.exp(-(popt_wet_tri[0]) ** 2))),
             color='#1E90FF', lw=2) ##6A3D9A
    axs[0,0].plot(x, log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]),
             label='$\mu_2$=ln(' + str("{:.2f}".format(np.exp(popt_wet_tri[2]))) + '),$\sigma_2$=' + str(
                 "{:.2f}".format(popt_wet_tri[3])) + ',$\\mathrm{scale}_{2}$=' + str(
                 "{:.2f}".format(popt_wet_tri[4])) + ',$\\mathrm{mode}_{2}$=' + str(
                 "{:.2f}".format(np.exp(popt_wet_tri[2]) * np.exp(-(popt_wet_tri[3]) ** 2))),
             color='#213BA1', lw=2)#CC79A7
    axs[0,0].plot(x, log_normal(x, popt_wet_tri[5], popt_wet_tri[6], popt_wet_tri[7]),
             label='$\mu_3$=ln(' + str("{:.2f}".format(np.exp(popt_wet_tri[5]))) + '), $\sigma_3$=' + str(
                 "{:.2f}".format(popt_wet_tri[6])) + ',$\\mathrm{scale}_{3}$=' + str(
                 "{:.2f}".format(popt_wet_tri[7])) + ',$\\mathrm{mode}_{3}$=' + str(
                 "{:.2f}".format(np.exp(popt_wet_tri[5]) * np.exp(-(popt_wet_tri[6]) ** 2))),
             color='#AB18BE', lw=2) #maroon
    axs[0, 0].legend(fontsize=7,handlelength=0.8, handletextpad=0.1)
    axs[0,0].set_xscale('log')
    setup_axis(axs[0, 0])
    axs[0,0].set_ylim(0, 0.6)
    axs[0,0].set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
    axs[0,0].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[0,0].xaxis.set_minor_formatter(NullFormatter())
    axs[0,0].set_xlabel('Mean diameter (µm)', fontsize=12)
    axs[0,0].set_ylabel('Norm. dV/dlnD', fontsize=12)
    #Soil volume limited size range WET
    axs[0,1].plot(x[min_bin_soil:max_bin_soil+3], surf_wet_renorm_mean_dlnd[min_bin_soil:max_bin_soil+3],
             label='Mean wet PSD top of sediment', color='black', linestyle=(0,(3,1,1,1,1,1)), lw=4)
    if morocco_iceland=='iceland':
        axs[0, 1].axvline(x=diameters_aggreg_iceland.diam_mean[1], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[0, 1].axvline(x=diameters_aggreg_iceland.diam_mean[11], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[0,1].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[3,1:14],color='lightseagreen',lw=3)
        axs[0,1].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)
    elif morocco_iceland=='morocco':
        axs[0, 1].axvline(x=diameters_aggreg_iceland.diam_mean[4], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[0, 1].axvline(x=diameters_aggreg_iceland.diam_mean[14], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[0, 1].plot(diameters_aggreg_iceland.diam_mean.iloc[2:],
                       F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com.iloc[3, 2:], color='lightseagreen',
                       lw=3)
    axs[0,1].plot(x[min_bin_soil:max_bin_soil+3], y_fit_wet_tri_dlnd_renorm[min_bin_soil:max_bin_soil+3], color='#E69F00', linestyle=(0,(1,1)), label='Log-normal fit 3 modes', lw=4)
    axs[0,1].plot(x[min_bin_soil:max_bin_soil+3], y_fit_wet_tri_dlnd_mode1_renorm[min_bin_soil:max_bin_soil+3],
             label='Mode 1',
             color='#1E90FF', lw=2)
    axs[0,1].plot(x[min_bin_soil:max_bin_soil+3], y_fit_wet_tri_dlnd_mode2_renorm[min_bin_soil:max_bin_soil+3],
             label='Mode 2',
             color='#213BA1', lw=2)
    axs[0,1].plot(x[min_bin_soil:max_bin_soil+3], y_fit_wet_tri_dlnd_mode3_renorm[min_bin_soil:max_bin_soil+3],
             label='Mode 3',
             color='#AB18BE', lw=2)
    axs[0,1].set_xscale('log')
    axs[0,1].set_ylim(10 ** (-4), 2.1)
    axs[0,1].set_xlim(0.6,30)
    setup_axis(axs[0, 1])
    axs[0,1].set_xticks([10 ** 0, 10 ** 1])
    axs[0,1].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[0,1].xaxis.set_minor_formatter(NullFormatter())
    axs[0,1].set_xlabel('Mean diameter (µm)', fontsize=12)
    # Create a second axis
    ax2_pp = axs[0,1].inset_axes([0.19, 0.55, 0.5, 0.45])  # Definir una posición para el segundo eje
    ax2_pp.plot(x[min_bin_soil:max_bin_soil], surf_wet_renorm_mean_dlnd[min_bin_soil:max_bin_soil],
             label='Mean wet PSD top of sediment', color='black', linestyle=(0,(3,1,1,1,1,1)), lw=4)
    if morocco_iceland=='iceland':
        ax2_pp.axvline(x=diameters_aggreg_iceland.diam_mean[1], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax2_pp.axvline(x=diameters_aggreg_iceland.diam_mean[11], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax2_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[3,1:14],color='lightseagreen',lw=3)
        ax2_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)
        ax2_pp.set_ylim(10 ** (-4), 2.1)
    elif morocco_iceland=='morocco':
        ax2_pp.axvline(x=diameters_aggreg_iceland.diam_mean[4], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax2_pp.axvline(x=diameters_aggreg_iceland.diam_mean[14], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax2_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[2:],
                       F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com.iloc[3, 2:], color='lightseagreen',
                       lw=3)
        ax2_pp.set_ylim(10 ** (-26), 100)  # (10 ** (-4), 2.1)
    ax2_pp.plot(x[min_bin_soil:max_bin_soil+3], y_fit_wet_tri_dlnd_renorm[min_bin_soil:max_bin_soil+3], color='#E69F00',linestyle=(0,(1,1)), label='Log-normal fit 3 modes', lw=4)
    ax2_pp.plot(x[min_bin_soil:max_bin_soil+3], y_fit_wet_tri_dlnd_mode1_renorm[min_bin_soil:max_bin_soil+3],
             label='Mode 1',
             color='#1E90FF', lw=2)
    ax2_pp.plot(x[min_bin_soil:max_bin_soil+3], y_fit_wet_tri_dlnd_mode2_renorm[min_bin_soil:max_bin_soil+3],
             label='Mode 2',
             color='#213BA1', lw=2)
    ax2_pp.plot(x[min_bin_soil:max_bin_soil+3], y_fit_wet_tri_dlnd_mode3_renorm[min_bin_soil:max_bin_soil+3],
             label='Mode 3',
             color='#AB18BE', lw=2)
    ax2_pp.set_xscale('log')
    ax2_pp.set_yscale('log')
    ax2_pp.set_xlim(0.6,30)
    setup_axis(ax2_pp)
    ax2_pp.set_xticks([10 ** 0, 10 ** 1])
    ax2_pp.xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    ax2_pp.xaxis.set_minor_formatter(NullFormatter())
    # Adjust y-axis label position for ax2_pp
    ax2_pp.tick_params(axis='y', which='both', pad=0.1)
    ax2_pp.tick_params(axis='x', which='both', pad=0.1)
    # Desactivate lines of minorticks
    ax2_pp.grid(which='minor', axis='x', linestyle=':', linewidth=0)  # No dibujar la línea
    ax2_pp.grid(which='minor', axis='y', linestyle=':', linewidth=0)  # No dibujar la línea

    #Soil volume whole range DRY
    axs[0,2].plot(x, ((surf_vol_fract[var+'dry'][0]) / 100) / dlnd,
              color='black', linestyle='solid', lw=4) #label='Mean dry PSD top of sediment',
    axs[0,2].plot(x, y_fit_dry_tri, color='#E69F00', linestyle=(0,(1,1)), lw=4) # label='Log-normal fit 3 modes'
    axs[0,2].plot(x, log_normal(x, mu1_fixed_dry, popt_dry_tri[0], popt_dry_tri[1]),
             label='$\mu_1$=ln(' + str(np.exp(mu1_fixed_dry)) + '),$\sigma_1$=' + str(
                 "{:.2f}".format(popt_dry_tri[0])) + ',$\\mathrm{scale}_{1}$=' + str(
                 "{:.2f}".format(popt_dry_tri[1])) + ',$\\mathrm{mode}_{1}$=' + str(
                 "{:.2f}".format(np.exp(mu1_fixed_dry) * np.exp(-(popt_dry_tri[0]) ** 2))),
             color='#1E90FF', lw=2)
    if morocco_iceland=='iceland':
        axs[0,2].plot(x, log_normal(x, popt_dry_tri[5], popt_dry_tri[6], popt_dry_tri[7]),
                 label='$\mu_2$=ln(' + str("{:.2f}".format(np.exp(popt_dry_tri[5]))) + '),$\sigma_2$=' + str(
                     "{:.2f}".format(popt_dry_tri[6])) + ',$\\mathrm{scale}_{2}$=' + str(
                     "{:.2f}".format(popt_dry_tri[7])) + ',$\\mathrm{mode}_{2}$=' + str(
                     "{:.2f}".format(np.exp(popt_dry_tri[5]) * np.exp(-(popt_dry_tri[6]) ** 2))),
                 color='#213BA1', lw=2)
        axs[0,2].plot(x, log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]),
                 label='$\mu_3$=ln(' + str("{:.2f}".format(np.exp(popt_dry_tri[2]))) + '),$\sigma_3$=' + str(
                     "{:.2f}".format(popt_dry_tri[3])) + ',$\\mathrm{scale}_{3}$=' + str(
                     "{:.2f}".format(popt_dry_tri[4])) + ',$\\mathrm{mode}_{3}$=' + str(
                     "{:.2f}".format(np.exp(popt_dry_tri[2]) * np.exp(-(popt_dry_tri[3]) ** 2))),
                 color='#AB18BE', lw=2)
    elif morocco_iceland=='morocco':
        axs[0, 2].plot(x, log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]),
                       label='$\mu_2$=ln(' + str("{:.2f}".format(np.exp(popt_dry_tri[2]))) + '),$\sigma_2$=' + str(
                           "{:.2f}".format(popt_dry_tri[3])) + ',$\\mathrm{scale}_{2}$=' + str(
                           "{:.2f}".format(popt_dry_tri[4])) + ',$\\mathrm{mode}_{2}$=' + str(
                           "{:.2f}".format(np.exp(popt_dry_tri[2]) * np.exp(-(popt_dry_tri[3]) ** 2))),
                       color='#213BA1', lw=2)
        axs[0, 2].plot(x, log_normal(x, popt_dry_tri[5], popt_dry_tri[6], popt_dry_tri[7]),
                       label='$\mu_3$=ln(' + str("{:.2f}".format(np.exp(popt_dry_tri[5]))) + '),$\sigma_3$=' + str(
                           "{:.2f}".format(popt_dry_tri[6])) + ',$\\mathrm{scale}_{3}$=' + str(
                           "{:.2f}".format(popt_dry_tri[7])) + ',$\\mathrm{mode}_{3}$=' + str(
                           "{:.2f}".format(np.exp(popt_dry_tri[5]) * np.exp(-(popt_dry_tri[6]) ** 2))),
                       color='#AB18BE', lw=2)
    axs[0,2].legend(fontsize=7,handlelength=0.8, handletextpad=0.1)
    axs[0,2].set_xscale('log')
    setup_axis(axs[0, 2])
    axs[0,2].set_ylim(0, 0.6)
    axs[0,2].set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
    axs[0,2].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[0,2].xaxis.set_minor_formatter(NullFormatter())
    axs[0,2].set_xlabel('Mean diameter (µm)', fontsize=12)
    #Soil volume limited size range DRY
    axs[0,3].plot(x[min_bin_soil:max_bin_soil+3], surf_dry_renorm_mean_dlnd[min_bin_soil:max_bin_soil+3],
             label='Mean dry PSD top of sediment', color='black', linestyle='solid', lw=4)
    if morocco_iceland=='iceland':
        axs[0, 3].axvline(x=diameters_aggreg_iceland.diam_mean[1], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[0, 3].axvline(x=diameters_aggreg_iceland.diam_mean[11], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[0,3].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[3,1:14],color='lightseagreen',lw=3)
        axs[0,3].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)
    elif morocco_iceland=='morocco':
        axs[0, 3].axvline(x=diameters_aggreg_iceland.diam_mean[4], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[0, 3].axvline(x=diameters_aggreg_iceland.diam_mean[14], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[0, 3].plot(diameters_aggreg_iceland.diam_mean.iloc[2:],
                       F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com.iloc[3, 2:], color='lightseagreen',
                       lw=3)
    axs[0,3].plot(x[min_bin_soil:max_bin_soil+3], y_fit_dry_tri_dlnd_renorm[min_bin_soil:max_bin_soil+3], color='#E69F00', linestyle=(0,(1,1)), label='Log-normal fit 3 modes', lw=4)
    axs[0,3].plot(x[min_bin_soil:max_bin_soil+3], y_fit_dry_tri_dlnd_mode1_renorm[min_bin_soil:max_bin_soil+3],
             label='Mode 1',
             color='#1E90FF', lw=2)
    if morocco_iceland=='iceland':
        axs[0,3].plot(x[min_bin_soil:max_bin_soil+3], y_fit_dry_tri_dlnd_mode3_renorm[min_bin_soil:max_bin_soil+3],
                 label='Mode 2',
                 color='#213BA1', lw=2)
        axs[0,3].plot(x[min_bin_soil:max_bin_soil+3], y_fit_dry_tri_dlnd_mode2_renorm[min_bin_soil:max_bin_soil+3],
                 label='Mode 3',
                 color='#AB18BE', lw=2)
    elif morocco_iceland=='morocco':
        axs[0, 3].plot(x[min_bin_soil:max_bin_soil + 3],
                       y_fit_dry_tri_dlnd_mode2_renorm[min_bin_soil:max_bin_soil + 3],
                       label='Mode 2',
                       color='#213BA1', lw=2)
        axs[0, 3].plot(x[min_bin_soil:max_bin_soil + 3],
                       y_fit_dry_tri_dlnd_mode3_renorm[min_bin_soil:max_bin_soil + 3],
                       label='Mode 3',
                       color='#AB18BE', lw=2)
    axs[0,3].set_xscale('log')
    axs[0,3].set_ylim(10**(-4),2.1)
    axs[0,3].set_xlim(0.6,30)
    setup_axis(axs[0, 3])
    axs[0,3].set_xticks([10 ** 0, 10 ** 1])
    axs[0,3].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[0,3].xaxis.set_minor_formatter(NullFormatter())
    axs[0,3].set_xlabel('Mean diameter (µm)', fontsize=12)
    # Create a second axis
    ax4_pp = axs[0, 3].inset_axes([0.19, 0.55, 0.5, 0.45])  # Definir una posición para el segundo eje

    ax4_pp.plot(x[min_bin_soil:max_bin_soil+3], surf_dry_renorm_mean_dlnd[min_bin_soil:max_bin_soil+3],
             label='Mean dry PSD top of sediment', color='black', linestyle='solid', lw=4)
    if morocco_iceland=='iceland':
        ax4_pp.axvline(x=diameters_aggreg_iceland.diam_mean[1], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax4_pp.axvline(x=diameters_aggreg_iceland.diam_mean[11], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax4_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[3,1:14],color='lightseagreen',lw=3)
        ax4_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)
        ax4_pp.set_ylim(10 ** (-4), 2.1)
    elif morocco_iceland=='morocco':
        ax4_pp.axvline(x=diameters_aggreg_iceland.diam_mean[4], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax4_pp.axvline(x=diameters_aggreg_iceland.diam_mean[14], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax4_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[2:],
                       F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com.iloc[3, 2:], color='lightseagreen',
                       lw=3)
        ax4_pp.set_ylim(10 ** (-26), 100)  # (10 ** (-4), 2.1)
    ax4_pp.plot(x[min_bin_soil:max_bin_soil+3], y_fit_dry_tri_dlnd_renorm[min_bin_soil:max_bin_soil+3], color='#E69F00', linestyle=(0,(1,1)), label='Log-normal fit 3 modes', lw=4)
    ax4_pp.plot(x[min_bin_soil:max_bin_soil+3], y_fit_dry_tri_dlnd_mode1_renorm[min_bin_soil:max_bin_soil+3],
             label='Mode 1',
             color='#1E90FF', lw=2)
    if morocco_iceland=='iceland':
        ax4_pp.plot(x[min_bin_soil:max_bin_soil+3], y_fit_dry_tri_dlnd_mode3_renorm[min_bin_soil:max_bin_soil+3],
                 label='Mode 2',
                 color='#213BA1', lw=2)
        ax4_pp.plot(x[min_bin_soil:max_bin_soil+3], y_fit_dry_tri_dlnd_mode2_renorm[min_bin_soil:max_bin_soil+3],
                 label='Mode 3',
                 color='#AB18BE', lw=2)
    elif morocco_iceland=='morocco':
        ax4_pp.plot(x[min_bin_soil:max_bin_soil + 3], y_fit_dry_tri_dlnd_mode2_renorm[min_bin_soil:max_bin_soil + 3],
                    label='Mode 2',
                    color='#213BA1', lw=2)
        ax4_pp.plot(x[min_bin_soil:max_bin_soil + 3], y_fit_dry_tri_dlnd_mode3_renorm[min_bin_soil:max_bin_soil + 3],
                    label='Mode 3',
                    color='#AB18BE', lw=2)
    ax4_pp.set_xscale('log')
    ax4_pp.set_yscale('log')
    ax4_pp.set_xlim(0.6,30)
    setup_axis(ax4_pp)
    ax4_pp.set_xticks([10 ** 0, 10 ** 1])
    ax4_pp.xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    ax4_pp.xaxis.set_minor_formatter(NullFormatter())
    # Adjust y-axis label position for ax2_pp
    ax4_pp.tick_params(axis='y', which='both', pad=0.1)
    ax4_pp.tick_params(axis='x', which='both', pad=0.1)
    # Desactivate lines of minorticks
    ax4_pp.grid(which='minor', axis='x', linestyle=':', linewidth=0)  # No dibujar la línea
    ax4_pp.grid(which='minor', axis='y', linestyle=':', linewidth=0)  # No dibujar la línea

    #Soil number whole range WET
    axs[1,0].plot(x, surf_wet_mean_nb_dlnd,
             label='Mean wet PSD top of sediment', color='black', linestyle=(0,(3,1,1,1,1,1)), lw=4)
    axs[1,0].plot(x, y_fit_nb_wet_tri_dlnd, color='#E69F00', linestyle=(0,(1,1)), label='Log-normal fit 3 modes', lw=4)
    axs[1,0].plot(x, y_fit_nb_wet_tri_dlnd_mode1,
             label='Mode 1',
             color='#1E90FF', lw=2)
    axs[1,0].plot(x, y_fit_nb_wet_tri_dlnd_mode2,
             label='Mode 2',
             color='#213BA1', lw=2)
    axs[1,0].plot(x, y_fit_nb_wet_tri_dlnd_mode3,
             label='Mode 3',
             color='#AB18BE', lw=2)
    axs[1,0].set_xscale('log')
    setup_axis(axs[1, 0])
    axs[1, 0].set_ylim(0, 1.6)
    axs[1, 0].set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
    axs[1,0].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[1,0].xaxis.set_minor_formatter(NullFormatter())
    axs[1,0].set_xlabel('Mean diameter (µm)', fontsize=12)
    axs[1,0].set_ylabel('Norm. dN/dlnD', fontsize=12)
    #Soil number limited size range WET
    axs[1,1].plot(x[min_bin_soil:max_bin_soil+3], surf_wet_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil+3],
             label='Mean wet PSD top of sediment', color='black', linestyle=(0,(3,1,1,1,1,1)), lw=4)
    if morocco_iceland=='iceland':
        axs[1,1].axvline(x=diameters_aggreg_iceland.diam_mean[1], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[1,1].axvline(x=diameters_aggreg_iceland.diam_mean[11], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[1, 1].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[3, 1:14], color='lightseagreen',
                       lw=3)
        axs[1, 1].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)
    elif morocco_iceland=='morocco':
        axs[1,1].axvline(x=diameters_aggreg_iceland.diam_mean[4], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[1,1].axvline(x=diameters_aggreg_iceland.diam_mean[14], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[1,1].plot(diameters_aggreg_iceland.diam_mean.iloc[2:],
                       F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com.iloc[3, 2:], color='lightseagreen',
                       lw=3)
    axs[1,1].plot(x[min_bin_soil:max_bin_soil+3], y_fit_nb_wet_tri_dlnd_renorm[min_bin_soil:max_bin_soil+3], color='#E69F00', linestyle=(0,(1,1)), label='Log-normal fit 3 modes', lw=4)
    axs[1,1].plot(x[min_bin_soil:max_bin_soil+3], y_fit_nb_wet_tri_dlnd_mode1_renorm[min_bin_soil:max_bin_soil+3],
             label='Mode 1',
             color='#1E90FF', lw=2)
    axs[1,1].plot(x[min_bin_soil:max_bin_soil+3], y_fit_nb_wet_tri_dlnd_mode2_renorm[min_bin_soil:max_bin_soil+3],
             label='Mode 2',
             color='#213BA1', lw=2)
    axs[1,1].plot(x[min_bin_soil:max_bin_soil+3], y_fit_nb_wet_tri_dlnd_mode3_renorm[min_bin_soil:max_bin_soil+3],
             label='Mode 3',
             color='#AB18BE', lw=2)
    axs[1,1].set_xscale('log')
    axs[1,1].set_ylim(10 ** (-4), 1.1)
    setup_axis(axs[1, 1])
    axs[1,1].set_xlim(0.6,30)
    axs[1,1].set_xticks([10 ** 0, 10 ** 1])
    axs[1,1].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[1,1].xaxis.set_minor_formatter(NullFormatter())
    axs[1,1].set_xlabel('Mean diameter (µm)', fontsize=12)
    # Create a second axis
    ax5_pp = axs[1, 1].inset_axes([0.50, 0.53, 0.5, 0.45])  # Definir una posición para el segundo eje
    ax5_pp.plot(x[min_bin_soil:max_bin_soil+3], surf_wet_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil+3],
             label='Mean wet PSD top of sediment', color='black', linestyle=(0,(3,1,1,1,1,1)), lw=4)
    if morocco_iceland=='iceland':
        ax5_pp.axvline(x=diameters_aggreg_iceland.diam_mean[1], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax5_pp.axvline(x=diameters_aggreg_iceland.diam_mean[11], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax5_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[3, 1:14], color='lightseagreen',
                       lw=3)
        ax5_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)
        ax5_pp.set_ylim(10 ** (-4), 1.1)
    elif morocco_iceland=='morocco':
        ax5_pp.axvline(x=diameters_aggreg_iceland.diam_mean[4], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax5_pp.axvline(x=diameters_aggreg_iceland.diam_mean[14], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax5_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[2:],
                       F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com.iloc[3, 2:], color='lightseagreen',
                       lw=3)
        ax5_pp.set_ylim(10 ** (-26), 100)  # (10 ** (-4), 1.1)
    ax5_pp.plot(x[min_bin_soil:max_bin_soil+3], y_fit_nb_wet_tri_dlnd_renorm[min_bin_soil:max_bin_soil+3], color='#E69F00', linestyle=(0,(1,1)), label='Log-normal fit 3 modes', lw=4)
    ax5_pp.plot(x[min_bin_soil:max_bin_soil+3], y_fit_nb_wet_tri_dlnd_mode1_renorm[min_bin_soil:max_bin_soil+3],
             label='Mode 1',
             color='#1E90FF', lw=2)
    ax5_pp.plot(x[min_bin_soil:max_bin_soil+3], y_fit_nb_wet_tri_dlnd_mode2_renorm[min_bin_soil:max_bin_soil+3],
             label='Mode 2',
             color='#213BA1', lw=2)
    ax5_pp.plot(x[min_bin_soil:max_bin_soil+3], y_fit_nb_wet_tri_dlnd_mode3_renorm[min_bin_soil:max_bin_soil+3],
             label='Mode 3',
             color='#AB18BE', lw=2)
    ax5_pp.set_xscale('log')
    ax5_pp.set_yscale('log')
    setup_axis(ax5_pp)
    ax5_pp.set_xlim(0.6,30)
    ax5_pp.set_xticks([10 ** 0, 10 ** 1])
    ax5_pp.xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    ax5_pp.xaxis.set_minor_formatter(NullFormatter())
    # Adjust y-axis label position for ax2_pp
    ax5_pp.tick_params(axis='y', which='both', pad=0.1)
    ax5_pp.tick_params(axis='x', which='both', pad=0.1)
    # Desactivate lines of minorticks
    ax5_pp.grid(which='minor', axis='x', linestyle=':', linewidth=0)  # No dibujar la línea
    ax5_pp.grid(which='minor', axis='y', linestyle=':', linewidth=0)  # No dibujar la línea

    #Soil number whole range DRY
    axs[1,2].plot(x, surf_dry_mean_nb_dlnd,
             label='Mean dry PSD top of sediment', color='black', linestyle='solid', lw=4)
    axs[1,2].plot(x, y_fit_nb_dry_tri_dlnd, color='#E69F00', linestyle=(0,(1,1)), label='Log-normal fit 3 modes', lw=4)
    axs[1,2].plot(x, y_fit_nb_dry_tri_dlnd_mode1,
             label='Mode 1',
             color='#1E90FF', lw=2)
    if morocco_iceland=='iceland':
        axs[1,2].plot(x, y_fit_nb_dry_tri_dlnd_mode3,
                 label='Mode 2',
                 color='#213BA1', lw=2)
        axs[1,2].plot(x, y_fit_nb_dry_tri_dlnd_mode2,
                 label='Mode 3',
                 color='#AB18BE', lw=2)
    elif morocco_iceland=='morocco':
        axs[1, 2].plot(x, y_fit_nb_dry_tri_dlnd_mode2,
                       label='Mode 2',
                       color='#213BA1', lw=2)
        axs[1, 2].plot(x, y_fit_nb_dry_tri_dlnd_mode3,
                       label='Mode 3',
                       color='#AB18BE', lw=2)
    axs[1,2].set_xscale('log')
    setup_axis(axs[1, 2])
    axs[1,2].set_ylim(0, 1.6)
    axs[1,2].set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
    axs[1,2].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[1,2].xaxis.set_minor_formatter(NullFormatter())
    axs[1,2].set_xlabel('Mean diameter (µm)', fontsize=12)
    #Soil number limited size range DRY
    axs[1,3].plot(x[min_bin_soil:max_bin_soil], surf_dry_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil],
             label='Mean dry PSD top of sediment', color='black', linestyle='solid', lw=4)
    if morocco_iceland=='iceland':
        axs[1,3].axvline(x=diameters_aggreg_iceland.diam_mean[1], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[1,3].axvline(x=diameters_aggreg_iceland.diam_mean[11], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[1,3].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[3, 1:14], color='lightseagreen',
                       lw=3)
        axs[1,3].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)
    elif morocco_iceland=='morocco':
        axs[1,3].axvline(x=diameters_aggreg_iceland.diam_mean[4], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[1,3].axvline(x=diameters_aggreg_iceland.diam_mean[14], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[1,3].plot(diameters_aggreg_iceland.diam_mean.iloc[2:],
                       F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com.iloc[3, 2:], color='lightseagreen',
                       lw=3)
    axs[1,3].plot(x[min_bin_soil:max_bin_soil+3], y_fit_nb_dry_tri_dlnd_renorm[min_bin_soil:max_bin_soil+3], color='#E69F00', linestyle=(0,(1,1)), label='Log-normal fit 3 modes', lw=4)
    axs[1,3].plot(x[min_bin_soil:max_bin_soil+3], y_fit_nb_dry_tri_dlnd_mode1_renorm[min_bin_soil:max_bin_soil+3],
             label='Mode 1',
             color='#1E90FF', lw=2)
    if morocco_iceland=='iceland':
        axs[1,3].plot(x[min_bin_soil:max_bin_soil+3], y_fit_nb_dry_tri_dlnd_mode3_renorm[min_bin_soil:max_bin_soil+3],
                 label='Mode 2',
                 color='#213BA1', lw=2)
        axs[1,3].plot(x[min_bin_soil:max_bin_soil+3], y_fit_nb_dry_tri_dlnd_mode2_renorm[min_bin_soil:max_bin_soil+3],
                 label='Mode 3',
                 color='#AB18BE', lw=2)
    elif morocco_iceland=='morocco':
        axs[1, 3].plot(x[min_bin_soil:max_bin_soil + 3],
                       y_fit_nb_dry_tri_dlnd_mode2_renorm[min_bin_soil:max_bin_soil + 3],
                       label='Mode 2',
                       color='#213BA1', lw=2)
        axs[1, 3].plot(x[min_bin_soil:max_bin_soil + 3],
                       y_fit_nb_dry_tri_dlnd_mode3_renorm[min_bin_soil:max_bin_soil + 3],
                       label='Mode 3',
                       color='#AB18BE', lw=2)
    axs[1,3].set_xscale('log')
    axs[1,3].set_ylim(10**(-4),1.1)
    setup_axis(axs[1, 3])
    axs[1,3].set_xlim(0.6,30)
    axs[1,3].set_xticks([10 ** 0, 10 ** 1])
    axs[1,3].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[1,3].xaxis.set_minor_formatter(NullFormatter())
    axs[1,3].set_xlabel('Mean diameter (µm)', fontsize=12)
    # Create a second axis
    ax6_pp = axs[1, 3].inset_axes([0.50, 0.53, 0.5, 0.45])  # Definir una posición para el segundo eje
    ax6_pp.plot(x[min_bin_soil:max_bin_soil], surf_dry_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil],
                   label='Mean dry PSD top of sediment', color='black', linestyle='solid', lw=4)
    if morocco_iceland=='iceland':
        ax6_pp.axvline(x=diameters_aggreg_iceland.diam_mean[1], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax6_pp.axvline(x=diameters_aggreg_iceland.diam_mean[11], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax6_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[3, 1:14], color='lightseagreen',
                       lw=3)
        ax6_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)
        ax6_pp.set_ylim(10 ** (-4), 1.1)
    elif morocco_iceland=='morocco':
        ax6_pp.axvline(x=diameters_aggreg_iceland.diam_mean[4], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax6_pp.axvline(x=diameters_aggreg_iceland.diam_mean[14], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax6_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[2:],
                       F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com.iloc[3, 2:], color='lightseagreen',
                       lw=3)
        ax6_pp.set_ylim(10 ** (-26), 100)  # (10 ** (-4), 1.1)
    ax6_pp.plot(x[min_bin_soil:max_bin_soil + 3], y_fit_nb_dry_tri_dlnd_renorm[min_bin_soil:max_bin_soil + 3],
                   color='#E69F00', linestyle=(0,(1,1)), label='Log-normal fit 3 modes', lw=4)
    ax6_pp.plot(x[min_bin_soil:max_bin_soil + 3], y_fit_nb_dry_tri_dlnd_mode1_renorm[min_bin_soil:max_bin_soil + 3],
                   label='Mode 1',
                   color='#1E90FF', lw=2)
    if morocco_iceland=='iceland':
        ax6_pp.plot(x[min_bin_soil:max_bin_soil + 3], y_fit_nb_dry_tri_dlnd_mode3_renorm[min_bin_soil:max_bin_soil + 3],
                       label='Mode 2',
                       color='#213BA1', lw=2)
        ax6_pp.plot(x[min_bin_soil:max_bin_soil + 3], y_fit_nb_dry_tri_dlnd_mode2_renorm[min_bin_soil:max_bin_soil + 3],
                       label='Mode 3',
                       color='#AB18BE', lw=2)
    elif morocco_iceland=='morocco':
        ax6_pp.plot(x[min_bin_soil:max_bin_soil + 3],
                    y_fit_nb_dry_tri_dlnd_mode2_renorm[min_bin_soil:max_bin_soil + 3],
                    label='Mode 2',
                    color='#213BA1', lw=2)
        ax6_pp.plot(x[min_bin_soil:max_bin_soil + 3],
                    y_fit_nb_dry_tri_dlnd_mode3_renorm[min_bin_soil:max_bin_soil + 3],
                    label='Mode 3',
                    color='#AB18BE', lw=2)
    ax6_pp.set_xscale('log')
    ax6_pp.set_yscale('log')
    setup_axis(ax6_pp)
    ax6_pp.set_xlim(0.6, 30)
    ax6_pp.set_xticks([10 ** 0, 10 ** 1])
    ax6_pp.xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    ax6_pp.xaxis.set_minor_formatter(NullFormatter())
    # Adjust y-axis label position for ax2_pp
    ax6_pp.tick_params(axis='y', which='both', pad=0.1)
    ax6_pp.tick_params(axis='x', which='both', pad=0.1)
    # Desactivate lines of minorticks
    ax6_pp.grid(which='minor', axis='x', linestyle=':', linewidth=0)  # No dibujar la línea
    ax6_pp.grid(which='minor', axis='y', linestyle=':', linewidth=0)  # No dibujar la línea
    fig.text(0.265, 0.92, 'Wet PSDs', fontsize=20)
    fig.text(0.13, 0.89, 'Complete size range', fontsize=16)
    fig.text(0.36, 0.89, "Fidas' size range", fontsize=16)
    fig.text(0.675, 0.92, 'Dry PSDs', fontsize=20)
    fig.text(0.535, 0.89, 'Complete size range', fontsize=16)
    fig.text(0.76, 0.89, "Fidas' size range", fontsize=16)
    fig.set_size_inches(16, 8)
    labels = [
        'Mean wet PSD top of sediment', 'Mean dry PSD top of sediment',
        'Log-normal fit 3 modes', 'Mode 1', 'Mode 2', 'Mode 3',
        'Diff. flux u$_{*}$(ms⁻¹)∈(0.3,0.4]', 'Diff. flux u$_{*}$(ms⁻¹)∈(0.6,0.7]'
    ]

    l1 = Line2D([0, 1], [0.5, 0.5], linestyle=(0, (3, 1, 1, 1, 1, 1)), color='black', lw=4,
                path_effects=[pe.Stroke(linewidth=4, foreground='black')])
    l2 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='black', lw=4,
                path_effects=[pe.Stroke(linewidth=4, foreground='black')])
    l7 = Line2D([0, 1], [0.5, 0.5], linestyle=(0, (1, 1)), color='#E69F00', lw=4,
                path_effects=[pe.Stroke(linewidth=2, foreground='#E69F00')])
    l8 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='#1E90FF', lw=4,
                path_effects=[pe.Stroke(linewidth=2, foreground='#1E90FF')])
    l9 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='#213BA1', lw=2,
                path_effects=[pe.Stroke(linewidth=2, foreground='#213BA1')])
    l10 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='#AB18BE', lw=2,
                 path_effects=[pe.Stroke(linewidth=2, foreground='#AB18BE')])
    l11 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='lightseagreen', lw=3,
                 path_effects=[pe.Stroke(linewidth=3, foreground='lightseagreen')])
    l12 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='red', lw=3,
                 path_effects=[pe.Stroke(linewidth=3, foreground='red')])

    handles = [l1, l2, l7, l8, l9, l10, l11, l12]

    # Add legend
    fig.legend(handles, labels, loc='lower center', ncol=4,
               bbox_to_anchor=(0.45, -0.016), fontsize=12,
               columnspacing=2, handlelength=3, handletextpad=0.3, labelspacing=0.6, frameon=False)
    fig.savefig(path_folder + name_file, bbox_inches='tight', dpi=200)

###Plot with mode2+mode3 trimodal log-normal fit and mode1 from unimodal log normal fit
def plot_soil_psds_mode2plusmode3_mode1fit(x,diameters_aggreg_iceland, dlnd,surf_vol_fract, surf_wet_renorm_mean_dlnd, F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com,
                    y_fit_wet_one, y_fit_wet_tri_mode2mode3,
                    y_fit_wet_one_dlnd_renorm, y_fit_wet_tri_dlnd_mode2mode3_renorm, min_bin_soil, max_bin_soil,
                    surf_dry_renorm_mean_dlnd,
                    y_fit_dry_one, y_fit_dry_tri_mode2mode3, y_fit_dry_one_dlnd_renorm, y_fit_dry_tri_dlnd_mode2mode3_renorm,
                    surf_wet_mean_nb_dlnd, y_fit_nb_wet_one_dlnd,y_fit_nb_wet_tri_mode2mode3_dlnd,
                    surf_wet_renorm_mean_dlnd_nb, F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com,
                    y_fit_nb_wet_one_dlnd_renorm, y_fit_nb_wet_tri_dlnd_mode2mode3_renorm,
                    surf_dry_mean_nb_dlnd, y_fit_nb_dry_one_dlnd,y_fit_nb_dry_tri_mode2mode3_dlnd,
                    surf_dry_renorm_mean_dlnd_nb, y_fit_nb_dry_one_dlnd_renorm, y_fit_nb_dry_tri_dlnd_mode2mode3_renorm,path_folder,name_file,morocco_iceland,modes):
    #this can be used for summing mode2+mode3 or mode1+mode2
    #morocco_iceland can be 'morocco' or 'iceland'
    #modes can be "2&3" or "1&2"
    if morocco_iceland=='iceland':
        var='mean_surf_vol_frac_'
    elif morocco_iceland=='morocco':
        var='mean_paved_sed_vol_frac_'
    plt.rc('ytick', labelsize=12)
    plt.rc('xtick', labelsize=12)
    fig, axs = plt.subplots(2, 4, figsize=(15, 10))
    # Soil volume whole range WET
    axs[0, 0].plot(x, ((surf_vol_fract[var+'wet'][0]) / 100) / dlnd,
                   color='black', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)  # label='Mean wet PSD top of sediment'
    axs[0, 0].plot(x, y_fit_wet_one,
                   label='Unimodal log-normal fit',
                   color='#90EE90', lw=2)  ##6A3D9A
    axs[0, 0].plot(x, y_fit_wet_tri_mode2mode3,
                   label='Mode2+Mode3 trimodal log-normal fit',
                   color='#FF69B4', lw=2)  # CC79A7
    #axs[0, 0].legend(fontsize=7, handlelength=0.8, handletextpad=0.1)
    axs[0, 0].set_xscale('log')
    setup_axis(axs[0, 0])
    axs[0, 0].set_ylim(0, 0.6)
    axs[0, 0].set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
    axs[0, 0].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[0, 0].xaxis.set_minor_formatter(NullFormatter())
    axs[0, 0].set_xlabel('Mean diameter (µm)', fontsize=12)
    axs[0, 0].set_ylabel('Norm. dV/dlnD', fontsize=12)
    # Soil volume limited size range WET
    axs[0, 1].plot(x[min_bin_soil:max_bin_soil + 3],
                   surf_wet_renorm_mean_dlnd[min_bin_soil:max_bin_soil + 3],
                   label='Mean wet PSD top of sediment', color='black', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    if morocco_iceland=='iceland':
        axs[0, 1].axvline(x=diameters_aggreg_iceland.diam_mean[1], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[0, 1].axvline(x=diameters_aggreg_iceland.diam_mean[11], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[0,1].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[3,1:14],color='lightseagreen',lw=3)
        axs[0,1].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)
    elif morocco_iceland=='morocco':
        axs[0, 1].axvline(x=diameters_aggreg_iceland.diam_mean[4], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[0, 1].axvline(x=diameters_aggreg_iceland.diam_mean[14], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[0, 1].plot(diameters_aggreg_iceland.diam_mean.iloc[2:],
                       F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com.iloc[3, 2:], color='lightseagreen',
                       lw=3)
    axs[0, 1].plot(x[min_bin_soil:max_bin_soil + 3], y_fit_wet_one_dlnd_renorm[min_bin_soil:max_bin_soil + 3],
                   label='Unimodal log-normal fit',
                   color='#90EE90', lw=2)
    axs[0, 1].plot(x[min_bin_soil:max_bin_soil + 3],
                   y_fit_wet_tri_dlnd_mode2mode3_renorm[min_bin_soil:max_bin_soil + 3],
                   label='Mode2+Mode3 trimodal log-normal fit',
                   color='#FF69B4', lw=2)

    axs[0, 1].set_xscale('log')
    axs[0, 1].set_ylim(10 ** (-4), 2.1)
    axs[0, 1].set_xlim(0.6, 30)
    setup_axis(axs[0, 1])
    axs[0, 1].set_xticks([10 ** 0, 10 ** 1])
    axs[0, 1].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[0, 1].xaxis.set_minor_formatter(NullFormatter())
    axs[0, 1].set_xlabel('Mean diameter (µm)', fontsize=12)
    # Create a second axis
    ax2_pp = axs[0, 1].inset_axes([0.19, 0.55, 0.5, 0.45])  # Definir una posición para el segundo eje
    ax2_pp.plot(x[min_bin_soil:max_bin_soil], surf_wet_renorm_mean_dlnd[min_bin_soil:max_bin_soil],
                label='Mean wet PSD top of sediment', color='black', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    if morocco_iceland=='iceland':
        ax2_pp.axvline(x=diameters_aggreg_iceland.diam_mean[1], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax2_pp.axvline(x=diameters_aggreg_iceland.diam_mean[11], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax2_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[3,1:14],color='lightseagreen',lw=3)
        ax2_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)
    elif morocco_iceland=='morocco':
        ax2_pp.axvline(x=diameters_aggreg_iceland.diam_mean[4], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax2_pp.axvline(x=diameters_aggreg_iceland.diam_mean[14], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax2_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[2:],
                       F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com.iloc[3, 2:], color='lightseagreen',
                       lw=3)
    ax2_pp.plot(x[min_bin_soil:max_bin_soil + 3], y_fit_wet_one_dlnd_renorm[min_bin_soil:max_bin_soil + 3],
                label='Unimodal log-normal fit',
                color='#90EE90', lw=2)
    ax2_pp.plot(x[min_bin_soil:max_bin_soil + 3],
                   y_fit_wet_tri_dlnd_mode2mode3_renorm[min_bin_soil:max_bin_soil + 3],
                   label='Mode2+Mode3 trimodal log-normal fit',
                   color='#FF69B4', lw=2)
    ax2_pp.set_xscale('log')
    ax2_pp.set_yscale('log')
    ax2_pp.set_ylim(10 ** (-4), 2.1)
    ax2_pp.set_xlim(0.6, 30)
    setup_axis(ax2_pp)
    ax2_pp.set_xticks([10 ** 0, 10 ** 1])
    ax2_pp.xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    ax2_pp.xaxis.set_minor_formatter(NullFormatter())
    # Adjust y-axis label position for ax2_pp
    ax2_pp.tick_params(axis='y', which='both', pad=0.1)
    ax2_pp.tick_params(axis='x', which='both', pad=0.1)
    # Desactivate lines of minorticks
    ax2_pp.grid(which='minor', axis='x', linestyle=':', linewidth=0)  # No dibujar la línea
    ax2_pp.grid(which='minor', axis='y', linestyle=':', linewidth=0)  # No dibujar la línea

    # Soil volume whole range DRY
    axs[0, 2].plot(x, ((surf_vol_fract[var+'dry'][0]) / 100) / dlnd,
                   color='black', linestyle='solid', lw=4)  # label='Mean dry PSD top of sediment',
    axs[0, 2].plot(x, y_fit_dry_one,
                   label='Unimodal log-normal fit',
                   color='#90EE90', lw=2)
    axs[0, 2].plot(x, y_fit_dry_tri_mode2mode3,
                   label='Mode2+Mode3 trimodal log-normal fit',
                   color='#FF69B4', lw=2)
    #axs[0, 2].legend(fontsize=7, handlelength=0.8, handletextpad=0.1)
    axs[0, 2].set_xscale('log')
    setup_axis(axs[0, 2])
    axs[0, 2].set_ylim(0, 0.6)
    axs[0, 2].set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
    axs[0, 2].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[0, 2].xaxis.set_minor_formatter(NullFormatter())
    axs[0, 2].set_xlabel('Mean diameter (µm)', fontsize=12)
    # Soil volume limited size range DRY
    axs[0, 3].plot(x[min_bin_soil:max_bin_soil + 3],
                   surf_dry_renorm_mean_dlnd[min_bin_soil:max_bin_soil + 3],
                   label='Mean dry PSD top of sediment', color='black', linestyle='solid', lw=4)
    if morocco_iceland=='iceland':
        axs[0, 3].axvline(x=diameters_aggreg_iceland.diam_mean[1], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[0, 3].axvline(x=diameters_aggreg_iceland.diam_mean[11], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[0,3].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[3,1:14],color='lightseagreen',lw=3)
        axs[0,3].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)
    elif morocco_iceland=='morocco':
        axs[0, 3].axvline(x=diameters_aggreg_iceland.diam_mean[4], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[0, 3].axvline(x=diameters_aggreg_iceland.diam_mean[14], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[0, 3].plot(diameters_aggreg_iceland.diam_mean.iloc[2:],
                       F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com.iloc[3, 2:], color='lightseagreen',
                       lw=3)
    axs[0, 3].plot(x[min_bin_soil:max_bin_soil + 3], y_fit_dry_one_dlnd_renorm[min_bin_soil:max_bin_soil + 3],
                   label='Unimodal log-normal fit',
                   color='#90EE90', lw=2)
    axs[0, 3].plot(x[min_bin_soil:max_bin_soil + 3],
                   y_fit_dry_tri_dlnd_mode2mode3_renorm[min_bin_soil:max_bin_soil + 3],
                   label='Mode2+Mode3 trimodal log-normal fit',
                   color='#FF69B4', lw=2)
    axs[0, 3].set_xscale('log')
    axs[0, 3].set_ylim(10 ** (-4), 2.1)
    axs[0, 3].set_xlim(0.6, 30)
    setup_axis(axs[0, 3])
    axs[0, 3].set_xticks([10 ** 0, 10 ** 1])
    axs[0, 3].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[0, 3].xaxis.set_minor_formatter(NullFormatter())
    axs[0, 3].set_xlabel('Mean diameter (µm)', fontsize=12)
    # Create a second axis
    ax4_pp = axs[0, 3].inset_axes([0.19, 0.55, 0.5, 0.45])  # Definir una posición para el segundo eje
    ax4_pp.plot(x[min_bin_soil:max_bin_soil + 3],
                surf_dry_renorm_mean_dlnd[min_bin_soil:max_bin_soil + 3],
                label='Mean dry PSD top of sediment', color='black', linestyle='solid', lw=4)
    if morocco_iceland=='iceland':
        ax4_pp.axvline(x=diameters_aggreg_iceland.diam_mean[1], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax4_pp.axvline(x=diameters_aggreg_iceland.diam_mean[11], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax4_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[3,1:14],color='lightseagreen',lw=3)
        ax4_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)
    elif morocco_iceland=='morocco':
        ax4_pp.axvline(x=diameters_aggreg_iceland.diam_mean[4], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax4_pp.axvline(x=diameters_aggreg_iceland.diam_mean[14], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax4_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[2:],
                       F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com.iloc[3, 2:], color='lightseagreen',
                       lw=3)
    ax4_pp.plot(x[min_bin_soil:max_bin_soil + 3], y_fit_dry_one_dlnd_renorm[min_bin_soil:max_bin_soil + 3],
                label='Unimodal log-normal fit',
                color='#90EE90', lw=2)
    ax4_pp.plot(x[min_bin_soil:max_bin_soil + 3],
                   y_fit_dry_tri_dlnd_mode2mode3_renorm[min_bin_soil:max_bin_soil + 3],
                   label='Mode2+Mode3 trimodal log-normal fit',
                   color='#FF69B4', lw=2)

    ax4_pp.set_xscale('log')
    ax4_pp.set_yscale('log')
    ax4_pp.set_ylim(10 ** (-4), 2.1)
    ax4_pp.set_xlim(0.6, 30)
    setup_axis(ax4_pp)
    ax4_pp.set_xticks([10 ** 0, 10 ** 1])
    ax4_pp.xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    ax4_pp.xaxis.set_minor_formatter(NullFormatter())
    # Adjust y-axis label position for ax2_pp
    ax4_pp.tick_params(axis='y', which='both', pad=0.1)
    ax4_pp.tick_params(axis='x', which='both', pad=0.1)
    # Desactivate lines of minorticks
    ax4_pp.grid(which='minor', axis='x', linestyle=':', linewidth=0)  # No dibujar la línea
    ax4_pp.grid(which='minor', axis='y', linestyle=':', linewidth=0)  # No dibujar la línea

    # Soil number whole range WET
    axs[1, 0].plot(x, surf_wet_mean_nb_dlnd,
                   label='Mean wet PSD top of sediment', color='black', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    axs[1, 0].plot(x, y_fit_nb_wet_one_dlnd,
                   label='Unimodal log-normal fit',
                   color='#90EE90', lw=2)
    axs[1, 0].plot(x, y_fit_nb_wet_tri_mode2mode3_dlnd,
                   label='Mode2+Mode3 trimodal log-normal fit',
                   color='#FF69B4', lw=2)
    axs[1, 0].set_xscale('log')
    setup_axis(axs[1, 0])
    axs[1, 0].set_ylim(0, 1.6)
    axs[1, 0].set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
    axs[1, 0].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[1, 0].xaxis.set_minor_formatter(NullFormatter())
    axs[1, 0].set_xlabel('Mean diameter (µm)', fontsize=12)
    axs[1, 0].set_ylabel('Norm. dN/dlnD', fontsize=12)
    # Soil number limited size range WET
    axs[1, 1].plot(x[min_bin_soil:max_bin_soil + 3],
                   surf_wet_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil + 3],
                   label='Mean wet PSD top of sediment', color='black', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    if morocco_iceland=='iceland':
        axs[1,1].axvline(x=diameters_aggreg_iceland.diam_mean[1], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[1,1].axvline(x=diameters_aggreg_iceland.diam_mean[11], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[1, 1].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[3, 1:14], color='lightseagreen',
                       lw=3)
        axs[1, 1].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)
    elif morocco_iceland=='morocco':
        axs[1,1].axvline(x=diameters_aggreg_iceland.diam_mean[4], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[1,1].axvline(x=diameters_aggreg_iceland.diam_mean[14], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[1,1].plot(diameters_aggreg_iceland.diam_mean.iloc[2:],
                       F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com.iloc[3, 2:], color='lightseagreen',
                       lw=3)
    axs[1, 1].plot(x[min_bin_soil:max_bin_soil + 3], y_fit_nb_wet_one_dlnd_renorm[min_bin_soil:max_bin_soil + 3],
                   label='Unimodal log-normal fit',
                   color='#90EE90', lw=2)
    axs[1, 1].plot(x[min_bin_soil:max_bin_soil + 3], y_fit_nb_wet_tri_dlnd_mode2mode3_renorm[min_bin_soil:max_bin_soil + 3],
                   label='Mode2+Mode3 trimodal log-normal fit',
                   color='#FF69B4', lw=2)
    axs[1, 1].set_xscale('log')
    axs[1, 1].set_ylim(10 ** (-4), 1.1)
    setup_axis(axs[1, 1])
    axs[1, 1].set_xlim(0.6, 30)
    axs[1, 1].set_xticks([10 ** 0, 10 ** 1])
    axs[1, 1].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[1, 1].xaxis.set_minor_formatter(NullFormatter())
    axs[1, 1].set_xlabel('Mean diameter (µm)', fontsize=12)
    # Create a second axis
    ax5_pp = axs[1, 1].inset_axes([0.50, 0.53, 0.5, 0.45])  # Definir una posición para el segundo eje
    ax5_pp.plot(x[min_bin_soil:max_bin_soil + 3],
                surf_wet_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil + 3],
                label='Mean wet PSD top of sediment', color='black', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    if morocco_iceland=='iceland':
        ax5_pp.axvline(x=diameters_aggreg_iceland.diam_mean[1], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax5_pp.axvline(x=diameters_aggreg_iceland.diam_mean[11], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax5_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[3, 1:14], color='lightseagreen',
                       lw=3)
        ax5_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)
    elif morocco_iceland=='morocco':
        ax5_pp.axvline(x=diameters_aggreg_iceland.diam_mean[4], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax5_pp.axvline(x=diameters_aggreg_iceland.diam_mean[14], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax5_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[2:],
                       F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com.iloc[3, 2:], color='lightseagreen',
                       lw=3)
    ax5_pp.plot(x[min_bin_soil:max_bin_soil + 3], y_fit_nb_wet_one_dlnd_renorm[min_bin_soil:max_bin_soil + 3],
                label='Unimodal log-normal fit',
                color='#90EE90', lw=2)
    ax5_pp.plot(x[min_bin_soil:max_bin_soil + 3], y_fit_nb_wet_tri_dlnd_mode2mode3_renorm[min_bin_soil:max_bin_soil + 3],
                   label='Mode2+Mode3 trimodal log-normal fit',
                   color='#FF69B4', lw=2)

    ax5_pp.set_xscale('log')
    ax5_pp.set_yscale('log')
    ax5_pp.set_ylim(10 ** (-4), 1.1)
    setup_axis(ax5_pp)
    ax5_pp.set_xlim(0.6, 30)
    ax5_pp.set_xticks([10 ** 0, 10 ** 1])
    ax5_pp.xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    ax5_pp.xaxis.set_minor_formatter(NullFormatter())
    # Adjust y-axis label position for ax2_pp
    ax5_pp.tick_params(axis='y', which='both', pad=0.1)
    ax5_pp.tick_params(axis='x', which='both', pad=0.1)
    # Desactivate lines of minorticks
    ax5_pp.grid(which='minor', axis='x', linestyle=':', linewidth=0)  # No dibujar la línea
    ax5_pp.grid(which='minor', axis='y', linestyle=':', linewidth=0)  # No dibujar la línea

    # Soil number whole range DRY
    axs[1, 2].plot(x, surf_dry_mean_nb_dlnd,
                   label='Mean dry PSD top of sediment', color='black', linestyle='solid', lw=4)
    axs[1, 2].plot(x, y_fit_nb_dry_one_dlnd,
                   label='Unimodal log-normal fit',
                   color='#90EE90', lw=2)
    axs[1, 2].plot(x, y_fit_nb_dry_tri_mode2mode3_dlnd,
                   label='Mode2+Mode3 trimodal log-normal fit',
                   color='#FF69B4', lw=2)
    axs[1, 2].set_xscale('log')
    setup_axis(axs[1, 2])
    axs[1, 2].set_ylim(0, 1.6)
    axs[1, 2].set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
    axs[1, 2].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[1, 2].xaxis.set_minor_formatter(NullFormatter())
    axs[1, 2].set_xlabel('Mean diameter (µm)', fontsize=12)
    # Soil number limited size range DRY
    axs[1, 3].plot(x[min_bin_soil:max_bin_soil],
                   surf_dry_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil],
                   label='Mean dry PSD top of sediment', color='black', linestyle='solid', lw=4)
    if morocco_iceland=='iceland':
        axs[1,3].axvline(x=diameters_aggreg_iceland.diam_mean[1], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[1,3].axvline(x=diameters_aggreg_iceland.diam_mean[11], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[1,3].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[3, 1:14], color='lightseagreen',
                       lw=3)
        axs[1,3].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)
    elif morocco_iceland=='morocco':
        axs[1,3].axvline(x=diameters_aggreg_iceland.diam_mean[4], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[1,3].axvline(x=diameters_aggreg_iceland.diam_mean[14], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[1,3].plot(diameters_aggreg_iceland.diam_mean.iloc[2:],
                       F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com.iloc[3, 2:], color='lightseagreen',
                       lw=3)
    axs[1, 3].plot(x[min_bin_soil:max_bin_soil + 3], y_fit_nb_dry_one_dlnd_renorm[min_bin_soil:max_bin_soil + 3],
                   label='Unimodal log-normal fit',
                   color='#90EE90', lw=2)
    axs[1, 3].plot(x[min_bin_soil:max_bin_soil + 3], y_fit_nb_dry_tri_dlnd_mode2mode3_renorm[min_bin_soil:max_bin_soil + 3],
                   label='Mode2+Mode3 trimodal log-normal fit',
                   color='#FF69B4', lw=2)
    axs[1, 3].set_xscale('log')
    axs[1, 3].set_ylim(10 ** (-4), 1.1)
    setup_axis(axs[1, 3])
    axs[1, 3].set_xlim(0.6, 30)
    axs[1, 3].set_xticks([10 ** 0, 10 ** 1])
    axs[1, 3].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[1, 3].xaxis.set_minor_formatter(NullFormatter())
    axs[1, 3].set_xlabel('Mean diameter (µm)', fontsize=12)
    # Create a second axis
    ax6_pp = axs[1, 3].inset_axes([0.50, 0.53, 0.5, 0.45])  # Definir una posición para el segundo eje
    ax6_pp.plot(x[min_bin_soil:max_bin_soil], surf_dry_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil],
                label='Mean dry PSD top of sediment', color='black', linestyle='solid', lw=4)
    if morocco_iceland=='iceland':
        ax6_pp.axvline(x=diameters_aggreg_iceland.diam_mean[1], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax6_pp.axvline(x=diameters_aggreg_iceland.diam_mean[11], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax6_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[3, 1:14], color='lightseagreen',
                       lw=3)
        ax6_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)
    elif morocco_iceland=='morocco':
        ax6_pp.axvline(x=diameters_aggreg_iceland.diam_mean[4], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax6_pp.axvline(x=diameters_aggreg_iceland.diam_mean[14], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax6_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[2:],
                       F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com.iloc[3, 2:], color='lightseagreen',
                       lw=3)

    ax6_pp.plot(x[min_bin_soil:max_bin_soil + 3], y_fit_nb_dry_one_dlnd_renorm[min_bin_soil:max_bin_soil + 3],
                label='Unimodal log-normal fit',
                color='#90EE90', lw=2)
    ax6_pp.plot(x[min_bin_soil:max_bin_soil + 3], y_fit_nb_dry_tri_dlnd_mode2mode3_renorm[min_bin_soil:max_bin_soil + 3],
                   label='Mode2+Mode3 trimodal log-normal fit',
                   color='#FF69B4', lw=2)

    ax6_pp.set_xscale('log')
    ax6_pp.set_yscale('log')
    ax6_pp.set_ylim(10 ** (-4), 1.1)
    setup_axis(ax6_pp)
    ax6_pp.set_xlim(0.6, 30)
    ax6_pp.set_xticks([10 ** 0, 10 ** 1])
    ax6_pp.xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    ax6_pp.xaxis.set_minor_formatter(NullFormatter())
    # Adjust y-axis label position for ax2_pp
    ax6_pp.tick_params(axis='y', which='both', pad=0.1)
    ax6_pp.tick_params(axis='x', which='both', pad=0.1)
    # Desactivate lines of minorticks
    ax6_pp.grid(which='minor', axis='x', linestyle=':', linewidth=0)  # No dibujar la línea
    ax6_pp.grid(which='minor', axis='y', linestyle=':', linewidth=0)  # No dibujar la línea
    fig.text(0.265, 0.92, 'Wet PSDs', fontsize=20)
    fig.text(0.13, 0.89, 'Complete size range', fontsize=16)
    fig.text(0.36, 0.89, "Fidas' size range", fontsize=16)
    fig.text(0.675, 0.92, 'Dry PSDs', fontsize=20)
    fig.text(0.535, 0.89, 'Complete size range', fontsize=16)
    fig.text(0.76, 0.89, "Fidas' size range", fontsize=16)
    fig.set_size_inches(16, 8)
    if modes=='2&3':
        labels = [
            'Mean wet PSD top of sediment', 'Mean dry PSD top of sediment',
            'Unimodal log-normal fit', 'Mode2+Mode3 trimodal log-normal fit',
            'Diff. flux u$_{*}$(ms⁻¹)∈(0.3,0.4]', 'Diff. flux u$_{*}$(ms⁻¹)∈(0.6,0.7]'
        ]
    elif modes=='1&2':
        labels = [
            'Mean wet PSD top of sediment', 'Mean dry PSD top of sediment',
            'Unimodal log-normal fit', 'Mode1+Mode2 trimodal log-normal fit',
            'Diff. flux u$_{*}$(ms⁻¹)∈(0.3,0.4]', 'Diff. flux u$_{*}$(ms⁻¹)∈(0.6,0.7]'
        ]
    l1 = Line2D([0, 1], [0.5, 0.5], linestyle=(0, (3, 1, 1, 1, 1, 1)), color='black', lw=4,
                path_effects=[pe.Stroke(linewidth=4, foreground='black')])
    l2 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='black', lw=4,
                path_effects=[pe.Stroke(linewidth=4, foreground='black')])
    l9 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='#90EE90', lw=2,
                path_effects=[pe.Stroke(linewidth=2, foreground='#90EE90')])
    l10 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='#FF69B4', lw=2,
                 path_effects=[pe.Stroke(linewidth=2, foreground='#FF69B4')])
    l11 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='lightseagreen', lw=3,
                 path_effects=[pe.Stroke(linewidth=3, foreground='lightseagreen')])
    l12 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='red', lw=3,
                 path_effects=[pe.Stroke(linewidth=3, foreground='red')])

    handles = [l1, l2, l9, l10, l11, l12]

    # Añadir la leyenda debajo de todas las subtramas
    fig.legend(handles, labels, loc='lower center', ncol=3,
               bbox_to_anchor=(0.45, -0.016), fontsize=12,
               columnspacing=2, handlelength=3, handletextpad=0.3, labelspacing=0.6, frameon=False)
    fig.savefig(path_folder + name_file, bbox_inches='tight', dpi=200)

###Plot with mode2+mode3 trimodal log-normal fit and mode1 from unimodal log normal fit
def plot_soil_psds_mode1fit_fidas(x, diameters_aggreg_iceland, dlnd, surf_vol_fract,
                                           surf_wet_renorm_mean_dlnd,
                                           F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com,
                                           y_fit_wet_one,
                                           y_fit_wet_one_dlnd_renorm,
                                           min_bin_soil, max_bin_soil,
                                           surf_dry_renorm_mean_dlnd,
                                           y_fit_dry_one,  y_fit_dry_one_dlnd_renorm,
                                           surf_wet_renorm_mean_dlnd_nb,
                                           F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com,
                                           y_fit_nb_wet_one_dlnd_renorm,
                                           surf_dry_renorm_mean_dlnd_nb, y_fit_nb_dry_one_dlnd_renorm,
                                            path_folder, name_file,
                                           morocco_iceland,with_extra_plot):

    # morocco_iceland can be 'morocco' or 'iceland'
    # with_extra_plot can be "True" or "False" it means if we want to add the extra asubplots with plot in log scale.
    if morocco_iceland == 'iceland':
        var = 'mean_surf_vol_frac_'
    elif morocco_iceland == 'morocco':
        var = 'mean_paved_sed_vol_frac_'
    plt.rc('ytick', labelsize=16)
    plt.rc('xtick', labelsize=16)
    # Create a figure
    fig = plt.figure(figsize=(12, 8))
    ax1 = fig.add_subplot(111, label='ax1')
    ax1.set_position([0.1, 0.66, 0.37, 0.22])  # (izq, abajo, ancho, alto)
    ax2 = fig.add_subplot(111, label='ax2')
    ax2.set_position([0.55, 0.66, 0.37, 0.22])
    ax3 = fig.add_subplot(111, label='ax3')
    ax3.set_position([0.1, 0.365, 0.37, 0.22])
    ax4 = fig.add_subplot(111, label='ax4')
    ax4.set_position([0.55, 0.365, 0.37, 0.22])
    ax5 = fig.add_subplot(111, label='ax5')
    ax5.set_position([0.1, 0.09, 0.37, 0.22])
    ax6 = fig.add_subplot(111, label='ax6')
    ax6.set_position([0.55, 0.09, 0.37, 0.22])
    # Organize axes into a numpy array for easier indexing
    axs = np.array([[ax1, ax2], [ax3, ax4], [ax5, ax6]])

    # Soil volume whole range WET
    axs[0, 0].plot(x, ((surf_vol_fract[var + 'wet'][0]) / 100) / dlnd,
                   color='black', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)  # label='Mean wet PSD top of sediment'
    axs[0, 0].plot(x, y_fit_wet_one,
                   label='Unimodal log-normal fit',
                   color='#90EE90', lw=2)  ##6A3D9A
    #axs[0, 0].plot(x, y_fit_wet_tri_mode2mode3,
    #               label='Mode2+Mode3 trimodal log-normal fit',
    #               color='#FF69B4', lw=2)  # CC79A7
    # axs[0, 0].legend(fontsize=7, handlelength=0.8, handletextpad=0.1)
    axs[0, 0].set_xscale('log')
    setup_axis(axs[0, 0])
    axs[0, 0].set_ylim(0, 0.6)
    axs[0, 0].set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
    axs[0, 0].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[0, 0].xaxis.set_minor_formatter(NullFormatter())
    axs[0, 0].set_xlabel('Mean diameter (µm)', fontsize=16)
    axs[0, 0].set_ylabel('Norm. dV/dlnD', fontsize=16)

    # Soil volume whole range DRY
    axs[0, 1].plot(x, ((surf_vol_fract[var + 'dry'][0]) / 100) / dlnd,
                   color='black', linestyle='solid', lw=4)  # label='Mean dry PSD top of sediment',
    axs[0, 1].plot(x, y_fit_dry_one,
                   label='Unimodal log-normal fit',
                   color='#90EE90', lw=2)
    #axs[0, 1].plot(x, y_fit_dry_tri_mode2mode3,
    #               label='Mode2+Mode3 trimodal log-normal fit',
    #               color='#FF69B4', lw=2)
    # axs[0, 2].legend(fontsize=7, handlelength=0.8, handletextpad=0.1)
    axs[0, 1].set_xscale('log')
    setup_axis(axs[0, 1])
    axs[0, 1].set_ylim(0, 0.6)
    axs[0, 1].set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
    axs[0, 1].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[0, 1].xaxis.set_minor_formatter(NullFormatter())
    axs[0, 1].set_xlabel('Mean diameter (µm)', fontsize=16)
    axs[0, 1].set_ylabel('Norm. dV/dlnD', fontsize=16)

    # Soil volume limited size range WET
    axs[1, 0].plot(x[min_bin_soil:max_bin_soil + 3],
                   surf_wet_renorm_mean_dlnd[min_bin_soil:max_bin_soil + 3],
                   label='Mean wet PSD top of sediment', color='black', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    if morocco_iceland == 'iceland':
        axs[1, 0].axvline(x=diameters_aggreg_iceland.diam_mean[1], color='brown', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[1, 0].axvline(x=diameters_aggreg_iceland.diam_mean[11], color='brown', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[1, 0].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[4, 1:14],
                       color='gold', lw=3)
        axs[1, 0].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red',
                       lw=3)
    elif morocco_iceland == 'morocco':
        axs[1, 0].axvline(x=diameters_aggreg_iceland.diam_mean[4], color='brown', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[1, 0].axvline(x=diameters_aggreg_iceland.diam_mean[14], color='brown', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[1, 0].plot(diameters_aggreg_iceland.diam_mean.iloc[2:],
                       F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com.iloc[4, 2:], color='gold',
                       lw=3)
    axs[1, 0].plot(x[min_bin_soil:max_bin_soil + 3], y_fit_wet_one_dlnd_renorm[min_bin_soil:max_bin_soil + 3],
                   label='Unimodal log-normal fit',
                   color='#90EE90', lw=2)
    #axs[1, 0].plot(x[min_bin_soil:max_bin_soil + 3],
    #               y_fit_wet_tri_dlnd_mode2mode3_renorm[min_bin_soil:max_bin_soil + 3],
    #               label='Mode2+Mode3 trimodal log-normal fit',
    #               color='#FF69B4', lw=2)

    axs[1, 0].set_xscale('log')
    axs[1, 0].set_ylim(10 ** (-4), 2.1)
    axs[1, 0].set_xlim(0.6, 30)
    if with_extra_plot==False:
        axs[1, 0].set_yscale('log')
        axs[1, 0].set_ylim(10 ** (-4), 10)
    setup_axis(axs[1, 0])
    axs[1, 0].set_xticks([10 ** 0, 10 ** 1])
    axs[1, 0].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[1, 0].xaxis.set_minor_formatter(NullFormatter())
    axs[1, 0].set_xlabel('Mean diameter (µm)', fontsize=16)
    axs[1, 0].set_ylabel('Norm. dV/dlnD', fontsize=16)
    if with_extra_plot==True:
        # Create a second axis
        ax2_pp = axs[1, 0].inset_axes([0.16, 0.48, 0.5, 0.515])  # Definir una posición para el segundo eje
        ax2_pp.plot(x[min_bin_soil:max_bin_soil], surf_wet_renorm_mean_dlnd[min_bin_soil:max_bin_soil],
                    label='Mean wet PSD top of sediment', color='black', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
        if morocco_iceland == 'iceland':
            ax2_pp.axvline(x=diameters_aggreg_iceland.diam_mean[1], color='brown', linestyle='solid', linewidth=2,
                           zorder=0)
            ax2_pp.axvline(x=diameters_aggreg_iceland.diam_mean[11], color='brown', linestyle='solid', linewidth=2,
                           zorder=0)
            ax2_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                        F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[4, 1:14],
                        color='gold', lw=3)
            ax2_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                        F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)
        elif morocco_iceland == 'morocco':
            ax2_pp.axvline(x=diameters_aggreg_iceland.diam_mean[4], color='brown', linestyle='solid', linewidth=2,
                           zorder=0)
            ax2_pp.axvline(x=diameters_aggreg_iceland.diam_mean[14], color='brown', linestyle='solid', linewidth=2,
                           zorder=0)
            ax2_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[2:],
                        F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com.iloc[4, 2:], color='gold',
                        lw=3)
        ax2_pp.plot(x[min_bin_soil:max_bin_soil + 3], y_fit_wet_one_dlnd_renorm[min_bin_soil:max_bin_soil + 3],
                    label='Unimodal log-normal fit',
                    color='#90EE90', lw=2)
        #ax2_pp.plot(x[min_bin_soil:max_bin_soil + 3],
        #            y_fit_wet_tri_dlnd_mode2mode3_renorm[min_bin_soil:max_bin_soil + 3],
        #            label='Mode2+Mode3 trimodal log-normal fit',
        #            color='#FF69B4', lw=2)
        ax2_pp.set_xscale('log')
        ax2_pp.set_yscale('log')
        ax2_pp.set_ylim(10 ** (-4), 2.1)
        ax2_pp.set_xlim(0.6, 30)
        setup_axis(ax2_pp)
        ax2_pp.set_xticks([10 ** 0, 10 ** 1])
        ax2_pp.xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
        ax2_pp.xaxis.set_minor_formatter(NullFormatter())
        # Adjust y-axis label position for ax2_pp
        ax2_pp.tick_params(axis='y', which='both', pad=0.1)
        ax2_pp.tick_params(axis='x', which='both', pad=0.1)
        # Desactivate lines of minorticks
        ax2_pp.grid(which='minor', axis='x', linestyle=':', linewidth=0)  # No dibujar la línea
        ax2_pp.grid(which='minor', axis='y', linestyle=':', linewidth=0)  # No dibujar la línea

    # Soil volume limited size range DRY
    axs[1, 1].plot(x[min_bin_soil:max_bin_soil + 3],
                   surf_dry_renorm_mean_dlnd[min_bin_soil:max_bin_soil + 3],
                   label='Mean dry PSD top of sediment', color='black', linestyle='solid', lw=4)
    if morocco_iceland == 'iceland':
        axs[1, 1].axvline(x=diameters_aggreg_iceland.diam_mean[1], color='brown', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[1, 1].axvline(x=diameters_aggreg_iceland.diam_mean[11], color='brown', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[1, 1].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[4, 1:14],
                       color='gold', lw=3)
        axs[1, 1].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red',
                       lw=3)
    elif morocco_iceland == 'morocco':
        axs[1, 1].axvline(x=diameters_aggreg_iceland.diam_mean[4], color='brown', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[1, 1].axvline(x=diameters_aggreg_iceland.diam_mean[14], color='brown', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[1, 1].plot(diameters_aggreg_iceland.diam_mean.iloc[2:],
                       F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com.iloc[4, 2:], color='gold',
                       lw=3)
    axs[1, 1].plot(x[min_bin_soil:max_bin_soil + 3], y_fit_dry_one_dlnd_renorm[min_bin_soil:max_bin_soil + 3],
                   label='Unimodal log-normal fit',
                   color='#90EE90', lw=2)
    #axs[1, 1].plot(x[min_bin_soil:max_bin_soil + 3],
    #               y_fit_dry_tri_dlnd_mode2mode3_renorm[min_bin_soil:max_bin_soil + 3],
    #               label='Mode2+Mode3 trimodal log-normal fit',
    #               color='#FF69B4', lw=2)
    axs[1, 1].set_xscale('log')
    axs[1, 1].set_ylim(10 ** (-4), 2.1)
    if with_extra_plot==False:
        axs[1, 1].set_yscale('log')
        axs[1, 1].set_ylim(10 ** (-4), 10)
    axs[1, 1].set_xlim(0.6, 30)
    setup_axis(axs[1, 1])
    axs[1, 1].set_xticks([10 ** 0, 10 ** 1])
    axs[1, 1].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[1, 1].xaxis.set_minor_formatter(NullFormatter())
    axs[1, 1].set_xlabel('Mean diameter (µm)', fontsize=16)
    axs[1, 1].set_ylabel('Norm. dV/dlnD', fontsize=16)
    if with_extra_plot==True:
        # Create a second axis
        ax4_pp = axs[1, 1].inset_axes([0.16, 0.48, 0.5, 0.515])  # Definir una posición para el segundo eje
        ax4_pp.plot(x[min_bin_soil:max_bin_soil + 3],
                    surf_dry_renorm_mean_dlnd[min_bin_soil:max_bin_soil + 3],
                    label='Mean dry PSD top of sediment', color='black', linestyle='solid', lw=4)
        if morocco_iceland == 'iceland':
            ax4_pp.axvline(x=diameters_aggreg_iceland.diam_mean[1], color='brown', linestyle='solid', linewidth=2,
                           zorder=0)
            ax4_pp.axvline(x=diameters_aggreg_iceland.diam_mean[11], color='brown', linestyle='solid', linewidth=2,
                           zorder=0)
            ax4_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                        F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[4, 1:14],
                        color='gold', lw=3)
            ax4_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                        F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)
        elif morocco_iceland == 'morocco':
            ax4_pp.axvline(x=diameters_aggreg_iceland.diam_mean[4], color='brown', linestyle='solid', linewidth=2,
                           zorder=0)
            ax4_pp.axvline(x=diameters_aggreg_iceland.diam_mean[14], color='brown', linestyle='solid', linewidth=2,
                           zorder=0)
            ax4_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[2:],
                        F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com.iloc[4, 2:], color='gold',
                        lw=3)
        ax4_pp.plot(x[min_bin_soil:max_bin_soil + 3], y_fit_dry_one_dlnd_renorm[min_bin_soil:max_bin_soil + 3],
                    label='Unimodal log-normal fit',
                    color='#90EE90', lw=2)
        #ax4_pp.plot(x[min_bin_soil:max_bin_soil + 3],
        #            y_fit_dry_tri_dlnd_mode2mode3_renorm[min_bin_soil:max_bin_soil + 3],
        #            label='Mode2+Mode3 trimodal log-normal fit',
        #            color='#FF69B4', lw=2)

        ax4_pp.set_xscale('log')
        ax4_pp.set_yscale('log')
        ax4_pp.set_ylim(10 ** (-4), 2.1)
        ax4_pp.set_xlim(0.6, 30)
        setup_axis(ax4_pp)
        ax4_pp.set_xticks([10 ** 0, 10 ** 1])
        ax4_pp.xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
        ax4_pp.xaxis.set_minor_formatter(NullFormatter())
        # Adjust y-axis label position for ax2_pp
        ax4_pp.tick_params(axis='y', which='both', pad=0.1)
        ax4_pp.tick_params(axis='x', which='both', pad=0.1)
        # Desactivate lines of minorticks
        ax4_pp.grid(which='minor', axis='x', linestyle=':', linewidth=0)  # No dibujar la línea
        ax4_pp.grid(which='minor', axis='y', linestyle=':', linewidth=0)  # No dibujar la línea

    # Soil number limited size range WET
    axs[2, 0].plot(x[min_bin_soil:max_bin_soil + 3],
                   surf_wet_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil + 3],
                   label='Mean wet PSD top of sediment', color='black', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    if morocco_iceland == 'iceland':
        axs[2, 0].axvline(x=diameters_aggreg_iceland.diam_mean[1], color='brown', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[2, 0].axvline(x=diameters_aggreg_iceland.diam_mean[11], color='brown', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[2, 0].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[4, 1:14],
                       color='gold',
                       lw=3)
        axs[2, 0].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)
    elif morocco_iceland == 'morocco':
        axs[2, 0].axvline(x=diameters_aggreg_iceland.diam_mean[4], color='brown', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[2, 0].axvline(x=diameters_aggreg_iceland.diam_mean[14], color='brown', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[2, 0].plot(diameters_aggreg_iceland.diam_mean.iloc[2:],
                       F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com.iloc[4, 2:], color='gold',
                       lw=3)
    axs[2, 0].plot(x[min_bin_soil:max_bin_soil + 3], y_fit_nb_wet_one_dlnd_renorm[min_bin_soil:max_bin_soil + 3],
                   label='Unimodal log-normal fit',
                   color='#90EE90', lw=2)
    #axs[2, 1].plot(x[min_bin_soil:max_bin_soil + 3],
    #               y_fit_nb_wet_tri_dlnd_mode2mode3_renorm[min_bin_soil:max_bin_soil + 3],
    #               label='Mode2+Mode3 trimodal log-normal fit',
    #               color='#FF69B4', lw=2)
    axs[2, 0].set_xscale('log')
    axs[2, 0].set_ylim(10 ** (-4), 1.1)
    if with_extra_plot==False:
        axs[2, 0].set_yscale('log')
        axs[2, 0].set_ylim(10 ** (-4), 10)
    setup_axis(axs[2, 0])
    axs[2, 0].set_xlim(0.6, 30)
    axs[2, 0].set_xticks([10 ** 0, 10 ** 1])
    axs[2, 0].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[2, 0].xaxis.set_minor_formatter(NullFormatter())
    axs[2, 0].set_xlabel('Mean diameter (µm)', fontsize=16)
    axs[2, 0].set_ylabel('Norm. dN/dlnD', fontsize=16)
    if with_extra_plot==True:
        # Create a second axis
        ax5_pp = axs[2, 0].inset_axes([0.50, 0.53, 0.5, 0.45])  # Definir una posición para el segundo eje
        ax5_pp.plot(x[min_bin_soil:max_bin_soil + 3],
                    surf_wet_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil + 3],
                    label='Mean wet PSD top of sediment', color='black', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
        if morocco_iceland == 'iceland':
            ax5_pp.axvline(x=diameters_aggreg_iceland.diam_mean[1], color='brown', linestyle='solid', linewidth=2,
                           zorder=0)
            ax5_pp.axvline(x=diameters_aggreg_iceland.diam_mean[11], color='brown', linestyle='solid', linewidth=2,
                           zorder=0)
            ax5_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                        F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[4, 1:14], color='gold',
                        lw=3)
            ax5_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                        F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)
        elif morocco_iceland == 'morocco':
            ax5_pp.axvline(x=diameters_aggreg_iceland.diam_mean[4], color='brown', linestyle='solid', linewidth=2,
                           zorder=0)
            ax5_pp.axvline(x=diameters_aggreg_iceland.diam_mean[14], color='brown', linestyle='solid', linewidth=2,
                           zorder=0)
            ax5_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[2:],
                        F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com.iloc[4, 2:], color='gold',
                        lw=3)
        ax5_pp.plot(x[min_bin_soil:max_bin_soil + 3], y_fit_nb_wet_one_dlnd_renorm[min_bin_soil:max_bin_soil + 3],
                    label='Unimodal log-normal fit',
                    color='#90EE90', lw=2)
        #ax5_pp.plot(x[min_bin_soil:max_bin_soil + 3],
        #            y_fit_nb_wet_tri_dlnd_mode2mode3_renorm[min_bin_soil:max_bin_soil + 3],
        #            label='Mode2+Mode3 trimodal log-normal fit',
        #            color='#FF69B4', lw=2)

        ax5_pp.set_xscale('log')
        ax5_pp.set_yscale('log')
        ax5_pp.set_ylim(10 ** (-4), 1.1)
        setup_axis(ax5_pp)
        ax5_pp.set_xlim(0.6, 30)
        ax5_pp.set_xticks([10 ** 0, 10 ** 1])
        ax5_pp.xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
        ax5_pp.xaxis.set_minor_formatter(NullFormatter())
        # Adjust y-axis label position for ax2_pp
        ax5_pp.tick_params(axis='y', which='both', pad=0.1)
        ax5_pp.tick_params(axis='x', which='both', pad=0.1)
        # Desactivate lines of minorticks
        ax5_pp.grid(which='minor', axis='x', linestyle=':', linewidth=0)  # No dibujar la línea
        ax5_pp.grid(which='minor', axis='y', linestyle=':', linewidth=0)  # No dibujar la línea

    # Soil number limited size range DRY
    axs[2, 1].plot(x[min_bin_soil:max_bin_soil+3],
                   surf_dry_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil+3],
                   label='Mean dry PSD top of sediment', color='black', linestyle='solid', lw=4)
    if morocco_iceland == 'iceland':
        axs[2, 1].axvline(x=diameters_aggreg_iceland.diam_mean[1], color='brown', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[2, 1].axvline(x=diameters_aggreg_iceland.diam_mean[11], color='brown', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[2, 1].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[4, 1:14],
                       color='gold',
                       lw=3)
        axs[2, 1].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)
    elif morocco_iceland == 'morocco':
        axs[2, 1].axvline(x=diameters_aggreg_iceland.diam_mean[4], color='brown', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[2, 1].axvline(x=diameters_aggreg_iceland.diam_mean[14], color='brown', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[2, 1].plot(diameters_aggreg_iceland.diam_mean.iloc[2:],
                       F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com.iloc[4, 2:], color='gold',
                       lw=3)
    axs[2, 1].plot(x[min_bin_soil:max_bin_soil + 3], y_fit_nb_dry_one_dlnd_renorm[min_bin_soil:max_bin_soil + 3],
                   label='Unimodal log-normal fit',
                   color='#90EE90', lw=2)
    #axs[2, 2].plot(x[min_bin_soil:max_bin_soil + 3],
    #               y_fit_nb_dry_tri_dlnd_mode2mode3_renorm[min_bin_soil:max_bin_soil + 3],
    #               label='Mode2+Mode3 trimodal log-normal fit',
    #               color='#FF69B4', lw=2)
    axs[2, 1].set_xscale('log')
    axs[2, 1].set_ylim(10 ** (-4), 1.1)
    if with_extra_plot==False:
        axs[2, 1].set_yscale('log')
        axs[2, 1].set_ylim(10 ** (-4), 10)
    setup_axis(axs[2, 1])
    axs[2, 1].set_xlim(0.6, 30)
    axs[2, 1].set_xticks([10 ** 0, 10 ** 1])
    axs[2, 1].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[2, 1].xaxis.set_minor_formatter(NullFormatter())
    axs[2, 1].set_xlabel('Mean diameter (µm)', fontsize=16)
    axs[2, 1].set_ylabel('Norm. dN/dlnD', fontsize=16)
    if with_extra_plot==True:
        # Create a second axis
        ax6_pp = axs[2,1].inset_axes([0.50, 0.53, 0.5, 0.45])  # Definir una posición para el segundo eje
        ax6_pp.plot(x[min_bin_soil:max_bin_soil+3], surf_dry_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil+3],
                    label='Mean dry PSD top of sediment', color='black', linestyle='solid', lw=4)
        if morocco_iceland == 'iceland':
            ax6_pp.axvline(x=diameters_aggreg_iceland.diam_mean[1], color='brown', linestyle='solid', linewidth=2,
                           zorder=0)
            ax6_pp.axvline(x=diameters_aggreg_iceland.diam_mean[11], color='brown', linestyle='solid', linewidth=2,
                           zorder=0)
            ax6_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                        F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[4, 1:14], color='gold',
                        lw=3)
            ax6_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                        F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)
        elif morocco_iceland == 'morocco':
            ax6_pp.axvline(x=diameters_aggreg_iceland.diam_mean[4], color='brown', linestyle='solid', linewidth=2,
                           zorder=0)
            ax6_pp.axvline(x=diameters_aggreg_iceland.diam_mean[14], color='brown', linestyle='solid', linewidth=2,
                           zorder=0)
            ax6_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[2:],
                        F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com.iloc[4, 2:], color='gold',
                        lw=3)

        ax6_pp.plot(x[min_bin_soil:max_bin_soil + 3], y_fit_nb_dry_one_dlnd_renorm[min_bin_soil:max_bin_soil + 3],
                    label='Unimodal log-normal fit',
                    color='#90EE90', lw=2)
        #ax6_pp.plot(x[min_bin_soil:max_bin_soil + 3],
        #            y_fit_nb_dry_tri_dlnd_mode2mode3_renorm[min_bin_soil:max_bin_soil + 3],
        #            label='Mode2+Mode3 trimodal log-normal fit',
        #            color='#FF69B4', lw=2)

        ax6_pp.set_xscale('log')
        ax6_pp.set_yscale('log')
        ax6_pp.set_ylim(10 ** (-4), 1.1)
        setup_axis(ax6_pp)
        ax6_pp.set_xlim(0.6, 30)
        ax6_pp.set_xticks([10 ** 0, 10 ** 1])
        ax6_pp.xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
        ax6_pp.xaxis.set_minor_formatter(NullFormatter())
        # Adjust y-axis label position for ax2_pp
        ax6_pp.tick_params(axis='y', which='both', pad=0.1)
        ax6_pp.tick_params(axis='x', which='both', pad=0.1)
        # Desactivate lines of minorticks
        ax6_pp.grid(which='minor', axis='x', linestyle=':', linewidth=0)  # No dibujar la línea
        ax6_pp.grid(which='minor', axis='y', linestyle=':', linewidth=0)  # No dibujar la línea
    fig.text(0.235, 0.92, 'Wet PSDs', fontsize=22)
    fig.text(0.195, 0.89, 'Complete size range', fontsize=18)
    fig.text(0.21, 0.596, "Fidas' size range", fontsize=18)
    fig.text(0.675, 0.92, 'Dry PSDs', fontsize=22)
    fig.text(0.635, 0.89, 'Complete size range', fontsize=18)
    fig.text(0.657, 0.596, "Fidas' size range", fontsize=18)
    labels = [
            'Mean wet PSD top of sediment', 'Mean dry PSD top of sediment',
            'Unimodal log-normal fit',
            'Diff. flux u$_{*}$(ms⁻¹)∈(0.3,0.4]', 'Diff. flux u$_{*}$(ms⁻¹)∈(0.6,0.7]'
        ]
    l1 = Line2D([0, 1], [0.5, 0.5], linestyle=(0, (3, 1, 1, 1, 1, 1)), color='black', lw=4,
                path_effects=[pe.Stroke(linewidth=4, foreground='black')])
    l2 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='black', lw=4,
                path_effects=[pe.Stroke(linewidth=4, foreground='black')])
    l9 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='#90EE90', lw=2,
                path_effects=[pe.Stroke(linewidth=2, foreground='#90EE90')])
    #l10 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='#FF69B4', lw=2,
    #             path_effects=[pe.Stroke(linewidth=2, foreground='#FF69B4')])
    l11 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='gold', lw=3,
                 path_effects=[pe.Stroke(linewidth=3, foreground='gold')])
    l12 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='red', lw=3,
                 path_effects=[pe.Stroke(linewidth=3, foreground='red')])

    handles = [l1, l2, l9,l11, l12]

    # Add legend
    fig.legend(handles, labels, loc='lower center', ncol=3,
               bbox_to_anchor=(0.45, 0.001), fontsize=12,
               columnspacing=2, handlelength=3, handletextpad=0.3, labelspacing=0.6, frameon=False)
    fig.set_size_inches(14,15)
    fig.savefig(path_folder + name_file, bbox_inches='tight', dpi=200)

###Sensitivity plot with mode2+mode3 trimodal log-normal fit + unimodal fit
def plot_soil_psds_mode2plusmode3_sensitivity(x,diameters_aggreg_iceland,dlnd,surf_vol_fract,popt_wet_tri,y_fit_wet_one,y_fit_wet_tri_mode2mode3,
                                              surf_wet_renorm_mean_dlnd, min_bin_soil,max_bin_soil,F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com,
                                              y_fit_wet_one_dlnd_renorm,y_fit_wet_tri_dlnd_mode2mode3_renorm,popt_dry_tri,y_fit_dry_tri_mode2mode3,
                                              y_fit_dry_one,surf_dry_renorm_mean_dlnd,y_fit_dry_tri_dlnd_mode2mode3_renorm,y_fit_dry_one_dlnd_renorm,
                                              surf_wet_mean_nb_dlnd, y_fit_nb_wet_tri_mode2mode3_dlnd,y_fit_nb_wet_one_dlnd,surf_wet_renorm_mean_dlnd_nb,
                                              F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com,y_fit_nb_wet_one_dlnd_renorm,y_fit_nb_wet_tri_dlnd_mode2mode3_renorm,
                                              surf_dry_mean_nb_dlnd,y_fit_nb_dry_tri_mode2mode3_dlnd,y_fit_nb_dry_one_dlnd,surf_dry_renorm_mean_dlnd_nb,
                                              y_fit_nb_dry_tri_dlnd_mode2mode3_renorm,y_fit_nb_dry_one_dlnd_renorm,path_folder,sensivity_mode,name_file):
    #sensivity_mode can be "mode2" or "mode3" it represents the mode we alter
    plt.rc('ytick', labelsize=12)
    plt.rc('xtick', labelsize=12)
    fig, axs = plt.subplots(2, 4, figsize=(15, 10))
    # Soil volume whole range WET
    axs[0, 0].plot(x, ((surf_vol_fract['mean_surf_vol_frac_wet'][0]) / 100) / dlnd,
                   color='black', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)  # label='Mean wet PSD top of sediment'
    if sensivity_mode=='mode3':
        axs[0, 0].plot(x, log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.05*log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7]),
                       label='Mode2+0.05*Mode3 trimodal log-normal fit',
                       color='navy', lw=2)  # CC79A7
        axs[0, 0].plot(x, log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.1*log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7]),
                       label='Mode2+0.1*Mode3 trimodal log-normal fit',
                       color='blue', lw=2)  # CC79A7
        axs[0, 0].plot(x, log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.25*log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7]),
                       label='Mode2+0.25*Mode3 trimodal log-normal fit',
                       color='rebeccapurple', lw=2)  # CC79A7
        axs[0, 0].plot(x, log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.5*log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7]),
                       label='Mode2+0.5*Mode3 trimodal log-normal fit',
                       color='darkviolet', lw=2)  # CC79A7
        axs[0, 0].plot(x, y_fit_wet_tri_mode2mode3,
                       label='Mode2+Mode3 trimodal log-normal fit',
                       color='#FF69B4', lw=2)  # CC79A7
        axs[0, 0].plot(x, log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 2*log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7]),
                       label='Mode2+2*Mode3 trimodal log-normal fit',
                       color='salmon', lw=2)  # CC79A7
    elif sensivity_mode=='mode2':
        axs[0, 0].plot(x, (0.05*log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7]),
                       label='0.05*Mode2+Mode3 trimodal log-normal fit',
                       color='navy', lw=2)  # CC79A7

        axs[0, 0].plot(x, (0.1*log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7]),
                       label='0.1*Mode2+Mode3 trimodal log-normal fit',
                       color='blue', lw=2)  # CC79A7

        axs[0, 0].plot(x, (0.25*log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7]),
                       label='0.25*Mode2+Mode3 trimodal log-normal fit',
                       color='rebeccapurple', lw=2)  # CC79A7

        axs[0, 0].plot(x, (0.5*log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7]),
                       label='0.5*Mode2+Mode3 trimodal log-normal fit',
                       color='darkviolet', lw=2)  # CC79A7

        axs[0, 0].plot(x, (2*log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7]),
                       label='2*Mode2+Mode3 trimodal log-normal fit',
                       color='salmon', lw=2)  # CC79A7

    axs[0, 0].plot(x, y_fit_wet_one,
                       label='Unimodal log-normal fit',
                       color='#90EE90', lw=2)  ##6A3D9A
    #axs[0, 0].legend(fontsize=7, handlelength=0.8, handletextpad=0.1,loc='upper left')
    axs[0, 0].set_xscale('log')
    setup_axis(axs[0, 0])
    axs[0, 0].set_ylim(0, 0.7)
    axs[0, 0].set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
    axs[0, 0].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[0, 0].xaxis.set_minor_formatter(NullFormatter())
    axs[0, 0].set_xlabel('Mean diameter (µm)', fontsize=12)
    axs[0, 0].set_ylabel('Norm. dV/dlnD', fontsize=12)

    # Soil volume limited size range WET
    axs[0, 1].axvline(x=diameters_aggreg_iceland.diam_mean[1], color='khaki', linestyle='solid', linewidth=2, zorder=0)
    axs[0, 1].axvline(x=diameters_aggreg_iceland.diam_mean[11], color='khaki', linestyle='solid', linewidth=2, zorder=0)
    axs[0, 1].plot(x[min_bin_soil:max_bin_soil + 3],
                   surf_wet_renorm_mean_dlnd[min_bin_soil:max_bin_soil + 3],
                   label='Mean wet PSD top of sediment', color='black', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    if sensivity_mode=='mode3':
        axs[0, 1].plot(x[min_bin_soil:max_bin_soil + 3],
               (((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.05*log_normal(x, popt_wet_tri[5],
                                                                                   popt_wet_tri[6],
                                                                                   popt_wet_tri[7])) / (
                   (log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.05*log_normal(x, popt_wet_tri[5],
                                                                                   popt_wet_tri[6],
                                                                                   popt_wet_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
               min_bin_soil:max_bin_soil + 3],
               label='Mode2+0.05*Mode3 trimodal log-normal fit',
               color='navy', lw=2)
        axs[0, 1].plot(x[min_bin_soil:max_bin_soil + 3],
               (((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.1*log_normal(x, popt_wet_tri[5],
                                                                                   popt_wet_tri[6],
                                                                                   popt_wet_tri[7])) / (
                   (log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.1*log_normal(x, popt_wet_tri[5],
                                                                                   popt_wet_tri[6],
                                                                                   popt_wet_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
               min_bin_soil:max_bin_soil + 3],
               label='Mode2+0.1*Mode3 trimodal log-normal fit',
               color='blue', lw=2)
        axs[0, 1].plot(x[min_bin_soil:max_bin_soil + 3],
               (((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.25*log_normal(x, popt_wet_tri[5],
                                                                                   popt_wet_tri[6],
                                                                                   popt_wet_tri[7])) / (
                   (log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.25*log_normal(x, popt_wet_tri[5],
                                                                                   popt_wet_tri[6],
                                                                                   popt_wet_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
               min_bin_soil:max_bin_soil + 3],
               label='Mode2+0.25*Mode3 trimodal log-normal fit',
               color='rebeccapurple', lw=2)
        axs[0, 1].plot(x[min_bin_soil:max_bin_soil + 3],
               (((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.5*log_normal(x, popt_wet_tri[5],
                                                                                   popt_wet_tri[6],
                                                                                   popt_wet_tri[7])) / (
                   (log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.5*log_normal(x, popt_wet_tri[5],
                                                                                   popt_wet_tri[6],
                                                                                   popt_wet_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
               min_bin_soil:max_bin_soil + 3],
               label='Mode2+0.5*Mode3 trimodal log-normal fit',
               color='darkviolet', lw=2)
        axs[0, 1].plot(x[min_bin_soil:max_bin_soil + 3],
               y_fit_wet_tri_dlnd_mode2mode3_renorm[min_bin_soil:max_bin_soil + 3],
               label='Mode2+Mode3 trimodal log-normal fit',
               color='#FF69B4', lw=2)
        axs[0, 1].plot(x[min_bin_soil:max_bin_soil + 3],
               (((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 2*log_normal(x, popt_wet_tri[5],
                                                                                   popt_wet_tri[6],
                                                                                   popt_wet_tri[7])) / (
                   (log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 2*log_normal(x, popt_wet_tri[5],
                                                                                   popt_wet_tri[6],
                                                                                   popt_wet_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
               min_bin_soil:max_bin_soil + 3],
               label='Mode2+2*Mode3 trimodal log-normal fit',
               color='salmon', lw=2)
    if sensivity_mode=='mode2':
        axs[0, 1].plot(x[min_bin_soil:max_bin_soil + 3],
                       (((0.05*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) / (
                           (0.05*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
                       min_bin_soil:max_bin_soil + 3],
                       label='0.05*Mode2+Mode3 trimodal log-normal fit',
                       color='navy', lw=2)

        axs[0, 1].plot(x[min_bin_soil:max_bin_soil + 3],
                       (((0.1*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) / (
                           (0.1*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
                       min_bin_soil:max_bin_soil + 3],
                       label='0.1*Mode2+Mode3 trimodal log-normal fit',
                       color='blue', lw=2)

        axs[0, 1].plot(x[min_bin_soil:max_bin_soil + 3],
                       (((0.25*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) / (
                           (0.25*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
                       min_bin_soil:max_bin_soil + 3],
                       label='0.25*Mode2+Mode3 trimodal log-normal fit',
                       color='rebeccapurple', lw=2)

        axs[0, 1].plot(x[min_bin_soil:max_bin_soil + 3],
                       (((0.5*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) / (
                           (0.5*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
                       min_bin_soil:max_bin_soil + 3],
                       label='0.5*Mode2+Mode3 trimodal log-normal fit',
                       color='darkviolet', lw=2)


        axs[0, 1].plot(x[min_bin_soil:max_bin_soil + 3],
                       (((2*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) / (
                           (2*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
                       min_bin_soil:max_bin_soil + 3],
                       label='2*Mode2+Mode3 trimodal log-normal fit',
                       color='salmon', lw=2)
    axs[0, 1].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                   F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[3, 1:14], color='lightseagreen',
                   lw=3)
    axs[0, 1].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                   F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)
    axs[0, 1].plot(x[min_bin_soil:max_bin_soil + 3], y_fit_wet_one_dlnd_renorm[min_bin_soil:max_bin_soil + 3],
                   label='Unimodal log-normal fit',
                   color='#90EE90', lw=2)
    axs[0, 1].set_xscale('log')
    axs[0, 1].set_ylim(10 ** (-4), 2.1)
    axs[0, 1].set_xlim(0.6, 30)
    setup_axis(axs[0, 1])
    axs[0, 1].set_xticks([10 ** 0, 10 ** 1])
    axs[0, 1].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[0, 1].xaxis.set_minor_formatter(NullFormatter())
    axs[0, 1].set_xlabel('Mean diameter (µm)', fontsize=12)
    # Create a second axis
    ax2_pp = axs[0, 1].inset_axes([0.19, 0.55, 0.5, 0.45])  # Definir una posición para el segundo eje
    ax2_pp.axvline(x=diameters_aggreg_iceland.diam_mean[1], color='khaki', linestyle='solid', linewidth=2, zorder=0)
    ax2_pp.axvline(x=diameters_aggreg_iceland.diam_mean[11], color='khaki', linestyle='solid', linewidth=2, zorder=0)
    ax2_pp.plot(x[min_bin_soil:max_bin_soil], surf_wet_renorm_mean_dlnd[min_bin_soil:max_bin_soil],
                label='Mean wet PSD top of sediment', color='black', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    if sensivity_mode=='mode2':
        ax2_pp.plot(x[min_bin_soil:max_bin_soil + 3],
                       (((0.05*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) / (
                           (0.05*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
                       min_bin_soil:max_bin_soil + 3],
                       label='0.05*Mode2+Mode3 trimodal log-normal fit',
                       color='navy', lw=2)
        ax2_pp.plot(x[min_bin_soil:max_bin_soil + 3],
                       (((0.1*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) / (
                           (0.1*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
                       min_bin_soil:max_bin_soil + 3],
                       label='0.1*Mode2+Mode3 trimodal log-normal fit',
                       color='blue', lw=2)
        ax2_pp.plot(x[min_bin_soil:max_bin_soil + 3],
                       (((0.25*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) / (
                           (0.25*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
                       min_bin_soil:max_bin_soil + 3],
                       label='0.25*Mode2+Mode3 trimodal log-normal fit',
                       color='rebeccapurple', lw=2)
        ax2_pp.plot(x[min_bin_soil:max_bin_soil + 3],
                       (((0.5*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) / (
                           (0.5*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
                       min_bin_soil:max_bin_soil + 3],
                       label='0.5*Mode2+Mode3 trimodal log-normal fit',
                       color='darkviolet', lw=2)
        ax2_pp.plot(x[min_bin_soil:max_bin_soil + 3],
                       y_fit_wet_tri_dlnd_mode2mode3_renorm[min_bin_soil:max_bin_soil + 3],
                       label='Mode2+Mode3 trimodal log-normal fit',
                       color='#FF69B4', lw=2)
        ax2_pp.plot(x[min_bin_soil:max_bin_soil + 3],
                       (((2*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) / (
                           (2*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
                       min_bin_soil:max_bin_soil + 3],
                       label='2*Mode2+Mode3 trimodal log-normal fit',
                       color='salmon', lw=2)
    elif sensivity_mode=='mode3':
        ax2_pp.plot(x[min_bin_soil:max_bin_soil + 3],
           (((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.05*log_normal(x, popt_wet_tri[5],
                                                                               popt_wet_tri[6],
                                                                               popt_wet_tri[7])) / (
               (log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.05*log_normal(x, popt_wet_tri[5],
                                                                               popt_wet_tri[6],
                                                                               popt_wet_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
           min_bin_soil:max_bin_soil + 3],
           label='Mode2+0.05*Mode3 trimodal log-normal fit',
           color='navy', lw=2)
        ax2_pp.plot(x[min_bin_soil:max_bin_soil + 3],
               (((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.1*log_normal(x, popt_wet_tri[5],
                                                                                   popt_wet_tri[6],
                                                                                   popt_wet_tri[7])) / (
                   (log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.1*log_normal(x, popt_wet_tri[5],
                                                                                   popt_wet_tri[6],
                                                                                   popt_wet_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
               min_bin_soil:max_bin_soil + 3],
               label='Mode2+0.1*Mode3 trimodal log-normal fit',
               color='blue', lw=2)
        ax2_pp.plot(x[min_bin_soil:max_bin_soil + 3],
               (((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.25*log_normal(x, popt_wet_tri[5],
                                                                                   popt_wet_tri[6],
                                                                                   popt_wet_tri[7])) / (
                   (log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.25*log_normal(x, popt_wet_tri[5],
                                                                                   popt_wet_tri[6],
                                                                                   popt_wet_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
               min_bin_soil:max_bin_soil + 3],
               label='Mode2+0.25*Mode3 trimodal log-normal fit',
               color='rebeccapurple', lw=2)
        ax2_pp.plot(x[min_bin_soil:max_bin_soil + 3],
               (((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.5*log_normal(x, popt_wet_tri[5],
                                                                                   popt_wet_tri[6],
                                                                                   popt_wet_tri[7])) / (
                   (log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.5*log_normal(x, popt_wet_tri[5],
                                                                                   popt_wet_tri[6],
                                                                                   popt_wet_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
               min_bin_soil:max_bin_soil + 3],
               label='Mode2+0.5*Mode3 trimodal log-normal fit',
               color='darkviolet', lw=2)
        ax2_pp.plot(x[min_bin_soil:max_bin_soil + 3],
               y_fit_wet_tri_dlnd_mode2mode3_renorm[min_bin_soil:max_bin_soil + 3],
               label='Mode2+Mode3 trimodal log-normal fit',
               color='#FF69B4', lw=2)
        ax2_pp.plot(x[min_bin_soil:max_bin_soil + 3],
               (((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 2*log_normal(x, popt_wet_tri[5],
                                                                                   popt_wet_tri[6],
                                                                                   popt_wet_tri[7])) / (
                   (log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 2*log_normal(x, popt_wet_tri[5],
                                                                                   popt_wet_tri[6],
                                                                                   popt_wet_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
               min_bin_soil:max_bin_soil + 3],
               label='Mode2+2*Mode3 trimodal log-normal fit',
               color='salmon', lw=2)

    ax2_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[3, 1:14], color='lightseagreen', lw=3)
    ax2_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)
    ax2_pp.plot(x[min_bin_soil:max_bin_soil + 3], y_fit_wet_one_dlnd_renorm[min_bin_soil:max_bin_soil + 3],
                label='Unimodal log-normal fit',
                color='#90EE90', lw=2)
    ax2_pp.set_xscale('log')
    ax2_pp.set_yscale('log')
    ax2_pp.set_ylim(10 ** (-4), 2.1)
    ax2_pp.set_xlim(0.6, 30)
    setup_axis(ax2_pp)
    ax2_pp.set_xticks([10 ** 0, 10 ** 1])
    ax2_pp.xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    ax2_pp.xaxis.set_minor_formatter(NullFormatter())
    # Adjust y-axis label position for ax2_pp
    ax2_pp.tick_params(axis='y', which='both', pad=0.1)
    ax2_pp.tick_params(axis='x', which='both', pad=0.1)
    # Desactivate lines of minorticks
    ax2_pp.grid(which='minor', axis='x', linestyle=':', linewidth=0)  # No dibujar la línea
    ax2_pp.grid(which='minor', axis='y', linestyle=':', linewidth=0)  # No dibujar la línea

    # Soil volume whole range DRY
    axs[0, 2].plot(x, ((surf_vol_fract['mean_surf_vol_frac_dry'][0]) / 100) / dlnd,
                   color='black', linestyle='solid', lw=4)  # label='Mean dry PSD top of sediment',
    if sensivity_mode=='mode2':
        axs[0, 2].plot(x, (0.05*log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7]),
                       label='0.05*Mode2+Mode3 trimodal log-normal fit',
                       color='navy', lw=2)  # CC79A7
        axs[0, 2].plot(x, (0.1*log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7]),
                       label='0.1*Mode2+Mode3 trimodal log-normal fit',
                       color='blue', lw=2)  # CC79A7
        axs[0, 2].plot(x, (0.25*log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7]),
                       label='0.25*Mode2+Mode3 trimodal log-normal fit',
                       color='rebeccapurple', lw=2)  # CC79A7
        axs[0, 2].plot(x, (0.5*log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7]),
                       label='0.5*Mode2+Mode3 trimodal log-normal fit',
                       color='darkviolet', lw=2)  # CC79A7
        axs[0, 2].plot(x, y_fit_dry_tri_mode2mode3,
                       label='Mode2+Mode3 trimodal log-normal fit',
                       color='#FF69B4', lw=2)  # CC79A7
        axs[0, 2].plot(x, (2*log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7]),
                       label='2*Mode2+Mode3 trimodal log-normal fit',
                       color='salmon', lw=2)  # CC79A7
    elif sensivity_mode=='mode3':
        axs[0, 2].plot(x, log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.05*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7]),
                       label='Mode2+0.05*Mode3 trimodal log-normal fit',
                       color='navy', lw=2)  # CC79A7
        axs[0, 2].plot(x, log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.1*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7]),
                       label='Mode2+0.1*Mode3 trimodal log-normal fit',
                       color='blue', lw=2)  # CC79A7
        axs[0, 2].plot(x, log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.25*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7]),
                       label='0.25*Mode2+Mode3 trimodal log-normal fit',
                       color='rebeccapurple', lw=2)  # CC79A7
        axs[0, 2].plot(x, log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.5*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7]),
                       label='Mode2+0.5*Mode3 trimodal log-normal fit',
                       color='darkviolet', lw=2)  # CC79A7
        axs[0, 2].plot(x, y_fit_dry_tri_mode2mode3,
                       label='Mode2+Mode3 trimodal log-normal fit',
                       color='#FF69B4', lw=2)  # CC79A7
        axs[0, 2].plot(x, log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 2*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7]),
                       label='Mode2+2*Mode3 trimodal log-normal fit',
                       color='salmon', lw=2)  # CC79A7

    axs[0, 2].plot(x, y_fit_dry_one,
                   label='Unimodal log-normal fit',
                   color='#90EE90', lw=2)
    #axs[0, 2].legend(fontsize=7, handlelength=0.8, handletextpad=0.1,loc='upper left')
    axs[0, 2].set_xscale('log')
    setup_axis(axs[0, 2])
    axs[0, 2].set_ylim(0, 0.7)
    axs[0, 2].set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
    axs[0, 2].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[0, 2].xaxis.set_minor_formatter(NullFormatter())
    axs[0, 2].set_xlabel('Mean diameter (µm)', fontsize=12)
    # Soil volume limited size range DRY
    axs[0, 3].axvline(x=diameters_aggreg_iceland.diam_mean[1], color='khaki', linestyle='solid', linewidth=2,
                      zorder=0)
    axs[0, 3].axvline(x=diameters_aggreg_iceland.diam_mean[11], color='khaki', linestyle='solid', linewidth=2,
                      zorder=0)
    axs[0, 3].plot(x[min_bin_soil:max_bin_soil + 3],
                   surf_dry_renorm_mean_dlnd[min_bin_soil:max_bin_soil + 3],
                   label='Mean dry PSD top of sediment', color='black', linestyle='solid', lw=4)
    if sensivity_mode=='mode2':
        axs[0, 3].plot(x[min_bin_soil:max_bin_soil + 3],
                       (((0.05*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) / (
                           (0.05*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
                       min_bin_soil:max_bin_soil + 3],
                       label='0.05*Mode2+Mode3 trimodal log-normal fit',
                       color='navy', lw=2)
        axs[0, 3].plot(x[min_bin_soil:max_bin_soil + 3],
                       (((0.1*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) / (
                           (0.1*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
                       min_bin_soil:max_bin_soil + 3],
                       label='0.1*Mode2+Mode3 trimodal log-normal fit',
                       color='blue', lw=2)
        axs[0, 3].plot(x[min_bin_soil:max_bin_soil + 3],
                       (((0.25*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) / (
                           (0.25*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
                       min_bin_soil:max_bin_soil + 3],
                       label='0.25*Mode2+Mode3 trimodal log-normal fit',
                       color='rebeccapurple', lw=2)
        axs[0, 3].plot(x[min_bin_soil:max_bin_soil + 3],
                       (((0.5*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) / (
                           (0.5*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
                       min_bin_soil:max_bin_soil + 3],
                       label='0.5*Mode2+Mode3 trimodal log-normal fit',
                       color='darkviolet', lw=2)
        axs[0, 3].plot(x[min_bin_soil:max_bin_soil + 3],
                       y_fit_dry_tri_dlnd_mode2mode3_renorm[min_bin_soil:max_bin_soil + 3],
                       label='Mode2+Mode3 trimodal log-normal fit',
                       color='#FF69B4', lw=2)
        axs[0, 3].plot(x[min_bin_soil:max_bin_soil + 3],
                       (((2*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) / (
                           (2*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
                       min_bin_soil:max_bin_soil + 3],
                       label='2*Mode2+Mode3 trimodal log-normal fit',
                       color='salmon', lw=2)
    elif sensivity_mode=='mode3':
        axs[0, 3].plot(x[min_bin_soil:max_bin_soil + 3],
                       (((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.05*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) / (
                           (log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.05*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
                       min_bin_soil:max_bin_soil + 3],
                       label='Mode2+0.05*Mode3 trimodal log-normal fit',
                       color='navy', lw=2)
        axs[0, 3].plot(x[min_bin_soil:max_bin_soil + 3],
                       (((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.1*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) / (
                           (log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.1*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
                       min_bin_soil:max_bin_soil + 3],
                       label='Mode2+0.1*Mode3 trimodal log-normal fit',
                       color='blue', lw=2)
        axs[0, 3].plot(x[min_bin_soil:max_bin_soil + 3],
                       (((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.25*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) / (
                           (log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.25*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
                       min_bin_soil:max_bin_soil + 3],
                       label='0.25*Mode2+Mode3 trimodal log-normal fit',
                       color='rebeccapurple', lw=2)
        axs[0, 3].plot(x[min_bin_soil:max_bin_soil + 3],
                       (((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.5*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) / (
                           (log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.5*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
                       min_bin_soil:max_bin_soil + 3],
                       label='0.5*Mode2+Mode3 trimodal log-normal fit',
                       color='darkviolet', lw=2)
        axs[0, 3].plot(x[min_bin_soil:max_bin_soil + 3],
                       y_fit_dry_tri_dlnd_mode2mode3_renorm[min_bin_soil:max_bin_soil + 3],
                       label='Mode2+Mode3 trimodal log-normal fit',
                       color='#FF69B4', lw=2)
        axs[0, 3].plot(x[min_bin_soil:max_bin_soil + 3],
                       (((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 2*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) / (
                           (log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 2*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
                       min_bin_soil:max_bin_soil + 3],
                       label='Mode2+2*Mode3 trimodal log-normal fit',
                       color='salmon', lw=2)
    axs[0, 3].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                   F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[3, 1:14], color='lightseagreen',
                   lw=3)
    axs[0, 3].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                   F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)

    axs[0, 3].plot(x[min_bin_soil:max_bin_soil + 3], y_fit_dry_one_dlnd_renorm[min_bin_soil:max_bin_soil + 3],
                   label='Unimodal log-normal fit',
                   color='#90EE90', lw=2)

    axs[0, 3].set_xscale('log')
    axs[0, 3].set_ylim(10 ** (-4), 2.1)
    axs[0, 3].set_xlim(0.6, 30)
    setup_axis(axs[0, 3])
    axs[0, 3].set_xticks([10 ** 0, 10 ** 1])
    axs[0, 3].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[0, 3].xaxis.set_minor_formatter(NullFormatter())
    axs[0, 3].set_xlabel('Mean diameter (µm)', fontsize=12)
    # Create a second axis
    ax4_pp = axs[0, 3].inset_axes([0.19, 0.55, 0.5, 0.45])  # Definir una posición para el segundo eje
    ax4_pp.axvline(x=diameters_aggreg_iceland.diam_mean[1], color='khaki', linestyle='solid', linewidth=2,
                   zorder=0)
    ax4_pp.axvline(x=diameters_aggreg_iceland.diam_mean[11], color='khaki', linestyle='solid', linewidth=2,
                   zorder=0)
    ax4_pp.plot(x[min_bin_soil:max_bin_soil + 3],
                surf_dry_renorm_mean_dlnd[min_bin_soil:max_bin_soil + 3],
                label='Mean dry PSD top of sediment', color='black', linestyle='solid', lw=4)
    if sensivity_mode=='mode2':
        ax4_pp.plot(x[min_bin_soil:max_bin_soil + 3],
                       (((0.05*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) / (
                           (0.05*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
                       min_bin_soil:max_bin_soil + 3],
                       label='0.05*Mode2+Mode3 trimodal log-normal fit',
                       color='navy', lw=2)
        ax4_pp.plot(x[min_bin_soil:max_bin_soil + 3],
                       (((0.1*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) / (
                           (0.1*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
                       min_bin_soil:max_bin_soil + 3],
                       label='0.1*Mode2+Mode3 trimodal log-normal fit',
                       color='blue', lw=2)
        ax4_pp.plot(x[min_bin_soil:max_bin_soil + 3],
                       (((0.25*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) / (
                           (0.25*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
                       min_bin_soil:max_bin_soil + 3],
                       label='0.25*Mode2+Mode3 trimodal log-normal fit',
                       color='rebeccapurple', lw=2)
        ax4_pp.plot(x[min_bin_soil:max_bin_soil + 3],
                       (((0.5*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) / (
                           (0.5*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
                       min_bin_soil:max_bin_soil + 3],
                       label='0.5*Mode2+Mode3 trimodal log-normal fit',
                       color='darkviolet', lw=2)
        ax4_pp.plot(x[min_bin_soil:max_bin_soil + 3],
                       y_fit_dry_tri_dlnd_mode2mode3_renorm[min_bin_soil:max_bin_soil + 3],
                       label='Mode2+Mode3 trimodal log-normal fit',
                       color='#FF69B4', lw=2)
        ax4_pp.plot(x[min_bin_soil:max_bin_soil + 3],
                       (((2*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) / (
                           (2*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
                       min_bin_soil:max_bin_soil + 3],
                       label='2*Mode2+Mode3 trimodal log-normal fit',
                       color='salmon', lw=2)
    elif sensivity_mode=='mode3':
        ax4_pp.plot(x[min_bin_soil:max_bin_soil + 3],
                       (((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.05*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) / (
                           (log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.05*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
                       min_bin_soil:max_bin_soil + 3],
                       label='Mode2+0.05*Mode3 trimodal log-normal fit',
                       color='navy', lw=2)
        ax4_pp.plot(x[min_bin_soil:max_bin_soil + 3],
                       (((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.1*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) / (
                           (log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.1*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
                       min_bin_soil:max_bin_soil + 3],
                       label='Mode2+0.1*Mode3 trimodal log-normal fit',
                       color='blue', lw=2)
        ax4_pp.plot(x[min_bin_soil:max_bin_soil + 3],
                       (((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.25*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) / (
                           (log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.25*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
                       min_bin_soil:max_bin_soil + 3],
                       label='0.25*Mode2+Mode3 trimodal log-normal fit',
                       color='rebeccapurple', lw=2)
        ax4_pp.plot(x[min_bin_soil:max_bin_soil + 3],
                       (((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.5*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) / (
                           (log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.5*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
                       min_bin_soil:max_bin_soil + 3],
                       label='0.5*Mode2+Mode3 trimodal log-normal fit',
                       color='darkviolet', lw=2)
        ax4_pp.plot(x[min_bin_soil:max_bin_soil + 3],
                       y_fit_dry_tri_dlnd_mode2mode3_renorm[min_bin_soil:max_bin_soil + 3],
                       label='Mode2+Mode3 trimodal log-normal fit',
                       color='#FF69B4', lw=2)
        ax4_pp.plot(x[min_bin_soil:max_bin_soil + 3],
                       (((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 2*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) / (
                           (log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 2*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7]))[min_bin_soil:max_bin_soil].sum())) / dlnd)[
                       min_bin_soil:max_bin_soil + 3],
                       label='Mode2+2*Mode3 trimodal log-normal fit',
                       color='salmon', lw=2)

    ax4_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[3, 1:14], color='lightseagreen', lw=3)
    ax4_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)
    ax4_pp.plot(x[min_bin_soil:max_bin_soil + 3], y_fit_dry_one_dlnd_renorm[min_bin_soil:max_bin_soil + 3],
                label='Unimodal log-normal fit',
                color='#90EE90', lw=2)
    ax4_pp.set_xscale('log')
    ax4_pp.set_yscale('log')
    ax4_pp.set_ylim(10 ** (-4), 2.1)
    ax4_pp.set_xlim(0.6, 30)
    setup_axis(ax4_pp)
    ax4_pp.set_xticks([10 ** 0, 10 ** 1])
    ax4_pp.xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    ax4_pp.xaxis.set_minor_formatter(NullFormatter())
    # Adjust y-axis label position for ax2_pp
    ax4_pp.tick_params(axis='y', which='both', pad=0.1)
    ax4_pp.tick_params(axis='x', which='both', pad=0.1)
    # Desactivate lines of minorticks
    ax4_pp.grid(which='minor', axis='x', linestyle=':', linewidth=0)  # No dibujar la línea
    ax4_pp.grid(which='minor', axis='y', linestyle=':', linewidth=0)  # No dibujar la línea

    # Soil number whole range WET
    axs[1, 0].plot(x, surf_wet_mean_nb_dlnd,
                   label='Mean wet PSD top of sediment', color='black', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    if sensivity_mode=='mode2':
        axs[1, 0].plot(x, ((((0.05*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((0.05*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3))).sum())/dlnd,
                       label='0.05*Mode2+Mode3 trimodal log-normal fit',
                       color='navy', lw=2)
        axs[1, 0].plot(x, ((((0.1*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((0.1*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3))).sum())/dlnd,
                       label='0.1*Mode2+Mode3 trimodal log-normal fit',
                       color='blue', lw=2)
        axs[1, 0].plot(x, ((((0.25*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((0.25*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3))).sum())/dlnd,
                       label='0.25*Mode2+Mode3 trimodal log-normal fit',
                       color='rebeccapurple', lw=2)
        axs[1, 0].plot(x, ((((0.5*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((0.5*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3))).sum())/dlnd,
                       label='0.5*Mode2+Mode3 trimodal log-normal fit',
                       color='darkviolet', lw=2)
        axs[1, 0].plot(x, y_fit_nb_wet_tri_mode2mode3_dlnd,
                       label='Mode2+Mode3 trimodal log-normal fit',
                       color='#FF69B4', lw=2)
        axs[1, 0].plot(x, ((((2*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((2*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3))).sum())/dlnd,
                       label='2*Mode2+Mode3 trimodal log-normal fit',
                       color='salmon', lw=2)
        axs[1, 0].plot(x, y_fit_nb_wet_one_dlnd,
                       label='Unimodal log-normal fit',
                       color='#90EE90', lw=2)
    elif sensivity_mode=='mode3':
        axs[1, 0].plot(x, ((((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.05*log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.05*log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3))).sum())/dlnd,
                       label='Mode2+0.05*Mode3 trimodal log-normal fit',
                       color='navy', lw=2)
        axs[1, 0].plot(x, ((((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.1*log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.1*log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3))).sum())/dlnd,
                       label='Mode2+0.1*Mode3 trimodal log-normal fit',
                       color='blue', lw=2)
        axs[1, 0].plot(x, ((((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.25*log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.25*log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3))).sum())/dlnd,
                       label='Mode2+0.25*Mode3 trimodal log-normal fit',
                       color='rebeccapurple', lw=2)
        axs[1, 0].plot(x, ((((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.5*log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.5*log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3))).sum())/dlnd,
                       label='Mode2+0.5*Mode3 trimodal log-normal fit',
                       color='darkviolet', lw=2)
        axs[1, 0].plot(x, y_fit_nb_wet_tri_mode2mode3_dlnd,
                       label='Mode2+Mode3 trimodal log-normal fit',
                       color='#FF69B4', lw=2)
        axs[1, 0].plot(x, ((((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 2*log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 2*log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3))).sum())/dlnd,
                       label='Mode2+2*Mode3 trimodal log-normal fit',
                       color='salmon', lw=2)
    axs[1, 0].plot(x, y_fit_nb_wet_one_dlnd,
                   label='Unimodal log-normal fit',
                   color='#90EE90', lw=2)
    axs[1, 0].set_xscale('log')
    setup_axis(axs[1, 0])
    axs[1, 0].set_ylim(0, 1.6)
    axs[1, 0].set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
    axs[1, 0].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[1, 0].xaxis.set_minor_formatter(NullFormatter())
    axs[1, 0].set_xlabel('Mean diameter (µm)', fontsize=12)
    axs[1, 0].set_ylabel('Norm. dN/dlnD', fontsize=12)
    # Soil number limited size range WET
    axs[1, 1].axvline(x=diameters_aggreg_iceland.diam_mean[1], color='khaki', linestyle='solid', linewidth=2, zorder=0)
    axs[1, 1].axvline(x=diameters_aggreg_iceland.diam_mean[11], color='khaki', linestyle='solid', linewidth=2, zorder=0)
    axs[1, 1].plot(x[min_bin_soil:max_bin_soil + 3],
                   surf_wet_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil + 3],
                   label='Mean wet PSD top of sediment', color='black', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    if sensivity_mode=='mode2':
        axs[1, 1].plot(x[min_bin_soil:max_bin_soil + 3], (((((0.05*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((0.05*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='0.05*Mode2+Mode3 trimodal log-normal fit',
                       color='navy', lw=2)
        axs[1, 1].plot(x[min_bin_soil:max_bin_soil + 3], (((((0.1*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((0.1*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='0.1*Mode2+Mode3 trimodal log-normal fit',
                       color='blue', lw=2)
        axs[1, 1].plot(x[min_bin_soil:max_bin_soil + 3], (((((0.25*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((0.25*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='0.25*Mode2+Mode3 trimodal log-normal fit',
                       color='rebeccapurple', lw=2)
        axs[1, 1].plot(x[min_bin_soil:max_bin_soil + 3], (((((0.5*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((0.5*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='0.5*Mode2+Mode3 trimodal log-normal fit',
                       color='darkviolet', lw=2)
        axs[1, 1].plot(x[min_bin_soil:max_bin_soil + 3], y_fit_nb_wet_tri_dlnd_mode2mode3_renorm[min_bin_soil:max_bin_soil + 3],
                       label='Mode2+Mode3 trimodal log-normal fit',
                       color='#FF69B4', lw=2)
        axs[1, 1].plot(x[min_bin_soil:max_bin_soil + 3], (((((2*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((2*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='2*Mode2+Mode3 trimodal log-normal fit',
                       color='salmon', lw=2)
    elif sensivity_mode=='mode3':
        axs[1, 1].plot(x[min_bin_soil:max_bin_soil + 3], (((((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.05*log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.05*log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='Mode2+0.05*Mode3 trimodal log-normal fit',
                       color='navy', lw=2)
        axs[1, 1].plot(x[min_bin_soil:max_bin_soil + 3], (((((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.1*log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.1*log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='Mode2+0.1*Mode3 trimodal log-normal fit',
                       color='blue', lw=2)
        axs[1, 1].plot(x[min_bin_soil:max_bin_soil + 3], (((((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.25*log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.25*log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='Mode2+0.25*Mode3 trimodal log-normal fit',
                       color='rebeccapurple', lw=2)
        axs[1, 1].plot(x[min_bin_soil:max_bin_soil + 3], (((((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.5*log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.5*log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='Mode2+0.5*Mode3 trimodal log-normal fit',
                       color='darkviolet', lw=2)
        axs[1, 1].plot(x[min_bin_soil:max_bin_soil + 3], y_fit_nb_wet_tri_dlnd_mode2mode3_renorm[min_bin_soil:max_bin_soil + 3],
                       label='Mode2+Mode3 trimodal log-normal fit',
                       color='#FF69B4', lw=2)
        axs[1, 1].plot(x[min_bin_soil:max_bin_soil + 3], (((((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 2*log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 2*log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='Mode2+2*Mode3 trimodal log-normal fit',
                       color='salmon', lw=2)
    axs[1, 1].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                   F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[3, 1:14], color='lightseagreen',
                   lw=3)
    axs[1, 1].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                   F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)

    axs[1, 1].plot(x[min_bin_soil:max_bin_soil + 3], y_fit_nb_wet_one_dlnd_renorm[min_bin_soil:max_bin_soil + 3],
                   label='Unimodal log-normal fit',
                   color='#90EE90', lw=2)

    axs[1, 1].set_xscale('log')
    axs[1, 1].set_ylim(10 ** (-4), 1.1)
    setup_axis(axs[1, 1])
    axs[1, 1].set_xlim(0.6, 30)
    axs[1, 1].set_xticks([10 ** 0, 10 ** 1])
    axs[1, 1].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[1, 1].xaxis.set_minor_formatter(NullFormatter())
    axs[1, 1].set_xlabel('Mean diameter (µm)', fontsize=12)
    # Create a second axis
    ax5_pp = axs[1, 1].inset_axes([0.50, 0.53, 0.5, 0.45])  # Definir una posición para el segundo eje
    ax5_pp.axvline(x=diameters_aggreg_iceland.diam_mean[1], color='khaki', linestyle='solid', linewidth=2, zorder=0)
    ax5_pp.axvline(x=diameters_aggreg_iceland.diam_mean[11], color='khaki', linestyle='solid', linewidth=2, zorder=0)
    ax5_pp.plot(x[min_bin_soil:max_bin_soil + 3],
                surf_wet_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil + 3],
                label='Mean wet PSD top of sediment', color='black', linestyle=(0, (3, 1, 1, 1, 1, 1)), lw=4)
    if sensivity_mode=='mode2':
        ax5_pp.plot(x[min_bin_soil:max_bin_soil + 3], (((((0.05*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((0.05*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='0.05*Mode2+Mode3 trimodal log-normal fit',
                       color='navy', lw=2)
        ax5_pp.plot(x[min_bin_soil:max_bin_soil + 3], (((((0.1*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((0.1*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='0.1*Mode2+Mode3 trimodal log-normal fit',
                       color='blue', lw=2)
        ax5_pp.plot(x[min_bin_soil:max_bin_soil + 3], (((((0.25*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((0.25*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='0.25*Mode2+Mode3 trimodal log-normal fit',
                       color='rebeccapurple', lw=2)
        ax5_pp.plot(x[min_bin_soil:max_bin_soil + 3], (((((0.5*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((0.5*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='0.5*Mode2+Mode3 trimodal log-normal fit',
                       color='darkviolet', lw=2)
        ax5_pp.plot(x[min_bin_soil:max_bin_soil + 3], y_fit_nb_wet_tri_dlnd_mode2mode3_renorm[min_bin_soil:max_bin_soil + 3],
                       label='Mode2+Mode3 trimodal log-normal fit',
                       color='#FF69B4', lw=2)
        ax5_pp.plot(x[min_bin_soil:max_bin_soil + 3], (((((2*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((2*(log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4])) + log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='2*Mode2+Mode3 trimodal log-normal fit',
                       color='salmon', lw=2)
    elif sensivity_mode=='mode3':
        ax5_pp.plot(x[min_bin_soil:max_bin_soil + 3], (((((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.05*log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.05*log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='Mode2+0.05*Mode3 trimodal log-normal fit',
                       color='navy', lw=2)
        ax5_pp.plot(x[min_bin_soil:max_bin_soil + 3], (((((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.1*log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.1*log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='Mode2+0.1*Mode3 trimodal log-normal fit',
                       color='blue', lw=2)
        ax5_pp.plot(x[min_bin_soil:max_bin_soil + 3], (((((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.25*log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.25*log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='Mode2+0.25*Mode3 trimodal log-normal fit',
                       color='rebeccapurple', lw=2)
        ax5_pp.plot(x[min_bin_soil:max_bin_soil + 3], (((((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.5*log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 0.5*log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='Mode2+0.5*Mode3 trimodal log-normal fit',
                       color='darkviolet', lw=2)
        ax5_pp.plot(x[min_bin_soil:max_bin_soil + 3], y_fit_nb_wet_tri_dlnd_mode2mode3_renorm[min_bin_soil:max_bin_soil + 3],
                       label='Mode2+Mode3 trimodal log-normal fit',
                       color='#FF69B4', lw=2)
        ax5_pp.plot(x[min_bin_soil:max_bin_soil + 3], (((((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 2*log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]) + 2*log_normal(x, popt_wet_tri[5],
                                                                                           popt_wet_tri[6],
                                                                                           popt_wet_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='Mode2+2*Mode3 trimodal log-normal fit',
                       color='salmon', lw=2)

    ax5_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[3, 1:14], color='lightseagreen', lw=2)
    ax5_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=2)
    ax5_pp.plot(x[min_bin_soil:max_bin_soil + 3], y_fit_nb_wet_one_dlnd_renorm[min_bin_soil:max_bin_soil + 3],
                label='Unimodal log-normal fit',
                color='#90EE90', lw=2)
    ax5_pp.set_xscale('log')
    ax5_pp.set_yscale('log')
    ax5_pp.set_ylim(10 ** (-4), 1.1)
    setup_axis(ax5_pp)
    ax5_pp.set_xlim(0.6, 30)
    ax5_pp.set_xticks([10 ** 0, 10 ** 1])
    ax5_pp.xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    ax5_pp.xaxis.set_minor_formatter(NullFormatter())
    # Adjust y-axis label position for ax2_pp
    ax5_pp.tick_params(axis='y', which='both', pad=0.1)
    ax5_pp.tick_params(axis='x', which='both', pad=0.1)
    # Desactivate lines of minorticks
    ax5_pp.grid(which='minor', axis='x', linestyle=':', linewidth=0)  # No dibujar la línea
    ax5_pp.grid(which='minor', axis='y', linestyle=':', linewidth=0)  # No dibujar la línea

    # Soil number whole range DRY
    axs[1, 2].plot(x, surf_dry_mean_nb_dlnd,
                   label='Mean dry PSD top of sediment', color='black', linestyle='solid', lw=4)
    if sensivity_mode=='mode2':
        axs[1, 2].plot(x, ((((0.05*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((0.05*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3))).sum())/dlnd,
                       label='0.05*Mode2+Mode3 trimodal log-normal fit',
                       color='navy', lw=2)
        axs[1, 2].plot(x, ((((0.1*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((0.1*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3))).sum())/dlnd,
                       label='0.1*Mode2+Mode3 trimodal log-normal fit',
                       color='blue', lw=2)
        axs[1, 2].plot(x, ((((0.25*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((0.25*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3))).sum())/dlnd,
                       label='0.25*Mode2+Mode3 trimodal log-normal fit',
                       color='rebeccapurple', lw=2)
        axs[1, 2].plot(x, ((((0.5*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((0.5*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3))).sum())/dlnd,
                       label='0.5*Mode2+Mode3 trimodal log-normal fit',
                       color='darkviolet', lw=2)
        axs[1, 2].plot(x, y_fit_nb_dry_tri_mode2mode3_dlnd,
                       label='Mode2+Mode3 trimodal log-normal fit',
                       color='#FF69B4', lw=2)
        axs[1, 2].plot(x, ((((2*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((2*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3))).sum())/dlnd,
                       label='2*Mode2+Mode3 trimodal log-normal fit',
                       color='salmon', lw=2)
    elif sensivity_mode=='mode3':
        axs[1, 2].plot(x, ((((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.05*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.05*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3))).sum())/dlnd,
                       label='Mode2+0.05*Mode3 trimodal log-normal fit',
                       color='navy', lw=2)
        axs[1, 2].plot(x, ((((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.1*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.1*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3))).sum())/dlnd,
                       label='Mode2+0.1*Mode3 trimodal log-normal fit',
                       color='blue', lw=2)
        axs[1, 2].plot(x, ((((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.25*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.25*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3))).sum())/dlnd,
                       label='Mode2+0.25*Mode3 trimodal log-normal fit',
                       color='rebeccapurple', lw=2)
        axs[1, 2].plot(x, ((((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.5*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.5*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3))).sum())/dlnd,
                       label='0.5*Mode2+Mode3 trimodal log-normal fit',
                       color='darkviolet', lw=2)
        axs[1, 2].plot(x, y_fit_nb_dry_tri_mode2mode3_dlnd,
                       label='Mode2+Mode3 trimodal log-normal fit',
                       color='#FF69B4', lw=2)
        axs[1, 2].plot(x, ((((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 2*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 2*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3))).sum())/dlnd,
                       label='Mode2+2*Mode3 trimodal log-normal fit',
                       color='salmon', lw=2)
    axs[1, 2].plot(x, y_fit_nb_dry_one_dlnd,
                   label='Unimodal log-normal fit',
                   color='#90EE90', lw=2)
    axs[1, 2].set_xscale('log')
    setup_axis(axs[1, 2])
    axs[1, 2].set_ylim(0, 1.6)
    axs[1, 2].set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
    axs[1, 2].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[1, 2].xaxis.set_minor_formatter(NullFormatter())
    axs[1, 2].set_xlabel('Mean diameter (µm)', fontsize=12)
    # Soil number limited size range DRY
    axs[1, 3].axvline(x=diameters_aggreg_iceland.diam_mean[1], color='khaki', linestyle='solid', linewidth=2, zorder=0)
    axs[1, 3].axvline(x=diameters_aggreg_iceland.diam_mean[11], color='khaki', linestyle='solid', linewidth=2, zorder=0)
    axs[1, 3].plot(x[min_bin_soil:max_bin_soil],
                   surf_dry_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil],
                   label='Mean dry PSD top of sediment', color='black', linestyle='solid', lw=4)
    if sensivity_mode=='mode2':
        axs[1, 3].plot(x[min_bin_soil:max_bin_soil + 3], (((((0.05*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((0.05*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='0.05*Mode2+Mode3 trimodal log-normal fit',
                       color='navy', lw=2)
        axs[1, 3].plot(x[min_bin_soil:max_bin_soil + 3], (((((0.1*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((0.1*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='0.1*Mode2+Mode3 trimodal log-normal fit',
                       color='blue', lw=2)
        axs[1, 3].plot(x[min_bin_soil:max_bin_soil + 3], (((((0.25*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((0.25*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='0.25*Mode2+Mode3 trimodal log-normal fit',
                       color='rebeccapurple', lw=2)
        axs[1, 3].plot(x[min_bin_soil:max_bin_soil + 3], (((((0.5*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((0.5*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='0.5*Mode2+Mode3 trimodal log-normal fit',
                       color='darkviolet', lw=2)
        axs[1, 3].plot(x[min_bin_soil:max_bin_soil + 3], y_fit_nb_dry_tri_dlnd_mode2mode3_renorm[min_bin_soil:max_bin_soil + 3],
                       label='Mode2+Mode3 trimodal log-normal fit',
                       color='#FF69B4', lw=2)
        axs[1, 3].plot(x[min_bin_soil:max_bin_soil + 3], (((((2*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((2*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='2*Mode2+Mode3 trimodal log-normal fit',
                       color='salmon', lw=2)
    elif sensivity_mode=='mode3':
        axs[1, 3].plot(x[min_bin_soil:max_bin_soil + 3], (((((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.05*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.05*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='Mode2+0.05*Mode3 trimodal log-normal fit',
                       color='navy', lw=2)
        axs[1, 3].plot(x[min_bin_soil:max_bin_soil + 3], (((((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.1*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.1*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='Mode2+0.1*Mode3 trimodal log-normal fit',
                       color='blue', lw=2)
        axs[1, 3].plot(x[min_bin_soil:max_bin_soil + 3], (((((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.25*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.25*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='Mode2+0.25*Mode3 trimodal log-normal fit',
                       color='rebeccapurple', lw=2)
        axs[1, 3].plot(x[min_bin_soil:max_bin_soil + 3], (((((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.5*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.5*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='Mode2+0.5*Mode3 trimodal log-normal fit',
                       color='darkviolet', lw=2)
        axs[1, 3].plot(x[min_bin_soil:max_bin_soil + 3], y_fit_nb_dry_tri_dlnd_mode2mode3_renorm[min_bin_soil:max_bin_soil + 3],
                       label='Mode2+Mode3 trimodal log-normal fit',
                       color='#FF69B4', lw=2)
        axs[1, 3].plot(x[min_bin_soil:max_bin_soil + 3], (((((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 2*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 2*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='Mode2+2*Mode3 trimodal log-normal fit',
                       color='salmon', lw=2)
    axs[1, 3].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                   F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[3, 1:14], color='lightseagreen',
                   lw=3)
    axs[1, 3].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                   F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)
    axs[1, 3].plot(x[min_bin_soil:max_bin_soil + 3], y_fit_nb_dry_one_dlnd_renorm[min_bin_soil:max_bin_soil + 3],
                   label='Unimodal log-normal fit',
                   color='#90EE90', lw=2)
    axs[1, 3].set_xscale('log')
    axs[1, 3].set_ylim(10 ** (-4), 1.1)
    setup_axis(axs[1, 3])
    axs[1, 3].set_xlim(0.6, 30)
    axs[1, 3].set_xticks([10 ** 0, 10 ** 1])
    axs[1, 3].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    axs[1, 3].xaxis.set_minor_formatter(NullFormatter())
    axs[1, 3].set_xlabel('Mean diameter (µm)', fontsize=12)
    # Create a second axis
    ax6_pp = axs[1, 3].inset_axes([0.50, 0.53, 0.5, 0.45])  # Definir una posición para el segundo eje
    ax6_pp.axvline(x=diameters_aggreg_iceland.diam_mean[1], color='khaki', linestyle='solid', linewidth=2,
                   zorder=0)
    ax6_pp.axvline(x=diameters_aggreg_iceland.diam_mean[11], color='khaki', linestyle='solid', linewidth=2,
                   zorder=0)
    ax6_pp.plot(x[min_bin_soil:max_bin_soil], surf_dry_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil],
                label='Mean dry PSD top of sediment', color='black', linestyle='solid', lw=4)
    if sensivity_mode=='mode2':
        ax6_pp.plot(x[min_bin_soil:max_bin_soil + 3], (((((0.05*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((0.05*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='0.05*Mode2+Mode3 trimodal log-normal fit',
                       color='navy', lw=2)
        ax6_pp.plot(x[min_bin_soil:max_bin_soil + 3], (((((0.1*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((0.1*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='0.1*Mode2+Mode3 trimodal log-normal fit',
                       color='blue', lw=2)
        ax6_pp.plot(x[min_bin_soil:max_bin_soil + 3], (((((0.25*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((0.25*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='0.25*Mode2+Mode3 trimodal log-normal fit',
                       color='rebeccapurple', lw=2)
        ax6_pp.plot(x[min_bin_soil:max_bin_soil + 3], (((((0.5*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((0.5*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='0.5*Mode2+Mode3 trimodal log-normal fit',
                       color='darkviolet', lw=2)
        ax6_pp.plot(x[min_bin_soil:max_bin_soil + 3], y_fit_nb_dry_tri_dlnd_mode2mode3_renorm[min_bin_soil:max_bin_soil + 3],
                       label='Mode2+Mode3 trimodal log-normal fit',
                       color='#FF69B4', lw=2)
        ax6_pp.plot(x[min_bin_soil:max_bin_soil + 3], (((((2*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((2*(log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4])) + log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='2*Mode2+Mode3 trimodal log-normal fit',
                       color='salmon', lw=2)
    elif sensivity_mode=='mode3':
        ax6_pp.plot(x[min_bin_soil:max_bin_soil + 3], (((((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.05*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.05*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='Mode2+0.05*Mode3 trimodal log-normal fit',
                       color='navy', lw=2)
        ax6_pp.plot(x[min_bin_soil:max_bin_soil + 3], (((((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.1*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.1*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='Mode2+0.1*Mode3 trimodal log-normal fit',
                       color='blue', lw=2)
        ax6_pp.plot(x[min_bin_soil:max_bin_soil + 3], (((((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.25*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.25*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='Mode2+0.25*Mode3 trimodal log-normal fit',
                       color='rebeccapurple', lw=2)
        ax6_pp.plot(x[min_bin_soil:max_bin_soil + 3], (((((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.5*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 0.5*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='Mode2+0.5*Mode3 trimodal log-normal fit',
                       color='darkviolet', lw=2)
        ax6_pp.plot(x[min_bin_soil:max_bin_soil + 3], y_fit_nb_dry_tri_dlnd_mode2mode3_renorm[min_bin_soil:max_bin_soil + 3],
                       label='Mode2+Mode3 trimodal log-normal fit',
                       color='#FF69B4', lw=2)
        ax6_pp.plot(x[min_bin_soil:max_bin_soil + 3], (((((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 2*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))/(((log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]) + 2*log_normal(x, popt_dry_tri[5],
                                                                                           popt_dry_tri[6],
                                                                                           popt_dry_tri[7])) * dlnd) * 6 / (
            math.pi * ((x * pow(10, -6)) ** 3)))[min_bin_soil:max_bin_soil].sum())/dlnd)[min_bin_soil:max_bin_soil + 3],
                       label='Mode2+2*Mode3 trimodal log-normal fit',
                       color='salmon', lw=2)
    ax6_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[3, 1:14], color='lightseagreen',
                lw=3)
    ax6_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)
    ax6_pp.plot(x[min_bin_soil:max_bin_soil + 3], y_fit_nb_dry_one_dlnd_renorm[min_bin_soil:max_bin_soil + 3],
                label='Unimodal log-normal fit',
                color='#90EE90', lw=2)
    ax6_pp.set_xscale('log')
    ax6_pp.set_yscale('log')
    ax6_pp.set_ylim(10 ** (-4), 1.1)
    setup_axis(ax6_pp)
    ax6_pp.set_xlim(0.6, 30)
    ax6_pp.set_xticks([10 ** 0, 10 ** 1])
    ax6_pp.xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
    ax6_pp.xaxis.set_minor_formatter(NullFormatter())
    # Adjust y-axis label position for ax2_pp
    ax6_pp.tick_params(axis='y', which='both', pad=0.1)
    ax6_pp.tick_params(axis='x', which='both', pad=0.1)
    # Desactivate lines of minorticks
    ax6_pp.grid(which='minor', axis='x', linestyle=':', linewidth=0)  # No dibujar la línea
    ax6_pp.grid(which='minor', axis='y', linestyle=':', linewidth=0)  # No dibujar la línea
    fig.text(0.265, 0.92, 'Wet PSDs', fontsize=20)
    fig.text(0.13, 0.89, 'Complete size range', fontsize=16)
    fig.text(0.36, 0.89, "Fidas' size range", fontsize=16)
    fig.text(0.675, 0.92, 'Dry PSDs', fontsize=20)
    fig.text(0.535, 0.89, 'Complete size range', fontsize=16)
    fig.text(0.76, 0.89, "Fidas' size range", fontsize=16)
    fig.set_size_inches(16, 8)
    if sensivity_mode=='mode2':
        labels = [
            'Mean wet PSD top of sediment', 'Mean dry PSD top of sediment',
            'Unimodal log-normal fit','0.05*Mode2+Mode3 trimodal log-normal fit','0.1*Mode2+Mode3 trimodal log-normal fit',
            '0.25*Mode2+Mode3 trimodal log-normal fit','0.5*Mode2+Mode3 trimodal log-normal fit',
            'Mode2+Mode3 trimodal log-normal fit','2*Mode2+Mode3 trimodal log-normal fit',
            'Diff. flux u$_{*}$(ms⁻¹)∈(0.3,0.4]', 'Diff. flux u$_{*}$(ms⁻¹)∈(0.6,0.7]'
        ]
    elif sensivity_mode=='mode3':
        labels = [
            'Mean wet PSD top of sediment', 'Mean dry PSD top of sediment',
            'Unimodal log-normal fit','Mode2+0.05*Mode3 trimodal log-normal fit','Mode2+0.1*Mode3 trimodal log-normal fit',
            'Mode2+0.25*Mode3 trimodal log-normal fit','Mode2+0.5*Mode3 trimodal log-normal fit',
            'Mode2+Mode3 trimodal log-normal fit','Mode2+2*Mode3 trimodal log-normal fit',
            'Diff. flux u$_{*}$(ms⁻¹)∈(0.3,0.4]', 'Diff. flux u$_{*}$(ms⁻¹)∈(0.6,0.7]'
        ]
    l1 = Line2D([0, 1], [0.5, 0.5], linestyle=(0, (3, 1, 1, 1, 1, 1)), color='black', lw=4,
                path_effects=[pe.Stroke(linewidth=4, foreground='black')])
    l2 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='black', lw=4,
                path_effects=[pe.Stroke(linewidth=4, foreground='black')])
    l3 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='#90EE90', lw=2,
                path_effects=[pe.Stroke(linewidth=2, foreground='#90EE90')])
    l4 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='navy', lw=2,
                 path_effects=[pe.Stroke(linewidth=2, foreground='navy')])
    l5 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='blue', lw=2,
                 path_effects=[pe.Stroke(linewidth=2, foreground='blue')])
    l6 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='rebeccapurple', lw=2,
                 path_effects=[pe.Stroke(linewidth=2, foreground='rebeccapurple')])
    l7 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='darkviolet', lw=2,
                 path_effects=[pe.Stroke(linewidth=2, foreground='darkviolet')])
    l9 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='#FF69B4', lw=2,
                 path_effects=[pe.Stroke(linewidth=2, foreground='#FF69B4')])
    l10 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='salmon', lw=2,
                 path_effects=[pe.Stroke(linewidth=2, foreground='salmon')])
    l12 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='lightseagreen', lw=3,
                 path_effects=[pe.Stroke(linewidth=3, foreground='lightseagreen')])
    l13 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='red', lw=3,
                 path_effects=[pe.Stroke(linewidth=3, foreground='red')])
    handles = [l1, l2,l3,l4,l5,l6,l7,l9, l10,l12,l13]

    # Añadir la leyenda debajo de todas las subtramas
    fig.legend(handles, labels, loc='lower center', ncol=4,
               bbox_to_anchor=(0.44, -0.012), fontsize=9,
               columnspacing=2, handlelength=3, handletextpad=0.3, labelspacing=0.2, frameon=False)
    fig.savefig(path_folder + name_file, bbox_inches='tight', dpi=200)


    ### FIRST TEST figure 5x2
    def plot_first_compact_fig():
        #Plot all PSDs from soil+ top of sediment wet and dry and Fidas PSDs
        fig, axs = plt.subplots(2, 5, figsize=(15, 10))
        # Soil volume whole range
        #Soil volume whole range
        axs[0,0].plot(diameters.diam_mean, ((surf_vol_fract['mean_surf_vol_frac_wet'][0]) / 100) / dlnd,
                 label='Mean wet PSD top of sediment', color='black', linestyle=(0,(3,1,1,1,1,1)), lw=4)
        axs[0,0].plot(diameters.diam_mean, ((surf_vol_fract['mean_surf_vol_frac_dry'][0])/100)/dlnd,label='Mean dry PSD top of sediment',color='black',linestyle='solid',lw=4)
        axs[0,0].plot(diameters.diam_mean, ((sed_vol_fract['mean_sed_vol_frac_wet'][0]) / 100) / dlnd,
                 label='Mean wet PSD sediment', color='#D55E00', linestyle=(0,(3,1,1,1,1,1)), lw=4)
        axs[0,0].plot(diameters.diam_mean, ((sed_vol_fract['mean_sed_vol_frac_dry'][0])/100)/dlnd,label='Mean dry PSD sediment',color='#D55E00',linestyle='solid',lw=4)
        axs[0,0].plot(diameters.diam_mean, ((ripple_vol_fract['mean_ripple_vol_frac_wet'][0]) / 100) / dlnd,
                 label='Mean wet PSD ripple', color='#0072B2', linestyle=(0,(3,1,1,1,1,1)), lw=4)
        axs[0,0].plot(diameters.diam_mean, ((ripple_vol_fract['mean_ripple_vol_frac_dry'][0])/100)/dlnd,label='Mean dry PSD ripple',color='#0072B2',linestyle='solid',lw=4)
        axs[0,0].set_xscale('log')
        setup_axis(axs[0, 0])
        axs[0,0].set_ylim(0,0.6)
        axs[0,0].set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
        axs[0,0].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
        axs[0,0].xaxis.set_minor_formatter(NullFormatter())
        axs[0,0].set_xlabel('Mean diameter (µm)', fontsize=12)
        axs[0, 0].set_ylabel('Norm. dV/dlnD', fontsize=12)
        #Soil volume whole range WET
        axs[0,1].plot(diameters.diam_mean, ((surf_vol_fract['mean_surf_vol_frac_wet'][0]) / 100) / dlnd,
                      color='black', linestyle=(0,(3,1,1,1,1,1)), lw=4) #label='Mean wet PSD top of sediment'
        axs[0,1].plot(x, y_fit_wet_tri, color='#E69F00', linestyle=(0,(1,1)), lw=4) #label='Log-normal fit 3 modes'
        axs[0,1].plot(x, log_normal(x, mu1_fixed_wet, popt_wet_tri[0], popt_wet_tri[1]),
                 label='$\mu_1$=ln(' + str(np.exp(mu1_fixed_wet)) + '), $\sigma_1$=' + str(
                     "{:.2f}".format(popt_wet_tri[0])) + ', $\\mathrm{scale}_{1}$=' + str(
                     "{:.2f}".format(popt_wet_tri[1])) + ', $\\mathrm{mode}_{1}$=' + str(
                     "{:.2f}".format(np.exp(mu1_fixed_wet) * np.exp(-(popt_wet_tri[0]) ** 2))),
                 color='#6A3D9A', lw=2)
        axs[0,1].plot(x, log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]),
                 label='$\mu_2$=ln(' + str("{:.2f}".format(np.exp(popt_wet_tri[2]))) + '), $\sigma_2$=' + str(
                     "{:.2f}".format(popt_wet_tri[3])) + ', $\\mathrm{scale}_{2}$=' + str(
                     "{:.2f}".format(popt_wet_tri[4])) + ', $\\mathrm{mode}_{2}$=' + str(
                     "{:.2f}".format(np.exp(popt_wet_tri[2]) * np.exp(-(popt_wet_tri[3]) ** 2))),
                 color='#CC79A7', lw=2)
        axs[0,1].plot(x, log_normal(x, popt_wet_tri[5], popt_wet_tri[6], popt_wet_tri[7]),
                 label='$\mu_3$=ln(' + str("{:.2f}".format(np.exp(popt_wet_tri[5]))) + '), $\sigma_3$=' + str(
                     "{:.2f}".format(popt_wet_tri[6])) + ', $\\mathrm{scale}_{3}$=' + str(
                     "{:.2f}".format(popt_wet_tri[7])) + ', $\\mathrm{mode}_{3}$=' + str(
                     "{:.2f}".format(np.exp(popt_wet_tri[5]) * np.exp(-(popt_wet_tri[6]) ** 2))),
                 color='maroon', lw=2)
        axs[0, 1].legend(fontsize=5)
        axs[0,1].set_xscale('log')
        setup_axis(axs[0, 1])
        axs[0,1].set_ylim(0, 0.6)
        axs[0,1].set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
        axs[0,1].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
        axs[0,1].xaxis.set_minor_formatter(NullFormatter())
        axs[0,1].set_xlabel('Mean diameter (µm)', fontsize=12)
        #Soil volume limited size range WET
        axs[0,2].axvline(x=diameters_aggreg_iceland.diam_mean[1], color='khaki', linestyle='solid', linewidth=2, zorder=0)
        axs[0,2].axvline(x=diameters_aggreg_iceland.diam_mean[11], color='khaki', linestyle='solid', linewidth=2, zorder=0)
        axs[0,2].plot(diameters.diam_mean[min_bin_soil:max_bin_soil+3], surf_wet_renorm_mean_dlnd[min_bin_soil:max_bin_soil+3],
                 label='Mean wet PSD top of sediment', color='black', linestyle=(0,(3,1,1,1,1,1)), lw=4)
        axs[0,2].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[3,1:14],color='lightseagreen',lw=3)
        axs[0,2].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)
        axs[0,2].plot(x[min_bin_soil:max_bin_soil+3], y_fit_wet_tri_dlnd_renorm[min_bin_soil:max_bin_soil+3], color='#E69F00', linestyle=(0,(1,1)), label='Log-normal fit 3 modes', lw=4)
        axs[0,2].plot(x[min_bin_soil:max_bin_soil+3], y_fit_wet_tri_dlnd_mode1_renorm[min_bin_soil:max_bin_soil+3],
                 label='Mode 1',
                 color='#6A3D9A', lw=2)
        axs[0,2].plot(x[min_bin_soil:max_bin_soil+3], y_fit_wet_tri_dlnd_mode2_renorm[min_bin_soil:max_bin_soil+3],
                 label='Mode 2',
                 color='#CC79A7', lw=2)
        axs[0,2].plot(x[min_bin_soil:max_bin_soil+3], y_fit_wet_tri_dlnd_mode3_renorm[min_bin_soil:max_bin_soil+3],
                 label='Mode 3',
                 color='maroon', lw=2)
        axs[0,2].set_xscale('log')
        axs[0,2].set_ylim(10 ** (-4), 2.1)
        axs[0,2].set_xlim(0.6,30)
        setup_axis(axs[0, 2])
        axs[0,2].set_xticks([10 ** 0, 10 ** 1])
        axs[0,2].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
        axs[0,2].xaxis.set_minor_formatter(NullFormatter())
        axs[0,2].set_xlabel('Mean diameter (µm)', fontsize=12)
        # Create a second axis
        ax2_pp = axs[0,2].inset_axes([0.19, 0.55, 0.5, 0.45])  # Definir una posición para el segundo eje
        ax2_pp.axvline(x=diameters_aggreg_iceland.diam_mean[1], color='khaki', linestyle='solid', linewidth=2, zorder=0)
        ax2_pp.axvline(x=diameters_aggreg_iceland.diam_mean[11], color='khaki', linestyle='solid', linewidth=2, zorder=0)
        ax2_pp.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], surf_wet_renorm_mean_dlnd[min_bin_soil:max_bin_soil],
                 label='Mean wet PSD top of sediment', color='black', linestyle=(0,(3,1,1,1,1,1)), lw=4)
        ax2_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[3,1:14],color='lightseagreen',lw=3)
        ax2_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)
        ax2_pp.plot(x[min_bin_soil:max_bin_soil+3], y_fit_wet_tri_dlnd_renorm[min_bin_soil:max_bin_soil+3], color='#E69F00',linestyle=(0,(1,1)), label='Log-normal fit 3 modes', lw=4)
        ax2_pp.plot(x[min_bin_soil:max_bin_soil+3], y_fit_wet_tri_dlnd_mode1_renorm[min_bin_soil:max_bin_soil+3],
                 label='Mode 1',
                 color='#6A3D9A', lw=2)
        ax2_pp.plot(x[min_bin_soil:max_bin_soil+3], y_fit_wet_tri_dlnd_mode2_renorm[min_bin_soil:max_bin_soil+3],
                 label='Mode 2',
                 color='#CC79A7', lw=2)
        ax2_pp.plot(x[min_bin_soil:max_bin_soil+3], y_fit_wet_tri_dlnd_mode3_renorm[min_bin_soil:max_bin_soil+3],
                 label='Mode 3',
                 color='maroon', lw=2)
        ax2_pp.set_xscale('log')
        ax2_pp.set_yscale('log')
        ax2_pp.set_ylim(10 ** (-4), 2.1)
        ax2_pp.set_xlim(0.6,30)
        setup_axis(ax2_pp)
        ax2_pp.set_xticks([10 ** 0, 10 ** 1])
        ax2_pp.xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
        ax2_pp.xaxis.set_minor_formatter(NullFormatter())
        # Desactivate lines of minorticks
        ax2_pp.grid(which='minor', axis='x', linestyle=':', linewidth=0)  # No dibujar la línea
        ax2_pp.grid(which='minor', axis='y', linestyle=':', linewidth=0)  # No dibujar la línea

        #Soil volume whole range DRY
        axs[0,3].plot(diameters.diam_mean, ((surf_vol_fract['mean_surf_vol_frac_dry'][0]) / 100) / dlnd,
                  color='black', linestyle='solid', lw=4) #label='Mean dry PSD top of sediment',
        axs[0,3].plot(x, y_fit_dry_tri, color='#E69F00', linestyle=(0,(1,1)), lw=4) # label='Log-normal fit 3 modes'
        axs[0,3].plot(x, log_normal(x, mu1_fixed_dry, popt_dry_tri[0], popt_dry_tri[1]),
                 label='$\mu_1$=ln(' + str(np.exp(mu1_fixed_dry)) + '), $\sigma_1$=' + str(
                     "{:.2f}".format(popt_dry_tri[0])) + ', $\\mathrm{scale}_{1}$=' + str(
                     "{:.2f}".format(popt_dry_tri[1])) + ', $\\mathrm{mode}_{1}$=' + str(
                     "{:.2f}".format(np.exp(mu1_fixed_dry) * np.exp(-(popt_dry_tri[0]) ** 2))),
                 color='#6A3D9A', lw=2)
        axs[0,3].plot(x, log_normal(x, popt_dry_tri[2], popt_dry_tri[3], popt_dry_tri[4]),
                 label='$\mu_2$=ln(' + str("{:.2f}".format(np.exp(popt_dry_tri[2]))) + '), $\sigma_2$=' + str(
                     "{:.2f}".format(popt_dry_tri[3])) + ', $\\mathrm{scale}_{2}$=' + str(
                     "{:.2f}".format(popt_dry_tri[4])) + ', $\\mathrm{mode}_{2}$=' + str(
                     "{:.2f}".format(np.exp(popt_dry_tri[2]) * np.exp(-(popt_dry_tri[3]) ** 2))),
                 color='#CC79A7', lw=2)
        axs[0,3].plot(x, log_normal(x, popt_dry_tri[5], popt_dry_tri[6], popt_dry_tri[7]),
                 label='$\mu_3$=ln(' + str("{:.2f}".format(np.exp(popt_dry_tri[5]))) + '), $\sigma_3$=' + str(
                     "{:.2f}".format(popt_dry_tri[6])) + ', $\\mathrm{scale}_{3}$=' + str(
                     "{:.2f}".format(popt_dry_tri[7])) + ', $\\mathrm{mode}_{3}$=' + str(
                     "{:.2f}".format(np.exp(popt_dry_tri[5]) * np.exp(-(popt_dry_tri[6]) ** 2))),
                 color='maroon', lw=2)
        axs[0,3].legend(fontsize=5)
        axs[0,3].set_xscale('log')
        setup_axis(axs[0, 3])
        axs[0,3].set_ylim(0, 0.6)
        axs[0,3].set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
        axs[0,3].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
        axs[0,3].xaxis.set_minor_formatter(NullFormatter())
        axs[0,3].set_xlabel('Mean diameter (µm)', fontsize=12)
        #Soil volume limited size range DRY
        axs[0, 4].axvline(x=diameters_aggreg_iceland.diam_mean[1], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[0, 4].axvline(x=diameters_aggreg_iceland.diam_mean[11], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        axs[0,4].plot(diameters.diam_mean[min_bin_soil:max_bin_soil+3], surf_dry_renorm_mean_dlnd[min_bin_soil:max_bin_soil+3],
                 label='Mean dry PSD top of sediment', color='black', linestyle='solid', lw=4)
        axs[0,4].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[3,1:14],color='lightseagreen',lw=3)
        axs[0,4].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)
        axs[0,4].plot(x[min_bin_soil:max_bin_soil+3], y_fit_dry_tri_dlnd_renorm[min_bin_soil:max_bin_soil+3], color='#E69F00', linestyle=(0,(1,1)), label='Log-normal fit 3 modes', lw=4)
        axs[0,4].plot(x[min_bin_soil:max_bin_soil+3], y_fit_dry_tri_dlnd_mode1_renorm[min_bin_soil:max_bin_soil+3],
                 label='Mode 1',
                 color='#6A3D9A', lw=2)
        axs[0,4].plot(x[min_bin_soil:max_bin_soil+3], y_fit_dry_tri_dlnd_mode2_renorm[min_bin_soil:max_bin_soil+3],
                 label='Mode 2',
                 color='#CC79A7', lw=2)
        axs[0,4].plot(x[min_bin_soil:max_bin_soil+3], y_fit_dry_tri_dlnd_mode3_renorm[min_bin_soil:max_bin_soil+3],
                 label='Mode 3',
                 color='maroon', lw=2)
        axs[0,4].set_xscale('log')
        axs[0,4].set_ylim(10**(-4),2.1)
        axs[0,4].set_xlim(0.6,30)
        setup_axis(axs[0, 4])
        axs[0,4].set_xticks([10 ** 0, 10 ** 1])
        axs[0,4].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
        axs[0,4].xaxis.set_minor_formatter(NullFormatter())
        axs[0,4].set_xlabel('Mean diameter (µm)', fontsize=12)
        # Create a second axis
        ax4_pp = axs[0, 4].inset_axes([0.19, 0.55, 0.5, 0.45])  # Definir una posición para el segundo eje
        ax4_pp.axvline(x=diameters_aggreg_iceland.diam_mean[1], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax4_pp.axvline(x=diameters_aggreg_iceland.diam_mean[11], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax4_pp.plot(diameters.diam_mean[min_bin_soil:max_bin_soil+3], surf_dry_renorm_mean_dlnd[min_bin_soil:max_bin_soil+3],
                 label='Mean dry PSD top of sediment', color='black', linestyle='solid', lw=4)
        ax4_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[3,1:14],color='lightseagreen',lw=3)
        ax4_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_mass_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)
        ax4_pp.plot(x[min_bin_soil:max_bin_soil+3], y_fit_dry_tri_dlnd_renorm[min_bin_soil:max_bin_soil+3], color='#E69F00', linestyle=(0,(1,1)), label='Log-normal fit 3 modes', lw=4)
        ax4_pp.plot(x[min_bin_soil:max_bin_soil+3], y_fit_dry_tri_dlnd_mode1_renorm[min_bin_soil:max_bin_soil+3],
                 label='Mode 1',
                 color='#6A3D9A', lw=2)
        ax4_pp.plot(x[min_bin_soil:max_bin_soil+3], y_fit_dry_tri_dlnd_mode2_renorm[min_bin_soil:max_bin_soil+3],
                 label='Mode 2',
                 color='#CC79A7', lw=2)
        ax4_pp.plot(x[min_bin_soil:max_bin_soil+3], y_fit_dry_tri_dlnd_mode3_renorm[min_bin_soil:max_bin_soil+3],
                 label='Mode 3',
                 color='maroon', lw=2)
        ax4_pp.set_xscale('log')
        ax4_pp.set_yscale('log')
        ax4_pp.set_ylim(10**(-4),2.1)
        ax4_pp.set_xlim(0.6,30)
        setup_axis(ax4_pp)
        ax4_pp.set_xticks([10 ** 0, 10 ** 1])
        ax4_pp.xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
        ax4_pp.xaxis.set_minor_formatter(NullFormatter())
        # Desactivate lines of minorticks
        ax4_pp.grid(which='minor', axis='x', linestyle=':', linewidth=0)  # No dibujar la línea
        ax4_pp.grid(which='minor', axis='y', linestyle=':', linewidth=0)  # No dibujar la línea

        #Soil number whole range
        axs[1,0].plot(diameters.diam_mean, surf_wet_mean_nb_dlnd,
                 label='Mean wet PSD top of sediment', color='black', linestyle=(0,(3,1,1,1,1,1)), lw=4)
        axs[1,0].plot(diameters.diam_mean, surf_dry_mean_nb_dlnd,label='Mean dry PSD top of sediment',color='black',linestyle='solid',lw=4)
        axs[1,0].plot(diameters.diam_mean, sed_wet_mean_nb_dlnd,
                 label='Mean wet PSD sediment', color='#D55E00', linestyle=(0,(3,1,1,1,1,1)), lw=4)
        axs[1,0].plot(diameters.diam_mean, sed_dry_mean_nb_dlnd,label='Mean dry PSD sediment',color='#D55E00',linestyle='solid',lw=4)
        axs[1,0].plot(diameters.diam_mean, ripple_wet_mean_nb_dlnd,
                 label='Mean wet PSD ripple', color='#0072B2', linestyle=(0,(3,1,1,1,1,1)), lw=4)
        axs[1,0].plot(diameters.diam_mean, ripple_dry_mean_nb_dlnd,label='Mean dry PSD ripple',color='#0072B2',linestyle='solid',lw=4)
        axs[1,0].set_xscale('log')
        setup_axis(axs[1, 0])
        axs[1, 0].set_ylim(0, 1.6)
        axs[1, 0].set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
        axs[1,0].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
        axs[1,0].xaxis.set_minor_formatter(NullFormatter())
        axs[1, 0].set_xlabel('Mean diameter (µm)', fontsize=12)
        axs[1, 0].set_ylabel('Norm. dN/dlnD', fontsize=12)
        #Soil number whole range WET
        axs[1,1].plot(diameters.diam_mean, surf_wet_mean_nb_dlnd,
                 label='Mean wet PSD top of sediment', color='black', linestyle=(0,(3,1,1,1,1,1)), lw=4)
        axs[1,1].plot(x, y_fit_nb_wet_tri_dlnd, color='#E69F00', linestyle=(0,(1,1)), label='Log-normal fit 3 modes', lw=4)
        axs[1,1].plot(x, y_fit_nb_wet_tri_dlnd_mode1,
                 label='Mode 1',
                 color='#6A3D9A', lw=2)
        axs[1,1].plot(x, y_fit_nb_wet_tri_dlnd_mode2,
                 label='Mode 2',
                 color='#CC79A7', lw=2)
        axs[1,1].plot(x, y_fit_nb_wet_tri_dlnd_mode3,
                 label='Mode 3',
                 color='maroon', lw=2)
        axs[1,1].set_xscale('log')
        setup_axis(axs[1, 1])
        axs[1, 1].set_ylim(0, 1.6)
        axs[1, 1].set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
        axs[1,1].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
        axs[1,1].xaxis.set_minor_formatter(NullFormatter())
        axs[1,1].set_xlabel('Mean diameter (µm)', fontsize=12)
        #Soil number limited size range WET
        axs[1,2].axvline(x=diameters_aggreg_iceland.diam_mean[1], color='khaki', linestyle='solid', linewidth=2, zorder=0)
        axs[1,2].axvline(x=diameters_aggreg_iceland.diam_mean[11], color='khaki', linestyle='solid', linewidth=2, zorder=0)
        axs[1,2].plot(diameters.diam_mean[min_bin_soil:max_bin_soil+3], surf_wet_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil+3],
                 label='Mean wet PSD top of sediment', color='black', linestyle=(0,(3,1,1,1,1,1)), lw=4)
        axs[1,2].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[3,1:14],color='lightseagreen',lw=3)
        axs[1,2].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)
        axs[1,2].plot(x[min_bin_soil:max_bin_soil+3], y_fit_nb_wet_tri_dlnd_renorm[min_bin_soil:max_bin_soil+3], color='#E69F00', linestyle=(0,(1,1)), label='Log-normal fit 3 modes', lw=4)
        axs[1,2].plot(x[min_bin_soil:max_bin_soil+3], y_fit_nb_wet_tri_dlnd_mode1_renorm[min_bin_soil:max_bin_soil+3],
                 label='Mode 1',
                 color='#6A3D9A', lw=2)
        axs[1,2].plot(x[min_bin_soil:max_bin_soil+3], y_fit_nb_wet_tri_dlnd_mode2_renorm[min_bin_soil:max_bin_soil+3],
                 label='Mode 2',
                 color='#CC79A7', lw=2)
        axs[1,2].plot(x[min_bin_soil:max_bin_soil+3], y_fit_nb_wet_tri_dlnd_mode3_renorm[min_bin_soil:max_bin_soil+3],
                 label='Mode 3',
                 color='maroon', lw=2)
        axs[1,2].set_xscale('log')
        axs[1,2].set_ylim(10 ** (-4), 1.1)
        setup_axis(axs[1, 2])
        axs[1,2].set_xlim(0.6,30)
        axs[1,2].set_xticks([10 ** 0, 10 ** 1])
        axs[1,2].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
        axs[1,2].xaxis.set_minor_formatter(NullFormatter())
        axs[1,2].set_xlabel('Mean diameter (µm)', fontsize=12)
        # Create a second axis
        ax5_pp = axs[1, 2].inset_axes([0.19, 0.55, 0.5, 0.45])  # Definir una posición para el segundo eje
        ax5_pp.axvline(x=diameters_aggreg_iceland.diam_mean[1], color='khaki', linestyle='solid', linewidth=2, zorder=0)
        ax5_pp.axvline(x=diameters_aggreg_iceland.diam_mean[11], color='khaki', linestyle='solid', linewidth=2, zorder=0)
        ax5_pp.plot(diameters.diam_mean[min_bin_soil:max_bin_soil+3], surf_wet_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil+3],
                 label='Mean wet PSD top of sediment', color='black', linestyle=(0,(3,1,1,1,1,1)), lw=4)
        ax5_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[3,1:14],color='lightseagreen',lw=2)
        ax5_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=2)
        ax5_pp.plot(x[min_bin_soil:max_bin_soil+3], y_fit_nb_wet_tri_dlnd_renorm[min_bin_soil:max_bin_soil+3], color='#E69F00', linestyle=(0,(1,1)), label='Log-normal fit 3 modes', lw=4)
        ax5_pp.plot(x[min_bin_soil:max_bin_soil+3], y_fit_nb_wet_tri_dlnd_mode1_renorm[min_bin_soil:max_bin_soil+3],
                 label='Mode 1',
                 color='#6A3D9A', lw=2)
        ax5_pp.plot(x[min_bin_soil:max_bin_soil+3], y_fit_nb_wet_tri_dlnd_mode2_renorm[min_bin_soil:max_bin_soil+3],
                 label='Mode 2',
                 color='#CC79A7', lw=2)
        ax5_pp.plot(x[min_bin_soil:max_bin_soil+3], y_fit_nb_wet_tri_dlnd_mode3_renorm[min_bin_soil:max_bin_soil+3],
                 label='Mode 3',
                 color='maroon', lw=2)
        ax5_pp.set_xscale('log')
        ax5_pp.set_yscale('log')
        ax5_pp.set_ylim(10 ** (-4), 1.1)
        setup_axis(ax5_pp)
        ax5_pp.set_xlim(0.6,30)
        ax5_pp.set_xticks([10 ** 0, 10 ** 1])
        ax5_pp.xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
        ax5_pp.xaxis.set_minor_formatter(NullFormatter())
        # Desactivate lines of minorticks
        ax5_pp.grid(which='minor', axis='x', linestyle=':', linewidth=0)  # No dibujar la línea
        ax5_pp.grid(which='minor', axis='y', linestyle=':', linewidth=0)  # No dibujar la línea

        #Soil number whole range DRY
        axs[1,3].plot(diameters.diam_mean, surf_dry_mean_nb_dlnd,
                 label='Mean dry PSD top of sediment', color='black', linestyle='solid', lw=4)
        axs[1,3].plot(x, y_fit_nb_dry_tri_dlnd, color='#E69F00', linestyle=(0,(1,1)), label='Log-normal fit 3 modes', lw=4)
        axs[1,3].plot(x, y_fit_nb_dry_tri_dlnd_mode1,
                 label='Mode 1',
                 color='#6A3D9A', lw=2)
        axs[1,3].plot(x, y_fit_nb_dry_tri_dlnd_mode2,
                 label='Mode 2',
                 color='#CC79A7', lw=2)
        axs[1,3].plot(x, y_fit_nb_dry_tri_dlnd_mode3,
                 label='Mode 3',
                 color='maroon', lw=2)
        axs[1,3].set_xscale('log')
        setup_axis(axs[1, 3])
        axs[1,3].set_ylim(0, 1.6)
        axs[1,3].set_xticks([10 ** -1, 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3])
        axs[1,3].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
        axs[1,3].xaxis.set_minor_formatter(NullFormatter())
        axs[1,3].set_xlabel('Mean diameter (µm)', fontsize=12)
        #Soil number limited size range DRY
        axs[1,4].axvline(x=diameters_aggreg_iceland.diam_mean[1], color='khaki', linestyle='solid', linewidth=2, zorder=0)
        axs[1,4].axvline(x=diameters_aggreg_iceland.diam_mean[11], color='khaki', linestyle='solid', linewidth=2, zorder=0)
        axs[1,4].plot(diameters.diam_mean[min_bin_soil:max_bin_soil], surf_dry_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil],
                 label='Mean dry PSD top of sediment', color='black', linestyle='solid', lw=4)
        axs[1,4].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[3,1:14],color='lightseagreen',lw=3)
        axs[1,4].plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)
        axs[1,4].plot(x[min_bin_soil:max_bin_soil+3], y_fit_nb_dry_tri_dlnd_renorm[min_bin_soil:max_bin_soil+3], color='#E69F00', linestyle=(0,(1,1)), label='Log-normal fit 3 modes', lw=4)
        axs[1,4].plot(x[min_bin_soil:max_bin_soil+3], y_fit_nb_dry_tri_dlnd_mode1_renorm[min_bin_soil:max_bin_soil+3],
                 label='Mode 1',
                 color='#6A3D9A', lw=2)
        axs[1,4].plot(x[min_bin_soil:max_bin_soil+3], y_fit_nb_dry_tri_dlnd_mode2_renorm[min_bin_soil:max_bin_soil+3],
                 label='Mode 2',
                 color='#CC79A7', lw=2)
        axs[1,4].plot(x[min_bin_soil:max_bin_soil+3], y_fit_nb_dry_tri_dlnd_mode3_renorm[min_bin_soil:max_bin_soil+3],
                 label='Mode 3',
                 color='maroon', lw=2)
        axs[1,4].set_xscale('log')
        axs[1,4].set_ylim(10**(-4),1.1)
        setup_axis(axs[1, 4])
        axs[1,4].set_xlim(0.6,30)
        axs[1,4].set_xticks([10 ** 0, 10 ** 1])
        axs[1,4].xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
        axs[1,4].xaxis.set_minor_formatter(NullFormatter())
        axs[1,4].set_xlabel('Mean diameter (µm)', fontsize=12)
        # Create a second axis
        ax6_pp = axs[1, 4].inset_axes([0.19, 0.55, 0.5, 0.45])  # Definir una posición para el segundo eje
        ax6_pp.axvline(x=diameters_aggreg_iceland.diam_mean[1], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax6_pp.axvline(x=diameters_aggreg_iceland.diam_mean[11], color='khaki', linestyle='solid', linewidth=2,
                          zorder=0)
        ax6_pp.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], surf_dry_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil],
                       label='Mean dry PSD top of sediment', color='black', linestyle='solid', lw=4)
        ax6_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[3, 1:14], color='lightseagreen',
                       lw=3)
        ax6_pp.plot(diameters_aggreg_iceland.diam_mean.iloc[1:14],
                       F_diffusive_nb_wd_u_star_avg_dlogd_norm_lim_iceland_com[1].iloc[6, 1:14], color='red', lw=3)
        ax6_pp.plot(x[min_bin_soil:max_bin_soil + 3], y_fit_nb_dry_tri_dlnd_renorm[min_bin_soil:max_bin_soil + 3],
                       color='#E69F00', linestyle=(0,(1,1)), label='Log-normal fit 3 modes', lw=4)
        ax6_pp.plot(x[min_bin_soil:max_bin_soil + 3], y_fit_nb_dry_tri_dlnd_mode1_renorm[min_bin_soil:max_bin_soil + 3],
                       label='Mode 1',
                       color='#6A3D9A', lw=2)
        ax6_pp.plot(x[min_bin_soil:max_bin_soil + 3], y_fit_nb_dry_tri_dlnd_mode2_renorm[min_bin_soil:max_bin_soil + 3],
                       label='Mode 2',
                       color='#CC79A7', lw=2)
        ax6_pp.plot(x[min_bin_soil:max_bin_soil + 3], y_fit_nb_dry_tri_dlnd_mode3_renorm[min_bin_soil:max_bin_soil + 3],
                       label='Mode 3',
                       color='maroon', lw=2)
        ax6_pp.set_xscale('log')
        ax6_pp.set_yscale('log')
        ax6_pp.set_ylim(10 ** (-4), 1.1)
        setup_axis(ax6_pp)
        ax6_pp.set_xlim(0.6, 30)
        ax6_pp.set_xticks([10 ** 0, 10 ** 1])
        ax6_pp.xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
        ax6_pp.xaxis.set_minor_formatter(NullFormatter())
        # Desactivate lines of minorticks
        ax6_pp.grid(which='minor', axis='x', linestyle=':', linewidth=0)  # No dibujar la línea
        ax6_pp.grid(which='minor', axis='y', linestyle=':', linewidth=0)  # No dibujar la línea
        fig.text(0.12, 0.92, 'Wet & dry PSDs', fontsize=20)
        fig.text(0.39, 0.92, 'Wet PSDs', fontsize=20)
        fig.text(0.7, 0.92, 'Dry PSDs', fontsize=20)
        fig.set_size_inches(16, 8)
        labels = [
            'Mean wet PSD top of sediment', 'Mean dry PSD top of sediment', 'Mean wet PSD sediment',
            'Mean dry PSD sediment', 'Mean wet PSD ripple', 'Mean dry PSD ripple',
            'Log-normal fit 3 modes', 'Mode 1', 'Mode 2', 'Mode 3',
            'Diff. flux u$_{*}$(ms⁻¹)∈(0.3,0.4]', 'Diff. flux u$_{*}$(ms⁻¹)∈(0.6,0.7]'
        ]

        l1 = Line2D([0, 1], [0.5, 0.5], linestyle=(0, (3, 1, 1, 1, 1, 1)), color='black', lw=4,
                    path_effects=[pe.Stroke(linewidth=4, foreground='black')])
        l2 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='black', lw=4,
                    path_effects=[pe.Stroke(linewidth=4, foreground='black')])
        l3 = Line2D([0, 1], [0.5, 0.5], linestyle=(0, (3, 1, 1, 1, 1, 1)), color='#D55E00', lw=4,
                    path_effects=[pe.Stroke(linewidth=4, foreground='#D55E00')])
        l4 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='#D55E00', lw=4,
                    path_effects=[pe.Stroke(linewidth=4, foreground='#D55E00')])
        l5 = Line2D([0, 1], [0.5, 0.5], linestyle=(0, (3, 1, 1, 1, 1, 1)), color='#0072B2', lw=4,
                    path_effects=[pe.Stroke(linewidth=4, foreground='#0072B2')])
        l6 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='#0072B2', lw=4,
                    path_effects=[pe.Stroke(linewidth=4, foreground='#0072B2')])
        l7 = Line2D([0, 1], [0.5, 0.5], linestyle=(0, (1, 1)), color='#E69F00', lw=2,
                    path_effects=[pe.Stroke(linewidth=2, foreground='#E69F00')])
        l8 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='#6A3D9A', lw=2,
                    path_effects=[pe.Stroke(linewidth=2, foreground='#6A3D9A')])
        l9 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='#CC79A7', lw=2,
                    path_effects=[pe.Stroke(linewidth=2, foreground='#CC79A7')])
        l10 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='maroon', lw=2,
                     path_effects=[pe.Stroke(linewidth=2, foreground='maroon')])
        l11 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='lightseagreen', lw=3,
                     path_effects=[pe.Stroke(linewidth=3, foreground='lightseagreen')])
        l12 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='red', lw=3,
                     path_effects=[pe.Stroke(linewidth=3, foreground='red')])

        handles = [l1, l2, l3, l4, l5, l6, l7, l8, l9, l10, l11, l12]

        # Añadir la leyenda debajo de todas las subtramas
        fig.legend(handles, labels, loc='lower center', ncol=6,
                   bbox_to_anchor=(0.45, -0.016), fontsize=10.5,
                   columnspacing=0.2, handlelength=3, handletextpad=0.3, labelspacing=0.1, frameon=False)
        fig.savefig(path_folder + 'PSD_soil_and_Fidas_iceland_corrected.png', bbox_inches='tight', dpi=200)


if fig_previous_tests_psds==True:
    #Plots in volume
    #Whole range Morocco
    fig=plt.figure()
    #plt.plot(diameters.diam_mean, ((crust_vol_fract['mean_crust_vol_frac_wet'][0])/100)/dlnd,label='Mean crust wet',color='green',linestyle='dashed')
    #plt.plot(diameters.diam_mean, ((crust_vol_fract['mean_crust_vol_frac_dry'][0])/100)/dlnd,label='Mean crust dry',color='green',linestyle='solid')
    plt.plot(diameters.diam_mean, ((paved_sed_vol_fract['mean_paved_sed_vol_frac_wet'][0])/100)/dlnd,label='Mean paved sediment wet',color='black',linestyle='dashed',lw=3)
    plt.plot(diameters.diam_mean, ((paved_sed_vol_fract['mean_paved_sed_vol_frac_dry'][0])/100)/dlnd,label='Mean paved sediment dry',color='black',linestyle='solid',lw=3)

    plt.xlabel('Mean diameter, $\mathregular{D_i}$ (µm)',size=20)
    plt.ylabel('Norm. dV/dln$\mathregular{D_i}$',size=20)
    plt.gca().minorticks_on()
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
    plt.xscale('log')
    plt.legend(ncol=1,loc='upper left',fontsize=16)
    plt.ylim(0,0.6)
    fig.savefig(path_folder + 'fig_supp_soilPSD_morocco_vol.png', bbox_inches='tight', dpi=200)

    #Common range with Fidas Morocco
    fig=plt.figure()
    plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], crust_wet_renorm_mean_dlnd[min_bin_soil:max_bin_soil],label='Mean crust wet',color='green',linestyle='dashed')
    plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], crust_dry_renorm_mean_dlnd[min_bin_soil:max_bin_soil],label='Mean crust dry',color='green',linestyle='solid')
    plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], paved_sed_wet_renorm_mean_dlnd[min_bin_soil:max_bin_soil],label='Mean paved sediment wet',color='orange',linestyle='dashed')
    plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], paved_sed_dry_renorm_mean_dlnd[min_bin_soil:max_bin_soil],label='Mean paved sediment dry',color='orange',linestyle='solid')

    plt.xlabel('Mean diameter, $\mathregular{D_i}$ (µm)',size=14)
    plt.ylabel('dV/dln$\mathregular{D_i}$',size=14)
    plt.gca().minorticks_on()
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
    plt.xscale('log')
    plt.legend(ncol=2,loc='lower right')
    fig.savefig(path_folder + 'fig_supp_soilPSD_morocco_vol_cutted.png', bbox_inches='tight', dpi=200)

    #Plots
    #plt.rc('ytick', labelsize=21)
    #plt.rc('xtick', labelsize=21)
    #1 Mean top of sediment wet and dry
    #2 Mean top of sediment wet + fit wet1 mode+ fit wet2modes+ fit wet3 modes
    #3 Mean top of sediment dry + fit dry1 mode+ fit dry2modes+ fit dry3 modes
    #4 Mean top of sediment dry + fit dry2 modes+ mode1+mode2
    #5 Mean top of sediment dry + fit dry3 modes+ mode1+mode2+mode3
    #6 Mean top of sediment wet + fit wet2 modes+ mode1+mode2
    #7 Mean top of sediment wet + fit wet3 modes+ mode1+mode2+mode3
    fig = plt.figure()
    plt.plot(diameters.diam_mean, ((surf_vol_fract['mean_surf_vol_frac_wet'][0]) / 100) / dlnd,
             label='Mean top of sediment wet', color='black', linestyle='dashed', lw=5)
    # plt.plot(diameters.diam_mean, ((surf_vol_fract['mean_surf_vol_frac_dry'][0])/100)/dlnd,label='Mean top of sediment dry',color='black',linestyle='solid',lw=3)
    # plt.plot(x, y_fit_wet_one, color='red',linestyle='dashed', label='Log-normal fit wet PSD 1 mode $\mu_1$='+str("{:.2f}".format(np.exp(popt_wet_one[0]))),lw=2)
    # plt.plot(x, y_fit_wet_bi, color='maroon', linestyle='dashed', label='Log-normal fit wet PSD 2 modes $\mu_1$='+ str(np.exp(mu1_fixed))+' $\mu_2$='+str("{:.2f}".format(np.exp(popt_wet_bi[2]))),lw=3)
    plt.plot(x, y_fit_wet_tri, color='orange', linestyle='dashed', label='Log-normal fit wet PSD 3 modes', lw=3)
    plt.plot(x, log_normal(x, mu1_fixed_wet, popt_wet_tri[0], popt_wet_tri[1]),
             label='Mode 1 $\mu_1$=ln(' + str(np.exp(mu1_fixed_wet)) + '), $\sigma_1$=' + str(
                 "{:.2f}".format(popt_wet_tri[0])) + ', $\\mathrm{scale}_{1}$=' + str(
                 "{:.2f}".format(popt_wet_tri[1])) + ', $\\mathrm{mode}_{1}$=' + str(
                 "{:.2f}".format(np.exp(mu1_fixed_wet) * np.exp(-(popt_wet_tri[0]) ** 2))),
             color='blue', lw=2)
    plt.plot(x, log_normal(x, popt_wet_tri[2], popt_wet_tri[3], popt_wet_tri[4]),
             label='Mode 2 $\mu_2$=ln(' + str("{:.2f}".format(np.exp(popt_wet_tri[2]))) + '), $\sigma_2$=' + str(
                 "{:.2f}".format(popt_wet_tri[3])) + ', $\\mathrm{scale}_{2}$=' + str(
                 "{:.2f}".format(popt_wet_tri[4])) + ', $\\mathrm{mode}_{2}$=' + str(
                 "{:.2f}".format(np.exp(popt_wet_tri[2]) * np.exp(-(popt_wet_tri[3]) ** 2))),
             color='violet', lw=2)
    plt.plot(x, log_normal(x, popt_wet_tri[5], popt_wet_tri[6], popt_wet_tri[7]),
             label='Mode 3 $\mu_3$=ln(' + str("{:.2f}".format(np.exp(popt_wet_tri[5]))) + '), $\sigma_3$=' + str(
                 "{:.2f}".format(popt_wet_tri[6])) + ', $\\mathrm{scale}_{3}$=' + str(
                 "{:.2f}".format(popt_wet_tri[7])) + ', $\\mathrm{mode}_{3}$=' + str(
                 "{:.2f}".format(np.exp(popt_wet_tri[5]) * np.exp(-(popt_wet_tri[6]) ** 2))),
             color='limegreen', lw=2)
    # plt.plot(x, y_fit_dry, color='red',linestyle='solid', label='Log-normal fit dry PSD')
    plt.xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', size=20)
    plt.ylabel('Norm. dV/dln$\mathregular{D_i}$', size=20)  # dV/dln$\mathregular{D_i}$
    plt.gca().minorticks_on()
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
    plt.xscale('log')
    plt.legend(ncol=1, loc='upper left', fontsize=16)
    plt.ylim(0, 0.65)
    fig.set_size_inches(10.5, 10)  # (16, 10)
    fig.savefig(path_folder + 'fig_supp_soilPSD_iceland_vol_dlnd_log_adjust.png', bbox_inches='tight', dpi=200)

    fig=plt.figure()
    plt.plot(diameters.diam_mean, ((surf_vol_fract['mean_surf_vol_frac_wet'][0])/100)/dlnd,label='Mean top of sediment wet',color='black',linestyle='dashed',lw=3)
    plt.plot(diameters.diam_mean, ((surf_vol_fract['mean_surf_vol_frac_dry'][0])/100)/dlnd,label='Mean top of sediment dry',color='black',linestyle='solid',lw=3)
    plt.plot(x, y_fit_wet_one, color='red',linestyle='dashed', label='Log-normal fit wet PSD')
    plt.plot(x, y_fit_dry_one, color='red',linestyle='solid', label='Log-normal fit dry PSD')
    plt.xlabel('Mean diameter, $\mathregular{D_i}$ (µm)',size=20)
    plt.ylabel('Norm. dV/dln$\mathregular{D_i}$',size=20) #dV/dln$\mathregular{D_i}$
    plt.gca().minorticks_on()
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
    plt.xscale('log')
    plt.legend(ncol=1,loc='upper left',fontsize=16)
    plt.ylim(0,0.6)
    #plt.rc('ytick', labelsize=21)
    #plt.rc('xtick', labelsize=21)
    fig.set_size_inches(16, 10)
    fig.savefig(path_folder + 'fig_supp_soilPSD_iceland_vol_dlnd_log_adjust.png', bbox_inches='tight', dpi=200)

    #Common range with Fidas Iceland
    fig=plt.figure()
    plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], surf_wet_renorm_mean_dlnd[min_bin_soil:max_bin_soil],label='Mean top of sediment wet',color='black',linestyle='dashed',lw=5)
    #plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], surf_dry_renorm_mean_dlnd[min_bin_soil:max_bin_soil],label='Mean top of sediment dry',color='black',linestyle='solid',lw=5)

    #plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], surf_wet_renorm_mean_fit_dlnd[min_bin_soil:max_bin_soil],label='Log-normal fit wet PSD',color='red',linestyle='dashed')
    #plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], surf_dry_renorm_mean_fit_dlnd[min_bin_soil:max_bin_soil],label='Log-normal fit dry PSD',color='red',linestyle='solid')

    #plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], y_fit_wet_one_dlnd_renorm[min_bin_soil:max_bin_soil],
    #         label='Log-normal fit 1 mode wet PSD', color='red', linestyle='dashed',lw=3)
    #plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], y_fit_wet_bi_dlnd_renorm[min_bin_soil:max_bin_soil],
    #         label='Log-normal fit 2 modes wet PSD', color='maroon', linestyle='dashed',lw=3)
    plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], y_fit_wet_tri_dlnd_renorm[min_bin_soil:max_bin_soil],
             label='Log-normal fit 3 modes wet PSD', color='orange', linestyle='dashed',lw=3)

    #plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], y_fit_dry_one_dlnd_renorm[min_bin_soil:max_bin_soil],
    #         label='Log-normal fit 1 mode dry PSD', color='red', linestyle='solid',lw=3)
    #plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], y_fit_dry_bi_dlnd_renorm[min_bin_soil:max_bin_soil],
    #         label='Log-normal fit 2 modes dry PSD', color='maroon', linestyle='solid',lw=3)
    #plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], y_fit_dry_tri_dlnd_renorm[min_bin_soil:max_bin_soil],
    #         label='Log-normal fit 3 modes dry PSD', color='orange', linestyle='solid',lw=3)
    plt.plot(x[min_bin_soil:max_bin_soil], y_fit_wet_tri_dlnd_mode1_renorm[min_bin_soil:max_bin_soil],
             label='Mode 1',
             color='blue', lw=2)
    plt.plot(x[min_bin_soil:max_bin_soil], y_fit_wet_tri_dlnd_mode2_renorm[min_bin_soil:max_bin_soil],
             label='Mode 2',
             color='violet', lw=2)
    plt.plot(x[min_bin_soil:max_bin_soil], y_fit_wet_tri_dlnd_mode3_renorm[min_bin_soil:max_bin_soil],
             label='Mode 3',
             color='limegreen', lw=2)

    plt.xlabel('Mean diameter, $\mathregular{D_i}$ (µm)',size=14)
    plt.ylabel('Norm. dV/dln$\mathregular{D_i}$',size=14) #dV/dln$\mathregular{D_i}$
    plt.gca().minorticks_on()
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
    plt.xscale('log')
    plt.legend(loc='upper left',fontsize=16)
    fig.set_size_inches(16, 10)
    plt.xlim(0.4, 40)
    plt.ylim(0, 1.70)
    fig.set_size_inches(10.5, 10)
    fig.savefig(path_folder + 'fig_supp_soilPSD_iceland_vol_dlnd_cutted_log_adjust.png', bbox_inches='tight', dpi=200)


    #Plots in number
    #Whole range Morocco
    fig=plt.figure()
    plt.plot(diameters.diam_mean, (((crust_vol_fract['mean_crust_vol_frac_wet'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3)))/((crust_vol_fract['mean_crust_vol_frac_wet'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3))).sum())/dlnd,label='Mean crust wet',color='green',linestyle='dashed')
    plt.plot(diameters.diam_mean, (((crust_vol_fract['mean_crust_vol_frac_dry'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3)))/((crust_vol_fract['mean_crust_vol_frac_dry'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3))).sum())/dlnd,label='Mean crust dry',color='green',linestyle='solid')

    plt.plot(diameters.diam_mean, (((paved_sed_vol_fract['mean_paved_sed_vol_frac_wet'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3)))/((paved_sed_vol_fract['mean_paved_sed_vol_frac_wet'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3))).sum())/dlnd,label='Mean paved sediment wet',color='black',linestyle='dashed',lw=3)
    plt.plot(diameters.diam_mean, (((paved_sed_vol_fract['mean_paved_sed_vol_frac_dry'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3)))/((paved_sed_vol_fract['mean_paved_sed_vol_frac_dry'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3))).sum())/dlnd,label='Mean paved sediment dry',color='black',linestyle='solid',lw=3)
    plt.xlabel('Mean diameter, $\mathregular{D_i}$ (µm)',size=20)
    plt.ylabel('Norm. dN/dln$\mathregular{D_i}$',size=20)
    plt.gca().minorticks_on()
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
    plt.xscale('log')
    plt.legend(loc='upper right',fontsize=16)
    plt.ylim(0,1.5)
    fig.savefig(path_folder + 'fig_supp_soilPSD_morocco_nb.png', bbox_inches='tight', dpi=200)

    #Whole range Iceland
    fig=plt.figure()
    plt.plot(diameters.diam_mean, (((surf_vol_fract['mean_surf_vol_frac_wet'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3)))/((surf_vol_fract['mean_surf_vol_frac_wet'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3))).sum())/dlnd,label='Mean top of sediment wet',color='black',linestyle='dashed',lw=5)
    #plt.plot(diameters.diam_mean, (((surf_vol_fract['mean_surf_vol_frac_dry'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3)))/((surf_vol_fract['mean_surf_vol_frac_dry'][0]/100)* 6 / (math.pi  * ((diameters.diam_mean * pow(10, -6)) ** 3))).sum())/dlnd,label='Mean top of sediment dry',color='black',linestyle='solid',lw=3)
    #plt.plot(x, y_fit_nb_wet_one_dlnd, color='red',linestyle='dashed', label='Log-normal fit 1 mode wet PSD')
    #plt.plot(x, y_fit_nb_dry_one_dlnd, color='red',linestyle='solid', label='Log-normal fit 1 mode dry PSD')
    #plt.plot(x, y_fit_nb_wet_bi_dlnd, color='maroon',linestyle='dashed', label='Log-normal fit 2 modes wet PSD')
    #plt.plot(x, y_fit_nb_dry_bi_dlnd, color='maroon',linestyle='solid', label='Log-normal fit 2 modes dry PSD')
    plt.plot(x, y_fit_nb_wet_tri_dlnd, color='orange',linestyle='dashed', label='Log-normal fit wet 3 modes PSD',lw=3)
    plt.plot(x, y_fit_nb_wet_tri_dlnd_mode1,
             label='Mode 1',
             color='blue', lw=2)
    plt.plot(x, y_fit_nb_wet_tri_dlnd_mode2,
             label='Mode 2',
             color='violet', lw=2)
    plt.plot(x, y_fit_nb_wet_tri_dlnd_mode3,
             label='Mode 3',
             color='limegreen', lw=2)
    #plt.plot(x, y_fit_nb_dry_tri_dlnd, color='orange',linestyle='solid', label='Log-normal fit 3 modes dry PSD')
    plt.xlabel('Mean diameter, $\mathregular{D_i}$ (µm)',size=20)
    plt.ylabel('Norm. dN/dln$\mathregular{D_i}$',size=20)
    plt.gca().minorticks_on()
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
    plt.xscale('log')
    plt.legend(loc='upper right',fontsize=16)
    plt.ylim(0,1.5)
    fig.savefig(path_folder + 'fig_supp_soilPSD_iceland_nb_dlnd_log_adjust.png', bbox_inches='tight', dpi=200)

    #Common range with Fidas Morocco
    fig=plt.figure()
    plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], paved_sed_wet_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil],label='Mean paved sediment wet',color='black',linestyle='dashed',lw=5)
    plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], paved_sed_dry_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil],label='Mean paved sediment dry',color='black',linestyle='solid',lw=5)

    plt.xlabel('Mean diameter, $\mathregular{D_i}$ (µm)',size=20)
    plt.ylabel('Norm. dN/dln$\mathregular{D_i}$',size=20)
    plt.gca().minorticks_on()
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
    plt.xscale('log')
    plt.legend(loc='upper right',fontsize=16)
    plt.ylim(0,2.6)
    fig.savefig(path_folder + 'fig_supp_soilPSD_morocco_nb_dlnd_cutted_log_adjust.png', bbox_inches='tight', dpi=200)

    #Common range with Fidas Iceland
    fig=plt.figure()
    plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], surf_wet_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil],label='Mean top of sediment wet',color='black',linestyle='dashed',lw=5)
    #plt.plot(diameters.diam_mean[min_bin_soil:max_bin_soil], surf_dry_renorm_mean_dlnd_nb[min_bin_soil:max_bin_soil],label='Mean top of sediment dry',color='black',linestyle='solid',lw=5)
    #plt.plot(x[min_bin_soil:max_bin_soil], y_fit_nb_wet_one_dlnd_renorm[min_bin_soil:max_bin_soil], color='red',linestyle='dashed', label='Log-normal fit 1 mode wet PSD')
    #plt.plot(x[min_bin_soil:max_bin_soil], y_fit_nb_dry_one_dlnd_renorm[min_bin_soil:max_bin_soil], color='red',linestyle='solid', label='Log-normal fit 1 mode dry PSD')
    #plt.plot(x[min_bin_soil:max_bin_soil], y_fit_nb_wet_bi_dlnd_renorm[min_bin_soil:max_bin_soil], color='maroon',linestyle='dashed', label='Log-normal fit 2 modes wet PSD')
    #plt.plot(x[min_bin_soil:max_bin_soil], y_fit_nb_dry_bi_dlnd_renorm[min_bin_soil:max_bin_soil], color='maroon',linestyle='solid', label='Log-normal fit 2 modes dry PSD')
    plt.plot(x[min_bin_soil:max_bin_soil], y_fit_nb_wet_tri_dlnd_renorm[min_bin_soil:max_bin_soil], color='orange',linestyle='dashed', label='Log-normal fit 3 modes wet PSD')
    #plt.plot(x[min_bin_soil:max_bin_soil], y_fit_nb_dry_tri_dlnd_renorm[min_bin_soil:max_bin_soil], color='orange',linestyle='solid', label='Log-normal fit 3 modes dry PSD')
    plt.plot(x[min_bin_soil:max_bin_soil], y_fit_nb_wet_tri_dlnd_mode1_renorm[min_bin_soil:max_bin_soil],
             label='Mode 1',
             color='blue', lw=2)
    plt.plot(x[min_bin_soil:max_bin_soil], y_fit_nb_wet_tri_dlnd_mode2_renorm[min_bin_soil:max_bin_soil],
             label='Mode 2',
             color='violet', lw=2)
    plt.plot(x[min_bin_soil:max_bin_soil], y_fit_nb_wet_tri_dlnd_mode3_renorm[min_bin_soil:max_bin_soil],
             label='Mode 3',
             color='limegreen', lw=2)
    plt.xlabel('Mean diameter, $\mathregular{D_i}$ (µm)',size=20)
    plt.ylabel('Norm. dN/dln$\mathregular{D_i}$',size=20)
    plt.gca().minorticks_on()
    plt.gca().xaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().xaxis.grid(which='major', color='black', linestyle='solid')
    plt.gca().yaxis.grid(which='minor', color='gray', linestyle='dashed')
    plt.gca().yaxis.grid(which='major', color='black', linestyle='solid')
    plt.xscale('log')
    plt.legend(loc='upper right',fontsize=16)
    plt.ylim(0,2.6)
    plt.xlim(0.4, 40)
    fig.set_size_inches(10.5, 10)
    fig.savefig(path_folder + 'fig_supp_soilPSD_iceland_nb_cutted.png', bbox_inches='tight', dpi=200)

###plot comparison morocco and iceland + soil PSDs
###plot comparison morocco and iceland
def plot_comparison_morocco_iceland_fig6(title, lab_var_top, lab_var_bottom,
                                         surf_wet_renorm_mean_fit_dlnd, y_fit_nb_dlnd_renorm,
                                         dN_dlnD_renorm_morocco, dN_dlnD_renorm_iceland,
                                         paved_sed_wet_renorm_mean_dlnd_nb, paved_sed_dry_renorm_mean_dlnd_nb,
                                         surf_wet_renorm_mean_dlnd_nb, surf_dry_renorm_mean_dlnd_nb,
                                         dV_dlnD_renorm_morocco, dV_dlnD_renorm_iceland, paved_sed_wet_renorm_mean_dlnd,
                                         paved_sed_dry_renorm_mean_dlnd,
                                         surf_wet_renorm_mean_dlnd, surf_dry_renorm_mean_dlnd,
                                         psd_dataframe_lower_wd_u_star_avg_dlogd,
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd,
                                         psd_data_smps_wd_u_star_avg_dlogd,
                                         se_psd_data_smps_wd_u_star_avg_dlogd,
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
                                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim,
                                         se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim,
                                         nb_samples_psd_dataframe_lower_wd_u_star_avg_dlogd,
                                         nb_samples_psd_data_smps_wd_u_star_avg_dlogd,
                                         diameters, diameters_smps, diameterss, u_star_law,
                                         path_folder, name):
    # title can be 'Upper fidas', 'Lower fidas' or 'Diffusive flux'
    # mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
    #            np.log(diameters.diam_max) - np.log(diameters.diam_min))
    # lab='dN/dlogd (# m⁻³)' or 'Norm. dN/dlogd' or 'dM/dlogd (μgm⁻³)' or 'Norm. dM/dlogd'
    # type_events can be 'haboobs' or 'regular' or 'all'
    plt.rc('ytick', labelsize=21)
    plt.rc('xtick', labelsize=21)

    labels_u_star_intervals = np.sort(u_star_law.intervals.unique())
    labels_u_star_intervals = labels_u_star_intervals[0:-1]
    colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
                  'black']

    if lab_var_top == 'Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$' and title == 'Diffusive flux':
        ymin_top = 1 * 10 ** (-4)
        ymax_top = 1.1
        y_top0_2 = 0.453 + 0.428
        # y_bottom0 = 0.30
        y_bottom0_2 = 0.322 + 0.428
        x_left0_2 = 0.329
        x_right0_2 = 0.461
        x_left1_2 = 0.767
        x_right1_2 = 0.899
    if lab_var_bottom == 'Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$' and title == 'Diffusive flux':
        ymin_bottom = 1 * 10 ** (-4)
        ymax_bottom = 1.7
        y_top0 = 0.44
        y_bottom0 = 0.24
        x_left0 = 0.18
        x_right0 = 0.340
        x_left1 = 0.619
        x_right1 = 0.769

    # titles_subplots = ['Wind Dir.: (≥330º - ≤360º) & (≥0º - <150º)','Wind Dir.: (≥150º - <330º) ',]
    titles_subplots = ['Morocco', 'Iceland']

    gs_top = plt.GridSpec(3, 2, hspace=0.06, wspace=0.3, height_ratios=[1.3, 0.3, 1.3])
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

    gs_extra1_u = plt.GridSpec(1, 1, top=y_top0_2, bottom=y_bottom0_2, left=x_left0_2, right=x_right0_2)
    gs_extra2_u = plt.GridSpec(1, 1, top=y_top0_2, bottom=y_bottom0_2, left=x_left1_2, right=x_right1_2)
    extra_axes_u = []
    extra1_u = fig.add_subplot(gs_extra1_u[0, 0])
    extra2_u = fig.add_subplot(gs_extra2_u[0, 0])

    extra_axes_u = [extra1_u, extra2_u]

    extra_axes = []
    extra1 = fig.add_subplot(gs_extra1[0, 0])
    extra2 = fig.add_subplot(gs_extra2[0, 0])

    extra_axes = [extra1, extra2]

    # Top subplots
    ax1 = all_axes[0]  # left panel Morocco
    ax1.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_morocco, '-', color='black', lw=4)
    ax1.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_morocco, '--', color='lime', lw=4)
    ax1.plot(diameterss.diam_mean[26:59], paved_sed_wet_renorm_mean_dlnd_nb[26:59], linestyle='dotted',
             color='black', lw=3)
    ax1.plot(diameterss.diam_mean[26:59], paved_sed_dry_renorm_mean_dlnd_nb[26:59],
             color='black', lw=3)
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd.shape[0]):
        ax1.plot(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                 markersize=17, color=colors_lab[j])
        ax1.fill_between(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:] +
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:], alpha=0.3,
                         facecolor=colors_lab[j])
        ax1.fill_between(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:] -
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                         where=((psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:]) > 0), alpha=0.3,
                         facecolor=colors_lab[j])
    # if title=='Diffusive flux':
    # ax1.axvline(x=diameters.diam_mean[2], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)

    ax2 = all_axes[1]  # right panel Iceland
    i = 1  # This is to only plot the wind sector from western
    ax2.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_iceland, '-', color='black', lw=4)
    ax2.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_iceland, '--', color='lime', lw=4, label='BFT λ=12')
    ax2.plot(diameterss.diam_mean[30:62], surf_wet_renorm_mean_dlnd_nb[30:62], linestyle='dotted',
             color='black', lw=3, label='FDPSD')
    ax2.plot(diameterss.diam_mean[30:62], y_fit_nb_dlnd_renorm[30:62], color='black', linestyle='dashed', lw=3,
             label='FDPSD Log-fit')

    ax2.plot(diameterss.diam_mean[30:62], surf_dry_renorm_mean_dlnd_nb[30:62],
             color='black', lw=3, label='MDPSD')
    for j in range(psd_data_smps_wd_u_star_avg_dlogd[1].shape[0]):
        ax2.plot(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                 markersize=17, color=colors_lab[j], label='data')
        ax2.fill_between(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2] +
                         se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2], alpha=0.3,
                         facecolor=colors_lab[j])
        ax2.fill_between(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2] -
                         se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                         where=((psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2] -
                                 se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2]) > 0), alpha=0.3,
                         facecolor=colors_lab[j])
    # if title=='Diffusive flux':
    # ax2.axvline(x=diameters_smps.diam_mean[2], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
    # ax2.axvline(x=diameters_smps.diam_mean[13], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
    handles, labels = ax2.get_legend_handles_labels()
    labs_int = []
    for s, ind in enumerate(labels_u_star_intervals):
        labs_int.append('u$_{*}$(ms⁻¹)∈' + labels_u_star_intervals[s])
    labs_int_reg = labels[0:4] + labs_int
    l1 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='black', lw=5)
    l2 = Line2D([0, 1], [0.5, 0.5], linestyle="dashed", color='lime', lw=4)
    l3 = Line2D([0, 1], [0.5, 0.5], linestyle="dashed", color='black', lw=3)
    l2.set_dashes([2, 1])
    l3.set_dashes([2.5, 0.7])
    leg = ax1.legend(
        [(l1, l2), handles[1], l3, handles[3], handles[4], handles[5], handles[6], handles[7], handles[8], handles[9],
         handles[10], handles[11]], labs_int_reg, loc='lower left', bbox_to_anchor=(-0.20, -0.33), ncol=6, fontsize=12,
        columnspacing=0.4, handlelength=2, frameon=False)
    leg_lines = leg.get_lines()
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)

    # Extra subplots top plots
    ax7 = extra_axes_u[0]
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd.shape[0]):
        ax7.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_morocco, '-', color='black', lw=4)
        ax7.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_morocco, '--', color='lime', lw=4)
        ax7.plot(diameterss.diam_mean[26:59], paved_sed_wet_renorm_mean_dlnd_nb[26:59], linestyle='dotted',
                 color='black', lw=3)
        ax7.plot(diameterss.diam_mean[26:59], paved_sed_dry_renorm_mean_dlnd_nb[26:59],
                 color='black', lw=3)
        ax7.plot(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                 markersize=17, color=colors_lab[j], label='data')
        ax7.fill_between(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:] +
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:], alpha=0.3,
                         facecolor=colors_lab[j])
        ax7.fill_between(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:] -
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                         where=((psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:]) > 0), alpha=0.3,
                         facecolor=colors_lab[j])

    ax8 = extra_axes_u[1]  # Right panel Iceland
    for j in range(psd_data_smps_wd_u_star_avg_dlogd[1].shape[0]):
        ax8.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_iceland, '-', color='black', lw=4)
        ax8.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_iceland, '--', color='lime', lw=4)
        ax8.plot(diameterss.diam_mean[30:62], surf_wet_renorm_mean_dlnd_nb[30:62], linestyle='dotted',
                 color='black', lw=3)
        ax8.plot(diameterss.diam_mean[30:62], y_fit_nb_dlnd_renorm[30:62], color='black', linestyle='dashed',
                 label='FDPSD Log-fit', lw=3)

        ax8.plot(diameterss.diam_mean[30:62], surf_dry_renorm_mean_dlnd_nb[30:62],
                 color='black', lw=3)
        ax8.plot(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                 markersize=17, color=colors_lab[j], label='data')
        ax8.fill_between(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2] +
                         se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2], alpha=0.3,
                         facecolor=colors_lab[j])
        ax8.fill_between(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2] -
                         se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                         where=((psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2] -
                                 se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2]) > 0), alpha=0.3,
                         facecolor=colors_lab[j])
    for s, ax11 in enumerate(extra_axes_u):
        ax11.set_ylim(ymin_top, ymax_top)
        ax11.set_xlim(0.18, 43)  # (0.01,43)
        plt.rc('ytick', labelsize=21)
        plt.rc('xtick', labelsize=21)
        ax11.set_xscale('log')
        ax11.set_yscale('log')
        y_minor = mticker.LogLocator(base=10.0, subs=np.arange(1.0, 10.0) * 0.1, numticks=10)
        ax11.yaxis.set_minor_locator(y_minor)
        ax11.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax11.xaxis.set_minor_locator(y_minor)
        ax11.xaxis.set_minor_formatter(mticker.NullFormatter())
        log_locator_major = mticker.LogLocator(base=10.0, numticks=2)
        ax11.yaxis.set_major_locator(log_locator_major)
        # Set major locator for x-axis with base 10
        ax11.xaxis.set_major_locator(mticker.LogLocator(base=10.0))
        ax11.grid(b=True, which='major', color='k', linestyle='-')
        ax11.grid(b=True, which='minor', color='grey', linestyle='--')
        ax11.axvline(x=diameters_smps.diam_mean[1], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        ax11.axvline(x=diameters_smps.diam_mean[11], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        # ax1.title.set_text(titles_subplots[i])
    # Bottom subplots
    ax3 = all_axes[2]  # left panel Morocco
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.shape[0]):
        ax3.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_morocco, '-', color='black', lw=4)
        ax3.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_morocco, '--', color='lime', lw=4)
        ax3.plot(diameterss.diam_mean[26:59], paved_sed_wet_renorm_mean_dlnd[26:59], linestyle='dotted',
                 color='black', lw=3)
        ax3.plot(diameterss.diam_mean[26:59], paved_sed_dry_renorm_mean_dlnd[26:59],
                 color='black', lw=3)
        ax3.plot(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:],
                 markersize=17, color=colors_lab[j])
        ax3.fill_between(diameters.diam_mean.iloc[2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:] +
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:], alpha=0.3,
                         facecolor=colors_lab[j])
        ax3.fill_between(diameters.diam_mean.iloc[2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:] -
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:], where=((
                                                                                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[
                                                                                                         j,
                                                                                                         2:] -
                                                                                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[
                                                                                                         j,
                                                                                                         2:]) > 0),
                         alpha=0.3, facecolor=colors_lab[j])
    if title == 'Diffusive flux':
        ax3.axvline(x=diameters.diam_mean[4], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        ax3.axvline(x=diameters.diam_mean[14], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
    i = 1
    ax4 = all_axes[3]  # Right panel Iceland
    for j in range(psd_data_smps_wd_u_star_avg_dlogd_norm_lim[1].shape[0]):
        ax4.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_iceland, '-', color='black', lw=4)
        ax4.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_iceland, '--', color='lime', lw=4)
        ax4.plot(diameterss.diam_mean[30:62], surf_wet_renorm_mean_dlnd[30:62], linestyle='dotted',
                 color='black', lw=3)
        ax4.plot(diameterss.diam_mean[30:62],
                 surf_wet_renorm_mean_fit_dlnd[30:62], color='black', linestyle='dashed', label='FDPSD Log-fit', lw=3)

        ax4.plot(diameterss.diam_mean[30:62], surf_dry_renorm_mean_dlnd[30:62],
                 color='black', lw=3)
        ax4.plot(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2],
                 markersize=14, color=colors_lab[j])
        ax4.fill_between(diameters_smps.diam_mean.iloc[1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2] +
                         se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2], alpha=0.3,
                         facecolor=colors_lab[j])
        ax4.fill_between(diameters_smps.diam_mean.iloc[1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2] -
                         se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2], where=((
                                                                                                        psd_data_smps_wd_u_star_avg_dlogd_norm_lim[
                                                                                                            i].iloc[
                                                                                                        j, 1:-2] -
                                                                                                        se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[
                                                                                                            i].iloc[
                                                                                                        j, 1:-2]) > 0),
                         alpha=0.3, facecolor=colors_lab[j])
    for s, ax in enumerate(all_axes):
        if s < 2:
            ax.set_ylim(ymin_top, ymax_top)
            ax.set_title(titles_subplots[s], fontsize=25)
            ax.set_ylabel(lab_var_top, fontsize=25)
            ax.set_xscale('log')
        else:
            ax.set_ylim(ymin_bottom, ymax_bottom)
            ax.set_ylabel(lab_var_bottom, fontsize=25)
            ax.set_xscale('log')
            ax.yaxis.set_minor_locator(AutoMinorLocator())
        ax.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=25)
        ax.set_xlim(0.18, 43)  # (0.01,43)
        plt.rc('ytick', labelsize=21)
        plt.rc('xtick', labelsize=21)
        ax.grid(b=True, which='major', color='k', linestyle='-')
        ax.grid(b=True, which='minor', color='grey', linestyle='--')
        # ax1.title.set_text(titles_subplots[i])
        # ax1.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=22)
    if title == 'Diffusive flux':
        ax4.axvline(x=diameters_smps.diam_mean[1], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        ax4.axvline(x=diameters_smps.diam_mean[11], color='darkred', linestyle='dashed', linewidth=4, zorder=0)

    # Extra subplots
    ax5 = extra_axes[0]
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.shape[0]):
        ax5.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_morocco, '-', color='black', lw=4)
        ax5.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_morocco, '--', color='lime', lw=4)
        ax5.plot(diameterss.diam_mean[26:59], paved_sed_wet_renorm_mean_dlnd[26:59], linestyle='dotted',
                 color='black', lw=3)
        ax5.plot(diameterss.diam_mean[26:59], paved_sed_dry_renorm_mean_dlnd[26:59],
                 color='black', lw=3)
        ax5.plot(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:],
                 markersize=17, color=colors_lab[j])
        ax5.fill_between(diameters.diam_mean.iloc[2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:] +
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:], alpha=0.3,
                         facecolor=colors_lab[j])
        ax5.fill_between(diameters.diam_mean.iloc[2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:] -
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:], where=((
                                                                                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[
                                                                                                         j,
                                                                                                         2:] -
                                                                                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[
                                                                                                         j,
                                                                                                         2:]) > 0),
                         alpha=0.3, facecolor=colors_lab[j])

    ax6 = extra_axes[1]  # Right panel Iceland
    for j in range(psd_data_smps_wd_u_star_avg_dlogd_norm_lim[1].shape[0]):
        ax6.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_iceland, '-', color='black', lw=4)
        ax6.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_iceland, '--', color='lime', lw=4)
        ax6.plot(diameterss.diam_mean[30:62], surf_wet_renorm_mean_dlnd[30:62], linestyle='dotted',
                 color='black', lw=3)
        ax6.plot(diameterss.diam_mean[30:62],
                 surf_wet_renorm_mean_fit_dlnd[30:62], color='black', linestyle='dashed', label='FDPSD Log-fit', lw=3)

        ax6.plot(diameterss.diam_mean[30:62], surf_dry_renorm_mean_dlnd[30:62],
                 color='black', lw=3)
        ax6.plot(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2],
                 markersize=17, color=colors_lab[j])
        ax6.fill_between(diameters_smps.diam_mean.iloc[1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2] +
                         se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2], alpha=0.3,
                         facecolor=colors_lab[j])
        ax6.fill_between(diameters_smps.diam_mean.iloc[1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2] -
                         se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2], where=((
                                                                                                        psd_data_smps_wd_u_star_avg_dlogd_norm_lim[
                                                                                                            i].iloc[
                                                                                                        j, 1:-2] -
                                                                                                        se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[
                                                                                                            i].iloc[
                                                                                                        j, 1:-2]) > 0),
                         alpha=0.3, facecolor=colors_lab[j])
        ax6.grid(b=True, which='major', color='k', linestyle='-')
    for s, ax10 in enumerate(extra_axes):
        ax10.set_ylim(ymin_bottom, ymax_bottom)
        ax10.set_xlim(0.18, 43)  # (0.01,43)
        plt.rc('ytick', labelsize=21)
        plt.rc('xtick', labelsize=21)
        ax10.set_xscale('log')
        ax10.set_yscale('log')
        y_minor = mticker.LogLocator(base=10.0, subs=np.arange(1.0, 10.0) * 0.1, numticks=10)
        ax10.yaxis.set_minor_locator(y_minor)
        ax10.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax10.xaxis.set_minor_locator(y_minor)
        ax10.xaxis.set_minor_formatter(mticker.NullFormatter())
        log_locator_major = mticker.LogLocator(base=10.0, numticks=2)
        ax10.yaxis.set_major_locator(log_locator_major)
        # Set major locator for x-axis with base 10
        ax10.xaxis.set_major_locator(mticker.LogLocator(base=10.0))
        ax10.grid(b=True, which='major', color='k', linestyle='-')
        ax10.grid(b=True, which='minor', color='grey', linestyle='--')
        ax10.axvline(x=diameters_smps.diam_mean[1], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        ax10.axvline(x=diameters_smps.diam_mean[11], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        # ax1.title.set_text(titles_subplots[i])

    fig.text(0.074, 0.89, '(a)', fontsize=26)
    fig.text(0.515, 0.89, '(b)', fontsize=26)
    fig.text(0.074, 0.427, '(c)', fontsize=26)
    fig.text(0.515, 0.427, '(d)', fontsize=26)
    fig.tight_layout()
    fig.set_size_inches(14, 13)
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=200)

def plot_comparison_morocco_iceland_withBFT_soil_fidas(title, lab_var_top, lab_var_bottom,
                                         dN_dlnD_renorm_morocco, dN_dlnD_renorm_iceland,
                                         paved_sed_wet_renorm_mean_dlnd_nb, paved_sed_dry_renorm_mean_dlnd_nb,
                                         surf_wet_renorm_mean_dlnd_nb, surf_dry_renorm_mean_dlnd_nb,
                                         dV_dlnD_renorm_morocco, dV_dlnD_renorm_iceland, paved_sed_wet_renorm_mean_dlnd,
                                         paved_sed_dry_renorm_mean_dlnd,
                                         surf_wet_renorm_mean_dlnd, surf_dry_renorm_mean_dlnd,
                                         psd_dataframe_lower_wd_u_star_avg_dlogd,
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd,
                                         psd_data_smps_wd_u_star_avg_dlogd,
                                         se_psd_data_smps_wd_u_star_avg_dlogd,
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
                                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim,
                                         se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim,
                                         diameters, diameters_smps, diameterss, u_star_law,
                                         path_folder, name):
    # title can be 'Upper fidas', 'Lower fidas' or 'Diffusive flux'
    # lab='dN/dlogd (# m⁻³)' or 'Norm. dN/dlogd' or 'dM/dlogd (μgm⁻³)' or 'Norm. dM/dlogd'
    plt.rc('ytick', labelsize=21)
    plt.rc('xtick', labelsize=21)


    labels_u_star_intervals = ['(0.4-0.5]','(0.6-0.7]']
    colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
                  'black']

    if lab_var_bottom == 'Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$' and title == 'Diffusive flux':
        ymin_bottom = 1 * 10 ** (-4)
        ymax_bottom = 10
    if lab_var_top == 'Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$' and title == 'Diffusive flux':
        ymin_top = 3 * 10 ** (-4)
        ymax_top = 10

    titles_subplots = ['Morocco', 'Iceland']

    gs_top = plt.GridSpec(3, 2, hspace=0.06, wspace=0.3, height_ratios=[1.3, 0.3, 1.3])
    fig = plt.figure()
    all_axes = []
    for i in range(0, 3):
        if i == 1:
            continue
        else:
            axe0 = fig.add_subplot(gs_top[i, 0])
            axe1 = fig.add_subplot(gs_top[i, 1])

        all_axes = all_axes + [axe0] + [axe1]

    # Top subplots
    ax3 = all_axes[0]  # left panel Morocco
    ax3.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_morocco, '-', color='black', lw=4)
    ax3.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_morocco, '--', color='lime', lw=4)
    ax3.plot(diameterss.diam_mean[26:59], paved_sed_wet_renorm_mean_dlnd[26:59], linestyle='dotted',
             color='black', lw=4)
    ax3.plot(diameterss.diam_mean[26:59], paved_sed_dry_renorm_mean_dlnd[26:59],
             color='black', lw=4)
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.shape[0]):
        if j==4:
            ax3.plot(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:],
                     markersize=17, color=colors_lab[j],lw=3)
            ax3.fill_between(diameters.diam_mean.iloc[2:],
                             psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:],
                             psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:] +
                             se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:], alpha=0.3,
                             facecolor=colors_lab[j])
            ax3.fill_between(diameters.diam_mean.iloc[2:],
                             psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:],
                             psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:] -
                             se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:], where=((
                                                                                                             psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[
                                                                                                             j,
                                                                                                             2:] -
                                                                                                             se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[
                                                                                                             j,
                                                                                                             2:]) > 0),
                             alpha=0.3, facecolor=colors_lab[j])
    i = 1
    ax4 = all_axes[1]  # Right panel Iceland
    ax4.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_iceland, '-', color='black', lw=4)
    ax4.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_iceland, '--', color='lime', lw=4)
    ax4.plot(diameterss.diam_mean[30:62], surf_wet_renorm_mean_dlnd[30:62], linestyle='dotted',
             color='black', lw=4)
    ax4.plot(diameterss.diam_mean[30:62], surf_dry_renorm_mean_dlnd[30:62],
             color='black', lw=4)
    for j in range(psd_data_smps_wd_u_star_avg_dlogd_norm_lim[1].shape[0]):
        if j==4 or j==6:
            #ax4.plot(diameterss.diam_mean[30:62],
            #         surf_wet_renorm_mean_fit_dlnd[30:62], color='black', linestyle='dashed', label='FDPSD Log-fit', lw=3)
            ax4.plot(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2],
                     markersize=14, color=colors_lab[j],lw=3)
            ax4.fill_between(diameters_smps.diam_mean.iloc[1:-2],
                             psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2],
                             psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2] +
                             se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2], alpha=0.3,
                             facecolor=colors_lab[j])
            ax4.fill_between(diameters_smps.diam_mean.iloc[1:-2],
                             psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2],
                             psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2] -
                             se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2], where=((
                                                                                                            psd_data_smps_wd_u_star_avg_dlogd_norm_lim[
                                                                                                                i].iloc[
                                                                                                            j, 1:-2] -
                                                                                                            se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[
                                                                                                                i].iloc[
                                                                                                            j, 1:-2]) > 0),
                             alpha=0.3, facecolor=colors_lab[j])
    # Bottom subplots
    ax1 = all_axes[2]  # left panel Morocco
    ax1.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_morocco, '-', color='black', lw=4)
    ax1.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_morocco, '--', color='lime', lw=4)
    ax1.plot(diameterss.diam_mean[26:59], paved_sed_wet_renorm_mean_dlnd_nb[26:59], linestyle='dotted',
             color='black', lw=4)
    ax1.plot(diameterss.diam_mean[26:59], paved_sed_dry_renorm_mean_dlnd_nb[26:59],
             color='black', lw=4)
    for j in range(psd_dataframe_lower_wd_u_star_avg_dlogd.shape[0]):
        if j==4:
            ax1.plot(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                     markersize=17, color=colors_lab[j],lw=3)
            ax1.fill_between(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                             psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:] +
                             se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:], alpha=0.3,
                             facecolor=colors_lab[j])
            ax1.fill_between(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                             psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:] -
                             se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                             where=((psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:] -
                                     se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:]) > 0), alpha=0.3,
                             facecolor=colors_lab[j])
    # if title=='Diffusive flux':
    # ax1.axvline(x=diameters.diam_mean[2], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)

    ax2 = all_axes[3]  # right panel Iceland
    i = 1  # This is to only plot the wind sector from western
    ax2.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_iceland, '-', color='black', lw=4)
    ax2.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_iceland, '--', color='lime', lw=4, label='BFT λ=12')
    ax2.plot(diameterss.diam_mean[30:62], surf_wet_renorm_mean_dlnd_nb[30:62], linestyle='dotted',
             color='black', lw=4, label='FDPSD')
    #ax2.plot(diameterss.diam_mean[30:62], y_fit_nb_dlnd_renorm[30:62], color='black', linestyle='dashed', lw=3,
    #         label='FDPSD Log-fit')
    ax2.plot(diameterss.diam_mean[30:62], surf_dry_renorm_mean_dlnd_nb[30:62],
             color='black', lw=4, label='MDPSD')
    for j in range(psd_data_smps_wd_u_star_avg_dlogd[1].shape[0]):
        if j==4 or j==6:
            ax2.plot(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                     markersize=17, color=colors_lab[j], label='data',lw=3)
            ax2.fill_between(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                             psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2] +
                             se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2], alpha=0.3,
                             facecolor=colors_lab[j])
            ax2.fill_between(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                             psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2] -
                             se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                             where=((psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2] -
                                     se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2]) > 0), alpha=0.3,
                             facecolor=colors_lab[j])
    # if title=='Diffusive flux':
    # ax2.axvline(x=diameters_smps.diam_mean[2], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
    # ax2.axvline(x=diameters_smps.diam_mean[13], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)

    for s, ax in enumerate(all_axes):
        ax.axvline(x=diameters.diam_mean[4], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        ax.axvline(x=diameters.diam_mean[14], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        ax.set_xscale('log')
        ax.set_yscale('log')
        if s < 2:
            ax.set_ylim(ymin_top, ymax_top)
            ax.set_title(titles_subplots[s], fontsize=25)
            ax.set_ylabel(lab_var_top, fontsize=25)
        else:
            ax.set_ylim(ymin_bottom, ymax_bottom)
            ax.set_ylabel(lab_var_bottom, fontsize=25)

        ax.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=25)
        ax.set_xlim(0.18, 43)  # (0.01,43)
        plt.rc('ytick', labelsize=21)
        plt.rc('xtick', labelsize=21)
        ax.grid(b=True, which='major', color='k', linestyle='-')
        ax.grid(b=True, which='minor', color='grey', linestyle='--')
        # ax1.title.set_text(titles_subplots[i])
        # ax1.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=22)

    handles, labels = ax2.get_legend_handles_labels()
    labs_int = []
    for s, ind in enumerate(labels_u_star_intervals):
        labs_int.append('u$_{*}$(ms⁻¹)∈' + labels_u_star_intervals[s])
    labs_int_reg = labels[0:3] + labs_int
    l1 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='black', lw=5)
    l2 = Line2D([0, 1], [0.5, 0.5], linestyle="dashed", color='lime', lw=4)
    l2.set_dashes([2, 1])
    leg = ax1.legend(
        [(l1, l2), handles[1], handles[2], handles[3], handles[4]], labs_int_reg, loc='lower center', bbox_to_anchor=(1, -0.33), ncol=6, fontsize=12,
        columnspacing=3, handlelength=2, frameon=False)
    leg_lines = leg.get_lines()
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)
    fig.text(0.03, 0.9, '(a)', fontsize=26)
    fig.text(0.472, 0.9, '(b)', fontsize=26)
    fig.text(0.03, 0.46, '(c)', fontsize=26)
    fig.text(0.472, 0.46, '(d)', fontsize=26)
    fig.tight_layout()
    fig.set_size_inches(14, 13)
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=200)

###plot comparison morocco and iceland
def plot_comparison_morocco_iceland_BFTwithlogfit(title, lab_var_top, lab_var_bottom,
                                         y_fit_nb_wet_one_dlnd_renorm,y_fit_wet_one_dlnd_renorm,y_fit_nb_dry_one_dlnd_renorm,y_fit_dry_one_dlnd_renorm,
                                         dN_dlnD_renorm_morocco, dN_dlnD_renorm_iceland,dN_dlnD_renorm_iceland_fit,
                                         paved_sed_wet_renorm_mean_dlnd_nb, paved_sed_dry_renorm_mean_dlnd_nb,
                                         surf_wet_renorm_mean_dlnd_nb, surf_dry_renorm_mean_dlnd_nb,
                                         dV_dlnD_renorm_morocco, dV_dlnD_renorm_iceland,dV_dlnD_renorm_iceland_fit, paved_sed_wet_renorm_mean_dlnd,
                                         paved_sed_dry_renorm_mean_dlnd,
                                         surf_wet_renorm_mean_dlnd, surf_dry_renorm_mean_dlnd,
                                         psd_dataframe_lower_wd_u_star_avg_dlogd,
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd,
                                         psd_data_smps_wd_u_star_avg_dlogd,
                                         se_psd_data_smps_wd_u_star_avg_dlogd,
                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim,
                                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim,
                                         se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim,
                                         diameters, diameters_smps, diameterss, u_star_law,
                                         path_folder, name):
    # title can be 'Upper fidas', 'Lower fidas' or 'Diffusive flux'
    # mean_log_diam = (diameters.diam_max - diameters.diam_min) / (
    #            np.log(diameters.diam_max) - np.log(diameters.diam_min))
    # lab='dN/dlogd (# m⁻³)' or 'Norm. dN/dlogd' or 'dM/dlogd (μgm⁻³)' or 'Norm. dM/dlogd'
    # type_events can be 'haboobs' or 'regular' or 'all'
    plt.rc('ytick', labelsize=21)
    plt.rc('xtick', labelsize=21)

    #labels_u_star_intervals = np.sort(u_star_law.intervals.unique())
    #labels_u_star_intervals = labels_u_star_intervals[0:-1]
    labels_u_star_intervals = ['(0.25-0.3]','(0.6-0.7]']
    colors_lab = ['indigo', 'blue', 'cyan', 'lightseagreen', 'gold', 'darkorange', 'red', 'brown', 'darkslategrey',
                  'black']

    if lab_var_top == 'Norm. d$\mathregular{F_n}$/dln$\mathregular{D_i}$' and title == 'Diffusive flux':
        ymin_top = 1 * 10 ** (-4)
        ymax_top = 1.1
        y_top0_2 = 0.453 + 0.428
        # y_bottom0 = 0.30
        y_bottom0_2 = 0.322 + 0.428
        x_left0_2 = 0.329
        x_right0_2 = 0.461
        x_left1_2 = 0.767
        x_right1_2 = 0.899
    if lab_var_bottom == 'Norm. d$\mathregular{F_m}$/dln$\mathregular{D_i}$' and title == 'Diffusive flux':
        ymin_bottom = 1 * 10 ** (-4)
        ymax_bottom = 1.7
        y_top0 = 0.44
        y_bottom0 = 0.24
        x_left0 = 0.18
        x_right0 = 0.340
        x_left1 = 0.619
        x_right1 = 0.769

    # titles_subplots = ['Wind Dir.: (≥330º - ≤360º) & (≥0º - <150º)','Wind Dir.: (≥150º - <330º) ',]
    titles_subplots = ['Morocco', 'Iceland']

    gs_top = plt.GridSpec(3, 2, hspace=0.06, wspace=0.3, height_ratios=[1.3, 0.3, 1.3])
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

    gs_extra1_u = plt.GridSpec(1, 1, top=y_top0_2, bottom=y_bottom0_2, left=x_left0_2, right=x_right0_2)
    gs_extra2_u = plt.GridSpec(1, 1, top=y_top0_2, bottom=y_bottom0_2, left=x_left1_2, right=x_right1_2)
    extra_axes_u = []
    extra1_u = fig.add_subplot(gs_extra1_u[0, 0])
    extra2_u = fig.add_subplot(gs_extra2_u[0, 0])

    extra_axes_u = [extra1_u, extra2_u]

    extra_axes = []
    extra1 = fig.add_subplot(gs_extra1[0, 0])
    extra2 = fig.add_subplot(gs_extra2[0, 0])

    extra_axes = [extra1, extra2]

    # Top subplots
    ax1 = all_axes[0]  # left panel Morocco
    ax1.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_morocco, '-', color='black', lw=4)
    ax1.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_morocco, '--', color='lime', lw=4)
    ax1.plot(diameterss.diam_mean[26:59], paved_sed_wet_renorm_mean_dlnd_nb[26:59], linestyle='dotted',
             color='black', lw=3)
    ax1.plot(diameterss.diam_mean[26:59], paved_sed_dry_renorm_mean_dlnd_nb[26:59],
             color='black', lw=3)
    for j in [2,6]:
        ax1.plot(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                 markersize=17, color=colors_lab[j])
        ax1.fill_between(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:] +
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:], alpha=0.3,
                         facecolor=colors_lab[j])
        ax1.fill_between(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:] -
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                         where=((psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:]) > 0), alpha=0.3,
                         facecolor=colors_lab[j])
    # if title=='Diffusive flux':
    # ax1.axvline(x=diameters.diam_mean[2], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)

    ax2 = all_axes[1]  # right panel Iceland
    i = 1  # This is to only plot the wind sector from western
    ax2.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_iceland, '-', color='black', lw=4)
    ax2.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_iceland, '--', color='lime', lw=4, label='BFT λ=12')
    ax2.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_iceland_fit, '-', color='black', lw=4)
    ax2.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_iceland_fit, '--', color='yellow', lw=4, label='BFT fitted wet λ=12')
    ax2.plot(diameterss.diam_mean[30:62], surf_wet_renorm_mean_dlnd_nb[30:62], linestyle='dotted',
             color='black', lw=3, label='FDPSD')
    ax2.plot(diameterss.diam_mean[30:62], surf_dry_renorm_mean_dlnd_nb[30:62],
             color='black', lw=3, label='MDPSD')
    ax2.plot(diameterss.diam_mean[30:62], y_fit_nb_wet_one_dlnd_renorm[30:62], color='magenta', linestyle='dotted', lw=3,
             label='FDPSD Log-fit 1 mode')
    ax2.plot(diameterss.diam_mean[30:62], y_fit_nb_dry_one_dlnd_renorm[30:62], color='magenta',lw=3,
             label='MDPSD Log-fit 1 mode')
    for j in [2,6]:
        ax2.plot(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                 markersize=17, color=colors_lab[j], label='data')
        ax2.fill_between(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2] +
                         se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2], alpha=0.3,
                         facecolor=colors_lab[j])
        ax2.fill_between(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2] -
                         se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                         where=((psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2] -
                                 se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2]) > 0), alpha=0.3,
                         facecolor=colors_lab[j])
    # if title=='Diffusive flux':
    # ax2.axvline(x=diameters_smps.diam_mean[2], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
    # ax2.axvline(x=diameters_smps.diam_mean[13], color='darkblue', linestyle='dashed', linewidth=4, zorder=0)
    handles, labels = ax2.get_legend_handles_labels()
    labs_int = []
    for s, ind in enumerate(labels_u_star_intervals):
        labs_int.append('u$_{*}$(ms⁻¹)∈' + labels_u_star_intervals[s])
    labs_int_reg = labels[0:6] + labs_int
    l1 = Line2D([0, 1], [0.5, 0.5], linestyle="solid", color='black', lw=5)
    l2 = Line2D([0, 1], [0.5, 0.5], linestyle="dashed", color='lime', lw=4)
    l3 = Line2D([0, 1], [0.5, 0.5], linestyle="dashed", color='black', lw=3)
    l4 = Line2D([0, 1], [0.5, 0.5], linestyle="dashed", color='yellow', lw=4)
    l2.set_dashes([2, 1])
    l4.set_dashes([2, 1])
    l3.set_dashes([2.5, 0.7])
    leg = ax1.legend(
        [(l1, l2),(l1, l4), handles[2], handles[3], handles[4], handles[5], handles[6], handles[7]], labs_int_reg, loc='lower left', bbox_to_anchor=(0.2, -0.33), ncol=4, fontsize=12,
        columnspacing=0.4, handlelength=2, frameon=False)
    leg_lines = leg.get_lines()
    # change the line width for the legend
    for line in leg.get_lines():
        line.set_linewidth(4.0)

    # Extra subplots top plots
    ax7 = extra_axes_u[0]
    ax7.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_morocco, '-', color='black', lw=4)
    ax7.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_morocco, '--', color='lime', lw=4)
    ax7.plot(diameterss.diam_mean[26:59], paved_sed_wet_renorm_mean_dlnd_nb[26:59], linestyle='dotted',
             color='black', lw=3)
    ax7.plot(diameterss.diam_mean[26:59], paved_sed_dry_renorm_mean_dlnd_nb[26:59],
             color='black', lw=3)
    for j in [2,6]:
        ax7.plot(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                 markersize=17, color=colors_lab[j], label='data')
        ax7.fill_between(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:] +
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:], alpha=0.3,
                         facecolor=colors_lab[j])
        ax7.fill_between(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:] -
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:],
                         where=((psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:] -
                                 se_psd_dataframe_lower_wd_u_star_avg_dlogd.iloc[j, 2:]) > 0), alpha=0.3,
                         facecolor=colors_lab[j])

    ax8 = extra_axes_u[1]  # Right panel Iceland
    ax8.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_iceland, '-', color='black', lw=4)
    ax8.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_iceland, '--', color='lime', lw=4, label='BFT λ=12')
    ax8.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_iceland_fit, '-', color='black', lw=4)
    ax8.plot(diameterss.diam_mean[30:58], dN_dlnD_renorm_iceland_fit, '--', color='yellow', lw=4,
             label='BFT fitted wet λ=12')
    ax8.plot(diameterss.diam_mean[30:62], surf_wet_renorm_mean_dlnd_nb[30:62], linestyle='dotted',
             color='black', lw=3, label='FDPSD')
    ax8.plot(diameterss.diam_mean[30:62], y_fit_nb_wet_one_dlnd_renorm[30:62], color='magenta', linestyle='dotted',
             lw=3,
             label='FDPSD Log-fit 1 mode')

    ax8.plot(diameterss.diam_mean[30:62], surf_dry_renorm_mean_dlnd_nb[30:62],
             color='black', lw=3, label='MDPSD')
    ax8.plot(diameterss.diam_mean[30:62], y_fit_nb_dry_one_dlnd_renorm[30:62], color='magenta', lw=3,
             label='MDPSD Log-fit 1 mode')
    for j in [2,6]:
        ax8.plot(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                 markersize=17, color=colors_lab[j], label='data')
        ax8.fill_between(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2] +
                         se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2], alpha=0.3,
                         facecolor=colors_lab[j])
        ax8.fill_between(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2] -
                         se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2],
                         where=((psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2] -
                                 se_psd_data_smps_wd_u_star_avg_dlogd[i].iloc[j, 1:-2]) > 0), alpha=0.3,
                         facecolor=colors_lab[j])
    for s, ax11 in enumerate(extra_axes_u):
        ax11.set_ylim(ymin_top, ymax_top)
        ax11.set_xlim(0.18, 43)  # (0.01,43)
        plt.rc('ytick', labelsize=21)
        plt.rc('xtick', labelsize=21)
        ax11.set_xscale('log')
        ax11.set_yscale('log')
        y_minor = mticker.LogLocator(base=10.0, subs=np.arange(1.0, 10.0) * 0.1, numticks=10)
        ax11.yaxis.set_minor_locator(y_minor)
        ax11.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax11.xaxis.set_minor_locator(y_minor)
        ax11.xaxis.set_minor_formatter(mticker.NullFormatter())
        log_locator_major = mticker.LogLocator(base=10.0, numticks=2)
        ax11.yaxis.set_major_locator(log_locator_major)
        # Set major locator for x-axis with base 10
        ax11.xaxis.set_major_locator(mticker.LogLocator(base=10.0))
        ax11.grid(b=True, which='major', color='k', linestyle='-')
        ax11.grid(b=True, which='minor', color='grey', linestyle='--')
        ax11.axvline(x=diameters_smps.diam_mean[1], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        ax11.axvline(x=diameters_smps.diam_mean[11], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        # ax1.title.set_text(titles_subplots[i])
    # Bottom subplots
    ax3 = all_axes[2]  # left panel Morocco
    ax3.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_morocco, '-', color='black', lw=4)
    ax3.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_morocco, '--', color='lime', lw=4)
    ax3.plot(diameterss.diam_mean[26:59], paved_sed_wet_renorm_mean_dlnd[26:59], linestyle='dotted',
             color='black', lw=3)
    ax3.plot(diameterss.diam_mean[26:59], paved_sed_dry_renorm_mean_dlnd[26:59],
             color='black', lw=3)
    for j in [2,6]:
        ax3.plot(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:],
                 markersize=17, color=colors_lab[j])
        ax3.fill_between(diameters.diam_mean.iloc[2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:] +
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:], alpha=0.3,
                         facecolor=colors_lab[j])
        ax3.fill_between(diameters.diam_mean.iloc[2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:] -
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:], where=((
                                                                                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[
                                                                                                         j,
                                                                                                         2:] -
                                                                                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[
                                                                                                         j,
                                                                                                         2:]) > 0),
                         alpha=0.3, facecolor=colors_lab[j])
    if title == 'Diffusive flux':
        ax3.axvline(x=diameters.diam_mean[4], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        ax3.axvline(x=diameters.diam_mean[14], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
    i = 1
    ax4 = all_axes[3]  # Right panel Iceland
    ax4.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_iceland, '-', color='black', lw=4)
    ax4.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_iceland, '--', color='lime', lw=4)
    ax4.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_iceland_fit, '-', color='black', lw=4)
    ax4.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_iceland_fit, '--', color='yellow', lw=4)

    ax4.plot(diameterss.diam_mean[30:62], surf_wet_renorm_mean_dlnd[30:62], linestyle='dotted',
             color='black', lw=3, label='FDPSD')
    ax4.plot(diameterss.diam_mean[30:62], y_fit_wet_one_dlnd_renorm[30:62], color='magenta', linestyle='dotted',
             lw=3,
             label='FDPSD Log-fit 1 mode')

    ax4.plot(diameterss.diam_mean[30:62], surf_dry_renorm_mean_dlnd[30:62],
             color='black', lw=3, label='MDPSD')
    ax4.plot(diameterss.diam_mean[30:62], y_fit_dry_one_dlnd_renorm[30:62], color='magenta', lw=3,
             label='MDPSD Log-fit 1 mode')
    for j in [2,6]:
        ax4.plot(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2],
                 markersize=14, color=colors_lab[j])
        ax4.fill_between(diameters_smps.diam_mean.iloc[1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2] +
                         se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2], alpha=0.3,
                         facecolor=colors_lab[j])
        ax4.fill_between(diameters_smps.diam_mean.iloc[1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2] -
                         se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2], where=((
                                                                                                        psd_data_smps_wd_u_star_avg_dlogd_norm_lim[
                                                                                                            i].iloc[
                                                                                                        j, 1:-2] -
                                                                                                        se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[
                                                                                                            i].iloc[
                                                                                                        j, 1:-2]) > 0),
                         alpha=0.3, facecolor=colors_lab[j])
    for s, ax in enumerate(all_axes):
        if s < 2:
            ax.set_ylim(ymin_top, ymax_top)
            ax.set_title(titles_subplots[s], fontsize=25)
            ax.set_ylabel(lab_var_top, fontsize=25)
            ax.set_xscale('log')
        else:
            ax.set_ylim(ymin_bottom, ymax_bottom)
            ax.set_ylabel(lab_var_bottom, fontsize=25)
            ax.set_xscale('log')
            ax.yaxis.set_minor_locator(AutoMinorLocator())
        ax.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=25)
        ax.set_xlim(0.18, 43)  # (0.01,43)
        plt.rc('ytick', labelsize=21)
        plt.rc('xtick', labelsize=21)
        ax.grid(b=True, which='major', color='k', linestyle='-')
        ax.grid(b=True, which='minor', color='grey', linestyle='--')
        # ax1.title.set_text(titles_subplots[i])
        # ax1.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=22)
    if title == 'Diffusive flux':
        ax4.axvline(x=diameters_smps.diam_mean[1], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        ax4.axvline(x=diameters_smps.diam_mean[11], color='darkred', linestyle='dashed', linewidth=4, zorder=0)

    # Extra subplots
    ax5 = extra_axes[0]
    ax5.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_morocco, '-', color='black', lw=4)
    ax5.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_morocco, '--', color='lime', lw=4)
    ax5.plot(diameterss.diam_mean[26:59], paved_sed_wet_renorm_mean_dlnd[26:59], linestyle='dotted',
             color='black', lw=3)
    ax5.plot(diameterss.diam_mean[26:59], paved_sed_dry_renorm_mean_dlnd[26:59],
             color='black', lw=3)
    for j in [2,6]:
        ax5.plot(diameters.diam_mean.iloc[2:], psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:],
                 markersize=17, color=colors_lab[j])
        ax5.fill_between(diameters.diam_mean.iloc[2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:] +
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:], alpha=0.3,
                         facecolor=colors_lab[j])
        ax5.fill_between(diameters.diam_mean.iloc[2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:],
                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:] -
                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[j, 2:], where=((
                                                                                                         psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[
                                                                                                         j,
                                                                                                         2:] -
                                                                                                         se_psd_dataframe_lower_wd_u_star_avg_dlogd_norm_lim.iloc[
                                                                                                         j,
                                                                                                         2:]) > 0),
                         alpha=0.3, facecolor=colors_lab[j])

    ax6 = extra_axes[1]  # Right panel Iceland
    ax6.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_iceland, '-', color='black', lw=4)
    ax6.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_iceland, '--', color='lime', lw=4)
    ax6.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_iceland_fit, '-', color='black', lw=4)
    ax6.plot(diameterss.diam_mean[30:58], dV_dlnD_renorm_iceland_fit, '--', color='yellow', lw=4)

    ax6.plot(diameterss.diam_mean[30:62], surf_wet_renorm_mean_dlnd[30:62], linestyle='dotted',
             color='black', lw=3, label='FDPSD')
    ax6.plot(diameterss.diam_mean[30:62], y_fit_wet_one_dlnd_renorm[30:62], color='magenta', linestyle='dotted',
             lw=3,
             label='FDPSD Log-fit 1 mode')

    ax6.plot(diameterss.diam_mean[30:62], surf_dry_renorm_mean_dlnd[30:62],
             color='black', lw=3, label='MDPSD')
    ax6.plot(diameterss.diam_mean[30:62], y_fit_dry_one_dlnd_renorm[30:62], color='magenta', lw=3,
             label='MDPSD Log-fit 1 mode')
    for j in [2,6]:
        ax6.plot(diameters_smps.diam_mean.iloc[1:-2], psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2],
                 markersize=17, color=colors_lab[j])
        ax6.fill_between(diameters_smps.diam_mean.iloc[1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2] +
                         se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2], alpha=0.3,
                         facecolor=colors_lab[j])
        ax6.fill_between(diameters_smps.diam_mean.iloc[1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2],
                         psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2] -
                         se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[i].iloc[j, 1:-2], where=((
                                                                                                        psd_data_smps_wd_u_star_avg_dlogd_norm_lim[
                                                                                                            i].iloc[
                                                                                                        j, 1:-2] -
                                                                                                        se_psd_data_smps_wd_u_star_avg_dlogd_norm_lim[
                                                                                                            i].iloc[
                                                                                                        j, 1:-2]) > 0),
                         alpha=0.3, facecolor=colors_lab[j])
        ax6.grid(b=True, which='major', color='k', linestyle='-')
    for s, ax10 in enumerate(extra_axes):
        ax10.set_ylim(ymin_bottom, ymax_bottom)
        ax10.set_xlim(0.18, 43)  # (0.01,43)
        plt.rc('ytick', labelsize=21)
        plt.rc('xtick', labelsize=21)
        ax10.set_xscale('log')
        ax10.set_yscale('log')
        y_minor = mticker.LogLocator(base=10.0, subs=np.arange(1.0, 10.0) * 0.1, numticks=10)
        ax10.yaxis.set_minor_locator(y_minor)
        ax10.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax10.xaxis.set_minor_locator(y_minor)
        ax10.xaxis.set_minor_formatter(mticker.NullFormatter())
        log_locator_major = mticker.LogLocator(base=10.0, numticks=2)
        ax10.yaxis.set_major_locator(log_locator_major)
        # Set major locator for x-axis with base 10
        ax10.xaxis.set_major_locator(mticker.LogLocator(base=10.0))
        ax10.grid(b=True, which='major', color='k', linestyle='-')
        ax10.grid(b=True, which='minor', color='grey', linestyle='--')
        ax10.axvline(x=diameters_smps.diam_mean[1], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        ax10.axvline(x=diameters_smps.diam_mean[11], color='darkred', linestyle='dashed', linewidth=4, zorder=0)
        # ax1.title.set_text(titles_subplots[i])

    fig.text(0.074, 0.89, '(a)', fontsize=26)
    fig.text(0.515, 0.89, '(b)', fontsize=26)
    fig.text(0.074, 0.427, '(c)', fontsize=26)
    fig.text(0.515, 0.427, '(d)', fontsize=26)
    fig.tight_layout()
    fig.set_size_inches(14, 13)
    fig.savefig(path_folder + name, bbox_inches='tight', dpi=200)

