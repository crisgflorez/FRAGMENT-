from read_hdf5_fidas import read_hdf5_fidas, read_hdf5_promo
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.ticker import AutoMinorLocator
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr
import pandas as pd
import math
import datetime
from datetime import datetime
from datetime import timedelta
from Open_netcdf_files import open_psd_level2_netcdf
from plots_PSD import plot_total_nb_15min1h2h, plot_PSD_together_upper_lower
from calculations_PSD import PSD_in_mass, PSD_mean
import copy
import statsmodels.api as sm

def lamda_and_random_dev_calc(local,limit_lambda,aggreg_int):
    #If limit_lamda==True we limit lambda to the maximum value obtained for the bins with R^2>0.95
    if local==True:
        common_path = '/home/cgonzal6/Documents'
    else:
        common_path = '/esarchive/scratch/cgonzal6'

    ##Fidas1 15min calibration day
    path = common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/fidas1_upper/psd_fidas1_15avg_20191001_101500_filtered.nc'
    psd_fidas1_avg15, diameters = open_psd_level2_netcdf(path)
    psd_fidas1_avg15 = psd_fidas1_avg15.replace(-9999, np.nan)  # This is to replace all the -9999 by nans

    ##Fidas2 15min avg calibration day
    path = common_path+'/FRAGMENT_MOROCCO/data_organized/lev2/fidas2_lower/psd_fidas2_15avg_20191001_101500_filtered.nc'
    psd_fidas2_avg15, diameters = open_psd_level2_netcdf(path)
    psd_fidas2_avg15 = psd_fidas2_avg15.replace(-9999, np.nan)  # This is to replace all the -9999 by nans


    #We eliminate bins below 0.20 because all values are zero and above 19.109 micras
    psd_fidas1_avg15 = psd_fidas1_avg15.iloc[:, 10:73]
    psd_fidas1_avg15= psd_fidas1_avg15.T.reset_index(drop=True).T
    psd_fidas2_avg15 = psd_fidas2_avg15.iloc[:, 10:73]
    psd_fidas2_avg15 = psd_fidas2_avg15.T.reset_index(drop=True).T
    diameters = diameters[10:73].reset_index(drop=True)

    #We transform psd from number to mass in micrograms/m³
    psd_fidas1_avg15['Cn'] = psd_fidas1_avg15.iloc[:, 0:(psd_fidas1_avg15.shape[1])].sum(axis=1,min_count=1)
    psd_fidas1_avg15_mass = PSD_in_mass(psd_fidas1_avg15, diameters,'log_mean')
    psd_fidas1_avg15=psd_fidas1_avg15*pow(10, 6)#we transform Particles/cm³ to Particles/m³

    psd_fidas2_avg15['Cn'] = psd_fidas2_avg15.iloc[:, 0:(psd_fidas2_avg15.shape[1])].sum(axis=1,min_count=1)
    psd_fidas2_avg15_mass = PSD_in_mass(psd_fidas2_avg15, diameters,'log_mean')
    psd_fidas2_avg15=psd_fidas2_avg15*pow(10, 6)#we transform Particles/cm³ to Particles/m³


    ###We aggregate by two or three the intervals once the PSD has been transformed to mass
    def aggregation_intervals(psd_fidas1_avg15, psd_fidas2_avg15,
                              diameters, nb_group_int, last_col):
        psd_fidas1_avg15_aggregate = pd.DataFrame()
        psd_fidas2_avg15_aggregate = pd.DataFrame()
        diameters_aggregate_min = []
        diameters_aggregate_max = []
        if last_col == True:
            psd_fidas1_avg15 = psd_fidas1_avg15.iloc[:, :-1]  # To not use last column that contains Cn
            psd_fidas2_avg15 = psd_fidas2_avg15.iloc[:, :-1]
        for idx, i in enumerate(range(0, psd_fidas1_avg15.shape[1], nb_group_int)):
            psd_fidas1_avg15_aggregate[idx] = (psd_fidas1_avg15.iloc[:, i:i + nb_group_int]).sum(axis=1, min_count=1)
            psd_fidas2_avg15_aggregate[idx] = (psd_fidas2_avg15.iloc[:, i:i + nb_group_int]).sum(axis=1, min_count=1)

            diameters_aggregate_min.append(diameters.diam_min[i])
            if nb_group_int == 4 and i == 60:
                diameters_aggregate_max.append(diameters.diam_max[i + nb_group_int - 2])
            else:
                diameters_aggregate_max.append(diameters.diam_max[i + nb_group_int - 1])

        diameters = pd.DataFrame({'diam_min': diameters_aggregate_min, 'diam_max': diameters_aggregate_max})
        # We calculate mean_diameter for each interval
        # diameters['diam_mean'] = diameters.diam_min + ((diameters.diam_max - diameters.diam_min) / 2)
        diameters['diam_mean'] = np.sqrt(diameters.diam_min * diameters.diam_max)
        return psd_fidas1_avg15_aggregate, psd_fidas2_avg15_aggregate, diameters

    if aggreg_int==True:
        psd_fidas1_avg15, psd_fidas2_avg15, diameters_int=aggregation_intervals(psd_fidas1_avg15, psd_fidas2_avg15,
                                  diameters, nb_group_int=4, last_col=True)

        psd_fidas1_avg15_mass, psd_fidas2_avg15_mass, diameters_int=aggregation_intervals(psd_fidas1_avg15_mass, psd_fidas2_avg15_mass,
                                  diameters, nb_group_int=4, last_col=True)
        # We calculate Cn and Cn_mass
        psd_fidas1_avg15['Cn'] = psd_fidas1_avg15.iloc[:, 0:(psd_fidas1_avg15.shape[1])].sum(axis=1, min_count=1)
        psd_fidas1_avg15_mass['Cn_mass'] = psd_fidas1_avg15_mass.iloc[:, 0:(psd_fidas1_avg15_mass.shape[1])].sum(axis=1,
                                                                                                                 min_count=1)

        psd_fidas2_avg15['Cn'] = psd_fidas2_avg15.iloc[:, 0:(psd_fidas2_avg15.shape[1])].sum(axis=1, min_count=1)
        psd_fidas2_avg15_mass['Cn_mass'] = psd_fidas2_avg15_mass.iloc[:, 0:(psd_fidas2_avg15_mass.shape[1])].sum(axis=1,
                                                                                                                 min_count=1)
    else:
        diameters_int=diameters


    #Alternative option. We transform to mass once we have the integrated size distr. in number
    #psd_fidas1_avg15_mass2 = PSD_in_mass(psd_fidas1_avg15/pow(10, 6), diameters_int,'log_mean')
    #psd_fidas2_avg15_mass2 = PSD_in_mass(psd_fidas2_avg15/pow(10, 6), diameters_int, 'log_mean')


    def lambda_corr_calc(psd_fidas1_avg15,psd_fidas2_avg15,diameters,plots):
        #if plots==True we display the plots
        correlations = []
        lambdas = []  # lambda=Concentration_fidas2/Concentration_fidas1
        # we calculate lambda from a linear regression y=m*x+n where n=0
        # where y=Concentration_fidas2  x=Concentration_fidas1  n=0
        for i in range(0, len(diameters)):
            # We delete nan values because if not we can't apply linear regression
            model = LinearRegression(fit_intercept=False).fit(
                np.array(psd_fidas1_avg15.iloc[:, i].dropna()).reshape((-1, 1)),
                np.array(psd_fidas2_avg15.iloc[:, i].dropna()))  # fit_intercept=False sets the y-intercept to 0
            slope = (model.coef_).item()  # slope
            intercept = model.intercept_  # intercept
            lambdas.append(slope)

            corr, _ = pearsonr(psd_fidas2_avg15.iloc[:, i].dropna(), psd_fidas1_avg15.iloc[:, i].dropna())
            correlations.append(corr)
            # Predicted y using the model
            y_pred = model.predict(np.array(psd_fidas1_avg15.iloc[:, i].dropna()).reshape(-1, 1))
            mean_squared_error(np.array(psd_fidas2_avg15.iloc[:, i].dropna()), y_pred)
            # plot regression line
            if plots==True:
                plt.figure()
                plt.scatter(psd_fidas1_avg15.iloc[:, i], psd_fidas2_avg15.iloc[:, i], label=diameters.diam_mean[i])
                plt.scatter(np.array(psd_fidas1_avg15.iloc[:,i].dropna()),np.array(psd_fidas2_avg15.iloc[:,i].dropna()))
                plt.plot(np.array(psd_fidas1_avg15.iloc[:,i].dropna()), slope * np.array(psd_fidas1_avg15.iloc[:,i].dropna()) + intercept, color='black', linewidth=2)
                plt.text(np.array(psd_fidas1_avg15.iloc[:,i].min()),np.array(psd_fidas1_avg15.iloc[:,i].max()), 'y={:.2f}*x+{:.2f}  R={:.2f}'.format(slope, intercept, corr), color='brown', fontweight='bold',
                         size=20)
                plt.gca().yaxis.set_minor_locator(AutoMinorLocator())
                plt.gca().xaxis.set_minor_locator(AutoMinorLocator())
                plt.rc('ytick', labelsize=20)
                plt.rc('xtick', labelsize=20)
                plt.grid(b=True, which='major', color='k', linestyle='-')
                plt.grid(b=True, which='minor', color='grey', linestyle='--')
                plt.ylabel('Cn_fidas2', fontsize=25)
                plt.xlabel('Cn_fidas1', fontsize=25)
                plt.legend(framealpha=0.4,fontsize=20, title='Mean_diam (μm)')
                #plt.loglog()
                plt.tight_layout()
                plt.xlim(0)
                plt.ylim(0)

        lambdas_new = [np.nan if x == 0 else x for x in lambdas]  # we change 0 by nans
        correlations_new = [np.nan if x == 0 else x for x in correlations]  # we change 0 by nans

        return lambdas_new, correlations_new

    lambdas_new_nb, correlations_nb=lambda_corr_calc(psd_fidas1_avg15,psd_fidas2_avg15,diameters_int,plots=False)
    lambdas_new_mass, correlations_mass=lambda_corr_calc(psd_fidas1_avg15_mass,psd_fidas2_avg15_mass,diameters_int,plots=False)

    #lambdas in mass calculated directly from the integrated size distr. in number
    #lambdas_new_mass2, correlations_new2=lambda_corr_calc(psd_fidas1_avg15_mass2,psd_fidas2_avg15_mass2,diameters_int,plots=False)

    #plt.figure()
    #plt.xticks(fontsize=22)
    #plt.yticks(fontsize=22)
    # plt.plot(diameters_int.diam_mean, lambdas_new_mass,
    #          label='lambda=F2_lower_mass/F1_upper_mass. Transf. orig. size dist. to mass and then integrat.',color='red',linewidth=2)
    # plt.plot(diameters_int.diam_mean, lambdas_new_mass2,
    #          label='lambda=F2_lower_mass/F1_upper_mass. Transf. integ. nb size dist. directly to mass',color='cyan',linewidth=2)
    # plt.plot(diameters_int.diam_mean, lambdas_new_nb, label='lambda=F2_lower_nb/F1_upper_nb',color='darkgreen',linewidth=2)
    # plt.legend(fontsize=22)
    # plt.grid()
    # plt.ylabel('Lambda',fontsize=24)
    # plt.xlabel('Mean diameter',fontsize=24)

    #fig, (ax2, ax1) = plt.subplots(1, 2)
    #ax1.plot(diameters_int.diam_mean[1:], correlations_nb[1:], '.-', color='green',label='Nb.')
    #ax1.plot(diameters_int.diam_mean[1:], correlations_mass[1:], '.-', color='black', label='Mass')
    #ax1.grid()
    #ax1.tick_params(axis='both', labelsize=16)
    #ax1.legend()
    #ax1.set_ylabel('Pearson coefficient (r)', fontsize=18)
    #ax1.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=18)

    #ax2.plot(diameters_int.diam_mean[1:], lambdas_new_nb[1:], '.-', color='green', label='Nb.')
    #ax2.plot(diameters_int.diam_mean[1:], lambdas_new_mass[1:], '.-', color='black', label='Mass ')
    #ax2.legend()
    #ax2.tick_params(axis='both', labelsize=16)
    #ax2.grid()
    #ax2.set_ylabel('λ', fontsize=18)
    #ax2.set_xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=18)
    #fig.text(0.05, 0.89, '(a)', fontsize=18)
    #fig.text(0.50, 0.89, '(b)', fontsize=18)

    #colors_n = ['#00008B', '#104E8B', '#436EEE', '#63B8FF', '#76EEC6', '#EEC900', '#CD8162', '#8B5A00', '#8B2323',
    #            'grey', 'black', 'yellow', 'olive', 'magenta', 'darkgreen', 'pink']
    #plt.figure()
    #plt.xticks(fontsize=15)
    #plt.yticks(fontsize=15)
    #plt.grid(zorder=1)
    #for i in range(len(diameters_int)):
    #    if i==0:
    #        continue
    #    print(diameters_int)
    #    plt.scatter(psd_fidas1_avg15.iloc[:, i], psd_fidas2_avg15.iloc[:, i],
    #                label='Mean diam.=' + "{:.2f}".format(diameters_int.diam_mean[i])+'µm', color=colors_n[i], zorder=10)
    #plt.plot(np.linspace(psd_fidas1_avg15.iloc[:, :-1].min().min(), psd_fidas1_avg15.iloc[:, :-1].max().max(), 1000),np.linspace(psd_fidas1_avg15.iloc[:, :-1].min().min(), psd_fidas1_avg15.iloc[:, :-1].max().max(), 1000),label='x=y')
    #plt.xlabel('FidasU (# m⁻³)', fontsize=18)
    #plt.ylabel('FidasL (# m⁻³)', fontsize=18)
    #plt.xscale('log')
    #plt.yscale('log')
    #plt.legend()

    #plt.figure()
    #plt.xticks(fontsize=18)
    #plt.yticks(fontsize=18)
    #plt.grid(zorder=1)
    #for i in range(len(diameters_int)):
    #    if i == 0:
    #        continue
    #    print(diameters_int)
    #    plt.scatter((psd_fidas1_avg15.iloc[:, :-1] * lambdas_new_nb).iloc[:, i], psd_fidas2_avg15.iloc[:, i],
    #                label='Mean diam.=' + "{:.2f}".format(diameters_int.diam_mean[i]) + 'µm', color=colors_n[i],
    #                zorder=10)
    #plt.plot(np.linspace((psd_fidas1_avg15.iloc[:, :-1] * lambdas_new_nb).min().min(),
    #                     (psd_fidas1_avg15.iloc[:, :-1] * lambdas_new_nb).max().max(), 1000),
    #         np.linspace((psd_fidas1_avg15.iloc[:, :-1] * lambdas_new_nb).min().min(),
    #                     (psd_fidas1_avg15.iloc[:, :-1] * lambdas_new_nb).max().max(), 1000))

    #plt.xlabel('FidasU corrected (# m⁻³)', fontsize=15)
    #plt.ylabel('FidasL (# m⁻³)', fontsize=15)
    #plt.xscale('log')
    #plt.yscale('log')
    #plt.legend()


    ###Step 2
    #We correct upper fidas data during the intercomparison period using lamda=F2_lower/F1_upper.
    #We have two options now:
    #1) limiting lambda to the maximum value obtained for the bins with R^2>0.95
    #2) not limiting

    def std_random_dev(psd_fidas1_avg15,lambdas_ne,diameters,limit_lambda,nb_or_mass):
        # nb_or_mass='nb' #lambda refers to number
        # nb_or_mass='mass' #lambda refers to mass
        lambdas_new=copy.deepcopy(lambdas_ne)
        if limit_lambda==True:
            #Only the last two bins show R²<0.95
            #Excluding the last two bins the highest value of abs(lambda-1)=0.07094051
            #therefore if we want to limit lambda to the maximum value obtained for the bins with R^2>0.95
            #We will consider a lambda of 1.07094051 for last two bins in terms of number
            # We will consider a lambda of 1.06704363 for last two bins in terms of mass
            if nb_or_mass=='nb':
                lambdas_new[-2]=1.07094051
                lambdas_new[-1] =1.07094051
            else:
                lambdas_new[-2]=1.06704363
                lambdas_new[-1] =1.06704363

        #plt.figure()
        #plt.xticks(fontsize=26)
        #plt.yticks(fontsize=26)
        #plt.plot(diameters.diam_mean, lambdas_new, '.-',
        #         label='lamda=Fidas2/Fidas1 15min avg 1/10/2019 10UTC- 2/10/2019 8UTC')
        # plt.plot(diameters.diam_mean,lambdas,'.-',label='lamda=Fidas1/Fidas2 15min avg 1/10/2019 10UTC- 2/10/2019 8UTC')
        #plt.legend()
        #plt.ylabel('Lamda',fontsize=26)
        #plt.xlabel('Mean_diameter',fontsize=26)
        #plt.grid()

        #plt.figure()
        #plt.xticks(fontsize=18)
        #plt.yticks(fontsize=18)
        #plt.plot(diameters.diam_mean[3:], lambdas_new[3:], '.-', color='black', )
        #plt.grid()
        #plt.ylabel('λ', fontsize=18)
        #plt.xlabel('Mean diameter, $\mathregular{D_i}$ (µm)', fontsize=18)


        psd_fidas1_avg15_corrected=psd_fidas1_avg15.iloc[:,:-1]*lambdas_new
        #psd_fidas1_avg15_mass_corrected=psd_fidas1_avg15_mass.iloc[:,:-1]*lambdas_new

        lambda_recalculated_timestep=pd.DataFrame()
        for i in range(psd_fidas1_avg15_corrected.shape[1]):
            lambda_recalculated_timestep[i]=np.array(psd_fidas2_avg15.iloc[:,i])/np.array(psd_fidas1_avg15_corrected.iloc[:,i])

        #lambda_recalculated_timestep_minus1=lambda_recalculated_timestep-1
        #lambda_recalculated_std=lambda_recalculated_timestep_minus1.std(axis=0)

        lambda_recalculated_timestep.replace(np.inf,np.nan,inplace=True)
        lambda_recalculated_std=lambda_recalculated_timestep.std(axis=0)


        #plt.figure()
        #plt.xticks(fontsize=24)
        #plt.yticks(fontsize=24)
        #plt.plot(diameters.diam_mean, lambda_recalculated_std, '.-',
        #         label='Std random dev for each bin')
        # plt.plot(diameters.diam_mean,lambdas,'.-',label='lamda=Fidas1/Fidas2 15min avg 1/10/2019 10UTC- 2/10/2019 8UTC')
        #plt.legend()
        #plt.ylabel('Std random dev for each bin',fontsize=24)
        #plt.xlabel('Mean_diameter',fontsize=24)
        #plt.grid()
        return lambda_recalculated_std,lambdas_new

    lambda_recalculated_std,lambdas_new_nb=std_random_dev(psd_fidas1_avg15, lambdas_new_nb, diameters_int, limit_lambda,nb_or_mass='nb')
    lambda_recalculated_std_mass,lambdas_new_mass=std_random_dev(psd_fidas1_avg15, lambdas_new_mass, diameters_int, limit_lambda,nb_or_mass='mass')


    def std_random_dev_by_mass_(psd_fidas1_avg1,psd_fidas2_avg1,lambdas_ne,aggreg_int,nb_or_mass):
        # nb_or_mass='nb' #lambda refers to number
        # nb_or_mass='mass' #lambda refers to mass
        lambdas_new=copy.deepcopy(lambdas_ne)
        psd_fidas1_avg15=copy.deepcopy(psd_fidas1_avg1)
        psd_fidas2_avg15 = copy.deepcopy(psd_fidas2_avg1)

        psd_fidas1_avg15_corrected=psd_fidas1_avg15.iloc[:,:-1]*lambdas_new
        #psd_fidas1_avg15_mass_corrected=psd_fidas1_avg15_mass.iloc[:,:-1]*lambdas_new

        lambda_recalculated_timestep=pd.DataFrame()
        for i in range(psd_fidas1_avg15_corrected.shape[1]):
            lambda_recalculated_timestep[i]=np.array(psd_fidas2_avg15.iloc[:,i])/np.array(psd_fidas1_avg15_corrected.iloc[:,i])
        lambda_recalculated_timestep.index=psd_fidas1_avg15_corrected.index
        lambda_recalculated_timestep.replace(np.inf, np.nan, inplace=True)

        if nb_or_mass=='nb' and aggreg_int==True:
            intervals_mass=[10**3,10**4,10**5,10**6,10**7]
        elif nb_or_mass=='nb' and aggreg_int==False:
            intervals_mass=[10**2,10**3,10**4,10**5,10**6,10**7]
        elif (nb_or_mass=='mass' and aggreg_int==True):
            intervals_mass = [10 ** (-1), 10 ** 0, 10 ** 1, 10 ** 2, 10 ** 3]
        else:
            intervals_mass = [10**(-2),10 ** (-1), 10 ** 0, 10 ** 1, 10 ** 2]

        lambda_recalculated_per_mass = list(range(len(intervals_mass)-1))
        lambda_recalculated_std_per_mass= list(range(len(intervals_mass)-1))
        for s in range(len(lambda_recalculated_per_mass)):
            lambda_recalculated_per_mass[s] = pd.DataFrame(
                np.zeros([len(psd_fidas1_avg15_corrected), len(psd_fidas1_avg15_corrected.columns)]) * np.nan)
            lambda_recalculated_per_mass[s].index = psd_fidas1_avg15_corrected.index
            for i in range(psd_fidas1_avg15_corrected.shape[1]):
                lambda_recalculated_per_mass[s][i]=lambda_recalculated_timestep[i][(psd_fidas1_avg15_corrected[i] > intervals_mass[s]) & (psd_fidas1_avg15_corrected[i] < intervals_mass[s+1])]
            #plt.figure()
            #plt.plot(lambda_recalculated_per_mass[s],label=s)
            #plt.legend()
            #print(lambda_recalculated_per_mass[s].max().max())
            #lambda_recalculated_per_mass_minus1=(lambda_recalculated_per_mass[s]) #(lambda_recalculated_per_mass[s]-1)
            #lambda_recalculated_std_per_mass[s]=np.nanstd((lambda_recalculated_per_mass[s]).to_numpy(),ddof=1)

            lambda_recalculated_per_mass_minus1=(lambda_recalculated_per_mass[s]-1)**2 #(lambda_recalculated_per_mass[s]-1)
            lambda_recalculated_std_per_mass[s] = np.sqrt((np.nansum(lambda_recalculated_per_mass_minus1))/(lambda_recalculated_per_mass_minus1.count().sum()-1))

            lambda_recalculated_std_per_mass = [x for x in lambda_recalculated_std_per_mass]

        intervals_mass_geom_mean = []
        for i in range(len(intervals_mass)):
            if i==(len(intervals_mass)-1):
                break
            intervals_mass_geom_mean.append(np.sqrt(intervals_mass[i]*intervals_mass[i+1]))

        #Now we make a linear regression in order to create a function of sigma and Cn
        x_1 = sm.add_constant(np.log(intervals_mass_geom_mean))
        res1 = sm.OLS(endog=np.log(lambda_recalculated_std_per_mass), exog=x_1).fit()
        print(res1.summary())
        slope = res1.params[1]
        intercept = res1.params[0]
        a=np.exp(intercept)
        b=slope
        if aggreg_int==True:
            fig, (ax1, ax2) = plt.subplots(1, 2)
            ax2.scatter(intervals_mass_geom_mean,lambda_recalculated_std_per_mass,label='')
            ax2.set_ylabel('$\sigma_{r}$',fontsize=18)
            if nb_or_mass=='nb':
                x = np.linspace(0, 9.5*10**8, 10000000)
                ax2.set_xlabel('FidasU$_{corr.}$ (# m⁻³)', fontsize=18)
            else:
                x = np.linspace(0, 5200, 1000000)
                ax2.set_xlabel('FidasU$_{corr.}$ (μgm⁻³)', fontsize=18)

            ax2.scatter(x, x ** slope * np.exp(intercept), color='#EE9A00', s=0.6, alpha=0.6, zorder=0)
            if nb_or_mass=='nb':
                # regression equations
                ax2.text(10**4, 5*10**0,
                         '$\sigma_{r}$=(%.2e)c$_{u}$$^{%.2f}$, R$^2$=%.2f' % (np.exp(intercept), slope, res1.rsquared),
                         color='#EE9A00',
                         size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, -0.310
            else:
                ax2.text(10**1,10**(0) ,
                         '$\sigma_{r}$=(%.2e)FidasU$_{corr.}$$^{%.2f}$, R$^2$=%.2f' % (np.exp(intercept), slope, res1.rsquared),
                         color='#EE9A00',
                         size=12, bbox=dict(facecolor='white', edgecolor='none'), weight='bold')  # 1.211, -0.310

            ax2.set_xscale('log')
            ax2.set_yscale('log')
            ax2.tick_params(axis='both', labelsize=16)
            ax2.grid(zorder=1)
            #In reality we are interested in a and b
            # where sigma=a*Cn**b

            colors_n = ['#00008B', '#104E8B', '#436EEE', '#63B8FF', '#76EEC6', '#EEC900', '#CD8162', '#8B5A00', '#8B2323',
                        'grey', 'black', 'yellow', 'olive', 'magenta', 'darkgreen', 'pink']

            ax1.tick_params(axis='both', labelsize=16)
            ax1.grid(zorder=1)
            for i in range(len(diameters_int)):
                if i == 0:
                    continue
                print(diameters_int)
                ax1.scatter(psd_fidas1_avg15_corrected.iloc[:, i], psd_fidas2_avg15.iloc[:, i],
                            label='Mean diam.=' + "{:.2f}".format(diameters_int.diam_mean[i]) + 'µm', color=colors_n[i],
                            zorder=10)
            ax1.plot(np.linspace(psd_fidas1_avg15_corrected.iloc[:, :-1].min().min(),
                                 psd_fidas1_avg15_corrected.iloc[:, :-1].max().max(), 1000),
                     np.linspace(psd_fidas1_avg15_corrected.iloc[:, :-1].min().min(),
                                 psd_fidas1_avg15_corrected.iloc[:, :-1].max().max(), 1000), label='x=y')
            ax1.set_xlabel('FidasU$_{corr.}$ (# m⁻³)', fontsize=18)
            ax1.set_ylabel('FidasL (# m⁻³)', fontsize=18)
            ax1.set_xscale('log')
            ax1.set_yscale('log')
            ax1.legend()
            fig.text(0.03, 0.92, '(a)', fontsize=18)
            fig.text(0.53, 0.92, '(b)', fontsize=18)

        return a,b,psd_fidas1_avg15_corrected,lambda_recalculated_per_mass

    a_nb,b_nb,psd_fidas1_avg15_corrected,lambda_recalculated_per_nb=std_random_dev_by_mass_(psd_fidas1_avg15,psd_fidas2_avg15,lambdas_new_nb,aggreg_int,nb_or_mass='nb')
    a_mass, b_mass,psd_fidas1_avg15_mass_corrected,lambda_recalculated_per_mass = std_random_dev_by_mass_(psd_fidas1_avg15_mass,psd_fidas2_avg15_mass, lambdas_new_mass,aggreg_int,nb_or_mass='mass')

    if aggreg_int==True:
        colors_n = ['#00008B', '#104E8B', '#436EEE', '#63B8FF', '#76EEC6', '#EEC900', '#CD8162', '#8B5A00', '#8B2323',
                    'grey', 'black', 'yellow', 'olive', 'magenta', 'darkgreen', 'pink']
        fig, (ax1, ax2) = plt.subplots(1, 2)
        ax1.tick_params(axis='both', labelsize=16)
        ax1.grid(zorder=1)
        for i in range(len(diameters_int)):
            if i == 0:
                continue
            print(diameters_int)
            ax1.scatter(psd_fidas1_avg15_corrected.iloc[:, i], psd_fidas2_avg15.iloc[:, i],
                        label='Mean diam.=' + "{:.2f}".format(diameters_int.diam_mean[i]) + 'µm', color=colors_n[i],
                        zorder=10)
        ax1.plot(np.linspace(psd_fidas1_avg15_corrected.iloc[:, :-1].min().min(),
                             psd_fidas1_avg15_corrected.iloc[:, :-1].max().max(), 1000),
                 np.linspace(psd_fidas1_avg15_corrected.iloc[:, :-1].min().min(),
                             psd_fidas1_avg15_corrected.iloc[:, :-1].max().max(), 1000), label='x=y')
        ax1.set_xlabel('FidasU$_{corr.}$ (# m⁻³)', fontsize=18)
        ax1.set_ylabel('FidasL (# m⁻³)', fontsize=18)
        ax1.set_xscale('log')
        ax1.set_yscale('log')
        ax1.legend()

        ax2.tick_params(axis='both', labelsize=16)
        ax2.grid(zorder=1)
        for i in range(len(diameters_int)):
            if i == 0:
                continue
            print(diameters_int)
            ax2.scatter(psd_fidas1_avg15_mass_corrected.iloc[:, i], psd_fidas2_avg15_mass.iloc[:, i],
                        label='Mean diam.=' + "{:.2f}".format(diameters_int.diam_mean[i]) + 'µm', color=colors_n[i],
                        zorder=10)
        ax2.plot(np.linspace(psd_fidas1_avg15_mass_corrected.iloc[:, :-1].min().min(),
                             psd_fidas1_avg15_mass_corrected.iloc[:, :-1].max().max(), 1000),
                 np.linspace(psd_fidas1_avg15_mass_corrected.iloc[:, :-1].min().min(),
                             psd_fidas1_avg15_mass_corrected.iloc[:, :-1].max().max(), 1000), label='x=y')
        ax2.set_xlabel('FidasU$_{corr.}$ (μgm⁻³)', fontsize=18)
        ax2.set_ylabel('FidasL (μgm⁻³)', fontsize=18)
        ax2.set_xscale('log')
        ax2.set_yscale('log')
        ax2.legend()
        fig.text(0.03, 0.92, 'a)', fontsize=18)
        fig.text(0.53, 0.92, 'b)', fontsize=18)


    return lambdas_new_nb,lambdas_new_mass,lambda_recalculated_std,lambda_recalculated_std_mass,a_nb,b_nb,a_mass,b_mass

