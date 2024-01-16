#!/usr/bin/env python
#program updated on 7th sept 2022
import pandas as pd
import numpy as np
import datetime
from datetime import datetime
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import matplotlib.dates as md
import matplotlib.ticker as mticker
import matplotlib.dates as mdates


###15 min data Jebel Brahim
# set path and filename
pathdoc="/home/Earth/cgonzal6/Documents/Cristina/Campaigns/Morocco/JHB/"
namedoc="JHB_66_2001-2011"
data=pd.read_csv(pathdoc+namedoc+'.tsv',sep = "\t", header = 0)
data['datetime'] = pd.date_range('2002-01-01 00:15:00','2011-08-21 23:15:00',freq='15min')
data.index=data['datetime']
mean_monthly = data.groupby(data.index.month).mean()
months=[1,2,3,4,5,6,7,8,9,10,11,12]
months_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

wind = pd.DataFrame()
wind['wv_2']=data['wv_2']

precipitation = pd.DataFrame()
precipitation['p']=data['p']
amountmean_rain_JHB = precipitation.resample('M')['p'].sum()

temperature = pd.DataFrame()
temperature['at_2']=data['at_2']
temp_max_JHB = temperature.resample('D')['at_2'].max()
temp_min_JHB = temperature.resample('D')['at_2'].min()

data_per_month = []
# Iterate over each month and extract the wind data
for i, month in enumerate(months, 1):
    month_data = wind[wind.index.month == i]['wv_2']
    month_data = month_data.dropna()  # Remove NaN values
    data_per_month.append(month_data)

# Create a figure with one line and three columns
fig, axs = plt.subplots(nrows=1, ncols=3, figsize=(15, 5))
boxprops = dict(linestyle='-', linewidth=1, color='green')
# Boxplot for wind data (first column)
axs[0].boxplot(data_per_month,showmeans=True, showfliers=False,boxprops=boxprops, patch_artist=True,
                                                   medianprops={'linestyle': '-', 'linewidth': 2},
                                                   meanprops=dict(marker="o", markerfacecolor="darkgoldenrod",
                                                                  markeredgecolor="darkgoldenrod", markersize=4))
axs[0].set_xticklabels(months_names)
axs[0].set_xlabel('Month',fontsize=19)
axs[0].set_ylabel('Wind (ms⁻¹)',fontsize=19)
axs[0].yaxis.grid(which='minor', color='gray', linestyle='dashed')
axs[0].xaxis.grid(which='minor', color='gray', linestyle='dashed')
axs[0].yaxis.grid(which='major', color='black', linestyle='dashed')
axs[0].xaxis.grid(which='major', color='black', linestyle='dashed')
axs[0].tick_params(axis='y', labelsize=19)
axs[0].tick_params(axis='x', labelsize=14)

# Boxplot for wind data (first column)
axs[1].plot(range(1, 13), amountmean_rain_JHB.groupby(amountmean_rain_JHB.index.month).mean())
axs[1].set_xticklabels(months_names)
axs[1].set_xlabel('Month',fontsize=19)
axs[1].set_ylabel('Precipitation (mm)',fontsize=19)
axs[1].yaxis.grid(which='minor', color='gray', linestyle='dashed')
axs[1].xaxis.grid(which='minor', color='gray', linestyle='dashed')
axs[1].yaxis.grid(which='major', color='black', linestyle='dashed')
axs[1].xaxis.grid(which='major', color='black', linestyle='dashed')
axs[1].tick_params(axis='y', labelsize=19)
axs[1].tick_params(axis='x', labelsize=14)
axs[1].set_xticks(np.arange(min(months), max(months)+1, 1.0))
# Boxplot for wind data (first column)
axs[2].plot(range(1, 13), temp_max_JHB.groupby(temp_max_JHB.index.month).mean(),label='Max. Temp.', color='red')
axs[2].plot(range(1, 13), temp_min_JHB.groupby(temp_min_JHB.index.month).mean(),label='Min. Temp.', color='blue')

axs[2].set_xticklabels(months_names)
axs[2].set_xlabel('Month',fontsize=17)
axs[2].set_ylabel('Temperature (°C)',fontsize=19)
axs[2].yaxis.grid(which='minor', color='gray', linestyle='dashed')
axs[2].xaxis.grid(which='minor', color='gray', linestyle='dashed')
axs[2].yaxis.grid(which='major', color='black', linestyle='dashed')
axs[2].xaxis.grid(which='major', color='black', linestyle='dashed')
axs[2].legend(fontsize=15, markerscale=2, loc='best',framealpha=1)
axs[2].tick_params(axis='y', labelsize=19)
axs[2].tick_params(axis='x', labelsize=14)
axs[2].set_xticks(np.arange(min(months), max(months)+1, 1.0))
fig.text(0.08, 0.9, '(a)', fontsize=19)
fig.text(0.354, 0.9, '(b)', fontsize=19)
fig.text(0.626, 0.9, '(c)', fontsize=19)
fig.set_size_inches(19, 7)
fig.savefig('/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/Figures_paper1/final_figs_20221011/revised_figs/' + 'fig_plan_tesis1.png', bbox_inches='tight', dpi=200)


# Define the colors for each season
season_colors = {
    'Winter': ['darkblue', 'dodgerblue', 'blue', 'lightblue'],
    'Spring': ['darkgreen', 'limegreen', 'green', 'lime'],
    'Summer': ['darkorange', 'gold', 'orange', 'peachpuff'],
    'Autumn': ['darkred', 'indianred', 'red', 'lightcoral']
}

# Define the names of the months
months_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

# Group the data by month
grouped_data = wind.groupby(wind.index.month)

plt.figure(figsize=(10, 6))

for i, (month, data) in enumerate(grouped_data):
    season = None
    if month in [12, 1, 2]:  # Winter
        season = 'Winter'
    elif month in [3, 4, 5]:  # Spring
        season = 'Spring'
    elif month in [6, 7, 8]:  # Summer
        season = 'Summer'
    else:  # Autumn
        season = 'Autumn'

    mean_wind_per_hour = data.groupby(data.index.hour).mean()['wv_2']
    color_index = i % len(season_colors[season])  # Cycle through the available colors for the season
    color = season_colors[season][color_index]
    plt.plot(range(24), mean_wind_per_hour, label=months_names[month-1], color=color)
    plt.xticks(range(24))
    plt.grid(which='minor', color='gray', linestyle='dashed')
    plt.grid(which='major', color='black', linestyle='dashed')
    plt.tick_params(axis='both', labelsize=19)
plt.xlabel('Hour',fontsize=19)
plt.ylabel('Wind (ms⁻¹)',fontsize=19)

plt.legend(title='Month',framealpha=1)
fig.set_size_inches(19, 7)
plt.savefig('/home/Earth/cgonzal6/Documents/Cristina/M_HAMID/graphs/Figures_paper1/final_figs_20221011/revised_figs/' + 'fig_plan_tesis2.png', bbox_inches='tight', dpi=200)


