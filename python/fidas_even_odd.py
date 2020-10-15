

#We split between even and odd minutes
is_even = fidas1_up.index.minute.astype(int) % 2 == 0  #Par
even = fidas1_up[is_even]
even.index= even.index.round('2min')
#We want to identify the repeated values to remove them
ids = even.index
even[ids.isin(ids[ids.duplicated()])] #With this I identified repeated values happened on 25/09/2019 at 10:14:00
ids.get_loc('2019-09-25 10:14:00') #to identify the position of the index
even = even.reset_index()
even = even.drop(2946)  # Remove repeated timesteps
even.set_index('Date', inplace=True)  # set column 'date' to index

even2 = even.reindex(pd.date_range(start=even.index[0], end=even.index[-1], freq='2min'))  # Filling the gaps with NaN
rep=even2[even2.isnull()]
idx = even2[even2.isnull().all(1)]
idx = even2.index[even2.isnull().all(1)]
idx.day
nans = even2[idx]

rep[rep.index.day.duplicated(keep=False)]
even2[even2.isnull()]
set(even2[even2.isnull()].index.day)

even2[even2.isnull()].index.day
df.engineID.duplicated(keep=False)
odd = fidas1_up[~is_even]


DATETIM = pd.date_range('2019-09-03 10:50', '2019-10-01 08:40', freq='2min')