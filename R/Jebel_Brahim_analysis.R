rm(list=ls(all=TRUE)) 
library(zoo)
library(Hmisc)
library(openair)
library(lattice)
library(janitor)
library(xts)
library(timeSeries)
library(ggplot2)

###15 min data Jebel Brahim
# set path and filename
pathdoc <- "/home/Earth/cgonzal6/Documents/Cristina/Campaigns/Morocco/JHB/"
namedoc <- "JHB_66_2001-2011" 
archivo <- paste(pathdoc,namedoc,".tsv",sep="")
#Open .csv and replace all blank by NaN
mydata_JHB <-read.table(file = archivo, sep = "\t", header = TRUE)
mydata_JHB$date= as.Date(mydata_JHB$date, format="%d.%m.%Y")
mydata_JHB<-mydata_JHB[,-c(4)] 

##Annual wind cycle
monthly_mean_JHB_wind <-aggregate(mydata_JHB["wv_2"],format(mydata_JHB["date"],"%m"),mean, na.rm = TRUE)
monthly_mean_JHB_wind$date2 <- seq(from = as.Date("2003-01-01"), to = as.Date("2003-12-01"), by = "month")
ggplot()+geom_line(data=monthly_mean_JHB_wind, aes(date2,wv_2,colour="Mean wind velocity \n (3m above ground)"))+scale_y_continuous(sec.axis = sec_axis(~.*3600/1000,name="Wind(Km/h)"))+scale_x_date(date_breaks = "1 month",date_labels = "%b",expand=expand_scale(mult=c(0.012,0.012)))+theme(legend.text = element_text(size = 18),legend.position = c(0.75,0.92),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3))+ylab("Wind (m/s)")+geom_point(data=monthly_mean_JHB_wind, aes(date2,wv_2,colour="Mean wind velocity \n (3m above ground)"))+xlab("Month") + ylab("Wind (m/s)")+scale_colour_manual(name="",values = c("Mean wind velocity \n (3m above ground)"="darkgreen"))

##Annual precipitation cycle
amountmean_rain_JHB <-aggregate(mydata_JHB["p"],format(mydata_JHB["date"],"%Y-%m"),sum, na.rm = TRUE)
amountmean_rain_JHB$date2 <- seq(from = as.POSIXct("2002-01-01"), to = as.POSIXct("2011-08-01 "), by = "month")
amountmean_rain_JHB <-aggregate(amountmean_rain_JHB["p"],format(amountmean_rain_JHB["date2"],"%m"),mean, na.rm = TRUE)
amountmean_rain_JHB$date2 <- seq(from = as.Date("2003-01-01"), to = as.Date("2003-12-01"), by = "month")
ggplot()+geom_line(data=amountmean_rain_JHB, aes(date2,p,colour="Monthly precipitation (mm)"))+scale_x_date(date_breaks = "1 month",date_labels = "%b",expand=expand_scale(mult=c(0.012,0.012)))+theme(legend.text = element_text(size = 18),legend.position = c(0.45,0.94),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3))+ylab("Precipitation (mm)")+geom_point(data=amountmean_rain_JHB, aes(date2,p,colour="Monthly precipitation (mm)"))+xlab("Month")+scale_colour_manual(name="",values = c("Monthly precipitation (mm)"="darkblue"))

##Annual max temperature
mydata_JHB$date=as.Date(mydata_JHB$date)
monthly_mean_JHB_max_temp <-aggregate(mydata_JHB["at_2"],format(mydata_JHB["date"],"%Y-%m-%d"),max, na.rm = TRUE)
position_inf=which(monthly_mean_JHB_max_temp$at_2==-Inf)
monthly_mean_JHB_max_temp$at_2[position_inf]=NA
monthly_mean_JHB_max_temp$date2=seq(from = as.Date("2002-01-01"), to = as.Date("2011-08-21"), by = "day")
monthly_mean_JHB_max_temp <-aggregate(monthly_mean_JHB_max_temp["at_2"],format(monthly_mean_JHB_max_temp["date2"],"%m"),mean, na.rm = TRUE)
monthly_mean_JHB_max_temp$date2 <- seq(from = as.Date("2003-01-01"), to = as.Date("2003-12-01"), by = "month")

##Annual min temperature
monthly_mean_JHB_min_temp <-aggregate(mydata_JHB["at_2"],format(mydata_JHB["date"],"%Y-%m-%d"),min, na.rm = TRUE)
position_inf2=which(monthly_mean_JHB_min_temp$at_2==Inf)
monthly_mean_JHB_min_temp$at_2[position_inf2]=NA
monthly_mean_JHB_min_temp$date2=seq(from = as.Date("2002-01-01"), to = as.Date("2011-08-21"), by = "day")
monthly_mean_JHB_min_temp <-aggregate(monthly_mean_JHB_min_temp["at_2"],format(monthly_mean_JHB_min_temp["date2"],"%m"),mean, na.rm = TRUE)
monthly_mean_JHB_min_temp$date2 <- seq(from = as.Date("2003-01-01"), to = as.Date("2003-12-01"), by = "month")
ggplot()+scale_x_date(date_breaks = "1 month",date_labels = "%b",expand=expand_scale(mult=c(0.012,0.012)))+theme(legend.text = element_text(size = 18),legend.position = c(0.85,0.92),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3))+geom_line(data=monthly_mean_JHB_max_temp, aes(date2,at_2,colour="Max. Temp."))+geom_point(data=monthly_mean_JHB_max_temp, aes(date2,at_2,colour="Max. Temp."))+geom_line(data=monthly_mean_JHB_min_temp, aes(date2,at_2,colour="Min. Temp."))+geom_point(data=monthly_mean_JHB_min_temp, aes(date2,at_2,colour="Min. Temp."))+xlab("Month")+ylab("Temp. (ºC)")+scale_colour_manual(name="",values = c("Max. Temp."="red","Min. Temp."="blue"))

#Monthly wind speed depending on intensity
#Rosa de los vientos (Wind rose)
windRose(mydata_JHB,ws = "wv_2", wd = "wd",angle=15,type = "month",breaks = c(0,3,6,9,12,15,18),paddle = FALSE)

###Daily wind cycle
mydata_JHB$time=as.numeric(mydata_JHB$time)
mydata_JHB$time=sprintf("%04d",mydata_JHB$time)
mydata_JHB$date_final=as.POSIXct(paste(mydata_JHB$date, mydata_JHB$time), format="%Y-%m-%d %H%M")

for(i in 1:12){
  data_months <- selectByDate(mydata_JHB,month=i)
  hourly_mean_wind_month<-aggregate(data_months["wv_2"],format(data_months["date_final"],"%H"),mean, na.rm = TRUE)
  hourly_mean_wind_month$dat2= seq(from = as.POSIXct("2003-01-01 00:00:00", format="%Y-%m-%d %H:%M:%S"),
                                   to = as.POSIXct("2003-01-01 23:00:00", format="%Y-%m-%d %H:%M:%S"),
                                   by = "hour")
  nam <- paste("Mes", i, sep = "")
  M=assign(nam, hourly_mean_wind_month)}
ggplot()+theme(legend.text = element_text(size = 18),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3),panel.grid.minor = element_line(colour="grey", linetype="solid",size=0.2))+geom_line(data=Mes1, aes(dat2,wv_2,colour="Mean Wind (3 m) January"))+geom_line(data=Mes2, aes(dat2,wv_2,colour="Mean Wind (3 m) February"))+geom_line(data=Mes3, aes(dat2,wv_2,colour="Mean Wind (3 m) March"))+geom_line(data=Mes4, aes(dat2,wv_2,colour="Mean Wind (3 m) April"))+geom_line(data=Mes5, aes(dat2,wv_2,colour="Mean Wind (3 m) May"))+geom_line(data=Mes6, aes(dat2,wv_2,colour="Mean Wind (3 m) June"))+geom_line(data=Mes7, aes(dat2,wv_2,colour="Mean Wind (3 m) July"))+geom_line(data=Mes8, aes(dat2,wv_2,colour="Mean Wind (3 m) August"))+geom_line(data=Mes9, aes(dat2,wv_2,colour="Mean Wind (3 m) September"))+geom_line(data=Mes10, aes(dat2,wv_2,colour="Mean Wind (3 m) October"))+geom_line(data=Mes11, aes(dat2,wv_2,colour="Mean Wind (3 m) November"))+geom_line(data=Mes12, aes(dat2,wv_2,colour="Mean Wind (3 m) December"))+scale_x_datetime(date_breaks = "1 hour",date_labels = "%H",expand=expand_scale(mult=c(0.012,0.012)))+xlab("Hour")+ylab("Wind (m/s)")+scale_colour_manual(name="",values=c("Mean Wind (3 m) January"="black","Mean Wind (3 m) February"="grey","Mean Wind (3 m) March"="darkblue","Mean Wind (3 m) April"="blue","Mean Wind (3 m) May"="green","Mean Wind (3 m) June"="darkcyan","Mean Wind (3 m) July"="red","Mean Wind (3 m) August"="brown","Mean Wind (3 m) September"="yellow","Mean Wind (3 m) October"="pink","Mean Wind (3 m) October"="darkorange","Mean Wind (3 m) November"="orange","Mean Wind (3 m) December"="darkgreen"))+scale_y_continuous(sec.axis = sec_axis(~.*3600/1000,name="Wind(Km/h)"),minor_breaks = seq(0, 40, 1))


######Temperature
#Number of days with max temp 2m
daily_mean_JHB_max_temp <-aggregate(mydata_JHB["at_2"],format(mydata_JHB["date"],"%Y-%m-%d"),max, na.rm = TRUE)
position_inf=which(daily_mean_JHB_max_temp$at_2==-Inf)
daily_mean_JHB_max_temp$at_2[position_inf]=NA
daily_mean_JHB_max_temp$date=as.Date(as.character(daily_mean_JHB_max_temp$date),format="%Y-%m-%d")
Max.Temp=max(daily_mean_JHB_max_temp$at_2, na.rm = TRUE)
which(daily_mean_JHB_max_temp$at_2==Max.Temp)
daily_mean_JHB_max_temp$date[3127]

Q99=quantile(daily_mean_JHB_max_temp$at_2, c(.99),na.rm=TRUE)
points_above99=which(daily_mean_JHB_max_temp$at_2>Q99)
values_points99=daily_mean_JHB_max_temp$at_2[points_above99]
dates_points99=daily_mean_JHB_max_temp$date[points_above99]
Perc.99=data.frame("Values"=values_points99,"Dates"=dates_points99)
ggplot()+scale_x_date(date_breaks = "1 year",date_labels = "%b %Y",expand=expand_scale(mult=c(0.012,0.012)))+theme(legend.text = element_text(size = 18),legend.position = c(0.89,0.11),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3),panel.grid.minor = element_line(colour="grey", linetype="solid",size=0.2))+geom_line(data=daily_mean_JHB_max_temp, aes(date,at_2,colour="Max. Temp. (2 m)"))+geom_point(data=Perc.99, aes(Dates,Values,colour="Temp.>99th percentile"))+scale_colour_manual(name="",values = c("Max. Temp. (2 m)"="red","Temp.>99th percentile"="blue"))+ylab("Max. Temp. (ºC)")

mydata_JHB$time=as.numeric(mydata_JHB$time)
mydata_JHB$time=sprintf("%04d",mydata_JHB$time)
mydata_JHB$date_final=as.POSIXct(paste(mydata_JHB$date, mydata_JHB$time), format="%Y-%m-%d %H%M")
july_temp <- selectByDate(mydata_JHB,month=7)
hourly_mean_temp_july <-aggregate(july_temp["at_2"],format(july_temp["date_final"],"%H"),mean, na.rm = TRUE)
aug_temp <- selectByDate(mydata_JHB,month=8)
hourly_mean_temp_aug <-aggregate(aug_temp["at_2"],format(aug_temp["date_final"],"%H"),mean, na.rm = TRUE)

hourly_mean_temp <-aggregate(mydata_JHB["at_2"],format(mydata_JHB["date_final"],"%H"),mean, na.rm = TRUE)
hourly_mean_temp_july$dat2= seq(from = as.POSIXct("2003-01-01 00:00:00", format="%Y-%m-%d %H:%M:%S"),
                                to = as.POSIXct("2003-01-01 23:00:00", format="%Y-%m-%d %H:%M:%S"),
                                by = "hour")
hourly_mean_temp_aug$dat2= seq(from = as.POSIXct("2003-01-01 00:00:00", format="%Y-%m-%d %H:%M:%S"),
                               to = as.POSIXct("2003-01-01 23:00:00", format="%Y-%m-%d %H:%M:%S"),
                               by = "hour")
hourly_mean_temp$dat2= seq(from = as.POSIXct("2003-01-01 00:00:00", format="%Y-%m-%d %H:%M:%S"),
                           to = as.POSIXct("2003-01-01 23:00:00", format="%Y-%m-%d %H:%M:%S"),
                           by = "hour")

ggplot()+theme(legend.text = element_text(size = 18),legend.position = c(0.65,0.18),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3),panel.grid.minor = element_line(colour="grey", linetype="solid",size=0.2))+geom_line(data=hourly_mean_temp, aes(dat2,at_2,colour="Mean Temp. (2 m)"))+geom_line(data=hourly_mean_temp_july, aes(dat2,at_2,colour="Mean Temp. (2 m) in July"))+geom_line(data=hourly_mean_temp_aug, aes(dat2,at_2,colour="Mean Temp. (2 m) in August"))+scale_colour_manual(name="",values=c("Mean Temp. (2 m)"="red","Mean Temp. (2 m) in July"="darkred","Mean Temp. (2 m) in August"="darkorange"))+scale_x_datetime(date_breaks = "1 hour",date_labels = "%H",expand=expand_scale(mult=c(0.012,0.012)))+xlab("Hour")+ylab("Temp. (ºC)")


###Probability of precipitation
daily_mean_JHB_p <-aggregate(mydata_JHB["p"],format(mydata_JHB["date"],"%Y-%m-%d"),max, na.rm = TRUE)
position_inf=which(daily_mean_JHB_p$p==-Inf)
daily_mean_JHB_p$p[position_inf]=NA

numb_precip_days_c=vector()
prob=vector()
mean_daily_intensity=vector()
max_daily_intensity=vector()
date_max=vector()
daily_mean_JHB_p$date=as.Date(as.character(daily_mean_JHB_p$date),format="%Y-%m-%d")
for(i in 1:12){
  data_months <- selectByDate(daily_mean_JHB_p,month=i)
  noprecip_days=which(data_months$p==0)
  precip_days=which(data_months$p!=0)
  numb_precip_days=length(precip_days)
  numb_precip_days_c[i]=length(precip_days)
  numb_days=length(noprecip_days)+length(precip_days)
  prob[i]=(numb_precip_days/numb_days)*100
  mean_daily_intensity[i]=mean(data_months$p[precip_days])
  max_daily_intensity[i]=max(data_months$p[precip_days])
  date_max[i]= as.character(data_months$date[which(data_months$p==max(data_months$p[precip_days]))])
}
Results_precip=data.frame("Prob.precip"=prob,"Intens"=mean_daily_intensity,"Max.Daily"=max_daily_intensity,"dat.max"=date_max)



#Number of days with max temp 
Max.Temp=max(mydata_ASRIR_d$at_2_max, na.rm = TRUE)
which(mydata_ASRIR_d$at_2_max==Max.Temp)
mydata_ASRIR_d$date[654]
mydata_ASRIR_d$date[1387]
Percent99=quantile(mydata_ASRIR_d$at_2_max, c(.99),na.rm=TRUE) 
days_percent99=which(mydata_ASRIR_d$at_2_max>Percent99)
mydata_ASRIR_d$date[days_percent99]
Num.days99=length(mydata_ASRIR_d$date[days_percent99])
