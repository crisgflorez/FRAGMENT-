# prueba
# prueba 2

###This script reads data from the three meteorological stations in Mojave National Park (Balch, North Soda Lake and Crucero) 
### and plot annual and daily cycles and wind roses

rm(list=ls(all=TRUE)) 
library(zoo)
library(Hmisc)
library(openair)
library(lattice)
library(janitor)
library(xts)
library(timeSeries)
library(ggplot2)
library(dplyr)
library(lubridate)
library(chron)
library(RColorBrewer)
library(lattice)
library(ncdf)
library(CircStats)
library(ncdf4)
library(akima)


##HOURLY DATA https://gec.cr.usgs.gov/climmet/
# set path and filename
pathdoc <- "/home/Earth/cgonzal6/Documents/Cristina/MOJAVE/"
namedoc <- "SW06_hourly_ave" 
archivo <- paste(pathdoc,namedoc,".dat",sep="")
#Open Balch data
Balch=read.delim(file=archivo, header = TRUE, sep = "", dec = ".", skip=60)
date <- seq.POSIXt(as.POSIXct("1999-11-10 17:00",'%Y-%m-%d %H:%M'), as.POSIXct("2017-09-06 07:00",'%Y-%m-%d %H:%M'), by="1 hour")
Balch$date=date

#Open North Soda Lake 
namedoc2 <- "SW05_hourly_ave" 
archivo2 <- paste(pathdoc,namedoc2,".dat",sep="")
Soda=read.delim(file=archivo2, header = TRUE, sep = "", dec = ".", skip=60)
Soda=Soda[-c(147905:(dim(Soda)[1])),]
date <- seq.POSIXt(as.POSIXct("1999-11-10 11:00",'%Y-%m-%d %H:%M'), as.POSIXct("2016-09-24 02:00",'%Y-%m-%d %H:%M'), by="1 hour")
Soda$date=date

#Open Crucero
namedoc3 <- "SW07_hourly_ave" 
archivo3 <- paste(pathdoc,namedoc3,".dat",sep="")
Crucero=read.delim(file=archivo3, header = TRUE, sep = "", dec = ".", skip=60)
date <- seq.POSIXt(as.POSIXct("2000-03-01 17:00",'%Y-%m-%d %H:%M'), as.POSIXct("2017-09-06 06:00",'%Y-%m-%d %H:%M'), by="1 hour")
Crucero$date=date


##Annual wind cycle
monthly_mean_Balch_wind <-aggregate(Balch["Uspd"],format(Balch["date"],"%m"),mean, na.rm = TRUE)
monthly_mean_Balch_wind$date2 <- seq(from = as.Date("2003-01-01"), to = as.Date("2003-12-01"), by = "month")
monthly_mean_Soda_wind <-aggregate(Soda["Uspd"],format(Soda["date"],"%m"),mean, na.rm = TRUE)
monthly_mean_Soda_wind$date2 <- seq(from = as.Date("2003-01-01"), to = as.Date("2003-12-01"), by = "month")
monthly_mean_Crucero_wind <-aggregate(Crucero["Uspd"],format(Crucero["date"],"%m"),mean, na.rm = TRUE)
monthly_mean_Crucero_wind$date2 <- seq(from = as.Date("2003-01-01"), to = as.Date("2003-12-01"), by = "month")


##Annual temperature cycle
monthly_mean_Balch_temp <-aggregate(Balch["Tair"],format(Balch["date"],"%m"),mean, na.rm = TRUE)
monthly_mean_Balch_temp$date2 <- seq(from = as.Date("2003-01-01"), to = as.Date("2003-12-01"), by = "month")
monthly_mean_Soda_temp <-aggregate(Soda["Tair"],format(Soda["date"],"%m"),mean, na.rm = TRUE)
monthly_mean_Soda_temp$date2 <- seq(from = as.Date("2003-01-01"), to = as.Date("2003-12-01"), by = "month")
monthly_mean_Crucero_temp <-aggregate(Crucero["Tair"],format(Crucero["date"],"%m"),mean, na.rm = TRUE)
monthly_mean_Crucero_temp$date2 <- seq(from = as.Date("2003-01-01"), to = as.Date("2003-12-01"), by = "month")


##Annual precipitation cycle (mm/h)
monthly_mean_Balch_precip <-aggregate(Balch["Rain"],format(Balch["date"],"%m"),mean, na.rm = TRUE)
monthly_mean_Balch_precip$date2 <- seq(from = as.Date("2003-01-01"), to = as.Date("2003-12-01"), by = "month")
monthly_mean_Soda_precip <-aggregate(Soda["Rain"],format(Soda["date"],"%m"),mean, na.rm = TRUE)
monthly_mean_Soda_precip$date2 <- seq(from = as.Date("2003-01-01"), to = as.Date("2003-12-01"), by = "month")
monthly_mean_Crucero_precip <-aggregate(Crucero["Rain"],format(Crucero["date"],"%m"),mean, na.rm = TRUE)
monthly_mean_Crucero_precip$date2 <- seq(from = as.Date("2003-01-01"), to = as.Date("2003-12-01"), by = "month")


##Annual precipitation cycle (mm/month)
monthly_mean_Balch_precip_tot<-aggregate(Balch["Rain"],format(Balch["date"],"%Y%m"),sum, na.rm = TRUE)
monthly_mean_Balch_precip_tot$date2 <- seq(from = as.Date("1999-11-01"), to = as.Date("2017-09-01"), by = "month")
monthly_mean_Balch_precip_tot_m<-aggregate(monthly_mean_Balch_precip_tot["Rain"],format(monthly_mean_Balch_precip_tot["date2"],"%m"),mean, na.rm = TRUE)
monthly_mean_Balch_precip_tot_m$date2 <- seq(from = as.Date("2003-01-01"), to = as.Date("2003-12-01"), by = "month")

monthly_mean_Soda_precip_tot<-aggregate(Soda["Rain"],format(Soda["date"],"%Y%m"),sum, na.rm = TRUE)
monthly_mean_Soda_precip_tot$date2 <- seq(from = as.Date("1999-11-01"), to = as.Date("2016-09-01"), by = "month")
monthly_mean_Soda_precip_tot_m<-aggregate(monthly_mean_Soda_precip_tot["Rain"],format(monthly_mean_Soda_precip_tot["date2"],"%m"),mean, na.rm = TRUE)
monthly_mean_Soda_precip_tot_m$date2 <- seq(from = as.Date("2003-01-01"), to = as.Date("2003-12-01"), by = "month")

monthly_mean_Crucero_precip_tot<-aggregate(Crucero["Rain"],format(Crucero["date"],"%Y%m"),sum, na.rm = TRUE)
monthly_mean_Crucero_precip_tot$date2 <- seq(from = as.Date("2000-03-01"), to = as.Date("2017-09-01"), by = "month")
monthly_mean_Crucero_precip_tot_m<-aggregate(monthly_mean_Crucero_precip_tot["Rain"],format(monthly_mean_Crucero_precip_tot["date2"],"%m"),mean, na.rm = TRUE)
monthly_mean_Crucero_precip_tot_m$date2 <- seq(from = as.Date("2003-01-01"), to = as.Date("2003-12-01"), by = "month")


##Relative humidity cycle
monthly_mean_Balch_RH <-aggregate(Balch["Rh"],format(Balch["date"],"%m"),mean, na.rm = TRUE)
monthly_mean_Balch_RH$date2 <- seq(from = as.Date("2003-01-01"), to = as.Date("2003-12-01"), by = "month")
monthly_mean_Soda_RH <-aggregate(Soda["Rh"],format(Soda["date"],"%m"),mean, na.rm = TRUE)
monthly_mean_Soda_RH$date2 <- seq(from = as.Date("2003-01-01"), to = as.Date("2003-12-01"), by = "month")
monthly_mean_Crucero_RH <-aggregate(Crucero["Rh"],format(Crucero["date"],"%m"),mean, na.rm = TRUE)
monthly_mean_Crucero_RH$date2 <- seq(from = as.Date("2003-01-01"), to = as.Date("2003-12-01"), by = "month")

##Soil moisture cycle
monthly_mean_Balch_Smost <-aggregate(Balch["Smost"],format(Balch["date"],"%m"),mean, na.rm = TRUE)
monthly_mean_Balch_Smost$date2 <- seq(from = as.Date("2003-01-01"), to = as.Date("2003-12-01"), by = "month")
monthly_mean_Soda_Smost <-aggregate(Soda["Smost"],format(Soda["date"],"%m"),mean, na.rm = TRUE)
monthly_mean_Soda_Smost$date2 <- seq(from = as.Date("2003-01-01"), to = as.Date("2003-12-01"), by = "month")
monthly_mean_Crucero_Smost <-aggregate(Crucero["Smost"],format(Crucero["date"],"%m"),mean, na.rm = TRUE)
monthly_mean_Crucero_Smost$date2 <- seq(from = as.Date("2003-01-01"), to = as.Date("2003-12-01"), by = "month")

##Ground temp. 10cm below surface cycle
monthly_mean_Balch_Tg <-aggregate(Balch["Tg"],format(Balch["date"],"%m"),mean, na.rm = TRUE)
monthly_mean_Balch_Tg$date2 <- seq(from = as.Date("2003-01-01"), to = as.Date("2003-12-01"), by = "month")
monthly_mean_Soda_Tg <-aggregate(Soda["Tg"],format(Soda["date"],"%m"),mean, na.rm = TRUE)
monthly_mean_Soda_Tg$date2 <- seq(from = as.Date("2003-01-01"), to = as.Date("2003-12-01"), by = "month")
monthly_mean_Crucero_Tg <-aggregate(Crucero["Tg"],format(Crucero["date"],"%m"),mean, na.rm = TRUE)
monthly_mean_Crucero_Tg$date2 <- seq(from = as.Date("2003-01-01"), to = as.Date("2003-12-01"), by = "month")

##Total sensit particle count
monthly_mean_Balch_SenPC<-aggregate(Balch["SenPC"],format(Balch["date"],"%m"),mean, na.rm = TRUE)
monthly_mean_Balch_SenPC$date2 <- seq(from = as.Date("2003-01-01"), to = as.Date("2003-12-01"), by = "month")
monthly_mean_Soda_SenPC<-aggregate(Soda["SenPC"],format(Soda["date"],"%m"),mean, na.rm = TRUE)
monthly_mean_Soda_SenPC$date2 <- seq(from = as.Date("2003-01-01"), to = as.Date("2003-12-01"), by = "month")
monthly_mean_Crucero_SenPC <-aggregate(Crucero["SenPC"],format(Crucero["date"],"%m"),mean, na.rm = TRUE)
monthly_mean_Crucero_SenPC$date2 <- seq(from = as.Date("2003-01-01"), to = as.Date("2003-12-01"), by = "month")

##Total sensit particle count
monthly_mean_Balch_SenKE<-aggregate(Balch["SenKE"],format(Balch["date"],"%m"),mean, na.rm = TRUE)
monthly_mean_Balch_SenKE$date2 <- seq(from = as.Date("2003-01-01"), to = as.Date("2003-12-01"), by = "month")
monthly_mean_Soda_SenKE<-aggregate(Soda["SenKE"],format(Soda["date"],"%m"),mean, na.rm = TRUE)
monthly_mean_Soda_SenKE$date2 <- seq(from = as.Date("2003-01-01"), to = as.Date("2003-12-01"), by = "month")
monthly_mean_Crucero_SenKE <-aggregate(Crucero["SenKE"],format(Crucero["date"],"%m"),mean, na.rm = TRUE)
monthly_mean_Crucero_SenKE$date2 <- seq(from = as.Date("2003-01-01"), to = as.Date("2003-12-01"), by = "month")





##Annual wind cycle
ggplot()+geom_line(data=monthly_mean_Balch_wind, aes(date2,Uspd,colour="Balch (Mean 1999-2017)"),size=1.2)+geom_line(data=monthly_mean_Soda_wind, aes(date2,Uspd,colour="North Soda Lake (Mean 1999-2016)"),size=1.2)+geom_line(data=monthly_mean_Crucero_wind, aes(date2,Uspd,colour="Crucero (Mean 2000-2017)"),size=1.2)+scale_y_continuous(limits = c(1,4), sec.axis = sec_axis(~.*3600/1000,name="Wind(Km/h)"))+scale_x_date(date_breaks = "1 month",date_labels = "%b",expand=expand_scale(mult=c(0.012,0.012)))+theme(legend.text = element_text(size = 18),legend.position = c(0.35,0.25),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3),panel.grid.minor=element_line(colour="grey",linetype = "solid",size=0.3))+ylab("Wind (m/s)")+geom_point(data=monthly_mean_Balch_wind, aes(date2,Uspd,colour="Balch (Mean 1999-2017)"))+geom_point(data=monthly_mean_Soda_wind, aes(date2,Uspd,colour="North Soda Lake (Mean 1999-2016)"),size=1.2)+geom_point(data=monthly_mean_Crucero_wind, aes(date2,Uspd,colour="Crucero (Mean 2000-2017)"),size=1.2)+xlab("Month") + ylab("Wind (m/s)")+scale_colour_manual(name="",values = c("Balch (Mean 1999-2017)"="darkgreen", "North Soda Lake (Mean 1999-2016)"="orange","Crucero (Mean 2000-2017)"="grey"))

##Annual temperature cycle
ggplot()+geom_line(data=monthly_mean_Balch_temp, aes(date2,Tair,colour="Balch (Mean 1999-2017)"),size=1.2)+geom_line(data=monthly_mean_Soda_temp, aes(date2,Tair,colour="North Soda Lake (Mean 1999-2016)"),size=1.2)+geom_line(data=monthly_mean_Crucero_temp, aes(date2,Tair,colour="Crucero (Mean 2000-2017)"),size=1.2)+scale_x_date(date_breaks = "1 month",date_labels = "%b",expand=expand_scale(mult=c(0.012,0.012)))+theme(legend.text = element_text(size = 18),legend.position = c(0.45,0.15),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3),panel.grid.minor=element_line(colour="grey",linetype = "solid",size=0.3))+ylab("Wind (m/s)")+geom_point(data=monthly_mean_Balch_temp, aes(date2,Tair,colour="Balch (Mean 1999-2017)"))+geom_point(data=monthly_mean_Soda_temp, aes(date2,Tair,colour="North Soda Lake (Mean 1999-2016)"),size=1.2)+geom_point(data=monthly_mean_Crucero_temp, aes(date2,Tair,colour="Crucero (Mean 2000-2017)"),size=1.2)+xlab("Month") + ylab("Temp at 3m (ºC)")+scale_colour_manual(name="",values = c("Balch (Mean 1999-2017)"="darkgreen", "North Soda Lake (Mean 1999-2016)"="orange","Crucero (Mean 2000-2017)"="grey"))

##Annual precipitation cycle mm/day
ggplot()+geom_line(data=monthly_mean_Balch_precip, aes(date2,Rain,colour="Balch (Mean 1999-2017)"),size=1.2)+geom_line(data=monthly_mean_Soda_precip, aes(date2,Rain,colour="North Soda Lake (Mean 1999-2016)"),size=1.2)+geom_line(data=monthly_mean_Crucero_precip, aes(date2,Rain,colour="Crucero (Mean 2000-2017)"),size=1.2)+scale_x_date(date_breaks = "1 month",date_labels = "%b",expand=expand_scale(mult=c(0.012,0.012)))+theme(legend.text = element_text(size = 18),legend.position = c(0.55,0.90),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3),panel.grid.minor=element_line(colour="grey",linetype = "solid",size=0.3))+ylab("Wind (m/s)")+geom_point(data=monthly_mean_Balch_precip, aes(date2,Rain,colour="Balch (Mean 1999-2017)"))+geom_point(data=monthly_mean_Soda_precip, aes(date2,Rain,colour="North Soda Lake (Mean 1999-2016)"),size=1.2)+geom_point(data=monthly_mean_Crucero_precip, aes(date2,Rain,colour="Crucero (Mean 2000-2017)"),size=1.2)+xlab("Month") + ylab("Rain (mm/h)")+scale_colour_manual(name="",values = c("Balch (Mean 1999-2017)"="darkgreen", "North Soda Lake (Mean 1999-2016)"="orange","Crucero (Mean 2000-2017)"="grey"))


##Annual precipitation cycle mm/month
ggplot()+geom_line(data=monthly_mean_Balch_precip_tot_m, aes(date2,Rain,colour="Balch (Mean 1999-2017)"),size=1.2)+geom_line(data=monthly_mean_Soda_precip_tot_m, aes(date2,Rain,colour="North Soda Lake (Mean 1999-2016)"),size=1.2)+geom_line(data=monthly_mean_Crucero_precip_tot_m, aes(date2,Rain,colour="Crucero (Mean 2000-2017)"),size=1.2)+scale_x_date(date_breaks = "1 month",date_labels = "%b",expand=expand_scale(mult=c(0.012,0.012)))+theme(legend.text = element_text(size = 18),legend.position = c(0.55,0.90),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3),panel.grid.minor=element_line(colour="grey",linetype = "solid",size=0.3))+ylab("Wind (m/s)")+geom_point(data=monthly_mean_Balch_precip_tot_m, aes(date2,Rain,colour="Balch (Mean 1999-2017)"))+geom_point(data=monthly_mean_Soda_precip_tot_m, aes(date2,Rain,colour="North Soda Lake (Mean 1999-2016)"),size=1.2)+geom_point(data=monthly_mean_Crucero_precip_tot_m, aes(date2,Rain,colour="Crucero (Mean 2000-2017)"),size=1.2)+xlab("Month") + ylab("Rain (mm/month)")+scale_colour_manual(name="",values = c("Balch (Mean 1999-2017)"="darkgreen", "North Soda Lake (Mean 1999-2016)"="orange","Crucero (Mean 2000-2017)"="grey"))

##Annual RH cycle
ggplot()+geom_line(data=monthly_mean_Balch_RH, aes(date2,Rh,colour="Balch (Mean 1999-2017)"),size=1.2)+geom_line(data=monthly_mean_Soda_RH, aes(date2,Rh,colour="North Soda Lake (Mean 1999-2016)"),size=1.2)+geom_line(data=monthly_mean_Crucero_RH, aes(date2,Rh,colour="Crucero (Mean 2000-2017)"),size=1.2)+scale_x_date(date_breaks = "1 month",date_labels = "%b",expand=expand_scale(mult=c(0.012,0.012)))+theme(legend.text = element_text(size = 18),legend.position = c(0.55,0.85),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3),panel.grid.minor=element_line(colour="grey",linetype = "solid",size=0.3))+ylab("RH (%)")+geom_point(data=monthly_mean_Balch_RH, aes(date2,Rh,colour="Balch (Mean 1999-2017)"))+geom_point(data=monthly_mean_Soda_RH, aes(date2,Rh,colour="North Soda Lake (Mean 1999-2016)"),size=1.2)+geom_point(data=monthly_mean_Crucero_RH, aes(date2,Rh,colour="Crucero (Mean 2000-2017)"),size=1.2)+xlab("Month") + scale_colour_manual(name="",values = c("Balch (Mean 1999-2017)"="darkgreen", "North Soda Lake (Mean 1999-2016)"="orange","Crucero (Mean 2000-2017)"="grey"))

##Annual Soil moisture cycle
ggplot()+geom_line(data=monthly_mean_Balch_Smost, aes(date2,Smost,colour="Balch (Mean 1999-2017)"),size=1.2)+geom_line(data=monthly_mean_Soda_Smost, aes(date2,Smost,colour="North Soda Lake (Mean 1999-2016)"),size=1.2)+geom_line(data=monthly_mean_Crucero_Smost, aes(date2,Smost,colour="Crucero (Mean 2000-2017)"),size=1.2)+scale_x_date(date_breaks = "1 month",date_labels = "%b",expand=expand_scale(mult=c(0.012,0.012)))+theme(legend.text = element_text(size = 18),legend.position = c(0.55,0.92),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3),panel.grid.minor=element_line(colour="grey",linetype = "solid",size=0.3))+ylab("Soil Moisture (%)")+geom_point(data=monthly_mean_Balch_Smost, aes(date2,Smost,colour="Balch (Mean 1999-2017)"))+geom_point(data=monthly_mean_Soda_Smost, aes(date2,Smost,colour="North Soda Lake (Mean 1999-2016)"),size=1.2)+geom_point(data=monthly_mean_Crucero_Smost, aes(date2,Smost,colour="Crucero (Mean 2000-2017)"),size=1.2)+xlab("Month") + scale_colour_manual(name="",values = c("Balch (Mean 1999-2017)"="darkgreen", "North Soda Lake (Mean 1999-2016)"="orange","Crucero (Mean 2000-2017)"="grey"))

##Annual Ground temp. 10cm below surface cycle
ggplot()+geom_line(data=monthly_mean_Balch_Tg, aes(date2,Tg,colour="Balch (Mean 1999-2017)"),size=1.2)+geom_line(data=monthly_mean_Soda_Tg, aes(date2,Tg,colour="North Soda Lake (Mean 1999-2016)"),size=1.2)+geom_line(data=monthly_mean_Crucero_Tg, aes(date2,Tg,colour="Crucero (Mean 2000-2017)"),size=1.2)+scale_x_date(date_breaks = "1 month",date_labels = "%b",expand=expand_scale(mult=c(0.012,0.012)))+theme(legend.text = element_text(size = 18),legend.position = c(0.55,0.2),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3),panel.grid.minor=element_line(colour="grey",linetype = "solid",size=0.3))+ylab("Ground temp. (ºC)")+geom_point(data=monthly_mean_Balch_Tg, aes(date2,Tg,colour="Balch (Mean 1999-2017)"))+geom_point(data=monthly_mean_Soda_Tg, aes(date2,Tg,colour="North Soda Lake (Mean 1999-2016)"),size=1.2)+geom_point(data=monthly_mean_Crucero_Tg, aes(date2,Tg,colour="Crucero (Mean 2000-2017)"),size=1.2)+xlab("Month") + scale_colour_manual(name="",values = c("Balch (Mean 1999-2017)"="darkgreen", "North Soda Lake (Mean 1999-2016)"="orange","Crucero (Mean 2000-2017)"="grey"))

##Annual total sensit particle count cycle
ggplot()+geom_line(data=monthly_mean_Balch_SenPC, aes(date2,SenPC,colour="Balch (Mean 1999-2017)"),size=1.2)+geom_line(data=monthly_mean_Soda_SenPC, aes(date2,SenPC,colour="North Soda Lake (Mean 1999-2016)"),size=1.2)+geom_line(data=monthly_mean_Crucero_SenPC, aes(date2,SenPC,colour="Crucero (Mean 2000-2017)"),size=1.2)+scale_x_date(date_breaks = "1 month",date_labels = "%b",expand=expand_scale(mult=c(0.012,0.012)))+theme(legend.text = element_text(size = 18),legend.position = c(0.55,0.2),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3),panel.grid.minor=element_line(colour="grey",linetype = "solid",size=0.3))+ylab("Ground temp. (ºC)")+geom_point(data=monthly_mean_Balch_SenPC, aes(date2,SenPC,colour="Balch (Mean 1999-2017)"))+geom_point(data=monthly_mean_Soda_SenPC, aes(date2,SenPC,colour="North Soda Lake (Mean 1999-2016)"),size=1.2)+geom_point(data=monthly_mean_Crucero_SenPC, aes(date2,SenPC,colour="Crucero (Mean 2000-2017)"),size=1.2)+xlab("Month") + scale_colour_manual(name="",values = c("Balch (Mean 1999-2017)"="darkgreen", "North Soda Lake (Mean 1999-2016)"="orange","Crucero (Mean 2000-2017)"="grey"))

##Annual total sensit kinetic energy count cycle
ggplot()+geom_line(data=monthly_mean_Balch_SenKE, aes(date2,SenKE,colour="Balch (Mean 1999-2017)"),size=1.2)+geom_line(data=monthly_mean_Soda_SenKE, aes(date2,SenKE,colour="North Soda Lake (Mean 1999-2016)"),size=1.2)+geom_line(data=monthly_mean_Crucero_SenKE, aes(date2,SenKE,colour="Crucero (Mean 2000-2017)"),size=1.2)+scale_x_date(date_breaks = "1 month",date_labels = "%b",expand=expand_scale(mult=c(0.012,0.012)))+theme(legend.text = element_text(size = 18),legend.position = c(0.55,0.5),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3),panel.grid.minor=element_line(colour="grey",linetype = "solid",size=0.3))+ylab("Total kinetic energy")+geom_point(data=monthly_mean_Balch_SenKE, aes(date2,SenKE,colour="Balch (Mean 1999-2017)"))+geom_point(data=monthly_mean_Soda_SenKE, aes(date2,SenKE,colour="North Soda Lake (Mean 1999-2016)"),size=1.2)+geom_point(data=monthly_mean_Crucero_SenKE, aes(date2,SenKE,colour="Crucero (Mean 2000-2017)"),size=1.2)+xlab("Month") + scale_colour_manual(name="",values = c("Balch (Mean 1999-2017)"="darkgreen", "North Soda Lake (Mean 1999-2016)"="orange","Crucero (Mean 2000-2017)"="grey"))


#Rosa de los vientos (Wind rose)
windRose(Balch,ws = "Uspd", wd = "Udir",angle=15,type = "month",main="Balch",breaks = c(0,2,4,6,8,10,12,14,16),paddle = FALSE)
windRose(Crucero,ws = "Uspd", wd = "Udir",angle=15,type = "month",main="Crucero",breaks = c(0,2,4,6,8,10,12,14,16),paddle = FALSE)
windRose(Soda,ws = "Uspd", wd = "Udir",angle=15,type = "month",main="Soda",breaks = c(0,2,4,6,8,10,12,14,16),paddle = FALSE)


###Daily cycles Balch
for(i in 1:12){
  data_months <- selectByDate(Balch,month=i)
  hourly_mean_month<-aggregate(data_months["Tair"],format(data_months["date"],"%H"),mean, na.rm = TRUE)
  hourly_mean2_month<-aggregate(data_months["Tg"],format(data_months["date"],"%H"),mean, na.rm = TRUE)
  hourly_mean3_month<-aggregate(data_months["Uspd"],format(data_months["date"],"%H"),mean, na.rm = TRUE)
  hourly_mean4_month<-aggregate(data_months["Rh"],format(data_months["date"],"%H"),mean, na.rm = TRUE)
  hourly_mean5_month<-aggregate(data_months["Smost"],format(data_months["date"],"%H"),mean, na.rm = TRUE)
  hourly_mean6_month<-aggregate(data_months["SenPC"],format(data_months["date"],"%H"),mean, na.rm = TRUE)
  hourly_mean7_month<-aggregate(data_months["SenKE"],format(data_months["date"],"%H"),mean, na.rm = TRUE)
  hourly_mean_month$Tg<-hourly_mean2_month$Tg
  hourly_mean_month$Uspd<-hourly_mean3_month$Uspd
  hourly_mean_month$Rh<-hourly_mean4_month$Rh
  hourly_mean_month$Smost<-hourly_mean5_month$Smost
  hourly_mean_month$SenPC<-hourly_mean6_month$SenPC
  hourly_mean_month$SenKE<-hourly_mean7_month$SenKE
  hourly_mean_month$dat2= seq(from = as.POSIXct("2003-01-01 00:00:00", format="%Y-%m-%d %H:%M:%S"),
                              to = as.POSIXct("2003-01-01 23:00:00", format="%Y-%m-%d %H:%M:%S"),
                              by = "hour")
  nam <- paste("Mes", i,"_Balch", sep = "")
  M=assign(nam, hourly_mean_month)}

###Daily cycles Crucero
for(i in 1:12){
  data_months <- selectByDate(Crucero,month=i)
  hourly_mean_month<-aggregate(data_months["Tair"],format(data_months["date"],"%H"),mean, na.rm = TRUE)
  hourly_mean2_month<-aggregate(data_months["Tg"],format(data_months["date"],"%H"),mean, na.rm = TRUE)
  hourly_mean3_month<-aggregate(data_months["Uspd"],format(data_months["date"],"%H"),mean, na.rm = TRUE)
  hourly_mean4_month<-aggregate(data_months["Rh"],format(data_months["date"],"%H"),mean, na.rm = TRUE)
  hourly_mean5_month<-aggregate(data_months["Smost"],format(data_months["date"],"%H"),mean, na.rm = TRUE)
  hourly_mean6_month<-aggregate(data_months["SenPC"],format(data_months["date"],"%H"),mean, na.rm = TRUE)
  hourly_mean7_month<-aggregate(data_months["SenKE"],format(data_months["date"],"%H"),mean, na.rm = TRUE)
  hourly_mean_month$Tg<-hourly_mean2_month$Tg
  hourly_mean_month$Uspd<-hourly_mean3_month$Uspd
  hourly_mean_month$Rh<-hourly_mean4_month$Rh
  hourly_mean_month$Smost<-hourly_mean5_month$Smost
  hourly_mean_month$SenPC<-hourly_mean6_month$SenPC
  hourly_mean_month$SenKE<-hourly_mean7_month$SenKE
  hourly_mean_month$dat2= seq(from = as.POSIXct("2003-01-01 00:00:00", format="%Y-%m-%d %H:%M:%S"),
                              to = as.POSIXct("2003-01-01 23:00:00", format="%Y-%m-%d %H:%M:%S"),
                              by = "hour")
  nam <- paste("Mes", i,"_Crucero", sep = "")
  M=assign(nam, hourly_mean_month)}

###Daily cycles Soda
for(i in 1:12){
  data_months <- selectByDate(Soda,month=i)
  hourly_mean_month<-aggregate(data_months["Tair"],format(data_months["date"],"%H"),mean, na.rm = TRUE)
  hourly_mean2_month<-aggregate(data_months["Tg"],format(data_months["date"],"%H"),mean, na.rm = TRUE)
  hourly_mean3_month<-aggregate(data_months["Uspd"],format(data_months["date"],"%H"),mean, na.rm = TRUE)
  hourly_mean4_month<-aggregate(data_months["Rh"],format(data_months["date"],"%H"),mean, na.rm = TRUE)
  hourly_mean5_month<-aggregate(data_months["Smost"],format(data_months["date"],"%H"),mean, na.rm = TRUE)
  hourly_mean6_month<-aggregate(data_months["SenPC"],format(data_months["date"],"%H"),mean, na.rm = TRUE)
  hourly_mean7_month<-aggregate(data_months["SenKE"],format(data_months["date"],"%H"),mean, na.rm = TRUE)
  hourly_mean_month$Tg<-hourly_mean2_month$Tg
  hourly_mean_month$Uspd<-hourly_mean3_month$Uspd
  hourly_mean_month$Rh<-hourly_mean4_month$Rh
  hourly_mean_month$Smost<-hourly_mean5_month$Smost
  hourly_mean_month$SenPC<-hourly_mean6_month$SenPC
  hourly_mean_month$SenKE<-hourly_mean7_month$SenKE
  hourly_mean_month$dat2= seq(from = as.POSIXct("2003-01-01 00:00:00", format="%Y-%m-%d %H:%M:%S"),
                              to = as.POSIXct("2003-01-01 23:00:00", format="%Y-%m-%d %H:%M:%S"),
                              by = "hour")
  nam <- paste("Mes", i,"_Soda", sep = "")
  M=assign(nam, hourly_mean_month)}


###Daily wind cycle Balch for all the months
ggplot()+theme(legend.text = element_text(size = 16),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3),panel.grid.minor = element_line(colour="grey", linetype="solid",size=0.2))+geom_line(data=Mes1_Balch, aes(dat2,Uspd,colour="Mean Wind Jan"))+geom_line(data=Mes2_Balch, aes(dat2,Uspd,colour="Mean Wind Feb"))+geom_line(data=Mes3_Balch, aes(dat2,Uspd,colour="Mean Wind Mar"))+geom_line(data=Mes4_Balch, aes(dat2,Uspd,colour="Mean Wind Apr"))+geom_line(data=Mes5_Balch, aes(dat2,Uspd,colour="Mean Wind May"))+geom_line(data=Mes6_Balch, aes(dat2,Uspd,colour="Mean Wind Jun"))+geom_line(data=Mes7_Balch, aes(dat2,Uspd,colour="Mean Wind Jul"))+geom_line(data=Mes8_Balch, aes(dat2,Uspd,colour="Mean Wind Aug"))+geom_line(data=Mes9_Balch, aes(dat2,Uspd,colour="Mean Wind Sept"))+geom_line(data=Mes10_Balch, aes(dat2,Uspd,colour="Mean Wind Oct"))+geom_line(data=Mes11_Balch, aes(dat2,Uspd,colour="Mean Wind Nov"))+geom_line(data=Mes12_Balch, aes(dat2,Uspd,colour="Mean Wind Dec"))+scale_x_datetime(date_breaks = "1 hour",date_labels = "%H",expand=expand_scale(mult=c(0.012,0.012)))+xlab("Hour")+ylab("Wind (m/s)")+scale_colour_manual(name="BALCH",values=c("Mean Wind Jan"="black","Mean Wind Feb"="grey","Mean Wind Mar"="darkblue","Mean Wind Apr"="blue","Mean Wind May"="green","Mean Wind Jun"="darkcyan","Mean Wind Jul"="red","Mean Wind Aug"="brown","Mean Wind Sept"="yellow","Mean Wind Oct"="pink","Mean Wind Nov"="orange","Mean Wind Dec"="darkgreen"))+scale_y_continuous(sec.axis = sec_axis(~.*3600/1000,name="Wind(Km/h)"),minor_breaks = seq(0, 40, 1))

###Daily wind cycle Crucero for all the months
ggplot()+theme(legend.text = element_text(size = 16),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3),panel.grid.minor = element_line(colour="grey", linetype="solid",size=0.2))+geom_line(data=Mes1_Crucero, aes(dat2,Uspd,colour="Mean Wind Jan"))+geom_line(data=Mes2_Crucero, aes(dat2,Uspd,colour="Mean Wind Feb"))+geom_line(data=Mes3_Crucero, aes(dat2,Uspd,colour="Mean Wind Mar"))+geom_line(data=Mes4_Crucero, aes(dat2,Uspd,colour="Mean Wind Apr"))+geom_line(data=Mes5_Crucero, aes(dat2,Uspd,colour="Mean Wind May"))+geom_line(data=Mes6_Crucero, aes(dat2,Uspd,colour="Mean Wind Jun"))+geom_line(data=Mes7_Crucero, aes(dat2,Uspd,colour="Mean Wind Jul"))+geom_line(data=Mes8_Crucero, aes(dat2,Uspd,colour="Mean Wind Aug"))+geom_line(data=Mes9_Crucero, aes(dat2,Uspd,colour="Mean Wind Sept"))+geom_line(data=Mes10_Crucero, aes(dat2,Uspd,colour="Mean Wind Oct"))+geom_line(data=Mes11_Crucero, aes(dat2,Uspd,colour="Mean Wind Nov"))+geom_line(data=Mes12_Crucero, aes(dat2,Uspd,colour="Mean Wind Dec"))+scale_x_datetime(date_breaks = "1 hour",date_labels = "%H",expand=expand_scale(mult=c(0.012,0.012)))+xlab("Hour")+ylab("Wind (m/s)")+scale_colour_manual(name="CRUCERO",values=c("Mean Wind Jan"="black","Mean Wind Feb"="grey","Mean Wind Mar"="darkblue","Mean Wind Apr"="blue","Mean Wind May"="green","Mean Wind Jun"="darkcyan","Mean Wind Jul"="red","Mean Wind Aug"="brown","Mean Wind Sept"="yellow","Mean Wind Oct"="pink","Mean Wind Nov"="orange","Mean Wind Dec"="darkgreen"))+scale_y_continuous(sec.axis = sec_axis(~.*3600/1000,name="Wind(Km/h)"),minor_breaks = seq(0, 40, 1))

###Daily wind cycle Soda for all the months
ggplot()+theme(legend.text = element_text(size = 16),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3),panel.grid.minor = element_line(colour="grey", linetype="solid",size=0.2))+geom_line(data=Mes1_Soda, aes(dat2,Uspd,colour="Mean Wind Jan"))+geom_line(data=Mes2_Soda, aes(dat2,Uspd,colour="Mean Wind Feb"))+geom_line(data=Mes3_Soda, aes(dat2,Uspd,colour="Mean Wind Mar"))+geom_line(data=Mes4_Soda, aes(dat2,Uspd,colour="Mean Wind Apr"))+geom_line(data=Mes5_Soda, aes(dat2,Uspd,colour="Mean Wind May"))+geom_line(data=Mes6_Soda, aes(dat2,Uspd,colour="Mean Wind Jun"))+geom_line(data=Mes7_Soda, aes(dat2,Uspd,colour="Mean Wind Jul"))+geom_line(data=Mes8_Soda, aes(dat2,Uspd,colour="Mean Wind Aug"))+geom_line(data=Mes9_Soda, aes(dat2,Uspd,colour="Mean Wind Sept"))+geom_line(data=Mes10_Soda, aes(dat2,Uspd,colour="Mean Wind Oct"))+geom_line(data=Mes11_Soda, aes(dat2,Uspd,colour="Mean Wind Nov"))+geom_line(data=Mes12_Soda, aes(dat2,Uspd,colour="Mean Wind Dec"))+scale_x_datetime(date_breaks = "1 hour",date_labels = "%H",expand=expand_scale(mult=c(0.012,0.012)))+xlab("Hour")+ylab("Wind (m/s)")+scale_colour_manual(name="SODA",values=c("Mean Wind Jan"="black","Mean Wind Feb"="grey","Mean Wind Mar"="darkblue","Mean Wind Apr"="blue","Mean Wind May"="green","Mean Wind Jun"="darkcyan","Mean Wind Jul"="red","Mean Wind Aug"="brown","Mean Wind Sept"="yellow","Mean Wind Oct"="pink","Mean Wind Nov"="orange","Mean Wind Dec"="darkgreen"))+scale_y_continuous(sec.axis = sec_axis(~.*3600/1000,name="Wind(Km/h)"),minor_breaks = seq(0, 40, 1))


#Comparison of daily wind cycle for March, April and May in 3stations
#March
ggplot()+theme(legend.text = element_text(size = 18),legend.position = c(0.75,0.15),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3),panel.grid.minor=element_line(colour="grey",linetype = "solid",size=0.3))+geom_line(data=Mes3_Soda, aes(dat2,Uspd,colour="North Soda Lake"))+geom_line(data=Mes3_Balch, aes(dat2,Uspd,colour="Balch"))+geom_line(data=Mes3_Crucero, aes(dat2,Uspd,colour="Crucero"))+scale_x_datetime(date_breaks = "1 hour",date_labels = "%H",expand=expand_scale(mult=c(0.012,0.012)))+xlab("Hour")+ylab("Wind (m/s)")+scale_colour_manual(name="March",values=c("Balch"="darkgreen","North Soda Lake"="orange","Crucero"="grey"))+scale_y_continuous(limits = c(1,4.5),sec.axis = sec_axis(~.*3600/1000,name="Wind(Km/h)"),minor_breaks = seq(0, 40, 1))

#April
ggplot()+theme(legend.text = element_text(size = 18),legend.position = c(0.75,0.15),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3),panel.grid.minor=element_line(colour="grey",linetype = "solid",size=0.3))+geom_line(data=Mes4_Soda, aes(dat2,Uspd,colour="North Soda Lake"))+geom_line(data=Mes4_Balch, aes(dat2,Uspd,colour="Balch"))+geom_line(data=Mes4_Crucero, aes(dat2,Uspd,colour="Crucero"))+scale_x_datetime(date_breaks = "1 hour",date_labels = "%H",expand=expand_scale(mult=c(0.012,0.012)))+xlab("Hour")+ylab("Wind (m/s)")+scale_colour_manual(name="April",values=c("Balch"="darkgreen","North Soda Lake"="orange","Crucero"="grey"))+scale_y_continuous(limits = c(1,4.5),sec.axis = sec_axis(~.*3600/1000,name="Wind(Km/h)"),minor_breaks = seq(0, 40, 1))

#May
ggplot()+theme(legend.text = element_text(size = 18),legend.position = c(0.75,0.15),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3),panel.grid.minor=element_line(colour="grey",linetype = "solid",size=0.3))+geom_line(data=Mes5_Soda, aes(dat2,Uspd,colour="North Soda Lake"))+geom_line(data=Mes5_Balch, aes(dat2,Uspd,colour="Balch"))+geom_line(data=Mes5_Crucero, aes(dat2,Uspd,colour="Crucero"))+scale_x_datetime(date_breaks = "1 hour",date_labels = "%H",expand=expand_scale(mult=c(0.012,0.012)))+xlab("Hour")+ylab("Wind (m/s)")+scale_colour_manual(name="May",values=c("Balch"="darkgreen","North Soda Lake"="orange","Crucero"="grey"))+scale_y_continuous(limits = c(1,4.5),sec.axis = sec_axis(~.*3600/1000,name="Wind(Km/h)"),minor_breaks = seq(0, 40, 1))



#Comparison of daily temp. at 3m and ground temp. cycle for March, April and May in 3stations
#March
ggplot()+theme(legend.text = element_text(size = 18),legend.position = c(0.27,0.85),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3),panel.grid.minor=element_line(colour="grey",linetype = "solid",size=0.3))+geom_line(data=Mes3_Soda, aes(dat2,Tair,colour="North Soda Lake temp. 3m"))+geom_line(linetype="dashed",data=Mes3_Soda, aes(dat2,Tg,colour="North Soda Lake ground temp."))+geom_line(data=Mes3_Balch, aes(dat2,Tair,colour="Balch temp. 3m"))+geom_line(linetype="dashed",data=Mes3_Balch, aes(dat2,Tg,colour="Balch ground temp."))+geom_line(data=Mes3_Crucero, aes(dat2,Tair,colour="Crucero temp. 3m"))+geom_line(linetype="dashed",data=Mes3_Crucero, aes(dat2,Tg,colour="Crucero ground temp."))+scale_x_datetime(date_breaks = "1 hour",date_labels = "%H",expand=expand_scale(mult=c(0.012,0.012)))+xlab("Hour")+ylab("Temp (ºC)")+scale_colour_manual(name="March",values=c("Balch temp. 3m"="darkgreen","Balch ground temp."="darkgreen","North Soda Lake temp. 3m"="orange","North Soda Lake ground temp."="orange","Crucero temp. 3m"="grey","Crucero ground temp."="grey"))+ylim(8,37)

#April
ggplot()+theme(legend.text = element_text(size = 18),legend.position = c(0.27,0.85),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3),panel.grid.minor=element_line(colour="grey",linetype = "solid",size=0.3))+geom_line(data=Mes4_Soda, aes(dat2,Tair,colour="North Soda Lake temp. 3m"))+geom_line(linetype="dashed",data=Mes4_Soda, aes(dat2,Tg,colour="North Soda Lake ground temp."))+geom_line(data=Mes4_Balch, aes(dat2,Tair,colour="Balch temp. 3m"))+geom_line(linetype="dashed",data=Mes4_Balch, aes(dat2,Tg,colour="Balch ground temp."))+geom_line(data=Mes4_Crucero, aes(dat2,Tair,colour="Crucero temp. 3m"))+geom_line(linetype="dashed",data=Mes4_Crucero, aes(dat2,Tg,colour="Crucero ground temp."))+scale_x_datetime(date_breaks = "1 hour",date_labels = "%H",expand=expand_scale(mult=c(0.012,0.012)))+xlab("Hour")+ylab("Temp (ºC)")+scale_colour_manual(name="April",values=c("Balch temp. 3m"="darkgreen","Balch ground temp."="darkgreen","North Soda Lake temp. 3m"="orange","North Soda Lake ground temp."="orange","Crucero temp. 3m"="grey","Crucero ground temp."="grey"))+ylim(8,37)

#May
ggplot()+theme(legend.text = element_text(size = 18),legend.position = c(0.72,0.15),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3),panel.grid.minor=element_line(colour="grey",linetype = "solid",size=0.3))+geom_line(data=Mes5_Soda, aes(dat2,Tair,colour="North Soda Lake temp. 3m"))+geom_line(linetype="dashed",data=Mes5_Soda, aes(dat2,Tg,colour="North Soda Lake ground temp."))+geom_line(data=Mes5_Balch, aes(dat2,Tair,colour="Balch temp. 3m"))+geom_line(linetype="dashed",data=Mes5_Balch, aes(dat2,Tg,colour="Balch ground temp."))+geom_line(data=Mes5_Crucero, aes(dat2,Tair,colour="Crucero temp. 3m"))+geom_line(linetype="dashed",data=Mes5_Crucero, aes(dat2,Tg,colour="Crucero ground temp."))+scale_x_datetime(date_breaks = "1 hour",date_labels = "%H",expand=expand_scale(mult=c(0.012,0.012)))+xlab("Hour")+ylab("Temp (ºC)")+scale_colour_manual(name="May",values=c("Balch temp. 3m"="darkgreen","Balch ground temp."="darkgreen","North Soda Lake temp. 3m"="orange","North Soda Lake ground temp."="orange","Crucero temp. 3m"="grey","Crucero ground temp."="grey"))+ylim(8,37)


#Comparison of soil moisture and RH cycle for March, April and May in 3stations
#March Soil moisture
ggplot()+theme(legend.text = element_text(size = 18),legend.position = c(0.20,0.1),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3),panel.grid.minor=element_line(colour="grey",linetype = "solid",size=0.3))+geom_line(data=Mes3_Soda, aes(dat2,Smost,colour="North Soda Lake"))+geom_line(data=Mes3_Balch, aes(dat2,Smost,colour="Balch"))+geom_line(data=Mes3_Crucero, aes(dat2,Smost,colour="Crucero"))+scale_x_datetime(date_breaks = "1 hour",date_labels = "%H",expand=expand_scale(mult=c(0.012,0.012)))+xlab("Hour")+ylab("Soil moisture (%)")+scale_colour_manual(name="March",values=c("Balch"="darkgreen","North Soda Lake"="orange","Crucero"="grey"))+ylim(4.5,14)
#March RH
ggplot()+theme(legend.text = element_text(size = 18),legend.position = c(0.20,0.1),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3),panel.grid.minor=element_line(colour="grey",linetype = "solid",size=0.3))+geom_line(data=Mes3_Soda, aes(dat2,Rh,colour="North Soda Lake"))+geom_line(data=Mes3_Balch, aes(dat2,Rh,colour="Balch"))+geom_line(data=Mes3_Crucero, aes(dat2,Rh,colour="Crucero"))+scale_x_datetime(date_breaks = "1 hour",date_labels = "%H",expand=expand_scale(mult=c(0.012,0.012)))+xlab("Hour")+ylab("RH (%)")+scale_colour_manual(name="March",values=c("Balch"="darkgreen","North Soda Lake"="orange","Crucero"="grey"))+ylim(10,60)
#March total sensit particle count
ggplot()+theme(legend.text = element_text(size = 18),legend.position = c(0.20,0.9),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3),panel.grid.minor=element_line(colour="grey",linetype = "solid",size=0.3))+geom_line(data=Mes3_Soda, aes(dat2,SenPC,colour="North Soda Lake"))+geom_line(data=Mes3_Balch, aes(dat2,SenPC,colour="Balch"))+geom_line(data=Mes3_Crucero, aes(dat2,SenPC,colour="Crucero"))+scale_x_datetime(date_breaks = "1 hour",date_labels = "%H",expand=expand_scale(mult=c(0.012,0.012)))+xlab("Hour")+ylab("Nº of particles impacts")+scale_colour_manual(name="March",values=c("Balch"="darkgreen","North Soda Lake"="orange","Crucero"="grey"))+ylim(0,5000)
#March total kinetic energy count
ggplot()+theme(legend.text = element_text(size = 18),legend.position = c(0.20,0.9),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3),panel.grid.minor=element_line(colour="grey",linetype = "solid",size=0.3))+geom_line(data=Mes3_Soda, aes(dat2,SenKE,colour="North Soda Lake"))+geom_line(data=Mes3_Balch, aes(dat2,SenKE,colour="Balch"))+geom_line(data=Mes3_Crucero, aes(dat2,SenKE,colour="Crucero"))+scale_x_datetime(date_breaks = "1 hour",date_labels = "%H",expand=expand_scale(mult=c(0.012,0.012)))+xlab("Hour")+ylab("Kinetic energy count")+scale_colour_manual(name="March",values=c("Balch"="darkgreen","North Soda Lake"="orange","Crucero"="grey"))+ylim(1400,2300)


#April Soil moisture
ggplot()+theme(legend.text = element_text(size = 18),legend.position = c(0.20,0.9),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3),panel.grid.minor=element_line(colour="grey",linetype = "solid",size=0.3))+geom_line(data=Mes4_Soda, aes(dat2,Smost,colour="North Soda Lake"))+geom_line(data=Mes4_Balch, aes(dat2,Smost,colour="Balch"))+geom_line(data=Mes4_Crucero, aes(dat2,Smost,colour="Crucero"))+scale_x_datetime(date_breaks = "1 hour",date_labels = "%H",expand=expand_scale(mult=c(0.012,0.012)))+xlab("Hour")+ylab("Soil moisture (%)")+scale_colour_manual(name="April",values=c("Balch"="darkgreen","North Soda Lake"="orange","Crucero"="grey"))+ylim(4.5,14)
#April RH
ggplot()+theme(legend.text = element_text(size = 18),legend.position = c(0.20,0.1),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3),panel.grid.minor=element_line(colour="grey",linetype = "solid",size=0.3))+geom_line(data=Mes4_Soda, aes(dat2,Rh,colour="North Soda Lake"))+geom_line(data=Mes4_Balch, aes(dat2,Rh,colour="Balch"))+geom_line(data=Mes4_Crucero, aes(dat2,Rh,colour="Crucero"))+scale_x_datetime(date_breaks = "1 hour",date_labels = "%H",expand=expand_scale(mult=c(0.012,0.012)))+xlab("Hour")+ylab("RH (%)")+scale_colour_manual(name="April",values=c("Balch"="darkgreen","North Soda Lake"="orange","Crucero"="grey"))+ylim(10,60)
#April total sensit particle count
ggplot()+theme(legend.text = element_text(size = 18),legend.position = c(0.20,0.9),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3),panel.grid.minor=element_line(colour="grey",linetype = "solid",size=0.3))+geom_line(data=Mes4_Soda, aes(dat2,SenPC,colour="North Soda Lake"))+geom_line(data=Mes4_Balch, aes(dat2,SenPC,colour="Balch"))+geom_line(data=Mes4_Crucero, aes(dat2,SenPC,colour="Crucero"))+scale_x_datetime(date_breaks = "1 hour",date_labels = "%H",expand=expand_scale(mult=c(0.012,0.012)))+xlab("Hour")+ylab("Nº of particles impacts")+scale_colour_manual(name="April",values=c("Balch"="darkgreen","North Soda Lake"="orange","Crucero"="grey"))+ylim(0,5000)
#April total kinetic energy count
ggplot()+theme(legend.text = element_text(size = 18),legend.position = c(0.20,0.9),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3),panel.grid.minor=element_line(colour="grey",linetype = "solid",size=0.3))+geom_line(data=Mes4_Soda, aes(dat2,SenKE,colour="North Soda Lake"))+geom_line(data=Mes4_Balch, aes(dat2,SenKE,colour="Balch"))+geom_line(data=Mes4_Crucero, aes(dat2,SenKE,colour="Crucero"))+scale_x_datetime(date_breaks = "1 hour",date_labels = "%H",expand=expand_scale(mult=c(0.012,0.012)))+xlab("Hour")+ylab("Kinetic energy count")+scale_colour_manual(name="April",values=c("Balch"="darkgreen","North Soda Lake"="orange","Crucero"="grey"))+ylim(1400,2300)


#May Soil moisture
ggplot()+theme(legend.text = element_text(size = 18),legend.position = c(0.20,0.9),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3),panel.grid.minor=element_line(colour="grey",linetype = "solid",size=0.3))+geom_line(data=Mes5_Soda, aes(dat2,Smost,colour="North Soda Lake"))+geom_line(data=Mes5_Balch, aes(dat2,Smost,colour="Balch"))+geom_line(data=Mes5_Crucero, aes(dat2,Smost,colour="Crucero"))+scale_x_datetime(date_breaks = "1 hour",date_labels = "%H",expand=expand_scale(mult=c(0.012,0.012)))+xlab("Hour")+ylab("Soil moisture (%)")+scale_colour_manual(name="May",values=c("Balch"="darkgreen","North Soda Lake"="orange","Crucero"="grey"))+ylim(4.5,14)
#May RH
ggplot()+theme(legend.text = element_text(size = 18),legend.position = c(0.20,0.1),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3),panel.grid.minor=element_line(colour="grey",linetype = "solid",size=0.3))+geom_line(data=Mes5_Soda, aes(dat2,Rh,colour="North Soda Lake"))+geom_line(data=Mes5_Balch, aes(dat2,Rh,colour="Balch"))+geom_line(data=Mes5_Crucero, aes(dat2,Rh,colour="Crucero"))+scale_x_datetime(date_breaks = "1 hour",date_labels = "%H",expand=expand_scale(mult=c(0.012,0.012)))+xlab("Hour")+ylab("RH (%)")+scale_colour_manual(name="May",values=c("Balch"="darkgreen","North Soda Lake"="orange","Crucero"="grey"))+ylim(10,60)
#May total sensit particle count
ggplot()+theme(legend.text = element_text(size = 18),legend.position = c(0.20,0.9),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3),panel.grid.minor=element_line(colour="grey",linetype = "solid",size=0.3))+geom_line(data=Mes5_Soda, aes(dat2,SenPC,colour="North Soda Lake"))+geom_line(data=Mes5_Balch, aes(dat2,SenPC,colour="Balch"))+geom_line(data=Mes5_Crucero, aes(dat2,SenPC,colour="Crucero"))+scale_x_datetime(date_breaks = "1 hour",date_labels = "%H",expand=expand_scale(mult=c(0.012,0.012)))+xlab("Hour")+ylab("Nº of particles impacts")+scale_colour_manual(name="May",values=c("Balch"="darkgreen","North Soda Lake"="orange","Crucero"="grey"))+ylim(0,5000)
#May total kinetic energy count
ggplot()+theme(legend.text = element_text(size = 18),legend.position = c(0.20,0.6),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3),panel.grid.minor=element_line(colour="grey",linetype = "solid",size=0.3))+geom_line(data=Mes5_Soda, aes(dat2,SenKE,colour="North Soda Lake"))+geom_line(data=Mes5_Balch, aes(dat2,SenKE,colour="Balch"))+geom_line(data=Mes5_Crucero, aes(dat2,SenKE,colour="Crucero"))+scale_x_datetime(date_breaks = "1 hour",date_labels = "%H",expand=expand_scale(mult=c(0.012,0.012)))+xlab("Hour")+ylab("Kinetic energy count")+scale_colour_manual(name="May",values=c("Balch"="darkgreen","North Soda Lake"="orange","Crucero"="grey"))+ylim(1400,2300)


