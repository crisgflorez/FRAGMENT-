###This script reads era5 data and plots annual and daily wind cycles and wind roses
##test1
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
#library(ncdf)
library(CircStats)
library(ncdf4)
library(akima)

### MOJAVE ERA5 1h
pathdoc <- "/esarchive/recon/ecmwf/era5/1hourly/uas/uas_"
pathdoc2 <- "/esarchive/recon/ecmwf/era5/1hourly/vas/vas_"
era5_data <- data.frame("ws_P1" = vector(),"ws_P2" = vector(),"ws_P3" = vector(),"ws_P4" = vector(),"wd_P1" = vector(),"wd_P2" = vector(),"wd_P3" = vector(),"wd_P4" = vector(),"date"=vector())
for(k in 2000){
  for(l in 1:12){
namedoc1 <- k
namedoc2 <- sprintf("%02d", l)
archivo <- paste(pathdoc,namedoc1,namedoc2,".nc",sep="")
archivo2 <- paste(pathdoc2,namedoc1,namedoc2,".nc",sep="")

print(archivo)
print(archivo2)
# open a NetCDF file
ncin <- open.ncdf(archivo)
print(ncin)
ncin2 <- open.ncdf(archivo2)
print(ncin2)
lon <- get.var.ncdf(ncin, "longitude")
lat <- get.var.ncdf(ncin, "latitude")
time <- get.var.ncdf(ncin, "time")
##Selection of closer coordinates
lon_study1=868 ##That is 243.8438 == 116.1562ºW
lon_study2=869 ##that is 244.125 == 115.875ºW


lat_study1=195  ##That is 35.26931ºN
lat_study2=196  ##That is 34.98828ºN

start=c(lon_study1,lat_study1,1)
count=c(2,2,dim(time))
u <- get.var.ncdf(ncin, "uas",start=start, count=count)
v <- get.var.ncdf(ncin2, "vas",start=start, count=count)
# close a NetCDF file
close.ncdf(ncin)
close.ncdf(ncin2)


P1=u[2,1,] #[lon,lat,time]
P2=u[1,1,]
P3=u[2,2,]
P4=u[1,2,]


Q1=v[2,1,] #[lon,lat,time]
Q2=v[1,1,]
Q3=v[2,2,]
Q4=v[1,2,]

#rm(u)
#rm(v)

v1=sqrt(P1^2+Q1^2)
v2=sqrt(P2^2+Q2^2)
v3=sqrt(P3^2+Q3^2)
v4=sqrt(P4^2+Q4^2)

#save(u, file = "u.RData")
#save(v, file = "v.RData")

dir_wind=vector()
for(i in 1:4){
  name=paste("P", i, sep = "")
  u_p=eval(parse(text=name))
  name2=paste("Q", i, sep = "")
  v_p=eval(parse(text=name2))
  for(j in 1:length(u_p)){
    dir_wind[j]=deg(atan2(u_p[j],v_p[j]))+180
  }
  nam <- paste("wd_P", i, sep = "")
  M=assign(nam, dir_wind)
}


initial_date=sprintf("%d-%02d-01",k, l)
if (l==12){
  final_date=sprintf("%d-01-01",k+1)
}else {
  final_date=sprintf("%d-%02d-01",k, l+1)}

#final_date=as.Date(as.yearmon(sprintf("%d%02d01",i, j), "%Y%m%d"), frac = 1)
#Here time is in UTC
time_index <- seq(from = as.POSIXct(initial_date, tz="GMT"), to = as.POSIXct(final_date, tz="GMT"), by = "1 hour")
time_index <- time_index[-c(length(time_index))]
era <- data.frame("ws_P1" = v1,"ws_P2" = v2,"ws_P3" = v3,"ws_P4" = v4,"wd_P1" = wd_P1,"wd_P2" = wd_P2,"wd_P3" = wd_P3,"wd_P4" = wd_P4,"dateUTC"=time_index)
era5_data=rbind(era5_data,era)
rm(era)
  }}

## Mojave field location:  35° 2'3.64"N 115°57'55.92"W == 35,034ºN 115.965ºW
###Bilinear interpolation
xera5=c(lon[868],lon[869])
yera5=c(lat[196],lat[195])
x0=360-115.965
y0=35.034
value_inter=vector()
value_interd=vector()
for(i in 1:dim(era5_data)[1]){
  z=matrix(nrow = 2,ncol=2)
  zd=matrix(nrow = 2,ncol=2)
  ###Bilinear interpolation of wind speed
  z[1,1]=era5_data$ws_P4[i]
  z[1,2]=era5_data$ws_P2[i]
  z[2,1]=era5_data$ws_P3[i]
  z[2,2]=era5_data$ws_P1[i]
  Interp=bilinear(x=xera5, y=yera5, z, x0, y0) 
  value_inter[i]=Interp[3] 
  ###Bilinear interpolation of wind direction
  zd[1,1]=era5_data$wd_P4[i]
  zd[1,2]=era5_data$wd_P2[i]
  zd[2,1]=era5_data$wd_P3[i]
  zd[2,2]=era5_data$wd_P1[i]
  Interp_d=bilinear(x=xera5, y=yera5, zd, x0, y0) 
  value_interd[i]=Interp_d[3] 
  
  rm(z)
  rm(zd)
}
era5_data$ws_interp_mojave=value_inter
era5_data$ws_interp_mojave=as.numeric(era5_data$ws_interp_mojave)
era5_data$wd_interp_mojave=value_interd
era5_data$wd_interp_mojave=as.numeric(era5_data$wd_interp_mojave)

rm(xera5)
rm(yera5)
rm(value_inter)
rm(value_interd)

##I have changed now the time from UTC to Pacific Daylight Time (UTC-7)
era5_data$date= seq(from = as.POSIXct("1999-12-31 17:00:00", format="%Y-%m-%d %H:%M:%S",tz='GMT'),to = as.POSIXct("2018-12-31 16:00:00", format="%Y-%m-%d %H:%M:%S",tz='GMT'),by = "hour")
save(era5_data, file = "wind_era5_2000_2018.RData")

#Monthly mean for each point of era5
monthly_mean_P1<-aggregate(era5_data["ws_P1"],format(era5_data["date"],"%m"),mean, na.rm = TRUE)
monthly_mean_P2 <-aggregate(era5_data["ws_P2"],format(era5_data["date"],"%m"),mean, na.rm = TRUE)
monthly_mean_P3 <-aggregate(era5_data["ws_P3"],format(era5_data["date"],"%m"),mean, na.rm = TRUE)
monthly_mean_P4 <-aggregate(era5_data["ws_P4"],format(era5_data["date"],"%m"),mean, na.rm = TRUE)
monthly_mean_interp_mojave <-aggregate(era5_data["ws_interp_mojave"],format(era5_data["date"],"%m"),mean, na.rm = TRUE)


monthly_mean_era5<- data.frame("monthly_mean_P1_ws" = monthly_mean_P1$ws_P1,"monthly_mean_P2_ws" = monthly_mean_P2$ws_P2,"monthly_mean_P3_ws" = monthly_mean_P3$ws_P3,"monthly_mean_P4_ws" = monthly_mean_P4$ws_P4,"monthly_mean_interp_mojave_ws"=monthly_mean_interp_mojave$ws_interp_mojave)
monthly_mean_era5$date <- seq(from = as.Date("2003-01-01"), to = as.Date("2003-12-01"), by = "month")


ggplot()+geom_line(data=monthly_mean_era5 , aes(date,monthly_mean_interp_mojave_ws,colour="Interp. field location"))+geom_point(data=monthly_mean_era5 , aes(date,monthly_mean_interp_mojave_ws,colour="Interp. field location"))+geom_line(data=monthly_mean_era5 , aes(date,monthly_mean_P1_ws,colour="Point 1 era5"))+scale_y_continuous(sec.axis = sec_axis(~.*3600/1000,name="Wind(Km/h)"))+scale_x_date(date_breaks = "1 month",date_labels = "%b",expand=expand_scale(mult=c(0.012,0.012)))+theme(axis.title=element_text(size=13),axis.text.x = element_text(size=12),axis.text.y = element_text(size=12),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3))+ylab("Wind (m/s)")+geom_point(data=monthly_mean_era5, aes(date,monthly_mean_P1_ws,colour="Point 1 era5"))+xlab("Month") + ylab("Wind (m/s)")+geom_line(data=monthly_mean_era5 , aes(date,monthly_mean_P2_ws,colour="Point 2 era5"))+geom_point(data=monthly_mean_era5, aes(date,monthly_mean_P2_ws,colour="Point 2 era5"))+geom_line(data=monthly_mean_era5, aes(date,monthly_mean_P3_ws,colour="Point 3 era5"))+geom_point(data=monthly_mean_era5, aes(date,monthly_mean_P3_ws,colour="Point 3 era5"))+geom_line(data=monthly_mean_era5, aes(date,monthly_mean_P4_ws,colour="Point 4 era5"))+geom_point(data=monthly_mean_era5, aes(date,monthly_mean_P4_ws,colour="Point 4 era5"))+scale_colour_manual(name="",values = c("Point 1 era5"="red","Point 2 era5"="purple","Point 3 era5"="blue","Point 4 era5"="black","Interp. field location"="green"))


#Monthly wind speed depending on intensity
#Rosa de los vientos (Wind rose)
windRose(era5_data,ws = "ws_interp_mojave", wd = "wd_interp_mojave",angle=15,type = "month",breaks = c(0,2,4,6,8,10,12,14,16),paddle = FALSE)


###Daily wind cycle
for(i in 1:12){
  data_months <- selectByDate(era5_data,month=i)
  hourly_mean_wind_month<-aggregate(data_months["ws_interp_mojave"],format(data_months["date"],"%H"),mean, na.rm = TRUE)
  hourly_mean_wind_month$dat2= seq(from = as.POSIXct("2003-01-01 00:00:00", format="%Y-%m-%d %H:%M:%S"),
                                   to = as.POSIXct("2003-01-01 23:00:00", format="%Y-%m-%d %H:%M:%S"),
                                   by = "hour")
  nam <- paste("Mes", i, sep = "")
  M=assign(nam, hourly_mean_wind_month)}
ggplot()+theme(legend.text = element_text(size = 18),axis.title=element_text(size=18),axis.text.x = element_text(size=18),axis.text.y = element_text(size=18),panel.background = element_rect(fill = "white",colour = "black",size = 0.7, linetype = "solid"),panel.grid.major=element_line(colour="grey",linetype = "solid",size=0.3),panel.grid.minor = element_line(colour="grey", linetype="solid",size=0.2))+geom_line(data=Mes1, aes(dat2,ws_interp_mojave,colour="Mean Wind (3 m) January"))+geom_line(data=Mes2, aes(dat2,ws_interp_mojave,colour="Mean Wind (3 m) February"))+geom_line(data=Mes3, aes(dat2,ws_interp_mojave,colour="Mean Wind (3 m) March"))+geom_line(data=Mes4, aes(dat2,ws_interp_mojave,colour="Mean Wind (3 m) April"))+geom_line(data=Mes5, aes(dat2,ws_interp_mojave,colour="Mean Wind (3 m) May"))+geom_line(data=Mes6, aes(dat2,ws_interp_mojave,colour="Mean Wind (3 m) June"))+geom_line(data=Mes7, aes(dat2,ws_interp_mojave,colour="Mean Wind (3 m) July"))+geom_line(data=Mes8, aes(dat2,ws_interp_mojave,colour="Mean Wind (3 m) August"))+geom_line(data=Mes9, aes(dat2,ws_interp_mojave,colour="Mean Wind (3 m) September"))+geom_line(data=Mes10, aes(dat2,ws_interp_mojave,colour="Mean Wind (3 m) October"))+geom_line(data=Mes11, aes(dat2,ws_interp_mojave,colour="Mean Wind (3 m) November"))+geom_line(data=Mes12, aes(dat2,ws_interp_mojave,colour="Mean Wind (3 m) December"))+scale_x_datetime(date_breaks = "1 hour",date_labels = "%H",expand=expand_scale(mult=c(0.012,0.012)))+xlab("Hour")+ylab("Wind (m/s)")+scale_colour_manual(name="",values=c("Mean Wind (3 m) January"="black","Mean Wind (3 m) February"="grey","Mean Wind (3 m) March"="darkblue","Mean Wind (3 m) April"="blue","Mean Wind (3 m) May"="green","Mean Wind (3 m) June"="darkcyan","Mean Wind (3 m) July"="red","Mean Wind (3 m) August"="brown","Mean Wind (3 m) September"="yellow","Mean Wind (3 m) October"="pink","Mean Wind (3 m) October"="darkorange","Mean Wind (3 m) November"="orange","Mean Wind (3 m) December"="darkgreen"))+scale_y_continuous(sec.axis = sec_axis(~.*3600/1000,name="Wind(Km/h)"),minor_breaks = seq(0, 40, 1))
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        