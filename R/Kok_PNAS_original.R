library("pracma", lib.loc="~/Library/Mobile\ Documents/com~apple~CloudDocs/R-packages")
library("ggplot2", lib.loc="~/Library/Mobile\ Documents/com~apple~CloudDocs/R-packages")
library("gridExtra", lib.loc="~/Library/Mobile\ Documents/com~apple~CloudDocs/R-packages")


#number distribution dN/dlnD

integrand <- function(x) {1/(2*x^3)*(1+erf(log(x/3.4)/(sqrt(2)*log(3))))*exp(-(x/12)^3) }
results <- integrate(integrand, lower=0,upper=20)

eqn <- function(x) (1/(2*as.numeric(results[1])*x^2))*(1+erf(log(x/3.4)/(sqrt(2)*log(3))))*exp(-(x/12)^3)
trans_eqn=sapply(c(20:2000)/100,eqn)

dfn=data.frame( x=c(20:2000)/100, y=trans_eqn)

ggplot() + geom_line(data=dfn ,aes(x=x,y=y),colour="blue",size=0.5) +
           coord_trans(xtrans = "log10", ytrans="log10") + 
           xlab("Dd (um)") + ylab("Normalized dNd/dlnDd") + 
           scale_x_continuous(breaks=c(0.2,1,10,20)) + #,limits=c(0.2,20)) + 
           scale_y_continuous(breaks=c(0.0001,0.001,0.01,0.1,1)) + #,limits=c(0.0001,1)) + 
           theme(axis.text.y = element_text(size = 14)) + 
           theme(axis.text.x = element_text(size = 14)) + 
           theme(axis.title.y = element_text(size = 15)) + 
           theme(axis.title.x = element_text(size = 15)) +
           ggtitle("Kok emitted size distribution")

dev.copy2pdf(file = "number_distribution_kok_model_all.pdf")

#volume distribution dV/dlnD

integrand <- function(x) {(1/2)*(1+erf(log(x/3.4)/(sqrt(2)*log(3))))*exp(-(x/12)^3) }
results <- integrate(integrand, lower=0,upper=20)

eqv <- function(x) {(x/(2*as.numeric(results[1])))*(1+erf(log(x/3.4)/(sqrt(2)*log(3))))*exp(-(x/12)^3)}
trans_eqv=sapply(c(20:2000)/100,eqv)

dfv=data.frame( x=c(20:2000)/100, y=trans_eqv)

ggplot() + geom_line(data=dfv ,aes(x=x,y=y),colour="blue",size=0.5) +
           coord_trans(xtrans = "log10", ytrans="log10") +
           xlab("Dd (um)") + ylab("Normalized dVd/dlnDd") +
           scale_x_continuous(breaks=c(0.2,1,10,20)) + #,limits=c(0.2,20)) + 
           scale_y_continuous(breaks=c(0.0001,0.001,0.01,0.1,1)) + #,limits=c(0.0001,1)) + 
           theme(axis.text.y = element_text(size = 14)) +
           theme(axis.text.x = element_text(size = 14)) +
           theme(axis.title.y = element_text(size = 15)) +
           theme(axis.title.x = element_text(size = 15)) +
           ggtitle("Kok emitted size distribution")

dev.copy2pdf(file = "volume_distribution_kok_model_all.pdf")
