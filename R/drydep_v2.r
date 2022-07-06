PI=3.14159265
G=9.808
VISCKIN=1.46E-5 #                                    !<-- kinematic viscosity (m≤/s)
VISCDYN=1.7E-5  #                                    !<-- kinematic viscosity (m≤/s)
AIRDENS=1.29    #                                    !<-- mean air density (kg/m3)
FREEMP=0.065E-6 #                                    !<-- free mean path length (m)
BCONS=1.3806504*1.E-23     #                         !<-- boltzmann (J/K = kg*m≤/s≤/K)

USTAR1=0.2        # (m/s) friction velocity
USTAR2=0.3        # (m/s) friction velocity
USTAR3=0.4        # (m/s) friction velocity
USTAR4=0.5        # (m/s) friction velocity
USTAR5=0.6        # (m/s) friction velocity

USTART=0.15       # (m/s) threshold friction velocity
Z1=2.5            # (m) height
Z0=0.001            # (m) roughness length for momentum
GAMMA1=0.577216 
TK=300.0

PRADI=c(0.05,0.15,0.25,0.47,0.80,1.36,2.29,3.93,7.24)*1E-6 # radii in (m)
PDENS=2650.0    #  Kg/m3

#Zhang et al. 2001
GAMMA2=0.54
ALPHA=50.0

#CALCULATION OF TERMINAL VELOCITY WITH CUNNINGHAN CORRECTION
   
CC=1.+((FREEMP/PRADI)*(1.257+0.4*exp(-1.1*PRADI/FREEMP)))
VTERM=(PRADI*2.)**2*PDENS*G*CC/(18.*VISCDYN)

#AERODYNAMIC RESISTENCE
HS1=0.3969*USTAR1**2/(2*G)  #average height of the saltation layer (raupach 1991)
HS2=0.3969*USTAR2**2/(2*G)  #average height of the saltation layer (raupach 1991)
HS3=0.3969*USTAR3**2/(2*G)  #average height of the saltation layer (raupach 1991)
HS4=0.3969*USTAR4**2/(2*G)  #average height of the saltation layer (raupach 1991)
HS5=0.3969*USTAR5**2/(2*G)  #average height of the saltation layer (raupach 1991)
R1=USTART**2/USTAR1**2
R2=USTART**2/USTAR2**2
R3=USTART**2/USTAR3**2
R4=USTART**2/USTAR4**2
R5=USTART**2/USTAR5**2

Z0S1=(HS1*exp(-GAMMA1))**(1-sqrt(R1))*Z0**sqrt(R1)  #Raupach 1991
Z0S2=(HS2*exp(-GAMMA1))**(1-sqrt(R2))*Z0**sqrt(R2)  #Raupach 1991
Z0S3=(HS3*exp(-GAMMA1))**(1-sqrt(R3))*Z0**sqrt(R3)  #Raupach 1991
Z0S4=(HS4*exp(-GAMMA1))**(1-sqrt(R4))*Z0**sqrt(R4)  #Raupach 1991
Z0S5=(HS5*exp(-GAMMA1))**(1-sqrt(R5))*Z0**sqrt(R5)  #Raupach 1991
RA1=log(Z1/Z0S1)/(0.4*USTAR1)
RA2=log(Z1/Z0S2)/(0.4*USTAR2)
RA3=log(Z1/Z0S3)/(0.4*USTAR3)
RA4=log(Z1/Z0S4)/(0.4*USTAR4)
RA5=log(Z1/Z0S5)/(0.4*USTAR5)

#CALCULATION OF SCHMIDT NUMBER AS FUNCTION OF PARTICLE SIZE
  
SCHD=VISCKIN/(CC*BCONS*TK/(6.*PI*VISCKIN*PRADI*AIRDENS))

#COLLECTION EFFICIENCY FROM BROWNIAN DIFFUSION

EB=SCHD**(-GAMMA2)

#COLLECTION EFIFICIENCY FROM IMPACTION

STKN1=VTERM*USTAR1**2/(VISCKIN*G)
STKN2=VTERM*USTAR2**2/(VISCKIN*G)
STKN3=VTERM*USTAR3**2/(VISCKIN*G)
STKN4=VTERM*USTAR4**2/(VISCKIN*G)
STKN5=VTERM*USTAR5**2/(VISCKIN*G)
EIM1=(STKN1/(ALPHA+STKN1))**2
EIM2=(STKN2/(ALPHA+STKN2))**2
EIM3=(STKN3/(ALPHA+STKN3))**2
EIM4=(STKN4/(ALPHA+STKN4))**2
EIM5=(STKN5/(ALPHA+STKN5))**2

#COLLECTION EFFICIENCY BY INTERCEPTION
EIN=0.0 # in Bare surface there is no interception

#DRY DEPOSITION VELOCITY

VDDP=VTERM   #gravitational settling
VDDP1=VDDP+1/(RA1+(1/(3*USTAR1*(EB+EIM1+EIN))))
VDDP2=VDDP+1/(RA1+(1/(3*USTAR2*(EB+EIM2+EIN))))
VDDP3=VDDP+1/(RA1+(1/(3*USTAR3*(EB+EIM3+EIN))))
VDDP4=VDDP+1/(RA1+(1/(3*USTAR4*(EB+EIM4+EIN))))
VDDP5=VDDP+1/(RA1+(1/(3*USTAR5*(EB+EIM5+EIN))))

plot(PRADI*2*1e6,VDDP1,col="blue",type = "l",lty=2,ylim=c(1e-5,2e-1), xlim=c(0.1,30),log="xy")
lines(PRADI*2*1e6,VDDP2, col="red",lty=2)
lines(PRADI*2*1e6,VDDP3, col="green",lty=2)
lines(PRADI*2*1e6,VDDP4, col="purple",lty=2)
lines(PRADI*2*1e6,VDDP5, col="grey",lty=2)
points(PRADI*2*1e6,VTERM, col="blue",lty=2)

#Emerson et al. 2020 PNAS
GAMMA2=0.66
ALPHA=50.0

#CALCULATION OF TERMINAL VELOCITY WITH CUNNINGHAN CORRECTION

CC=1.+((FREEMP/PRADI)*(1.257+0.4*exp(-1.1*PRADI/FREEMP)))
VTERM=(PRADI*2.)**2*PDENS*G*CC/(18.*VISCDYN)

#AERODYNAMIC RESISTENCE
HS1=0.3969*USTAR1**2/(2*G)  #average height of the saltation layer (raupach 1991)
HS2=0.3969*USTAR2**2/(2*G)  #average height of the saltation layer (raupach 1991)
HS3=0.3969*USTAR3**2/(2*G)  #average height of the saltation layer (raupach 1991)
HS4=0.3969*USTAR4**2/(2*G)  #average height of the saltation layer (raupach 1991)
HS5=0.3969*USTAR5**2/(2*G)  #average height of the saltation layer (raupach 1991)
R1=USTART**2/USTAR1**2
R2=USTART**2/USTAR2**2
R3=USTART**2/USTAR3**2
R4=USTART**2/USTAR4**2
R5=USTART**2/USTAR5**2

Z0S1=(HS1*exp(-GAMMA1))**(1-sqrt(R1))*Z0**sqrt(R1)  #Raupach 1991
Z0S2=(HS2*exp(-GAMMA1))**(1-sqrt(R2))*Z0**sqrt(R2)  #Raupach 1991
Z0S3=(HS3*exp(-GAMMA1))**(1-sqrt(R3))*Z0**sqrt(R3)  #Raupach 1991
Z0S4=(HS4*exp(-GAMMA1))**(1-sqrt(R4))*Z0**sqrt(R4)  #Raupach 1991
Z0S5=(HS5*exp(-GAMMA1))**(1-sqrt(R5))*Z0**sqrt(R5)  #Raupach 1991
RA1=log(Z1/Z0S1)/(0.4*USTAR1)
RA2=log(Z1/Z0S2)/(0.4*USTAR2)
RA3=log(Z1/Z0S3)/(0.4*USTAR3)
RA4=log(Z1/Z0S4)/(0.4*USTAR4)
RA5=log(Z1/Z0S5)/(0.4*USTAR5)

#CALCULATION OF SCHMIDT NUMBER AS FUNCTION OF PARTICLE SIZE

SCHD=VISCKIN/(CC*BCONS*TK/(6.*PI*VISCKIN*PRADI*AIRDENS))

#COLLECTION EFFICIENCY FROM BROWNIAN DIFFUSION

EB=0.2*SCHD**(-GAMMA2)

#COLLECTION EFIFICIENCY FROM IMPACTION

STKN1=VTERM*USTAR1**2/(VISCKIN*G)
STKN2=VTERM*USTAR2**2/(VISCKIN*G)
STKN3=VTERM*USTAR3**2/(VISCKIN*G)
STKN4=VTERM*USTAR4**2/(VISCKIN*G)
STKN5=VTERM*USTAR5**2/(VISCKIN*G)
EIM1=0.4*(STKN1/(ALPHA+STKN1))**1.7
EIM2=0.4*(STKN2/(ALPHA+STKN2))**1.7
EIM3=0.4*(STKN3/(ALPHA+STKN3))**1.7
EIM4=0.4*(STKN4/(ALPHA+STKN4))**1.7
EIM5=0.4*(STKN5/(ALPHA+STKN5))**1.7

#COLLECTION EFFICIENCY BY INTERCEPTION
EIN=0.0 # in Bare surface there is no interception
#DRY DEPOSITION VELOCITY

VDDP=VTERM   #gravitational settling
VDDP1=VDDP+1/(RA1+(1/(3*USTAR1*(EB+EIM1+EIN))))
VDDP2=VDDP+1/(RA1+(1/(3*USTAR2*(EB+EIM2+EIN))))
VDDP3=VDDP+1/(RA1+(1/(3*USTAR3*(EB+EIM3+EIN))))
VDDP4=VDDP+1/(RA1+(1/(3*USTAR4*(EB+EIM4+EIN))))
VDDP5=VDDP+1/(RA1+(1/(3*USTAR5*(EB+EIM5+EIN))))

plot(PRADI*2*1e6,VDDP1,col="blue",type = "l",lty=2,ylim=c(1e-5,2e-1), xlim=c(0.1,30),log="xy")
lines(PRADI*2*1e6,VDDP2, col="red",lty=2)
lines(PRADI*2*1e6,VDDP3, col="green",lty=2)
lines(PRADI*2*1e6,VDDP4, col="purple",lty=2)
lines(PRADI*2*1e6,VDDP5, col="grey",lty=2)
points(PRADI*2*1e6,VTERM, col="blue",lty=2)

#Sylvains model
#CALCULATION OF TERMINAL VELOCITY WITH CUNNINGHAN CORRECTION

CC=1.+((FREEMP/PRADI)*(1.257+0.4*exp(-1.1*PRADI/FREEMP)))

VTERM=(PRADI*2.)**2*PDENS*G*CC/(18.*VISCDYN)

#AERODYNAMIC RESISTENCE
HS1=0.3969*USTAR1**2/(2*G)  #average height of the saltation layer (raupach 1991)
HS2=0.3969*USTAR2**2/(2*G)  #average height of the saltation layer (raupach 1991)
HS3=0.3969*USTAR3**2/(2*G)  #average height of the saltation layer (raupach 1991)
HS4=0.3969*USTAR4**2/(2*G)  #average height of the saltation layer (raupach 1991)
HS5=0.3969*USTAR5**2/(2*G)  #average height of the saltation layer (raupach 1991)
R1=USTART**2/USTAR1**2
R2=USTART**2/USTAR2**2
R3=USTART**2/USTAR3**2
R4=USTART**2/USTAR4**2
R5=USTART**2/USTAR5**2

Z0S1=(HS1*exp(-GAMMA1))**(1-sqrt(R1))*Z0**sqrt(R1)  #Raupach 1991
Z0S2=(HS2*exp(-GAMMA1))**(1-sqrt(R2))*Z0**sqrt(R2)  #Raupach 1991
Z0S3=(HS3*exp(-GAMMA1))**(1-sqrt(R3))*Z0**sqrt(R3)  #Raupach 1991
Z0S4=(HS4*exp(-GAMMA1))**(1-sqrt(R4))*Z0**sqrt(R4)  #Raupach 1991
Z0S5=(HS5*exp(-GAMMA1))**(1-sqrt(R5))*Z0**sqrt(R5)  #Raupach 1991
RA1=log(Z1/Z0S1)/(0.4*USTAR1)
RA2=log(Z1/Z0S2)/(0.4*USTAR2)
RA3=log(Z1/Z0S3)/(0.4*USTAR3)
RA4=log(Z1/Z0S4)/(0.4*USTAR4)
RA5=log(Z1/Z0S5)/(0.4*USTAR5)

#CALCULATION OF SCHMIDT NUMBER AS FUNCTION OF PARTICLE SIZE

SCHD=VISCKIN/(CC*BCONS*TK/(6.*PI*VISCKIN*PRADI*AIRDENS))

#COLLECTION EFFICIENCY FROM BROWNIAN DIFFUSION

#EB=SCHD**(-GAMMA2)

#COLLECTION EFIFICIENCY FROM IMPACTION

STKN1=VTERM*USTAR1**2/(VISCKIN*G)
STKN2=VTERM*USTAR2**2/(VISCKIN*G)
STKN3=VTERM*USTAR3**2/(VISCKIN*G)
STKN3=VTERM*USTAR4**2/(VISCKIN*G)
STKN5=VTERM*USTAR5**2/(VISCKIN*G)
#EIM=(STKN/(ALPHA+STKN))**2

#COLLECTION EFFICIENCY BY INTERCEPTION
EIN=0.0 # in Bare surface there is no interception

#DRY DEPOSITION VELOCITY

RB1=(USTAR1*(SCHD**(-GAMMA2)+10**(-3/STKN1)))**(-1)
RB2=(USTAR2*(SCHD**(-GAMMA2)+10**(-3/STKN2)))**(-1)
RB3=(USTAR3*(SCHD**(-GAMMA2)+10**(-3/STKN3)))**(-1)
RB4=(USTAR4*(SCHD**(-GAMMA2)+10**(-3/STKN4)))**(-1)
RB5=(USTAR5*(SCHD**(-GAMMA2)+10**(-3/STKN5)))**(-1)

VDDP=VTERM   #gravitational settling
VDDP1=VDDP+1/(RA1+RB1+RA1*RB1*VTERM)
VDDP2=VDDP+1/(RA2+RB2+RA2*RB2*VTERM)
VDDP3=VDDP+1/(RA3+RB3+RA3*RB3*VTERM)
VDDP4=VDDP+1/(RA4+RB4+RA4*RB4*VTERM)
VDDP5=VDDP+1/(RA5+RB5+RA5*RB5*VTERM)

plot(PRADI*2*1e6,VDDP1,col="blue",type = "l",lty=2,ylim=c(1e-5,2e-1), xlim=c(0.1,30),log="xy")
lines(PRADI*2*1e6,VDDP2, col="red",lty=2)
lines(PRADI*2*1e6,VDDP3, col="green",lty=2)
lines(PRADI*2*1e6,VDDP4, col="purple",lty=2)
lines(PRADI*2*1e6,VDDP5, col="grey",lty=2)
points(PRADI*2*1e6,VTERM, col="blue",lty=2)
