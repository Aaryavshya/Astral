import sys
import matplotlib
matplotlib.use("tkAgg")

import matplotlib.pyplot as plt
import numpy as np

# initialization

L = 1.0
ni = 64
ng = 3
dx = L/ni

size = ni + 2*ng

ilo = ng
ihi = ni + ng - 1

u = np.zeros(size,dtype=np.float64) # very close to the value of the volume given the mesh is too dense
xc = np.zeros(size,dtype=np.float64)

d = [.1,.6,.3] # linear weights
e = 1e-6

vel = 1.0

for i in range(len(xc)):
    xc[i] = i*dx

xl = xc - .5*dx
xr = xc + .5*dx

def init(u,ilo,ihi,ng,ni,initial):
    
    if initial == "sin":
        for i in range(ilo,ihi+1):
            u[i] = np.sin(2.0*np.pi*(i-ilo)/ni)
    
    if initial == "tophat":
        for i in range(ilo,ihi+1):
            if len(u)//3 < i and 2*len(u)//3 > i:
                u[i] = 1.0
            else:
                u[i] = 0.0


def boundary(u,ilo,ihi,ng):
    for g in range(ng):
        u[ilo-1-g] = u[ihi-g]
        u[ihi+1+g] = u[ilo+g]

def reconst(u,ilo,ihi,size):

    ql0,ql1,ql2 = np.zeros(size,dtype=np.float64),np.zeros(size,dtype=np.float64),np.zeros(size,dtype=np.float64)
    qr0,qr1,qr2 = np.zeros(size,dtype=np.float64),np.zeros(size,dtype=np.float64),np.zeros(size,dtype=np.float64)

    for i in range(ilo-1,ihi+1):
        ql0[i] = (1/3)*u[i-2] - (7/6)*u[i-1] + (11/6)*u[i]
        ql1[i] = -(1/6)*u[i-1] + (5/6)*u[i] + (1/3)*u[i+1]
        ql2[i] = (1/3)*u[i] + (5/6)*u[i+1] - (1/6)*u[i+2]  
    for i in range(ilo-1,ihi+1):
        qr0[i] = (11/6)*u[i+1] - (7/6)*u[i+2] + (1/3)*u[i+3]
        qr1[i] = (1/3)*u[i] + (5/6)*u[i+1] - (1/6)*u[i+2]
        qr2[i] = -(1/6)*u[i-1] + (5/6)*u[i] + (1/3)*u[i+1]  
    
    return ql0,ql1,ql2,qr0,qr1,qr2

def beta(u,ilo,ihi,size):
    
    bl0,bl1,bl2 = np.zeros(size,dtype=np.float64),np.zeros(size,dtype=np.float64),np.zeros(size,dtype=np.float64)
    br0,br1,br2 = np.zeros(size,dtype=np.float64),np.zeros(size,dtype=np.float64),np.zeros(size,dtype=np.float64)
    
    for i in range(ilo-1,ihi+1):

        bl0[i] = (13/12)*(u[i-2]-2*u[i-1]+u[i])**2 + (1/4)*(u[i-2]-4*u[i-1]+3*u[i])**2
        bl1[i] = (13/12)*(u[i-1]-2*u[i]+u[i+1])**2 + (1/4)*(u[i-1]-u[i+1])**2
        bl2[i] = (13/12)*(u[i]-2*u[i+1]+u[i+2])**2 + (1/4)*(3*u[i]-4*u[i+1]+u[i+2])**2

    for i in range(ilo-1,ihi+1):
        
        br0[i] = (13/12)*(u[i-1] - 2*u[i] + u[i+1])**2 + (1/4)*(3*u[i-1] - 4*u[i] + u[i+1])**2
        br1[i] = (13/12)*(u[i]-2*u[i+1]+u[i+2])**2 + (1/4)*(-u[i]+u[i+1])**2
        br2[i] = (13/12)*(u[i+1]-2*u[i+2]+u[i+3])**2 + (1/4)*(u[i+1]-4*u[i+2]+3*u[i+3])**2


    return bl0,bl1,bl2,br0,br1,br2

def alpha(bl0,bl1,bl2,br0,br1,br2,d,e,size,ilo,ihi):
    al0,al1,al2 = np.zeros(size,dtype=np.float64),np.zeros(size,dtype=np.float64),np.zeros(size,dtype=np.float64)
    ar0,ar1,ar2 = np.zeros(size,dtype=np.float64),np.zeros(size,dtype=np.float64),np.zeros(size,dtype=np.float64)

    for i in range(ilo-1,ihi+1):

        al0[i] = d[0]/(e+bl0[i])**2
        al1[i] = d[1]/(e+bl1[i])**2
        al2[i] = d[2]/(e+bl2[i])**2

        ar0[i] = d[0]/(e+br0[i])**2
        ar1[i] = d[1]/(e+br1[i])**2
        ar2[i] = d[2]/(e+br2[i])**2
    
    return al0,al1,al2,ar0,ar1,ar2

def omega(al0,al1,al2,ar0,ar1,ar2,size,ilo,ihi):
    ol0,ol1,ol2 = np.zeros(size,dtype=np.float64),np.zeros(size,dtype=np.float64),np.zeros(size,dtype=np.float64)
    or0,or1,or2 = np.zeros(size,dtype=np.float64),np.zeros(size,dtype=np.float64),np.zeros(size,dtype=np.float64)

    for i in range(ilo-1,ihi+1):
        denom = al0[i] + al1[i] + al2[i]
        ol0[i] = al0[i]/denom
        ol1[i] = al1[i]/denom
        ol2[i] = al2[i]/denom
    
    for i in range(ilo-1,ihi+1):
        denom = ar0[i] + ar1[i] + ar2[i]
        ol0[i] = ar0[i]/denom
        ol1[i] = ar1[i]/denom
        ol2[i] = ar2[i]/denom
    
    return ol0,ol1,ol2,or0,or1,or2

def Reimann(ul,vel,size,ilo,ihi,dx):

    L = np.zeros(size,dtype=np.float64)
    if vel > 0.0:
        flux = vel*ul

        for i in range(ilo,ihi+1):
            L[i] = -(flux[i] - flux[i-1])/dx
    else:
        sys.exit()
    
    return L

def rhs(u,ilo,ihi,size,ng,d,e,vel,dx):

    boundary(u,ilo,ihi,ng)

    ql0,ql1,ql2,qr0,qr1,qr2 = reconst(u,ilo,ihi,size)

    bl0,bl1,bl2=beta(u,ilo,ihi,size)

    al0,al1,al2 = alpha(bl0,bl1,bl2,d,e,size,ilo,ihi)

    ol0,ol1,ol2 = omega(al0,al1,al2,size,ilo,ihi)

    plt.plot(ol0,label="ol0")
    plt.plot(ol1,label="ol1")
    plt.plot(ol2,label="ol2")

    ul = ol0*ql0 + ol1*ql1 + ol2*ql2
    # ul = .1*ql0 + .6*ql1 + .3*ql2

    L = Reimann(ul,vel,size,ilo,ihi,dx)

    return L
    

def rkstep(u,dt,ilo,ihi,size,ng,d,e,vel,dx):

    uc = u.copy()
    
    L0 = rhs(uc,ilo,ihi,size,ng,d,e,vel,dx)

    u1 = uc + dt*L0

    L1 = rhs(u1,ilo,ihi,size,ng,d,e,vel,dx)

    u2 = .75*u + .25*(u1+dt*L1)

    L2 = rhs(u2,ilo,ihi,size,ng,d,e,vel,dx)

    unew = (1./3.)*u + (2./3.)*(u2+dt*L2)

    # boundary(unew,ilo,ihi,ng)

    return unew

def update(u,ilo,ihi,ng,ni,size,d,e,vel,dx):
    
    t = 0.0
    tmax = 1.0
    C = .2

    init(u,ilo,ihi,ng,ni,"tophat")
    

    while t<tmax:
        plt.clf()
        dt = C*dx/abs(vel)

        if t + dt > tmax:
            dt = tmax - t
        
        u = rkstep(u,dt,ilo,ihi,size,ng,d,e,vel,dx)

        t += dt
        # print(f"time: {t} <> Computing ...")
        plt.plot(u)
        plt.title(f"frame t = {t}")
        plt.pause(.01)
    
    print("Computation Done.. Plotting ...")
    # plt.plot(u,"--",label="final")
    # plt.show()
    return u
        

u = update(u,ilo,ihi,ng,ni,size,d,e,vel,dx)


# Field Testing and Debugging

# plt.plot(uin,"+",label="initial")
# plt.plot(u,"-r",label="final")
# plt.legend()
plt.show()
