import numpy as np
import matplotlib.pyplot as plt

# Initial conditions

L = 1.0 # physical domain scale
N = 64 # number of grid points
dx = L/N

ng = 2

ilo = ng
ihi = N + ng - 1
size = N + 2*ng

tmax = 0.5
C = .8

u = np.zeros(size,dtype=np.float64)

def init(u,ilo,ihi,init_type):

    if init_type == "tophat":
        for i in range(len(u)):
            if len(u)//3 < i and 2*len(u)//3 > i:
                u[i] = 2.0
            else:
                u[i] = 1.0

def boundary(u,ilo,ihi):
    # Neumann boundary condition
    u[0:ilo] = u[ilo]
    u[ihi+1:] = u[ihi]

def timestep(C,dx,u,ilo,ihi):
    # v = np.zeros(N+2*ng,dtype=np.float64)
    # for i in range(ilo,ihi+2):
    #     if u[i] == 0.0:
    #         pass
    #     else:
    #         v[i] = dx/abs(u[i])

    # return C*max(v)
    umax = np.max(np.abs(u[ilo:ihi+1]))

    if umax == 0:
        return 1e30

    return C*dx/umax

def slope(slope_type,u,dx,ilo,ihi,N,ng):
    s = np.zeros(N+2*ng,dtype=np.float64)

    if slope_type == "centered":
        for i in range(ilo,ihi+2):
            s[i] = .5*(u[i+1] - u[i-1])/dx

    return s

def state(u,dx,dt,s,N,ng,ilo,ihi):

    left_state = np.zeros(N+2*ng,dtype=np.float64)
    right_state = np.zeros(N+2*ng,dtype=np.float64)

    for i in range(ilo,ihi+2):

        left_state[i] = u[i-1] + .5*dx*(1-u[i-1]*(dt/dx))*s[i-1]
        right_state[i] = u[i] - .5*dx*(1+u[i]*(dt/dx))*s[i]
    
    return left_state,right_state

def Reimann(left_state,right_state,N,ng,ilo,ihi):

    shockvel = np.zeros(N+2*ng,dtype=np.float64)

    for i in range(ilo,ihi+2):
        shockvel[i] = .5*(left_state[i] + right_state[i])
    
    ushock = np.where(shockvel > 0.0,left_state,right_state)
    ushock = np.where(shockvel == 0.0, 0.0, ushock)

    urare = np.where(right_state <= 0.0,right_state,0.0)
    urare = np.where(left_state >= 0.0,left_state,urare)

    us = np.where(left_state > right_state,ushock,urare)

    return .5*us*us

def update(u,tmax,ilo,ihi,N,ng,dx,C):

    t = 0.0
    j=0
    unew = np.zeros(N+2*ng,dtype=np.float64)

    while t < tmax:
        plt.clf()
        boundary(u,ilo,ihi)

        dt = timestep(C,dx,u,ilo,ihi)

        if t + dt > tmax:
            dt = tmax - t
        
        s = slope("centered",u,dx,ilo,ihi,N,ng)

        left_state,right_state = state(u,dx,dt,s,N,ng,ilo,ihi)

        flux = Reimann(left_state,right_state,N,ng,ilo,ihi)

        unew[ilo:ihi+1] = u[ilo:ihi+1] + (dt/dx)*(flux[ilo:ihi+1] - flux[ilo+1:ihi+2])

        u[:] = unew[:]

        t += dt
        j+=1
        plt.plot(u)
        plt.title(f"iteration {j}")
        plt.xlim(5,65)
        print(f"iteration: {j}")
        plt.pause(.2)

init(u,ilo,ihi,"tophat")
plt.plot(u)
plt.show()

update(u,tmax,ilo,ihi,N,ng,dx,C)

# plt.plot(u)
plt.show()