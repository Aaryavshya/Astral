'''
There should be certain things in the code in order for it to be a code that is complient with the requirements of being a hydrodynamics code which are stated as follows

1. Set the initial conditions
2. main evolution loop 
3. fill the boundary conditions
4. get the timestep
5. compute the interface states
6. solve the Reimann problem
7. Do the conservative update

for the second order accuracy, the finite volume method is used for the computation, which requires us to compute the volume 
values at some points that are not there on the grid that is actually initially defined.

This is the main idea of the finite volume method that we will make a volume around the grid points that we initially define 
as the physical coordinates and then we will compute the value of the desired quantity in the volume through integration in 
the volume or by the divergence theorem the flux across the faces of the bounding surface aream which forms the basis of the 
conservative update that is the last point in the update scheme in a hydrodynamics code.

So the bounding volumes should be equivalent therefore they are assumed to have their boundaries at the midpoints of the 
physical grid points, that we actually initialize.

So therefore we have the need to calculate the values of the function that we are interested in computing for at those 
constructed points, for that we use taylor series expansion, 

The update formula thus obtained has slopes for the function in those volumes required now, in the finite difference methods 
we are not concerned about how the function behaves between the points as the function values on the discretized points are 
enough to do all the relevant computations.

I think I get the gist and enough logic to write the script on my own and here goes 180716062026 
'''

import numpy as np
import matplotlib.pyplot as plt

# Set the inital conditions

N = 64 # Grid Size
L = 1.0 # Grid Length
dx = L/N # spatial discretization

u = 1.0 # advective velocity
C = .7 # CFL Number

gcell = 2 # number of ghost cells

ilo = gcell
ihi = N + gcell - 1

a = np.zeros(N+2*gcell,dtype=np.float64)
tmax = 1.0

def init(a,ilo,ihi):

    for i in range(ilo,ihi+2):
        if len(a)//3 < i and 2*len(a)//3 > i:
            a[i] = 1.0
        else:
            a[i] = 0.0

init(a,ilo,ihi)

b = a.copy()

def emparr(N,gcell):
    return np.zeros(N+2*gcell,dtype=np.float64)

def timestep(C,dx,u):
    return C*dx/u

def Boundary(a,N,gcell,ilo,ihi):
    # periodic boundary condition
    for i in range(gcell):
        a[ilo-1-i] = a[ihi-i] 
        a[ihi+1+i] = a[ilo+i] 

def minmod(a,b):

    if abs(a) > abs(b) and a*b > 0.0:
        return b
    elif abs(a) < abs(b) and a*b > 0.0:
        return a
    else:
        return 0.0 # default to Gudonov -> Essentially non oscillatory

def Slope(N,gcell,a,ilo,ihi,dx,slope_type):
    # for now we assume that the function is piecewise linear: gudonov
    slope = emparr(N,gcell)
    
    if slope_type == "centered":
        for i in range(ilo,ihi+2):
            slope[i] = .5*(a[i+1] - a[i-1])/dx
    if slope_type == "gudonov":
        for i in range(ilo,ihi+2):
            slope[i] = 0.0
    
    if slope_type == "minmod":
        for i in range(ilo,ihi+1):
            left = .5*(a[i] - a[i-1])/dx
            right = .5*(a[i+1]-a[i])/dx 
            slope[i] = minmod(left,right)
    
    # print(slope[-1])
    return slope

def state(N,gcell,ilo,ihi,dt,slope):

    left_state = emparr(N,gcell)
    right_state = emparr(N,gcell)

    for i in range(ilo,ihi+2):

        left_state[i] = a[i-1] + .5*(1-u*dt/dx)*dx*slope[i-1]
        right_state[i] = a[i] - .5*(1+u*dt/dx)*dx*slope[i]

    return left_state, right_state

def Reimann(left_state,right_state,u):

    if u > 0.0:
        return left_state
    else:
        return right_state

def update(N,gcell,a,ilo,ihi,tmax,C,u,dx,slope_type):

    t = 0.0
    anew = emparr(N,gcell)

    while t < tmax:
        
        Boundary(a,N,gcell,ilo,ihi)
        
        dt = timestep(C,dx,u)

        if t > tmax + dt:
            dt = tmax - t

        slope = Slope(N,gcell,a,ilo,ihi,dx,slope_type)

        left_state, right_state = state(N,gcell,ilo,ihi,dt,slope)

        flux = Reimann(left_state,right_state,u)

        anew[ilo:ihi+1] = a[ilo:ihi+1] + (dt/dx)*(flux[ilo:ihi+1] - flux[ilo+1:ihi+2])

        a[:] = anew[:]

        t += dt

update(N,gcell,a,ilo,ihi,tmax,C,u,dx,"gudonov")

plt.plot(b)
plt.plot(a)
plt.show()
