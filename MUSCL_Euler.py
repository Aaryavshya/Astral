import numpy as np
import matplotlib.pyplot as plt

# --- Parameters ---

CFL = .4 # Courant number
gamma = 1.4 # Ratio of Specific heats
ncell = 400 # Number of cells
nx = ncell+1 # number of interfaces
xin = 0.0
xf = 1.0
dx = (xf-xin)/nx
R = 287 # J/kgK

x = np.linspace(xin+.5*dx,xf,nx)
# --- Declarations ---

r0 = np.zeros(nx)
p0 = np.zeros(nx)
u0 = np.zeros(nx)

# --- Initialization: Sod Shock ---

halfcell = int(ncell/2)

r0[:halfcell] = 1.0 ; r0[halfcell:] = .125
p0[:halfcell] = 1.0 ; p0[halfcell:] = .1
u0[:halfcell] = 0.0 ; u0[halfcell:] = 0.0
tEnd = .2

# --- Variables ---

E0 = p0/(r0*(gamma-1.0))+.5*u0**2
a0 = np.sqrt(p0*gamma/r0)
T0 = p0/(r0*R)
dt = CFL*dx/np.max(np.abs(u0)+a0) # Timestep based on the largest eigenvalue of the system

q = np.array([r0,u0*r0,r0*E0])

def primitive(q):

     r = q[0]
     u = q[1]/r
     E = q[2]/r

     p = (gamma-1.)*r*(E-.5*u**2)

     return r,u,p

def fflux(q,gamma):

    q0 = q.copy()

    r = q0[0]
    u = q0[1]/r
    E = q0[2]/r
    p = (gamma-1.)*r*(E-.5*u**2)

    F0 = np.array(u*r)
    F1 = np.array(r*u**2+p)
    F2 = np.array((r*E+p)*u)

    flux = np.array([F0,F1,F2])

    return flux

def lim(r):

    beta = 1.0

    limr = np.maximum(0,np.maximum(np.minimum(beta*r,1),np.minimum(r,beta)))

    return limr # Superbee limiter

def roeflux(qR,qL,gamma):
     
    rL,uL,pL = primitive(qL)
    hL = (gamma/(gamma-1.))*pL/rL+.5*uL**2

    rR,uR,pR = primitive(qR)
    hR = (gamma/(gamma-1.))*pR/rR+.5*uR**2

    # Roe's Averages
    R = np.sqrt(rR/rL)
    rm = R*rL
    um = (R*uR+uL)/(R+1)
    hm = (R*hR+hL)/(R+1)
    am = np.sqrt((gamma-1.0)*(hm-.5*um*um))

    # Auxiliary variables
    alpha1 = (gamma-1.0)*um*um/(2.*am*am)
    alpha2 = (gamma-1.0)/(am*am)

    wdif = qR-qL

    Pinv = np.array([[.5*(alpha1+um/am),-.5*(alpha2*um+1/am),alpha2/2.],
                    [1-alpha1, alpha2*um, -alpha2],
                    [.5*(alpha1-um/am),-.5*(alpha2*um-1/am),alpha2/2]])
        
    P = np.array([[1.0,1.0,1.0],
                  [um-am,um,um+am],
                  [hm-um*am,.5*um*um,hm+am*um]])
        
    lamb = np.array([[np.abs(um-am),0.0,0.0],
                    [0.0,np.abs(um),0.0],
                    [0.0,0.0,np.abs(um+am)]])
    
    A = np.dot(P,lamb)
    A = np.dot(A,Pinv)

    Phi = np.dot(A,wdif)

    Fl = fflux(qL,gamma)
    Fr = fflux(qR,gamma)

    Phi = .5*(Fl+Fr)-.5*Phi

    return Phi

def musclflux(q,gamma,nx):

    dqL = np.zeros((3,nx-1)); dqR = np.zeros((3,nx-1))
    qL = np.zeros((3,nx-1)) ; qR = np.zeros((3,nx-1))

    for i in range(0,3):
        for j in range(1,nx-2): # For all internal faces -> important point

            num = (q[i,j] - q[i,j-1])
            den = (q[i,j+1] - q[i,j])

            if (abs(num) < 1E-8) : num = 0; den=1.
            elif (num > 1E-8 and abs(den) < 1E-8) : num = 1. ; den = 1.
            elif (num < -1E-8 and abs(den) < 1E-8) : num = -1. ; den = 1.

            dqL[i,j] = lim(num/den)

            num = (q[i,j+1] - q[i,j])
            den = (q[i,j+2] - q[i,j+1])

            if (abs(num) < 1E-8) : num = 0; den=1.
            elif (num > 1E-8 and abs(den) < 1E-8) : num = 1. ; den = 1.
            elif (num < -1E-8 and abs(den) < 1E-8) : num = -1. ; den = 1.

            dqR[i,j] = lim(num/den)
        
    for j in range(1,nx-2): # All the internal faces

        qL[:,j] = q[:,j] + .5*dqL[:,j]*(q[:,j+1]-q[:,j])
        qR[:,j] = q[:,j+1] - .5*dqR[:,j]*(q[:,j+2]-q[:,j+1])

    qR[:,0] = q[:,1]-.5*dqR[:,1]*(q[:,1+2]-q[:,1+1])
    qL[:,0] = qR[:,0]

    qL[:,nx-2] = q[:,nx-2]-.5*dqL[:,nx-2]*(q[:,nx-1]-q[:,nx-2])
    qR[:,nx-2] = qL[:,nx-2]

    Phi = np.zeros((3,nx-1))
    for i in range(0,nx-1):
        Phi[:,i] = roeflux(qR[:,i],qL[:,i],gamma)
    
    dF = Phi[:,1:-1]-Phi[:,0:-2]

    return dF


# --- Main Loop ---

t = 0.0
it = 0
a = a0
T = T0

while t < tEnd:

    q0 = q.copy()
    dF = musclflux(q0,gamma,nx)

    q[:,1:-2] = q0[:,1:-2]-dt/dx*dF
    q[:,0] = q0[:,0] 
    q[:,-1] = q[:,-1] # Dirichlet Boundary Conditions

    rho = q[0]
    u = q[1]/rho
    E = q[2]/rho
    p = (gamma-1.0)*rho*(E-.5*u**2)
    a = np.sqrt(gamma*p/rho)
    T = p/(rho*R) 

    dt = CFL*dx/np.max(np.abs(u)+a)

    t += dt
    it += 1

    if it%40 == 0.0:

        fig,axes = plt.subplots(nrows=5, ncols=1)
        plt.subplot(5, 1, 1)
        #plt.title('MUSCL scheme')
        plt.plot(x, rho, 'k-')
        plt.ylabel('$rho$',fontsize=16)
        plt.tick_params(axis='x',bottom=False,labelbottom=False)
        plt.grid(True)

        plt.subplot(5, 1, 2)
        plt.plot(x, u, 'r-')
        plt.ylabel('$U$',fontsize=16)
        plt.tick_params(axis='x',bottom=False,labelbottom=False)
        plt.grid(True)

        plt.subplot(5, 1, 3)
        plt.plot(x, p, 'b-')
        plt.ylabel('$p$',fontsize=16)
        plt.tick_params(axis='x',bottom=False,labelbottom=False)
        plt.grid(True)

        plt.subplot(5, 1, 4)
        plt.plot(x, T, 'y-')
        plt.ylabel('$T$',fontsize=16)
        plt.tick_params(axis='x',bottom=False,labelbottom=False)
        plt.grid(True)
    
        plt.subplot(5, 1, 5)
        plt.plot(x, E, 'g-')
        plt.ylabel('$E$',fontsize=16)
        plt.grid(True)
        plt.xlim(xin,xf)
        plt.xlabel('x',fontsize=16)
        plt.subplots_adjust(left=0.2)
        plt.subplots_adjust(bottom=0.15)
        plt.subplots_adjust(top=0.95)
        plt.show()
