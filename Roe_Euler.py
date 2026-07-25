import numpy as np
import matplotlib.pyplot as plt

# --- Parameters ---

CFL = .4 # Courant number
gamma = 1.4 # Ratio of specific heats
ncell = 400 # The number of cells
nx = ncell + 1 # The number of interfaces
xin = 0.0
xf = 1.0
dx = (xf-xin)/nx # discretization

x = np.linspace(xin+.5*dx,xf,nx) # mesh

# --- initialization of primary variables ---

r0 = np.zeros(nx)
u0 = np.zeros(nx)
p0 = np.zeros(nx)

halfcell = int(ncell/2)

# --- Initialization of the values ---
r0[:halfcell] = 1.0 ; r0[halfcell:] = .125
u0[:halfcell] = 0.0 ; u0[halfcell:] = 0.0
p0[:halfcell] = 1.0 ; p0[halfcell:] = .1
tEnd = .2

R = 1 # in SI units

E0 = p0/((gamma-1.)*r0)+.5*u0**2
a0 = np.sqrt(gamma*p0/r0)
T0 = p0/(r0*R)
dt = CFL*dx/np.max(np.abs(u0)+a0)

q = np.array([r0,r0*u0,r0*E0])


def fflux(q,gamma):

    q0 = q.copy()

    r=q0[0]
    u=q0[1]/r
    E=q0[2]/r

    p = (gamma-1.)*r*(E-.5*u**2)

    F0 = np.array(r*u)
    F1 = np.array(r*u**2+p)
    F2 = np.array((r*E+p)*u)
    flux = np.array([F0,F1,F2])

    return flux

def roeflux(q,gamma,nx):

    r=q[0]
    u=q[1]/r
    E=q[2]/r
    p=(gamma-1.)*r*(E-.5*u**2)
    H=gamma/(gamma-1.)*p/r+.5*u**2

    Phi = np.zeros((3,nx-1))

    for j in range(0,nx-1):

        # Roe Averages
        R=np.sqrt(r[j+1]/r[j])
        rmoy = R*r[j]
        umoy = (R*u[j+1]+u[j])/(R+1)
        hmoy = (R*H[j+1]+H[j])/(R+1)
        amoy = np.sqrt((gamma-1.)*(hmoy-.5*umoy*umoy))

        alpha1 = (gamma-1.)*umoy*umoy/(2*amoy*amoy)
        alpha2 = (gamma-1.)/(amoy*amoy)

        wdif = q[:,j+1] - q[:,j]

        Pinv = np.array([[.5*(alpha1+umoy/amoy),-.5*(alpha2*umoy+1/amoy),alpha2/2.],
                         [1-alpha1, alpha2*umoy, -alpha2],
                         [.5*(alpha1-umoy/amoy),-.5*(alpha2*umoy-1/amoy),alpha2/2]])
        
        P = np.array([[1.0,1.0,1.0],
                      [umoy-amoy,umoy,umoy+amoy],
                      [hmoy-umoy*amoy,.5*umoy*umoy,hmoy+amoy*umoy]])
        
        lamb = np.array([[np.abs(umoy-amoy),0.0,0.0],
                         [0.0,np.abs(umoy),0.0],
                         [0.0,0.0,np.abs(umoy+amoy)]])
        
        A = np.dot(P,lamb)
        A = np.dot(A,Pinv)

        Phi[:,j] = np.dot(A,wdif)

    F = fflux(q,gamma)
    Phi = .5*(F[:,0:nx-1]+F[:,1:nx])-.5*Phi

    dF = (Phi[:,1:-1] - Phi[:,0:-2])

    return dF

t = 0.0
it = 0
a = a0
T = T0

while t < tEnd:

    q0 = q.copy()

    dF = roeflux(q0,gamma,nx)

    q[:,1:-2] = q0[:,1:-2] - dt/dx*dF
    q[:,0] = q0[:,0] ; q[:,-1] = q0[:,-1] # Dirichlit Boundary Condition

    rho = q[0]
    u = q[1]/rho
    E = q[2]/rho
    p = (gamma-1.0)*rho*(E-.5*u**2)
    a = np.sqrt(gamma*p/rho)
    T = p/(rho*R)

    dt = CFL*dx/np.max(np.abs(u)+a)

    t += dt
    it += 1

    if it%40 == 0:

        fig,axes = plt.subplots(nrows=6,ncols=1)
        plt.subplot(6,1,1)
        plt.plot(x, rho, 'k-')
        plt.ylabel('$rho$',fontsize=16)
        plt.tick_params(axis='x',bottom=False,labelbottom=False)
        plt.grid(True)

        plt.subplot(6,1, 2)
        plt.plot(x, u, 'r-')
        plt.ylabel('$U$',fontsize=16)
        plt.tick_params(axis='x',bottom=False,labelbottom=False)
        plt.grid(True)

        plt.subplot(6, 1, 3)
        plt.plot(x, p, 'b-')
        plt.ylabel('$p$',fontsize=16)
        plt.tick_params(axis='x',bottom=False,labelbottom=False)
        plt.grid(True)
    
        plt.subplot(6, 1, 4)
        plt.plot(x, E, 'g-')
        plt.ylabel('$E$',fontsize=16)
        plt.grid(True)

        plt.subplot(6, 1, 5)
        plt.plot(x, u/a, 'c-')
        plt.ylabel('$Mach$',fontsize=16)
        plt.grid(True)

        plt.subplot(6, 1, 6)
        plt.plot(x, T, 'b-')
        plt.ylabel('$T$',fontsize=16)
        plt.grid(True)
        plt.xlim(xin,xf)

        plt.xlabel('x',fontsize=16)
        plt.subplots_adjust(left=0.2)
        plt.subplots_adjust(bottom=0.15)
        plt.subplots_adjust(top=0.95)
        plt.show()

