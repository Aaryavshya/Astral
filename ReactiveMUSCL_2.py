import numpy as np
import matplotlib.pyplot as plt
import cantera as ct
from shockInit import Shock

# --- PARAMETERS ---

CFL = .4
ncell = 400 # number of cells
nx = ncell + 1 # number of interfaces

ng = 2
nt = ncell + 2*ng

xin = 0.0
xf = 1.0
dx = (xf-xin)/ncell

x = np.linspace(xin+.5*dx,xf-.5*dx,ncell) # mesh

# --- DECLARATIONS ---

# Transport declarations
r0 = np.zeros(nt)
u0 = np.zeros(nt)
p0 = np.zeros(nt)

# Chemical declarations
gas = ct.Solution("gri30.yaml")

Ns = gas.n_species # the number of species

species = {}

for k, name in enumerate(gas.species_names):
    species[name] =  k # maps the names to the respective index number in the data base for easier access

Yc = np.zeros((Ns,nt)) # we have Ns species that are to modelled at nx interfaces

# --- INITIALIZATION ---
# Defining the ambient gas mixture to be observed - Layer 1

Yc[species["N2"],:] = .94 # For all the cells declare that the mass fraction of N2 is .79
Yc[species["CH4"],:] = .05 # For all the cells declare that the mass fraction of O2 is .21
Yc[species["H2"],:] = .01

# --- Observation Cell ---
# Defining the gas mixture to be observed - Layer 2
Yc[species["H2"],240:] = .05 
Yc[species["N2"],240:] = .40
Yc[species["HCN"],240:] = .15
Yc[species["CO2"],240:] = 0.05
Yc[species["C2H6"],240:] = 0.10
Yc[species["CO"],240:] = 0.15
# Shock Conditions

# gas.Y = "H2: .66, O2: .34" # Cantera Mass fraction set
gas.Y = "H2: .01, N2: .94, CH4: .05" # Cantera Mass fraction set

shock = Shock(gas=gas,species=species) # Initial Shock parameters calculated

state = shock.solve_for_target_temperature(ct.one_atm,300.0,gas.Y,3200.0,1.01,10,1e-4,100)

halfcell = int(ncell/2)+ng

gas.TPY = 300.0,ct.one_atm,gas.Y

# --- Cell Reactor Initialization ---

r0[ng:halfcell] = state["rho2"] ; r0[halfcell:ng+ncell] = gas.density
u0[ng:halfcell] = state["u2"] ; u0[halfcell:ng+ncell] = 0.0
p0[ng:halfcell] = state["P2"]; p0[halfcell:ng+ncell] = gas.P
tEnd = 2e-4

# --- RECONSTRUCT THERMODYNAMIC STATE ---

gamma = np.zeros(nt) # Ratio of specific heats
a0 = np.zeros(nt) # speed of sound
e0 = np.zeros(nt) # internal energy
T0 = np.zeros(nt) # Temperature
h0 = np.zeros(nt)

# Layer 1 Array Initialization
for i in range(ng,240):
    Y0 = np.array(Yc[:,i])
    gas.DPY = r0[i],p0[i],Y0

    gamma[i] = gas.cp_mass/gas.cv_mass
    a0[i] = gas.sound_speed
    T0[i] = gas.T
    e0[i] = gas.int_energy_mass
    h0[i] = gas.enthalpy_mass

# Layer 2 Array Initialization
for i in range(240,nt-ng):
    Y0 = np.array(Yc[:,i])
    gas.TPY = 300.0,p0[i],Y0

    r0[i] = gas.density
    gamma[i] = gas.cp_mass/gas.cv_mass
    a0[i] = gas.sound_speed
    T0[i] = gas.T
    e0[i] = gas.int_energy_mass
    h0[i] = gas.enthalpy_mass

dt = CFL*dx/np.max(np.abs(u0)+a0)

E0 = e0+.5*u0*u0

file = open("InitialYfraction.txt","w")

# Dictionary of species written
for k,index in enumerate(Yc):

    file.write(f"{k}: {index}\n")

file.write("\n#---#\n")

for k,index in enumerate(gas.species_names):

    file.write(f"{k}: {index}\n")

file.close()

# --- Primitive Vector ---

q = np.zeros((3+Ns,nt))

q[0] = r0   # DENSITY CONSERVATION
q[1] = r0*u0 # MOMENTUM CONSERVATION
q[2] = r0*E0 # TOTAL ENERGY CONSERVATION

for i in range(Ns):
    q[i+3] = r0*Yc[i] # CONSERVATION OF MASS OF TOTAL SPECIES/ATOMS

# --- FUNCTIONS ---

def decodeState(q_state): # Extracting the primitive variables

    rho = q_state[0]
    u = q_state[1]/rho
    E = q_state[2]/rho
    e = E - .5*u*u
    Y = q_state[3:]/rho

    # print(f"rho {rho} <> u {u} <> E {E} <> e {e} <> Y {Y}")

    return rho,u,E,e,Y

def evaluate_thermo(Y,gas,e,rho): # Extracting/Calculating Thermodynamic Variables

    # P = np.zeros(nx)
    # T = np.zeros(nx)
    # G = np.zeros(nx)
    # A = np.zeros(nx)
    # H = np.zeros(nx)
    gas.UVY = e,1/rho,Y

    P = gas.P
    T = gas.T
    G = gas.cp_mass/gas.cv_mass
    A = gas.sound_speed
    H = gas.enthalpy_mass

    # print(f"P {P} <> T {T} <> G {G} <> A {A} <> H {H}")

    thermo = {"P":P,"T":T,"gamma":G,"a":A,"h":H}

    return thermo

def fflux(q_state): # Calculating the Flux vector of Primitive Variables

    q0_state = q_state.copy()

    rho,u,E,e,Y = decodeState(q0_state)
    thermo = evaluate_thermo(Y,gas,e,rho)

    flux = np.zeros_like(q_state)

    F0 = np.array(rho*u)
    F1 = np.array(rho*u*u + thermo["P"])
    F2 = np.array((rho*E+thermo["P"])*u)

    flux[0] = F0
    flux[1] = F1
    flux[2] = F2

    for i in range(Ns):
        flux[3+i] = rho*u*Y[i]
    
    return flux

def lim(r): # update limiter for numerical stability

    beta = 1.0

    limr = np.maximum(0,np.maximum(np.minimum(beta*r,1),np.minimum(r,beta)))

    return limr # Superbee limiter

def muscl_const(q,Ns,nt,ng): # MUSCL reconstruction scheme

    dqL = np.zeros((3+Ns,nt-1)); dqR = np.zeros((3+Ns,nt-1))
    qL = np.zeros((3+Ns,nt-1)) ; qR = np.zeros((3+Ns,nt-1))

    for i in range(0,3+Ns):
        for j in range(ng-1,nt-ng-1): # For all internal faces -> important point

            num = (q[i,j] - q[i,j-1]) # Numerator
            den = (q[i,j+1] - q[i,j]) # Denominator

            if (abs(num) < 1E-8) : num = 0; den=1.
            elif (num > 1E-8 and abs(den) < 1E-8) : num = 1. ; den = 1.
            elif (num < -1E-8 and abs(den) < 1E-8) : num = -1. ; den = 1.

            dqL[i,j] = lim(num/den) # Left Slope

            num = (q[i,j+1] - q[i,j]) # Numerator
            den = (q[i,j+2] - q[i,j+1]) # Denominator
 
            if (abs(num) < 1E-8) : num = 0; den=1.
            elif (num > 1E-8 and abs(den) < 1E-8) : num = 1. ; den = 1.
            elif (num < -1E-8 and abs(den) < 1E-8) : num = -1. ; den = 1.

            dqR[i,j] = lim(num/den) # Right Slope
        
    for j in range(ng-1,nt-ng-1): # All the internal faces

        qL[:,j] = q[:,j] + .5*dqL[:,j]*(q[:,j+1]-q[:,j]) # Left Reconstruction
        qR[:,j] = q[:,j+1] - .5*dqR[:,j]*(q[:,j+2]-q[:,j+1]) # Right Reconstruction

    return qL,qR

def HLL_flux(qL,qR): # HLL FLux: Rarefaction and Shock only 

    rhoL,uL,EL,eL,YL=decodeState(qL)
    rhoR,uR,ER,eR,YR=decodeState(qR)

    thermoL = evaluate_thermo(YL,gas,eL,rhoL)
    thermoR = evaluate_thermo(YR,gas,eR,rhoR)

    FL = fflux(qL)
    FR = fflux(qR)

    SL = np.minimum(uL - thermoL["a"],uR - thermoR["a"])
    SR = np.maximum(uL + thermoL["a"],uR + thermoR["a"])

    if SL >= 0:
        return FL # Left Flux
    elif SR <= 0:
        return FR # Right Flux
    else:
        FHLL = (SR*FL - SL*FR + SL*SR*(qR - qL))/(SR-SL) # Middle Flux
        return FHLL

def HLLC_flux(qL, qR):# HLLC Flux: Rarefaction, contact discontinuity and shock

    rhoL, uL, EL, eL, YL = decodeState(qL)
    rhoR, uR, ER, eR, YR = decodeState(qR)

    thermoL = evaluate_thermo(YL, gas, eL, rhoL)
    thermoR = evaluate_thermo(YR, gas, eR, rhoR)

    PL, aL = thermoL["P"], thermoL["a"]
    PR, aR = thermoR["P"], thermoR["a"]

    FL = fflux(qL)
    FR = fflux(qR)

    SL = min(uL - aL, uR - aR)
    SR = max(uL + aL, uR + aR)

    if SL >= 0:
        return FL
    if SR <= 0:
        return FR

    # contact (middle) wave speed
    denom = rhoL*(SL - uL) - rhoR*(SR - uR)
    Sstar = (PR - PL + rhoL*uL*(SL - uL) - rhoR*uR*(SR - uR)) / denom

    if Sstar >= 0:
        rhoK, uK, EK, YK, PK, SK, UK, FK = rhoL, uL, EL, YL, PL, SL, qL, FL
    else:
        rhoK, uK, EK, YK, PK, SK, UK, FK = rhoR, uR, ER, YR, PR, SR, qR, FR

    coeff = rhoK * (SK - uK) / (SK - Sstar)

    Ustar = np.zeros_like(UK)
    Ustar[0] = coeff
    Ustar[1] = coeff * Sstar
    Ustar[2] = coeff * (EK + (Sstar - uK) * (Sstar + PK/(rhoK*(SK - uK))))
    Ustar[3:] = coeff * YK

    return FK + SK * (Ustar - UK) # HLLC Flux

def compute_flux(qL,qR,nt,ng):

    Phi = np.zeros_like(qL)

    for i in range(ng-1,nt-ng-1):
        Phi[:,i] = HLLC_flux(qL[:,i],qR[:,i])
    
    return Phi

def boundary(q): # Transmissive Boundary Conditions

    q[:,0] = q[:,2]
    q[:,1] = q[:,2]

    q[:,-1] = q[:,-3]
    q[:,-2] = q[:,-3]

    return q

analysis = open("ChemAnalysis.txt","w")

def chemistryStep(q,dt):

    for i in range(ng,nt-ng):

        rho,u,E,e,Y = decodeState(q[:,i])
        
        gas.UVY = e,1.0/rho,Y # New Thermodynamic State

        # Reaction at the particular timestep across domain
        reactor = ct.IdealGasReactor(gas,clone=False)
        network = ct.ReactorNet([reactor])

        network.advance(dt)

        gas_new = reactor.phase

        Ynew = gas_new.Y
        enew = gas_new.int_energy_mass

        Enew = enew + .5*u*u

        if i == 270:
            rop = gas_new.net_rates_of_progress
            analysis.write(f"{220} <|> {gas_new.reaction_equations()[220]} <|> RoR: {rop[220]}\n")

        # Vector Update
        q[2,i] = rho*Enew

        for k in range(Ns):
            q[3+k,i] = rho*Ynew[k]
    
    return q 

# --- MAIN LOOP --- 
t = 0
it = 0
q = boundary(q)

celltoObserve = 270 # Euler Frame of observation of a fixed cell

elist = []
masslist = []
momentumlist = []

f = open("Data.txt","w") # buffer file in case we would like to see a diagnostic print or write some independent output.
g = open(f"{celltoObserve}thCellObservation.txt","w")

while t < tEnd:

    # Transport operator

    q = boundary(q)

    qL, qR = muscl_const(q,Ns,nt,ng)

    Phi = compute_flux(qL,qR,nt,ng)

    dF = Phi[:,ng:nt-ng] - Phi[:,ng-1:nt-ng-1]

    q[:,ng:nt-ng] -= (dt/dx)*dF

    # Chemical Operator
    analysis.write(f"time {t}\n")
    q = chemistryStep(q,dt)
    analysis.write("\n")
    q = boundary(q)

    # State Record
    for i in range(ng,nt-ng):

        qs = q[:,i]

        rho,u,E,e,Y = decodeState(qs)
        thermo = evaluate_thermo(Y,gas,e,rho)

        r0[i] = rho
        u0[i] = u
        E0[i] = E
        e0[i] = e
        Yc[:,i] = Y
        
        p0[i] = thermo["P"] 
        T0[i] = thermo["T"]
        gamma[i] = thermo["gamma"]
        a0[i] = thermo["a"]
        h0[i] = thermo["h"]
    
    dt = CFL*dx/np.max(np.abs(u0[ng:nt-ng])+a0[ng:nt-ng])

    # Conservation Check
    mass = np.sum(q[0, ng:nt-ng]) * dx
    momentum = np.sum(q[1, ng:nt-ng]) * dx
    energy = np.sum(q[2, ng:nt-ng]) * dx

    masslist.append(mass)
    momentumlist.append(momentum)
    elist.append(energy)

    if it%1 == 0: # By default 1 -> can be coarse grained
        rho,u,E,e,Y = decodeState(q[:,celltoObserve])

        thermo = evaluate_thermo(Y, gas, e, rho)

        # Write sequence: H2, O2, H2O, OH, H, O <> Default
        # Write sequence: H2, O2, H2O, CN, CH4, HCN -> changed -> H2 O2 H2O NH3 N2 H
        # Species to monitor
        # g.write(f"{t}\t{thermo["T"]}\t{Y[species["H2"]]}\t{Y[species["O2"]]}\t{Y[species["H2O"]]}\t{Y[species["NH3"]]}\t{Y[species["N2"]]}\t{Y[species["H"]]}\t\n")
        g.write(f"{t}\t{thermo["T"]}\t{Y[species["N2"]]}\t{Y[species["CH4"]]}\t{Y[species["H2"]]}\t{Y[species["HCN"]]}\t{Y[species["H2O"]]}\t{Y[species["C2H6"]]}\t\n")

    if it%25 == 0:
        print(f"iteration {it} | time {t}")

    it+=1 
    t += dt

f.close()
g.close()
analysis.close()

def plotting(): # Comprehensive plot of all thermodynamic quantities across domain at the end

    figure, axes = plt.subplots(nrows=3,ncols=3)

    plt.subplot(3,3,1)
    plt.plot(x,r0[ng:nt-ng],"b",label="density")
    plt.xlabel("x")
    plt.grid(True)
    plt.legend()

    plt.subplot(3,3,2)
    plt.plot(x,u0[ng:nt-ng],"g",label="Velocity")
    plt.xlabel("x")
    plt.grid(True)
    plt.legend()

    plt.subplot(3,3,3)
    plt.plot(x,p0[ng:nt-ng],"r",label="C")
    plt.xlabel("x")
    plt.grid(True)
    plt.legend()

    plt.subplot(3,3,4)
    plt.plot(x,T0[ng:nt-ng],"c",label="Temp")
    plt.xlabel("x")
    plt.grid(True)
    plt.legend()

    plt.subplot(3,3,5)
    plt.plot(x,h0[ng:nt-ng],"m",label="Enthalpy")
    plt.xlabel("x")
    plt.grid(True)
    plt.legend()

    plt.subplot(3,3,6)
    plt.plot(x,e0[ng:nt-ng],"k",label="Internal E")
    plt.xlabel("x")
    plt.grid(True)
    plt.legend()

    plt.subplot(3,3,7)
    plt.plot(x,E0[ng:nt-ng],"y",label="Total E")
    plt.xlabel("x")
    plt.grid(True)
    plt.legend()

    plt.subplot(3,3,8)
    plt.plot(x,gamma[ng:nt-ng],"skyblue",label="gamma")
    plt.xlabel("x")
    plt.grid(True)
    plt.legend()

    plt.subplot(3,3,9)
    plt.plot(x,Yc[species["OH"],ng:nt-ng],label="OH")
    plt.plot(x,Yc[species["H2O"],ng:nt-ng],label="H2O")
    plt.plot(x,Yc[species["H2"],ng:nt-ng],label="H2")
    plt.plot(x,Yc[species["NH3"],ng:nt-ng],label="NH3")
    plt.plot(x,Yc[species["N2"],ng:nt-ng],label="N2")
    plt.xlabel("x")
    plt.ylabel("Mass Fraction")
    plt.grid(True)

    plt.legend()
    plt.tight_layout()
    plt.show()

plotting()