import cantera as ct
import matplotlib.pyplot as plt
import numpy as np

ncell = 400
ng = 2
nt = ncell + 2*ng

gas = ct.Solution("air.yaml")

print(gas.species_names)
# print(gas.reaction_equations)

Ns = gas.n_species # the number of species

species = {}

for k, name in enumerate(gas.species_names):
    species[name] =  k # maps the names to the respective index number in the data base for easier access

# gas.Y = "CN: .35, CH4: .45, H2: .12, N2: .08"
gas.Y = "H2:.30,N2:.08,NH3:.35,O2:.19,O:.10"

print(gas.Y)

gas.TPY = 300.0, ct.one_atm,gas.Y

# gas.equilibrate("TP")

l1,l2,l3,l4,l5,l6,l7 = [],[],[],[],[],[],[]



print(f"Initial Temperature: {gas.T}\nInitial Pressure: {gas.P}\ninitial  Volume: {gas.v}")

reactor = ct.IdealGasReactor(gas,clone=False)
# reactor = ct.IdealGasConstPressureReactor(gas,clone=False)
network = ct.ReactorNet([reactor])

dt = 1e-7
for i in range(10000):

    network.advance(i*dt)
    l1.append(gas.Y[species["H2"]])
    l2.append(gas.Y[species["N2"]])
    l3.append(gas.Y[species["NH3"]])
    l4.append(gas.Y[species["O2"]])
    l5.append(gas.Y[species["O"]])
    l6.append(gas.Y[species["H"]])
    l7.append(gas.Y[species["H2O"]])

print(f"Final Temperature: {gas.T}\nFinal Pressure: {gas.P}\n Final Volume: {gas.v}")

plt.plot(l1,"c",label="H2")
plt.plot(l2,"g",label="N2")
plt.plot(l3,"r",label="NH3")
plt.plot(l4,"b",label="O2")
plt.plot(l5,"k",label="O")
plt.plot(l6,"m",label="H")
plt.plot(l7,"orange",label="H2O")

plt.xlabel("time (1e-8)")
plt.ylabel("mass fraction")
plt.legend()

plt.grid(True)
plt.show()    