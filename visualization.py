import matplotlib
# from reactiveMUSCL import celltoObserve

matplotlib.use("tkAgg")

import matplotlib.pyplot as plt
import numpy as np

data = np.loadtxt(f"270thCellObservation.txt")

t = data[:,0]
T = data[:,1]
H2 = data[:,2]
O2 = data[:,3]
H20 = data[:,4]
OH = data[:,5] # -> CN
H = data[:,6]  # -> CH4
O = data[:,7]  # -> HCN
# NH2 = data[:,8]

figure,axes = plt.subplots(nrows=2,ncols=1)

plt.subplot(211)

plt.plot(t,T,label="Temperature")
plt.ylabel("T(K)")
plt.grid(True)
plt.legend()

plt.subplot(212)

# plt.plot(t,H2,"k",label="N2") # CO2
# plt.plot(t,O2,"r",label="CH4") # O2
# plt.plot(t,H20,"g",label="H2") # H2O
# plt.plot(t,OH,"b",label="HCN") # For Observation Cell iteration -> CN # NH3
plt.plot(t,H,"m",label="H2O") # -> CH4
# plt.plot(t,O,"c",label="C2H6") # -> HCN # N2
# plt.plot(t,O,"y",label="NH2") # -> NH2

plt.ylabel("Mass Fraction")
plt.xlabel("time")
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()