import numpy as np
import cantera as ct

gas = ct.Solution("gri30.yaml")

Yc = gas.Y

species = {}
for k, name in enumerate(gas.species_names):
    species[name] = k

Yc[species["H2"]] = .66 # For all the cells declare that the mass fraction of H2 .66
Yc[species["O2"]] = .34 # For all the cells declare that the mass fraction of O2 .21

gas.Y = Yc


class Shock:

    def __init__(self, gas, species):

        self.gas = gas
        self.species = species

    def nondimensional(self, x): # Makes the quantities nondimensional

        P, T, u = x

        return np.array([
            P / self.P1,
            T / self.T1,
            u / self.a1
        ])


    def dimensional(self, xhat): # Restores the dimenssions of the quantities

        Phat, That, uhat = xhat

        return np.array([
            Phat * self.P1,
            That * self.T1,
            uhat * self.a1
        ])

    def state_guess(self): # Initial guess of state based on the guess of Mach number

        gamma = self.gamma1
        M = self.M1

        # Pressure ratio
        self.P2 = self.P1 * (
            1.0 + (2.0 * gamma / (gamma + 1.0)) * (M**2 - 1.0)
        )

        # Density ratio
        self.rho2 = self.rho1 * (
            ((gamma + 1.0) * M**2)
            / ((gamma - 1.0) * M**2 + 2.0)
        )

        # Velocity
        self.u2 = self.u1 * self.rho1 / self.rho2

        # Temperature
        self.T2 = (
            self.T1
            * (self.P2 / self.P1)
            * (self.rho1 / self.rho2)
        )

        return np.array([self.P2, self.T2, self.u2])

    def state2(self, x):

        P2, T2, u2 = x

        self.gas.TPY = T2, P2, self.Y

        rho2 = self.gas.density
        h2 = self.gas.enthalpy_mass

        return {
            "rho": self.gas.density,
            "h": self.gas.enthalpy_mass,
            "cp": self.gas.cp_mass,
            "cv": self.gas.cv_mass,
            "gamma": self.gas.cp_mass/self.gas.cv_mass,
            "a": self.gas.sound_speed,
            "e": self.gas.int_energy_mass,
        }

    def residual(self, x): # Convergence check, to see how close the states are

        x = self.dimensional(x)

        P2, T2, u2 = x

        state = self.state2(x)
        rho2, h2 = state["rho"],state["h"]

        f1 = self.rho1 * self.u1 - rho2 * u2

        f2 = (
            self.P1
            + self.rho1 * self.u1**2
            - P2
            - rho2 * u2**2
        )

        f3 = (
            self.h1
            + 0.5 * self.u1**2
            - h2
            - 0.5 * u2**2
        )

        f1 /= self.rho1 * self.u1

        f2 /= (self.P1 + self.rho1 * self.u1**2)

        f3 /= (self.h1 + 0.5 * self.u1**2)

        return np.array([f1, f2, f3])


    def jacobian(self, x): # Jacobian of the intermediate matrix of quantities

        eps = 1e-6

        J = np.zeros((3, 3))

        F0 = self.residual(x)

        for j in range(3):

            xp = x.copy()

            delta = eps * max(abs(x[j]), 1.0)

            xp[j] += delta

            Fp = self.residual(xp)

            J[:, j] = (Fp - F0) / delta

        return J

    def newton(self): # Newton root finding to get the best guess of state

        x = x = self.nondimensional(
            self.state_guess()
        )

        tolerance = 1e-8
        maxIter = 100

        for k in range(maxIter):

            F = self.residual(x)

            if np.linalg.norm(F, np.inf) < tolerance:

                return self.dimensional(x)

            J = self.jacobian(x)

            dx = np.linalg.solve(J, -F)

            alpha = 1.0

            while alpha > 1e-4:

                trial = x + alpha * dx

                if np.linalg.norm(self.residual(trial), np.inf) < np.linalg.norm(F, np.inf):
                    break

                alpha *= 0.5

            x += alpha * dx

        raise RuntimeError("Newton solver failed to converge.")

    def solve(self, P1, T1, Y, M1):

        self.P1 = P1
        self.T1 = T1
        self.Y = Y
        self.M1 = M1

        self.gas.TPY = T1, P1, Y

        self.rho1 = self.gas.density
        self.h1 = self.gas.enthalpy_mass
        self.gamma1 = self.gas.cp_mass / self.gas.cv_mass
        self.a1 = self.gas.sound_speed
        self.u1 = self.M1 * self.a1 

        x = self.newton()

        P2, T2, u2 = x

        state = self.state2(x)
        rho2, h2 = state["rho"],state["h"]

        return {
            "P2": P2,
            "T2": T2,
            "u2": u2,
            "rho2": rho2,
            "h2": h2,
        }
    
    def solve_for_target_temperature( # To solve for a M that helps us achieve a certain temperature
        self,
        P1,
        T1,
        Y,
        targetT,
        Mlow=1.01,
        Mhigh=10.0,
        tol=1e-3,
        maxIter=100):

        stateLow = self.solve(P1,T1,Y,Mlow)
        stateHigh = self.solve(P1,T1,Y,Mhigh)

        if targetT < stateLow["T2"]:
            raise RuntimeError("Target temperature below search interval.")

        if targetT > stateHigh["T2"]:
            raise RuntimeError("Target temperature above search interval.")

        for k in range(maxIter):

            Mmid = 0.5*(Mlow+Mhigh)

            stateMid = self.solve(
                P1,
                T1,
                Y,
                Mmid
            )

            Tmid = stateMid["T2"]

            error = Tmid-targetT

            if abs(error) < tol:

                stateMid["Mach"] = Mmid

                return stateMid

            if Tmid < targetT:

                Mlow = Mmid

            else:

                Mhigh = Mmid

        raise RuntimeError("Mach search failed.")

shock = Shock(gas, species)

state = shock.solve_for_target_temperature(ct.one_atm,300.0,Yc,3200.0,1.01,10,1e-4,100)