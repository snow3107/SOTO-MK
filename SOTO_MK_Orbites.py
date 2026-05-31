import numpy as np
import SOTO_MK_Sys_Coordonnees as sysco

class Orbite() :
    def __init__(self, e, h, i, Omega, omega):
        self.e = np.abs(e)      #   [1]           Excentricité
        self.h = h              #   [m²/s]        Moment cinétique spécifique
        self.i = i              #   [rad]         Inclinaison
        self.Omega = Omega      #   [rad]         Ascention droite du noeud ascendant
        self.omega = omega      #   [rad]         Argument du périgée

    def copie(self) :
        return Orbite(self.e, self.h, self.i, self.Omega, self.omega)

    def Est_Circulaire(self, tol=0.0) :
        return np.abs(self.e) <= tol
    
    def Est_Elliptique_strict(self, tol=0.0) :
        return self.e < 1 and not self.Est_Circulaire(tol=tol)
    
    def Est_Parabolique(self, tol=0.0) :
        return np.abs(self.e - 1) <= tol
    
    def Est_Hyperbolique(self) :
        return self.e > 1
    
    def Est_Periodique(self, tol=0.0) :
        return self.Est_Circulaire(tol=tol) or self.Est_Elliptique_strict(tol=tol)

    def completer(self, mu):
        e = self.e
        h = self.h

        # Demi grand-axe : (< 0 si e > 1)
        a = h*h/(mu*(1 - e*e))

        # Rayon périapsis (toujours défini si e >= 0)
        r_p = a * (1 - e)

        # Rayon apoapsis
        if e < 1:
            # cas elliptique :
            r_a = a * (1 + e)
        else :
            # cas parabolique ou hyperbolique :
            r_a = np.inf

        # Énergie spécifique
        if e < 1 :
            # cas elliptique :
            E_sp = -mu / (2 * a)
        elif e == 1 :
            # cas parabolique :
            E_sp = 0.0
        else :
            # cas hyperbolique :
            E_sp = -mu / (2 * a)  # a < 0 en hyperbolique -> énergie positive

        # Période orbitale
        if e < 1 :
            # cas elliptique :
            t_periode = 2 * np.pi * np.sqrt(a*a*a / mu)
        else:
            # cas parabolique ou hyperbolique :
            t_periode = np.inf  # pas de période pour e >= 1

        return {
            'e' :self.e,            #   [1]             Excentricité
            'h' : self.h,           #   [m²/s]          Moment cinétique
            'i' : self.i,           #   [rad]           Inclinaison
            'Omega' : self.Omega,   #   [rad]           Ascention droite du noeud ascendant
            'omega' : self.omega,   #   [rad]           Argument du périgée
            'a' : a,                #   [m]             Demi-grand-axe
            'r_a' : r_a,            #   [m]             Rayon apoapsis
            'r_p' : r_p,            #   [m]             Rayon périapsis (toujours défini si e >= 0)
            'E_sp' : E_sp,          #   [J/kg]          Enérgie spécifique
            't_periode' : t_periode #   [s]             Demi-grand-axe
        }

    def Positionner(self, nu, delta, mu):
        e = self.e
        h = self.h
        r = h*h/(1 + e*np.cos(nu))/mu
        x, y, z = sysco.Pos_Spherique_vers_Descartes(r, nu, delta)
        return {
            'r' : r,
            'theta' : nu,
            'delta' : delta,
            'x' : x,
            'y' : y,
            'z' : z
        }