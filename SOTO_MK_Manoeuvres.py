import numpy as np
from SOTO_MK_Etats import Etat_Astro
import SOTO_MK_Propagation as prop
import SOTO_MK_Sys_Coordonnees as sysco


class Manoeuvre():
    def __init__(self, dv_rad, dv_prog, dv_norm) :
        self.dv_rad = dv_rad    # [m/s]     Coût relatif de la manoeuvre dans le sens radial
        self.dv_prog = dv_prog  # [m/s]     Coût relatif de la manoeuvre dans le sens prograde
        self.dv_norm = dv_norm  # [m/s]     Coût relatif de la manoeuvre dans le sens normal
        # Coût total de la manoeuvre (en m/s) :
        self.dv_tot = np.sqrt(dv_rad*dv_rad + dv_prog*dv_prog + dv_norm*dv_norm)
    
    def __repr__(self):
        return f"{np.array([self.dv_rad, self.dv_prog, self.dv_norm])}"
    
    def Manoeuvre_nulle() :
        return Manoeuvre(0.0, 0.0, 0.0)
    
    def Est_Nulle(self, tol=1e-12) :
        return self.dv_tot < tol

    def Appliquer(self, etat_astro, mu, t_m):

        # Propagation jusqu'à t_m
        etat_m = prop.Predire_Etat(etat_astro, mu, t_m) if t_m != 0 else etat_astro.copie()

        if self.Est_Nulle() :
            return etat_m

        # Base locale (RTN)
        r = np.array([etat_m.x, etat_m.y, etat_m.z])
        v = np.array([etat_m.vx, etat_m.vy, etat_m.vz])

        r_hat = r / np.linalg.norm(r)
        h = np.cross(r, v)
        h_hat = h / np.linalg.norm(h)
        # t_hat = np.cross(h_hat, r_hat)  # prograde
        v_norm = np.linalg.norm(v)
        t_hat = v / v_norm

        # Construction du Δv inertiel
        dv_vec = (
            self.dv_rad * r_hat +
            self.dv_prog * t_hat +
            self.dv_norm * h_hat
        )

        # Application
        v_new = v + dv_vec

        return Etat_Astro.Etat_av_Descartes(
            r[0], r[1], r[2],
            v_new[0], v_new[1], v_new[2]
        )
    
    
class Manoeuvre_Inertielle:
    def __init__(self, dv_vec):
        self.dv_vec = np.array(dv_vec)  # [m/s] vecteur 3D
        # Coût total de la manoeuvre (en m/s) :
        self.dv_tot = np.linalg.norm(self.dv_vec)

    def __repr__(self):
        return f"{self.dv_vec}"

    def Est_Nulle(self, tol=1e-12):
        return self.dv_tot < tol

    def Manoeuvre_nulle():
        return Manoeuvre_Inertielle(np.array([0, 0, 0]))
    
    def Appliquer(self, etat_astro:Etat_Astro, mu, t_m):
        # Propagation jusqu'à t_m
        etat_prop = prop.Predire_Etat(etat_astro, mu, t_m)
        
        if self.Est_Nulle() :
            return etat_prop
        
        r = np.array([etat_prop.x, etat_prop.y, etat_prop.z])
        v = np.array([etat_prop.vx, etat_prop.vy, etat_prop.vz])

        # Application
        v_new = v + self.dv_vec

        return Etat_Astro.Etat_av_Descartes(
            r[0], r[1], r[2],
            v_new[0], v_new[1], v_new[2]
        )