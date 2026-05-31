import numpy as np
import matplotlib.pyplot as plt
from tabulate import tabulate
import SOTO_MK_Sys_Coordonnees as sysco
    


class Etat_Astro() :
    def __init__(self, r, theta, delta, v_r, v_t, v_d) :
        self.r = r
        self.theta = theta
        self.delta = delta
        self.x, self.y, self.z = sysco.Pos_Spherique_vers_Descartes(r, theta, delta)
        self.vx, self.vy, self.vz = sysco.Vit_Spherique_vers_Descartes(theta, delta, v_r, v_t, v_d)
        self.v_rad = v_r
        self.v_tan = v_t
        self.v_norm = v_d
        self.v = np.sqrt(v_r*v_r + v_t*v_t + v_d*v_d)

    def __repr__(self):
        res = ""
        res += "################################\n"
        res += "### Coordonnées Cartésiennes ###\n"
        res += tabulate([[self.x, self.vx], [self.y, self.vy], [self.z, self.vz]], headers=["Position", "Vitesse"])
        res += "\n--------------------------------\n###  Coordonnées Sphériques  ###\n"
        res += tabulate([[self.r, self.v_rad], [self.theta, self.v_tan], [self.delta, self.v_norm]], headers=["Position", "Vitesse"])
        res += "\n################################\n"
        return res

    def copie(self) :
        return Etat_Astro(self.r, self.theta, self.delta, self.v_rad, self.v_tan, self.v_norm)
    
    def Etat_av_Descartes(x, y, z, vx, vy, vz) :
        r, theta, delta = sysco.Pos_Descartes_vers_Spherique(x, y, z)
        v_r, v_t, v_d = sysco.Vit_Descartes_vers_Spherique(theta, delta, vx, vy, vz)
        return Etat_Astro(r, theta, delta, v_r, v_t, v_d)
    
    def Etat_av_Orbite() :
        pass



### EXEMPLE ###
# hallay_aphelie = Etat_Astro(87845365654, 0, np.pi/3, 0, 51000, 20000)
# mu_soleil = 1.32712440042e20
# orbite_hallay = Orbite_av_Etat(hallay_aphelie, mu_soleil)
# infos_hallay = orbite_hallay.completer(mu_soleil)
# etats, res = Predire_Trajectoire(hallay_aphelie, mu_soleil, infos_hallay['t_periode'], nvals=1000)

# fig = plt.figure()
# ax = fig.add_subplot(111, projection='3d', facecolor='black')
# ax.plot(res[:, 0], res[:, 1], res[:, 2], '+-', color='cyan', label=f"Trajectoire de la comète de Hallay")

# # Tracer le corps central
# ax.scatter(0, 0, 0, color='yellow', s=100, label="Soleil")

# # Ajouter des labels et une légende
# ax.set_xlabel('X', color='white')
# ax.set_ylabel('Y', color='white')
# ax.set_zlabel('Z', color='white')
# ax.legend()

# # Configurer l'échelle des axes pour être égale
# ax.set_box_aspect([1, 1, 1])

# # Changer la couleur des labels
# ax.xaxis.label.set_color('white')
# ax.yaxis.label.set_color('white')
# ax.zaxis.label.set_color('white')
        
# ax.tick_params(axis='x', colors='white')
# ax.tick_params(axis='y', colors='white')
# ax.tick_params(axis='z', colors='white')
# plt.axis('equal')
# ax.xaxis.pane.fill = False
# ax.yaxis.pane.fill = False
# ax.zaxis.pane.fill = False
# plt.tight_layout()
# plt.show()