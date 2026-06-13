import numpy as np
import matplotlib.pyplot as plt
from SOTO_MK_Etats import Etat_Astro
from SOTO_MK_Orbites import Orbite
from SOTO_MK_Manoeuvres import Manoeuvre, Manoeuvre_Inertielle
from SOTO_MK_Solveur import Solveur, meilleur_final
from SOTO_MK_Extension_Sol import systeme_sol
import SOTO_MK_Propagation as prop
import SOTO_MK_Transferts as transf
import datetime as dt

# Soleil
Soleil = systeme_sol.ref

# Terre
Terre = systeme_sol.objets_astro['Terre']
orb_terre = prop.Orbite_av_Etat(Terre.etat, Soleil.mu)
infos_terre = orb_terre.completer(Soleil.mu)

# Mars
Mars = systeme_sol.objets_astro['Mars']
orb_mars = prop.Orbite_av_Etat(Mars.etat, Soleil.mu)
infos_mars = orb_mars.completer(Soleil.mu)

# Données à afficher
print(f"Inclinaison Terre : {360*infos_terre['i']/2/np.pi}°\nInclinaison Mars : {360*infos_mars['i']/2/np.pi}°")

# Planning Optimisé
options = {
    "cible_fixe" :      False,
    "synchroniser" :    True,
    "t_max" :           3.5*3.154e7,
    "dv_max" :          12000,
    "nvals" :           20,
    "mu_pen" :          1e1,
    "BIG" :             1e40,
    "r_tol" :           1e-6,
    "v_tol" :           1e-6,
    "dt_tol" :          1e-8,
    "eps" :             1.0,
    "popsize" :         500,
    "max_iter" :        10,
    "sigma0" :          1.0
}

# # PLANNING MANUEL
# manoeuvres_RTN = [Manoeuvre(0.0, 3000, 0.0), Manoeuvre(0.0, 2500, 0.0)]
# planning_opt = np.array([0.5*3.154e7, 3.154e7])


# # PLANNING OPTIMAL
dv_tot, manoeuvres_RTN, planning_opt, t_tot, manoeuvres_opt, cout = Solveur(2, Terre.etat, Mars.etat, Soleil.mu, options=options)
for m, t_m in zip(manoeuvres_RTN, planning_opt) :
    print(m, (dt.datetime.fromtimestamp(t_m + dt.datetime(2000, 1, 1, 12, 0, 0).timestamp())).strftime("%A, %B %d, %Y %I:%M:%S"))
print(f"Arrivée le : {(dt.datetime.fromtimestamp(t_tot + dt.datetime(2000, 1, 1, 12, 0, 0).timestamp())).strftime("%A, %B %d, %Y %I:%M:%S")}")

etat_final, etat_cible_final, t_tot = meilleur_final(Terre.etat, Mars.etat, manoeuvres_RTN, Soleil.mu, planning_opt, options=options)


fig, ax = transf.Afficher_Transfert(Terre.etat, manoeuvres_RTN, Soleil.mu, planning_opt, nvals=1e3, options={'figsize' : (8, 4), 'nom_ref' : 'Soleil'}, affichage=False)
_, traj_mars = prop.Predire_Trajectoire(Mars.etat, Soleil.mu, infos_mars['t_periode'])
ax.plot(traj_mars['x'], traj_mars['y'], traj_mars['z'], "--", color='red', label="Orbite de Mars")
ax.plot(etat_final.x, etat_final.y, etat_final.z, "o", color='blue', label="Position la plus proche")
ax.plot(etat_cible_final.x, etat_cible_final.y, etat_cible_final.z, "o", color='red', label="Mars à la position la plus proche")
plt.axis('equal')
plt.legend()
plt.show()

# print(transf.Segmenter(0, 10, np.array([0.3, 0.5, 6.0, 11.2]), nvals=2))

# print("\nCAS DE MARS :")
# print(prop.Predire_Etat(Mars.etat, Soleil.mu, t_tot))