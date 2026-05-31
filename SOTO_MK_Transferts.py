import numpy as np
from SOTO_MK_Etats import Etat_Astro
from SOTO_MK_Manoeuvres import Manoeuvre, Manoeuvre_Inertielle
import SOTO_MK_Propagation as prop
import matplotlib.pyplot as plt

def Trajet_Transfert(etat_initial:Etat_Astro, manoeuvres, mu, planning, nvals=1e3, options={}):
    # Extraction des options
    t_ref = options.get("t_max", 10*3.154e7) # Durée de référence (pour les orbites non périodiques) - égale à 10 an par défaut

    # On ajoute une manoeuvre nulle pour le parcours
    manoeuvres_local = manoeuvres + [Manoeuvre.Manoeuvre_nulle()]
    planning_local = np.concatenate([planning, [planning[-1] + t_ref]])

    # Initialisation des positions d'orbites
    orbites = [None for _ in range(len(manoeuvres_local))]

    # Initialisation de la trajectoire réelle
    traj_x = [None for _ in range(len(manoeuvres_local))]
    traj_y = [None for _ in range(len(manoeuvres_local))]
    traj_z = [None for _ in range(len(manoeuvres_local))]

    # Initialisation des vitesses sur la trajectoire réelle
    traj_vx = [None for _ in range(len(manoeuvres_local))]
    traj_vy = [None for _ in range(len(manoeuvres_local))]
    traj_vz = [None for _ in range(len(manoeuvres_local))]

    # Initialisation des points critiques
    pts_crit = np.zeros((len(manoeuvres_local), 3))

    # Parcours du transfert
    etat = etat_initial.copie()
    t_courant = 0.0
    for i, m in enumerate(manoeuvres_local) :
        # Inscription de la position courante dans les points critiques
        pts_crit[i,:] = np.array([etat.x, etat.y, etat.z])

        # Extraction des trajectoires
        orb = prop.Orbite_av_Etat(etat, mu)
        infos_orb = orb.completer(mu)

        # Définition des durées de simulation
        if orb.Est_Periodique() :
            dt = planning_local[i] - t_courant if i < len(manoeuvres) else infos_orb['t_periode']
            t_orb = infos_orb['t_periode']
        else :
            dt = planning_local[i] - t_courant if i < len(manoeuvres) else t_ref
            t_orb = max(dt, t_ref)
        # if orb.Est_Parabolique() :
        #     print("ORBITE PARABOLIQUE")
        # elif orb.Est_Hyperbolique() :
        #     print("ORBITE HYPERBOLIQUE")
        #     print(orb.i)
        #     print(etat)
        #     print(prop.Predire_Etat(etat, mu, dt, show=True))
        #     print(m)
        # elif orb.Est_Elliptique_strict() :
        #     print("ORBITE ELLIPTIQUE")
        # else :
        #     print(f"ORBITE CIRCULAIRE")
        
        # Inscription de la trajectoire de l'orbite dans la liste associée
        traj_orb = prop.Predire_Trajectoire(etat, mu, t_orb, tol=1e-10, max_iter=1e3, nvals=nvals)[1] if t_orb > 0 else np.array([])
        orbites[i] = traj_orb

        # Inscription de la trajectoire partielle dans le trajectoire totale
        traj = prop.Predire_Trajectoire(etat, mu, dt, tol=1e-10, max_iter=1e3, nvals=nvals)[1] if dt > 0 else np.array([])
        traj_x[i] = traj['x'] if dt > 0 else np.array([])
        traj_y[i] = traj['y'] if dt > 0 else np.array([])
        traj_z[i] = traj['z'] if dt > 0 else np.array([])
        traj_vx[i] = traj['vx'] if dt > 0 else np.array([])
        traj_vy[i] = traj['vy'] if dt > 0 else np.array([])
        traj_vz[i] = traj['vz'] if dt > 0 else np.array([])

        # print(f"{etat}\n")
        # print(f"{orb.completer(mu)}\n")
        etat = m.Appliquer(etat.copie(), mu, dt)
        # if orb.Est_Hyperbolique() :
        #     print(etat)
        t_courant = planning_local[i]

    traj_f = {
        'x' : np.concatenate(traj_x),
        'y' : np.concatenate(traj_y),
        'z' : np.concatenate(traj_z),
        'vx' : np.concatenate(traj_vx),
        'vy' : np.concatenate(traj_vy),
        'vz' : np.concatenate(traj_vz)
        }

    return traj_f, pts_crit, orbites


def Afficher_Transfert(etat_initial:Etat_Astro, manoeuvres, mu, planning, nvals=1e3, options={}, affichage=True):
    # Extraction des options
    figsize = options.get('figsize', (8, 4))
    nom_ref = options.get('nom_ref', "Astre référent")

    # Extraction des trajectoires, points critiques et orbites
    traj, pts_crit, orbites = Trajet_Transfert(etat_initial, manoeuvres, mu, planning, nvals=nvals)

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d', facecolor='black')
    ax.plot(traj['x'], traj['y'], traj['z'], "+-", color='cyan', label="Trajectoire du transfert")
    for i, orb in enumerate(orbites) :
        ax.plot(pts_crit[i, 0], pts_crit[i, 1], pts_crit[i, 2], '*', label=f"Point critique n°{i}")
        ax.plot(orb['x'], orb['y'], orb['z'], '--', label=f"Orbite étape {i}")

    # Tracer le corps central
    ax.scatter(0, 0, 0, color='yellow', s=100, label=nom_ref)

    # Ajouter des labels et une légende
    ax.set_xlabel('X', color='white')
    ax.set_ylabel('Y', color='white')
    ax.set_zlabel('Z', color='white')
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))

    # Configurer l'échelle des axes pour être égale
    ax.set_box_aspect([1, 1, 1])

    # Changer la couleur des labels
    ax.xaxis.label.set_color('white')
    ax.yaxis.label.set_color('white')
    ax.zaxis.label.set_color('white')
            
    ax.tick_params(axis='x', colors='white')
    ax.tick_params(axis='y', colors='white')
    ax.tick_params(axis='z', colors='white')
    plt.axis('equal')
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    plt.tight_layout()
    if affichage :
        plt.show()
    return fig, ax