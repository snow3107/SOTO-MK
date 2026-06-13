import numpy as np
from SOTO_MK_Etats import Etat_Astro
from SOTO_MK_Manoeuvres import Manoeuvre, Manoeuvre_Inertielle
import SOTO_MK_Propagation as prop
import matplotlib.pyplot as plt


def Corriger_Planning(manoeuvres, planning, t_f=np.inf) :
    planning_loc = np.array(planning).astype(np.float64)
    pts_crit_c = planning_loc <= t_f
    planning_c = planning_loc[pts_crit_c]
    manoeuvres_c = [manoeuvres[pt] for pt in pts_crit_c]
    return manoeuvres_c, planning_c


def Segmenter(t_i, t_f, planning, nvals=1e3) :
    # Filtrage
    planning_loc = np.asarray(planning).astype(np.float64)
    pts = planning_loc[(planning_loc >= t_i) & (planning_loc <= t_f)]

    if np.shape(pts)[0] == 0 :
        return np.linspace(t_i, t_f, int(nvals))

    # Ajout des bornes
    pts = np.unique(np.concatenate(([t_i], pts, [t_f])))

    if np.shape(pts)[0] == 1 :
        return np.linspace(t_i, t_f, int(nvals))

    # Nombre de points à répartir : au moins 1 par segment
    n_seg = len(pts) - 1 # > 1
    n_libres = max(int(nvals) - n_seg - 1, n_seg + 1)

    # Longueur de chaque intervalles et longueur totale
    L_intervalles = pts[1:] - pts[:-1]
    L_tot = np.sum(L_intervalles)

    # Nombre de points par intervalle (proportionnel)
    n_pts_seg = np.floor(n_libres * L_intervalles / L_tot).astype(int)

    # Ajustement pour atteindre exactement n_libres
    while np.sum(n_pts_seg) < n_libres:
        i = np.argmax(L_intervalles - n_pts_seg * (L_tot / n_libres))
        n_pts_seg[i] += 1

    # Construction de la grille
    grid = []

    for i in range(len(L_intervalles)):
        a, b = pts[i], pts[i+1]
        k = n_pts_seg[i]

        # Points internes (sans inclure b)
        if k > 0:
            sub = np.linspace(a, b, k+2, endpoint=False)[1:]
            grid.extend(sub)

        grid.append(b)

    # 6. Nettoyage final
    grid = np.array(grid).astype(np.float64)
    grid = np.unique(grid)

    return grid


def Trajet_Transfert(etat_initial:Etat_Astro, manoeuvres, mu, planning, nvals=1e3, t_f=np.inf, options={}):
    # Extraction des options
    t_ref = options.get("t_max", 10*3.154e7) # Durée de référence (pour les orbites non périodiques) - égale à 10 an par défaut
    t_f_fini = t_f if np.isfinite(t_f) else t_ref

    # Correction du planning
    manoeuvres_c, planning_c = Corriger_Planning(manoeuvres, planning, t_f)

    # Discrétisation du temps de simulation
    t_evals = Segmenter(0, t_f_fini, planning_c, nvals=nvals)
    t_evals = np.array(t_evals).astype(np.float64)

    # Initialisation des positions d'orbites
    orbites = [None for _ in range(len(manoeuvres_c)+1)]

    # Initialisation de la trajectoire réelle
    traj_x = np.zeros_like(t_evals)
    traj_y = np.zeros_like(t_evals)
    traj_z = np.zeros_like(t_evals)

    # Initialisation des vitesses sur la trajectoire réelle
    traj_vx = np.zeros_like(t_evals)
    traj_vy = np.zeros_like(t_evals)
    traj_vz = np.zeros_like(t_evals)

    # Initialisation des points critiques
    pts_crit = np.zeros((len(manoeuvres_c)+1, 3))
    pts_crit[0] = np.array([etat_initial.x, etat_initial.y, etat_initial.z])

    # On défini une fonction locale pour noter les orbites dans 'orbites' :
    def noter_orbite(etat, i):
        orb = prop.Orbite_av_Etat(etat, mu)
        infos_orb = orb.completer(mu)
        # Définition des durées de simulation d'orbite
        if orb.Est_Periodique() :
            t_orb = infos_orb['t_periode']
        else :
            dt = 2*(planning_c[i+1] - planning_c[i]) if i+1 < len(manoeuvres_c) else t_ref
            t_orb = max(dt, t_ref)
        traj_orb = prop.Predire_Trajectoire(etat.copie(), mu, t_orb, max_iter=1e3, nvals=nvals)[1]
        orbites[i] =  traj_orb

    # Initialisation du parcours
    etat = etat_initial.copie()             # Etat courant
    etat0 = etat.copie()                    # Etat post-manoeuvre
    num_manoeuvre = 0                       # On compte le nombre de manoeuvres effectuées
    noter_orbite(etat0, num_manoeuvre)      # Inscription de la trajectoire orbitale initiale
    t_crit = 0.0                            # Temps critique précédent
    # Parcours du transfert
    for i, t in enumerate(t_evals) :
        # On propage au temps suivant
        etat = prop.Predire_Etat(etat0.copie(), mu, t - t_crit)

        if t in planning_c : # Si on atteint une manoeuvre : on l'applique
            # On applique la manoeuvre
            etat = manoeuvres_c[num_manoeuvre].Appliquer(etat.copie(), mu, 0)

            # On met à jour les variables
            num_manoeuvre += 1
            etat0 = etat.copie()
            t_crit = t

            # On note la nouvelle trajectoire d'orbite post-manoeuvre
            noter_orbite(etat0, num_manoeuvre)

            # On note le point critique :
            pts_crit[num_manoeuvre,:] = np.array([etat.x, etat.y, etat.z])
        
        # Extraction des données parcourrues
        traj_x[i], traj_y[i], traj_z[i] = etat.x, etat.y, etat.z
        traj_vx[i], traj_vy[i], traj_vz[i] = etat.vx, etat.vy, etat.vz

    traj_f = {
        'x' : traj_x,
        'y' : traj_y,
        'z' : traj_z,
        'vx' : traj_vx,
        'vy' : traj_vy,
        'vz' : traj_vz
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
        ax.plot(orb['x'], orb['y'], orb['z'], '--', label=f"Orbite étape {i}")
        ax.plot(pts_crit[i, 0], pts_crit[i, 1], pts_crit[i, 2], '*', label=f"Point critique n°{i}")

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