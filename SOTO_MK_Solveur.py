import numpy as np
from SOTO_MK_Etats import Etat_Astro
from SOTO_MK_Manoeuvres import Manoeuvre, Manoeuvre_Inertielle
import SOTO_MK_Propagation as prop
import SOTO_MK_Sys_Coordonnees as sysco
import SOTO_MK_Transferts as transf
import datetime as d_t
from tabulate import tabulate
from scipy.optimize import minimize
import cma
from scipy.optimize import shgo
from joblib import Parallel, delayed

t_def = 10*3.154e7
dv_def = 6.17540e5
options_defaut = {
    "cible_fixe" :      False,
    "synchroniser" :    True,
    "t_max" :           t_def,
    "dv_max" :          dv_def,
    "nvals" :           50,
    "mu_pen" :          1e6,
    "BIG" :             1e40,
    "r_tol" :           1e-6,
    "v_tol" :           1e-6,
    "eps" :             1e3,
    "popsize" :         100,
    "max_iter" :        5,
    "sigma0" :          0.5
}

def meilleur_final(etat_initial, etat_cible, manoeuvres, mu, planning, options={}):
    # Extraction des options
    t_max =         options.get("t_max", options_defaut["t_max"])
    nvals =         options.get("nvals", options_defaut["nvals"])
    cible_fixe =    options.get("cible_fixe", options_defaut["cible_fixe"])

    # Extraction des états de la trajectoire
    traj, _, _ = transf.Trajet_Transfert(etat_initial, manoeuvres, mu, planning, nvals, options)
    n_interp = len(traj['x'])

    # Extraction des états de la cible
    if cible_fixe :
        etats_c, traj_c = prop.Predire_Trajectoire(etat_cible, mu, t_max, nvals=n_interp-1)
    else :
        etats_c, traj_c = [etat_cible.copie() for _ in range(n_interp-1)], {'x' : etat_cible.x*np.ones_like(traj['x']), 'y' : etat_cible.y*np.ones_like(traj['y']), 'z' : etat_cible.z*np.ones_like(traj['z'])}
    
    # Calcul des distances relatives
    dist = np.sqrt((traj['x'] - traj_c['x'])**2 + (traj['y'] - traj_c['y'])**2 + (traj['z'] - traj_c['z'])**2)
    i = np.argmin(dist)

    # Extraction du temps associé :
    t_f = (i/n_interp)*t_max

    # Création des états finaux
    etat_f = Etat_Astro.Etat_av_Descartes(traj['x'][i], traj['y'][i], traj['z'][i], traj['vx'][i], traj['vy'][i], traj['vz'][i])
    etat_f_c = etats_c[i].copie()

    return etat_f, etat_f_c, t_f


def cout_trajectoire(manoeuvres, etat_depart:Etat_Astro, etat_cible:Etat_Astro, mu, planning, options={}):
    # Extraction des options
    cible_fixe =    options.get("cible_fixe", options_defaut["cible_fixe"])
    synchroniser =  options.get("synchroniser", options_defaut["synchroniser"])
    t_max =         options.get("t_max", options_defaut["t_max"])
    dv_max =        options.get("dv_max", options_defaut["dv_max"])
    mu_pen =        options.get("mu_pen", options_defaut["mu_pen"])
    BIG =           options.get("BIG", options_defaut["BIG"])
    r_tol =         options.get("r_tol", options_defaut["r_tol"])
    v_tol =         options.get("v_tol", options_defaut["v_tol"])
    eps =           options.get("eps", options_defaut["eps"])
    dist_init =     options.get("dist_init", max(np.sqrt((etat_depart.x - etat_cible.x)**2 + (etat_depart.y - etat_cible.y)**2 + (etat_depart.z - etat_cible.z)**2), r_tol))
    v_init =        options.get("v_init", max(etat_depart.v, v_tol))
    
    t_max = t_max if np.isfinite(t_max) else t_def
    dv_max = dv_max if np.isfinite(dv_max) else dv_def

    dist_init = options.get("dist_init", max(np.sqrt((etat_depart.x - etat_cible.x)**2 + (etat_depart.y - etat_cible.y)**2 + (etat_depart.z - etat_cible.z)**2), r_tol))
    v_init = options.get("v_init", max(etat_depart.v, v_tol))

    # Etat final
    etat_final, etat_cible_final, t_tot = meilleur_final(etat_depart, etat_cible, manoeuvres, mu, planning, options)
    
    r_final = np.array([etat_final.x, etat_final.y, etat_final.z])
    v_final = np.array([etat_final.vx, etat_final.vy, etat_final.vz])

    # Delta-v total
    dv_tot = sum(m.dv_tot for m in manoeuvres)

    # Fractions de budget dépensé en vitesse et en temps :
    cout_dv = dv_tot/dv_max
    cout_t = t_tot/t_max

    # Erreur de position
    rc_final = np.array([etat_cible_final.x, etat_cible_final.y, etat_cible_final.z])
    vc_final = np.array([etat_cible_final.vx, etat_cible_final.vy, etat_cible_final.vz])
    err_r = np.linalg.norm(r_final - rc_final) / dist_init
    err_v = np.linalg.norm(v_final - vc_final) / v_init if not cible_fixe and synchroniser else 0.0
    
    err_r_c = max(err_r - r_tol, 0.0)
    err_v_c = max(err_v - v_tol, 0.0)
    cout = eps*np.sqrt(cout_dv*cout_dv + cout_t*cout_t + mu_pen*mu_pen*(err_r_c*err_r_c + err_v_c*err_v_c))

    # Contraintes
    if cout_dv > 1 :
        cout += eps * mu_pen * (cout_dv - 1)*(cout_dv - 1)
    
    for t_m in planning :
        if t_m < 0 :
            cout += eps * mu_pen * (t_m/t_max)*(t_m/t_max)
    
    if str(cout) == 'nan' :
        cout = BIG
    print(f"{cout}\t{cout_dv}\t{np.array(planning)/t_max}\t{err_r}\t{err_v}")

    return cout, dv_tot, t_tot

# RAF : MAJ le dv_max par défaut à X % de la vitesse de libération initiale
def Solveur(n_manoeuvres, etat_depart, etat_cible, mu, options={}):
    # Valeurs par défaut
    t_def = 10*3.154e7
    dv_def = 6.17540e5

    # Extraction des options
    cible_fixe =    options.get("cible_fixe", options_defaut["cible_fixe"])
    synchroniser =  options.get("synchroniser", options_defaut["synchroniser"])
    t_max =         options.get("t_max", options_defaut["t_max"])
    dv_max =        options.get("dv_max", options_defaut["dv_max"])
    mu_pen =        options.get("mu_pen", options_defaut["mu_pen"])
    BIG =           options.get("BIG", options_defaut["BIG"])
    r_tol =         options.get("r_tol", options_defaut["r_tol"])
    v_tol =         options.get("v_tol", options_defaut["v_tol"])
    eps =           options.get("eps", options_defaut["eps"])
    dist_init =     options.get("dist_init", max(np.sqrt((etat_depart.x - etat_cible.x)**2 + (etat_depart.y - etat_cible.y)**2 + (etat_depart.z - etat_cible.z)**2), r_tol))
    v_init =        options.get("v_init", max(etat_depart.v, v_tol))
    max_iter =      options.get("max_iter", options_defaut["max_iter"])
    popsize =       options.get("popsize", options_defaut["popsize"])
    sigma0 =        options.get("sigma0", options_defaut["sigma0"])
    nvals =         options.get("nvals", options_defaut["nvals"])

    # Maintient des options en mémoire pour l'optimisation
    options_internes={
        "cible_fixe" :      cible_fixe,
        "synchroniser" :    synchroniser,
        "t_max" :           t_max,
        "dv_max" :          dv_max,
        "mu_pen" :          mu_pen,
        "BIG" :             BIG,
        "r_tol" :           r_tol,
        "v_tol" :           v_tol,
        "eps" :             eps,
        "max_iter" :        max_iter,
        "popsize" :         popsize,
        "sigma0" :          sigma0,
        "nvals" :           nvals,
        "dist_init" :       dist_init,
        "v_init" :          v_init
        }
    
    # Validation du lancement
    print("Optimisation avec les paramètres suivants :")
    lignes = []
    for opt, val in options_internes.items() :
        if opt == "t_max" :
            lignes.append([opt, d_t.timedelta(seconds=val), ""])

        elif opt == "dist_init" :
            lignes.append([opt, val/1000, "km"])

        elif opt in ["v_init", "dv_max"] :
            lignes.append([opt, val/1000, "km/s"])
        
        elif opt in ["r_tol", "v_tol"] :
            lignes.append([opt, 100*val, "%"])

        else :
            lignes.append([opt, val, ""])

    print(tabulate(lignes, headers=["Paramètre", "Valeur", "Unité"], colalign=('center', 'center', 'center')))
    
    def vect_to_manoeuvres(x):
        # manoeuvres = [None for _ in range(n)]
        # planning = [0.0 for _ in range(n)]

        # for i in range(n):
        #     manoeuvres[i] = Manoeuvre_Inertielle(x[4*i+1:4*i+4]*dv_max)
        #     planning[i] = x[4*i]*t_max

        manoeuvres = [Manoeuvre_Inertielle(x[n_manoeuvres+3*i:n_manoeuvres+3*i+3]*dv_max/eps) for i in range(n_manoeuvres)]
        planning = x[:n_manoeuvres+1]*t_max/eps

        # Tri temporel
        planning, manoeuvres = zip(*sorted(zip(planning, manoeuvres), key=lambda x : x[0]))
        planning, manoeuvres = list(planning), list(manoeuvres)

        return planning, manoeuvres

    # Initialisation
    planning_initial = np.linspace(0, t_max, n_manoeuvres)
    m_init_rtn = np.array([[0.0, 0.5*dv_max/n_manoeuvres, 0.0] for _ in range(n_manoeuvres)])

    m_init = np.zeros(3*n_manoeuvres, np.float64)
    etat0 = etat_depart.copie()
    tc = 0
    for i, m in enumerate(m_init_rtn) :
        delta_t = planning_initial[i] - tc
        man = Manoeuvre(m[0], m[1], m[2])
        etat0 = etat0 if delta_t == 0 else prop.Predire_Etat(etat0.copie(), mu, delta_t)
        r0 = np.array([etat0.x, etat0.y, etat0.z])
        v0 = np.array([etat0.vx, etat0.vy, etat0.vz])
        m_init[3*i:3*i+3] = sysco.RTN_vers_inertiel(r0, v0, m[0], m[1], m[2])
        etat0 =  man.Appliquer(etat0, mu, 0)
        tc = planning_initial[i]

    x0 = eps*np.concatenate([planning_initial/t_max, m_init/dv_max])

    planning_init = tabulate([[d_t.timedelta(seconds=t_m), list(m_init_rtn[i]), list(m_init[3*i:3*i+3])] for i, t_m in enumerate(planning_initial)], headers=["Temps", "Manoeuvre [rad, prog, norm]", "Manoeuvre [x, y, z]"], colalign=('center', 'center', 'center'))
    print(f"\nInitialisation :\n{planning_init}\n\nx0 = {x0}\n")


    _ = input("\nOptimisation prête à être lancée : \nAppuyez sur [ENTREE] pour lancer l'optimisation.\t")

    # Fonction objectif
    def f_obj(x):
        # print(x)
        planning, manoeuvres = vect_to_manoeuvres(x)
        cout, _, _ = cout_trajectoire(manoeuvres, etat_depart, etat_cible, mu, planning, options=options_internes)
        return cout

    # RESOLUTION
    es = cma.CMAEvolutionStrategy(
        x0,
        sigma0,
        {
            'maxiter': 4*n_manoeuvres*max_iter,
            'popsize': popsize,
            'verb_disp': 1,
            'bounds': [-eps, eps]
        }
    )

    while not es.stop():
        solutions = es.ask()
        fitness = Parallel(n_jobs=-1)(delayed(f_obj)(x) for x in solutions)
        es.tell(solutions, fitness)

    res = es.result
    x_opt = res.xbest


    # res = minimize(f_obj, x0, method='Nelder-Mead', options={'maxiter' : 4*max_iter*n_manoeuvres, 'adaptive' : True})
    # x_opt = res.x

    # res = shgo(
    #     f_obj,
    #     [(0,eps)]*4*n_manoeuvres,
    #     n=popsize,
    #     iters=max_iter,
    #     sampling_method='simplicial'
    # )
    # x_opt = res.x

    # EXTRACTION DES RESULTATS
    planning_opt, manoeuvres_opt = vect_to_manoeuvres(x_opt)

    cout, dv_tot, t_tot = cout_trajectoire(
        manoeuvres_opt, etat_depart, etat_cible, mu, planning_opt, options=options_internes
    )

    # Conversion RTN
    manoeuvres_RTN = [Manoeuvre.Manoeuvre_nulle() for _ in range(n_manoeuvres)]
    etat = etat_depart.copie()
    etat_c_f = etat_cible.copie()
    t_courant = 0.0

    for i, m in enumerate(manoeuvres_opt) :
        dt = planning_opt[i] - t_courant
        etat = prop.Predire_Etat(etat.copie(), mu, dt)

        r = np.array([etat.x, etat.y, etat.z])
        v = np.array([etat.vx, etat.vy, etat.vz])
        dv_rad, dv_prog, dv_norm = sysco.inertiel_vers_RTN(r, v, m.dv_vec)
        manoeuvres_RTN[i] = Manoeuvre(dv_rad, dv_prog, dv_norm)

        etat = m.Appliquer(etat, mu, 0)
        if not cible_fixe :
            etat_c_f = prop.Predire_Etat(etat_c_f.copie(), mu, dt)
        t_courant = planning_opt[i]
    
    dt = t_tot - t_courant
    etat = etat if dt <= 0 else prop.Predire_Etat(etat.copie(), mu, dt)
    if not cible_fixe :
        etat_c_f = prop.Predire_Etat(etat_c_f, mu, dt)

    r_final = np.array([etat.x, etat.y, etat.z])
    v_final = np.array([etat.vx, etat.vy, etat.vz])
    rc_final = np.array([etat_c_f.x, etat_c_f.y, etat_c_f.z])
    vc_final = np.array([etat_c_f.vx, etat_c_f.vy, etat_c_f.vz])
    err_r = np.linalg.norm(r_final - rc_final) / dist_init
    err_v = np.linalg.norm(v_final - vc_final) / v_init

    print(f"err_r = {err_r}\terr_v = {err_v}")

    print(f"Fin de l'optimisation. Etats à la fin du planning {d_t.timedelta(seconds=t_tot)} :\nEtat final :\n{etat}\n\nEtat cible\n{etat_c_f}")

    return dv_tot, manoeuvres_RTN, planning_opt, t_tot, manoeuvres_opt, cout