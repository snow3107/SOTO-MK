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
from scipy.optimize import differential_evolution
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
    "dt_tol" :          1e-6,
    "eps" :             1e3,
    "popsize" :         100,
    "max_iter" :        5,
    "sigma0" :          0.5
}

def raffiner(t_f, dt, mu, planning, manoeuvres, etat_pre_f, etat_cible, tau_forme=0.5, options={}):
    t_max =         options.get("t_max", options_defaut["t_max"])
    dt_tol =        options.get("dt_tol", options_defaut["dt_tol"])
    cible_fixe =    options.get("cible_fixe", options_defaut["cible_fixe"])
    # Si dt est plus petit que le seuil de tolérence : on renvoie t_f et les états correspondant | Sinon on raffine
    dt_raf = dt
    t_tot = t_f
    etat_pre_f_test = etat_pre_f.copie()
    compteur = 0
    while dt_raf > dt_tol*t_max :
        # MAJ des variables
        t = t_tot - dt_raf
        dt_raf = dt_raf*tau_forme

        # Initialisation du raffinement :
        # Etats
        etat = etat_pre_f_test.copie()
        if not cible_fixe :
            etat_c_list = [prop.Predire_Etat(etat_cible.copie(), mu, t+i*dt_raf) for i in range(6)]
        else :
            etat_c_list = [etat_cible.copie() for _ in range(6)]
        etat_c = etat_c_list[0].copie()

        # Distances
        r = np.array([etat.x, etat.y, etat.z])
        rc = np.array([etat_c.x, etat_c.y, etat_c.z])
        dist_raf = np.array([np.linalg.norm(r - rc) for _ in range(6)])

        # Liste des manoeuvres à réaliser dans l'intervalle raffiné
        m_done = [False for _ in planning]

        # Simulation jusqu'à l'ancien t_f + dt
        for i in range(5) :
            # Identification d'une potentielle manoeuvre à réaliser
            dt_min = np.abs(planning - t)
            i_m = np.argmin(dt_min)

            # Si on est proche d'une manoeuvre non réalisée : on applique la manoeuvre et on propage
            if dt_min[i_m] < dt_raf and not m_done[i_m]:
                etat = manoeuvres[i_m].Appliquer(etat.copie(), mu, 0)
                m_done[i_m] = True

            # Propagation au temps suivant
            t += dt_raf
            etat = prop.Predire_Etat(etat_pre_f.copie(), mu, t - t_f)
            etat_c = etat_c_list[i+1].copie()

            # Calcul des distances
            r = np.array([etat.x, etat.y, etat.z])
            rc = np.array([etat_c.x, etat_c.y, etat_c.z])
            dist_raf[i+1] = np.linalg.norm(r - rc)

        compteur += 1
        # Identification du temps le plus proche
        i_t = np.argmin(dist_raf)
        t_tot += (i_t + 1/tau_forme)*dt_raf
        etat_pre_f_test = prop.Predire_Etat(etat_pre_f.copie(), mu, t_tot - t_f - dt_raf)
    
    etat_c_f = prop.Predire_Etat(etat_cible.copie(), mu, t_tot) if not cible_fixe else etat_cible.copie()

    return prop.Predire_Etat(etat_pre_f.copie(), mu, t_tot - t_f + dt), etat_c_f, t_tot


def raffinerV2(t_f, dt, mu, planning, manoeuvres, etat_pre_f, etat_cible, tau_forme=0.5, options={}):
    t_max =         options.get("t_max", options_defaut["t_max"])
    dt_tol =        options.get("dt_tol", options_defaut["dt_tol"])
    cible_fixe =    options.get("cible_fixe", options_defaut["cible_fixe"])
    # Si dt est plus petit que le seuil de tolérence : on renvoie t_f et les états correspondant | Sinon on raffine
    dt_raf = dt
    t_tot = t_f
    compteur = 0
    etat_pre_f_raf = etat_pre_f.copie()
    iter_1_done = False
    while dt_raf/tau_forme > dt_tol*t_max or not iter_1_done :
        # MAJ des variables
        temps_raf = transf.Segmenter(t_tot - dt_raf, t_tot + dt_raf, planning, 6)
        temps_raf = np.array(temps_raf).astype(np.float64)
        iter_1_done = True

        # Initialisation du raffinement :
        # Etats
        etat_list = [etat_pre_f_raf.copie() for _ in temps_raf]
        if not cible_fixe :
            etat_c_list = [prop.Predire_Etat(etat_cible.copie(), mu, t) for t in temps_raf]
        else :
            etat_c_list = [etat_cible.copie() for _ in temps_raf]
        etat = etat_list[0].copie()
        etat_c = etat_c_list[0].copie()

        # Distances
        dist_raf = np.zeros_like(temps_raf)

        # Nombre de manoeuvres réalisées
        n_man = 0
        # Simulation au voisinage de t_tot
        for i, t in enumerate(temps_raf) :
            # Propagation au temps actuel :
            if i > 0 :
                etat_list[i] = prop.Predire_Etat(etat.copie(), mu, t - temps_raf[i-1])
            etat = etat_list[i].copie()
            etat_c = etat_c_list[i].copie()

            # Identification d'une potentielle manoeuvre à réaliser
            if t in planning :
                etat = manoeuvres[n_man].Appliquer(etat.copie(), mu, 0)
                n_man += 1

            # Calcul des distances
            r = np.array([etat.x, etat.y, etat.z]).astype(np.float64)
            rc = np.array([etat_c.x, etat_c.y, etat_c.z]).astype(np.float64)
            dist_raf[i] = np.linalg.norm(r - rc)

        compteur += 1
        # Identification du temps le plus proche
        i_t = np.argmin(dist_raf) # Par construction : i_t > 0
        t_tot = temps_raf[i_t]

        # Preparation au prochain raffinement
        etat_pre_f_raf = etat_list[i_t-1].copie()
        dt_raf = dt_raf*tau_forme

    return etat_list[i_t].copie(), etat_c_list[i_t].copie(), t_tot


def meilleur_final(etat_initial, etat_cible, manoeuvres, mu, planning, options={}):
    # Extraction des options
    t_max =         options.get("t_max", options_defaut["t_max"])
    nvals =         options.get("nvals", options_defaut["nvals"])
    cible_fixe =    options.get("cible_fixe", options_defaut["cible_fixe"])

    # Extraction des états de la trajectoire
    traj, _, _ = transf.Trajet_Transfert(etat_initial, manoeuvres, mu, planning, nvals=nvals, t_f=t_max, options=options)
    n_interp = len(traj['x'])

    # Extraction des états de la cible
    if not cible_fixe :
        _, traj_c = prop.Predire_Trajectoire(etat_cible, mu, t_max, nvals=n_interp-1)
    else :
        _, traj_c = [etat_cible.copie() for _ in range(n_interp-1)], {'x' : etat_cible.x*np.ones_like(traj['x']), 'y' : etat_cible.y*np.ones_like(traj['y']), 'z' : etat_cible.z*np.ones_like(traj['z'])}
    
    # Calcul des distances relatives
    dist = np.sqrt((traj['x'] - traj_c['x'])**2 + (traj['y'] - traj_c['y'])**2 + (traj['z'] - traj_c['z'])**2)
    i = np.argmin(dist)

    # Extraction du temps associé :
    t_f = (i/n_interp)*t_max

    # Identification du pas de temps associé au segment
    temps_simu = transf.Segmenter(0, t_f, planning, nvals=np.shape(dist)[0])
    i_inf = max(0, i-1)
    pas_temps = (temps_simu[i] - temps_simu[i_inf])

    # Construction de l'état associé à t-dt
    etat_pre_f = Etat_Astro.Etat_av_Descartes(traj['x'][i_inf], traj['y'][i_inf], traj['z'][i_inf],
                                               traj['vx'][i_inf], traj['vy'][i_inf], traj['vz'][i_inf])

    etat_final, etat_cible_final, t_tot = raffinerV2(t_f, pas_temps, mu, planning, manoeuvres, etat_pre_f, etat_cible, tau_forme=0.5)
    # print(etat_final, etat_cible_final)
    return etat_final, etat_cible_final, t_tot


def evaluer_ereurs(etat_1:Etat_Astro, etat2: Etat_Astro, options={}):
    cible_fixe =    options.get("cible_fixe", options_defaut["cible_fixe"])
    synchroniser =  options.get("synchroniser", options_defaut["synchroniser"])
    r_tol =         options.get("r_tol", options_defaut["r_tol"])
    v_tol =         options.get("v_tol", options_defaut["v_tol"])
    dist_init =     options.get("dist_init", r_tol)
    v_init =        options.get("v_init", v_tol)

    # Erreur de position
    r_final = np.array([etat_1.x, etat_1.y, etat_1.z]).astype(np.float64)
    v_final = np.array([etat_1.vx, etat_1.vy, etat_1.vz]).astype(np.float64)
    rc_final = np.array([etat2.x, etat2.y, etat2.z]).astype(np.float64)
    vc_final = np.array([etat2.vx, etat2.vy, etat2.vz]).astype(np.float64)
    err_r = np.linalg.norm(r_final - rc_final) / dist_init
    err_v = np.linalg.norm(v_final - vc_final) / v_init if not cible_fixe and synchroniser else 0.0
    
    # Erreurs corrigées (avec les tolérences)
    err_r_c = max(err_r - r_tol, 0.0)
    err_v_c = max(err_v - v_tol, 0.0)

    return err_r_c, err_v_c, err_r, err_v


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
    
    t_max = t_max if np.isfinite(t_max) else t_def
    dv_max = dv_max if np.isfinite(dv_max) else dv_def

    # Etat final
    etat_final, etat_cible_final, t_tot = meilleur_final(etat_depart, etat_cible, manoeuvres, mu, planning, options=options)

    # Correction du planning
    manoeuvres_c, planning_c = transf.Corriger_Planning(manoeuvres, planning, t_tot)

    # Delta-v total
    dv_tot = sum(m.dv_tot for m in manoeuvres_c)

    # Fractions de budget dépensé en vitesse et en temps :
    cout_dv = dv_tot/dv_max
    cout_t = t_tot/t_max

    # Erreur de position
    err_r_c, err_v_c, err_r, err_v = evaluer_ereurs(etat_final.copie(), etat_cible_final.copie(), options=options)

    # Calcul du cout
    cout = eps*np.sqrt(cout_dv*cout_dv + cout_t*cout_t + mu_pen*mu_pen*(err_r_c*err_r_c + err_v_c*err_v_c))

    # Contraintes
    if cout_dv > 1 :
        cout += eps * mu_pen * (cout_dv - 1)
    
    for t_m in planning_c :
        if t_m < 0 :
            cout += eps * mu_pen * (t_m/t_max)
    
    if str(cout) == 'nan' :
        cout = BIG
    print(f"{cout}\t{cout_dv}\t{np.array(planning)/t_max}\t{np.array(planning_c)/t_max}\t{err_r}\t{err_v}")

    return cout, dv_tot, t_tot, etat_final, etat_cible_final

# RAF : MAJ le dv_max par défaut à X % de la vitesse de libération initiale
def Solveur(n_manoeuvres, etat_depart, etat_cible, mu, options={}):
    # Extraction des options
    cible_fixe =    options.get("cible_fixe", options_defaut["cible_fixe"])
    synchroniser =  options.get("synchroniser", options_defaut["synchroniser"])
    t_max =         options.get("t_max", options_defaut["t_max"])
    dv_max =        options.get("dv_max", options_defaut["dv_max"])
    mu_pen =        options.get("mu_pen", options_defaut["mu_pen"])
    BIG =           options.get("BIG", options_defaut["BIG"])
    r_tol =         options.get("r_tol", options_defaut["r_tol"])
    v_tol =         options.get("v_tol", options_defaut["v_tol"])
    dt_tol =        options.get("dt_tol", options_defaut["dt_tol"])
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
        "dt_tol" :          dt_tol,
        "eps" :             eps,
        "max_iter" :        max_iter,
        "popsize" :         popsize,
        "sigma0" :          sigma0,
        "nvals" :           nvals,
        "dist_init" :       dist_init,
        "v_init" :          v_init
        }
    
    def vect_to_manoeuvres(x):
        # Extraction des données
        manoeuvres = [Manoeuvre_Inertielle((x[n_manoeuvres+3*i:n_manoeuvres+3*i+3]*2*dv_max/eps - dv_max)) for i in range(n_manoeuvres)]
        planning = x[:n_manoeuvres+1]*t_max/eps

        # Tri temporel
        planning, manoeuvres = zip(*sorted(zip(planning, manoeuvres), key=lambda x : x[0]))
        planning, manoeuvres = list(planning), list(manoeuvres)

        return planning, manoeuvres

    # Fonction objectif
    def f_obj(x):
        # print(x)
        planning, manoeuvres = vect_to_manoeuvres(x)
        cout, _, _, _, _ = cout_trajectoire(manoeuvres, etat_depart, etat_cible, mu, planning, options=options_internes)
        return cout
    
    # Initialisation
    # planning_initial = np.linspace(0, t_max, n_manoeuvres)
    # m_init_rtn = [np.array([0.0, 0.5/n_manoeuvres, 0.0])*dv_max for _ in range(n_manoeuvres)]

    # m_init_brut = np.zeros(3*n_manoeuvres, np.float64)
    # m_init = np.zeros(3*n_manoeuvres, np.float64)
    # etat0 = etat_depart.copie()
    # tc = 0
    # for i, m in enumerate(m_init_rtn) :
    #     delta_t = planning_initial[i] - tc
    #     man = Manoeuvre(m[0], m[1], m[2])
    #     etat0 = etat0 if delta_t == 0 else prop.Predire_Etat(etat0.copie(), mu, delta_t)
    #     r0 = np.array([etat0.x, etat0.y, etat0.z]).astype(np.float64)
    #     v0 = np.array([etat0.vx, etat0.vy, etat0.vz]).astype(np.float64)
    #     m_init_brut[3*i:3*i+3] = sysco.RTN_vers_inertiel(r0, v0, m[0], m[1], m[2])
    #     m_init[3*i:3*i+3] = (m_init_brut[3*i:3*i+3]+dv_max)/2/dv_max
    #     etat0 =  man.Appliquer(etat0, mu, 0)
    #     tc = planning_initial[i]

    # x0 = eps*np.concatenate([planning_initial/t_max, m_init])

    print("\nDEBUT INITIALISATION AVEC SHGO\n")
    # res = shgo(
    #     f_obj,
    #     [(0,eps)]*4*n_manoeuvres,
    #     n=4*3*n_manoeuvres,
    #     iters=10,
    #     sampling_method='simplicial'
    # )
    res = differential_evolution(
        f_obj,
        [(0,eps)]*4*n_manoeuvres,
        popsize=10,
        maxiter=20
    )
    x0 = res.x
    planning_initial, manoeuvres_initial = vect_to_manoeuvres(x0)

    etat0 = etat_depart.copie()
    tc = 0
    m_init_brut = [m.dv_vec for m in manoeuvres_initial]
    m_init_rtn = [np.zeros(3, np.float64) for _ in manoeuvres_initial]
    for i, m in enumerate(manoeuvres_initial) :
        delta_t = planning_initial[i] - tc
        etat0 = etat0 if delta_t == 0 else prop.Predire_Etat(etat0.copie(), mu, delta_t)
        r0 = np.array([etat0.x, etat0.y, etat0.z]).astype(np.float64)
        v0 = np.array([etat0.vx, etat0.vy, etat0.vz]).astype(np.float64)
        m_init_rtn[i] = sysco.inertiel_vers_RTN(r0, v0, m.dv_vec)
        etat0 =  m.Appliquer(etat0, mu, 0)
        tc = planning_initial[i]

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
        
        elif opt in ["r_tol", "v_tol", "dt_tol"] :
            lignes.append([opt, 1e8*val, "µ%"])

        else :
            lignes.append([opt, val, ""])

    print(tabulate(lignes, headers=["Paramètre", "Valeur", "Unité"], colalign=('center', 'center', 'center')))


    planning_init = tabulate([[d_t.timedelta(seconds=t_m), list(m_init_rtn[i]), list(m_init_brut[3*i:3*i+3])] for i, t_m in enumerate(planning_initial)], headers=["Temps", "Manoeuvre [rad, prog, norm]", "Manoeuvre [x, y, z]"], colalign=('center', 'center', 'center'))
    print(f"\nInitialisation :\n{planning_init}\n\nx0 = {x0}\n\nPrécision des simulations :\t{t_max*dt_tol} s\n")


    _ = input("\nOptimisation prête à être lancée.\nAppuyez sur [ENTREE] pour lancer l'optimisation.\t")


    # RESOLUTION
    es = cma.CMAEvolutionStrategy(
        x0,
        sigma0,
        {
            'maxiter': max_iter,
            'popsize': popsize,
            'verb_disp': 1,
            'bounds': [np.zeros_like(x0).astype(np.float64), np.ones_like(x0).astype(np.float64)*eps],
            'CMA_active': True,
            'CMA_elitist': True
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

    # res = differential_evolution(
    #     f_obj,
    #     [(0,eps)]*4*n_manoeuvres,
    #     popsize=15,
    # )
    # x_opt = res.x

    # EXTRACTION DES RESULTATS
    planning_opt, manoeuvres_opt = vect_to_manoeuvres(x_opt)

    cout, dv_tot, t_tot, etat_final, etat_cible_final = cout_trajectoire(
        manoeuvres_opt, etat_depart, etat_cible, mu, planning_opt, options=options_internes
    )

    manoeuvres_c, planning_c = transf.Corriger_Planning(manoeuvres_opt, planning_opt, t_tot)

    etat_final, etat_cible_final, tt = meilleur_final(etat_depart, etat_cible, manoeuvres_opt, mu, planning_opt, options=options_internes)
    _, _, err_r, err_v = evaluer_ereurs(etat_final.copie(), etat_cible_final.copie(), options=options_internes)
    print(f"Meilleur final opt : t_f = {d_t.timedelta(seconds=tt)}\nEtat final :\n{etat_final}\n\nEtat cible\n{etat_cible_final}")
    print(f"err_r = {err_r}\terr_v = {err_v}")

    etat_final, etat_cible_final, tt = meilleur_final(etat_depart, etat_cible, manoeuvres_c, mu, planning_c, options=options_internes)
    _, _, err_r, err_v = evaluer_ereurs(etat_final.copie(), etat_cible_final.copie(), options=options_internes)
    print(f"Meilleur final corrigé : t_f = {d_t.timedelta(seconds=tt)}\nEtat final :\n{etat_final}\n\nEtat cible\n{etat_cible_final}")
    print(f"err_r = {err_r}\terr_v = {err_v}")

    # CONVERSION RTN
    temps_simu = transf.Segmenter(0, t_tot, planning_c, nvals=nvals)
    manoeuvres_RTN = [Manoeuvre.Manoeuvre_nulle() for _ in manoeuvres_c]

    # Etats
    etat_f = etat_depart.copie()            # Etat courant
    etat_c_f = etat_cible.copie()           # Etat cible courant

    # Valeurs de suivi
    t_pre = 0.0                             # Temps précédent
    n_man = 0                               # On compte le nombre de manoeuvres effectuées

    # Parcours du transfert
    for i, t in enumerate(temps_simu) :
        # On propage au temps actuel
        if i > 0 :
            etat_f = prop.Predire_Etat(etat_f.copie(), mu, t - t_pre)

        if t in planning_c : # Si on atteint une manoeuvre : on convertit et on applique
            m = manoeuvres_c[n_man]
            # Conversion
            r = np.array([etat_f.x, etat_f.y, etat_f.z]).astype(np.float64)
            v = np.array([etat_f.vx, etat_f.vy, etat_f.vz]).astype(np.float64)
            dv_rad, dv_prog, dv_norm = sysco.inertiel_vers_RTN(r, v, m.dv_vec)
            manoeuvres_RTN[n_man] = Manoeuvre(dv_rad, dv_prog, dv_norm)

            # On applique la manoeuvre
            etat_f = m.Appliquer(etat_f.copie(), mu, 0)

            # On met à jour les variables
            n_man += 1
        
        # On met la cible à jour
        if not cible_fixe :
            etat_c_f = prop.Predire_Etat(etat_c_f.copie(), mu, t - t_pre)
        
        # Mise à jour du temps courant
        t_pre = t

    print(f"Fin de l'optimisation. Etats à la fin du planning {d_t.timedelta(seconds=t_tot)} :\nEtat final :\n{etat_f}\n\nEtat cible\n{etat_c_f}")

    _, _, err_r, err_v = evaluer_ereurs(etat_f.copie(), etat_c_f.copie(), options=options_internes)
    print(f"err_r = {err_r}\terr_v = {err_v}")

    return dv_tot, manoeuvres_RTN, planning_c, t_tot, manoeuvres_c, cout