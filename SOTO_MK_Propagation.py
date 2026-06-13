import numpy as np
from SOTO_MK_Orbites import Orbite
from SOTO_MK_Etats import Etat_Astro
import SOTO_MK_Sys_Coordonnees as sysco

def Orbite_av_Etat(etat_astro:Etat_Astro, mu) :
    r = np.array([etat_astro.x, etat_astro.y, etat_astro.z]).astype(np.float64)
    v = np.array([etat_astro.vx, etat_astro.vy, etat_astro.vz]).astype(np.float64)

    r_norm = np.linalg.norm(r)

    # Moment cinétique
    h = np.cross(r, v)
    h_norm = np.linalg.norm(h)

    # Inclinaison
    i = np.arccos(h[2] / h_norm)

    # Vecteur noeud
    k = np.array([0, 0, 1])
    n = np.cross(k, h)
    n_norm = np.linalg.norm(n)

    # Excentricité
    e_vec = (np.cross(v, h) / mu) - (r / r_norm)
    e = np.linalg.norm(e_vec)
    # if str(e) == 'nan' :
    #     print(f"EXCENTRICITE BIZARRE : {r}")

    # RAAN
    Omega = np.arccos(n[0] / n_norm) if n_norm != 0 else 0
    if n[1] < 0:
        Omega = 2*np.pi - Omega

    # Argument du périgée
    omega = np.arctan2(
    np.dot(np.cross(n, e_vec), h) / (n_norm * h_norm),
    np.dot(n, e_vec) / n_norm
    )

    return Orbite(e, h_norm, i, Omega, omega)


def Predire_Etat(etat_astro:Etat_Astro, mu, dt, tol=1e-14, max_iter=1e4, orbite=None, params={}):

    # Si on ne prédit rien : on renvoie l'état
    if dt == 0.0 :
        return etat_astro.copie()

    # Calcul de l'orbite
    orb = Orbite_av_Etat(etat_astro, mu) if type(orbite) != Orbite else orbite.copie()

    # Extraction des paramètres
    e = orb.e
    h = orb.h
    a = params.get('a', orb.completer(mu)['a'])
    t_periode = params.get('t_periode', orb.completer(mu)['t_periode'])


    # Mise en vecteur de l'état
    r_vec = np.array([etat_astro.x, etat_astro.y, etat_astro.z]).astype(np.float64)
    v_vec = np.array([etat_astro.vx, etat_astro.vy, etat_astro.vz]).astype(np.float64)

    r = etat_astro.r

    # Calcul de l'anomalie vraie initiale
    e_vec = (np.cross(v_vec, np.cross(r_vec, v_vec)) / mu) - (r_vec / r)
    e_norm = np.linalg.norm(e_vec)

    cos_nu = np.dot(e_vec, r_vec) / (e_norm * r)
    nu0 = np.arccos(np.clip(cos_nu, -1.0, 1.0))

    if np.dot(r_vec, v_vec) < 0:
        nu0 = 2*np.pi - nu0

    ### PROPAGATION ###

    # CAS 1 : ORBITE ELLIPTIQUE
    if orb.Est_Elliptique_strict(tol) :

        n = np.sqrt(mu / a**3)

        # nu -> E
        cosE = (e + np.cos(nu0)) / (1 + e*np.cos(nu0))
        sinE = (np.sqrt(1 - e**2) * np.sin(nu0)) / (1 + e*np.cos(nu0))
        E0 = np.arctan2(sinE, cosE)

        M0 = E0 - e*np.sin(E0)
        M = M0 + n*dt

        # Newton-Raphson
        E = M
        dE = np.inf
        iter = 0
        while abs(dE) > tol and iter < max_iter :
            f = E - e*np.sin(E) - M
            fp = 1 - e*np.cos(E)
            dE = -f/fp
            E += dE
            iter += 1

        # E -> nu
        cos_nu = (np.cos(E) - e) / (1 - e*np.cos(E))
        sin_nu = (np.sqrt(1 - e**2) * np.sin(E)) / (1 - e*np.cos(E))

        nu = np.arctan2(sin_nu, cos_nu)

    # CAS 2 : ORBITE HYPERBOLIQUE
    elif orb.Est_Hyperbolique() :
        n = np.sqrt(mu / (-a)**3)

        # nu -> H
        H0 = 2*np.arctanh(np.sqrt((e - 1)/(e + 1)) * np.tan(nu0/2))

        M0 = e*np.sinh(H0) - H0
        M = M0 + n*dt

        # Newton
        H = M
        dH = np.inf
        iter = 0
        while abs(dH) > tol and iter < max_iter :
            H = min(H, 20)
            f = e*np.sinh(H) - H - M
            fp = e*np.cosh(H) - 1
            dH = -f/fp
            H += dH
            iter += 1

        # H -> nu
        cos_nu = (np.cosh(H) - e) / (1 - e*np.cosh(H))
        sin_nu = (np.sqrt(e**2 - 1) * np.sinh(H)) / (1 - e*np.cosh(H))

        nu = np.arctan2(-sin_nu, cos_nu)

    # --- CAS 3 : PARABOLIQUE ---
    elif orb.Est_Parabolique(tol) :
        # Barker
        D0 = np.tan(nu0 / 2)
        p = h**2 / mu
        t0 = np.sqrt(p**3 / (2*mu)) * (D0 + D0**3 / 3)

        t_new = t0 + dt

        # inversion Barker (approx Newton)
        D = D0
        dD = np.inf
        iter = 0
        while abs(dD) > tol and iter < max_iter :
            f = np.sqrt(2 * r**3 / mu) * (D + D**3/3) - t_new
            fp = np.sqrt(2 * r**3 / mu) * (1 + D**2)
            dD = -f/fp
            D += dD
            iter += 1

        nu = 2*np.arctan(D)
    
    # --- CAS 4 : CIRCULAIRE ---
    else :
        iter = 0
        nu = nu0 + 2*np.pi*(dt/t_periode)
    
    # if iter == max_iter :
    #     print("PREDICTION : DEPASSEMENT")

    # Calcul du rayon
    # Cas classique
    if e != 0 :
        r_new = h*h / mu / (1 + e*np.cos(nu))
    # Cas circulaire
    else :
        r_new = r

    # Positions et vitesses dans le plan orbital
    x_orb, y_orb, z_orb = sysco.Pos_Spherique_vers_Descartes(r_new, nu, 0)
    v_r = mu/h * e*np.sin(nu)
    v_t = mu/h * (1 + e*np.cos(nu))

    vx_orb, vy_orb, vz_orb = sysco.Vit_Spherique_vers_Descartes(nu, 0, v_r, v_t, 0)

    # Rotation vers repère inertiel
    i = orb.i
    Omega = orb.Omega
    omega = orb.omega

    Q = sysco.Matrice_Rotation(Omega, i, omega)

    r_final = Q @ np.array([x_orb, y_orb, z_orb]).astype(np.float64)
    v_final = Q @ np.array([vx_orb, vy_orb, vz_orb]).astype(np.float64)

    # Valeur de retour
    etat_final = Etat_Astro.Etat_av_Descartes(
        r_final[0], r_final[1], r_final[2],
        v_final[0], v_final[1], v_final[2]
    )
    return etat_final


def Predire_Trajectoire(etat_astro:Etat_Astro, mu, dt, tol=1e-10, max_iter=1e3, nvals=1e2) :
    # Calcul de l'orbite
    orb = Orbite_av_Etat(etat_astro, mu)
    params = orb.completer(mu)

    # Interpolation des temps
    temps = np.linspace(0, dt, int(nvals) + 1)
    Etats_liste = [None for _ in range(int(nvals)+1)]
    Etats_liste[0] = etat_astro.copie()
    for i in range(int(nvals)) :
        Etats_liste[i+1] = Predire_Etat(Etats_liste[i].copie(), mu, temps[i+1] - temps[i], tol=tol, max_iter=max_iter, orbite=orb, params=params)
    
    # Construction d'un dictionnaire pour les résultats
    x_res = np.zeros_like(Etats_liste, np.float64)
    y_res = np.zeros_like(Etats_liste, np.float64)
    z_res = np.zeros_like(Etats_liste, np.float64)
    vx_res = np.zeros_like(Etats_liste, np.float64)
    vy_res = np.zeros_like(Etats_liste, np.float64)
    vz_res = np.zeros_like(Etats_liste, np.float64)
    r_res = np.zeros_like(Etats_liste, np.float64)
    th_res = np.zeros_like(Etats_liste, np.float64)
    del_res = np.zeros_like(Etats_liste, np.float64)
    vrad_res = np.zeros_like(Etats_liste, np.float64)
    vtan_res = np.zeros_like(Etats_liste, np.float64)
    vnorm_res = np.zeros_like(Etats_liste, np.float64)

    for i, etat in enumerate(Etats_liste) :
        x_res[i] = etat.x
        y_res[i] = etat.y
        z_res[i] = etat.z
        vx_res[i] = etat.vx
        vy_res[i] = etat.vy
        vz_res[i] = etat.vz
        r_res[i] = etat.r
        th_res[i] = etat.theta
        del_res[i] = etat.delta
        vrad_res[i] = etat.v_rad
        vtan_res[i] = etat.v_tan
        vnorm_res[i] = etat.v_norm

    traj = {
        'x' : x_res,
        'y' : y_res,
        'z' : z_res,
        'vx' : z_res,
        'vy' : vy_res,
        'vz' : vz_res,
        'r' : r_res,
        'thetha' : th_res,
        'delta' : del_res,
        'vrad' : vrad_res,
        'vtan' : vtan_res,
        'vnorm' : vnorm_res
    }
    
    return Etats_liste, traj