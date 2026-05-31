import numpy as np


def Pos_Spherique_vers_Descartes(r, theta, delta):
    x = r*np.cos(theta)*np.cos(delta)
    y = r*np.sin(theta)*np.cos(delta)
    z = r*np.sin(delta)
    return x, y, z


def Vit_Spherique_vers_Descartes(theta, delta, v_r, v_t, v_d) :
    vx = v_r*np.cos(theta)*np.cos(delta) - v_t*np.sin(theta) - v_d*np.cos(theta)*np.sin(delta)
    vy = v_r*np.sin(theta)*np.cos(delta) + v_t*np.cos(theta) - v_d*np.sin(theta)*np.sin(delta)
    vz = v_r*np.sin(delta) + v_d*np.cos(delta)
    return vx, vy, vz


def Pos_Descartes_vers_Spherique(x, y, z):
    r = np.sqrt(x*x + y*y + z*z)
    theta = np.arctan2(y, x)
    delta = np.arcsin(z/r)
    return r, theta, delta


def Vit_Descartes_vers_Spherique(theta, delta, vx, vy, vz):
    v_r = vx*np.cos(theta)*np.cos(delta) + vy*np.sin(theta)*np.cos(delta) + vz*np.sin(delta)
    v_t = -vx*np.sin(theta) + vy*np.cos(theta)
    v_d = -vx*np.cos(theta)*np.sin(delta) - vy*np.sin(theta)*np.sin(delta) + vz*np.cos(delta)
    return v_r, v_t, v_d


def Matrice_Rotation(Omega, i, omega):
    cO, sO = np.cos(Omega), np.sin(Omega)
    ci, si = np.cos(i), np.sin(i)
    co, so = np.cos(omega), np.sin(omega)

    return np.array([
        [cO*co - sO*so*ci, -cO*so - sO*co*ci, sO*si],
        [sO*co + cO*so*ci, -sO*so + cO*co*ci, -cO*si],
        [so*si, co*si, ci]
    ])


def inertiel_vers_RTN(r, v, dv_vec) :

    R = r / np.linalg.norm(r)
    h = np.cross(r, v)
    N = h / np.linalg.norm(h)
    T = np.cross(N, R)

    dv_rad = np.dot(dv_vec, R)
    dv_prog = np.dot(dv_vec, T)
    dv_norm = np.dot(dv_vec, N)

    return dv_rad, dv_prog, dv_norm


def RTN_vers_inertiel(r, v, dv_rad, dv_prog, dv_norm):
    # Base RTN
    R = r / np.linalg.norm(r)
    h = np.cross(r, v)
    N = h / np.linalg.norm(h)
    T = np.cross(N, R)

    # Reconstruction du vecteur inertiel
    dv_vec = dv_rad * R + dv_prog * T + dv_norm * N

    return dv_vec