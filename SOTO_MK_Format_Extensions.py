from SOTO_MK_Etats import Etat_Astro

class Corps_celeste() :
    # Constante gravitationnelle [m3/kg/s²]
    G = 6.67430e-11
    def __init__(self, nom, masse, rayon, etat_astro:Etat_Astro, temps_def=0.0):
        self.nom = nom                      # Nom du corps céleste
        self.masse = masse                  # Masse du corps céleste [kg]
        self.rayon = rayon                  # Rayon du corps céleste [m]
        self.mu = Corps_celeste.G * masse   # Paramètre gravitationnel standard [m3/s]
        self.etat = etat_astro              # Etat de l'objet
        self.temps_def = temps_def          # Temps au moment du relevé de l'état

class Systeme() :
    def __init__(self, nom, ref:Corps_celeste, objets_astro):
        self.nom = nom                  # Nom du système
        self.ref = ref                  # Astre référent
        catalogue = {}
        for obj in objets_astro :
            catalogue[obj.nom] = obj
        self.objets_astro = catalogue   # Catalogue contenant les corps célestes en orbite autour de l'astre référent