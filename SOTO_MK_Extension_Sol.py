from SOTO_MK_Etats import Etat_Astro
from SOTO_MK_Format_Extensions import Corps_celeste, Systeme


Soleil = Corps_celeste("Soleil", 1.9885e30, 1.392684e9, Etat_Astro(0, 0, 0, 0, 0, 0))
Mercure = Corps_celeste("Mercure",
                        3.3011e23,
                        2.4397e6,
                        Etat_Astro.Etat_av_Descartes(-5.791e10, -3.379e10,  2.043e9,
                                                     1.710e4, -2.735e4, -3.979e3)
                        )
Venus = Corps_celeste("Venus",
                      4.8675e24,
                      6.0518e6,
                      Etat_Astro.Etat_av_Descartes(-1.082e11, -3.742e10,  5.924e9,
                                                   1.197e4, -3.527e4, -1.206e3)
                      )
Terre = Corps_celeste("Terre",
                      5.97237e24,
                      6.371e6,
                      Etat_Astro.Etat_av_Descartes(-2.653e10,  1.446e11, -1.709e4,
                                                   -2.978e4, -5.207e3,  0.0)
                      )
Mars = Corps_celeste("Mars",
                      6.4171e23,
                      3.3895e6,
                      Etat_Astro.Etat_av_Descartes(2.080e11, -3.120e10, -5.150e9,
                                                   3.475e3,  2.622e4,  4.683e2)
                      )
Jupiter = Corps_celeste("Jupiter",
                      1.8982e27,
                      6.9911e7,
                      Etat_Astro.Etat_av_Descartes( 5.989e11,  4.391e11, -1.523e10,
                                                   -7.896e3,  1.113e4,  1.306e2)
                      )
Saturne = Corps_celeste("Saturne",
                      5.6834e26,
                      5.8232e7,
                      Etat_Astro.Etat_av_Descartes(9.573e11,  9.829e11, -5.522e10,
                                                   -7.124e3,  6.567e3,  1.775e2)
                      )
Uranus = Corps_celeste("Uranus",
                      8.6810e25,
                      2.5362e7,
                      Etat_Astro.Etat_av_Descartes(2.157e12, -2.055e12, -3.557e10,
                                                   4.660e3,  4.992e3, -1.082e2)
                      )
Neptune = Corps_celeste("Neptune",
                      1.02413e26,
                      2.4622e7,
                      Etat_Astro.Etat_av_Descartes(2.515e12, -3.739e12,  1.902e10,
                                                   4.474e3,  3.081e3, -1.660e2)
                      )

systeme_sol = Systeme("Sol", Soleil, [Mercure, Venus, Terre, Mars, Jupiter, Saturne, Uranus, Neptune])