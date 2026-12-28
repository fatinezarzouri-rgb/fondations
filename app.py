"""Fondations au pressiomètre : portance et tassement des semelles (NF P 94-261)
et des pieux isolés en compression (NF P 94-262).

Unités internes : m, MPa, MN. Les charges sont saisies en kN et kN.m.
Le moteur (première partie) ne dépend pas de Streamlit.
"""
import io
import json
import math

import pandas as pd

VERSION = "1.0"

# =====================================================================
# 1. TABLES (sources : guides Cerema, notices Terrasol, voir l'onglet « Méthode »)
# =====================================================================
ARGILE, LIMON, SABLE, GRAVE = "Argile", "Limon", "Sable", "Grave"
CRAIE, MARNE, ROCHE = "Craie", "Marne ou calcaire marneux", "Roche altérée ou fragmentée"
SOLS = [ARGILE, LIMON, SABLE, GRAVE, CRAIE, MARNE, ROCHE]

# Famille de sol pour kp (semelles) et pour kpmax, alpha pieu-sol et fsol (pieux)
FAM = {ARGILE: 0, LIMON: 0, SABLE: 1, GRAVE: 1, CRAIE: 2, MARNE: 3, ROCHE: 4}
NOM_FAM = ["argiles et limons", "sables et graves", "craies", "marnes", "roches altérées"]

# Semelles : (a, b, c, kp0) pour la semelle filante, puis carrée
KP_SEMELLE = {
    0: ((0.20, 0.02, 1.3, 0.8), (0.30, 0.02, 1.5, 0.8)),
    1: ((0.30, 0.05, 2.0, 1.0), (0.22, 0.18, 5.0, 1.0)),
    2: ((0.28, 0.22, 2.8, 0.8), (0.35, 0.31, 3.0, 0.8)),
    3: ((0.20, 0.20, 3.0, 0.8), (0.20, 0.30, 3.0, 0.8)),
}
KP_SEMELLE[4] = KP_SEMELLE[3]

G_RDV = 1.2                                     # coefficient de modèle, pressiomètre
COMBI_S = {                                     # gamma R;v, limite d'excentrement (circulaire, autre)
    "ELU fondamental": (1.4, 3 / 40, 1 / 15),
    "ELU accidentel": (1.2, 3 / 40, 1 / 15),
    "ELS caractéristique": (2.3, 9 / 16, 1 / 2),
    "ELS quasi-permanent": (2.3, 3 / 4, 2 / 3),
}
LAMBDA = [(1, 1.10, 1.12), (2, 1.20, 1.53), (3, 1.30, 1.78), (5, 1.40, 2.14), (20, 1.50, 2.65)]
B0 = 0.60

# Pieux : catégorie -> (nom, classe, alpha par famille, qsmax en kPa par sol)
# alpha : argiles et limons, sables et graves, craies, marnes, roches
# qsmax : argiles, limons, sables et graves, craies, marnes, roches
_ = None
PIEUX = {
    1: ("Foré simple", 1, (1.1, 1.0, 1.8, 1.5, 1.6), (90, 90, 90, 200, 170, 200)),
    2: ("Foré boue", 1, (1.25, 1.4, 1.8, 1.5, 1.6), (90, 90, 90, 200, 170, 200)),
    3: ("Foré tubé, virole perdue", 1, (0.7, 0.6, 0.5, 0.9, _), (50, 50, 50, 50, 90, _)),
    4: ("Foré tubé, virole récupérée", 1, (1.25, 1.4, 1.7, 1.4, _), (90, 90, 90, 170, 170, _)),
    5: ("Foré avec rainurage, ou puits", 1, (1.3, _, _, _, _), (90, 90, _, _, _, _)),
    6: ("Foré à la tarière creuse", 2, (1.5, 1.8, 2.1, 1.6, 1.6), (90, 90, 170, 200, 200, 200)),
    7: ("Vissé moulé", 3, (1.9, 2.1, 1.7, 1.7, _), (130, 130, 200, 170, 170, _)),
    8: ("Vissé tubé", 3, (0.6, 0.6, 1.0, 0.7, _), (50, 50, 90, 90, 90, _)),
    9: ("Battu béton préfabriqué", 4, (1.1, 1.4, 1.0, 0.9, _), (130, 130, 130, 90, 90, _)),
    10: ("Battu enrobé", 4, (2.0, 2.1, 1.9, 1.6, _), (170, 170, 260, 200, 200, _)),
    11: ("Battu moulé", 4, (1.2, 1.4, 2.1, 1.0, _), (90, 90, 130, 260, 200, _)),
    12: ("Battu acier fermé", 4, (0.8, 1.2, 0.4, 0.9, _), (90, 90, 90, 50, 90, _)),
    19: ("Injecté IGU (micropieu type III)", 8, (2.7, 2.9, 2.4, 2.4, 2.4), (200, 200, 380, 320, 320, 320)),
    20: ("Injecté IRS (micropieu type IV)", 8, (3.4, 3.8, 3.1, 3.1, 3.1), (200, 200, 440, 440, 440, 500)),
}
KPMAX = {1: (1.15, 1.10, 1.45, 1.45, 1.45), 2: (1.30, 1.65, 1.60, 1.60, 2.00),
         3: (1.55, 3.20, 2.35, 2.10, 2.10), 4: (1.35, 3.10, 2.30, 2.30, 2.30),
         8: (1.15, 1.10, 1.45, 1.45, 1.45)}
FSOL = [(0.003, 0.04, 3.5), (0.010, 0.06, 1.2), (0.007, 0.07, 1.3), (0.008, 0.08, 3.0), (0.010, 0.08, 3.0)]
COMBI_P = {"ELU fondamental": 1.1, "ELU accidentel": 1.0,
           "ELS caractéristique": 0.9, "ELS quasi-permanent": 1.1}


class Donnee(Exception):
    """Donnée manquante ou incohérente : le message est montré tel quel."""


def f_(x, n=2):
    return "–" if x is None else f"{x:,.{n}f}".replace(",", " ").replace(".", ",")


def nombre(x):
    if x is None or isinstance(x, bool):
        return None
    try:
        v = float(str(x).replace(" ", "").replace("\u00a0", "").replace(",", "."))
    except ValueError:
        return None
    return v if math.isfinite(v) else None


# =====================================================================
# 2. PROFIL DE SOL
# =====================================================================
def alpha_propose(sol, em, pl):
    """Coefficient rhéologique d'après EM/pl* ; None si le tableau ne donne rien."""
    if not em or not pl or sol not in (ARGILE, LIMON, SABLE, GRAVE):
        return None
    r = em / pl
    seuils = {ARGILE: ((16, 1), (9, 2 / 3), (7, 1 / 2)), LIMON: ((14, 2 / 3), (5, 1 / 2)),
              SABLE: ((12, 1 / 2), (5, 1 / 3)), GRAVE: ((10, 1 / 3), (6, 1 / 4))}[sol]
    for s, a in seuils:
        if r > s or (r == s and s != seuils[0][0]):
            return round(a, 3)
    return None


def lire_couches(lignes):
    """Contrôle les couches et retourne une liste de dict avec toit et base."""
    out, z = [], 0.0
    lignes = [l for l in lignes if any(l.get(k) not in (None, "") for k in ("nom", "sol", "base", "pl", "em"))]
    if not lignes:
        raise Donnee("Créez au moins une couche de sol.")
    for i, l in enumerate(lignes, 1):
        nom = str(l.get("nom") or "").strip()
        if not nom:
            raise Donnee(f"Couche n° {i} : il manque le nom.")
        if l.get("sol") not in SOLS:
            raise Donnee(f"Couche « {nom} » : il manque le type de sol.")
        base = nombre(l.get("base"))
        if base is None:
            raise Donnee(f"Couche « {nom} » : il manque la profondeur de la base.")
        if base <= z + 1e-9:
            raise Donnee(f"Couche « {nom} » : sa base ({f_(base)} m) doit être plus profonde que "
                         f"la base de la couche précédente ({f_(z)} m).")
        c = dict(nom=nom, sol=l["sol"], fam=FAM[l["sol"]], toit=z, base=base, couleur=l.get("couleur"))
        for k, lib in (("pl", "pl*"), ("em", "EM"), ("alpha", "α"), ("gamma", "γ")):
            v = nombre(l.get(k))
            if v is not None and v <= 0:
                raise Donnee(f"Couche « {nom} » : {lib} doit être positif.")
            c[k] = v
        if c["alpha"] and c["alpha"] > 1:
            raise Donnee(f"Couche « {nom} » : α doit être inférieur ou égal à 1.")
        out.append(c)
        z = base
    return out


def segments(couches, essais=None):
    """Profil par tranches constantes [z0, z1]. Avec des essais, chaque essai vaut jusqu'à
    mi-distance de ses voisins DANS LA MÊME COUCHE : une tranche ne traverse jamais une limite."""
    segs = []
    for c in couches:
        # Un essai placé exactement sur une limite appartient à la couche du dessus.
        ess = [] if essais is None else sorted(
            (e for e in essais if c["toit"] < e["z"] <= c["base"] or (e["z"] == 0 == c["toit"])),
            key=lambda e: e["z"])
        if not ess:
            segs.append(dict(z0=c["toit"], z1=c["base"], c=c, pl=c["pl"], em=c["em"]))
            continue
        lim = [c["toit"]] + [(a["z"] + b["z"]) / 2 for a, b in zip(ess, ess[1:])] + [c["base"]]
        for e, a, b in zip(ess, lim, lim[1:]):
            if b > a:
                segs.append(dict(z0=a, z1=b, c=c, pl=e["pl"], em=e["em"]))
    return segs


def tranche(segs, a, b):
    """Morceaux du profil entre a et b, coupés à chaque limite : [(épaisseur, segment)]."""
    out = []
    for s in segs:
        h = min(b, s["z1"]) - max(a, s["z0"])
        if h > 1e-9:
            out.append((h, s))
    return out


def valeurs(segs, a, b, cle, lib):
    t = tranche(segs, a, b)
    for _h, s in t:
        v = s["c"][cle] if cle in ("alpha", "gamma") else s[cle]
        if v is None:
            raise Donnee(f"Il manque {lib} dans la couche « {s['c']['nom']} » "
                         f"(profil utilisé de {f_(a)} à {f_(b)} m).")
    return [(h, s["c"][cle] if cle in ("alpha", "gamma") else s[cle]) for h, s in t]


def moy(v):
    return sum(h * x for h, x in v) / sum(h for h, _x in v)


def moy_geo(v):
    return math.exp(sum(h * math.log(x) for h, x in v) / sum(h for h, _x in v))


def moy_harm(v):
    return sum(h for h, _x in v) / sum(h / x for h, x in v)


def exiger_profondeur(couches, z, pourquoi):
    fin = couches[-1]["base"]
    if fin < z - 1e-9:
        raise Donnee(f"Le profil de sol s'arrête à {f_(fin)} m. Il doit aller au moins à {f_(z)} m {pourquoi}.")


# =====================================================================
# 3. SEMELLES (NF P 94-261)
# =====================================================================
def kp_semelle(fam, de_b, b_l):
    x = min(de_b, 2.0)

    def k(p):
        a, b, c, k0 = p
        return k0 + (a + b * x) * (1 - math.exp(-c * x))
    fil, car = KP_SEMELLE[fam]
    return k(fil) * (1 - b_l) + k(car) * b_l


def phi1(d):
    return (1 - 2 * d / math.pi) ** 2


def phi2(d, de_b):
    e = math.exp(-de_b)
    return phi1(d) * (1 - e) + max(1 - 4 * d / math.pi, 0.0) ** 2 * e


def coef_i(delta, beta, d, De, B, comp, c, phi, gamma, vers_talus):
    """i_delta, i_beta et leur combinaison. comp : cohérent, frottant ou intermédiaire."""
    melange = 0.0
    if comp == "intermédiaire":
        melange = 1 - math.exp(-0.6 * c / (gamma * B * math.tan(phi)))

    def comb(coh, fro):
        return coh if comp == "cohérent" else fro if comp == "frottant" else fro + (coh - fro) * melange
    i_d = comb(phi1(delta), phi2(delta, De / B)) if delta > 0 else 1.0
    if beta > 0 and d < 8 * B:
        t = math.tan(beta)
        psi1 = 1 - beta / math.pi * (1 - d / (8 * B)) ** 2
        psi2 = 1 - 0.9 * t * (2 - t) * max(0.0, 1 - (d + De / t) / (8 * B)) ** 2
        i_b = comb(psi1, max(psi2, 0.0))
    else:
        i_b = 1.0
    return i_d, i_b, (i_d * i_b if vers_talus or delta == 0 or i_b == 1 else min(i_d, i_b))


def lambdas(forme, r):
    if forme == "Circulaire":
        return 1.0, 1.0
    r = 20 if forme == "Filante" else min(max(r, 1), 20)
    for (r0, c0, d0), (r1, c1, d1) in zip(LAMBDA, LAMBDA[1:]):
        if r <= r1:
            t = (r - r0) / (r1 - r0)
            return c0 + t * (c1 - c0), d0 + t * (d1 - d0)


def alerte_molle(segs, z, zfin, ref, objet):
    """Couche nettement plus faible sous la zone de calcul."""
    for _h, s in tranche(segs, z, zfin):
        if s["pl"] is not None and s["pl"] < 0.5 * ref:
            return (f"La couche « {s['c']['nom']} » a un pl* de {f_(s['pl'])} MPa vers {f_(max(z, s['z0']))} m, "
                    f"moins de la moitié de ple*. Vérifiez à part son poinçonnement sous {objet}.")
    return None


def calcul_semelle(couches, segs, g, charges):
    """g : forme, B, L, D, talus... ; charges : {combinaison: dict(V, H, MB, ML)} en kN, kN.m."""
    forme, avert = g.get("forme"), []
    if forme not in ("Filante", "Rectangulaire", "Circulaire"):
        raise Donnee("Choisissez la forme de la semelle.")
    B, D = nombre(g.get("B")), nombre(g.get("D"))
    if not B or B <= 0:
        raise Donnee("Il manque le diamètre de la semelle." if forme == "Circulaire" else "Il manque la largeur B.")
    if D is None or D < 0:
        raise Donnee("Il manque la profondeur D de la base de la semelle.")
    L = B
    if forme == "Rectangulaire":
        L = nombre(g.get("L"))
        if not L:
            raise Donnee("Il manque la longueur L.")
        if L < B - 1e-9:
            raise Donnee("La longueur L doit être supérieure ou égale à la largeur B.")
    if forme == "Filante":
        L = 1.0
    b_l = {"Filante": 0.0, "Circulaire": 1.0}.get(forme, B / L)
    A = math.pi * B * B / 4 if forme == "Circulaire" else B * L

    # ple* sur 1,5 B, De, kp
    hr0 = 1.5 * B
    exiger_profondeur(couches, D + hr0, "(1,5 B sous la semelle)")
    ple0 = moy_geo(valeurs(segs, D, D + hr0, "pl", "pl*"))
    if D > 0:
        haut = valeurs(segs, 0, D, "pl", "pl*")
        De = min(D, sum(h * x for h, x in haut) / ple0)
        q0 = sum(h * x for h, x in valeurs(segs, 0, D, "gamma", "γ")) / 1000
    else:
        De, q0 = 0.0, 0.0
    fams = {}
    for _h, s in tranche(segs, D, D + hr0):
        fams.setdefault(s["c"]["fam"], kp_semelle(s["c"]["fam"], De / B, b_l))
    kp = min(fams.values())
    if len(fams) > 1:
        avert.append("La zone de 1,5 B sous la semelle traverse plusieurs types de sol ("
                     + ", ".join(NOM_FAM[f] for f in fams) + ") : le kp le plus faible est retenu.")
    if De / B > 1.5:
        avert.append(f"De/B = {f_(De / B)} dépasse 1,5 : la fondation est semi-profonde, "
                     "hors du domaine normal de ce calcul.")
    fam_base = tranche(segs, D, D + hr0)[0][1]["c"]["fam"]
    if (fam_base == 0 and ple0 < 0.2) or (fam_base == 1 and ple0 < 0.3):
        avert.append(f"ple* = {f_(ple0)} MPa est très faible : le guide Cerema demande une étude particulière.")
    a = alerte_molle(segs, D, D + 8 * B, ple0, "la semelle")
    if a:
        avert.append(a)

    # Talus et sol pour l'inclinaison
    talus = bool(g.get("talus"))
    beta = d = 0.0
    if talus:
        beta, d = nombre(g.get("beta")), nombre(g.get("dist"))
        if beta is None or d is None:
            raise Donnee("Talus : il manque l'angle β ou la distance d.")
        if not 0 < beta < 45:
            raise Donnee("Talus : l'angle β doit être entre 0 et 45°.")
        if d < 0:
            raise Donnee("Talus : la distance d doit être positive.")
        beta = math.radians(beta)
    incline = any((nombre(q.get("H")) or 0) != 0 for q in charges.values())
    comp, c, phi, gam = g.get("comp"), 0.0, 0.0, 0.0
    if incline or talus:
        if comp not in ("cohérent", "frottant", "intermédiaire"):
            raise Donnee("Charge inclinée ou talus : choisissez le comportement du sol "
                         "(cohérent, frottant ou intermédiaire).")
        if comp == "intermédiaire":
            c, phi = nombre(g.get("c")), nombre(g.get("phi"))
            if c is None or not phi:
                raise Donnee("Sol intermédiaire : il manque c' ou φ'.")
            phi = math.radians(phi)
            gam = moy(valeurs(segs, D, D + hr0, "gamma", "γ"))
    if incline:
        avert.append("Le glissement n'est pas vérifié ici : la charge horizontale ne sert qu'à réduire la portance.")

    # Portance
    res = []
    for nom, (grv, lim_c, lim) in COMBI_S.items():
        q = charges.get(nom) or {}
        V = nombre(q.get("V"))
        if V is None:
            if any(nombre(q.get(k)) for k in ("H", "MB", "ML")):
                raise Donnee(f"{nom} : il manque la charge verticale V.")
            continue
        if V <= 0:
            raise Donnee(f"{nom} : V doit être positif (la traction n'est pas traitée).")
        V, H = V / 1000, abs(nombre(q.get("H")) or 0) / 1000
        eB = abs(nombre(q.get("MB")) or 0) / 1000 / V
        eL = abs(nombre(q.get("ML")) or 0) / 1000 / V if forme != "Filante" else 0.0
        if forme == "Circulaire":
            e = math.hypot(eB, eL)
            ie, lim = 1 - 2 * e / B, lim_c
            x = min(2 * e / B, 1)
            Aeff = B * B / 2 * (math.acos(x) - x * math.sqrt(1 - x * x))
            heff = 8 / 3 * (B - 2 * e)
        else:
            rB, rL = 1 - 2 * eB / B, 1 - 2 * eL / L if forme == "Rectangulaire" else 1.0
            ie = rB * rL if min(rB, rL) > 0 else min(rB, rL)
            Aeff = A * max(rB, 0) * max(rL, 0)
            heff = 3 * (B - 2 * eB)
            if forme == "Rectangulaire":
                heff = min(heff, 3 * (L - 2 * eL))
        r = dict(nom=nom, V=V, eB=eB, eL=eL, ie=ie, lim=lim, ok_e=ie >= lim - 1e-9)
        if ie <= 0:
            r.update(hr=None, ple=None, i_d=None, i_b=None, i=None, qnet=0.0, Aeff=0.0, R0=A * q0,
                     Rvd=0.0, taux=math.inf, ok=False)
            res.append(r)
            continue
        hr = min(hr0, heff) if nom.startswith("ELU") else hr0
        ple = moy_geo(valeurs(segs, D, D + hr, "pl", "pl*"))
        delta = math.atan(H / V)
        i_d, i_b, i = coef_i(delta, beta, d, De, B, comp, c / 1000, phi, gam / 1000, bool(g.get("vers_talus", True)))
        qnet = kp * ple * i
        Rvd = Aeff * qnet / (G_RDV * grv)
        net = max(V - A * q0, 0.0)
        taux = net / Rvd if Rvd > 0 else math.inf
        r.update(hr=hr, ple=ple, i_d=i_d, i_b=i_b, i=i, qnet=qnet, Aeff=Aeff, R0=A * q0, Rvd=Rvd,
                 grv=grv, taux=taux, ok=taux <= 1 + 1e-9)
        res.append(r)
    if not res:
        raise Donnee("Entrez au moins une charge verticale V.")

    out = dict(type="Semelle", forme=forme, B=B, L=None if forme == "Filante" else L, D=D, A=A, q0=q0, hr0=hr0,
               ple=ple0, De=De, kp=kp, combis=res, avert=avert, tass=None, tass_msg=None)
    qp = next((r for r in res if r["nom"] == "ELS quasi-permanent"), None)
    if qp is None:
        out["tass_msg"] = "Tassement non calculé : il manque la charge ELS quasi-permanente."
    else:
        try:
            out["tass"] = tassement_semelle(couches, segs, forme, B, L, D, qp["V"] / A, q0,
                                            bool(g.get("surface")), avert)
        except Donnee as e:
            out["tass_msg"] = f"Tassement non calculé. {e}"
    return out


def tassement_semelle(couches, segs, forme, B, L, D, q, q0, surface, avert):
    exiger_profondeur(couches, D + 2.5 * B, "(2,5 B sous la semelle) pour le tassement")
    fin = couches[-1]["base"] - D

    def E(a, b):
        return moy_harm(valeurs(segs, D + a * B, D + b * B, "em", "EM"))
    E1, E2, E35 = E(0, 0.5), E(0.5, 1), E(1, 2.5)
    E68 = E(2.5, 4) if fin >= 4 * B - 1e-9 else None
    E916 = E(4, 8) if E68 and fin >= 8 * B - 1e-9 else None
    if E916:
        inv = 0.25 / E1 + 0.30 / E2 + 0.25 / E35 + 0.10 / E68 + 0.10 / E916
        zmax = 8 * B
    elif E68:
        inv, zmax = 0.25 / E1 + 0.30 / E2 + 0.25 / E35 + 0.20 / E68, 4 * B
    else:
        inv, zmax = 0.25 / E1 + 0.30 / E2 + 0.45 / E35, 2.5 * B
    if not E916:
        avert.append(f"Le profil ne couvre pas 8 B sous la semelle ({f_(D + 8 * B)} m). Le tassement suppose que "
                     "le sol plus profond est au moins aussi raide que le dernier niveau connu.")
    Ed = 1 / inv
    ac = moy(valeurs(segs, D, D + B / 2, "alpha", "α"))
    ad = moy(valeurs(segs, D, D + zmax, "alpha", "α"))
    lc, ld = lambdas(forme, L / B)
    p = max(q - q0, 0.0)
    if q <= q0:
        avert.append("La charge quasi-permanente ne dépasse pas le poids des terres enlevées : tassement de Ménard nul.")
    k = 1.2 if surface else 1.0
    sc = k * ac / (9 * E1) * p * lc * B * 1000
    sd = k * 2 / (9 * Ed) * p * B0 * (ld * B / B0) ** ad * 1000
    if D < B and not surface:
        avert.append("D est inférieur à B. Pour une fondation posée près de la surface, la méthode ajoute 20 % "
                     "au tassement : cochez cette option si c'est votre cas.")
    return dict(E1=E1, E2=E2, E35=E35, E68=E68, E916=E916, Ed=Ed, ac=ac, ad=ad, lc=lc, ld=ld,
                q=q, p=p, sc=sc, sd=sd, s=sc + sd, k=k)


# =====================================================================
# 4. PIEUX (NF P 94-262, compression, pieu isolé)
# =====================================================================
def fsol(fam, pl):
    a, b, c = FSOL[fam]
    return (a * pl + b) * (1 - math.exp(-c * pl))


def calcul_pieu(couches, segs, g, charges):
    avert = []
    cat = g.get("cat")
    if cat not in PIEUX:
        raise Donnee("Choisissez le type de pieu.")
    nom_p, classe, alphas, qsmax = PIEUX[cat]
    B, D = nombre(g.get("B")), nombre(g.get("D"))
    if not B or B <= 0:
        raise Donnee("Il manque le diamètre B du pieu.")
    if not D or D <= 0:
        raise Donnee("Il manque la profondeur D de la pointe.")
    zt = nombre(g.get("zt")) or 0.0
    if not 0 <= zt < D:
        raise Donnee("Le début du frottement doit être entre 0 et la profondeur de la pointe.")
    pointe = bool(g.get("pointe")) if classe == 8 else True
    Ab, Ps = math.pi * B * B / 4, math.pi * B

    # Pointe
    a = max(B / 2, 0.5)
    exiger_profondeur(couches, D + 3 * a, "(3a sous la pointe)")
    port = tranche(segs, D, D + 3 * a)[0][1]["c"]           # à une limite exacte : couche du dessous
    h = D - port["toit"]
    b = min(a, h)
    ple = moy(valeurs(segs, D - b, D + 3 * a, "pl", "pl*"))
    Def = sum(h_ * x for h_, x in valeurs(segs, max(0, D - 10 * B), D, "pl", "pl*")) / ple
    kpms = {s["c"]["fam"]: KPMAX[classe][s["c"]["fam"]] for _h, s in tranche(segs, D - b, D + 3 * a)}
    kpm = min(kpms.values())
    if len(kpms) > 1:
        avert.append("La zone de la pointe traverse plusieurs types de sol ("
                     + ", ".join(NOM_FAM[f] for f in kpms) + ") : le kpmax le plus faible est retenu.")
    kp = 1 + (kpm - 1) * min(Def / B / 5, 1)
    qb = kp * ple
    Rb = Ab * qb if pointe else 0.0
    if classe == 8 and not pointe:
        avert.append("Micropieu : la pointe n'est pas comptée, comme l'indique le guide Cerema.")
    mini = 1.5 if B > 0.5 else 3 * B
    if pointe and h < mini - 1e-9:
        avert.append(f"Le pieu n'entre que de {f_(h)} m dans « {port['nom']} ». "
                     f"Il faut normalement au moins {f_(mini)} m.")
    if Def / B < 5 and pointe:
        avert.append(f"Def/B = {f_(Def / B, 1)} est inférieur à 5 : kp est réduit.")
    al = alerte_molle(segs, D, min(D + max(10 * B, 3 * a), couches[-1]["base"]), ple, "la pointe")
    if al and pointe:
        avert.append(al)

    # Frottement : tranche par tranche, coupée aux limites de couches et à 25 m de la pointe
    lignes, Rs, traverse = [], 0.0, set()
    if D > 25:
        avert.append("Pieu de plus de 25 m : le frottement est divisé par deux à plus de 25 m au-dessus de la pointe.")
    valeurs(segs, zt, D, "pl", "pl*")
    zones = [(zt, D, 1.0)] if D - 25 <= zt else [(zt, D - 25, 0.5), (D - 25, D, 1.0)]
    for z0, z1, red in zones:
        for ep, s in tranche(segs, z0, z1):
            c, al_ = s["c"], alphas[s["c"]["fam"]]
            i_q = {ARGILE: 0, LIMON: 1, SABLE: 2, GRAVE: 2, CRAIE: 3, MARNE: 4, ROCHE: 5}[c["sol"]]
            qm = qsmax[i_q]
            fs = fsol(c["fam"], s["pl"])
            if al_ is None or qm is None:
                qs = 0.0
                m = (f"« {c['nom']} » : la norme ne donne pas de frottement pour ce pieu dans ce sol. "
                     "Le frottement y est pris égal à zéro.")
                if m not in avert:
                    avert.append(m)
            else:
                qs = min(al_ * fs, qm / 1000) * red
                traverse.add(c["fam"])
            top = max(z0, s["z0"])
            lignes.append(dict(couche=c["nom"], z0=top, z1=top + ep, ep=ep, pl=s["pl"], em=s["em"], fam=c["fam"],
                               alpha=al_, fsol=fs, qsmax=qm, qs=qs, Rs=Ps * ep * qs))
            Rs += Ps * ep * qs

    # Coefficient de modèle
    concernes = traverse | ({port["fam"]} if pointe else set())
    if cat in (10, 19, 20):
        g1 = 2.0 if concernes & {0, 2, 3} else 1.4
    else:
        g1 = 1.4 if 2 in concernes else 1.15
    g2 = 1.1
    Rbk, Rsk = Rb / (g1 * g2), Rs / (g1 * g2)
    refoule = classe in (3, 4)
    cb = 0.7 if refoule else 0.5
    Rck, Rcr = Rbk + Rsk, cb * Rbk + 0.7 * Rsk
    res = []
    for nom, gam in COMBI_P.items():
        V = nombre((charges.get(nom) or {}).get("V"))
        if V is None:
            continue
        if V <= 0:
            raise Donnee(f"{nom} : V doit être positif (la traction n'est pas traitée).")
        Rd = (Rck if nom.startswith("ELU") else Rcr) / gam
        taux = V / 1000 / Rd if Rd > 0 else math.inf
        res.append(dict(nom=nom, V=V / 1000, Rd=Rd, gam=gam, taux=taux, ok=taux <= 1 + 1e-9))
    if not res:
        raise Donnee("Entrez au moins une charge verticale V.")
    Rd_tous = {n: (Rck if n.startswith("ELU") else Rcr) / x for n, x in COMBI_P.items()}
    out = dict(type="Pieu", cat=cat, nom_p=nom_p, classe=classe, B=B, D=D, zt=zt, Ab=Ab, Ps=Ps, a=a, b=b, h=h,
               porteuse=port["nom"], ple=ple, Def=Def, kpmax=kpm, kp=kp, qb=qb, Rb=Rb, Rs=Rs, lignes=lignes,
               g1=g1, g2=g2, Rbk=Rbk, Rsk=Rsk, Rck=Rck, Rcr=Rcr, cb=cb, combis=res, Rd_tous=Rd_tous,
               pointe=pointe, avert=avert, tass=None, tass_msg=None)

    qp = next((r for r in res if r["nom"] == "ELS quasi-permanent"), None)
    Ep = nombre(g.get("Ep"))
    if qp is None:
        out["tass_msg"] = "Tassement non calculé : il manque la charge ELS quasi-permanente."
    elif not Ep or Ep <= 0:
        out["tass_msg"] = "Tassement non calculé : il manque le module E du pieu."
    else:
        try:
            em_p = moy_harm(valeurs(segs, D, D + 3 * a, "em", "EM"))
            valeurs(segs, zt, D, "em", "EM")
            t = tassement_pieu(lignes, port["fam"], em_p, qb if pointe else 0.0, B, Ab, Ps, zt, D, Ep, qp["V"])
            if t is None:
                out["tass_msg"] = "Tassement non calculé : la charge dépasse la résistance limite du pieu."
            else:
                out["tass"] = t
                fluage = cb * Rb + 0.7 * Rs
                if qp["V"] > 0.7 * fluage:
                    avert.append("La charge quasi-permanente dépasse 70 % de la charge de fluage : "
                                 "le tassement de Frank et Zhao est hors de son domaine de validité.")
        except Donnee as e:
            out["tass_msg"] = f"Tassement non calculé. {e}"
    return out


def mobilise(k, lim, w):
    """Loi de Frank et Zhao : pente k jusqu'à lim/2, k/5 jusqu'à lim, puis palier."""
    if lim <= 0:
        return 0.0
    w1 = lim / 2 / k
    return k * w if w <= w1 else min(lim, lim / 2 + k / 5 * (w - w1))


def tassement_pieu(lignes, fam_p, em_p, qb, B, Ab, Ps, zt, D, Ep, Q):
    """Transfert de charge, de la pointe vers la tête. Retourne le tassement en tête (mm)."""
    kt = lambda fam: 0.8 if fam == 1 else 2.0
    kq = (4.8 if fam_p == 1 else 11.0) * em_p / B
    pas = []
    for l in reversed(lignes):
        n = max(1, math.ceil(l["ep"] / 0.1))
        pas += [(l["ep"] / n, kt(l["fam"]) * l["em"] / B, l["qs"])] * n

    def tete(wp):
        N, w = Ab * mobilise(kq, qb, wp), wp
        for dz, k, qs in pas:
            wm = w + N * dz / 2 / (Ep * Ab)                    # déplacement au milieu, corrigé une fois
            wm = w + (N + Ps * dz / 4 * mobilise(k, qs, wm)) * dz / 2 / (Ep * Ab)
            dN = Ps * dz * mobilise(k, qs, wm)
            w += (N + dN / 2) * dz / (Ep * Ab)
            N += dN
        return N, w + N * zt / (Ep * Ab)                       # partie sans frottement
    lo, hi = 0.0, 1e-4
    if tete(0.0)[0] > Q:
        return None
    while tete(hi)[0] < Q:
        hi *= 2
        if hi > 2 * B:
            return None
    for _i in range(80):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if tete(m)[0] < Q else (lo, m)
    N, w = tete(hi)
    Np = Ab * mobilise(kq, qb, hi)
    return dict(s=w * 1000, sp=hi * 1000, Np=Np, Ns=N - Np, em_p=em_p, kq=kq, Q=Q)


def calculer(an):
    """Point d'entrée : an = analyse complète (dict). Lève Donnee si une donnée manque."""
    couches = lire_couches(an["couches"])
    essais = None
    if an.get("mode") == "essais":
        essais = lire_essais_table(an.get("essais") or [], an.get("sondage"))
        if not any(couches[0]["toit"] <= e["z"] <= couches[-1]["base"] for e in essais):
            raise Donnee("Aucun essai ne tombe dans la profondeur de vos couches.")
    segs = segments(couches, essais)
    f = calcul_semelle if an["type"] == "Semelle" else calcul_pieu
    r = f(couches, segs, an["geo"], an["charges"])
    if essais is not None:
        vides = [c["nom"] for c in couches if not any(c["toit"] < e["z"] <= c["base"] or e["z"] == 0 == c["toit"] for e in essais)]
        if vides:
            r["avert"].append("Aucun essai dans : " + ", ".join(vides) + ". Les pl* et EM du tableau des couches y sont utilisés.")
    r["couches"], r["segs"] = couches, segs
    r["taux"] = max(c["taux"] for c in r["combis"])
    r["ok"] = all(c["ok"] and c.get("ok_e", True) for c in r["combis"])
    return r


# =====================================================================
# 5. ESSAIS PRESSIOMÉTRIQUES (tableau et import Excel)
# =====================================================================
def lire_essais_table(lignes, sondage):
    out = []
    for i, l in enumerate(lignes, 1):
        z, pl, em = (nombre(l.get(k)) for k in ("z", "pl", "em"))
        if z is None and pl is None and em is None:
            continue
        s = str(l.get("sondage") or "").strip()
        if sondage and s != sondage:
            continue
        if z is None or pl is None:
            raise Donnee(f"Essai n° {i} : il manque la profondeur ou pl*.")
        if pl <= 0 or (em is not None and em <= 0) or z < 0:
            raise Donnee(f"Essai n° {i} : profondeur, pl* et EM doivent être positifs.")
        out.append(dict(z=z, pl=pl, em=em))
    if not out:
        raise Donnee("Entrez au moins un essai pressiométrique, ou choisissez « Une valeur par couche ».")
    return out


def _norme(t):
    import unicodedata
    t = unicodedata.normalize("NFD", str(t or "")).lower()
    return "".join(ch for ch in t if ch.isalnum() or ch == "*")


def importer_essais(octets):
    """Cherche dans chaque feuille une ligne d'en-têtes avec profondeur, Pl* et Em."""
    for _nom, df in pd.read_excel(io.BytesIO(octets), sheet_name=None, header=None).items():
        for i in range(min(len(df), 25)):
            t = [_norme(x) for x in df.iloc[i]]

            def col(test):
                return next((j for j, x in enumerate(t) if test(x)), None)
            z = col(lambda x: x.startswith("prof") or x in ("z", "zm"))
            pl = col(lambda x: x.startswith("pl*"))
            pl = pl if pl is not None else col(lambda x: x in ("pl", "plmpa") or x.startswith("pressionlimite"))
            em = col(lambda x: x in ("em", "emmpa") or x.startswith("module"))
            if z is None or pl is None:
                continue
            so = col(lambda x: "sondage" in x)
            out, nom = [], ""
            for _k, r in df.iloc[i + 1:].iterrows():
                if so is not None and not pd.isna(r.iloc[so]):
                    nom = str(r.iloc[so]).strip()
                v = [nombre(r.iloc[j]) if j is not None else None for j in (z, pl, em)]
                if v[0] is not None and v[1] is not None:
                    out.append(dict(sondage=nom, z=v[0], pl=v[1], em=v[2]))
            if out:
                return out, "*" in t[pl]
    raise Donnee("Je n'ai pas trouvé de tableau avec les colonnes « Profondeur », « Pl* » et « Em ».")


# =====================================================================
# 6. DESSIN ET EXPORT EXCEL
# =====================================================================
COULEURS = {"Jaune": "#F6E27A", "Orange": "#F2B26B", "Marron": "#B98A5E", "Rouge": "#D98880", "Rose": "#EBB8C8",
            "Vert": "#A9CF9A", "Bleu": "#A5C8E4", "Violet": "#C3B1DC", "Gris": "#C4C7CC", "Beige": "#E6D9BE"}


def dessin(r):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle
    B, D = r["B"], r["D"]
    semelle = r["type"] == "Semelle"
    zfin = min(r["couches"][-1]["base"], D + 8 * B if semelle else D + max(10 * B, 5))
    fig = Figure(figsize=(8.6, 6), layout="constrained")
    ax, ap = fig.subplots(1, 2, sharey=True, width_ratios=[3, 1.5])
    w = max(2.2 * B, zfin * 0.3) if semelle else max(4 * B, zfin * 0.22)
    for c in r["couches"]:
        if c["toit"] >= zfin:
            break
        b = min(c["base"], zfin)
        ax.add_patch(Rectangle((-w, c["toit"]), 2 * w, b - c["toit"], fc=COULEURS.get(c["couleur"], "#EEEEEE"),
                               ec="#555", lw=0.7))
        ax.text(-w * 0.97, (c["toit"] + b) / 2, c["nom"], va="center", ha="left", fontsize=9,
                bbox=dict(fc="white", ec="none", alpha=0.7, pad=1.5))
    if semelle:
        ep = min(0.35 * B, D) if D > 0 else 0.25 * B
        ax.add_patch(Rectangle((-B / 2, D - ep), B, ep, fc="#6B7280", ec="black"))
        ax.plot([-B / 2 * 1.15, B / 2 * 1.15], [D + r["hr0"]] * 2, "k--", lw=1)
        ax.text(B / 2 * 1.2, D + r["hr0"], "1,5 B", fontsize=9, va="center")
    else:
        ax.add_patch(Rectangle((-B / 2, 0), B, D, fc="#6B7280", ec="black"))
        ax.plot([-B, B], [D + 3 * r["a"]] * 2, "k--", lw=1)
        ax.text(B * 1.1, D + 3 * r["a"], "D + 3a", fontsize=9, va="center")
    ax.set(xlim=(-w, w), ylim=(zfin, min(0, D - B) if semelle and D == 0 else 0), ylabel="Profondeur (m)")
    ax.set_xticks([])
    xs, zs = [], []
    for s in r["segs"]:
        if s["pl"] is not None and s["z0"] < zfin:
            xs += [s["pl"]] * 2
            zs += [s["z0"], min(s["z1"], zfin)]
    ap.plot(xs, zs, color="#1D4ED8", lw=2)
    ap.set(xlabel="pl* (MPa)", xlim=(0, max(xs) * 1.15))
    ap.grid(alpha=0.3)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130)
    return buf.getvalue()


def tableau_combis(r):
    rows = []
    for c in r["combis"]:
        d = {"Combinaison": c["nom"], "V (kN)": f_(c["V"] * 1000, 0)}
        if r["type"] == "Semelle":
            d.update({"V − R0 (kN)": f_(max(c["V"] - c["R0"], 0) * 1000, 0), "Résistance Rv;d (kN)": f_(c["Rvd"] * 1000, 0)})
        else:
            d["Résistance (kN)"] = f_(c["Rd"] * 1000, 0)
        d["Taux"] = "–" if math.isinf(c["taux"]) else f_(c["taux"] * 100, 0) + " %"
        d["Portance"] = "Vérifiée" if c["ok"] else "NON VÉRIFIÉE"
        if r["type"] == "Semelle":
            d["Excentrement"] = "Vérifié" if c["ok_e"] else "NON VÉRIFIÉ"
        rows.append(d)
    return rows


def details(r):
    """Étapes du calcul : [(grandeur, valeur, unité)]."""
    if r["type"] == "Semelle":
        d = [("Contrainte initiale q0 à la base", f_(r["q0"] * 1000, 1), "kPa"),
             ("ple* sur 1,5 B (moyenne géométrique)", f_(r["ple"], 3), "MPa"),
             ("Encastrement équivalent De", f_(r["De"]), "m"), ("De/B", f_(r["De"] / r["B"]), ""),
             ("Facteur de portance kp", f_(r["kp"], 3), "")]
        for c in r["combis"]:
            n = c["nom"]
            d += [(f"{n} : 1 − 2e/B (limite {f_(c['lim'], 3)})", f_(c["ie"], 3), "")]
            if c["ple"]:
                d += [(f"{n} : ple* sur hr = {f_(c['hr'])} m", f_(c["ple"], 3), "MPa"),
                      (f"{n} : coefficient iδβ (iδ = {f_(c['i_d'], 3)} ; iβ = {f_(c['i_b'], 3)})", f_(c["i"], 3), ""),
                      (f"{n} : contrainte nette qnet", f_(c["qnet"] * 1000, 0), "kPa"),
                      (f"{n} : surface comprimée A'", f_(c["Aeff"]), "m²"),
                      (f"{n} : Rv;d = A'·qnet / (1,2 × {f_(c['grv'], 1)})", f_(c["Rvd"] * 1000, 0), "kN")]
        t = r["tass"]
        if t:
            d += [("Contrainte nette q − q0 (quasi-permanent)", f_(t["p"] * 1000, 1), "kPa"),
                  ("Ec = E1", f_(t["E1"], 1), "MPa"), ("E2", f_(t["E2"], 1), "MPa"), ("E3,5", f_(t["E35"], 1), "MPa"),
                  ("E6,8", f_(t["E68"], 1), "MPa"), ("E9,16", f_(t["E916"], 1), "MPa"), ("Ed", f_(t["Ed"], 1), "MPa"),
                  ("α moyen sous B/2 (pour sc)", f_(t["ac"], 3), ""), ("α moyen en profondeur (pour sd)", f_(t["ad"], 3), ""),
                  ("λc ; λd", f"{f_(t['lc'])} ; {f_(t['ld'])}", ""), ("Tassement sphérique sc", f_(t["sc"], 1), "mm"),
                  ("Tassement déviatorique sd", f_(t["sd"], 1), "mm"), ("Tassement total", f_(t["s"], 1), "mm")]
        return d
    d = [("Section Ab", f_(r["Ab"], 3), "m²"), ("Couche porteuse", r["porteuse"], ""),
         ("Encastrement dans la couche porteuse", f_(r["h"]), "m"),
         (f"ple* de D − {f_(r['b'])} à D + {f_(3 * r['a'])} m", f_(r["ple"], 3), "MPa"),
         ("Def", f_(r["Def"]), "m"), ("Def/B", f_(r["Def"] / r["B"], 1), ""), ("kpmax", f_(r["kpmax"]), ""),
         ("kp", f_(r["kp"], 3), ""), ("Rb, résistance de pointe", f_(r["Rb"] * 1000, 0), "kN"),
         ("Rs, résistance de frottement", f_(r["Rs"] * 1000, 0), "kN"),
         ("Coefficients de modèle γRd1 × γRd2", f"{f_(r['g1'])} × {f_(r['g2'], 1)}", ""),
         ("Rb;k ; Rs;k", f"{f_(r['Rbk'] * 1000, 0)} ; {f_(r['Rsk'] * 1000, 0)}", "kN"),
         (f"Fluage Rc;cr;k = {f_(r['cb'], 1)} Rb;k + 0,7 Rs;k", f_(r["Rcr"] * 1000, 0), "kN")]
    d += [(f"Rc;d {n}", f_(v * 1000, 0), "kN") for n, v in r["Rd_tous"].items()]
    t = r["tass"]
    if t:
        d += [("Charge reprise par la pointe (quasi-permanent)", f_(t["Np"] * 1000, 0), "kN"),
              ("Tassement en pointe", f_(t["sp"], 1), "mm"), ("Tassement en tête", f_(t["s"], 1), "mm")]
    return d


def tableau_qs(r):
    return [{"Couche": l["couche"], "De (m)": f_(l["z0"]), "À (m)": f_(l["z1"]), "pl* (MPa)": f_(l["pl"]),
             "α pieu-sol": f_(l["alpha"]), "fsol (kPa)": f_(l["fsol"] * 1000, 1), "qs max (kPa)": f_(l["qsmax"], 0),
             "qs (kPa)": f_(l["qs"] * 1000, 1), "Rs (kN)": f_(l["Rs"] * 1000, 0)} for l in r["lignes"]]


def excel(analyses):
    """analyses : [(nom, données, résultat)] ; une feuille par analyse, avec bordures."""
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    wb = Workbook()
    wb.remove(wb.active)
    trait = Side(style="thin", color="999999")
    bord = Border(left=trait, right=trait, top=trait, bottom=trait)

    def ecrire(c, v):
        """Les nombres restent des nombres dans Excel."""
        x = nombre(v) if isinstance(v, str) else None
        c.value = sur(v) if x is None else x
        if x is not None:
            n = len(v.split(",")[1]) if "," in v else 0
            c.number_format = "#,##0" + ("." + "0" * n if n else "")
            c.alignment = Alignment(horizontal="right")

    def sur(v):          # un nom qui commence par = ne doit pas devenir une formule
        return "'" + v if isinstance(v, str) and v[:1] in ("=", "+", "@") else v
    for i, (nom, an, r) in enumerate(analyses, 1):
        propre = "".join(ch for ch in nom if ch not in r"[]:*?/\'")[:26].strip() or "Analyse"
        ws = wb.create_sheet(f"{i}. {propre}")
        ws.sheet_view.showGridLines = False
        k = [1]

        def titre(t, taille=12):
            ws.cell(k[0], 1, sur(t)).font = Font(bold=True, size=taille)
            k[0] += 1

        def table(rows):
            if not rows:
                return
            for j, h in enumerate(rows[0], 1):
                c = ws.cell(k[0], j, h)
                c.font, c.fill, c.border = Font(bold=True), PatternFill("solid", fgColor="DDE5EE"), bord
                c.alignment = Alignment(wrap_text=True, vertical="center")
            k[0] += 1
            for row in rows:
                for j, v in enumerate(row.values(), 1):
                    c = ws.cell(k[0], j)
                    ecrire(c, v)
                    c.border = bord
                    if isinstance(v, str) and v.startswith("NON"):
                        c.font = Font(bold=True, color="B00020")
                k[0] += 1
            k[0] += 1
        titre(f"{nom} : {'semelle, NF P 94-261' if r['type'] == 'Semelle' else 'pieu, NF P 94-262'}", 14)
        if r["type"] == "Semelle":
            dim = f"{r['forme']}, B = {f_(r['B'])} m" + (f", L = {f_(r['L'])} m" if r["forme"] == "Rectangulaire" else "") \
                  + f", D = {f_(r['D'])} m" + (". Charges par mètre." if r["forme"] == "Filante" else "")
        else:
            dim = f"{r['nom_p']} (catégorie {r['cat']}), B = {f_(r['B'])} m, pointe à {f_(r['D'])} m"
        titre(dim, 11)
        k[0] += 1
        titre("Couches")
        table([{"Couche": c["nom"], "Sol": c["sol"], "De (m)": f_(c["toit"]), "À (m)": f_(c["base"]), "pl* (MPa)": f_(c["pl"]),
                "EM (MPa)": f_(c["em"], 1), "α": f_(c["alpha"], 3), "γ (kN/m³)": f_(c["gamma"], 1)} for c in r["couches"]])
        if an.get("mode") == "essais":
            titre("Profil pressiométrique utilisé")
            table([{"Couche": s["c"]["nom"], "De (m)": f_(s["z0"]), "À (m)": f_(s["z1"]), "pl* (MPa)": f_(s["pl"]),
                    "EM (MPa)": f_(s["em"], 1)} for s in r["segs"]])
        titre("Charges à la base" if r["type"] == "Semelle" else "Charges en tête")
        table([{"Combinaison": n, **{x: f_(nombre(q.get(kk)), 0) for kk, x in
               (("V", "V (kN)"), ("H", "H (kN)"), ("MB", "MB (kN.m)"), ("ML", "ML (kN.m)"))}}
               for n, q in an["charges"].items() if nombre(q.get("V")) is not None])
        titre("Résultats")
        table(tableau_combis(r))
        titre(f"Tassement : {f_(r['tass']['s'], 1)} mm" if r["tass"] else r["tass_msg"] or "")
        k[0] += 1
        if r["type"] == "Pieu":
            titre("Frottement par couche")
            table(tableau_qs(r))
        image_l = k[0]
        titre("Détail du calcul")
        table([{"Grandeur": a, "Valeur": b, "Unité": c} for a, b, c in details(r)])
        if r["avert"]:
            titre("À vérifier")
            for a in r["avert"]:
                ws.cell(k[0], 1, a)
                k[0] += 1
        ws.column_dimensions["A"].width = 58
        for col in "BCDEFGHIJ":
            ws.column_dimensions[col].width = 17
        img = Image(io.BytesIO(dessin(r)))
        img.width, img.height = 620, 432
        ws.add_image(img, f"E{image_l}")
        ws.page_setup.orientation, ws.page_setup.fitToHeight = "landscape", 0
        ws.sheet_properties.pageSetUpPr.fitToPage = True
    b = io.BytesIO()
    wb.save(b)
    return b.getvalue()


# =====================================================================
# 7. INTERFACE
# =====================================================================
COL_C = {"nom": "Nom", "couleur": "Couleur", "sol": "Type de sol", "base": "Base (m)", "pl": "pl* (MPa)",
         "em": "EM (MPa)", "alpha": "α", "gamma": "γ (kN/m³)"}
COL_E = {"sondage": "Sondage", "z": "Profondeur (m)", "pl": "pl* (MPa)", "em": "EM (MPa)"}

METHODE = """
**Semelles (NF P 94-261)**
- ple* : moyenne géométrique de pl* sur 1,5 B sous la semelle, hauteur réduite à l'ELU si la charge est très excentrée.
- Portance : V − R0 ≤ A'·kp·ple*·iδβ / (1,2·γR;v), avec γR;v = 1,4 (ELU), 1,2 (accidentel) et 2,3 (ELS).
- Si plusieurs types de sol se trouvent dans cette zone, le kp le plus faible est retenu.
- Tassement de Ménard : s = sc + sd, avec les modules moyens par tranche jusqu'à 8 B. Pour sc, α est la moyenne sous B/2 ;
  pour sd, la moyenne en profondeur. Un autre logiciel peut utiliser un seul α moyen.

**Pieux (NF P 94-262)**, pieu isolé circulaire en compression
- Pointe : Rb = Ab·kp·ple*. Frottement : qs = α·fsol(pl*), limité à qs max, couche par couche.
- ELU : (Rb;k + Rs;k)/γ. ELS : charge de fluage 0,5 Rb;k + 0,7 Rs;k, ou 0,7 Rb;k + 0,7 Rs;k pour les pieux vissés et battus.
- Catégories 10, 19 et 20 : γRd1 = 2,0 dès que le pieu travaille dans des argiles, craies ou marnes, sinon 1,4.
- Craie : γRd1 = 1,4 dès que le pieu travaille dans la craie.
- Tassement : lois de Frank et Zhao, avec EM et le module E du pieu.

**Non traité :** glissement, traction, groupe de pieux, frottement négatif, charges horizontales sur pieu, séisme,
résistance du béton, micropieux types I et II, tubes ouverts, profilés H, palplanches et pieux vibrofoncés.

**Sources des coefficients :** guides Cerema
[fondations superficielles](https://piles.cerema.fr/IMG/pdf/cerema_guide_methodologique_eurocode7_application_aux__fondations_superficielles__nf_p94-261__decembre_2015_cle27e8f2-1.pdf) et
[fondations profondes](https://piles.cerema.fr/IMG/pdf/cerema_guide_methodologique_eurocode7_application_aux__fondations_profondes__nf_p94-262__decembre_2014_cle737925-1.pdf),
notices Terrasol [FONDSUP](https://terrasol.setec.fr/wp-content/uploads/sites/12/2025/03/Foxtav4-Manuelutilisateur-PartieC.1-FONDSUP-IndAJuillet2020.pdf) et
[FONDPROF](https://terrasol.setec.fr/wp-content/uploads/sites/12/2025/03/Foxtav4-Manuelutilisateur-PartieC.2-FONDPROF-IndAJuillet2020.pdf),
[article sur Frank et Zhao](https://www.cfmr-roches.org/sites/default/files/jngg/176.pdf).

Un ingénieur doit valider chaque résultat avant utilisation.
"""


def analyse_vide(nom="Analyse 1"):
    return dict(nom=nom, type="Semelle", mode="couches", couches=[], essais=[], sondage=None, geo={}, charges={})


def main():
    import streamlit as st
    st.set_page_config(page_title="Fondations au pressiomètre", layout="wide")
    ss = st.session_state
    if "ans" not in ss:
        ss.ans, ss.cur, ss.n, ss.res, ss.rev = {1: analyse_vide()}, 1, 1, {}, 0

    def vider_widgets():
        """Les champs sont recréés à partir des données enregistrées."""
        ss.rev += 1

    st.title("Fondations au pressiomètre")
    st.caption("Portance et tassement des semelles (NF P 94-261) et des pieux (NF P 94-262)")

    # --- Fichier -------------------------------------------------------
    with st.sidebar:
        st.header("Projet")
        up = st.file_uploader("Ouvrir un projet enregistré", type=["json"], key="ouvrir")
        if up is not None and ss.get("lu") != up.file_id:
            ss.lu = up.file_id
            try:
                lus = json.loads(up.getvalue())["analyses"]
                neuf = {i: {**analyse_vide(), **a} for i, a in enumerate(lus, 1)}
                if not neuf or any(a["type"] not in ("Semelle", "Pieu") for a in neuf.values()):
                    raise ValueError
                ss.ans, ss.cur, ss.n, ss.res = neuf, 1, len(neuf), {}
                vider_widgets()
                st.rerun()
            except (ValueError, KeyError, TypeError):
                st.error("Ce fichier n'est pas un projet de cette application.")
        zone_enreg = st.container()

    # --- Analyses ------------------------------------------------------
    ids = list(ss.ans)
    ss.ans[ss.cur]["nom"] = ss.get(f"{ss.rev}_{ss.cur}_nom") or ss.ans[ss.cur]["nom"]

    def valide(i):
        x = ss.res.get(i)
        return x[1] if x and x[0] == json.dumps(ss.ans[i], sort_keys=True) else None

    def etiquette(i):
        r = valide(i)
        return ss.ans[i]["nom"] + ("" if r is None else "  ✅" if r["ok"] else "  ❌")

    c1, c2, c3 = st.columns([6, 1.6, 1.3], vertical_alignment="bottom")
    # La clé suit les étiquettes : sinon Streamlit perd la sélection quand un nom ou un résultat change.
    kch = f"choix_{ss.rev}_" + "|".join(etiquette(i) for i in ids)
    ss.setdefault(kch, ss.cur)
    choix = c1.radio("Analyses", ids, format_func=etiquette, horizontal=True, key=kch)
    if choix != ss.cur:
        ss.cur = choix
        vider_widgets()
        st.rerun()
    if c2.button("Ajouter une analyse", help="Copie l'analyse affichée"):
        ss.n += 1
        copie = json.loads(json.dumps(ss.ans[ss.cur]))
        copie["nom"] = f"Analyse {ss.n}"
        ss.ans[ss.n], ss.cur = copie, ss.n
        vider_widgets()
        st.rerun()
    if len(ids) > 1:
        with c3.popover("Supprimer"):
            st.write(f"Supprimer « {ss.ans[ss.cur]['nom']} » ?")
            if st.button("Oui, supprimer"):
                del ss.ans[ss.cur]
                ss.res.pop(ss.cur, None)
                ss.cur = next(iter(ss.ans))
                vider_widgets()
                st.rerun()

    an = ss.ans[ss.cur]
    pre = f"{ss.rev}_{ss.cur}_"

    def champ(f, d, cle, *a, defaut=None, **k):
        """Champ relié à d[cle]. Les données restent dans l'analyse, pas dans le champ."""
        wk = pre + k.pop("suffixe", "") + cle
        if wk not in ss:
            ss[wk] = d.get(cle, defaut)
        d[cle] = f(*a, key=wk, **k)
        return d[cle]

    def num(col, d, cle, lib, **k):
        return champ(col.number_input, d, cle, lib, value=None, **{"min_value": 0.0, "step": 0.1, "format": "%.2f", **k})

    a1, a2 = st.columns(2)
    champ(a1.text_input, an, "nom", "Nom de l'analyse")
    champ(a2.radio, an, "type", "Fondation", ["Semelle", "Pieu"], horizontal=True)
    semelle = an["type"] == "Semelle"

    # --- Couches -------------------------------------------------------
    def editeur(cle, cols, config):
        """Tableau modifiable : la base ne change pas pendant la saisie, sinon Streamlit perd des lignes."""
        bk = pre + "base_" + cle
        if bk not in ss:
            lignes = an[cle] + [{}] * max(1, 5 - len(an[cle]))          # lignes vides prêtes à remplir
            ss[bk] = pd.DataFrame([{v: l.get(k) for k, v in cols.items()} for l in lignes],
                                  columns=list(cols.values()))
            for k, v in cols.items():
                texte = k in ("nom", "couleur", "sol", "sondage")
                ss[bk][v] = ss[bk][v].astype(object) if texte else pd.to_numeric(ss[bk][v]).astype(float)
        df = st.data_editor(ss[bk], num_rows="dynamic", width="stretch", hide_index=True,
                            column_config=config, key=pre + "ed_" + cle)
        inv = {v: k for k, v in cols.items()}
        an[cle] = [l for l in ({inv[c]: None if pd.isna(x) else x for c, x in r.items()} for r in df.to_dict("records"))
                   if any(x is not None for x in l.values())]

    N = st.column_config.NumberColumn
    st.subheader("1. Couches de sol")
    st.caption("Remplissez une ligne par couche, de haut en bas. « Base » est la profondeur du bas de la couche.")
    editeur("couches", COL_C, {
        "Nom": st.column_config.TextColumn(required=False),
        "Couleur": st.column_config.SelectboxColumn(options=list(COULEURS)),
        "Type de sol": st.column_config.SelectboxColumn(options=SOLS, width="medium"),
        "Base (m)": N(min_value=0.0, format="%.2f"),
        "pl* (MPa)": N(min_value=0.0, format="%.2f", help="Pression limite nette"),
        "EM (MPa)": N(min_value=0.0, format="%.1f"),
        "α": N(min_value=0.0, max_value=1.0, format="%.3f", help="Coefficient rhéologique, pour le tassement des semelles"),
        "γ (kN/m³)": N(min_value=0.0, format="%.1f", help="Utile pour les semelles"),
    })

    champ(st.radio, an, "mode", "Valeurs pressiométriques", ["couches", "essais"], horizontal=True,
          format_func={"couches": "Une valeur par couche", "essais": "Essais selon la profondeur"}.get)
    if an["mode"] == "essais":
        f = st.file_uploader("Importer les essais (Excel : Profondeur, Pl*, Em, et Sondage si besoin)",
                             type=["xlsx", "xlsm"], key=pre + "imp")
        if f is not None and ss.get("imp_lu") != f.file_id:
            ss.imp_lu = f.file_id
            try:
                an["essais"], net = importer_essais(f.getvalue())
                an["sondage"] = an["essais"][0]["sondage"] or None
                ss.imp_msg = (True, f"{len(an['essais'])} essais importés." + ("" if net else
                              " La colonne s'appelle « Pl » : vérifiez qu'il s'agit bien de la pression nette pl*."))
            except Donnee as e:
                ss.imp_msg = (False, str(e))
            except Exception:
                ss.imp_msg = (False, "Ce fichier Excel n'a pas pu être lu.")
            vider_widgets()
            st.rerun()
        if ss.get("imp_msg"):
            (st.success if ss.imp_msg[0] else st.error)(ss.imp_msg[1])
        editeur("essais", COL_E, {"Sondage": st.column_config.TextColumn(), "Profondeur (m)": N(min_value=0.0, format="%.2f"),
                                  "pl* (MPa)": N(min_value=0.0, format="%.3f"), "EM (MPa)": N(min_value=0.0, format="%.1f")})
        noms = list(dict.fromkeys(str(e.get("sondage") or "").strip() for e in an["essais"]))
        if len(noms) > 1:
            if an.get("sondage") not in noms:
                an["sondage"] = noms[0]
            wk = pre + "sondage"
            if ss.get(wk) not in noms:
                ss[wk] = an["sondage"]
            an["sondage"] = st.selectbox("Sondage à utiliser", noms, key=wk, format_func=lambda x: x or "(sans nom)")
        else:
            an["sondage"] = None

    def proposer():
        k = 0
        ess = []
        if an["mode"] == "essais":
            try:
                ess = lire_essais_table(an["essais"], an["sondage"])
            except Donnee:
                pass
        z = 0.0
        for l in an["couches"]:
            base = nombre(l.get("base"))
            e = [x for x in ess if base is not None and z < x["z"] <= base and x["em"]]
            pl = moy_geo([(1, x["pl"]) for x in e]) if e else nombre(l.get("pl"))
            em = moy_harm([(1, x["em"]) for x in e]) if e else nombre(l.get("em"))
            z = base if base is not None else z
            a = alpha_propose(l.get("sol"), em, pl)
            if a and l.get("alpha") is None:
                l["alpha"] = a
                k += 1
        ss.al_msg = f"{k} valeur(s) de α ajoutée(s) d'après EM/pl*. Vérifiez-les dans le tableau." if k else \
            "Aucune valeur ajoutée : α est déjà rempli, ou le tableau de la norme ne donne rien pour ces sols (craie, marne, roche ou EM/pl* trop faible)."
        vider_widgets()

    if semelle:
        if st.button("Proposer α d'après EM/pl*"):
            proposer()
            st.rerun()
        if ss.get("al_msg"):
            st.info(ss.pop("al_msg"))

    # --- Géométrie -----------------------------------------------------
    st.subheader("2. Fondation")
    g = an["geo"]
    if semelle:
        c = st.columns(4)
        champ(c[0].selectbox, g, "forme", "Forme", ["Filante", "Rectangulaire", "Circulaire"], index=None,
              placeholder="Choisir")
        num(c[1], g, "B", "Diamètre (m)" if g["forme"] == "Circulaire" else "Largeur B (m)", suffixe="s")
        if g["forme"] == "Rectangulaire":
            num(c[2], g, "L", "Longueur L (m)")
        num(c[3], g, "D", "Profondeur D de la base (m)", suffixe="s")
        champ(st.checkbox, g, "surface", "Ajouter 20 % au tassement (fondation posée près de la surface)", defaut=False)
        champ(st.checkbox, g, "talus", "Semelle près d'un talus", defaut=False)
        if g["talus"]:
            c = st.columns(3)
            num(c[0], g, "beta", "Angle du talus β (°)", step=1.0)
            num(c[1], g, "dist", "Distance d entre la semelle et le talus (m)")
            champ(c[2].checkbox, g, "vers_talus", "Charge horizontale dirigée vers le talus", defaut=True)
    else:
        c = st.columns(4)
        champ(c[0].selectbox, g, "cat", "Type de pieu", list(PIEUX), index=None, placeholder="Choisir",
              format_func=lambda i: f"{i}. {PIEUX[i][0]}")
        num(c[1], g, "B", "Diamètre B (m)", suffixe="p")
        num(c[2], g, "D", "Profondeur de la pointe D (m)", suffixe="p")
        num(c[3], g, "zt", "Frottement compté à partir de (m)", help="Vide : dès la surface")
        num(c[0], g, "Ep", "Module E du pieu (MPa)", step=1000.0, format="%.0f", help="Pour le tassement")
        if g["cat"] in (19, 20):
            champ(st.checkbox, g, "pointe", "Compter la résistance de pointe du micropieu", defaut=False)

    # --- Charges -------------------------------------------------------
    st.subheader("3. Charges")
    if semelle:
        st.caption("Charges à la base de la semelle, avec le poids de la semelle et des terres au-dessus."
                   + (" Valeurs par mètre de longueur." if g["forme"] == "Filante" else "")
                   + " Laissez vide une combinaison inutile. La quasi-permanente sert au tassement.")
    else:
        st.caption("Charges verticales en tête du pieu. Laissez vide une combinaison inutile. La quasi-permanente sert au tassement.")
    champs = [("V", "V (kN)")]
    if semelle:
        champs += [("H", "H (kN)"), ("MB", "Moment MB, sens de B (kN.m)")]
        if g["forme"] != "Filante":
            champs.append(("ML", "Moment ML, sens de L (kN.m)"))
    for n in COMBI_S:
        q = an["charges"].setdefault(n, {})
        c = st.columns([1.4] + [1] * 4, vertical_alignment="bottom")
        c[0].markdown(f"**{n}**")
        for col, (k, lib) in zip(c[1:], champs):
            num(col, q, k, lib, step=10.0, format="%.1f", suffixe=n)
        if not semelle or g["forme"] == "Filante":
            q["ML"] = None
        if not semelle:
            q["H"] = q["MB"] = None
    if semelle and (g.get("talus") or any(nombre(q.get("H")) for q in an["charges"].values())):
        c = st.columns(3)
        champ(c[0].selectbox, g, "comp", "Comportement du sol sous la semelle", ["cohérent", "frottant", "intermédiaire"],
              index=None, placeholder="Choisir", help="Pour la réduction due à l'inclinaison ou au talus")
        if g["comp"] == "intermédiaire":
            num(c[1], g, "c", "c' (kPa)", step=1.0)
            num(c[2], g, "phi", "φ' (°)", step=1.0)

    # --- Calcul --------------------------------------------------------
    st.divider()
    if st.button("Calculer", type="primary"):
        ss.res.pop(ss.cur, None)
        try:
            ss.res[ss.cur] = (json.dumps(an, sort_keys=True), calculer(an))
        except Donnee as e:
            st.error(str(e))
        else:
            st.rerun()

    r = valide(ss.cur)
    if r is None and ss.cur in ss.res:
        st.info("Les données ont changé depuis le dernier calcul. Cliquez sur « Calculer ».")
    if r is not None:
        st.subheader("4. Résultat")
        c = st.columns(3)
        c[0].metric("Portance", "Vérifiée" if all(x["ok"] for x in r["combis"]) else "Non vérifiée")
        c[1].metric("Taux maximal", "–" if math.isinf(r["taux"]) else f_(r["taux"] * 100, 0) + " %")
        c[2].metric("Tassement", f_(r["tass"]["s"], 1) + " mm" if r["tass"] else "–")
        if not all(x.get("ok_e", True) for x in r["combis"]):
            st.error("L'excentrement de la charge dépasse la limite : agrandissez la semelle ou réduisez le moment.")
        if r["tass_msg"]:
            st.warning(r["tass_msg"])
        for a in r["avert"]:
            st.warning(a)
        st.dataframe(tableau_combis(r), hide_index=True, width="stretch")
        g1, g2 = st.columns([1.2, 1])
        g1.image(dessin(r))
        with g2:
            st.markdown("**Détail du calcul**")
            st.dataframe([{"Grandeur": a, "Valeur": b, "Unité": u} for a, b, u in details(r)], hide_index=True,
                         width="stretch", height=430)
        if r["type"] == "Pieu":
            st.markdown("**Frottement par couche**")
            st.dataframe(tableau_qs(r), hide_index=True, width="stretch")

    faits = [(ss.ans[i]["nom"], ss.ans[i], valide(i)) for i in ss.ans if valide(i)]
    if len(faits) > 1:
        st.subheader("Comparaison des analyses")
        st.dataframe([{"Analyse": n, "Fondation": x["type"], "B (m)": f_(x["B"]), "D (m)": f_(x["D"]),
                       "Taux maximal": "–" if math.isinf(x["taux"]) else f_(x["taux"] * 100, 0) + " %",
                       "Tassement (mm)": f_(x["tass"]["s"], 1) if x["tass"] else "–",
                       "Résultat": "Vérifié" if x["ok"] else "NON VÉRIFIÉ"} for n, _a, x in faits],
                     hide_index=True, width="stretch")
    if faits:
        st.download_button("Télécharger la note de calcul (Excel)", excel(faits), "note_fondations.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    with st.expander("Méthode, limites et sources"):
        st.markdown(METHODE)
    zone_enreg.download_button("Enregistrer le projet", json.dumps(
        {"version": VERSION, "analyses": list(ss.ans.values())}, ensure_ascii=False, indent=1),
        "fondations.json", "application/json")


if __name__ == "__main__":
    main()
