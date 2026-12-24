"""Rifà le figure del README dai numeri di risultati.md.

    python3 -B figure/genera.py
"""

from math import log2
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, PathPatch
from matplotlib.path import Path as Tratto

QUI = Path(__file__).parent
FONDO, INCHIOSTRO, SECONDO, GRIGLIA, BASE = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLU, ARANCIO = "#257de0", "#f47230"
plt.rcParams.update({"font.family": ["Arial", "Helvetica Neue", "sans-serif"], "font.size": 9, "svg.fonttype": "path",
                     "text.color": INCHIOSTRO, "axes.edgecolor": BASE, "axes.labelcolor": SECONDO, "xtick.color": SECONDO,
                     "ytick.color": SECONDO, "axes.linewidth": 0.8, "figure.dpi": 100, "savefig.dpi": 100})


def numero(v, cifre=1):
    return f"{v:.{cifre}f}".replace(".", ",")


def pulito(ax):
    for lato in ("top", "right", "left"):
        ax.spines[lato].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)


def tela(titolo, sotto, alto=4.2, sinistra=0.09, destra=0.97, sopra=0.80, basso=0.13):
    fig = plt.figure(figsize=(8, alto), facecolor=FONDO)
    ax = fig.add_axes([sinistra, basso, destra - sinistra, sopra - basso], facecolor=FONDO)
    fig.text(0.03, 0.94, titolo, fontsize=12, fontweight="bold", va="center")
    fig.text(0.03, 0.875, sotto, fontsize=9, color=SECONDO, va="center")
    pulito(ax)
    return fig, ax


def barra(ax, x0, y0, x1, y1, colore, verso):
    sx, sy = abs(ax.transData.transform((1, 1)) - ax.transData.transform((0, 0)))
    a, c, b, d, rx, ry = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1), 4 / sx, 4 / sy
    if verso == "su":
        punti = [(a, b), (a, d - ry), (a, d), (a + rx, d), (c - rx, d), (c, d), (c, d - ry), (c, b), (a, b)]
    elif verso == "lato":
        punti = [(a, b), (c - rx, b), (c, b), (c, b + ry), (c, d - ry), (c, d), (c - rx, d), (a, d), (a, b)]
    else:  # la punta a sinistra
        punti = [(c, b), (a + rx, b), (a, b), (a, b + ry), (a, d - ry), (a, d), (a + rx, d), (c, d), (c, b)]
    M, L, C = Tratto.MOVETO, Tratto.LINETO, Tratto.CURVE3
    ax.add_patch(PathPatch(Tratto(punti, [M, L, C, C, L, C, C, L, L]), facecolor=colore, edgecolor="none"))


def spessore(ax, punti=22, verso="su"):
    (a, b), (c, d) = ax.transData.transform((0, 0)), ax.transData.transform((1, 1))
    return punti / abs(c - a) if verso == "su" else punti / abs(d - b)


def salva(fig, nome):
    fig.savefig(QUI / f"{nome}.svg", facecolor=FONDO)
    plt.close(fig)


def linea(ax, valori, colore):
    ax.plot(range(len(valori)), valori, color=colore, linewidth=2, solid_joinstyle="round", solid_capstyle="round")
    ax.plot(len(valori) - 1, valori[-1], "o", color=colore, markersize=8, markeredgecolor=FONDO, markeredgewidth=2)


def una_condizione():
    grandezze = ["1 mila", "4 mila", "16 mila", "65 mila", "262 mila", "1 milione"]
    modi = (("Tutto il vettore torna al processore", {1: [3.55, 1.69, 0.77, 0.78, 1.09, 1.77], 4: [3.09, 4.46, 1.68, 1.69, 2.89, 4.79], 16: [3.91, 7.17, 2.65, 3.98, 6.56, 12.12]}),
            ("Tornano solo i riassunti a blocchi di 256", {1: [1.18, 1.15, 0.62, 0.63, 1.21, 2.80], 4: [1.23, 3.14, 1.38, 1.57, 3.69, 7.46], 16: [2.24, 6.21, 2.38, 3.79, 11.53, 11.43]}))
    fig = plt.figure(figsize=(8, 4.4), facecolor=FONDO)
    fig.text(0.03, 0.94, "Dentro il nodo la scheda rende di più quando il calcolo pesa", fontsize=12, fontweight="bold", va="center")
    fig.text(0.03, 0.88, "Una condizione: volte il processore, per numero di alternative e peso del calcolo. Tratteggio: pari al processore", fontsize=9, color=SECONDO, va="center")
    for k, (nome, serie) in enumerate(modi):
        ax = fig.add_axes([0.07 + 0.47 * k, 0.15, 0.39, 0.54], facecolor=FONDO)
        pulito(ax)
        ax.set_xlim(-0.3, 5.9); ax.set_ylim(0, 13.5); ax.set_xticks(range(6), grandezze, fontsize=8); ax.set_yticks(range(0, 13, 2), [f"×{v}" for v in range(0, 13, 2)])
        ax.set_xlabel("Alternative dentro la condizione"); ax.grid(axis="y", color=GRIGLIA, linewidth=0.8)
        ax.axhline(1, color=SECONDO, linewidth=1.5, dashes=(4, 3))
        ax.text(-0.3, 14.3, nome, va="center", fontweight="bold")
        for giri, colore in ((4, BASE), (1, ARANCIO), (16, BLU)):
            linea(ax, serie[giri], colore)
            ax.text(5.22, serie[giri][-1], "×" + numero(serie[giri][-1]), va="center")
    voci = [plt.Line2D([0], [0], color=BLU, linewidth=2), plt.Line2D([0], [0], color=BASE, linewidth=2), plt.Line2D([0], [0], color=ARANCIO, linewidth=2)]
    fig.legend(voci, ["16 giri di tanh (calcolo pesante)", "4 giri", "1 giro (calcolo leggero)"], loc="upper left", bbox_to_anchor=(0.025, 0.855), ncol=3, frameon=False, fontsize=9, handlelength=1.4, columnspacing=1.6)
    salva(fig, "una-condizione")


def tipi():
    righe = [("Sigmoid", 3.02, "×2,56–3,02"), ("ReLU", 1.78, "×1,47–1,78"), ("OR", 1.77, "×1,46–1,77"), ("AND", 1.74, "×1,47–1,74"), ("DISTANCE", 1.35, "×1,12–1,35"),
             ("COUNT", 1.23, "×0,99–1,23"), ("SCORE", 0.54, "×0,47–0,54"), ("Softmax", 0.54, "×0,39–0,54"), ("Albero intero", 1.49, "×1,25–1,49")]
    fig, ax = tela("Sei tipi di condizione guadagnano sulla scheda, due perdono sempre", "Scheda a gruppi contro il miglior modo del processore. Barra: a 1.048.576 alternative. Numero: da 65.536 a 1.048.576", alto=4.0, sinistra=0.17, sopra=0.74, basso=0.12)
    ax.set_xlim(log2(0.3), log2(4.6)); ax.set_ylim(len(righe) - 0.5, -0.5); ax.set_yticks(range(len(righe)), [nome for nome, _, _ in righe], color=INCHIOSTRO)
    ax.set_xticks([log2(v) for v in (0.5, 1, 2, 3)], ["×0,5", "×1", "×2", "×3"]); ax.grid(axis="x", color=GRIGLIA, linewidth=0.8); ax.spines["bottom"].set_visible(False)
    ax.axvline(0, color=SECONDO, linewidth=1.2); ax.axhline(7.5, color=GRIGLIA, linewidth=0.8)
    w = spessore(ax, 16, "lato")
    for i, (nome, v, campo) in enumerate(righe):
        x = log2(v)
        colore = BASE if nome == "Albero intero" else BLU if v > 1 else ARANCIO
        barra(ax, 0, i - w / 2, x, i + w / 2, colore, "lato" if v > 1 else "sinistra")
        ax.text(x + (0.06 if v > 1 else -0.06), i, campo, va="center", ha="left" if v > 1 else "right")
    voci = [plt.Rectangle((0, 0), 1, 1, color=BLU), plt.Rectangle((0, 0), 1, 1, color=ARANCIO)]
    fig.legend(voci, ["La scheda guadagna", "La scheda perde: resta al processore"], loc="upper left", bbox_to_anchor=(0.025, 0.845), ncol=2, frameon=False, fontsize=9, handlelength=1.4, columnspacing=1.6)
    salva(fig, "tipi-di-condizione")


def ibrido():
    grandezze = ["65.536", "131.072", "262.144", "524.288", "1.048.576"]
    insieme, scheda, fila = [1.48, 1.48, 1.60, 1.81, 1.96], [1.21, 1.30, 1.36, 1.48, 1.50], [1.16, 1.19, 1.28, 1.47, 1.70]
    fig, ax = tela("Il guadagno viene dal lavorare nello stesso momento", "Albero di otto tipi di condizione, 100 cammini di 8 nodi: volte il solo processore", destra=0.88, sopra=0.74)
    ax.set_xlim(-0.3, 4.3); ax.set_ylim(0.9, 2.1); ax.set_xticks(range(5), grandezze); ax.set_yticks([1, 1.25, 1.5, 1.75, 2], ["×1", "×1,25", "×1,5", "×1,75", "×2"])
    ax.set_xlabel("Alternative per condizione"); ax.grid(axis="y", color=GRIGLIA, linewidth=0.8)
    ax.axhline(1, color=SECONDO, linewidth=1.5, dashes=(4, 3)); ax.text(4.3, 1.03, "solo processore", ha="right", va="bottom", color=SECONDO)
    for serie, colore in ((fila, BASE), (scheda, ARANCIO), (insieme, BLU)):
        linea(ax, serie, colore)
        ax.text(4.12, serie[-1], "×" + numero(serie[-1], 2), va="center")
    voci = [plt.Line2D([0], [0], color=BLU, linewidth=2), plt.Line2D([0], [0], color=ARANCIO, linewidth=2), plt.Line2D([0], [0], color=BASE, linewidth=2)]
    fig.legend(voci, ["Ibrido, i due insieme", "Tutto sulla scheda", "Ibrido, uno dopo l'altro"], loc="upper left", bbox_to_anchor=(0.025, 0.845), ncol=3, frameon=False, fontsize=9, handlelength=1.4, columnspacing=1.6)
    salva(fig, "ibrido-insieme")


def alberi():
    quadri = (("Più cammini affiancati", "Cammini", ["10", "30", "100", "300", "1.000"], [1.45, 1.40, 1.56, 1.88, 1.76]),
              ("Più profondità", "Nodi per cammino", ["4", "8", "16", "32", "64"], [1.58, 1.60, 1.65, 1.63, 1.59]),
              ("Più alternative", "Alternative per condizione", ["4 mila", "16 mila", "65 mila", "262 mila", "1 milione", "2 milioni"], [1.70, 1.35, 1.36, 1.55, 1.84, 1.83]),
              ("Albero mescolato e irregolare", "Cammini", ["100", "300", "1.000"], [1.32, 1.49, 1.56]))
    fig = plt.figure(figsize=(8, 5.6), facecolor=FONDO)
    fig.text(0.03, 0.955, "Motore ibrido contro solo processore: il vantaggio regge su tutti gli alberi provati", fontsize=12, fontweight="bold", va="center")
    fig.text(0.03, 0.91, "Volte il solo processore, tempo a condizione. Albero di base: 100 cammini, 8 nodi, 262.144 alternative", fontsize=9, color=SECONDO, va="center")
    for k, (nome, sotto, voci, valori) in enumerate(quadri):
        ax = fig.add_axes([0.07 + 0.48 * (k % 2), 0.555 - 0.445 * (k // 2), 0.42, 0.25], facecolor=FONDO)
        pulito(ax)
        ax.set_xlim(-0.6, 5.6); ax.set_ylim(0, 2.3); ax.set_xticks(range(len(voci)), voci, color=INCHIOSTRO, fontsize=8); ax.set_yticks([0, 1, 2], ["×0", "×1", "×2"])
        ax.set_xlabel(sotto); ax.grid(axis="y", color=GRIGLIA, linewidth=0.8)
        ax.text(-0.6, 2.62, nome, va="center", fontweight="bold")
        w = spessore(ax, 16)
        for i, v in enumerate(valori):
            barra(ax, i - w / 2, 0, i + w / 2, v, BLU, "su"); ax.text(i, v + 0.07, numero(v, 2), ha="center", va="bottom")
        ax.axhline(1, color=SECONDO, linewidth=1.5, dashes=(4, 3))
    salva(fig, "alberi-provati")


def schema():
    fig = plt.figure(figsize=(8, 5.5), facecolor=FONDO); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 800); ax.set_ylim(550, 0); ax.axis("off")

    def scatola(x, y, w, h, titolo, righe, pieno="#f9f9f9"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=8", facecolor=pieno, edgecolor=BASE, linewidth=1))
        ax.text(x + 14, y + 22, titolo, fontsize=10.5, fontweight="bold", va="center")
        for k, (forte, resto) in enumerate(righe):
            if not forte:
                ax.text(x + 14, y + 46 + 19 * k, resto, fontsize=9, color=SECONDO, va="center")
                continue
            scritta = ax.text(x + 14, y + 46 + 19 * k, forte, fontsize=9.5, fontweight="bold", va="center")
            ax.annotate("  " + resto, xy=(1, 0.5), xycoords=scritta, va="center", fontsize=9, color=SECONDO)

    def filo(*punti):
        ax.plot(punti[0::2], punti[1::2], color=BASE, linewidth=1.5, solid_capstyle="round", solid_joinstyle="round")

    def freccia(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops={"arrowstyle": "-|>", "color": SECONDO, "linewidth": 1.5, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 12})

    ax.text(24, 30, "Un nodo decisionale: la stessa operazione su migliaia di alternative", fontsize=12, fontweight="bold", va="center")
    ax.text(24, 52, "Mini PC con Core i7-4785T e grafica HD 4600 · misure del 14 dicembre 2026", fontsize=9, color=SECONDO, va="center")

    ax.add_patch(FancyBboxPatch((12, 72), 776, 196, boxstyle="round,pad=0,rounding_size=12", facecolor="none", edgecolor=GRIGLIA, linewidth=1.5))
    ax.text(28, 94, "Dentro un nodo", fontsize=10.5, fontweight="bold", va="center")
    scatola(28, 112, 300, 112, "Processore", [("tiene", "l'albero e lo stato di ogni cammino"), ("manda", "solo lo stato: 16 numeri"), ("sceglie", "il ramo: IF, ELIF oppure ELSE")], pieno="#eef5fe")
    scatola(472, 112, 300, 112, "Grafica integrata", [("tiene", "N alternative da 16 numeri, sempre là"), ("calcola", "la stessa funzione su tutte insieme"), ("riassume", "il risultato a blocchi di 256")], pieno="#fef3ec")
    freccia(336, 150, 464, 150); freccia(464, 196, 336, 196)
    ax.text(400, 138, "lo stato", ha="center", va="center", fontsize=9, color=SECONDO)
    ax.text(400, 184, "massimo e conteggio", ha="center", va="center", fontsize=9, color=SECONDO)
    ax.text(28, 248, "Il ramo dipende dai valori: «esiste» (un risultato sopra la soglia alta) o «soglia» (almeno 64 sopra la soglia).", fontsize=9, color=SECONDO, va="center")

    ax.add_patch(FancyBboxPatch((12, 286), 776, 252, boxstyle="round,pad=0,rounding_size=12", facecolor="none", edgecolor=GRIGLIA, linewidth=1.5))
    ax.text(28, 308, "Il motore ibrido: tanti nodi insieme", fontsize=10.5, fontweight="bold", va="center")
    filo(290, 398, 312, 398); filo(312, 359, 312, 451); filo(312, 359, 334, 359); filo(312, 451, 334, 451)
    scatola(28, 354, 262, 88, "A ogni passo", [("", "molti cammini avanzano affiancati;"), ("", "le condizioni si raccolgono per tipo")])
    scatola(334, 326, 438, 66, "Al processore", [("Softmax, SCORE", "sono somme pesate, il suo lavoro")], pieno="#eef5fe")
    scatola(334, 410, 438, 84, "Alla scheda, a gruppi dello stesso tipo", [("ReLU, Sigmoid, AND, OR, DISTANCE, COUNT", ""), ("", "un invio solo per tipo, fino a 32 condizioni; tornano i riassunti")], pieno="#fef3ec")
    ax.text(553, 401, "nello stesso momento", ha="center", va="center", fontsize=9, color=SECONDO)
    ax.text(28, 518, "Ibrido contro solo processore: da ×1,32 a ×1,96 sugli alberi provati, con le stesse decisioni.", fontsize=9, color=SECONDO, va="center")
    salva(fig, "schema-nodo")


for figura in (schema, una_condizione, tipi, ibrido, alberi):
    figura()
