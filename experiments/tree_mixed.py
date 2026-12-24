"""Il motore ibrido su un albero più vicino a uno vero: tutto mescolato.

Negli esperimenti precedenti cresceva una cosa alla volta, e l'albero era regolare. Qui:

- le popolazioni hanno grandezze diverse (`SIZES`): alcune condizioni guardano poche
  migliaia di alternative, altre un milione;
- ogni condizione sceglie dal nodo sia il tipo sia la popolazione: i gruppi si fanno
  per (tipo, popolazione), quindi sono più piccoli e disuguali;
- i tipi non sono in parti uguali (`MIX`): molti confronti e somme, poche funzioni costose;
- i cammini non sono tutti lunghi uguale: da una certa profondità in poi, a ogni nodo
  una parte arriva a una foglia e si ferma. I gruppi si assottigliano andando in fondo.

Tre alberi (`TREES`), dal piccolo al grande. Per ognuno: solo processore contro motore
ibrido (`tree.py`), tempo a condizione e in tutto, cammini identici, e com'è fatto il
carico: quanti gruppi, quanto grandi, quante condizioni per tipo e per grandezza.

Prima di misurare si fa un giro a vuoto, che non si conta.
Niente sorteggi. Gira sul corpo:

    python3 -B experiments/tree_mixed.py
"""

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from glob import glob
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from card import Card
from tree import KINDS, ON_PROCESSOR, WIDTH, Engine, OnCard, OnProcessor, forest, levels

SIZES = (16384, 65536, 262144, 1048576)  # alternative delle quattro popolazioni
MIX = ("COUNT", "COUNT", "COUNT", "COUNT", "SCORE", "SCORE", "SCORE", "AND", "AND", "OR", "OR",
       "DISTANCE", "DISTANCE", "ReLU", "Sigmoid", "Softmax")  # quanto spesso capita ogni tipo
TREES = ((100, 8), (300, 16), (1000, 24))  # cammini affiancati, profondità massima
FULL = 4  # fino a questa profondità nessun cammino si ferma
LEAF = 12  # dopo, un nodo su `LEAF` è una foglia
THREADS = os.cpu_count() or 1
NAMES = [name for name, *_ in KINDS]


def heat():
    found = []
    for path in glob("/sys/class/thermal/thermal_zone*/temp"):
        try:
            with open(path) as zone:
                found.append(int(zone.read()) / 1000)
        except (OSError, ValueError):
            pass
    return max(found) if found else None


def show(text):
    print(f"\r{text}" + " " * 20, end="", flush=True)


def alternatives(n, which):
    """Una popolazione di n alternative: ogni numero si ricava dal suo posto."""
    return (np.sin(np.arange(n * WIDTH, dtype=np.float64) * 0.37 + which) * 1.5).reshape(n, WIDTH).astype(np.float32)


def state(node, level):
    """Lo stato dopo un nodo: si ricava dal nodo e dalla profondità."""
    return np.cos(np.arange(WIDTH, dtype=np.float64) * 0.7 + (node % 1000003 * 0.37 + level) * 1.1).astype(np.float32)


def rule(node, attempt):
    """La condizione di un nodo: tipo secondo `MIX`, popolazione qualsiasi delle quattro."""
    return NAMES.index(MIX[(node * 7 + attempt * 5) % len(MIX)]), (node * 3 + attempt) % len(SIZES)


def ends(node, level):
    return level >= FULL and node % LEAF == 0


def main():
    card = Card()
    rows = []
    with ThreadPoolExecutor(THREADS) as pool:
        populations = [alternatives(n, which) for which, n in enumerate(SIZES)]
        processor, on_card = OnProcessor(populations, pool), OnCard(card, populations)
        show("soglie")
        reference = [state(1000 + code, 0) for code in range(9)]
        thresholds = {(kind, which): levels(processor, kind, which, reference)
                      for kind in range(len(KINDS)) for which in range(len(SIZES))}
        kept = {NAMES.index(name) for name in ON_PROCESSOR}
        ways = (("processore", set(range(len(KINDS))), False), ("ibrido", kept, True))
        forest(Engine(processor, on_card, thresholds, kept, True), range(TREES[0][0]), TREES[0][1], state, rule, ends)
        for walks, depth in TREES:
            found, load = [], None
            for title, on_processor, together in ways:
                show(f"{walks} cammini  profondità fino a {depth}  {title}")
                engine, seen = Engine(processor, on_card, thresholds, on_processor, together), []

                def counting(tasks):
                    seen.extend((key, len(states)) for key, states in tasks)
                    return engine(tasks)

                started = time.perf_counter()
                paths, computed = forest(counting, range(walks), depth, state, rule, ends)
                found.append((time.perf_counter() - started, paths, computed))
                load = seen
            card.check("albero")
            rows.append((walks, depth, found, load, heat()))
        on_card.close()

    print("\r" + " " * 80 + f"\r{card.name}  processore a {THREADS} fili  alternative di {WIDTH} numeri  "
          f"al processore: {', '.join(ON_PROCESSOR)}")
    print(f"popolazioni da {', '.join(str(n) for n in SIZES)} alternative; foglie: un nodo su {LEAF} dalla profondità {FULL}")
    print(f"\n{'cammini':>7}  {'profondità':>10}  {'nodi':>7}  {'lunghezza media':>15}  {'condizioni':>10}  {'gruppi':>7}  {'a gruppo':>8}  "
          f"{'processore':>13}  {'ibrido':>13}  {'ibrido/proc.':>12}  {'in tutto: processore':>20}  {'ibrido':>8}  "
          f"{'cammini identici':>16}  {'nodi decisi uguale':>18}  gradi")
    for walks, depth, ((alone, expected, computed), (hybrid, paths, _)), load, degrees in rows:
        nodes, same = sum(len(path) for path in expected), 0
        for path, other in zip(paths, expected):  # fino al primo ramo diverso
            for branch, wanted in zip(path, other):
                if branch != wanted:
                    break
                same += 1
        print(f"{walks:>7}  {'fino a ' + str(depth):>10}  {nodes:>7}  {nodes / walks:15.1f}  {computed:>10}  {len(load):>7}  "
              f"{computed / len(load):8.1f}  {alone / computed * 1000:10.2f} ms  {hybrid / computed * 1000:10.2f} ms  "
              f"{'×' + format(alone / hybrid, '.2f'):>12}  {alone:18.1f} s  {hybrid:6.1f} s  "
              f"{f'{sum(path == other for path, other in zip(paths, expected))} su {walks}':>16}  {f'{same} su {nodes}':>18}"
              + (f"  {degrees:.0f}" if degrees is not None else "  -"))

    walks, depth, _, load, _ = rows[-1]
    print(f"\ncom'è fatto il carico dell'albero più grande ({walks} cammini): condizioni per tipo e per grandezza della popolazione")
    print(f"{'':>10}  " + "  ".join(f"{n:>9}" for n in SIZES) + f"  {'in tutto':>9}  {'gruppi':>7}  {'a gruppo':>8}  organo")
    for kind, name in enumerate(NAMES):
        counts = [sum(many for (found, which), many in load if found == kind and which == place) for place in range(len(SIZES))]
        groups = sum(found == kind for (found, _), _ in load)
        print(f"{name:>10}  " + "  ".join(f"{count:>9}" for count in counts) + f"  {sum(counts):>9}  {groups:>7}  "
              f"{sum(counts) / max(groups, 1):8.1f}  {'processore' if name in ON_PROCESSOR else 'scheda'}")
    sizes = sorted(many for _, many in load)
    print(f"grandezza dei gruppi: 1 condizione in {sum(many == 1 for many in sizes)} gruppi su {len(sizes)}, "
          f"mediana {sizes[len(sizes) // 2]}, massimo {sizes[-1]}")


main()
