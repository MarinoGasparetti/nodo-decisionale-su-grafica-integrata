"""Il vantaggio del motore ibrido regge quando l'albero cresce?

Il motore è `tree.py`: condizioni raccolte per tipo, Softmax e SCORE al processore, gli
altri tipi alla scheda a gruppi, i due organi al lavoro nello stesso momento.

Si parte da un albero di base (`BASE`: cammini affiancati, profondità, alternative per
condizione) e si fa crescere una cosa alla volta:

- i cammini affiancati   più nodi calcolati insieme, quindi gruppi più grandi per la scheda;
- la profondità          cammini più lunghi: più decisioni in fila, ognuna dipende dalle prime;
- le alternative         popolazioni più grandi dentro ogni condizione.

Per ogni albero: il tempo a condizione del solo processore e dell'ibrido, il loro
rapporto, e se i cammini sono identici (basta una decisione diversa per cambiare tutto
il resto del cammino). L'albero di base torna in tutte e tre le serie: le sue tre
misure dicono quanto rumore c'è.
Prima di misurare si fa un giro a vuoto, che non si conta.

Niente sorteggi. Gira sul corpo:

    python3 -B experiments/tree_scale.py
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
from tree import KINDS, ON_PROCESSOR, POPULATIONS, WIDTH, Engine, OnCard, OnProcessor, forest, levels

BASE = (100, 8, 262144)  # cammini affiancati, profondità, alternative per condizione
WALKS = (10, 30, 100, 300, 1000)
DEPTHS = (4, 8, 16, 32, 64)
SIZES = (4096, 16384, 65536, 262144, 1048576, 2097152)
THREADS = os.cpu_count() or 1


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


class Tree:
    """Un albero con popolazioni di n alternative, pronto sul processore e sulla scheda."""

    def __init__(self, card, pool, n):
        populations = [alternatives(n, which) for which in range(POPULATIONS)]
        self.card, self.n = card, n
        self.processor, self.on_card = OnProcessor(populations, pool), OnCard(card, populations)
        reference = [state(1000 + code, 0) for code in range(9)]
        self.thresholds = {(kind, kind % POPULATIONS): levels(self.processor, kind, kind % POPULATIONS, reference)
                           for kind in range(len(KINDS))}  # ogni tipo guarda sempre la stessa popolazione

    def run(self, walks, depth):
        """(cammini, profondità, alternative, condizioni, gruppi, secondi processore, secondi ibrido, cammini identici, nodi uguali, gradi)."""
        names = [name for name, *_ in KINDS]
        found = []
        for title, on_processor, together in (("processore", set(range(len(KINDS))), False),
                                              ("ibrido", {names.index(name) for name in ON_PROCESSOR}, True)):
            show(f"{walks} cammini  profondità {depth}  {self.n} alternative  {title}")
            engine, groups = Engine(self.processor, self.on_card, self.thresholds, on_processor, together), [0]

            def counting(tasks):
                groups[0] += len(tasks)
                return engine(tasks)

            started = time.perf_counter()
            paths, computed = forest(counting, range(walks), depth, state)
            found.append((time.perf_counter() - started, paths, computed, groups[0]))
        self.card.check("albero")
        (alone, expected, computed, groups), (hybrid, paths, _, _) = found
        nodes = 0
        for path, other in zip(paths, expected):  # fino al primo ramo diverso
            for branch, wanted in zip(path, other):
                if branch != wanted:
                    break
                nodes += 1
        return (walks, depth, self.n, computed, groups, alone, hybrid,
                sum(path == other for path, other in zip(paths, expected)), nodes, heat())

    def close(self):
        self.on_card.close()


def table(title, rows):
    print(f"\n{title}")
    print(f"{'cammini':>7}  {'profondità':>10}  {'alternative':>11}  {'condizioni':>10}  {'a gruppo':>8}  {'processore':>13}  "
          f"{'ibrido':>13}  {'ibrido/proc.':>12}  {'in tutto: processore':>20}  {'ibrido':>8}  {'cammini identici':>16}  "
          f"{'nodi decisi uguale':>18}  gradi")
    for walks, depth, n, computed, groups, alone, hybrid, same, nodes, degrees in rows:
        print(f"{walks:>7}  {depth:>10}  {n:>11}  {computed:>10}  {computed / groups:8.1f}  {alone / computed * 1000:10.2f} ms  "
              f"{hybrid / computed * 1000:10.2f} ms  {'×' + format(alone / hybrid, '.2f'):>12}  {alone:18.1f} s  {hybrid:6.1f} s  "
              f"{f'{same} su {walks}':>16}  {f'{nodes} su {walks * depth}':>18}" + (f"  {degrees:.0f}" if degrees is not None else "  -"))


def main():
    card = Card()
    walks, depth, n = BASE
    with ThreadPoolExecutor(THREADS) as pool:
        tree = Tree(card, pool, n)
        tree.run(walks, depth)  # un giro a vuoto: la prima corsa trova la scheda fredda e non si conta
        wider = [tree.run(many, depth) for many in WALKS]
        deeper = [tree.run(walks, long) for long in DEPTHS]
        tree.close()
        larger = []
        for size in SIZES:
            tree = Tree(card, pool, size)
            larger.append(tree.run(walks, depth))
            tree.close()

    print("\r" + " " * 80 + f"\r{card.name}  processore a {THREADS} fili  alternative di {WIDTH} numeri  "
          f"al processore: {', '.join(ON_PROCESSOR)}  (ms = a condizione; «a gruppo» = condizioni dello stesso tipo calcolate insieme)")
    table("1. più cammini affiancati", wider)
    table("2. più profondità", deeper)
    table("3. più alternative", larger)


main()
