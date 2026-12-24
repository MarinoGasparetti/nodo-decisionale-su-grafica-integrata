"""Motore ibrido: ogni condizione va dove rende di più, senza cambiare nessuna decisione.

L'albero è quello di condition_batch.py: otto tipi di condizione, i cammini avanzano
affiancati, le condizioni si raccolgono per tipo. Là si è visto che la scheda a gruppi
rende con sei tipi su otto, e che Softmax e SCORE vanno meglio sul processore.

Qui i tipi in `ON_PROCESSOR` restano al processore e gli altri vanno alla scheda.
Quattro modi di lavorare, con gli stessi cammini:

- processore            tutto sul processore, a gruppi;
- scheda                tutto sulla scheda, a gruppi;
- ibrido, in fila       ogni tipo al suo organo, uno dopo l'altro;
- ibrido, insieme       la scheda riceve un gruppo e parte; mentre lavora, il processore
                        fa uno dei suoi gruppi; poi si riprendono i riassunti dalla scheda.

Si misura il tempo sull'albero intero a `SIZES` alternative per condizione, e se i
cammini sono identici a quelli del processore.

Niente sorteggi. Gira sul corpo:

    python3 -B experiments/condition_hybrid.py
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

SIZES = (65536, 131072, 262144, 524288, 1048576)  # alternative per condizione
WIDTH = 16  # numeri di un'alternativa e dello stato
ENOUGH = 64  # «soglia»: quante alternative sopra la soglia servono
POPULATIONS = 4  # popolazioni di alternative: il tipo di condizione dice quale
WALKS, DEPTH = 100, 8  # cammini nell'albero e nodi per cammino
GROUP = 32  # condizioni al massimo in un invio alla scheda
ROOM = 1 << 24  # risultati al massimo tenuti sulla scheda in una volta
PIECE = 1 << 16  # numeri lavorati insieme da un filo del processore
THREADS = os.cpu_count() or 1
ON_PROCESSOR = ("Softmax", "SCORE")  # i tipi che restano al processore

# per ogni tipo: (nome, valore di partenza, passo sulla scheda, valore finale sulla scheda, lo stesso conto con numpy)
KINDS = (
    ("ReLU", "0.0", "acc += max(0.0, v * w + u);", "acc", lambda a, s, u: np.maximum(a * s + u, 0).sum(axis=1)),
    ("Sigmoid", "0.0", "acc += 1.0 / (1.0 + exp(-(v * w + u)));", "acc",
     lambda a, s, u: (1 / (1 + np.exp(-(a * s + u)))).sum(axis=1)),
    ("Softmax", "0.0", "acc += v * w;", "exp(acc)", lambda a, s, u: np.exp(a @ s)),
    ("AND", "1e30", "acc = min(acc, v - w);", "acc", lambda a, s, u: (a - s).min(axis=1)),
    ("OR", "-1e30", "acc = max(acc, v - w);", "acc", lambda a, s, u: (a - s).max(axis=1)),
    ("DISTANCE", "0.0", "acc -= (v - w) * (v - w);", "acc", lambda a, s, u: -np.square(a - s).sum(axis=1)),
    ("SCORE", "0.0", "acc += v * w;", "acc", lambda a, s, u: a @ s),
    ("COUNT", "0.0", "if (v > w) acc += 1.0;", "acc", lambda a, s, u: np.count_nonzero(a > s, axis=1)),
)
WHOLE = 2  # il tipo i cui valori vanno divisi per la somma di tutti (Softmax)

# una condizione per riga di P: lo stato (`width` numeri) e poi la sua soglia
EVALUATE = """#version 310 es
precision highp float;
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer A { float a[]; };
layout(std430, binding = 1) readonly buffer P { float p[]; };
layout(std430, binding = 2) writeonly buffer R { float r[]; };
uniform uint n;
uniform uint width;
uniform uint conditions;
void main() {
    uint condition = gl_GlobalInvocationID.y;  // uno strato per condizione
    uint i = gl_GlobalInvocationID.x;
    if (condition >= conditions || i >= n) return;
    uint base = condition * (width + 1u);
    uint row = i * width;
    float acc = START;
    for (uint k = 0u; k < width; k++) {
        float v = a[row + k];
        float w = p[base + k];
        float u = p[base + (k + 1u) % width];
        STEP
    }
    r[condition * n + i] = END;
}
"""

SUMMARY = """#version 310 es
precision highp float;
layout(local_size_x = 64) in;
layout(std430, binding = 1) readonly buffer P { float p[]; };
layout(std430, binding = 2) readonly buffer R { float r[]; };
layout(std430, binding = 3) writeonly buffer M { float m[]; };
uniform uint width;
uniform uint groups;
uniform uint conditions;
void main() {
    uint condition = gl_GlobalInvocationID.y;  // uno strato per condizione
    if (condition >= conditions || gl_GlobalInvocationID.x >= groups) return;
    uint id = condition * groups + gl_GlobalInvocationID.x;
    float theta = p[condition * (width + 1u) + width];
    uint start = id * 256u;
    float top = r[start];
    float count = 0.0;
    float sum = 0.0;
    for (uint j = 0u; j < 256u; j++) {
        float value = r[start + j];
        top = max(top, value);
        sum += value;
        if (value > theta) count += 1.0;
    }
    m[3u * id] = top;
    m[3u * id + 1u] = count;
    m[3u * id + 2u] = sum;
}
"""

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


def state(code):
    return np.cos(np.arange(WIDTH, dtype=np.float64) * 0.7 + code * 1.1).astype(np.float32)


class OnProcessor:
    def __init__(self, populations, pool):
        self.populations, self.pool = populations, pool

    def results(self, kind, states):
        """Il vettore dei risultati di ogni condizione: tutte divise insieme fra i fili."""
        a, job, rows = self.populations[kind % POPULATIONS], KINDS[kind][4], PIECE // WIDTH
        found = [np.empty(len(a), np.float32) for _ in states]
        pushes = [np.roll(s, -1) for s in states]

        def piece(task):
            which, first = task
            found[which][first:first + rows] = job(a[first:first + rows], states[which], pushes[which])

        list(self.pool.map(piece, [(which, first) for which in range(len(states)) for first in range(0, len(a), rows)]))
        return found

    def decide(self, kind, states, high, low):
        """Per ogni condizione: (esiste, quanti sopra la soglia)."""
        found = []
        for r in self.results(kind, states):
            whole = float(r.sum(dtype=np.float64)) if kind == WHOLE else 1.0
            found.append((bool(r.max() > high * whole), int(np.count_nonzero(r > low * whole))))
        return found


class OnCard:
    def __init__(self, card, programs, populations):
        self.card, (self.evaluate, self.summary), self.n = card, programs, len(populations[0])
        self.most = max(1, min(GROUP, ROOM // self.n))  # condizioni che stanno in un invio
        self.populations = [card.block(a.size, a) for a in populations]
        self.p, self.r = card.block(self.most * (WIDTH + 1)), card.block(self.most * self.n)
        self.m = card.block(3 * self.most * (self.n // 256))
        card.finish()

    def rules(self, states, thetas):
        self.card.give(self.p, np.concatenate([np.append(s, theta) for s, theta in zip(states, thetas)]))

    def summarise(self, many):
        groups = self.n // 256
        self.card.run(self.summary, {1: self.p, 2: self.r, 3: self.m}, -(-groups // 64),
                      {"width": WIDTH, "groups": groups, "conditions": many}, layers=many)

    def send(self, kind, states, low):
        """Dà alla scheda un gruppo di condizioni (al più `most`) e la fa partire, senza aspettarla."""
        self.rules(states, [low] * len(states))
        self.card.run(self.evaluate[kind], {0: self.populations[kind % POPULATIONS], 1: self.p, 2: self.r},
                      -(-self.n // 64), {"n": self.n, "width": WIDTH, "conditions": len(states)}, layers=len(states))
        if kind != WHOLE:
            self.summarise(len(states))
        self.card.flush()

    def receive(self, kind, states, high, low):
        """Riprende i riassunti del gruppo mandato: per ogni condizione (esiste, quanti sopra la soglia)."""
        many, groups = len(states), self.n // 256
        take = lambda: self.card.take(self.m, 3 * many * groups).reshape(many, groups, 3).transpose(2, 0, 1)
        whole = np.ones(many)
        if kind == WHOLE:  # prima la somma di tutti, poi le soglie riportate a quella somma
            self.summarise(many)
            whole = take()[2].sum(axis=1, dtype=np.float64)
            self.rules(states, low * whole)
            self.summarise(many)
        tops, counts, _ = take()
        return [(bool(top > high * size), int(count)) for top, count, size in zip(tops.max(axis=1), counts.sum(axis=1), whole)]

    def close(self):
        self.card.drop(self.populations + [self.p, self.r, self.m])


def levels(processor, kind):
    """Le due soglie, prese dove le condizioni sono vere circa una volta su due."""
    found = []
    for r in processor.results(kind, [state(100 + code) for code in range(9)]):
        r = r.astype(np.float64)
        found.append(np.sort(r / r.sum() if kind == WHOLE else r))
    return float(np.median([r[-1] for r in found])), float(np.median([r[-ENOUGH] for r in found]))


class Engine:
    """Chi calcola cosa. `tasks` è una lista di (tipo, stati): restituisce i risultati nello stesso ordine."""

    def __init__(self, processor, on_card, thresholds, on_processor, together):
        self.processor, self.on_card, self.thresholds = processor, on_card, thresholds
        self.on_processor, self.together = on_processor, together
        self.shares = [0, 0]  # condizioni fatte dal processore, dalla scheda

    def __call__(self, tasks):
        found = [None] * len(tasks)
        mine = [place for place, (kind, _) in enumerate(tasks) if kind in self.on_processor]
        parts = [(place, first) for place, (kind, states) in enumerate(tasks) if kind not in self.on_processor
                 for first in range(0, len(states), self.on_card.most)]

        def here(place):
            kind, states = tasks[place]
            found[place] = self.processor.decide(kind, states, *self.thresholds[kind])
            self.shares[0] += len(states)

        for place, first in parts:
            kind, states = tasks[place]
            part = states[first:first + self.on_card.most]
            self.on_card.send(kind, part, self.thresholds[kind][1])
            if self.together and mine:  # mentre la scheda lavora
                here(mine.pop(0))
            found[place] = (found[place] or []) + self.on_card.receive(kind, part, *self.thresholds[kind])
            self.shares[1] += len(part)
        for place in mine:
            here(place)
        return found


def forest(engine):
    """Tutti i cammini affiancati. Restituisce (cammini, condizioni calcolate)."""
    nodes, states, paths = list(range(WALKS)), [state(walk) for walk in range(WALKS)], [[] for _ in range(WALKS)]
    computed = 0
    for depth in range(DEPTH):
        branch, waiting = [2] * WALKS, list(range(WALKS))  # 2 = ELSE
        for attempt in (0, 1):  # l'IF di tutti, poi l'ELIF solo di chi ha l'IF falso
            kinds = {}
            for walk in waiting:
                kinds.setdefault((nodes[walk] * 3 + attempt * 5) % len(KINDS), []).append(walk)
            order = sorted(kinds)
            found = engine([(kind, [states[walk] for walk in kinds[kind]]) for kind in order])
            for kind, results in zip(order, found):
                computed += len(results)
                for walk, (exists, count) in zip(kinds[kind], results):
                    if (exists, count >= ENOUGH)[(nodes[walk] + attempt) % 2]:
                        branch[walk] = attempt
            waiting = [walk for walk in waiting if branch[walk] == 2]
        for walk in range(WALKS):
            paths[walk].append(branch[walk])
            nodes[walk] = nodes[walk] * 3 + branch[walk] + 1
            states[walk] = state(nodes[walk] * 0.37 + depth)  # lo stato dopo il nodo dipende solo dal ramo preso
    return paths, computed


def main():
    card = Card()
    programs = ([card.program(EVALUATE.replace("START", start).replace("STEP", step).replace("END", end))
                 for _, start, step, end, _ in KINDS], card.program(SUMMARY))
    names = [name for name, *_ in KINDS]
    kept = {names.index(name) for name in ON_PROCESSOR}
    ways = (("processore", set(range(len(KINDS))), False), ("scheda", set(), False),
            ("ibrido, in fila", kept, False), ("ibrido, insieme", kept, True))
    rows = []
    with ThreadPoolExecutor(THREADS) as pool:
        for n in SIZES:
            populations = [alternatives(n, which) for which in range(POPULATIONS)]
            processor, on_card = OnProcessor(populations, pool), OnCard(card, programs, populations)
            thresholds = [levels(processor, kind) for kind in range(len(KINDS))]
            found = []
            for name, on_processor, together in ways:
                show(f"{n} alternative  {name}")
                engine = Engine(processor, on_card, thresholds, on_processor, together)
                started = time.perf_counter()
                paths, computed = forest(engine)
                found.append((time.perf_counter() - started, paths, computed, engine.shares))
            card.check("albero")
            on_card.close()
            rows.append((n, found, heat()))

    print("\r" + " " * 70 + f"\r{card.name}  processore a {THREADS} fili  {WALKS} cammini di {DEPTH} nodi  "
          f"alternative di {WIDTH} numeri  al processore: {', '.join(ON_PROCESSOR)}")
    print("millisecondi a condizione sull'albero intero")
    print(f"{'alternative':>11}  {'condizioni':>10}  {'processore':>10}  {'scheda':>8}  {'ibrido, in fila':>15}  {'ibrido, insieme':>15}  "
          f"{'scheda/proc.':>12}  {'in fila/proc.':>13}  {'insieme/proc.':>13}  {'insieme/scheda':>14}  "
          f"{'cammini identici':>16}  {'al processore':>13}  gradi")
    for n, found, degrees in rows:
        times = [took / computed * 1000 for took, _, computed, _ in found]
        same = [sum(path == other for path, other in zip(paths, found[0][1])) for _, paths, _, _ in found[1:]]
        mine, theirs = found[3][3]
        print(f"{n:>11}  {found[0][2]:>10}  {times[0]:10.2f}  {times[1]:8.2f}  {times[2]:15.2f}  {times[3]:15.2f}  "
              + "  ".join(f"{'×' + format(times[0] / times[way], '.2f'):>{wide}}" for way, wide in ((1, 12), (2, 13), (3, 13)))
              + f"  {'×' + format(times[1] / times[3], '.2f'):>14}  {'+'.join(str(count) for count in same):>16}  "
              f"{mine / (mine + theirs):13.0%}" + (f"  {degrees:.0f}" if degrees is not None else "  -"))
    print(f"   (cammini identici al processore, su {WALKS}: scheda + ibrido in fila + ibrido insieme; "
          "«al processore» = parte delle condizioni che l'ibrido lascia al processore)")


main()
