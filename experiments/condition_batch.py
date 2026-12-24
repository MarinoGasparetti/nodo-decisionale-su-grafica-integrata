"""Da quante alternative in su conviene la scheda, mandandole le condizioni a gruppi.

L'albero è quello di condition_kinds.py (otto tipi di condizione, decisioni «esiste» e
«soglia», IF … ELIF … ELSE), con una differenza: ogni tipo di condizione guarda sempre
la stessa popolazione di alternative. Così le condizioni dello stesso tipo si possono
calcolare insieme.

I `WALKS` cammini avanzano affiancati, un nodo alla volta. A ogni passo le condizioni da
calcolare si raccolgono per tipo. Quattro modi di lavorare, con gli stessi cammini:

- processore, una alla volta    ogni condizione divisa fra tutti i fili;
- processore, a gruppi          tutte le condizioni di un tipo divise insieme fra i fili;
- scheda, una alla volta        un invio alla scheda per condizione;
- scheda, a gruppi              un invio solo per tutte le condizioni di un tipo (fino a
                                `GROUP`, e meno quando i risultati non starebbero in
                                `ROOM` numeri): vanno gli stati, tornano i riassunti.

Sulla scheda si lavora come negli altri test: un programma calcola i risultati, un
altro li riassume a blocchi di 256. (Fusi in un programma solo, provato, vanno cinque
volte più piano.)

Si prova a `SIZES` alternative per condizione, da 65.536 a 1.048.576. Per ogni grandezza:
il tempo a condizione dei quattro modi, se i cammini sono identici, e tipo per tipo quanto
rende la scheda a gruppi rispetto al miglior modo del processore.

Poi si cerca la grandezza esatta oltre la quale la scheda conviene sull'albero intero:
fra le due grandezze dove il rapporto passa da sotto a sopra 1 si dimezza l'intervallo
`REFINE` volte. Le misure hanno il loro rumore: il confine vale come ordine di grandezza.

Niente sorteggi. Gira sul corpo:

    python3 -B experiments/condition_batch.py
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

SIZES = (65536, 98304, 131072, 196608, 262144, 393216, 524288, 786432, 1048576)  # alternative per condizione
WIDTH = 16  # numeri di un'alternativa e dello stato
ENOUGH = 64  # «soglia»: quante alternative sopra la soglia servono
POPULATIONS = 4  # popolazioni di alternative: il tipo di condizione dice quale
WALKS, DEPTH = 100, 8  # cammini nell'albero e nodi per cammino
GROUP = 32  # condizioni al massimo in un invio alla scheda
ROOM = 1 << 24  # risultati al massimo tenuti sulla scheda in una volta
REFINE = 4  # dimezzamenti per trovare il confine
PIECE = 1 << 16  # numeri lavorati insieme da un filo del processore
THREADS = os.cpu_count() or 1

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
WAYS = ("processore, una alla volta", "processore, a gruppi", "scheda, una alla volta", "scheda, a gruppi")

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

    def brief(self, many):
        """I riassunti dei blocchi di ogni condizione: (massimi, quanti sopra la soglia, somme), una riga a condizione."""
        card, groups = self.card, self.n // 256
        card.run(self.summary, {1: self.p, 2: self.r, 3: self.m}, -(-groups // 64),
                 {"width": WIDTH, "groups": groups, "conditions": many}, layers=many)
        return card.take(self.m, 3 * many * groups).reshape(many, groups, 3).transpose(2, 0, 1)

    def decide(self, kind, states, high, low):
        found = []
        for first in range(0, len(states), self.most):
            part = states[first:first + self.most]
            self.rules(part, [low] * len(part))
            self.card.run(self.evaluate[kind], {0: self.populations[kind % POPULATIONS], 1: self.p, 2: self.r},
                          -(-self.n // 64), {"n": self.n, "width": WIDTH, "conditions": len(part)}, layers=len(part))
            whole = np.ones(len(part))
            if kind == WHOLE:  # prima la somma di tutti, poi le soglie riportate a quella somma
                whole = self.brief(len(part))[2].sum(axis=1, dtype=np.float64)
                self.rules(part, low * whole)
            tops, counts, _ = self.brief(len(part))
            found += [(bool(top > high * size), int(count))
                      for top, count, size in zip(tops.max(axis=1), counts.sum(axis=1), whole)]
        return found

    def close(self):
        self.card.drop(self.populations + [self.p, self.r, self.m])

def levels(processor, kind):
    """Le due soglie, prese dove le condizioni sono vere circa una volta su due."""
    found = []
    for r in processor.results(kind, [state(100 + code) for code in range(9)]):
        r = r.astype(np.float64)
        found.append(np.sort(r / r.sum() if kind == WHOLE else r))
    return float(np.median([r[-1] for r in found])), float(np.median([r[-ENOUGH] for r in found]))


def forest(decide, thresholds, together):
    """Tutti i cammini affiancati. Restituisce (cammini, secondi per tipo, condizioni per tipo)."""
    nodes, states, paths = list(range(WALKS)), [state(walk) for walk in range(WALKS)], [[] for _ in range(WALKS)]
    spent, computed = [0.0] * len(KINDS), [0] * len(KINDS)
    for depth in range(DEPTH):
        branch, waiting = [2] * WALKS, list(range(WALKS))  # 2 = ELSE
        for attempt in (0, 1):  # l'IF di tutti, poi l'ELIF solo di chi ha l'IF falso
            kinds = {}
            for walk in waiting:
                kinds.setdefault((nodes[walk] * 3 + attempt * 5) % len(KINDS), []).append(walk)
            for kind in sorted(kinds):
                size = GROUP if together else 1
                for first in range(0, len(kinds[kind]), size):
                    batch = kinds[kind][first:first + size]
                    started = time.perf_counter()
                    found = decide(kind, [states[walk] for walk in batch], *thresholds[kind])
                    spent[kind] += time.perf_counter() - started
                    computed[kind] += len(batch)
                    for walk, (exists, count) in zip(batch, found):
                        if (exists, count >= ENOUGH)[(nodes[walk] + attempt) % 2]:
                            branch[walk] = attempt
            waiting = [walk for walk in waiting if branch[walk] == 2]
        for walk in range(WALKS):
            paths[walk].append(branch[walk])
            nodes[walk] = nodes[walk] * 3 + branch[walk] + 1
            states[walk] = state(nodes[walk] * 0.37 + depth)  # lo stato dopo il nodo dipende solo dal ramo preso
    return paths, spent, computed


def measure(card, programs, pool, n, ways):
    """L'albero a n alternative nei modi chiesti: per modo (cammini, secondi per tipo, condizioni per tipo)."""
    populations = [alternatives(n, which) for which in range(POPULATIONS)]
    processor, on_card = OnProcessor(populations, pool), OnCard(card, programs, populations)
    thresholds = [levels(processor, kind) for kind in range(len(KINDS))]
    found = {}
    for way in ways:
        show(f"{n} alternative  {WAYS[way]}")
        found[way] = forest((processor if way < 2 else on_card).decide, thresholds, way % 2 == 1)
    card.check("albero")
    on_card.close()
    return found


def gain(found):
    """Quanto rende la scheda a gruppi rispetto al miglior modo del processore, sull'albero intero."""
    return min(sum(found[0][1]), sum(found[1][1])) / sum(found[3][1])


def crossing(sizes, gains):
    """La grandezza dove il guadagno passa da sotto a sopra 1, o cosa succede se non passa."""
    if all(value >= 1 for value in gains):
        return f"sempre (già a {sizes[0]})"
    for place in range(1, len(sizes)):
        if gains[place - 1] < 1 <= gains[place]:
            share = (1 - gains[place - 1]) / (gains[place] - gains[place - 1])
            return f"da circa {int(sizes[place - 1] + share * (sizes[place] - sizes[place - 1]))}"
    return f"mai fino a {sizes[-1]}"


def main():
    card = Card()
    programs = ([card.program(EVALUATE.replace("START", start).replace("STEP", step).replace("END", end))
                 for _, start, step, end, _ in KINDS], card.program(SUMMARY))
    rows, steps = [], []
    with ThreadPoolExecutor(THREADS) as pool:
        for n in SIZES:
            found = measure(card, programs, pool, n, range(4))
            rows.append((n, found, heat()))
        gains = [gain(found) for _, found, _ in rows]
        under = next((place for place in range(1, len(SIZES)) if gains[place - 1] < 1 <= gains[place]), None)
        if under is not None:  # si stringe fra le due grandezze dove il guadagno passa 1
            low, high = SIZES[under - 1], SIZES[under]
            for _ in range(REFINE):
                middle = (low + high) // 2 // 256 * 256
                value = gain(measure(card, programs, pool, middle, (0, 1, 3)))
                steps.append((middle, value))
                low, high = (low, middle) if value >= 1 else (middle, high)

    print("\r" + " " * 70 + f"\r{card.name}  processore a {THREADS} fili  {WALKS} cammini di {DEPTH} nodi  "
          f"alternative di {WIDTH} numeri  fino a {GROUP} condizioni per invio")
    print("\n1. l'albero intero: millisecondi a condizione")
    print(f"{'alternative':>11}  {'condizioni':>10}  {'proc., una':>10}  {'proc., gruppi':>13}  {'scheda, una':>11}  "
          f"{'scheda, gruppi':>14}  {'scheda una/proc.':>16}  {'scheda gruppi/proc.':>19}  {'cammini identici':>16}  gradi")
    for n, found, degrees in rows:
        total = sum(found[0][2])
        times = [sum(found[way][1]) / total * 1000 for way in range(4)]
        same = [sum(path == other for path, other in zip(found[way][0], found[0][0])) for way in (1, 2, 3)]
        print(f"{n:>11}  {total:>10}  {times[0]:10.2f}  {times[1]:13.2f}  {times[2]:11.2f}  {times[3]:14.2f}  "
              f"{'×' + format(min(times[:2]) / times[2], '.2f'):>16}  {'×' + format(min(times[:2]) / times[3], '.2f'):>19}  "
              f"{'+'.join(str(count) for count in same):>16}" + (f"  {degrees:.0f}" if degrees is not None else "  -"))
    print(f"   (cammini identici al processore una alla volta, su {WALKS}: processore a gruppi + scheda una alla volta + scheda a gruppi)")

    print("\n2. tipo per tipo: quanto rende la scheda a gruppi rispetto al miglior modo del processore")
    print(f"{'condizione':>10}  " + "  ".join(f"{n:>8}" for n in SIZES) + "  conviene")
    for kind, (name, *_) in enumerate(KINDS):
        each = [min(found[0][1][kind], found[1][1][kind]) / found[3][1][kind] for _, found, _ in rows]
        print(f"{name:>10}  " + "  ".join(f"{'×' + format(value, '.2f'):>8}" for value in each) + f"  {crossing(SIZES, each)}")
    print(f"{'albero':>10}  " + "  ".join(f"{'×' + format(value, '.2f'):>8}" for value in gains) + f"  {crossing(SIZES, gains)}")

    print("\n3. il confine sull'albero intero")
    if steps:
        for middle, value in steps:
            print(f"{middle:>11} alternative  ×{value:.2f}")
        above = [middle for middle, value in steps if value >= 1] + [SIZES[under]]
        below = [middle for middle, value in steps if value < 1] + [SIZES[under - 1]]
        print(f"la scheda a gruppi conviene fra {max(below)} e {min(above)} alternative per condizione in su")
    else:
        print(crossing(SIZES, gains) + ": niente da stringere")


main()
