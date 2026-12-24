"""Otto tipi di condizione dentro il nodo: dove la scheda grafica rende e dove no.

Come in condition_tree.py un nodo calcola r_i = f(s, a_i) su N alternative insieme e
ne ricava una decisione. Là f era una sola. Qui se ne provano otto, su alternative e
stato di `WIDTH` numeri (a = un numero dell'alternativa, s = quello dello stato allo
stesso posto, s' = quello dello stato al posto dopo):

- ReLU       r = Σ max(0, a·s + s')
- Sigmoid    r = Σ 1 / (1 + exp(−(a·s + s')))
- Softmax    punteggio Σ a·s per alternativa, poi softmax su tutta la popolazione:
             r_i è la parte di probabilità dell'alternativa i (serve la somma di tutte)
- AND        r = min (a − s): sopra zero solo se tutti i requisiti sono soddisfatti
- OR         r = max (a − s): sopra zero se almeno un requisito è soddisfatto
- DISTANCE   r = −Σ (a − s)²: l'alternativa più vicina allo stato ha il valore più alto
- SCORE      r = Σ a·s: somma pesata delle caratteristiche
- COUNT      r = quante caratteristiche superano la loro soglia, a > s

Le decisioni sono le due che guardano i valori: «esiste» (un r_i sopra la soglia alta)
e «soglia» (quanti r_i sopra la soglia; la condizione è vera se sono almeno `ENOUGH`).

Tre modi di lavorare, come nell'altro test: processore; scheda con tutto il vettore
che torna; scheda che riassume a blocchi di 256 e fa tornare solo i riassunti.

Prova 1: ogni tipo a tre grandezze: tempi, e su `TRIALS` stati se la scheda decide
come il processore («esiste», il conteggio esatto, il vero/falso di «soglia»).

Prova 2: un albero con condizioni di tutti gli otto tipi: `WALKS` cammini di `DEPTH`
nodi, IF … ELIF … ELSE. Cammini identici al processore e tempo.

Niente sorteggi. Gira sul corpo:

    python3 -B experiments/condition_kinds.py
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

SIZES = (1 << 12, 1 << 16, 1 << 20)  # alternative per condizione
WIDTH = 16  # numeri di un'alternativa e dello stato
ENOUGH = 64  # «soglia»: quante alternative sopra la soglia servono
TRIALS = 20  # stati diversi su cui si confrontano le decisioni
SECONDS = 1.0  # durata minima di una misura
TREE = 1 << 16  # alternative nelle condizioni dell'albero
POPULATIONS = 4  # popolazioni di alternative fra cui pescano i nodi
WALKS, DEPTH = 100, 8  # cammini nell'albero e nodi per cammino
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

EVALUATE = """#version 310 es
precision highp float;
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer A { float a[]; };
layout(std430, binding = 1) readonly buffer S { float s[]; };
layout(std430, binding = 2) writeonly buffer R { float r[]; };
uniform uint n;
uniform uint width;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= n) return;
    uint row = i * width;
    float acc = START;
    for (uint k = 0u; k < width; k++) {
        float v = a[row + k];
        float w = s[k];
        float u = s[(k + 1u) % width];
        STEP
    }
    r[i] = END;
}
"""

SUMMARY = """#version 310 es
precision highp float;
layout(local_size_x = 64) in;
layout(std430, binding = 2) readonly buffer R { float r[]; };
layout(std430, binding = 3) writeonly buffer M { float m[]; };
uniform uint n;
uniform float theta;
void main() {
    uint group = gl_GlobalInvocationID.x;
    uint start = group * 256u;
    if (start >= n) return;
    float top = r[start];
    float count = 0.0;
    float sum = 0.0;
    for (uint j = 0u; j < 256u; j++) {
        float value = r[start + j];
        top = max(top, value);
        sum += value;
        if (value > theta) count += 1.0;
    }
    m[3u * group] = top;
    m[3u * group + 1u] = count;
    m[3u * group + 2u] = sum;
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


def decision(r, high, low):
    """Dal vettore alle due decisioni: (esiste, quanti sopra la soglia)."""
    return bool(r.max() > high), int(np.count_nonzero(r > low))


class OnProcessor:
    def __init__(self, populations, pool):
        self.populations, self.pool = populations, pool

    def results(self, kind, which, s):
        a, job = self.populations[which], KINDS[kind][4]
        r, push, rows = np.empty(len(a), np.float32), np.roll(s, -1), PIECE // WIDTH

        def piece(first):
            r[first:first + rows] = job(a[first:first + rows], s, push)

        list(self.pool.map(piece, range(0, len(a), rows)))
        return r

    def decide(self, kind, which, s, high, low):
        r = self.results(kind, which, s)
        if kind == WHOLE:
            whole = float(r.sum(dtype=np.float64))
            high, low = high * whole, low * whole
        return decision(r, high, low)


class OnCard:
    def __init__(self, card, populations):
        self.card, self.n = card, len(populations[0])
        self.evaluate = [card.program(EVALUATE.replace("START", start).replace("STEP", step).replace("END", end))
                         for _, start, step, end, _ in KINDS]
        self.summary = card.program(SUMMARY)
        self.populations = [card.block(a.size, a) for a in populations]
        self.s, self.r, self.m = card.block(WIDTH), card.block(self.n), card.block(3 * (self.n // 256))
        card.finish()

    def compute(self, kind, which, s):
        self.card.give(self.s, s)
        self.card.run(self.evaluate[kind], {0: self.populations[which], 1: self.s, 2: self.r}, -(-self.n // 64),
                      {"n": self.n, "width": WIDTH})

    def brief(self, theta):
        """I riassunti dei blocchi: (massimi, quanti sopra `theta`, somme)."""
        groups = self.n // 256
        self.card.run(self.summary, {2: self.r, 3: self.m}, -(-groups // 64), {"n": self.n}, {"theta": theta})
        return self.card.take(self.m, 3 * groups).reshape(groups, 3).T

    def decide_whole(self, kind, which, s, high, low):
        """Tutto il vettore torna e decide il processore."""
        self.compute(kind, which, s)
        r = self.card.take(self.r, self.n)
        if kind == WHOLE:
            whole = float(r.sum(dtype=np.float64))
            high, low = high * whole, low * whole
        return decision(r, high, low)

    def decide(self, kind, which, s, high, low):
        """Tornano solo i riassunti dei blocchi."""
        self.compute(kind, which, s)
        if kind == WHOLE:  # prima la somma di tutti, poi le soglie riportate a quella somma
            whole = float(self.brief(0.0)[2].sum(dtype=np.float64))
            high, low = high * whole, low * whole
        tops, counts, _ = self.brief(low)
        return bool(tops.max() > high), int(counts.sum())

    def close(self):
        self.card.drop(self.populations + [self.s, self.r, self.m])


def levels(processor, kind):
    """Le due soglie, prese dove le condizioni sono vere circa una volta su due."""
    found = []
    for code in range(9):
        r = processor.results(kind, 0, state(100 + code)).astype(np.float64)
        found.append(np.sort(r / r.sum() if kind == WHOLE else r))
    return float(np.median([r[-1] for r in found])), float(np.median([r[-ENOUGH] for r in found]))


def timed(job):
    steps, started = 0, time.perf_counter()
    while steps < 3 or time.perf_counter() - started < SECONDS:
        job(steps)
        steps += 1
    return (time.perf_counter() - started) / steps


def walk(decide, start, thresholds):
    """Un cammino nell'albero: restituisce i rami presi e quante condizioni ha calcolato."""
    path, node, s, computed = [], start, state(start), 0
    for depth in range(DEPTH):
        branch = 2  # ELSE
        for attempt in (0, 1):  # l'IF, poi l'ELIF solo se l'IF è falso
            kind = (node * 3 + attempt * 5) % len(KINDS)
            exists, count = decide(kind, (node * 7 + attempt * 3) % POPULATIONS, s, *thresholds[kind])
            computed += 1
            if (exists, count >= ENOUGH)[(node + attempt) % 2]:
                branch = attempt
                break
        path.append(branch)
        node = node * 3 + branch + 1
        s = state(node * 0.37 + depth)  # lo stato dopo il nodo dipende solo dal ramo preso
    return tuple(path), computed


def main():
    card = Card()
    single = []
    with ThreadPoolExecutor(THREADS) as pool:
        for n in SIZES:
            populations = [alternatives(n, 0)]
            processor, on_card = OnProcessor(populations, pool), OnCard(card, populations)
            for kind, (name, *_) in enumerate(KINDS):
                show(f"{name}  {n} alternative")
                high, low = levels(processor, kind)
                same = [[0, 0, 0], [0, 0, 0]]  # per modo della scheda: esiste, conteggio, condizione
                for trial in range(TRIALS):
                    s = state(trial)
                    exists, count = processor.decide(kind, 0, s, high, low)
                    for way, decide in enumerate((on_card.decide_whole, on_card.decide)):
                        found = decide(kind, 0, s, high, low)
                        same[way][0] += found[0] == exists
                        same[way][1] += found[1] == count
                        same[way][2] += (found[1] >= ENOUGH) == (count >= ENOUGH)
                card.check(name)
                times = [timed(lambda step: way(kind, 0, state(step % TRIALS), high, low))
                         for way in (processor.decide, on_card.decide_whole, on_card.decide)]
                single.append((name, n, times, same, heat()))
            on_card.close()

        show("albero")
        populations = [alternatives(TREE, which) for which in range(POPULATIONS)]
        processor, on_card = OnProcessor(populations, pool), OnCard(card, populations)
        thresholds = [levels(processor, kind) for kind in range(len(KINDS))]
        tree = []
        for name, decide in (("processore", processor.decide), ("scheda, vettore", on_card.decide_whole),
                             ("scheda, riassunto", on_card.decide)):
            show(f"albero  {name}")
            started = time.perf_counter()
            walks = [walk(decide, start, thresholds) for start in range(WALKS)]
            tree.append((name, time.perf_counter() - started, walks))
        card.check("albero")
        on_card.close()

    print("\r" + " " * 60 + f"\r{card.name}  processore a {THREADS} fili  alternative di {WIDTH} numeri")
    print(f"\n1. una condizione per tipo (decisioni uguali al processore su {TRIALS} stati: col vettore + col riassunto)")
    print(f"{'condizione':>10} {'alternative':>11}  {'processore':>10}  {'scheda, vettore':>15}  {'scheda, riassunto':>17}  "
          f"{'vettore/proc.':>13}  {'riassunto/proc.':>15}  {'mln alternative/s':>17}  {'esiste':>7}  {'conteggio':>9}  "
          f"{'vero/falso':>10}  gradi")
    for name, n, (cpu, whole, brief), same, degrees in single:
        print(f"{name:>10} {n:>11}  {cpu * 1000:7.2f} ms  {whole * 1000:12.2f} ms  {brief * 1000:14.2f} ms  "
              f"{'×' + format(cpu / whole, '.2f'):>13}  {'×' + format(cpu / brief, '.2f'):>15}  "
              f"{n / min(cpu, whole, brief) / 1e6:17.1f}  "
              + "  ".join(f"{f'{same[0][which]}+{same[1][which]}':>{wide}}" for which, wide in ((0, 7), (1, 9), (2, 10)))
              + (f"  {degrees:.0f}" if degrees is not None else "  -"))

    reference = tree[0][2]
    print(f"\n2. l'albero con gli otto tipi: {WALKS} cammini di {DEPTH} nodi, {TREE} alternative per condizione")
    print(f"{'modo':>18}  {'tempo':>8}  {'condizioni':>10}  {'ms a condizione':>15}  {'rispetto al processore':>22}  "
          f"{'cammini identici':>16}  {'nodi decisi uguale':>18}  rami presi IF/ELIF/ELSE")
    for name, took, walks in tree:
        computed = sum(count for _, count in walks)
        equal = sum(path == other for (path, _), (other, _) in zip(walks, reference))
        nodes = 0
        for (path, _), (other, _) in zip(walks, reference):  # fino al primo ramo diverso
            for branch, expected in zip(path, other):
                if branch != expected:
                    break
                nodes += 1
        taken = [sum(path.count(branch) for path, _ in walks) for branch in range(3)]
        print(f"{name:>18}  {took:6.2f} s  {computed:>10}  {took / computed * 1000:15.2f}  "
              f"{'×' + format(tree[0][1] / took, '.2f'):>22}  {f'{equal} su {WALKS}':>16}  "
              f"{f'{nodes} su {WALKS * DEPTH}':>18}  {taken[0]}/{taken[1]}/{taken[2]}")


main()
