"""Un albero di condizioni dove ogni condizione è un calcolo su una popolazione di alternative.

Un nodo non confronta due numeri. Prende lo stato `s` e applica la stessa operazione
a N alternative `a_i` insieme:

    r_i = f(s, a_i)        i = 1 … N

poi dal vettore dei risultati si ricava una decisione, e il processore sceglie il ramo.

- La scheda grafica calcola tutti gli r_i. Le alternative restano sulla scheda; a ogni
  condizione va solo lo stato (`WIDTH` numeri).
- Il processore tiene l'albero, decide il ramo e quando proseguire (l'ELIF si calcola
  solo se l'IF è falso).

Qui f è: per ognuno dei `WIDTH` numeri a dell'alternativa si parte da v = a e si ripete `giri` volte
v = tanh(a·s_k + v·(s_k+1 + spinta)); r_i è la somma. `giri` dice quanto pesa il calcolo dentro la condizione.

Quattro modi di fare del vettore una decisione:

- esiste       c'è almeno un r_i sopra la soglia alta;
- soglia       quanti r_i stanno sopra la soglia (la condizione: almeno `ENOUGH`);
- massimo      quale alternativa vince;
- migliori K   quali sono le `BEST` alternative migliori.

Tre modi di lavorare, a confronto:

- processore             tutto con numpy, a tutti i fili;
- scheda, vettore        la scheda calcola, tutto il vettore torna, il processore decide;
- scheda, riassunto      la scheda calcola e riassume a blocchi di 256 (il massimo e quanti
                         sopra la soglia): tornano solo i riassunti, e per «massimo» e
                         «migliori K» i soli blocchi che servono. Il risultato è esatto.

Prova 1: una condizione sola, al crescere di N e dei giri: tempi, e se la decisione
della scheda è la stessa del processore su `TRIALS` stati diversi, modo per modo.
Scheda e processore fanno gli stessi conti con arrotondamenti diversi: quando due
alternative valgono quasi uguale possono scegliere l'una o l'altra. Per «massimo» si
dà quindi anche la perdita (di quanto la scelta della scheda vale meno della migliore,
contata sul processore) e per «migliori K» quante delle K coincidono.

Prova 2: l'albero. `WALKS` cammini di `DEPTH` nodi; a ogni nodo IF … ELIF … ELSE, tre
rami. Lo stato dopo ogni nodo dipende solo dal ramo preso: se processore e scheda
decidono uguale, i cammini sono identici. Si contano i cammini identici e il tempo.
L'albero si fa due volte: con tutti e quattro i modi di decidere, e con i soli
«esiste» e «soglia», che guardano i valori e non chi ha vinto.

Niente sorteggi. Gira sul corpo:

    python3 -B experiments/condition_tree.py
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

SIZES = (1 << 10, 1 << 12, 1 << 14, 1 << 16, 1 << 18, 1 << 20)  # alternative per condizione
ROUNDS = (1, 4, 16)  # giri: il peso del calcolo
WIDTH = 16  # numeri di un'alternativa e dello stato
ENOUGH = 64  # «soglia»: quante alternative sopra la soglia servono
BEST = 16  # «migliori K»
TRIALS = 20  # stati diversi su cui si confrontano le decisioni
SECONDS = 1.0  # durata minima di una misura
TREE, WEIGHT = 1 << 16, 4  # alternative e giri nelle condizioni dell'albero
POPULATIONS = 4  # popolazioni di alternative fra cui pescano i nodi
WALKS, DEPTH = 100, 8  # cammini nell'albero e nodi per cammino
PIECE = 1 << 16  # numeri lavorati insieme da un filo del processore
THREADS = os.cpu_count() or 1
KINDS = ("esiste", "soglia", "massimo", "migliori K")

EVALUATE = """#version 310 es
precision highp float;
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer A { float a[]; };
layout(std430, binding = 1) readonly buffer S { float s[]; };
layout(std430, binding = 2) writeonly buffer R { float r[]; };
uniform uint n;
uniform uint width;
uniform uint rounds;
uniform float shift;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= n) return;
    uint row = i * width;
    float sum = 0.0;
    for (uint k = 0u; k < width; k++) {
        float value = a[row + k];
        float weight = s[k];
        float push = s[(k + 1u) % width] + shift;
        float base = value * weight;
        for (uint t = 0u; t < rounds; t++) value = tanh(base + value * push);
        sum += value;
    }
    r[i] = sum;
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
    for (uint j = 0u; j < 256u; j++) {
        float value = r[start + j];
        top = max(top, value);
        if (value > theta) count += 1.0;
    }
    m[2u * group] = top;
    m[2u * group + 1u] = count;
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


def holds(kind, found):
    """Dalla decisione al vero/falso della condizione."""
    if kind == 0:
        return found
    if kind == 1:
        return found >= ENOUGH
    if kind == 2:
        return found % 2 == 0  # vince un'alternativa di posto pari
    return 2 * sum(place % 2 == 0 for place in found) > BEST  # fra le migliori prevalgono i posti pari


class OnProcessor:
    def __init__(self, populations, pool):
        self.populations, self.pool = populations, pool

    def results(self, which, s, shift, rounds):
        a = self.populations[which]
        r, push = np.empty(len(a), np.float32), np.roll(s, -1) + np.float32(shift)

        def piece(first):
            part = a[first:first + PIECE // WIDTH].copy()
            base = part * s
            for _ in range(rounds):
                part *= push
                part += base
                np.tanh(part, out=part)
            r[first:first + PIECE // WIDTH] = part.sum(axis=1)

        list(self.pool.map(piece, range(0, len(a), PIECE // WIDTH)))
        return r

    def decide(self, kind, which, s, shift, rounds, high, low):
        return decision(kind, self.results(which, s, shift, rounds), high, low)


def decision(kind, r, high, low):
    """Dal vettore intero alla decisione."""
    if kind == 0:
        return bool(r.max() > high)
    if kind == 1:
        return int(np.count_nonzero(r > low))
    if kind == 2:
        return int(r.argmax())
    return tuple(sorted(np.argpartition(r, -BEST)[-BEST:].tolist()))


class OnCard:
    def __init__(self, card, populations):
        self.card, self.n = card, len(populations[0])
        self.evaluate, self.summary = card.program(EVALUATE), card.program(SUMMARY)
        self.populations = [card.block(a.size, a) for a in populations]
        self.s, self.r, self.m = card.block(WIDTH), card.block(self.n), card.block(2 * (self.n // 256))
        card.finish()

    def compute(self, which, s, shift, rounds):
        self.card.give(self.s, s)
        self.card.run(self.evaluate, {0: self.populations[which], 1: self.s, 2: self.r}, -(-self.n // 64),
                      {"n": self.n, "width": WIDTH, "rounds": rounds}, {"shift": shift})

    def decide_whole(self, kind, which, s, shift, rounds, high, low):
        """Tutto il vettore torna e decide il processore."""
        self.compute(which, s, shift, rounds)
        return decision(kind, self.card.take(self.r, self.n), high, low)

    def decide(self, kind, which, s, shift, rounds, high, low):
        """Tornano solo i riassunti dei blocchi, più i blocchi che servono."""
        card, groups = self.card, self.n // 256
        self.compute(which, s, shift, rounds)
        card.run(self.summary, {2: self.r, 3: self.m}, -(-groups // 64), {"n": self.n}, {"theta": low})
        tops, counts = card.take(self.m, 2 * groups).reshape(groups, 2).T
        if kind == 0:
            return bool(tops.max() > high)
        if kind == 1:
            return int(counts.sum())
        if kind == 2:
            group = int(tops.argmax())
            return group * 256 + int(card.take(self.r, 256, group * 256).argmax())
        chosen = sorted(np.argpartition(tops, -BEST)[-BEST:].tolist()) if groups > BEST else list(range(groups))
        values = np.concatenate([card.take(self.r, 256, group * 256) for group in chosen])
        places = np.concatenate([np.arange(group * 256, group * 256 + 256) for group in chosen])
        return tuple(sorted(places[np.argpartition(values, -BEST)[-BEST:]].tolist()))

    def close(self):
        self.card.drop(self.populations + [self.s, self.r, self.m])


def levels(processor, rounds):
    """Le due soglie, prese dove le condizioni sono vere circa una volta su due."""
    found = [np.sort(processor.results(0, state(100 + code), 0.0, rounds)) for code in range(9)]
    return float(np.median([r[-1] for r in found])), float(np.median([r[-ENOUGH] for r in found]))


def timed(job):
    steps, started = 0, time.perf_counter()
    while steps < 3 or time.perf_counter() - started < SECONDS:
        job(steps)
        steps += 1
    return (time.perf_counter() - started) / steps


def condition(node, branch, kinds):
    """La condizione di un nodo: (modo di decidere, popolazione, spinta). `branch` 0 è l'IF, 1 l'ELIF."""
    return (kinds[(node + branch * (len(kinds) // 2)) % len(kinds)], (node * 7 + branch * 3) % POPULATIONS,
            ((node * 5 + branch) % 9 - 4) / 20)


def walk(decide, start, high, low, kinds):
    """Un cammino nell'albero: restituisce i rami presi e quante condizioni ha calcolato."""
    path, node, s, computed = [], start, state(start), 0
    for depth in range(DEPTH):
        branch = 2  # ELSE
        for attempt in (0, 1):
            kind, which, shift = condition(node, attempt, kinds)
            computed += 1
            if holds(kind, decide(kind, which, s, shift, WEIGHT, high, low)):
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
            for rounds in ROUNDS:
                show(f"una condizione  {n} alternative  {rounds} giri")
                high, low = levels(processor, rounds)
                same, apart, loss, shared = [[0, 0] for _ in KINDS], 0.0, 0.0, 0
                for trial in range(TRIALS):
                    s = state(trial)
                    r = processor.results(0, s, 0.0, rounds)
                    on_card.compute(0, s, 0.0, rounds)
                    apart = max(apart, float(np.abs(r - card.take(on_card.r, n)).max()))
                    for kind in range(4):
                        expected = decision(kind, r, high, low)
                        for way, decide in enumerate((on_card.decide_whole, on_card.decide)):
                            found = decide(kind, 0, s, 0.0, rounds, high, low)
                            same[kind][way] += found == expected
                            if kind == 2:
                                loss = max(loss, float(r.max() - r[found]))
                            if kind == 3:
                                shared += len(set(found) & set(expected))
                card.check("condizione")
                times = [timed(lambda step: way(2, 0, state(step % TRIALS), 0.0, rounds, high, low))
                         for way in (processor.decide, on_card.decide_whole, on_card.decide)]
                single.append((n, rounds, times, same, apart, loss, shared / (2 * TRIALS * BEST), heat()))
            on_card.close()

        show("albero")
        populations = [alternatives(TREE, which) for which in range(POPULATIONS)]
        processor, on_card = OnProcessor(populations, pool), OnCard(card, populations)
        high, low = levels(processor, WEIGHT)
        trees = []
        for title, kinds in (("tutti e quattro i modi di decidere", (0, 1, 2, 3)), ("solo «esiste» e «soglia»", (0, 1))):
            tree = []
            for name, decide in (("processore", processor.decide), ("scheda, vettore", on_card.decide_whole),
                                 ("scheda, riassunto", on_card.decide)):
                show(f"albero  {name}")
                started = time.perf_counter()
                walks = [walk(decide, start, high, low, kinds) for start in range(WALKS)]
                tree.append((name, time.perf_counter() - started, walks))
            trees.append((title, tree))
        card.check("albero")
        on_card.close()

    print("\r" + " " * 60 + f"\r{card.name}  processore a {THREADS} fili  alternative di {WIDTH} numeri")
    print(f"\n1. una condizione (tempi col modo «massimo»; decisioni uguali al processore su {TRIALS} stati)")
    print(f"{'alternative':>11} {'giri':>4}  {'processore':>10}  {'scheda, vettore':>15}  {'scheda, riassunto':>17}  "
          f"{'vettore/proc.':>13}  {'riassunto/proc.':>15}  {'mln alternative/s':>17}  {'esiste':>7}  {'soglia':>7}  "
          f"{'massimo':>7}  {'perdita':>8}  {'migliori K':>10}  {'in comune':>9}  {'scarto':>8}  gradi")
    for n, rounds, (cpu, whole, brief), same, apart, loss, shared, degrees in single:
        print(f"{n:>11} {rounds:>4}  {cpu * 1000:7.2f} ms  {whole * 1000:12.2f} ms  {brief * 1000:14.2f} ms  "
              f"{'×' + format(cpu / whole, '.2f'):>13}  {'×' + format(cpu / brief, '.2f'):>15}  "
              f"{n / min(cpu, whole, brief) / 1e6:17.1f}  "
              + "  ".join(f"{f'{same[kind][0]}+{same[kind][1]}':>7}" for kind in (0, 1, 2))
              + f"  {loss:8.1e}  {f'{same[3][0]}+{same[3][1]}':>10}  {shared:9.0%}  {apart:8.1e}"
              + (f"  {degrees:.0f}" if degrees is not None else "  -"))
    print("   (decisioni uguali al processore: col vettore intero + col riassunto; perdita = di quanto la scelta della scheda "
          "vale meno della migliore; scarto = massima differenza fra i due vettori)")

    for title, tree in trees:
        reference = tree[0][2]
        print(f"\n2. l'albero con {title}: {WALKS} cammini di {DEPTH} nodi, {TREE} alternative per condizione, {WEIGHT} giri")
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
