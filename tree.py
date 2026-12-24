"""L'albero di condizioni col motore ibrido: processore e scheda grafica, ognuno dove rende.

Un nodo non confronta due numeri: applica la stessa operazione a tutta una popolazione
di alternative, r_i = f(s, a_i), e dal vettore ricava una decisione che guarda i valori:

- esiste    c'è almeno un r_i sopra la soglia alta;
- soglia    gli r_i sopra la soglia sono almeno `ENOUGH`.

Ogni nodo è IF … ELIF … ELSE: tre rami. L'ELIF si calcola solo se l'IF è falso.

Molti cammini avanzano affiancati. A ogni passo le condizioni da calcolare si raccolgono
per tipo e per popolazione, e ogni tipo va all'organo che lo fa meglio:

- alla scheda, a gruppi: un invio per tutte le condizioni di un tipo; le alternative
  restano là, vanno gli stati, tornano solo i riassunti a blocchi di 256;
- al processore i tipi che sono somme pesate (Softmax, SCORE);
- mentre la scheda lavora su un gruppo, il processore fa uno dei suoi.

Cosa è stato misurato (risultati.md, esperimenti 1–4): le decisioni sono
identiche a quelle del solo processore; una condizione alla volta sulla scheda non
conviene, a gruppi sì; il vantaggio regge con alberi più larghi, più profondi e con
più alternative (esperimento 5).
"""

import numpy as np

WIDTH = 16  # numeri di un'alternativa e dello stato
ENOUGH = 64  # «soglia»: quante alternative sopra la soglia servono
GROUP = 32  # condizioni al massimo in un invio alla scheda
ROOM = 1 << 24  # risultati al massimo tenuti sulla scheda in una volta
PIECE = 1 << 16  # numeri lavorati insieme da un filo del processore
ON_PROCESSOR = ("Softmax", "SCORE")  # i tipi che restano al processore
PROGRAMS = {}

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

POPULATIONS = 4  # popolazioni di alternative: il tipo di condizione dice quale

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

def condition(node, attempt):
    """La condizione più semplice di un nodo: (tipo, popolazione). `attempt` 0 è l'IF, 1 l'ELIF.
    Il tipo si ricava dal nodo, e ogni tipo guarda sempre la stessa popolazione.
    """
    kind = (node * 3 + attempt * 5) % len(KINDS)
    return kind, kind % POPULATIONS


class OnProcessor:
    def __init__(self, populations, pool):
        self.populations, self.pool = populations, pool

    def results(self, kind, which, states):
        """Il vettore dei risultati di ogni condizione: tutte divise insieme fra i fili."""
        a, job, rows = self.populations[which], KINDS[kind][4], PIECE // WIDTH
        found = [np.empty(len(a), np.float32) for _ in states]
        pushes = [np.roll(s, -1) for s in states]

        def piece(task):
            place, first = task
            found[place][first:first + rows] = job(a[first:first + rows], states[place], pushes[place])

        list(self.pool.map(piece, [(place, first) for place in range(len(states)) for first in range(0, len(a), rows)]))
        return found

    def decide(self, kind, which, states, high, low):
        """Per ogni condizione: (esiste, quanti sopra la soglia)."""
        found = []
        for r in self.results(kind, which, states):
            whole = float(r.sum(dtype=np.float64)) if kind == WHOLE else 1.0
            found.append((bool(r.max() > high * whole), int(np.count_nonzero(r > low * whole))))
        return found


class OnCard:
    """Le popolazioni sulla scheda. Possono avere grandezze diverse (multipli di 256)."""

    def __init__(self, card, populations):
        if card not in PROGRAMS:  # i programmi si preparano una volta sola per scheda
            PROGRAMS[card] = ([card.program(EVALUATE.replace("START", start).replace("STEP", step).replace("END", end))
                               for _, start, step, end, _ in KINDS], card.program(SUMMARY))
        self.card, (self.evaluate, self.summary) = card, PROGRAMS[card]
        self.sizes = [len(a) for a in populations]
        self.most = [max(1, min(GROUP, ROOM // n)) for n in self.sizes]  # condizioni che stanno in un invio
        self.populations = [card.block(a.size, a) for a in populations]
        room = max(many * n for many, n in zip(self.most, self.sizes))
        self.p, self.r, self.m = card.block(GROUP * (WIDTH + 1)), card.block(room), card.block(3 * room // 256)
        card.finish()

    def rules(self, states, thetas):
        self.card.give(self.p, np.concatenate([np.append(s, theta) for s, theta in zip(states, thetas)]))

    def summarise(self, which, many):
        groups = self.sizes[which] // 256
        self.card.run(self.summary, {1: self.p, 2: self.r, 3: self.m}, -(-groups // 64),
                      {"width": WIDTH, "groups": groups, "conditions": many}, layers=many)

    def send(self, kind, which, states, low):
        """Dà alla scheda un gruppo di condizioni (al più `most[which]`) e la fa partire, senza aspettarla."""
        n = self.sizes[which]
        self.rules(states, [low] * len(states))
        self.card.run(self.evaluate[kind], {0: self.populations[which], 1: self.p, 2: self.r},
                      -(-n // 64), {"n": n, "width": WIDTH, "conditions": len(states)}, layers=len(states))
        if kind != WHOLE:
            self.summarise(which, len(states))
        self.card.flush()

    def receive(self, kind, which, states, high, low):
        """Riprende i riassunti del gruppo mandato: per ogni condizione (esiste, quanti sopra la soglia)."""
        many, groups = len(states), self.sizes[which] // 256
        take = lambda: self.card.take(self.m, 3 * many * groups).reshape(many, groups, 3).transpose(2, 0, 1)
        whole = np.ones(many)
        if kind == WHOLE:  # prima la somma di tutti, poi le soglie riportate a quella somma
            self.summarise(which, many)
            whole = take()[2].sum(axis=1, dtype=np.float64)
            self.rules(states, low * whole)
            self.summarise(which, many)
        tops, counts, _ = take()
        return [(bool(top > high * size), int(count)) for top, count, size in zip(tops.max(axis=1), counts.sum(axis=1), whole)]

    def close(self):
        self.card.drop(self.populations + [self.p, self.r, self.m])


def levels(processor, kind, which, states):
    """Le due soglie di una condizione, prese dove è vera circa una volta su due sugli stati dati."""
    found = []
    for r in processor.results(kind, which, states):
        r = r.astype(np.float64)
        found.append(np.sort(r / r.sum() if kind == WHOLE else r))
    return float(np.median([r[-1] for r in found])), float(np.median([r[-ENOUGH] for r in found]))


class Engine:
    """Chi calcola cosa. `tasks` è una lista di ((tipo, popolazione), stati): restituisce i risultati
    nello stesso ordine. `thresholds[(tipo, popolazione)]` sono le due soglie; `on_processor` i tipi
    che restano al processore; con `together` il processore lavora mentre la scheda calcola.
    """

    def __init__(self, processor, on_card, thresholds, on_processor, together):
        self.processor, self.on_card, self.thresholds = processor, on_card, thresholds
        self.on_processor, self.together = on_processor, together
        self.shares = [0, 0]  # condizioni fatte dal processore, dalla scheda

    def __call__(self, tasks):
        found = [None] * len(tasks)
        mine = [place for place, ((kind, _), _) in enumerate(tasks) if kind in self.on_processor]
        parts = [(place, first) for place, ((kind, which), states) in enumerate(tasks) if kind not in self.on_processor
                 for first in range(0, len(states), self.on_card.most[which])]

        def here(place):
            (kind, which), states = tasks[place]
            found[place] = self.processor.decide(kind, which, states, *self.thresholds[kind, which])
            self.shares[0] += len(states)

        for place, first in parts:
            (kind, which), states = tasks[place]
            part = states[first:first + self.on_card.most[which]]
            self.on_card.send(kind, which, part, self.thresholds[kind, which][1])
            if self.together and mine:  # mentre la scheda lavora
                here(mine.pop(0))
            found[place] = (found[place] or []) + self.on_card.receive(kind, which, part, *self.thresholds[kind, which])
            self.shares[1] += len(part)
        for place in mine:
            here(place)
        return found


def forest(engine, starts, depth, state, rule=condition, ends=None):
    """Tanti cammini affiancati, uno per ogni nodo di partenza in `starts`, lunghi al più `depth` nodi.

    - `state(nodo, profondità)`  lo stato dopo un nodo: dipende solo dal ramo preso;
    - `rule(nodo, tentativo)`    la condizione del nodo: (tipo, popolazione);
    - `ends(nodo, profondità)`   se c'è, dice quando un cammino è arrivato a una foglia e si ferma.

    A ogni passo le condizioni si raccolgono per (tipo, popolazione) e vanno insieme al motore.
    Restituisce (cammini, condizioni calcolate).
    """
    nodes, states = list(starts), [state(start, 0) for start in starts]
    paths, computed, alive = [[] for _ in starts], 0, list(range(len(nodes)))
    for level in range(depth):
        if ends:
            alive = [walk for walk in alive if not ends(nodes[walk], level)]
        branch, waiting = {walk: 2 for walk in alive}, alive  # 2 = ELSE
        for attempt in (0, 1):  # l'IF di tutti, poi l'ELIF solo di chi ha l'IF falso
            groups = {}
            for walk in waiting:
                groups.setdefault(rule(nodes[walk], attempt), []).append(walk)
            order = sorted(groups)
            found = engine([(key, [states[walk] for walk in groups[key]]) for key in order])
            for key, results in zip(order, found):
                computed += len(results)
                for walk, (exists, count) in zip(groups[key], results):
                    if (exists, count >= ENOUGH)[(nodes[walk] + attempt) % 2]:
                        branch[walk] = attempt
            waiting = [walk for walk in waiting if branch[walk] == 2]
        for walk in alive:
            paths[walk].append(branch[walk])
            nodes[walk] = nodes[walk] * 3 + branch[walk] + 1
            states[walk] = state(nodes[walk], level + 1)
    return paths, computed
