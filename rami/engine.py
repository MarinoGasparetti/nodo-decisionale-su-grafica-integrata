"""Il motore di scrittura del modello su processore e scheda insieme: esplorazione combinatoria della frase.

Il modello non sceglie più un token alla volta e basta: tiene aperti `WIDTH` rami (frasi possibili) e a ogni passo
valuta tutte le combinazioni ramo × token (fino a 8 × 4.096 = 32.768) per tenere le migliori.

- Processore: ogni filo porta avanti i suoi rami nei blocchi del Transformer, per conto suo
  (nessun filo aspetta un altro); dà alla scheda solo lo stato finale di ogni ramo (256 numeri).
- Scheda: tiene la tabella dei token (4.096 × 256) sempre con sé. Riceve gli stati, fa i punteggi di tutti i
  token per tutti i rami, li porta a probabilità e li somma alla storia di ogni ramo: tutte le combinazioni.
- Evidenza: quando un ramo prende da solo almeno `EVIDENCE` della probabilità dei rami aperti, gli altri si
  chiudono e il processore lavora solo su quello finché non si riapre la scelta.
- Ripetizioni: un ramo che ridice `REPEAT` token di fila già detti si scarta (decisione del processore).

Controlli: con un ramo solo il motore deve scrivere come generate.py (solo processore); i punteggi della scheda
devono essere quelli di numpy.

    python3 -B engine.py ["inizio" ...]       (nella cartella con output/model.npz e output/tokenizer.json)
"""

import os

import config

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # prima di numpy: i fili li occupano i rami

import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from card import Card
from generate import LONGEST, STARTS, follow
from model import Transformer
from tokenizer import END, Tokenizer

WIDTHS = (4, 8)  # rami aperti insieme
EVIDENCE = 0.70  # parte di probabilità oltre la quale un ramo chiude gli altri
REPEAT = 4  # token di fila che un ramo non può ripetere
TRIALS = (  # (tipo, inizio): più casi di quelli di generate.py, che restano per il controllo
    ("fiaba", "C'era una volta"), ("fiaba", "Il re disse"), ("fiaba", "La principessa"), ("fiaba", "Nel bosco c'era"),
    ("fiaba", "La donna aprì la porta e"),
    ("frase breve", "Il gatto"), ("frase breve", "Domani vado"), ("frase breve", "Mi chiamo"), ("frase breve", "Ho fame"),
    ("frase breve", "Il cane abbaia"), ("frase breve", "Mia madre"),
    ("domanda", "Dove sei"), ("domanda", "Perché non"), ("domanda", "Che cosa"),
    ("negazione", "Non so se"), ("negazione", "Non ho mai"),
    ("racconto", "Ieri sera"), ("racconto", "Quando ero piccolo"), ("racconto", "Tom ha detto che"),
    ("discorso", "Oggi parliamo di"), ("discorso", "Il problema è che"), ("discorso", "La scienza"),
    ("discorso", "Il mondo"), ("discorso", "C'è un uomo che"), ("discorso", "Grazie per"),
)

SCORES = """#version 310 es
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer X { vec4 x[]; };
layout(std430, binding = 1) readonly buffer T { vec4 t[]; };
layout(std430, binding = 2) writeonly buffer S { float s[]; };
uniform uint words;
void main() {
    uint v = gl_GlobalInvocationID.x, b = gl_GlobalInvocationID.y;
    vec4 sum = vec4(0.0);
    for (uint i = 0u; i < QUARTERu; i++) sum += x[b * QUARTERu + i] * t[v * QUARTERu + i];
    s[b * words + v] = sum.x + sum.y + sum.z + sum.w;
}
"""

COMBINE = """#version 310 es
layout(local_size_x = 256) in;
layout(std430, binding = 2) buffer S { float s[]; };
layout(std430, binding = 3) readonly buffer P { float prior[]; };
shared float part[256];
uniform uint words;
void main() {
    uint b = gl_WorkGroupID.x, me = gl_LocalInvocationID.x, base = b * words;
    float top = -3.0e38;
    for (uint v = me; v < words; v += 256u) top = max(top, s[base + v]);
    part[me] = top;
    memoryBarrierShared();
    barrier();
    for (uint step = 128u; step > 0u; step >>= 1) {
        if (me < step) part[me] = max(part[me], part[me + step]);
        memoryBarrierShared();
        barrier();
    }
    top = part[0];
    memoryBarrierShared();
    barrier();
    float total = 0.0;
    for (uint v = me; v < words; v += 256u) total += exp(s[base + v] - top);
    part[me] = total;
    memoryBarrierShared();
    barrier();
    for (uint step = 128u; step > 0u; step >>= 1) {
        if (me < step) part[me] += part[me + step];
        memoryBarrierShared();
        barrier();
    }
    float whole = top + log(part[0]);
    for (uint v = me; v < words; v += 256u) s[base + v] = prior[b] + s[base + v] - whole;
}
"""


def repeats(tokens):
    """Vero se gli ultimi REPEAT token sono già comparsi di fila prima."""
    tail = tokens[-REPEAT:]
    return len(tokens) > REPEAT and any(tokens[place:place + REPEAT] == tail for place in range(len(tokens) - REPEAT))


def hidden(model, read):
    """Lo stato finale dell'ultimo posto di ogni ramo: gruppo × larghezza. È model.forward senza i punteggi."""
    x = model.tokens.value[read] + model.places.value[:read.shape[1]]
    for block in model.blocks:
        x = block.forward(x)
    return model.last.forward(x)[:, -1]


class Engine:
    def __init__(self, model, width):
        self.models = [model] + [model.twin() for _ in range(config.THREADS - 1)]
        self.pool = ThreadPoolExecutor(config.THREADS)
        self.words, self.size = model.tokens.value.shape
        self.card = Card()
        quarter = str(self.size // 4)
        self.scores = self.card.program(SCORES.replace("QUARTER", quarter))
        self.combine = self.card.program(COMBINE)
        self.blocks = {0: self.card.block(width * self.size), 1: self.card.block(self.words * self.size, model.tokens.value),
                       2: self.card.block(width * self.words), 3: self.card.block(width)}
        self.cpu = self.gpu = 0.0

    def states(self, branches):
        """I rami divisi fra i fili; ogni filo li porta avanti con il suo modello, senza aspettare gli altri."""
        read = np.array([tokens[-config.CONTEXT:] for tokens, _ in branches])
        parts = [part for part in np.array_split(np.arange(len(read)), len(self.models)) if len(part)]
        found = self.pool.map(lambda job: hidden(self.models[job[0]], read[job[1]]), enumerate(parts))
        return np.concatenate(list(found)).astype(np.float32)

    def chances(self, states, prior):
        """Sulla scheda: storia del ramo + log-probabilità di ogni token, per ogni ramo. rami × parole."""
        many = len(states)
        self.card.give(self.blocks[0], states)
        self.card.give(self.blocks[3], np.asarray(prior, np.float32))
        self.card.run(self.scores, self.blocks, self.words // 64, {"words": self.words}, layers=many)
        self.card.run(self.combine, self.blocks, many, {"words": self.words})
        return self.card.take(self.blocks[2], many * self.words).reshape(many, self.words)

    def write(self, tokenizer, text, width, careful=True):
        """(testo, log-probabilità media a token, passi, evidenze, rami scartati per ripetizione).
        careful=False: niente regola delle ripetizioni (per il controllo contro generate.py)."""
        alive, done, events, dropped = [([END] + tokenizer.encode(text), 0.0)], [], 0, 0
        steps = 0
        for steps in range(1, LONGEST + 1):
            started = time.perf_counter()
            states = self.states(alive)
            middle = time.perf_counter()
            table = self.chances(states, [chance for _, chance in alive])
            self.cpu, self.gpu = self.cpu + middle - started, self.gpu + time.perf_counter() - middle
            flat = table.ravel()
            keep = min(4 * width if careful else width, flat.size)  # di più, per rimpiazzare gli scartati
            best = np.argpartition(-flat, keep - 1)[:keep]
            best = best[np.lexsort((best, -flat[best]))]  # dal più probabile; a parità, il primo
            grown, taken = [], 0
            for place in best:
                if taken == width:
                    break
                branch, word = divmod(int(place), self.words)
                if word == END:  # ramo finito: la frase resta com'era, la fine conta nella probabilità
                    done.append((alive[branch][0], float(flat[place])))
                elif careful and repeats(alive[branch][0] + [word]):
                    dropped += 1
                    continue
                else:
                    grown.append((alive[branch][0] + [word], float(flat[place])))
                taken += 1
            if not grown and not done:  # tutti scartati: resta la frase di prima
                break
            alive = grown
            if not alive or len(done) >= width:
                break
            weights = np.exp(np.array([chance for _, chance in alive]) - max(chance for _, chance in alive))
            if len(alive) > 1 and weights[0] / weights.sum() >= EVIDENCE:
                alive, events = alive[:1], events + 1
        start = len(tokenizer.encode(text)) + 1
        self.branches, self.begin = done + alive, start  # tutti i rami rimasti: per chi vuole più di una frase
        tokens, chance = max(done + alive, key=lambda branch: branch[1] / (len(branch[0]) - start + 1))
        return tokenizer.decode(tokens[1:]), chance / (len(tokens) - start + 1), steps, events, dropped


def checks(model, engine, tokenizer):
    """La scheda dà i punteggi di numpy? Con un ramo solo, il motore scrive come generate.py?"""
    read = np.array([[END] + tokenizer.encode(STARTS[0])])
    state = hidden(model, read)
    table = engine.chances(state, [0.0])[0]
    plain = state[0] @ model.tokens.value.T
    plain = plain - plain.max() - np.log(np.exp(plain - plain.max()).sum())
    gap = float(np.abs(table - plain).max())
    same = all(engine.write(tokenizer, start, 1, careful=False)[0] == follow(model, tokenizer, start) for start in STARTS)
    return gap, same


def main():
    model, tokenizer = Transformer.load(config.MODEL), Tokenizer.load(config.TOKENIZER)
    engine = Engine(model, max(WIDTHS))
    bits, radius = model.sign
    print(f"modello: firma {bits} bit raggio {radius}; scheda: {engine.card.name}; processore: {config.THREADS} fili")
    gap, same = checks(model, engine, tokenizer)
    print(f"controllo: scheda contro numpy, scarto massimo {gap:.1e}; un ramo = generate.py: {'sì' if same else 'NO'}\n")
    for kind, start in [("scelta", text) for text in sys.argv[1:]] or TRIALS:
        print(f"[{kind}] «{start}»")
        started = time.perf_counter()
        print(f"  {'1 ramo, solo processore':<28}{follow(model, tokenizer, start)}   ({time.perf_counter() - started:.1f} s)")
        for width in WIDTHS:
            engine.cpu = engine.gpu = 0.0
            started = time.perf_counter()
            text, chance, steps, events, dropped = engine.write(tokenizer, start, width)
            spent = time.perf_counter() - started
            print(f"  {f'{width} rami, processore + scheda':<28}{text}   ({spent:.1f} s: processore {engine.cpu:.1f}, "
                  f"scheda {engine.gpu:.1f}; {steps} passi, {events} evidenze, {dropped} scartati per ripetizione, "
                  f"{-chance / np.log(2):.2f} bit a token)")


if __name__ == "__main__":
    main()
