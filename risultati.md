# Risultati completi

Tutte le tabelle, esperimento per esperimento. Il riassunto e le figure stanno nel [README](README.md).

Gli esperimenti da 1 a 6 sono del 14 dicembre 2026, su un corpo solo: lo stesso delle misure di base, che stanno nel repository `mini-pc-misure-cpu-igpu`. Il punto 7 raccoglie gli usi della scheda in altre parti del progetto, fino al 16 dicembre.

## Il corpo

| Cosa | Valore |
|---|---|
| Processore | Intel Core i7-4785T, 2,2 GHz, 4 nuclei, 8 fili |
| Scheda grafica | Intel HD Graphics 4600 (dentro il processore), blocchi di memoria da 128 MB al massimo |
| Sistema | Linux 6.1.24 (Buildroot 2025.02), Python 3.14 senza blocco globale, numpy 2.5.4 con OpenBLAS |
| Programmi della scheda | programmi di calcolo OpenGL ES 3.1, scheda aperta senza schermo (`card.py`) |

In tutti gli esperimenti:

- un'alternativa è una riga di 16 numeri a 32 bit, e lo stato pure;
- le alternative restano sulla scheda, a ogni condizione va solo lo stato;
- il processore lavora con numpy, su tutti gli 8 fili del corpo;
- niente sorteggi: alternative e stati si ricavano dal posto di ogni numero, quindi ogni corsa rifà gli stessi conti;
- «×2» vuol dire due volte più veloce del processore, «×0,5» due volte più lenta;
- «organo» è il processore oppure la scheda;
- «gradi» è la temperatura più alta fra i sensori del corpo, letta a fine prova.

## 1. Albero di condizioni con la scheda dentro il nodo — `condition_tree.py`

Un nodo non confronta due numeri: calcola r_i = f(s, a_i) su N alternative insieme, poi dal vettore ricava una decisione e il processore sceglie il ramo. Le alternative (16 numeri l'una) restano sulla scheda; a ogni condizione va solo lo stato (16 numeri).
f: per ogni numero a dell'alternativa, `giri` volte v = tanh(a·s_k + v·(s_k+1 + spinta)); r_i è la somma. I giri dicono quanto pesa il calcolo.

Modi di decidere: **esiste** (almeno un r_i sopra la soglia alta), **soglia** (quanti sopra la soglia), **massimo** (quale alternativa vince), **migliori K** (le 16 migliori).
Modi di lavorare: **processore** (numpy, tutti gli 8 fili); **scheda, vettore** (tutto il vettore torna, decide il processore); **scheda, riassunto** (la scheda riassume a blocchi di 256, tornano i riassunti e i soli blocchi che servono; risultato esatto).

### Una condizione

Tempi col modo «massimo». Decisioni uguali al processore su 20 stati, scritte «col vettore + col riassunto». Perdita = di quanto la scelta della scheda vale meno della migliore, contata sul processore.

| Alternative | Giri | Processore | Scheda, vettore | Scheda, riassunto | Vettore / proc. | Riassunto / proc. | Mln alternative/s | Esiste | Soglia | Massimo | Perdita | Migliori K | In comune | Gradi |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.024 | 1 | 0,70 ms | 0,20 ms | 0,59 ms | ×3,55 | ×1,18 | 5,2 | 20+20 | 20+20 | 20+20 | 0 | 20+20 | 100% | 54 |
| 1.024 | 4 | 0,69 ms | 0,22 ms | 0,56 ms | ×3,09 | ×1,23 | 4,6 | 20+20 | 20+20 | 20+20 | 0 | 20+20 | 100% | 54 |
| 1.024 | 16 | 1,85 ms | 0,47 ms | 0,83 ms | ×3,91 | ×2,24 | 2,2 | 20+20 | 20+20 | 20+20 | 0 | 20+20 | 100% | 55 |
| 4.096 | 1 | 0,86 ms | 0,51 ms | 0,75 ms | ×1,69 | ×1,15 | 8,1 | 20+20 | 20+20 | 20+20 | 0 | 20+20 | 100% | 56 |
| 4.096 | 4 | 1,99 ms | 0,45 ms | 0,63 ms | ×4,46 | ×3,14 | 9,2 | 20+20 | 20+20 | 20+20 | 0 | 20+20 | 100% | 55 |
| 4.096 | 16 | 6,55 ms | 0,91 ms | 1,05 ms | ×7,17 | ×6,21 | 4,5 | 20+20 | 20+20 | 20+20 | 0 | 20+20 | 100% | 56 |
| 16.384 | 1 | 0,90 ms | 1,16 ms | 1,45 ms | ×0,77 | ×0,62 | 18,3 | 20+20 | 20+20 | 10+10 | 4,8e-07 | 19+19 | 100% | 57 |
| 16.384 | 4 | 2,09 ms | 1,24 ms | 1,52 ms | ×1,68 | ×1,38 | 13,2 | 20+20 | 20+20 | 18+18 | 2,4e-07 | 20+19 | 100% | 56 |
| 16.384 | 16 | 7,07 ms | 2,67 ms | 2,97 ms | ×2,65 | ×2,38 | 6,1 | 20+20 | 20+20 | 14+14 | 7,2e-07 | 20+20 | 100% | 57 |
| 65.536 | 1 | 2,49 ms | 3,18 ms | 3,96 ms | ×0,78 | ×0,63 | 26,3 | 20+20 | 20+20 | 4+4 | 4,8e-07 | 7+4 | 95% | 57 |
| 65.536 | 4 | 6,76 ms | 4,00 ms | 4,30 ms | ×1,69 | ×1,57 | 16,4 | 20+20 | 20+20 | 7+7 | 4,8e-07 | 10+10 | 96% | 57 |
| 65.536 | 16 | 22,15 ms | 5,57 ms | 5,84 ms | ×3,98 | ×3,79 | 11,8 | 20+20 | 20+20 | 8+8 | 4,8e-07 | 10+11 | 96% | 59 |
| 262.144 | 1 | 9,05 ms | 8,34 ms | 7,49 ms | ×1,09 | ×1,21 | 35,0 | 20+20 | 17+17 | 2+2 | 4,8e-07 | 0+0 | 54% | 58 |
| 262.144 | 4 | 24,66 ms | 8,53 ms | 6,69 ms | ×2,89 | ×3,69 | 39,2 | 20+20 | 20+20 | 2+2 | 4,8e-07 | 5+4 | 70% | 60 |
| 262.144 | 16 | 83,34 ms | 12,71 ms | 7,23 ms | ×6,56 | ×11,53 | 36,3 | 20+20 | 20+20 | 1+1 | 4,8e-07 | 1+0 | 66% | 71 |
| 1.048.576 | 1 | 32,95 ms | 18,64 ms | 11,76 ms | ×1,77 | ×2,80 | 89,2 | 20+20 | 19+19 | 0+0 | 4,8e-07 | 0+0 | 19% | 70 |
| 1.048.576 | 4 | 90,14 ms | 18,84 ms | 12,09 ms | ×4,79 | ×7,46 | 86,8 | 20+20 | 20+20 | 1+1 | 4,8e-07 | 0+0 | 30% | 74 |
| 1.048.576 | 16 | 344,30 ms | 28,40 ms | 30,13 ms | ×12,12 | ×11,43 | 36,9 | 20+20 | 20+20 | 0+0 | 4,8e-07 | 0+0 | 29% | 74 |

Scarto massimo fra il vettore della scheda e quello del processore: da 1,3 a 2,6 su un milione.

### L'albero

100 cammini di 8 nodi, IF … ELIF … ELSE a ogni nodo, 65.536 alternative per condizione, 4 giri. Lo stato dopo un nodo dipende solo dal ramo preso: se le decisioni sono uguali, i cammini sono identici.

Con tutti e quattro i modi di decidere:

| Modo | Tempo | Condizioni | ms a condizione | Rispetto al processore | Cammini identici | Nodi decisi uguale | Rami IF / ELIF / ELSE |
|---|---:|---:|---:|---:|---:|---:|---|
| Processore | 9,11 s | 1.371 | 6,65 | ×1,00 | 100 su 100 | 800 su 800 | 229 / 213 / 358 |
| Scheda, vettore | 5,23 s | 1.341 | 3,90 | ×1,74 | 18 su 100 | 325 su 800 | 259 / 189 / 352 |
| Scheda, riassunto | 5,85 s | 1.342 | 4,36 | ×1,56 | 18 su 100 | 324 su 800 | 258 / 191 / 351 |

Con i soli «esiste» e «soglia»:

| Modo | Tempo | Condizioni | ms a condizione | Rispetto al processore | Cammini identici | Nodi decisi uguale | Rami IF / ELIF / ELSE |
|---|---:|---:|---:|---:|---:|---:|---|
| Processore | 8,33 s | 1.296 | 6,43 | ×1,00 | 100 su 100 | 800 su 800 | 304 / 48 / 448 |
| Scheda, vettore | 3,04 s | 1.296 | 2,34 | ×2,75 | 100 su 100 | 800 su 800 | 304 / 48 / 448 |
| Scheda, riassunto | 3,15 s | 1.296 | 2,43 | ×2,64 | 100 su 100 | 800 su 800 | 304 / 48 / 448 |

Cosa dice:
- **Qui la scheda è nel suo terreno.** Più veloce del processore in 16 casi su 18, fino a ×12 (un milione di alternative, calcolo pesante). Perde solo col calcolo leggero a 16.384 e 65.536 alternative (×0,62–0,78).
- **Più pesa il calcolo dentro la condizione, più rende:** a ogni grandezza il guadagno cresce coi giri.
- **Il riassunto conviene da 262.144 alternative in su** (×11,5 contro ×6,6). Sotto, far tornare tutto il vettore costa meno.
- **«Esiste» è sempre uguale al processore:** 720 decisioni su 720.
- **«Soglia» quasi sempre:** il conteggio esatto è diverso in 8 casi su 720, tutti col calcolo leggero a 262.144 e a un milione di alternative. Se in quei casi cambi anche il vero/falso della condizione non è stato misurato.
- **«Massimo» e «migliori K» sono uguali solo fino a 4.096 alternative.** Oltre, fra tante alternative molte valgono quasi uguale e i due arrotondamenti scelgono vincitori diversi. A un milione coincide il 19–30% delle migliori 16.
- **Ma la scelta della scheda vale quanto la migliore:** perdita al massimo 7 su dieci milioni. Cambia il nome del vincitore, non il valore.
- **Nell'albero è questo che decide.** Con i quattro modi: 18 cammini identici su 100. Con «esiste» e «soglia»: 100 su 100, 800 nodi su 800, a ×2,64–2,75.
- **Regola che ne esce:** un ramo deve dipendere dai valori, non dall'identità del vincitore.

Limiti:
- In questo test «massimo» e «migliori K» scelgono il ramo dal posto pari o dispari dei vincitori: fragile per costruzione: è una scelta di questo test. Un «massimo» che dirama sul valore del vincitore non è stato provato.
- f è una sola, fatta di tanh: è il tipo di conto dove numpy è lento. Con un'altra f i rapporti cambiano.
- Nell'albero una condizione costa 2,3–3,9 ms sulla scheda, nella prova a condizione singola 4,0 ms con gli stessi numeri: differenza non spiegata.
- Una corsa sola; calore fino a 74 gradi.

## 2. Otto tipi di condizione dentro il nodo — `condition_kinds.py`

Come l'esperimento 1, ma con otto calcoli diversi al posto di uno, su alternative e stato di 16 numeri (a = numero dell'alternativa, s = dello stato allo stesso posto, s' = dello stato al posto dopo):

| Tipo | Calcolo |
|---|---|
| ReLU | r = Σ max(0, a·s + s') |
| Sigmoid | r = Σ 1 / (1 + exp(−(a·s + s'))) |
| Softmax | punteggio Σ a·s, poi softmax su tutta la popolazione: r_i è la parte di probabilità dell'alternativa i |
| AND | r = min (a − s): sopra zero solo se tutti i requisiti sono soddisfatti |
| OR | r = max (a − s): sopra zero se almeno uno lo è |
| DISTANCE | r = −Σ (a − s)² |
| SCORE | r = Σ a·s |
| COUNT | r = quante caratteristiche hanno a > s |

Decisioni: solo «esiste» e «soglia». Uguali al processore su 20 stati, scritte «col vettore + col riassunto»: esiste, conteggio esatto, vero/falso della condizione «almeno 64 sopra la soglia».

### Una condizione per tipo

| Condizione | Alternative | Processore | Scheda, vettore | Scheda, riassunto | Vettore / proc. | Riassunto / proc. | Mln alternative/s | Esiste | Conteggio | Vero/falso | Gradi |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ReLU | 4.096 | 1,41 ms | 0,40 ms | 0,75 ms | ×3,51 | ×1,89 | 10,2 | 20+20 | 20+20 | 20+20 | 52 |
| Sigmoid | 4.096 | 2,22 ms | 0,34 ms | 0,85 ms | ×6,47 | ×2,61 | 11,9 | 20+20 | 20+20 | 20+20 | 54 |
| Softmax | 4.096 | 0,21 ms | 0,52 ms | 1,08 ms | ×0,41 | ×0,20 | 19,2 | 20+20 | 20+20 | 20+20 | 54 |
| AND | 4.096 | 1,60 ms | 0,26 ms | 0,84 ms | ×6,23 | ×1,92 | 15,9 | 20+20 | 20+20 | 20+20 | 53 |
| OR | 4.096 | 1,59 ms | 0,26 ms | 0,82 ms | ×6,13 | ×1,94 | 15,8 | 20+20 | 20+20 | 20+20 | 55 |
| DISTANCE | 4.096 | 1,20 ms | 0,29 ms | 0,77 ms | ×4,15 | ×1,56 | 14,2 | 20+20 | 20+20 | 20+20 | 53 |
| SCORE | 4.096 | 0,11 ms | 0,31 ms | 0,66 ms | ×0,37 | ×0,17 | 36,1 | 20+20 | 20+20 | 20+20 | 54 |
| COUNT | 4.096 | 1,22 ms | 0,34 ms | 0,79 ms | ×3,62 | ×1,55 | 12,1 | 20+20 | 20+20 | 20+20 | 54 |
| ReLU | 65.536 | 1,42 ms | 3,55 ms | 3,80 ms | ×0,40 | ×0,37 | 46,1 | 20+20 | 20+20 | 20+20 | 54 |
| Sigmoid | 65.536 | 2,30 ms | 3,60 ms | 3,91 ms | ×0,64 | ×0,59 | 28,6 | 20+20 | 20+20 | 20+20 | 55 |
| Softmax | 65.536 | 0,52 ms | 3,43 ms | 4,04 ms | ×0,15 | ×0,13 | 125,4 | 20+20 | 20+20 | 20+20 | 56 |
| AND | 65.536 | 1,42 ms | 2,27 ms | 2,19 ms | ×0,63 | ×0,65 | 46,1 | 20+20 | 20+20 | 20+20 | 56 |
| OR | 65.536 | 1,42 ms | 2,12 ms | 2,18 ms | ×0,67 | ×0,65 | 46,1 | 20+20 | 20+20 | 20+20 | 56 |
| DISTANCE | 65.536 | 1,12 ms | 2,73 ms | 3,61 ms | ×0,41 | ×0,31 | 58,3 | 20+20 | 20+20 | 20+20 | 55 |
| SCORE | 65.536 | 0,38 ms | 3,37 ms | 3,61 ms | ×0,11 | ×0,10 | 173,8 | 20+20 | 20+20 | 20+20 | 56 |
| COUNT | 65.536 | 1,02 ms | 3,40 ms | 3,61 ms | ×0,30 | ×0,28 | 64,0 | 20+20 | 20+20 | 20+20 | 56 |
| ReLU | 1.048.576 | 18,24 ms | 19,07 ms | 11,40 ms | ×0,96 | ×1,60 | 92,0 | 20+20 | 19+19 | 20+20 | 64 |
| Sigmoid | 1.048.576 | 30,23 ms | 19,70 ms | 11,45 ms | ×1,54 | ×2,64 | 91,6 | 20+20 | 19+19 | 20+20 | 65 |
| Softmax | 1.048.576 | 6,29 ms | 31,50 ms | 12,94 ms | ×0,20 | ×0,49 | 166,6 | 20+20 | 20+20 | 20+20 | 66 |
| AND | 1.048.576 | 17,05 ms | 18,92 ms | 11,25 ms | ×0,90 | ×1,52 | 93,2 | 20+20 | 20+20 | 20+20 | 66 |
| OR | 1.048.576 | 16,86 ms | 19,27 ms | 11,33 ms | ×0,87 | ×1,49 | 92,5 | 20+20 | 20+20 | 20+20 | 65 |
| DISTANCE | 1.048.576 | 12,83 ms | 20,45 ms | 11,42 ms | ×0,63 | ×1,12 | 91,8 | 20+20 | 20+20 | 20+20 | 67 |
| SCORE | 1.048.576 | 5,52 ms | 20,30 ms | 11,33 ms | ×0,27 | ×0,49 | 189,9 | 20+20 | 19+19 | 20+20 | 68 |
| COUNT | 1.048.576 | 11,85 ms | 19,81 ms | 11,34 ms | ×0,60 | ×1,04 | 92,5 | 20+20 | 20+20 | 20+20 | 68 |

### L'albero con gli otto tipi

100 cammini di 8 nodi, 65.536 alternative per condizione.

| Modo | Tempo | Condizioni | ms a condizione | Rispetto al processore | Cammini identici | Nodi decisi uguale | Rami IF / ELIF / ELSE |
|---|---:|---:|---:|---:|---:|---:|---|
| Processore | 1,53 s | 1.252 | 1,22 | ×1,00 | 100 su 100 | 800 su 800 | 348 / 169 / 283 |
| Scheda, vettore | 3,35 s | 1.252 | 2,67 | ×0,46 | 100 su 100 | 800 su 800 | 348 / 169 / 283 |
| Scheda, riassunto | 4,28 s | 1.252 | 3,42 | ×0,36 | 100 su 100 | 800 su 800 | 348 / 169 / 283 |

Cosa dice:
- **Le decisioni sono uguali al processore con tutti gli otto tipi.** Esiste: 960 su 960. Vero/falso della soglia: 960 su 960. Il conteggio esatto è diverso in 6 casi su 960 (a un milione di alternative), ma la condizione non cambia mai. Nell'albero 100 cammini identici su 100.
- **In velocità dipende dalla grandezza, non dal tipo:**
  - a 4.096 alternative la scheda vince in 6 tipi su 8, da ×3,5 a ×6,5 (col vettore intero);
  - a 65.536 perde in tutti e otto, da ×0,10 a ×0,67;
  - a 1.048.576 vince in 6 su 8 col riassunto, da ×1,04 a ×2,64.
- **SCORE e Softmax perdono sempre** (×0,10–0,49): sono somme pesate, cioè prodotti di matrice per vettore, il lavoro in cui il processore è forte.
- **Sulla scheda il tipo di calcolo quasi non conta.** A un milione di alternative il riassunto costa 11,3–12,9 ms per tutti e otto i tipi; nell'esperimento 1, con tanh, 11,8 ms con 1 giro e 12,1 con 4. Il tempo della scheda è quello di leggere le alternative (circa 92 milioni al secondo), non di fare i conti. Sul processore invece il tempo cresce col peso del calcolo: da 5,5 ms (SCORE) a 30 ms (Sigmoid), fino a 344 ms con tanh a 16 giri.
- **Quindi la scheda rende in proporzione a quanto pesa il calcolo dentro la condizione.** Un confronto o una somma: pari o peggio. Una funzione costosa o una catena: da 2,6 a 12 volte.
- **L'albero qui va peggio sulla scheda** (×0,36–0,46): calcoli leggeri, alla grandezza peggiore.

Da chiarire:
- **65.536 alternative è la grandezza peggiore della scheda:** 33–55 ns ad alternativa, contro 11–18 ns a un milione e 63–127 ns a 4.096 (dove però il processore è ancora più lento). Non spiegato; ipotesi non verificata: la scheda sale di frequenza solo sotto carico lungo. È lo stesso tipo di irregolarità notato nel lavoro misto delle misure di base (`mini-pc-misure-cpu-igpu`, test 4).
- A 4.096 alternative il processore è lento (1,2–2,2 ms per 65.000 numeri): è il costo fisso di numpy e dei fili su lavori piccoli, non un merito della scheda. Con un processore scritto meglio per i lavori piccoli il vantaggio potrebbe ridursi. Non misurato.

## 3. Le condizioni alla scheda a gruppi dello stesso tipo — `condition_batch.py`

L'albero degli otto tipi (esperimento 2), 100 cammini di 8 nodi, da 65.536 a 1.048.576 alternative per condizione. I cammini avanzano affiancati: a ogni passo le condizioni da calcolare si raccolgono per tipo. Ogni tipo guarda sempre la stessa popolazione.
Modi: processore una alla volta; processore a gruppi; scheda una alla volta; scheda a gruppi (un invio solo per tutte le condizioni di un tipo, fino a 32).

### L'albero intero, millisecondi a condizione

| Alternative | Condizioni | Proc., una | Proc., gruppi | Scheda, una | Scheda, gruppi | Scheda una / proc. | Scheda gruppi / proc. | Cammini identici | Gradi |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 65.536 | 1.168 | 1,18 | 0,96 | 3,11 | 0,77 | ×0,31 | ×1,25 | 100+100+100 | 67 |
| 98.304 | 1.246 | 1,58 | 1,38 | 5,37 | 1,08 | ×0,26 | ×1,28 | 100+100+100 | 69 |
| 131.072 | 1.254 | 2,04 | 1,83 | 5,81 | 1,39 | ×0,32 | ×1,32 | 100+100+100 | 70 |
| 196.608 | 1.252 | 2,96 | 2,71 | 6,80 | 2,01 | ×0,40 | ×1,35 | 100+100+100 | 72 |
| 262.144 | 1.251 | 3,86 | 3,59 | 6,37 | 2,84 | ×0,56 | ×1,26 | 100+100+100 | 72 |
| 393.216 | 1.252 | 5,64 | 5,73 | 6,76 | 4,26 | ×0,83 | ×1,32 | 100+100+100 | 72 |
| 524.288 | 1.251 | 7,50 | 7,81 | 9,88 | 5,12 | ×0,76 | ×1,47 | 100+100+100 | 71 |
| 786.432 | 1.251 | 11,37 | 11,74 | 10,10 | 7,72 | ×1,13 | ×1,47 | 100+100+100 | 70 |
| 1.048.576 | 1.251 | 15,35 | 15,80 | 11,83 | 10,27 | ×1,30 | ×1,49 | 100+100+100 | 69 |

I rapporti sono col miglior modo del processore. Cammini identici al processore una alla volta, su 100: processore a gruppi + scheda una alla volta + scheda a gruppi.

### Tipo per tipo: scheda a gruppi rispetto al miglior modo del processore

| Condizione | 65.536 | 98.304 | 131.072 | 196.608 | 262.144 | 393.216 | 524.288 | 786.432 | 1.048.576 | Conviene |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ReLU | ×1,47 | ×1,51 | ×1,61 | ×1,59 | ×1,56 | ×1,60 | ×1,72 | ×1,75 | ×1,78 | sempre |
| Sigmoid | ×2,56 | ×2,61 | ×2,70 | ×2,78 | ×2,65 | ×2,69 | ×2,96 | ×3,02 | ×3,02 | sempre |
| Softmax | ×0,39 | ×0,42 | ×0,45 | ×0,46 | ×0,43 | ×0,47 | ×0,53 | ×0,53 | ×0,54 | mai |
| AND | ×1,48 | ×1,58 | ×1,59 | ×1,60 | ×1,47 | ×1,56 | ×1,73 | ×1,68 | ×1,74 | sempre |
| OR | ×1,49 | ×1,54 | ×1,58 | ×1,61 | ×1,46 | ×1,55 | ×1,73 | ×1,72 | ×1,77 | sempre |
| DISTANCE | ×1,12 | ×1,16 | ×1,19 | ×1,20 | ×1,13 | ×1,19 | ×1,34 | ×1,34 | ×1,35 | sempre |
| SCORE | ×0,47 | ×0,50 | ×0,50 | ×0,51 | ×0,49 | ×0,48 | ×0,54 | ×0,54 | ×0,54 | mai |
| COUNT | ×0,99 | ×1,05 | ×1,08 | ×1,10 | ×1,06 | ×1,09 | ×1,21 | ×1,23 | ×1,23 | da circa 70.000 |
| Albero | ×1,25 | ×1,28 | ×1,32 | ×1,35 | ×1,26 | ×1,32 | ×1,47 | ×1,47 | ×1,49 | sempre |

Il confine cercato non c'è in questo intervallo: sull'albero intero la scheda a gruppi conviene già a 65.536 alternative.

Cosa dice:
- **La scheda accelera l'albero, purché le condizioni le arrivino a gruppi:** da ×1,25 a ×1,49 a ogni grandezza provata.
- **Una condizione alla volta no:** ×0,26–0,83 fino a 524.288 alternative; conviene solo da 786.432 in su (×1,13–1,30).
- **Raggruppare vale da 4 volte (65.536: da 3,11 a 0,77 ms) a 1,15 volte (1.048.576).** Il guaio di 65.536 negli esperimenti 1 e 2 era il costo fisso di ogni invio alla scheda, non la grandezza.
- **Per tipo:** Sigmoid ×2,56–3,02; ReLU, AND, OR ×1,46–1,78; DISTANCE ×1,12–1,35; COUNT da circa 70.000 alternative (×0,99–1,23); Softmax e SCORE mai (×0,39–0,54).
- **Il guadagno cresce poco con la grandezza:** una volta tolto il costo fisso, scheda e processore salgono quasi in proporzione.
- **Raggruppare aiuta poco il processore:** fino a 262.144 circa il 10–20%, oltre niente.
- **Decisioni identiche:** 100 cammini su 100 in tutti i modi, a tutte le grandezze.

Limiti:
- Sotto 65.536 alternative non è stato provato con i gruppi: il confine, se c'è, sta più in basso.
- I gruppi qui sono di circa 10–12 condizioni per tipo a passo (100 cammini, otto tipi). Con gruppi più piccoli o più grandi il guadagno cambia: non misurato.
- Calcolo e riassunto fusi in un programma solo sulla scheda vanno cinque volte più piano (provato in piccolo): fatto misurato, non spiegato.
- La scheda rifiuta più di 65.535 gruppi di lavoro per verso: ogni condizione va su un suo strato.

## 4. Motore ibrido — `condition_hybrid.py`

Lo stesso albero dell'esperimento 3 (otto tipi, 100 cammini di 8 nodi). Softmax e SCORE restano al processore, gli altri sei tipi vanno alla scheda a gruppi.
Modi: tutto processore (a gruppi); tutto scheda (a gruppi); ibrido in fila (un organo dopo l'altro); ibrido insieme (la scheda riceve un gruppo e parte; mentre lavora il processore fa uno dei suoi).

Millisecondi a condizione sull'albero intero:

| Alternative | Condizioni | Processore | Scheda | Ibrido, in fila | Ibrido, insieme | Scheda / proc. | In fila / proc. | Insieme / proc. | Insieme / scheda | Cammini identici | Al processore | Gradi |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 65.536 | 1.168 | 0,95 | 0,79 | 0,82 | 0,65 | ×1,21 | ×1,16 | ×1,48 | ×1,22 | 100+100+100 | 24% | 61 |
| 131.072 | 1.254 | 1,81 | 1,39 | 1,52 | 1,22 | ×1,30 | ×1,19 | ×1,48 | ×1,14 | 100+100+100 | 24% | 65 |
| 262.144 | 1.251 | 3,57 | 2,63 | 2,80 | 2,24 | ×1,36 | ×1,28 | ×1,60 | ×1,18 | 100+100+100 | 24% | 69 |
| 524.288 | 1.251 | 7,42 | 5,01 | 5,05 | 4,10 | ×1,48 | ×1,47 | ×1,81 | ×1,22 | 100+100+100 | 24% | 74 |
| 1.048.576 | 1.251 | 15,41 | 10,28 | 9,07 | 7,85 | ×1,50 | ×1,70 | ×1,96 | ×1,31 | 100+100+100 | 24% | 72 |

Cammini identici al processore, su 100: scheda + ibrido in fila + ibrido insieme.

Cosa dice:
- **L'ibrido «insieme» è il più veloce a ogni grandezza:** da ×1,48 a ×1,96 sul solo processore, da ×1,14 a ×1,31 sulla sola scheda.
- **Il guadagno viene dal lavorare nello stesso momento, non dallo spostare i due tipi.** L'ibrido in fila è più lento della sola scheda fino a 524.288 alternative, e la supera solo a 1.048.576.
- **Processore e scheda insieme non si pestano i piedi qui,** a differenza dei prodotti di matrici delle misure di base (`mini-pc-misure-cpu-igpu`, test 3: somma −13%).
- **Nessuna decisione cambia:** 100 cammini su 100 in tutti i modi.
- **Il guadagno cresce con le alternative:** ×1,48 → ×1,96.
- Calore fino a 74 gradi.

Limiti: una corsa sola; i due tipi al processore sono fissati a mano, non scelti dal motore misurando; al processore va il 24% delle condizioni, quindi i due organi non sono carichi alla pari.

Dopo questo esperimento il motore è stato portato in `tree.py`.

## 5. Il motore ibrido su alberi più grandi — `tree_scale.py`

Il motore di `tree.py` (Softmax e SCORE al processore, gli altri tipi alla scheda a gruppi, i due insieme) contro il solo processore. Albero di base: 100 cammini affiancati, profondità 8, 262.144 alternative per condizione. Cresce una cosa alla volta. Tempi a condizione; «a gruppo» = condizioni dello stesso tipo calcolate insieme.

### Più cammini affiancati

| Cammini | Profondità | Alternative | Condizioni | A gruppo | Processore | Ibrido | Ibrido / proc. | In tutto: processore | Ibrido | Cammini identici | Nodi decisi uguale | Gradi |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 8 | 262.144 | 112 | 1,6 | 4,32 ms | 2,98 ms | ×1,45 | 0,5 s | 0,3 s | 10 su 10 | 80 su 80 | 58 |
| 30 | 8 | 262.144 | 364 | 3,2 | 3,71 ms | 2,65 ms | ×1,40 | 1,4 s | 1,0 s | 30 su 30 | 240 su 240 | 64 |
| 100 | 8 | 262.144 | 1.240 | 9,7 | 3,58 ms | 2,29 ms | ×1,56 | 4,4 s | 2,8 s | 100 su 100 | 800 su 800 | 68 |
| 300 | 8 | 262.144 | 3.789 | 29,6 | 3,82 ms | 2,04 ms | ×1,88 | 14,5 s | 7,7 s | 300 su 300 | 2.400 su 2.400 | 72 |
| 1.000 | 8 | 262.144 | 12.661 | 98,9 | 3,94 ms | 2,24 ms | ×1,76 | 49,9 s | 28,3 s | 1.000 su 1.000 | 8.000 su 8.000 | 69 |

### Più profondità

| Cammini | Profondità | Alternative | Condizioni | A gruppo | Processore | Ibrido | Ibrido / proc. | In tutto: processore | Ibrido | Cammini identici | Nodi decisi uguale | Gradi |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 4 | 262.144 | 622 | 9,7 | 3,53 ms | 2,23 ms | ×1,58 | 2,2 s | 1,4 s | 100 su 100 | 400 su 400 | 75 |
| 100 | 8 | 262.144 | 1.240 | 9,7 | 3,70 ms | 2,32 ms | ×1,60 | 4,6 s | 2,9 s | 100 su 100 | 800 su 800 | 73 |
| 100 | 16 | 262.144 | 2.480 | 9,7 | 3,79 ms | 2,30 ms | ×1,65 | 9,4 s | 5,7 s | 100 su 100 | 1.600 su 1.600 | 73 |
| 100 | 32 | 262.144 | 5.000 | 9,8 | 3,79 ms | 2,32 ms | ×1,63 | 19,0 s | 11,6 s | 100 su 100 | 3.200 su 3.200 | 74 |
| 100 | 64 | 262.144 | 10.080 | 9,9 | 3,79 ms | 2,39 ms | ×1,59 | 38,2 s | 24,0 s | 100 su 100 | 6.400 su 6.400 | 73 |

### Più alternative

| Cammini | Profondità | Alternative | Condizioni | A gruppo | Processore | Ibrido | Ibrido / proc. | In tutto: processore | Ibrido | Cammini identici | Nodi decisi uguale | Gradi |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 8 | 4.096 | 1.246 | 9,7 | 0,17 ms | 0,10 ms | ×1,70 | 0,2 s | 0,1 s | 100 su 100 | 800 su 800 | 70 |
| 100 | 8 | 16.384 | 1.226 | 9,6 | 0,27 ms | 0,20 ms | ×1,35 | 0,3 s | 0,2 s | 100 su 100 | 800 su 800 | 70 |
| 100 | 8 | 65.536 | 1.240 | 9,7 | 0,92 ms | 0,68 ms | ×1,36 | 1,1 s | 0,8 s | 100 su 100 | 800 su 800 | 72 |
| 100 | 8 | 262.144 | 1.240 | 9,7 | 3,54 ms | 2,29 ms | ×1,55 | 4,4 s | 2,8 s | 100 su 100 | 800 su 800 | 74 |
| 100 | 8 | 1.048.576 | 1.240 | 9,7 | 15,23 ms | 8,29 ms | ×1,84 | 18,9 s | 10,3 s | 100 su 100 | 800 su 800 | 72 |
| 100 | 8 | 2.097.152 | 1.240 | 9,7 | 31,08 ms | 17,01 ms | ×1,83 | 38,5 s | 21,1 s | 100 su 100 | 800 su 800 | 73 |

Cosa dice:
- **Il vantaggio non sparisce col carico.** In 16 alberi l'ibrido va da ×1,35 a ×1,88; mai sotto il processore.
- **Più cammini affiancati, cioè gruppi più grandi, rende di più:** ×1,40–1,45 con gruppi da 2–3 condizioni, ×1,76–1,88 con gruppi da 30–100. 1.000 cammini: da 49,9 a 28,3 secondi.
- **La profondità non cambia niente:** ×1,58–1,65 da 4 a 64 livelli. Il tempo a condizione resta fermo (3,5–3,8 e 2,2–2,4 ms).
- **Più alternative rende di più da 65.536 in su:** ×1,36 → ×1,84. A 2.097.152 (il massimo che sta in un blocco della scheda) ×1,83.
- **Conviene anche con poche alternative:** ×1,70 a 4.096 e ×1,35 a 16.384. Era la zona non provata nell'esperimento 3: il confine cercato non si trova nemmeno qui.
- **Decisioni identiche in tutti gli alberi:** fino a 8.000 nodi su 8.000, e 6.400 su 6.400 su cammini lunghi 64.
- **Rumore:** l'albero di base, misurato tre volte, dà ×1,56, ×1,60, ×1,55.
- Calore fino a 75 gradi.

Limiti: albero regolare (tutti i cammini lunghi uguale, tipi in parti uguali, una sola grandezza di popolazione per albero); una corsa per albero.

## 6. Il motore ibrido su un albero mescolato — `tree_mixed.py`

Tutto insieme e irregolare: popolazioni da 16.384, 65.536, 262.144 e 1.048.576 alternative nello stesso albero; ogni condizione prende dal nodo tipo e popolazione, e i gruppi si fanno per (tipo, popolazione); tipi in parti disuguali (su 16: 4 COUNT, 3 SCORE, 2 AND, 2 OR, 2 DISTANCE, 1 ReLU, 1 Sigmoid, 1 Softmax); dalla profondità 4 un nodo su 12 è una foglia e il cammino si ferma.
Solo processore contro motore ibrido (`tree.py`). Tempi a condizione.

| Cammini | Profondità | Nodi | Lunghezza media | Condizioni | Gruppi | A gruppo | Processore | Ibrido | Ibrido / proc. | In tutto: processore | Ibrido | Cammini identici | Nodi decisi uguale | Gradi |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | fino a 8 | 693 | 6,9 | 1.137 | 229 | 5,0 | 4,41 ms | 3,33 ms | ×1,32 | 5,0 s | 3,8 s | 100 su 100 | 693 su 693 | 65 |
| 300 | fino a 16 | 3.057 | 10,2 | 5.031 | 471 | 10,7 | 4,84 ms | 3,24 ms | ×1,49 | 24,4 s | 16,3 s | 300 su 300 | 3.057 su 3.057 | 72 |
| 1.000 | fino a 24 | 11.651 | 11,7 | 19.063 | 724 | 26,3 | 5,02 ms | 3,22 ms | ×1,56 | 95,6 s | 61,4 s | 1.000 su 1.000 | 11.651 su 11.651 | 71 |

Il carico dell'albero più grande: condizioni per tipo e per grandezza della popolazione.

| Tipo | 16.384 | 65.536 | 262.144 | 1.048.576 | In tutto | Gruppi | A gruppo | Organo |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| ReLU | 0 | 777 | 0 | 0 | 777 | 48 | 16,2 | scheda |
| Sigmoid | 0 | 0 | 1.381 | 0 | 1.381 | 48 | 28,8 | scheda |
| Softmax | 0 | 0 | 0 | 797 | 797 | 48 | 16,6 | processore |
| AND | 1.422 | 0 | 0 | 1.698 | 3.120 | 96 | 32,5 | scheda |
| OR | 0 | 1.561 | 715 | 0 | 2.276 | 96 | 23,7 | scheda |
| DISTANCE | 1.009 | 0 | 0 | 1.428 | 2.437 | 96 | 25,4 | scheda |
| SCORE | 915 | 489 | 2.532 | 0 | 3.936 | 124 | 31,7 | processore |
| COUNT | 550 | 1.765 | 1.059 | 965 | 4.339 | 168 | 25,8 | scheda |

Grandezza dei gruppi: 1 condizione in 23 gruppi su 724, mediana 17, massimo 143.

Cosa dice:
- **Il vantaggio sopravvive al carico mescolato:** ×1,32, ×1,49, ×1,56. Sull'albero più grande da 95,6 a 61,4 secondi.
- **Cresce con l'albero, per la stessa ragione di sempre:** gruppi da 5 condizioni → ×1,32; da 26 → ×1,56.
- **Il tempo dell'ibrido a condizione resta fermo** (3,2–3,3 ms); quello del processore sale un poco (4,41 → 5,02 ms). Non spiegato.
- **Nessuna decisione diversa:** 11.651 nodi su 11.651, 1.000 cammini su 1.000.
- **Regge anche con poche funzioni costose:** Sigmoid è il 7% delle condizioni; il 25% (Softmax e SCORE) resta al processore.

Limiti:
- La regola che assegna tipo e popolazione copre 16 combinazioni su 32 (ReLU solo su 65.536, Sigmoid solo su 262.144, e così via): mescolato, non uniforme.
- Le condizioni sono costruite, non vengono da un compito: l'albero non impara e non decide niente di utile. Si è misurato il motore, non un uso.
- Lo smistamento è fisso per tipo. Il motore non sceglie da solo dove mandare un gruppo guardando quanto è grande: i 23 gruppi da una condizione vanno alla scheda anche se lì perdono.
- Una corsa per albero.
## 7. La scheda in altre parti del progetto

Lo stesso schema (il processore tiene gli stati, la scheda applica la stessa operazione a tante alternative) è stato usato quattro volte fuori dagli alberi costruiti. Qui ci sono solo i numeri della scheda. Il resto sta nei repository citati.

### Pesare i modi di dividere uno stato

Il contesto è una mente il cui stato è un vettore che cresce da solo, senza una grandezza scritta (repository `mente-che-agisce`). Lo stato cresce dividendo una sua dimensione in due. Nella prima stesura le dimensioni da dividere raddoppiavano alla cieca, e tutto girava sul processore.

Con la scheda: a ogni rilettura della storia, mentre il processore rilegge, la scheda pesa per ogni dimensione 2.048 modi di dividerla (32 direzioni × 8 ampiezze × 8 tenute) sui giri passati in quella dimensione. Si divide solo la dimensione il cui modo migliore risparmia più di log₂(alternative pesate) bit e più di 3 volte il proprio rumore. In una stesura successiva la scheda pesa anche le coppie di dimensioni da fondere.

Il lavoro della scheda, a confronto con lo stesso conto sul processore:

| Pesata | Quante | Alternative a pesata | Tempo della scheda in tutto | Ultima pesata: scheda / processore | Differenza massima |
|---|---:|---:|---:|---|---|
| Sdoppiamenti, prima corsa con la scheda | 268 | 30.116 | 3 s | 303.104 alternative su 100.000 giri: 0,08 s contro 4,78 s (×60,6) | 0,0002 bit su valori fino a 110 |
| Sdoppiamenti, corsa dopo | 306 | 34.315 | 4 s | ×107,8 | 0,0002 bit |
| Fusioni, corsa dopo | 258 | 582 coppie | 5 s | 7.750 coppie su 100.000 giri: ×81,5 | 0,0009 bit su valori fino a 1.695 |

Nelle prove in piccolo: sdoppiamenti ×117 (0,0002 bit su valori fino a 71), fusioni ×106 (0,0014 bit su valori fino a 1.437).

Le corse intere (4 mondi per grandezza, 102.400 giri), ultima finestra. Prima: raddoppio alla cieca, tutto sul processore. Terza: la scheda pesa gli sdoppiamenti. Quarta: direzioni corrette e pesata delle fusioni. La seconda corsa (senza scheda, con un arresto anticipato delle riletture) non ha tempi validi: sullo stesso corpo giravano altre prove.

| Stati veri | Guadagno: 1ª / 2ª / 3ª / 4ª | Dimensioni (da – a): 1ª / 3ª / 4ª | Secondi a mondo: 1ª / 3ª / 4ª |
|---:|---:|---:|---:|
| 3 | 100% / 100% / 99% / 100% | 3–3 / 3–4 / 3–3 | 22 / 17 / 12 |
| 12 | 99% / 98% / 99% / 99% | 13–32 / 11–20 / 11–12 | 630 / 36 / 22 |
| 50 | 94% / 93% / 94% / 95% | 57–64 / 47–57 / 41–45 | 1.503 / 236 / 137 |
| 200 | 66% / 54% / 65% / 67% | 128–192 / 102–148 / 116–125 | 2.703 / 546 / 414 |

Cosa dice:
- **Scheda e processore danno lo stesso numero** (0,0002 bit di differenza) e su questo lavoro la scheda è da 60 a 117 volte più veloce.
- **Stesso guadagno con meno dimensioni e molto meno tempo:** a 200 stati 65% con 102–148 dimensioni in 9 minuti, contro 66% con 128–192 in 45 minuti.
- **Il tempo risparmiato non è il tempo della scheda.** La scheda lavora 3 secondi in tutto su corse da minuti (9 nella quarta corsa). Il guadagno viene da cosa permette: pesare tutte le divisioni invece di raddoppiare alla cieca, quindi meno dimensioni da rileggere. Fra la prima e la terza corsa è cambiato anche l'arresto delle riletture: quanto pesi l'uno e quanto l'altro non è stato separato.
- **Il lavoro dato alla scheda è troppo piccolo per lei:** per quasi tutto il tempo sta ferma. Il peso resta la rilettura sul processore.
- **A 32 bit certi conti si perdono.** La prima stesura della pesata delle fusioni dava numeri diversi dal processore (fino a 321 bit, e un valore non valido): «1 − x» si perdeva quando x è quasi 1. Ora si tengono i due numeri, x e ciò che gli manca.

### Valutare una popolazione di ipotesi

Il problema: scoprire gli stati nascosti di un piccolo mondo dai soli segnali (repository `mente-che-agisce`). Una popolazione di 8.192 ipotesi sul mondo; ogni 150 giri la scheda calcola per ognuna i bit con cui descrive gli ultimi 600 segnali, il processore tiene le 48 migliori e ne ricava le nuove. A confronto con Baum–Welch, il metodo classico per questo problema, sugli stessi segnali.

| Cosa | Popolazione valutata dalla scheda | Baum–Welch sul processore |
|---|---:|---:|
| Valutare 8.192 ipotesi su 600 segnali | 78 ms (sul processore 685 ms: ×8,8) | — |
| Azioni che pagano, mondi uguali, 3.000 giri | 85,5% ± 0,7% | 88,4% ± 0,3% |
| Azioni che pagano, mondi diversi, 3.000 giri | 63,5% ± 5,9% | 74,3% ± 3,3% |
| Tempo per un mondo | 13,7 s | 3,7 s |

I due vettori di risultati differiscono al più di 0,0005 bit su valori attorno a 1.775.

Cosa dice:
- **La scheda fa bene la sua parte:** ×8,8 nel valutare le ipotesi, con lo stesso risultato del processore.
- **Ma il problema non si risolve meglio.** La ricerca spinge un numero alla volta a tentoni, e perde contro un metodo che sa in che direzione muoversi.
- **Costa di più,** e il processore resta fermo (87% libero) mentre la scheda valuta.
- Lo schema «la scheda valuta, il processore decide» regge come macchina. Come modo di risolvere questo problema, così com'è, no.

Limiti: una sola forma di ricerca provata; il confronto dei tempi non è alla pari (la popolazione lavora a ogni blocco, Baum–Welch è misurato una volta sola).

### Il motore a rami di un Transformer (15/12/2026)

Un Transformer piccolo scritto in numpy (4 blocchi da 256 numeri, vocabolario di 4.096 token; repository `transformer-numpy-cpu`) scrive tenendo aperti 4 o 8 rami, cioè frasi possibili, invece di scegliere un token alla volta. Il programma è `rami/engine.py`.

- **Processore:** 4 fili, ogni filo porta avanti i suoi rami nei blocchi del modello. Alla scheda va solo lo stato finale di ogni ramo (256 numeri).
- **Scheda:** tiene sempre con sé la tabella dei token (4.096 × 256). Riceve gli stati, fa i punteggi di tutti i token per tutti i rami, li porta a log-probabilità e li somma alla storia di ogni ramo: tutte le combinazioni ramo × token, fino a 32.768. Il processore tiene le migliori.
- **Evidenza:** un ramo che prende da solo almeno il 70% della probabilità dei rami aperti chiude gli altri. Con la soglia al 95% non scattava mai.
- **Ripetizioni:** un ramo che ridice 4 token di fila già detti si scarta.

Controlli: i punteggi della scheda sono quelli di numpy (scarto massimo 2,9e-6); con un ramo solo il motore scrive le stesse frasi del programma che sceglie un token alla volta.

Tempi: 0,1–0,2 s a frase. La più lunga (60 token) 1,7 s: processore 1,1, scheda 0,5.

| Inizio | 1 ramo, solo processore | 4 rami | 8 rami |
|---|---|---|---|
| C'era una volta | C'era una volta. | uguale | uguale |
| Il gatto | Il gatto è un po' più veloce. | Il gatto è un uomo che non ha mai visto. (2,79 bit a token) | Il gatto di Tom non è mai stato a Boston. (2,37) |
| Non so se | Non so se Tom non sia un po' di tempo. | Non so se Tom e Mary. (2,18) | Non so se stessi. (2,01) |
| Domani vado | Domani vado a Boston. | uguale | uguale |

Cosa dice:
- **I rami trovano frasi più probabili, e a volte migliori.** Su 25 inizi, con 8 rami: «Mia madre mi ha detto di non andare a Boston.» (con un ramo: «Mia madre è un uomo molto bravo.»), «Il problema è che Tom e Mary non sono in grado di farlo.».
- **A volte peggiori:** «Nel bosco c'era un po' di tempo.» (con un ramo: «…una bella ragazza.»), «Ieri sera.», «Grazie per Tom.». I rami premiano la frase più probabile, anche se corta.
- **La media a token premia anche i cicli:** in una fiaba lunga 8 rami giravano su «disse il principe» fino a 60 token. Con la regola delle ripetizioni (21 rami scartati) il ciclo sparisce, ma la frase arriva ancora a 60 token senza finire.
- Il giudizio sulle frasi è a occhio. I numeri misurati sono lo scarto dalla scheda a numpy, i tempi e i bit a token.

Lo stesso schema è servito a correggere una frase posto per posto: la scheda dà le log-probabilità di 4.096 token per ogni posto (scarto da numpy 1,2e-5). In quella prova il processore ha lavorato 3,1 s e la scheda 0,16 s.

### La ricerca delle righe, con un programma ingenuo (16/12/2026)

Una memoria a righe aggiunta a un Transformer: per ogni token si cercano le righe migliori fra 4.096 chiavi. La ricerca è stata data alla scheda con un programma scritto alla svelta.

| Cosa | Processore | Scheda | Rapporto |
|---|---:|---:|---|
| Ricerca di 256 token fra 4.096 chiavi | 2,46 ms | 15,09 ms | ×0,16 |
| Tempo passato a cercare in 10.000 correzioni | 151 s | 1.391 s | 9 volte più lenta |
| Bit a fine corsa | 5,729 | 5,732 | uguali |

I numeri della scheda sono quelli del processore (scarto 2e-6). Cause probabili della lentezza, non verificate: ogni filo della scheda rilegge la domanda dalla memoria, senza lavorare a blocchi; e a ogni ricerca tornano indietro 4 MB di punteggi, mentre la scelta delle migliori andrebbe fatta sulla scheda. È il contrario di ciò che rende negli esperimenti 1–6, dove tornano solo i riassunti.

## Punti aperti

- L'albero di condizioni (`tree.py`) non è collegato a una mente né a un compito: il motore è misurato su condizioni costruite.
- Il motore smista per tipo, a mano. Non sceglie da solo l'organo guardando quanto è grande il gruppo.
- 65.536 alternative con un invio per condizione è la grandezza peggiore della scheda: non spiegato.
- Calcolo e riassunto fusi in un programma solo vanno cinque volte più piano: non spiegato.
- Nell'albero mescolato il tempo del processore a condizione sale con l'albero (4,41 → 5,02 ms): non spiegato.
- Da provare: la scheda valuta in largo una popolazione, il processore affina le migliori con Baum–Welch.
- Nella mente la scheda lavora pochi secondi su corse da minuti: le serve più lavoro.

## Come rifarli

Sul corpo, dalla cartella del repository:

```
python3 -B experiments/condition_tree.py
```

Lo stesso per `condition_kinds.py`, `condition_batch.py`, `condition_hybrid.py`, `tree_scale.py`, `tree_mixed.py`. Servono Linux, Python 3 con numpy e le librerie `libEGL.so.1` e `libGLESv2.so.2` con i programmi di calcolo (OpenGL ES 3.1). Se le librerie non stanno in un percorso che il sistema già guarda, la loro cartella va messa in `LD_LIBRARY_PATH`. I programmi non scrivono niente sul disco.
