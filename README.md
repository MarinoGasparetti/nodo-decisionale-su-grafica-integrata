# Dove rende la grafica integrata: dentro un nodo decisionale

Sui prodotti di matrici la grafica integrata di un mini PC resta dietro al processore (misurato nel repository `mini-pc-misure-cpu-igpu`). Qui si cerca il posto dove rende: un nodo decisionale, cioè la stessa operazione ripetuta su migliaia di alternative, da cui esce un ramo di un albero di condizioni.

Ci sono sei esperimenti in fila, il motore che ne è uscito, gli usi dello stesso schema in altre parti del progetto e le strade che non hanno funzionato. Mini PC con Core i7-4785T e grafica HD 4600, programmata con OpenGL ES 3.1 senza schermo.

L'idea non è nuova: valutare insieme tante alternative è il lavoro per cui le schede grafiche esistono. Qui ci sono le misure su una grafica integrata e il confine col processore, tipo di calcolo per tipo di calcolo.

Fatti fra il 14 e il 16 dicembre 2026.

![Schema del nodo decisionale e del motore ibrido](figure/schema-nodo.svg)

## Parole usate

| Parola | Vuol dire |
|---|---|
| corpo | uno dei mini PC |
| filo | thread |
| scheda, grafica | la grafica integrata nel processore, usata per calcolare |
| alternativa | una riga di 16 numeri; una popolazione ne ha da mille a due milioni e resta sulla scheda |
| stato | i 16 numeri che arrivano al nodo |
| condizione | un risultato per ogni alternativa, r = f(stato, alternativa), e da tutti i risultati un vero o falso |
| nodo | IF … ELIF … ELSE: una o due condizioni, tre rami |
| cammino | la fila dei rami presi, un nodo dopo l'altro |
| riassunto | per ogni blocco di 256 risultati, il massimo e quanti stanno sopra la soglia |
| ×2 | due volte più veloce del solo processore; ×0,5 è due volte più lenta |

## In breve

| Domanda | Risposta |
|---|---|
| La scheda serve dentro un nodo decisionale? | Sì: più veloce del processore in 16 casi su 18, fino a ×12. |
| E dentro un albero? | ×2,64–2,75 con 100 cammini identici su 100, se il ramo dipende dai valori. |
| Decide come il processore? | Guardando i valori sì: 960 decisioni uguali su 960 con otto tipi di condizione. Guardando chi ha vinto no, oltre 4.096 alternative. |
| Rende con ogni tipo di condizione? | No, rende quanto pesa il calcolo: Sigmoid fino a ×3,02, le somme pesate (SCORE, Softmax) sempre in perdita. |
| Come le vanno mandate le condizioni? | A gruppi dello stesso tipo: ×1,25–1,49. Una alla volta perde fino a 524.288 alternative (×0,26–0,83). |
| Processore e scheda insieme? | ×1,48–1,96 sul solo processore e ×1,14–1,31 sulla sola scheda. Nessuna decisione diversa. |
| Regge su alberi grandi? | ×1,35–1,88 in 16 alberi; 8.000 nodi decisi uguale su 8.000. |
| E su un albero mescolato e irregolare? | ×1,32–1,56; 11.651 nodi su 11.651. |
| Serve fuori dagli alberi costruiti? | Come macchina sì: ×60,6 nel pesare 303.104 alternative, con lo stesso numero del processore. Ma lì lavora pochi secondi, e valutare in fretta non basta a risolvere meglio un problema. |

## I risultati, uno per uno

Le condizioni sono costruite apposta: alternative e stati si ricavano dal posto di ogni numero, senza sorteggi. Si misura il motore, non un compito. Il processore lavora con numpy su tutti gli 8 fili.

### 1. Una condizione: fino a 12 volte il processore

Il nodo calcola un risultato per ogni alternativa. La funzione è una catena di tanh ripetuta 1, 4 o 16 volte: i giri dicono quanto pesa il calcolo. La scheda lavora in due modi: tutto il vettore dei risultati torna al processore, oppure tornano solo i riassunti.

![Guadagno della scheda al crescere delle alternative](figure/una-condizione.svg)

La scheda è più veloce in 16 casi su 18. A un milione di alternative e 16 giri il processore impiega 344,30 ms, la scheda 28,40 (×12,12). Perde solo col calcolo leggero a 16.384 e a 65.536 alternative (×0,62–0,78). A ogni grandezza il guadagno cresce coi giri. I riassunti convengono da 262.144 alternative in su (×11,53 contro ×6,56); sotto, far tornare tutto il vettore costa meno.

Limite: tanh è il tipo di conto dove numpy è lento. Con un'altra funzione i rapporti cambiano, ed è il punto 3.

### 2. Il ramo deve guardare i valori, non chi ha vinto

Scheda e processore fanno gli stessi conti con arrotondamenti diversi: i due vettori differiscono da 1,3 a 2,6 su un milione. Quanto basta a cambiare una decisione dipende da cosa la decisione guarda. Su 20 stati per ogni prova:

| Modo di decidere | Uguale al processore |
|---|---|
| esiste: almeno un risultato sopra la soglia alta | sempre, 720 decisioni su 720 |
| soglia: quanti risultati sopra la soglia | conteggio diverso in 8 casi su 720, tutti col calcolo leggero a 262.144 e a un milione di alternative |
| massimo: quale alternativa vince | solo fino a 4.096 alternative; a un milione 0 o 1 volta su 20 |
| migliori K: le 16 migliori | solo fino a 4.096 alternative; a un milione ne coincide il 19–30% |

Oltre 4.096 alternative molte valgono quasi uguale, e i due arrotondamenti scelgono vincitori diversi. La scelta della scheda vale però quanto la migliore: perde al massimo 7 su dieci milioni. Cambia il nome del vincitore, non il valore.

Nell'albero è questo che decide. Con 100 cammini di 8 nodi e 65.536 alternative, usando tutti e quattro i modi restano identici 18 cammini su 100: un ramo diverso cambia tutto il resto del cammino. Con i soli «esiste» e «soglia» sono identici 100 su 100, 800 nodi su 800, a ×2,64–2,75.

### 3. Otto tipi di condizione: sulla scheda il tipo quasi non conta

Al posto di tanh, otto calcoli: ReLU, Sigmoid, Softmax, AND, OR, DISTANCE, SCORE, COUNT (le formule sono in [risultati.md](risultati.md)). Le decisioni sono uguali al processore con tutti: «esiste» 960 su 960, vero o falso della soglia 960 su 960. Il conteggio esatto è diverso in 6 casi su 960, ma la condizione non cambia mai.

A un milione di alternative il riassunto costa alla scheda 11,3–12,9 ms per tutti e otto i tipi. Il suo tempo è leggere le alternative, circa 92 milioni al secondo, non fare i conti. Il processore invece paga il peso del calcolo: da 5,5 ms (SCORE) a 30 ms (Sigmoid), fino a 344 ms con tanh a 16 giri. Quindi la scheda rende in proporzione a quanto pesa il calcolo dentro la condizione.

Mandando una condizione alla volta il quadro cambia con la grandezza: a 4.096 alternative la scheda vince in 6 tipi su 8 (×3,5–6,5), a 65.536 perde in tutti e otto (×0,10–0,67), a 1.048.576 vince in 6 su 8 coi riassunti (×1,04–2,64). A 4.096 il vantaggio non è tutto merito della scheda: lì il processore è lento, per il costo fisso di numpy e dei fili sui lavori piccoli.

### 4. Le condizioni vanno mandate a gruppi

La perdita a 65.536 alternative era il costo fisso di ogni invio alla scheda, non la grandezza. Se i cammini avanzano affiancati, le condizioni dello stesso tipo si raccolgono e partono in un invio solo, fino a 32 per volta. A 65.536 alternative una condizione scende da 3,11 a 0,77 ms.

![Guadagno della scheda a gruppi, tipo per tipo](figure/tipi-di-condizione.svg)

Sull'albero intero la scheda a gruppi va da ×1,25 a ×1,49 a ogni grandezza provata, con 100 cammini identici su 100. Softmax e SCORE non convengono mai: sono somme pesate, cioè prodotti di matrice per vettore, il lavoro in cui il processore è forte. COUNT conviene da circa 70.000 alternative. Raggruppare aiuta poco il processore: 10–20% fino a 262.144 alternative, oltre niente.

### 5. Motore ibrido: i due nello stesso momento

Softmax e SCORE restano al processore, gli altri sei tipi vanno alla scheda a gruppi. La scheda riceve un gruppo e parte; mentre lavora, il processore fa uno dei suoi.

![Ibrido, sola scheda e ibrido in fila rispetto al solo processore](figure/ibrido-insieme.svg)

L'ibrido è il più veloce a ogni grandezza: da ×1,48 a ×1,96 sul solo processore, da ×1,14 a ×1,31 sulla sola scheda. Lo stesso smistamento fatto in fila, uno dopo l'altro, è più lento della sola scheda fino a 524.288 alternative. Il guadagno viene dal lavorare insieme, non dallo spostare i due tipi. Qui processore e scheda non si tolgono forza, a differenza di quanto succede sui prodotti di matrici. Nessuna decisione cambia: 100 cammini su 100 in tutti i modi.

Dopo questa prova il motore è diventato `tree.py`.

### 6. Alberi grandi, alberi mescolati

Dall'albero di base si fa crescere una cosa alla volta, poi si mescola tutto.

![Motore ibrido contro solo processore su tutti gli alberi provati](figure/alberi-provati.svg)

In 16 alberi regolari l'ibrido va da ×1,35 a ×1,88, mai sotto il processore. Più cammini affiancati vuol dire gruppi più grandi, e rende di più: ×1,40–1,45 con gruppi da 2–3 condizioni, ×1,76–1,88 con gruppi da 30–100. Con 1.000 cammini si passa da 49,9 a 28,3 secondi. La profondità non cambia niente (×1,58–1,65 da 4 a 64 nodi). Le decisioni sono identiche in tutti gli alberi, fino a 8.000 nodi su 8.000. L'albero di base, misurato tre volte, dà ×1,56, ×1,60 e ×1,55: questo è il rumore.

Nell'albero mescolato stanno insieme popolazioni da 16.384 a 1.048.576 alternative, tipi in parti disuguali e cammini che si fermano a profondità diverse. Il vantaggio scende un po' ma resta: ×1,32, ×1,49, ×1,56. Sull'albero più grande da 95,6 a 61,4 secondi, con 11.651 nodi decisi uguale su 11.651. Lì Sigmoid, la funzione più costosa, è solo il 7% delle condizioni.

### 7. Lo stesso schema fuori dagli alberi

**Pesare le divisioni di uno stato.** In un programma che scopre da solo gli stati nascosti di un mondo di prova (la mente di `mente-che-agisce`), lo stato è un vettore che cresce dividendo le sue dimensioni. La scheda pesa, per ogni dimensione dello stato, 2.048 modi di dividerla. Ultima pesata: 303.104 alternative in 0,08 s contro 4,78 s del processore (×60,6), con una differenza di 0,0002 bit. Un mondo a 200 stati passa da 45 a 9 minuti con lo stesso guadagno (65% contro 66%). Quel tempo però non è della scheda, che lavora 3 secondi in tutto: viene da ciò che la pesata permette, cioè dividere solo dove serve invece di raddoppiare alla cieca. Fra le due corse è cambiato anche l'arresto delle riletture, e i due effetti non sono stati separati.

**Rami per token in un Transformer.** Un Transformer piccolo in numpy (`transformer-numpy-cpu`) scrive tenendo aperti 4 o 8 rami invece di scegliere un token alla volta: è la ricerca a fascio (beam search), una tecnica nota. Il processore porta avanti gli stati dei rami, la scheda tiene la tabella dei 4.096 token e valuta tutte le combinazioni ramo × token, fino a 32.768. I suoi punteggi sono quelli di numpy (scarto 2,9e-6). Una frase chiede 0,1–0,2 s. Le frasi escono più probabili e a volte migliori, a volte no: il giudizio è a occhio, su 25 inizi.

## Cosa non ha funzionato

| Strada | Numero | Cosa insegna |
|---|---|---|
| Decidere su chi ha vinto («massimo», «migliori K») | Uguale al processore solo fino a 4.096 alternative; nell'albero 18 cammini identici su 100 | Un ramo dipende dai valori, non dal nome del vincitore |
| SCORE e Softmax sulla scheda | ×0,10–0,49 una alla volta, ×0,39–0,54 a gruppi | Le somme pesate restano al processore |
| Un invio alla scheda per ogni condizione | ×0,26–0,83 fino a 524.288 alternative; albero a otto tipi ×0,36–0,46 | Il costo è l'invio: raggruppare |
| Calcolo e riassunto fusi in un programma solo | 5 volte più lento, provato in piccolo | Due programmi in fila. Non spiegato |
| Ibrido «in fila», processore e scheda uno dopo l'altro | ×1,16–1,47 contro ×1,21–1,48 della sola scheda, fino a 524.288 alternative | Il guadagno viene dal lavorare nello stesso momento |
| Popolazione di 8.192 ipotesi valutata dalla scheda | Scheda ×8,8, ma 85,5% contro 88,4% di Baum–Welch e 13,7 s contro 3,7 | Valutare in fretta non basta: conta come si cerca |
| Ricerca delle righe sulla scheda, programma ingenuo | ×0,16 a ricerca; 1.391 s contro 151, 9 volte più lenta | Lavorare a blocchi e scegliere le migliori sulla scheda, senza riportare tutto indietro |
| Pesata delle fusioni con «1 − x» a 32 bit | Fino a 321 bit di differenza dal processore, e un valore non valido | A 32 bit tenere x e ciò che gli manca |
| Motore a rami: soglia di evidenza al 95% | Mai raggiunta | Portata al 70%: scatta da 0 a 3 volte a frase |
| Motore a rami: scegliere per probabilità media a token | Cicli fino a 60 token; frasi corte premiate («Ieri sera.») | La probabilità misura l'attesa, non la frase giusta. Una regola sulle ripetizioni toglie il ciclo (21 rami scartati), non la lunghezza |

La popolazione di ipotesi cercava gli stati nascosti di un mondo di prova; Baum–Welch è il metodo classico per quel problema. La ricerca delle righe serviva a una memoria aggiunta a un Transformer. I dettagli sono in [risultati.md](risultati.md), punto 7.

## Regole che ne escono

- **La scheda va dove la stessa operazione si ripete su migliaia di alternative** che restano da lei. Va solo lo stato, torna solo la decisione.
- **Torna poco:** riassunti a blocchi, non vettori interi, da 262.144 alternative in su.
- **Il ramo dipende dai valori** («esiste», «soglia»), non dall'identità del vincitore.
- **Alla scheda le funzioni costose, al processore le somme pesate.**
- **A gruppi dello stesso tipo:** un invio solo per tante condizioni.
- **I due nello stesso momento:** mentre la scheda calcola un gruppo, il processore fa uno dei suoi.
- **Ogni lavoro dato alla scheda si controlla contro numpy.** I conti sono a 32 bit.

## Limiti

- Una corsa sola per misura, su un corpo solo e su un solo modello di grafica (HD 4600).
- Le condizioni sono costruite, non vengono da un compito: l'albero non impara e non decide niente di utile. `tree.py` non è collegato a una mente.
- Lo smistamento fra processore e scheda è fisso per tipo, scelto a mano. Il motore non guarda quanto è grande un gruppo: nell'albero mescolato 23 gruppi da una condizione vanno alla scheda anche se lì perdono.
- Il processore è numpy su 8 fili. Con un programma scritto meglio per i lavori piccoli, o con 4 fili, il vantaggio potrebbe cambiare. Non misurato.
- Non spiegati: perché 65.536 alternative sia la grandezza peggiore con un invio per condizione; perché il programma fuso sia cinque volte più lento; perché una condizione costi 2,3–3,9 ms nell'albero e 4,0 da sola.
- Un «massimo» che dirama sul valore del vincitore, e non sul suo posto, non è stato provato.
- Il confine sotto cui la scheda a gruppi smette di convenire non è stato trovato: provato da 4.096 a 2.097.152 alternative, il massimo che sta in un blocco della scheda.
- Prove brevi, al più 95,6 secondi. Temperatura fino a 75 gradi.
- Fuori dagli alberi la scheda lavora pochi secondi su corse da minuti.

## Cosa c'è qui

| File | Contenuto |
|---|---|
| [risultati.md](risultati.md) | tutte le tabelle, esperimento per esperimento |
| `card.py` | la grafica integrata usata per calcolare, senza schermo |
| `tree.py` | il motore ibrido: albero di condizioni su processore e scheda |
| `experiments/condition_tree.py` | 1. una condizione e un albero; i quattro modi di decidere |
| `experiments/condition_kinds.py` | 2. otto tipi di condizione |
| `experiments/condition_batch.py` | 3. condizioni a gruppi dello stesso tipo |
| `experiments/condition_hybrid.py` | 4. ibrido in fila e ibrido insieme |
| `experiments/tree_scale.py` | 5. alberi più larghi, più profondi, con più alternative |
| `experiments/tree_mixed.py` | 6. albero mescolato e irregolare |
| `rami/engine.py` | il motore a rami del Transformer. Da leggere: per girare vuole i file del modello, che qui non ci sono |
| `figure/genera.py` | rifà le figure dai numeri |

## Come rifare le prove

Servono Linux, Python 3 con numpy e le librerie `libEGL` e `libGLESv2` con i programmi di calcolo (OpenGL ES 3.1).

```
python3 -B experiments/condition_tree.py
```

Lo stesso per gli altri cinque. Ogni programma stampa le sue tabelle e non scrive niente sul disco. Niente sorteggi: ogni corsa rifà gli stessi conti.
