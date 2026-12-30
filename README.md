# Graph drawing différentiable en espace écran

Projet semestriel ENSEIRB-MATMECA 3A (option IA) — 2026/2027.
Équipe : Melissa Colin, Yani Haouchine, Quentin Lopez. Encadrant : Romain Giot (LaBRI, équipe BKB).

## Objectif

Dessiner un graphe **directement en espace écran** : un réseau de neurones sur graphes (GNN) place
chaque nœud en pixels dans une image de n'importe quelle taille W × H. Il est entraîné avec des coûts
calculés sur les pixels (chevauchements rendus par fonctions de distance signées, croisements, angles,
règles tirées de nos dessins à la main), et son dessin est utilisé tel quel, sans retouche.
Sujet complet : [`docs/sujet.pdf`](docs/sujet.pdf).

## Échéances

| Date       | Jalon                                                    |
|------------|----------------------------------------------------------|
| 06/11/2026 | Jalon 1 + slides d'avancement à M. Clément               |
| 18/12/2026 | Jalon 2 + slides d'avancement à M. Clément               |
| 27/01/2027 | Soutenance en anglais + démo + 1–2 slides impact environnemental |

## Où trouver quoi

| Besoin                                   | Fichier                                  |
|------------------------------------------|------------------------------------------|
| Tâches, qui fait quoi                    | [Tableau Kanban](https://github.com/users/melissa-colin/projects/4) + [tickets](https://github.com/melissa-colin/graph-drawing/issues) |
| Sujet du projet (M. Giot)                | [`docs/sujet.pdf`](docs/sujet.pdf)       |
| Consignes du module (M. Clément)         | [`docs/consignes.md`](docs/consignes.md) |
| Historique des échanges                  | [`docs/echanges.md`](docs/echanges.md)   |
| État de l'art                            | [`docs/etat-de-l-art.md`](docs/etat-de-l-art.md) |
| Journal des séances, questions, idées, décisions, impact env. | [`docs/notes.md`](docs/notes.md) |
| Propositions détaillées (PDF + source LaTeX) | [`docs/idees/`](docs/idees/) |
| Slides des jalons | [`docs/jalon2/`](docs/jalon2/) |

## Installation

```bash
git clone git@github.com:melissa-colin/graph-drawing.git && cd graph-drawing
pip install -r requirements.txt   # versions figées, Python 3.13
```

La base Rome va dans `data/rome` (non versionnée), avec les graphes synthétiques d'entraînement :
`python benchmark/gen_synth.py 30000 data/synth30k.pt`.

## Le code

| Fichier | Contenu |
|---|---|
| `src/data.py` | Lecture des graphes GraphML, prétraitement (degré, vecteurs propres du Laplacien, distances), cache, découpage train / val / test de CoRe-GD et DeepGD, sorties PNG et JSON |
| `src/model.py` | Le GNN récurrent (repris de CoRe-GD), sa sortie soft-argmax en pixels pour une image de n'importe quelle taille, le dessin centré et agrandi jusqu'au cadre, et une tête auxiliaire qui prédit les défauts de chaque arête |
| `src/metrics.py` | Les métriques différentiables calculées en pixels (chevauchements, croisements, angles, longueurs d'arête, multi-niveaux, alignement, diagonales, symétrie), les règles de nos dessins à la main (chaînes droites, place et symétrie autour des gros nœuds, grand cycle sur l'ovale de l'écran) et la loss |
| `src/train.py` | L'entraînement en trois étapes sur Rome + 30 000 graphes synthétiques, un écran tiré au hasard par batch : la structure ; la lisibilité (règles `RULES`, croisements `CROSSINGS`, tête auxiliaire) ; le modèle apprend ses propres dessins affinés |
| `src/infer.py` | Dessiner un graphe à une taille donnée avec le modèle seul |
| `src/raster.py` | Le rendu des PNG (aire exacte de chaque forme dans chaque pixel) |
| `src/evaluation.py` | Les mesures de qualité de la littérature, (GD)² |
| `src/carbon.py` | La mesure de l'énergie et du CO₂ |
| `benchmark/compare.py` | La comparaison avec Kamada-Kawai, DeepGD, CoRe-GD et Fling sur 6 écrans (tableau principal) |
| `benchmark/eval_datasets.py`, `build_datasets.py` | La même comparaison sur North et des graphes plus grands |
| `benchmark/retrain_*.py`, `gen_synth.py` | DeepGD et CoRe-GD réentraînés sur nos données ; les graphes synthétiques |
| `benchmark/fig_formats.py`, `energie.py` | La figure des écrans ; l'énergie d'un dessin et de l'entraînement |
| `tests/` | Le test du pipeline |

Tout se lance depuis la racine du dépôt :

```bash
python src/train.py 0                                     # entraînement, graine 0 -> runs/model_0_{1,2,3}.pt
python src/infer.py runs/model_0_3.pt graphe.graphml dessin.png --width 1920 --height 1080   # dessin.png et dessin.json
bash benchmark/setup_baselines.sh                         # une fois : code de DeepGD et CoRe-GD
python benchmark/compare.py runs/model_0_3.pt runs/model_1_3.pt runs/model_2_3.pt   # tableau dans benchmark/out/
python -m pytest -q                                       # test du pipeline (CPU, sans les données)
```

Les poids entraînés (`*.pt`) ne sont pas dans le dépôt.
