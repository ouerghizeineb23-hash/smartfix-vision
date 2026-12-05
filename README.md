<p align="center">
  <img src="app/assets/logo.svg" alt="SmartFix Vision" width="320">
</p>

<p align="center">
  <b>Détection automatique de défauts de surface sur pièces industrielles par vision par ordinateur</b><br>
  Une photo de la pièce en entrée → un verdict, les zones défectueuses entourées en rouge et le pourcentage de surface touchée en sortie.
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-ResNet18-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="OpenCV" src="https://img.shields.io/badge/OpenCV-traitement_d'images-5C3EE8?logo=opencv&logoColor=white">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-application-FF4B4B?logo=streamlit&logoColor=white">
  <img alt="Dataset" src="https://img.shields.io/badge/Données-MVTec_AD-0D9488">
</p>

<p align="center">
  <img src="docs/screenshots/inspection.png" alt="Inspection d'une pièce : contamination détectée et entourée en rouge" width="900">
</p>

---

## Sommaire

- [Le problème](#le-problème)
- [Résultats](#résultats)
- [L'application](#lapplication)
- [Comment ça marche](#comment-ça-marche)
- [Données](#données)
- [Installation et lancement](#installation-et-lancement)
- [Analyse des erreurs](#analyse-des-erreurs)
- [Adaptation et robustesse](#adaptation-et-robustesse)
- [Limites et perspectives](#limites-et-perspectives)
- [Structure du projet](#structure-du-projet)
- [Équipe et références](#équipe-et-références)

---

## Le problème

En usine, le contrôle qualité visuel est souvent fait **à l'œil** :

| | |
|---|---|
| **Lent** | un contrôleur inspecte chaque pièce, ce qui limite la cadence de la ligne |
| **Subjectif** | deux contrôleurs peuvent être en désaccord sur l'acceptabilité d'un défaut |
| **Coûteux** | les pièces défectueuses qui passent entraînent retours, rebuts et atteinte à l'image |

**SmartFix Vision** automatise cette inspection : à partir d'une simple photo, le système décide si la pièce est **conforme** ou présente une **anomalie**, localise le défaut et mesure la surface touchée, en quelques millisecondes.

Le modèle apprend **uniquement à partir de pièces normales** (détection d'anomalies) : comme dans une vraie usine, où les défauts sont rares et très variés, il n'a jamais besoin de voir un défaut pour apprendre.

---

## Résultats

Évaluation sur le jeu de test MVTec AD *bottle* : **83 images** (20 conformes, 63 défectueuses). Les seuils sont choisis **uniquement sur un jeu de validation de pièces normales**, jamais sur le test.

| Métrique | Méthode A · référence statistique | Méthode B · ResNet18 + plus proche voisin |
|---|:---:|:---:|
| AUROC (niveau image) | 0,980 | **1,000** |
| Défauts détectés (rappel) | 90,5 % (57 / 63) | **100 %** (63 / 63) |
| Fausses alarmes | **0 / 20** | 1 / 20 |
| Précision globale (accuracy) | 92,8 % | **98,8 %** |
| F1 | 0,950 | **0,992** |
| AUROC (niveau pixel) | 0,937 | **0,982** |
| IoU moyen avec la vérité terrain | 0,301 | **0,442** |
| Temps de traitement par pièce (CPU) | **≈ 9 ms** | ≈ 106 ms |
| Entraînement | **< 1 s** | ≈ 10 s, sans ré-entraîner le réseau |

> **À retenir :** la méthode A, très simple et très rapide, détecte déjà 90 % des défauts sans aucune fausse alarme. La méthode B, avec un réseau pré-entraîné, détecte 100 % des défauts, au prix d'un temps de calcul environ 10 fois plus long. Les deux restent assez rapides pour une ligne de production, sur un ordinateur portable sans GPU.

<p align="center">
  <img src="docs/screenshots/performances.png" alt="Page Performances : comparaison des deux méthodes et courbes ROC" width="900">
</p>

---

## L'application

Une application web **Streamlit**, qui fonctionne **hors ligne** sur un ordinateur portable, avec cinq pages :

| Page | Contenu |
|---|---|
| **Accueil** | présentation du projet et résultats clés |
| **Inspection** | importer une photo (ou choisir une pièce de démonstration) → verdict, zones défectueuses en rouge, % de surface touchée, score comparé au seuil, temps de traitement |
| **Ligne de production** | simulation d'un convoyeur : les pièces de test défilent et sont acceptées ou rejetées en direct, puis bilan avec matrice de confusion et erreurs |
| **Performances** | comparaison des deux méthodes, courbes ROC, résultats par type de défaut, galeries |
| **Historique** | toutes les inspections enregistrées (SQLite), statistiques et export CSV |

**Le même défaut, vu par les deux méthodes** : sur cette petite casse, la méthode A ne voit pas assez de différence (pièce acceptée), la méthode B la détecte et la localise.

| Méthode A : défaut manqué | Méthode B : défaut détecté |
|:---:|:---:|
| <img src="docs/screenshots/petite_casse_A.png" alt="Méthode A : petite casse acceptée à tort" width="440"> | <img src="docs/screenshots/petite_casse_B.png" alt="Méthode B : petite casse détectée" width="440"> |

**Ligne de production simulée** : inspection en direct, puis bilan de la série.

| En direct | Bilan |
|:---:|:---:|
| <img src="docs/screenshots/ligne_en_direct.png" alt="Ligne de production en direct" width="440"> | <img src="docs/screenshots/ligne_bilan.png" alt="Bilan de la ligne de production" width="440"> |

---

## Comment ça marche

### Méthode A : référence statistique (cœur du projet)

Sur les bouteilles normales d'entraînement, on calcule pour **chaque pixel** et chaque canal de couleur la **moyenne** μ et l'**écart-type** σ. Une nouvelle image est comparée pixel par pixel à cette « bouteille moyenne » :

$$z(x, y) = \max_{c \in \{R,G,B\}} \frac{|I_c(x, y) - \mu_c(x, y)|}{\sigma_c(x, y) + \varepsilon}$$

1. La carte des scores z est lissée (flou gaussien) : un pixel isolé est du bruit, un défaut est un groupe de pixels.
2. **Score de la pièce** = moyenne des 1 % de pixels les plus suspects. Au-dessus du seuil → *anomalie détectée*.
3. Les zones rouges sont obtenues par seuillage de la carte, nettoyage morphologique (ouverture, fermeture) et suppression des zones de moins de 100 pixels.
4. Le **% de surface touchée** est calculé sur la pièce seule, détourée par la méthode d'Otsu.

Entraînement en moins d'une seconde, sans réseau de neurones ni GPU, et entièrement explicable.

### Méthode B : caractéristiques profondes (comparaison)

Approche inspirée de **PaDiM / PatchCore** :

1. Un réseau **ResNet18 pré-entraîné sur ImageNet** et **figé** (il n'est pas ré-entraîné) décrit chaque zone de 8 × 8 pixels de l'image par un vecteur de 384 nombres (couches `layer2` et `layer3`).
2. Les vecteurs des bouteilles normales sont gardés dans une **banque mémoire** (17 100 patchs).
3. Pour une nouvelle image, chaque patch est comparé à son **plus proche voisin** dans la banque : s'il n'existe aucun patch normal semblable, c'est un défaut.

Elle comprend la texture et la forme, et pas seulement la couleur, d'où une meilleure détection des défauts peu contrastés.

### Choix des seuils

- **Seuil image** : 95ᵉ percentile des scores des pièces normales de **validation**. On accepte qu'environ 5 % des pièces conformes soient revérifiées par un opérateur, pour rater le moins de défauts possible.
- **Seuil pixel** : la plus petite valeur pour laquelle au plus 5 % des pièces normales de validation présentent une zone rouge.

Une étude du seuil a montré l'intérêt de ce compromis : avec le 99ᵉ percentile, la méthode A ratait 11 défauts ; avec le 95ᵉ, elle n'en rate plus que 6, toujours sans fausse alarme.

---

## Données

Jeu de données **[MVTec Anomaly Detection (MVTec AD)](https://www.mvtec.com/company/research/datasets/mvtec-ad)**, catégorie **bottle** : bouteilles photographiées par le dessus, toujours au même endroit.

| Ensemble | Images | Utilisation |
|---|---|---|
| Entraînement | 167 bouteilles normales | apprendre à quoi ressemble une pièce normale |
| Validation | 42 bouteilles normales | choisir les seuils |
| Test | 83 bouteilles : 20 conformes, 63 défectueuses | évaluation finale |

Trois types de défauts : grosse casse (*broken_large*), petite casse (*broken_small*) et contamination. Les images (900 × 900) sont redimensionnées en 256 × 256. L'alignement a été vérifié : décalage moyen de 0,99 pixel par rapport à l'image moyenne.

> Le jeu de données est distribué sous licence **CC BY-NC-SA 4.0** : il n'est **pas inclus** dans ce dépôt et doit être téléchargé sur le site de MVTec.

---

## Installation et lancement

### 1. Environnement (Windows)

```bash
python -m venv .venv
.venv\Scripts\activate
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install -r requirements.txt
```

### 2. Données

1. Télécharger `bottle.tar.xz` sur la page MVTec AD (en acceptant la licence).
2. L'extraire dans `data/mvtec` pour obtenir `data/mvtec/bottle/train`, `test` et `ground_truth` :
   ```bash
   tar -xf bottle.tar.xz -C data\mvtec
   ```
3. Vérifier : `python scripts\check_setup.py`

### 3. Lancer la démo

Double-cliquer sur **`lancer_demo.bat`**. Le script vérifie l'environnement et les données, entraîne les modèles s'ils sont absents, puis ouvre l'application dans le navigateur (http://localhost:8501). La première page prend quelques secondes, le temps de charger les deux modèles ; ensuite, le passage de la méthode A à la méthode B est instantané.

### Commandes utiles

| Commande | Rôle |
|---|---|
| `python scripts\check_setup.py` | vérifier les bibliothèques et les données |
| `python scripts\train_stat.py` | entraîner la méthode A |
| `python scripts\train_deep.py` | entraîner la méthode B |
| `python scripts\evaluate.py` | évaluer la méthode A (figures dans `results/bottle/`) |
| `python scripts\evaluate.py --method deep` | évaluer la méthode B et produire le tableau comparatif |
| `python scripts\error_analysis.py` | analyser les erreurs des deux méthodes |
| `python scripts\data_efficiency.py` | mesurer combien de photos chaque méthode nécessite |
| `python scripts\robustness.py` | tester la robustesse aux conditions de prise de vue |
| `streamlit run app\streamlit_app.py` | lancer l'application (depuis le dossier du projet) |

---

## Analyse des erreurs

Sur 83 images de test, il y a 7 erreurs au total, et **aucune image n'est ratée par les deux méthodes à la fois**.

- **Méthode A : 6 défauts manqués** (3 petites casses, 3 contaminations). Ce sont des défauts **4 fois plus petits** que ceux qu'elle détecte (1 224 px contre 4 904 px en médiane) et **deux fois moins contrastés** (score z de 1,4 contre 2,9). Les contaminations manquées ont presque la même couleur que le verre : une comparaison pixel par pixel ne peut pas les voir. La méthode B les détecte toutes.
- **Méthode B : 1 fausse alarme** (`good/015`), avec un score supérieur au seuil de seulement 0,6 %, sans tache précise sur la carte : un cas limite. Le seuil n'a volontairement pas été corrigé, car l'ajuster en regardant le test reviendrait à tricher.

<p align="center">
  <img src="results/bottle/errors/score_margins.png" alt="Score de chaque image de test rapporté au seuil, pour les deux méthodes" width="900">
</p>

Toutes les erreurs, avec l'image, la vérité terrain et les cartes des deux méthodes : [`results/bottle/errors/errors_gallery.png`](results/bottle/errors/errors_gallery.png).

---

## Adaptation et robustesse

### Combien de photos pour apprendre un nouveau produit ?

En usine, chaque ligne produit un modèle de bouteille précis : le système est entraîné sur ce modèle, et toute différence est rejetée. Pour un nouveau produit, il faut le ré-entraîner. Combien de photos faut-il ? Chaque méthode a été entraînée avec seulement N bouteilles normales (5 tirages aléatoires par taille), seuils toujours choisis sur la validation :

| Photos normales | Méthode A : AUROC · défauts détectés | Méthode B : AUROC · défauts détectés |
|:---:|:---:|:---:|
| 5 | 0,949 · 72 % | **0,995 · 97,5 %** |
| 10 | 0,964 · 82 % | **0,997 · 98,7 %** |
| 20 | 0,975 · 89 % | 0,998 · 99,4 % |
| 50 | 0,980 · 88 % | 1,000 · 100 % |
| 167 | 0,980 · 90,5 % | 1,000 · 100 % |

> **Avec seulement 5 photos de bouteilles normales, la méthode B détecte déjà 97,5 % des défauts** : le réseau pré-entraîné sait déjà « voir » les formes. Un nouveau produit peut être appris en quelques minutes, sans jamais collecter de défauts. La méthode A a besoin d'environ 20 photos pour se stabiliser.

<p align="center">
  <img src="results/bottle/data_efficiency/data_efficiency.png" alt="Performance selon le nombre de photos d'apprentissage" width="900">
</p>

### Que se passe-t-il si les conditions de prise de vue changent ?

Les modèles restent identiques ; on modifie une seule condition à la fois sur les images de test (luminosité, contraste, teinte, flou, bruit, décalage, rotation) :

| Changement | Méthode A tient jusqu'à… | Méthode B tient jusqu'à… |
|---|---|---|
| Luminosité | casse dès −15 % | **±30 %** |
| Teinte jaune (moins de bleu) | casse dès −5 % | **−20 %** |
| Contraste | casse dès ±20 % | ±20 % |
| Décalage de la pièce | casse dès 2 à 4 pixels | **8 pixels** |
| Rotation | **20°** (bouteille ronde) | 10° |
| Flou | **σ = 2** | casse dès σ = 1 |
| Bruit | σ = 0,02 | casse dès σ = 0,02 |

- La **méthode A** compare chaque pixel à sa couleur et à sa place habituelles : une lumière un peu plus faible ou une pièce décalée de 2 pixels la font tout rejeter.
- La **méthode B** compare des textures : elle supporte les changements d'éclairage et de position, mais elle a besoin d'images **nettes**.
- Conclusion : le système doit être utilisé avec un **éclairage contrôlé et une caméra fixe et nette**, comme sur un vrai poste de contrôle. C'est aussi pourquoi une photo prise au téléphone ou trouvée sur internet est rejetée.

<p align="center">
  <img src="results/bottle/robustness/robustness.png" alt="Décisions correctes et fausses alarmes selon chaque changement de conditions" width="900">
</p>

Scripts : `python scripts\data_efficiency.py` et `python scripts\robustness.py`.

---

## Limites et perspectives

**Limites**
- La méthode A suppose des pièces **alignées** et un **éclairage stable** : une photo prise au téléphone n'est pas fiable.
- Une seule catégorie testée (*bottle*).
- Les zones de la méthode B sont un peu trop larges, à cause de sa résolution de 32 × 32 patchs.

**Perspectives**
- Tester d'autres catégories de MVTec AD avec le même code.
- Ajouter un recalage automatique des images.
- Augmenter la résolution des cartes de la méthode B.
- Valider le système sur une vraie ligne avec une caméra fixe.

---

## Structure du projet

```
CV-PROJECT/
├── app/                      Application Streamlit
│   ├── streamlit_app.py      point d'entrée (navigation, panneau de configuration)
│   ├── app_pages/            une page par fichier
│   ├── common.py             fonctions partagées
│   └── assets/               logo
├── smartfix/                 Bibliothèque du projet
│   ├── data.py               chargement, prétraitement, découpage train / validation / test
│   ├── align.py              vérification de l'alignement
│   ├── stat_model.py         méthode A
│   ├── deep_model.py         méthode B
│   ├── postprocess.py        masques, contours, % de surface
│   ├── metrics.py            métriques et figures
│   ├── pipeline.py           inspect_part() : utilisée par l'application ET l'évaluation
│   └── history.py            historique des inspections (SQLite)
├── scripts/                  entraînement, évaluation, analyse des erreurs
├── notebooks/                exploration des données
├── results/bottle/           métriques, figures, analyse des erreurs
├── docs/screenshots/         captures de l'application
├── lancer_demo.bat           lancement de la démo en un double-clic
└── requirements.txt
```

L'application et les scripts d'évaluation utilisent **la même fonction** `inspect_part()` : ce que montre l'application correspond exactement à ce qui a été mesuré.

**Technologies** : Python, NumPy, OpenCV, PyTorch / torchvision, scikit-learn, pandas, Matplotlib, Altair, Streamlit, SQLite.

---

## Équipe et références

Projet réalisé par **Ines Oueslati** et **Zeineb Ouerghi**.

- P. Bergmann, M. Fauser, D. Sattlegger, C. Steger, *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, CVPR 2019.
- T. Defard, A. Setkov, A. Loesch, R. Audigier, *PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection and Localization*, ICPR 2020.
- K. Roth, L. Pemula, J. Zepeda, B. Schölkopf, T. Brox, P. Gehler, *Towards Total Recall in Industrial Anomaly Detection* (PatchCore), CVPR 2022.
- K. He, X. Zhang, S. Ren, J. Sun, *Deep Residual Learning for Image Recognition* (ResNet), CVPR 2016.
