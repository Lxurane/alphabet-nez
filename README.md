# Alphabet au Nez

Dessine l'alphabet (A–Z) et les chiffres (0–9) **avec le bout de ton nez** devant une webcam.
Chaque caractère dessiné est exporté en **PNG**, et l'ensemble devient une **police OTF** utilisable dans n'importe quel logiciel.

Le suivi du visage et des mains est assuré par [MediaPipe](https://developers.google.com/mediapipe) : aucun capteur ni matériel spécial n'est nécessaire, une simple webcam suffit.

<p>
  <img src="Sortie_Images/1_A.png" width="80" alt="A">
  <img src="Sortie_Images/1_B.png" width="80" alt="B">
  <img src="Sortie_Images/1_C.png" width="80" alt="C">
  <img src="Sortie_Images/1_1.png" width="80" alt="1">
  <img src="Sortie_Images/1_2.png" width="80" alt="2">
  <img src="Sortie_Images/1_3.png" width="80" alt="3">
</p>

---

## Comment ça marche

| Geste | Action |
|---|---|
| 👃 Bouger la tête | Le nez dessine en continu sur la toile |
| 👍 Pouce **dans le cadre central** | Lève le pinceau : tu déplaces le curseur sans écrire |
| 👍 Pouce vers le haut **sur le côté** (maintenu ~1 s) | Valide la lettre et passe à la suivante |
| 👎 Pouce vers le bas **sur le côté** | Efface la lettre en cours (toile vide : revient à la lettre précédente) |
| 🙌 Deux mains levées, doigts collés (maintenu ~1,5 s) | Valide l'alphabet complet et lance l'export |

Déroulement :

1. Place ton nez au centre de la caméra et lève le pouce : cette position devient le centre de la toile.
2. Dessine les 36 caractères les uns après les autres (A → Z puis 0 → 9). Une pause de 1,5 s après chaque validation te laisse le temps de te replacer.
3. Un récapitulatif de tous les caractères s'affiche : lève les deux mains, doigts collés, pour exporter.

### Raccourcis clavier (secours)

| Touche | Action |
|---|---|
| `Espace` | Valider la lettre |
| `Retour arrière` | Effacer / revenir en arrière |
| `Entrée` | Validation finale |
| `C` | Recentrer le nez |
| `F` | Plein écran |
| `Échap` | Quitter |

---

## Fichiers produits

| Dossier | Contenu |
|---|---|
| `Sortie_Images/` | Un PNG par caractère, 1024 × 1024 px, trait noir sur fond transparent : `1_A.png`, `1_B.png`… `1_9.png` |
| `Sortie_Font/` | La police complète : `1_Font.otf` |

Les sessions ne s'écrasent jamais : si `1_A.png` existe déjà, la session suivante produit `2_A.png`, `3_A.png`… ; de même pour `2_Font.otf`, `3_Font.otf`…

La police s'installe sous le nom **« Alphabet Nez N »**. Les minuscules reprennent les mêmes formes que les majuscules.

---

## Installation

Prérequis : **Python 3.10 à 3.12** et une webcam.

```bash
pip install mediapipe==0.10.21 opencv-python numpy pillow fonttools shapely
```

## Lancement

Double-clique sur `Lancer_Alphabet_Nez.bat`, ou :

```bash
python alphabet_nez.py
```

> ⚠️ La webcam ne peut être utilisée que par un seul programme à la fois : ferme TouchDesigner, Teams, OBS… avant de lancer le script.

---

## Réglages

Tous les réglages sont en haut de `alphabet_nez.py` :

| Variable | Rôle | Défaut |
|---|---|---|
| `BASE_DIR` | Dossier où sont créés `Sortie_Images` et `Sortie_Font` (chemin à adapter à ton PC) | chemin absolu |
| `CAMERA_INDEX` | Numéro de la webcam (0, 1, 2…) | `0` |
| `GAIN` | Amplitude du mouvement du nez (plus haut = moins besoin de bouger la tête) | `3.0` |
| `SMOOTHING` | Lissage du trait (plus bas = plus lisse, plus haut = plus réactif) | `0.45` |
| `STROKE_WIDTH` | Épaisseur du trait (sur 1000) | `50` |
| `HOLD_CONFIRM` | Durée du pouce maintenu pour valider (s) | `0.8` |
| `HOLD_FINAL` | Durée des deux mains maintenues pour l'export (s) | `1.5` |
| `COOLDOWN` | Pause sans dessin après une validation (s) | `1.5` |
| `PEN_UP_ZONE` | Cadre central où le pouce lève le pinceau (gauche, droite, haut, bas, en fraction de l'image) | `(0.30, 0.70, 0.15, 0.85)` |
| `FINGERS_TOGETHER` | Tolérance « doigts collés » pour le geste final (augmenter si le geste n'est pas reconnu) | `0.38` |

---

## Version TouchDesigner

Le dossier `scripts/` contient `alphabet_core.py`, une version du même programme qui tourne **à l'intérieur de TouchDesigner** (2023+) :

- `Video Device In TOP` → `Flip` → `Fit` : image de la caméra ;
- un thread Python exécute MediaPipe sans bloquer TouchDesigner ;
- un `Script TOP` dessine la toile et les textes par-dessus la caméra ;
- un `Execute DAT` appelle `tick()` à chaque image, un `Keyboard In DAT` gère les raccourcis.

Les bibliothèques (`mediapipe`, `fonttools`, `shapely`, `matplotlib`) doivent être installées pour le Python 3.11 de TouchDesigner, dans un dossier indiqué par la variable `LIBS` en haut du script :

```bash
pip install --target <dossier_LIBS> --python-version 3.11 --only-binary=:all: --platform win_amd64 --no-deps mediapipe==0.10.21 "protobuf>=4.25.3,<5" absl-py attrs flatbuffers fonttools shapely "matplotlib<3.10" contourpy cycler kiwisolver pillow pyparsing packaging python-dateutil six
```

> Le geste « pouce au centre = lever le pinceau » n'existe pour l'instant que dans la version Python autonome.

---

## Technique

- **Suivi** : MediaPipe Face Mesh (point 1 = bout du nez) et MediaPipe Hands (21 points par main).
- **Gestes** : calculés à partir des positions des articulations (doigts repliés, pouce au-dessus ou en dessous des jointures, écart entre les bouts des doigts).
- **PNG** : traits tracés avec OpenCV en anti-crénelage, sur un canal alpha.
- **Police** : chaque trait est épaissi en contour avec Shapely (extrémités et jointures arrondies), les contours sont fusionnés puis écrits en CFF avec fontTools.

## Structure

```
.
├── alphabet_nez.py          # programme principal (Python autonome)
├── Lancer_Alphabet_Nez.bat  # lanceur Windows
├── scripts/
│   └── alphabet_core.py     # version TouchDesigner
├── Sortie_Images/           # PNG exportés
└── Sortie_Font/             # polices OTF exportées
```
