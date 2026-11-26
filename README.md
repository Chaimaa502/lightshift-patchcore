# LightShift-PatchCore

Detection d'anomalies industrielles robuste aux changements d'eclairage :
**alignement de statistiques de caracteristiques (B2)** + **recalibration conforme du seuil (B3)**,
avec **banque memoire invariante (B1)** en option.

Sujet complet : `sujet_LightShift_PatchCore.docx` (a placer dans `docs/` si besoin).

---

## 1. Idee en une page

PatchCore compare les patchs d'une image de test a une banque memoire de patchs
d'images normales. Un changement d'eclairage translate et met a l'echelle les
statistiques des caracteristiques intermediaires : les distances gonflent partout,
le score monte globalement et le seuil appris devient faux.

On separe deux problemes :

| Probleme | Mesure | Depend du seuil ? |
|---|---|---|
| **Ranking** : les defauts restent-ils mieux classes ? | AUROC, AP | Non |
| **Calibration** : le seuil reste-t-il valable ? | F1, FPR a seuil fixe | Oui |

Briques :

- **B1 - banque invariante** : images normales + augmentations photometriques,
  a **taille de banque egale**.
- **B2 - alignement** : `adabn` (k images cibles), `instance` (0 image), `coral` (covariance).
- **B3 - seuil conforme** : seuil = ceil((n+1)(1-alpha))-ieme score **croissant** ;
  garantie FPR <= alpha si les images sont echangeables. Il faut n >= 1/alpha - 1
  (n >= 19 pour alpha = 0.05).
- **B4** : adaptateur appris, strictement optionnel, a ne pas commencer avant que
  B2 + B3 soient valides.

---

## 2. Structure

```
lightshift-patchcore/
├── configs/default.yaml       # tous les parametres
├── data/mvtec_ad              # junction vers ../data/raw (non versionne)
├── notebooks/                 # 00..07 : exploration, analyse, figures du rapport
├── results/                   # CSV et figures (non versionne)
├── scripts/
│   ├── reproduce.py           # phase 1 : PatchCore vanilla + GO/NO-GO 1
│   ├── pilot.py               # phase 2 : QR1 / QR2
│   ├── methods.py             # phase 3 : vanilla, B1, B2a/b/c, B3
│   └── ablations.py           # ablations couches / coreset
├── src/lightshift/
│   ├── config.py              # chargement YAML
│   ├── data.py                # MVTec + split train / cal / test
│   ├── shifts.py              # decalages photometriques + B1
│   ├── patchcore.py           # WRN50, coreset, kNN
│   ├── alignment.py           # B2
│   ├── conformal.py           # B3
│   └── metrics.py             # AUROC, AP, F1, FPR, bootstrap
├── tests/                     # tests unitaires (sans MVTec)
├── HYPOTHESES.md              # predictions ecrites AVANT les experiences
└── README.md
```

---

## 3. Installation

```powershell
cd C:\Users\chaim\Documents\PATCH_CORE_PROJECT\lightshift-patchcore
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# CPU (developpement)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# verification
pytest -q
```

Un GPU est conseille pour les experiences completes (Colab / Kaggle gratuit).
Les poids WideResNet-50 se telechargent au premier lancement (internet requis).

---

## 4. Donnees

Le dossier `data/mvtec_ad` est une **junction** vers `..\data\raw`
(les images ne sont donc pas dupliquees et restent hors de git).

Si elle manque :

```powershell
cmd /c mklink /J data\mvtec_ad ..\data\raw
```

Structure attendue :

```
data/mvtec_ad/bottle/train/good/*.png
data/mvtec_ad/bottle/test/{good,broken_large,...}/*.png
data/mvtec_ad/bottle/ground_truth/{defect}/*_mask.png
```

Licence MVTec AD : **non commerciale**. Ne pas publier les images.

---

## 5. Ordre d'execution

### Phase 1 - reproduction (GO/NO-GO 1)

```powershell
# smoke test rapide (resultats NON valides)
python scripts/reproduce.py --categories bottle --coreset 0.01 --max-test 40

# reproduction reelle (tous les tests)
python scripts/reproduce.py --categories bottle carpet hazelnut `
    --coreset 0.01 `
    --ref bottle=1.000 carpet=0.987 hazelnut=1.000
```

Cible : AUROC image a **+/- 0.01** des valeurs de l'article.
Si ce n'est pas le cas, ne pas continuer : verifier normalisation, couches,
redimensionnement, banque.

### Phase 2 - pilote (QR1 / QR2)

```powershell
python scripts/pilot.py --categories bottle carpet hazelnut `
    --coreset 0.01 --max-test 60 --shifts gamma contrast --levels 2 4
```

Sorties : `results/phase2_pilot.csv`, puis resume imprime :
- QR2 : chute AUROC (ranking) vs chute F1 au seuil source (calibration) vs F1 oracle ;
- QR1 : correlation de Spearman entre derive des statistiques et performance.

**Point de decision :** si AUROC / F1 oracle baissent peu mais F1@source s'effondre,
la derive de calibration est confirmee -> continuer avec B2 + B3.
Sinon -> etude diagnostique (option explicitement prevue par le sujet).

### Phase 3 - methodes

```powershell
python scripts/methods.py --categories bottle carpet hazelnut `
    --coreset 0.01 --max-test 60 --shifts gamma contrast --levels 2 4
```

Variantes : `vanilla`, `B1`, `B2a`, `B2b`, `B2c`, `B1+B2a`, chacune avec seuil
source et avec `+B3`. Sortie : `results/phase3_methods.csv`.

### Ablations

```powershell
python scripts/ablations.py --ablation layers --categories bottle carpet `
    --coreset 0.01 --max-test 60 --shifts gamma --levels 2 4

python scripts/ablations.py --ablation coreset --categories bottle carpet `
    --max-test 60 --shifts gamma --levels 2 4
```

---

## 6. Notebooks (presentation et analyse)

Les notebooks sont dans `notebooks/` et se lancent dans l'ordre **00 -> 07**.
Ils lisent les CSV produits par les scripts : ils ne relancent pas les calculs
(`RUN = False` par defaut). Voir `notebooks/README.md`.

```powershell
pip install jupyterlab ipykernel
python -m ipykernel install --user --name lightshift --display-name "Python (lightshift)"
jupyter lab
```

| Notebook | Role |
|---|---|
| `00_environment_check` | versions, GPU, donnees, imports |
| `01_dataset_exploration` | structure MVTec, comptages, defauts, masques |
| `02_data_and_shifts` | split et grille des 5 decalages x 4 niveaux |
| `03_reproduce_vanilla` | GO/NO-GO 1 et comparaison a l'article |
| `04_pilot_qr1_qr2` | decision ranking vs calibration (QR1, QR2) |
| `05_methods` | comparaison B1 / B2a,b,c / B3 |
| `06_ablations` | couches, coreset, courbe en n |
| `07_report_figures` | figures et tableaux finaux |

---

## 7. Regles scientifiques (a ne pas contourner)

1. **Pas de fuite** : `train`, `cal` et `test` sont disjoints. `cal` sert a B2/B3,
   jamais a construire la banque ni a regler un hyperparametre sur le test.
2. **Budget egal** : B1 est compare a taille de banque identique.
3. **Seuil conforme** : `ceil((n+1)(1-alpha))`-ieme score **croissant**.
   Si `n < 1/alpha - 1`, il n'y a plus de garantie.
4. **Predictions avant resultats** : remplir `HYPOTHESES.md` et le committer
   avant le premier run de la phase 2.
5. **Tout rapporter** : toutes les categories, y compris les echecs.
6. **Hyperparametres** : choisis sur des decalages de validation, jamais sur le test.

---

## 8. Ce qui reste a construire

- [ ] AU-PRO officiel avec `mvtec_ad_evaluation/`
- [ ] intervalles de confiance bootstrap dans les tableaux finaux
- [ ] >= 3 graines pour le coreset et B1
- [ ] courbe performance vs n in {0, 1, 5, 20, 50}
- [ ] validation externe MVTec AD 2 (verifier le quota du serveur)
- [ ] API FastAPI : `/predict`, `/calibrate`, `/health`, `/metrics`
- [ ] application web de demonstration
- [ ] Docker, CI, MLflow, guide de reproductibilite
- [ ] B4 (optionnel)
- [ ] rapport ~8 pages + soutenance

---

## 9. Depannage

- **`CUDA out of memory`** : baisser `batch_size` ou `coreset_ratio`.
- **Coreset tres lent sur CPU** : `--coreset 0.01` et `--max-test 40`.
- **`FileNotFoundError` sur une categorie** : verifier la junction `data/mvtec_ad`.
- **`roc_auc_score` avec une seule classe** : `--max-test` a supprime tous les defauts ;
  augmenter la taille ou changer la graine.
