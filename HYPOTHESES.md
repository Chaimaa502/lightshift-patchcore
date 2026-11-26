# Hypotheses et predictions

> **Regle** : ce fichier doit etre rempli et committe **avant** le premier run de la
> phase 2. Ne plus modifier les predictions ensuite ; ajouter seulement des
> observations datees en bas.

Date de redaction : `____-__-__`
Auteur(s) : `____________________`
Commit : `____________________`

---

## Questions de recherche

| # | Hypothese du sujet | Ma prediction (avant experience) | Mesure | Falsification |
|---|---|---|---|---|
| **QR1** | La derive des statistiques de canal est fortement correlee a la chute d'AUROC et d'AU-PRO selon la severite. | | Spearman derive <-> performance, par couche | Si \|rho\| est faible ou non significatif sur toutes les couches |
| **QR2** | Sous decalage, l'AUROC baisse peu mais le F1 au seuil source s'effondre. | | Ecart AUROC / F1 avec seuil source vs seuil oracle | Si F1@source chute autant que l'AUROC, ou si l'oracle chute aussi |
| **QR3** | B2 restaure surtout le ranking ; B3 restaure surtout la calibration ; B1 aide mais gonfle la banque. | | Ablation de chaque brique et combinaisons | Si B2 n'ameliore pas l'AUROC, ou si B3 n'ameliore pas le FPR |
| **QR4** | Quelques images cibles (~5-20) suffisent a B2 et B3 ; en dessous la variance explose. | | Performance vs n in {0,1,5,20,50} | Si la performance est plate ou si n=50 est necessaire |
| **QR5** | Le surcout latence/memoire est negligeable pour B2/B3 et notable pour B1. | | Latence p50/p95, taille de banque, temps de calibration | Si B2/B3 doublent la latence ou la memoire |
| **QR6** | Les methodes echouent sur les decalages non photometriques (flou, perspective) et les anomalies logiques. | | Suite de corruptions etendue, analyse d'echecs | Si B2/B3 restent efficaces hors photometrie |

---

## Predictions quantitatives (optionnel mais recommande)

| Condition | AUROC attendu | F1@source attendu | FPR attendu |
|---|---|---|---|
| Reference (aucun decalage) | | | |
| gamma niveau 2 | | | |
| brightness niveau 4 | | | |
| shading niveau 4 | | | |

---

## Decisions GO/NO-GO

| Jalon | Date | Resultat | Decision |
|---|---|---|---|
| GO/NO-GO 1 : reproduction a +/- 0.01 | | | |
| Pilote : degradation mesurable | | | |
| GO/NO-GO 2 : au moins une brique ameliore | | | |
| GO/NO-GO 3 : reproduction par une equipe paire | | | |

---

## Journal des experiences

| Date | Experience | Commande / config | Observation |
|---|---|---|---|
| | | | |
