# Hypotheses et predictions

Redigees le 2026-12-07T00:06:57 (avant les phases 2 a 12).

- **QR1** : La derive des statistiques de canal est fortement correlee (|rho| eleve) a la chute d'AUROC et d'AU-PRO selon la severite.
- **QR2** : Sous decalage, l'AUROC baisse peu mais le F1 au seuil source s'effondre (FPR au seuil source >> alpha).
- **QR3** : B2 restaure surtout le ranking (AUROC) ; B3 restaure surtout la calibration (FPR -> alpha) ; B1 aide mais a budget egal le gain est modeste.
- **QR4** : 5 a 20 images cibles suffisent a B2 et B3 ; en dessous de 5 la variance explose ; n=0 : seul B2b (instance) est possible.
- **QR5** : Surcout latence/memoire negligeable pour B2 et B3 ; notable pour B1 uniquement si la banque grossit (ici budget egal).
- **QR6** : B2/B3 echouent (ou aident peu) sur flou, perspective, occlusion : la methode ne corrige que du photometrique.