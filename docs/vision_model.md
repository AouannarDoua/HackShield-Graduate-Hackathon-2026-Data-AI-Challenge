# Modele de vision - detection et segmentation des dommages (VehiDE)

## Donnees

- Source : VehiDE (Kaggle, licence Apache 2.0 indiquee sur la page), telecharge localement, jamais commite.
- Exploration : `notebooks/01_vehide_exploration.ipynb`.
- Conversion VIA -> YOLO : `python -m src.vision.via_to_yolo` (rapport : `data/vehide/yolo/conversion_report.json`).
- Apres nettoyage : 11 369 images / 29 590 polygones (train), 2 272 images / 5 931 polygones (val).
- 7 classes : `tray_son` rayure peinture, `mop_lom` bosse, `rach` dechirure/fissure, `mat_bo_phan` piece manquante,
  `be_den` feu/phare casse, `thung` perforation, `vo_kinh` vitre brisee.
- **16 JPEG tronques** (14 en train : 11 369 images converties, 11 355 utilisees ; 2 en validation :
  2 272 -> 2 270), ignores par Ultralytics. D'autres images declenchent `Corrupt JPEG data` mais restent
  lisibles. `PIL.Image.verify()` ne les detecte pas (le notebook concluait a tort "0 image corrompue") :
  seul un decodage complet le fait, ce que fait le Vision Agent.

## Entrainement

| Parametre | Valeur |
| --- | --- |
| Modele | YOLO26s-seg (Ultralytics 8.4.231, licence AGPL-3.0), pre-entraine COCO |
| Resolution | 640 px |
| Epoques | 35 (patience 10, arret anticipe non declenche) |
| Batch | 24 |
| Graine | 42 |
| Materiel | NVIDIA RTX A3000 Laptop 12 Go, CUDA 13.0, torch 2.14.1 |
| Duree | 5,16 h (ralentissements en fin d'entrainement, probablement thermiques ou dus a l'usage du PC) |
| Memoire GPU | environ 9 Go |

Commande (depuis la racine du depot) :

```powershell
yolo segment train data=data/vehide/yolo/vehide-seg.yaml model=yolo26s-seg.pt imgsz=640 epochs=35 patience=10 batch=24 workers=8 device=0 seed=42 project=vehide name=yolo26s_seg_640
```

Poids obtenus : `runs/segment/vehide/yolo26s_seg_640/weights/best.pt` (23,3 Mo, non commite).

## Resultats sur la validation VehiDE (2 270 images lues, 5 926 instances)

| Classe | Box P | Box R | Box mAP50 | Box mAP50-95 | Mask mAP50 | Mask mAP50-95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **toutes** | 0.633 | 0.483 | **0.513** | **0.329** | **0.485** | **0.276** |
| vo_kinh (vitre brisee) | 0.824 | 0.787 | 0.817 | 0.617 | 0.777 | 0.532 |
| mat_bo_phan (piece manquante) | 0.707 | 0.635 | 0.684 | 0.506 | 0.672 | 0.458 |
| be_den (feu/phare casse) | 0.733 | 0.536 | 0.584 | 0.326 | 0.512 | 0.253 |
| thung (perforation) | 0.585 | 0.500 | 0.510 | 0.310 | 0.518 | 0.288 |
| rach (dechirure/fissure) | 0.524 | 0.328 | 0.358 | 0.208 | 0.333 | 0.155 |
| tray_son (rayure peinture) | 0.526 | 0.324 | 0.344 | 0.193 | 0.299 | 0.120 |
| mop_lom (bosse) | 0.532 | 0.273 | 0.297 | 0.143 | 0.282 | 0.125 |

Courbe : le mAP50 boite passe de 0.488 (epoque 25) a 0.513 (epoque 35) ; le gain marginal devient faible.

## Experience : reprise a 1024 px

Hypothese : une resolution plus haute aide les petits dommages (rayures, fissures, perforations).
Reprise de 10 epoques a 1024 px depuis `best.pt` (640), batch 8, graine 42, duree 5,1 h.

| Modele | Box mAP50 | Box mAP50-95 | Mask mAP50 | Mask mAP50-95 |
| --- | ---: | ---: | ---: | ---: |
| **yolo26s_seg_640** (35 epoques) | **0.513** | **0.329** | **0.485** | **0.276** |
| yolo26s_seg_1024_ft (35 + 10 epoques, val a 1024 px) | 0.508 | 0.312 | 0.485 | 0.269 |

- Au changement de resolution, le mAP50 boite chute a 0.441 (epoque 1) puis remonte jusqu'a 0.508
  (epoque 10) : la courbe monte encore, mais 10 epoques ne suffisent pas a depasser le modele 640.
- Les deux runs se distinguent aussi par le nombre total d'epoques (45 contre 35) : la comparaison
  ne mesure pas l'effet de la resolution seule.
- **Decision : on garde le modele 640.** Precision equivalente, inference environ 2,5 fois moins
  couteuse (2,56 fois plus de pixels a 1024). Un entrainement long a 1024 reste une piste non testee.

## Experience : modele plus grand (YOLO26m-seg)

Hypothese : un modele plus grand (version m, plus de parametres que la version s) apprend mieux les
dommages fins. Entrainement a 640 px, batch 12, graine 42, depuis les poids COCO `yolo26m-seg.pt`.

| Modele | Epoques | Duree | Box mAP50 | Box mAP50-95 | Mask mAP50 | Mask mAP50-95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **yolo26s_seg_640** (retenu) | 35 | 5,2 h | **0.513** | **0.329** | **0.485** | **0.276** |
| yolo26m_seg_640 | 8 | 5,2 h | 0.435 | 0.264 | 0.408 | 0.220 |
| yolo26m_seg_640_ft (reprise depuis `last.pt`, arretee a 15 / 25) | 8 + 15 | 7,7 h | 0.473 | 0.292 | 0.446 | 0.243 |

- Le premier run etait limite a 6,5 h (`time=6.5`) : Ultralytics a reduit le nombre d'epoques prevu, et le PC
  a ralenti (mise en veille, temperature). La reprise a ete arretee manuellement a l'epoque 15 sur 25.
- Apres 23 epoques au total, le modele m reste sous le modele s a 35 epoques (box mAP50 0.473 contre 0.513).
  La courbe monte encore : la comparaison ne prouve pas que m serait moins bon avec un entrainement complet.
- La reprise redemarre un calendrier de taux d'apprentissage (echauffement compris) : ce n'est pas l'equivalent
  d'un entrainement continu de 23 epoques.
- **Decision : on garde yolo26s_seg_640.** Meilleure precision mesuree, inference plus rapide, et le temps
  restant ne permettait pas un entrainement complet du modele m.

## Courbes du modele retenu

Graphiques produits par Ultralytics sur la validation VehiDE (aucune photo du dataset) :

| Courbes d'entrainement | Matrice de confusion normalisee |
| --- | --- |
| ![Courbes d'entrainement](figures/yolo26s_seg_640_results.png) | ![Matrice de confusion](figures/yolo26s_seg_640_confusion_matrix_normalized.png) |

![Courbe F1 selon le seuil (boites)](figures/yolo26s_seg_640_BoxF1_curve.png)

La courbe F1 donne le seuil du Vision Agent : F1 maximal 0.54 a une confiance de 0.29 (docs/vision_agent.md).

## Evaluation reproductible et latence

`python -m src.vision.evaluate` relance la validation et ecrit `results/vision/metrics_yolo26s_seg_640.json`
et `results/vision/latency_yolo26s_seg_640.json` (fichiers JSON sans image).

- Metriques relancees : box mAP50 0.512 / mAP50-95 0.329, mask mAP50 0.484 / mAP50-95 0.275
  (ecart de 0.001 avec la fin d'entrainement, du a un batch de validation different).
- Latence du Vision Agent complet (lecture + decodage complet + inference + preuve), 100 photos de validation
  tirees au hasard (graine 42), batch 1, RTX A3000 Laptop : **moyenne 30 ms, p50 30 ms, p95 45 ms, max 52 ms**.
  Modele seul : moyenne 23 ms, p95 33 ms.
- Demarrage a froid : 5,1 s au premier appel d'un processus neuf (chargement des poids et initialisation
  CUDA). Le script mesure 0,2 s car CUDA est deja initialise par la validation qui precede.
- Sur ces 100 photos, toutes annotees avec au moins un dommage, **8 n'ont aucune detection** au seuil 0.25 (seuil par defaut d'Ultralytics, mesure faite avant le choix de 0.29) :
  taux d'images avec au moins une detection de 92 %. Ces 8 cas sont des faux negatifs au niveau image,
  ce qui confirme que "aucun dommage detecte" ne doit pas etre lu comme une absence de dommage.

## Lecture des resultats

- Les dommages grands et visuellement nets (vitre brisee, piece manquante) sont bien reconnus.
- Les dommages fins ou peu contrastes (rayure, bosse, fissure) sont les plus difficiles. Ils sont aussi
  les plus petits (35 % des rayures font moins de 32x32 px a 640) et une bosse se voit surtout par
  les reflets, pas par un contour net.
- Le rappel global (0.48) est plus faible que la precision (0.63) : le modele manque plus de dommages
  qu'il n'en invente. Consequence pour l'agent : **l'absence de detection ne prouve pas l'absence de dommage**.

## Limites

- Pas de jeu de test separe : `best.pt` est choisi sur la validation VehiDE, qui sert aussi a mesurer.
  Le biais est faible ici (meilleure epoque = derniere epoque) mais doit etre mentionne.
- Bruit d'annotation observe (ex. un polygone `vo_kinh` sur une plaque d'immatriculation).
- Aucune annotation de piece du vehicule : la piece touchee ne vient pas de ce modele.
- Images d'un seul contexte (garages vietnamiens, photos smartphone) : generalisation non mesuree.
- La vitesse d'inference affichee pendant l'entraînement (20 ms/image) a ete mesuree sous charge ;
  la latence est a remesurer seule, batch 1.
- Les images de demonstration du depot sont des SVG dessines : le modele n'est pas concu pour elles.
