# Vision Agent

`src/agents/vision_agent.py` transforme les images d'un dossier de sinistre en preuves pour l'EvidenceStore
(`source_type: "image"`), validees contre `contracts/evidence-store.schema.json`.

## Entree / sortie

```python
from src.agents.vision_agent import VisionAgent
result = VisionAgent().analyze("CLM-SYN-001", ["../sample-claim/damage-left-side.svg"], base_dir=Path("data/synthetic-dataset"))
result.evidences   # liste de preuves conformes au schema (une par image)
result.errors      # etats d'erreur observables : [{"code", "source_ref", "detail"}]
result.latency_ms  # duree totale de l'analyse
```

Ligne de commande :

```powershell
python -m src.agents.vision_agent --claim data/sample-claim/claim.json
python -m src.agents.vision_agent --claim data/synthetic-dataset/claims.json --claim-id CLM-SYN-003
```

Poids du modele : `runs/segment/vehide/yolo26s_seg_640/weights/best.pt` par defaut,
ou variable d'environnement `VERICLAIM_VISION_WEIGHTS`, ou option `--weights`.

## Regles

| Situation | `attributes.status` | Erreur (ARCHITECTURE.md) | Confiance | Appel au modele |
| --- | --- | --- | ---: | --- |
| Dommages detectes | `analyzed` | - | meilleure detection | oui |
| Aucune detection au-dessus de 0.29 | `no_damage_detected` | - | 0.5 | oui |
| Fichier absent | `missing` | `invalid_input` | 1.0 | non |
| Format non supporte | `unsupported_format` | `invalid_input` | 1.0 | non |
| Image illisible ou JPEG tronque (decodage complet) | `low_quality` | `low_quality` | 1.0 | non |
| Image trop petite (< 320 px) | `low_quality` | `low_quality` | 1.0 | non |
| Poids absents ou modele non chargeable | `model_unavailable` | `extraction_failed` | 1.0 | non |
| Exception pendant l'inference | `model_error` | `extraction_failed` | 1.0 | - |
| Image SVG synthetique du depot | `synthetic_metadata` | - | 0.6 | non |

- La confiance d'une preuve d'etat (`missing`, `low_quality`...) vaut 1.0 : l'affirmation porte sur un fait
  verifie (le fichier manque), pas sur un dommage.
- **Aucune prediction simulee** : `model_prediction` vaut `true` uniquement pour une sortie du modele.
- **"Aucun dommage detecte" n'est pas une preuve d'absence** : rappel mesure 0.48 (docs/vision_model.md).
  La preuve le dit explicitement et sa confiance est limitee a 0.5.
- `visual_extent` (faible < 1 %, moyenne < 10 %, importante >= 10 % de l'image) mesure la surface des masques,
  pas la gravite reelle ni le cout.
- Le modele ne connait pas la piece du vehicule : la zone touchee doit venir du formulaire ou du devis.

## Seuil de confiance et fusion des detections

- **Seuil 0.29** : valeur qui maximise le F1 boite toutes classes (0.54) sur la validation VehiDE
  (`BoxF1_curve.png` du run `yolo26s_seg_640`). Les classes faciles ont un optimum plus haut (vitre brisee
  vers 0.45) et les classes difficiles plus bas (bosse, rayure, fissure vers 0.2) : un seuil unique est un
  compromis. Ce seuil est choisi sur la validation, qui sert aussi a mesurer : leger biais optimiste.
- **Fusion des chevauchements** : deux detections dont les boites se recouvrent a plus de 70 % (IoU) sont
  considerees comme le meme dommage, quelle que soit leur classe. La plus confiante est gardee ; l'autre
  classe est listee dans `alternatives` et citee dans la phrase de la preuve
  (ex. "dechirure/fissure (0.51, ou perforation 0.26)"). `n_raw_detections` garde le nombre avant fusion et
  `ambiguous_class_regions` compte les zones ou le modele hesite. La surface n'est plus comptee deux fois.

## Images SVG du depot

Les images de `data/sample-claim/` sont des dessins vectoriels. Le modele, entraine sur des photos, n'est pas
adapte : l'agent lit leurs balises `<title>` et `<desc>`, les cite dans la preuve et deduit
`damage_described` (true / false / null) par mots-cles. Ces preuves sont marquees
`method: "svg-metadata"` et `model_prediction: false`.

## Tracabilite

Chaque preuve porte `model_version` (nom du run + 12 premiers caracteres du SHA-256 des poids),
`conf_threshold`, `inference_ms`, la liste des detections (classe, confiance, boite normalisee, aire du masque)
et le nom du fichier source. Les identifiants suivent `ev-image-<nom-du-fichier>` et sont rendus uniques.

## Tests

`python -m pytest tests/test_vision_agent.py -q` : 12 tests, sans VehiDE ni GPU (faux detecteur).
Ils couvrent les detections, l'absence de detection, fichier absent, JPEG tronque, image trop petite,
format non supporte, modele indisponible, plantage du modele, SVG officiels, unicite des identifiants
et fusion des zones detectees sous deux classes.
