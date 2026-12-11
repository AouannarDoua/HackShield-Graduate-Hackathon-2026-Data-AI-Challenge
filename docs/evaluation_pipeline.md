# Evaluation du pipeline complet

`python -m src.evaluation.benchmark` execute le pipeline complet (Document AI, RAG, Vision Agent,
Fraud Agent, moteur de decision) sur les 4 cas officiels et 12 cas perturbes, puis ecrit :

- `results/benchmark/benchmark.md` et `benchmark.json` : tableau par cas et indicateurs ;
- `results/example-decision.json` : decision complete de CLM-SYN-001 (format de RESULTS_EXPECTATIONS.md).

`tests/test_benchmark_perturbations.py` rejoue les 12 perturbations a chaque `pytest`.

## Protocole

- **Cas officiels** : attendus lus dans `data/synthetic-dataset/expected-results.json`, uniquement pour comparer.
- **Perturbations** : une piece supprimee, illisible ou corrompue, une date ou un montant modifie, une police
  sans garantie collision, un type d'incident hors regles. L'attendu de chaque cas est **ecrit dans le code a
  partir des clauses C-01 a C-05, avant execution** (ex. devis supprime -> revue humaine, C-03).
- **Indicateurs** : exactitude de la decision et du routage, taux de revue, precision des decisions
  automatiques, decisions avec citation invalide, part des citations existantes, latence par dossier
  (moyenne, p95), taux d'erreur par etape, cout API.

## Premiere execution : defauts trouves

Execution sur le code integre (commit `fa811e2`), avant toute correction :

| Cas | Comportement observe | Cause | Correction |
| --- | --- | --- | --- |
| P02 image absente, P04 image corrompue | bonne route, mais **citation invalide** : C-03 citee sans sa preuve `ev-contract-c-03` (le validateur rejette, comme prevu) | la requete RAG ne choisissait "missing evidence" que si un document obligatoire manquait | `claim_pipeline.py` : requete "missing evidence" aussi si une piece est introuvable, illisible ou si la vision echoue |
| P09 type inconnu | **exception** `RuntimeError`, aucun etat exploitable | aucune clause trouvee -> arret du pipeline | `claim_pipeline.py` : repli sur la requete C-03, erreur `extraction_failed` consignee dans le rapport |
| P12 sinistre le jour de la souscription | `undetermined / human_review`, risque affiche `high 0.85` alors que le Fraud Agent donne `low 0.15` | le Fraud Agent marquait le dossier `inconsistent` des qu'une regle se declenchait, y compris R4 (simple indicateur) ; le moteur traite `inconsistent` comme une contradiction materielle | `fraud_agent.py` : seules R1-R3 (contradictions entre pieces) rendent le dossier `inconsistent` ; R4 compte dans le score seulement |

Premiere execution : 16 cas, cas officiels 4/4, perturbations 9/12 corrects (P09 en exception, P12 mal route)
et 2 decisions avec citation invalide (P02, P04). Apres correction : 16/16, 0 exception, 0 citation invalide,
100 % des citations existent dans l'EvidenceStore ou le contrat.

Autre correction : les EvidenceStores contenaient des chemins absolus (avec le nom d'utilisateur Windows) dans
`source_ref` des clauses et `converted_from`. Ils sont maintenant relatifs a la racine du depot.

## Limites

- Les perturbations derivent des 4 cas de developpement, et les corrections ont ete faites apres les avoir
  vues : le score final n'est **pas** une mesure de generalisation. Il faut un jeu de dossiers construit par
  une autre personne pour cela.
- 16 cas : les taux ont une grande incertitude (un cas = 6 points de pourcentage).
- La latence depend de la machine et inclut le chargement des fichiers ; le premier appel YOLO sur une vraie
  photo ajoute un demarrage a froid de quelques secondes (voir docs/vision_model.md).
- Cout : aucun appel a une API payante ; le cout est le calcul local.
