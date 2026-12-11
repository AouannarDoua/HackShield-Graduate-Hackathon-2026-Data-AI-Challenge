# Fraud Agent

`src/agents/fraud_agent.py` lit **uniquement l'EvidenceStore** et remplit ses blocs `fraud` et `consistency`
(schema officiel). Il ne lit jamais les pieces brutes. Aucun modele ML n'est utilise : le benchmark
(`notebooks/02_fraud_exploration.ipynb`) montre que les seules variables disponibles dans VeriClaim donnent
une PR-AUC de 0.08 (hasard 0.052).

```powershell
python -m src.agents.fraud_agent tests/fixtures/evidence_store_CLM-SYN-003.json
```

## Contrat d'interface (a respecter par les agents en amont)

L'agent cherche les preuves par **nom de champ dans `attributes`** et cite l'`evidence_id` trouve.
Les identifiants sont libres ; les noms de champs ne le sont pas.

| Champ `attributes` | Type | `source_type` | Produit par |
| --- | --- | --- | --- |
| `incident_date` | date ISO `YYYY-MM-DD` | form | Document Agent |
| `incident_type` | texte (`collision`, `mechanical_failure`...) | form | Document Agent |
| `incident_description` | texte | form | Document Agent |
| `declared_amount_eur` | nombre | form | Document Agent |
| `estimate_amount_eur` | nombre | pdf | Document Agent |
| `estimate_date` | date ISO | pdf | Document Agent |
| `estimate_zone` | texte | pdf | Document Agent |
| `effective_from`, `effective_to`, `deductible_eur` | date ISO, date ISO, nombre | contract | Document Agent / RAG |
| `coverage`, `incident_covered`, `clause` | liste, booleen, texte | contract | RAG contractuel |
| `status`, `damage_described`, `visual_extent`... | voir docs/vision_agent.md | image | Vision Agent |
| `audio_incident_date`, `audio_incident_type`, `audio_amount_eur`, `audio_zone` | date ISO, texte, nombre, texte | audio | Audio Agent |

Exemples complets : `tests/fixtures/evidence_store_CLM-SYN-00X.json`.

Le format du Document Agent (`attributes = {"field": ..., "value": ...}`) est aussi accepte, avec ces
equivalences : `estimated_amount_eur` -> montant declare, `total_amount_eur` -> montant du devis,
`document_date` -> date du devis, `policy_effective_from/to` -> periode, `policy_coverages` -> garanties.
Si `incident_covered` n'est pas fourni, il est deduit de `incident_type` et `policy_coverages`
(collision -> `collision_damage`, C-01 ; panne mecanique -> exclue, C-02) et la deduction est citee dans les signaux.

## Integration dans le pipeline

`src/document_ai/claim_pipeline.py` appelle le Vision Agent sur les images jointes, ajoute ses preuves a
l'EvidenceStore, puis appelle `FraudAgent().apply(store)`, qui remplit les blocs `fraud` et `consistency`.
Le pipeline fusionne ensuite cette coherence avec celle du Document AI (`merge_consistency_results`).
`decide_claim` lit `fraud.risk_level` : `high` -> `fraud_review`, `medium` -> `human_review`, en citant les
preuves des signaux. `tests/test_integration_pipeline.py` verifie les 4 cas de bout en bout et
`tests/test_benchmark_perturbations.py` les 12 perturbations.

## Regles

| Regle | Condition | Poids | Justification |
| --- | --- | ---: | --- |
| R1-DEVIS-AVANT-SINISTRE | `estimate_date` < `incident_date` | 0.50 | Contradiction factuelle forte (C-04) |
| R2-ECART-MONTANT | ecart montant declare / devis > 30 % | 0.30 | Contradiction materielle (C-04) |
| R3-NATURE-INCOHERENTE | panne mecanique declaree, devis de carrosserie | 0.25 | Recit et preuves incompatibles (C-04) |
| R4-SINISTRE-JOUR-SOUSCRIPTION | `incident_date` = `effective_from` | 0.15 | fraud_oracle : 16.4 % de fraude, IC95 % [8.9 ; 28.3] contre 5.99 % |
| R5-AUDIO-CONTRADICTOIRE | date, type ou montant dits dans la declaration audio != formulaire | 0.30 | Contradiction entre pieces (C-04) ; contenu des mots seulement (docs/audio_agent.md) |

- **Score brut** = 1 - produit(1 - poids) : reste dans [0, 1], chaque signal a une contribution lisible.
- **Facteur d'enjeu** : si `incident_covered` = false, score = score brut x 0.12. Dans fraud_oracle, une
  police *Liability* fraude a 0.7 % contre 5.99 % au global (0.7 / 5.99 = 0.12) : sans garantie qui
  indemnise, une incoherence n'est pas escaladee. Les signaux restent visibles.
- **Niveaux** : < 0.30 `low`, 0.30-0.60 `medium`, >= 0.60 `high`.
- **Non evaluable** (`risk_level: unknown`) si la date du sinistre, le montant ou la date du devis manquent
  ou sont illisibles : une piece manquante ne prouve pas la fraude (C-03), le dossier va en revue humaine.
- **Coherence** : `inconsistent` si une regle de contradiction (R1, R2, R3, R5) se declenche ; R4 n'est pas une
  contradiction entre pieces, il compte dans le score sans rendre le dossier `inconsistent` ; `ambiguous` si une piece manque, si une image
  est inexploitable ou si une image ne montre pas le dommage declare (informatif, sans poids : l'image peut
  ne pas cadrer la zone) ; sinon `consistent`. Une periode de garantie depassee est signalee comme question
  de couverture (C-01), pas comme fraude.
- Toute preuve citee doit exister dans l'EvidenceStore (sinon `citation_invalid`) ; la sortie complete est
  validee contre le schema, une sortie invalide leve une exception.

## Resultats sur les 4 cas officiels

| Cas | Signaux | Score brut | Score | Risque | Attendu | Coherence |
| --- | --- | ---: | ---: | --- | --- | --- |
| CLM-SYN-001 | aucun | 0 | 0 | low | low | consistent |
| CLM-SYN-002 | aucun, devis absent | 0 | 0 | unknown | unknown | ambiguous |
| CLM-SYN-003 | R1, R2 | 0.65 | 0.65 | high | high | inconsistent |
| CLM-SYN-004 | R1, R2, R3 | 0.74 | 0.09 | low | low | inconsistent |

Tests : `python -m pytest tests/test_fraud_agent.py -q` (4 cas officiels + 5 perturbations : date modifiee,
date illisible, sinistre le jour de la souscription, image illisible, sortie invalide).

## Limites

- Les poids R1 a R3 sont fixes par jugement metier, pas appris : il n'existe pas de donnees etiquetees au
  format VeriClaim. Seul R4 et le facteur d'enjeu s'appuient sur des mesures (fraud_oracle, US 1994-1996).
- Les seuils ont ete verifies sur les 4 cas de developpement : il faut un jeu perturbe separe pour mesurer
  la generalisation, sans regler les poids dessus.
- Pas d'historique client ni de base de sinistres anterieurs : aucun signal de recidive.
- Un score eleve n'est jamais une preuve de fraude ; la decision finale reste humaine.
