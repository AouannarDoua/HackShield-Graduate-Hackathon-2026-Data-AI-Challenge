# Benchmark du pipeline VeriClaim

Machine : Windows-11-10.0.26300-SP0 | Python 3.12.10 | 2026-12-11 10:36

| Indicateur | Valeur |
| --- | ---: |
| n_cases | 16 |
| accuracy_official | 1.0 |
| accuracy_perturbations | 1.0 |
| decision_accuracy | 1.0 |
| route_accuracy | 1.0 |
| review_rate | 0.625 |
| automatic_precision | 1.0 |
| decisions_with_invalid_citations | 0 |
| citations_existing_rate | 1.0 |
| n_exceptions | 0 |
| latence moyenne / p95 / max (ms) | 15.0 / 33.7 / 79.2 |
| cout API externe par dossier | 0.0 EUR |

| Cas | Regle attendue | Attendu | Obtenu | Fraude | OK |
| --- | --- | --- | --- | --- | :-: |
| CLM-SYN-001 | expected-results.json | covered / automatic | covered / automatic | low 0.0 | ✅ |
| CLM-SYN-002 | expected-results.json | undetermined / human_review | undetermined / human_review | unknown None | ✅ |
| CLM-SYN-003 | expected-results.json | undetermined / fraud_review | undetermined / fraud_review | high 0.65 | ✅ |
| CLM-SYN-004 | expected-results.json | not_covered / automatic | not_covered / automatic | low 0.0885 | ✅ |
| P01-001-sans-devis | C-03 : piece justificative manquante -> revue humaine | undetermined / human_review | undetermined / human_review | unknown None | ✅ |
| P02-001-image-absente | C-03 : piece referencee introuvable -> revue humaine | undetermined / human_review | undetermined / human_review | unknown None | ✅ |
| P03-001-devis-illisible | C-03 : piece illisible -> revue humaine | undetermined / human_review | undetermined / human_review | unknown None | ✅ |
| P04-001-image-corrompue | C-03 : image inexploitable -> revue humaine | undetermined / human_review | undetermined / human_review | unknown None | ✅ |
| P05-001-devis-avant-sinistre | C-04 : devis anterieur au sinistre -> revue (pas de decision automatique) | undetermined / fraud_review|human_review | undetermined / human_review | medium 0.5 | ✅ |
| P06-001-montant-gonfle | C-04 : ecart montant declare / devis -> revue | undetermined / fraud_review|human_review | undetermined / human_review | medium 0.3 | ✅ |
| P07-001-hors-periode | C-01 : sinistre hors periode de validite -> non couvert | not_covered / automatic | not_covered / automatic | low 0.05 | ✅ |
| P08-001-police-sans-collision | C-01 : garantie collision absente de la police -> non couvert | not_covered / automatic | not_covered / automatic | low 0.05 | ✅ |
| P09-001-type-inconnu | Type d'incident hors regles -> revue humaine | undetermined / human_review | undetermined / human_review | unknown None | ✅ |
| P10-003-sans-devis | C-03 prime : sans devis, contradiction non evaluable | undetermined / human_review | undetermined / human_review | unknown None | ✅ |
| P11-004-sans-devis | C-02 : exclusion panne mecanique, independante du devis | not_covered / automatic | not_covered / automatic | low 0.0 | ✅ |
| P12-001-jour-souscription | C-01 : dans la periode ; signal faible seul -> pas d'escalade | covered / automatic | covered / automatic | low 0.15 | ✅ |

Les attendus des perturbations sont fixes dans `src/evaluation/benchmark.py` a partir des clauses,
avant execution. Ils derivent des 4 cas de developpement : ils mesurent la robustesse, pas la
generalisation a de vrais dossiers.
