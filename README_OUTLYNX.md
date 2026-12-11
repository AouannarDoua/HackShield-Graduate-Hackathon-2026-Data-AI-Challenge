# VeriClaim - equipe OUTLYNX

Prototype de tri et d'arbitrage de sinistres automobiles (AXA HackShield Graduate Hackathon 2026, Data & AI).
Un dossier (formulaire, devis, photos) est transforme en **EvidenceStore** structure, puis en decision
`covered` / `not_covered` / `undetermined`, routage `automatic` / `human_review` / `fraud_review`,
score de risque de fraude explicable et citations verifiees (preuves `ev-*` et clauses `C-XX`).
Un generateur deterministe produit egalement un projet de courrier adapte a la decision et au routage,
previsualisable et telechargeable au format TXT apres validation humaine.

> Prototype de recherche sur donnees synthetiques. Aucune decision d'assurance reelle, aucune donnee personnelle.
> Un score de fraude n'est jamais une preuve de fraude : il oriente vers un humain.

Le kit du hackathon reste disponible : [BRIEF.md](BRIEF.md), [ARCHITECTURE.md](ARCHITECTURE.md),
[DATASETS.md](DATASETS.md), [EVALUATION.md](EVALUATION.md), [SUBMISSION.md](SUBMISSION.md),
[RESULTS_EXPECTATIONS.md](RESULTS_EXPECTATIONS.md).

## Resultats en bref

| Mesure | Resultat | Detail |
| --- | --- | --- |
| 4 cas officiels (`data/synthetic-dataset`) | **4/4** decision, routage, risque et citations attendus | `python src/document_ai/claim_pipeline.py` |
| 12 cas perturbes (piece absente, illisible, corrompue, date ou montant modifie...) | **12/12**, 0 exception | [docs/evaluation_pipeline.md](docs/evaluation_pipeline.md) |
| Decisions avec citation invalide | **0** ; 100 % des citations existent dans l'EvidenceStore ou le contrat | validateur a 3 niveaux |
| Arbitre aveugle | decisions identiques avec les pieces brutes rendues illisibles | `tests/test_blind_arbiter.py` |
| Vision (YOLO26s-seg, validation VehiDE) | box mAP50 **0.513**, mask mAP50 **0.485**, P 0.63, R 0.48 | [docs/vision_model.md](docs/vision_model.md) |
| Latence par dossier (pipeline complet, 16 cas) | moyenne 15 ms, p95 34 ms (CPU, images SVG) | `results/benchmark/benchmark.md` |
| Latence Vision Agent sur photo reelle | moyenne 30 ms, p95 45 ms (RTX A3000) ; demarrage a froid 5,1 s | `results/vision/latency_*.json` |
| Cout | 0 EUR par dossier : aucune API payante, tout tourne en local | |
| Audio Agent (Whisper small local, 3 declarations fictives) | WER 0,0 ; faits extraits 12/12 ; 2,3 s par clip sur CPU (voix de synthese claire, non representatif d'appels reels) | [docs/audio_agent.md](docs/audio_agent.md) |
| Projet de lettre | 3 modeles deterministes (prise en charge, non-couverture, examen complementaire), en brouillon TXT | `src/document_ai/letter_generator.py` ; aucun envoi automatique |
| Tests automatises | 127 tests (`pytest`) | |

Limite principale : les 16 cas derivent des 4 cas de developpement. Ils mesurent la robustesse aux pannes et
aux contradictions, **pas la generalisation** a de vrais dossiers (voir [Limites](#limites)).

## Installation (Windows, PowerShell, Python 3.12)

```powershell
git clone https://github.com/AouannarDoua/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge.git
cd HackShield-Graduate-Hackathon-2026-Data-AI-Challenge
git checkout BRANCH_OUTLYNX
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

`requirements.txt` installe PyTorch avec CUDA 13.0. Sans GPU NVIDIA, tout fonctionne aussi sur CPU (l'inference
YOLO est seulement plus lente).

### Poids du modele de vision (facultatif pour les 4 cas)

Les images des cas synthetiques sont des dessins SVG : le Vision Agent lit leurs metadonnees et n'a pas besoin du
modele. Les poids servent a analyser de **vraies photos**. Ils sont publies dans la Release
[v1.0-vision-weights](https://github.com/AouannarDoua/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge/releases/tag/v1.0-vision-weights)
(22 Mo, SHA-256 `D222564798900502ABF6B084DE4B7AB03143BE83EC4F13B7C208FE38A1A90A75`) :

```powershell
New-Item -ItemType Directory -Force runs\segment\vehide\yolo26s_seg_640\weights
Invoke-WebRequest -Uri https://github.com/AouannarDoua/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge/releases/download/v1.0-vision-weights/vericlaim-yolo26s-seg-640.pt -OutFile runs\segment\vehide\yolo26s_seg_640\weights\best.pt
(Get-FileHash runs\segment\vehide\yolo26s_seg_640\weights\best.pt -Algorithm SHA256).Hash
```

Autre emplacement possible : variable d'environnement `VERICLAIM_VISION_WEIGHTS` ou option `--weights`.
Si les poids manquent, l'agent ne plante pas : il ecrit une preuve `model_unavailable` et le dossier part en revue.

## Lancer

```powershell
# 1. Les 4 cas officiels : EvidenceStores, decisions et comparaison aux attendus
python src/document_ai/claim_pipeline.py
#    -> results/evidence-stores/*.json, results/decisions/*.json, "ALL CLAIMS MATCH EXPECTED RESULTS."

# 2. Benchmark : 4 cas officiels + 12 perturbations, metriques et latence
python -m src.evaluation.benchmark
#    -> results/benchmark/benchmark.md, benchmark.json, results/example-decision.json

# 3. Tests automatises
python -m pytest -q

# 4. Interface de demonstration (navigateur, http://localhost:8501)
streamlit run app/streamlit_app.py

# 5. Audio : generer les declarations fictives (Windows) puis evaluer la transcription
python -m src.audio.generate_synthetic_audio
python -m src.evaluation.audio_eval

# 6. Agents seuls
python -m src.agents.vision_agent --claim data/synthetic-dataset/claims.json --claim-id CLM-SYN-001
python -m src.agents.fraud_agent tests/fixtures/evidence_store_CLM-SYN-003.json
python -m src.vision.evaluate          # re-evaluation YOLO (necessite VehiDE en local)
```

L'interface Streamlit propose trois vues : `Dossiers (pipeline complet)`, `Photo (Vision Agent)` et
`Audio (Audio Agent)`. Dans la vue Dossiers, l'onglet `Projet de lettre` genere un brouillon a partir
de la decision structuree, permet de le previsualiser et de le telecharger en TXT. Le document porte
explicitement la mention de validation humaine et n'est jamais envoye automatiquement.

Options du RAG (desactivees par defaut, modeles telecharges depuis Hugging Face a la premiere utilisation) :
`RAG_ENABLE_DENSE=true` (encodage dense), `RAG_ENABLE_RERANKER=true` (reordonnanceur),
`RAG_ENABLE_NLI=true` (verification semantique des citations, `facebook/bart-large-mnli`).
L'OCR des PDF scannes utilise Tesseract s'il est installe sur la machine.

## Architecture

```text
claim.json + pieces jointes
        |
  Validation (pieces presentes, lisibles, format)  -- erreurs : invalid_input, low_quality, extraction_failed
        |
  Orchestrateur deterministe (code Python, src/document_ai/claim_pipeline.py)
        |-- Formulaire          -> form_extractor              (preuves ev-form-*)
        |-- Devis PDF / OCR      -> text_extractor, information_extractor (ev-document-*)
        |-- Photos              -> Vision Agent, YOLO26s-seg  (ev-image-*)
        |-- Declaration audio   -> Audio Agent, Whisper       (ev-audio-*)
        |-- Police              -> policy_extractor           (ev-policy-*)
        v
  EvidenceStore  (contracts/evidence-store.schema.json, valide a chaque etape)
        |
        |-- RAG contractuel : BM25 (+ dense / reranker en option), relations entre clauses -> ev-contract-c-xx
        |-- Fraud Agent : regles explicables R1-R4, score, signaux cites      -> blocs fraud / consistency
        |-- Auditeur de coherence : Document AI + Fraud Agent fusionnes
        v
  Arbitre (decision_engine.decide_claim) : lit UNIQUEMENT l'EvidenceStore
        |
  Validateur de citations a 3 niveaux (reference, provenance, contenu ; NLI en option)
        |-- citation invalide -> decision rejetee, revue humaine, erreur visible
        v
  Decision JSON : decision, route, fraud_score, signaux, citations, confiance, explication
        |
  Generateur deterministe de courrier (selon decision et routage)
        |
  Brouillon TXT : previsualisation et telechargement ; validation humaine obligatoire
```

| Composant | Partie deterministe / probabiliste | Documentation |
| --- | --- | --- |
| Orchestrateur, validation, regles de decision | deterministe | `src/document_ai/claim_pipeline.py`, `decision_engine.py` |
| Extraction formulaire et devis | deterministe (OCR probabiliste si PDF scanne) | `src/document_ai/` |
| Vision Agent | **probabiliste** (YOLO), seuil 0.29, etats d'erreur explicites | [docs/vision_agent.md](docs/vision_agent.md) |
| RAG contractuel | BM25 deterministe ; dense, reranker et NLI probabilistes (option) | `src/document_ai/contract_rag*.py` |
| Audio Agent | **probabiliste** (Whisper) pour la transcription ; extraction des faits par regles ; jamais le ton ni l'emotion | [docs/audio_agent.md](docs/audio_agent.md) |
| Fraud Agent | deterministe : regles ponderees, pas de modele ML (justifie par benchmark) | [docs/fraud_agent.md](docs/fraud_agent.md) |
| Validateur de citations | deterministe, rejette toute citation absente | `src/document_ai/citation_validator.py` |
| Generateur de lettres | deterministe : trois modeles de brouillon selon la decision et le routage | `src/document_ai/letter_generator.py` |

### Cas obligatoirement transmis a un humain

- piece manquante, illisible, corrompue ou image inexploitable (C-03) ;
- contradiction entre pieces : devis anterieur au sinistre, ecart de montant > 30 %, nature incoherente, declaration audio contraire au formulaire (C-04) ;
- risque de fraude `medium` (revue humaine) ou `high` (revue fraude) ;
- type d'incident hors des regles du contrat ;
- toute decision dont une citation est invalide.

## Modalites et choix techniques

**Images - YOLO26s-seg fine-tune sur VehiDE** (13 945 photos, 7 classes de dommages). Nettoyage : 304 miniatures
exclues (dont 65 fuites train/val), coordonnees ramenees dans l'image, 16 JPEG tronques identifies. Entrainement
35 epoques a 640 px. Deux alternatives testees et **non retenues** : reprise a 1024 px (mAP50 0.508) et YOLO26m-seg
(mAP50 0.473 apres 23 epoques). Le modele ne connait pas la piece du vehicule et l'absence de detection n'est pas
une preuve d'absence de dommage (rappel 0.48). Exploration : `notebooks/01_vehide_exploration.ipynb`.

**Fraude - regles explicables plutot que ML.** Benchmark sur le jeu public *Vehicle Insurance Claim Fraud Detection*
(15 420 sinistres, split temporel 1994/1995/1996, variables sensibles exclues) : avec toutes les variables, le
gradient boosting atteint une PR-AUC de 0.155 (hasard 0.052) mais signale a tort 30 % des dossiers honnetes ; avec
les seules variables disponibles dans VeriClaim, la PR-AUC tombe a 0.08. D'ou un moteur de regles cite et
documente ; seuls la regle R4 et le facteur d'enjeu s'appuient sur des taux mesures. Exploration :
`notebooks/02_fraud_exploration.ipynb`.

**Documents et contrat.** Extraction du formulaire JSON et du devis (PDF, OCR si scanne), conversion TXT -> PDF
verifiee, recherche hybride des clauses avec gestion des renvois et avenants, validation des citations a trois
niveaux qui echoue en mode ferme.

## Gestion des erreurs

| Situation | Comportement |
| --- | --- |
| Piece jointe absente | preuve d'etat `missing`, `invalid_input`, revue humaine (C-03) |
| Image illisible, JPEG tronque, trop petite | `low_quality`, revue humaine |
| Poids YOLO absents ou plantage du modele | `model_unavailable` / `model_error`, revue humaine, pipeline poursuivi |
| PDF illisible ou conversion non verifiee | erreur consignee dans `processing_errors`, revue humaine (C-03) |
| Aucune clause trouvee | repli sur C-03, erreur consignee dans le rapport |
| Citation inexistante | decision rejetee (`citations_valid: false`), confiance 0, revue humaine |
| Sortie non conforme au schema | exception explicite (validation JSON Schema) |

## Structure du depot

```text
src/agents/        Vision Agent, Audio Agent, Fraud Agent
src/audio/         generation des declarations audio fictives (synthese vocale)
src/vision/        conversion VehiDE -> YOLO, evaluation du modele
src/document_ai/   extraction, RAG contractuel, validateurs, orchestrateur, moteur de decision, generateur de lettres
src/evaluation/    benchmark du pipeline complet (cas officiels + perturbations)
app/               interface Streamlit : dossiers, photo, audio et projet de lettre
tests/             127 tests (agents, RAG, validateurs, integration, perturbations, arbitre aveugle)
notebooks/         exploration VehiDE et benchmark fraude (sorties sans photo)
docs/              choix techniques, resultats et limites par composant
results/           decisions, EvidenceStores, benchmark, metriques vision (JSON, sans image)
contracts/         schema officiel de l'EvidenceStore
```

## Donnees, modeles et licences

| Ressource | Usage | Licence |
| --- | --- | --- |
| `data/synthetic-dataset`, `data/sample-claim` | cas de demonstration et de test | fournis par le kit |
| VehiDE (Kaggle) | entrainement et validation du modele de vision | Apache 2.0 (indiquee sur la page) |
| Vehicle Insurance Claim Fraud Detection (Kaggle) | benchmark fraude, calibrage de R4 | CC0 (indiquee sur la page) |
| Ultralytics YOLO26 | detection et segmentation | AGPL-3.0 |
| Whisper (OpenAI) via faster-whisper | transcription des declarations audio | MIT |
| `data/synthetic-audio` | declarations fictives en voix de synthese Windows | generees par l'equipe |

Les datasets ne sont **jamais** dans le depot (`.gitignore`) : chacun les telecharge localement
(`data/vehide/README.md`). Les photos VehiDE contiennent des plaques reelles : aucune image n'est commitee et les
sorties du notebook VehiDE sont effacees. Aucune cle API n'est utilisee.

## Limites

- **Pas de jeu de test independant** : les 4 cas officiels ont servi au developpement et les 12 perturbations en
  derivent. Il faudrait un jeu de dossiers construit par une autre personne et jamais vu pendant le developpement.
- 16 cas : un cas represente 6 points de pourcentage ; les taux ont une grande incertitude.
- Le modele de vision n'est mesure que sur VehiDE (garages vietnamiens, photos smartphone) ; il n'est pas adapte
  aux images SVG du kit, analysees par leurs metadonnees (`model_prediction: false`).
- Les poids des regles de fraude R1 a R3 sont fixes par jugement metier, sans donnees etiquetees au format VeriClaim ;
  pas d'historique client.
- Audio : 3 declarations fictives en voix de synthese claire ; aucune mesure sur de vraies declarations.
- La saisie et la validation manuelles d'une decision finale par un gestionnaire directement dans
  l'interface ne sont pas implementees : Streamlit permet de consulter les dossiers, preuves, scores
  et decisions, mais le gestionnaire ne peut pas encore y modifier ou arbitrer la decision.
- La generation d'un projet de courrier est implementee pour trois situations (prise en charge,
  non-couverture et examen complementaire). Le document reste un brouillon a verifier et valider
  par un gestionnaire ; aucun courrier n'est envoye automatiquement et aucun paiement n'est declenche.

## Équipe OUTLYNX

| Membre | Périmètre |
|---|---|
| Doua Aouannar | **Computer Vision** : exploration du dataset VehiDE, préparation des données, entraînement et évaluation de YOLO26s-seg, développement du Vision Agent. **Fraude** : exploration des données, benchmark de modèles ML et développement du Fraud Agent à base de règles explicables. Benchmark du pipeline, intégration des agents et contribution à l'intégration globale de l'application. |
| Imane Berrada | **Document AI** : extraction des formulaires et documents, OCR des PDF scannés, construction et validation de l'EvidenceStore et traçabilité des preuves. **RAG contractuel** : recherche BM25, gestion des relations entre clauses et récupération des éléments du contrat. **Validation** : contrôle des citations (référence, provenance et contenu), vérification sémantique avec NLI et validation du support décisionnel. Développement du moteur de décision déterministe et du générateur de projets de courrier. |