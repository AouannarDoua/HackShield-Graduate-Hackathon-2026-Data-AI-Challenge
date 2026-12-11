# Audio Agent

`src/agents/audio_agent.py` transcrit une declaration orale avec **Whisper (faster-whisper, local)** et en extrait
les faits cites (date, type de sinistre, montant, zone) sous forme de preuves `source_type: "audio"`, validees contre
`contracts/evidence-store.schema.json`. Aucune API externe.

**Seul le contenu des mots est analyse.** Le ton, la voix, l'emotion ou le stress ne sont jamais mesures : ce ne
sont pas des preuves, et un tel signal risquerait de penaliser une personne pour sa facon de parler.

## Donnees : declarations fictives

`data/synthetic-audio/` contient des declarations **generees par synthese vocale** (voix Windows Microsoft Hortense,
hors ligne) a partir des textes de `manifest.json` : aucune vraie voix, aucune donnee personnelle.

```powershell
python -m src.audio.generate_synthetic_audio        # regenere les .wav (Windows, voix francaise installee)
```

| Fichier | Dossier | Scenario |
| --- | --- | --- |
| `CLM-SYN-001-coherent.wav` | CLM-SYN-001 | declaration coherente avec le formulaire |
| `CLM-SYN-001-contradictoire.wav` | CLM-SYN-001 | la date dite (2 novembre) contredit le formulaire (17 novembre) |
| `CLM-SYN-004-panne.wav` | CLM-SYN-004 | panne mecanique, coherente |

Les faits attendus du manifeste servent uniquement a evaluer ; l'agent ne lit jamais le manifeste.

## Fonctionnement

| Situation | `attributes.status` | Erreur |
| --- | --- | --- |
| Transcription exploitable | `analyzed` | - |
| Fichier absent | `missing` | `invalid_input` |
| Format non supporte | `unsupported_format` | `invalid_input` |
| Decodage impossible, ou moins de 3 mots transcrits | `low_quality` | `low_quality` |
| Panne du modele pendant la transcription | `model_error` | `extraction_failed` |
| faster-whisper absent ou modele non chargeable | `model_unavailable` | `extraction_failed` |

- Modele : `small` par defaut (variable `VERICLAIM_WHISPER_MODEL`). Le GPU est essaye puis verifie sur une seconde
  de silence ; s'il echoue (bibliotheques cuBLAS / cuDNN absentes), l'agent passe au CPU int8. Le modele
  est telecharge depuis Hugging Face a la premiere utilisation.
- Extraction : regles deterministes sur le texte normalise (dates `17 novembre 2026` ou `17/11/2026`, mots-cles de
  collision ou de panne, montants en euros, zones de carrosserie). Un fait non dit vaut `null` : il n'est jamais devine.
- Confiance de la preuve : exp(log-probabilite moyenne des segments Whisper), plafonnee a 0,9.
- Les champs portent le prefixe `audio_` pour ne jamais remplacer ceux du formulaire.

## Contradictions : regle R5 du Fraud Agent

Si la date, le type de sinistre ou le montant (ecart > 30 %) dits a l'oral different du formulaire, le Fraud Agent
ajoute le signal `R5-AUDIO-CONTRADICTOIRE` (poids 0,30, C-04) en citant la preuve audio et le champ du formulaire.
Seul, il donne un risque `medium` : **revue humaine**, jamais un refus. Le pipeline recupere alors la clause C-04
pour que la citation soit valide. Un audio inexploitable rend le dossier `ambiguous` (C-03).

## Mesures

`python -m src.evaluation.audio_eval` lance le vrai modele sur les audios et ecrit `results/audio/audio_eval.json` :
taux d'erreur de mots (WER) contre le texte prononce, exactitude des faits extraits, latence, temps de chargement.

Resultat (Windows 11, modele `small` sur CPU int8, le GPU ayant ete abandonne faute de `cublas64_12.dll`) :

| Mesure | Valeur |
| --- | --- |
| Audios transcrits | 3 / 3 |
| WER moyen | 0,0 |
| Faits extraits exacts (date, type, montant, zone) | 12 / 12 |
| Latence moyenne par clip (10 a 18 s d'audio) | 2,3 s |
| Chargement du modele | 5,9 s |

Ces chiffres valent pour une voix de synthese claire sans bruit : ils montrent que la chaine fonctionne, pas sa
precision sur de vraies declarations.

`tests/test_audio_agent.py` (15 tests, sans modele : faux transcripteur) couvre l'extraction, les etats d'erreur et
l'integration au pipeline : audio coherent -> decision automatique inchangee ; audio contradictoire -> revue
avec C-04 valide ; audio absent -> revue humaine.

## Limites

- 3 audios fictifs, voix de synthese claire, sans bruit ni accent : les mesures ne valent pas pour de vraies
  declarations telephoniques.
- L'extraction par regles ne comprend pas les negations ni les corrections (« non, pardon, le 18 »).
- Un montant dit en toutes lettres et transcrit ainsi par Whisper n'est pas reconnu.
