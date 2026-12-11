"""Fraud Agent : signaux de fraude explicables et controle de coherence, a partir de l'EvidenceStore seul.

Le Fraud Agent ne lit jamais les pieces brutes. Il cherche dans l'EvidenceStore les preuves qui portent
certains champs `attributes` (contrat d'interface dans docs/fraud_agent.md), applique des regles
deterministes et remplit les blocs `fraud` et `consistency` du schema officiel.

Score : chaque regle declenchee apporte un poids w ; score brut = 1 - prod(1 - w).
Si aucune garantie n'est applicable (incident_covered = false), le score est multiplie par un facteur
d'enjeu de 0.12 : dans le dataset fraud_oracle, une police Liability fraude a 0.7 % contre 5.99 % au global.
Un score n'est jamais une preuve de fraude : il oriente vers une revue humaine.

Usage :
    python -m src.agents.fraud_agent tests/fixtures/evidence_store_CLM-SYN-003.json
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import jsonschema

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = REPO_ROOT / "contracts" / "evidence-store.schema.json"

# Poids des regles (justification dans docs/fraud_agent.md)
W_ESTIMATE_BEFORE_INCIDENT = 0.50   # contradiction factuelle forte : devis anterieur au sinistre
W_AMOUNT_GAP = 0.30                 # ecart materiel montant declare / devis
W_NATURE_MISMATCH = 0.25            # panne mecanique declaree, devis de carrosserie
W_INCIDENT_ON_POLICY_START = 0.15   # fraud_oracle : 16.4 % de fraude, IC95 [8.9 ; 28.3] vs 5.99 %
W_AUDIO_CONTRADICTION = 0.30        # la declaration orale contredit le formulaire (date, type ou montant)
AMOUNT_GAP_RATIO = 0.30
NO_COVERAGE_STAKE_FACTOR = 0.12     # 0.7 % (Liability) / 5.99 % (global), fraud_oracle
THRESHOLD_MEDIUM, THRESHOLD_HIGH = 0.30, 0.60

# Noms de champs du Document Agent (format {"field": ..., "value": ...}) equivalents aux notres
FIELD_ALIASES = {
    "declared_amount_eur": ["estimated_amount_eur"],
    "estimate_amount_eur": ["total_amount_eur"],
    "estimate_date": ["document_date"],
    "effective_from": ["policy_effective_from"],
    "effective_to": ["policy_effective_to"],
    "coverage": ["policy_coverages"],
    "deductible_eur": ["policy_deductible_eur"],
}
# Garantie qui indemnise chaque type d'incident (contrat synthetique : C-01 collision, C-02 exclusion panne)
INCIDENT_COVERAGE = {"collision": ("collision_damage", "C-01"), "mechanical_failure": (None, "C-02")}

BODYWORK = re.compile(r"aile|portiere|porti[eè]re|pare-chocs|carrosserie|capot|hayon|retroviseur", re.IGNORECASE)
MECHANICAL_TYPES = {"mechanical_failure", "panne", "panne_mecanique"}


@dataclass
class Signal:
    rule_id: str
    description: str
    evidence_ids: list[str]
    weight: float
    clause: str = "C-04"
    # True : deux preuves se contredisent (C-04). False : simple indicateur de risque (ex. R4),
    # qui compte dans le score mais ne rend pas le dossier "inconsistent".
    contradiction: bool = True

    def as_text(self) -> str:
        return f"[{self.rule_id}] {self.description} (preuves : {', '.join(self.evidence_ids)})"


@dataclass
class FraudAssessment:
    claim_id: str
    score: float
    raw_score: float
    risk_level: str                 # low | medium | high | unknown
    assessable: bool
    signals: list[Signal] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    consistency_status: str = "consistent"
    notes: list[str] = field(default_factory=list)


class EvidenceIndex:
    """Retrouve une preuve par nom de champ (la plus confiante si plusieurs).

    Deux formats sont acceptes : attributes[cle] = valeur (contrat de docs/fraud_agent.md)
    et attributes = {"field": cle, "value": valeur} (Document Agent), avec les alias de FIELD_ALIASES.
    """

    def __init__(self, store: dict):
        self.evidences = store.get("evidences", [])
        self.ids = {e["evidence_id"] for e in self.evidences}

    def get(self, key: str):
        names = [key, *FIELD_ALIASES.get(key, [])]
        found = []
        for e in self.evidences:
            attrs = e.get("attributes") or {}
            if key in attrs:
                found.append((e, attrs[key]))
            elif attrs.get("field") in names and "value" in attrs:
                found.append((e, attrs["value"]))
        if not found:
            return None, None
        best, value = max(found, key=lambda pair: pair[0].get("confidence", 0))
        return value, best["evidence_id"]

    def all_with(self, key: str) -> list[dict]:
        return [e for e in self.evidences if key in (e.get("attributes") or {})]


def parse_date(value) -> date | None:
    try:
        return date.fromisoformat(str(value)[:10])
    except (TypeError, ValueError):
        return None


class FraudAgent:
    def __init__(self, schema_path: Path = SCHEMA_PATH):
        self.schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))

    def assess(self, store: dict) -> FraudAssessment:
        idx = EvidenceIndex(store)
        signals: list[Signal] = []
        issues: list[str] = []
        notes: list[str] = []
        ambiguous = False

        incident_date_raw, ev_incident = idx.get("incident_date")
        incident_date = parse_date(incident_date_raw)
        incident_type, ev_type = idx.get("incident_type")
        declared, ev_declared = idx.get("declared_amount_eur")
        estimate, ev_estimate = idx.get("estimate_amount_eur")
        estimate_date_raw, ev_estimate_date = idx.get("estimate_date")
        estimate_date = parse_date(estimate_date_raw)
        estimate_zone, ev_zone = idx.get("estimate_zone")
        effective_from = parse_date(idx.get("effective_from")[0])
        effective_to = parse_date(idx.get("effective_to")[0])
        _, ev_period = idx.get("effective_from")
        covered, ev_covered = idx.get("incident_covered")
        coverage_note = None
        if covered is None and incident_type in INCIDENT_COVERAGE:
            coverage_list, ev_coverage = idx.get("coverage")
            if isinstance(coverage_list, list):
                needed, clause = INCIDENT_COVERAGE[incident_type]
                covered = needed is not None and needed in coverage_list
                ev_covered = f"{ev_type}, {ev_coverage}"
                coverage_note = (f"Garantie deduite de incident_type et policy_coverages ({clause}) : "
                                 f"incident {'couvert' if covered else 'non couvert'}.")

        # --- Pieces indispensables : leur absence rend la fraude non evaluable (C-03), pas suspecte
        missing = [label for label, value in [("date du sinistre", incident_date), ("devis (montant)", estimate),
                                              ("date du devis", estimate_date)] if value is None]
        if incident_date_raw is not None and incident_date is None:
            issues.append(f"Date du sinistre illisible : {incident_date_raw!r} ({ev_incident}).")
        if estimate_date_raw is not None and estimate_date is None:
            issues.append(f"Date du devis illisible : {estimate_date_raw!r} ({ev_estimate_date}).")
        if missing:
            ambiguous = True
            issues.append("Pieces insuffisantes pour evaluer la fraude : " + ", ".join(missing)
                          + ". Une piece manquante ne prouve pas une fraude (C-03) : revue humaine.")

        # --- R1 : devis date avant le sinistre
        if incident_date and estimate_date and estimate_date < incident_date:
            signals.append(Signal("R1-DEVIS-AVANT-SINISTRE",
                                  f"Le devis ({estimate_date}) est anterieur au sinistre declare ({incident_date}).",
                                  [ev_estimate_date, ev_incident], W_ESTIMATE_BEFORE_INCIDENT))

        # --- R2 : ecart montant declare / devis
        if declared is not None and estimate:
            gap = abs(float(declared) - float(estimate)) / float(estimate)
            if gap > AMOUNT_GAP_RATIO:
                signals.append(Signal("R2-ECART-MONTANT",
                                      f"Montant declare {declared} EUR contre {estimate} EUR au devis "
                                      f"(ecart {gap:.0%} > {AMOUNT_GAP_RATIO:.0%}).",
                                      [ev_declared, ev_estimate], W_AMOUNT_GAP))

        # --- R3 : panne mecanique declaree mais devis de carrosserie
        if incident_type in MECHANICAL_TYPES and estimate_zone and BODYWORK.search(str(estimate_zone)):
            signals.append(Signal("R3-NATURE-INCOHERENTE",
                                  f"Incident declare '{incident_type}' mais devis de carrosserie ({estimate_zone}).",
                                  [ev_type, ev_zone], W_NATURE_MISMATCH))

        # --- R4 : sinistre le jour de la prise d'effet
        if incident_date and effective_from and incident_date == effective_from:
            signals.append(Signal("R4-SINISTRE-JOUR-SOUSCRIPTION",
                                  "Le sinistre survient le jour de la prise d'effet de la police.",
                                  [ev_incident, ev_period], W_INCIDENT_ON_POLICY_START,
                                  contradiction=False))

        # --- R5 : la declaration audio (contenu des mots, jamais le ton) contredit le formulaire
        for ev in idx.evidences:
            attrs = ev.get("attributes") or {}
            if ev.get("source_type") != "audio" or attrs.get("status") != "analyzed":
                continue
            mismatches, cited = [], [ev["evidence_id"]]
            audio_date = parse_date(attrs.get("audio_incident_date"))
            if audio_date and incident_date and audio_date != incident_date:
                mismatches.append(f"date {audio_date} contre {incident_date}")
                cited.append(ev_incident)
            audio_type = attrs.get("audio_incident_type")
            if audio_type and incident_type and audio_type != incident_type:
                mismatches.append(f"type '{audio_type}' contre '{incident_type}'")
                cited.append(ev_type)
            audio_amount = attrs.get("audio_amount_eur")
            if audio_amount and declared and abs(float(audio_amount) - float(declared)) / float(declared) > AMOUNT_GAP_RATIO:
                mismatches.append(f"montant {audio_amount} EUR contre {declared} EUR")
                cited.append(ev_declared)
            if mismatches:
                signals.append(Signal("R5-AUDIO-CONTRADICTOIRE",
                                      "La declaration audio contredit le formulaire : " + " ; ".join(mismatches) + ".",
                                      [c for c in dict.fromkeys(cited) if c], W_AUDIO_CONTRADICTION))

        # --- Coherence hors fraude : periode de garantie (relevant de la couverture, C-01)
        if incident_date and effective_from and effective_to and not (effective_from <= incident_date <= effective_to):
            issues.append(f"Sinistre du {incident_date} hors de la periode de garantie "
                          f"({effective_from} - {effective_to}) ({ev_incident}, {ev_period}) : question de couverture (C-01).")

        # --- Coherence images / declaration : informatif, sans poids de fraude
        for ev in idx.all_with("damage_described"):
            if ev["attributes"]["damage_described"] is False and incident_type not in MECHANICAL_TYPES:
                ambiguous = True
                issues.append(f"L'image {ev['source_ref']} ne montre pas de dommage alors qu'un incident "
                              f"'{incident_type}' est declare ({ev['evidence_id']}, {ev_type}). "
                              "Une image peut ne pas cadrer la zone touchee : a verifier par un humain.")
        for ev in idx.all_with("status"):
            if ev["attributes"]["status"] in {"missing", "low_quality", "unsupported_format", "model_unavailable",
                                              "model_error"}:
                ambiguous = True
                issues.append(f"Piece {ev.get('source_type', 'image')} inexploitable ({ev['attributes']['status']}) : {ev['source_ref']} "
                              f"({ev['evidence_id']}).")

        raw = 1.0
        for s in signals:
            raw *= 1.0 - s.weight
        raw = round(1.0 - raw, 4)
        score = raw
        if coverage_note:
            notes.append(coverage_note)
        if covered is False:
            score = round(raw * NO_COVERAGE_STAKE_FACTOR, 4)
            if signals:
                notes.append(f"Garantie non applicable ({ev_covered}) : incoherences consignees mais non escaladees ; "
                             f"score multiplie par le facteur d'enjeu {NO_COVERAGE_STAKE_FACTOR}.")

        assessable = not missing
        if not assessable:
            risk = "unknown"
        else:
            risk = "high" if score >= THRESHOLD_HIGH else "medium" if score >= THRESHOLD_MEDIUM else "low"

        if signals:
            issues += [s.as_text() for s in signals]
        contradictions = [s for s in signals if s.contradiction]
        status = "inconsistent" if contradictions else ("ambiguous" if ambiguous else "consistent")

        # Toute preuve citee doit exister dans l'EvidenceStore
        cited = {i for s in signals for i in s.evidence_ids}
        unknown = cited - idx.ids
        if unknown:
            raise ValueError(f"citation_invalid : preuves inexistantes {sorted(unknown)}")

        return FraudAssessment(store["claim_id"], score, raw, risk, assessable, signals, issues, status, notes)

    def fraud_block(self, store: dict) -> dict:
        """Bloc `fraud` seul, pour un pipeline qui garde son propre bloc `consistency`."""
        a = self.assess(store)
        return {
            "score": a.score,
            "signals": [s.as_text() for s in a.signals] + a.notes,
            "raw_score": a.raw_score,
            "risk_level": a.risk_level,
            "assessable": a.assessable,
            "signal_details": [{"rule_id": s.rule_id, "weight": s.weight, "evidence_ids": s.evidence_ids,
                                "description": s.description, "clause": s.clause} for s in a.signals],
            "agent_issues": a.issues,
            "method": "src.agents.fraud_agent (regles explicables)",
            "disclaimer": "Un score de risque n'est pas une preuve de fraude ; il oriente vers une revue humaine.",
        }

    def apply(self, store: dict) -> dict:
        """Retourne une copie de l'EvidenceStore completee par les blocs fraud et consistency, validee."""
        a = self.assess(store)
        out = json.loads(json.dumps(store))
        out["fraud"] = {
            "score": a.score,
            "signals": [s.as_text() for s in a.signals] + a.notes,
            "raw_score": a.raw_score,
            "risk_level": a.risk_level,
            "assessable": a.assessable,
            "signal_details": [{"rule_id": s.rule_id, "weight": s.weight, "evidence_ids": s.evidence_ids,
                                "description": s.description, "clause": s.clause} for s in a.signals],
            "disclaimer": "Un score de risque n'est pas une preuve de fraude ; il oriente vers une revue humaine.",
        }
        out["consistency"] = {"status": a.consistency_status, "issues": a.issues}
        jsonschema.validate(out, self.schema)   # sortie invalide = exception explicite
        return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Fraud Agent VeriClaim")
    parser.add_argument("evidence_store", type=Path)
    args = parser.parse_args()
    store = json.loads(args.evidence_store.read_text(encoding="utf-8"))
    print(json.dumps({k: v for k, v in FraudAgent().apply(store).items() if k != "evidences"},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
