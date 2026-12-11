"""
Deterministic draft-letter generator for VeriClaim.

The generator consumes the structured decision produced by the existing
claim pipeline. It does not call an LLM, modify the decision, or send emails.
Every generated letter is explicitly marked as a draft requiring human review.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Mapping


def _format_eur(value: Any) -> str:
    """Format a monetary value as EUR; return a placeholder for missing values."""
    if value is None:
        return "[montant à confirmer]"
    try:
        amount = float(value)
    except (TypeError, ValueError):
        return "[montant à confirmer]"
    return f"{amount:,.2f}".replace(",", " ").replace(".", ",") + " EUR"


def _claim_reference(
    decision: Mapping[str, Any],
    claim: Mapping[str, Any],
) -> str:
    return str(
        decision.get("claim_id")
        or claim.get("claim_id")
        or "[référence du dossier]"
    )


def generate_claim_letter(
    decision: Mapping[str, Any],
    claim: Mapping[str, Any] | None = None,
) -> str:
    """
    Generate a French draft letter using the validated structured decision.

    Supported decision values:
      - covered + automatic: draft coverage/settlement notification
      - not_covered + automatic: draft non-coverage notification
      - all review/undetermined/unknown combinations: pending-review notice

    The explanation from the decision is used as a review hint, not treated
    as legal wording approved for delivery.
    """
    claim_data: Mapping[str, Any] = claim or {}

    claim_id = _claim_reference(decision, claim_data)
    decision_status = str(decision.get("decision") or "undetermined").lower()
    route = str(decision.get("route") or "human_review").lower()
    eligible_amount = decision.get("eligible_amount_eur")
    explanation = str(decision.get("explanation") or "").strip()
    citations = decision.get("citations") or []

    policy_ref = (
        claim_data.get("policy_id")
        or claim_data.get("policy_number")
        or "[référence du contrat à compléter]"
    )
    today = date.today().strftime("%d/%m/%Y")

    header = f"""VERICLAIM — OUTLYNX
PROJET DE COURRIER — À VALIDER PAR UN GESTIONNAIRE
NE PAS ENVOYER EN L'ÉTAT

Date : {today}
Référence du dossier : {claim_id}
Référence du contrat : {policy_ref}
Destinataire : [Nom et coordonnées de l'assuré]

"""

    if decision_status == "covered" and route == "automatic" and eligible_amount is not None:
        body = f"""Après examen des informations et des pièces disponibles dans votre dossier,
la décision enregistrée indique que le sinistre relève de la garantie examinée
au titre de votre contrat.

Le montant éligible calculé à partir du devis et de la franchise contractuelle
est de {_format_eur(eligible_amount)}.

Ce montant est une estimation issue du traitement du dossier. Il ne constitue
pas un ordre de paiement ni une confirmation de date de règlement. Le courrier
définitif et les modalités de prise en charge doivent être vérifiés et validés
par le gestionnaire conformément aux dispositions du contrat.
"""
        subject = "Objet : Projet de notification de prise en charge"
    elif decision_status == "not_covered" and route == "automatic":
        body = """Après examen des éléments disponibles dans votre dossier, la décision
enregistrée indique que les conditions de prise en charge au titre de la
garantie examinée ne sont pas réunies.

Le motif contractuel et les circonstances retenus doivent être vérifiés par
le gestionnaire avant toute notification définitive. Les références du contrat
et les dispositions applicables doivent être confirmées avant l'envoi de ce
courrier.
"""
        subject = "Objet : Projet de notification relative à la couverture"
    else:
        body = """Votre déclaration a bien été prise en compte. Des vérifications
complémentaires sont nécessaires avant qu'une décision définitive puisse
être communiquée.

Votre dossier est orienté vers une étape de revue. À ce stade, ce courrier
ne constitue ni une acceptation ni un refus de prise en charge. Le gestionnaire
pourra, si nécessaire, vous demander des informations ou pièces complémentaires.
"""
        subject = "Objet : Accusé de réception et examen complémentaire du dossier"

    greeting = "Madame, Monsieur,\n\n"
    footer = f"""
Nous vous remercions de votre confiance.

Cordialement,

Le service de gestion des sinistres
[Nom de l'organisme assureur]
[Coordonnées à compléter]


------------------------------------------------------------
INFORMATIONS INTERNES — À RETIRER AVANT TOUT ENVOI
Références de preuves utilisées par le moteur : {", ".join(map(str, citations)) or "aucune citation fournie"}
Routage calculé : {route}
Décision calculée : {decision_status}
Explication technique : {explanation or "Aucune explication fournie"}

Ce document a été généré automatiquement à partir d'une décision structurée.
Il s'agit d'un projet nécessitant une vérification et une validation humaines.
Aucune lettre n'est envoyée automatiquement à l'assuré.
"""
    return header + subject + "\n\n" + greeting + body + footer
