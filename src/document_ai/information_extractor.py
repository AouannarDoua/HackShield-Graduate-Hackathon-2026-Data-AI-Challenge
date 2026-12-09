
import re


def extract_information(text: str) -> dict:
    """
    Extract structured information from a repair estimate.
    Missing fields are explicitly identified.
    """

    information = {}
    missing_fields = []

    # Extract document reference
    reference = re.search(r"Reference:\s*(.+)", text)
    if reference:
        information["reference"] = reference.group(1).strip()
    else:
        missing_fields.append("reference")

    # Extract vehicle model
    vehicle = re.search(r"Vehicule:\s*(.+)", text)
    if vehicle:
        information["vehicle"] = vehicle.group(1).strip()
    else:
        missing_fields.append("vehicle")

    # Extract damaged areas
    zone = re.search(r"Zone:\s*(.+)", text)
    if zone:
        information["damaged_areas"] = [
            area.strip()
            for area in zone.group(1).split(" et ")
        ]
    else:
        missing_fields.append("damaged_areas")

    # Extract total amount
    amount = re.search(r"Montant total TTC:\s*(\d+(?:[.,]\d+)?)", text)
    if amount:
        information["total_amount_eur"] = float(
            amount.group(1).replace(",", ".")
        )
    else:
        missing_fields.append("total_amount_eur")

    # Extract document date
    date = re.search(r"Date du devis:\s*(\d{4}-\d{2}-\d{2})", text)
    if date:
        information["document_date"] = date.group(1)
    else:
        missing_fields.append("document_date")

    information["missing_fields"] = missing_fields
    information["extraction_status"] = (
        "success" if not missing_fields else "partial"
    )

    return information
if __name__ == "__main__":
    incomplete_text = """
    DOCUMENT SYNTHETIQUE - DEVIS DE REPARATION
    Reference: DEV-002
    Vehicule: VC-02
    Zone: portiere droite
    Date du devis: 2026-11-20
    """

    result = extract_information(incomplete_text)
    print(result)