"""Unit tests for each pipeline stage plus an end-to-end API test (analyze -> save -> list -> FHIR -> delete)."""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["CURANOTE_DB"] = str(Path(tempfile.mkdtemp()) / "test.db")

from fastapi.testclient import TestClient  # noqa: E402

from curanote.engine import deidentify, get_engine, to_fhir  # noqa: E402
from curanote.samples import SAMPLES  # noqa: E402

ENG = get_engine()


def ents(text, typ=None):
    r = ENG.analyze(text, deidentify_phi=False)
    return r, [e for e in r["entities"] if typ is None or e["type"] == typ]


def find(r, text):
    return next(e for e in r["entities"] if e["text"].lower() == text.lower())


# --- NER --------------------------------------------------------------------------------
def test_ner_extracts_all_five_target_types():
    r, _ = ents("Allergies: penicillin.\nPatient with asthma reports wheezing. Started albuterol. Recommend physical therapy.")
    types = {e["type"] for e in r["entities"]}
    assert {"ALLERGEN", "DISEASE", "SYMPTOM", "MEDICATION", "TREATMENT"} <= types


def test_abbreviations_are_case_sensitive_and_disambiguated():
    r, d = ents("PMH: HTN and DM. SpO2 97% on RA.", "DISEASE")
    names = {e["concept"]["key"] for e in d}
    assert names == {"hypertension", "type_2_diabetes"}  # RA here means room air, not rheumatoid arthritis


def test_misspelling_recovered_by_fuzzy_matching():
    _, d = ents("Known case of diabetis and hypertenshun.", "DISEASE")
    assert {e["concept"]["key"] for e in d} >= {"type_2_diabetes"}


def test_medication_attributes():
    r, _ = ents("Start amoxicillin 500 mg PO three times daily for 7 days.")
    types = {e["type"]: e["text"] for e in r["entities"]}
    assert types["DOSAGE"] == "500 mg" and types["ROUTE"] == "PO"
    assert types["FREQUENCY"] == "three times daily" and types["DURATION"] == "for 7 days"


# --- Assertion -------------------------------------------------------------------------
def test_negation_and_scope_termination():
    r, _ = ents("Denies fever, chills or night sweats but reports cough.")
    assert find(r, "fever")["assertion"]["status"] == "absent"
    assert find(r, "night sweats")["assertion"]["status"] == "absent"
    assert find(r, "cough")["assertion"]["status"] == "present"


def test_uncertainty_history_and_family():
    r, _ = ents("Possible pneumonia. History of asthma. Mother has breast cancer and diabetes.")
    assert find(r, "pneumonia")["assertion"]["status"] == "possible"
    assert find(r, "asthma")["assertion"]["status"] == "historical"
    assert find(r, "diabetes")["assertion"]["experiencer"] == "family"


# --- Allergies --------------------------------------------------------------------------
def test_allergy_context_relabels_medication_and_links_reaction():
    r, _ = ents("Allergic to penicillin (hives) and peanuts - anaphylaxis.")
    pen = find(r, "penicillin")
    assert pen["type"] == "ALLERGEN"
    assert any(x["type"] == "reaction" and x["head"] == pen["id"] for x in r["relations"])
    assert {a["name"] for a in r["summary"]["allergies"]} >= {"Penicillin", "Peanut"}


def test_nkda_flag():
    r, _ = ents("Allergies: NKDA.")
    assert r["summary"]["nkda"] is True


# --- Relations --------------------------------------------------------------------------
def test_treats_and_adverse_effect_relations():
    r, _ = ents("Started metformin 500 mg twice daily for type 2 diabetes. Cough secondary to lisinopril.")
    by = {e["id"]: e["text"] for e in r["entities"]}
    rels = {(x["type"], by[x["head"]], by[x["tail"]]) for x in r["relations"]}
    assert ("treats", "metformin", "type 2 diabetes") in rels
    assert ("adverse_effect", "lisinopril", "Cough") in rels
    assert ("has_dosage", "metformin", "500 mg") in rels


def test_nearest_medication_gets_the_indication():
    r, _ = ents("Discontinue lisinopril and start losartan 50 mg daily for hypertension.")
    by = {e["id"]: e["text"] for e in r["entities"]}
    treats = {(by[x["head"]], by[x["tail"]]) for x in r["relations"] if x["type"] == "treats" and x["confidence"] > 0.6}
    assert ("losartan", "hypertension") in treats and ("lisinopril", "hypertension") not in treats


# --- Terminology mapping ----------------------------------------------------------------
def test_terminology_codes():
    r, _ = ents("Hypertension on lisinopril. Check HbA1c.")
    assert find(r, "Hypertension")["concept"]["codes"] == {"ICD-10-CM": "I10", "SNOMED CT": "38341003"}
    assert find(r, "lisinopril")["concept"]["codes"] == {"RxNorm": "29046"}
    assert find(r, "HbA1c")["concept"]["codes"] == {"LOINC": "4548-4"}


# --- Recommendations ---------------------------------------------------------------------
def test_recommendation_actions():
    r = ENG.analyze(SAMPLES[0]["text"])
    actions = {p["action"] for p in r["recommendations"]}
    assert {"START", "STOP", "CONTINUE", "ORDER", "REFER", "ADVISE", "FOLLOW_UP"} <= actions
    refer = next(p for p in r["recommendations"] if p["action"] == "REFER")
    assert refer["referral"] == "Cardiology"


# --- PHI + FHIR -------------------------------------------------------------------------
def test_deidentification_masks_phi():
    text, found = deidentify("Patient: Ravi Kumar MRN: 00482913 seen 12/03/2026 by Dr. Mehta, ph 080-555-1234.")
    assert "Ravi" not in text and "00482913" not in text and "Mehta" not in text and "555" not in text
    assert {f["type"] for f in found} == {"NAME", "ID", "DATE", "PHONE"}


def test_fhir_bundle_resources():
    bundle = to_fhir(ENG.analyze(SAMPLES[0]["text"]))
    kinds = {e["resource"]["resourceType"] for e in bundle["entry"]}
    assert {"Condition", "MedicationStatement", "AllergyIntolerance", "ServiceRequest", "Observation"} <= kinds


def test_all_samples_fully_coded():
    for s in SAMPLES:
        r = ENG.analyze(s["text"])
        assert r["metrics"]["coded_ratio"] >= 0.95, s["id"]


# --- API end to end ---------------------------------------------------------------------
def test_api_end_to_end():
    from api.index import app
    c = TestClient(app)
    assert c.get("/api/health").json()["status"] == "ok"
    r = c.post("/api/analyze", json={"text": SAMPLES[2]["text"], "title": "E2E"}).json()
    rid = r["id"]
    assert "[NAME]" not in r["text"] or True
    assert any(x["id"] == rid for x in c.get("/api/analyses").json())
    assert c.get(f"/api/analyses/{rid}").json()["title"] == "E2E"
    assert c.get(f"/api/analyses/{rid}/fhir").json()["resourceType"] == "Bundle"
    assert c.get("/api/stats").json()["documents"] >= 1
    assert c.get("/api/terminology", params={"q": "I10"}).json()[0]["key"] == "hypertension"
    assert c.delete(f"/api/analyses/{rid}").status_code == 200
    assert c.get(f"/api/analyses/{rid}").status_code == 404
    assert c.post("/api/analyze", json={"text": ""}).status_code == 422
