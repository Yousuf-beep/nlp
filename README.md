# Curanote: Clinical Note Intelligence

Curanote turns unstructured clinical notes into structured, coded, interoperable data. It extracts
**diseases, symptoms, medications, allergies and treatment recommendations**, works out what is
actually asserted about each one (present, negated, possible, historical, family), links them with
**relations**, and maps every concept to **ICD-10-CM, SNOMED CT, RxNorm and LOINC**. Results can be
exported as a **FHIR R4 Bundle**.

| Challenge | How Curanote handles it |
|---|---|
| Named Entity Recognition | Terminology-driven longest-match NER over 269 concepts / 950+ surface forms, case-sensitive clinical abbreviations, abbreviation disambiguation, fuzzy recovery of misspellings, and regex patterns for dose, route, frequency and duration |
| Relation extraction | Cue-phrase rules plus knowledge-base priors (drug indications, known adverse effects): `treats`, `adverse_effect`, `symptom_of`, `reaction`, `investigates`, `has_dosage/route/frequency/duration` |
| Clinical terminology mapping | Every concept is coded: diseases → ICD-10-CM + SNOMED CT, symptoms → SNOMED CT + ICD-10-CM, drugs → RxNorm, labs → LOINC, procedures/imaging → SNOMED CT. Each mapping reports how it was matched (exact, abbreviation, fuzzy) and a confidence score |

---

## 1. Architecture

```
                      ┌──────────────────────────── Frontend (public/index.html) ────────────────────────────┐
                      │ Workspace · annotated note · clinical summary · codes · relations · plan · FHIR       │
                      │ Records (database) · Insights (cohort analytics) · Terminology browser                 │
                      └───────────────────────────────────────┬──────────────────────────────────────────────┘
                                                              │ REST / JSON
                      ┌───────────────────────────────────────▼──────────────────────────────────────────────┐
                      │ API: FastAPI (api/index.py), Vercel serverless function or uvicorn / Docker           │
                      │ /api/analyze  /api/fhir  /api/analyses[/id][/fhir]  /api/stats  /api/terminology        │
                      └───────────────┬───────────────────────────────────────────────┬──────────────────────┘
                                      │                                               │
          ┌───────────────────────────▼──────────────────────────────┐   ┌────────────▼─────────────┐
          │ NLP engine (curanote/engine.py)                           │   │ Database (curanote/db.py)│
          │  1 De-identification   names, dates, phone, MRN, email    │   │ SQLite (local)           │
          │  2 Segmentation        sections, sentences, tokens        │   │ PostgreSQL (DATABASE_URL)│
          │  3 NER                 terminology matcher + abbreviation │   │  analyses                │
          │                        disambiguation + fuzzy + patterns  │   │  concept_mentions        │
          │                        + allergy-context relabelling      │   └──────────────────────────┘
          │  4 Assertion (ConText) negated/possible/historical/       │
          │                        hypothetical/family                │   ┌──────────────────────────┐
          │  5 Relation extraction cue rules + KB priors + cross-     │◄──┤ Terminology KB           │
          │                        sentence indication reconciliation │   │ (curanote/lexicon.py,    │
          │  6 Terminology mapping ICD-10-CM/SNOMED CT/RxNorm/LOINC   │   │  data/terminology/*.json)│
          │  7 Recommendations     action, target, reason, timing     │   │ indications, ADEs, codes │
          │  8 Summary + alerts    problem/med/allergy lists, ADE and │   └──────────────────────────┘
          │                        allergy-conflict alerts → FHIR R4  │
          └───────────────────────────────────────────────────────────┘
```

### Pipeline example

Input: `Cough likely secondary to lisinopril. Discontinue lisinopril and start losartan 50 mg daily for hypertension.`

| Stage | Output |
|---|---|
| NER | `Cough` SYMPTOM · `lisinopril` MEDICATION · `losartan` MEDICATION · `50 mg` DOSAGE · `daily` FREQUENCY · `hypertension` DISEASE |
| Assertion | all *present* |
| Relations | `lisinopril —adverse_effect→ Cough` · `losartan —treats→ hypertension` · `losartan —has_dosage→ 50 mg` (the sentence-level rule links hypertension to losartan, the nearer indicated drug; lisinopril only gets a low-confidence 0.55 knowledge-base indication link) |
| Coding | Cough → SNOMED CT 49727002, ICD-10-CM R05.9 · losartan → RxNorm 52175 · hypertension → ICD-10-CM I10, SNOMED CT 38341003 |
| Recommendations | `STOP lisinopril` · `START losartan 50 mg daily` for Essential hypertension |
| Alerts | "Possible adverse drug event: Cough attributed to Lisinopril" |

### Output schema (`POST /api/analyze`)

```json
{
  "entities":  [{"id": "E13", "text": "lisinopril", "type": "MEDICATION", "start": 412, "end": 422,
                 "section": "HPI", "assertion": {"status": "present", "negated": false, "experiencer": "patient", "...": "..."},
                 "concept": {"key": "lisinopril", "name": "Lisinopril", "codes": {"RxNorm": "29046"}, "match": "exact", "score": 1.0},
                 "source": "terminology", "confidence": 1.0}],
  "relations": [{"type": "adverse_effect", "head": "E13", "tail": "E12", "confidence": 0.95, "evidence": "cue 'after starting'"}],
  "recommendations": [{"action": "START", "targets": [{"name": "Losartan", "dosage": "50 mg", "frequency": "daily", "codes": {"RxNorm": "52175"}}],
                       "reasons": [{"name": "Essential hypertension"}], "timing": null, "referral": null, "priority": "routine"}],
  "summary": {"problems": [], "symptoms": [], "medications": [], "allergies": [], "nkda": false, "past_history": [],
              "family_history": [], "ruled_out": [], "alerts": []},
  "phi": [{"type": "NAME", "length": 10}],
  "metrics": {"counts": {}, "coded_ratio": 1.0, "timings_ms": {}, "total_ms": 14.8}
}
```

## 2. Features

- **Five target entity types** plus medication attributes and diagnostic tests
- **Assertion detection** (ConText algorithm): `denies fever, chills or night sweats but reports cough` → fever/chills/night sweats *absent*, cough *present*
- **Section-aware**: Past History → historical, Family History → family, Allergies → allergen, Plan → recommendations
- **Ambiguity handling**: `SpO2 96% on RA` is room air, not rheumatoid arthritis; `PE:` is a section header, not pulmonary embolism; `MS 4 mg IV` is morphine dosing, not multiple sclerosis; abbreviations only match in upper case (`DM` yes, `dm` no)
- **Allergy intelligence**: drug mentions in allergy context become ALLERGEN, reactions are linked (`Penicillin → hives`), NKDA detected, food/environmental allergens recognised
- **Safety alerts**: possible adverse drug events, allergy conflicts, penicillin cross-reactivity
- **Treatment recommendations**: START / STOP / CONTINUE / INCREASE / DECREASE / ORDER / REFER / ADVISE / FOLLOW_UP with target, dose, reason, timing, referral specialty and urgency
- **PHI de-identification** before processing and storage
- **FHIR R4 export**: Condition, Observation, MedicationStatement, AllergyIntolerance, MedicationRequest, ServiceRequest
- **Records database** with history, re-open, FHIR download and delete; **Insights** dashboard of top problems, medications, symptoms and allergens across stored notes
- **Terminology browser**: search by term, abbreviation or code (`HTN`, `I10`, `4548-4`)
- Optional API-key protection (`CURANOTE_API_KEY` → `X-API-Key` header); OpenAPI docs at `/api/docs`

## 3. Run locally

Needs Python 3.10+.

```bash
pip install -r requirements-dev.txt
uvicorn api.index:app --reload        # UI: http://localhost:8000   API docs: http://localhost:8000/api/docs
python -m pytest -q                   # 16 tests: every pipeline stage + full API round trip
```

Or with Docker: `docker build -t curanote . && docker run -p 8000:8000 curanote`

## 4. Deploy to Vercel

The project is laid out for Vercel as-is:

- `public/index.html` is the frontend, served by Vercel's CDN.
- `api/index.py` is the FastAPI app, deployed as a Python serverless function; `vercel.json` routes `/api/*` to it and bundles the `curanote/` package with it.
- The engine is stateless and loads in milliseconds, so it suits serverless cold starts.

Steps:
1. Push the folder to a GitHub repository.
2. vercel.com → **Add New → Project** → import the repository → **Deploy** (no build settings needed).
3. **Database:** in the Vercel project → **Storage → Create Database → Neon (Postgres)** → connect it.
   This sets `DATABASE_URL`; redeploy. Tables are created on first use. Without it, records go to an
   ephemeral SQLite file in `/tmp`.
4. Optional: add `CURANOTE_API_KEY` under **Environment Variables** to require an API key.

## 5. API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Status, engine version, database backend, concept count |
| POST | `/api/analyze` | Analyse a note: `{text, title?, save=true, deidentify=true}` |
| POST | `/api/fhir` | Analyse a note and return a FHIR R4 Bundle (not stored) |
| GET | `/api/analyses` | List saved analyses |
| GET / DELETE | `/api/analyses/{id}` | Fetch or delete one analysis |
| GET | `/api/analyses/{id}/fhir` | FHIR R4 Bundle for a saved analysis |
| GET | `/api/stats` | Cohort insights across stored notes |
| GET | `/api/terminology?q=&type=` | Terminology search |
| GET | `/api/samples` | Synthetic demo notes |

```bash
curl -X POST http://localhost:8000/api/analyze -H "Content-Type: application/json" \
  -d '{"text": "Allergies: penicillin (hives). Start metformin 500 mg PO BID for type 2 diabetes.", "save": false}'
```

## 6. Project structure

```
curanote/
├── api/index.py               FastAPI app (Vercel serverless entry point)
├── public/index.html          Frontend (single page, no build step)
├── curanote/
│   ├── engine.py              NLP pipeline: de-id, sections, NER, ConText, relations, coding, plan, FHIR
│   ├── lexicon.py             Terminology KB: symptoms, medications (indications + ADEs), allergens, treatments, tests
│   ├── data/terminology/diseases.json   Disease concepts with ICD-10-CM and SNOMED CT codes
│   ├── db.py                  SQLite / PostgreSQL persistence
│   └── samples.py             Synthetic demo notes (no real patient data)
├── tests/test_curanote.py     16 tests
├── vercel.json · Dockerfile · requirements.txt · requirements-dev.txt
```

## 7. Limitations and roadmap

- **Coverage is bounded by the knowledge base** (73 diseases, 49 symptoms, 80 drugs, 13 non-drug allergens, 24 treatments, 30 tests). Terms outside it are not extracted unless they are close misspellings. Next step: load the full UMLS / RxNorm / SNOMED CT releases and add a transformer NER model (e.g. a clinical BERT fine-tuned on n2c2 2018 medication data) as a second recogniser, keeping the terminology layer for coding.
- **Codes were curated by hand** for this release and should be validated against the official ICD-10-CM, SNOMED CT, RxNorm and LOINC releases (for example through a FHIR terminology server's `$lookup`) before clinical use.
- **No gold-standard benchmark yet.** Accuracy is covered by unit tests and synthetic notes only. Real-world precision and recall need an annotated evaluation set (n2c2/i2b2 under a data-use agreement).
- **Rule-based relations** depend on cue phrases. A trained relation classifier would generalise better.
- De-identification is pattern-based and is not a certified HIPAA Safe Harbor tool.
- **Decision support only.** Curanote is not a medical device; a clinician must review every output.
