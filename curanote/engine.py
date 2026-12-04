"""Curanote clinical NLP engine.

Pipeline (each stage is a pure function over the document):
  1. De-identification      PHI (names, dates, phones, MRN, emails) masked before anything is stored
  2. Segmentation           clinical sections, sentences, tokens with character offsets
  3. Named entity recognition
       a. terminology matcher   longest-match over 269 concepts / 950+ surface forms, abbreviations
       b. fuzzy matcher         misspellings (rapidfuzz, edit-distance ratio)
       c. attribute patterns    dosage, route, frequency, duration
       d. allergy context       medication mentions in allergy context become ALLERGEN
       e. abbreviation disambiguation (RA = room air vs rheumatoid arthritis, PE:, MS ...)
  4. Assertion (ConText)    negated / possible / historical / hypothetical / family
  5. Relation extraction    has_dosage..., treats, adverse_effect, symptom_of, reaction, investigates
  6. Terminology mapping    ICD-10-CM, SNOMED CT, RxNorm, LOINC with match type and confidence
  7. Recommendations        plan statements -> action, target, reason, timing, referral
  8. Summary + FHIR R4      problem list, medication list, allergy list, FHIR Bundle
"""
from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass, field, asdict

from rapidfuzz import fuzz, process

from .lexicon import load_concepts

VERSION = "1.0.0"
CLINICAL_TYPES = ("DISEASE", "SYMPTOM", "MEDICATION", "ALLERGEN", "TREATMENT", "TEST")
ATTRIBUTE_TYPES = ("DOSAGE", "ROUTE", "FREQUENCY", "DURATION")

# --------------------------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------------------------

@dataclass
class Entity:
    id: str
    text: str
    start: int
    end: int
    type: str
    section: str = "General"
    sentence: int = 0
    source: str = "terminology"
    confidence: float = 1.0
    concept: dict | None = None
    assertion: dict = field(default_factory=lambda: {"status": "present", "negated": False, "uncertain": False,
                                                     "historical": False, "hypothetical": False,
                                                     "experiencer": "patient"})
    context: str | None = None  # e.g. "allergy_reaction"


@dataclass
class Relation:
    id: str
    type: str
    head: str
    tail: str
    confidence: float
    evidence: str


# --------------------------------------------------------------------------------------------
# 1. De-identification
# --------------------------------------------------------------------------------------------

_MONTHS = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*"
PHI_PATTERNS = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")),
    ("PHONE", re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s-]?)?(?:\(\d{3}\)\s?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?!\d)|(?<!\d)\+91[\s-]?\d{10}(?!\d)")),
    ("ID", re.compile(r"\b(?:MRN|UHID|IP\s?No|Patient\s?ID|Record\s?No|SSN)\s*[:#]?\s*[A-Z0-9-]{4,}\b", re.I)),
    ("DATE", re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}\s+" + _MONTHS + r"\.?\s+\d{4}\b|\b" + _MONTHS + r"\.?\s+\d{1,2},?\s+\d{4}\b", re.I)),
    ("NAME", re.compile(r"\b(?:Mr|Mrs|Ms|Miss|Dr|Prof)\.?\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?")),
    ("NAME", re.compile(r"(?<=Patient:)\s*[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+|(?<=Name:)\s*[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+")),
]


def deidentify(text: str) -> tuple[str, list[dict]]:
    """Mask protected health information. Returns (masked text, PHI findings without the values)."""
    spans = []
    for label, pat in PHI_PATTERNS:
        for m in pat.finditer(text):
            s, e = m.start(), m.end()
            while s < e and text[s].isspace():
                s += 1
            if s < e and not any(s < x[1] and e > x[0] for x in spans):
                spans.append((s, e, label))
    spans.sort()
    out, last, found = [], 0, []
    for s, e, label in spans:
        out.append(text[last:s])
        out.append(f"[{label}]")
        found.append({"type": label, "length": e - s})
        last = e
    out.append(text[last:])
    return "".join(out), found


# --------------------------------------------------------------------------------------------
# 2. Segmentation
# --------------------------------------------------------------------------------------------

SECTION_HEADERS = {
    "chief complaint": "Chief Complaint", "cc": "Chief Complaint", "reason for visit": "Chief Complaint",
    "history of present illness": "HPI", "hpi": "HPI", "history": "HPI", "presenting complaint": "HPI",
    "past medical history": "Past History", "pmh": "Past History", "pmhx": "Past History",
    "past surgical history": "Past History", "psh": "Past History", "medical history": "Past History",
    "medications": "Medications", "current medications": "Medications", "home medications": "Medications",
    "meds": "Medications", "medications on admission": "Medications", "discharge medications": "Plan",
    "allergies": "Allergies", "allergy": "Allergies", "drug allergies": "Allergies",
    "family history": "Family History", "fh": "Family History", "fhx": "Family History",
    "social history": "Social History", "sh": "Social History",
    "review of systems": "Review of Systems", "ros": "Review of Systems",
    "physical exam": "Examination", "physical examination": "Examination", "exam": "Examination",
    "pe": "Examination", "vitals": "Examination", "vital signs": "Examination",
    "labs": "Results", "laboratory": "Results", "results": "Results", "investigations": "Results", "imaging": "Results",
    "assessment": "Assessment", "impression": "Assessment", "diagnosis": "Assessment", "diagnoses": "Assessment",
    "plan": "Plan", "assessment and plan": "Plan", "a/p": "Plan", "assessment & plan": "Plan",
    "recommendations": "Plan", "recommendation": "Plan", "discharge instructions": "Plan", "disposition": "Plan",
    "treatment": "Plan", "follow up": "Plan", "follow-up": "Plan",
}
_HEADER_RE = re.compile(r"^[ \t]*([A-Za-z][A-Za-z /&-]{0,40}?)[ \t]*:", re.M)
_TOKEN_RE = re.compile(r"\w+(?:[-'/]\w+)*|[^\w\s]")
_SENT_RE = re.compile(r"\n+|(?<=[.!?])\s+(?=[A-Z0-9\[])")


def find_sections(text: str) -> list[dict]:
    sections, marks = [], []
    for m in _HEADER_RE.finditer(text):
        name = SECTION_HEADERS.get(m.group(1).strip().lower())
        if name:
            marks.append((m.start(), m.end(), name, m.group(1).strip()))
    if not marks or marks[0][0] > 0:
        marks.insert(0, (0, 0, "General", "General"))
    for i, (s, hdr_end, name, raw) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else len(text)
        if name in ("Allergies", "Family History"):
            # single-line sections end at the line break unless followed by a bulleted list
            pos = text.find("\n", hdr_end)
            while 0 <= pos < end and re.match(r"\n[ \t]*(?:[-*•]|\d+[.)])", text[pos:pos + 6]):
                pos = text.find("\n", pos + 1)
            if 0 <= pos < end:
                sections.append({"name": name, "header": raw, "start": s, "content_start": hdr_end, "end": pos})
                sections.append({"name": "General", "header": "", "start": pos, "content_start": pos, "end": end})
                continue
        sections.append({"name": name, "header": raw, "start": s, "content_start": hdr_end, "end": end})
    return sections


def split_sentences(text: str) -> list[tuple[int, int]]:
    spans, last = [], 0
    for m in _SENT_RE.finditer(text):
        if text[last:m.start()].strip():
            spans.append((last, m.start()))
        last = m.end()
    if text[last:].strip():
        spans.append((last, len(text)))
    return spans


def _norm(tok: str) -> str:
    t = tok.lower()
    if len(t) > 4 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
        t = t[:-1]
    return t


# --------------------------------------------------------------------------------------------
# 3. Named entity recognition
# --------------------------------------------------------------------------------------------

DOSAGE_RE = re.compile(r"\b\d+(?:\.\d+)?(?:\s?-\s?\d+(?:\.\d+)?)?\s?(?:mg|mcg|µg|g|gm|ml|mL|units?|IU|iu|mEq|meq|%|puffs?|tabs?|tablets?|caps?|capsules?|drops?)\b(?:/(?:kg|day|hr|h))?", re.I)
ROUTE_RE = re.compile(r"\b(?:PO|p\.o\.|by mouth|orally|oral|IV|intravenously|intravenous|IM|intramuscularly|intramuscular|SC|SQ|subcutaneously|subcutaneous|subcut|topically|topical|inhaled|via inhaler|nebulized|sublingually|sublingual|SL|PR|per rectum|transdermal|intranasal|nasal spray)\b", re.I)
FREQ_RE = re.compile(r"\b(?:once daily|twice daily|three times (?:a )?daily|four times (?:a )?daily|once a day|twice a day|three times a day|every \d+(?:-\d+)? hours|q\s?\d+(?:-\d+)?\s?h(?:rs?)?|q\.?d\.?|b\.?i\.?d\.?|t\.?i\.?d\.?|q\.?i\.?d\.?|qhs|qam|qpm|daily|nightly|at bedtime|every morning|every night|weekly|monthly|as needed|prn|p\.r\.n\.|stat|once)\b", re.I)
DURATION_RE = re.compile(r"\b(?:for|x)\s?\d+(?:-\d+)?\s?(?:days?|weeks?|months?|d|wks?)\b|\b\d+-day course\b|\b\d+\s(?:days?|weeks?)\scourse\b", re.I)

ALLERGY_TRIGGER = re.compile(r"\ballerg(?:y|ies|ic)\b|\bintoleran(?:t|ce)\b|\breaction to\b|\bsensitivity to\b|\banaphyla", re.I)
NKDA_RE = re.compile(r"\bNKDA\b|\bNKA\b|\bno known (?:drug )?allergies\b", re.I)

_FUZZY_STOP = {"patient", "history", "present", "denies", "reports", "without", "started", "starting", "continue",
               "medical", "physical", "follow", "exam", "normal", "negative", "positive", "presents", "symptoms",
               "control", "controlled", "diagnosed", "complains", "admitted", "discharged", "currently", "previous",
               "increase", "decrease", "recommend", "advised", "status", "treated", "chronic", "monitor", "tablet",
               "worsening", "improved", "examination", "assessment", "afebrile", "dietary", "possible", "sister",
               "brother", "mother", "father", "medications", "medication", "allergies", "breathing", "pressure"}


class ClinicalNLP:
    """Loads the terminology once; `analyze` is thread-safe and stateless."""

    def __init__(self):
        self.concepts = load_concepts()
        self.by_key = {(c["type"], c["key"]): c for c in self.concepts}
        self.phrase_index: dict[tuple, list[dict]] = {}
        self.abbr_index: dict[tuple, list[dict]] = {}
        self.max_len = 1
        for c in self.concepts:
            for s in [c["name"].lower()] + c["syn"]:
                key = tuple(_norm(t) for t in _TOKEN_RE.findall(s))
                self.phrase_index.setdefault(key, [])
                if c not in self.phrase_index[key]:
                    self.phrase_index[key].append(c)
                self.max_len = max(self.max_len, len(key))
            for a in c["abbr"]:
                key = tuple(_TOKEN_RE.findall(a))
                self.abbr_index.setdefault(key, []).append(c)
        # single-token vocabulary for misspelling recovery
        self.fuzzy_vocab = {}
        for c in self.concepts:
            for syn in c["syn"]:
                if " " not in syn and len(syn) >= 6 and syn.isalpha():
                    self.fuzzy_vocab.setdefault(syn, [c])
        self.fuzzy_keys = list(self.fuzzy_vocab)
        self.med_keys = {c["key"] for c in self.concepts if c["type"] == "MEDICATION"}

    # ---- public API ----------------------------------------------------------------------
    def analyze(self, text: str, deidentify_phi: bool = True) -> dict:
        t0 = time.perf_counter()
        timings = {}

        def tick(name):
            nonlocal t0
            now = time.perf_counter()
            timings[name] = round((now - t0) * 1000, 2)
            t0 = now

        text = (text or "").replace("\r\n", "\n").strip()
        phi = []
        if deidentify_phi:
            text, phi = deidentify(text)
        tick("deidentification")

        sections = find_sections(text)
        sentences = split_sentences(text)
        tokens = [(m.group(), m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]
        tick("segmentation")

        entities = self._ner(text, tokens, sentences, sections)
        tick("ner")

        nkda = bool(NKDA_RE.search(text))
        self._allergy_context(text, entities, sentences, sections)
        self._assertions(text, entities, sentences)
        tick("assertion")

        relations = self._relations(text, entities)
        tick("relations")

        recommendations = self._recommendations(text, entities, relations, sentences, sections)
        tick("recommendations")

        ents = [asdict(e) for e in entities]
        rels = [asdict(r) for r in relations]
        summary = self._summary(ents, rels, recommendations, nkda)
        counts = {t: sum(1 for e in ents if e["type"] == t) for t in CLINICAL_TYPES + ATTRIBUTE_TYPES}
        mapped = [e for e in ents if e["type"] in CLINICAL_TYPES]
        tick("summary")
        return {
            "engine_version": VERSION,
            "text": text,
            "sections": [{k: s[k] for k in ("name", "header", "start", "end")} for s in sections],
            "sentence_count": len(sentences),
            "entities": ents,
            "relations": rels,
            "recommendations": recommendations,
            "summary": summary,
            "phi": phi,
            "metrics": {
                "counts": counts,
                "relations": len(rels),
                "coded_ratio": round(sum(1 for e in mapped if e["concept"]) / len(mapped), 3) if mapped else None,
                "timings_ms": timings,
                "total_ms": round(sum(timings.values()), 2),
            },
        }

    # ---- NER ----------------------------------------------------------------------------
    def _ner(self, text, tokens, sentences, sections) -> list[Entity]:
        found: list[Entity] = []
        taken = [False] * len(tokens)
        norm = [_norm(t[0]) for t in tokens]
        i = 0
        while i < len(tokens):
            match = None
            for n in range(min(self.max_len, len(tokens) - i), 0, -1):
                raw = tuple(t[0] for t in tokens[i:i + n])
                cands = self.abbr_index.get(raw)
                kind = "abbreviation"
                if not cands:
                    cands = self.phrase_index.get(tuple(norm[i:i + n]))
                    kind = "exact"
                if cands and self._abbr_ok(raw, text, tokens, i, n):
                    match = (n, cands, kind)
                    break
            if match:
                n, cands, kind = match
                c = cands[0]
                s, e = tokens[i][1], tokens[i + n - 1][2]
                found.append(self._make(text, s, e, c, kind, 0.97 if kind == "abbreviation" else 1.0))
                for k in range(i, i + n):
                    taken[k] = True
                i += n
                continue
            i += 1
        # misspelling recovery
        for idx, (tok, s, e) in enumerate(tokens):
            if taken[idx] or len(tok) < 6 or not tok.isalpha() or tok.lower() in _FUZZY_STOP:
                continue
            best = process.extractOne(tok.lower(), self.fuzzy_keys, scorer=fuzz.ratio, score_cutoff=85)
            if best and best[0][0] == tok[0].lower():
                c = self.fuzzy_vocab[best[0]][0]
                found.append(self._make(text, s, e, c, "fuzzy", round(best[1] / 100, 2)))
        # medication attributes
        for typ, pat in (("DOSAGE", DOSAGE_RE), ("FREQUENCY", FREQ_RE), ("ROUTE", ROUTE_RE), ("DURATION", DURATION_RE)):
            for m in pat.finditer(text):
                s, e = m.start(), m.end()
                if typ == "ROUTE" and m.group().lower() == "oral" and re.match(r"\s+(?:rehydration|iron)", text[e:e + 14], re.I):
                    continue
                if any(s < x.end and e > x.start for x in found):
                    continue
                found.append(Entity(id="", text=m.group(), start=s, end=e, type=typ, source="pattern", confidence=0.95))
        found.sort(key=lambda x: x.start)
        for k, ent in enumerate(found, 1):
            ent.id = f"E{k}"
            ent.section = self._section_at(sections, ent.start)
            ent.sentence = next((j for j, (a, b) in enumerate(sentences) if a <= ent.start < b), 0)
        return found

    def _make(self, text, s, e, c, kind, conf) -> Entity:
        return Entity(id="", text=text[s:e], start=s, end=e, type=c["type"], confidence=conf,
                      source="terminology" if kind != "fuzzy" else "fuzzy-match",
                      concept={"key": c["key"], "name": c["name"], "codes": c["codes"], "match": kind,
                               "score": conf})

    def _abbr_ok(self, raw, text, tokens, i, n) -> bool:
        """Disambiguate short ambiguous abbreviations using local context."""
        word = " ".join(raw)
        after = text[tokens[i + n - 1][2]:tokens[i + n - 1][2] + 12]
        before = text[max(0, tokens[i][1] - 14):tokens[i][1]].lower()
        if after.lstrip().startswith(":"):
            return False  # it is a section header (e.g. "PE:")
        if word == "RA" and re.search(r"(on|room|%)\s*$", before):
            return False  # "SpO2 97% on RA" = room air
        if word == "MS" and re.match(r"\s*(\d|mg|iv|prn)", after, re.I):
            return False  # morphine sulfate dosing, not multiple sclerosis
        if word == "HD" and re.match(r"\s*#?\d", after):
            return False  # hospital day
        if word in ("DM", "CP", "HA", "AF", "PE", "MS", "RA", "HD", "UA", "CT") and len(raw) == 1:
            return tokens[i][0].isupper()
        return True

    @staticmethod
    def _section_at(sections, pos) -> str:
        for s in sections:
            if s["start"] <= pos < s["end"]:
                return s["name"]
        return "General"

    def _allergy_context(self, text, entities, sentences, sections):
        for ent in entities:
            if ent.type not in ("MEDICATION", "ALLERGEN", "SYMPTOM"):
                continue
            a, b = sentences[ent.sentence] if sentences else (0, len(text))
            sent = text[a:b]
            trig = ALLERGY_TRIGGER.search(sent)
            in_allergy = ent.section == "Allergies" or (trig and a + trig.start() < ent.start)
            if ent.type == "MEDICATION" and in_allergy:
                ent.type = "ALLERGEN"
            elif ent.type == "SYMPTOM" and in_allergy:
                ent.context = "allergy_reaction"
        # food / environmental allergens outside an allergy context are ordinary words ("milk", "dust")
        entities[:] = [e for e in entities if not (e.type == "ALLERGEN" and e.concept and
                       e.concept["key"] not in self.med_keys and e.section != "Allergies" and
                       not ALLERGY_TRIGGER.search(text[sentences[e.sentence][0]:sentences[e.sentence][1]]))]

    # ---- 4. Assertion: ConText --------------------------------------------------------
    _NEG_FWD = r"\b(?:no|not|denies|denied|denying|without|negative for|free of|absence of|never had|no evidence of|no signs of|no history of|no complaints of|rules out|nor|non)\b"
    _NEG_BWD = r"\b(?:ruled out|was negative|is negative|were negative|unlikely|not seen|absent|resolved|denied)\b"
    _POS_FWD = r"\b(?:possible|probable|suspected|suspect|suspicious for|concern for|concerning for|rule out|r/o|cannot rule out|cannot exclude|questionable|query|may have|differential includes|likely|presumed)\b|\?"
    _POS_BWD = r"\b(?:is suspected|was suspected|is possible|is likely|to be ruled out|vs\.?|versus)\b"
    _HIST_FWD = r"\b(?:history of|h/o|hx of|past history of|previous|prior|status post|s/p|remote|known)\b"
    _HYPO_FWD = r"\b(?:if|should (?:he|she|they|patient) develop|in case of|return if|call if|watch for|monitor for|return for|seek care if|warning signs)\b"
    _FAM_FWD = r"\b(?:family history of|mother|father|brother|sister|mom|dad|grandmother|grandfather|aunt|uncle|sibling|parents?)\b"
    _TERM = re.compile(r"\b(?:but|however|although|though|except|aside from|apart from|which|presents with|complains of|reports|endorses|admits|positive for|notes|has|is having|now|currently|secondary to|due to)\b|[;:]", re.I)

    def _assertions(self, text, entities, sentences):
        rules = [("negated", self._NEG_FWD, self._NEG_BWD), ("uncertain", self._POS_FWD, self._POS_BWD),
                 ("historical", self._HIST_FWD, None), ("hypothetical", self._HYPO_FWD, None),
                 ("family", self._FAM_FWD, None)]
        pseudo = re.compile(r"\b(?:no increase|no change|not only|not certain if|gram negative|no further|without difficulty|not improve)\b", re.I)
        for ent in entities:
            if ent.type not in CLINICAL_TYPES:
                continue
            a, b = sentences[ent.sentence] if sentences else (0, len(text))
            sent = text[a:b]
            rel_s, rel_e = ent.start - a, ent.end - a
            flags = {}
            light_term = re.compile(r"\b(?:but|however|although|except)\b|[;]", re.I)
            for name, fwd, bwd in rules:
                term = light_term if name in ("family", "historical") else self._TERM
                hit = False
                for m in re.finditer(fwd, sent, re.I):
                    if m.end() > rel_s or pseudo.match(sent, m.start()):
                        continue
                    between = sent[m.end():rel_s]
                    if not term.search(between) and len(between.split()) <= 12:
                        hit = True
                if bwd:
                    for m in re.finditer(bwd, sent, re.I):
                        if m.start() >= rel_e and not self._TERM.search(sent[rel_e:m.start()]) and len(sent[rel_e:m.start()].split()) <= 6:
                            hit = True
                flags[name] = hit
            if ent.section == "Past History":
                flags["historical"] = True
            if ent.section == "Family History":
                flags["family"] = True
            if ent.section == "Plan" and ent.type in ("DISEASE", "SYMPTOM") and flags["hypothetical"]:
                pass
            asr = ent.assertion
            asr["negated"], asr["uncertain"] = flags["negated"], flags["uncertain"]
            asr["historical"], asr["hypothetical"] = flags["historical"], flags["hypothetical"]
            asr["experiencer"] = "family" if flags["family"] else "patient"
            asr["status"] = ("absent" if flags["negated"] else "family" if flags["family"] else
                             "hypothetical" if flags["hypothetical"] else "possible" if flags["uncertain"] else
                             "historical" if flags["historical"] else "present")

    # ---- 5. Relation extraction ------------------------------------------------------
    _TREAT_CUE = re.compile(r"\b(?:for|to treat|to control|to manage|treating|indicated for|given for|prescribed for|started for|therapy for)\b", re.I)
    _TREAT_REV = re.compile(r"\b(?:treated with|managed with|controlled with|on|started on|requiring|responded to|improved with)\b", re.I)
    _CAUSE_CUE = re.compile(r"\b(?:due to|secondary to|caused by|from|attributed to|related to|induced by|after starting|since starting|side effect of|associated with|in the setting of|from taking)\b|-induced|-related", re.I)
    _MANIFEST_CUE = re.compile(r"\b(?:with|presenting with|presented with|causing|manifesting as|complicated by|leading to|resulting in)\b", re.I)
    _TEST_CUE = re.compile(r"\b(?:for|to rule out|to evaluate|to assess|to monitor|to check|to exclude|r/o|to look for|for suspected)\b", re.I)

    def _relations(self, text, entities) -> list[Relation]:
        rels: list[Relation] = []
        by_sent: dict[int, list[Entity]] = {}
        for e in entities:
            by_sent.setdefault(e.sentence, []).append(e)

        def add(rtype, head, tail, conf, evidence):
            if not any(r.type == rtype and r.head == head.id and r.tail == tail.id for r in rels):
                rels.append(Relation(f"R{len(rels) + 1}", rtype, head.id, tail.id, round(conf, 2), evidence))

        def kb(med, target, field_name):
            c = med.concept and self.by_key.get(("MEDICATION", med.concept["key"]))
            return bool(c and target.concept and target.concept["key"] in c.get(field_name, []))

        for sent_ents in by_sent.values():
            meds = [e for e in sent_ents if e.type == "MEDICATION"]
            # medication attributes: attach to the nearest preceding medication, else the next one
            for att in (e for e in sent_ents if e.type in ATTRIBUTE_TYPES):
                prev = [m for m in meds if m.end <= att.start]
                nxt = [m for m in meds if m.start >= att.end]
                target = prev[-1] if prev else (nxt[0] if nxt else None)
                if target:
                    add("has_" + att.type.lower(), target, att, 0.95, "attribute pattern, nearest medication")
            for i, a in enumerate(sent_ents):
                for b in sent_ents[i + 1:]:
                    between = text[a.end:b.start]
                    others = [x for x in sent_ents if a.end <= x.start and x.end <= b.start and x.type in CLINICAL_TYPES]
                    if len(between) > 120:
                        continue
                    pair = (a.type, b.type)
                    # treats: MED/TREATMENT ... for DISEASE/SYMPTOM
                    if a.type in ("MEDICATION", "TREATMENT") and b.type in ("DISEASE", "SYMPTOM"):
                        cue = self._TREAT_CUE.search(between)
                        known = a.type == "MEDICATION" and kb(a, b, "treats")
                        nearer_med = any(x.type == a.type for x in others)
                        if self._CAUSE_CUE.search(between) and a.type == "MEDICATION" and not cue:
                            pass
                        elif cue and (not nearer_med or (known and not any(x.type == "MEDICATION" and kb(x, b, "treats") for x in others))):
                            add("treats", a, b, 0.95 if known else 0.8, f"cue '{cue.group()}'" + (" + indication in knowledge base" if known else ""))
                        elif known and not others:
                            add("treats", a, b, 0.7, "co-mention + indication in knowledge base")
                    if a.type in ("DISEASE", "SYMPTOM") and b.type in ("MEDICATION", "TREATMENT"):
                        cue = self._TREAT_REV.search(between)
                        known = b.type == "MEDICATION" and kb(b, a, "treats")
                        if cue and not self._CAUSE_CUE.search(between) and (known or len(others) <= 1):
                            add("treats", b, a, 0.9 if known else 0.75, f"cue '{cue.group()}'" + (" + indication in knowledge base" if known else ""))
                    # adverse effect: SYMPTOM due to MED  |  MED caused SYMPTOM
                    if pair == ("SYMPTOM", "MEDICATION") and self._CAUSE_CUE.search(between):
                        add("adverse_effect", b, a, 0.95 if kb(b, a, "ade") else 0.8, f"cue '{self._CAUSE_CUE.search(between).group()}'")
                    if pair == ("MEDICATION", "SYMPTOM") and re.search(r"\b(?:caused|causing|induced|led to|resulted in|gave (?:him|her|them))\b", between, re.I):
                        add("adverse_effect", a, b, 0.9, "causal verb between medication and symptom")
                    # symptom_of: SYMPTOM due to DISEASE | DISEASE with SYMPTOM
                    if pair == ("SYMPTOM", "DISEASE"):
                        cue = self._CAUSE_CUE.search(between) or re.search(r"\b(?:consistent with|suggestive of|likely|from)\b", between, re.I)
                        if cue:
                            add("symptom_of", a, b, 0.85, f"cue '{cue.group()}'")
                    if pair == ("DISEASE", "SYMPTOM"):
                        cue = self._MANIFEST_CUE.search(between)
                        if cue and len(between.split()) <= 10 and not re.search(r"\bpresent", between, re.I):
                            add("symptom_of", b, a, 0.75, f"cue '{cue.group()}'")
                    # allergy reaction
                    if a.type == "ALLERGEN" and b.type == "SYMPTOM" and b.context == "allergy_reaction":
                        if not any(x.type == "ALLERGEN" for x in others):
                            add("reaction", a, b, 0.9, "allergy context, nearest allergen")
                    # investigates: TEST for DISEASE/SYMPTOM
                    if a.type == "TEST" and b.type in ("DISEASE", "SYMPTOM"):
                        cue = self._TEST_CUE.search(between)
                        if cue:
                            add("investigates", a, b, 0.8, f"cue '{cue.group()}'")
        # document-level medication-indication reconciliation
        diseases = [e for e in entities if e.type in ("DISEASE", "SYMPTOM") and e.assertion["status"] in ("present", "historical", "possible")]
        linked = {e.concept["key"] for e in entities for r in rels if r.type == "treats" and r.head == e.id and e.concept}
        for med in (e for e in entities if e.type == "MEDICATION" and e.assertion["status"] != "absent"):
            if not med.concept or med.concept["key"] in linked:
                continue
            linked.add(med.concept["key"])
            for d in diseases:
                if kb(med, d, "treats"):
                    add("treats", med, d, 0.55, "medication-indication reconciliation (knowledge base, cross-sentence)")
                    break
        return rels

    # ---- 7. Treatment recommendations ------------------------------------------------
    _ACTIONS = [
        ("AVOID", r"\b(?:avoid|avoiding|do not take|do not use|contraindicated)\b"),
        ("STOP", r"\b(?:discontinue|discontinued|stop|stopped|hold|held|d/c|cease|withdraw)\b"),
        ("INCREASE", r"\b(?:increase|increased|uptitrate|titrate up|double|escalate)\b"),
        ("DECREASE", r"\b(?:decrease|decreased|reduce|reduced|taper|wean|lower)\b"),
        ("CONTINUE", r"\b(?:continue|continued|maintain|resume|remain on)\b"),
        ("START", r"\b(?:start|started|initiate|initiated|begin|commence|prescribe|prescribed|add|added|give|given|administer|trial of|will start|switch to|rx)\b"),
        ("REFER", r"\b(?:refer|referred|referral|consult|consultation)\b"),
        ("ORDER", r"\b(?:order|ordered|obtain|check|repeat|send|draw|get|schedule|scheduled|perform|arrange)\b"),
        ("FOLLOW_UP", r"\b(?:follow up|follow-up|f/u|return|recheck|review in|revisit|see again)\b"),
        ("ADVISE", r"\b(?:advise|advised|counsel|counseled|counselled|educate|educated|encourage|encouraged|recommend|recommended|instructed|should)\b"),
    ]
    _SPECIALTY = re.compile(r"\b(cardiology|nephrology|endocrinology|neurology|pulmonology|gastroenterology|rheumatology|dermatology|psychiatry|orthopedics|orthopaedics|oncology|urology|ophthalmology|ent|surgery|general surgery|physical therapy|dietitian|nutritionist|cardiologist|nephrologist|endocrinologist|neurologist|pulmonologist|gastroenterologist|rheumatologist|dermatologist|psychiatrist|surgeon|ophthalmologist|urologist)\b", re.I)
    _TIMING = re.compile(r"\b(?:in|within|after)\s+(?:\d+|one|two|three|four|six)(?:-\d+)?\s+(?:days?|weeks?|months?|hours?)\b|\b(?:tomorrow|today|next week|next month|immediately|stat|urgently|asap)\b", re.I)

    def _recommendations(self, text, entities, relations, sentences, sections) -> list[dict]:
        recs = []
        clause_split = re.compile(r";|,\s*(?=(?:and\s+)?(?:start|continue|stop|discontinue|increase|decrease|refer|order|check|follow|advise|recommend|repeat|obtain|schedule|hold)\b)|\s+and\s+(?=(?:start|continue|stop|discontinue|increase|decrease|refer|order|check|follow|advise|recommend|repeat|obtain|schedule|hold)\b)", re.I)
        for si, (a, b) in enumerate(sentences):
            section = self._section_at(sections, a)
            if section not in ("Plan", "Assessment", "General"):
                continue  # only plan-type sections carry treatment recommendations
            sent = text[a:b]
            hdr = re.match(r"\s*[A-Za-z][A-Za-z /&-]{0,40}:\s*", sent)
            if hdr and hdr.group().split(":")[0].strip().lower() in SECTION_HEADERS:
                a, sent = a + hdr.end(), sent[hdr.end():]
            parts, cursor = [], 0
            for m in clause_split.finditer(sent):
                parts.append((cursor, m.start()))
                cursor = m.end()
            parts.append((cursor, len(sent)))
            for ps, pe in parts:
                clause = sent[ps:pe].strip(" ,.-\t")
                if len(clause) < 4:
                    continue
                cs, ce = a + ps, a + pe
                action = next((name for name, pat in self._ACTIONS if re.search(pat, clause, re.I)), None)
                in_plan = section == "Plan"
                if not action and not in_plan:
                    continue
                c_ents = [e for e in entities if cs <= e.start < ce]
                targets = [e for e in c_ents if e.type in ("MEDICATION", "TREATMENT", "TEST") and e.assertion["status"] != "absent"]
                specialty = self._SPECIALTY.search(clause)
                if not action:
                    action = "START" if any(t.type in ("MEDICATION", "TREATMENT") for t in targets) else "ORDER" if targets else None
                if not action or (not targets and action not in ("REFER", "FOLLOW_UP", "ADVISE")):
                    continue
                if action == "ORDER" and targets and all(t.type in ("MEDICATION", "TREATMENT") for t in targets):
                    action = "START"
                reasons = {r.tail for r in relations if r.type in ("treats", "investigates") and r.head in {t.id for t in targets}}
                reasons |= {e.id for e in c_ents if e.type == "DISEASE" and e.assertion["status"] in ("present", "possible")}
                attrs = {}
                for t in targets:
                    for r in relations:
                        if r.head == t.id and r.type.startswith("has_"):
                            att = next(x for x in entities if x.id == r.tail)
                            attrs.setdefault(t.id, {})[r.type[4:]] = att.text
                timing = self._TIMING.search(clause)
                urgent = re.search(r"\b(?:stat|immediately|urgent|urgently|asap|emergency)\b", clause, re.I)
                recs.append({
                    "id": f"P{len(recs) + 1}",
                    "action": action,
                    "text": clause,
                    "section": section,
                    "targets": [{"entity": t.id, "type": t.type, "text": t.text,
                                 "name": t.concept["name"] if t.concept else t.text,
                                 "codes": t.concept["codes"] if t.concept else {}, **attrs.get(t.id, {})} for t in targets],
                    "reasons": [{"entity": e.id, "text": e.text, "name": e.concept["name"] if e.concept else e.text}
                                for e in entities if e.id in reasons],
                    "referral": specialty.group().title() if specialty and action in ("REFER", "ORDER", "FOLLOW_UP") else None,
                    "timing": timing.group() if timing else None,
                    "priority": "urgent" if urgent else "routine",
                })
        return recs

    # ---- 8. Summary -------------------------------------------------------------------
    def _summary(self, ents, rels, recs, nkda) -> dict:
        by_id = {e["id"]: e for e in ents}

        def view(e):
            return {"entity": e["id"], "text": e["text"], "name": e["concept"]["name"] if e["concept"] else e["text"],
                    "codes": e["concept"]["codes"] if e["concept"] else {}, "status": e["assertion"]["status"],
                    "confidence": e["confidence"]}

        def dedupe(items):
            seen, out = set(), []
            for it in items:
                k = (it["name"].lower(), it["status"])
                if k not in seen:
                    seen.add(k)
                    out.append(it)
            return out

        # document-level reconciliation: the Assessment's verdict on a disease overrides earlier mentions
        final = {}
        for e in ents:
            if e["type"] == "DISEASE" and e["concept"] and e["assertion"]["experiencer"] == "patient":
                k = e["concept"]["key"]
                rank = 2 if e["section"] == "Assessment" else 1 if e["section"] == "Plan" else 0
                if k not in final or rank >= final[k][0]:
                    final[k] = (rank, e["assertion"]["status"])
        avoided = {t["entity"] for p in recs if p["action"] == "AVOID" for t in p["targets"]}
        seen_p, problems = set(), []
        for e in ents:
            if e["type"] != "DISEASE" or not e["concept"] or e["assertion"]["experiencer"] != "patient":
                continue
            k = e["concept"]["key"]
            st = final[k][1]
            if k in seen_p or st not in ("present", "possible"):
                continue
            seen_p.add(k)
            v = view(e)
            v["status"] = st
            problems.append(v)
        history = dedupe([view(e) for e in ents if e["type"] in ("DISEASE", "TREATMENT") and e["assertion"]["status"] == "historical"])
        family = dedupe([view(e) for e in ents if e["type"] == "DISEASE" and e["assertion"]["experiencer"] == "family"])
        ruled_out = dedupe([view(e) for e in ents if e["type"] in ("DISEASE", "SYMPTOM") and e["assertion"]["status"] == "absent"])
        symptoms = dedupe([view(e) for e in ents if e["type"] == "SYMPTOM" and e["assertion"]["status"] in ("present", "possible")
                           and e.get("context") != "allergy_reaction"])
        meds = []
        for e in ents:
            if e["type"] != "MEDICATION" or e["assertion"]["status"] == "absent" or e["id"] in avoided:
                continue
            v = view(e)
            for r in rels:
                if r["head"] == e["id"] and r["type"].startswith("has_"):
                    v[r["type"][4:]] = by_id[r["tail"]]["text"]
            v["indications"] = sorted({by_id[r["tail"]]["concept"]["name"] if by_id[r["tail"]]["concept"] else by_id[r["tail"]]["text"]
                                       for r in rels if r["head"] == e["id"] and r["type"] == "treats"})
            v["adverse_effects"] = sorted({by_id[r["tail"]]["text"] for r in rels if r["head"] == e["id"] and r["type"] == "adverse_effect"})
            meds.append(v)
        merged = {}
        for m in meds:  # merge repeated mentions of the same drug
            cur = merged.setdefault(m["name"].lower(), m)
            if cur is not m:
                for k, val in m.items():
                    if isinstance(val, list):
                        cur[k] = sorted(set(cur.get(k, [])) | set(val))
                    elif k not in cur or not cur[k]:
                        cur[k] = val
        allergies = []
        for e in ents:
            if e["type"] != "ALLERGEN" or e["assertion"]["status"] == "absent":
                continue
            v = view(e)
            v["reactions"] = sorted({by_id[r["tail"]]["concept"]["name"] if by_id[r["tail"]]["concept"] else by_id[r["tail"]]["text"]
                                     for r in rels if r["head"] == e["id"] and r["type"] == "reaction"})
            allergies.append(v)
        alerts = []
        allergy_keys = {a["name"].lower() for a in allergies}
        for m in merged.values():
            if m["name"].lower() in allergy_keys:
                alerts.append(f"Allergy conflict: {m['name']} is listed as an allergen and also appears as a medication.")
            if m["name"].lower().startswith(("amoxicillin", "penicillin")) and "penicillin" in allergy_keys:
                alerts.append(f"Cross-reactivity: {m['name']} prescribed with a documented penicillin allergy.")
        for r in rels:
            if r["type"] == "adverse_effect":
                tail, head = by_id[r["tail"]], by_id[r["head"]]
                alerts.append(f"Possible adverse drug event: {(tail['concept'] or {}).get('name', tail['text'])} attributed to {(head['concept'] or {}).get('name', head['text'])}.")
        return {"problems": problems, "symptoms": symptoms, "medications": list(merged.values()),
                "allergies": dedupe(allergies), "nkda": nkda and not allergies, "past_history": history,
                "family_history": family, "ruled_out": ruled_out, "recommendations": len(recs),
                "alerts": sorted(set(alerts))}


# --------------------------------------------------------------------------------------------
# FHIR R4 export
# --------------------------------------------------------------------------------------------
SYSTEMS = {"SNOMED CT": "http://snomed.info/sct", "ICD-10-CM": "http://hl7.org/fhir/sid/icd-10-cm",
           "RxNorm": "http://www.nlm.nih.gov/research/umls/rxnorm", "LOINC": "http://loinc.org"}


def _cc(item: dict) -> dict:
    codings = [{"system": SYSTEMS[s], "code": c, "display": item.get("name")} for s, c in (item.get("codes") or {}).items() if c]
    return {"coding": codings, "text": item.get("text") or item.get("name")}


def to_fhir(result: dict, patient_ref: str = "Patient/example") -> dict:
    """Convert an analysis into a FHIR R4 collection Bundle."""
    entries = []
    ents = {e["id"]: e for e in result["entities"]}

    def add(res):
        res["id"] = str(uuid.uuid4())
        entries.append({"fullUrl": f"urn:uuid:{res['id']}", "resource": res})
        return f"urn:uuid:{res['id']}"

    cond_refs = {}
    for e in result["entities"]:
        if e["type"] != "DISEASE":
            continue
        st = e["assertion"]["status"]
        if e["assertion"]["experiencer"] == "family":
            continue
        view = {"name": e["concept"]["name"] if e["concept"] else e["text"], "codes": e["concept"]["codes"] if e["concept"] else {}, "text": e["text"]}
        cond_refs[e["id"]] = add({
            "resourceType": "Condition",
            "clinicalStatus": {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/condition-clinical",
                                           "code": "resolved" if st == "historical" else "inactive" if st == "absent" else "active"}]},
            "verificationStatus": {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/condition-ver-status",
                                               "code": {"absent": "refuted", "possible": "provisional"}.get(st, "confirmed")}]},
            "category": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/condition-category", "code": "problem-list-item"}]}],
            "code": _cc(view), "subject": {"reference": patient_ref},
        })
    for e in result["entities"]:
        if e["type"] == "SYMPTOM" and e.get("context") != "allergy_reaction" and e["assertion"]["experiencer"] == "patient":
            view = {"name": e["concept"]["name"] if e["concept"] else e["text"], "codes": e["concept"]["codes"] if e["concept"] else {}, "text": e["text"]}
            add({"resourceType": "Observation", "status": "preliminary", "code": _cc(view),
                 "subject": {"reference": patient_ref}, "valueBoolean": e["assertion"]["status"] != "absent"})
    s = result["summary"]
    for m in s["medications"]:
        reasons = [cond_refs[r["tail"]] for r in result["relations"] if r["type"] == "treats" and r["head"] == m["entity"] and r["tail"] in cond_refs]
        sig = " ".join(x for x in (m.get("dosage"), m.get("route"), m.get("frequency"), m.get("duration")) if x)
        res = {"resourceType": "MedicationStatement", "status": "active" if m["status"] == "present" else "unknown",
               "medicationCodeableConcept": _cc(m), "subject": {"reference": patient_ref}}
        if sig:
            res["dosage"] = [{"text": sig}]
        if reasons:
            res["reasonReference"] = [{"reference": r} for r in reasons]
        add(res)
    for a in s["allergies"]:
        res = {"resourceType": "AllergyIntolerance",
               "clinicalStatus": {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/allergyintolerance-clinical", "code": "active"}]},
               "code": _cc(a), "patient": {"reference": patient_ref}}
        if a["reactions"]:
            res["reaction"] = [{"manifestation": [{"text": r} for r in a["reactions"]]}]
        add(res)
    for p in result["recommendations"]:
        for t in p["targets"]:
            if t["type"] == "MEDICATION" and p["action"] in ("START", "INCREASE", "DECREASE", "CONTINUE"):
                add({"resourceType": "MedicationRequest", "status": "draft", "intent": "plan",
                     "medicationCodeableConcept": _cc(t), "subject": {"reference": patient_ref},
                     "note": [{"text": f"{p['action']}: {p['text']}"}]})
            elif t["type"] in ("TEST", "TREATMENT"):
                add({"resourceType": "ServiceRequest", "status": "draft", "intent": "plan", "priority": p["priority"],
                     "code": _cc(t), "subject": {"reference": patient_ref}, "note": [{"text": p["text"]}]})
        if p["action"] == "REFER" and p["referral"]:
            add({"resourceType": "ServiceRequest", "status": "draft", "intent": "plan", "priority": p["priority"],
                 "code": {"text": f"Referral to {p['referral']}"}, "subject": {"reference": patient_ref}})
    return {"resourceType": "Bundle", "type": "collection", "entry": entries}


_ENGINE: ClinicalNLP | None = None


def get_engine() -> ClinicalNLP:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = ClinicalNLP()
    return _ENGINE
