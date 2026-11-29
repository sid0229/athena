"""Fusion layer: extraction (Branch A) + verification (Branch B) -> one explainable report.

    analyze(note_text) -> Report

1. Group extracted mentions into one entry per drug; decide status from the
   note's medication sections (discharge list = active) and LLM status words.
2. Reconcile admission vs discharge lists (omitted / new / dose changed).
3. Run the deterministic checker on *active* medications.
4. Score each finding: risk = severity × evidence × min(confidence of the drugs),
   tier it (critical / review / info), and attach a plain-language explanation.

Every interaction finding is traceable to a KB record (sources, DDInter grade or
derived template evidence) and to the note text spans of both drugs. The LLM
never contributes to the risk judgement except through extraction confidence.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache

from athena.config import load_config
from athena.extraction.align import Mention
from athena.extraction.pipeline import ExtractionResult, MedicationExtractor
from athena.fusion.sections import Section, medication_sections, section_of
from athena.normalize.normalizer import Normalized
from athena.verification.checker import InteractionChecker, Medication, PairResult, PairStatus

TIER_ORDER = {"critical": 0, "review": 1, "info": 2}
HELD_WORDS = {"held", "hold", "withheld", "stopped", "discontinued", "discontinue", "stop", "dc'd", "d/c"}
# Deterministic status cue in the same sentence as a mention (backs up the LLM status).
_STATUS_CUE = re.compile(r"\b(held|hold|holding|withheld|stopped|stop|discontinued?|dc'?d|d/?c'?d?)\b", re.I)
_INLINE_LIST_STATUS = re.compile(r"(?:[-–—:,]\s*|\(\s*|\[)(held|hold|withheld|stopped|discontinued?|dc'?d|d/?c)\b", re.I)
_OBJECT_FILLERS = {"the", "his", "her", "their", "home", "all", "patient's", "pt's", "outpatient"}
_COORD_FILLERS = {"and", "or", ",", "&"}
_NEGATED_CUE = re.compile(r"\b(not|never|no longer)\s+(be\s+|on\s+)?$", re.I)
_CONDITIONAL_HOLD = re.compile(r"hold\s+(?:for|if|when|unless|parameters?)\b", re.I)
_SENT_END = re.compile(r"[.;\n]\s")
# Context that makes a mention *not* a current medication (used when the note has no discharge list):
# allergy, negation, history ("allergic to aspirin", "no aspirin", "h/o amiodarone toxicity").
_ALLERGY_CUE = re.compile(
    r"\b(?:allerg\w*|intoleran\w*|reaction to|rash (?:with|from|to)|anaphylaxis|avoid)\b[^.;\n]{0,40}$", re.I)
_NEG_HISTORY_CUE = re.compile(
    r"\b(?:no|not on|not taking|never|denies|without|h/o|history of|previously (?:on|took|taking)|prior)\b"
    r"(?P<gap>[^.;\n]{0,40})$", re.I)
_ACTIVE_CLAUSE = re.compile(
    r",|\b(?:on|takes?|taking|continues?|continued|started|initiated|given|prescribed|receiving|using|uses)\b", re.I)
_ALLERGY_HEADER = re.compile(r"^[ \t]*(?:drug\s+)?allerg(?:y|ies)[^:\n]*:", re.I | re.M)
_NON_ALLERGY_HEADER = re.compile(r"^[ \t]*([A-Za-z][A-Za-z0-9 /&'(),-]{1,50}):(?=\s)", re.M)


def _rule_status(text: str, start: int, end: int, other_drugs: list[tuple[int, int]], *, line_only: bool = False) -> str:
    """'held'/'stopped' if a cue word in the mention's sentence refers to this mention.

    A cue refers to the nearest drug *before* it in the sentence ("Simvastatin was held
    while on clarithromycin" -> simvastatin); only if no drug precedes it, to the nearest
    drug after it ("held lisinopril", "discontinued metformin"). Coordinates ("and", ",")
    bind adjacent drugs in the same phrase ("Held aspirin and clopidogrel")."""
    lo = max(start - 80, 0)
    b = [m.end() for m in _SENT_END.finditer(text, lo, start)]
    lo = b[-1] if b else lo
    m = _SENT_END.search(text, end, end + 80)
    hi = m.start() if m else min(end + 80, len(text))
    if line_only:
        nl_lo = text.rfind("\n", lo, start)
        if nl_lo != -1:
            lo = nl_lo + 1
        nl_hi = text.find("\n", end, hi)
        if nl_hi != -1:
            hi = nl_hi
    drugs = sorted([(s0, e0) for s0, e0 in other_drugs if lo <= s0 and e0 <= hi] + [(start, end)])
    for cue in _STATUS_CUE.finditer(text, lo, hi):
        if _NEGATED_CUE.search(text[max(cue.start() - 20, lo):cue.start()]):
            continue  # "was not held"
        if _CONDITIONAL_HOLD.match(text, cue.start(), hi):
            continue  # "hold for SBP < 100" / "hold if HR < 60" = active order with hold parameter
        before = [d for d in drugs if d[1] <= cue.start()]
        after = [d for d in drugs if d[0] >= cue.end()]
        # verb -> object: a drug right after the cue ("held aspirin", "held her home lisinopril")
        between = text[cue.end():after[0][0]].lower().split() if after else None
        targets: list[tuple[int, int]] = []
        if after and set(between) <= _OBJECT_FILLERS:
            targets.append(after[0])
            for nxt in after[1:]:
                gap = text[targets[-1][1]:nxt[0]].lower().replace(",", " ").split()
                if set(gap) <= _COORD_FILLERS:
                    targets.append(nxt)
                else:
                    break
        elif before:
            targets.append(before[-1])
            for prev in reversed(before[:-1]):
                gap = text[prev[1]:targets[-1][0]].lower().replace(",", " ").split()
                if set(gap) <= _COORD_FILLERS:
                    targets.append(prev)
                else:
                    break
        elif after:
            targets.append(after[0])
        if (start, end) in targets:
            w = cue.group(1).lower()
            return "held" if w.startswith("hold") or w in ("held", "withheld") else "stopped"
    return ""


def _not_current(text: str, start: int) -> bool:
    """True if a mention is in an allergy list or negated / historical in its sentence."""
    hdr = None
    for h in _ALLERGY_HEADER.finditer(text, 0, start):
        hdr = h
    if hdr and "\n\n" not in text[hdr.end():start] and start - hdr.end() < 400:
        between = text[hdr.end():start]
        ended_by_header = any(
            not re.search(r"allerg|intoleran|reaction|rash|anaphylaxis", m.group(1), re.I)
            for m in _NON_ALLERGY_HEADER.finditer(between)
        )
        if not ended_by_header:
            return True
    b = [m.end() for m in _SENT_END.finditer(text, max(start - 80, 0), start)]
    lo = b[-1] if b else max(start - 80, 0)
    ctx = text[lo:start]
    if _ALLERGY_CUE.search(ctx):
        return True
    m = _NEG_HISTORY_CUE.search(ctx)
    return bool(m and not _ACTIVE_CLAUSE.search(m.group("gap")))


# ---------------------------------------------------------------- data model

@dataclass
class MentionRef:
    start: int
    end: int
    text: str
    section: str | None      # admission | discharge | None
    sources: list[str]


@dataclass
class MedEntry:
    id: str
    name: str                # display name (canonical drug name(s) or raw text)
    raw: str                 # representative text as written in the note
    norm_status: str         # mapped | ambiguous | drug_class | unmapped | non_drug
    norm_stage: str
    kb_names: list[str]
    mentions: list[MentionRef]
    attributes: dict[str, str]
    in_admission: bool
    in_discharge: bool
    text_status: str         # status word from the LLM, if any
    status: str              # active | held | stopped | mentioned
    confidence: float = 0.0
    confidence_parts: dict[str, float] = field(default_factory=dict)
    admission_attributes: dict[str, str] = field(default_factory=dict)


@dataclass
class Finding:
    id: str
    type: str                # INTERACTION | DUPLICATE_THERAPY | OMISSION | NEW_MEDICATION | DOSE_CHANGE | NOT_CHECKED | NOT_COVERED
    tier: str
    risk: float
    title: str
    meds: list[str]          # MedEntry ids
    explanation: list[str]
    evidence: dict
    needs_verification: bool = False


@dataclass
class Report:
    medications: list[MedEntry]
    findings: list[Finding]
    meta: dict

    def to_dict(self) -> dict:
        return {"medications": [asdict(m) for m in self.medications],
                "findings": [asdict(f) for f in self.findings], "meta": self.meta}

    @property
    def report_hash(self) -> str:
        return self.meta["report_hash"]


# ---------------------------------------------------------------- helpers

def _canon_attr(v: str) -> str:
    return re.sub(r"\s+", "", v.lower())


def _detection_score(sources: set[str], cfg: dict) -> float:
    llm = bool(sources & {"llm", "propagated"})
    other = sources & {"scispacy", "dictionary"}
    if llm and other:
        return cfg["llm+other"]
    if llm:
        return cfg["llm"]
    return cfg["other_multi"] if len(other) > 1 else cfg["other"]


def _mention_local_route(m: Mention, kb_names: tuple[str, ...]) -> str | None:
    parts = [m.drug.text] + [sp[0].text for k in ("Route", "Form") if (sp := m.attributes.get(k))]
    text = " ".join(parts)
    for route, rx in _LOCAL_ROUTE:
        if rx.search(text):
            return route
    if re.search(r"\bpatch", text, re.I) and set(kb_names) & _LOCAL_PATCH_DRUGS:
        return "topical"
    return None


def _group_key(norm: Normalized, text: str, route: str | None = None) -> str:
    if norm.status in ("mapped", "ambiguous") and norm.drugs:
        base = "D:" + "+".join(sorted(norm.drugs))
    else:
        base = "T:" + re.sub(r"\s+", " ", text.lower()).strip()
    return f"{base}|{route}" if route else base


# ---------------------------------------------------------------- medication list

def build_medications(ex: ExtractionResult, sections: list[Section], cfg: dict) -> list[MedEntry]:
    spans = [(m.drug.start, m.drug.end) for m in ex.mentions]
    ablation = cfg.get("ablation", {})
    route_aware = cfg.get("route_aware", False) and ablation.get("route_aware", True)
    for m in ex.mentions:
        if not m.status:
            if not section_of(m.drug.start, sections):
                others = [sp for sp in spans if sp != (m.drug.start, m.drug.end)]
                m.status = _rule_status(ex.text, m.drug.start, m.drug.end, others)
            else:
                eol = ex.text.find("\n", m.drug.end)
                tail = ex.text[m.drug.end:(len(ex.text) if eol == -1 else eol)]
                if mm := _INLINE_LIST_STATUS.search(tail):
                    if (not _NEGATED_CUE.search(tail[max(0, mm.start(1) - 20):mm.start(1)])
                            and not _CONDITIONAL_HOLD.match(tail, mm.start(1))):
                        w = mm.group(1).lower()
                        m.status = "held" if w.startswith("hold") or w in ("held", "withheld") else "stopped"
                if not m.status:
                    others = [sp for sp in spans if sp != (m.drug.start, m.drug.end)]
                    m.status = _rule_status(ex.text, m.drug.start, m.drug.end, others, line_only=True)
    groups: dict[str, list[tuple[Mention, Normalized, Section | None]]] = {}
    for m in ex.mentions:
        norm = ex.normalized[(m.drug.start, m.drug.end)]
        if norm.status == "non_drug":
            continue
        m_route = _mention_local_route(m, norm.drugs) if route_aware else None
        groups.setdefault(_group_key(norm, m.drug.text, m_route), []).append(
            (m, norm, section_of(m.drug.start, sections)))

    has_discharge = any(s.kind == "discharge" for s in sections)
    wc, ds, ss = cfg["confidence_weights"], cfg["detection_score"], cfg["status_score"]
    entries = []
    for key, items in groups.items():
        norm = items[0][1]
        in_adm = any(s and s.kind == "admission" for *_, s in items)
        in_dis = any(s and s.kind == "discharge" for *_, s in items)

        def best(kind):
            cands = [m for m, _, s in items if (s.kind if s else None) == kind]
            return max(cands, key=lambda m: len(m.attributes), default=None)

        rep = best("discharge") or best("admission") or max((m for m, *_ in items), key=lambda m: len(m.attributes))
        adm = best("admission")
        status_words = {(m.status or "").lower() for m, *_ in items if m.status}
        text_status = next((w for w in ("stopped", "discontinued", "d/c", "dc'd", "held", "hold", "withheld", "changed", "started") if w in status_words), "")

        if has_discharge:
            if in_dis and not (status_words & HELD_WORDS and all(
                    (m.status or "").lower() in HELD_WORDS for m, _, s in items if s and s.kind == "discharge")):
                status = "active"
            elif status_words & HELD_WORDS:
                status = "stopped" if status_words & {"stopped", "stop", "discontinued", "discontinue", "dc'd", "d/c"} else "held"
            else:
                status = "mentioned"
            status_conf = ss["discharge_list"] if in_dis else ss["inferred"]
        else:
            # No discharge list: a drug is active unless the note holds/stops it, or every mention
            # is an allergy / negated / historical reference ("allergic to aspirin").
            if status_words & HELD_WORDS:
                status = "stopped" if status_words & {"stopped", "stop", "discontinued", "discontinue", "dc'd", "d/c"} else "held"
            elif all(_not_current(ex.text, m.drug.start) for m, *_ in items):
                status = "mentioned"
            else:
                status = "active"
            status_conf = ss["inferred"]

        sources = set().union(*(m.sources for m, *_ in items))
        parts = {
            "detection": _detection_score(sources, ds),
            "normalization": norm.score if norm.status == "mapped" else (0.5 if norm.status == "ambiguous" else 0.0),
            "status": status_conf,
        }
        conf = round(sum(wc[k] * v for k, v in parts.items()), 3)
        entries.append(MedEntry(
            id=key, name=" + ".join(norm.drugs) if norm.drugs else rep.drug.text,
            raw=rep.drug.text, norm_status=norm.status, norm_stage=norm.stage, kb_names=list(norm.drugs),
            mentions=[MentionRef(m.drug.start, m.drug.end, m.drug.text, s.kind if s else None, sorted(m.sources))
                      for m, _, s in items],
            attributes={t: sp[0].text for t, sp in rep.attributes.items() if sp},
            admission_attributes={t: sp[0].text for t, sp in adm.attributes.items() if sp} if adm else {},
            in_admission=in_adm, in_discharge=in_dis, text_status=text_status, status=status,
            confidence=conf, confidence_parts=parts,
        ))
    entries.sort(key=lambda e: ({"active": 0, "held": 1, "stopped": 2, "mentioned": 3}[e.status], e.name.lower()))
    return entries


# ---------------------------------------------------------------- findings

def _tier(risk: float, cfg: dict) -> str:
    t = cfg["tiers"]
    return "critical" if risk >= t["critical"] else "review" if risk >= t["review"] else "info"


def _interaction_finding(p: PairResult, entries: dict[str, MedEntry], cfg: dict) -> Finding:
    a, b = entries[p.med_a.ref], entries[p.med_b.ref]
    sev_w = cfg["severity_weight"][p.severity]
    if p.severity_basis == "derived":
        sev_w *= cfg["derived_severity_factor"]
    ev_w = cfg["evidence_weight"]["two_sources" if len(p.sources) > 1 else "one_source"]
    use_conf = cfg.get("ablation", {}).get("extraction_confidence", True)
    conf = min(a.confidence, b.confidence) if use_conf else 1.0
    risk = round(sev_w * ev_w * conf, 3)
    risk_line = f"Risk {risk:.2f} = severity {sev_w:.2f} × evidence {ev_w:.2f} × extraction confidence {conf:.2f}."
    tier = _tier(risk, cfg)
    verify = False
    if p.severity == "Major" and cfg["never_suppress_major"] and tier != "critical":
        tier, verify = "review", True

    why = [f"{a.raw!r} → {p.a.name}; {b.raw!r} → {p.b.name} (from the note text)."]
    if p.rule:
        why.append(f"High-alert rule — {p.rule.name}: {p.rule.effect} (source: {p.rule.source}).")
    if p.ddinter_level:
        why.append(f"DDInter grades this pair: {p.ddinter_level}.")
    for m in p.mechanisms[:3]:
        why.append(f"DrugBank: {m.text}")
    if p.severity_basis == "derived":
        m = p.mechanisms[0]
        why.append(f"Severity {p.severity} is derived: {m.pct_major:.0f}% of {m.n_overlap_graded} "
                   f"comparable DrugBank pairs are graded Major by DDInter.")
    why.append(risk_line)
    if verify:
        why.append("Possible Major interaction with lower extraction confidence — verify the extracted drugs.")
    return Finding(
        id=f"INT:{p.a.concept_id}|{p.b.concept_id}", type="INTERACTION", tier=tier, risk=risk,
        title=f"{p.severity} interaction: {p.a.name} + {p.b.name}", meds=[a.id, b.id], explanation=why,
        evidence={"severity": p.severity, "severity_basis": p.severity_basis, "sources": list(p.sources),
                  "ddinter_level": p.ddinter_level,
                  "mechanisms": [asdict(m) for m in p.mechanisms],
                  "rule": ({"id": p.rule.id, "name": p.rule.name, "effect": p.rule.effect, "source": p.rule.source}
                           if p.rule else None),
                  "confidence": {a.id: a.confidence_parts, b.id: b.confidence_parts}},
        needs_verification=verify,
    )


def reconciliation_findings(entries: list[MedEntry], sections: list[Section]) -> list[Finding]:
    kinds = {s.kind for s in sections}
    if not {"admission", "discharge"} <= kinds:
        return []
    out = []
    for e in entries:
        if e.norm_status in ("non_drug",):
            continue
        if e.in_admission and not e.in_discharge:
            explained = e.status in ("held", "stopped") or e.text_status in ("held", "stopped", "discontinued")
            out.append(Finding(
                id=f"OMIT:{e.id}", type="OMISSION", tier="info" if explained else "review",
                risk=0.2 if explained else 0.5,
                title=f"{'Stopped/held' if explained else 'Not on discharge list'}: {e.name}",
                meds=[e.id],
                explanation=[f"{e.raw!r} is listed on admission but not on the discharge list."] + (
                    [f"The note says it was {e.text_status or e.status}."] if explained else
                    ["No reason found in the note — confirm the omission is intended."]),
                evidence={"admission_attributes": e.admission_attributes},
            ))
        elif e.in_discharge and not e.in_admission:
            out.append(Finding(
                id=f"NEW:{e.id}", type="NEW_MEDICATION", tier="info", risk=0.1,
                title=f"New at discharge: {e.name}", meds=[e.id],
                explanation=[f"{e.raw!r} is on the discharge list but not on the admission list."],
                evidence={"attributes": e.attributes},
            ))
        elif e.in_admission and e.in_discharge:
            a, d = e.admission_attributes.get("Strength"), e.attributes.get("Strength")
            if a and d and _canon_attr(a) != _canon_attr(d):
                out.append(Finding(
                    id=f"DOSE:{e.id}", type="DOSE_CHANGE", tier="review", risk=0.4,
                    title=f"Strength changed: {e.name} {a} → {d}", meds=[e.id],
                    explanation=[f"Admission strength {a!r}, discharge strength {d!r}.",
                                 "Confirm the change is intended."],
                    evidence={"admission": a, "discharge": d},
                ))
    return out


# ---------------------------------------------------------------- entry point

# Local routes that DDInter models as separate concepts. Transdermal patches are systemic
# (fentanyl, clonidine, nitroglycerin...), so "patch" counts as topical only for local analgesics.
_LOCAL_ROUTE = [
    ("ophthalmic", re.compile(r"\b(ophthalmic|ophth|ophtho|eye|eyes|ou)\b", re.I)),
    ("otic", re.compile(r"\b(otic|ear|ears)\b", re.I)),
    ("nasal", re.compile(r"\b(nasal|intranasal|nostrils?|nares)\b", re.I)),
    ("topical", re.compile(r"\b(topical|topically|tp|cream|ointment|lotion|gel|apply|affected area|skin)\b", re.I)),
]
_LOCAL_PATCH_DRUGS = {"lidocaine", "diclofenac", "capsaicin", "menthol"}


def local_route(e: "MedEntry") -> str | None:
    """Local route of a medication from its extracted Route/Form and the drug text, if any."""
    text = " ".join([e.raw, e.attributes.get("Route", ""), e.attributes.get("Form", "")])
    for route, rx in _LOCAL_ROUTE:
        if rx.search(text):
            return route
    if re.search(r"\bpatch", text, re.I) and set(e.kb_names) & _LOCAL_PATCH_DRUGS:
        return "topical"
    return None


@lru_cache(maxsize=1)
def _default_checker() -> InteractionChecker:
    return InteractionChecker()


def _build_report_from_entries(entries: list[MedEntry], sections: list[Section],
                               checker: InteractionChecker, cfg: dict,
                               meta_base: dict) -> Report:
    ablation = cfg.get("ablation", {})
    by_id = {e.id: e for e in entries}

    active = [e for e in entries if e.status == "active" and e.norm_status != "non_drug"]
    route_aware = cfg.get("route_aware", False) and ablation.get("route_aware", True)
    check = checker.check([Medication(e.raw, "active", ref=e.id, route=local_route(e) if route_aware else None)
                           for e in active])

    findings = [_interaction_finding(p, by_id, cfg) for p in check.interactions]
    for d in check.duplicates:
        meds = [by_id[m.ref] for m in d.medications if m.ref in by_id]
        if not meds:
            continue
        conf = min(m.confidence for m in meds)
        findings.append(Finding(
            id=f"DUP:{d.concept.concept_id}", type="DUPLICATE_THERAPY", tier="review",
            risk=round(0.6 * conf, 3), title=f"Duplicate therapy: {d.concept.name}", meds=[m.id for m in meds],
            explanation=[f"{d.concept.name} is contained in: " + ", ".join(repr(m.raw) for m in meds) + "."],
            evidence={"concept": d.concept.concept_id},
        ))
    findings += reconciliation_findings(entries, sections)

    unchecked = [by_id[m.ref] for m, _ in check.unchecked if m.ref in by_id]
    if unchecked:
        findings.append(Finding(
            id="NOT_CHECKED", type="NOT_CHECKED", tier="info", risk=0.0,
            title=f"{len(unchecked)} active medication(s) could not be checked", meds=[e.id for e in unchecked],
            explanation=[f"{e.raw!r}: {e.norm_status.replace('_', ' ')}" for e in unchecked]
            + ["Interactions involving these were NOT checked — review manually."],
            evidence={},
        ))
    not_cov = [p for p in check.pairs if p.status is PairStatus.NOT_COVERED]
    if not_cov:
        findings.append(Finding(
            id="NOT_COVERED", type="NOT_COVERED", tier="info", risk=0.0,
            title=f"{len(not_cov)} drug pair(s) not covered by any interaction source",
            meds=sorted({x for p in not_cov for x in (p.med_a.ref, p.med_b.ref) if x in by_id}),
            explanation=[f"{p.a.name} + {p.b.name}" for p in not_cov[:20]]
            + ["No source covers both drugs: absence of a record does not mean the pair is safe."],
            evidence={"pairs": [{"a": p.a.concept_id, "b": p.b.concept_id, "a_name": p.a.name, "b_name": p.b.name}
                                for p in not_cov]},
        ))
    findings.sort(key=lambda f: (TIER_ORDER[f.tier], -f.risk, f.title))

    meta = {
        **meta_base,
        "sections": [asdict(s) for s in sections],
        "counts": {
            "medications": len(entries), "active": len(active),
            "pairs_checked": len(check.pairs),
            "interactions": len(check.interactions),
            "no_known_interaction": check.count(PairStatus.NO_KNOWN_INTERACTION),
            "not_covered": len(not_cov),
            "tiers": {t: sum(f.tier == t for f in findings) for t in TIER_ORDER},
        },
    }
    report = Report(entries, findings, meta)
    payload = json.dumps({"medications": [asdict(m) for m in entries],
                          "findings": [asdict(f) for f in findings]}, sort_keys=True)
    meta["report_hash"] = hashlib.sha256(payload.encode()).hexdigest()
    return report


def analyze(text: str, extractor: MedicationExtractor | None = None,
            checker: InteractionChecker | None = None, fusion_cfg: dict | None = None) -> Report:
    full_cfg = load_config()
    cfg = copy.deepcopy(fusion_cfg) if fusion_cfg is not None else copy.deepcopy(full_cfg["fusion"])
    ablation = full_cfg.get("ablation", {})
    cfg.setdefault("ablation", ablation)
    extractor = extractor or MedicationExtractor("hybrid")
    checker = checker or _default_checker()

    ex = extractor.extract(text)
    use_sections = ablation.get("section_parser", True)
    sections = medication_sections(text) if use_sections else []
    entries = build_medications(ex, sections, cfg)

    meta_base = {
        "extraction_mode": ex.mode,
        "extraction_seconds": round(ex.seconds, 2),
        "warnings": ex.warnings,
        "llm_model": getattr(extractor.llm, "model", None),
        "model_version": getattr(extractor.llm, "model", None),
    }
    return _build_report_from_entries(entries, sections, checker, cfg, meta_base)


_VALID_STATUSES = {"active", "held", "stopped", "mentioned"}


def analyze_medications(medications: list[dict | MedEntry], text: str = "",
                        checker: InteractionChecker | None = None,
                        fusion_cfg: dict | None = None,
                        sections: list[Section] | None = None,
                        extraction_mode: str = "corrected",
                        llm_model: str | None = None) -> Report:
    full_cfg = load_config()
    cfg = copy.deepcopy(fusion_cfg) if fusion_cfg is not None else copy.deepcopy(full_cfg["fusion"])
    ablation = full_cfg.get("ablation", {})
    cfg.setdefault("ablation", ablation)
    checker = checker or _default_checker()
    wc = cfg["confidence_weights"]

    if sections is None:
        use_sections = ablation.get("section_parser", True)
        sections = medication_sections(text) if (text and use_sections) else []

    entries: list[MedEntry] = []
    seen_ids: set[str] = set()
    for m in medications:
        if isinstance(m, MedEntry):
            entries.append(m)
            seen_ids.add(m.id)
            continue

        raw_val = str(m.get("raw") or "").strip()
        name_val = str(m.get("name") or "").strip()
        if not (raw_val or name_val):
            continue
        edited_drug = False
        if raw_val and name_val:
            raw_norm = checker.normalizer.normalize(raw_val)
            expected_name = " + ".join(raw_norm.drugs) if raw_norm.drugs else raw_val
            if name_val.lower() != expected_name.lower() and name_val.lower() != raw_val.lower():
                edited_drug = True
        raw = name_val if (edited_drug or not raw_val) else raw_val
        attrs = dict(m.get("attributes") or {})
        for attr_name in ("Strength", "Route", "Frequency", "Dosage", "Form", "Duration"):
            lower_k = attr_name.lower()
            if lower_k in m and m[lower_k]:
                attrs[attr_name] = str(m[lower_k])
        norm = checker.normalizer.normalize(raw)
        if m.get("norm_status") == "non_drug" and norm.status in ("non_drug", "unmapped"):
            norm = Normalized(raw, (), norm.stage, norm.score, "non_drug")
        norm_score = norm.score if norm.status == "mapped" else (0.5 if norm.status == "ambiguous" else 0.0)
        status_raw = str(m.get("status") or "active").strip().lower()
        if norm.status == "non_drug":
            status = "mentioned"
        elif status_raw in ("discontinued", "discontinue", "stop", "dc'd", "d/c"):
            status = "stopped"
        elif status_raw in ("hold", "withheld"):
            status = "held"
        elif status_raw in _VALID_STATUSES:
            status = status_raw
        else:
            status = "active"
        if edited_drug or "confidence_parts" not in m:
            conf_parts = {"detection": 1.0, "normalization": norm_score, "status": 1.0}
            conf = round(sum(wc[k] * v for k, v in conf_parts.items()), 3)
        else:
            conf_parts = dict(m["confidence_parts"])
            conf_parts["normalization"] = norm_score
            conf = float(m["confidence"]) if "confidence" in m else round(sum(wc[k] * v for k, v in conf_parts.items()), 3)
        mentions = [
            MentionRef(**x) if isinstance(x, dict) else x
            for x in ([] if edited_drug else m.get("mentions", []))
        ]
        in_adm = bool(m.get("in_admission", False))
        in_dis = bool(m.get("in_discharge", True if status == "active" else False))
        route_suffix = f"|{m['route']}" if m.get("route") else ""
        default_id = ("D:" + "+".join(sorted(norm.drugs)) if norm.drugs else f"T:{raw.lower()}") + route_suffix
        base_id = default_id if (edited_drug or not m.get("id")) else str(m["id"])
        mid = base_id
        suffix = 1
        while mid in seen_ids:
            mid = f"{base_id}_{suffix}"
            suffix += 1
        seen_ids.add(mid)

        entry = MedEntry(
            id=mid,
            name=" + ".join(norm.drugs) if norm.drugs else raw,
            raw=raw,
            norm_status=norm.status,
            norm_stage=norm.stage,
            kb_names=list(norm.drugs),
            mentions=mentions,
            attributes=attrs,
            admission_attributes=dict(m.get("admission_attributes") or {}),
            in_admission=in_adm,
            in_discharge=in_dis,
            text_status=str(m.get("text_status") or ""),
            status=status,
            confidence=conf,
            confidence_parts=conf_parts,
        )
        entries.append(entry)

    entries.sort(key=lambda e: ({"active": 0, "held": 1, "stopped": 2, "mentioned": 3}[e.status], e.name.lower()))
    meta_base = {
        "extraction_mode": extraction_mode,
        "extraction_seconds": 0.0,
        "warnings": [],
        "llm_model": llm_model,
        "model_version": llm_model,
        "corrected": True,
    }
    return _build_report_from_entries(entries, sections, checker, cfg, meta_base)
