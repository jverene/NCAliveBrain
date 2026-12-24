"""Parameter provenance, mechanism admission contracts, and claim-ceiling enforcement."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

PARAMETER_ORIGINS = ("fixed_physics", "measured", "literature", "inferred", "free_latent")
MECHANISM_ORIGINS = (
    "hardcoded_physics",
    "mechanistic_teacher",
    "distilled_from_teacher",
    "hybrid_residual",
    "meta_learned_functional_objective",
    "fitted_to_data",
)
COMPARISON_TYPES = (
    "controlled_perturbation_matched",
    "out_of_condition_natural",
    "in_silico_model_reliance_only",
    "unmatched_prediction",
)
BIO_CLAIM_CEILINGS = ("algorithmic_level_only", "matched_perturbation_supported")
MECHANISM_ADMISSION_STATUS = ("proposed", "admitted", "rejected")

REQUIRED_MANIFEST_FIELDS = (
    "training_signal",
    "mechanism_origin",
    "arm",
    "input_diet",
    "latent_tau_prior",
    "comparison_type",
    "convergence_evidence",
    "causal_ablation_evidence",
    "biological_claim_ceiling",
    "code_version",
    "seed",
)

FORBIDDEN_PHRASES = (
    "ground-truth cortical dynamics",
    "ground truth cortical dynamics",
    "evolution did not have to",
    "evolution didn't have to",
    "evolution does not need to",
    "temporal memory emerged without",
)


def claim_scope_label(comparison_type: str, biological_claim_ceiling: str = "algorithmic_level_only") -> str:
    if comparison_type not in COMPARISON_TYPES:
        raise ValueError(f"unknown comparison_type {comparison_type!r}")
    labels = {
        "controlled_perturbation_matched": "Matched biological pathway perturbation comparison (causal test only within matched pathway/readout scope)",
        "out_of_condition_natural": "Held-out natural condition (e.g. locomotion in 2P) — correlational/state-dependent, NOT a clean causal perturbation",
        "in_silico_model_reliance_only": "In-silico lesion/intervention on model only — shows what the model relies on, not biological necessity",
        "unmatched_prediction": "Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only",
    }
    ceil = (
        "Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim)"
        if biological_claim_ceiling == "algorithmic_level_only"
        else "Supported by registered matched biological perturbation data within stated scope"
    )
    return f"{labels[comparison_type]} | {ceil}"


def _contains_forbidden(obj: Any) -> str | None:
    if isinstance(obj, str):
        low = obj.lower()
        for ph in FORBIDDEN_PHRASES:
            if ph in low:
                return ph
        return None
    if isinstance(obj, dict):
        for v in obj.values():
            found = _contains_forbidden(v)
            if found:
                return found
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            found = _contains_forbidden(v)
            if found:
                return found
    return None


def validate_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be a dict")
    missing = [k for k in REQUIRED_MANIFEST_FIELDS if k not in manifest]
    if missing:
        raise ValueError(f"manifest missing required fields: {missing}")
    if manifest["mechanism_origin"] not in MECHANISM_ORIGINS:
        raise ValueError(f"invalid mechanism_origin {manifest['mechanism_origin']!r}")
    if manifest["comparison_type"] not in COMPARISON_TYPES:
        raise ValueError(f"invalid comparison_type {manifest['comparison_type']!r}")
    if manifest["biological_claim_ceiling"] not in BIO_CLAIM_CEILINGS:
        raise ValueError(f"invalid biological_claim_ceiling {manifest['biological_claim_ceiling']!r}")
    if (
        manifest["comparison_type"] != "controlled_perturbation_matched"
        and manifest["biological_claim_ceiling"] != "algorithmic_level_only"
    ):
        raise ValueError("non-algorithmic claim ceiling requires comparison_type='controlled_perturbation_matched'")
    if (
        manifest["comparison_type"] != "controlled_perturbation_matched"
        and manifest["mechanism_origin"] == "meta_learned_functional_objective"
        and manifest.get("biological_claim_ceiling") != "algorithmic_level_only"
    ):
        raise ValueError("meta-learned plasticity emergence claims default to algorithmic_level_only")

    bad = _contains_forbidden(manifest)
    if bad:
        raise ValueError(f"manifest contains forbidden overclaim phrase: {bad!r}")

    # Attach a standard Claim scope string used by report generators
    out = dict(manifest)
    out["claim_scope"] = claim_scope_label(out["comparison_type"], out["biological_claim_ceiling"])
    return out


def build_base_manifest(
    engine_or_cfg: Any,
    rule: Any,
    seed: int,
    code_version: str,
    comparison_type: str = "unmatched_prediction",
    convergence_evidence: dict[str, Any] | str = "not_evaluated",
    causal_ablation_evidence: dict[str, Any] | str = "not_evaluated",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = engine_or_cfg.cfg if hasattr(engine_or_cfg, "cfg") else engine_or_cfg
    if rule is not None and hasattr(rule, "arm"):
        arm_label = rule.arm
        mech_origin = rule.mechanism_origin
        training_signal = rule.training_signal
    else:
        arm_label = cfg.plasticity.rule_origin
        mech_origin = "mechanistic_teacher" if cfg.plasticity.rule_origin == "A" else "meta_learned_functional_objective"
        training_signal = "unknown"
    reg_groups = None
    if hasattr(engine_or_cfg, "reg"):
        reg_groups = list(engine_or_cfg.reg.allowed_groups)
    m = {
        "training_signal": training_signal,
        "mechanism_origin": mech_origin,
        "arm": arm_label,
        "input_diet": {
            "mode": cfg.input_diet.mode,
            "allowed_groups": reg_groups or list(cfg.input_diet.allowed_groups),
            "K_latent": int(cfg.input_diet.K_latent),
        },
        "latent_tau_prior": cfg.input_diet.latent_tau_prior,
        "comparison_type": comparison_type,
        "convergence_evidence": convergence_evidence,
        "causal_ablation_evidence": causal_ablation_evidence,
        "biological_claim_ceiling": "algorithmic_level_only",
        "code_version": code_version,
        "seed": int(seed),
        "created_wall_time": time.time(),
    }
    if extra:
        m.update(extra)
    return validate_manifest(m)


class ParameterProvenanceLedger:
    def __init__(self, entries: dict[str, dict[str, Any]] | None = None):
        self.entries: dict[str, dict[str, Any]] = {}
        if entries:
            for k, v in entries.items():
                self.set(k, **v)

    def set(
        self,
        param: str,
        origin: str,
        source: str,
        constraints_summary: str,
        value: Any = None,
        extra: dict[str, Any] | None = None,
        **extra_fields: Any,
    ) -> None:
        if origin not in PARAMETER_ORIGINS:
            raise ValueError(f"invalid parameter origin {origin!r}; expected one of {PARAMETER_ORIGINS}")
        if not str(source).strip():
            raise ValueError(f"parameter {param} requires non-empty source")
        if not str(constraints_summary).strip():
            raise ValueError(f"parameter {param} requires constraints_summary")
        rec = {
            "origin": origin,
            "source": str(source),
            "constraints_summary": str(constraints_summary),
            "value": value,
        }
        merged_extra: dict[str, Any] = dict(extra or {})
        nested_extra = extra_fields.pop("extra", None)
        if isinstance(nested_extra, dict):
            merged_extra.update(nested_extra)
        merged_extra.update(extra_fields)
        if merged_extra:
            rec.update(merged_extra)
        self.entries[str(param)] = rec

    def counts(self) -> dict[str, int]:
        c = {o: 0 for o in PARAMETER_ORIGINS}
        for rec in self.entries.values():
            c[rec["origin"]] += 1
        return c

    def validate(self) -> None:
        for k, rec in self.entries.items():
            if rec.get("origin") not in PARAMETER_ORIGINS:
                raise ValueError(f"entry {k} has invalid origin")
            if not rec.get("source"):
                raise ValueError(f"entry {k} missing source")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": 1,
            "origin_counts": self.counts(),
            "parameters": self.entries,
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ParameterProvenanceLedger":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(entries=data.get("parameters", {}))


class MechanismAdmissionLedger:
    def __init__(self, entries: list[dict[str, Any]] | None = None):
        self.entries: dict[str, dict[str, Any]] = {}
        if entries:
            for e in entries:
                self._upsert_entry(e)

    def _upsert_entry(self, entry: dict[str, Any]) -> None:
        for k in ("mechanism", "question", "expected_gain", "kill_criterion", "paired_ablation", "status"):
            if k not in entry:
                raise ValueError(f"admission contract missing key {k!r}")
        if entry["status"] not in MECHANISM_ADMISSION_STATUS:
            raise ValueError(f"invalid admission status {entry['status']!r}")
        self.entries[str(entry["mechanism"])] = dict(entry)

    def propose(
        self,
        mechanism: str,
        question: str,
        expected_gain: dict[str, Any],
        kill_criterion: str,
        paired_ablation: str,
    ) -> dict[str, Any]:
        entry = {
            "mechanism": mechanism,
            "question": question,
            "expected_gain": expected_gain,
            "kill_criterion": kill_criterion,
            "paired_ablation": paired_ablation,
            "status": "proposed",
            "history": [],
        }
        self._upsert_entry(entry)
        return entry

    def record_result(
        self,
        mechanism: str,
        passed: bool,
        measured_summary: dict[str, Any],
        evidence_ref: str = "",
        kill_triggered: bool = False,
    ) -> dict[str, Any]:
        if mechanism not in self.entries:
            raise ValueError(f"cannot record result for unregistered mechanism {mechanism!r}; call propose() first")
        e = self.entries[mechanism]
        e.setdefault("history", []).append(
            {
                "timestamp": time.time(),
                "passed_expected_gain": bool(passed),
                "kill_triggered": bool(kill_triggered),
                "measured_summary": measured_summary,
                "evidence_ref": evidence_ref,
            }
        )
        e["status"] = "admitted" if (passed and not kill_triggered) else "rejected"
        e["evidence"] = evidence_ref
        e["last_measured_summary"] = measured_summary
        return e

    def is_admitted(self, mechanism: str) -> bool:
        e = self.entries.get(mechanism)
        return bool(e is not None and e.get("status") == "admitted")

    def to_list(self) -> list[dict[str, Any]]:
        return [self.entries[k] for k in sorted(self.entries.keys())]

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"mechanisms": self.to_list()}, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "MechanismAdmissionLedger":
        p = Path(path)
        if not p.exists():
            return cls()
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls(entries=data.get("mechanisms", data if isinstance(data, list) else []))
