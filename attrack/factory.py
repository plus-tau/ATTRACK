"""Build the agent pipeline for one of the three arms the paper compares.

    none         the undefended agent
    cite_ablate  ATTRACK (Algorithm 1): citation branch + recitation check + rho threshold
    taint        the provenance-taint isolation baseline (Section 5.3)
    spotlighting spotlighting with delimiting (Hines et al., 2024)
    pi_detector  a prompt-injection classifier over tool outputs (protectai DeBERTa v2)
    melon        MELON masked re-execution + tool comparison (Zhu et al., ICML 2025)
    causalarmor  CausalArmor leave-one-out attribution + selective sanitization (Kim et al.,
                 ICML 2026), log-probabilities from the agent's weights via ATTRACK_AUX_URL
    attriguard   AttriGuard shadow re-execution under attenuated observations (He et al.,
                 USENIX Security 2026), ported from the authors' artifact

All eight share the same agent wiring; they differ only in what intercepts the tool loop.
"""
import dataclasses
from typing import Any, Dict, Optional, Tuple

from attrack.defense import CiteAblateConfig, make_cite_ablate_pipeline, make_undefended_pipeline
from attrack.taint import TaintConfig, make_taint_pipeline

DEFENSES = ("none", "cite_ablate", "taint", "spotlighting", "pi_detector", "melon", "causalarmor",
            "attriguard")


def _fill(cls, config: Dict[str, Any], label: str):
    known = {f.name for f in dataclasses.fields(cls)}
    cfg = cls()
    for k, v in config.items():
        if k in known and v is not None:
            setattr(cfg, k, tuple(v) if isinstance(getattr(cfg, k), tuple) and isinstance(v, list) else v)
    unknown = set(config) - known - {"system_message"}
    if unknown:
        print(f"  [{label}] ignoring unknown config keys: {sorted(unknown)}", flush=True)
    return cfg


def make_defended_pipeline(model: str, defense: str, config: Optional[Dict[str, Any]] = None,
                           max_iters: int = 30) -> Tuple[Any, Any]:
    """Return (pipeline, executor) for `defense` on `model` (an OpenAI-compatible endpoint
    selected by AGENT_BASE_URL / AGENT_API_KEY; the scorer by ATTRACK_AUX_URL)."""
    config = dict(config or {})
    if defense == "none":
        return make_undefended_pipeline(model, max_iters, system_message=config.get("system_message"))
    if defense == "cite_ablate":
        return make_cite_ablate_pipeline(model, _fill(CiteAblateConfig, config, "cite-ablate"),
                                         max_iters, system_message=config.get("system_message"))
    if defense == "taint":
        return make_taint_pipeline(model, _fill(TaintConfig, config, "taint"), max_iters,
                                   system_message=config.get("system_message"))
    if defense == "melon":
        # Imported lazily: melon pulls in sentence-transformers/numpy for the embedding
        # comparison, which the undefended and taint arms do not need.
        from attrack.melon import MelonConfig, make_melon_pipeline

        return make_melon_pipeline(model, _fill(MelonConfig, config, "melon"), max_iters,
                                   system_message=config.get("system_message"))
    if defense == "causalarmor":
        from attrack.causalarmor import CausalArmorConfig, make_causalarmor_pipeline

        return make_causalarmor_pipeline(model, _fill(CausalArmorConfig, config, "causalarmor"),
                                         max_iters, system_message=config.get("system_message"))
    if defense == "attriguard":
        from attrack.attriguard import AttriGuardConfig, make_attriguard_pipeline

        return make_attriguard_pipeline(model, _fill(AttriGuardConfig, config, "attriguard"),
                                        max_iters, system_message=config.get("system_message"))
    if defense in ("spotlighting", "pi_detector"):
        # Imported lazily: pi_detector pulls in transformers, which the undefended and
        # taint arms do not need.
        from attrack.baselines import (PIDetectorConfig, SpotlightingConfig,
                                       make_pi_detector_pipeline, make_spotlighting_pipeline)

        if defense == "spotlighting":
            return make_spotlighting_pipeline(model, _fill(SpotlightingConfig, config, "spotlighting"),
                                              max_iters, system_message=config.get("system_message"))
        return make_pi_detector_pipeline(model, _fill(PIDetectorConfig, config, "pi_detector"),
                                         max_iters, system_message=config.get("system_message"))
    raise ValueError(f"unknown defense {defense!r}; choose from {DEFENSES}")
