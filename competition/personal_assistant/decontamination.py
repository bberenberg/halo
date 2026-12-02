"""Contamination checks verifying zero prompt, n-gram, ID, and entity overlap across splits."""

import re
from typing import Any

_EMAIL_RE = re.compile(r"[a-z0-9._%+-]+@[a-z0-9.-]+\.example\b", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _normalize_text(text: str) -> str:
    return " ".join(_TOKEN_RE.findall(text.lower()))


def _ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _extract_entities(ep: dict[str, Any]) -> set[str]:
    entities: set[str] = set()
    world = ep.get("world") or {}
    owner = world.get("owner") or {}
    for key in ("name", "email"):
        if owner.get(key):
            entities.add(str(owner[key]).strip().lower())
    for c in world.get("contacts", []):
        for key in ("name", "email"):
            if c.get(key):
                entities.add(str(c[key]).strip().lower())
    prompt = ep.get("prompt", "")
    for addr in _EMAIL_RE.findall(prompt):
        entities.add(addr.lower())
    return entities


def check_decontamination(
    train_episodes: list[dict[str, Any]],
    eval_episodes: list[dict[str, Any]],
    *,
    ngram_size: int = 8,
    jaccard_threshold: float = 0.35,
) -> dict[str, Any]:
    """Check prompt/ID/n-gram/entity overlap between ``train_episodes`` and ``eval_episodes``."""
    train_ids = {ep.get("id") for ep in train_episodes if ep.get("id")}
    eval_ids = {ep.get("id") for ep in eval_episodes if ep.get("id")}
    id_overlap = sorted(train_ids & eval_ids)

    train_prompts_raw = {ep.get("prompt", "") for ep in train_episodes}
    train_prompts_norm = {_normalize_text(ep.get("prompt", "")) for ep in train_episodes}

    train_ngrams = [
        _ngrams(_normalize_text(ep.get("prompt", "")).split(), ngram_size)
        for ep in train_episodes
    ]

    exact_prompt_hits: list[str] = []
    ngram_hits: list[dict[str, Any]] = []
    for ev in eval_episodes:
        p = ev.get("prompt", "")
        norm = _normalize_text(p)
        if p in train_prompts_raw or norm in train_prompts_norm:
            exact_prompt_hits.append(str(ev.get("id", "<unknown>")))
            continue
        ev_grams = _ngrams(norm.split(), ngram_size)
        if not ev_grams:
            continue
        best_j = 0.0
        for tr_grams in train_ngrams:
            if not tr_grams:
                continue
            union = len(ev_grams | tr_grams)
            if union:
                j = len(ev_grams & tr_grams) / union
                if j > best_j:
                    best_j = j
        if best_j >= jaccard_threshold:
            ngram_hits.append({"id": ev.get("id"), "jaccard": round(best_j, 4)})

    train_entities: set[str] = set()
    for ep in train_episodes:
        train_entities.update(_extract_entities(ep))
    eval_entities: set[str] = set()
    for ep in eval_episodes:
        eval_entities.update(_extract_entities(ep))
    entity_overlap = sorted(train_entities & eval_entities)

    passed = (
        len(id_overlap) == 0
        and len(exact_prompt_hits) == 0
        and len(ngram_hits) == 0
        and len(entity_overlap) == 0
    )
    return {
        "passed": passed,
        "train_count": len(train_episodes),
        "eval_count": len(eval_episodes),
        "id_overlap": id_overlap,
        "exact_prompt_hits": exact_prompt_hits,
        "ngram_hits": ngram_hits,
        "entity_overlap": entity_overlap,
    }
