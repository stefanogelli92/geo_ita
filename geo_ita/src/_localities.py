"""Offline lookup of OSM locality names against the current ISTAT registry."""
import csv
import logging
import os
from collections import defaultdict
from pathlib import Path

import pandas as pd

from geo_ita.src import config as cfg
from geo_ita.src.definition import root_path
from geo_ita.src.utils import GeoLevel, CodeLevel
from geo_ita.src._matching_context import ContextIndex, normalize_name

log = logging.getLogger(__name__)


def default_localities_path():
    return Path(os.environ.get("GEO_ITA_LOCALITIES_PATH") or
                root_path / "data_sources" / "localities.csv")


def normalize(value):
    if pd.isna(value):
        return ""
    return normalize_name(value)


def code(value):
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return str(int(text)) if text.isdigit() else ""


class LocalityIndex:
    def __init__(self, path):
        self.by_name = defaultdict(set)
        with Path(path).open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not {"name", "codice_comune"}.issubset(reader.fieldnames or []):
                raise ValueError("Locality CSV requires name and codice_comune columns")
            for row in reader:
                name, municipality = normalize(row["name"]), code(row["codice_comune"])
                if name and municipality:
                    self.by_name[name].add(municipality)

    def candidates(self, name):
        return set(self.by_name.get(normalize(name), ()))


def apply_locality_matches(matcher, index):
    """Match only unresolved rows, with all supplied administrative context.

    Resolve to the existing registry's match key (including homonym keys),
    never directly to an OSM municipality name. Return number of rows updated.
    """
    if matcher.not_match is None:
        raise ValueError("Run simple match before local locality matching.")
    if next(iter(matcher.detail_level.items()), None) is None:
        raise ValueError("Configure municipality name first.")
    level, (_, kind) = next(iter(matcher.detail_level.items()))
    if level != GeoLevel.COMUNE or kind != CodeLevel.DENOMINATION:
        raise ValueError("Locality matching requires municipality names.")
    registry = matcher.istat_registry
    match = matcher.MATCH_COLUMN
    registry_codes = registry[cfg.TAG_CODICE_COMUNE].map(code)
    known_codes = set(registry_codes) - {""}
    registry_keys = registry[match]
    key_counts = registry_keys.value_counts()
    context = ContextIndex(registry, match, matcher.detail_level)
    key_by_code = dict(zip(registry_codes, registry_keys))

    updated = 0
    for i, row in matcher.not_match.copy().iterrows():
        if i in getattr(matcher, "_ambiguous_identity_rows", ()):
            continue
        candidate_codes = index.candidates(row[match])
        if not candidate_codes or not candidate_codes.issubset(known_codes):
            continue
        keys = {key_by_code[c] for c in candidate_codes} & context.allowed(row)
        if len(keys) != 1:
            if hasattr(matcher, "_match_steps"):
                if len(keys) > 1:
                    matcher._match_steps[i] = (None, None, "multiple_localities")
                    matcher._blocked_approximate_rows.add(i)
                else:
                    matcher._match_steps[i] = (None, None, "context_conflict")
            continue
        key = next(iter(keys))
        if pd.isna(key) or not str(key).strip() or key_counts.get(key, 0) != 1:
            continue
        matcher.df.at[i, match] = key
        if hasattr(matcher, "_match_steps"):
            matcher._match_steps[i] = ("locality", None, None)
        updated += 1
    matcher._check_non_match(registry_keys.unique())
    log.info("Offline locality lookup matched %d distinct input rows", updated)
    return updated
