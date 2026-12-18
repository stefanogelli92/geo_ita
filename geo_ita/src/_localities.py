"""Offline lookup of OSM locality names against the current ISTAT registry."""
import csv
import logging
import os
from collections import defaultdict
from pathlib import Path

import pandas as pd

from geo_ita.src import config as cfg
from geo_ita.src.utils import GeoLevel, CodeLevel, clean_denomination_text_value, get_tag_registry

log = logging.getLogger(__name__)


def default_localities_path():
    return Path(os.environ.get("GEO_ITA_LOCALITIES_PATH") or
                Path(__file__).resolve().parents[1] / "data_sources" / "localities.csv")


def normalize(value):
    if pd.isna(value):
        return ""
    return clean_denomination_text_value(str(value))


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
    context = []
    for level in (GeoLevel.PROVINCIA, GeoLevel.REGIONE):
        if level in matcher.detail_level:
            column, kind = matcher.detail_level[level]
            registry_column = get_tag_registry(kind, level)
            converter = code if kind == CodeLevel.CODE else normalize
            context.append((column, converter, registry[registry_column].map(converter)))

    updated = 0
    for _, row in matcher.not_match.copy().iterrows():
        candidate_codes = index.candidates(row[match])
        if not candidate_codes or not candidate_codes.issubset(known_codes):
            continue
        possible = registry_codes.isin(candidate_codes)
        mask = matcher.df[match].eq(row[match])
        for column, converter, values in context:
            raw = row[column]
            if pd.isna(raw) or not str(raw).strip():
                mask &= matcher.df[column].isna() if pd.isna(raw) else matcher.df[column].eq(raw)
                continue
            mask &= matcher.df[column].eq(raw)
            value = converter(raw)
            if not value:
                possible &= False
            else:
                possible &= values.eq(value)
        # A stale code, unknown context, or ambiguous locality is not guessed.
        keys = registry.loc[possible, match]
        if len(keys) != 1:
            continue
        key = keys.iloc[0]
        if pd.isna(key) or not str(key).strip() or key_counts.get(key, 0) != 1:
            continue
        updated += int(mask.sum())
        matcher.df.loc[mask, match] = key
    matcher._check_non_match(registry_keys.unique())
    log.info("Offline locality lookup matched %d distinct input rows", updated)
    return updated
