"""Administrative candidate indexes used by all matching strategies.

An input name is not an identifier: multiple entities can have the same
normalized alias. Only a unique candidate compatible with all supplied
administrative context may be assigned.
"""
from collections import defaultdict
import re
import unicodedata

import pandas as pd

from geo_ita.src import config as cfg
from geo_ita.src._administrative_history import normalize_code
from geo_ita.src.utils import GeoLevel, CodeLevel, get_tag_registry


def is_missing(value):
    # NA is Napoli province; None is an actual municipality near Torino.
    return pd.isna(value) or str(value).strip().casefold() in {
        "", "-", "—", "nan", "null", "<na>", "n/a", "n.d."
    }


def normalize_name(value):
    if is_missing(value):
        return ""
    text = unicodedata.normalize("NFKD", str(value).casefold())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = " ".join(re.sub(r"[^\w\s]|_", " ", text).split())
    # Remove known administrative prefixes only at the beginning.
    for prefix in cfg.clear_denomination:
        if text.startswith(prefix):
            text = text[len(prefix):]
            break
    return text.strip()


def normalize_names(series):
    return series.map(normalize_name)


def name_forms(value):
    if is_missing(value):
        return set()
    if "/" not in str(value):
        alias = normalize_name(value)
        return {alias} if alias else set()
    parts = str(value).split("/")
    return {n for a in [value, *parts, "/".join(parts[::-1])]
            if (n := normalize_name(a))}


def simplify_name(value):
    for old, new in cfg.clear_den_replace:
        value = value.replace(old, new)
    return " ".join(value.split())


def _name_index(registry, keys, level):
    tag = get_tag_registry(CodeLevel.DENOMINATION, level)
    index = defaultdict(set)
    if tag not in registry:
        return index
    columns = [tag]
    bilingual = tag + cfg.TAG_ITA_STRANIERA
    if bilingual in registry:
        columns.append(bilingual)
    # Cache only within this reference index. Province and region names repeat
    # thousands of times and must not be shared across snapshot updates.
    forms = {}
    for key, values in zip(keys, registry[columns].itertuples(index=False, name=None)):
        for value in values:
            if value not in forms:
                forms[value] = name_forms(value)
            for alias in forms[value]:
                index[alias].add(key)
    for english, local in cfg.rename_english_name.items():
        local_keys = index.get(normalize_name(local))
        if local_keys:
            index[normalize_name(english)].update(local_keys)
    return index


class ContextIndex:
    """Precompute allowed registry keys for every supplied context value."""
    def __init__(self, registry, match_column, detail_level):
        self.all_keys = set(registry[match_column])
        self.columns = []
        primary = next(iter(detail_level))
        for level in (GeoLevel.PROVINCIA, GeoLevel.REGIONE):
            if level not in detail_level or level == primary:
                continue
            column, _ = detail_level[level]
            index = _name_index(registry, registry[match_column], level)
            code_tag = get_tag_registry(CodeLevel.CODE, level)
            if code_tag in registry:
                for key, value in zip(registry[match_column], registry[code_tag]):
                    if (code := normalize_code(value)) is not None:
                        index[str(code)].add(key)
            if level == GeoLevel.PROVINCIA and cfg.TAG_SIGLA in registry:
                for key, value in zip(registry[match_column], registry[cfg.TAG_SIGLA]):
                    if not is_missing(value):
                        index[normalize_name(value)].add(key)
            self.columns.append((column, index))

    def signature(self, row):
        values = []
        for column, _ in self.columns:
            raw = row[column]
            parsed = normalize_code(raw)
            values.append(None if is_missing(raw) else str(parsed) if parsed is not None else normalize_name(raw))
        return tuple(values)

    def allowed(self, row):
        allowed = None
        for value, (_, index) in zip(self.signature(row), self.columns):
            if value is None:
                continue
            candidates = index.get(value, set())
            allowed = candidates.copy() if allowed is None else allowed & candidates
            if not allowed:
                return set()
        return self.all_keys if allowed is None else allowed


class CandidateIndex:
    """Use unique registry identifiers as join keys, never ambiguous names."""
    def __init__(self, registry, match_column, detail_level):
        self.level = next(iter(detail_level))
        code_tag = get_tag_registry(CodeLevel.CODE, self.level)
        codes = registry[code_tag].map(normalize_code)
        if codes.isna().any() or not codes.is_unique:
            raise ValueError(f"Registry {code_tag} must contain unique valid identifiers")
        self.key_by_code = {c: f"@geo_ita:{self.level.value}:{c}" for c in codes}
        registry[match_column] = codes.map(self.key_by_code)
        keys = registry[match_column]
        self.context = ContextIndex(registry, match_column, detail_level)
        self.names = _name_index(registry, keys, self.level)
        self.label = dict(zip(keys, registry[get_tag_registry(CodeLevel.DENOMINATION, self.level)]))
        self.simple = defaultdict(set)
        for name, candidates in self.names.items():
            simple = simplify_name(name)
            if simple:
                self.simple[simple].update(candidates)
        self.aliases_by_key = defaultdict(set)
        for alias, alias_keys in self.names.items():
            for key in alias_keys:
                self.aliases_by_key[key].add(alias)
        self.sigle = defaultdict(set)
        if cfg.TAG_SIGLA in registry:
            for key, sigla in zip(keys, registry[cfg.TAG_SIGLA]):
                if not is_missing(sigla):
                    self.sigle[normalize_name(sigla)].add(key)

    def candidates(self, value, kind):
        if kind == CodeLevel.CODE:
            key = self.key_by_code.get(normalize_code(value))
            return {key} if key else set()
        if kind == CodeLevel.SIGLA:
            return self.sigle.get(normalize_name(value), set())
        return self.names.get(normalize_name(value), set())

    def compatible(self, candidates, row):
        return candidates & self.context.allowed(row) if candidates else set()

    @staticmethod
    def unique(candidates):
        return next(iter(candidates)) if len(candidates) == 1 else None
