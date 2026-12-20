"""Conservative, offline resolution of historical administrative identifiers.

The reference is the locally installed municipality snapshot, not today's date.
Current codes take precedence. No temporal attribution of an individual record
is attempted when its reference date is unknown.
"""
from collections import defaultdict
from datetime import date
from pathlib import Path
import logging
import re

import pandas as pd
from geo_ita.src import config as cfg
from geo_ita.src.definition import root_path

log = logging.getLogger(__name__)
OLD_CODE = "Codice Comune numerico con 107 Province (dal 2017 al 2025)"
CURRENT_CODE = "Codice Comune formato alfanumerico"
TARGET_CODE = "Codice del Comune associato alla variazione o nuovo codice Istat del Comune"
OLD_NAME = "Denominazione Comune"
EVENT = "Tipo variazione"


def normalize_code(value):
    """Integer identifier, or None; never round/truncate a fractional code."""
    if pd.isna(value) or isinstance(value, bool):
        return None
    s = str(value).strip()
    if not re.fullmatch(r"[0-9]+(?:\.0+)?", s):
        return None
    digits = s.split(".")[0].lstrip("0")
    if not digits or len(digits) > 6:
        return None
    return int(digits)


def _code_series(series):
    return series.map(normalize_code)


def _find_column(frame, *names):
    normalized = {str(c).strip(): c for c in frame.columns}
    return next((normalized[n] for n in names if n in normalized), None)


class AdministrativeHistory:
    """Resolve to a unique present-day municipality, otherwise return None.

    Evidence: ISTAT AP (code/province change), ES (suppression to successor),
    CD (name change); official 2017–2025 crosswalk; contiguous ANPR records with
    a shared cadastral identity. Boundary-only changes do not imply succession.
    """
    def __init__(self, municipalities, variations=None, anpr=None, registry=None):
        self.current = set(_code_series(municipalities[cfg.TAG_CODICE_COMUNE]).dropna().astype(int))
        self.current_provinces = {}
        if cfg.TAG_CODICE_PROVINCIA in municipalities:
            self.current_provinces = {
                c: p for c, p in zip(_code_series(municipalities[cfg.TAG_CODICE_COMUNE]),
                                    _code_series(municipalities[cfg.TAG_CODICE_PROVINCIA]))
                if pd.notna(c) and pd.notna(p)
            }
        self.edges = defaultdict(set)
        self.aliases = defaultdict(set)
        self.reused = set()
        self.name_records = []
        self.province_members = defaultdict(set)
        self.named_successors = defaultdict(set)
        self.has_anpr = False
        self._cache = {}
        if registry is not None and {OLD_CODE, CURRENT_CODE}.issubset(registry.columns):
            for old, new in zip(registry[OLD_CODE].map(normalize_code),
                                registry[CURRENT_CODE].map(normalize_code)):
                if pd.notna(old) and pd.notna(new) and new in self.current:
                    self.aliases[int(old)].add(int(new))
        if variations is not None:
            self._read_variations(variations)
        if anpr is not None:
            self._read_anpr(anpr)

    def _read_variations(self, frame):
        kind = _find_column(frame, EVENT, "tipo_variazione")
        source = _find_column(frame, CURRENT_CODE, cfg.TAG_CODICE_COMUNE)
        target = _find_column(frame, TARGET_CODE)
        name = _find_column(frame, OLD_NAME, cfg.TAG_COMUNE)
        if None in (kind, source, target):
            log.warning("ISTAT changes lack explicit source/target codes")
            return
        selected = frame.loc[frame[kind].astype(str).str.strip().isin({"AP", "ES", "CD"})]
        for _, row in selected.iterrows():
            typ = str(row[kind]).strip()
            old, new = normalize_code(row[source]), normalize_code(row[target])
            if old is None:
                continue
            if typ in {"AP", "ES"}:
                self.province_members[old // 1000].add(old)
                # Record missing destinations as unresolved, not as evidence
                # for a different successor. Such a branch blocks resolution.
                if new != old:
                    self.edges[old].add(new)
            if name is not None and pd.notna(row[name]):
                self.name_records.append((str(row[name]), new, "ISTAT"))

    def _read_anpr(self, frame):
        required = {"CODISTAT", "CODCATASTALE", "DATAISTITUZIONE", "DATACESSAZIONE", "DENOMINAZIONE_IT"}
        if not required.issubset(frame.columns):
            log.warning("ANPR archive lacks required historical fields")
            return
        a = frame.copy()
        a["_code"] = a.CODISTAT.map(normalize_code)
        a = a[a["_code"].notna() & a.CODCATASTALE.fillna("").astype(str).str.strip().ne("")].copy()
        a["_code"] = a["_code"].astype(int)
        self.has_anpr = not a.empty
        self.reused = set(a.groupby("_code").CODCATASTALE.nunique().loc[lambda s: s > 1].index)
        for code in a["_code"].unique():
            self.province_members[code // 1000].add(code)
        for name, code in zip(a.DENOMINAZIONE_IT, a["_code"]):
            if pd.notna(name):
                self.name_records.append((str(name), code, "ANPR"))
        # Join only consecutive periods of the same cadastral identity.
        # Do not infer identity based on municipal name or prefix.
        ordered = a.sort_values(["CODCATASTALE", "DATAISTITUZIONE", "DATACESSAZIONE"])
        groups = ordered.groupby("CODCATASTALE")
        old_codes = groups["_code"].shift()
        previous_end = pd.to_datetime(groups["DATACESSAZIONE"].shift(), format="%Y-%m-%d", errors="coerce")
        start = pd.to_datetime(ordered["DATAISTITUZIONE"], format="%Y-%m-%d", errors="coerce")
        adjacent = (start - previous_end).dt.days.eq(1)
        changed = adjacent & old_codes.notna() & old_codes.ne(ordered["_code"])
        for old, new in zip(old_codes[changed], ordered.loc[changed, "_code"]):
            self.edges[int(old)].add(int(new))

        # Follow dated ANPR records backwards within each cadastral identity.
        # Only the uninterrupted suffix ending at a current code is usable.
        later = None
        for cadastral, start_date, end_date, ident, label in reversed(list(
                ordered[["CODCATASTALE", "DATAISTITUZIONE", "DATACESSAZIONE",
                         "_code", "DENOMINAZIONE_IT"]].itertuples(index=False, name=None))):
            if later is None or later[0] != cadastral:
                target = ident if ident in self.current else None
            elif target is not None:
                try:
                    consecutive = (date.fromisoformat(later[1]) - date.fromisoformat(end_date)).days == 1
                except (ValueError, TypeError):
                    consecutive = False
                if not consecutive or (ident in self.current and ident != target):
                    target = None
            if pd.notna(label) and str(label).strip() and ident in self.reused:
                self.named_successors[ident, str(label).strip().casefold()].add(target)
            later = (cadastral, start_date)

    def resolve_named_reuse(self, value, name):
        """Use only for an unresolved reused code and an exact ANPR name."""
        targets = self.named_successors.get((normalize_code(value), str(name).strip().casefold()), ())
        return next(iter(targets)) if len(targets) == 1 else None

    def _resolve(self, code, path):
        if code is None or code in path:
            return None
        if code in self.current:
            return code
        # The explicit crosswalk is dated (2017–2025), more precise than an
        # undated code reused for a different cadastral entity in the past.
        if code in self.aliases:
            candidates = self.aliases[code]
            return next(iter(candidates)) if len(candidates) == 1 else None
        if code in self.reused:
            return None
        successors = self.edges.get(code, set())
        if not successors:
            return None
        results = {self._resolve(c, path | {code}) for c in successors}
        return next(iter(results)) if len(results) == 1 and None not in results else None

    def resolve_code(self, value):
        code = normalize_code(value)
        if code not in self._cache:
            self._cache[code] = self._resolve(code, set())
        return self._cache[code]

    def resolve_province(self, value):
        """Only for extinct province codes whose known members all converge."""
        code = normalize_code(value)
        if code in self.current_provinces.values():
            return code
        members = self.province_members.get(code, set()) if self.has_anpr else set()
        if not members:
            return None
        successors = {self.current_provinces.get(self.resolve_code(c)) for c in members}
        return next(iter(successors)) if len(successors) == 1 and None not in successors else None

    def names(self, normalizer):
        """Historic name -> candidate current codes; None marks unknown branches."""
        if not self.name_records:
            return {}
        rows = []
        for name, code, source in self.name_records:
            # A reused code cannot establish an undated ANPR name's identity.
            resolved = None if source == "ANPR" and code in self.reused else self.resolve_code(code)
            parts = name.split("/")
            for part in set([name, *parts, "/".join(parts[::-1])]):
                if part.strip():
                    rows.append((part, resolved))
        frame = pd.DataFrame(rows, columns=["name", "code"])
        if frame.empty:
            return {}
        frame["name"] = normalizer(frame["name"])
        result = defaultdict(set)
        for name, code in frame.itertuples(index=False, name=None):
            if pd.notna(name) and name:
                result[name].add(int(code) if pd.notna(code) else None)
        return result


def load_history(municipalities, base=None):
    """Use local files only. Older installations may lack optional sources."""
    base = Path(base) if base is not None else root_path
    registry_path = base / cfg.registry_comuni["path"]
    anpr_path = registry_path.parent / "ANPR_archivio_comuni.csv"
    variation_path = base / cfg.variazioni_amministrative["path"]
    processed_path = base / cfg.df_variazioni_mapping["path"]
    variations = (pd.read_pickle(variation_path) if variation_path.is_file()
                  else pd.read_pickle(processed_path) if processed_path.is_file() else None)
    registry = pd.read_pickle(registry_path) if registry_path.is_file() else None
    anpr = pd.read_csv(anpr_path, dtype=str, keep_default_na=False) if anpr_path.is_file() else None
    return AdministrativeHistory(municipalities, variations, anpr, registry)
