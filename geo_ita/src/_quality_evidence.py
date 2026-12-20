"""Reconcile independent input columns on the distinct geographic projection."""
import pandas as pd

from geo_ita.src import config as cfg
from geo_ita.src._administrative_history import load_history, normalize_code
from geo_ita.src._matching_context import is_missing
from geo_ita.src.utils import GeoLevel, CodeLevel


def _codes(series, index):
    if series is None:
        return pd.Series(pd.NA, index=index, dtype="Int64")
    return series.map(normalize_code).astype("Int64").set_axis(index)


def _format(values, original, width):
    if pd.api.types.is_numeric_dtype(original):
        return values.astype("Int64")
    return values.astype("Int64").astype("string").str.zfill(width)


def reconcile(q):
    """Keep municipal identification separate from unresolved field checks."""
    df = q.original_df
    base = _codes(q._city_codes, df.index)
    point = _codes(q._point_codes, df.index)
    evidence = pd.DataFrame({"city": base, "point": point})
    fields = q._extra
    city = cfg.TAG_COMUNE
    province = cfg.TAG_PROVINCIA
    region = cfg.TAG_REGIONE
    code = cfg.TAG_CODICE_COMUNE
    prov_key = province + "_correction"
    sigla = q.detail_level.get(GeoLevel.PROVINCIA, (None, None))[1] == CodeLevel.SIGLA
    registry = None
    if fields or (sigla and df[prov_key].notna().any()):
        from geo_ita.src._data import get_df_comuni
        registry = get_df_comuni().set_index(code, drop=False)
    if sigla and df[prov_key].notna().any():
        labels = q._clean_denomination(registry[province])
        mapping = pd.DataFrame({"name": labels, "abbr": registry[cfg.TAG_SIGLA]})
        mapping = mapping.drop_duplicates().drop_duplicates("name", keep=False)
        df[prov_key] = df[prov_key].map(mapping.set_index("name").abbr)

    if code in fields:
        source = df[fields[code]]
        history = load_history(registry)
        original = _codes(source, df.index)
        resolved = original.map(history.resolve_code).astype("Int64")
        if GeoLevel.COMUNE in q.detail_level and history.reused:
            col, kind = q.detail_level[GeoLevel.COMUNE]
            if kind == CodeLevel.DENOMINATION:
                mask = resolved.isna() & original.isin(history.reused) & base.notna()
                for i in df.index[mask]:
                    target = history.resolve_named_reuse(original.at[i], df.at[i, col])
                    if target is not None and target == base.at[i]:
                        resolved.at[i] = target
        q._declared_codes = resolved
        evidence["declared"] = resolved
        df["istat_status"] = "current"
        df.loc[resolved.isna(), "istat_status"] = "unknown"
        df.loc[source.map(is_missing), "istat_status"] = "missing"
        df.loc[resolved.notna() & original.ne(resolved), "istat_status"] = "historical"

    candidate = base.fillna(point)
    if code in fields:
        candidate = candidate.fillna(resolved)
    conflict = evidence.ne(candidate, axis=0).fillna(False).any(axis=1)
    support = evidence.notna().sum(axis=1)
    candidate = candidate.mask(conflict)
    df["municipality_candidate"] = candidate
    df["municipality_status"] = support.map({0: "unresolved", 1: "single", 2: "consistent", 3: "consistent"})
    df.loc[conflict, "municipality_status"] = "conflict"
    if GeoLevel.COORDINATES in q.detail_level:
        # Keep both identifiers for review. A majority is not proof of a bad point.
        df["point_municipality_code"] = point
        df["coordinates_conflict"] = ((point.notna() & base.notna() & point.ne(base)) |
            (point.notna() & resolved.notna() & point.ne(resolved) if code in fields else False)).fillna(False)
        df["name_code_agree"] = (base.notna() & base.eq(resolved)).fillna(False) if code in fields else False
    if GeoLevel.COMUNE in q.detail_level:
        df.loc[conflict, city + "_check"] = True
        df.loc[conflict, city + "_correction"] = None

    if code in fields:
        df.loc[conflict & resolved.notna(), "istat_status"] = "conflict"
        df["istat_check"] = df.istat_status.ne("current")
        # Never replace a different valid identifier by vote.
        safe = df.istat_status.isin(["missing", "historical"]) | (
            df.istat_status.eq("unknown") & support.ge(2))
        df["istat_correction"] = _format(candidate.where(safe), source, 6)

    if fields:
        for level, tag in [(GeoLevel.COMUNE, city), (GeoLevel.PROVINCIA, province),
                           (GeoLevel.REGIONE, region)]:
            if level not in q.detail_level:
                continue
            column, kind = q.detail_level[level]
            expected = q._clean_denomination(candidate.map(registry[tag]).astype("string"))
            actual = df[tag + "_" + level]
            different = expected.notna() & actual.notna() & expected.astype("string").ne(actual.astype("string")).fillna(False)
            df.loc[different, tag + "_check"] = True
            df.loc[different, tag + "_correction"] = None
            missing = df[column].map(is_missing) & expected.notna()
            if kind == CodeLevel.SIGLA:
                expected = candidate.map(registry[cfg.TAG_SIGLA])
                if code in fields and GeoLevel.COMUNE in q.detail_level:
                    # An obsolete abbreviation can itself prevent name matching.
                    name_col, name_kind = q.detail_level[GeoLevel.COMUNE]
                    if name_kind == CodeLevel.DENOMINATION:
                        exact = q._clean_denomination(df[name_col].astype("string")).astype("string").eq(
                            q._clean_denomination(candidate.map(registry[city]).astype("string"))).fillna(False)
                        abbr = df[column].astype("string").str.strip().str.upper()
                        retired = (df.istat_status.eq("historical") & exact & ~conflict &
                                   abbr.str.fullmatch("[A-Z]{2}", na=False) &
                                   ~abbr.isin(registry[cfg.TAG_SIGLA].dropna()) & expected.notna())
                        df.loc[retired, tag + "_check"] = True
                        df.loc[retired, tag + "_correction"] = expected[retired]
                        df.loc[retired, city + "_check"] = False
                        df.loc[retired, city + "_correction"] = None
            elif kind == CodeLevel.CODE:
                key = {city: code, province: cfg.TAG_CODICE_PROVINCIA, region: cfg.TAG_CODICE_REGIONE}[tag]
                expected = _format(candidate.map(registry[key]), df[column], {city: 6, province: 3, region: 2}[tag])
            df.loc[missing, tag + "_check"] = True
            df.loc[missing, tag + "_correction"] = expected[missing]

        for key, prefix, width in [(cfg.TAG_CODICE_PROVINCIA, "province_code", 3),
                                   (cfg.TAG_CODICE_REGIONE, "region_code", 2),
                                   (cfg.TAG_SIGLA, "province_abbr", None)]:
            if key not in fields:
                continue
            original = df[fields[key]]
            expected = candidate.map(registry[key])
            if width:
                values = _codes(original, df.index)
                proposal = _format(expected, original, width)
            else:
                values = original.astype("string").str.strip().str.upper()
                proposal = expected
            valid = values.isin(registry[key].dropna())
            mismatch = expected.notna() & values.ne(expected).fillna(True)
            df[prefix + "_check"] = ~valid | mismatch
            safe = ~valid | (support.ge(2) & mismatch)
            df[prefix + "_correction"] = proposal.where(safe & expected.notna())

    return candidate, support, conflict


def finish(df, inputs):
    """Only a proposal for the same field can cover a reported issue."""
    checks = [c for c in df if c.endswith("_check") and c not in inputs]
    pending = pd.Series(False, index=df.index)
    proposed = pending.copy()
    for col in checks:
        correction = col.removesuffix("_check") + "_correction"
        flag = df[col].fillna(False).astype(bool)
        if correction in df and correction not in inputs:
            covered = df[correction].notna()
            pending |= flag & ~covered
            proposed |= flag & covered
        else:
            pending |= flag
    df["check"] = pending | proposed
    df["solved"] = proposed & ~pending
    df["quality_status"] = "valid"
    df.loc[pending, "quality_status"] = "review"
    df.loc[pending & proposed, "quality_status"] = "partial"
    df.loc[df.solved, "quality_status"] = "proposed"
