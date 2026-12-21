"""Offline batch processing. The input type selects the engine, regardless of size."""
import pandas as pd

from geo_ita.data_enrichment import AddGeographicalInfo, GeoDataQuality


def _project(frame, keys):
    if len(set(keys)) != len(keys):
        raise ValueError("Use a different input column for each geographic field")
    if isinstance(frame, pd.DataFrame):
        if not frame.columns.is_unique:
            raise ValueError("Duplicate column names")
        return frame.loc[:, keys].copy(deep=False), None
    if type(frame).__module__.split(".")[0] == "polars":
        import polars as pl
        if isinstance(frame, pl.DataFrame):
            distinct = frame.select(keys).unique(maintain_order=True)
            return pd.DataFrame(distinct.to_dict(as_series=False), dtype=object), distinct
    raise TypeError("Expected pandas or Polars DataFrame. Collect a LazyFrame explicitly.")


def _attach(frame, distinct, keys, result):
    extra = result.drop(columns=keys).drop(columns="geometry", errors="ignore")
    overlap = set(extra.columns).intersection(frame.columns)
    if overlap:
        raise ValueError(f"Rename conflicting output columns {sorted(overlap)}")
    if distinct is None:
        return pd.concat([frame, extra], axis=1)
    import polars as pl
    # Return only distinct answers to Polars. No conversion of payload or join keys.
    series = []
    for name, values in extra.items():
        clean = values.astype(object).where(values.notna(), None).tolist()
        series.append(pl.Series(name, clean, strict=False))
    lookup = distinct.with_columns(series)
    return frame.join(lookup, on=keys, how="left", validate="m:1",
                      nulls_equal=True, maintain_order="left")


def _configure(obj, comune, provincia, regione):
    if comune is not None:
        obj.set_comuni_tag(comune)
    if provincia is not None:
        obj.set_province_tag(provincia)
    if regione is not None:
        obj.set_regioni_tag(regione)


def enrich(frame, *, comune=None, provincia=None, regione=None, diagnostics=False, suffix=None,
           density=None, density_column="density", xy=None, crs=None, geometry_column=None):
    """Attach municipality information, sampled density, or both in input order."""
    if comune is None and (density is None or provincia or regione or diagnostics or suffix):
        raise ValueError("Provide comune for administrative enrichment or density for sampling.")
    if density is None and (xy is not None or crs is not None or geometry_column or density_column != "density"):
        raise ValueError("Sampling options require density.")
    if density is not None:
        from .spatial import DensityGrid
        if not isinstance(density, DensityGrid):
            raise TypeError("density must be a DensityGrid")
        if not isinstance(density_column, str) or not density_column or density_column in frame.columns:
            raise ValueError("Provide a new density_column name.")
        values = density.sample(frame, xy=xy, crs=crs, geometry_column=geometry_column)
        if isinstance(frame, pd.DataFrame):
            frame = frame.copy()
            frame[density_column] = values
        else:
            import polars as pl
            frame = frame.with_columns(pl.Series(density_column, values, nan_to_null=True))
        if comune is None:
            return frame
    keys = [k for k in (comune, provincia, regione) if k is not None]
    data, distinct = _project(frame, keys)
    if comune is None or data.empty:
        raise ValueError("Provide a municipality column and at least one row")
    matcher = AddGeographicalInfo(data)
    _configure(matcher, comune, provincia, regione)
    matcher.run_simple_match()
    result = matcher.get_result(False, False, suffix, "error", diagnostics)
    return _attach(frame, distinct, keys, result)


def check_quality(frame, *, comune=None, provincia=None, regione=None, cap=None,
                  reference=None, longitude=None, latitude=None, boundaries=None,
                  codice_comune=None, codice_provincia=None, codice_regione=None, sigla=None):
    """Keep all rows and attach quality evidence. Filter check for issues."""
    if (longitude is None) != (latitude is None):
        raise ValueError("Provide both longitude and latitude")
    if cap is None and (reference is not None or boundaries is not None):
        raise ValueError("A postal reference requires a cap column")
    keys = [k for k in (comune, provincia, regione, cap, longitude, latitude,
                       codice_comune, codice_provincia, codice_regione, sigla) if k is not None]
    if not keys:
        raise ValueError("Configure at least one geographic field")
    data, distinct = _project(frame, keys)
    quality = GeoDataQuality(data)
    _configure(quality, comune, provincia, regione)
    if longitude is not None:
        quality.set_latitude_longitude_tag(longitude, latitude)
    if cap is not None:
        quality.set_cap_tag(cap, reference, boundaries=boundaries)
    quality.set_istat_tags(comune=codice_comune, provincia=codice_provincia,
                           regione=codice_regione, sigla=sigla)
    quality.start_check()
    result = quality.get_results(all_rows=True)
    if longitude is not None:
        for key in (longitude, latitude):
            result[key] = data[key]
    return _attach(frame, distinct, keys, result)
