import os
import shutil
from datetime import datetime
import logging
import geopandas as gpd
import numpy as np
import pandas as pd
import urllib.request
import zipfile
from typing import Dict

from valdec.decorators import validate
from pathlib import Path
from geo_ita.src.definition import root_path
from geo_ita.src._bundle import ensure_snapshot
from geo_ita.src.utils import *

# Initialize logger
log = logging.getLogger(__name__)
log.addHandler(logging.NullHandler())


# Helper functions to fetch lists of Italian geographical entities

def get_comuni_list() -> List[str]:
    """
    Returns a list of names of Italian comuni (municipalities).
    """
    df = get_df_comuni()
    return list(df[cfg.TAG_COMUNE].values)


def get_province_list() -> List[str]:
    """
    Returns a list of names of Italian provinces.
    """
    df = get_df_province()
    return list(df[cfg.TAG_PROVINCIA].unique())


def get_regioni_list() -> List[str]:
    """
    Returns a list of names of Italian regions.
    """
    df = get_df_regioni()
    return list(df[cfg.TAG_REGIONE].unique())


def __get_last_file_from_folder(path, date_format="%d_%m_%Y"):
    files = os.listdir(path)
    last_files = ""
    last_date = datetime(1999, 1, 1)
    for f in files:
        try:
            date = pd.to_datetime(f.split(".")[0][-10:], format=date_format)
            if date > last_date:
                last_date = date
                last_files = f
        except:
            pass
    return last_files, last_date


def __get_last_shape_file_from_folder(path):
    files = os.listdir(path)
    last_files = ""
    last_date = datetime(1999, 1, 1)
    for f in files:
        if f.split(".")[1] == "shp":
            date = pd.to_datetime(f.split("_")[0][-8:], format="%d%m%Y")
            if date > last_date:
                last_date = date
                last_files = f
    return last_files, last_date


def __rename_columns(df: pd.DataFrame, rename_dict: Dict[str, str]) -> None:
    """
    Rename columns in a dataframe based on a dictionary.

    Parameters:
    - df (pd.DataFrame): The DataFrame whose columns will be renamed.
    - rename_dict (dict): A dictionary where keys are original column names and values are new names.

    Returns:
    None: Modifies the DataFrame in place.
    """
    df.columns = [rename_dict.get(x, x) for x in df.columns]


def _get_registry_df(*, base=root_path) -> pd.DataFrame:
    """
    Load and process the ISTAT registry DataFrame for Italian municipalities (comuni),
    adding provincial and regional details.

    Returns:
    pd.DataFrame: A processed DataFrame with standardized columns for Italian municipal data.
    """
    # Define the file path for registry data
    path = base / Path(cfg.registry_comuni["path"])

    # Load data and check for successful loading
    try:
        df = pd.read_pickle(path)
    except FileNotFoundError:
        raise FileNotFoundError(f"File not found at the specified path: {path}")

    # Rename columns based on the provided dictionary
    __rename_columns(df, cfg.registry_comuni["column_rename"])

    # Ensure specific columns have integer types, catching errors
    for tag in [cfg.TAG_CODICE_COMUNE, cfg.TAG_CODICE_PROVINCIA, cfg.TAG_CODICE_REGIONE]:
        if tag in df.columns:
            df[tag] = df[tag].astype(int, errors='raise')
        else:
            raise KeyError(f"Expected column '{tag}' not found in DataFrame.")

    # Duplicate region and province columns to add variations with Italian/foreign labels
    df[cfg.TAG_REGIONE + cfg.TAG_ITA_STRANIERA] = df[cfg.TAG_REGIONE]
    df[cfg.TAG_REGIONE] = df[cfg.TAG_REGIONE].str.split("/").str[0]

    df[cfg.TAG_PROVINCIA + cfg.TAG_ITA_STRANIERA] = df[cfg.TAG_PROVINCIA]
    df[cfg.TAG_PROVINCIA] = df[cfg.TAG_PROVINCIA].str.split("/").str[0]

    # Handle cases where the "sigla" (abbreviation) for Napoli is missing
    napoli_condition = (df[cfg.TAG_COMUNE].str.lower() == "napoli") & (df[cfg.TAG_SIGLA].isna())
    if napoli_condition.sum() > 0:
        df.loc[napoli_condition, cfg.TAG_SIGLA] = "NA"

    return df


def _clean_denomination_text(series):
    """
    Clean and standardize text in a pandas Series.

    Parameters:
    - series (pd.Series): The Series to be cleaned.

    Returns:
    - pd.Series: The cleaned Series.
    """
    series = series.fillna("").astype(str)
    series = series.where(series != "", None)
    series = series.str.lower()
    series = series.str.replace(r'[^\w\s]', ' ', regex=True)
    series = series.str.strip()
    series = series.str.replace(r'\s+', ' ', regex=True)
    series = series.replace(cfg.comuni_exceptions)
    series = series.str.normalize('NFKD').str.encode('ascii', errors='ignore').str.decode('utf-8')
    series = series.replace(cfg.comuni_exceptions)

    for old, new in cfg.clear_denomination.items():
        series = series.str.replace(old, new)

    return series


def _get_double_language_mapping(df0, tag_ita, tag_foreign):
    """
    Create a mapping dictionary for names in two languages by cleaning and standardizing variations.

    Parameters:
    - df (pd.DataFrame): DataFrame containing Italian and foreign language names.
    - tag_ita (str): Column name for the Italian denomination.
    - tag_foreign (str): Column name for the foreign language denomination.

    Returns:
    dict: A dictionary where keys are foreign language names, and values are Italian names.
    """
    # Filter only the columns needed and keep rows with differing names in both languages
    df = df0[[tag_ita, tag_foreign]].drop_duplicates()
    df = df[df[tag_ita] != df[tag_foreign]]

    # Replace delimiters and split the foreign language names
    df[tag_foreign] = df[tag_foreign].where(df[tag_foreign].str.match(r'^(\w+)/\1$'),
                                            df[tag_foreign].str.split("/"))

    # Expand rows for each alternative name in the foreign language column
    df = df.explode(tag_foreign)

    # Remove any remaining identical pairs and create the dictionary mapping
    df = df[df[tag_ita] != df[tag_foreign]]
    df = df[~df[tag_foreign].isin(df0[tag_ita])]
    df = df.drop_duplicates()

    # Clean text for both columns
    df[tag_foreign] = _clean_denomination_text(df[tag_foreign])
    df[tag_ita] = _clean_denomination_text(df[tag_ita])

    return df.set_index(tag_foreign)[tag_ita].to_dict()


def get_double_languages_denomination(geo_level, df):
    if geo_level == GeoLevel.COMUNE:
        return _get_double_language_mapping(df, cfg.TAG_COMUNE, cfg.TAG_COMUNE + cfg.TAG_ITA_STRANIERA)
    if geo_level == GeoLevel.PROVINCIA:
        return _get_double_language_mapping(df, cfg.TAG_PROVINCIA, cfg.TAG_PROVINCIA + cfg.TAG_ITA_STRANIERA)
    if geo_level == GeoLevel.REGIONE:
        return _get_double_language_mapping(df, cfg.TAG_REGIONE, cfg.TAG_REGIONE + cfg.TAG_ITA_STRANIERA)


def create_administrative_changes_df(*, base=root_path):
    path = base / Path(cfg.variazioni_amministrative["path"])
    df = pd.read_pickle(path)
    __rename_columns(df, cfg.variazioni_amministrative["column_rename"])
    df = df[df["tipo_variazione"].isin(["ES", "CD"])]
    df["Contenuto del provvedimento"] = df["Contenuto del provvedimento"].fillna("")
    df = df[~df["Contenuto del provvedimento"].str.contains("accanto alla denominazione in lingua italiana")]
    # Ensure specific columns have integer types, catching errors
    for tag in [cfg.TAG_CODICE_COMUNE, cfg.TAG_CODICE_PROVINCIA, cfg.TAG_CODICE_REGIONE]:
        if tag in df.columns:
            df[tag] = df[tag].astype(int, errors='raise')
        else:
            raise KeyError(f"Expected column '{tag}' not found in DataFrame.")
    df.to_pickle(base / Path(cfg.df_variazioni_mapping["path"]))
    return


def get_administrative_changes_df():
    ensure_snapshot()
    return pd.read_pickle(root_path / Path(cfg.df_variazioni_mapping["path"]))


def _get_popolazione_df(*, base=root_path):
    """
    Returns
    Restituisce un dataset contenente la popolazione dei singoli comuni italiani (dato ISTAT)
    """
    path = base / Path(cfg.popolazione_comuni["path"])
    df = pd.read_pickle(path)
    registry = pd.read_pickle(base / Path(cfg.registry_comuni["path"]))
    df = _align_population_to_registry(df, registry)
    __rename_columns(df, cfg.popolazione_comuni["column_rename"])
    df = df[df[cfg.TAG_CODICE_COMUNE].notnull()]
    df[cfg.TAG_CODICE_COMUNE] = df[cfg.TAG_CODICE_COMUNE].astype(int)
    return df


def _get_comuni_shape_df(*, base=root_path):
    """
    Returns a dataset with the shapes of each Italian municipality (Source: ISTAT).
    Dataset used for geographic plots of Italy.
    """
    path = base / Path(cfg.shape_comuni["path"])
    last_files, _ = __get_last_shape_file_from_folder(path)
    df = gpd.read_file(path / Path(last_files), encoding='utf-8')
    __rename_columns(df, cfg.shape_comuni["column_rename"])
    df["center_x"] = df["geometry"].centroid.x
    df["center_y"] = df["geometry"].centroid.y
    df[cfg.TAG_CODICE_COMUNE] = df[cfg.TAG_CODICE_COMUNE].astype(int)
    return df


def _get_province_shape_df(*, base=root_path):
    """
    Returns a dataset with the shapes of each Italian province (Source: ISTAT).
    Dataset used for geographic plots of Italy.
    """
    path = base / Path(cfg.shape_province["path"])
    last_files, _ = __get_last_shape_file_from_folder(path)
    df = gpd.read_file(path / Path(last_files), encoding='utf-8')
    __rename_columns(df, cfg.shape_province["column_rename"])
    df["center_x"] = df["geometry"].centroid.x
    df["center_y"] = df["geometry"].centroid.y
    df[cfg.TAG_CODICE_PROVINCIA] = df[cfg.TAG_CODICE_PROVINCIA].astype(int)
    return df


def _get_regioni_shape_df(*, base=root_path):
    """
    Returns a dataset with the shapes of each Italian region (Source: ISTAT).
    Dataset used for geographic plots of Italy.
    """
    path = base / Path(cfg.shape_regioni["path"])
    last_files, _ = __get_last_shape_file_from_folder(path)
    df = gpd.read_file(path / Path(last_files), encoding='utf-8')
    __rename_columns(df, cfg.shape_regioni["column_rename"])
    df["center_x"] = df["geometry"].centroid.x
    df["center_y"] = df["geometry"].centroid.y
    df[cfg.TAG_CODICE_REGIONE] = df[cfg.TAG_CODICE_REGIONE].astype(int)
    return df


def get_df(level):
    if level == GeoLevel.COMUNE:
        return get_df_comuni()

    if level == GeoLevel.PROVINCIA:
        return get_df_province()

    if level == GeoLevel.REGIONE:
        return get_df_regioni()

    else:
        raise Exception("Unknown level")


def _calculate_area_from_shape(df):
    df = gpd.GeoDataFrame(
        df, geometry="geometry"
    )
    df.crs = cfg.SHAPE_CRS
    df[cfg.TAG_SUPERFICIE] = df["geometry"].area / 10 ** 6  # Convert to km2
    return pd.DataFrame(df)


def create_df_comuni(*, base=root_path):
    registry = _get_registry_df(base=base)[cfg.registry_comuni["column_rename"].values()]
    popolazione = _get_popolazione_df(base=base)[cfg.popolazione_comuni["column_rename"].values()]
    df = registry.merge(popolazione, how="left", on=cfg.TAG_CODICE_COMUNE)
    shape = _get_comuni_shape_df(base=base)[cfg.shape_comuni["column_rename"].values()]
    df = df.merge(shape, how="left", on=cfg.TAG_CODICE_COMUNE)
    df = _calculate_area_from_shape(df)
    df.to_pickle(base / Path(cfg.df_comuni["path"]))
    return


def get_df_comuni() -> pd.DataFrame:
    """
        Returns
        A dataframe with all the following details for each comune:
         - Population
         - Area
         - Shape
         - provincia and Regione
    """
    ensure_snapshot()
    return pd.read_pickle(root_path / Path(cfg.df_comuni["path"]))


def create_df_province(*, base=root_path):
    registry = _get_registry_df(base=base)[
        list(cfg.registry_comuni["column_rename"].values()) + [cfg.TAG_PROVINCIA + cfg.TAG_ITA_STRANIERA]]
    popolazione = _get_popolazione_df(base=base)[cfg.popolazione_comuni["column_rename"].values()]
    df = registry.merge(popolazione, how="left", on=cfg.TAG_CODICE_COMUNE)
    df["sigla"] = df["sigla"].fillna("NAN")
    df = \
    df.groupby([cfg.TAG_PROVINCIA, cfg.TAG_PROVINCIA + cfg.TAG_ITA_STRANIERA, cfg.TAG_CODICE_PROVINCIA, cfg.TAG_SIGLA,
                cfg.TAG_REGIONE, cfg.TAG_AREA_GEOGRAFICA])[
        [cfg.TAG_POPOLAZIONE]].sum().reset_index()
    df = df.replace({'NAN': None})
    shape = _get_province_shape_df(base=base)[cfg.shape_province["column_rename"].values()]
    df = df.merge(shape, how="left", on=cfg.TAG_CODICE_PROVINCIA)
    df = _calculate_area_from_shape(df)
    df.to_pickle(base / Path(cfg.df_province["path"]))
    return


def get_df_province() -> pd.DataFrame:
    """
        Returns
        A dataframe with all the following details for each provincia:
         - Population
         - Area
         - Shape
         - Regione
    """
    ensure_snapshot()
    return pd.read_pickle(root_path / Path(cfg.df_province["path"]))


def create_df_regioni(*, base=root_path):
    registry = _get_registry_df(base=base)[
        list(cfg.registry_comuni["column_rename"].values()) + [cfg.TAG_REGIONE + cfg.TAG_ITA_STRANIERA]]
    popolazione = _get_popolazione_df(base=base)[cfg.popolazione_comuni["column_rename"].values()]
    df = registry.merge(popolazione, how="left", on=cfg.TAG_CODICE_COMUNE)
    df["sigla"] = df["sigla"].fillna("NAN")
    df = df.groupby(
        [cfg.TAG_REGIONE, cfg.TAG_CODICE_REGIONE, cfg.TAG_REGIONE + cfg.TAG_ITA_STRANIERA, cfg.TAG_AREA_GEOGRAFICA])[
        [cfg.TAG_POPOLAZIONE]].sum().reset_index()
    shape = _get_regioni_shape_df(base=base)[cfg.shape_regioni["column_rename"].values()]
    df = df.merge(shape, how="left", on=cfg.TAG_CODICE_REGIONE)
    df = _calculate_area_from_shape(df)
    df.to_pickle(base / Path(cfg.df_regioni["path"]))
    return df


def get_df_regioni() -> pd.DataFrame:
    """
        Returns
        A dataframe with all the following details for each Regione:
         - Population
         - Area
         - Shape
    """
    ensure_snapshot()
    return pd.read_pickle(root_path / Path(cfg.df_regioni["path"]))


def _get_shape_italia():
    df = get_df_regioni()
    df["key"] = "Italia"
    df = gpd.GeoDataFrame(df, geometry="geometry")
    df = df.dissolve(by='key')
    return df


def _download_file(url, destination_path):
    """Download a file from a URL to a specified path."""
    log.info(f"Downloading file from {url}")
    start = datetime.now()
    with urllib.request.urlopen(url, timeout=120) as response, open(destination_path, "wb") as target:
        shutil.copyfileobj(response, target)
        size = response.headers.get("Content-Length")
        if size and target.tell() != int(size):
            raise OSError(f"Incomplete download from {url}")
    log.info(f"Download completed in {datetime.now() - start}")


def _unzip_file(zip_path, extract_to):
    """Unzip a file to the specified directory and delete the original zip file."""
    log.info("Starting file extraction")
    start = datetime.now()
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    os.remove(zip_path)
    log.info(f"Extraction completed in {datetime.now() - start}")


def _process_population_data(file_path, output_path, factor):
    """
    Load, process, and save population data, reducing memory usage.

    Parameters:
    - file_path (Path): Path to the CSV file with population data.
    - output_path (Path): Path to save the processed DataFrame.
    - factor (float): Multiplicative factor for population values.

    Returns:
    pd.DataFrame: Processed population DataFrame.
    """
    df = pd.read_csv(file_path)
    df.columns = ["Lon", "Lat", "Population"]

    # Optimize memory usage by changing data types
    df["Lat"] = df["Lat"].astype('float32')
    df["Lon"] = df["Lon"].astype('float32')
    df["Population"] = (df["Population"] * factor).round(0).astype('int32')

    # Filter out rows with zero population
    df = df[df["Population"] > 0]

    # Save the processed DataFrame as a pickle file
    df.to_pickle(output_path)
    os.remove(file_path)
    return df


def _download_and_prepare_population_density_data():
    """
    Download, extract, process, and save high-resolution population density data for Italy.

    Returns:
    pd.DataFrame: Processed population DataFrame.
    """
    # Paths and configuration setup
    link = cfg.high_resolution_population_density["link"]
    file_name = Path(link).name
    folder_path = root_path / Path(cfg.high_resolution_population_density["folder_path"])
    file_path = folder_path / file_name
    csv_path = folder_path / file_name.replace(".zip", "").replace("_csv", ".csv")
    output_path = root_path / Path(cfg.high_resolution_population_density["file_path"])
    factor = cfg.high_resolution_population_density["multiplicative_factor"]

    # Ensure folder exists
    folder_path.mkdir(parents=True, exist_ok=True)

    # Download and unzip data
    _download_file(link, file_path)
    _unzip_file(file_path, folder_path)

    # Process and save the data
    df = _process_population_data(csv_path, output_path, factor)
    return df


@validate
def get_high_resolution_population_density_df() -> pd.DataFrame:
    file_path = root_path / Path(cfg.high_resolution_population_density["file_path"])
    if os.path.exists(file_path):
        log.info("Start loading the file")
        start = datetime.now()
        df = pd.read_pickle(file_path)
        end = datetime.now()
        log.info("File loaded in {}".format(end - start))
    else:
        df = _download_and_prepare_population_density_data()
    df["Population"] = df["Population"] / cfg.high_resolution_population_density["multiplicative_factor"]
    return df


def remove_high_resolution_population_density_file():
    file_path = root_path / Path(cfg.high_resolution_population_density["file_path"])
    if os.path.isfile(file_path):
        os.remove(file_path)


def create_df(*, base=root_path):
    create_df_comuni(base=base)
    create_df_province(base=base)
    create_df_regioni(base=base)
    create_administrative_changes_df(base=base)


# The official ISTAT registry exposes the equivalent municipality codes in
# the territorial classification with 107 provinces (2017–2025).
_POPULATION_CODE_ALIAS = "Codice Comune numerico con 107 Province (dal 2017 al 2025)"
_REGISTRY_CODE = "Codice Comune formato alfanumerico"


def _attach_population_alias(registry, istat_reference):
    """Retain the official crosswalk for municipalities in the target registry."""
    result = registry.copy()
    if _POPULATION_CODE_ALIAS not in istat_reference:
        # Some older/future source schemas may not expose this crosswalk.
        # Direct code matches still work; reconciliation will reject gaps.
        result[_POPULATION_CODE_ALIAS] = ""
        return result
    current = pd.to_numeric(istat_reference[_REGISTRY_CODE], errors="raise").astype(int)
    legacy = pd.to_numeric(istat_reference[_POPULATION_CODE_ALIAS], errors="coerce")
    if not current.is_unique:
        raise ValueError("Duplicate municipality codes in ISTAT reference")
    aliases = legacy.astype("Int64")
    result[_POPULATION_CODE_ALIAS] = (
        result[_REGISTRY_CODE].map(pd.Series(aliases.array, index=current))
        .astype("Int64").astype("string").fillna("").astype(object)
    )
    return result


def _align_population_to_registry(data, registry):
    """Reconcile SDMX codes to the registry; reject ambiguous or partial joins."""
    code_col = "Codice Comune"
    pop_col = "Popolazione"
    result = data[[code_col, pop_col]].copy()
    population_codes = pd.to_numeric(result[code_col], errors="raise")
    target_codes = pd.to_numeric(registry[_REGISTRY_CODE], errors="raise")
    for codes in (population_codes, target_codes):
        if (codes.isna().any() or not np.isfinite(codes).all()
                or not codes.eq(codes.round()).all() or not codes.between(1, 999999).all()
                or not codes.is_unique):
            raise ValueError("Invalid or duplicate municipality codes")
    result[code_col] = population_codes.astype(int)
    target_codes = target_codes.astype(int)
    result[pop_col] = pd.to_numeric(result[pop_col], errors="raise")
    values = result[pop_col]
    if values.isna().any() or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Missing or invalid population values")
    total = values.sum()
    expected = set(target_codes)
    original = set(result[code_col])
    missing = expected - original
    extra = original - expected
    if missing or extra:
        if _POPULATION_CODE_ALIAS not in registry:
            raise ValueError("Population and registry codes differ; ISTAT crosswalk missing")
        pairs = pd.DataFrame({
            "new": target_codes,
            "old": pd.to_numeric(registry[_POPULATION_CODE_ALIAS], errors="coerce"),
        }).dropna()
        # Direct matches take priority, but any fallback must be one-to-one
        # and backed by the official table, never by a guessed name or prefix.
        pairs = pairs[pairs["old"].isin(extra) & pairs["new"].isin(missing)]
        if (not pairs["old"].is_unique or not pairs["new"].is_unique
                or set(pairs["old"]) != extra or set(pairs["new"]) != missing):
            raise ValueError(
                f"Population/registry mismatch: {len(missing)} missing, "
                f"{len(extra)} unexpected codes; a complete one-to-one "
                "ISTAT crosswalk is required"
            )
        mapping = dict(zip(pairs["old"].astype(int), pairs["new"].astype(int)))
        result[code_col] = result[code_col].replace(mapping)
        log.info("Reconciled %d old municipality codes", len(mapping))
    if (not result[code_col].is_unique or set(result[code_col]) != expected
            or len(result) != len(registry) or result[pop_col].sum() != total):
        raise ValueError("Population reconciliation changed coverage or population total")
    result[code_col] = result[code_col].astype(str).str.zfill(6)
    return result


def _build_registry_for_year(istat_df, anpr_df, year, *, provinces=None):
    """Build the 1 January registry with province keys compatible with COD_PROV.

    ANPR uses statistical metropolitan codes for some provinces; use the
    official ISTAT crosswalk instead of treating both code systems as identical.
    Dated ISTAT layers supply province codes that disappeared after a reform.
    """
    province = "Codice Provincia (Storico)(1)"
    uts = "Codice dell'Unità territoriale sovracomunale \n(valida a fini statistici)"
    municipality = "Codice Comune formato alfanumerico"
    name = "Denominazione in italiano"
    bilingual = "Denominazione (Italiana e straniera)"
    region = "Codice Regione"
    # Both code types map to the historical province identifier used by
    # shape_province (COD_PROV), e.g. 312 -> 112 and 318 -> 118 in 2026.
    reference = istat_df.copy()
    reference[province] = pd.to_numeric(reference[province], errors="raise").astype(int)
    reference[uts] = pd.to_numeric(reference[uts], errors="raise").astype(int)
    if provinces is not None:
        # Keep the year's crosswalk even where a later reform reused a code.
        labels = {v: k for k, v in cfg.registry_comuni["column_rename"].items()}
        regions = reference[[region, labels[cfg.TAG_REGIONE], labels[cfg.TAG_AREA_GEOGRAFICA]]].drop_duplicates()
        dated = provinces[["COD_REG", "COD_PROV", "COD_UTS", "DEN_UTS", "SIGLA"]].rename(columns={
            "COD_REG": region, "COD_PROV": province, "COD_UTS": uts,
            "DEN_UTS": labels[cfg.TAG_PROVINCIA], "SIGLA": labels[cfg.TAG_SIGLA]})
        dated = dated.merge(regions, on=region, how="left", validate="many_to_one")
        reference = dated
    code_map = pd.concat([
        reference[[province]].assign(anpr_province=reference[province]),
        reference[[province]].assign(anpr_province=reference[uts]),
    ]).drop_duplicates()
    if not code_map["anpr_province"].is_unique:
        raise ValueError("Ambiguous ISTAT historical/statistical province crosswalk")

    as_of = f"{year}-01-01"
    archive = anpr_df.copy()
    for col in ("DATAISTITUZIONE", "DATACESSAZIONE"):
        archive[col] = archive[col].astype(str)
        if not archive[col].str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
            raise ValueError(f"Unexpected ANPR date format in {col}")
    active = archive.loc[
        (archive["DATAISTITUZIONE"] <= as_of)
        & (archive["DATACESSAZIONE"] > as_of)
    ].copy()
    if active.empty:
        raise ValueError(f"No active ANPR municipalities on {as_of}")
    active[municipality] = pd.to_numeric(active["CODISTAT"], errors="raise").astype(int)
    active["anpr_province"] = pd.to_numeric(active["IDPROVINCIAISTAT"], errors="raise").astype(int)
    active = active.merge(code_map, on="anpr_province", how="left", validate="many_to_one")
    if active[province].isna().any():
        missing = active.loc[active[province].isna(), "anpr_province"].unique()
        raise ValueError(f"ANPR province codes absent from ISTAT crosswalk: {missing.tolist()}")
    active[province] = active[province].astype(int)
    active[name] = _clean_denomination(active["DENOMINAZIONE_IT"])
    other = active["ALTRADENOMINAZIONE"].fillna("").astype(str).str.strip()
    active[bilingual] = _clean_denomination(active["DENOMINAZIONE_IT"].where(
        other.eq(""), active["DENOMINAZIONE_IT"] + "/" + other
    ))
    active["_anpr_region"] = pd.to_numeric(active["IDREGIONE"], errors="raise").astype(int)
    if not active[municipality].is_unique:
        raise ValueError(f"Duplicate active ANPR municipality codes on {as_of}")

    columns = list(cfg.registry_comuni["column_rename"])
    metadata_columns = [c for c in columns if c not in (municipality, name, bilingual)]
    metadata = reference[metadata_columns].drop_duplicates()
    if not metadata[province].is_unique:
        raise ValueError("Conflicting ISTAT province metadata: cannot join unambiguously")
    result = active[[name, municipality, province, bilingual, "_anpr_region"]].merge(
        metadata, on=province, how="left", validate="many_to_one"
    )
    if result[columns].isna().any().any():
        raise ValueError("Incomplete registry after the ISTAT province join")
    if not pd.to_numeric(result[region], errors="raise").eq(result["_anpr_region"]).all():
        raise ValueError("ANPR and ISTAT disagree on the region of at least one municipality")
    result = result[columns].copy()
    for col in (municipality, province, region):
        result[col] = pd.to_numeric(result[col], errors="raise").astype(int)
    return _attach_population_alias(result, istat_df)


def _fetch_registry_for_year(year: int, *, base=root_path):
    """Download and validate the municipality registry as of 1 January."""
    pickle_path = base / Path(cfg.registry_comuni["path"])
    excel_path = pickle_path.with_suffix(".xlsx")
    _download_file(cfg.registry_comuni["link"], excel_path)
    istat_df = pd.read_excel(excel_path, keep_default_na=False)

    variation_link = "https://www.anagrafenazionale.interno.it/wp-content/uploads/ANPR_archivio_comuni.csv"
    anpr_path = pickle_path.parent / "ANPR_archivio_comuni.csv"
    _download_file(variation_link, anpr_path)
    anpr_df = pd.read_csv(anpr_path, dtype=str, keep_default_na=False)
    shape = next((base / cfg.shape_province["path"]).glob("*.shp"))
    provinces = gpd.read_file(shape, encoding="utf-8", ignore_geometry=True)
    result = _build_registry_for_year(istat_df, anpr_df, year, provinces=provinces)
    tmp = pickle_path.with_suffix(".tmp")
    result.to_pickle(tmp)
    os.replace(tmp, pickle_path)
    excel_path.unlink()
    log.info("Saved registry for 1 January %s: %s municipalities", year, len(result))
    return


def _clean_denomination(series):
    """
        Clean and standardize the denomination text in a pandas Series.

        Parameters:
        - series (pd.Series): The Series to be cleaned.

        Returns:
        - pd.Series: The cleaned Series.
        """
    series = series.str.title()

    # Replace specific words with their lowercase equivalents
    words_to_replace = ["di", "della", "sopra", "dei", "da", "sul", "presso", "delle", "del", "degli", "con", "li",
                        "bel", "valle", "val", "nel", "a", "in", "e"]
    for word in words_to_replace:
        series = series.str.replace(f' {word.capitalize()} ', f' {word} ', regex=False)

    # Replace specific prefixes with their lowercase equivalents
    prefixes_to_replace = ["d'", "de'", "dell'", "sull'", "all'"]
    for prefix in prefixes_to_replace:
        series = series.str.replace(f' {prefix.capitalize()}', f'  {prefix}', regex=False)

    return series


def update_data_istat(year=None, *, dry_run=False):
    """Refresh the local snapshot, or download and validate it without publishing."""
    from geo_ita.src._istat_update import refresh
    return refresh(root_path, year, dry_run=dry_run)


def validate_data_istat():
    """Check trusted local data without network access."""
    from geo_ita.src._istat_update import validate_snapshot
    ensure_snapshot()
    return validate_snapshot(root_path)
