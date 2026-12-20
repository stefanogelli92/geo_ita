import logging
import os
from enum import Enum
from pathlib import Path
from typing import Union, Optional

from bokeh.models import (
    ColumnDataSource, DataTable, TableColumn, HTMLTemplateFormatter, CategoricalColorMapper,
    LabelSet, Label, WheelZoomTool, CustomJS, TabPanel, Tabs, TextInput, HoverTool, Legend, LegendItem
)
from bokeh.plotting import save, figure
from bokeh.io import output_file, show
from bokeh.layouts import column, row
from valdec.decorators import validate
import pandas as pd
import numpy as np
from shapely import Point
from geo_ita.src._map_background import add_background

from geo_ita.src._administrative_history import normalize_code
from geo_ita.src._data_enrichment import AddGeographicalInfo, get_city_from_coordinates, _create_geo_dataframe, _get_margins
from geo_ita.src.utils import GeoLevel, CodeLevel, infer_geographical_category, get_tag_registry, \
    test_column_in_dataframe, Check
import geo_ita.src.config as cfg

log = logging.getLogger(__name__)
log.addHandler(logging.NullHandler())


class GeoDataQuality:
    POINT_COLUMN = "geometry"
    CHECK_SUFFIX = "_check"
    CORRECTION_SUFFIX = "_correction"
    FLAG_ITALY_COLUMN = "is_in_italy"
    DATA_QUALITY_CHECK_TAG = "check_data_quality_add_info"

    @validate
    def __init__(self, df: pd.DataFrame):
        # Adding geometry to a private view must never change the caller's columns.
        self._source = df.copy(deep=False)
        self.original_df = self._source
        self._row_groups = None
        self._counts = None
        self.unique_key_column = None
        self.italy_name = "italy"
        self.detail_level = {}
        self._postal = None
        self._extra = {}
        self._xy = False

    def set_istat_tags(self, *, comune=None, provincia=None, regione=None, sigla=None):
        """Configure separate identifier columns alongside the name fields."""
        fields = {}
        for tag, column in [(cfg.TAG_CODICE_COMUNE, comune), (cfg.TAG_CODICE_PROVINCIA, provincia),
                            (cfg.TAG_CODICE_REGIONE, regione), (cfg.TAG_SIGLA, sigla)]:
            if column is not None:
                test_column_in_dataframe(self._source, column)
                fields[tag] = column
        self._extra = fields
        self._row_groups = None

    def set_cap_tag(self, column_name, reference=None, *, boundaries=None):
        """Use the offline crosswalk by default. Pass reference=False for format only."""
        from geo_ita.postal import PostalIndex
        test_column_in_dataframe(self._source, column_name)
        if reference is False:
            reference = None
        elif not isinstance(reference, PostalIndex):
            reference = PostalIndex(reference)
        self._postal = (column_name, reference, boundaries)
        self._row_groups = None

    @validate
    def set_unique_key_column(self, column_name: str):
        test_column_in_dataframe(self._source, column_name)
        if not self._source[column_name].is_unique:
            raise Exception("Insert a column with unique values.")
        self.unique_key_column = column_name

    @validate
    def set_comuni_tag(self, column_name: str):
        test_column_in_dataframe(self._source, column_name)
        code_level = infer_geographical_category(list(self._source[column_name].unique()))
        if code_level == CodeLevel.SIGLA:
            raise Exception(f"Found values in {column_name} similar to Province Sigla. "
                            f"Check the column name passed and the values on columns.")
        self.detail_level[GeoLevel.COMUNE] = (column_name, code_level)

    @validate
    def set_province_tag(self, column_name: str):
        test_column_in_dataframe(self._source, column_name)
        code_level = infer_geographical_category(list(self._source[column_name].unique()))
        self.detail_level[GeoLevel.PROVINCIA] = (column_name, code_level)

    @validate
    def set_regioni_tag(self, column_name: str):
        test_column_in_dataframe(self._source, column_name)
        code_level = infer_geographical_category(list(self._source[column_name].unique()))
        if code_level == CodeLevel.SIGLA:
            raise Exception(f"Found values in {column_name} similar to Province Sigla. "
                            f"Check the column name passed and the values on columns.")
        self.detail_level[GeoLevel.REGIONE] = (column_name, code_level)

    @validate
    def set_country_tag(self, column_name: str):
        test_column_in_dataframe(self._source, column_name)
        self.detail_level[GeoLevel.COUNTRY] = (column_name, CodeLevel.DENOMINATION)

    @validate
    def set_latitude_longitude_tag(
            self,
            longitude_column: Optional[str] = None,
            latitude_column: Optional[str] = None,
            geometry_column: Optional[str] = None,
    ):
        if longitude_column is not None:
            test_column_in_dataframe(self._source, latitude_column)
            test_column_in_dataframe(self._source, longitude_column)
        else:
            test_column_in_dataframe(self._source, geometry_column)

        self._xy = longitude_column is not None
        # Create point column
        if longitude_column is not None:
            from shapely import points
            x = pd.to_numeric(self._source[longitude_column], errors="coerce")
            y = pd.to_numeric(self._source[latitude_column], errors="coerce")
            self._source[self.POINT_COLUMN] = points(x.to_numpy(dtype=float, na_value=np.nan),
                                                     y.to_numpy(dtype=float, na_value=np.nan))
        else:
            self._source[self.POINT_COLUMN] = self._source[geometry_column]
        self.detail_level[GeoLevel.COORDINATES] = (self.POINT_COLUMN, CodeLevel.COORDINATES)

    def _first_check(self, geo_level):
        original_column = self.detail_level[geo_level][0]
        original_code = self.detail_level[geo_level][1]
        tag = get_tag_registry(CodeLevel.DENOMINATION, geo_level)

        # Clean column
        if original_code == CodeLevel.DENOMINATION:
            self.original_df[tag] = self._clean_denomination(self.original_df[original_column])
        elif original_code == CodeLevel.CODE:
            self.original_df[tag] = self.original_df[original_column].map(normalize_code).astype("Int64")
        else:
            self.original_df[tag] = self.original_df[original_column]

        # Check for missing values
        self.original_df[tag + self.CHECK_SUFFIX] = self.original_df[original_column].isna()

    def _second_check(self, geo_level, matched_codes=None):
        original_code = self.detail_level[geo_level][1]
        tag = get_tag_registry(CodeLevel.DENOMINATION, geo_level)

        self.original_df[tag + self.CHECK_SUFFIX] |= self.original_df[tag + "_" + geo_level].isna()
        if GeoLevel.COUNTRY in self.detail_level:
            country_column = self.detail_level[GeoLevel.COUNTRY][0]
            self.original_df[get_tag_registry(CodeLevel.DENOMINATION, GeoLevel.COUNTRY) + "_" + geo_level] = np.where(
                self.original_df[tag + "_" + geo_level].notnull(),
                self.italy_name,
                self.original_df[country_column]
            )

        # Check original value
        self.original_df[tag + self.CORRECTION_SUFFIX] = None
        if original_code == CodeLevel.DENOMINATION:
            wrong_position = (self.original_df[tag + "_" + geo_level] != self.original_df[tag]) & \
                             self.original_df[tag + "_" + geo_level].notnull()
            self.original_df.loc[wrong_position, tag + self.CHECK_SUFFIX] = True
            self.original_df.loc[wrong_position, tag + self.CORRECTION_SUFFIX] = self.original_df.loc[
                wrong_position, tag + "_" + geo_level]
        elif original_code == CodeLevel.CODE and matched_codes is not None:
            current_codes = matched_codes.map(normalize_code).astype("Int64")
            # get_result preserves row order; align by position, not input index.
            current_codes.index = self.original_df.index
            original_codes = self.original_df[self.detail_level[geo_level][0]].map(normalize_code).astype("Int64")
            changed = current_codes.notna() & original_codes.notna() & current_codes.ne(original_codes).fillna(False)
            self.original_df.loc[changed, tag + self.CHECK_SUFFIX] = True
            self.original_df.loc[changed, tag + self.CORRECTION_SUFFIX] = current_codes[changed].astype(object)

    def _check_two_level(self, level1, level2):
        tag = get_tag_registry(CodeLevel.DENOMINATION, level1)
        check_pos = (self.original_df[tag + "_" + level2].notnull() &
                     (self.original_df[tag + "_" + level2] != self.original_df[tag + "_" + level1]))
        self.original_df.loc[check_pos, tag + self.CHECK_SUFFIX] = True
        if self.detail_level[level1][1] == CodeLevel.CODE:
            # Do not place a denomination in a numeric-code correction column,
            # or claim a proposed code is valid when other context conflicts.
            self.original_df.loc[check_pos, tag + self.CORRECTION_SUFFIX] = None
            return
        fill_na_pos = check_pos & self.original_df[tag + "_" + level1].isna() & self.original_df[
            tag + self.CORRECTION_SUFFIX].isna()
        self.original_df.loc[fill_na_pos, tag + self.CORRECTION_SUFFIX] = self.original_df.loc[
            fill_na_pos, tag + "_" + level2]
        different_correction_pos = (
                check_pos &
                self.original_df[tag + "_" + level1].isna() &
                (self.original_df[tag + self.CORRECTION_SUFFIX] != self.original_df[tag + "_" + level2])
        )
        self.original_df.loc[different_correction_pos, tag + self.CORRECTION_SUFFIX] = None

    def _check_country(self):
        self._first_check(GeoLevel.COUNTRY)

        original_column = self.detail_level[GeoLevel.COUNTRY][0]
        tag = get_tag_registry(CodeLevel.DENOMINATION, GeoLevel.COUNTRY)

        italy_string_names = ["it", "italy", "italia", "ita"]
        # Get italy name
        values = self.original_df.loc[
            self.original_df[original_column].isin(italy_string_names), original_column].value_counts()
        if values.shape[0] >= 1:
            self.italy_name = values.index[0]

        self.original_df[tag + "_" + GeoLevel.COUNTRY] = self.original_df[original_column].map(
            {name: self.italy_name for name in italy_string_names})

        self._second_check(GeoLevel.COUNTRY)

    @staticmethod
    def _clean_denomination(series):
        series = series.astype(object) if series.isna().all() else series
        series = series.str.lower()
        series = series.str.replace(r'[^\w\s]', ' ', regex=True)  # Remove non alphabetic characters
        series = series.str.strip()
        series = series.str.replace(r'\s+', ' ', regex=True)
        series = series.str.normalize('NFKD').str.encode('ascii', errors='ignore').str.decode(
            'utf-8')  # Remove accent
        series = series.replace("", None)
        return series

    def _check_regione(self):
        self._first_check(GeoLevel.REGIONE)

        regione_column = self.detail_level[GeoLevel.REGIONE][0]
        regione_code = self.detail_level[GeoLevel.REGIONE][1]

        # Start finding the right name
        addinfo = AddGeographicalInfo(self.original_df)
        addinfo.set_regioni_tag(regione_column)
        addinfo.run_simple_match()
        if regione_code == CodeLevel.DENOMINATION:
            addinfo.run_similarity_match(threshold=0.85)
            addinfo.accept_similarity_result()
        check_df = addinfo.get_result(suffix=self.DATA_QUALITY_CHECK_TAG)
        self.original_df[cfg.TAG_REGIONE + "_" + GeoLevel.REGIONE] = self._clean_denomination(
            check_df[cfg.TAG_REGIONE + self.DATA_QUALITY_CHECK_TAG])

        code_column = get_tag_registry(CodeLevel.CODE, GeoLevel.REGIONE) + self.DATA_QUALITY_CHECK_TAG
        self._second_check(GeoLevel.REGIONE, check_df.get(code_column))

    def _check_provincia(self):
        self._first_check(GeoLevel.PROVINCIA)

        provincia_column = self.detail_level[GeoLevel.PROVINCIA][0]
        provincia_code = self.detail_level[GeoLevel.PROVINCIA][1]

        # Start finding the right name
        addinfo = AddGeographicalInfo(self.original_df)
        addinfo.set_province_tag(provincia_column)
        addinfo.run_simple_match()
        if provincia_code == CodeLevel.DENOMINATION:
            addinfo.run_similarity_match(threshold=0.85)
            addinfo.accept_similarity_result()
        check_df = addinfo.get_result(suffix=self.DATA_QUALITY_CHECK_TAG)
        self.original_df[cfg.TAG_REGIONE + "_" + GeoLevel.PROVINCIA] = self._clean_denomination(
            check_df[cfg.TAG_REGIONE + self.DATA_QUALITY_CHECK_TAG])
        self.original_df[cfg.TAG_PROVINCIA + "_" + GeoLevel.PROVINCIA] = self._clean_denomination(
            check_df[cfg.TAG_PROVINCIA + self.DATA_QUALITY_CHECK_TAG])

        code_column = get_tag_registry(CodeLevel.CODE, GeoLevel.PROVINCIA) + self.DATA_QUALITY_CHECK_TAG
        self._second_check(GeoLevel.PROVINCIA, check_df.get(code_column))

    def _check_comune(self):
        self._first_check(GeoLevel.COMUNE)

        comune_column = self.detail_level[GeoLevel.COMUNE][0]
        comune_code = self.detail_level[GeoLevel.COMUNE][1]

        # Start finding the right name
        addinfo = AddGeographicalInfo(self.original_df)
        addinfo.set_comuni_tag(comune_column)
        if GeoLevel.PROVINCIA in self.detail_level:
            addinfo.set_province_tag(self.detail_level[GeoLevel.PROVINCIA][0])
        if GeoLevel.REGIONE in self.detail_level:
            tag, kind = self.detail_level[GeoLevel.REGIONE]
            if kind == CodeLevel.DENOMINATION:
                # Match against the resolved regional name when available, retaining
                # the original spelling and its issue in the quality report.
                canonical = self.original_df[cfg.TAG_REGIONE + "_" + GeoLevel.REGIONE]
                addinfo.original_df = addinfo.original_df.copy(deep=False)
                context = canonical.fillna(self.original_df[tag])
                if GeoLevel.PROVINCIA in self.detail_level:
                    # An autonomous province label is sometimes supplied instead
                    # of the region. Require the province itself to agree.
                    province = self.original_df[cfg.TAG_PROVINCIA + "_" + GeoLevel.PROVINCIA]
                    alias = self.original_df[cfg.TAG_REGIONE].map({
                        "prov auton trento": "trento", "prov auton bolzano": "bolzano",
                        "provincia autonoma di trento": "trento", "provincia autonoma di bolzano": "bolzano"})
                    same = alias.notna() & alias.eq(province)
                    context = context.where(~same, self.original_df[cfg.TAG_REGIONE + "_" + GeoLevel.PROVINCIA])
                addinfo.original_df[tag] = context
            addinfo.set_regioni_tag(tag)
        addinfo.run_simple_match()
        if comune_code == CodeLevel.DENOMINATION:
            addinfo.run_find_frazioni(allow_external_services=self._allow_external_services)
            if self._allow_external_services:
                addinfo.run_find_frazioni_on_web()
            addinfo.run_similarity_match(threshold=0.85)
            addinfo.accept_similarity_result()
        check_df = addinfo.get_result(suffix=self.DATA_QUALITY_CHECK_TAG)
        self.original_df[cfg.TAG_REGIONE + "_" + GeoLevel.COMUNE] = self._clean_denomination(
            check_df[cfg.TAG_REGIONE + self.DATA_QUALITY_CHECK_TAG])
        self.original_df[cfg.TAG_PROVINCIA + "_" + GeoLevel.COMUNE] = self._clean_denomination(
            check_df[cfg.TAG_PROVINCIA + self.DATA_QUALITY_CHECK_TAG])
        self.original_df[cfg.TAG_COMUNE + "_" + GeoLevel.COMUNE] = self._clean_denomination(
            check_df[cfg.TAG_COMUNE + self.DATA_QUALITY_CHECK_TAG])

        code_column = get_tag_registry(CodeLevel.CODE, GeoLevel.COMUNE) + self.DATA_QUALITY_CHECK_TAG
        self._city_codes = check_df.get(code_column)
        self._second_check(GeoLevel.COMUNE, self._city_codes)

    def _check_coordinates(self):
        self._first_check(GeoLevel.COORDINATES)

        points = self.original_df
        if self._xy:
            import geopandas as gpd
            points = gpd.GeoDataFrame(points, geometry="geometry", crs="EPSG:4326")
        check_df = get_city_from_coordinates(points, suffix=self.DATA_QUALITY_CHECK_TAG,
                                             include_code=True)
        self._point_codes = check_df.get(cfg.TAG_CODICE_COMUNE + self.DATA_QUALITY_CHECK_TAG)
        self.original_df[cfg.TAG_REGIONE + "_" + GeoLevel.COORDINATES] = self._clean_denomination(
            check_df[cfg.TAG_REGIONE + self.DATA_QUALITY_CHECK_TAG])
        self.original_df[cfg.TAG_PROVINCIA + "_" + GeoLevel.COORDINATES] = self._clean_denomination(
            check_df[cfg.TAG_PROVINCIA + self.DATA_QUALITY_CHECK_TAG])
        self.original_df[cfg.TAG_COMUNE + "_" + GeoLevel.COORDINATES] = self._clean_denomination(
            check_df[cfg.TAG_COMUNE + self.DATA_QUALITY_CHECK_TAG])
        self.original_df[cfg.TAG_COORDINATES + "_" + GeoLevel.COORDINATES] = self.original_df[
            cfg.TAG_COMUNE + "_" + GeoLevel.COORDINATES].where(
            self.original_df[cfg.TAG_COMUNE + "_" + GeoLevel.COORDINATES].notnull()
        )

        self._second_check(GeoLevel.COORDINATES)

        # TODO try invert the coordinates

    def start_check(self, *, allow_external_services=False) -> None:
        """Check each geographic combination once and preserve positional row lineage."""
        if not isinstance(allow_external_services, bool):
            raise TypeError("allow_external_services must be a boolean")
        self._allow_external_services = allow_external_services
        if not self.detail_level and not self._postal and not self._extra:
            raise ValueError("Configure at least one geographic column first.")
        self._row_groups = None
        columns = list(dict.fromkeys(v[0] for v in self.detail_level.values()))
        columns.extend(self._extra.values())
        if len(columns) != len(set(columns)):
            raise ValueError("Use separate columns for names and codes")
        if cfg.TAG_CODICE_COMUNE in self._extra and self.detail_level.get(GeoLevel.COMUNE, (None, None))[1] == CodeLevel.CODE:
            raise ValueError("Configure the municipality code only once")
        self._city_codes = self._point_codes = self._declared_codes = None
        if self._postal:
            if self._postal[2] is not None and GeoLevel.COORDINATES not in self.detail_level:
                raise ValueError("Postal boundaries require coordinates")
            if self._postal[0] in columns:
                raise ValueError("Use a separate CAP column")
            columns.append(self._postal[0])
            if set(columns) & {
                    "cap_status", "cap_veto", "cap_check", "cap_point_status", "cap_zone_status", "cap_rejected_proposal"}:
                raise ValueError("Rename conflicting CAP input columns")
        extra_outputs = {self._extra_prefix(key) + suffix for key in self._extra
                         for suffix in ("_correction", "_check")}
        if set(columns) & extra_outputs:
            raise ValueError("Rename conflicting identifier columns")
        if set(columns) & {"check", "solved", "quality_status", "municipality_status", "municipality_candidate",
                           "istat_status", "cap_correction", "cap_code_status"}:
            raise ValueError("Rename conflicting quality output columns")
        frame = self._source[columns]
        # Positional group ids include missing values and do not depend on index uniqueness.
        groups = frame.groupby(columns, sort=False, dropna=False, observed=True).ngroup()
        ids = groups.to_numpy(dtype=np.intp)
        self.original_df = frame.iloc[np.flatnonzero(~groups.duplicated())].reset_index(drop=True).copy()
        if frame.empty:
            for key in self._extra:
                prefix = self._extra_prefix(key)
                self.original_df[prefix + "_check"] = False
                self.original_df[prefix + "_correction"] = None
            if self._postal:
                self.original_df["cap_correction"] = None
                self.original_df["cap_status"] = pd.Series(dtype=str)
                self.original_df["cap_check"] = self.original_df["cap_veto"] = False
            self.original_df["check"] = self.original_df["solved"] = False
            for key in ("quality_status", "municipality_status"):
                self.original_df[key] = pd.Series(dtype=str)
            self.original_df["municipality_candidate"] = pd.Series(dtype="Int64")
            self._counts = np.array([], dtype=np.int64)
            self._row_groups = ids
            return

        # Create a flag for italy positions
        if GeoLevel.COUNTRY in self.detail_level:
            self._check_country()

        if GeoLevel.REGIONE in self.detail_level:
            self._check_regione()
            if GeoLevel.COUNTRY in self.detail_level:
                self._check_two_level(GeoLevel.COUNTRY, GeoLevel.REGIONE)

        if GeoLevel.PROVINCIA in self.detail_level:
            self._check_provincia()
            if GeoLevel.COUNTRY in self.detail_level:
                self._check_two_level(GeoLevel.COUNTRY, GeoLevel.PROVINCIA)
            if GeoLevel.REGIONE in self.detail_level:
                self._check_two_level(GeoLevel.REGIONE, GeoLevel.PROVINCIA)

        if GeoLevel.COMUNE in self.detail_level:
            self._check_comune()
            if GeoLevel.COUNTRY in self.detail_level:
                self._check_two_level(GeoLevel.COUNTRY, GeoLevel.COMUNE)
            if GeoLevel.REGIONE in self.detail_level:
                self._check_two_level(GeoLevel.REGIONE, GeoLevel.COMUNE)
            if GeoLevel.PROVINCIA in self.detail_level:
                self._check_two_level(GeoLevel.PROVINCIA, GeoLevel.COMUNE)

        if GeoLevel.COORDINATES in self.detail_level:
            self._check_coordinates()
            if GeoLevel.COUNTRY in self.detail_level:
                self._check_two_level(GeoLevel.COUNTRY, GeoLevel.COORDINATES)
            if GeoLevel.REGIONE in self.detail_level:
                self._check_two_level(GeoLevel.REGIONE, GeoLevel.COORDINATES)
            if GeoLevel.PROVINCIA in self.detail_level:
                self._check_two_level(GeoLevel.PROVINCIA, GeoLevel.COORDINATES)
            if GeoLevel.COMUNE in self.detail_level:
                self._check_two_level(GeoLevel.COMUNE, GeoLevel.COORDINATES)

        from geo_ita.src._quality_evidence import reconcile, finish
        candidate, support, conflict = reconcile(self)
        if self._postal:
            from geo_ita.postal import apply_postal
            apply_postal(self.original_df, *self._postal, self._city_codes, self._point_codes,
                         cfg.TAG_COMUNE + self.CORRECTION_SUFFIX, candidate, support, conflict,
                         getattr(self, "_declared_codes", None))
        finish(self.original_df, columns)

        self._counts = np.bincount(ids, minlength=len(self.original_df))
        self._row_groups = ids
        log.info("Geographic quality summary: %s", self.get_summary())

    def _require_results(self):
        if self._row_groups is None:
            raise ValueError("Run start_check() first.")

    def get_summary(self):
        """Counts for source rows and distinct geographic combinations, including valid rows."""
        self._require_results()
        def counts(weights):
            total = int(weights.sum())
            issues = int(weights[self.original_df["check"].to_numpy(dtype=bool)].sum())
            proposed = int(weights[self.original_df["solved"].to_numpy(dtype=bool)].sum())
            return {"total": total, "valid": total - issues, "issues": issues,
                    "with_proposal": proposed, "unresolved": issues - proposed,
                    "issue_rate": issues / total if total else 0.0}
        return {"rows": counts(self._counts), "distinct": counts(np.ones_like(self._counts))}

    def get_results(self, distinct=False, *, all_rows=False) -> pd.DataFrame:
        """Return flagged rows by default or all rows for audit. Distinct results omit individual IDs and include counts."""
        self._require_results()
        flags = self.original_df["check"].to_numpy(dtype=bool)
        if all_rows:
            flags = np.ones_like(flags)
        if distinct:
            result = self.original_df.loc[flags].copy()
            if "affected_rows" in result:
                raise ValueError("Rename the input column affected_rows for distinct results.")
            result["affected_rows"] = self._counts[flags]
            return result
        # Expand only affected records, keeping repeated indices, input order and IDs.
        positions = np.flatnonzero(flags[self._row_groups])
        result = self.original_df.take(self._row_groups[positions]).copy()
        result.index = self._source.index.take(positions)
        if self.unique_key_column is not None:
            key = self.unique_key_column
            if key not in result:
                result.insert(0, key, self._source[key].array.take(positions))
        return result

    @validate
    def plot_result(
            self,
            background_color: str = "white",
            text_color: str = "black",
            title: str = "Geographical DataQuality",
            subtitle: str = None,
            save_in_path: Union[str, Path] = None,
            distinct: bool = False,
            add_map_background: bool = False
    ):
        self._prepare_plot_data(distinct)
        if self.plot_data.empty:
            log.info("No flagged records to plot.")
            return
        title += " (distinct combinations)" if distinct else " (source rows)"
        header = self._create_header(background_color, text_color, title, subtitle)
        text_input = self._create_text_key_copy()
        data_table, check_plot = self._create_data_table_and_check_plot(text_input)
        perc_plot = self._create_perc_plot()
        plot = column(perc_plot, row(data_table, check_plot))

        if GeoLevel.COORDINATES in self.detail_level:
            map_plot = self._create_map_plot(add_map_background)
            tabs = [TabPanel(child=plot, title="Details"), TabPanel(child=map_plot, title="Map")]
            plot = Tabs(tabs=tabs, tabs_location='left')

        plot = column(header, text_input, plot)
        self._save_plot(plot, save_in_path)

    def _prepare_plot_data(self, distinct=False):
        plot_data = self.get_results(distinct=distinct)
        self._plot_key = None if distinct else self.unique_key_column
        if plot_data.empty:
            self.plot_data = plot_data
            return

        # Filter only column needed
        check_col = [a for a in plot_data.columns if self.CHECK_SUFFIX in a]
        propose_col = [a for a in plot_data.columns if self.CORRECTION_SUFFIX in a]
        original_columns = [v[0] for v in self.detail_level.values()]
        cross_columns = [
            f"{get_tag_registry(CodeLevel.DENOMINATION, target)}_{source}"
            for target in self.detail_level for source in self.detail_level
            if f"{get_tag_registry(CodeLevel.DENOMINATION, target)}_{source}" in plot_data
        ]
        if self._postal:
            original_columns.append(self._postal[0])
            original_columns.extend(c for c in plot_data if c.startswith("cap_"))
        original_columns.extend(self._extra.values())
        original_columns.extend(["municipality_status", "quality_status"])
        if self._plot_key:
            original_columns.append(self._plot_key)
        if distinct:
            original_columns.append("affected_rows")
        columns = original_columns + check_col + propose_col + cross_columns + ["check", "solved"]
        plot_data = plot_data[list(dict.fromkeys(columns))].copy()

        plot_data["x"] = 0.5
        plot_data["y"] = range(plot_data.shape[0])[::-1]
        plot_data["y"] += 0.5
        plot_data["selected_color"] = "transparent"
        plot_data["selected_alpha"] = 1
        plot_data["check_color"] = np.select(
            [~plot_data["check"], plot_data["check"] & ~plot_data["solved"], plot_data["solved"]],
            [Check.OK.value, Check.WARNING.value, Check.SOLVED.value],
        )
        if self._plot_key is None:
            self._plot_key = "_row" if "index" in plot_data else "index"
            plot_data[self._plot_key] = list(map(str, plot_data.index))
        plot_data[self._plot_key] = plot_data[self._plot_key].astype(str)
        plot_data.reset_index(drop=True, inplace=True)

        plot_data[propose_col] = plot_data[propose_col].astype("string").fillna("").astype(str)
        if GeoLevel.COORDINATES in self.detail_level:
            coord_column = self.detail_level[GeoLevel.COORDINATES][0]
            # Create GeoDataframe
            if self._xy:
                import geopandas as gpd
                plot_data = gpd.GeoDataFrame(plot_data, geometry=coord_column, crs="EPSG:4326")
            else:
                plot_data = _create_geo_dataframe(plot_data, geo_tag=coord_column)
            plot_data["coordinates"] = plot_data[coord_column].apply(
                lambda p: f"{p.x:.6f}-{p.y:.6f}" if p else None)
            plot_data = plot_data.to_crs("EPSG:3857")
            plot_data["longitudine_marcator"], plot_data[
                "latitudine_marcator"] = plot_data.geometry.x, plot_data.geometry.y
            plot_data.drop(columns=["geometry"], inplace=True)
            plot_data = pd.DataFrame(plot_data)
            plot_data.rename(columns={"coordinates": coord_column}, inplace=True)
        self.plot_data = plot_data

    def _create_header(self, background_color, text_color, title, subtitle):
        height = 100 if subtitle else 50
        header = figure(x_range=(0, 1), y_range=(0, 1), width=1000, height=height, tools="")
        header.background_fill_color = background_color
        header.xgrid.grid_line_color = None
        header.ygrid.grid_line_color = None
        header.axis.visible = False
        header.toolbar.logo = None
        header.outline_line_color = None
        header.toolbar_location = None
        header.min_border_left = 0
        header.min_border_right = 0
        header.min_border_top = 0
        header.min_border_bottom = 0
        header.add_layout(
            Label(x=0.005, y=.8, text=title, text_font_style="bold", text_font_size="20pt", text_baseline="top",
                  text_color=text_color))
        if subtitle:
            header.add_layout(
                Label(x=0.005, y=.4, text=subtitle, text_font_size="12pt", text_baseline="top", text_color=text_color))
        return header

    def _create_text_key_copy(self):
        return TextInput(value="", title=self._plot_key + ": ", width=200)

    def _create_data_table_and_check_plot(self, text_input):
        columns = self._create_table_columns()
        self.height = (self.plot_data.shape[0] + 1) * 30
        self.n_rows = self.plot_data.shape[0]
        self.original_source = ColumnDataSource(self.plot_data)
        self.source = ColumnDataSource(self.plot_data)
        data_table = DataTable(source=self.source, columns=columns, fit_columns=True, selectable=True,
                               sortable=False, editable=True, index_position=None, row_height=30,
                               height=self.height, width=1000)
        self.source.selected.js_on_change(
            'indices',
            CustomJS(args=dict(source=self.source,
                               text=text_input), code="""
                var indices = cb_obj.indices;
                console.log(cb_obj)
                if (indices.length > 0){{
                    var current_value = text.value; 
                    var pos = cb_obj.indices[0];
                    console.log("Selected", pos) 
                    var data = source.data;

                    var selected_value = data["{key}"][pos];
                    if (current_value != selected_value){{
                        for (var i = 0; i < data["{key}"].length; i++) {{
                            data["selected_alpha"][i] = 0;
                        }}
                    }} else {{
                        for (var i = 0; i < data["{key}"].length; i++) {{
                            data["selected_alpha"][i] = 1;
                        }}
                    }}
                    if (current_value == "") {{
                        text.value = selected_value;
                        data["selected_color"][pos] = "yellow";
                        data["selected_alpha"][pos] = 1;
                    }} else {{
                        for (var i = 0; i < data["{key}"].length; i++) {{
                            data["selected_color"][i] = "transparent";
                        }}
                        if (current_value != selected_value) {{
                            text.value = selected_value;
                            data["selected_color"][pos] = "yellow";
                            data["selected_alpha"][pos] = 1;
                        }} else {{
                            text.value = "";
                        }}
                    }}
                    source.change.emit();
                }}
                console.log("Ended")
                cb_obj.indices = [];
            """.format(key=self._plot_key))
        )
        check_plot = self._create_check_plot()
        return data_table, check_plot

    def _create_table_columns(self):
        columns = [TableColumn(field=self._plot_key, title=self._plot_key,
                               formatter=HTMLTemplateFormatter(template=self._get_template()))]
        if "affected_rows" in self.plot_data:
            columns.append(TableColumn(field="affected_rows", title="Affected rows"))
        for level, v in self.detail_level.items():
            tag = get_tag_registry(CodeLevel.DENOMINATION, level)
            # if level != GeoLevel.COORDINATES:
            self._create_html_column(tag, v[0])
            columns.append(TableColumn(field=v[0] + "_html", title=v[0],
                                       formatter=HTMLTemplateFormatter(template=self._get_template(level, tag))))
            # else:
            #    columns.append(TableColumn(field=v[0], title=v[0],
            #                               formatter=HTMLTemplateFormatter(template=self._get_template(level, tag))))
        if self._postal:
            for field in (self._postal[0], "cap_status", "cap_point_status", "cap_code_status",
                          "cap_zone_status", "cap_correction", "cap_rejected_proposal"):
                if field in self.plot_data:
                    columns.append(TableColumn(field=field, title=field))
        for label, field in self._extra.items():
            prefix = self._extra_prefix(label)
            for name in (field, prefix + "_check", prefix + "_correction"):
                columns.append(TableColumn(field=name, title=name))
        columns.append(TableColumn(field="quality_status", title="Quality"))
        return columns

    @staticmethod
    def _extra_prefix(label):
        return {cfg.TAG_CODICE_COMUNE: "istat", cfg.TAG_CODICE_PROVINCIA: "province_code",
                cfg.TAG_CODICE_REGIONE: "region_code", cfg.TAG_SIGLA: "province_abbr"}[label]

    def _create_html_column(self, column, original_column):
        pos = self.plot_data[column + self.CORRECTION_SUFFIX] != ""
        original = self.plot_data[original_column].astype("string").fillna("NaN").astype(str)
        self.plot_data[original_column + "_html"] = np.where(pos,
                                                             original + "||" + self.plot_data[
                                                                 column + self.CORRECTION_SUFFIX],
                                                             " ||" + original)
        self.plot_data[original_column + "_html"] = self.plot_data[original_column + "_html"] + "||" + original + "||" + \
                                                    self.plot_data[
                                                        column + self.CORRECTION_SUFFIX]

        def add_html_detail(self, level):
            tag = f"{column}_{level}"
            if tag in self.plot_data.columns:
                self.plot_data[original_column + "_html"] = self.plot_data[original_column + "_html"] + "||" + \
                                                            self.plot_data[tag].astype("string").fillna("-").astype(str)

        for level in self.detail_level.keys():
            add_html_detail(self, level)
        return

    def _get_template(self, level=None, column=None):
        if column:
            return f"""
        <div style="background:<%=
            (function colorfromint(){{
                if({column + self.CHECK_SUFFIX}){{
                    if({column + self.CORRECTION_SUFFIX} != ""){{
                        return("orange")
                        }} else {{
                        return("red")
                    }}
                }}
            }}()) %>;
            color: black">
        <span href="#" data-toggle="tooltip" title="Original: <%= value.split('||')[2] %>\nSuggestion: <%= value.split('||')[3] %>{self._get_additional_tooltip(level)}">
            <strike><%=  value.split("||")[0] %></strike> <%= value.split("||")[1] %>
        </span>
        </div>
        """
        return """
        <div style="background:<%= selected_color %>; color: black">
        <%= value %>
        </div>
        """

    def _get_additional_tooltip(self, level):
        additional_tooltip = ""
        i = 4
        for level2 in [GeoLevel.COUNTRY, GeoLevel.REGIONE, GeoLevel.PROVINCIA, GeoLevel.COMUNE]:
            if (level2 in self.detail_level) & (level2 <= level):
                additional_tooltip += f"\n{str(level).capitalize()} found from {self.detail_level[level2][0]}: <%= value.split('||')[{i}] %>"
                i += 1
        return additional_tooltip

    def _create_check_plot(self):
        check_plot = figure(height=self.height, width=250, x_range=(0, 1), y_range=(0, self.n_rows),
                            x_axis_location="above", tools='')
        check_plot.xgrid.grid_line_color = None
        check_plot.ygrid.grid_line_color = None
        check_plot.yaxis.visible = False
        check_plot.grid.visible = False
        check_plot.toolbar.logo = None
        check_plot.outline_line_color = None
        check_plot.xaxis.major_label_text_font_size = '10pt'
        check_plot.xaxis.ticker = [0.5]
        check_plot.xaxis.major_label_overrides = {0.5: "Check"}
        color_mapper = CategoricalColorMapper(
            factors=[Check.OK.value, Check.WARNING.value, Check.SOLVED.value],
            palette=["green", "red", "orange"])
        check_plot.scatter(x="x", y="y", size=9, line_width=0.5,
                          color={'field': 'check_color', 'transform': color_mapper}, source=self.source,
                          )
        legend_data = {
            'category': [Check.OK.value, Check.WARNING.value, Check.SOLVED.value],
            'color': ["green", "red", "orange"],
            'alpha': [1, 1, 1],
            'x': [1, 2, 3],
            'y': [-1, -1, -1],
        }
        legend_source = ColumnDataSource(legend_data)

        legend_renderers = check_plot.scatter(
            x='x', y='y', source=legend_source,
            size=10, color='color', alpha='alpha',
        )

        # Creazione degli elementi della legenda
        legend = Legend(items=[
            LegendItem(label=dict(field="category"), renderers=[legend_renderers])
        ])
        check_plot.add_layout(legend, 'right')
        return check_plot

    def _create_perc_plot(self, ):
        perc_data, legend_data = self._prepare_perc_and_legend_data()
        perc_plot = figure(height=50, width=1000, x_range=(0, len(self.detail_level) + len(self._extra) + int(bool(self._postal))), y_range=(0, 1), tools='tap')
        perc_plot.title.text_font_size = '16pt'
        perc_plot.xgrid.grid_line_color = None
        perc_plot.ygrid.grid_line_color = None
        perc_plot.yaxis.visible = False
        perc_plot.xaxis.visible = False
        perc_plot.grid.visible = False
        perc_plot.toolbar.logo = None
        perc_plot.outline_line_color = None
        perc_plot.xaxis.major_tick_line_color = None
        perc_plot.xaxis.minor_tick_line_color = None
        perc_plot.xaxis.major_label_text_font_size = '0pt'
        perc_plot.toolbar_location = None
        legend_data = ColumnDataSource(
            dict(x=legend_data[:, 0].astype(float), y=legend_data[:, 1].astype(float), color=legend_data[:, 2],
                 column=legend_data[:, 3], alpha=np.ones(legend_data.shape[0]) * 0.5))
        legend_data.selected.js_on_change(
            'indices',
            CustomJS(args=dict(source=self.source,
                               original_source=self.original_source,
                               legend_source=legend_data), code=f"""
            var indices = cb_obj.indices;
            if (indices.length > 0){{
                var df_legend = legend_source.data;
                var pos = cb_obj.indices[0];
                console.log("Selected", pos) 
                var data = source.data;
                var column_selected = df_legend["column"][pos];
                var color_selected = df_legend["y"][pos];
                var previous_selected = (df_legend["alpha"][pos] == 1);
                console.log("Previous selected", previous_selected) 
                var df0 = original_source.data;
                var df = source.data;
                if (previous_selected){{
                    df_legend["alpha"][pos] = 0.5
                    for (var key in df0) {{
                        df[key] = [];
                        for (var i = 0; i < df0[key].length; ++i) {{
                            df[key].push(df0[key][i]);
                        }}
                    }}
                }} else {{
                    df_legend["alpha"][pos] = 1
                    for (var key in df0) {{
                        var y_val = df0[key].length + 0.5
                        df[key] = [];
                        for (i = 0; i < df0[key].length;i++){{
                            if (column_selected.includes("coordinates") || column_selected === "cap_check") {{
                                if (df0[column_selected][i]){{
                                    if (key == "y"){{
                                        y_val = y_val - 1
                                        df[key].push(y_val);
                                    }} else {{
                                        df[key].push(df0[key][i]); 
                                    }}
                                }}
                            }} else if (df0[column_selected][i] & (color_selected>0.5) & 
                            (df0[column_selected.replace("{self.CHECK_SUFFIX}", "{self.CORRECTION_SUFFIX}")][i]=="")) {{
                                if (key == "y"){{
                                    y_val = y_val - 1
                                    df[key].push(y_val);
                                }} else {{
                                    df[key].push(df0[key][i]); 
                                }}
                            }} else if (df0[column_selected][i] & (color_selected<=0.5) & 
                            (df0[column_selected.replace("{self.CHECK_SUFFIX}", "{self.CORRECTION_SUFFIX}")][i]!="")) {{
                                if (key == "y"){{
                                    y_val = y_val - 1
                                    df[key].push(y_val);
                                }} else {{
                                    df[key].push(df0[key][i]); 
                                }}
                            }}
                        }}
                    }}
                }}
                source.change.emit();
                legend_source.change.emit();
            }}
            console.log("Ended")
            cb_obj.indices = [];
            """))
        perc_plot.scatter(x="x", y="y", size=9, line_width=0.5, fill_color={"field": "color",
                                                                           "transform": CategoricalColorMapper(
                                                                               factors=[Check.WARNING.value,
                                                                                        Check.SOLVED.value],
                                                                               palette=["red", "orange"])},
                         fill_alpha="alpha", source=legend_data)
        perc_data = ColumnDataSource(
            dict(x=perc_data[:, 0].astype(float), y=perc_data[:, 1].astype(float), perc=perc_data[:, 2]))
        perc_plot.add_layout(
            LabelSet(x="x", y="y", text="perc", source=perc_data, text_align="right", y_offset=0, text_font_size="12px",
                     text_baseline="middle"))
        return perc_plot

    def _prepare_perc_and_legend_data(self):
        perc_data = []
        legend_data = []
        i = 0
        for level, v in self.detail_level.items():
            tag = get_tag_registry(CodeLevel.DENOMINATION, level)
            check_pos = self.plot_data[tag + self.CHECK_SUFFIX]
            if level != GeoLevel.COORDINATES:
                check_pos = check_pos & (self.plot_data[tag + self.CORRECTION_SUFFIX] == "")
            n_check = check_pos.sum()
            perc_data.append(
                [i + 0.8, 0.75, "{} ({}%)".format(n_check, int(round(n_check / self.plot_data.shape[0] * 100, 0)))])
            legend_data.append([i + 0.9, 0.75, Check.WARNING.value, tag + self.CHECK_SUFFIX])
            if level != GeoLevel.COORDINATES:
                n_propose = (self.plot_data[tag + self.CORRECTION_SUFFIX] != "").sum()
                perc_data.append(
                    [i + 0.8, 0.25,
                     "{} ({}%)".format(n_propose, int(round(n_propose / self.plot_data.shape[0] * 100, 0)))])
                legend_data.append([i + 0.9, 0.25, Check.SOLVED.value, tag + self.CHECK_SUFFIX])
            i += 1
        for key in self._extra:
            prefix = self._extra_prefix(key)
            for color, height, suffix in [(Check.WARNING, 0.75, "_check"), (Check.SOLVED, 0.25, "_correction")]:
                has = self.plot_data[prefix + "_correction"].ne("")
                n = int((self.plot_data[prefix + "_check"] & (~has if suffix == "_check" else has)).sum())
                perc_data.append([i + 0.8, height, f"{prefix} {n}"])
                legend_data.append([i + 0.9, height, color.value, prefix + "_check"])
            i += 1
        if self._postal:
            n = int(self.plot_data["cap_check"].sum())
            perc_data.append([i + 0.8, 0.75, f"CAP {n} ({n / len(self.plot_data):.0%})"])
            legend_data.append([i + 0.9, 0.75, Check.WARNING.value, "cap_check"])
        return np.array(perc_data), np.array(legend_data)

    def _create_map_plot(self, add_map_background=False):
        margins, shape = _get_margins(crs=cfg.OPENSTREETMAP_CRS)

        map_plot = figure(x_range=(margins[0][0], margins[0][1]),
                          y_range=(margins[1][0], margins[1][1]),
                          x_axis_type="mercator", y_axis_type="mercator", width=1250, tools='pan,tap,wheel_zoom')
        add_background(map_plot, shape, add_map_background)
        map_plot.xgrid.grid_line_color = None
        map_plot.ygrid.grid_line_color = None
        map_plot.yaxis.visible = False
        map_plot.grid.visible = False
        map_plot.toolbar.logo = None
        map_plot.outline_line_color = None
        map_plot.xaxis.major_tick_line_color = None
        map_plot.xaxis.minor_tick_line_color = None
        map_plot.xaxis.major_label_text_font_size = '0pt'
        map_plot.toolbar_location = None
        color_mapper = CategoricalColorMapper(
            factors=[Check.OK.value, Check.WARNING.value, Check.SOLVED.value],
            palette=["green", "red", "orange"])
        plot1 = map_plot.scatter(x="longitudine_marcator", y="latitudine_marcator", size=7, fill_alpha="selected_alpha",
                                line_color="gray", line_width=0.5, source=self.source, legend_field="check_color",
                                color={'field': 'check_color', 'transform': color_mapper})
        tooltips = [(self._plot_key, "@" + self._plot_key)]
        if GeoLevel.COUNTRY in self.detail_level:
            tooltips.append(("Nazione", "@" + self.detail_level[GeoLevel.COUNTRY][0]))
        if GeoLevel.REGIONE in self.detail_level:
            tooltips.append(("Regione", "@" + self.detail_level[GeoLevel.REGIONE][0]))
        if GeoLevel.PROVINCIA in self.detail_level:
            tooltips.append(("Provincia", "@" + self.detail_level[GeoLevel.PROVINCIA][0]))
        if GeoLevel.COMUNE in self.detail_level:
            tooltips.append(("Comune", "@" + self.detail_level[GeoLevel.COMUNE][0]))
        tooltips.append(("Coordinates", "@" + self.detail_level[GeoLevel.COORDINATES][0]))
        map_plot.add_tools(HoverTool(renderers=[plot1], tooltips=tooltips))
        map_plot.toolbar.active_scroll = map_plot.select_one(WheelZoomTool)
        return map_plot

    def _save_plot(self, plot, save_in_path):
        if save_in_path:
            output_file(save_in_path, mode='inline')
            save(plot)
        else:
            temp_path = os.path.join(os.path.expanduser("~"), "temp_plot.html")
            output_file(temp_path, mode='inline')
            save(plot)
            os.startfile(temp_path)
