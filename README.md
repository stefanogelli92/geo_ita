# geo_ita

[![PyPI version](https://img.shields.io/pypi/v/geo-ita)](https://pypi.org/project/geo-ita/)
[![Python versions](https://img.shields.io/pypi/pyversions/geo-ita)](https://pypi.org/project/geo-ita/)
[![Offline tests](https://github.com/stefanogelli92/geo_ita/actions/workflows/geo-ita-offline.yml/badge.svg?branch=dev)](https://github.com/stefanogelli92/geo_ita/actions/workflows/geo-ita-offline.yml)
[![Code license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

**geo_ita is a Python library for geographic analysis in Italy.** It connects
your records to Italian administrative areas so you can combine datasets,
compare territories and visualise your results. You can work across Italy or
focus on a single region, province or group of municipalities.

The library has three main parts. You can use them independently or carry the
same table from one step to the next.

| Section | What it provides | Python modules |
|---|---|---|
| [1. Public data for Italy](#public-data-for-italy) | Administrative codes, names, boundaries, area, population, postal codes and historical references | `geo_ita.data`, `geo_ita.postal` |
| [2. Geographic enrichment and analysis](#geographic-enrichment-and-analysis) | Match places, add geographic attributes, work with coordinates, group nearby points and check records | `geo_ita.batch`, `geo_ita.data_enrichment` |
| [3. Maps and visualisation](#maps-and-visualisation) | Static and interactive maps of your own measures by area or point | `geo_ita.plot` |

If you already have a measure by region, go straight to [mapping a table](#map-an-existing-table).
If you have one row per customer, transaction or site, [enrichment](#attach-geographic-information)
helps you identify the area each row belongs to.

### Installation

Use Python 3.11 or 3.12. Run this in a terminal such as PowerShell.

```bash
python -m pip install geo-ita
```

The examples use pandas. For Polars support in the batch functions, install
`python -m pip install "geo-ita[polars]"`. The examples were run with **0.3.0rc3**
and the January 2026 ISTAT reference. Features marked **0.3.0rc3** require
the candidate wheel or its sources. Local data updates may change the output.

## Public data for Italy

The administrative registry describes Italy at three levels. Each table has
one row per territory, an ISTAT identifier, its official name, population,
area in square kilometres and a polygon boundary. Municipality rows also
include the parent province, its abbreviation, the region and geographic area.

| Function | Unit of observation | Key for joining your data |
|---|---|---|
| `get_df_comuni()` | Municipality | `codice_comune` |
| `get_df_province()` | Province or equivalent area | `codice_provincia` |
| `get_df_regioni()` | Region | `codice_regione` |

### Reference sources

| Source | Information | Availability |
|---|---|---|
| ISTAT | Administrative registry, boundaries, population and administrative changes | Included in the wheel |
| ANPR | Historical municipality identifiers and names | Historical extract included |
| Garda Informatica | Italian postal codes (CAP) and their municipality associations | Included, with a separate update command |
| OpenStreetMap | Localities and place names that may appear in a municipality field | Optional local index, [setup guide](docs/localities.md) |
| HDX | Population grid for estimates within a radius | Separate download, [method and limits](docs/distance-benchmark.md) |

The installed package prepares the bundled files locally on first use.
A municipality population is a total for the whole administrative area.
A grid supports a different question, such as how many people live within
two kilometres of a site.

### Inspect the active reference

The three numbers below are counts of municipalities, provinces and regions, in that order.

```python
from geo_ita.data import get_df_comuni, get_df_province, get_df_regioni

print(len(get_df_comuni()), len(get_df_province()), len(get_df_regioni()))
```

```text
7896 110 20
```

### Select one province

Filter on `sigla`, the province abbreviation. The example uses PO for Prato.
The last two columns contain residents and area in km². The full table also
includes `geometry`, which you can use later to draw a map.

```python
from geo_ita.data import get_df_comuni

towns = get_df_comuni()
local = towns.loc[towns["sigla"] == "PO"]
cols = ["codice_comune", "denominazione_comune", "popolazione", "superficie_km2"]
print(local[cols].sort_values("codice_comune").round(1).to_string(index=False))
```

```text
 codice_comune denominazione_comune  popolazione  superficie_km2
        100001           Cantagallo       3091.0            95.6
        100002           Carmignano      14456.0            38.4
        100003           Montemurlo      19115.0            30.7
        100004      Poggio a Caiano       9870.0             6.0
        100005                Prato     196861.0            97.6
        100006               Vaiano       9961.0            34.0
        100007               Vernio       6208.0            63.4
```

Use `get_df_province()` or `get_df_regioni()` for totals at those levels.
To display a municipality identifier with its six digits, including leading
zeros, use `towns["codice_comune"].astype(str).str.zfill(6)`.

## Geographic enrichment and analysis

This part of the library links your rows to the reference tables. Choose the
operation according to the information you have. The output remains a table
that you can analyse, export or pass to a plotting function.

| Operation | Function | Result |
|---|---|---|
| Match a municipality by name or code | `enrich` | Adds administrative names, codes, population and area to each input row |
| Review historical names, localities and approximate matches in stages | `AddGeographicalInfo` | Candidate matches and diagnostics |
| Assign coordinates to an administrative area | `get_city_from_coordinates` | Municipality, province and region from the boundary containing a point |
| Find clusters of points in one table | `aggregate_point_by_distance` | A group identifier for each usable point |
| Estimate residents around each point | `get_population_nearby` | Population inside the selected radius using the optional grid |
| Check agreement between fields | `check_quality` or `GeoDataQuality` | Flags and proposed corrections, with the original input available for review |

### Attach geographic information

A retailer receives monthly order counts by customer municipality from several
shops. Two reports cover Prato. The numbers are illustrative. The geographic
attributes come from the registry in section 1.

```python
import pandas as pd
from geo_ita.batch import enrich

reports = pd.DataFrame({
    "town": ["Prato", "Prato", "Montemurlo", "Carmignano", "Vaiano", "Vernio"],
    "province": ["PO"] * 6,
    "orders": [720, 480, 250, 130, 180, 0],
})
data = enrich(reports, comune="town", provincia="province", diagnostics=True)
cols = ["town", "orders", "codice_comune", "denominazione_regione", "match_status"]
print(data[cols].to_string(index=False))
```

```text
      town  orders  codice_comune denominazione_regione match_status
     Prato     720         100005               Toscana      matched
     Prato     480         100005               Toscana      matched
Montemurlo     250         100003               Toscana      matched
Carmignano     130         100002               Toscana      matched
    Vaiano     180         100006               Toscana      matched
    Vernio       0         100007               Toscana      matched
```

The values `"town"` and `"province"` are the column names in the input.
Replace the sample table with `reports = pd.read_csv("orders.csv")` and use
your own column names. Province is optional and helps distinguish namesakes.
The batch functions accept pandas and Polars and preserve row order and duplicates.

The two reports for Prato have the same municipality identifier. You can
join them to another system using that identifier. To inspect unsuccessful
matches, filter on `data["codice_comune"].isna()` before grouping.

### Compare territories

Continue with `data` from the previous block. Sum the orders for each municipality,
then attach those totals to the full list of municipalities in the province.
This uses each town's population once, even if several shops reported orders there.

```python
from geo_ita.data import get_df_comuni

totals = data.groupby("codice_comune", as_index=False)["orders"].sum()
towns = get_df_comuni()
province = towns.loc[towns["sigla"] == "PO"]
areas = province.merge(totals, on="codice_comune", how="left")
areas["rate"] = 1000 * areas["orders"] / areas["popolazione"]

ranking = areas.sort_values("rate", ascending=False)
print(ranking[["denominazione_comune", "orders", "rate"]].round(1).to_string(index=False))
```

```text
denominazione_comune  orders  rate
              Vaiano   180.0  18.1
          Montemurlo   250.0  13.1
          Carmignano   130.0   9.0
               Prato  1200.0   6.1
              Vernio     0.0   0.0
          Cantagallo     NaN   NaN
     Poggio a Caiano     NaN   NaN
```

Prato has the most orders. Vaiano leads in orders per 1,000 residents.
The two measures answer different questions about delivery volume and demand
relative to population. A repeat buyer can place several orders, so the rate
does not measure the percentage of residents who bought something.

Vernio reported zero orders. Cantagallo and Poggio a Caiano submitted no report.
The left join preserves that distinction. Section 3 maps both columns.

### Locate and group points

The spatial functions also work independently of place names. This example
assigns four sample service sites to municipalities and groups sites within
100 metres of each other. Supply longitude and latitude in WGS84 decimal degrees.

```python
import pandas as pd
from geo_ita.data_enrichment import get_city_from_coordinates, aggregate_point_by_distance

sites = pd.DataFrame({
    "site": ["A", "B", "C", "D"],
    "lon": [11.0970, 11.0975, 11.037, 11.124],
    "lat": [43.8810, 43.8811, 43.926, 43.966],
})
located = get_city_from_coordinates(sites, longitude_column="lon", latitude_column="lat")
groups = aggregate_point_by_distance(located, 100, longitude_column="lon", latitude_column="lat")
print(groups[["site", "denominazione_comune", "aggregation_code"]].to_string(index=False))
```

```text
site denominazione_comune  aggregation_code
   A                Prato                 0
   B                Prato                 0
   C           Montemurlo                 1
   D               Vaiano                 2
```

A and B share a group. C and D are separate. A chain of neighbouring points
can place its endpoints in the same group even if they are more than 100 metres
apart. The threshold measures geographic distance. It cannot estimate travel time.

For a population estimate around each site, `get_population_nearby` uses a
radius in metres and the HDX grid. Overlapping circles can count the same
residents twice if you add the results. See [distance calculations](docs/distance-benchmark.md).

### Check consistency

A postal code can support a spelling correction or reveal a conflict. The
first row below is already valid. The other two contain the same typo.

```python
import pandas as pd
from geo_ita.batch import check_quality

addresses = pd.DataFrame({"town": ["Prato", "Pratoo", "Pratoo"],
                          "zip": ["59100", "59100", "20121"]})
audit = check_quality(addresses, comune="town", cap="zip")
cols = ["town", "zip", "cap_status", "check", "solved"]
print(audit[cols].to_string(index=False))
```

```text
  town   zip cap_status  check  solved
 Prato 59100 compatible  False   False
Pratoo 59100 compatible   True    True
Pratoo 20121   conflict   True   False
```

Read `check` first. The first row needs no correction. The second has a
proposal for Prato. The third stays open because 20121 conflicts with Prato.
Read postal codes as strings to preserve leading zeros.

In **0.3.0rc3**, configured coordinates are required on every row. An unknown
postal reference by itself does not establish an error. For detailed rules see
[joint checks](docs/joint-quality.md), [historical codes](docs/administrative-history.md)
and [postal checks](docs/postal-batch.md).

## Maps and visualisation

A map combines a location with a measure from your table. The measure can be
orders, annual electricity consumption, average waiting time or another indicator.
Choose the geographic level, decide how to aggregate observations, then choose
how to display them. The plotting functions use pandas tables.

| What you want to show | Input | Function |
|---|---|---|
| An indicator across administrative areas | A name or ISTAT code plus a value | `plot_choropleth_map_comunale`, `plot_choropleth_map_provinciale`, `plot_choropleth_map_regionale` |
| Two or more indicators on a browser map | An area identifier and several columns | The same three functions with the `_interactive` suffix |
| Individual locations | Coordinate columns or point geometry | `plot_point_map`, `plot_point_map_interactive` |
| A numeric column on existing boundaries, with control over layout | A table with polygon geometry | `plot_map` (**0.3.0rc3**) |

### Map an existing table

This standalone example starts with one row per region. The four regions
are the reporting territory, so the map is restricted to that list.
For your own data change the column names, reporting area and title.

```python
import pandas as pd
from geo_ita.plot import plot_choropleth_map_regionale

sales = pd.DataFrame({
    "region": ["Toscana", "Umbria", "Marche", "Lazio"],
    "orders": [3200, 1100, 1800, 5100],
})
plot_choropleth_map_regionale(
    sales, "region", "orders", filter_regione=sales["region"].tolist(),
    title="Orders by region", fig_size=(6, 5), facecolor=False,
    print_labels=False, save_path="regional.png", dpi=150,
)
```

<img src="docs/assets/guide-regional.png" width="460" alt="Orders across Tuscany, Umbria, Marche and Lazio. Lazio has the most orders.">

The image is saved as `regional.png`. Because the colour scale represents
total orders, larger markets may dominate. To compare relative performance,
calculate a rate first. The next example does this with returns.

### Switch indicators in a browser

Pass a dictionary of data columns and display labels. The HTML file includes
the map, a table and an indicator selector. The return percentage divides
the number of returned orders by total orders for each region.

```python
import pandas as pd
from geo_ita.plot import plot_choropleth_map_regionale_interactive

sales = pd.DataFrame({
    "region": ["Toscana", "Umbria", "Marche", "Lazio"],
    "orders": [3200, 1100, 1800, 5100],
    "returns": [96, 55, 36, 102],
})
sales["return_pct"] = 100 * sales["returns"] / sales["orders"]
plot_choropleth_map_regionale_interactive(
    sales, "region", {"orders": "Orders", "return_pct": "Returns (%)"},
    filter_regione=sales["region"].tolist(), title="Central Italy",
    fig_size=(510, 480), save_path="sales.html", show_plot=False,
)
```

Open `sales.html` in a browser. The initial view shows order counts.

<img src="docs/assets/guide-sales.png" width="820" alt="Interactive orders map with region table and selector.">

Choose **Returns (%)**. Umbria has the highest share of returns (5%) even
though it has the fewest orders. Lazio has the most orders and a 2% return rate.

<img src="docs/assets/guide-sales2.png" width="820" alt="The selector now shows returns as a percentage. Umbria is highest.">

### Compare measures side by side

**0.3.0rc3** · Reuse `areas` from [Compare territories](#compare-territories).
The plots share boundaries. Each legend has a different unit and scale.
For the same measure across two periods, use a common scale instead.

```python
import matplotlib.pyplot as plt
from geo_ita.plot import plot_map

fig, axes = plt.subplots(1, 2, figsize=(10, 6), layout="constrained")
plot_map(areas, "orders", ax=axes[0], title="Order volume",
         legend_label="Orders", show_plot=False)
plot_map(areas, "rate", ax=axes[1], title="Order frequency",
         legend_label="Orders per 1,000 residents", cmap="YlGn", show_plot=False)
fig.savefig("orders.png", dpi=150)
plt.show()
```

<img src="docs/assets/guide-orders.png" width="820" alt="Municipal order totals and rates in the province of Prato, with missing reports in grey.">

The grey areas have no report. A recorded zero stays on the colour scale.
The older choropleth functions fill absent numeric values with zero by default.
Use a full boundary table and `plot_map` when zero and missing have different meanings.

### Plot individual locations

Reuse `sites` from [Locate and group points](#locate-and-group-points).
The filter limits the map to the province of Prato.

```python
from geo_ita.plot import plot_point_map

plot_point_map(sites, longitude_column="lon", latitude_column="lat",
               filter_provincia="Prato", marker_size=45, color="teal",
               title="Service sites", save_path="facilities.png", dpi=150)
```

<img src="docs/assets/guide-facilities.png" width="230" alt="Service sites in Prato, Montemurlo and Vaiano.">

The four sites appear as three visible positions at this scale. Sites A and B
are close enough for their markers to overlap. For inspection at street scale,
use the interactive point map and zoom in. For display settings and aggregation
rules see the [map reference](docs/maps.md).

---

### Further reading

[Public API](docs/api.md) · [Data updates](docs/istat-update.md) ·
[Offline use](docs/quality-offline.md) · [Performance](docs/matching-performance.md) ·
[Pharmacy case study](docs/joint-quality.md#reproduce-the-pharmacy-case-study) ·
[Development and tests](docs/testing.md)

### Data provenance and limitations

Administrative boundaries, registry information and demographics are derived from ISTAT.
High-resolution population estimates use the dataset described by
[Humanitarian Data Exchange](https://data.humdata.org/dataset/italy-high-resolution-population-density-maps-demographic-estimates).
Data vintage depends on the local files and update history; the library does not guarantee
that a local snapshot reflects current administrative boundaries or population.

Matching suggestions require review. Population estimates are not census counts.
External geocoding is subject to coverage, rate limits and provider availability.

### License

The software is distributed under the [MIT License](LICENSE).
The packaged ISTAT data and the Ministry of the Interior's ANPR historical
municipality data are attributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The Garda Informatica CAP table is distributed under MIT.
See [sources and transformations](docs/DATA_SOURCES.txt).
