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
| [2. Geographic enrichment and analysis](#geographic-enrichment-and-analysis) | Match places, add geographic attributes, work with coordinates, measure network coverage, group points and check records | `geo_ita.batch`, `geo_ita.data_enrichment`, `geo_ita.spatial` |
| [3. Maps and visualisation](#maps-and-visualisation) | Static and interactive maps of your own measures by area or point | `geo_ita.plot` |

If you already have a measure by region, go straight to [mapping a table](#map-an-existing-table).
If you have one row per customer, transaction or site, [enrichment](#attach-geographic-information)
helps you identify the area each row belongs to.

### Installation

Use Python 3.11 or 3.12. For the stable release run this in a terminal such as PowerShell.

```bash
python -m pip install geo-ita
```

The examples use pandas. The optional population example also needs a local HDX file. For Polars support in the batch functions, install
`python -m pip install "geo-ita[polars]"`. The map examples below use **0.4.0rc6** and the January 2026 ISTAT reference.
For a local installation of this candidate, open the directory containing the wheel
and run `python -m pip install ./geo_ita-0.4.0rc6-py3-none-any.whl`.
Local data updates may change the output.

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

### Find the largest municipalities

Rank municipalities by resident population. The column `sigla` identifies the province.
The last two columns contain residents and area in km². The full table also
includes `geometry`, which you can use later to draw a map.

```python
from geo_ita.data import get_df_comuni

towns = get_df_comuni()
cols = ["codice_comune", "denominazione_comune", "sigla", "popolazione", "superficie_km2"]
print(towns.nlargest(5, "popolazione")[cols].round(1).to_string(index=False))
```

```text
 codice_comune denominazione_comune sigla  popolazione  superficie_km2
         58091                 Roma    RM    2749047.0          1288.2
         15146               Milano    MI    1361193.0           181.8
         63049               Napoli    NA     906298.0           119.2
          1272               Torino    TO     853762.0           130.0
         82053              Palermo    PA     627970.0           160.7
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
| Compare two point tables | `nearest`, `within_distance`, `aggregate_nearby` | Ranked matches, radius searches and summaries |
| Find clusters of points in one table | `aggregate_point_by_distance` | A group identifier for each usable point |
| Measure coverage without double counting | `coverage` | Area, residents or weighted target records within reach of at least one facility |
| Estimate residents around each point | `get_population_nearby` | Population inside the selected radius using the optional grid |
| Check agreement between fields | `check_quality` or `GeoDataQuality` | Flags and proposed corrections, with the original input available for review |

### Attach geographic information

A logistics operator records monthly dispatches at eight Italian hubs. Each
row describes a hub and its outbound volume. The counts are fictional. The geographic
attributes come from the registry in section 1.

```python
import pandas as pd
from geo_ita.batch import enrich

reports = pd.DataFrame({
    "hub": ["Torino", "Milano", "Verona", "Bologna", "Roma", "Napoli", "Bari", "Palermo"],
    "province": ["TO", "MI", "VR", "BO", "RM", "NA", "BA", "PA"],
    "deliveries": [4800, 6800, 3700, 5800, 7200, 3500, 2800, 2100],
})
data = enrich(reports, comune="hub", provincia="province", diagnostics=True)
cols = ["hub", "deliveries", "codice_comune", "denominazione_regione", "match_status"]
print(data[cols].to_string(index=False))
```

```text
    hub  deliveries  codice_comune denominazione_regione match_status
 Torino        4800           1272              Piemonte      matched
 Milano        6800          15146             Lombardia      matched
 Verona        3700          23091                Veneto      matched
Bologna        5800          37006        Emilia-Romagna      matched
   Roma        7200          58091                 Lazio      matched
 Napoli        3500          63049              Campania      matched
   Bari        2800          72006                Puglia      matched
Palermo        2100          82053               Sicilia      matched
```

The values `"hub"` and `"province"` are the column names in the input.
Replace the sample table with `reports = pd.read_csv("dispatches.csv")` and use
your own column names. Province is optional and helps distinguish namesakes.
The batch functions accept pandas and Polars and preserve row order and duplicates.

Use the ISTAT identifier to join records from different systems. To inspect unsuccessful
matches, filter on `data["codice_comune"].isna()` before grouping.

### Compare territories

Continue with `data` from the previous block. Sum dispatches by the region of origin,
then join to the full regional registry. This uses the population of each region
once, including when several hubs operate in the same region.

```python
from geo_ita.data import get_df_regioni

totals = data.groupby("codice_regione", as_index=False)["deliveries"].sum()
areas = get_df_regioni().merge(totals, on="codice_regione", how="left")
areas["rate"] = 100000 * areas["deliveries"] / areas["popolazione"]

ranking = areas.dropna(subset=["deliveries"]).sort_values("rate", ascending=False)
cols = ["denominazione_regione", "deliveries", "rate"]
print(ranking[cols].round(1).to_string(index=False))
```

```text
denominazione_regione  deliveries  rate
       Emilia-Romagna      5800.0 129.8
                Lazio      7200.0 126.1
             Piemonte      4800.0 112.9
               Veneto      3700.0  76.2
               Puglia      2800.0  72.5
            Lombardia      6800.0  67.6
             Campania      3500.0  62.8
              Sicilia      2100.0  44.0
```

Lazio has the largest dispatch volume. Emilia-Romagna leads in dispatches per
100,000 residents. This ratio describes the intensity of operations relative
to region size. A hub can ship to other regions, so the ratio cannot measure
local customer demand. Regions without a report stay in `areas` with missing
values. The ranking lists only the reporting regions.

### Locate and group points

The spatial functions also work independently of place names. This example
assigns four sample service sites to municipalities and groups sites within
100 metres of each other. Supply longitude and latitude in WGS84 decimal degrees.

```python
import pandas as pd
from geo_ita.data_enrichment import get_city_from_coordinates, aggregate_point_by_distance

sites = pd.DataFrame({
    "site": ["A", "B", "C", "D"],
    "lon": [9.1900, 9.1905, 12.4964, 14.2681],
    "lat": [45.4642, 45.4643, 41.9028, 40.8518],
})
located = get_city_from_coordinates(sites, longitude_column="lon", latitude_column="lat")
groups = aggregate_point_by_distance(located, 100, longitude_column="lon", latitude_column="lat")
print(groups[["site", "denominazione_comune", "aggregation_code"]].to_string(index=False))
```

```text
site denominazione_comune  aggregation_code
   A               Milano                 0
   B               Milano                 0
   C                 Roma                 1
   D               Napoli                 2
```

A and B share a group. C and D are separate. A chain of neighbouring points
can place its endpoints in the same group even if they are more than 100 metres
apart. The threshold measures geographic distance. It cannot estimate travel time.

For a population estimate around each site, `get_population_nearby` uses a
radius in metres and the HDX grid. Overlapping circles can count the same
residents twice if you add the results. See [distance calculations](docs/distance-benchmark.md).

### Compare two point tables

**0.4.0rc2** · Use `geo_ita.spatial` to link different datasets. This example
uses two fictional depots and four stops in the Milan area. Both tables have
longitude and latitude in degrees. Distances are WGS84 geodesics in metres.

Build an index once, then find the closest depot within 2 km of each stop.

```python
import pandas as pd
from geo_ita.spatial import SpatialIndex, nearest

depots = pd.DataFrame({
    "depot": ["North", "South"],
    "lon": [9.190, 9.190], "lat": [45.480, 45.450],
})
stops = pd.DataFrame({
    "stop": ["A", "B", "C", "D"],
    "lon": [9.190, 9.191, 9.190, 9.190],
    "lat": [45.479, 45.466, 45.451, 45.510],
    "parcels": [6, 12, 4, 3],
})
index = SpatialIndex(depots)
links = nearest(stops, index, max_distance=2000)
links["stop"] = links["source_row"].map(stops["stop"])
links["depot"] = links["target_row"].map(depots["depot"])
print(links[["stop", "depot", "distance_m", "status"]].round(1).to_string(index=False))
```

```text
stop depot  distance_m   status
   A North       111.1  matched
   B North      1557.9  matched
   C South       111.1  matched
   D   NaN         NaN no_match
```

Stop D has no depot within 2 km. It remains in the output.
`source_row` and `target_row` are zero-based row positions in the original
tables. Here they map directly to the default pandas indexes.
Use `k=3` for up to three nearest targets, or omit `max_distance` for an
unrestricted search.

Which depots can serve stop B within the same distance?

```python
from geo_ita.spatial import within_distance, aggregate_nearby

pairs = within_distance(stops, index, radius=2000)
print(pairs.loc[pairs["source_row"] == 1].round(1).to_string(index=False))
```

```text
 source_row  target_row  distance_m  rank  status
          1           0      1557.9     1 matched
          1           1      1780.0     2 matched
```

Both depots are within range. Reverse the inputs to count stops and parcels
around each depot. Each radius includes all closer stops.

```python
summary = aggregate_nearby(
    depots, stops, radius=[500, 2000], aggregation={"parcels": "sum"}
)
print(summary.to_string(index=False))
```

```text
 source_row  radius_m  match_count  status  parcels_sum
          0     500.0            1 matched          6.0
          0    2000.0            2 matched         18.0
          1     500.0            1 matched          4.0
          1    2000.0            2 matched         16.0
```

The two 2 km totals include stop B twice. The sum of both depots' parcel
counts is 34, while the three distinct stops within reach account for 22.
Use `bands=True` to separate distance bands within each depot. This does
not remove overlaps between depots. See the [proximity reference](docs/spatial.md)
for custom coordinate columns, Polars, units and missing coordinates.

### Measure network coverage

**0.4.0rc2** · A proximity search reports the reach of each site.
`coverage` also measures the union across the network. A target served
by several sites contributes once. Choose a denominator that fits the question.

| Question | Mode | Denominator |
|---|---|---|
| What share of customers or shipments is in reach? | `targets` | Target rows or a column of weights |
| What share of the territory is in reach? | `area` | Area within the selected boundaries |
| What share of residents is in reach? | `population` | Population of grid cells in those boundaries |

#### Count distinct stops and parcels

Use the depots and stops from [the proximity example](#compare-two-point-tables).
A row is one stop. A parcel count gives the weight of that stop.

```python
from geo_ita.spatial import coverage

result = coverage(depots, stops, radius=2000, weights="parcels")
print(result.by_target[["target_row", "weight", "source_count", "status"]].to_string(index=False))
print(f"Stops served: {result.summary['count_pct']:.1f}%")
print(f"Parcels served: {result.summary['coverage_pct']:.1f}%")
```

```text
 target_row  weight  source_count    status
          0     6.0             1   covered
          1    12.0             2   covered
          2     4.0             1   covered
          3     3.0             0 uncovered
Stops served: 75.0%
Parcels served: 88.0%
```

Three of four stops are covered. They account for 22 of 25 parcels.
The 12 parcels at stop B contribute once even though two depots can serve it.
`result.by_source` also reports each site's exclusive contribution.

#### Compare area and population

Consider three fictional service sites in Bologna. Their service radii vary
from 2 to 3 km. The following example clips the network to the municipal
boundary. All distances are geographic and do not account for travel times.

```python
import pandas as pd
from geo_ita.spatial import coverage, SpatialIndex

sites_bo = pd.DataFrame({
    "lon": [11.317, 11.374, 11.351],
    "lat": [44.502, 44.491, 44.473],
    "range_m": [3000, 2500, 2000],
})
network = SpatialIndex(sites_bo)
area = coverage(network, mode="area", territory="Bologna", level="comune",
                radius="range_m", return_geometry=True)
print(area.geometries[["zone", "area_km2"]].round(2).to_string(index=False))
print(f"Area served: {area.summary['coverage_pct']:.1f}%")
```

```text
     zone  area_km2
exclusive     46.10
  overlap      6.77
uncovered     87.98
Area served: 37.5%
```

An exclusive area lies within reach of exactly one site. Overlap includes
areas served by two or more sites. Together they cover 52.87 km².

For the optional population step, save the [HDX Italy 2020 ZIP](https://data.humdata.org/dataset/0eb77b21-06be-42c8-9245-2edaff79952f/resource/1e96f272-7d86-4108-b4ca-5a951a8b11a0/download/ita_general_2020_csv.zip)
as `hdx.zip` in your working directory. Reuse the same sites and boundary.

```python
people = coverage(network, mode="population", territory="Bologna",
                  level="comune", radius="range_m", grid="hdx.zip")
print(f"Residents within reach: {people.summary['covered']:,.0f}")
print(f"Residents in the grid: {people.summary['total']:,.0f}")
print(f"Population served: {people.summary['coverage_pct']:.1f}%")
```

```text
Residents within reach: 292,378
Residents in the grid: 361,475
Population served: 80.9%
```

The simulated network reaches **37.5% of the municipal area** and
**80.9% of the estimated residents**. The sites are concentrated where
more people live. Both figures use the 2026 boundary. The population
estimate uses the 2020 grid, separate from the ISTAT registry total.
See [coverage methods and limitations](docs/coverage.md).

#### Show coverage and overlap

Pass the result above to `plot_coverage`. The dark blue markers are the
three sites. The map reuses the zones already calculated by `coverage`.
This example needs no population file.

```python
from geo_ita.plot import plot_coverage

plot_coverage(area, sites=sites_bo, title="Bologna | Service coverage")
```

<img src="docs/assets/guide-coverage.png" width="640" alt="Bologna municipality with three service areas, overlap and uncovered land.">

### Check consistency

A postal code can support a spelling correction or reveal a conflict. The
first row below is already valid. The other two contain the same typo.

```python
import pandas as pd
from geo_ita.batch import check_quality

addresses = pd.DataFrame({"town": ["Lecce", "Leccee", "Leccee"],
                          "zip": ["73100", "73100", "20121"]})
audit = check_quality(addresses, comune="town", cap="zip")
cols = ["town", "zip", "cap_status", "check", "solved"]
print(audit[cols].to_string(index=False))
```

```text
  town   zip cap_status  check  solved
 Lecce 73100 compatible  False   False
Leccee 73100 compatible   True    True
Leccee 20121   conflict   True   False
```

Read `check` first. The first row needs no correction. The second has a
proposal for Lecce. The third stays open because 20121 conflicts with Lecce.
Read postal codes as strings to preserve leading zeros.

In **0.4.0rc2**, configured coordinates are required on every row. An unknown
postal reference by itself does not establish an error. For detailed rules see
[joint checks](docs/joint-quality.md), [historical codes](docs/administrative-history.md)
and [postal checks](docs/postal-batch.md).

## Maps and visualisation

Start with the columns in your table. With names or ISTAT codes, the administrative
functions look up boundaries for you. For sites, give longitude and latitude.
If you already have polygons, use `plot_map`.

| Your input | Start here | What happens |
|---|---|---|
| Region, province or municipality names or ISTAT codes, plus a measure | [Administrative maps](#map-an-existing-table) | geo_ita matches the identifiers to its local boundaries. |
| A polygon or multipolygon in each row, plus a measure | [Maps with geometry](#use-a-table-with-geometry) | `plot_map` draws the shapes you provide. |
| Longitude and latitude, or point geometry | [Site maps](#add-sites-to-a-regional-map) | `plot_point_map` draws sites alone or on an existing map. |
| Counts or weighted totals from locations | [Density](#map-point-density) | `plot_density_map` draws a grid or a smoothed surface. |
| Zones from a coverage analysis | [Network coverage](#show-coverage-and-overlap) | `plot_coverage` displays the result. |

### Map an existing table

Suppose you have delivery totals and return rates for five regions. The figures
are simulated. The monthly comparisons and the site overlay reuse this table. Run the blocks
in order, or skip the optional examples.

**No geometry column is needed.** The first argument is your table, the second
identifies the regions and the third supplies their colour. Here the table uses
region names. A column of ISTAT codes works too. The optional filter limits the
map to the five reporting regions.

```python
import pandas as pd
from geo_ita.plot import plot_choropleth_map_regionale

monthly = pd.DataFrame({
    "region": ["Toscana", "Umbria", "Marche", "Lazio", "Abruzzo"],
    "January": [820, 240, 460, 960, 350],
    "February": [1230, 360, 690, 1440, 525],
    "returns": [2.4, 5.0, 3.8, 1.9, 3.1],
})
names = monthly["region"].tolist()
plot_choropleth_map_regionale(
    monthly, "region", "January", filter_regione=names,
    title="January deliveries", fig_size=(6, 5), facecolor=False,
    cmap="YlGnBu", labels=True,
)
```

<img src="docs/assets/guide-deliveries.png" width="460" alt="January deliveries by region. Lazio has 960 and Umbria has 240.">

For a different level, use `plot_choropleth_map_provinciale` or
`plot_choropleth_map_comunale` with the corresponding identifier column.
The filter accepts region names or numeric ISTAT codes. The static functions
return Matplotlib axes. They accept the same numeric scale and label options
as `plot_map`, including `labels`, `label_layout`, `breaks`, `vmin` and `vmax`.
For example, add `labels="{returns:.1f}%"` to show the return rate over each
region while the colour still represents deliveries.

Administrative maps fill missing numeric values with zero by default.
Pass `fillna=None` on a static numeric map to show unreported regions in grey.

### Compare months on a shared scale

Use the same `monthly` table. Each call receives one Matplotlib axis via `ax`.
You can also use `ax` with the province, municipality and point functions.
For administrative maps on existing axes, set each title with `ax.set_title()`.
Call `plt.show()` once after both plots. Interactive maps use a different
rendering system.

February deliveries increased by 50% in every region. Independent automatic scales would assign identical colours to the
two months. Set the same limits on both axes to make the increase visible.

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(11, 6), layout="constrained")
for ax, month in zip(axes, ["January", "February"]):
    plot_choropleth_map_regionale(
        monthly, "region", month, ax=ax, filter_regione=names,
        cmap="YlGnBu", vmin=0, vmax=1500, labels=True,
        legend_label="Deliveries", show_plot=False,
    )
    ax.set_title(month)
plt.show()
```

<img src="docs/assets/guide-months.png" width="820" alt="The same colour scale shows Lazio increasing from 960 deliveries to 1,440.">

<details>
<summary>Optional · Label regions with another column and set thresholds</summary>

Keep the same table. Set `labels=["region", "January"]` for two lines or use a
template to display the return rate over the delivery totals. The right map
groups those rates into three bands. Each threshold belongs to the higher band.

```python
fig, axes = plt.subplots(1, 2, figsize=(11, 6), layout="constrained")
plot_choropleth_map_regionale(
    monthly, "region", "January", ax=axes[0], filter_regione=names,
    cmap="YlGnBu", labels="{region}\n{returns:.1f}%",
    legend_label="Deliveries", show_plot=False,
)
axes[0].set_title("January deliveries and return rate")
plot_choropleth_map_regionale(
    monthly, "region", "returns", ax=axes[1], filter_regione=names,
    cmap="YlGnBu", breaks=[3, 4], labels="{returns:.1f}%",
    label_box=True, legend_label="Returns (%)", show_plot=False,
)
axes[1].set_title("Return rate")
plt.show()
```

<img src="docs/assets/guide-labels.png" width="820" alt="Umbria has 240 deliveries and a 5 percent return rate, the only rate in the highest band.">

</details>

### Add sites to a regional map

**One map, two layers.** Use the same `monthly` and `names` as above.
The regional function returns a Matplotlib Axes. Pass it to `plot_point_map`
with `overlay=True` to draw directly on the coloured regions. No polygon
table or manual reprojection is required. The same calls work with
`plot_choropleth_map_provinciale` and `plot_choropleth_map_comunale` when you
supply the corresponding identifiers and filters.

Regional colour shows deliveries. Circle area represents staff at each site.

```python
from geo_ita.plot import plot_point_map

hubs = pd.DataFrame({
    "site": list("ABCDE"),
    "lon": [11.25, 12.39, 13.52, 12.49, 14.21],
    "lat": [43.77, 43.11, 43.62, 41.90, 42.46],
    "staff": [40, 10, 20, 80, 20],
})
ax = plot_choropleth_map_regionale(
    monthly, "region", "January", filter_regione=names, labels=False,
    title="January deliveries and staff by site", cmap="YlGnBu",
    legend_label="Deliveries", fig_size=(7, 8), facecolor=False, show_plot=False,
)
plot_point_map(hubs, longitude_column="lon", latitude_column="lat",
               size_column="staff", labels="{site} · {staff}", color="#df5b29",
               ax=ax, overlay=True, show_plot=False)
plt.show()
```

<img src="docs/assets/guide-overlay.png" width="465" alt="Five sites sized by staff count over regional January deliveries. Site D has 80 staff.">

For a standalone site map, omit `ax` and `overlay`. An overlay preserves the
existing extent. It does not exclude sites outside the selected polygons.
Filter the sites separately when membership matters.

### Explore indicators and sites in a browser

Reuse `monthly` and `hubs` above. Each administrative function has an
`_interactive` variant. Pass its return value as `ax` when adding the
sites. Save the finished view on the last call.

```python
from geo_ita.plot import plot_choropleth_map_regionale_interactive, plot_point_map_interactive

view = plot_choropleth_map_regionale_interactive(
    monthly, "region", {"January": "Deliveries", "returns": "Returns (%)"},
    filter_regione=monthly.region.tolist(), title="January · regional performance",
    fig_size=(540, 540), show_plot=False)
plot_point_map_interactive(hubs, ax=view, overlay=True, size_column="staff", labels="site",
                           info_dict={"site":"Hub", "staff":"Staff"}, layer_name="Hubs",
                           save_path="deliveries.html", show_plot=False)
```

Open `deliveries.html` in a browser. Select **Returns (%)** to see how
Umbria combines the fewest deliveries with the highest return rate (5%).
Hover over a hub to read staffing. Click **Hubs** to hide or restore the
circles and their labels. The HTML includes the data needed to draw the map.

<img src="docs/assets/guide-selector.png" width="820" alt="Five regions by return rate with staffing circles and a linked indicator table.">

### Map point density

One row per customer is enough. By default, `plot_density_map` counts rows
in square cells. Supply `weights="orders"` to sum orders instead. For a
continuous estimate choose `method="smooth"` and specify the Gaussian
smoothing distance in metres. Only points inside the selected territory count.

Here the simulated customers cluster near the centre of Bologna. A smaller
group in the north-west places more orders per customer. Replace the sample
with your own `customers` table containing `lon`, `lat` and `orders`.

<details>
<summary>Generate the sample customers locally</summary>

```python
import numpy as np
import pandas as pd

def sample_customers():
    """Simulated customer locations in Bologna, with monthly delivery counts."""
    rng = np.random.default_rng(42)
    groups = []
    for lon, lat, count, mean in [(11.345, 44.502, 540, 2), (11.288, 44.532, 175, 10),
                                  (11.403, 44.479, 245, 4), (11.365, 44.531, 170, 3)]:
        groups.append(pd.DataFrame({
            "lon": rng.normal(lon, .013, count),
            "lat": rng.normal(lat, .008, count),
            "orders": 1 + rng.poisson(mean - 1, count),
        }))
    return pd.concat(groups, ignore_index=True)

customers = sample_customers()
```

</details>

Run this block with either your own data or the sample above.

```python
import matplotlib.pyplot as plt
from geo_ita.plot import plot_density_map
fig, axes = plt.subplots(1, 2, figsize=(11, 6), layout="constrained")
plot_density_map(customers, territory="Bologna", cell_m=500, ax=axes[0],
                 title="Customers per 500 m cell", legend_label="Customers", show_plot=False)
plot_density_map(customers, territory="Bologna", weights="orders", method="smooth",
                 cell_m=100, sigma_m=600, ax=axes[1], title="Delivery intensity",
                 legend_label="Estimated orders per km²", show_plot=False)
plt.show()
```

<img src="docs/assets/guide-density.png" width="820" alt="The largest customer cluster is central, while estimated order intensity peaks in north-west Bologna.">

These maps use different units. For exact totals, use grid mode. Smoothing
can reduce intensity near the boundary. See [density options](docs/maps.md#point-density)
for projected coordinates, filters, weights and smoothing.

### Compare candidate sites using the same density grid

Where is demand most concentrated around three possible collection points?
Reuse the simulated `customers` above. Build the order grid once, then read
the cell containing each site. This works even when the sites do not appear
in the customer data. No municipality column is required.

```python
import pandas as pd
from geo_ita.spatial import DensityGrid
from geo_ita.batch import enrich

grid = DensityGrid(customers, weights="orders", territory="Bologna",
                   cell_m=100, sigma_m=600)
sites = pd.DataFrame({"site": ["West", "Central", "East"],
                      "lon": [11.288, 11.345, 11.403], "lat": [44.532, 44.502, 44.479]})
scored = enrich(sites, density=grid, density_column="orders_km2")
scored["orders_km2"] = scored.orders_km2.round(1)
print(scored.to_string(index=False))
```

```text
   site    lon    lat  orders_km2
   West 11.288 44.532       173.1
Central 11.345 44.502       140.9
   East 11.403 44.479        87.3
```

West has the highest estimated order intensity of these three sites.
Here `sigma_m=600` controls Gaussian smoothing. To count orders within a
strict distance, use `aggregate_nearby` with `radius=600` and
`aggregation={"orders": "sum"}`. A 600 m smoothing scale includes
contributions from farther away.

You can pass the same grid to `plot_density_map(grid)` or explore it in
a browser with the three candidate sites.

```python
from geo_ita.plot import plot_density_map_interactive, plot_point_map_interactive

view = plot_density_map_interactive(grid, title="Bologna · monthly orders per km²",
                                    legend_label="Orders / km²", show_plot=False)
plot_point_map_interactive(scored, ax=view, overlay=True, labels="site",
                           info_dict={"site":"Candidate", "orders_km2":"At site · orders / km²"},
                           layer_name="Candidate sites", table=True,
                           save_path="density.html", show_plot=False)
```

<img src="docs/assets/guide-density-sites.png" width="820" alt="Order intensity across Bologna and the values at three proposed collection points.">

In `density.html`, the point tooltip reports the site value. The cell
tooltip follows the cursor, which can move into a neighbouring cell while
still touching the circle. Run `python -m examples.interactive_maps` to
recreate both HTML files offline.

### Use a table with geometry

The preceding maps use ordinary tables. **Choose `plot_map` when you already
have polygons**, for example sales territories that span several municipalities.
It draws one numeric value per geometry, with no geographic lookup or aggregation.

<details>
<summary>Optional · Reuse the same boundaries across several figures</summary>

If your table already has a `geometry` column, skip the join. Here we get
the polygons once from the built-in registry using exact region names.
The inner join keeps the five reported regions. Use a left join to keep every
region and show missing values in grey.

```python
from geo_ita.data import get_df_regioni
from geo_ita.plot import plot_map

regions = get_df_regioni().merge(
    monthly, left_on="denominazione_regione", right_on="region"
)
plot_map(regions, "January", labels=True, title="January deliveries")
```

This shows the same five delivery totals as the [first map](#map-an-existing-table).
Use the same `ax` pattern to combine plots when the boundaries are already available.

</details>

### Keep labels readable

With labels enabled, static maps use `label_layout="move"` by default.
They keep the initial placement where possible, then try nearby positions
and draw short leader lines. When space runs out, only the text is hidden.
The sites and underlying data stay in place.

Pass `label_priority="staff"` in the point call above to place the largest
sites first. Use `label_layout="auto"` to try the margins as well. Choose
`"fixed"` for the original positions. Resizing the figure or saving it
recalculates the layout. View the [illustrated comparison](docs/maps.md#label-placement)
for dense maps and see [coverage and overlap](#show-coverage-and-overlap)
for another use of polygons.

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
