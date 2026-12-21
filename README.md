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
`python -m pip install "geo-ita[polars]"`. The static map examples below use **0.4.0rc3** and the January 2026 ISTAT reference.
For a local installation of this candidate, open the directory containing the wheel
and run `python -m pip install ./geo_ita-0.4.0rc3-py3-none-any.whl`.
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

A map combines a location with a measure from your table. The measure can be
orders, annual electricity consumption, average waiting time or another indicator.
Choose the geographic level, decide how to aggregate observations, then choose
how to display them. The plotting functions use pandas tables.

| What you want to show | Input | Function |
|---|---|---|
| An indicator across administrative areas | A name or ISTAT code plus a value | `plot_choropleth_map_comunale`, `plot_choropleth_map_provinciale`, `plot_choropleth_map_regionale` |
| Two or more indicators on a browser map | An area identifier and several columns | The same three functions with the `_interactive` suffix |
| Individual locations | Coordinate columns or point geometry | `plot_point_map`, `plot_point_map_interactive` |
| A numeric column on existing boundaries | A table with polygon geometry | [Labels and thresholds](#label-regions-and-set-thresholds) with `plot_map` |
| The same indicator over time | Two numeric columns | [Shared scales](#compare-months-on-a-shared-scale) |
| Sites over a regional indicator | Boundaries and point coordinates | [Combine maps](#add-sites-to-a-regional-map) |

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

**0.4.0rc2** · Reuse `areas` from [Compare territories](#compare-territories).
The plots share boundaries. Each legend has a different unit and scale.
For the same measure across two periods, use a common scale instead.

```python
import matplotlib.pyplot as plt
from geo_ita.plot import plot_map

fig, axes = plt.subplots(1, 2, figsize=(10, 6), layout="constrained")
plot_map(areas, "deliveries", ax=axes[0], title="Deliveries",
         legend_label="Deliveries", show_plot=False)
plot_map(areas, "rate", ax=axes[1], title="Deliveries per capita",
         legend_label="Deliveries per 100,000 residents", cmap="YlGn", show_plot=False)
fig.savefig("deliveries.png", dpi=150)
plt.show()
```

<img src="docs/assets/guide-orders.png" width="820" alt="Dispatch volumes and dispatches per 100,000 residents by region in Italy.">

The grey areas have no report. A recorded zero stays on the colour scale.
The older choropleth functions fill absent numeric values with zero by default.
Use a full boundary table and `plot_map` when zero and missing have different meanings.

### Label regions and set thresholds

**0.4.0rc3** · This example uses simulated delivery and return figures for five regions.
Replace the monthly table with your own figures, keeping one row per region.
The inner join intentionally limits the map to the five selected regions.

```python
import matplotlib.pyplot as plt
import pandas as pd
from geo_ita.data import get_df_regioni
from geo_ita.plot import plot_map, plot_point_map

monthly = pd.DataFrame({
    "codice_regione": [9, 10, 11, 12, 13],
    "January": [820, 240, 460, 960, 350],
    "February": [1230, 360, 690, 1440, 525],
    "returns": [2.4, 5.0, 3.8, 1.9, 3.1],
})
regions = get_df_regioni().merge(monthly, on="codice_regione")
regions = regions.rename(columns={"denominazione_regione": "region"})
```

For a single map, call `plot_map(regions, "January", labels=True)` to print the
delivery count inside each region. Pass `labels=["region", "January"]` for two
lines. A template lets the text describe a different measure from the colour.

On the left, colour shows delivery volume and labels show return rates.
On the right, the same percentages determine the colour bands. A rate of
exactly 3% enters the middle band and 4% enters the highest band.

```python
fig, axes = plt.subplots(1, 2, figsize=(11, 6), layout="constrained")
plot_map(regions, "January", ax=axes[0], title="January deliveries and return rate",
         legend_label="Deliveries", labels="{region}\n{returns:.1f}%", show_plot=False)
plot_map(regions, "returns", ax=axes[1], title="Return rate",
         breaks=[3, 4], labels="{returns:.1f}%", label_box=True,
         legend_label="Returns (%)", show_plot=False)
plt.show()
```

<img src="docs/assets/guide-labels.png" width="820" alt="Umbria has 240 deliveries and a 5 percent return rate, the only rate in the highest band.">

### Compare months on a shared scale

Use the same `regions` table. February deliveries increased by 50% in every
region. Independent automatic scales would assign identical colours to the
two months. Set the same limits on both axes to make the increase visible.

```python
fig, axes = plt.subplots(1, 2, figsize=(11, 6), layout="constrained")
for ax, month in zip(axes, ["January", "February"]):
    plot_map(regions, month, ax=ax, title=month, labels=True,
             vmin=0, vmax=1500, legend_label="Deliveries", show_plot=False)
plt.show()
```

<img src="docs/assets/guide-months.png" width="820" alt="The same colour scale shows Lazio increasing from 960 deliveries to 1,440.">

### Add sites to a regional map

Reuse `regions` and the imports above. Each row below represents a simulated
site. Circle area scales with staff count. Regional colour represents all
January deliveries. Pass the axes from the first call to the second one.

```python
hubs = pd.DataFrame({
    "site": list("ABCDE"),
    "lon": [11.25, 12.39, 13.52, 12.49, 14.21],
    "lat": [43.77, 43.11, 43.62, 41.90, 42.46],
    "staff": [40, 10, 20, 80, 20],
})
ax = plot_map(regions, "January", title="January deliveries and staff by site",
              legend_label="Deliveries", show_plot=False)
plot_point_map(hubs, longitude_column="lon", latitude_column="lat",
               size_column="staff", labels="{site} · {staff}", color="#df5b29",
               ax=ax, overlay=True, show_plot=False)
plt.show()
```

<img src="docs/assets/guide-overlay.png" width="465" alt="Five sites sized by staff count over regional January deliveries. Site D has 80 staff.">

To plot just the sites, omit `ax` and `overlay` from the point call.
For dense maps, label a subset or reduce `label_size`. Labels can overlap.
Run `python -m examples.map_layers` from the repository root to regenerate
all three figures. See [map options](docs/maps.md#draw-on-existing-boundaries).

### Show coverage and overlap

Use the geometry returned by the [area calculation](#compare-area-and-population).
This map needs no population file. The orange markers are the three sites.

```python
import matplotlib.pyplot as plt
import geopandas as gpd
from matplotlib.patches import Patch

zones = area.geometries
colors = {"uncovered": "#e0e6ea", "exclusive": "#42b6a6", "overlap": "#143d63"}
ax = zones.plot(color=zones["zone"].map(colors), figsize=(8, 6))
points = gpd.GeoSeries(gpd.points_from_xy(sites_bo.lon, sites_bo.lat), crs=4326)
points.to_crs(zones.crs).plot(ax=ax, color="#f79736", edgecolor="white", markersize=70)
ax.legend(handles=[Patch(color=c, label=z.title()) for z, c in colors.items()],
          loc="lower left", frameon=False)
ax.set_title("Bologna | Service coverage by number of sites")
ax.set_axis_off()
plt.savefig("coverage.png", dpi=150, bbox_inches="tight")
plt.show()
```

<img src="docs/assets/guide-coverage.png" width="640" alt="Bologna municipality with three service areas, overlap and uncovered land.">

### Plot individual locations

Reuse `sites` from [Locate and group points](#locate-and-group-points).
Here the locations span Milan, Rome and Naples.

```python
from geo_ita.plot import plot_point_map

plot_point_map(sites, longitude_column="lon", latitude_column="lat",
               marker_size=45, color="teal",
               title="Service sites", save_path="facilities.png", dpi=150)
```

<img src="docs/assets/guide-facilities.png" width="390" alt="Service sites across Italy.">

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
