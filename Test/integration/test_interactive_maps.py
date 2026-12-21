import pandas as pd
import pytest

from geo_ita import plot
from geo_ita.batch import enrich
from geo_ita.spatial import DensityGrid


@pytest.mark.parametrize("level,name", [("regionale","Emilia-Romagna"), ("provinciale","Bologna"),
                                       ("comunale","Bologna")])
def test_interactive_admin_layers(level, name, tmp_path):
    fn = getattr(plot, "plot_choropleth_map_"+level+"_interactive")
    filters = {"regionale":"filter_regione","provinciale":"filter_provincia","comunale":"filter_comune"}
    view = fn(pd.DataFrame({"area":[name], "a":[10], "b":[2]}), "area", {"a":"Orders","b":"Returns"},
              **{filters[level]:name}, labels=True, show_plot=False)
    assert view.select_one({"name":"indicator"}).value == "0"
    assert not view.select_one({"name":"indicator_1"}).visible
    path = tmp_path/"map.html"
    points = pd.DataFrame({"lon":[11.342], "lat":[44.494]})
    assert plot.plot_point_map_interactive(points, ax=view, overlay=True, show_plot=False,
                                           save_path=path) is view
    assert path.is_file()
    p = view.select_one({"name":"geo_ita_map"})
    x = view.select_one({"name":"sites"}).data_source.data["x"][0]
    assert p.x_range.start < x < p.x_range.end


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_enrichment_per_site(engine):
    rows = pd.DataFrame({"city":["Bologna"]*2, "lon":[11.288,11.345],
                         "lat":[44.532,44.502], "orders":[3,9]})
    grid = DensityGrid(rows, weights="orders", territory="Bologna", cell_m=100)
    if engine == "polars":
        rows = pytest.importorskip("polars").DataFrame(rows.to_dict("list"))
    result = enrich(rows, comune="city", density=grid)
    assert list(result["density"]) == [3,9]
    assert len(set(result["codice_comune"])) == 1
