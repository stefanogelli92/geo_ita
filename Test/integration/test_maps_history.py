import pandas as pd
import geopandas as gpd
from shapely.geometry import box
from geo_ita.batch import check_quality


def test_reused_code_and_retired_abbreviation():
    df = pd.DataFrame({"name": ["Escalaplano", "Guspini", "Prato"],
                       "abbr": ["CA", "SU", "PO"], "code": ["092110", "111034", "092110"]})
    out = check_quality(df, comune="name", provincia="abbr", codice_comune="code")
    assert out.istat_status.tolist() == ["historical", "historical", "unknown"]
    assert out.istat_correction.tolist()[:2] == ["118015", "117008"]
    assert out.denominazione_provincia_correction.iloc[1] == "VS"
    assert pd.isna(out.istat_correction.iloc[2])


def test_point_diagnostics_and_missing():
    df = pd.DataFrame({"city": ["Torino", "Prato"], "id": ["001272", "100005"],
                       "x": [7.60284957, None], "y": [45.0033422, None]})
    out = check_quality(df, comune="city", codice_comune="id", longitude="x", latitude="y")
    assert out.name_code_agree.all()
    assert out.coordinates_conflict.tolist() == [True, False]
    assert out.coordinates_check.iloc[1]
    assert out.check.all() and not out.solved.any()


def test_numeric_map(tmp_path):
    import matplotlib.pyplot as plt
    from geo_ita.plot import plot_map
    df = gpd.GeoDataFrame({"v": [0., None, 3.]}, geometry=[box(i,0,i+1,1) for i in range(3)])
    path = tmp_path / "areas.png"
    ax = plot_map(df, "v", save_path=path, show_plot=False)
    assert path.stat().st_size and len(ax.collections) == 2
    assert ax.get_legend().get_texts()[0].get_text() == "No data"
    plt.close(ax.figure)


def test_aggregate_before_join(monkeypatch):
    from geo_ita.src import _plot
    def capture(frame, *args, **kwargs):
        assert frame.geometry.notna().all()
        assert frame.sales.sum() == 5
    monkeypatch.setattr(_plot, "_plot_choropleth_map", capture)
    _plot.plot_choropleth_map_regionale(pd.DataFrame({"region": ["Toscana"]*2, "sales": [2,3]}),
                                        "region", "sales", aggregate_function="sum")
