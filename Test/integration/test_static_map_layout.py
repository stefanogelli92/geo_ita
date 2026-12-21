import pandas as pd
import matplotlib.pyplot as plt
from geo_ita.plot import plot_choropleth_map_regionale, plot_point_map


def test_istats_and_extra_fields():
    df=pd.DataFrame({"region":[9,10,12],"orders":[70,0,100],"tag":["A","B","C"]})
    ax=plot_choropleth_map_regionale(df,"region","orders",filter_regione=[9,10,12],
        labels="{tag} {orders:.0f}",label_priority="orders",breaks=[30,80],
        label_size=10,show_plot=False,cmap="YlGnBu")
    assert sorted(t.get_text() for t in ax.texts)==["A 70","B 0","C 100"]
    assert ax.get_legend().texts[-1].get_text()=="≥ 80"
    pts=pd.DataFrame({"lon":[12.49],"lat":[41.90]})
    plot_point_map(pts,longitude_column="lon",latitude_column="lat",ax=ax,overlay=True,show_plot=False)
    ax.figure.canvas.draw()
    assert len(ax.collections[-1].get_offsets())==1
    plt.close(ax.figure)


def test_old_options_and_grey_missing():
    df=pd.DataFrame({"region":["Toscana"],"v":[25]})
    ax=plot_choropleth_map_regionale(df,"region","v",filter_regione=[9,10],
        fillna=None,min_value=0,max_value=50,print_labels=True,labels_size=9,show_plot=False)
    assert ax.collections[0].get_clim()==(0,50)
    assert ax.get_legend().texts[0].get_text()=="No data"
    assert len(ax.texts)==1
    plt.close(ax.figure)
