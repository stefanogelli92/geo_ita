"""Generate WGS84 test legs with GeographicLib, independently of pyproj."""
import json
from geographiclib.geodesic import Geodesic
import numpy as np
from pyproj import Geod, Transformer

SITES = {"Palermo": (38.1157,13.3615), "Roma": (41.9028,12.4964),
         "Prato": (43.8777,11.1022), "Milano": (45.4642,9.19),
         "Bolzano": (46.4983,11.3548), "Lecce": (40.3515,18.1750)}


def legs():
    for city, (lat, lon) in SITES.items():
        for azimuth in range(0, 360, 45):
            for radius in (100, 500, 1000):
                for offset in (-10, -1, -.1, .1, 1, 10):
                    point = Geodesic.WGS84.Direct(lat, lon, azimuth, radius + offset)
                    yield lon, lat, point["lon2"], point["lat2"], radius, radius + offset


def compare():
    lon, lat, x, y, radius, expected = np.array(list(legs())).T
    values = {}
    for crs in (3857, 32632):
        transform = Transformer.from_crs(4326, crs, always_xy=True)
        a,b = transform.transform(lon,lat)
        c,d = transform.transform(x,y)
        values[str(crs)] = np.hypot(c-a,d-b)
    values["WGS84"] = Geod(ellps="WGS84").inv(lon,lat,x,y)[2]
    stats = {}
    for key, dist in values.items():
        stats[key] = dict(legs=len(expected), max_error_m=float(abs(dist-expected).max()),
                          missed=int(((dist>radius)&(expected<=radius)).sum()),
                          extra=int(((dist<=radius)&(expected>radius)).sum()))
    return stats


if __name__ == "__main__":
    print(json.dumps(compare(),indent=2))
