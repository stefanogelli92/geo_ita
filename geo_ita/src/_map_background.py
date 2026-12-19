"""Background selection shared by interactive maps and quality reports."""


def add_background(plot, boundaries, online=False):
    if online:
        import xyzservices.providers as xyz
        plot.add_tile(xyz.CartoDB.Positron)
        return
    # Projected metre coordinates. Keep the offline outline small in saved HTML.
    from shapely import get_parts
    lines = [part.exterior.coords.xy for part in get_parts(boundaries.geometry.simplify(250).array)
             if part.geom_type == "Polygon" and not part.is_empty]
    if lines:
        plot.multi_line(xs=[list(x) for x, _ in lines], ys=[list(y) for _, y in lines],
                        line_color="#8195a3", line_width=1)
