"""Resolve static labels in display coordinates at each Matplotlib draw."""
from collections import defaultdict
from math import hypot, isfinite, sin, cos, pi
from typing import NamedTuple

import numpy as np
from matplotlib.artist import Artist
from matplotlib.lines import Line2D
from matplotlib.legend import Legend
from matplotlib.transforms import IdentityTransform
from matplotlib import patheffects as pe


class _Entry(NamedTuple):
    text: object
    priority: float
    mode: str
    offset: tuple
    color: object
    effects: list
    boxed: bool


class _Grid:
    """Small screen-space index. Insert text, marker and legend rectangles."""
    def __init__(self, step):
        self.step = step
        self.cells = defaultdict(list)

    def keys(self, box):
        x, y, X, Y = (int(v // self.step) for v in box)
        for i in range(x, X+1):
            for j in range(y, Y+1):
                yield i, j

    def add(self, box):
        for key in self.keys(box):
            self.cells[key].append(box)

    def blocked(self, box):
        x, y, X, Y = box
        return any(x < b[2] and X > b[0] and y < b[3] and Y > b[1]
                   for key in self.keys(box) for b in self.cells.get(key, ()))


def _positions(mode, x, y, w, h, bounds, step, dense):
    left, bottom, right, top = bounds
    if mode != "outside":
        yield x, y
        if mode == "hide":
            return
        # Try short offsets first. Use a bounded search even for national maps.
        for r in range(1, 3 if dense else 9):
            radius = r * (2*h + 3*step)
            for k in range(8 if dense else 24):
                theta = (k // 2 + 1) * (1 if k % 2 else -1) * pi / (4 if dense else 12)
                yield x + radius*sin(theta), y + radius*cos(theta)
    if mode in ("auto", "outside"):
        lanes = sorted([left+w+step, right-w-step], key=lambda a: abs(a-x))
        levels = np.arange(bottom+h+step, top-h, 2*h+step)
        for yy in sorted(levels, key=lambda a: abs(a-y)):
            for xx in lanes:
                yield xx, yy


def _through(a, b, rect):
    """Does the open segment intersect the interior of a display rectangle?"""
    low, high = 0., 1.
    for i in (0, 1):
        d = b[i] - a[i]
        if abs(d) < 1e-8:
            if not rect[i] < a[i] < rect[i+2]:
                return False
            continue
        t, u = (rect[i]-a[i])/d, (rect[i+2]-a[i])/d
        low, high = max(low, min(t,u)), min(high, max(t,u))
        if high <= low:
            return False
    return True


def _cross(a, b, c, d):
    def side(p,q,r):
        return (q[0]-p[0])*(r[1]-p[1]) - (q[1]-p[1])*(r[0]-p[0])
    return side(a,b,c)*side(a,b,d)<0 and side(c,d,a)*side(c,d,b)<0


def _leader(renderer, ax, start, end):
    line = Line2D([start[0], end[0]], [start[1], end[1]], color="#203e52",
                  linewidth=.85, transform=IdentityTransform(),
                  path_effects=[pe.withStroke(linewidth=2.1, foreground="white")])
    line.set_figure(ax.figure)
    line.set_clip_box(ax.bbox)
    line.draw(renderer)


class _Layout(Artist):
    """One manager per axes, drawn just before the annotations, including savefig."""
    def __init__(self):
        super().__init__()
        self.entries = []
        self.markers = []
        self.set_zorder(7.9)
        self.set_in_layout(False)

    def draw(self, renderer):
        ax = self.axes
        scale = renderer.points_to_pixels(1)
        bounds = ax.bbox.extents
        grid = _Grid(40*scale)
        for item in ax.get_children():
            if isinstance(item, Legend) and item.get_visible():
                grid.add(item.get_window_extent(renderer).extents)
        for coords, radii in self.markers:
            for (x,y), radius in zip(ax.transData.transform(coords), radii):
                if ax.bbox.contains(x,y):
                    r = radius*scale
                    grid.add((x-r, y-r, x+r, y+r))
        dense = len(self.entries) > 400
        occupied, leaders = [], []
        anchors = np.empty((0,2)) if dense else ax.transData.transform(
            np.asarray([e.text.xy for e in self.entries if e.text.axes is ax]).reshape(-1,2))

        # Fixed entries remain obstacles, ties keep the input order.
        for entry in sorted(self.entries, key=lambda e: (e.mode != "fixed", -e.priority)):
            t = entry.text
            if t.axes is not ax:
                continue
            t.set_visible(True)
            t.set_position(entry.offset)
            t.set_color(entry.color)
            t.set_path_effects(entry.effects)
            anchor = ax.transData.transform(t.xy)
            if not ax.bbox.contains(*anchor):
                t.set_visible(False)
                continue
            rect = t.get_window_extent(renderer)
            x, y = rect.get_points().mean(axis=0)
            pad = (t.get_fontsize()*.25+1 if entry.boxed else 1.65)*scale
            w, h = rect.width/2+pad, rect.height/2+pad
            if entry.mode == "fixed":
                grid.add((x-w,y-h,x+w,y+h))
                continue
            best = None
            a, b = anchor
            nearby = anchors[(abs(anchors[:,0]-a)<w+2*scale) & (abs(anchors[:,1]-b)<h+2*scale)]
            for u,v in _positions(entry.mode,x,y,w,h,bounds,scale,dense):
                box = (u-w,v-h,u+w,v+h)
                if (box[0]<bounds[0] or box[1]<bounds[1] or box[2]>bounds[2]
                        or box[3]>bounds[3] or grid.blocked(box)):
                    continue
                end = (max(u-w,min(a,u+w)),max(v-h,min(b,v+h)))
                length = hypot(end[0]-a,end[1]-b)
                shifted = (u,v) != (x,y)
                if not shifted and entry.mode in ("auto","move") and len(nearby)>1 and entry.offset==(0,0):
                    continue
                if shifted and length < 3*scale:
                    continue
                penalty = 0
                if not dense:
                    if any(_through(start,stop,box) for start,stop in leaders):
                        continue
                    if shifted:
                        if any(_through(anchor,end,q) for q in occupied):
                            continue
                        penalty = sum(_cross(anchor,end,start,stop) for start,stop in leaders)
                if best is None or penalty < best[0]:
                    best = (penalty,box,u,v,end)
                if penalty == 0:
                    break
            if best is None:
                t.set_visible(False)
                continue
            _, box,u,v,end = best
            grid.add(box)
            occupied.append(box)
            if (u,v) != (x,y):
                t.set_position((entry.offset[0]+(u-x)/scale,entry.offset[1]+(v-y)/scale))
                t.set_color("#102e43")
                if not entry.boxed:
                    t.set_path_effects([pe.withStroke(linewidth=2.8, foreground="white")])
                leaders.append((anchor,end))
                _leader(renderer,ax,anchor,end)
        self.stale = False


def register(ax, annotations, data, mode, priority, sizes=None):
    if mode not in ("fixed","hide","move","auto","outside"):
        raise ValueError("label_layout must be fixed, hide, move, auto or outside.")
    if priority is not None and priority not in data:
        raise ValueError("Unknown label_priority column.")
    if not annotations and sizes is None:
        return
    manager = next((item for item in ax.artists if isinstance(item,_Layout)),None)
    if manager is None:
        if not annotations:
            return
        manager = ax.add_artist(_Layout())
    if sizes is not None and len(data):
        manager.markers.append((np.column_stack((data.geometry.x,data.geometry.y)),
                                np.sqrt(sizes)/2))
    if priority is not None:
        scores = data[priority].to_numpy(dtype=float,na_value=np.nan)
    for i, t in annotations:
        score = scores[i] if priority is not None else 0
        t.set_in_layout(False)
        manager.entries.append(_Entry(t,score if isfinite(score) else -np.inf,mode,
                                      t.get_position(),t.get_color(),t.get_path_effects(),
                                      t.get_bbox_patch() is not None))
