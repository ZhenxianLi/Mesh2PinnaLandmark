import importlib.util
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np

from pinna205 import folds
from pinna205.schema import SCHEMA

matplotlib.use("Agg")
REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("annotate", REPO / "tools" / "annotate.py")
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)


def test_study_ears_and_session_order():
    ears = an.study_ears()
    assert ears == an.study_ears() and len(ears) == 16
    assert len({e.rsplit("_", 1)[0] for e in ears}) == 16 and set(ears) <= set(folds.ears())
    assert sum(e.endswith("_left") for e in ears) == 8
    order = an.session_order(ears, "someone", 1)
    assert sorted(order) == sorted(ears) and order == an.session_order(ears, "someone", 1)
    assert order != an.session_order(ears, "someone", 2)


def test_tracer_states():
    t = an.Tracer()
    assert t.current == SCHEMA.names[0]
    t.add(1, 2)
    assert not t.close()                       # one point is not a contour
    t.add(3, 4)
    t.undo()
    t.add(5, 6)
    assert t.close() and t.current == SCHEMA.names[1]
    t.reopen()
    assert t.current == SCHEMA.names[0] and t.points == [[1.0, 2.0], [5.0, 6.0]]
    for _ in SCHEMA.names:
        t.add(0, 0)
        t.add(1, 1)
        t.close()
    assert t.complete and list(t.closed) == list(SCHEMA.names)
    t.add(9, 9)
    assert t.points == []


def test_window_events_drive_the_tracer():
    depth = np.full((160, 140), 0.08)
    depth[40:120, 30:110] += 0.01
    scheme = np.c_[np.linspace(20, 120, SCHEMA.n_landmarks), np.linspace(20, 140, SCHEMA.n_landmarks)]
    w = an.Window("pp02_left", depth, None, scheme)
    ax = w.draw_axes[0]
    for name in SCHEMA.names:
        for x in (10.0, 20.0, 30.0):
            w.on_click(SimpleNamespace(inaxes=ax, xdata=x, ydata=x, button=1))
        w.on_click(SimpleNamespace(inaxes=ax, xdata=0, ydata=0, button=3))
        w.on_key(SimpleNamespace(key="enter"))
    assert w.tracer.complete and all(len(v) == 2 for v in w.tracer.closed.values())
    w.on_key(SimpleNamespace(key="s"))
    assert w.saved
    rec = an.ear_record("pp02_left", 1, "someone", 1, w.tracer, "t0")
    assert rec["schema"] == SCHEMA.name and list(rec["contours"]) == list(SCHEMA.names)
