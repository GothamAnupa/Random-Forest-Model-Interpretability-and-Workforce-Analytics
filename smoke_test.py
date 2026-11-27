"""Headless smoke test: run every page of the app and fail on any exception."""
from streamlit.testing.v1 import AppTest

PAGES = ["1 · What is a random forest?", "2 · Watch it decide", "3 · What it learned", "4 · How good is it", "5 · Explore the data"]

for page in PAGES:
    at = AppTest.from_file("app.py", default_timeout=180)
    at.run()
    if at.exception:
        raise SystemExit(f"[{page}] load failed: {at.exception}")
    at.sidebar.radio[0].set_value(page).run()
    if at.exception:
        raise SystemExit(f"[{page}] render failed: {at.exception}")
    print(f"ok  {page:20s} "
          f"charts={len(at.get('arrow_vega_lite_chart'))} "
          f"metrics={len(at.metric)} tables={len(at.dataframe)}")

# Exercise the controls that change output, on the page that has them.
at = AppTest.from_file("app.py", default_timeout=180)
at.run()
at.sidebar.radio[0].set_value("2 · Watch it decide").run()
if at.exception:
    raise SystemExit(f"predict page failed: {at.exception}")
baseline = at.metric[0].value

at.sidebar.slider[0].set_value(0.15).run()
if at.exception:
    raise SystemExit(f"threshold slider failed: {at.exception}")
print(f"ok  threshold slider   votes={at.metric[0].value}")

ot = next((s for s in at.selectbox if s.label == "OverTime"), None)
if ot is None:
    raise SystemExit("OverTime selectbox missing from the predict page")
ot.set_value("Yes").run()
if at.exception:
    raise SystemExit(f"form input failed: {at.exception}")
print(f"ok  OverTime -> Yes     votes={at.metric[0].value} (was {baseline})")

# The tree viewer renders matplotlib; make sure it survives a redraw.
at2 = AppTest.from_file("app.py", default_timeout=180)
at2.run()
at2.slider[0].set_value(7).run()
if at2.exception:
    raise SystemExit(f"tree viewer failed: {at2.exception}")
print("ok  tree viewer")
print("\nall pages render clean")
