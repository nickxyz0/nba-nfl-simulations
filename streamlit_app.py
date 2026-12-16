"""The public site: every sport in one Streamlit app, one tab per page.

Run locally with `streamlit run streamlit_app.py`. Streamlit Community Cloud uses this file as the
entry point. Each sport's page is its own script (nfl/nfl_app.py, nba/nba_app.py), unchanged in
what it predicts; to add a sport, write its page script and add one st.Page line below.
"""
from pathlib import Path
import os
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parent
for folder in ("nfl", "nba"):
    if str(ROOT / folder) not in sys.path:
        sys.path.insert(0, str(ROOT / folder))  # the page scripts import their modules by bare name
os.environ["SPORTS_SITE_PUBLIC"] = "1"  # pages hide local-only controls (like saving picks) on the site

from webapp import data_snapshot, mobile  # noqa: E402


def setting(name):
    """A Streamlit secret (as set in the Cloud app settings) or, failing that, an environment variable."""
    try:
        value = st.secrets.get(name)
    except Exception:  # no secrets file, e.g. running locally
        value = None
    return str(value if value is not None else os.environ.get(name, ""))


# One line per sport: (page script, tab title, icon). Add NBA shot charts, NHL, etc. here.
SPORTS = {
    "nfl": ("nfl/nfl_app.py", "NFL", "🏈"),
    "nba": ("nba/nba_app.py", "NBA", "🏀"),
}
# On Streamlit's free tier (2.7 GB) NBA and NFL together don't fit in memory, so the site runs as two apps from
# this repo. Each sets SITE_SPORTS (a top-level Streamlit secret or env var), e.g. "nfl", and
# SITE_LINKS, e.g. "NBA=https://your-nba-app.streamlit.app", to link to the other. Unset, every sport is served.
wanted = [key.strip() for key in setting("SITE_SPORTS").split(",") if key.strip() in SPORTS] or list(SPORTS)
PAGES = {key: st.Page(SPORTS[key][0], title=SPORTS[key][1], icon=SPORTS[key][2], url_path=key,
                      default=index == 0) for index, key in enumerate(wanted)}

page = st.navigation(list(PAGES.values()), position="top")
links = [item.split("=", 1) for item in setting("SITE_LINKS").split(",") if "=" in item]
if links:
    st.markdown(" · ".join(f"[{label.strip()} →]({url.strip()})" for label, url in links))
sport = next(key for key, value in PAGES.items() if value is page)

with st.spinner("Loading the latest game data…"):
    try:
        data_snapshot.ensure(sport)  # cheap after the first visit: checks GitHub at most every few hours
    except Exception as exc:  # never block the page on the snapshot; the loaders can fetch on their own
        st.toast(f"Using live downloads ({type(exc).__name__}).")

mobile.apply(replay_phone_height={"nfl": 1720, "nba": 760}.get(sport))
page.run()
