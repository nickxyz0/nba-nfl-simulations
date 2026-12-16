"""Entry point for the NBA-only app on Streamlit Community Cloud.

Streamlit won't deploy the same repo, branch and main file twice, so the NBA app points here instead of
streamlit_app.py. It is the same site with SITE_SPORTS defaulting to "nba" (a secret still overrides it).
"""
import os
import runpy
from pathlib import Path

os.environ.setdefault("SITE_SPORTS", "nba")
runpy.run_path(str(Path(__file__).with_name("streamlit_app.py")), run_name="__main__")
