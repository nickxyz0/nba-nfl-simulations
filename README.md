# NFL and NBA ML Models and Game Simulators

Two sports analytics projects built in Python:

- **[NFL](nfl/)**: XGBoost machine learning model that predicts the winner of every NFL game, plus a play-by-play game simulator, running 20,000 simulations of a game to find the most typical game based on the simulation closest to the mean of the 20,000 possibilities.
- **[NBA](nba/)**: a play-by-play game simulator that simulates daily games 10,000 times and displays the most typical game closest to the mean of the 10,000 simulations. 

Each project has its own README that walks through how it works, step by step.

## Folder layout

```
nfl/                 NFL win-probability model and game simulator
  NFL Model.ipynb      the full modeling notebook, from raw scores to weekly picks
  NFL Game Simulator.ipynb
  nfl_model_pipeline.py, nfl_game_sim.py, nfl_app.py
  experiments/         scripts used to test model ideas (results in model_artifacts/)
  tests/
nba/                 NBA game simulator
  nba_data.py, nba_game_sim.py, nba_app.py, nba_backtest.py
  tests/
archive/             old notebook backups and coursework (not part of the projects)
```

## Tools

Python, pandas, NumPy, scikit-learn, XGBoost, Streamlit, and public data from nflverse, ESPN and NBA.com.

## Running it

```bash
python3.9 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Then follow the README inside `nfl/` or `nba/`. Commands are run from inside that project's folder.

## The hosted site

`streamlit_app.py` puts every sport in one Streamlit app, with one tab per sport, for hosting on
[Streamlit Community Cloud](https://share.streamlit.io) (free). The local launchers still work exactly as before.

- **Run it locally:** `.venv/bin/streamlit run streamlit_app.py`
- **Add a sport or tab:** write a page script (like `nba/nba_app.py`) and add one line to `SPORTS` in `streamlit_app.py`.
- **Data:** the `Data snapshot` GitHub Action (`.github/workflows/data-snapshot.yml`) rebuilds the NFL and NBA data
  caches every morning at 5 AM Eastern and publishes them to the `data-latest` release. The site downloads them on start,
  so it never has to fetch a whole season itself. Run it by hand from the Actions tab after big changes.
- **Python:** the site uses Python 3.11 with the same package versions as `requirements.txt` (`nba_api` is skipped there;
  the app does not use it).
- **Two apps:** NBA ratings and an NFL simulation together need more than the free tier's 2.7 GB of memory, so the
  site is two apps from this repo: one with main file `streamlit_app.py` and the secret `SITE_SPORTS = "nfl"`, and one
  with main file `nba_site.py` (NBA only; Streamlit won't deploy the same file twice). Add
  `SITE_LINKS = "NBA=<nba app url>"` (and the reverse) so each links to the other. On a host with more memory, use
  `streamlit_app.py` with no secrets for one app with both tabs.
- Saving pregame picks is only offered when you run the NFL app locally, since the site's disk is temporary.
