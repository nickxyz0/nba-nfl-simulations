"""Today's NBA player-prop prices from every source the site can reach, in one long table.

Each source is a function (games) -> DataFrame with columns
    event_id, player, athlete_id (ESPN id or ""), stat, line, over, under, source
where over/under are American prices for the exact line. A source that fails is reported and skipped; the blend
only uses lines that two or more sources quote. Keys come from Streamlit secrets or environment variables and are
never stored in the repository.
"""
import json
import os
import re
import time
import urllib.request

import pandas as pd

import nba_data

COLUMNS = ["event_id", "player", "athlete_id", "stat", "line", "over", "under", "source"]
ESPN_ODDS = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/events/{e}/competitions/{e}/odds"
ESPN_PROP_TYPES = {"Total Points": "PTS", "Total Rebounds": "REB", "Total Assists": "AST", "Total Steals": "STL",
                   "Total Points and Rebounds": "PR", "Total Points and Assists": "PA",
                   "Total Assists and Rebounds": "RA", "Total Points, Rebounds, and Assists": "PRA"}


def secret(name):
    """A Streamlit secret or, failing that, an environment variable ("" when neither is set)."""
    try:
        import streamlit as st
        value = st.secrets.get(name)
    except Exception:
        value = None
    return str(value if value is not None else os.environ.get(name, "")).strip()


def get_json(url, headers=None, timeout=30):
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json",
                                                   **(headers or {})})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def draftkings_espn(games):
    """DraftKings player props as published in ESPN's public odds feed (provider 100). Same feed as
    nba_lines_backtest.py."""
    rows = []
    for event in games.event_id:
        page, pages, raw = 1, 1, []
        while page <= pages:
            data = json.loads(nba_data._get(ESPN_ODDS.format(e=event) + f"/100/propBets?limit=500&page={page}"))
            pages = data.get("pageCount", 1)
            for item in data.get("items", []):
                stat = ESPN_PROP_TYPES.get(item.get("type", {}).get("name"))
                athlete = re.search(r"athletes/(\d+)", item.get("athlete", {}).get("$ref", ""))
                if stat and athlete:
                    odds = item.get("odds", {})
                    raw.append((athlete.group(1), stat, odds.get("total", {}).get("value"),
                                odds.get("american", {}).get("value")))
            page += 1
            time.sleep(.1)
        frame = pd.DataFrame(raw, columns=["athlete", "stat", "line", "price"])
        frame["line"] = pd.to_numeric(frame.line, errors="coerce")
        frame["price"] = pd.to_numeric(frame.price, errors="coerce")
        for (athlete, stat), group in frame.groupby(["athlete", "stat"], sort=False):
            # the feed lists the over first, then the under, for each athlete and prop
            if len(group) == 2 and group.line.notna().all() and group.price.notna().all():
                rows.append(dict(event_id=event, player="", athlete_id=athlete, stat=stat, line=group.line.iloc[0],
                                 over=group.price.iloc[0], under=group.price.iloc[1], source="DK"))
    return pd.DataFrame(rows, columns=COLUMNS)


# Name -> fetch function. More sources (FanDuel, Pinnacle, Kalshi, Polymarket, The Odds API) are added here.
SOURCES = {"DK": draftkings_espn}


def fetch_all(games, sources=None):
    """Every source's props for these games, plus a status line per source."""
    frames, status = [], {}
    for name, fetch in (sources or SOURCES).items():
        try:
            frame = fetch(games)
            frames.append(frame)
            status[name] = f"{len(frame)} lines"
        except Exception as exc:  # one source failing never blocks the rest
            status[name] = f"failed ({type(exc).__name__}: {str(exc)[:80]})"
    props = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)
    return props, status
