"""Today's Bets: tonight's NBA slate simulated 10,000 times per game, priced against the books, and turned into
the three $25 slips from Nick's PROP CRITERIA (see bets_criteria.py).

The simulation is the same one the game page runs (same rotations, starters and engine). Injury report handling:
players ruled Out are dropped from the sims; every other listed player (day-to-day, questionable...) stays in the
sims but is kept off the lists. Sportsbook prices never feed the sim; they are only used to price and blend.
"""
import io
import json

import numpy as np
import pandas as pd

import bets_criteria as crit
import bets_odds
import nba_data
import nba_game_sim as sim

N_SIMS = 10_000
STATS = ("STL", "AST", "PRA", "PA")  # the only props that can make a list
EASTERN = "America/New_York"


def today_eastern():
    return pd.Timestamp.now(tz=EASTERN).date()


def todays_games(day=None):
    """Tonight's games that haven't tipped yet."""
    day = day or today_eastern()
    board = json.loads(nba_data._get(nba_data.ESPN_SCOREBOARD.format(date=day.strftime("%Y%m%d"))))
    rows = []
    for event in board.get("events", []):
        competition = event["competitions"][0]
        teams = {c["homeAway"]: c["team"]["abbreviation"] for c in competition["competitors"]}
        rows.append(dict(event_id=str(event["id"]), tip=pd.Timestamp(event["date"]).tz_convert(EASTERN),
                         status=event["status"]["type"]["name"],
                         home=sim.ESPN_TEAM.get(teams["home"], teams["home"]),
                         away=sim.ESPN_TEAM.get(teams["away"], teams["away"])))
    games = pd.DataFrame(rows, columns=["event_id", "tip", "status", "home", "away"])
    games["game"] = games.away + " @ " + games.home
    return games.loc[games.status.eq("STATUS_SCHEDULED")].sort_values("tip").reset_index(drop=True)


def injury_report(event_id):
    """ESPN's injury report for one game: team, athlete_id, name, status."""
    try:
        report = nba_data.espn_injuries(nba_data.espn_summary(event_id, refresh=True))
    except Exception:
        report = pd.DataFrame()
    if report.empty:
        return pd.DataFrame(columns=["team", "athlete_id", "name", "status"])
    report["team"] = report.team.map(lambda a: sim.ESPN_TEAM.get(a, a))
    report["key"] = "e" + report.athlete_id.astype(str)
    return report


def game_setup(league, team, ruled_out):
    """Players and starters as the game page defaults them: the 10-man rotation minus anyone ruled Out (topped
    up to the 8 the sim needs from the rest of the roster), and the most frequent recent starters."""
    everyone, _ = sim.team_roster(league, team, recent_games=10)
    rotation = sim.rotation_players(league, team)
    available = [k for k in rotation if k not in ruled_out]
    for k in everyone:  # with several players out, fill to 8 from the rest of the roster by recent minutes
        if len(available) >= 8:
            break
        if k not in ruled_out and k not in available:
            available.append(k)
    out = [k for k in everyone if k not in available]
    players, starters = sim.team_roster(league, team, out=out, recent_games=10)
    players = [k for k in players if k in available]
    return players, starters[:5]


def simulate(league, game, report, n=N_SIMS):
    """Run one game and keep only what the slips need, so memory stays small: each player's simulated
    STL/AST/PRA/PA per game, plus the margin for spreads."""
    ruled_out = set(report.loc[report.status.eq("Out"), "key"])
    home_players, home_starters = game_setup(league, game.home, ruled_out)
    away_players, away_starters = game_setup(league, game.away, ruled_out)
    if min(len(home_players), len(away_players)) < 8 or min(len(home_starters), len(away_starters)) < 5:
        raise ValueError("not enough available players to simulate")
    result = sim.simulate_game(league, game.home, game.away, home_players, away_players, home_starters,
                               away_starters, date=game.tip.tz_localize(None).normalize(), n=n)
    samples, info = sim.prop_samples(result)
    values = {stat: {k: samples[stat][k].to_numpy(np.int16) for k in samples[stat].columns} for stat in STATS}
    margin = (result.games.home_score - result.games.away_score).to_numpy(np.int16)
    return dict(event_id=game.event_id, game=game.game, date=str(game.tip.date()), home=game.home, away=game.away, n=n,
                names=info.name.to_dict(), teams=info.team.to_dict(), minutes=info.MIN.to_dict(), values=values,
                margin=margin, ruled_out=sorted(report.loc[report.status.eq("Out"), "name"]))


def out_signature(report):
    """Who is ruled Out for a game; a game is re-simulated when this changes."""
    return ",".join(sorted(report.loc[report.status.eq("Out"), "key"]))


def prepare(league, games, reports, cached=None, n=N_SIMS, progress=None):
    """Sims for every game, reusing a cached sim when the game's Out list hasn't changed since it ran."""
    cached = cached or {}
    sims, fresh = {}, []
    for i, game in enumerate(games.itertuples()):
        report = reports[game.event_id]
        old = cached.get(game.event_id)
        if old is not None and old.get("signature") == out_signature(report) and old.get("n") == n:
            sims[game.event_id] = old
            continue
        if progress:
            progress(i, len(games), f"Simulating {game.game} ({n:,} games)")
        try:
            sims[game.event_id] = dict(simulate(league, game, report, n), signature=out_signature(report))
            fresh.append(game.game)
        except Exception as exc:
            if progress:
                progress(i, len(games), f"Skipped {game.game}: {exc}")
    return sims, fresh


def dump_sims(sims):
    """Bytes for a set of sims (npz arrays plus JSON metadata, no pickle) so a scheduled job can prebuild them."""
    arrays, meta = {}, {}
    for event, s in sims.items():
        players = sorted(s["names"])
        meta[event] = {k: v for k, v in s.items() if k not in ("values", "margin")} | {"players": players}
        arrays[f"{event}__margin"] = s["margin"]
        for stat in STATS:
            arrays[f"{event}__{stat}"] = np.stack([s["values"][stat].get(k, np.zeros(s["n"], np.int16))
                                                   for k in players]) if players else np.zeros((0, s["n"]), np.int16)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, __meta__=np.frombuffer(json.dumps(meta).encode(), np.uint8), **arrays)
    return buffer.getvalue()


def load_sims(payload):
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        meta = json.loads(data["__meta__"].tobytes())
        sims = {}
        for event, m in meta.items():
            players = m.pop("players")
            values = {stat: dict(zip(players, data[f"{event}__{stat}"])) for stat in STATS}
            sims[event] = dict(m, values=values, margin=data[f"{event}__margin"])
    return sims


def _match(props, sims):
    """Attach each priced line to a simulated player: by ESPN athlete id when the source has one, else by name."""
    by_name = {}
    for s in sims.values():
        for key, name in s["names"].items():
            by_name[(s["event_id"], sim.normalize_name(name))] = key
    keys = []
    for r in props.itertuples():
        if r.athlete_id:
            keys.append("e" + str(r.athlete_id))
        else:
            keys.append(by_name.get((str(r.event_id), sim.normalize_name(r.player))))
    return props.assign(key=keys)


def build_board(props, sims, reports):
    """One row per player, prop and exact line with the sim's over chance and every source's two-sided price."""
    props = _match(props.loc[props.stat.isin(STATS)].copy(), sims)
    listed = {k for r in reports.values() for k, s in zip(r.key, r.status) if s != "Out"}  # day-to-day etc.
    rows, skipped = [], set()
    for (event, key, stat, line), group in props.dropna(subset=["key"]).groupby(
            ["event_id", "key", "stat", "line"], sort=False):
        s = sims.get(str(event))
        if s is None or key not in s["values"][stat]:
            continue
        if key in listed:
            skipped.add(s["names"][key])
            continue
        values = s["values"][stat][key]
        group = group.drop_duplicates("source")
        sources = {r.source: (r.over, r.under) for r in group.itertuples()}
        dk = sources.get("DK")
        best_over = max(group.itertuples(), key=lambda r: crit.decimal(r.over))
        best_under = max(group.itertuples(), key=lambda r: crit.decimal(r.under))
        rows.append(dict(game=s["game"], player=s["names"][key], team=s["teams"][key], stat=stat, line=float(line),
                         sim_over=float((values > line).mean()), sources=sources,
                         # bet at DraftKings when it has the line (as on the nightly board), else the best price
                         price_over=dk[0] if dk else best_over.over, price_under=dk[1] if dk else best_under.under,
                         book_over="DK" if dk else best_over.source, book_under="DK" if dk else best_under.source))
    return pd.DataFrame(rows), sorted(skipped)


def spreads(sims, games):
    """DraftKings spread per game with the sim's cover chance. Listed only; the criteria don't bet spreads."""
    rows = []
    for g in games.itertuples():
        s = sims.get(g.event_id)
        if s is None:
            continue
        try:
            summary = nba_data.espn_summary(g.event_id, refresh=True)
            line = next((p for p in summary.get("pickcenter", []) if p.get("provider", {}).get("name") == "DraftKings"),
                        None)
        except Exception:
            line = None
        if not line or line.get("spread") is None:
            continue
        home_line = float(line["spread"])  # ESPN quotes the home team's spread
        adjusted = s["margin"] + home_line
        home_ml = (line.get("homeTeamOdds") or {}).get("moneyLine")
        away_ml = (line.get("awayTeamOdds") or {}).get("moneyLine")
        p_home = float((s["margin"] > 0).mean())
        market_home = crit.no_vig_over(home_ml, away_ml) if home_ml and away_ml else np.nan
        rows.append(dict(game=g.game, spread=f"{g.home} {home_line:+g}", home_covers=float((adjusted > 0).mean()),
                         away_covers=float((adjusted < 0).mean()), home=g.home, away=g.away, home_ml=home_ml,
                         away_ml=away_ml, sim_home_win=p_home, market_home_win=market_home))
    return pd.DataFrame(rows)


def moneyline_legs(lines):
    """Optional 4th leg only: a side with sim 75%+ and market 70%+."""
    legs = []
    for r in lines.itertuples():
        for team, sim_p, mkt, price in ((r.home, r.sim_home_win, r.market_home_win, r.home_ml),
                                        (r.away, 1 - r.sim_home_win, 1 - r.market_home_win, r.away_ml)):
            if price is not None and not pd.isna(mkt) and sim_p >= .75 and mkt >= .70:
                legs.append(dict(game=r.game, pick=f"{team} ML", price=float(price), sim=sim_p, market=mkt))
    return pd.DataFrame(legs)


def finish(sims, games, reports, props, status):
    """Everything the page shows, from finished sims and freshly pulled prices."""
    board, _ = build_board(props, sims, reports) if len(props) else (pd.DataFrame(), [])
    day_to_day = sorted({f"{n} ({s})" for r in reports.values() for n, s in zip(r.name, r.status) if s != "Out"})
    legs = crit.blend(board) if len(board) else crit.blend(pd.DataFrame(columns=["game", "player", "stat", "line",
                                                                                    "sim_over", "sources"]))
    lines = spreads(sims, games)
    return dict(legs=legs, qualifying=legs.loc[legs["type"].notna()].sort_values("final", ascending=False),
                slips=crit.build_slips(legs), spreads=lines, moneylines=moneyline_legs(lines) if len(lines) else
                pd.DataFrame(), sources=status, day_to_day=day_to_day,
                ruled_out={s["game"]: s["ruled_out"] for s in sims.values()},
                priced_at=pd.Timestamp.now(tz=EASTERN))
