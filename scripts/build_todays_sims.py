"""Prebuild today's NBA sims for the site's Today's Bets section.

Runs tonight's slate 10,000 times per game, exactly as the site would, with players ruled Out on ESPN's injury
report removed, and writes one compact file. The hosted site downloads it and only re-simulates a game whose Out
list has changed since, so "Show bets" doesn't have to run 10+ minutes of sims on the free server.
    python scripts/build_todays_sims.py --out dist
"""
from pathlib import Path
import argparse
import json
import os
import sys
import time

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="dist")
    parser.add_argument("--sims", type=int, default=10_000)
    args = parser.parse_args()
    out = (ROOT / args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT / "nba")
    sys.path.insert(0, str(ROOT / "nba"))
    import nba_data
    import nba_game_sim as sim
    import todays_bets as tb

    season = nba_data.current_season()
    events, games = sim.load_events(season - 1, season)
    league = sim.League(sim.label_free_throws(events), games, season)
    slate = tb.todays_games()
    print(f"{len(slate)} games today: {', '.join(slate.game)}")
    reports = {g: tb.injury_report(g) for g in slate.event_id}
    started = time.time()
    sims, _ = tb.prepare(league, slate, reports, n=args.sims, progress=lambda i, n, text: print(f"[{i + 1}/{n}] {text}",
                                                                                                flush=True))
    (out / "nba-sims.npz").write_bytes(tb.dump_sims(sims))
    (out / "nba-sims.json").write_text(json.dumps(dict(date=str(tb.today_eastern()), games=len(sims),
                                                       built_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))))
    print(f"Simulated {len(sims)} games in {time.time() - started:.0f} s; "
          f"{(out / 'nba-sims.npz').stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
