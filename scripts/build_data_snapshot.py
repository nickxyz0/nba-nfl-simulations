"""Build the data caches the hosted site needs and pack them for the `data-latest` release.

Runs the same loaders the apps call, so the hosted app finds warm caches instead of downloading
everything on its first visit. Run from the repository root:
    python scripts/build_data_snapshot.py nfl nba --out dist
"""
from pathlib import Path
import argparse
import datetime as dt
import json
import os
import sys
import tarfile
import traceback

ROOT = Path(__file__).resolve().parent.parent


def build_nfl():
    os.chdir(ROOT / "nfl")
    sys.path.insert(0, str(ROOT / "nfl"))
    import pandas as pd
    import nfl_model_pipeline as nfl
    import nfl_game_sim as sim
    config = json.loads(Path("nfl_weekly_config.json").read_text())
    season = config["season"]
    schedule = nfl.prepare_schedule(nfl.load_schedule(refresh=True), season, season)
    nfl.load_team_stats(range(2020, season + 1), refresh=False)
    nfl.load_team_stats([season], refresh=True)
    nfl.load_player_stats(range(2020, season), refresh=False)
    nfl.load_player_stats([season], refresh=True)
    sim.load_pbp(range(season - 3, season + 1), refresh_seasons=[season])
    sim.load_looks([season - 1, season], refresh_seasons=[season])
    sim.League.from_cache(season)  # fails here, not on the site, if anything is missing
    if not schedule.completed.all():
        week = int(schedule.loc[~schedule.completed, "week"].min())
        try:  # warms any remaining caches the pick uses; the result is thrown away
            nfl.predict_upcoming_week(ROOT / "nfl" / config["model_path"], season, week, refresh=False, log=False)
        except Exception as exc:
            print(f"NFL warm-up prediction skipped: {exc}")
    return ROOT / "nfl" / "data" / "nflverse"


def build_nba():
    os.chdir(ROOT / "nba")
    sys.path.insert(0, str(ROOT / "nba"))
    import nba_data
    import nba_game_sim as sim
    season = nba_data.current_season()
    nba_data.load_espn_season(season, refresh_schedule=True)
    events, games = sim.load_events(season - 1, season, refresh=True)
    sim.League(sim.label_free_throws(events), games, season)  # same build the app does
    import resource
    print(f"NBA ratings built; peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")
    return ROOT / "nba" / "data"


def pack(sport, folder, out):
    archive = out / f"{sport}-data.tar.gz"
    skip = {".snapshot.json"}
    with tarfile.open(archive, "w:gz", compresslevel=6) as tar:
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.name not in skip and not path.name.endswith((".download", ".snapshot")):
                tar.add(path, arcname=str(path.relative_to(ROOT)))
    print(f"{archive.name}: {archive.stat().st_size / 1e6:.1f} MB")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sports", nargs="+", choices=["nfl", "nba"])
    parser.add_argument("--out", default="dist")
    parser.add_argument("--manifest", default=None, help="previous manifest.json to carry forward")
    args = parser.parse_args()
    out = (ROOT / args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    if args.manifest and Path(args.manifest).exists():
        manifest = json.loads(Path(args.manifest).read_text())
    failed = []
    for sport in args.sports:
        try:
            folder = {"nfl": build_nfl, "nba": build_nba}[sport]()
            pack(sport, folder, out)
            manifest[sport] = {"built_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        except Exception:
            traceback.print_exc()
            failed.append(sport)
        os.chdir(ROOT)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if failed:
        sys.exit(f"Snapshot failed for: {', '.join(failed)} (other sports were still packed)")


if __name__ == "__main__":
    main()
