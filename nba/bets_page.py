"""The "Today's Bets" section of the NBA page: a Show bets button that builds tonight's three $25 slips.

The work runs in a background thread so a phone can lock or reload without losing it, and the result is kept for
the day. Sims come prebuilt from the todays-sims GitHub workflow when available; a game is re-simulated here only
if its Out list has changed since. Odds are pulled fresh on every run.
"""
import os
import threading
import time
import urllib.request

import pandas as pd
import streamlit as st

import bets_criteria as crit
import bets_odds
import todays_bets as tb

SIMS_URL = (f"https://github.com/{os.environ.get('DATA_SNAPSHOT_REPO', 'nickxyz0/nba-nfl-simulations')}"
            "/releases/download/sims-latest/nba-sims.npz")  # published by .github/workflows/todays-sims.yml
REUSE_SECONDS = 15 * 60  # Show bets reuses a run this recent; Refresh always re-pulls
SLIP_NOTES = {
    "Most probable": "Highest hit chance (product of finals).",
    "Best value": "Highest EV.",
    "No steals": "Highest EV from non-steal legs.",
}


class Job:
    def __init__(self):
        self.lock = threading.Lock()
        self.thread = None
        self.progress = (0, 1, "")
        self.result = None
        self.error = None
        self.day = None
        self.sims = {}
        self.finished_at = None

    @property
    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def start(self, league, sources):
        with self.lock:
            if self.running:
                return
            self.error = None
            self.thread = threading.Thread(target=self._run, args=(league, sources), daemon=True)
            self.thread.start()

    def _say(self, i, n, text):
        self.progress = (i, n, text)

    def _prebuilt(self, day):
        try:
            request = urllib.request.Request(SIMS_URL, headers={"User-Agent": "sports-sim-site"})
            with urllib.request.urlopen(request, timeout=60) as response:
                sims = tb.load_sims(response.read())
            return {k: v for k, v in sims.items() if v.get("date") == str(day)}
        except Exception:
            return {}

    def _run(self, league, sources):
        try:
            day = tb.today_eastern()
            if self.day != day:
                self.day, self.sims, self.result = day, {}, None
            self._say(0, 1, "Loading tonight's games and injury reports")
            games = tb.todays_games(day)
            if games.empty:
                self.result = dict(empty=True, priced_at=pd.Timestamp.now(tz=tb.EASTERN))
                return
            reports = {g: tb.injury_report(g) for g in games.event_id}
            if not self.sims:
                self._say(0, len(games), "Downloading today's prebuilt sims")
                self.sims = self._prebuilt(day)
            sims, fresh = tb.prepare(league, games, reports, cached=self.sims, progress=self._say)
            self.sims.update(sims)
            self._say(len(games), len(games), "Pulling current odds")
            props, status = bets_odds.fetch_all(games, sources)
            self._say(len(games), len(games), "Blending and building slips")
            result = tb.finish(sims, games, reports, props, status)
            result["resimmed"] = fresh
            result["games"] = list(games.game)
            self.result = result
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            self.finished_at = time.time()


@st.cache_resource(show_spinner=False)
def _job():
    return Job()  # one per server, shared by every visitor, so the sims run once a day


def pct(p):
    return f"{100 * p:.0f}%"


def american(price):
    return f"{price:+.0f}"


def leg_line(r):
    side = "O" if r.side == "over" else "U"
    book = f" ({r.book})" if r.book else ""
    record = f" · record {r.record}" if isinstance(r.record, str) else " · not a qualifying type"
    return (f"**{r.player} {side}{r.line:g} {r.stat}** · {american(r.price)}{book}  \n"
            f"{r.game} · Sim {pct(r.sim)} · Market {pct(r.market)} · Final **{pct(r.final)}** · "
            f"EV {r.ev:+.0%}{record}")


def show_slip(name, slip):
    with st.container(border=True):
        st.markdown(f"#### {name}")
        st.caption(SLIP_NOTES[name])
        if slip is None:
            st.write("Nothing qualifies for this slip tonight.")
            return
        legs, s = slip
        for r in legs.itertuples():
            st.markdown(leg_line(r))
        price = f"{s['american']:+.0f}"
        st.markdown(f"Hit chance **{pct(s['hit'])}** (break-even {pct(s['break_even'])}) · "
                    f"\\$25 returns **\\${s['payout']:.0f}** ({price}) · EV {s['ev']:+.0%}")
        if not s["all_qualifying"]:
            st.warning("Not every leg is from a qualifying type.")


def show_result(result):
    if result.get("empty"):
        st.info("No NBA games left to tip today.")
        return
    st.caption(f"Priced {result['priced_at']:%I:%M %p} ET for {len(result['games'])} games. Recheck prices before "
               "betting; lines move.")
    for name, slip in result["slips"].items():
        show_slip(name, slip)
    ml = result["moneylines"]
    if len(ml):
        st.markdown("**Optional 4th leg (moneyline, sim 75%+ and market 70%+)**")
        for r in ml.itertuples():
            st.markdown(f"{r.pick} · {american(r.price)} · {r.game} · Sim {pct(r.sim)} · Market {pct(r.market)}")
    q = result["qualifying"]
    with st.expander(f"All qualifying legs ({len(q)})"):
        if q.empty:
            st.write("Nothing qualifies tonight.")
        else:
            table = q.assign(leg=q.player + " " + q.side.str[0].str.upper() + q.line.map("{:g}".format) + " " + q.stat,
                             type=q["type"].map(crit.TYPE_LABEL))
            for c in ("sim", "market", "final", "ev"):
                table[c] = 100 * table[c]
            st.dataframe(table[["game", "leg", "price", "book", "sim", "market", "final", "ev", "type", "record"]],
                         hide_index=True, width="stretch",
                         column_config={c: st.column_config.NumberColumn(c, format="%.0f%%")
                                        for c in ("sim", "market", "final")}
                         | {"ev": st.column_config.NumberColumn("EV", format="%+.0f%%"),
                            "price": st.column_config.NumberColumn("price", format="%+d")})
    sp = result["spreads"]
    with st.expander("Spreads (listed only; no proven edge, don't bet)"):
        if sp.empty:
            st.write("No spreads found.")
        else:
            table = sp.assign(home_covers=100 * sp.home_covers, away_covers=100 * sp.away_covers)
            st.dataframe(table[["game", "spread", "home_covers", "away_covers"]], hide_index=True, width="stretch",
                         column_config={"home_covers": st.column_config.NumberColumn("home covers (sim)", format="%.0f%%"),
                                        "away_covers": st.column_config.NumberColumn("away covers (sim)", format="%.0f%%")})
    with st.expander("Injury report adjustments and odds sources"):
        out = {g: names for g, names in result["ruled_out"].items() if names}
        st.markdown("**Ruled Out, removed from the sims:** " + (
            "; ".join(f"{g}: {', '.join(n)}" for g, n in out.items()) if out else "nobody"))
        st.markdown("**Day-to-day or questionable, kept off the lists:** " + (", ".join(result["day_to_day"]) or "nobody"))
        if result.get("resimmed"):
            st.markdown("**Simulated on the site just now (no prebuilt sim, or its Out list changed):** " + ", ".join(result["resimmed"]))
        st.markdown("**Odds sources:** " + " · ".join(f"{k}: {v}" for k, v in result["sources"].items()))


def render(league, sources=None):
    st.subheader("Today's Bets")
    job = _job()
    recent = (job.result is not None and job.day == tb.today_eastern() and job.finished_at
              and time.time() - job.finished_at < REUSE_SECONDS)
    if st.button("Show bets", type="primary", key="show_bets_button", disabled=job.running,
                 help="Tonight's three $25 slips from the sims and current odds, using your prop criteria."):
        st.session_state.show_bets = True
        if not recent:
            job.start(league, sources)
    if job.running:
        _live(job)
        return
    if not st.session_state.get("show_bets"):
        st.caption("Tonight's three $25 slips (most probable, best value, no steals), adjusted for the injury report.")
        return
    if job.error:
        st.error(f"Couldn't build tonight's bets: {job.error}")
    if job.result is not None:
        show_result(job.result)
        if st.button("Refresh odds and injuries", key="refresh_bets"):
            job.start(league, sources)
            st.rerun()


@st.fragment(run_every=3)
def _live(job):
    if not job.running:
        st.rerun()  # done: redraw the whole page with the slips
    i, n, text = job.progress
    st.progress(min(i / max(n, 1), 1.0), text=text or "Working…")
    st.caption("Takes a minute with prebuilt sims, longer if injuries changed. It keeps running if you leave; "
               "come back and tap Show bets to see it.")
