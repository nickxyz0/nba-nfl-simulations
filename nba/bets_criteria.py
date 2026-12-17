"""Nick's NBA PROP CRITERIA (records through Dec 14, 2026) as code: blend, qualifying legs and the three slips.

Pure functions on a board DataFrame, so they can be tested without odds or sims. Nothing here feeds the simulator:
sportsbook prices are only used to price legs and to blend with the sim after it has run.

A board row is one player prop at one line, with columns:
    game, player, team, stat (PTS, REB, AST, STL, PRA, PA, ...), line, sim_over (share of sims over the line),
    sources: {source_name: (over_american, under_american)} for every book/exchange that has that exact line,
    and optionally price_over / price_under (the American price to bet each side at).
"""
import itertools
import math

import numpy as np
import pandas as pd

STAKE = 25
LEGS = 3
SOURCE_WEIGHT = {"pinnacle": 2.0}  # every other source counts 1
SIM_CAP = (.20, .80)
COEF = {  # final = sigmoid(a + b*logit(sim over) + c*logit(market over)); under = 1 - over
    "STL": (0.0681, 0.3045, 1.3361),
    "other": (-0.0715, 0.2026, 0.9014),
}
# Graded record of each qualifying prop type (live since Nov 9), shown next to every leg.
RECORDS = {
    "steal_u70": "49-15 (77%)",
    "steal_u60": "105-45 (70%)",
    "assist_u": "128-88 (59%)",
    "pra_u": "28-13 (68%, small sample)",
    "assist_o": "220-135 (62%)",
}
TYPE_LABEL = {
    "steal_u70": "Steal under, sim 70%+", "steal_u60": "Steal under, sim 60-70%", "assist_u": "Assist under, sim 60%+",
    "pra_u": "PRA/PA under, sim 70%+", "assist_o": "Assist over, sim 60%+ (second tier)",
}


def logit(p):
    p = min(max(float(p), 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def decimal(american):
    american = float(american)
    return 1 + (american / 100 if american > 0 else 100 / -american)


def implied(american):
    return 1 / decimal(american)


def no_vig_over(over_american, under_american):
    """No-vig chance of the over from a two-sided price."""
    o, u = implied(over_american), implied(under_american)
    return o / (o + u)


def market_over(sources):
    """No-vig chance of the over at the exact line, averaged in log-odds (Pinnacle weight 2, others 1)."""
    pairs = [(SOURCE_WEIGHT.get(name.lower(), 1.0), no_vig_over(*prices))
             for name, prices in (sources or {}).items()
             if prices and None not in prices and not any(pd.isna(x) for x in prices)]
    if not pairs:
        return float("nan"), 0
    total = sum(w for w, _ in pairs)
    return sigmoid(sum(w * logit(p) for w, p in pairs) / total), len(pairs)


def final_over(stat, sim_over, market):
    a, b, c = COEF["STL" if stat == "STL" else "other"]
    sim = min(max(sim_over, SIM_CAP[0]), SIM_CAP[1])
    return sigmoid(a + b * logit(sim) + c * logit(market))


def blend(board):
    """One row per side with sim, market, final, price, EV and the leg's qualifying type (None if it doesn't qualify)."""
    rows = []
    for r in board.to_dict("records"):
        market, n_sources = market_over(r.get("sources"))
        if not n_sources:
            continue
        over = final_over(r["stat"], r["sim_over"], market)
        for side in ("over", "under"):
            price = r.get(f"price_{side}")
            if price is None or pd.isna(price):
                prices = [p[0 if side == "over" else 1] for p in r["sources"].values() if p]
                price = max((p for p in prices if p is not None and not pd.isna(p)), key=decimal, default=None)
            if price is None:
                continue
            sim = r["sim_over"] if side == "over" else 1 - r["sim_over"]
            mkt = market if side == "over" else 1 - market
            fin = over if side == "over" else 1 - over
            rows.append(dict(game=r["game"], player=r["player"], team=r.get("team", ""), stat=r["stat"], side=side,
                             line=r["line"], price=float(price), book=r.get(f"book_{side}", ""),
                             sim=sim, market=mkt, final=fin, ev=fin * decimal(price) - 1, n_sources=n_sources,
                             sources=",".join(sorted(r["sources"]))))
    legs = pd.DataFrame(rows, columns=["game", "player", "team", "stat", "side", "line", "price", "book", "sim",
                                       "market", "final", "ev", "n_sources", "sources"])
    legs["type"] = [leg_type(r) for r in legs.itertuples()]
    legs["record"] = legs["type"].map(RECORDS)
    return legs


def leg_type(r):
    """Which qualifying type a leg belongs to, or None. Never: steal overs, rebound overs, PRA overs."""
    if r.n_sources < 2:  # lists need 2+ sources
        return None
    if r.stat == "STL" and r.side == "under":
        return "steal_u70" if r.sim >= .70 else "steal_u60" if r.sim >= .60 else None
    if r.market < .55:  # non-steal legs: the sim must not overrule the market
        return None
    if r.stat == "AST" and r.side == "under" and r.sim >= .60:
        return "assist_u"
    if r.stat in ("PRA", "PA") and r.side == "under" and r.sim >= .70:
        return "pra_u"
    if r.stat == "AST" and r.side == "over" and r.sim >= .60 and r.ev >= -.03:
        return "assist_o"
    return None


def _best(pool, score, n_candidates=25):
    """The 3-leg combination with the highest score: one player per slip, 3 different games
    (on a 2-game slate, at most 2 legs per game)."""
    if pool.empty:
        return None
    key = pool.final if score == "hit" else pool.final * pool.price.map(decimal)
    pool = pool.assign(_key=key).sort_values("_key", ascending=False).drop_duplicates("player")
    pool = pool.head(n_candidates).reset_index(drop=True)
    if len(pool) < LEGS:
        return None
    max_per_game = 1 if pool.game.nunique() >= LEGS else 2
    best, best_value = None, -np.inf
    for idx in itertools.combinations(range(len(pool)), LEGS):
        legs = pool.loc[list(idx)]
        if legs.game.value_counts().max() > max_per_game:
            continue
        hit = legs.final.prod()
        value = hit if score == "hit" else hit * legs.price.map(decimal).prod() - 1
        if value > best_value:
            best, best_value = legs, value
    return None if best is None else best.drop(columns="_key").reset_index(drop=True)


def slip_summary(legs):
    price = legs.price.map(decimal).prod()
    hit = legs.final.prod()
    return dict(hit=hit, decimal=price, american=(price - 1) * 100 if price >= 2 else -100 / (price - 1),
                payout=STAKE * price, ev=hit * price - 1, break_even=1 / price,
                all_qualifying=bool(legs["type"].notna().all()))


def build_slips(legs):
    """The three $25 3-leg slips. Main lists use the qualifying types; assist overs are only for the no-steals slip."""
    main = legs.loc[legs["type"].isin(["steal_u70", "steal_u60", "assist_u", "pra_u"])]
    no_steals = legs.loc[legs["type"].isin(["assist_u", "pra_u", "assist_o"])]
    out = {}
    for name, pool, score in (("Most probable", main, "hit"), ("Best value", main, "ev"),
                              ("No steals", no_steals, "ev")):
        chosen = _best(pool, score)
        out[name] = None if chosen is None else (chosen, slip_summary(chosen))
    return out
