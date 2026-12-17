"""Today's Bets: the criteria math, slip rules and the sim/odds plumbing, without network access."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bets_criteria as crit  # noqa: E402
import todays_bets as tb  # noqa: E402


def test_blend_matches_dec16_castle_leg():
    # Stephon Castle U1.5 STL, Dec 16: sim 73%, market 67%, final 77%, EV +10% at -229
    over = crit.final_over("STL", .27, .33)
    assert 1 - over == pytest.approx(.765, abs=.005)
    assert (1 - over) * crit.decimal(-229) - 1 == pytest.approx(.099, abs=.005)


def test_market_is_weighted_log_odds_average_with_pinnacle_double():
    p_dk, p_pin = crit.no_vig_over(-110, -110), crit.no_vig_over(-150, 130)
    expected = crit.sigmoid((crit.logit(p_dk) + 2 * crit.logit(p_pin)) / 3)
    market, n = crit.market_over({"DK": (-110, -110), "pinnacle": (-150, 130)})
    assert n == 2 and market == pytest.approx(expected)


def test_sim_is_capped_and_other_coefficients_used():
    assert crit.final_over("AST", .95, .5) == crit.final_over("AST", .80, .5)
    assert crit.final_over("AST", .5, .5) == pytest.approx(crit.sigmoid(-0.0715))


def _row(game, player, stat, line, sim_over, sources):
    return dict(game=game, player=player, team="", stat=stat, line=line, sim_over=sim_over, sources=sources)


def test_qualifying_types():
    two = {"DK": (190, -240), "fanduel": (185, -235)}
    board = pd.DataFrame([
        _row("A @ B", "Steal70", "STL", 1.5, .25, two),           # under sim 75%
        _row("A @ B", "Steal65", "STL", 1.5, .35, two),           # under sim 65%
        _row("A @ B", "Steal55", "STL", 1.5, .45, two),           # under sim 55%: no
        _row("A @ B", "OneSource", "STL", 1.5, .25, {"DK": (190, -240)}),  # 1 source: no
        _row("A @ B", "AstUnder", "AST", 4.5, .35, {"DK": (140, -170), "kalshi": (135, -165)}),
        _row("A @ B", "AstUnderLowMkt", "AST", 4.5, .35, {"DK": (-130, 105), "kalshi": (-125, 100)}),
        _row("A @ B", "PraUnder", "PRA", 30.5, .25, {"DK": (130, -160), "kalshi": (125, -155)}),
        _row("A @ B", "PraOver", "PRA", 30.5, .80, {"DK": (-160, 130), "kalshi": (-155, 125)}),
    ])
    legs = crit.blend(board)
    kinds = legs.set_index(["player", "side"])["type"]
    assert kinds["Steal70", "under"] == "steal_u70"
    assert kinds["Steal65", "under"] == "steal_u60"
    assert kinds["Steal55", "under"] is None
    assert kinds["Steal70", "over"] is None  # never steal overs
    assert "OneSource" not in set(legs.loc[legs["type"].notna(), "player"])
    assert kinds["AstUnder", "under"] == "assist_u"
    assert kinds["AstUnderLowMkt", "under"] is None  # market under 55%
    assert kinds["PraUnder", "under"] == "pra_u"
    assert kinds["PraOver", "over"] is None  # never PRA overs


def _legs(n_games, per_game=3):
    rows = []
    for g in range(n_games):
        for k in range(per_game):
            rows.append(_row(f"G{g}", f"P{g}{k}", "STL", 1.5, .2 + .03 * k + .01 * g,
                             {"DK": (190 + 5 * g, -240 + 10 * k), "fanduel": (185, -235)}))
    return crit.blend(pd.DataFrame(rows))


def test_slips_use_three_different_games_and_players():
    slips = crit.build_slips(_legs(5))
    for name in ("Most probable", "Best value"):
        legs, summary = slips[name]
        assert legs.game.nunique() == 3 and legs.player.nunique() == 3
        assert summary["hit"] == pytest.approx(legs.final.prod())
        assert summary["payout"] == pytest.approx(25 * legs.price.map(crit.decimal).prod())
    assert slips["No steals"] is None  # all legs are steals: never pad a slip


def test_two_game_slate_allows_two_legs_per_game():
    legs, _ = crit.build_slips(_legs(2))["Most probable"]
    assert legs.game.value_counts().max() == 2


def test_most_probable_is_the_best_product():
    legs = _legs(4)
    chosen, summary = crit.build_slips(legs)["Most probable"]
    main = legs.loc[legs["type"].notna()]
    best = max(main.loc[main.game == g, "final"].max() for g in main.game.unique())
    assert chosen.final.max() == pytest.approx(best)


def _fake_sims():
    rng = np.random.default_rng(0)
    values = {s: {"e1": rng.poisson(1.0, 1000).astype(np.int16), "e2": rng.poisson(5, 1000).astype(np.int16)}
              for s in tb.STATS}
    return {"401": dict(event_id="401", game="BOS @ NYK", date="2026-12-17", home="NYK", away="BOS", n=1000,
                        names={"e1": "Derrick White", "e2": "Jalen Brunson"}, teams={"e1": "BOS", "e2": "NYK"},
                        minutes={"e1": 33.0, "e2": 36.0}, values=values, margin=rng.integers(-20, 20, 1000).astype(np.int16),
                        ruled_out=[], signature="")}


def test_sims_roundtrip_without_pickle():
    sims = _fake_sims()
    back = tb.load_sims(tb.dump_sims(sims))
    assert back["401"]["names"] == sims["401"]["names"]
    assert np.array_equal(back["401"]["values"]["STL"]["e1"], sims["401"]["values"]["STL"]["e1"])


def test_board_matches_by_id_and_name_and_drops_day_to_day():
    sims = _fake_sims()
    props = pd.DataFrame([
        dict(event_id="401", player="", athlete_id="1", stat="STL", line=1.5, over=190, under=-240, source="DK"),
        dict(event_id="401", player="Derrick White", athlete_id="", stat="STL", line=1.5, over=185, under=-235,
             source="fanduel"),
        dict(event_id="401", player="Jalen Brunson", athlete_id="", stat="AST", line=6.5, over=-110, under=-110,
             source="kalshi"),
    ])
    reports = {"401": pd.DataFrame(dict(team=["NYK"], athlete_id=["2"], name=["Jalen Brunson"],
                                        status=["Day-To-Day"], key=["e2"]))}
    board, skipped = tb.build_board(props, sims, reports)
    assert list(board.player) == ["Derrick White"] and skipped == ["Jalen Brunson"]
    row = board.iloc[0]
    assert set(row.sources) == {"DK", "fanduel"} and row.price_under == -240 and row.book_under == "DK"
    assert row.sim_over == pytest.approx((sims["401"]["values"]["STL"]["e1"] > 1.5).mean())
