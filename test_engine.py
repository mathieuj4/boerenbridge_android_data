import random
from boerenbridge import *
from agents import RandomAgent, HeuristicAgent

cfg = Config()
cfg.validate()
assert len(cfg.deck()) == 32 and min(r for _, r in cfg.deck()) == 7
assert len(cfg.out_of_play()) == 20 and max(r for _, r in cfg.out_of_play()) == 6      # 2-6: not in the game, the trump indicator comes from here
Config(n_players=4, max_hand=8).validate()                                           # 4 x 8 = 32 fits exactly
assert len(round_schedule(8)) == 9 and len(round_schedule(10)) == 11
assert [n for n, _ in round_schedule(3)] == [1, 2, 3, 3]
assert [t for _, t in round_schedule(3)] == [True, True, True, False]

# scoring
assert score_round(3, 3, cfg) == 19 and score_round(0, 0, cfg) == 10
assert score_round(3, 5, cfg) == -6 and score_round(0, 4, cfg) == -12

# trick resolution
S, H, C = "S", "H", "C"
assert trick_winner([(0, (S, 10)), (1, (S, 12)), (2, (S, 7))], None) == 1
assert trick_winner([(0, (S, 10)), (1, (H, 6)), (2, (S, 14))], H) == 1      # trump beats ace
assert trick_winner([(0, (S, 10)), (1, (C, 14)), (2, (S, 7))], H) == 0      # off-suit non-trump loses
assert trick_winner([(0, (H, 8)), (1, (H, 9)), (2, (S, 14))], H) == 1
assert legal_cards([(S, 9), (H, 7)], [(1, (S, 6))]) == [(S, 9)]
assert len(legal_cards([(H, 9), (H, 7)], [(1, (S, 6))])) == 2

# full-match invariants across many random and heuristic matches
rng = random.Random(1)
hook_bound = 0
for m in range(300):
    agents = [RandomAgent(rng), HeuristicAgent(), RandomAgent(rng)] if m % 2 else [HeuristicAgent()] * 3
    scores, results = play_match(rng, agents, cfg, first_dealer=m % 3)
    assert len(results) == 11
    for r in results:
        assert sum(r.won) == r.n_cards
        if r.hook_forbidden is not None:
            hook_bound += 1
            assert sum(r.bids) != r.n_cards          # hook rule never violated
        elif r.n_cards >= cfg.hook_min_cards:
            pass                                      # forbidden value fell outside 0..n
        assert all(len(h) == r.n_cards for h in r.hands)
        assert r.points == [score_round(r.bids[s], r.won[s], cfg) for s in range(3)]
    assert sum(scores) == sum(sum(r.points) for r in results)
print(f"engine OK: 300 matches, hook rule held in all {hook_bound} bound rounds")


def test_player_counts_3_to_7():
    import random
    from boerenbridge import config_for, round_schedule, play_match, TABLE_RULES
    from agents import HeuristicAgent
    expect = {3: (32, 11), 4: (32, 9), 5: (36, 8), 6: (44, 8), 7: (52, 8)}
    for n in range(3, 8):
        cfg = config_for(n)
        assert (len(cfg.deck()), len(round_schedule(cfg.max_hand))) == expect[n], n
        scores, res = play_match(random.Random(n), [HeuristicAgent() for _ in range(n)], cfg, 0)
        assert len(res) == expect[n][1] and len(scores) == n


def test_recording_and_replay():
    """A logged game can be replayed decision by decision: every choice is legal and the trick counts match."""
    import os, random, tempfile
    os.environ["BB_LOGS"] = tempfile.mkdtemp()
    import bbstyle
    from boerenbridge import config_for, play_match, trick_winner
    from agents import HeuristicAgent
    for n in (3, 5):
        cfg = config_for(n)
        log = bbstyle.GameLog(n, cfg, 1, 0, [dict(kind="human", key=None)] + [dict(kind="bot", key="heuristic")] * (n - 1), 0)
        scores, res = play_match(random.Random(n), [HeuristicAgent() for _ in range(n)], cfg, 0)
        run = [0] * n
        for r in res:
            log.round(r, tuple(run))
            run = [a + b for a, b in zip(run, r.points)]
        log.end(scores)
    games = bbstyle.load_games(bbstyle.log_dir())
    assert len(games) == 2
    for g in games:
        cfg = bbstyle.cfg_of(g)
        for rnd in g["rounds"]:
            won = [0] * cfg.n_players
            plays = [(s, tuple(c)) for s, c in rnd["plays"]]
            for t in range(rnd["n_cards"]):
                won[trick_winner(plays[t * cfg.n_players:(t + 1) * cfg.n_players], rnd["trump"])] += 1
            assert won == rnd["won"]
            for d in bbstyle.replay_round(cfg, rnd):
                assert d["choice"] in d["view"].legal if d["kind"] == "play" else d["choice"] != d["view"].forbidden
    st = bbstyle.compute_stats(games)
    assert st["games"] == 2 and st["you"]["rounds"] == sum(len(g["rounds"]) for g in games)


test_player_counts_3_to_7()
print("player counts 3-7 OK")
test_recording_and_replay()
print("recording and replay OK")
