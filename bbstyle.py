"""Recording your games and describing how you play (standard library only).

* GameLog      writes one JSON-lines file per solo game (every round: deal, trump, bids, tricks, points)
* load_games   reads a folder of those files, or the single exported file
* replay_round rebuilds, from a logged round, exactly what each seat saw at every bid and every card
* compute_stats  the "My play" numbers: you against the bots that sat at your tables

The log is small on purpose: the deal and the order of play are enough to rebuild every decision, so
nothing about the screen or the timing is stored. Logging never raises: a failure to write a file must
not interrupt a game.
"""
import glob
import json
import os
import random
import time

from boerenbridge import BidView, Config, PlayView, legal_cards, trick_winner

VERSION = 1
CFG_FIELDS = ("n_players", "min_rank", "max_hand", "hook_min_cards", "correct_base", "per_trick", "miss_penalty")


# ------------------------------------------------------------------ files
def log_dir():
    d = os.environ.get("BB_LOGS")
    if not d:
        if os.name == "nt":
            d = os.path.join(os.environ.get("APPDATA") or os.path.expanduser("~"), "Boerenbridge", "logs")
        else:
            d = os.path.join(os.path.expanduser("~"), ".boerenbridge", "logs")
    os.makedirs(d, exist_ok=True)
    return d


def export_key():
    """A random key kept next to the logs; it lets another device on your Wi-Fi download the export."""
    p = os.path.join(log_dir(), "export.key")
    try:
        with open(p) as f:
            k = f.read().strip()
        if k:
            return k
    except OSError:
        pass
    k = "%016x" % random.SystemRandom().getrandbits(64)
    try:
        with open(p, "w") as f:
            f.write(k)
    except OSError:
        pass
    return k


class GameLog:
    def __init__(self, n, cfg, seed, me, seats, first_dealer):
        self.path = None
        try:
            stamp = time.strftime("%Y%m%d_%H%M%S")
            self.path = os.path.join(log_dir(), f"game_{stamp}_{random.randrange(16 ** 4):04x}.jsonl")
            self._w(dict(type="game", version=VERSION, id=os.path.basename(self.path)[:-6], time=time.strftime("%Y-%m-%dT%H:%M:%S"),
                         n=n, seed=seed, me=me, seats=seats, first_dealer=first_dealer,
                         cfg={k: getattr(cfg, k) for k in CFG_FIELDS}))
        except Exception:
            self.path = None

    def _w(self, rec):
        if not self.path:
            return
        try:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")
        except Exception:
            pass

    def round(self, res, scores_before):
        self._w(dict(type="round", i=res.round_index, n_cards=res.n_cards, trump=res.trump,
                     trump_card=list(res.trump_card) if res.trump_card else None, dealer=res.dealer,
                     scores_before=list(scores_before), bids=list(res.bids), won=list(res.won), points=list(res.points),
                     hands=[[list(c) for c in h] for h in res.hands], plays=[[s, list(c)] for s, c in res.plays],
                     hook_forbidden=res.hook_forbidden))

    def end(self, scores):
        self._w(dict(type="end", scores=list(scores), finished=True))


def load_games(path):
    """`path` is a folder of game_*.jsonl files, or one exported file. Returns [{header, rounds, end}]."""
    files = sorted(glob.glob(os.path.join(path, "game_*.jsonl"))) if os.path.isdir(path) else [path]
    games, cur = [], None
    for fn in files:
        try:
            with open(fn, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    t = r.get("type")
                    if t == "game":
                        cur = dict(header=r, rounds=[], end=None)
                        games.append(cur)
                    elif t == "round" and cur is not None:
                        cur["rounds"].append(r)
                    elif t == "end" and cur is not None:
                        cur["end"] = r
        except OSError:
            continue
    return [g for g in games if g["rounds"]]


def export_text():
    out = []
    for fn in sorted(glob.glob(os.path.join(log_dir(), "game_*.jsonl"))):
        try:
            with open(fn, encoding="utf-8") as f:
                out.append(f.read())
        except OSError:
            pass
    return "".join(out)


# ------------------------------------------------------------------ replay
def cfg_of(game):
    return Config(**game["header"]["cfg"])


def _card(c):
    return (c[0], int(c[1]))


def replay_round(cfg, rnd):
    """Yield every decision of one logged round, in the order it happened:
    dict(kind='bid'|'play', seat, view, choice). `view` is the engine's BidView / PlayView for that seat."""
    n, nc = cfg.n_players, rnd["n_cards"]
    hands = [[_card(c) for c in h] for h in rnd["hands"]]
    trump = rnd["trump"]
    tcard = _card(rnd["trump_card"]) if rnd["trump_card"] else None
    first = (rnd["dealer"] + 1) % n
    scores = tuple(rnd["scores_before"])
    bids_by_seat = rnd["bids"]
    bids = {}
    for k in range(n):
        seat = (first + k) % n
        forbidden = None
        if k == n - 1 and nc >= cfg.hook_min_cards:
            f = nc - sum(bids.values())
            if 0 <= f <= nc:
                forbidden = f
        v = BidView(seat, tuple(hands[seat]), nc, trump, tcard, dict(bids), n - 1 - k, forbidden, scores, rnd["i"], cfg)
        yield dict(kind="bid", seat=seat, view=v, choice=bids_by_seat[seat])
        bids[seat] = bids_by_seat[seat]
    bid_t = tuple(bids_by_seat)
    won = [0] * n
    played = []
    plays = [(s, _card(c)) for s, c in rnd["plays"]]
    for t in range(nc):
        trick = []
        for s, c in plays[t * n:(t + 1) * n]:
            legal = legal_cards(hands[s], trick)
            v = PlayView(s, tuple(hands[s]), tuple(legal), tuple(trick), trump, bid_t, tuple(won), tuple(played),
                         nc, nc - t, cfg, tcard)
            yield dict(kind="play", seat=s, view=v, choice=c)
            hands[s].remove(c)
            trick.append((s, c))
            played.append((s, c))
        won[trick_winner(trick, trump)] += 1


# ------------------------------------------------------------------ "My play" numbers
def _seat_groups(game):
    """seat -> 'you' | 'bot:<key>' | 'friend' (a second human; games with friends are not logged)."""
    out = {}
    for i, s in enumerate(game["header"]["seats"]):
        out[i] = "you" if i == game["header"]["me"] else ("bot:" + str(s.get("key"))) if s.get("kind") == "bot" else "other"
    return out


def _bucket(nc):
    return "1-2 cards" if nc <= 2 else ("3-5 cards" if nc <= 5 else "6+ cards")


def _acc():
    return dict(rounds=0, points=0.0, exact=0, over=0, under=0, bid_minus_won=0.0, bid_minus_est=0.0,
                leads_trump_rounds=0, leads_trump=0, leads_side=0, leads_side_high=0, bucket={}, notrump=[0, 0.0],
                last_bidder=[0, 0.0], first_bidder=[0, 0.0])


def compute_stats(games):
    from agents import HeuristicAgent
    heur = HeuristicAgent()
    A = {"you": _acc(), "bots": _acc()}
    per_bot = {}
    solo = 0
    for g in games:
        if g["header"].get("me") is None:
            continue
        solo += 1
        cfg = cfg_of(g)
        grp = _seat_groups(g)
        for rnd in g["rounds"]:
            first = (rnd["dealer"] + 1) % cfg.n_players
            est = {}
            for d in replay_round(cfg, rnd):
                gname = grp[d["seat"]]
                if gname == "other":
                    continue
                a = A["you" if gname == "you" else "bots"]
                if d["kind"] == "bid":
                    est[d["seat"]] = heur.estimate(d["view"])
                elif not d["view"].trick:                       # a lead
                    suit, rank = d["choice"]
                    istrump = rnd["trump"] is not None and suit == rnd["trump"]
                    if rnd["trump"] is not None:
                        a["leads_trump_rounds"] += 1
                        a["leads_trump"] += istrump
                    if not istrump:
                        a["leads_side"] += 1
                        a["leads_side_high"] += rank >= 13
            for seat in range(cfg.n_players):
                gname = grp[seat]
                if gname == "other":
                    continue
                a = A["you" if gname == "you" else "bots"]
                b, w, p = rnd["bids"][seat], rnd["won"][seat], rnd["points"][seat]
                a["rounds"] += 1
                a["points"] += p
                a["exact"] += b == w
                a["over"] += b > w
                a["under"] += b < w
                a["bid_minus_won"] += b - w
                a["bid_minus_est"] += b - est.get(seat, b)
                bk = a["bucket"].setdefault(_bucket(rnd["n_cards"]), [0, 0.0])
                bk[0] += 1
                bk[1] += p
                if rnd["trump"] is None:
                    a["notrump"][0] += 1
                    a["notrump"][1] += p
                k = (seat - first) % cfg.n_players
                tgt = a["last_bidder"] if k == cfg.n_players - 1 else (a["first_bidder"] if k == 0 else None)
                if tgt is not None:
                    tgt[0] += 1
                    tgt[1] += p
                if gname != "you":
                    pb = per_bot.setdefault(gname[4:], [0, 0.0, 0])
                    pb[0] += 1
                    pb[1] += p
                    pb[2] += b == w
    return dict(games=solo, rounds=A["you"]["rounds"], you=_finish(A["you"]), bots=_finish(A["bots"]),
                per_bot={k: dict(rounds=v[0], avg_points=v[1] / v[0], exact=v[2] / v[0]) for k, v in per_bot.items() if v[0]})


def _finish(a):
    r = a["rounds"]
    if not r:
        return None
    div = lambda x, y: (x / y) if y else None
    misses = a["over"] + a["under"]
    return dict(
        rounds=r, avg_points=a["points"] / r, exact_rate=a["exact"] / r,
        bid_minus_won=a["bid_minus_won"] / r, bid_minus_est=a["bid_minus_est"] / r,
        overbid_share_of_misses=div(a["over"], misses),
        lead_trump_rate=div(a["leads_trump"], a["leads_trump_rounds"]),
        high_side_lead_rate=div(a["leads_side_high"], a["leads_side"]),
        notrump_avg_points=div(a["notrump"][1], a["notrump"][0]),
        last_bidder_avg_points=div(a["last_bidder"][1], a["last_bidder"][0]),
        first_bidder_avg_points=div(a["first_bidder"][1], a["first_bidder"][0]),
        by_size={k: dict(rounds=v[0], avg_points=v[1] / v[0]) for k, v in sorted(a["bucket"].items())},
    )
