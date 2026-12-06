"""Play Boerenbridge against the bots, or with friends on the same Wi-Fi, in a browser.

    python3 play.py            # then open http://localhost:8000  (opens automatically)
    python3 play.py --port 8123 --no-browser --local-only

3 to 7 players. Friends open the address printed at start-up (http://<your-ip>:8000) on their own phones/PCs.

Standard library only (plus the project files next to this one). The engine runs in a worker thread;
the browser polls /api/state and answers prompts through /api/bid, /api/play and /api/next.
"""
import argparse, json, os, random, secrets, socket, sys, threading, time, traceback, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.environ.get("BB_DATA") or getattr(sys, "_MEIPASS", HERE)          # where ui/ lives (inside the bundle when run as the .exe)
sys.path.insert(0, HERE)
from boerenbridge import Agent, Config, play_match, round_schedule, trick_winner, config_for, TABLE_RULES, SUITS
from agents import HeuristicAgent, RandomAgent
from opponents import BoldHeuristic, NoisyHeuristic
from ismcts import ISMCTSAgent
import bbstyle

MAX_PLAYERS = 7
EXTRA_IPS = []          # the Android wrapper can add the phone's Wi-Fi address here

# key -> (label, description, factory(seed))
BOTS = {
    "random":    ("Random", "Plays any legal card, bids anything legal.", lambda s: RandomAgent(random.Random(s))),
    "heuristic": ("Heuristic", "Hand-tuned rules: bids the rounded sum of card strengths, then plays to hit its bid. Underbids a lot.",
                  lambda s: HeuristicAgent()),
    "bold":      ("Bold heuristic", "The heuristic, but bids one trick too many.", lambda s: BoldHeuristic(1.0)),
    "noisy":     ("Noisy heuristic", "The heuristic, but plays a random legal card 35% of the time.", lambda s: NoisyHeuristic(0.35, s)),
    "ismcts-fast": ("ISMCTS (fast)", "Search bot, 100 simulations per card, 400 per bid. Near-instant.",
                    lambda s: ISMCTSAgent(play_iters=100, bid_iters=400, seed=s)),
    "ismcts":    ("ISMCTS", "Search bot as in the notebook: 300 simulations per card, 1000 per bid.",
                  lambda s: ISMCTSAgent(play_iters=300, bid_iters=1000, seed=s)),
    "ismcts-adaptive": ("ISMCTS adaptive", "ISMCTS that learns how YOU bid and play during the game and conditions on your bids (section 6.6). The strongest version.",
                        lambda s: ISMCTSAgent(play_iters=300, bid_iters=1000, seed=s, infer_bids=True, adapt=True)),
    "ismcts-max": ("ISMCTS adaptive (max)", "Adaptive bot with 1000 simulations per card and 3000 per bid. Slower (a second or two per move).",
                   lambda s: ISMCTSAgent(play_iters=1000, bid_iters=3000, seed=s, infer_bids=True, adapt=True)),
}



class GameAborted(Exception):
    pass


def lan_ips():
    ips = set(EXTRA_IPS)
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))            # no packet is sent; this only picks the outgoing interface
        ips.add(s.getsockname()[0]); s.close()
    except Exception:
        pass
    try:
        for ai in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(ai[4][0])
    except Exception:
        pass
    return sorted(i for i in ips if not i.startswith("127.") and not i.startswith("169.254.") and i != "0.0.0.0")


class Game:
    """A table of n seats. Each seat is a human (own token, own hand/prompt) or a bot.
    status: lobby -> running -> finished | error | closed."""

    def __init__(self, n, seats, pace, seed, record=False):
        self.record, self.log = record, None
        self.n, self.cfg = n, config_for(n)
        self.seats = seats                         # [{"kind": "human"|"bot", "key", "name", "token"}]
        self.cv = threading.Condition()
        self.pace, self.aborted, self.seed = pace, False, seed
        self.host_token = secrets.token_hex(8)
        self.inbox, self.prompts, self.hands, self.replaced = {}, {}, {}, set()
        self.rng = random.Random(seed)
        self.names = []
        self.agents = []
        self.s = dict(status="lobby", n=n, names=[], n_rounds=len(round_schedule(self.cfg.max_hand)), leader=None,
                      round_index=-1, n_cards=0, trump=None, trump_card=None, dealer=None, bids={},
                      trick=[], trick_winner=None, tricks_won=[0] * n, scores=[0] * n,
                      thinking=None, round_result=None, history=[], error=None, turn=None, final=None, seq=0,
                      waiting_next=[], deck_info=dict(cards=len(self.cfg.deck()), min_rank=self.cfg.min_rank,
                                                      max_hand=self.cfg.max_hand))
        self._set_names()

    # ---- seats
    def humans(self):
        return [i for i, x in enumerate(self.seats) if x["kind"] == "human"]

    def open_seats(self):
        return [i for i in self.humans() if self.seats[i]["token"] is None]

    def seat_of(self, token):
        if token:
            for i, x in enumerate(self.seats):
                if x["kind"] == "human" and x["token"] == token:
                    return i
        return None

    def _set_names(self):
        labels = [BOTS[x["key"]][0] if x["kind"] == "bot" else None for x in self.seats]
        names, seen = [], {}
        for i, x in enumerate(self.seats):
            if x["kind"] == "human":
                names.append(x["name"] or f"Seat {i + 1} (open)")
            else:
                lab = labels[i]
                if labels.count(lab) > 1:
                    seen[lab] = seen.get(lab, 0) + 1
                    lab += " " + "ABCDEF"[seen[lab] - 1]
                names.append(lab)
        self.names = names
        self.s["names"] = list(names)

    def join(self, name):
        with self.cv:
            name = (name or "").strip()[:16] or "Player"
            if self.s["status"] == "lobby":
                free = self.open_seats()
                if not free:
                    return None, "The table is full."
                taken = {self.seats[i]["name"].lower() for i in self.humans() if self.seats[i]["token"]}
                base, k = name, 2
                while name.lower() in taken:
                    name = f"{base} {k}"; k += 1
                i = free[0]
                self.seats[i].update(name=name, token=secrets.token_hex(8))
                self._set_names(); self.s["seq"] += 1
                return i, None
            for i in self.humans():                # rejoin after a lost page/token
                x = self.seats[i]
                if i not in self.replaced and x["name"] and x["name"].lower() == name.lower():
                    return i, None
            return None, "That game has already started."

    def set_open_to_bot(self, seat, key):
        with self.cv:
            if self.s["status"] != "lobby" or seat not in self.open_seats() or key not in BOTS:
                return "can't change that seat"
            self.seats[seat] = dict(kind="bot", key=key, name=None, token=None)
            self._set_names(); self.s["seq"] += 1

    def kick(self, seat):
        with self.cv:
            if seat not in self.humans():
                return "not a human seat"
            if self.s["status"] == "lobby":
                self.seats[seat].update(name=None, token=None)       # frees the seat again
            else:
                self.replaced.add(seat)
                self.prompts.pop(seat, None)
                self.names[seat] = (self.seats[seat]["name"] or "Player") + " (bot)"
                self.s["names"] = list(self.names)
                if seat in self.s["waiting_next"]:
                    self.s["waiting_next"].remove(seat)
            self._set_names() if self.s["status"] == "lobby" else None
            self.s["seq"] += 1
            self.cv.notify_all()

    def start(self):
        with self.cv:
            if self.s["status"] != "lobby":
                return "already started"
            if self.open_seats():
                return "Some seats are still open: wait for friends or fill them with bots."
            self._set_names()
            self.s.update(status="running", scores=[0] * self.n)
            agents = []
            for i, x in enumerate(self.seats):
                inner = Human(self, i) if x["kind"] == "human" else BOTS[x["key"]][2](self.seed * 7 + i)
                agents.append(Seat(self, inner))
            self.agents = agents
            self.first_dealer = self.rng.randrange(self.n)
            if self.record and len(self.humans()) == 1:          # solo games only: your own play is what gets recorded
                me = self.humans()[0]
                self.log = bbstyle.GameLog(self.n, self.cfg, self.seed, me,
                                           [dict(kind=x["kind"], key=x["key"]) for x in self.seats], self.first_dealer)
            self.s["seq"] += 1
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()

    # ---- worker
    def _run(self):
        try:
            scores, results = play_match(self.rng, self.agents, self.cfg, first_dealer=self.first_dealer)
            with self.cv:
                best = max(scores)
                self.s.update(status="finished", scores=list(scores), thinking=None, turn=None, waiting_next=[],
                              final=dict(scores=list(scores), winners=[i for i, x in enumerate(scores) if x == best]))
                self.prompts.clear()
                self.s["seq"] += 1
                if self.log:
                    self.log.end(scores)
        except GameAborted:
            pass
        except Exception:
            with self.cv:
                self.s.update(status="error", error=traceback.format_exc(), thinking=None)
                self.prompts.clear()

    def abort(self):
        with self.cv:
            self.aborted = True
            if self.s["status"] in ("lobby", "running"):
                self.s["status"] = "closed"
            self.s["seq"] += 1
            self.cv.notify_all()

    def sleep(self, secs):
        end = time.time() + secs
        while time.time() < end:
            if self.aborted:
                raise GameAborted()
            time.sleep(0.03)

    def ask(self, seat, prompt):
        """Block the worker until that seat's player answers `prompt`. Returns None if the seat was handed to a bot."""
        with self.cv:
            self.inbox.pop(seat, None)
            self.prompts[seat] = prompt
            self.s["turn"] = seat
            self.s["seq"] += 1
            while seat not in self.inbox:
                if self.aborted:
                    raise GameAborted()
                if seat in self.replaced:
                    self.prompts.pop(seat, None)
                    return None
                self.cv.wait(0.2)
            ans = self.inbox.pop(seat)
            self.prompts.pop(seat, None)
            if self.s["turn"] == seat:
                self.s["turn"] = None
            self.s["seq"] += 1
            return ans

    def ask_next(self, last):
        """Everybody confirms the end of a round at the same time."""
        with self.cv:
            hs = [i for i in self.humans() if i not in self.replaced]
            for i in hs:
                self.prompts[i] = dict(type="next", last=last)
            self.s["turn"] = None
            self.s["waiting_next"] = list(hs)
            self.s["seq"] += 1
            while any(i in self.prompts and i not in self.replaced for i in hs):
                if self.aborted:
                    raise GameAborted()
                self.cv.wait(0.2)
            self.s["waiting_next"] = []
            self.s["seq"] += 1

    def answer(self, seat, kind, value):
        with self.cv:
            p = self.prompts.get(seat)
            if self.s["status"] != "running" or not p or p["type"] != kind:
                return "not your turn"
            if kind == "bid":
                if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= p["n"] or value == p["forbidden"]:
                    return "illegal bid"
            elif kind == "play":
                try:
                    value = (value[0], int(value[1]))
                except Exception:
                    return "illegal card"
                if value not in [tuple(c) for c in p["legal"]]:
                    return "illegal card"
            if kind == "next":
                self.prompts.pop(seat, None)
                if seat in self.s["waiting_next"]:
                    self.s["waiting_next"].remove(seat)
            else:
                self.inbox[seat] = value
            self.s["seq"] += 1
            self.cv.notify_all()
            return None

    # ---- state updates (called from the worker)
    def begin_round(self, v):
        with self.cv:
            s = self.s
            if v.round_index != s["round_index"]:
                s.update(round_index=v.round_index, n_cards=v.n_cards, trump=v.trump, trump_card=v.trump_card,
                         bids={}, trick=[], trick_winner=None, tricks_won=[0] * self.n, round_result=None,
                         scores=list(v.scores), dealer=None, leader=None)
                s["_first_seen"] = False
            if not s["_first_seen"]:
                # the first bidder sits left of the dealer; the first bid call of a round tells us who that is
                if not v.bids_so_far:
                    s["dealer"] = (v.seat - 1) % self.n
                    s["leader"] = v.seat                      # left of the dealer leads the first trick
                s["_first_seen"] = True
            s["seq"] += 1

    def set_thinking(self, seat):
        with self.cv:
            self.s["thinking"] = seat
            self.s["turn"] = seat
            self.s["seq"] += 1

    def add_bid(self, seat, b):
        with self.cv:
            self.s["bids"][seat] = b
            self.s["thinking"] = None
            self.s["turn"] = None
            self.s["seq"] += 1

    def add_play(self, seat, card, v):
        with self.cv:
            s = self.s
            s["thinking"] = None
            s["turn"] = None
            if seat in self.hands:
                self.hands[seat] = [c for c in self.hands[seat] if tuple(c) != tuple(card)]
            s["trick"] = [(sd, c) for sd, c in v.trick] + [(seat, card)]
            s["seq"] += 1
            done = len(s["trick"]) == self.n
            if done:
                w = trick_winner([(sd, tuple(c)) for sd, c in s["trick"]], s["trump"])
                s["tricks_won"][w] += 1
                s["trick_winner"] = w
                s["seq"] += 1
        if done:
            self.sleep(max(0.4, self.pace * 2.2))
            with self.cv:
                s["trick"], s["trick_winner"], s["leader"] = [], None, w
                s["seq"] += 1

    def finish_round(self, res):
        with self.cv:
            s = self.s
            if s["round_result"] is not None and s["round_result"]["round"] == res.round_index:
                return
            if self.log:
                self.log.round(res, s["scores"])
            s["scores"] = [a + b for a, b in zip(s["scores"], res.points)]
            rr = dict(round=res.round_index, n_cards=res.n_cards, trump=res.trump, bids=list(res.bids),
                      won=list(res.won), points=list(res.points), hands=[[list(c) for c in h] for h in res.hands],
                      hook_forbidden=res.hook_forbidden, last=res.round_index == s["n_rounds"] - 1)
            s["round_result"] = rr
            s["history"].append(dict(round=res.round_index, n_cards=res.n_cards, trump=res.trump, bids=rr["bids"],
                                     won=rr["won"], points=rr["points"]))
            s["seq"] += 1

    # ---- what a given viewer sees: their own seat is "me" (the page draws it at the bottom)
    def snapshot(self, token=None, is_host=False):
        with self.cv:
            d = json.loads(json.dumps({k: v for k, v in self.s.items() if not k.startswith("_")}))
            me = self.seat_of(token)
            d["me"] = me
            d["is_host"] = is_host
            d["hand"] = [list(c) for c in self.hands.get(me, [])] if me is not None else []
            d["prompt"] = self.prompts.get(me) if me is not None else None
            if me is not None:
                d["names"][me] = "You"
            d["seats"] = [dict(kind=x["kind"], label=(BOTS[x["key"]][0] if x["kind"] == "bot" else (x["name"] or "")),
                               open=(x["kind"] == "human" and x["token"] is None),
                               gone=(i in self.replaced), mine=(i == me)) for i, x in enumerate(self.seats)]
            d["humans"] = len(self.humans())
            return d


class Human:
    def __init__(self, game, seat):
        self.g, self.seat, self.bot = game, seat, None

    def _fallback(self):
        if self.bot is None:
            self.bot = ISMCTSAgent(play_iters=100, bid_iters=400, seed=self.seat)
        return self.bot

    def bid(self, v):
        g = self.g
        if self.seat not in g.replaced:
            g.hands[self.seat] = [list(c) for c in v.hand]
            ans = g.ask(self.seat, dict(type="bid", n=v.n_cards, forbidden=v.forbidden))
            if ans is not None:
                return ans
        return self._fallback().bid(v)

    def play(self, v):
        g = self.g
        if self.seat not in g.replaced:
            g.hands[self.seat] = [list(c) for c in v.hand]
            c = g.ask(self.seat, dict(type="play", legal=[list(x) for x in v.legal]))
            if c is not None:
                return tuple(c)
        return self._fallback().play(v)

    def end_round(self, res):
        if self.bot is not None and hasattr(self.bot, "end_round"):
            self.bot.end_round(res)


class Seat(Agent):
    """Every seat goes through this wrapper, which publishes what the table shows."""

    def __init__(self, game, inner):
        self.g, self.inner = game, inner

    def _human(self, seat):
        return self.inner.__class__ is Human and seat not in self.g.replaced

    def bid(self, v):
        g = self.g
        g.begin_round(v)
        bot = not self._human(v.seat)
        if bot:
            g.set_thinking(v.seat)
        b = self.inner.bid(v)
        g.add_bid(v.seat, b)
        if bot:
            g.sleep(g.pace)
        return b

    def play(self, v):
        g = self.g
        with g.cv:
            g.s["tricks_won"] = list(v.tricks_won)
        bot = not self._human(v.seat)
        if bot:
            g.set_thinking(v.seat)
        c = self.inner.play(v)
        g.add_play(v.seat, c, v)
        if bot and len(v.trick) != g.n - 1:
            g.sleep(g.pace)
        return c

    def end_round(self, res):
        g = self.g
        g.finish_round(res)
        if hasattr(self.inner, "end_round"):
            self.inner.end_round(res)
        hs = g.humans()
        if hs and g.agents[hs[0]] is self:          # one call per round, from the first human seat's wrapper
            g.ask_next(res.round_index == g.s["n_rounds"] - 1)


# ------------------------------------------------------------------ http
GAME = None
LOCK = threading.Lock()
PACES = {"fast": 0.15, "normal": 0.6, "slow": 1.2}


def _seed(v):
    return int(v) if str(v or "").strip().lstrip("-").isdigit() else random.randrange(10 ** 6)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json", headers=None):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _loopback(self):
        return self.client_address[0] in ("127.0.0.1", "::1", "::ffff:127.0.0.1")

    def _token(self, body=None):
        q = self.path.split("?", 1)[1] if "?" in self.path else ""
        for part in q.split("&"):
            if part.startswith("t="):
                return part[2:]
        return (body or {}).get("token")

    def _is_host(self, token):
        return self._loopback() or (GAME is not None and token == GAME.host_token)

    def _port(self):
        return self.server.server_address[1]

    def _urls(self):
        return [f"http://{ip}:{self._port()}" for ip in lan_ips()]

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            page_path = os.path.join(BASE, "ui", "index.html")
            if not os.path.exists(page_path):
                page_path = os.path.join(BASE, "index.html")
            with open(page_path, "r", encoding="utf-8") as f:
                page = f.read()
            bots = [dict(key=k, label=v[0], desc=v[1]) for k, v in BOTS.items()]
            page = page.replace("/*BOTS*/[]", json.dumps(bots))     # the page needs no second request to list the bots
            page = page.replace("/*RULES*/{}", json.dumps({str(k): dict(min_rank=v[0], max_hand=v[1]) for k, v in TABLE_RULES.items()}))
            return self._send(200, page.encode("utf-8"), "text/html; charset=utf-8")
        if path == "/api/logs":                           # where the recordings live (host device only)
            if not self._loopback():
                return self._send(403, {"error": "Only the host device can see this."})
            d = bbstyle.log_dir()
            files = [x for x in os.listdir(d) if x.startswith("game_") and x.endswith(".jsonl")]
            key = bbstyle.export_key()
            return self._send(200, dict(dir=d, files=len(files), key=key,
                                        urls=[f"{u}/api/export?key={key}" for u in self._urls()]))
        if path == "/api/stats":
            if not self._loopback():
                return self._send(403, {"error": "Only the host device can see this."})
            try:
                return self._send(200, bbstyle.compute_stats(bbstyle.load_games(bbstyle.log_dir())))
            except Exception:
                return self._send(500, {"error": traceback.format_exc()})
        if path == "/api/export":                         # one file with every recorded game
            q = self.path.split("?", 1)[1] if "?" in self.path else ""
            ok = self._loopback() or ("key=" + bbstyle.export_key()) in q.split("&")
            if not ok:
                return self._send(403, {"error": "Wrong or missing key."})
            return self._send(200, bbstyle.export_text().encode("utf-8"), "application/x-ndjson",
                              {"Content-Disposition": 'attachment; filename="boerenbridge_games.jsonl"'})
        if path == "/api/bots":
            return self._send(200, [dict(key=k, label=v[0], desc=v[1]) for k, v in BOTS.items()])
        if path == "/api/state":
            tok = self._token()
            g = GAME
            if g is None or g.s["status"] == "closed":
                d = {"status": "idle"}
            elif g.seat_of(tok) is None and tok != g.host_token:
                d = {"status": "outside", "game_status": g.s["status"], "open": len(g.open_seats()),
                     "names": [x["name"] for x in g.seats if x["kind"] == "human" and x["name"]], "n": g.n}
            else:
                d = g.snapshot(tok, self._is_host(tok))
            d["is_host"] = self._is_host(tok)
            d["urls"] = self._urls() if d["is_host"] else []
            return self._send(200, d)
        self._send(404, {"error": "not found"})

    def do_POST(self):
        global GAME
        path = self.path.split("?", 1)[0]
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            return self._send(400, {"error": "bad request"})
        tok = self._token(body)
        g = GAME

        if path in ("/api/new", "/api/host"):
            if g is not None and g.s["status"] in ("lobby", "running") and not self._is_host(tok):
                return self._send(409, {"error": "A game is already in progress. Ask the host."})
            n = body.get("players", 3)
            if n not in TABLE_RULES:
                return self._send(400, {"error": "players must be 3 to 7"})
            seed = _seed(body.get("seed"))
            host_name = (body.get("name") or "You").strip()[:16] or "You"
            pace = PACES.get(body.get("speed"), 0.6)
            seats = []
            if path == "/api/new":                       # you against bots, starts at once
                opp = body.get("opponents", [])
                if len(opp) != n - 1 or any(k not in BOTS for k in opp):
                    return self._send(400, {"error": "bad opponents"})
                me = body.get("seat", 0)
                if me not in range(n):
                    me = random.Random(seed).randrange(n)
                it = iter(opp)
                for i in range(n):
                    seats.append(dict(kind="human", key=None, name=host_name, token=None) if i == me
                                 else dict(kind="bot", key=next(it), name=None, token=None))
            else:                                        # lobby: "me", "open" or a bot key per seat
                spec = body.get("seats", [])
                if len(spec) != n or spec.count("me") > 1 or any(x not in ("me", "open") and x not in BOTS for x in spec):
                    return self._send(400, {"error": "bad seats"})
                for x in spec:
                    if x == "me":
                        seats.append(dict(kind="human", key=None, name=host_name, token=None))
                    elif x == "open":
                        seats.append(dict(kind="human", key=None, name=None, token=None))
                    else:
                        seats.append(dict(kind="bot", key=x, name=None, token=None))
            with LOCK:
                if GAME:
                    GAME.abort()
                GAME = g = Game(n, seats, pace, seed, record=(path == "/api/new" and bool(body.get("record", True))))
            mine = [i for i, x in enumerate(seats) if x["kind"] == "human" and x["name"] == host_name and x["token"] is None]
            if mine:
                seats[mine[0]]["token"] = g.host_token         # the host's seat token is also the host key
            g._set_names()
            if path == "/api/new":
                g.start()
            return self._send(200, {"ok": True, "seed": seed, "token": g.host_token, "host_token": g.host_token})

        if path == "/api/hostview":                       # the host device can (re)open the host-only view, which takes no seat
            if g is None or g.s["status"] == "closed" or not self._is_host(tok):
                return self._send(400, {"error": "no game to host"})
            return self._send(200, {"ok": True, "token": g.host_token})

        if path == "/api/join":
            if g is None or g.s["status"] == "closed":
                return self._send(400, {"error": "No game is open right now. Ask the host to open a table."})
            seat, err = g.join(body.get("name"))
            if err:
                return self._send(400, {"error": err})
            return self._send(200, {"ok": True, "token": g.seats[seat]["token"], "seat": seat})

        if g is None:
            return self._send(400, {"error": "no game"})
        seat = g.seat_of(tok)
        err = None
        if path == "/api/bid":
            err = g.answer(seat, "bid", body.get("bid")) if seat is not None else "not seated"
        elif path == "/api/play":
            err = g.answer(seat, "play", body.get("card")) if seat is not None else "not seated"
        elif path == "/api/next":
            err = g.answer(seat, "next", 0) if seat is not None else "not seated"
        elif path in ("/api/start", "/api/abort", "/api/kick", "/api/seat"):
            if not self._is_host(tok):
                return self._send(403, {"error": "Only the host can do that."})
            if path == "/api/start":
                err = g.start()
            elif path == "/api/abort":
                g.abort()
            elif path == "/api/kick":
                err = g.kick(int(body.get("seat", -1)))
            else:
                err = g.set_open_to_bot(int(body.get("seat", -1)), body.get("value"))
        else:
            return self._send(404, {"error": "not found"})
        self._send(400 if err else 200, {"error": err} if err else {"ok": True})


def make_server(host, port):
    for p in range(port, port + 20):                        # use the next free port if the first is taken
        try:
            return ThreadingHTTPServer((host, p), Handler)
        except OSError:
            continue
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--local-only", action="store_true", help="do not let other devices on your Wi-Fi connect")
    a = ap.parse_args()
    srv = make_server("127.0.0.1" if a.local_only else "0.0.0.0", a.port)
    if srv is None:
        print("Could not open a local port."); input("Press Enter to close"); return
    port = srv.server_address[1]
    url = f"http://localhost:{port}"
    print(f"Boerenbridge is running at {url}")
    if not a.local_only:
        for ip in lan_ips():
            print(f"Friends on the same Wi-Fi open:  http://{ip}:{port}")
        print("(If Windows asks about the firewall, allow access on Private networks.)")
    print("Your browser opens automatically. Close this window (or press Ctrl+C) to quit the game.")
    if not a.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
