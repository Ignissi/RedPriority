"""RedEngine — the decision core. RedPriority is the one path it chooses.

A business state is a node; an action with a bank product is an edge that changes the state (Karimi et al. 2021: an
intervention, not a feature edit). Paths are order-aware sequences (Naumann & Ntoutsi 2021). Every path is scored by the
step models (success, duration) and must pass the bank's limits; the six moves are tried in the order that keeps the
client's goal whole: DIRECT → COMPOSE → CYCLE → STAGE → TRANSFER, and ESCORT always runs. Nothing is planned past
six months: a goal that does not fit becomes stage 1 at 100% and a review date.

This module is the reference implementation: the browser runs the same algorithm for instant feedback, and
tests/test_parity.py checks both give the same decision on every demo combination.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import networkx as nx

from .goal_nb import T, goal_props

HORIZON, REVIEW, SEASON, GROW, HIST = 180, 90, 90, 0.02, 0.5
TXT_KEYS = ("what", "short", "why", "peer")


def mln(v: float) -> str:
    """The screen's money words: «3 млн ₽», «1,2 млн ₽», «800 тыс. ₽»."""
    if v >= 1e6:
        return (f"{v / 1e6:.1f}".replace(".", ",").removesuffix(",0")) + " млн ₽"
    return f"{round(v / 1e3)} тыс. ₽"   # what the language model may write for a template station; everything else is the engine's
CREDIT_BASE = 0.21
CUT = {"gr": 0.02, "ob": 0.01, "zl": 0.03, "gg": 0.02}
GAIN = {"rev": {"asset": 0.04, "liq": 0.06, "cash": 0.025, "guar": 0.05}, "save": {"asset": 0.02, "liq": 0.02, "cash": 0.015, "guar": 0.02}}
GAIN_CLS = {"equipment": 0.04, "working": 0.06, "expand": 0.025, "tender": 0.05, "gap": 0}
PRESETS = {"balance": (1, 1, 1), "speed": (4, 0.3, 0.5), "cost": (0.3, 4, 0.5), "simple": (0.3, 0.5, 4)}
OPS = ["direct", "compose", "cycle", "stage", "xfer", "watch"]

EDGES_BASE = [("start", "od"), ("od", "ls"), ("od", "fk"), ("fk", "ls"), ("ls", "goal"), ("start", "gr"), ("gr", "ob"), ("ob", "cr"), ("cr", "goal"),
              ("start", "zl"), ("zl", "cr"), ("gr", "gg"), ("gg", "cr"), ("start", "c1"), ("c1", "pm"), ("pm", "c2"), ("c2", "goal"), ("c1", "goal")]
EDGES_X = [e for e in EDGES_BASE if "c1" not in e] + [("start", "c1"), ("start", "x2"), ("start", "x3"), ("c1", "pm"), ("x2", "pm"), ("x3", "pm"), ("pm", "c2"), ("c2", "goal")]
EDGES_GAP = EDGES_BASE + [("od", "cr"), ("od", "goal")]
EDGES_T = [e for e in EDGES_BASE if "fk" not in e] + [("start", "bg"), ("bg", "goal")]
GRAPHS = {k: nx.DiGraph(v) for k, v in (("base", EDGES_BASE), ("x", EDGES_X), ("gap", EDGES_GAP), ("tender", EDGES_T))}

# the product table: kind, base success, days, effort — p and days are replaced per company by the step models (M2)
STEPS = {
    "acc": ("prep", 0.97, 1, 1), "od": ("fin", 0.96, 1, 1), "fk": ("fin", 0.80, 3, 2), "ls": ("fin", 0.84, 7, 3),
    "gr": ("prep", 0.85, 5, 3), "ob": ("prep", 0.86, 14, 2), "cr": ("fin", 0.88, 5, 2), "zl": ("prep", 0.62, 14, 4),
    "gg": ("prep", 0.72, 21, 4), "c1": ("fin", 0.93, None, 1), "pm": ("prep", 0.90, None, 0), "c2": ("fin", 0.90, None, 1),
    "bg": ("fin", 0.90, 3, 1), "ord": ("prep", 0.92, 3, 1),
}


def jround(x: float) -> float:
    """JavaScript Math.round: halves go up (Python's round() goes to even)."""
    return math.floor(x + 0.5)


def r1e5(v: float) -> float:
    return jround(v / 1e5) * 1e5


def annuity(P, rate, n):
    r = rate / 12
    pay = P * r / (1 - (1 + r) ** -n)
    return pay, pay * n - P


def owed_after(P, rate, n, k):
    r = rate / 12; pay = annuity(P, rate, n)[0]
    return P * (1 + r) ** k - pay * ((1 + r) ** k - 1) / r


@dataclass
class Company:
    id: str
    rev: float
    months: int
    client: bool = True
    stmt: bool = False
    noFk: bool = False


@dataclass
class Goal:
    type: str
    what: str
    amount: float
    deadline: int
    maxPay: float | None = None
    noCol: bool = False
    noLease: bool = False
    why: str | None = None
    over: dict = field(default_factory=dict)


@dataclass
class State:
    prio: str = "balance"
    pin: str | None = None
    gain: float | None = None
    refused: bool = False
    xi: int = 0
    op: str | None = None


class RedEngine:
    def __init__(self, co: Company, g: Goal, st: State | None = None, ml: dict | None = None, station_txt: list | None = None):
        self.co, self.g, self.st = co, g, st or State()
        self.ml = ml or {}                      # {'steps': {id: {'p':…, 'days':…}}, 'approval':…}
        self.station_txt = station_txt or []    # wording of the template stations (language model) — words only, numbers come from the template
        self.MODE, self.XFER, self.SPLIT = "ok", None, None
        self.gp = goal_props({"type": g.type, "what": g.what, "why": g.why, "over": g.over})

    def custom_what(self) -> bool:
        """The hand-written stations belong to the demo goals; a goal in the client's own words takes the template."""
        whats = T["COMPANIES"].get(self.co.id, {}).get("whats") or {}
        return not (whats.get(self.g.type) and whats[self.g.type][0] == self.g.what)

    # ---------------- goal and bank parameters
    def gain_rate(self): return GAIN.get(self.gp["effect"], {}).get(self.gp["form"], 0)
    def lag(self): return int(self.gp["lag"])
    def leasable(self): return self.gp["form"] == "asset" and self.gp["pledge"] == "self"
    def gap_like(self): return self.gp["form"] == "liq" and self.gp["effect"] == "keep"
    def guar_like(self): return self.gp["form"] == "guar"
    def tb(self): return min(0.15, 0.011 * self.co.months) if self.co.client else 0
    def capK(self): return 2.6 * (1 + self.tb()) if self.co.client else 2 if self.co.stmt else 1.5
    def CAP(self): return self.capK() * self.co.rev
    def limit(self):
        if self.co.client: return min(1500000, r1e5(0.5 * self.co.rev * (1 + self.tb())))
        if self.co.stmt: return min(1000000, r1e5(0.36 * self.co.rev))
        return None
    def instant(self):
        L = self.limit(); return bool(L) and self.g.amount <= L
    def gain_of(self): return self.st.gain if self.st.gain is not None else jround(self.g.amount * self.gain_rate() / 5000) * 5000
    def amt(self): return self.SPLIT["now"] if self.MODE == "split" else self.g.amount
    def size_f(self, A):
        eq = A * 2800000 / self.co.rev
        return min(1.05, max(0.45, 1 - 0.04 * (eq / 1e6 - 3)))
    def c1_half(self, A):
        L = self.limit(); return min(A / 2, L) if L else A / 2
    def od_amt(self, A): return A if self.gap_like() and A <= 0.35 * self.co.rev else max(100000, jround(A * 0.1333 / 10000) * 10000)
    def cap_of(self, ids): return 2 * self.CAP() if "bg" in ids else 1.5 * self.CAP() if "ls" in ids else self.CAP()

    # ---------------- one step of the product table, as the current mode sees it
    def step(self, sid):
        kind, p, days, eff = STEPS[sid]
        m = (self.ml.get("steps") or {}).get(sid)
        if m:
            p, days = m["p"], m["days"]
        x, X = self.MODE == "xfer", self.XFER
        A = None
        d = {"kind": kind, "p": p, "days": days, "eff": eff, "money": None, "cost": None, "fin": None, "rate": None, "term": None}
        if sid == "od": d.update(money=lambda A: self.od_amt(A), cost=lambda A: self.od_amt(A) * (0.24 * 2 / 12 + 0.01))
        elif sid == "fk": d.update(money=lambda A: jround(A * 0.4 / 10000) * 10000, cost=lambda A: A * 0.4 * 0.025)
        elif sid == "ls": d.update(money=lambda A: A, fin=lambda A: A * 0.9, rate=0.23, term=36)
        elif sid == "cr": d.update(money=lambda A: A, term=36)
        elif sid == "zl": d.update(cost=lambda A: 30000)
        elif sid == "gg": d.update(cost=lambda A: A * 0.5 * 0.0075 * 3)
        elif sid == "bg": d.update(money=lambda A: A, cost=lambda A: A * 0.03)
        elif sid == "c1":
            f = (lambda A: X["a"]) if x else (lambda A: A if self.instant() else self.c1_half(A))
            d.update(days=X["days1"] if x else 2, rate=X["rate"] if x else 0.22, term=36 if x else 24, money=f, fin=f)
        elif sid == "pm":
            d.update(days=SEASON + X["growM"] * 30 if x else 60)
        elif sid == "c2":
            d.update(days=14 if x else 3, rate=CREDIT_BASE - 0.02 if x else 0.21, term=(60 if self.leasable() else 84) if x else 36,
                     money=(lambda A: A) if x else (lambda A: A - self.c1_half(A)),
                     cost=(lambda A: A * 0.03) if x and self.guar_like() else None,
                     fin=None if x and self.guar_like() else ((lambda A: A) if x else (lambda A: A - self.c1_half(A))))
        return d

    # ---------------- graph
    def graph_mode(self): return "x" if self.MODE == "xfer" else "gap" if self.gap_like() else "tender" if self.guar_like() else "base"

    def blocked(self, sid):
        if sid == "ls" and (not self.leasable() or self.g.noLease or self.st.refused): return True
        if sid == "zl" and self.g.noCol: return True
        if sid == "fk" and self.co.noFk: return True
        if sid in ("x2", "x3"): return True
        if sid in ("pm", "c2") and self.instant(): return True
        return False

    def all_ids(self):
        Gx, res = GRAPHS[self.graph_mode()], []

        def dfs(n, acc):
            if n == "goal":
                res.append(list(acc)); return
            for b in Gx.successors(n):
                if b != "goal" and self.blocked(b): continue
                if (n, b) == ("c1", "goal") and not self.instant(): continue
                if (n, b) == ("od", "goal") and self.amt() > 0.35 * self.co.rev: continue
                acc.append(b); dfs(b, acc); acc.pop()
        dfs("start", [])
        return [[x for x in ids if x != "goal"] for ids in res]

    # ---------------- one path: time, success, cost, payment — the step models give p and days
    def metrics(self, ids, TM=None, self_pay=False):
        g, A = self.g, self.amt()
        f = self.size_f(A) * (1 if self.co.client else 0.92 if self.co.stmt else 0.82)
        xr = self.MODE == "xfer" and ">".join(ids) == "c1>pm>c2"
        t = P = 0.0; P = 1.0; cost = eff = pay = 0.0; first_day = None; first_sum = 0; cut = 0.0
        steps, loans = [], []
        seq = ([] if self.co.client else ["acc"]) + (["ord"] if self_pay or (self.MODE == "split" and self.SPLIT.get("ord")) else []) + list(ids)
        for sid in seq:
            s = self.step(sid)
            fx = (self.size_f(self.XFER["a"]) * f / self.size_f(A)) if (xr and sid == "c1") else 1 if (xr and sid == "c2") else f
            p = min(0.98, s["p"] * fx * (0.65 if sid == "od" and not self.co.client else 1)) if s["kind"] == "fin" else s["p"]
            t0 = t; t += s["days"]; P *= p; eff += s["eff"]
            cut += CUT.get(sid, 0)
            c = s["cost"](A) if s["cost"] else 0
            loan = None
            if sid == "cr":
                rate, T_ = CREDIT_BASE - cut, TM or 36
                py, ov = annuity(A, rate, T_); loan = {"id": sid, "amount": A, "rate": rate, "term": T_, "pay": py, "over": ov}; c += ov
            elif s["fin"]:
                T_ = min(60 if sid == "ls" else 84, max(s["term"], TM)) if TM and not xr else s["term"]
                py, ov = annuity(s["fin"](A), s["rate"], T_); loan = {"id": sid, "amount": s["fin"](A), "rate": s["rate"], "term": T_, "pay": py, "over": ov}; c += ov
            if loan and self.MODE == "split" and self.SPLIT["kind"] == "cycle":
                loan["pay"] = loan["amount"] * self.SPLIT["util"] * loan["rate"] / 12
            if loan:
                loans.append(loan); pay += loan["pay"]
            cost += c
            if s["money"] and first_day is None:
                first_day, first_sum = t, s["money"](A)
            steps.append({"id": sid, "t0": t0, "t1": t, "p": p, "cost": c, "loan": loan})
        disc = 0.5 * self.gain_of() if self_pay else 0
        pocket = self.XFER["pocket"] if xr else max(0, pay - disc)
        return {"key": ">".join(ids), "ids": list(ids), "all": [x["id"] for x in steps], "steps": steps, "loans": loans, "days": t, "P": P,
                "cost": cost, "eff": eff, "pay": pay, "pocket": pocket, "disc": disc, "xr": xr, "termExt": TM, "selfPay": self_pay,
                "firstDay": first_day if first_day is not None else t, "firstSum": first_sum, "onTime": t <= g.deadline,
                "capOk": xr or A <= self.cap_of(ids),
                "payOk": g.maxPay is None or self.gap_like() or ((pocket if (self_pay or xr) else pay) <= g.maxPay)}

    def fit_route(self, ids):
        m = self.metrics(ids)
        if m["payOk"] or self.g.maxPay is None or m["xr"]: return m
        for T_ in (48, 60, 84):
            k = self.metrics(ids, T_)
            if k["payOk"]: return k
        if self.gain_rate() > 0:
            for T_ in (None, 60, 84):
                k = self.metrics(ids, T_, True)
                if k["payOk"]: return k
        return self.metrics(ids, 84)

    @staticmethod
    def score(m, w):
        wT, wC, wE = w
        return 2 * -math.log(m["P"]) + wT * m["days"] / 10 + wC * (m["cost"] - 850000) / 100000 + wE * m["eff"] / 2

    def pick(self, ps, w):
        best = None
        for m in ps:
            if best is None or self.score(m, w) < self.score(best, w): best = m
        return best

    def base_plan(self):
        ids_all = self.all_ids()
        all_ = [self.fit_route(x) for x in ids_all]; raw = [self.metrics(x) for x in ids_all]
        usable = [m for m in all_ if m["payOk"] and m["capOk"]]
        ok = [m for m in usable if m["onTime"]]
        red = self.pick(ok, PRESETS[self.st.prio])
        if self.st.pin:
            pm = next((m for m in ok if m["key"] == self.st.pin), None)
            if pm: red = pm
        fastest = None
        for m in usable:
            if fastest is None or m["days"] < fastest["days"]: fastest = m
        return {"all": all_, "rawAll": raw, "usable": usable, "ok": ok, "red": red, "fastest": fastest, "mode": "ok"}

    def blockers(self, pl):
        A, M, out = self.g.amount, self.g.maxPay, []
        cap_max = max([self.cap_of(m["ids"]) for m in pl["rawAll"]] or [-math.inf])
        if not any(m["capOk"] for m in pl["rawAll"]): out.append({"k": "cap", "d": (A - cap_max) / A, "cap": cap_max})
        in_cap = [m for m in pl["rawAll"] if m["capOk"]]
        if M is not None and in_cap and not any(m["payOk"] for m in in_cap):
            p = min(m["pay"] for m in in_cap); out.append({"k": "pay", "d": (p - M) / p})
        if pl["usable"] and not pl["ok"]:
            f = pl["fastest"]; out.append({"k": "time", "d": (f["days"] - self.g.deadline) / self.g.deadline})
        return sorted(out, key=lambda b: -b["d"])

    # ---------------- the operators
    def liq_op(self):
        A, rev = self.g.amount, self.co.rev
        now = min(A, r1e5(self.CAP())); parts = []; left = [A - now]

        def push(what, a, eff, kind):
            a = min(r1e5(a), left[0])
            if a <= 0: return
            parts.append({"what": what, "a": a, "eff": eff, "kind": kind}); left[0] -= a
        push("supplier_deferral", min(0.1 * A, 0.5 * rev), 3, "free")
        push("client_prepayment", 0.15 * rev, 5, "free")
        push("month_receipts", 0.35 * rev, 30, "free")
        reopen = min(now, r1e5(0.35 * rev)); t = 60
        while left[0] > 0 and t <= HORIZON:
            push("overdraft_reopened", reopen, t, "rev"); t += 30
        done = max([x["eff"] for x in parts]) if parts else 2
        covered = A - left[0]
        if left[0] > 0: parts.append({"what": "next_limit", "a": left[0], "eff": None, "kind": "next"})
        return {"kind": "liq", "now": now, "parts": parts, "left": left[0], "covered": covered, "done": done, "reopen": reopen}

    def cycle_op(self):
        A, rev = self.g.amount, self.co.rev
        cap, turns = r1e5(self.CAP()), HORIZON // 30
        Lb, Lo = min(cap, r1e5(rev)), min(cap, r1e5(1.3 * rev))
        L, ord_ = min(A, Lb), False
        if math.ceil(A / L) > turns and Lo > Lb:
            L, ord_ = min(A, Lo), True
        if ord_ and math.ceil(A / L) <= turns:
            L = max(Lb + 1e5, math.ceil(A / turns / 1e5) * 1e5)
        n = min(turns, math.ceil(A / L)); covered = min(A, L * n); left = A - covered
        interest = L * 0.6 * 0.22 / 12
        return {"kind": "cycle", "now": L, "L": L, "n": n, "ord": ord_, "covered": covered, "left": left, "interest": interest, "util": 0.6,
                "rate": 0.22, "done": (n - 1) * 30 + 3, "payOk": self.g.maxPay is None or interest <= self.g.maxPay}

    def stage_op(self):
        A, rev, M, gr, lag = self.g.amount, self.co.rev, self.g.maxPay, self.gain_rate(), self.lag()
        pocket = lambda S: max(0, annuity(S, 0.21, 84)[0] - 0.5 * gr * S)
        S1 = min(A, r1e5(self.CAP()))
        if M is not None:
            while S1 > 0 and pocket(S1) > M: S1 -= 1e5
        o = {"kind": "stage", "now": S1, "S1": S1, "S2": A - S1, "d2": None, "room": 0, "full": False}
        if S1 < 0.25 * A:   # less than a quarter of the goal fits today: still a stage 1 — the fallback when no move carries even a part
            o.update(small=True, covered=S1, left=A - S1, done=HORIZON,
                     parts=[{"what": "Очередь 2", "a": A - S1, "eff": None, "why": f"Сегодня в лимит входит только {mln(S1)} — лимит пересчитается по новым оборотам.", "kind": "next"}])
            return o
        for mth in range(1, 7):
            revM = rev * (1 + GROW) ** mth + (0.5 * gr * S1 if mth > lag else 0)
            capM = self.capK() * revM + (HIST * rev if mth >= 2 else 0)
            owed = owed_after(S1, 0.21, 84, mth); room = capM - owed
            o.update(room=max(0, room), owed=owed)
            if room >= o["S2"] and (M is None or pocket(S1) + pocket(o["S2"]) <= M):
                o["d2"] = mth * 30 + 14; o["full"] = o["d2"] <= HORIZON; break
        o["covered"] = A if o["full"] else min(A, S1 + o["room"]); o["left"] = A - o["covered"]
        o["done"] = o["d2"] or HORIZON
        return o

    def stations(self, relax):
        g, co = self.g, self.co
        A, M, cap, L = g.amount, g.maxPay, self.CAP(), self.limit()
        tables = None if self.custom_what() else T["STATIONS"].get(co.id, {}).get(g.type)
        if tables: raw = [dict(t) for t in tables]
        else:
            tpl = T["STATION_TPL"].get(g.type) or T["STATION_TPL"]["equipment"]
            raw = []
            for i, t in enumerate(tpl):
                w = dict(t, **{k: v for k, v in (self.station_txt[i] if i < len(self.station_txt) else {}).items() if k in TXT_KEYS})
                raw.append(dict(w, cls=g.type, amount=max(150000, jround(A * t["frac"] / 50000) * 50000),
                                peer=w.get("peer") or f"{w['short'].lower()} даёт +{jround(t['up'] * 100)}% выручки"))
        out = []
        for t in raw:
            a = t["amount"]
            if a >= A * 0.6 or a > cap: continue
            express = bool(L) and a <= L
            rate, days1 = (0.22, 2) if express else (0.20, 7)
            pay = annuity(a, rate, 36)[0]; s_gain = 0.5 * GAIN_CLS[t["cls"]] * a; pocket = max(0, pay - s_gain)
            if M is not None and pocket > M and not relax: continue
            over = max(0, pocket - M) if M is not None else 0
            mult = 2 if self.guar_like() else 1.5 if self.leasable() else 1
            cap2 = mult * (self.capK() + HIST) * co.rev * (1 + t["up"])
            grow_max = max(0, math.floor((HORIZON - (days1 + t["eff"] + SEASON + 14)) / 30))
            need = 0 if cap2 >= A else math.ceil(math.log(A / cap2) / math.log(1 + GROW))
            cross = need <= grow_max; grow_m = min(need, grow_max)
            cap_h = cap2 * (1 + GROW) ** grow_m
            out.append(dict(t, a=a, express=express, rate=rate, days1=days1, pocket=pocket, over=over, cap2=cap_h, mult=mult, cross=cross,
                            share=min(1, cap_h / A), growM=grow_m,
                            totalDays=days1 + t["eff"] + SEASON + grow_m * 30 + 14 if cross else HORIZON))
        fit = lambda x: 1 if g.why and g.why in (x.get("fit") or []) else 0
        out.sort(key=(lambda x: x["over"]) if relax else (lambda x: (-int(x["cross"]), -fit(x), -x["share"], -x["up"])))
        return out[:3]

    def run_split(self, o):
        self.MODE, self.SPLIT = "split", o
        p = self.base_plan(); p["mode"] = "split"
        p["red"] = self.pick(p["ok"] or p["usable"] or p["all"], PRESETS["speed"])
        return p

    # ---------------- the six moves
    def plan(self) -> dict:
        self.MODE, self.XFER, self.SPLIT = "ok", None, None
        trace = {}
        g, A = self.gp, self.g.amount
        pl = self.base_plan(); bl = self.blockers(pl)
        red = pl["red"]
        if not red and pl["usable"]:
            red = pl["red"] = pl["fastest"]; pl["mode"] = "late"
        if red and not red["termExt"] and not red["selfPay"]:
            trace = {"direct": "pick", "compose": "skip", "cycle": "skip", "stage": "skip", "xfer": "skip", "watch": "on"}
            self.st.op = None
            return self._out(pl, "direct", "direct", False, trace)
        cand = {}
        if red:
            raw_ok = any(m["capOk"] and m["payOk"] and m["onTime"] for m in pl["rawAll"])
            trace["direct"] = "alt" if raw_ok else "fail"
            cand["compose"] = {"full": True, "share": 1, "run": lambda: pl}
        else:
            trace["direct"] = "fail"
            if self.gap_like():
                L = self.liq_op()
                cand["compose"] = {"full": L["left"] <= 0, "share": L["covered"] / A, "run": lambda L=L: self.run_split(L)}
            else:
                trace["compose"] = "fail"
        if g["repeat"] == "cycle" and g["split"] == "batches":
            C = self.cycle_op()
            if not C["payOk"]: trace["cycle"] = "fail"
            else: cand["cycle"] = {"full": C["left"] <= 0, "share": C["covered"] / A, "run": lambda C=C: self.run_split(C)}
        else:
            trace["cycle"] = "na"
        if g["split"] == "stages":
            S2 = self.stage_op()
            if S2.get("small"): trace["stage"] = "fail"
            else: cand["stage"] = {"full": S2["full"], "share": S2["covered"] / A, "run": lambda S2=S2: self.run_split(S2)}
        else:
            trace["stage"] = "na"
        if g["effect"] != "keep":
            xs = self.stations(False) or self.stations(True)
            if xs:
                x0 = xs[min(self.st.xi or 0, len(xs) - 1)]; full = bool(x0["cross"] or xs[0]["cross"])

                def run(x0=x0, xs=xs):
                    self.MODE, self.XFER = "xfer", dict(x0, list=xs)
                    p = self.base_plan(); p["mode"] = "xfer"; p["xs"] = xs
                    p["red"] = next((m for m in p["all"] if m["key"] == "c1>pm>c2"), None)
                    return p
                cand["xfer"] = {"full": full, "share": 1 if full else x0["share"], "run": run}
            else:
                trace["xfer"] = "fail"
        else:
            trace["xfer"] = "na"
        order = ["compose", "cycle", "stage", "xfer"]
        has = [o for o in order if o in cand]
        by_share = sorted(has, key=lambda o: -cand[o]["share"])
        own = next((o for o in has if cand[o]["full"]), None) or (by_share[0] if by_share else None)
        tries = []
        for o in [self.st.op if self.st.op in cand else None, own, *[o for o in has if cand[o]["full"]], *by_share]:
            if o and o not in tries: tries.append(o)
        p = op = None
        for o in tries:
            p = cand[o]["run"]()
            if p["red"]:
                op = o; break
            self.MODE, self.XFER, self.SPLIT = "ok", None, None
        if not op:
            p = self.run_split(self.stage_op()); op = "stage"
        full = bool(cand.get(op, {}).get("full"))
        for o in has:
            trace[o] = ("pick" if full else "ppick") if o == op else ("alt" if cand[o]["full"] else "part")
        trace["watch"] = "on" if full else "pick"
        return self._out(p, op, own or op, not full, trace, forced=bool(self.st.op) and op == self.st.op and op != own)

    def _out(self, p, op, own, partial, trace, forced=False):
        red = p["red"]
        return {
            "op": op, "own": own, "forced": forced, "partial": partial, "mode": p["mode"],
            "trace": {k: trace.get(k, "skip") for k in OPS},
            "red": None if not red else {k: red[k] for k in ("key", "ids", "all", "days", "P", "cost", "pay", "pocket", "firstDay", "firstSum", "selfPay", "termExt")}
                   | {"steps": [{"id": s["id"], "t0": s["t0"], "t1": s["t1"], "p": s["p"]} for s in red["steps"]]},
            "split": None if self.MODE != "split" else {k: v for k, v in self.SPLIT.items() if k != "parts"},
            "xfer": None if self.MODE != "xfer" else {k: self.XFER[k] for k in ("short", "what", "a", "cross", "share", "cap2", "totalDays", "pocket")},
            "paths": len(p["all"]), "ok": len(p["ok"]),
        }
