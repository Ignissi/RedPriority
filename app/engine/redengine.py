"""RedEngine — the decision core. RedPriority is the one path it chooses.

A business state is a node; an action with a bank product is an edge that changes the state (Karimi et al. 2021: an
intervention, not a feature edit). Paths are order-aware sequences (Naumann & Ntoutsi 2021). Every path is scored by the
step models (success, duration) and must pass the bank's limits; the six moves are tried in the order that keeps the
client's goal whole: DIRECT → COMPOSE → CYCLE → STAGE → TRANSFER, and ESCORT always runs. Nothing is planned past
six months: a goal that does not fit becomes stage 1 at 100% and a review date.

Who decides what. The language model only names things in words: what the goal is (six properties), which kinds of step
could grow this business (part · rent · used · demand · bottleneck) and why. RedEngine checks and computes everything: the
size of each step (the smallest that carries the limit to the goal), its chance (M1 for a financing step at the state the
route has reached, M2 for a preparatory step), its effect (M3 for this company), the payment and the dates. A step the
model did not name is never invented; a goal with no named steps simply has no transfer.

This module is the reference implementation: the browser runs the same algorithm for instant feedback, and
tests/test_parity.py checks both give the same decision on every demo combination.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import networkx as nx

from .goal_nb import T, goal_props

HORIZON, REVIEW, SEASON, GROW, HIST = 180, 90, 90, 0.02, 0.5
SELF_MIN = 0.1          # the goal never pays all of its own payment: a tenth always comes from the client's pocket
OPS_X = ["part", "rent", "used", "demand", "bottleneck"]
APPR_KNOTS = [-3.0, -2.3, -1.7, -1.2, -0.7, -0.2, 0.3]
APPR_TERMS = ["b0", "lease", "overdraft", "guarantee", "line", "lr", "h0", "h1", "h2", "h3", "h4", "h5", "h6", "lease_lr", "guar_lr", "lease_h", "guar_h",
              "cl_lr", "col_lr", "gr_lr", "client", "ten", "col", "gr", "term"]
FIN_PRODUCT = {"od": "overdraft", "ls": "lease", "bg": "guarantee", "c1": "credit"}


def mln(v: float) -> str:
    """The screen's money words: «3 млн ₽», «1,2 млн ₽», «800 тыс. ₽»."""
    if v >= 1e6:
        return (f"{v / 1e6:.1f}".replace(".", ",").removesuffix(",0")) + " млн ₽"
    return f"{round(v / 1e3)} тыс. ₽"


def pocket_of(pay: float, gain: float) -> float:
    return max(SELF_MIN * pay, pay - gain)


def pay_floor(A: float) -> float:
    """The lowest payment a route to this goal can have: a tenth of the payment on the longest term, never under 2 000 ₽."""
    return max(2000, math.ceil(annuity(1e5, 0.21, 84)[0] / 1000) * 1000)   # «платёж до» is the whole payment: the smallest credit step for seven years


def r_step(x: float) -> float:
    return jround(x / 50000) * 50000 if x >= 2e6 else jround(x / 10000) * 10000


CREDIT_BASE = 0.21
CUT = {"gr": 0.02, "ob": 0.01, "zl": 0.03, "gg": 0.02}
GAIN = {"rev": {"asset": 0.04, "liq": 0.06, "cash": 0.025, "guar": 0.05}, "save": {"asset": 0.02, "liq": 0.02, "cash": 0.015, "guar": 0.02}}
PRESETS = {"balance": (1, 1, 1), "speed": (4, 0.3, 0.5), "cost": (0.3, 4, 0.5), "simple": (0.3, 0.5, 4)}
OPS = ["direct", "compose", "cycle", "stage", "xfer", "watch"]

EDGES_BASE = [("start", "od"), ("od", "ls"), ("od", "fk"), ("fk", "ls"), ("ls", "goal"), ("start", "gr"), ("gr", "ob"), ("ob", "cr"), ("cr", "goal"),
              ("start", "zl"), ("zl", "cr"), ("start", "cr"), ("gr", "gg"), ("gg", "cr"), ("start", "c1"), ("c1", "pm"), ("pm", "c2"), ("c2", "goal"), ("c1", "goal")]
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


def f1e5(v: float) -> float:
    """Within the limit: never rounded up past it."""
    return math.floor(v / 1e5 + 1e-9) * 1e5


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
    def __init__(self, co: Company, g: Goal, st: State | None = None, ml: dict | None = None, words: list | None = None, ai_props: dict | None = None, semantic_type: str | None = None):
        self.co, self.g, self.st = co, g, st or State()
        self.semantic_type = semantic_type or g.type
        # the models for this company: {'steps': M2, 'appr': M1 as a formula per purpose, 'eff': M3 curves + peers}
        base = T["ML"].get(co.id) or T["ML"]["_default"]
        self.ml = {k: (ml or {}).get(k) or base[k] for k in ("steps", "appr", "eff", "pd")}
        self.words = words or []                # the language model's candidate steps for this goal — words and a kind of step, nothing else
        self.MODE, self.XFER, self.SPLIT = "ok", None, None
        self.gp = goal_props({"type": g.type, "what": g.what, "why": g.why, "over": g.over}, ai_props)

    def custom_what(self) -> bool:
        """The hand-written stations belong to the demo goals; a goal in the client's own words takes the template."""
        whats = T["COMPANIES"].get(self.co.id, {}).get("whats") or {}
        return not (whats.get(self.g.type) and whats[self.g.type][0] == self.g.what)

    # ---------------- goal and bank parameters
    def gain_rate(self): return GAIN.get(self.gp["effect"], {}).get(self.gp["form"], 0)
    def lag(self): return int(self.gp["lag"])
    def leasable(self): return self.gp["form"] == "asset" and self.gp["pledge"] == "self" and self.semantic_type == "equipment"   # premises are bought on credit
    def lease_ok(self): return self.leasable() and not self.g.noLease and not self.st.refused   # the client allows it, the bank has not refused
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
    def st0(self):
        """The bank's view of the business at the start of a route: revenue, client or not, months with the bank, pledge, guarantor."""
        c = self.co.client
        return {"rev": self.co.rev, "client": 1 if c else 0, "ten": self.co.months if c else 0, "col": 0, "gr": 0}

    def appr(self, product, amount, st, term):
        """M1 distilled: the chance the bank approves this request at this state (the same formula the browser evaluates)."""
        c = self.ml["appr"].get(self.semantic_type) or self.ml["appr"]["equipment"]
        lr = math.log(max(1e-4, amount / (12 * st["rev"])))
        ls, gu = (1 if product == "lease" else 0), (1 if product == "guarantee" else 0)
        x = [1, ls, 1 if product == "overdraft" else 0, gu, 1 if product == "line" else 0, lr] + [max(0, lr - k) for k in APPR_KNOTS] + \
            [ls * lr, gu * lr, ls * max(0, lr + 0.7), gu * max(0, lr + 0.7), st["client"] * lr, st["col"] * lr, st["gr"] * lr,
             st["client"], min(36, st["ten"]) / 12 if st["client"] else 0, st["col"], st["gr"], term / 12]
        z = 0.0
        for i, k in enumerate(APPR_TERMS):
            z += c[k] * x[i]
        return min(0.98, max(0.02, 1 / (1 + math.exp(-z))))

    def eff_at(self, op, a):
        """M3 for this company: a step of this kind and size → revenue uplift (median, 80% band) and days to the effect."""
        e = self.ml["eff"]; g = e["grid"]; c = e["ops"].get(op) or e["ops"]["part"]; s = a / self.co.rev; n = len(g)
        if s <= g[0]:
            k = (s / g[0]) ** 0.7
            return {"up": c["up"][0] * k, "lo": c["lo"][0] * k, "hi": c["hi"][0] * k, "days": c["days"][0]}
        i = 0
        while i < n - 2 and g[i + 1] < s: i += 1
        w = min(1, (math.log(s) - math.log(g[i])) / (math.log(g[i + 1]) - math.log(g[i])))
        f = lambda k: c[k][i] + (c[k][i + 1] - c[k][i]) * w
        return {"up": f("up"), "lo": f("lo"), "hi": f("hi"), "days": jround(f("days"))}
    def c1_half(self, A):
        L = self.limit(); return min(A / 2, L) if L else A / 2
    def od_amt(self, A): return A if self.gap_like() and A <= 0.35 * self.co.rev else max(100000, jround(A * 0.1333 / 10000) * 10000)
    def cap_of(self, ids): return 2 * self.CAP() if "bg" in ids else 1.5 * self.CAP() if "ls" in ids else self.CAP()

    # ---------------- one step of the product table, as the current mode sees it
    def step(self, sid):
        kind, p, days, eff = STEPS[sid]
        m = self.ml["steps"].get(sid)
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
            d.update(days=X["eff"] + SEASON + X["growM"] * 30 if x else 60)
        elif sid == "c2":
            d.update(days=14 if x else 3, rate=CREDIT_BASE - 0.02 if x else 0.21, term=(60 if self.lease_ok() else 84) if x else 36,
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
        if sid in ("pm", "c2") and self.instant() and self.MODE != "xfer": return True   # a transfer still goes c1 → pm → c2
        return False

    def all_ids(self):
        Gx, res = GRAPHS[self.graph_mode()], []

        def dfs(n, acc):
            if n == "goal":
                res.append(list(acc)); return
            for b in Gx.successors(n):
                if b != "goal" and self.blocked(b): continue
                if (n, b) == ("c1", "goal") and (not self.instant() or self.MODE == "xfer"): continue
                if (n, b) == ("od", "goal") and self.amt() > 0.35 * self.co.rev: continue
                acc.append(b); dfs(b, acc); acc.pop()
        dfs("start", [])
        return [[x for x in ids if x != "goal"] for ids in res]

    # ---------------- one path: time, success, cost, payment — the step models give p and days
    def metrics(self, ids, TM=None, self_pay=False):
        g, A = self.g, self.amt()
        xr = self.MODE == "xfer" and ">".join(ids) == "c1>pm>c2"
        t = 0.0; P = 1.0; cost = eff = pay = 0.0; first_day = None; first_sum = 0; cut = 0.0
        steps, loans, st = [], [], self.st0()
        seq = ([] if self.co.client else ["acc"]) + (["ord"] if self_pay or (self.MODE == "split" and self.SPLIT.get("ord")) else []) + list(ids)
        for sid in seq:
            s = self.step(sid)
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
            # the chance of the step: a financing step — M1 at the state the route has reached; the rest — M2
            p = s["p"]
            if sid == "od": p = self.appr("overdraft", self.od_amt(A), st, 12)
            elif sid == "bg": p = self.appr("guarantee", A, st, 12)
            elif sid == "cr": p = self.appr("line" if self.MODE == "split" and self.SPLIT["kind"] == "cycle" else "credit", A, st, loan["term"])
            elif sid in ("ls", "c1"): p = self.appr(FIN_PRODUCT[sid], loan["amount"], st, loan["term"])
            elif sid == "c2":
                prod = "guarantee" if self.guar_like() else "lease" if self.lease_ok() else "credit"
                p = self.appr(prod, loan["amount"] if loan else s["money"](A), st, loan["term"] if loan else 12)
            if sid == "pm": p = self.pm_chance(A)   # «выручка растёт» / «2 платежа в срок»: from the models, not the table
            p = min(0.98, p)
            # what the step changes in the bank's view of the business
            if sid == "acc": st["client"] = 1
            elif sid == "gr": st["gr"] = 1
            elif sid in ("zl", "gg"): st["col"] = 1
            elif sid == "ob": st["client"] = 1; st["ten"] += 1
            elif sid == "pm" and not xr: st["client"] = 1; st["ten"] += 2
            elif sid == "pm" and xr:
                X = self.XFER
                st["client"] = 1; st["ten"] += jround((X["eff"] + SEASON) / 30) + X["growM"]
                st["rev"] = self.co.rev * (1 + X["up"]) * (1 + GROW) ** X["growM"]
            t0 = t; t += s["days"]; eff += s["eff"]
            if not (xr and sid == "c2" and not self.XFER["cross"]): P *= p
            if loan:
                loans.append(loan); pay += loan["pay"]
            cost += c
            if s["money"] and first_day is None:
                first_day, first_sum = t, s["money"](A)
            steps.append({"id": sid, "t0": t0, "t1": t, "p": p, "cost": c, "loan": loan})
        disc = 0.5 * self.gain_of() if self_pay else 0
        pocket = self.XFER["pocket"] if xr else pocket_of(pay, disc)
        return {"key": ">".join(ids), "ids": list(ids), "all": [x["id"] for x in steps], "steps": steps, "loans": loans, "days": t, "P": P,
                "cost": cost, "eff": eff, "pay": pay, "pocket": pocket, "disc": disc, "xr": xr, "termExt": TM, "selfPay": self_pay,
                "firstDay": first_day if first_day is not None else t, "firstSum": first_sum, "onTime": t <= g.deadline,
                "capOk": xr or A <= self.cap_of(ids),
                "payOk": g.maxPay is None or self.gap_like() or pay <= g.maxPay}   # the whole payment: the goal's future revenue does not pass the cap

    def fit_route(self, ids):
        m = self.metrics(ids)
        if m["payOk"] or self.g.maxPay is None or m["xr"]: return m
        for T_ in (48, 60, 84):
            k = self.metrics(ids, T_)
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
        now = min(A, f1e5(self.CAP())); parts = []; left = [A - now]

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
        cap, turns = f1e5(self.CAP()), HORIZON // 30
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

    @staticmethod
    def up_chance(u, lo, up, hi):
        if u <= lo: F = 0.1 * max(0, 1 - (lo - u) / max(1e-6, up - lo))
        elif u <= up: F = 0.1 + 0.4 * (u - lo) / max(1e-6, up - lo)
        elif u <= hi: F = 0.5 + 0.4 * (u - up) / max(1e-6, hi - up)
        else: F = 0.9 + 0.1 * min(1, (u - hi) / max(1e-6, hi - up))
        return min(0.97, max(0.05, 1 - F))

    def pd_at(self, A):
        g = self.ml["pd"]
        r, v = g["ratios"], g["by_type"].get(self.semantic_type) or g["by_type"]["equipment"]
        x = math.log(max(r[0], min(r[-1], A / (12 * self.co.rev))))
        i = 0
        while i < len(r) - 2 and math.log(r[i + 1]) < x: i += 1
        w = (x - math.log(r[i])) / (math.log(r[i + 1]) - math.log(r[i]))
        return v[i] + (v[i + 1] - v[i]) * w

    def pm_chance(self, A):
        X = self.XFER
        if self.MODE == "xfer" and X:
            return self.up_chance(X["uNeed"] if X["cross"] else 0, X["lo"], X["up"], X["hi"])
        return (1 - self.pd_at(A)) ** (2 / 12)

    def stage_op(self):
        A, rev, M, gr, lag = self.g.amount, self.co.rev, self.g.maxPay, self.gain_rate(), self.lag()
        pocket = lambda S: annuity(S, 0.21, 84)[0]   # the whole monthly payment of a stage (seven years)
        S1 = min(A, f1e5(self.CAP()))
        if M is not None:
            while S1 > 0 and pocket(S1) > M: S1 -= 1e5 if S1 > 2e6 else 1e4
        o = {"kind": "stage", "now": S1, "S1": S1, "S2": A - S1, "d2": None, "room": 0, "full": False, "whole": S1 >= A}
        if S1 < 0.25 * A:   # less than a quarter of the goal fits today: still a stage 1 — the fallback when no move carries even a part
            o.update(small=True, covered=S1, left=A - S1, done=HORIZON,
                     parts=[{"what": "Очередь 2", "a": A - S1, "eff": None, "why": f"Сегодня в лимит входит только {mln(S1)} — лимит пересчитается по новым оборотам.", "kind": "next"}])
            return o
        for mth in range(1, 6):   # month 6 would open stage 2 on day 194 — past the horizon
            revM = rev * (1 + GROW) ** mth + (0.5 * gr * S1 if mth > lag else 0)
            capM = self.capK() * revM + (HIST * rev if mth >= 2 else 0)
            owed = owed_after(S1, 0.21, 84, mth); room = capM - owed
            o.update(room=max(0, room), owed=owed)
            if room >= o["S2"] and (M is None or pocket(S1) + pocket(o["S2"]) <= M):
                o["d2"] = mth * 30 + 14; o["full"] = o["d2"] <= HORIZON; break
        extra = min(o["room"], o["S2"])   # what of stage 2 opens within six months: the limit's room and the payment cap
        if not o["full"] and M is not None:
            while extra > 0 and pocket(S1) + pocket(extra) > M: extra -= 1e5 if extra > 2e6 else 1e4
        o["covered"] = A if o["full"] else min(A, S1 + max(0, extra)); o["left"] = A - o["covered"]
        o["done"] = o["d2"] or HORIZON
        return o

    def station_words(self):
        """The candidate steps' words: the language model's answer for this goal, else the demo's saved answer, else none."""
        if self.words:
            return "ai", self.words
        rows = None if self.custom_what() else T["STATIONS"].get(self.co.id, {}).get(self.g.type)
        return ("demo", rows) if rows else ("none", [])

    def stations(self, relax):
        g, co = self.g, self.co
        A, M, cap, L = g.amount, g.maxPay, self.CAP(), self.limit()
        mult = 2 if self.guar_like() else 1.5 if self.lease_ok() else 1
        final_pay = 0 if self.guar_like() else annuity(A, CREDIT_BASE - 0.02, 60 if self.lease_ok() else 84)[0]   # the goal's own payment
        out = []
        for w in self.station_words()[1]:
            op = w.get("op") if w.get("op") in OPS_X else "part"
            lo, hi = max(100000, 0.02 * A), min(T["OP_MAX"][op] * A, 0.6 * A, cap)
            sizes = [a for a in dict.fromkeys(r_step(f * A) for f in T["STEP_FR"]) if lo <= a <= hi]
            best, seen = None, []
            for a in sizes:
                e = self.eff_at(op, a)
                express = bool(L) and a <= L
                rate, days1 = (0.22, 2) if express else (0.20, 7)
                pay = annuity(a, rate, 36)[0]; s_gain = 0.5 * e["up"] * co.rev; pocket = pocket_of(pay, s_gain)
                if M is not None and pay + final_pay > M and not relax: continue   # the step and then the goal: the whole payment
                over = max(0, pay + final_pay - M) if M is not None else 0
                cap_now = mult * (self.capK() + HIST) * co.rev * (1 + e["up"])
                grow_max = max(0, math.floor((HORIZON - (days1 + e["days"] + SEASON + 14)) / 30))
                need = 0 if cap_now >= A else math.ceil(math.log(A / cap_now) / math.log(1 + GROW))
                cross = need <= grow_max; grow_m = min(need, grow_max)
                cap_h = cap_now * (1 + GROW) ** grow_m
                u_need = max(-0.99, A / (mult * (self.capK() + HIST) * co.rev * (1 + GROW) ** grow_max) - 1)   # the least uplift that still crosses
                x = dict(w, op=op, fit=w.get("fit") or T["OP_FIT"][op], a=a, express=express, rate=rate, days1=days1, pocket=pocket, over=over,
                         up=e["up"], lo=e["lo"], hi=e["hi"], eff=e["days"], cap2=cap_h, mult=mult, cross=cross, share=min(1, cap_h / A), growM=grow_m, uNeed=u_need,
                         totalDays=days1 + e["days"] + SEASON + grow_m * 30 + 14 if cross else HORIZON)
                if relax:
                    if best is None or x["over"] < best["over"]: best = x
                    continue
                if cross:
                    best = x; break
                seen.append(x)
            if best is None and seen:
                top = max(x["share"] for x in seen)
                best = next(x for x in seen if x["share"] >= top - 0.03)
            if best: out.append(best)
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
        if self.g.maxPay is not None: self.g.maxPay = max(self.g.maxPay, pay_floor(self.g.amount))   # the floor, as the screen applies it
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
            if S2["whole"] or S2.get("small"): trace["stage"] = "fail"   # the whole sum fits today (nothing to split) · stage 1 too small
            else: cand["stage"] = {"full": S2["full"], "share": S2["covered"] / A, "run": lambda S2=S2: self.run_split(S2)}
        else:
            trace["stage"] = "na"
        b0k = bl[0]["k"] if bl else "pay"
        if g["effect"] != "keep" and self.instant() and b0k != "pay":
            trace["xfer"] = "fail"            # within the express limit there is no limit to grow — unless the payment blocks
        elif g["effect"] != "keep":
            src, rows = self.station_words()
            xs = self.stations(False) if rows else []
            if not rows:
                trace["xfer"] = "na"          # nobody named a step for this goal: the engine does not invent one
            elif xs:
                x0 = xs[min(self.st.xi or 0, len(xs) - 1)]; full = bool(x0["cross"])   # the card on the map decides

                def run(x0=x0, xs=xs):
                    self.MODE, self.XFER = "xfer", dict(x0, list=xs)
                    p = self.base_plan(); p["mode"] = "xfer"; p["xs"] = xs
                    p["red"] = next((m for m in p["all"] if m["key"] == "c1>pm>c2" and m["payOk"]), None)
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
        fb = False
        if not op:   # nothing carries even a part: stage 1 — what the bank gives today within the limit and the payment cap
            S0 = self.stage_op(); S0["fallback"] = True
            p = self.run_split(S0); op = "stage"; fb = True
        full = (self.SPLIT["left"] <= 0) if fb else bool(cand.get(op, {}).get("full"))
        for o in has:
            trace[o] = ("pick" if full else "ppick") if o == op else ("alt" if cand[o]["full"] else "part")
        if fb:
            trace["stage"] = "pick" if full else "ppick"
        trace["watch"] = "on" if full else "pick"
        out = self._out(p, op, own or op, not full, trace, forced=bool(self.st.op) and op == self.st.op and op != own)
        out["fallback"] = fb
        return out

    def _out(self, p, op, own, partial, trace, forced=False):
        red = p["red"]
        return {
            "op": op, "own": own, "forced": forced, "partial": partial, "mode": p["mode"],
            "trace": {k: trace.get(k, "skip") for k in OPS},
            "red": None if not red else {k: red[k] for k in ("key", "ids", "all", "days", "P", "cost", "pay", "pocket", "firstDay", "firstSum", "selfPay", "termExt")}
                   | {"steps": [{"id": s["id"], "t0": s["t0"], "t1": s["t1"], "p": s["p"]} for s in red["steps"]]},
            "split": None if self.MODE != "split" else {k: v for k, v in self.SPLIT.items() if k != "parts"},
            "xfer": None if self.MODE != "xfer" else {k: self.XFER.get(k) for k in ("op", "short", "what", "why", "cond", "unknown", "a", "up", "lo", "hi", "eff", "cross", "share", "cap2", "totalDays", "pocket")},
            "paths": len(p["all"]), "ok": len(p["ok"]),
        }
