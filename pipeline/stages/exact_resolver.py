"""Per-piece rotation, solved jointly over all pieces with CP-SAT.

Candidates and the prior pose per piece come from ``stages.rotation_resolver``.
Objective: over every edge a piece
exposes, +1 if it mates male/female with the neighbouring piece's edge, -1 if
the pair sums > 0 (male/male or male/plain, the game's ``edges_match`` rule)
or a male faces an empty cell, 0 otherwise.
"""

import logging
import time
import zlib

from ortools.sat.python import cp_model

from stages.rotation_resolver import (
    CLS_TO_TYPE,
    DIR_OFFSET,
    OPPOSITE,
    candidate_set,
    piece_edges,
    prior_orientation,
)


log = logging.getLogger(__name__)

TIE_WEIGHT_MAX = 1000


def _tie_weight(x, y, pose):
    """Stable pseudo-random weight in [1, TIE_WEIGHT_MAX] for a piece's pose"""
    return zlib.crc32(f"{x},{y},{pose[0]},{pose[1]}".encode()) % TIE_WEIGHT_MAX + 1


def _pair_score(a, b):
    """Score of two abutting edge values: -1 illegal, +1 mated, 0 otherwise."""
    if a + b > 0:
        return -1
    if a * b == -1:
        return 1
    return 0


class ExactResolver:
    """Jointly optimal per-piece rotation (CP-SAT)."""

    def __init__(self, time_limit_s=10.0, workers=8):
        self.time_limit_s = time_limit_s
        self.workers = workers
        self.last_stats = {}
        self.last_ambiguity_complete = True

    def _entries(self, coords, pins, anchors):
        """One entry per piece (+ fixed anchors): candidates, prior, edges."""
        entries = []
        for c in coords:
            cls_i = c.get("cls")
            if cls_i not in CLS_TO_TYPE:
                continue
            default_type, mirror_type = CLS_TO_TYPE[cls_i]
            pin = pins.get((c["x"], c["y"]))
            if pin is not None:
                candidates, prior = [pin], pin
            else:
                candidates = candidate_set(c, default_type, mirror_type)
                prior = (default_type, prior_orientation(c, default_type))
            entries.append({"coord": c, "x": c["x"], "y": c["y"],
                            "candidates": candidates, "prior": prior})
        for a in anchors:
            pose = (a["kind"], a["orientation"])
            entries.append({"coord": None, "x": a["x"], "y": a["y"],
                            "candidates": [pose], "prior": pose})

        for e in entries:
            e["edges"] = []
            for type_name, o in e["candidates"]:
                e["edges"].append({
                    (e["x"] + c, e["y"] + r, d): v
                    for (r, c, d, v) in piece_edges(type_name, o)
                })
            keys = set(e["edges"][0])
            if any(set(ed) != keys for ed in e["edges"]):
                raise ValueError(f"candidates of piece at ({e['x']},{e['y']}) "
                                 "have different footprints")
        return entries

    @staticmethod
    def _score_tables(entries, neutral=frozenset()):
        """Unary and pairwise score tables over candidate indices.

        If two (mis-detected) pieces claim the same edge, the later one owns it.
        Edges facing a ``neutral`` cell (a piece is there, its connectors are
        unknown) score 0 whatever they are.
        """
        owner = {}
        for i, e in enumerate(entries):
            for key in e["edges"][0]:
                owner[key] = i

        unary = [[0] * len(e["candidates"]) for e in entries]
        pair = {}
        counted = set()
        for key, i in owner.items():
            if key in counted:
                continue
            col, row, d = key
            dc, dr = DIR_OFFSET[d]
            other = (col + dc, row + dr, OPPOSITE[d])
            counted.add(key)
            counted.add(other)
            j = owner.get(other)
            ei = entries[i]
            if j is None:
                if (col + dc, row + dr) in neutral:
                    continue
                for ci, ed in enumerate(ei["edges"]):
                    unary[i][ci] += _pair_score(ed[key], 0)
            elif j == i:
                for ci, ed in enumerate(ei["edges"]):
                    unary[i][ci] += _pair_score(ed[key], ed[other])
            else:
                a, b, ka, kb = (i, j, key, other) if i < j else (j, i, other, key)
                table = pair.setdefault((a, b), {})
                for ca, ea in enumerate(entries[a]["edges"]):
                    for cb, eb in enumerate(entries[b]["edges"]):
                        table[(ca, cb)] = table.get((ca, cb), 0) + _pair_score(ea[ka], eb[kb])
        return unary, pair

    def _model(self, entries, neutral=frozenset()):
        unary, pair = self._score_tables(entries, neutral)
        model = cp_model.CpModel()
        x = [[model.NewBoolVar(f"x{i}_{c}") for c in range(len(e["candidates"]))]
             for i, e in enumerate(entries)]
        for xs in x:
            model.AddExactlyOne(xs)

        terms = [(w, x[i][c]) for i, ws in enumerate(unary) for c, w in enumerate(ws) if w]
        for (a, b), table in pair.items():
            for (ca, cb), w in table.items():
                if w == 0:
                    continue
                y = model.NewBoolVar(f"y{a}_{ca}_{b}_{cb}")
                if w > 0:  # maximising pushes y up: bound it by both choices
                    model.AddImplication(y, x[a][ca])
                    model.AddImplication(y, x[b][cb])
                else:      # maximising pushes y down: force it when both chosen
                    model.AddBoolOr([x[a][ca].Not(), x[b][cb].Not(), y])
                terms.append((w, y))
        score = sum(w * v for w, v in terms)
        return model, x, score

    def _solver(self):
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = self.time_limit_s
        solver.parameters.num_workers = self.workers
        return solver

    # --- public API ---

    def resolve(self, coords, pins=None, anchors=None, neutral_cells=None):
        """Write ``type`` / ``resolved_rotation`` into every piece of ``coords``.

        ``pins``: optional ``{(x, y): (type_name, orientation)}`` of user-
        supplied ground truth; a pinned piece keeps exactly that pose.
        ``anchors``: optional list of ``{"x", "y", "kind", "orientation"}``
        start/ziel pseudo-pieces, fixed, constraining their neighbours, not
        written back into ``coords``.
        ``neutral_cells``: optional cells holding a piece whose connectors are
        unknown (left out by the user); edges facing them score 0.
        """
        pins, anchors = pins or {}, anchors or []
        t0 = time.perf_counter()
        entries = self._entries(coords, pins, anchors)
        model, x, score = self._model(entries, frozenset(neutral_cells or ()))

        # Lexicographic: maximise the score, then agreement with the prior,
        # then the fixed tie weights (only to make the optimum unique).
        n = len(entries)
        agree = sum(x[i][e["candidates"].index(e["prior"])]
                    for i, e in enumerate(entries) if e["prior"] in e["candidates"])
        tie = sum(_tie_weight(e["x"], e["y"], pose) * x[i][ci]
                  for i, e in enumerate(entries) for ci, pose in enumerate(e["candidates"]))
        tie_span = n * TIE_WEIGHT_MAX + 1
        model.Maximize((score * (n + 1) + agree) * tie_span + tie)
        solver = self._solver()
        status = solver.Solve(model)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            raise RuntimeError(f"CP-SAT found no solution (status {solver.StatusName(status)})")

        for i, e in enumerate(entries):
            ci = next(c for c, v in enumerate(x[i]) if solver.Value(v))
            e["choice"] = ci
            if e["coord"] is not None:
                e["coord"]["type"], e["coord"]["resolved_rotation"] = e["candidates"][ci]

        self.last_stats = {
            "score": int(solver.Value(score)),
            "optimal": status == cp_model.OPTIMAL,
            "solve_s": time.perf_counter() - t0,
            "pieces": sum(e["coord"] is not None for e in entries),
        }
        if not self.last_stats["optimal"]:
            log.warning("CP-SAT hit the %.0f s limit without proving the optimum; "
                        "the poses may differ between runs", self.time_limit_s)
        log.debug("score=%d optimal=%s time=%.0fms", self.last_stats["score"],
                  self.last_stats["optimal"], self.last_stats["solve_s"] * 1000)
        return coords

    def optimal_poses(self, coords, pins=None, anchors=None):
        """Every pose each piece takes in *some* score-optimal solution.

        Returns ``{(x, y): [(type, orientation), ...]}``. A piece with more than
        one pose is truly ambiguous: the connector model cannot decide it.
        Does not modify ``coords``. ``self.last_ambiguity_complete`` is False
        if the time limit hit before the search finished (then the lists are
        a lower bound).
        """
        pins, anchors = pins or {}, anchors or []
        entries = self._entries(coords, pins, anchors)
        model, x, score = self._model(entries)
        model.Maximize(score)
        solver = self._solver()
        if solver.Solve(model) != cp_model.OPTIMAL:
            raise RuntimeError("could not prove the optimum")
        best = int(solver.ObjectiveValue())

        # Cover search: among optimal solutions, find one using as many
        # (piece, pose) pairs not seen in any optimal solution so far; repeat
        # until the best such solution uses none, i.e. every optimal pose of
        # every piece has been seen.
        def record(s):
            for i, xs in enumerate(x):
                seen.add((i, next(c for c, v in enumerate(xs) if s.Value(v))))

        seen = set()
        record(solver)
        model.Add(score >= best)
        self.last_ambiguity_complete = True
        while True:
            unseen = [x[i][c] for i, xs in enumerate(x) for c in range(len(xs))
                      if (i, c) not in seen]
            if not unseen:
                break
            model.Maximize(sum(unseen))
            solver = self._solver()
            status = solver.Solve(model)
            if status == cp_model.OPTIMAL and solver.ObjectiveValue() == 0:
                break
            if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE) or solver.ObjectiveValue() == 0:
                # Out of time before proving no unseen pose remains.
                self.last_ambiguity_complete = False
                break
            record(solver)

        return {
            (e["x"], e["y"]): [p for c, p in enumerate(e["candidates"]) if (i, c) in seen]
            for i, e in enumerate(entries) if e["coord"] is not None
        }
