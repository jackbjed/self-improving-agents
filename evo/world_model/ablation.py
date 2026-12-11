"""The corrected adaptation ablations of the Ada-EVO-MPC programs: evaluation-time interventions on the world-model
interface that keep the simulator's physical parameters at the episode's first build. The frozen program and its world
are unchanged. The two protocols' programs need different interventions:

  nominal_fixed   (standard protocol) the program is told that dynamics adaptation is unavailable (wm_available()["dynamics_adaptation"] is False), so it skips the replays that
                  identify friction and
                  never adopts a new friction or slide constant; every later estimate's physical entries (the objects'
                  mu, mass, density, spin, roll, condim; the table's mu) are reset to the first build's, and
                  fixed_dynamics is forced off so that model() keeps the program's own first estimate.
  nominal_pinned  (high-precision protocol) the program is told nothing different and runs as in the primary
                  evaluation, replays included; only the physical entries of every estimate (at any depth) are pinned
                  to the first build's. Shapes (pieces, thickness, contact margin) pass through, so a program that
                  adapts its contact margin still does.

Neither is the framework's dynamics lock (the `locked` variant: budget lock_dynamics), which refuses any build whose
physics differ from the model world's reference scene and so imposes that scene's physics instead of the program's
own estimate. Both record what they did in result.json, world_model.nominal_fixed."""

import copy

from evo.world_model import client as W

PHYS_OBJ = ("mu", "mass", "density", "density_scale", "spin", "roll", "condim")


class NominalFixedClient(W.WMClient):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._first, self._rewrites, self._builds, self._normalized = None, 0, 0, 0

    def wm_available(self):
        av = super().wm_available()
        return dict(av, dynamics_adaptation=False) if isinstance(av, dict) else av

    def wm_reset(self, objects=None, estimate=None, absent="keep", settle_s=0.0, at_s=None):
        if isinstance(estimate, dict):
            e = copy.deepcopy(estimate)
            e["fixed_dynamics"] = False
            objs = [o for o in (e.get("objects") or []) if isinstance(o, dict)]
            self._builds += 1
            if self._first is None:
                for o in objs:
                    o.pop("density_scale", None)
                self._first = dict(
                    table_mu=e.get("table_mu"),
                    objects=[{k: o[k] for k in PHYS_OBJ if k in o} for o in objs],
                )
            else:
                ch = False
                if "table_mu" in e and e.get("table_mu") != self._first["table_mu"]:
                    e["table_mu"] = self._first["table_mu"]
                    ch = True
                norm = False
                for o, f in zip(objs, self._first["objects"]):
                    for k in PHYS_OBJ:
                        if k in f and o.get(k) != f[k]:
                            o[k] = f[k]
                            ch = True
                        elif k not in f and k in o:
                            neutral = k == "density_scale" and float(o[k]) == 1.0
                            o.pop(k)
                            ch, norm = (ch or not neutral), (norm or neutral)
                self._rewrites += int(ch)
                self._normalized += int(norm and not ch)
            estimate = e
        return super().wm_reset(objects, estimate, absent, settle_s, at_s=at_s)

    def close(self):
        out = super().close()
        if isinstance(out, dict):
            out["nominal_fixed"] = dict(
                first_physics=self._first,
                estimate_builds=self._builds,
                physics_pinned_back=self._rewrites,
                only_neutral_density_scale_removed=self._normalized,
                note="evaluation-time ablation: adaptation hidden, physics pinned to the first build",
            )
        return out


PHYS = (
    "mu",
    "table_mu",
    "mass",
    "density",
    "density_scale",
    "friction",
    "spin",
    "roll",
    "condim",
    "fixed_dynamics",
)


def _phys(x, path=()):
    out = {}
    if isinstance(x, dict):
        for k, v in x.items():
            if k in PHYS:
                out[path + (k,)] = copy.deepcopy(v)
            else:
                out.update(_phys(v, path + (k,)))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            out.update(_phys(v, path + (i,)))
    return out


def _set(x, path, v):
    for p in path[:-1]:
        x = x[p]
    x[path[-1]] = v


class NominalPinnedClient(W.WMClient):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._first, self._builds, self._pinned, self._keys = None, 0, 0, {}

    def wm_reset(self, objects=None, estimate=None, absent="keep", settle_s=0.0, at_s=None):
        if isinstance(estimate, dict):
            e = copy.deepcopy(estimate)
            self._builds += 1
            cur = _phys(e)
            if self._first is None:
                self._first = cur
            else:
                ch = False
                for path, v in cur.items():
                    if path in self._first and v != self._first[path]:
                        try:
                            _set(e, path, copy.deepcopy(self._first[path]))
                            ch = True
                            self._keys[path[-1]] = self._keys.get(path[-1], 0) + 1
                        except (KeyError, IndexError, TypeError):
                            pass
                self._pinned += int(ch)
            estimate = e
        return super().wm_reset(objects, estimate, absent, settle_s, at_s=at_s)

    def close(self):
        out = super().close()
        if isinstance(out, dict):
            out["nominal_fixed"] = dict(
                first_physics={"/".join(map(str, k)): v for k, v in (self._first or {}).items()},
                estimate_builds=self._builds,
                builds_pinned_back=self._pinned,
                pinned_keys=self._keys,
                mechanism="physics pinned to the first build; the program is told nothing (wm_available unchanged)",
            )
        return out


CLIENTS = {"nominal_fixed": NominalFixedClient, "nominal_pinned": NominalPinnedClient}
