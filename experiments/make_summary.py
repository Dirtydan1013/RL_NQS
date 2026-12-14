"""One row per saved run: settings that differ from the script defaults, and the outcome.

    python experiments/make_summary.py   # writes summary/runs_{sampled,exact,supervised}.csv, summary/arms_sampled.csv

Reads results/strain_*.json (experiments/sampled_train.py), results/train_*.json
(experiments/exact_train.py) and results/sfit_*.json (experiments/supervised_fit.py).
arms_sampled.csv pools the sampled runs that differ only in the seed. An error level counts as
reached when a logged evaluation (every --eval-every steps, exact energy) is below it.
run_list is the scripts/runs_<name>.txt that launched the run (the first one, by file date,
when a name appears in two lists). The defaults are read from the current scripts; a key missing from an old result file is
taken to have had the default value, which is how the flags were added.
"""

import ast
import csv
import glob
import json
import os
import re
import statistics

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SHOWN = {"tag", "n_sites", "j2", "d_model", "n_layers", "seed", "method", "steps", "eval_every", "val_every", "log_every"}


def script_defaults(path):
    """{dest: default} of every ap.add_argument(...) call in a script."""
    out = {}
    for node in ast.walk(ast.parse(open(path).read())):
        if not (isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument"):
            continue
        dest = node.args[0].value.lstrip("-").replace("-", "_")
        kw = {k.arg: k.value for k in node.keywords}
        if "action" in kw and kw["action"].value == "store_true":
            out[dest] = False
        elif "default" in kw:
            out[dest] = ast.literal_eval(kw["default"])
        else:
            out[dest] = None
    return out


def settings(args, defaults):
    """'key=value' for every argument that is not at its default (and is not its own column)."""
    parts = []
    for k, v in args.items():
        if k in SHOWN or k not in defaults:
            continue
        if v != defaults[k]:
            parts.append(f"{k}={v}")
    return " ".join(parts)


def run_lists():
    """{tag: name of the scripts/runs_<name>.txt that lists it}

    A tag listed in several files (a later list repeating earlier runs, e.g. stepJ2 after stepJ) goes to the
    first one in name order, which is the earlier list.  File dates are not used: a clone does not keep them.
    """
    out = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "scripts", "runs_*.txt"))):
        for line in open(f):
            tok = line.split()
            if tok and not tok[0].startswith("#"):
                out.setdefault(tok[0], os.path.basename(f)[5:-4])
    return out


def first_below(steps, err, lvl):
    for s, e in zip(steps, err):
        if e == e and e < lvl:
            return s
    return ""


def fmt(x):
    if isinstance(x, float):
        return f"{x:.4g}"
    return x


def sampled_rows():
    defaults = script_defaults(os.path.join(ROOT, "experiments", "sampled_train.py"))
    lists, rows = run_lists(), []
    for f in sorted(glob.glob(os.path.join(ROOT, "results", "strain_*.json"))):
        d = json.load(open(f))
        a, log, fin = d["args"], d["log"], d.get("final", {})
        err = [e for e in log["rel_err"]]
        finite = [e for e in err if e == e]
        last = log["step"][-1] if log["step"] else -1
        rows.append(
            {
                "run_list": lists.get(a["tag"], ""),
                "tag": a["tag"],
                "n_sites": a["n_sites"],
                "j2": a["j2"],
                "d_model": a["d_model"],
                "n_layers": a["n_layers"],
                "n_params": d["n_params"],
                "method": a["method"],
                "seed": a["seed"],
                "settings": settings(a, defaults),
                "steps": a["steps"],
                "last_logged_step": last,
                "stopped_early": int(last < a["steps"] - a["eval_every"]),
                "final_rel_err": fin.get("rel_err", ""),
                "min_rel_err": min(finite) if finite else "",
                "step_below_1e-2": first_below(log["step"], err, 1e-2),
                "step_below_1e-3": first_below(log["step"], err, 1e-3),
                "step_below_1e-4": first_below(log["step"], err, 1e-4),
                "final_gs_infid": fin.get("gs_infid", ""),
                "final_max_mz": fin.get("max_mz", ""),
                "final_trans": fin.get("trans", ""),
                "final_w_exc": fin.get("w_exc", ""),
                "grad_evals": d.get("grad_evals", ""),
                "n_rejected": d.get("n_rejected", ""),
                "time_s": log["time"][-1] if log.get("time") else "",
            }
        )
    return rows


def exact_rows():
    defaults = script_defaults(os.path.join(ROOT, "experiments", "exact_train.py"))
    lists, rows = run_lists(), []
    for f in sorted(glob.glob(os.path.join(ROOT, "results", "train_*.json"))):
        d = json.load(open(f))
        a, log = d["args"], d["log"]
        err = log["rel_err"]
        finite = [e for e in err if e == e]
        rows.append(
            {
                "run_list": lists.get(a["tag"], ""),
                "tag": a["tag"],
                "n_sites": a["n_sites"],
                "j2": a["j2"],
                "d_model": a["d_model"],
                "n_layers": a["n_layers"],
                "n_params": d["n_params"],
                "method": a["method"],
                "seed": a["seed"],
                "settings": settings(a, defaults),
                "steps": a["steps"],
                "last_logged_step": log["step"][-1] if log["step"] else -1,
                "last_rel_err": err[-1] if err else "",
                "min_rel_err": min(finite) if finite else "",
                "step_below_1e-3": first_below(log["step"], err, 1e-3),
                "step_below_1e-5": first_below(log["step"], err, 1e-5),
                "last_gs_infid": log["gs_infid"][-1] if log.get("gs_infid") else "",
                "grad_evals": d.get("grad_evals", ""),
                "time_s": log["time"][-1] if log.get("time") else "",
            }
        )
    return rows


def supervised_rows():
    defaults = script_defaults(os.path.join(ROOT, "experiments", "supervised_fit.py"))
    lists, rows = run_lists(), []
    for f in sorted(glob.glob(os.path.join(ROOT, "results", "sfit_*.json"))):
        d = json.load(open(f))
        a, fin = d["args"], d["final"]
        rows.append(
            {
                "run_list": lists.get(a["tag"], ""),
                "tag": a["tag"],
                "n_sites": a["n_sites"],
                "j2": a["j2"],
                "d_model": a["d_model"],
                "n_layers": a["n_layers"],
                "n_params": d["n_params"],
                "seed": a["seed"],
                "settings": settings(a, defaults),
                "steps": a["steps"],
                "final_rel_err": fin.get("rel_err", ""),
                "final_infid": fin.get("infid", ""),
                "final_amp_infid": fin.get("amp_infid", ""),
                "final_sign_wrong_w": fin.get("sign_wrong_w", ""),
                "time_s": fin.get("time", ""),
            }
        )
    return rows


def arm_rows(rows):
    """Runs that differ only in the seed, pooled: how many reach each level and the spread of the final error."""
    groups = {}
    for r in rows:
        arm = re.sub(r"^[SRC]\d+_", "", re.sub(r"_s\d+$", "", r["tag"]))
        groups.setdefault((r["run_list"], arm), []).append(r)
    out = []
    for (run_list, arm), g in groups.items():
        fin = sorted(r["final_rel_err"] for r in g if r["final_rel_err"] != "" and r["final_rel_err"] == r["final_rel_err"])
        hit = sorted(r["step_below_1e-3"] for r in g if r["step_below_1e-3"] != "")
        row = {
            "run_list": run_list,
            "arm": arm,
            "n_sites": g[0]["n_sites"],
            "j2": g[0]["j2"],
            "n_params": g[0]["n_params"],
            "method": g[0]["method"],
            "settings": g[0]["settings"],
            "steps": g[0]["steps"],
            "n_runs": len(g),
            "n_below_1e-2": sum(r["step_below_1e-2"] != "" for r in g),
            "n_below_1e-3": len(hit),
            "n_below_1e-4": sum(r["step_below_1e-4"] != "" for r in g),
            "median_step_below_1e-3": statistics.median(hit) if hit else "",
            "final_rel_err_min": fin[0] if fin else "",
            "final_rel_err_median": statistics.median(fin) if fin else "",
            "final_rel_err_max": fin[-1] if fin else "",
            "tag": arm,
        }
        out.append(row)
    return out


def write(path, rows):
    rows.sort(key=lambda r: (r["run_list"], natural(r)))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=[k for k in rows[0] if not (k == "tag" and "arm" in rows[0])], extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(v) for k, v in r.items()})
    print(f"{os.path.relpath(path, ROOT)}: {len(rows)} rows")


def natural(row):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", row["tag"])]


def main():
    out_dir = os.path.join(ROOT, "summary")
    os.makedirs(out_dir, exist_ok=True)
    sampled = sampled_rows()
    write(os.path.join(out_dir, "runs_sampled.csv"), sampled)
    write(os.path.join(out_dir, "arms_sampled.csv"), arm_rows(sampled))
    write(os.path.join(out_dir, "runs_exact.csv"), exact_rows())
    write(os.path.join(out_dir, "runs_supervised.csv"), supervised_rows())


if __name__ == "__main__":
    main()
