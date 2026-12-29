"""Sweep the synthetic cold-start benchmark across entity-identity gaps.

Generates results/synthetic_sweep.json for the paper's generality figure.

The grid, the task parameters and the recorded field names must stay in step
with the artifact and with kprs.synthetic.run_benchmark. scripts/check_release.py
enforces that, because an earlier version of this file declared a different grid
from the one the checked-in artifact carried and read field names run_benchmark
does not return, so it could not regenerate its own output.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kprs.synthetic import make_cold_start_task, run_benchmark  # noqa: E402

gaps = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
seeds = [0, 1, 2, 3, 4]
task_parameters = dict(n_cells=100, n_drugs=40, test_drugs=8, noise=0.3)

out = {"gaps": gaps, "seeds": seeds,
       "task_parameters": task_parameters, "rows": []}
for gap in gaps:
    for seed in seeds:
        task = make_cold_start_task(novelty_gap=gap, seed=seed,
                                    **task_parameters)
        r = run_benchmark(task)
        out["rows"].append({
            "gap": gap, "seed": seed,
            "nw_test_pcc": r["nw_test_pcc"],
            "head_test_pcc": r["head_test_pcc"],
            "nw_all_pcc": r["nw_all_pcc"],
            "head_all_pcc": r["head_all_pcc"],
        })
        print(f"gap={gap} seed={seed}  NW={r['nw_test_pcc']:.3f} "
              f"Head={r['head_test_pcc']:.3f}", flush=True)

destination = (Path(__file__).resolve().parents[1]
               / "results/synthetic_sweep.json")
destination.parent.mkdir(parents=True, exist_ok=True)
destination.write_text(json.dumps(out, indent=2))
print("saved", destination)
