"""Show progress of every run in runtime_kltn* (rounds done, kappa, Dice, weights)."""
import glob, json, os
for f in sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "runtime_kltn*", "*", "summary.json"))):
    s = json.load(open(f)); name = "/".join(os.path.normpath(f).split(os.sep)[-3:-1])
    r = s["rounds"]; print(f"{name}: {len(r)} rounds")
    for x in r:
        c = x["clients"]
        print(f"  r{x['round']} kappa={x['kappa']:.3f} mean={x['mean_target']:.4f} worst={x['worst_target']:.4f} "
              f"shen={x['global_dice']['shenzhen']:.4f} rho={[round(v['rho'],3) for v in c.values()]} "
              f"w={[round(v['weight'],3) for v in c.values()]}")
