#!/usr/bin/env python3
"""Camera motion and object displacement under a background similarity transform."""
import argparse, collections, json, os, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from motionbench import instrument as I                         # noqa: E402
from motionbench.containers import Reading                      # noqa: E402
from motionbench.io import load_built                           # noqa: E402

M = os.environ.get("MOPROBE_ROOT", "moprobe")                 # MoProbe working root (see docs/MOPROBE.md)
OPEN = ["wan22_a14b", "wan22_ti2v5b", "hunyuan15_480p", "cogvideox15_5b", "ltx23"]
OURS = ["moplan", "moplan_norl", "wan_p448", "moplan_zero", "moplan_nosft"]    # MoPlan + ablation arms + base under the MoPlan protocol, never pooled into OPEN5
MODELS = OPEN + OURS
NICE = {"wan22_a14b": "Wan2.2-I2V-A14B", "wan22_ti2v5b": "Wan2.2-TI2V-5B", "hunyuan15_480p": "HunyuanVideo-1.5",
        "cogvideox15_5b": "CogVideoX1.5-5B", "ltx23": "LTX-2.3", "moplan": "MoPlan (final)", "moplan_norl": "MoPlan no RL", "wan_p448": "Wan-A14B (our protocol)", "moplan_zero": "MoPlan zero plan", "moplan_nosft": "MoPlan RAFT w/o SFT", "OPEN5": "5 models pooled"}
DIRV = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
CX, CY = 224.0, 128.0
from motionbench.metrics.camera_rule import CAM_TRANS_PX as T_TR, CAM_ZOOM as T_ZOOM, CAM_ROT_DEG as T_ROT, WITNESS_PX, verdict   # noqa: E402  one camera rule for every analysis


from motionbench.camera import fit_camera, similarity, inverse_displacement  # noqa: E402, F401

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    # expected directions (the dirbal real direction and the fx instructed side)
    feats = {f["sid"]: f for f in (json.loads(l) for l in open(f"{M}/dirbal/sel/features.jsonl")) if f.get("ok")}
    expect = {}
    for r in (json.loads(l) for l in open(f"{M}/dirbal/sel/gen_manifest.jsonl")):
        f = feats.get(r["item_sid"])
        if f and r["variant"] == "explicit":
            g = f["g"]; expect[("dirbal", r["sid"])] = (f["mover"], ("right" if g[0] > 0 else "left") if abs(g[0]) >= abs(g[1]) else ("down" if g[1] > 0 else "up"), f["cell"])
    picks = {p["sid"]: p for p in json.load(open(f"{M}/fx/pick2x2.json"))}
    for r in (json.loads(l) for l in open(f"{M}/fx/sel/gen_manifest_s0.jsonl")):
        if r.get("exp") == "exp2" and r.get("side"):
            d = json.load(open(f"{picks[r['item_sid']]['items_dir']}/items/{r['item_sid']}.json"))
            expect[("fx", r["sid"])] = (d["matched"][r["target_cat"]], r["side"], "exp2")
    # audit-flagged clips
    flagged = {}
    try:
        ids = set(json.load(open(f"{M}/audit/camera_flagged_ids.json")))
        for s in json.load(open(f"{M}/audit/spec.json")):
            if s["id"] in ids:
                for p in s["panels"]:
                    if p.get("kind") == "gen":
                        flagged[(p["set"], p["arm"], p["sid"], int(p.get("seed", 0)))] = s["id"]
    except Exception as e:
        print("audit mapping unavailable:", e)
    cache = {}
    def built(st, base):
        idir = {"cfset": "items_cfset", "dirbal": "items_dirbal", "fx": "items_fx"}[st]
        if (idir, base) not in cache:
            try:
                cache[(idir, base)] = load_built(f"{M}/{idir}", base)
            except Exception:
                cache[(idir, base)] = None
        return cache[(idir, base)]
    recs = []
    for st in ("cfset", "dirbal", "fx"):
        for p in sorted(Path(f"{M}/{st}_eval/measure").glob("*.measure.npz")):
            arm, sid, seed = p.name[:-len(".measure.npz")].split("__")
            if arm not in MODELS:
                continue
            base = sid.split("-")[0]; b = built(st, base)
            if b is None or b[3] is None:
                continue
            d, it, masks, ref = b
            r = Reading.from_npz(p)
            if r.bg_disp is None:
                continue
            p0, kind = I.background_points(masks, *masks.shape[1:3])
            if len(p0) != r.bg_disp.shape[0]:
                continue
            fit, Rs, ts = fit_camera(p0, r.bg_disp, r.bg_ok & (kind == 0)[:, None], geom=d.get("geometry"))
            good = np.isfinite(fit[:, 0])
            zoom = float(np.nanmax(np.abs(np.log(fit[good, 0])))) if good.any() else np.nan
            rot = float(np.nanmax(np.abs(fit[good, 1]))) if good.any() else np.nan
            tr = float(np.nanmax(fit[good, 2])) if good.any() else np.nan
            roles = d.get("roles") or []
            statics = [k for k in range(min(r.n_objects, ref.reading.n_objects)) if ref.static[k] and (k >= len(roles) or roles[k] != "hand")]
            raw_pk = [float(np.linalg.norm(r.disp[k][r.ok[k]], axis=-1).max()) for k in statics if r.ok[k].any()]
            shift = float(np.median(raw_pk)) if len(raw_pk) >= 2 else np.nan
            cond = sid.split("-")[1] if "-" in sid else "plain"; cond = cond if cond in ("nx", "ex", "cf") else "other"
            rec = dict(set=st, arm=arm, sid=sid, seed=int(seed[1:]), cond=cond, trans=tr, zoom=zoom, rot=rot, shift=shift,
                       lost=float(np.mean(~good[1:])) if len(good) > 1 else 1.0, flagged=flagged.get((st, arm, sid, int(seed[1:]))))
            rec["verdict"] = verdict(tr, zoom, rot, rec["lost"], None if not np.isfinite(shift) else shift)   # camera_rule.verdict
            # expected-direction cases: image vs world displacement at 2 s
            e = expect.get((st, sid))
            if e and int(seed[1:]) == 0:
                k, dname, label = e
                if k < r.n_objects and r.ok[k].sum() >= 2:
                    tt = min(2.0, float(r.times[r.ok[k]][-1])); f2 = int(np.argmin(np.abs(r.times - tt)))
                    if r.ok[k][f2] and np.isfinite(fit[f2, 0]):
                        img = r.disp[k][f2]; pos0 = r.pos0[k]
                        world = inverse_displacement(pos0, img, np.column_stack((fit[f2, 0] * Rs[f2], ts[f2])))
                        u = np.array(DIRV[dname], float)
                        iy, wy = float(img @ u), float(world @ u)
                        ang = lambda v: float(np.degrees(np.arccos(np.clip(v @ u / (np.linalg.norm(v) + 1e-9), -1, 1))))
                        rec.update(label=label, expected=dname, img_u=iy, world_u=wy, img_yes=bool(np.linalg.norm(img) >= 8 and ang(img) <= 60),
                                   world_yes=bool(np.linalg.norm(world) >= 8 and ang(world) <= 60), cam_share=(1 - wy / iy) if iy >= 8 else None)
            recs.append(rec)
    L = ["# Camera motion, second look (similarity fit of the background grid)", "",
         "## How often the camera moves in generated clips (all measured clips)", "",
         "| model | clips | translation >= 8 px | zoom >= 10 % | rotation >= 3° | any of the three | scene shift (static objects move together) | grid lost (>= 50 % frames unfit) |",
         "|---|---|---|---|---|---|---|---|"]
    res = {}
    for arm in MODELS + ["OPEN5"]:
        xs = [x for x in recs if (x["arm"] in OPEN if arm == "OPEN5" else x["arm"] == arm)]
        if not xs:
            continue
        tr = np.array([x["trans"] for x in xs]); zm = np.array([x["zoom"] for x in xs]); ro = np.array([x["rot"] for x in xs])
        anyc = (tr >= T_TR) | (zm >= T_ZOOM) | (ro >= T_ROT)
        sh = [x for x in xs if np.isfinite(x["shift"])]; shift = [x["shift"] >= WITNESS_PX for x in sh]
        res[f"any/{arm}"] = dict(n=len(xs), trans=float(np.nanmean(tr >= T_TR)), zoom=float(np.nanmean(zm >= T_ZOOM)), rot=float(np.nanmean(ro >= T_ROT)), any=float(np.nanmean(anyc)),
                                shift=float(np.mean(shift)) if shift else None, shift_n=len(sh), lost=float(np.mean([x["lost"] >= 0.5 for x in xs])))
        L.append(f"| {NICE[arm]} | {len(xs)} | {np.nanmean(tr >= T_TR):.2f} | {np.nanmean(zm >= T_ZOOM):.2f} | {np.nanmean(ro >= T_ROT):.2f} | **{np.nanmean(anyc):.2f}** | "
                 f"{np.mean(shift) if shift else float('nan'):.2f} (n {len(sh)}) | {np.mean([x['lost'] >= 0.5 for x in xs]):.2f} |")
    L += ["", "## By text condition (original 5 open models pooled)", "", "| condition | clips | translation >= 8 | zoom >= 10 % | any | scene shift |", "|---|---|---|---|---|---|"]
    for cond in ("nx", "ex", "cf", "other"):
        xs = [x for x in recs if x["arm"] in OPEN and x["cond"] == cond]
        if not xs:
            continue
        tr = np.array([x["trans"] for x in xs]); zm = np.array([x["zoom"] for x in xs]); ro = np.array([x["rot"] for x in xs])
        sh = [x["shift"] >= WITNESS_PX for x in xs if np.isfinite(x["shift"])]
        L.append(f"| {cond} | {len(xs)} | {np.nanmean(tr >= T_TR):.2f} | {np.nanmean(zm >= T_ZOOM):.2f} | {np.nanmean((tr >= T_TR) | (zm >= T_ZOOM) | (ro >= T_ROT)):.2f} | {np.mean(sh) if sh else float('nan'):.2f} |")
    L += ["", "## Expected-direction movers: is the apparent motion made by the camera?", "",
          "| model | clips | image-space yes | world yes | substitution (image yes, world no) | camera share median on image-yes | share >= 0.5 (camera makes most of it) | share <= -0.5 (tracking shot) |",
          "|---|---|---|---|---|---|---|---|"]
    for arm in MODELS + ["OPEN5"]:
        xs = [x for x in recs if "img_yes" in x and (x["arm"] in OPEN if arm == "OPEN5" else x["arm"] == arm)]
        if not xs:
            continue
        sh = [x["cam_share"] for x in xs if x["cam_share"] is not None]
        sub = [x["img_yes"] and not x["world_yes"] for x in xs]
        res[f"dir/{arm}"] = dict(n=len(xs), img=float(np.mean([x["img_yes"] for x in xs])), world=float(np.mean([x["world_yes"] for x in xs])), substitution=float(np.mean(sub)),
                                share_med=float(np.median(sh)) if sh else None, share_ge05=float(np.mean(np.array(sh) >= 0.5)) if sh else None, share_le05=float(np.mean(np.array(sh) <= -0.5)) if sh else None)
        L.append(f"| {NICE[arm]} | {len(xs)} | {np.mean([x['img_yes'] for x in xs]):.2f} | {np.mean([x['world_yes'] for x in xs]):.2f} | **{np.mean(sub):.2f}** | "
                 f"{np.median(sh) if sh else float('nan'):+.2f} | {np.mean(np.array(sh) >= 0.5) if sh else float('nan'):.2f} | {np.mean(np.array(sh) <= -0.5) if sh else float('nan'):.2f} |")
    L += ["", "## By scene kind (original 5 open models pooled)", "", "| kind | clips | image yes | world yes | substitution | camera share median |", "|---|---|---|---|---|---|"]
    for lab in sorted({x["label"] for x in recs if "label" in x}):
        xs = [x for x in recs if x["arm"] in OPEN and x.get("label") == lab]; sh = [x["cam_share"] for x in xs if x["cam_share"] is not None]
        L.append(f"| {lab} | {len(xs)} | {np.mean([x['img_yes'] for x in xs]):.2f} | {np.mean([x['world_yes'] for x in xs]):.2f} | {np.mean([x['img_yes'] and not x['world_yes'] for x in xs]):.2f} | {np.median(sh) if sh else float('nan'):+.2f} |")
    L += ["", "## The clips the human audit flagged as camera motion", "", "| audit item | clip | translation | zoom | rotation | static-object shift | grid lost |", "|---|---|---|---|---|---|---|---|"]
    for x in sorted([x for x in recs if x["flagged"]], key=lambda x: x["flagged"]):
        L.append(f"| {x['flagged']} | {x['arm']} {x['sid']} | {x['trans']:.0f} | {x['zoom']:.2f} | {x['rot']:.1f} | {x['shift'] if np.isfinite(x['shift']) else float('nan'):.0f} | {x['lost']:.2f} |")
    json.dump(res, open(out / "camera_deep.json", "w"), indent=1)
    with open(out / "camera_deep_records.jsonl", "w") as fh:
        for x in recs:
            fh.write(json.dumps(x, default=float) + "\n")
    (out / "camera_deep.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
