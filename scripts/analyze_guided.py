"""Analyze the guided-prompt fix: clean-subset table + HL scroll/back recovery + click-bias check."""
import json, glob, re, collections, sys, pathlib
sys.path.insert(0, "/gfs/space/private/xb/gui/gui-agent/scripts")
import clean_subset as cs

E = pathlib.Path("/gfs/space/private/xb/gui/gui-agent/experiments")


def coord(tag, sp):
    p = E / tag / "eval" / f"{sp}_metrics.json"
    return json.load(open(p)) if p.exists() else {}


def click_bias(tag, sp):
    """On scroll/back-gold steps, how often does the model emit click?"""
    files = glob.glob(str(E / tag / "eval" / f"{sp}_sh*.preds.jsonl"))
    sc = collections.Counter(); bk = collections.Counter()
    for f in files:
        for line in open(f):
            r = json.loads(line); gt = r["gt_type"]
            pt = (r.get("pred") or {}).get("action_type")
            if gt == "scroll": sc[pt] += 1
            if gt == "navigate_back": bk[pt] += 1
    return sc, bk


print("===== 完整 clean-subset 表 (Step-SR) — 含 guided =====")
rows = [("base", "coord_base", "som_A_base"),
        ("bank-12", "coord_bank12", "som_B_bank12"),
        ("bank-12 (guided)", None, "som_Bg_bank12"),
        ("LoRA", "coord_lora", "som_C_lora"),
        ("bank-12+LoRA", None, "som_D_bank12_lora"),
        ("bank-12+LoRA(guided)", None, "som_Dg_bank12_lora")]
print(f"{'方法':22s}{'coordLL':>9}{'SoM LL':>8}{'coordHL':>9}{'SoM HL':>8}")
for name, ct, st in rows:
    cl = coord(ct, "ac_low") if ct else {}
    ch = coord(ct, "ac_high") if ct else {}
    sl = cs.score_som(st, "ac_low"); sh = cs.score_som(st, "ac_high")
    if sl is None:
        print(f"{name:22s}  (待评测)"); continue
    print(f"{name:22s}{cl.get('Step_SR','—'):>9}{sl['Step_SR']:>8}{ch.get('Step_SR','—'):>9}{sh['Step_SR']:>8}")

print("\n===== HL scroll/back 恢复 (per-action SR) =====")
for label, orig, guided in [("bank-12", "som_B_bank12", "som_Bg_bank12"),
                            ("bank-12+LoRA", "som_D_bank12_lora", "som_Dg_bank12_lora")]:
    o = cs.score_som(orig, "ac_high"); g = cs.score_som(guided, "ac_high")
    if g is None:
        print(f"  {label}: guided 待评测"); continue
    print(f"\n  [{label}] HL Step-SR: orig {o['Step_SR']} -> guided {g['Step_SR']}")
    for k in ["click", "scroll", "navigate_back", "input_text", "open_app"]:
        os_ = o["per_action"].get(k, {}).get("SR", "-")
        gs = g["per_action"].get(k, {}).get("SR", "-")
        print(f"    {k:14s} orig={os_:>6}  guided={gs:>6}")

print("\n===== 点击偏置检查: scroll/back-gold 步上模型输出 click 的比例 (HL) =====")
for label, tag in [("bank-12 orig", "som_B_bank12"), ("bank-12 guided", "som_Bg_bank12"),
                   ("D orig", "som_D_bank12_lora"), ("D guided", "som_Dg_bank12_lora")]:
    sc, bk = click_bias(tag, "ac_high")
    if not sc:
        print(f"  {label}: (无preds)"); continue
    sct = sum(sc.values()); bkt = sum(bk.values())
    print(f"  {label:16s} scroll步->click {sc.get('click',0)}/{sct} ({sc.get('click',0)/max(1,sct)*100:.0f}%)"
          f" scroll {sc.get('scroll',0)}  |  back步->click {bk.get('click',0)}/{bkt} ({bk.get('click',0)/max(1,bkt)*100:.0f}%)")
