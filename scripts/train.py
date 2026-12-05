#!/usr/bin/env python3
"""Step 4: train one system at one size with CAT (re-running the same command resumes).

  python scripts/train.py --system S2 --lang fa --size 1h            # full run
  python scripts/train.py --system S1 --lang fa --size 1h --sanity   # overfit 50 utts, ~minutes
  python scripts/train.py --system PL --lang pl --size 1h            # Polish reproduction (= S2 recipe)

Systems: S1 = Whistle-small Conformer from scratch; S2 / PL = Whistle-small encoder + new
BPE-500 output layer (persian_asr.whistle.make_s2_init; JSON report next to the init file).
Same schedule for every system at a size (persian_asr.catrun.SCHEDULER, STEP_CAP).
Run inside tmux; afterwards the 3 best checkpoints are averaged to check/best-3.pt.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from persian_asr import catrun, whistle  # noqa: E402


def make_sanity_set(lang: str, n: int = 50) -> str:
    src = catrun.DATA / "prep" / lang / "train_1h"
    dst = catrun.DATA / "prep" / lang / f"sanity{n}"
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("feats.scp", "text"):
        lines = (src / f).read_text().splitlines(keepends=True)[:n]
        (dst / f).write_text("".join(lines))
    return dst.name


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", choices=["S1", "S1mono", "S2", "PL", "S2r", "P1", "P0"], required=True,
                    help="S1mono = S1 with CAT's own from-scratch recipe schedule (catrun.MONO_RECIPE). Round 2: "
                         "S2r = S2 with a ZWNJ-keeping (_id) BPE-500 tokenizer at every size (D7); "
                         "P1 = Whistle-small + phoneme CTC with added units (whistle.make_p1_init); "
                         "P0 = phoneme CTC from scratch with CAT's from-scratch schedule (D8, = S1mono's)")
    ap.add_argument("--lexicon", choices=["lg2p", "lvow"], help="P1/P0: lexicon (DATA/lexicon/<name>)")
    ap.add_argument("--lang", choices=["fa", "pl"], required=True)
    ap.add_argument("--size", choices=["10m", "1h", "10h", "full"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sanity", action="store_true", help="overfit 50 train utts (train = dev), 400-step cap")
    ap.add_argument("--bench-steps", type=int, default=0,
                    help="GPU benchmark: run id bench_<...>, checkpoint every N/2 steps, stop at N steps; the time "
                         "between the two checkpoints (exp/ckpt_times.json) gives steps/hour without start-up time")
    a = ap.parse_args()

    train_set = f"train_{a.size}"
    phoneme = a.system in ("P1", "P0")
    if phoneme:
        assert a.lang == "fa" and a.lexicon, "P1/P0 need --lang fa --lexicon"
        tok = catrun.ensure_lexicon_tokenizer(a.lexicon)
    else:
        # same tokenizer for S1/S2 at this size; S2r forces the ZWNJ-keeping _id tokenizer (D7)
        tok = catrun.ensure_tokenizer(a.lang, train_set, a.size, force_identity=a.system == "S2r")
    scheduler = json.loads(json.dumps(catrun.SCHEDULER))
    micro = catrun.MICRO_BATCH
    # P0 = S1 with phone units at every size (user 2026-12-05): 1h/10h use CAT's from-scratch recipe as S1-mono did;
    # full uses S1-full's schedule (catrun.SCHEDULER: Adam 3e-5, effective batch 128, 40k cap, same early stopping),
    # because CAT has no from-scratch recipe for the full set.
    if a.system == "S1mono" or (a.system == "P0" and a.size != "full"):
        r = catrun.MONO_RECIPE[a.size]  # KeyError for sizes CAT has no from-scratch recipe for
        scheduler["optimizer"]["kwargs"]["lr"] = r["lr"]
        scheduler["kwargs"]["min_step"] = catrun.MONO_MIN_STEP
        catrun.EFFECTIVE_BATCH, micro = r["batch"], r["micro"]
    if a.sanity:
        train_set = dev_set = make_sanity_set(a.lang)
        run_id = f"sanity_{a.lang}_{a.system}"
        scheduler["kwargs"].update(min_step=300)
        micro, cap, check_freq = 16, 400, 20
        catrun.EFFECTIVE_BATCH = 16
    else:
        dev_set = "dev_1h"
        run_id = (f"{a.lang}_{a.system}-{a.lexicon}_{a.size}_s{a.seed}" if phoneme
                  else f"{a.lang}_{a.system}_{a.size}_bpe{catrun.BPE_SIZE}{'_id' if a.system == 'S2r' else ''}_s{a.seed}")
        cap = catrun.STEP_CAP[a.size]
        check_freq = catrun.steps_per_epoch(catrun.n_lines(catrun.DATA / "prep" / a.lang / train_set / "text"))
        if a.bench_steps:
            run_id, cap, check_freq = "bench_" + run_id, a.bench_steps, a.bench_steps // 2
    catrun.ensure_workspace()

    init = None
    if a.system in ("S2", "PL", "S2r"):
        init = catrun.DATA / "init" / f"whistle-small_{tok.stem}_s{a.seed}.pt"
        if not init.exists():
            from cat.shared import tokenizer as tknz
            whistle.make_s2_init(catrun.WHISTLE_SMALL, init, tknz.load(str(tok)).vocab_size, seed=a.seed)
    elif a.system == "P1":
        init = catrun.DATA / "init" / f"whistle-small_{tok.stem}_s{a.seed}.pt"
        if not init.exists():
            from cat.shared import tokenizer as tknz
            mul = tknz.load(str(catrun.WHISTLE_SMALL.parent / "tokenizer_mul10.tknz"))
            whistle.make_p1_init(catrun.WHISTLE_SMALL, mul._units, tknz.load(str(tok))._units, init, seed=a.seed)
    exp = catrun.DATA / "exp" / run_id
    exp.mkdir(parents=True, exist_ok=True)
    if init is not None and Path(str(init) + ".json").exists():  # what was loaded/copied/added (synced with the run)
        (exp / "init_report.json").write_text(Path(str(init) + ".json").read_text(encoding="utf-8"), encoding="utf-8")
    if not (exp / "hyper-p.json").exists():
        catrun.write_exp(run_id, a.lang, a.system, train_set, dev_set, tok, a.seed, check_freq, init, scheduler, micro)
    info_f = exp / "run_info.json"
    info = json.loads(info_f.read_text()) if info_f.exists() else {
        "run_id": run_id, "system": a.system, "lang": a.lang, "size": a.size, "seed": a.seed, "lexicon": a.lexicon,
        "train_set": train_set, "dev_set": dev_set, "tokenizer": str(tok), "init_model": str(init) if init else None,
        "effective_batch": catrun.EFFECTIVE_BATCH, "micro_batch": micro, "check_freq": check_freq,
        "step_cap": cap, "scheduler": scheduler, "env": catrun.env_info(), "segments": []}

    if (exp / "check" / "best-3.pt").exists():
        print(f"{run_id}: already finished (check/best-3.pt exists)")
        return
    t0 = time.time()
    seg = catrun.run_cat(exp, (2, 3), exp / "train.log", cap)
    info["segments"].append(seg | {"started": time.strftime("%F %T", time.localtime(t0))})
    cl = catrun.read_checklist(exp)
    if a.bench_steps:
        tf = exp / "ckpt_times.json"
        t = {int(k): v for k, v in json.loads(tf.read_text()).items()} if tf.exists() else {}
        st = sorted(t)
        bench = {"run_id": run_id, "gpu": info["env"]["gpu"], "effective_batch": catrun.EFFECTIVE_BATCH,
                 "micro_batch": micro, "checkpoints": st, "segment_wall_s": seg["wall_s"], "returncode": seg["returncode"]}
        if len(st) >= 2:
            # the watcher polls every 20 s, so each timestamp is late by 0-20 s
            bench["s_per_step"] = round((t[st[-1]] - t[st[0]]) / (st[-1] - st[0]), 3)
            bench["steps_per_hour"] = round(3600 / bench["s_per_step"])
        (exp / "bench.json").write_text(json.dumps(bench, indent=1))
        print("BENCH", json.dumps(bench))
        sys.exit(0 if len(st) >= 2 else 1)
    finished = seg["returncode"] == 0 or seg["capped"]
    if finished and cl:
        catrun.average_best(exp)
        best = min(cl, key=lambda c: c["metric"])
        info.update(final_step=cl[-1]["step"], n_evals=len(cl), best_dev_loss=best["metric"], best_step=best["step"],
                    stop_reason="step cap" if seg["capped"] else "early stop (CAT TERMINATED)",
                    train_wall_s=round(sum(s["wall_s"] for s in info["segments"]), 1))
    info_f.write_text(json.dumps(info, indent=1))
    print(json.dumps({k: info.get(k) for k in ("run_id", "final_step", "best_step", "best_dev_loss", "stop_reason", "train_wall_s")}))
    if not finished:
        print(f"training did not finish (rc={seg['returncode']}); see {exp / 'train.log'}; re-run the same command to resume")
        sys.exit(1)


if __name__ == "__main__":
    main()
