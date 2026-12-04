#!/usr/bin/env python3
"""Round-2 decoding and D9 scoring, in two stages so the GPU is only held for the forward pass.

  python scripts/round2/decode_r2.py --run-id fa_P1-lg2p_10h_s0 --stage logprobs   # GPU: best-3.pt -> log-prob arks
  python scripts/round2/decode_r2.py --run-id fa_P1-lg2p_10h_s0 --stage score      # CPU: greedy, no-LM, LM; D9

Stage `score` (Colab CPU runtime; the arks come from Drive):
- greedy: subword systems -> text -> D9 text metrics; phoneme systems -> phone string -> PER against
  DATA/lexicon/<lex>/labels/<set>.phn (no word-level greedy output exists for a phoneme model).
- nolm:   the run's tokenizer + flat0 graph (DATA/graph/r2/<tok>__flat0, scripts/round2/step3_graphs.py) at lmwt 1 =
          lexicon/vocabulary-constrained decoding with LM weight 0 (see step3_graphs.py) -> D9 text metrics.
- lm:     <tok>__fa_clean graph; the LM weight is swept on DEV ONLY (WER as written, as in round 1; the sweep is
          extended upward while the best weight is the largest tried), then applied to dev and test -> D9.
Hypotheses are normalized with the round-1 normalizer before scoring (as round 1's decode_eval.py).
Writes exp/<run>/decode/scores_r2.json and replaces this run's rows in results/round2/results_r2.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from persian_asr import catrun, decoding, metrics_r2  # noqa: E402
from persian_asr.normalize_fa import normalize  # noqa: E402

LMWTS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
FIELDS = ["run_id", "system", "lexicon", "units", "hours", "set", "decoding", "lm", "lm_weight",
          "wer", "wer_zwnj_sp", "cer", "cer_segfree", "per", "n_utts", "best_step", "final_step", "stop_reason",
          "train_wall_h", "gpu", "date"]


def write_hyp(p: Path, hyp: dict[str, str]) -> None:
    p.write_text("".join(f"{u}\t{hyp[u]}\n" for u in sorted(hyp)), encoding="utf-8")


def greedy_units(ark_dir: Path, tok_file: Path) -> dict[str, str]:
    """CTC greedy -> space-separated unit names (phones), blank (0) removed, repeats merged."""
    import kaldiio
    import numpy as np
    from cat.shared import tokenizer as tknz
    tk = tknz.load(str(tok_file))
    names = {i: u for u, i in tk._units.items()}
    out = {}
    for ark in sorted(ark_dir.glob("decode.*.ark")):
        for u, lp in kaldiio.load_ark(str(ark)):
            ids = lp.argmax(-1)
            keep = [int(t) for t, prev in zip(ids, np.concatenate([[-1], ids[:-1]])) if t != prev and t != 0]
            out[u] = " ".join(names[i] for i in keep)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--stage", choices=["logprobs", "score"], required=True)
    ap.add_argument("--sets", nargs="+", default=["dev", "test"], help="the first set tunes the LM weight")
    ap.add_argument("--results", type=Path, default=ROOT / "results/round2/results_r2.csv")
    a = ap.parse_args()
    exp = catrun.DATA / "exp" / a.run_id
    info = json.loads((exp / "run_info.json").read_text())
    tok = Path(info["tokenizer"])
    from cat.shared import tokenizer as tknz
    V = tknz.load(str(tok)).vocab_size
    phoneme = info["system"] in ("P1", "P0")

    if a.stage == "logprobs":
        ckpt = exp / "check" / "best-3.pt"
        assert ckpt.exists(), f"{ckpt} missing (training not finished?)"
        for s in a.sets:
            t0 = time.time()
            n = decoding.compute_logprobs(ckpt, V, catrun.DATA / "prep/fa" / s / "feats.scp", exp / "decode" / s / "ark")
            print(f"{a.run_id} {s}: log-probs for {n} utts in {time.time() - t0:.0f} s (-1 = already present)", flush=True)
        return

    t0 = time.time()
    refs = {s: decoding.read_text(catrun.DATA / "prep/fa" / s / "text") for s in a.sets}
    scores: dict = {"run_id": a.run_id, "tokenizer": str(tok), "greedy": {}, "nolm": {}, "lm": {}}
    rows = []
    base = {"run_id": a.run_id, "system": info["system"], "lexicon": info.get("lexicon") or "",
            "units": f"phones({V - 2})" if phoneme else f"BPE{V}", "hours": info["size"],
            "best_step": info.get("best_step"), "final_step": info.get("final_step"),
            "stop_reason": info.get("stop_reason"), "train_wall_h": round(info.get("train_wall_s", 0) / 3600, 2),
            "gpu": info["env"]["gpu"], "date": time.strftime("%F")}
    for s in a.sets:
        ark = exp / "decode" / s / "ark"
        assert len(list(ark.glob("decode.*.ark"))) > 0, f"no log-probs in {ark}: run --stage logprobs first"
        if phoneme:
            hyp = greedy_units(ark, tok)
            ref = decoding.read_text(catrun.DATA / "lexicon" / info["lexicon"] / "labels" / f"{s}.phn")
            m = {"per": metrics_r2.per(ref, hyp)}
        else:
            hyp = {u: normalize(h) for u, h in decoding.greedy(ark, tok).items()}
            m = metrics_r2.d9_text(refs[s], hyp)
        write_hyp(exp / "decode" / s / "greedy_r2.hyp", hyp)
        scores["greedy"][s] = m
        rows.append(base | {"set": s, "decoding": "greedy", "n_utts": len(refs[s]), **m})
        print(a.run_id, s, "greedy", m, flush=True)

    g0 = catrun.DATA / "graph" / "r2" / f"{tok.stem}__flat0"
    for s in a.sets:
        hyp = {u: normalize(h) for u, h in decoding.fst_decode(exp / "decode" / s / "ark", g0,
                                                               exp / "decode" / s / "fst_flat0", 1.0).items()}
        write_hyp(exp / "decode" / s / "nolm_r2.hyp", hyp)
        m = metrics_r2.d9_text(refs[s], hyp)
        scores["nolm"][s] = m
        rows.append(base | {"set": s, "decoding": "nolm (flat0 graph = LM weight 0)", "lm": "none", "lm_weight": 0,
                            "n_utts": len(refs[s]), **m})
        print(a.run_id, s, "nolm", m, flush=True)

    g = catrun.DATA / "graph" / "r2" / f"{tok.stem}__fa_clean"
    tune = a.sets[0]
    sweep: dict[float, float] = {}
    weights = list(LMWTS)
    while weights:
        w = weights.pop(0)
        hyp = {u: normalize(h) for u, h in decoding.fst_decode(exp / "decode" / tune / "ark", g,
                                                               exp / "decode" / tune / "fst_fa_clean_r2", w).items()}
        sweep[w] = decoding.score(refs[tune], hyp)["er"]
        print(f"  {tune} lmwt {w}: WER {sweep[w]:.2f}", flush=True)
        if not weights and sweep[max(sweep)] <= min(sweep.values()) and w < 2.0:
            weights.append(round(w + 0.2, 1))
    best = min(sweep, key=sweep.get)
    scores["lm"]["dev_sweep_wer"] = sweep
    scores["lm"]["lm_weight"] = best
    for s in a.sets:
        hyp = {u: normalize(h) for u, h in decoding.fst_decode(exp / "decode" / s / "ark", g,
                                                               exp / "decode" / s / "fst_fa_clean_r2", best).items()}
        write_hyp(exp / "decode" / s / "lm_r2_best.hyp", hyp)
        m = metrics_r2.d9_text(refs[s], hyp)
        scores["lm"][s] = m
        rows.append(base | {"set": s, "decoding": "lm", "lm": "fa_clean", "lm_weight": best, "n_utts": len(refs[s]), **m})
        print(a.run_id, s, f"lm (lmwt {best}, tuned on {tune})", m, flush=True)
    scores["score_wall_min"] = round((time.time() - t0) / 60, 1)
    (exp / "decode" / "scores_r2.json").write_text(json.dumps(scores, indent=1))

    a.results.parent.mkdir(parents=True, exist_ok=True)
    old = [r for r in csv.DictReader(a.results.open())] if a.results.exists() else []
    old = [r for r in old if r["run_id"] != a.run_id]
    with a.results.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(old + rows)
    print(f"wrote {len(rows)} rows for {a.run_id} to {a.results}")


if __name__ == "__main__":
    main()
