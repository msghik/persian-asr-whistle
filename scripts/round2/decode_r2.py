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

Extra checkpoints (diagnostics, not results rows):
  --stage logprobs --ckpt PATH --tag T   log-probs of another checkpoint (path relative to exp/<run>, or absolute,
                                         e.g. the step-0 init model) into exp/<run>/decode_T/<set>/ark
  --stage per --tag T                    greedy PER of those log-probs -> exp/<run>/decode_T/per.json (phoneme runs)
Log-prob shards travel through Drive packed as <set>/ark.tar (scripts/colab/drive_io.sh); they are unpacked here.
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

# One dev grid for every system (user 2026-12-05): 0.5 to 1.5 in steps of 0.1. If any system's best weight is at an
# edge, the grid is widened for ALL systems (--lmwts) - the sweep itself never extends on its own.
# Widened downward to 0.1 for ALL systems on 2026-12-05: the S2 rerun 10h's best dev weight was 0.5, the lower edge.
LMWTS = "0.1:1.5:0.1"


def parse_grid(g: str) -> list[float]:
    lo, hi, st = (float(x) for x in g.split(":"))
    return [round(lo + i * st, 2) for i in range(int(round((hi - lo) / st)) + 1)]
FIELDS = ["run_id", "system", "lexicon", "units", "hours", "set", "decoding", "lm", "lm_weight",
          "wer", "wer_zwnj_sp", "cer", "cer_segfree", "per", "sub", "del", "ins", "n_ref_words", "n_utts", "best_step", "final_step", "stop_reason",
          "train_wall_h", "gpu", "date"]


def early_stop(sweep: dict[float, float], rises: int = 3) -> bool:
    """User 2026-12-06: the sweep goes upward from the lowest weight and stops once dev WER has risen for `rises`
    consecutive weights after the lowest value so far (the last rises+1 values strictly increasing, and the minimum
    before them). The remaining grid weights are logged as "skipped, past minimum"."""
    v = list(sweep.values())
    if len(v) < rises + 1:
        return False
    tail = v[-(rises + 1):]
    return all(b > a for a, b in zip(tail, tail[1:])) and min(v) == min(v[:-rises])


def cached_fst_decode(ark_dir: Path, graph: Path, out_dir: Path, lmwt: float) -> dict[str, str]:
    """decoding.fst_decode, reusing out_dir/ac1.0_lm<w>_wip0.0.hyp from an earlier sweep (widened grid: only the new
    weights are decoded) when it is newer than every log-prob shard and the graph and has one line per utterance of
    the set; otherwise it is decoded again (fst_decode.sh -f)."""
    f = out_dir / f"ac1.0_lm{lmwt}_wip0.0.hyp"
    inputs = list(ark_dir.glob("decode.*.ark")) + [graph / "TLG.fst"]
    utts = set(decoding.read_text(catrun.DATA / "prep/fa" / ark_dir.parent.name / "text"))
    if f.exists() and all(f.stat().st_mtime > x.stat().st_mtime for x in inputs):
        hyp = decoding.read_text(f)
        if set(hyp) == utts:
            print(f"  (lmwt {lmwt}: reusing {f.name})", flush=True)
            return hyp
    return decoding.fst_decode(ark_dir, graph, out_dir, lmwt)


def write_hyp(p: Path, hyp: dict[str, str]) -> None:
    p.write_text("".join(f"{u}\t{hyp[u]}\n" for u in sorted(hyp)), encoding="utf-8")


def p1_init(info: dict, tok: Path, exp: Path) -> Path:
    """Rebuild a P1 run's init model (as scripts/train.py does; random rows from a seeded generator) and check that
    its report matches the run's exp/<run>/init_report.json (same loaded/copied/added rows)."""
    from cat.shared import tokenizer as tknz
    from persian_asr import whistle
    assert info["system"] == "P1", "--ckpt init is for P1 runs"
    init = catrun.DATA / "init" / f"whistle-small_{tok.stem}_s{info['seed']}.pt"
    if not init.exists():
        mul = tknz.load(str(catrun.WHISTLE_SMALL.parent / "tokenizer_mul10.tknz"))
        whistle.make_p1_init(catrun.WHISTLE_SMALL, mul._units, tknz.load(str(tok))._units, init, seed=info["seed"])
    keys = ("loaded_units", "copied_units", "added_units", "added_row_init")
    new = json.loads(Path(str(init) + ".json").read_text(encoding="utf-8"))
    old = json.loads((exp / "init_report.json").read_text(encoding="utf-8"))
    assert all(new.get(k) == old.get(k) for k in keys), "rebuilt init differs from the run's init_report.json"
    return init


def ensure_arks(ark_dir: Path) -> None:
    """Make ark_dir hold the 16 complete log-prob shards: if the shards present are not complete (missing, or stale
    and corrupt - e.g. old loose shards restored from Drive next to a newer verified ark.tar), unpack <set>/ark.tar
    over them, then check again by reading every shard."""
    import tarfile
    tar = ark_dir.with_suffix(".tar")
    utts = set(decoding.read_text(catrun.DATA / "prep/fa" / ark_dir.parent.name / "text"))
    if not decoding.arks_complete(ark_dir, utts) and tar.exists():
        for f in ark_dir.glob("decode.*.ark"):
            f.unlink()
        with tarfile.open(tar) as t:
            t.extractall(ark_dir.parent, filter="data")
    assert decoding.arks_complete(ark_dir, utts), f"{ark_dir}: log-prob shards unreadable or incomplete"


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
    ap.add_argument("--stage", choices=["logprobs", "score", "lm", "per"], required=True,
                    help="score = greedy + no-LM + LM; lm = only the LM sweep and LM rows (re-sweep on a new grid)")
    ap.add_argument("--lmwts", default=LMWTS, help="dev LM-weight grid lo:hi:step (default %(default)s)")
    ap.add_argument("--ckpt", help="logprobs: checkpoint (relative to exp/<run> or absolute, or init = the "
                    "P1 step-0 model); default check/best-3.pt")
    ap.add_argument("--tag", help="extra checkpoint: outputs go to exp/<run>/decode_<tag>")
    ap.add_argument("--sets", nargs="+", default=["dev", "test"], help="the first set tunes the LM weight")
    ap.add_argument("--results", type=Path, default=ROOT / "results/round2/results_r2.csv")
    a = ap.parse_args()
    exp = catrun.DATA / "exp" / a.run_id
    info = json.loads((exp / "run_info.json").read_text())
    # run_info.json records the absolute path of the machine that trained the run (/root/... on Colab); the same
    # tokenizer file lives in this machine's DATA/tok (restored from Drive)
    tok = catrun.DATA / "tok" / Path(info["tokenizer"]).name
    from cat.shared import tokenizer as tknz
    V = tknz.load(str(tok)).vocab_size
    phoneme = info["system"] in ("P1", "P0")

    dec = exp / (f"decode_{a.tag}" if a.tag else "decode")
    if a.stage == "logprobs":
        if a.ckpt == "init":  # the step-0 model: P1 init rebuilt exactly as train.py builds it (seeded)
            ckpt = p1_init(info, tok, exp)
        else:
            ckpt = Path(a.ckpt) if a.ckpt else Path("check/best-3.pt")
            ckpt = ckpt if ckpt.is_absolute() else exp / ckpt
        assert ckpt.exists(), f"{ckpt} missing (training not finished?)"
        assert a.tag or not a.ckpt, "--ckpt needs --tag (the main decode/ is for best-3.pt only)"
        for s in a.sets:
            t0 = time.time()
            n = decoding.compute_logprobs(ckpt, V, catrun.DATA / "prep/fa" / s / "feats.scp", dec / s / "ark")
            print(f"{a.run_id} {s}: log-probs of {ckpt.name} for {n} utts in {time.time() - t0:.0f} s "
                  f"(-1 = already present)", flush=True)
        if a.tag:
            (dec / "ckpt.json").write_text(json.dumps({"ckpt": str(ckpt), "date": time.strftime("%F %T")}))
        return

    if a.stage == "per":
        assert phoneme and a.tag, "--stage per is for extra checkpoints (--tag) of phoneme runs"
        out = {"run_id": a.run_id, "tag": a.tag, **json.loads((dec / "ckpt.json").read_text())}
        for s in a.sets:
            ensure_arks(dec / s / "ark")
            hyp = greedy_units(dec / s / "ark", tok)
            ref = decoding.read_text(catrun.DATA / "lexicon" / info["lexicon"] / "labels" / f"{s}.phn")
            write_hyp(dec / s / "greedy_r2.hyp", hyp)
            out[s] = {"per": metrics_r2.per(ref, hyp), "n_utts": len(hyp),
                      "empty_hyps": sum(1 for h in hyp.values() if not h.strip())}
            print(a.run_id, a.tag, s, out[s], flush=True)
        (dec / "per.json").write_text(json.dumps(out, indent=1))
        return

    t0 = time.time()
    refs = {s: decoding.read_text(catrun.DATA / "prep/fa" / s / "text") for s in a.sets}
    sj = exp / "decode" / "scores_r2.json"
    scores: dict = {"run_id": a.run_id, "tokenizer": str(tok), "greedy": {}, "nolm": {}, "lm": {}}
    if a.stage == "lm" and sj.exists():
        scores = json.loads(sj.read_text()) | {"lm": {}}

    def text_metrics(ref: dict[str, str], hyp: dict[str, str]) -> dict:
        sc = decoding.score(ref, hyp)  # WER as written: substitutions / deletions / insertions
        return metrics_r2.d9_text(ref, hyp) | {"sub": sc["sub"], "del": sc["del"], "ins": sc["ins"], "n_ref_words": sc["n_ref"]}

    rows = []
    base = {"run_id": a.run_id, "system": info["system"], "lexicon": info.get("lexicon") or "",
            "units": f"phones({V - 2})" if phoneme else f"BPE{V}", "hours": info["size"],
            "best_step": info.get("best_step"), "final_step": info.get("final_step"),
            "stop_reason": info.get("stop_reason"), "train_wall_h": round(info.get("train_wall_s", 0) / 3600, 2),
            "gpu": info["env"]["gpu"], "date": time.strftime("%F")}
    for s in a.sets:
        ark = exp / "decode" / s / "ark"
        ensure_arks(ark)
        if a.stage == "lm":
            continue
        if phoneme:
            hyp = greedy_units(ark, tok)
            ref = decoding.read_text(catrun.DATA / "lexicon" / info["lexicon"] / "labels" / f"{s}.phn")
            m = {"per": metrics_r2.per(ref, hyp)}
        else:
            hyp = {u: normalize(h) for u, h in decoding.greedy(ark, tok).items()}
            m = text_metrics(refs[s], hyp)
        write_hyp(exp / "decode" / s / "greedy_r2.hyp", hyp)
        scores["greedy"][s] = m
        rows.append(base | {"set": s, "decoding": "greedy", "n_utts": len(refs[s]), **m})
        print(a.run_id, s, "greedy", m, flush=True)

    g0 = catrun.DATA / "graph" / "r2" / f"{tok.stem}__flat0"
    for s in (a.sets if a.stage == "score" else []):
        hyp = {u: normalize(h) for u, h in cached_fst_decode(exp / "decode" / s / "ark", g0,
                                                               exp / "decode" / s / "fst_flat0", 1.0).items()}
        write_hyp(exp / "decode" / s / "nolm_r2.hyp", hyp)
        m = text_metrics(refs[s], hyp)
        scores["nolm"][s] = m
        rows.append(base | {"set": s, "decoding": "nolm (flat0 graph = LM weight 0)", "lm": "none", "lm_weight": 0,
                            "n_utts": len(refs[s]), **m})
        print(a.run_id, s, "nolm", m, flush=True)

    g = catrun.DATA / "graph" / "r2" / f"{tok.stem}__fa_clean"
    tune = a.sets[0]
    grid = parse_grid(a.lmwts)
    sweep: dict[float, float] = {}
    tune_hyps: dict[float, dict[str, str]] = {}
    skipped: list[float] = []
    for i, w in enumerate(grid):
        tune_hyps[w] = {u: normalize(h) for u, h in cached_fst_decode(
            exp / "decode" / tune / "ark", g, exp / "decode" / tune / "fst_fa_clean_r2", w).items()}
        sweep[w] = decoding.score(refs[tune], tune_hyps[w])["er"]
        print(f"  {tune} lmwt {w}: WER {sweep[w]:.2f}", flush=True)
        if early_stop(sweep):
            skipped = grid[i + 1:]
            for x in skipped:
                print(f"  {tune} lmwt {x}: skipped, past minimum", flush=True)
            break
    best = min(sweep, key=sweep.get)  # ties -> the smaller weight (grid order)
    # an edge best: the lowest grid weight, or the highest one when the sweep was not stopped early
    edge = best == grid[0] or (best == grid[-1] and not skipped)
    if edge:
        print(f"  WARNING: best LM weight {best} is at the edge of the grid {a.lmwts}: widen it for ALL systems", flush=True)
    scores["lm"] |= {"grid": a.lmwts, "dev_sweep_wer": sweep, "skipped_past_minimum": skipped, "lm_weight": best,
                     "best_at_grid_edge": edge}
    for s in a.sets:
        hyp = tune_hyps[best] if s == tune else {u: normalize(h) for u, h in cached_fst_decode(
            exp / "decode" / s / "ark", g, exp / "decode" / s / "fst_fa_clean_r2", best).items()}
        write_hyp(exp / "decode" / s / "lm_r2_best.hyp", hyp)
        m = text_metrics(refs[s], hyp)
        scores["lm"][s] = m
        rows.append(base | {"set": s, "decoding": "lm", "lm": "fa_clean", "lm_weight": best, "n_utts": len(refs[s]), **m})
        print(a.run_id, s, f"lm (lmwt {best}, tuned on {tune})", m, flush=True)
    scores["score_wall_min"] = round((time.time() - t0) / 60, 1)
    sj.write_text(json.dumps(scores, indent=1))

    a.results.parent.mkdir(parents=True, exist_ok=True)
    old = [r for r in csv.DictReader(a.results.open())] if a.results.exists() else []
    # score: all rows of this run are replaced; lm: only its LM rows
    old = [r for r in old if not (r["run_id"] == a.run_id and (a.stage == "score" or r["decoding"] == "lm"))]
    with a.results.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(old + rows)
    print(f"wrote {len(rows)} rows for {a.run_id} to {a.results}")


if __name__ == "__main__":
    main()
