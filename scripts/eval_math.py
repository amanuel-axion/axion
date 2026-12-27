#!/usr/bin/env python3
"""Pillar 1C: Reproducible math accuracy eval (direct vs --verify + math_verify)."""

import argparse
import os
import re
import subprocess
import time

# (prompt, expected_value, category)
PROBLEMS = [
    ("Solve 3x + 7 = 22 for x", 5.0, "linear_easy"),
    ("Solve 5x - 9 = 16 for x", 5.0, "linear_easy"),
    ("Solve 4x + 12 = 0 for x", -3.0, "linear_neg"),
    ("Solve 2(x + 3) = 18 for x", 6.0, "parens"),
    ("Solve 7x - 14 = 3x + 10 for x", 6.0, "both_sides"),
    ("Solve 9x + 5 = 4x - 20 for x", -5.0, "both_sides_neg"),
    ("Solve 6(x - 2) = 4x + 6 for x", 9.0, "parens_both"),
    ("Solve 12 - 3x = 27 for x", -5.0, "neg_coeff"),
    ("Solve 2x + 5 = 12 for x", 3.5, "decimal"),
    ("Solve 8x - 11 = 5x + 13 for x", 8.0, "both_sides"),
    ("Solve 3(2x - 1) = 21 for x", 4.0, "nested"),
    ("Solve 4(x + 5) - 2x = 32 for x", 6.0, "multi_step"),
]

NUM_RE = r"[-+]?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?"


def extract_answer(text: str):
    lower = text.lower()
    for marker in ("final answer:", "answer:", "result:", "x ="):
        idx = lower.rfind(marker)
        if idx != -1:
            tail = text[idx + len(marker):].lstrip()
            m = re.match(NUM_RE, tail)
            if m:
                s = m.group(0)
                return float(s.split('/')[0]) / float(s.split('/')[1]) if '/' in s else float(s)
    nums = re.findall(NUM_RE, text)
    return float(nums[-1]) if nums else None


def run_case(bin_path: str, model: str, prompt: str, verify: bool, max_tokens: int):
    cmd = [
        bin_path, "run", model, prompt,
        "--max-tokens", str(max_tokens),
        "--temperature", "0",
    ]
    if verify:
        cmd.append("--verify")
    env = os.environ.copy()
    env.setdefault("AXION_THREADS", "6")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=300)
    dt = time.perf_counter() - t0
    out = proc.stdout
    mv_pass = "[math-verify: PASS]" in out
    mv_fail = "[math-verify: FAIL]" in out
    # Strip telemetry lines before extracting final number.
    clean_lines = [
        ln for ln in out.splitlines()
        if not ln.startswith(("Loaded ", "[generated ", "[router:", "[math-verify:", "[verify:"))
    ]
    pred = extract_answer("\n".join(clean_lines))
    return pred, dt, mv_pass, mv_fail, proc.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="./target/release/axion")
    ap.add_argument("--model", default="1b")
    ap.add_argument("--max-tokens", type=int, default=160)
    args = ap.parse_args()

    d_ok = v_ok = v_pass = v_fail = v_rescued = 0
    d_time = v_time = 0.0

    print(f"Model: {args.model} | Problems: {len(PROBLEMS)} | AXION_THREADS={os.environ.get('AXION_THREADS', '6')}")
    print(f"{'#':>2}  {'Category':<14} {'Exp':>5} | {'Direct':>8} {'t':>5} | {'Verify':>8} {'t':>5} {'Guard':<7}")
    print("-" * 74)

    for i, (prompt, exp, cat) in enumerate(PROBLEMS, 1):
        dp, dt, _, _, _ = run_case(args.bin, args.model, prompt, False, args.max_tokens)
        vp, vt, mp, mf, _ = run_case(args.bin, args.model, prompt, True, args.max_tokens)

        d_hit = dp is not None and abs(dp - exp) < 1e-4
        v_hit = vp is not None and abs(vp - exp) < 1e-4

        d_ok += int(d_hit)
        v_ok += int(v_hit)
        d_time += dt
        v_time += vt
        v_pass += int(mp)
        v_fail += int(mf)
        if mf and v_hit:
            v_rescued += 1

        guard = "PASS" if mp else ("FAIL" if mf else "llm-p2")
        d_str = f"{dp:g}{'*' if d_hit else '!'}" if dp is not None else "None"
        v_str = f"{vp:g}{'*' if v_hit else '!'}" if vp is not None else "None"
        print(f"{i:>2}  {cat:<14} {exp:>5g} | {d_str:>8} {dt:>4.1f}s | {v_str:>8} {vt:>4.1f}s {guard:<7}")

    n = len(PROBLEMS)
    print("-" * 74)
    print(f"Direct : {d_ok}/{n} ({100*d_ok/n:.1f}%) | total {d_time:.1f}s (avg {d_time/n:.1f}s)")
    print(f"Verify : {v_ok}/{n} ({100*v_ok/n:.1f}%) | total {v_time:.1f}s (avg {v_time/n:.1f}s)")
    print(f"Guards : {v_pass} PASS short-circuits | {v_fail} FAIL caught | {v_rescued} FAIL->rescued")


if __name__ == "__main__":
    main()
