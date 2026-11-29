"""Load both Qwen models into VRAM and check they fit together.

For the demo machine (8 GB GPU) – also works on any machine with Ollama.

What it does:
  1. checks Ollama is running and both models are installed (and match our exact builds)
  2. tries each context size (4096, then 2048): loads 7B, then 1.5B, and checks
     both are 100% on the GPU and neither got kicked out
  3. quick speed test (tokens/sec) for each model at the best context that fits
  4. leaves BOTH models loaded on the GPU so you can try them
  5. writes gpu_fit_report.json – send that file back to Pavan

Only needs Python 3 (no extra packages).

Usage:
    python scripts/check_gpu_fit.py              # full check, leaves models loaded
    python scripts/check_gpu_fit.py --unload     # unload everything at the end
    python scripts/check_gpu_fit.py --no-speed   # skip the speed test
"""

import argparse
import json
import platform
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

OLLAMA = "http://localhost:11434"
WEAK, STRONG = "qwen2.5:1.5b", "qwen2.5:7b"

# exact builds we label with (see Notes/run_log.md)
EXPECTED_DIGESTS = {
    WEAK: "65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b",
    STRONG: "845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e",
}
CONTEXTS = [4096, 2048]          # biggest first
KEEP_ALIVE = "30m"               # how long models stay loaded after the script ends
SPEED_PROMPT = "Explain in about 150 words how compound interest works, with a short example."


# ---------- small helpers ----------

def api(path, payload=None, timeout=300):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(OLLAMA + path, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def generate(model, ctx, num_predict=1, prompt="hi", keep_alive=KEEP_ALIVE):
    return api("/api/generate", {
        "model": model, "prompt": prompt, "stream": False, "keep_alive": keep_alive,
        "options": {"num_ctx": ctx, "num_predict": num_predict, "temperature": 0},
    })


def loaded():
    """name -> info for every model currently in memory."""
    return {m["name"]: m for m in api("/api/ps")["models"]}


def unload_all():
    for name in loaded():
        api("/api/generate", {"model": name, "keep_alive": 0})
    time.sleep(1)


def gpu_memory():
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
        name, used, total = [x.strip() for x in out.split(",")]
        return {"gpu": name, "used_mb": int(used), "total_mb": int(total)}
    except Exception:
        return None


def ollama_env_settings():
    """Best effort: read the Ollama service settings on Linux (systemd)."""
    if not shutil.which("systemctl"):
        return None
    try:
        out = subprocess.run(["systemctl", "show", "ollama", "--property=Environment"],
                             capture_output=True, text=True, timeout=10).stdout
        return {k: v for k, v in (kv.split("=", 1) for kv in out.replace("Environment=", "").split()
                                  if "=" in kv) if k.startswith("OLLAMA_")}
    except Exception:
        return None


def say(msg=""):
    print(msg, flush=True)


# ---------- the checks ----------

def check_setup(report):
    say("1) Checking Ollama ...")
    try:
        report["ollama_version"] = api("/api/version")["version"]
    except urllib.error.URLError:
        sys.exit("   ✗ Ollama isn't running. Start it (Linux: `sudo systemctl start ollama`, "
                 "Windows/Mac: open the Ollama app) and run this again.")
    say(f"   ✓ Ollama {report['ollama_version']}")

    installed = {m["name"]: m["digest"] for m in api("/api/tags")["models"]}
    missing = [m for m in (WEAK, STRONG) if m not in installed]
    if missing:
        sys.exit("   ✗ Missing models. Run:\n" + "\n".join(f"       ollama pull {m}" for m in missing))
    report["digests_match"] = {}
    for m in (WEAK, STRONG):
        ok = installed[m] == EXPECTED_DIGESTS[m]
        report["digests_match"][m] = ok
        say(f"   {'✓' if ok else '⚠'} {m} {'(same build as ours)' if ok else '(DIFFERENT build: ' + installed[m][:12] + ' – tell Pavan)'}")

    env = ollama_env_settings()
    report["ollama_env"] = env
    want = {"OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0"}
    if env is None:
        say("   ? couldn't read Ollama settings on this OS – make sure these are set for Ollama:")
        for k, v in want.items():
            say(f"       {k}={v}")
    else:
        for k, v in want.items():
            say(f"   {'✓' if env.get(k) == v else '⚠'} {k}={env.get(k, '(not set)')}  (want {v})")

    report["gpu_idle"] = gpu_memory()
    if report["gpu_idle"]:
        g = report["gpu_idle"]
        say(f"   GPU: {g['gpu']} – {g['used_mb']} / {g['total_mb']} MB used before loading")
    else:
        say("   (nvidia-smi not found – will rely on Ollama's numbers only)")


def try_context(ctx):
    """Load 7B then 1.5B at this context, see if both stay fully on the GPU."""
    unload_all()
    t = time.time(); generate(STRONG, ctx); strong_load = time.time() - t
    t = time.time(); generate(WEAK, ctx); weak_load = time.time() - t
    # call 7B again: if it was kicked out, this reload takes seconds
    r = generate(STRONG, ctx)
    strong_reload = r.get("load_duration", 0) / 1e9

    ps = loaded()
    result = {"num_ctx": ctx, "load_s": {STRONG: round(strong_load, 1), WEAK: round(weak_load, 1)},
              "strong_reload_s": round(strong_reload, 2), "models": {}, "gpu_after": gpu_memory()}
    for m in (WEAK, STRONG):
        info = ps.get(m)
        if info is None:
            result["models"][m] = {"loaded": False}
        else:
            gpu_pct = 100 * info["size_vram"] / info["size"] if info["size"] else 0
            result["models"][m] = {"loaded": True, "size_mb": info["size"] // 2**20,
                                   "vram_mb": info["size_vram"] // 2**20,
                                   "gpu_percent": round(gpu_pct)}
    result["both_full_gpu"] = all(v.get("loaded") and v["gpu_percent"] == 100
                                  for v in result["models"].values()) and strong_reload < 0.5
    return result


def speed_test(ctx):
    out = {}
    for m in (WEAK, STRONG):
        generate(m, ctx, num_predict=20, prompt=SPEED_PROMPT)   # warm up
        r = generate(m, ctx, num_predict=200, prompt=SPEED_PROMPT)
        tok_s = r["eval_count"] / (r["eval_duration"] / 1e9) if r.get("eval_duration") else None
        out[m] = {"tokens": r.get("eval_count"), "tokens_per_s": round(tok_s, 1) if tok_s else None,
                  "total_s": round(r["total_duration"] / 1e9, 2)}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--unload", action="store_true", help="unload models at the end")
    parser.add_argument("--no-speed", action="store_true", help="skip the speed test")
    parser.add_argument("--out", default="gpu_fit_report.json")
    args = parser.parse_args()

    report = {"when": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "machine": {"os": platform.platform(), "python": platform.python_version()}}
    check_setup(report)

    say("\n2) Trying to fit both models on the GPU (takes a minute or two) ...")
    report["contexts"] = []
    best = None
    for ctx in CONTEXTS:
        r = try_context(ctx)
        report["contexts"].append(r)
        w, s = r["models"][WEAK], r["models"][STRONG]
        fmt = lambda v: f"{v['gpu_percent']}% GPU" if v.get("loaded") else "NOT loaded (kicked out)"
        say(f"   ctx {ctx}: 7B {fmt(s)} | 1.5B {fmt(w)} | 7B reload {r['strong_reload_s']} s "
            f"-> {'✓ both fit' if r['both_full_gpu'] else '✗ no'}")
        if r["both_full_gpu"]:
            best = ctx
            break
    report["best_num_ctx"] = best

    if best is None:
        say("\n   ✗ Both models don't fit fully on this GPU at 2048 or 4096.")
        say("     The app will still work, but one model runs (partly) on the CPU and is slower.")
        run_ctx = CONTEXTS[-1]
    else:
        say(f"\n   ✓ Both models fit fully on the GPU at context {best}.")
        run_ctx = best

    if not args.no_speed:
        say(f"\n3) Speed test at context {run_ctx} (200 tokens each) ...")
        # make sure the run_ctx setup is the one loaded
        if best is None or run_ctx != report["contexts"][-1]["num_ctx"]:
            try_context(run_ctx)
        report["speed"] = speed_test(run_ctx)
        for m, v in report["speed"].items():
            say(f"   {m:14} {v['tokens_per_s']} tokens/s  ({v['total_s']} s for {v['tokens']} tokens)")

    if args.unload:
        unload_all()
        say("\n4) Unloaded all models.")
    else:
        for m in (STRONG, WEAK):
            generate(m, run_ctx)          # refresh keep_alive
        say(f"\n4) Both models left loaded (context {run_ctx}) for {KEEP_ALIVE}.")
        say(f"   Note: chat apps must also use num_ctx={run_ctx}, otherwise Ollama reloads the model.")

    report["gpu_final"] = gpu_memory()
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    say(f"\nReport saved to {args.out} – send this file to Pavan.")


if __name__ == "__main__":
    main()
