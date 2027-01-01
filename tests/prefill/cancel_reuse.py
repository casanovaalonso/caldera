"""GPU regression check for a cancelled Qwen4 read with or without borrowed slots.

Run with the HIP runtime on PATH. The engine is started twice in --serve
mode. A fresh process supplies the expected continuation for the second
request. Synthetic token IDs avoid tokenizer and dataset dependencies.
"""
import argparse
from pathlib import Path
import subprocess
import threading


def send(proc, line):
    proc.stdin.write(line + "\n")
    proc.stdin.flush()


def generate(proc, count, cancel):
    ids = ",".join(str(1000 + (i * 17 + count) % 521) for i in range(count))
    send(proc, "GEN 16 temperature=0 " + ids)
    tokens = []
    stopped = False
    for line in proc.stdout:
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "ERR":
            raise RuntimeError(line.strip())
        if fields[0] == "T":
            tokens.append(int(fields[1]))
        if cancel and not stopped and fields[0] == "PP" and 0 < int(fields[1]) < count - 1:
            send(proc, "STOP")
            stopped = True
        if fields[0] == "DONE":
            if int(fields[1]) != len(tokens) or int(fields[2]) != count:
                raise RuntimeError("inconsistent token counts: " + line)
            if cancel:
                if not stopped or tokens or fields[5] != "cancel" or not 0 < int(fields[14]) < count:
                    raise RuntimeError("did not interrupt a partial read: " + line)
            elif not tokens or fields[5] not in ("stop", "length"):
                raise RuntimeError("bad continuation: " + line)
            return tokens, fields[5]
    raise RuntimeError("end of stream before DONE")


def check(command, repeats, expected=None, *, context=1024, chunk=256):
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, encoding="utf-8", errors="replace") as proc:
        timer = threading.Timer(300, proc.kill)
        timer.start()
        try:
            for line in proc.stdout:
                if line.startswith("ERR "):
                    raise RuntimeError(line.strip())
                if line.split() == ["READY", str(context), "stop"]:
                    break
            else:
                raise RuntimeError("engine was not ready")
            if expected is None:
                expected = generate(proc, 102, False)
            else:
                for i in range(repeats):
                    generate(proc, 2 * chunk + 176, True)
                    actual = generate(proc, 102, False)
                    if actual != expected:
                        raise RuntimeError(f"continuation changed on repetition {i + 1}")
            send(proc, "QUIT")
            if proc.stdout.read().strip() or proc.wait():
                raise RuntimeError("unclean engine shutdown")
            return expected
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.kill()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("engine", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("--direct", action="store_true")
    cli.add_argument("--prefill", type=int, choices=(256, 1024, 4096), default=256)
    cli.add_argument("--full-cache", action="store_true",
                     help="request all 10,240 expert slots and allow a dedicated prompt buffer")
    cli.add_argument("--repeats", type=int, default=5)
    args = cli.parse_args()
    if not 1 <= args.repeats <= 20:
        cli.error("--repeats must be between 1 and 20")
    profile = Path(__file__).resolve().parents[2] / "data/profiles/qwen4exp-40x256.prof"
    context = 2 * args.prefill + 512
    command = [str(args.engine.resolve()), "--serve", "--model", str(args.model.resolve()),
               "--gpu", "0", "--expert-profile", str(profile), "--max-context", str(context),
               "--prefill", str(args.prefill), "--prompt-cache", "0", "--suffix-draft", "0",
               "--ple-io", "direct", "--eos-ids", "248044,248046"]
    command += (["--mmap-experts", "--expert-cache", "10240", "--kv", "fp16",
                 "--adapt-every", "0", "--adapt-swaps", "0"] if args.full_cache else ["--exp", "beside_loan=1"])
    command += ["--spec", "0"] if args.direct else ["--spec", "8", "--drafter", "dflash2"]
    reference = check(command, 0, context=context)
    check(command, args.repeats, reference, context=context, chunk=args.prefill)
    print(f"PASS: {args.repeats} interrupted reads and identical follow-up responses")


if __name__ == "__main__":
    main()
