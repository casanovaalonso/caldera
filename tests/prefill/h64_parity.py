"""Check Qwen4 H64 prefill against a 256-token read on one HIP device."""
import argparse
import math
from pathlib import Path
import struct
import subprocess
import tempfile
import threading


ROOT = Path(__file__).resolve().parents[2]
VOCAB = 248320
LENGTHS = (255, 256, 257, 511, 512, 513, 768, 1023, 1024, 1025, 2048, 4095, 4096, 4097)


def wait_for(proc, name, *, max_chunk=None):
    last = 0
    for line in proc.stdout:
        fields = line.split()
        if fields and fields[0] == "ERR":
            raise RuntimeError(line.strip())
        if max_chunk and fields and fields[0] == "PP":
            at = int(fields[1])
            if at - last > max_chunk:
                raise RuntimeError(f"prompt advanced by {at - last} tokens, limit {max_chunk}")
            last = at
        if fields and fields[0] == name:
            return fields
    raise RuntimeError(f"server exited before {name}")


def read(engine, model, chunk, slots, ids, path):
    command = [str(engine.resolve()), "--serve", "--model", str(model.resolve()), "--gpu", "0",
               "--expert-profile", str(ROOT / "data/profiles/qwen4exp-40x256.prof"),
               "--max-context", "4608", "--prompt-cache", "0",
               "--spec", "0", "--suffix-draft", "0", "--ple-io", "direct", "--kv", "fp16",
               "--eos-ids", "248044,248046", "--mmap-experts", "--expert-cache", str(slots),
               "--adapt-every", "0", "--adapt-swaps", "0", "--ppl-out", str(path)]
    if chunk is not None:
        command.extend(["--prefill", str(chunk)])
    max_chunk = chunk if isinstance(chunk, int) else 4096
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, encoding="utf-8") as proc:
        timer = threading.Timer(600, proc.kill)
        timer.start()
        try:
            if wait_for(proc, "READY")[1:] != ["4608", "stop"]:
                raise RuntimeError("unexpected context or protocol")
            for n in LENGTHS:
                # The last input goes through decode. Append one dummy score target.
                seq = ",".join(ids[:n + 1])
                print(f"GEN 1 score={n} score_top=0 ppl_t=16 {seq},0", file=proc.stdin, flush=True)
                done = wait_for(proc, "DONE", max_chunk=max_chunk)
                if done[1:3] != ["1", str(n + 1)] or done[8] != "0":
                    raise RuntimeError(f"unexpected score count or reuse at {n}: {done}")
            print("QUIT", file=proc.stdin, flush=True)
            if proc.stdout.read().strip() or proc.wait():
                raise RuntimeError("unclean engine shutdown")
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.kill()

    scores = []
    with path.open("rb") as stream:
        for n in LENGTHS:
            if stream.read(12) != struct.pack("<qi", n, 0):
                raise RuntimeError(f"wrong score record at {n}")
            row = stream.read(4 * VOCAB)
            if len(row) != 4 * VOCAB or not all(math.isfinite(x) for x, in struct.iter_unpack("<f", row)):
                raise RuntimeError(f"incomplete or non-finite score at {n}")
            scores.append(row)
        if stream.read(1):
            raise RuntimeError("extra score records")
    return scores


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("engine", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("--reference", type=Path, help="another engine for the 256-token control")
    cli.add_argument("--slots", type=int, choices=(4096, 10240), default=10240)
    args = cli.parse_args()
    ids = (ROOT / "data/bench/prefill.ids").read_text("ascii").splitlines()[1].split(",")
    if len(ids) <= max(LENGTHS):
        raise RuntimeError("short Qwen4 benchmark fixture")
    with tempfile.TemporaryDirectory() as tmp:
        control = read(args.reference or args.engine, args.model, 256, args.slots, ids, Path(tmp) / "256.bin")
        for chunk in (1024, 4096, None, "auto"):
            actual = read(args.engine, args.model, chunk, args.slots, ids, Path(tmp) / f"{chunk}.bin")
            for n, x, y in zip(LENGTHS, control, actual):
                if x != y:
                    first = next(i for i, (a, b) in enumerate(zip(x, y)) if a != b) // 4
                    raise RuntimeError(f"prefill={chunk}, length={n}, first changed vocabulary ID={first}")
            print(f"PASS: prefill={chunk}, {len(LENGTHS)} byte-identical distributions")


if __name__ == "__main__":
    main()
