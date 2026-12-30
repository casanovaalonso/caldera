"""Opt-in HIP integration check for a local Qwen4 Pumita pack with DFlash2.

Run from the Caldera root with the discrete card visible as GPU 0.
    python tests/models/qwen4exp/h64_verify_parity.py bin/basalt.exe model.basalt
"""
import argparse
import subprocess
from pathlib import Path


def generate(engine, pack, context, lengths, spec):
    profile = engine.parent.parent / "data/profiles/qwen4exp-40x256.prof"
    args = [str(engine), "--serve", "--model", str(pack), "--gpu", "0",
            "--expert-profile", str(profile), "--max-context", str(context),
            "--prefill", "256", "--prompt-cache", "0", "--ple-io", "direct",
            "--eos-ids", "248319", "--suffix-draft", "0", "--spec", str(spec)]
    if spec:
        args += ["--drafter", "dflash2"]
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, encoding="utf-8") as child:
        def read():
            fields = child.stdout.readline().split()
            if not fields or fields[0] == "ERR":
                raise RuntimeError(" ".join(fields) or "unexpected end of engine output")
            return fields

        def send(message):
            child.stdin.write(message + "\n")
            child.stdin.flush()

        try:
            info = set()
            while True:
                row = read()
                if row[0] == "INFO":
                    info.update(row[1:])
                if row[0] == "READY":
                    break
            required = {"lookup=0", f"spec={spec or 1}", "kv=fp16", "expert_slots=10240", "spill_experts=0"}
            if row != ["READY", str(context), "stop"] or not required.issubset(info):
                raise RuntimeError(f"unexpected startup {row}, missing {required - info}")
            output = {}
            for n in lengths:
                # The same token stream at both edges of each short-read threshold.
                prompt = ",".join(str(1200 + 37 * (i % 58)) for i in range(n))
                send("GEN 16 temperature=0 " + prompt)
                ids = []
                while True:
                    row = read()
                    if row[0] == "T":
                        ids.append(int(row[1]))
                    elif row[0] == "DONE":
                        break
                    elif row[0] not in ("PP", "RESUME", "REUSED"):
                        raise RuntimeError(f"unexpected response {row}")
                if (len(ids) != 16 or len(row) != 17 or row[1:3] != ["16", str(n)]
                        or row[5] != "length" or row[14:16] != [str(n), "0"]
                        or bool(int(row[7])) != bool(spec) or not all(0 <= i < 248320 for i in ids)):
                    raise RuntimeError(f"invalid generation for {n} tokens, got {row}")
                output[n] = ids
            send("QUIT")
            if child.stdout.read().strip() or child.wait():
                raise RuntimeError("unexpected engine output or exit after QUIT")
            return output
        finally:
            if child.poll() is None:
                child.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("pack", type=Path)
    args = parser.parse_args()
    engine, pack = args.engine.resolve(strict=True), args.pack.resolve(strict=True)
    # Eight positions of headroom are reserved by request admission.
    for context, lengths in [(2051, (63, 64, 65, 127, 128, 129, 2027)), (2112, (2047,))]:
        plain = generate(engine, pack, context, lengths, 0)
        draft = generate(engine, pack, context, lengths, 8)
        for n in lengths:
            if plain[n] != draft[n]:
                raise AssertionError(f"context={context} prompt={n} plain={plain[n]} dflash2={draft[n]}")
            print(f"PASS context={context} prompt={n} ids={len(plain[n])}", flush=True)


if __name__ == "__main__":
    main()
