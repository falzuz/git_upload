#!/usr/bin/env python3
"""Build independent seeded EINC simulations in isolated source directories."""

import argparse
import csv
from decimal import Decimal
from pathlib import Path
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import tempfile

CARDS = {"a100": "sm_80", "v100": "sm_70", "rtx3090": "sm_86",
         "1g.1gb": "sm_80", "1g.10gb": "sm_80"}
CONTAINER = "/containers/testing/f27_c21380p5_2023-10-16_2.img"
SOURCES = ("main.cu", "Parameters.h", "Helpers.cu", "Lattice.cu",
           "Propagator.cu", "Observables.cu", "SaveResults.cu", "BinaryIO.h", "Makefile.einc")


def replace_define(source, name, value):
    pattern = re.compile(r"(?m)^([ \t]*#define[ \t]+" + re.escape(name)
                         + r"[ \t]+)([^\s/]+)([^\n]*)$")
    if len(list(pattern.finditer(source))) != 1:
        raise ValueError(f"Expected exactly one #define {name}")
    return pattern.sub(lambda m: m[1] + str(value) + m[3], source, count=1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--card", type=str.lower, choices=CARDS, required=True)
    parser.add_argument("--mu", type=Decimal, default=Decimal("2.5"))
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--container", default=CONTAINER)
    parser.add_argument("--native", action="store_true",
                        help="build directly, e.g. when already inside the EINC ido container")
    parser.add_argument("--cuda-lib-dir",
                        default="/opt/spack_views/ido/targets/x86_64-linux/lib")
    parser.add_argument("--dry-run", action="store_true",
                        help="show configuration and commands without writing files")
    args = parser.parse_args(argv)
    if args.runs < 1 or args.offset < 0 or not args.mu.is_finite():
        parser.error("runs must be positive, offset non-negative and mu finite")

    root = Path(__file__).resolve().parent
    for name in SOURCES:
        if not (root / name).is_file():
            parser.error(f"Missing source: {name}")
    header = (root / "Parameters.h").read_text()
    mu_text = format(args.mu, "f")
    header = replace_define(header, "MU", mu_text)
    arch = CARDS[args.card]
    launcher = []
    if not args.native:
        launcher = ["singularity", "exec", "--app", "ido", "--bind",
                    f"{root}:{root}", args.container]
        if not args.dry_run:
            if shutil.which("singularity") is None:
                parser.error("singularity not found; run on EINC or use --native inside its container")
            if not Path(args.container).is_file():
                parser.error(f"Container not found: {args.container}")

    def command(target, seed):
        return launcher + ["make", "--no-print-directory", "-f", "Makefile.einc",
                           f"TARGET={target}", f"SEED={seed}", f"ARCH={arch}",
                           f"CUDA_LIB_DIR={args.cuda_lib_dir}", "all"]

    print(f"EINC: {args.card.upper()} ({arch}), MU={mu_text}, runs={args.runs}", flush=True)
    print("Other simulation parameters are taken from Parameters.h.", flush=True)
    if args.dry_run:
        for number in range(args.offset, args.offset + args.runs):
            print(shlex.join(command(f"bosegascl{number}", "<random-64-bit-seed>")))
        return 0

    manifest = root / f"build_einc_{args.offset}_{args.offset + args.runs - 1}.csv"
    used_seeds = set()
    with manifest.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["executable", "mu", "run", "seed", "architecture"])
        stream.flush()
        for run in range(args.runs):
            seed = secrets.randbits(64)
            while seed in used_seeds:
                seed = secrets.randbits(64)
            used_seeds.add(seed)
            target = f"bosegascl{args.offset + run}"
            print(f"[{run + 1}/{args.runs}] {target}: seed={seed}", flush=True)
            with tempfile.TemporaryDirectory(prefix=".build-einc-", dir=root) as temp:
                build = Path(temp)
                for name in SOURCES:
                    shutil.copy2(root / name, build / name)
                (build / "Parameters.h").write_text(header)
                subprocess.run(command(target, seed), cwd=build, check=True)
                (build / target).replace(root / target)
            writer.writerow([target, mu_text, run + 1, seed, arch])
            stream.flush()
    print(f"Completed. Manifest: {manifest}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"Build failed: {exc}", file=sys.stderr)
        sys.exit(1)
