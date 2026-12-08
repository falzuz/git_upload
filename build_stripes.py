"""Build independent stripe candidates. Run each binary in its own case directory."""
import argparse
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--mu", type=float, nargs="+", default=[2.0, 2.5, 3.0],
                    help="Grand-canonical trial values; tune with measured total N")
parser.add_argument("--out", type=Path, default=Path("stripe_builds"))
parser.add_argument("--arch", default="sm_80")
parser.add_argument("--prepare-only", action="store_true")
args = parser.parse_args()
if not all(math.isfinite(mu) and mu > 0 for mu in args.mu):
    parser.error("mean-field initialization needs positive finite MU")
args.out.mkdir(parents=True, exist_ok=True)
for mu in args.mu:
    name = f"mu{mu}"
    target = args.out / name
    if target.exists():
        raise FileExistsError(f"{target} already exists; choose a fresh --out")
    with tempfile.TemporaryDirectory(dir=args.out) as temp:
        case = Path(temp) / name
        case.mkdir()
        for source in [*ROOT.glob("*.cu"), ROOT/"BinaryIO.h", ROOT/"Makefile"]:
            shutil.copy2(source, case)
        header = (ROOT/"Parameters.h").read_text()
        header, count = re.subn(r"(?m)^(#define[ \t]+MU[ \t]+)\S+",
                                lambda m: m[1]+repr(mu), header)
        if count != 1:
            raise ValueError("Expected one definition for MU")
        (case/"Parameters.h").write_text(header)
        if not args.prepare_only:
            subprocess.run(["make", f"ARCH={args.arch}"], cwd=case, check=True)
        case.rename(target)
    print(target)
