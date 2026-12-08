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
parser.add_argument("--series", choices=["eps008", "50nK"], default="eps008",
                    help="default: EPS=0.008, TAUSIZE=28 (67.75 nK); 50nK is optional")
parser.add_argument("--mu", type=float, nargs="+", default=[2.5],
                    help="Grand-canonical trial values; tune with measured total N")
parser.add_argument("--out", type=Path, default=Path("stripe_builds"))
parser.add_argument("--arch", default="sm_80")
parser.add_argument("--prepare-only", action="store_true")
args = parser.parse_args()
if not all(math.isfinite(mu) and mu > 0 for mu in args.mu):
    parser.error("mean-field initialization needs positive finite MU")
# Couplings from stripe_conversion.ipynb for the selected imaginary-time step.
if args.series == "eps008":
    eps = 0.008
    contacts = [("91a0", .42667675108055547), ("98a0", .4590739542875992),
                ("99a0", .4637177475688917)]
else:
    eps = 0.010840385105232058
    # stripe_conversion.ipynb, 64^3 and 32^3 Born sums
    contacts = [("91a0", .42697197287754346), ("98a0", .45939180377228317),
                ("99a0", .4640389636596351)]
args.out.mkdir(parents=True, exist_ok=True)
for label, g in contacts:
    for angle in [50, 60]:
        sigma = math.radians(angle)
        for mu in args.mu:
            name = f"{args.series}_{label}_{angle}deg_mu{mu}"
            target = args.out / name
            if target.exists():
                raise FileExistsError(f"{target} already exists; choose a fresh --out")
            values = dict(EPS=eps, MU=mu, G=g, M=1.673791652990819, SIGMA=sigma,
                          OMEGAX=.0038025, OMEGAZ=.0235225, SIN2=math.sin(sigma)**2,
                          COS2=math.cos(sigma)**2, SINCOS=math.sin(2*sigma))
            with tempfile.TemporaryDirectory(dir=args.out) as temp:
                case = Path(temp) / name
                case.mkdir()
                for source in [*ROOT.glob("*.cu"), ROOT/"BinaryIO.h", ROOT/"Makefile"]:
                    shutil.copy2(source, case)
                header = (ROOT/"Parameters.h").read_text()
                for key, value in values.items():
                    header, count = re.subn(rf"(?m)^(#define[ \t]+{key}[ \t]+)\S+",
                                            lambda m: m[1]+repr(value), header)
                    if count != 1:
                        raise ValueError(f"Expected one definition for {key}")
                (case/"Parameters.h").write_text(header)
                if not args.prepare_only:
                    subprocess.run(["make", f"ARCH={args.arch}"], cwd=case, check=True)
                case.rename(target)
            print(target)
