```bash
cd /path/to/project

module load devel/cuda/12.6
module load compiler/gnu/11.3

python3 compile_script.py --mu-min 1.5 --mu-max 2.7 --mu-steps 4 --runs-per-mu 2 --card A100 && sbatch --mem=8G jobscript_Helix.sh
```

The default sweep builds two independently seeded executables for each of
`MU = 1.5, 1.9, 2.3, 2.7`. The binaries are named `bosegascl0` through
`bosegascl7`, and `build_mu_0_7.csv` records each binary's MU value and seed.
The build script updates `Parameters.h` before each compile and restores its
original contents after the sweep.

## EINC (A100 / V100 / RTX 3090 / A100 MIG)

Use the merged builder on EINC (Python 3 on the host); it invokes make/nvcc
inside the same ido container used at runtime. The original source files are
never rewritten by the builder. Each build uses an isolated source copy.
Use compile_script_einc_merged.py for EINC builds.

One run at MU=2.5 on A100:

```bash
python3 compile_script_einc_merged.py --card A100 --mu 2.5 --offset 0
sbatch --array=0-0 --gres=gpu:a100:1 jobscript_EINC.sh
```

One separate run on V100 (offset 1 avoids replacing the A100 binary):

```bash
python3 compile_script_einc_merged.py --card V100 --mu 2.5 --offset 1
sbatch --array=1-1 --gres=gpu:v100:1 jobscript_EINC.sh
```

RTX 3090 compilation (offset 2 preserves the previous binaries):

```bash
python3 compile_script_einc_merged.py --card RTX3090 --mu 2.5 --offset 2
```

Submit the RTX 3090 run with:

```bash
sbatch --array=2-2 --gres=gpu:rtx3090:1 jobscript_EINC.sh
```

A100 MIG uses the same architecture sm_80. Use the exact resource name listed
by sinfo, for example:

```bash
python3 compile_script_einc_merged.py --card 1g.10gb --mu 2.5 --offset 3
sbatch --array=3-3 --gres=gpu:1g.10gb:1 jobscript_EINC.sh
```

The builder also accepts 1g.1gb if that exact name is configured on the cluster.
These resource labels do not imply that the configured lattice fits in memory.
At 200x220x84x28, known GPU arrays including measurement temporaries require
about 17 GiB before runtime overhead: V100 16GB and 10GB MIG cannot fit this
configuration. Use a sufficiently large GPU (for example a full A100).
The GPU types/partition names must match the EINC scheduler configuration.
The job retains the supplied partition `batch`; check availability with
`sinfo -o "%P %G"` on EINC. Compilation architecture and requested GPU must
match: A100=sm_80, V100=sm_70, RTX 3090=sm_86. V100 requires a CUDA toolkit supporting sm_70
(e.g. CUDA 12.x); CUDA 13.x cannot compile for V100.

Use `--runs N --offset K` for multiple independently seeded binaries, then
submit the matching SLURM array K through K+N-1. The manifest
`build_einc_K_LAST.csv` records the seed, MU and architecture. All other
simulation parameters, including the save schedule, come from `Parameters.h`.
`--dry-run` prints commands without building; `--native` builds directly
when already inside the ido container. `--container` and `--cuda-lib-dir`
can override the EINC image/library paths if required.

The builder overrides MU in its temporary copy only. Configure STEPS,
EVALUATE_TRIGGER, SNAPSHOT_TRIGGER, RAW_START and RAW_TRIGGER in Parameters.h
before compiling. The executable contains the values present at compile time;
rebuild it after changing them. Density binary snapshots hold cumulative averages; filenames now contain
the actual completed step. See BINARY_OUTPUT.md for reading and restarting. The initialization is mf=0;
the absolute restart path in main.cu is only used if mf is changed to 2.

The cluster container, scheduler and actual GPU execution must be verified
on EINC; they are not available in the local workspace.

## Optimized density transfers

Density zeroing and GPU-to-CPU copying use whole arrays; the density kernel,
CPU accumulation and normalization retain their original calculation. CUDA
return codes are checked before adding the result. The n_tot allocation,
copy and reduction path is unchanged. The optional exact transfer comparison
is off by default. To enable it on the first density measurement only:

```bash
export SINGULARITYENV_DENSITY_TRANSFER_CHECK=1
sbatch --array=0-0 --gres=gpu:a100:1 jobscript_EINC.sh
unset SINGULARITYENV_DENSITY_TRANSFER_CHECK
```

This comparison is expensive on the full grid: it checks individual values
against the bulk copy of the same completed GPU result. Leave it disabled for
normal production runs. The job script requires the GPU resource to be supplied
with sbatch; without --gres it may be scheduled on a CPU-only node.
