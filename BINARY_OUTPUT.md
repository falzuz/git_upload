# Binary snapshots

Recompile after updating the sources. Existing/running binaries keep their old
output format. Binary I/O preserves the observable formulas and full double precision.
Sampling and saving frequencies come from Parameters.h; the separate bulk
density-transfer optimization is described in CLUSTER_RUN_GUIDE.md.

Each new density save creates `RunN/Density_tot_step_STEP.bin`.
Each full lattice save creates `RunN/rawdata/Lattice_step_STEP.bin`.
STEP is the actual completed propagation step, not the measurement count.
Scalars.txt and Parameters.txt remain text. Auxiliary lattice slice/spatial
writers remain text, using buffered newlines. Density values are the same
cumulative means produced by write_density_tot, now stored at full precision.

Snapshots are written in blocks, closed, and renamed from `.bin.tmp` to `.bin`.
Only completed `.bin` files should be read; `.tmp` indicates an in-progress or
failed write. This rename is not a guarantee of persistence through power loss.
Disk errors terminate the run instead of claiming a successful snapshot.

## Python / NumPy

Run this from the project directory (or put read_binary.py on your Python path):

```python
from read_binary import load_snapshot

meta, density = load_snapshot("DATA/.../Run1/Density_tot_step_10000.bin")
print(meta["step"], meta["measurements"], density.shape)
# density[x, y, z], summed over components and averaged as before
xy_slice = density[:, :, density.shape[2] // 2]

meta, fields = load_snapshot("DATA/.../Run1/rawdata/Lattice_step_300000.bin")
psi = fields[0]       # shape (components, tau, x, y, z)
psi_conjug = fields[1]  # independently evolved field; not derived from psi
xy_slice = psi[0, 0, :, :, psi.shape[-1] // 2]
```

Arrays are read-only memory maps: slices can be accessed without first loading
an entire multi-GB lattice into RAM. `.copy()` creates a writable RAM copy.
Do not overwrite a file while it is memory-mapped. Metadata and exact byte size
are validated before mapping. NumPy is needed for load_snapshot; the CLI header
inspection uses only Python's standard library:

```bash
python3 read_binary.py DATA/.../Run1/rawdata/Lattice_step_300000.bin
```

For density time series, sort filenames by the integer STEP, not lexicographically,
and load each snapshot separately. The former Density_tot.txt appended one
snapshot per line; it is no longer produced by new binaries.

For plotting, use the mapped arrays directly. If a text export is needed for a
small slice:

```python
import numpy as np
np.savetxt("density_xy.txt", density[:, :, density.shape[2] // 2], fmt="%.17g")
```

## Loading an initial lattice

Set `mf` to 2 in main.cu and replace the filename passed to `save->read_lattice`
with the desired `.bin` path, then recompile. Both fields are restored exactly
from the stored doubles, with dimensions checked against Parameters.h. Legacy
`.txt` lattices remain supported. Other physical parameters may differ when
using a lattice as a new initial condition.

This restores fields only: it does not restore the random generator state,
observable accumulators, or elapsed step count. The new simulation starts its
step counter from zero and saves to a new run directory. It is not a bitwise
continuation of an interrupted trajectory.

## File layout (version 1)

All numbers are little-endian. The fixed header is 96 bytes:

- 8-byte magic: ASCII `BCLBIN01`.
- Nine uint64 values: kind, components, tau, x, y, z, step, measurements, seed.
- Two float64 values: mu, dt.

Kind 1 payload: complex128 in C order, shape `(2, components, tau, x, y, z)`.
The complete psi array is followed by the complete independently evolved
conjugate-field array; real and imaginary float64 values are interleaved within
each complex number. Kind 2 payload: float64 in C order, shape `(x, y, z)`.
There is no compression or reduced precision. Parameters.txt records the other
simulation settings and should be retained with the snapshots.

At 200x220x84x28 with one component, a lattice file contains 3,311,616,000 payload
bytes (about 3.08 GiB) and a density file 29,568,000 bytes (about 28.2 MiB), plus
96 bytes for the header. Binary snapshots avoid decimal rounding present in the
old default-precision text output. Analysis scripts must use the new reader.
