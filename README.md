# LAMMPS_CG

LAMMPS 29 Aug 2024 (Update 4) with charge extrapolation, Lanczos/MINRES
deflation and a block-Jacobi preconditioner for the constant-potential method,
combined into a two-level preconditioner.  This release contains the
implementation used for *Modeling flexible amorphous porous electrodes by
constant-potential simulations with accelerated conjugate gradient methods*
by Jiaxing Peng, Jinkai Zhang, Liang Zeng, Haoran Luo, Xiangyu Ji and
Guang Feng.

## Layout

```
lammps/            full LAMMPS 29Aug2024 (Update 4) source tree
  src/ELECTRODE/fix_electrode_conp.{h,cpp}   patched CG solver
  src/ELECTRODE/README_CG                    documentation of the extensions
examples/porous/   rerun test case
```

`examples/porous/` is an example case: a 10-step trajectory, a data file
carrying only masses, atom types and charges, and a rerun input deck.

## Solver extensions

- `extrap_max n` — polynomial extrapolation (order 1-4) of the initial charge
- `defl_keep n` / `defl_use m` — Lanczos deflation, first m Ritz vectors used
  as a coarse space
- `minres yes|no` — Lanczos/MINRES residual-minimizing initial update
- `bjacobi n` / `bjacobi_grid nx ny nz` — block-Jacobi preconditioner built
  from the diagonal blocks of the short-range elastance matrix (Cholesky with
  shift / diagonal fallback)
- deflation and block Jacobi are combined into a two-level preconditioner

See `lammps/src/ELECTRODE/README_CG` for the details.

## Build

```bash
cmake -S lammps/cmake -B lammps/build -D PKG_ELECTRODE=on -D CMAKE_BUILD_TYPE=Release
cmake --build lammps/build -j
```

## Run the example

```bash
cd examples/porous
../../lammps/build/lmp -in in.rerun
```

## License

GPL-2.0 (see `lammps/LICENSE`).  The original LAMMPS copyright notices are
kept; the modifications are released under the same license.

