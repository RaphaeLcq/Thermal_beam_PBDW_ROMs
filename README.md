# Thermal Beam PBDW ROMs — Numerical Benchmarks

## Overview

This repository provides a numerical framework for solving a one-dimensional transient thermal diffusion problem and investigating reduced-order modelling (ROM) techniques.

The project implements and compares three main approaches:

- **Proper Generalized Decomposition (PGD):** a separated representation of the solution in space, time and parameter.
- **Proper Orthogonal Decomposition (POD):** a reduced-order approximation based on the singular value decomposition of a snapshot matrix.
- **Parametrized-Background Data-Weak (PBDW):** a data assimilation method combining a reduced background space with measurements obtained from sensors.

The `1D_beam_solve.py` script serves as the main entry point for running the complete numerical benchmark suite.

## Physical problem

The numerical framework considers a one-dimensional transient heat diffusion problem:

$$
\frac{\partial T}{\partial t}
-\alpha\frac{\partial^2 T}{\partial x^2}=0,
$$

where $T(x,t)$ denotes the temperature field and $\alpha$ is the thermal diffusivity.

The problem is defined on a spatial domain $x\in[0,L]$ and a time interval $t\in[0,T]$, with the initial and boundary conditions specified in the reference implementation.

The physical and numerical parameters are centralized in `config.py`.

## Project structure

```text
Thermal_beam_PBDW_ROMs/
│
├── 1D_beam_solve.py          # Main benchmark execution script
├── config.py                 # Physical and numerical parameters
├── requirements.txt          # Python dependencies
│
├── PGD/
│   ├── PGD.py                # PGD implementation
│   ├── solve_spatial.py      # Spatial problem
│   ├── solve_time.py         # Temporal problem
│   └── solve_parameter.py    # Parametric problem
│
├── POD/
│   ├── POD.py                # POD implementation
│   └── build_snapshots.py    # Snapshot generation
│
├── PBDW/
│   └── PBDW.py               # Explicit and implicit PBDW
│
├── reference/
│   ├── mesh.py               # Mesh generation
│   ├── assembly.py           # Finite element assembly
│   └── solver.py             # Reference solver
│
├── utils/
│   ├── errors.py             # Error evaluation
│   ├── numerical_integration.py
│   ├── parameter_grid.py
│   ├── plot_module.py
│   └── reference_sol.py
│
├── benchmarks/
│   ├── PGD_numericalBenchmark.py
│   ├── POD_numericalBenchmark.py
│   ├── PBDW_PGD.py
│   └── PBDW_POD.py
│
└── tests/                    # Unit tests
```

## Benchmark suite

The main script automatically executes the following four benchmarks, in the specified order.

### 1. PGD numerical benchmark

`benchmarks/PGD_numericalBenchmark.py`

Evaluates the PGD approximation of the space-time-parameter solution.

The benchmark includes:
- PGD construction using an alternating direction algorithm.
- Reconstruction of the space-time temperature field for a selected parameter.
- Comparison against the reference solution.
- Analysis of the PGD convergence history.
- Visualization of the separated spatial, temporal and parametric modes.
- Evaluation of global space-time and nodal relative errors.
- Orthonormalization of the spatial modes.

### 2. POD numerical benchmark

`benchmarks/POD_numericalBenchmark.py`

Evaluates the POD approximation obtained from a snapshot matrix.

The benchmark includes:
- Generation of snapshots over a parameter grid.
- Singular value decomposition and POD basis construction.
- Analysis of the retained energy.
- Truncation of the reduced basis according to a prescribed tolerance.
- Projection of the finite element operators onto the reduced basis.
- Time-dependent reconstruction for a selected parameter.
- Comparison against the reference solution and error visualization.

### 3. PBDW with PGD

`benchmarks/PBDW_PGD.py`

Investigates the combination of PGD and explicit PBDW.

The benchmark includes:
- Construction and orthonormalization of the PGD background space.
- Definition of Gaussian spatial sensors.
- Offline sensor selection based on stability and approximation criteria.
- Online reconstruction using sensor measurements.
- Comparison with the reference and background solutions.

### 4. PBDW with POD

`benchmarks/PBDW_POD.py`

Investigates the combination of POD and implicit PBDW.

The benchmark includes:
- Generation of snapshots and construction of the POD basis.
- Reduced basis truncation.
- Definition of the background space and sensor functionals.
- Offline sensor selection.
- Online data assimilation and reconstruction.
- Comparison with the reference and reduced-order solutions.

## Main execution script

The `1D_beam_solve.py` script orchestrates the benchmark suite.

For each benchmark, it:

1. Identifies the corresponding Python file.
2. Executes it using `runpy.run_path()`.
3. Measures its execution time using `time.perf_counter()`.
4. Records its execution status.
5. Catches exceptions so that a failure in one benchmark does not prevent the execution of the subsequent benchmarks.

At the end of the execution, a summary table reports the execution time and status of each benchmark, together with the total execution time.

## Installation

The project uses Python 3.12.16.

Create and activate a virtual environment:

```bash
uv venv --python 3.12
source .venv/bin/activate
```

Install the required dependencies:

```bash
uv pip install -r requirements.txt
```

The main dependencies are:

- NumPy
- SciPy
- Matplotlib
- Pytest (for unit testing)

## Usage

From the root directory of the repository, execute:

```bash
python 1D_beam_solve.py
```

Alternatively, using `uv`:

```bash
uv run python 1D_beam_solve.py
```

All four benchmarks are executed sequentially.

**Note:** The benchmark scripts generate graphical outputs using Matplotlib. An interactive graphical backend is therefore recommended to visualize the results. Depending on the execution environment, plots may require manual closing before the next benchmark can proceed.

## Configuration

The physical and numerical parameters are defined in `config.py`.

The current default configuration is:

| Parameter | Description | Value |
|---|---|---:|
| $c$ | Physical coefficient | 1 |
| $q$ | Applied boundary flux | 1 |
| $L$ | Spatial domain length | 1 |
| $N$ | Number of spatial degrees of freedom | 100 |
| $T$ | Final simulation time | 1 |
| `n_steps` | Number of time steps | 200 |
| `dt` | Time-step size | 0.005 |

Additional benchmark-specific parameters, including parameter grids, convergence tolerances, maximum numbers of modes and sensor configurations, are defined directly in the corresponding benchmark scripts.

## Unit testing

The repository includes a test suite covering the main numerical components and their associated utilities.

Run all tests from the repository root:

```bash
pytest
```

To generate a coverage report:

```bash
coverage run -m pytest
coverage report -m
coverage html
```

The HTML report is generated in `htmlcov/` and can be opened with:

```bash
open htmlcov/index.html
```

## Notes

- All benchmark scripts are designed to be executed independently as well as through the main execution script.
- The main execution script reports benchmark failures but does not currently return a non-zero exit status when one or more benchmarks fail.
- Execution times depend on the machine, numerical configuration and graphical backend.
- The benchmark-specific parameters can be modified without changing the main execution script.

## Author

Raphaël Lecoq

Laboratoire de Mécanique Paris-Saclay (LMPS)