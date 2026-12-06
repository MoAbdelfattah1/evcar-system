# Contributing

This repository holds EVCAR, the recovery system for electric vehicle charging networks during and after power outages. Bug reports and documentation improvements are welcome.

## Development setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install .
evcar examples
python -m unittest discover -s tests
```

## Pull request expectations

- Keep simulation results and input data out of the repository.
- The EVCN-Simulator engine under `src/evcar_recovery/_runtime/` and the saved policies under `src/evcar_recovery/_policies/` produce the paper examples, and every engine file is checked against its stored SHA256. Please open an issue before you propose a change to them.
- Add or update tests when a change affects the preparation of examples, the input checks or the paper calculations.

## Reproducibility

If a change affects an example or a paper value, please state which examples and values change and whether earlier results remain comparable.

## Licence

By contributing, you agree that your contribution is licensed under the GNU General Public License version 3 or any later version (see `LICENSE`).
