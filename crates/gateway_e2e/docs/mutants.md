# Cell mutants

A cell must be able to fail.
`gateway-e2e mutants` runs each cell under each deliberate break it names and fails when a cell still passes under one.

| Command | What it does |
|---|---|
| `gateway-e2e mutants` | Runs every cell that names mutants and lists the cells that carry neither `mutants` nor `not_under` specs. |
| `gateway-e2e mutants canaries/canary-vetoed` | Runs the mutants of the named cells. |
| `gateway-e2e mutants --jobs 2 --out e2e-mutants` | Runs up to two mutants at once and keeps the run folder at `e2e-mutants`. |
| `gateway-e2e mutants --cells crates/gateway_e2e/cells/canaries` | Runs the mutants of another cells folder. |

The exit code is 0 when every mutant was killed, 1 when a cell still passed, timed out, failed to start, or hit an error or invariant fault, 2 when the run could not be made or its report could not be written, 3 when bed cleanup failed after the run (including when a mutant also failed), and 130 or 143 when stopped by SIGINT or SIGTERM.

## Writing a mutant

A cell lists its mutants under `mutants` in `cell.yaml`:

```yaml
mutants:
  - name: drop-filter
    spec:
      profiles:
        next:
          filter: null
```

Each entry names two keys:

| Word | What it is |
|---|---|
| `name` | The mutant's own name: small letters, digits and dashes, unique within the cell. |
| `spec` | A YAML merge patch applied to the cell's `spec.yaml`. |

The merge patch replaces scalars and lists, merges nested maps recursively, and deletes any key set to `null`.
A list is replaced whole: a mutant that changes one entry of a list, such as a binding, restates the entry's other keys, and must change with it whenever `spec.yaml` changes that entry, or the mutant breaks more than its name says.
A mutant is refused before any program starts when:

- `mutants` is `null` or an empty list `[]`;
- a `name` is not small letters, digits and dashes, or stands twice;
- `spec` is empty, has a duplicate key or a local YAML tag, merges an empty map into an existing map, sets `null` on a key absent from `spec.yaml`, leaves `spec.yaml` unchanged, or writes a spec over 128 KiB;
- the cell's script has a `spec` step (`mutants` with live spec edits is not supported yet).

## What counts as a kill

For each mutant, the harness writes the patched `spec.yaml` into `<out>/<cell>/<mutant>/` and starts the cell's bed against it, using the expectation-failure contract of `not_under` in `gateway-e2e run`, plus its decision-origin trace checks.

- A mutant is **killed** when the bed comes up healthy, the script runs to its end with an answer for every send, every invariant and decision-origin trace check holds, and at least one expectation in `expect` fails.
- A mutant **fails** the run when every expectation still holds, when the cell times out past 120 s, when the bed fails to come up, when any script step, send, or read fails, or when any invariant or decision-origin check reports a finding or read error.

Refusing a bed that did not come up catches an invalid mutated spec.
A spec the gateway rejects at startup never exercises the cell's script or expectations, so it cannot prove the cell catches broken behavior.
`gateway-e2e mutants` does not re-run the unmutated cell first; a kill proves a cell catches the break only once `gateway-e2e run` passes that cell.
Use a separate `--out` folder for `mutants` and `run` (for example `--out "$out/mutants"`, as `documents` uses `--out "$out/documents"`): `mutants` writes under `<out>/<cell>/<mutant>/`, where `run` expects `<out>/<cell>/` to be empty or marked by an earlier `run`.

## Cells without a mutant

Every selected cell that carries neither `mutants` nor `not_under` specs is listed before the mutant outcomes, and the summary line prints how many cells still carry neither:

```text
10 mutants: 10 killed, 0 failed; 446 of 476 cells without a mutant or not_under spec
```

As follow-up pull requests add mutants or `not_under` specs group by group, that count goes down.
Once wired into CI, `gateway-e2e mutants --out "$out/mutants"` can run beside `gateway-e2e run --out "$out"` in `scripts/ci_gateway_cells.sh`, paired with a checked-in list of cells without mutants (like `coverage-gaps.txt`) so the count may only shrink.
