# Spec coverage of the cells

`gateway-e2e coverage` counts which parts of the policy spec the cells use.
It reads the spec's schema, `crates/grand_central/policyspec.schema.json`,
and the `spec.yaml` and accepted replacement specs of every cell.

| Command | What it does |
|---|---|
| `gateway-e2e coverage` | Prints the tables, then the totals. |
| `gateway-e2e coverage --check` | Prints what keeps the known gaps file from being exact, then the totals. |
| `gateway-e2e coverage --cells my-cells` | Counts the cells of another folder. |

The first table has one row for each path and choice of the schema. A row
gives how many cells use it and names the first three. The second table does
the same for each kind of script step and expected answer of `cell.yaml`.
The last line holds the totals, where a choice counts as one path:

```text
coverage: 115 of 304 spec paths, 189 known gaps
```

## How a path is written

A path is written as the schema nests it, with a dot between keys.

- `[]` stands for the items of a list: `bindings[].match.model`.
- `{}` stands for the values of a map, so one path stands for every profile
  or admission name: `profiles.{}.pick`.
- A map key that the schema names, in an enum of its `propertyNames`,
  stands in the braces: `admissions.{}.load_limits.{prefill}`.
- A choice is a `const`, an enum value or an example, written after its
  path: `sessions.{}.recovery = latest`.
- A variant of a `oneOf` is a `const`, or an object of one key whose path
  names the key: `profiles.{}.pick.best`.

The schema lists a stage's stock bare names as the examples of its open
string. So `pick: round-robin` uses the choice `profiles.{}.pick = round-robin`.
A stage written with its parameters, as `score: [{ least-load: {} }]`, uses its
variant: `profiles.{}.score[].least-load`. A host's stage, a name the schema
does not list, uses `profiles.{}.pick` alone.

A key whose schema is `null` alone is a retired word that the spec refuses, so
it is no path. Each key of a spec is its text, so an unquoted `1` is the key
`1`, and a key written twice is refused. Reading a spec builds at most
10 MiB, the gateway's own figure, so a spec whose aliases build more is
refused. Beyond that, the count does not judge whether the gateway takes a
spec. Each cell's run hands the gateway its spec and fails where the gateway
refuses it.

## The known gaps

`crates/gateway_e2e/coverage-gaps.txt` lists the paths and choices that no
cell uses, one a line, in the order `LC_ALL=C sort` gives. The check exits 1
when the file is not exactly that list:

- a path or choice that no cell uses is missing from the file;
- a line names a path or choice that a cell uses now;
- a line, read as written, names no path or choice of the schema: an empty
  line names none, and a space before or after a path is part of the line;
- a line stands twice, or out of that order.

It exits 0 when the file is exact, and 2 when a cell or file cannot be read
or its report cannot be written.
A unit test of the crate runs the same check over the real schema and cells,
so `cargo test -p gateway-e2e` fails as well. A cell that uses a listed path
removes its line. A new key of the schema adds a line, or comes with a cell.
