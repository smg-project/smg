# Grand Central's wire contracts

Three files, two contracts, one vocabulary. Nothing here is compiled into the
gateway or the engine crate; a crate test compiles and parses the files and
holds them to the crate's own types. The WIT's `types` interface is generated
from those types: `smg-policy.wit.in` is the hand-written template, the
crate's `wit` module renders the interface into it from descriptors tied to
the engine's structs, and `smg-policy.wit` is the committed rendering
(`SMG_POLICY_WIT_WRITE=1 cargo test -p smg-grand-central --test wit`
rewrites it; the test fails on any other difference).

| file | what it is | design |
|---|---|---|
| `policy_plugin.proto` | package `smg.policy.v1`: the view (`RequestFacts`, `Candidate`, `LoadRow`, `Constraints`, `PoolFacts`, `Identity`), the decision (`Decision`, `Pick`, `Target`, `Pair`, `Shed`, `Queue`, `Trace`, `Lease`, `Busy`), the lifecycle (`LifecycleEvent`) and the `PolicyPlugin` service a user policy serves over gRPC | 4.1, 4.2, 4.3, 4.5, appendix A |
| `grand_central.proto` | the same package: the `GrandCentral` service of the standalone controller in its three scopes (gateway, control, replication), its frames, credits, worker events, snapshots, spec operations, leadership and the replication log; imports the file above | 5.1 to 5.5, 8, appendix A |
| `smg-policy.wit` | package `smg:policy@1.3.0`: the `types` and `host` interfaces and the two worlds a WebAssembly policy targets, `policy` (the view as records) and `policy-packed` (the view as bytes) | 4.5, appendix B |

Section numbers are the Grand Central design's. The in-process form of
every view, decision and lifecycle message is the crate's own type in
`src/engine/view.rs`, `src/engine/decision.rs` and `src/tracking/lease.rs`, field for field and in
the same order; a wire message is that record without the fields the host
keeps for itself (a candidate's position and sample instant, a request's host
clock, a lease's issue instant), and each file's comments name them.

## Versioning and compatibility

- The proto package carries the major version. Within `v1` every change is
  additive: new fields take new numbers, removed fields are `reserved` by
  number and name, enum values are never renumbered, a `oneof` only grows. An
  unknown `oneof` case decodes as unset: a `Decision` with no outcome is a
  deadline miss, a `PluginDecision` that answers none of its asked stages a
  decline.
  A `PluginDecision` may carry a `tie_band` with its scores, and the host uses
  its default band when the field is absent.
  A `DecideRequest`'s facts may state `session_key_from_rid`, and the controller
  reads a session key as a header's when the field is absent.
  They may state `ring_positions`, and the controller's own ring places the
  request when the list is absent or empty.
  A `ControllerFrame` may state `gateways`, the leading controller's count of
  its gateways, and its reader keeps the count stated before when the field is
  0. Such a frame may state no member: it tells its envelope alone, a count
  that moved, to a session whose `Hello` says that its gateway reads its
  counts (`reads_counts`).
  The field has presence: a controller that states its count writes it on
  every frame, a 0 too, and one of an earlier build writes it on none. Under a
  `Welcome` without the field its reader counts itself alone, whatever count
  it held. So does a reader that holds no count after one grace period with
  no session, until a frame states a count.
  A `ControllerFrame` may state `hashing`, the block sizes of record that a
  `Welcome` lists, told again whole where one moved, to a session whose
  `Hello` says `reads_counts`. A reader that knows no such member keeps the
  sizes its `Welcome` listed.
  An empty filter mask is a present, empty `survivors` message and
  sheds the request; it is never a decline. `Hello` carries the protocol
  range and `Welcome` the chosen version; the controller speaks N and N-1 and
  upgrades first. A plugin speaks one version on all its streams, fixed by
  its first `Decide` stream to settle; plugin protocol 2 adds
  `MembershipChange.KIND_LEFT`, which a stream on 1 is not sent. No
  absolute instant crosses the decide, session, plugin and
  lifecycle wires (budgets, ages and vetoes are durations relative to receipt);
  the control scope's audit records carry wall-clock instants on purpose.
- The WIT package carries the world version. The engine accepts
  `smg:policy@1.x` within a stated range and the spec may pin `abi: 1.3`. The
  component model types a record, variant, flags or function by its exact
  shape, so within `1.x` no type or signature changes: a `1.y` release adds
  host functions, interfaces or worlds a module may leave unused, a module's
  extra exports are ignored, and a changed shape is a new type or the next
  major. The world is pre-release until a shipped release carries it: until
  then a shape changes in place under the next minor and the range's floor
  rises with it (1.1 added `left` to `membership`, 1.2 gave `score` its
  answer record, 1.3 added `preempted` to `release-reason`, and a 1.0, 1.1
  or 1.2 module is refused). The loader's error names the module's version
  and the accepted range. A plugin spec's pin is held against the module's
  own version: one that pins `abi: 1.2` is refused with 1.3 named, whichever
  version its module was built against.
- Both are pre-release until the first shipped release that carries them; the
  rules above bind from then on.
- `tests/plugin/contracts.rs` pins the names: the RPC list of each service with its
  streaming shape, the cases of every `oneof`, the worlds, the interfaces and
  their functions, and the package names and versions. An additive change
  extends a list there on purpose; a removal or a rename fails the test.

## Consuming the contracts

- A gRPC plugin or a client of the controller compiles the two proto files
  with `protoc` and the generator of its language; the include path holds
  this directory. In Rust the generated types come
  from `tonic-prost-build` as the repository's own gRPC clients do.
- A WebAssembly plugin targets one world of `smg-policy.wit` with
  `wit-bindgen` (or the generator of its language) and ships as a component.
  The engine refuses a component that imports any `wasi:` interface: a Rust
  guest builds without `std` and exports its own `cabi_realloc`. The host
  imports are `log`, `now-micros`, `counter` and `random-u64`; the exports are
  `init`, the `decision` resource (constructor, `filter`, `score`, `pick`) and
  `observe`, which the host calls with the kinds of lifecycle event the
  plugin's row lists, none by default (a gRPC plugin's `Observe` stream
  carries those). A `policy-packed` guest reads its three blocks in place: the
  offsets are in the WIT comments, the model name is padded so the u64
  sections stay 8-byte aligned for any name length, and the guest's
  `cabi_realloc` returns 8-aligned memory for the blocks (or it reads with
  unaligned loads). Either world's view carries the request's block hashes
  only where the plugin's row declares them among its needs, 8,190 at most,
  as a gRPC plugin's frame does.
- The validity rules a plugin must keep are in the files: surviving positions
  unique and in range, one finite score per candidate clamped to `0..1`, a
  tie band that is, where sent, a finite value from 0 to 1, a pick inside the
  surviving set; a violation is a trap (the instance is re-instantiated), a
  `decline` runs the stage's fallback and keeps the instance.

## Conformance

A plugin author checks a module or a gRPC service with the conformance
harness (`smg policy record | test`, a later step). A `DecisionRecord`
carries the request, the scored rows with their ranks, the decision, each
plugin's exposure, the joined outcome and a digest of the view as decided; it
does not yet carry the candidate rows, the pool facts or the constraints, so
a replay rebuilds the view from the fixture, which keeps them beside the
record, checks it against `view_digest`, then runs the plugin in place of the
recorded stages. The verdicts cover determinism, validity, budget, fallback,
exposure, replay agreement, lifecycle, version, transport and the packed
layout. The fixtures (the records with their views) live in this
repository beside the tests that read them, as the recorded policy sheets
do (`tests/classic/sheets`).

## Wire budgets

Measured with prost 0.14 over these files (typical frames; proto3 omits a
field at its default): a decision costs about 110 bytes plus 8 per block hash
and the headers in (up to 6 more when the request carries its block size) and
about 170 bytes out (a pair with two decode alternates 260); a candidate row
with its load row is about 90 bytes (up to 6 more with the index's block count
set), so a gRPC plugin's record view is about 42 KB at 512 candidates, hence
`plugins[].max_candidates`
(default 128), and its frame carries the request's block hashes only where
the plugin's row declares them, 8,190 at most (64 KB);
a credit grant (a delta: each decide request spends one, no
answer returns one, a new stream starts at the welcome's window) is 6 bytes
in its envelope (20 on the wire); a
`HelloPage` of 100 leases and 50 pins is about 9.3 KB, so a 64 KB page holds
about 900 leases; the replication events are 40 bytes a load row, 78 a
reservation, 27 its end, 46 a pin and a generation its document (a few KB).

## The checks

`cargo test -p smg-grand-central --test contracts` runs these checks and more: the
protocol compiles through `protoc` (on the path or named by `PROTOC`) and its
view, decision and lifecycle messages are the crate's records; the world
resolves and its records and enums are the crate's (by field and case names,
not their types: a width change such as `u8` to `u16` passes this check,
which a type table in a later head closes); the versioned names are the
pinned lists; the packed request block's padding keeps its u64 sections
8-byte aligned and the world's comment states the rule. `--test wit` holds the
committed WIT to its rendering byte for byte and every record to the engine's
struct in name and type (the type table the earlier head left open); the WIT order is the descriptor's, held by the byte-for-byte test.
Nothing at run time reads the files.
