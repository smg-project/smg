# Testing

This page is for a contributor who runs the crate's tests on a host other than Linux, or who fuzzes its policy spec.

## The tests that start a leader and its standby

A leader and its standby listen on one replication port, each at an address of its own.
The tests start the leader at `127.0.0.1` and the standby at `127.0.0.2`.
Linux answers every address of `127.0.0.0/8` with no setup.
macOS answers `127.0.0.2` only once an alias adds it to the loopback interface.

These tests check the second address before they start anything:

- every case of the `failover` test binary;
- the cases of `replication_cases/replica.rs` in the `replication` test binary that start a standby;
- `a_standby_takes_the_fleet_when_its_leader_stops` in the `fleet` test binary.

Where the host does not answer the address, each of them passes at once and says on stderr that it skipped.
Run the tests with `--nocapture` to see that line.
CI runs them on Linux, where none of them skips: a Linux host that lacks the address fails the case instead.

To run them on macOS, add the alias once:

```text
sudo ifconfig lo0 alias 127.0.0.2 up
```

The alias lasts until the Mac restarts.
`sudo ifconfig lo0 -alias 127.0.0.2` removes it sooner.

## Fuzzing the policy spec

`fuzz/` holds coverage-guided fuzz targets that read a policy spec the way a host reads its spec file.
Each input is refused with a message, or validates and makes one decision, without a panic.
The folder is a Cargo workspace of its own on a nightly toolchain, and a nightly workflow runs its targets for a bounded time.
How a target runs, what it checks and how a crash is filed are in [the fuzz crate's README](../fuzz/README.md).
