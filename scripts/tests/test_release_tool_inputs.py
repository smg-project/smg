"""Release notes and publishing when an input can only be read in part."""

from pathlib import Path

import pytest
from test_release_tools import CANDIDATE_DISPATCHES, Sandbox, ship_lines


def test_registry_counts_a_lock_change_git_reports_as_binary(tmp_path: Path) -> None:
    repo = Sandbox(tmp_path)
    lock = "crates/symphony/bench/Cargo.lock"
    original = 'version = 4\n\n[[package]]\nname = "openapi-gen"\nversion = "0.2.0"\n'
    repo.commit_main("chore(symphony): a bench lock", lock, original)
    repo.cut()
    repo.git("switch", "--quiet", "release/1.14")
    repo.git("config", "core.bigFileThreshold", "64")
    repo.put(lock, original + '\n[[package]]\nname = "serde"\nversion = "1.0.0"\n')
    repo.git("commit", "--quiet", "-am", "chore(symphony): the bench takes serde")
    repo.land_on_release()
    assert repo.git("diff", "--numstat", "HEAD^", "HEAD", "--", lock) == f"-\t-\t{lock}"

    done = repo.tool("check", "1.14.0-rc.1", check=False, CRATES_STUB="smg-symphony=0.6.0")
    assert "smg-symphony 0.6.0 (1 commit(s) after its bump" in done.stdout


@pytest.mark.parametrize(
    ("record", "lookup", "expected", "warn"),
    [
        ("readable", "readable", "recorded (#124)", False),
        ("readable", "unreadable", "recorded (#124)", False),
        ("unreadable", "readable", "original (#123)", False),
        ("unreadable", "absent", "landed (#126)", False),
        ("blank", "readable", "original (#123)", False),
        ("blank", "unreadable", "landed (#126)", True),
        ("trailer", "readable", "original (#123)", False),
        ("trailer", "absent", "landed (#126)", False),
        ("trailer", "unreadable", "landed (#126)", True),
        ("trailer", "blank", "landed (#126)", True),
    ],
)
def test_notes_use_the_first_readable_pick_subject(
    tmp_path: Path, record: str, lookup: str, expected: str, warn: bool
) -> None:
    repo = Sandbox(tmp_path)
    repo.cut()
    original = repo.commit_main("fix(router): pick original (#123)", "original.txt", "change\n")
    if lookup == "absent":
        original = "a" * 40
    path = f"scripts/release/picks/{original}"
    repo.git("switch", "--quiet", "--detach", "origin/release/1.14")
    message = "fix(router): pick landed (#126)"
    if record == "trailer":
        repo.put("original.txt", "change\n")
        message += f"\n\n(cherry picked from commit {original})"
    else:
        repo.put(path, " \t\n" if record == "blank" else "fix(router): pick recorded (#124)\n")
        repo.put(f"scripts/release/picks/{'b' * 40}", "fix(router): another recorded pick (#125)\n")
    repo.git("add", "-A")
    repo.git("commit", "--quiet", "-m", message)
    repo.land_on_release()

    git = repo.bin / "git"
    git.write_text(
        "#!/bin/bash\n"
        f'if [[ $RECORD == unreadable && "$*" == "show "*":{path}" ]]; then exit 2; fi\n'
        f'if [[ "$*" == "log -1 --format=%s {original}"* ]]; then\n'
        '  case "$LOOKUP" in\n'
        "    unreadable)\n"
        '      echo "fix(router): pick partial (#127)"\n'
        '      echo "fatal: cannot read commit" >&2\n'
        "      exit 2 ;;\n"
        '    blank) printf " \\t\\n"; exit 0 ;;\n'
        "  esac\n"
        "fi\n"
        'exec /usr/bin/git "$@"\n'
    )
    git.chmod(0o755)

    done = repo.tool("notes", "1.14.0-rc.1", RECORD=record, LOOKUP=lookup)
    changed = done.stdout.split("## What's Changed", 1)[1]
    subjects = [line for line in changed.splitlines() if line.startswith("- fix(router): pick ")]
    assert subjects == [f"- fix(router): pick {expected}"]
    if record != "trailer":
        assert "- fix(router): another recorded pick (#125)\n" in changed
    if warn:
        assert f"no usable subject for {original}" in done.stderr
    else:
        assert original not in done.stderr
    assert ("fatal: cannot read commit" in done.stderr) == (warn and lookup == "unreadable")
    assert original not in done.stdout
    assert "fatal: cannot read commit" not in done.stdout


@pytest.mark.parametrize(
    ("failure", "status", "dispatches"),
    [
        pytest.param("", 0, CANDIDATE_DISPATCHES, id="complete"),
        pytest.param("s/^/   /", 1, [], id="plan"),
        pytest.param(r"-n s/^ *\(gh workflow run .*\)$/\1/p", 1, [], id="extract"),
        pytest.param("s/ *#.*$//", 1, [], id="strip-comments"),
    ],
)
def test_ship_requires_a_complete_dispatch_list(
    tmp_path: Path, failure: str, status: int, dispatches: list[str]
) -> None:
    repo = Sandbox(tmp_path)
    repo.cut()
    sed = repo.bin / "sed"
    sed.write_text(
        "#!/bin/bash\n"
        'if [ "$1${2:+ $2}" = "$FAIL_SED" ]; then\n'
        '  /usr/bin/sed "$@" | head -n 1\n'
        "  exit 2\n"
        "fi\n"
        'exec /usr/bin/sed "$@"\n'
    )
    sed.chmod(0o755)

    done = repo.tool(
        "ship", "1.14.0-rc.2", "--dry-run", "--from", "publish", check=False, FAIL_SED=failure
    )
    prefix = "would dispatch: "
    planned = [line[len(prefix) :] for line in ship_lines(done.stdout) if line.startswith(prefix)]
    assert (done.returncode, planned) == (status, dispatches)
    if failure:
        assert "the publish plan of v1.14.0-rc.2 could not be read" in done.stderr
    assert not [call for call in repo.gh_calls() if call.startswith("gh workflow run ")]
