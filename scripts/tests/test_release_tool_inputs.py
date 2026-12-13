"""Release notes and publishing when an input can only be read in part."""

from pathlib import Path

import pytest
from test_release_tools import CANDIDATE_DISPATCHES, Sandbox, ship_lines


@pytest.mark.parametrize(
    ("record", "expected"),
    [
        ("readable", "recorded"),
        ("unreadable", "original"),
        ("unreadable and original absent", "landed"),
        ("blank", "original"),
        ("blank and original unreadable", "landed"),
    ],
)
def test_notes_use_the_first_readable_pick_subject(
    tmp_path: Path, record: str, expected: str
) -> None:
    repo = Sandbox(tmp_path)
    repo.cut()
    original = repo.commit_main("fix(router): pick original (#123)", "original.txt", "change\n")
    if record == "unreadable and original absent":
        original = "a" * 40
    path = f"scripts/release/picks/{original}"
    repo.git("switch", "--quiet", "--detach", "origin/release/1.14")
    repo.put(path, " \t\n" if record.startswith("blank") else "fix(router): pick recorded (#124)\n")
    repo.put(f"scripts/release/picks/{'b' * 40}", "fix(router): another recorded pick (#125)\n")
    repo.git("add", "scripts/release/picks")
    repo.git("commit", "--quiet", "-m", "fix(router): pick landed (#126)")
    repo.land_on_release()

    failure = ""
    if record.startswith("unreadable"):
        failure = f"show *:{path}"
    elif record == "blank and original unreadable":
        failure = f"log -1 --format=%s {original}*"
    git = repo.bin / "git"
    git.write_text('#!/bin/bash\n[[ "$*" != $FAIL_GIT ]] || exit 2\nexec /usr/bin/git "$@"\n')
    git.chmod(0o755)

    notes = repo.tool("notes", "1.14.0-rc.1", FAIL_GIT=failure).stdout
    changed = notes.split("## What's Changed", 1)[1]
    subjects = [
        line.split()[3] for line in changed.splitlines() if line.startswith("- fix(router): pick ")
    ]
    assert subjects == [expected]
    assert "- fix(router): another recorded pick (#125)\n" in changed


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
