use std::fs;

use gateway_e2e::cell::{CELL_FILE, SPEC_FILE};

use super::*;

/// The cell `name` under `cells`, under a controller where `controller` holds.
fn cell_at(cells: &Path, name: &str, controller: &str) -> Loaded {
    let dir = cells.join(name);
    fs::create_dir_all(&dir).unwrap();
    let cell_file = format!(
        "
shows: A cell.
{controller}
workers: [{{ name: only }}]
script: [{{ send: {{ as: one }} }}]
expect: [{{ answers: {{ of: one, status: 200 }} }}]
"
    );
    fs::write(dir.join(CELL_FILE), cell_file).unwrap();
    fs::write(dir.join(SPEC_FILE), "apiVersion: smg.policy/v1\n").unwrap();
    cell::load(cells, &dir).unwrap()
}

#[test]
fn a_run_looks_for_the_controller_only_where_a_cell_it_runs_states_one() {
    let root = tempfile::tempdir().unwrap();
    let cells = root.path().join("cells");
    let loaded = [
        cell_at(&cells, "plans/alone", ""),
        cell_at(&cells, "controller/led", "controller: { replicas: [lead] }"),
    ];
    let stand_in = root.path().join("stand-in");
    fs::write(&stand_in, "").unwrap();
    let absent = root.path().join("absent");
    let (stand_in, absent) = (stand_in.to_str().unwrap(), absent.to_str().unwrap());
    let flags = [
        "--gateway-bin",
        stand_in,
        "--mock-worker-bin",
        stand_in,
        "--controller-bin",
        absent,
    ];
    // The cells a run names, and whether it looks for the absent controller.
    let cases: [(&[&str], bool); 3] = [
        (&["plans/alone"], false),
        (&["controller/led"], true),
        (&[], true),
    ];
    for (names, looked_for) in cases {
        let line = ["gateway-e2e", "run"].into_iter().chain(flags);
        let line = line.chain(names.iter().copied());
        let Cmd::Run(args) = Cli::parse_from(line).command else {
            panic!("{names:?}: not a run");
        };
        match programs(&args, &loaded) {
            Ok(programs) => {
                assert!(!looked_for, "{names:?}: the controller was not looked for");
                assert_eq!(programs.controller, None, "{names:?}");
            }
            Err(refused) => {
                assert!(looked_for, "{names:?}: refused: {refused:#}");
                assert!(refused.to_string().contains("absent"), "{refused:#}");
            }
        }
    }
}

#[test]
fn a_mutant_run_looks_for_the_controller_only_when_a_mutated_cell_states_one() {
    let root = tempfile::tempdir().unwrap();
    let cells = root.path().join("cells");
    let loaded = [
        cell_at(
            &cells,
            "plans/mutated",
            "mutants: [{ name: break-v, spec: { apiVersion: v2 } }]",
        ),
        cell_at(
            &cells,
            "controller/unmutated",
            "controller: { replicas: [lead] }",
        ),
    ];
    let stand_in = root.path().join("stand-in");
    fs::write(&stand_in, "").unwrap();
    let absent = root.path().join("absent");
    let (stand_in, absent) = (stand_in.to_str().unwrap(), absent.to_str().unwrap());
    let line = [
        "gateway-e2e",
        "mutants",
        "--gateway-bin",
        stand_in,
        "--mock-worker-bin",
        stand_in,
        "--controller-bin",
        absent,
    ];
    let Cmd::Mutants(args) = Cli::parse_from(line).command else {
        panic!("not a mutants command");
    };
    let plan = mutants::plan(&loaded, &args.names).unwrap();
    assert!(!plan.states_controller());
    let found = programs_for(&args.bed, plan.states_controller()).unwrap();
    assert_eq!(found.controller, None);
}

#[test]
fn mutants_help_describes_mutants_rather_than_cells() {
    use clap::CommandFactory;

    let mut command = Cli::command();
    let sub = command.find_subcommand_mut("mutants").unwrap();
    let help = sub.render_help().to_string();
    assert!(help.contains("How many mutants run at once"), "{help}");
    assert!(
        help.contains("removed when every mutant was killed"),
        "{help}"
    );
    assert!(help.contains("The cells whose mutants to run"), "{help}");
}
