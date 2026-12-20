//! Clap cannot express the optional trailing port of `--prefill` and `--encode`, so they are read
//! and stripped here before clap parses the rest.

pub(crate) struct CommandLine {
    pub(crate) clap_args: Vec<String>,
    pub(crate) prefill_urls: Vec<(String, Option<u16>)>,
    pub(crate) encode_urls: Vec<(String, Option<u16>)>,
}

impl CommandLine {
    /// A flag given without a url (last on the line) stays in `clap_args`, so clap refuses it as
    /// unexpected.
    pub(crate) fn split(args: &[String]) -> Self {
        Self {
            clap_args: strip_url_port_args(args),
            prefill_urls: parse_url_port_args(args, "--prefill"),
            encode_urls: parse_url_port_args(args, "--encode"),
        }
    }
}

fn is_bootstrap_port_token(token: &str) -> bool {
    !token.starts_with("--") && (token.parse::<u16>().is_ok() || token.to_lowercase() == "none")
}

fn parse_url_port_args(args: &[String], flag: &str) -> Vec<(String, Option<u16>)> {
    let mut entries = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == flag && i + 1 < args.len() {
            let url = args[i + 1].clone();
            let mut bootstrap_port = None;
            if args
                .get(i + 2)
                .is_some_and(|token| is_bootstrap_port_token(token))
            {
                bootstrap_port = args[i + 2].parse::<u16>().ok();
                i += 1;
            }
            entries.push((url, bootstrap_port));
            i += 2;
        } else {
            i += 1;
        }
    }
    entries
}

fn strip_url_port_args(args: &[String]) -> Vec<String> {
    let mut kept = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if (args[i] == "--prefill" || args[i] == "--encode") && i + 1 < args.len() {
            i += 2;
            if args
                .get(i)
                .is_some_and(|token| is_bootstrap_port_token(token))
            {
                i += 1;
            }
        } else {
            kept.push(args[i].clone());
            i += 1;
        }
    }
    kept
}
