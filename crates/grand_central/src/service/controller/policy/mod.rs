//! The controller's policy source: the generations it runs, whether its
//! file, an operator's write or its leader's log gave them. The file source
//! that reads and watches that file stands with the operator's calls
//! ([`spec_file`](crate::document::operator::spec_file)): a host that runs
//! its own engine watches its file by it too.

pub(crate) mod generations;
