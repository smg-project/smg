//! The controller's policy source: the generations it runs, whether its
//! file, an operator's write or its leader's log gave them, and the file
//! source that reads and watches that file.

pub(super) mod generations;
pub(super) mod spec_file;
