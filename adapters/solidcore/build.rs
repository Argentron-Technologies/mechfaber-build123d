// A Python extension module leaves the interpreter's symbols undefined at link time on macOS
// (`-undefined dynamic_lookup`); pyo3-build-config adds exactly the flags the target needs.
fn main() {
    pyo3_build_config::add_extension_module_link_args();
}
