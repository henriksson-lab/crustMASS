// Forward routine registration to Rust, which keeps the linker from
// dropping the static library.
void R_init_chemo_extendr(void *dll);

void R_init_chemo(void *dll) {
    R_init_chemo_extendr(dll);
}
