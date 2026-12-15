//! Check the Rust forward pass of the structure model against PyTorch:
//! cargo run --release --example structure_check -- model.bin check.tsv
fn main() -> std::io::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let m = massrust_metab::structure::Model::open(std::path::Path::new(&a[1]))?;
    let worst = massrust_metab::structure::check_reference(&m, std::path::Path::new(&a[2]))?;
    println!("largest |rust - torch| logit difference: {worst:.2e}");
    Ok(())
}
