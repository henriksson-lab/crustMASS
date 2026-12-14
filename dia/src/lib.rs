//! A library-free DIA proteomics search engine.
//!
//! See `DESIGN.md` for the plan. Parts ported from alphaDIA, alphabase and
//! alphadia-search-rs (Apache-2.0, MannLabs) say so where they occur.
pub mod calibrate;
pub mod chem;
pub mod decoy;
pub mod digest;
pub mod fdr;
pub mod features;
pub mod fasta;
pub mod library;
pub mod mlp;
pub mod peptide;
pub mod pipeline;
pub mod predict;
pub mod protein;
pub mod quant;
pub mod refine;
pub mod run;
pub mod search;
pub mod speclib;
