//! Reading and writing data: delimited text tables (TSV/CSV) and Matrix
//! Market sparse matrices.

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use crate::mat::Mat;
use crate::sparse::CsrMat;
use crate::{ChemoError, Result};

/// A numeric table with row and column names.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Table {
    pub row_names: Vec<String>,
    pub col_names: Vec<String>,
    pub data: Mat,
}

/// Values read as missing.
fn is_missing(s: &str) -> bool {
    matches!(s, "" | "NA" | "NaN" | "nan" | "na" | "N/A" | "null" | "NULL" | "." | "?")
}

fn io_err(e: std::io::Error) -> ChemoError {
    ChemoError::Io(e.to_string())
}

/// Guess the delimiter from the file extension (`.csv` gives a comma,
/// anything else a tab).
pub fn delimiter_for(path: &Path) -> char {
    match path.extension().and_then(|e| e.to_str()) {
        Some(e) if e.eq_ignore_ascii_case("csv") => ',',
        _ => '\t',
    }
}

fn split_line(line: &str, delim: char) -> Vec<String> {
    // Minimal quoting: fields may be wrapped in double quotes.
    let mut out = vec![];
    let mut cur = String::new();
    let mut quoted = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '"' {
            if quoted && chars.peek() == Some(&'"') {
                cur.push('"');
                chars.next();
            } else {
                quoted = !quoted;
            }
        } else if c == delim && !quoted {
            out.push(std::mem::take(&mut cur));
        } else {
            cur.push(c);
        }
    }
    out.push(cur);
    out.into_iter().map(|s| s.trim().to_string()).collect()
}

/// Read a table whose first line holds column names and whose first column
/// holds row names. Missing values (`NA`, empty, ...) become `NaN`.
pub fn read_table(path: impl AsRef<Path>) -> Result<Table> {
    let path = path.as_ref();
    let delim = delimiter_for(path);
    let reader = BufReader::new(File::open(path).map_err(io_err)?);
    let mut lines = reader.lines();
    let header = loop {
        match lines.next() {
            Some(l) => {
                let l = l.map_err(io_err)?;
                if !l.trim().is_empty() && !l.starts_with('#') {
                    break l;
                }
            }
            None => return Err(ChemoError::Io(format!("{}: empty file", path.display()))),
        }
    };
    let head = split_line(header.trim_end_matches('\r'), delim);
    let col_names: Vec<String> = head[1..].to_vec();
    let mut row_names = vec![];
    let mut rows = vec![];
    for (ln, l) in lines.enumerate() {
        let l = l.map_err(io_err)?;
        let l = l.trim_end_matches('\r');
        if l.trim().is_empty() || l.starts_with('#') {
            continue;
        }
        let f = split_line(l, delim);
        if f.len() != col_names.len() + 1 {
            return Err(ChemoError::Io(format!(
                "{}: line {} has {} fields, expected {}",
                path.display(),
                ln + 2,
                f.len(),
                col_names.len() + 1
            )));
        }
        row_names.push(f[0].clone());
        let vals: Result<Vec<f64>> = f[1..]
            .iter()
            .enumerate()
            .map(|(j, s)| {
                if is_missing(s) {
                    Ok(f64::NAN)
                } else {
                    s.parse::<f64>().map_err(|_| {
                        ChemoError::Io(format!(
                            "{}: line {}, column '{}': not a number: '{s}'",
                            path.display(),
                            ln + 2,
                            col_names[j]
                        ))
                    })
                }
            })
            .collect();
        rows.push(vals?);
    }
    let data = if rows.is_empty() { Mat::zeros(0, col_names.len()) } else { Mat::from_rows(&rows)? };
    Ok(Table { row_names, col_names, data })
}

/// Text columns: `(column name, values)`.
pub type TextColumns = Vec<(String, Vec<String>)>;

/// Read a table of text columns (sample metadata, class labels): returns the
/// row names and the columns.
pub fn read_metadata(path: impl AsRef<Path>) -> Result<(Vec<String>, TextColumns)> {
    let path = path.as_ref();
    let delim = delimiter_for(path);
    let reader = BufReader::new(File::open(path).map_err(io_err)?);
    let mut lines = reader.lines().map_while(|l| l.ok()).filter(|l| !l.trim().is_empty() && !l.starts_with('#'));
    let head =
        split_line(lines.next().ok_or_else(|| ChemoError::Io("empty file".into()))?.trim_end_matches('\r'), delim);
    let mut cols: Vec<(String, Vec<String>)> = head[1..].iter().map(|h| (h.clone(), vec![])).collect();
    let mut row_names = vec![];
    for l in lines {
        let f = split_line(l.trim_end_matches('\r'), delim);
        row_names.push(f[0].clone());
        for (j, c) in cols.iter_mut().enumerate() {
            c.1.push(f.get(j + 1).cloned().unwrap_or_default());
        }
    }
    Ok((row_names, cols))
}

/// Write a matrix with row and column names as a delimited table.
pub fn write_table(
    path: impl AsRef<Path>,
    corner: &str,
    row_names: &[String],
    col_names: &[String],
    data: &Mat,
) -> Result<()> {
    let path = path.as_ref();
    let delim = delimiter_for(path);
    let mut w = BufWriter::new(File::create(path).map_err(io_err)?);
    let d = delim.to_string();
    writeln!(w, "{corner}{d}{}", col_names.join(&d)).map_err(io_err)?;
    for i in 0..data.nrows() {
        let vals: Vec<String> = (0..data.ncols())
            .map(|j| {
                let v = data.get(i, j);
                if v.is_nan() {
                    "NA".to_string()
                } else {
                    format!("{v}")
                }
            })
            .collect();
        writeln!(w, "{}{d}{}", row_names.get(i).map(|s| s.as_str()).unwrap_or(""), vals.join(&d)).map_err(io_err)?;
    }
    w.flush().map_err(io_err)
}

/// Read a Matrix Market coordinate file (`real`, `integer` or `pattern`;
/// `general` or `symmetric`).
pub fn read_matrix_market(path: impl AsRef<Path>) -> Result<CsrMat> {
    let path = path.as_ref();
    let reader = BufReader::new(File::open(path).map_err(io_err)?);
    let mut lines = reader.lines();
    let banner = lines.next().ok_or_else(|| ChemoError::Io("empty file".into()))?.map_err(io_err)?.to_lowercase();
    if !banner.starts_with("%%matrixmarket matrix coordinate") {
        return Err(ChemoError::Io("only Matrix Market coordinate matrices are supported".into()));
    }
    let pattern = banner.contains("pattern");
    let symmetric = banner.contains("symmetric");
    if banner.contains("complex") {
        return Err(ChemoError::Io("complex matrices are not supported".into()));
    }
    let mut size: Option<(usize, usize)> = None;
    let mut trip = vec![];
    for l in lines {
        let l = l.map_err(io_err)?;
        let l = l.trim();
        if l.is_empty() || l.starts_with('%') {
            continue;
        }
        let f: Vec<&str> = l.split_whitespace().collect();
        let num = |s: &str| s.parse::<f64>().map_err(|_| ChemoError::Io(format!("bad number '{s}'")));
        if size.is_none() {
            size = Some((num(f[0])? as usize, num(f[1])? as usize));
            continue;
        }
        let (i, j) = (num(f[0])? as usize - 1, num(f[1])? as usize - 1);
        let v = if pattern { 1.0 } else { num(f.get(2).ok_or_else(|| ChemoError::Io("missing value".into()))?)? };
        trip.push((i, j, v));
        if symmetric && i != j {
            trip.push((j, i, v));
        }
    }
    let (n, p) = size.ok_or_else(|| ChemoError::Io("missing size line".into()))?;
    CsrMat::from_triplets(n, p, &trip)
}

/// Write a sparse matrix in Matrix Market coordinate format.
pub fn write_matrix_market(path: impl AsRef<Path>, x: &CsrMat) -> Result<()> {
    let mut w = BufWriter::new(File::create(path).map_err(io_err)?);
    let n = x.indptr().len() - 1;
    let p = crate::kernel::LinOp::ncols(x);
    writeln!(w, "%%MatrixMarket matrix coordinate real general").map_err(io_err)?;
    writeln!(w, "{n} {p} {}", x.nnz()).map_err(io_err)?;
    for i in 0..n {
        for k in x.indptr()[i]..x.indptr()[i + 1] {
            writeln!(w, "{} {} {}", i + 1, x.indices()[k] + 1, x.values()[k]).map_err(io_err)?;
        }
    }
    w.flush().map_err(io_err)
}
