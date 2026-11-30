//! Repack a code snapshot with a provenance tag while proving its payload is unchanged.
use std::{
    fs::{self, OpenOptions},
    io::{self, Cursor, Write},
    path::{Path, PathBuf},
};

use arrow_array::RecordBatch;
use arrow_schema::Schema;
use clap::Parser;
use cubeql::{IndexOptions, read_ipc_batch, write_ipc_batch};
use cubeql_code::{CodeIndex, VectorPrecision};
use serde::Serialize;

const REPACKED_KEY: &str = "cubeql.profile.repacked";
const DEFAULT_TAG: &str = "same-vectors-v1";

#[derive(Debug, Parser)]
#[command(about = "Add a provenance tag to a code snapshot and verify its vector payload")]
struct Args {
    input: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long, default_value = DEFAULT_TAG, value_parser = parse_tag)]
    tag: String,
}

#[derive(Debug, Serialize)]
struct Report {
    format_version: u8,
    source_snapshot_id: String,
    candidate_snapshot_id: String,
    payload_blake3: String,
    rows: usize,
    dimensions: usize,
    precision: VectorPrecision,
    embedding_id: String,
    tag: String,
    input_bytes: usize,
    output_bytes: usize,
    payload_equal: bool,
}

fn parse_tag(tag: &str) -> Result<String, String> {
    if tag.trim().is_empty() {
        return Err("tag must not be blank".into());
    }
    if tag.len() > 128 {
        return Err("tag must be at most 128 UTF-8 bytes".into());
    }
    Ok(tag.to_owned())
}

fn payload_hash(batch: &RecordBatch) -> Result<String, Box<dyn std::error::Error>> {
    // Remove only the repack marker; all preexisting schema and field metadata stay covered.
    let mut metadata = batch.schema().metadata().clone();
    metadata.remove(REPACKED_KEY);
    let schema = Schema::new_with_metadata(batch.schema().fields().to_vec(), metadata);
    // with_schema requires a metadata superset; this fingerprint deliberately removes
    // only the marker, so reconstruct a batch over the very same column buffers.
    let cleared = RecordBatch::try_new(std::sync::Arc::new(schema), batch.columns().to_vec())?;
    let mut hasher = blake3::Hasher::new();
    write_ipc_batch(
        &cleared,
        "embedding",
        IndexOptions::default(),
        HasherWriter(&mut hasher),
    )?;
    Ok(hasher.finalize().to_hex().to_string())
}

struct HasherWriter<'a>(&'a mut blake3::Hasher);

impl Write for HasherWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.update(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn repack(input: &Path, output: &Path, tag: String) -> Result<Report, Box<dyn std::error::Error>> {
    let tag = parse_tag(&tag).map_err(io::Error::other)?;
    let input_bytes = fs::read(input)?;
    let source_snapshot_id = blake3::hash(&input_bytes).to_hex().to_string();
    let source = CodeIndex::read_ipc(Cursor::new(input_bytes.as_slice()))?;
    let source_schema = source.batch().schema();
    if source_schema.metadata().contains_key(REPACKED_KEY) {
        return Err(
            format!("input already contains reserved metadata key '{REPACKED_KEY}'").into(),
        );
    }

    let source_payload = payload_hash(source.batch())?;
    let mut metadata = source_schema.metadata().clone();
    metadata.insert(REPACKED_KEY.to_owned(), tag.clone());
    let candidate_batch =
        source
            .batch()
            .clone()
            .with_schema(std::sync::Arc::new(Schema::new_with_metadata(
                source_schema.fields().to_vec(),
                metadata.clone(),
            )))?;
    let expected_metadata = metadata;
    let mut candidate_bytes = Vec::new();
    write_ipc_batch(
        &candidate_batch,
        "embedding",
        IndexOptions::default(),
        &mut candidate_bytes,
    )?;
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)?;
    file.write_all(&candidate_bytes)?;
    file.flush()?;
    drop(file);
    let output_bytes = fs::read(output)?;
    let (reopened_batch, column, options) = read_ipc_batch(Cursor::new(output_bytes.as_slice()))?;
    if column != "embedding" || options.normalize {
        return Err("repacked IPC does not preserve raw embedding settings".into());
    }
    let reopened = CodeIndex::read_ipc(Cursor::new(output_bytes.as_slice()))?;
    if reopened.batch().schema().metadata() != &expected_metadata
        || reopened.batch().schema().fields() != source_schema.fields()
        || reopened.batch().columns() != source.batch().columns()
        || reopened.dimensions() != source.dimensions()
        || reopened.precision() != source.precision()
        || reopened.embedding_id() != source.embedding_id()
        || reopened.embedding_config() != source.embedding_config()
        || reopened.chunks() != source.chunks()
    {
        return Err("repacked snapshot changed source schema or code index payload".into());
    }
    if reopened_batch.schema().metadata() != &expected_metadata {
        return Err("reopened IPC schema metadata differs from the requested tag".into());
    }
    let candidate_payload = payload_hash(&reopened_batch)?;
    if source_payload != candidate_payload {
        return Err("repacked snapshot payload fingerprint changed".into());
    }
    let candidate_snapshot_id = blake3::hash(&output_bytes).to_hex().to_string();
    if source_snapshot_id == candidate_snapshot_id {
        return Err("snapshot identifier did not change after adding the tag".into());
    }

    Ok(Report {
        format_version: 1,
        source_snapshot_id: format!("blake3:{source_snapshot_id}"),
        candidate_snapshot_id: format!("blake3:{candidate_snapshot_id}"),
        payload_blake3: format!("blake3:{source_payload}"),
        rows: reopened.batch().num_rows(),
        dimensions: reopened.dimensions(),
        precision: reopened.precision(),
        embedding_id: reopened.embedding_id().to_owned(),
        tag,
        input_bytes: input_bytes.len(),
        output_bytes: output_bytes.len(),
        payload_equal: true,
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let report = repack(&args.input, &args.output, args.tag)?;
    println!("{}", serde_json::to_string(&report)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubeql_code::{BuildOptions, build_repository_with_provider};
    use cubeql_embeddings::{EmbeddingProvider, HashProvider};

    fn snapshot() -> Vec<u8> {
        let dir = tempfile::tempdir().unwrap();
        fs::write(
            dir.path().join("lib.rs"),
            "pub fn hello() { let value = 1; }\n",
        )
        .unwrap();
        let mut provider = HashProvider::new(8).unwrap();
        let options = BuildOptions::for_embedding(provider.config()).unwrap();
        let built =
            build_repository_with_provider(dir.path(), &options, None, &mut provider, 8).unwrap();
        let mut bytes = Vec::new();
        built.index.write_ipc(&mut bytes).unwrap();
        bytes
    }

    #[test]
    fn tag_is_validated_by_utf8_byte_length() {
        assert_eq!(parse_tag(" ").unwrap_err(), "tag must not be blank");
        assert!(parse_tag(&"🦀".repeat(33)).is_err());
        assert_eq!(parse_tag(&"é".repeat(64)).unwrap().len(), 128);
    }

    #[test]
    fn repack_changes_snapshot_id_but_preserves_payload_and_source() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("source.arrow");
        let output = dir.path().join("candidate.arrow");
        let original = snapshot();
        fs::write(&input, &original).unwrap();
        let before = CodeIndex::read_ipc(Cursor::new(original.as_slice())).unwrap();
        let report = repack(&input, &output, DEFAULT_TAG.to_owned()).unwrap();
        assert_eq!(fs::read(&input).unwrap(), original);
        let after_bytes = fs::read(&output).unwrap();
        let after = CodeIndex::read_ipc(Cursor::new(after_bytes.as_slice())).unwrap();
        assert_ne!(report.source_snapshot_id, report.candidate_snapshot_id);
        assert!(report.payload_equal);
        assert_eq!(before.batch().columns(), after.batch().columns());
        assert_eq!(
            before.batch().schema().fields(),
            after.batch().schema().fields()
        );
        assert_eq!(before.chunks(), after.chunks());
        assert_eq!(after.batch().schema().metadata()[REPACKED_KEY], DEFAULT_TAG);
        assert_eq!(
            payload_hash(before.batch()).unwrap(),
            payload_hash(after.batch()).unwrap()
        );
    }

    #[test]
    fn preexisting_output_is_not_overwritten() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("source.arrow");
        let output = dir.path().join("candidate.arrow");
        fs::write(&input, snapshot()).unwrap();
        fs::write(&output, b"keep me").unwrap();
        assert!(repack(&input, &output, DEFAULT_TAG.to_owned()).is_err());
        assert_eq!(fs::read(output).unwrap(), b"keep me");
    }

    #[test]
    fn invalid_tag_and_corrupt_input_do_not_create_output() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("source.arrow");
        let output = dir.path().join("candidate.arrow");
        fs::write(&input, b"not an IPC snapshot").unwrap();
        assert!(repack(&input, &output, "\n  ".into()).is_err());
        assert!(repack(&input, &output, DEFAULT_TAG.into()).is_err());
        assert!(!output.exists());
    }

    #[test]
    fn reserved_marker_in_input_is_rejected_before_output_creation() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("source.arrow");
        let output = dir.path().join("candidate.arrow");
        let code = CodeIndex::read_ipc(Cursor::new(snapshot())).unwrap();
        let mut metadata = code.batch().schema().metadata().clone();
        metadata.insert(REPACKED_KEY, "old-tag");
        let tagged = code
            .batch()
            .clone()
            .with_schema(std::sync::Arc::new(Schema::new_with_metadata(
                code.batch().schema().fields().to_vec(),
                metadata,
            )))
            .unwrap();
        let mut bytes = Vec::new();
        write_ipc_batch(&tagged, "embedding", IndexOptions::default(), &mut bytes).unwrap();
        fs::write(&input, bytes).unwrap();
        assert!(repack(&input, &output, DEFAULT_TAG.into()).is_err());
        assert!(!output.exists());
    }

    #[test]
    fn changed_payload_has_a_different_independent_fingerprint() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("source.arrow");
        fs::write(&input, snapshot()).unwrap();
        let code = CodeIndex::load_ipc(&input).unwrap();
        let changed = code.batch().clone();
        let mut metadata = changed.schema().metadata().clone();
        metadata.insert(REPACKED_KEY, "control");
        let changed = changed
            .clone()
            .with_schema(std::sync::Arc::new(Schema::new_with_metadata(
                changed.schema().fields().to_vec(),
                metadata,
            )))
            .unwrap();
        let original = code.batch().column(0);
        let changed_payload = payload_hash(&changed).unwrap();
        assert_eq!(original.len(), changed.num_rows());
        let mut cols = changed.columns().to_vec();
        cols[0] = std::sync::Arc::new(arrow_array::StringArray::from(vec![
            "changed";
            changed.num_rows()
        ]));
        let changed_column = RecordBatch::try_new(changed.schema(), cols).unwrap();
        assert_ne!(
            payload_hash(code.batch()).unwrap(),
            payload_hash(&changed_column).unwrap()
        );
        assert_eq!(changed_payload, payload_hash(code.batch()).unwrap());
    }
}
