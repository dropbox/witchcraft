use std::env;
use std::fs::File;
use std::io::{
    BufWriter,
    Read,
    Seek,
    SeekFrom,
    Write,
};
use std::path::{
    Path,
    PathBuf,
};

use anyhow::{
    Context,
    Result,
    ensure,
};
use candle_core::quantized::{
    GgmlDType,
    QTensor,
    gguf_file,
};
use candle_core::{
    DType,
    Device,
    Tensor,
};
use safetensors::tensor::Metadata;

// At most 1 MiB of f32 elements per chunk, plus conversion/quantization buffers.
// This must be a multiple of all the quantization block sizes we use.
const CHUNK_ELEMENTS: usize = 256 * 1024;

fn quantization_dtype(name: &str, shape: &[usize]) -> GgmlDType {
    if name.starts_with("token_gate") {
        GgmlDType::F32
    } else if shape.len() == 2 && shape[1].is_multiple_of(GgmlDType::Q4K.block_size()) {
        GgmlDType::Q4K
    } else if shape.len() == 2 && shape[1].is_multiple_of(GgmlDType::Q4_1.block_size()) {
        GgmlDType::Q4_1
    } else {
        GgmlDType::F32
    }
}

fn read_metadata(input: &mut File) -> Result<Metadata> {
    let file_len = input.metadata()?.len();
    let mut len = [0; 8];
    input.read_exact(&mut len)?;
    let header_len = u64::from_le_bytes(len);
    // Match safetensors' header limit, and reject truncated files before allocating.
    ensure!(header_len <= 100_000_000, "safetensors header is too large");
    ensure!(header_len + 8 <= file_len, "truncated safetensors header");
    let mut header = vec![0; header_len as usize];
    input.read_exact(&mut header)?;
    // Metadata deserialization validates tensor shapes, sizes, and contiguous offsets.
    let metadata: Metadata = serde_json::from_slice(&header)?;
    ensure!(
        (metadata.data_len() as u64).checked_add(header_len + 8) == Some(file_len),
        "safetensors data length does not match header"
    );
    Ok(metadata)
}

fn write_padding(out: &mut impl Write, len: u64) -> Result<()> {
    let alignment = gguf_file::DEFAULT_ALIGNMENT;
    let padding = (alignment - len % alignment) % alignment;
    out.write_all(&[0; gguf_file::DEFAULT_ALIGNMENT as usize][..padding as usize])?;
    Ok(())
}

// Candle's GGUF writer requires all QTensors in memory. Emit the same v2 header
// from shapes/dtypes instead, so tensor payloads can be written incrementally.
fn write_header(out: &mut (impl Write + Seek), metadata: &Metadata, names: &[String]) -> Result<()> {
    out.write_all(b"GGUF")?;
    out.write_all(&2u32.to_le_bytes())?;
    out.write_all(&(names.len() as u64).to_le_bytes())?;
    out.write_all(&0u64.to_le_bytes())?; // No GGUF metadata.
    let mut offset = 0u64;
    for name in names {
        let info = metadata.info(name).context("missing tensor metadata")?;
        ensure!(!info.shape.is_empty(), "scalar tensor cannot be quantized: {name}");
        let dtype = quantization_dtype(name, &info.shape);
        out.write_all(&(name.len() as u64).to_le_bytes())?;
        out.write_all(name.as_bytes())?;
        out.write_all(&(info.shape.len() as u32).to_le_bytes())?;
        for &dim in info.shape.iter().rev() {
            out.write_all(&(dim as u64).to_le_bytes())?;
        }
        // GGUF type IDs (Candle's conversion helper is private).
        let type_id: u32 = match dtype {
            GgmlDType::F32 => 0,
            GgmlDType::Q4_1 => 3,
            GgmlDType::Q4K => 12,
            _ => anyhow::bail!("unsupported output dtype {dtype:?}"),
        };
        out.write_all(&type_id.to_le_bytes())?;
        out.write_all(&offset.to_le_bytes())?;
        let elements: usize = info.shape.iter().product();
        let bytes = (elements / dtype.block_size()) as u64 * dtype.type_size() as u64;
        let alignment = gguf_file::DEFAULT_ALIGNMENT;
        offset = offset
            .checked_add(bytes.div_ceil(alignment) * alignment)
            .context("GGUF offset overflow")?;
    }
    let pos = out.stream_position()?;
    write_padding(out, pos)
}

fn run_quantize_safetensors(in_file: PathBuf, out_path: PathBuf) -> Result<()> {
    let mut input = File::open(&in_file)?;
    let metadata = read_metadata(&mut input).context("invalid safetensors file")?;
    let data_start = input.stream_position()?;
    // Offset order keeps input reads sequential and output reproducible.
    let names = metadata.offset_keys();
    println!("tensors: {}", names.len());

    // Publish only a complete conversion, leaving an existing output intact on failure.
    let parent = out_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut temp = tempfile::NamedTempFile::new_in(parent)?;
    {
        let mut out = BufWriter::new(temp.as_file_mut());
        write_header(&mut out, &metadata, &names)?;
        for name in &names {
            let info = metadata.info(name).context("missing tensor metadata")?;
            let dtype = DType::try_from(info.dtype)?;
            let qdtype = quantization_dtype(name, &info.shape);
            let elements: usize = info.shape.iter().product();
            input.seek(SeekFrom::Start(data_start + info.data_offsets.0 as u64))?;
            let mut buffer = vec![0; elements.min(CHUNK_ELEMENTS) * dtype.size_in_bytes()];
            let mut remaining = elements;
            while remaining > 0 {
                let count = remaining.min(CHUNK_ELEMENTS);
                let data = &mut buffer[..count * dtype.size_in_bytes()];
                input
                    .read_exact(data)
                    .with_context(|| format!("reading tensor {name}"))?;
                let tensor = Tensor::from_raw_buffer(data, dtype, &[count], &Device::Cpu)?;
                let quantized =
                    QTensor::quantize(&tensor, qdtype).with_context(|| format!("quantizing tensor {name}"))?;
                out.write_all(&quantized.data()?)?;
                remaining -= count;
            }
            let bytes = (elements / qdtype.block_size()) as u64 * qdtype.type_size() as u64;
            write_padding(&mut out, bytes)?;
        }
        out.flush()?;
    }
    temp.as_file().sync_all()?;
    temp.persist(&out_path)?;
    println!("wrote {}", out_path.display());
    Ok(())
}

fn main() -> Result<()> {
    let args = env::args().collect::<Vec<_>>();
    if args.len() != 3 {
        anyhow::bail!("usage: {} IN.safetensors OUT.gguf", args[0]);
    }
    run_quantize_safetensors(PathBuf::from(&args[1]), PathBuf::from(&args[2]))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::io::Cursor;

    use super::*;

    #[test]
    fn streaming_matches_candle_writer() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("input.safetensors");
        let output = dir.path().join("output.gguf");
        let fixtures = [
            // Cross multiple chunk boundaries, including a partial final chunk.
            (
                "encoder.embeddings.weight",
                vec![3, CHUNK_ELEMENTS + 256],
                DType::BF16,
                GgmlDType::Q4K,
            ),
            (
                "encoder.attention.weight",
                vec![CHUNK_ELEMENTS / 96 + 1, 96],
                DType::F16,
                GgmlDType::Q4_1,
            ),
            (
                "linear.weight",
                vec![CHUNK_ELEMENTS / 17 + 1, 17],
                DType::F32,
                GgmlDType::F32,
            ),
            ("norm.weight", vec![7], DType::F16, GgmlDType::F32),
            ("rank3", vec![2, 3, 32], DType::F32, GgmlDType::F32),
            ("token_gate.weight", vec![1, 256], DType::F32, GgmlDType::F32),
            ("token_gate_norm.weight", vec![256], DType::F32, GgmlDType::F32),
        ];
        let mut tensors = HashMap::new();
        for (name, shape, dtype, _) in &fixtures {
            let count = shape.iter().product();
            let data = (0..count).map(|i| (i % 113) as f32 / 17.0 - 3.0).collect::<Vec<_>>();
            let tensor = Tensor::from_vec(data, shape.as_slice(), &Device::Cpu)?.to_dtype(*dtype)?;
            tensors.insert(*name, tensor);
        }
        candle_core::safetensors::save(&tensors, &input)?;
        run_quantize_safetensors(input.clone(), output.clone())?;

        let metadata = read_metadata(&mut File::open(&input)?)?;
        let names = metadata.offset_keys();
        let qtensors = names
            .iter()
            .map(|name| {
                let (_, _, _, expected_dtype) = fixtures.iter().find(|f| f.0 == name).unwrap();
                Ok((
                    name.as_str(),
                    QTensor::quantize(&tensors[name.as_str()], *expected_dtype)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let refs = qtensors
            .iter()
            .map(|(name, tensor)| (*name, tensor))
            .collect::<Vec<_>>();
        let mut expected = Cursor::new(Vec::new());
        gguf_file::write(&mut expected, &[], &refs)?;
        let expected = expected.into_inner();
        assert!(
            std::fs::read(&output)? == expected,
            "streamed GGUF differs from Candle output"
        );
        // Re-running must deterministically replace an existing output as well.
        run_quantize_safetensors(input, output.clone())?;
        assert!(std::fs::read(&output)? == expected, "repeated conversion differs");

        // Read with Candle as an independent check of offsets, shapes and alignment.
        let mut file = File::open(output)?;
        let content = gguf_file::Content::read(&mut file)?;
        for (name, shape, _, dtype) in fixtures {
            let tensor = content.tensor(&mut file, name, &Device::Cpu)?;
            assert_eq!(tensor.shape().dims(), shape);
            assert_eq!(tensor.dtype(), dtype);
        }
        Ok(())
    }

    #[test]
    fn failed_conversion_preserves_output() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("input.safetensors");
        let output = dir.path().join("output.gguf");
        std::fs::write(&output, b"existing output")?;
        // Valid header, but truncated tensor data.
        let tensor = Tensor::zeros(8, DType::F32, &Device::Cpu)?;
        tensor.save_safetensors("weight", &input)?;
        let file = std::fs::OpenOptions::new().write(true).open(&input)?;
        file.set_len(file.metadata()?.len() - 1)?;
        assert!(run_quantize_safetensors(input.clone(), output.clone()).is_err());
        assert_eq!(std::fs::read(&output)?, b"existing output");

        // An unsupported Candle dtype fails after creating the temporary output.
        let header = br#"{"weight":{"dtype":"I8","shape":[1],"data_offsets":[0,1]}}"#;
        let mut file = File::create(&input)?;
        file.write_all(&(header.len() as u64).to_le_bytes())?;
        file.write_all(header)?;
        file.write_all(&[0])?;
        assert!(run_quantize_safetensors(input, output.clone()).is_err());
        assert_eq!(std::fs::read(output)?, b"existing output");
        assert_eq!(std::fs::read_dir(dir.path())?.count(), 2);
        Ok(())
    }
}
