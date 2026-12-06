use anyhow::Result;
use model_loader::Gguf;
use photon_convert::{GgufSummary, bundle_from_gguf, bundle_to_json};

const USAGE: &str = "\
usage:
  photon-convert inspect <model.gguf>
  photon-convert convert <model.gguf> <out.json>";

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [cmd, input] if cmd == "inspect" => {
            let gguf = Gguf::open(input)?;
            print!("{}", GgufSummary::from_gguf(&gguf).to_text());
            Ok(())
        }
        [cmd, input, output] if cmd == "convert" => {
            let gguf = Gguf::open(input)?;
            let bundle = bundle_from_gguf(&gguf)?;
            std::fs::write(output, bundle_to_json(&bundle)?)?;
            println!(
                "wrote {} tensors to {output}",
                bundle.tensors.len()
            );
            Ok(())
        }
        _ => {
            eprintln!("{USAGE}");
            std::process::exit(2)
        }
    }
}
