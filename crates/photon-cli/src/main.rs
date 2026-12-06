use photon_core::{LevelConfig, PhotonConfig};

fn main() -> anyhow::Result<()> {
    let config = PhotonConfig::tiny();
    println!("PHOTON draft: {} levels", config.levels.len());
    for (i, level) in config.levels.iter().enumerate() {
        let _: &LevelConfig = level;
        println!(
            "  level {}: chunk={} hidden={} converter_rank={}",
            i + 1,
            level.chunk_len,
            level.hidden,
            level.converter_rank
        );
    }
    Ok(())
}
