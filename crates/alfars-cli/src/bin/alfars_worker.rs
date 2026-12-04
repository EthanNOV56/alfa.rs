use std::path::PathBuf;

fn main() {
    let mut args = std::env::args_os().skip(1);
    let result = match (args.next(), args.next(), args.next()) {
        (Some(flag), Some(path), None) if flag == "--config" => {
            alfars_distributed::run_research_worker(&PathBuf::from(path))
                .map_err(|error| format!("{error}"))
        }
        _ => Err("usage: alfars-worker --config <absolute-worker.toml>".to_string()),
    };
    if let Err(error) = result {
        eprintln!("alfars-worker: {error}");
        std::process::exit(1);
    }
}
