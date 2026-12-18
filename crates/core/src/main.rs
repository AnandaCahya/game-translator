use std::io::{self, Write};

use game_translator_core::{AppConfig, list_capturable_windows, run_session};
use tracing_subscriber::EnvFilter;

fn print_usage() {
    println!(
        "Game Translator CLI\n\
         Usage:\n\
         \t--list-windows              List capturable top-level windows\n\
         \t--window <title-substr>     Select window by title substring\n\
         \t--window-id <id>            Select window by numeric HWND ID\n\
         \t--source <lang>             Source language (default: en)\n\
         \t--target <lang>             Target language (default: id)\n\
         \t--fps <n>                   Capture FPS (default: 4)\n\
         \t--base-url <url>            OpenAI-compatible endpoint (default: http://127.0.0.1:11434/v1)\n\
         \t--model <name>              Translation model (default: qwen2.5:3b)\n\
         \t--api-key-env <VAR>         Read optional API key from environment variable\n\
         \t--stub-ocr                  Use stub OCR (for testing without ONNX models)\n\
         \t--echo-translate            Use echo translator (for testing without Ollama/API)\n\
         \t--optimal                   Wait for stable/readable text and reuse unchanged positions"
    );
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let mut args = std::env::args().skip(1);
    let mut list_only = false;
    let mut cfg = AppConfig::default();

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                print_usage();
                return;
            }
            "--list-windows" => list_only = true,
            "--window" => cfg.window_title_query = args.next(),
            "--window-id" => {
                cfg.window_id = args.next().and_then(|v| v.parse::<u64>().ok());
            }
            "--source" => {
                if let Some(v) = args.next() {
                    cfg.source_lang = v;
                }
            }
            "--target" => {
                if let Some(v) = args.next() {
                    cfg.target_lang = v;
                }
            }
            "--fps" => {
                if let Some(v) = args.next().and_then(|s| s.parse::<u32>().ok()) {
                    cfg.target_fps = v;
                }
            }
            "--base-url" => {
                if let Some(v) = args.next() {
                    cfg.translation_base_url = v;
                }
            }
            "--model" => {
                if let Some(v) = args.next() {
                    cfg.translation_model = v;
                }
            }
            "--api-key-env" => {
                if let Some(var) = args.next() {
                    cfg.translation_api_key = std::env::var(var).ok();
                }
            }
            "--stub-ocr" => cfg.use_stub_ocr = true,
            "--echo-translate" => cfg.use_echo_translation = true,
            "--optimal" => cfg.optimal = true,
            other => {
                eprintln!("Unknown argument: {other}");
                print_usage();
                std::process::exit(2);
            }
        }
    }

    if list_only {
        match list_capturable_windows() {
            Ok(windows) => {
                for w in windows {
                    println!(
                        "{}\t[{}]\t{} ({}x{})",
                        w.id, w.process_name, w.title, w.bounds.width, w.bounds.height
                    );
                }
            }
            Err(err) => {
                eprintln!("Failed to list windows: {err}");
                std::process::exit(1);
            }
        }
        return;
    }

    if cfg.window_id.is_none() {
        let windows = match list_capturable_windows() {
            Ok(w) => w,
            Err(err) => {
                eprintln!("Failed to list windows: {err}");
                std::process::exit(1);
            }
        };
        let candidates: Vec<_> = match &cfg.window_title_query {
            Some(q) => {
                let needle = q.to_lowercase();
                windows
                    .into_iter()
                    .filter(|w| {
                        w.title.to_lowercase().contains(&needle)
                            || w.process_name.to_lowercase().contains(&needle)
                    })
                    .collect()
            }
            None => windows,
        };

        if candidates.is_empty() {
            eprintln!("No matching window found.");
            std::process::exit(1);
        }
        if candidates.len() == 1 && cfg.window_title_query.is_some() {
            cfg.window_id = Some(candidates[0].id);
        } else {
            println!("Pilih window target:");
            for (i, w) in candidates.iter().enumerate() {
                println!(
                    "  [{}] [{}] {} ({}x{}, id={})",
                    i + 1,
                    w.process_name,
                    w.title,
                    w.bounds.width,
                    w.bounds.height,
                    w.id
                );
            }
            print!(
                "Masukkan nomor (1-{}), atau 'q' untuk batal: ",
                candidates.len()
            );
            let _ = io::stdout().flush();
            let mut input = String::new();
            if io::stdin().read_line(&mut input).is_err() {
                std::process::exit(1);
            }
            let trimmed = input.trim();
            if trimmed.eq_ignore_ascii_case("q") {
                return;
            }
            let idx = match trimmed.parse::<usize>() {
                Ok(n) if n >= 1 && n <= candidates.len() => n - 1,
                _ => {
                    eprintln!("Pilihan tidak valid: {trimmed}");
                    std::process::exit(2);
                }
            };
            cfg.window_id = Some(candidates[idx].id);
        }
    }

    if let Err(err) = run_session(cfg).await {
        eprintln!("Session error: {err}");
        std::process::exit(1);
    }
}
