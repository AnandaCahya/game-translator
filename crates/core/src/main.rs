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
         \t--echo-translate            Use echo translator (for testing without Ollama/API)"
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

    if cfg.window_id.is_none() && cfg.window_title_query.is_none() {
        print_usage();
        std::process::exit(2);
    }

    if let Err(err) = run_session(cfg).await {
        eprintln!("Session error: {err}");
        std::process::exit(1);
    }
}
