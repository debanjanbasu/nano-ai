use std::path::PathBuf;

use console::Style;
use yowie_engine::model::AsyncEngineHandle;

use super::http::{ReadHttpError, is_loopback_host, read_http_request, write_json_response};
use super::routes::handle_request;
use crate::DEFAULT_MODEL_PATH;

/// Start the OpenAI-compatible HTTP server for `Yowie-2B`.
pub async fn run_serve(args: &[String]) -> yowie_engine::Result<()> {
    const READ_REQUEST_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

    let mut model_path = PathBuf::from(DEFAULT_MODEL_PATH);
    let mut host = "127.0.0.1".to_owned();
    let mut port = 8080_u16;

    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "--model" => {
                model_path = PathBuf::from(crate::cli::flag_value(args, &mut idx, "--model")?);
            }
            "--host" => host = crate::cli::flag_value(args, &mut idx, "--host")?.to_owned(),
            "--port" => port = crate::cli::flag_value_parse(args, &mut idx, "--port")?,
            other => {
                return Err(yowie_engine::Error::InvalidArgument(format!(
                    "unknown serve option {other:?}"
                )));
            }
        }
    }

    if !is_loopback_host(&host) {
        return Err(yowie_engine::Error::InvalidArgument(format!(
            "--host {host:?} is not loopback: this server is loopback-only \
             (it only permits loopback Host headers), so a non-loopback bind \
             can never serve ordinary requests"
        )));
    }

    let listener = tokio::net::TcpListener::bind((host.as_str(), port)).await?;
    let bound_port = listener.local_addr()?.port();

    let handle = AsyncEngineHandle::open(&model_path).await?;

    let banner = Style::new().cyan().bold().for_stderr();
    eprintln!(
        "{}",
        banner.apply_to(format!(
            "Yowie-2B server listening on http://{host}:{bound_port} (zstd-dict enabled, {})",
            handle.device_name()
        ))
    );

    loop {
        let (socket, _) = match listener.accept().await {
            Ok(conn) => conn,
            Err(e) => {
                eprintln!("accept error (continuing): {e}");
                continue;
            }
        };
        let h = handle.clone();
        tokio::spawn(async move {
            let (rd, mut wr) = socket.into_split();
            // One buffered reader per connection: pipelined keep-alive requests
            // must not lose bytes prefetched here.
            let mut reader = tokio::io::BufReader::new(rd);
            loop {
                let req = match tokio::time::timeout(
                    READ_REQUEST_TIMEOUT,
                    read_http_request(&mut reader),
                )
                .await
                {
                    Ok(Ok(Some(req))) => req,
                    Ok(Ok(None)) => break, // clean EOF
                    Ok(Err(ReadHttpError::Io(e))) => {
                        eprintln!("connection error (closing): {e}");
                        break;
                    }
                    Ok(Err(ReadHttpError::Rejected(rej))) => {
                        let body = serde_json::json!({"error": {"message": rej.message, "type": "invalid_request_error"}});
                        let _ = write_json_response(&mut wr, rej.status, &body, "", false).await;
                        break;
                    }
                    Err(_) => {
                        let body = serde_json::json!({"error": {"message": "request read timed out", "type": "invalid_request_error"}});
                        let _ =
                            write_json_response(&mut wr, "408 Request Timeout", &body, "", false)
                                .await;
                        break;
                    }
                };
                // The handler decides whether the connection stays open
                // (it parses `stream` from the chat body itself; no
                // second pre-parse of the body here).
                let keep_alive = handle_request(&mut wr, &mut reader, &req, &h).await;
                if !keep_alive {
                    break;
                }
            }
        });
    }
}
