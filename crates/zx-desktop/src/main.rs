#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

//! 《诛仙绘境》ZX Blueprint Studio — 零黑框原生 Windows WebView2 独立桌面应用。

mod server;

use anyhow::Result;
use clap::Parser;
use server::{build_router, AppState};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::net::TcpListener;

#[derive(Parser, Debug)]
#[command(name = "zx-desktop", about = "《诛仙绘境》ZX Blueprint Studio 独立桌面端")]
struct Args {
    /// 无头服务模式（不弹出 WebView2 窗口，供自动化测试或浏览器直连）
    #[arg(long)]
    headless: bool,

    /// 监听端口（默认 0 自动分配动态端口）
    #[arg(long, default_value_t = 0)]
    port: u16,
}

fn resolve_app_base_dir() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            // 若在 cargo target/debug 或 target/release 下运行，向上回溯到仓库根目录
            let s = dir.to_string_lossy();
            if s.ends_with("target\\debug")
                || s.ends_with("target\\release")
                || s.ends_with("target/debug")
                || s.ends_with("target/release")
            {
                if let Some(root) = dir.parent().and_then(|p| p.parent()) {
                    return root.to_path_buf();
                }
            }
            return dir.to_path_buf();
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "zx_desktop=info,zx_ai=info,zx_core=info".into()),
        )
        .init();

    let args = Args::parse();
    let base_dir = resolve_app_base_dir();
    let state = Arc::new(AppState::new(base_dir, args.headless));
    let router = build_router(state);

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;

    let (actual_addr, listener) = rt.block_on(async {
        let bind_addr = SocketAddr::from(([127, 0, 0, 1], args.port));
        let listener = TcpListener::bind(bind_addr).await?;
        let actual = listener.local_addr()?;
        Ok::<(SocketAddr, TcpListener), anyhow::Error>((actual, listener))
    })?;

    let url = format!("http://{actual_addr}/");

    if args.headless {
        println!("ZX_DESKTOP_READY {url}");
        rt.block_on(async move {
            axum::serve(listener, router).await?;
            Ok::<(), anyhow::Error>(())
        })?;
        return Ok(());
    }

    // 后台线程托管进程内 Axum 服务
    std::thread::spawn(move || {
        let _ = rt.block_on(async move { axum::serve(listener, router).await });
    });

    // 启动原生高分屏 WebView2 桌面窗口（tao + wry）
    use tao::dpi::LogicalSize;
    use tao::event::{Event, WindowEvent};
    use tao::event_loop::{ControlFlow, EventLoop};
    use tao::window::WindowBuilder;
    use wry::WebViewBuilder;

    let event_loop = EventLoop::new();
    let window = WindowBuilder::new()
        .with_title("诛仙绘境 · ZX Blueprint Studio")
        .with_inner_size(LogicalSize::new(1460.0, 920.0))
        .with_min_inner_size(LogicalSize::new(1120.0, 720.0))
        .build(&event_loop)?;

    let _webview = WebViewBuilder::new()
        .with_url(&url)
        .with_devtools(cfg!(debug_assertions))
        .build(&window)?;

    event_loop.run(move |event, _, control_flow| {
        *control_flow = ControlFlow::Wait;
        if let Event::WindowEvent {
            event: WindowEvent::CloseRequested,
            ..
        } = event
        {
            *control_flow = ControlFlow::Exit;
        }
    });
}
