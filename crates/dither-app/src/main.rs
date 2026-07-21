mod app;
mod gif_io;
mod gpu;
mod node_editor;
mod project;

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1100.0, 700.0])
            .with_min_inner_size([700.0, 450.0]),
        ..Default::default()
    };

    eframe::run_native(
        "Dither",
        options,
        Box::new(|cc| Ok(Box::new(app::DitherApp::new(cc)))),
    )
}
