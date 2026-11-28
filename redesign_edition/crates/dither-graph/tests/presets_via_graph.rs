//! Proves the headless graph engine can reproduce hardcoded v1 presets
//! by wiring primitive nodes together, and that dirty-flag caching
//! actually invalidates downstream nodes when an upstream node changes
//! (rather than just "not crashing", which a weaker test could miss).

use dither_core::dither::error_diffusion;
use dither_core::{apply_preset, Buffer, Preset};
use dither_graph::{Graph, InputRef, NodeKind, Value};

/// A deterministic, non-uniform 16x16 grayscale gradient -- varied
/// enough that error-diffusion and ordered-dither algorithms actually
/// do something interesting on it (a flat gray image would round the
/// same way everywhere and hide bugs in neighbor-offset math).
fn make_gradient(width: u32, height: u32) -> Buffer {
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            let v = (((x + y) * 255) / (width + height).max(1)) as u8;
            pixels.extend_from_slice(&[v, v, v, 255]);
        }
    }
    Buffer {
        width,
        height,
        pixels,
    }
}

fn unwrap_image(value: Value) -> Buffer {
    match value {
        Value::Image(b) => std::sync::Arc::unwrap_or_clone(b),
        other => panic!("expected Value::Image, got {}", other.type_name()),
    }
}

#[test]
fn floyd_steinberg_via_graph_matches_hardcoded_preset() {
    let source = make_gradient(16, 16);
    let expected = apply_preset(Preset::FloydSteinberg, &source);

    let mut graph = Graph::new();
    let input = graph.add_node(NodeKind::ImageInput {
        image: std::sync::Arc::new(source.clone()),
    });
    let diffuse = graph.add_node(NodeKind::ErrorDiffusion {
        input: Some(InputRef::new(input)),
        kernel: error_diffusion::FLOYD_STEINBERG,
        serpentine: false,
        space: 0,
    });
    let output = graph.add_node(NodeKind::ImageOutput {
        input: Some(InputRef::new(diffuse)),
    });

    let result = unwrap_image(graph.evaluate(output).expect("graph should evaluate"));

    assert_eq!(result.width, expected.width);
    assert_eq!(result.height, expected.height);
    assert_eq!(result.pixels, expected.pixels);
}

#[test]
fn bayer_4x4_via_graph_matches_hardcoded_preset() {
    let source = make_gradient(16, 16);
    let expected = apply_preset(Preset::Bayer4x4, &source);

    let mut graph = Graph::new();
    let input = graph.add_node(NodeKind::ImageInput {
        image: std::sync::Arc::new(source.clone()),
    });
    let pattern = graph.add_node(NodeKind::BayerPattern {
        size: 4,
        invert: false,
        binarize: false,
        threshold: 0.5,
        contrast: 1.0,
    });
    let ordered = graph.add_node(NodeKind::OrderedDither {
        input: Some(InputRef::new(input)),
        pattern: Some(InputRef::new(pattern)),
    });
    let output = graph.add_node(NodeKind::ImageOutput {
        input: Some(InputRef::new(ordered)),
    });

    let result = unwrap_image(graph.evaluate(output).expect("graph should evaluate"));

    assert_eq!(result.pixels, expected.pixels);
}

#[test]
fn random_threshold_via_graph_is_correctly_shaped_binary_mask() {
    let source = make_gradient(8, 8);

    let mut graph = Graph::new();
    let input = graph.add_node(NodeKind::ImageInput {
        image: std::sync::Arc::new(source.clone()),
    });
    let random = graph.add_node(NodeKind::RandomThreshold {
        input: Some(InputRef::new(input)),
    });
    let output = graph.add_node(NodeKind::ImageOutput {
        input: Some(InputRef::new(random)),
    });

    let result = unwrap_image(graph.evaluate(output).expect("graph should evaluate"));

    assert_eq!(result.width, 8);
    assert_eq!(result.height, 8);
    for chunk in result.pixels.chunks_exact(4) {
        assert!(
            chunk[0] == 0 || chunk[0] == 255,
            "random threshold output should be pure black/white, got {}",
            chunk[0]
        );
        assert_eq!(chunk[0], chunk[1]);
        assert_eq!(chunk[1], chunk[2]);
        assert_eq!(chunk[3], 255);
    }
}

#[test]
fn missing_wire_reports_an_error_instead_of_panicking() {
    let mut graph = Graph::new();
    // ImageOutput with no input wired at all.
    let output = graph.add_node(NodeKind::ImageOutput { input: None });

    let result = graph.evaluate(output);
    assert!(matches!(result, Err(dither_graph::GraphError::Node { .. })));
}

#[test]
fn changing_an_upstream_node_invalidates_the_downstream_cache() {
    let source = make_gradient(8, 8);

    let mut graph = Graph::new();
    let input = graph.add_node(NodeKind::ImageInput {
        image: std::sync::Arc::new(source.clone()),
    });
    let diffuse = graph.add_node(NodeKind::ErrorDiffusion {
        input: Some(InputRef::new(input)),
        kernel: error_diffusion::FLOYD_STEINBERG,
        serpentine: false,
        space: 0,
    });
    let output = graph.add_node(NodeKind::ImageOutput {
        input: Some(InputRef::new(diffuse)),
    });

    let first = unwrap_image(graph.evaluate(output).expect("first evaluate"));

    // Re-evaluating without changing anything should hit the cache and
    // return the identical result.
    let second = unwrap_image(graph.evaluate(output).expect("second evaluate"));
    assert_eq!(first.pixels, second.pixels);

    // Swapping the kernel on the *upstream* diffuse node must dirty the
    // downstream ImageOutput node too -- if dirty-flag propagation is
    // broken, this would wrongly return the stale Floyd-Steinberg
    // result from the cache instead of a fresh Atkinson one.
    graph.set_kind(
        diffuse,
        NodeKind::ErrorDiffusion {
            input: Some(InputRef::new(input)),
            kernel: error_diffusion::ATKINSON,
            serpentine: false,
        space: 0,
        },
    );

    let third = unwrap_image(graph.evaluate(output).expect("third evaluate"));
    assert_ne!(
        first.pixels, third.pixels,
        "changing the upstream kernel should change the downstream output"
    );

    // And it should now match what the hardcoded Atkinson preset produces.
    let expected_atkinson = apply_preset(Preset::Atkinson, &source);
    assert_eq!(third.pixels, expected_atkinson.pixels);
}
