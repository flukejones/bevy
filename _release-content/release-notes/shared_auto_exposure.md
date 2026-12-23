---
title: Shared auto exposure
authors: ["@flukejones"]
pull_requests: []
---

Each camera with `AutoExposure` meters its own image and adapts on its own. Cameras whose images are seen together, such as the two eyes of a stereo view, could therefore settle on different exposures and show the same scene at different brightness.

A camera can now share the auto exposure of another camera with the new `AutoExposureSource` component:

```rust
let left = commands.spawn((Camera3d::default(), AutoExposure::default())).id();
commands.spawn((Camera3d::default(), AutoExposureSource(left)));
```

The source camera's `AutoExposure` provides the settings, the metering mask and the compensation curve. Every camera sharing it displays the same adapted exposure in the same frame, even if their `Exposure` components differ.

Each frame, the first of the sharing cameras to render meters its image and the others reuse the result, so sharing also costs less than metering every camera.
