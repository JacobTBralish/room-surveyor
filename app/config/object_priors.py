"""Single source of truth for object dimension priors and camera defaults."""

# Default focal length as fraction of image width.
# ~70-degree horizontal FOV typical for smartphone cameras.
DEFAULT_FOCAL_LENGTH_FACTOR = 0.7

# Known object dimensions in meters, used for:
# - Depth scale estimation (depth_scale_estimator.py)
# - Depth scale calibration fallback (depth_scale_calibration.py)
# - Output object height (schema_generator.py)
OBJECT_PRIORS = {
    "door": {
        "height": 2.03,   # Standard US door: 80 inches
        "width": 0.91,    # Standard US door: 36 inches
        "confidence": 0.95,
        "use_dimension": "height",
    },
    "dining table": {
        "height": 0.75,
        "length": 1.8,
        "width": 0.9,
        "confidence": 0.75,
        "use_dimension": "height",
    },
    "table": {
        "height": 0.75,
        "length": 1.2,
        "width": 0.7,
        "confidence": 0.65,
        "use_dimension": "height",
    },
    "desk": {
        "height": 0.75,
        "length": 1.5,
        "width": 0.75,
        "confidence": 0.70,
        "use_dimension": "height",
    },
    "chair": {
        "height": 0.85,
        "seat_height": 0.45,
        "width": 0.45,
        "confidence": 0.60,
        "use_dimension": "height",
    },
    "office chair": {
        "height": 1.0,
        "confidence": 0.55,
        "use_dimension": "height",
    },
    "refrigerator": {
        "height": 1.7,
        "width": 0.75,
        "depth": 0.7,
        "confidence": 0.80,
        "use_dimension": "height",
    },
    "tv": {
        "height": 0.6,
        "width": 1.2,
        "confidence": 0.50,
        "use_dimension": "width",
    },
    "monitor": {
        "height": 0.35,
        "width": 0.55,
        "confidence": 0.45,
        "use_dimension": "width",
    },
    "bed": {
        "height": 0.55,
        "length": 2.0,
        "width": 1.5,
        "confidence": 0.70,
        "use_dimension": "height",
    },
    "couch": {
        "height": 0.85,
        "length": 2.0,
        "width": 0.9,
        "confidence": 0.65,
        "use_dimension": "height",
    },
    "sofa": {
        "height": 0.85,
        "length": 2.0,
        "width": 0.9,
        "confidence": 0.65,
        "use_dimension": "height",
    },
    "bottle": {
        "height": 0.25,
        "confidence": 0.30,
        "use_dimension": "height",
    },
    "remote": {
        "height": 0.03,
        "confidence": 0.20,
        "use_dimension": "height",
    },
    "laptop": {
        "height": 0.03,
        "width": 0.35,
        "confidence": 0.40,
        "use_dimension": "height",
    },
    "book": {
        "height": 0.03,
        "confidence": 0.20,
        "use_dimension": "height",
    },
}

# Convenience: just heights for schema_generator's z-dimension lookup
OBJECT_HEIGHT_PRIORS = {k: v["height"] for k, v in OBJECT_PRIORS.items() if "height" in v}
