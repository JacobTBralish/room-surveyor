"""Shared visualization helpers for debug and analysis scripts."""

import cv2
import numpy as np
from typing import List, Dict, Any, Optional, Tuple

# 10 distinct BGR colors for object classes
COLOR_PALETTE = [
    (0, 255, 0),    # green
    (255, 0, 0),    # blue
    (0, 0, 255),    # red
    (255, 255, 0),  # cyan
    (0, 255, 255),  # yellow
    (255, 0, 255),  # magenta
    (128, 255, 0),  # light green
    (255, 128, 0),  # light blue
    (0, 128, 255),  # orange
    (128, 0, 255),  # purple
]


def build_class_color_map(detections: List[Dict[str, Any]]) -> Dict[str, Tuple[int, int, int]]:
    """Assign a deterministic color to each unique class name."""
    color_map: Dict[str, Tuple[int, int, int]] = {}
    idx = 0
    for det in detections:
        cls = det.get('class', det.get('type', 'unknown'))
        if cls not in color_map:
            color_map[cls] = COLOR_PALETTE[idx % len(COLOR_PALETTE)]
            idx += 1
    return color_map


def draw_detections(
    image: np.ndarray,
    detections: List[Dict[str, Any]],
    color_map: Dict[str, Tuple[int, int, int]],
    show_id: bool = False,
    label_extra: Optional[Dict[str, str]] = None,
) -> np.ndarray:
    """
    Draw bounding boxes and labels on an image.

    Args:
        image: BGR image to draw on (will be copied).
        detections: List of dicts with 'bbox', 'class', 'confidence'.
        color_map: Class name -> BGR color.
        show_id: If True, prepend det['id'] to the label.
        label_extra: Optional dict mapping det['id'] -> extra label text.

    Returns:
        Annotated image copy.
    """
    img = image.copy()
    for det in detections:
        bbox = det.get('bbox', [])
        if len(bbox) != 4:
            continue
        x1, y1, x2, y2 = map(int, bbox)
        cls = det.get('class', 'unknown')
        color = color_map.get(cls, (0, 255, 0))

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        parts = []
        if show_id and 'id' in det:
            parts.append(det['id'])
        parts.append(f"{cls} {det.get('confidence', 0):.2f}")
        if label_extra and det.get('id') in label_extra:
            parts.append(label_extra[det['id']])
        label = " | ".join(parts)

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return img


def draw_masks_overlay(
    image: np.ndarray,
    detections: List[Dict[str, Any]],
    color_map: Dict[str, Tuple[int, int, int]],
    alpha: float = 0.4,
) -> np.ndarray:
    """
    Blend segmentation masks and bounding boxes on an image.

    Each detection should have a 'mask' key (bool ndarray or None).
    """
    mask_layer = np.zeros_like(image)
    for det in detections:
        cls = det.get('class', 'unknown')
        color = color_map.get(cls, (0, 255, 0))
        mask = det.get('mask')
        if mask is not None and np.any(mask):
            mask_layer[mask] = color

    blended = cv2.addWeighted(image, 1.0, mask_layer, alpha, 0)

    # Draw boxes + labels on top
    blended = draw_detections(blended, detections, color_map, show_id=True)
    return blended


def draw_objects_3d_with_legend(
    image: np.ndarray,
    detections_to_draw: List[Dict[str, Any]],
    color_map: Dict[str, Tuple[int, int, int]],
    legend_detections: Optional[List[Dict[str, Any]]] = None,
) -> np.ndarray:
    """
    Draw bounding boxes with short ID labels on the image, and attach a
    legend panel on the right listing each object's 3D position and dimensions.

    Args:
        image: The frame image (BGR).
        detections_to_draw: Detections whose bboxes belong to this frame — drawn on image.
        color_map: Class name -> BGR color.
        legend_detections: All detections to list in the legend panel.
            If None, uses detections_to_draw.
    """
    if legend_detections is None:
        legend_detections = detections_to_draw

    img = image.copy()
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.4, min(0.7, w / 1500))
    thickness = 1 if w < 1200 else 2

    # Draw boxes with short labels (just ID) — only for this frame's detections
    for det in detections_to_draw:
        bbox = det.get('bbox', [])
        if len(bbox) != 4:
            continue
        x1, y1, x2, y2 = map(int, bbox)
        cls = det.get('class', 'unknown')
        color = color_map.get(cls, (0, 255, 0))
        det_id = det.get('id', '?')

        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

        short_label = det_id
        (tw, th), _ = cv2.getTextSize(short_label, font, font_scale, thickness)
        # Place label inside box, top-left, clamped to image
        lx = max(0, min(x1, w - tw - 4))
        ly = max(th + 4, y1)
        cv2.rectangle(img, (lx, ly - th - 4), (lx + tw + 4, ly), color, -1)
        cv2.putText(img, short_label, (lx + 2, ly - 2), font, font_scale, (255, 255, 255), thickness)

    # Build legend from ALL detections (even those on other frames)
    legend_entries = []
    drawn_ids = {det.get('id') for det in detections_to_draw}
    for det in legend_detections:
        det_id = det.get('id', '?')
        cls = det.get('class', '?')
        conf = det.get('confidence', 0)
        p3 = det.get('position_3d', {})
        d3d = det.get('dimensions_3d', {})
        color = color_map.get(cls, (0, 255, 0))
        on_this_frame = det_id in drawn_ids

        line1 = f"{det_id}: {cls} ({conf:.0%})"
        if p3:
            line2 = f"  pos: ({p3.get('x',0):.1f}, {p3.get('y',0):.1f}, {p3.get('z',0):.1f})m"
        else:
            line2 = "  pos: n/a"
        if d3d:
            line3 = f"  dim: {d3d.get('width',0):.2f}x{d3d.get('height',0):.2f}x{d3d.get('depth',0):.2f}m"
        else:
            line3 = "  dim: n/a"
        legend_entries.append((color, [line1, line2, line3], on_this_frame))

    # Create legend panel
    legend_font_scale = max(0.35, min(0.5, w / 2000))
    legend_thickness = 1
    line_h = int(18 * legend_font_scale / 0.4)
    entry_h = line_h * 3 + 6  # 3 lines + padding per entry
    legend_h = max(h, entry_h * len(legend_entries) + 20)
    legend_w = 320
    legend = np.zeros((legend_h, legend_w, 3), dtype=np.uint8) + 30  # dark gray

    # Title
    cv2.putText(legend, "3D Objects", (8, line_h + 4), font, legend_font_scale + 0.1, (255, 255, 255), 1)
    y_cursor = line_h * 2 + 8

    for color, lines, on_frame in legend_entries:
        # Dim entries not visible on this frame
        text_color = (220, 220, 220) if on_frame else (120, 120, 120)
        # Color swatch
        cv2.rectangle(legend, (8, y_cursor - line_h + 4), (18, y_cursor + 4), color, -1)
        for i, line in enumerate(lines):
            cv2.putText(legend, line, (22, y_cursor + i * line_h),
                        font, legend_font_scale, text_color, legend_thickness)
        y_cursor += entry_h

    # Resize legend to match image height
    if legend_h != h:
        legend = cv2.resize(legend, (legend_w, h))

    # Concatenate image + legend
    return np.hstack([img, legend])


def colorize_depth(depth_map: np.ndarray) -> np.ndarray:
    """Normalize metric depth to 0-255 and apply viridis colormap."""
    dmin, dmax = depth_map.min(), depth_map.max()
    depth_norm = (depth_map - dmin) / (dmax - dmin + 1e-8)
    depth_u8 = (depth_norm * 255).astype(np.uint8)
    return cv2.applyColorMap(depth_u8, cv2.COLORMAP_VIRIDIS)


def depth_overlay(image: np.ndarray, depth_colored: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Blend a colorized depth map on the original image."""
    h, w = image.shape[:2]
    depth_resized = cv2.resize(depth_colored, (w, h))
    return cv2.addWeighted(image, 1.0 - alpha, depth_resized, alpha, 0)


def add_text_block(
    image: np.ndarray,
    lines: List[str],
    position: Tuple[int, int] = (10, 30),
    font_scale: float = 0.6,
    color: Tuple[int, int, int] = (255, 255, 255),
    bg_color: Tuple[int, int, int] = (0, 0, 0),
    bg_alpha: float = 0.6,
) -> np.ndarray:
    """Stamp multi-line text with a semi-transparent background on the image."""
    img = image.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    line_height = int(25 * font_scale / 0.6)
    x, y0 = position

    # Measure total block size
    max_w = 0
    for line in lines:
        (tw, _), _ = cv2.getTextSize(line, font, font_scale, thickness)
        max_w = max(max_w, tw)
    block_h = line_height * len(lines) + 10
    block_w = max_w + 20

    # Draw background
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y0 - line_height), (x + block_w, y0 + block_h - line_height), bg_color, -1)
    img = cv2.addWeighted(overlay, bg_alpha, img, 1.0 - bg_alpha, 0)

    # Draw text
    for i, line in enumerate(lines):
        y = y0 + i * line_height
        cv2.putText(img, line, (x + 5, y), font, font_scale, color, thickness)
    return img
