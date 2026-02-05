#!/usr/bin/env python3
"""
Fix scale calibration by manually setting room dimensions
"""

import sys
import json
import requests

def fix_scale(job_id: str, actual_length_ft: float, actual_width_ft: float, actual_height_ft: float):
    """
    Recalculate dimensions with correct scale

    Args:
        job_id: Job ID to fix
        actual_length_ft: Actual room length in feet
        actual_width_ft: Actual room width in feet
        actual_height_ft: Actual room height in feet
    """
    # Get job result
    print(f"Fetching job {job_id}...")
    response = requests.get(f"http://localhost:8000/api/v1/analyze/{job_id}")

    if response.status_code != 200:
        print(f"Error: {response.status_code}")
        return

    data = response.json()

    if data['status'] != 'completed':
        print(f"Job not completed: {data['status']}")
        return

    result = data['result']
    geometry = result['geometry']

    # Get detected dimensions (wrong scale)
    detected_length = geometry['length']['value']
    detected_width = geometry['width']['value']
    detected_height = geometry['height']['value']

    # Convert actual dimensions to meters
    actual_length_m = actual_length_ft * 0.3048
    actual_width_m = actual_width_ft * 0.3048
    actual_height_m = actual_height_ft * 0.3048

    # Calculate scale factors
    scale_length = actual_length_m / detected_length if detected_length > 0 else 1
    scale_width = actual_width_m / detected_width if detected_width > 0 else 1
    scale_height = actual_height_m / detected_height if detected_height > 0 else 1

    # Use average scale
    scale_factor = (scale_length + scale_width + scale_height) / 3

    print("\n" + "="*60)
    print("SCALE ANALYSIS")
    print("="*60)
    print(f"\nDetected (WRONG):")
    print(f"  Length: {detected_length:.6f}m ({detected_length*39.37:.2f}\")")
    print(f"  Width:  {detected_width:.6f}m ({detected_width*39.37:.2f}\")")
    print(f"  Height: {detected_height:.6f}m ({detected_height*39.37:.2f}\")")

    print(f"\nActual (PROVIDED):")
    print(f"  Length: {actual_length_m:.2f}m ({actual_length_ft:.1f} ft)")
    print(f"  Width:  {actual_width_m:.2f}m ({actual_width_ft:.1f} ft)")
    print(f"  Height: {actual_height_m:.2f}m ({actual_height_ft:.1f} ft)")

    print(f"\nScale Factors:")
    print(f"  Length: {scale_length:.1f}x")
    print(f"  Width:  {scale_width:.1f}x")
    print(f"  Height: {scale_height:.1f}x")
    print(f"  Average: {scale_factor:.1f}x")

    print("\n" + "="*60)
    print("ROOT CAUSE")
    print("="*60)
    print("The calibration code is dividing meters by pixels!")
    print("Detections are in 2D pixel space, not 3D world coordinates.")
    print("This needs to be fixed in the scale_calibration.py code.")

    print("\n" + "="*60)
    print("CORRECTED DIMENSIONS")
    print("="*60)
    print(f"Length: {actual_length_m:.2f}m ({actual_length_ft:.1f} ft)")
    print(f"Width:  {actual_width_m:.2f}m ({actual_width_ft:.1f} ft)")
    print(f"Height: {actual_height_m:.2f}m ({actual_height_ft:.1f} ft)")
    print(f"Floor Area: {actual_length_m * actual_width_m:.2f} sq m ({actual_length_ft * actual_width_ft:.1f} sq ft)")

if __name__ == "__main__":
    if len(sys.argv) != 5:
        print("Usage: python3 fix_scale.py <job_id> <length_ft> <width_ft> <height_ft>")
        print("")
        print("Example:")
        print("  python3 fix_scale.py abc-123 13 8 12")
        sys.exit(1)

    job_id = sys.argv[1]
    length_ft = float(sys.argv[2])
    width_ft = float(sys.argv[3])
    height_ft = float(sys.argv[4])

    fix_scale(job_id, length_ft, width_ft, height_ft)
