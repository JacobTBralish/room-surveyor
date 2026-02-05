"""Unit conversion utilities"""

from typing import Dict


def meters_to_feet(meters: float) -> float:
    """Convert meters to feet"""
    return meters * 3.28084


def meters_to_inches(meters: float) -> float:
    """Convert meters to inches"""
    return meters * 39.3701


def meters_to_feet_inches(meters: float) -> str:
    """
    Convert meters to feet and inches format

    Args:
        meters: Value in meters

    Returns:
        String in format "X' Y\""
    """
    total_inches = meters_to_inches(meters)
    feet = int(total_inches // 12)
    inches = total_inches % 12
    return f"{feet}' {inches:.1f}\""


def square_meters_to_square_feet(sqm: float) -> float:
    """Convert square meters to square feet"""
    return sqm * 10.7639


def cubic_meters_to_cubic_feet(cbm: float) -> float:
    """Convert cubic meters to cubic feet"""
    return cbm * 35.3147


def get_alternate_units(value: float, unit_type: str = "length") -> Dict[str, float]:
    """
    Get alternate units for a value

    Args:
        value: Value in meters (or square/cubic meters)
        unit_type: Type of unit ("length", "area", "volume")

    Returns:
        Dictionary of alternate units
    """
    if unit_type == "length":
        return {
            "feet": round(meters_to_feet(value), 3),
            "inches": round(meters_to_inches(value), 3)
            # Note: feet_inches removed - it's a string format, not a numeric value
            # Clients can format feet/inches from the numeric values if needed
        }
    elif unit_type == "area":
        return {
            "square_feet": round(square_meters_to_square_feet(value), 3)
        }
    elif unit_type == "volume":
        return {
            "cubic_feet": round(cubic_meters_to_cubic_feet(value), 3)
        }
    else:
        return {}
