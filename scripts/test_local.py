"""Quick local test script"""

import sys
from pathlib import Path
import json
import base64

# Add app to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import requests
from PIL import Image
import io
import time


def encode_image(image_path: str) -> dict:
    """Encode image to base64"""
    with open(image_path, 'rb') as f:
        image_bytes = f.read()

    base64_data = base64.b64encode(image_bytes).decode('utf-8')

    # Detect format
    img = Image.open(image_path)
    format = img.format.lower()

    return {
        "data": base64_data,
        "format": format
    }


def test_health_check(base_url: str):
    """Test health check endpoint"""
    print("Testing health check...")

    try:
        response = requests.get(f"{base_url}/health")
        response.raise_for_status()

        data = response.json()
        print(f"✓ Health check passed")
        print(f"  Status: {data['status']}")
        print(f"  Version: {data['version']}")
        print(f"  GPU Available: {data['gpu_available']}")

        return True

    except Exception as e:
        print(f"✗ Health check failed: {str(e)}")
        return False


def test_analysis(base_url: str, image_paths: list, mode: str = "fast"):
    """Test analysis endpoint"""
    print(f"\nTesting analysis with {len(image_paths)} images (mode: {mode})...")

    try:
        # Encode images
        print("Encoding images...")
        images = []
        for i, path in enumerate(image_paths):
            print(f"  {i+1}/{len(image_paths)}: {path}")
            images.append(encode_image(path))

        # Create request
        request_data = {
            "mode": mode,
            "inputType": "images",
            "images": images
        }

        # Submit job
        print("\nSubmitting analysis job...")
        response = requests.post(
            f"{base_url}/analyze",
            json=request_data,
            timeout=10
        )
        response.raise_for_status()

        job_data = response.json()
        job_id = job_data['jobId']

        print(f"✓ Job created: {job_id}")
        print(f"  Status: {job_data['status']}")
        print(f"  Estimated time: {job_data.get('estimatedCompletionSeconds', 'N/A')}s")

        # Poll for results
        print("\nWaiting for results...")
        max_wait = 300  # 5 minutes
        start_time = time.time()

        while time.time() - start_time < max_wait:
            time.sleep(5)

            response = requests.get(f"{base_url}/analyze/{job_id}")
            response.raise_for_status()

            result = response.json()
            status = result['status']
            progress = result.get('progress', 0)
            stage = result.get('currentStage', 'Unknown')

            print(f"  Status: {status}, Progress: {progress:.0f}%, Stage: {stage}")

            if status == "completed":
                print("\n✓ Analysis completed!")

                # Save result
                output_path = Path(__file__).parent.parent / "test_result.json"
                with open(output_path, 'w') as f:
                    json.dump(result, f, indent=2)

                print(f"  Result saved to: {output_path}")

                # Print summary
                if 'result' in result and result['result']:
                    res = result['result']
                    geom = res.get('geometry', {})

                    print("\n  Room Dimensions:")
                    if 'width' in geom:
                        print(f"    Width: {geom['width']['value']:.2f}m")
                    if 'length' in geom:
                        print(f"    Length: {geom['length']['value']:.2f}m")
                    if 'height' in geom:
                        print(f"    Height: {geom['height']['value']:.2f}m")

                    objects = res.get('objects', [])
                    print(f"\n  Objects detected: {len(objects)}")
                    for obj in objects[:5]:  # Show first 5
                        print(f"    - {obj['type']} (confidence: {obj['confidence']:.2f})")

                    surfaces = res.get('surfaces', [])
                    print(f"\n  Placeable surfaces: {len(surfaces)}")

                return True

            elif status == "failed":
                print(f"\n✗ Analysis failed: {result.get('error', 'Unknown error')}")
                return False

        print(f"\n✗ Timeout waiting for results ({max_wait}s)")
        return False

    except Exception as e:
        print(f"\n✗ Analysis test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run tests"""
    print("=" * 60)
    print("Room Surveyor - Local Test")
    print("=" * 60)

    base_url = "http://localhost:8000/api/v1"

    # Test health check
    if not test_health_check(base_url):
        print("\n⚠ Service is not running or not responding")
        print("Start the service with: python -m app.main")
        return

    # Test analysis
    # Note: You need to provide actual test images
    test_images = [
        # Add paths to your test images here
        # "path/to/image1.jpg",
        # "path/to/image2.jpg",
        # "path/to/image3.jpg",
        # "path/to/image4.jpg",
    ]

    if not test_images:
        print("\n⚠ No test images provided")
        print("Edit scripts/test_local.py and add paths to test images")
        print("\nExample:")
        print('  test_images = ["C:/path/to/room1.jpg", "C:/path/to/room2.jpg", ...]')
        return

    # Verify images exist
    missing = [p for p in test_images if not Path(p).exists()]
    if missing:
        print(f"\n✗ Missing images: {missing}")
        return

    # Run test
    success = test_analysis(base_url, test_images, mode="fast")

    print("\n" + "=" * 60)
    if success:
        print("✓ All tests passed!")
    else:
        print("✗ Some tests failed")
    print("=" * 60)


if __name__ == "__main__":
    main()
