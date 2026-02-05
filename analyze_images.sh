#!/bin/bash
# analyze_images.sh - Send images from a directory to RoomSurveyor API

set -e

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Check arguments
if [ $# -lt 1 ]; then
    echo -e "${RED}Usage: $0 <image_directory> [mode]${NC}"
    echo ""
    echo "Arguments:"
    echo "  image_directory    Path to directory containing images (required)"
    echo "  mode               Processing mode: fast, standard, or high_accuracy (default: fast)"
    echo ""
    echo "Example:"
    echo "  $0 ./test_images"
    echo "  $0 /path/to/images standard"
    exit 1
fi

IMAGE_DIR="$1"
MODE="${2:-standard}"  # Changed default from 'fast' to 'standard'
API_URL="http://localhost:8000/api/v1/analyze"

# Validate directory
if [ ! -d "$IMAGE_DIR" ]; then
    echo -e "${RED}Error: Directory not found: $IMAGE_DIR${NC}"
    exit 1
fi

echo -e "${GREEN}RoomSurveyor Image Analysis${NC}"
echo -e "${GREEN}===========================${NC}"
echo ""
echo "Image directory: $IMAGE_DIR"
echo "Processing mode: $MODE"
echo ""

# Create JSON request with Python
echo -e "${YELLOW}Encoding images...${NC}"
RESPONSE=$(python3 << EOF
import base64
import json
import glob
import sys
import os

# Get all jpg/png images
image_dir = "$IMAGE_DIR"
image_files = sorted(
    glob.glob(os.path.join(image_dir, "*.jpg")) +
    glob.glob(os.path.join(image_dir, "*.jpeg")) +
    glob.glob(os.path.join(image_dir, "*.png"))
)

if not image_files:
    print("No images found in directory", file=sys.stderr)
    sys.exit(1)

if len(image_files) < 4:
    print(f"Error: At least 4 images required, found {len(image_files)}", file=sys.stderr)
    sys.exit(1)

if len(image_files) > 20:
    print(f"Warning: Using first 20 images (found {len(image_files)})", file=sys.stderr)
    image_files = image_files[:20]

print(f"Found {len(image_files)} images:", file=sys.stderr)
for img in image_files:
    size = os.path.getsize(img) / 1024 / 1024
    print(f"  - {os.path.basename(img)} ({size:.2f} MB)", file=sys.stderr)

print("", file=sys.stderr)

# Encode images
images = []
for img_path in image_files:
    with open(img_path, 'rb') as f:
        data = base64.b64encode(f.read()).decode('utf-8')
        if img_path.lower().endswith('.png'):
            fmt = "png"
        else:
            fmt = "jpeg"
        images.append({"data": data, "format": fmt})

# Create request
request = {
    "mode": "$MODE",
    "inputType": "images",
    "images": images
}

# Output JSON to stdout (will be captured by shell)
print(json.dumps(request))
EOF
)

# Check if Python script succeeded
if [ $? -ne 0 ]; then
    echo -e "${RED}Failed to encode images${NC}"
    exit 1
fi

# Save response to temp file (avoids "Argument list too long")
TEMP_FILE=$(mktemp)
echo "$RESPONSE" > "$TEMP_FILE"

# Send request with curl
echo -e "${YELLOW}Sending request to API...${NC}"
echo ""

CURL_RESPONSE=$(curl -s -w "\n%{http_code}" -X POST "$API_URL" \
  -H "Content-Type: application/json" \
  -d @"$TEMP_FILE")

# Clean up temp file
rm -f "$TEMP_FILE"

# Extract HTTP code and response body
HTTP_CODE=$(echo "$CURL_RESPONSE" | tail -n 1)
RESPONSE_BODY=$(echo "$CURL_RESPONSE" | sed '$d')

# Check HTTP response code
if [ "$HTTP_CODE" -eq 200 ]; then
    echo -e "${GREEN}✓ Analysis job created successfully!${NC}"
    echo ""

    # Parse and display response
    JOB_ID=$(echo "$RESPONSE_BODY" | python3 -c "import sys, json; print(json.load(sys.stdin)['jobId'])")
    STATUS=$(echo "$RESPONSE_BODY" | python3 -c "import sys, json; print(json.load(sys.stdin)['status'])")
    EST_TIME=$(echo "$RESPONSE_BODY" | python3 -c "import sys, json; print(json.load(sys.stdin)['estimatedCompletionSeconds'])")

    echo "Job ID: $JOB_ID"
    echo "Status: $STATUS"
    echo "Estimated time: ${EST_TIME}s"
    echo ""
    echo "Check status:"
    echo "  curl http://localhost:8000/api/v1/analyze/$JOB_ID"
    echo ""
    echo "Or in browser:"
    echo "  http://localhost:8000/api/v1/analyze/$JOB_ID"

else
    echo -e "${RED}✗ Request failed (HTTP $HTTP_CODE)${NC}"
    echo ""
    echo "Response:"
    echo "$RESPONSE_BODY" | python3 -m json.tool 2>/dev/null || echo "$RESPONSE_BODY"
    exit 1
fi
