#!/bin/bash
# analyze_video.sh - Send a video file to RoomSurveyor API

set -e

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

# Check arguments
if [ $# -lt 1 ]; then
    echo -e "${RED}Usage: $0 <video_file> [mode]${NC}"
    echo ""
    echo "Arguments:"
    echo "  video_file    Path to video file (mp4, mov, avi, webm)"
    echo "  mode          Processing mode: fast, standard, or high_accuracy (default: standard)"
    echo ""
    echo "Example:"
    echo "  $0 ./room_video.mp4"
    echo "  $0 /path/to/video.mp4 high_accuracy"
    exit 1
fi

VIDEO_FILE="$1"
MODE="${2:-standard}"
API_URL="http://localhost:8000/api/v1/analyze"

# Validate file
if [ ! -f "$VIDEO_FILE" ]; then
    echo -e "${RED}Error: Video file not found: $VIDEO_FILE${NC}"
    exit 1
fi

# Get file extension
EXT="${VIDEO_FILE##*.}"
EXT_LOWER=$(echo "$EXT" | tr '[:upper:]' '[:lower:]')

# Map extension to format
case "$EXT_LOWER" in
    mp4)  FORMAT="mp4" ;;
    mov)  FORMAT="mov" ;;
    avi)  FORMAT="avi" ;;
    webm) FORMAT="webm" ;;
    *)
        echo -e "${RED}Error: Unsupported video format: $EXT${NC}"
        echo "Supported formats: mp4, mov, avi, webm"
        exit 1
        ;;
esac

FILE_SIZE=$(du -h "$VIDEO_FILE" | cut -f1)

echo -e "${GREEN}RoomSurveyor Video Analysis${NC}"
echo -e "${GREEN}===========================${NC}"
echo ""
echo "Video file: $VIDEO_FILE"
echo "File size: $FILE_SIZE"
echo "Format: $FORMAT"
echo "Processing mode: $MODE"
echo ""

# Create JSON request with Python
echo -e "${YELLOW}Encoding video (this may take a moment for large files)...${NC}"
TEMP_FILE=$(mktemp)

python3 << EOF > "$TEMP_FILE"
import base64
import json
import sys

video_path = "$VIDEO_FILE"
mode = "$MODE"
fmt = "$FORMAT"

print(f"Reading video file...", file=sys.stderr)

with open(video_path, 'rb') as f:
    data = base64.b64encode(f.read()).decode('utf-8')

print(f"Encoded {len(data)} bytes", file=sys.stderr)

request = {
    "mode": mode,
    "inputType": "video",
    "video": {
        "data": data,
        "format": fmt
    }
}

print(json.dumps(request))
EOF

# Check if Python script succeeded
if [ $? -ne 0 ]; then
    echo -e "${RED}Failed to encode video${NC}"
    rm -f "$TEMP_FILE"
    exit 1
fi

# Send request
echo -e "${YELLOW}Sending request to API...${NC}"
echo ""

CURL_RESPONSE=$(curl -s -w "\n%{http_code}" -X POST "$API_URL" \
  -H "Content-Type: application/json" \
  -d @"$TEMP_FILE")

# Clean up
rm -f "$TEMP_FILE"

# Extract HTTP code and response body
HTTP_CODE=$(echo "$CURL_RESPONSE" | tail -n 1)
RESPONSE_BODY=$(echo "$CURL_RESPONSE" | sed '$d')

# Check response
if [ "$HTTP_CODE" -eq 200 ]; then
    echo -e "${GREEN}✓ Analysis job created successfully!${NC}"
    echo ""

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
