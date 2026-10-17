#!/bin/bash

# Script to download all files listed in paths.txt
# This will preserve the directory structure from the URLs

set -e  # Exit on error

PATHS_FILE="data/stage2/paths.txt"
DOWNLOAD_DIR="data/stage2"

# Create download directory if it doesn't exist
mkdir -p "${DOWNLOAD_DIR}"

# Check if paths.txt exists
if [ ! -f "${PATHS_FILE}" ]; then
    echo "Error: ${PATHS_FILE} not found!"
    exit 1
fi

# Function to download a single file
download_file() {
    local url="$1"
    local base_url="http://olmo-data.org/preprocessed/"
    
    # Extract the relative path after the base URL
    local rel_path="${url#$base_url}"
    
    # Create the full local path
    local local_path="${DOWNLOAD_DIR}/${rel_path}"
    local local_dir="$(dirname "${local_path}")"
    
    # Create directory structure
    mkdir -p "${local_dir}"
    
    # Check if file already exists
    if [ -f "${local_path}" ]; then
        echo "⏭️  Skipping (already exists): ${rel_path}"
        return 0
    fi
    
    # Download the file
    echo "⬇️  Downloading: ${rel_path}"
    if wget -q -O "${local_path}" "${url}"; then
        echo "✅ Downloaded: ${rel_path}"
        return 0
    else
        echo "❌ Failed to download: ${url}"
        return 1
    fi
}

# Export function for parallel execution
export -f download_file
export DOWNLOAD_DIR

# Count total files
total_files=$(grep -c "^- http" "${PATHS_FILE}" || true)
echo "=========================================="
echo "Starting download of ${total_files} files"
echo "Download directory: ${DOWNLOAD_DIR}"
echo "=========================================="
echo ""

# Parse paths.txt and download files
# Lines starting with "- " contain URLs
grep "^- http" "${PATHS_FILE}" | while read -r line; do
    # Remove leading "- " from the line
    url="${line#- }"
    download_file "${url}"
done

echo ""
echo "=========================================="
echo "Download complete!"
echo "Files saved to: ${DOWNLOAD_DIR}"
echo "=========================================="
