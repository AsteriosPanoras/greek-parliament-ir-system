#!/bin/bash

# Script to stage and commit only files smaller than 100MB.

# --- Configuration ---
MAX_SIZE_BYTES=104857600  # 100 * 1024 * 1024
MAX_SIZE_MB=100
COMMIT_MSG="$1"

# --- Main Logic ---

# 1. Check if a commit message was provided.
if [ -z "$COMMIT_MSG" ]; then
  echo "❌ Error: Please provide a commit message as an argument."
  echo "   Usage: bash safe-commit.sh \"Your commit message\""
  exit 1
fi

echo "🔎 Scanning for files smaller than ${MAX_SIZE_MB}MB to stage for commit..."
echo "---------------------------------------------------------------------"

# 2. Find all new, modified, or deleted files that Git tracks.
#    The `git status --porcelain` command gives a clean, script-friendly output.
while IFS= read -r line; do
  # Extract the file path from the status line.
  # This handles various statuses like ' M file.txt', '?? newfile.txt', ' D deleted.txt'
  file_path=$(echo "$line" | sed -e 's/^[ AMDR??]*//' -e 's/"//g')

  # Handle renamed files ('R old -> new')
  if [[ $line == R* ]]; then
    # For renamed files, the path is more complex. We add it directly.
    echo "🔄 Staging rename: ${file_path}"
    git add -- "$(echo "$line" | sed 's/^R *//')"
    continue
  fi

  # Handle deleted files
  if [[ $line == *D* ]]; then
      echo "🗑️  Staging deletion of: ${file_path}"
      git add "$file_path"
      continue
  fi

  # 3. For existing files, check their size.
  if [ -f "$file_path" ]; then
    # Get file size in bytes. Works on Linux, macOS, and Git Bash on Windows.
    file_size=$(stat -c%s "$file_path" 2>/dev/null || stat -f%z "$file_path" 2>/dev/null)

    # 4. If file is smaller than the limit, stage it with `git add`.
    if [ "$file_size" -lt "$MAX_SIZE_BYTES" ]; then
      echo "✅ Staging (small file): ${file_path}"
      git add "$file_path"
    # 5. If file is larger, skip it and print a warning.
    else
      size_in_mb=$((file_size / 1024 / 1024))
      echo "⚠️  Skipping (large file): ${file_path} (${size_in_mb}MB)"
    fi
  fi
done <<< "$(git status --porcelain)"

echo "---------------------------------------------------------------------"
echo "📦 Committing all staged files..."

# 6. Perform the commit with the user's message.
git commit -m "$COMMIT_MSG"

# Check if commit was successful
if [ $? -eq 0 ]; then
    echo ""
    echo "✅ Commit successful. You can now run 'git push'."
else
    echo ""
    echo "ℹ️  Commit finished. There might have been nothing to commit, or an error occurred."
fi
