#!/bin/bash

# Script to check for unpushed commits, then safely add, commit, and push files smaller than 100MB.

# --- Configuration ---
MAX_SIZE_BYTES=104857600  # 100 * 1024 * 1024
MAX_SIZE_MB=100
COMMIT_MSG="$1"

# --- Main Logic ---

# 1. Check if a commit message was provided.
if [ -z "$COMMIT_MSG" ]; then
  echo "❌ Error: Please provide a commit message as an argument."
  echo "   Usage: bash safe-commit-and-push.sh \"Your commit message\""
  exit 1
fi

# 2. Safely stage files smaller than the limit.
echo "🔎 Scanning for files smaller than ${MAX_SIZE_MB}MB to stage..."
echo "---------------------------------------------------------------------"
while IFS= read -r line; do
  file_path=$(echo "$line" | sed -e 's/^[ AMDR??]*//' -e 's/"//g')

  if [[ $line == R* ]]; then
    echo "🔄 Staging rename: ${file_path}"
    git add -- "$(echo "$line" | sed 's/^R *//')"
    continue
  fi

  if [[ $line == *D* ]]; then
      echo "🗑️  Staging deletion of: ${file_path}"
      git add "$file_path"
      continue
  fi

  if [ -f "$file_path" ]; then
    file_size=$(stat -c%s "$file_path" 2>/dev/null || stat -f%z "$file_path" 2>/dev/null)
    if [ "$file_size" -lt "$MAX_SIZE_BYTES" ]; then
      echo "✅ Staging (small file): ${file_path}"
      git add "$file_path"
    else
      size_in_mb=$((file_size / 1024 / 1024))
      echo "⚠️  Skipping (large file): ${file_path} (${size_in_mb}MB)"
    fi
  fi
done <<< "$(git status --porcelain)"
echo "---------------------------------------------------------------------"


# 3. Check if there are any staged files to commit.
if ! git diff --staged --quiet; then
    echo "📦 Staged files found. Creating commit..."
    git commit -m "$COMMIT_MSG"
    if [ $? -ne 0 ]; then
        echo "❌ Error: Commit failed."
        exit 1
    fi
else
    echo "✅ No new changes to commit. Proceeding to push existing commits."
fi

# 4. Push all commits.
echo ""
echo "🚀 Pushing to remote..."
git push

if [ $? -eq 0 ]; then
    echo ""
    echo "🎉 Successfully committed and pushed."
else
    echo ""
    echo "❌ Push failed. Your pre-push hook might have rejected it, or there could be another network issue."
fi
