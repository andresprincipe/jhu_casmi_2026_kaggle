#!/bin/bash
# ==============================================================================
# Run:ai Container - Git & Persistent SSH Setup Script
# Automatically configures Git globals and links/generates persistent SSH keys
# stored in /workspace-persist/.ssh so they survive container restarts.
# ==============================================================================

# 1. Update with your GitHub account details
GIT_USER_NAME="Andrés Daniel Príncipe"
GIT_USER_EMAIL="your_github_email@example.com" # Replace with your actual GitHub email

# 2. Define directories
PERSIST_SSH_DIR="/workspace-persist/.ssh"
USER_SSH_DIR="$HOME/.ssh"

echo "=== Step 1: Configuring Git Global Settings ==="
git config --global user.name "$GIT_USER_NAME"
git config --global user.email "$GIT_USER_EMAIL"
git config --global init.defaultBranch main
echo "✓ Git global user configured for: $GIT_USER_NAME <$GIT_USER_EMAIL>"

echo "=== Step 2: Setting Up Persistent SSH Directory ==="
# Ensure persistent storage directory exists
mkdir -p "$PERSIST_SSH_DIR"
chmod 700 "$PERSIST_SSH_DIR"

# Ensure container user .ssh directory exists
mkdir -p "$USER_SSH_DIR"
chmod 700 "$USER_SSH_DIR"

# Generate a new key in persistent storage if one doesn't exist yet
if [ ! -f "$PERSIST_SSH_DIR/id_ed25519" ]; then
    echo "No persistent SSH key found. Generating a new Ed25519 key..."
    ssh-keygen -t ed25519 -C "$GIT_USER_EMAIL" -f "$PERSIST_SSH_DIR/id_ed25519" -N ""
    echo "✓ New SSH key generated successfully."
else
    echo "✓ Existing persistent SSH key detected in /workspace-persist/.ssh/"
fi

echo "=== Step 3: Copying Keys and Fixing Permissions ==="
# Copy from persistent volume to active ~/.ssh directory
cp -f "$PERSIST_SSH_DIR/id_ed25519" "$USER_SSH_DIR/id_ed25519"
cp -f "$PERSIST_SSH_DIR/id_ed25519.pub" "$USER_SSH_DIR/id_ed25519.pub"

# Apply strict permissions required by OpenSSH (vital to avoid permission denied errors)
chmod 700 "$USER_SSH_DIR"
chmod 600 "$USER_SSH_DIR/id_ed25519"
chmod 644 "$USER_SSH_DIR/id_ed25519.pub"
echo "✓ File permissions secured (700 for .ssh, 600 for private key)."

echo "=== Step 4: Starting SSH Agent and Registering Key ==="
# Start the background ssh-agent
eval "$(ssh-agent -s)"

# Add the private key to the agent
ssh-add "$USER_SSH_DIR/id_ed25519"
echo "✓ SSH key added to agent session."

echo ""
echo "=============================================================================="
echo " SETUP COMPLETE! YOUR PUBLIC KEY IS SHOWN BELOW:"
echo "=============================================================================="
cat "$USER_SSH_DIR/id_ed25519.pub"
echo "=============================================================================="
echo "Action required: Copy the block above and add it to your GitHub account at:"
echo "https://github.com/settings/keys"
echo "=============================================================================="